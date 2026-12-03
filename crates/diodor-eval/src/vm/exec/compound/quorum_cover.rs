//! Executor for `Instr::RefQuorumRecordCover`: single-pass quorum-cover evaluation
//! over a record set backed by [`crate::vm::value::VmUpdateCache::get_or_build_record_set_index_mut`],
//! with a cold generic fallback for normalized, non-scalar, or same-width multi-schema sets.

use diodor_values::{Native, RecordLayout, Value};

use super::super::super::ir::{QuorumFieldArg, QuorumRecordCoverSpec};
use super::super::super::value::{
    RegFile, ScalarReg, VmShared, fast_scalar_eq_same_kind, record_scalar_kind_u8,
};
use super::super::ExecCtx;

const MAX_FAST_RECORD_FIELDS: usize = 64;

#[derive(Clone, Copy)]
enum FixedFieldVal<'a> {
    Int(i32),
    Bool(bool),
    Ref(&'a Value),
}

impl FixedFieldVal<'_> {
    #[inline]
    fn eq_same_kind(self, cand: &Value, kind_tag: u8) -> bool {
        match self {
            Self::Int(n) => cand.as_int() == Some(n),
            Self::Bool(b) => cand.as_bool() == Some(b),
            Self::Ref(v) => fast_scalar_eq_same_kind(cand, v, kind_tag),
        }
    }
}

struct ResolvedFixed<'a> {
    count: usize,
    /// `(record_slot_idx, expected_val, field_kind_u8)`
    items: [(usize, FixedFieldVal<'a>, u8); 8],
    member_slot: usize,
    outer_slot: usize,
}

impl ExecCtx<'_, '_, '_, '_> {
    #[inline]
    pub(in super::super) fn op_ref_quorum_record_cover(
        &mut self,
        dst: u8,
        set: u8,
        spec_id: u16,
        count_mode: bool,
    ) -> Option<()> {
        let s = self.refs[usize::from(set)]?;
        let raw = s.explicit_set_raw()?;
        let spec = self.prog.quorum_covers.get(usize::from(spec_id))?;
        if self.native.text_order_id() != spec.compile_text_order_id {
            return None;
        }
        let layout = self
            .prog
            .shared
            .record_layouts
            .get(usize::from(spec.layout))?;
        let len = usize::from(spec.len);
        if raw.is_empty() {
            store_quorum_result(&mut self.scratch.regs, dst, count_mode, 0);
            return Some(());
        }
        self.scratch
            .update_cache
            .sync_text_order(self.native.text_order_id());
        if let Some(index) = self
            .scratch
            .update_cache
            .get_or_build_record_set_index_mut(s, raw)
        {
            if let Some((field_kinds, perm)) = find_matching_schema(index, raw, layout, self.native)
                && let Some(resolved) = resolve_fixed_fields(
                    spec,
                    field_kinds,
                    perm,
                    &self.scratch.regs,
                    &self.prog.shared,
                )
            {
                let count = eval_quorum_cover_scan(raw, len, spec, &resolved, &self.prog.shared)?;
                store_quorum_result(&mut self.scratch.regs, dst, count_mode, count);
                return Some(());
            }
            let bit = 1_u64.checked_shl(u32::try_from(len).ok()?)?;
            if (index.len_mask & bit) == 0 {
                store_quorum_result(&mut self.scratch.regs, dst, count_mode, 0);
                return Some(());
            }
        }
        let count = eval_quorum_cover_generic(
            s,
            raw,
            layout,
            spec,
            &self.scratch.regs,
            &self.prog.shared,
            self.native,
        )?;
        store_quorum_result(&mut self.scratch.regs, dst, count_mode, count);
        Some(())
    }
}

#[inline]
fn store_quorum_result(regs: &mut RegFile, dst: u8, count_mode: bool, count: i32) {
    if count_mode {
        regs.set_int(dst, count);
    } else {
        regs.set_bool(dst, count > 0);
    }
}

#[inline]
fn find_matching_schema(
    index: &mut super::super::super::value::RecordSetIndexEntry,
    raw: &[Value],
    layout: &RecordLayout,
    native: Native<'_>,
) -> Option<([u8; 8], Option<[u8; 8]>)> {
    let dom_addr = layout.domain_addr();
    for s in &index.schemas {
        if s.sample_domain_addr == dom_addr
            || s.same_order_domains
                .iter()
                .any(|d| d.domain_addr() == dom_addr)
        {
            return Some((s.field_kinds, None));
        }
        if let Some((_, perm)) = s
            .perm_domains
            .iter()
            .find(|(d, _)| d.domain_addr() == dom_addr)
        {
            return Some((s.field_kinds, Some(*perm)));
        }
    }
    find_matching_schema_slow(index, raw, layout, native)
}

#[cold]
fn find_matching_schema_slow(
    index: &mut super::super::super::value::RecordSetIndexEntry,
    raw: &[Value],
    layout: &RecordLayout,
    native: Native<'_>,
) -> Option<([u8; 8], Option<[u8; 8]>)> {
    let lk = layout.keys();
    let len = lk.len();
    for s in &mut index.schemas {
        let Some((sk, _, _)) = raw[s.sample_idx].as_record_parts() else {
            continue;
        };
        if sk.len() != len {
            continue;
        }
        if sk
            .iter()
            .zip(lk.iter())
            .all(|(a, b)| a.as_str() == b.as_str())
        {
            if s.same_order_domains.len() < 16
                && !s
                    .same_order_domains
                    .iter()
                    .any(|d| d.domain_addr() == layout.domain_addr())
            {
                s.same_order_domains.push(layout.clone());
            }
            return Some((s.field_kinds, None));
        }
        let dummy = Value::record_with_layout(layout, vec![Value::int(0); len]);
        if !native.record_keys_ordered(&dummy) {
            return None;
        }
        let mut perm = [0_u8; 8];
        let mut ok = true;
        for (i, s_key) in sk.iter().enumerate() {
            let Some(pos) = lk.iter().position(|ek| ek.as_str() == s_key.as_str()) else {
                ok = false;
                break;
            };
            perm[i] = u8::try_from(pos).ok()?;
        }
        if ok {
            if s.perm_domains.len() < 16
                && !s
                    .perm_domains
                    .iter()
                    .any(|(d, _)| d.domain_addr() == layout.domain_addr())
            {
                s.perm_domains.push((layout.clone(), perm));
            }
            return Some((s.field_kinds, Some(perm)));
        }
    }
    None
}

#[inline]
fn layout_to_record_slot(perm: Option<[u8; 8]>, len: usize, layout_idx: usize) -> Option<usize> {
    match perm {
        None => Some(layout_idx),
        Some(p) => (0..len).find(|&rec_slot| usize::from(p[rec_slot]) == layout_idx),
    }
}

#[inline]
fn resolve_fixed_fields<'a>(
    spec: &QuorumRecordCoverSpec,
    field_kinds: [u8; 8],
    perm: Option<[u8; 8]>,
    regs: &'a RegFile,
    shared: &'a VmShared,
) -> Option<ResolvedFixed<'a>> {
    let len = usize::from(spec.len);
    let mut items = [(0_usize, FixedFieldVal::Bool(false), 0_u8); 8];
    let mut count = 0_usize;
    let member_slot = layout_to_record_slot(perm, len, usize::from(spec.member_field))?;
    if field_kinds[member_slot] != spec.member_kind {
        return None;
    }
    let outer_slot = if let Some((of, _, _, ok)) = spec.outer {
        let slot = layout_to_record_slot(perm, len, usize::from(of))?;
        if field_kinds[slot] != ok {
            return None;
        }
        slot
    } else {
        0
    };
    for (idx, &arg) in spec.args[..len].iter().enumerate() {
        let rec_slot = layout_to_record_slot(perm, len, idx)?;
        let expected_kind = field_kinds[rec_slot];
        let (fv, actual_kind) = match arg {
            QuorumFieldArg::Member | QuorumFieldArg::Outer => continue,
            QuorumFieldArg::Int(n) => (FixedFieldVal::Int(n), 1),
            QuorumFieldArg::Bool(b) => (FixedFieldVal::Bool(b), 2),
            QuorumFieldArg::Atom(a) => {
                let v = &shared.atoms.get(a)?.value;
                (FixedFieldVal::Ref(v), record_scalar_kind_u8(v))
            }
            QuorumFieldArg::Reg(r) => match regs.get(r) {
                ScalarReg::Int(n) => (FixedFieldVal::Int(n), 1),
                ScalarReg::Bool(b) => (FixedFieldVal::Bool(b), 2),
                ScalarReg::Atom(a) => {
                    let v = &shared.atoms.get(a)?.value;
                    (FixedFieldVal::Ref(v), record_scalar_kind_u8(v))
                }
                ScalarReg::Boxed => {
                    let v = regs.get_boxed(r)?;
                    (FixedFieldVal::Ref(v), record_scalar_kind_u8(v))
                }
                ScalarReg::Bitset64 { .. } | ScalarReg::Empty => return None,
            },
        };
        if actual_kind == 0 || actual_kind != expected_kind {
            return None;
        }
        items[count] = (rec_slot, fv, expected_kind);
        count += 1;
    }
    Some(ResolvedFixed {
        count,
        items,
        member_slot,
        outer_slot,
    })
}

#[inline]
fn count_outer_quorums(present: &[u64; 64], outer_mask: u64, quorums: &[u64]) -> Option<i32> {
    let mut total = 0_i32;
    let mut rem = outer_mask;
    while rem != 0 {
        let b_bit = usize::try_from(rem.trailing_zeros()).ok()?;
        rem &= rem - 1;
        let p = present[b_bit];
        if p == 0 {
            continue;
        }
        for &q in quorums {
            if (p & q) == q {
                total = total.checked_add(1)?;
            }
        }
    }
    Some(total)
}

#[inline]
fn count_single_quorums(present: u64, quorums: &[u64]) -> Option<i32> {
    if present == 0 {
        return Some(0);
    }
    let mut total = 0_i32;
    for &q in quorums {
        if (present & q) == q {
            total = total.checked_add(1)?;
        }
    }
    Some(total)
}

#[inline]
fn eval_quorum_cover_scan(
    raw: &[Value],
    len: usize,
    spec: &QuorumRecordCoverSpec,
    fixed: &ResolvedFixed<'_>,
    shared: &VmShared,
) -> Option<i32> {
    let member_u = shared.universes.get(usize::from(spec.member_univ))?;
    let fixed_slice = &fixed.items[..fixed.count];
    if let Some((_, outer_univ, outer_mask, _)) = spec.outer {
        let outer_u = shared.universes.get(usize::from(outer_univ))?;
        let mut present = [0_u64; 64];
        for cand in raw {
            let Some((_, cv, _)) = cand.as_record_parts() else {
                continue;
            };
            if cv.len() != len {
                continue;
            }
            if !fixed_slice
                .iter()
                .all(|&(slot, val, kind)| val.eq_same_kind(&cv[slot], kind))
            {
                continue;
            }
            let Some(b_bit) = outer_u.bit_of_value(&cv[fixed.outer_slot], &shared.atoms) else {
                continue;
            };
            if (outer_mask & (1_u64 << b_bit)) == 0 {
                continue;
            }
            if let Some(m_bit) = member_u.bit_of_value(&cv[fixed.member_slot], &shared.atoms) {
                present[usize::from(b_bit)] |= 1_u64 << m_bit;
            }
        }
        return count_outer_quorums(&present, outer_mask, &spec.quorums);
    }
    let mut present = 0_u64;
    for cand in raw {
        let Some((_, cv, _)) = cand.as_record_parts() else {
            continue;
        };
        if cv.len() != len {
            continue;
        }
        if !fixed_slice
            .iter()
            .all(|&(slot, val, kind)| val.eq_same_kind(&cv[slot], kind))
        {
            continue;
        }
        if let Some(m_bit) = member_u.bit_of_value(&cv[fixed.member_slot], &shared.atoms) {
            present |= 1_u64 << m_bit;
        }
    }
    count_single_quorums(present, &spec.quorums)
}

fn materialize_generic_samples(
    spec: &QuorumRecordCoverSpec,
    regs: &RegFile,
    shared: &VmShared,
) -> Option<Vec<Value>> {
    let len = usize::from(spec.len);
    let member_u = shared.universes.get(usize::from(spec.member_univ))?;
    let outer_sample = match spec.outer {
        Some((_, ou, ..)) => Some(
            shared
                .universes
                .get(usize::from(ou))?
                .elems
                .first()?
                .clone(),
        ),
        None => None,
    };
    let mut vals = Vec::with_capacity(len);
    for &arg in &spec.args[..len] {
        let v = match arg {
            QuorumFieldArg::Member => member_u.elems.first()?.clone(),
            QuorumFieldArg::Outer => outer_sample.clone()?,
            QuorumFieldArg::Int(n) => Value::int(n),
            QuorumFieldArg::Bool(b) => Value::bool(b),
            QuorumFieldArg::Atom(a) => shared.atoms.get(a)?.value.clone(),
            QuorumFieldArg::Reg(r) => match regs.get(r) {
                ScalarReg::Int(n) => Value::int(n),
                ScalarReg::Bool(b) => Value::bool(b),
                ScalarReg::Atom(a) => shared.atoms.get(a)?.value.clone(),
                ScalarReg::Boxed => regs.get_boxed(r)?.clone(),
                ScalarReg::Bitset64 { .. } | ScalarReg::Empty => return None,
            },
        };
        vals.push(v);
    }
    Some(vals)
}

enum GenericKeyMap {
    Matched([usize; 8]),
    DifferentKeys,
}

fn generic_fields_agree(cand: &Value, sample: &Value, native: Native<'_>) -> Option<bool> {
    let eq_lr = native.eq(cand, sample).ok()?;
    let eq_rl = native.eq(sample, cand).ok()?;
    let cmp_lr = native.compare(cand, sample).ok()?.is_eq();
    let cmp_rl = native.compare(sample, cand).ok()?.is_eq();
    (eq_lr == eq_rl && eq_lr == cmp_lr && eq_lr == cmp_rl).then_some(eq_lr)
}

fn map_generic_record_keys(
    ck: &[Value],
    cv: &[Value],
    lk: &[Value],
    sample_vals: &[Value],
    cand: &Value,
    native: Native<'_>,
) -> Option<GenericKeyMap> {
    let len = lk.len();
    if ck
        .iter()
        .zip(lk.iter())
        .all(|(a, b)| a.as_str() == b.as_str())
    {
        return Some(GenericKeyMap::Matched([0, 1, 2, 3, 4, 5, 6, 7]));
    }
    if !native.record_keys_ordered(cand) {
        return None;
    }
    let mut perm = [0_usize; 8];
    let mut all_found = true;
    for (l_slot, l_key) in lk.iter().enumerate() {
        if let Some(c_slot) = ck.iter().position(|k| k.as_str() == l_key.as_str()) {
            perm[l_slot] = c_slot;
        } else {
            all_found = false;
        }
    }
    if all_found {
        return Some(GenericKeyMap::Matched(perm));
    }
    // Same-width different-key record: confirm every shared field agrees under both
    // equality and ordering in both directions so skipping cannot hide any error.
    if len == 1 {
        native.compare(&ck[0], &lk[0]).ok()?;
    }
    for (l_slot, l_key) in lk.iter().enumerate().take(len) {
        if let Some(c_slot) = ck.iter().position(|k| k.as_str() == l_key.as_str()) {
            generic_fields_agree(&cv[c_slot], &sample_vals[l_slot], native)?;
        }
    }
    Some(GenericKeyMap::DifferentKeys)
}

enum GenericCandMatch {
    Hit(Option<usize>, u8),
    Skip,
    Deopt,
}

fn resolve_generic_bits(
    cv: &[Value],
    perm: &[usize; 8],
    spec: &QuorumRecordCoverSpec,
    shared: &VmShared,
    native: Native<'_>,
) -> GenericCandMatch {
    let Some(member_u) = shared.universes.get(usize::from(spec.member_univ)) else {
        return GenericCandMatch::Deopt;
    };
    let m_val = &cv[perm[usize::from(spec.member_field)]];
    if record_scalar_kind_u8(m_val) != spec.member_kind {
        return GenericCandMatch::Deopt;
    }
    let Some(m_bit) = member_u.bit_of_value(m_val, &shared.atoms) else {
        return GenericCandMatch::Skip;
    };
    if generic_fields_agree(m_val, &member_u.elems[usize::from(m_bit)], native) != Some(true) {
        return GenericCandMatch::Deopt;
    }
    let Some((of, ou_id, outer_mask, outer_kind)) = spec.outer else {
        return GenericCandMatch::Hit(None, m_bit);
    };
    let Some(ou) = shared.universes.get(usize::from(ou_id)) else {
        return GenericCandMatch::Deopt;
    };
    let o_val = &cv[perm[usize::from(of)]];
    if record_scalar_kind_u8(o_val) != outer_kind {
        return GenericCandMatch::Deopt;
    }
    let Some(b_bit) = ou.bit_of_value(o_val, &shared.atoms) else {
        return GenericCandMatch::Skip;
    };
    if (outer_mask & (1_u64 << b_bit)) == 0 {
        return GenericCandMatch::Skip;
    }
    if generic_fields_agree(o_val, &ou.elems[usize::from(b_bit)], native) != Some(true) {
        return GenericCandMatch::Deopt;
    }
    GenericCandMatch::Hit(Some(usize::from(b_bit)), m_bit)
}

fn match_generic_candidate(
    cand: &Value,
    lk: &[Value],
    sample_vals: &[Value],
    spec: &QuorumRecordCoverSpec,
    shared: &VmShared,
    native: Native<'_>,
) -> GenericCandMatch {
    let len = lk.len();
    let Some((ck, cv, _)) = cand.as_record_parts() else {
        return GenericCandMatch::Deopt;
    };
    if cv.len() != len {
        return if cv.len() > MAX_FAST_RECORD_FIELDS || !native.record_keys_ordered(cand) {
            GenericCandMatch::Deopt
        } else {
            GenericCandMatch::Skip
        };
    }
    let perm = match map_generic_record_keys(ck, cv, lk, sample_vals, cand, native) {
        Some(GenericKeyMap::Matched(p)) => p,
        Some(GenericKeyMap::DifferentKeys) => return GenericCandMatch::Skip,
        None => return GenericCandMatch::Deopt,
    };
    let mut fixed_match = true;
    for (l_slot, &arg) in spec.args[..len].iter().enumerate() {
        let Some(eq) = generic_fields_agree(&cv[perm[l_slot]], &sample_vals[l_slot], native) else {
            return GenericCandMatch::Deopt;
        };
        if !matches!(arg, QuorumFieldArg::Member | QuorumFieldArg::Outer) && !eq {
            fixed_match = false;
        }
    }
    if !fixed_match {
        return GenericCandMatch::Skip;
    }
    resolve_generic_bits(cv, &perm, spec, shared, native)
}

/// Cold generic scan for sets rejected by the flat scalar record index
/// (normalized sets from symmetry, non-scalar fields, or same-width multi-schema sets).
/// Deopts (`None`) on any non-record, wide record (`> 64`), or comparison/order error.
#[cold]
fn eval_quorum_cover_generic(
    set: &Value,
    raw: &[Value],
    layout: &RecordLayout,
    spec: &QuorumRecordCoverSpec,
    regs: &RegFile,
    shared: &VmShared,
    native: Native<'_>,
) -> Option<i32> {
    native.set_binding_order(set).ok()?;
    let sample_vals = materialize_generic_samples(spec, regs, shared)?;
    let sample_rec = Value::record_with_layout(layout, sample_vals.clone());
    if !native.record_keys_ordered(&sample_rec) {
        return None;
    }
    let lk = layout.keys();
    let mut present_outer = [0_u64; 64];
    let mut present_single = 0_u64;
    for cand in raw {
        match match_generic_candidate(cand, lk, &sample_vals, spec, shared, native) {
            GenericCandMatch::Hit(Some(b_bit), m_bit) => present_outer[b_bit] |= 1_u64 << m_bit,
            GenericCandMatch::Hit(None, m_bit) => present_single |= 1_u64 << m_bit,
            GenericCandMatch::Skip => {}
            GenericCandMatch::Deopt => return None,
        }
    }
    match spec.outer {
        Some((_, _, outer_mask, _)) => {
            count_outer_quorums(&present_outer, outer_mask, &spec.quorums)
        }
        None => count_single_quorums(present_single, &spec.quorums),
    }
}
