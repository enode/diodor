//! Structural index builders for bitset families, family coverage, DAG
//! reachability, pair-edge tables, and set-order hashing in [`VmUpdateCache`].

use diodor_values::Value;

use super::update_cache::{
    BITSET_FAMILY_INLINE_MEMBERS, BitsetFamilyEntry, DagReachEntry, FamilyCovIndexEntry,
    PairEdgeIndexEntry, PairSrcRangeEntry, PairSrcUnorderedEntry, VertLookup,
};
use super::{AtomPool, SET_ORDER_CACHE_MASK, UnivId, Universe};

pub(super) fn build_bitset_family_entry(
    family: &Value,
    raw: &[Value],
    shared_id: u64,
    univ_id: UnivId,
    univ: &Universe,
    atoms: &AtomPool,
) -> Option<BitsetFamilyEntry> {
    let mut member_masks = [0_u64; BITSET_FAMILY_INLINE_MEMBERS];
    let mut union_mask = 0_u64;
    let mut pairwise_disjoint = true;
    for (idx, inner) in raw.iter().enumerate() {
        let inner_raw = inner.explicit_set_raw()?;
        let mut mask = 0_u64;
        for elem in inner_raw {
            let bit = univ.bit_of_value(elem, atoms)?;
            mask |= 1_u64 << bit;
        }
        if (union_mask & mask) != 0 {
            pairwise_disjoint = false;
        }
        union_mask |= mask;
        member_masks[idx] = mask;
    }
    Some(BitsetFamilyEntry {
        family: family.clone(),
        shared_id,
        univ_id,
        union_mask,
        pairwise_disjoint,
        member_len: u8::try_from(raw.len()).ok()?,
        member_masks,
    })
}

const FAMILY_ATOM_SLOTS: usize = 128;
const FAMILY_ATOM_MASK: usize = FAMILY_ATOM_SLOTS - 1;

pub(super) fn build_family_cov_index_entry(
    family: &Value,
    raw: &[Value],
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    val_eq: impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<FamilyCovIndexEntry> {
    if raw.len() > 64 {
        return None;
    }
    let mut kind_tag: Option<u8> = None;
    let mut atoms: Vec<(u64, Value)> = Vec::new();
    let mut atom_slots = vec![u8::MAX; FAMILY_ATOM_SLOTS];
    let mut atom_owners: Vec<u64> = Vec::new();
    let mut member_masks = Vec::with_capacity(raw.len());
    let mut covered = 0_u64;
    let mut multiple = 0_u64;
    for (member_idx, inner) in raw.iter().enumerate() {
        let inner_raw = inner.explicit_set_raw()?;
        let member_bit = 1_u64 << member_idx;
        let mut mask = 0_u64;
        for elem in inner_raw {
            let (tag, h) = elem_hash(elem)?;
            if let Some(kt) = kind_tag {
                if kt != tag {
                    return None;
                }
            } else {
                kind_tag = Some(tag);
            }
            let bit = intern_family_atom(&mut atoms, &mut atom_slots, h, elem, &val_eq)?;
            let atom_idx = usize::from(bit);
            if atom_idx == atom_owners.len() {
                atom_owners.push(member_bit);
            } else {
                atom_owners[atom_idx] |= member_bit;
            }
            mask |= 1_u64 << bit;
        }
        multiple |= covered & mask;
        covered |= mask;
        member_masks.push(mask);
    }
    let unique_members = member_masks_unique(&member_masks);
    Some(FamilyCovIndexEntry {
        family: family.clone(),
        kind_tag,
        covered,
        multiple,
        unique_members,
        atoms: atoms.into_boxed_slice(),
        atom_slots: atom_slots.into_boxed_slice(),
        atom_owners: atom_owners.into_boxed_slice(),
        member_masks: member_masks.into_boxed_slice(),
    })
}

fn member_masks_unique(member_masks: &[u64]) -> bool {
    for (i, &mi) in member_masks.iter().enumerate() {
        if member_masks[(i + 1)..].contains(&mi) {
            return false;
        }
    }
    true
}

fn intern_family_atom(
    atoms: &mut Vec<(u64, Value)>,
    slots: &mut [u8],
    h: u64,
    elem: &Value,
    val_eq: &impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<u8> {
    let mut idx = usize::try_from(h).unwrap_or(0) & FAMILY_ATOM_MASK;
    while slots[idx] != u8::MAX {
        let slot = slots[idx];
        let (ah, ref av) = atoms[usize::from(slot)];
        if ah == h && val_eq(av, elem)? {
            return Some(slot);
        }
        idx = (idx + 1) & FAMILY_ATOM_MASK;
    }
    if atoms.len() >= 64 {
        return None;
    }
    let bit = u8::try_from(atoms.len()).ok()?;
    atoms.push((h, elem.clone()));
    slots[idx] = bit;
    Some(bit)
}

pub(super) fn build_dag_reach_entry(
    (verts, verts_raw, norm_to_raw): (&Value, &[Value], Box<[u8]>),
    (edges, edges_raw): (&Value, &[Value]),
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    val_eq: impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<DagReachEntry> {
    let n = norm_to_raw.len();
    if n == 0 || n > 64 {
        return None;
    }
    let cap = (n * 2).next_power_of_two().max(16);
    let mask = cap - 1;
    let mut vert_slots = vec![0_u8; cap].into_boxed_slice();
    let mut shape = 0_u8;
    for (norm_pos, &raw_u8) in norm_to_raw.iter().enumerate() {
        let v = verts_raw.get(usize::from(raw_u8))?;
        let (s, h) = elem_hash(v)?;
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return None;
        }
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while vert_slots[probe] != 0 && steps < cap {
            probe = (probe + 1) & mask;
            steps += 1;
        }
        if vert_slots[probe] != 0 {
            return None;
        }
        vert_slots[probe] = u8::try_from(norm_pos + 1).ok()?;
    }
    let entry_stub = DagReachEntry {
        verts: verts.clone(),
        edges: edges.clone(),
        shape,
        mask,
        norm_to_raw,
        vert_slots,
        reach: Box::default(),
    };
    let adj = build_dag_adj(&entry_stub, verts_raw, edges_raw, elem_hash, &val_eq)?;
    let reach = compute_dag_reach_rows(&adj[..n])?;
    Some(DagReachEntry {
        reach,
        ..entry_stub
    })
}

fn build_dag_adj(
    entry: &DagReachEntry,
    verts_raw: &[Value],
    edges_raw: &[Value],
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    val_eq: &impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<[u64; 64]> {
    let mut adj = [0_u64; 64];
    for e in edges_raw {
        let items = e.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        let (s0, h0) = elem_hash(&items[0])?;
        let (s1, h1) = elem_hash(&items[1])?;
        if s0 != entry.shape || s1 != entry.shape {
            return None;
        }
        let VertLookup::Found(src_idx) = entry.lookup_vert(verts_raw, &items[0], h0, val_eq) else {
            return None;
        };
        match entry.lookup_vert(verts_raw, &items[1], h1, val_eq) {
            VertLookup::Found(dst_idx) => adj[src_idx] |= 1_u64 << dst_idx,
            VertLookup::Missing => {}
            VertLookup::Deopt => return None,
        }
    }
    Some(adj)
}

fn compute_dag_reach_rows(adj: &[u64]) -> Option<Box<[u64]>> {
    let n = adj.len();
    let mut remaining: u64 = if n == 64 { u64::MAX } else { (1_u64 << n) - 1 };
    let mut reach = vec![0_u64; n].into_boxed_slice();
    while remaining != 0 {
        let mut progress = false;
        let mut rem = remaining;
        while rem != 0 {
            let u = usize::try_from(rem.trailing_zeros()).ok()?;
            rem &= rem - 1;
            if (adj[u] & remaining) == 0 {
                let mut r = adj[u];
                let mut kids = adj[u];
                while kids != 0 {
                    let c = usize::try_from(kids.trailing_zeros()).ok()?;
                    kids &= kids - 1;
                    r |= reach[c];
                }
                reach[u] = r;
                remaining &= !(1_u64 << u);
                progress = true;
            }
        }
        if !progress {
            return None;
        }
    }
    Some(reach)
}

pub(super) fn build_pair_src_unordered_entry(
    set: &Value,
    raw: &[Value],
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    val_eq: impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<PairSrcUnorderedEntry> {
    if raw.is_empty() || raw.len() >= usize::from(u16::MAX) {
        return None;
    }
    let cap = (raw.len().saturating_mul(2)).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut slots = vec![(0_u16, 0_u16); cap].into_boxed_slice();
    let mut next = vec![(0_u16, 0_u16); raw.len()].into_boxed_slice();
    let (mut src_shape, mut dst_shape) = (0_u8, 0_u8);
    for (pos, elem) in raw.iter().enumerate() {
        let items = elem.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        let (s0, h0) = elem_hash(&items[0])?;
        let (s1, _) = elem_hash(&items[1])?;
        if src_shape == 0 {
            src_shape = s0;
            dst_shape = s1;
        } else if src_shape != s0 || dst_shape != s1 {
            return None;
        }
        let mut probe = usize::try_from(h0).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps < cap {
            let (rep, head) = slots[probe];
            if rep == 0 {
                let p1 = u16::try_from(pos + 1).ok()?;
                next[pos] = (u16::try_from(pos).ok()?, 0);
                slots[probe] = (p1, p1);
                break;
            }
            let rep_src = &raw[usize::from(rep - 1)].as_tuple()?[0];
            if rep_src.ptr_eq(&items[0]) || val_eq(rep_src, &items[0])? {
                let p1 = u16::try_from(pos + 1).ok()?;
                next[pos] = (u16::try_from(pos).ok()?, head);
                slots[probe] = (rep, p1);
                break;
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
        if steps >= cap {
            return None;
        }
    }
    Some(PairSrcUnorderedEntry {
        set: set.clone(),
        shape: src_shape,
        mask,
        slots,
        next,
    })
}

pub(super) fn build_pair_src_range_entry(
    set: &Value,
    raw: &[Value],
    order: Option<&[usize]>,
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    val_eq: impl Fn(&Value, &Value) -> Option<bool>,
) -> Option<PairSrcRangeEntry> {
    let len = order.map_or(raw.len(), <[usize]>::len);
    if len == 0 || len >= usize::from(u16::MAX) {
        return None;
    }
    let at = |i: usize| -> Option<&Value> { raw.get(order.map_or(i, |o| o[i])) };
    let cap = (len.saturating_mul(2)).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut slots = vec![(0_u16, 0_u16); cap].into_boxed_slice();
    let mut shape = 0_u8;
    let mut i = 0_usize;
    while i < len {
        let items = at(i)?.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        let src = &items[0];
        let (s, h) = elem_hash(src)?;
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return None;
        }
        let start = i;
        i += 1;
        while i < len {
            let next_items = at(i)?.as_tuple()?;
            if next_items.len() != 2 {
                return None;
            }
            if next_items[0].ptr_eq(src) || val_eq(&next_items[0], src)? {
                i += 1;
            } else {
                break;
            }
        }
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while slots[probe].0 != 0 && steps < cap {
            probe = (probe + 1) & mask;
            steps += 1;
        }
        if slots[probe].0 != 0 {
            return None;
        }
        slots[probe] = (u16::try_from(start + 1).ok()?, u16::try_from(i).ok()?);
    }
    Some(PairSrcRangeEntry {
        set: set.clone(),
        shape,
        mask,
        slots,
    })
}

pub(super) fn build_pair_edge_index_entry(
    set: &Value,
    raw: &[Value],
    pair_hash: impl Fn(&Value, &Value) -> Option<(u8, u64)>,
) -> Option<PairEdgeIndexEntry> {
    let cap = (raw.len().saturating_mul(2)).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut slots = vec![0_u32; cap].into_boxed_slice();
    let mut shape = 0_u8;
    for (pos, elem) in raw.iter().enumerate() {
        let items = elem.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        let (s, h) = pair_hash(&items[0], &items[1])?;
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return None;
        }
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while slots[probe] != 0 && steps < cap {
            probe = (probe + 1) & mask;
            steps += 1;
        }
        if slots[probe] != 0 {
            return None;
        }
        slots[probe] = u32::try_from(pos + 1).ok()?;
    }
    Some(PairEdgeIndexEntry {
        set: set.clone(),
        shape,
        mask,
        slots,
    })
}

pub(super) fn build_elem_set_index_entry(
    set: &Value,
    raw: &[Value],
    elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
) -> Option<PairEdgeIndexEntry> {
    let cap = (raw.len().saturating_mul(2)).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut slots = vec![0_u32; cap].into_boxed_slice();
    let mut shape = 0_u8;
    for (pos, elem) in raw.iter().enumerate() {
        let (s, h) = elem_hash(elem)?;
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return None;
        }
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while slots[probe] != 0 && steps < cap {
            probe = (probe + 1) & mask;
            steps += 1;
        }
        if slots[probe] != 0 {
            return None;
        }
        slots[probe] = u32::try_from(pos + 1).ok()?;
    }
    Some(PairEdgeIndexEntry {
        set: set.clone(),
        shape,
        mask,
        slots,
    })
}

#[inline]
pub(crate) fn record_scalar_kind_u8(v: &Value) -> u8 {
    match v.kind() {
        diodor_values::Kind::Int => 1,
        diodor_values::Kind::Bool => 2,
        diodor_values::Kind::String => 3,
        diodor_values::Kind::Model if v.model_type() == Some(diodor_values::ModelType::Untyped) => {
            4
        }
        _ => 0,
    }
}

#[inline]
fn record_scalar_kind_tag(v: &Value) -> Option<u64> {
    let k = record_scalar_kind_u8(v);
    (k != 0).then(|| u64::from(k))
}

#[inline]
pub(crate) fn fast_scalar_eq_same_kind(a: &Value, b: &Value, kind_tag: u8) -> bool {
    match kind_tag {
        1 => a.as_int() == b.as_int(),
        2 => a.as_bool() == b.as_bool(),
        3 => a.ptr_eq(b) || a.as_str() == b.as_str(),
        4 => a.ptr_eq(b) || a.model_name() == b.model_name(),
        _ => false,
    }
}

pub(super) fn compute_record_field_perm(sample: &Value, elem: &Value) -> Option<[u8; 8]> {
    let (sk, _, _) = sample.as_record_parts()?;
    let (ek, _, _) = elem.as_record_parts()?;
    if sk.len() != ek.len() || sk.len() > 8 {
        return None;
    }
    let mut perm = [0_u8; 8];
    for (i, s_key) in sk.iter().enumerate() {
        let s_str = s_key.as_str()?;
        let pos = ek.iter().position(|e_key| e_key.as_str() == Some(s_str))?;
        perm[i] = u8::try_from(pos).ok()?;
    }
    Some(perm)
}

/// For a non-empty record whose field values are all safe scalars (`Int`,
/// `Bool`, `String`, or untyped model values), returns order-independent
/// `(domain_sig, kind_sig)`. Returns `None` otherwise.
#[inline]
pub(crate) fn record_schema_sig(v: &Value) -> Option<(u64, u64)> {
    let (_, vals, key_hashes) = v.as_record_parts()?;
    if vals.is_empty() {
        return None;
    }
    let mut dom_acc = 0_u64;
    let mut kind_acc = 0_u64;
    for (&kh, fv) in key_hashes.iter().zip(vals.iter()) {
        let ktag = record_scalar_kind_tag(fv)?;
        let d_mix = (kh ^ (kh >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        dom_acc = dom_acc.wrapping_add(d_mix);
        let k_pair =
            kh.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ktag.wrapping_mul(0x517c_c1b7_2722_0a95);
        let k_mix = (k_pair ^ (k_pair >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
        kind_acc = kind_acc.wrapping_add(k_mix);
    }
    let len_mix = u64::try_from(vals.len())
        .ok()?
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    Some((dom_acc ^ len_mix, kind_acc ^ len_mix))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecordSchemaMatch {
    SameOrder,
    Permuted,
    Mismatch,
}

/// Exact (collision-free) comparison of two scalar records' field names and
/// per-field scalar kinds, distinguishing matching storage order from permuted order.
#[inline]
pub(crate) fn record_match_domain_and_kinds(a: &Value, b: &Value) -> RecordSchemaMatch {
    let (Some((ak, av, _)), Some((bk, bv, _))) = (a.as_record_parts(), b.as_record_parts()) else {
        return RecordSchemaMatch::Mismatch;
    };
    if av.len() != bv.len() {
        return RecordSchemaMatch::Mismatch;
    }
    let same_order = std::ptr::eq(ak.as_ptr(), bk.as_ptr())
        || ak
            .iter()
            .zip(bk.iter())
            .all(|(x, y)| x.ptr_eq(y) || (x.as_str().is_some() && x.as_str() == y.as_str()));
    if same_order {
        return if av
            .iter()
            .zip(bv.iter())
            .all(|(x, y)| record_scalar_kind_tag(x) == record_scalar_kind_tag(y))
        {
            RecordSchemaMatch::SameOrder
        } else {
            RecordSchemaMatch::Mismatch
        };
    }
    let permuted = ak.iter().zip(av.iter()).all(|(k, v)| {
        let Some(ks) = k.as_str() else {
            return false;
        };
        let kt = record_scalar_kind_tag(v);
        bk.iter()
            .zip(bv.iter())
            .any(|(ok, ov)| ok.as_str() == Some(ks) && record_scalar_kind_tag(ov) == kt)
    });
    if permuted {
        RecordSchemaMatch::Permuted
    } else {
        RecordSchemaMatch::Mismatch
    }
}

fn build_record_set_schema(
    dom_sig: u64,
    kind_sig: u64,
    pos: usize,
    elem: &Value,
    vals: &[Value],
) -> Option<super::update_cache::RecordSetSchema> {
    let mut field_kinds = [0_u8; 8];
    if vals.len() <= 8 {
        for (slot, fv) in field_kinds.iter_mut().zip(vals.iter()) {
            *slot = record_scalar_kind_u8(fv);
        }
    }
    Some(super::update_cache::RecordSetSchema {
        dom_sig,
        kind_sig,
        sample_idx: pos,
        sample_domain_addr: elem.record_domain_addr()?,
        field_kinds,
        perm_domains: Vec::new(),
        same_order_domains: Vec::new(),
    })
}

pub(super) fn build_record_set_index_entry(
    set: &Value,
    raw: &[Value],
) -> Option<super::update_cache::RecordSetIndexEntry> {
    if set.is_normalized_explicit_set() {
        return None;
    }
    let mut schemas: Vec<super::update_cache::RecordSetSchema> = Vec::new();
    let mut len_mask = 0_u64;
    for (pos, elem) in raw.iter().enumerate() {
        let (dom_sig, kind_sig) = record_schema_sig(elem)?;
        let (_, vals, _) = elem.as_record_parts()?;
        let len_bit = 1_u64.checked_shl(u32::try_from(vals.len()).ok()?)?;
        if let Some(existing) = schemas.iter().find(|s| s.dom_sig == dom_sig) {
            if existing.kind_sig != kind_sig
                || record_match_domain_and_kinds(&raw[existing.sample_idx], elem)
                    != RecordSchemaMatch::SameOrder
            {
                return None;
            }
        } else {
            if schemas.len() >= 16 || (len_mask & len_bit) != 0 {
                return None;
            }
            len_mask |= len_bit;
            schemas.push(build_record_set_schema(dom_sig, kind_sig, pos, elem, vals)?);
        }
    }
    let cap = (raw.len().saturating_mul(2)).next_power_of_two().max(32);
    let mask = cap - 1;
    let mut slots = vec![0_u32; cap].into_boxed_slice();
    for (pos, elem) in raw.iter().enumerate() {
        let h = diodor_values::fast_hash_value(elem);
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut inserted = false;
        for _ in 0..cap {
            if slots[probe] == 0 {
                slots[probe] = u32::try_from(pos + 1).ok()?;
                inserted = true;
                break;
            }
            probe = (probe + 1) & mask;
        }
        if !inserted {
            return None;
        }
    }
    Some(super::update_cache::RecordSetIndexEntry {
        set: set.clone(),
        mask,
        slots,
        schemas: schemas.into_boxed_slice(),
        len_mask,
    })
}

#[inline]
pub(super) fn set_order_slot(shared_id: u64, set_addr: usize) -> usize {
    let a = u64::try_from(set_addr).unwrap_or(0);
    let h = shared_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(a.wrapping_mul(0x517c_c1b7_2722_0a95));
    let mask = u64::try_from(SET_ORDER_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}
