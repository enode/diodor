//! Big-union, unique-owner `CHOOSE`, and set-disjointness evaluation helpers
//! for the Tier 2 register VM executor.

use diodor_values::{Enumeration, Kind, Native, Origin, SetBindingOrder, Shape, Value};

use super::super::super::value::{ScalarReg, VmUpdateCache};
use super::super::borrow_or_mat;

#[inline]
fn explicit_family_comparable_cap(fam_raw: &[Value]) -> Option<usize> {
    let mut shape = 0_u8;
    let mut cap = 0_usize;
    for inner in fam_raw {
        let iraw = inner.explicit_set_raw()?;
        cap = cap.saturating_add(iraw.len());
        for elem in iraw {
            let (s, _) = super::super::scalar::fast_elem_hash(elem)?;
            if shape == 0 {
                shape = s;
            } else if shape != s {
                return None;
            }
        }
    }
    Some(cap)
}

pub(super) fn try_disjoint_big_union_except_bitset(
    regs: &super::super::super::value::RegFile,
    shared: &super::super::super::value::VmShared,
    bitset_cache: &mut super::super::super::value::BitsetBoxCache,
    update_cache: &VmUpdateCache,
    (set_reg, skip_reg, fam): (u8, u8, &Value),
    native: Native<'_>,
) -> Option<bool> {
    let fam_raw = fam.explicit_set_raw()?;
    let entry = update_cache.lookup_bitset_family_any_univ(fam, shared.id)?;
    let univ_id = entry.univ_id;
    let u = shared.universes.get(usize::from(univ_id))?;
    let moved_mask = match regs.get(set_reg) {
        ScalarReg::Bitset64 { univ, bits } if univ == univ_id => bits,
        _ => {
            let mut s_tmp = None;
            let s = borrow_or_mat(regs, shared, bitset_cache, set_reg, &mut s_tmp)?;
            let mut mask = 0_u64;
            for elem in s.explicit_set_raw()? {
                if let Some(bit) = u.bit_of_value(elem, &shared.atoms) {
                    mask |= 1_u64 << bit;
                } else if !is_exact_repr_value(elem) {
                    return None;
                }
            }
            mask
        }
    };
    if moved_mask == 0 {
        return Some(true);
    }
    let member_masks = &entry.member_masks[..usize::from(entry.member_len)];
    let other_mask = match find_bitset_family_skip_mask(
        regs,
        shared,
        bitset_cache,
        (skip_reg, univ_id, fam_raw, member_masks),
        native,
    ) {
        SkipMaskLookup::Deopt => return None,
        SkipMaskLookup::Absent => entry.union_mask,
        SkipMaskLookup::Found(sm) if entry.pairwise_disjoint => entry.union_mask ^ sm,
        SkipMaskLookup::Found(sm) => member_masks
            .iter()
            .copied()
            .filter(|&m| m != sm)
            .fold(0_u64, |a, b| a | b),
    };
    Some((moved_mask & other_mask) == 0)
}

enum SkipMaskLookup {
    Found(u64),
    Absent,
    Deopt,
}

fn find_bitset_family_skip_mask(
    regs: &super::super::super::value::RegFile,
    shared: &super::super::super::value::VmShared,
    bitset_cache: &mut super::super::super::value::BitsetBoxCache,
    (skip_reg, univ_id, fam_raw, member_masks): (u8, u16, &[Value], &[u64]),
    native: Native<'_>,
) -> SkipMaskLookup {
    if let ScalarReg::Bitset64 { univ, bits } = regs.get(skip_reg)
        && univ == univ_id
    {
        return if member_masks.contains(&bits) {
            SkipMaskLookup::Found(bits)
        } else {
            SkipMaskLookup::Absent
        };
    }
    let mut k_tmp = None;
    let Some(skip) = borrow_or_mat(regs, shared, bitset_cache, skip_reg, &mut k_tmp) else {
        return SkipMaskLookup::Deopt;
    };
    for (idx, member) in fam_raw.iter().enumerate() {
        if member.ptr_eq(skip) {
            return SkipMaskLookup::Found(member_masks[idx]);
        }
    }
    for (idx, member) in fam_raw.iter().enumerate() {
        let eq = match super::super::scalar::fast_val_eq_inline(member, skip, native) {
            Some(b) => b,
            None => match native.eq(member, skip) {
                Ok(b) => b,
                Err(_) => return SkipMaskLookup::Deopt,
            },
        };
        if eq {
            return SkipMaskLookup::Found(member_masks[idx]);
        }
    }
    SkipMaskLookup::Absent
}

#[inline]
fn is_exact_repr_value(v: &Value) -> bool {
    match v.kind() {
        Kind::Int | Kind::Bool | Kind::String | Kind::Model => true,
        Kind::Tuple => v.as_tuple().is_some_and(|items| {
            items.iter().all(|x| {
                matches!(
                    x.kind(),
                    Kind::Int | Kind::Bool | Kind::String | Kind::Model
                )
            })
        }),
        _ => false,
    }
}

pub(super) fn eval_choose_unique_owner_fast(
    cache: &mut VmUpdateCache,
    shared: &super::super::super::value::VmShared,
    family: &Value,
    elem: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if let Some(fam_raw) = family.explicit_set_raw()
        && let Some(entry) = cache.lookup_bitset_family_any_univ(family, shared.id)
        && let Some(u) = shared.universes.get(usize::from(entry.univ_id))
    {
        if let Some(bit) = u.bit_of_value(elem, &shared.atoms) {
            let b = 1_u64 << bit;
            if (entry.union_mask & b) == 0 {
                return None;
            }
            let len = usize::from(entry.member_len);
            if entry.pairwise_disjoint {
                for (idx, &m) in entry.member_masks[..len].iter().enumerate() {
                    if (m & b) != 0 {
                        return fam_raw.get(idx).cloned();
                    }
                }
                return None;
            }
            let mut owner: Option<(usize, u64)> = None;
            for (idx, &m) in entry.member_masks[..len].iter().enumerate() {
                if (m & b) != 0 {
                    match owner {
                        None => owner = Some((idx, m)),
                        Some((_, om)) if om == m => {}
                        Some(_) => return None,
                    }
                }
            }
            return owner.and_then(|(idx, _)| fam_raw.get(idx).cloned());
        }
        if is_exact_repr_value(elem) {
            return None;
        }
    }
    eval_choose_unique_owner(cache, family, elem, native)
}

pub(super) fn eval_big_union_to_bitset(
    cache: &mut VmUpdateCache,
    outer: &Value,
    shared_id: u64,
    univ_id: u16,
    univ: &super::super::super::value::Universe,
    atoms: &super::super::super::value::AtomPool,
    native: Native<'_>,
) -> Option<u64> {
    if outer.kind() != Kind::Set {
        return None;
    }
    let mut bits = 0_u64;
    if let Some(raw) = outer.explicit_set_raw() {
        if raw.len() <= super::super::super::value::BITSET_FAMILY_INLINE_MEMBERS
            && let Some(entry) =
                cache.get_or_build_bitset_family(outer, raw, shared_id, univ_id, univ, atoms)
        {
            return Some(entry.union_mask);
        }
        if raw.len() >= 2
            && raw.len() <= 64
            && let Some(entry) = cache.get_or_build_family_cov_index(
                outer,
                raw,
                super::super::scalar::fast_elem_hash,
                |a, b| super::super::scalar::fast_val_eq_inline(a, b, native),
            )
        {
            for (_, v) in &entry.atoms {
                let bit = univ.bit_of_value(v, atoms)?;
                bits |= 1_u64 << bit;
            }
            return Some(bits);
        }
        for inner in raw {
            if let Some(in_raw) = inner.explicit_set_raw() {
                for elem in in_raw {
                    let bit = univ.bit_of_value(elem, atoms)?;
                    bits |= 1_u64 << bit;
                }
            } else {
                if inner.kind() != Kind::Set {
                    return None;
                }
                for elem in native.enumerate(inner, Enumeration::Bindings).ok()? {
                    let bit = univ.bit_of_value(&elem, atoms)?;
                    bits |= 1_u64 << bit;
                }
            }
        }
        return Some(bits);
    }
    for inner in native.enumerate(outer, Enumeration::Bindings).ok()? {
        if inner.kind() != Kind::Set {
            return None;
        }
        for elem in native.enumerate(&inner, Enumeration::Bindings).ok()? {
            let bit = univ.bit_of_value(&elem, atoms)?;
            bits |= 1_u64 << bit;
        }
    }
    Some(bits)
}

/// Whether an interval has so many elements that they should not be listed
/// before they are needed. The interpreter pays for each of them.
pub(super) fn is_long_interval(set: &Value) -> bool {
    set.interval_bounds()
        .is_some_and(|(low, high)| i64::from(high) - i64::from(low) > 1 << 16)
}

pub(super) fn eval_big_union(
    cache: &mut VmUpdateCache,
    outer: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let made = list_big_union(cache, outer, native)?;
    // TLC lists the result only if it lists all of the sets, and an interval is
    // not a list.
    let is_list = |set: &Value| set.origin().is_listed() && set.interval_bounds().is_none();
    let raw = outer.explicit_set_raw().unwrap_or_default();
    if is_list(outer) && raw.iter().all(is_list) {
        return Some(made);
    }
    Some(made.with_origin(Origin::LAZY))
}

fn list_big_union(cache: &mut VmUpdateCache, outer: &Value, native: Native<'_>) -> Option<Value> {
    if outer.kind() != Kind::Set {
        return None;
    }
    if let Some(raw) = outer.explicit_set_raw() {
        // The interpreter keeps what TLC does not list.
        if raw.iter().any(|inner| inner.origin().converts()) {
            return None;
        }
        if raw.len() >= 2
            && raw.len() <= 64
            && let Some(entry) = cache.get_or_build_family_cov_index(
                outer,
                raw,
                super::super::scalar::fast_elem_hash,
                |a, b| super::super::scalar::fast_val_eq_inline(a, b, native),
            )
        {
            return merged(entry.atoms.iter().map(|(_, v)| v.clone()).collect());
        }
        if let Some(cap) = explicit_family_comparable_cap(raw) {
            let mut out = Vec::with_capacity(cap);
            for inner in raw {
                out.extend_from_slice(inner.explicit_set_raw()?);
            }
            return merged(out);
        }
    }
    let mut out = Vec::new();
    for inner in native.enumerate(outer, Enumeration::Bindings).ok()? {
        if inner.kind() != Kind::Set || is_long_interval(&inner) {
            return None;
        }
        out.extend(native.enumerate(&inner, Enumeration::Bindings).ok()?);
    }
    merged(out)
}

/// The union, unless TLC could meet an error when it compares its elements.
fn merged(elements: Vec<Value>) -> Option<Value> {
    Shape::accepts_all(&elements).then(|| Value::set(elements))
}

pub(super) fn eval_choose_unique_owner(
    cache: &mut VmUpdateCache,
    family: &Value,
    elem: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if family.kind() != Kind::Set {
        return None;
    }
    let fam_raw = family.explicit_set_raw()?;
    let entry = cache.get_or_build_family_cov_index(
        family,
        fam_raw,
        super::super::scalar::fast_elem_hash,
        |a, b| super::super::scalar::fast_val_eq_inline(a, b, native),
    )?;
    let kind_tag = entry.kind_tag?;
    let (tag, h) = super::super::scalar::fast_elem_hash(elem)?;
    if tag != kind_tag {
        return None;
    }
    let slot_mask = entry.atom_slots.len().saturating_sub(1);
    let mut idx = usize::try_from(h).unwrap_or(0) & slot_mask;
    while entry.atom_slots[idx] != u8::MAX {
        let slot = entry.atom_slots[idx];
        let (ah, ref av) = entry.atoms[usize::from(slot)];
        if ah == h && super::super::scalar::fast_val_eq_inline(av, elem, native)? {
            let owners = entry.atom_owners[usize::from(slot)];
            if owners.is_power_of_two() {
                let member_idx = usize::try_from(owners.trailing_zeros()).ok()?;
                return fam_raw.get(member_idx).cloned();
            }
            return None;
        }
        idx = (idx + 1) & slot_mask;
    }
    None
}

/// Whether TLC can convert the elements of `items` to test them against `set`.
/// The interpreter finds the first one that it cannot.
fn converts_all(set: &Value, items: &Value, native: Native<'_>) -> bool {
    !set.origin().converts()
        || items
            .explicit_set_raw()
            .is_some_and(|raw| raw.iter().all(|item| native.test_absent(set, item).is_ok()))
}

pub(super) fn eval_set_disjoint(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if lhs.kind() != Kind::Set || rhs.kind() != Kind::Set {
        return None;
    }
    if !converts_all(lhs, rhs, native) || !converts_all(rhs, lhs, native) {
        return None;
    }
    if let (Some(lraw), Some(rraw)) = (lhs.explicit_set_raw(), rhs.explicit_set_raw()) {
        if lraw.is_empty() || rraw.is_empty() {
            return Some(true);
        }
        if lraw.len().saturating_mul(rraw.len()) <= 64 {
            if let Some(disjoint) = eval_explicit_sets_disjoint_fast(lraw, rraw, native) {
                return Some(disjoint);
            }
        } else {
            let (small_raw, big_val, big_raw) = if lraw.len() <= rraw.len() {
                (lraw, rhs, rraw)
            } else {
                (rraw, lhs, lraw)
            };
            if let Some(disjoint) =
                eval_explicit_sets_disjoint_indexed(cache, small_raw, big_val, big_raw, native)
            {
                return Some(disjoint);
            }
        }
    }
    match native.set_binding_order(lhs).ok()? {
        SetBindingOrder::Interval { low, high } => {
            if low <= high && high == i32::MAX {
                return None;
            }
            let mut cur = low;
            while cur <= high {
                if native.contains(rhs, &Value::int(cur)).ok()? {
                    return Some(false);
                }
                if cur == high {
                    break;
                }
                cur += 1;
            }
        }
        SetBindingOrder::Identity(raw) => {
            for elem in raw {
                if native.contains(rhs, elem).ok()? {
                    return Some(false);
                }
            }
        }
        SetBindingOrder::Indexed { raw, order } => {
            for &pos in order.iter() {
                if native.contains(rhs, &raw[pos]).ok()? {
                    return Some(false);
                }
            }
        }
    }
    Some(true)
}

#[inline]
fn eval_explicit_sets_disjoint_fast(
    lraw: &[Value],
    rraw: &[Value],
    native: Native<'_>,
) -> Option<bool> {
    for a in lraw {
        for b in rraw {
            if super::super::scalar::fast_val_eq_inline(a, b, native)? {
                return Some(false);
            }
        }
    }
    Some(true)
}

#[inline]
fn eval_explicit_sets_disjoint_indexed(
    cache: &mut VmUpdateCache,
    small_raw: &[Value],
    big_val: &Value,
    big_raw: &[Value],
    native: Native<'_>,
) -> Option<bool> {
    let index = cache.get_or_build_elem_set_index(
        big_val,
        big_raw,
        super::super::scalar::fast_elem_hash,
    )?;
    let mask = index.mask;
    let shape = index.shape;
    for elem in small_raw {
        let (sh, h) = super::super::scalar::fast_elem_hash(elem)?;
        if sh != shape {
            return None;
        }
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps <= mask {
            let entry = index.slots[probe];
            if entry == 0 {
                break;
            }
            let cand = &big_raw[usize::try_from(entry - 1).ok()?];
            if cand.ptr_eq(elem) || super::super::scalar::fast_val_eq_inline(cand, elem, native)? {
                return Some(false);
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
    }
    Some(true)
}

pub(super) fn eval_set_disjoint_big_union(
    cache: &mut VmUpdateCache,
    set: &Value,
    family: &Value,
    native: Native<'_>,
) -> Option<bool> {
    // The interpreter still compares the elements of the union.
    if set.kind() != Kind::Set || family.kind() != Kind::Set || set.is_empty_set() {
        return None;
    }
    if let Some(fam_raw) = family.explicit_set_raw()
        && explicit_family_comparable_cap(fam_raw).is_some()
    {
        for inner in fam_raw {
            if !eval_set_disjoint(cache, set, inner, native)? {
                return Some(false);
            }
        }
        return Some(true);
    }
    let fam_order = native.set_binding_order(family).ok()?;
    let SetBindingOrder::Identity(fam_raw) = fam_order else {
        // Deopt only for intervals; Indexed explicit sets are handled below.
        let SetBindingOrder::Indexed { raw, order } = fam_order else {
            return None;
        };
        for &pos in order.iter() {
            if raw[pos].kind() != Kind::Set {
                return None;
            }
        }
        for &pos in order.iter() {
            if !eval_set_disjoint(cache, set, &raw[pos], native)? {
                return Some(false);
            }
        }
        return Some(true);
    };
    // Validate every member of `family` is a set so errors match `UNION family` eagerly.
    for inner in fam_raw {
        if inner.kind() != Kind::Set {
            return None;
        }
    }
    for inner in fam_raw {
        if !eval_set_disjoint(cache, set, inner, native)? {
            return Some(false);
        }
    }
    Some(true)
}

pub(super) fn eval_set_disjoint_big_union_except(
    cache: &mut VmUpdateCache,
    set: &Value,
    family: &Value,
    skip: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if set.kind() != Kind::Set || family.kind() != Kind::Set {
        return None;
    }
    if let (Some(set_raw), Some(fam_raw)) = (set.explicit_set_raw(), family.explicit_set_raw())
        && let Some(entry) = cache.get_or_build_family_cov_index(
            family,
            fam_raw,
            super::super::scalar::fast_elem_hash,
            |a, b| super::super::scalar::fast_val_eq_inline(a, b, native),
        )
        && let Some(disjoint) = eval_disjoint_with_cov_index(entry, fam_raw, set_raw, skip, native)
    {
        return Some(disjoint);
    }
    eval_set_disjoint_big_union_except_fallback(cache, set, family, skip, native)
}

fn eval_disjoint_with_cov_index(
    entry: &super::super::super::value::FamilyCovIndexEntry,
    fam_raw: &[Value],
    set_raw: &[Value],
    skip: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if !entry.unique_members {
        return None;
    }
    let mut skip_mask = 0_u64;
    let mut found = false;
    for (idx, member) in fam_raw.iter().enumerate() {
        if member.ptr_eq(skip) {
            skip_mask = entry.member_masks[idx];
            found = true;
            break;
        }
    }
    if !found {
        for (idx, member) in fam_raw.iter().enumerate() {
            let eq = match super::super::scalar::fast_val_eq_inline(member, skip, native) {
                Some(b) => b,
                None => native.eq(member, skip).ok()?,
            };
            if eq {
                skip_mask = entry.member_masks[idx];
                break;
            }
        }
    }
    let excl_mask = entry.multiple | (entry.covered & !skip_mask);
    if excl_mask == 0 {
        return Some(true);
    }
    let kind_tag = entry.kind_tag?;
    let slot_mask = entry.atom_slots.len().saturating_sub(1);
    for elem in set_raw {
        let (tag, h) = super::super::scalar::fast_elem_hash(elem)?;
        if tag != kind_tag {
            return None;
        }
        let mut idx = usize::try_from(h).unwrap_or(0) & slot_mask;
        while entry.atom_slots[idx] != u8::MAX {
            let slot = entry.atom_slots[idx];
            let (ah, ref av) = entry.atoms[usize::from(slot)];
            if ah == h && super::super::scalar::fast_val_eq_inline(av, elem, native)? {
                if (excl_mask & (1_u64 << slot)) != 0 {
                    return Some(false);
                }
                break;
            }
            idx = (idx + 1) & slot_mask;
        }
    }
    Some(true)
}

fn eval_set_disjoint_big_union_except_fallback(
    cache: &mut VmUpdateCache,
    set: &Value,
    family: &Value,
    skip: &Value,
    native: Native<'_>,
) -> Option<bool> {
    let fam_raw = match native.set_binding_order(family).ok()? {
        SetBindingOrder::Identity(raw) | SetBindingOrder::Indexed { raw, .. } => raw,
        SetBindingOrder::Interval { .. } => return None,
    };
    let mut skip_flags = 0_u64;
    let use_flags = fam_raw.len() <= 64;
    for (idx, inner) in fam_raw.iter().enumerate() {
        let is_skip = if inner.ptr_eq(skip) {
            true
        } else {
            match super::super::scalar::fast_val_eq_inline(inner, skip, native) {
                Some(b) => b,
                None => native.eq(inner, skip).ok()?,
            }
        };
        if is_skip {
            if use_flags {
                skip_flags |= 1_u64 << idx;
            }
            continue;
        }
        if inner.kind() != Kind::Set {
            return None;
        }
    }
    for (idx, inner) in fam_raw.iter().enumerate() {
        let is_skip = if use_flags {
            (skip_flags & (1_u64 << idx)) != 0
        } else if inner.ptr_eq(skip) {
            true
        } else {
            match super::super::scalar::fast_val_eq_inline(inner, skip, native) {
                Some(b) => b,
                None => native.eq(inner, skip).ok()?,
            }
        };
        if is_skip {
            continue;
        }
        if !eval_set_disjoint(cache, set, inner, native)? {
            return Some(false);
        }
    }
    Some(true)
}
