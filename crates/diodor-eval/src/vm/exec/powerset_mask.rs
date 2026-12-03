//! Pure bitmask enumeration, Hamming-1 traversal, guard filtering, and subset
//! materialization helpers for Tier 2 VM powerset iterators.

use diodor_values::{Enumeration, Native, Value};

use super::super::ir::DynPowersetGuard;
use super::super::value::{DynamicPowersetFilter, IterState, ProjectedPowersetFilter};
use super::scalar;

pub(super) fn init_bitset_powerset_iter(
    univ: u16,
    bits: u64,
    max_elems: usize,
) -> Option<IterState> {
    let count = usize::try_from(bits.count_ones()).ok()?;
    if count > max_elems {
        return None;
    }
    let mut elem_bits = [0_u8; 20];
    let mut rem = bits;
    let mut i = 0_usize;
    let mut identity = true;
    while rem != 0 {
        let bit = u8::try_from(rem.trailing_zeros()).ok()?;
        rem &= rem - 1;
        if usize::from(bit) != i {
            identity = false;
        }
        elem_bits[i] = bit;
        i += 1;
    }
    let limit = 1_u32.checked_shl(u32::try_from(count).ok()?)?;
    let count_u8 = u8::try_from(count).ok()?;
    Some(IterState::BitsetPowerSet {
        univ,
        elem_bits,
        count: count_u8,
        identity,
        min_card: 0,
        req_mask: 0,
        next_mask: 0,
        limit,
        hamming1: None,
    })
}

pub(super) fn next_bitset_powerset_bits(it: &mut IterState) -> Result<Option<(u16, u64)>, ()> {
    let IterState::BitsetPowerSet {
        univ,
        elem_bits,
        count,
        identity,
        min_card,
        req_mask,
        next_mask,
        limit,
        hamming1,
    } = it
    else {
        return Err(());
    };
    if *next_mask >= *limit {
        return Ok(None);
    }
    let mask = if let Some((center_pos, excl_center, phase)) = hamming1 {
        let Some(m) = next_hamming1_mask(
            *count,
            (*center_pos, *excl_center),
            phase,
            (*req_mask, *limit, *min_card),
        ) else {
            return Ok(None);
        };
        m
    } else {
        if *min_card > 0 {
            let mc = u32::from(*min_card);
            while *next_mask < *limit && (*next_mask).count_ones() < mc {
                *next_mask = (*next_mask + 1) | *req_mask;
            }
        }
        if *next_mask >= *limit {
            return Ok(None);
        }
        let m = *next_mask;
        *next_mask = (m + 1) | *req_mask;
        m
    };
    let bits = expand_bitset_powerset_mask(mask, *identity, elem_bits).ok_or(())?;
    Ok(Some((*univ, bits)))
}

pub(super) fn bitset_from_elem_bits(elem_bits: &[u8; 20], n: usize, identity: bool) -> u64 {
    if identity {
        return if n >= 64 { u64::MAX } else { (1_u64 << n) - 1 };
    }
    let mut out = 0_u64;
    for &bit in &elem_bits[..n] {
        out |= 1_u64 << bit;
    }
    out
}

fn next_hamming1_mask(
    count: u8,
    (center_pos, excl_center): (u32, bool),
    phase: &mut u8,
    (req_mask, limit, min_card): (u32, u32, u8),
) -> Option<u32> {
    let total = count.saturating_mul(2).saturating_add(1);
    let mc = u32::from(min_card);
    while *phase < total {
        let p = *phase;
        *phase += 1;
        let cand = match p.cmp(&count) {
            std::cmp::Ordering::Less => {
                let bit = count - 1 - p;
                if ((center_pos >> bit) & 1) == 0 {
                    continue;
                }
                center_pos ^ (1_u32 << bit)
            }
            std::cmp::Ordering::Equal => {
                if excl_center {
                    continue;
                }
                center_pos
            }
            std::cmp::Ordering::Greater => {
                let bit = p - count - 1;
                if ((center_pos >> bit) & 1) != 0 {
                    continue;
                }
                center_pos ^ (1_u32 << bit)
            }
        };
        if cand < limit && (cand & req_mask) == req_mask && cand.count_ones() >= mc {
            return Some(cand);
        }
    }
    None
}

fn expand_bitset_powerset_mask(mask: u32, identity: bool, elem_bits: &[u8; 20]) -> Option<u64> {
    if identity {
        return Some(u64::from(mask));
    }
    let mut out = 0_u64;
    let mut rem = mask;
    while rem != 0 {
        let idx = usize::try_from(rem.trailing_zeros()).ok()?;
        rem &= rem - 1;
        out |= 1_u64 << elem_bits[idx];
    }
    Some(out)
}

#[inline]
pub(super) const fn powerset_full_mask(len: usize) -> u64 {
    if len == 0 {
        0
    } else if len >= 64 {
        u64::MAX
    } else {
        (1_u64 << len) - 1
    }
}

#[inline]
pub(super) const fn min_table_popcount(mut table: u64) -> u8 {
    let mut best = 64_u32;
    while table != 0 {
        let bits = table.trailing_zeros();
        table &= table - 1;
        let c = bits.count_ones();
        if c < best {
            best = c;
        }
    }
    best.to_le_bytes()[0]
}

pub(super) fn apply_dyn_powerset_min_card(
    k: i32,
    min_card: &mut u8,
    done: &mut bool,
) -> Option<()> {
    if k > 64 {
        *done = true;
    } else if k > 0 {
        *min_card = (*min_card).max(u8::try_from(k).ok()?);
    }
    Some(())
}

pub(super) fn apply_dyn_powerset_max_card(
    k: i32,
    max_card: &mut u8,
    done: &mut bool,
) -> Option<()> {
    if k < 0 {
        *done = true;
    } else {
        *max_card = (*max_card).min(u8::try_from(k.min(64)).ok()?);
    }
    Some(())
}

const fn require_powerset_bit(bit: u64, req_mask: &mut u64, free_mask: &mut u64, done: &mut bool) {
    if ((*req_mask | *free_mask) & bit) == 0 {
        *done = true;
    } else {
        *req_mask |= bit;
        *free_mask &= !bit;
    }
}

const fn forbid_powerset_bit(bit: u64, req_mask: u64, free_mask: &mut u64, done: &mut bool) {
    if (req_mask & bit) != 0 {
        *done = true;
    } else {
        *free_mask &= !bit;
    }
}

pub(super) fn apply_dyn_powerset_elem_guard(
    kind: DynPowersetGuard,
    elems: &[Value],
    arg: &Value,
    req_mask: &mut u64,
    free_mask: &mut u64,
    done: &mut bool,
    native: Native<'_>,
) -> Option<()> {
    match kind {
        DynPowersetGuard::ReqElem => {
            if let Some(p) = find_powerset_elem_pos(elems, arg, native).ok()? {
                require_powerset_bit(1_u64 << p, req_mask, free_mask, done);
            } else {
                *done = true;
            }
        }
        DynPowersetGuard::ForbidElem => {
            if let Some(p) = find_powerset_elem_pos(elems, arg, native).ok()? {
                forbid_powerset_bit(1_u64 << p, *req_mask, free_mask, done);
            }
        }
        DynPowersetGuard::SubsetOf => {
            if arg.kind() != diodor_values::Kind::Set {
                return None;
            }
            for (p, elem) in elems.iter().enumerate() {
                if !native.contains(arg, elem).ok()? {
                    forbid_powerset_bit(1_u64 << p, *req_mask, free_mask, done);
                    if *done {
                        break;
                    }
                }
            }
        }
        DynPowersetGuard::SupersetOf => {
            if arg.kind() != diodor_values::Kind::Set {
                return None;
            }
            for need in native.enumerate(arg, Enumeration::Bindings).ok()? {
                if let Some(p) = find_powerset_elem_pos(elems, &need, native).ok()? {
                    require_powerset_bit(1_u64 << p, req_mask, free_mask, done);
                    if *done {
                        break;
                    }
                } else {
                    *done = true;
                    break;
                }
            }
        }
        _ => return None,
    }
    Some(())
}

pub(super) fn dedup_projected_attrs(
    mapped: &mut Vec<Value>,
    native: Native<'_>,
) -> Option<([u8; 64], usize)> {
    let mut elem_bits = [0_u8; 64];
    let mut distinct: Vec<Value> = Vec::with_capacity(mapped.len().min(16));
    for (i, val) in mapped.drain(..).enumerate() {
        let mut found = None;
        for (d_idx, prev) in distinct.iter().enumerate() {
            if prev.ptr_eq(&val) || scalar::fast_val_eq_inline(prev, &val, native)? {
                found = Some(d_idx);
                break;
            }
        }
        let attr_id = if let Some(id) = found {
            id
        } else {
            let id = distinct.len();
            distinct.push(val);
            id
        };
        elem_bits[i] = u8::try_from(attr_id).ok()?;
    }
    Some((elem_bits, distinct.len()))
}

pub(super) fn find_powerset_elem_pos(
    elems: &[Value],
    needle: &Value,
    native: Native<'_>,
) -> Result<Option<usize>, ()> {
    for (p, elem) in elems.iter().enumerate() {
        if elem.ptr_eq(needle) || scalar::fast_val_eq_inline(elem, needle, native).ok_or(())? {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

pub(super) fn apply_dyn_powerset_hamming1(
    elems: &[Value],
    arg: &Value,
    exclude_center: bool,
    (req_mask, free_mask, done, hamming1): (
        &mut u64,
        &mut u64,
        &mut bool,
        &mut Option<(u64, bool, u8)>,
    ),
    native: Native<'_>,
) -> Option<()> {
    if arg.kind() != diodor_values::Kind::Set {
        return None;
    }
    if hamming1.is_some() {
        return None;
    }
    let mut center_mask = 0_u64;
    let mut outside_count = 0_u32;
    for elem in native.enumerate(arg, Enumeration::Bindings).ok()? {
        if let Some(p) = find_powerset_elem_pos(elems, &elem, native).ok()? {
            center_mask |= 1_u64 << p;
        } else {
            outside_count += 1;
            if outside_count > 1 {
                *done = true;
                return Some(());
            }
        }
    }
    match outside_count {
        0 => *hamming1 = Some((center_mask, exclude_center, 0)),
        1 => {
            if (center_mask & *req_mask) == *req_mask
                && (center_mask & !(*req_mask | *free_mask)) == 0
            {
                *req_mask = center_mask;
                *free_mask = 0;
            } else {
                *done = true;
            }
        }
        _ => *done = true,
    }
    Some(())
}

fn next_dyn_hamming1_mask(
    n: usize,
    (center_mask, excl_center, phase): &mut (u64, bool, u8),
    req_mask: u64,
    free_mask: u64,
) -> Option<u64> {
    let count = u8::try_from(n).ok()?;
    let total = count.saturating_mul(2).saturating_add(1);
    let allowed = req_mask | free_mask;
    while *phase < total {
        let p = *phase;
        *phase += 1;
        let cand = match p.cmp(&count) {
            std::cmp::Ordering::Less => {
                let bit = count - 1 - p;
                if ((*center_mask >> bit) & 1) == 0 {
                    continue;
                }
                *center_mask ^ (1_u64 << bit)
            }
            std::cmp::Ordering::Equal => {
                if *excl_center {
                    continue;
                }
                *center_mask
            }
            std::cmp::Ordering::Greater => {
                let bit = p - count - 1;
                if ((*center_mask >> bit) & 1) != 0 {
                    continue;
                }
                *center_mask ^ (1_u64 << bit)
            }
        };
        if (cand & req_mask) == req_mask && (cand & !allowed) == 0 {
            return Some(cand);
        }
    }
    None
}

pub(super) fn advance_dynamic_powerset_mask(
    (elem_count, req_mask, free_mask): (usize, u64, u64),
    next_sub: &mut u64,
    done: &mut bool,
    (min_card, max_card, exclude_full, full_mask): (u8, u8, bool, u64),
    mut hamming1: Option<&mut (u64, bool, u8)>,
    filter: Option<&DynamicPowersetFilter>,
) -> Result<Option<u64>, ()> {
    while !*done {
        let mask = if let Some(h1) = hamming1.as_deref_mut() {
            let Some(m) = next_dyn_hamming1_mask(elem_count, h1, req_mask, free_mask) else {
                *done = true;
                return Ok(None);
            };
            m
        } else {
            let m = req_mask | *next_sub;
            let next = (*next_sub | !free_mask).wrapping_add(1) & free_mask;
            if next == 0 {
                *done = true;
            } else {
                *next_sub = next;
            }
            m
        };
        if exclude_full && mask == full_mask {
            continue;
        }
        let card = mask.count_ones();
        if card < u32::from(min_card) || card > u32::from(max_card) {
            continue;
        }
        if let Some(f) = filter {
            let mut rem = mask;
            let mut ubits = 0_u64;
            while rem != 0 {
                let idx = usize::try_from(rem.trailing_zeros()).map_err(|_| ())?;
                rem &= rem - 1;
                ubits |= 1_u64 << f.elem_bits[idx];
            }
            match f.kind {
                ProjectedPowersetFilter::TruthTable(table) => {
                    if ((table >> ubits) & 1) == 0 {
                        continue;
                    }
                }
                ProjectedPowersetFilter::CardBounds { min_proj, max_proj } => {
                    let pcard = ubits.count_ones();
                    if pcard < u32::from(min_proj) || pcard > u32::from(max_proj) {
                        continue;
                    }
                }
            }
        }
        return Ok(Some(mask));
    }
    Ok(None)
}

pub(super) fn materialize_powerset_subset(
    elems: &[Value],
    mask: u64,
    shared_id: u64,
    cache: &mut super::super::value::VmUpdateCache,
) -> Option<Value> {
    if mask == 0 {
        return Some(Value::empty_set());
    }
    let cap = usize::try_from(mask.count_ones()).unwrap_or(0);
    if cap <= super::super::value::MAX_BUILD_CACHE_ARITY {
        let mut refs: [&Value; super::super::value::MAX_BUILD_CACHE_ARITY] =
            [&elems[0]; super::super::value::MAX_BUILD_CACHE_ARITY];
        let mut n = 0_usize;
        let mut rem = mask;
        while rem != 0 {
            let idx = usize::try_from(rem.trailing_zeros()).ok()?;
            rem &= rem - 1;
            refs[n] = &elems[idx];
            n += 1;
        }
        let layout_key = 2_u32 << 16;
        if let Some((idx, tags, hit)) = cache.lookup_build_refs(shared_id, layout_key, &refs[..n]) {
            if let Some(s) = hit {
                return Some(s);
            }
            let out: Vec<Value> = refs[..n].iter().map(|&v| v.clone()).collect();
            let s = if n >= 2 {
                let ordered: std::sync::Arc<[Value]> = std::sync::Arc::from(out.as_slice());
                let set = Value::set(out.iter().cloned());
                cache.store_set_order(shared_id, &set, &ordered);
                set
            } else {
                Value::set(out.iter().cloned())
            };
            cache.store_build(idx, shared_id, layout_key, tags, &out, &s);
            return Some(s);
        }
    }
    let mut out = Vec::with_capacity(cap);
    let mut rem = mask;
    while rem != 0 {
        let idx = usize::try_from(rem.trailing_zeros()).ok()?;
        rem &= rem - 1;
        out.push(elems[idx].clone());
    }
    if out.len() >= 2 {
        let ordered: std::sync::Arc<[Value]> = std::sync::Arc::from(out);
        let s = Value::set(ordered.iter().cloned());
        cache.store_set_order(shared_id, &s, &ordered);
        Some(s)
    } else {
        Some(Value::set(out))
    }
}
