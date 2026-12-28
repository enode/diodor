use std::cmp::Ordering;
use std::sync::Arc;

use crate::key::{hash_int_scalar, range_key, tag};
use crate::{IntRange, MapData, Repr, SetData, TextData, Value};

use super::apply::check_rank_function_domain;
use super::cache::{
    ChildSummary, PermHashCacheEntry, RANK_DOMAIN_CACHE_SIZE, RankDomainCacheEntry,
    SubvalueCacheEntry, SubvalueSummary, finish_subvalue_summary_in, lookup_perm_hash_cache_in,
    lookup_rank_domain_in, lookup_sig_fixed, lookup_subvalue_summary, store_perm_hash_cache_in,
    try_cached_fixed_summary_in,
};
use super::group::{FastPermCtx, OrbitInfo};
use super::{SymmetryError, check_key_depth, spend, storage_id};

const INLINE_SORT_CAP: usize = 32;
const INSERTION_SORT_LIMIT: usize = 16;

#[derive(Clone, Copy)]
pub(super) struct PermRef<'a> {
    pub(super) perm_idx: usize,
    pub(super) table: &'a [u8],
    pub(super) inv_table: &'a [u8],
}

impl<'a> PermRef<'a> {
    #[inline]
    pub(super) fn from_orbit(orbit: &'a OrbitInfo, perm_idx: usize) -> Self {
        Self {
            perm_idx,
            table: orbit.perm_table(perm_idx),
            inv_table: orbit.inv_perm_table(perm_idx),
        }
    }
}

#[inline]
pub(super) fn mix_slot_hash(slot: usize, h: u64) -> u64 {
    let s = u64::try_from(slot).unwrap_or(0).wrapping_add(1);
    let mut x = h ^ s.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

#[inline]
pub(super) fn unmix_slot_hash(slot: usize, mixed: u64) -> u64 {
    let mut x = mixed ^ (mixed >> 27);
    x ^= x >> 54;
    x = x.wrapping_mul(0x96de_1b17_3f11_9089);
    x ^= x >> 30;
    x ^= x >> 60;
    let s = u64::try_from(slot).unwrap_or(0).wrapping_add(1);
    x ^ s.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[inline]
pub(super) const fn mix_raw_hash_hi(raw: u64) -> u64 {
    let mut x = raw.rotate_left(29) ^ 0x243f_6a88_85a3_08d3;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn mix_slot_hash_hi(slot: usize, h: u64) -> u64 {
    let s = u64::try_from(slot).unwrap_or(0).wrapping_add(0x9e37);
    let mut x = h ^ s.wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 31)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    x ^ (x >> 29)
}

#[inline]
pub(super) fn hash_ordered_slot_values_128(env_slots: &[usize], values: &[Value]) -> u128 {
    let mut lo = 0_u64;
    let mut hi = 0_u64;
    for (&slot, value) in env_slots.iter().zip(values.iter()) {
        let raw = crate::fast_hash_value(value);
        lo = lo.wrapping_add(mix_slot_hash(slot, raw));
        hi = hi.wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
    }
    (u128::from(hi) << 64) | u128::from(lo)
}

#[inline]
pub(super) fn hash_ordered_slot_refs_128(env_slots: &[usize], values: &[&Value]) -> u128 {
    let mut lo = 0_u64;
    let mut hi = 0_u64;
    for (&slot, &value) in env_slots.iter().zip(values.iter()) {
        let raw = crate::fast_hash_value(value);
        lo = lo.wrapping_add(mix_slot_hash(slot, raw));
        hi = hi.wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
    }
    (u128::from(hi) << 64) | u128::from(lo)
}

fn sort_slice_small<T>(slice: &mut [T], mut cmp: impl FnMut(&T, &T) -> Ordering) {
    if slice.len() <= INSERTION_SORT_LIMIT {
        for i in 1..slice.len() {
            let mut j = i;
            while j > 0 && cmp(&slice[j], &slice[j - 1]).is_lt() {
                slice.swap(j, j - 1);
                j -= 1;
            }
        }
    } else {
        slice.sort_unstable_by(cmp);
    }
}

#[inline]
fn cmp_permuted_model(
    a: &TextData,
    perm_l: PermRef<'_>,
    b: &TextData,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    if perm_l.perm_idx == perm_r.perm_idx && a.same_text(b) {
        return Ordering::Equal;
    }
    let id_a = orbit.lookup_model(a).map(|id| {
        if perm_l.perm_idx == 0 {
            id
        } else {
            perm_l.table[usize::from(id)]
        }
    });
    let id_b = orbit.lookup_model(b).map(|id| {
        if perm_r.perm_idx == 0 {
            id
        } else {
            perm_r.table[usize::from(id)]
        }
    });
    match (id_a, id_b) {
        (Some(ia), Some(ib)) => ia.cmp(&ib),
        (Some(ia), None) => orbit.moved_names[usize::from(ia)]
            .as_ref()
            .cmp(b.text.as_ref()),
        (None, Some(ib)) => a
            .text
            .as_ref()
            .cmp(orbit.moved_names[usize::from(ib)].as_ref()),
        (None, None) => a.cmp_lex(b),
    }
}

#[inline]
pub(super) fn try_moved_model_set_bits(
    set: &SetData,
    perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Option<u64> {
    let n = set.elements.canonical_len();
    if n == 0 {
        return Some(0);
    }
    let mut img_mask = 0_u64;
    let map_elem = |elem: &Value| -> Option<u64> {
        let Repr::Model(name) = &elem.0 else {
            return None;
        };
        let id = orbit.lookup_model(name)?;
        let img = if perm.perm_idx == 0 {
            id
        } else {
            perm.table[usize::from(id)]
        };
        Some(1_u64 << img)
    };
    if set.elements.has_no_dups() {
        for elem in &set.elements.raw {
            img_mask |= map_elem(elem)?;
        }
    } else if let Some(canon) = set.elements.canonical_order_cow() {
        for &idx in canon.as_ref() {
            img_mask |= map_elem(&set.elements.raw[idx])?;
        }
    }
    Some(img_mask)
}

#[inline]
pub(super) const fn cmp_equal_card_bitmasks(bits_a: u64, bits_b: u64) -> Ordering {
    let diff = bits_a ^ bits_b;
    if diff == 0 {
        return Ordering::Equal;
    }
    let first_bit = 1_u64 << diff.trailing_zeros();
    if (bits_a & first_bit) != 0 {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

pub(super) enum IndexOrder {
    Identity(usize),
    Inline([u8; INLINE_SORT_CAP], usize),
    Heap(Vec<usize>),
}

impl IndexOrder {
    #[inline]
    const fn len(&self) -> usize {
        match self {
            Self::Identity(n) | Self::Inline(_, n) => *n,
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub(super) fn at(&self, index: usize) -> usize {
        match self {
            Self::Identity(_) => index,
            Self::Inline(arr, _) => usize::from(arr[index]),
            Self::Heap(v) => v[index],
        }
    }

    fn sorted_by(len: usize, mut cmp: impl FnMut(usize, usize) -> Ordering) -> Self {
        if len <= 1 {
            return Self::Identity(len);
        }
        if len <= INLINE_SORT_CAP {
            let mut arr = [0_u8; INLINE_SORT_CAP];
            for (i, slot) in arr.iter_mut().enumerate().take(len) {
                *slot = u8::try_from(i).unwrap_or(0);
            }
            sort_slice_small(&mut arr[..len], |&a, &b| {
                cmp(usize::from(a), usize::from(b))
            });
            Self::Inline(arr, len)
        } else {
            let mut v: Vec<usize> = (0..len).collect();
            v.sort_unstable_by(|&a, &b| cmp(a, b));
            Self::Heap(v)
        }
    }
}

pub(super) fn sorted_set_order(set: &SetData, perm: PermRef<'_>, orbit: &OrbitInfo) -> IndexOrder {
    let n = set.elements.canonical_len();
    if n <= 1 {
        return IndexOrder::Identity(n);
    }
    let raw = &set.elements.raw;
    if perm.perm_idx == 0 || !set.has_model_atom() {
        return match set.elements.canonical_order_cow() {
            None => IndexOrder::Identity(n),
            Some(canon) => {
                if n <= INLINE_SORT_CAP && canon.iter().all(|&i| u8::try_from(i).is_ok()) {
                    let mut arr = [0_u8; INLINE_SORT_CAP];
                    for (dst, &src) in arr.iter_mut().zip(canon.iter()) {
                        *dst = u8::try_from(src).unwrap_or(0);
                    }
                    IndexOrder::Inline(arr, n)
                } else {
                    IndexOrder::Heap(canon.to_vec())
                }
            }
        };
    }
    if set.elements.has_no_dups() {
        return IndexOrder::sorted_by(n, |i, j| cmp_permuted(&raw[i], perm, &raw[j], perm, orbit));
    }
    let canon = set.elements.canonical_order_cow();
    let mut order = IndexOrder::sorted_by(n, |i, j| {
        let ai = &raw[canon.as_deref().map_or(i, |o| o[i])];
        let aj = &raw[canon.as_deref().map_or(j, |o| o[j])];
        cmp_permuted(ai, perm, aj, perm, orbit)
    });
    if let Some(canon) = canon.as_deref() {
        match &mut order {
            IndexOrder::Identity(_) => {}
            IndexOrder::Inline(arr, len) => {
                if canon.iter().all(|&i| u8::try_from(i).is_ok()) {
                    for slot in arr.iter_mut().take(*len) {
                        *slot = u8::try_from(canon[usize::from(*slot)]).unwrap_or(0);
                    }
                } else {
                    let v: Vec<usize> =
                        arr[..*len].iter().map(|&i| canon[usize::from(i)]).collect();
                    order = IndexOrder::Heap(v);
                }
            }
            IndexOrder::Heap(v) => {
                for slot in v.iter_mut() {
                    *slot = canon[*slot];
                }
            }
        }
    }
    order
}

pub(super) fn cmp_permuted_set_orders(
    set: &SetData,
    (order_a, perm_l): (&IndexOrder, PermRef<'_>),
    (order_b, perm_r): (&IndexOrder, PermRef<'_>),
    orbit: &OrbitInfo,
) -> Ordering {
    let n = order_a.len();
    let raw = &set.elements.raw;
    for i in 0..n {
        let ord = cmp_permuted(
            &raw[order_a.at(i)],
            perm_l,
            &raw[order_b.at(i)],
            perm_r,
            orbit,
        );
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

fn cmp_permuted_sets(
    a: &SetData,
    perm_l: PermRef<'_>,
    b: &SetData,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    match (a.key_range, b.key_range) {
        (Some(ra), Some(rb)) => range_key(ra).cmp(&range_key(rb)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => {
            let n = a.elements.canonical_len();
            let len_ord = n.cmp(&b.elements.canonical_len());
            if !len_ord.is_eq() {
                return len_ord;
            }
            if let (Some(bits_a), Some(bits_b)) = (
                try_moved_model_set_bits(a, perm_l, orbit),
                try_moved_model_set_bits(b, perm_r, orbit),
            ) {
                return cmp_equal_card_bitmasks(bits_a, bits_b);
            }
            let order_a = sorted_set_order(a, perm_l, orbit);
            let order_b = sorted_set_order(b, perm_r, orbit);
            for i in 0..n {
                let ord = cmp_permuted(
                    &a.elements.raw[order_a.at(i)],
                    perm_l,
                    &b.elements.raw[order_b.at(i)],
                    perm_r,
                    orbit,
                );
                if !ord.is_eq() {
                    return ord;
                }
            }
            Ordering::Equal
        }
    }
}

fn check_rank_domain_for_perm(
    entries: &MapData,
    perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Option<([u8; 64], [u8; 64])> {
    let len = entries.domain.keys.len();
    if len == 0 || len > 64 || !entries.domain.has_model_atom() {
        return None;
    }
    let mut id_to_pos = [u8::MAX; 64];
    let mut key_ids = [u8::MAX; 64];
    for (idx, key) in entries.domain.keys.iter().enumerate() {
        let Repr::Model(name) = &key.0 else {
            return None;
        };
        if let Some(id) = orbit.lookup_model(name) {
            id_to_pos[usize::from(id)] = u8::try_from(idx).ok()?;
            key_ids[idx] = id;
        }
    }
    if !rank_domain_closed_for_perm(&id_to_pos, &key_ids, len, perm) {
        return None;
    }
    Some((id_to_pos, key_ids))
}

fn rank_domain_closed_for_perm(
    id_to_pos: &[u8; 64],
    key_ids: &[u8; 64],
    len: usize,
    perm: PermRef<'_>,
) -> bool {
    if perm.perm_idx == 0 {
        return true;
    }
    for &id in &key_ids[..len] {
        if id != u8::MAX && id_to_pos[usize::from(perm.table[usize::from(id)])] == u8::MAX {
            return false;
        }
    }
    true
}

#[inline]
fn rank_src_idx(
    dst_idx: usize,
    id_to_pos: &[u8; 64],
    key_ids: &[u8; 64],
    perm: PermRef<'_>,
) -> usize {
    if perm.perm_idx == 0 {
        return dst_idx;
    }
    let dst_id = key_ids[dst_idx];
    if dst_id == u8::MAX {
        dst_idx
    } else {
        usize::from(id_to_pos[usize::from(perm.inv_table[usize::from(dst_id)])])
    }
}

fn sorted_function_raw_order(
    entries: &MapData,
    perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> IndexOrder {
    let len = entries.values.len();
    if perm.perm_idx == 0 || !entries.domain.has_model_atom() {
        if let Some(canon) = &entries.domain.canonical {
            if canon.len() <= INLINE_SORT_CAP && canon.iter().all(|&i| u8::try_from(i).is_ok()) {
                let mut arr = [0_u8; INLINE_SORT_CAP];
                for (dst, &src) in arr.iter_mut().zip(canon.iter()) {
                    *dst = u8::try_from(src).unwrap_or(0);
                }
                return IndexOrder::Inline(arr, canon.len());
            }
            return IndexOrder::Heap(canon.to_vec());
        }
        return IndexOrder::Identity(len);
    }
    IndexOrder::sorted_by(len, |i, j| {
        cmp_permuted(
            &entries.domain.keys[i],
            perm,
            &entries.domain.keys[j],
            perm,
            orbit,
        )
    })
}

#[inline]
fn value_touches_mask(value: &Value, mask: u64, orbit: &OrbitInfo) -> bool {
    if !value.has_model_atom() {
        return false;
    }
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => false,
        Repr::Model(name) => orbit
            .lookup_model(name)
            .is_some_and(|id| (mask & (1_u64 << id)) != 0),
        Repr::Record(entries) => entries
            .values
            .iter()
            .any(|v| value_touches_mask(v, mask, orbit)),
        Repr::Tuple(t) => t
            .elements
            .iter()
            .any(|v| value_touches_mask(v, mask, orbit)),
        _ => (scan_moved_mask(value, orbit) & mask) != 0,
    }
}

/// Fast exact comparison of `perm_l(set)` vs `perm_r(set)` on the same `SetData`:
/// cancels out all elements `x` fixed by `perm_l^{-1} o perm_r` (which appear
/// identically in both images) and only sorts/compares the remaining symmetric
/// difference candidates.
#[inline]
fn perm_diff_mask(perm_l: PermRef<'_>, perm_r: PermRef<'_>, orbit: &OrbitInfo) -> u64 {
    let mut diff_mask = 0_u64;
    for id in 0..orbit.num_moved {
        let img_l = if perm_l.perm_idx == 0 {
            u8::try_from(id).unwrap_or(0)
        } else {
            perm_l.table[id]
        };
        let img_r = if perm_r.perm_idx == 0 {
            u8::try_from(id).unwrap_or(0)
        } else {
            perm_r.table[id]
        };
        if img_l != img_r {
            diff_mask |= 1_u64 << id;
        }
    }
    diff_mask
}

fn cmp_active_set_indices(
    raw: &[Value],
    active: &[u8],
    perm_l: PermRef<'_>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    let count = active.len();
    if count == 0 {
        return Ordering::Equal;
    }
    if count == 1 {
        let elem = &raw[usize::from(active[0])];
        return cmp_permuted(elem, perm_l, elem, perm_r, orbit);
    }
    let mut active_l = [0_u8; INLINE_SORT_CAP];
    let mut active_r = [0_u8; INLINE_SORT_CAP];
    active_l[..count].copy_from_slice(active);
    active_r[..count].copy_from_slice(active);
    sort_slice_small(&mut active_l[..count], |&a, &b| {
        cmp_permuted(
            &raw[usize::from(a)],
            perm_l,
            &raw[usize::from(b)],
            perm_l,
            orbit,
        )
    });
    sort_slice_small(&mut active_r[..count], |&a, &b| {
        cmp_permuted(
            &raw[usize::from(a)],
            perm_r,
            &raw[usize::from(b)],
            perm_r,
            orbit,
        )
    });
    for i in 0..count {
        let ord = cmp_permuted(
            &raw[usize::from(active_l[i])],
            perm_l,
            &raw[usize::from(active_r[i])],
            perm_r,
            orbit,
        );
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

/// Try fast symmetric-difference comparison of `perm_l(set)` vs `perm_r(set)`
/// when at most half the elements are affected by `perm_l != perm_r`.
/// Returns `None` if too many elements are affected (caller should use cached
/// `best_set_order`).
pub(super) fn try_cmp_same_set_sparse_diff(
    set: &SetData,
    perm_l: PermRef<'_>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Option<Ordering> {
    if set.key_range.is_some() || perm_l.perm_idx == perm_r.perm_idx {
        return Some(Ordering::Equal);
    }
    let n = set.elements.canonical_len();
    if n == 0 {
        return Some(Ordering::Equal);
    }
    if !set.elements.has_no_dups() || n > INLINE_SORT_CAP {
        return None;
    }
    let diff_mask = perm_diff_mask(perm_l, perm_r, orbit);
    if diff_mask == 0 {
        return Some(Ordering::Equal);
    }
    let raw = &set.elements.raw;
    let limit = n / 2;
    let mut active = [0_u8; INLINE_SORT_CAP];
    let mut count = 0_usize;
    for (i, elem) in raw.iter().enumerate() {
        if value_touches_mask(elem, diff_mask, orbit) {
            if count > limit {
                return None;
            }
            active[count] = u8::try_from(i).unwrap_or(0);
            count += 1;
        }
    }
    Some(cmp_active_set_indices(
        raw,
        &active[..count],
        perm_l,
        perm_r,
        orbit,
    ))
}

pub(super) fn cmp_same_set_two_perms(
    set: &SetData,
    perm_l: PermRef<'_>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    if set.key_range.is_some() || perm_l.perm_idx == perm_r.perm_idx {
        return Ordering::Equal;
    }
    let n = set.elements.canonical_len();
    if n == 0 {
        return Ordering::Equal;
    }
    if let (Some(bits_a), Some(bits_b)) = (
        try_moved_model_set_bits(set, perm_l, orbit),
        try_moved_model_set_bits(set, perm_r, orbit),
    ) {
        return cmp_equal_card_bitmasks(bits_a, bits_b);
    }
    if !set.elements.has_no_dups() || n > INLINE_SORT_CAP {
        return cmp_permuted_sets(set, perm_l, set, perm_r, orbit);
    }
    let diff_mask = perm_diff_mask(perm_l, perm_r, orbit);
    if diff_mask == 0 {
        return Ordering::Equal;
    }
    let raw = &set.elements.raw;
    let mut active = [0_u8; INLINE_SORT_CAP];
    let mut count = 0_usize;
    for (i, elem) in raw.iter().enumerate() {
        if value_touches_mask(elem, diff_mask, orbit) {
            active[count] = u8::try_from(i).unwrap_or(0);
            count += 1;
        }
    }
    cmp_active_set_indices(raw, &active[..count], perm_l, perm_r, orbit)
}

#[inline]
fn cmp_permuted_field_fast(
    left: &Value,
    perm_l: PermRef<'_>,
    right: &Value,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    match (&left.0, &right.0) {
        (Repr::Int(a), Repr::Int(b)) => a.cmp(b),
        (Repr::Bool(a), Repr::Bool(b)) => a.cmp(b),
        (Repr::String(a), Repr::String(b)) => {
            if a.same_text(b) {
                Ordering::Equal
            } else {
                a.cmp_lex(b)
            }
        }
        (Repr::Model(a), Repr::Model(b)) => cmp_permuted_model(a, perm_l, b, perm_r, orbit),
        _ => cmp_permuted(left, perm_l, right, perm_r, orbit),
    }
}

fn cmp_permuted_same_domain_values(
    a: &MapData,
    perm_l: PermRef<'_>,
    b: &MapData,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    match &a.domain.canonical {
        None => {
            for (av, bv) in a.values.iter().zip(b.values.iter()) {
                let val_ord = cmp_permuted_field_fast(av, perm_l, bv, perm_r, orbit);
                if !val_ord.is_eq() {
                    return val_ord;
                }
            }
        }
        Some(order) => {
            for &raw_idx in order.iter() {
                let val_ord = cmp_permuted_field_fast(
                    &a.values[raw_idx],
                    perm_l,
                    &b.values[raw_idx],
                    perm_r,
                    orbit,
                );
                if !val_ord.is_eq() {
                    return val_ord;
                }
            }
        }
    }
    Ordering::Equal
}

fn try_cmp_permuted_rank_functions(
    a: &Arc<MapData>,
    perm_l: PermRef<'_>,
    b: &Arc<MapData>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Option<Ordering> {
    let len = a.values.len();
    if Arc::ptr_eq(&a.domain, &b.domain) {
        if !a.domain.has_model_atom() {
            return Some(cmp_permuted_same_domain_values(a, perm_l, b, perm_r, orbit));
        }
        let (pos, ids) = check_rank_domain_for_perm(a, perm_l, orbit)?;
        if !rank_domain_closed_for_perm(&pos, &ids, len, perm_r) {
            return None;
        }
        for i in 0..len {
            let dst = a.domain.canonical_idx(i);
            let src_a = rank_src_idx(dst, &pos, &ids, perm_l);
            let src_b = rank_src_idx(dst, &pos, &ids, perm_r);
            let val_ord = cmp_permuted(&a.values[src_a], perm_l, &b.values[src_b], perm_r, orbit);
            if !val_ord.is_eq() {
                return Some(val_ord);
            }
        }
        return Some(Ordering::Equal);
    }
    let ((pos_a, ids_a), (pos_b, ids_b)) = check_rank_domain_for_perm(a, perm_l, orbit)
        .zip(check_rank_domain_for_perm(b, perm_r, orbit))?;
    for i in 0..len {
        let dst_a = a.domain.canonical_idx(i);
        let dst_b = b.domain.canonical_idx(i);
        let key_ord = crate::key::compare(&a.domain.keys[dst_a], &b.domain.keys[dst_b]);
        if !key_ord.is_eq() {
            return Some(key_ord);
        }
        let src_a = rank_src_idx(dst_a, &pos_a, &ids_a, perm_l);
        let src_b = rank_src_idx(dst_b, &pos_b, &ids_b, perm_r);
        let val_ord = cmp_permuted(&a.values[src_a], perm_l, &b.values[src_b], perm_r, orbit);
        if !val_ord.is_eq() {
            return Some(val_ord);
        }
    }
    Some(Ordering::Equal)
}

fn cmp_permuted_functions(
    a: &Arc<MapData>,
    perm_l: PermRef<'_>,
    b: &Arc<MapData>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    let len = a.values.len();
    let len_ord = len.cmp(&b.values.len());
    if !len_ord.is_eq() {
        return len_ord;
    }
    if let Some(ord) = try_cmp_permuted_rank_functions(a, perm_l, b, perm_r, orbit) {
        return ord;
    }
    let order_a = sorted_function_raw_order(a, perm_l, orbit);
    let order_b = sorted_function_raw_order(b, perm_r, orbit);
    for i in 0..len {
        let idx_a = order_a.at(i);
        let idx_b = order_b.at(i);
        let ord = cmp_permuted(
            &a.domain.keys[idx_a],
            perm_l,
            &b.domain.keys[idx_b],
            perm_r,
            orbit,
        )
        .then_with(|| cmp_permuted(&a.values[idx_a], perm_l, &b.values[idx_b], perm_r, orbit));
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

enum MapKeyRef<'a> {
    Int(i32),
    Val(&'a Value),
}

enum PermMapView<'a> {
    Tuple(&'a [Value]),
    IntervalFn(IntRange, &'a [Value]),
    Record(&'a MapData),
    Function(&'a MapData, IndexOrder),
}

impl<'a> PermMapView<'a> {
    fn from_value(value: &'a Value, perm: PermRef<'_>, orbit: &OrbitInfo) -> Option<Self> {
        match &value.0 {
            Repr::Tuple(t) => Some(Self::Tuple(&t.elements)),
            Repr::IntervalFunction(f) => Some(Self::IntervalFn(f.domain, &f.values)),
            Repr::Record(entries) => Some(Self::Record(entries)),
            Repr::Function(entries) => {
                let order = sorted_function_raw_order(entries, perm, orbit);
                Some(Self::Function(entries, order))
            }
            _ => None,
        }
    }

    const fn len(&self) -> usize {
        match self {
            Self::Tuple(elems) | Self::IntervalFn(_, elems) => elems.len(),
            Self::Record(entries) => entries.values.len(),
            Self::Function(_, order) => order.len(),
        }
    }

    fn at(&self, index: usize) -> (MapKeyRef<'a>, &'a Value) {
        match self {
            Self::Tuple(elems) => {
                let key = i32::try_from(index + 1).unwrap_or(i32::MAX);
                (MapKeyRef::Int(key), &elems[index])
            }
            Self::IntervalFn(domain, vals) => {
                let offset = u32::try_from(index).unwrap_or(0);
                (
                    MapKeyRef::Int(domain.low.wrapping_add_unsigned(offset)),
                    &vals[index],
                )
            }
            Self::Record(entries) => {
                let (k, v) = entries.canonical_at(index);
                (MapKeyRef::Val(k), v)
            }
            Self::Function(entries, order) => {
                let pos = order.at(index);
                (
                    MapKeyRef::Val(&entries.domain.keys[pos]),
                    &entries.values[pos],
                )
            }
        }
    }
}

fn cmp_map_keys(
    ak: MapKeyRef<'_>,
    perm_l: PermRef<'_>,
    bk: MapKeyRef<'_>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    match (ak, bk) {
        (MapKeyRef::Int(a), MapKeyRef::Int(b)) => a.cmp(&b),
        (MapKeyRef::Int(a), MapKeyRef::Val(b)) => 1_u8
            .cmp(&tag(b))
            .then_with(|| b.as_int().map_or(Ordering::Equal, |bi| a.cmp(&bi))),
        (MapKeyRef::Val(a), MapKeyRef::Int(b)) => tag(a)
            .cmp(&1_u8)
            .then_with(|| a.as_int().map_or(Ordering::Equal, |ai| ai.cmp(&b))),
        (MapKeyRef::Val(a), MapKeyRef::Val(b)) => cmp_permuted(a, perm_l, b, perm_r, orbit),
    }
}

fn cmp_mixed_maps_permuted(
    left: &Value,
    perm_l: PermRef<'_>,
    right: &Value,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    let (Some(a), Some(b)) = (
        PermMapView::from_value(left, perm_l, orbit),
        PermMapView::from_value(right, perm_r, orbit),
    ) else {
        return Ordering::Equal;
    };
    let len = a.len();
    let len_ord = len.cmp(&b.len());
    if !len_ord.is_eq() {
        return len_ord;
    }
    for i in 0..len {
        let (ak, av) = a.at(i);
        let (bk, bv) = b.at(i);
        let ord = cmp_map_keys(ak, perm_l, bk, perm_r, orbit)
            .then_with(|| cmp_permuted(av, perm_l, bv, perm_r, orbit));
        if !ord.is_eq() {
            return ord;
        }
    }
    Ordering::Equal
}

pub(super) fn cmp_permuted(
    left: &Value,
    perm_l: PermRef<'_>,
    right: &Value,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    match (&left.0, &right.0) {
        (Repr::Int(a), Repr::Int(b)) => return a.cmp(b),
        (Repr::Bool(a), Repr::Bool(b)) => return a.cmp(b),
        (Repr::String(a), Repr::String(b)) => return a.cmp_lex(b),
        (Repr::Model(a), Repr::Model(b)) => {
            return cmp_permuted_model(a, perm_l, b, perm_r, orbit);
        }
        _ => {}
    }
    let tags = tag(left).cmp(&tag(right));
    if !tags.is_eq() {
        return tags;
    }
    if perm_l.perm_idx == perm_r.perm_idx && left.ptr_eq(right) {
        return Ordering::Equal;
    }
    if (perm_l.perm_idx == 0 && perm_r.perm_idx == 0)
        || (!left.has_model_atom() && !right.has_model_atom())
    {
        return crate::key::compare(left, right);
    }
    match (&left.0, &right.0) {
        (Repr::Interval(a), Repr::Interval(b)) => range_key(*a).cmp(&range_key(*b)),
        (Repr::Set(a), Repr::Interval(b)) => a
            .key_range
            .map_or(Ordering::Greater, |ra| range_key(ra).cmp(&range_key(*b))),
        (Repr::Interval(a), Repr::Set(b)) => b
            .key_range
            .map_or(Ordering::Less, |rb| range_key(*a).cmp(&range_key(rb))),
        (Repr::Set(a), Repr::Set(b)) => cmp_permuted_sets(a, perm_l, b, perm_r, orbit),
        (Repr::Tuple(a), Repr::Tuple(b)) => {
            cmp_permuted_slices(&a.elements, perm_l, &b.elements, perm_r, orbit)
        }
        (Repr::Record(a), Repr::Record(b)) => cmp_permuted_records(a, perm_l, b, perm_r, orbit),
        (Repr::Function(a), Repr::Function(b)) => {
            cmp_permuted_functions(a, perm_l, b, perm_r, orbit)
        }
        (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => a
            .values
            .len()
            .cmp(&b.values.len())
            .then_with(|| {
                if a.values.is_empty() {
                    Ordering::Equal
                } else {
                    a.domain.low.cmp(&b.domain.low)
                }
            })
            .then_with(|| cmp_permuted_slices(&a.values, perm_l, &b.values, perm_r, orbit)),
        _ => cmp_mixed_maps_permuted(left, perm_l, right, perm_r, orbit),
    }
}

fn cmp_permuted_slices(
    a: &[Value],
    perm_l: PermRef<'_>,
    b: &[Value],
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        for (av, bv) in a.iter().zip(b.iter()) {
            let ord = cmp_permuted(av, perm_l, bv, perm_r, orbit);
            if !ord.is_eq() {
                return ord;
            }
        }
        Ordering::Equal
    })
}

fn cmp_permuted_records(
    a: &Arc<MapData>,
    perm_l: PermRef<'_>,
    b: &Arc<MapData>,
    perm_r: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Ordering {
    if Arc::ptr_eq(&a.domain, &b.domain) {
        return cmp_permuted_same_domain_values(a, perm_l, b, perm_r, orbit);
    }
    let len = a.values.len();
    let len_ord = len.cmp(&b.values.len());
    if !len_ord.is_eq() {
        return len_ord;
    }
    for i in 0..len {
        let (ak, av) = a.canonical_at(i);
        let (bk, bv) = b.canonical_at(i);
        if !ak.ptr_eq(bk) {
            let key_ord = crate::key::compare(ak, bk);
            if !key_ord.is_eq() {
                return key_ord;
            }
        }
        let val_ord = cmp_permuted(av, perm_l, bv, perm_r, orbit);
        if !val_ord.is_eq() {
            return val_ord;
        }
    }
    Ordering::Equal
}

fn eq_permuted_sets(a: &SetData, perm_l: PermRef<'_>, b: &Arc<SetData>, orbit: &OrbitInfo) -> bool {
    if a.key_range.is_some() || b.key_range.is_some() {
        return a.key_range == b.key_range;
    }
    let n = a.elements.canonical_len();
    if n != b.elements.canonical_len() {
        return false;
    }
    if n == 0 {
        return true;
    }
    let id_perm = PermRef::from_orbit(orbit, 0);
    if let (Some(bits_a), Some(bits_b)) = (
        try_moved_model_set_bits(a, perm_l, orbit),
        try_moved_model_set_bits(b, id_perm, orbit),
    ) {
        return bits_a == bits_b;
    }
    let canon_b = crate::canonical_slice_for(b);
    let raw_b = &b.elements.raw;
    let contains_permuted = |elem: &Value| -> bool {
        if n <= 4 {
            for j in 0..n {
                let target = &raw_b[canon_b.as_deref().map_or(j, |o| o[j])];
                if eq_permuted(elem, perm_l, target, orbit) {
                    return true;
                }
            }
            return false;
        }
        let mut lo = 0_usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let target = &raw_b[canon_b.as_deref().map_or(mid, |o| o[mid])];
            let ord = match (&target.0, &elem.0) {
                (Repr::Record(tr), Repr::Record(er)) => {
                    cmp_permuted_records(tr, id_perm, er, perm_l, orbit)
                }
                _ => cmp_permuted(target, id_perm, elem, perm_l, orbit),
            };
            match ord {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return true,
            }
        }
        false
    };
    if a.elements.has_no_dups() {
        a.elements.raw.iter().all(contains_permuted)
    } else if let Some(canon_a) = a.elements.canonical_order_cow() {
        canon_a
            .as_ref()
            .iter()
            .all(|&idx| contains_permuted(&a.elements.raw[idx]))
    } else {
        true
    }
}

fn eq_permuted_records(
    a: &Arc<MapData>,
    perm_l: PermRef<'_>,
    b: &Arc<MapData>,
    orbit: &OrbitInfo,
) -> bool {
    if Arc::ptr_eq(&a.domain, &b.domain) {
        return a
            .values
            .iter()
            .zip(b.values.iter())
            .all(|(av, bv)| eq_permuted(av, perm_l, bv, orbit));
    }
    let len = a.values.len();
    if len != b.values.len() {
        return false;
    }
    for i in 0..len {
        let (ak, av) = a.canonical_at(i);
        let (bk, bv) = b.canonical_at(i);
        if !(ak.ptr_eq(bk) || crate::equal_value(ak, bk)) || !eq_permuted(av, perm_l, bv, orbit) {
            return false;
        }
    }
    true
}

fn eq_permuted_functions(
    a: &Arc<MapData>,
    perm_l: PermRef<'_>,
    b: &Arc<MapData>,
    orbit: &OrbitInfo,
) -> bool {
    let len = a.values.len();
    if len != b.values.len() {
        return false;
    }
    if Arc::ptr_eq(&a.domain, &b.domain) {
        if !a.domain.has_model_atom() {
            return a
                .values
                .iter()
                .zip(b.values.iter())
                .all(|(av, bv)| eq_permuted(av, perm_l, bv, orbit));
        }
        if let Some((pos, ids)) = check_rank_domain_for_perm(a, perm_l, orbit) {
            for dst in 0..len {
                let src = rank_src_idx(dst, &pos, &ids, perm_l);
                if !eq_permuted(&a.values[src], perm_l, &b.values[dst], orbit) {
                    return false;
                }
            }
            return true;
        }
    }
    cmp_permuted_functions(a, perm_l, b, PermRef::from_orbit(orbit, 0), orbit).is_eq()
}

/// Zero-allocation extensional equality check: `perm_l(left) == right`.
pub(super) fn eq_permuted(
    left: &Value,
    perm_l: PermRef<'_>,
    right: &Value,
    orbit: &OrbitInfo,
) -> bool {
    match (&left.0, &right.0) {
        (Repr::Int(a), Repr::Int(b)) => return a == b,
        (Repr::Bool(a), Repr::Bool(b)) => return a == b,
        (Repr::String(a), Repr::String(b)) => return a.same_text(b),
        (Repr::Model(a), Repr::Model(b)) => {
            if perm_l.perm_idx == 0 {
                return a.same_text(b);
            }
            return if let Some(id) = orbit.lookup_model(a) {
                let img = perm_l.table[usize::from(id)];
                orbit.lookup_model(b) == Some(img)
            } else {
                a.same_text(b)
            };
        }
        _ => {}
    }
    if tag(left) != tag(right) {
        return false;
    }
    if perm_l.perm_idx == 0 || !left.has_model_atom() {
        return left.ptr_eq(right) || crate::equal_value(left, right);
    }
    match (&left.0, &right.0) {
        (Repr::Set(a), Repr::Set(b)) => eq_permuted_sets(a, perm_l, b, orbit),
        (Repr::Tuple(a), Repr::Tuple(b)) => {
            a.elements.len() == b.elements.len()
                && a.elements
                    .iter()
                    .zip(b.elements.iter())
                    .all(|(x, y)| eq_permuted(x, perm_l, y, orbit))
        }
        (Repr::Record(a), Repr::Record(b)) => eq_permuted_records(a, perm_l, b, orbit),
        (Repr::Function(a), Repr::Function(b)) => eq_permuted_functions(a, perm_l, b, orbit),
        (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => {
            a.values.len() == b.values.len()
                && (a.values.is_empty() || a.domain.low == b.domain.low)
                && a.values
                    .iter()
                    .zip(b.values.iter())
                    .all(|(x, y)| eq_permuted(x, perm_l, y, orbit))
        }
        _ => cmp_permuted(left, perm_l, right, PermRef::from_orbit(orbit, 0), orbit).is_eq(),
    }
}

pub(super) fn scan_moved_mask(value: &Value, orbit: &OrbitInfo) -> u64 {
    if !value.has_model_atom() {
        return 0;
    }
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => 0,
        Repr::Model(name) => orbit.lookup_model(name).map_or(0, |id| 1_u64 << id),
        _ => {
            if lookup_sig_fixed(orbit.group_id, value) {
                return 0;
            }
            if let Some(summary) = lookup_subvalue_summary(orbit.group_id, value) {
                return summary.moved_mask;
            }
            scan_moved_mask_compound(value, orbit)
        }
    }
}

fn scan_moved_mask_compound(value: &Value, orbit: &OrbitInfo) -> u64 {
    let mut mask = 0_u64;
    match &value.0 {
        Repr::Tuple(t) => {
            for elem in &t.elements {
                mask |= scan_moved_mask(elem, orbit);
            }
        }
        Repr::Set(set) => {
            if set.key_range.is_some() {
                return 0;
            }
            if set.elements.has_no_dups() {
                for elem in &set.elements.raw {
                    mask |= scan_moved_mask(elem, orbit);
                }
            } else if let Some(canon) = set.elements.canonical_order_cow() {
                for &idx in canon.as_ref() {
                    mask |= scan_moved_mask(&set.elements.raw[idx], orbit);
                }
            }
        }
        Repr::Record(entries) => {
            for v in &entries.values {
                mask |= scan_moved_mask(v, orbit);
            }
        }
        Repr::Function(entries) => {
            for k in &entries.domain.keys {
                mask |= scan_moved_mask(k, orbit);
            }
            for v in &entries.values {
                mask |= scan_moved_mask(v, orbit);
            }
        }
        Repr::IntervalFunction(f) => {
            for v in &f.values {
                mask |= scan_moved_mask(v, orbit);
            }
        }
        _ => {}
    }
    mask
}

#[inline]
fn try_hash_scalar_fast(
    value: &Value,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<Option<(u64, SubvalueSummary)>, SymmetryError> {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            Ok(Some((
                crate::fast_hash_value(value),
                SubvalueSummary {
                    moved_mask: 0,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: true,
                },
            )))
        }
        Repr::Model(name) => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            let (hash, moved_mask) = if let Some(id) = ctx.orbit.lookup_model(name) {
                let img = ctx.perm_table[usize::from(id)];
                (ctx.orbit.moved_hashes[usize::from(img)], 1_u64 << id)
            } else {
                (name.hash, 0)
            };
            Ok(Some((
                hash,
                SubvalueSummary {
                    moved_mask,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: true,
                },
            )))
        }
        _ if !value.has_model_atom() => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            Ok(Some((
                crate::fast_hash_value(value),
                SubvalueSummary {
                    moved_mask: 0,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: value.is_self_compare_safe(),
                },
            )))
        }
        _ => Ok(None),
    }
}

#[inline]
fn is_small_flat_record(entries: &MapData) -> bool {
    entries.values.len() <= 4 && entries.values.iter().all(super::is_scalar)
}

fn set_fixed_by_swap(
    set: &SetData,
    a: u8,
    b: u8,
    swap_perm: PermRef<'_>,
    id_perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> bool {
    if set.key_range.is_some() {
        return true;
    }
    if let Some(bits) = try_moved_model_set_bits(set, id_perm, orbit) {
        return ((bits >> a) & 1) == ((bits >> b) & 1);
    }
    let n = set.elements.canonical_len();
    let raw = &set.elements.raw;
    if set.elements.has_no_dups() && n <= 32 {
        for elem in raw {
            if value_fixed_by_swap(elem, a, b, swap_perm, id_perm, orbit) {
                continue;
            }
            if !raw
                .iter()
                .any(|other| eq_permuted(elem, swap_perm, other, orbit))
            {
                return false;
            }
        }
        return true;
    }
    let canon = set.elements.canonical_order_cow();
    for i in 0..n {
        let elem = &raw[canon.as_deref().map_or(i, |o| o[i])];
        if value_fixed_by_swap(elem, a, b, swap_perm, id_perm, orbit) {
            continue;
        }
        let mut lo = 0_usize;
        let mut hi = n;
        let mut found = false;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match cmp_permuted(
                &raw[canon.as_deref().map_or(mid, |o| o[mid])],
                id_perm,
                elem,
                swap_perm,
                orbit,
            ) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => {
                    found = true;
                    break;
                }
            }
        }
        if !found {
            return false;
        }
    }
    true
}

fn function_fixed_by_swap(
    entries: &MapData,
    a: u8,
    b: u8,
    swap_perm: PermRef<'_>,
    id_perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> Option<bool> {
    let mut pos_a = None;
    let mut pos_b = None;
    for (idx, key) in entries.domain.keys.iter().enumerate() {
        let Repr::Model(name) = &key.0 else {
            return None;
        };
        if let Some(id) = orbit.lookup_model(name) {
            if id == a {
                pos_a = Some(idx);
            } else if id == b {
                pos_b = Some(idx);
            }
        }
    }
    match (pos_a, pos_b) {
        (Some(pa), Some(pb)) => {
            let va = &entries.values[pa];
            let vb = &entries.values[pb];
            let pair_ok = if !va.has_model_atom() && !vb.has_model_atom() {
                crate::equal_value(va, vb)
            } else {
                cmp_permuted(va, swap_perm, vb, id_perm, orbit).is_eq()
            };
            if !pair_ok {
                return Some(false);
            }
            for (idx, v) in entries.values.iter().enumerate() {
                if idx != pa
                    && idx != pb
                    && !value_fixed_by_swap(v, a, b, swap_perm, id_perm, orbit)
                {
                    return Some(false);
                }
            }
            Some(true)
        }
        (None, None) => Some(
            entries
                .values
                .iter()
                .all(|v| value_fixed_by_swap(v, a, b, swap_perm, id_perm, orbit)),
        ),
        _ => Some(false),
    }
}

#[inline]
fn value_fixed_by_swap(
    value: &Value,
    a: u8,
    b: u8,
    swap_perm: PermRef<'_>,
    id_perm: PermRef<'_>,
    orbit: &OrbitInfo,
) -> bool {
    if !value.has_model_atom() {
        return true;
    }
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => true,
        Repr::Model(name) => orbit.lookup_model(name).is_none_or(|id| id != a && id != b),
        Repr::Record(entries) => entries
            .values
            .iter()
            .all(|v| value_fixed_by_swap(v, a, b, swap_perm, id_perm, orbit)),
        Repr::Tuple(t) => t
            .elements
            .iter()
            .all(|v| value_fixed_by_swap(v, a, b, swap_perm, id_perm, orbit)),
        Repr::Function(entries) => {
            if let Some(fixed) = function_fixed_by_swap(entries, a, b, swap_perm, id_perm, orbit) {
                fixed
            } else {
                lookup_sig_fixed(orbit.group_id, value)
                    || cmp_permuted(value, swap_perm, value, id_perm, orbit).is_eq()
            }
        }
        Repr::Set(set) => {
            lookup_sig_fixed(orbit.group_id, value)
                || set_fixed_by_swap(set, a, b, swap_perm, id_perm, orbit)
        }
        Repr::IntervalFunction(_) => {
            lookup_sig_fixed(orbit.group_id, value)
                || cmp_permuted(value, swap_perm, value, id_perm, orbit).is_eq()
        }
    }
}

#[inline]
fn is_cheap_swap_slot(value: &Value) -> bool {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) | Repr::Model(_) => true,
        Repr::Set(set) => set
            .elements
            .raw
            .iter()
            .all(|v| matches!(v.0, Repr::Model(_))),
        Repr::Function(entries) | Repr::Record(entries) => entries.values.len() <= 8,
        Repr::Tuple(t) => t.elements.len() <= 8,
        Repr::IntervalFunction(_) => false,
    }
}

#[inline]
fn swap_pair_fixed(
    va: &Value,
    val: &Value,
    (swap_perm, id_perm): (PermRef<'_>, PermRef<'_>),
    orbit: &OrbitInfo,
) -> bool {
    if !va.has_model_atom() && !val.has_model_atom() {
        crate::equal_value(va, val)
    } else {
        cmp_permuted(va, swap_perm, val, id_perm, orbit).is_eq()
    }
}

fn flat_slots_fixed_by_swap(
    ordered_values: &[&Value],
    (a, b): (u8, u8),
    perms: (PermRef<'_>, PermRef<'_>),
    orbit: &OrbitInfo,
    sp: &super::slot_perm::FlatSlotPerm,
) -> bool {
    let mut expensive_mask = 0_u64;
    for (dst, &val) in ordered_values.iter().enumerate() {
        let other = sp.swap_slot(dst, a, b);
        if other == dst {
            if is_cheap_swap_slot(val) {
                if !value_fixed_by_swap(val, a, b, perms.0, perms.1, orbit) {
                    return false;
                }
            } else if dst < 64 {
                expensive_mask |= 1_u64 << dst;
            }
        } else if dst < other {
            let va = ordered_values[other];
            if is_cheap_swap_slot(val) && is_cheap_swap_slot(va) {
                if !swap_pair_fixed(va, val, perms, orbit) {
                    return false;
                }
            } else if dst < 64 {
                expensive_mask |= 1_u64 << dst;
            }
        }
    }
    let mut bits = expensive_mask;
    while bits != 0 {
        let dst = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
        bits &= bits - 1;
        let val = ordered_values[dst];
        let other = sp.swap_slot(dst, a, b);
        if other == dst {
            if !value_fixed_by_swap(val, a, b, perms.0, perms.1, orbit) {
                return false;
            }
        } else if !swap_pair_fixed(ordered_values[other], val, perms, orbit) {
            return false;
        }
    }
    ordered_values
        .iter()
        .enumerate()
        .skip(64)
        .all(|(dst, &val)| {
            let other = sp.swap_slot(dst, a, b);
            match other.cmp(&dst) {
                Ordering::Equal => {
                    is_cheap_swap_slot(val)
                        || value_fixed_by_swap(val, a, b, perms.0, perms.1, orbit)
                }
                Ordering::Greater => {
                    let va = ordered_values[other];
                    (is_cheap_swap_slot(val) && is_cheap_swap_slot(va))
                        || swap_pair_fixed(va, val, perms, orbit)
                }
                Ordering::Less => true,
            }
        })
}

pub(super) fn is_swap_automorphism(
    ordered_values: &[&Value],
    a: u8,
    b: u8,
    orbit: &OrbitInfo,
) -> bool {
    let mut table = [0_u8; 64];
    for (idx, slot) in table.iter_mut().enumerate().take(orbit.num_moved) {
        *slot = u8::try_from(idx).unwrap_or(0);
    }
    table[usize::from(a)] = b;
    table[usize::from(b)] = a;
    let swap_slice = &table[..orbit.num_moved];
    let swap_perm = PermRef {
        perm_idx: usize::MAX,
        table: swap_slice,
        inv_table: swap_slice,
    };
    let id_perm = PermRef::from_orbit(orbit, 0);
    if let Some(sp) = &orbit.slot_perm {
        return flat_slots_fixed_by_swap(ordered_values, (a, b), (swap_perm, id_perm), orbit, sp);
    }
    for &val in ordered_values {
        if is_cheap_swap_slot(val) && !value_fixed_by_swap(val, a, b, swap_perm, id_perm, orbit) {
            return false;
        }
    }
    for &val in ordered_values {
        if !is_cheap_swap_slot(val) && !value_fixed_by_swap(val, a, b, swap_perm, id_perm, orbit) {
            return false;
        }
    }
    true
}

pub(super) struct HashCaches<'a> {
    pub(super) summary: &'a mut Vec<Option<SubvalueCacheEntry>>,
    pub(super) perm_hash: &'a mut Vec<Option<PermHashCacheEntry>>,
    pub(super) rank_domain: &'a mut [Option<RankDomainCacheEntry>; RANK_DOMAIN_CACHE_SIZE],
}

fn try_cached_permuted_hash(
    value: &Value,
    ptr_addr: Option<usize>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &HashCaches<'_>,
) -> Result<Option<(u64, SubvalueSummary)>, SymmetryError> {
    if let Some(addr) = ptr_addr
        && let Some((cached_hash, summary)) = lookup_perm_hash_cache_in(
            caches.perm_hash,
            ctx.group_id,
            ctx.perm_idx,
            addr,
            value,
            depth,
        )
    {
        spend(
            budget,
            usize::try_from(summary.work_cost).unwrap_or(usize::MAX),
        )?;
        return Ok(Some((cached_hash, summary)));
    }
    Ok(None)
}

pub(super) fn hash_permuted_value_with_old(
    value: &Value,
    old_value: Option<&Value>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, SubvalueSummary), SymmetryError> {
    if let Some(old) = old_value
        && let Some(res) = try_hash_permuted_delta(value, old, budget, depth, ctx, caches)?
    {
        return Ok(res);
    }
    hash_permuted_value(value, budget, depth, ctx, caches)
}

fn store_delta_perm_hash(
    value: &Value,
    ptr_addr: Option<usize>,
    hash: u64,
    summary: SubvalueSummary,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) {
    if summary.moved_mask != 0
        && let Some(addr) = ptr_addr
        && summary.work_cost < u32::MAX
        && summary.max_depth < u16::MAX
    {
        store_perm_hash_cache_in(
            caches.perm_hash,
            ctx.group_id,
            ctx.perm_idx,
            addr,
            value,
            hash,
            summary,
        );
    }
}

fn try_hash_permuted_set_delta(
    (value, old): (&Value, &Value),
    (old_set, new_set): (&SetData, &SetData),
    ptr_addr: Option<usize>,
    (budget, depth, ctx): (&mut usize, usize, FastPermCtx<'_>),
    caches: &mut HashCaches<'_>,
) -> Result<Option<(u64, SubvalueSummary)>, SymmetryError> {
    let Some(added) =
        super::signature::find_single_inserted_elem(&old_set.elements.raw, &new_set.elements.raw)
    else {
        return Ok(None);
    };
    let inner_depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    let (old_hash, old_summary) = hash_permuted_value(old, budget, depth, ctx, caches)?;
    let (added_h, added_summary) = hash_permuted_value(added, budget, inner_depth, ctx, caches)?;
    let old_len = old_set.elements.raw.len();
    let sum = crate::key::unfinalize_set_hash(old_len, old_hash)
        .wrapping_add(crate::key::mix_set_elem(added_h));
    let new_hash = crate::key::finalize_set_hash(old_len + 1, sum);
    let summary = SubvalueSummary {
        moved_mask: old_summary.moved_mask | added_summary.moved_mask,
        max_depth: old_summary
            .max_depth
            .max(added_summary.max_depth.saturating_add(1)),
        work_cost: old_summary
            .work_cost
            .saturating_add(added_summary.work_cost),
        self_compare_safe: false,
    };
    store_delta_perm_hash(value, ptr_addr, new_hash, summary, ctx, caches);
    Ok(Some((new_hash, summary)))
}

fn try_hash_permuted_tuple_delta(
    (value, old): (&Value, &Value),
    (old_len, added): (usize, &Value),
    ptr_addr: Option<usize>,
    (budget, depth, ctx): (&mut usize, usize, FastPermCtx<'_>),
    caches: &mut HashCaches<'_>,
) -> Result<Option<(u64, SubvalueSummary)>, SymmetryError> {
    let inner_depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    let (old_hash, old_summary) = hash_permuted_value(old, budget, depth, ctx, caches)?;
    let (added_h, added_summary) = hash_permuted_value(added, budget, inner_depth, ctx, caches)?;
    let sum = crate::key::unfinalize_map_hash(old_len, old_hash).wrapping_add(
        crate::key::mix_map_entry(crate::key::tuple_key_hash(old_len), added_h),
    );
    let new_hash = crate::key::finalize_map_hash(old_len + 1, sum);
    let summary = SubvalueSummary {
        moved_mask: old_summary.moved_mask | added_summary.moved_mask,
        max_depth: old_summary
            .max_depth
            .max(added_summary.max_depth.saturating_add(1)),
        work_cost: old_summary
            .work_cost
            .saturating_add(added_summary.work_cost),
        self_compare_safe: old_summary.self_compare_safe & added_summary.self_compare_safe,
    };
    store_delta_perm_hash(value, ptr_addr, new_hash, summary, ctx, caches);
    Ok(Some((new_hash, summary)))
}

fn try_hash_permuted_delta(
    value: &Value,
    old: &Value,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<Option<(u64, SubvalueSummary)>, SymmetryError> {
    let ptr_addr = storage_id(value);
    if let Some(hit) = try_cached_permuted_hash(value, ptr_addr, budget, depth, ctx, caches)? {
        return Ok(Some(hit));
    }
    match (&old.0, &value.0) {
        (Repr::Set(old_set), Repr::Set(new_set))
            if old_set.key_range.is_none()
                && new_set.key_range.is_none()
                && old_set.elements.has_no_dups()
                && new_set.elements.has_no_dups()
                && old_set.elements.raw.len() >= 4
                && new_set.elements.raw.len() == old_set.elements.raw.len() + 1 =>
        {
            try_hash_permuted_set_delta(
                (value, old),
                (old_set, new_set),
                ptr_addr,
                (budget, depth, ctx),
                caches,
            )
        }
        (Repr::Tuple(old_tup), Repr::Tuple(new_tup))
            if old_tup.elements.len() >= 2
                && new_tup.elements.len() == old_tup.elements.len() + 1
                && old_tup
                    .elements
                    .iter()
                    .zip(new_tup.elements.iter())
                    .all(|(a, b)| {
                        a.ptr_eq(b) || (!a.is_arc_backed() && a.same_representation(b))
                    }) =>
        {
            let old_len = old_tup.elements.len();
            try_hash_permuted_tuple_delta(
                (value, old),
                (old_len, &new_tup.elements[old_len]),
                ptr_addr,
                (budget, depth, ctx),
                caches,
            )
        }
        _ => Ok(None),
    }
}

pub(super) fn hash_permuted_value(
    value: &Value,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, SubvalueSummary), SymmetryError> {
    if let Some(res) = try_hash_scalar_fast(value, budget, depth, ctx)? {
        return Ok(res);
    }
    let skip_cache = matches!(&value.0, Repr::Record(entries) if is_small_flat_record(entries));
    let ptr_addr = (!skip_cache).then(|| storage_id(value)).flatten();
    if let Some(hit) = try_cached_permuted_hash(value, ptr_addr, budget, depth, ctx, caches)? {
        return Ok(hit);
    }
    if !skip_cache
        && let Some(summary) =
            try_cached_fixed_summary_in(caches.summary, value, budget, depth, ctx)?
    {
        return Ok((crate::fast_hash_value(value), summary));
    }
    let budget_before = *budget;
    let inner_depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, 1)?;
    let (hash, child, cacheable) = hash_permuted_compound(value, budget, inner_depth, ctx, caches)?;
    let summary = if cacheable && !skip_cache && child.moved_mask == 0 {
        finish_subvalue_summary_in(
            caches.summary,
            value,
            budget_before,
            *budget,
            child,
            ctx.group_id,
        )
    } else {
        SubvalueSummary {
            moved_mask: child.moved_mask,
            max_depth: child.max_depth.saturating_add(1),
            work_cost: u32::try_from(budget_before.saturating_sub(*budget)).unwrap_or(u32::MAX),
            self_compare_safe: child.self_compare_safe,
        }
    };
    if cacheable
        && summary.moved_mask != 0
        && let Some(addr) = ptr_addr
        && summary.work_cost < u32::MAX
        && summary.max_depth < u16::MAX
    {
        store_perm_hash_cache_in(
            caches.perm_hash,
            ctx.group_id,
            ctx.perm_idx,
            addr,
            value,
            hash,
            summary,
        );
    }
    Ok((hash, summary))
}

fn hash_permuted_compound(
    value: &Value,
    budget: &mut usize,
    inner_depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary, bool), SymmetryError> {
    match &value.0 {
        Repr::Interval(_) => Ok((
            crate::fast_hash_value(value),
            ChildSummary {
                self_compare_safe: false,
                ..ChildSummary::EMPTY
            },
            false,
        )),
        Repr::Tuple(tuple) => {
            let (h, c) = hash_permuted_tuple(&tuple.elements, budget, inner_depth, ctx, caches)?;
            Ok((h, c, storage_id(value).is_some()))
        }
        Repr::Record(entries) => {
            let (h, c) = hash_permuted_record(entries, budget, inner_depth, ctx, caches)?;
            Ok((h, c, true))
        }
        Repr::Function(entries) => {
            let (h, c) = hash_permuted_function(entries, budget, inner_depth, ctx, caches)?;
            Ok((h, c, true))
        }
        Repr::Set(set) => hash_permuted_set(set, budget, inner_depth, ctx, caches),
        Repr::IntervalFunction(_) => Err(SymmetryError::IntervalFunction),
        _ => Ok((crate::fast_hash_value(value), ChildSummary::EMPTY, false)),
    }
}

fn hash_permuted_tuple(
    elements: &[Value],
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary), SymmetryError> {
    let mut sum = 0_u64;
    let mut child = ChildSummary::EMPTY;
    for (index, item) in elements.iter().enumerate() {
        let key = i32::try_from(index + 1).map_err(|_| SymmetryError::WorkLimit)?;
        let (h, summary) = hash_permuted_value(item, budget, depth, ctx, caches)?;
        child.merge(summary);
        sum = sum.wrapping_add(crate::key::mix_map_entry(hash_int_scalar(key), h));
    }
    Ok((crate::key::finalize_map_hash(elements.len(), sum), child))
}

#[inline]
fn hash_permuted_map_val(
    val: &Value,
    child: &mut ChildSummary,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<u64, SymmetryError> {
    match &val.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => {
            spend(budget, 1)?;
            Ok(crate::fast_hash_value(val))
        }
        Repr::Model(name) => {
            spend(budget, 1)?;
            Ok(if let Some(id) = ctx.orbit.lookup_model(name) {
                child.moved_mask |= 1_u64 << id;
                ctx.orbit.moved_hashes[usize::from(ctx.perm_table[usize::from(id)])]
            } else {
                name.hash
            })
        }
        _ if !val.has_model_atom() => {
            spend(budget, 1)?;
            child.self_compare_safe &= val.is_self_compare_safe();
            Ok(crate::fast_hash_value(val))
        }
        _ => {
            let (h, summary) = hash_permuted_value(val, budget, depth, ctx, caches)?;
            child.merge(summary);
            Ok(h)
        }
    }
}

fn hash_permuted_record(
    entries: &MapData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary), SymmetryError> {
    let len = entries.values.len();
    let mut child = ChildSummary::EMPTY;
    if len > 0 {
        depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
        spend(budget, len)?;
        child.max_depth = 1;
    }
    let mut sum = 0_u64;
    for (&kh, val) in entries.domain.key_hashes.iter().zip(entries.values.iter()) {
        let vh = hash_permuted_map_val(val, &mut child, budget, depth, ctx, caches)?;
        sum = sum.wrapping_add(crate::key::mix_map_entry(kh, vh));
    }
    Ok((crate::key::finalize_map_hash(len, sum), child))
}

fn hash_permuted_function(
    entries: &MapData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary), SymmetryError> {
    if let Some(cached) = lookup_rank_domain_in(caches.rank_domain, &entries.domain, ctx.orbit) {
        let id_to_pos = cached.id_to_pos;
        let key_ids = cached.key_ids;
        let key_moved_mask = cached.key_moved_mask;
        let domain_changed = (key_moved_mask & ctx.perm_mask) != 0;
        return hash_permuted_rank_function(
            entries,
            (&id_to_pos, &key_ids, key_moved_mask, domain_changed),
            budget,
            depth,
            ctx,
            caches,
        );
    }
    if let Some((id_to_pos, key_ids, key_moved_mask, domain_changed)) =
        check_rank_function_domain(entries, ctx)
    {
        return hash_permuted_rank_function(
            entries,
            (&id_to_pos, &key_ids, key_moved_mask, domain_changed),
            budget,
            depth,
            ctx,
            caches,
        );
    }
    hash_permuted_function_general(entries, budget, depth, ctx, caches)
}

fn hash_permuted_rank_function(
    entries: &MapData,
    (id_to_pos, key_ids, key_moved_mask, domain_changed): (&[u8], &[u8], u64, bool),
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary), SymmetryError> {
    let len = entries.values.len();
    depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, len)?;
    let mut child = ChildSummary {
        moved_mask: key_moved_mask,
        max_depth: 1,
        self_compare_safe: true,
    };
    let mut sum = 0_u64;
    let inv_table = ctx.orbit.inv_perm_table(ctx.perm_idx);
    for dst_idx in 0..len {
        let src_idx = if !domain_changed || key_ids[dst_idx] == u8::MAX {
            dst_idx
        } else {
            usize::from(id_to_pos[usize::from(inv_table[usize::from(key_ids[dst_idx])])])
        };
        let vh = hash_permuted_map_val(
            &entries.values[src_idx],
            &mut child,
            budget,
            depth,
            ctx,
            caches,
        )?;
        sum = sum.wrapping_add(crate::key::mix_map_entry(
            entries.domain.key_hashes[dst_idx],
            vh,
        ));
    }
    Ok((crate::key::finalize_map_hash(len, sum), child))
}

fn hash_permuted_function_general(
    entries: &MapData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary), SymmetryError> {
    for key in &entries.domain.keys {
        check_key_depth(key, depth)?;
    }
    let len = entries.values.len();
    let mut child = ChildSummary::EMPTY;
    let mut sum = 0_u64;
    for (key, val) in entries.domain.keys.iter().zip(entries.values.iter()) {
        let (kh, ks) = hash_permuted_value(key, budget, depth, ctx, caches)?;
        let (vh, vs) = hash_permuted_value(val, budget, depth, ctx, caches)?;
        child.merge(ks);
        child.merge(vs);
        sum = sum.wrapping_add(crate::key::mix_map_entry(kh, vh));
    }
    Ok((crate::key::finalize_map_hash(len, sum), child))
}

fn try_hash_moved_model_set(
    set: &SetData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<Option<(u64, ChildSummary)>, SymmetryError> {
    let n = set.elements.canonical_len();
    let mut src_mask = 0_u64;
    let mut img_mask = 0_u64;
    if set.elements.has_no_dups() {
        for elem in &set.elements.raw {
            let Repr::Model(name) = &elem.0 else {
                return Ok(None);
            };
            let Some(id) = ctx.orbit.lookup_model(name) else {
                return Ok(None);
            };
            src_mask |= 1_u64 << id;
            img_mask |= 1_u64 << ctx.perm_table[usize::from(id)];
        }
    } else if let Some(canon) = set.elements.canonical_order_cow() {
        for &idx in canon.as_ref() {
            let Repr::Model(name) = &set.elements.raw[idx].0 else {
                return Ok(None);
            };
            let Some(id) = ctx.orbit.lookup_model(name) else {
                return Ok(None);
            };
            src_mask |= 1_u64 << id;
            img_mask |= 1_u64 << ctx.perm_table[usize::from(id)];
        }
    }
    depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, set.elements.raw.len())?;
    let mut sum = 0_u64;
    let mut bits = img_mask;
    while bits != 0 {
        let img_id = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
        bits &= bits - 1;
        sum = sum.wrapping_add(crate::key::mix_set_elem(ctx.orbit.moved_hashes[img_id]));
    }
    Ok(Some((
        crate::key::finalize_set_hash(n, sum),
        ChildSummary {
            moved_mask: src_mask,
            max_depth: 1,
            self_compare_safe: set.elements.raw.len() <= 1,
        },
    )))
}

fn hash_permuted_set(
    set: &SetData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut HashCaches<'_>,
) -> Result<(u64, ChildSummary, bool), SymmetryError> {
    let no_dups = set.elements.canonical_len() == set.elements.raw.len();
    if set.key_range.is_some() {
        if !set.elements.raw.is_empty() {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, set.elements.raw.len())?;
        }
        return Ok((
            set.hash,
            ChildSummary {
                moved_mask: 0,
                max_depth: u16::from(!set.elements.raw.is_empty()),
                self_compare_safe: set.elements.raw.len() <= 1,
            },
            no_dups,
        ));
    }
    if let Some((hash, child)) = try_hash_moved_model_set(set, budget, depth, ctx)? {
        return Ok((hash, child, no_dups));
    }
    let n = set.elements.canonical_len();
    let mut child = ChildSummary::EMPTY;
    let mut sum = 0_u64;
    let raw = &set.elements.raw;
    if no_dups {
        for elem in raw {
            let (eh, es) = hash_permuted_value(elem, budget, depth, ctx, caches)?;
            child.merge(es);
            sum = sum.wrapping_add(crate::key::mix_set_elem(eh));
        }
    } else if let Some(canon) = set.elements.canonical_order_cow() {
        for &raw_idx in canon.as_ref() {
            let (eh, es) = hash_permuted_value(&raw[raw_idx], budget, depth, ctx, caches)?;
            child.merge(es);
            sum = sum.wrapping_add(crate::key::mix_set_elem(eh));
        }
    }
    child.self_compare_safe =
        set.elements.raw.is_empty() || (set.elements.raw.len() == 1 && child.self_compare_safe);
    if (child.moved_mask & ctx.perm_mask) == 0 {
        return Ok((set.hash, child, no_dups));
    }
    Ok((crate::key::finalize_set_hash(n, sum), child, no_dups))
}
