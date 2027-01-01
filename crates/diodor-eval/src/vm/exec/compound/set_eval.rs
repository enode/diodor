//! Fast set mutations, indexed membership probes, set algebra, and tuple/edge
//! filtering helpers for the Tier 2 register VM executor.

use diodor_values::{Enumeration, Kind, Native, Shape, Value};

use super::super::super::ir::BitsetBinOp;
use super::super::super::value::SetUse;
use super::super::super::value::VmUpdateCache;
use super::cache_builders::finish_cached_set;
use super::family_disjoint::is_long_interval;

/// Whether a set holds an item, once it was looked up among the elements. TLC
/// can fail to convert one that is not there.
#[inline]
pub(in super::super) fn settled(
    set: &Value,
    item: &Value,
    found: bool,
    native: Native<'_>,
) -> Option<bool> {
    if !found && set.origin().converts() {
        native.test_absent(set, item).ok()?;
    }
    Some(found)
}

pub(in super::super) fn fast_union_singleton_cached(
    cache: &mut VmUpdateCache,
    set: &Value,
    item: Value,
    native: Native<'_>,
) -> Option<Value> {
    Some(insert_cached(cache, set, item, native)?.grown_from(set))
}

fn insert_cached(
    cache: &mut VmUpdateCache,
    set: &Value,
    item: Value,
    native: Native<'_>,
) -> Option<Value> {
    if set.kind() != Kind::Set {
        return None;
    }
    if super::super::scalar::fast_explicit_set_contains_cached(cache, set, &item, native)? {
        return Some(set.clone());
    }
    if set.explicit_set_raw().is_some() {
        return set.set_insert_unique(item);
    }
    let mut vals: Vec<Value> = native.enumerate(set, Enumeration::Stored).ok()?.collect();
    vals.push(item);
    Some(Value::set(vals))
}

pub(in super::super) fn fast_union_singleton(
    set: &Value,
    item: Value,
    native: Native<'_>,
) -> Option<Value> {
    Some(insert(set, item, native)?.grown_from(set))
}

fn insert(set: &Value, item: Value, native: Native<'_>) -> Option<Value> {
    if set.kind() != Kind::Set {
        return None;
    }
    if super::super::scalar::fast_explicit_set_contains(set, &item, native)? {
        return Some(set.clone());
    }
    if set.explicit_set_raw().is_some() {
        return set.set_insert_unique(item);
    }
    let mut vals: Vec<Value> = native.enumerate(set, Enumeration::Stored).ok()?.collect();
    vals.push(item);
    Some(Value::set(vals))
}

pub(super) fn fast_remove_singleton(
    set: &Value,
    item: &Value,
    native: Native<'_>,
) -> Option<Value> {
    Some(remove(set, item, native)?.shrunk_from(set))
}

fn remove(set: &Value, item: &Value, native: Native<'_>) -> Option<Value> {
    let raw = set.explicit_set_raw()?;
    let mut found_pos = None;
    let mut dup_match = false;
    for (pos, cand) in raw.iter().enumerate() {
        let eq = match super::super::scalar::fast_val_eq_inline(cand, item, native) {
            Some(b) => b,
            None => native.eq(cand, item).ok()?,
        };
        if eq {
            if found_pos.is_some() {
                dup_match = true;
                break;
            }
            found_pos = Some(pos);
        }
    }
    if dup_match {
        let mut out = Vec::with_capacity(raw.len());
        for cand in raw {
            let eq = match super::super::scalar::fast_val_eq_inline(cand, item, native) {
                Some(b) => b,
                None => native.eq(cand, item).ok()?,
            };
            if !eq {
                out.push(cand.clone());
            }
        }
        return Some(Value::set(out));
    }
    match found_pos {
        None => Some(set.clone()),
        Some(pos) => set.set_remove_raw(pos),
    }
}

pub(super) fn fast_replace_elem(
    set: &Value,
    remove: &Value,
    add: Value,
    native: Native<'_>,
) -> Option<Value> {
    let made = replace(set, remove, add, native)?;
    let origin = set.origin();
    Some(if origin.is_listed() {
        made
    } else {
        made.with_origin(set.origin_without(remove).stored().grown())
    })
}

fn replace(set: &Value, remove: &Value, add: Value, native: Native<'_>) -> Option<Value> {
    if set.kind() != Kind::Set {
        return None;
    }
    let Some(raw) = set.explicit_set_raw() else {
        let removed = fast_remove_singleton(set, remove, native)?;
        return fast_union_singleton(&removed, add, native);
    };
    let mut rem_pos = None;
    let mut rem_dup = false;
    let mut add_pos = None;
    for (pos, cand) in raw.iter().enumerate() {
        let is_rem = if cand.ptr_eq(remove) {
            true
        } else {
            match super::super::scalar::fast_val_eq_inline(cand, remove, native) {
                Some(b) => b,
                None => native.eq(cand, remove).ok()?,
            }
        };
        if is_rem {
            if rem_pos.is_some() {
                rem_dup = true;
                break;
            }
            rem_pos = Some(pos);
        }
        if add_pos.is_none() {
            let is_add = if cand.ptr_eq(&add) {
                true
            } else {
                match super::super::scalar::fast_val_eq_inline(cand, &add, native) {
                    Some(b) => b,
                    None => native.eq(cand, &add).ok()?,
                }
            };
            if is_add {
                add_pos = Some(pos);
            }
        }
    }
    if rem_dup {
        let removed = fast_remove_singleton(set, remove, native)?;
        return fast_union_singleton(&removed, add, native);
    }
    match (rem_pos, add_pos) {
        (None, Some(_)) => Some(set.clone()),
        (None, None) => set.set_insert_unique(add),
        (Some(rp), Some(ap)) if rp == ap => Some(set.clone()),
        (Some(rp), Some(_)) => set.set_remove_raw(rp),
        (Some(rp), None) => set.set_replace_raw_unique(rp, add.clone()).or_else(|| {
            let mut out = Vec::with_capacity(raw.len());
            out.extend_from_slice(&raw[..rp]);
            out.push(add);
            out.extend_from_slice(&raw[rp + 1..]);
            Some(Value::set(out))
        }),
    }
}

pub(super) fn fast_union_batch(
    cache: &mut VmUpdateCache,
    base: &Value,
    added: &mut Vec<Value>,
    native: Native<'_>,
) -> Option<Value> {
    Some(insert_batch(cache, base, added, native)?.grown_from(base))
}

fn insert_batch(
    cache: &mut VmUpdateCache,
    base: &Value,
    added: &mut Vec<Value>,
    native: Native<'_>,
) -> Option<Value> {
    if base.kind() != Kind::Set {
        added.clear();
        return None;
    }
    if added.is_empty() {
        return Some(base.clone());
    }
    if added.len() == 1 {
        let v = added.pop()?;
        return fast_union_singleton(base, v, native);
    }
    let Some(raw) = base.explicit_set_raw() else {
        let mut out = base.clone();
        for v in added.drain(..) {
            out = fast_union_singleton(&out, v, native)?;
        }
        return Some(out);
    };
    let use_pair = raw.len() >= 8 && cache.lookup_pair_edge_index(base).is_some();
    let write = if use_pair {
        let idx = cache.lookup_pair_edge_index(base)?;
        dedup_batch_against_base(added, native, |e| {
            in_pair_set_with_index(base, raw, idx, e, native)
        })?
    } else if raw.len() >= 8
        && (cache.has_elem_set_index(base) || added.len() >= 4 || raw.len() >= 24)
        && let Some(idx) =
            cache.get_or_build_elem_set_index(base, raw, super::super::scalar::fast_elem_hash)
    {
        dedup_batch_against_base(added, native, |e| {
            in_explicit_set_with_index(base, raw, idx, e, native)
        })?
    } else {
        dedup_batch_against_base(added, native, |e| {
            super::super::scalar::fast_explicit_set_contains(base, e, native)
        })?
    };
    added.truncate(write);
    if added.is_empty() {
        return Some(base.clone());
    }
    if added.len() == 1 {
        let v = added.pop()?;
        return base.set_insert_unique(v);
    }
    let out = base.set_union_slice_unique(added);
    added.clear();
    out
}

#[inline]
fn dedup_batch_against_base(
    added: &mut [Value],
    native: Native<'_>,
    mut in_base: impl FnMut(&Value) -> Option<bool>,
) -> Option<usize> {
    let mut write = 0_usize;
    for read in 0..added.len() {
        if in_base(&added[read])? {
            continue;
        }
        let mut dup = false;
        for existing in &added[..write] {
            if super::super::scalar::fast_val_eq_inline(existing, &added[read], native)? {
                dup = true;
                break;
            }
        }
        if !dup {
            if write != read {
                added.swap(write, read);
            }
            write += 1;
        }
    }
    Some(write)
}

#[inline]
pub(super) fn in_pair_set_with_index(
    base: &Value,
    raw: &[Value],
    index: &super::super::super::value::PairEdgeIndexEntry,
    elem: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if let Some([a, b]) = elem.as_tuple()
        && let Some((shape, h)) = super::super::scalar::fast_pair_hash(a, b)
        && index.shape == shape
    {
        let mask = index.mask;
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps <= mask {
            let entry = index.slots[probe];
            if entry == 0 {
                return Some(false);
            }
            let cand = &raw[usize::try_from(entry - 1).ok()?];
            let items = cand.as_tuple()?;
            if items.len() != 2 {
                return None;
            }
            if super::super::scalar::fast_val_eq_inline(a, &items[0], native)?
                && super::super::scalar::fast_val_eq_inline(b, &items[1], native)?
            {
                return Some(true);
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
        return Some(false);
    }
    super::super::scalar::fast_explicit_set_contains(base, elem, native)
}

#[inline]
pub(super) fn in_explicit_set_with_index(
    base: &Value,
    raw: &[Value],
    index: &super::super::super::value::PairEdgeIndexEntry,
    elem: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if let Some((shape, h)) = super::super::scalar::fast_elem_hash(elem)
        && index.shape == shape
    {
        let mask = index.mask;
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps <= mask {
            let entry = index.slots[probe];
            if entry == 0 {
                return Some(false);
            }
            let cand = &raw[usize::try_from(entry - 1).ok()?];
            if super::super::scalar::fast_val_eq_inline(cand, elem, native)? {
                return Some(true);
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
        return Some(false);
    }
    super::super::scalar::fast_explicit_set_contains(base, elem, native)
}

/// Whether a listed set holds a pair that equals none of its elements. TLC
/// can fail to convert it.
pub(in super::super) fn holds_other_pair(
    set: &Value,
    a: &Value,
    b: &Value,
    native: Native<'_>,
) -> Option<bool> {
    if set.origin().is_list_or_product() {
        return Some(false);
    }
    let pair = Value::tuple(vec![a.clone(), b.clone()]).ok()?;
    settled(set, &pair, false, native)
}

pub(super) fn eval_set_bin(
    cache: &mut VmUpdateCache,
    (op, made_for): (BitsetBinOp, SetUse),
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if lhs.kind() != Kind::Set || rhs.kind() != Kind::Set {
        return None;
    }
    if made_for != SetUse::Filter && lhs.origin().is_listed() && rhs.origin().is_listed() {
        return made_from_sets(cache, op, lhs, rhs, native);
    }
    combine_unlisted(cache, (op, made_for), lhs, rhs, native)
}

/// The same for sets that TLC does not list, and for a filter.
#[inline(never)]
fn combine_unlisted(
    cache: &mut VmUpdateCache,
    (op, made_for): (BitsetBinOp, SetUse),
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let (left, right) = (lhs.origin(), rhs.origin());
    if made_for == SetUse::Filter {
        // Once it is stored, a filter over a set that TLC does not list is a
        // plain set, but not a list.
        let origin = right.filtered().stored();
        return Some(lhs.clone().with_origin(origin));
    }
    // The interpreter tests an item against both sets. The elements that are
    // left do not tell what TLC compares it with.
    let is_tested =
        made_for == SetUse::Test || (made_for == SetUse::Named && op != BitsetBinOp::Union);
    if is_tested && (left.converts() || right.converts()) {
        return None;
    }
    // The interpreter keeps sets that convert an item in different ways.
    if left.converts() && right.converts() && !left.converts_as(right) {
        return None;
    }
    if op == BitsetBinOp::Union {
        return union_of_unlisted(cache, lhs, rhs, native);
    }
    let want = op == BitsetBinOp::Inter;
    // TLC lists the first set that it can list, and tests its elements.
    if want && right.is_listed() && !left.is_listed() {
        return eval_set_inter_diff(cache, want, (rhs, rhs.explicit_set_raw()), lhs, native);
    }
    let made = eval_set_inter_diff(cache, want, (lhs, lhs.explicit_set_raw()), rhs, native)?;
    Some(made.with_origin(if left.is_listed() {
        left
    } else {
        lhs.part_origin().stored()
    }))
}

/// A union of which TLC does not list both sets. The interpreter keeps the sets
/// apart if that can matter.
fn union_of_unlisted(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let adds_nothing = |set: &Value| set.origin().is_listed() && set.is_empty_set();
    if adds_nothing(lhs) {
        return Some(rhs.clone());
    }
    if adds_nothing(rhs) {
        return Some(lhs.clone());
    }
    let (base, added) = if lhs.origin().is_listed() {
        (rhs, lhs)
    } else {
        (lhs, rhs)
    };
    if let Some(items) = added.explicit_set_raw()
        && added.origin().is_listed()
        && items.len() <= 8
    {
        return fast_union_batch(cache, base, &mut items.to_vec(), native);
    }
    let origin = lhs.origin().with(rhs.origin());
    let made = made_from_sets(cache, BitsetBinOp::Union, lhs, rhs, native)?;
    let elements = made.explicit_set_raw()?;
    let is_plain =
        Shape::accepts_all(elements) && elements.iter().all(|item| origin.admit(item).is_ok());
    is_plain.then(|| made.with_origin(origin))
}

#[cold]
#[inline(never)]
fn sets_compare(left: &[Value], right: &[Value]) -> bool {
    Shape::accepts_all(left.iter().chain(right))
}

/// The elements of a union, intersection or difference.
fn made_from_sets(
    cache: &mut VmUpdateCache,
    op: BitsetBinOp,
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let lhs_raw = lhs.explicit_set_raw();
    let rhs_raw = rhs.explicit_set_raw();
    let lhs_empty = lhs_raw.is_some_and(<[_]>::is_empty);
    let rhs_empty = rhs_raw.is_some_and(<[_]>::is_empty);
    if op == BitsetBinOp::Union {
        if lhs_empty {
            return Some(rhs.clone());
        }
        if rhs_empty || lhs.ptr_eq(rhs) {
            return Some(lhs.clone());
        }
        if let (Some(lraw), Some(rraw)) = (lhs_raw, rhs_raw) {
            if lraw.len() > 8 && rraw.len() <= 8 {
                let mut buf = rraw.to_vec();
                return fast_union_batch(cache, lhs, &mut buf, native);
            }
            if rraw.len() > 8 && lraw.len() <= 8 {
                let mut buf = lraw.to_vec();
                return fast_union_batch(cache, rhs, &mut buf, native);
            }
            // TLC compares an element of one set with those of the other.
            if !lraw[0].kind_compares_with(&rraw[0])
                || lraw[0].kind() == Kind::Set && !sets_compare(lraw, rraw)
            {
                return None;
            }
            return lhs.set_union(rhs);
        }
        if is_long_interval(lhs) || is_long_interval(rhs) {
            return None;
        }
        let mut vals: Vec<Value> = native.enumerate(lhs, Enumeration::Stored).ok()?.collect();
        let own = vals.len();
        vals.extend(native.enumerate(rhs, Enumeration::Stored).ok()?);
        // TLC compares an element of one set with those of the other.
        if let (Some(first), Some(other)) = (vals.first(), vals.get(own))
            && !first.kind_compares_with(other)
        {
            return None;
        }
        return Some(Value::set(vals));
    }
    if lhs_empty {
        return Some(lhs.clone());
    }
    if rhs_empty {
        return Some(if op == BitsetBinOp::Inter {
            rhs.clone()
        } else {
            lhs.clone()
        });
    }
    if lhs.ptr_eq(rhs) {
        return Some(if op == BitsetBinOp::Inter {
            lhs.clone()
        } else {
            Value::empty_set()
        });
    }
    eval_set_inter_diff(cache, op == BitsetBinOp::Inter, (lhs, lhs_raw), rhs, native)
}

fn eval_set_inter_diff(
    cache: &mut VmUpdateCache,
    want: bool,
    (lhs, lhs_raw): (&Value, Option<&[Value]>),
    rhs: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let mut out = Vec::new();
    if let Some(lr) = lhs_raw {
        for item in lr {
            if super::super::scalar::fast_explicit_set_contains_cached(cache, rhs, item, native)?
                == want
            {
                out.push(item.clone());
            }
        }
        if out.is_empty() {
            return Some(Value::empty_set());
        }
        if out.len() == lr.len() {
            return Some(lhs.clone());
        }
        return Some(Value::set(out));
    }
    let ord = if lhs.interval_bounds().is_some() {
        Enumeration::Bindings
    } else {
        Enumeration::Stored
    };
    for item in native.enumerate(lhs, ord).ok()? {
        if super::super::scalar::fast_explicit_set_contains_cached(cache, rhs, &item, native)?
            == want
        {
            out.push(item);
        }
    }
    Some(Value::set(out))
}

pub(super) fn eval_filter_tuple_field_eq(
    cache: &mut VmUpdateCache,
    shared_id: u64,
    (set, raw): (&Value, &[Value]),
    target: &Value,
    (pos, empty_zero): (usize, bool),
    native: Native<'_>,
) -> Option<Value> {
    if let Some(bucket) = native
        .set_tuple_elem_bucket(set, pos, empty_zero, target)
        .ok()?
    {
        if bucket.is_empty() {
            return Some(Value::empty_set());
        }
        if bucket.len() <= super::super::super::value::MAX_BUILD_CACHE_ARITY {
            let mut refs = [&raw[bucket[0]]; super::super::super::value::MAX_BUILD_CACHE_ARITY];
            for (slot, &idx) in refs.iter_mut().zip(bucket.iter()) {
                *slot = &raw[idx];
            }
            let layout_key = 3_u32 << 16;
            if let Some((cidx, tags, hit)) =
                cache.lookup_build_refs(0, layout_key, &refs[..bucket.len()])
            {
                if let Some(s) = hit {
                    return Some(s);
                }
                let out: Vec<Value> = bucket.iter().map(|&idx| raw[idx].clone()).collect();
                let s = Value::set(out.iter().cloned());
                cache.store_build(cidx, 0, layout_key, tags, &out, &s);
                return Some(s);
            }
        }
        let mut out: Vec<Value> = bucket.iter().map(|&idx| raw[idx].clone()).collect();
        return Some(finish_cached_set(cache, shared_id, &mut out));
    }
    let target_int = target.as_int();
    let mut out = Vec::new();
    for elem in raw {
        let items = elem.as_tuple()?;
        let eq = if items.is_empty() {
            if !empty_zero {
                return None;
            }
            match target_int {
                Some(n) => n == 0,
                None => super::super::scalar::fast_val_eq_inline(&Value::int(0), target, native)?,
            }
        } else {
            let field = items.get(pos)?;
            super::super::scalar::fast_val_eq_inline(field, target, native)?
        };
        if eq {
            out.push(elem.clone());
        }
    }
    Some(finish_cached_set(cache, shared_id, &mut out))
}

pub(super) fn eval_filter_edges_multi(
    cache: &mut VmUpdateCache,
    verts: &Value,
    edges: &Value,
    sources: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if verts.kind() != Kind::Set || edges.kind() != Kind::Set || sources.kind() != Kind::Set {
        return None;
    }
    let edges_raw = edges.explicit_set_raw()?;
    if verts.explicit_set_raw().is_some_and(<[_]>::is_empty)
        || sources.explicit_set_raw().is_some_and(<[_]>::is_empty)
        || edges_raw.is_empty()
    {
        return Some(Value::empty_set());
    }
    if edges_raw.len() >= 8
        && let Some(src_raw) = sources.explicit_set_raw()
        && src_raw.len() <= edges_raw.len()
        && let Some(indexed) =
            try_filter_edges_multi_indexed(cache, verts, (edges, edges_raw), src_raw, native)
    {
        return Some(indexed);
    }
    if let Some(verts_raw) = verts.explicit_set_raw()
        && verts_raw.len() <= 64
        && let Some(fast) = try_filter_edges_multi_scan_bitset(
            cache,
            (verts, verts_raw),
            edges_raw,
            sources,
            native,
        )
    {
        return Some(fast);
    }
    let mut out: Vec<Value> = Vec::new();
    for edge in edges_raw {
        let items = edge.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        if !super::super::scalar::fast_explicit_set_contains_cached(
            cache, sources, &items[0], native,
        )? {
            continue;
        }
        if !super::super::scalar::fast_explicit_set_contains_cached(
            cache, verts, &items[1], native,
        )? {
            continue;
        }
        let mut dup = false;
        for existing in &out {
            if super::super::scalar::fast_val_eq_inline(existing, &items[1], native)? {
                dup = true;
                break;
            }
        }
        if !dup {
            out.push(items[1].clone());
        }
    }
    Some(Value::set(out))
}

#[inline]
fn lookup_vert_idx_in_index(
    index: &super::super::super::value::PairEdgeIndexEntry,
    verts_raw: &[Value],
    nb: &Value,
    native: Native<'_>,
) -> super::super::super::value::VertLookup {
    let Some((sh, h)) = super::super::scalar::fast_elem_hash(nb) else {
        return super::super::super::value::VertLookup::Deopt;
    };
    if sh != index.shape {
        return super::super::super::value::VertLookup::Deopt;
    }
    let mask = index.mask;
    let mut probe = usize::try_from(h).unwrap_or(0) & mask;
    let mut steps = 0_usize;
    while steps <= mask {
        let entry = index.slots[probe];
        if entry == 0 {
            return super::super::super::value::VertLookup::Missing;
        }
        let Ok(idx) = usize::try_from(entry - 1) else {
            return super::super::super::value::VertLookup::Deopt;
        };
        let cand = &verts_raw[idx];
        if cand.ptr_eq(nb) {
            return super::super::super::value::VertLookup::Found(idx);
        }
        match super::super::scalar::fast_val_eq_inline(cand, nb, native) {
            Some(true) => return super::super::super::value::VertLookup::Found(idx),
            Some(false) => {}
            None => return super::super::super::value::VertLookup::Deopt,
        }
        probe = (probe + 1) & mask;
        steps += 1;
    }
    super::super::super::value::VertLookup::Missing
}

#[inline]
fn collect_neighbors_indexed_verts(
    v_index: &super::super::super::value::PairEdgeIndexEntry,
    verts_raw: &[Value],
    edges_raw: &[Value],
    edge_idxs: &[u16],
    native: Native<'_>,
) -> Option<Value> {
    let mut out = Vec::with_capacity(edge_idxs.len().min(verts_raw.len()));
    if verts_raw.len() <= 64 {
        let mut seen = 0_u64;
        for &idx in edge_idxs {
            let nb = &edges_raw[usize::from(idx)].as_tuple()?[1];
            match lookup_vert_idx_in_index(v_index, verts_raw, nb, native) {
                super::super::super::value::VertLookup::Found(v_idx) => {
                    let bit = 1_u64 << v_idx;
                    if (seen & bit) == 0 {
                        seen |= bit;
                        out.push(nb.clone());
                    }
                }
                super::super::super::value::VertLookup::Missing => {}
                super::super::super::value::VertLookup::Deopt => return None,
            }
        }
    } else {
        let mut seen = vec![0_u64; verts_raw.len().div_ceil(64)];
        for &idx in edge_idxs {
            let nb = &edges_raw[usize::from(idx)].as_tuple()?[1];
            match lookup_vert_idx_in_index(v_index, verts_raw, nb, native) {
                super::super::super::value::VertLookup::Found(v_idx) => {
                    let word = v_idx >> 6;
                    let bit = 1_u64 << (v_idx & 63);
                    if (seen[word] & bit) == 0 {
                        seen[word] |= bit;
                        out.push(nb.clone());
                    }
                }
                super::super::super::value::VertLookup::Missing => {}
                super::super::super::value::VertLookup::Deopt => return None,
            }
        }
    }
    Some(Value::set(out))
}

#[inline]
fn collect_filtered_neighbors_with_verts(
    cache: &mut VmUpdateCache,
    verts: &Value,
    edges_raw: &[Value],
    edge_idxs: &[u16],
    native: Native<'_>,
) -> Option<Value> {
    if edge_idxs.is_empty() {
        return Some(Value::empty_set());
    }
    if let Some(verts_raw) = verts.explicit_set_raw() {
        if verts_raw.len() >= 8
            && let Some(v_index) = cache.get_or_build_elem_set_index(
                verts,
                verts_raw,
                super::super::scalar::fast_elem_hash,
            )
        {
            return collect_neighbors_indexed_verts(
                v_index, verts_raw, edges_raw, edge_idxs, native,
            );
        }
        if verts_raw.len() < 8 {
            let mut out = Vec::with_capacity(edge_idxs.len().min(verts_raw.len()));
            let mut seen = 0_u64;
            for &idx in edge_idxs {
                let nb = &edges_raw[usize::from(idx)].as_tuple()?[1];
                for (v_idx, v) in verts_raw.iter().enumerate() {
                    if v.ptr_eq(nb) || super::super::scalar::fast_val_eq_inline(v, nb, native)? {
                        let bit = 1_u64 << v_idx;
                        if (seen & bit) == 0 {
                            seen |= bit;
                            out.push(nb.clone());
                        }
                        break;
                    }
                }
            }
            return Some(Value::set(out));
        }
    }
    let mut out: Vec<Value> = Vec::with_capacity(edge_idxs.len());
    for &idx in edge_idxs {
        let nb = &edges_raw[usize::from(idx)].as_tuple()?[1];
        if !super::super::scalar::fast_explicit_set_contains_cached(cache, verts, nb, native)? {
            continue;
        }
        let mut dup = false;
        for existing in &out {
            if super::super::scalar::fast_val_eq_inline(existing, nb, native)? {
                dup = true;
                break;
            }
        }
        if !dup {
            out.push(nb.clone());
        }
    }
    Some(Value::set(out))
}

fn try_filter_edges_multi_scan_bitset(
    cache: &mut VmUpdateCache,
    (verts, verts_raw): (&Value, &[Value]),
    edges_raw: &[Value],
    sources: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let mut edge_idxs = Vec::new();
    for (idx, edge) in edges_raw.iter().enumerate() {
        let items = edge.as_tuple()?;
        if items.len() != 2 {
            return None;
        }
        if !super::super::scalar::fast_explicit_set_contains_cached(
            cache, sources, &items[0], native,
        )? {
            continue;
        }
        edge_idxs.push(u16::try_from(idx).ok()?);
    }
    if verts_raw.is_empty() || edge_idxs.is_empty() {
        return Some(Value::empty_set());
    }
    collect_filtered_neighbors_with_verts(cache, verts, edges_raw, &edge_idxs, native)
}

fn probe_pair_src_unordered_into(
    entry: &super::super::super::value::PairSrcUnorderedEntry,
    edges_raw: &[Value],
    (kshape, kh, key_val): (u8, u64, &Value),
    (stack_idxs, count, spill): (&mut [u16; 64], &mut usize, &mut Vec<u16>),
    native: Native<'_>,
) -> Option<()> {
    if entry.shape != kshape {
        return None;
    }
    let mask = entry.mask;
    let mut probe = usize::try_from(kh).unwrap_or(0) & mask;
    let mut steps = 0_usize;
    while steps <= mask {
        let (rep, head) = entry.slots[probe];
        if rep == 0 {
            return Some(());
        }
        let rep_src = &edges_raw[usize::from(rep - 1)].as_tuple()?[0];
        if rep_src.ptr_eq(key_val)
            || super::super::scalar::fast_val_eq_inline(rep_src, key_val, native)?
        {
            let mut cur = head;
            while cur != 0 {
                let (raw_idx, nxt) = entry.next[usize::from(cur - 1)];
                if spill.is_empty() && *count < stack_idxs.len() {
                    stack_idxs[*count] = raw_idx;
                    *count += 1;
                } else {
                    if spill.is_empty() {
                        spill.reserve(stack_idxs.len() * 2);
                        spill.extend_from_slice(&stack_idxs[..*count]);
                    }
                    spill.push(raw_idx);
                }
                cur = nxt;
            }
            return Some(());
        }
        probe = (probe + 1) & mask;
        steps += 1;
    }
    Some(())
}

fn try_filter_edges_multi_indexed(
    cache: &mut VmUpdateCache,
    verts: &Value,
    (edges, edges_raw): (&Value, &[Value]),
    src_raw: &[Value],
    native: Native<'_>,
) -> Option<Value> {
    let mut stack_idxs: [u16; 64] = [0; 64];
    let mut count = 0_usize;
    let mut spill: Vec<u16> = Vec::new();
    {
        let entry = cache.get_or_build_pair_src_unordered(
            edges,
            edges_raw,
            super::super::scalar::fast_elem_hash,
            |x, y| super::super::scalar::fast_val_eq_inline(x, y, native),
        )?;
        for s in src_raw {
            let (sh, h) = super::super::scalar::fast_elem_hash(s)?;
            probe_pair_src_unordered_into(
                entry,
                edges_raw,
                (sh, h, s),
                (&mut stack_idxs, &mut count, &mut spill),
                native,
            )?;
        }
    }
    let idxs = if spill.is_empty() {
        &stack_idxs[..count]
    } else {
        spill.as_slice()
    };
    collect_filtered_neighbors_with_verts(cache, verts, edges_raw, idxs, native)
}
