//! Cached compound-value builders, `EXCEPT` update caches, and sequence
//! mutation helpers for the Tier 2 register VM executor.

use diodor_values::{Kind, Native, SetBindingOrder, Value};

use super::super::super::value::VmUpdateCache;
use super::set_eval::{fast_remove_singleton, fast_union_singleton_cached};
use super::{
    MAX_CACHED_MAP_LEN, MAX_CACHED_SEQ_LEN, MAX_CACHED_SET_LEN, OP_SEQ_APPEND, OP_SEQ_CONCAT,
    OP_SEQ_SLICE, OP_SEQ_TAIL, OP_SET_REMOVE, OP_SET_SUBSET_TRUE, OP_SET_UNION,
};

#[inline]
pub(super) fn finish_cached_record(
    cache: &mut VmUpdateCache,
    shared_id: u64,
    layout: u16,
    ly: &diodor_values::RecordLayout,
    vals: &mut Vec<Value>,
) -> Value {
    let layout_key = u32::from(layout);
    if let Some((idx, tags, hit)) = cache.lookup_build(shared_id, layout_key, vals) {
        if let Some(rec) = hit {
            vals.clear();
            return rec;
        }
        let rec = build_record_from_slice(ly, vals);
        cache.store_build_drain(idx, shared_id, layout_key, tags, vals, &rec);
        return rec;
    }
    if !vals.is_empty() && vals.len() <= 8 {
        let rec = build_record_from_slice(ly, vals);
        vals.clear();
        rec
    } else {
        Value::record_with_layout(ly, std::mem::take(vals))
    }
}

#[inline]
fn build_record_from_slice(ly: &diodor_values::RecordLayout, vals: &[Value]) -> Value {
    let n = vals.len();
    let mut refs = [&vals[0]; 8];
    for (slot, val) in refs.iter_mut().zip(vals.iter()) {
        *slot = val;
    }
    Value::record_with_layout_refs(ly, &refs[..n])
}

#[inline]
pub(super) fn finish_cached_tuple(
    cache: &mut VmUpdateCache,
    _shared_id: u64,
    vals: &mut Vec<Value>,
) -> Option<Value> {
    if vals.is_empty() {
        return Some(Value::empty_tuple());
    }
    if vals.len() == 2
        && let Some((idx, ta, tb, hit)) = cache.lookup_tuple2(&vals[0], &vals[1])
    {
        if let Some(tup) = hit {
            vals.clear();
            return Some(tup);
        }
        let tup = Value::tuple([vals[0].clone(), vals[1].clone()]).ok()?;
        cache.store_tuple2(idx, (ta, tb), &vals[0], &vals[1], &tup);
        vals.clear();
        return Some(tup);
    }
    let layout_key = 4_u32 << 16;
    if let Some((idx, tags, hit)) = cache.lookup_build(0, layout_key, vals) {
        if let Some(tup) = hit {
            vals.clear();
            return Some(tup);
        }
        let tup = Value::tuple(vals.iter().cloned()).ok()?;
        cache.store_build_drain(idx, 0, layout_key, tags, vals, &tup);
        return Some(tup);
    }
    Value::tuple(vals.drain(..)).ok()
}

#[inline]
pub(super) fn finish_cached_set(
    cache: &mut VmUpdateCache,
    _shared_id: u64,
    vals: &mut Vec<Value>,
) -> Value {
    if vals.is_empty() {
        return Value::empty_set();
    }
    if vals.len() == 1
        && let Some((idx, tag, hit)) = cache.lookup_set1(&vals[0])
    {
        if let Some(set) = hit {
            vals.clear();
            return set;
        }
        let set = Value::set([vals[0].clone()]);
        cache.store_set1(idx, tag, &vals[0], &set);
        vals.clear();
        return set;
    }
    let layout_key = 3_u32 << 16;
    if let Some((idx, tags, hit)) = cache.lookup_build(0, layout_key, vals) {
        if let Some(set) = hit {
            vals.clear();
            return set;
        }
        let set = Value::set(vals.iter().cloned());
        cache.store_build_drain(idx, 0, layout_key, tags, vals, &set);
        return set;
    }
    Value::set(vals.drain(..))
}

#[inline]
pub(super) fn finish_cached_func(
    cache: &mut VmUpdateCache,
    shared_id: u64,
    layout: u16,
    ly: &diodor_values::FunctionLayout,
    vals: &mut Vec<Value>,
) -> Value {
    let layout_key = (1_u32 << 16) | u32::from(layout);
    if let Some((idx, tags, hit)) = cache.lookup_build(shared_id, layout_key, vals) {
        if let Some(func) = hit {
            vals.clear();
            return func;
        }
        let func = Value::function_with_layout(ly, vals.clone());
        cache.store_build_drain(idx, shared_id, layout_key, tags, vals, &func);
        return func;
    }
    Value::function_with_layout(ly, std::mem::take(vals))
}

#[inline]
pub(super) fn update_pair_disjoint(
    base: &Value,
    (key1, val1): (&Value, &Value),
    (key2, val2): (&Value, &Value),
    native: Native<'_>,
) -> Option<Value> {
    let (pos1, cur1) = native.find_entry(base, key1).ok()??;
    let (pos2, cur2) = native.find_entry(base, key2).ok()??;
    if pos1 == pos2 {
        return None;
    }
    let same1 = cur1.ptr_eq(val1) || cur1.same_representation(val1);
    let same2 = cur2.ptr_eq(val2) || cur2.same_representation(val2);
    if same1 && same2 {
        return Some(base.clone());
    }
    if same1 {
        return Some(native.update_entry_at(base, pos2, val2.clone()));
    }
    if same2 {
        return Some(native.update_entry_at(base, pos1, val1.clone()));
    }
    Some(native.update_pair_at(base, pos1, val1.clone(), pos2, val2.clone()))
}

pub(super) fn cached_update_entry(
    cache: &mut VmUpdateCache,
    base: &Value,
    key: &Value,
    val: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if val.kind() != Kind::Function
        && let Some((idx, kt, vt, hit)) = cache.lookup_map_update(base, key, val)
    {
        if let Some(res) = hit {
            return Some(res);
        }
        if base.entries().is_ok_and(|e| e.len() <= MAX_CACHED_MAP_LEN) {
            let res = native.update_entry(base, key, val.clone()).ok()??;
            cache.store_map_update(idx, (kt, vt), base, key, val, &res);
            return Some(res);
        }
    }
    native.update_entry(base, key, val.clone()).ok()?
}

pub(super) fn cached_update_nested(
    cache: &mut VmUpdateCache,
    base: &Value,
    key1: &Value,
    key2: &Value,
    val: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let int_slot =
        if let (Some(k1), Some(k2), Some(v)) = (key1.as_int(), key2.as_int(), val.as_int()) {
            let slot = cache.lookup_int_nested_update(base, k1, k2, v);
            if let Some((_, Some(hit))) = slot {
                return Some(hit);
            }
            slot.map(|(idx, _)| (idx, k1, k2, v))
        } else {
            None
        };
    let (pos1, mid) = native.find_entry(base, key1).ok()??;
    let mid_updated = cached_update_entry(cache, mid, key2, val, native)?;
    let res = if mid_updated.ptr_eq(mid) {
        base.clone()
    } else {
        native.update_entry_at(base, pos1, mid_updated)
    };
    if let Some((idx, k1, k2, v)) = int_slot
        && base.entries().is_ok_and(|e| e.len() <= MAX_CACHED_MAP_LEN)
    {
        cache.store_int_nested_update(idx, base, (k1, k2, v), &res);
    }
    Some(res)
}

pub(super) fn cached_tail_seq(cache: &mut VmUpdateCache, seq: &Value) -> Option<Value> {
    if let Some(items) = seq.as_tuple() {
        if items.is_empty() {
            return None;
        }
        if items.len() == 1 {
            return Some(Value::empty_tuple());
        }
        if items.len() <= MAX_CACHED_SEQ_LEN {
            let dummy = Value::int(0);
            if let Some((idx, tag, hit)) = cache.lookup_op(OP_SEQ_TAIL, seq, &dummy) {
                if let Some(res) = hit {
                    return Some(res);
                }
                let res = Value::tuple(items[1..].iter().cloned()).ok()?;
                cache.store_op(idx, OP_SEQ_TAIL, tag, seq, &dummy, &res);
                return Some(res);
            }
        }
        return Value::tuple(items[1..].iter().cloned()).ok();
    }
    slice_sequence(seq, 2, i32::try_from(seq.seq_len()?).ok()?, true)
}

pub(super) fn cached_append_seq(
    cache: &mut VmUpdateCache,
    seq: &Value,
    elem: &Value,
) -> Option<Value> {
    if seq
        .as_tuple()
        .is_some_and(|items| items.len() <= MAX_CACHED_SEQ_LEN)
        && let Some((idx, tag, hit)) = cache.lookup_op(OP_SEQ_APPEND, seq, elem)
    {
        if let Some(res) = hit {
            return Some(res);
        }
        let res = append_sequence(seq, elem.clone())?;
        cache.store_op(idx, OP_SEQ_APPEND, tag, seq, elem, &res);
        return Some(res);
    }
    append_sequence(seq, elem.clone())
}

pub(in super::super) fn cached_union_singleton(
    cache: &mut VmUpdateCache,
    set: &Value,
    item: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if !set.is_normalized_explicit_set()
        && set
            .explicit_set_raw()
            .is_some_and(|raw| raw.len() <= MAX_CACHED_SET_LEN)
        && cache.should_use_union_cache()
        && let Some((idx, tag, hit)) = cache.lookup_op(OP_SET_UNION, set, item)
    {
        cache.record_union_cache(hit.is_some());
        if let Some(res) = hit {
            return Some(res);
        }
        let res = fast_union_singleton_cached(cache, set, item.clone(), native)?;
        cache.store_op(idx, OP_SET_UNION, tag, set, item, &res);
        return Some(res);
    }
    fast_union_singleton_cached(cache, set, item.clone(), native)
}

pub(super) fn cached_remove_singleton(
    cache: &mut VmUpdateCache,
    set: &Value,
    item: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if !set.is_normalized_explicit_set()
        && set
            .explicit_set_raw()
            .is_some_and(|raw| raw.len() <= MAX_CACHED_SET_LEN)
        && let Some((idx, tag, hit)) = cache.lookup_op(OP_SET_REMOVE, set, item)
    {
        if let Some(res) = hit {
            return Some(res);
        }
        let res = fast_remove_singleton(set, item, native)?;
        cache.store_op(idx, OP_SET_REMOVE, tag, set, item, &res);
        return Some(res);
    }
    fast_remove_singleton(set, item, native)
}

fn append_sequence(seq: &Value, elem: Value) -> Option<Value> {
    if let Some(appended) = seq.tuple_append(elem.clone()).ok()? {
        return Some(appended);
    }
    let len = seq.seq_len()?;
    let mut out = Vec::with_capacity(len + 1);
    for i in 1..=i32::try_from(len).ok()? {
        out.push(seq.seq_get(i)?.clone());
    }
    out.push(elem);
    Value::tuple(out).ok()
}

pub(super) fn cached_slice_sequence(
    cache: &mut VmUpdateCache,
    seq: &Value,
    start: i32,
    end: i32,
    require_nonempty: bool,
) -> Option<Value> {
    if let Some(items) = seq.as_tuple() {
        let len = items.len();
        if require_nonempty && len == 0 {
            return None;
        }
        if start > end {
            return Some(Value::empty_tuple());
        }
        if start < 1 {
            return None;
        }
        let lo = usize::try_from(start - 1).ok()?;
        let hi = usize::try_from(end).ok()?;
        if hi > len {
            return None;
        }
        if lo == 0 && hi == len {
            return Some(seq.clone());
        }
        if len <= MAX_CACHED_SEQ_LEN {
            let key = Value::int((start << 16) | (end & 0xffff));
            if let Some((idx, tag, hit)) = cache.lookup_op(OP_SEQ_SLICE, seq, &key) {
                if let Some(res) = hit {
                    return Some(res);
                }
                let res = Value::tuple(items[lo..hi].iter().cloned()).ok()?;
                cache.store_op(idx, OP_SEQ_SLICE, tag, seq, &key, &res);
                return Some(res);
            }
        }
        return Value::tuple(items[lo..hi].iter().cloned()).ok();
    }
    slice_sequence(seq, start, end, require_nonempty)
}

fn slice_sequence(seq: &Value, start: i32, end: i32, require_nonempty: bool) -> Option<Value> {
    let len = seq.seq_len()?;
    if require_nonempty && len == 0 {
        return None;
    }
    if start > end {
        return Some(Value::empty_tuple());
    }
    if start < 1 {
        return None;
    }
    let lo = usize::try_from(start - 1).ok()?;
    let hi = usize::try_from(end).ok()?;
    if hi > len {
        return None;
    }
    if let Some(items) = seq.as_tuple() {
        if lo == 0 && hi == len {
            return Some(seq.clone());
        }
        return Value::tuple(items[lo..hi].iter().cloned()).ok();
    }
    let mut out = Vec::with_capacity(hi - lo);
    for i in start..=end {
        out.push(seq.seq_get(i)?.clone());
    }
    Value::tuple(out).ok()
}

pub(super) fn cached_concat_sequences(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
) -> Option<Value> {
    let llen = lhs.seq_len()?;
    let rlen = rhs.seq_len()?;
    if llen == 0 && rhs.as_tuple().is_some() {
        return Some(rhs.clone());
    }
    if rlen == 0 && lhs.as_tuple().is_some() {
        return Some(lhs.clone());
    }
    if llen + rlen <= MAX_CACHED_SEQ_LEN
        && lhs.as_tuple().is_some()
        && rhs.as_tuple().is_some()
        && let Some((idx, tag, hit)) = cache.lookup_op(OP_SEQ_CONCAT, lhs, rhs)
    {
        if let Some(res) = hit {
            return Some(res);
        }
        let res = concat_sequences(lhs, rhs)?;
        cache.store_op(idx, OP_SEQ_CONCAT, tag, lhs, rhs, &res);
        return Some(res);
    }
    concat_sequences(lhs, rhs)
}

fn concat_sequences(lhs: &Value, rhs: &Value) -> Option<Value> {
    let llen = lhs.seq_len()?;
    let rlen = rhs.seq_len()?;
    if llen == 0 && rhs.as_tuple().is_some() {
        return Some(rhs.clone());
    }
    if rlen == 0 && lhs.as_tuple().is_some() {
        return Some(lhs.clone());
    }
    let mut out = Vec::with_capacity(llen.checked_add(rlen)?);
    extend_seq_into(&mut out, lhs, llen)?;
    extend_seq_into(&mut out, rhs, rlen)?;
    Value::tuple(out).ok()
}

pub(super) fn extend_seq_into(out: &mut Vec<Value>, seq: &Value, len: usize) -> Option<()> {
    if let Some(items) = seq.as_tuple() {
        out.extend_from_slice(items);
    } else {
        for i in 1..=i32::try_from(len).ok()? {
            out.push(seq.seq_get(i)?.clone());
        }
    }
    Some(())
}

pub(super) fn fold_concat_buf(base: &Value, buf: &mut Vec<Value>) -> Option<Value> {
    let base_len = base.seq_len()?;
    if buf.is_empty() && base.as_tuple().is_some() {
        return Some(base.clone());
    }
    let mut total = base_len;
    for seq in buf.iter() {
        total = total.checked_add(seq.seq_len()?)?;
    }
    if total == 0 {
        buf.clear();
        return Some(Value::empty_tuple());
    }
    let mut out = Vec::with_capacity(total);
    extend_seq_into(&mut out, base, base_len)?;
    for seq in buf.drain(..).rev() {
        let len = seq.seq_len()?;
        extend_seq_into(&mut out, &seq, len)?;
    }
    Value::tuple(out).ok()
}

#[inline]
fn eval_set_subset_verified_rhs(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
    native: Native<'_>,
) -> bool {
    cache.sync_text_order(native.text_order_id());
    let slot = cache.lookup_op(OP_SET_SUBSET_TRUE, lhs, rhs);
    if let Some((_, _, Some(_))) = slot {
        return true;
    }
    let prov = native.set_append_provenance(lhs);
    let parent_slot = prov
        .as_ref()
        .and_then(|(parent, _)| cache.lookup_op(OP_SET_SUBSET_TRUE, parent, rhs));
    let parent_hit = parent_slot
        .as_ref()
        .is_some_and(|(_, _, hit)| hit.is_some());
    let ok = if parent_hit && let Some((_, base_len)) = prov {
        eval_set_subset_verified_rhs_slice(cache, lhs, rhs, base_len, native)
    } else {
        eval_set_subset_verified_rhs_slice(cache, lhs, rhs, 0, native)
    };
    if !ok {
        return false;
    }
    if let Some((idx, tag, _)) = slot {
        cache.store_op(idx, OP_SET_SUBSET_TRUE, tag, lhs, rhs, &Value::bool(true));
    }
    if !parent_hit
        && let Some((parent, _)) = prov
        && let Some((p_idx, p_tag, None)) = parent_slot
    {
        cache.store_op(
            p_idx,
            OP_SET_SUBSET_TRUE,
            p_tag,
            &parent,
            rhs,
            &Value::bool(true),
        );
    }
    true
}

#[inline]
fn eval_set_subset_verified_rhs_slice(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
    start: usize,
    native: Native<'_>,
) -> bool {
    let (Some(lhs_raw), Some(rhs_raw)) = (lhs.explicit_set_raw(), rhs.explicit_set_raw()) else {
        return false;
    };
    if lhs_raw.len() < 2 || rhs_raw.len() < 8 || start >= lhs_raw.len() {
        return false;
    }
    if cache.get_or_build_record_set_index(rhs, rhs_raw).is_none()
        || native.set_binding_order(rhs).is_err()
    {
        return false;
    }
    lhs_raw[start..].iter().all(|elem| {
        elem.kind() == Kind::Record
            && cache.record_set_contains_cached(rhs, rhs_raw, elem, native) == Some(true)
    })
}

pub(super) fn eval_set_subset(
    cache: &mut VmUpdateCache,
    lhs: &Value,
    rhs: &Value,
    strict: bool,
    native: Native<'_>,
) -> Option<bool> {
    if lhs.kind() != Kind::Set || rhs.kind() != Kind::Set {
        return None;
    }
    if lhs.ptr_eq(rhs) {
        return Some(!strict);
    }
    if !strict && eval_set_subset_verified_rhs(cache, lhs, rhs, native) {
        return Some(true);
    }
    let order = native.set_binding_order(lhs).ok()?;
    match order {
        SetBindingOrder::Interval { low, high } => {
            if low <= high && high == i32::MAX {
                return None;
            }
            let mut cur = low;
            while cur <= high {
                if !super::super::scalar::fast_explicit_set_contains_cached(
                    cache,
                    rhs,
                    &Value::int(cur),
                    native,
                )? {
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
                if !super::super::scalar::fast_explicit_set_contains_cached(
                    cache, rhs, elem, native,
                )? {
                    return Some(false);
                }
            }
        }
        SetBindingOrder::Indexed { raw, order } => {
            for &pos in order.iter() {
                if !super::super::scalar::fast_explicit_set_contains_cached(
                    cache, rhs, &raw[pos], native,
                )? {
                    return Some(false);
                }
            }
        }
    }
    if strict {
        Some(!native.eq(lhs, rhs).ok()?)
    } else {
        Some(true)
    }
}

fn build_explicit_int_func(low: i32, vals: &[Value]) -> Option<Value> {
    let mut entries = Vec::with_capacity(vals.len());
    for (i, val) in vals.iter().enumerate() {
        let key = low.checked_add(i32::try_from(i).ok()?)?;
        entries.push((Value::int(key), val.clone()));
    }
    Value::function(entries).ok()
}

pub(super) fn finish_cached_interval_func(
    cache: &mut VmUpdateCache,
    shared_id: u64,
    low: i32,
    vals: &mut Vec<Value>,
) -> Option<Value> {
    if vals.is_empty() {
        return Value::function(std::iter::empty()).ok();
    }
    if let Ok(low_u16) = u16::try_from(low) {
        let layout_key = (5_u32 << 16) | u32::from(low_u16);
        if let Some((idx, tags, hit)) = cache.lookup_build(shared_id, layout_key, vals) {
            if let Some(func) = hit {
                vals.clear();
                return Some(func);
            }
            let func = build_explicit_int_func(low, vals)?;
            cache.store_build(idx, shared_id, layout_key, tags, vals, &func);
            vals.clear();
            return Some(func);
        }
    }
    let mut entries = Vec::with_capacity(vals.len());
    for (i, val) in vals.drain(..).enumerate() {
        let key = low.checked_add(i32::try_from(i).ok()?)?;
        entries.push((Value::int(key), val));
    }
    Value::function(entries).ok()
}
