//! Delta emission, FP128 admission, exact packed-row deduplication, and row builders.

use std::ops::ControlFlow;

use diodor_search::{
    FastNextEvent, FastNextSink, PackedDeltaOutcome, Transition, TransitionProvider as _,
};
use diodor_values::{Value, fast_hash_value};

use crate::packed::{FramePacker, PackPtrEntry};

use super::super::super::caches::{mix_raw_hash_hi, mix_slot_hash, mix_slot_hash_hi};
use super::super::super::{Action, State};
use super::super::FlattenedProvider;
use super::caches::{EmittedPacked, PackedDirectTls, PackedTransEntry};
use super::eval::{ParentRow, RunEnv};
use super::{DISABLED_LEN, MAX_WRITE_SLOTS};

pub(super) fn record_compiled_result(
    ordinal: u32,
    (cache_idx, key, set_idx, found): (usize, u128, usize, bool),
    (out_slots, out_ids, out_len): ([u8; MAX_WRITE_SLOTS], [u16; MAX_WRITE_SLOTS], usize),
    (raw_start, raw_len): (u16, u8),
    tls: &mut PackedDirectTls,
) -> bool {
    if !found {
        let set = &mut tls.compiled[cache_idx][set_idx];
        set[1] = set[0];
        set[0] = PackedTransEntry {
            key,
            out_ids: [0; MAX_WRITE_SLOTS],
            slots: [0; MAX_WRITE_SLOTS],
            len: DISABLED_LEN,
        };
        return true;
    }
    let Ok(len_u8) = u8::try_from(out_len) else {
        return false;
    };
    if raw_len == 0 {
        let set = &mut tls.compiled[cache_idx][set_idx];
        set[1] = set[0];
        set[0] = PackedTransEntry {
            key,
            out_ids,
            slots: out_slots,
            len: len_u8,
        };
    }
    tls.emitted.push(EmittedPacked {
        action_ordinal: ordinal,
        out_ids,
        slots: out_slots,
        len: len_u8,
        raw_start,
        raw_len,
        constraint_rejected: false,
    });
    true
}

pub(super) type FallbackEmitBufs<'a> = (
    &'a mut Vec<EmittedPacked>,
    &'a mut Vec<(u8, Value)>,
    &'a mut Vec<Option<PackPtrEntry>>,
);

pub(super) fn push_fallback_delta(
    num_vars: usize,
    ordinal: u32,
    packer: &FramePacker,
    parent_row: &ParentRow<'_>,
    updates: &[(usize, Value)],
    (emitted, raw_writes, pack_ptr_cache): FallbackEmitBufs<'_>,
) -> bool {
    let mut out_slots = [0_u8; MAX_WRITE_SLOTS];
    let mut out_ids = [0_u16; MAX_WRITE_SLOTS];
    let mut out_len = 0_usize;
    let raw_start = u16::try_from(raw_writes.len()).unwrap_or(u16::MAX);
    let mut raw_len = 0_u8;
    if !pack_fallback_updates(
        num_vars,
        packer,
        parent_row,
        updates,
        (&mut out_slots, &mut out_ids, &mut out_len),
        (raw_start, &mut raw_len, raw_writes),
        pack_ptr_cache,
    ) {
        return false;
    }
    let Ok(len_u8) = u8::try_from(out_len) else {
        return false;
    };
    emitted.push(EmittedPacked {
        action_ordinal: ordinal,
        out_ids,
        slots: out_slots,
        len: len_u8,
        raw_start,
        raw_len,
        constraint_rejected: false,
    });
    true
}

fn pack_fallback_updates(
    num_vars: usize,
    packer: &FramePacker,
    parent_row: &ParentRow<'_>,
    updates: &[(usize, Value)],
    (out_slots, out_ids, out_len): (
        &mut [u8; MAX_WRITE_SLOTS],
        &mut [u16; MAX_WRITE_SLOTS],
        &mut usize,
    ),
    (raw_start, raw_len, raw_writes): (u16, &mut u8, &mut Vec<(u8, Value)>),
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
) -> bool {
    let mut seen_mask = 0_u64;
    for (slot, val) in updates {
        if *slot >= num_vars {
            return false;
        }
        let bit = 1_u64 << *slot;
        if (seen_mask & bit) != 0 {
            return false;
        }
        seen_mask |= bit;
        let Ok(slot_u8) = u8::try_from(*slot) else {
            return false;
        };
        if let Some(new_id) = packer.lookup_slot_u16(*slot, val, pack_ptr_cache) {
            if new_id == parent_row.get_u16(*slot) {
                continue;
            }
            if *out_len >= MAX_WRITE_SLOTS {
                return false;
            }
            out_slots[*out_len] = slot_u8;
            out_ids[*out_len] = new_id;
            *out_len += 1;
        } else {
            if raw_start == u16::MAX || *raw_len == u8::MAX {
                return false;
            }
            raw_writes.push((slot_u8, val.clone()));
            *raw_len += 1;
        }
    }
    true
}

pub(super) fn pack_compiled_updates(
    num_vars: usize,
    packer: &FramePacker,
    updates: &[(usize, Value)],
    (out_slots, out_ids, out_len): (
        &mut [u8; MAX_WRITE_SLOTS],
        &mut [u16; MAX_WRITE_SLOTS],
        &mut usize,
    ),
    (raw_start, raw_len, raw_writes): (u16, &mut u8, &mut Vec<(u8, Value)>),
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
) -> bool {
    let mut seen_mask = 0_u64;
    for (slot, val) in updates {
        if *slot >= num_vars {
            return false;
        }
        let bit = 1_u64 << *slot;
        if (seen_mask & bit) != 0 {
            return false;
        }
        seen_mask |= bit;
        let Ok(slot_u8) = u8::try_from(*slot) else {
            return false;
        };
        if let Some(new_id) = packer.lookup_slot_u16(*slot, val, pack_ptr_cache) {
            if *out_len >= MAX_WRITE_SLOTS {
                return false;
            }
            out_slots[*out_len] = slot_u8;
            out_ids[*out_len] = new_id;
            *out_len += 1;
        } else {
            if raw_start == u16::MAX || *raw_len == u8::MAX {
                return false;
            }
            raw_writes.push((slot_u8, val.clone()));
            *raw_len += 1;
        }
    }
    true
}

fn flush_stutters(stutter_count: usize, sink: &mut dyn FastNextSink<State, Action, String>) {
    if stutter_count != 0 {
        let _flow = sink.emit(FastNextEvent::KnownPriorCountBatch(stutter_count));
    }
}

fn admit_unseen_fp128<'r, 'a, 'm, 'p>(
    em: &EmittedPacked,
    inv_skip: bool,
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    tls: &mut PackedDirectTls,
    sink: &mut dyn FastNextSink<State, Action, String>,
) -> ControlFlow<()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    if em.raw_len != 0 {
        let Some(target) = env.materialize_target(em, tls) else {
            return ControlFlow::Break(());
        };
        return sink.admit_fp128_state(target, inv_skip);
    }
    match env.parent_row {
        ParentRow::U8(r) if all_u8(em) => {
            let dirty = build_u8_row(r, em, &mut tls.row_u8);
            if inv_skip
                || env
                    .provider
                    .prove_packed_u8_invariant(env.packer_any, &tls.row_u8, dirty)
            {
                sink.admit_fp128_packed_u8(&tls.row_u8)
            } else {
                let Some(target) = env.materialize_target(em, tls) else {
                    return ControlFlow::Break(());
                };
                sink.admit_fp128_state(target, false)
            }
        }
        _ => {
            if inv_skip {
                build_u16_row(&env.parent_row, em, &mut tls.row_u16);
                sink.admit_fp128_packed_u16(&tls.row_u16)
            } else {
                let dirty = build_u16_row_dirty(&env.parent_row, em, &mut tls.row_u16);
                let proved =
                    env.provider
                        .prove_packed_u16_invariant(env.packer_any, &tls.row_u16, dirty);
                if proved {
                    sink.admit_fp128_packed_u16(&tls.row_u16)
                } else {
                    let Some(target) = env.materialize_target(em, tls) else {
                        return ControlFlow::Break(());
                    };
                    sink.admit_fp128_state(target, false)
                }
            }
        }
    }
}

#[inline]
fn delta_fp128(
    packer: &FramePacker,
    parent_row: &ParentRow<'_>,
    (mut lo, mut hi): (u64, u64),
    em: &EmittedPacked,
    raw_writes: &[(u8, Value)],
) -> (u128, u64) {
    let mut dirty_mask = 0_u64;
    for i in 0..usize::from(em.len) {
        let slot = usize::from(em.slots[i]);
        let old_id = parent_row.get_u16(slot);
        let new_id = em.out_ids[i];
        if new_id == old_id {
            continue;
        }
        dirty_mask |= 1_u64 << slot;
        let (old_lo, old_hi) = packer.slot_hash_128(slot, u32::from(old_id));
        let (new_lo, new_hi) = packer.slot_hash_128(slot, u32::from(new_id));
        lo = lo.wrapping_sub(old_lo).wrapping_add(new_lo);
        hi = hi.wrapping_sub(old_hi).wrapping_add(new_hi);
    }
    if em.raw_len != 0 {
        let r_start = usize::from(em.raw_start);
        let r_end = r_start + usize::from(em.raw_len);
        for (slot_u8, val) in &raw_writes[r_start..r_end] {
            let slot = usize::from(*slot_u8);
            dirty_mask |= 1_u64 << slot;
            let old_id = parent_row.get_u16(slot);
            let (old_lo, old_hi) = packer.slot_hash_128(slot, u32::from(old_id));
            let raw = fast_hash_value(val);
            lo = lo
                .wrapping_sub(old_lo)
                .wrapping_add(mix_slot_hash(slot, raw));
            hi = hi
                .wrapping_sub(old_hi)
                .wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
        }
    }
    ((u128::from(hi) << 64) | u128::from(lo), dirty_mask)
}

pub(super) fn emit_fp128_phase<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    tls: &mut PackedDirectTls,
    sink: &mut dyn FastNextSink<State, Action, String>,
) where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    if tls.emitted.is_empty() {
        return;
    }
    let inv_read_mask = env.provider.invariant_read_mask();
    let mut parent_hashes: Option<(u64, u64)> = None;
    let mut stutter_count = 0_usize;
    for idx in 0..tls.emitted.len() {
        let em = tls.emitted[idx];
        if em.constraint_rejected {
            if sink.emit(FastNextEvent::ConstraintRejected).is_break() {
                flush_stutters(stutter_count, sink);
                return;
            }
            continue;
        }
        if em.len == 0 && em.raw_len == 0 {
            stutter_count += 1;
            continue;
        }
        let parent_pair = *parent_hashes.get_or_insert_with(|| match env.parent_row {
            ParentRow::U8(r) => env.packer.row_hash_128_u8(r),
            ParentRow::U16(r) => env.packer.row_hash_128_u16(r),
        });
        let (fp, dirty_mask) = delta_fp128(
            env.packer,
            &env.parent_row,
            parent_pair,
            &em,
            &tls.raw_writes,
        );
        if dirty_mask == 0 && em.raw_len == 0 {
            stutter_count += 1;
            continue;
        }
        match sink.probe_fp128_or_count(fp) {
            Some(true) => {}
            Some(false) => {
                let inv_skip = inv_read_mask.is_some_and(|m| (m & dirty_mask) == 0);
                if admit_unseen_fp128(&em, inv_skip, env, tls, sink).is_break() {
                    flush_stutters(stutter_count, sink);
                    return;
                }
            }
            None => {
                let Some(target) = env.materialize_target(&em, tls) else {
                    flush_stutters(stutter_count, sink);
                    return;
                };
                if sink.admit_fp128_state(target, false).is_break() {
                    flush_stutters(stutter_count, sink);
                    return;
                }
            }
        }
    }
    flush_stutters(stutter_count, sink);
}

#[inline]
fn dedup_exact_packed_row(
    parent_row: &ParentRow<'_>,
    em: &EmittedPacked,
    (hash, dirty_mask): (u64, u64),
    tls: &mut PackedDirectTls,
    sink: &mut dyn FastNextSink<State, Action, String>,
    swap: &mut dyn FnMut(&mut State) -> bool,
) -> PackedDeltaOutcome {
    let ord = Some(em.action_ordinal);
    match parent_row {
        ParentRow::U8(r) if all_u8(em) => {
            build_u8_row_nodirty(r, em, &mut tls.row_u8);
            sink.try_dedup_packed_u8(hash, dirty_mask, ord, &tls.row_u8, swap)
        }
        _ => {
            build_u16_row(parent_row, em, &mut tls.row_u16);
            sink.try_dedup_packed_u16(hash, dirty_mask, ord, &tls.row_u16, swap)
        }
    }
}

fn dedup_exact_emitted<'r, 'a, 'm, 'p>(
    em: &EmittedPacked,
    hash: u64,
    dirty_mask: u64,
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    tls: &mut PackedDirectTls,
    sink: &mut dyn FastNextSink<State, Action, String>,
) -> ControlFlow<()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let len = usize::from(em.len);
    if sink.probe_prior_packed_delta_ids(hash, dirty_mask, &em.slots[..len], &em.out_ids[..len])
        == Some(true)
    {
        return ControlFlow::Continue(());
    }
    let mut swap_updates: Vec<(usize, Value)> = Vec::new();
    let mut swap_inited = false;
    let packer = env.packer;
    let mut swap = |scratch: &mut State| -> bool {
        if !swap_inited {
            swap_updates.reserve(len);
            for i in 0..len {
                let slot = usize::from(em.slots[i]);
                let Some(v) = packer.slot_value(slot, u32::from(em.out_ids[i])) else {
                    return false;
                };
                swap_updates.push((slot, v.clone()));
            }
            swap_inited = true;
        }
        scratch.swap_slots(&mut swap_updates)
    };
    let outcome = dedup_exact_packed_row(
        &env.parent_row,
        em,
        (hash, dirty_mask),
        tls,
        sink,
        &mut swap,
    );
    match outcome {
        PackedDeltaOutcome::KnownPrior | PackedDeltaOutcome::HandledOther => {
            ControlFlow::Continue(())
        }
        PackedDeltaOutcome::Stop => ControlFlow::Break(()),
        PackedDeltaOutcome::NotHandled => {
            let Some(target) = env.materialize_target(em, tls) else {
                return ControlFlow::Break(());
            };
            let action = resolve_action_for_ordinal(env.provider, em.action_ordinal);
            sink.emit(FastNextEvent::Candidate(Transition { target, action }))
        }
    }
}

#[inline]
fn delta_hash_64(
    packer: &FramePacker,
    parent_row: &ParentRow<'_>,
    mut hash: u64,
    em: &EmittedPacked,
) -> (u64, u64) {
    let mut dirty_mask = 0_u64;
    for i in 0..usize::from(em.len) {
        let slot = usize::from(em.slots[i]);
        let old_id = parent_row.get_u16(slot);
        let new_id = em.out_ids[i];
        if new_id == old_id {
            continue;
        }
        dirty_mask |= 1_u64 << slot;
        let old_h = packer.slot_hash(slot, u32::from(old_id));
        let new_h = packer.slot_hash(slot, u32::from(new_id));
        hash = hash.wrapping_sub(old_h).wrapping_add(new_h);
    }
    (hash, dirty_mask)
}

pub(super) fn emit_exact_phase<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    tls: &mut PackedDirectTls,
    sink: &mut dyn FastNextSink<State, Action, String>,
) where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    if tls.emitted.is_empty() {
        return;
    }
    let batch_stutters = !sink.needs_prior_action();
    let mut parent_hash_opt: Option<u64> = None;
    let mut stutter_count = 0_usize;
    for idx in 0..tls.emitted.len() {
        let em = tls.emitted[idx];
        if em.constraint_rejected {
            if sink.emit(FastNextEvent::ConstraintRejected).is_break() {
                flush_stutters(stutter_count, sink);
                return;
            }
            continue;
        }
        if batch_stutters && em.len == 0 && em.raw_len == 0 {
            stutter_count += 1;
            continue;
        }
        if em.raw_len != 0 {
            let Some(target) = env.materialize_target(&em, tls) else {
                flush_stutters(stutter_count, sink);
                return;
            };
            let action = resolve_action_for_ordinal(env.provider, em.action_ordinal);
            if sink
                .emit(FastNextEvent::Candidate(Transition { target, action }))
                .is_break()
            {
                flush_stutters(stutter_count, sink);
                return;
            }
            continue;
        }
        let parent_hash = *parent_hash_opt.get_or_insert_with(|| match env.parent_row {
            ParentRow::U8(r) => env.packer.row_hash_u8(r),
            ParentRow::U16(r) => env.packer.row_hash_u16(r),
        });
        let (hash, dirty_mask) = delta_hash_64(env.packer, &env.parent_row, parent_hash, &em);
        if batch_stutters && dirty_mask == 0 {
            stutter_count += 1;
            continue;
        }
        if dedup_exact_emitted(&em, hash, dirty_mask, env, tls, sink).is_break() {
            flush_stutters(stutter_count, sink);
            return;
        }
    }
    flush_stutters(stutter_count, sink);
}

fn resolve_action_for_ordinal<'r, 'a, 'm, 'p>(
    provider: &FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>,
    ordinal: u32,
) -> Action
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    provider
        .get_compiled_next()
        .and_then(|(_, acts)| acts.get(usize::try_from(ordinal).ok()?))
        .and_then(Option::as_ref)
        .cloned()
        .unwrap_or_else(|| Action {
            name: std::sync::Arc::from("Action"),
            module: std::sync::Arc::clone(&provider.base.next_module),
            span: provider.flat_next.span,
            ordinal: usize::try_from(ordinal).unwrap_or(0),
        })
}

#[inline]
pub(super) fn all_u8(em: &EmittedPacked) -> bool {
    em.out_ids
        .iter()
        .take(usize::from(em.len))
        .all(|&id| u8::try_from(id).is_ok())
}

#[inline]
fn build_u8_row_nodirty(parent_u8: &[u8], em: &EmittedPacked, out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(parent_u8);
    for i in 0..usize::from(em.len) {
        let slot = usize::from(em.slots[i]);
        out[slot] = u8::try_from(em.out_ids[i]).unwrap_or(0);
    }
}

#[inline]
pub(super) fn build_u8_row(parent_u8: &[u8], em: &EmittedPacked, out: &mut Vec<u8>) -> u64 {
    out.clear();
    out.extend_from_slice(parent_u8);
    let mut dirty = 0_u64;
    for i in 0..usize::from(em.len) {
        let slot = usize::from(em.slots[i]);
        let id = u8::try_from(em.out_ids[i]).unwrap_or(0);
        if out[slot] != id {
            out[slot] = id;
            dirty |= 1_u64 << slot;
        }
    }
    dirty
}

#[inline]
fn build_u16_row(parent: &ParentRow<'_>, em: &EmittedPacked, out: &mut Vec<u16>) {
    out.clear();
    match *parent {
        ParentRow::U8(r) => out.extend(r.iter().map(|&b| u16::from(b))),
        ParentRow::U16(r) => out.extend_from_slice(r),
    }
    for i in 0..usize::from(em.len) {
        out[usize::from(em.slots[i])] = em.out_ids[i];
    }
}

#[inline]
pub(super) fn build_u16_row_dirty(
    parent: &ParentRow<'_>,
    em: &EmittedPacked,
    out: &mut Vec<u16>,
) -> u64 {
    out.clear();
    match *parent {
        ParentRow::U8(r) => out.extend(r.iter().map(|&b| u16::from(b))),
        ParentRow::U16(r) => out.extend_from_slice(r),
    }
    let mut dirty = 0_u64;
    for i in 0..usize::from(em.len) {
        let slot = usize::from(em.slots[i]);
        let id = em.out_ids[i];
        if out[slot] != id {
            out[slot] = id;
            dirty |= 1_u64 << slot;
        }
    }
    dirty
}
