use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{StateId, StatePacker, TransitionProvider};

use super::Fp128Violation;
use super::atomic::{ClaimJournal, Fp128Store, LayeredFp128Table, ParallelFp128Store};
use super::claim_guided_range;
use super::sink::{
    ChunkOutput, Fp128Sink, PackedParent, SharedControl, SinkStop, new_chunk_output,
};
use super::table::WorkerFp128Cache;

pub(super) struct PackedScratch<S> {
    prev_row: Vec<u32>,
    slot_hashes_lo: Vec<u64>,
    parent_hash_lo: u64,
    slot_hashes_hi: Vec<u64>,
    parent_hash_hi: u64,
    state_buf: Option<S>,
}

impl<S> Default for PackedScratch<S> {
    fn default() -> Self {
        Self {
            prev_row: Vec::new(),
            slot_hashes_lo: Vec::new(),
            parent_hash_lo: 0,
            slot_hashes_hi: Vec::new(),
            parent_hash_hi: 0,
            state_buf: None,
        }
    }
}

fn expand_one_parent<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    parent: &P::State,
    parent_idx: u32,
    packed_parent: Option<PackedParent<'_, P::State, P::Action>>,
    (visited, l1): (&mut V, &mut WorkerFp128Cache),
    (ctrl, record_trace): (&SharedControl<'_>, bool),
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> bool {
    let mut sink = Fp128Sink {
        provider,
        parent: Some(parent),
        parent_idx,
        packed_parent,
        visited,
        l1,
        ctrl,
        record_trace,
        generated: 0,
        distinct_added: 0,
        last_probe_inserted: false,
        last_probe_fp: 0,
        stop: SinkStop::None,
        violation: None,
        next_states: &mut out.next_states,
        next_packed_rows: &mut out.next_packed_rows,
        next_packed_rows_u16: &mut out.next_packed_rows_u16,
        next_hybrid: &mut out.next_hybrid,
        packed_parents: &mut out.packed_parents,
        packed_u16_parents: &mut out.packed_u16_parents,
        hybrid_row_parents: &mut out.hybrid_row_parents,
        hybrid_sparse_parents: &mut out.hybrid_sparse_parents,
        state_parents: &mut out.state_parents,
        effects: &mut out.effects,
    };
    let res = provider.next_fast(parent, &mut sink);
    let summary = (
        sink.generated,
        sink.distinct_added,
        sink.stop,
        sink.violation,
    );
    finish_fp128_parent::<P>(res.is_err(), parent_idx, summary, ctrl, out)
}

#[inline]
fn finish_fp128_parent<P: TransitionProvider>(
    had_err: bool,
    parent_idx: u32,
    (generated, distinct_added, stop, violation): (
        usize,
        usize,
        SinkStop,
        Option<Fp128Violation<P::State>>,
    ),
    ctrl: &SharedControl<'_>,
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> bool {
    out.generated += generated;
    out.distinct_added += distinct_added;
    if had_err || stop == SinkStop::NeedsReplay {
        out.needs_replay = true;
        ctrl.abort.store(true, Ordering::Relaxed);
        return false;
    }
    if stop == SinkStop::Violation {
        out.violation = violation;
        ctrl.abort.store(true, Ordering::Relaxed);
        return false;
    }
    if stop == SinkStop::HitLimit {
        out.hit_limit = true;
        return false;
    }
    if ctrl.check_deadlock && generated == 0 && !ctrl.abort.load(Ordering::Relaxed) {
        out.violation = Some(Fp128Violation::Deadlock { parent_idx });
        ctrl.abort.store(true, Ordering::Relaxed);
        return false;
    }
    true
}

fn try_expand_packed_direct<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    (packer, packer_any): (&dyn StatePacker<P::State, P::Action>, &dyn std::any::Any),
    (parent_id, parent_idx): (StateId, u32),
    (visited, l1): (&mut V, &mut WorkerFp128Cache),
    (ctrl, record_trace): (&SharedControl<'_>, bool),
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> Option<bool> {
    let mut sink = Fp128Sink {
        provider,
        parent: None,
        parent_idx,
        packed_parent: Some(PackedParent {
            packer,
            parent_id,
            parent_hashes128: None,
        }),
        visited,
        l1,
        ctrl,
        record_trace,
        generated: 0,
        distinct_added: 0,
        last_probe_inserted: false,
        last_probe_fp: 0,
        stop: SinkStop::None,
        violation: None,
        next_states: &mut out.next_states,
        next_packed_rows: &mut out.next_packed_rows,
        next_packed_rows_u16: &mut out.next_packed_rows_u16,
        next_hybrid: &mut out.next_hybrid,
        packed_parents: &mut out.packed_parents,
        packed_u16_parents: &mut out.packed_u16_parents,
        hybrid_row_parents: &mut out.hybrid_row_parents,
        hybrid_sparse_parents: &mut out.hybrid_sparse_parents,
        state_parents: &mut out.state_parents,
        effects: &mut out.effects,
    };
    let res = provider.next_packed_direct(packer_any, parent_id, &mut sink)?;
    let summary = (
        sink.generated,
        sink.distinct_added,
        sink.stop,
        sink.violation,
    );
    Some(finish_fp128_parent::<P>(
        res.is_err(),
        parent_idx,
        summary,
        ctrl,
        out,
    ))
}

pub(super) fn expand_chunk<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    chunk: &[P::State],
    mut visited: V,
    ctrl: &SharedControl<'_>,
) -> ChunkOutput<P::State, P::Effect> {
    let record_trace = ctrl.record_trace.load(Ordering::Relaxed);
    let output = crate::worker_caches::with(|caches| {
        let mut l1 = caches.fp128_l1.borrow_mut();
        l1.prepare(ctrl.search_id);
        let mut out = new_chunk_output();
        for (idx, parent) in chunk.iter().enumerate() {
            if ctrl.abort.load(Ordering::Relaxed) {
                break;
            }
            let parent_idx = u32::try_from(idx).unwrap_or(u32::MAX);
            if !expand_one_parent(
                provider,
                parent,
                parent_idx,
                None,
                (&mut visited, &mut l1),
                (ctrl, record_trace),
                &mut out,
            ) {
                break;
            }
        }
        out
    });
    provider.finish_worker_chunk();
    output
}

pub(super) fn expand_packed_cursor<P: TransitionProvider>(
    provider: &P,
    packer: &dyn StatePacker<P::State, P::Action>,
    (len, workers): (usize, usize),
    cursor: &AtomicUsize,
    visited: &LayeredFp128Table,
    ctrl: &SharedControl<'_>,
    (spare_packed_rows, spare_packed_u16, spare_hybrid): (
        Vec<u8>,
        Vec<u16>,
        crate::HybridChunkSlot,
    ),
) -> ChunkOutput<P::State, P::Effect> {
    provider.start_worker_layer();
    let mut scratch = PackedScratch::default();
    let mut claimed_atomic_slots = ClaimJournal::default();
    let mut shared_visited = ParallelFp128Store {
        table: visited,
        claimed: &mut claimed_atomic_slots,
    };
    let output = crate::worker_caches::with(|caches| {
        let mut l1 = caches.fp128_l1.borrow_mut();
        l1.prepare(ctrl.search_id);
        let mut out = new_chunk_output();
        out.next_packed_rows = spare_packed_rows;
        out.next_packed_rows_u16 = spare_packed_u16;
        out.next_hybrid = spare_hybrid;
        while !ctrl.abort.load(Ordering::Relaxed) {
            let Some(range) = claim_guided_range(cursor, len, workers) else {
                break;
            };
            if !expand_packed_slice(
                provider,
                packer,
                range,
                (&mut shared_visited, &mut scratch, &mut l1),
                ctrl,
                true,
                &mut out,
            ) {
                break;
            }
        }
        out
    });
    let mut output = output;
    output.claimed_atomic_slots = claimed_atomic_slots;
    provider.finish_worker_chunk();
    provider.finish_worker_layer();
    output
}

pub(super) fn expand_dense_cursor<P: TransitionProvider>(
    provider: &P,
    current_layer: &[P::State],
    workers: usize,
    cursor: &AtomicUsize,
    visited: &LayeredFp128Table,
    ctrl: &SharedControl<'_>,
) -> ChunkOutput<P::State, P::Effect> {
    provider.start_worker_layer();
    let mut claimed_atomic_slots = ClaimJournal::default();
    let mut shared_visited = ParallelFp128Store {
        table: visited,
        claimed: &mut claimed_atomic_slots,
    };
    let record_trace = ctrl.record_trace.load(Ordering::Relaxed);
    let output = crate::worker_caches::with(|caches| {
        let mut l1 = caches.fp128_l1.borrow_mut();
        l1.prepare(ctrl.search_id);
        let mut out = new_chunk_output();
        while !ctrl.abort.load(Ordering::Relaxed) {
            let Some(range) = claim_guided_range(cursor, current_layer.len(), workers) else {
                break;
            };
            for idx in range {
                let parent = &current_layer[idx];
                let parent_idx = u32::try_from(idx).unwrap_or(u32::MAX);
                if ctrl.abort.load(Ordering::Relaxed)
                    || !expand_one_parent(
                        provider,
                        parent,
                        parent_idx,
                        None,
                        (&mut shared_visited, &mut l1),
                        (ctrl, record_trace),
                        &mut out,
                    )
                {
                    return out;
                }
            }
        }
        out
    });
    let mut output = output;
    output.claimed_atomic_slots = claimed_atomic_slots;
    provider.finish_worker_chunk();
    provider.finish_worker_layer();
    output
}

fn decode_and_expand_packed<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    packer: &dyn StatePacker<P::State, P::Action>,
    (parent_id, parent_idx): (StateId, u32),
    (visited, scratch, l1): (&mut V, &mut PackedScratch<P::State>, &mut WorkerFp128Cache),
    (ctrl, record_trace, isolate_arcs): (&SharedControl<'_>, bool, bool),
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> bool {
    let (parent, hashes_valid) = packer.decode_into_with_hashes128(
        parent_id,
        &mut scratch.prev_row,
        (
            &mut scratch.slot_hashes_lo,
            &mut scratch.parent_hash_lo,
            &mut scratch.slot_hashes_hi,
            &mut scratch.parent_hash_hi,
        ),
        &mut scratch.state_buf,
        isolate_arcs,
    );
    let parent_hashes128 = hashes_valid.then_some((
        scratch.parent_hash_lo,
        scratch.slot_hashes_lo.as_slice(),
        scratch.parent_hash_hi,
        scratch.slot_hashes_hi.as_slice(),
    ));
    let packed_parent = Some(PackedParent {
        packer,
        parent_id,
        parent_hashes128,
    });
    expand_one_parent(
        provider,
        parent,
        parent_idx,
        packed_parent,
        (visited, l1),
        (ctrl, record_trace),
        out,
    )
}

fn new_fp128_packed_sink<'a, P: TransitionProvider, V: Fp128Store>(
    provider: &'a P,
    packer: &'a dyn StatePacker<P::State, P::Action>,
    (parent_id, parent_idx): (StateId, u32),
    (visited, l1): (&'a mut V, &'a mut WorkerFp128Cache),
    (ctrl, record_trace): (&'a SharedControl<'a>, bool),
    out: &'a mut ChunkOutput<P::State, P::Effect>,
) -> Fp128Sink<'a, P, V> {
    Fp128Sink {
        provider,
        parent: None,
        parent_idx,
        packed_parent: Some(PackedParent {
            packer,
            parent_id,
            parent_hashes128: None,
        }),
        visited,
        l1,
        ctrl,
        record_trace,
        generated: 0,
        distinct_added: 0,
        last_probe_inserted: false,
        last_probe_fp: 0,
        stop: SinkStop::None,
        violation: None,
        next_states: &mut out.next_states,
        next_packed_rows: &mut out.next_packed_rows,
        next_packed_rows_u16: &mut out.next_packed_rows_u16,
        next_hybrid: &mut out.next_hybrid,
        packed_parents: &mut out.packed_parents,
        packed_u16_parents: &mut out.packed_u16_parents,
        hybrid_row_parents: &mut out.hybrid_row_parents,
        hybrid_sparse_parents: &mut out.hybrid_sparse_parents,
        state_parents: &mut out.state_parents,
        effects: &mut out.effects,
    }
}

fn try_expand_packed_slice_direct<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    (packer, packer_any): (&dyn StatePacker<P::State, P::Action>, &dyn std::any::Any),
    range: Range<usize>,
    (visited, scratch, l1): (&mut V, &mut PackedScratch<P::State>, &mut WorkerFp128Cache),
    (ctrl, record_trace, isolate_arcs): (&SharedControl<'_>, bool, bool),
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> Option<bool> {
    let mut keep_going = true;
    let handled = provider.next_packed_direct_slice(packer_any, range, &mut |parent_id, run| {
        if ctrl.abort.load(Ordering::Relaxed) {
            keep_going = false;
            return false;
        }
        let parent_idx = u32::try_from(parent_id.index()).unwrap_or(u32::MAX);
        let direct_res = {
            let mut sink = new_fp128_packed_sink(
                provider,
                packer,
                (parent_id, parent_idx),
                (visited, l1),
                (ctrl, record_trace),
                out,
            );
            run(&mut sink).map(|res| {
                (
                    res.is_err(),
                    sink.generated,
                    sink.distinct_added,
                    sink.stop,
                    sink.violation,
                )
            })
        };
        if let Some((had_err, generated, distinct_added, stop, violation)) = direct_res {
            keep_going = finish_fp128_parent::<P>(
                had_err,
                parent_idx,
                (generated, distinct_added, stop, violation),
                ctrl,
                out,
            );
            return keep_going;
        }
        keep_going = decode_and_expand_packed(
            provider,
            packer,
            (parent_id, parent_idx),
            (visited, scratch, l1),
            (ctrl, record_trace, isolate_arcs),
            out,
        );
        keep_going
    });
    handled.then_some(keep_going)
}

fn expand_packed_slice<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    packer: &dyn StatePacker<P::State, P::Action>,
    range: Range<usize>,
    (visited, scratch, l1): (&mut V, &mut PackedScratch<P::State>, &mut WorkerFp128Cache),
    ctrl: &SharedControl<'_>,
    isolate_arcs: bool,
    out: &mut ChunkOutput<P::State, P::Effect>,
) -> bool {
    let record_trace = ctrl.record_trace.load(Ordering::Relaxed);
    let packed_direct_any = provider
        .supports_packed_direct()
        .then(|| packer.as_any())
        .flatten();
    if let Some(packer_any) = packed_direct_any
        && let Some(keep_going) = try_expand_packed_slice_direct(
            provider,
            (packer, packer_any),
            range.clone(),
            (visited, scratch, l1),
            (ctrl, record_trace, isolate_arcs),
            out,
        )
    {
        return keep_going;
    }
    for idx in range {
        if ctrl.abort.load(Ordering::Relaxed) {
            return false;
        }
        let parent_id = StateId::from_index(idx);
        let parent_idx = u32::try_from(idx).unwrap_or(u32::MAX);
        if let Some(packer_any) = packed_direct_any
            && let Some(keep_going) = try_expand_packed_direct(
                provider,
                (packer, packer_any),
                (parent_id, parent_idx),
                (visited, l1),
                (ctrl, record_trace),
                out,
            )
        {
            if !keep_going {
                return false;
            }
            continue;
        }
        if !decode_and_expand_packed(
            provider,
            packer,
            (parent_id, parent_idx),
            (visited, scratch, l1),
            (ctrl, record_trace, isolate_arcs),
            out,
        ) {
            return false;
        }
    }
    true
}

pub(super) fn expand_packed_range<P: TransitionProvider, V: Fp128Store>(
    provider: &P,
    packer: &dyn StatePacker<P::State, P::Action>,
    range: Range<usize>,
    mut visited: V,
    scratch: &mut PackedScratch<P::State>,
    ctrl: &SharedControl<'_>,
    (spare_packed_rows, spare_packed_u16, spare_hybrid): (
        Vec<u8>,
        Vec<u16>,
        crate::HybridChunkSlot,
    ),
) -> ChunkOutput<P::State, P::Effect> {
    let output = crate::worker_caches::with(|caches| {
        let mut l1 = caches.fp128_l1.borrow_mut();
        l1.prepare(ctrl.search_id);
        let mut out = new_chunk_output();
        out.next_packed_rows = spare_packed_rows;
        out.next_packed_rows_u16 = spare_packed_u16;
        out.next_hybrid = spare_hybrid;
        expand_packed_slice(
            provider,
            packer,
            range,
            (&mut visited, scratch, &mut l1),
            ctrl,
            false,
            &mut out,
        );
        out
    });
    provider.finish_worker_chunk();
    output
}
