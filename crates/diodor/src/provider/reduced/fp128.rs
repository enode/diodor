use std::ops::ControlFlow;

use diodor_eval::relation;
use diodor_search::Transition;
use diodor_values::Native;

use super::super::caches::hash_ordered_slots_128;
use super::super::next_fast::{
    prove_delta_invariants, prove_delta_invariants_cached, resolve_compiled_action,
};
use super::super::{Action, State};
use super::cache::{L2_PENDING_CAP, SYMMETRY_FP128_L2_MAX_SETS};
use super::driver::{ReducedDeltaConfig, flush_pending_priors, handle_reduced_delta};
use super::fp128_parent::SymmetryFp128Parent;
use super::{DeltaActionPropOutcome, ReducedFastProvider, eval_delta_constraints};

pub(crate) fn apply_sym_fp128_entries(
    epoch: u64,
    stores: &mut usize,
    sets: &mut Vec<SymmetryFp128CacheSet>,
    entries: &mut Vec<(u128, u128, u16)>,
) {
    for (raw_fp, canon_fp, winner) in entries.drain(..) {
        if sets.len() < SYMMETRY_FP128_L2_MAX_SETS {
            *stores = stores.saturating_add(1);
            if *stores >= sets.len() * 2 {
                grow_symmetry_fp128_cache_to(sets, SYMMETRY_FP128_L2_MAX_SETS);
            }
        }
        let idx = symmetry_fp128_cache_index(raw_fp, sets.len() - 1);
        let pair = &mut sets[idx].0;
        if pair[0].search_epoch == epoch && pair[0].raw_fp == raw_fp {
            if pair[0].winner == u16::MAX && winner != u16::MAX {
                pair[0].winner = winner;
            }
            continue;
        }
        pair[1] = pair[0];
        pair[0] = SymmetryFp128CacheEntry {
            search_epoch: epoch,
            winner,
            raw_fp,
            canon_fp,
        };
    }
}

pub(crate) const SYMMETRY_FP128_CACHE_MIN_SETS: usize = 1024;
const SYMMETRY_FP128_CACHE_MAX_SETS: usize = 65536;

#[derive(Clone, Copy, Default)]
pub(crate) struct SymmetryFp128CacheEntry {
    search_epoch: u64,
    winner: u16,
    raw_fp: u128,
    canon_fp: u128,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SymmetryFp128CacheSet([SymmetryFp128CacheEntry; 2]);

#[inline]
fn symmetry_fp128_cache_index(raw_fp: u128, mask: usize) -> usize {
    let lo = u64::try_from(raw_fp & u128::from(u64::MAX)).unwrap_or(0);
    let hi = u64::try_from(raw_fp >> 64).unwrap_or(0);
    let mask_u64 = u64::try_from(mask).unwrap_or(0);
    usize::try_from((lo ^ hi) & mask_u64).unwrap_or(0)
}

#[cold]
fn grow_symmetry_fp128_cache_to(table: &mut Vec<SymmetryFp128CacheSet>, max_sets: usize) {
    let new_len = (table.len() * 4).min(max_sets);
    let mask = new_len - 1;
    let mut next = vec![SymmetryFp128CacheSet::default(); new_len];
    for set in table.iter() {
        for &entry in set.0.iter().rev() {
            if entry.search_epoch != 0 {
                let idx = symmetry_fp128_cache_index(entry.raw_fp, mask);
                let pair = &mut next[idx].0;
                pair[1] = pair[0];
                pair[0] = entry;
            }
        }
    }
    *table = next;
}

#[cold]
fn grow_symmetry_fp128_cache(table: &mut Vec<SymmetryFp128CacheSet>) {
    grow_symmetry_fp128_cache_to(table, SYMMETRY_FP128_CACHE_MAX_SETS);
}

#[inline]
pub(super) fn lookup_symmetry_fp128_l2_with_winner(
    search_epoch: u64,
    raw_fp: u128,
) -> Option<(u128, u16)> {
    crate::worker_caches::with(|caches| {
        let w = caches.worker_sym_fp128_l2.borrow();
        let snap = w.snapshot.as_ref()?;
        if snap.search_epoch != search_epoch || snap.sets.is_empty() {
            return None;
        }
        let idx = symmetry_fp128_cache_index(raw_fp, snap.sets.len() - 1);
        let set = snap.sets.get(idx)?;
        for entry in set.0 {
            if entry.search_epoch == search_epoch && entry.raw_fp == raw_fp {
                return Some((entry.canon_fp, entry.winner));
            }
        }
        None
    })
}

#[inline]
pub(super) fn lookup_symmetry_fp128_cache_with_winner(
    search_epoch: u64,
    raw_fp: u128,
) -> Option<(u128, u16)> {
    if search_epoch == 0 {
        return None;
    }
    let l1 = crate::worker_caches::with(|caches| {
        let table = caches.symmetry_fp128_cache.borrow();
        if table.is_empty() {
            return None;
        }
        let idx = symmetry_fp128_cache_index(raw_fp, table.len() - 1);
        let set = table.get(idx)?;
        for entry in set.0 {
            if entry.search_epoch == search_epoch && entry.raw_fp == raw_fp {
                return Some((entry.canon_fp, entry.winner));
            }
        }
        None
    });
    if l1.is_some() {
        return l1;
    }
    lookup_symmetry_fp128_l2_with_winner(search_epoch, raw_fp)
}

#[inline]
pub(super) fn lookup_symmetry_fp128_cache(search_epoch: u64, raw_fp: u128) -> Option<u128> {
    lookup_symmetry_fp128_cache_with_winner(search_epoch, raw_fp).map(|(fp, _)| fp)
}

#[inline]
pub(super) fn store_symmetry_fp128_cache(search_epoch: u64, raw_fp: u128, canon_fp: u128) {
    store_symmetry_fp128_cache_with_winner(search_epoch, raw_fp, canon_fp, u16::MAX);
}

#[inline]
pub(super) fn store_symmetry_fp128_cache_with_winner(
    search_epoch: u64,
    raw_fp: u128,
    canon_fp: u128,
    winner: u16,
) {
    if search_epoch == 0 {
        return;
    }
    crate::worker_caches::with(|caches| {
        let mut table = caches.symmetry_fp128_cache.borrow_mut();
        if table.is_empty() {
            table.resize(
                SYMMETRY_FP128_CACHE_MIN_SETS,
                SymmetryFp128CacheSet::default(),
            );
            caches.symmetry_fp128_cache_stores.set(1);
        } else if table.len() < SYMMETRY_FP128_CACHE_MAX_SETS {
            let stores = caches.symmetry_fp128_cache_stores.get().saturating_add(1);
            caches.symmetry_fp128_cache_stores.set(stores);
            if stores >= table.len() * 2 {
                grow_symmetry_fp128_cache(&mut table);
            }
        }
        let idx = symmetry_fp128_cache_index(raw_fp, table.len() - 1);
        let pair = &mut table[idx].0;
        pair[1] = pair[0];
        pair[0] = SymmetryFp128CacheEntry {
            search_epoch,
            winner,
            raw_fp,
            canon_fp,
        };
        let mut w = caches.worker_sym_fp128_l2.borrow_mut();
        if w.in_parallel_layer {
            if w.pending_epoch != search_epoch {
                w.pending_epoch = search_epoch;
                w.pending.clear();
            }
            if w.pending.len() < L2_PENDING_CAP {
                w.pending.push((raw_fp, canon_fp, winner));
            }
        }
    });
}

#[inline]
pub(super) fn unique_updates_mask(
    parent_slots_len: usize,
    updates: &[(usize, diodor_values::Value)],
) -> Option<u64> {
    if parent_slots_len > 64 {
        return None;
    }
    let mut seen = 0_u64;
    for &(slot, _) in updates {
        if slot >= parent_slots_len {
            return None;
        }
        let bit = 1_u64 << slot;
        if (seen & bit) != 0 {
            return None;
        }
        seen |= bit;
    }
    Some(seen)
}

pub(super) fn resolve_symmetry_fp128_large(
    native: Native<'_>,
    (group, env_slots): (&diodor_values::SymmetryGroup, &[usize]),
    ordered: &[&diodor_values::Value],
    (parent_slots, updates): (
        &[Option<diodor_values::Value>],
        &[(usize, diodor_values::Value)],
    ),
    raw_fp: u128,
    fp_parent: Option<&mut SymmetryFp128Parent>,
    sink: Option<&dyn diodor_search::FastNextSink<State, Action, String>>,
) -> Option<u128> {
    let mut child_sig = [0_u64; 64];
    let mut child_packed_buf = [u32::MAX; 64];
    let n = env_slots.len();
    match fp_parent {
        Some(parent) => {
            if let Some(s) = sink {
                parent.ensure_packed_parent(s);
            }
            let dirty_mask = parent.delta_orbit_sig(
                group,
                env_slots,
                parent_slots,
                updates,
                None,
                &mut child_sig,
            );
            let precomputed_sig = dirty_mask.is_some().then_some(&child_sig);
            let packed =
                parent.fill_child_packed_loader(n, parent_slots, updates, &mut child_packed_buf);
            let parent_reuse = dirty_mask.map(|mask| (&mut parent.parent_sig, parent_slots, mask));
            group
                .representative_fp128_overlay_with_parent(
                    native,
                    (env_slots, ordered),
                    (raw_fp, precomputed_sig),
                    packed,
                    parent_reuse,
                )
                .ok()
        }
        None => group
            .representative_fp128_overlay_packed(native, env_slots, ordered, raw_fp, None, None)
            .ok(),
    }
}

#[inline]
pub(super) fn env_slots_is_identity(env_slots: &[usize]) -> bool {
    env_slots.iter().enumerate().all(|(i, &s)| i == s)
}

#[inline]
pub(super) fn fill_ordered_overlay<'a>(
    env_slots: &[usize],
    parent_slots: &'a [Option<diodor_values::Value>],
    updates: &'a [(usize, diodor_values::Value)],
    ordered: &mut [&'a diodor_values::Value; 64],
) -> Option<()> {
    let n = env_slots.len();
    if n == 0 || n > 64 || parent_slots.len() != n {
        return None;
    }
    if env_slots_is_identity(env_slots) {
        for (dst, slot) in ordered.iter_mut().zip(parent_slots.iter()) {
            *dst = slot.as_ref()?;
        }
        for (slot, val) in updates {
            if *slot >= n {
                return None;
            }
            ordered[*slot] = val;
        }
        return Some(());
    }
    for (i, &env_slot) in env_slots.iter().enumerate() {
        ordered[i] = parent_slots.get(env_slot)?.as_ref()?;
    }
    for (slot, val) in updates {
        if let Some(pos) = env_slots.iter().position(|&s| s == *slot) {
            ordered[pos] = val;
        }
    }
    Some(())
}

pub(super) fn resolve_symmetry_fp128_overlay(
    native: Native<'_>,
    (group, env_slots): (&diodor_values::SymmetryGroup, &[usize]),
    (parent_slots, updates): (
        &[Option<diodor_values::Value>],
        &[(usize, diodor_values::Value)],
    ),
    (search_epoch, raw_fp): (u64, u128),
    fp_parent: Option<&mut SymmetryFp128Parent>,
    sink: Option<&dyn diodor_search::FastNextSink<State, Action, String>>,
) -> Option<u128> {
    if let Some(cached) = lookup_symmetry_fp128_cache(search_epoch, raw_fp) {
        return Some(cached);
    }
    let first = parent_slots.first()?.as_ref()?;
    let mut ordered = [first; 64];
    fill_ordered_overlay(env_slots, parent_slots, updates, &mut ordered)?;
    let ordered_slice = &ordered[..env_slots.len()];
    let canon_fp = if group.order() >= 5 {
        resolve_symmetry_fp128_large(
            native,
            (group, env_slots),
            ordered_slice,
            (parent_slots, updates),
            raw_fp,
            fp_parent,
            sink,
        )?
    } else {
        match group.representative(native, ordered_slice).ok()? {
            Some(values) => hash_ordered_slots_128(env_slots, &values),
            None => raw_fp,
        }
    };
    store_symmetry_fp128_cache(search_epoch, raw_fp, canon_fp);
    Some(canon_fp)
}

pub(super) fn try_symmetry_fp128_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, constraint_mask): (
        &diodor_values::SymmetryGroup,
        &[usize],
        u64,
        u64,
    ),
    (updates, action): (&[(usize, diodor_values::Value)], relation::Action<'_>),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let updated_mask = unique_updates_mask(parent_slots.len(), updates)?;
    let action_outcome = provider.delta_action_props_outcome(
        (state, parent_slots),
        updates,
        updated_mask,
        fp_parent,
        sink.parent_slot_hashes(),
    );
    let action_ok = action_outcome.is_proved();
    if constraint_mask != 0
        && (updated_mask & constraint_mask) != 0
        && !eval_delta_constraints(provider, parent_slots, updates, updated_mask)?
    {
        if !provider.is_reference()
            && action_ok
            && prove_delta_invariants(provider, parent_slots, updates, updated_mask)
        {
            return Some(sink.emit(diodor_search::FastNextEvent::ConstraintRejected));
        }
        return None;
    }
    if !action_ok {
        return None;
    }
    if action_outcome == DeltaActionPropOutcome::ProvedAlreadyEmitted && constraint_mask == 0 {
        return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    let raw_fp = fp_parent.delta_raw_fp(parent_slots, updates, sink.parent_slot_hashes128());
    let canon_fp = resolve_symmetry_fp128_overlay(
        provider.native(),
        (group, env_slots),
        (parent_slots, updates),
        (search_epoch, raw_fp),
        Some(fp_parent),
        Some(sink),
    )?;
    let is_dup = sink.probe_fp128_or_count(canon_fp)?;
    if is_dup {
        return Some(ControlFlow::Continue(()));
    }
    Some(admit_symmetry_fp128_unseen(
        provider,
        actions,
        (state, parent_slots),
        (updates, action, updated_mask, canon_fp),
        sink,
    ))
}

pub(super) fn admit_symmetry_fp128_unseen<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (updates, action, updated_mask, canon_fp): (
        &[(usize, diodor_values::Value)],
        relation::Action<'_>,
        u64,
        u128,
    ),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if !provider.is_reference() || !provider.has_action_props() {
        if let Some(flow) = try_admit_symmetry_fp128_hybrid(provider, parent_slots, updates, sink) {
            return flow;
        }
        let inv_proved = !provider.is_reference()
            && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check
            && prove_delta_invariants_cached(provider, parent_slots, updates, updated_mask);
        if inv_proved
            && let Some(flow) = super::super::next_fast::try_admit_fp128_sparse(
                None,
                parent_slots,
                updates,
                (usize::MAX, 0),
                sink,
            )
        {
            return flow;
        }
        let target = state.clone_with_updates_masked(updates, updated_mask);
        return sink.admit_fp128_state(target, inv_proved);
    }
    let target = state.clone_with_updates_masked(updates, updated_mask);
    let lo = u64::try_from(canon_fp & u128::from(u64::MAX)).unwrap_or(0);
    sink.emit(diodor_search::FastNextEvent::UnseenDirect {
        edge: Transition {
            target,
            action: resolve_compiled_action(provider, actions, action),
        },
        hash: lo,
    })
}

pub(super) fn try_admit_symmetry_fp128_hybrid<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let mut row_buf_u8 = [0_u8; 64];
    let mut row_buf_u32 = [0_u32; 64];
    let meta = crate::worker_caches::with(|caches| {
        let mut pack_ptr_cache = caches.pack_ptr_cache.borrow_mut();
        super::super::next_fast::prepare_hybrid_fp128_admission(
            provider,
            parent_slots,
            updates,
            (&mut row_buf_u8, &mut row_buf_u32, &mut pack_ptr_cache),
            sink,
        )
    })?;
    Some(super::super::next_fast::commit_hybrid_fp128_admission(
        meta,
        (&row_buf_u8, &row_buf_u32),
        parent_slots,
        updates,
        |_, val| diodor_values::fast_hash_value(val),
        sink,
    ))
}

pub(super) fn try_handle_reduced_candidate<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    cfg: &ReducedDeltaConfig<'_>,
    candidate: &relation::Candidate<'_, '_>,
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    if cfg.sym_fp128.is_none() && cfg.sym_exact.is_none() {
        return None;
    }
    if !candidate.state.is_complete_for(provider.env()) {
        return None;
    }
    let cand_slots = candidate.state.compact_slots()?;
    if cand_slots.len() != parent_slots.len() || cand_slots.len() > 64 {
        return None;
    }
    let mut updates: Vec<(usize, diodor_values::Value)> = Vec::with_capacity(8);
    for (slot, (p_opt, c_opt)) in parent_slots.iter().zip(cand_slots.iter()).enumerate() {
        let (p, c) = (p_opt.as_ref()?, c_opt.as_ref()?);
        if p.ptr_eq(c) || (!p.is_arc_backed() && p.same_representation(c)) {
            continue;
        }
        updates.push((slot, c.clone()));
    }
    let mut pending_priors = 0_usize;
    let flow = handle_reduced_delta(
        provider,
        actions,
        (state, parent_slots),
        cfg,
        (&updates, candidate.action),
        (fp_parent, &mut pending_priors),
        sink,
    );
    if flow.is_continue() {
        return Some(flush_pending_priors(&mut pending_priors, sink));
    }
    Some(flow)
}

pub(super) type SymFp128Config<'a> = (&'a diodor_values::SymmetryGroup, &'a [usize], u64, u64);

pub(super) fn resolve_sym_fp128_config<'a, 'm, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &'a P,
    parent_slots_len: usize,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<SymFp128Config<'a>> {
    if !sink.is_fingerprint_mode() || provider.has_view() || provider.has_action_constraints() {
        return None;
    }
    let constraint_mask = if provider.has_constraints() {
        provider.constraint_plan().all_read_mask?
    } else {
        0_u64
    };
    let (group, env_slots) = provider.symmetry_group_and_slots()?;
    (env_slots.len() == parent_slots_len).then_some((
        group,
        env_slots,
        provider.reduced_search_epoch(),
        constraint_mask,
    ))
}
