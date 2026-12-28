use std::ops::ControlFlow;

use diodor_eval::relation;
use diodor_search::Transition;

use super::super::next_fast::{prove_delta_invariants_cached, resolve_compiled_action};
use super::super::{Action, State};
use super::cache::{
    probe_exact_prior_row_cache, probe_reduced_key_cache_overlay, store_exact_prior_row_cache,
};
use super::exact::{
    ConstraintVerdict, ExactDeltaArgs, exact_delta_constraints_ok, finish_cached_exact_hit,
    finish_uncached_exact_delta,
};
use super::fp128::{
    SymFp128Config, fill_ordered_overlay, lookup_symmetry_fp128_cache_with_winner,
    store_symmetry_fp128_cache_with_winner, unique_updates_mask,
};
use super::fp128_parent::SymmetryFp128Parent;
use super::{DeltaActionPropOutcome, ReducedFastProvider};

fn exact_canon_eq_packed(
    group: &diodor_values::SymmetryGroup,
    env_slots: &[usize],
    ordered: &[&diodor_values::Value],
    cand_winner: u16,
    packer_any: &dyn std::any::Any,
    state_id: diodor_search::StateId,
    stored_winner: u16,
) -> Option<bool> {
    let packer = packer_any.downcast_ref::<crate::packed::FramePacker>()?;
    if let Some(row) = packer.row_u8_slice(state_id) {
        return Some(group.exact_canon_eq_by(
            env_slots,
            ordered,
            cand_winner,
            stored_winner,
            |es| row.get(es).and_then(|&id| packer.slot_value_u8(es, id)),
        ));
    }
    if let Some(row) = packer.row_u16_slice(state_id) {
        return Some(group.exact_canon_eq_by(
            env_slots,
            ordered,
            cand_winner,
            stored_winner,
            |es| {
                row.get(es)
                    .and_then(|&id| packer.slot_value(es, u32::from(id)))
            },
        ));
    }
    if !packer.has_raw_slot() {
        let mut ids = [0_u32; 64];
        if env_slots.len() <= 64 && packer.copy_row_ids(state_id, &mut ids).is_some() {
            return Some(group.exact_canon_eq_by(
                env_slots,
                ordered,
                cand_winner,
                stored_winner,
                |es| packer.slot_value(es, ids[es]),
            ));
        }
    }
    None
}

fn probe_sym_fp_exact_overlay(
    group: &diodor_values::SymmetryGroup,
    env_slots: &[usize],
    ordered: &[&diodor_values::Value],
    canon_fp: u128,
    cand_winner: u16,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<bool> {
    sink.probe_sym_fp_exact(
        canon_fp,
        &mut |packer_any, id, stored_winner| {
            exact_canon_eq_packed(
                group,
                env_slots,
                ordered,
                cand_winner,
                packer_any,
                id,
                stored_winner,
            )
        },
        &mut |stored, stored_winner| {
            stored.compact_slots().is_some_and(|stored_slots| {
                group.exact_canon_eq_by(env_slots, ordered, cand_winner, stored_winner, |es| {
                    stored_slots.get(es).and_then(Option::as_ref)
                })
            })
        },
    )
}

fn emit_sym_fp_exact_unseen<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (updates, updated_mask, action): (&[(usize, diodor_values::Value)], u64, relation::Action<'_>),
    (search_epoch, raw_hash, canon_fp, winner): (u64, u64, u128, u16),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    let target = state.clone_with_updates_masked(updates, updated_mask);
    let resolved = resolve_compiled_action(provider, actions, action);
    let edge = Transition {
        target,
        action: resolved,
    };
    let can_prove =
        !provider.is_reference() && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check;
    let mut prove_inv = || {
        can_prove && prove_delta_invariants_cached(provider, parent_slots, updates, updated_mask)
    };
    let flow = match sink.emit_unseen_sym_fp_exact(edge, canon_fp, winner, &mut prove_inv) {
        Ok(flow) => flow,
        Err(edge) => sink.emit(diodor_search::FastNextEvent::Candidate(edge)),
    };
    if flow.is_continue() && !provider.has_action_props() {
        store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
    }
    flow
}

fn compute_sym_fp_exact_overlay(
    native: diodor_values::Native<'_>,
    (group, env_slots): (&diodor_values::SymmetryGroup, &[usize]),
    (parent_slots, updates): (
        &[Option<diodor_values::Value>],
        &[(usize, diodor_values::Value)],
    ),
    ordered_slice: &[&diodor_values::Value],
    raw_fp: u128,
    fp_parent: &mut SymmetryFp128Parent,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<(u128, u16)> {
    let mut child_sig = [0_u64; 64];
    let mut child_packed_buf = [u32::MAX; 64];
    fp_parent.ensure_packed_parent(sink);
    let dirty_mask = fp_parent.delta_orbit_sig(
        group,
        env_slots,
        parent_slots,
        updates,
        None,
        &mut child_sig,
    );
    let packed = fp_parent.fill_child_packed_loader(
        env_slots.len(),
        parent_slots,
        updates,
        &mut child_packed_buf,
    );
    let parent_reuse = dirty_mask.map(|mask| (&mut fp_parent.parent_sig, parent_slots, mask));
    group
        .representative_fp128_and_winner(
            native,
            (env_slots, ordered_slice),
            (raw_fp, dirty_mask.map(|_| &child_sig)),
            packed,
            parent_reuse,
        )?
        .ok()
}

pub(super) fn try_symmetry_exact_fp128_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, constraint_mask): SymFp128Config<'_>,
    (updates, updated_mask, action, prechecked_constraint): (
        &[(usize, diodor_values::Value)],
        u64,
        relation::Action<'_>,
        ConstraintVerdict,
    ),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let raw_hash = fp_parent.delta_raw_hash_lo(parent_slots, updates, sink.parent_slot_hashes());
    let delta = (parent_slots, updates, updated_mask);
    if probe_exact_prior_row_cache(search_epoch, raw_hash, updates, sink) {
        return exact_delta_constraints_ok(provider, delta, constraint_mask, prechecked_constraint)
            .then(|| sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    if !exact_delta_constraints_ok(provider, delta, constraint_mask, prechecked_constraint) {
        return None;
    }
    let raw_fp = fp_parent.delta_raw_fp_with_sink(parent_slots, updates, sink);
    let first = parent_slots.first()?.as_ref()?;
    let mut ordered = [first; 64];
    fill_ordered_overlay(env_slots, parent_slots, updates, &mut ordered)?;
    let ordered_slice = &ordered[..env_slots.len()];
    if let Some((canon_fp, winner)) = lookup_symmetry_fp128_cache_with_winner(search_epoch, raw_fp)
        && winner != u16::MAX
    {
        match probe_sym_fp_exact_overlay(group, env_slots, ordered_slice, canon_fp, winner, sink) {
            Some(true) => {
                store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
                return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
            }
            None => return None,
            Some(false) => {}
        }
    }
    let (canon_fp, winner) = compute_sym_fp_exact_overlay(
        provider.native(),
        (group, env_slots),
        (parent_slots, updates),
        ordered_slice,
        raw_fp,
        fp_parent,
        sink,
    )?;
    store_symmetry_fp128_cache_with_winner(search_epoch, raw_fp, canon_fp, winner);
    if probe_sym_fp_exact_overlay(group, env_slots, ordered_slice, canon_fp, winner, sink)? {
        store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
        return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    Some(emit_sym_fp_exact_unseen(
        provider,
        actions,
        (state, parent_slots),
        (updates, updated_mask, action),
        (search_epoch, raw_hash, canon_fp, winner),
        sink,
    ))
}

pub(super) fn try_symmetry_exact_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, constraint_mask): SymFp128Config<'_>,
    (updates, action, prechecked_constraint): ExactDeltaArgs<'_>,
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    if search_epoch == 0
        || env_slots.is_empty()
        || env_slots.len() > 64
        || (constraint_mask != 0 && prechecked_constraint == ConstraintVerdict::RejectedOrUnknown)
    {
        return None;
    }
    let updated_mask = unique_updates_mask(parent_slots.len(), updates)?;
    let action_outcome = provider.delta_action_props_outcome(
        (state, parent_slots),
        updates,
        updated_mask,
        fp_parent,
        sink.parent_slot_hashes(),
    );
    if !action_outcome.is_proved() {
        return None;
    }
    if action_outcome == DeltaActionPropOutcome::ProvedAlreadyEmitted && constraint_mask == 0 {
        return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    if group.supports_exact_fp128()
        && sink.supports_sym_fp_exact()
        && let Some(flow) = try_symmetry_exact_fp128_delta(
            provider,
            actions,
            (state, parent_slots),
            (group, env_slots, search_epoch, constraint_mask),
            (updates, updated_mask, action, prechecked_constraint),
            fp_parent,
            sink,
        )
    {
        return Some(flow);
    }
    try_symmetry_exact_key_delta(
        provider,
        actions,
        (state, parent_slots),
        (group, env_slots, search_epoch, constraint_mask),
        (updates, updated_mask, action, prechecked_constraint),
        fp_parent,
        sink,
    )
}

pub(super) fn try_symmetry_exact_key_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, constraint_mask): SymFp128Config<'_>,
    (updates, updated_mask, action, prechecked_constraint): (
        &[(usize, diodor_values::Value)],
        u64,
        relation::Action<'_>,
        ConstraintVerdict,
    ),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let raw_hash = fp_parent.delta_raw_hash_lo(parent_slots, updates, sink.parent_slot_hashes());
    let delta = (parent_slots, updates, updated_mask);
    if probe_exact_prior_row_cache(search_epoch, raw_hash, updates, sink) {
        return exact_delta_constraints_ok(provider, delta, constraint_mask, prechecked_constraint)
            .then(|| sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    if sink.packed_parent_hashes().is_none()
        && let Some(cached) = probe_reduced_key_cache_overlay(
            search_epoch,
            raw_hash,
            parent_slots,
            updates,
            updated_mask,
            |key| sink.probe_prior_key(key).is_some(),
        )
    {
        return exact_delta_constraints_ok(provider, delta, constraint_mask, prechecked_constraint)
            .then(|| finish_cached_exact_hit(provider, actions, delta, cached, action, sink));
    }
    if !exact_delta_constraints_ok(provider, delta, constraint_mask, prechecked_constraint) {
        return None;
    }
    finish_uncached_exact_delta(
        provider,
        actions,
        (state, parent_slots),
        (group, env_slots, search_epoch, raw_hash),
        (updates, updated_mask, action),
        fp_parent,
        sink,
    )
}

pub(super) fn resolve_exact_constraint_mask<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> u64 {
    if !sink.needs_prior_action()
        && !provider.is_reference()
        && provider.has_constraints()
        && !provider.has_action_constraints()
        && provider.all_action_props_pure_stutter()
    {
        provider.constraint_plan().all_read_mask.unwrap_or(0)
    } else {
        0
    }
}
