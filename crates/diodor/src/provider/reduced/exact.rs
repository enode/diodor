use std::ops::ControlFlow;

use diodor_eval::relation;
use diodor_search::Transition;
use diodor_values::Native;

use super::super::caches::mix_slot_hash;
use super::super::next_fast::{prove_delta_invariants_cached, resolve_compiled_action};
use super::super::{Action, ExactKey, State};
use super::cache::{
    CachedExactHit, store_exact_prior_row_cache, store_reduced_key_cache_inner,
    store_reduced_key_cache_known_prior,
};
use super::fp128::{SymFp128Config, env_slots_is_identity, fill_ordered_overlay};
use super::fp128_parent::SymmetryFp128Parent;
use super::{ReducedFastProvider, eval_delta_constraints};

pub(super) fn resolve_sym_exact_config<'a, 'm, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &'a P,
    parent_slots_len: usize,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<SymFp128Config<'a>> {
    if sink.is_fingerprint_mode()
        || sink.needs_prior_action()
        || provider.is_reference()
        || provider.has_view()
        || provider.has_action_constraints()
    {
        return None;
    }
    let constraint_mask = if provider.has_constraints() {
        provider.constraint_plan().all_read_mask?
    } else {
        0_u64
    };
    let (group, env_slots) = provider.symmetry_group_and_slots()?;
    (env_slots.len() == parent_slots_len && !env_slots.is_empty() && env_slots.len() <= 64)
        .then_some((
            group,
            env_slots,
            provider.reduced_search_epoch(),
            constraint_mask,
        ))
}

pub(super) fn build_symmetry_frame_key_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    (group, env_slots): (&diodor_values::SymmetryGroup, &[usize]),
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (updates, updated_mask): (&[(usize, diodor_values::Value)], u64),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<(State, ExactKey)> {
    let first = parent_slots.first()?.as_ref()?;
    let mut ordered = [first; 64];
    fill_ordered_overlay(env_slots, parent_slots, updates, &mut ordered)?;
    let mut child_sig = [0_u64; 64];
    let precomputed_sig = (group.order() >= 5)
        .then(|| {
            fp_parent.ensure_packed_parent(sink);
            fp_parent
                .delta_orbit_sig(
                    group,
                    env_slots,
                    parent_slots,
                    updates,
                    None,
                    &mut child_sig,
                )
                .map(|_| &child_sig)
        })
        .flatten();
    let applied = group
        .representative_with_sig(
            provider.native(),
            &ordered[..env_slots.len()],
            precomputed_sig,
        )
        .ok()?;
    let target = state.clone_with_updates_masked(updates, updated_mask);
    let canon_frame = match applied {
        Some(values) if env_slots_is_identity(env_slots) => {
            target.with_compact_slots(values.into_iter().map(Some))
        }
        Some(values) => {
            let mut by_env = vec![None; env_slots.len()];
            for (&env_slot, val) in env_slots.iter().zip(values) {
                by_env[env_slot] = Some(val);
            }
            target.with_compact_slots(by_env)
        }
        None => target.clone(),
    };
    Some((target, ExactKey::from_frame(canon_frame)))
}

pub(super) fn constraints_allow_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
    constraint_mask: u64,
) -> bool {
    constraint_mask == 0
        || (updated_mask & constraint_mask) == 0
        || eval_delta_constraints(provider, parent_slots, updates, updated_mask) == Some(true)
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum ConstraintVerdict {
    Unchecked,
    Allowed,
    RejectedOrUnknown,
}

pub(super) type DeltaSlotUpdate<'a> = (
    &'a [Option<diodor_values::Value>],
    &'a [(usize, diodor_values::Value)],
    u64,
);

pub(super) fn emit_symmetry_exact_unseen<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (parent_slots, updates, updated_mask): DeltaSlotUpdate<'_>,
    (target, key, action): (State, ExactKey, relation::Action<'_>),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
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
    match sink.emit_unseen_keyed(edge, Box::new(key), &mut prove_inv) {
        Ok(flow) => flow,
        Err(edge) => sink.emit(diodor_search::FastNextEvent::Candidate(edge)),
    }
}

pub(super) fn finish_cached_exact_hit<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (parent_slots, updates, updated_mask): DeltaSlotUpdate<'_>,
    cached: CachedExactHit,
    action: relation::Action<'_>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    match cached {
        CachedExactHit::Prior => sink.emit(diodor_search::FastNextEvent::KnownPriorCount),
        CachedExactHit::Unseen(target, key) => emit_symmetry_exact_unseen(
            provider,
            actions,
            (parent_slots, updates, updated_mask),
            (target, key, action),
            sink,
        ),
    }
}

pub(super) fn materialize_canon_frame(
    target: &State,
    env_slots: &[usize],
    applied: Option<Vec<diodor_values::Value>>,
) -> State {
    match applied {
        Some(values) if env_slots_is_identity(env_slots) => {
            target.with_compact_slots(values.into_iter().map(Some))
        }
        Some(values) => {
            let mut by_env = vec![None; env_slots.len()];
            for (&env_slot, val) in env_slots.iter().zip(values) {
                by_env[env_slot] = Some(val);
            }
            target.with_compact_slots(by_env)
        }
        None => target.clone(),
    }
}

pub(super) fn hash_ordered_slots_lo(env_slots: &[usize], values: &[diodor_values::Value]) -> u64 {
    let mut lo = 0_u64;
    for (&slot, val) in env_slots.iter().zip(values.iter()) {
        lo = lo.wrapping_add(mix_slot_hash(slot, diodor_values::fast_hash_value(val)));
    }
    lo
}

pub(super) fn slots_match_ordered_refs(
    env_slots: &[usize],
    ordered: &[&diodor_values::Value],
    stored: &[Option<diodor_values::Value>],
) -> bool {
    if stored.len() != env_slots.len() {
        return false;
    }
    env_slots.iter().zip(ordered.iter()).all(|(&es, &val)| {
        stored[es]
            .as_ref()
            .is_some_and(|st| val.ptr_eq(st) || diodor_values::equal_value(val, st))
    })
}

pub(super) fn slots_match_ordered_vals(
    env_slots: &[usize],
    values: &[diodor_values::Value],
    stored: &[Option<diodor_values::Value>],
) -> bool {
    if stored.len() != env_slots.len() {
        return false;
    }
    env_slots.iter().zip(values.iter()).all(|(&es, val)| {
        stored[es]
            .as_ref()
            .is_some_and(|st| val.ptr_eq(st) || diodor_values::equal_value(val, st))
    })
}

pub(super) fn probe_applied_prior_key(
    env_slots: &[usize],
    ordered_slice: &[&diodor_values::Value],
    applied: Option<&[diodor_values::Value]>,
    canon_hash: u64,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> bool {
    sink.probe_prior_key_by_hash(canon_hash, &mut |key_any| {
        let Some(ExactKey::Frame { frame, hash }) = key_any.downcast_ref::<ExactKey>() else {
            return false;
        };
        if *hash != canon_hash {
            return false;
        }
        let Some(stored_slots) = frame.compact_slots() else {
            return false;
        };
        match applied {
            Some(values) => slots_match_ordered_vals(env_slots, values, stored_slots),
            None => slots_match_ordered_refs(env_slots, ordered_slice, stored_slots),
        }
    })
}

pub(super) enum ExactCanonProbe {
    HitPrior,
    Unseen(u64, Option<Vec<diodor_values::Value>>),
}

pub(super) type ExactParentReuse<'a> = (
    &'a mut diodor_values::ParentOrbitSig,
    &'a [Option<diodor_values::Value>],
    u64,
);

pub(super) fn probe_exact_sym_rep(
    group: &diodor_values::SymmetryGroup,
    native: Native<'_>,
    (env_slots, ordered_slice): (&[usize], &[&diodor_values::Value]),
    (raw_hash, precomputed_sig): (u64, Option<&[u64; 64]>),
    (packed, parent_reuse): (
        Option<diodor_values::PackedSlotIds<'_>>,
        Option<ExactParentReuse<'_>>,
    ),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ExactCanonProbe> {
    let res = group.with_representative_exact_with_parent(
        native,
        (env_slots, ordered_slice),
        (raw_hash, precomputed_sig),
        packed,
        parent_reuse,
        |rep| {
            let canon_hash = rep.canon_hash();
            let hit = sink.probe_prior_key_by_hash(canon_hash, &mut |key_any| {
                let Some(ExactKey::Frame { frame, hash }) = key_any.downcast_ref::<ExactKey>()
                else {
                    return false;
                };
                *hash == canon_hash
                    && frame
                        .compact_slots()
                        .is_some_and(|stored| rep.matches_stored(env_slots, stored))
            });
            if hit {
                ExactCanonProbe::HitPrior
            } else {
                ExactCanonProbe::Unseen(canon_hash, rep.materialize_values())
            }
        },
    )?;
    res.ok()
}

pub(super) fn resolve_exact_delta_canon(
    group: &diodor_values::SymmetryGroup,
    native: Native<'_>,
    (env_slots, ordered_slice): (&[usize], &[&diodor_values::Value]),
    (raw_hash, precomputed_sig): (u64, Option<&[u64; 64]>),
    (packed, parent_reuse): (
        Option<diodor_values::PackedSlotIds<'_>>,
        Option<ExactParentReuse<'_>>,
    ),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ExactCanonProbe> {
    if let Some(probe_out) = probe_exact_sym_rep(
        group,
        native,
        (env_slots, ordered_slice),
        (raw_hash, precomputed_sig),
        (packed, parent_reuse),
        sink,
    ) {
        return Some(probe_out);
    }
    let applied = group
        .representative_with_sig(native, ordered_slice, precomputed_sig)
        .ok()?;
    let canon_hash = applied
        .as_deref()
        .map_or(raw_hash, |values| hash_ordered_slots_lo(env_slots, values));
    if probe_applied_prior_key(
        env_slots,
        ordered_slice,
        applied.as_deref(),
        canon_hash,
        sink,
    ) {
        return Some(ExactCanonProbe::HitPrior);
    }
    Some(ExactCanonProbe::Unseen(canon_hash, applied))
}

pub(super) fn try_prefilter_symmetry_exact_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, raw_hash): (&diodor_values::SymmetryGroup, &[usize], u64, u64),
    (updates, updated_mask, action): (&[(usize, diodor_values::Value)], u64, relation::Action<'_>),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let first = parent_slots.first()?.as_ref()?;
    let mut ordered = [first; 64];
    fill_ordered_overlay(env_slots, parent_slots, updates, &mut ordered)?;
    let n = env_slots.len();
    let ordered_slice = &ordered[..n];
    let mut child_sig = [0_u64; 64];
    let mut child_packed_buf = [u32::MAX; 64];
    let (precomputed_sig, packed, parent_reuse) = if group.order() >= 5 {
        fp_parent.ensure_packed_parent(sink);
        let dirty_mask = fp_parent.delta_orbit_sig(
            group,
            env_slots,
            parent_slots,
            updates,
            None,
            &mut child_sig,
        );
        let packed =
            fp_parent.fill_child_packed_loader(n, parent_slots, updates, &mut child_packed_buf);
        let parent_reuse = dirty_mask.map(|mask| (&mut fp_parent.parent_sig, parent_slots, mask));
        (dirty_mask.map(|_| &child_sig), packed, parent_reuse)
    } else {
        (None, None, None)
    };
    let (canon_hash, applied) = match resolve_exact_delta_canon(
        group,
        provider.native(),
        (env_slots, ordered_slice),
        (raw_hash, precomputed_sig),
        (packed, parent_reuse),
        sink,
    )? {
        ExactCanonProbe::HitPrior => {
            if sink.packed_parent_hashes().is_none() {
                let target = state.clone_with_updates_masked(updates, updated_mask);
                store_reduced_key_cache_known_prior(search_epoch, raw_hash, &target);
            } else {
                store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
            }
            return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
        }
        ExactCanonProbe::Unseen(canon_hash, applied) => (canon_hash, applied),
    };
    let target = state.clone_with_updates_masked(updates, updated_mask);
    let canon_frame = materialize_canon_frame(&target, env_slots, applied);
    let key = ExactKey::from_frame_with_hash(canon_frame, canon_hash);
    if sink.packed_parent_hashes().is_none() {
        store_reduced_key_cache_inner(search_epoch, raw_hash, false, &target, &key);
    }
    let flow = emit_symmetry_exact_unseen(
        provider,
        actions,
        (parent_slots, updates, updated_mask),
        (target, key, action),
        sink,
    );
    if flow.is_continue() && !provider.has_action_props() {
        store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
    }
    Some(flow)
}

pub(super) fn finish_uncached_exact_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    (group, env_slots, search_epoch, raw_hash): (&diodor_values::SymmetryGroup, &[usize], u64, u64),
    (updates, updated_mask, action): (&[(usize, diodor_values::Value)], u64, relation::Action<'_>),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    if let Some(flow) = try_prefilter_symmetry_exact_delta(
        provider,
        actions,
        (state, parent_slots),
        (group, env_slots, search_epoch, raw_hash),
        (updates, updated_mask, action),
        fp_parent,
        sink,
    ) {
        return Some(flow);
    }
    let (target, key) = build_symmetry_frame_key_delta(
        provider,
        (group, env_slots),
        (state, parent_slots),
        (updates, updated_mask),
        fp_parent,
        sink,
    )?;
    if sink.probe_prior_key(&key).is_some() {
        store_reduced_key_cache_inner(search_epoch, raw_hash, true, &target, &key);
        return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    store_reduced_key_cache_inner(search_epoch, raw_hash, false, &target, &key);
    let flow = emit_symmetry_exact_unseen(
        provider,
        actions,
        (parent_slots, updates, updated_mask),
        (target, key, action),
        sink,
    );
    if flow.is_continue() && !provider.has_action_props() {
        store_exact_prior_row_cache(search_epoch, raw_hash, updates, sink);
    }
    Some(flow)
}

pub(super) type ExactDeltaArgs<'a> = (
    &'a [(usize, diodor_values::Value)],
    relation::Action<'a>,
    ConstraintVerdict,
);

pub(super) fn exact_delta_constraints_ok<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    delta: DeltaSlotUpdate<'_>,
    constraint_mask: u64,
    prechecked: ConstraintVerdict,
) -> bool {
    prechecked == ConstraintVerdict::Allowed
        || constraints_allow_delta(provider, delta.0, delta.1, delta.2, constraint_mask)
}
