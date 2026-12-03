use std::ops::ControlFlow;

use diodor_eval::Context;
use diodor_eval::relation::{self, Relation};
use diodor_search::Transition;

use super::super::caches::FAMILY_PRIOR_U8_CAP;
use super::super::next_fast::{prove_delta_invariants_cached, resolve_compiled_action};
use super::super::{Action, Result, State};
use super::exact::{ConstraintVerdict, resolve_sym_exact_config};
use super::exact_fp128::{resolve_exact_constraint_mask, try_symmetry_exact_delta};
use super::fp128::{
    SymFp128Config, resolve_sym_fp128_config, try_handle_reduced_candidate,
    try_symmetry_fp128_delta, unique_updates_mask,
};
use super::fp128_parent::{LastDeltaState, SymmetryFp128Parent};
use super::{ReducedFastProvider, eval_delta_constraints, is_stuttering_delta};

pub(super) struct ReducedDeltaConfig<'a> {
    pub(super) allow_stutter_skip: bool,
    pub(super) allow_repeat_dedup: bool,
    pub(super) exact_constraint_mask: u64,
    pub(super) sym_fp128: Option<SymFp128Config<'a>>,
    pub(super) sym_exact: Option<SymFp128Config<'a>>,
}

pub(super) fn attach_reduced_packed_row<'a, 'b, 'c>(
    context: Context<'a, 'b, 'c>,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
    row_u8_buf: &'c mut [u8; FAMILY_PRIOR_U8_CAP],
    row_u16_buf: &'c mut [u16; FAMILY_PRIOR_U8_CAP],
) -> Context<'a, 'b, 'c> {
    if let Some((packer_id, width)) = sink.copy_parent_row_u8(row_u8_buf)
        && width <= FAMILY_PRIOR_U8_CAP
    {
        return context.with_packed_row(packer_id, &row_u8_buf[..width]);
    }
    if let Some((packer_id, width)) = sink.copy_parent_row_u16(row_u16_buf)
        && width <= FAMILY_PRIOR_U8_CAP
    {
        return context.with_packed_row_u16(packer_id, &row_u16_buf[..width]);
    }
    context
}

pub(super) struct SymFpParentGuard(Option<Box<SymmetryFp128Parent>>);

impl SymFpParentGuard {
    pub(super) fn acquire() -> Self {
        let mut boxed = crate::worker_caches::with(|caches| {
            caches
                .sym_fp128_parent
                .try_borrow_mut()
                .ok()
                .and_then(|mut slot| slot.take())
        })
        .unwrap_or_else(|| Box::new(SymmetryFp128Parent::new()));
        boxed.reset();
        Self(Some(boxed))
    }

    pub(super) fn as_mut(&mut self) -> &mut SymmetryFp128Parent {
        self.0
            .get_or_insert_with(|| Box::new(SymmetryFp128Parent::new()))
    }
}

impl Drop for SymFpParentGuard {
    fn drop(&mut self) {
        if let Some(boxed) = self.0.take() {
            crate::worker_caches::with(|caches| {
                if let Ok(mut slot) = caches.sym_fp128_parent.try_borrow_mut() {
                    *slot = Some(boxed);
                }
            });
        }
    }
}

pub(super) fn build_reduced_delta_config<'a, 'm, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &'a P,
    parent_slots_len: usize,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> ReducedDeltaConfig<'a> {
    ReducedDeltaConfig {
        allow_stutter_skip: !sink.needs_prior_action()
            && provider.all_action_props_pure_stutter()
            && provider.has_pure_view()
            && (!provider.has_constraints() || provider.constraint_plan().all_read_mask.is_some()),
        allow_repeat_dedup: !sink.needs_prior_action()
            && !provider.is_reference()
            && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check
            && !provider.has_constraints()
            && !provider.has_action_constraints()
            && provider.has_pure_view(),
        exact_constraint_mask: resolve_exact_constraint_mask(provider, sink),
        sym_fp128: resolve_sym_fp128_config(provider, parent_slots_len, sink),
        sym_exact: resolve_sym_exact_config(provider, parent_slots_len, sink),
    }
}

#[inline]
pub(super) fn flush_pending_priors(
    pending_priors: &mut usize,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    let count = std::mem::take(pending_priors);
    if count == 0 {
        return ControlFlow::Continue(());
    }
    if count == 1 {
        sink.emit(diodor_search::FastNextEvent::KnownPriorCount)
    } else {
        sink.emit(diodor_search::FastNextEvent::KnownPriorCountBatch(count))
    }
}

#[inline]
pub(super) fn try_dedup_consecutive_repeat<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    updates: &[(usize, diodor_values::Value)],
    fp_parent: &mut SymmetryFp128Parent,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> bool {
    if !fp_parent.matches_last_delta(updates) {
        return false;
    }
    if fp_parent.last_delta_state == LastDeltaState::ConfirmedOk {
        return true;
    }
    let Some(updated_mask) = unique_updates_mask(parent_slots.len(), updates) else {
        return false;
    };
    if provider
        .delta_action_props_outcome(
            (state, parent_slots),
            updates,
            updated_mask,
            fp_parent,
            sink.parent_slot_hashes(),
        )
        .is_proved()
    {
        fp_parent.last_delta_state = LastDeltaState::ConfirmedOk;
        return true;
    }
    false
}

pub(super) fn handle_reduced_candidate_event<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    delta_cfg: &ReducedDeltaConfig<'_>,
    candidate: &relation::Candidate<'_, '_>,
    (fp_parent, pending_priors): (&mut SymmetryFp128Parent, &mut usize),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    fp_parent.clear_last_delta();
    if flush_pending_priors(pending_priors, sink).is_break() {
        return ControlFlow::Break(());
    }
    if let Some(flow) = try_handle_reduced_candidate(
        provider,
        actions,
        (state, parent_slots),
        delta_cfg,
        candidate,
        fp_parent,
        sink,
    ) {
        return flow;
    }
    let resolved = resolve_compiled_action(provider, actions, candidate.action);
    sink.emit(diodor_search::FastNextEvent::Candidate(Transition {
        target: candidate.state.clone(),
        action: resolved,
    }))
}

pub(in crate::provider) fn next_fast_reduced<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    compiled: &relation::CompiledNext<'m, 'p>,
    actions: &[Option<Action>],
    state: &State,
    parent_slots: &[Option<diodor_values::Value>],
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<()> {
    provider.clear_online_edgeless();
    provider.require_uncaptured_next()?;
    let empty = State::new();
    let relation = Relation::new(provider.native());
    let mut row_u8_buf = [0_u8; FAMILY_PRIOR_U8_CAP];
    let mut row_u16_buf = [0_u16; FAMILY_PRIOR_U8_CAP];
    let context = attach_reduced_packed_row(
        Context::new(provider.env(), state).with_next(&empty),
        sink,
        &mut row_u8_buf,
        &mut row_u16_buf,
    );
    let delta_cfg = build_reduced_delta_config(provider, parent_slots.len(), sink);
    let mut fp_guard = SymFpParentGuard::acquire();
    let fp_parent = fp_guard.as_mut();
    let mut pending_priors = 0_usize;
    let res = relation.next_compiled_delta_complete(compiled, context, |event| match event {
        relation::DirectEvent::GroupBegin { .. } | relation::DirectEvent::GroupEnd { .. } => {
            ControlFlow::Continue(())
        }
        relation::DirectEvent::Delta { updates, action } => handle_reduced_delta(
            provider,
            actions,
            (state, parent_slots),
            &delta_cfg,
            (updates, action),
            (fp_parent, &mut pending_priors),
            sink,
        ),
        relation::DirectEvent::Candidate(candidate) => handle_reduced_candidate_event(
            provider,
            actions,
            (state, parent_slots),
            &delta_cfg,
            &candidate,
            (fp_parent, &mut pending_priors),
            sink,
        ),
        relation::DirectEvent::Effect(effect) => {
            fp_parent.clear_last_delta();
            if flush_pending_priors(&mut pending_priors, sink).is_break() {
                return ControlFlow::Break(());
            }
            sink.emit(diodor_search::FastNextEvent::Effect(
                provider.format_effect(effect, provider.next_owner()),
            ))
        }
    });
    if res.is_ok() {
        let _flow = flush_pending_priors(&mut pending_priors, sink);
    }
    res.map(|_| ())
        .map_err(|failure| provider.map_next_failure(failure))
}

pub(super) fn check_reduced_delta_constraints<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    exact_constraint_mask: u64,
    updates: &[(usize, diodor_values::Value)],
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<ControlFlow<()>, ConstraintVerdict> {
    if exact_constraint_mask == 0 {
        return ControlFlow::Continue(ConstraintVerdict::Unchecked);
    }
    let Some(updated_mask) = unique_updates_mask(parent_slots.len(), updates) else {
        return ControlFlow::Continue(ConstraintVerdict::Unchecked);
    };
    if (updated_mask & exact_constraint_mask) == 0 {
        return ControlFlow::Continue(ConstraintVerdict::Allowed);
    }
    match eval_delta_constraints(provider, parent_slots, updates, updated_mask) {
        Some(true) => ControlFlow::Continue(ConstraintVerdict::Allowed),
        Some(false) => {
            if provider
                .delta_action_props_outcome(
                    (state, parent_slots),
                    updates,
                    updated_mask,
                    fp_parent,
                    sink.parent_slot_hashes(),
                )
                .is_proved()
                && prove_delta_invariants_cached(provider, parent_slots, updates, updated_mask)
            {
                let event = if sink.is_fingerprint_mode() {
                    diodor_search::FastNextEvent::ConstraintRejected
                } else {
                    diodor_search::FastNextEvent::KnownPriorCount
                };
                return ControlFlow::Break(sink.emit(event));
            }
            ControlFlow::Continue(ConstraintVerdict::RejectedOrUnknown)
        }
        None => ControlFlow::Continue(ConstraintVerdict::RejectedOrUnknown),
    }
}

pub(super) fn dispatch_reduced_delta_slow<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    cfg: &ReducedDeltaConfig<'_>,
    (updates, action): (&[(usize, diodor_values::Value)], relation::Action<'_>),
    fp_parent: &mut SymmetryFp128Parent,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if let Some(sym) = cfg.sym_fp128
        && let Some(flow) = try_symmetry_fp128_delta(
            provider,
            actions,
            (state, parent_slots),
            sym,
            (updates, action),
            fp_parent,
            sink,
        )
    {
        if cfg.allow_repeat_dedup && flow.is_continue() {
            fp_parent.record_last_delta(updates, true);
        }
        return flow;
    }
    let prechecked_constraint = match check_reduced_delta_constraints(
        provider,
        (state, parent_slots),
        cfg.exact_constraint_mask,
        updates,
        fp_parent,
        sink,
    ) {
        ControlFlow::Break(flow) => return flow,
        ControlFlow::Continue(verdict) => verdict,
    };
    if let Some(sym) = cfg.sym_exact
        && let Some(flow) = try_symmetry_exact_delta(
            provider,
            actions,
            (state, parent_slots),
            sym,
            (updates, action, prechecked_constraint),
            fp_parent,
            sink,
        )
    {
        if cfg.allow_repeat_dedup && flow.is_continue() {
            fp_parent.record_last_delta(updates, true);
        }
        return flow;
    }
    let resolved = resolve_compiled_action(provider, actions, action);
    let flow = sink.emit(diodor_search::FastNextEvent::Candidate(Transition {
        target: state.clone_with_updates(updates),
        action: resolved,
    }));
    if cfg.allow_repeat_dedup && flow.is_continue() {
        fp_parent.record_last_delta(updates, !provider.has_action_props());
    }
    flow
}

pub(super) fn handle_reduced_delta<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    cfg: &ReducedDeltaConfig<'_>,
    (updates, action): (&[(usize, diodor_values::Value)], relation::Action<'_>),
    (fp_parent, pending_priors): (&mut SymmetryFp128Parent, &mut usize),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if cfg.allow_repeat_dedup
        && try_dedup_consecutive_repeat(provider, (state, parent_slots), updates, fp_parent, sink)
    {
        *pending_priors += 1;
        return ControlFlow::Continue(());
    }
    if cfg.allow_stutter_skip && is_stuttering_delta(parent_slots, updates) {
        if cfg.allow_repeat_dedup {
            fp_parent.record_last_delta(updates, true);
        }
        *pending_priors += 1;
        return ControlFlow::Continue(());
    }
    if flush_pending_priors(pending_priors, sink).is_break() {
        return ControlFlow::Break(());
    }
    dispatch_reduced_delta_slow(
        provider,
        actions,
        (state, parent_slots),
        cfg,
        (updates, action),
        fp_parent,
        sink,
    )
}
