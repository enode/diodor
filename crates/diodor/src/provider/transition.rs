use std::borrow::Cow;

use diodor_eval::relation::{self, Event, Invocation, Relation};
use diodor_eval::{Context, ErrorKind, Evaluator};
use diodor_model::{
    BehaviorSelection, ConstantCheckErrorKind, DeclarationId, Level, Location, Model, Predicate,
    PropertyCheck, ReductionError, Selection, StateKey, TemporalConjunct, Term,
};
use diodor_search::{
    Generation, InitCallback, NativeErrorKind, NextCallback, Preprocess, ProviderError, Transition,
    TransitionProvider,
};
use diodor_syntax::{Expr, ExprKind, JunctionItem, Operator, OperatorKind, Span};
use diodor_values::{SymmetryError, ValueError};

use crate::packed::FramePacker;

use super::caches::{
    FAMILY_PRIOR_U8_CAP, hash_compact_slots, hash_compact_slots_128, hash_key_dual128,
};
use super::invariants::{
    compute_changed_mask, compute_changed_mask_for, eval_planned_check,
    eval_planned_state_constraints, prove_single_packed_check, prove_vm_by,
};
use super::next_fast::{
    FastNextCtx, FastNextRunState, HoistedPackedParent, can_fast_next, finish_online_parent,
    flush_online_checked_batch, handle_direct_event, next_fast_fallback, online_p_holds,
};
use super::reduced::{can_reduced_delta_next, compute_reduction_env_slots, next_fast_reduced};
use super::view_plan::build_view_plan;
use super::{
    Action, ConfiguredProvider, Diagnostic, Emit, ExactKey, Result, State, evaluation,
    native_error, require_uncaptured, unsupported,
};

impl<'m, 'p> ConfiguredProvider<'m, '_, 'p, '_, '_> {
    pub(super) fn next_name(&self) -> &'p str {
        match &self.model.behavior.selected {
            BehaviorSelection::InitNext { .. } => {
                self.model.executable().evaluator_name(self.next_owner)
            }
            BehaviorSelection::Specification(_) | BehaviorSelection::None => "Action",
        }
    }

    pub(super) fn next_invocation(&self) -> Invocation<'_, '_, '_> {
        Invocation::Expression {
            name: self.next_name(),
            expression: &self.next,
        }
    }

    pub(super) fn next_failure(&self, failure: relation::Failure<'_>) -> ProviderError<Diagnostic> {
        let action = self.action(failure.action);
        evaluation(
            Location::Source {
                module: action.module.to_string(),
                span: failure.error.span,
            },
            *failure.error,
        )
    }

    pub(super) fn prepare_reduction(
        &self,
        evaluator: &mut Evaluator<'_>,
        emit: &mut Emit<'_>,
    ) -> Result<()> {
        if self.model.view.is_none() && self.model.symmetry.is_none() {
            return Ok(());
        }
        let slots = self.loader_slots()?;
        let result = self.model.state_reduction(evaluator, &slots);
        evaluator.take_effects().into_iter().for_each(&mut *emit);
        let reduction = result.map_err(|error| self.reduction_failure(error))?;
        if let Some(diagnostic) = reduction.symmetry_diagnostic() {
            emit(diagnostic.to_owned());
        }
        // The identity is fixed by this provider's immutable model and loader.
        // A second search through the same provider still emits its startup effects.
        let _already_prepared = self.reduction.set(reduction);
        let env_slots = compute_reduction_env_slots(self.model, &slots);
        drop(self.reduction_env_slots.set(env_slots));
        let view_plan = (!self.reference_mode)
            .then(|| build_view_plan(self.model))
            .flatten();
        drop(self.view_plan.set(view_plan));
        Ok(())
    }

    pub(crate) fn loader_slots(&self) -> Result<Vec<&'p str>> {
        let Some(order) = self.loader_order else {
            return unsupported(
                "configured state reductions require the native loader slot sequence",
            );
        };
        let executable = self.model.executable();
        let program = executable.program();
        order
            .state_slots()
            .iter()
            .map(|slot| {
                program
                    .lookup(program.root(), &slot.name)
                    .map(|id| executable.evaluator_name(id))
                    .ok_or_else(|| {
                        ProviderError::Unsupported(Diagnostic::Unsupported(format!(
                            "missing loader variable {}",
                            slot.name
                        )))
                    })
            })
            .collect()
    }

    pub(super) fn reduction_failure(&self, error: ReductionError) -> ProviderError<Diagnostic> {
        match error {
            ReductionError::ViewEvaluation(inner) => {
                let selection = self.model.view.as_ref().expect("evaluated VIEW");
                let owner = match &selection.predicate {
                    Predicate::Expression(term) => term.owner,
                    Predicate::Literal(_) => selection.declaration,
                };
                let site = self.site(owner, inner.span);
                if matches!(
                    inner.kind,
                    ErrorKind::Arithmetic(_)
                        | ErrorKind::Value(
                            ValueError::Incompatible { .. }
                                | ValueError::BooleanIntegerOrdering { .. }
                                | ValueError::IntervalKey { .. }
                                | ValueError::ModelTypeMismatch { .. }
                                | ValueError::TypedModelWithConcrete { .. }
                        )
                ) {
                    native_error(
                        NativeErrorKind::ViewEvaluation,
                        Diagnostic::Evaluation { site, error: inner },
                    )
                } else {
                    evaluation(site, *inner)
                }
            }
            ReductionError::SymmetryEvaluation(inner) => evaluation(
                self.site(
                    self.model
                        .symmetry
                        .as_ref()
                        .expect("evaluated SYMMETRY")
                        .declaration,
                    inner.span,
                ),
                *inner,
            ),
            ReductionError::Symmetry(SymmetryError::WorkLimit | SymmetryError::NestingLimit) => {
                ProviderError::Resource(Diagnostic::Binding(error.to_string()))
            }
            // TLC compares the symmetric images of every state it keys.
            ReductionError::Symmetry(SymmetryError::Value(
                error @ (ValueError::Incompatible { .. }
                | ValueError::BooleanIntegerOrdering { .. }
                | ValueError::IntervalKey { .. }
                | ValueError::ModelTypeMismatch { .. }
                | ValueError::TypedModelWithConcrete { .. }),
            )) => ProviderError::Evaluation(Diagnostic::Binding(format!(
                "comparing symmetric images of a state failed: {error}"
            ))),
            other => ProviderError::Unsupported(Diagnostic::Unsupported(other.to_string())),
        }
    }

    pub(super) fn temporal_requirement(&self) -> Option<String> {
        for property in &self.model.properties {
            let name = &property.selected.configured_name.value;
            for check in &property.constituents {
                if matches!(check, PropertyCheck::Temporal(_)) {
                    return Some(format!("temporal property {name}"));
                }
            }
        }
        for part in &self.model.behavior.temporal {
            if let TemporalConjunct::Formula(term) = part {
                return Some(format!(
                    "temporal specification conjunct at {}",
                    self.site(term.owner, term.expression.span)
                ));
            }
            // TLC uses WF/SF to restrict infinite behaviors when checking
            // liveness. Plain finite safety checks explore Next unchanged.
        }
        None
    }

    pub(super) fn scalar_with_eval(
        &self,
        term: &Term<'_, 'p>,
        evaluator: &mut Evaluator<'m>,
        current: &State,
        next: Option<&State>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let result = self.model.test_term(term, evaluator, current, next);
        if !evaluator.effects().is_empty() {
            evaluator.take_effects().into_iter().for_each(emit);
        }
        result.map_err(|error| {
            let site = self.site(term.owner, error.span);
            evaluation(site, error)
        })
    }

    pub(super) fn scalar(
        &self,
        term: &Term<'_, 'p>,
        current: &State,
        next: Option<&State>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let mut evaluator = Evaluator::new(self.native);
        self.scalar_with_eval(term, &mut evaluator, current, next, emit)
    }

    pub(super) fn predicate_with_eval(
        &self,
        predicate: &Predicate<'_, 'p>,
        evaluator: &mut Evaluator<'m>,
        current: &State,
        next: Option<&State>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        match predicate {
            Predicate::Expression(term) => {
                self.scalar_with_eval(term, evaluator, current, next, emit)
            }
            Predicate::Literal(value) => value.as_bool().ok_or_else(|| {
                ProviderError::Unsupported(Diagnostic::Unsupported(
                    "non-Boolean configured predicate".into(),
                ))
            }),
        }
    }

    pub(super) fn predicate(
        &self,
        predicate: &Predicate<'_, 'p>,
        current: &State,
        next: Option<&State>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let mut evaluator = Evaluator::new(self.native);
        self.predicate_with_eval(predicate, &mut evaluator, current, next, emit)
    }

    pub(super) fn selections(
        &self,
        selections: &[Selection<'_, 'p>],
        current: &State,
        next: Option<&State>,
        emit: &mut Emit<'_>,
    ) -> Result<Option<String>> {
        for selection in selections {
            if !self.predicate(&selection.predicate, current, next, emit)? {
                return Ok(Some(selection.configured_name.value.clone()));
            }
        }
        Ok(None)
    }

    // TLC folds constant checks before Init. Leave checks that emit output
    // or raise a runtime error to their usual evaluation phase.
    pub(super) fn is_constant_false(&self, predicate: &Predicate<'_, 'p>) -> Result<bool> {
        let empty = State::new();
        let mut has_effects = false;
        match self.predicate(predicate, &empty, None, &mut |_| has_effects = true) {
            Ok(value) => Ok(!has_effects && !value),
            Err(error @ (ProviderError::Unsupported(_) | ProviderError::Resource(_))) => Err(error),
            Err(_) => Ok(false),
        }
    }

    pub(super) fn preprocess_behavior(&self) -> Result<()> {
        match &self.model.behavior.selected {
            BehaviorSelection::InitNext { init, next } if self.startup_serial_effects.is_none() => {
                if init.level == Level::Constant {
                    return Err(native_error(
                        NativeErrorKind::ConstantInit,
                        Diagnostic::ConstantInitial(init.configured_name.value.clone()),
                    ));
                }
                if next.level == Level::Constant {
                    return Err(native_error(
                        NativeErrorKind::ConstantNext,
                        Diagnostic::ConstantNext(next.configured_name.value.clone()),
                    ));
                }
            }
            BehaviorSelection::Specification(_) => {
                for predicate in &self.model.behavior.initial {
                    if let Predicate::Expression(term) = predicate
                        && self.model.uncaptured_level(term).map_err(|error| {
                            ProviderError::Evaluation(Diagnostic::Binding(error.to_string()))
                        })? == Level::Constant
                        && self.is_constant_false(predicate)?
                    {
                        let expression = self
                            .model
                            .executable()
                            .reference_at(term.owner, term.expression.span)
                            .map_or("FALSE", |id| self.source_name(id));
                        return Err(native_error(
                            NativeErrorKind::TrivialSpecification,
                            Diagnostic::TrivialSpecification(expression.into()),
                        ));
                    }
                }
            }
            BehaviorSelection::InitNext { .. } | BehaviorSelection::None => {}
        }
        Ok(())
    }
}

fn run_fast_next_with_ctx<'m, 'p: 'm, P: super::next_fast::FastProvider<'m, 'p>>(
    run_ctx: &FastNextCtx<'_, P>,
    relation: &Relation<'_>,
    compiled: &relation::CompiledNext<'m, 'p>,
    context: Context<'_, 'm, 'p>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<()> {
    let mut fast_state = FastNextRunState {
        parent_cache: None,
        fp_hi_cache: None,
        scratch: None,
        swap_buf: Vec::new(),
        row_buf_u8: [0_u8; 64],
        row_buf_u32: [0_u32; 64],
        fair_cleared: false,
        active_group: None,
    };
    let result = crate::worker_caches::with(|caches| {
        let mut pack_ptr_cache = caches.pack_ptr_cache.borrow_mut();
        relation.next_compiled_delta_complete(compiled, context, |event| {
            handle_direct_event(run_ctx, event, &mut fast_state, &mut pack_ptr_cache, sink)
        })
    });
    finish_online_parent(
        run_ctx.online,
        run_ctx.p_holds,
        fast_state.fair_cleared,
        &result,
    );
    result
        .map(|_| ())
        .map_err(|failure| run_ctx.provider.map_next_failure(failure))
}

pub(super) fn run_fast_next_hoisted<'m, 'p: 'm, P: super::next_fast::FastProvider<'m, 'p>>(
    run_ctx: &FastNextCtx<'_, P>,
    relation: &Relation<'_>,
    compiled: &relation::CompiledNext<'m, 'p>,
    context: Context<'_, 'm, 'p>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<()> {
    let mut context_opt = Some(context);
    let mut result_opt = None;
    let ran =
        if sink.is_fingerprint_mode() {
            sink.with_split_packed_parent128(&mut |packer_any, parent_id, hashes128, sink| {
                if let Some(ctx_val) = context_opt.take() {
                    let hoisted = packer_any
                        .downcast_ref::<FramePacker>()
                        .map_or(HoistedPackedParent::None, |p| {
                            HoistedPackedParent::Fp128(p, parent_id, hashes128)
                        });
                    let ctx = run_ctx.with_hoisted_packer(hoisted);
                    result_opt = Some(run_fast_next_with_ctx(
                        &ctx, relation, compiled, ctx_val, sink,
                    ));
                }
            })
        } else {
            sink.with_split_packed_parent(
                &mut |packer_any, parent_id, parent_hash, slot_hashes, sink| {
                    if let Some(ctx_val) = context_opt.take() {
                        let hoisted = packer_any
                            .downcast_ref::<FramePacker>()
                            .map_or(HoistedPackedParent::None, |p| {
                                HoistedPackedParent::Exact(p, parent_id, parent_hash, slot_hashes)
                            });
                        let ctx = run_ctx.with_hoisted_packer(hoisted);
                        result_opt = Some(run_fast_next_with_ctx(
                            &ctx, relation, compiled, ctx_val, sink,
                        ));
                    }
                },
            )
        };
    if ran {
        result_opt.unwrap_or(Ok(()))
    } else if let Some(ctx_val) = context_opt.take() {
        run_fast_next_with_ctx(run_ctx, relation, compiled, ctx_val, sink)
    } else {
        Ok(())
    }
}

impl TransitionProvider for ConfiguredProvider<'_, '_, '_, '_, '_> {
    type State = State;
    type Key = ExactKey;
    type Action = Action;
    type Effect = String;
    type Error = Diagnostic;
    type Property = String;

    fn preprocess(&self, emit: &mut Emit<'_>) -> Result<Preprocess<Self::Property>> {
        if !self.temporal_compiled
            && let Some(requirement) = self.temporal_requirement()
        {
            return unsupported(requirement);
        }
        let mut evaluator = Evaluator::new(self.native);
        let checked = self.model.check_constants(&mut evaluator);
        evaluator.take_effects().into_iter().for_each(&mut *emit);
        if let Err(error) = checked {
            return match error.kind {
                ConstantCheckErrorKind::FalseAssumption => Err(native_error(
                    NativeErrorKind::FalseAssumption,
                    Diagnostic::FalseAssumption(error.site),
                )),
                ConstantCheckErrorKind::PropertyViolation { name } => {
                    Ok(Preprocess::ConstantProperty(name))
                }
                ConstantCheckErrorKind::Evaluation(eval) => Err(evaluation(error.site, *eval)),
                other => unsupported(format!("{other:?}")),
            };
        }

        self.preprocess_behavior()?;
        for selection in &self.model.invariants {
            if selection.level == Level::Constant && self.is_constant_false(&selection.predicate)? {
                return Ok(Preprocess::ConstantInvariant(
                    selection.configured_name.value.clone(),
                ));
            }
        }
        for constraint in self
            .model
            .constraints
            .iter()
            .chain(&self.model.action_constraints)
        {
            if constraint.level == Level::Constant
                && self.is_constant_false(&constraint.predicate)?
            {
                return Err(native_error(
                    NativeErrorKind::FalseConstraint,
                    Diagnostic::FalseConstraint(constraint.configured_name.value.clone()),
                ));
            }
        }
        self.prepare_reduction(&mut evaluator, emit)?;
        Ok(Preprocess::Search)
    }

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<()> {
        const INIT_WORK_LIMIT: usize = 50_000_000;
        if matches!(self.model.behavior.selected, BehaviorSelection::None) {
            return Ok(());
        }
        for predicate in &self.model.behavior.initial {
            require_uncaptured(predicate)?;
        }
        let empty = State::new();
        let owner = match &self.model.behavior.initial[0] {
            Predicate::Expression(term) => term.owner,
            Predicate::Literal(_) => self.next_owner,
        };
        let relation = Relation::new(self.native).with_work_limit(INIT_WORK_LIMIT);
        let result = relation.init(
            Invocation::Expression {
                name: "Init",
                expression: &self.initial,
            },
            Context::new(self.model.environment(), &empty),
            |event| match event {
                Event::Candidate(candidate) => emit(Generation::Candidate(candidate.state.clone())),
                Event::Effect(effect) => emit(Generation::Effect(self.effect(effect, owner))),
            },
        );
        result.map(|_| ()).map_err(|failure| {
            let site = self.site(owner, failure.error.span);
            evaluation(site, *failure.error)
        })
    }

    fn next(&self, state: &State, emit: &mut NextCallback<'_, Self>) -> Result<()> {
        require_uncaptured(&self.model.behavior.next.action)?;
        let empty = State::new();
        let relation = Relation::new(self.native);
        let context = Context::new(self.model.environment(), state).with_next(&empty);
        let compiled = self.get_compiled_next();
        let result = if let Some((compiled, actions)) = compiled {
            relation.next_compiled(compiled, context, |event| match event {
                Event::Candidate(candidate) => {
                    let action = actions
                        .get(candidate.action.ordinal)
                        .and_then(Option::as_ref)
                        .cloned()
                        .unwrap_or_else(|| self.action(candidate.action));
                    emit(Generation::Candidate(Transition {
                        target: candidate.state.clone(),
                        action,
                    }))
                }
                Event::Effect(effect) => {
                    emit(Generation::Effect(self.effect(effect, self.next_owner)))
                }
            })
        } else {
            relation.next(self.next_invocation(), context, |event| match event {
                Event::Candidate(candidate) => emit(Generation::Candidate(Transition {
                    target: candidate.state.clone(),
                    action: self.action(candidate.action),
                })),
                Event::Effect(effect) => {
                    emit(Generation::Effect(self.effect(effect, self.next_owner)))
                }
            })
        };
        result
            .map(|_| ())
            .map_err(|failure| self.next_failure(failure))
    }

    fn next_fast(
        &self,
        state: &State,
        sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> Result<()> {
        let Some((compiled, actions)) = can_fast_next(self, state)
            .then(|| self.get_compiled_next())
            .flatten()
        else {
            if can_reduced_delta_next(self, state)
                && let Some((compiled, actions)) = self.get_compiled_next()
                && let Some(parent_slots) = state.compact_slots()
            {
                return next_fast_reduced(self, compiled, actions, state, parent_slots, sink);
            }
            return next_fast_fallback(self, state, sink);
        };
        let Some(parent_slots) = state.compact_slots() else {
            return next_fast_fallback(self, state, sink);
        };
        require_uncaptured(&self.model.behavior.next.action)?;
        let empty = State::new();
        let relation = Relation::new(self.native);
        let mut row_u8_buf = [0_u8; FAMILY_PRIOR_U8_CAP];
        let mut row_u16_buf = [0_u16; FAMILY_PRIOR_U8_CAP];
        let packed_row = sink
            .copy_parent_row_u8(&mut row_u8_buf)
            .filter(|&(_, width)| width <= FAMILY_PRIOR_U8_CAP)
            .map(|(packer_id, width)| (packer_id, &row_u8_buf[..width]));
        let mut context = Context::new(self.model.environment(), state).with_next(&empty);
        if let Some((packer_id, row)) = packed_row {
            context = context.with_packed_row(packer_id, row);
        } else if let Some((packer_id, width)) = sink
            .copy_parent_row_u16(&mut row_u16_buf)
            .filter(|&(_, width)| width <= FAMILY_PRIOR_U8_CAP)
        {
            context = context.with_packed_row_u16(packer_id, &row_u16_buf[..width]);
        }
        let online = self.online_edgeless.get();
        let p_holds = online_p_holds(online, parent_slots);
        let run_ctx = FastNextCtx {
            provider: self,
            actions,
            state,
            parent_slots,
            packed_row,
            hoisted_packer: HoistedPackedParent::None,
            needs_prior_action: sink.needs_prior_action(),
            online,
            search_epoch: self.search_epoch.load(std::sync::atomic::Ordering::Relaxed),
            p_holds,
            constraint_read_mask: if self.model.constraints.is_empty() {
                0
            } else {
                self.constraint_plan.all_read_mask.unwrap_or(u64::MAX)
            },
        };
        run_fast_next_hoisted(&run_ctx, &relation, compiled, context, sink)
    }

    fn finish_worker_chunk(&self) {
        if let Some(o) = self.online_edgeless.get() {
            flush_online_checked_batch(o);
        }
    }

    fn start_worker_layer(&self) {
        self.reduced_l2.refresh_worker();
        self.tl_cons_l2.refresh_worker();
    }

    fn finish_worker_layer(&self) {
        self.reduced_l2.flush_worker();
        self.tl_cons_l2.flush_worker();
    }

    fn on_layer_barrier(&self) {
        self.reduced_l2.publish_layer();
        self.tl_cons_l2.publish_layer();
    }

    fn validate_state(&self, state: &State, _: &mut Emit<'_>) -> Result<()> {
        if state.is_complete_for(self.model.environment()) {
            return Ok(());
        }
        let missing = self
            .model
            .variables()
            .filter(|variable| {
                !state.contains_key(self.model.executable().evaluator_name(variable.id))
            })
            .map(|variable| self.source_name(variable.id).to_owned())
            .collect::<Vec<_>>();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(native_error(
                NativeErrorKind::IncompleteState,
                Diagnostic::IncompleteState(missing),
            ))
        }
    }

    fn visited_key(&self, state: &State, emit: &mut Emit<'_>) -> Result<ExactKey> {
        if self.model.view.is_some() || self.model.symmetry.is_some() {
            return self.reduced_visited_key(state, emit);
        }
        if state.is_complete_for(self.model.environment()) {
            return Ok(ExactKey::from_frame(state.clone()));
        }
        self.model
            .variables()
            .map(|variable| {
                let name = self.model.executable().evaluator_name(variable.id);
                state
                    .get(name)
                    .map(diodor_values::Value::key)
                    .ok_or_else(|| {
                        native_error(
                            NativeErrorKind::IncompleteState,
                            Diagnostic::IncompleteState(vec![name.to_owned()]),
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()
            .map(|values| ExactKey::from_reduced(StateKey::State(values)))
    }

    fn direct_state_hash(&self, state: &State) -> Option<u64> {
        if self.model.view.is_some() || self.model.symmetry.is_some() {
            return None;
        }
        if !state.is_complete_for(self.model.environment()) {
            return None;
        }
        Some(hash_compact_slots(state.compact_slots()?))
    }

    fn direct_states_equal(&self, left: &State, right: &State) -> bool {
        if left.shares_slots(right) {
            return true;
        }
        let (Some(sa), Some(sb)) = (left.compact_slots(), right.compact_slots()) else {
            return false;
        };
        if sa.len() != sb.len() {
            return false;
        }
        sa.iter().zip(sb.iter()).all(|(va, vb)| match (va, vb) {
            (Some(x), Some(y)) => diodor_values::equal_value(x, y),
            (None, None) => true,
            _ => false,
        })
    }

    fn direct_fingerprint128(&self, state: &State) -> Option<u128> {
        if self.model.view.is_some() || self.model.symmetry.is_some() {
            return None;
        }
        if !state.is_complete_for(self.model.environment()) {
            return None;
        }
        Some(hash_compact_slots_128(state.compact_slots()?))
    }

    fn key_fingerprint128(&self, key: &ExactKey) -> u128 {
        match key {
            ExactKey::Frame { frame, .. } => frame
                .compact_slots()
                .map_or_else(|| hash_key_dual128(key), hash_compact_slots_128),
            ExactKey::ViewValue { .. } | ExactKey::Reduced { .. } => hash_key_dual128(key),
        }
    }

    fn has_pure_invariants(&self) -> bool {
        !self.reference_mode && self.invariant_plan.all_read_mask.is_some()
    }

    fn invariant_read_mask(&self) -> Option<u64> {
        (!self.reference_mode)
            .then_some(self.invariant_plan.all_read_mask)
            .flatten()
    }

    fn prove_packed_u8_invariant(
        &self,
        packer_any: &dyn std::any::Any,
        row_u8: &[u8],
        dirty_mask: u64,
    ) -> bool {
        if self.reference_mode || dirty_mask == u64::MAX {
            return false;
        }
        let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
            return false;
        };
        let packer_id = self
            .invariant_plan
            .matches_packer(packer.id())
            .then(|| packer.id());
        let get = |slot: usize| {
            row_u8
                .get(slot)
                .and_then(|&id| packer.slot_value_u8(slot, id))
        };
        if let Some(mut affected) = self.invariant_plan.affected_checks_mask(dirty_mask) {
            while affected != 0 {
                let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
                affected &= affected - 1;
                let check = &self.invariant_plan.checks[idx];
                if !prove_single_packed_check(check, row_u8, get, self.native, packer_id) {
                    return false;
                }
            }
            return true;
        }
        for check in &self.invariant_plan.checks {
            let Some(mask) = check.read_mask else {
                return false;
            };
            if (mask & dirty_mask) == 0 {
                continue;
            }
            if !prove_single_packed_check(check, row_u8, get, self.native, packer_id) {
                return false;
            }
        }
        true
    }

    fn prove_packed_u32_invariant(
        &self,
        packer_any: &dyn std::any::Any,
        row_u32: &[u32],
        dirty_mask: u64,
    ) -> bool {
        if self.reference_mode || dirty_mask == u64::MAX {
            return false;
        }
        let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
            return false;
        };
        let packer_ok = self.invariant_plan.matches_packer(packer.id());
        let get = |slot: usize| {
            row_u32
                .get(slot)
                .and_then(|&id| packer.slot_value(slot, id))
        };
        if let Some(mut affected) = self.invariant_plan.affected_checks_mask(dirty_mask) {
            while affected != 0 {
                let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
                affected &= affected - 1;
                let check = &self.invariant_plan.checks[idx];
                if !prove_single_packed_u32_check(check, row_u32, get, self.native, packer_ok) {
                    return false;
                }
            }
            return true;
        }
        for check in &self.invariant_plan.checks {
            let Some(mask) = check.read_mask else {
                return false;
            };
            if (mask & dirty_mask) == 0 {
                continue;
            }
            if !prove_single_packed_u32_check(check, row_u32, get, self.native, packer_ok) {
                return false;
            }
        }
        true
    }

    fn record_packed_u8_invariant_ok(
        &self,
        packer_any: &dyn std::any::Any,
        row_u8: &[u8],
        dirty_mask: u64,
    ) {
        if dirty_mask == u64::MAX {
            return;
        }
        let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
            return;
        };
        if !self.invariant_plan.matches_packer(packer.id()) {
            return;
        }
        if let Some(mut affected) = self.invariant_plan.affected_checks_mask(dirty_mask) {
            while affected != 0 {
                let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
                affected &= affected - 1;
                self.invariant_plan.checks[idx].mark_packed_u8_ok(row_u8);
            }
            return;
        }
        for check in &self.invariant_plan.checks {
            if check.read_mask.is_some_and(|m| (m & dirty_mask) != 0) {
                check.mark_packed_u8_ok(row_u8);
            }
        }
    }

    fn state_constraint(&self, state: &State, emit: &mut Emit<'_>) -> Result<bool> {
        if self.model.constraints.is_empty() {
            return Ok(true);
        }
        if !self.reference_mode && !self.constraint_plan.checks.is_empty() {
            return eval_planned_state_constraints(self, state, emit);
        }
        Ok(self
            .selections(&self.model.constraints, state, None, emit)?
            .is_none())
    }

    fn action_constraint(
        &self,
        from: &State,
        edge: &Transition<State, Action>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        Ok(self
            .selections(
                &self.model.action_constraints,
                from,
                Some(&edge.target),
                emit,
            )?
            .is_none())
    }

    fn invariant(&self, state: &State, emit: &mut Emit<'_>) -> Result<Option<String>> {
        if let Some(name) = self.selections(&self.model.invariants, state, None, emit)? {
            return Ok(Some(name));
        }
        for property in &self.model.properties {
            for check in &property.constituents {
                if let PropertyCheck::Invariant(term) = check
                    && !self.scalar(term, state, None, emit)?
                {
                    return Ok(Some(
                        crate::invariant_plan::property_invariant_name(self.model, property, term)
                            .into_owned(),
                    ));
                }
            }
        }
        Ok(None)
    }

    fn invariant_from_parent(
        &self,
        parent: &State,
        state: &State,
        emit: &mut Emit<'_>,
    ) -> Result<Option<String>> {
        if self.reference_mode || !self.invariant_plan.has_skippable {
            return self.invariant(state, emit);
        }
        let (Some(parent_slots), Some(state_slots)) =
            (parent.compact_slots(), state.compact_slots())
        else {
            return self.invariant(state, emit);
        };
        if parent_slots.len() != state_slots.len() || state_slots.len() > 64 {
            return self.invariant(state, emit);
        }
        let changed_mask = compute_changed_mask(parent_slots, state_slots, state.dirty_mask());
        let mut evaluator = None;
        for check in &self.invariant_plan.checks {
            if let Some(mask) = check.read_mask
                && (mask & changed_mask) == 0
            {
                continue;
            }
            if let Some(spec) = &check.cache
                && crate::invariant_plan::lookup_invariant_cache(spec, state_slots)
            {
                continue;
            }
            let (holds, had_effects) = eval_planned_check(
                self,
                check,
                state,
                Some(parent_slots),
                state_slots,
                &mut evaluator,
                emit,
            )?;
            if !holds {
                return Ok(Some(check.name.clone().into_owned()));
            }
            if !had_effects && let Some(spec) = &check.cache {
                crate::invariant_plan::store_invariant_cache(spec, state_slots);
            }
        }
        Ok(None)
    }

    fn initial_property(&self, state: &State, emit: &mut Emit<'_>) -> Result<Option<String>> {
        for property in &self.model.properties {
            for check in &property.constituents {
                if let PropertyCheck::Initial(predicate) = check
                    && !self.predicate(predicate, state, None, emit)?
                {
                    return Ok(Some(property.selected.configured_name.value.clone()));
                }
            }
        }
        Ok(None)
    }

    fn action_property(
        &self,
        from: &State,
        edge: &Transition<State, Action>,
        emit: &mut Emit<'_>,
    ) -> Result<Option<String>> {
        if self.action_properties.is_empty() {
            return Ok(None);
        }
        let env = self.model.environment();
        let complete = from.is_complete_for(env) && edge.target.is_complete_for(env);
        let cache_key = self.action_prop_cache_key(from, &edge.target, complete);
        let parent_memo_epoch =
            match self.probe_action_prop_parent(from, &edge.target, complete, cache_key) {
                Some(Ok(())) => return Ok(None),
                Some(Err(epoch)) => Some(epoch),
                None => None,
            };
        let mut had_effects = false;
        let mut tracking_emit = |effect: String| {
            had_effects = true;
            emit(effect);
        };
        if let Some(name) = self.eval_action_properties(
            from,
            &edge.target,
            complete,
            parent_memo_epoch,
            &mut tracking_emit,
        )? {
            return Ok(Some(name));
        }
        if !had_effects && let Some((plan_id, from_slots, _, target_hash)) = cache_key {
            super::action_prop::store_action_prop_ok(
                plan_id,
                from,
                from_slots,
                &edge.target,
                target_hash,
            );
        }
        Ok(None)
    }
}

type ActionPropCacheKey<'a> = (
    u64,
    &'a [Option<diodor_values::Value>],
    &'a [Option<diodor_values::Value>],
    u64,
);

impl ConfiguredProvider<'_, '_, '_, '_, '_> {
    fn action_prop_cache_key<'a>(
        &self,
        from: &'a State,
        target: &'a State,
        complete: bool,
    ) -> Option<ActionPropCacheKey<'a>> {
        if !complete
            || self.reference_mode
            || diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::Check
        {
            return None;
        }
        let from_slots = from.compact_slots()?;
        let next_slots = target.compact_slots()?;
        Some((
            self.action_properties[0].plan_id,
            from_slots,
            next_slots,
            hash_compact_slots(next_slots),
        ))
    }

    fn probe_action_prop_parent(
        &self,
        from: &State,
        target: &State,
        complete: bool,
        cache_key: Option<ActionPropCacheKey<'_>>,
    ) -> Option<std::result::Result<(), u64>> {
        if let Some((plan_id, from_slots, next_slots, target_hash)) = cache_key {
            return Some(super::action_prop::probe_action_prop_ok(
                plan_id,
                from,
                from_slots,
                target,
                next_slots,
                target_hash,
            ));
        }
        (complete && !self.reference_mode)
            .then(|| from.compact_slots())
            .flatten()
            .map(|from_slots| {
                Err(super::action_prop::sync_action_prop_parent_epoch(
                    self.action_properties[0].plan_id,
                    from,
                    from_slots,
                ))
            })
    }
    fn eval_action_properties(
        &self,
        from: &State,
        target: &State,
        complete: bool,
        parent_memo_epoch: Option<u64>,
        emit: &mut Emit<'_>,
    ) -> Result<Option<String>> {
        let stutter_info = complete
            .then(|| self.action_property_stutter_info(from, target))
            .flatten();
        let mut evaluator = None;
        diodor_eval::vm::with_action_prop_memo_epochs(parent_memo_epoch, || {
            for planned in &self.action_properties {
                if !self.action_property_holds(
                    planned,
                    from,
                    target,
                    stutter_info,
                    &mut evaluator,
                    emit,
                )? {
                    return Ok(Some(planned.name.to_owned()));
                }
            }
            Ok(None)
        })
    }
    fn action_property_stutter_info(&self, from: &State, target: &State) -> Option<(bool, u64)> {
        if from.shares_slots(target) {
            return Some((true, 0));
        }
        let (from_slots, next_slots) = (from.compact_slots()?, target.compact_slots()?);
        if from_slots.len() != next_slots.len() || from_slots.len() > 64 {
            return None;
        }
        let changed = if let Some(interesting) = self.action_property_subscript_mask {
            compute_changed_mask_for(from_slots, next_slots, target.dirty_mask(), interesting)
        } else {
            compute_changed_mask(from_slots, next_slots, target.dirty_mask())
        };
        Some((false, changed))
    }

    pub(super) fn effect(&self, effect: relation::Effect<'_>, owner: DeclarationId) -> String {
        match effect {
            relation::Effect::Output(output) => output.into(),
            relation::Effect::UnchangedConflict { span, .. } => {
                format!("{effect} {}", self.site(owner, span))
            }
        }
    }
}

#[inline]
fn prove_guarded_packed_u32_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u32: &[u32],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: diodor_values::Native<'_>,
    packer_ok: bool,
) -> bool {
    let crate::invariant_plan::CheckKind::GuardedExpr {
        guard,
        guard_false_u8,
        consequent_fast,
        consequent_vm,
        consequent_cache,
        ..
    } = &check.kind
    else {
        return false;
    };
    if packer_ok
        && guard_false_u8
            .as_ref()
            .is_some_and(|cache| cache.is_set_u32(row_u32))
    {
        return true;
    }
    match guard.eval_fast_by(get, native) {
        Some(false) => {
            if packer_ok && let Some(cache) = guard_false_u8 {
                cache.mark_u32(row_u32);
            }
            true
        }
        Some(true) => {
            if packer_ok && check.is_packed_u32_ok(row_u32) {
                return true;
            }
            let ok = consequent_fast
                .as_ref()
                .is_some_and(|f| f.eval_proved_by(get, native))
                || consequent_vm
                    .as_ref()
                    .is_some_and(|prog| prove_vm_by(prog, get, native))
                || consequent_cache.as_ref().is_some_and(|spec| {
                    crate::invariant_plan::lookup_invariant_cache_by(spec, get)
                });
            if ok && packer_ok {
                check.mark_packed_u32_ok(row_u32);
            }
            ok
        }
        None => false,
    }
}

#[inline]
pub(super) fn prove_single_packed_u32_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u32: &[u32],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: diodor_values::Native<'_>,
    packer_ok: bool,
) -> bool {
    if matches!(
        check.kind,
        crate::invariant_plan::CheckKind::GuardedExpr { .. }
    ) {
        return prove_guarded_packed_u32_check(check, row_u32, get, native, packer_ok);
    }
    if packer_ok && check.is_packed_u32_ok(row_u32) {
        return true;
    }
    let proved = match &check.kind {
        crate::invariant_plan::CheckKind::Expr { fast: Some(f), .. } => {
            f.eval_proved_by(get, native)
        }
        crate::invariant_plan::CheckKind::Expr { vm: Some(prog), .. } => {
            prove_vm_by(prog, get, native)
        }
        _ => check
            .cache
            .as_ref()
            .is_some_and(|spec| crate::invariant_plan::lookup_invariant_cache_by(spec, get)),
    };
    if proved && packer_ok {
        check.mark_packed_u32_ok(row_u32);
    }
    proved
}

pub(super) const fn expression<'a, 'p>(
    predicate: &'a Predicate<'_, 'p>,
    span: Span,
) -> Cow<'a, Expr<'p>> {
    match predicate {
        Predicate::Expression(term) => Cow::Borrowed(term.expression),
        Predicate::Literal(value) => Cow::Owned(Expr {
            kind: ExprKind::Boolean(value.as_bool().expect("bound behavior must be Boolean")),
            span,
        }),
    }
}

pub(super) fn build_initial_expr<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    span: Span,
) -> Cow<'m, Expr<'p>> {
    if let [predicate] = model.behavior.initial.as_slice() {
        return expression(predicate, span);
    }
    Cow::Owned(Expr {
        span,
        kind: ExprKind::Junction {
            kind: OperatorKind::And,
            items: model
                .behavior
                .initial
                .iter()
                .map(|predicate| {
                    let operand = expression(predicate, span).into_owned();
                    JunctionItem {
                        marker: Operator {
                            text: "/\\",
                            kind: OperatorKind::And,
                            span: operand.span,
                        },
                        operand,
                    }
                })
                .collect(),
        },
    })
}
