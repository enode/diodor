//! Shape-inferred sub-slot state flattening for safety-only BFS.
//!
//! Flattens constant-domain 1D and 2D finite function state
//! variables into individual physical slots in a rewritten `Environment`,
//! allowing every existing fast path (`FramePacker`, `PackedRows::U8`, `Fp128`,
//! `CompiledNext`, `GuardDispatchCache`, `PackedVerdictCache`, Tier 2 VM) to
//! operate directly on flat scalar/sequence slots without boxing intermediate
//! function maps. Logical `ValueFrame`s are reconstructed on demand only for
//! witness traces, error traces, or observers inspecting raw states.

pub(crate) mod packed_direct;
mod plan;
mod rewrite;
mod rewrite_expr;
mod rewrite_next;
pub(super) mod sym_prune;
#[cfg(test)]
#[cfg(feature = "cli")]
mod tests;

use std::io;
use std::sync::{Arc, OnceLock};

use diodor_eval::relation::{self, Event, Invocation, Relation};
use diodor_eval::{Context, Environment, Evaluator, OperatorClosure};
use diodor_model::{BehaviorSelection, DeclarationId, Location, PropertyCheck, ReductionError};
use diodor_search::{
    Edge, ErrorTrace, Generation, Graph, InitCallback, NativeErrorKind, NextCallback, Node,
    Observer, Outcome, Preprocess, ProviderError, TraceStep, Transition, TransitionProvider,
    Witness,
};
use diodor_syntax::{Expr, Span};
use diodor_values::{Native, SymmetryGroup, Value};

use crate::invariant_fast::FastInvCheck;
use crate::invariant_plan::{CheckKind, InvariantPlan};
use crate::packed::FramePacker;

use super::caches::{
    FAMILY_PRIOR_U8_CAP, hash_compact_slots, hash_compact_slots_128, hash_key_dual128,
};
use super::invariants::{
    compute_changed_mask, eval_expr_with_vm, eval_guarded_check, prove_single_packed_check,
};
use super::next_fast::{FastNextCtx, FastProvider, HoistedPackedParent};
use super::reduced::{
    ReducedFastProvider, SymmetryFp128Parent, lookup_reduced_key_cache, next_fast_reduced,
    next_fast_reduced_pruned, store_reduced_key_cache,
};
use super::transition::{prove_single_packed_u32_check, run_fast_next_hoisted};
use super::{
    Action, ActionPool, CheckReport, ConfiguredProvider, Diagnostic, Emit, ExactKey, Result, State,
    VisitedMode, evaluation, native_error, require_uncaptured,
};

use plan::{
    CandidateVar, FlattenPlan, OrigVarMapping, build_plan, filter_candidates_for_symmetry,
    infer_candidates, probe_init_states,
};
use rewrite::{RewriteError, RewrittenModel, rewrite_model};

/// Whether sub-slot state flattening is enabled (`DIODOR_FLATTEN` != `0`/`off`/`false`).
pub(super) fn flatten_enabled() -> bool {
    !matches!(
        std::env::var("DIODOR_FLATTEN").ok().as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Attempt to run safety BFS using shape-inferred sub-slot state flattening.
/// Returns `None` if gated off, no variable qualifies, or rewriting bails out.
pub(super) fn try_check_flattened<'m, 'c, 'p, 'ast, 'src>(
    provider: &ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    options: diodor_search::Options,
    retain_edges: bool,
    retain_states: bool,
    observer: &mut impl Observer<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>,
) -> Option<CheckReport<'m, 'c, 'p, 'ast, 'src>> {
    if !is_flatten_eligible(provider, retain_edges, retain_states) {
        return None;
    }
    let base_sym = match probe_symmetry_group(provider) {
        SymmetryProbe::None => None,
        SymmetryProbe::Group(group) => Some(*group),
        SymmetryProbe::Fallback => return None,
    };
    let init_states = probe_init_states(
        provider.initial.as_ref(),
        provider.model.environment(),
        provider.native,
    )?;
    let mut candidates =
        infer_candidates(&init_states, provider.model.environment(), provider.native);
    if let Some(group) = &base_sym {
        filter_candidates_for_symmetry(&mut candidates, group);
    }
    filter_candidates_for_action_props(&mut candidates, provider);
    while !candidates.is_empty() {
        let plan = build_plan(provider.model, &candidates)?;
        let flat_symmetry = match &base_sym {
            Some(group) => Some(plan.build_flat_symmetry(group)?),
            None => None,
        };
        let flat_action_props = build_flat_action_props(provider, &plan)?;
        let checks_sym_invariant = base_sym
            .as_ref()
            .is_some_and(|g| sym_prune::model_checks_are_sym_invariant(provider.model, g));
        let rewrite_sym = checks_sym_invariant.then_some(base_sym.as_ref()).flatten();
        match rewrite_model(provider, &plan, rewrite_sym) {
            Ok(rewritten) => {
                return run_flattened_search(
                    provider,
                    &plan,
                    &rewritten,
                    (&init_states, flat_symmetry, flat_action_props),
                    options,
                    observer,
                );
            }
            Err(RewriteError::DisqualifyVar(orig_slot)) => {
                downgrade_or_remove_candidate(&mut candidates, orig_slot);
            }
            Err(RewriteError::Abort) => return None,
        }
    }
    None
}

fn flatten_properties_eligible(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> bool {
    let model = provider.model;
    if model.properties.is_empty() {
        return !provider.has_action_properties();
    }
    let only_action_props = model.properties.iter().all(|prop| {
        prop.constituents
            .iter()
            .all(|c| matches!(c, PropertyCheck::Action(_)))
    });
    only_action_props
        && !provider.action_properties.is_empty()
        && provider.action_properties.iter().all(|ap| {
            ap.pure_stutter_mask.is_some()
                && ap
                    .fast_action
                    .as_ref()
                    .is_some_and(fast_inv_supports_direct_remap)
        })
}

fn is_flatten_eligible(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    retain_edges: bool,
    retain_states: bool,
) -> bool {
    let model = provider.model;
    flatten_enabled()
        && !provider.reference_mode
        && !retain_edges
        && !retain_states
        && !provider.requires_serial_evaluation()
        && model.view.is_none()
        && model.action_constraints.is_empty()
        && flatten_properties_eligible(provider)
        && !provider.temporal_compiled
        && provider.temporal_requirement().is_none()
        && provider.online_edgeless.get().is_none()
        && !matches!(model.behavior.selected, BehaviorSelection::None)
        && model.variables().count() > 0
}

enum SymmetryProbe {
    None,
    Group(Box<SymmetryGroup>),
    Fallback,
}

/// Silently evaluate `SYMMETRY` if configured.
fn probe_symmetry_group(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> SymmetryProbe {
    if provider.model.symmetry.is_none() {
        return SymmetryProbe::None;
    }
    let Ok(slots) = provider.loader_slots() else {
        return SymmetryProbe::Fallback;
    };
    let mut evaluator = Evaluator::new(provider.native);
    let Ok(reduction) = provider.model.state_reduction(&mut evaluator, &slots) else {
        return SymmetryProbe::Fallback;
    };
    if !evaluator.take_effects().is_empty() {
        return SymmetryProbe::Fallback;
    }
    let Some(group) = reduction.symmetry() else {
        return SymmetryProbe::Fallback;
    };
    let dummy_specs = vec![diodor_values::FlatSlotSpec::Fixed; 1];
    match group.with_flat_slots(&dummy_specs) {
        Some(cloned) => SymmetryProbe::Group(Box::new(cloned)),
        None => SymmetryProbe::Fallback,
    }
}

const fn fast_inv_supports_direct_remap(check: &FastInvCheck) -> bool {
    matches!(
        check,
        FastInvCheck::SlotEqConst { .. }
            | FastInvCheck::SlotEqSlot { .. }
            | FastInvCheck::SlotIntLeSlot { .. }
            | FastInvCheck::SlotFieldEqConst { .. }
            | FastInvCheck::SlotIsBool { .. }
            | FastInvCheck::SlotInIntRange { .. }
            | FastInvCheck::SlotInConstSet { .. }
    )
}

fn fast_inv_orig_mask(check: &FastInvCheck) -> Option<u64> {
    let bit = |slot: usize| (slot < 64).then(|| 1_u64 << slot);
    match check {
        FastInvCheck::SlotEqConst { slot, .. }
        | FastInvCheck::SlotFieldEqConst { slot, .. }
        | FastInvCheck::SlotIsBool { slot }
        | FastInvCheck::SlotInIntRange { slot, .. }
        | FastInvCheck::SlotInConstSet { slot, .. } => bit(*slot),
        FastInvCheck::SlotEqSlot { left, right } | FastInvCheck::SlotIntLeSlot { left, right } => {
            Some(bit(*left)? | bit(*right)?)
        }
        _ => None,
    }
}

fn filter_candidates_for_action_props(
    candidates: &mut Vec<CandidateVar>,
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
) {
    let mut blocked_mask = 0_u64;
    for ap in &provider.action_properties {
        if let Some(m) = ap.pure_stutter_mask {
            blocked_mask |= m;
        }
        if let Some(m) = ap.fast_action.as_ref().and_then(fast_inv_orig_mask) {
            blocked_mask |= m;
        }
    }
    if blocked_mask != 0 {
        candidates.retain(|c| c.orig_slot >= 64 || (blocked_mask & (1_u64 << c.orig_slot)) == 0);
    }
}

struct FlatActionProp {
    pure_stutter_mask: u64,
    fast_action: FastInvCheck,
}

fn remap_direct_slot(plan: &FlattenPlan, orig_slot: usize) -> Option<usize> {
    match plan.orig_to_phys.get(orig_slot)? {
        OrigVarMapping::Direct { phys_slot } => Some(*phys_slot),
        _ => None,
    }
}

fn remap_direct_mask(plan: &FlattenPlan, orig_mask: u64) -> Option<u64> {
    let mut phys_mask = 0_u64;
    let mut bits = orig_mask;
    while bits != 0 {
        let orig_slot = usize::try_from(bits.trailing_zeros()).ok()?;
        bits &= bits - 1;
        let phys_slot = remap_direct_slot(plan, orig_slot)?;
        if phys_slot >= 64 {
            return None;
        }
        phys_mask |= 1_u64 << phys_slot;
    }
    Some(phys_mask)
}

fn remap_direct_fast_inv(plan: &FlattenPlan, check: &FastInvCheck) -> Option<FastInvCheck> {
    Some(match check {
        FastInvCheck::SlotEqConst { slot, value } => FastInvCheck::SlotEqConst {
            slot: remap_direct_slot(plan, *slot)?,
            value: value.clone(),
        },
        FastInvCheck::SlotEqSlot { left, right } => FastInvCheck::SlotEqSlot {
            left: remap_direct_slot(plan, *left)?,
            right: remap_direct_slot(plan, *right)?,
        },
        FastInvCheck::SlotIntLeSlot { left, right } => FastInvCheck::SlotIntLeSlot {
            left: remap_direct_slot(plan, *left)?,
            right: remap_direct_slot(plan, *right)?,
        },
        FastInvCheck::SlotFieldEqConst { slot, field, value } => FastInvCheck::SlotFieldEqConst {
            slot: remap_direct_slot(plan, *slot)?,
            field: Arc::clone(field),
            value: value.clone(),
        },
        FastInvCheck::SlotIsBool { slot } => FastInvCheck::SlotIsBool {
            slot: remap_direct_slot(plan, *slot)?,
        },
        FastInvCheck::SlotInIntRange { slot, lo, hi } => FastInvCheck::SlotInIntRange {
            slot: remap_direct_slot(plan, *slot)?,
            lo: *lo,
            hi: *hi,
        },
        FastInvCheck::SlotInConstSet { slot, elems } => FastInvCheck::SlotInConstSet {
            slot: remap_direct_slot(plan, *slot)?,
            elems: elems.clone(),
        },
        _ => return None,
    })
}

fn build_flat_action_props(
    base: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    plan: &FlattenPlan,
) -> Option<Vec<FlatActionProp>> {
    let mut out = Vec::with_capacity(base.action_properties.len());
    for ap in &base.action_properties {
        let pure_stutter_mask = remap_direct_mask(plan, ap.pure_stutter_mask?)?;
        let fast_action = remap_direct_fast_inv(plan, ap.fast_action.as_ref()?)?;
        out.push(FlatActionProp {
            pure_stutter_mask,
            fast_action,
        });
    }
    Some(out)
}

fn downgrade_or_remove_candidate(candidates: &mut Vec<CandidateVar>, orig_slot: usize) {
    if let Some(pos) = candidates.iter().position(|c| c.orig_slot == orig_slot) {
        if let Some(downgraded) = candidates[pos].shape.downgrade() {
            candidates[pos].shape = downgraded;
        } else {
            candidates.remove(pos);
        }
    } else {
        candidates.clear();
    }
}

fn build_flattened_env<'r, 'a, 'm, 'c, 'p, 'ast, 'src>(
    base: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    plan: &'a FlattenPlan,
    rewritten: &'r RewrittenModel<'a>,
) -> Environment<'r, 'a>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let orig_env = base.model.environment();
    let executable = base.model.executable();
    let program = executable.program();
    let mut flat_env = orig_env
        .clone_constants_and_builtins()
        .with_variables(plan.phys_names.iter().map(String::as_str))
        .with_const_slots(rewritten.const_slots.clone());
    for (_, name, params, body) in &rewritten.global_ops {
        flat_env = flat_env.with_operator(*name, OperatorClosure::new(params.as_slice(), body));
    }
    let num_orig = program.declarations().len();
    let mut global_slot_list: Vec<(usize, &'a str)> = program
        .declarations()
        .iter()
        .enumerate()
        .filter(|(_, decl)| decl.kind != diodor_model::DeclarationKind::Variable)
        .map(|(slot, decl)| (slot, executable.evaluator_name(decl.id)))
        .collect();
    for (slot, name, _, _) in &rewritten.global_ops {
        if *slot >= num_orig {
            global_slot_list.push((*slot, *name));
        }
    }
    flat_env
        .with_resolved_state_names(plan.phys_names.iter().map(String::as_str))
        .with_resolved_global_slots(global_slot_list)
}

fn run_flattened_search<'a, 'm, 'c, 'p, 'ast, 'src>(
    base: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    plan: &'a FlattenPlan,
    rewritten: &'a RewrittenModel<'a>,
    (init_states, flat_symmetry, flat_action_props): (
        &[State],
        Option<SymmetryGroup>,
        Vec<FlatActionProp>,
    ),
    options: diodor_search::Options,
    observer: &mut impl Observer<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>,
) -> Option<CheckReport<'m, 'c, 'p, 'ast, 'src>>
where
    'm: 'a,
    'p: 'a,
{
    let flat_env = build_flattened_env(base, plan, rewritten);
    let flat_inits = init_states
        .iter()
        .map(|s| plan.flatten_state(s, &flat_env, base.native))
        .collect::<Option<Vec<_>>>()?;
    let invariant_plan =
        InvariantPlan::build_rewritten(base.model, &flat_env, &rewritten.invariants, base.native);
    let constraint_plan =
        InvariantPlan::build_rewritten(base.model, &flat_env, &rewritten.constraints, base.native);
    let flat_env_slots: Vec<usize> = (0..plan.phys_names.len()).collect();
    let flat_provider = FlattenedProvider {
        base,
        plan,
        flat_env: &flat_env,
        flat_next: &rewritten.next,
        flat_sym_groups: rewritten.sym_groups.as_deref(),
        flat_global_ops: &rewritten.global_ops,
        flat_inits: &flat_inits,
        action_names: &rewritten.action_names,
        action_modules: &rewritten.action_modules,
        invariant_plan,
        constraint_plan,
        flat_symmetry,
        flat_env_slots,
        flat_action_props,
        compiled_next: OnceLock::new(),
        sym_action_plan: OnceLock::new(),
        packed_direct: OnceLock::new(),
        search_epoch: base.search_epoch.load(std::sync::atomic::Ordering::Relaxed),
    };
    let mut flat_obs = UnflatteningObserver {
        inner: observer,
        plan,
        orig_env: base.model.environment(),
    };
    Some(dispatch_flattened_bfs(
        &flat_provider,
        options,
        &mut flat_obs,
    ))
}

fn dispatch_flattened_bfs<'r, 'a, 'm, 'c, 'p, 'ast, 'src, O>(
    flat_provider: &FlattenedProvider<'r, 'a, 'm, 'c, 'p, 'ast, 'src>,
    options: diodor_search::Options,
    flat_obs: &mut UnflatteningObserver<'_, 'a, 'm, 'p, O>,
) -> CheckReport<'m, 'c, 'p, 'ast, 'src>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
    O: Observer<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>,
{
    let base = flat_provider.base;
    let plan = flat_provider.plan;
    let flat_num_vars = plan.phys_names.len();
    if base.visited_mode == VisitedMode::Fingerprint128 {
        return match diodor_search::search_fingerprint_packed(
            flat_provider,
            options,
            flat_obs,
            Box::new(FramePacker::new(flat_num_vars, Vec::new())),
        ) {
            diodor_search::FingerprintOutcome::Complete(report) => {
                unflatten_report(*report, plan, base.model.environment())
            }
            diodor_search::FingerprintOutcome::NeedsExactReplay => base.replay_exact_for_trace(
                options.workers,
                options.cli_deadlock_disabled,
                false,
                false,
            ),
        };
    }
    let mut pool = ActionPool::default();
    let retain_action = |action: Action| pool.retain(action);
    let compiled_actions = flat_provider
        .get_compiled_next()
        .map_or_default(|(_, acts)| acts.iter().map(|a| a.clone().map(Arc::new)).collect());
    let report = diodor_search::search_parallel_packed(
        flat_provider,
        options,
        flat_obs,
        retain_action,
        |_, _| false,
        Box::new(FramePacker::new(flat_num_vars, compiled_actions)),
    );
    unflatten_report(report, plan, base.model.environment())
}

struct FlattenedProvider<'r, 'a, 'm, 'c, 'p, 'ast, 'src> {
    base: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    plan: &'a FlattenPlan,
    flat_env: &'r Environment<'r, 'a>,
    flat_next: &'r Expr<'a>,
    flat_sym_groups: Option<&'r [sym_prune::SymDisjunctGroup<'a>]>,
    flat_global_ops: &'r [(usize, &'a str, Vec<diodor_eval::Parameter<'a>>, Expr<'a>)],
    flat_inits: &'r [State],
    action_names: &'r diodor_values::FastHashMap<&'a str, Arc<str>>,
    action_modules: &'r diodor_values::FastHashMap<&'a str, Arc<str>>,
    invariant_plan: InvariantPlan<'r, 'a>,
    constraint_plan: InvariantPlan<'r, 'a>,
    flat_symmetry: Option<SymmetryGroup>,
    flat_env_slots: Vec<usize>,
    flat_action_props: Vec<FlatActionProp>,
    compiled_next: OnceLock<Option<(relation::CompiledNext<'r, 'a>, Vec<Option<Action>>)>>,
    sym_action_plan: OnceLock<Option<sym_prune::SymActionPlan<'r, 'a>>>,
    packed_direct: OnceLock<Option<packed_direct::PackedDirectPlan<'r, 'a>>>,
    search_epoch: u64,
}

impl<'r, 'a, 'm, 'p> FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    fn action(&self, raw: relation::Action<'_>) -> Action {
        let name = self
            .action_names
            .get(raw.name)
            .map_or_else(|| Arc::from(raw.name), Arc::clone);
        let module = self
            .action_modules
            .get(raw.enclosing)
            .map_or_else(|| Arc::clone(&self.base.next_module), Arc::clone);
        Action {
            name,
            module,
            span: raw.span,
            ordinal: raw.ordinal,
        }
    }

    fn next_failure(&self, failure: relation::Failure<'_>) -> ProviderError<Diagnostic> {
        let action = self.action(failure.action);
        evaluation(
            Location::Source {
                module: action.module.to_string(),
                span: failure.error.span,
            },
            *failure.error,
        )
    }

    fn compile_expr_with_actions(
        &self,
        expr: &'r Expr<'a>,
    ) -> Option<(relation::CompiledNext<'r, 'a>, Vec<Option<Action>>)> {
        let invocation = Invocation::Expression {
            name: self.base.next_name(),
            expression: expr,
        };
        let table = relation::CompiledNext::compile(invocation, self.flat_env, self.base.native)?;
        let max_ord = table.actions().map(|a| a.ordinal).max().unwrap_or(0);
        let mut actions = vec![None; max_ord + 1];
        for raw in table.actions() {
            actions[raw.ordinal] = Some(self.action(raw));
        }
        Some((table, actions))
    }

    fn next_fast_reduced_dispatch(
        &self,
        state: &State,
        sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> Result<()> {
        if self.flat_symmetry.is_some()
            && !sink.needs_prior_action()
            && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check
            && let Some((((compiled, actions), sym_plan), parent_slots)) = state
                .is_complete_for(self.flat_env)
                .then(|| self.get_compiled_next().zip(self.get_sym_action_plan()))
                .flatten()
                .zip(state.compact_slots())
        {
            return next_fast_reduced_pruned(
                self,
                (compiled, actions),
                sym_plan,
                state,
                parent_slots,
                sink,
            );
        }
        if let Some(((compiled, actions), parent_slots)) = state
            .is_complete_for(self.flat_env)
            .then(|| self.get_compiled_next())
            .flatten()
            .zip(state.compact_slots())
        {
            return next_fast_reduced(self, compiled, actions, state, parent_slots, sink);
        }
        self.next_fast_fallback(state, sink)
    }

    fn get_compiled_next(&self) -> Option<&(relation::CompiledNext<'r, 'a>, Vec<Option<Action>>)> {
        self.compiled_next
            .get_or_init(|| self.compile_expr_with_actions(self.flat_next))
            .as_ref()
    }

    fn get_sym_action_plan(&self) -> Option<&sym_prune::SymActionPlan<'r, 'a>> {
        self.sym_action_plan
            .get_or_init(|| {
                let group = self.flat_symmetry.as_ref()?;
                if group.order() <= 1 || self.base.reference_mode {
                    return None;
                }
                let raw_groups = self.flat_sym_groups?;
                let mut compiled_groups = Vec::with_capacity(raw_groups.len());
                let mut has_prunable_family = false;
                for rg in raw_groups {
                    match rg {
                        sym_prune::SymDisjunctGroup::Single(expr) => {
                            let (compiled, actions) = self.compile_expr_with_actions(expr)?;
                            compiled_groups
                                .push(sym_prune::SymActionGroup::Single { compiled, actions });
                        }
                        sym_prune::SymDisjunctGroup::Family { members, bindings } => {
                            let Some(perm_table) = group.build_binding_perm_table(bindings) else {
                                for m in members {
                                    let (compiled, actions) = self.compile_expr_with_actions(m)?;
                                    compiled_groups.push(sym_prune::SymActionGroup::Single {
                                        compiled,
                                        actions,
                                    });
                                }
                                continue;
                            };
                            let mut compiled_members = Vec::with_capacity(members.len());
                            for m in members {
                                compiled_members.push(self.compile_expr_with_actions(m)?);
                            }
                            has_prunable_family = true;
                            compiled_groups.push(sym_prune::SymActionGroup::Family {
                                num_members: compiled_members.len(),
                                members: compiled_members,
                                perm_table,
                            });
                        }
                    }
                }
                has_prunable_family.then_some(sym_prune::SymActionPlan {
                    groups: compiled_groups,
                })
            })
            .as_ref()
    }

    fn get_packed_direct(&self) -> Option<&packed_direct::PackedDirectPlan<'r, 'a>> {
        self.packed_direct
            .get_or_init(|| {
                if self.flat_symmetry.is_some()
                    || !self.flat_action_props.is_empty()
                    || self.base.reference_mode
                {
                    return None;
                }
                let (compiled, _) = self.get_compiled_next()?;
                packed_direct::PackedDirectPlan::build(
                    self.flat_next,
                    self.flat_env,
                    &self.plan.phys_names,
                    self.flat_global_ops,
                    self.base.native,
                    compiled,
                    &self.constraint_plan,
                )
            })
            .as_ref()
    }

    fn next_fast_fallback(
        &self,
        state: &State,
        sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> Result<()> {
        self.next(state, &mut |event| match event {
            Generation::Candidate(edge) => sink.emit(diodor_search::FastNextEvent::Candidate(edge)),
            Generation::Effect(effect) => sink.emit(diodor_search::FastNextEvent::Effect(effect)),
        })
    }

    fn eval_planned_flat_check(
        &self,
        check: &crate::invariant_plan::PlannedCheck<'r, 'a>,
        state: &State,
        parent_slots: Option<&[Option<Value>]>,
        state_slots: &[Option<Value>],
        evaluator: &mut Option<Evaluator<'r>>,
        emit: &mut Emit<'_>,
    ) -> Result<(bool, bool)> {
        match &check.kind {
            CheckKind::Expr {
                owner,
                expr,
                fast,
                vm,
            } => eval_expr_with_vm(
                self,
                (*owner, expr, fast.as_ref(), vm.as_ref()),
                (state, parent_slots, state_slots),
                evaluator,
                emit,
            ),
            CheckKind::GuardedExpr {
                owner,
                guard,
                guard_expr,
                consequent,
                consequent_fast,
                consequent_vm,
                consequent_cache,
                ..
            } => eval_guarded_check(
                self,
                (
                    *owner,
                    guard,
                    guard_expr,
                    consequent,
                    consequent_fast.as_ref(),
                    consequent_vm.as_ref(),
                    consequent_cache.as_ref(),
                ),
                (state, state_slots),
                evaluator,
                emit,
            ),
            CheckKind::Term(_) | CheckKind::Predicate(_) => Ok((false, false)),
        }
    }
}

impl<'r, 'a, 'm, 'p> FastProvider<'r, 'a> for FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    #[inline]
    fn env(&self) -> &'r Environment<'r, 'a> {
        self.flat_env
    }
    #[inline]
    fn native(&self) -> Native<'r> {
        self.base.native
    }
    #[inline]
    fn invariant_plan(&self) -> &InvariantPlan<'r, 'a> {
        &self.invariant_plan
    }
    #[inline]
    fn constraint_plan(&self) -> &InvariantPlan<'r, 'a> {
        &self.constraint_plan
    }
    #[inline]
    fn is_reference(&self) -> bool {
        false
    }
    #[inline]
    fn has_action_props(&self) -> bool {
        !self.flat_action_props.is_empty()
    }
    #[inline]
    fn next_owner(&self) -> DeclarationId {
        self.base.next_owner
    }
    #[inline]
    fn resolve_action(&self, raw: relation::Action<'_>) -> Action {
        self.action(raw)
    }
    #[inline]
    fn format_effect(&self, effect: relation::Effect<'_>, owner: DeclarationId) -> String {
        self.base.effect(effect, owner)
    }
    #[inline]
    fn format_site(&self, owner: DeclarationId, span: Span) -> Location {
        self.base.site(owner, span)
    }
    #[inline]
    fn map_next_failure(&self, failure: relation::Failure<'_>) -> ProviderError<Diagnostic> {
        self.next_failure(failure)
    }
}

impl<'r, 'a, 'm, 'p> ReducedFastProvider<'r, 'a> for FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    #[inline]
    fn has_constraints(&self) -> bool {
        !self.base.model.constraints.is_empty()
    }
    #[inline]
    fn has_action_constraints(&self) -> bool {
        false
    }
    #[inline]
    fn has_view(&self) -> bool {
        false
    }
    #[inline]
    fn has_pure_view(&self) -> bool {
        true
    }
    #[inline]
    fn all_action_props_pure_stutter(&self) -> bool {
        true
    }
    #[inline]
    fn delta_action_props_outcome(
        &self,
        (_state, parent_slots): (&State, &[Option<Value>]),
        updates: &[(usize, Value)],
        updated_mask: u64,
        _fp_parent: &mut SymmetryFp128Parent,
        _parent_slot_hashes: Option<(u64, &[u64])>,
    ) -> super::reduced::DeltaActionPropOutcome {
        if self.flat_action_props.is_empty() {
            return super::reduced::DeltaActionPropOutcome::ProvedFast;
        }
        let mut actual_changed = 0_u64;
        if updated_mask != 0 {
            for (slot, val) in updates {
                let unchanged = parent_slots
                    .get(*slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|prev| prev.same_representation(val));
                if !unchanged {
                    actual_changed |= 1_u64 << *slot;
                }
            }
        }
        if self.flat_action_props.iter().all(|ap| {
            (ap.pure_stutter_mask & actual_changed) == 0
                || ap.fast_action.eval_proved(parent_slots, self.base.native)
        }) {
            super::reduced::DeltaActionPropOutcome::ProvedFast
        } else {
            super::reduced::DeltaActionPropOutcome::Unproved
        }
    }
    #[inline]
    fn symmetry_group_and_slots(&self) -> Option<(&SymmetryGroup, &[usize])> {
        self.flat_symmetry
            .as_ref()
            .map(|group| (group, self.flat_env_slots.as_slice()))
    }
    #[inline]
    fn reduced_search_epoch(&self) -> u64 {
        self.search_epoch
    }
    #[inline]
    fn clear_online_edgeless(&self) {}
    #[inline]
    fn require_uncaptured_next(&self) -> Result<()> {
        require_uncaptured(&self.base.model.behavior.next.action)
    }
}

impl<'r, 'a, 'm, 'p> FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    fn prove_packed_u16_with_buf(
        &self,
        packer: &FramePacker,
        row_u16: &[u16],
        dirty_mask: u64,
        packer_ok: bool,
        widened: &mut [u32],
    ) -> bool {
        let get = |slot: usize| {
            row_u16
                .get(slot)
                .and_then(|&id| packer.slot_value(slot, u32::from(id)))
        };
        let mut widened_ready = false;
        let check_one = |check: &crate::invariant_plan::PlannedCheck<'_, '_>,
                         widened: &mut [u32],
                         widened_ready: &mut bool| {
            if !packer_ok
                || (check.packed_u8_ok.is_none()
                    && !matches!(check.kind, CheckKind::GuardedExpr { .. }))
            {
                return prove_single_packed_u32_check(check, &[], get, self.base.native, false);
            }
            if !*widened_ready {
                for (dst, &src) in widened.iter_mut().zip(row_u16.iter()) {
                    *dst = u32::from(src);
                }
                *widened_ready = true;
            }
            prove_single_packed_u32_check(check, widened, get, self.base.native, true)
        };
        if let Some(mut affected) = self.invariant_plan.affected_checks_mask(dirty_mask) {
            while affected != 0 {
                let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
                affected &= affected - 1;
                if !check_one(
                    &self.invariant_plan.checks[idx],
                    widened,
                    &mut widened_ready,
                ) {
                    return false;
                }
            }
            return true;
        }
        for check in &self.invariant_plan.checks {
            let Some(mask) = check.read_mask else {
                return false;
            };
            if (mask & dirty_mask) != 0 && !check_one(check, widened, &mut widened_ready) {
                return false;
            }
        }
        true
    }

    fn flat_symmetry_visited_key(&self, group: &SymmetryGroup, state: &State) -> Result<ExactKey> {
        let Some(slots) = state.compact_slots() else {
            let missing = self.plan.missing_logical_names(state);
            return Err(native_error(
                NativeErrorKind::IncompleteState,
                Diagnostic::IncompleteState(missing),
            ));
        };
        let raw_hash = if self.search_epoch != 0 {
            let h = hash_compact_slots(slots);
            if let Some(cached) = lookup_reduced_key_cache(self.search_epoch, h, slots) {
                return Ok(cached);
            }
            Some(h)
        } else {
            None
        };
        let n = slots.len();
        let first = slots.first().and_then(Option::as_ref).ok_or_else(|| {
            self.base
                .reduction_failure(ReductionError::StateDoesNotMatchSlots)
        })?;
        let mut ordered = [first; 64];
        if n > 64 {
            return Err(self
                .base
                .reduction_failure(ReductionError::StateDoesNotMatchSlots));
        }
        for (dst, slot) in ordered.iter_mut().zip(slots.iter()) {
            *dst = slot.as_ref().ok_or_else(|| {
                self.base
                    .reduction_failure(ReductionError::StateDoesNotMatchSlots)
            })?;
        }
        let representative = group
            .representative(self.base.native, &ordered[..n])
            .map_err(|err| self.base.reduction_failure(ReductionError::Symmetry(err)))?;
        let frame = match representative {
            Some(values) => state.with_compact_slots(values.into_iter().map(Some)),
            None => state.clone(),
        };
        let key = ExactKey::from_frame(frame);
        if let Some(h) = raw_hash {
            store_reduced_key_cache(self.search_epoch, h, state, &key);
        }
        Ok(key)
    }
}

impl<'r, 'a, 'm, 'p> TransitionProvider for FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    type State = State;
    type Key = ExactKey;
    type Action = Action;
    type Effect = String;
    type Error = Diagnostic;
    type Property = String;

    fn preprocess(&self, emit: &mut Emit<'_>) -> Result<Preprocess<Self::Property>> {
        self.base.preprocess(emit)
    }

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<()> {
        for predicate in &self.base.model.behavior.initial {
            require_uncaptured(predicate)?;
        }
        for state in self.flat_inits {
            if emit(Generation::Candidate(state.clone())).is_break() {
                break;
            }
        }
        Ok(())
    }

    fn next(&self, state: &State, emit: &mut NextCallback<'_, Self>) -> Result<()> {
        require_uncaptured(&self.base.model.behavior.next.action)?;
        let empty = State::new();
        let relation = Relation::new(self.base.native);
        let context = Context::new(self.flat_env, state).with_next(&empty);
        let result = if let Some((compiled, actions)) = self.get_compiled_next() {
            relation.next_compiled(compiled, context, |event| match event {
                Event::Candidate(cand) => {
                    let action = actions
                        .get(cand.action.ordinal)
                        .and_then(Option::as_ref)
                        .cloned()
                        .unwrap_or_else(|| self.action(cand.action));
                    emit(Generation::Candidate(Transition {
                        target: cand.state.clone(),
                        action,
                    }))
                }
                Event::Effect(eff) => emit(Generation::Effect(
                    self.base.effect(eff, self.base.next_owner),
                )),
            })
        } else {
            relation.next(
                Invocation::Expression {
                    name: self.base.next_name(),
                    expression: self.flat_next,
                },
                context,
                |event| match event {
                    Event::Candidate(cand) => emit(Generation::Candidate(Transition {
                        target: cand.state.clone(),
                        action: self.action(cand.action),
                    })),
                    Event::Effect(eff) => emit(Generation::Effect(
                        self.base.effect(eff, self.base.next_owner),
                    )),
                },
            )
        };
        result
            .map(|_| ())
            .map_err(|failure| self.next_failure(failure))
    }

    fn supports_packed_direct(&self) -> bool {
        self.get_packed_direct().is_some()
    }

    fn next_packed_direct(
        &self,
        packer_any: &dyn std::any::Any,
        parent_id: diodor_search::StateId,
        sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> Option<Result<()>> {
        let plan = self.get_packed_direct()?;
        plan.run(self, packer_any, parent_id, sink)
    }

    fn next_packed_direct_slice(
        &self,
        packer_any: &dyn std::any::Any,
        range: std::ops::Range<usize>,
        on_parent: &mut diodor_search::PackedDirectSliceCallback<
            '_,
            State,
            Action,
            String,
            Diagnostic,
        >,
    ) -> bool {
        let Some(plan) = self.get_packed_direct() else {
            return false;
        };
        plan.run_slice(self, packer_any, range, on_parent)
    }

    fn next_fast(
        &self,
        state: &State,
        sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> Result<()> {
        if self.flat_symmetry.is_some() || !self.flat_action_props.is_empty() {
            return self.next_fast_reduced_dispatch(state, sink);
        }
        let can_fast =
            self.base.model.constraints.is_empty() || self.constraint_plan.all_read_mask.is_some();
        let Some(((compiled, actions), parent_slots)) = can_fast
            .then(|| state.is_complete_for(self.flat_env))
            .filter(|&ok| ok)
            .and_then(|_| self.get_compiled_next())
            .zip(state.compact_slots())
        else {
            return self.next_fast_fallback(state, sink);
        };
        require_uncaptured(&self.base.model.behavior.next.action)?;
        let empty = State::new();
        let relation = Relation::new(self.base.native);
        let mut row_u8_buf = [0_u8; FAMILY_PRIOR_U8_CAP];
        let mut row_u16_buf = [0_u16; FAMILY_PRIOR_U8_CAP];
        let packed_row = sink
            .copy_parent_row_u8(&mut row_u8_buf)
            .filter(|&(_, width)| width <= FAMILY_PRIOR_U8_CAP)
            .map(|(packer_id, width)| (packer_id, &row_u8_buf[..width]));
        let mut context = Context::new(self.flat_env, state).with_next(&empty);
        if let Some((packer_id, row)) = packed_row {
            context = context.with_packed_row(packer_id, row);
        } else if let Some((packer_id, width)) = sink
            .copy_parent_row_u16(&mut row_u16_buf)
            .filter(|&(_, width)| width <= FAMILY_PRIOR_U8_CAP)
        {
            context = context.with_packed_row_u16(packer_id, &row_u16_buf[..width]);
        }
        let run_ctx = FastNextCtx {
            provider: self,
            actions,
            state,
            parent_slots,
            packed_row,
            hoisted_packer: HoistedPackedParent::None,
            needs_prior_action: sink.needs_prior_action(),
            online: None,
            search_epoch: self.search_epoch,
            p_holds: None,
            constraint_read_mask: if self.base.model.constraints.is_empty() {
                0
            } else {
                self.constraint_plan.all_read_mask.unwrap_or(u64::MAX)
            },
        };
        run_fast_next_hoisted(&run_ctx, &relation, compiled, context, sink)
    }

    fn validate_state(&self, state: &State, _: &mut Emit<'_>) -> Result<()> {
        if state.is_complete_for(self.flat_env) {
            return Ok(());
        }
        let missing = self.plan.missing_logical_names(state);
        if missing.is_empty() {
            Ok(())
        } else {
            Err(native_error(
                NativeErrorKind::IncompleteState,
                Diagnostic::IncompleteState(missing),
            ))
        }
    }

    fn visited_key(&self, state: &State, _: &mut Emit<'_>) -> Result<ExactKey> {
        if state.is_complete_for(self.flat_env) {
            if let Some(group) = &self.flat_symmetry {
                return self.flat_symmetry_visited_key(group, state);
            }
            return Ok(ExactKey::from_frame(state.clone()));
        }
        let missing = self.plan.missing_logical_names(state);
        Err(native_error(
            NativeErrorKind::IncompleteState,
            Diagnostic::IncompleteState(missing),
        ))
    }

    fn direct_state_hash(&self, state: &State) -> Option<u64> {
        if self.flat_symmetry.is_some() || !state.is_complete_for(self.flat_env) {
            return None;
        }
        Some(hash_compact_slots(state.compact_slots()?))
    }

    fn direct_states_equal(&self, left: &State, right: &State) -> bool {
        self.base.direct_states_equal(left, right)
    }

    fn exact_sym_fp128(&self, state: &State) -> Option<Result<(u128, u16)>> {
        if self.base.reference_mode || !state.is_complete_for(self.flat_env) {
            return None;
        }
        let group = self.flat_symmetry.as_ref()?;
        if !group.supports_exact_fp128() || self.flat_env_slots.len() > 64 {
            return None;
        }
        let slots = state.compact_slots()?;
        let n = self.flat_env_slots.len();
        if slots.len() != n {
            return None;
        }
        let first = slots.get(*self.flat_env_slots.first()?)?.as_ref()?;
        let mut ordered = [first; 64];
        for (dst, &es) in ordered.iter_mut().zip(self.flat_env_slots.iter()) {
            *dst = slots.get(es)?.as_ref()?;
        }
        let raw_fp = hash_compact_slots_128(slots);
        let res = group.representative_fp128_and_winner(
            self.base.native,
            (&self.flat_env_slots, &ordered[..n]),
            (raw_fp, None),
            None,
            None,
        )?;
        Some(res.map_err(|err| self.base.reduction_failure(ReductionError::Symmetry(err))))
    }

    fn exact_sym_states_equal(
        &self,
        candidate: &State,
        cand_perm: u16,
        stored: &State,
        stored_perm: u16,
    ) -> bool {
        let Some(group) = self.flat_symmetry.as_ref() else {
            return false;
        };
        let (Some(cand_slots), Some(stored_slots)) =
            (candidate.compact_slots(), stored.compact_slots())
        else {
            return false;
        };
        let n = self.flat_env_slots.len();
        if cand_slots.len() != n || stored_slots.len() != n || n > 64 {
            return false;
        }
        let Some(first) = cand_slots
            .get(*self.flat_env_slots.first().unwrap_or(&0))
            .and_then(Option::as_ref)
        else {
            return false;
        };
        let mut ordered = [first; 64];
        for (dst, &es) in ordered.iter_mut().zip(self.flat_env_slots.iter()) {
            let Some(val) = cand_slots.get(es).and_then(Option::as_ref) else {
                return false;
            };
            *dst = val;
        }
        group.exact_canon_eq_by(
            &self.flat_env_slots,
            &ordered[..n],
            cand_perm,
            stored_perm,
            |es| stored_slots.get(es).and_then(Option::as_ref),
        )
    }

    fn direct_fingerprint128(&self, state: &State) -> Option<u128> {
        if self.flat_symmetry.is_some() || !state.is_complete_for(self.flat_env) {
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

    fn start_worker_layer(&self) {
        self.base.reduced_l2.refresh_worker();
        self.base.tl_cons_l2.refresh_worker();
    }

    fn finish_worker_layer(&self) {
        self.base.reduced_l2.flush_worker();
        self.base.tl_cons_l2.flush_worker();
    }

    fn on_layer_barrier(&self) {
        self.base.reduced_l2.publish_layer();
        self.base.tl_cons_l2.publish_layer();
    }

    fn has_pure_invariants(&self) -> bool {
        self.invariant_plan.all_read_mask.is_some()
    }

    fn invariant_read_mask(&self) -> Option<u64> {
        self.invariant_plan.all_read_mask
    }

    fn prove_packed_u8_invariant(
        &self,
        packer_any: &dyn std::any::Any,
        row_u8: &[u8],
        dirty_mask: u64,
    ) -> bool {
        if dirty_mask == u64::MAX {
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
                if !prove_single_packed_check(check, row_u8, get, self.base.native, packer_id) {
                    return false;
                }
            }
            return true;
        }
        for check in &self.invariant_plan.checks {
            let Some(mask) = check.read_mask else {
                return false;
            };
            if (mask & dirty_mask) != 0
                && !prove_single_packed_check(check, row_u8, get, self.base.native, packer_id)
            {
                return false;
            }
        }
        true
    }

    fn prove_packed_u16_invariant(
        &self,
        packer_any: &dyn std::any::Any,
        row_u16: &[u16],
        dirty_mask: u64,
    ) -> bool {
        if dirty_mask == u64::MAX {
            return false;
        }
        let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
            return false;
        };
        let packer_ok = self.invariant_plan.matches_packer(packer.id());
        if row_u16.len() <= 16 {
            let mut widened = [0_u32; 16];
            return self.prove_packed_u16_with_buf(
                packer,
                row_u16,
                dirty_mask,
                packer_ok,
                &mut widened[..row_u16.len()],
            );
        }
        if row_u16.len() <= 64 {
            let mut widened = [0_u32; 64];
            return self.prove_packed_u16_with_buf(
                packer,
                row_u16,
                dirty_mask,
                packer_ok,
                &mut widened[..row_u16.len()],
            );
        }
        let mut widened = vec![0_u32; row_u16.len()];
        self.prove_packed_u16_with_buf(packer, row_u16, dirty_mask, packer_ok, &mut widened)
    }

    fn prove_packed_u32_invariant(
        &self,
        packer_any: &dyn std::any::Any,
        row_u32: &[u32],
        dirty_mask: u64,
    ) -> bool {
        if dirty_mask == u64::MAX {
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
                if !prove_single_packed_u32_check(check, row_u32, get, self.base.native, packer_ok)
                {
                    return false;
                }
            }
            return true;
        }
        for check in &self.invariant_plan.checks {
            let Some(mask) = check.read_mask else {
                return false;
            };
            if (mask & dirty_mask) != 0
                && !prove_single_packed_u32_check(check, row_u32, get, self.base.native, packer_ok)
            {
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
        if self.constraint_plan.checks.is_empty() {
            return Ok(true);
        }
        let Some(state_slots) = state.compact_slots() else {
            let logical = self
                .plan
                .unflatten_state(state, self.base.model.environment());
            return self.base.state_constraint(&logical, emit);
        };
        let dirty = state.dirty_mask().filter(|&mask| mask != u64::MAX);
        let mut evaluator = None;
        for check in &self.constraint_plan.checks {
            if let (Some(dirty_mask), Some(read_mask)) = (dirty, check.read_mask)
                && (read_mask & dirty_mask) == 0
            {
                continue;
            }
            if let Some(spec) = &check.cache
                && crate::invariant_plan::lookup_invariant_cache(spec, state_slots)
            {
                continue;
            }
            let (holds, had_effects) = self.eval_planned_flat_check(
                check,
                state,
                None,
                state_slots,
                &mut evaluator,
                emit,
            )?;
            if !holds {
                return Ok(false);
            }
            if !had_effects && let Some(spec) = &check.cache {
                crate::invariant_plan::store_invariant_cache(spec, state_slots);
            }
        }
        Ok(true)
    }

    fn invariant(&self, state: &State, emit: &mut Emit<'_>) -> Result<Option<String>> {
        if self.invariant_plan.checks.is_empty() {
            return Ok(None);
        }
        let Some(state_slots) = state.compact_slots() else {
            let logical = self
                .plan
                .unflatten_state(state, self.base.model.environment());
            return self.base.invariant(&logical, emit);
        };
        let mut evaluator = None;
        for check in &self.invariant_plan.checks {
            let (holds, _) = self.eval_planned_flat_check(
                check,
                state,
                None,
                state_slots,
                &mut evaluator,
                emit,
            )?;
            if !holds {
                return Ok(Some(check.name.clone().into_owned()));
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
        if !self.invariant_plan.has_skippable {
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
            let (holds, had_effects) = self.eval_planned_flat_check(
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

    fn action_property(
        &self,
        from: &State,
        edge: &Transition<State, Action>,
        emit: &mut Emit<'_>,
    ) -> Result<Option<String>> {
        if self.flat_action_props.is_empty() {
            return Ok(None);
        }
        if let (Some(from_slots), Some(next_slots)) =
            (from.compact_slots(), edge.target.compact_slots())
            && from_slots.len() == next_slots.len()
            && from_slots.len() <= 64
        {
            let changed = compute_changed_mask(from_slots, next_slots, edge.target.dirty_mask());
            let all_proved = self.flat_action_props.iter().all(|ap| {
                (ap.pure_stutter_mask & changed) == 0
                    || ap.fast_action.eval_proved(from_slots, self.base.native)
            });
            if all_proved {
                return Ok(None);
            }
        }
        let orig_env = self.base.model.environment();
        let logical_from = self.plan.unflatten_state(from, orig_env);
        let logical_edge = Transition {
            target: self.plan.unflatten_state(&edge.target, orig_env),
            action: edge.action.clone(),
        };
        self.base
            .action_property(&logical_from, &logical_edge, emit)
    }
}

struct UnflatteningObserver<'o, 'a, 'm, 'p, O> {
    inner: &'o mut O,
    plan: &'a FlattenPlan,
    orig_env: &'m Environment<'m, 'p>,
}

impl<'r, 'a, 'm, 'c, 'p, 'ast, 'src, O> Observer<FlattenedProvider<'r, 'a, 'm, 'c, 'p, 'ast, 'src>>
    for UnflatteningObserver<'_, 'a, 'm, 'p, O>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
    O: Observer<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>,
{
    fn max_states(&self) -> Option<usize> {
        self.inner.max_states()
    }

    fn observes_raw_successors(&self) -> bool {
        self.inner.observes_raw_successors()
    }

    fn try_initial_started(&mut self) -> io::Result<()> {
        self.inner.try_initial_started()
    }

    fn try_raw_initial(&mut self, state: &State) -> io::Result<()> {
        let logical = self.plan.unflatten_state(state, self.orig_env);
        self.inner.try_raw_initial(&logical)
    }

    fn try_raw_successor(
        &mut self,
        from: diodor_search::StateId,
        edge: &Transition<State, Action>,
    ) -> io::Result<()> {
        // Rebuilding the unflattened state is wasted on an uninterested observer.
        if !self.inner.observes_raw_successors() {
            return Ok(());
        }
        let logical_edge = Transition {
            target: self.plan.unflatten_state(&edge.target, self.orig_env),
            action: edge.action.clone(),
        };
        self.inner.try_raw_successor(from, &logical_edge)
    }

    fn try_effect(&mut self, effect: String) -> io::Result<()> {
        self.inner.try_effect(effect)
    }

    fn finish(&mut self) -> io::Result<()> {
        self.inner.finish()
    }
}

fn unflatten_witness(
    witness: Witness<State, Action>,
    plan: &FlattenPlan,
    orig_env: &Environment<'_, '_>,
) -> Witness<State, Action> {
    Witness {
        initial: Arc::new(plan.unflatten_state(&witness.initial, orig_env)),
        steps: witness
            .steps
            .into_iter()
            .map(|step| TraceStep {
                action: step.action,
                target: Arc::new(plan.unflatten_state(&step.target, orig_env)),
                target_id: step.target_id,
            })
            .collect(),
    }
}

fn unflatten_report<'r, 'a, 'm, 'c, 'p, 'ast, 'src>(
    report: diodor_search::Report<FlattenedProvider<'r, 'a, 'm, 'c, 'p, 'ast, 'src>>,
    plan: &FlattenPlan,
    orig_env: &Environment<'_, '_>,
) -> CheckReport<'m, 'c, 'p, 'ast, 'src>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let outcome = match report.outcome {
        Outcome::Success => Outcome::Success,
        Outcome::Violation { kind, witness } => Outcome::Violation {
            kind,
            witness: witness.map(|w| unflatten_witness(w, plan, orig_env)),
        },
        Outcome::Error { phase, error } => Outcome::Error { phase, error },
        Outcome::WorkerPoolError(msg) => Outcome::WorkerPoolError(msg),
        Outcome::ObserverError { kind, message } => Outcome::ObserverError { kind, message },
    };
    let error_trace = report.error_trace.map(|trace| match trace {
        ErrorTrace::Initial(state) => {
            ErrorTrace::Initial(Arc::new(plan.unflatten_state(&state, orig_env)))
        }
        ErrorTrace::Behavior(w) => ErrorTrace::Behavior(unflatten_witness(w, plan, orig_env)),
    });
    let states = report
        .graph
        .states
        .into_iter()
        .map(|node| Node {
            state: Arc::new(plan.unflatten_state(&node.state, orig_env)),
            depth: node.depth,
            predecessor: node.predecessor,
        })
        .collect();
    let edges = report.graph.edges.map(|es| {
        es.into_iter()
            .map(|e| Edge {
                from: e.from,
                to: e.to,
                action: e.action,
                target: Arc::new(plan.unflatten_state(&e.target, orig_env)),
            })
            .collect()
    });
    diodor_search::Report {
        outcome,
        native_exit_code: report.native_exit_code,
        error_trace,
        counters: report.counters,
        depth: report.depth,
        graph: Graph { states, edges },
    }
}
