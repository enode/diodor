//! Configured finite transition provider for safety search and concrete replay.

pub(crate) mod action_prop;
pub(crate) mod caches;
pub(crate) mod flatten;
mod invariants;
mod next_fast;
pub(crate) mod reduced;
#[cfg(test)]
mod tests;
mod transition;
mod view_plan;

use std::borrow::Cow;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use diodor_eval::relation::{self, Invocation, Relation};
use diodor_eval::{Context, ErrorKind, EvalError, Evaluator, ValueFrame};
use diodor_model::temporal::CompiledTemporal;
use diodor_model::{
    BehaviorSelection, DeclarationId, Location, Model, Predicate, StateKey, StateReduction, Term,
};
use diodor_search::{NativeErrorKind, ProviderError, TransitionProvider as _};
use diodor_syntax::{Expr, Position, Span};
use diodor_values::{Native, ValueError};

use crate::invariant_plan::InvariantPlan;
use crate::packed::FramePacker;

use action_prop::{
    PlannedActionProperty, action_properties_subscript_mask, build_action_property_plan,
};
pub(crate) use caches::{mix_raw_hash_hi, mix_slot_hash, mix_slot_hash_hi};
use reduced::ViewPlan;
use transition::{build_initial_expr, expression};

/// A concrete assignment to the model's state variables.
pub type State = ValueFrame;

/// The configured identity of an admitted state.
///
/// When neither `VIEW` nor `SYMMETRY` is active, compact complete state frames
/// share their underlying slot backing with the graph node instead of cloning
/// every slot into a separate `Vec<ValueKey>`.
#[derive(Clone, Debug)]
pub enum ExactKey {
    /// Complete compact state frame in the model's sorted variable schema with
    /// its precomputed structural hash.
    Frame {
        /// Compact state frame sharing backing slots with the graph node.
        frame: ValueFrame,
        /// Precomputed structural hash over all slot values.
        hash: u64,
    },
    /// Configured `VIEW` projection value with its precomputed structural hash.
    ViewValue {
        /// Normalized `VIEW` projection value.
        value: diodor_values::Value,
        /// Precomputed structural hash of `value`.
        hash: u64,
    },
    /// Reduced or fallback state key with its precomputed structural hash.
    Reduced {
        /// Reduced state key.
        key: StateKey,
        /// Precomputed structural hash of `key`.
        hash: u64,
    },
}

impl ExactKey {
    fn from_reduced(key: StateKey) -> Self {
        let mut hasher = diodor_values::FastHasher::default();
        1_u8.hash(&mut hasher);
        key.hash(&mut hasher);
        Self::Reduced {
            key,
            hash: hasher.finish(),
        }
    }
    fn from_frame(frame: ValueFrame) -> Self {
        let hash = frame.compact_slots().map_or_else(
            || {
                let mut hasher = diodor_values::FastHasher::default();
                for (name, value) in &frame {
                    name.hash(&mut hasher);
                    hasher.write_u64(diodor_values::fast_hash_value(value));
                }
                hasher.finish()
            },
            caches::hash_compact_slots,
        );
        Self::Frame { frame, hash }
    }

    const fn from_frame_with_hash(frame: ValueFrame, hash: u64) -> Self {
        Self::Frame { frame, hash }
    }

    fn from_view(value: diodor_values::Value) -> Self {
        let mut hasher = diodor_values::FastHasher::default();
        2_u8.hash(&mut hasher);
        hasher.write_u64(diodor_values::fast_hash_value(&value));
        Self::ViewValue {
            value,
            hash: hasher.finish(),
        }
    }
}

impl PartialEq for ExactKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Frame {
                    frame: a,
                    hash: a_hash,
                },
                Self::Frame {
                    frame: b,
                    hash: b_hash,
                },
            ) => {
                if a_hash != b_hash {
                    return false;
                }
                if a.shares_slots(b) {
                    return true;
                }
                match (a.compact_slots(), b.compact_slots()) {
                    (Some(sa), Some(sb)) => {
                        sa.len() == sb.len()
                            && sa.iter().zip(sb.iter()).all(|(va, vb)| match (va, vb) {
                                (Some(x), Some(y)) => diodor_values::equal_value(x, y),
                                (None, None) => true,
                                _ => false,
                            })
                    }
                    _ => {
                        a.len() == b.len()
                            && a.iter().zip(b.iter()).all(|((ak, av), (bk, bv))| {
                                ak == bk && diodor_values::equal_value(av, bv)
                            })
                    }
                }
            }
            (
                Self::ViewValue {
                    value: a,
                    hash: a_hash,
                },
                Self::ViewValue {
                    value: b,
                    hash: b_hash,
                },
            ) => a_hash == b_hash && diodor_values::equal_value(a, b),
            (
                Self::Reduced {
                    key: a,
                    hash: a_hash,
                },
                Self::Reduced {
                    key: b,
                    hash: b_hash,
                },
            ) => a_hash == b_hash && a == b,
            _ => false,
        }
    }
}

impl Eq for ExactKey {}

impl Hash for ExactKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Frame { hash, .. }
            | Self::ViewValue { hash, .. }
            | Self::Reduced { hash, .. } => {
                state.write_u64(*hash);
            }
        }
    }
}
/// The search outcome, concrete state graph, and terminal statistics.
pub type CheckReport<'m, 'c, 'p, 'ast, 'src> =
    diodor_search::Report<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>;

/// Source label attached to a raw Next candidate.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Action {
    /// Native action name.
    pub name: Arc<str>,
    /// Module owning the action's source position.
    pub module: Arc<str>,
    /// Span of the generating action.
    pub span: Span,
    /// Ordinal distinguishing the generating action in the relation.
    pub ordinal: usize,
}

/// Model diagnostic reported by the configured transition provider.
#[derive(Debug)]
pub enum Diagnostic {
    /// An expression could not be evaluated.
    Evaluation {
        /// Location of the expression.
        site: Location,
        /// Original evaluation error.
        error: Box<EvalError>,
    },
    /// A source assumption evaluated to false.
    FalseAssumption(Location),
    /// The configured initial predicate is constant.
    ConstantInitial(String),
    /// The configured next-state action is constant.
    ConstantNext(String),
    /// A configured constraint is constant false.
    FalseConstraint(String),
    /// A factored specification is constant false.
    TrivialSpecification(String),
    /// State variables left unassigned by a candidate.
    IncompleteState(Vec<String>),
    /// A model feature outside the supported checker scope.
    Unsupported(String),
    /// A failure preparing the configured model for search.
    Binding(String),
}

type Result<T> = std::result::Result<T, ProviderError<Diagnostic>>;
type Emit<'a> = dyn FnMut(String) + 'a;

static NEXT_ONLINE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[derive(Debug)]
struct OnlineEdgelessState {
    id: u64,
    p_slot: usize,
    fair_action_ordinal: usize,
    still_valid: std::sync::atomic::AtomicBool,
    checked_states: std::sync::atomic::AtomicUsize,
}

/// A bound model's raw Init/Next and configured checks. Raw callbacks bypass
/// admission, so a caller can inspect duplicates and replay concrete edges.
#[derive(Debug)]
pub struct ConfiguredProvider<'m, 'c, 'p, 'ast, 'src> {
    model: &'m Model<'c, 'p, 'ast, 'src>,
    native: Native<'m>,
    loader_order: Option<&'m diodor_order::FreshOrder>,
    reduction: OnceLock<StateReduction<'m, 'c, 'p>>,
    reduction_env_slots: OnceLock<Option<Vec<usize>>>,
    view_plan: OnceLock<Option<ViewPlan<'m, 'p>>>,
    initial: Cow<'m, Expr<'p>>,
    next: Cow<'m, Expr<'p>>,
    next_owner: DeclarationId,
    next_module: Arc<str>,
    action_names: diodor_values::FastHashMap<&'m str, Arc<str>>,
    action_modules: diodor_values::FastHashMap<&'m str, Arc<str>>,
    invariant_plan: InvariantPlan<'m, 'p>,
    constraint_plan: InvariantPlan<'m, 'p>,
    action_properties: Vec<PlannedActionProperty<'m, 'p>>,
    action_property_subscript_mask: Option<u64>,
    compiled_next: OnceLock<Option<(relation::CompiledNext<'m, 'p>, Vec<Option<Action>>)>>,
    online_edgeless: OnceLock<OnlineEdgelessState>,
    reduced_l2: crate::worker_caches::ReducedL2State,
    tl_cons_l2: crate::worker_caches::TlConsL2State,
    search_epoch: std::sync::atomic::AtomicU64,
    model_fast_next_eligible: bool,
    temporal_compiled: bool,
    startup_serial_effects: Option<bool>,
    reference_mode: bool,
    visited_mode: VisitedMode,
}

static NEXT_SEARCH_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct SearchEpochGuard<'a> {
    epoch: &'a std::sync::atomic::AtomicU64,
    reduced_l2: &'a crate::worker_caches::ReducedL2State,
    tl_cons_l2: &'a crate::worker_caches::TlConsL2State,
    prev: u64,
}

impl<'a> SearchEpochGuard<'a> {
    fn enter(
        epoch: &'a std::sync::atomic::AtomicU64,
        reduced_l2: &'a crate::worker_caches::ReducedL2State,
        tl_cons_l2: &'a crate::worker_caches::TlConsL2State,
    ) -> Self {
        crate::clear_worker_caches();
        reduced_l2.clear();
        tl_cons_l2.clear();
        let next = NEXT_SEARCH_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let prev = epoch.swap(next, std::sync::atomic::Ordering::Relaxed);
        Self {
            epoch,
            reduced_l2,
            tl_cons_l2,
            prev,
        }
    }
}

impl Drop for SearchEpochGuard<'_> {
    fn drop(&mut self) {
        self.epoch
            .store(self.prev, std::sync::atomic::Ordering::Relaxed);
        if !diodor_search::process_exit_fast_drop_enabled() {
            self.reduced_l2.clear();
            self.tl_cons_l2.clear();
            crate::clear_worker_caches();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VisitedMode {
    Exact,
    Fingerprint128,
}

#[derive(Default)]
struct ActionPool {
    by_ordinal: Vec<Option<Arc<Action>>>,
    actions: HashSet<Arc<Action>, diodor_values::FastBuildHasher>,
}

impl ActionPool {
    // Bound the extra storage for models with many distinct edge actions.
    const LIMIT: usize = 1024;

    fn retain(&mut self, action: Action) -> Arc<Action> {
        let ord = action.ordinal;
        if ord < Self::LIMIT
            && let Some(Some(shared)) = self.by_ordinal.get(ord)
            && shared.span == action.span
            && Arc::ptr_eq(&shared.name, &action.name)
            && Arc::ptr_eq(&shared.module, &action.module)
        {
            return Arc::clone(shared);
        }
        if let Some(shared) = self.actions.get(&action) {
            return Arc::clone(shared);
        }
        let shared = Arc::new(action);
        if ord < Self::LIMIT {
            if self.by_ordinal.len() <= ord {
                self.by_ordinal.resize(ord + 1, None);
            }
            if self.by_ordinal[ord].is_none() {
                self.by_ordinal[ord] = Some(Arc::clone(&shared));
            }
        }
        if self.actions.len() < Self::LIMIT {
            self.actions.insert(Arc::clone(&shared));
        }
        shared
    }
}

type ActionTables<'m> = (
    Arc<str>,
    diodor_values::FastHashMap<&'m str, Arc<str>>,
    diodor_values::FastHashMap<&'m str, Arc<str>>,
);

fn behavior_span_and_owner(model: &Model<'_, '_, '_, '_>) -> (Span, DeclarationId) {
    let origin = Position {
        offset: 0,
        line: 1,
        column: 1,
    };
    let fallback_span = Span {
        start: origin,
        end: origin,
    };
    let fallback_owner = model.executable().program().declarations()[0].id;
    let span = match &model.behavior.selected {
        BehaviorSelection::InitNext { init, .. } => model
            .executable()
            .program()
            .declaration(init.declaration)
            .span
            .unwrap_or(fallback_span),
        BehaviorSelection::Specification(spec) => model
            .executable()
            .program()
            .declaration(spec.declaration)
            .span
            .unwrap_or(fallback_span),
        BehaviorSelection::None => fallback_span,
    };
    let next_owner = match &model.behavior.next.action {
        Predicate::Expression(term) => term.owner,
        Predicate::Literal(_) => match &model.behavior.selected {
            BehaviorSelection::InitNext { next, .. } => next.declaration,
            BehaviorSelection::Specification(spec) => spec.declaration,
            BehaviorSelection::None => fallback_owner,
        },
    };
    (span, next_owner)
}

fn build_action_tables<'m>(
    model: &'m Model<'_, '_, '_, '_>,
    next_owner: DeclarationId,
) -> ActionTables<'m> {
    let executable = model.executable();
    let program = executable.program();
    let next_module: Arc<str> = Arc::from(program.declaration(next_owner).module);
    let mut module_intern = diodor_values::FastHashMap::<&str, Arc<str>>::default();
    module_intern.insert(
        program.declaration(next_owner).module,
        Arc::clone(&next_module),
    );
    let mut action_names = diodor_values::FastHashMap::default();
    let mut action_modules = diodor_values::FastHashMap::default();
    for decl in program.declarations() {
        let key = executable.evaluator_name(decl.id);
        let name_arc: Arc<str> = Arc::from(decl.name.unwrap_or("Action"));
        let owner = model.effective_declaration(decl.id).unwrap_or(next_owner);
        let mod_str = program.declaration(owner).module;
        let mod_arc = Arc::clone(
            module_intern
                .entry(mod_str)
                .or_insert_with(|| Arc::from(mod_str)),
        );
        action_names.insert(key, name_arc);
        action_modules.insert(key, mod_arc);
    }
    (next_module, action_names, action_modules)
}

impl<'m, 'c, 'p, 'ast, 'src> ConfiguredProvider<'m, 'c, 'p, 'ast, 'src> {
    /// Prepare a provider with the given native value ordering.
    #[must_use]
    pub fn new(model: &'m Model<'c, 'p, 'ast, 'src>, native: Native<'m>) -> Self {
        let (span, next_owner) = behavior_span_and_owner(model);
        let initial = build_initial_expr(model, span);
        let action = &model.behavior.next.action;
        let (next_module, action_names, action_modules) = build_action_tables(model, next_owner);
        let constraint_plan = InvariantPlan::build_constraints(model, native);
        let model_fast_next_eligible = model.view.is_none()
            && model.symmetry.is_none()
            && model.action_constraints.is_empty()
            && (model.constraints.is_empty() || constraint_plan.all_read_mask.is_some());
        let action_properties = build_action_property_plan(model, native);
        let action_property_subscript_mask = action_properties_subscript_mask(&action_properties);
        Self {
            model,
            native,
            loader_order: None,
            reduction: OnceLock::new(),
            reduction_env_slots: OnceLock::new(),
            view_plan: OnceLock::new(),
            initial,
            next: expression(action, span),
            next_owner,
            next_module,
            action_names,
            action_modules,
            invariant_plan: InvariantPlan::build(model, native),
            constraint_plan,
            action_properties,
            action_property_subscript_mask,
            compiled_next: OnceLock::new(),
            online_edgeless: OnceLock::new(),
            reduced_l2: crate::worker_caches::ReducedL2State::default(),
            tl_cons_l2: crate::worker_caches::TlConsL2State::default(),
            search_epoch: std::sync::atomic::AtomicU64::new(0),
            model_fast_next_eligible,
            temporal_compiled: false,
            startup_serial_effects: None,
            reference_mode: false,
            visited_mode: VisitedMode::Exact,
        }
    }

    /// Enable opt-in 128-bit fingerprint visited set for safety-only runs.
    #[must_use]
    pub(crate) const fn with_fingerprint(mut self, fingerprint: bool) -> Self {
        self.visited_mode = if fingerprint {
            VisitedMode::Fingerprint128
        } else {
            VisitedMode::Exact
        };
        self
    }

    /// Disable all fast paths (compiled next, packed rows, invariant plan,
    /// view plan, and pure action-property short-circuits) for differential
    /// parity checking against the reference interpreter.
    #[must_use]
    pub const fn with_reference_mode(mut self, reference_mode: bool) -> Self {
        self.reference_mode = reference_mode;
        self
    }

    /// Return whether fast paths are disabled for reference-interpreter parity.
    #[must_use]
    pub const fn is_reference_mode(&self) -> bool {
        self.reference_mode
    }

    /// Use the native loader's slot sequence for configured state identity.
    #[must_use]
    pub fn from_order(
        model: &'m Model<'c, 'p, 'ast, 'src>,
        order: &'m diodor_order::FreshOrder,
    ) -> Self {
        Self {
            loader_order: Some(order),
            ..Self::new(model, order.native())
        }
    }

    pub(crate) const fn native_values(&self) -> Native<'m> {
        self.native
    }

    /// Return the bound model used by this provider.
    pub const fn model(&self) -> &Model<'c, 'p, 'ast, 'src> {
        self.model
    }

    pub(crate) fn enable_online_edgeless(&self, p_slot: usize, fair_action_ordinal: usize) {
        drop(self.online_edgeless.set(OnlineEdgelessState {
            id: NEXT_ONLINE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            p_slot,
            fair_action_ordinal,
            still_valid: std::sync::atomic::AtomicBool::new(true),
            checked_states: std::sync::atomic::AtomicUsize::new(0),
        }));
    }

    pub(crate) fn online_edgeless_proved(&self, distinct_states: usize) -> bool {
        self.finish_worker_chunk();
        self.online_edgeless.get().is_some_and(|state| {
            state.still_valid.load(std::sync::atomic::Ordering::Relaxed)
                && state
                    .checked_states
                    .load(std::sync::atomic::Ordering::Relaxed)
                    == distinct_states
        })
    }

    pub(crate) fn compiled_next_ref(&self) -> Option<&relation::CompiledNext<'m, 'p>> {
        self.get_compiled_next().map(|(compiled, _)| compiled)
    }

    /// Match the configured raw Next predicate against a complete state pair.
    /// To verify the callback label as well, stream `TransitionProvider::next`.
    ///
    /// # Errors
    ///
    /// Returns a provider error if the relation is unsupported or its evaluation fails.
    pub fn matches_next(&self, current: &State, target: &State) -> Result<bool> {
        require_uncaptured(&self.model.behavior.next.action)?;
        Relation::new(self.native)
            .matches(
                self.next_invocation(),
                Context::new(self.model.environment(), current).with_next(target),
            )
            .map_err(|failure| self.next_failure(failure))
    }

    /// Exact deterministic BFS with the configured and CLI deadlock switches.
    ///
    /// Serial evaluation preserves first string allocations, including
    /// admission, and the output of a single native startup worker.
    pub fn check(
        &self,
        workers: diodor_search::Workers,
        cli_deadlock_disabled: bool,
        retain_edges: bool,
        observer: &mut impl diodor_search::Observer<Self>,
    ) -> CheckReport<'m, 'c, 'p, 'ast, 'src> {
        self.check_with_state_retention(
            workers,
            cli_deadlock_disabled,
            retain_edges,
            true,
            observer,
        )
    }

    /// Exact deterministic BFS with optional packed state storage when
    /// `retain_states` and `retain_edges` are both `false`.
    pub(crate) fn check_with_state_retention(
        &self,
        workers: diodor_search::Workers,
        cli_deadlock_disabled: bool,
        retain_edges: bool,
        retain_states: bool,
        observer: &mut impl diodor_search::Observer<Self>,
    ) -> CheckReport<'m, 'c, 'p, 'ast, 'src> {
        let _epoch_guard =
            SearchEpochGuard::enter(&self.search_epoch, &self.reduced_l2, &self.tl_cons_l2);

        let workers = if self.reference_mode || self.requires_serial_evaluation() {
            diodor_search::Workers::Serial
        } else {
            workers
        };
        let options = diodor_search::Options {
            workers,
            check_deadlock: Some(self.model.check_deadlock),
            cli_deadlock_disabled,
            retain_edges,
        };
        if !retain_edges
            && !retain_states
            && let Some(report) = crate::typed::try_check(self, options, observer)
        {
            return report;
        }
        if let Some(report) =
            flatten::try_check_flattened(self, options, retain_edges, retain_states, observer)
        {
            return report;
        }
        if let Some(report) = self.try_check_fingerprint(options, retain_states, observer) {
            return report;
        }
        let no_reduction = self.model.view.is_none() && self.model.symmetry.is_none();
        let share_revisited = retain_edges && no_reduction;
        let mut pool = ActionPool::default();
        let retain_action = |action: Action| pool.retain(action);
        if !self.requires_serial_evaluation() && !matches!(workers, diodor_search::Workers::Serial)
        {
            self.check_parallel(
                options,
                retain_edges,
                retain_states,
                share_revisited,
                observer,
                retain_action,
            )
        } else if share_revisited {
            diodor_search::search_with_shared_revisited_targets(
                self,
                options,
                observer,
                retain_action,
                State::same_representation,
            )
        } else {
            diodor_search::search_with_edge_actions(self, options, observer, retain_action)
        }
    }

    fn check_parallel(
        &self,
        options: diodor_search::Options,
        retain_edges: bool,
        retain_states: bool,
        share_revisited: bool,
        observer: &mut impl diodor_search::Observer<Self>,
        retain_action: impl FnMut(Action) -> Arc<Action>,
    ) -> CheckReport<'m, 'c, 'p, 'ast, 'src> {
        let num_vars = self.model.variables().count();
        if !retain_edges && !retain_states && self.model.view.is_none() && num_vars > 0 {
            let compiled_actions = self
                .get_compiled_next()
                .map_or_default(|(_, acts)| acts.iter().map(|a| a.clone().map(Arc::new)).collect());
            diodor_search::search_parallel_packed(
                self,
                options,
                observer,
                retain_action,
                |_, _| false,
                Box::new(FramePacker::new(num_vars, compiled_actions)),
            )
        } else if share_revisited {
            diodor_search::search_parallel_checked(
                self,
                options,
                observer,
                retain_action,
                State::same_representation,
            )
        } else {
            diodor_search::search_parallel_checked(
                self,
                options,
                observer,
                retain_action,
                |_, _| false,
            )
        }
    }

    pub(crate) const fn with_startup(mut self, serial_effects: bool) -> Self {
        self.startup_serial_effects = Some(serial_effects);
        self
    }

    fn try_check_fingerprint(
        &self,
        options: diodor_search::Options,
        retain_states: bool,
        observer: &mut impl diodor_search::Observer<Self>,
    ) -> Option<CheckReport<'m, 'c, 'p, 'ast, 'src>> {
        if self.visited_mode != VisitedMode::Fingerprint128
            || self.reference_mode
            || options.retain_edges
            || retain_states
            || self.requires_serial_evaluation()
        {
            return None;
        }
        let num_vars = self.model.variables().count();
        let outcome = if num_vars > 0 {
            diodor_search::search_fingerprint_packed(
                self,
                options,
                observer,
                Box::new(FramePacker::new(num_vars, Vec::new())),
            )
        } else {
            diodor_search::search_fingerprint(self, options, observer)
        };
        match outcome {
            diodor_search::FingerprintOutcome::Complete(report) => Some(*report),
            diodor_search::FingerprintOutcome::NeedsExactReplay => {
                Some(self.replay_exact_for_trace(
                    options.workers,
                    options.cli_deadlock_disabled,
                    options.retain_edges,
                    retain_states,
                ))
            }
        }
    }

    fn replay_exact_for_trace(
        &self,
        workers: diodor_search::Workers,
        cli_deadlock_disabled: bool,
        retain_edges: bool,
        retain_states: bool,
    ) -> CheckReport<'m, 'c, 'p, 'ast, 'src> {
        let exact = ConfiguredProvider {
            model: self.model,
            native: self.native,
            loader_order: self.loader_order,
            reduction: OnceLock::new(),
            reduction_env_slots: OnceLock::new(),
            view_plan: OnceLock::new(),
            initial: self.initial.clone(),
            next: self.next.clone(),
            next_owner: self.next_owner,
            next_module: Arc::clone(&self.next_module),
            action_names: self.action_names.clone(),
            action_modules: self.action_modules.clone(),
            invariant_plan: InvariantPlan::build(self.model, self.native),
            constraint_plan: InvariantPlan::build_constraints(self.model, self.native),
            action_properties: build_action_property_plan(self.model, self.native),
            action_property_subscript_mask: self.action_property_subscript_mask,
            compiled_next: OnceLock::new(),
            online_edgeless: OnceLock::new(),
            reduced_l2: crate::worker_caches::ReducedL2State::default(),
            tl_cons_l2: crate::worker_caches::TlConsL2State::default(),
            search_epoch: std::sync::atomic::AtomicU64::new(0),
            model_fast_next_eligible: self.model_fast_next_eligible,
            temporal_compiled: self.temporal_compiled,
            startup_serial_effects: self.startup_serial_effects,
            reference_mode: self.reference_mode,
            visited_mode: VisitedMode::Exact,
        };
        exact.check_with_state_retention(
            workers,
            cli_deadlock_disabled,
            retain_edges,
            retain_states,
            &mut (),
        )
    }

    pub(crate) fn requires_serial_evaluation(&self) -> bool {
        self.loader_order.is_some() && self.startup_serial_effects == Some(true)
    }

    pub(crate) fn evaluate_postcondition(
        &self,
        stats: diodor_eval::TlcStats,
    ) -> std::result::Result<Option<(&str, bool)>, EvalError> {
        let Some(selection) = &self.model.postcondition else {
            return Ok(None);
        };
        let empty = ValueFrame::new();
        let context = Context::new(self.model.environment(), &empty);
        let mut evaluator = Evaluator::new(self.native).with_tlc_stats(stats);
        let holds = match &selection.predicate {
            Predicate::Literal(value) => value.as_bool().unwrap_or(false),
            Predicate::Expression(term) => evaluator.predicate(term.expression, context)?,
        };
        Ok(Some((selection.configured_name.value.as_str(), holds)))
    }

    pub(crate) fn evaluate_alias(
        &self,
        state: &State,
        next: Option<&State>,
    ) -> std::result::Result<Option<diodor_values::Value>, EvalError> {
        let Some(selection) = &self.model.alias else {
            return Ok(None);
        };
        let mut context = Context::new(self.model.environment(), state);
        if let Some(next_state) = next {
            context = context.with_next(next_state);
        }
        let mut evaluator = Evaluator::new(self.native);
        let value = match &selection.predicate {
            Predicate::Literal(value) => value.clone(),
            Predicate::Expression(term) => evaluator.evaluate(term.expression, context)?,
        };
        Ok(Some(value))
    }

    /// Defer temporal obligations to the CLI after compiling this model.
    pub(crate) fn compile_temporal(
        &mut self,
    ) -> std::result::Result<Option<CompiledTemporal<'m, 'c, 'p, 'm>>, Box<diodor_model::Diagnostic>>
    {
        if self.temporal_requirement().is_none() {
            return Ok(None);
        }
        let compiled = self.model.compile_temporal(self.native)?;
        self.temporal_compiled = true;
        Ok(Some(compiled))
    }

    fn source_name(&self, owner: DeclarationId) -> &str {
        self.model
            .executable()
            .program()
            .declaration(owner)
            .name
            .unwrap_or("Action")
    }

    fn site(&self, owner: DeclarationId, span: Span) -> Location {
        Location::Source {
            module: self
                .model
                .executable()
                .program()
                .declaration(owner)
                .module
                .into(),
            span,
        }
    }

    fn action(&self, raw: relation::Action<'_>) -> Action {
        let name = self
            .action_names
            .get(raw.name)
            .map_or_else(|| Arc::from(raw.name), Arc::clone);
        let module = self
            .action_modules
            .get(raw.enclosing)
            .map_or_else(|| Arc::clone(&self.next_module), Arc::clone);
        Action {
            name,
            module,
            span: raw.span,
            ordinal: raw.ordinal,
        }
    }

    fn get_compiled_next(&self) -> Option<&(relation::CompiledNext<'m, 'p>, Vec<Option<Action>>)> {
        if self.reference_mode {
            return None;
        }
        self.compiled_next
            .get_or_init(|| {
                if self.requires_serial_evaluation() {
                    return None;
                }
                let Cow::Borrowed(expr) = &self.next else {
                    return None;
                };
                let invocation = Invocation::Expression {
                    name: self.next_name(),
                    expression: expr,
                };
                let table = relation::CompiledNext::compile(
                    invocation,
                    self.model.environment(),
                    self.native,
                )?;
                let max_ord = table.actions().map(|a| a.ordinal).max().unwrap_or(0);
                let mut actions = vec![None; max_ord + 1];
                for raw in table.actions() {
                    actions[raw.ordinal] = Some(self.action(raw));
                }
                Some((table, actions))
            })
            .as_ref()
    }

    const fn has_action_properties(&self) -> bool {
        !self.action_properties.is_empty()
    }
}

fn require_uncaptured(predicate: &Predicate<'_, '_>) -> Result<()> {
    if let Predicate::Expression(term) = predicate {
        require_term(term)?;
    }
    Ok(())
}

fn require_term(term: &Term<'_, '_>) -> Result<()> {
    if term.captures.is_empty() {
        Ok(())
    } else {
        unsupported("factored predicate with lexical captures")
    }
}

fn unsupported<T>(message: impl Into<String>) -> Result<T> {
    Err(ProviderError::Unsupported(Diagnostic::Unsupported(
        message.into(),
    )))
}

const fn native_error(kind: NativeErrorKind, diagnostic: Diagnostic) -> ProviderError<Diagnostic> {
    ProviderError::Native { kind, diagnostic }
}

fn evaluation(site: Location, error: EvalError) -> ProviderError<Diagnostic> {
    let diagnostic = |error| Diagnostic::Evaluation {
        site,
        error: Box::new(error),
    };
    match &error.kind {
        ErrorKind::AssertionFailed(_) => {
            native_error(NativeErrorKind::Assertion, diagnostic(error))
        }
        ErrorKind::Unsupported(_)
        | ErrorKind::UnsupportedOperator(_)
        | ErrorKind::NonEnumerable(_)
        | ErrorKind::SymbolicValue(_)
        | ErrorKind::Value(
            ValueError::MissingTextOrder
            | ValueError::UnorderedRuntimeString
            | ValueError::UnsupportedStringTupleUnit
            | ValueError::UnsupportedFunctionFieldName
            | ValueError::UnsupportedFunctionDomainOrder
            | ValueError::UnsupportedIntervalEnumeration,
        ) => ProviderError::Unsupported(diagnostic(error)),
        ErrorKind::DepthLimit | ErrorKind::WorkLimit => ProviderError::Resource(diagnostic(error)),
        _ => ProviderError::Evaluation(diagnostic(error)),
    }
}
