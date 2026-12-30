//! Typed Rust library facade for parsing, inspecting, and model-checking TLA+ specifications.

use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::time::{Duration, Instant};

use diodor_model::temporal::{CompiledTemporal, PropertyClass};
use diodor_model::{BindError, DeclarationKind, DiagnosticKind, Level, Program, StartupError};
use diodor_order::FreshOrder;
use diodor_search::{Observer, Outcome, ProviderError, Violation, Witness};
use diodor_syntax::module::{Module, parse_module};
use diodor_temporal::{EdgeId, Lasso};
use diodor_values::Native;

use crate::args::{CheckOptions, LivenessSchedule, Workers};
use crate::provider::{Action, CheckReport as SearchReport, ConfiguredProvider, Diagnostic, State};
use crate::temporal::{self, ConcreteGraph, TemporalStateCache};
pub use crate::{
    CheckError, CheckReport, CheckStatus, Counterexample, DefinitionInfo, DefinitionKind,
    DefinitionLevel, ModuleInfo, Sources, StopReason, TraceStep, ViolationKind,
};

/// Parse and statically inspect a TLA+ specification without running model checking.
///
/// # Errors
///
/// Returns a [`CheckError`] if any module fails to parse, fails semantic checking,
/// or fails level inference.
pub fn inspect(sources: &Sources) -> Result<ModuleInfo, CheckError> {
    let mut modules = parse_source_modules(sources)?;
    diodor_model::add_embedded_modules(&mut modules);
    let program = Program::check(sources.root(), &modules).map_err(|e| map_bind_error(&e))?;
    let executable = program.lower().map_err(|e| map_bind_error(&e))?;
    let levels = executable
        .declaration_levels()
        .map_err(|error| CheckError::Semantic(error.to_string()))?;
    Ok(build_module_info(&program, &levels))
}

/// Model-check a TLA+ specification from in-memory or disk-loaded [`Sources`].
///
/// # Errors
///
/// Returns a [`CheckError`] if parsing, binding, configuration, or runtime
/// evaluation fails, or if an unsupported option or feature is requested.
pub fn check(
    sources: &Sources,
    cfg_text: &str,
    options: &CheckOptions,
) -> Result<CheckReport, CheckError> {
    if options.continue_after_violation {
        return Err(CheckError::Unsupported(
            "continue after violation is unsupported".to_owned(),
        ));
    }
    if options.coverage_minutes.is_some() {
        return Err(CheckError::Unsupported(
            "coverage reporting is unsupported".to_owned(),
        ));
    }
    let config =
        diodor_config::parse(cfg_text).map_err(|error| CheckError::Config(error.to_string()))?;
    let mut modules = parse_source_modules(sources)?;
    diodor_model::add_embedded_modules(&mut modules);
    let program = Program::check(sources.root(), &modules).map_err(|e| map_bind_error(&e))?;
    let executable = program.lower().map_err(|e| map_bind_error(&e))?;
    let mut model = executable.bind(&config).map_err(|e| map_bind_error(&e))?;

    crate::clear_worker_caches();
    let mut order = FreshOrder::compute(&config, sources.root(), |name| {
        sources
            .get(name)
            .or_else(|| (name == "Bags").then_some(crate::BAGS_IDENTIFIER_ORDER))
    })
    .map_err(|error| CheckError::Unsupported(error.to_string()))?;

    let (startup, _effects) = crate::prepare_startup(&mut model, &mut order);
    let serial_effects = startup.map_err(map_startup_error)?;

    let mut provider = ConfiguredProvider::from_order(&model, &order)
        .with_startup(serial_effects)
        .with_fingerprint(options.fingerprint);
    let compiled = provider.compile_temporal().map_err(|error| {
        if matches!(
            error.kind,
            DiagnosticKind::Unsupported("temporal expansion limit")
        ) {
            CheckError::ResourceLimit(error.to_string())
        } else {
            CheckError::Unsupported(error.to_string())
        }
    })?;
    let temporal = compiled.as_ref().filter(|compiled| {
        compiled
            .properties()
            .iter()
            .any(|property| property.class == PropertyClass::ProperTemporal)
    });
    if temporal.is_some() && (model.view.is_some() || model.symmetry.is_some()) {
        return Err(CheckError::Unsupported(
            "temporal checking with VIEW or SYMMETRY".to_owned(),
        ));
    }

    let ctx = RunCtx {
        provider: &provider,
        order: &order,
        options,
    };
    ctx.run(temporal)
}

fn parse_source_modules(sources: &Sources) -> Result<Vec<Module<'_>>, CheckError> {
    sources
        .modules()
        .iter()
        .map(|(name, text)| {
            parse_module(text).map_err(|diagnostic| match diagnostic.kind {
                diodor_syntax::DiagnosticKind::UnsupportedSyntax
                | diodor_syntax::DiagnosticKind::UnknownOperator => {
                    CheckError::Unsupported(format!("{name}: {diagnostic}"))
                }
                diodor_syntax::DiagnosticKind::ExpressionDepth => {
                    CheckError::ResourceLimit(format!("{name}: {diagnostic}"))
                }
                _ => CheckError::Syntax(format!("{name}: {diagnostic}")),
            })
        })
        .collect()
}

fn map_bind_error(error: &BindError) -> CheckError {
    if error
        .diagnostics()
        .iter()
        .all(|issue| matches!(issue.kind, DiagnosticKind::Unsupported(_)))
    {
        CheckError::Unsupported(error.to_string())
    } else {
        CheckError::Semantic(error.to_string())
    }
}

fn map_startup_error(error: StartupError) -> CheckError {
    match error {
        StartupError::ConstantView { name, .. } => {
            CheckError::Config(format!("the view function {name} cannot be a constant"))
        }
        error @ StartupError::ConstantBehavior { .. } => CheckError::Config(error.to_string()),
        error => CheckError::Unsupported(error.to_string()),
    }
}

fn map_temporal_error(error: &temporal::Error) -> CheckError {
    match error.status() {
        3 => CheckError::Unsupported(error.to_string()),
        4 => CheckError::ResourceLimit(error.to_string()),
        _ => CheckError::Evaluation(error.to_string()),
    }
}

fn build_module_info(program: &Program<'_, '_>, levels: &[Level]) -> ModuleInfo {
    let root = program.root();
    let (mut variables, mut constants, mut definitions) = (Vec::new(), Vec::new(), Vec::new());

    for (decl, &level) in program.declarations().iter().zip(levels) {
        let Some(name) = decl.name else {
            continue;
        };
        if program.lookup(root, name) != Some(decl.id) {
            continue;
        }
        let kind = match decl.kind {
            DeclarationKind::Variable => {
                variables.push(name.to_owned());
                DefinitionKind::Variable
            }
            DeclarationKind::Constant => {
                constants.push(name.to_owned());
                DefinitionKind::Constant
            }
            DeclarationKind::Operator => DefinitionKind::Operator,
            DeclarationKind::Assumption | DeclarationKind::Theorem | DeclarationKind::Standard => {
                continue;
            }
        };
        definitions.push(DefinitionInfo {
            name: name.to_owned(),
            kind,
            arity: decl.arity,
            level: match level {
                Level::Constant => DefinitionLevel::Constant,
                Level::State => DefinitionLevel::State,
                Level::Action => DefinitionLevel::Action,
                Level::Temporal => DefinitionLevel::Temporal,
            },
            module: decl.module.to_owned(),
        });
    }

    ModuleInfo {
        module: root.to_owned(),
        variables,
        constants,
        definitions,
    }
}

struct PeriodicPrefix<'m, 't, 'a, 'p, 'src> {
    compiled: &'t CompiledTemporal<'m, 'a, 'p, 'src>,
    workers: usize,
    started: Instant,
    next_check: usize,
    found: Option<(&'m str, Lasso)>,
    cache: TemporalStateCache,
    disabled: bool,
}

impl<'m, 't, 'a, 'p, 'src> PeriodicPrefix<'m, 't, 'a, 'p, 'src> {
    fn new(compiled: &'t CompiledTemporal<'m, 'a, 'p, 'src>, workers: usize) -> Self {
        Self {
            compiled,
            workers,
            started: Instant::now(),
            next_check: 50_000,
            found: None,
            cache: TemporalStateCache::new(),
            disabled: false,
        }
    }
}

struct EarlyTemporal<'m> {
    found: Option<(&'m str, Lasso)>,
    cache: Option<TemporalStateCache>,
}

struct ApiObserver<'m, 't, 'a, 'p, 'src> {
    max_states: Option<usize>,
    liveness: Option<PeriodicPrefix<'m, 't, 'a, 'p, 'src>>,
}

impl<'m> ApiObserver<'m, '_, '_, '_, '_> {
    fn take_temporal(&mut self) -> EarlyTemporal<'m> {
        match self.liveness.as_mut() {
            Some(live) => EarlyTemporal {
                found: live.found.take(),
                cache: (!live.disabled).then(|| std::mem::take(&mut live.cache)),
            },
            None => EarlyTemporal {
                found: None,
                cache: None,
            },
        }
    }
}

impl Observer<ConfiguredProvider<'_, '_, '_, '_, '_>> for ApiObserver<'_, '_, '_, '_, '_> {
    fn observes_raw_successors(&self) -> bool {
        false
    }

    fn max_states(&self) -> Option<usize> {
        self.max_states
    }

    fn after_layer(
        &mut self,
        expanded_count: usize,
        states: &[diodor_search::Node<State, Action>],
        edges: &[diodor_search::Edge<State, Action>],
    ) -> ControlFlow<()> {
        let Some(live) = self.liveness.as_mut() else {
            return ControlFlow::Continue(());
        };
        if live.disabled
            || live.found.is_some()
            || expanded_count < live.next_check
            || live.started.elapsed() < Duration::from_secs(5)
        {
            return ControlFlow::Continue(());
        }
        match temporal::check_prefix_with_workers(
            live.compiled,
            &states[..expanded_count],
            edges,
            live.workers,
            &mut live.cache,
        ) {
            Ok(Some(violation)) => {
                live.found = Some(violation);
                ControlFlow::Break(())
            }
            Ok(None) => {
                live.next_check = expanded_count
                    .saturating_mul(4)
                    .max(expanded_count.saturating_add(50_000));
                ControlFlow::Continue(())
            }
            Err(_) => {
                live.disabled = true;
                ControlFlow::Continue(())
            }
        }
    }
}

struct RunCtx<'a, 'm, 'c, 'p, 'ast, 'src> {
    provider: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    order: &'a FreshOrder,
    options: &'a CheckOptions,
}

impl<'m, 'c, 'p, 'ast, 'src> RunCtx<'_, 'm, 'c, 'p, 'ast, 'src> {
    fn allow_periodic(&self) -> bool {
        self.options.liveness_schedule != Some(LivenessSchedule::FinalOnly)
    }

    fn run(
        &self,
        temporal: Option<&CompiledTemporal<'_, '_, '_, '_>>,
    ) -> Result<CheckReport, CheckError> {
        let workers = match self.options.workers {
            None => diodor_search::Workers::Serial,
            Some(Workers::Count(count)) => diodor_search::Workers::Count(count),
            Some(Workers::Auto) => diodor_search::Workers::Auto,
        };
        let parallel = matches!(workers, diodor_search::Workers::Auto)
            || matches!(workers, diodor_search::Workers::Count(count) if count.get() > 1);
        let online = self.enable_online_edgeless(temporal, parallel);
        let retain = temporal.is_some() && !online;
        let (effective_workers, report, early) =
            self.execute_search(temporal, workers, parallel, retain);
        self.build_report(temporal, effective_workers, &report, early)
    }

    fn enable_online_edgeless(
        &self,
        temporal: Option<&CompiledTemporal<'_, '_, '_, '_>>,
        parallel: bool,
    ) -> bool {
        if let Some(compiled) = temporal
            && !self.provider.requires_serial_evaluation()
            && !(parallel && self.provider.model().uses_runtime_strings())
            && let Some(compiled_next) = self.provider.compiled_next_ref()
            && let Some((p_slot, fair_ordinal)) =
                temporal::plan_online_edgeless(self.provider.model(), compiled, compiled_next)
        {
            self.provider.enable_online_edgeless(p_slot, fair_ordinal);
            true
        } else {
            false
        }
    }

    fn execute_search<'t>(
        &self,
        temporal: Option<&CompiledTemporal<'t, '_, '_, '_>>,
        workers: diodor_search::Workers,
        parallel: bool,
        retain: bool,
    ) -> (
        diodor_search::Workers,
        SearchReport<'m, 'c, 'p, 'ast, 'src>,
        EarlyTemporal<'t>,
    ) {
        let periodic = retain && self.allow_periodic();
        let temporal_workers = self.temporal_worker_count(workers);
        let mut observer = ApiObserver {
            max_states: self.options.max_states.map(NonZeroUsize::get),
            liveness: periodic
                .then_some(temporal)
                .flatten()
                .map(|c| PeriodicPrefix::new(c, temporal_workers)),
        };
        let report = self.provider.check_with_state_retention(
            workers,
            self.options.disable_deadlock,
            retain,
            retain,
            &mut observer,
        );
        let may_retry = parallel
            && !self.provider.requires_serial_evaluation()
            && self.provider.model().uses_runtime_strings();
        if may_retry && is_unordered_runtime_string(&report.outcome) {
            let mut retry_obs = ApiObserver {
                max_states: self.options.max_states.map(NonZeroUsize::get),
                liveness: (temporal.is_some() && self.allow_periodic())
                    .then_some(temporal)
                    .flatten()
                    .map(|c| PeriodicPrefix::new(c, 1)),
            };
            let retry = self.provider.check_with_state_retention(
                diodor_search::Workers::Serial,
                self.options.disable_deadlock,
                temporal.is_some(),
                temporal.is_some(),
                &mut retry_obs,
            );
            return (
                diodor_search::Workers::Serial,
                retry,
                retry_obs.take_temporal(),
            );
        }
        (workers, report, observer.take_temporal())
    }

    fn build_report<'t>(
        &self,
        temporal: Option<&CompiledTemporal<'t, '_, '_, '_>>,
        workers: diodor_search::Workers,
        report: &SearchReport<'_, '_, '_, '_, '_>,
        early: EarlyTemporal<'t>,
    ) -> Result<CheckReport, CheckError> {
        let distinct_states = report
            .counters
            .map_or(report.graph.states.len(), |c| c.distinct);
        let generated_states = report.counters.map_or(distinct_states, |c| c.generated);
        let queued = report.counters.map_or(0, |c| c.queued);
        let mut depth = report.depth;

        let status = match &report.outcome {
            Outcome::Success => {
                if self
                    .options
                    .max_states
                    .is_some_and(|limit| distinct_states >= limit.get() && queued > 0)
                {
                    CheckStatus::Incomplete(StopReason::MaxStatesReached)
                } else if let Some(compiled) = temporal {
                    match self.check_temporal(compiled, report, workers, early)? {
                        Some(ce) => {
                            depth = None;
                            CheckStatus::Violated(ce)
                        }
                        None => self.evaluate_postcondition(report, depth)?,
                    }
                } else {
                    self.evaluate_postcondition(report, depth)?
                }
            }
            Outcome::Violation { kind, witness } => {
                CheckStatus::Violated(self.build_safety_ce(kind, witness.as_ref())?)
            }
            Outcome::Error { error, .. } => return Err(map_provider_error(error)),
            Outcome::WorkerPoolError(msg) => return Err(CheckError::ResourceLimit(msg.clone())),
            Outcome::ObserverError { message, .. } => {
                return Err(CheckError::Evaluation(message.clone()));
            }
        };

        Ok(CheckReport {
            distinct_states,
            generated_states,
            depth,
            status,
        })
    }

    fn evaluate_postcondition(
        &self,
        report: &SearchReport<'_, '_, '_, '_, '_>,
        depth: Option<usize>,
    ) -> Result<CheckStatus, CheckError> {
        let stats = diodor_eval::TlcStats {
            generated: report
                .counters
                .map_or(0, |c| i32::try_from(c.generated).unwrap_or(i32::MAX)),
            distinct: report
                .counters
                .map_or(0, |c| i32::try_from(c.distinct).unwrap_or(i32::MAX)),
            level: depth.map_or(0, |d| i32::try_from(d).unwrap_or(i32::MAX)),
            queue: report
                .counters
                .map_or(0, |c| i32::try_from(c.queued).unwrap_or(i32::MAX)),
        };
        match self.provider.evaluate_postcondition(stats) {
            Ok(Some((name, false))) => Ok(CheckStatus::Violated(Counterexample {
                kind: ViolationKind::Postcondition(name.to_owned()),
                steps: Vec::new(),
                loop_start: None,
            })),
            Ok(_) => Ok(CheckStatus::Satisfied),
            Err(error) => Err(CheckError::Evaluation(error.to_string())),
        }
    }

    fn check_temporal<'t>(
        &self,
        compiled: &CompiledTemporal<'t, '_, '_, '_>,
        report: &SearchReport<'_, '_, '_, '_, '_>,
        workers: diodor_search::Workers,
        early: EarlyTemporal<'t>,
    ) -> Result<Option<Counterexample>, CheckError> {
        let mut state_cache = early.cache;
        if let Some((property, lasso)) = early.found {
            return self
                .build_lasso_ce(&report.graph, property, &lasso)
                .map(Some);
        }
        let temporal_workers = self.temporal_worker_count(workers);
        if report.graph.edges.is_none() {
            if report
                .counters
                .is_some_and(|c| self.provider.online_edgeless_proved(c.distinct))
            {
                return Ok(None);
            }
            if !report.graph.states.is_empty() {
                match temporal::try_check_edgeless(compiled, &report.graph, temporal_workers) {
                    Ok(true) => return Ok(None),
                    Ok(false) => {}
                    Err(error) => return Err(map_temporal_error(&error)),
                }
            }
        }
        let fallback_report;
        let mut fallback_early = None;
        let graph = if report.graph.edges.is_some() {
            &report.graph
        } else {
            let mut obs = ApiObserver {
                max_states: None,
                liveness: self
                    .allow_periodic()
                    .then(|| PeriodicPrefix::new(compiled, temporal_workers)),
            };
            fallback_report = self.provider.check_with_state_retention(
                workers,
                self.options.disable_deadlock,
                true,
                true,
                &mut obs,
            );
            let fallback_early_progress = obs.take_temporal();
            fallback_early = fallback_early_progress.found;
            state_cache = fallback_early_progress.cache;
            if !matches!(fallback_report.outcome, Outcome::Success) {
                return Err(CheckError::Evaluation(
                    "temporal fallback search failed".to_owned(),
                ));
            }
            &fallback_report.graph
        };
        let result = match fallback_early {
            Some(violation) => Ok(Some(violation)),
            None => {
                temporal::check_with_workers_cached(compiled, graph, temporal_workers, state_cache)
            }
        };
        match result {
            Ok(Some((property, lasso))) => self.build_lasso_ce(graph, property, &lasso).map(Some),
            Ok(None) => Ok(None),
            Err(error) => Err(map_temporal_error(&error)),
        }
    }

    fn temporal_worker_count(&self, workers: diodor_search::Workers) -> usize {
        if self.provider.requires_serial_evaluation() {
            return 1;
        }
        let hardware = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        match workers {
            diodor_search::Workers::Serial => 1,
            diodor_search::Workers::Count(count) => count.get().min(hardware),
            diodor_search::Workers::Auto => hardware,
        }
    }

    fn build_safety_ce(
        &self,
        kind: &Violation<String>,
        witness: Option<&Witness<State, Action>>,
    ) -> Result<Counterexample, CheckError> {
        let violation_kind = match kind {
            Violation::ConstantInvariant(name) => ViolationKind::ConstantInvariant(name.clone()),
            Violation::ConstantProperty(name) => ViolationKind::ConstantProperty(name.clone()),
            Violation::InitialInvariant(name) => ViolationKind::InitialInvariant(name.clone()),
            Violation::ImpliedInitialProperty(name) => {
                ViolationKind::ImpliedInitialProperty(name.clone())
            }
            Violation::Invariant(name) => ViolationKind::Invariant(name.clone()),
            Violation::ActionProperty(name) => ViolationKind::ActionProperty(name.clone()),
            Violation::Deadlock => ViolationKind::Deadlock,
        };
        let Some(witness) = witness else {
            return Ok(Counterexample {
                kind: violation_kind,
                steps: Vec::new(),
                loop_start: None,
            });
        };
        let variables = self.resolve_variables()?;
        let native = self.order.native();
        let mut steps = Vec::with_capacity(witness.steps.len() + 1);
        let first_next = witness.steps.first().map(|step| step.target.as_ref());
        steps.push(TraceStep {
            action: None,
            assignments: self.format_state(&variables, native, &witness.initial, first_next)?,
        });
        for (index, step) in witness.steps.iter().enumerate() {
            let next_state = witness
                .steps
                .get(index + 1)
                .map(|next| next.target.as_ref());
            steps.push(TraceStep {
                action: Some(step.action.name.as_ref().to_owned()),
                assignments: self.format_state(&variables, native, &step.target, next_state)?,
            });
        }
        Ok(Counterexample {
            kind: violation_kind,
            steps,
            loop_start: None,
        })
    }

    fn build_lasso_ce(
        &self,
        graph: &ConcreteGraph,
        property: &str,
        lasso: &Lasso,
    ) -> Result<Counterexample, CheckError> {
        let edges = graph
            .edges
            .as_ref()
            .ok_or_else(|| CheckError::Evaluation("missing temporal edges".to_owned()))?;
        let Some((&_closing, cycle_steps)) = lasso.cycle.split_last() else {
            return Err(CheckError::Evaluation("empty temporal cycle".to_owned()));
        };
        let variables = self.resolve_variables()?;
        let native = self.order.native();
        let initial = usize::try_from(lasso.initial.0)
            .map_err(|_| CheckError::Evaluation("invalid initial state id".to_owned()))?;
        let mut steps = Vec::with_capacity(1 + lasso.prefix.len() + cycle_steps.len());
        steps.push(TraceStep {
            action: None,
            assignments: self.format_state(
                &variables,
                native,
                &graph.states[initial].state,
                None,
            )?,
        });
        for &EdgeId(id) in lasso.prefix.iter().chain(cycle_steps) {
            let id = usize::try_from(id)
                .map_err(|_| CheckError::Evaluation("invalid edge id".to_owned()))?;
            let (action, state) = if let Some(edge) = edges.get(id) {
                (
                    Some(edge.action.name.as_ref().to_owned()),
                    edge.target.as_ref(),
                )
            } else {
                (None, graph.states[id - edges.len()].state.as_ref())
            };
            steps.push(TraceStep {
                action,
                assignments: self.format_state(&variables, native, state, None)?,
            });
        }
        Ok(Counterexample {
            kind: ViolationKind::TemporalProperty(property.to_owned()),
            steps,
            loop_start: Some(lasso.prefix.len()),
        })
    }

    fn resolve_variables(&self) -> Result<Vec<(&str, &str)>, CheckError> {
        let slots = self.provider.loader_slots().map_err(|error| {
            CheckError::Evaluation(format!("cannot resolve state variables: {error:?}"))
        })?;
        Ok(self
            .order
            .state_slots()
            .iter()
            .zip(slots)
            .map(|(slot, key)| (slot.name.as_str(), key))
            .collect())
    }

    fn format_state(
        &self,
        variables: &[(&str, &str)],
        native: Native<'_>,
        state: &State,
        next: Option<&State>,
    ) -> Result<Vec<(String, String)>, CheckError> {
        if let Ok(Some(alias)) = self.provider.evaluate_alias(state, next)
            && alias.kind() == diodor_values::Kind::Record
            && let Ok(entries) = alias.entries()
        {
            return entries
                .filter_map(|(field, val)| {
                    field.as_str().map(|name| {
                        native
                            .format(val)
                            .map(|formatted| (name.to_owned(), formatted))
                            .map_err(|error| CheckError::Evaluation(error.to_string()))
                    })
                })
                .collect();
        }
        variables
            .iter()
            .map(|&(name, key)| {
                let formatted = state
                    .get(key)
                    .map_or_else(|| Ok("null".to_owned()), |value| native.format(value))
                    .map_err(|error| CheckError::Evaluation(error.to_string()))?;
                Ok((name.to_owned(), formatted))
            })
            .collect()
    }
}

fn is_unordered_runtime_string<S, A, P>(outcome: &Outcome<S, A, P, Diagnostic>) -> bool {
    matches!(
        outcome,
        Outcome::Error {
            error: ProviderError::Unsupported(Diagnostic::Evaluation { error, .. }),
            ..
        } if matches!(
            error.kind,
            diodor_eval::ErrorKind::Value(diodor_values::ValueError::UnorderedRuntimeString)
        )
    )
}

fn map_provider_error(error: &ProviderError<Diagnostic>) -> CheckError {
    match error {
        ProviderError::Unsupported(issue) => CheckError::Unsupported(issue.to_string()),
        ProviderError::Resource(issue) => CheckError::ResourceLimit(issue.to_string()),
        ProviderError::Native {
            diagnostic: issue @ Diagnostic::FalseAssumption(_),
            ..
        }
        | ProviderError::Evaluation(issue @ Diagnostic::FalseAssumption(_)) => {
            CheckError::AssumptionViolation(issue.to_string())
        }
        ProviderError::Native { diagnostic, .. } | ProviderError::Evaluation(diagnostic) => {
            CheckError::Evaluation(diagnostic.to_string())
        }
    }
}
