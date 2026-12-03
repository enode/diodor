use std::fs;
use std::io::{self, BufWriter, Write};
use std::ops::ControlFlow;
use std::path::Path;
use std::time::{Duration, Instant};

use diodor_config::{Config, Directive, Keyword};
use diodor_eval::Evaluator;
use diodor_model::temporal::{CompiledTemporal, PropertyClass};
use diodor_model::{
    BindError, DeclarationKind, DiagnosticKind, Location, Model, Program, SourceSet, StartupError,
    parse_sources,
};
use diodor_order::{FreshOrder, SymbolKind};
use diodor_search::{
    ErrorTrace, Generation, Observer, Outcome, Phase, ProviderError, TransitionProvider as _,
    Violation, Witness,
};
use diodor_syntax::Span;
use diodor_syntax::module::{LoadErrorKind, ModuleSource};
use diodor_temporal::{EdgeId, Lasso};
use diodor_values::Native;

use crate::provider::{Action, CheckReport, ConfiguredProvider, Diagnostic, State};
use crate::temporal::{self, ConcreteGraph};
use crate::{
    CheckOptions, DumpFormat, ExecutionProfile, LivenessSchedule, ResolvedInputs, RunError,
    Workers, state_output,
};

pub(crate) fn execute(
    inputs: &ResolvedInputs,
    options: &CheckOptions,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    execute_with_profile(inputs, options, ExecutionProfile::Optimized, stdout)
}

pub(crate) fn execute_with_profile(
    inputs: &ResolvedInputs,
    options: &CheckOptions,
    profile: ExecutionProfile,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    let started = Instant::now();
    if options.continue_after_violation {
        return diagnostic(stdout, 3, "unsupported: -continue");
    }
    if options.coverage_minutes.is_some() {
        return diagnostic(
            stdout,
            3,
            "unsupported: -coverage requires TLC's source-location expression tree and parameterized action counts",
        );
    }
    let source = match fs::read_to_string(&inputs.config) {
        Ok(source) => source,
        Err(error) => {
            return diagnostic(stdout, 1, format!("{}: {error}", inputs.config.display()));
        }
    };
    let config = match diodor_config::parse(&source) {
        Ok(config) => config,
        Err(error) => {
            return diagnostic(stdout, 151, format!("{}:{error}", inputs.config.display()));
        }
    };
    let sources = match SourceSet::load_path_with_dirs(&inputs.root, &options.library_dirs) {
        Ok(sources) => sources,
        Err(error) => {
            let code = match &error.kind {
                LoadErrorKind::Io(_) => 1,
                LoadErrorKind::Structure(diagnostic) => syntax_status(diagnostic.kind),
                _ => 150,
            };
            return diagnostic(stdout, code, error);
        }
    };
    let modules = match parse_sources(&sources) {
        Ok(modules) => modules,
        Err(error) => return diagnostic(stdout, syntax_status(error.diagnostic.kind), error),
    };
    let program = match Program::check(sources.root().name(), &modules) {
        Ok(program) => program,
        Err(error) => return binding_error(stdout, &error, None),
    };
    let executable = match program.lower() {
        Ok(executable) => executable,
        Err(error) => return binding_error(stdout, &error, None),
    };
    let mut model = match executable.bind(&config) {
        Ok(model) => model,
        Err(error) => return binding_error(stdout, &error, Some((&config, &program))),
    };
    check_model(
        &mut model, &config, &sources, options, profile, started, stdout,
    )
}

fn check_model(
    model: &mut Model<'_, '_, '_, '_>,
    config: &Config,
    sources: &SourceSet,
    options: &CheckOptions,
    profile: ExecutionProfile,
    started: Instant,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    crate::clear_worker_caches();
    if let Some(directory) = &options.metadata_dir
        && let Err(error) = fs::create_dir_all(directory)
    {
        return diagnostic(stdout, 1, format!("{}: {error}", directory.display()));
    }
    let mut order = match FreshOrder::compute(config, sources.root().name(), |name| {
        sources.get(name).map(ModuleSource::text).or_else(|| {
            (name == "Bags").then_some("---- MODULE Bags ----\nLOCAL INSTANCE Naturals\n====\n")
        })
    }) {
        Ok(order) => order,
        Err(error) => return diagnostic(stdout, 3, format!("unsupported: {error}")),
    };
    let (startup, effects) = prepare_startup(model, &mut order);
    for effect in effects {
        writeln!(stdout, "{effect}")?;
    }
    let serial_effects = match startup {
        Ok(serial_effects) => serial_effects,
        Err(error) => {
            return match error {
                StartupError::ConstantView { name, .. } => diagnostic(
                    stdout,
                    151,
                    format_args!("The view function {name} cannot be a constant."),
                ),
                error @ StartupError::ConstantBehavior { .. } => diagnostic(stdout, 151, error),
                error => diagnostic(stdout, 3, error),
            };
        }
    };
    let mut provider = ConfiguredProvider::from_order(model, &order)
        .with_startup(serial_effects)
        .with_reference_mode(profile == ExecutionProfile::Reference)
        .with_fingerprint(options.fingerprint);
    let compiled = match provider.compile_temporal() {
        Ok(compiled) => compiled,
        Err(error) => {
            let status = match error.kind {
                DiagnosticKind::Unsupported("temporal expansion limit") => 4,
                _ => 3,
            };
            return diagnostic(
                stdout,
                status,
                format_args!("temporal compilation: {error}"),
            );
        }
    };
    let temporal = compiled.as_ref().filter(|compiled| {
        compiled
            .properties()
            .iter()
            .any(|property| property.class == PropertyClass::ProperTemporal)
    });
    if temporal.is_some() && (model.view.is_some() || model.symmetry.is_some()) {
        return diagnostic(stdout, 3, "temporal checking with VIEW or SYMMETRY");
    }
    search_model(&provider, &order, temporal, options, started, stdout)
}

fn search_model(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    order: &FreshOrder,
    temporal: Option<&CompiledTemporal<'_, '_, '_, '_>>,
    options: &CheckOptions,
    started: Instant,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    let reference = provider.is_reference_mode();
    let workers = if reference {
        diodor_search::Workers::Serial
    } else {
        match options.workers {
            None => diodor_search::Workers::Serial,
            Some(Workers::Count(count)) => diodor_search::Workers::Count(count),
            Some(Workers::Auto) => diodor_search::Workers::Auto,
        }
    };
    let parallel_requested = matches!(workers, diodor_search::Workers::Auto)
        || matches!(workers, diodor_search::Workers::Count(count) if count.get() > 1);
    if parallel_requested && provider.requires_serial_evaluation() {
        writeln!(
            stdout,
            "Using 1 worker for native startup effects and string token order."
        )?;
    }
    let dot_dump = options.dump.is_some() && matches!(options.dump_format, DumpFormat::Dot { .. });
    let (retain_edges, online_enabled) = if reference {
        (temporal.is_some() || dot_dump, false)
    } else if dot_dump {
        (true, false)
    } else {
        setup_edgeless_temporal(provider, temporal, parallel_requested)
    };
    let retain_states = (temporal.is_some() && !online_enabled) || options.dump.is_some();
    let (workers, report, retried_serial, early_temporal) = run_search_with_serial_fallback(
        provider,
        temporal,
        options,
        workers,
        (parallel_requested, retain_edges, retain_states),
        stdout,
    )?;
    let renderer = build_trace_renderer(provider, order)?;
    let temporal_workers = if retried_serial {
        1
    } else {
        temporal_worker_count(provider, workers)
    };
    let dump = options
        .dump
        .as_deref()
        .map(|path| (path, options.dump_format));
    let code = render(
        provider,
        &renderer,
        &report,
        (temporal, early_temporal),
        TemporalRunOpts::new(workers, options, temporal_workers, provider),
        (dump, options.max_states.map(std::num::NonZeroUsize::get)),
        stdout,
    )?;
    if report.native_exit_code.is_some() {
        let utc = utc_timestamp_now();
        write!(stdout, "Finished in ")?;
        duration(stdout, started)?;
        writeln!(stdout, " at ({utc})")?;
    }
    Ok(code)
}

fn utc_timestamp_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil-from-days algorithm (UTC Gregorian calendar).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = u64::try_from(z - era * 146_097).unwrap_or(0);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = i64::try_from(yoe).unwrap_or(0) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}")
}

fn build_trace_renderer<'a, 'm: 'a, 'c: 'a, 'p: 'a, 'ast: 'a, 'src: 'a>(
    provider: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    order: &'a FreshOrder,
) -> Result<TraceRenderer<'a, 'm, 'c, 'p, 'ast, 'src>, RunError> {
    let variables = order
        .state_slots()
        .iter()
        .zip(provider.loader_slots().map_err(|error| {
            io::Error::other(format!("cannot resolve state variables: {error:?}"))
        })?)
        .map(|(slot, key)| (slot.name.as_str(), key))
        .collect();
    Ok(TraceRenderer {
        variables,
        native: order.native(),
        provider,
    })
}

struct TemporalProgress<'m> {
    found: Option<(&'m str, Lasso)>,
    cache: Option<temporal::TemporalStateCache>,
}

fn run_search_with_serial_fallback<'m, 'c, 'p, 'ast, 'src, 't>(
    provider: &ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    temporal: Option<&CompiledTemporal<'t, '_, '_, '_>>,
    options: &CheckOptions,
    workers: diodor_search::Workers,
    (parallel_requested, retain_edges, retain_states): (bool, bool, bool),
    stdout: &mut impl Write,
) -> Result<
    (
        diodor_search::Workers,
        CheckReport<'m, 'c, 'p, 'ast, 'src>,
        bool,
        TemporalProgress<'t>,
    ),
    RunError,
> {
    let fallback_possible = temporal.is_some() && !retain_edges;
    let prev_fast_drop = diodor_search::process_exit_fast_drop_enabled();
    if fallback_possible && prev_fast_drop {
        diodor_search::set_process_exit_fast_drop(false);
    }
    let result = run_search_attempt(
        provider,
        temporal,
        options,
        workers,
        (parallel_requested, retain_edges, retain_states),
        stdout,
    );
    if fallback_possible && prev_fast_drop {
        diodor_search::set_process_exit_fast_drop(true);
    }
    result
}

fn run_search_attempt<'m, 'c, 'p, 'ast, 'src, 't>(
    provider: &ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    temporal: Option<&CompiledTemporal<'t, '_, '_, '_>>,
    options: &CheckOptions,
    workers: diodor_search::Workers,
    (parallel_requested, retain_edges, retain_states): (bool, bool, bool),
    stdout: &mut impl Write,
) -> Result<
    (
        diodor_search::Workers,
        CheckReport<'m, 'c, 'p, 'ast, 'src>,
        bool,
        TemporalProgress<'t>,
    ),
    RunError,
> {
    let may_retry_serial = parallel_requested
        && !provider.requires_serial_evaluation()
        && provider.model().uses_runtime_strings();
    let periodic_workers = temporal_worker_count(provider, workers);
    let max_states = options.max_states.map(std::num::NonZeroUsize::get);
    let periodic = retain_edges && allow_periodic_liveness(provider, options);
    if !may_retry_serial {
        let mut observer = Output::new(
            stdout,
            periodic
                .then_some(temporal)
                .flatten()
                .map(|c| PeriodicLiveness::new(c, periodic_workers)),
            max_states,
        );
        let report = provider.check_with_state_retention(
            workers,
            options.disable_deadlock,
            retain_edges,
            retain_states,
            &mut observer,
        );
        return Ok((workers, report, false, observer.take_temporal()));
    }
    let mut buffered = Vec::new();
    let mut observer = Output::new(
        &mut buffered,
        periodic
            .then_some(temporal)
            .flatten()
            .map(|c| PeriodicLiveness::new(c, periodic_workers)),
        max_states,
    );
    let initial = provider.check_with_state_retention(
        workers,
        options.disable_deadlock,
        retain_edges,
        retain_states,
        &mut observer,
    );
    if is_unordered_runtime_string(&initial.outcome) {
        return run_serial_retry(provider, temporal, options, stdout);
    }
    let progress = observer.take_temporal();
    stdout.write_all(&buffered)?;
    Ok((workers, initial, false, progress))
}

fn run_serial_retry<'m, 'c, 'p, 'ast, 'src, 't>(
    provider: &ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    temporal: Option<&CompiledTemporal<'t, '_, '_, '_>>,
    options: &CheckOptions,
    stdout: &mut impl Write,
) -> Result<
    (
        diodor_search::Workers,
        CheckReport<'m, 'c, 'p, 'ast, 'src>,
        bool,
        TemporalProgress<'t>,
    ),
    RunError,
> {
    writeln!(
        stdout,
        "Using 1 worker for native startup effects and string token order."
    )?;
    let dot_dump = options.dump.is_some() && matches!(options.dump_format, DumpFormat::Dot { .. });
    let retry_retain_edges = temporal.is_some() || dot_dump;
    let retry_retain_states = temporal.is_some() || options.dump.is_some();
    let retry_periodic = retry_retain_edges && allow_periodic_liveness(provider, options);
    let mut retry_observer = Output::new(
        stdout,
        retry_periodic
            .then_some(temporal)
            .flatten()
            .map(|c| PeriodicLiveness::new(c, 1)),
        options.max_states.map(std::num::NonZeroUsize::get),
    );
    let report = provider.check_with_state_retention(
        diodor_search::Workers::Serial,
        options.disable_deadlock,
        retry_retain_edges,
        retry_retain_states,
        &mut retry_observer,
    );
    Ok((
        diodor_search::Workers::Serial,
        report,
        true,
        retry_observer.take_temporal(),
    ))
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

fn setup_edgeless_temporal(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    temporal: Option<&CompiledTemporal<'_, '_, '_, '_>>,
    parallel_requested: bool,
) -> (bool, bool) {
    let online_enabled = if let Some(compiled) = temporal
        && !provider.requires_serial_evaluation()
        && !(parallel_requested && provider.model().uses_runtime_strings())
        && let Some(compiled_next) = provider.compiled_next_ref()
        && let Some((p_slot, fair_ordinal)) =
            temporal::plan_online_edgeless(provider.model(), compiled, compiled_next)
    {
        provider.enable_online_edgeless(p_slot, fair_ordinal);
        true
    } else {
        false
    };
    let retain_edges = temporal.is_some() && !online_enabled;
    (retain_edges, online_enabled)
}

fn temporal_worker_count(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    workers: diodor_search::Workers,
) -> usize {
    if provider.requires_serial_evaluation() {
        return 1;
    }
    let hardware = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    match workers {
        diodor_search::Workers::Serial => 1,
        diodor_search::Workers::Count(count) => count.get().min(hardware),
        diodor_search::Workers::Auto => hardware,
    }
}

pub(crate) fn prepare_startup(
    model: &mut Model<'_, '_, '_, '_>,
    order: &mut FreshOrder,
) -> (Result<bool, StartupError>, Vec<String>) {
    order.start_runtime();
    let mut constants: Vec<_> = order
        .context_entries()
        .iter()
        .filter(|entry| entry.kind == SymbolKind::Constant)
        .collect();
    // ModuleNode reverses the constant declarations returned by Hashtable.
    constants.sort_unstable_by_key(|entry| (entry.bucket, std::cmp::Reverse(entry.chain)));
    let names: Vec<_> = constants
        .into_iter()
        .map(|entry| entry.name.as_str())
        .collect();
    let mut evaluator = Evaluator::new(order.native());
    let startup = model.prepare_startup_in_order(&mut evaluator, &names);
    let startup = startup.and_then(|serial_effects| {
        order
            .intern_first_action()
            .map_err(StartupError::ActionName)?;
        Ok(serial_effects)
    });
    (startup, evaluator.take_effects())
}

pub(crate) const fn syntax_status(kind: diodor_syntax::DiagnosticKind) -> u8 {
    match kind {
        diodor_syntax::DiagnosticKind::UnsupportedSyntax
        | diodor_syntax::DiagnosticKind::UnknownOperator => 3,
        diodor_syntax::DiagnosticKind::ExpressionDepth => 4,
        _ => 150,
    }
}

fn binding_error(
    stdout: &mut impl Write,
    error: &BindError,
    binding: Option<(&Config, &Program<'_, '_>)>,
) -> Result<u8, RunError> {
    if error
        .diagnostics()
        .iter()
        .all(|issue| matches!(issue.kind, DiagnosticKind::Unsupported(_)))
    {
        return diagnostic(stdout, 3, error);
    }
    for issue in error.diagnostics() {
        if let (
            Some((_, program)),
            Location::Source { module, span },
            DiagnosticKind::MissingConstant,
        ) = (binding, &issue.location, issue.kind)
            && let Some(name) = constant_at(program, module, *span)
        {
            writeln!(
                stdout,
                "Error: The constant parameter {name} is not assigned a value by the configuration file."
            )?;
        } else if let (Some((config, _)), Location::Config(span), DiagnosticKind::UnknownName) =
            (binding, &issue.location, issue.kind)
            && let Some((role, name)) = selector_at(config, *span)
        {
            writeln!(
                stdout,
                "Error: The {role} {name} specified in the configuration file\nis not defined in the specification."
            )?;
        } else {
            writeln!(stdout, "Error: {issue}")?;
        }
    }
    Ok(if binding.is_some() { 151 } else { 150 })
}

fn constant_at<'src>(program: &Program<'_, 'src>, module: &str, span: Span) -> Option<&'src str> {
    program
        .declarations()
        .iter()
        .find(|declaration| {
            declaration.kind == DeclarationKind::Constant
                && declaration.module == module
                && declaration.span == Some(span)
        })
        .and_then(|declaration| declaration.name)
}

fn selector_at(config: &Config, span: diodor_config::Span) -> Option<(&'static str, &str)> {
    config.directives.iter().find_map(|entry| {
        let role = match entry.keyword {
            Keyword::Init => "initial predicate",
            Keyword::Next => "next state action",
            Keyword::Specification => "specification",
            Keyword::Invariant | Keyword::Invariants => "invariant",
            Keyword::Property | Keyword::Properties => "property",
            Keyword::Constraint | Keyword::Constraints => "constraint",
            Keyword::ActionConstraint | Keyword::ActionConstraints => "action constraint",
            _ => return None,
        };
        let names = match &entry.body {
            Directive::Name(name) => std::slice::from_ref(name),
            Directive::Names(names) => names,
            _ => return None,
        };
        let name = names.iter().find(|name| name.span == span)?;
        Some((role, name.value.as_str()))
    })
}

fn diagnostic(
    stdout: &mut impl Write,
    status: u8,
    message: impl std::fmt::Display,
) -> Result<u8, RunError> {
    match status {
        3 => {
            let message = message.to_string();
            if message.starts_with("unsupported: ") {
                writeln!(stdout, "Error: {message}")?;
            } else {
                writeln!(stdout, "Error: unsupported: {message}")?;
            }
        }
        4 => writeln!(stdout, "Error: resource limit: {message}")?,
        _ => writeln!(stdout, "Error: {message}")?,
    }
    Ok(status)
}

struct PeriodicLiveness<'m, 't, 'a, 'p, 'src> {
    compiled: &'t CompiledTemporal<'m, 'a, 'p, 'src>,
    workers: usize,
    started: Instant,
    next_check: usize,
    found: Option<(&'m str, Lasso)>,
    cache: temporal::TemporalStateCache,
    disabled: bool,
}

impl<'m, 't, 'a, 'p, 'src> PeriodicLiveness<'m, 't, 'a, 'p, 'src> {
    const INITIAL_THRESHOLD: usize = 50_000;
    const GROWTH_FACTOR: usize = 4;
    const MIN_ELAPSED: Duration = Duration::from_secs(5);

    fn new(compiled: &'t CompiledTemporal<'m, 'a, 'p, 'src>, workers: usize) -> Self {
        Self {
            compiled,
            workers,
            started: Instant::now(),
            next_check: Self::INITIAL_THRESHOLD,
            found: None,
            cache: temporal::TemporalStateCache::new(),
            disabled: false,
        }
    }
}

struct Output<'a, 'm, 't, 'x, 'p, 'src, W> {
    writer: &'a mut W,
    liveness: Option<PeriodicLiveness<'m, 't, 'x, 'p, 'src>>,
    max_states: Option<usize>,
}

impl<'a, 'm, 't, 'x, 'p, 'src, W> Output<'a, 'm, 't, 'x, 'p, 'src, W> {
    const fn new(
        writer: &'a mut W,
        liveness: Option<PeriodicLiveness<'m, 't, 'x, 'p, 'src>>,
        max_states: Option<usize>,
    ) -> Self {
        Self {
            writer,
            liveness,
            max_states,
        }
    }

    fn take_temporal(&mut self) -> TemporalProgress<'m> {
        match self.liveness.as_mut() {
            Some(live) => TemporalProgress {
                found: live.found.take(),
                cache: (!live.disabled).then(|| std::mem::take(&mut live.cache)),
            },
            None => TemporalProgress {
                found: None,
                cache: None,
            },
        }
    }
}

impl<W: Write> Observer<ConfiguredProvider<'_, '_, '_, '_, '_>>
    for Output<'_, '_, '_, '_, '_, '_, W>
{
    fn observes_raw_successors(&self) -> bool {
        false
    }

    fn max_states(&self) -> Option<usize> {
        self.max_states
    }

    fn try_initial_started(&mut self) -> io::Result<()> {
        writeln!(self.writer, "Computing initial states...")
    }

    fn try_effect(&mut self, effect: String) -> io::Result<()> {
        writeln!(self.writer, "{effect}")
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
            || live.started.elapsed() < PeriodicLiveness::MIN_ELAPSED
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
                    .saturating_mul(PeriodicLiveness::GROWTH_FACTOR)
                    .max(expanded_count.saturating_add(PeriodicLiveness::INITIAL_THRESHOLD));
                ControlFlow::Continue(())
            }
            Err(_) => {
                live.disabled = true;
                ControlFlow::Continue(())
            }
        }
    }

    fn finish(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

#[derive(Clone, Copy)]
struct TemporalRunOpts {
    workers: diodor_search::Workers,
    disable_deadlock: bool,
    temporal_workers: usize,
    allow_periodic: bool,
}

impl TemporalRunOpts {
    fn new(
        workers: diodor_search::Workers,
        options: &CheckOptions,
        temporal_workers: usize,
        provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    ) -> Self {
        Self {
            workers,
            disable_deadlock: options.disable_deadlock,
            temporal_workers,
            allow_periodic: allow_periodic_liveness(provider, options),
        }
    }
}

fn allow_periodic_liveness(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    options: &CheckOptions,
) -> bool {
    !provider.is_reference_mode() && options.liveness_schedule != Some(LivenessSchedule::FinalOnly)
}

fn max_states_limit_reached(
    report: &CheckReport<'_, '_, '_, '_, '_>,
    max_states: Option<usize>,
) -> Option<usize> {
    let limit = max_states?;
    let distinct = report
        .counters
        .map_or(report.graph.states.len(), |c| c.distinct);
    let queued = report.counters.map_or(0, |c| c.queued);
    (distinct >= limit && queued > 0).then_some(limit)
}

fn render(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    render: &TraceRenderer<'_, '_, '_, '_, '_, '_>,
    report: &CheckReport<'_, '_, '_, '_, '_>,
    (compiled, temporal_progress): (
        Option<&CompiledTemporal<'_, '_, '_, '_>>,
        TemporalProgress<'_>,
    ),
    temporal_opts: TemporalRunOpts,
    (dump, max_states): (Option<(&Path, DumpFormat)>, Option<usize>),
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    let mut code = report.native_exit_code.unwrap_or(75);
    let mut depth = report.depth;
    let mut truncated = false;
    match &report.outcome {
        Outcome::Success => {
            if let Some(limit) = max_states_limit_reached(report, max_states) {
                writeln!(
                    stdout,
                    "Model checking stopped: state limit ({limit}) reached; search is incomplete."
                )?;
                code = 4;
                truncated = true;
            } else if let Some(compiled) = compiled {
                (code, depth) = render_temporal(
                    provider,
                    (compiled, temporal_progress),
                    report,
                    render,
                    temporal_opts,
                    code,
                    stdout,
                )?;
            }
        }
        Outcome::Violation { kind, witness } => {
            render_violation(kind, witness.as_ref(), render, stdout)?;
        }
        Outcome::Error { phase, error } => {
            code = render_error(provider, render, report, *phase, error, code, stdout)?;
        }
        Outcome::WorkerPoolError(message) => return diagnostic(stdout, 4, message),
        Outcome::ObserverError { kind, message } => {
            return Err(io::Error::new(*kind, message.clone()).into());
        }
    }
    if let Some((path, format)) = dump
        && report.native_exit_code.is_some()
    {
        match format {
            DumpFormat::Plain => render.dump(&report.graph, path)?,
            DumpFormat::Dot { action_labels } => {
                render.dump_dot(&report.graph, path, action_labels)?;
            }
        }
    }
    if code == 0 {
        code = render_postcondition(provider, report, depth, stdout)?;
    }
    render_summary(report, depth, truncated, stdout)?;
    Ok(code)
}

fn render_summary(
    report: &CheckReport<'_, '_, '_, '_, '_>,
    depth: Option<usize>,
    truncated: bool,
    stdout: &mut impl Write,
) -> Result<(), RunError> {
    if let Some(stats) = report.counters {
        writeln!(
            stdout,
            "{} states generated, {} distinct states found, {} states left on queue.",
            stats.generated, stats.distinct, stats.queued,
        )?;
    }
    if let Some(depth) = depth {
        if truncated {
            writeln!(stdout, "The depth reached before stopping is {depth}.")?;
        } else {
            writeln!(
                stdout,
                "The depth of the complete state graph search is {depth}."
            )?;
        }
    }
    Ok(())
}

fn render_postcondition(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    report: &CheckReport<'_, '_, '_, '_, '_>,
    depth: Option<usize>,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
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
    match provider.evaluate_postcondition(stats) {
        Ok(Some((name, false))) => {
            writeln!(stdout, "Error: Postcondition {name} is false.")?;
            Ok(10)
        }
        Ok(_) => {
            writeln!(stdout, "Model checking completed. No error has been found.")?;
            Ok(0)
        }
        Err(error) => diagnostic(stdout, 10, error),
    }
}

fn render_temporal(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    (compiled, temporal_progress): (&CompiledTemporal<'_, '_, '_, '_>, TemporalProgress<'_>),
    report: &CheckReport<'_, '_, '_, '_, '_>,
    render: &TraceRenderer<'_, '_, '_, '_, '_, '_>,
    temporal_opts: TemporalRunOpts,
    mut code: u8,
    stdout: &mut impl Write,
) -> Result<(u8, Option<usize>), RunError> {
    let mut depth = report.depth;
    let started = Instant::now();
    let utc = utc_timestamp_now();
    if let Some(depth) = depth
        && let Some(stats) = report.counters
    {
        writeln!(
            stdout,
            "Progress({depth}) at {utc}: {} states generated, {} distinct states found, {} states left on queue.",
            stats.generated, stats.distinct, stats.queued,
        )?;
    }
    let distinct = report
        .counters
        .map_or(report.graph.states.len(), |c| c.distinct);
    writeln!(
        stdout,
        "Checking temporal properties for the complete state space with {distinct} total distinct states at ({utc})",
    )?;
    let (next_code, violated) = if let Some((property, lasso)) = temporal_progress.found {
        writeln!(stdout, "Error: Temporal properties were violated.")?;
        writeln!(stdout, "Error: Temporal property {property} is violated.")?;
        render.lasso(&report.graph, &lasso, stdout)?;
        (13, true)
    } else {
        check_and_render_temporal(
            provider,
            (compiled, temporal_progress.cache),
            report,
            render,
            temporal_opts,
            code,
            stdout,
        )?
    };
    code = next_code;
    if violated {
        depth = None;
    }
    write!(stdout, "Finished checking temporal properties in ")?;
    duration(stdout, started)?;
    writeln!(stdout, " at {}", utc_timestamp_now())?;
    Ok((code, depth))
}

fn check_and_render_temporal(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    (compiled, mut state_cache): (
        &CompiledTemporal<'_, '_, '_, '_>,
        Option<temporal::TemporalStateCache>,
    ),
    report: &CheckReport<'_, '_, '_, '_, '_>,
    render: &TraceRenderer<'_, '_, '_, '_, '_, '_>,
    opts: TemporalRunOpts,
    mut code: u8,
    stdout: &mut impl Write,
) -> Result<(u8, bool), RunError> {
    if report.graph.edges.is_none() {
        if report
            .counters
            .is_some_and(|c| provider.online_edgeless_proved(c.distinct))
        {
            return Ok((code, false));
        }
        if !report.graph.states.is_empty() {
            match temporal::try_check_edgeless(compiled, &report.graph, opts.temporal_workers) {
                Ok(true) => return Ok((code, false)),
                Ok(false) => {}
                Err(error) => return Ok((diagnostic(stdout, error.status(), error)?, false)),
            }
        }
    }
    let fallback_report;
    let mut fallback_early = None;
    let graph = if report.graph.edges.is_some() {
        &report.graph
    } else {
        let mut sink = io::sink();
        let live = opts
            .allow_periodic
            .then(|| PeriodicLiveness::new(compiled, opts.temporal_workers));
        let mut fallback_observer = Output::new(&mut sink, live, None);
        fallback_report = provider.check_with_state_retention(
            opts.workers,
            opts.disable_deadlock,
            true,
            true,
            &mut fallback_observer,
        );
        let progress = fallback_observer.take_temporal();
        (fallback_early, state_cache) = (progress.found, progress.cache);
        if !matches!(fallback_report.outcome, Outcome::Success) {
            return Ok((fallback_report.native_exit_code.unwrap_or(1), false));
        }
        &fallback_report.graph
    };
    let workers = opts.temporal_workers;
    let result = match fallback_early {
        Some(violation) => Ok(Some(violation)),
        None => temporal::check_with_workers_cached(compiled, graph, workers, state_cache),
    };
    match result {
        Ok(Some((property, lasso))) => {
            writeln!(stdout, "Error: Temporal properties were violated.")?;
            writeln!(stdout, "Error: Temporal property {property} is violated.")?;
            render.lasso(graph, &lasso, stdout)?;
            code = 13;
            Ok((code, true))
        }
        Ok(None) => Ok((code, false)),
        Err(error) => Ok((diagnostic(stdout, error.status(), error)?, false)),
    }
}

fn render_violation(
    kind: &Violation<String>,
    witness: Option<&Witness<State, Action>>,
    render: &TraceRenderer<'_, '_, '_, '_, '_, '_>,
    stdout: &mut impl Write,
) -> io::Result<()> {
    let intro = match kind {
        Violation::ConstantInvariant(name) => {
            format!("The invariant of {name} is equal to FALSE")
        }
        Violation::ConstantProperty(name) => {
            format!("The property of {name} is equal to FALSE")
        }
        Violation::InitialInvariant(name) => {
            format!("Invariant {name} is violated by the initial state:")
        }
        Violation::ImpliedInitialProperty(name) => {
            format!("Property {name} is violated by the initial state:")
        }
        Violation::Invariant(name) => format!("Invariant {name} is violated."),
        Violation::ActionProperty(name) => format!("Action property {name} is violated."),
        Violation::Deadlock => "Deadlock reached.".into(),
    };
    writeln!(stdout, "Error: {intro}")?;
    if let Some(witness) = witness {
        if matches!(
            kind,
            Violation::InitialInvariant(_) | Violation::ImpliedInitialProperty(_)
        ) {
            render.trace_state(&witness.initial, None, stdout)?;
        } else {
            render.witness(witness, stdout)?;
        }
    }
    Ok(())
}

fn render_error(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    render: &TraceRenderer<'_, '_, '_, '_, '_, '_>,
    report: &CheckReport<'_, '_, '_, '_, '_>,
    phase: Phase,
    error: &ProviderError<Diagnostic>,
    code: u8,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    let status = match error {
        ProviderError::Unsupported(issue) => diagnostic(stdout, 3, issue)?,
        ProviderError::Resource(issue) => diagnostic(stdout, 4, issue)?,
        ProviderError::Native {
            diagnostic: issue, ..
        }
        | ProviderError::Evaluation(issue) => {
            match (phase, issue) {
                (Phase::ValidateState, Diagnostic::IncompleteState(_)) if code == 255 => {
                    writeln!(stdout, "Error: current state is not a legal state")?;
                }
                _ => {
                    diagnostic(stdout, code, issue)?;
                }
            }
            if let Some(trace) = &report.error_trace {
                match trace {
                    ErrorTrace::Initial(state) => render.state(state, stdout)?,
                    ErrorTrace::Behavior(witness) => render.witness(witness, stdout)?,
                }
            }
            if let Diagnostic::Evaluation { site, .. } = issue {
                replay_relation_effects(provider, phase, report.error_trace.as_ref(), stdout)?;
                writeln!(
                    stdout,
                    "Error: The error occurred when TLC was evaluating the nested"
                )?;
                writeln!(stdout, "expressions at the following positions:")?;
                if let Location::Source { module, span } = site {
                    writeln!(stdout, "0. Line {}", location(module, *span, true))?;
                } else {
                    writeln!(stdout, "0. {site}")?;
                }
            }
            code
        }
    };
    Ok(status)
}

fn replay_relation_effects(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    phase: Phase,
    trace: Option<&ErrorTrace<State, Action>>,
    stdout: &mut impl Write,
) -> io::Result<()> {
    let mut written = Ok(());
    let mut emit = |effect: String| {
        written = writeln!(stdout, "{effect}");
        if written.is_err() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    // The original evaluation error has already been reported. Replay only its effects.
    match (phase, trace) {
        (Phase::Init, _) => {
            let _replayed = provider.init(&mut |event| match event {
                Generation::Effect(effect) => emit(effect),
                Generation::Candidate(_) => ControlFlow::Continue(()),
            });
        }
        (Phase::Next, Some(ErrorTrace::Behavior(witness))) => {
            let parent = witness
                .steps
                .last()
                .map_or(&witness.initial, |step| &step.target);
            let _replayed = provider.next(parent, &mut |event| match event {
                Generation::Effect(effect) => emit(effect),
                Generation::Candidate(_) => ControlFlow::Continue(()),
            });
        }
        _ => {}
    }
    written
}

struct TraceRenderer<'a, 'm, 'c, 'p, 'ast, 'src> {
    variables: Vec<(&'a str, &'a str)>,
    native: Native<'a>,
    provider: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
}

impl TraceRenderer<'_, '_, '_, '_, '_, '_> {
    fn dump(&self, graph: &ConcreteGraph, path: &Path) -> Result<(), RunError> {
        let mut path = path.to_owned();
        if !path.as_os_str().as_encoded_bytes().ends_with(b".dump") {
            path.as_mut_os_string().push(".dump");
        }
        let write_dump = || -> io::Result<()> {
            let mut file = BufWriter::new(fs::File::create(&path)?);
            for (index, node) in graph.states.iter().enumerate() {
                writeln!(file, "State {}:", index + 1)?;
                self.state(&node.state, &mut file)?;
                writeln!(file)?;
            }
            file.flush()
        };
        write_dump().map_err(|source| RunError::Dump { path, source })
    }

    fn dump_dot(
        &self,
        graph: &ConcreteGraph,
        path: &Path,
        action_labels: bool,
    ) -> Result<(), RunError> {
        let mut path = path.to_owned();
        if !path.as_os_str().as_encoded_bytes().ends_with(b".dot") {
            path.as_mut_os_string().push(".dot");
        }
        let write_dump = || -> io::Result<()> {
            let mut file = BufWriter::new(fs::File::create(&path)?);
            writeln!(file, "digraph DiskGraph {{")?;
            writeln!(file, "nodesep=0.35;")?;
            writeln!(file, "subgraph cluster_graph {{")?;
            writeln!(file, "color=\"white\";")?;
            let mut label_buf = Vec::new();
            for (index, node) in graph.states.iter().enumerate() {
                label_buf.clear();
                self.state(&node.state, &mut label_buf)?;
                let text =
                    String::from_utf8(std::mem::take(&mut label_buf)).map_err(io::Error::other)?;
                let trimmed = text.strip_suffix('\n').unwrap_or(&text);
                write!(file, "{index} [label=\"")?;
                write_dot_escaped(trimmed, &mut file)?;
                if node.predecessor.is_none() {
                    writeln!(file, "\",style = filled];")?;
                } else {
                    writeln!(file, "\"];")?;
                }
                label_buf = text.into_bytes();
            }
            if let Some(edges) = &graph.edges {
                for edge in edges {
                    let from = edge.from.index();
                    let to = edge.to.index();
                    if action_labels {
                        write!(file, "{from} -> {to} [label=\"")?;
                        write_dot_escaped(&edge.action.name, &mut file)?;
                        writeln!(file, "\"];")?;
                    } else {
                        writeln!(file, "{from} -> {to};")?;
                    }
                }
            }
            writeln!(file, "}}")?;
            writeln!(file, "}}")?;
            file.flush()
        };
        write_dump().map_err(|source| RunError::Dump { path, source })
    }

    fn state(&self, state: &State, stdout: &mut impl Write) -> io::Result<()> {
        let separator = if self.variables.len() > 1 { "/\\ " } else { "" };
        for &(name, key) in &self.variables {
            let value = state
                .get(key)
                .map_or_else(|| Ok("null".into()), |value| self.native.format(value))
                .map_err(io::Error::other)?;
            write!(stdout, "{separator}{name} = ")?;
            state_output::value(&value, stdout)?;
            writeln!(stdout)?;
        }
        Ok(())
    }

    fn trace_state(
        &self,
        state: &State,
        next: Option<&State>,
        stdout: &mut impl Write,
    ) -> io::Result<()> {
        if let Ok(Some(alias)) = self.provider.evaluate_alias(state, next)
            && alias.kind() == diodor_values::Kind::Record
            && let Ok(entries) = alias.entries()
        {
            let separator = if entries.len() > 1 { "/\\ " } else { "" };
            for (field, val) in entries {
                let Some(name) = field.as_str() else {
                    continue;
                };
                let formatted = self.native.format(val).map_err(io::Error::other)?;
                write!(stdout, "{separator}{name} = ")?;
                state_output::value(&formatted, stdout)?;
                writeln!(stdout)?;
            }
            return Ok(());
        }
        self.state(state, stdout)
    }

    fn witness(&self, witness: &Witness<State, Action>, stdout: &mut impl Write) -> io::Result<()> {
        writeln!(stdout, "Error: The behavior up to this point is:")?;
        writeln!(stdout, "State 1: <Initial predicate>")?;
        let first_next = witness.steps.first().map(|step| step.target.as_ref());
        self.trace_state(&witness.initial, first_next, stdout)?;
        writeln!(stdout)?;
        for (index, step) in witness.steps.iter().enumerate() {
            let next_state = witness
                .steps
                .get(index + 1)
                .map(|next| next.target.as_ref());
            self.step(
                index + 2,
                &step.target,
                next_state,
                Some(&step.action),
                stdout,
            )?;
        }
        Ok(())
    }

    fn lasso(
        &self,
        graph: &ConcreteGraph,
        lasso: &Lasso,
        stdout: &mut impl Write,
    ) -> io::Result<()> {
        let steps = graph
            .edges
            .as_ref()
            .ok_or_else(|| io::Error::other("missing temporal edges"))?;
        let Some((&closing, cycle_steps)) = lasso.cycle.split_last() else {
            return Err(io::Error::other("empty temporal cycle"));
        };
        writeln!(
            stdout,
            "Error: The following behavior constitutes a counter-example:"
        )?;
        writeln!(stdout, "State 1: <Initial predicate>")?;
        let initial = usize::try_from(lasso.initial.0).map_err(io::Error::other)?;
        self.trace_state(&graph.states[initial].state, None, stdout)?;
        writeln!(stdout)?;
        for (index, &EdgeId(id)) in lasso.prefix.iter().chain(cycle_steps).enumerate() {
            let id = usize::try_from(id).map_err(io::Error::other)?;
            if let Some(step) = steps.get(id) {
                self.step(index + 2, &step.target, None, Some(&step.action), stdout)?;
            } else {
                self.step(
                    index + 2,
                    &graph.states[id - steps.len()].state,
                    None,
                    None,
                    stdout,
                )?;
            }
        }
        let loop_entry = lasso.prefix.len() + 1;
        let closing = usize::try_from(closing.0).map_err(io::Error::other)?;
        let closing_step = steps.get(closing);
        if cycle_steps.is_empty() && closing_step.is_none_or(|step| step.from == step.to) {
            writeln!(stdout, "State {}: Stuttering", loop_entry + 1)
        } else if let Some(step) = closing_step {
            writeln!(
                stdout,
                "Back to state {loop_entry}: {}",
                action_label(&step.action)
            )
        } else {
            writeln!(stdout, "Back to state {loop_entry}: <Stuttering>")
        }
    }

    fn step(
        &self,
        number: usize,
        state: &State,
        next: Option<&State>,
        action: Option<&Action>,
        stdout: &mut impl Write,
    ) -> io::Result<()> {
        let label = action.map_or_else(|| "<Stuttering>".into(), action_label);
        writeln!(stdout, "State {number}: {label}")?;
        self.trace_state(state, next, stdout)?;
        writeln!(stdout)
    }
}

fn write_dot_escaped(text: &str, out: &mut impl Write) -> io::Result<()> {
    for ch in text.chars() {
        match ch {
            '\\' => out.write_all(br"\\")?,
            '"' => out.write_all(br#"\""#)?,
            '\n' => out.write_all(br"\n")?,
            '\r' => out.write_all(br"\r")?,
            other => write!(out, "{other}")?,
        }
    }
    Ok(())
}

fn action_label(action: &Action) -> String {
    format!(
        "<{} line {}>",
        action.name,
        location(&action.module, action.span, false)
    )
}

fn location(module: &str, span: Span, diagnostic: bool) -> String {
    let end = span.end.column.saturating_sub(1).max(1);
    if diagnostic {
        format!(
            "{}, column {} to line {}, column {end} in {module}",
            span.start.line, span.start.column, span.end.line
        )
    } else {
        format!(
            "{}, col {} to line {}, col {end} of module {module}",
            span.start.line, span.start.column, span.end.line
        )
    }
}

fn duration(out: &mut impl Write, started: Instant) -> io::Result<()> {
    let seconds = started.elapsed().as_secs();
    if seconds >= 3600 {
        write!(out, "{:02}h ", seconds / 3600)?;
    }
    if seconds >= 60 {
        write!(out, "{:02}min ", seconds / 60 % 60)?;
    }
    write!(out, "{:02}s", seconds % 60)
}
