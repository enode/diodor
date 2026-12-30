//! Native Rust TLA+ model checker library and command-line interface.
//!
//! # Library Quick Start
//!
//! ```no_run
//! use diodor::{CheckOptions, CheckStatus, Sources, check};
//!
//! let spec = "\
//! ---- MODULE Counter ----
//! EXTENDS Integers
//! VARIABLE x
//! Init == x = 0
//! Next == x' = (x + 1) % 3
//! Safe == x < 3
//! ====
//! ";
//! let sources = Sources::from_modules("Counter", [("Counter", spec)]);
//! let report = check(&sources, "INIT Init\nNEXT Next\nINVARIANT Safe\n", &CheckOptions::new())?;
//! assert_eq!(report.status, CheckStatus::Satisfied);
//! # Ok::<(), diodor::CheckError>(())
//! ```

pub mod api;
mod args;
#[cfg(feature = "cli")]
mod check;
pub mod conformance;
#[cfg(feature = "cli")]
mod inspect;
mod invariant_fast;
mod invariant_plan;
mod packed;
#[doc(hidden)]
pub mod provider;
#[cfg(feature = "cli")]
mod state_output;
mod symbolic;
mod temporal;
mod typed;
mod worker_caches;

pub use api::{check, inspect};
pub use args::{
    CheckOptions, CheckRequest, CliError, Command, DumpFormat, HelpTopic, InspectRequest,
    LivenessSchedule, StateIdentity, Workers, parse_args,
};
pub use worker_caches::clear_worker_caches;

use std::error::Error;
#[cfg(feature = "cli")]
use std::ffi::OsString;
use std::fmt;
#[cfg(feature = "cli")]
use std::fs;
#[cfg(feature = "cli")]
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// A collection of TLA+ module sources ready for checking or inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    root: String,
    modules: Vec<(String, String)>,
}

impl Sources {
    /// Construct an in-memory source collection from a root module name and `(name, source)` pairs.
    #[must_use]
    pub fn from_modules<I, N, S>(root: impl Into<String>, modules: I) -> Self
    where
        I: IntoIterator<Item = (N, S)>,
        N: Into<String>,
        S: Into<String>,
    {
        Self {
            root: root.into(),
            modules: modules
                .into_iter()
                .map(|(name, text)| (name.into(), text.into()))
                .collect(),
        }
    }

    /// Load a root TLA+ module and its transitive `EXTENDS` closure from disk.
    ///
    /// # Errors
    ///
    /// Returns [`CheckError::Load`] if any module file cannot be read or fails structural scanning.
    pub fn load(path: impl AsRef<Path>, library_dirs: &[PathBuf]) -> Result<Self, CheckError> {
        let loaded = diodor_model::SourceSet::load_path_with_dirs(path, library_dirs)
            .map_err(|error| CheckError::Load(error.to_string()))?;
        let root = loaded.root().name().to_owned();
        let modules = loaded
            .modules()
            .iter()
            .map(|module| (module.name().to_owned(), module.text().to_owned()))
            .collect();
        Ok(Self { root, modules })
    }

    /// Return the root module name.
    #[must_use]
    pub fn root(&self) -> &str {
        &self.root
    }

    /// Look up a module's source text by its declared name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.modules
            .iter()
            .find(|(module_name, _)| module_name == name)
            .map(|(_, text)| text.as_str())
    }

    pub(crate) fn modules(&self) -> &[(String, String)] {
        &self.modules
    }
}

/// Summary of a completed or stopped model-checking run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckReport {
    /// Distinct reachable states discovered.
    pub distinct_states: usize,
    /// Total states generated, including duplicates.
    pub generated_states: usize,
    /// Maximum breadth-first search depth reached, if known.
    pub depth: Option<usize>,
    /// Final verification status.
    pub status: CheckStatus,
}

/// Verification outcome of a model-checking run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckStatus {
    /// All checked invariants, properties, and deadlock checks held.
    Satisfied,
    /// A safety, deadlock, postcondition, or temporal property violation was found.
    Violated(Counterexample),
    /// Exploration stopped cleanly before exhausting the state space.
    Incomplete(StopReason),
}

/// Why a model-checking run stopped before exhausting the state space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// The configured `max_states` limit was reached.
    MaxStatesReached,
}

/// Classification of a property violation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ViolationKind {
    /// A constant-level invariant evaluated to `FALSE`.
    ConstantInvariant(String),
    /// A constant-level property evaluated to `FALSE`.
    ConstantProperty(String),
    /// An invariant failed in an initial state.
    InitialInvariant(String),
    /// An implied initial property failed in an initial state.
    ImpliedInitialProperty(String),
    /// An invariant failed in a reachable state.
    Invariant(String),
    /// An action property failed on a transition.
    ActionProperty(String),
    /// A reachable state has no enabled next-state transitions.
    Deadlock,
    /// A temporal liveness property failed on a lasso behavior.
    TemporalProperty(String),
    /// A `POSTCONDITION` evaluated to `FALSE`.
    Postcondition(String),
}

/// A concrete counterexample trace witnessing a violation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Counterexample {
    /// What property or check was violated.
    pub kind: ViolationKind,
    /// Ordered states in the counterexample trace.
    pub steps: Vec<TraceStep>,
    /// Zero-based index into [`Self::steps`] where a temporal lasso loops back, if any.
    pub loop_start: Option<usize>,
}

/// One state along a counterexample trace.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TraceStep {
    /// Name of the action that led to this state (`None` for the initial state or stuttering).
    pub action: Option<String>,
    /// Formatted `(variable, value)` assignments for this state.
    pub assignments: Vec<(String, String)>,
}

/// Static metadata extracted from a TLA+ root module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleInfo {
    /// Name of the root module.
    pub module: String,
    /// Declared state variable names visible in the root module.
    pub variables: Vec<String>,
    /// Declared constant parameter names visible in the root module.
    pub constants: Vec<String>,
    /// Visible definitions with their kinds, arities, and TLA+ levels.
    pub definitions: Vec<DefinitionInfo>,
}

/// Kind of a visible TLA+ declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefinitionKind {
    /// A `VARIABLE` declaration.
    Variable,
    /// A `CONSTANT` declaration.
    Constant,
    /// A user-defined operator.
    Operator,
}

/// TLA+ semantic level of a definition (matching SANY levels 0 through 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DefinitionLevel {
    /// Constant-level (SANY level 0).
    Constant,
    /// State-level (SANY level 1).
    State,
    /// Action-level (SANY level 2).
    Action,
    /// Temporal-level (SANY level 3).
    Temporal,
}

/// Metadata for one visible definition in a TLA+ module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinitionInfo {
    /// Declared symbol name.
    pub name: String,
    /// Declaration kind.
    pub kind: DefinitionKind,
    /// Operator arity (`0` for variables, constants, and nullary operators).
    pub arity: usize,
    /// TLA+ semantic level.
    pub level: DefinitionLevel,
    /// Name of the module that defines this symbol.
    pub module: String,
}

/// Typed failure during loading, parsing, binding, or checking a TLA+ specification.
#[derive(Debug)]
#[non_exhaustive]
pub enum CheckError {
    /// Failed to load module sources from disk or scan module structure.
    Load(String),
    /// Failed to parse or validate the model configuration.
    Config(String),
    /// Failed to parse one or more TLA+ modules.
    Syntax(String),
    /// Static semantic checking or model binding failed.
    Semantic(String),
    /// A requested option or TLA+ feature is unsupported.
    Unsupported(String),
    /// A runtime evaluation or assertion error occurred during checking.
    Evaluation(String),
    /// A resource limit was exceeded.
    ResourceLimit(String),
    /// A specification `ASSUME` clause evaluated to `FALSE`.
    AssumptionViolation(String),
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Load(msg) => write!(f, "load error: {msg}"),
            Self::Config(msg) => write!(f, "config error: {msg}"),
            Self::Syntax(msg) => write!(f, "syntax error: {msg}"),
            Self::Semantic(msg) => write!(f, "semantic error: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported: {msg}"),
            Self::Evaluation(msg) => write!(f, "evaluation error: {msg}"),
            Self::ResourceLimit(msg) => write!(f, "resource limit: {msg}"),
            Self::AssumptionViolation(msg) => write!(f, "assumption violation: {msg}"),
        }
    }
}

impl Error for CheckError {}

#[cfg(feature = "cli")]
const OVERVIEW_HELP: &str = "\
diodor - native TLA+ model checker and inspector

Usage:
  diodor check [options] <root>
  diodor [options] <root>
  diodor inspect [--json] [-I DIR] <root>

Commands:
  check                 Model-check a TLA+ specification (default command)
  inspect               Parse and report module metadata, variables, constants, and levels

Check options:
  -c, -config, --config PATH     Config file (last value wins)
  -w, -workers, --workers N|auto 1 through 2147483647, or case-insensitive auto (last value wins)
  -deadlock, --no-deadlock       Disable deadlock detection even if enabled in config
  -I, --library DIR              Additional module search directory (repeatable)
  --max-states N                 Stop BFS cleanly after discovering N distinct states
  --fingerprint                  Use 128-bit fingerprint visited set in safety mode for lower RAM and faster BFS
  -dump, --dump [dot[,actionlabels]] PATH
                                 Plain state dump (.dump) or Graphviz DOT graph (.dot)
  -metadir, --metadir PATH       Metadata directory
  -seed, --seed N                Accept a native seed for deterministic replay
  -fp, --fp N                    Accept a native polynomial index for exact-key search
  -coverage, --coverage MINUTES  Source-location coverage report interval (unsupported)
  -continue, --continue          Request continuation after a violation (unsupported)
  -lncheck, --lncheck final      Check temporal properties after safety (the default)
  -V, --version                  Print version and exit
  -h, --help                     Show this help (use `<command> --help` for subcommand help)

Config resolution:
  A root without an extension gets .tla. Use -- before a root beginning with '-'.
  The default config path is the root path with its extension replaced by .cfg.
  Explicit config paths get .cfg appended unless they already end in .cfg.
  Relative config paths are tried from the working directory, then from the root
  module's directory if missing. Absolute config paths are tried directly.

Exit codes:
  0     Success (no errors found)
  1     I/O error (missing file or write failure)
  2     Invalid command-line arguments
  3     Unsupported request or TLA+ feature
  4     Resource limit exceeded
  10    Assumption violation
  11    Deadlock
  12    Safety / invariant violation
  13    Liveness / temporal or action property violation
  14+   TLC-compatible assertion (14), evaluation (75), syntax (150), and config (151) errors
";

#[cfg(feature = "cli")]
const CHECK_HELP: &str = "\
Usage:
  diodor check [options] <root>
  diodor [options] <root>

Run breadth-first safety checking and a final temporal check on the configured TLA+ module.
Temporal checking requires concrete state identity and uses final scheduling only.

Options:
  -c, -config, --config PATH     Config file (last value wins)
  -w, -workers, --workers N|auto 1 through 2147483647, or case-insensitive auto (last value wins)
  -deadlock, --no-deadlock       Disable deadlock detection even if enabled in config
  -I, --library DIR              Additional module search directory (repeatable)
  --max-states N                 Stop BFS cleanly after discovering N distinct states
  --fingerprint                  Use 128-bit fingerprint visited set in safety mode for lower RAM and faster BFS
  -dump, --dump [dot[,actionlabels]] PATH
                                 Plain state dump (.dump) or Graphviz DOT graph (.dot)
  -metadir, --metadir PATH       Metadata directory
  -seed, --seed N                Accept a native seed for deterministic replay
  -fp, --fp N                    Accept a native polynomial index for exact-key search
  -coverage, --coverage MINUTES  Source-location coverage report interval (unsupported)
  -continue, --continue          Request continuation after a violation (unsupported)
  -lncheck, --lncheck final      Check temporal properties after safety (the default)
  -h, --help                     Show this help

Config resolution:
  A root without an extension gets .tla. Use -- before a root beginning with '-'.
  The default config path is the root path with its extension replaced by .cfg.
  Explicit config paths get .cfg appended unless they already end in .cfg.
  Relative config paths are tried from the working directory, then from the root
  module's directory if missing. Absolute config paths are tried directly.

Exit codes:
  0     Success (no errors found)
  1     I/O error (missing file or write failure)
  2     Invalid command-line arguments
  3     Unsupported request or TLA+ feature
  4     Resource limit exceeded
  10    Assumption violation
  11    Deadlock
  12    Safety / invariant violation
  13    Liveness / temporal or action property violation
  14+   TLC-compatible assertion (14), evaluation (75), syntax (150), and config (151) errors
";

/// The kind of required input whose lookup failed.
#[cfg(feature = "cli")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputFile {
    /// The root TLA+ module.
    Root,
    /// The model configuration.
    Config,
}

/// A command that could not complete successfully.
#[cfg(feature = "cli")]
#[derive(Debug)]
pub enum RunError {
    /// Invalid command-line arguments.
    Cli(CliError),
    /// A required input file could not be resolved.
    Input {
        /// Kind of input.
        file: InputFile,
        /// Path that was tried.
        path: PathBuf,
        /// Underlying access or validation error.
        source: io::Error,
    },
    /// The supplied output stream could not be written or flushed.
    Stdout(io::Error),
    /// A requested concrete state dump could not be written.
    Dump {
        /// Dump path, including the resolved extension.
        path: PathBuf,
        /// Underlying output error.
        source: io::Error,
    },
    /// A checker outcome already rendered to the supplied output stream.
    CheckExit(u8),
}

#[cfg(feature = "cli")]
impl RunError {
    /// The process status for this failure.
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Input { .. } | Self::Stdout(_) | Self::Dump { .. } => 1,
            Self::Cli(_) => 2,
            Self::CheckExit(code) => *code,
        }
    }
}

#[cfg(feature = "cli")]
impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cli(error) => write!(f, "{error}. See diodor --help"),
            Self::Input { file, path, source } => match file {
                InputFile::Root => {
                    write!(f, "cannot access root module {}: {source}", Quoted(path))
                }
                InputFile::Config if source.kind() == io::ErrorKind::NotFound => write!(
                    f,
                    "cannot access configuration {}: {source} (pass --config <PATH> to specify a config file)",
                    Quoted(path)
                ),
                InputFile::Config => {
                    write!(f, "cannot access configuration {}: {source}", Quoted(path))
                }
            },
            Self::Stdout(error) => write!(f, "cannot write stdout: {error}"),
            Self::Dump { path, source } => {
                write!(f, "cannot write state dump {}: {source}", Quoted(path))
            }
            Self::CheckExit(code) => write!(f, "check exited with status {code}"),
        }
    }
}

#[cfg(feature = "cli")]
impl Error for RunError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Cli(error) => Some(error),
            Self::Input { source, .. } | Self::Stdout(source) | Self::Dump { source, .. } => {
                Some(source)
            }
            Self::CheckExit(_) => None,
        }
    }
}

#[cfg(feature = "cli")]
impl From<io::Error> for RunError {
    fn from(source: io::Error) -> Self {
        Self::Stdout(source)
    }
}

// CLI diagnostics quote and escape paths and OS strings, including non-UTF-8 bytes.
struct Quoted<'a, T>(&'a T);

impl<T: fmt::Debug> fmt::Display for Quoted<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

pub(crate) fn format_location(module: &str, span: diodor_syntax::Span) -> String {
    let end = span.end.column.saturating_sub(1).max(1);
    format!(
        "{}, col {} to line {}, col {end} of module {module}",
        span.start.line, span.start.column, span.end.line
    )
}

impl fmt::Display for provider::Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Evaluation { error, .. } => match &error.kind {
                diodor_eval::ErrorKind::AssertionFailed(message) => write!(
                    f,
                    "The first argument of Assert evaluated to FALSE; the second argument was:\n{message}"
                ),
                diodor_eval::ErrorKind::Arithmetic(
                    diodor_values::ArithmeticError::DivisionByZero,
                ) => f.write_str("The second argument of \\div is 0."),
                diodor_eval::ErrorKind::Value(
                    error @ diodor_values::ValueError::BooleanIntegerOrdering { .. },
                ) => write!(f, "{error}"),
                _ => write!(f, "{error}"),
            },
            Self::FalseAssumption(diodor_model::Location::Source { module, span }) => write!(
                f,
                "Assumption line {} is false.",
                format_location(module, *span)
            ),
            Self::FalseAssumption(site) => write!(f, "Assumption {site}is false."),
            Self::ConstantInitial(name) => {
                write!(f, "The initial predicate {name} cannot be a constant.")
            }
            Self::ConstantNext(name) => {
                write!(f, "The next state action {name} cannot be a constant.")
            }
            Self::FalseConstraint(name) => write!(f, "The constraint of {name} is equal to FALSE"),
            Self::TrivialSpecification(name) => {
                write!(f, "The spec is trivially false because {name} is false.")
            }
            Self::IncompleteState(variables) => {
                f.write_str(
                    "Successor state is not completely specified by the next-state action. ",
                )?;
                if let [name] = variables.as_slice() {
                    write!(f, "The following variable is not assigned: {name}.")
                } else {
                    write!(
                        f,
                        "The following variables are not assigned: {}.",
                        variables.join(", ")
                    )
                }
            }
            Self::Unsupported(message) | Self::Binding(message) => f.write_str(message),
        }
    }
}

/// The identifiers of TLC's `Bags.tla` in order of first use. TLC interns them
/// when a specification imports the module, which decides how strings with the
/// same spelling compare.
const BAGS_IDENTIFIER_ORDER: &str = r"---- MODULE Bags ----
LOCAL INSTANCE Naturals
IsABag(B) == {n \in Nat : n > 0}
BagToSet(B) == B
SetToBag(S) == [e \in S |-> 1]
BagIn(e, B) == e \in B
EmptyBag == SetToBag({})
B1 (+) B2 == [e \in (DOMAIN B1) \cup (DOMAIN B2) |-> (IF e THEN B1[e] ELSE 0) + B2]
B1 (-) B2 == LET B == B1 - B2 IN {d \in B : B2}
LOCAL Sum(f) == LET DSum[S \in SUBSET f] == LET elt == CHOOSE e \in S : TRUE
                  IN IF S = {} THEN 0 ELSE elt \ {e}
  IN DSum
BagUnion(S) == UNION S
B1 \sqsubseteq B2 == B1 \subseteq B2 /\ \A e \in B1 : B1 \leq B2
SubBag(B) ==
  LET RemoveFromDom(x, f) == [y \in f |-> x]
      Combine(x, BagSet) == {i : i \in 1..BagSet}
      Biggest == LET Range == B IN CHOOSE r \in Range : \A s \in Range : r \geq s
      RSB[BB \in B] == BB = << >>
  IN RSB
BagOfAll(F(_), B) == B
BagCardinality(B) == B
CopiesIn(e, B) == B
====
";

/// Module text that decides the order in which TLC interns identifiers.
pub(crate) fn identifier_source<'a>(name: &str, local: Option<&'a str>) -> Option<&'a str> {
    local.or_else(|| (name == "Bags").then_some(BAGS_IDENTIFIER_ORDER))
}

pub(crate) fn prepare_startup(
    model: &mut diodor_model::Model<'_, '_, '_, '_>,
    order: &mut diodor_order::FreshOrder,
) -> (Result<bool, diodor_model::StartupError>, Vec<String>) {
    order.start_runtime();
    let mut constants: Vec<_> = order
        .context_entries()
        .iter()
        .filter(|entry| entry.kind == diodor_order::SymbolKind::Constant)
        .collect();
    // ModuleNode reverses the constant declarations returned by Hashtable.
    constants.sort_unstable_by_key(|entry| (entry.bucket, std::cmp::Reverse(entry.chain)));
    let names: Vec<_> = constants
        .into_iter()
        .map(|entry| entry.name.as_str())
        .collect();
    let mut evaluator = diodor_eval::Evaluator::new(order.native());
    let startup = model.prepare_startup_in_order(&mut evaluator, &names);
    let startup = startup.and_then(|serial_effects| {
        order
            .intern_first_action()
            .map_err(diodor_model::StartupError::ActionName)?;
        Ok(serial_effects)
    });
    (startup, evaluator.take_effects())
}

/// Execution profile for model checking.
#[cfg(feature = "cli")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecutionProfile {
    /// Production mode with all fast paths enabled.
    #[default]
    Optimized,
    /// Unoptimized serial reference interpreter (disables compiled next,
    /// packed rows, invariant/view plans, pure action-property short-circuits,
    /// edgeless/periodic liveness) for differential parity checking.
    Reference,
}

/// The regular files selected for a model run.
#[cfg(feature = "cli")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedInputs {
    /// Root module path.
    pub root: PathBuf,
    /// Selected configuration path.
    pub config: PathBuf,
}

#[cfg(feature = "cli")]
impl CheckRequest {
    /// Resolve and validate the root and config against the given working directory.
    /// An absolute working directory yields absolute paths.
    ///
    /// # Errors
    ///
    /// Returns a [`RunError::Input`] if a required regular file cannot be resolved.
    pub fn resolve_inputs(&self, cwd: &Path) -> Result<ResolvedInputs, RunError> {
        let root = cwd.join(&self.root);
        require_file(InputFile::Root, &root)?;

        let mut config = match &self.config {
            Some(path) => path.clone(),
            None => self.root.with_extension("cfg"),
        };
        if !config.as_os_str().as_encoded_bytes().ends_with(b".cfg") {
            config.as_mut_os_string().push(".cfg");
        }

        let mut candidate = cwd.join(&config);
        if let Err(error) = require_file(InputFile::Config, &candidate) {
            let missing = matches!(&error, RunError::Input { source, .. }
                if matches!(source.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory));
            if config.has_root() || !missing {
                return Err(error);
            }

            // TLC retries the entire relative lookup name beside the root module.
            let fallback = root.with_file_name(&config);
            if fallback == candidate {
                return Err(error);
            }
            require_file(InputFile::Config, &fallback)?;
            candidate = fallback;
        }

        Ok(ResolvedInputs {
            root,
            config: candidate,
        })
    }
}

/// Run a model check with an explicit [`ExecutionProfile`] and return its
/// TLC-compatible exit code without wrapping nonzero checker outcomes in
/// [`RunError::CheckExit`].
///
/// # Errors
///
/// Returns input or output I/O errors when resolving inputs or writing output.
#[cfg(feature = "cli")]
pub fn check_with_profile(
    request: &CheckRequest,
    cwd: &Path,
    profile: ExecutionProfile,
    stdout: &mut impl Write,
) -> Result<u8, RunError> {
    let inputs = request.resolve_inputs(cwd)?;
    let code = check::execute_with_profile(&inputs, &request.options, profile, stdout)?;
    stdout.flush().map_err(RunError::Stdout)?;
    Ok(code)
}

/// Dispatch a decoded command, using the process working directory for relative input paths.
///
/// # Errors
///
/// Returns input or output I/O errors, a rendered nonzero checker outcome,
/// or an unavailable command.
#[cfg(feature = "cli")]
pub fn execute(command: Command, stdout: &mut impl Write) -> Result<(), RunError> {
    match command {
        Command::Help(topic) => write_text(help_text(topic), stdout),
        Command::Version => write_text(&format!("diodor {}\n", env!("CARGO_PKG_VERSION")), stdout),
        Command::Check(request) => {
            let inputs = request.resolve_inputs(Path::new("."))?;
            let code = check::execute(&inputs, &request.options, stdout)?;
            finish_exit_code(code, stdout)
        }
        Command::Inspect(request) => {
            let code = inspect::execute(&request, stdout)?;
            finish_exit_code(code, stdout)
        }
    }
}

#[cfg(feature = "cli")]
const fn help_text(topic: HelpTopic) -> &'static str {
    match topic {
        HelpTopic::Overview => OVERVIEW_HELP,
        HelpTopic::Check => CHECK_HELP,
        HelpTopic::Inspect => inspect::HELP,
    }
}

#[cfg(feature = "cli")]
fn write_text(text: &str, stdout: &mut impl Write) -> Result<(), RunError> {
    stdout
        .write_all(text.as_bytes())
        .and_then(|()| stdout.flush())
        .map_err(RunError::Stdout)
}

#[cfg(feature = "cli")]
fn finish_exit_code(code: u8, stdout: &mut impl Write) -> Result<(), RunError> {
    stdout.flush().map_err(RunError::Stdout)?;
    if code == 0 {
        Ok(())
    } else {
        Err(RunError::CheckExit(code))
    }
}

#[cfg(feature = "cli")]
fn require_file(file: InputFile, path: &Path) -> Result<(), RunError> {
    fs::metadata(path)
        .and_then(|metadata| {
            if !metadata.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected a regular file",
                ));
            }
            Ok(())
        })
        .map_err(|source| RunError::Input {
            file,
            path: path.to_owned(),
            source,
        })
}

/// Run the CLI with explicit streams and return its process exit code.
/// Arguments start after the executable name.
#[cfg(feature = "cli")]
pub fn run(
    args: impl IntoIterator<Item = impl Into<OsString>>,
    stdout: &mut impl Write,
    stderr: &mut impl Write,
) -> u8 {
    let result = parse_args(args)
        .map_err(RunError::Cli)
        .and_then(|command| execute(command, stdout));
    match result {
        Ok(()) => 0,
        Err(RunError::CheckExit(code)) => code,
        Err(error) => {
            if writeln!(stderr, "diodor: {error}")
                .and_then(|()| stderr.flush())
                .is_err()
            {
                return 1;
            }
            error.exit_code()
        }
    }
}
