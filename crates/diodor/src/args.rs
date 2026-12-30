use std::error::Error;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use crate::Quoted;

/// A decoded command and its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Show usage for one command.
    Help(HelpTopic),
    /// Show the executable version.
    Version,
    /// Check a configured model.
    Check(CheckRequest),
    /// Inspect module metadata, variables, constants, and operator levels.
    Inspect(InspectRequest),
}

/// The command whose usage should be printed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    /// Top-level command overview.
    Overview,
    /// Model checking.
    Check,
    /// Module inspection.
    Inspect,
}

/// Input path and options for module inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectRequest {
    /// Root module path with its extension resolved.
    pub root: PathBuf,
    /// Whether to emit JSON output.
    pub json: bool,
    /// Additional directories searched for `EXTENDS` modules.
    pub library_dirs: Vec<PathBuf>,
}

/// Output format for `-dump`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DumpFormat {
    /// Plain TLC state dump (`.dump`).
    #[default]
    Plain,
    /// Graphviz DOT state graph (`.dot`).
    Dot {
        /// Whether to emit edge action labels (`dot,actionlabels`).
        action_labels: bool,
    },
}

/// Input paths and options for a model run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckRequest {
    /// Root module path with its extension resolved.
    pub root: PathBuf,
    /// The explicit config path, or `None` to derive it from the root.
    pub config: Option<PathBuf>,
    /// Options decoded from the command line.
    pub options: CheckOptions,
}

/// Decoded model-checking options, including requests the checker may reject.
///
/// Construct with [`CheckOptions::new`] or [`CheckOptions::default`] and
/// configure via the builder methods. When passed to the in-memory library API
/// [`crate::check`], execution honors `workers`, `disable_deadlock`,
/// `max_states`, `coverage_minutes`, `continue_after_violation`,
/// `liveness_schedule`, and `fingerprint`; filesystem and CLI replay fields
/// (`metadata_dir`, `dump`, `dump_format`, `library_dirs`, `seed`,
/// `fingerprint_polynomial`) are CLI-only and ignored by [`crate::check`].
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CheckOptions {
    /// The requested width. `None` leaves the default to the checker.
    pub workers: Option<Workers>,
    /// TLC's `-deadlock` overrides the configuration and disables the check.
    pub disable_deadlock: bool,
    /// Optional directory to create for run metadata.
    pub metadata_dir: Option<PathBuf>,
    /// Optional state or graph dump path.
    pub dump: Option<PathBuf>,
    /// Format for the requested dump.
    pub dump_format: DumpFormat,
    /// Optional upper bound on distinct states explored.
    pub max_states: Option<NonZeroUsize>,
    /// Additional directories searched for `EXTENDS` modules.
    pub library_dirs: Vec<PathBuf>,
    /// Signed TLC seed supplied for replay.
    pub seed: Option<i64>,
    /// TLC fingerprint polynomial index supplied for replay.
    pub fingerprint_polynomial: Option<u8>,
    /// Requested source-coverage interval in minutes.
    pub coverage_minutes: Option<u32>,
    /// Whether the caller requested continuation after a violation.
    pub continue_after_violation: bool,
    /// Requested schedule for checking liveness.
    pub liveness_schedule: Option<LivenessSchedule>,
    /// Opt-in 128-bit fingerprint visited set for safety-only runs.
    pub fingerprint: bool,
    /// Whose order of names and strings to follow. For the command line's
    /// `-noGenerateSpecTE` only, and not part of the supported API.
    #[doc(hidden)]
    pub order: diodor_order::Release,
}

/// How the breadth-first search tracks visited states.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StateIdentity {
    /// Store exact concrete state keys (default; zero collision risk and required for temporal checking).
    #[default]
    Exact,
    /// Store 128-bit state fingerprints in safety-only mode for lower memory usage and faster BFS.
    Fingerprint128,
}

impl CheckOptions {
    /// Create a default set of model-checking options.
    ///
    /// Defaults to serial execution, deadlock checking enabled, unlimited states,
    /// and [`StateIdentity::Exact`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the worker parallelism for breadth-first search.
    #[must_use]
    pub const fn workers(mut self, workers: Workers) -> Self {
        self.workers = Some(workers);
        self
    }

    /// Enable or disable deadlock detection (overrides `CHECK_DEADLOCK` when disabled).
    #[must_use]
    pub const fn deadlock(mut self, enabled: bool) -> Self {
        self.disable_deadlock = !enabled;
        self
    }

    /// Set a signed seed for deterministic replay.
    #[must_use]
    pub const fn seed(mut self, seed: i64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Stop breadth-first search cleanly after discovering `limit` distinct states.
    ///
    /// Passing `0` clears the limit.
    #[must_use]
    pub const fn max_states(mut self, limit: usize) -> Self {
        self.max_states = NonZeroUsize::new(limit);
        self
    }

    /// Choose how visited states are represented in memory during safety search.
    ///
    /// Defaults to [`StateIdentity::Exact`].
    #[must_use]
    pub const fn state_identity(mut self, identity: StateIdentity) -> Self {
        self.fingerprint = matches!(identity, StateIdentity::Fingerprint128);
        self
    }

    /// Set the liveness checking schedule.
    #[must_use]
    pub const fn liveness_schedule(mut self, schedule: LivenessSchedule) -> Self {
        self.liveness_schedule = Some(schedule);
        self
    }
}

/// Requested search parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workers {
    /// Use the available worker capacity.
    Auto,
    /// Use an explicit positive worker count.
    Count(NonZeroUsize),
}

/// Schedule for checking liveness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LivenessSchedule {
    /// Check after the safety search completes.
    FinalOnly,
}

/// An invalid or incomplete argument list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliError {
    /// The required root module path was absent.
    MissingRoot,
    /// A required option was absent.
    RequiredOption(&'static str),
    /// An option is unrecognized for this command.
    UnknownOption(OsString),
    /// An argument is unexpected in this position or combination.
    UnexpectedArgument(OsString),
    /// A single-use option was supplied more than once.
    DuplicateOption(&'static str),
    /// An option that takes a value was supplied without one.
    MissingValue(&'static str),
    /// An option or positional value is malformed.
    InvalidValue {
        /// Option or positional argument name.
        argument: &'static str,
        /// Original invalid value.
        value: OsString,
        /// Description of the accepted values.
        expected: &'static str,
    },
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingRoot => {
                write!(f, "missing root module path (e.g. `diodor check Spec.tla`)")
            }
            Self::RequiredOption(option) => write!(f, "required option {option}"),
            Self::UnknownOption(option) => {
                if let Some(suggestion) = option.to_str().and_then(suggest_option) {
                    write!(
                        f,
                        "unknown option {} (did you mean `{suggestion}`?)",
                        Quoted(option)
                    )
                } else {
                    write!(f, "unknown option {}", Quoted(option))
                }
            }
            Self::UnexpectedArgument(arg) => write!(f, "unexpected argument {}", Quoted(arg)),
            Self::DuplicateOption(option) => write!(f, "duplicate option {option}"),
            Self::MissingValue(option) => write!(f, "missing value for {option}"),
            Self::InvalidValue {
                argument,
                value,
                expected,
            } => write!(
                f,
                "invalid value {} for {argument}, expected {expected}",
                Quoted(value)
            ),
        }
    }
}

impl Error for CliError {}

/// Decode arguments after the executable name without accessing the filesystem.
/// A root without an extension gets `.tla`. Config paths are resolved separately.
///
/// # Errors
///
/// Returns a [`CliError`] for malformed check arguments or extra arguments to help.
pub fn parse_args(
    args: impl IntoIterator<Item = impl Into<OsString>>,
) -> Result<Command, CliError> {
    let mut args = args.into_iter().map(Into::into).peekable();
    if matches!(
        args.peek().and_then(|arg| arg.to_str()),
        Some("--version" | "-V")
    ) {
        args.next();
        if let Some(extra) = args.next() {
            return Err(CliError::UnexpectedArgument(extra));
        }
        return Ok(Command::Version);
    }
    let (topic, explicit_subcommand) = take_subcommand(&mut args);

    if matches!(
        args.peek().and_then(|arg| arg.to_str()),
        Some("--help" | "-h")
    ) {
        args.next();
        if let Some(extra) = args.next() {
            return Err(CliError::UnexpectedArgument(extra));
        }
        return Ok(Command::Help(if explicit_subcommand {
            topic
        } else {
            HelpTopic::Overview
        }));
    }

    match topic {
        HelpTopic::Overview | HelpTopic::Check => parse_check(args).map(Command::Check),
        HelpTopic::Inspect => parse_inspect(args).map(Command::Inspect),
    }
}

fn take_subcommand(
    args: &mut std::iter::Peekable<impl Iterator<Item = OsString>>,
) -> (HelpTopic, bool) {
    let topic = match args.peek().and_then(|arg| arg.to_str()) {
        Some("check") => HelpTopic::Check,
        Some("inspect") => HelpTopic::Inspect,
        _ => return (HelpTopic::Check, false),
    };
    args.next();
    (topic, true)
}

fn parse_inspect(mut args: impl Iterator<Item = OsString>) -> Result<InspectRequest, CliError> {
    let mut root = None;
    let mut json = false;
    let mut library_dirs = Vec::new();
    let mut positional_only = false;

    while let Some(arg) = args.next() {
        if positional_only || !is_option(&arg) {
            if root.is_some() {
                return Err(CliError::UnexpectedArgument(arg));
            }
            root = Some(path(arg, "root module", true)?);
            continue;
        }
        let (flag, inline) = split_long_option(arg);
        match (flag.to_str(), inline) {
            (Some("--"), None) => positional_only = true,
            (Some("--json"), None) => enable_once(&mut json, "--json")?,
            (Some("-I" | "--library"), inline) => {
                let value = take_value(inline, &mut args, "-I", false)?;
                library_dirs.push(path(value, "-I", false)?);
            }
            (_, inline) => return Err(CliError::UnknownOption(rejoin_option(flag, inline))),
        }
    }

    let mut root = root.ok_or(CliError::MissingRoot)?;
    if root.extension().is_none() {
        root.set_extension("tla");
    }
    Ok(InspectRequest {
        root,
        json,
        library_dirs,
    })
}

fn parse_check(mut args: impl Iterator<Item = OsString>) -> Result<CheckRequest, CliError> {
    let mut root = None;
    let mut config = None;
    let mut options = CheckOptions::default();
    let mut positional_only = false;

    while let Some(arg) = args.next() {
        if positional_only || !is_option(&arg) {
            if root.is_some() {
                return Err(CliError::UnexpectedArgument(arg));
            }
            root = Some(path(arg, "root module", true)?);
            continue;
        }

        let (flag, inline) = split_long_option(arg);
        match (flag.to_str(), inline) {
            (Some("--"), None) => positional_only = true,
            (Some("-c" | "-config" | "--config"), inline) => {
                let value = take_value(inline, &mut args, "-config", false)?;
                config = Some(path(value, "-config", true)?);
            }
            (_, inline) => parse_shared_option(flag, inline, &mut args, &mut options)?,
        }
    }

    let mut root = root.ok_or(CliError::MissingRoot)?;
    if root.extension().is_none() {
        root.set_extension("tla");
    }
    Ok(CheckRequest {
        root,
        config,
        options,
    })
}

fn parse_shared_option(
    flag: OsString,
    inline: Option<OsString>,
    args: &mut impl Iterator<Item = OsString>,
    options: &mut CheckOptions,
) -> Result<(), CliError> {
    match flag.to_str() {
        Some("-w" | "-workers" | "--workers") => {
            let value = take_value(inline, args, "-workers", true)?;
            options.workers = Some(decode(
                value,
                "-workers",
                "an integer from 1 through 2147483647 or auto",
                |s| {
                    if s.eq_ignore_ascii_case("auto") {
                        Some(Workers::Auto)
                    } else {
                        s.parse::<NonZeroUsize>()
                            .ok()
                            .filter(|count| i32::try_from(count.get()).is_ok())
                            .map(Workers::Count)
                    }
                },
            )?);
        }
        Some("-seed" | "--seed") => {
            let value = take_value(inline, args, "-seed", true)?;
            let seed = decode(value, "-seed", "a signed 64-bit integer", |s| {
                s.parse().ok()
            })?;
            set_once(&mut options.seed, "-seed", seed)?;
        }
        Some("-fp" | "--fp") => {
            let value = take_value(inline, args, "-fp", true)?;
            let polynomial = decode(value, "-fp", "a polynomial index from 0 through 130", |s| {
                s.parse().ok().filter(|index| *index <= 130)
            })?;
            set_once(&mut options.fingerprint_polynomial, "-fp", polynomial)?;
        }
        _ => return parse_check_only_option(flag, inline, args, options),
    }
    Ok(())
}

fn parse_check_only_option(
    flag: OsString,
    inline: Option<OsString>,
    args: &mut impl Iterator<Item = OsString>,
    options: &mut CheckOptions,
) -> Result<(), CliError> {
    match (flag.to_str(), inline) {
        (Some("-deadlock" | "--no-deadlock"), None) => {
            enable_once(&mut options.disable_deadlock, "-deadlock")?;
        }
        (Some("-fingerprint" | "--fingerprint"), None) => {
            enable_once(&mut options.fingerprint, "--fingerprint")?;
        }
        (Some("-noGenerateSpecTE"), None) => {
            options.order = diodor_order::Release::V1_8_0WithoutTrace;
        }
        (Some("-metadir" | "--metadir"), inline) => {
            let value = take_value(inline, args, "-metadir", false)?;
            set_once(
                &mut options.metadata_dir,
                "-metadir",
                path(value, "-metadir", false)?,
            )?;
        }
        (Some("-dump" | "--dump"), inline) => parse_dump_option(inline, args, options)?,
        (Some("--max-states" | "-max-states"), inline) => {
            let value = take_value(inline, args, "--max-states", true)?;
            let limit = decode(value, "--max-states", "a positive integer", |s| {
                s.parse::<NonZeroUsize>().ok()
            })?;
            set_once(&mut options.max_states, "--max-states", limit)?;
        }
        (Some("-I" | "--library"), inline) => {
            let value = take_value(inline, args, "-I", false)?;
            options.library_dirs.push(path(value, "-I", false)?);
        }
        (Some("-coverage" | "--coverage"), inline) => {
            let value = take_value(inline, args, "-coverage", true)?;
            let minutes = decode(
                value,
                "-coverage",
                "minutes from 0 through 2147483647",
                |s| {
                    s.parse::<u32>()
                        .ok()
                        .filter(|minutes| i32::try_from(*minutes).is_ok())
                },
            )?;
            set_once(&mut options.coverage_minutes, "-coverage", minutes)?;
        }
        (Some("-continue" | "--continue"), None) => {
            enable_once(&mut options.continue_after_violation, "-continue")?;
        }
        (Some("-lncheck" | "--lncheck"), inline) => {
            let value = take_value(inline, args, "-lncheck", false)?;
            let schedule = decode(value, "-lncheck", "final", |s| {
                s.eq_ignore_ascii_case("final")
                    .then_some(LivenessSchedule::FinalOnly)
            })?;
            set_once(&mut options.liveness_schedule, "-lncheck", schedule)?;
        }
        (_, inline) => parse_benign_tlc_option(rejoin_option(flag, inline), args)?,
    }
    Ok(())
}

fn parse_dump_option(
    inline: Option<OsString>,
    args: &mut impl Iterator<Item = OsString>,
    options: &mut CheckOptions,
) -> Result<(), CliError> {
    let value = take_value(inline, args, "-dump", false)?;
    let (format, dump_path) = if value == "dot" {
        (
            DumpFormat::Dot {
                action_labels: false,
            },
            next_value(args, "-dump", false)?,
        )
    } else if value == "dot,actionlabels" {
        (
            DumpFormat::Dot {
                action_labels: true,
            },
            next_value(args, "-dump", false)?,
        )
    } else if value.as_encoded_bytes().starts_with(b"dot,") {
        return Err(invalid_value(
            "-dump",
            value,
            "a plain state-dump path, dot, or dot,actionlabels",
        ));
    } else {
        (DumpFormat::Plain, value)
    };
    set_once(&mut options.dump, "-dump", path(dump_path, "-dump", true)?)?;
    options.dump_format = format;
    Ok(())
}

fn parse_benign_tlc_option(
    arg: OsString,
    args: &mut impl Iterator<Item = OsString>,
) -> Result<(), CliError> {
    match arg.to_str() {
        Some("-cleanup" | "-nowarning" | "-gzip") => Ok(()),
        Some("-checkpoint") => {
            let value = next_value(args, "-checkpoint", true)?;
            decode(value, "-checkpoint", "a non-negative integer", |s| {
                s.parse::<u32>()
                    .ok()
                    .filter(|minutes| i32::try_from(*minutes).is_ok())
            })
            .map(|_| ())
        }
        Some("-fpmem") => {
            let value = next_value(args, "-fpmem", true)?;
            decode(value, "-fpmem", "a positive number", |s| {
                s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
            })
            .map(|_| ())
        }
        Some("-fpbits") => {
            let value = next_value(args, "-fpbits", true)?;
            decode(value, "-fpbits", "an integer from 0 through 30", |s| {
                s.parse::<u8>().ok().filter(|bits| *bits <= 30)
            })
            .map(|_| ())
        }
        _ => Err(CliError::UnknownOption(arg)),
    }
}

fn is_option(value: &OsStr) -> bool {
    value.as_encoded_bytes().starts_with(b"-")
}

fn split_long_option(arg: OsString) -> (OsString, Option<OsString>) {
    if let Some(text) = arg.to_str()
        && text.starts_with("--")
        && let Some((flag, value)) = text.split_once('=')
        && flag.len() > 2
    {
        return (OsString::from(flag), Some(OsString::from(value)));
    }
    (arg, None)
}

fn rejoin_option(mut flag: OsString, inline: Option<OsString>) -> OsString {
    if let Some(value) = inline {
        flag.push("=");
        flag.push(value);
    }
    flag
}

fn take_value(
    inline: Option<OsString>,
    args: &mut impl Iterator<Item = OsString>,
    option: &'static str,
    numeric: bool,
) -> Result<OsString, CliError> {
    if let Some(value) = inline {
        return Ok(value);
    }
    next_value(args, option, numeric)
}

const KNOWN_OPTIONS: &[&str] = &[
    "--help",
    "--version",
    "--config",
    "-config",
    "--workers",
    "-workers",
    "--no-deadlock",
    "-deadlock",
    "--metadir",
    "-metadir",
    "--dump",
    "-dump",
    "--max-states",
    "-max-states",
    "--library",
    "--seed",
    "-seed",
    "--fp",
    "-fp",
    "--coverage",
    "-coverage",
    "--continue",
    "-continue",
    "--lncheck",
    "-lncheck",
    "-noGenerateSpecTE",
    "--json",
];

fn suggest_option(unknown: &str) -> Option<&'static str> {
    let query = unknown.split('=').next().unwrap_or(unknown);
    if query.len() < 3 || !query.starts_with('-') {
        return None;
    }
    KNOWN_OPTIONS
        .iter()
        .filter_map(|&candidate| {
            let distance = edit_distance(query.as_bytes(), candidate.as_bytes());
            (distance > 0 && distance <= 2).then_some((distance, candidate))
        })
        .min_by_key(|&(distance, _)| distance)
        .map(|(_, candidate)| candidate)
}

fn edit_distance(left: &[u8], right: &[u8]) -> usize {
    if left.len().abs_diff(right.len()) > 2 {
        return 3;
    }
    let mut prev: Vec<usize> = (0..=right.len()).collect();
    let mut curr = vec![0; right.len() + 1];
    for (i, &lc) in left.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &rc) in right.iter().enumerate() {
            let cost = usize::from(!lc.eq_ignore_ascii_case(&rc));
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[right.len()]
}

fn next_value(
    args: &mut impl Iterator<Item = OsString>,
    option: &'static str,
    numeric: bool,
) -> Result<OsString, CliError> {
    args.next()
        .filter(|value| {
            !is_option(value)
                || numeric
                    && value
                        .as_encoded_bytes()
                        .get(1)
                        .is_some_and(u8::is_ascii_digit)
        })
        .ok_or(CliError::MissingValue(option))
}

fn path(value: OsString, argument: &'static str, file: bool) -> Result<PathBuf, CliError> {
    let bytes = value.as_encoded_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(invalid_value(
            argument,
            value,
            "a nonempty path without NUL bytes",
        ));
    }
    let path = PathBuf::from(value);
    if file
        && !path.file_name().is_some_and(|name| {
            path.as_os_str()
                .as_encoded_bytes()
                .ends_with(name.as_encoded_bytes())
        })
    {
        return Err(invalid_value(
            argument,
            path.into_os_string(),
            "a path ending in a file name",
        ));
    }
    Ok(path)
}

fn decode<T>(
    value: OsString,
    argument: &'static str,
    expected: &'static str,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Result<T, CliError> {
    value
        .to_str()
        .and_then(parse)
        .ok_or_else(|| invalid_value(argument, value, expected))
}

const fn invalid_value(
    argument: &'static str,
    value: OsString,
    expected: &'static str,
) -> CliError {
    CliError::InvalidValue {
        argument,
        value,
        expected,
    }
}

fn set_once<T>(slot: &mut Option<T>, option: &'static str, value: T) -> Result<(), CliError> {
    if slot.is_some() {
        return Err(CliError::DuplicateOption(option));
    }
    *slot = Some(value);
    Ok(())
}

const fn enable_once(flag: &mut bool, option: &'static str) -> Result<(), CliError> {
    if std::mem::replace(flag, true) {
        return Err(CliError::DuplicateOption(option));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CliError, Command, NonZeroUsize, Workers, parse_args};

    #[test]
    fn rejects_worker_and_coverage_overflow() {
        for option in ["-workers", "-coverage"] {
            assert!(
                matches!(
                    parse_args([option, "2147483648", "Model"]),
                    Err(CliError::InvalidValue { argument, .. }) if argument == option
                ),
                "{option}"
            );
        }
    }

    #[test]
    fn accepts_native_integer_boundaries() {
        let Command::Check(request) =
            parse_args(["-workers", "2147483647", "-coverage", "2147483647", "Model"]).unwrap()
        else {
            panic!("expected a check request");
        };
        assert_eq!(
            request.options.workers,
            NonZeroUsize::new(2_147_483_647).map(Workers::Count)
        );
        assert_eq!(request.options.coverage_minutes, Some(2_147_483_647));

        let Command::Check(request) = parse_args(["-coverage", "0", "Model"]).unwrap() else {
            panic!("expected a check request");
        };
        assert_eq!(request.options.coverage_minutes, Some(0));
    }

    #[test]
    fn accepts_benign_tlc_drop_in_flags() {
        let Command::Check(request) = parse_args([
            "-cleanup",
            "-nowarning",
            "-noGenerateSpecTE",
            "-gzip",
            "-checkpoint",
            "0",
            "-fpmem",
            "0.25",
            "-fpbits",
            "1",
            "-lncheck",
            "FINAL",
            "-workers",
            "auto",
            "Model",
        ])
        .unwrap() else {
            panic!("expected a check request");
        };
        assert_eq!(request.options.workers, Some(Workers::Auto));
    }
}
