//! Safety checking on fixed-width rows, for specifications that allow it.
//!
//! The variables' types are inferred from the initial states and the
//! next-state relation. Binders over known sets are unrolled and constants
//! folded, which leaves a graph of word operations that is evaluated for 64
//! states at a time.
//!
//! This engine only ever reports success. It *declines* a specification it
//! does not support, and any search that meets a violation, a deadlock or an
//! evaluation error. The ordinary engine then runs from the start, so every
//! error message and trace comes from it. A node that can fail therefore marks
//! the states where TLC could report an error, including where TLC's order of
//! evaluation is not known.

mod action;
mod compare;
mod compile;
mod distinct;
mod expr;
mod graph;
mod keys;
mod layout;
mod machine;
mod member;
mod plan;
mod scope;
mod search;
mod symmetry;
mod times;
mod value;

use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::thread::{available_parallelism, scope};

use diodor_eval::Evaluator;
use diodor_eval::vm::{VmMode, vm_mode};
use diodor_model::{BehaviorSelection, Model};
use diodor_search::{
    Counters, Generation, Graph, Observer, Options, Outcome, Preprocess, ProviderError, Report,
    TransitionProvider as _, Workers,
};
use diodor_values::Value;

use crate::provider::{ConfiguredProvider, Diagnostic};

use symmetry::Group;

use plan::{Draft, Plan, Subject, compile};
use search::{Counts, run};

/// Why a specification is left to the ordinary engine.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Decline(&'static str);

type Result<T> = std::result::Result<T, Decline>;

/// Initial states that are compiled for before the rest are generated.
const SAMPLE: usize = 64;
const MAX_INITIAL: usize = 1 << 21;
/// For recursion as deep as `compile.rs` lets a graph get.
const STACK: usize = 128 << 20;

/// How to treat specifications that this engine declines.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    /// Run the ordinary engine (`DIODOR_TYPED` unset).
    Fallback,
    /// Do not try this engine (`DIODOR_TYPED=off`, or a `DIODOR_VM` setting
    /// that is about how the ordinary engine evaluates).
    Off,
    /// Report the reason as an error, for tests (`DIODOR_TYPED=only`).
    Only,
}

impl Mode {
    fn from_environment() -> Self {
        match std::env::var("DIODOR_TYPED").as_deref() {
            Ok("off") => Self::Off,
            Ok("only") => Self::Only,
            _ if vm_mode() != VmMode::On => Self::Off,
            _ => Self::Fallback,
        }
    }
}

type CheckReport<'m, 'c, 'p, 'ast, 'src> = Report<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>;

/// Check the whole state space, or return `None` to run the ordinary engine.
pub(crate) fn try_check<'m, 'c, 'p, 'ast, 'src>(
    provider: &ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    options: Options,
    observer: &mut impl Observer<ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>>,
) -> Option<CheckReport<'m, 'c, 'p, 'ast, 'src>> {
    let mode = Mode::from_environment();
    if mode == Mode::Off || observer.max_states().is_some() || observer.observes_raw_successors() {
        return None;
    }
    let mut report = Report {
        outcome: Outcome::Success,
        native_exit_code: None,
        error_trace: None,
        counters: None,
        depth: None,
        graph: Graph {
            states: Vec::new(),
            edges: None,
        },
    };
    match check(provider, options) {
        Ok(counts) => {
            let written = observer
                .try_initial_started()
                .and_then(|()| observer.finish());
            if let Err(error) = written {
                report.outcome = error.into();
                return Some(report);
            }
            report.native_exit_code = Some(0);
            report.depth = Some(counts.depth);
            report.counters = Some(Counters {
                generated: counts.generated,
                distinct: counts.distinct,
                queued: 0,
            });
            Some(report)
        }
        Err(Decline(reason)) if mode == Mode::Only => {
            report.outcome = Outcome::Error {
                phase: diodor_search::Phase::Preprocess,
                error: ProviderError::Unsupported(Diagnostic::Unsupported(format!(
                    "typed engine: {reason}"
                ))),
            };
            Some(report)
        }
        Err(_) => None,
    }
}

fn check(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>, options: Options) -> Result<Counts> {
    eligible(provider)?;
    let plan = prepare(provider)?;
    let mut printed = false;
    let ready = provider.preprocess(&mut |_| printed = true);
    if printed || !matches!(ready, Ok(Preprocess::Search)) {
        return Err(Decline("assumption or constant check with a result"));
    }
    let check_deadlock = options.check_deadlock.unwrap_or(true) && !options.cli_deadlock_disabled;
    let pool = match worker_count(options.workers) {
        1 => None,
        workers => rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .stack_size(STACK)
            .build()
            .ok(),
    };
    with_stack(|| run(&plan, check_deadlock, pool.as_ref()))
}

/// Compilation recurses with the specification's expressions, and evaluation
/// with the graph made from them.
fn with_stack<T: Send>(work: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    scope(|threads| {
        let thread = std::thread::Builder::new()
            .stack_size(STACK)
            .spawn_scoped(threads, work)
            .map_err(|_| Decline("no thread to work on"))?;
        thread
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

fn worker_count(workers: Workers) -> usize {
    let hardware = available_parallelism().map_or(1, NonZeroUsize::get);
    match workers {
        Workers::Serial => 1,
        Workers::Count(count) => count.get().min(hardware),
        Workers::Auto => hardware,
    }
}

fn eligible(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> Result<()> {
    let model = provider.model();
    let checks = model.view.is_some()
        || !model.properties.is_empty()
        || !model.action_constraints.is_empty()
        || model.alias.is_some()
        || model.postcondition.is_some();
    if checks {
        return Err(Decline("configuration beyond invariants and constraints"));
    }
    if matches!(model.behavior.selected, BehaviorSelection::None) || model.variables().len() == 0 {
        return Err(Decline("behavior without variables"));
    }
    if provider.is_reference_mode()
        || provider.requires_serial_evaluation()
        || model.uses_runtime_strings()
    {
        return Err(Decline("order-sensitive evaluation"));
    }
    Ok(())
}

/// Compile for a sample of the initial states before generating them all.
fn prepare(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> Result<Plan> {
    with_stack(|| {
        let model = provider.model();
        let mut evaluator = Evaluator::new(provider.native_values());
        let group = match model.symmetry_group(&mut evaluator) {
            Ok(group) => group.map(Group::new).transpose()?,
            Err(_) => return Err(Decline("symmetry with an error")),
        };
        if !evaluator.take_effects().is_empty() {
            return Err(Decline("symmetry that prints"));
        }
        let group = group.as_ref();
        let sample = initial_states(provider, SAMPLE)?;
        let draft = compile_for(provider, &sample, group)?;
        if sample.len() < SAMPLE {
            return Ok(draft.into_plan());
        }
        let all = initial_states(provider, MAX_INITIAL)?;
        if all.len() == MAX_INITIAL {
            return Err(Decline("many initial states"));
        }
        match draft.pack(&all) {
            Some(initial) => Ok(Plan {
                initial,
                ..draft.into_plan()
            }),
            None => compile_for(provider, &all, group).map(Draft::into_plan),
        }
    })
}

fn compile_for(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    initial: &[Vec<Value>],
    group: Option<&Group>,
) -> Result<Draft> {
    let model: &Model<'_, '_, '_, '_> = provider.model();
    compile(&Subject {
        model,
        native: provider.native_values(),
        initial,
        group,
    })
}

/// Up to `limit` initial states, as the values of the variables' slots.
fn initial_states(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    limit: usize,
) -> Result<Vec<Vec<Value>>> {
    let mut states = Vec::new();
    let mut usable = true;
    let generated = provider.init(&mut |event| {
        let values = match &event {
            Generation::Candidate(state) => state
                .compact_slots()
                .and_then(|slots| slots.iter().cloned().collect::<Option<Vec<_>>>()),
            Generation::Effect(_) => None,
        };
        usable &= values.is_some();
        states.extend(values);
        if usable && states.len() < limit {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    });
    if generated.is_err() || !usable {
        return Err(Decline("initial states with an error or output"));
    }
    Ok(states)
}
