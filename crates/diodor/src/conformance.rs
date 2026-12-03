//! Check one supplied typed safety prefix or lasso against a bound model.
//!
//! Replay uses the configured model and value ordering that produced the frames.
//! A result applies only to those frames and the supplied ending.

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use diodor_eval::{EvalError, Evaluator, ValueFrame};
use diodor_model::temporal::CompiledTemporal;
use diodor_model::{
    BehaviorSelection, DeclarationKind, Level, Model, Predicate, PropertyCheck, TemporalConjunct,
};
use diodor_search::{
    Generation, Phase, Preprocess, ProviderError, Transition, TransitionProvider as _, Violation,
};
use diodor_syntax::{Expr, ExprKind, Operator, OperatorKind};
pub use diodor_temporal::EdgeKind;
use diodor_temporal::{
    Completeness, EdgeId, Fairness, Formula, Graph, GraphInput, Lasso, State, StateId, verify_lasso,
};
use diodor_values::{Native, ValueKey};

use crate::provider::{Action, ConfiguredProvider, Diagnostic};

/// Interpretation of the end of the supplied path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ending {
    /// Check a finite safety prefix ending at the final frame.
    Finite,
    /// A raw, admitted Next edge must connect the last frame to this zero-based position.
    Loop(usize),
    /// Repeat the entire last frame forever using the model's stuttering rule.
    Stutter,
}

/// Bounds on this replay. The evaluator retains its normal per-call limits.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Maximum number of supplied frames, counting repeated positions.
    pub max_states: usize,
    /// Maximum number of raw Init and Next candidates examined across the replay.
    pub max_candidates: usize,
    /// Limits for construction and evaluation of the labeled lasso.
    pub temporal: diodor_temporal::Limits,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_states: 4_096,
            max_candidates: 100_000,
            temporal: diodor_temporal::Limits::default(),
        }
    }
}

/// Conformance of one checked behavior.
#[derive(Debug, Eq, PartialEq)]
pub enum Verified {
    /// The terminal safety violation or raw-Next deadlock established by this prefix.
    /// A value of `None` means the finite checks established neither.
    Finite(Option<Violation<String>>),
    /// Temporal-level `PROPERTY` names and their truth on the admitted lasso, in
    /// configuration order. This includes boxed safety properties at temporal level.
    Temporal(Vec<(String, bool)>),
}

/// Evidence that prevented conformance. Positions are zero-based frame indices.
/// For an edge check the position identifies the destination.
#[derive(Debug)]
pub enum Error {
    /// No initial frame was provided.
    EmptyPath,
    /// The specified loop entry is outside the path.
    LoopEntry(usize),
    /// The frame has missing or extra assignments for this model.
    StateShape(usize),
    /// No exact initial or successor candidate was generated.
    MissingCandidate {
        /// Frame for which a candidate was required.
        position: usize,
        /// Generation phase.
        phase: Phase,
    },
    /// The position was filtered and cannot be part of the admitted behavior.
    Excluded {
        /// Excluded frame.
        position: usize,
        /// Constraint that excluded the candidate.
        phase: Phase,
    },
    /// A safety check failed before the requested end, or on a proposed lasso.
    SafetyViolation {
        /// Frame on which the safety check failed.
        position: usize,
        /// Check that failed.
        violation: Violation<String>,
    },
    /// A preprocessing violation has no concrete path.
    PreprocessingViolation(Violation<String>),
    /// The model uses a feature outside this replay's scope.
    Unsupported(&'static str),
    /// An observable effect was encountered while checking this position.
    Effect {
        /// Frame being checked.
        position: usize,
        /// Operation that produced an effect.
        phase: Phase,
    },
    /// A configured provider operation failed.
    Provider {
        /// Frame being checked.
        position: usize,
        /// Operation that failed.
        phase: Phase,
        /// Original provider classification and diagnostic.
        error: ProviderError<Diagnostic>,
    },
    /// The path exceeds the frame limit.
    StateLimit,
    /// The candidate allowance ran out while examining this position.
    CandidateLimit {
        /// Frame being checked.
        position: usize,
        /// Generation phase that exhausted the budget.
        phase: Phase,
    },
    /// The subscript's stuttering condition could not be evaluated.
    StutterEvaluation(EvalError),
    /// The source subscript rejects the declared stutter.
    StutterRejected,
    /// The configured temporal formulas could not be compiled.
    TemporalCompile(Box<diodor_model::Diagnostic>),
    /// A state label could not be evaluated.
    StateLabel(usize, EvalError),
    /// The outgoing edge's label could not be evaluated.
    EdgeLabel(usize, EvalError),
    /// The finite lasso evaluator could not finish.
    TemporalKernel(diodor_temporal::Error),
    /// The loop violates these configured fairness obligations.
    Unfair(Vec<Fairness>),
    /// A residual SPECIFICATION conjunct is false on the lasso.
    SpecificationFalse,
    /// Multiple distinct configured temporal properties are false on the lasso.
    AmbiguousTemporal(Vec<String>),
}

type Result<T> = std::result::Result<T, Error>;
type ProviderResult<T> = std::result::Result<T, ProviderError<Diagnostic>>;
type NextEdge = Transition<ValueFrame, Action>;

/// Check the typed path using the same value ordering as the model checker.
///
/// The first frame must exactly match a generated Init candidate. Each adjacent
/// pair and any [raw closing edge](Ending::Loop) must exactly match a generated
/// Next candidate. The replay checks constraints in generation order and
/// safety on the matched frames and raw edges. Matching consumes the local
/// generator to completion unless an error or terminal safety violation ends it.
///
/// [`Ending::Finite`] interprets the frames as a BFS safety prefix, even if the
/// residual `SPECIFICATION` has no satisfying infinite extension. The final
/// candidate may be excluded by a constraint if its safety check fails. When
/// enabled, the deadlock check at the tail stops at the first raw Next candidate.
/// The model must pass any required compilation and startup checks.
///
/// [`Ending::Stutter`] adds an implicit exact self-edge at the tail, including at
/// a state with no raw Next successor. Local Next evaluation must complete
/// successfully, and any declared stuttering subscript must allow the repeat.
/// Both lasso endings require admission, fairness and satisfaction of residual
/// `SPECIFICATION` formulas before reporting [`Verified::Temporal`].
///
/// Replay rejects effects encountered during local evaluation, including startup
/// probes. Models that require temporal compilation are conservatively rejected
/// if they reference native `Print` or `PrintT`, since temporal evaluation does
/// not expose its effects.
///
/// # Errors
///
/// Returns an error for invalid or excluded paths, unsupported models, effects,
/// evaluation failures, resource limits, unfair lassos and ambiguous attribution.
pub fn verify(
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    path: &[ValueFrame],
    ending: Ending,
    limits: Limits,
) -> Result<Verified> {
    let last = path.len().checked_sub(1).ok_or(Error::EmptyPath)?;
    let entry = match ending {
        Ending::Loop(index) if index > last => return Err(Error::LoopEntry(index)),
        Ending::Loop(index) => Some(index),
        Ending::Stutter => Some(last),
        Ending::Finite => None,
    };
    let (mut replay, compiled) = prepare_replay(model, native, path, entry.is_some(), limits)?;
    if let Some(entry) = entry {
        let closing = if ending == Ending::Stutter {
            EdgeKind::Stutter
        } else {
            EdgeKind::Step
        };
        let walk = Walk {
            path,
            entry,
            kinds: EdgeKinds::Legacy(closing),
        };
        return replay.lasso(walk, compiled, native, limits.temporal);
    }

    if let Some(violation) = replay.finite_prefix(path)? {
        return Ok(Verified::Finite(Some(violation)));
    }
    let deadlock = model.check_deadlock && !replay.has_raw_successor(&path[last], last)?;
    Ok(Verified::Finite(deadlock.then_some(Violation::Deadlock)))
}

/// Check a typed lasso with one exact edge kind per frame.
///
/// Edge `i` goes from `path[i]` to `path[i + 1]`. The final edge goes to
/// `path[entry]`, where `entry` is the zero-based start of the repeating cycle.
/// A [`Step`](EdgeKind::Step) requires a generated, admitted `Next` candidate,
/// including when the frames are equal. A [`Stutter`](EdgeKind::Stutter) requires
/// identical concrete frames and uses the same checks as [`Ending::Stutter`].
/// This exhausts local `Next` generation and candidate constraint checks and
/// evaluates any configured stuttering subscript. The synthetic edge itself
/// is admitted by the stuttering rule.
///
/// The replay recomputes all state and edge labels from the model and frames,
/// then checks fairness, residual `SPECIFICATION` and temporal properties.
/// The same model, frame, effect and resource guards as [`verify`] apply.
///
/// # Errors
///
/// Returns the replay errors described by [`verify`], [`Error::Unsupported`]
/// for a tag count different from the frame count, or a kernel `InvalidStutter`
/// identifying the outgoing edge position for a stutter with unequal frames.
pub fn verify_lasso_path(
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    path: &[ValueFrame],
    kinds: &[EdgeKind],
    entry: usize,
    limits: Limits,
) -> Result<Verified> {
    if path.is_empty() {
        return Err(Error::EmptyPath);
    }
    if entry >= path.len() {
        return Err(Error::LoopEntry(entry));
    }
    if kinds.len() != path.len() {
        return Err(Error::Unsupported(
            "typed lasso requires one edge kind per frame",
        ));
    }
    let (mut replay, compiled) = prepare_replay(model, native, path, true, limits)?;
    let walk = Walk {
        path,
        entry,
        kinds: EdgeKinds::Tagged(kinds),
    };
    replay.lasso(walk, compiled, native, limits.temporal)
}

#[derive(Clone, Copy)]
enum EdgeKinds<'a> {
    Legacy(EdgeKind),
    Tagged(&'a [EdgeKind]),
}

#[derive(Clone, Copy)]
struct Walk<'a> {
    path: &'a [ValueFrame],
    entry: usize,
    kinds: EdgeKinds<'a>,
}

impl Walk<'_> {
    const fn edge(self, from: usize) -> (usize, EdgeKind) {
        let closing = from + 1 == self.path.len();
        let to = if closing { self.entry } else { from + 1 };
        let kind = match self.kinds {
            EdgeKinds::Legacy(kind) if closing => kind,
            EdgeKinds::Legacy(_) => EdgeKind::Step,
            EdgeKinds::Tagged(kinds) => kinds[from],
        };
        (to, kind)
    }
}

fn prepare_replay<'m, 'c, 'p, 'ast, 'src>(
    model: &'m Model<'c, 'p, 'ast, 'src>,
    native: Native<'m>,
    path: &[ValueFrame],
    lasso: bool,
    limits: Limits,
) -> Result<(
    Replay<'m, 'c, 'p, 'ast, 'src>,
    Option<CompiledTemporal<'m, 'c, 'p, 'm>>,
)> {
    if path.len() > limits.max_states {
        return Err(Error::StateLimit);
    }
    if model.view.is_some() || model.symmetry.is_some() {
        return Err(Error::Unsupported("VIEW or SYMMETRY on a concrete path"));
    }
    let mut provider = ConfiguredProvider::new(model, native);
    validate_path(&provider, path)?;
    let can_print = references_print(model);
    let compiled = compile_temporal(model, &mut provider, native, lasso, can_print)?;
    preprocess(&provider, native, can_print)?;
    let replay = Replay {
        provider,
        remaining: limits.max_candidates,
    };
    Ok((replay, compiled))
}

fn validate_path(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    path: &[ValueFrame],
) -> Result<()> {
    let width = provider.model().variables().len();
    for (position, state) in path.iter().enumerate() {
        if state.len() != width {
            return Err(Error::StateShape(position));
        }
        match pure(position, Phase::ValidateState, |emit| {
            provider.validate_state(state, emit)
        }) {
            Err(Error::Provider {
                error:
                    ProviderError::Native {
                        diagnostic: Diagnostic::IncompleteState(_),
                        ..
                    },
                ..
            }) => return Err(Error::StateShape(position)),
            result => result?,
        }
    }
    Ok(())
}

fn references_print(model: &Model<'_, '_, '_, '_>) -> bool {
    let executable = model.executable();
    executable.references().any(|reference| {
        model
            .effective_declaration(reference.target)
            .is_some_and(|id| {
                let declaration = executable.program().declaration(id);
                declaration.kind == DeclarationKind::Standard
                    && declaration.module == "TLC"
                    && matches!(declaration.name, Some("Print" | "PrintT"))
            })
    })
}

fn compile_temporal<'m, 'c, 'p>(
    model: &'m Model<'c, 'p, '_, '_>,
    provider: &mut ConfiguredProvider<'m, 'c, 'p, '_, '_>,
    native: Native<'m>,
    lasso: bool,
    can_print: bool,
) -> Result<Option<CompiledTemporal<'m, 'c, 'p, 'm>>> {
    if can_print {
        // Compilation and labeling buffer effects privately. Decide whether
        // compilation is needed without running effectful code.
        if lasso
            || model.properties.iter().any(|property| {
                property
                    .constituents
                    .iter()
                    .any(|check| matches!(check, PropertyCheck::Temporal(_)))
            })
            || model
                .behavior
                .temporal
                .iter()
                .any(|part| matches!(part, TemporalConjunct::Formula(_)))
        {
            return Err(Error::Unsupported(
                "native printing in a temporally compiled model",
            ));
        }
        return Ok(None);
    }

    let compiled = provider
        .compile_temporal()
        .map_err(Error::TemporalCompile)?;
    if lasso && compiled.is_none() {
        return model
            .compile_temporal(native)
            .map(Some)
            .map_err(Error::TemporalCompile);
    }
    Ok(compiled)
}

fn preprocess(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    native: Native<'_>,
    can_print: bool,
) -> Result<()> {
    match pure(0, Phase::Preprocess, |emit| provider.preprocess(emit))? {
        Preprocess::Search => {}
        Preprocess::ConstantInvariant(name) => {
            return Err(Error::PreprocessingViolation(Violation::ConstantInvariant(
                name,
            )));
        }
        Preprocess::ConstantProperty(name) => {
            return Err(Error::PreprocessingViolation(Violation::ConstantProperty(
                name,
            )));
        }
    }
    if can_print {
        check_constant_probe_effects(provider.model(), native)?;
    }
    Ok(())
}

fn check_constant_probe_effects(model: &Model<'_, '_, '_, '_>, native: Native<'_>) -> Result<()> {
    // After successful preprocessing, repeat the constant-fold probes whose
    // effects the provider captures privately. Its preprocessing result still
    // decides startup failures. Here we only need the buffered effects.
    let initial = match &model.behavior.selected {
        BehaviorSelection::Specification(_) => model.behavior.initial.as_slice(),
        BehaviorSelection::InitNext { .. } | BehaviorSelection::None => &[],
    };
    let initial = initial.iter().filter_map(|predicate| match predicate {
        Predicate::Expression(term)
            if matches!(model.uncaptured_level(term), Ok(Level::Constant)) =>
        {
            Some(term)
        }
        _ => None,
    });
    let configured = model
        .invariants
        .iter()
        .chain(&model.constraints)
        .chain(&model.action_constraints)
        .filter_map(|selection| match (&selection.predicate, selection.level) {
            (Predicate::Expression(term), Level::Constant) => Some(term),
            _ => None,
        });
    let empty = ValueFrame::new();
    for term in initial.chain(configured) {
        let mut evaluator = Evaluator::new(native);
        let _checked = model.test_term(term, &mut evaluator, &empty, None);
        if !evaluator.effects().is_empty() {
            return Err(Error::Effect {
                position: 0,
                phase: Phase::Preprocess,
            });
        }
    }
    Ok(())
}

struct Replay<'m, 'c, 'p, 'ast, 'src> {
    provider: ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    remaining: usize,
}

impl Replay<'_, '_, '_, '_, '_> {
    fn finite_prefix(&mut self, path: &[ValueFrame]) -> Result<Option<Violation<String>>> {
        let last = path.len() - 1;
        if let Some(violation) = self.initial(&path[0], last == 0)? {
            return Ok(Some(violation));
        }
        for (offset, pair) in path.windows(2).enumerate() {
            let position = offset + 1;
            if let Some(violation) = self.step(&pair[0], &pair[1], position, position == last)? {
                return Ok(Some(violation));
            }
        }
        Ok(None)
    }

    fn lasso(
        &mut self,
        walk: Walk<'_>,
        compiled: Option<CompiledTemporal<'_, '_, '_, '_>>,
        native: Native<'_>,
        limits: diodor_temporal::Limits,
    ) -> Result<Verified> {
        self.initial(&walk.path[0], false)?;
        for (i, from) in walk.path.iter().enumerate() {
            let (to, kind) = walk.edge(i);
            let target = &walk.path[to];
            match kind {
                EdgeKind::Step => {
                    self.step(from, target, to, false)?;
                }
                EdgeKind::Stutter => {
                    if matches!(walk.kinds, EdgeKinds::Tagged(_)) && !exact(from, target) {
                        return Err(Error::TemporalKernel(
                            diodor_temporal::Error::InvalidStutter(EdgeId(graph_index(i)?)),
                        ));
                    }
                    self.stutter(from, to, native)?;
                }
            }
        }
        let compiled = compiled.ok_or(Error::Unsupported("missing compiled temporal model"))?;
        temporal(&compiled, walk, limits).map(Verified::Temporal)
    }

    fn initial(
        &mut self,
        target: &ValueFrame,
        terminal: bool,
    ) -> Result<Option<Violation<String>>> {
        let provider = &self.provider;
        let mut matched = false;
        let violation = scan(
            provider,
            &mut self.remaining,
            0,
            Phase::Init,
            |emit| provider.init(emit),
            |state| state,
            |state| {
                let admitted = pure(0, Phase::StateConstraint, |emit| {
                    provider.state_constraint(state, emit)
                })?;
                if !exact(state, target) {
                    return Ok(ControlFlow::Continue(()));
                }
                matched = true;
                let violation = if let Some(name) = pure(0, Phase::InitialInvariant, |emit| {
                    provider.invariant(state, emit)
                })? {
                    Some(Violation::InitialInvariant(name))
                } else {
                    pure(0, Phase::InitialProperty, |emit| {
                        provider.initial_property(state, emit)
                    })?
                    .map(Violation::ImpliedInitialProperty)
                };
                checked(
                    0,
                    terminal,
                    (!admitted).then_some(Phase::StateConstraint),
                    violation,
                )
            },
        )?;
        if !matched {
            return Err(Error::MissingCandidate {
                position: 0,
                phase: Phase::Init,
            });
        }
        Ok(violation)
    }

    fn step(
        &mut self,
        from: &ValueFrame,
        target: &ValueFrame,
        position: usize,
        terminal: bool,
    ) -> Result<Option<Violation<String>>> {
        let provider = &self.provider;
        let mut matched = false;
        let violation =
            Self::next_candidates(provider, &mut self.remaining, from, position, |edge| {
                let excluded = admission(provider, from, edge, position)?;
                if !exact(&edge.target, target) {
                    return Ok(ControlFlow::Continue(()));
                }
                matched = true;
                // A previously checked concrete state has the same pure invariant value.
                let violation = if let Some(name) = pure(position, Phase::Invariant, |emit| {
                    provider.invariant(&edge.target, emit)
                })? {
                    Some(Violation::Invariant(name))
                } else {
                    pure(position, Phase::ActionProperty, |emit| {
                        provider.action_property(from, edge, emit)
                    })?
                    .map(Violation::ActionProperty)
                };
                checked(position, terminal, excluded, violation)
            })?;
        if !matched {
            return Err(Error::MissingCandidate {
                position,
                phase: Phase::Next,
            });
        }
        Ok(violation)
    }

    fn has_raw_successor(&mut self, from: &ValueFrame, position: usize) -> Result<bool> {
        let candidate =
            Self::next_candidates(&self.provider, &mut self.remaining, from, position, |_| {
                Ok(ControlFlow::Break(()))
            })?;
        Ok(candidate.is_some())
    }

    fn next_candidates<T>(
        provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
        remaining: &mut usize,
        from: &ValueFrame,
        position: usize,
        inspect: impl FnMut(&NextEdge) -> Result<ControlFlow<T>>,
    ) -> Result<Option<T>> {
        scan(
            provider,
            remaining,
            position,
            Phase::Next,
            |emit| provider.next(from, emit),
            |edge: &NextEdge| &edge.target,
            inspect,
        )
    }

    fn stutter(&mut self, state: &ValueFrame, position: usize, native: Native<'_>) -> Result<()> {
        // Exhaust local generation so an undefined Next cannot certify a stutter.
        let provider = &self.provider;
        Self::next_candidates(provider, &mut self.remaining, state, position, |edge| {
            admission(provider, state, edge, position)?;
            Ok(ControlFlow::<()>::Continue(()))
        })?;
        if let Some(subscript) = &self.provider.model().behavior.next.subscript {
            let span = subscript.expression.span;
            let unchanged = Expr {
                span,
                kind: ExprKind::Prefix {
                    operator: Operator {
                        kind: OperatorKind::Unchanged,
                        text: "UNCHANGED",
                        span,
                    },
                    operand: Box::new(subscript.expression.clone()),
                },
            };
            let mut term = subscript.clone();
            term.expression = &unchanged;
            let mut evaluator = Evaluator::new(native);
            let holds = self
                .provider
                .model()
                .test_term(&term, &mut evaluator, state, Some(state));
            if !evaluator.effects().is_empty() {
                return Err(Error::Effect {
                    position,
                    phase: Phase::Next,
                });
            }
            if !holds.map_err(Error::StutterEvaluation)? {
                return Err(Error::StutterRejected);
            }
        }
        Ok(())
    }
}

fn admission(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    from: &ValueFrame,
    edge: &NextEdge,
    position: usize,
) -> Result<Option<Phase>> {
    if !pure(position, Phase::StateConstraint, |emit| {
        provider.state_constraint(&edge.target, emit)
    })? {
        return Ok(Some(Phase::StateConstraint));
    }
    let allowed = pure(position, Phase::ActionConstraint, |emit| {
        provider.action_constraint(from, edge, emit)
    })?;
    Ok((!allowed).then_some(Phase::ActionConstraint))
}

fn checked(
    position: usize,
    terminal: bool,
    excluded: Option<Phase>,
    violation: Option<Violation<String>>,
) -> Result<ControlFlow<Violation<String>>> {
    if let Some(violation) = violation {
        if terminal {
            return Ok(ControlFlow::Break(violation));
        }
        return Err(Error::SafetyViolation {
            position,
            violation,
        });
    }
    if let Some(phase) = excluded {
        return Err(Error::Excluded { position, phase });
    }
    Ok(ControlFlow::Continue(()))
}

fn exact(left: &ValueFrame, right: &ValueFrame) -> bool {
    exact_assignments(left).eq(exact_assignments(right))
}

fn exact_assignments(frame: &ValueFrame) -> impl Iterator<Item = (&String, ValueKey)> {
    frame.iter().map(|(name, value)| (name, value.key()))
}

fn pure<T>(
    position: usize,
    phase: Phase,
    evaluate: impl FnOnce(&mut dyn FnMut(String)) -> ProviderResult<T>,
) -> Result<T> {
    let mut has_effect = false;
    let result = evaluate(&mut |_| has_effect = true);
    if has_effect {
        return Err(Error::Effect { position, phase });
    }
    result.map_err(|error| Error::Provider {
        position,
        phase,
        error,
    })
}

type CandidateCallback<'a, T> = dyn FnMut(Generation<T, String>) -> ControlFlow<()> + 'a;

fn scan<T, R>(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    remaining: &mut usize,
    position: usize,
    phase: Phase,
    generate: impl FnOnce(&mut CandidateCallback<'_, T>) -> ProviderResult<()>,
    frame: impl Fn(&T) -> &ValueFrame,
    mut inspect: impl FnMut(&T) -> Result<ControlFlow<R>>,
) -> Result<Option<R>> {
    let mut inspected = Ok(None);
    let generated = generate(&mut |event| {
        let Generation::Candidate(candidate) = event else {
            inspected = Err(Error::Effect { position, phase });
            return ControlFlow::Break(());
        };
        if *remaining == 0 {
            inspected = Err(Error::CandidateLimit { position, phase });
            return ControlFlow::Break(());
        }
        *remaining -= 1;
        let candidate_result = pure(position, Phase::ValidateState, |emit| {
            provider.validate_state(frame(&candidate), emit)
        })
        .and_then(|()| inspect(&candidate));
        match candidate_result {
            Ok(ControlFlow::Continue(())) => ControlFlow::Continue(()),
            Ok(ControlFlow::Break(value)) => {
                inspected = Ok(Some(value));
                ControlFlow::Break(())
            }
            Err(error) => {
                inspected = Err(error);
                ControlFlow::Break(())
            }
        }
    });
    let result = inspected?;
    generated.map_err(|error| Error::Provider {
        position,
        phase,
        error,
    })?;
    Ok(result)
}

fn temporal(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    walk: Walk<'_>,
    limits: diodor_temporal::Limits,
) -> Result<Vec<(String, bool)>> {
    if walk.path.len() > limits.max_witness_edges {
        return Err(Error::TemporalKernel(
            diodor_temporal::Error::LimitExceeded(diodor_temporal::Resource::WitnessEdges),
        ));
    }
    let end = graph_index(walk.path.len())?;
    let cycle_start = graph_index(walk.entry)?;
    let (graph, loop_entry) = label_path(compiled, walk, limits)?;
    let lasso = Lasso {
        initial: StateId(0),
        loop_entry,
        prefix: (0..cycle_start).map(EdgeId).collect(),
        cycle: (cycle_start..end).map(EdgeId).collect(),
    };
    let specification = Formula::And(compiled.assumptions().to_vec());
    let spec = verify_lasso(&graph, &specification, compiled.fairness(), &lasso, limits)
        .map_err(Error::TemporalKernel)?;
    if !spec.violated_fairness.is_empty() {
        return Err(Error::Unfair(spec.violated_fairness));
    }
    if !spec.property_holds {
        return Err(Error::SpecificationFalse);
    }
    let truth = compiled
        .properties()
        .iter()
        .map(|property| {
            let result = verify_lasso(&graph, &property.formula, &[], &lasso, limits)
                .map_err(Error::TemporalKernel)?;
            Ok((
                property.selection.configured_name.value.clone(),
                result.property_holds,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut failed = truth
        .iter()
        .filter(|(_, holds)| !holds)
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    failed.sort_unstable();
    failed.dedup();
    if failed.len() > 1 {
        return Err(Error::AmbiguousTemporal(failed));
    }
    Ok(truth)
}

fn label_path(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    walk: Walk<'_>,
    limits: diodor_temporal::Limits,
) -> Result<(Graph, StateId)> {
    let (states, positions) = label_states(compiled, walk)?;
    let edges = walk
        .path
        .iter()
        .enumerate()
        .map(|(i, state)| {
            let (to, kind) = walk.edge(i);
            compiled
                .evaluate_edge(
                    EdgeId(graph_index(i)?),
                    positions[i],
                    positions[to],
                    kind,
                    state,
                    &walk.path[to],
                )
                .map_err(|error| Error::EdgeLabel(i, error))
        })
        .collect::<Result<Vec<_>>>()?;
    let graph = Graph::new_with_limits(
        GraphInput {
            // Every position and outgoing edge of this walk is labeled.
            // The graph is used solely for evaluation of this one lasso.
            completeness: Completeness::Complete,
            initial: vec![StateId(0)],
            states,
            edges,
            state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
            edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
            actions: compiled
                .fairness_inputs()
                .iter()
                .map(|input| input.id)
                .collect(),
        },
        limits,
    )
    .map_err(Error::TemporalKernel)?;
    Ok((graph, positions[walk.entry]))
}

fn label_states(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    walk: Walk<'_>,
) -> Result<(Vec<State>, Vec<StateId>)> {
    let mut exact_ids = BTreeMap::new();
    let mut states: Vec<State> = Vec::new();
    let mut positions = Vec::new();
    for (position, frame) in walk.path.iter().enumerate() {
        // Keep the legacy graph's per-position state rows and resource accounting.
        let index = match walk.kinds {
            EdgeKinds::Legacy(_) => position,
            EdgeKinds::Tagged(_) => *exact_ids
                .entry(exact_assignments(frame).collect::<Vec<_>>())
                .or_insert(states.len()),
        };
        let id = StateId(graph_index(index)?);
        let label = compiled
            .evaluate_state(id, frame)
            .map_err(|error| Error::StateLabel(position, error))?;
        if let Some(first) = states.get(index) {
            // Exact keys can share a vertex only when the supplied frames agree
            // under evaluation. Check each occurrence, including its errors.
            if first.atoms != label.atoms || first.enabled != label.enabled {
                return Err(Error::Unsupported("inconsistent labels for an exact state"));
            }
        } else {
            states.push(label);
        }
        positions.push(id);
    }
    Ok((states, positions))
}

fn graph_index(position: usize) -> Result<u64> {
    u64::try_from(position)
        .map_err(|_| Error::TemporalKernel(diodor_temporal::Error::GraphSizeOverflow))
}

#[cfg(test)]
mod tests;
