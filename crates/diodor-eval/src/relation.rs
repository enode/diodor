//! Ordered construction of initial and successor states from resolved TLA+ expressions.

pub(crate) mod compiled;
pub(crate) mod compiled_fast;
pub(crate) mod direct_cache;
mod enumeration;
mod eval;
mod hoist;
pub(crate) mod solve;
mod ways;

use std::fmt;
use std::ops::ControlFlow;
use std::time::Instant;

use diodor_syntax::{Expr, Position, Span};
use diodor_values::Native;

use crate::ValueFrame;
use crate::environment::{Scope, Target};
use crate::error::Result as EvalResult;
use crate::{
    Argument, Context, Environment, ErrorKind, EvalError, Evaluator, OperatorClosure, View, arity,
};

pub use compiled::CompiledNext;
pub use eval::AngleWitness;
use solve::{Mode, Solver};
pub use ways::{Ways, ways};

/// A resolved relation entry point. Names refer to module operator bindings.
/// Expression and closure entry points take an enclosing action label.
#[derive(Clone, Copy, Debug)]
pub enum Invocation<'call, 'ast, 'src> {
    /// Resolve a module operator by name.
    Named(&'src str),
    /// Invoke a supplied operator and its concrete arguments.
    Closure {
        /// Label used for the enclosing action.
        name: &'src str,
        /// Resolved operator with its lexical scope.
        operator: &'call OperatorClosure<'ast, 'src>,
        /// Arguments in formal parameter order.
        arguments: &'call [Argument<'ast, 'src>],
    },
    /// Evaluate a source expression directly.
    Expression {
        /// Label used for the enclosing action.
        name: &'src str,
        /// Expression to interpret as a relation.
        expression: &'ast Expr<'src>,
    },
}

/// Relation operation that produced an event or failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Constructing initial states.
    Init,
    /// Constructing successors.
    Next,
    /// Probing for an enabled successor.
    Enabled,
    /// Matching a frozen state or state pair.
    Match,
}

/// Source identity of a raw action. The ordinal distinguishes action instances
/// reached by splitting the outer Next expression, even at the same location.
/// It is local to a generation call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Action<'src> {
    /// Label assigned to the action instance.
    pub name: &'src str,
    /// Enclosing operator of the span. A parameterized action that falls
    /// back to its call site can have a different name and enclosing operator.
    pub enclosing: &'src str,
    /// Source location attributed to the action.
    pub span: Span,
    /// Action instance number within this invocation.
    pub ordinal: usize,
}

/// An evaluation error with its relation phase and action attribution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Failure<'src> {
    /// Operation during which evaluation failed.
    pub phase: Phase,
    /// Action active when evaluation failed.
    pub action: Action<'src>,
    /// Typed cause and source location of the error.
    pub error: Box<EvalError>,
}

impl fmt::Display for Failure<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} {}: {}", self.phase, self.action.name, self.error)
    }
}

impl std::error::Error for Failure<'_> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.error.as_ref())
    }
}

/// A raw state produced by relation enumeration.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'state, 'src> {
    /// Operation that produced this state.
    pub phase: Phase,
    /// Assignments made so far, including any supplied seed assignments.
    pub state: &'state ValueFrame,
    /// Whether every declared state variable has an assignment.
    pub complete: bool,
    /// Action instance that produced the candidate.
    pub action: Action<'src>,
}

/// Observable output produced while exploring a relation branch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Effect<'event> {
    /// Formatted output emitted by a print operation.
    Output(&'event str),
    /// A proposed assignment conflicts with an `UNCHANGED` condition.
    UnchangedConflict {
        /// Variable with the conflicting assignment.
        variable: &'event str,
        /// Location attributed to the `UNCHANGED` condition.
        span: Span,
    },
}

impl fmt::Display for Effect<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Output(text) => f.write_str(text),
            Self::UnchangedConflict { variable, .. } => write!(
                f,
                "Warning: The variable {variable} was changed while it is specified as UNCHANGED at"
            ),
        }
    }
}

/// Effects are buffered by scalar evaluation and delivered in execution order,
/// including effects from rejected branches and before evaluation failures.
/// The caller controls where and whether to publish them.
#[derive(Clone, Copy, Debug)]
pub enum Event<'event, 'src> {
    /// A raw state reached by the relation.
    Candidate(Candidate<'event, 'src>),
    /// An output or warning produced during evaluation.
    Effect(Effect<'event>),
}

/// Event emitted by [`Relation::next_compiled_delta`].
#[derive(Debug)]
pub enum DirectEvent<'event, 'src> {
    /// Beginning of a pure shared-guard action family whose outputs depend only
    /// on `key_slots`. Setting `*skip = true` skips the entire family.
    GroupBegin {
        /// Stable compiled group identifier.
        group_id: u64,
        /// State slots determining all target states of the family.
        key_slots: &'event [usize],
        /// State slots overwritten by every action in the family and not read.
        excluded_slots: &'event [usize],
        /// Inclusive minimum action ordinal in the family.
        min_ordinal: usize,
        /// Exclusive maximum action ordinal in the family.
        max_ordinal: usize,
        /// Caller may set to `true` to skip evaluating the family.
        skip: &'event mut bool,
    },
    /// Normal completion of a pure shared-guard action family.
    GroupEnd {
        /// Stable compiled group identifier.
        group_id: u64,
        /// State slots determining all target states of the family.
        key_slots: &'event [usize],
        /// State slots overwritten by every action in the family and not read.
        excluded_slots: &'event [usize],
    },
    /// Straight-line `Direct` successor as `(slot, new_value)` updates against
    /// `context.current`, before allocating a new `ValueFrame`.
    Delta {
        /// Distinct slot assignments produced by the action.
        updates: &'event [(usize, diodor_values::Value)],
        /// Pre-resolved action metadata.
        action: Action<'src>,
    },
    /// General candidate from a non-Direct action.
    Candidate(Candidate<'event, 'src>),
    /// Output or warning effect.
    Effect(Effect<'event>),
}

/// Settings for constructing and matching states in native order.
#[derive(Debug)]
pub struct Relation<'order> {
    native: Native<'order>,
    work_limit: Option<usize>,
    deadline: Option<Instant>,
}

impl<'order> Relation<'order> {
    /// Create a relation interpreter with the supplied ordering and default limits.
    #[must_use]
    pub const fn new(native: Native<'order>) -> Self {
        Self {
            native,
            work_limit: None,
            deadline: None,
        }
    }

    /// Work allowance shared by construction and scalar evaluation per call.
    /// The stack guard is independent of this limit.
    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: usize) -> Self {
        self.work_limit = Some(work_limit);
        self
    }

    /// Apply the caller's absolute source deadline to each invocation, including
    /// scalar evaluation. The interpreter checks it cooperatively during work.
    /// A deadline replaces the default work allowance. Set an explicit work
    /// limit as well to enforce both.
    #[must_use]
    pub const fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    fn evaluator(&self) -> Evaluator<'order> {
        let work_limit = self.work_limit.unwrap_or_else(|| {
            if self.deadline.is_some() {
                usize::MAX
            } else {
                crate::DEFAULT_WORK
            }
        });
        let mut evaluator = Evaluator::new(self.native).with_work_limit(work_limit);
        evaluator.deadline = self.deadline;
        evaluator
    }

    /// Extend the partial current state in the context with each raw Init
    /// candidate. The callback sees duplicates and incomplete states.
    ///
    /// # Errors
    ///
    /// Returns a failure for an invalid entry point or for an evaluation
    /// error during construction, including an exhausted limit.
    pub fn init<'ast, 'src, B>(
        &self,
        invocation: Invocation<'_, 'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mut callback: impl FnMut(Event<'_, 'src>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        Solver::generate(self, invocation, context, Mode::Init, &mut callback)
    }

    /// Given a complete current state and a partial proposed state, extend the
    /// proposal with each raw Next candidate. Missing slots stay absent unless
    /// assigned by the relation. Break stops enumeration immediately.
    ///
    /// # Errors
    ///
    /// Returns a failure for an invalid entry point, an incomplete current
    /// state, a missing proposal, or an evaluation error during construction.
    pub fn next<'ast, 'src, B>(
        &self,
        invocation: Invocation<'_, 'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mut callback: impl FnMut(Event<'_, 'src>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        Solver::generate(self, invocation, context, Mode::Next, &mut callback)
    }

    /// Execute a precompiled [`CompiledNext`] action table in exact native order.
    ///
    /// # Errors
    ///
    /// Returns a failure for an incomplete current state, missing proposal, or
    /// evaluation error during guard or action construction.
    pub fn next_compiled<'ast, 'src, B>(
        &self,
        compiled: &CompiledNext<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mut callback: impl FnMut(Event<'_, 'src>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        Solver::generate_compiled(self, compiled, context, &mut callback)
    }

    /// Execute a precompiled [`CompiledNext`] table, emitting straight-line
    /// `Direct` actions as sparse `(slot, value)` deltas before frame allocation.
    ///
    /// # Errors
    ///
    /// Returns a failure for an incomplete current state, missing proposal, or
    /// evaluation error during guard or action construction.
    pub fn next_compiled_delta<'ast, 'src, B>(
        &self,
        compiled: &CompiledNext<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mut callback: impl FnMut(DirectEvent<'_, 'src>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        Solver::generate_compiled_delta(self, compiled, context, false, &mut callback)
    }

    /// Like [`Self::next_compiled_delta`], when the caller has already verified
    /// that `context.current` is complete for `context.environment`.
    ///
    /// # Errors
    ///
    /// Returns an evaluation failure with phase [`Phase::Next`] if evaluation
    /// fails.
    pub fn next_compiled_delta_complete<'ast, 'src, B>(
        &self,
        compiled: &CompiledNext<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mut callback: impl FnMut(DirectEvent<'_, 'src>) -> ControlFlow<B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        debug_assert!(
            context.current().is_complete_for(context.environment),
            "next_compiled_delta_complete requires a complete parent frame"
        );
        Solver::generate_compiled_delta(self, compiled, context, true, &mut callback)
    }

    /// Test a single straight-line compiled fairness action `<<A>>_v` for a
    /// unique nonstuttering witness without invoking `Solver::search`.
    ///
    /// # Errors
    ///
    /// Returns an evaluation error if guard, assignment, or subscript
    /// evaluation fails.
    pub fn speculate_direct_witness<'ast, 'src>(
        &self,
        compiled: &CompiledNext<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
    ) -> crate::Result<AngleWitness> {
        Solver::speculate_direct_witness(self, compiled, subscript, subscript_all_vars, context)
    }

    /// Test for a witness from the current state, before search constraints
    /// and independently of the configured Next. If the invocation is an
    /// angle action, its subscript must change. Effects stay speculative.
    ///
    /// # Errors
    ///
    /// Returns a failure if the entry point or current state is invalid, or
    /// evaluation fails before finding a witness or exhausting the alternatives.
    pub fn enabled<'ast, 'src>(
        &self,
        invocation: Invocation<'_, 'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool, Failure<'src>> {
        Solver::generate(self, invocation, context, Mode::Enabled, &mut |_| {
            ControlFlow::Break(())
        })
        .map(|result| result.is_break())
    }

    /// Evaluate a predicate on a frozen state or state pair. Square actions
    /// also match unchanged subscripts. Angle actions require a changed
    /// subscript. Effects stay speculative.
    ///
    /// # Errors
    ///
    /// Returns a failure if the entry point or a supplied state is invalid,
    /// or if the predicate fails to evaluate to a Boolean within the limits.
    pub fn matches<'ast, 'src>(
        &self,
        invocation: Invocation<'_, 'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool, Failure<'src>> {
        let (action, result) = invocation.prepare(context.environment);
        let result = (|| {
            let (expression, scope) = result?;
            check_frame(context.environment, context.current(), action.span, false)?;
            if let Some(next) = context.next {
                check_frame(context.environment, next, action.span, true)?;
            }
            let mut evaluator = self.evaluator();
            evaluator.check_deadline(action.span)?;
            let mut run = evaluator.run(context);
            run.relation_context = true;
            run.boolean(expression, View::default().in_scope(&scope))
        })();
        result.map_err(|error| Failure {
            phase: Phase::Match,
            action,
            error: Box::new(error),
        })
    }
}

impl<'ast, 'src> Invocation<'_, 'ast, 'src> {
    fn prepare(
        self,
        environment: &Environment<'ast, 'src>,
    ) -> (
        Action<'src>,
        EvalResult<(&'ast Expr<'src>, Scope<'ast, 'src>)>,
    ) {
        let (name, operator, arguments) = match self {
            Self::Named(name) => (
                name,
                environment
                    .globals
                    .get(name)
                    .filter(|binding| binding.constant.is_none())
                    .and_then(|binding| binding.operator.as_ref()),
                &[][..],
            ),
            Self::Closure {
                name,
                operator,
                arguments,
            } => (name, Some(operator), arguments),
            Self::Expression { name, expression } => {
                return (
                    Action {
                        name,
                        enclosing: name,
                        span: expression.span,
                        ordinal: 0,
                    },
                    Ok((expression, Scope::default())),
                );
            }
        };
        let origin = Position {
            offset: 0,
            line: 1,
            column: 1,
        };
        let mut action = Action {
            name,
            enclosing: name,
            span: Span {
                start: origin,
                end: origin,
            },
            ordinal: 0,
        };
        let result = (|| {
            let operator = operator
                .ok_or_else(|| EvalError::new(action.span, ErrorKind::UnknownName(name.into())))?;
            let Target::Definition { parameters, body } = operator.target else {
                return Err(EvalError::new(
                    action.span,
                    ErrorKind::Unsupported("builtin relation entry point"),
                ));
            };
            action.span = body.span;
            arity(operator.arity(), arguments.len(), body.span)?;
            Ok((
                body,
                operator.value_scope(parameters, arguments, body.span)?,
            ))
        })();
        (action, result)
    }
}

pub(crate) fn check_frame(
    environment: &Environment<'_, '_>,
    state: &ValueFrame,
    span: Span,
    primed: bool,
) -> EvalResult<()> {
    if let Some(name) = environment.variables.first_missing(state) {
        return Err(EvalError::new(
            span,
            ErrorKind::MissingStateValue {
                name: name.clone(),
                primed,
            },
        ));
    }
    Ok(())
}
