mod compiled_run;
pub(crate) mod delta;
mod delta_exists;
mod direct_exec;
pub(crate) mod guard_masks;
mod solver;
mod solver_ops;
mod speculate;
pub(crate) mod vm_bridge;

use std::ops::ControlFlow;
use std::rc::Rc;

use diodor_syntax::{Bound, Expr, JunctionItem, OperatorKind};

use super::enumeration::Pattern;
use super::{Action, Event, Failure, Invocation, Phase, Relation};
use crate::compounds::{ProductCursor, SetCursor};
use crate::environment::Scope;
use crate::{BindingCache, CachePolicy, Context, ErrorKind, EvalError, Evaluator, ValueFrame};

use self::delta::run_compiled_delta_loop;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Init,
    Next,
    Enabled,
    Predicate,
}

impl Mode {
    fn cache_policy(self) -> CachePolicy {
        if self == Self::Init {
            CachePolicy::Disabled
        } else {
            CachePolicy::LocalsAndActuals
        }
    }

    const fn phase(self) -> Phase {
        match self {
            Self::Init => Phase::Init,
            Self::Next => Phase::Next,
            Self::Enabled => Phase::Enabled,
            Self::Predicate => Phase::Match,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Goal<'ast, 'src> {
    Expression(&'ast Expr<'src>),
    Angle {
        action: &'ast Expr<'src>,
        subscript: &'ast Expr<'src>,
    },
    Junction(&'ast [JunctionItem<'src>], OperatorKind),
    Unchanged(&'ast Expr<'src>),
    Changed(&'ast Expr<'src>),
    Exists {
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        primed: bool,
    },
    SingleExists {
        var: &'src str,
        domain: &'ast Expr<'src>,
        span: diodor_syntax::Span,
        body: &'ast Expr<'src>,
    },
    Predicate(&'ast Expr<'src>, bool),
}

#[derive(Clone)]
pub(super) struct Site<'ast, 'src> {
    pub(super) scope: Scope<'ast, 'src>,
    pub(super) depth: usize,
    // The name inherited while splitting the outer Next into action instances.
    discover: Option<&'src str>,
    enclosing: &'src str,
}

struct Peeled<'ast, 'src> {
    expr: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    primed: bool,
    depth: usize,
    slot: Option<usize>,
}

impl Site<'_, '_> {
    fn nested(&self) -> Self {
        Self {
            depth: self.depth + 1,
            ..self.clone()
        }
    }
}

struct Pending<'ast, 'src> {
    goal: Goal<'ast, 'src>,
    site: Site<'ast, 'src>,
    rest: Option<Rc<Self>>,
}

impl Drop for Pending<'_, '_> {
    fn drop(&mut self) {
        // A callback can stop at the left edge of a long infix chain.
        // Release any unshared continuation without recursive Rc teardown.
        let mut rest = self.rest.take();
        while let Some(node) = rest.and_then(Rc::into_inner) {
            let mut node = node;
            rest = node.rest.take();
        }
    }
}

#[derive(Clone)]
struct Walk<'ast, 'src> {
    state: ValueFrame,
    head: Option<(Goal<'ast, 'src>, Site<'ast, 'src>)>,
    tail: Option<Rc<Pending<'ast, 'src>>>,
}

impl<'ast, 'src> Walk<'ast, 'src> {
    fn push(&mut self, goal: Goal<'ast, 'src>, site: Site<'ast, 'src>) {
        if let Some((prev_goal, prev_site)) = self.head.replace((goal, site)) {
            self.tail = Some(Rc::new(Pending {
                goal: prev_goal,
                site: prev_site,
                rest: self.tail.take(),
            }));
        }
    }

    fn pop(&mut self) -> Option<(Goal<'ast, 'src>, Site<'ast, 'src>)> {
        if let Some(next) = self.head.take() {
            return Some(next);
        }
        let step = self.tail.take()?;
        self.tail = step.rest.clone();
        Some((step.goal, step.site.clone()))
    }
}

struct ProductAlternatives<'ast, 'src> {
    product: ProductCursor<'ast, 'src>,
    patterns: Vec<Pattern<'ast, 'src>>,
    body: Goal<'ast, 'src>,
    site: Site<'ast, 'src>,
}

enum Alternatives<'ast, 'src> {
    Goal(Goal<'ast, 'src>, Site<'ast, 'src>),
    Bind {
        name: &'src str,
        members: SetCursor<'ast, 'src>,
        site: Site<'ast, 'src>,
    },
    SingleBind {
        name: &'src str,
        members: SetCursor<'ast, 'src>,
        body: Goal<'ast, 'src>,
        site: Site<'ast, 'src>,
    },
    Product(Box<ProductAlternatives<'ast, 'src>>),
    StagedExists(Box<super::hoist::StagedExistsState<'ast, 'src>>),
}

struct Choice<'ast, 'src> {
    walk: Walk<'ast, 'src>,
    alternatives: Alternatives<'ast, 'src>,
}

enum Halt<B> {
    Break(B),
    Error(EvalError),
}

impl<B> From<EvalError> for Halt<B> {
    fn from(error: EvalError) -> Self {
        Self::Error(error)
    }
}

type SearchResult<B> = Result<(), Halt<B>>;
type Callback<'cb, 'src, B> = dyn FnMut(Event<'_, 'src>) -> ControlFlow<B> + 'cb;

pub(super) struct Solver<'eval, 'order, 'frame, 'ast, 'src, B> {
    evaluator: &'eval mut Evaluator<'order>,
    context: Context<'frame, 'ast, 'src>,
    remaining: usize,
    mode: Mode,
    action: Action<'src>,
    next_ordinal: usize,
    choices: Vec<Choice<'ast, 'src>>,
    binding_cache: BindingCache<'ast, 'src>,
    stream_effects: bool,
    cache_policy: CachePolicy,
    /// Whether an `UNCHANGED` behind the goal was applied before it.
    assigns_later: bool,
    callback: &'eval mut Callback<'eval, 'src, B>,
}

impl<'ast, 'src, B> Solver<'_, '_, '_, 'ast, 'src, B> {
    pub(super) fn generate(
        relation: &Relation<'_>,
        invocation: Invocation<'_, 'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        mode: Mode,
        callback: &mut Callback<'_, 'src, B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        let (action, prepared) = invocation.prepare(context.environment);
        let mut evaluator = relation.evaluator();
        let mut solver = Solver {
            remaining: evaluator.work_limit,
            evaluator: &mut evaluator,
            context,
            mode,
            action,
            next_ordinal: 0,
            choices: Vec::with_capacity(4),
            binding_cache: BindingCache::default(),
            stream_effects: mode != Mode::Enabled,
            cache_policy: mode.cache_policy(),
            assigns_later: false,
            callback,
        };
        let result = (|| {
            let (expression, scope) = prepared?;
            solver.evaluator.check_deadline(action.span)?;
            let state = match mode {
                Mode::Init => context.current().in_schema(&context.environment.variables),
                Mode::Next | Mode::Enabled => {
                    super::check_frame(context.environment, context.current(), action.span, false)?;
                    if mode == Mode::Next {
                        context
                            .next
                            .ok_or_else(|| {
                                EvalError::new(action.span, ErrorKind::MissingNextState)
                            })?
                            .in_schema(&context.environment.variables)
                    } else {
                        ValueFrame::new().in_schema(&context.environment.variables)
                    }
                }
                Mode::Predicate => {
                    return Err(EvalError::new(
                        action.span,
                        ErrorKind::Unsupported("constructive predicate generation"),
                    )
                    .into());
                }
            };
            let site = Site {
                scope,
                depth: 0,
                discover: (mode == Mode::Next).then_some(action.name),
                enclosing: action.enclosing,
            };
            solver.search(Goal::Expression(expression), site, state)
        })();
        match result {
            Ok(()) => Ok(ControlFlow::Continue(())),
            Err(Halt::Break(value)) => Ok(ControlFlow::Break(value)),
            Err(Halt::Error(error)) => Err(Failure {
                phase: mode.phase(),
                action: solver.action,
                error: Box::new(error),
            }),
        }
    }

    pub(super) fn generate_compiled_delta(
        relation: &Relation<'_>,
        compiled: &super::CompiledNext<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        skip_frame_check: bool,
        delta_callback: &mut (dyn FnMut(super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        let mut delta_state = delta::LazyDeltaState::new(relation);
        let mut current_action = compiled.actions[0].action;
        let result = run_compiled_delta_loop(
            &mut delta_state,
            &mut current_action,
            compiled,
            context,
            skip_frame_check,
            delta_callback,
        );
        match result {
            Ok(()) => Ok(ControlFlow::Continue(())),
            Err(Halt::Break(value)) => Ok(ControlFlow::Break(value)),
            Err(Halt::Error(error)) => Err(Failure {
                phase: Phase::Next,
                action: current_action,
                error: Box::new(error),
            }),
        }
    }

    pub(super) fn generate_compiled(
        relation: &Relation<'_>,
        compiled: &super::CompiledNext<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        callback: &mut Callback<'_, 'src, B>,
    ) -> Result<ControlFlow<B>, Failure<'src>> {
        let mut evaluator = relation.evaluator();
        let first_action = compiled.actions[0].action;
        let mut solver = Solver {
            remaining: evaluator.work_limit,
            evaluator: &mut evaluator,
            context,
            mode: Mode::Next,
            action: first_action,
            next_ordinal: 0,
            choices: Vec::with_capacity(4),
            binding_cache: BindingCache::default(),
            stream_effects: true,
            cache_policy: CachePolicy::LocalsAndActuals,
            assigns_later: false,
            callback,
        };
        let result = solver.run_compiled_actions(compiled);
        match result {
            Ok(()) => Ok(ControlFlow::Continue(())),
            Err(Halt::Break(value)) => Ok(ControlFlow::Break(value)),
            Err(Halt::Error(error)) => Err(Failure {
                phase: Phase::Next,
                action: solver.action,
                error: Box::new(error),
            }),
        }
    }
}
