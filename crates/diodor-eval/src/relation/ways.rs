//! In how many ways a condition can hold.
//!
//! TLC follows each disjunct of a condition, and each witness of `\E`, until
//! every variable has a value. Each makes a successor, and each can fail.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierKind};

use crate::environment::{Binding, Environment, OperatorClosure, Scope, Target};
use crate::operators::Lookup;

/// The ways in which a condition can hold.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Ways {
    /// One, so it can be tested.
    One,
    /// One for each witness of `\E`. Many conditions have at most one.
    Witnesses,
    /// Those of `\/` or `[A]_v`, or not known.
    Disjuncts,
}

/// The parts of a condition to look at before the answer is "not known".
const MAX_PARTS: usize = 5_000;
const MAX_DEPTH: usize = 64;

/// The ways in which a condition can hold, seen through definitions and through
/// the arguments of the operators that it calls.
#[must_use]
pub fn ways<'ast, 'src>(
    condition: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Ways {
    let mut search = Search {
        environment,
        left: MAX_PARTS,
    };
    search.condition(condition, scope, 0)
}

/// Whether one of the arguments of a call is a condition that branches.
pub(crate) fn any_branches<'ast, 'src>(
    arguments: &'ast [Expr<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    arguments
        .iter()
        .any(|argument| ways(argument, environment, scope) != Ways::One)
}

/// The same for an expression that can be a call.
pub(crate) fn has_branching_argument<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    match &expr.kind {
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => {
            any_branches(arguments, environment, scope)
        }
        _ => false,
    }
}

struct Search<'env, 'ast, 'src> {
    environment: &'env Environment<'ast, 'src>,
    left: usize,
}

impl<'ast, 'src> Search<'_, 'ast, 'src> {
    fn condition(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> Ways {
        if depth > MAX_DEPTH || self.left == 0 {
            return Ways::Disjuncts;
        }
        self.left -= 1;
        let depth = depth + 1;
        match &expr.kind {
            ExprKind::Group(inner) | ExprKind::Lambda { body: inner, .. } => {
                self.condition(inner, scope, depth)
            }
            ExprKind::Action { .. }
            | ExprKind::Qualified { .. }
            | ExprKind::Junction {
                kind: OperatorKind::Or,
                ..
            } => Ways::Disjuncts,
            ExprKind::Junction { items, .. } => {
                self.most(items.iter().map(|item| &item.operand), scope, depth)
            }
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                body,
                ..
            } => self.condition(body, scope, depth).max(Ways::Witnesses),
            ExprKind::Binary {
                left,
                operator,
                right,
            } => match operator.kind {
                OperatorKind::Or => Ways::Disjuncts,
                OperatorKind::And => self.most([&**left, right], scope, depth),
                OperatorKind::Implies => self.condition(right, scope, depth),
                _ => self.call(operator.text, [&**left, right], scope, depth),
            },
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => self.most([&**then_branch, else_branch], scope, depth),
            ExprKind::Case { arms, other } => {
                let values = arms.iter().map(|arm| &arm.value).chain(other.as_deref());
                self.most(values, scope, depth)
            }
            ExprKind::Let { definitions, body } => {
                self.condition(body, &scope.with_definitions(definitions), depth)
            }
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                self.call(name, [], scope, depth)
            }
            ExprKind::Call { name, arguments }
            | ExprKind::GlobalCall {
                name, arguments, ..
            } => self.call(name.text, arguments, scope, depth),
            ExprKind::OperatorArgument(operator) => match operator.kind {
                OperatorKind::Or => Ways::Disjuncts,
                _ => self.call(operator.text, [], scope, depth),
            },
            _ => Ways::One,
        }
    }

    fn most(
        &mut self,
        parts: impl IntoIterator<Item = &'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> Ways
    where
        'src: 'ast,
    {
        let mut most = Ways::One;
        for part in parts {
            most = most.max(self.condition(part, scope, depth));
            if most == Ways::Disjuncts {
                break;
            }
        }
        most
    }

    /// The ways of a definition, which can have those of its arguments too.
    fn call(
        &mut self,
        name: &str,
        arguments: impl IntoIterator<Item = &'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> Ways
    where
        'src: 'ast,
    {
        let environment = self.environment;
        let own = match environment.lookup(Some(scope), name) {
            Some(Lookup::Operator(closure)) => self.definition(&closure, depth),
            Some(Lookup::Binding(Binding::Operator(closure))) => self.definition(closure, depth),
            Some(Lookup::Binding(Binding::Expression { expr, scope, .. })) => {
                Some(self.condition(expr, scope, depth))
            }
            Some(Lookup::UnsupportedLocal) => Some(Ways::Disjuncts),
            Some(Lookup::Constant(_) | Lookup::Binding(_)) => None,
            // A parameter, which the call that gives its value looks at.
            None => Some(Ways::One),
        };
        match own {
            Some(own) if own != Ways::Disjuncts => own.max(self.most(arguments, scope, depth)),
            own => own.unwrap_or(Ways::One),
        }
    }

    /// `None` for what TLC evaluates to a value: functions and its own operators.
    fn definition(&mut self, closure: &OperatorClosure<'ast, 'src>, depth: usize) -> Option<Ways> {
        match closure.target {
            Target::Definition { body, .. } => Some(self.condition(body, &closure.scope, depth)),
            Target::Function { .. } | Target::Builtin(_) => None,
        }
    }
}
