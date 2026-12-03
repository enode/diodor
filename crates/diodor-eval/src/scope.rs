use diodor_syntax::{ActionKind, Expr, Span};

use crate::{
    Context, Evaluator, LexicalScope, View, arity,
    environment::{Binding, Target},
    error::Result,
    operators::Lookup,
    relation::check_frame,
};

/// An expression separated from its enclosing operator or lexical binder.
#[derive(Clone, Debug)]
pub struct ScopedExpression<'ast, 'src> {
    /// Source expression to evaluate.
    pub expression: &'ast Expr<'src>,
    /// Lexical bindings that were visible at that expression.
    pub scope: LexicalScope<'ast, 'src>,
}

impl Evaluator<'_> {
    /// Enter a source operator body or a lazy value actual without evaluating
    /// it. Scope lookup and argument binding are the same as for scalar calls.
    ///
    /// # Errors
    ///
    /// Returns an error if a resolved body cannot bind the supplied arguments.
    pub fn expand_call<'ast, 'src>(
        &mut self,
        name: &str,
        arguments: &'ast [Expr<'src>],
        span: Span,
        context: Context<'_, 'ast, 'src>,
        scope: &LexicalScope<'ast, 'src>,
    ) -> Result<Option<ScopedExpression<'ast, 'src>>> {
        let closure = match context.environment.lookup(Some(scope), name) {
            Some(Lookup::Binding(Binding::Expression { expr, scope, .. })) => {
                arity(0, arguments.len(), span)?;
                return Ok(Some(ScopedExpression {
                    expression: expr,
                    scope: scope.clone(),
                }));
            }
            Some(Lookup::Binding(Binding::Operator(closure))) => closure.clone(),
            Some(Lookup::Operator(closure)) => closure.into_owned(),
            _ => return Ok(None),
        };
        let Target::Definition { body, .. } = closure.target else {
            return Ok(None);
        };
        let scope = self
            .run(context)
            .capture_application(scope, &closure, arguments, span)?;
        Ok(Some(ScopedExpression {
            expression: body,
            scope,
        }))
    }

    /// Enter a resolved source body with its lazy caller arguments.
    ///
    /// # Errors
    ///
    /// Returns an error if the closure has no definition body or the arguments
    /// cannot be bound to its formals.
    pub fn capture_application<'ast, 'src>(
        &mut self,
        scope: &LexicalScope<'ast, 'src>,
        closure: &crate::OperatorClosure<'ast, 'src>,
        arguments: &'ast [Expr<'src>],
        context: Context<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<LexicalScope<'ast, 'src>> {
        self.run(context)
            .capture_application(scope, closure, arguments, span)
    }

    /// Evaluate a factored predicate against complete concrete frames.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete frame or a failed Boolean evaluation.
    pub fn scoped_predicate<'ast, 'src>(
        &mut self,
        term: &ScopedExpression<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool> {
        check_frame(
            context.environment,
            context.current(),
            term.expression.span,
            false,
        )?;
        if let Some(next) = context.next {
            check_frame(context.environment, next, term.expression.span, true)?;
        }
        if let Some(fast) = try_fast_scoped_membership(term, context, self.native) {
            return Ok(fast);
        }
        let mut run = self.run(context);
        run.cache_policy = crate::CachePolicy::LocalsAndActuals;
        run.boolean(term.expression, View::default().in_scope(&term.scope))
    }

    /// Test taking on a concrete pair using the same rule as `<<A>>_v`.
    /// The action and subscript originate at the same lexical occurrence.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing next state, an incomplete frame, or a
    /// failure evaluating the action or comparing the subscript.
    pub fn scoped_angle_taken<'ast, 'src>(
        &mut self,
        action: &ScopedExpression<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool> {
        let span = action.expression.span;
        check_frame(context.environment, context.current(), span, false)?;
        let next = context
            .next
            .ok_or_else(|| crate::EvalError::new(span, crate::ErrorKind::MissingNextState))?;
        check_frame(context.environment, next, span, true)?;
        self.run(context).subscripted_action(
            ActionKind::Angle,
            action.expression,
            subscript,
            View::default().in_scope(&action.scope),
        )
    }
}

impl<'ast, 'src> crate::Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn capture_application(
        &self,
        scope: &LexicalScope<'ast, 'src>,
        closure: &crate::OperatorClosure<'ast, 'src>,
        arguments: &'ast [Expr<'src>],
        span: Span,
    ) -> Result<LexicalScope<'ast, 'src>> {
        let Target::Definition { parameters, .. } = closure.target else {
            return Err(crate::EvalError::new(
                span,
                crate::ErrorKind::ExpectedOperator,
            ));
        };
        arity(closure.arity(), arguments.len(), span)?;
        self.application_scope(
            closure,
            parameters,
            arguments,
            View::default().in_scope(scope),
        )
    }
}

fn try_fast_scoped_membership(
    term: &ScopedExpression<'_, '_>,
    context: Context<'_, '_, '_>,
    native: diodor_values::Native<'_>,
) -> Option<bool> {
    let mut expr = term.expression;
    while let diodor_syntax::ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    let diodor_syntax::ExprKind::Binary {
        left,
        operator,
        right,
    } = &expr.kind
    else {
        return None;
    };
    let negate = match operator.kind {
        diodor_syntax::OperatorKind::In => false,
        diodor_syntax::OperatorKind::NotIn => true,
        _ => return None,
    };
    let mut lhs = left.as_ref();
    while let diodor_syntax::ExprKind::Group(inner) = &lhs.kind {
        lhs = inner;
    }
    let mut rhs = right.as_ref();
    while let diodor_syntax::ExprKind::Group(inner) = &rhs.kind {
        rhs = inner;
    }
    let diodor_syntax::ExprKind::Identifier(name) = lhs.kind else {
        return None;
    };
    let diodor_syntax::ExprKind::StateRead { slot, .. } = rhs.kind else {
        return None;
    };
    let Some(Lookup::Binding(Binding::Value(elem))) = term.scope.lookup(name) else {
        return None;
    };
    let set = context.current().compact_slots()?.get(slot)?.as_ref()?;
    let contains = native.contains(set, elem).ok()?;
    Some(if negate { !contains } else { contains })
}
