//! Simultaneous binding of operator arguments when a call is inlined.
//!
//! TLA+ binds all parameters at once, in the caller's scope. Inlined calls bind
//! them one `LET` at a time, so an argument that names an earlier parameter
//! would read the parameter instead of the caller's binding.

use diodor_eval::Parameter;
use diodor_syntax::{
    ExceptSelector, Expr, ExprKind, LocalDefinitionKind, QuantifierBindings, Span,
};
use diodor_values::Value;

use super::rewrite::{
    LexicalEntry, RewriteError, RewriteResult, Rewriter, make_let_single, strip_groups,
};

enum Argument<'a> {
    Const(Value),
    /// The caller's binding of the same name, which stays visible.
    Passed,
    Bound(Expr<'a>),
}

/// `LET` bindings around an inlined operator body, outermost first.
#[derive(Default)]
pub(super) struct CallBindings<'a> {
    lets: Vec<(&'a str, Expr<'a>)>,
    temp_keys: usize,
}

impl<'a> CallBindings<'a> {
    pub(super) fn wrap(self, body: Expr<'a>, span: Span) -> Expr<'a> {
        self.lets
            .into_iter()
            .rev()
            .fold(body, |body, (name, value)| {
                make_let_single(name, value, body, span)
            })
    }

    pub(super) fn wrap_if_mentioned(&self, body: Expr<'a>) -> Expr<'a> {
        if !self.lets.iter().any(|(name, _)| may_mention(&body, name)) {
            return body;
        }
        let span = body.span;
        self.lets.iter().rev().fold(body, |body, (name, value)| {
            make_let_single(name, value.clone(), body, span)
        })
    }
}

impl<'a, 'm, 'p> Rewriter<'a, 'm, 'p>
where
    'm: 'a,
    'p: 'a,
{
    /// Push `params` onto `locals`, bound to `arguments` as the caller sees them.
    /// The caller truncates `locals` and calls [`Self::release_call_arguments`].
    pub(super) fn bind_call_arguments(
        &mut self,
        params: &'m [Parameter<'p>],
        arguments: &'m [Expr<'p>],
    ) -> RewriteResult<CallBindings<'a>> {
        let mut resolved = Vec::with_capacity(params.len());
        for (param, argument) in params.iter().zip(arguments) {
            let Parameter::Value(name) = *param else {
                return Err(RewriteError::Abort);
            };
            resolved.push((name, self.resolve_argument(name, argument)?));
        }
        let mut lets: Vec<(&'a str, Expr<'a>)> = Vec::new();
        for (name, argument) in resolved {
            let entry = match argument {
                Argument::Const(value) => LexicalEntry::Const(value),
                Argument::Passed => LexicalEntry::Dynamic,
                Argument::Bound(value) => {
                    lets.push((name, value));
                    LexicalEntry::Dynamic
                }
            };
            self.locals.push((name, entry));
        }
        let captures = lets.iter().enumerate().any(|(index, (_, value))| {
            lets[..index]
                .iter()
                .any(|(earlier, _)| may_mention(value, earlier))
        });
        if !captures {
            return Ok(CallBindings { lets, temp_keys: 0 });
        }
        let temp_keys = lets.len();
        let mut bindings = Vec::with_capacity(temp_keys * 2);
        let mut parameters = Vec::with_capacity(temp_keys);
        for (name, value) in lets {
            let temp = self.alloc_temp_key()?;
            let read = Expr {
                kind: ExprKind::Identifier(temp),
                span: value.span,
            };
            bindings.push((temp, value));
            parameters.push((name, read));
        }
        bindings.append(&mut parameters);
        Ok(CallBindings {
            lets: bindings,
            temp_keys,
        })
    }

    pub(super) const fn release_call_arguments(&mut self, bindings: &CallBindings<'a>) {
        self.temp_key_depth -= bindings.temp_keys;
    }

    fn resolve_argument(
        &mut self,
        name: &'p str,
        argument: &'m Expr<'p>,
    ) -> RewriteResult<Argument<'a>> {
        if let Some(value) = self.eval_const_orig(argument) {
            return Ok(Argument::Const(value));
        }
        if matches!(strip_groups(argument).kind, ExprKind::Identifier(passed) if passed == name)
            && matches!(self.lookup_local(name), Some(LexicalEntry::Dynamic))
        {
            return Ok(Argument::Passed);
        }
        self.rewrite_expr(argument).map(Argument::Bound)
    }
}

/// Whether `expr` may refer to `name`. Unlisted forms count as mentioning it.
pub(in crate::provider) fn may_mention(expr: &Expr<'_>, name: &str) -> bool {
    let named = match &expr.kind {
        ExprKind::Identifier(read)
        | ExprKind::StateRead { name: read, .. }
        | ExprKind::GlobalRead { name: read, .. } => *read == name,
        ExprKind::Call { name: callee, .. } | ExprKind::GlobalCall { name: callee, .. } => {
            callee.text == name
        }
        _ => false,
    };
    named || any_child(expr, &mut |child| may_mention(child, name))
}

/// Whether `expr` may read the `@` of an enclosing `EXCEPT`.
pub(super) fn reads_at(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::At => true,
        // Each replacement has its own `@`.
        ExprKind::Except { target, updates } => {
            reads_at(target)
                || updates.iter().flat_map(|update| &update.selectors).any(
                    |selector| match selector {
                        ExceptSelector::Field { .. } => false,
                        ExceptSelector::Index { arguments, .. } => arguments.iter().any(reads_at),
                    },
                )
        }
        _ => any_child(expr, &mut reads_at),
    }
}

/// Whether `test` holds for a direct child. Unlisted forms count as holding.
fn any_child<'e, 'src>(expr: &'e Expr<'src>, test: &mut dyn FnMut(&'e Expr<'src>) -> bool) -> bool {
    match &expr.kind {
        ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::At => false,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => test(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => test(left) || test(right),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => test(condition) || test(then_branch) || test(else_branch),
        ExprKind::Case { arms, other } => {
            arms.iter()
                .any(|arm| test(&arm.condition) || test(&arm.value))
                || other.as_deref().is_some_and(test)
        }
        ExprKind::Call { arguments, .. }
        | ExprKind::GlobalCall { arguments, .. }
        | ExprKind::Tuple(arguments)
        | ExprKind::Set(arguments)
        | ExprKind::CartesianProduct {
            factors: arguments, ..
        } => arguments.iter().any(test),
        ExprKind::Index { target, arguments } => test(target) || arguments.iter().any(test),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
            fields.iter().any(|field| test(&field.value))
        }
        ExprKind::Junction { items, .. } => items.iter().any(|item| test(&item.operand)),
        ExprKind::SetFilter { bound, predicate } => test(&bound.domain) || test(predicate),
        ExprKind::SetMap { element, bounds }
        | ExprKind::Function {
            bounds,
            body: element,
        }
        | ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body: element,
            ..
        } => bounds.iter().any(|bound| test(&bound.domain)) || test(element),
        ExprKind::Choose {
            domain, predicate, ..
        } => domain.as_deref().is_some_and(&mut *test) || test(predicate),
        ExprKind::Let { definitions, body } => {
            definitions.iter().any(|definition| match &definition.kind {
                LocalDefinitionKind::Operator { body, .. } => test(body),
                _ => true,
            }) || test(body)
        }
        _ => true,
    }
}
