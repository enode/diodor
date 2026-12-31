use std::sync::Arc;

use diodor_syntax::{ExceptSelector, ExceptUpdate, Expr, ExprKind, Span};
use diodor_values::{Kind, Native, Value};

enum EvalSelector<'src> {
    Field { name: &'src str, span: Span },
    Index { key: Value, span: Span },
}

impl EvalSelector<'_> {
    fn to_value(&self) -> Value {
        match self {
            Self::Field { name, .. } => Value::string(*name),
            Self::Index { key, .. } => key.clone(),
        }
    }
}

enum FiniteTarget {
    Record {
        original: Value,
        values: Option<Vec<Value>>,
    },
    Tuple {
        original: Value,
        values: Option<Vec<Value>>,
    },
    Value(Value),
}

impl FiniteTarget {
    const fn new(value: Value) -> Self {
        match value.kind() {
            Kind::Record => Self::Record {
                original: value,
                values: None,
            },
            Kind::Tuple => Self::Tuple {
                original: value,
                values: None,
            },
            _ => Self::Value(value),
        }
    }

    const fn lookup_base(&self) -> &Value {
        match self {
            Self::Record { original, .. }
            | Self::Tuple { original, .. }
            | Self::Value(original) => original,
        }
    }

    fn current_at(&self, pos: usize, fallback: &Value) -> Value {
        match self {
            Self::Record {
                values: Some(values),
                ..
            }
            | Self::Tuple {
                values: Some(values),
                ..
            } => values[pos].clone(),
            _ => fallback.clone(),
        }
    }

    fn set_at(&mut self, native: Native<'_>, pos: usize, new_value: Value) {
        match self {
            Self::Record { original, values } => {
                if let Some(vals) = values {
                    vals[pos] = new_value;
                    return;
                }
                if let Some(new_vals) = native.record_values_with_update(original, pos, new_value) {
                    *values = Some(new_vals);
                }
            }
            Self::Tuple { original, values } => {
                if let Some(vals) = values {
                    vals[pos] = new_value;
                    return;
                }
                let Some(elements) = original.as_tuple() else {
                    return;
                };
                if elements[pos].same_representation(&new_value) {
                    return;
                }
                let mut new_vals = elements.to_vec();
                new_vals[pos] = new_value;
                *values = Some(new_vals);
            }
            Self::Value(current) => {
                *current = native.update_entry_at(current, pos, new_value);
            }
        }
    }

    fn into_value(self, native: Native<'_>, span: Span) -> Result<Value> {
        match self {
            Self::Record { original, values } => match values {
                Some(vals) => Ok(native.rebuild_record_with_values(&original, vals)),
                None => Ok(original),
            },
            Self::Tuple { original, values } => match values {
                Some(vals) => Value::tuple(vals).at(span),
                None => Ok(original),
            },
            Self::Value(value) => Ok(value),
        }
    }
}

fn expr_uses_at(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. } => false,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_uses_at(inner),
        ExprKind::Binary { left, right, .. } => expr_uses_at(left) || expr_uses_at(right),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => expr_uses_at(condition) || expr_uses_at(then_branch) || expr_uses_at(else_branch),
        ExprKind::Index { target, arguments } => {
            expr_uses_at(target) || arguments.iter().any(expr_uses_at)
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items.iter().any(expr_uses_at),
        ExprKind::Record(fields) => fields.iter().any(|field| expr_uses_at(&field.value)),
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => {
            arguments.iter().any(expr_uses_at)
        }
        _ => true,
    }
}

use crate::environment::{Binding, Datum};
use crate::error::{At as _, Result};
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run, View};

use super::Deferred;

#[derive(Clone, Debug)]
pub(crate) struct Patch<'ast, 'src> {
    pub(super) base: Datum<'ast, 'src>,
    pub(super) updates: Vec<(Value, Datum<'ast, 'src>)>,
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn index_key(
        &mut self,
        arguments: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        match arguments {
            [index] => self.finite(index, view),
            [] => Err(EvalError::new(span, ErrorKind::Unsupported("empty index"))),
            _ => Value::tuple(self.finite_list(arguments, view)?).at(span),
        }
    }

    pub(crate) fn except(
        &mut self,
        target: &'ast Expr<'src>,
        updates: &'ast [ExceptUpdate<'src>],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let base = self.eval(target, view)?;
        if let Datum::Finite(concrete) = base {
            if updates.is_empty() {
                return Ok(Datum::Finite(concrete));
            }
            if let [update] = updates
                && let [selector] = update.selectors.as_slice()
            {
                return self.except_single_finite(&concrete, selector, &update.value, view);
            }
            return self.except_finite(concrete, target.span, updates, view);
        }
        let patch = Patch {
            base,
            updates: Vec::new(),
        };
        self.apply_patch_updates(patch, updates, view)
    }

    fn apply_patch_updates(
        &mut self,
        mut patch: Patch<'ast, 'src>,
        updates: &'ast [ExceptUpdate<'src>],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        for update in updates {
            if update.selectors.len() > MAX_DEPTH {
                return Err(EvalError::new(update.span, ErrorKind::DepthLimit));
            }
            let keys = update
                .selectors
                .iter()
                .map(|selector| match selector {
                    ExceptSelector::Field { name, span } => Ok((Value::string(name.text), *span)),
                    ExceptSelector::Index { arguments, span } => {
                        Ok((self.index_key(arguments, view, *span)?, *span))
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let [(key, span), rest @ ..] = keys.as_slice() else {
                return Err(EvalError::new(
                    update.span,
                    ErrorKind::Unsupported("empty EXCEPT path"),
                ));
            };
            if let Some(child) = self.select_patch(&patch, key, *span, view.depth)?
                && let Some(updated) = self.patch_path(child, rest, &update.value, view)?
            {
                patch.updates.push((key.clone(), updated));
            }
        }
        if patch.updates.is_empty() {
            return Ok(patch.base);
        }
        Ok(Deferred::Patched(patch).into())
    }

    fn except_finite(
        &mut self,
        concrete: Value,
        target_span: Span,
        updates: &'ast [ExceptUpdate<'src>],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let mut target = if updates.len() > 1 {
            FiniteTarget::new(concrete)
        } else {
            FiniteTarget::Value(concrete)
        };
        for (idx, update) in updates.iter().enumerate() {
            if update.selectors.len() > MAX_DEPTH {
                return Err(EvalError::new(update.span, ErrorKind::DepthLimit));
            }
            let fallback = match update.selectors.as_slice() {
                [] => {
                    return Err(EvalError::new(
                        update.span,
                        ErrorKind::Unsupported("empty EXCEPT path"),
                    ));
                }
                [selector] => {
                    self.apply_finite_single(&mut target, selector, &update.value, view)?
                }
                selectors => {
                    self.apply_finite_nested(&mut target, selectors, &update.value, view)?
                }
            };
            if let Some((key, deferred)) = fallback {
                let base_value = target.into_value(self.evaluator.native, target_span)?;
                let patch = Patch {
                    base: Datum::Finite(base_value),
                    updates: vec![(key, deferred)],
                };
                return self.apply_patch_updates(patch, &updates[idx + 1..], view);
            }
        }
        Ok(Datum::Finite(
            target.into_value(self.evaluator.native, target_span)?,
        ))
    }

    fn eval_except_rhs(
        &mut self,
        existing: Option<Value>,
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if let Some(existing) = existing {
            let scope = view
                .materialize_scope()
                .extend_one("@", Binding::Value(existing));
            self.eval(replacement, view.in_scope(&scope))
        } else {
            self.eval(replacement, view)
        }
    }

    fn apply_finite_single(
        &mut self,
        target: &mut FiniteTarget,
        selector: &'ast ExceptSelector<'src>,
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<(Value, Datum<'ast, 'src>)>> {
        let uses_at = expr_uses_at(replacement);
        let (pos, existing, owned_key) = match selector {
            ExceptSelector::Field { name, span } => {
                let Some((pos, val)) = self
                    .evaluator
                    .native
                    .find_field(target.lookup_base(), name.text)
                    .at(*span)?
                else {
                    return Ok(None);
                };
                (pos, uses_at.then(|| target.current_at(pos, val)), None)
            }
            ExceptSelector::Index { arguments, span } => {
                if let [index] = arguments.as_slice()
                    && let Some((borrowed_key, cost)) = self.try_borrow_value(index, view)
                {
                    let found = self
                        .evaluator
                        .native
                        .find_entry(target.lookup_base(), borrowed_key)
                        .at(*span)?;
                    let Some((pos, val)) = found else {
                        self.spend(cost, index.span)?;
                        return Ok(None);
                    };
                    let existing = uses_at.then(|| target.current_at(pos, val));
                    self.spend(cost, index.span)?;
                    (pos, existing, None)
                } else {
                    let key = self.index_key(arguments, view, *span)?;
                    let Some((pos, val)) = self
                        .evaluator
                        .native
                        .find_entry(target.lookup_base(), &key)
                        .at(*span)?
                    else {
                        return Ok(None);
                    };
                    (pos, uses_at.then(|| target.current_at(pos, val)), Some(key))
                }
            }
        };
        match self.eval_except_rhs(existing, replacement, view)? {
            Datum::Finite(new_value) => {
                target.set_at(self.evaluator.native, pos, new_value);
                Ok(None)
            }
            deferred => {
                let key = match (owned_key, selector) {
                    (Some(key), _) => key,
                    (None, ExceptSelector::Field { name, .. }) => Value::string(name.text),
                    (None, ExceptSelector::Index { arguments, span }) => {
                        self.index_key(arguments, view, *span)?
                    }
                };
                Ok(Some((key, deferred)))
            }
        }
    }

    fn apply_finite_nested(
        &mut self,
        target: &mut FiniteTarget,
        selectors: &'ast [ExceptSelector<'src>],
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<(Value, Datum<'ast, 'src>)>> {
        let eval_selectors = selectors
            .iter()
            .map(|selector| match selector {
                ExceptSelector::Field { name, span } => Ok(EvalSelector::Field {
                    name: name.text,
                    span: *span,
                }),
                ExceptSelector::Index { arguments, span } => Ok(EvalSelector::Index {
                    key: self.index_key(arguments, view, *span)?,
                    span: *span,
                }),
            })
            .collect::<Result<Vec<_>>>()?;
        let Some((first, rest)) = eval_selectors.split_first() else {
            return Ok(None);
        };
        let found = match first {
            EvalSelector::Field { name, span } => self
                .evaluator
                .native
                .find_field(target.lookup_base(), name)
                .at(*span)?,
            EvalSelector::Index { key, span } => self
                .evaluator
                .native
                .find_entry(target.lookup_base(), key)
                .at(*span)?,
        };
        let Some((pos, val)) = found else {
            return Ok(None);
        };
        let child = target.current_at(pos, val);
        let Some(updated_child) = self.update_finite_path(&child, rest, replacement, view)? else {
            return Ok(None);
        };
        match updated_child {
            Datum::Finite(new_child) => {
                target.set_at(self.evaluator.native, pos, new_child);
                Ok(None)
            }
            deferred => Ok(Some((first.to_value(), deferred))),
        }
    }

    fn update_finite_path(
        &mut self,
        target: &Value,
        path: &[EvalSelector<'src>],
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        let Some((first, rest)) = path.split_first() else {
            let updated = if expr_uses_at(replacement) {
                let scope = view
                    .materialize_scope()
                    .extend_one("@", Binding::Value(target.clone()));
                self.eval(replacement, view.in_scope(&scope))?
            } else {
                self.eval(replacement, view)?
            };
            return Ok(Some(updated));
        };
        let found = match first {
            EvalSelector::Field { name, span } => {
                self.evaluator.native.find_field(target, name).at(*span)?
            }
            EvalSelector::Index { key, span } => {
                self.evaluator.native.find_entry(target, key).at(*span)?
            }
        };
        let Some((pos, child)) = found else {
            return Ok(None);
        };
        let child = child.clone();
        let Some(updated_child) = self.update_finite_path(&child, rest, replacement, view)? else {
            return Ok(None);
        };
        match updated_child {
            Datum::Finite(new_child) => Ok(Some(Datum::Finite(
                self.evaluator
                    .native
                    .update_entry_at(target, pos, new_child),
            ))),
            deferred => Ok(Some(
                Deferred::Patched(Patch {
                    base: Datum::Finite(target.clone()),
                    updates: vec![(first.to_value(), deferred)],
                })
                .into(),
            )),
        }
    }

    fn except_single_finite(
        &mut self,
        target: &Value,
        selector: &'ast ExceptSelector<'src>,
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let uses_at = expr_uses_at(replacement);
        let (pos, existing, owned_key) = match selector {
            ExceptSelector::Field { name, span } => {
                let Some((pos, val)) = self
                    .evaluator
                    .native
                    .find_field(target, name.text)
                    .at(*span)?
                else {
                    return Ok(Datum::Finite(target.clone()));
                };
                (pos, uses_at.then(|| val.clone()), None)
            }
            ExceptSelector::Index { arguments, span } => {
                if let [index] = arguments.as_slice()
                    && let Some((borrowed_key, cost)) = self.try_borrow_value(index, view)
                {
                    let found = self
                        .evaluator
                        .native
                        .find_entry(target, borrowed_key)
                        .at(*span)?;
                    let Some((pos, val)) = found else {
                        self.spend(cost, index.span)?;
                        return Ok(Datum::Finite(target.clone()));
                    };
                    let existing = uses_at.then(|| val.clone());
                    self.spend(cost, index.span)?;
                    (pos, existing, None)
                } else {
                    let key = self.index_key(arguments, view, *span)?;
                    let Some((pos, val)) =
                        self.evaluator.native.find_entry(target, &key).at(*span)?
                    else {
                        return Ok(Datum::Finite(target.clone()));
                    };
                    (pos, uses_at.then(|| val.clone()), Some(key))
                }
            }
        };
        let updated = if let Some(existing) = existing {
            let scope = view
                .materialize_scope()
                .extend_one("@", Binding::Value(existing));
            self.eval(replacement, view.in_scope(&scope))?
        } else {
            self.eval(replacement, view)?
        };
        match updated {
            Datum::Finite(new_value) => Ok(Datum::Finite(
                self.evaluator
                    .native
                    .update_entry_at(target, pos, new_value),
            )),
            deferred => {
                let key = match (owned_key, selector) {
                    (Some(key), _) => key,
                    (None, ExceptSelector::Field { name, .. }) => Value::string(name.text),
                    (None, ExceptSelector::Index { arguments, span }) => {
                        self.index_key(arguments, view, *span)?
                    }
                };
                Ok(Deferred::Patched(Patch {
                    base: Datum::Finite(target.clone()),
                    updates: vec![(key, deferred)],
                })
                .into())
            }
        }
    }

    // Read each selector once from the current value, then rebuild just the
    // selected path. A lazy function body on that path may have effects.
    fn patch_path(
        &mut self,
        mut target: Datum<'ast, 'src>,
        path: &[(Value, Span)],
        replacement: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        let Some(((key, span), rest)) = path.split_first() else {
            return if expr_uses_at(replacement) {
                let binding = match target {
                    Datum::Finite(value) => Binding::Value(value),
                    other => Binding::Data(other),
                };
                let scope = view.materialize_scope().extend_one("@", binding);
                self.eval(replacement, view.in_scope(&scope)).map(Some)
            } else {
                self.eval(replacement, view).map(Some)
            };
        };
        let Some(child) = self.select(&target, key, *span, view.depth)? else {
            return Ok(None);
        };
        let Some(updated) = self.patch_path(child, rest, replacement, view)? else {
            return Ok(None);
        };
        if let Datum::Deferred(value) = &mut target
            && let Deferred::Patched(patch) = Arc::make_mut(value)
        {
            patch.updates.push((key.clone(), updated));
            return Ok(Some(target));
        }
        Ok(Some(
            Deferred::Patched(Patch {
                base: target,
                updates: vec![(key.clone(), updated)],
            })
            .into(),
        ))
    }

    pub(super) fn patched_value(
        &mut self,
        patch: &Patch<'ast, 'src>,
        key: &Value,
        span: Span,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        for (index, value) in patch.updates.iter().rev() {
            self.spend(1, span)?;
            if self.evaluator.native.eq(index, key).at(span)? {
                return Ok(Some(value.clone()));
            }
        }
        Ok(None)
    }

    pub(super) fn force_patch(
        &mut self,
        patch: &Patch<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let domain = self.domain(&patch.base, span)?;
        let shape = patch.base.kind();
        let mut entries = Vec::new();
        let order = if shape == Kind::Record {
            diodor_values::Enumeration::Stored
        } else {
            diodor_values::Enumeration::Bindings
        };
        let _flow = self.each(&domain, order, span, depth, &mut |run, key| {
            let value = run.select_patch(patch, &key, span, depth)?.ok_or_else(|| {
                EvalError::new(
                    span,
                    diodor_values::ValueError::OutsideDomain { target: shape },
                )
            })?;
            let value = run.force(value, span, depth)?;
            entries.push((key, value));
            Ok(std::ops::ControlFlow::Continue(()))
        })?;
        match shape {
            Kind::Tuple => Value::tuple(entries.into_iter().map(|(_, value)| value)).at(span),
            Kind::Record => Value::record(entries.into_iter().map(|(name, value)| {
                (
                    name.as_str()
                        .expect("record domain contains field names")
                        .to_owned(),
                    value,
                )
            }))
            .at(span),
            _ => {
                let mut base = &patch.base;
                while let Datum::Deferred(value) = base
                    && let Deferred::Patched(patch) = value.as_ref()
                {
                    base = &patch.base;
                }
                if let Datum::Finite(_) = base
                    && let Datum::Finite(domain) = domain
                    && let Some((low, high)) = domain.interval_bounds()
                {
                    Value::interval_function(low, high, entries.into_iter().map(|(_, value)| value))
                        .at(span)
                } else {
                    Value::function(entries).at(span)
                }
            }
        }
    }

    pub(super) fn select_patch(
        &mut self,
        patch: &Patch<'ast, 'src>,
        key: &Value,
        span: Span,
        depth: usize,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        match patch.base.kind() {
            Kind::Tuple if key.as_int().is_none() => {
                return self.select(&patch.base, key, span, depth + 1);
            }
            Kind::Record if key.as_str().is_none() => {
                return self.select(&patch.base, key, span, depth + 1);
            }
            _ => {}
        }
        if let Some(value) = self.patched_value(patch, key, span)? {
            return Ok(Some(value));
        }
        self.select(&patch.base, key, span, depth + 1)
    }
}

#[cfg(test)]
mod tests {
    use diodor_syntax::parse_expression;
    use diodor_values::{Kind, Native, ValueError};

    use crate::{Context, Environment, ErrorKind, Evaluator, StandardModule, ValueFrame};

    fn eval_fmt(source: &str) -> (String, Vec<String>) {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let native = Native::utf16();
        let mut evaluator = Evaluator::new(native);
        let expr = parse_expression(source).expect("parse expression");
        let value = evaluator.evaluate(&expr, context).expect("evaluate");
        let formatted = native.format(&value).expect("format");
        (formatted, evaluator.take_effects())
    }

    fn eval_err(source: &str) -> ErrorKind {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut evaluator = Evaluator::new(Native::utf16());
        let expr = parse_expression(source).expect("parse expression");
        evaluator.evaluate(&expr, context).unwrap_err().kind
    }

    #[test]
    fn finite_multi_update_large_record_and_nested_scoping() {
        let (out, effects) = eval_fmt(
            r#"
            LET r == [f1 |-> 1, f2 |-> 2, f3 |-> 3, f4 |-> 4, f5 |-> 5,
                      f6 |-> 6, f7 |-> 7, f8 |-> 8, f9 |-> <<10, 20>>, f10 |-> [a |-> 100]]
            IN [r EXCEPT !.f1 = 1,
                         !.f2 = @ + 10,
                         !.f2 = @ * 2,
                         !.missing = Print("skip", @),
                         !.f9[1] = @ + 5,
                         !.f9[2] = @ + 1,
                         !.f9[9] = Print("oob", @),
                         !.f10.a = @ + 23]
            "#,
        );
        assert_eq!(
            out,
            "[f1 |-> 1, f10 |-> [a |-> 123], f2 |-> 24, f3 |-> 3, f4 |-> 4, f5 |-> 5, f6 |-> 6, f7 |-> 7, f8 |-> 8, f9 |-> <<15, 21>>]"
        );
        assert_eq!(effects, Vec::<String>::new());
    }

    #[test]
    fn finite_multi_update_tuple_and_deferred_fallback() {
        let (out, _) = eval_fmt(
            r"
            LET t == [<<1, 2, 3>> EXCEPT ![1] = @ + 10, ![3] = 30, ![1] = @ * 2, ![9] = 1 \div 0]
                r == [[a |-> 1, b |-> [x |-> 2], c |-> 3]
                      EXCEPT !.a = @ + 4,
                             !.b.x = [i \in 1..100000000 |-> IF i = 2 THEN 77 ELSE 1 \div 0],
                             !.c = @ + 7]
            IN <<t, r.a, r.b.x[2], r.c>>
            ",
        );
        assert_eq!(out, "<<<<22, 2, 30>>, 5, 77, 10>>");
    }

    #[test]
    fn finite_except_preserves_selector_effects_and_errors() {
        let (out, effects) = eval_fmt(
            r#"
            [<<10, 20>> EXCEPT ![Print("oob", 9)][Print("inner", 1)] = Print("rhs", @)]
            "#,
        );
        assert_eq!(out, "<<10, 20>>");
        assert_eq!(effects, [r#""oob"  9"#, r#""inner"  1"#]);

        assert!(matches!(
            eval_err("[42 EXCEPT ![1] = 2, ![2] = 3]"),
            ErrorKind::Value(ValueError::NotAFunction { actual: Kind::Int })
        ));
        assert!(matches!(
            eval_err("[[a |-> 1, b |-> 2] EXCEPT !.a = 2, ![1] = 3]"),
            ErrorKind::Value(ValueError::WrongIndexKind {
                target: Kind::Record,
                expected: Kind::String,
                actual: Kind::Int,
            })
        ));
    }
}
