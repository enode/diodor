//! Static AST predicates for primedness, constancy, purity, and free names.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::Native;

use crate::environment::{Binding, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Environment, Evaluator, Parameter, ValueFrame};

use super::direct::DirectCtx;
use super::guards::guard_is_branch_free;
use super::{nullary_global_body, resolve_global_operator, strip_groups};

pub(super) fn peel_primed_slot(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<usize> {
    let inner = match &expr.kind {
        ExprKind::Group(inner) => inner,
        _ => expr,
    };
    let ExprKind::Postfix { operand, operator } = &inner.kind else {
        return None;
    };
    if operator.kind != OperatorKind::Prime {
        return None;
    }
    let target = match &operand.kind {
        ExprKind::Group(inner) => inner,
        _ => operand,
    };
    match &target.kind {
        ExprKind::StateRead { name, slot }
            if scope.lookup(name).is_none() && environment.variables.slot(name) == Some(*slot) =>
        {
            Some(*slot)
        }
        ExprKind::Identifier(name) if scope.lookup(name).is_none() => {
            environment.variables.slot(name)
        }
        _ => None,
    }
}

pub(super) fn mark_unchanged(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    assigned: &[bool],
    unchanged: &mut [bool],
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match &expr.kind {
        ExprKind::Group(inner) => {
            mark_unchanged(inner, environment, scope, assigned, unchanged, depth)
        }
        ExprKind::Tuple(items) => items
            .iter()
            .all(|item| mark_unchanged(item, environment, scope, assigned, unchanged, depth)),
        ExprKind::StateRead { name, slot }
            if scope.lookup(name).is_none() && environment.variables.slot(name) == Some(*slot) =>
        {
            if assigned[*slot] {
                return false;
            }
            unchanged[*slot] = true;
            true
        }
        ExprKind::Identifier(name) if scope.lookup(name).is_none() => {
            if let Some(slot) = environment.variables.slot(name) {
                if assigned[slot] {
                    return false;
                }
                unchanged[slot] = true;
                return true;
            }
            if environment.constant(name).is_none()
                && let Some(closure) = environment.operator(name)
                && closure.scope.is_empty()
                && let Target::Definition { parameters, body } = closure.target
                && parameters.len() == 0
            {
                return mark_unchanged(body, environment, scope, assigned, unchanged, depth + 1);
            }
            false
        }
        ExprKind::GlobalRead { name, slot } if scope.lookup(name).is_none() => {
            if let Some(binding) = environment.global_slot(name, *slot)
                && binding.constant.is_none()
                && let Some(closure) = &binding.operator
                && closure.scope.is_empty()
                && let Target::Definition { parameters, body } = closure.target
                && parameters.len() == 0
            {
                return mark_unchanged(body, environment, scope, assigned, unchanged, depth + 1);
            }
            false
        }
        _ => false,
    }
}

pub(super) fn expr_uses_only_assigned_primes(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    assigned: &[bool],
    unchanged: &[bool],
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    if expr_is_unprimed(expr, environment, scope, depth) {
        return true;
    }
    let check = |sub: &Expr<'_>| {
        expr_uses_only_assigned_primes(sub, environment, scope, assigned, unchanged, depth + 1)
    };
    match &expr.kind {
        ExprKind::Postfix { operator, .. } if operator.kind == OperatorKind::Prime => {
            peel_primed_slot(expr, environment, scope)
                .is_some_and(|slot| assigned[slot] && !unchanged[slot])
        }
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => check(inner),
        ExprKind::Prefix { operator, operand } if is_assignable_prefix(operator.kind) => {
            check(operand)
        }
        ExprKind::Index { target, arguments } => check(target) && arguments.iter().all(check),
        ExprKind::Except { target, updates } => {
            check(target)
                && updates.iter().all(|u| {
                    except_update_assigned_primes(u, environment, scope, assigned, unchanged, depth)
                })
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind != OperatorKind::LeadsTo => check(left) && check(right),
        ExprKind::Junction {
            kind: OperatorKind::And | OperatorKind::Or,
            items,
        } => items.iter().all(|i| check(&i.operand)),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => check(condition) && check(then_branch) && check(else_branch),
        ExprKind::Tuple(items) | ExprKind::Set(items) => items.iter().all(check),
        ExprKind::Record(fields) => fields.iter().all(|f| check(&f.value)),
        _ => expr_uses_only_assigned_primes_compound(
            expr,
            environment,
            scope,
            assigned,
            unchanged,
            depth,
        ),
    }
}

const fn is_assignable_prefix(kind: OperatorKind) -> bool {
    !matches!(
        kind,
        OperatorKind::Unchanged
            | OperatorKind::Enabled
            | OperatorKind::Always
            | OperatorKind::Eventually
    )
}

fn expr_uses_only_assigned_primes_compound(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    assigned: &[bool],
    unchanged: &[bool],
    depth: usize,
) -> bool {
    let check = |sub: &Expr<'_>, sc: &Scope<'_, '_>| {
        expr_uses_only_assigned_primes(sub, environment, sc, assigned, unchanged, depth + 1)
    };
    match &expr.kind {
        ExprKind::Identifier(name) => match scope.lookup(name) {
            Some(Lookup::Operator(op)) if op.arity() == 0 => {
                matches!(op.target, Target::Definition { body, .. } if check(body, &op.scope))
            }
            _ => false,
        },
        ExprKind::Call { name, arguments } => {
            arguments.iter().all(|a| check(a, scope))
                && call_target_is_unprimed(name.text, None, arguments.len(), environment, scope)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => {
            arguments.iter().all(|a| check(a, scope))
                && call_target_is_unprimed(
                    name.text,
                    Some(*slot),
                    arguments.len(),
                    environment,
                    scope,
                )
        }
        ExprKind::SetFilter { bound, predicate } => {
            check(&bound.domain, scope)
                && check(
                    predicate,
                    &shadow_bound_scope(scope, std::slice::from_ref(bound)),
                )
        }
        ExprKind::SetMap { element, bounds }
        | ExprKind::Quantifier {
            kind: QuantifierKind::ForAll | QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body: element,
        } => {
            bounds.iter().all(|b| check(&b.domain, scope))
                && check(element, &shadow_bound_scope(scope, bounds))
        }
        ExprKind::Let { definitions, body } => {
            let let_scope = scope.with_definitions(definitions);
            definitions.iter().all(|def| match &def.kind {
                diodor_syntax::LocalDefinitionKind::Operator {
                    parameters, body, ..
                } => parameters.is_empty() && check(body, &let_scope),
                _ => false,
            }) && check(body, &let_scope)
        }
        _ => false,
    }
}

fn call_target_is_unprimed(
    name: &str,
    slot: Option<usize>,
    arity: usize,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    let mut ctx = UnprimedCtx {
        environment,
        visiting: std::collections::HashSet::new(),
    };
    if let Some(Lookup::Operator(op)) = scope.lookup(name) {
        return ctx.closure(&op, arity, 1);
    }
    if scope.lookup(name).is_some() {
        return false;
    }
    slot.and_then(|s| environment.global_slot(name, s)?.operator.as_ref())
        .or_else(|| environment.operator(name))
        .is_some_and(|op| ctx.closure(op, arity, 1))
}

fn shadow_bound_scope<'ast, 'src>(
    scope: &Scope<'ast, 'src>,
    bounds: &[diodor_syntax::Bound<'src>],
) -> Scope<'ast, 'src> {
    let mut out = scope.clone();
    for b in bounds {
        match &b.binder {
            diodor_syntax::Binder::Names(names) | diodor_syntax::Binder::Tuple { names, .. } => {
                for n in names {
                    out = out.extend_one(n.text, Binding::Value(diodor_values::Value::bool(false)));
                }
            }
        }
    }
    out
}

fn except_update_assigned_primes(
    update: &diodor_syntax::ExceptUpdate<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    assigned: &[bool],
    unchanged: &[bool],
    depth: usize,
) -> bool {
    let selectors_ok = update.selectors.iter().all(|sel| match sel {
        diodor_syntax::ExceptSelector::Field { .. } => true,
        diodor_syntax::ExceptSelector::Index { arguments, .. } => arguments.iter().all(|arg| {
            expr_uses_only_assigned_primes(arg, environment, scope, assigned, unchanged, depth)
        }),
    });
    selectors_ok
        && expr_uses_only_assigned_primes(
            &update.value,
            environment,
            scope,
            assigned,
            unchanged,
            depth,
        )
}

struct UnprimedCtx<'a, 'ast, 'src> {
    environment: &'a Environment<'ast, 'src>,
    visiting: std::collections::HashSet<usize>,
}

/// Whether an action can give one of the `kept` variables a value, or read it.
pub(super) fn may_assign(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    kept: &[bool],
) -> bool {
    let mut seen = std::collections::HashSet::new();
    primes_any(expr, (environment, kept), false, &mut seen, 0)
}

fn primes_any(
    expr: &Expr<'_>,
    of: (&Environment<'_, '_>, &[bool]),
    primed: bool,
    seen: &mut std::collections::HashSet<(String, bool)>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return true;
    }
    let (environment, kept) = of;
    let (name, primed) = match &expr.kind {
        ExprKind::StateRead { slot, .. } => return primed && kept.get(*slot) == Some(&true),
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => (Some(*name), primed),
        ExprKind::Call { name, .. } | ExprKind::GlobalCall { name, .. } => {
            (Some(name.text), primed)
        }
        ExprKind::Postfix { operator, .. } if operator.kind == OperatorKind::Prime => (None, true),
        ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::Unchanged => {
            (None, true)
        }
        _ => (None, primed),
    };
    if let Some(name) = name {
        if let Some(slot) = environment.variables.slot(name) {
            return primed && kept[slot];
        }
        // A parameter can stand for any variable.
        if primed && environment.operator(name).is_none() && environment.constant(name).is_none() {
            return true;
        }
        if seen.insert((name.to_owned(), primed))
            && let Some(closure) = environment.operator(name)
            && let Target::Definition { body, .. } | Target::Function { body, .. } = closure.target
            && primes_any(body, of, primed, seen, depth + 1)
        {
            return true;
        }
    }
    expr.any_child(&mut |child| primes_any(child, of, primed, seen, depth + 1))
}

/// Whether TLC follows several ways in which a condition can hold.
pub(super) fn has_several_ways(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return true;
    }
    let any = |expr: &Expr<'_>| has_several_ways(expr, environment, scope, depth + 1);
    match &expr.kind {
        ExprKind::Group(inner) => any(inner),
        ExprKind::Junction { kind, items } => {
            *kind == OperatorKind::Or || items.iter().any(|item| any(&item.operand))
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator.kind {
            OperatorKind::Or => true,
            OperatorKind::And => any(left) || any(right),
            OperatorKind::Implies => any(right),
            _ => false,
        },
        ExprKind::Quantifier { kind, .. } => *kind == QuantifierKind::Exists,
        ExprKind::Case { .. } | ExprKind::Action { .. } => true,
        ExprKind::If {
            then_branch,
            else_branch,
            ..
        } => any(then_branch) || any(else_branch),
        ExprKind::Let { definitions, body } => {
            let scope = scope.with_definitions(definitions);
            has_several_ways(body, environment, &scope, depth + 1)
        }
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
            is_operator_with_ways(name, environment, scope, depth)
        }
        ExprKind::Call { name, .. } | ExprKind::GlobalCall { name, .. } => {
            is_operator_with_ways(name.text, environment, scope, depth)
        }
        _ => false,
    }
}

fn is_operator_with_ways(
    name: &str,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    let Some(Lookup::Operator(closure)) = environment.lookup(Some(scope), name) else {
        return false;
    };
    match closure.target {
        Target::Definition { body, .. } => {
            has_several_ways(body, environment, &closure.scope, depth + 1)
        }
        _ => false,
    }
}

pub(super) fn expr_is_unprimed(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    let mut ctx = UnprimedCtx {
        environment,
        visiting: std::collections::HashSet::new(),
    };
    ctx.expr(expr, scope, &[], depth)
}

impl UnprimedCtx<'_, '_, '_> {
    fn expr(
        &mut self,
        expr: &Expr<'_>,
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        if depth > 24 {
            return false;
        }
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::StateRead { .. }
            | ExprKind::At => true,
            ExprKind::Identifier(_)
            | ExprKind::GlobalRead { .. }
            | ExprKind::GlobalCall { .. }
            | ExprKind::Call { .. } => self.call(expr, scope, op_params, depth),
            ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
                self.expr(inner, scope, op_params, depth)
            }
            ExprKind::Prefix { operator, operand } => {
                !matches!(
                    operator.kind,
                    OperatorKind::Unchanged
                        | OperatorKind::Enabled
                        | OperatorKind::Always
                        | OperatorKind::Eventually
                ) && self.expr(operand, scope, op_params, depth)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => {
                operator.kind != OperatorKind::LeadsTo
                    && self.expr(left, scope, op_params, depth)
                    && self.expr(right, scope, op_params, depth)
            }
            ExprKind::Index { target, arguments } => {
                self.expr(target, scope, op_params, depth)
                    && arguments
                        .iter()
                        .all(|a| self.expr(a, scope, op_params, depth))
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => {
                items.iter().all(|i| self.expr(i, scope, op_params, depth))
            }
            _ => self.compound(expr, scope, op_params, depth),
        }
    }

    fn ident(&mut self, name: &str, scope: &Scope<'_, '_>, depth: usize) -> bool {
        if let Some(lookup) = scope.lookup(name) {
            return match lookup {
                Lookup::Binding(Binding::Value(_)) | Lookup::Constant(_) => true,
                Lookup::Operator(closure) => self.closure(&closure, 0, depth + 1),
                _ => false,
            };
        }
        if self.environment.constant(name).is_some()
            || self.environment.variables.slot(name).is_some()
        {
            return true;
        }
        if let Some(closure) = self.environment.operator(name) {
            return self.closure(closure, 0, depth + 1);
        }
        depth > 0
    }

    fn call(
        &mut self,
        expr: &Expr<'_>,
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::Identifier(name) => self.ident(name, scope, depth),
            ExprKind::GlobalRead { name, slot } => match scope.lookup(name) {
                Some(Lookup::Binding(Binding::Value(_)) | Lookup::Constant(_)) => true,
                Some(Lookup::Operator(closure)) => self.closure(&closure, 0, depth + 1),
                Some(_) => false,
                None => {
                    self.environment.constant(name).is_some()
                        || self
                            .environment
                            .global_slot(name, *slot)
                            .and_then(|binding| binding.operator.as_ref())
                            .is_some_and(|closure| self.closure(closure, 0, depth + 1))
                }
            },
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                arguments
                    .iter()
                    .all(|a| self.expr(a, scope, op_params, depth))
                    && match scope.lookup(name.text) {
                        Some(Lookup::Operator(closure)) => {
                            self.closure(&closure, arguments.len(), depth + 1)
                        }
                        Some(_) => false,
                        None => self
                            .environment
                            .global_slot(name.text, *slot)
                            .and_then(|binding| binding.operator.as_ref())
                            .or_else(|| self.environment.operator(name.text))
                            .is_some_and(|closure| {
                                self.closure(closure, arguments.len(), depth + 1)
                            }),
                    }
            }
            ExprKind::Call { name, arguments } => {
                arguments
                    .iter()
                    .all(|a| self.expr(a, scope, op_params, depth))
                    && (op_params.contains(&name.text)
                        || match scope.lookup(name.text) {
                            Some(Lookup::Operator(closure)) => {
                                self.closure(&closure, arguments.len(), depth + 1)
                            }
                            Some(_) => false,
                            None => self
                                .environment
                                .operator(name.text)
                                .is_some_and(|c| self.closure(c, arguments.len(), depth + 1)),
                        })
            }
            _ => false,
        }
    }

    fn bounds_body(
        &mut self,
        bounds: &[diodor_syntax::Bound<'_>],
        body: &Expr<'_>,
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        bounds
            .iter()
            .all(|b| self.expr(&b.domain, scope, op_params, depth))
            && self.expr(body, scope, op_params, depth + 1)
    }

    fn compound(
        &mut self,
        expr: &Expr<'_>,
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.expr(&f.value, scope, op_params, depth)),
            ExprKind::Except { target, updates } => {
                self.expr(target, scope, op_params, depth)
                    && self.except_updates(updates, scope, op_params, depth)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr(condition, scope, op_params, depth)
                    && self.expr(then_branch, scope, op_params, depth)
                    && self.expr(else_branch, scope, op_params, depth)
            }
            ExprKind::Junction {
                kind: OperatorKind::And | OperatorKind::Or,
                items,
            } => items
                .iter()
                .all(|i| self.expr(&i.operand, scope, op_params, depth)),
            ExprKind::Quantifier {
                kind: QuantifierKind::ForAll | QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            }
            | ExprKind::Function { bounds, body } => {
                self.bounds_body(bounds, body, scope, op_params, depth)
            }
            ExprKind::SetFilter { bound, predicate } => self.bounds_body(
                std::slice::from_ref(bound),
                predicate,
                scope,
                op_params,
                depth,
            ),
            ExprKind::SetMap { element, bounds } => {
                self.bounds_body(bounds, element, scope, op_params, depth)
            }
            _ => self.compound_extra(expr, scope, op_params, depth),
        }
    }

    fn compound_extra(
        &mut self,
        expr: &Expr<'_>,
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::CartesianProduct { factors, .. } => factors
                .iter()
                .all(|f| self.expr(f, scope, op_params, depth)),
            ExprKind::Lambda { body, .. } => self.expr(body, scope, op_params, depth + 1),
            ExprKind::Case { arms, other } => {
                arms.iter().all(|a| {
                    self.expr(&a.condition, scope, op_params, depth)
                        && self.expr(&a.value, scope, op_params, depth)
                }) && other
                    .as_deref()
                    .is_none_or(|o| self.expr(o, scope, op_params, depth))
            }
            ExprKind::FunctionSet { domain, range } => {
                self.expr(domain, scope, op_params, depth)
                    && self.expr(range, scope, op_params, depth)
            }
            ExprKind::Choose {
                domain: Some(domain),
                predicate,
                ..
            } => {
                self.expr(domain, scope, op_params, depth)
                    && self.expr(predicate, scope, op_params, depth + 1)
            }
            ExprKind::Let { definitions, body } => {
                let let_scope = scope.with_definitions(definitions);
                definitions.iter().all(|def| match &def.kind {
                    diodor_syntax::LocalDefinitionKind::Operator { body, .. } => {
                        self.expr(body, &let_scope, op_params, depth + 1)
                    }
                    diodor_syntax::LocalDefinitionKind::Function { bounds, body, .. } => {
                        self.bounds_body(bounds, body, &let_scope, op_params, depth + 1)
                    }
                    _ => false,
                }) && self.expr(body, &let_scope, op_params, depth + 1)
            }
            _ => false,
        }
    }

    fn except_updates(
        &mut self,
        updates: &[diodor_syntax::ExceptUpdate<'_>],
        scope: &Scope<'_, '_>,
        op_params: &[&str],
        depth: usize,
    ) -> bool {
        updates.iter().all(|update| {
            self.expr(&update.value, scope, op_params, depth)
                && update.selectors.iter().all(|seg| match seg {
                    diodor_syntax::ExceptSelector::Field { .. } => true,
                    diodor_syntax::ExceptSelector::Index { arguments, .. } => arguments
                        .iter()
                        .all(|a| self.expr(a, scope, op_params, depth)),
                })
        })
    }

    fn closure(
        &mut self,
        closure: &crate::OperatorClosure<'_, '_>,
        arg_count: usize,
        depth: usize,
    ) -> bool {
        if depth > 24 {
            return false;
        }
        match closure.target {
            Target::Builtin(builtin) => !matches!(
                builtin,
                crate::builtins::Builtin::Print
                    | crate::builtins::Builtin::PrintT
                    | crate::builtins::Builtin::Assert
            ),
            Target::Definition { parameters, body } => {
                let key = std::ptr::from_ref(body).addr();
                if !self.visiting.insert(key) {
                    return true;
                }
                let inner_ops: Vec<&str> = if arg_count == parameters.len() {
                    parameters
                        .iter()
                        .filter_map(|p| match p {
                            Parameter::Operator { name, .. } => Some(name),
                            Parameter::Value(_) => None,
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let ok = self.expr(body, &closure.scope, &inner_ops, depth);
                self.visiting.remove(&key);
                ok
            }
            Target::Function { bounds, body } => {
                let key = std::ptr::from_ref(body).addr();
                if !self.visiting.insert(key) {
                    return true;
                }
                let ok = self.bounds_body(bounds, body, &closure.scope, &[], depth);
                self.visiting.remove(&key);
                ok
            }
        }
    }
}

pub(in crate::relation) fn expr_is_constant(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Identifier(name) => {
            if let Some(lookup) = scope.lookup(name) {
                matches!(lookup, Lookup::Binding(Binding::Value(_)))
            } else {
                environment.constant(name).is_some()
            }
        }
        ExprKind::GlobalRead { name, .. } => {
            scope.lookup(name).is_none() && environment.constant(name).is_some()
        }
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
            expr_is_constant(inner, environment, scope)
        }
        ExprKind::Prefix { operator, operand } => {
            !matches!(
                operator.kind,
                OperatorKind::Unchanged
                    | OperatorKind::Enabled
                    | OperatorKind::Always
                    | OperatorKind::Eventually
            ) && expr_is_constant(operand, environment, scope)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            operator.kind != OperatorKind::LeadsTo
                && expr_is_constant(left, environment, scope)
                && expr_is_constant(right, environment, scope)
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .all(|item| expr_is_constant(item, environment, scope)),
        ExprKind::Junction {
            kind: OperatorKind::And | OperatorKind::Or,
            items,
        } => items
            .iter()
            .all(|item| expr_is_constant(&item.operand, environment, scope)),
        ExprKind::Call { name, arguments } => {
            call_is_constant(name.text, None, arguments, environment, scope)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => call_is_constant(name.text, Some(*slot), arguments, environment, scope),
        _ => false,
    }
}

fn call_is_constant(
    name: &str,
    slot: Option<usize>,
    arguments: &[Expr<'_>],
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    scope.lookup(name).is_none()
        && arguments
            .iter()
            .all(|arg| expr_is_constant(arg, environment, scope))
        && slot
            .and_then(|s| environment.global_slot(name, s))
            .and_then(|b| b.operator.as_ref())
            .or_else(|| environment.operator(name))
            .is_some_and(|op| is_pure_const_builtin(&op.target))
}

const fn is_pure_const_builtin(target: &Target<'_, '_>) -> bool {
    matches!(
        target,
        Target::Builtin(
            crate::builtins::Builtin::Binary(_)
                | crate::builtins::Builtin::Unary(_)
                | crate::builtins::Builtin::Negate
                | crate::builtins::Builtin::Cardinality
                | crate::builtins::Builtin::Len
        )
    )
}

pub(super) fn is_scope_independent(expr: &Expr<'_>, scope: &Scope<'_, '_>) -> bool {
    if scope.is_empty() {
        return true;
    }
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Identifier(name)
        | ExprKind::StateRead { name, .. }
        | ExprKind::GlobalRead { name, .. } => scope.lookup(name).is_none(),
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => is_scope_independent(inner, scope),
        ExprKind::Binary { left, right, .. } => {
            is_scope_independent(left, scope) && is_scope_independent(right, scope)
        }
        ExprKind::Index { target, arguments } => {
            is_scope_independent(target, scope)
                && arguments.iter().all(|arg| is_scope_independent(arg, scope))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            items.iter().all(|item| is_scope_independent(item, scope))
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            is_scope_independent(condition, scope)
                && is_scope_independent(then_branch, scope)
                && is_scope_independent(else_branch, scope)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|item| is_scope_independent(&item.operand, scope)),
        _ => false,
    }
}

const fn is_static_domain_leaf(expr: &Expr<'_>) -> bool {
    matches!(
        expr.kind,
        ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
    )
}

pub(super) fn domain_is_pure_static(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    if is_static_domain_leaf(expr) {
        return true;
    }
    match &expr.kind {
        ExprKind::Group(inner) => domain_is_pure_static(inner, environment, scope, depth),
        ExprKind::Set(items) | ExprKind::Tuple(items) => items
            .iter()
            .all(|item| domain_is_pure_static(item, environment, scope, depth)),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .all(|field| domain_is_pure_static(&field.value, environment, scope, depth)),
        ExprKind::CartesianProduct { factors, .. } => factors
            .iter()
            .all(|factor| domain_is_pure_static(factor, environment, scope, depth)),
        ExprKind::FunctionSet { domain, range } => {
            domain_is_pure_static(domain, environment, scope, depth)
                && domain_is_pure_static(range, environment, scope, depth)
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::PowerSet => {
            domain_is_pure_static(operand, environment, scope, depth)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            matches!(
                operator.kind,
                OperatorKind::Union
                    | OperatorKind::Intersect
                    | OperatorKind::SetDifference
                    | OperatorKind::Range
            ) && domain_is_pure_static(left, environment, scope, depth)
                && domain_is_pure_static(right, environment, scope, depth)
        }
        ExprKind::Identifier(name) => {
            if let Some(lookup) = scope.lookup(name) {
                return matches!(lookup, Lookup::Binding(Binding::Value(_)));
            }
            global_name_is_pure_static(name, None, environment, depth)
        }
        ExprKind::GlobalRead { name, slot } => {
            scope.lookup(name).is_none()
                && global_name_is_pure_static(name, Some(*slot), environment, depth)
        }
        ExprKind::Call { .. } | ExprKind::GlobalCall { .. } => {
            domain_call_is_pure_static(expr, environment, scope, depth)
        }
        _ => false,
    }
}

fn domain_call_is_pure_static(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    let (name, slot, arguments) = match &expr.kind {
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        _ => return false,
    };
    scope.lookup(name).is_none()
        && global_call_is_pure_static((name, slot), arguments, environment, scope, depth)
}

fn global_call_is_pure_static(
    (name, slot): (&str, Option<usize>),
    arguments: &[Expr<'_>],
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> bool {
    if !arguments
        .iter()
        .all(|arg| domain_is_pure_static(arg, environment, scope, depth + 1))
    {
        return false;
    }
    let Some(op) = resolve_global_operator(environment, name, slot) else {
        return false;
    };
    if !op.scope.is_empty() {
        return false;
    }
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    if parameters.len() != arguments.len()
        || !parameters
            .iter()
            .all(|param| matches!(param, Parameter::Value(_)))
    {
        return false;
    }
    let call_scope = Scope::default().extend(
        parameters
            .iter()
            .map(|p| (p.name(), Binding::Value(diodor_values::Value::bool(false)))),
    );
    domain_is_pure_static(body, environment, &call_scope, depth + 1)
}

fn global_name_is_pure_static(
    name: &str,
    slot: Option<usize>,
    environment: &Environment<'_, '_>,
    depth: usize,
) -> bool {
    environment.constant(name).is_some()
        || nullary_global_body(name, slot, environment).is_some_and(|body| {
            domain_is_pure_static(body, environment, &Scope::default(), depth + 1)
        })
}

pub(super) fn static_expr_evaluates_to_set<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> bool {
    let empty = ValueFrame::new();
    let context = Context::new(environment, &empty);
    let mut evaluator = Evaluator::new(native);
    let result = evaluator
        .run(context)
        .eval(expr, crate::View::default().in_scope(scope));
    evaluator.take_effects().is_empty()
        && matches!(result, Ok(datum) if datum.kind() == diodor_values::Kind::Set)
}

pub(super) fn expr_is_guaranteed_pure_set<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let expr = strip_groups(expr);
    if domain_is_pure_static(expr, environment, scope, depth) {
        return static_expr_evaluates_to_set(expr, environment, scope, native);
    }
    let check_set =
        |sub: &'ast Expr<'src>| expr_is_guaranteed_pure_set(sub, environment, scope, native, depth);
    let dctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &[],
        allow_exists_count: false,
    };
    match &expr.kind {
        ExprKind::Set(items) => items
            .iter()
            .all(|item| expr_is_unprimed(item, environment, scope, depth)),
        ExprKind::SetFilter { bound, predicate } => {
            check_set(&bound.domain)
                && expr_is_unprimed(predicate, environment, scope, depth + 1)
                && guard_is_branch_free(predicate, dctx, scope, depth + 1)
        }
        ExprKind::SetMap { element, bounds } => {
            bounds.iter().all(|bound| check_set(&bound.domain))
                && expr_is_unprimed(element, environment, scope, depth + 1)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if matches!(
            operator.kind,
            OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference
        ) =>
        {
            check_set(left) && check_set(right)
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::PowerSet => {
            check_set(operand)
        }
        ExprKind::If { .. } | ExprKind::Case { .. } => {
            branch_is_guaranteed_pure_set(expr, dctx, scope, depth)
        }
        ExprKind::Let { definitions, body } => {
            let let_scope = scope.with_definitions(definitions);
            expr_is_guaranteed_pure_set(body, environment, &let_scope, native, depth + 1)
        }
        _ => named_expr_is_guaranteed_pure_set(expr, environment, scope, native, depth),
    }
}

fn branch_is_guaranteed_pure_set<'ast, 'src>(
    expr: &'ast Expr<'src>,
    dctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    let check_set = |sub: &'ast Expr<'src>| {
        expr_is_guaranteed_pure_set(sub, dctx.env, scope, dctx.native, depth)
    };
    match &expr.kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_is_unprimed(condition, dctx.env, scope, depth)
                && guard_is_branch_free(condition, dctx, scope, depth)
                && check_set(then_branch)
                && check_set(else_branch)
        }
        ExprKind::Case {
            arms,
            other: Some(other),
        } => {
            arms.iter().all(|arm| {
                expr_is_unprimed(&arm.condition, dctx.env, scope, depth)
                    && guard_is_branch_free(&arm.condition, dctx, scope, depth)
                    && check_set(&arm.value)
            }) && check_set(other)
        }
        _ => false,
    }
}

fn named_expr_is_guaranteed_pure_set<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> bool {
    let target = match &expr.kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => Some((name.text, Some(*slot), arguments.as_slice())),
        ExprKind::Call { name, arguments } => Some((name.text, None, arguments.as_slice())),
        ExprKind::GlobalRead { name, slot } => Some((*name, Some(*slot), &[][..])),
        ExprKind::Identifier(name) => Some((*name, None, &[][..])),
        _ => None,
    };
    target.is_some_and(|(name, slot, arguments)| {
        scope.lookup(name).is_none()
            && call_is_guaranteed_pure_set(
                (name, slot, arguments),
                environment,
                scope,
                native,
                depth,
            )
    })
}

fn call_is_guaranteed_pure_set<'ast, 'src>(
    (name, slot, arguments): (&'src str, Option<usize>, &'ast [Expr<'src>]),
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> bool {
    let Some(op) = resolve_global_operator(environment, name, slot) else {
        return false;
    };
    if !op.scope.is_empty() {
        return false;
    }
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    if parameters.len() != arguments.len()
        || !parameters
            .iter()
            .all(|param| matches!(param, Parameter::Value(_)))
        || !arguments
            .iter()
            .all(|arg| expr_is_unprimed(arg, environment, scope, depth))
    {
        return false;
    }
    let mut call_scope = Scope::default();
    for (param, arg) in parameters.iter().zip(arguments.iter()) {
        if let ExprKind::Identifier(arg_name) = &strip_groups(arg).kind
            && let Some(Lookup::Binding(Binding::Value(val))) = scope.lookup(arg_name)
        {
            call_scope = call_scope.extend_one(param.name(), Binding::Value(val.clone()));
        }
    }
    expr_is_guaranteed_pure_set(body, environment, &call_scope, native, depth + 1)
}

pub(super) fn is_trivial_exists_arg(
    expr: &Expr<'_>,
    bound_names: &[&str],
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Group(inner) => is_trivial_exists_arg(inner, bound_names, environment, scope),
        ExprKind::Identifier(name) => {
            bound_names.contains(name)
                || matches!(scope.lookup(name), Some(Lookup::Binding(Binding::Value(_))))
                || (scope.lookup(name).is_none() && environment.constant(name).is_some())
        }
        ExprKind::GlobalRead { name, .. } => {
            scope.lookup(name).is_none() && environment.constant(name).is_some()
        }
        _ => false,
    }
}

pub(crate) fn expr_avoids_names(expr: &Expr<'_>, forbidden: &[&str]) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Identifier(name)
        | ExprKind::StateRead { name, .. }
        | ExprKind::GlobalRead { name, .. } => !forbidden.contains(name),
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_avoids_names(inner, forbidden),
        ExprKind::Binary { left, right, .. } => {
            expr_avoids_names(left, forbidden) && expr_avoids_names(right, forbidden)
        }
        ExprKind::Index { target, arguments } => {
            expr_avoids_names(target, forbidden)
                && arguments
                    .iter()
                    .all(|arg| expr_avoids_names(arg, forbidden))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            items.iter().all(|item| expr_avoids_names(item, forbidden))
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_avoids_names(condition, forbidden)
                && expr_avoids_names(then_branch, forbidden)
                && expr_avoids_names(else_branch, forbidden)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|item| expr_avoids_names(&item.operand, forbidden)),
        ExprKind::Call { name, arguments }
        | ExprKind::GlobalCall {
            name, arguments, ..
        } => {
            !forbidden.contains(&name.text)
                && arguments
                    .iter()
                    .all(|arg| expr_avoids_names(arg, forbidden))
        }
        _ => false,
    }
}
