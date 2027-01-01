//! Straight-line deterministic (`DirectOp`) action compiler.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span};
use diodor_values::Native;

use crate::environment::{Binding, Scope, Target};
use crate::{Environment, Parameter};

use super::super::compiled_fast::{CompiledGuard, FastRhs, compile_guard, compile_rhs};
use super::super::ways::any_branches;
use super::analysis::{
    expr_avoids_names, expr_is_unprimed, expr_uses_only_assigned_primes, mark_unchanged,
    peel_primed_slot,
};
use super::guards::guard_is_branch_free;
use super::{
    DirectCall, DirectCase, DirectCaseArm, DirectIf, DirectLet, DirectOp, nullary_global_body,
    strip_groups,
};

/// The variables that `UNCHANGED` gives a value.
#[derive(Clone, Debug, Default)]
pub(crate) struct Kept {
    slots: Vec<bool>,
    /// Whether an `UNCHANGED` was taken from behind the expression, where TLC
    /// evaluates it last.
    pub(super) later: bool,
}

impl Kept {
    pub(crate) fn none(variables: usize) -> Self {
        Self {
            slots: vec![false; variables],
            later: false,
        }
    }

    /// Whether every variable has a value before what follows. TLC then tests
    /// each condition, and a disjunction stops at the first part that holds.
    pub(super) fn completes(&self, assigned: &[bool]) -> bool {
        !self.later
            && self
                .slots
                .iter()
                .zip(assigned)
                .all(|(kept, assigned)| *kept || *assigned)
    }
}

impl std::ops::Deref for Kept {
    type Target = [bool];

    fn deref(&self) -> &[bool] {
        &self.slots
    }
}

impl std::ops::DerefMut for Kept {
    fn deref_mut(&mut self) -> &mut [bool] {
        &mut self.slots
    }
}

pub(crate) enum BoundDomain {
    Dynamic,
    Static(Vec<diodor_values::Value>),
}

#[derive(Clone, Copy)]
pub(crate) struct DirectCtx<'a, 'order, 'ast, 'src> {
    pub(crate) env: &'a Environment<'ast, 'src>,
    pub(crate) native: Native<'order>,
    pub(crate) bound_domains: &'a [(&'src str, BoundDomain)],
    pub(crate) allow_exists_count: bool,
}

pub(crate) fn compile_direct<'ast, 'src>(
    body: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    outer_unchanged: &Kept,
) -> Option<(Option<&'ast Expr<'src>>, Vec<DirectOp<'ast, 'src>>)> {
    let var_count = ctx.env.variables.len();
    if var_count == 0 {
        return None;
    }
    let mut ops = Vec::new();
    let mut assigned = vec![false; var_count];
    let mut unchanged = outer_unchanged.clone();
    if !collect_direct_ops(body, ctx, scope, &mut ops, &mut assigned, &mut unchanged, 0) {
        return None;
    }
    if !(0..var_count).all(|i| assigned[i] || unchanged[i]) {
        return None;
    }
    let leading_guard = extract_leading_direct_guard(&mut ops);
    Some((leading_guard, ops))
}

pub(super) fn extract_leading_direct_guard<'ast, 'src>(
    ops: &mut Vec<DirectOp<'ast, 'src>>,
) -> Option<&'ast Expr<'src>> {
    match ops.first_mut() {
        Some(DirectOp::Guard(guard)) => {
            let expr = guard.expr;
            ops.remove(0);
            Some(expr)
        }
        Some(DirectOp::Let(let_op)) => {
            let let_names = local_definition_names(let_op.definitions)?;
            let DirectOp::Guard(guard) = let_op.ops.first()? else {
                return None;
            };
            if !expr_avoids_names(guard.expr, &let_names) {
                return None;
            }
            let expr = guard.expr;
            let_op.ops.remove(0);
            Some(expr)
        }
        _ => None,
    }
}

pub(super) fn local_definition_names<'src>(
    definitions: &[diodor_syntax::LocalDefinition<'src>],
) -> Option<Vec<&'src str>> {
    let mut names = Vec::with_capacity(definitions.len());
    for def in definitions {
        match &def.kind {
            diodor_syntax::LocalDefinitionKind::Operator {
                name: diodor_syntax::OperatorName::Named(name),
                ..
            }
            | diodor_syntax::LocalDefinitionKind::Function { name, .. } => names.push(name.text),
            diodor_syntax::LocalDefinitionKind::Recursive(items) => {
                for item in items {
                    let diodor_syntax::OperatorName::Named(name) = item.name else {
                        return None;
                    };
                    names.push(name.text);
                }
            }
            diodor_syntax::LocalDefinitionKind::Operator { .. }
            | diodor_syntax::LocalDefinitionKind::Instance { .. } => return None,
        }
    }
    Some(names)
}

pub(super) fn specialize_direct_ops<'ast, 'src>(
    ops: &mut [DirectOp<'ast, 'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) {
    specialize_direct_ops_with_forbidden(ops, &[], environment, scope, native);
}

pub(super) fn specialize_direct_ops_with_forbidden<'ast, 'src>(
    ops: &mut [DirectOp<'ast, 'src>],
    forbidden: &[&str],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) {
    for op in ops {
        specialize_direct_op(op, forbidden, environment, scope, native);
    }
}

fn specialize_direct_op<'ast, 'src>(
    op: &mut DirectOp<'ast, 'src>,
    forbidden: &[&str],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) {
    let can_specialize =
        |expr: &Expr<'_>| forbidden.is_empty() || expr_avoids_names(expr, forbidden);
    match op {
        DirectOp::Guard(guard) if can_specialize(guard.expr) => {
            *guard = compile_guard(guard.expr, environment, scope, native);
        }
        DirectOp::Assign {
            rhs,
            fast,
            reads_primed,
            ..
        } if !*reads_primed && can_specialize(rhs) => {
            *fast = compile_rhs(rhs, environment, scope, native);
        }
        DirectOp::UnionSingleton {
            elem,
            fast,
            cache_id,
            ..
        } if can_specialize(elem) => {
            *fast = compile_rhs(elem, environment, scope, native);
            if forbidden.is_empty() && matches!(fast, FastRhs::Const(_) | FastRhs::ConstArc(_)) {
                *cache_id = super::super::compiled_fast::next_union_cache_id();
            }
        }
        DirectOp::Let(let_op) if !let_op.reads_primed => {
            let inner = if forbidden.is_empty() {
                &let_op.scope
            } else {
                scope
            };
            specialize_direct_ops_with_forbidden(
                &mut let_op.ops,
                forbidden,
                environment,
                inner,
                native,
            );
        }
        DirectOp::If(if_op) => {
            if !if_op.reads_primed && can_specialize(if_op.condition.expr) {
                if_op.condition = compile_guard(if_op.condition.expr, environment, scope, native);
            }
            for branch in [&mut if_op.then_ops, &mut if_op.else_ops] {
                specialize_direct_ops_with_forbidden(branch, forbidden, environment, scope, native);
            }
        }
        DirectOp::Case(case_op) => {
            specialize_direct_case(case_op, forbidden, environment, scope, native);
        }
        DirectOp::Call(call_op) => specialize_direct_call(call_op, environment, native),
        _ => {}
    }
}

fn specialize_direct_call<'ast, 'src>(
    call_op: &mut DirectCall<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
    native: Native<'_>,
) {
    let param_names: Vec<&str> = call_op.parameters.iter().map(Parameter::name).collect();
    specialize_direct_ops_with_forbidden(
        &mut call_op.ops,
        &param_names,
        environment,
        &Scope::default(),
        native,
    );
}

fn specialize_direct_case<'ast, 'src>(
    case_op: &mut DirectCase<'ast, 'src>,
    forbidden: &[&str],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) {
    let can_specialize =
        |expr: &Expr<'_>| forbidden.is_empty() || expr_avoids_names(expr, forbidden);
    for arm in &mut case_op.arms {
        if can_specialize(arm.condition.expr) {
            arm.condition = compile_guard(arm.condition.expr, environment, scope, native);
        }
        specialize_direct_ops_with_forbidden(&mut arm.ops, forbidden, environment, scope, native);
    }
    if let Some(other_ops) = &mut case_op.other {
        specialize_direct_ops_with_forbidden(other_ops, forbidden, environment, scope, native);
    }
}

pub(super) fn collect_direct_ops<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match &expr.kind {
        ExprKind::Group(inner) => {
            collect_direct_ops(inner, ctx, scope, ops, assigned, unchanged, depth)
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => items.iter().all(|item| {
            collect_direct_ops(&item.operand, ctx, scope, ops, assigned, unchanged, depth)
        }),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            collect_direct_ops(left, ctx, scope, ops, assigned, unchanged, depth)
                && collect_direct_ops(right, ctx, scope, ops, assigned, unchanged, depth)
        }
        _ => collect_direct_atom(expr, ctx, scope, ops, assigned, unchanged, depth),
    }
}

fn collect_direct_atom<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    if unchanged.completes(assigned) && is_unprimed_test(expr, ctx.env, scope, depth) {
        ops.push(unspecialized_guard(expr));
        return true;
    }
    match &expr.kind {
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Unchanged => {
            mark_unchanged(operand, ctx.env, scope, assigned, unchanged, 0)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Equal
            && let Some(slot) = peel_primed_slot(left, ctx.env, scope) =>
        {
            collect_direct_assign(
                (slot, right),
                ctx.env,
                scope,
                ops,
                assigned,
                unchanged,
                depth,
            )
        }
        ExprKind::Let { .. } | ExprKind::If { .. } | ExprKind::Case { .. } => {
            collect_direct_control(expr, ctx, scope, ops, assigned, unchanged, depth)
        }
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } if ctx.allow_exists_count => {
            if collect_exists_count_op(bounds, body, ctx, scope, ops, depth) {
                true
            } else if expr_is_unprimed(expr, ctx.env, scope, depth)
                && exists_body_is_countable(expr, ctx, scope, depth)
            {
                ops.push(DirectOp::WitnessCount(expr));
                true
            } else {
                false
            }
        }
        ExprKind::Call { .. } | ExprKind::GlobalCall { .. }
            if ctx.allow_exists_count
                && expr_is_unprimed(expr, ctx.env, scope, depth)
                && !guard_is_branch_free(expr, ctx, scope, depth)
                && exists_body_is_countable(expr, ctx, scope, depth) =>
        {
            ops.push(DirectOp::WitnessCount(expr));
            true
        }
        _ => collect_direct_fallback(expr, ctx, scope, ops, assigned, unchanged, depth),
    }
}

const fn unspecialized_guard<'ast, 'src>(expr: &'ast Expr<'src>) -> DirectOp<'ast, 'src> {
    DirectOp::Guard(CompiledGuard {
        expr,
        kind: super::super::compiled_fast::GuardKind::Expr,
    })
}

/// Whether a condition on the current state can hold in several ways, each of
/// which makes a successor while a variable has no value yet.
fn is_unprimed_test<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    let has_alternatives = match &expr.kind {
        ExprKind::Binary { operator, .. } => {
            matches!(operator.kind, OperatorKind::Or | OperatorKind::Implies)
        }
        ExprKind::Junction { kind, .. } => matches!(kind, OperatorKind::Or),
        ExprKind::Quantifier { kind, .. } => matches!(kind, QuantifierKind::Exists),
        ExprKind::Call { .. } | ExprKind::GlobalCall { .. } | ExprKind::Action { .. } => true,
        _ => false,
    };
    has_alternatives && expr_is_unprimed(expr, environment, scope, depth)
}

fn collect_direct_control<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::Let { definitions, body } => collect_direct_let(
            (definitions, body),
            ctx,
            scope,
            ops,
            assigned,
            unchanged,
            depth,
        ),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => collect_direct_if(
            (condition, then_branch, else_branch),
            ctx,
            scope,
            ops,
            assigned,
            unchanged,
            depth,
        ),
        ExprKind::Case { arms, other } => collect_direct_case(
            (expr.span, arms, other.as_deref()),
            ctx,
            scope,
            ops,
            assigned,
            unchanged,
            depth,
        ),
        _ => false,
    }
}

fn collect_exists_count_op<'ast, 'src>(
    bounds: &'ast [diodor_syntax::Bound<'src>],
    body: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    depth: usize,
) -> bool {
    let [bound] = bounds else { return false };
    let diodor_syntax::Binder::Names(names) = &bound.binder else {
        return false;
    };
    let [var] = names.as_slice() else {
        return false;
    };
    if !expr_is_unprimed(&bound.domain, ctx.env, scope, depth) {
        return false;
    }
    let probe_scope = scope.extend_one(var.text, Binding::Value(diodor_values::Value::bool(false)));
    if !expr_is_unprimed(body, ctx.env, &probe_scope, depth + 1) {
        return false;
    }
    let inner_bounds = [(var.text, BoundDomain::Dynamic)];
    let inner_ctx = DirectCtx {
        env: ctx.env,
        native: ctx.native,
        bound_domains: &inner_bounds,
        allow_exists_count: false,
    };
    if !exists_body_is_countable(body, inner_ctx, &probe_scope, depth + 1) {
        return false;
    }
    ops.push(DirectOp::ExistsCount {
        binder: var.text,
        domain: &bound.domain,
        predicate: body,
    });
    true
}

fn exists_body_is_countable<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    if depth > 10 {
        return false;
    }
    if guard_is_branch_free(expr, ctx, scope, depth) {
        return true;
    }
    match &strip_groups(expr).kind {
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } => {
            let mut bindings = Vec::new();
            for bound in bounds {
                let diodor_syntax::Binder::Names(names) = &bound.binder else {
                    return false;
                };
                if names.is_empty() || !expr_is_unprimed(&bound.domain, ctx.env, scope, depth) {
                    return false;
                }
                for name in names {
                    bindings.push((name.text, Binding::Value(diodor_values::Value::bool(false))));
                }
            }
            let inner_scope = scope.extend(bindings);
            if !expr_is_unprimed(body, ctx.env, &inner_scope, depth + 1) {
                return false;
            }
            let inner_ctx = DirectCtx {
                bound_domains: &[],
                allow_exists_count: false,
                ..ctx
            };
            exists_body_is_countable(body, inner_ctx, &inner_scope, depth + 1)
        }
        ExprKind::Call { name, arguments } => {
            call_body_is_countable(name.text, None, arguments, ctx, scope, depth)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => call_body_is_countable(name.text, Some(*slot), arguments, ctx, scope, depth),
        _ => false,
    }
}

fn call_body_is_countable<'ast, 'src>(
    name: &'src str,
    slot: Option<usize>,
    arguments: &'ast [Expr<'src>],
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    if any_branches(arguments, ctx.env, scope)
        || !arguments
            .iter()
            .all(|a| expr_is_unprimed(a, ctx.env, scope, depth))
    {
        return false;
    }
    let closure = match scope.lookup(name) {
        Some(crate::operators::Lookup::Operator(c)) => c,
        Some(_) => return false,
        None => {
            let Some(c) = slot
                .and_then(|s| ctx.env.global_slot(name, s))
                .and_then(|b| b.operator.as_ref())
                .or_else(|| ctx.env.operator(name))
            else {
                return false;
            };
            std::borrow::Cow::Borrowed(c)
        }
    };
    let Target::Definition { parameters, body } = closure.target else {
        return false;
    };
    if parameters.len() != arguments.len() {
        return false;
    }
    let mut param_bindings = Vec::with_capacity(parameters.len());
    for param in parameters.iter() {
        let Parameter::Value(pname) = param else {
            return false;
        };
        param_bindings.push((pname, Binding::Value(diodor_values::Value::bool(false))));
    }
    let call_scope = closure.scope.extend(param_bindings);
    let inner_ctx = DirectCtx {
        bound_domains: &[],
        allow_exists_count: false,
        ..ctx
    };
    exists_body_is_countable(body, inner_ctx, &call_scope, depth + 1)
}

fn collect_direct_assign<'ast, 'src>(
    (slot, right): (usize, &'ast Expr<'src>),
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &[bool],
    depth: usize,
) -> bool {
    if assigned[slot] || unchanged[slot] {
        return false;
    }
    let reads_primed = if expr_is_unprimed(right, environment, scope, depth) {
        false
    } else if expr_uses_only_assigned_primes(right, environment, scope, assigned, unchanged, depth)
    {
        true
    } else {
        return false;
    };
    assigned[slot] = true;
    if !reads_primed && let Some(elem) = match_slot_union_singleton(right, slot, environment, scope)
    {
        ops.push(DirectOp::UnionSingleton {
            slot,
            elem,
            fast: FastRhs::Expr,
            cache_id: 0,
        });
        return true;
    }
    ops.push(DirectOp::Assign {
        slot,
        rhs: right,
        fast: FastRhs::Expr,
        reads_primed,
    });
    true
}

fn match_slot_union_singleton<'ast, 'src>(
    rhs: &'ast Expr<'src>,
    slot: usize,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(rhs).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Union {
        return None;
    }
    let matches_slot = |e: &Expr<'_>| match &strip_groups(e).kind {
        ExprKind::StateRead { name, slot: s } => {
            *s == slot && scope.lookup(name).is_none() && environment.matches_state_read(name, *s)
        }
        ExprKind::Identifier(name) => {
            scope.lookup(name).is_none() && environment.variables.slot(name) == Some(slot)
        }
        _ => false,
    };
    let singleton_elem = |e: &'ast Expr<'src>| match &strip_groups(e).kind {
        ExprKind::Set(items) => match items.as_slice() {
            [item] => Some(item),
            _ => None,
        },
        _ => None,
    };
    if matches_slot(left) {
        singleton_elem(right)
    } else if matches_slot(right) {
        singleton_elem(left)
    } else {
        None
    }
}

fn collect_direct_fallback<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    if let Some(body) = nullary_global_body_for_expr(expr, ctx.env, scope) {
        return collect_direct_ops(body, ctx, scope, ops, assigned, unchanged, depth + 1);
    }
    if expr_is_unprimed(expr, ctx.env, scope, depth) {
        if guard_is_branch_free(expr, ctx, scope, depth) {
            ops.push(DirectOp::Guard(CompiledGuard {
                expr,
                kind: super::super::compiled_fast::GuardKind::Expr,
            }));
            return true;
        }
        if ctx.allow_exists_count && collect_or_count_op(expr, ctx, scope, ops, depth) {
            return true;
        }
    }
    collect_direct_call(expr, ctx, scope, ops, assigned, unchanged, depth)
}

fn collect_or_count_op<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    depth: usize,
) -> bool {
    let stripped = strip_groups(expr);
    let (guard, target) = match &stripped.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Implies => {
            if !guard_is_branch_free(left, ctx, scope, depth + 1) {
                return false;
            }
            (Some(left.as_ref()), strip_groups(right))
        }
        _ => (None, stripped),
    };
    let mut branches = Vec::new();
    collect_flat_or_branches(target, &mut branches);
    if branches.len() < 2
        || !branches
            .iter()
            .all(|b| guard_is_branch_free(b, ctx, scope, depth + 1))
    {
        return false;
    }
    ops.push(DirectOp::OrCount {
        guard,
        branches: branches.into_boxed_slice(),
    });
    true
}

fn collect_flat_or_branches<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => {
            for item in items {
                collect_flat_or_branches(&item.operand, out);
            }
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            collect_flat_or_branches(left, out);
            collect_flat_or_branches(right, out);
        }
        _ => out.push(expr),
    }
}

fn resolve_direct_call_target<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> Option<(
    crate::environment::Parameters<'ast, 'src>,
    &'ast Expr<'src>,
    &'ast [Expr<'src>],
)> {
    let (op_name, slot, arguments) = match &expr.kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if scope.lookup(name.text).is_none() => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } if scope.lookup(name.text).is_none() => {
            (name.text, None, arguments.as_slice())
        }
        _ => return None,
    };
    if arguments.is_empty() {
        return None;
    }
    let closure = global_operator_without_constant(op_name, slot, environment)?;
    if !closure.scope.is_empty() {
        return None;
    }
    let Target::Definition { parameters, body } = closure.target else {
        return None;
    };
    if parameters.len() != arguments.len()
        || !parameters
            .iter()
            .all(|param| matches!(param, Parameter::Value(_)))
        || !arguments
            .iter()
            .all(|arg| expr_is_unprimed(arg, environment, scope, depth))
    {
        return None;
    }
    Some((parameters, body, arguments))
}

fn collect_direct_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    let Some((parameters, body, arguments)) =
        resolve_direct_call_target(expr, ctx.env, scope, depth)
    else {
        return false;
    };
    // The parameters are compiled as values.
    if any_branches(arguments, ctx.env, scope) {
        return false;
    }
    if parameters.len() == 1
        && let Some(Parameter::Value(param_name)) = parameters.iter().next()
        && let Some(target_slot) = match_union_singleton_helper(body, param_name, ctx.env)
        && !assigned[target_slot]
        && !unchanged[target_slot]
    {
        assigned[target_slot] = true;
        ops.push(DirectOp::UnionSingleton {
            slot: target_slot,
            elem: &arguments[0],
            fast: FastRhs::Expr,
            cache_id: 0,
        });
        return true;
    }
    let probe_scope = Scope::default().extend(
        parameters
            .iter()
            .map(|p| (p.name(), Binding::Value(diodor_values::Value::bool(false)))),
    );
    let call_bounds: Vec<(&'src str, BoundDomain)> = parameters
        .iter()
        .map(|p| (p.name(), BoundDomain::Dynamic))
        .collect();
    let call_ctx = DirectCtx {
        env: ctx.env,
        native: ctx.native,
        bound_domains: &call_bounds,
        allow_exists_count: false,
    };
    let mut call_ops = Vec::new();
    if !collect_direct_ops(
        body,
        call_ctx,
        &probe_scope,
        &mut call_ops,
        assigned,
        unchanged,
        depth + 1,
    ) {
        return false;
    }
    ops.push(DirectOp::Call(Box::new(DirectCall {
        parameters,
        arguments,
        ops: call_ops,
    })));
    true
}

fn global_operator_without_constant<'e, 'ast, 'src>(
    name: &str,
    slot: Option<usize>,
    environment: &'e Environment<'ast, 'src>,
) -> Option<&'e crate::OperatorClosure<'ast, 'src>> {
    if let Some(slot) = slot {
        let binding = environment.global_slot(name, slot)?;
        if binding.constant.is_some() {
            return None;
        }
        binding.operator.as_ref()
    } else {
        if environment.constant(name).is_some() {
            return None;
        }
        environment.operator(name)
    }
}

fn collect_direct_let<'ast, 'src>(
    let_expr: (
        &'ast [diodor_syntax::LocalDefinition<'src>],
        &'ast Expr<'src>,
    ),
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    let (definitions, body) = let_expr;
    let let_scope = scope.with_definitions(definitions);
    let mut reads_primed = false;
    for def in definitions {
        let diodor_syntax::LocalDefinitionKind::Operator {
            parameters, body, ..
        } = &def.kind
        else {
            return false;
        };
        if !parameters.is_empty() {
            return false;
        }
        if !expr_is_unprimed(body, ctx.env, &let_scope, depth + 1) {
            if !expr_uses_only_assigned_primes(
                body,
                ctx.env,
                &let_scope,
                assigned,
                unchanged,
                depth + 1,
            ) {
                return false;
            }
            reads_primed = true;
        }
    }
    let mut inner_ops = Vec::new();
    if !collect_direct_ops(
        body,
        ctx,
        &let_scope,
        &mut inner_ops,
        assigned,
        unchanged,
        depth + 1,
    ) {
        return false;
    }
    ops.push(DirectOp::Let(Box::new(DirectLet {
        definitions,
        scope: let_scope,
        ops: inner_ops,
        reads_primed,
    })));
    true
}

fn collect_direct_if<'ast, 'src>(
    (condition, then_branch, else_branch): (&'ast Expr<'src>, &'ast Expr<'src>, &'ast Expr<'src>),
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    let reads_primed = if expr_is_unprimed(condition, ctx.env, scope, depth) {
        false
    } else if expr_uses_only_assigned_primes(condition, ctx.env, scope, assigned, unchanged, depth)
    {
        true
    } else {
        return false;
    };
    let (mut ta, mut tu, mut then_ops) = (assigned.to_vec(), unchanged.clone(), Vec::new());
    let (mut ea, mut eu, mut else_ops) = (assigned.to_vec(), unchanged.clone(), Vec::new());
    if !collect_direct_ops(
        then_branch,
        ctx,
        scope,
        &mut then_ops,
        &mut ta,
        &mut tu,
        depth + 1,
    ) || !collect_direct_ops(
        else_branch,
        ctx,
        scope,
        &mut else_ops,
        &mut ea,
        &mut eu,
        depth + 1,
    ) || !merge_branch_coverage((&ta, &tu), (&ea, &eu), assigned, unchanged)
    {
        return false;
    }
    ops.push(DirectOp::If(Box::new(DirectIf {
        condition: CompiledGuard {
            expr: condition,
            kind: super::super::compiled_fast::GuardKind::Expr,
        },
        then_ops,
        else_ops,
        reads_primed,
    })));
    true
}

fn merge_branch_coverage(
    (a_assigned, a_unchanged): (&[bool], &[bool]),
    (b_assigned, b_unchanged): (&[bool], &[bool]),
    out_assigned: &mut [bool],
    out_unchanged: &mut Kept,
) -> bool {
    for i in 0..out_assigned.len() {
        if (a_assigned[i] || a_unchanged[i]) != (b_assigned[i] || b_unchanged[i]) {
            return false;
        }
    }
    for i in 0..out_assigned.len() {
        out_assigned[i] = a_assigned[i] || b_assigned[i];
        out_unchanged[i] = a_unchanged[i] || b_unchanged[i];
    }
    true
}

fn collect_direct_case<'ast, 'src>(
    (span, arms, other): (
        Span,
        &'ast [diodor_syntax::CaseArm<'src>],
        Option<&'ast Expr<'src>>,
    ),
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
    depth: usize,
) -> bool {
    if arms.is_empty() {
        return false;
    }
    let mut compiled_arms = Vec::with_capacity(arms.len());
    let mut merged: Option<(Vec<bool>, Kept)> = None;
    for arm in arms {
        if !expr_is_unprimed(&arm.condition, ctx.env, scope, depth) {
            return false;
        }
        let Some(arm_ops) = collect_and_merge_branch(
            &arm.value,
            ctx,
            scope,
            (assigned, unchanged),
            &mut merged,
            depth,
        ) else {
            return false;
        };
        compiled_arms.push(DirectCaseArm {
            condition: CompiledGuard {
                expr: &arm.condition,
                kind: super::super::compiled_fast::GuardKind::Expr,
            },
            ops: arm_ops,
        });
    }
    let compiled_other = match other {
        Some(other_expr) => Some(
            match collect_and_merge_branch(
                other_expr,
                ctx,
                scope,
                (assigned, unchanged),
                &mut merged,
                depth,
            ) {
                Some(other_ops) => other_ops,
                None => return false,
            },
        ),
        None => None,
    };
    let Some((final_assigned, final_unchanged)) = merged else {
        return false;
    };
    assigned.copy_from_slice(&final_assigned);
    *unchanged = final_unchanged;
    ops.push(DirectOp::Case(Box::new(DirectCase {
        span,
        arms: compiled_arms,
        other: compiled_other,
    })));
    true
}

fn collect_and_merge_branch<'ast, 'src>(
    branch_expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    (base_assigned, base_unchanged): (&[bool], &Kept),
    merged: &mut Option<(Vec<bool>, Kept)>,
    depth: usize,
) -> Option<Vec<DirectOp<'ast, 'src>>> {
    let mut branch_assigned = base_assigned.to_vec();
    let mut branch_unchanged = base_unchanged.clone();
    let mut branch_ops = Vec::new();
    if !collect_direct_ops(
        branch_expr,
        ctx,
        scope,
        &mut branch_ops,
        &mut branch_assigned,
        &mut branch_unchanged,
        depth + 1,
    ) {
        return None;
    }
    if let Some((ma, mu)) = merged {
        let prev_a = ma.clone();
        let prev_u = mu.clone();
        if !merge_branch_coverage(
            (&prev_a, &prev_u),
            (&branch_assigned, &branch_unchanged),
            ma,
            mu,
        ) {
            return None;
        }
    } else {
        *merged = Some((branch_assigned, branch_unchanged));
    }
    Some(branch_ops)
}

pub(super) fn nullary_global_body_for_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<&'ast Expr<'src>> {
    match &expr.kind {
        ExprKind::GlobalRead { name, slot } if scope.lookup(name).is_none() => {
            nullary_global_body(name, Some(*slot), environment)
        }
        ExprKind::Identifier(name)
            if scope.lookup(name).is_none() && environment.variables.slot(name).is_none() =>
        {
            nullary_global_body(name, None, environment)
        }
        _ => None,
    }
}

fn match_union_singleton_helper(
    body: &Expr<'_>,
    param_name: &str,
    environment: &Environment<'_, '_>,
) -> Option<usize> {
    let empty_scope = Scope::default();
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(body).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let slot = peel_primed_slot(left, environment, &empty_scope)?;
    let ExprKind::Binary {
        left: u_left,
        operator: u_op,
        right: u_right,
    } = &strip_groups(right).kind
    else {
        return None;
    };
    if u_op.kind != OperatorKind::Union {
        return None;
    }
    let matches_slot = |e: &Expr<'_>| match &strip_groups(e).kind {
        ExprKind::StateRead { name, slot: s } => {
            *s == slot && environment.matches_state_read(name, *s)
        }
        ExprKind::Identifier(name) => {
            *name != param_name && environment.variables.slot(name) == Some(slot)
        }
        _ => false,
    };
    let matches_param_set = |e: &Expr<'_>| {
        matches!(
            &strip_groups(e).kind,
            ExprKind::Set(items) if matches!(
                items.as_slice(),
                [item] if matches!(&strip_groups(item).kind, ExprKind::Identifier(n) if *n == param_name)
            )
        )
    };
    ((matches_slot(u_left) && matches_param_set(u_right))
        || (matches_param_set(u_left) && matches_slot(u_right)))
    .then_some(slot)
}
