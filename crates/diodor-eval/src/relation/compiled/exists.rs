//! Un-unrolled existential (`ExistsDirect`) and solver-VM compilation.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span};
use diodor_values::Native;

use crate::environment::{Binding, Scope, Target};
use crate::{Context, Environment, Evaluator, Parameter, ValueFrame};

use super::super::compiled_fast::{CompiledGuard, FastRhs};
use super::super::solve::Goal;
use super::super::ways::{Ways, ways};
use super::analysis::{
    domain_is_pure_static, expr_avoids_names, expr_is_unprimed, is_scope_independent,
    is_trivial_exists_arg, peel_primed_slot,
};
use super::direct::{
    BoundDomain, DirectCtx, Kept, collect_direct_ops, compile_direct, local_definition_names,
    specialize_direct_ops_with_forbidden,
};
use super::guards::guard_is_branch_free;
use super::{
    DirectOp, ExistsDirect, ExistsDomain, collect_and_conjuncts, resolve_global_operator,
    strip_groups,
};

type ExistsAnalysis<'ast, 'src> = (
    Option<&'ast Expr<'src>>,
    Option<(&'src str, &'src str, Span)>,
);

pub(super) fn analyze_hoistable_exists<'ast, 'src>(
    bounds: &'ast [diodor_syntax::Bound<'src>],
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> ExistsAnalysis<'ast, 'src> {
    let mut forbidden: Vec<&'src str> = Vec::new();
    for bound in bounds {
        match &bound.binder {
            diodor_syntax::Binder::Names(names) | diodor_syntax::Binder::Tuple { names, .. } => {
                forbidden.extend(names.iter().map(|n| n.text));
            }
        }
    }
    analyze_hoistable_inner(forbidden, body, environment, scope, native)
}

pub(super) fn analyze_hoistable_single_var<'ast, 'src>(
    bound_var: &'src str,
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> ExistsAnalysis<'ast, 'src> {
    analyze_hoistable_inner(vec![bound_var], body, environment, scope, native)
}

fn first_conjunct<'ast, 'src>(expr: &'ast Expr<'src>) -> Option<&'ast Expr<'src>> {
    match &strip_groups(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => items.first().map(|item| &item.operand),
        ExprKind::Binary { left, operator, .. } if operator.kind == OperatorKind::And => {
            Some(left.as_ref())
        }
        _ => None,
    }
}

fn analyze_hoistable_inner<'ast, 'src>(
    mut forbidden: Vec<&'src str>,
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> ExistsAnalysis<'ast, 'src> {
    let mut current = strip_groups(body);
    let mut matched_scope_params = false;
    let peeled_label = peel_exists_call(
        &mut current,
        &mut forbidden,
        &mut matched_scope_params,
        environment,
        scope,
    );
    if let ExprKind::Let {
        definitions,
        body: let_body,
    } = &current.kind
    {
        let Some(let_names) = local_definition_names(definitions) else {
            return (None, peeled_label);
        };
        forbidden.extend(let_names);
        current = strip_groups(let_body);
    }
    let mut guard = first_conjunct(current);
    if let Some(mut first_g) = guard {
        let mut inner_matched = false;
        let mut inner_forbidden = forbidden.clone();
        if peel_exists_call(
            &mut first_g,
            &mut inner_forbidden,
            &mut inner_matched,
            environment,
            scope,
        )
        .is_some()
            && let Some(nested) = first_conjunct(first_g)
        {
            forbidden = inner_forbidden;
            matched_scope_params = inner_matched;
            guard = Some(nested);
        }
    }
    let dctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &[],
        allow_exists_count: false,
    };
    let guard = guard.filter(|g| {
        expr_avoids_names(g, &forbidden)
            && (peeled_label.is_none() || matched_scope_params || is_scope_independent(g, scope))
            && expr_is_unprimed(g, environment, scope, 0)
            && guard_is_branch_free(g, dctx, scope, 0)
    });
    (guard, peeled_label)
}

fn peel_exists_call<'ast, 'src>(
    current: &mut &'ast Expr<'src>,
    forbidden: &mut Vec<&'src str>,
    matched_scope_params: &mut bool,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<(&'src str, &'src str, Span)> {
    let call_target = match &current.kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if scope.lookup(name.text).is_none() => {
            Some((name.text, Some(*slot), arguments.as_slice()))
        }
        ExprKind::Call { name, arguments } if scope.lookup(name.text).is_none() => {
            Some((name.text, None, arguments.as_slice()))
        }
        _ => None,
    };
    let (op_name, slot, arguments) = call_target?;
    let op = resolve_global_operator(environment, op_name, slot)?;
    if !op.scope.is_empty() {
        return None;
    }
    let Target::Definition {
        parameters,
        body: op_body,
    } = op.target
    else {
        return None;
    };
    if parameters.len() != arguments.len()
        || !parameters
            .iter()
            .all(|param| matches!(param, Parameter::Value(_)))
        || !arguments
            .iter()
            .all(|arg| is_trivial_exists_arg(arg, forbidden, environment, scope))
    {
        return None;
    }
    let mut same_scope_names: Vec<&'src str> = Vec::new();
    for (param, arg) in parameters.iter().zip(arguments.iter()) {
        let pname = param.name();
        let same_const = matches!(&strip_groups(arg).kind, ExprKind::Identifier(a) if *a == pname)
            && !forbidden.contains(&pname)
            && matches!(
                scope.lookup(pname),
                Some(crate::operators::Lookup::Binding(Binding::Value(_)))
            );
        if same_const {
            same_scope_names.push(pname);
        } else {
            forbidden.push(pname);
        }
    }
    *matched_scope_params = !same_scope_names.is_empty() && scope.all_names_in(&same_scope_names);
    *current = strip_groups(op_body);
    Some((op_name, op_name, op_body.span))
}

pub(super) fn try_compile_split_exists_direct<'ast, 'src>(
    (bound, bound_var, body): (
        &'ast diodor_syntax::Bound<'src>,
        &'src str,
        &'ast Expr<'src>,
    ),
    hoisted_guard: Option<&'ast Expr<'src>>,
    outer_unchanged: &Kept,
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<ExistsDirect<'ast, 'src>> {
    let fallback = Goal::SingleExists {
        var: bound_var,
        domain: &bound.domain,
        span: bound.span,
        body,
    };
    try_compile_single_exists_direct(
        (fallback, bound, bound_var, body),
        (hoisted_guard, true),
        outer_unchanged,
        (environment, scope, native),
    )
}

pub(super) fn try_compile_exists_direct<'ast, 'src>(
    expr: &'ast Expr<'src>,
    bounds: &'ast [diodor_syntax::Bound<'src>],
    body: &'ast Expr<'src>,
    (hoisted_guard, pure_static_domains): (Option<&'ast Expr<'src>>, bool),
    outer_unchanged: &Kept,
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<ExistsDirect<'ast, 'src>> {
    if let [bound] = bounds
        && let diodor_syntax::Binder::Names(names) = &bound.binder
        && let [bound_var] = names.as_slice()
    {
        return try_compile_single_exists_direct(
            (Goal::Expression(expr), bound, bound_var.text, body),
            (hoisted_guard, pure_static_domains),
            outer_unchanged,
            (environment, scope, native),
        );
    }
    try_compile_multi_exists_direct(
        (expr, bounds, body),
        hoisted_guard,
        outer_unchanged,
        (environment, scope, native),
    )
}

fn prepend_unhoisted_guard<'ast, 'src>(
    ops: &mut Vec<DirectOp<'ast, 'src>>,
    first_guard: Option<&'ast Expr<'src>>,
    hoisted_guard: Option<&'ast Expr<'src>>,
) {
    if let Some(guard) = first_guard
        && !hoisted_guard.is_some_and(|hoisted| std::ptr::eq(hoisted, guard))
    {
        ops.insert(
            0,
            DirectOp::Guard(CompiledGuard {
                expr: guard,
                kind: super::super::compiled_fast::GuardKind::Expr,
            }),
        );
    }
}

pub(super) fn is_powerset_domain_expr(expr: &Expr<'_>) -> bool {
    let dom = strip_groups(expr);
    if let ExprKind::Prefix { operator, .. } = &dom.kind
        && operator.kind == OperatorKind::PowerSet
    {
        return true;
    }
    if let ExprKind::Binary {
        left,
        operator,
        right,
    } = &dom.kind
        && operator.kind == OperatorKind::SetDifference
        && let ExprKind::Prefix { operator: ps, .. } = &strip_groups(left).kind
        && ps.kind == OperatorKind::PowerSet
        && let ExprKind::Set(items) = &strip_groups(right).kind
    {
        return items.len() == 1;
    }
    false
}

pub(super) fn is_single_powerset_bound(bounds: &[diodor_syntax::Bound<'_>]) -> bool {
    let [bound] = bounds else {
        return false;
    };
    let diodor_syntax::Binder::Names(names) = &bound.binder else {
        return false;
    };
    names.len() == 1 && is_powerset_domain_expr(&bound.domain)
}

fn compile_single_exists_multi_vm<'ast, 'src>(
    domain: &ExistsDomain<'ast, 'src>,
    domain_expr: &'ast Expr<'src>,
    bound_name: &'src str,
    global_body: bool,
    ops: &[DirectOp<'ast, 'src>],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<crate::vm::VmMultiAction> {
    let multi_bounds = if is_powerset_domain_expr(domain_expr) {
        crate::vm::MultiBounds::Dynamic {
            var: bound_name,
            domain: domain_expr,
            body_global: global_body,
        }
    } else {
        match domain {
            ExistsDomain::Static(values) => crate::vm::MultiBounds::Static {
                var: bound_name,
                values,
                body_global: global_body,
            },
            ExistsDomain::Dynamic { expr: dom_expr, .. } => crate::vm::MultiBounds::Dynamic {
                var: bound_name,
                domain: dom_expr,
                body_global: global_body,
            },
            ExistsDomain::Multi { bounds, .. } => crate::vm::MultiBounds::Ast(bounds),
        }
    };
    crate::vm::compile_multi_action(&[], &[], multi_bounds, ops, environment, scope, native)
}

fn try_compile_single_exists_direct<'ast, 'src>(
    (fallback, bound, bound_var, body): (
        Goal<'ast, 'src>,
        &'ast diodor_syntax::Bound<'src>,
        &'src str,
        &'ast Expr<'src>,
    ),
    (hoisted_guard, pure_static_domains): (Option<&'ast Expr<'src>>, bool),
    outer_unchanged: &Kept,
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<ExistsDirect<'ast, 'src>> {
    let (target_body, bound_name, global_body) =
        peel_exists_direct_body(body, bound_var, environment, scope);
    let base_scope = if global_body {
        Scope::default()
    } else {
        scope.clone()
    };
    let static_vals = pure_static_domains
        .then(|| materialize_static_domain(&bound.domain, bound.span, scope, environment, native))
        .flatten();
    let bound_dom = match &static_vals {
        Some(vals) if vals.len() <= 64 => BoundDomain::Static(vals.to_vec()),
        _ => BoundDomain::Dynamic,
    };
    let bound_domains = [(bound_name, bound_dom)];
    let probe_scope = base_scope.extend_one(
        bound_name,
        Binding::Value(diodor_values::Value::bool(false)),
    );
    let dctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &bound_domains,
        allow_exists_count: true,
    };
    let (first_guard, mut ops) = compile_direct(target_body, dctx, &probe_scope, outer_unchanged)?;
    prepend_unhoisted_guard(&mut ops, first_guard, hoisted_guard);
    specialize_direct_ops_with_forbidden(&mut ops, &[bound_name], environment, &base_scope, native);
    Some(finish_single_exists_direct(
        SingleExistsParts {
            fallback,
            bound,
            bound_name,
            global_body,
            static_vals,
            ops,
        },
        (environment, &base_scope, scope, native),
    ))
}

struct SingleExistsParts<'ast, 'src> {
    fallback: Goal<'ast, 'src>,
    bound: &'ast diodor_syntax::Bound<'src>,
    bound_name: &'src str,
    global_body: bool,
    static_vals: Option<std::sync::Arc<[diodor_values::Value]>>,
    ops: Vec<DirectOp<'ast, 'src>>,
}

fn finish_single_exists_direct<'ast, 'src>(
    parts: SingleExistsParts<'ast, 'src>,
    (environment, base_scope, scope, native): (
        &Environment<'ast, 'src>,
        &Scope<'ast, 'src>,
        &Scope<'ast, 'src>,
        Native<'_>,
    ),
) -> ExistsDirect<'ast, 'src> {
    let SingleExistsParts {
        fallback,
        bound,
        bound_name,
        global_body,
        static_vals,
        ops,
    } = parts;
    let has_repeat = ops_has_exists_count(&ops);
    let domain = static_vals.map_or(
        ExistsDomain::Dynamic {
            expr: &bound.domain,
            span: bound.span,
        },
        ExistsDomain::Static,
    );
    let vm_body = (!has_repeat)
        .then(|| {
            crate::vm::compile_exists_action(&ops, &[bound_name], environment, base_scope, native)
        })
        .flatten();
    let vm_multi = compile_single_exists_multi_vm(
        &domain,
        &bound.domain,
        bound_name,
        global_body,
        &ops,
        (environment, scope, native),
    );
    ExistsDirect {
        domain,
        bound_name,
        ops,
        fallback,
        global_body,
        has_repeat,
        vm_body,
        vm_multi,
    }
}

fn try_compile_multi_exists_direct<'ast, 'src>(
    (expr, bounds, body): (
        &'ast Expr<'src>,
        &'ast [diodor_syntax::Bound<'src>],
        &'ast Expr<'src>,
    ),
    hoisted_guard: Option<&'ast Expr<'src>>,
    outer_unchanged: &Kept,
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<ExistsDirect<'ast, 'src>> {
    if bounds.is_empty() {
        return None;
    }
    let (bound_names, bound_domains) = collect_bound_domains(bounds, environment, scope, native)?;
    if bound_names.len() < 2 {
        return None;
    }
    let probe_scope = scope.extend(
        bound_names
            .iter()
            .map(|&name| (name, Binding::Value(diodor_values::Value::bool(false)))),
    );
    let dctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &bound_domains,
        allow_exists_count: false,
    };
    let (first_guard, mut ops) = compile_direct(body, dctx, &probe_scope, outer_unchanged)?;
    prepend_unhoisted_guard(&mut ops, first_guard, hoisted_guard);
    specialize_direct_ops_with_forbidden(&mut ops, &bound_names, environment, scope, native);
    let vm_body = crate::vm::compile_exists_action(&ops, &bound_names, environment, scope, native);
    let vm_multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Ast(bounds),
        &ops,
        environment,
        scope,
        native,
    );
    Some(ExistsDirect {
        domain: ExistsDomain::Multi {
            bounds,
            bound_names: bound_names.into_boxed_slice(),
        },
        bound_name: "",
        ops,
        fallback: Goal::Expression(expr),
        global_body: false,
        has_repeat: false,
        vm_body,
        vm_multi,
    })
}

pub(super) fn ops_has_exists_count(ops: &[DirectOp<'_, '_>]) -> bool {
    ops.iter().any(|op| match op {
        DirectOp::ExistsCount { .. } | DirectOp::WitnessCount(_) | DirectOp::OrCount { .. } => true,
        DirectOp::Let(let_op) => ops_has_exists_count(&let_op.ops),
        DirectOp::If(if_op) => {
            ops_has_exists_count(&if_op.then_ops) || ops_has_exists_count(&if_op.else_ops)
        }
        DirectOp::Case(case_op) => {
            case_op.arms.iter().any(|a| ops_has_exists_count(&a.ops))
                || case_op.other.as_deref().is_some_and(ops_has_exists_count)
        }
        DirectOp::Call(call_op) => ops_has_exists_count(&call_op.ops),
        _ => false,
    })
}

pub(super) fn ops_needs_vm(ops: &[DirectOp<'_, '_>]) -> bool {
    ops.iter().any(|op| match op {
        DirectOp::Guard(g) => g.kind.contains_expr(),
        DirectOp::ExistsCount { .. }
        | DirectOp::WitnessCount(_)
        | DirectOp::OrCount { .. }
        | DirectOp::Call(_) => true,
        DirectOp::Let(let_op) => let_op.reads_primed || ops_needs_vm(&let_op.ops),
        DirectOp::Assign {
            fast, reads_primed, ..
        } => *reads_primed || matches!(fast, FastRhs::Expr),
        DirectOp::UnionSingleton { fast, .. } => matches!(fast, FastRhs::Expr),
        DirectOp::If(if_op) => {
            if_op.reads_primed
                || if_op.condition.kind.contains_expr()
                || ops_needs_vm(&if_op.then_ops)
                || ops_needs_vm(&if_op.else_ops)
        }
        DirectOp::Case(case_op) => {
            case_op
                .arms
                .iter()
                .any(|a| a.condition.kind.contains_expr() || ops_needs_vm(&a.ops))
                || case_op.other.as_deref().is_some_and(ops_needs_vm)
        }
    })
}

fn collect_solver_prefix_ops<'ast, 'src>(
    prefix: &[&'ast Expr<'src>],
    environment: &Environment<'ast, 'src>,
    let_scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    assigned: &mut [bool],
    unchanged: &mut Kept,
) -> Option<Vec<DirectOp<'ast, 'src>>> {
    let prefix_ctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &[],
        allow_exists_count: false,
    };
    let mut prefix_ops = Vec::new();
    for &c in prefix {
        if !collect_direct_ops(
            c,
            prefix_ctx,
            let_scope,
            &mut prefix_ops,
            assigned,
            unchanged,
            0,
        ) {
            return None;
        }
    }
    (!assigned.iter().any(|&a| a)).then_some(prefix_ops)
}

pub(super) fn try_compile_solver_multi_vm<'ast, 'src>(
    goal: Goal<'ast, 'src>,
    outer_unchanged: &Kept,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<crate::vm::VmMultiAction> {
    if !crate::vm::vm_enabled() || environment.variables.len() == 0 {
        return None;
    }
    let var_count = environment.variables.len();
    let assigned = vec![false; var_count];
    let plan = build_solver_multi_plan(
        goal,
        (&assigned, outer_unchanged),
        &[],
        (environment, scope, native),
        0,
    )?;
    crate::vm::compile_multi_plan(&plan, environment, scope, native)
}

fn build_solver_multi_plan<'ast, 'src>(
    goal: Goal<'ast, 'src>,
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    if depth > 4 {
        return None;
    }
    if let Goal::Expression(expr) = goal
        && let Some(plan) = build_bound_call_multi_plan(
            expr,
            (base_assigned, base_unchanged),
            bound_domains,
            (environment, scope, native),
            depth,
        )
    {
        return Some(plan);
    }
    let (lets, let_scope, conjuncts) = peel_solver_goal(goal, environment, scope)?;
    let mut assigned = base_assigned.to_vec();
    let mut unchanged = base_unchanged.clone();
    let end = super::exists_or::peel_trailing_unchanged(
        &conjuncts,
        environment,
        &let_scope,
        &assigned,
        &mut unchanged,
    );
    unchanged.later |= end < conjuncts.len();
    let (&last, prefix) = conjuncts[..end].split_last()?;
    if let Some(prefix_ops) = collect_solver_prefix_ops(
        prefix,
        environment,
        &let_scope,
        native,
        &mut assigned,
        &mut unchanged,
    ) && let Some(plan) = build_trailing_multi_plan(
        (&lets, prefix_ops, last),
        (&mut assigned, &mut unchanged),
        bound_domains,
        (environment, &let_scope, native),
        depth,
    ) {
        return Some(plan);
    }
    if let Some(plan) = build_mid_if_multi_plan(
        lets.clone(),
        &conjuncts,
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, &let_scope, native),
        depth,
    ) {
        return Some(plan);
    }
    super::exists_or::build_mid_or_multi_plan(
        lets,
        &conjuncts,
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, &let_scope, native),
        depth,
    )
}

fn build_trailing_multi_plan<'ast, 'src>(
    (lets, prefix_ops, last): (
        &[&'ast [diodor_syntax::LocalDefinition<'src>]],
        Vec<DirectOp<'ast, 'src>>,
        &'ast Expr<'src>,
    ),
    (assigned, unchanged): (&mut [bool], &mut Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, let_scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    match &strip_groups(last).kind {
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body: exists_body,
        } => build_multi_exists_plan(
            (lets.to_vec(), prefix_ops, bounds, exists_body),
            (assigned, unchanged),
            bound_domains,
            (environment, let_scope, native),
            depth,
        ),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } if expr_is_unprimed(condition, environment, let_scope, depth) => {
            let then_plan = build_multi_branch_plan(
                then_branch,
                (assigned, unchanged),
                bound_domains,
                (environment, let_scope, native),
                depth + 1,
            )?;
            let else_plan = build_multi_branch_plan(
                else_branch,
                (assigned, unchanged),
                bound_domains,
                (environment, let_scope, native),
                depth + 1,
            )?;
            Some(crate::vm::MultiPlan::If {
                lets: lets.to_vec(),
                prefix_ops,
                cond: condition,
                then_plan: Box::new(then_plan),
                else_plan: Box::new(else_plan),
            })
        }
        _ => None,
    }
}

fn build_mid_if_multi_plan<'ast, 'src>(
    lets: Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
    conjuncts: &[&'ast Expr<'src>],
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    let (if_idx, condition, then_branch, else_branch) =
        conjuncts.iter().enumerate().find_map(|(i, c)| {
            let ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } = &strip_groups(c).kind
            else {
                return None;
            };
            expr_is_unprimed(condition, environment, scope, depth).then_some((
                i,
                condition,
                then_branch,
                else_branch,
            ))
        })?;
    let mut then_list = Vec::with_capacity(conjuncts.len());
    then_list.extend_from_slice(&conjuncts[..if_idx]);
    then_list.push(then_branch);
    then_list.extend_from_slice(&conjuncts[if_idx + 1..]);
    let mut else_list = Vec::with_capacity(conjuncts.len());
    else_list.extend_from_slice(&conjuncts[..if_idx]);
    else_list.push(else_branch);
    else_list.extend_from_slice(&conjuncts[if_idx + 1..]);
    let then_plan = build_conjuncts_multi_branch(
        &then_list,
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, scope, native),
    )?;
    let else_plan = build_conjuncts_multi_branch(
        &else_list,
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, scope, native),
    )?;
    Some(crate::vm::MultiPlan::If {
        lets,
        prefix_ops: Vec::new(),
        cond: condition,
        then_plan: Box::new(then_plan),
        else_plan: Box::new(else_plan),
    })
}

pub(super) fn build_conjuncts_multi_branch<'ast, 'src>(
    conjuncts: &[&'ast Expr<'src>],
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    let direct_ctx = DirectCtx {
        env: environment,
        native,
        bound_domains,
        allow_exists_count: true,
    };
    let mut a = base_assigned.to_vec();
    let mut u = base_unchanged.clone();
    let mut direct_ops = Vec::new();
    if conjuncts
        .iter()
        .all(|c| collect_direct_ops(c, direct_ctx, scope, &mut direct_ops, &mut a, &mut u, 0))
        && (0..a.len()).all(|i| a[i] || u[i])
    {
        return Some(crate::vm::MultiPlan::Direct(direct_ops));
    }
    let ctx = DirectCtx {
        allow_exists_count: false,
        ..direct_ctx
    };
    let mut a = base_assigned.to_vec();
    let mut u = base_unchanged.clone();
    let mut prefix_ops = Vec::new();
    let mut suffix_ops = Vec::new();
    let mut member: Option<(usize, &'ast Expr<'src>)> = None;
    for &c in conjuncts {
        if member.is_none()
            && let ExprKind::Binary {
                left,
                operator,
                right,
            } = &strip_groups(c).kind
            && operator.kind == OperatorKind::In
            && let Some(slot) = peel_primed_slot(left, environment, scope)
            && !a[slot]
            && !u[slot]
            && expr_is_unprimed(right, environment, scope, 0)
        {
            a[slot] = true;
            member = Some((slot, right));
            continue;
        }
        let target = if member.is_some() {
            &mut suffix_ops
        } else {
            &mut prefix_ops
        };
        if !collect_direct_ops(c, ctx, scope, target, &mut a, &mut u, 0) {
            return None;
        }
    }
    let (slot, domain) = member?;
    (0..a.len())
        .all(|i| a[i] || u[i])
        .then_some(crate::vm::MultiPlan::MemberLoop {
            prefix_ops,
            slot,
            domain,
            suffix_ops,
        })
}

fn build_multi_exists_plan<'ast, 'src>(
    (lets, prefix_ops, bounds, exists_body): (
        Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
        Vec<DirectOp<'ast, 'src>>,
        &'ast [diodor_syntax::Bound<'src>],
        &'ast Expr<'src>,
    ),
    (assigned, unchanged): (&mut [bool], &mut Kept),
    outer_domains: &[(&'src str, BoundDomain)],
    (environment, let_scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    let (bound_names, mut bound_domains) =
        collect_bound_domains(bounds, environment, let_scope, native)?;
    let mut all_domains = Vec::with_capacity(outer_domains.len() + bound_domains.len());
    for (n, d) in outer_domains {
        all_domains.push((
            *n,
            match d {
                BoundDomain::Dynamic => BoundDomain::Dynamic,
                BoundDomain::Static(v) => BoundDomain::Static(v.clone()),
            },
        ));
    }
    all_domains.append(&mut bound_domains);
    let probe_scope = let_scope.extend(
        bound_names
            .iter()
            .map(|&name| (name, Binding::Value(diodor_values::Value::bool(false)))),
    );
    let body = build_multi_branch_plan(
        exists_body,
        (assigned, unchanged),
        &all_domains,
        (environment, &probe_scope, native),
        depth + 1,
    )?;
    Some(crate::vm::MultiPlan::Exists {
        lets,
        prefix_ops,
        bounds,
        body: Box::new(body),
    })
}

fn build_multi_branch_plan<'ast, 'src>(
    expr: &'ast Expr<'src>,
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    let mut a = base_assigned.to_vec();
    let mut u = base_unchanged.clone();
    let inner_ctx = DirectCtx {
        env: environment,
        native,
        bound_domains,
        allow_exists_count: true,
    };
    let mut inner_ops = Vec::new();
    if collect_direct_ops(expr, inner_ctx, scope, &mut inner_ops, &mut a, &mut u, 0)
        && (0..a.len()).all(|i| a[i] || u[i])
    {
        return Some(crate::vm::MultiPlan::Direct(inner_ops));
    }
    let mut ma = base_assigned.to_vec();
    let mut mu = base_unchanged.clone();
    if let Some((ops, member)) = collect_solver_member_inner_ops(
        expr,
        (&[], bound_domains),
        (environment, scope, native),
        (&mut ma, &mut mu),
    ) {
        return Some(crate::vm::MultiPlan::DirectMember(ops, member));
    }
    if let Some(plan) = build_call_alias_multi_plan(
        expr,
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, scope, native),
        depth,
    ) {
        return Some(plan);
    }
    build_solver_multi_plan(
        Goal::Expression(expr),
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, scope, native),
        depth,
    )
}

fn resolve_empty_scope_call_def<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<(
    crate::environment::Parameters<'ast, 'src>,
    &'ast Expr<'src>,
    &'ast [Expr<'src>],
)> {
    let (op_name, slot, args) = match &strip_groups(expr).kind {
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
    let op = resolve_global_operator(environment, op_name, slot)?;
    if !op.scope.is_empty() {
        return None;
    }
    let Target::Definition {
        parameters,
        body: op_body,
    } = op.target
    else {
        return None;
    };
    if parameters.len() != args.len() || args.is_empty() {
        return None;
    }
    Some((parameters, op_body, args))
}

fn build_call_alias_multi_plan<'ast, 'src>(
    expr: &'ast Expr<'src>,
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    if depth >= 4 {
        return None;
    }
    let (parameters, op_body, args) = resolve_empty_scope_call_def(expr, environment, scope)?;
    let mut aliases = Vec::with_capacity(args.len());
    let mut call_domains = Vec::with_capacity(args.len());
    for (param, arg) in parameters.iter().zip(args.iter()) {
        let Parameter::Value(pname) = param else {
            return None;
        };
        let ExprKind::Identifier(aname) = &strip_groups(arg).kind else {
            return None;
        };
        let (_, dom) = bound_domains.iter().rev().find(|(n, _)| n == aname)?;
        aliases.push((pname, *aname));
        call_domains.push((
            pname,
            match dom {
                BoundDomain::Dynamic => BoundDomain::Dynamic,
                BoundDomain::Static(v) => BoundDomain::Static(v.clone()),
            },
        ));
    }
    let call_scope = Scope::default().extend(
        aliases
            .iter()
            .map(|&(pname, _)| (pname, Binding::Value(diodor_values::Value::bool(false)))),
    );
    let body = build_multi_branch_plan(
        op_body,
        (base_assigned, base_unchanged),
        &call_domains,
        (environment, &call_scope, native),
        depth + 1,
    )?;
    Some(crate::vm::MultiPlan::CallAlias {
        aliases,
        body: Box::new(body),
    })
}

fn build_bound_call_multi_plan<'ast, 'src>(
    expr: &'ast Expr<'src>,
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    if depth >= 4 {
        return None;
    }
    let (parameters, op_body, args) = resolve_empty_scope_call_def(expr, environment, scope)?;
    let mut bindings = Vec::with_capacity(args.len());
    for (param, arg) in parameters.iter().zip(args.iter()) {
        let Parameter::Value(pname) = param else {
            return None;
        };
        let ExprKind::Identifier(aname) = &strip_groups(arg).kind else {
            return None;
        };
        let Some(crate::operators::Lookup::Binding(Binding::Value(val))) = scope.lookup(aname)
        else {
            return None;
        };
        bindings.push((pname, val.clone()));
    }
    let call_scope = Scope::default().extend(
        bindings
            .iter()
            .map(|(pname, val)| (*pname, Binding::Value(val.clone()))),
    );
    let body = build_solver_multi_plan(
        Goal::Expression(op_body),
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, &call_scope, native),
        depth + 1,
    )?;
    Some(crate::vm::MultiPlan::BindValues {
        bindings,
        body: Box::new(body),
    })
}

fn collect_solver_member_inner_ops<'ast, 'src>(
    exists_body: &'ast Expr<'src>,
    (bound_names, bound_domains): (&[&'src str], &[(&'src str, BoundDomain)]),
    (environment, let_scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    (assigned, unchanged): (&mut [bool], &mut Kept),
) -> Option<(Vec<DirectOp<'ast, 'src>>, (usize, &'ast Expr<'src>))> {
    let probe_scope = let_scope.extend(
        bound_names
            .iter()
            .map(|&name| (name, Binding::Value(diodor_values::Value::bool(false)))),
    );
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(exists_body, &mut conjuncts);
    let inner_ctx = DirectCtx {
        env: environment,
        native,
        bound_domains,
        allow_exists_count: false,
    };
    let mut inner_ops = Vec::new();
    let mut member: Option<(usize, &'ast Expr<'src>)> = None;
    for c in conjuncts {
        if let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_groups(c).kind
            && operator.kind == OperatorKind::In
            && let Some(slot) = peel_primed_slot(left, environment, &probe_scope)
            && member.is_none()
            && !assigned[slot]
            && !unchanged[slot]
            && expr_is_unprimed(right, environment, &probe_scope, 0)
        {
            assigned[slot] = true;
            member = Some((slot, right));
            continue;
        }
        if !collect_direct_ops(
            c,
            inner_ctx,
            &probe_scope,
            &mut inner_ops,
            assigned,
            unchanged,
            0,
        ) {
            return None;
        }
    }
    let (slot, domain) = member?;
    // Ensure `slot' \in domain` is the only assigned state variable and all others are UNCHANGED.
    let only_member = (0..assigned.len()).all(|i| {
        if i == slot {
            assigned[i] && !unchanged[i]
        } else {
            !assigned[i] && unchanged[i]
        }
    });
    only_member.then_some((inner_ops, (slot, domain)))
}

pub(super) type PeeledGoal<'ast, 'src> = (
    Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
    Scope<'ast, 'src>,
    Vec<&'ast Expr<'src>>,
);

fn peel_solver_goal<'ast, 'src>(
    goal: Goal<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<PeeledGoal<'ast, 'src>> {
    let mut lets = Vec::new();
    let mut let_scope = scope.clone();
    let mut conjuncts = Vec::new();
    match goal {
        Goal::Junction(items, OperatorKind::And) => {
            for item in items {
                collect_and_conjuncts(&item.operand, &mut conjuncts);
            }
        }
        Goal::Expression(mut expr) => {
            expr = strip_groups(expr);
            while let ExprKind::Let { definitions, body } = &expr.kind {
                let next_scope = let_scope.with_definitions(definitions);
                if !super::exists_or::local_defs_are_unprimed(
                    definitions,
                    environment,
                    &next_scope,
                    0,
                ) {
                    return None;
                }
                lets.push(definitions.as_slice());
                let_scope = next_scope;
                expr = strip_groups(body);
            }
            collect_and_conjuncts(expr, &mut conjuncts);
        }
        _ => return None,
    }
    Some((lets, let_scope, conjuncts))
}

type CollectedBounds<'src> = (Vec<&'src str>, Vec<(&'src str, BoundDomain)>);

fn collect_bound_domains<'ast, 'src>(
    bounds: &'ast [diodor_syntax::Bound<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<CollectedBounds<'src>> {
    if bounds.is_empty() {
        return None;
    }
    let mut bound_names = Vec::new();
    let mut bound_domains = Vec::new();
    for bound in bounds {
        let diodor_syntax::Binder::Names(names) = &bound.binder else {
            return None;
        };
        if names.is_empty() {
            return None;
        }
        let small_static = domain_is_pure_static(&bound.domain, environment, scope, 0)
            .then(|| {
                materialize_static_domain(&bound.domain, bound.span, scope, environment, native)
            })
            .flatten()
            .filter(|vals| vals.len() <= 64);
        for n in names {
            bound_names.push(n.text);
            let dom = match &small_static {
                Some(vals) => BoundDomain::Static(vals.to_vec()),
                None => BoundDomain::Dynamic,
            };
            bound_domains.push((n.text, dom));
        }
    }
    Some((bound_names, bound_domains))
}

pub(super) fn compile_solver_prefix_vm<'ast, 'src>(
    goal: Goal<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<crate::vm::VmProgram> {
    if !crate::vm::vm_enabled() {
        return None;
    }
    let mut lets: Vec<&'ast [diodor_syntax::LocalDefinition<'src>]> = Vec::new();
    let mut let_scope = scope.clone();
    let mut conjuncts: Vec<&'ast Expr<'src>> = Vec::new();
    match goal {
        Goal::Junction(items, OperatorKind::And) => {
            for item in items {
                collect_and_conjuncts(&item.operand, &mut conjuncts);
            }
        }
        Goal::Expression(mut expr) => {
            while let ExprKind::Group(inner) = &expr.kind {
                expr = inner;
            }
            while let ExprKind::Let { definitions, body } = &expr.kind {
                let all_unprimed = definitions.iter().all(|def| match &def.kind {
                    diodor_syntax::LocalDefinitionKind::Operator { body, .. } => {
                        expr_is_unprimed(body, environment, &let_scope, 0)
                    }
                    _ => false,
                });
                if !all_unprimed {
                    break;
                }
                lets.push(definitions);
                let_scope = let_scope.with_definitions(definitions);
                expr = body;
                while let ExprKind::Group(inner) = &expr.kind {
                    expr = inner;
                }
            }
            collect_and_conjuncts(expr, &mut conjuncts);
        }
        _ => return None,
    }
    let mut prefix: Vec<&'ast Expr<'src>> = Vec::new();
    for c in conjuncts {
        if !expr_is_unprimed(c, environment, &let_scope, 0) {
            break;
        }
        prefix.push(c);
        // A false condition after a disjunction must not hide the error of a
        // disjunct that the program does not test.
        if ways(c, environment, &let_scope) != Ways::One {
            break;
        }
    }
    while !prefix.is_empty() {
        if let Some(prog) =
            crate::vm::compile_conjunction(&lets, &prefix, environment, scope, native)
        {
            return Some(prog);
        }
        prefix.pop();
    }
    None
}

fn peel_exists_direct_body<'ast, 'src>(
    body: &'ast Expr<'src>,
    bound_var: &'src str,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> (&'ast Expr<'src>, &'src str, bool) {
    let current = strip_groups(body);
    let call_target = match &current.kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if scope.lookup(name.text).is_none() => {
            Some((name.text, Some(*slot), arguments.as_slice()))
        }
        ExprKind::Call { name, arguments } if scope.lookup(name.text).is_none() => {
            Some((name.text, None, arguments.as_slice()))
        }
        _ => None,
    };
    if let Some((op_name, slot, args)) = call_target
        && let Some(op) = resolve_global_operator(environment, op_name, slot)
        && op.scope.is_empty()
        && let Target::Definition {
            parameters,
            body: op_body,
        } = op.target
        && parameters.len() == args.len()
        && let Some((param_name, is_global)) =
            match_exists_direct_call_params(parameters, args, bound_var, scope)
    {
        return (op_body, param_name, is_global);
    }
    (body, bound_var, false)
}

fn match_exists_direct_call_params<'ast, 'src>(
    parameters: crate::environment::Parameters<'ast, 'src>,
    args: &'ast [Expr<'src>],
    bound_var: &'src str,
    scope: &Scope<'ast, 'src>,
) -> Option<(&'src str, bool)> {
    if let [arg] = args
        && let ExprKind::Identifier(arg_name) = &strip_groups(arg).kind
        && *arg_name == bound_var
        && let Some(Parameter::Value(param_name)) = parameters.iter().next()
    {
        return Some((param_name, true));
    }
    let mut bound_param: Option<&'src str> = None;
    let mut matched_scope: Vec<&'src str> = Vec::new();
    for (param, arg) in parameters.iter().zip(args.iter()) {
        let Parameter::Value(pname) = param else {
            return None;
        };
        let ExprKind::Identifier(arg_name) = &strip_groups(arg).kind else {
            return None;
        };
        if *arg_name == bound_var && bound_param.is_none() {
            bound_param = Some(pname);
        } else if *arg_name == pname
            && matches!(
                scope.lookup(pname),
                Some(crate::operators::Lookup::Binding(Binding::Value(_)))
            )
        {
            matched_scope.push(pname);
        } else {
            return None;
        }
    }
    let param_name = bound_param?;
    scope
        .all_names_in(&matched_scope)
        .then_some((param_name, false))
}

pub(super) fn materialize_static_domain<'ast, 'src>(
    domain_expr: &'ast Expr<'src>,
    span: Span,
    scope: &Scope<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
    native: Native<'_>,
) -> Option<std::sync::Arc<[diodor_values::Value]>> {
    const MAX_STATIC_EXISTS_ELEMENTS: usize = 16_384;
    let empty = ValueFrame::new();
    let context = Context::new(environment, &empty);
    let mut evaluator = Evaluator::new(native);
    let mut run = evaluator.run(context);
    let domain = run
        .eval(domain_expr, crate::View::default().in_scope(scope))
        .ok()?;
    let mut cursor = crate::compounds::SetCursor::new(
        &run,
        &domain,
        diodor_values::Enumeration::Bindings,
        span,
        0,
    )
    .ok()?
    .with_record_binding_order();
    let mut values = Vec::new();
    while let Some(value) = cursor.next(&mut run).ok()? {
        if values.len() >= MAX_STATIC_EXISTS_ELEMENTS {
            return None;
        }
        values.push(value);
    }
    if !evaluator.take_effects().is_empty() {
        return None;
    }
    Some(std::sync::Arc::from(values))
}
