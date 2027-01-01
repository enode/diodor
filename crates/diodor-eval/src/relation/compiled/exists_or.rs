//! Mid-conjunction `LET`-wrapped disjunction (`\/`) and trailing `UNCHANGED`
//! peeling for Tier 2 VM multi-action compilation.

use diodor_syntax::{
    Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
};
use diodor_values::Native;

use crate::Environment;
use crate::environment::{Binding, Scope};

use super::analysis::{expr_avoids_names, expr_is_unprimed, mark_unchanged};
use super::direct::{BoundDomain, DirectCtx, Kept, collect_direct_ops};
use super::exists::{PeeledGoal, build_conjuncts_multi_branch};
use super::{collect_and_conjuncts, strip_groups};

pub(super) fn peel_trailing_unchanged<'ast, 'src>(
    conjuncts: &[&'ast Expr<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    assigned: &[bool],
    unchanged: &mut Kept,
) -> usize {
    let mut end = conjuncts.len();
    while end > 1 {
        let ExprKind::Prefix { operator, operand } = &strip_groups(conjuncts[end - 1]).kind else {
            break;
        };
        if operator.kind != OperatorKind::Unchanged
            || !mark_unchanged(operand, environment, scope, assigned, unchanged, 0)
        {
            break;
        }
        end -= 1;
    }
    end
}

pub(super) fn local_defs_are_unprimed<'ast, 'src>(
    definitions: &'ast [LocalDefinition<'src>],
    environment: &Environment<'ast, 'src>,
    next_scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    definitions.iter().all(|def| match &def.kind {
        LocalDefinitionKind::Operator {
            parameters, body, ..
        } => {
            if parameters.is_empty() {
                return expr_is_unprimed(body, environment, next_scope, depth);
            }
            let mut param_bindings = Vec::with_capacity(parameters.len());
            for param in parameters {
                let OperatorName::Named(name) = param.name else {
                    return false;
                };
                if param.arity != 0 {
                    return false;
                }
                param_bindings.push((name.text, Binding::Value(diodor_values::Value::bool(false))));
            }
            let check_scope = next_scope.extend(param_bindings);
            expr_is_unprimed(body, environment, &check_scope, depth)
        }
        _ => false,
    })
}

fn collect_or_branches<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => {
            for item in items {
                collect_or_branches(&item.operand, out);
            }
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            collect_or_branches(left, out);
            collect_or_branches(right, out);
        }
        _ => out.push(expr),
    }
}

fn peel_unprimed_lets_for_or<'ast, 'src>(
    mut expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> Option<PeeledGoal<'ast, 'src>> {
    let mut inner_lets = Vec::new();
    let mut cur_scope = scope.clone();
    while let ExprKind::Let { definitions, body } = &strip_groups(expr).kind {
        let next_scope = cur_scope.with_definitions(definitions);
        if !local_defs_are_unprimed(definitions, environment, &next_scope, depth) {
            return None;
        }
        inner_lets.push(definitions.as_slice());
        cur_scope = next_scope;
        expr = body;
    }
    let mut branches = Vec::new();
    collect_or_branches(expr, &mut branches);
    (branches.len() >= 2 && branches.len() <= 16).then_some((inner_lets, cur_scope, branches))
}

fn check_inner_lets_avoid_siblings<'ast, 'src>(
    inner_lets: &[&'ast [LocalDefinition<'src>]],
    conjuncts: &[&'ast Expr<'src>],
    or_idx: usize,
) -> bool {
    let mut names = Vec::new();
    for defs in inner_lets {
        for def in *defs {
            if let LocalDefinitionKind::Operator {
                name: OperatorName::Named(n),
                ..
            } = &def.kind
            {
                names.push(n.text);
            }
        }
    }
    conjuncts
        .iter()
        .enumerate()
        .all(|(i, &c)| i == or_idx || expr_avoids_names(c, &names))
}

fn prefix_is_single_witness<'ast, 'src>(
    prefix: &[&'ast Expr<'src>],
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> bool {
    let ctx = DirectCtx {
        env: environment,
        native,
        bound_domains,
        allow_exists_count: false,
    };
    let mut assigned = base_assigned.to_vec();
    let mut unchanged = base_unchanged.clone();
    let mut ops = Vec::new();
    // TLC only tests a disjunction that follows the last assignment.
    prefix
        .iter()
        .all(|c| collect_direct_ops(c, ctx, scope, &mut ops, &mut assigned, &mut unchanged, 0))
        && !unchanged.completes(&assigned)
}

pub(super) fn build_mid_or_multi_plan<'ast, 'src>(
    mut lets: Vec<&'ast [LocalDefinition<'src>]>,
    conjuncts: &[&'ast Expr<'src>],
    (base_assigned, base_unchanged): (&[bool], &Kept),
    bound_domains: &[(&'src str, BoundDomain)],
    (environment, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
    depth: usize,
) -> Option<crate::vm::MultiPlan<'ast, 'src>> {
    if depth >= 4 || base_assigned.iter().any(|&a| a) {
        return None;
    }
    let (or_idx, inner_lets, or_scope, raw_branches) =
        conjuncts.iter().enumerate().find_map(|(i, c)| {
            let (il, os, brs) = peel_unprimed_lets_for_or(c, environment, scope, depth)?;
            Some((i, il, os, brs))
        })?;
    if !prefix_is_single_witness(
        &conjuncts[..or_idx],
        (base_assigned, base_unchanged),
        bound_domains,
        (environment, scope, native),
    ) {
        return None;
    }
    if !inner_lets.is_empty() {
        if !check_inner_lets_avoid_siblings(&inner_lets, conjuncts, or_idx) {
            return None;
        }
        lets.extend(inner_lets);
    }
    let mut branches = Vec::with_capacity(raw_branches.len());
    for br in raw_branches {
        let mut list = Vec::with_capacity(conjuncts.len() + 2);
        list.extend_from_slice(&conjuncts[..or_idx]);
        collect_and_conjuncts(br, &mut list);
        list.extend_from_slice(&conjuncts[or_idx + 1..]);
        let plan = build_conjuncts_multi_branch(
            &list,
            (base_assigned, base_unchanged),
            bound_domains,
            (environment, &or_scope, native),
        )
        .or_else(|| {
            build_mid_or_multi_plan(
                Vec::new(),
                &list,
                (base_assigned, base_unchanged),
                bound_domains,
                (environment, &or_scope, native),
                depth + 1,
            )
        })?;
        branches.push(plan);
    }
    Some(crate::vm::MultiPlan::Or {
        lets,
        prefix_ops: Vec::new(),
        branches,
    })
}
