//! AST unrolling, conjunct collection, and pure read-slot analysis.

use std::collections::{HashMap, HashSet};

use diodor_eval::{Environment, Parameter};
use diodor_syntax::{
    Binder, Bound, ExceptSelector, Expr, ExprKind, LocalDefinition, LocalDefinitionKind,
    OperatorKind, OperatorName, QuantifierBindings,
};

use super::{GlobalOpMap, MAX_AST_DEPTH, MAX_PACKED_DIRECT_ACTIONS};

pub(super) fn strip_groups<'r, 'a>(mut expr: &'r Expr<'a>) -> &'r Expr<'a> {
    const MAX_GROUP_DEPTH: usize = 4_096;
    let mut depth = 0_usize;
    while let ExprKind::Group(inner) = &expr.kind {
        debug_assert!(
            depth < MAX_GROUP_DEPTH,
            "nested Group depth exceeded {MAX_GROUP_DEPTH}"
        );
        if depth >= MAX_GROUP_DEPTH {
            break;
        }
        depth += 1;
        expr = inner;
    }
    expr
}

pub(super) fn unroll_top_level_or<'r, 'a>(
    expr: &'r Expr<'a>,
    global_ops: &GlobalOpMap<'r, 'a>,
    out: &mut Vec<&'r Expr<'a>>,
    depth: usize,
) -> bool {
    if depth > MAX_AST_DEPTH || out.len() > MAX_PACKED_DIRECT_ACTIONS {
        return false;
    }
    let expr = strip_groups(expr);
    match &expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => items
            .iter()
            .all(|item| unroll_top_level_or(&item.operand, global_ops, out, depth + 1)),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            unroll_top_level_or(left, global_ops, out, depth + 1)
                && unroll_top_level_or(right, global_ops, out, depth + 1)
        }
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
            if let Some(&(params, body)) = global_ops.get(name)
                && params.is_empty()
            {
                return unroll_top_level_or(body, global_ops, out, depth + 1);
            }
            out.push(expr);
            true
        }
        _ => {
            out.push(expr);
            true
        }
    }
}

pub(super) fn collect_and_conjuncts<'r, 'a>(
    expr: &'r Expr<'a>,
    global_ops: &GlobalOpMap<'r, 'a>,
    out: &mut Vec<&'r Expr<'a>>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        out.push(expr);
        return;
    }
    let expr = strip_groups(expr);
    match &expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => {
            for item in items {
                collect_and_conjuncts(&item.operand, global_ops, out, depth + 1);
            }
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            collect_and_conjuncts(left, global_ops, out, depth + 1);
            collect_and_conjuncts(right, global_ops, out, depth + 1);
        }
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
            if let Some(&(params, body)) = global_ops.get(name)
                && params.is_empty()
            {
                collect_and_conjuncts(body, global_ops, out, depth + 1);
                return;
            }
            out.push(expr);
        }
        _ => out.push(expr),
    }
}

pub(super) fn collect_unchanged_slots(
    expr: &Expr<'_>,
    ctx: &ReadWalkCtx<'_, '_, '_>,
    mask: &mut u64,
    depth: usize,
) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    match &strip_groups(expr).kind {
        ExprKind::StateRead { slot, .. } => {
            if *slot >= 64 {
                return false;
            }
            *mask |= 1_u64 << *slot;
            true
        }
        ExprKind::Identifier(name) => collect_unchanged_ref(name, None, ctx, mask, depth),
        ExprKind::GlobalRead { name, slot } => {
            collect_unchanged_ref(name, Some(*slot), ctx, mask, depth)
        }
        ExprKind::Tuple(items) => items
            .iter()
            .all(|it| collect_unchanged_slots(it, ctx, mask, depth + 1)),
        _ => false,
    }
}

fn collect_unchanged_ref(
    name: &str,
    slot: Option<usize>,
    ctx: &ReadWalkCtx<'_, '_, '_>,
    mask: &mut u64,
    depth: usize,
) -> bool {
    if let Some(&vslot) = ctx.var_index.get(name) {
        if vslot >= 64 {
            return false;
        }
        *mask |= 1_u64 << vslot;
        return true;
    }
    if let Some((params, body)) = ctx.env.resolved_definition(name, slot)
        && params.is_empty()
    {
        return collect_unchanged_slots(body, ctx, mask, depth + 1);
    }
    if let Some(&(params, body)) = ctx.global_ops.get(name)
        && params.is_empty()
    {
        return collect_unchanged_slots(body, ctx, mask, depth + 1);
    }
    false
}

pub(super) fn primed_state_var_slot(
    expr: &Expr<'_>,
    var_index: &HashMap<&str, usize>,
) -> Option<usize> {
    let ExprKind::Postfix { operator, operand } = &strip_groups(expr).kind else {
        return None;
    };
    if operator.kind != OperatorKind::Prime {
        return None;
    }
    match &strip_groups(operand).kind {
        ExprKind::StateRead { slot, .. } => Some(*slot),
        ExprKind::Identifier(name) => var_index.get(name).copied(),
        _ => None,
    }
}

fn bind_names<'a>(binder: &Binder<'a>, bound: &mut HashSet<&'a str>, added: &mut Vec<&'a str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for name in names {
                if bound.insert(name.text) {
                    added.push(name.text);
                }
            }
        }
    }
}

pub(super) const fn op_name_str<'a>(name: &OperatorName<'a>) -> Option<&'a str> {
    match name {
        OperatorName::Named(n) => Some(n.text),
        OperatorName::Symbolic(_) => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct ReadWalkCtx<'ctx, 'r, 'a> {
    pub(super) env: &'r Environment<'r, 'a>,
    pub(super) var_index: &'ctx HashMap<&'a str, usize>,
    pub(super) global_ops: &'ctx GlobalOpMap<'r, 'a>,
    pub(super) let_names: &'ctx [&'a str],
    pub(super) allow_top_assignments: bool,
}

#[derive(Default)]
pub(super) struct WalkOut {
    pub(super) read_mask: u64,
    pub(super) used_locals: u32,
}

fn walk_ident_ref<'a>(
    name: &'a str,
    slot: Option<usize>,
    ctx: &ReadWalkCtx<'_, '_, 'a>,
    bound: &HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    if bound.contains(name) {
        return true;
    }
    if let Some(pos) = ctx.let_names.iter().position(|&n| n == name) {
        out.used_locals |= 1_u32 << pos;
        return true;
    }
    if let Some(&vslot) = ctx.var_index.get(name) {
        if vslot >= 64 {
            return false;
        }
        out.read_mask |= 1_u64 << vslot;
        return true;
    }
    if ctx.env.constant(name).is_some() || ctx.env.is_pure_builtin(name) {
        return true;
    }
    let resolved = ctx
        .env
        .resolved_definition(name, slot)
        .or_else(|| ctx.global_ops.get(name).copied());
    if let Some((params, body)) = resolved
        && params.is_empty()
    {
        let mut inner_bound = HashSet::new();
        let global_ctx = ReadWalkCtx {
            let_names: &[],
            ..*ctx
        };
        return walk_expr(body, &global_ctx, &mut inner_bound, out, depth + 1);
    }
    false
}

fn walk_call_ref<'r, 'a>(
    name: &'a str,
    slot: Option<usize>,
    arguments: &'r [Expr<'a>],
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    if !arguments
        .iter()
        .all(|a| walk_expr(a, ctx, bound, out, depth))
    {
        return false;
    }
    if bound.contains(name) || ctx.env.is_pure_builtin(name) {
        return true;
    }
    if ctx.let_names.contains(&name) {
        return false;
    }
    let resolved = ctx
        .env
        .resolved_definition(name, slot)
        .or_else(|| ctx.global_ops.get(name).copied());
    let Some((params, body)) = resolved else {
        return false;
    };
    let mut inner_bound = HashSet::new();
    for p in params {
        match p {
            Parameter::Value(n) | Parameter::Operator { name: n, .. } => {
                inner_bound.insert(*n);
            }
        }
    }
    let global_ctx = ReadWalkCtx {
        let_names: &[],
        ..*ctx
    };
    walk_expr(body, &global_ctx, &mut inner_bound, out, depth + 1)
}

fn walk_bounded_body<'r, 'a>(
    bounds: &'r [Bound<'a>],
    body: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    let mut added = Vec::new();
    for b in bounds {
        if !walk_expr(&b.domain, ctx, bound, out, depth) {
            for n in added {
                bound.remove(n);
            }
            return false;
        }
        bind_names(&b.binder, bound, &mut added);
    }
    let ok = walk_expr(body, ctx, bound, out, depth);
    for n in added {
        bound.remove(n);
    }
    ok
}

fn walk_let_operator<'r, 'a>(
    name: &OperatorName<'a>,
    parameters: &[diodor_syntax::FormalParameter<'a>],
    def_body: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> Option<&'a str> {
    let op_str = op_name_str(name)?;
    let mut param_added = Vec::new();
    let mut ok = true;
    for p in parameters {
        let Some(p_str) = op_name_str(&p.name) else {
            ok = false;
            break;
        };
        if bound.insert(p_str) {
            param_added.push(p_str);
        }
    }
    if ok {
        ok = walk_expr(def_body, ctx, bound, out, depth + 1);
    }
    for n in param_added {
        bound.remove(n);
    }
    ok.then_some(op_str)
}

fn walk_let<'r, 'a>(
    definitions: &'r [LocalDefinition<'a>],
    body: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    let mut outer_added = Vec::new();
    let mut ok = true;
    for def in definitions {
        match &def.kind {
            LocalDefinitionKind::Operator {
                name,
                parameters,
                body: def_body,
                ..
            } => {
                if let Some(op_str) =
                    walk_let_operator(name, parameters, def_body, ctx, bound, out, depth)
                {
                    if bound.insert(op_str) {
                        outer_added.push(op_str);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            LocalDefinitionKind::Function {
                name,
                bounds,
                body: def_body,
                ..
            } => {
                if !walk_bounded_body(bounds, def_body, ctx, bound, out, depth + 1) {
                    ok = false;
                    break;
                }
                if bound.insert(name.text) {
                    outer_added.push(name.text);
                }
            }
            LocalDefinitionKind::Recursive(_) | LocalDefinitionKind::Instance { .. } => {
                ok = false;
                break;
            }
        }
    }
    if ok {
        ok = walk_expr(body, ctx, bound, out, depth);
    }
    for n in outer_added {
        bound.remove(n);
    }
    ok
}

pub(super) fn walk_expr_quant<'r, 'a>(
    expr: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::SetFilter {
            bound: b,
            predicate,
        } => walk_bounded_body(std::slice::from_ref(b), predicate, ctx, bound, out, depth),
        ExprKind::SetMap { element, bounds } => {
            walk_bounded_body(bounds, element, ctx, bound, out, depth)
        }
        ExprKind::Function { bounds, body } => {
            walk_bounded_body(bounds, body, ctx, bound, out, depth)
        }
        ExprKind::Quantifier { bindings, body, .. } => match bindings {
            QuantifierBindings::Bounded(bounds) => {
                walk_bounded_body(bounds, body, ctx, bound, out, depth)
            }
            QuantifierBindings::Unbounded(_) => false,
        },
        ExprKind::Choose {
            binder,
            domain: Some(dom),
            predicate,
        } => {
            if !walk_expr(dom, ctx, bound, out, depth) {
                return false;
            }
            let mut added = Vec::new();
            bind_names(binder, bound, &mut added);
            let ok = walk_expr(predicate, ctx, bound, out, depth);
            for n in added {
                bound.remove(n);
            }
            ok
        }
        ExprKind::Let { definitions, body } => walk_let(definitions, body, ctx, bound, out, depth),
        _ => false,
    }
}

fn walk_except<'r, 'a>(
    target: &'r Expr<'a>,
    updates: &'r [diodor_syntax::ExceptUpdate<'a>],
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    walk_expr(target, ctx, bound, out, depth)
        && updates.iter().all(|u| {
            u.selectors.iter().all(|sel| {
                if let ExceptSelector::Index { arguments, .. } = sel {
                    arguments
                        .iter()
                        .all(|a| walk_expr(a, ctx, bound, out, depth))
                } else {
                    true
                }
            }) && walk_expr(&u.value, ctx, bound, out, depth)
        })
}

pub(super) fn walk_expr_control<'r, 'a>(
    expr: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            walk_expr(condition, ctx, bound, out, depth)
                && walk_expr(then_branch, ctx, bound, out, depth)
                && walk_expr(else_branch, ctx, bound, out, depth)
        }
        ExprKind::Case { arms, other } => {
            arms.iter().all(|arm| {
                walk_expr(&arm.condition, ctx, bound, out, depth)
                    && walk_expr(&arm.value, ctx, bound, out, depth)
            }) && other
                .as_ref()
                .is_none_or(|o| walk_expr(o, ctx, bound, out, depth))
        }
        ExprKind::Except { target, updates } => {
            walk_except(target, updates, ctx, bound, out, depth)
        }
        ExprKind::Call { name, arguments } => {
            walk_call_ref(name.text, None, arguments, ctx, bound, out, depth)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => walk_call_ref(name.text, Some(*slot), arguments, ctx, bound, out, depth),
        ExprKind::Prefix { operator, operand } => {
            if operator.kind == OperatorKind::Unchanged {
                return ctx.allow_top_assignments;
            }
            walk_expr(operand, ctx, bound, out, depth)
        }
        ExprKind::Postfix { operator, operand } => {
            operator.kind != OperatorKind::Prime && walk_expr(operand, ctx, bound, out, depth)
        }
        ExprKind::Index { target, arguments } => {
            walk_expr(target, ctx, bound, out, depth)
                && arguments
                    .iter()
                    .all(|a| walk_expr(a, ctx, bound, out, depth))
        }
        _ => walk_expr_quant(expr, ctx, bound, out, depth),
    }
}

pub(super) fn walk_expr<'r, 'a>(
    expr: &'r Expr<'a>,
    ctx: &ReadWalkCtx<'_, 'r, 'a>,
    bound: &mut HashSet<&'a str>,
    out: &mut WalkOut,
    depth: usize,
) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    match &expr.kind {
        ExprKind::StateRead { slot, .. } => {
            if *slot >= 64 {
                return false;
            }
            out.read_mask |= 1_u64 << *slot;
            true
        }
        ExprKind::Identifier(name) => walk_ident_ref(name, None, ctx, bound, out, depth),
        ExprKind::GlobalRead { name, slot } => {
            walk_ident_ref(name, Some(*slot), ctx, bound, out, depth)
        }
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::At => true,
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
            walk_expr(inner, ctx, bound, out, depth)
        }
        ExprKind::Tuple(items)
        | ExprKind::Set(items)
        | ExprKind::CartesianProduct { factors: items, .. } => {
            items.iter().all(|e| walk_expr(e, ctx, bound, out, depth))
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .all(|f| walk_expr(&f.value, ctx, bound, out, depth)),
        ExprKind::FunctionSet { domain, range } => {
            walk_expr(domain, ctx, bound, out, depth) && walk_expr(range, ctx, bound, out, depth)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            if operator.kind == OperatorKind::Equal
                && ctx.allow_top_assignments
                && primed_state_var_slot(left, ctx.var_index).is_some()
            {
                return walk_expr(right, ctx, bound, out, depth);
            }
            walk_expr(left, ctx, bound, out, depth) && walk_expr(right, ctx, bound, out, depth)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|it| walk_expr(&it.operand, ctx, bound, out, depth)),
        _ => walk_expr_control(expr, ctx, bound, out, depth),
    }
}
