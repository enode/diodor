use diodor_model::{DeclarationKind, Model};
use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::{Native, Value};

use super::compile::{
    as_binary, is_standard_sequences_op, is_var_index_int, match_int_range_or_nat,
    match_slot_double_indexed, match_slot_indexed_by,
};
use super::const_set::{const_small_set, eval_const_in_env, nullary_operator_body, strip_group};
use super::{DagVertexTypeSpec, FastInvCheck, ForAllRoundLogContainsSpec};

fn resolve_global_op_def<'r, 'a>(
    name: &str,
    slot: usize,
    arity: usize,
    model: &'r Model<'_, 'a, '_, '_>,
    env: &'r diodor_eval::Environment<'r, 'a>,
) -> Option<(Vec<&'a str>, &'r Expr<'a>)> {
    if env.constant(name).is_none()
        && let Some((params, body)) = env.resolved_definition(name, Some(slot))
        && params.len() == arity
    {
        let mut names = Vec::with_capacity(arity);
        for param in params {
            let diodor_eval::Parameter::Value(param_name) = *param else {
                return None;
            };
            names.push(param_name);
        }
        return Some((names, body));
    }
    let executable = model.executable();
    let program = executable.program();
    let decl = program.declarations().get(slot)?;
    if decl.kind != DeclarationKind::Operator {
        return None;
    }
    let eff_id = model.effective_declaration(decl.id)?;
    let eff_decl = program.declaration(eff_id);
    if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != arity {
        return None;
    }
    if model
        .environment()
        .constant(executable.evaluator_name(eff_id))
        .is_some()
    {
        return None;
    }
    let params = executable.parameters(eff_id)?;
    if params.len() != arity {
        return None;
    }
    let mut names = Vec::with_capacity(arity);
    for param in params {
        let diodor_eval::Parameter::Value(param_name) = *param else {
            return None;
        };
        names.push(param_name);
    }
    Some((names, executable.body(eff_id)?))
}

fn is_min_of_set_op(
    name: &str,
    slot: usize,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((params, body)) = resolve_global_op_def(name, slot, 1, model, env) else {
        return false;
    };
    let s_name = params[0];
    let ExprKind::Choose {
        binder: Binder::Names(x_names),
        domain: Some(dom),
        predicate,
    } = &strip_group(body).kind
    else {
        return false;
    };
    let [x_var] = x_names.as_slice() else {
        return false;
    };
    if !matches!(&strip_group(dom).kind, ExprKind::Identifier(n) if *n == s_name) {
        return false;
    }
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body: qbody,
    } = &strip_group(predicate).kind
    else {
        return false;
    };
    let [bound] = bounds.as_slice() else {
        return false;
    };
    let Binder::Names(y_names) = &bound.binder else {
        return false;
    };
    let [y_var] = y_names.as_slice() else {
        return false;
    };
    if !matches!(&strip_group(&bound.domain).kind, ExprKind::Identifier(n) if *n == s_name) {
        return false;
    }
    let Some((lhs, OperatorKind::LessEqual, rhs)) =
        as_binary(strip_group(qbody), model.environment())
    else {
        return false;
    };
    matches!(
        (&strip_group(lhs).kind, &strip_group(rhs).kind),
        (ExprKind::Identifier(left_id), ExprKind::Identifier(right_id))
            if *left_id == x_var.text && *right_id == y_var.text
    )
}

fn is_min_len_range(
    domain: &Expr<'_>,
    p1: &str,
    p2: &str,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((lo, OperatorKind::Range, hi)) = as_binary(strip_group(domain), env) else {
        return false;
    };
    if !matches!(&strip_group(lo).kind, ExprKind::Int(1)) {
        return false;
    }
    let ExprKind::GlobalCall {
        name: min_name,
        slot: min_slot,
        arguments: min_args,
    } = &strip_group(hi).kind
    else {
        return false;
    };
    let [min_set] = min_args.as_slice() else {
        return false;
    };
    if !is_min_of_set_op(min_name.text, *min_slot, model, env) {
        return false;
    }
    let ExprKind::Set(len_items) = &strip_group(min_set).kind else {
        return false;
    };
    let [l1, l2] = len_items.as_slice() else {
        return false;
    };
    let is_len_of = |e: &Expr<'_>, p: &str| {
        matches!(
            &strip_group(e).kind,
            ExprKind::GlobalCall { slot: ls, arguments, .. }
                if arguments.len() == 1
                    && is_standard_sequences_op(*ls, "Len", model)
                    && matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == p)
        )
    };
    (is_len_of(l1, p1) && is_len_of(l2, p2)) || (is_len_of(l1, p2) && is_len_of(l2, p1))
}

fn is_seq_prefix_compatible_op(
    name: &str,
    slot: usize,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((params, op_body)) = resolve_global_op_def(name, slot, 2, model, env) else {
        return false;
    };
    let (p1, p2) = (params[0], params[1]);
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body: qbody,
    } = &strip_group(op_body).kind
    else {
        return false;
    };
    let [b] = bounds.as_slice() else {
        return false;
    };
    let Binder::Names(i_names) = &b.binder else {
        return false;
    };
    let [ivar] = i_names.as_slice() else {
        return false;
    };
    if !is_min_len_range(&b.domain, p1, p2, model, env) {
        return false;
    }
    let Some((eq_l, OperatorKind::Equal, eq_r)) = as_binary(strip_group(qbody), env) else {
        return false;
    };
    let is_idx = |e: &Expr<'_>, p: &str| {
        matches!(
            &strip_group(e).kind,
            ExprKind::Index { target, arguments }
                if arguments.len() == 1
                    && matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == p)
                    && matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == ivar.text)
        )
    };
    (is_idx(eq_l, p1) && is_idx(eq_r, p2)) || (is_idx(eq_l, p2) && is_idx(eq_r, p1))
}

pub(super) fn match_seq_prefix_compatible(
    v1: &str,
    v2: &str,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<usize> {
    let ExprKind::GlobalCall {
        name,
        slot,
        arguments,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let [a1, a2] = arguments.as_slice() else {
        return None;
    };
    let s1 = match_slot_indexed_by(strip_group(a1), v1)?;
    let s2 = match_slot_indexed_by(strip_group(a2), v2)?;
    (s1 == s2 && is_seq_prefix_compatible_op(name.text, *slot, model, env)).then_some(s1)
}

pub(super) fn match_slot_seq_prefix_compatible(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<FastInvCheck> {
    let ExprKind::GlobalCall {
        name,
        slot,
        arguments,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [a1, a2] = arguments.as_slice() else {
        return None;
    };
    let (ExprKind::StateRead { slot: left, .. }, ExprKind::StateRead { slot: right, .. }) =
        (&strip_group(a1).kind, &strip_group(a2).kind)
    else {
        return None;
    };
    is_seq_prefix_compatible_op(name.text, *slot, model, env).then_some(
        FastInvCheck::SlotSeqPrefixCompatible {
            left: *left,
            right: *right,
        },
    )
}

pub(super) fn match_slot_seq_contains_const(
    bounds: &[diodor_syntax::Bound<'_>],
    body: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let [b] = bounds else {
        return None;
    };
    let Binder::Names(i_names) = &b.binder else {
        return None;
    };
    let [i_var] = i_names.as_slice() else {
        return None;
    };
    let ExprKind::Prefix { operator, operand } = &strip_group(&b.domain).kind else {
        return None;
    };
    if operator.kind != OperatorKind::Domain {
        return None;
    }
    let ExprKind::StateRead { slot, .. } = &strip_group(operand).kind else {
        return None;
    };
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(strip_group(body), env)? else {
        return None;
    };
    let is_slot_idx = |e: &Expr<'_>| {
        matches!(
            &strip_group(e).kind,
            ExprKind::Index { target, arguments }
                if arguments.len() == 1
                    && matches!(&strip_group(target).kind, ExprKind::StateRead { slot: s, .. } if *s == *slot)
                    && matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == i_var.text)
        )
    };
    let target_expr = if is_slot_idx(eq_l) {
        eq_r
    } else if is_slot_idx(eq_r) {
        eq_l
    } else {
        return None;
    };
    let target = eval_const_in_env(target_expr, env, native)?;
    Some(FastInvCheck::SlotSeqContainsConst {
        slot: *slot,
        target,
    })
}

fn is_tuple_index_op(
    name: &str,
    slot: usize,
    idx: i32,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((params, body)) = resolve_global_op_def(name, slot, 1, model, env) else {
        return false;
    };
    is_var_index_int(body, params[0], idx)
}

fn is_round_op(
    name: &str,
    slot: usize,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((params, body)) = resolve_global_op_def(name, slot, 1, model, env) else {
        return false;
    };
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_group(body).kind
    else {
        return false;
    };
    let Some((l, OperatorKind::Equal, r)) = as_binary(strip_group(condition), env) else {
        return false;
    };
    let is_empty_tup =
        |e: &Expr<'_>| matches!(&strip_group(e).kind, ExprKind::Tuple(t) if t.is_empty());
    let is_param =
        |e: &Expr<'_>| matches!(&strip_group(e).kind, ExprKind::Identifier(n) if *n == params[0]);
    ((is_param(l) && is_empty_tup(r)) || (is_empty_tup(l) && is_param(r)))
        && matches!(&strip_group(then_branch).kind, ExprKind::Int(0))
        && is_var_index_int(else_branch, params[0], 2)
}

fn is_children_op(
    name: &str,
    slot: usize,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((params, body)) = resolve_global_op_def(name, slot, 2, model, env) else {
        return false;
    };
    let (d_param, v_param) = (params[0], params[1]);
    let ExprKind::SetFilter { bound, predicate } = &strip_group(body).kind else {
        return false;
    };
    let Binder::Names(c_names) = &bound.binder else {
        return false;
    };
    let [c_var] = c_names.as_slice() else {
        return false;
    };
    let is_proj = |e: &Expr<'_>, idx: i32| {
        matches!(
            &strip_group(e).kind,
            ExprKind::GlobalCall { name: pn, slot: ps, arguments }
                if arguments.len() == 1
                    && is_tuple_index_op(pn.text, *ps, idx, model, env)
                    && matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == d_param)
        )
    };
    if !is_proj(&bound.domain, 1) {
        return false;
    }
    let Some((in_l, OperatorKind::In, in_r)) = as_binary(strip_group(predicate), env) else {
        return false;
    };
    if !is_proj(in_r, 2) {
        return false;
    }
    let ExprKind::Tuple(pair) = &strip_group(in_l).kind else {
        return false;
    };
    let [p1, p2] = pair.as_slice() else {
        return false;
    };
    matches!(
        (&strip_group(p1).kind, &strip_group(p2).kind),
        (ExprKind::Identifier(a), ExprKind::Identifier(b)) if *a == v_param && *b == c_var.text
    )
}

fn match_dag_pair(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(usize, usize)> {
    let expr = strip_group(expr);
    let target = if let ExprKind::GlobalRead { name, slot } = &expr.kind {
        if let Some((params, body)) = env.resolved_definition(name, Some(*slot)) {
            if !params.is_empty() {
                return None;
            }
            strip_group(body)
        } else {
            strip_group(nullary_operator_body(*slot, model)?)
        }
    } else {
        expr
    };
    let ExprKind::Tuple(items) = &target.kind else {
        return None;
    };
    let [v_expr, e_expr] = items.as_slice() else {
        return None;
    };
    match (&strip_group(v_expr).kind, &strip_group(e_expr).kind) {
        (ExprKind::StateRead { slot: vs, .. }, ExprKind::StateRead { slot: es, .. }) => {
            Some((*vs, *es))
        }
        _ => None,
    }
}

fn split_and_two<'a, 'src>(
    expr: &'a Expr<'src>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(&'a Expr<'src>, &'a Expr<'src>)> {
    match &strip_group(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() == 2 => Some((
            strip_group(&items[0].operand),
            strip_group(&items[1].operand),
        )),
        _ => {
            let (l, op, r) = as_binary(strip_group(expr), env)?;
            (op == OperatorKind::And).then_some((strip_group(l), strip_group(r)))
        }
    }
}

pub(super) fn match_dag_vertex_type_check(
    var: &str,
    dom_expr: &Expr<'_>,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let (vs_expr, OperatorKind::SetDifference, minus_expr) = as_binary(dom_expr, env)? else {
        return None;
    };
    let ExprKind::StateRead {
        slot: vertex_slot, ..
    } = &strip_group(vs_expr).kind
    else {
        return None;
    };
    let ExprKind::Set(minus_items) = &strip_group(minus_expr).kind else {
        return None;
    };
    if !matches!(minus_items.as_slice(), [only] if matches!(&strip_group(only).kind, ExprKind::Tuple(t) if t.is_empty()))
    {
        return None;
    }
    let (c1, c2) = split_and_two(body, env)?;
    let (node_in, round_in) = split_and_two(c1, env)?;
    let (node_call, OperatorKind::In, nodes_expr) = as_binary(node_in, env)? else {
        return None;
    };
    let ExprKind::GlobalCall {
        name: n_name,
        slot: n_slot,
        arguments: n_args,
    } = &strip_group(node_call).kind
    else {
        return None;
    };
    if n_args.len() != 1
        || !is_tuple_index_op(n_name.text, *n_slot, 1, model, env)
        || !matches!(&strip_group(&n_args[0]).kind, ExprKind::Identifier(n) if *n == var)
    {
        return None;
    }
    let nodes = const_small_set(strip_group(nodes_expr), model, native)?;
    if !match_round_in_pos_nat(round_in, var, model, env) {
        return None;
    }
    let edge_slot = match_children_prev_round(c2, var, *vertex_slot, model, env)?;
    Some(FastInvCheck::ForAllDagVertexTypedAndChildrenPrevRound(
        Box::new(DagVertexTypeSpec {
            vertex_slot: *vertex_slot,
            edge_slot,
            nodes,
            edges_in_verts_invariant: false,
        }),
    ))
}

fn match_round_in_pos_nat(
    expr: &Expr<'_>,
    var: &str,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> bool {
    let Some((rcall, OperatorKind::In, rhs)) = as_binary(expr, env) else {
        return false;
    };
    let ExprKind::GlobalCall {
        name,
        slot,
        arguments,
    } = &strip_group(rcall).kind
    else {
        return false;
    };
    if arguments.len() != 1
        || !is_round_op(name.text, *slot, model, env)
        || !matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == var)
    {
        return false;
    }
    let Some((nat_expr, OperatorKind::SetDifference, zero_set)) = as_binary(strip_group(rhs), env)
    else {
        return false;
    };
    let is_nat = match_int_range_or_nat(strip_group(nat_expr), model) == Some((0, i32::MAX));
    let is_zero = matches!(
        &strip_group(zero_set).kind,
        ExprKind::Set(items) if matches!(items.as_slice(), [only] if matches!(&strip_group(only).kind, ExprKind::Int(0)))
    );
    is_nat && is_zero
}

fn match_children_prev_round(
    expr: &Expr<'_>,
    var: &str,
    vertex_slot: usize,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<usize> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [b] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(c_names) = &b.binder else {
        return None;
    };
    let [c_var] = c_names.as_slice() else {
        return None;
    };
    let ExprKind::GlobalCall {
        name: ch_name,
        slot: ch_slot,
        arguments: ch_args,
    } = &strip_group(&b.domain).kind
    else {
        return None;
    };
    let [dag_arg, v_arg] = ch_args.as_slice() else {
        return None;
    };
    if !is_children_op(ch_name.text, *ch_slot, model, env)
        || !matches!(&strip_group(v_arg).kind, ExprKind::Identifier(n) if *n == var)
    {
        return None;
    }
    let (d_vert, d_edge) = match_dag_pair(dag_arg, model, env)?;
    if d_vert != vertex_slot {
        return None;
    }
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(strip_group(body), env)? else {
        return None;
    };
    let (sub_l, OperatorKind::Minus, sub_r) = as_binary(strip_group(eq_r), env)? else {
        return None;
    };
    let is_round_of = |e: &Expr<'_>, name_str: &str| {
        matches!(
            &strip_group(e).kind,
            ExprKind::GlobalCall { name, slot, arguments }
                if arguments.len() == 1
                    && is_round_op(name.text, *slot, model, env)
                    && matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == name_str)
        )
    };
    (is_round_of(eq_l, c_var.text)
        && is_round_of(sub_l, var)
        && matches!(&strip_group(sub_r).kind, ExprKind::Int(1)))
    .then_some(d_edge)
}

fn eval_const_round_checks(
    outer_var: &str,
    outer_dom: &[Value],
    (outer_cond, thresh_expr, target_expr): (&Expr<'_>, &Expr<'_>, &Expr<'_>),
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<Vec<(i32, Value)>> {
    let env = model.environment();
    if env.constant(outer_var).is_some()
        || model
            .variables()
            .any(|v| model.executable().evaluator_name(v.id) == outer_var)
    {
        return None;
    }
    let mut checks = Vec::new();
    let mut eval = diodor_eval::Evaluator::new(native);
    for r_val in outer_dom {
        let mut frame = diodor_eval::ValueFrame::new();
        frame.insert(outer_var.to_owned(), r_val.clone());
        let ctx = diodor_eval::Context::new(env, &frame);
        let holds = eval.predicate(outer_cond, ctx).ok()?;
        if !eval.effects().is_empty() {
            return None;
        }
        if !holds {
            continue;
        }
        let thresh = eval.evaluate(thresh_expr, ctx).ok()?.as_int()?;
        let target = eval.evaluate(target_expr, ctx).ok()?;
        if !eval.effects().is_empty() {
            return None;
        }
        checks.push((thresh, target));
    }
    Some(checks)
}

pub(super) fn match_forall_round_log_contains(
    outer_var: &str,
    outer_dom: &[Value],
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let (outer_cond, OperatorKind::Implies, inner_q) =
        as_binary(strip_group(body), model.environment())?
    else {
        return None;
    };
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body: inner_body,
    } = &strip_group(inner_q).kind
    else {
        return None;
    };
    let [b] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(n_names) = &b.binder else {
        return None;
    };
    let [n_var] = n_names.as_slice() else {
        return None;
    };
    let inner_dom = const_small_set(strip_group(&b.domain), model, native)?;
    let (round_ge, OperatorKind::Implies, exists_expr) =
        as_binary(strip_group(inner_body), model.environment())?
    else {
        return None;
    };
    let (r_lhs, OperatorKind::GreaterEqual, thresh_expr) =
        as_binary(strip_group(round_ge), model.environment())?
    else {
        return None;
    };
    let round_slot = match_slot_indexed_by(strip_group(r_lhs), n_var.text)?;
    let (log_slot, target_expr) = match_exists_domain_log_eq(exists_expr, n_var.text, model)?;
    let checks = eval_const_round_checks(
        outer_var,
        outer_dom,
        (outer_cond, thresh_expr, target_expr),
        model,
        native,
    )?;
    Some(FastInvCheck::ForAllRoundLogContains(Box::new(
        ForAllRoundLogContainsSpec {
            domain: inner_dom,
            round_slot,
            log_slot,
            checks,
        },
    )))
}

fn match_exists_domain_log_eq<'a, 'src>(
    expr: &'a Expr<'src>,
    n_var: &str,
    model: &Model<'_, '_, '_, '_>,
) -> Option<(usize, &'a Expr<'src>)> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [b] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(i_names) = &b.binder else {
        return None;
    };
    let [i_var] = i_names.as_slice() else {
        return None;
    };
    let ExprKind::Prefix { operator, operand } = &strip_group(&b.domain).kind else {
        return None;
    };
    if operator.kind != OperatorKind::Domain {
        return None;
    }
    let log_slot = match_slot_indexed_by(strip_group(operand), n_var)?;
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(strip_group(body), model.environment())?
    else {
        return None;
    };
    let indexed_slot = match_slot_double_indexed(strip_group(eq_l), n_var, i_var.text)?;
    (indexed_slot == log_slot).then_some((log_slot, strip_group(eq_r)))
}
