use std::sync::Arc;

use diodor_model::{DeclarationKind, Model};
use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::{Native, Value};

use super::const_set::{
    MAX_CONST_FINITE_ELEMS, compile_const_set_spec, const_int, const_small_set, const_value,
    elem_in_const_set_checked, homogeneous_finite_elems, int_range_len, nullary_operator_body,
    strip_group,
};
use super::dag::{
    match_dag_vertex_type_check, match_forall_round_log_contains, match_seq_prefix_compatible,
    match_slot_seq_contains_const, match_slot_seq_prefix_compatible,
};
use super::{
    ConstSetFilterLeNeSpec, ConstSetSpec, FastInvCheck, FlatNotExistsDistinctPairSpec,
    ForAllFuncInIntRangeSpec, ForAllFuncLenLeSpec, ForAllNestedFuncLenLeSpec,
    ForAllPairFuncSeqPrefixSpec, ForAllPairNotBothEqSpec, ForAllSetPairFieldSpec,
    NotExistsDistinctPairSpec, SlotEqConstOrExistsRecSpec, SlotsNotBothEqSpec,
};

pub(super) fn as_binary<'a, 'src>(
    expr: &'a Expr<'src>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(&'a Expr<'src>, OperatorKind, &'a Expr<'src>)> {
    match &expr.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } => Some((left, operator.kind, right)),
        ExprKind::Call { name, arguments } if arguments.len() == 2 => Some((
            &arguments[0],
            env.builtin_binary_op(name.text)?,
            &arguments[1],
        )),
        _ => None,
    }
}

pub(crate) fn compile_fast_inv_check(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    compile_fast_inv_check_in_env(expr, model, model.environment(), native)
}

pub(crate) fn compile_fast_inv_check_in_env(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let expr = strip_group(expr);
    if let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &expr.kind
    {
        if let Some(check) = compile_forall_check(bounds, strip_group(body), model, env, native) {
            return Some(check);
        }
        return compile_flattened_forall_pair_not_both(
            bounds,
            strip_group(body),
            model,
            env,
            native,
        );
    }
    if let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &expr.kind
    {
        return match_slot_seq_contains_const(bounds, strip_group(body), env, native);
    }
    if let ExprKind::GlobalCall { .. } = &expr.kind {
        return match_slot_seq_prefix_compatible(expr, model, env);
    }
    if let ExprKind::Prefix { operator, operand } = &expr.kind
        && operator.kind == OperatorKind::Not
    {
        return compile_not_exists_check(strip_group(operand), model, native)
            .or_else(|| compile_flat_not_exists_pair(strip_group(operand), model, env, native));
    }
    if let ExprKind::Junction {
        kind: OperatorKind::Or,
        items,
    } = &expr.kind
        && let Some(first) = items.first()
    {
        if items.len() == 2
            && let Some(check) = compile_slot_eq_const_or_exists_rec(
                strip_group(&items[0].operand),
                strip_group(&items[1].operand),
                model,
                env,
                native,
            )
        {
            return Some(check);
        }
        return match_slot_eq_const(strip_group(&first.operand), model);
    }
    let (left, op, right) = as_binary(expr, env)?;
    compile_binary_inv_check(strip_group(left), op, strip_group(right), model, native)
}

fn compile_flattened_forall_pair_not_both(
    bounds: &[diodor_syntax::Bound<'_>],
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let [bound] = bounds else { return None };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [v1, v2] = names.as_slice() else {
        return None;
    };
    let domain = const_small_set(strip_group(&bound.domain), model, native)?;
    let ExprKind::Prefix { operator, operand } = &body.kind else {
        return None;
    };
    if operator.kind != OperatorKind::Not {
        return None;
    }
    let (lhs, OperatorKind::And, rhs) = as_binary(strip_group(operand), env)? else {
        return None;
    };
    let (slots_a, val_a) =
        match_flat_chain_eq_const(strip_group(lhs), v1.text, &domain, env, native)?;
    let (slots_b, val_b) =
        match_flat_chain_eq_const(strip_group(rhs), v2.text, &domain, env, native)?;
    if slots_a != slots_b {
        return None;
    }
    Some(FastInvCheck::SlotsNotBothEqConst(Box::new(
        SlotsNotBothEqSpec {
            slots: slots_a.into_boxed_slice(),
            val_a,
            val_b,
        },
    )))
}

fn match_flat_chain_eq_const(
    expr: &Expr<'_>,
    var: &str,
    domain: &[Value],
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<(Vec<usize>, Value)> {
    let (lhs, OperatorKind::Equal, rhs) = as_binary(expr, env)? else {
        return None;
    };
    let val = const_literal_in_env(strip_group(rhs), env)?;
    let mut keys = Vec::new();
    let mut slots = Vec::new();
    let mut cur = strip_group(lhs);
    while let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &cur.kind
    {
        let (cl, OperatorKind::Equal, cr) = as_binary(strip_group(condition), env)? else {
            return None;
        };
        if !matches!(&strip_group(cl).kind, ExprKind::Identifier(n) if *n == var) {
            return None;
        }
        let key_val = const_literal_in_env(strip_group(cr), env)?;
        let ExprKind::StateRead { slot, .. } = &strip_group(then_branch).kind else {
            return None;
        };
        keys.push(key_val);
        slots.push(*slot);
        cur = strip_group(else_branch);
    }
    if keys.len() != domain.len() {
        return None;
    }
    // Verify every domain element maps to one of the matched IF-chain keys.
    let mut ordered_slots = Vec::with_capacity(domain.len());
    for dom_elem in domain {
        let pos = keys.iter().position(|k| {
            k.same_representation(dom_elem) || native.eq(k, dom_elem).ok() == Some(true)
        })?;
        ordered_slots.push(slots[pos]);
    }
    Some((ordered_slots, val))
}

fn const_literal_in_env(expr: &Expr<'_>, env: &diodor_eval::Environment<'_, '_>) -> Option<Value> {
    match &expr.kind {
        ExprKind::Boolean(b) => Some(Value::bool(*b)),
        ExprKind::Int(n) => Some(Value::int(*n)),
        ExprKind::String(s) => Some(Value::string(s.as_ref())),
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).cloned(),
        _ => None,
    }
}

fn compile_le_inv_check(
    lhs: &Expr<'_>,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
) -> Option<FastInvCheck> {
    if let (ExprKind::StateRead { slot: l, .. }, ExprKind::StateRead { slot: r, .. }) =
        (&lhs.kind, &rhs.kind)
    {
        return Some(FastInvCheck::SlotIntLeSlot {
            left: *l,
            right: *r,
        });
    }
    if let ExprKind::StateRead { slot, .. } = &lhs.kind
        && let Some(hi) = const_value(rhs, model).and_then(|v| v.as_int())
    {
        return Some(FastInvCheck::SlotIntLeConst { slot: *slot, hi });
    }
    if let ExprKind::GlobalCall {
        slot: len_slot,
        arguments,
        ..
    } = &lhs.kind
        && is_standard_sequences_op(*len_slot, "Len", model)
        && let [arg] = arguments.as_slice()
        && let ExprKind::StateRead { slot, .. } = &strip_group(arg).kind
        && let Some(hi) = const_value(rhs, model).and_then(|v| v.as_int())
        && let Ok(max_len) = usize::try_from(hi)
    {
        return Some(FastInvCheck::SlotSeqLenLeConst {
            slot: *slot,
            max_len,
        });
    }
    None
}

fn compile_binary_inv_check(
    lhs: &Expr<'_>,
    op: OperatorKind,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    match op {
        OperatorKind::LessEqual => return compile_le_inv_check(lhs, rhs, model),
        OperatorKind::Equal => {
            if let (ExprKind::StateRead { slot: l, .. }, ExprKind::StateRead { slot: r, .. }) =
                (&lhs.kind, &rhs.kind)
            {
                return Some(FastInvCheck::SlotEqSlot {
                    left: *l,
                    right: *r,
                });
            }
            if let ExprKind::StateRead { slot, .. } = &lhs.kind
                && let Some(value) = const_value(rhs, model)
            {
                return Some(FastInvCheck::SlotEqConst { slot: *slot, value });
            }
            if let ExprKind::Field { target, field } = &lhs.kind
                && let ExprKind::StateRead { slot, .. } = &strip_group(target).kind
                && let Some(value) = const_value(rhs, model)
            {
                return Some(FastInvCheck::SlotFieldEqConst {
                    slot: *slot,
                    field: Arc::from(field.text),
                    value,
                });
            }
        }
        OperatorKind::NotIn => {
            if let ExprKind::StateRead { slot, .. } = &rhs.kind
                && let Some(elem) = const_value(lhs, model)
            {
                return Some(FastInvCheck::ConstNotInSlot { slot: *slot, elem });
            }
        }
        OperatorKind::In => return compile_in_check(lhs, rhs, model, native),
        OperatorKind::SubsetEqual => return compile_subset_check(lhs, rhs, model, native),
        OperatorKind::Or => return match_slot_eq_const(lhs, model),
        _ => {}
    }
    None
}

fn compile_in_check(
    lhs: &Expr<'_>,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let ExprKind::StateRead { slot, .. } = &lhs.kind else {
        return None;
    };
    if is_standard_boolean(rhs, model) {
        return Some(FastInvCheck::SlotIsBool { slot: *slot });
    }
    if let Some((left, op, right)) = as_binary(rhs, model.environment())
        && op == OperatorKind::Range
        && let Some(lo) = const_int(left, model, 0)
        && let Some(hi) = const_int(right, model, 0)
    {
        return Some(FastInvCheck::SlotInIntRange {
            slot: *slot,
            lo,
            hi,
        });
    }
    if let Some(check) = compile_slot_in_compound_set(*slot, rhs, model, native) {
        return Some(check);
    }
    let elems = const_small_set(rhs, model, native)?;
    Some(FastInvCheck::SlotInConstSet { slot: *slot, elems })
}

fn compile_slot_in_compound_set(
    slot: usize,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    match compile_const_set_spec(rhs, model, native, 0)? {
        ConstSetSpec::Bool => Some(FastInvCheck::SlotIsBool { slot }),
        ConstSetSpec::IntRange { lo, hi } => Some(FastInvCheck::SlotInIntRange { slot, lo, hi }),
        ConstSetSpec::Finite(elems) => Some(FastInvCheck::SlotInConstSet { slot, elems }),
        ConstSetSpec::RecordSet(fields) => Some(FastInvCheck::SlotInRecordSet { slot, fields }),
        ConstSetSpec::RecordSetUnion(variants) => {
            Some(FastInvCheck::SlotInRecordSetUnion { slot, variants })
        }
        ConstSetSpec::FuncSet { domain, range } => Some(FastInvCheck::SlotInFuncSet {
            slot,
            domain,
            range: *range,
        }),
        spec @ (ConstSetSpec::CartesianProduct(_)
        | ConstSetSpec::GeneralUnion { .. }
        | ConstSetSpec::Subset(_)
        | ConstSetSpec::Seq(_)) => Some(FastInvCheck::SlotInConstSpec { slot, spec }),
        ConstSetSpec::ScalarUnion { .. } => None,
    }
}

fn compile_slot_subset_direct(
    slot: usize,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    if let Some(spec) = compile_const_set_spec(rhs, model, native, 0) {
        match spec {
            ConstSetSpec::RecordSet(fields) => {
                return Some(FastInvCheck::SlotSubsetRecordSet { slot, fields });
            }
            ConstSetSpec::RecordSetUnion(variants) => {
                return Some(FastInvCheck::SlotSubsetRecordSetUnion { slot, variants });
            }
            ConstSetSpec::FuncSet { domain, range } => {
                return Some(FastInvCheck::SlotSubsetFuncSet {
                    slot,
                    domain,
                    range: *range,
                });
            }
            spec @ (ConstSetSpec::CartesianProduct(_) | ConstSetSpec::GeneralUnion { .. }) => {
                return Some(FastInvCheck::SlotSubsetConstSpec { slot, spec });
            }
            _ => {}
        }
    }
    const_small_set(rhs, model, native)
        .map(|elems| FastInvCheck::SlotSubsetConstSet { slot, elems })
}

fn compile_subset_check(
    lhs: &Expr<'_>,
    rhs: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    if let ExprKind::StateRead { slot, .. } = &lhs.kind
        && let Some(check) = compile_slot_subset_direct(*slot, rhs, model, native)
    {
        return Some(check);
    }
    let ExprKind::StateRead {
        slot: target_slot, ..
    } = &rhs.kind
    else {
        return None;
    };
    let ExprKind::SetFilter { bound, predicate } = &lhs.kind else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [var] = names.as_slice() else {
        return None;
    };
    let dom = strip_group(&bound.domain);
    let pred = strip_group(predicate);
    if let ExprKind::StateRead {
        slot: domain_slot, ..
    } = &dom.kind
        && let Some((fn_slot, bound_slot)) =
            match_indexed_le_slot(pred, var.text, model.environment())
    {
        return Some(FastInvCheck::SetFilterLeSubset {
            domain_slot: *domain_slot,
            fn_slot,
            bound_slot,
            target_slot: *target_slot,
        });
    }
    if let Some(domain) = const_small_set(dom, model, native)
        && let ExprKind::Binary {
            left,
            operator,
            right,
        } = &pred.kind
        && operator.kind == OperatorKind::And
        && let Some((fn_le_slot, bound_slot)) =
            match_indexed_le_slot(strip_group(left), var.text, model.environment())
        && let Some((fn_ne_slot, ne_val)) =
            match_indexed_ne_const(strip_group(right), var.text, model)
    {
        return Some(FastInvCheck::ConstSetFilterLeNeSubset(Box::new(
            ConstSetFilterLeNeSpec {
                domain,
                fn_le_slot,
                bound_slot,
                fn_ne_slot,
                ne_val,
                target_slot: *target_slot,
            },
        )));
    }
    None
}

fn match_indexed_le_slot(
    expr: &Expr<'_>,
    var: &str,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(usize, usize)> {
    let (left, op, right) = as_binary(expr, env)?;
    if op != OperatorKind::LessEqual {
        return None;
    }
    let fn_slot = match_slot_indexed_by(strip_group(left), var)?;
    let ExprKind::StateRead {
        slot: bound_slot, ..
    } = &strip_group(right).kind
    else {
        return None;
    };
    Some((fn_slot, *bound_slot))
}

fn match_indexed_ne_const(
    expr: &Expr<'_>,
    var: &str,
    model: &Model<'_, '_, '_, '_>,
) -> Option<(usize, Value)> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &expr.kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::NotEqual {
        return None;
    }
    let fn_slot = match_slot_indexed_by(strip_group(left), var)?;
    let val = const_value(strip_group(right), model)?;
    Some((fn_slot, val))
}

pub(super) fn match_slot_indexed_by(expr: &Expr<'_>, var: &str) -> Option<usize> {
    let ExprKind::Index { target, arguments } = &expr.kind else {
        return None;
    };
    let [arg] = arguments.as_slice() else {
        return None;
    };
    let ExprKind::StateRead { slot, .. } = &strip_group(target).kind else {
        return None;
    };
    let ExprKind::Identifier(name) = &strip_group(arg).kind else {
        return None;
    };
    (*name == var).then_some(*slot)
}

fn match_slot_eq_const(expr: &Expr<'_>, model: &Model<'_, '_, '_, '_>) -> Option<FastInvCheck> {
    let (lhs, op, rhs) = as_binary(expr, model.environment())?;
    if op != OperatorKind::Equal {
        return None;
    }
    let lhs = strip_group(lhs);
    let rhs = strip_group(rhs);
    if let ExprKind::StateRead { slot, .. } = &lhs.kind
        && let Some(value) = const_value(rhs, model)
    {
        return Some(FastInvCheck::SlotEqConst { slot: *slot, value });
    }
    if let ExprKind::StateRead { slot, .. } = &rhs.kind
        && let Some(value) = const_value(lhs, model)
    {
        return Some(FastInvCheck::SlotEqConst { slot: *slot, value });
    }
    None
}

pub(super) fn expand_small_spec(spec: &ConstSetSpec) -> Option<Vec<Value>> {
    match spec {
        ConstSetSpec::Finite(elems) => Some(elems.clone()),
        ConstSetSpec::IntRange { lo, hi } => {
            let len = int_range_len(*lo, *hi)?;
            if len > MAX_CONST_FINITE_ELEMS {
                return None;
            }
            Some((*lo..=*hi).map(Value::int).collect())
        }
        ConstSetSpec::Bool => Some(vec![Value::bool(false), Value::bool(true)]),
        _ => None,
    }
}

pub(super) fn merge_finite_union(
    lhs: &ConstSetSpec,
    rhs: &ConstSetSpec,
    native: Native<'_>,
) -> Option<Vec<Value>> {
    let mut combined = expand_small_spec(lhs)?;
    let right = expand_small_spec(rhs)?;
    if combined.len() + right.len() > MAX_CONST_FINITE_ELEMS {
        return None;
    }
    combined.extend(right);
    homogeneous_finite_elems(&Value::set(combined), native, MAX_CONST_FINITE_ELEMS)
}

pub(super) fn compile_set_minus(
    lhs: &ConstSetSpec,
    rhs: &ConstSetSpec,
    native: Native<'_>,
) -> Option<Vec<Value>> {
    let left = expand_small_spec(lhs)?;
    let right = expand_small_spec(rhs)?;
    let mut kept = Vec::with_capacity(left.len());
    for item in left {
        if !elem_in_const_set_checked(&item, &right, native)? {
            kept.push(item);
        }
    }
    homogeneous_finite_elems(&Value::set(kept), native, MAX_CONST_FINITE_ELEMS)
}

pub(super) fn is_standard_sequences_op(
    slot: usize,
    op_name: &str,
    model: &Model<'_, '_, '_, '_>,
) -> bool {
    model
        .executable()
        .program()
        .declarations()
        .get(slot)
        .is_some_and(|decl| {
            decl.kind == DeclarationKind::Standard
                && decl.module == "Sequences"
                && decl.name == Some(op_name)
        })
}

type RecordFields = Vec<(Arc<str>, ConstSetSpec)>;

pub(super) fn merge_record_set_union(
    lhs: ConstSetSpec,
    rhs: ConstSetSpec,
) -> Result<Vec<RecordFields>, (ConstSetSpec, ConstSetSpec)> {
    const MAX_VARIANTS: usize = 16;
    match (lhs, rhs) {
        (ConstSetSpec::RecordSet(a), ConstSetSpec::RecordSet(b)) => Ok(vec![a, b]),
        (ConstSetSpec::RecordSetUnion(mut a), ConstSetSpec::RecordSet(b))
            if a.len() < MAX_VARIANTS =>
        {
            a.push(b);
            Ok(a)
        }
        (ConstSetSpec::RecordSet(a), ConstSetSpec::RecordSetUnion(mut b))
            if b.len() < MAX_VARIANTS =>
        {
            b.insert(0, a);
            Ok(b)
        }
        (ConstSetSpec::RecordSetUnion(mut a), ConstSetSpec::RecordSetUnion(b))
            if a.len() + b.len() <= MAX_VARIANTS =>
        {
            a.extend(b);
            Ok(a)
        }
        (l, r) => Err((l, r)),
    }
}

fn compile_forall_check(
    bounds: &[diodor_syntax::Bound<'_>],
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let [bound] = bounds else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let dom_expr = strip_group(&bound.domain);
    match names.as_slice() {
        [var] => match_dag_vertex_type_check(var.text, dom_expr, body, model, env, native)
            .or_else(|| compile_forall_single(var.text, dom_expr, body, model, native)),
        [v1, v2] => compile_forall_double(v1.text, v2.text, dom_expr, body, model, env, native),
        _ => None,
    }
}

fn compile_forall_single(
    var: &str,
    dom_expr: &Expr<'_>,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    if let ExprKind::StateRead {
        slot: edge_slot, ..
    } = &dom_expr.kind
        && let Some(vertex_slot) = match_pair_tuple_in_slot(var, body, model)
    {
        return Some(FastInvCheck::ForAllPairTupleInSlot {
            edge_slot: *edge_slot,
            vertex_slot,
        });
    }
    let domain = const_small_set(dom_expr, model, native)?;
    if let Some(check) = match_forall_round_log_contains(var, &domain, body, model, native) {
        return Some(check);
    }
    let (lhs, op, rhs) = as_binary(body, model.environment())?;
    let lhs = strip_group(lhs);
    let rhs = strip_group(rhs);
    match op {
        OperatorKind::LessEqual => {
            let bound_int = const_int(rhs, model, 0)?;
            if let Some(slot) = match_slot_indexed_by(lhs, var) {
                return Some(FastInvCheck::ForAllFuncLeConst {
                    slot,
                    domain,
                    bound: bound_int,
                });
            }
            if let ExprKind::GlobalCall {
                slot: len_slot,
                arguments,
                ..
            } = &lhs.kind
                && let [seq_arg] = arguments.as_slice()
                && is_standard_sequences_op(*len_slot, "Len", model)
                && let Some(slot) = match_slot_indexed_by(strip_group(seq_arg), var)
                && let Ok(bound) = usize::try_from(bound_int)
            {
                return Some(FastInvCheck::ForAllFuncLenLeConst(Box::new(
                    ForAllFuncLenLeSpec {
                        slot,
                        domain,
                        bound,
                    },
                )));
            }
        }
        OperatorKind::In => {
            let slot = match_slot_indexed_by(lhs, var)?;
            if let Some((lo, hi)) = match_int_range_or_nat(rhs, model) {
                return Some(FastInvCheck::ForAllFuncInIntRange(Box::new(
                    ForAllFuncInIntRangeSpec {
                        slot,
                        domain,
                        lo,
                        hi,
                    },
                )));
            }
        }
        _ => {}
    }
    None
}

fn compile_forall_double(
    v1: &str,
    v2: &str,
    dom_expr: &Expr<'_>,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    if let ExprKind::StateRead { slot, .. } = &dom_expr.kind {
        if let Some((lhs, OperatorKind::Equal, rhs)) = as_binary(body, model.environment())
            && matches!(
                (&strip_group(lhs).kind, &strip_group(rhs).kind),
                (ExprKind::Identifier(a), ExprKind::Identifier(b))
                    if (*a == v1 && *b == v2) || (*a == v2 && *b == v1)
            )
        {
            return Some(FastInvCheck::SlotSetCardLeOne { slot: *slot });
        }
        if let Some((lhs, OperatorKind::Implies, rhs)) = as_binary(body, model.environment())
            && let Some(key_field) = match_pair_field_eq(strip_group(lhs), v1, v2, model)
            && let Some(val_field) = match_pair_field_eq(strip_group(rhs), v1, v2, model)
        {
            return Some(FastInvCheck::ForAllSetPairFieldImpliesFieldEq(Box::new(
                ForAllSetPairFieldSpec {
                    slot: *slot,
                    key_field: Arc::from(key_field),
                    val_field: Arc::from(val_field),
                },
            )));
        }
    }
    let domain = const_small_set(dom_expr, model, native)?;
    compile_forall_pair_body(v1, v2, domain, body, model, env)
}

pub(super) fn match_int_range_or_nat(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
) -> Option<(i32, i32)> {
    if let ExprKind::GlobalRead {
        name: "Nat",
        slot: decl_slot,
    } = &expr.kind
        && model
            .executable()
            .program()
            .declarations()
            .get(*decl_slot)
            .is_some_and(|decl| decl.kind == DeclarationKind::Standard && decl.module == "Naturals")
    {
        return Some((0, i32::MAX));
    }
    let (left, op, right) = as_binary(expr, model.environment())?;
    if op != OperatorKind::Range {
        return None;
    }
    let lo = const_int(left, model, 0)?;
    let hi = const_int(right, model, 0)?;
    Some((lo, hi))
}

fn match_pair_field_eq<'a>(
    expr: &'a Expr<'a>,
    v1: &str,
    v2: &str,
    model: &Model<'_, '_, '_, '_>,
) -> Option<&'a str> {
    let (lhs, op, rhs) = as_binary(expr, model.environment())?;
    if op != OperatorKind::Equal {
        return None;
    }
    let (
        ExprKind::Field {
            target: t1,
            field: f1,
        },
        ExprKind::Field {
            target: t2,
            field: f2,
        },
    ) = (&strip_group(lhs).kind, &strip_group(rhs).kind)
    else {
        return None;
    };
    if f1.text != f2.text {
        return None;
    }
    matches!(
        (&strip_group(t1).kind, &strip_group(t2).kind),
        (ExprKind::Identifier(a), ExprKind::Identifier(b))
            if (*a == v1 && *b == v2) || (*a == v2 && *b == v1)
    )
    .then_some(f1.text)
}

fn match_pair_tuple_in_slot(
    var: &str,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
) -> Option<usize> {
    let (c1, c2) = match &body.kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() == 2 => (
            strip_group(&items[0].operand),
            strip_group(&items[1].operand),
        ),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => (strip_group(left), strip_group(right)),
        _ => return None,
    };
    // c1: e = <<e[1], e[2]>>
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(c1, model.environment())? else {
        return None;
    };
    if !matches!(&strip_group(eq_l).kind, ExprKind::Identifier(n) if *n == var) {
        return None;
    }
    let ExprKind::Tuple(elems) = &strip_group(eq_r).kind else {
        return None;
    };
    let [t1, t2] = elems.as_slice() else {
        return None;
    };
    if !is_var_index_int(t1, var, 1) || !is_var_index_int(t2, var, 2) {
        return None;
    }
    // c2: {e[1], e[2]} \subseteq vertex_slot
    let (sub_l, OperatorKind::SubsetEqual, sub_r) = as_binary(c2, model.environment())? else {
        return None;
    };
    let ExprKind::Set(set_elems) = &strip_group(sub_l).kind else {
        return None;
    };
    let [s1, s2] = set_elems.as_slice() else {
        return None;
    };
    if !((is_var_index_int(s1, var, 1) && is_var_index_int(s2, var, 2))
        || (is_var_index_int(s1, var, 2) && is_var_index_int(s2, var, 1)))
    {
        return None;
    }
    let ExprKind::StateRead { slot, .. } = &strip_group(sub_r).kind else {
        return None;
    };
    Some(*slot)
}

pub(super) fn is_var_index_int(expr: &Expr<'_>, var: &str, idx: i32) -> bool {
    let ExprKind::Index { target, arguments } = &strip_group(expr).kind else {
        return false;
    };
    let [arg] = arguments.as_slice() else {
        return false;
    };
    matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == var)
        && matches!(&strip_group(arg).kind, ExprKind::Int(n) if *n == idx)
}

fn is_distinct_pair_ne(expr: &Expr<'_>, v1: &str, v2: &str, model: &Model<'_, '_, '_, '_>) -> bool {
    let Some((ne_l, OperatorKind::NotEqual, ne_r)) =
        as_binary(strip_group(expr), model.environment())
    else {
        return false;
    };
    matches!(
        (&strip_group(ne_l).kind, &strip_group(ne_r).kind),
        (ExprKind::Identifier(a), ExprKind::Identifier(b))
            if (*a == v1 && *b == v2) || (*a == v2 && *b == v1)
    )
}

fn compile_not_exists_check(
    operand: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let target = if let ExprKind::GlobalRead { slot, .. } = &operand.kind {
        strip_group(nullary_operator_body(*slot, model)?)
    } else {
        operand
    };
    let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &target.kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [v1, v2] = names.as_slice() else {
        return None;
    };
    let domain = const_small_set(strip_group(&bound.domain), model, native)?;
    let ExprKind::Junction {
        kind: OperatorKind::And,
        items,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let [item0, item1, item2, item3] = items.as_slice() else {
        return None;
    };
    if !is_distinct_pair_ne(&item0.operand, v1.text, v2.text, model) {
        return None;
    }
    let (eq_l, OperatorKind::Equal, eq_r) =
        as_binary(strip_group(&item1.operand), model.environment())?
    else {
        return None;
    };
    let s_eq1 = match_slot_indexed_by(strip_group(eq_l), v1.text)?;
    let s_eq2 = match_slot_indexed_by(strip_group(eq_r), v2.text)?;
    if s_eq1 != s_eq2 {
        return None;
    }
    let (s_c1, c1) = match_indexed_eq_const(strip_group(&item2.operand), v1.text, model)?;
    let (s_c2, c2) = match_indexed_eq_const(strip_group(&item3.operand), v2.text, model)?;
    if s_c1 != s_c2 || native.eq(&c1, &c2).ok() != Some(true) {
        return None;
    }
    Some(FastInvCheck::NotExistsDistinctPairEqAndConst(Box::new(
        NotExistsDistinctPairSpec {
            domain,
            eq_slot: s_eq1,
            const_slot: s_c1,
            const_val: c1,
        },
    )))
}

type FlatPairDisjunct = ((usize, usize), (usize, usize), Value);
type FilteredSetDomain = (usize, Option<(Arc<str>, Value)>);

fn match_flat_pair_disjunct(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FlatPairDisjunct> {
    let ExprKind::Junction {
        kind: OperatorKind::And,
        items,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [i0, i1, i2] = items.as_slice() else {
        return None;
    };
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(strip_group(&i0.operand), env)? else {
        return None;
    };
    let (ExprKind::StateRead { slot: e1, .. }, ExprKind::StateRead { slot: e2, .. }) =
        (&strip_group(eq_l).kind, &strip_group(eq_r).kind)
    else {
        return None;
    };
    let (c1_l, OperatorKind::Equal, c1_r) = as_binary(strip_group(&i1.operand), env)? else {
        return None;
    };
    let (c2_l, OperatorKind::Equal, c2_r) = as_binary(strip_group(&i2.operand), env)? else {
        return None;
    };
    let (ExprKind::StateRead { slot: s1, .. }, ExprKind::StateRead { slot: s2, .. }) =
        (&strip_group(c1_l).kind, &strip_group(c2_l).kind)
    else {
        return None;
    };
    let v1 = const_literal_in_env(strip_group(c1_r), env).or_else(|| const_value(c1_r, model))?;
    let v2 = const_literal_in_env(strip_group(c2_r), env).or_else(|| const_value(c2_r, model))?;
    if native.eq(&v1, &v2).ok() != Some(true) || e1 == e2 || s1 == s2 {
        return None;
    }
    Some(((*e1, *s1), (*e2, *s2), v1))
}

fn compile_flat_not_exists_pair(
    operand: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let ExprKind::Junction {
        kind: OperatorKind::Or,
        items,
    } = &operand.kind
    else {
        return None;
    };
    if items.len() < 2 {
        return None;
    }
    let mut endpoints: Vec<(usize, usize)> = Vec::new();
    let mut seen_pairs: Vec<(usize, usize)> = Vec::with_capacity(items.len());
    let mut shared_val: Option<Value> = None;
    for item in items {
        let (p1, p2, val) = match_flat_pair_disjunct(&item.operand, model, env, native)?;
        if let Some(prev) = &shared_val {
            if native.eq(prev, &val).ok() != Some(true) {
                return None;
            }
        } else {
            shared_val = Some(val);
        }
        let idx1 = endpoints.iter().position(|&p| p == p1).unwrap_or_else(|| {
            endpoints.push(p1);
            endpoints.len() - 1
        });
        let idx2 = endpoints.iter().position(|&p| p == p2).unwrap_or_else(|| {
            endpoints.push(p2);
            endpoints.len() - 1
        });
        if idx1 == idx2 || seen_pairs.contains(&(idx1, idx2)) {
            return None;
        }
        seen_pairs.push((idx1, idx2));
    }
    let n = endpoints.len();
    if !(2..=16).contains(&n) || seen_pairs.len() != n * (n - 1) {
        return None;
    }
    let eq_slots: Box<[usize]> = endpoints.iter().map(|&(e, _)| e).collect();
    let const_slots: Box<[usize]> = endpoints.iter().map(|&(_, s)| s).collect();
    Some(FastInvCheck::FlatNotExistsDistinctPairEqAndConst(Box::new(
        FlatNotExistsDistinctPairSpec {
            eq_slots,
            const_slots,
            const_val: shared_val?,
        },
    )))
}

fn match_record_field_of<'a>(expr: &'a Expr<'_>, var: &str) -> Option<&'a str> {
    let ExprKind::Field { target, field } = &strip_group(expr).kind else {
        return None;
    };
    matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == var).then_some(field.text)
}

fn resolve_filtered_set_domain(
    dom: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<FilteredSetDomain> {
    let dom = strip_group(dom);
    if let ExprKind::StateRead { slot, .. } = &dom.kind {
        return Some((*slot, None));
    }
    let inner = match &dom.kind {
        ExprKind::GlobalRead { name, slot } => {
            let (params, body) = env.resolved_definition(name, Some(*slot))?;
            if !params.is_empty() {
                return None;
            }
            strip_group(body)
        }
        ExprKind::SetFilter { .. } => dom,
        _ => return None,
    };
    let ExprKind::SetFilter { bound, predicate } = &inner.kind else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [bname] = names.as_slice() else {
        return None;
    };
    let ExprKind::StateRead { slot: set_slot, .. } = &strip_group(&bound.domain).kind else {
        return None;
    };
    let (lhs, OperatorKind::Equal, rhs) = as_binary(strip_group(predicate), env)? else {
        return None;
    };
    let field = match_record_field_of(lhs, bname.text)?;
    let val = const_literal_in_env(strip_group(rhs), env).or_else(|| const_value(rhs, model))?;
    Some((*set_slot, Some((Arc::from(field), val))))
}

fn match_exists_rec_body(
    body: &Expr<'_>,
    (mvar, slot): (&str, usize),
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<(Arc<str>, Arc<str>, Vec<Value>)> {
    let (c0, c1) = match &strip_group(body).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => (strip_group(left), strip_group(right)),
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() == 2 => (
            strip_group(&items[0].operand),
            strip_group(&items[1].operand),
        ),
        _ => return None,
    };
    let (al, OperatorKind::Equal, ar) = as_binary(c0, env)? else {
        return None;
    };
    let val_field = match_record_field_of(al, mvar)?;
    if !matches!(&strip_group(ar).kind, ExprKind::StateRead { slot: s, .. } if *s == slot) {
        return None;
    }
    let (bl, OperatorKind::In, br) = as_binary(c1, env)? else {
        return None;
    };
    let in_field = match_record_field_of(bl, mvar)?;
    let in_elems = const_small_set(strip_group(br), model, native)?;
    Some((Arc::from(val_field), Arc::from(in_field), in_elems))
}

fn compile_slot_eq_const_or_exists_rec(
    first: &Expr<'_>,
    second: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<FastInvCheck> {
    let (eq_l, OperatorKind::Equal, eq_r) = as_binary(first, env)? else {
        return None;
    };
    let ExprKind::StateRead { slot, .. } = &strip_group(eq_l).kind else {
        return None;
    };
    let eq_val =
        const_literal_in_env(strip_group(eq_r), env).or_else(|| const_value(eq_r, model))?;
    let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &second.kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [mname] = names.as_slice() else {
        return None;
    };
    let (set_slot, tag_filter) = resolve_filtered_set_domain(&bound.domain, model, env)?;
    let (val_field, in_field, in_elems) =
        match_exists_rec_body(body, (mname.text, *slot), model, env, native)?;
    Some(FastInvCheck::SlotEqConstOrExistsRecInSet(Box::new(
        SlotEqConstOrExistsRecSpec {
            slot: *slot,
            eq_val,
            set_slot,
            tag_filter,
            val_field,
            in_field,
            in_elems,
        },
    )))
}

fn compile_forall_pair_body(
    v1: &str,
    v2: &str,
    domain: Vec<Value>,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<FastInvCheck> {
    // Pattern 1: ~(slot[v1] = c1 /\ slot[v2] = c2)
    if let ExprKind::Prefix { operator, operand } = &body.kind
        && operator.kind == OperatorKind::Not
        && let Some((lhs, OperatorKind::And, rhs)) =
            as_binary(strip_group(operand), model.environment())
        && let Some((s1, c1)) = match_indexed_eq_const(strip_group(lhs), v1, model)
        && let Some((s2, c2)) = match_indexed_eq_const(strip_group(rhs), v2, model)
        && s1 == s2
    {
        return Some(FastInvCheck::ForAllPairNotBothEqConst(Box::new(
            ForAllPairNotBothEqSpec {
                slot: s1,
                domain,
                val_a: c1,
                val_b: c2,
            },
        )));
    }
    // Pattern 2: Len(slot[v1][v2]) <= bound
    if let Some((lhs, OperatorKind::LessEqual, rhs)) = as_binary(body, model.environment())
        && let ExprKind::GlobalCall {
            slot: len_slot,
            arguments,
            ..
        } = &strip_group(lhs).kind
        && let [seq_arg] = arguments.as_slice()
        && is_standard_sequences_op(*len_slot, "Len", model)
        && let Some(slot) = match_slot_double_indexed(strip_group(seq_arg), v1, v2)
        && let Some(bound_int) = const_int(strip_group(rhs), model, 0)
        && let Ok(bound) = usize::try_from(bound_int)
    {
        return Some(FastInvCheck::ForAllNestedFuncLenLeConst(Box::new(
            ForAllNestedFuncLenLeSpec {
                slot,
                dom_outer: domain.clone(),
                dom_inner: domain,
                bound,
            },
        )));
    }
    // Pattern 3: Compatible(slot[v1], slot[v2]) (sequence prefix compatibility)
    if let Some(slot) = match_seq_prefix_compatible(v1, v2, body, model, env) {
        return Some(FastInvCheck::ForAllPairFuncSeqPrefixCompatible(Box::new(
            ForAllPairFuncSeqPrefixSpec { slot, domain },
        )));
    }
    None
}

pub(super) fn match_indexed_eq_const(
    expr: &Expr<'_>,
    var: &str,
    model: &Model<'_, '_, '_, '_>,
) -> Option<(usize, Value)> {
    let (lhs, op, rhs) = as_binary(expr, model.environment())?;
    if op != OperatorKind::Equal {
        return None;
    }
    let slot = match_slot_indexed_by(strip_group(lhs), var)?;
    let val = const_value(strip_group(rhs), model)?;
    Some((slot, val))
}

pub(super) fn match_slot_double_indexed(expr: &Expr<'_>, v1: &str, v2: &str) -> Option<usize> {
    let ExprKind::Index { target, arguments } = &expr.kind else {
        return None;
    };
    let [arg2] = arguments.as_slice() else {
        return None;
    };
    let ExprKind::Identifier(name2) = &strip_group(arg2).kind else {
        return None;
    };
    if *name2 != v2 {
        return None;
    }
    match_slot_indexed_by(strip_group(target), v1)
}

pub(super) fn is_standard_boolean(expr: &Expr<'_>, model: &Model<'_, '_, '_, '_>) -> bool {
    let ExprKind::GlobalRead {
        name: "BOOLEAN",
        slot: decl_slot,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    model
        .executable()
        .program()
        .declarations()
        .get(*decl_slot)
        .is_some_and(|decl| decl.kind == DeclarationKind::Standard && decl.module.is_empty())
}
