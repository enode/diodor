//! AST pattern matchers, value classifiers, and structural expression equality for loop compilation.

use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::{Kind, ModelType, Value};

use super::super::super::compile::{ElemScalarClass, strip_group};

#[derive(Clone, Copy)]
pub(super) enum DynPowersetPlanGuard<'ast, 'src> {
    ReqElem(&'ast Expr<'src>),
    ForbidElem(&'ast Expr<'src>),
    SubsetOf(&'ast Expr<'src>),
    SupersetOf(&'ast Expr<'src>),
    NonEmpty,
    MinCard {
        expr: &'ast Expr<'src>,
        add_one: bool,
    },
    MaxCard {
        expr: &'ast Expr<'src>,
        sub_one: bool,
    },
    ExactCard(&'ast Expr<'src>),
    MaxSymDiff1(&'ast Expr<'src>, bool),
    CondReqElem {
        cond: &'ast Expr<'src>,
        fallback: Option<&'ast Expr<'src>>,
        elem: &'ast Expr<'src>,
    },
}

pub(super) fn same_simple_unary_map(e1: &Expr<'_>, v1: &str, e2: &Expr<'_>, v2: &str) -> bool {
    match (&strip_group(e1).kind, &strip_group(e2).kind) {
        (
            ExprKind::Call {
                name: n1,
                arguments: a1,
            },
            ExprKind::Call {
                name: n2,
                arguments: a2,
            },
        ) if n1.text == n2.text && a1.len() == 1 && a2.len() == 1 => {
            matches!(&strip_group(&a1[0]).kind, ExprKind::Identifier(x) if *x == v1)
                && matches!(&strip_group(&a2[0]).kind, ExprKind::Identifier(x) if *x == v2)
        }
        (
            ExprKind::GlobalCall {
                name: n1,
                slot: s1,
                arguments: a1,
            },
            ExprKind::GlobalCall {
                name: n2,
                slot: s2,
                arguments: a2,
            },
        ) if n1.text == n2.text && s1 == s2 && a1.len() == 1 && a2.len() == 1 => {
            matches!(&strip_group(&a1[0]).kind, ExprKind::Identifier(x) if *x == v1)
                && matches!(&strip_group(&a2[0]).kind, ExprKind::Identifier(x) if *x == v2)
        }
        _ => false,
    }
}

pub(super) fn match_powerset_or_diff<'ast, 'src>(
    dom: &'ast Expr<'src>,
) -> Option<(&'ast Expr<'src>, Option<&'ast Expr<'src>>)> {
    let stripped = strip_group(dom);
    if let ExprKind::Prefix { operator, operand } = &stripped.kind
        && operator.kind == OperatorKind::PowerSet
    {
        return Some((operand, None));
    }
    if let ExprKind::Binary {
        left,
        operator,
        right,
    } = &stripped.kind
        && operator.kind == OperatorKind::SetDifference
        && let ExprKind::Prefix {
            operator: ps_op,
            operand,
        } = &strip_group(left).kind
        && ps_op.kind == OperatorKind::PowerSet
        && let ExprKind::Set(items) = &strip_group(right).kind
        && let [excl] = items.as_slice()
    {
        return Some((operand, Some(excl)));
    }
    None
}

pub(in super::super) fn classify_scalar_value(val: &Value) -> Option<ElemScalarClass> {
    if val.as_int().is_some() {
        return Some(ElemScalarClass::Int);
    }
    if val.as_bool().is_some() {
        return Some(ElemScalarClass::Bool);
    }
    if val.as_str().is_some() {
        return Some(ElemScalarClass::String);
    }
    if val.model_type() == Some(ModelType::Untyped) {
        return Some(ElemScalarClass::UntypedModel);
    }
    None
}

pub(in super::super) fn classify_rec_single_seq(
    val: &Value,
) -> Option<(String, i32, ElemScalarClass)> {
    if val.kind() != Kind::Record {
        return None;
    }
    let mut entries = val.entries().ok()?;
    let (k, v) = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let fname = k.as_str()?.to_owned();
    let len = v.seq_len()?;
    let len_i32 = i32::try_from(len).ok()?;
    if len == 0 {
        return None;
    }
    let first = v.seq_get(1)?;
    let elem_cls = classify_scalar_value(first)?;
    for i in 2..=len_i32 {
        if classify_scalar_value(v.seq_get(i)?) != Some(elem_cls) {
            return None;
        }
    }
    Some((fname, len_i32, elem_cls))
}

pub(super) fn match_elem_in_var<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::In
        && matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == var)
        && crate::relation::compiled::expr_avoids_names(left, &[var]))
    .then_some(left)
}

pub(super) fn match_elem_notin_var<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::NotIn
        && matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == var)
        && crate::relation::compiled::expr_avoids_names(left, &[var]))
    .then_some(left)
}

pub(super) fn match_lhs_subset_var<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::SubsetEqual
        && matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == var)
        && crate::relation::compiled::expr_avoids_names(left, &[var]))
    .then_some(left)
}

pub(super) fn match_var_nonempty(var: &str, expr: &Expr<'_>) -> bool {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    if operator.kind != OperatorKind::NotEqual {
        return false;
    }
    let is_var =
        |e: &Expr<'_>| matches!(&strip_group(e).kind, ExprKind::Identifier(n) if *n == var);
    let is_empty_set =
        |e: &Expr<'_>| matches!(&strip_group(e).kind, ExprKind::Set(items) if items.is_empty());
    (is_var(left) && is_empty_set(right)) || (is_empty_set(left) && is_var(right))
}

pub(super) fn is_cardinality_of_var(expr: &Expr<'_>, var: &str) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Call { name, arguments }
        | ExprKind::GlobalCall {
            name, arguments, ..
        } if name.text == "Cardinality" && arguments.len() == 1 => {
            matches!(&strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if *n == var)
        }
        _ => false,
    }
}

pub(super) fn match_cardinality_arg<'ast, 'src>(
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    match &strip_group(expr).kind {
        ExprKind::Call { name, arguments }
        | ExprKind::GlobalCall {
            name, arguments, ..
        } if name.text == "Cardinality" && arguments.len() == 1 => Some(&arguments[0]),
        _ => None,
    }
}

pub(super) fn unwrap_single_junction<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    while let ExprKind::Junction {
        kind: OperatorKind::And | OperatorKind::Or,
        items,
    } = &strip_group(expr).kind
        && items.len() == 1
    {
        expr = &items[0].operand;
    }
    strip_group(expr)
}

pub(super) fn match_cond_req_elem_guard<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<DynPowersetPlanGuard<'ast, 'src>> {
    let (cond, body) = match &unwrap_single_junction(expr).kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } if matches!(
            &unwrap_single_junction(else_branch).kind,
            ExprKind::Boolean(true)
        ) =>
        {
            (condition.as_ref(), then_branch.as_ref())
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Implies => (left.as_ref(), right.as_ref()),
        _ => return None,
    };
    if !crate::relation::compiled::expr_avoids_names(cond, &[var]) {
        return None;
    }
    let body = unwrap_single_junction(body);
    if let Some(elem) = match_elem_in_var(var, body) {
        return Some(DynPowersetPlanGuard::CondReqElem {
            cond,
            fallback: None,
            elem,
        });
    }
    let (left, right) = match &body.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => (left.as_ref(), right.as_ref()),
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } if items.len() == 2 => (&items[0].operand, &items[1].operand),
        _ => return None,
    };
    if let Some(elem) = match_elem_in_var(var, left)
        && crate::relation::compiled::expr_avoids_names(right, &[var])
    {
        return Some(DynPowersetPlanGuard::CondReqElem {
            cond,
            fallback: Some(right),
            elem,
        });
    }
    if let Some(elem) = match_elem_in_var(var, right)
        && crate::relation::compiled::expr_avoids_names(left, &[var])
    {
        return Some(DynPowersetPlanGuard::CondReqElem {
            cond,
            fallback: Some(left),
            elem,
        });
    }
    None
}

pub(super) fn match_var_subset_rhs<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::SubsetEqual
        && matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == var)
        && crate::relation::compiled::expr_avoids_names(right, &[var]))
    .then_some(right)
}

pub(super) fn match_forall_over_var<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<(&'src str, &'ast Expr<'src>)> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [j_name] = names.as_slice() else {
        return None;
    };
    if !matches!(&strip_group(&bound.domain).kind, ExprKind::Identifier(n) if *n == var) {
        return None;
    }
    if j_name.text == var || !crate::relation::compiled::expr_avoids_names(body, &[var]) {
        return None;
    }
    Some((j_name.text, body))
}

pub(super) fn match_var_neq_expr<'ast, 'src>(
    var: &str,
    expr: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::NotEqual {
        return None;
    }
    let is_var =
        |e: &Expr<'src>| matches!(&strip_group(e).kind, ExprKind::Identifier(n) if *n == var);
    let other = if is_var(left) {
        right
    } else if is_var(right) {
        left
    } else {
        return None;
    };
    crate::relation::compiled::expr_avoids_names(other, &[var]).then_some(other)
}

pub(super) fn match_set_diff<'ast, 'src>(
    expr: &'ast Expr<'src>,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::SetDifference).then_some((left, right))
}

pub(super) fn match_small_int(expr: &Expr<'_>) -> Option<i32> {
    match &strip_group(expr).kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Integer(lit) => diodor_values::parse_integer_literal(lit).ok(),
        _ => None,
    }
}

pub(in crate::vm) fn exprs_structurally_eq(a: &Expr<'_>, b: &Expr<'_>) -> bool {
    match (&strip_group(a).kind, &strip_group(b).kind) {
        (ExprKind::Identifier(x), ExprKind::Identifier(y))
        | (ExprKind::Integer(x), ExprKind::Integer(y)) => x == y,
        (ExprKind::String(x), ExprKind::String(y)) => x == y,
        (
            ExprKind::GlobalRead { name: n1, slot: s1 },
            ExprKind::GlobalRead { name: n2, slot: s2 },
        ) => n1 == n2 && s1 == s2,
        (ExprKind::StateRead { slot: s1, .. }, ExprKind::StateRead { slot: s2, .. })
        | (ExprKind::ConstSlot { slot: s1, .. }, ExprKind::ConstSlot { slot: s2, .. }) => s1 == s2,
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::Boolean(x), ExprKind::Boolean(y)) => x == y,
        (
            ExprKind::Field {
                target: t1,
                field: f1,
            },
            ExprKind::Field {
                target: t2,
                field: f2,
            },
        ) => f1.text == f2.text && exprs_structurally_eq(t1, t2),
        (k1, k2) => exprs_compound_eq(k1, k2),
    }
}

fn exprs_compound_eq(k1: &ExprKind<'_>, k2: &ExprKind<'_>) -> bool {
    match (k1, k2) {
        (
            ExprKind::Index {
                target: t1,
                arguments: a1,
            },
            ExprKind::Index {
                target: t2,
                arguments: a2,
            },
        ) => {
            a1.len() == a2.len()
                && exprs_structurally_eq(t1, t2)
                && a1.iter().zip(a2).all(|(x, y)| exprs_structurally_eq(x, y))
        }
        (
            ExprKind::Call {
                name: n1,
                arguments: a1,
            },
            ExprKind::Call {
                name: n2,
                arguments: a2,
            },
        )
        | (
            ExprKind::GlobalCall {
                name: n1,
                arguments: a1,
                ..
            },
            ExprKind::GlobalCall {
                name: n2,
                arguments: a2,
                ..
            },
        ) => {
            n1.text == n2.text
                && a1.len() == a2.len()
                && a1.iter().zip(a2).all(|(x, y)| exprs_structurally_eq(x, y))
        }
        (k1, k2) => exprs_op_eq(k1, k2),
    }
}

fn exprs_op_eq(k1: &ExprKind<'_>, k2: &ExprKind<'_>) -> bool {
    match (k1, k2) {
        (
            ExprKind::Prefix {
                operator: o1,
                operand: e1,
            },
            ExprKind::Prefix {
                operator: o2,
                operand: e2,
            },
        ) => o1.kind == o2.kind && exprs_structurally_eq(e1, e2),
        (
            ExprKind::Binary {
                left: l1,
                operator: o1,
                right: r1,
            },
            ExprKind::Binary {
                left: l2,
                operator: o2,
                right: r2,
            },
        ) => o1.kind == o2.kind && exprs_structurally_eq(l1, l2) && exprs_structurally_eq(r1, r2),
        (
            ExprKind::If {
                condition: c1,
                then_branch: t1,
                else_branch: e1,
            },
            ExprKind::If {
                condition: c2,
                then_branch: t2,
                else_branch: e2,
            },
        ) => {
            exprs_structurally_eq(c1, c2)
                && exprs_structurally_eq(t1, t2)
                && exprs_structurally_eq(e1, e2)
        }
        _ => false,
    }
}
