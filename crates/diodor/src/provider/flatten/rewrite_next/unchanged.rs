//! `UNCHANGED` conjuncts around another part of an action.

use diodor_syntax::{Expr, ExprKind, OperatorKind, Span};

use super::super::rewrite::{make_and_junction, make_or_junction, strip_groups};

/// The `UNCHANGED` conjuncts before and after another one.
#[derive(Clone, Copy)]
pub(super) struct Around<'v, 'a> {
    pub(super) before: &'v [Expr<'a>],
    pub(super) after: &'v [Expr<'a>],
}

impl<'a> Around<'_, 'a> {
    pub(super) const fn is_empty(self) -> bool {
        self.before.is_empty() && self.after.is_empty()
    }

    /// The conjunction in its original order, which decides what TLC evaluates.
    pub(super) fn conjoin(self, expr: Expr<'a>, span: Span) -> Expr<'a> {
        if self.is_empty() {
            return expr;
        }
        let mut parts = self.before.to_vec();
        parts.push(expr);
        parts.extend_from_slice(self.after);
        make_and_junction(parts, span)
    }
}

fn is_pure_unchanged(expr: &Expr<'_>) -> bool {
    match &strip_groups(expr).kind {
        ExprKind::Prefix { operator, .. } => operator.kind == OperatorKind::Unchanged,
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            is_pure_unchanged(left) && is_pure_unchanged(right)
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => items.iter().all(|i| is_pure_unchanged(&i.operand)),
        _ => false,
    }
}

/// Distributes leading/trailing `UNCHANGED` conjuncts over a single `Or`
/// conjunct so `CompiledNext` can split every disjunct into a top-level
/// `Direct` / `ExistsDirect` action instead of falling back to generic `Candidate`.
/// Only the first `assigning` conjuncts can give a variable its value.
pub(super) fn distribute_unchanged<'a>(
    mut items: Vec<Expr<'a>>,
    assigning: usize,
    span: Span,
) -> Expr<'a> {
    let or_pos = items.iter().take(assigning).position(|e| {
        matches!(
            e.kind,
            ExprKind::Junction {
                kind: OperatorKind::Or,
                ..
            } | ExprKind::Binary {
                operator: diodor_syntax::Operator {
                    kind: OperatorKind::Or,
                    ..
                },
                ..
            }
        )
    });
    let Some(pos) = or_pos else {
        return make_and_junction(items, span);
    };
    let all_others_unchanged = items
        .iter()
        .enumerate()
        .all(|(i, e)| i == pos || is_pure_unchanged(e));
    if !all_others_unchanged {
        return make_and_junction(items, span);
    }
    let or_expr = items.remove(pos);
    let disjuncts: Vec<Expr<'a>> = match or_expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items: jitems,
        } => jitems.into_iter().map(|ji| ji.operand).collect(),
        ExprKind::Binary { left, right, .. } => vec![*left, *right],
        _ => return make_and_junction(items, span),
    };
    let mut out = Vec::with_capacity(disjuncts.len());
    for d in disjuncts {
        let around = Around {
            before: &items[..pos],
            after: &items[pos..],
        };
        out.push(around.conjoin(d, span));
    }
    make_or_junction(out, span)
}
