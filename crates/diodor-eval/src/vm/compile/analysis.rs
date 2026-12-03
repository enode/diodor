//! Pure AST inspection, scalar-use counting, and bytecode slot-mask scanning
//! helpers for the Tier 2 VM compiler.

use diodor_syntax::{
    Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, QuantifierBindings,
    QuantifierKind,
};

use crate::builtins::Builtin;
use crate::environment::{Environment, Target};
use crate::relation::compiled::DirectOp;

use super::super::ir::Instr;

pub(in crate::vm) fn strip_group<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

pub(in crate::vm) const fn is_pure_vm_builtin(b: Builtin) -> bool {
    matches!(
        b,
        Builtin::Boolean
            | Builtin::Nat
            | Builtin::Int
            | Builtin::Cardinality
            | Builtin::Len
            | Builtin::Head
            | Builtin::Tail
            | Builtin::Append
            | Builtin::SubSeq
            | Builtin::Binary(_)
            | Builtin::Unary(_)
            | Builtin::Negate
            | Builtin::TlcEval
    )
}

pub(super) fn param_evaluated_first(expr: &Expr<'_>, pname: &str, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    match &strip_group(expr).kind {
        ExprKind::Identifier(n) => *n == pname,
        ExprKind::If { condition, .. } => param_evaluated_first(condition, pname, depth + 1),
        ExprKind::Prefix { operand, .. } => param_evaluated_first(operand, pname, depth + 1),
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            if param_evaluated_first(left, pname, depth + 1) {
                return true;
            }
            !matches!(
                operator.kind,
                OperatorKind::And | OperatorKind::Or | OperatorKind::Implies
            ) && matches!(
                strip_group(left).kind,
                ExprKind::Int(_)
                    | ExprKind::Integer(_)
                    | ExprKind::Boolean(_)
                    | ExprKind::String(_)
                    | ExprKind::ConstSlot { .. }
            ) && param_evaluated_first(right, pname, depth + 1)
        }
        ExprKind::Index { target, arguments } => {
            matches!(
                strip_group(target).kind,
                ExprKind::Identifier(_) | ExprKind::GlobalRead { .. } | ExprKind::StateRead { .. }
            ) && arguments.len() == 1
                && param_evaluated_first(&arguments[0], pname, depth + 1)
        }
        _ => false,
    }
}

pub(super) fn is_fusable_or_borrow_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> bool {
    match &expr.kind {
        ExprKind::Function { .. }
        | ExprKind::SetFilter { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::Identifier(_)
        | ExprKind::GlobalRead { .. } => true,
        ExprKind::Record(fields) => fields.len() == 1,
        ExprKind::Prefix { operator, .. } => operator.kind == OperatorKind::PowerSet,
        ExprKind::Index { target, arguments } => {
            arguments.len() == 1 && is_fusable_or_borrow_expr(strip_group(target), env)
        }
        ExprKind::Field { target, .. } => is_fusable_or_borrow_expr(strip_group(target), env),
        ExprKind::Call { name, arguments } => {
            arguments.len() == 1
                && env
                    .operator(name.text)
                    .is_some_and(|op| matches!(op.target, Target::Builtin(Builtin::Head)))
                && is_fusable_or_borrow_expr(strip_group(&arguments[0]), env)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => {
            arguments.len() == 1
                && env
                    .global_slot(name.text, *slot)
                    .and_then(|b| b.operator.as_ref())
                    .or_else(|| env.operator(name.text))
                    .is_some_and(|op| matches!(op.target, Target::Builtin(Builtin::Head)))
                && is_fusable_or_borrow_expr(strip_group(&arguments[0]), env)
        }
        _ => false,
    }
}

/// Compile-time helper: whether `expr` contains a nested quantifier/function/record-set
/// referencing `var_name`, making unrolling a tiny `<= 4`-element outer quantifier profitable.
pub(in crate::vm) fn should_unroll_quantifier_body(
    expr: &Expr<'_>,
    var_name: &str,
    depth: usize,
) -> bool {
    if depth > 6 {
        return false;
    }
    match &expr.kind {
        ExprKind::Group(inner) => should_unroll_quantifier_body(inner, var_name, depth),
        ExprKind::Quantifier {
            kind: QuantifierKind::ForAll | QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } => {
            bounds.iter().any(|b| expr_mentions(&b.domain, var_name))
                || should_unroll_quantifier_body(body, var_name, depth + 1)
        }
        ExprKind::Binary { left, right, .. } => {
            should_unroll_quantifier_body(left, var_name, depth + 1)
                || should_unroll_quantifier_body(right, var_name, depth + 1)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .any(|i| should_unroll_quantifier_body(&i.operand, var_name, depth + 1)),
        ExprKind::Let { body, .. } => should_unroll_quantifier_body(body, var_name, depth + 1),
        _ => false,
    }
}

pub(super) fn defs_use_name(defs: &[LocalDefinition<'_>], name: &str) -> bool {
    defs.iter().any(|d| match &d.kind {
        LocalDefinitionKind::Operator { body, .. } => expr_mentions(body, name),
        LocalDefinitionKind::Function { bounds, body, .. } => {
            expr_mentions(body, name) || bounds.iter().any(|b| expr_mentions(&b.domain, name))
        }
        LocalDefinitionKind::Recursive(_) => false,
        LocalDefinitionKind::Instance { .. } => true,
    })
}

fn call_accepts_scalar_local(
    op_name: &str,
    slot: Option<usize>,
    env: &Environment<'_, '_>,
) -> bool {
    let op = slot
        .and_then(|s| env.global_slot(op_name, s)?.operator.as_ref())
        .or_else(|| env.operator(op_name));
    match op.map(|c| c.target) {
        Some(Target::Builtin(Builtin::Negate)) => true,
        Some(Target::Builtin(Builtin::Binary(kind))) => !matches!(
            kind,
            OperatorKind::In | OperatorKind::NotIn | OperatorKind::Concat
        ),
        _ => false,
    }
}

pub(super) fn count_scalar_uses_direct_ops(
    ops: &[DirectOp<'_, '_>],
    name: &str,
    env: &Environment<'_, '_>,
) -> Option<usize> {
    let mut total = 0_usize;
    for op in ops {
        let n = match op {
            DirectOp::Guard(g) => count_scalar_uses_expr(g.expr, name, env)?,
            DirectOp::Assign { rhs, .. } | DirectOp::UnionSingleton { elem: rhs, .. } => {
                count_scalar_uses_expr(rhs, name, env)?
            }
            DirectOp::If(if_op) => {
                count_scalar_uses_expr(if_op.condition.expr, name, env)?
                    + count_scalar_uses_direct_ops(&if_op.then_ops, name, env)?
                    + count_scalar_uses_direct_ops(&if_op.else_ops, name, env)?
            }
            DirectOp::Case(case_op) => {
                let mut s = 0_usize;
                for arm in &case_op.arms {
                    s += count_scalar_uses_expr(arm.condition.expr, name, env)?
                        + count_scalar_uses_direct_ops(&arm.ops, name, env)?;
                }
                if let Some(other) = &case_op.other {
                    s += count_scalar_uses_direct_ops(other, name, env)?;
                }
                s
            }
            _ => return None,
        };
        total += n;
    }
    Some(total)
}

pub(super) fn count_scalar_uses_expr(
    expr: &Expr<'_>,
    name: &str,
    env: &Environment<'_, '_>,
) -> Option<usize> {
    match &expr.kind {
        ExprKind::Identifier(n) => Some(usize::from(*n == name)),
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::String(_)
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::ConstSlot { .. }
        | ExprKind::At => Some(0),
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. } => count_scalar_uses_expr(inner, name, env),
        ExprKind::Field { target, .. } => {
            if matches!(strip_group(target).kind, ExprKind::Identifier(n) if n == name) {
                return None;
            }
            count_scalar_uses_expr(target, name, env)
        }
        ExprKind::Index { target, arguments } => {
            if matches!(strip_group(target).kind, ExprKind::Identifier(n) if n == name) {
                return None;
            }
            let mut n = count_scalar_uses_expr(target, name, env)?;
            for a in arguments {
                n += count_scalar_uses_expr(a, name, env)?;
            }
            Some(n)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            if matches!(
                operator.kind,
                OperatorKind::In | OperatorKind::NotIn | OperatorKind::Concat
            ) && matches!(strip_group(right).kind, ExprKind::Identifier(n) if n == name)
            {
                return None;
            }
            Some(
                count_scalar_uses_expr(left, name, env)?
                    + count_scalar_uses_expr(right, name, env)?,
            )
        }
        _ => count_scalar_uses_compound(expr, name, env),
    }
}

fn count_scalar_uses_compound(
    expr: &Expr<'_>,
    name: &str,
    env: &Environment<'_, '_>,
) -> Option<usize> {
    match &expr.kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => Some(
            count_scalar_uses_expr(condition, name, env)?
                + count_scalar_uses_expr(then_branch, name, env)?
                + count_scalar_uses_expr(else_branch, name, env)?,
        ),
        ExprKind::Junction { items, .. } => items.iter().try_fold(0_usize, |acc, i| {
            Some(acc + count_scalar_uses_expr(&i.operand, name, env)?)
        }),
        ExprKind::Tuple(xs) | ExprKind::Set(xs) => xs.iter().try_fold(0_usize, |acc, x| {
            Some(acc + count_scalar_uses_expr(x, name, env)?)
        }),
        ExprKind::Record(fields) => fields.iter().try_fold(0_usize, |acc, f| {
            Some(acc + count_scalar_uses_expr(&f.value, name, env)?)
        }),
        ExprKind::Call {
            name: op_name,
            arguments,
        } => count_scalar_uses_call(op_name.text, None, arguments, name, env),
        ExprKind::GlobalCall {
            name: op_name,
            slot,
            arguments,
        } => count_scalar_uses_call(op_name.text, Some(*slot), arguments, name, env),
        ExprKind::Except { target, updates } => {
            count_scalar_uses_except(target, updates, name, env)
        }
        _ => None,
    }
}

fn count_scalar_uses_call(
    op_name: &str,
    slot: Option<usize>,
    arguments: &[Expr<'_>],
    name: &str,
    env: &Environment<'_, '_>,
) -> Option<usize> {
    let allow_ident = call_accepts_scalar_local(op_name, slot, env);
    let mut total = 0_usize;
    for a in arguments {
        if !allow_ident && matches!(strip_group(a).kind, ExprKind::Identifier(n) if n == name) {
            return None;
        }
        total += count_scalar_uses_expr(a, name, env)?;
    }
    Some(total)
}

fn count_scalar_uses_except(
    target: &Expr<'_>,
    updates: &[diodor_syntax::ExceptUpdate<'_>],
    name: &str,
    env: &Environment<'_, '_>,
) -> Option<usize> {
    if matches!(strip_group(target).kind, ExprKind::Identifier(n) if n == name) {
        return None;
    }
    let mut total = count_scalar_uses_expr(target, name, env)?;
    for u in updates {
        for sel in &u.selectors {
            if let diodor_syntax::ExceptSelector::Index { arguments, .. } = sel {
                for a in arguments {
                    total += count_scalar_uses_expr(a, name, env)?;
                }
            }
        }
        total += count_scalar_uses_expr(&u.value, name, env)?;
    }
    Some(total)
}

pub(super) fn expr_mentions(expr: &Expr<'_>, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Identifier(n) | ExprKind::StateRead { name: n, .. } => *n == name,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_mentions(inner, name),
        ExprKind::Binary { left, right, .. } => {
            expr_mentions(left, name) || expr_mentions(right, name)
        }
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => {
            arguments.iter().any(|a| expr_mentions(a, name))
        }
        ExprKind::FunctionSet { domain, range } => {
            expr_mentions(domain, name) || expr_mentions(range, name)
        }
        ExprKind::RecordSet(fields) => fields.iter().any(|f| expr_mentions(&f.value, name)),
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            items.iter().any(|e| expr_mentions(e, name))
        }
        ExprKind::Record(fields) => fields.iter().any(|f| expr_mentions(&f.value, name)),
        ExprKind::SetFilter { bound, predicate } => {
            expr_mentions(&bound.domain, name) || expr_mentions(predicate, name)
        }
        ExprKind::Index { target, arguments } => {
            expr_mentions(target, name) || arguments.iter().any(|a| expr_mentions(a, name))
        }
        _ => false,
    }
}

const fn add_slot_bit(mask: &mut u64, slot: u16) {
    if *mask != u64::MAX {
        if slot < 64 {
            *mask |= 1_u64 << slot;
        } else {
            *mask = u64::MAX;
        }
    }
}

pub(super) const fn union_slot_masks(a: u64, b: u64) -> u64 {
    if a == u64::MAX || b == u64::MAX {
        u64::MAX
    } else {
        a | b
    }
}

pub(super) fn scan_code_slot_masks(code: &[Instr]) -> (u64, u64) {
    let mut cur = 0_u64;
    let mut primed = 0_u64;
    for &instr in code {
        match instr {
            Instr::LoadSlotScalar {
                slot, primed: p, ..
            }
            | Instr::LoadSlotBitset {
                slot, primed: p, ..
            }
            | Instr::BorrowSlot {
                slot, primed: p, ..
            }
            | Instr::BorrowSlotIndex {
                slot, primed: p, ..
            }
            | Instr::BorrowSlotIndexUnbox {
                slot, primed: p, ..
            }
            | Instr::BorrowSlotIndexFieldUnbox {
                slot, primed: p, ..
            } => {
                if p {
                    add_slot_bit(&mut primed, slot);
                } else {
                    add_slot_bit(&mut cur, slot);
                }
            }
            Instr::SlotEqPrimed { slot, .. } => {
                add_slot_bit(&mut cur, slot);
                add_slot_bit(&mut primed, slot);
            }
            Instr::EmitSlotUnionSingleton { slot, .. } => {
                add_slot_bit(&mut cur, slot);
            }
            _ => {}
        }
    }
    (cur, primed)
}
