//! Dead-quantifier, prefix-equivalence multiplicity batching, and direct-witness
//! narrowing for static-domain `MultiBounds::Static` VM actions.
//!
//! Preserves 100% TLC candidate order, multiplicity (`states generated`), and
//! error semantics while collapsing redundant suffix enumerations and equality
//! scans (e.g., `WriteAtMost(data)` and `Read(data)` over `Array(T, len)`).

use diodor_syntax::{
    Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
};
use diodor_values::{Kind, Value};

use crate::builtins::Builtin;
use crate::environment::{Parameter, Scope, Target};
use crate::relation::compiled::{DirectOp, expr_avoids_names};

use super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::{CmpOp, Instr};
use super::loops::{classify_rec_single_seq, exprs_structurally_eq};

const MAX_PRODUCT_ALPHABET: usize = 16;
const MAX_PRODUCT_LEN: usize = 8;

struct RecSeqProduct {
    field_name: String,
    len: usize,
    prefix_slices: Vec<Vec<Value>>,
    mults: Vec<i32>,
}

enum PrefixStep<'ast, 'src> {
    Guard(&'ast Expr<'src>),
    Let(&'ast [LocalDefinition<'src>]),
}

fn direct_ops_avoid_name(ops: &[DirectOp<'_, '_>], var: &str) -> bool {
    ops.iter().all(|op| direct_op_avoids_name(op, var))
}

fn direct_op_avoids_name(op: &DirectOp<'_, '_>, var: &str) -> bool {
    match op {
        DirectOp::Guard(g) => expr_avoids_names(g.expr, &[var]),
        DirectOp::ExistsCount {
            binder,
            domain,
            predicate,
        } => {
            expr_avoids_names(domain, &[var])
                && (*binder == var || expr_avoids_names(predicate, &[var]))
        }
        DirectOp::WitnessCount(expr) => expr_avoids_names(expr, &[var]),
        DirectOp::OrCount { guard, branches } => {
            guard.is_none_or(|g| expr_avoids_names(g, &[var]))
                && branches.iter().all(|b| expr_avoids_names(b, &[var]))
        }
        DirectOp::Assign { rhs, .. } => expr_avoids_names(rhs, &[var]),
        DirectOp::UnionSingleton { elem, .. } => expr_avoids_names(elem, &[var]),
        DirectOp::Let(l) => {
            let shadowed = l.definitions.iter().any(|d| match &d.kind {
                LocalDefinitionKind::Operator {
                    name: OperatorName::Named(n),
                    ..
                } => n.text == var,
                _ => false,
            });
            let defs_ok = l.definitions.iter().all(|d| match &d.kind {
                LocalDefinitionKind::Operator {
                    parameters, body, ..
                } => {
                    parameters
                        .iter()
                        .any(|p| matches!(p.name, OperatorName::Named(n) if n.text == var))
                        || expr_avoids_names(body, &[var])
                }
                _ => false,
            });
            defs_ok && (shadowed || direct_ops_avoid_name(&l.ops, var))
        }
        DirectOp::If(i) => {
            expr_avoids_names(i.condition.expr, &[var])
                && direct_ops_avoid_name(&i.then_ops, var)
                && direct_ops_avoid_name(&i.else_ops, var)
        }
        DirectOp::Case(c) => {
            c.arms.iter().all(|arm| {
                expr_avoids_names(arm.condition.expr, &[var])
                    && direct_ops_avoid_name(&arm.ops, var)
            }) && c
                .other
                .as_deref()
                .is_none_or(|o| direct_ops_avoid_name(o, var))
        }
        DirectOp::Call(call) => {
            call.arguments.iter().all(|a| expr_avoids_names(a, &[var]))
                && direct_ops_avoid_name(&call.ops, var)
        }
    }
}

/// Verify that `values` is a lexicographically ordered Cartesian product
/// `[field_name : [1..len -> S]]` with contiguous prefix blocks of size
/// `|S|^(len - k)` for every `k` in `0..=len`.
fn detect_rec_seq_product(values: &[Value]) -> Option<RecSeqProduct> {
    if values.len() < 4 {
        return None;
    }
    let (field_name, len_i32, _) = classify_rec_single_seq(&values[0])?;
    let len = usize::try_from(len_i32).ok()?;
    if !(2..=MAX_PRODUCT_LEN).contains(&len) {
        return None;
    }
    let mut seqs: Vec<Vec<&Value>> = Vec::with_capacity(values.len());
    let mut alphabet: Vec<&Value> = Vec::new();
    for val in values {
        let mut entries = val.entries().ok()?;
        let (k, v) = entries.next()?;
        if entries.next().is_some() || k.as_str()? != field_name {
            return None;
        }
        if v.seq_len()? != len {
            return None;
        }
        let mut items = Vec::with_capacity(len);
        for pos in 1..=len_i32 {
            let item = v.seq_get(pos)?;
            if !alphabet.iter().any(|a| a.same_representation(item)) {
                if alphabet.len() >= MAX_PRODUCT_ALPHABET {
                    return None;
                }
                alphabet.push(item);
            }
            items.push(item);
        }
        seqs.push(items);
    }
    let alpha_len = alphabet.len();
    if alpha_len < 2 {
        return None;
    }
    let expected_total = alpha_len.checked_pow(u32::try_from(len).ok()?)?;
    if expected_total != values.len() {
        return None;
    }
    let (prefix_slices, mults) = build_prefix_slices(values, &seqs, len, alpha_len)?;
    Some(RecSeqProduct {
        field_name,
        len,
        prefix_slices,
        mults,
    })
}

fn build_prefix_slices(
    values: &[Value],
    seqs: &[Vec<&Value>],
    len: usize,
    alpha_len: usize,
) -> Option<(Vec<Vec<Value>>, Vec<i32>)> {
    let mut prefix_slices = Vec::with_capacity(len + 1);
    let mut mults = Vec::with_capacity(len + 1);
    for k in 0..=len {
        let mult = alpha_len.checked_pow(u32::try_from(len - k).ok()?)?;
        let mult_i32 = i32::try_from(mult).ok()?;
        let num_groups = values.len() / mult;
        let mut reps = Vec::with_capacity(num_groups);
        for g in 0..num_groups {
            let base_idx = g * mult;
            let rep_seq = &seqs[base_idx];
            for off in 1..mult {
                let other = &seqs[base_idx + off];
                if !rep_seq[..k]
                    .iter()
                    .zip(other[..k].iter())
                    .all(|(a, b)| a.same_representation(b))
                {
                    return None;
                }
            }
            reps.push(values[base_idx].clone());
        }
        prefix_slices.push(reps);
        mults.push(mult_i32);
    }
    Some((prefix_slices, mults))
}

fn is_var_field(expr: &Expr<'_>, var: &str, field_name: &str) -> bool {
    matches!(
        &strip_group(expr).kind,
        ExprKind::Field { target, field }
            if field.text == field_name
                && matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == var)
    )
}

const fn is_pure_leaf_expr(expr: &Expr<'_>) -> bool {
    matches!(
        expr.kind,
        ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::StateRead { .. }
            | ExprKind::GlobalRead { .. }
            | ExprKind::ConstSlot { .. }
    )
}

fn match_int_const(expr: &Expr<'_>) -> Option<i32> {
    match &strip_group(expr).kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Integer(s) => diodor_values::parse_integer_literal(s).ok(),
        _ => None,
    }
}

fn is_add_one_of_param(expr: &Expr<'_>, param: &str) -> bool {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    if operator.kind != OperatorKind::Plus {
        return false;
    }
    (matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == param)
        && match_int_const(right) == Some(1))
        || (matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == param)
            && match_int_const(left) == Some(1))
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Try dead-quantifier, prefix-equivalence multiplicity batching, or direct
    /// witness narrowing for `MultiBounds::Static`.
    pub(super) fn try_compile_static_multi_fast(
        &mut self,
        var: &'src str,
        values: &[Value],
        body_ops: &[DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if member_assign.is_some() || values.is_empty() {
            return None;
        }
        if self
            .try_compile_static_dead_quant(var, values, body_ops, body_scope)
            .is_some()
        {
            return Some(());
        }
        if self
            .try_compile_static_prefix_batched(var, values, body_ops, body_scope)
            .is_some()
        {
            return Some(());
        }
        self.try_compile_static_direct_witness(var, values, body_ops, body_scope)
    }

    fn try_compile_static_dead_quant(
        &mut self,
        var: &'src str,
        values: &[Value],
        body_ops: &[DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if values.len() < 2
            || !direct_ops_avoid_name(body_ops, var)
            || !self.direct_ops_are_pure(body_ops)
        {
            return None;
        }
        let mult = i32::try_from(values.len()).ok()?;
        let cp = self.save_checkpoint();
        let res = (|| {
            // Compile body once; on failure jump directly to end (no yield).
            let done_pc_placeholder = self.emit(Instr::Jump { target: 0 })?;
            let fail_pc = self.cur_pc()?;
            let exit_jmp = self.emit(Instr::Jump { target: 0 })?;
            let body_pc = self.cur_pc()?;
            self.patch_jump(done_pc_placeholder, body_pc)?;
            let saved_fail = self.fail_target.replace(fail_pc);
            let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
            let compiled = self
                .compile_direct_ops(body_ops, body_scope)
                .and_then(|()| {
                    let cnt = self.alloc_reg()?;
                    self.emit(Instr::LoadInt {
                        dst: cnt,
                        imm: mult,
                    })?;
                    self.emit(Instr::SetRepeat { count: cnt })?;
                    self.emit(Instr::YieldDelta).map(|_| ())
                });
            self.fail_target = saved_fail;
            self.iter_emits = saved_emitted;
            compiled?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(exit_jmp, end_pc)?;
            Some(())
        })();
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn is_var_len_call(&self, expr: &Expr<'src>, var: &str, field_name: &str) -> bool {
        let (name, slot, args) = match &strip_group(expr).kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return false,
        };
        let [arg] = args else {
            return false;
        };
        let Some(op) = self.resolve_global_op(name, slot) else {
            return false;
        };
        match op.target {
            Target::Builtin(Builtin::Len) => is_var_field(arg, var, field_name),
            Target::Definition { parameters, body } => {
                if !matches!(&strip_group(arg).kind, ExprKind::Identifier(n) if *n == var) {
                    return false;
                }
                if parameters.len() != 1 {
                    return false;
                }
                let Some(Parameter::Value(pname)) = parameters.iter().next() else {
                    return false;
                };
                self.is_var_len_call(body, pname, field_name)
            }
            _ => false,
        }
    }

    fn match_var_prefix_slice(
        &self,
        expr: &'ast Expr<'src>,
        var: &str,
        field_name: &str,
    ) -> Option<&'ast Expr<'src>> {
        let (name, slot, args) = match &strip_group(expr).kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return None,
        };
        let [a0, a1, a2] = args else {
            return None;
        };
        let op = self.resolve_global_op(name, slot)?;
        match op.target {
            Target::Builtin(Builtin::SubSeq) => (is_var_field(a0, var, field_name)
                && match_int_const(a1) == Some(1)
                && expr_avoids_names(a2, &[var]))
            .then_some(a2),
            Target::Definition { parameters, body } => self
                .is_rec_prefix_slice_def(parameters, body, field_name)
                .then_some(())
                .filter(|()| {
                    matches!(&strip_group(a0).kind, ExprKind::Identifier(n) if *n == var)
                        && match_int_const(a1) == Some(0)
                        && expr_avoids_names(a2, &[var])
                })
                .map(|()| a2),
            _ => None,
        }
    }

    fn is_rec_prefix_slice_def(
        &self,
        parameters: crate::environment::Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        field_name: &str,
    ) -> bool {
        if parameters.len() != 3 {
            return false;
        }
        let mut pit = parameters.iter();
        let (Some(Parameter::Value(p0)), Some(Parameter::Value(p1)), Some(Parameter::Value(p2))) =
            (pit.next(), pit.next(), pit.next())
        else {
            return false;
        };
        let ExprKind::Record(fields) = &strip_group(body).kind else {
            return false;
        };
        let [f] = fields.as_slice() else {
            return false;
        };
        if f.name.text != field_name {
            return false;
        }
        let (bname, bslot, bargs) = match &strip_group(&f.value).kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return false,
        };
        let [ba0, ba1, ba2] = bargs else {
            return false;
        };
        self.resolve_global_op(bname, bslot).is_some_and(|bop| {
            matches!(bop.target, Target::Builtin(Builtin::SubSeq))
                && is_var_field(ba0, p0, field_name)
                && is_add_one_of_param(ba1, p1)
                && matches!(&strip_group(ba2).kind, ExprKind::Identifier(n) if *n == p2)
        })
    }

    fn call_target_is_pure(&self, name: &str, slot: Option<usize>, depth: usize) -> bool {
        if depth > 6 || self.lookup_local(name).is_some() {
            return false;
        }
        let Some(op) = self.resolve_global_op(name, slot) else {
            return false;
        };
        match op.target {
            Target::Builtin(
                Builtin::Boolean
                | Builtin::String
                | Builtin::Nat
                | Builtin::Int
                | Builtin::Cardinality
                | Builtin::IsFiniteSet
                | Builtin::Len
                | Builtin::Head
                | Builtin::Tail
                | Builtin::Append
                | Builtin::SubSeq
                | Builtin::Seq
                | Builtin::Permutations
                | Builtin::Binary(_)
                | Builtin::Unary(_)
                | Builtin::Negate,
            ) => true,
            Target::Definition { body, .. } => self.expr_is_pure_callee_body(body, depth + 1),
            _ => false,
        }
    }

    fn direct_ops_are_pure(&self, ops: &[DirectOp<'_, 'src>]) -> bool {
        ops.iter().all(|op| match op {
            DirectOp::Guard(g) => self.expr_is_pure_callee_body(g.expr, 0),
            DirectOp::Assign { rhs, .. } => self.expr_is_pure_callee_body(rhs, 0),
            DirectOp::UnionSingleton { elem, .. } => self.expr_is_pure_callee_body(elem, 0),
            DirectOp::Let(l) => {
                l.definitions.iter().all(|d| match &d.kind {
                    LocalDefinitionKind::Operator { body, .. } => {
                        self.expr_is_pure_callee_body(body, 0)
                    }
                    _ => false,
                }) && self.direct_ops_are_pure(&l.ops)
            }
            DirectOp::If(i) => {
                self.expr_is_pure_callee_body(i.condition.expr, 0)
                    && self.direct_ops_are_pure(&i.then_ops)
                    && self.direct_ops_are_pure(&i.else_ops)
            }
            DirectOp::Case(c) => {
                c.arms.iter().all(|arm| {
                    self.expr_is_pure_callee_body(arm.condition.expr, 0)
                        && self.direct_ops_are_pure(&arm.ops)
                }) && c
                    .other
                    .as_deref()
                    .is_none_or(|o| self.direct_ops_are_pure(o))
            }
            DirectOp::Call(call) => {
                call.arguments
                    .iter()
                    .all(|a| self.expr_is_pure_callee_body(a, 0))
                    && self.direct_ops_are_pure(&call.ops)
            }
            _ => false,
        })
    }

    fn expr_is_pure_callee_body(&self, expr: &Expr<'src>, depth: usize) -> bool {
        if depth > 6 {
            return false;
        }
        if is_pure_leaf_expr(expr) || matches!(expr.kind, ExprKind::Identifier(_)) {
            return true;
        }
        match &expr.kind {
            ExprKind::Group(inner)
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. }
            | ExprKind::Field { target: inner, .. } => self.expr_is_pure_callee_body(inner, depth),
            ExprKind::Binary { left, right, .. } => {
                self.expr_is_pure_callee_body(left, depth)
                    && self.expr_is_pure_callee_body(right, depth)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|i| self.expr_is_pure_callee_body(&i.operand, depth)),
            ExprKind::Tuple(items) | ExprKind::Set(items) => items
                .iter()
                .all(|e| self.expr_is_pure_callee_body(e, depth)),
            ExprKind::Record(fields) => fields
                .iter()
                .all(|f| self.expr_is_pure_callee_body(&f.value, depth)),
            ExprKind::Index { target, arguments } => {
                self.expr_is_pure_callee_body(target, depth)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_pure_callee_body(a, depth))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_is_pure_callee_body(condition, depth)
                    && self.expr_is_pure_callee_body(then_branch, depth)
                    && self.expr_is_pure_callee_body(else_branch, depth)
            }
            ExprKind::Call { name, arguments } => {
                self.call_target_is_pure(name.text, None, depth)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_pure_callee_body(a, depth))
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                self.call_target_is_pure(name.text, Some(*slot), depth)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_pure_callee_body(a, depth))
            }
            _ => false,
        }
    }

    fn expr_is_len_only(&self, expr: &Expr<'src>, var: &str, field_name: &str) -> bool {
        if self.is_var_len_call(expr, var, field_name) || is_pure_leaf_expr(expr) {
            return true;
        }
        match &expr.kind {
            ExprKind::Identifier(name) => *name != var,
            ExprKind::Group(inner)
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. }
            | ExprKind::Field { target: inner, .. } => {
                self.expr_is_len_only(inner, var, field_name)
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_is_len_only(left, var, field_name)
                    && self.expr_is_len_only(right, var, field_name)
            }
            ExprKind::Call { name, arguments } => {
                self.call_target_is_pure(name.text, None, 0)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_len_only(a, var, field_name))
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                self.call_target_is_pure(name.text, Some(*slot), 0)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_len_only(a, var, field_name))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_is_len_only(condition, var, field_name)
                    && self.expr_is_len_only(then_branch, var, field_name)
                    && self.expr_is_len_only(else_branch, var, field_name)
            }
            _ => false,
        }
    }

    fn collect_prefix_key_expr(
        &self,
        expr: &'ast Expr<'src>,
        var: &str,
        field_name: &str,
        key: &mut Option<&'ast Expr<'src>>,
    ) -> bool {
        if self.is_var_len_call(expr, var, field_name) || is_pure_leaf_expr(expr) {
            return true;
        }
        if let Some(k) = self.match_var_prefix_slice(expr, var, field_name) {
            if let Some(prev) = *key {
                return exprs_structurally_eq(prev, k);
            }
            *key = Some(k);
            return true;
        }
        match &expr.kind {
            ExprKind::Identifier(name) => *name != var,
            ExprKind::Group(inner)
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. }
            | ExprKind::Field { target: inner, .. } => {
                self.collect_prefix_key_expr(inner, var, field_name, key)
            }
            ExprKind::Binary { left, right, .. } => {
                self.collect_prefix_key_expr(left, var, field_name, key)
                    && self.collect_prefix_key_expr(right, var, field_name, key)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|i| self.collect_prefix_key_expr(&i.operand, var, field_name, key)),
            ExprKind::Call { .. } | ExprKind::GlobalCall { .. } => {
                self.collect_prefix_key_call(expr, var, field_name, key)
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => items
                .iter()
                .all(|e| self.collect_prefix_key_expr(e, var, field_name, key)),
            ExprKind::Record(fields) => fields
                .iter()
                .all(|f| self.collect_prefix_key_expr(&f.value, var, field_name, key)),
            ExprKind::Index { target, arguments } => {
                self.collect_prefix_key_expr(target, var, field_name, key)
                    && arguments
                        .iter()
                        .all(|a| self.collect_prefix_key_expr(a, var, field_name, key))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.collect_prefix_key_expr(condition, var, field_name, key)
                    && self.collect_prefix_key_expr(then_branch, var, field_name, key)
                    && self.collect_prefix_key_expr(else_branch, var, field_name, key)
            }
            _ => false,
        }
    }

    fn collect_prefix_key_call(
        &self,
        expr: &'ast Expr<'src>,
        var: &str,
        field_name: &str,
        key: &mut Option<&'ast Expr<'src>>,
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
        self.call_target_is_pure(name, slot, 0)
            && arguments
                .iter()
                .all(|a| self.collect_prefix_key_expr(a, var, field_name, key))
    }

    fn collect_prefix_key_ops(
        &self,
        ops: &[DirectOp<'ast, 'src>],
        var: &str,
        field_name: &str,
        key: &mut Option<&'ast Expr<'src>>,
    ) -> bool {
        ops.iter().all(|op| match op {
            DirectOp::Guard(g) => self.collect_prefix_key_expr(g.expr, var, field_name, key),
            DirectOp::Assign { rhs, .. } => self.collect_prefix_key_expr(rhs, var, field_name, key),
            DirectOp::UnionSingleton { elem, .. } => {
                self.collect_prefix_key_expr(elem, var, field_name, key)
            }
            _ => false,
        })
    }

    fn peel_prefix_steps<'a>(
        &self,
        mut cur_ops: &'a [DirectOp<'ast, 'src>],
        var: &str,
        field_name: &str,
    ) -> (Vec<PrefixStep<'ast, 'src>>, &'a [DirectOp<'ast, 'src>]) {
        let mut steps = Vec::new();
        while !cur_ops.is_empty() {
            if let [DirectOp::Let(let_op)] = cur_ops {
                let defs_ok = let_op.definitions.iter().all(|d| match &d.kind {
                    LocalDefinitionKind::Operator {
                        name: OperatorName::Named(n),
                        parameters,
                        body,
                        ..
                    } if parameters.is_empty() && n.text != var => {
                        self.expr_is_len_only(body, var, field_name)
                    }
                    _ => false,
                });
                if !defs_ok {
                    break;
                }
                steps.push(PrefixStep::Let(let_op.definitions));
                cur_ops = &let_op.ops;
                continue;
            }
            if let Some(DirectOp::Guard(g)) = cur_ops.first()
                && expr_avoids_names(g.expr, &[var])
                && self.expr_is_pure_callee_body(g.expr, 0)
            {
                steps.push(PrefixStep::Guard(g.expr));
                cur_ops = &cur_ops[1..];
                continue;
            }
            break;
        }
        (steps, cur_ops)
    }

    fn emit_prefix_steps(
        &mut self,
        steps: &[PrefixStep<'ast, 'src>],
        var: &'src str,
        rep: &Value,
        body_scope: &Scope<'ast, 'src>,
        end_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        for step in steps {
            match *step {
                PrefixStep::Let(defs) => {
                    let var_pos = self.locals.len();
                    self.locals.push((var, LocalVal::Const(rep.clone())));
                    let r = self.bind_eager_let_defs(defs, body_scope, false, true);
                    self.locals.remove(var_pos);
                    r?;
                }
                PrefixStep::Guard(g) => {
                    let (cond, _) = self.compile_expr(g, body_scope, false)?;
                    end_jmps.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
                }
            }
        }
        Some(())
    }

    fn emit_clamped_prefix_key(
        &mut self,
        key_expr: &'ast Expr<'src>,
        max_len: usize,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<super::super::value::Reg> {
        let (raw_k, _) = self.compile_expr(key_expr, body_scope, false)?;
        let k_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: k_reg,
            src: raw_k,
        })?;
        let max_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: max_r,
            imm: i32::try_from(max_len).ok()?,
        })?;
        let le_max = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: le_max,
            op: CmpOp::Le,
            lhs: k_reg,
            rhs: max_r,
        })?;
        let ok_max = self.emit(Instr::JumpIfTrue {
            cond: le_max,
            target: 0,
        })?;
        self.emit(Instr::Deopt)?;
        let after_max = self.cur_pc()?;
        self.patch_jump(ok_max, after_max)?;
        let zero_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: zero_r,
            imm: 0,
        })?;
        let ge_zero = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: ge_zero,
            op: CmpOp::Ge,
            lhs: k_reg,
            rhs: zero_r,
        })?;
        let ok_zero = self.emit(Instr::JumpIfTrue {
            cond: ge_zero,
            target: 0,
        })?;
        self.emit(Instr::LoadInt { dst: k_reg, imm: 0 })?;
        let after_zero = self.cur_pc()?;
        self.patch_jump(ok_zero, after_zero)?;
        Some(k_reg)
    }

    fn emit_prefix_mult_dispatch(
        &mut self,
        k_reg: super::super::value::Reg,
        mults: &[i32],
        len: usize,
    ) -> Option<super::super::value::Reg> {
        let repeat_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadInt {
            dst: repeat_reg,
            imm: 1,
        })?;
        let mut mult_done = Vec::with_capacity(len);
        for (k, &m) in mults.iter().enumerate().take(len) {
            let k_lit = self.alloc_reg()?;
            self.emit(Instr::LoadInt {
                dst: k_lit,
                imm: i32::try_from(k).ok()?,
            })?;
            let eq = self.alloc_reg()?;
            self.emit(Instr::ValEq {
                dst: eq,
                lhs: k_reg,
                rhs: k_lit,
                negate: false,
            })?;
            let skip = self.emit(Instr::JumpIfFalse {
                cond: eq,
                target: 0,
            })?;
            self.emit(Instr::LoadInt {
                dst: repeat_reg,
                imm: m,
            })?;
            mult_done.push(self.emit(Instr::Jump { target: 0 })?);
            let next_arm = self.cur_pc()?;
            self.patch_jump(skip, next_arm)?;
        }
        let after_mult = self.cur_pc()?;
        for j in mult_done {
            self.patch_jump(j, after_mult)?;
        }
        Some(repeat_reg)
    }

    fn try_compile_static_prefix_batched(
        &mut self,
        var: &'src str,
        values: &[Value],
        body_ops: &[DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let prod = detect_rec_seq_product(values)?;
        let (steps, cur_ops) = self.peel_prefix_steps(body_ops, var, &prod.field_name);
        let mut key_expr = None;
        if !self.collect_prefix_key_ops(cur_ops, var, &prod.field_name, &mut key_expr) {
            return None;
        }
        let key_expr = key_expr?;
        let shape = self.infer_domain_shape(values);
        let cp = self.save_checkpoint();
        let res = (|| {
            let saved_locals = self.locals.len();
            let mut end_jmps = Vec::new();
            self.emit_prefix_steps(&steps, var, &values[0], body_scope, &mut end_jmps)?;
            let k_reg = self.emit_clamped_prefix_key(key_expr, prod.len, body_scope)?;
            let repeat_reg = self.emit_prefix_mult_dispatch(k_reg, &prod.mults, prod.len)?;
            let table = self.intern_const_domain_table(0, prod.prefix_slices)?;
            let iter = self.alloc_iter()?;
            let slot = self.alloc_ref()?;
            if let Some(sh) = shape {
                self.ref_shapes.push((slot, sh));
            }
            self.emit(Instr::IterConstTableInit {
                iter,
                table,
                idx: k_reg,
            })?;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterConstNextRef {
                iter,
                dst: slot,
                done: 0,
            })?;
            self.loop_depth += 1;
            let loop_local_len = self.locals.len();
            self.locals.push((var, LocalVal::Ref(slot)));
            let saved_fail = self.fail_target.replace(head_pc);
            let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
            let compiled = self
                .compile_direct_ops(cur_ops, body_scope)
                .and_then(|()| self.emit(Instr::SetRepeat { count: repeat_reg }))
                .and_then(|_| self.emit(Instr::YieldDelta))
                .and_then(|_| self.emit(Instr::Jump { target: head_pc }));
            self.fail_target = saved_fail;
            self.iter_emits = saved_emitted;
            self.locals.truncate(loop_local_len);
            self.loop_depth -= 1;
            self.locals.truncate(saved_locals);
            compiled?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, end_pc)?;
            for j in end_jmps {
                self.patch_jump(j, end_pc)?;
            }
            Some(())
        })();
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn emit_static_witness_membership(
        &mut self,
        rhs: &'ast Expr<'src>,
        values: &[Value],
        body_scope: &Scope<'ast, 'src>,
        end_jmps: &mut Vec<u16>,
    ) -> Option<super::super::value::Reg> {
        let (cand_raw, _) = self.compile_expr(rhs, body_scope, false)?;
        let cand_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: cand_reg,
            src: cand_raw,
        })?;
        let dom_id = self.intern_const(Value::set(values.iter().cloned()))?;
        let dom_ref = self.alloc_ref()?;
        self.emit(Instr::BorrowConst {
            dst: dom_ref,
            id: dom_id,
        })?;
        let in_dom = self.alloc_reg()?;
        self.emit(Instr::RefSetContains {
            dst: in_dom,
            set: dom_ref,
            elem: cand_reg,
            negate: false,
        })?;
        end_jmps.push(self.emit(Instr::JumpIfFalse {
            cond: in_dom,
            target: 0,
        })?);
        Some(cand_reg)
    }

    fn try_compile_static_direct_witness(
        &mut self,
        var: &'src str,
        values: &[Value],
        body_ops: &[DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if values.len() < 4 {
            return None;
        }
        let (field_name, first_len, _) = classify_rec_single_seq(&values[0])?;
        if !values.iter().all(|v| {
            v.kind() == Kind::Record
                && classify_rec_single_seq(v)
                    .is_some_and(|(f, len, _)| f == field_name && len == first_len)
        }) {
            return None;
        }
        let (steps, cur_ops) = self.peel_prefix_steps(body_ops, var, &field_name);
        let rhs = match_direct_var_eq_guard(cur_ops.first()?, var)?;
        let cp = self.save_checkpoint();
        let res = (|| {
            let saved_locals = self.locals.len();
            let mut end_jmps = Vec::new();
            self.emit_prefix_steps(&steps, var, &values[0], body_scope, &mut end_jmps)?;
            let cand_reg =
                self.emit_static_witness_membership(rhs, values, body_scope, &mut end_jmps)?;
            let fail_jump_skip = self.emit(Instr::Jump { target: 0 })?;
            let fail_pc = self.cur_pc()?;
            let fail_exit = self.emit(Instr::Jump { target: 0 })?;
            let rest_pc = self.cur_pc()?;
            self.patch_jump(fail_jump_skip, rest_pc)?;
            self.locals
                .push((var, LocalVal::Reg(cand_reg, RegTy::Boxed)));
            let saved_fail = self.fail_target.replace(fail_pc);
            let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
            let compiled = self
                .compile_direct_ops(&cur_ops[1..], body_scope)
                .and_then(|()| self.emit(Instr::YieldDelta).map(|_| ()));
            self.fail_target = saved_fail;
            self.iter_emits = saved_emitted;
            self.locals.truncate(saved_locals);
            compiled?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(fail_exit, end_pc)?;
            for j in end_jmps {
                self.patch_jump(j, end_pc)?;
            }
            Some(())
        })();
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }
}

fn match_direct_var_eq_guard<'ast, 'src>(
    op: &DirectOp<'ast, 'src>,
    var: &str,
) -> Option<&'ast Expr<'src>> {
    let DirectOp::Guard(eq_g) = op else {
        return None;
    };
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(eq_g.expr).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    if matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == var)
        && expr_avoids_names(right, &[var])
    {
        return Some(right);
    }
    if matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == var)
        && expr_avoids_names(left, &[var])
    {
        return Some(left);
    }
    None
}
