//! Prefix, binary, boolean short-circuit, conditional, integer, equality,
//! and bitset-alignment lowering for the Tier 2 VM compiler.

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::parse_integer_literal;

use crate::builtins::Builtin;
use crate::environment::{Scope, Target};

use super::super::ir::{CmpOp, Instr, IntBinOp};
use super::super::value::SetUse;
use super::super::value::{RefSlot, Reg};
use super::analysis::strip_group;
use super::{LocalVal, RegTy, VmCompiler};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_prefix(
        &mut self,
        kind: OperatorKind,
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match kind {
            OperatorKind::Not => {
                let (src, _) = self.compile_expr(operand, scope, primed)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::BoolNot { dst, src })?;
                Some((dst, RegTy::Bool))
            }
            OperatorKind::Minus => {
                let is_builtin = matches!(
                    self.env.operator("-.").map(|o| o.target),
                    Some(Target::Builtin(Builtin::Negate))
                );
                if !is_builtin {
                    return None;
                }
                let (src, _) = self.compile_expr(operand, scope, primed)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::IntNeg { dst, src })?;
                Some((dst, RegTy::Int))
            }
            OperatorKind::Unchanged if self.allow_primed && !primed => {
                self.compile_unchanged(operand, scope)
            }
            OperatorKind::Enabled
                if !primed && !self.in_action && self.enabled_primed.is_none() =>
            {
                self.compile_enabled(operand, scope)
            }
            OperatorKind::BigUnion => {
                let saved_ref = self.next_ref;
                if let Some(src) = self.try_compile_ref(operand, scope, primed) {
                    let dst = self.alloc_reg()?;
                    self.emit(Instr::RefBigUnion { dst, src })?;
                    self.next_ref = saved_ref;
                    return Some((dst, RegTy::Boxed));
                }
                self.next_ref = saved_ref;
                let (src, _) = self.compile_expr(operand, scope, primed)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::BigUnion { dst, src })?;
                Some((dst, RegTy::Boxed))
            }
            _ => None,
        }
    }

    pub(super) fn compile_binary(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !self.binary_op_is_builtin(kind) {
            return None;
        }
        self.compile_binary_direct(kind, left, right, scope, primed)
    }

    pub(in crate::vm) fn compile_binary_direct(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match kind {
            OperatorKind::And => self.compile_short_circuit(true, left, right, scope, primed),
            OperatorKind::Or => self.compile_short_circuit(false, left, right, scope, primed),
            OperatorKind::Implies => self.compile_implies(left, right, scope, primed),
            OperatorKind::Equivalent => self.compile_equiv(left, right, scope, primed),
            OperatorKind::Equal | OperatorKind::NotEqual => {
                self.compile_eq(left, right, kind == OperatorKind::NotEqual, scope, primed)
            }
            OperatorKind::Plus
            | OperatorKind::Minus
            | OperatorKind::Times
            | OperatorKind::IntegerDivide
            | OperatorKind::Remainder => self.compile_int_bin(kind, left, right, scope, primed),
            OperatorKind::Less
            | OperatorKind::LessEqual
            | OperatorKind::Greater
            | OperatorKind::GreaterEqual => self.compile_int_cmp(kind, left, right, scope, primed),
            OperatorKind::In | OperatorKind::NotIn => {
                let set_use = match strip_group(right).kind {
                    ExprKind::ConstSlot { .. }
                    | ExprKind::GlobalRead { .. }
                    | ExprKind::Identifier(_) => SetUse::Test,
                    ExprKind::Binary { operator, .. }
                        if matches!(
                            operator.kind,
                            OperatorKind::Intersect | OperatorKind::SetDifference
                        ) =>
                    {
                        SetUse::Test
                    }
                    _ => self.set_use,
                };
                let before = std::mem::replace(&mut self.set_use, set_use);
                let negate = kind == OperatorKind::NotIn;
                let tested = self.compile_membership(left, right, negate, scope, primed);
                self.set_use = before;
                tested
            }
            // TLC evaluates the other set although nothing is tested against it.
            OperatorKind::SubsetEqual | OperatorKind::Subset if matches!(&strip_group(left).kind, ExprKind::Set(items) if items.is_empty()) => {
                None
            }
            OperatorKind::SubsetEqual | OperatorKind::Subset => {
                self.compile_subset(left, right, kind == OperatorKind::Subset, scope, primed)
            }
            OperatorKind::SupersetEqual | OperatorKind::Superset => {
                self.compile_subset(right, left, kind == OperatorKind::Superset, scope, primed)
            }
            OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference => {
                self.compile_set_bin(kind, left, right, scope, primed)
            }
            OperatorKind::Concat => self.compile_concat(left, right, scope, primed),
            OperatorKind::Range => {
                let (lo, _) = self.compile_expr(left, scope, primed)?;
                let (hi, _) = self.compile_expr(right, scope, primed)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::IntRange { dst, lo, hi })?;
                Some((dst, RegTy::Boxed))
            }
            _ => None,
        }
    }

    fn compile_short_circuit(
        &mut self,
        is_and: bool,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let (lr, _) = self.compile_expr(left, scope, primed)?;
        self.emit(Instr::Move { dst, src: lr })?;
        self.reclaim_temps(mark);
        let jmp = if is_and {
            self.emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            })?
        } else {
            self.emit(Instr::JumpIfTrue {
                cond: dst,
                target: 0,
            })?
        };
        let (rr, _) = self.compile_expr(right, scope, primed)?;
        self.emit(Instr::Move { dst, src: rr })?;
        self.reclaim_temps(mark);
        let after = self.cur_pc()?;
        self.patch_jump(jmp, after)?;
        Some((dst, RegTy::Bool))
    }

    fn compile_implies(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let (lr, _) = self.compile_expr(left, scope, primed)?;
        let jmp_false = self.emit(Instr::JumpIfFalse {
            cond: lr,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        let (rr, _) = self.compile_expr(right, scope, primed)?;
        self.emit(Instr::Move { dst, src: rr })?;
        self.reclaim_temps(mark);
        let jmp_end = self.emit(Instr::Jump { target: 0 })?;
        let false_pc = self.cur_pc()?;
        self.patch_jump(jmp_false, false_pc)?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(jmp_end, end_pc)?;
        Some((dst, RegTy::Bool))
    }

    fn compile_equiv(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (lr, _) = self.compile_expr(left, scope, primed)?;
        let (rr, _) = self.compile_expr(right, scope, primed)?;
        // Check both are Bool by using a short-circuit-free ValEq only after ensuring Bool;
        // if either is non-Bool, deopt cleanly!
        let dst = self.alloc_reg()?;
        let tmp = self.alloc_reg()?;
        self.emit(Instr::BoolNot { dst: tmp, src: lr })?;
        self.emit(Instr::BoolNot { dst: tmp, src: rr })?;
        self.emit(Instr::ValEq {
            dst,
            lhs: lr,
            rhs: rr,
            negate: false,
        })?;
        Some((dst, RegTy::Bool))
    }

    pub(super) fn compile_junction(
        &mut self,
        kind: OperatorKind,
        items: &'ast [diodor_syntax::JunctionItem<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let is_and = match kind {
            OperatorKind::And => true,
            OperatorKind::Or => false,
            _ => return None,
        };
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        if items.is_empty() {
            self.emit(Instr::LoadBool { dst, val: is_and })?;
            return Some((dst, RegTy::Bool));
        }
        let mut jumps = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let (r, _) = self.compile_expr(&item.operand, scope, primed)?;
            self.emit(Instr::Move { dst, src: r })?;
            self.reclaim_temps(mark);
            if i + 1 < items.len() {
                let j = if is_and {
                    self.emit(Instr::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    })?
                } else {
                    self.emit(Instr::JumpIfTrue {
                        cond: dst,
                        target: 0,
                    })?
                };
                jumps.push(j);
            }
        }
        let end = self.cur_pc()?;
        for j in jumps {
            self.patch_jump(j, end)?;
        }
        Some((dst, RegTy::Bool))
    }

    pub(super) fn compile_if(
        &mut self,
        cond: &'ast Expr<'src>,
        then_b: &'ast Expr<'src>,
        else_b: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(b) = self.try_eval_const(cond, scope).and_then(|v| v.as_bool()) {
            return self.compile_expr(if b { then_b } else { else_b }, scope, primed);
        }
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let (cr, _) = self.compile_expr(cond, scope, primed)?;
        let jmp_else = self.emit(Instr::JumpIfFalse {
            cond: cr,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        let (tr, tty) = self.compile_expr(then_b, scope, primed)?;
        self.emit(Instr::Move { dst, src: tr })?;
        self.reclaim_temps(mark);
        let jmp_end = self.emit(Instr::Jump { target: 0 })?;
        let else_pc = self.cur_pc()?;
        self.patch_jump(jmp_else, else_pc)?;
        let (er, ety) = self.compile_expr(else_b, scope, primed)?;
        self.emit(Instr::Move { dst, src: er })?;
        self.reclaim_temps(mark);
        let end_pc = self.cur_pc()?;
        self.patch_jump(jmp_end, end_pc)?;
        let ty = if tty == ety { tty } else { RegTy::Any };
        Some((dst, ty))
    }

    pub(super) fn compile_case(
        &mut self,
        arms: &'ast [diodor_syntax::CaseArm<'src>],
        other: Option<&'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let mut end_jumps = Vec::with_capacity(arms.len());
        for arm in arms {
            let (cr, _) = self.compile_expr(&arm.condition, scope, primed)?;
            let skip = self.emit(Instr::JumpIfFalse {
                cond: cr,
                target: 0,
            })?;
            self.reclaim_temps(mark);
            let (vr, _) = self.compile_expr(&arm.value, scope, primed)?;
            self.emit(Instr::Move { dst, src: vr })?;
            self.reclaim_temps(mark);
            end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip, next_pc)?;
        }
        if let Some(other_expr) = other {
            let (vr, _) = self.compile_expr(other_expr, scope, primed)?;
            self.emit(Instr::Move { dst, src: vr })?;
            self.reclaim_temps(mark);
        } else {
            self.emit(Instr::Deopt)?;
        }
        let end_pc = self.cur_pc()?;
        for j in end_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some((dst, RegTy::Any))
    }

    fn compile_int_bin(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let op = match kind {
            OperatorKind::Plus => IntBinOp::Add,
            OperatorKind::Minus => IntBinOp::Sub,
            OperatorKind::Times => IntBinOp::Mul,
            OperatorKind::IntegerDivide => IntBinOp::Div,
            OperatorKind::Remainder => IntBinOp::Mod,
            _ => return None,
        };
        let (lhs, _) = self.compile_expr(left, scope, primed)?;
        let (rhs, _) = self.compile_expr(right, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::IntBin { dst, op, lhs, rhs })?;
        Some((dst, RegTy::Int))
    }

    fn compile_int_cmp(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let op = match kind {
            OperatorKind::Less => CmpOp::Lt,
            OperatorKind::LessEqual => CmpOp::Le,
            OperatorKind::Greater => CmpOp::Gt,
            OperatorKind::GreaterEqual => CmpOp::Ge,
            _ => return None,
        };
        if let (Some(l), Some(r)) = (
            self.try_eval_const(left, scope).and_then(|v| v.as_int()),
            self.try_eval_const(right, scope).and_then(|v| v.as_int()),
        ) {
            let val = match op {
                CmpOp::Lt => l < r,
                CmpOp::Le => l <= r,
                CmpOp::Gt => l > r,
                CmpOp::Ge => l >= r,
            };
            let dst = self.alloc_reg()?;
            self.emit(Instr::LoadBool { dst, val })?;
            return Some((dst, RegTy::Bool));
        }
        let (lhs, _) = self.compile_expr(left, scope, primed)?;
        let (rhs, _) = self.compile_expr(right, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::IntCmp { dst, op, lhs, rhs })?;
        Some((dst, RegTy::Bool))
    }

    fn compile_eq(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(ov) = self.try_compile_overlay_eq(left, right, negate, scope, primed) {
            return Some(ov);
        }
        if let Some(disj) = self.try_compile_disjoint_eq(left, right, negate, scope, primed) {
            return Some(disj);
        }
        if let Some(tup) = self.try_compile_ref_self_tuple_eq(left, right, negate) {
            return Some(tup);
        }
        if let Some(res) = self.try_compile_ref_eq(left, right, negate, scope, primed) {
            return Some(res);
        }
        let (lhs, lty) = self.compile_expr(left, scope, primed)?;
        let saved_ref2 = self.next_ref;
        if !matches!(lty, RegTy::Bitset(_))
            && let Some(rr) = self.try_compile_ref(right, scope, primed)
        {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefEqVal {
                dst,
                lhs: rr,
                rhs: lhs,
                negate,
            })?;
            self.next_ref = saved_ref2;
            return Some((dst, RegTy::Bool));
        }
        self.next_ref = saved_ref2;
        let (rhs, _) = if let RegTy::Bitset(u) = lty
            && let Some(rv) = self.try_eval_const(right, scope)
            && let Some(bits) = self.universes[usize::from(u)].value_to_mask(&rv, &self.atoms)
        {
            let id = self.intern_bitset(bits)?;
            let r = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: r,
                univ: u,
                id,
            })?;
            (r, RegTy::Bitset(u))
        } else {
            self.compile_expr(right, scope, primed)?
        };
        let dst = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst,
            lhs,
            rhs,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_ref_eq(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let lr = self.try_compile_ref(left, scope, primed)?;
        let dst = self.alloc_reg()?;
        if let Some(rr) = self.try_compile_ref(right, scope, primed) {
            self.emit(Instr::RefEqRef {
                dst,
                lhs: lr,
                rhs: rr,
                negate,
            })?;
        } else {
            let (rr, _) = self.compile_expr(right, scope, primed)?;
            self.emit(Instr::RefEqVal {
                dst,
                lhs: lr,
                rhs: rr,
                negate,
            })?;
        }
        self.next_ref = saved_ref;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_ref_self_tuple_eq(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        negate: bool,
    ) -> Option<(Reg, RegTy)> {
        let matched = self
            .match_ref_self_tuple_eq(left, right)
            .or_else(|| self.match_ref_self_tuple_eq(right, left))?;
        let (src, len) = matched;
        let dst = self.alloc_reg()?;
        self.emit(Instr::RefIsTupleLen {
            dst,
            src,
            len,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn match_ref_self_tuple_eq(
        &self,
        ident_expr: &'ast Expr<'src>,
        tuple_expr: &'ast Expr<'src>,
    ) -> Option<(RefSlot, u8)> {
        let ExprKind::Identifier(name) = &strip_group(ident_expr).kind else {
            return None;
        };
        let LocalVal::Ref(slot) = self.lookup_local(name)? else {
            return None;
        };
        let ExprKind::Tuple(items) = &strip_group(tuple_expr).kind else {
            return None;
        };
        if items.is_empty() {
            return None;
        }
        let len = u8::try_from(items.len()).ok()?;
        for (i, item) in items.iter().enumerate() {
            let ExprKind::Index { target, arguments } = &strip_group(item).kind else {
                return None;
            };
            let ExprKind::Identifier(tname) = &strip_group(target).kind else {
                return None;
            };
            if *tname != *name {
                return None;
            }
            let [idx_expr] = arguments.as_slice() else {
                return None;
            };
            let actual = match &strip_group(idx_expr).kind {
                ExprKind::Int(n) => *n,
                ExprKind::Integer(lit) => parse_integer_literal(lit).ok()?,
                _ => return None,
            };
            let expected = i32::try_from(i + 1).ok()?;
            if actual != expected {
                return None;
            }
        }
        Some((slot, len))
    }

    pub(in crate::vm) fn align_bitset_pair(
        &mut self,
        (lhs, lty): (Reg, RegTy),
        (rhs, rty): (Reg, RegTy),
    ) -> Option<(Reg, Reg)> {
        match (lty, rty) {
            (RegTy::Bitset(u), RegTy::Any | RegTy::Boxed) => {
                let r2 = self.alloc_reg()?;
                self.emit(Instr::BoxToBitset {
                    dst: r2,
                    src: rhs,
                    univ: u,
                })?;
                Some((lhs, r2))
            }
            (RegTy::Any | RegTy::Boxed, RegTy::Bitset(u)) => {
                let l2 = self.alloc_reg()?;
                self.emit(Instr::BoxToBitset {
                    dst: l2,
                    src: lhs,
                    univ: u,
                })?;
                Some((l2, rhs))
            }
            _ => Some((lhs, rhs)),
        }
    }
}
