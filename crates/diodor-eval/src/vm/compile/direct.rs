//! Direct-action `DirectOp` sequence lowering and action-level control flow
//! for the Tier 2 VM compiler.

use diodor_syntax::Expr;

use crate::environment::{Parameter, Scope};
use crate::relation::compiled::DirectOp;

use super::super::ir::{CmpOp, Instr, IntBinOp};
use super::super::value::Reg;
use super::analysis::count_scalar_uses_direct_ops;
use super::{RegTy, VmCompiler};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn compile_direct_ops_entry(
        &mut self,
        ops: &[DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
        post_guard_pc: &mut u16,
    ) -> Option<()> {
        let mark = self.next_reg;
        match ops.first() {
            Some(DirectOp::Guard(g))
                if !g.kind.contains_expr() && self.code.is_empty() && self.loop_depth == 0 =>
            {
                self.compile_one_direct_op(&ops[0], scope)?;
                self.reclaim_temps(mark);
                *post_guard_pc = self.cur_pc()?;
                self.compile_direct_ops(&ops[1..], scope)
            }
            Some(DirectOp::Let(let_op)) if self.code.is_empty() && self.loop_depth == 0 => {
                let saved_len = self.locals.len();
                let env = self.env;
                let ok = self.bind_let_defs_with_cache(let_op.definitions, scope, false, |name| {
                    count_scalar_uses_direct_ops(&let_op.ops, name, env).is_some_and(|n| n >= 2)
                });
                if ok.is_none() {
                    self.locals.truncate(saved_len);
                    return None;
                }
                let res = self.compile_direct_ops_entry(&let_op.ops, scope, post_guard_pc);
                self.locals.truncate(saved_len);
                res?;
                self.reclaim_temps(mark);
                self.compile_direct_ops(&ops[1..], scope)
            }
            _ => self.compile_direct_ops(ops, scope),
        }
    }

    pub(in crate::vm) fn compile_direct_ops(
        &mut self,
        ops: &[DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let mark = self.next_reg;
        for op in ops {
            self.compile_one_direct_op(op, scope)?;
            self.reclaim_temps(mark);
        }
        Some(())
    }

    pub(in crate::vm) fn emit_fail_if_false(&mut self, cond: Reg) -> Option<()> {
        if let Some(target) = self.fail_target {
            if self.iter_emits > 0 {
                let skip = self.emit(Instr::JumpIfTrue { cond, target: 0 })?;
                self.emit(Instr::ResetDelta)?;
                self.emit(Instr::Jump { target })?;
                let resume_pc = self.cur_pc()?;
                self.patch_jump(skip, resume_pc)?;
            } else {
                self.emit(Instr::JumpIfFalse { cond, target })?;
            }
            return Some(());
        }
        let fail_jmp = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
        let ok_jmp = self.emit(Instr::Jump { target: 0 })?;
        let fail_pc = self.cur_pc()?;
        self.patch_jump(fail_jmp, fail_pc)?;
        self.emit(Instr::ReturnActionFalse)?;
        let resume_pc = self.cur_pc()?;
        self.patch_jump(ok_jmp, resume_pc)?;
        Some(())
    }

    pub(in crate::vm) fn emit_unconditional_fail(&mut self) -> Option<()> {
        if let Some(target) = self.fail_target {
            if self.iter_emits > 0 {
                self.emit(Instr::ResetDelta)?;
            }
            self.emit(Instr::Jump { target })?;
        } else {
            self.emit(Instr::ReturnActionFalse)?;
        }
        Some(())
    }

    fn compile_action_expr_memo(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        allow_parent: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.loop_depth >= 2
            && super::super::compile_compound::memo::expr_worth_loop_memo(expr)
            && let Some(deps) = self.resolve_memo_deps(&[expr])
            && let Some(table) = self.alloc_memo_table()
        {
            return self.emit_memoized_body(table, &deps, |c| c.compile_expr(expr, scope, false));
        }
        if allow_parent && let Some(site_id) = self.resolve_parent_expr_site(expr, scope) {
            return self.emit_parent_memo_expr(site_id, |c| c.compile_expr(expr, scope, false));
        }
        self.compile_expr(expr, scope, false)
    }

    pub(in crate::vm) fn compile_one_direct_op(
        &mut self,
        op: &DirectOp<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        match op {
            DirectOp::Guard(guard) => {
                if let Some(b) = self
                    .try_eval_const(guard.expr, scope)
                    .and_then(|v| v.as_bool())
                {
                    if !b {
                        self.emit_unconditional_fail()?;
                    }
                    return Some(());
                }
                let (cond, _) = self.compile_action_expr_memo(guard.expr, scope, true)?;
                self.emit_fail_if_false(cond)
            }
            DirectOp::ExistsCount {
                binder,
                domain,
                predicate,
            } => self.compile_exists_count(binder, domain, predicate, scope),
            DirectOp::WitnessCount(expr) => self.compile_witness_count(expr, scope),
            DirectOp::OrCount { guard, branches } => self.compile_or_count(*guard, branches, scope),
            DirectOp::Assign {
                slot,
                rhs,
                reads_primed,
                ..
            } => {
                let (val, _) = if *reads_primed {
                    self.compile_expr(rhs, scope, false)?
                } else {
                    self.compile_action_expr_memo(rhs, scope, false)?
                };
                let slot_u16 = u16::try_from(*slot).ok()?;
                self.emit(Instr::EmitSlot {
                    slot: slot_u16,
                    val,
                })?;
                self.iter_emits = self.iter_emits.saturating_add(1);
                Some(())
            }
            DirectOp::UnionSingleton { slot, elem, .. } => {
                self.mark_read_slot(*slot, false);
                let (val, _) = self.compile_expr(elem, scope, false)?;
                let slot_u16 = u16::try_from(*slot).ok()?;
                self.emit(Instr::EmitSlotUnionSingleton {
                    slot: slot_u16,
                    elem: val,
                })?;
                self.iter_emits = self.iter_emits.saturating_add(1);
                Some(())
            }
            DirectOp::Let(let_op) => self.compile_direct_let(let_op, scope),
            DirectOp::If(if_op) => self.compile_direct_if(if_op, scope),
            DirectOp::Case(case_op) => self.compile_direct_case(case_op, scope),
            DirectOp::Call(call_op) => self.compile_direct_call(call_op, scope),
        }
    }

    fn compile_or_count(
        &mut self,
        guard: Option<&'ast Expr<'src>>,
        branches: &[&'ast Expr<'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let skip_all = if let Some(g) = guard {
            let (gr, _) = self.compile_expr(g, scope, false)?;
            Some(self.emit(Instr::JumpIfFalse {
                cond: gr,
                target: 0,
            })?)
        } else {
            None
        };
        let count_reg = self.alloc_reg()?;
        let one_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: count_reg,
            imm: 0,
        })?;
        self.emit(Instr::LoadInt {
            dst: one_reg,
            imm: 1,
        })?;
        let mark = self.next_reg;
        for &branch in branches {
            let (br, _) = self.compile_expr(branch, scope, false)?;
            let skip = self.emit(Instr::JumpIfFalse {
                cond: br,
                target: 0,
            })?;
            self.emit(Instr::IntBin {
                dst: count_reg,
                op: IntBinOp::Add,
                lhs: count_reg,
                rhs: one_reg,
            })?;
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip, next_pc)?;
            self.reclaim_temps(mark);
        }
        let zero_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: zero_reg,
            imm: 0,
        })?;
        let nonzero = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: nonzero,
            op: CmpOp::Gt,
            lhs: count_reg,
            rhs: zero_reg,
        })?;
        self.emit_fail_if_false(nonzero)?;
        self.emit(Instr::SetRepeat { count: count_reg })?;
        self.iter_emits = self.iter_emits.saturating_add(1);
        if let Some(j) = skip_all {
            let end_pc = self.cur_pc()?;
            self.patch_jump(j, end_pc)?;
        }
        Some(())
    }

    fn compile_direct_call(
        &mut self,
        call_op: &crate::relation::compiled::DirectCall<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if call_op.parameters.len() != call_op.arguments.len() {
            return None;
        }
        let snap = self.snapshot_locals();
        let mut bound = Vec::with_capacity(call_op.arguments.len());
        for (param, arg) in call_op.parameters.iter().zip(call_op.arguments.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            let val = self.prepare_call_arg(arg, scope, &snap, false)?;
            bound.push((pname, val));
        }
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.compile_direct_ops(&call_op.ops, &Scope::default());
        self.locals = saved;
        res
    }

    fn compile_direct_let(
        &mut self,
        let_op: &crate::relation::compiled::DirectLet<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let saved_len = self.locals.len();
        let env = self.env;
        let ok = self.bind_let_defs_with_cache(let_op.definitions, scope, false, |name| {
            count_scalar_uses_direct_ops(&let_op.ops, name, env).is_some_and(|n| n >= 2)
        });
        if ok.is_none() {
            self.locals.truncate(saved_len);
            return None;
        }
        let res = self.compile_direct_ops(&let_op.ops, scope);
        self.locals.truncate(saved_len);
        res
    }

    fn compile_direct_if(
        &mut self,
        if_op: &crate::relation::compiled::DirectIf<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if let Some(b) = self
            .try_eval_const(if_op.condition.expr, scope)
            .and_then(|v| v.as_bool())
        {
            return self
                .compile_direct_ops(if b { &if_op.then_ops } else { &if_op.else_ops }, scope);
        }
        let (cond, _) = if self.loop_depth >= 2
            && super::super::compile_compound::memo::expr_worth_loop_memo(if_op.condition.expr)
            && let Some(deps) = self.resolve_memo_deps(&[if_op.condition.expr])
            && let Some(table) = self.alloc_memo_table()
        {
            self.emit_memoized_body(table, &deps, |c| {
                c.compile_expr(if_op.condition.expr, scope, false)
            })?
        } else if let Some(site_id) = self.resolve_parent_expr_site(if_op.condition.expr, scope) {
            self.emit_parent_memo_expr(site_id, |c| {
                c.compile_expr(if_op.condition.expr, scope, false)
            })?
        } else {
            self.compile_expr(if_op.condition.expr, scope, false)?
        };
        let jmp_else = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
        self.compile_direct_ops(&if_op.then_ops, scope)?;
        let jmp_end = self.emit(Instr::Jump { target: 0 })?;
        let else_pc = self.cur_pc()?;
        self.patch_jump(jmp_else, else_pc)?;
        self.compile_direct_ops(&if_op.else_ops, scope)?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(jmp_end, end_pc)?;
        Some(())
    }

    fn compile_direct_case(
        &mut self,
        case_op: &crate::relation::compiled::DirectCase<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let mut end_jumps = Vec::with_capacity(case_op.arms.len());
        for arm in &case_op.arms {
            let (cond, _) = self.compile_expr(arm.condition.expr, scope, false)?;
            let skip = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
            self.compile_direct_ops(&arm.ops, scope)?;
            end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip, next_pc)?;
        }
        if let Some(other) = &case_op.other {
            self.compile_direct_ops(other, scope)?;
        } else {
            self.emit(Instr::Deopt)?;
        }
        let end_pc = self.cur_pc()?;
        for j in end_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some(())
    }
}
