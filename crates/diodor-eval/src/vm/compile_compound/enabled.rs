//! VM lowering for `ENABLED A` when `A` compiles to a pure deterministic
//! [`DirectOp`] sequence.
//!
//! Evaluates all guards and assignment RHS expressions in exact TLC left-to-right
//! order so any runtime error still deopts to the reference solver, while avoiding
//! `Solver::speculate` frame allocation and tree-walking on hot state properties
//! such as `dirty => ENABLED FlushBuffer` and `~dirty => ENABLED Seek(curr)`.

use diodor_syntax::Expr;

use crate::Parameter;
use crate::environment::Scope;
use crate::relation::compiled::{DirectCtx, DirectOp, Kept, compile_direct};

use super::super::compile::{RegTy, VmCompiler};
use super::super::ir::Instr;
use super::super::value::Reg;

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_enabled(
        &mut self,
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        if !self.locals.is_empty() {
            return None;
        }
        let dctx = DirectCtx {
            env: self.env,
            native: self.native,
            bound_domains: &[],
            allow_exists_count: false,
        };
        let kept = Kept::none(self.env.variables.len());
        let (leading_guard, ops) = compile_direct(operand, dctx, scope, &kept)?;
        let cp = self.save_checkpoint();
        let prev_allow_primed = self.allow_primed;
        self.allow_primed = true;
        self.enabled_primed = Some(Vec::new());
        let res = self.compile_enabled_body(leading_guard, &ops, scope);
        self.enabled_primed = None;
        self.allow_primed = prev_allow_primed;
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn compile_enabled_body(
        &mut self,
        leading_guard: Option<&'ast Expr<'src>>,
        ops: &[DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool { dst, val: false })?;
        let mut fail_jmps = Vec::new();
        if let Some(g) = leading_guard {
            self.emit_enabled_guard(g, scope, &mut fail_jmps)?;
            self.reclaim_temps(mark);
        }
        self.compile_enabled_ops(ops, scope, mark, &mut fail_jmps)?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let end_pc = self.cur_pc()?;
        for jmp in fail_jmps {
            self.patch_jump(jmp, end_pc)?;
        }
        self.reclaim_temps(mark);
        Some((dst, RegTy::Bool))
    }

    fn emit_enabled_guard(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        fail_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        if let Some(b) = self.try_eval_const(expr, scope).and_then(|v| v.as_bool()) {
            if !b {
                fail_jmps.push(self.emit(Instr::Jump { target: 0 })?);
            }
            return Some(());
        }
        let (cond, _) = self.compile_expr(expr, scope, false)?;
        fail_jmps.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
        Some(())
    }

    fn compile_enabled_ops(
        &mut self,
        ops: &[DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
        mark: u8,
        fail_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        for op in ops {
            self.compile_one_enabled_op(op, scope, mark, fail_jmps)?;
            self.reclaim_temps(mark);
        }
        Some(())
    }

    fn compile_one_enabled_op(
        &mut self,
        op: &DirectOp<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        mark: u8,
        fail_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        match op {
            DirectOp::Guard(guard) => self.emit_enabled_guard(guard.expr, scope, fail_jmps),
            DirectOp::Assign { slot, rhs, .. } => {
                let (val, _) = self.compile_expr(rhs, scope, false)?;
                let pinned = self.alloc_pinned_reg()?;
                self.emit(Instr::Move {
                    dst: pinned,
                    src: val,
                })?;
                self.enabled_primed.as_mut()?.push((*slot, pinned));
                Some(())
            }
            DirectOp::UnionSingleton { elem, .. } => {
                let _: (Reg, RegTy) = self.compile_expr(elem, scope, false)?;
                Some(())
            }
            DirectOp::Let(let_op) => {
                let saved_len = self.locals.len();
                let ok = self.bind_let_defs(let_op.definitions, scope, false);
                if ok.is_none() {
                    self.locals.truncate(saved_len);
                    return None;
                }
                let res = self.compile_enabled_ops(&let_op.ops, scope, mark, fail_jmps);
                self.locals.truncate(saved_len);
                res
            }
            DirectOp::If(if_op) => self.compile_enabled_if(if_op, scope, mark, fail_jmps),
            DirectOp::Call(call_op) => self.compile_enabled_call(call_op, scope, mark, fail_jmps),
            DirectOp::ExistsCount { .. }
            | DirectOp::WitnessCount(_)
            | DirectOp::OrCount { .. }
            | DirectOp::Case(_) => None,
        }
    }

    fn compile_enabled_if(
        &mut self,
        if_op: &crate::relation::compiled::DirectIf<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        mark: u8,
        fail_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        if let Some(b) = self
            .try_eval_const(if_op.condition.expr, scope)
            .and_then(|v| v.as_bool())
        {
            return self.compile_enabled_ops(
                if b { &if_op.then_ops } else { &if_op.else_ops },
                scope,
                mark,
                fail_jmps,
            );
        }
        let (cond, _) = self.compile_expr(if_op.condition.expr, scope, false)?;
        let else_jmp = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
        self.reclaim_temps(mark);
        let primed_len = self.enabled_primed.as_ref().map_or(0, Vec::len);
        self.compile_enabled_ops(&if_op.then_ops, scope, mark, fail_jmps)?;
        if let Some(pm) = &mut self.enabled_primed {
            pm.truncate(primed_len);
        }
        let end_jmp = self.emit(Instr::Jump { target: 0 })?;
        let else_pc = self.cur_pc()?;
        self.patch_jump(else_jmp, else_pc)?;
        self.compile_enabled_ops(&if_op.else_ops, scope, mark, fail_jmps)?;
        if let Some(pm) = &mut self.enabled_primed {
            pm.truncate(primed_len);
        }
        let end_pc = self.cur_pc()?;
        self.patch_jump(end_jmp, end_pc)?;
        Some(())
    }

    fn compile_enabled_call(
        &mut self,
        call_op: &crate::relation::compiled::DirectCall<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        mark: u8,
        fail_jmps: &mut Vec<u16>,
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
        let res = self.compile_enabled_ops(&call_op.ops, &Scope::default(), mark, fail_jmps);
        self.locals = saved;
        res
    }
}
