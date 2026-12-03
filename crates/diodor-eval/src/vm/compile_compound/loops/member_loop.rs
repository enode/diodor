//! Lazy loop operators, member-assignment yielding, and suffix assignment hoisting.

use diodor_syntax::Expr;

use crate::environment::Scope;

use super::super::super::compile::VmCompiler;
use super::super::super::ir::{CmpOp, Instr};
use super::super::super::value::Reg;
use super::super::LoopHandle;

type HoistedSuffix = (Vec<(u16, Reg)>, Vec<usize>);

enum LazyLoopExpr {
    Emitted(Reg),
    Exhausted,
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn try_compile_lazy_loop_op(
        &mut self,
        var: &'src str,
        op: &crate::relation::compiled::DirectOp<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<bool> {
        use crate::relation::compiled::{DirectOp, expr_avoids_names};
        match op {
            DirectOp::Guard(g)
                if expr_avoids_names(g.expr, &[var])
                    && !super::super::memo::expr_has_prime(g.expr, self.env)
                    && self.try_eval_const(g.expr, scope).is_none() =>
            {
                let LazyLoopExpr::Emitted(pinned) = self.emit_lazy_loop_expr(g.expr, scope)? else {
                    return Some(false);
                };
                self.emit_fail_if_false(pinned)?;
                Some(true)
            }
            DirectOp::Assign {
                slot,
                rhs,
                reads_primed: false,
                ..
            } if expr_avoids_names(rhs, &[var]) => {
                let LazyLoopExpr::Emitted(pinned) = self.emit_lazy_loop_expr(rhs, scope)? else {
                    return Some(false);
                };
                let slot_u16 = u16::try_from(*slot).ok()?;
                self.emit(Instr::EmitSlot {
                    slot: slot_u16,
                    val: pinned,
                })?;
                self.iter_emits = self.iter_emits.saturating_add(1);
                Some(true)
            }
            DirectOp::ExistsCount {
                binder,
                domain,
                predicate,
            } if expr_avoids_names(domain, &[var])
                && (*binder == var || expr_avoids_names(predicate, &[var])) =>
            {
                self.try_compile_lazy_exists_count(binder, domain, predicate, scope)
            }
            DirectOp::Let(let_op) => {
                self.try_compile_lazy_loop_let(var, let_op.definitions, &let_op.ops, scope)
            }
            _ => Some(false),
        }
    }

    fn emit_lazy_loop_expr(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<LazyLoopExpr> {
        let (Some(bit), Some(pinned)) = (self.alloc_lazy_bit(), self.alloc_pinned_reg()) else {
            return Some(LazyLoopExpr::Exhausted);
        };
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let (val, _) = self.compile_expr(expr, scope, false)?;
        self.emit(Instr::Move {
            dst: pinned,
            src: val,
        })?;
        self.emit(Instr::MarkLazyDone { bit })?;
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
        Some(LazyLoopExpr::Emitted(pinned))
    }

    fn try_compile_lazy_exists_count(
        &mut self,
        binder: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<bool> {
        let (Some(bit), Some(count_reg)) = (self.alloc_lazy_bit(), self.alloc_pinned_reg()) else {
            return Some(false);
        };
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let one_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: count_reg,
            imm: 0,
        })?;
        self.emit(Instr::LoadInt {
            dst: one_reg,
            imm: 1,
        })?;
        self.emit_exists_count_loop(binder, domain, predicate, scope, (count_reg, one_reg), 0)?;
        self.emit(Instr::MarkLazyDone { bit })?;
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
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
        Some(true)
    }

    fn try_compile_lazy_loop_let(
        &mut self,
        var: &'src str,
        definitions: &'ast [diodor_syntax::LocalDefinition<'src>],
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<bool> {
        use crate::relation::compiled::{DirectOp, expr_avoids_names};
        let defs_ok = definitions.iter().all(|d| match &d.kind {
            diodor_syntax::LocalDefinitionKind::Operator {
                parameters, body, ..
            } if parameters.is_empty() => expr_avoids_names(body, &[var]),
            _ => false,
        });
        if !defs_ok {
            return Some(false);
        }
        let [
            DirectOp::Assign {
                slot,
                rhs,
                reads_primed: false,
                ..
            },
        ] = ops
        else {
            return Some(false);
        };
        if !expr_avoids_names(rhs, &[var]) {
            return Some(false);
        }
        let (Some(bit), Some(pinned)) = (self.alloc_lazy_bit(), self.alloc_pinned_reg()) else {
            return Some(false);
        };
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let saved_len = self.locals.len();
        let res = (|| {
            self.bind_eager_let_defs(definitions, scope, false, false)?;
            let (val, _) = self.compile_expr(rhs, scope, false)?;
            self.emit(Instr::Move {
                dst: pinned,
                src: val,
            })?;
            Some(())
        })();
        self.locals.truncate(saved_len);
        res?;
        self.emit(Instr::MarkLazyDone { bit })?;
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
        let slot_u16 = u16::try_from(*slot).ok()?;
        self.emit(Instr::EmitSlot {
            slot: slot_u16,
            val: pinned,
        })?;
        self.iter_emits = self.iter_emits.saturating_add(1);
        Some(true)
    }

    pub(super) fn compile_member_assign_yield(
        &mut self,
        slot: usize,
        domain: &'ast Expr<'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let slot_u16 = u16::try_from(slot).ok()?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, m_head, m_done) = self.open_fused_stream(domain, body_scope, false, 0)?;
        let mark = self.next_reg;
        let val_reg = match handle {
            LoopHandle::Bitset { reg, .. }
            | LoopHandle::BitsetPowerSet { reg, .. }
            | LoopHandle::Int { reg, .. }
            | LoopHandle::Boxed { reg } => reg,
            LoopHandle::ConstRef { slot: rslot, .. } | LoopHandle::SetRef { slot: rslot } => {
                let r = self.alloc_reg()?;
                self.emit(Instr::RefUnboxScalar { dst: r, src: rslot })?;
                r
            }
        };
        self.emit(Instr::EmitSlot {
            slot: slot_u16,
            val: val_reg,
        })?;
        self.emit(Instr::YieldDelta)?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: m_head })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(m_done, after_pc)?;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        Some(())
    }

    pub(super) fn compile_member_loop_plan(
        &mut self,
        prefix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        (slot, domain): (usize, &'ast Expr<'src>),
        suffix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let slot_u16 = u16::try_from(slot).ok()?;
        let hoisted_prefix = self.try_hoist_pure_assigns(prefix_ops, scope)?;
        let (hoisted_suffix, rem_suffix) =
            self.try_hoist_member_suffix_assigns(suffix_ops, domain, scope)?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, m_head, m_done) = self.open_fused_stream(domain, scope, false, 0)?;
        self.loop_depth += 1;
        let saved_fail = self.fail_target.replace(m_head);
        let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
        let mark = self.next_reg;
        let inner = (|| {
            if hoisted_prefix.is_empty() {
                self.compile_direct_ops(prefix_ops, scope)?;
            } else {
                self.emit_hoisted_slots(&hoisted_prefix)?;
            }
            let val_reg = self.loop_handle_value_reg(&handle)?;
            self.emit(Instr::EmitSlot {
                slot: slot_u16,
                val: val_reg,
            })?;
            self.iter_emits = self.iter_emits.saturating_add(1);
            self.emit_hoisted_slots(&hoisted_suffix)?;
            if hoisted_suffix.is_empty() {
                self.compile_direct_ops(suffix_ops, scope)?;
            } else {
                for &idx in &rem_suffix {
                    self.compile_direct_ops(&suffix_ops[idx..=idx], scope)?;
                }
            }
            self.emit(Instr::YieldDelta)?;
            self.reclaim_temps(mark);
            self.emit(Instr::Jump { target: m_head })
        })();
        self.fail_target = saved_fail;
        self.iter_emits = saved_emitted;
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        inner?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(m_done, after_pc)?;
        Some(())
    }

    pub(super) fn emit_hoisted_slots(&mut self, slots: &[(u16, Reg)]) -> Option<()> {
        for &(slot, val) in slots {
            self.emit(Instr::EmitSlot { slot, val })?;
            self.iter_emits = self.iter_emits.saturating_add(1);
        }
        Some(())
    }

    fn loop_handle_value_reg(&mut self, handle: &LoopHandle) -> Option<Reg> {
        match *handle {
            LoopHandle::Bitset { reg, .. }
            | LoopHandle::BitsetPowerSet { reg, .. }
            | LoopHandle::Int { reg, .. }
            | LoopHandle::Boxed { reg } => Some(reg),
            LoopHandle::ConstRef { slot: rslot, .. } | LoopHandle::SetRef { slot: rslot } => {
                let r = self.alloc_reg()?;
                self.emit(Instr::RefUnboxScalar { dst: r, src: rslot })?;
                Some(r)
            }
        }
    }

    pub(super) fn try_hoist_member_suffix_assigns(
        &mut self,
        suffix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<HoistedSuffix> {
        let non_empty_range = self
            .match_range_expr(domain, scope, false)
            .and_then(|(lo_e, hi_e, rs, _)| {
                let lo = self.try_eval_const(lo_e, &rs)?.as_int()?;
                let hi = self.try_eval_const(hi_e, &rs)?.as_int()?;
                Some(lo <= hi)
            })
            .unwrap_or(false);
        if !non_empty_range
            || suffix_ops
                .iter()
                .any(|op| matches!(op, crate::relation::compiled::DirectOp::Guard(_)))
        {
            return Some((Vec::new(), Vec::new()));
        }
        let mut hoisted = Vec::new();
        let mut rem = Vec::new();
        for (idx, op) in suffix_ops.iter().enumerate() {
            if let crate::relation::compiled::DirectOp::Assign {
                slot,
                rhs,
                reads_primed: false,
                ..
            } = op
            {
                let slot_u16 = u16::try_from(*slot).ok()?;
                let (val, _) = self.compile_expr(rhs, scope, false)?;
                let pinned = self.alloc_pinned_reg()?;
                self.emit(Instr::Move {
                    dst: pinned,
                    src: val,
                })?;
                hoisted.push((slot_u16, pinned));
            } else {
                rem.push(idx);
            }
        }
        Some((hoisted, rem))
    }

    pub(super) fn try_hoist_pure_assigns(
        &mut self,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<Vec<(u16, Reg)>> {
        if ops.is_empty()
            || !ops.iter().all(|op| {
                matches!(
                    op,
                    crate::relation::compiled::DirectOp::Assign {
                        reads_primed: false,
                        ..
                    }
                )
            })
        {
            return Some(Vec::new());
        }
        let mut hoisted = Vec::with_capacity(ops.len());
        for op in ops {
            let crate::relation::compiled::DirectOp::Assign { slot, rhs, .. } = op else {
                return Some(Vec::new());
            };
            let slot_u16 = u16::try_from(*slot).ok()?;
            let (val, _) = self.compile_expr(rhs, scope, false)?;
            let pinned = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: pinned,
                src: val,
            })?;
            hoisted.push((slot_u16, pinned));
        }
        Some(hoisted)
    }
}
