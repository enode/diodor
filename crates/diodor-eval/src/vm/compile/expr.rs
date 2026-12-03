//! Core expression dispatch, literals, state-slot reads, locals, lazy locals,
//! and pure subroutine call lowering for the Tier 2 VM compiler.

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::{Value, parse_integer_literal};

use crate::builtins::Builtin;
use crate::environment::{Binding, OperatorClosure, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Evaluator, ValueFrame};

use super::super::ir::Instr;
use super::super::value::{MAX_REFS, Reg};
use super::analysis::strip_group;
use super::{
    LocalVal, MAX_PURE_SUBS, PureOpStub, PureSubArg, PureSubKind, RegTy, UnorderedIterState,
    VmCompiler,
};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_expr(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(hit) = self.lookup_expr_cse(expr, primed) {
            return Some(hit);
        }
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = UnorderedIterState::Disabled;
        let res = self.compile_expr_inner(expr, scope, primed);
        self.unordered_set_iter = prev_unordered;
        res
    }

    fn compile_expr_inner(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::At => self.compile_literal_expr(expr),
            ExprKind::StateRead { name, slot } => {
                self.compile_state_read(name, *slot, scope, primed)
            }
            ExprKind::Identifier(name) => self.compile_ident(name, None, scope, primed),
            ExprKind::GlobalRead { name, slot } => {
                self.compile_ident(name, Some(*slot), scope, primed)
            }
            ExprKind::Prefix { operator, operand } => {
                self.compile_prefix(operator.kind, operand, scope, primed)
            }
            ExprKind::Postfix { operator, operand } => {
                if operator.kind != OperatorKind::Prime || primed || !self.allow_primed {
                    return None;
                }
                self.compile_expr(operand, scope, true)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.compile_binary(operator.kind, left, right, scope, primed),
            ExprKind::Junction { kind, items } => {
                self.compile_junction(*kind, items, scope, primed)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.compile_if(condition, then_branch, else_branch, scope, primed),
            ExprKind::Case { arms, other } => {
                self.compile_case(arms, other.as_deref(), scope, primed)
            }
            ExprKind::Let { definitions, body } => {
                self.compile_let(definitions, body, scope, primed)
            }
            ExprKind::Call { name, arguments } => {
                if let Some(val) = self.try_eval_const(expr, scope) {
                    return self.emit_const_value(&val);
                }
                self.compile_call(name.text, None, arguments, scope, primed)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                if let Some(val) = self.try_eval_const(expr, scope) {
                    return self.emit_const_value(&val);
                }
                self.compile_call(name.text, Some(*slot), arguments, scope, primed)
            }
            _ => self.compile_compound_expr(expr, scope, primed),
        }
    }

    fn compile_literal_expr(&mut self, expr: &'ast Expr<'src>) -> Option<(Reg, RegTy)> {
        match &expr.kind {
            ExprKind::Boolean(val) => {
                let dst = self.alloc_reg()?;
                self.emit(Instr::LoadBool { dst, val: *val })?;
                Some((dst, RegTy::Bool))
            }
            ExprKind::Int(imm) => {
                let dst = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst, imm: *imm })?;
                Some((dst, RegTy::Int))
            }
            ExprKind::Integer(tok) => {
                let imm = parse_integer_literal(tok).ok()?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst, imm })?;
                Some((dst, RegTy::Int))
            }
            ExprKind::String(s) => {
                let atom = self.atoms.intern_str(s);
                let dst = self.alloc_reg()?;
                self.emit(Instr::LoadAtom { dst, atom })?;
                Some((dst, RegTy::Atom))
            }
            ExprKind::ConstSlot { slot, .. } => {
                let val = self.env.const_slot(*slot)?;
                self.emit_const_value(val)
            }
            ExprKind::At => {
                if let Some(v) = self.at_val {
                    return Some(v);
                }
                let slot = self.at_ref?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::RefUnboxScalar { dst, src: slot })?;
                Some((dst, RegTy::Any))
            }
            _ => None,
        }
    }

    fn compile_state_read(
        &mut self,
        name: &'src str,
        slot: usize,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return self.compile_ident(name, None, scope, primed);
        }
        if !self.env.matches_state_read(name, slot) && self.env.variables.slot(name) != Some(slot) {
            return None;
        }
        self.emit_state_slot_load(slot, primed)
    }

    pub(in crate::vm) fn emit_state_slot_load(
        &mut self,
        slot: usize,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if primed && let Some(primed_map) = &self.enabled_primed {
            let reg = primed_map.iter().rev().find(|&&(s, _)| s == slot)?.1;
            return Some((reg, RegTy::Any));
        }
        let slot_u16 = u16::try_from(slot).ok()?;
        self.mark_read_slot(slot, primed);
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadSlotScalar {
            dst,
            slot: slot_u16,
            primed,
        })?;
        Some((dst, RegTy::Any))
    }

    fn compile_ident(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(local) = self.lookup_local(name) {
            return self.eval_local_val(local, primed);
        }
        if let Some(lk) = scope.lookup(name) {
            return self.compile_scope_lookup(lk, primed);
        }
        if let Some(var_slot) = self.env.variables.slot(name) {
            return self.emit_state_slot_load(var_slot, primed);
        }
        self.compile_global_nullary(name, slot, primed)
    }

    fn eval_local_val(
        &mut self,
        local: LocalVal<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match local {
            LocalVal::Reg(r, ty) => Some((r, ty)),
            LocalVal::Ref(slot) => {
                let dst = self.alloc_reg()?;
                self.emit(Instr::RefUnboxScalar { dst, src: slot })?;
                Some((dst, RegTy::Any))
            }
            LocalVal::Const(v) => self.emit_const_value(&v),
            LocalVal::Lazy {
                bit,
                reg,
                expr,
                scope,
                snap,
                stack,
                primed: def_primed,
            } => self.eval_lazy_local(
                (bit, reg),
                expr,
                &scope,
                &snap,
                &stack,
                (def_primed, primed),
            ),
            LocalVal::Memo {
                table,
                deps,
                expr,
                scope,
                snap,
                stack,
            } => self.eval_memo_local((table, primed), &deps, expr, &scope, &snap, &stack),
            LocalVal::Ast {
                expr,
                scope,
                snap,
                stack,
                primed: def_primed,
            } => {
                let saved = std::mem::replace(&mut self.locals, snap.to_vec());
                let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
                let res = self.compile_expr(expr, &scope, primed || def_primed);
                self.call_stack = saved_stack;
                self.locals = saved;
                res
            }
            LocalVal::Op { closure, snap } => {
                if closure.arity() != 0 {
                    return None;
                }
                let saved = std::mem::replace(&mut self.locals, snap.to_vec());
                let res = self.inline_closure(&closure, &[], &Scope::default(), primed);
                self.locals = saved;
                res
            }
        }
    }

    fn eval_lazy_local(
        &mut self,
        (bit, reg): (u8, Reg),
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        snap: &[(&'src str, LocalVal<'ast, 'src>)],
        stack: &[usize],
        (def_primed, primed): (bool, bool),
    ) -> Option<(Reg, RegTy)> {
        if primed && !def_primed {
            let saved = std::mem::replace(&mut self.locals, snap.to_vec());
            let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
            let res = self.compile_expr(expr, scope, true);
            self.call_stack = saved_stack;
            self.locals = saved;
            return res;
        }
        let jmp_pc = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let saved = std::mem::replace(&mut self.locals, snap.to_vec());
        let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
        let compiled = self.compile_expr(expr, scope, primed || def_primed);
        self.call_stack = saved_stack;
        self.locals = saved;
        let (val_reg, ty) = compiled?;
        if val_reg != reg {
            self.emit(Instr::Move {
                dst: reg,
                src: val_reg,
            })?;
        }
        self.emit(Instr::MarkLazyDone { bit })?;
        let after = self.cur_pc()?;
        self.patch_jump(jmp_pc, after)?;
        Some((reg, ty))
    }

    fn compile_scope_lookup(
        &mut self,
        lookup: Lookup<'_, 'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match lookup {
            Lookup::Binding(Binding::Value(val)) | Lookup::Constant(val) => {
                self.emit_const_value(val)
            }
            Lookup::Binding(Binding::Expression { expr, scope, .. }) => {
                self.compile_expr(expr, scope, primed)
            }
            Lookup::Operator(op) if op.arity() == 0 => {
                self.inline_closure(&op, &[], &Scope::default(), primed)
            }
            _ => None,
        }
    }

    fn compile_global_nullary(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let resolved_slot =
            slot.or_else(|| self.env.global_slot_by_name_entry(name).map(|(idx, _)| idx));
        if let Some(s) = resolved_slot
            && let Some(binding) = self.env.global_slot(name, s)
        {
            if let Some(val) = &binding.constant {
                return self.emit_const_value(val);
            }
            if binding.pure_state_independent
                && let Some(op) = &binding.operator
                && let Target::Definition { parameters, body } = op.target
                && parameters.len() == 0
                && let Some(val) = self.try_eval_const(body, &op.scope)
            {
                return self.emit_const_value(&val);
            }
            if binding.pure_state_op
                && (!primed || self.enabled_primed.is_none())
                && let Some(op) = &binding.operator
            {
                return self.compile_pure_state_op(s, op, primed);
            }
            if let Some(op) = &binding.operator {
                return self.inline_closure(op, &[], &Scope::default(), primed);
            }
        }
        if let Some(val) = self.env.constant(name) {
            return self.emit_const_value(val);
        }
        let op = self.env.operator(name)?;
        self.inline_closure(op, &[], &Scope::default(), primed)
    }

    fn compile_pure_state_op(
        &mut self,
        slot: usize,
        op: &OperatorClosure<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let idx = if let Some(pos) = self.pure_ops.iter().position(|stub| {
            stub.primed == primed
                && matches!(stub.kind, PureSubKind::ZeroArg { slot: s, .. } if s == slot)
        }) {
            pos
        } else {
            let Some(bit) = self.alloc_pure_lazy_bit() else {
                return self.inline_closure(op, &[], &Scope::default(), primed);
            };
            let reg = self.alloc_pinned_reg()?;
            let pos = self.pure_ops.len();
            self.pure_ops.push(PureOpStub {
                kind: PureSubKind::ZeroArg {
                    slot,
                    op: op.clone(),
                },
                primed,
                bit,
                reg,
                sub_pc: None,
                call_pcs: Vec::new(),
            });
            pos
        };
        self.emit_pure_stub_call(idx)
    }

    fn emit_pure_stub_call(&mut self, idx: usize) -> Option<(Reg, RegTy)> {
        let bit = self.pure_ops[idx].bit;
        let reg = self.pure_ops[idx].reg;
        let sub_pc = self.pure_ops[idx].sub_pc;
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let call_pc = self.emit(Instr::CallSub {
            target: sub_pc.unwrap_or(0),
        })?;
        if sub_pc.is_none() {
            self.pure_ops[idx].call_pcs.push(call_pc);
        }
        let after = self.cur_pc()?;
        self.patch_jump(skip, after)?;
        Some((reg, RegTy::Any))
    }

    pub(in crate::vm) fn try_compile_pure_call1(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        arg_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if primed || self.sub_depth > 0 || self.at_val.is_some() || self.at_ref.is_some() {
            return None;
        }
        let arg = self.match_pure_sub_arg(arg_expr, scope)?;
        let (op_key, op) = self.resolve_memoizable_call1(name, slot, &arg)?;
        if let Some(pos) = self.pure_ops.iter().position(|stub| {
            !stub.primed
                && matches!(
                    &stub.kind,
                    PureSubKind::Call1 { op_key: k, arg: a, .. }
                        if *k == op_key && a.same(&arg)
                )
        }) {
            return self.emit_pure_stub_call(pos);
        }
        if self.pure_ops.len() >= MAX_PURE_SUBS
            || self.next_reg.saturating_add(16) >= self.next_pinned
            || usize::from(self.max_ref) + 5 >= MAX_REFS
        {
            return None;
        }
        let op = op.clone();
        let bit = self.alloc_pure_lazy_bit()?;
        let reg = self.alloc_pinned_reg()?;
        let pos = self.pure_ops.len();
        self.pure_ops.push(PureOpStub {
            kind: PureSubKind::Call1 { op_key, op, arg },
            primed: false,
            bit,
            reg,
            sub_pc: None,
            call_pcs: Vec::new(),
        });
        self.emit_pure_stub_call(pos)
    }

    fn resolve_memoizable_call1(
        &self,
        name: &'src str,
        slot: Option<usize>,
        arg: &PureSubArg,
    ) -> Option<(usize, &OperatorClosure<'ast, 'src>)> {
        let (slot_idx, binding) = slot
            .and_then(|s| Some((s, self.env.global_slot(name, s)?)))
            .or_else(|| self.env.global_slot_by_name_entry(name))?;
        let op = binding.operator.as_ref()?;
        let arg_reads_state = matches!(arg, PureSubArg::Slot(_) | PureSubArg::SlotIndex { .. });
        if matches!(op.target, Target::Builtin(Builtin::Len)) {
            return arg_reads_state.then_some((usize::MAX, op));
        }
        if binding.is_pure
            && (arg_reads_state || !binding.pure_state_independent)
            && matches!(op.target, Target::Definition { parameters, .. } if parameters.len() == 1)
        {
            return Some((slot_idx, op));
        }
        None
    }

    fn match_pure_sub_arg(
        &self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<PureSubArg> {
        let (target, s, snap, p) = self.unwrap_ast_expr(arg, scope, false);
        if p {
            return None;
        }
        let stripped = strip_group(target);
        if let ExprKind::Index {
            target: base,
            arguments,
        } = &stripped.kind
            && let [idx_expr] = arguments.as_slice()
            && let Some(slot) = self.match_state_slot_in(base, &s, &snap)
            && let Some(key) = self.try_eval_const_with(idx_expr, &s, &snap)
        {
            return Some(PureSubArg::SlotIndex { slot, key });
        }
        if let Some(slot) = self.match_state_slot_in(stripped, &s, &snap) {
            return Some(PureSubArg::Slot(slot));
        }
        let val = self.try_eval_const_with(stripped, &s, &snap)?;
        Some(PureSubArg::Const(val))
    }

    fn match_state_slot_in(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        snap: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> Option<usize> {
        let s = strip_group(expr);
        let name = match &s.kind {
            ExprKind::StateRead { name, slot }
                if !snap.iter().any(|(k, _)| k == name)
                    && scope.lookup(name).is_none()
                    && self.env.variables.slot(name) == Some(*slot) =>
            {
                return Some(*slot);
            }
            ExprKind::Identifier(name) => *name,
            _ => return None,
        };
        if snap.iter().any(|(k, _)| *k == name) || scope.lookup(name).is_some() {
            return None;
        }
        self.env.variables.slot(name)
    }

    pub(in crate::vm) fn try_eval_const_with(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        snap: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> Option<Value> {
        let mut eval_scope = scope.clone();
        for (name, val) in snap {
            if let LocalVal::Const(v) = val {
                eval_scope = eval_scope.extend_one(name, Binding::Value(v.clone()));
            }
        }
        if !self.expr_is_pure_const(expr, &eval_scope, 0) {
            return None;
        }
        let empty = ValueFrame::new();
        let ctx = Context::new(self.env, &empty);
        let mut evaluator = Evaluator::new(self.native).with_work_limit(4096);
        let val = evaluator
            .run(ctx)
            .finite(expr, crate::View::default().in_scope(&eval_scope))
            .ok()?;
        evaluator.take_effects().is_empty().then_some(val)
    }
}
