//! Existential counting and multi-bound loop lowering.

use std::rc::Rc;

use diodor_syntax::{Binder, Bound, Expr, ExprKind, QuantifierBindings, QuantifierKind};
use diodor_values::Value;

use crate::environment::{OperatorClosure, Parameter, Scope, Target};
use crate::operators::Lookup;

use super::super::super::MultiBounds;
use super::super::super::compile::{LocalVal, MAX_INLINE_DEPTH, VmCompiler};
use super::super::super::ir::{CmpOp, Instr, IntBinOp};
use super::super::super::value::Reg;
use super::super::LoopHandle;

type ResolvedCountCall<'ast, 'src> = (
    OperatorClosure<'ast, 'src>,
    Option<Rc<[(&'src str, LocalVal<'ast, 'src>)]>>,
    &'ast [Expr<'src>],
);

enum ExistsCountBound<'ast, 'src> {
    Expr(&'src str, &'ast Expr<'src>),
    Const(&'src str, Vec<Value>),
}

fn strip_group<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_witness_count(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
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
        let stripped = strip_group(expr);
        let is_quant = matches!(
            &stripped.kind,
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(_),
                ..
            }
        );
        if !is_quant && self.resolve_exists_count_call(stripped, scope).is_none() {
            return None;
        }
        self.emit_exists_count_body(expr, scope, count_reg, one_reg, 0)?;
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
        Some(())
    }

    pub(in crate::vm) fn compile_exists_count(
        &mut self,
        binder: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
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
        self.emit_exists_count_loop(binder, domain, predicate, scope, (count_reg, one_reg), 0)?;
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
        Some(())
    }

    pub(super) fn emit_exists_count_loop(
        &mut self,
        binder: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        (count_reg, one_reg): (Reg, Reg),
        depth: usize,
    ) -> Option<()> {
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp) = self.open_action_loop(domain, scope, false)?;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(binder, &handle);
        let res = self.emit_exists_count_body(body, scope, count_reg, one_reg, depth + 1);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res?;
        self.emit(Instr::Jump { target: head_pc })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, after_pc)?;
        Some(())
    }

    fn emit_exists_count_body(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        count_reg: Reg,
        one_reg: Reg,
        depth: usize,
    ) -> Option<()> {
        if depth > 10 {
            return None;
        }
        let stripped = strip_group(expr);
        if let ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } = &stripped.kind
        {
            let mut flat = Vec::new();
            for bound in bounds {
                let Binder::Names(names) = &bound.binder else {
                    return None;
                };
                for name in names {
                    flat.push((name.text, &bound.domain));
                }
            }
            if self
                .try_emit_exists_count_quorum_cover(&flat, body, scope, count_reg)
                .is_some()
            {
                return Some(());
            }
            let resolved = self.resolve_exists_count_bounds(flat, scope)?;
            return self
                .emit_exists_count_flat_bounds(&resolved, body, scope, count_reg, one_reg, depth);
        }
        if let Some((closure, snap, args)) = self.resolve_exists_count_call(stripped, scope) {
            return self.emit_exists_count_call(
                &closure,
                snap.as_deref(),
                args,
                scope,
                (count_reg, one_reg),
                depth,
            );
        }
        let mark = self.next_reg;
        let (cond, _) = self.compile_expr(expr, scope, false)?;
        let skip = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
        self.emit(Instr::IntBin {
            dst: count_reg,
            op: IntBinOp::Add,
            lhs: count_reg,
            rhs: one_reg,
        })?;
        let next_pc = self.cur_pc()?;
        self.patch_jump(skip, next_pc)?;
        self.reclaim_temps(mark);
        Some(())
    }

    fn resolve_exists_count_bounds(
        &self,
        flat: Vec<(&'src str, &'ast Expr<'src>)>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Vec<ExistsCountBound<'ast, 'src>>> {
        if flat.len() < 2 {
            return Some(
                flat.into_iter()
                    .map(|(name, dom)| ExistsCountBound::Expr(name, dom))
                    .collect(),
            );
        }
        let mut pre = Vec::with_capacity(flat.len());
        for (name, dom) in flat {
            pre.push(ExistsCountBound::Const(
                name,
                self.try_materialize_const_domain(dom, scope)?,
            ));
        }
        Some(pre)
    }

    fn emit_exists_count_flat_bounds(
        &mut self,
        bounds: &[ExistsCountBound<'ast, 'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        count_reg: Reg,
        one_reg: Reg,
        depth: usize,
    ) -> Option<()> {
        let Some((first, rest)) = bounds.split_first() else {
            return self.emit_exists_count_body(body, scope, count_reg, one_reg, depth + 1);
        };
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (binder, handle, head_pc, done_jmp) = match first {
            ExistsCountBound::Expr(binder, domain) => {
                let (h, head, done) = self.open_action_loop(domain, scope, false)?;
                (*binder, h, head, done)
            }
            ExistsCountBound::Const(binder, vals) => {
                let (h, head, done) = if let Some((u, mask)) = self.try_vals_as_bitset(vals) {
                    self.open_const_bitset_loop(u, mask)?
                } else {
                    self.open_const_dom_loop(vals.clone())?
                };
                (*binder, h, head, done)
            }
        };
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(binder, &handle);
        let res = self.emit_exists_count_flat_bounds(rest, body, scope, count_reg, one_reg, depth);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res?;
        self.emit(Instr::Jump { target: head_pc })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, after_pc)?;
        Some(())
    }

    fn resolve_exists_count_call(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<ResolvedCountCall<'ast, 'src>> {
        let (name, slot, args) = match &expr.kind {
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            _ => return None,
        };
        let (closure, snap) = if let Some(LocalVal::Op { closure, snap }) = self.lookup_local(name)
        {
            (closure, Some(snap))
        } else if self.lookup_local(name).is_some() {
            return None;
        } else if let Some(Lookup::Operator(op)) = scope.lookup(name) {
            (op.into_owned(), None)
        } else if scope.lookup(name).is_some() {
            return None;
        } else {
            let op = slot
                .and_then(|s| self.env.global_slot(name, s))
                .and_then(|b| b.operator.as_ref())
                .or_else(|| self.env.operator(name))?;
            (op.clone(), None)
        };
        let Target::Definition { body, .. } = closure.target else {
            return None;
        };
        self.expr_head_reaches_exists(body, snap.as_deref(), &closure.scope, 0)
            .then_some((closure, snap, args))
    }

    fn expr_head_reaches_exists(
        &self,
        expr: &'ast Expr<'src>,
        snap: Option<&[(&'src str, LocalVal<'ast, 'src>)]>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth > 10 {
            return false;
        }
        let stripped = strip_group(expr);
        if matches!(
            &stripped.kind,
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(_),
                ..
            }
        ) {
            return true;
        }
        let (name, slot) = match &stripped.kind {
            ExprKind::Call { name, .. } => (name.text, None),
            ExprKind::GlobalCall { name, slot, .. } => (name.text, Some(*slot)),
            _ => return false,
        };
        if let Some(locals) = snap
            && let Some((_, local)) = locals.iter().rev().find(|(n, _)| *n == name)
        {
            let LocalVal::Op {
                closure,
                snap: next_snap,
            } = local
            else {
                return false;
            };
            let Target::Definition { body, .. } = closure.target else {
                return false;
            };
            return self.expr_head_reaches_exists(
                body,
                Some(next_snap.as_ref()),
                &closure.scope,
                depth + 1,
            );
        }
        let op = match scope.lookup(name) {
            Some(Lookup::Operator(op)) => op,
            Some(_) => return false,
            None => {
                let Some(op) = slot
                    .and_then(|s| self.env.global_slot(name, s))
                    .and_then(|b| b.operator.as_ref())
                    .or_else(|| self.env.operator(name))
                else {
                    return false;
                };
                std::borrow::Cow::Borrowed(op)
            }
        };
        let Target::Definition { body, .. } = op.target else {
            return false;
        };
        self.expr_head_reaches_exists(body, None, &op.scope, depth + 1)
    }

    fn emit_exists_count_call(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        snap: Option<&[(&'src str, LocalVal<'ast, 'src>)]>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        (count_reg, one_reg): (Reg, Reg),
        depth: usize,
    ) -> Option<()> {
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if self.inline_depth >= MAX_INLINE_DEPTH || parameters.len() != args.len() {
            return None;
        }
        let caller_snap = self.snapshot_locals();
        let mut next_locals = snap.map_or_else(Vec::new, ToOwned::to_owned);
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            let v = self.prepare_call_arg(arg, scope, &caller_snap, false)?;
            next_locals.push((pname, v));
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) || self.call_stack.len() >= MAX_INLINE_DEPTH {
            return None;
        }
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let saved = std::mem::replace(&mut self.locals, next_locals);
        let res = self.emit_exists_count_body(body, &closure.scope, count_reg, one_reg, depth + 1);
        self.locals = saved;
        self.inline_depth -= 1;
        self.call_stack.pop();
        res
    }

    pub(in crate::vm) fn compile_multi_bounds(
        &mut self,
        bounds: MultiBounds<'_, 'ast, 'src>,
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        match bounds {
            MultiBounds::Static {
                var,
                values,
                body_global,
            } => {
                let body_scope = if body_global {
                    Scope::default()
                } else {
                    scope.clone()
                };
                if self
                    .try_compile_static_multi_fast(
                        var,
                        values,
                        body_ops,
                        member_assign,
                        &body_scope,
                    )
                    .is_some()
                {
                    return Some(());
                }
                let shape = self.infer_domain_shape(values);
                let (handle, head_pc, done_jmp) =
                    if let Some((u, mask)) = self.try_vals_as_bitset(values) {
                        self.open_const_bitset_loop(u, mask)?
                    } else {
                        self.open_const_dom_loop(values.to_vec())?
                    };
                if let (Some(sh), LoopHandle::ConstRef { slot, .. }) = (shape, &handle) {
                    self.ref_shapes.push((*slot, sh));
                }
                self.compile_single_multi_loop(
                    var,
                    (&handle, head_pc, done_jmp),
                    body_ops,
                    member_assign,
                    &body_scope,
                )
            }
            MultiBounds::Dynamic {
                var,
                domain,
                body_global,
            } => self.compile_multi_dynamic_bound(
                var,
                domain,
                body_global,
                body_ops,
                member_assign,
                scope,
            ),
            MultiBounds::Ast(ast_bounds) => {
                self.compile_multi_ast_entry(ast_bounds, body_ops, member_assign, scope)
            }
        }
    }

    pub(super) fn compile_multi_dynamic_bound(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body_global: bool,
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let body_scope = if body_global {
            Scope::default()
        } else {
            scope.clone()
        };
        let hoisted = self.hoist_pre_loop_guards(&[(var, domain)], body_ops, scope, &body_scope)?;
        let rem_ops = &body_ops[hoisted..];
        let (handle, head_pc, done_jmp, skip) = self
            .try_open_filtered_bitset_powerset(var, domain, rem_ops, scope, &body_scope)
            .or_else(|| {
                self.try_open_filtered_dyn_powerset(var, domain, rem_ops, scope, &body_scope)
            })
            .or_else(|| {
                self.try_open_record_field_bucket_loop(
                    var,
                    domain,
                    rem_ops,
                    &[],
                    scope,
                    &body_scope,
                )
            })
            .or_else(|| {
                let (h, hp, dj) = self.open_action_loop(domain, scope, false)?;
                Some((h, hp, dj, 0))
            })?;
        self.compile_single_multi_loop(
            var,
            (&handle, head_pc, done_jmp),
            &rem_ops[skip..],
            member_assign,
            &body_scope,
        )
    }

    fn compile_multi_ast_entry(
        &mut self,
        ast_bounds: &'ast [Bound<'src>],
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let mut flat: Vec<(&'src str, &'ast Expr<'src>)> = Vec::new();
        for b in ast_bounds {
            let Binder::Names(names) = &b.binder else {
                return None;
            };
            for n in names {
                flat.push((n.text, &b.domain));
            }
        }
        if flat.is_empty() {
            return None;
        }
        if flat.len() > 1 {
            let mut dynamic_count = 0_usize;
            for &(_, d) in &flat {
                match self.try_materialize_const_domain(d, scope) {
                    Some(v) if v.is_empty() => return None,
                    Some(_) => {}
                    None => dynamic_count += 1,
                }
            }
            if dynamic_count > 1 {
                return None;
            }
            // TLC/ProductCursor binder lists advance the first binder fastest.
            flat.reverse();
        }
        self.compile_multi_ast_loops(&flat, body_ops, member_assign, scope)
    }

    pub(super) fn compile_single_multi_loop(
        &mut self,
        var: &'src str,
        (handle, head_pc, done_jmp): (&LoopHandle, u16, u16),
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let is_outer = self.loop_depth == 0 && self.locals.is_empty();
        let prev_outer = if is_outer {
            self.outer_loop_var.replace(var)
        } else {
            self.outer_loop_var
        };
        let prev_univ = if is_outer {
            let u = match *handle {
                LoopHandle::Bitset { univ, .. } => Some(univ),
                _ => None,
            };
            std::mem::replace(&mut self.outer_loop_univ, u)
        } else {
            self.outer_loop_univ
        };
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let loop_var_len = self.loop_vars.len();
        self.bind_loop_var(var, handle);
        self.push_loop_var(var, handle);
        let saved_fail = self.fail_target.replace(head_pc);
        let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
        let mut break_jmps = Vec::new();
        let compiled = if is_outer {
            self.compile_outer_loop_direct_ops(var, body_ops, body_scope, &mut break_jmps)
        } else {
            self.compile_direct_ops(body_ops, body_scope)
        }
        .and_then(|()| {
            if let Some((slot, domain)) = member_assign {
                self.compile_member_assign_yield(slot, domain, body_scope)
            } else {
                self.emit(Instr::YieldDelta).map(|_| ())
            }
        })
        .and_then(|()| self.emit(Instr::Jump { target: head_pc }));
        self.fail_target = saved_fail;
        self.iter_emits = saved_emitted;
        self.loop_vars.truncate(loop_var_len);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        if is_outer {
            self.outer_loop_var = prev_outer;
            self.outer_loop_univ = prev_univ;
        }
        compiled?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        for bj in break_jmps {
            self.patch_jump(bj, end_pc)?;
        }
        Some(())
    }

    pub(super) fn compile_outer_loop_direct_ops(
        &mut self,
        var: &'src str,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
        break_jmps: &mut Vec<u16>,
    ) -> Option<()> {
        let mark = self.next_reg;
        for op in ops {
            if self.iter_emits == 0
                && self.try_compile_leading_invariant_guard(var, op, scope, break_jmps)?
            {
                self.reclaim_temps(mark);
                continue;
            }
            if !self.try_compile_lazy_loop_op(var, op, scope)? {
                self.compile_one_direct_op(op, scope)?;
            }
            self.reclaim_temps(mark);
        }
        Some(())
    }

    pub(super) fn try_compile_leading_invariant_guard(
        &mut self,
        var: &'src str,
        op: &crate::relation::compiled::DirectOp<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        break_jmps: &mut Vec<u16>,
    ) -> Option<bool> {
        use crate::relation::compiled::{DirectOp, expr_avoids_names};
        match op {
            DirectOp::Guard(g)
                if expr_avoids_names(g.expr, &[var])
                    && !super::super::memo::expr_has_prime(g.expr, self.env)
                    && self.try_eval_const(g.expr, scope).is_none() =>
            {
                let Some(bit) = self.alloc_lazy_bit() else {
                    return Some(false);
                };
                let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
                let (cond, _) = self.compile_expr(g.expr, scope, false)?;
                break_jmps.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
                self.emit(Instr::MarkLazyDone { bit })?;
                let ready = self.cur_pc()?;
                self.patch_jump(skip, ready)?;
                Some(true)
            }
            DirectOp::Let(let_op) => self.try_compile_leading_invariant_let_guards(
                var,
                let_op.definitions,
                &let_op.ops,
                scope,
                break_jmps,
            ),
            _ => Some(false),
        }
    }

    pub(super) fn try_compile_leading_invariant_let_guards(
        &mut self,
        var: &'src str,
        definitions: &'ast [diodor_syntax::LocalDefinition<'src>],
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
        break_jmps: &mut Vec<u16>,
    ) -> Option<bool> {
        use crate::relation::compiled::{DirectOp, expr_avoids_names};
        let defs_ok = definitions.iter().all(|d| match &d.kind {
            diodor_syntax::LocalDefinitionKind::Operator {
                parameters, body, ..
            } if parameters.is_empty() => {
                expr_avoids_names(body, &[var])
                    && !super::super::memo::expr_has_prime(body, self.env)
            }
            _ => false,
        });
        let ops_ok = !ops.is_empty()
            && ops.iter().all(|o| {
                matches!(
                    o,
                    DirectOp::Guard(g)
                        if expr_avoids_names(g.expr, &[var])
                            && !super::super::memo::expr_has_prime(g.expr, self.env)
                )
            });
        if !defs_ok || !ops_ok {
            return Some(false);
        }
        let Some(bit) = self.alloc_lazy_bit() else {
            return Some(false);
        };
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let saved_len = self.locals.len();
        let res = (|| {
            self.bind_eager_let_defs(definitions, scope, false, false)?;
            for op in ops {
                let DirectOp::Guard(g) = op else {
                    return None;
                };
                let (cond, _) = self.compile_expr(g.expr, scope, false)?;
                break_jmps.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
            }
            Some(())
        })();
        self.locals.truncate(saved_len);
        res?;
        self.emit(Instr::MarkLazyDone { bit })?;
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
        Some(true)
    }
}
