//! Fused stream loops, record-field bucketing, multi-AST loops, and set-filter resolution.

use std::rc::Rc;

use diodor_syntax::{Binder, Bound, Expr, ExprKind, OperatorKind};
use diodor_values::{Kind, Value};

use crate::environment::{Parameter, Scope, Target};

use super::super::super::compile::{LocalVal, VmCompiler, strip_group};
use super::super::super::ir::Instr;
use super::super::{LoopHandle, ResolvedFilter};
use super::guards::match_powerset_or_diff;

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn expr_is_streamable(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        let (target, s, _, _) = self.unwrap_ast_expr(expr, scope, false);
        match &strip_group(target).kind {
            ExprKind::SetFilter { .. } => true,
            ExprKind::SetMap { bounds, .. } => bounds.len() == 1,
            ExprKind::Let { body, .. } => self.expr_is_streamable(body, &s, depth + 1),
            ExprKind::Call { name, arguments } => {
                self.call_is_streamable(name.text, None, arguments.len(), &s, depth)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.call_is_streamable(name.text, Some(*slot), arguments.len(), &s, depth),
            _ => false,
        }
    }

    fn call_is_streamable(
        &self,
        name: &str,
        slot: Option<usize>,
        arity: usize,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return false;
        }
        let Some(op) = slot
            .and_then(|sl| self.env.global_slot(name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(name))
        else {
            return false;
        };
        matches!(
            op.target,
            Target::Definition { parameters, body }
                if parameters.len() == arity
                    && parameters.iter().all(|p| matches!(p, Parameter::Value(_)))
                    && self.expr_is_streamable(body, &op.scope, depth + 1)
        )
    }

    /// Open a stream over `domain` in exact `Enumeration::Bindings` order and
    /// multiplicity, fusing `SetMap`, `SetFilter`, `Let`, and stream-producing
    /// operator calls without materializing/sorting intermediate sets.
    pub(super) fn open_fused_stream(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (target, s, snap, p) = self.unwrap_ast_expr(domain, scope, primed);
        let saved = std::mem::replace(&mut self.locals, snap.to_vec());
        let res = self.open_fused_stream_unwrapped(strip_group(target), &s, p, depth);
        self.locals = saved;
        res
    }

    fn open_fused_stream_unwrapped(
        &mut self,
        target: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        if depth < 8 {
            match &target.kind {
                ExprKind::SetFilter { bound, predicate } => {
                    return self.open_fused_set_filter(bound, predicate, scope, primed, depth + 1);
                }
                ExprKind::SetMap { element, bounds } if bounds.len() == 1 => {
                    return self.open_fused_set_map(&bounds[0], element, scope, primed, depth + 1);
                }
                ExprKind::Let { definitions, body } if self.expr_is_streamable(body, scope, 0) => {
                    return self.open_fused_let(definitions, body, scope, primed, depth + 1);
                }
                ExprKind::Call { name, arguments }
                    if self.call_is_streamable(name.text, None, arguments.len(), scope, 0) =>
                {
                    return self.open_fused_call(
                        (name.text, None),
                        arguments,
                        scope,
                        primed,
                        depth + 1,
                    );
                }
                ExprKind::GlobalCall {
                    name,
                    slot,
                    arguments,
                } if self.call_is_streamable(name.text, Some(*slot), arguments.len(), scope, 0) => {
                    return self.open_fused_call(
                        (name.text, Some(*slot)),
                        arguments,
                        scope,
                        primed,
                        depth + 1,
                    );
                }
                _ => {}
            }
        }
        if self.try_materialize_const_domain(target, scope).is_some()
            || self.expr_is_finite_order_safe(target, 0)
        {
            return self.emit_loop_open(target, scope, primed);
        }
        None
    }

    fn open_fused_set_filter(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (handle, head_pc, done_jmp) =
            self.open_fused_stream(&bound.domain, scope, primed, depth)?;
        let mark = self.next_reg;
        let ref_mark = self.next_ref;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let pred_res = self
            .bind_loop_binder(&bound.binder, &handle)
            .and_then(|()| self.compile_expr(predicate, scope, primed));
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        let (pr, _) = pred_res?;
        let _: u16 = self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: head_pc,
        })?;
        self.reclaim_temps(mark);
        Some((handle, head_pc, done_jmp))
    }

    fn open_fused_set_map(
        &mut self,
        bound: &'ast Bound<'src>,
        element: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (handle, head_pc, done_jmp) =
            self.open_fused_stream(&bound.domain, scope, primed, depth)?;
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let ref_mark = self.next_ref;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let elem_res = self
            .bind_loop_binder(&bound.binder, &handle)
            .and_then(|()| self.compile_expr(element, scope, primed));
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        let (er, _) = elem_res?;
        self.emit(Instr::Move { dst, src: er })?;
        self.reclaim_temps(mark);
        Some((LoopHandle::Boxed { reg: dst }, head_pc, done_jmp))
    }

    fn open_fused_let(
        &mut self,
        definitions: &'ast [diodor_syntax::LocalDefinition<'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let local_len = self.locals.len();
        let res = self
            .bind_stream_let_defs(definitions, scope, primed)
            .and_then(|()| self.open_fused_stream(body, scope, primed, depth));
        self.locals.truncate(local_len);
        res
    }

    fn open_fused_call(
        &mut self,
        (name, slot): (&'src str, Option<usize>),
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let op = slot
            .and_then(|sl| self.env.global_slot(name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?
            .clone();
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        let snap = self.snapshot_locals();
        let mut bound_args = Vec::with_capacity(args.len());
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            bound_args.push((pname, self.prepare_call_arg(arg, scope, &snap, primed)?));
        }
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, bound_args);
        let res = self.open_fused_stream(body, &op.scope, primed, depth);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    fn is_range_builtin_call(&self, name: &str, slot: Option<usize>) -> bool {
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name));
        op.is_some_and(|c| {
            matches!(
                c.target,
                Target::Builtin(crate::Builtin::Binary(OperatorKind::Range))
            )
        })
    }

    /// True when `expr` is guaranteed to evaluate to a finite `Value::Set` (or
    /// interval / `DOMAIN seq`) so `emit_loop_open` matches `SetCursor(Bindings)`.
    fn expr_is_finite_order_safe(&self, expr: &'ast Expr<'src>, depth: usize) -> bool {
        if depth > 6 {
            return false;
        }
        match &strip_group(expr).kind {
            ExprKind::StateRead { .. }
            | ExprKind::ConstSlot { .. }
            | ExprKind::Set(_)
            | ExprKind::Index { .. }
            | ExprKind::Field { .. } => true,
            ExprKind::Prefix { operator, .. } => {
                matches!(operator.kind, OperatorKind::Domain | OperatorKind::BigUnion)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => match operator.kind {
                OperatorKind::Range => true,
                OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference => {
                    self.expr_is_finite_order_safe(left, depth + 1)
                        && self.expr_is_finite_order_safe(right, depth + 1)
                }
                _ => false,
            },
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                if let Some(loc) = self.lookup_local(name) {
                    return match loc {
                        LocalVal::Reg(..) | LocalVal::Ref(_) | LocalVal::Const(_) => true,
                        LocalVal::Lazy { expr: inner, .. } => {
                            self.expr_is_finite_order_safe(inner, depth + 1)
                        }
                        _ => false,
                    };
                }
                self.env.variables.slot(name).is_some() || self.env.constant(name).is_some()
            }
            ExprKind::Call { name, arguments } if arguments.len() == 2 => {
                self.is_range_builtin_call(name.text, None)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 2 => self.is_range_builtin_call(name.text, Some(*slot)),
            _ => false,
        }
    }

    pub(super) fn hoist_multi_loop_guards(
        &mut self,
        rest: &[(&'src str, &'ast Expr<'src>)],
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        head_pc: u16,
        scope: &Scope<'ast, 'src>,
    ) -> Option<usize> {
        if !rest.iter().all(|(_, d)| {
            self.try_materialize_const_domain(d, scope)
                .is_some_and(|v| !v.is_empty())
        }) {
            return Some(0);
        }
        let inner_names: Vec<&str> = rest.iter().map(|(n, _)| *n).collect();
        let saved_fail = self.fail_target.replace(head_pc);
        let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
        let mark = self.next_reg;
        let mut hoisted = 0_usize;
        let mut ok = true;
        while let Some(crate::relation::compiled::DirectOp::Guard(g)) = body_ops.get(hoisted) {
            if !crate::relation::compiled::expr_avoids_names(g.expr, &inner_names) {
                break;
            }
            let res = self.compile_direct_ops(&body_ops[hoisted..=hoisted], scope);
            self.reclaim_temps(mark);
            if res.is_none() {
                ok = false;
                break;
            }
            hoisted += 1;
        }
        self.fail_target = saved_fail;
        self.iter_emits = saved_emitted;
        ok.then_some(hoisted)
    }

    fn domain_is_pure_total_nonempty(
        &self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        if self
            .try_materialize_const_domain(domain, scope)
            .is_some_and(|v| !v.is_empty())
        {
            return true;
        }
        let Some((operand, excl_expr)) = match_powerset_or_diff(domain) else {
            return false;
        };
        let Some(op_const) = self.try_eval_const(operand, scope) else {
            return false;
        };
        if op_const.kind() != Kind::Set {
            return false;
        }
        let Some(excl) = excl_expr else {
            return true;
        };
        let Some(ex_v) = self.try_eval_const(excl, scope) else {
            return false;
        };
        op_const.same_representation(&ex_v)
            && op_const.explicit_set_raw().is_some_and(|r| !r.is_empty())
    }

    pub(super) fn hoist_pre_loop_guards(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<usize> {
        if self.fail_target.is_none() && self.loop_depth > 0 {
            return Some(0);
        }
        if !flat
            .iter()
            .all(|(_, d)| self.domain_is_pure_total_nonempty(d, dom_scope))
        {
            return Some(0);
        }
        let bound_names: Vec<&str> = flat.iter().map(|(n, _)| *n).collect();
        let mark = self.next_reg;
        let mut hoisted = 0_usize;
        while let Some(crate::relation::compiled::DirectOp::Guard(g)) = body_ops.get(hoisted) {
            if !crate::relation::compiled::expr_avoids_names(g.expr, &bound_names) {
                break;
            }
            self.compile_direct_ops(&body_ops[hoisted..=hoisted], body_scope)?;
            self.reclaim_temps(mark);
            hoisted += 1;
        }
        Some(hoisted)
    }

    fn expr_is_pure_total_key(&self, expr: &'ast Expr<'src>, scope: &Scope<'ast, 'src>) -> bool {
        if self.try_eval_const(expr, scope).is_some() {
            return true;
        }
        match &strip_group(expr).kind {
            ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Boolean(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. } => true,
            ExprKind::Identifier(name) => matches!(
                self.lookup_local(name),
                Some(LocalVal::Reg(..) | LocalVal::Ref(_) | LocalVal::Const(_))
            ),
            _ => false,
        }
    }

    pub(super) fn try_open_record_field_bucket_loop(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        rest: &[(&'src str, &'ast Expr<'src>)],
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        if !rest.iter().all(|(_, d)| {
            self.try_materialize_const_domain(d, dom_scope)
                .is_some_and(|v| !v.is_empty())
        }) {
            return None;
        }
        let crate::relation::compiled::DirectOp::Guard(g) = body_ops.first()? else {
            return None;
        };
        let (field_name, key_expr) = super::super::quantifiers::match_record_field_eq(g.expr, var)?;
        let rest_names: Vec<&str> = rest.iter().map(|(n, _)| *n).collect();
        if !rest_names.is_empty()
            && !crate::relation::compiled::expr_avoids_names(key_expr, &rest_names)
        {
            return None;
        }
        if !self.expr_is_pure_total_key(key_expr, body_scope) {
            return None;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
        );
        let res =
            self.emit_record_field_bucket_open(domain, field_name, key_expr, dom_scope, body_scope);
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.next_set_iter = saved.3;
        }
        res.map(|(h, hp, dj)| (h, hp, dj, 1))
    }

    fn emit_record_field_bucket_open(
        &mut self,
        domain: &'ast Expr<'src>,
        field_name: &'src str,
        key_expr: &'ast Expr<'src>,
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        if let Some(inner) = self.resolve_set_filter(domain, dom_scope, false) {
            let (f1_name, e1_expr) =
                super::super::quantifiers::match_record_field_eq(inner.pred, inner.var)?;
            if f1_name == field_name {
                return None;
            }
            let elem_slot = self.alloc_ref()?;
            let temp_ref_mark = self.next_ref;
            let mark = self.next_reg;
            let (set_ref, key1_reg) = self.compile_two_field_base(&inner, e1_expr)?;
            let (key2_reg, _) = self.compile_expr(key_expr, body_scope, false)?;
            let f1 = self.intern_field(f1_name)?;
            let f2 = self.intern_field(field_name)?;
            let pair = self.intern_field_pair(f1, f2)?;
            let set_iter = self.alloc_set_iter()?;
            self.emit(Instr::IterSetField2Init {
                iter: set_iter,
                set: set_ref,
                pair,
                key1: key1_reg,
                key2: key2_reg,
                unordered: false,
            })?;
            self.reclaim_temps(mark);
            self.next_ref = temp_ref_mark;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterSetNextRef {
                iter: set_iter,
                dst: elem_slot,
                done: 0,
            })?;
            return Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp));
        }
        let elem_slot = self.alloc_ref()?;
        let temp_ref_mark = self.next_ref;
        let mark = self.next_reg;
        let set_ref = self.try_compile_ref(domain, dom_scope, false)?;
        let (key_reg, _) = self.compile_expr(key_expr, body_scope, false)?;
        let field = self.intern_field(field_name)?;
        let set_iter = self.alloc_set_iter()?;
        self.emit(Instr::IterSetFieldInit {
            iter: set_iter,
            set: set_ref,
            field,
            key: key_reg,
            unordered: false,
        })?;
        self.reclaim_temps(mark);
        self.next_ref = temp_ref_mark;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterSetNextRef {
            iter: set_iter,
            dst: elem_slot,
            done: 0,
        })?;
        Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp))
    }

    pub(super) fn open_multi_ast_loop(
        &mut self,
        (var, domain): (&'src str, &'ast Expr<'src>),
        rest: &[(&'src str, &'ast Expr<'src>)],
        rem_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        if rest.is_empty() {
            self.try_open_filtered_bitset_powerset(var, domain, rem_ops, scope, scope)
                .or_else(|| self.try_open_filtered_dyn_powerset(var, domain, rem_ops, scope, scope))
                .or_else(|| {
                    self.try_open_record_field_bucket_loop(var, domain, rem_ops, rest, scope, scope)
                })
                .or_else(|| {
                    let (h, hp, dj) = self.open_action_loop(domain, scope, false)?;
                    Some((h, hp, dj, 0))
                })
        } else {
            self.try_open_record_field_bucket_loop(var, domain, rem_ops, rest, scope, scope)
                .or_else(|| {
                    let (h, hp, dj) = self.open_action_loop(domain, scope, false)?;
                    Some((h, hp, dj, 0))
                })
        }
    }

    pub(super) fn compile_multi_ast_loops(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        member_assign: Option<(usize, &'ast Expr<'src>)>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let [(var, domain), rest @ ..] = flat else {
            return None;
        };
        let hoisted_pre = self.hoist_pre_loop_guards(flat, body_ops, scope, scope)?;
        let rem_ops = &body_ops[hoisted_pre..];
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp, open_skip) =
            self.open_multi_ast_loop((var, domain), rest, rem_ops, scope)?;
        let rem_ops = &rem_ops[open_skip..];
        if rest.is_empty() {
            let res = self.compile_single_multi_loop(
                var,
                (&handle, head_pc, done_jmp),
                rem_ops,
                member_assign,
                scope,
            );
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            return res;
        }
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let loop_var_len = self.loop_vars.len();
        self.bind_loop_var(var, &handle);
        self.push_loop_var(var, &handle);
        let inner = self
            .hoist_multi_loop_guards(rest, rem_ops, head_pc, scope)
            .and_then(|hoisted| {
                self.compile_multi_ast_loops(rest, &rem_ops[hoisted..], member_assign, scope)
            })
            .and_then(|()| self.emit(Instr::Jump { target: head_pc }));
        self.loop_vars.truncate(loop_var_len);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        inner?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some(())
    }

    /// Resolve `expr` to a syntactic `SetFilter { x \in D : P(x) }`, peeking through
    /// `LET` aliases and pure non-recursive operator definitions (`Quorum(i)`, `Agree`, `p2aMessages`).
    pub(in super::super) fn resolve_set_filter(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<ResolvedFilter<'ast, 'src>> {
        let (target, s, snap, p) = self.unwrap_ast_expr(expr, scope, primed);
        let stripped = strip_group(target);
        if let ExprKind::SetFilter { bound, predicate } = &stripped.kind
            && let Binder::Names(names) = &bound.binder
            && let [var] = names.as_slice()
        {
            return Some(ResolvedFilter {
                var: var.text,
                domain: &bound.domain,
                pred: predicate,
                scope: s,
                snap,
                primed: p,
            });
        }
        let (op_name, slot, args) = match &stripped.kind {
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot), &[][..]),
            ExprKind::Identifier(name) => (*name, None, &[][..]),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return None,
        };
        if self.lookup_local(op_name).is_some() || s.lookup(op_name).is_some() {
            return None;
        }
        self.resolve_op_set_filter((op_name, slot), args, &s, &snap, p)
    }

    fn resolve_op_set_filter(
        &self,
        (op_name, slot): (&'src str, Option<usize>),
        args: &'ast [Expr<'src>],
        s: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        p: bool,
    ) -> Option<ResolvedFilter<'ast, 'src>> {
        let op = slot
            .and_then(|sl| self.env.global_slot(op_name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(op_name))?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        let ExprKind::SetFilter { bound, predicate } = &strip_group(body).kind else {
            return None;
        };
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        if parameters.len() != args.len() {
            return None;
        }
        let stack = self.snapshot_stack();
        let mut bound_locals = Vec::with_capacity(args.len());
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            let val = if let Some(c) = self.try_const_arg_in_snap(arg, s, snap) {
                LocalVal::Const(c)
            } else {
                LocalVal::Ast {
                    expr: arg,
                    scope: s.clone(),
                    snap: Rc::clone(snap),
                    stack: Rc::clone(&stack),
                    primed: p,
                }
            };
            bound_locals.push((pname, val));
        }
        Some(ResolvedFilter {
            var: var.text,
            domain: &bound.domain,
            pred: predicate,
            scope: op.scope.clone(),
            snap: Rc::from(bound_locals),
            primed: p,
        })
    }

    fn try_const_arg_in_snap(
        &self,
        arg: &Expr<'src>,
        s: &Scope<'ast, 'src>,
        snap: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> Option<Value> {
        match &strip_group(arg).kind {
            ExprKind::ConstSlot { slot, .. } => self.env.const_slot(*slot).cloned(),
            ExprKind::Int(n) => Some(Value::int(*n)),
            ExprKind::Boolean(b) => Some(Value::bool(*b)),
            ExprKind::String(st) => Some(Value::string(st.as_ref())),
            ExprKind::Identifier(name) => {
                if let Some((_, loc)) = snap.iter().rev().find(|(k, _)| k == name) {
                    return match loc {
                        LocalVal::Const(v) => Some(v.clone()),
                        _ => None,
                    };
                }
                if let Some(binding) = s.lookup(name) {
                    return match binding {
                        crate::Lookup::Binding(crate::Binding::Value(v))
                        | crate::Lookup::Constant(v) => Some(v.clone()),
                        _ => None,
                    };
                }
                self.env.constant(name).cloned()
            }
            ExprKind::GlobalRead { name, slot }
                if !snap.iter().any(|(k, _)| k == name) && s.lookup(name).is_none() =>
            {
                self.env
                    .global_slot(name, *slot)
                    .and_then(|g| g.constant.clone())
            }
            _ => None,
        }
    }
}
