//! Builtin calls, sequence operations, indexing, field projection, and literal
//! lowering for the Tier 2 register bytecode VM.

use std::rc::Rc;

use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, RecordField};
use diodor_values::{RecordLayout, Value};

use crate::builtins::Builtin;
use crate::environment::{Parameter, Scope, Target};

use super::super::compile::{ElemShape, LocalVal, RegTy, SeqLenSpec, VmCompiler, strip_group};
use super::super::ir::{Instr, IntBinOp};
use super::super::value::{Reg, UnivId};
use super::ResolvedFilter;

type SelectSeqPred<'ast, 'src> = (
    &'src str,
    &'ast Expr<'src>,
    Scope<'ast, 'src>,
    Vec<(&'src str, LocalVal<'ast, 'src>)>,
);

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_builtin_call(
        &mut self,
        builtin: Builtin,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match builtin {
            Builtin::Len if args.len() == 1 => self.compile_len(&args[0], scope, primed),
            Builtin::Head if args.len() == 1 => self.compile_head(&args[0], scope, primed),
            Builtin::Tail if args.len() == 1 => self.compile_tail(&args[0], scope, primed),
            Builtin::Append if args.len() == 2 => {
                self.compile_append(&args[0], &args[1], scope, primed)
            }
            Builtin::SubSeq if args.len() == 3 => {
                self.compile_subseq(&args[0], &args[1], &args[2], scope, primed)
            }
            Builtin::SelectSeq if args.len() == 2 => {
                self.compile_select_seq(&args[0], &args[1], scope, primed)
            }
            Builtin::Cardinality if args.len() == 1 => {
                self.compile_cardinality(&args[0], scope, primed)
            }
            Builtin::Boolean if args.is_empty() => {
                let bset = Value::set([Value::bool(false), Value::bool(true)]);
                let _: Option<(UnivId, u64)> = self.intern_universe(&bset);
                self.emit_const_value(&bset)
            }
            Builtin::TlcEval if args.len() == 1 => self.compile_expr(&args[0], scope, primed),
            Builtin::Binary(op) if args.len() == 2 => {
                self.compile_binary_direct(op, &args[0], &args[1], scope, primed)
            }
            Builtin::Negate if args.len() == 1 => {
                let (src, _) = self.compile_expr(&args[0], scope, primed)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::IntNeg { dst, src })?;
                Some((dst, RegTy::Int))
            }
            Builtin::Unary(op) if args.len() == 1 => {
                self.compile_prefix(op, &args[0], scope, primed)
            }
            _ => None,
        }
    }

    pub(in crate::vm) fn match_range_expr(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>, Scope<'ast, 'src>, bool)> {
        let (target, s, _snap, p) = self.unwrap_ast_expr(expr, scope, primed);
        let stripped = strip_group(target);
        match &stripped.kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Range
                && self.binary_op_is_builtin(OperatorKind::Range) =>
            {
                Some((left, right, s, p))
            }
            ExprKind::Call { name, arguments } if arguments.len() == 2 => {
                if self.lookup_local(name.text).is_some() || s.lookup(name.text).is_some() {
                    return None;
                }
                let op = self.env.operator(name.text)?;
                matches!(
                    op.target,
                    Target::Builtin(Builtin::Binary(OperatorKind::Range))
                )
                .then_some((&arguments[0], &arguments[1], s, p))
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 2 => {
                if self.lookup_local(name.text).is_some() || s.lookup(name.text).is_some() {
                    return None;
                }
                let op = self
                    .env
                    .global_slot(name.text, *slot)
                    .and_then(|b| b.operator.as_ref())
                    .or_else(|| self.env.operator(name.text))?;
                matches!(
                    op.target,
                    Target::Builtin(Builtin::Binary(OperatorKind::Range))
                )
                .then_some((&arguments[0], &arguments[1], s, p))
            }
            ExprKind::GlobalRead { name, slot }
                if self.lookup_local(name).is_none() && s.lookup(name).is_none() =>
            {
                let op = self
                    .env
                    .global_slot(name, *slot)
                    .and_then(|b| b.operator.as_ref())?;
                let Target::Definition { parameters, body } = op.target else {
                    return None;
                };
                if parameters.len() != 0 {
                    return None;
                }
                self.match_range_expr(body, &op.scope, p)
            }
            _ => None,
        }
    }

    pub(super) fn compile_len(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(folded) = self.try_fold_shape_len(arg, scope, primed) {
            return Some(folded);
        }
        if let Some(sub_len) = self.try_compile_subseq_len(arg, scope, primed) {
            return Some(sub_len);
        }
        if let Some(proj) = self.peel_single_field_record_proj(arg, scope, primed) {
            return Some(proj);
        }
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(arg, scope, primed) {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefLen { dst, src: rslot })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Int));
        }
        self.next_ref = saved_ref;
        let (target, _) = self.compile_expr(arg, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxLen { dst, target })?;
        Some((dst, RegTy::Int))
    }

    /// Lower `Len(SubSeq(s, lo, hi))` (including through a single-field record like `ArraySlice`)
    /// to `CheckSubSeqLenBounds(Len(s), lo, hi)` + `Max(0, hi - lo + 1)` with zero allocation.
    fn try_compile_subseq_len(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_code = self.code.len();
        let saved_reg = self.next_reg;
        let ref_mark = self.next_ref;
        let saved_iter = self.next_iter;
        let (unwrapped, s, snap, p) = self.unwrap_ast_expr(arg, scope, primed);
        let saved = std::mem::replace(&mut self.locals, snap.to_vec());
        let res = self.try_compile_subseq_len_inner(strip_group(unwrapped), &s, p);
        self.locals = saved;
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_reg;
            self.next_ref = ref_mark;
            self.next_iter = saved_iter;
        }
        res
    }

    fn try_compile_subseq_len_inner(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let ExprKind::Field { target, field } = &expr.kind {
            return self.try_compile_peeled_record_subseq_len(target, field.text, scope, primed);
        }
        let (name, slot, args) = match &expr.kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 3 => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } if arguments.len() == 3 => {
                (name.text, None, arguments.as_slice())
            }
            _ => return None,
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        if !matches!(op.target, Target::Builtin(Builtin::SubSeq)) {
            return None;
        }
        let (seq_len, _) = self.compile_len(&args[0], scope, primed)?;
        let (lo, _) = self.compile_expr(&args[1], scope, primed)?;
        let (hi, _) = self.compile_expr(&args[2], scope, primed)?;
        self.emit_subseq_len_math(seq_len, lo, hi)
    }

    fn emit_subseq_len_math(&mut self, seq_len: Reg, lo: Reg, hi: Reg) -> Option<(Reg, RegTy)> {
        self.emit(Instr::CheckSubSeqLenBounds {
            len: seq_len,
            lo,
            hi,
        })?;
        let diff = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst: diff,
            op: IntBinOp::Sub,
            lhs: hi,
            rhs: lo,
        })?;
        let one = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: one, imm: 1 })?;
        let span = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst: span,
            op: IntBinOp::Add,
            lhs: diff,
            rhs: one,
        })?;
        let zero = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: zero, imm: 0 })?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst,
            op: IntBinOp::Max,
            lhs: zero,
            rhs: span,
        })?;
        Some((dst, RegTy::Int))
    }

    fn try_compile_peeled_record_subseq_len(
        &mut self,
        target: &'ast Expr<'src>,
        field: &str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let stripped = strip_group(target);
        if let ExprKind::Record(fields) = &stripped.kind
            && let [only] = fields.as_slice()
            && only.name.text == field
        {
            return self.try_compile_subseq_len(&only.value, scope, primed);
        }
        let (name, slot, args) = match &stripped.kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot), &[][..]),
            ExprKind::Identifier(name) => (*name, None, &[][..]),
            _ => return None,
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        let body_addr = std::ptr::from_ref(body).addr();
        if parameters.len() != args.len()
            || self.call_stack.contains(&body_addr)
            || self.call_stack.len() >= 8
        {
            return None;
        }
        let bound = self.bind_ast_call_args(parameters, args, scope, primed)?;
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.try_compile_peeled_record_subseq_len(body, field, &op.scope, primed);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    fn bind_ast_call_args(
        &self,
        parameters: crate::environment::Parameters<'ast, 'src>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Vec<(&'src str, LocalVal<'ast, 'src>)>> {
        let snap = self.snapshot_locals();
        let stack = self.snapshot_stack();
        let mut bound = Vec::with_capacity(args.len());
        for (p, a) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = p else {
                return None;
            };
            bound.push((
                pname,
                LocalVal::Ast {
                    expr: a,
                    scope: scope.clone(),
                    snap: Rc::clone(&snap),
                    stack: Rc::clone(&stack),
                    primed,
                },
            ));
        }
        Some(bound)
    }

    fn try_fold_shape_len(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (unwrapped, s, snap, p) = self.unwrap_ast_expr(arg, scope, primed);
        let ExprKind::Field { target, field } = &strip_group(unwrapped).kind else {
            return None;
        };
        let saved = std::mem::replace(&mut self.locals, snap.to_vec());
        let (base_expr, _, base_snap, _) = self.unwrap_ast_expr(target, &s, p);
        self.locals = saved;
        let ExprKind::Identifier(name) = strip_group(base_expr).kind else {
            return None;
        };
        let slot =
            base_snap
                .iter()
                .rev()
                .find(|(k, _)| *k == name)
                .and_then(|(_, v)| match *v {
                    LocalVal::Ref(slot) => Some(slot),
                    _ => None,
                })?;
        let ElemShape::RecordSingleSeq {
            field: fid, len, ..
        } = self.lookup_ref_shape(slot)?
        else {
            return None;
        };
        if self.fields.get(usize::from(fid)).map(AsRef::as_ref) != Some(field.text) {
            return None;
        }
        match len {
            SeqLenSpec::Const(c) => {
                let dst = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst, imm: c })?;
                Some((dst, RegTy::Int))
            }
            SeqLenSpec::Reg(r) => Some((r, RegTy::Int)),
        }
    }

    fn peel_single_field_record_proj(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let ExprKind::Field { target, field } = &strip_group(arg).kind else {
            return None;
        };
        let inner = self.resolve_single_field_record(target, field.text, scope, primed)?;
        let (seq_reg, _) = inner;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst,
            target: seq_reg,
        })?;
        Some((dst, RegTy::Int))
    }

    fn compile_head(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(arg, scope, primed) {
            let hslot = self.alloc_ref()?;
            self.emit(Instr::RefHead {
                dst: hslot,
                src: rslot,
            })?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefUnboxScalar { dst, src: hslot })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Any));
        }
        self.next_ref = saved_ref;
        let (target, _) = self.compile_expr(arg, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxHead { dst, target })?;
        Some((dst, RegTy::Any))
    }

    fn compile_tail(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(arg, scope, primed) {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSeqTail { dst, src: rslot })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Boxed));
        }
        self.next_ref = saved_ref;
        let (src, _) = self.compile_expr(arg, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SeqTail { dst, src })?;
        Some((dst, RegTy::Boxed))
    }

    fn compile_append(
        &mut self,
        seq_expr: &'ast Expr<'src>,
        elem_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(seq_expr, scope, primed) {
            let (elem, _) = self.compile_expr(elem_expr, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSeqAppend {
                dst,
                seq: rslot,
                elem,
            })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Boxed));
        }
        self.next_ref = saved_ref;
        let (seq, _) = self.compile_expr(seq_expr, scope, primed)?;
        let (elem, _) = self.compile_expr(elem_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SeqAppend { dst, seq, elem })?;
        Some((dst, RegTy::Boxed))
    }

    fn compile_subseq(
        &mut self,
        seq_expr: &'ast Expr<'src>,
        lo_expr: &'ast Expr<'src>,
        hi_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(seq_expr, scope, primed) {
            let (lo, _) = self.compile_expr(lo_expr, scope, primed)?;
            let (hi, _) = self.compile_expr(hi_expr, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSeqSubSeq {
                dst,
                seq: rslot,
                lo,
                hi,
            })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Boxed));
        }
        self.next_ref = saved_ref;
        let (seq, _) = self.compile_expr(seq_expr, scope, primed)?;
        let (lo, _) = self.compile_expr(lo_expr, scope, primed)?;
        let (hi, _) = self.compile_expr(hi_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SeqSubSeq { dst, seq, lo, hi })?;
        Some((dst, RegTy::Boxed))
    }

    fn resolve_select_seq_pred(
        &self,
        pred_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<SelectSeqPred<'ast, 'src>> {
        let (name, slot) = match &strip_group(pred_expr).kind {
            ExprKind::Identifier(n) => (*n, None),
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot)),
            _ => return None,
        };
        let (closure, base_locals) =
            if let Some(LocalVal::Op { closure, snap }) = self.lookup_local(name) {
                (closure, snap.to_vec())
            } else if let Some(crate::operators::Lookup::Binding(
                crate::environment::Binding::Operator(closure),
            )) = scope.lookup(name)
            {
                (closure.clone(), Vec::new())
            } else if self.lookup_local(name).is_none() && scope.lookup(name).is_none() {
                (self.resolve_global_op(name, slot)?.clone(), Vec::new())
            } else {
                return None;
            };
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if parameters.len() != 1 {
            return None;
        }
        let Some(Parameter::Value(param_name)) = parameters.iter().next() else {
            return None;
        };
        Some((param_name, body, closure.scope, base_locals))
    }

    fn compile_select_seq(
        &mut self,
        seq_expr: &'ast Expr<'src>,
        pred_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (param_name, pred_body, pred_scope, pred_locals) =
            self.resolve_select_seq_pred(pred_expr, scope)?;
        let body_addr = std::ptr::from_ref(pred_body).addr();
        if self.call_stack.contains(&body_addr) || self.call_stack.len() >= 8 {
            return None;
        }
        let (seq_raw, _) = self.compile_expr(seq_expr, scope, primed)?;
        let seq_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: seq_reg,
            src: seq_raw,
        })?;
        let empty = Value::tuple(std::iter::empty::<Value>()).ok()?;
        let (empty_reg, _) = self.emit_const_value(&empty)?;
        let acc_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: acc_reg,
            src: empty_reg,
        })?;
        let len_reg = self.alloc_reg()?;
        let one_reg = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst: len_reg,
            target: seq_reg,
        })?;
        self.emit(Instr::LoadInt {
            dst: one_reg,
            imm: 1,
        })?;
        let iter = self.alloc_iter()?;
        let idx_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterIntInit {
            iter,
            lo: one_reg,
            hi: len_reg,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterIntNext {
            iter,
            dst: idx_reg,
            done: 0,
        })?;
        self.compile_select_seq_step(
            (seq_reg, acc_reg, idx_reg),
            (param_name, pred_body, &pred_scope, pred_locals),
            (body_addr, head_pc, primed),
        )?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some((acc_reg, RegTy::Boxed))
    }

    fn compile_select_seq_step(
        &mut self,
        (seq_reg, acc_reg, idx_reg): (Reg, Reg, Reg),
        (param_name, pred_body, pred_scope, mut pred_locals): (
            &'src str,
            &'ast Expr<'src>,
            &Scope<'ast, 'src>,
            Vec<(&'src str, LocalVal<'ast, 'src>)>,
        ),
        (body_addr, head_pc, primed): (usize, u16, bool),
    ) -> Option<()> {
        let mark = self.next_reg;
        let elem_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::BoxIndex {
            dst: elem_reg,
            target: seq_reg,
            key: idx_reg,
        })?;
        pred_locals.push((param_name, LocalVal::Reg(elem_reg, RegTy::Any)));
        self.loop_depth += 1;
        self.call_stack.push(body_addr);
        let saved_locals = std::mem::replace(&mut self.locals, pred_locals);
        let compiled = self.compile_expr(pred_body, pred_scope, primed);
        self.locals = saved_locals;
        self.call_stack.pop();
        self.loop_depth -= 1;
        let (cond_reg, _) = compiled?;
        let skip_jmp = self.emit(Instr::JumpIfFalse {
            cond: cond_reg,
            target: 0,
        })?;
        self.emit(Instr::SeqAppend {
            dst: acc_reg,
            seq: acc_reg,
            elem: elem_reg,
        })?;
        let after_append = self.cur_pc()?;
        self.patch_jump(skip_jmp, after_append)?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head_pc })?;
        Some(())
    }

    pub(in crate::vm) fn compile_concat(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (lhs, _) = self.compile_expr(left, scope, primed)?;
        let (rhs, _) = self.compile_expr(right, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SeqConcat { dst, lhs, rhs })?;
        Some((dst, RegTy::Boxed))
    }

    fn compile_cardinality(
        &mut self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(filter) = self.resolve_set_filter(arg, scope, primed) {
            return self.compile_fused_filter_card(&filter);
        }
        let arg_stripped = strip_group(arg);
        if let Some((src, ty)) = self.lookup_expr_cse(arg_stripped, primed) {
            let dst = self.alloc_reg()?;
            if matches!(ty, RegTy::Bitset(_)) {
                self.emit(Instr::BitsetCard { dst, src })?;
            } else {
                self.emit(Instr::SetCard { dst, src })?;
            }
            return Some((dst, RegTy::Int));
        }
        let pure_hit = match &arg_stripped.kind {
            ExprKind::Call { name, arguments } if arguments.len() == 1 => {
                self.try_compile_pure_call1(name.text, None, &arguments[0], scope, primed)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 1 => {
                self.try_compile_pure_call1(name.text, Some(*slot), &arguments[0], scope, primed)
            }
            _ => None,
        };
        if let Some((src, ty)) = pure_hit {
            let dst = self.alloc_reg()?;
            if matches!(ty, RegTy::Bitset(_)) {
                self.emit(Instr::BitsetCard { dst, src })?;
            } else {
                self.emit(Instr::SetCard { dst, src })?;
            }
            return Some((dst, RegTy::Int));
        }
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(arg, scope, primed) {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSetCard { dst, src: rslot })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Int));
        }
        self.next_ref = saved_ref;
        let (src, ty) = self.compile_expr(arg, scope, primed)?;
        let dst = self.alloc_reg()?;
        if matches!(ty, RegTy::Bitset(_)) {
            self.emit(Instr::BitsetCard { dst, src })?;
        } else {
            self.emit(Instr::SetCard { dst, src })?;
        }
        Some((dst, RegTy::Int))
    }

    fn compile_fused_filter_card(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        if let Some(res) = self.try_compile_distinct_field_card(filter) {
            return Some(res);
        }
        let saved_code = self.code.len();
        let saved_regs = self.next_reg;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let saved_iter = self.next_iter;
        if let Some(res) = self.try_compile_fused_chain_card(filter) {
            return Some(res);
        }
        self.code.truncate(saved_code);
        self.next_reg = saved_regs;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        self.next_iter = saved_iter;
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
        let saved_locals = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        let res = (|| {
            let (handle, head_pc, done_jmp) =
                self.emit_loop_open(filter.domain, &filter.scope, filter.primed)?;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            self.bind_loop_var(filter.var, &handle);
            let pred = self.compile_expr(filter.pred, &filter.scope, filter.primed);
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            let (cond, _) = pred?;
            let skip = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
            self.emit(Instr::IntBin {
                dst: count_reg,
                op: IntBinOp::Add,
                lhs: count_reg,
                rhs: one_reg,
            })?;
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip, next_pc)?;
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            Some((count_reg, RegTy::Int))
        })();
        self.locals = saved_locals;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn try_compile_fused_chain_card(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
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
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (_handle, head_pc, done_jmp) = self.open_fused_filter_chain(filter, 0)?;
        self.emit(Instr::IntBin {
            dst: count_reg,
            op: IntBinOp::Add,
            lhs: count_reg,
            rhs: one_reg,
        })?;
        self.emit(Instr::Jump { target: head_pc })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, after_pc)?;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        Some((count_reg, RegTy::Int))
    }

    fn try_compile_distinct_field_card(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        let (inner_dom, field_name) =
            super::quantifiers::match_exists_field_eq_var(filter.pred, filter.var)?;
        let saved_locals = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
        );
        let res = self.emit_distinct_field_card(filter, inner_dom, field_name);
        self.locals = saved_locals;
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
        }
        res
    }

    fn emit_distinct_field_card(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
        inner_dom: &'ast Expr<'src>,
        field_name: &'src str,
    ) -> Option<(Reg, RegTy)> {
        let dom_val = self.try_eval_const(filter.domain, &filter.scope)?;
        if dom_val.kind() != diodor_values::Kind::Set {
            return None;
        }
        let (univ, target_mask) = self.intern_universe(&dom_val)?;
        if target_mask == 0 {
            let dst = self.alloc_reg()?;
            self.emit(Instr::LoadInt { dst, imm: 0 })?;
            return Some((dst, RegTy::Int));
        }
        let seen = self.alloc_pinned_reg()?;
        let zero_id = self.intern_bitset(0)?;
        self.emit(Instr::LoadBitset {
            dst: seen,
            univ,
            id: zero_id,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp) =
            self.open_action_loop(inner_dom, &filter.scope, filter.primed)?;
        let mark = self.next_reg;
        let f_reg = self.emit_loop_field_unbox(&handle, field_name)?;
        self.emit(Instr::BitsetSetBit {
            dst: seen,
            set: seen,
            elem: f_reg,
            univ,
            clear: false,
        })?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head_pc })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, after_pc)?;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        let target_id = self.intern_bitset(target_mask)?;
        let target_reg = self.alloc_reg()?;
        self.emit(Instr::LoadBitset {
            dst: target_reg,
            univ,
            id: target_id,
        })?;
        let masked = self.alloc_reg()?;
        self.emit(Instr::BitsetBin {
            dst: masked,
            op: super::super::ir::BitsetBinOp::Inter,
            lhs: seen,
            rhs: target_reg,
        })?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BitsetCard { dst, src: masked })?;
        Some((dst, RegTy::Int))
    }

    pub(super) fn compile_index(
        &mut self,
        target: &'ast Expr<'src>,
        arguments: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if arguments.len() != 1 {
            return None;
        }
        if let Some((elem_e, elem_scope, elem_snap, elem_primed)) =
            self.try_project_tuple_elem(target, &arguments[0], scope, primed)
        {
            let saved = std::mem::replace(&mut self.locals, elem_snap.to_vec());
            let res = self.compile_expr(elem_e, &elem_scope, elem_primed);
            self.locals = saved;
            return res;
        }
        if let Some(beta) = self.try_beta_reduce_fn_index(target, &arguments[0], scope, primed) {
            return Some(beta);
        }
        let saved_ref = self.next_ref;
        if let Some(base) = self.try_compile_ref(target, scope, primed) {
            let (key, kty) = self.compile_expr(&arguments[0], scope, primed)?;
            let elem = self.alloc_ref()?;
            if kty == RegTy::Int {
                self.emit(Instr::BorrowTupleAt {
                    dst: elem,
                    base,
                    idx: key,
                })?;
            } else {
                self.emit(Instr::BorrowIndex {
                    dst: elem,
                    base,
                    key,
                })?;
            }
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefUnboxScalar { dst, src: elem })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Any));
        }
        self.next_ref = saved_ref;
        let (treg, _) = self.compile_expr(target, scope, primed)?;
        let (kreg, _) = self.compile_expr(&arguments[0], scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxIndex {
            dst,
            target: treg,
            key: kreg,
        })?;
        Some((dst, RegTy::Any))
    }

    /// Beta-reduce `([x \in D |-> body])[arg]` without materializing the function.
    fn try_beta_reduce_fn_index(
        &mut self,
        target: &'ast Expr<'src>,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (fn_expr, fn_scope, fn_snap, fn_primed) = self.unwrap_ast_expr(target, scope, primed);
        let ExprKind::Function { bounds, body } = &strip_group(fn_expr).kind else {
            return None;
        };
        let [bound] = bounds.as_slice() else {
            return None;
        };
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        let (arg_reg, arg_ty) = self.compile_expr(arg, scope, primed)?;
        let saved = std::mem::replace(&mut self.locals, fn_snap.to_vec());
        let res = (|| {
            let (in_dom, _) =
                self.compile_reg_in_domain((arg_reg, arg_ty), &bound.domain, &fn_scope, fn_primed)?;
            let ok_jmp = self.emit(Instr::JumpIfTrue {
                cond: in_dom,
                target: 0,
            })?;
            self.emit(Instr::Deopt)?;
            let ok_pc = self.cur_pc()?;
            self.patch_jump(ok_jmp, ok_pc)?;
            self.locals.push((var.text, LocalVal::Reg(arg_reg, arg_ty)));
            self.compile_expr(body, &fn_scope, fn_primed)
        })();
        self.locals = saved;
        res
    }

    pub(super) fn compile_field(
        &mut self,
        target: &'ast Expr<'src>,
        field: &str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(direct) = self.resolve_single_field_record(target, field, scope, primed) {
            return Some(direct);
        }
        let saved_ref = self.next_ref;
        if let Some(base) = self.try_compile_ref(target, scope, primed) {
            let fid = self.intern_field(field)?;
            let elem = self.alloc_ref()?;
            self.emit(Instr::BorrowField {
                dst: elem,
                base,
                field: fid,
            })?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefUnboxScalar { dst, src: elem })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Any));
        }
        self.next_ref = saved_ref;
        let (treg, _) = self.compile_expr(target, scope, primed)?;
        let fid = self.intern_field(field)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxField {
            dst,
            target: treg,
            field: fid,
        })?;
        Some((dst, RegTy::Any))
    }

    /// Eliminate intermediate single-field record allocations (`[elems |-> e].elems` -> `e`).
    pub(super) fn resolve_single_field_record(
        &mut self,
        target: &'ast Expr<'src>,
        field: &str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let stripped = strip_group(target);
        if let ExprKind::Record(fields) = &stripped.kind
            && let [only] = fields.as_slice()
            && only.name.text == field
        {
            return self.compile_expr(&only.value, scope, primed);
        }
        let (expr, s, snap, p) = self.unwrap_ast_expr(stripped, scope, primed);
        if let ExprKind::Record(fields) = &strip_group(expr).kind
            && let [only] = fields.as_slice()
            && only.name.text == field
        {
            let saved = std::mem::replace(&mut self.locals, snap.to_vec());
            let res = self.compile_expr(&only.value, &s, p);
            self.locals = saved;
            return res;
        }
        self.resolve_call_single_field_record(stripped, field, scope, primed)
    }

    fn resolve_call_single_field_record(
        &mut self,
        expr: &'ast Expr<'src>,
        field: &str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (name, slot, args) = match &expr.kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return None,
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        let ExprKind::Record(fields) = &strip_group(body).kind else {
            return None;
        };
        let [only] = fields.as_slice() else {
            return None;
        };
        if only.name.text != field || parameters.len() != args.len() {
            return None;
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) || self.call_stack.len() >= 8 {
            return None;
        }
        let snap = self.snapshot_locals();
        let stack = self.snapshot_stack();
        let mut bound = Vec::with_capacity(args.len());
        for (p, a) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = p else {
                return None;
            };
            bound.push((
                pname,
                LocalVal::Ast {
                    expr: a,
                    scope: scope.clone(),
                    snap: Rc::clone(&snap),
                    stack: Rc::clone(&stack),
                    primed,
                },
            ));
        }
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.compile_expr(&only.value, &op.scope, primed);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    pub(super) fn compile_tuple(
        &mut self,
        items: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if items.is_empty() {
            return self.emit_const_value(&Value::empty_tuple());
        }
        if let Some(val) = self.try_eval_const_items(items, scope, true) {
            return self.emit_const_value(&val);
        }
        if let [e0, e1] = items {
            let (a, _) = self.compile_expr(e0, scope, primed)?;
            let (b, _) = self.compile_expr(e1, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::MakeTuple2 { dst, a, b })?;
            return Some((dst, RegTy::Boxed));
        }
        let buf = self.alloc_vec_buf()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            for item in items {
                let (r, _) = self.compile_expr(item, scope, primed)?;
                self.emit(Instr::VecBufPush { buf, val: r })?;
            }
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishTuple { dst, buf })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        res
    }

    pub(super) fn compile_record(
        &mut self,
        fields: &'ast [RecordField<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(val) = self.try_eval_const_record(fields, scope) {
            return self.emit_const_value(&val);
        }
        let names: Vec<&str> = fields.iter().map(|f| f.name.text).collect();
        let layout = self.intern_record_layout(&names)?;
        let buf = self.alloc_vec_buf()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            for f in fields {
                let (r, _) = self.compile_expr(&f.value, scope, primed)?;
                self.emit(Instr::VecBufPush { buf, val: r })?;
            }
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishRecord { dst, buf, layout })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        res
    }

    pub(super) fn try_eval_const_record(
        &self,
        fields: &'ast [RecordField<'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<Value> {
        let mut names = Vec::with_capacity(fields.len());
        let mut vals = Vec::with_capacity(fields.len());
        for f in fields {
            names.push(f.name.text);
            vals.push(self.try_eval_const(&f.value, scope)?);
        }
        let layout = RecordLayout::new(names).ok()?;
        Some(Value::record_with_layout(&layout, vals))
    }

    pub(super) fn compile_set_literal(
        &mut self,
        items: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if items.is_empty() {
            return self.emit_const_value(&Value::empty_set());
        }
        if let Some(val) = self.try_eval_const_items(items, scope, false) {
            return self.emit_const_value(&val);
        }
        if let [single] = items {
            let (elem, _) = self.compile_expr(single, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::MakeSet1 { dst, elem })?;
            return Some((dst, RegTy::Boxed));
        }
        let buf = self.alloc_vec_buf()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            for item in items {
                let (r, _) = self.compile_expr(item, scope, primed)?;
                self.emit(Instr::VecBufPush { buf, val: r })?;
            }
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishSet { dst, buf })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        res
    }

    pub(super) fn try_eval_const_items(
        &self,
        items: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        is_tuple: bool,
    ) -> Option<Value> {
        let mut vals = Vec::with_capacity(items.len());
        for item in items {
            vals.push(self.try_eval_const(item, scope)?);
        }
        if is_tuple {
            Value::tuple(vals).ok()
        } else {
            Some(Value::set(vals))
        }
    }
}
