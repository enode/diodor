//! Structural recognizer, zero-allocation equality lowering, loop-invariant
//! hoisting, and totality witness for 3-region sequence overlay expressions
//! (`WriteToFile`-style `[elems |-> [i \in 1..Max(flen, off+dlen) |-> CASE ...]]`).

use std::rc::Rc;

use diodor_syntax::{
    Binder, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
};
use diodor_values::{Value, parse_integer_literal};

use crate::builtins::Builtin;
use crate::environment::{Scope, Target};

use super::super::compile::{
    ElemScalarClass, ElemShape, LocalVal, RegTy, SeqLenSpec, VmCompiler, strip_group,
};
use super::super::ir::{CmpOp, Instr, IntBinOp};
use super::super::value::{FieldId, RefSlot, Reg};
use super::hoist::{CaptExpr, Dep0Plan, FlatConjunct, ProvenTy, rec_seq_shape, scalar_shape};
use super::loops::classify_scalar_value;

pub(super) struct MatchedOverlay<'ast, 'src> {
    pub(super) field: FieldId,
    pub(super) file: CaptExpr<'ast, 'src>,
    pub(super) off: CaptExpr<'ast, 'src>,
    pub(super) data: CaptExpr<'ast, 'src>,
    pub(super) fill_val: Value,
    pub(super) fill_cls: ElemScalarClass,
}

enum OverlayDataSource {
    Ref { seq: RefSlot, len: Reg },
    Reg { seq: Reg, len: Reg },
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Zero-allocation lowering for `target = WriteToFile(file, off, data)` (and symmetric).
    pub(in crate::vm) fn try_compile_overlay_eq(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !is_potential_overlay_expr(left) && !is_potential_overlay_expr(right) {
            return None;
        }
        let locals = self.snapshot_locals();
        let lce = CaptExpr {
            expr: left,
            scope: scope.clone(),
            locals: Rc::clone(&locals),
            primed,
        };
        let rce = CaptExpr {
            expr: right,
            scope: scope.clone(),
            locals,
            primed,
        };
        let (target_ce, ov) = if let Some(ov) = self.match_overlay_rec(&rce) {
            (lce, ov)
        } else {
            let ov = self.match_overlay_rec(&lce)?;
            (rce, ov)
        };
        let cp = self.save_checkpoint();
        let res = self.emit_overlay_eq_full(&target_ce, &ov, negate);
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn emit_overlay_eq_full(
        &mut self,
        target_ce: &CaptExpr<'ast, 'src>,
        ov: &MatchedOverlay<'ast, 'src>,
        negate: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let target_seq = self.compile_checked_rec_seq_reg(target_ce, ov.field, ov.fill_cls)?;
        let file_seq = self.compile_checked_rec_seq_reg(&ov.file, ov.field, ov.fill_cls)?;
        let off_reg = self.compile_capt_expr(&ov.off)?;
        let data_src = self.compile_overlay_data_src(&ov.data, ov.field, ov.fill_cls)?;
        let dlen_reg = match data_src {
            OverlayDataSource::Ref { len, .. } | OverlayDataSource::Reg { len, .. } => len,
        };
        let (fill_reg, _) = self.emit_const_value(&ov.fill_val)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SeqOverlayOuterEq {
            dst,
            target: target_seq,
            file: file_seq,
            off: off_reg,
            dlen: dlen_reg,
            fill: fill_reg,
        })?;
        let skip = self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?;
        let mid_ok = self.alloc_reg()?;
        match data_src {
            OverlayDataSource::Ref { seq, len } => {
                self.emit(Instr::SeqSliceEqRef {
                    dst: mid_ok,
                    lhs: target_seq,
                    rhs: seq,
                    off: off_reg,
                    len,
                })?;
            }
            OverlayDataSource::Reg { seq, len } => {
                self.emit(Instr::SeqSliceEqReg {
                    dst: mid_ok,
                    lhs: target_seq,
                    rhs: seq,
                    off: off_reg,
                    len,
                })?;
            }
        }
        self.emit(Instr::Move { dst, src: mid_ok })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(skip, end_pc)?;
        self.next_ref = saved_ref;
        self.maybe_negate(dst, negate)
    }

    fn compile_overlay_data_src(
        &mut self,
        data_ce: &CaptExpr<'ast, 'src>,
        fid: FieldId,
        cls: ElemScalarClass,
    ) -> Option<OverlayDataSource> {
        let fname = self.fields.get(usize::from(fid))?.to_string();
        if let Some((raw_ref, len_reg)) = self.try_match_data_subseq_prefix(data_ce, &fname, cls) {
            let seq = self.alloc_ref()?;
            self.emit(Instr::BorrowField {
                dst: seq,
                base: raw_ref,
                field: fid,
            })?;
            return Some(OverlayDataSource::Ref { seq, len: len_reg });
        }
        if let Some(dref) = self.try_compile_capt_ref(data_ce) {
            let len = self.emit_ref_rec_seq_len(dref, fid, cls)?;
            let seq = self.alloc_ref()?;
            self.emit(Instr::BorrowField {
                dst: seq,
                base: dref,
                field: fid,
            })?;
            return Some(OverlayDataSource::Ref { seq, len });
        }
        let seq = self.compile_checked_rec_seq_reg(data_ce, fid, cls)?;
        let len = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst: len,
            target: seq,
        })?;
        Some(OverlayDataSource::Reg { seq, len })
    }

    fn emit_ref_rec_seq_len(
        &mut self,
        dref: RefSlot,
        fid: FieldId,
        cls: ElemScalarClass,
    ) -> Option<Reg> {
        if let Some(ElemShape::RecordSingleSeq {
            field: sf,
            len: spec,
            elem,
        }) = self.lookup_ref_shape(dref)
            && sf == fid
            && elem == cls
        {
            return match spec {
                SeqLenSpec::Reg(r) => Some(r),
                SeqLenSpec::Const(n) => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::LoadInt { dst: r, imm: n })?;
                    Some(r)
                }
            };
        }
        self.emit(Instr::CheckRefShape {
            src: dref,
            shape: rec_seq_shape(cls),
            field: fid,
        })?;
        let tmp_seq = self.alloc_ref()?;
        self.emit(Instr::BorrowField {
            dst: tmp_seq,
            base: dref,
            field: fid,
        })?;
        let len = self.alloc_reg()?;
        self.emit(Instr::RefLen {
            dst: len,
            src: tmp_seq,
        })?;
        Some(len)
    }

    fn try_match_data_subseq_prefix(
        &mut self,
        data_ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        cls: ElemScalarClass,
    ) -> Option<(RefSlot, Reg)> {
        let seq_ce = self.peel_rec_field(data_ce, fname, 0)?;
        let cur = Self::unwrap_capt_ast(&seq_ce);
        let (name, slot, args) = call_parts(cur.expr)?;
        if args.len() != 3 {
            return None;
        }
        let op = self.resolve_capt_global_op(&cur, name, slot)?;
        if !matches!(op.target, Target::Builtin(Builtin::SubSeq)) {
            return None;
        }
        let base_field = CaptExpr {
            expr: &args[0],
            scope: cur.scope.clone(),
            locals: Rc::clone(&cur.locals),
            primed: cur.primed,
        };
        let raw_ref = Self::match_capt_ref_field(&base_field, fname)?;
        let fid = self.intern_field(fname)?;
        let raw_len = self.emit_ref_rec_seq_len(raw_ref, fid, cls)?;
        let lo_ce = CaptExpr {
            expr: &args[1],
            scope: cur.scope.clone(),
            locals: Rc::clone(&cur.locals),
            primed: cur.primed,
        };
        let hi_ce = CaptExpr {
            expr: &args[2],
            scope: cur.scope,
            locals: cur.locals,
            primed: cur.primed,
        };
        let lo_r = self.compile_capt_expr(&lo_ce)?;
        let hi_r = self.compile_capt_expr(&hi_ce)?;
        self.emit_check_eq_one(lo_r)?;
        self.emit(Instr::CheckSubSeqLenBounds {
            len: raw_len,
            lo: lo_r,
            hi: hi_r,
        })?;
        let zero = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: zero, imm: 0 })?;
        let len_r = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst: len_r,
            op: IntBinOp::Max,
            lhs: zero,
            rhs: hi_r,
        })?;
        Some((raw_ref, len_r))
    }

    fn emit_check_eq_one(&mut self, reg: Reg) -> Option<()> {
        let one = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: one, imm: 1 })?;
        let ok = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst: ok,
            lhs: reg,
            rhs: one,
            negate: false,
        })?;
        let j = self.emit(Instr::JumpIfTrue {
            cond: ok,
            target: 0,
        })?;
        self.emit(Instr::Deopt)?;
        let pc = self.cur_pc()?;
        self.patch_jump(j, pc)
    }

    fn match_capt_ref_field(ce: &CaptExpr<'ast, 'src>, fname: &str) -> Option<RefSlot> {
        let cur = Self::unwrap_capt_ast(ce);
        let ExprKind::Field { target, field } = &cur.expr.kind else {
            return None;
        };
        if field.text != fname {
            return None;
        }
        let tce = CaptExpr {
            expr: target,
            scope: cur.scope,
            locals: cur.locals,
            primed: cur.primed,
        };
        let tu = Self::unwrap_capt_ast(&tce);
        let ExprKind::Identifier(id) = tu.expr.kind else {
            return None;
        };
        tu.locals
            .iter()
            .rev()
            .find(|(k, _)| *k == id)
            .and_then(|(_, v)| match *v {
                LocalVal::Ref(slot) => Some(slot),
                _ => None,
            })
    }

    /// Hoist `target = WriteToFile(file, off, data)` out of `\E`/`\A data \in ...` when
    /// `target`, `file`, and `off` are `data`-independent and `data` is the sentinel loop var.
    pub(super) fn try_hoist_dep0_overlay(
        &mut self,
        c: &FlatConjunct<'ast, 'src>,
        shape: Option<ElemShape>,
        mark: u8,
    ) -> Option<(Dep0Plan, Vec<u16>)> {
        let ElemShape::RecordSingleSeq {
            field: fid,
            len: len_spec,
            elem,
        } = shape?
        else {
            return None;
        };
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(c.expr).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::Equal {
            return None;
        }
        let left_uses = self.expr_uses_sentinel(left, &c.scope, &c.locals, shape, 0);
        let right_uses = self.expr_uses_sentinel(right, &c.scope, &c.locals, shape, 0);
        let (target_e, rhs_e) = match (left_uses, right_uses) {
            (false, true) => (left, right),
            (true, false) => (right, left),
            _ => return None,
        };
        let rhs_ce = CaptExpr {
            expr: rhs_e,
            scope: c.scope.clone(),
            locals: Rc::clone(&c.locals),
            primed: c.primed,
        };
        let ov = self.match_overlay_rec(&rhs_ce)?;
        if ov.field != fid
            || ov.fill_cls != elem
            || !Self::expr_is_bare_sentinel(ov.data.expr, &ov.data.locals)
            || self.expr_uses_sentinel(ov.file.expr, &ov.file.scope, &ov.file.locals, shape, 0)
            || self.expr_uses_sentinel(ov.off.expr, &ov.off.scope, &ov.off.locals, shape, 0)
        {
            return None;
        }
        let cp = self.save_checkpoint();
        let lhs_capt = CaptExpr {
            expr: target_e,
            scope: c.scope.clone(),
            locals: Rc::clone(&c.locals),
            primed: c.primed,
        };
        let res = self.emit_hoisted_overlay_pre(&lhs_capt, &ov, len_spec, mark);
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn emit_hoisted_overlay_pre(
        &mut self,
        target_ce: &CaptExpr<'ast, 'src>,
        ov: &MatchedOverlay<'ast, 'src>,
        len_spec: SeqLenSpec,
        mark: u8,
    ) -> Option<(Dep0Plan, Vec<u16>)> {
        let target_seq_tmp = self.compile_checked_rec_seq_reg(target_ce, ov.field, ov.fill_cls)?;
        let target_seq = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: target_seq,
            src: target_seq_tmp,
        })?;
        let file_seq = self.compile_checked_rec_seq_reg(&ov.file, ov.field, ov.fill_cls)?;
        let off_tmp = self.compile_capt_expr(&ov.off)?;
        let off_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: off_reg,
            src: off_tmp,
        })?;
        let len_reg = match len_spec {
            SeqLenSpec::Reg(r) => r,
            SeqLenSpec::Const(n) => {
                let r = self.alloc_pinned_reg()?;
                self.emit(Instr::LoadInt { dst: r, imm: n })?;
                r
            }
        };
        let (fill_reg, _) = self.emit_const_value(&ov.fill_val)?;
        let ok = self.alloc_reg()?;
        self.emit(Instr::SeqOverlayOuterEq {
            dst: ok,
            target: target_seq,
            file: file_seq,
            off: off_reg,
            dlen: len_reg,
            fill: fill_reg,
        })?;
        let fail = self.emit(Instr::JumpIfFalse {
            cond: ok,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        Some((
            Dep0Plan::HoistedOverlay {
                target_seq,
                field: ov.field,
                off_reg,
                len_reg,
            },
            vec![fail],
        ))
    }

    /// Zero-allocation totality witness for `WriteToFile(file, off, data)` inside `prove_expr_total`.
    pub(super) fn try_prove_overlay_total(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        var_shape: ElemShape,
        depth: usize,
    ) -> Option<ProvenTy> {
        let ce = CaptExpr {
            expr,
            scope: scope.clone(),
            locals: self.snapshot_locals(),
            primed,
        };
        let ov = self.match_overlay_rec(&ce)?;
        let saved_locals = std::mem::replace(&mut self.locals, ov.file.locals.to_vec());
        let file_ok = self.prove_expr_total(
            ov.file.expr,
            &ov.file.scope,
            ov.file.primed,
            var_shape,
            Some(ProvenTy::RecordSingleSeq {
                field: ov.field,
                elem: ov.fill_cls,
            }),
            depth + 1,
        );
        self.locals = saved_locals;
        file_ok?;
        if self.expr_uses_sentinel(
            ov.off.expr,
            &ov.off.scope,
            &ov.off.locals,
            Some(var_shape),
            0,
        ) {
            return None;
        }
        let off_reg = self.compile_capt_expr(&ov.off)?;
        self.emit_check_nonneg_int(off_reg)?;
        let saved_locals2 = std::mem::replace(&mut self.locals, ov.data.locals.to_vec());
        let data_ok = self.prove_expr_total(
            ov.data.expr,
            &ov.data.scope,
            ov.data.primed,
            var_shape,
            Some(ProvenTy::RecordSingleSeq {
                field: ov.field,
                elem: ov.fill_cls,
            }),
            depth + 1,
        );
        self.locals = saved_locals2;
        data_ok?;
        Some(ProvenTy::RecordSingleSeq {
            field: ov.field,
            elem: ov.fill_cls,
        })
    }

    fn emit_check_nonneg_int(&mut self, reg: Reg) -> Option<()> {
        let zero = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: zero, imm: 0 })?;
        let ok = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: ok,
            op: CmpOp::Ge,
            lhs: reg,
            rhs: zero,
        })?;
        let j = self.emit(Instr::JumpIfTrue {
            cond: ok,
            target: 0,
        })?;
        self.emit(Instr::Deopt)?;
        let pc = self.cur_pc()?;
        self.patch_jump(j, pc)
    }

    fn compile_checked_rec_seq_reg(
        &mut self,
        ce: &CaptExpr<'ast, 'src>,
        fid: FieldId,
        cls: ElemScalarClass,
    ) -> Option<Reg> {
        let rec = self.compile_capt_expr(ce)?;
        self.emit(Instr::CheckRegShape {
            src: rec,
            shape: rec_seq_shape(cls),
            field: fid,
        })?;
        let seq = self.alloc_reg()?;
        self.emit(Instr::BoxField {
            dst: seq,
            target: rec,
            field: fid,
        })?;
        Some(seq)
    }

    fn try_compile_capt_ref(&mut self, ce: &CaptExpr<'ast, 'src>) -> Option<RefSlot> {
        let saved = std::mem::replace(&mut self.locals, ce.locals.to_vec());
        let res = self.try_compile_ref(ce.expr, &ce.scope, ce.primed);
        self.locals = saved;
        res
    }

    pub(super) fn emit_check_reg_shape_proven(
        &mut self,
        reg: Reg,
        expected: ProvenTy,
    ) -> Option<ProvenTy> {
        let (shape, field) = match expected {
            ProvenTy::Scalar(c) => (scalar_shape(c), 0),
            ProvenTy::SeqOf(c) => (super::hoist::seq_shape(c), 0),
            ProvenTy::RecordSingleSeq { field, elem } => (rec_seq_shape(elem), field),
            ProvenTy::Bool => return None,
        };
        self.emit(Instr::CheckRegShape {
            src: reg,
            shape,
            field,
        })?;
        Some(expected)
    }

    // --- Structural matcher for `[f |-> [i \in 1..Max(flen, off+dlen) |-> CASE ...]]` ---

    pub(super) fn match_overlay_rec(
        &mut self,
        ce: &CaptExpr<'ast, 'src>,
    ) -> Option<MatchedOverlay<'ast, 'src>> {
        let (fname, outer_seq) = self.peel_any_single_rec_field(ce, 0)?;
        let cur = Self::unwrap_capt_ast(&outer_seq);
        let ExprKind::Function { bounds, body } = &cur.expr.kind else {
            return None;
        };
        let (ivar, lo_ce, len_ce) = self.match_single_int_bound(&cur, bounds)?;
        if capt_const_int(&lo_ce) != Some(1) {
            return None;
        }
        let body_ce = sub_capt(&cur, body);
        let ExprKind::Index { target, arguments } = &strip_group(body_ce.expr).kind else {
            return None;
        };
        let [idx_arg] = arguments.as_slice() else {
            return None;
        };
        let (lhs_idx, rhs_idx) =
            self.match_capt_bin(&sub_capt(&cur, idx_arg), OperatorKind::Minus)?;
        if !capt_is_var(&lhs_idx, ivar) || capt_const_int(&rhs_idx) != Some(1) {
            return None;
        }
        let inner_fn = Self::unwrap_capt_ast(&sub_capt(&cur, target));
        self.match_overlay_inner_fn(&fname, &len_ce, &inner_fn)
    }

    fn match_overlay_inner_fn(
        &mut self,
        fname: &str,
        len_ce: &CaptExpr<'ast, 'src>,
        inner_fn: &CaptExpr<'ast, 'src>,
    ) -> Option<MatchedOverlay<'ast, 'src>> {
        let ExprKind::Function { bounds, body } = &inner_fn.expr.kind else {
            return None;
        };
        let (jvar, lo2, hi2) = self.match_single_int_bound(inner_fn, bounds)?;
        if capt_const_int(&lo2) != Some(0) {
            return None;
        }
        let (hi2_l, hi2_r) = self.match_capt_bin(&hi2, OperatorKind::Minus)?;
        if capt_const_int(&hi2_r) != Some(1) || !Self::same_capt_expr(&hi2_l, len_ce) {
            return None;
        }
        let (flen_ce, off_ce, dlen_ce) = self.match_max_len_expr(len_ce)?;
        let file_ce = self.match_capt_rec_len(&flen_ce, fname, 0)?;
        let data_ce = self.match_capt_rec_len(&dlen_ce, fname, 0)?;
        let ExprKind::Case { arms, other: None } = &strip_group(body).kind else {
            return None;
        };
        let [arm0, arm1, arm2] = arms.as_slice() else {
            return None;
        };
        let (fill_val, fill_cls) =
            self.verify_overlay_arm0(inner_fn, arm0, (jvar, fname), (&off_ce, &flen_ce, &file_ce))?;
        self.verify_overlay_arm1(inner_fn, arm1, (jvar, fname), (&off_ce, &dlen_ce, &data_ce))?;
        self.verify_overlay_arm2(inner_fn, arm2, (jvar, fname), (&off_ce, &dlen_ce, &file_ce))?;
        let fid = self.intern_field(fname)?;
        Some(MatchedOverlay {
            field: fid,
            file: file_ce,
            off: off_ce,
            data: data_ce,
            fill_val,
            fill_cls,
        })
    }

    fn verify_overlay_arm0(
        &self,
        ctx: &CaptExpr<'ast, 'src>,
        arm: &'ast diodor_syntax::CaseArm<'src>,
        (jvar, fname): (&str, &str),
        (off_ce, flen_ce, file_ce): (
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
        ),
    ) -> Option<(Value, ElemScalarClass)> {
        let (cl, cr) = self.match_capt_bin(&sub_capt(ctx, &arm.condition), OperatorKind::Less)?;
        if !capt_is_var(&cl, jvar) || !Self::same_capt_expr(&cr, off_ce) {
            return None;
        }
        let ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } = &strip_group(&arm.value).kind
        else {
            return None;
        };
        let (il, ir) = self.match_capt_bin(&sub_capt(ctx, condition), OperatorKind::Less)?;
        if !capt_is_var(&il, jvar) || !Self::same_capt_expr(&ir, flen_ce) {
            return None;
        }
        let (get_arr, get_idx) =
            self.match_capt_array_get(&sub_capt(ctx, then_branch), fname, 0)?;
        if !Self::same_capt_expr(&get_arr, file_ce) || !capt_is_var(&get_idx, jvar) {
            return None;
        }
        let pad_ce = sub_capt(ctx, else_branch);
        let fill_val = self.try_eval_const_capt(&pad_ce)?;
        let fill_cls = classify_scalar_value(&fill_val)?;
        Some((fill_val, fill_cls))
    }

    fn verify_overlay_arm1(
        &self,
        ctx: &CaptExpr<'ast, 'src>,
        arm: &'ast diodor_syntax::CaseArm<'src>,
        (jvar, fname): (&str, &str),
        (off_ce, dlen_ce, data_ce): (
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
        ),
    ) -> Option<()> {
        let (c1, c2) = match_capt_and(&sub_capt(ctx, &arm.condition))?;
        let (ge_l, ge_r) = self.match_capt_bin(&c1, OperatorKind::GreaterEqual)?;
        if !capt_is_var(&ge_l, jvar) || !Self::same_capt_expr(&ge_r, off_ce) {
            return None;
        }
        let (lt_l, lt_r) = self.match_capt_bin(&c2, OperatorKind::Less)?;
        let (sum_l, sum_r) = self.match_capt_bin(&lt_r, OperatorKind::Plus)?;
        if !capt_is_var(&lt_l, jvar)
            || !Self::same_capt_expr(&sum_l, off_ce)
            || !Self::same_capt_expr(&sum_r, dlen_ce)
        {
            return None;
        }
        let (get_arr, get_idx) = self.match_capt_array_get(&sub_capt(ctx, &arm.value), fname, 0)?;
        let (diff_l, diff_r) = self.match_capt_bin(&get_idx, OperatorKind::Minus)?;
        if !Self::same_capt_expr(&get_arr, data_ce)
            || !capt_is_var(&diff_l, jvar)
            || !Self::same_capt_expr(&diff_r, off_ce)
        {
            return None;
        }
        Some(())
    }

    fn verify_overlay_arm2(
        &self,
        ctx: &CaptExpr<'ast, 'src>,
        arm: &'ast diodor_syntax::CaseArm<'src>,
        (jvar, fname): (&str, &str),
        (off_ce, dlen_ce, file_ce): (
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
        ),
    ) -> Option<()> {
        let (ge_l, ge_r) =
            self.match_capt_bin(&sub_capt(ctx, &arm.condition), OperatorKind::GreaterEqual)?;
        let (sum_l, sum_r) = self.match_capt_bin(&ge_r, OperatorKind::Plus)?;
        if !capt_is_var(&ge_l, jvar)
            || !Self::same_capt_expr(&sum_l, off_ce)
            || !Self::same_capt_expr(&sum_r, dlen_ce)
        {
            return None;
        }
        let (get_arr, get_idx) = self.match_capt_array_get(&sub_capt(ctx, &arm.value), fname, 0)?;
        if !Self::same_capt_expr(&get_arr, file_ce) || !capt_is_var(&get_idx, jvar) {
            return None;
        }
        Some(())
    }

    fn peel_any_single_rec_field(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        depth: usize,
    ) -> Option<(String, CaptExpr<'ast, 'src>)> {
        if depth >= 8 {
            return None;
        }
        let cur = Self::unwrap_capt_ast(ce);
        match &cur.expr.kind {
            ExprKind::Record(fields) => {
                let [only] = fields.as_slice() else {
                    return None;
                };
                Some((only.name.text.to_owned(), sub_capt(&cur, &only.value)))
            }
            ExprKind::Let { definitions, body } => {
                let next = self.bind_capt_let(&cur, definitions, body)?;
                self.peel_any_single_rec_field(&next, depth + 1)
            }
            ExprKind::Call { name, arguments } => {
                let inlined = self.inline_capt_call(&cur, name.text, None, arguments)?;
                self.peel_any_single_rec_field(&inlined, depth + 1)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                let inlined = self.inline_capt_call(&cur, name.text, Some(*slot), arguments)?;
                self.peel_any_single_rec_field(&inlined, depth + 1)
            }
            _ => None,
        }
    }

    pub(super) fn bind_capt_let(
        &self,
        cur: &CaptExpr<'ast, 'src>,
        definitions: &'ast [LocalDefinition<'src>],
        body: &'ast Expr<'src>,
    ) -> Option<CaptExpr<'ast, 'src>> {
        let stack = self.snapshot_stack();
        let mut locals = cur.locals.to_vec();
        for def in definitions {
            let LocalDefinitionKind::Operator {
                name: OperatorName::Named(op_name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                return None;
            };
            if !parameters.is_empty() {
                return None;
            }
            let snap: Rc<[(&'src str, LocalVal<'ast, 'src>)]> = Rc::from(locals.as_slice());
            locals.push((
                op_name.text,
                LocalVal::Ast {
                    expr: def_body,
                    scope: cur.scope.clone(),
                    snap,
                    stack: Rc::clone(&stack),
                    primed: cur.primed,
                },
            ));
        }
        Some(CaptExpr {
            expr: body,
            scope: cur.scope.clone(),
            locals: Rc::from(locals),
            primed: cur.primed,
        })
    }

    fn match_single_int_bound(
        &self,
        cur: &CaptExpr<'ast, 'src>,
        bounds: &'ast [diodor_syntax::Bound<'src>],
    ) -> Option<(&'src str, CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
        let [bound] = bounds else {
            return None;
        };
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        let (lo, hi) = self.match_capt_bin(&sub_capt(cur, &bound.domain), OperatorKind::Range)?;
        Some((var.text, lo, hi))
    }

    fn match_max_len_expr(
        &self,
        ce: &CaptExpr<'ast, 'src>,
    ) -> Option<(
        CaptExpr<'ast, 'src>,
        CaptExpr<'ast, 'src>,
        CaptExpr<'ast, 'src>,
    )> {
        let cur = Self::unwrap_capt_ast(ce);
        let inlined = if let Some((name, slot, args)) = call_parts(cur.expr) {
            self.inline_capt_call(&cur, name, slot, args)?
        } else {
            cur
        };
        let ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } = &strip_group(inlined.expr).kind
        else {
            return None;
        };
        let (cl, cr) =
            self.match_capt_bin(&sub_capt(&inlined, condition), OperatorKind::LessEqual)?;
        let tb = sub_capt(&inlined, then_branch);
        let eb = sub_capt(&inlined, else_branch);
        if !Self::same_capt_expr(&cl, &eb) || !Self::same_capt_expr(&cr, &tb) {
            return None;
        }
        let (off_ce, dlen_ce) = self.match_capt_bin(&cr, OperatorKind::Plus)?;
        Some((cl, off_ce, dlen_ce))
    }

    fn match_capt_rec_len(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> Option<CaptExpr<'ast, 'src>> {
        if depth >= 6 {
            return None;
        }
        let cur = Self::unwrap_capt_ast(ce);
        let (name, slot, args) = call_parts(cur.expr)?;
        let op = self.resolve_capt_global_op(&cur, name, slot)?;
        match op.target {
            Target::Builtin(Builtin::Len) if args.len() == 1 => {
                let arg = Self::unwrap_capt_ast(&sub_capt(&cur, &args[0]));
                let ExprKind::Field { target, field } = &arg.expr.kind else {
                    return None;
                };
                (field.text == fname).then(|| sub_capt(&arg, target))
            }
            Target::Definition { .. } => {
                let inlined = self.inline_capt_call(&cur, name, slot, args)?;
                self.match_capt_rec_len(&inlined, fname, depth + 1)
            }
            _ => None,
        }
    }

    fn match_capt_array_get(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> Option<(CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
        if depth >= 6 {
            return None;
        }
        let cur = Self::unwrap_capt_ast(ce);
        if let Some((name, slot, args)) = call_parts(cur.expr) {
            let inlined = self.inline_capt_call(&cur, name, slot, args)?;
            return self.match_capt_array_get(&inlined, fname, depth + 1);
        }
        let ExprKind::Index { target, arguments } = &cur.expr.kind else {
            return None;
        };
        let [idx_e] = arguments.as_slice() else {
            return None;
        };
        let tcur = Self::unwrap_capt_ast(&sub_capt(&cur, target));
        let ExprKind::Field { target: arr, field } = &tcur.expr.kind else {
            return None;
        };
        if field.text != fname {
            return None;
        }
        let (idx_l, idx_r) = self.match_capt_bin(&sub_capt(&cur, idx_e), OperatorKind::Plus)?;
        if capt_const_int(&idx_r) != Some(1) {
            return None;
        }
        Some((sub_capt(&tcur, arr), idx_l))
    }

    fn match_capt_bin(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        wanted: OperatorKind,
    ) -> Option<(CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
        let cur = Self::unwrap_capt_ast(ce);
        match &cur.expr.kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == wanted => Some((sub_capt(&cur, left), sub_capt(&cur, right))),
            ExprKind::Call { name, arguments } if arguments.len() == 2 => {
                let op = self.resolve_capt_global_op(&cur, name.text, None)?;
                matches!(op.target, Target::Builtin(Builtin::Binary(k)) if k == wanted)
                    .then(|| (sub_capt(&cur, &arguments[0]), sub_capt(&cur, &arguments[1])))
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 2 => {
                let op = self.resolve_capt_global_op(&cur, name.text, Some(*slot))?;
                matches!(op.target, Target::Builtin(Builtin::Binary(k)) if k == wanted)
                    .then(|| (sub_capt(&cur, &arguments[0]), sub_capt(&cur, &arguments[1])))
            }
            _ => None,
        }
    }

    fn same_capt_expr(a: &CaptExpr<'ast, 'src>, b: &CaptExpr<'ast, 'src>) -> bool {
        let ua = Self::unwrap_capt_ast(a);
        let ub = Self::unwrap_capt_ast(b);
        if ua.primed != ub.primed {
            return false;
        }
        if std::ptr::eq(ua.expr, ub.expr) {
            if let ExprKind::Identifier(id) = ua.expr.kind {
                return same_local_binding(&ua.locals, &ub.locals, id, id);
            }
            return true;
        }
        match (&ua.expr.kind, &ub.expr.kind) {
            (ExprKind::Identifier(n1), ExprKind::Identifier(n2)) => {
                same_local_binding(&ua.locals, &ub.locals, n1, n2)
            }
            (ExprKind::StateRead { slot: s1, .. }, ExprKind::StateRead { slot: s2, .. }) => {
                s1 == s2
            }
            _ => false,
        }
    }

    fn try_eval_const_capt(&self, ce: &CaptExpr<'ast, 'src>) -> Option<Value> {
        let cur = Self::unwrap_capt_ast(ce);
        self.try_eval_const_with(cur.expr, &cur.scope, &cur.locals)
    }
}

fn is_potential_overlay_expr(expr: &Expr<'_>) -> bool {
    matches!(
        strip_group(expr).kind,
        ExprKind::Call { .. }
            | ExprKind::GlobalCall { .. }
            | ExprKind::Record(_)
            | ExprKind::Let { .. }
            | ExprKind::Identifier(_)
    )
}

fn sub_capt<'ast, 'src>(
    cur: &CaptExpr<'ast, 'src>,
    expr: &'ast Expr<'src>,
) -> CaptExpr<'ast, 'src> {
    CaptExpr {
        expr,
        scope: cur.scope.clone(),
        locals: Rc::clone(&cur.locals),
        primed: cur.primed,
    }
}

const fn call_parts<'ast, 'src>(
    expr: &'ast Expr<'src>,
) -> Option<(&'src str, Option<usize>, &'ast [Expr<'src>])> {
    match &expr.kind {
        ExprKind::Call { name, arguments } => Some((name.text, None, arguments.as_slice())),
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => Some((name.text, Some(*slot), arguments.as_slice())),
        _ => None,
    }
}

fn capt_const_int(ce: &CaptExpr<'_, '_>) -> Option<i32> {
    match &strip_group(ce.expr).kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Integer(tok) => parse_integer_literal(tok).ok(),
        _ => None,
    }
}

fn capt_is_var(ce: &CaptExpr<'_, '_>, var: &str) -> bool {
    matches!(strip_group(ce.expr).kind, ExprKind::Identifier(id) if id == var)
}

fn match_capt_and<'ast, 'src>(
    ce: &CaptExpr<'ast, 'src>,
) -> Option<(CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
    match &strip_group(ce.expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => Some((sub_capt(ce, left), sub_capt(ce, right))),
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() == 2 => Some((
            sub_capt(ce, &items[0].operand),
            sub_capt(ce, &items[1].operand),
        )),
        _ => None,
    }
}

fn same_local_binding(
    la: &[(&str, LocalVal<'_, '_>)],
    lb: &[(&str, LocalVal<'_, '_>)],
    na: &str,
    nb: &str,
) -> bool {
    let a = la.iter().rev().find(|(k, _)| *k == na).map(|(_, v)| v);
    let b = lb.iter().rev().find(|(k, _)| *k == nb).map(|(_, v)| v);
    match (a, b) {
        (Some(LocalVal::Ref(s1)), Some(LocalVal::Ref(s2))) => s1 == s2,
        (Some(LocalVal::Reg(r1, _)), Some(LocalVal::Reg(r2, _))) => r1 == r2,
        (Some(LocalVal::Const(v1)), Some(LocalVal::Const(v2))) => v1.same_representation(v2),
        (None, None) => na == nb,
        _ => false,
    }
}
