//! Algebraic quantifier-witness narrowing for the Tier 2 register bytecode VM.
//!
//! Collapses bounded quantifiers `\A x \in D : (C /\ ...) => R` and
//! `\E x \in D : (C /\ ...)` when a conjunct uniquely determines `x` via:
//! - Direct equality `x = E` (or `E = x`), or
//! - Affine integer equation `A = B + x`, `A = B - x`, or `A = x - B` over an
//!   integer range domain `lo..hi`.
//!
//! Strictly preserves TLC `v1.8.0` error-order parity: verifies totality of
//! skipped prior conjuncts, verifies runtime type/shape compatibility of the
//! candidate witness with `D`, and checks membership `E \in D` before binding.

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::Value;

use crate::environment::Scope;

use super::super::compile::{ElemShape, LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::{Instr, IntBinOp, ShapeCheck};
use super::super::value::{FieldId, RefSlot, Reg};
use super::hoist::{FlatConjunct, HoistDomain, rec_seq_shape, scalar_shape};

pub(super) const MAX_TABLE_WITNESS_SLICES: usize = 8;

#[derive(Clone, Copy)]
pub(super) enum RecSliceSrc {
    Ref(RefSlot),
    Reg(Reg),
}

#[derive(Clone, Copy)]
enum AffineKind {
    /// `A = B + x` => `x = A - B`, `A \in [B + lo, B + hi]`.
    Add,
    /// `A = x - B` => `x = A + B`, `A \in [lo - B, hi - B]`.
    SubVarMinusBase,
    /// `A = B - x` => `x = B - A`, `A \in [B - hi, B - lo]`.
    SubBaseMinusVar,
}

enum WitnessMatch<'ast, 'src> {
    Direct {
        eq_idx: usize,
        rhs: &'ast Expr<'src>,
    },
    Affine {
        eq_idx: usize,
        a: &'ast Expr<'src>,
        b: &'ast Expr<'src>,
        kind: AffineKind,
    },
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn try_compile_witness_narrowed(
        &mut self,
        (is_forall, var): (bool, &'src str),
        hdom: &HoistDomain,
        shape: Option<ElemShape>,
        (prefix, dep, suffix, witness_count): (
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            usize,
        ),
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let sh = shape?;
        if let HoistDomain::Table { slices, .. } = hdom
            && slices.len() > MAX_TABLE_WITNESS_SLICES
        {
            return None;
        }
        let m = self.find_witness_eq(dep, hdom, sh)?;
        let cp = self.save_checkpoint();
        let res = self.emit_witness_narrowed_body(
            (is_forall, var),
            hdom,
            sh,
            &m,
            (prefix, dep, suffix, witness_count),
            (consequent, scope, primed),
        );
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn find_witness_eq(
        &self,
        dep: &[FlatConjunct<'ast, 'src>],
        hdom: &HoistDomain,
        shape: ElemShape,
    ) -> Option<WitnessMatch<'ast, 'src>> {
        for (i, c) in dep.iter().enumerate() {
            if let Some(rhs) = self.match_direct_witness_eq(c, shape)
                && (i == 0 || is_pure_total_witness_rhs(rhs))
            {
                return Some(WitnessMatch::Direct { eq_idx: i, rhs });
            }
            if matches!(hdom, HoistDomain::IntRange { .. })
                && let Some((a, b, kind)) = self.match_affine_witness_eq(c, shape)
                && (i == 0 || (is_pure_total_witness_rhs(a) && is_pure_total_witness_rhs(b)))
            {
                return Some(WitnessMatch::Affine {
                    eq_idx: i,
                    a,
                    b,
                    kind,
                });
            }
        }
        None
    }

    fn match_direct_witness_eq(
        &self,
        c: &FlatConjunct<'ast, 'src>,
        shape: ElemShape,
    ) -> Option<&'ast Expr<'src>> {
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
        if Self::expr_is_bare_sentinel(left, &c.locals)
            && !self.expr_uses_sentinel(right, &c.scope, &c.locals, Some(shape), 0)
        {
            return Some(right);
        }
        if Self::expr_is_bare_sentinel(right, &c.locals)
            && !self.expr_uses_sentinel(left, &c.scope, &c.locals, Some(shape), 0)
        {
            return Some(left);
        }
        None
    }

    fn match_affine_witness_eq(
        &self,
        c: &FlatConjunct<'ast, 'src>,
        shape: ElemShape,
    ) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>, AffineKind)> {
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
        let l_uses = self.expr_uses_sentinel(left, &c.scope, &c.locals, Some(shape), 0);
        let r_uses = self.expr_uses_sentinel(right, &c.scope, &c.locals, Some(shape), 0);
        let (a_expr, aff_expr) = match (l_uses, r_uses) {
            (false, true) => (left, right),
            (true, false) => (right, left),
            _ => return None,
        };
        let ExprKind::Binary {
            left: al,
            operator: aop,
            right: ar,
        } = &strip_group(aff_expr).kind
        else {
            return None;
        };
        match aop.kind {
            OperatorKind::Plus => {
                if Self::expr_is_bare_sentinel(al, &c.locals)
                    && !self.expr_uses_sentinel(ar, &c.scope, &c.locals, Some(shape), 0)
                {
                    return Some((a_expr, ar, AffineKind::Add));
                }
                if Self::expr_is_bare_sentinel(ar, &c.locals)
                    && !self.expr_uses_sentinel(al, &c.scope, &c.locals, Some(shape), 0)
                {
                    return Some((a_expr, al, AffineKind::Add));
                }
            }
            OperatorKind::Minus => {
                if Self::expr_is_bare_sentinel(al, &c.locals)
                    && !self.expr_uses_sentinel(ar, &c.scope, &c.locals, Some(shape), 0)
                {
                    return Some((a_expr, ar, AffineKind::SubVarMinusBase));
                }
                if Self::expr_is_bare_sentinel(ar, &c.locals)
                    && !self.expr_uses_sentinel(al, &c.scope, &c.locals, Some(shape), 0)
                {
                    return Some((a_expr, al, AffineKind::SubBaseMinusVar));
                }
            }
            _ => {}
        }
        None
    }

    fn emit_witness_narrowed_body(
        &mut self,
        (is_forall, var): (bool, &'src str),
        hdom: &HoistDomain,
        shape: ElemShape,
        m: &WitnessMatch<'ast, 'src>,
        (prefix, dep, suffix, witness_count): (
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            usize,
        ),
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool {
            dst,
            val: is_forall,
        })?;
        let mut prefix_fails = Vec::with_capacity(prefix.len());
        for c in prefix {
            let r = self.compile_flat_conjunct(c)?;
            prefix_fails.push(self.emit(Instr::JumpIfFalse { cond: r, target: 0 })?);
            self.reclaim_temps(mark);
        }
        let mut suffix_fails = Vec::with_capacity(suffix.len());
        for c in suffix {
            let r = self.compile_flat_conjunct(c)?;
            suffix_fails.push(self.emit(Instr::JumpIfFalse { cond: r, target: 0 })?);
            self.reclaim_temps(mark);
        }
        let eq_idx = match *m {
            WitnessMatch::Direct { eq_idx, .. } | WitnessMatch::Affine { eq_idx, .. } => eq_idx,
        };
        let (w_reg, w_ty, not_in_dom) =
            self.emit_witness_solve_and_check(hdom, shape, &dep[eq_idx], m, mark)?;
        let real_local = LocalVal::Reg(w_reg, w_ty);
        let mut dep_fails = Vec::new();
        for (i, c) in dep.iter().enumerate() {
            if i == eq_idx {
                continue;
            }
            let cond = self.compile_dep_conjunct(c, &real_local)?;
            dep_fails.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
            self.reclaim_temps(mark);
        }
        let short_jmp = self.emit_witness_consequent(
            (is_forall, var, mark),
            &real_local,
            (consequent, scope, primed),
        )?;
        self.finish_witness_narrowed(
            (is_forall, dst, mark),
            (short_jmp, not_in_dom, eq_idx),
            (&prefix_fails, &suffix_fails, &dep_fails),
            (dep, witness_count, shape),
        )
    }

    fn emit_witness_solve_and_check(
        &mut self,
        hdom: &HoistDomain,
        shape: ElemShape,
        eq_conj: &FlatConjunct<'ast, 'src>,
        m: &WitnessMatch<'ast, 'src>,
        mark: u8,
    ) -> Option<(Reg, RegTy, u16)> {
        match *m {
            WitnessMatch::Direct { rhs, .. } => {
                let saved = std::mem::replace(&mut self.locals, eq_conj.locals.to_vec());
                let compiled = self.compile_expr(rhs, &eq_conj.scope, eq_conj.primed);
                self.locals = saved;
                let (tmp, ty) = compiled?;
                let w_reg = self.alloc_pinned_reg()?;
                self.emit(Instr::Move {
                    dst: w_reg,
                    src: tmp,
                })?;
                self.reclaim_temps(mark);
                self.emit_reg_shape_guard(w_reg, shape)?;
                let in_dom = self.emit_domain_membership(hdom, w_reg)?;
                let not_in_dom = self.emit(Instr::JumpIfFalse {
                    cond: in_dom,
                    target: 0,
                })?;
                self.reclaim_temps(mark);
                let w_ty = if matches!(hdom, HoistDomain::IntRange { .. }) {
                    RegTy::Int
                } else {
                    ty
                };
                Some((w_reg, w_ty, not_in_dom))
            }
            WitnessMatch::Affine { a, b, kind, .. } => {
                let &HoistDomain::IntRange { lo, hi } = hdom else {
                    return None;
                };
                self.emit_affine_witness(eq_conj, (a, b, kind), (lo, hi), mark)
            }
        }
    }

    fn emit_affine_witness(
        &mut self,
        eq_conj: &FlatConjunct<'ast, 'src>,
        (a_expr, b_expr, kind): (&'ast Expr<'src>, &'ast Expr<'src>, AffineKind),
        (lo, hi): (i32, i32),
        mark: u8,
    ) -> Option<(Reg, RegTy, u16)> {
        let saved = std::mem::replace(&mut self.locals, eq_conj.locals.to_vec());
        let lhs_compiled = self.compile_expr(a_expr, &eq_conj.scope, eq_conj.primed);
        let pair_compiled = lhs_compiled.and_then(|(ar, _)| {
            self.compile_expr(b_expr, &eq_conj.scope, eq_conj.primed)
                .map(|(br, _)| (ar, br))
        });
        self.locals = saved;
        let (target_reg, base_reg) = pair_compiled?;
        self.emit(Instr::CheckRegShape {
            src: target_reg,
            shape: ShapeCheck::ScalarInt,
            field: 0,
        })?;
        self.emit(Instr::CheckRegShape {
            src: base_reg,
            shape: ShapeCheck::ScalarInt,
            field: 0,
        })?;
        let lo_r = self.alloc_reg()?;
        let hi_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: lo_r, imm: lo })?;
        self.emit(Instr::LoadInt { dst: hi_r, imm: hi })?;
        let (range_lo, range_hi) = self.emit_affine_range_bounds(base_reg, lo_r, hi_r, kind)?;
        let in_dom = self.alloc_reg()?;
        self.emit(Instr::IntInRange {
            dst: in_dom,
            val: target_reg,
            lo: range_lo,
            hi: range_hi,
        })?;
        let not_in_dom = self.emit(Instr::JumpIfFalse {
            cond: in_dom,
            target: 0,
        })?;
        let w_reg = self.alloc_pinned_reg()?;
        let (op, lhs, rhs) = match kind {
            AffineKind::Add => (IntBinOp::Sub, target_reg, base_reg),
            AffineKind::SubVarMinusBase => (IntBinOp::Add, target_reg, base_reg),
            AffineKind::SubBaseMinusVar => (IntBinOp::Sub, base_reg, target_reg),
        };
        self.emit(Instr::IntBin {
            dst: w_reg,
            op,
            lhs,
            rhs,
        })?;
        self.reclaim_temps(mark);
        Some((w_reg, RegTy::Int, not_in_dom))
    }

    fn emit_affine_range_bounds(
        &mut self,
        b_reg: Reg,
        lo_r: Reg,
        hi_r: Reg,
        kind: AffineKind,
    ) -> Option<(Reg, Reg)> {
        let r_lo = self.alloc_reg()?;
        let r_hi = self.alloc_reg()?;
        match kind {
            AffineKind::Add => {
                self.emit(Instr::IntBin {
                    dst: r_lo,
                    op: IntBinOp::Add,
                    lhs: b_reg,
                    rhs: lo_r,
                })?;
                self.emit(Instr::IntBin {
                    dst: r_hi,
                    op: IntBinOp::Add,
                    lhs: b_reg,
                    rhs: hi_r,
                })?;
            }
            AffineKind::SubVarMinusBase => {
                self.emit(Instr::IntBin {
                    dst: r_lo,
                    op: IntBinOp::Sub,
                    lhs: lo_r,
                    rhs: b_reg,
                })?;
                self.emit(Instr::IntBin {
                    dst: r_hi,
                    op: IntBinOp::Sub,
                    lhs: hi_r,
                    rhs: b_reg,
                })?;
            }
            AffineKind::SubBaseMinusVar => {
                self.emit(Instr::IntBin {
                    dst: r_lo,
                    op: IntBinOp::Sub,
                    lhs: b_reg,
                    rhs: hi_r,
                })?;
                self.emit(Instr::IntBin {
                    dst: r_hi,
                    op: IntBinOp::Sub,
                    lhs: b_reg,
                    rhs: lo_r,
                })?;
            }
        }
        Some((r_lo, r_hi))
    }

    fn emit_reg_shape_guard(&mut self, reg: Reg, shape: ElemShape) -> Option<()> {
        let (check, field) = match shape {
            ElemShape::Scalar(c) => (scalar_shape(c), 0),
            ElemShape::RecordSingleSeq { field, elem, .. } => (rec_seq_shape(elem), field),
        };
        self.emit(Instr::CheckRegShape {
            src: reg,
            shape: check,
            field,
        })?;
        Some(())
    }

    pub(super) fn emit_rec_slice_witness(
        &mut self,
        seq_src: RecSliceSrc,
        field: FieldId,
        off_reg: Reg,
        len_reg: Reg,
    ) -> Option<Reg> {
        let one_r = self.alloc_reg()?;
        let lo_r = self.alloc_reg()?;
        let hi_r = self.alloc_reg()?;
        let sub_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: one_r, imm: 1 })?;
        self.emit(Instr::IntBin {
            dst: lo_r,
            op: IntBinOp::Add,
            lhs: off_reg,
            rhs: one_r,
        })?;
        self.emit(Instr::IntBin {
            dst: hi_r,
            op: IntBinOp::Add,
            lhs: off_reg,
            rhs: len_reg,
        })?;
        match seq_src {
            RecSliceSrc::Ref(seq) => self.emit(Instr::RefSeqSubSeq {
                dst: sub_r,
                seq,
                lo: lo_r,
                hi: hi_r,
            })?,
            RecSliceSrc::Reg(seq) => self.emit(Instr::SeqSubSeq {
                dst: sub_r,
                seq,
                lo: lo_r,
                hi: hi_r,
            })?,
        };
        let fname = self.fields.get(usize::from(field))?.to_string();
        let layout = self.intern_record_layout(&[fname.as_str()])?;
        let buf = self.alloc_vec_buf()?;
        let rec_res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            self.emit(Instr::VecBufPush { buf, val: sub_r })?;
            let rec_r = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishRecord {
                dst: rec_r,
                buf,
                layout,
            })?;
            let w_reg = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: w_reg,
                src: rec_r,
            })?;
            Some(w_reg)
        })();
        self.next_vec_buf = buf;
        rec_res
    }

    pub(super) fn try_table_rec_seq_bitset(
        &mut self,
        hdom: &HoistDomain,
    ) -> Option<(FieldId, super::super::value::UnivId, u64)> {
        match hdom {
            HoistDomain::Table {
                low: 1,
                slices,
                shape: Some(ElemShape::RecordSingleSeq { field, .. }),
                ..
            } => self.try_table_slices_rec_seq_bitset(*field, slices),
            HoistDomain::Dom {
                vals,
                shape:
                    Some(ElemShape::RecordSingleSeq {
                        field,
                        len: super::super::compile::SeqLenSpec::Const(seq_len),
                        ..
                    }),
            } => self.try_dom_rec_seq_bitset(*field, *seq_len, vals),
            _ => None,
        }
    }

    fn try_dom_rec_seq_bitset(
        &mut self,
        field: FieldId,
        seq_len: i32,
        vals: &[Value],
    ) -> Option<(FieldId, super::super::value::UnivId, u64)> {
        let seq_len_usize = usize::try_from(seq_len).ok().filter(|&n| n >= 1)?;
        let seq_len_u32 = u32::try_from(seq_len_usize).ok()?;
        let fname = self.fields.get(usize::from(field))?.to_string();
        let mut elem_vals: Vec<Value> = Vec::new();
        for rec in vals {
            let fval = self.native.field(rec, &fname).ok()?;
            let items = fval.as_seq_slice()?;
            if items.len() != seq_len_usize {
                return None;
            }
            for it in items {
                if !elem_vals
                    .iter()
                    .any(|prev| self.native.eq(prev, it).ok() == Some(true))
                {
                    if elem_vals.len() >= 64 {
                        return None;
                    }
                    elem_vals.push(it.clone());
                }
            }
        }
        let base = elem_vals.len();
        if base == 0 || base.checked_pow(seq_len_u32) != Some(vals.len()) {
            return None;
        }
        let (univ, mask) = self.try_vals_as_bitset(&elem_vals)?;
        Some((field, univ, mask))
    }

    fn try_table_slices_rec_seq_bitset(
        &mut self,
        field: FieldId,
        slices: &[Vec<Value>],
    ) -> Option<(FieldId, super::super::value::UnivId, u64)> {
        let fname = self.fields.get(usize::from(field))?.to_string();
        let first = slices.first()?;
        let mut elem_vals = Vec::with_capacity(first.len());
        for rec in first {
            let fval = self.native.field(rec, &fname).ok()?;
            let items = fval.as_seq_slice()?;
            if items.len() != 1 {
                return None;
            }
            elem_vals.push(items[0].clone());
        }
        let base = elem_vals.len();
        if base == 0 {
            return None;
        }
        let (univ, mask) = self.try_vals_as_bitset(&elem_vals)?;
        let elem_set = Value::set(elem_vals);
        let mut expected = base;
        for (k, slice) in slices.iter().enumerate() {
            let seq_len = k + 1;
            if slice.len() != expected {
                return None;
            }
            for rec in slice {
                let fval = self.native.field(rec, &fname).ok()?;
                let items = fval.as_seq_slice()?;
                if items.len() != seq_len
                    || !items
                        .iter()
                        .all(|it| self.native.contains(&elem_set, it).ok() == Some(true))
                {
                    return None;
                }
            }
            expected = expected.checked_mul(base)?;
        }
        Some((field, univ, mask))
    }

    /// Zero-allocation check that `seq[off+1 .. off+len]` has every element in `(univ, mask)`.
    pub(super) fn emit_seq_slice_in_bitset(
        &mut self,
        seq_src: RecSliceSrc,
        (off_reg, len_reg): (Reg, Reg),
        (univ, mask): (super::super::value::UnivId, u64),
    ) -> Option<Reg> {
        let in_dom = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBool {
            dst: in_dom,
            val: true,
        })?;
        let set_id = self.intern_bitset(mask)?;
        let set_r = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBitset {
            dst: set_r,
            univ,
            id: set_id,
        })?;
        let one_r = self.alloc_reg()?;
        let lo_r = self.alloc_reg()?;
        let hi_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: one_r, imm: 1 })?;
        self.emit(Instr::IntBin {
            dst: lo_r,
            op: IntBinOp::Add,
            lhs: off_reg,
            rhs: one_r,
        })?;
        self.emit(Instr::IntBin {
            dst: hi_r,
            op: IntBinOp::Add,
            lhs: off_reg,
            rhs: len_reg,
        })?;
        let iter = self.alloc_iter()?;
        let idx_r = self.alloc_pinned_reg()?;
        self.emit(Instr::IterIntInit {
            iter,
            lo: lo_r,
            hi: hi_r,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterIntNext {
            iter,
            dst: idx_r,
            done: 0,
        })?;
        let fail_jmp = self.emit_seq_slice_bitset_step(seq_src, idx_r, set_r, univ)?;
        self.emit(Instr::Jump { target: head_pc })?;
        let fail_pc = self.cur_pc()?;
        self.patch_jump(fail_jmp, fail_pc)?;
        self.emit(Instr::LoadBool {
            dst: in_dom,
            val: false,
        })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some(in_dom)
    }

    fn emit_seq_slice_bitset_step(
        &mut self,
        seq_src: RecSliceSrc,
        idx_r: Reg,
        set_r: Reg,
        univ: super::super::value::UnivId,
    ) -> Option<u16> {
        let elem_r = self.alloc_reg()?;
        match seq_src {
            RecSliceSrc::Ref(seq) => {
                let saved_ref = self.next_ref;
                let er = self.alloc_ref()?;
                let ok = self
                    .emit(Instr::BorrowIndex {
                        dst: er,
                        base: seq,
                        key: idx_r,
                    })
                    .and_then(|_| {
                        self.emit(Instr::RefUnboxScalar {
                            dst: elem_r,
                            src: er,
                        })
                    });
                self.next_ref = saved_ref;
                ok?;
            }
            RecSliceSrc::Reg(seq) => {
                self.emit(Instr::BoxIndex {
                    dst: elem_r,
                    target: seq,
                    key: idx_r,
                })?;
            }
        }
        let bit_ok = self.alloc_reg()?;
        self.emit(Instr::BitsetTestBit {
            dst: bit_ok,
            set: set_r,
            elem: elem_r,
            univ,
            negate: false,
        })?;
        self.emit(Instr::JumpIfFalse {
            cond: bit_ok,
            target: 0,
        })
    }

    pub(super) fn emit_domain_membership(&mut self, hdom: &HoistDomain, w_reg: Reg) -> Option<Reg> {
        let in_dom = self.alloc_reg()?;
        match hdom {
            HoistDomain::IntRange { lo, hi } => {
                let lo_r = self.alloc_reg()?;
                let hi_r = self.alloc_reg()?;
                self.emit(Instr::LoadInt {
                    dst: lo_r,
                    imm: *lo,
                })?;
                self.emit(Instr::LoadInt {
                    dst: hi_r,
                    imm: *hi,
                })?;
                self.emit(Instr::IntInRange {
                    dst: in_dom,
                    val: w_reg,
                    lo: lo_r,
                    hi: hi_r,
                })?;
                Some(in_dom)
            }
            HoistDomain::Dom { vals, .. } => self.emit_const_dom_membership(in_dom, w_reg, vals),
            HoistDomain::Table {
                low,
                idx_reg,
                slices,
                ..
            } => {
                if let Some((field, univ, mask)) = self.try_table_rec_seq_bitset(hdom) {
                    return self.emit_rec_bitset_domain_membership(
                        in_dom,
                        w_reg,
                        (field, *idx_reg),
                        (univ, mask),
                    );
                }
                self.emit_table_domain_membership(in_dom, w_reg, *low, *idx_reg, slices)
            }
        }
    }

    fn emit_rec_bitset_domain_membership(
        &mut self,
        in_dom: Reg,
        w_reg: Reg,
        (field, expected_len): (FieldId, Reg),
        (univ, mask): (super::super::value::UnivId, u64),
    ) -> Option<Reg> {
        let seq_r = self.alloc_pinned_reg()?;
        self.emit(Instr::BoxField {
            dst: seq_r,
            target: w_reg,
            field,
        })?;
        let seq_len = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst: seq_len,
            target: seq_r,
        })?;
        let len_ok = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst: len_ok,
            lhs: seq_len,
            rhs: expected_len,
            negate: false,
        })?;
        self.emit(Instr::LoadBool {
            dst: in_dom,
            val: false,
        })?;
        let bad_len = self.emit(Instr::JumpIfFalse {
            cond: len_ok,
            target: 0,
        })?;
        let zero_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: zero_r,
            imm: 0,
        })?;
        let elem_ok = self.emit_seq_slice_in_bitset(
            RecSliceSrc::Reg(seq_r),
            (zero_r, seq_len),
            (univ, mask),
        )?;
        self.emit(Instr::Move {
            dst: in_dom,
            src: elem_ok,
        })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(bad_len, end_pc)?;
        Some(in_dom)
    }

    fn emit_const_dom_membership(
        &mut self,
        in_dom: Reg,
        w_reg: Reg,
        vals: &[Value],
    ) -> Option<Reg> {
        if let Some((univ, bits)) = self.try_vals_as_bitset(vals) {
            let id = self.intern_bitset(bits)?;
            let set_r = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: set_r,
                univ,
                id,
            })?;
            self.emit(Instr::BitsetTestBit {
                dst: in_dom,
                set: set_r,
                elem: w_reg,
                univ,
                negate: false,
            })?;
            return Some(in_dom);
        }
        let set_id = self.intern_const(Value::set(vals.iter().cloned()))?;
        let saved_ref = self.next_ref;
        let set_ref = self.alloc_ref()?;
        let ok = self
            .emit(Instr::BorrowConst {
                dst: set_ref,
                id: set_id,
            })
            .and_then(|_| {
                self.emit(Instr::RefSetContains {
                    dst: in_dom,
                    set: set_ref,
                    elem: w_reg,
                    negate: false,
                })
            });
        self.next_ref = saved_ref;
        ok?;
        Some(in_dom)
    }

    fn emit_table_domain_membership(
        &mut self,
        in_dom: Reg,
        w_reg: Reg,
        low: i32,
        idx_reg: Reg,
        slices: &[Vec<Value>],
    ) -> Option<Reg> {
        let mut done_jmps = Vec::with_capacity(slices.len());
        let saved_ref = self.next_ref;
        for (k, slice) in slices.iter().enumerate() {
            let k_val = low.checked_add(i32::try_from(k).ok()?)?;
            let k_reg = self.alloc_reg()?;
            let eq_reg = self.alloc_reg()?;
            self.emit(Instr::LoadInt {
                dst: k_reg,
                imm: k_val,
            })?;
            self.emit(Instr::ValEq {
                dst: eq_reg,
                lhs: idx_reg,
                rhs: k_reg,
                negate: false,
            })?;
            let skip = self.emit(Instr::JumpIfFalse {
                cond: eq_reg,
                target: 0,
            })?;
            let set_id = self.intern_const(Value::set(slice.iter().cloned()))?;
            let set_ref = self.alloc_ref()?;
            let ok = self
                .emit(Instr::BorrowConst {
                    dst: set_ref,
                    id: set_id,
                })
                .and_then(|_| {
                    self.emit(Instr::RefSetContains {
                        dst: in_dom,
                        set: set_ref,
                        elem: w_reg,
                        negate: false,
                    })
                });
            self.next_ref = saved_ref;
            ok?;
            done_jmps.push(self.emit(Instr::Jump { target: 0 })?);
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip, next_pc)?;
        }
        self.emit(Instr::Deopt)?;
        let after_pc = self.cur_pc()?;
        for j in done_jmps {
            self.patch_jump(j, after_pc)?;
        }
        Some(in_dom)
    }

    pub(super) fn emit_witness_consequent(
        &mut self,
        (is_forall, var, mark): (bool, &'src str, u8),
        real_local: &LocalVal<'ast, 'src>,
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
    ) -> Option<u16> {
        if let Some(cons) = consequent {
            let local_len = self.locals.len();
            self.locals.push((var, real_local.clone()));
            let res = self.compile_expr(cons, scope, primed);
            self.locals.truncate(local_len);
            let (br, _) = res?;
            let j = if is_forall {
                self.emit(Instr::JumpIfFalse {
                    cond: br,
                    target: 0,
                })?
            } else {
                self.emit(Instr::JumpIfTrue {
                    cond: br,
                    target: 0,
                })?
            };
            self.reclaim_temps(mark);
            Some(j)
        } else {
            self.emit(Instr::Jump { target: 0 })
        }
    }

    fn finish_witness_narrowed(
        &mut self,
        (is_forall, dst, mark): (bool, Reg, u8),
        (short_jmp, not_in_dom, eq_idx): (u16, u16, usize),
        (prefix_fails, suffix_fails, dep_fails): (&[u16], &[u16], &[u16]),
        (dep, witness_count, shape): (&[FlatConjunct<'ast, 'src>], usize, ElemShape),
    ) -> Option<(Reg, RegTy)> {
        let mut end_jumps = vec![self.emit(Instr::Jump { target: 0 })?];
        let short_pc = self.cur_pc()?;
        self.patch_jump(short_jmp, short_pc)?;
        self.emit(Instr::LoadBool {
            dst,
            val: !is_forall,
        })?;
        end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
        if eq_idx > 0 {
            let nid_pc = self.cur_pc()?;
            self.patch_jump(not_in_dom, nid_pc)?;
            for c in &dep[..eq_idx] {
                self.emit_conjunct_witness(c, shape)?;
                self.reclaim_temps(mark);
            }
            end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
        }
        if !suffix_fails.is_empty() && witness_count > 0 {
            let wit_pc = self.cur_pc()?;
            for &j in suffix_fails {
                self.patch_jump(j, wit_pc)?;
            }
            for c in &dep[..witness_count] {
                self.emit_conjunct_witness(c, shape)?;
                self.reclaim_temps(mark);
            }
        }
        let end_pc = self.cur_pc()?;
        if eq_idx == 0 {
            self.patch_jump(not_in_dom, end_pc)?;
        }
        if suffix_fails.is_empty() || witness_count == 0 {
            for &j in suffix_fails {
                self.patch_jump(j, end_pc)?;
            }
        }
        for &j in prefix_fails.iter().chain(dep_fails.iter()) {
            self.patch_jump(j, end_pc)?;
        }
        for j in end_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some((dst, RegTy::Bool))
    }
}

fn is_pure_total_witness_rhs(expr: &Expr<'_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::String(_)
        | ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Postfix { operator, operand } if operator.kind == OperatorKind::Prime => {
            is_pure_total_witness_rhs(operand)
        }
        _ => false,
    }
}
