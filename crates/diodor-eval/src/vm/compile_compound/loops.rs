//! Loop opening, AST unwrapping, action/multi-bound lowering, and set-filter
//! resolution for the Tier 2 register bytecode VM.

mod ast_loops;
mod guards;
mod member_loop;
mod multi_bounds;
mod multi_plan;
mod powerset_bitset;
mod powerset_dyn;

use std::rc::Rc;

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::{Kind, Value};

use crate::environment::Scope;

use super::super::compile::{ElemShape, LocalVal, RegTy, SeqLenSpec, VmCompiler, strip_group};
use super::super::ir::Instr;
use super::super::value::SetUse;
use super::super::value::{Reg, UnivId};
use super::{LoopHandle, UnwrappedAst};

pub(in crate::vm) use guards::exprs_structurally_eq;
pub(super) use guards::{classify_rec_single_seq, classify_scalar_value};

pub(super) const MAX_PARAM_TABLE_SPAN: i64 = 16;
pub(super) const MAX_PARAM_TABLE_ELEMS: usize = 256;

pub(super) type ParamConstTable = (i32, Reg, Vec<Vec<Value>>, Option<ElemShape>);

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Open a loop over `domain` in exact `Enumeration::Bindings` order.
    pub(super) fn emit_loop_open(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let dom = strip_group(domain);
        if let Some((lo_e, hi_e, rs, rp)) = self.match_range_expr(dom, scope, primed) {
            return self.open_int_range_loop(lo_e, hi_e, &rs, rp);
        }
        if let ExprKind::Prefix { operator, operand } = &dom.kind {
            if operator.kind == OperatorKind::Domain {
                return self.open_domain_seq_loop(operand, scope, primed);
            }
            if operator.kind == OperatorKind::PowerSet {
                return self.try_open_powerset_loop(operand, None, scope, primed);
            }
        }
        if let Some(opened) = self.try_open_powerset_diff_loop(dom, scope, primed) {
            return Some(opened);
        }
        if let Some(vals) = self.try_materialize_const_domain(dom, scope) {
            return if let Some((u, mask)) = self.try_vals_as_bitset(&vals) {
                self.open_const_bitset_loop(u, mask)
            } else {
                self.open_const_dom_loop(vals)
            };
        }
        if let Some(opened) = self
            .open_param_const_table_loop(dom, scope)
            .or_else(|| self.try_open_set_diff_singleton_loop(dom, scope, primed))
        {
            return Some(opened);
        }
        if let Some(opened) = self.open_ref_set_loop(dom, scope, primed) {
            return Some(opened);
        }
        if let Some(filter) = self.resolve_set_filter(dom, scope, primed) {
            let saved = std::mem::replace(&mut self.locals, filter.snap.to_vec());
            let opened = self.try_open_record_field_filter(&filter);
            self.locals = saved;
            if let Some(opened) = opened {
                return Some(opened);
            }
        }
        let before = std::mem::replace(&mut self.set_use, SetUse::Elements);
        let compiled = self.compile_expr(dom, scope, primed);
        self.set_use = before;
        let (set_reg, sty) = compiled?;
        let iter = self.alloc_iter()?;
        let dst = self.alloc_pinned_reg()?;
        if let RegTy::Bitset(univ) = sty {
            self.emit(Instr::IterBitsetInit { iter, set: set_reg })?;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterBitsetNext { iter, dst, done: 0 })?;
            return Some((LoopHandle::Bitset { reg: dst, univ }, head_pc, done_jmp));
        }
        let unordered = self.take_unordered_set_iter();
        self.emit(Instr::IterSetInitBox {
            iter,
            src: set_reg,
            unordered,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterSetNextBox { iter, dst, done: 0 })?;
        Some((LoopHandle::Boxed { reg: dst }, head_pc, done_jmp))
    }

    fn open_ref_set_loop(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let saved_ref = self.next_ref;
        if let Some(src_ref) = self.try_compile_ref(dom, scope, primed)
            && let Some(set_iter) = self.alloc_set_iter()
            && let Some(elem_slot) = self.alloc_ref()
        {
            let unordered = self.take_unordered_set_iter();
            self.emit(Instr::IterSetInit {
                iter: set_iter,
                src: src_ref,
                unordered,
            })?;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterSetNextRef {
                iter: set_iter,
                dst: elem_slot,
                done: 0,
            })?;
            return Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp));
        }
        self.next_ref = saved_ref;
        None
    }

    fn try_open_powerset_diff_loop(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &dom.kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::SetDifference {
            return None;
        }
        let ExprKind::Prefix {
            operator: ps_op,
            operand,
        } = &strip_group(left).kind
        else {
            return None;
        };
        if ps_op.kind != OperatorKind::PowerSet {
            return None;
        }
        let ExprKind::Set(items) = &strip_group(right).kind else {
            return None;
        };
        let [excl_expr] = items.as_slice() else {
            return None;
        };
        self.try_open_powerset_loop(operand, Some(excl_expr), scope, primed)
    }

    fn try_open_powerset_loop(
        &mut self,
        operand: &'ast Expr<'src>,
        excl_expr: Option<&'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (set_reg, sty) = self.compile_expr(operand, scope, primed)?;
        let excl_reg = if let Some(excl) = excl_expr {
            let RegTy::Bitset(univ) = sty else {
                return None;
            };
            let er = self.try_compile_set_as_bitset(excl, univ, scope, primed, 0)?;
            let pinned = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: pinned,
                src: er,
            })?;
            Some(pinned)
        } else {
            None
        };
        let iter = self.alloc_iter()?;
        let dst = self.alloc_pinned_reg()?;
        self.emit(Instr::IterPowerSetInit { iter, src: set_reg })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterPowerSetNext { iter, dst, done: 0 })?;
        if let Some(er) = excl_reg {
            let mark = self.next_reg;
            let eq = self.alloc_reg()?;
            self.emit(Instr::ValEq {
                dst: eq,
                lhs: dst,
                rhs: er,
                negate: false,
            })?;
            self.emit(Instr::JumpIfTrue {
                cond: eq,
                target: head_pc,
            })?;
            self.reclaim_temps(mark);
        }
        let handle = match sty {
            RegTy::Bitset(univ) => LoopHandle::BitsetPowerSet { reg: dst, univ },
            _ => LoopHandle::Boxed { reg: dst },
        };
        Some((handle, head_pc, done_jmp))
    }

    fn try_open_set_diff_singleton_loop(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &dom.kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::SetDifference {
            return None;
        }
        let ExprKind::Set(items) = &strip_group(right).kind else {
            return None;
        };
        let [excl_expr] = items.as_slice() else {
            return None;
        };
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_set_iter,
        );
        let res = self.emit_set_diff_singleton_loop(left, excl_expr, scope, primed);
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_set_iter = saved.4;
        }
        res
    }

    fn emit_set_diff_singleton_loop(
        &mut self,
        left: &'ast Expr<'src>,
        excl_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let src_ref = self.try_compile_ref(left, scope, primed)?;
        let set_iter = self.alloc_set_iter()?;
        let elem_slot = self.alloc_ref()?;
        let (excl_tmp, _) = self.compile_expr(excl_expr, scope, primed)?;
        let excl_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: excl_reg,
            src: excl_tmp,
        })?;
        let unordered = self.take_unordered_set_iter();
        self.emit(Instr::IterSetInit {
            iter: set_iter,
            src: src_ref,
            unordered,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterSetNextRef {
            iter: set_iter,
            dst: elem_slot,
            done: 0,
        })?;
        let mark = self.next_reg;
        let eq = self.alloc_reg()?;
        self.emit(Instr::RefEqVal {
            dst: eq,
            lhs: elem_slot,
            rhs: excl_reg,
            negate: false,
        })?;
        self.emit(Instr::JumpIfTrue {
            cond: eq,
            target: head_pc,
        })?;
        self.reclaim_temps(mark);
        Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp))
    }

    pub(super) fn open_int_range_loop(
        &mut self,
        lo_e: &'ast Expr<'src>,
        hi_e: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let const_range = self
            .try_eval_const(lo_e, scope)
            .and_then(|v| v.as_int())
            .zip(self.try_eval_const(hi_e, scope).and_then(|v| v.as_int()))
            .and_then(|(lo, hi)| {
                if hi < lo || hi == i32::MAX {
                    return None;
                }
                let span = i64::from(hi) - i64::from(lo) + 1;
                (1..=64)
                    .contains(&span)
                    .then(|| (lo, u8::try_from(span).ok()))
            })
            .and_then(|(lo, len)| Some((lo, len?)));
        let (lo, _) = self.compile_expr(lo_e, scope, primed)?;
        let (hi, _) = self.compile_expr(hi_e, scope, primed)?;
        let iter = self.alloc_iter()?;
        let reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterIntInit { iter, lo, hi })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterIntNext {
            iter,
            dst: reg,
            done: 0,
        })?;
        Some((LoopHandle::Int { reg, const_range }, head_pc, done_jmp))
    }

    pub(super) fn open_domain_seq_loop(
        &mut self,
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (len_reg, _) = self.compile_len(operand, scope, primed)?;
        let lo_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: lo_reg,
            imm: 1,
        })?;
        let iter = self.alloc_iter()?;
        let reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterIntInit {
            iter,
            lo: lo_reg,
            hi: len_reg,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterIntNext {
            iter,
            dst: reg,
            done: 0,
        })?;
        Some((
            LoopHandle::Int {
                reg,
                const_range: None,
            },
            head_pc,
            done_jmp,
        ))
    }

    pub(super) fn try_vals_as_bitset(&mut self, vals: &[Value]) -> Option<(UnivId, u64)> {
        if vals.is_empty() || vals.len() > 64 {
            return None;
        }
        let set = Value::set(vals.to_vec());
        self.intern_universe(&set)
    }

    pub(super) fn open_const_bitset_loop(
        &mut self,
        univ: UnivId,
        bits: u64,
    ) -> Option<(LoopHandle, u16, u16)> {
        let id = self.intern_bitset(bits)?;
        let sreg = self.alloc_reg()?;
        self.emit(Instr::LoadBitset {
            dst: sreg,
            univ,
            id,
        })?;
        let iter = self.alloc_iter()?;
        let reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterBitsetInit { iter, set: sreg })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterBitsetNext {
            iter,
            dst: reg,
            done: 0,
        })?;
        Some((LoopHandle::Bitset { reg, univ }, head_pc, done_jmp))
    }

    pub(super) fn open_const_dom_loop(
        &mut self,
        vals: Vec<Value>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let len = if vals.len() <= 64 {
            u8::try_from(vals.len()).unwrap_or(0)
        } else {
            0
        };
        let shape = self.infer_domain_shape(&vals);
        let subset_univ = self.infer_subset_univ(&vals);
        let dom = self.intern_const_domain(vals)?;
        let iter = self.alloc_iter()?;
        let slot = self.alloc_ref()?;
        if let Some(sh) = shape {
            self.ref_shapes.push((slot, sh));
        }
        if let Some(u) = subset_univ {
            self.ref_subset_univs.push((slot, u));
        }
        self.emit(Instr::IterConstInit { iter, dom })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterConstNextRef {
            iter,
            dst: slot,
            done: 0,
        })?;
        Some((LoopHandle::ConstRef { slot, iter, len }, head_pc, done_jmp))
    }

    pub(super) fn try_materialize_param_const_table(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<ParamConstTable> {
        let bounds = self.int_loop_bounds.clone();
        for (outer_var, idx_reg, lo, hi) in bounds.into_iter().rev() {
            if let Some(slices) = self.materialize_slices_for_int_var(dom, scope, outer_var, lo, hi)
            {
                let shape = self.infer_table_shape(&slices, lo, idx_reg);
                return Some((lo, idx_reg, slices, shape));
            }
        }
        None
    }

    pub(super) fn materialize_slices_for_int_var(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        outer_var: &'src str,
        lo: i32,
        hi: i32,
    ) -> Option<Vec<Vec<Value>>> {
        if lo > hi || hi == i32::MAX {
            return None;
        }
        let span = i64::from(hi) - i64::from(lo) + 1;
        if span <= 0 || span > MAX_PARAM_TABLE_SPAN {
            return None;
        }
        let mut slices = Vec::with_capacity(usize::try_from(span).ok()?);
        let mut total = 0_usize;
        let saved_len = self.locals.len();
        for k in lo..=hi {
            self.locals.truncate(saved_len);
            self.locals
                .push((outer_var, LocalVal::Const(Value::int(k))));
            let Some(vals) = self.try_materialize_const_domain(dom, scope) else {
                self.locals.truncate(saved_len);
                return None;
            };
            total = total.checked_add(vals.len())?;
            if total > MAX_PARAM_TABLE_ELEMS {
                self.locals.truncate(saved_len);
                return None;
            }
            slices.push(vals);
        }
        self.locals.truncate(saved_len);
        Some(slices)
    }

    pub(super) fn open_param_const_table_loop(
        &mut self,
        dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (lo, idx_reg, slices, shape) = self.try_materialize_param_const_table(dom, scope)?;
        let table = self.intern_const_domain_table(lo, slices)?;
        let iter = self.alloc_iter()?;
        let slot = self.alloc_ref()?;
        if let Some(sh) = shape {
            self.ref_shapes.push((slot, sh));
        }
        self.emit(Instr::IterConstTableInit {
            iter,
            table,
            idx: idx_reg,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterConstNextRef {
            iter,
            dst: slot,
            done: 0,
        })?;
        Some((
            LoopHandle::ConstRef { slot, iter, len: 0 },
            head_pc,
            done_jmp,
        ))
    }

    fn infer_subset_univ(&self, vals: &[Value]) -> Option<UnivId> {
        if vals.is_empty() || !vals.iter().all(|v| v.kind() == Kind::Set) {
            return None;
        }
        for (idx, u) in self.universes.iter().enumerate() {
            if vals
                .iter()
                .all(|v| u.value_to_mask(v, &self.atoms).is_some())
            {
                return UnivId::try_from(idx).ok();
            }
        }
        None
    }

    pub(super) fn infer_domain_shape(&mut self, vals: &[Value]) -> Option<ElemShape> {
        let first = vals.first()?;
        if let Some(cls) = classify_scalar_value(first) {
            return vals
                .iter()
                .all(|v| classify_scalar_value(v) == Some(cls))
                .then_some(ElemShape::Scalar(cls));
        }
        let (fname, len, elem) = classify_rec_single_seq(first)?;
        for v in &vals[1..] {
            let (f2, l2, e2) = classify_rec_single_seq(v)?;
            if f2 != fname || l2 != len || e2 != elem {
                return None;
            }
        }
        let fid = self.intern_field(&fname)?;
        Some(ElemShape::RecordSingleSeq {
            field: fid,
            len: SeqLenSpec::Const(len),
            elem,
        })
    }

    pub(super) fn infer_table_shape(
        &mut self,
        slices: &[Vec<Value>],
        low: i32,
        idx_reg: Reg,
    ) -> Option<ElemShape> {
        let first_slice = slices.iter().find(|s| !s.is_empty())?;
        if let Some(cls) = classify_scalar_value(&first_slice[0]) {
            let all_match = slices
                .iter()
                .flatten()
                .all(|v| classify_scalar_value(v) == Some(cls));
            return all_match.then_some(ElemShape::Scalar(cls));
        }
        let (fname, first_len, elem) = classify_rec_single_seq(&first_slice[0])?;
        let mut all_const_len = true;
        let mut all_match_idx = true;
        for (off, slice) in slices.iter().enumerate() {
            let k = low.checked_add(i32::try_from(off).ok()?)?;
            for v in slice {
                let (f2, l2, e2) = classify_rec_single_seq(v)?;
                if f2 != fname || e2 != elem {
                    return None;
                }
                if l2 != first_len {
                    all_const_len = false;
                }
                if l2 != k {
                    all_match_idx = false;
                }
            }
        }
        let len_spec = if all_match_idx {
            SeqLenSpec::Reg(idx_reg)
        } else if all_const_len {
            SeqLenSpec::Const(first_len)
        } else {
            return None;
        };
        let fid = self.intern_field(&fname)?;
        Some(ElemShape::RecordSingleSeq {
            field: fid,
            len: len_spec,
            elem,
        })
    }

    pub(super) fn bind_loop_var(&mut self, var: &'src str, handle: &LoopHandle) {
        let val = match *handle {
            LoopHandle::Int { reg, .. } => LocalVal::Reg(reg, RegTy::Int),
            LoopHandle::BitsetPowerSet { reg, univ } => LocalVal::Reg(reg, RegTy::Bitset(univ)),
            LoopHandle::Bitset { reg, .. } | LoopHandle::Boxed { reg } => {
                LocalVal::Reg(reg, RegTy::Any)
            }
            LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => LocalVal::Ref(slot),
        };
        self.locals.push((var, val));
    }

    pub(super) fn maybe_negate(&mut self, reg: Reg, negate: bool) -> Option<(Reg, RegTy)> {
        if !negate {
            return Some((reg, RegTy::Bool));
        }
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoolNot { dst, src: reg })?;
        Some((dst, RegTy::Bool))
    }

    pub(in crate::vm) fn unwrap_ast_expr(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> UnwrappedAst<'ast, 'src> {
        let mut cur_expr = strip_group(expr);
        let mut cur_scope = scope.clone();
        let mut cur_snap = self.snapshot_locals();
        let mut cur_primed = primed;
        let mut hops = 0_usize;
        while hops < 8 {
            hops += 1;
            let ExprKind::Identifier(name) = cur_expr.kind else {
                break;
            };
            let found = cur_snap
                .iter()
                .rev()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v);
            let Some(LocalVal::Ast {
                expr: inner,
                scope: s,
                snap,
                primed: p,
                ..
            }) = found
            else {
                break;
            };
            cur_expr = strip_group(inner);
            cur_scope = s.clone();
            cur_primed = cur_primed || *p;
            cur_snap = Rc::clone(snap);
        }
        (cur_expr, cur_scope, cur_snap, cur_primed)
    }

    pub(super) fn open_action_loop(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        if let Some(filter) = self.resolve_set_filter(domain, scope, primed) {
            let saved_code = self.code.len();
            let saved_regs = self.next_reg;
            let saved_ref = self.next_ref;
            let saved_set_iter = self.next_set_iter;
            let saved_iter = self.next_iter;
            if let Some(fused) = self.open_fused_filter_chain(&filter, 0) {
                return Some(fused);
            }
            self.code.truncate(saved_code);
            self.next_reg = saved_regs;
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            self.next_iter = saved_iter;
        }
        self.emit_loop_open(domain, scope, primed)
    }
}
