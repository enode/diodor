//! Set membership, subset, and binary set-operation lowering for the Tier 2
//! register bytecode VM.

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::{Kind, Value};

use crate::builtins::Builtin;
use crate::environment::{Scope, Target};

use super::super::compile::{LocalVal, RegTy, VmCompiler, fits_mask, strip_group};
use super::super::ir::{BitsetBinOp, Instr, SymSetKind};
use super::super::value::{RefSlot, Reg};
use super::{LoopHandle, ResolvedFilter};

type ResolvedSymSet<'ast, 'src> = (SymSetKind, Vec<(&'ast Expr<'src>, Scope<'ast, 'src>, bool)>);

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_expr: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let set_stripped = strip_group(set_expr);
        if let ExprKind::Prefix { operator, operand } = &set_stripped.kind
            && operator.kind == OperatorKind::PowerSet
        {
            let (res, _) = self.compile_subset(elem_expr, operand, false, scope, primed)?;
            return self.maybe_negate(res, negate);
        }
        if let Some(filter) = self.resolve_set_filter(set_stripped, scope, primed) {
            return self.compile_member_filter(elem_expr, &filter, negate, scope, primed);
        }
        if let Some((lo_e, hi_e, rs, rp)) = self.match_range_expr(set_stripped, scope, primed) {
            let (val, _) = self.compile_expr(elem_expr, scope, primed)?;
            let (lo, _) = self.compile_expr(lo_e, &rs, rp)?;
            let (hi, _) = self.compile_expr(hi_e, &rs, rp)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::IntInRange { dst, val, lo, hi })?;
            return self.maybe_negate(dst, negate);
        }
        if let Some(res) =
            self.try_compile_special_membership(elem_expr, set_stripped, negate, scope, primed)
        {
            return Some(res);
        }
        if let ExprKind::Tuple(items) = &strip_group(elem_expr).kind
            && let [a_expr, b_expr] = items.as_slice()
        {
            return self.compile_pair_membership(
                a_expr,
                b_expr,
                set_stripped,
                negate,
                scope,
                primed,
            );
        }
        let (elem, _) = self.compile_expr(elem_expr, scope, primed)?;
        let (set, sty) = self.compile_expr(set_stripped, scope, primed)?;
        let dst = self.alloc_reg()?;
        let instr = match sty {
            RegTy::Bitset(univ) => Instr::BitsetTestBit {
                dst,
                set,
                elem,
                univ,
                negate,
            },
            _ => Instr::SetContains {
                dst,
                set,
                elem,
                negate,
            },
        };
        self.emit(instr)?;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_special_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        self.try_compile_symbolic_membership(elem_expr, set_stripped, negate, scope, primed)
            .or_else(|| {
                self.try_compile_bitset_table_membership(
                    elem_expr,
                    set_stripped,
                    negate,
                    scope,
                    primed,
                )
            })
            .or_else(|| {
                self.try_compile_type_set_membership(elem_expr, set_stripped, negate, scope, primed)
            })
            .or_else(|| {
                self.try_compile_lazy_loop_bitset_membership(
                    elem_expr,
                    set_stripped,
                    negate,
                    scope,
                    primed,
                )
            })
            .or_else(|| {
                self.try_compile_parent_memo_membership(
                    elem_expr,
                    set_stripped,
                    negate,
                    scope,
                    primed,
                )
            })
            .or_else(|| {
                self.try_compile_ref_membership(elem_expr, set_stripped, negate, scope, primed)
            })
    }

    fn compile_pair_membership(
        &mut self,
        a_expr: &'ast Expr<'src>,
        b_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (first, _) = self.compile_expr(a_expr, scope, primed)?;
        let (second, _) = self.compile_expr(b_expr, scope, primed)?;
        let (set, _) = self.compile_expr(set_stripped, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SetContainsPair {
            dst,
            set,
            first,
            second,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_lazy_loop_bitset_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.loop_depth != 1 || self.locals.len() != 1 || primed {
            return None;
        }
        let outer_var = self.outer_loop_var?;
        let univ = self.outer_loop_univ?;
        if !matches!(&strip_group(elem_expr).kind, ExprKind::Identifier(n) if *n == outer_var)
            || self.try_eval_const(set_stripped, scope).is_some()
            || !crate::relation::compiled::expr_avoids_names(set_stripped, &[outer_var])
        {
            return None;
        }
        let LocalVal::Reg(elem_reg, _) = self.lookup_local(outer_var)? else {
            return None;
        };
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
            self.next_lazy_bit,
        );
        let compiled =
            self.emit_lazy_loop_bitset_test((elem_reg, univ, negate), set_stripped, scope, primed);
        if compiled.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
            self.next_lazy_bit = saved.6;
        }
        compiled
    }

    fn emit_lazy_loop_bitset_test(
        &mut self,
        (elem_reg, univ, negate): (Reg, super::super::value::UnivId, bool),
        set_stripped: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let pinned = self.emit_lazy_boxed_as_bitset(set_stripped, univ, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BitsetTestBit {
            dst,
            set: pinned,
            elem: elem_reg,
            univ,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn emit_lazy_boxed_as_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let bit = self.alloc_lazy_bit()?;
        let pinned = self.alloc_pinned_reg()?;
        let mark = self.next_reg;
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        let (sreg, sty) = self.compile_expr(expr, scope, primed)?;
        if sty == RegTy::Bitset(univ) {
            self.emit(Instr::Move {
                dst: pinned,
                src: sreg,
            })?;
        } else {
            self.emit(Instr::BoxToBitset {
                dst: pinned,
                src: sreg,
                univ,
            })?;
        }
        self.emit(Instr::MarkLazyDone { bit })?;
        self.reclaim_temps(mark);
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
        Some(pinned)
    }

    fn try_compile_ref_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let Some(set_ref) = self.try_compile_ref(set_stripped, scope, primed) else {
            self.next_ref = saved_ref;
            return None;
        };
        if let Some(res) =
            self.try_compile_ref_pair_membership(elem_expr, set_ref, negate, scope, primed)
        {
            self.next_ref = saved_ref;
            return Some(res);
        }
        let elem_ref = self.try_compile_ref(elem_expr, scope, primed);
        let dst = self.alloc_reg()?;
        if let Some(er) = elem_ref {
            self.emit(Instr::RefSetContainsRef {
                dst,
                set: set_ref,
                elem: er,
                negate,
            })?;
        } else {
            let (er, _) = self.compile_expr(elem_expr, scope, primed)?;
            self.emit(Instr::RefSetContains {
                dst,
                set: set_ref,
                elem: er,
                negate,
            })?;
        }
        self.next_ref = saved_ref;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_ref_pair_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_ref: RefSlot,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let ExprKind::Tuple(items) = &strip_group(elem_expr).kind else {
            return None;
        };
        let [a_expr, b_expr] = items.as_slice() else {
            return None;
        };
        let ref_mark = self.next_ref;
        let dst = self.alloc_reg()?;
        if let Some(a_ref) = self.try_compile_ref(a_expr, scope, primed)
            && let Some(b_ref) = self.try_compile_ref(b_expr, scope, primed)
        {
            self.emit(Instr::RefSetContainsPairRef {
                dst,
                set: set_ref,
                first: a_ref,
                second: b_ref,
                negate,
            })?;
            self.next_ref = ref_mark;
            return Some((dst, RegTy::Bool));
        }
        self.next_ref = ref_mark;
        let (first, _) = self.compile_expr(a_expr, scope, primed)?;
        let (second, _) = self.compile_expr(b_expr, scope, primed)?;
        self.emit(Instr::RefSetContainsPair {
            dst,
            set: set_ref,
            first,
            second,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn try_compile_symbolic_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let resolved = self.resolve_symbolic_set(set_stripped, scope, primed, 0)?;
        let (val, _) = self.compile_expr(elem_expr, scope, primed)?;
        self.compile_reg_in_resolved_sym(val, &resolved, negate)
    }

    pub(super) fn try_compile_reg_in_symbolic_set(
        &mut self,
        val: Reg,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let resolved = self.resolve_symbolic_set(set_stripped, scope, primed, 0)?;
        self.compile_reg_in_resolved_sym(val, &resolved, negate)
    }

    fn resolve_symbolic_set(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<ResolvedSymSet<'ast, 'src>> {
        if depth > 6 {
            return None;
        }
        let stripped = strip_group(expr);
        if let ExprKind::Binary {
            left,
            operator,
            right,
        } = &stripped.kind
            && operator.kind == OperatorKind::SetDifference
        {
            let (kind, mut excls) = self.resolve_symbolic_set(left, scope, primed, depth + 1)?;
            if !matches!(kind, SymSetKind::Int | SymSetKind::Nat) {
                return None;
            }
            excls.push((right, scope.clone(), primed));
            return Some((kind, excls));
        }
        let (name, slot) = match &stripped.kind {
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot)),
            ExprKind::Identifier(name) => (*name, None),
            _ => return None,
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        match op.target {
            Target::Builtin(Builtin::Int) => Some((SymSetKind::Int, Vec::new())),
            Target::Builtin(Builtin::Nat) => Some((SymSetKind::Nat, Vec::new())),
            Target::Builtin(Builtin::String) => Some((SymSetKind::String, Vec::new())),
            Target::Definition { parameters, body } if parameters.len() == 0 => {
                self.resolve_symbolic_set(body, &op.scope, primed, depth + 1)
            }
            _ => None,
        }
    }

    fn compile_reg_in_resolved_sym(
        &mut self,
        val: Reg,
        (kind, excls): &ResolvedSymSet<'ast, 'src>,
        negate: bool,
    ) -> Option<(Reg, RegTy)> {
        if excls.is_empty() {
            let dst = self.alloc_reg()?;
            self.emit(Instr::CheckSymSet {
                dst,
                val,
                kind: *kind,
                negate,
            })?;
            return Some((dst, RegTy::Bool));
        }
        // Only support pure/constant exclusion sets so evaluation order & set-type checks are exact.
        let mut excl_vals = Vec::with_capacity(excls.len());
        for (ex_expr, ex_scope, _) in excls {
            let v = self.try_eval_const(ex_expr, ex_scope)?;
            if v.kind() != Kind::Set {
                return None;
            }
            excl_vals.push(v);
        }
        let dst = self.alloc_reg()?;
        self.emit(Instr::CheckSymSet {
            dst,
            val,
            kind: *kind,
            negate: false,
        })?;
        let mut fail_jmps = Vec::with_capacity(excl_vals.len());
        for excl in &excl_vals {
            fail_jmps.push(self.emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            })?);
            self.emit_not_in_const_set(dst, val, excl)?;
        }
        let end_pc = self.cur_pc()?;
        for j in fail_jmps {
            self.patch_jump(j, end_pc)?;
        }
        self.maybe_negate(dst, negate)
    }

    fn emit_not_in_const_set(&mut self, dst: Reg, val: Reg, set: &Value) -> Option<()> {
        if let Some(raw) = set.explicit_set_raw()
            && let [single] = raw
        {
            let (sreg, _) = self.emit_const_value(single)?;
            self.emit(Instr::ValEq {
                dst,
                lhs: val,
                rhs: sreg,
                negate: true,
            })?;
            return Some(());
        }
        let saved_ref = self.next_ref;
        let set_ref = self.emit_borrow_const(set)?;
        self.emit(Instr::RefSetContains {
            dst,
            set: set_ref,
            elem: val,
            negate: true,
        })?;
        self.next_ref = saved_ref;
        Some(())
    }

    pub(super) fn compile_reg_in_domain(
        &mut self,
        (val, _): (Reg, RegTy),
        dom_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dom = strip_group(dom_expr);
        if let Some((lo_e, hi_e, rs, rp)) = self.match_range_expr(dom, scope, primed) {
            let (lo, _) = self.compile_expr(lo_e, &rs, rp)?;
            let (hi, _) = self.compile_expr(hi_e, &rs, rp)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::IntInRange { dst, val, lo, hi })?;
            return Some((dst, RegTy::Bool));
        }
        if let Some(res) = self.try_compile_reg_in_symbolic_set(val, dom, false, scope, primed) {
            return Some(res);
        }
        let saved_ref = self.next_ref;
        if let Some(set_ref) = self.try_compile_ref(dom, scope, primed) {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSetContains {
                dst,
                set: set_ref,
                elem: val,
                negate: false,
            })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Bool));
        }
        self.next_ref = saved_ref;
        let (set, sty) = self.compile_expr(dom, scope, primed)?;
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(univ) = sty {
            self.emit(Instr::BitsetTestBit {
                dst,
                set,
                elem: val,
                univ,
                negate: false,
            })?;
        } else {
            self.emit(Instr::SetContains {
                dst,
                set,
                elem: val,
                negate: false,
            })?;
        }
        Some((dst, RegTy::Bool))
    }

    pub(super) fn compile_powerset_member(
        &mut self,
        (elem_reg, elem_ty): (Reg, RegTy),
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(u) = elem_ty
            && let Some(rhs) = self
                .try_compile_ref_bitset(operand, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(operand, u, scope, primed, 0))
        {
            self.emit(Instr::BitsetSubset {
                dst,
                lhs: elem_reg,
                rhs,
                strict: false,
            })?;
            return Some(dst);
        }
        let (rhs, rty) = self.compile_expr(operand, scope, primed)?;
        let (lhs, rhs) = self.align_bitset_pair((elem_reg, elem_ty), (rhs, rty))?;
        let instr = if matches!(elem_ty, RegTy::Bitset(_)) || matches!(rty, RegTy::Bitset(_)) {
            Instr::BitsetSubset {
                dst,
                lhs,
                rhs,
                strict: false,
            }
        } else {
            Instr::SetSubset {
                dst,
                lhs,
                rhs,
                strict: false,
            }
        };
        self.emit(instr)?;
        Some(dst)
    }

    fn compile_powerset_member_with_dom(
        &mut self,
        (elem_reg, elem_ty): (Reg, RegTy),
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(u) = elem_ty
            && let Some(rhs) = self
                .try_compile_ref_bitset(operand, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(operand, u, scope, primed, 0))
        {
            self.emit(Instr::BitsetSubset {
                dst,
                lhs: elem_reg,
                rhs,
                strict: false,
            })?;
            return Some((dst, rhs, RegTy::Bitset(u)));
        }
        let (rhs, rty) = self.compile_expr(operand, scope, primed)?;
        let (lhs, rhs_aligned) = self.align_bitset_pair((elem_reg, elem_ty), (rhs, rty))?;
        let instr = if matches!(elem_ty, RegTy::Bitset(_)) || matches!(rty, RegTy::Bitset(_)) {
            Instr::BitsetSubset {
                dst,
                lhs,
                rhs: rhs_aligned,
                strict: false,
            }
        } else {
            Instr::SetSubset {
                dst,
                lhs,
                rhs: rhs_aligned,
                strict: false,
            }
        };
        self.emit(instr)?;
        Some((dst, rhs, rty))
    }

    fn compile_member_filter_domain(
        &mut self,
        (elem_reg, elem_ty): (Reg, RegTy),
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(Reg, Option<super::super::compile::ExprCseEntry<'ast, 'src>>)> {
        if let ExprKind::Prefix { operator, operand } = &strip_group(filter.domain).kind
            && operator.kind == OperatorKind::PowerSet
        {
            let (in_d, dom_reg, dom_ty) = self.compile_powerset_member_with_dom(
                (elem_reg, elem_ty),
                operand,
                &filter.scope,
                filter.primed,
            )?;
            let op_stripped = strip_group(operand);
            let cse =
                (!matches!(
                    op_stripped.kind,
                    ExprKind::Identifier(_)
                        | ExprKind::ConstSlot { .. }
                        | ExprKind::Int(_)
                        | ExprKind::Integer(_)
                        | ExprKind::Boolean(_)
                        | ExprKind::String(_)
                        | ExprKind::StateRead { .. }
                ) && crate::relation::compiled::expr_avoids_names(op_stripped, &[filter.var]))
                .then_some(super::super::compile::ExprCseEntry {
                    expr: op_stripped,
                    primed: filter.primed,
                    locals_len: self.locals.len(),
                    inline_depth: self.inline_depth,
                    reg: dom_reg,
                    ty: dom_ty,
                });
            return Some((in_d, cse));
        }
        let in_d = self
            .compile_reg_in_domain(
                (elem_reg, elem_ty),
                filter.domain,
                &filter.scope,
                filter.primed,
            )?
            .0;
        Some((in_d, None))
    }

    fn compile_member_filter(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        filter: &ResolvedFilter<'ast, 'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (elem_reg, elem_ty) = self.compile_expr(elem_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        let saved = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        let saved_cse = std::mem::take(&mut self.expr_cse);
        let res = (|| {
            let (in_dom, cse_dom) =
                self.compile_member_filter_domain((elem_reg, elem_ty), filter)?;
            self.emit(Instr::Move { dst, src: in_dom })?;
            let skip = self.emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            })?;
            let local_len = self.locals.len();
            if let Some(entry) = cse_dom {
                self.expr_cse.push(entry);
            }
            self.locals
                .push((filter.var, LocalVal::Reg(elem_reg, elem_ty)));
            let pred = self.compile_expr(filter.pred, &filter.scope, filter.primed);
            self.locals.truncate(local_len);
            self.expr_cse.clear();
            let (pr, _) = pred?;
            self.emit(Instr::Move { dst, src: pr })?;
            let end = self.cur_pc()?;
            self.patch_jump(skip, end)?;
            Some(dst)
        })();
        self.expr_cse = saved_cse;
        self.locals = saved;
        self.maybe_negate(res?, negate)
    }

    fn match_disjoint_eq_operands(
        &self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
    ) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
        let is_empty_set = |e: &Expr<'_>| match &strip_group(e).kind {
            ExprKind::Set(items) => items.is_empty(),
            ExprKind::ConstSlot { slot, .. } => {
                self.env.const_slot(*slot).is_some_and(Value::is_empty_set)
            }
            _ => false,
        };
        let inter = if is_empty_set(right) {
            strip_group(left)
        } else if is_empty_set(left) {
            strip_group(right)
        } else {
            return None;
        };
        let ExprKind::Binary {
            left: a,
            operator,
            right: b,
        } = &inter.kind
        else {
            return None;
        };
        (operator.kind == OperatorKind::Intersect).then_some((a, b))
    }

    pub(in crate::vm) fn try_compile_disjoint_eq(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (a, b) = self.match_disjoint_eq_operands(left, right)?;
        let saved_code = self.code.len();
        let saved_reg = self.next_reg;
        let ref_mark = self.next_ref;
        let res = (|| {
            let dst = self.alloc_reg()?;
            let big_union = match (&strip_group(a).kind, &strip_group(b).kind) {
                (_, ExprKind::Prefix { operator, operand })
                    if operator.kind == OperatorKind::BigUnion =>
                {
                    Some((a, operand))
                }
                (ExprKind::Prefix { operator, operand }, _)
                    if operator.kind == OperatorKind::BigUnion =>
                {
                    Some((b, operand))
                }
                _ => None,
            };
            if let Some((set_expr, fam_expr)) = big_union {
                return self
                    .compile_disjoint_big_union(dst, set_expr, fam_expr, negate, scope, primed);
            }
            self.compile_disjoint_pair(dst, a, b, negate, scope, primed)
        })();
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_reg;
            self.next_ref = ref_mark;
        }
        res
    }

    fn compile_disjoint_pair(
        &mut self,
        dst: Reg,
        a: &'ast Expr<'src>,
        b: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (lhs, lty) = self.compile_expr(a, scope, primed)?;
        if let RegTy::Bitset(u) = lty
            && let Some(rhs) = self
                .try_compile_ref_bitset(b, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(b, u, scope, primed, 0))
        {
            self.emit(Instr::BitsetDisjoint {
                dst,
                lhs,
                rhs,
                negate,
            })?;
            return Some((dst, RegTy::Bool));
        }
        let (rhs, rty) = self.compile_expr(b, scope, primed)?;
        if matches!(lty, RegTy::Bitset(_)) || matches!(rty, RegTy::Bitset(_)) {
            let (lhs, rhs) = self.align_bitset_pair((lhs, lty), (rhs, rty))?;
            self.emit(Instr::BitsetDisjoint {
                dst,
                lhs,
                rhs,
                negate,
            })?;
        } else {
            self.emit(Instr::SetDisjoint {
                dst,
                lhs,
                rhs,
                negate,
            })?;
        }
        Some((dst, RegTy::Bool))
    }

    fn compile_disjoint_big_union(
        &mut self,
        dst: Reg,
        set_expr: &'ast Expr<'src>,
        fam_expr: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let ExprKind::Binary {
            left: fam_base,
            operator,
            right: skip_set,
        } = &strip_group(fam_expr).kind
            && operator.kind == OperatorKind::SetDifference
            && let ExprKind::Set(items) = &strip_group(skip_set).kind
            && let [skip_expr] = items.as_slice()
        {
            let (set, _) = self.compile_expr(set_expr, scope, primed)?;
            let (skip, _) = self.compile_expr(skip_expr, scope, primed)?;
            let saved_ref = self.next_ref;
            if self.try_eval_const(fam_base, scope).is_none()
                && let Some(fam_ref) = self.try_compile_ref(fam_base, scope, primed)
            {
                self.emit(Instr::RefSetDisjointBigUnionExcept {
                    dst,
                    set,
                    family: fam_ref,
                    skip,
                    negate,
                })?;
                self.next_ref = saved_ref;
                return Some((dst, RegTy::Bool));
            }
            self.next_ref = saved_ref;
            let (family, _) = self.compile_expr(fam_base, scope, primed)?;
            self.emit(Instr::SetDisjointBigUnionExcept {
                dst,
                set,
                family,
                skip,
                negate,
            })?;
            return Some((dst, RegTy::Bool));
        }
        let (set, _) = self.compile_expr(set_expr, scope, primed)?;
        let (family, _) = self.compile_expr(fam_expr, scope, primed)?;
        self.emit(Instr::SetDisjointBigUnion {
            dst,
            set,
            family,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    pub(in crate::vm) fn compile_subset(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        strict: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !strict
            && let ExprKind::Set(items) = &strip_group(left).kind
            && !items.is_empty()
            && items.len() <= 4
        {
            return self.compile_literal_subset(items, right, scope, primed);
        }
        if !strict && let Some(ps) = self.resolve_powerset(right, scope, primed) {
            return self.compile_subset_powerset(left, ps, scope, primed);
        }
        if !strict && let Some(filter) = self.resolve_set_filter(right, scope, primed) {
            if let Some(res) = self.try_compile_lazy_bitset_subset_filter(left, &filter, primed) {
                return Some(res);
            }
            return self.compile_subset_filter(left, &filter, scope, primed);
        }
        let (lhs, lty) = self.compile_expr(left, scope, primed)?;
        if let RegTy::Bitset(u) = lty
            && let Some(rhs) = self
                .try_compile_ref_bitset(right, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(right, u, scope, primed, 0))
        {
            let dst = self.alloc_reg()?;
            self.emit(Instr::BitsetSubset {
                dst,
                lhs,
                rhs,
                strict,
            })?;
            return Some((dst, RegTy::Bool));
        }
        let (rhs, rty) = self.compile_expr(right, scope, primed)?;
        let (lhs, rhs) = self.align_bitset_pair((lhs, lty), (rhs, rty))?;
        let dst = self.alloc_reg()?;
        if matches!(lty, RegTy::Bitset(_)) || matches!(rty, RegTy::Bitset(_)) {
            self.emit(Instr::BitsetSubset {
                dst,
                lhs,
                rhs,
                strict,
            })?;
        } else {
            self.emit(Instr::SetSubset {
                dst,
                lhs,
                rhs,
                strict,
            })?;
        }
        Some((dst, RegTy::Bool))
    }

    fn compile_literal_subset(
        &mut self,
        items: &'ast [Expr<'src>],
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: false })?;
        let mut fail_jmps = Vec::with_capacity(items.len());
        let mark = self.next_reg;
        for item in items {
            let (ok, _) = self.compile_membership(item, right, false, scope, primed)?;
            fail_jmps.push(self.emit(Instr::JumpIfFalse {
                cond: ok,
                target: 0,
            })?);
            self.reclaim_temps(mark);
        }
        self.emit(Instr::LoadBool { dst, val: true })?;
        let end_pc = self.cur_pc()?;
        for jmp in fail_jmps {
            self.patch_jump(jmp, end_pc)?;
        }
        Some((dst, RegTy::Bool))
    }

    /// Match a guard of the form `{elem_expr : v \in outer_var} \in ConstSubsetFamily`
    /// (including through 1-arg wrapper operators like `IsQuorum(Q)`) so a `PowerSet`
    /// loop can filter non-matching masks before allocating subset `Value::set`s.
    pub(super) fn match_powerset_table_guard(
        &mut self,
        guard_expr: &'ast Expr<'src>,
        outer_var: &'src str,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(
        &'src str,
        &'ast Expr<'src>,
        Scope<'ast, 'src>,
        super::super::value::UnivId,
        u64,
    )> {
        let (target, g_scope, g_snap, g_primed) = self.unwrap_ast_expr(guard_expr, scope, false);
        if g_primed {
            return None;
        }
        let saved = std::mem::replace(&mut self.locals, g_snap.to_vec());
        let res = self.match_powerset_table_inner(strip_group(target), outer_var, &g_scope);
        self.locals = saved;
        res
    }

    fn match_powerset_table_inner(
        &mut self,
        target: &'ast Expr<'src>,
        outer_var: &'src str,
        g_scope: &Scope<'ast, 'src>,
    ) -> Option<(
        &'src str,
        &'ast Expr<'src>,
        Scope<'ast, 'src>,
        super::super::value::UnivId,
        u64,
    )> {
        let (lhs_expr, family_expr, fam_scope) = match &target.kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::In => {
                (left.as_ref(), right.as_ref(), g_scope.clone())
            }
            ExprKind::Call { name, arguments } if arguments.len() == 1 => {
                self.unwrap_unary_table_call(name.text, None, &arguments[0], g_scope)?
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 1 => {
                self.unwrap_unary_table_call(name.text, Some(*slot), &arguments[0], g_scope)?
            }
            _ => return None,
        };
        let family = self.try_eval_const(family_expr, &fam_scope)?;
        let raw = family.explicit_set_raw()?;
        if raw.is_empty() {
            return None;
        }
        let (univ, table) = if let Some(found) = self.match_const_subset_family(raw) {
            found
        } else {
            self.intern_subset_family_universe(raw)?;
            self.match_const_subset_family(raw)?
        };
        let (inner_var, element, map_scope) =
            self.extract_single_var_set_map(lhs_expr, outer_var, g_scope)?;
        Some((inner_var, element, map_scope, univ, table))
    }

    pub(super) fn extract_single_var_set_map(
        &self,
        lhs_expr: &'ast Expr<'src>,
        outer_var: &'src str,
        g_scope: &Scope<'ast, 'src>,
    ) -> Option<(&'src str, &'ast Expr<'src>, Scope<'ast, 'src>)> {
        let (map_e, map_scope, _, map_primed) = self.unwrap_ast_expr(lhs_expr, g_scope, false);
        if map_primed {
            return None;
        }
        let ExprKind::SetMap { element, bounds } = &strip_group(map_e).kind else {
            return None;
        };
        let [b] = bounds.as_slice() else {
            return None;
        };
        let diodor_syntax::Binder::Names(names) = &b.binder else {
            return None;
        };
        let [inner_var] = names.as_slice() else {
            return None;
        };
        if !matches!(&strip_group(&b.domain).kind, ExprKind::Identifier(n) if *n == outer_var)
            || !crate::relation::compiled::expr_avoids_names(element, &[outer_var])
        {
            return None;
        }
        Some((inner_var.text, element.as_ref(), map_scope))
    }

    fn unwrap_unary_table_call(
        &self,
        name: &'src str,
        slot: Option<usize>,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>, Scope<'ast, 'src>)> {
        if self.lookup_local(name).is_some() {
            return None;
        }
        let op = match scope.lookup(name) {
            Some(crate::operators::Lookup::Operator(op)) => op.into_owned(),
            Some(_) => return None,
            None => slot
                .and_then(|s| self.env.global_slot(name, s)?.operator.clone())
                .or_else(|| self.env.operator(name).cloned())?,
        };
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != 1 {
            return None;
        }
        let Some(crate::environment::Parameter::Value(pname)) = parameters.iter().next() else {
            return None;
        };
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(body).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::In {
            return None;
        }
        if !matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == pname) {
            return None;
        }
        Some((arg, right.as_ref(), op.scope))
    }

    fn resolve_powerset(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<super::UnwrappedAst<'ast, 'src>> {
        let (target, s, snap, p) = self.unwrap_ast_expr(expr, scope, primed);
        let stripped = strip_group(target);
        if let ExprKind::Prefix { operator, operand } = &stripped.kind
            && operator.kind == OperatorKind::PowerSet
        {
            return Some((operand, s, snap, p));
        }
        let (name, slot) = match &stripped.kind {
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot)),
            ExprKind::Identifier(name) => (*name, None),
            _ => return None,
        };
        if self.lookup_local(name).is_some() || s.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|sl| self.env.global_slot(name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != 0 {
            return None;
        }
        let ExprKind::Prefix { operator, operand } = &strip_group(body).kind else {
            return None;
        };
        if operator.kind != OperatorKind::PowerSet {
            return None;
        }
        Some((operand, op.scope.clone(), std::rc::Rc::from([]), p))
    }

    fn compile_subset_powerset(
        &mut self,
        left: &'ast Expr<'src>,
        (inner_dom, inner_scope, inner_snap, inner_primed): super::UnwrappedAst<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp) = self.emit_loop_open(left, scope, primed)?;
        let body_mark = self.next_reg;
        self.loop_depth += 1;
        let saved = std::mem::replace(&mut self.locals, inner_snap.to_vec());
        let res = (|| {
            let elem_reg = match &handle {
                LoopHandle::Bitset { reg, .. }
                | LoopHandle::BitsetPowerSet { reg, .. }
                | LoopHandle::Int { reg, .. }
                | LoopHandle::Boxed { reg } => *reg,
                LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::RefUnboxScalar { dst: r, src: *slot })?;
                    r
                }
            };
            let ok = self.compile_powerset_member(
                (elem_reg, RegTy::Any),
                inner_dom,
                &inner_scope,
                inner_primed,
            )?;
            let fail_jmp = self.emit(Instr::JumpIfFalse {
                cond: ok,
                target: 0,
            })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let fail_pc = self.cur_pc()?;
            self.patch_jump(fail_jmp, fail_pc)?;
            self.emit(Instr::LoadBool { dst, val: false })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, end_pc)?;
            Some((dst, RegTy::Bool))
        })();
        self.locals = saved;
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn try_compile_lazy_bitset_subset_filter(
        &mut self,
        left: &'ast Expr<'src>,
        filter: &ResolvedFilter<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.loop_depth != 1 || self.locals.len() != 1 || primed || filter.primed {
            return None;
        }
        let outer_var = self.outer_loop_var?;
        let ExprKind::Identifier(lname) = &strip_group(left).kind else {
            return None;
        };
        if *lname != outer_var {
            return None;
        }
        let Some(LocalVal::Reg(lhs_reg, RegTy::Bitset(univ))) = self.lookup_local(outer_var) else {
            return None;
        };
        if !crate::relation::compiled::expr_avoids_names(filter.domain, &[outer_var])
            || (filter.var != outer_var
                && !crate::relation::compiled::expr_avoids_names(filter.pred, &[outer_var]))
        {
            return None;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
            self.next_lazy_bit,
        );
        let res = self.emit_lazy_bitset_subset_filter(lhs_reg, univ, filter);
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
            self.next_lazy_bit = saved.6;
        }
        res
    }

    fn emit_lazy_bitset_subset_filter(
        &mut self,
        lhs_reg: Reg,
        univ: super::super::value::UnivId,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        let bit = self.alloc_lazy_bit()?;
        let acc = self.alloc_pinned_reg()?;
        let zero_id = self.intern_bitset(0)?;
        let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
        self.emit(Instr::LoadBitset {
            dst: acc,
            univ,
            id: zero_id,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let saved_locals = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        let built = self.emit_filter_into_bitset(acc, univ, filter);
        self.locals = saved_locals;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        built?;
        self.emit(Instr::MarkLazyDone { bit })?;
        let ready = self.cur_pc()?;
        self.patch_jump(skip, ready)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BitsetSubset {
            dst,
            lhs: lhs_reg,
            rhs: acc,
            strict: false,
        })?;
        Some((dst, RegTy::Bool))
    }

    pub(super) fn try_compile_filter_or_set_as_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        if let Some(filter) = self.resolve_set_filter(expr, scope, primed) {
            let saved = (
                self.code.len(),
                self.next_reg,
                self.next_pinned,
                self.next_ref,
                self.next_iter,
                self.next_set_iter,
            );
            let res = (|| {
                let acc = self.alloc_pinned_reg()?;
                let zero_id = self.intern_bitset(0)?;
                self.emit(Instr::LoadBitset {
                    dst: acc,
                    univ,
                    id: zero_id,
                })?;
                let saved_ref = self.next_ref;
                let saved_set_iter = self.next_set_iter;
                let saved_locals = std::mem::replace(&mut self.locals, filter.snap.to_vec());
                let built = self.emit_filter_into_bitset(acc, univ, &filter);
                self.locals = saved_locals;
                self.next_ref = saved_ref;
                self.next_set_iter = saved_set_iter;
                built?;
                Some(acc)
            })();
            if res.is_some() {
                return res;
            }
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
        }
        self.try_compile_set_as_bitset(expr, univ, scope, primed, 0)
    }

    fn emit_filter_into_bitset(
        &mut self,
        acc: Reg,
        univ: super::super::value::UnivId,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<()> {
        if self.try_emit_unrolled_filter_into_bitset(acc, univ, filter) {
            return Some(());
        }
        let (handle, head_pc, done_jmp) =
            self.emit_loop_open(filter.domain, &filter.scope, filter.primed)?;
        let mark = self.next_reg;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(filter.var, &handle);
        let pred_res = self.compile_expr(filter.pred, &filter.scope, filter.primed);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        let (pr, _) = pred_res?;
        self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: head_pc,
        })?;
        let elem_reg = self.loop_handle_to_reg(&handle)?;
        self.emit(Instr::BitsetSetBit {
            dst: acc,
            set: acc,
            elem: elem_reg,
            univ,
            clear: false,
        })?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head_pc })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some(())
    }

    fn try_emit_unrolled_filter_into_bitset(
        &mut self,
        acc: Reg,
        univ: super::super::value::UnivId,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> bool {
        let Some(elems) = self
            .universes
            .get(usize::from(univ))
            .map(|u| u.elems.clone())
        else {
            return false;
        };
        if elems.is_empty() || elems.len() > 8 || self.code.len() >= 1536 {
            return false;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
            self.next_lazy_bit,
            self.pure_ops.len(),
            self.next_pure_lazy_bit,
        );
        let ok = self
            .emit_unrolled_filter_body(acc, univ, &elems, filter)
            .is_some();
        if !ok || self.code.len().saturating_sub(saved.0) > 256 {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
            self.next_lazy_bit = saved.6;
            self.pure_ops.truncate(saved.7);
            for stub in &mut self.pure_ops {
                stub.call_pcs.retain(|&pc| usize::from(pc) < saved.0);
            }
            self.next_pure_lazy_bit = saved.8;
            return false;
        }
        true
    }

    fn emit_unrolled_filter_body(
        &mut self,
        acc: Reg,
        univ: super::super::value::UnivId,
        elems: &[Value],
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<()> {
        let const_mask = self
            .try_eval_const(filter.domain, &filter.scope)
            .and_then(|v| self.universes[usize::from(univ)].value_to_mask(&v, &self.atoms));
        let dom_pinned = if const_mask.is_some() {
            None
        } else {
            let d = self.try_compile_set_as_bitset(
                filter.domain,
                univ,
                &filter.scope,
                filter.primed,
                0,
            )?;
            let p = self.alloc_pinned_reg()?;
            self.emit(Instr::Move { dst: p, src: d })?;
            Some(p)
        };
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        for (bit_idx, elem) in elems.iter().enumerate() {
            if let Some(m) = const_mask
                && ((m >> bit_idx) & 1) == 0
            {
                continue;
            }
            self.emit_unrolled_filter_elem(
                acc,
                univ,
                dom_pinned,
                (bit_idx, elem),
                filter,
                (saved_ref, saved_set_iter),
            )?;
        }
        Some(())
    }

    fn emit_unrolled_filter_elem(
        &mut self,
        acc: Reg,
        univ: super::super::value::UnivId,
        dom_pinned: Option<Reg>,
        (bit_idx, elem): (usize, &Value),
        filter: &ResolvedFilter<'ast, 'src>,
        (saved_ref, saved_set_iter): (u8, u8),
    ) -> Option<()> {
        let mark = self.next_reg;
        let bit_id = self.intern_bitset(1_u64 << bit_idx)?;
        let skip_elem = if let Some(dp) = dom_pinned {
            let bit_reg = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: bit_reg,
                univ,
                id: bit_id,
            })?;
            let in_dom = self.alloc_reg()?;
            self.emit(Instr::BitsetSubset {
                dst: in_dom,
                lhs: bit_reg,
                rhs: dp,
                strict: false,
            })?;
            Some(self.emit(Instr::JumpIfFalse {
                cond: in_dom,
                target: 0,
            })?)
        } else {
            None
        };
        let local_len = self.locals.len();
        self.locals
            .push((filter.var, LocalVal::Const(elem.clone())));
        let pred_res = self.compile_expr(filter.pred, &filter.scope, filter.primed);
        self.locals.truncate(local_len);
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        let (pr, _) = pred_res?;
        let skip_add = self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: 0,
        })?;
        let set_bit = self.alloc_reg()?;
        self.emit(Instr::LoadBitset {
            dst: set_bit,
            univ,
            id: bit_id,
        })?;
        self.emit(Instr::BitsetBin {
            dst: acc,
            op: BitsetBinOp::Union,
            lhs: acc,
            rhs: set_bit,
        })?;
        let next_pc = self.cur_pc()?;
        self.patch_jump(skip_add, next_pc)?;
        if let Some(se) = skip_elem {
            self.patch_jump(se, next_pc)?;
        }
        self.reclaim_temps(mark);
        Some(())
    }

    fn loop_handle_to_reg(&mut self, handle: &LoopHandle) -> Option<Reg> {
        match handle {
            LoopHandle::Bitset { reg, .. }
            | LoopHandle::BitsetPowerSet { reg, .. }
            | LoopHandle::Int { reg, .. }
            | LoopHandle::Boxed { reg } => Some(*reg),
            LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => {
                let r = self.alloc_reg()?;
                self.emit(Instr::RefUnboxScalar { dst: r, src: *slot })?;
                Some(r)
            }
        }
    }

    fn compile_subset_filter(
        &mut self,
        left: &'ast Expr<'src>,
        filter: &ResolvedFilter<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp) = self.emit_loop_open(left, scope, primed)?;
        self.loop_depth += 1;
        let saved = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        let res = (|| {
            let elem_reg = match &handle {
                LoopHandle::Bitset { reg, .. }
                | LoopHandle::BitsetPowerSet { reg, .. }
                | LoopHandle::Int { reg, .. }
                | LoopHandle::Boxed { reg, .. } => *reg,
                LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot, .. } => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::RefUnboxScalar { dst: r, src: *slot })?;
                    r
                }
            };
            let (in_d, _) = self.compile_reg_in_domain(
                (elem_reg, RegTy::Any),
                filter.domain,
                &filter.scope,
                filter.primed,
            )?;
            let fail1 = self.emit(Instr::JumpIfFalse {
                cond: in_d,
                target: 0,
            })?;
            let local_len = self.locals.len();
            self.bind_loop_var(filter.var, &handle);
            let pred = self.compile_expr(filter.pred, &filter.scope, filter.primed);
            self.locals.truncate(local_len);
            let (pr, _) = pred?;
            let fail2 = self.emit(Instr::JumpIfFalse {
                cond: pr,
                target: 0,
            })?;
            self.emit(Instr::Jump { target: head_pc })?;
            let fail_pc = self.cur_pc()?;
            self.patch_jump(fail1, fail_pc)?;
            self.patch_jump(fail2, fail_pc)?;
            self.emit(Instr::LoadBool { dst, val: false })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, end_pc)?;
            Some((dst, RegTy::Bool))
        })();
        self.locals = saved;
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn try_compile_set_bin_const_right(
        &mut self,
        op: BitsetBinOp,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let rv = self.try_eval_const(right, scope)?;
        if rv.kind() != Kind::Set || rv.interval_bounds().is_some() {
            return None;
        }
        let (u, rbits) = self.find_universe_for_set(&rv)?;
        let lhs = self.try_compile_ref_bitset(left, u, scope, primed)?;
        let id = self.intern_bitset(rbits)?;
        let rhs = self.alloc_reg()?;
        self.emit(Instr::LoadBitset {
            dst: rhs,
            univ: u,
            id,
        })?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
        Some((dst, RegTy::Bitset(u)))
    }

    pub(in crate::vm) fn compile_set_bin(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(val) = self.try_eval_const_binary_set(kind, left, right, scope) {
            return self.emit_const_value(&val);
        }
        // `base \cup {elem : x \in D}` -> fused `VecBufFinishSetUnion`!
        if kind == OperatorKind::Union
            && let ExprKind::SetMap { element, bounds } = &strip_group(right).kind
        {
            let (base, _) = self.compile_expr(left, scope, primed)?;
            return self.compile_set_map(bounds, element, Some(base), scope, primed);
        }
        if let Some(res) = self.try_compile_set_replace_elem(kind, left, right, scope, primed) {
            return Some(res);
        }
        // `S \cup {x}` or `S \ {x}` fast singleton paths!
        if matches!(kind, OperatorKind::Union | OperatorKind::SetDifference)
            && let ExprKind::Set(items) = &strip_group(right).kind
            && let [single] = items.as_slice()
        {
            return self.compile_set_singleton_op(
                left,
                single,
                kind == OperatorKind::SetDifference,
                scope,
                primed,
            );
        }
        let op = match kind {
            OperatorKind::Union => BitsetBinOp::Union,
            OperatorKind::Intersect => BitsetBinOp::Inter,
            OperatorKind::SetDifference => BitsetBinOp::Diff,
            _ => return None,
        };
        if let Some(res) = self.try_compile_set_bin_bitset(op, left, right, scope, primed) {
            return Some(res);
        }
        let (lhs, lty) = self.compile_expr(left, scope, primed)?;
        if let RegTy::Bitset(u) = lty
            && let Some(rhs) = self
                .try_compile_ref_bitset(right, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(right, u, scope, primed, 0))
        {
            let dst = self.alloc_reg()?;
            self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
            return Some((dst, RegTy::Bitset(u)));
        }
        let (rhs, rty) = self.compile_expr(right, scope, primed)?;
        let (lhs, rhs) = self.align_bitset_pair((lhs, lty), (rhs, rty))?;
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(u) = lty {
            self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
            Some((dst, RegTy::Bitset(u)))
        } else if let RegTy::Bitset(u) = rty {
            self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
            Some((dst, RegTy::Bitset(u)))
        } else {
            self.emit(Instr::SetBin { dst, op, lhs, rhs })?;
            Some((dst, RegTy::Boxed))
        }
    }

    fn try_compile_set_bin_bitset(
        &mut self,
        op: BitsetBinOp,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(res) = self.try_compile_set_bin_const_right(op, left, right, scope, primed) {
            return Some(res);
        }
        if let Some(res) = self.try_compile_set_bin_const_left(op, left, right, scope, primed) {
            return Some(res);
        }
        if let ExprKind::Identifier(rname) = &strip_group(right).kind
            && let Some(LocalVal::Reg(rhs, RegTy::Bitset(u))) = self.lookup_local(rname)
            && let Some(lhs) = self
                .try_compile_ref_bitset(left, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(left, u, scope, primed, 0))
        {
            let dst = self.alloc_reg()?;
            self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
            return Some((dst, RegTy::Bitset(u)));
        }
        None
    }

    fn try_compile_set_bin_const_left(
        &mut self,
        op: BitsetBinOp,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !matches!(op, BitsetBinOp::Diff | BitsetBinOp::Inter) {
            return None;
        }
        let lv = self.try_eval_const(left, scope)?;
        if lv.kind() != Kind::Set || lv.interval_bounds().is_some() || !fits_mask(&lv) {
            return None;
        }
        let (u, lbits) = self.intern_universe_with_tuples(&lv)?;
        let saved_code = self.code.len();
        let saved_next_reg = self.next_reg;
        let saved_pinned = self.next_pinned;
        let saved_ref = self.next_ref;
        let saved_iter = self.next_iter;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            let rhs = self
                .try_compile_ref_bitset(right, u, scope, primed)
                .or_else(|| self.try_compile_set_as_bitset(right, u, scope, primed, 0))?;
            let id = self.intern_bitset(lbits)?;
            let lhs = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: lhs,
                univ: u,
                id,
            })?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
            Some((dst, RegTy::Bitset(u)))
        })();
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_next_reg;
            self.next_pinned = saved_pinned;
            self.next_ref = saved_ref;
            self.next_iter = saved_iter;
            self.next_set_iter = saved_set_iter;
        }
        res
    }

    fn try_eval_const_binary_set(
        &self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Value> {
        let lv = self.try_eval_const(left, scope)?;
        let rv = self.try_eval_const(right, scope).filter(fits_mask)?;
        let (u, lmask) = self.find_universe_for_set(&lv)?;
        let rmask = self.universes[usize::from(u)].value_to_mask(&rv, &self.atoms)?;
        let out = match kind {
            OperatorKind::Union => lmask | rmask,
            OperatorKind::Intersect => lmask & rmask,
            OperatorKind::SetDifference => lmask & !rmask,
            _ => return None,
        };
        Some(self.universes[usize::from(u)].mask_to_value(out))
    }

    fn try_compile_set_replace_elem(
        &mut self,
        kind: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if kind != OperatorKind::Union {
            return None;
        }
        let ExprKind::Set(add_items) = &strip_group(right).kind else {
            return None;
        };
        let [add_expr] = add_items.as_slice() else {
            return None;
        };
        let ExprKind::Binary {
            left: base_expr,
            operator: diff_op,
            right: rem_set,
        } = &strip_group(left).kind
        else {
            return None;
        };
        if diff_op.kind != OperatorKind::SetDifference {
            return None;
        }
        let ExprKind::Set(rem_items) = &strip_group(rem_set).kind else {
            return None;
        };
        let [rem_expr] = rem_items.as_slice() else {
            return None;
        };
        self.compile_set_replace_elem(base_expr, rem_expr, add_expr, scope, primed)
    }

    fn compile_set_replace_elem(
        &mut self,
        set_expr: &'ast Expr<'src>,
        rem_expr: &'ast Expr<'src>,
        add_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if self.try_eval_const(set_expr, scope).is_none()
            && let Some(set_ref) = self.try_compile_ref(set_expr, scope, primed)
        {
            let (remove, _) = self.compile_expr(rem_expr, scope, primed)?;
            let (add, _) = self.compile_expr(add_expr, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSetReplaceElem {
                dst,
                set: set_ref,
                remove,
                add,
            })?;
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Boxed));
        }
        self.next_ref = saved_ref;
        let (set, sty) = self.compile_expr(set_expr, scope, primed)?;
        let (remove, _) = self.compile_expr(rem_expr, scope, primed)?;
        let (add, _) = self.compile_expr(add_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(univ) = sty {
            self.emit(Instr::BitsetSetBit {
                dst,
                set,
                elem: remove,
                univ,
                clear: true,
            })?;
            self.emit(Instr::BitsetSetBit {
                dst,
                set: dst,
                elem: add,
                univ,
                clear: false,
            })?;
            return Some((dst, RegTy::Bitset(univ)));
        }
        self.emit(Instr::SetReplaceElem {
            dst,
            set,
            remove,
            add,
        })?;
        Some((dst, RegTy::Boxed))
    }

    fn compile_set_singleton_op(
        &mut self,
        set_expr: &'ast Expr<'src>,
        elem_expr: &'ast Expr<'src>,
        is_remove: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        if self.try_eval_const(set_expr, scope).is_none()
            && let Some(set_ref) = self.try_compile_ref(set_expr, scope, primed)
        {
            let (elem, _) = self.compile_expr(elem_expr, scope, primed)?;
            let dst = self.alloc_reg()?;
            if is_remove {
                self.emit(Instr::RefSetRemoveElem {
                    dst,
                    set: set_ref,
                    elem,
                })?;
            } else {
                self.emit(Instr::RefSetUnionSingleton {
                    dst,
                    set: set_ref,
                    elem,
                })?;
            }
            self.next_ref = saved_ref;
            return Some((dst, RegTy::Boxed));
        }
        self.next_ref = saved_ref;
        let (set, sty) = self.compile_expr(set_expr, scope, primed)?;
        let (elem, _) = self.compile_expr(elem_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        if let RegTy::Bitset(univ) = sty {
            self.emit(Instr::BitsetSetBit {
                dst,
                set,
                elem,
                univ,
                clear: is_remove,
            })?;
            return Some((dst, RegTy::Bitset(univ)));
        }
        if is_remove {
            self.emit(Instr::SetRemoveElem { dst, set, elem })?;
        } else {
            self.emit(Instr::SetUnionSingleton { dst, set, elem })?;
        }
        Some((dst, RegTy::Boxed))
    }

    fn try_compile_bitset_table_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let family = self.try_eval_const(set_stripped, scope)?;
        let raw = family.explicit_set_raw()?;
        if raw.is_empty() {
            return None;
        }
        let (univ, table) = if let Some(found) = self.match_const_subset_family(raw) {
            found
        } else {
            self.intern_subset_family_universe(raw)?;
            self.match_const_subset_family(raw)?
        };
        let saved_code = self.code.len();
        let saved_next_reg = self.next_reg;
        let saved_ref = self.next_ref;
        let saved_iter = self.next_iter;
        let saved_set_iter = self.next_set_iter;
        let compiled = (|| {
            let set_reg = self.try_compile_set_as_bitset(elem_expr, univ, scope, primed, 0)?;
            let id = self.intern_bitset(table)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::BitsetInTable {
                dst,
                set: set_reg,
                univ,
                id,
                negate,
            })?;
            Some((dst, RegTy::Bool))
        })();
        if compiled.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_next_reg;
            self.next_ref = saved_ref;
            self.next_iter = saved_iter;
            self.next_set_iter = saved_set_iter;
        }
        compiled
    }

    fn intern_subset_family_universe(&mut self, raw: &[Value]) -> Option<()> {
        let mut elems: Vec<Value> = Vec::new();
        for member in raw {
            let sub = member.explicit_set_raw()?;
            for item in sub {
                if !elems.iter().any(|e| e.same_representation(item)) {
                    if elems.len() >= 6 {
                        return None;
                    }
                    elems.push(item.clone());
                }
            }
        }
        if elems.is_empty() {
            return None;
        }
        self.intern_universe(&Value::set(elems))?;
        Some(())
    }

    fn match_const_subset_family(
        &self,
        raw: &[Value],
    ) -> Option<(super::super::value::UnivId, u64)> {
        for (idx, u) in self.universes.iter().enumerate() {
            if u.elems.is_empty() || u.elems.len() > 6 {
                continue;
            }
            let mut table = 0_u64;
            let mut all_fit = true;
            for member in raw {
                let Some(bits) = u.value_to_mask(member, &self.atoms) else {
                    all_fit = false;
                    break;
                };
                if bits >= 64 {
                    all_fit = false;
                    break;
                }
                table |= 1_u64 << bits;
            }
            if all_fit {
                let univ = super::super::value::UnivId::try_from(idx).ok()?;
                return Some((univ, table));
            }
        }
        None
    }

    /// Lower a set expression directly into a `Bitset64` register over `univ`
    /// without allocating intermediate `Value::set`s (`SetMap`, `SetFilter`, `\cup`, `{x}`).
    pub(super) fn try_compile_set_as_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        if depth > 6 {
            return None;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
        );
        let (target, s, snap, p) = self.unwrap_ast_expr(expr, scope, primed);
        let saved_locals = std::mem::replace(&mut self.locals, snap.to_vec());
        let res = self.compile_set_as_bitset_inner(strip_group(target), univ, &s, p, depth);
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

    fn compile_set_as_bitset_inner(
        &mut self,
        target: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        if let Some(val) = self.try_eval_const(target, scope)
            && let Some(bits) = self.universes[usize::from(univ)].value_to_mask(&val, &self.atoms)
        {
            let id = self.intern_bitset(bits)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::LoadBitset { dst, univ, id })?;
            return Some(dst);
        }
        match &target.kind {
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::BigUnion => {
                self.compile_big_union_as_bitset(operand, univ, scope, primed)
            }
            ExprKind::SetMap { element, bounds } if bounds.len() == 1 => {
                self.compile_set_map_bitset(&bounds[0], element, univ, scope, primed)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.compile_set_filter_bitset(bound, predicate, univ, scope, primed)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.compile_if_as_bitset(
                condition,
                (then_branch, else_branch),
                univ,
                scope,
                primed,
                depth,
            ),
            ExprKind::Set(items) => self.compile_set_lit_as_bitset(items, univ, scope, primed),
            ExprKind::Binary {
                left,
                operator,
                right,
            } if matches!(
                operator.kind,
                OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference
            ) =>
            {
                let op = match operator.kind {
                    OperatorKind::Union => BitsetBinOp::Union,
                    OperatorKind::Intersect => BitsetBinOp::Inter,
                    _ => BitsetBinOp::Diff,
                };
                let lhs = self.try_compile_set_as_bitset(left, univ, scope, primed, depth + 1)?;
                let rhs = self.try_compile_set_as_bitset(right, univ, scope, primed, depth + 1)?;
                let dst = self.alloc_reg()?;
                self.emit(Instr::BitsetBin { dst, op, lhs, rhs })?;
                Some(dst)
            }
            _ => self.compile_expr_as_bitset_fallback(target, univ, scope, primed),
        }
    }

    fn compile_big_union_as_bitset(
        &mut self,
        operand: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let saved_ref = self.next_ref;
        if let Some(src) = self.try_compile_ref(operand, scope, primed) {
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefBigUnionToBitset { dst, src, univ })?;
            self.next_ref = saved_ref;
            return Some(dst);
        }
        self.next_ref = saved_ref;
        let (src, _) = self.compile_expr(operand, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BigUnionToBitset { dst, src, univ })?;
        Some(dst)
    }

    fn compile_set_lit_as_bitset(
        &mut self,
        items: &'ast [Expr<'src>],
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let id = self.intern_bitset(0)?;
        let acc = self.alloc_reg()?;
        self.emit(Instr::LoadBitset { dst: acc, univ, id })?;
        for item in items {
            let (er, _) = self.compile_expr(item, scope, primed)?;
            self.emit(Instr::BitsetSetBit {
                dst: acc,
                set: acc,
                elem: er,
                univ,
                clear: false,
            })?;
        }
        Some(acc)
    }

    fn compile_if_as_bitset(
        &mut self,
        condition: &'ast Expr<'src>,
        (then_branch, else_branch): (&'ast Expr<'src>, &'ast Expr<'src>),
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        let (cr, _) = self.compile_expr(condition, scope, primed)?;
        let else_jmp = self.emit(Instr::JumpIfFalse {
            cond: cr,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        let tr = self.try_compile_set_as_bitset(then_branch, univ, scope, primed, depth + 1)?;
        self.emit(Instr::Move { dst, src: tr })?;
        self.reclaim_temps(mark);
        let end_jmp = self.emit(Instr::Jump { target: 0 })?;
        let else_pc = self.cur_pc()?;
        self.patch_jump(else_jmp, else_pc)?;
        let er = self.try_compile_set_as_bitset(else_branch, univ, scope, primed, depth + 1)?;
        self.emit(Instr::Move { dst, src: er })?;
        self.reclaim_temps(mark);
        let end_pc = self.cur_pc()?;
        self.patch_jump(end_jmp, end_pc)?;
        Some(dst)
    }

    fn compile_expr_as_bitset_fallback(
        &mut self,
        target: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        if self.loop_depth == 1
            && self.locals.len() == 1
            && !primed
            && let Some(ov) = self.outer_loop_var
            && crate::relation::compiled::expr_avoids_names(target, &[ov])
            && let Some(pinned) = self.emit_lazy_boxed_as_bitset(target, univ, scope, primed)
        {
            return Some(pinned);
        }
        let (reg, ty) = self.compile_expr(target, scope, primed)?;
        if ty == RegTy::Bitset(univ) {
            return Some(reg);
        }
        let dst = self.alloc_reg()?;
        self.emit(Instr::BoxToBitset {
            dst,
            src: reg,
            univ,
        })?;
        Some(dst)
    }

    fn compile_set_map_bitset(
        &mut self,
        bound: &'ast diodor_syntax::Bound<'src>,
        element: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let zero_id = self.intern_bitset(0)?;
        let acc = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBitset {
            dst: acc,
            univ,
            id: zero_id,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            let (handle, head_pc, done_jmp) =
                self.open_action_loop(&bound.domain, scope, primed)?;
            let body_mark = self.next_reg;
            let body_ref_mark = self.next_ref;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let elem_res = self
                .bind_loop_binder(&bound.binder, &handle)
                .and_then(|()| self.compile_expr(element, scope, primed));
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = body_ref_mark;
            let (er, _) = elem_res?;
            self.emit(Instr::BitsetSetBit {
                dst: acc,
                set: acc,
                elem: er,
                univ,
                clear: false,
            })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            Some(acc)
        })();
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn compile_set_filter_bitset(
        &mut self,
        bound: &'ast diodor_syntax::Bound<'src>,
        predicate: &'ast Expr<'src>,
        univ: super::super::value::UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let zero_id = self.intern_bitset(0)?;
        let acc = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBitset {
            dst: acc,
            univ,
            id: zero_id,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            let (handle, head_pc, done_jmp) =
                self.open_action_loop(&bound.domain, scope, primed)?;
            let body_mark = self.next_reg;
            let body_ref_mark = self.next_ref;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let pred_res = self
                .bind_loop_binder(&bound.binder, &handle)
                .and_then(|()| self.compile_expr(predicate, scope, primed));
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = body_ref_mark;
            let (cond, _) = pred_res?;
            let skip_jmp = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
            let elem_reg = self.loop_handle_to_reg(&handle)?;
            self.emit(Instr::BitsetSetBit {
                dst: acc,
                set: acc,
                elem: elem_reg,
                univ,
                clear: false,
            })?;
            let skip_pc = self.cur_pc()?;
            self.patch_jump(skip_jmp, skip_pc)?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            Some(acc)
        })();
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }
}
