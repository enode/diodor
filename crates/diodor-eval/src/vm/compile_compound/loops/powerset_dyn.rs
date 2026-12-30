//! Dynamic filtered powerset loop compilation (cardinality, table, and projection-card plans).

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::Enumeration;

use crate::environment::Scope;

use super::super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::super::ir::{DynPowersetGuard, Instr, IntBinOp};
use super::super::super::value::{Reg, UnivId};
use super::super::LoopHandle;
use super::guards::{
    DynPowersetPlanGuard, exprs_structurally_eq, is_cardinality_of_var, match_cardinality_arg,
    match_cond_req_elem_guard, match_elem_in_var, match_elem_notin_var, match_lhs_subset_var,
    match_powerset_or_diff, match_var_neq_expr, match_var_nonempty, match_var_subset_rhs,
    same_simple_unary_map,
};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Open a loop over a filter for `CHOOSE`, if it takes elements in TLC's order.
    pub(in crate::vm::compile_compound) fn open_ordered_filter_chain(
        &mut self,
        filter: &super::super::ResolvedFilter<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let start = self.code.len();
        self.normalized(|this| this.open_fused_filter_chain(filter, 0))
            .filter(|_| self.keeps_order_since(start))
    }

    pub(in crate::vm::compile_compound) fn emit_ordered_loop_open(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(LoopHandle, u16, u16)> {
        let start = self.code.len();
        self.normalized(|this| this.emit_loop_open(domain, scope, primed))
            .filter(|_| self.keeps_order_since(start))
    }

    /// List constant domains in normalized order while something is compiled.
    fn normalized<T>(&mut self, compile: impl FnOnce(&mut Self) -> T) -> T {
        let before = std::mem::replace(&mut self.domain_order, Enumeration::Normalized);
        let compiled = compile(self);
        self.domain_order = before;
        compiled
    }

    /// A loop over `SUBSET S` does not take smaller sets first.
    fn keeps_order_since(&self, start: usize) -> bool {
        let is_power_set = |instr: &Instr| matches!(instr, Instr::IterPowerSetInit { .. });
        !self.code[start..].iter().any(is_power_set)
    }

    pub(super) fn try_open_filtered_dyn_powerset(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        let (operand, excl_expr) = match_powerset_or_diff(domain)?;
        let exclude_full = match excl_expr {
            Some(excl) if exprs_structurally_eq(operand, excl) => true,
            Some(_) => return None,
            None => false,
        };
        let (table_plan, mut cursor) = self.match_dyn_powerset_table_prefix(var, ops, body_scope);
        let proj_card_plan = if table_plan.is_none() {
            let found = self.match_dyn_powerset_proj_card_prefix(var, ops, body_scope);
            if found.is_some() {
                cursor = 1;
            }
            found
        } else {
            None
        };
        let (dyn_guards, cursor) = self.collect_dyn_powerset_guards(var, ops, cursor, body_scope);
        if table_plan.is_none()
            && proj_card_plan.is_none()
            && dyn_guards.is_empty()
            && !exclude_full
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
            self.next_vec_buf,
        );
        let res = self
            .emit_filtered_dyn_powerset_open(
                operand,
                exclude_full,
                table_plan.as_ref(),
                proj_card_plan.as_ref(),
                &dyn_guards,
                (dom_scope, body_scope),
            )
            .map(|(h, hp, dj)| (h, hp, dj, cursor));
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
            self.next_vec_buf = saved.6;
        }
        res
    }

    fn collect_dyn_powerset_guards(
        &self,
        var: &'src str,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        mut cursor: usize,
        body_scope: &Scope<'ast, 'src>,
    ) -> (Vec<DynPowersetPlanGuard<'ast, 'src>>, usize) {
        let mut dyn_guards = Vec::new();
        let mut pending_neq: Option<(&'ast Expr<'src>, usize)> = None;
        let mut has_hamming1 = false;
        while let Some(crate::relation::compiled::DirectOp::Guard(g)) = ops.get(cursor) {
            if let Some(dg) = self.classify_dyn_powerset_guard(var, g.expr, body_scope) {
                match dg {
                    DynPowersetPlanGuard::MaxSymDiff1(center, _) => {
                        if has_hamming1 {
                            break;
                        }
                        let excl = match pending_neq {
                            Some((nc, _)) if exprs_structurally_eq(nc, center) => {
                                pending_neq = None;
                                true
                            }
                            Some(_) => break,
                            None => false,
                        };
                        has_hamming1 = true;
                        dyn_guards.push(DynPowersetPlanGuard::MaxSymDiff1(center, excl));
                    }
                    other => dyn_guards.push(other),
                }
                cursor += 1;
            } else if pending_neq.is_none()
                && !has_hamming1
                && let Some(center) = match_var_neq_expr(var, g.expr)
            {
                pending_neq = Some((center, dyn_guards.len()));
                cursor += 1;
            } else {
                break;
            }
        }
        if let Some((_, neq_guard_len)) = pending_neq {
            cursor -= (dyn_guards.len() - neq_guard_len) + 1;
            dyn_guards.truncate(neq_guard_len);
        }
        (dyn_guards, cursor)
    }

    fn match_dyn_powerset_table_prefix(
        &mut self,
        var: &'src str,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> (Option<TablePowersetPlan<'ast, 'src>>, usize) {
        let Some(crate::relation::compiled::DirectOp::Guard(guard)) = ops.first() else {
            return (None, 0);
        };
        let Some((inner_var, elem_expr, elem_scope, univ, table)) =
            self.match_powerset_table_guard(guard.expr, var, body_scope)
        else {
            return (None, 0);
        };
        let cond_narrow = ops.get(1).and_then(|op| {
            let crate::relation::compiled::DirectOp::Guard(g2) = op else {
                return None;
            };
            self.match_cond_powerset_subset_guard(
                g2.expr,
                (var, inner_var, elem_expr, univ, table),
                body_scope,
            )
        });
        let cursor = if cond_narrow.is_some() { 2 } else { 1 };
        (
            Some((inner_var, elem_expr, elem_scope, univ, table, cond_narrow)),
            cursor,
        )
    }

    fn classify_dyn_powerset_guard(
        &self,
        var: &'src str,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<DynPowersetPlanGuard<'ast, 'src>> {
        if let Some(elem) = match_elem_in_var(var, expr) {
            return Some(DynPowersetPlanGuard::ReqElem(elem));
        }
        if let Some(elem) = match_elem_notin_var(var, expr) {
            return Some(DynPowersetPlanGuard::ForbidElem(elem));
        }
        if let Some(rhs) = match_var_subset_rhs(var, expr) {
            return Some(DynPowersetPlanGuard::SubsetOf(rhs));
        }
        if let Some(lhs) = match_lhs_subset_var(var, expr) {
            return Some(DynPowersetPlanGuard::SupersetOf(lhs));
        }
        if match_var_nonempty(var, expr) {
            return Some(DynPowersetPlanGuard::NonEmpty);
        }
        if let Some(card_guard) = self.match_var_card_guard(var, expr, scope) {
            return Some(card_guard);
        }
        if let Some(center) = self.match_hamming1_guard(var, expr, scope) {
            return Some(DynPowersetPlanGuard::MaxSymDiff1(center, false));
        }
        match_cond_req_elem_guard(var, expr)
    }

    fn match_var_card_guard(
        &self,
        var: &'src str,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<DynPowersetPlanGuard<'ast, 'src>> {
        let (op_kind, left, right) = super::super::match_binary_builtin(expr, scope, self.env)?;
        let left_is_card = is_cardinality_of_var(left, var);
        let right_is_card = is_cardinality_of_var(right, var);
        if left_is_card == right_is_card {
            return None;
        }
        let (other, flipped) = if left_is_card {
            (right, false)
        } else {
            (left, true)
        };
        if !crate::relation::compiled::expr_avoids_names(other, &[var]) {
            return None;
        }
        let norm_op = if flipped {
            match op_kind {
                OperatorKind::GreaterEqual => OperatorKind::LessEqual,
                OperatorKind::Greater => OperatorKind::Less,
                OperatorKind::LessEqual => OperatorKind::GreaterEqual,
                OperatorKind::Less => OperatorKind::Greater,
                OperatorKind::Equal => OperatorKind::Equal,
                _ => return None,
            }
        } else {
            op_kind
        };
        match norm_op {
            OperatorKind::GreaterEqual => Some(DynPowersetPlanGuard::MinCard {
                expr: other,
                add_one: false,
            }),
            OperatorKind::Greater => Some(DynPowersetPlanGuard::MinCard {
                expr: other,
                add_one: true,
            }),
            OperatorKind::LessEqual => Some(DynPowersetPlanGuard::MaxCard {
                expr: other,
                sub_one: false,
            }),
            OperatorKind::Less => Some(DynPowersetPlanGuard::MaxCard {
                expr: other,
                sub_one: true,
            }),
            OperatorKind::Equal => Some(DynPowersetPlanGuard::ExactCard(other)),
            _ => None,
        }
    }

    fn match_cond_powerset_subset_guard(
        &self,
        guard_expr: &'ast Expr<'src>,
        (outer_var, inner_var, elem_expr, univ, table): (
            &'src str,
            &'src str,
            &'ast Expr<'src>,
            UnivId,
            u64,
        ),
        scope: &Scope<'ast, 'src>,
    ) -> Option<(&'ast Expr<'src>, u64)> {
        let ExprKind::Binary {
            left: cond_expr,
            operator,
            right: rhs_expr,
        } = &strip_group(guard_expr).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::Implies
            || !self.is_total_int_cmp(cond_expr, outer_var, scope)
        {
            return None;
        }
        let ExprKind::Binary {
            left: req_set_expr,
            operator: sub_op,
            right: map_expr,
        } = &strip_group(rhs_expr).kind
        else {
            return None;
        };
        if sub_op.kind != OperatorKind::SubsetEqual {
            return None;
        }
        let req_val = self.try_eval_const(req_set_expr, scope)?;
        let req_bits = self.universes[usize::from(univ)].value_to_mask(&req_val, &self.atoms)?;
        let (v2, e2, _) = self.extract_single_var_set_map(map_expr, outer_var, scope)?;
        if !same_simple_unary_map(elem_expr, inner_var, e2, v2) {
            return None;
        }
        let mut narrowed = 0_u64;
        for bits in 0_u64..64 {
            if ((table >> bits) & 1) != 0 && (bits & req_bits) == req_bits {
                narrowed |= 1_u64 << bits;
            }
        }
        Some((cond_expr, narrowed))
    }

    fn is_total_int_cmp(
        &self,
        expr: &'ast Expr<'src>,
        forbidden: &str,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        let Some((op_kind, left, right)) =
            super::super::match_binary_builtin(expr, scope, self.env)
        else {
            return false;
        };
        if !matches!(
            op_kind,
            OperatorKind::Less
                | OperatorKind::LessEqual
                | OperatorKind::Greater
                | OperatorKind::GreaterEqual
                | OperatorKind::Equal
                | OperatorKind::NotEqual
        ) || !crate::relation::compiled::expr_avoids_names(expr, &[forbidden])
        {
            return false;
        }
        let is_int = |e: &Expr<'src>| -> bool {
            if let ExprKind::Identifier(n) = strip_group(e).kind
                && matches!(self.lookup_local(n), Some(LocalVal::Reg(_, RegTy::Int)))
            {
                return true;
            }
            self.try_eval_const(e, scope)
                .is_some_and(|v| v.as_int().is_some())
        };
        is_int(left) && is_int(right)
    }

    fn match_dyn_powerset_proj_card_prefix(
        &mut self,
        var: &'src str,
        ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<ProjCardPowersetPlan<'ast, 'src>> {
        let crate::relation::compiled::DirectOp::Guard(guard) = ops.first()? else {
            return None;
        };
        let (target, g_scope, g_snap, g_primed) =
            self.unwrap_ast_expr(guard.expr, body_scope, false);
        if g_primed {
            return None;
        }
        let saved = std::mem::replace(&mut self.locals, g_snap.to_vec());
        let res = self.match_proj_card_inner(strip_group(target), var, &g_scope);
        self.locals = saved;
        res
    }

    fn match_proj_card_inner(
        &self,
        target: &'ast Expr<'src>,
        outer_var: &'src str,
        scope: &Scope<'ast, 'src>,
    ) -> Option<ProjCardPowersetPlan<'ast, 'src>> {
        let (op_kind, left, right) = super::super::match_binary_builtin(target, scope, self.env)?;
        let (map_expr, other, flipped) = if let Some(inner) = match_cardinality_arg(left) {
            (inner, right, false)
        } else {
            let inner = match_cardinality_arg(right)?;
            (inner, left, true)
        };
        if !crate::relation::compiled::expr_avoids_names(other, &[outer_var]) {
            return None;
        }
        let (inner_var, elem_expr, elem_scope) =
            self.extract_single_var_set_map(map_expr, outer_var, scope)?;
        let norm_op = if flipped {
            match op_kind {
                OperatorKind::GreaterEqual => OperatorKind::LessEqual,
                OperatorKind::Greater => OperatorKind::Less,
                OperatorKind::LessEqual => OperatorKind::GreaterEqual,
                OperatorKind::Less => OperatorKind::Greater,
                OperatorKind::Equal => OperatorKind::Equal,
                _ => return None,
            }
        } else {
            op_kind
        };
        let (kind, delta) = match norm_op {
            OperatorKind::GreaterEqual => (DynPowersetGuard::MinCard, 0_i16),
            OperatorKind::Greater => (DynPowersetGuard::MinCard, 1_i16),
            OperatorKind::LessEqual => (DynPowersetGuard::MaxCard, 0_i16),
            OperatorKind::Less => (DynPowersetGuard::MaxCard, -1_i16),
            OperatorKind::Equal => (DynPowersetGuard::ExactCard, 0_i16),
            _ => return None,
        };
        Some((inner_var, elem_expr, elem_scope, kind, other, delta))
    }

    fn emit_filtered_dyn_powerset_open(
        &mut self,
        operand: &'ast Expr<'src>,
        exclude_full: bool,
        table_plan: Option<&TablePowersetPlan<'ast, 'src>>,
        proj_card_plan: Option<&ProjCardPowersetPlan<'ast, 'src>>,
        dyn_guards: &[DynPowersetPlanGuard<'ast, 'src>],
        (dom_scope, body_scope): (&Scope<'ast, 'src>, &Scope<'ast, 'src>),
    ) -> Option<(LoopHandle, u16, u16)> {
        let (set_reg, sty) = self.compile_expr(operand, dom_scope, false)?;
        if matches!(sty, RegTy::Bitset(_)) {
            return None;
        }
        let dom_pinned = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: dom_pinned,
            src: set_reg,
        })?;
        let iter = self.alloc_iter()?;
        self.emit(Instr::IterPowerSetInit {
            iter,
            src: dom_pinned,
        })?;
        if let Some(tp) = table_plan {
            self.emit_powerset_table_prep(iter, dom_pinned, tp, body_scope)?;
        } else if let Some(pp) = proj_card_plan {
            self.emit_powerset_proj_card_prep(iter, dom_pinned, pp, body_scope)?;
        }
        if exclude_full {
            self.emit(Instr::IterPowerSetDynGuard {
                iter,
                kind: DynPowersetGuard::ExcludeFull,
                src: 0,
            })?;
        }
        self.emit_dyn_powerset_guards(iter, dyn_guards, body_scope)?;
        let dst = self.alloc_pinned_reg()?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterPowerSetNext { iter, dst, done: 0 })?;
        Some((LoopHandle::Boxed { reg: dst }, head_pc, done_jmp))
    }

    fn emit_powerset_proj_buf(
        &mut self,
        dom_pinned: Reg,
        inner_var: &'src str,
        elem_expr: &'ast Expr<'src>,
        elem_scope: &Scope<'ast, 'src>,
    ) -> Option<u8> {
        let prep_iter = self.alloc_iter()?;
        let item_reg = self.alloc_pinned_reg()?;
        let buf = self.alloc_vec_buf()?;
        self.emit(Instr::IterSetInitBox {
            iter: prep_iter,
            src: dom_pinned,
            unordered: false,
        })?;
        self.emit(Instr::VecBufInit { buf })?;
        let prep_head = self.cur_pc()?;
        let prep_done = self.emit(Instr::IterSetNextBox {
            iter: prep_iter,
            dst: item_reg,
            done: 0,
        })?;
        let mark = self.next_reg;
        let saved_ref = self.next_ref;
        let local_len = self.locals.len();
        self.locals
            .push((inner_var, LocalVal::Reg(item_reg, RegTy::Any)));
        let mapped = self.compile_expr(elem_expr, elem_scope, false);
        self.locals.truncate(local_len);
        self.next_ref = saved_ref;
        let (mr, _) = mapped?;
        self.emit(Instr::VecBufPush { buf, val: mr })?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: prep_head })?;
        let after_prep = self.cur_pc()?;
        self.patch_jump(prep_done, after_prep)?;
        Some(buf)
    }

    fn emit_powerset_table_prep(
        &mut self,
        iter: u8,
        dom_pinned: Reg,
        (inner_var, elem_expr, elem_scope, univ, table, cond_narrow): &TablePowersetPlan<
            'ast,
            'src,
        >,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let table_id = self.intern_bitset(*table)?;
        let buf = self.emit_powerset_proj_buf(dom_pinned, inner_var, elem_expr, elem_scope)?;
        self.emit_attach_powerset_filter(iter, buf, (*univ, table_id, *cond_narrow), body_scope)?;
        self.next_vec_buf = buf;
        Some(())
    }

    fn emit_powerset_proj_card_prep(
        &mut self,
        iter: u8,
        dom_pinned: Reg,
        (inner_var, elem_expr, elem_scope, kind, bound_expr, delta): &ProjCardPowersetPlan<
            'ast,
            'src,
        >,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let buf = self.emit_powerset_proj_buf(dom_pinned, inner_var, elem_expr, elem_scope)?;
        let mark = self.next_reg;
        let (mut src, _) = self.compile_expr(bound_expr, body_scope, false)?;
        if *delta != 0 {
            let dst = self.alloc_reg()?;
            let (op, imm) = if *delta > 0 {
                (IntBinOp::Add, *delta)
            } else {
                (IntBinOp::Sub, -*delta)
            };
            self.emit(Instr::IntBinImm {
                dst,
                op,
                lhs: src,
                imm,
            })?;
            src = dst;
        }
        self.emit(Instr::IterPowerSetProjGuard {
            iter,
            buf,
            kind: *kind,
            src,
        })?;
        self.reclaim_temps(mark);
        self.next_vec_buf = buf;
        Some(())
    }

    fn emit_dyn_powerset_guards(
        &mut self,
        iter: u8,
        guards: &[DynPowersetPlanGuard<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        for &guard in guards {
            let mark = self.next_reg;
            self.emit_single_dyn_powerset_guard(iter, guard, body_scope, mark)?;
            self.reclaim_temps(mark);
        }
        Some(())
    }

    fn emit_single_dyn_powerset_guard(
        &mut self,
        iter: u8,
        guard: DynPowersetPlanGuard<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
        mark: Reg,
    ) -> Option<()> {
        let simple = match guard {
            DynPowersetPlanGuard::ReqElem(e) => Some((e, DynPowersetGuard::ReqElem)),
            DynPowersetPlanGuard::ForbidElem(e) => Some((e, DynPowersetGuard::ForbidElem)),
            DynPowersetPlanGuard::SubsetOf(e) => Some((e, DynPowersetGuard::SubsetOf)),
            DynPowersetPlanGuard::SupersetOf(e) => Some((e, DynPowersetGuard::SupersetOf)),
            DynPowersetPlanGuard::MaxSymDiff1(e, false) => Some((e, DynPowersetGuard::MaxSymDiff1)),
            DynPowersetPlanGuard::MaxSymDiff1(e, true) => {
                Some((e, DynPowersetGuard::MaxSymDiff1Excl))
            }
            _ => None,
        };
        if let Some((e, kind)) = simple {
            let (src, _) = self.compile_expr(e, body_scope, false)?;
            self.emit(Instr::IterPowerSetDynGuard { iter, kind, src })?;
            return Some(());
        }
        match guard {
            DynPowersetPlanGuard::CondReqElem {
                cond,
                fallback,
                elem,
            } => {
                self.emit_dyn_powerset_cond_req_elem(iter, cond, fallback, elem, body_scope, mark)?;
            }
            other => self.emit_dyn_powerset_card_guard(iter, other, body_scope)?,
        }
        Some(())
    }

    fn emit_dyn_powerset_card_guard(
        &mut self,
        iter: u8,
        guard: DynPowersetPlanGuard<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        match guard {
            DynPowersetPlanGuard::NonEmpty => {
                let one = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst: one, imm: 1 })?;
                self.emit(Instr::IterPowerSetDynGuard {
                    iter,
                    kind: DynPowersetGuard::MinCard,
                    src: one,
                })?;
            }
            DynPowersetPlanGuard::MinCard { expr, add_one } => self.emit_dyn_powerset_card_bound(
                iter,
                expr,
                i16::from(add_one),
                DynPowersetGuard::MinCard,
                body_scope,
            )?,
            DynPowersetPlanGuard::MaxCard { expr, sub_one } => self.emit_dyn_powerset_card_bound(
                iter,
                expr,
                -i16::from(sub_one),
                DynPowersetGuard::MaxCard,
                body_scope,
            )?,
            DynPowersetPlanGuard::ExactCard(expr) => {
                let (src, _) = self.compile_expr(expr, body_scope, false)?;
                self.emit(Instr::IterPowerSetDynGuard {
                    iter,
                    kind: DynPowersetGuard::MinCard,
                    src,
                })?;
                self.emit(Instr::IterPowerSetDynGuard {
                    iter,
                    kind: DynPowersetGuard::MaxCard,
                    src,
                })?;
            }
            _ => {}
        }
        Some(())
    }

    fn emit_dyn_powerset_card_bound(
        &mut self,
        iter: u8,
        expr: &'ast Expr<'src>,
        delta: i16,
        kind: DynPowersetGuard,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let (mut src, _) = self.compile_expr(expr, body_scope, false)?;
        if delta != 0 {
            let dst = self.alloc_reg()?;
            let (op, imm) = if delta > 0 {
                (IntBinOp::Add, delta)
            } else {
                (IntBinOp::Sub, -delta)
            };
            self.emit(Instr::IntBinImm {
                dst,
                op,
                lhs: src,
                imm,
            })?;
            src = dst;
        }
        self.emit(Instr::IterPowerSetDynGuard { iter, kind, src })?;
        Some(())
    }

    fn emit_dyn_powerset_cond_req_elem(
        &mut self,
        iter: u8,
        cond: &'ast Expr<'src>,
        fallback: Option<&'ast Expr<'src>>,
        elem: &'ast Expr<'src>,
        body_scope: &Scope<'ast, 'src>,
        mark: Reg,
    ) -> Option<()> {
        let (cr, _) = self.compile_expr(cond, body_scope, false)?;
        let skip_if_false = self.emit(Instr::JumpIfFalse {
            cond: cr,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        let skip_if_fb = if let Some(fb) = fallback {
            let (fr, _) = self.compile_expr(fb, body_scope, false)?;
            let j = self.emit(Instr::JumpIfTrue {
                cond: fr,
                target: 0,
            })?;
            self.reclaim_temps(mark);
            Some(j)
        } else {
            None
        };
        let (er, _) = self.compile_expr(elem, body_scope, false)?;
        self.emit(Instr::IterPowerSetDynGuard {
            iter,
            kind: DynPowersetGuard::ReqElem,
            src: er,
        })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(skip_if_false, after_pc)?;
        if let Some(j) = skip_if_fb {
            self.patch_jump(j, after_pc)?;
        }
        Some(())
    }

    fn emit_attach_powerset_filter(
        &mut self,
        iter: u8,
        buf: u8,
        (univ, table_id, cond_narrow): (UnivId, u16, Option<(&'ast Expr<'src>, u64)>),
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if let Some((cond_expr, narrowed)) = cond_narrow {
            let narrow_id = self.intern_bitset(narrowed)?;
            let cond_mark = self.next_reg;
            let (cr, _) = self.compile_expr(cond_expr, scope, false)?;
            let use_base = self.emit(Instr::JumpIfFalse {
                cond: cr,
                target: 0,
            })?;
            self.reclaim_temps(cond_mark);
            self.emit(Instr::IterPowerSetFilter {
                iter,
                buf,
                univ,
                table: narrow_id,
            })?;
            let filter_done = self.emit(Instr::Jump { target: 0 })?;
            let base_pc = self.cur_pc()?;
            self.patch_jump(use_base, base_pc)?;
            self.emit(Instr::IterPowerSetFilter {
                iter,
                buf,
                univ,
                table: table_id,
            })?;
            let done_pc = self.cur_pc()?;
            self.patch_jump(filter_done, done_pc)?;
        } else {
            self.emit(Instr::IterPowerSetFilter {
                iter,
                buf,
                univ,
                table: table_id,
            })?;
        }
        Some(())
    }
}

type TablePowersetPlan<'ast, 'src> = (
    &'src str,
    &'ast Expr<'src>,
    Scope<'ast, 'src>,
    UnivId,
    u64,
    Option<(&'ast Expr<'src>, u64)>,
);

type ProjCardPowersetPlan<'ast, 'src> = (
    &'src str,
    &'ast Expr<'src>,
    Scope<'ast, 'src>,
    DynPowersetGuard,
    &'ast Expr<'src>,
    i16,
);
