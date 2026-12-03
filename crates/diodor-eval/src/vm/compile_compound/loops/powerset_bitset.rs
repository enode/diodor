//! Filtered bitset-powerset loop compilation and guard analysis.

use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::Value;

use crate::environment::{Scope, Target};

use super::super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::super::ir::Instr;
use super::super::super::value::{Reg, UnivId};
use super::super::{LoopHandle, ResolvedFilter};
use super::guards::{
    exprs_structurally_eq, match_elem_in_var, match_forall_over_var, match_powerset_or_diff,
    match_set_diff, match_small_int, match_var_neq_expr, match_var_subset_rhs,
};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn try_open_filtered_bitset_powerset(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        let (operand, excl_expr) = match_powerset_or_diff(domain)?;
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
        );
        let res = self.emit_filtered_bitset_powerset(
            var,
            (operand, excl_expr),
            body_ops,
            dom_scope,
            body_scope,
        );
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

    fn emit_filtered_bitset_powerset(
        &mut self,
        var: &'src str,
        (operand, excl_expr): (&'ast Expr<'src>, Option<&'ast Expr<'src>>),
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        dom_scope: &Scope<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        let (orig_raw, RegTy::Bitset(univ)) = self.compile_expr(operand, dom_scope, false)? else {
            return None;
        };
        let op_const = self.try_eval_const(operand, dom_scope);
        let exclude_full = if let Some(excl) = excl_expr {
            let ex_v = self.try_eval_const(excl, dom_scope)?;
            if !op_const.as_ref()?.same_representation(&ex_v) {
                return None;
            }
            true
        } else {
            false
        };
        let plan = self.collect_bitset_powerset_plan(var, op_const.as_ref(), body_ops, body_scope);
        if !exclude_full && plan.is_empty() {
            return None;
        }
        let orig_pinned = if exclude_full && plan.will_narrow() {
            let p = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: p,
                src: orig_raw,
            })?;
            p
        } else {
            orig_raw
        };
        let applied = self.apply_bitset_powerset_plan(orig_pinned, univ, &plan, body_scope)?;
        let iter = self.alloc_iter()?;
        let dst = self.alloc_pinned_reg()?;
        self.emit(Instr::IterPowerSetInit {
            iter,
            src: applied.set_reg,
        })?;
        self.emit_bitset_powerset_filters(
            iter,
            (orig_pinned, exclude_full, applied.narrowed),
            (&applied.req_regs, &applied.min_card_regs, applied.hamming1),
        )?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterPowerSetNext { iter, dst, done: 0 })?;
        Some((
            LoopHandle::BitsetPowerSet { reg: dst, univ },
            head_pc,
            done_jmp,
            plan.skip,
        ))
    }

    fn emit_bitset_powerset_filters(
        &mut self,
        iter: u8,
        (orig_set, exclude_full, narrowed): (Reg, bool, bool),
        (req_regs, min_card_regs, hamming1): (&[Reg], &[Reg], Option<(Reg, bool)>),
    ) -> Option<()> {
        if exclude_full && narrowed {
            self.emit(Instr::IterPowerSetBitsetExcludeSet {
                iter,
                orig: orig_set,
            })?;
        }
        let inline_excl = exclude_full && !narrowed;
        if req_regs.is_empty() {
            if inline_excl {
                self.emit(Instr::IterPowerSetBitsetFilter {
                    iter,
                    elem: 0,
                    has_req: false,
                    exclude_full: true,
                })?;
            }
        } else {
            for (idx, &er) in req_regs.iter().enumerate() {
                self.emit(Instr::IterPowerSetBitsetFilter {
                    iter,
                    elem: er,
                    has_req: true,
                    exclude_full: idx == 0 && inline_excl,
                })?;
            }
        }
        for &mc_reg in min_card_regs {
            self.emit(Instr::IterPowerSetBitsetMinCard {
                iter,
                src: mc_reg,
                half_plus_one: true,
            })?;
        }
        if let Some((center, exclude_center)) = hamming1 {
            self.emit(Instr::IterPowerSetBitsetHamming1 {
                iter,
                center,
                exclude_center,
            })?;
        }
        Some(())
    }

    fn collect_bitset_powerset_plan(
        &self,
        var: &'src str,
        op_const: Option<&Value>,
        body_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        body_scope: &Scope<'ast, 'src>,
    ) -> BitsetPowersetPlan<'ast, 'src> {
        let mut guards = Vec::new();
        let mut pending_neq: Option<(&'ast Expr<'src>, usize)> = None;
        let mut has_hamming1 = false;
        for (idx, op) in body_ops.iter().enumerate() {
            let crate::relation::compiled::DirectOp::Guard(g) = op else {
                break;
            };
            let Some(matched) = self.classify_powerset_guard(var, g.expr, body_scope) else {
                break;
            };
            match matched {
                PowersetGuard::Neq(center) => {
                    if pending_neq.is_some() {
                        break;
                    }
                    pending_neq = Some((center, idx));
                    guards.push(PowersetGuard::Neq(center));
                }
                PowersetGuard::Hamming1(center, _) => {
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
                    guards.push(PowersetGuard::Hamming1(center, excl));
                }
                other => guards.push(other),
            }
        }
        if let Some((_, neq_idx)) = pending_neq {
            guards.truncate(neq_idx);
        }
        let mut plan = BitsetPowersetPlan::from_guards(guards);
        // Also prefilter `const_elem \in var` in guard #1 when `const_elem \in op_const`
        // (guaranteed nonempty filtered powerset, so guard #0 still runs for error parity).
        if plan.skip == 0
            && let Some(op_set) = op_const
            && let Some(crate::relation::compiled::DirectOp::Guard(g1)) = body_ops.get(1)
            && let Some(elem_expr) = match_elem_in_var(var, g1.expr)
            && let Some(elem_v) = self.try_eval_const(elem_expr, body_scope)
            && self.native.contains(op_set, &elem_v).ok() == Some(true)
        {
            plan.req_exprs.push(elem_expr);
        }
        plan
    }

    fn classify_powerset_guard(
        &self,
        var: &'src str,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<PowersetGuard<'ast, 'src>> {
        if let Some(elem) = match_elem_in_var(var, expr) {
            return Some(PowersetGuard::ReqElem(elem));
        }
        if let Some(rhs) = match_var_subset_rhs(var, expr) {
            return Some(PowersetGuard::Subset(rhs));
        }
        if let Some((j_var, pred)) = match_forall_over_var(var, expr) {
            return Some(PowersetGuard::ForAll(j_var, pred));
        }
        if let Some(qf) = self.match_var_in_quorum(var, expr, scope) {
            return Some(PowersetGuard::Quorum(qf));
        }
        if let Some(center) = self.match_hamming1_guard(var, expr, scope) {
            return Some(PowersetGuard::Hamming1(center, false));
        }
        if let Some(center) = match_var_neq_expr(var, expr) {
            return Some(PowersetGuard::Neq(center));
        }
        None
    }

    fn apply_bitset_powerset_plan(
        &mut self,
        orig_set: Reg,
        univ: UnivId,
        plan: &BitsetPowersetPlan<'ast, 'src>,
        body_scope: &Scope<'ast, 'src>,
    ) -> Option<AppliedPowersetPlan> {
        let mut set_reg = orig_set;
        let mut narrowed = false;
        for &rhs in &plan.subset_exprs {
            let rhs_bs = self.try_compile_filter_or_set_as_bitset(rhs, univ, body_scope, false)?;
            set_reg = self.emit_bitset_inter_pinned(set_reg, rhs_bs)?;
            narrowed = true;
        }
        let mut min_card_regs = Vec::with_capacity(plan.quorum_filters.len());
        for (base_dom, qf) in &plan.quorum_filters {
            let saved_locals = std::mem::replace(&mut self.locals, qf.snap.to_vec());
            let d_raw = self.try_compile_set_as_bitset(base_dom, univ, &qf.scope, qf.primed, 0);
            self.locals = saved_locals;
            let d_bs = d_raw?;
            let d_pinned = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: d_pinned,
                src: d_bs,
            })?;
            set_reg = self.emit_bitset_inter_pinned(set_reg, d_pinned)?;
            min_card_regs.push(d_pinned);
            narrowed = true;
        }
        for &(j_var, pred) in &plan.forall_preds {
            set_reg = self.emit_forall_bitset_mask(set_reg, univ, j_var, pred, body_scope)?;
            narrowed = true;
        }
        let mut req_regs = Vec::with_capacity(plan.req_exprs.len());
        for &elem in &plan.req_exprs {
            let (er, _) = self.compile_expr(elem, body_scope, false)?;
            req_regs.push(er);
        }
        let hamming1 = if let Some((center, excl)) = plan.hamming1 {
            let c_bs = self.try_compile_set_as_bitset(center, univ, body_scope, false, 0)?;
            Some((c_bs, excl))
        } else {
            None
        };
        Some(AppliedPowersetPlan {
            set_reg,
            narrowed,
            req_regs,
            min_card_regs,
            hamming1,
        })
    }

    fn emit_bitset_inter_pinned(&mut self, lhs: Reg, rhs: Reg) -> Option<Reg> {
        let inter = self.alloc_pinned_reg()?;
        self.emit(Instr::BitsetBin {
            dst: inter,
            op: super::super::super::ir::BitsetBinOp::Inter,
            lhs,
            rhs,
        })?;
        Some(inter)
    }

    fn emit_forall_bitset_mask(
        &mut self,
        src_set: Reg,
        univ: UnivId,
        j_var: &'src str,
        pred: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Reg> {
        if let Some(allowed) =
            self.try_emit_unrolled_forall_bitset_mask(src_set, univ, j_var, pred, scope)
        {
            return Some(allowed);
        }
        let allowed = self.alloc_pinned_reg()?;
        let zero_id = self.intern_bitset(0)?;
        self.emit(Instr::LoadBitset {
            dst: allowed,
            univ,
            id: zero_id,
        })?;
        let iter = self.alloc_iter()?;
        let j_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterBitsetInit { iter, set: src_set })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterBitsetNext {
            iter,
            dst: j_reg,
            done: 0,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let mark = self.next_reg;
        let local_len = self.locals.len();
        self.loop_depth += 1;
        self.locals.push((j_var, LocalVal::Reg(j_reg, RegTy::Any)));
        let compiled = self.compile_expr(pred, scope, false);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        let (cond, _) = compiled?;
        let skip_add = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
        self.emit(Instr::BitsetSetBit {
            dst: allowed,
            set: allowed,
            elem: j_reg,
            univ,
            clear: false,
        })?;
        let next_pc = self.cur_pc()?;
        self.patch_jump(skip_add, next_pc)?;
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head_pc })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some(allowed)
    }

    fn try_emit_unrolled_forall_bitset_mask(
        &mut self,
        src_set: Reg,
        univ: UnivId,
        j_var: &'src str,
        pred: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Reg> {
        let elems = self.universes.get(usize::from(univ))?.elems.clone();
        if elems.is_empty() || elems.len() > 8 || self.code.len() >= 1536 {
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
            self.pure_ops.len(),
            self.next_pure_lazy_bit,
        );
        let res = self.emit_unrolled_forall_body(src_set, univ, &elems, (j_var, pred), scope);
        if res.is_none() || self.code.len().saturating_sub(saved.0) > 256 {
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
            return None;
        }
        res
    }

    fn emit_unrolled_forall_body(
        &mut self,
        src_set: Reg,
        univ: UnivId,
        elems: &[Value],
        (j_var, pred): (&'src str, &'ast Expr<'src>),
        scope: &Scope<'ast, 'src>,
    ) -> Option<Reg> {
        let allowed = self.alloc_pinned_reg()?;
        let zero_id = self.intern_bitset(0)?;
        self.emit(Instr::LoadBitset {
            dst: allowed,
            univ,
            id: zero_id,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        for (bit_idx, elem) in elems.iter().enumerate() {
            let mark = self.next_reg;
            let bit_id = self.intern_bitset(1_u64 << bit_idx)?;
            let bit_reg = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: bit_reg,
                univ,
                id: bit_id,
            })?;
            let in_src = self.alloc_reg()?;
            self.emit(Instr::BitsetSubset {
                dst: in_src,
                lhs: bit_reg,
                rhs: src_set,
                strict: false,
            })?;
            let skip_elem = self.emit(Instr::JumpIfFalse {
                cond: in_src,
                target: 0,
            })?;
            let local_len = self.locals.len();
            self.locals.push((j_var, LocalVal::Const(elem.clone())));
            let compiled = self.compile_expr(pred, scope, false);
            self.locals.truncate(local_len);
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            let (cond, _) = compiled?;
            let skip_add = self.emit(Instr::JumpIfFalse { cond, target: 0 })?;
            let set_bit = self.alloc_reg()?;
            self.emit(Instr::LoadBitset {
                dst: set_bit,
                univ,
                id: bit_id,
            })?;
            self.emit(Instr::BitsetBin {
                dst: allowed,
                op: super::super::super::ir::BitsetBinOp::Union,
                lhs: allowed,
                rhs: set_bit,
            })?;
            let next_pc = self.cur_pc()?;
            self.patch_jump(skip_add, next_pc)?;
            self.patch_jump(skip_elem, next_pc)?;
            self.reclaim_temps(mark);
        }
        Some(allowed)
    }

    fn match_var_in_quorum(
        &self,
        var: &'src str,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(&'ast Expr<'src>, ResolvedFilter<'ast, 'src>)> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(expr).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::In
            || !matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == var)
            || !crate::relation::compiled::expr_avoids_names(right, &[var])
        {
            return None;
        }
        let qf = self.resolve_set_filter(right, scope, false)?;
        let ExprKind::Prefix {
            operator: ps_op,
            operand: base_dom,
        } = &strip_group(qf.domain).kind
        else {
            return None;
        };
        if ps_op.kind != OperatorKind::PowerSet {
            return None;
        }
        if !self.is_majority_card_pred(qf.pred, qf.var, base_dom, &qf.scope) {
            return None;
        }
        Some((base_dom, qf))
    }

    fn is_cardinality_call(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<&'ast Expr<'src>> {
        let (name, slot, args) = match &strip_group(expr).kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return None,
        };
        let [arg] = args else {
            return None;
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|sl| self.env.global_slot(name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        matches!(op.target, Target::Builtin(crate::Builtin::Cardinality)).then_some(arg)
    }

    fn is_majority_card_pred(
        &self,
        pred: &'ast Expr<'src>,
        sub_var: &'src str,
        base_dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        let Some((op_kind, left, right)) =
            super::super::match_binary_builtin(pred, scope, self.env)
        else {
            return false;
        };
        let (mul_side, dom_side) = match op_kind {
            OperatorKind::Greater => (left, right),
            OperatorKind::Less => (right, left),
            _ => return false,
        };
        let Some(dom_arg) = self.is_cardinality_call(dom_side, scope) else {
            return false;
        };
        if !exprs_structurally_eq(dom_arg, base_dom) {
            return false;
        }
        let Some((OperatorKind::Times, ml, mr)) =
            super::super::match_binary_builtin(mul_side, scope, self.env)
        else {
            return false;
        };
        let is_card_sub = |e: &'ast Expr<'src>| {
            self.is_cardinality_call(e, scope).is_some_and(
                |a| matches!(&strip_group(a).kind, ExprKind::Identifier(n) if *n == sub_var),
            )
        };
        let is_two = |e: &'ast Expr<'src>| match_small_int(e) == Some(2);
        (is_card_sub(ml) && is_two(mr)) || (is_two(ml) && is_card_sub(mr))
    }

    pub(super) fn match_hamming1_guard(
        &self,
        var: &'src str,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<&'ast Expr<'src>> {
        let (op_kind, left, right) = super::super::match_binary_builtin(expr, scope, self.env)?;
        let sum_expr = match op_kind {
            OperatorKind::LessEqual if match_small_int(right) == Some(1) => left,
            OperatorKind::Less if match_small_int(right) == Some(2) => left,
            OperatorKind::GreaterEqual if match_small_int(left) == Some(1) => right,
            OperatorKind::Greater if match_small_int(left) == Some(2) => right,
            _ => return None,
        };
        let (OperatorKind::Plus, s1, s2) =
            super::super::match_binary_builtin(sum_expr, scope, self.env)?
        else {
            return None;
        };
        let d1 = self.is_cardinality_call(s1, scope)?;
        let d2 = self.is_cardinality_call(s2, scope)?;
        let (a1, b1) = match_set_diff(d1)?;
        let (a2, b2) = match_set_diff(d2)?;
        let is_var =
            |e: &Expr<'src>| matches!(&strip_group(e).kind, ExprKind::Identifier(n) if *n == var);
        let center = if is_var(b1) && is_var(a2) && exprs_structurally_eq(a1, b2) {
            a1
        } else if is_var(a1) && is_var(b2) && exprs_structurally_eq(b1, a2) {
            b1
        } else {
            return None;
        };
        crate::relation::compiled::expr_avoids_names(center, &[var]).then_some(center)
    }
}

enum PowersetGuard<'ast, 'src> {
    ReqElem(&'ast Expr<'src>),
    Subset(&'ast Expr<'src>),
    ForAll(&'src str, &'ast Expr<'src>),
    Quorum((&'ast Expr<'src>, ResolvedFilter<'ast, 'src>)),
    Hamming1(&'ast Expr<'src>, bool),
    Neq(&'ast Expr<'src>),
}

struct AppliedPowersetPlan {
    set_reg: Reg,
    narrowed: bool,
    req_regs: Vec<Reg>,
    min_card_regs: Vec<Reg>,
    hamming1: Option<(Reg, bool)>,
}

struct BitsetPowersetPlan<'ast, 'src> {
    req_exprs: Vec<&'ast Expr<'src>>,
    subset_exprs: Vec<&'ast Expr<'src>>,
    forall_preds: Vec<(&'src str, &'ast Expr<'src>)>,
    quorum_filters: Vec<(&'ast Expr<'src>, ResolvedFilter<'ast, 'src>)>,
    hamming1: Option<(&'ast Expr<'src>, bool)>,
    skip: usize,
}

impl<'ast, 'src> BitsetPowersetPlan<'ast, 'src> {
    fn from_guards(guards: Vec<PowersetGuard<'ast, 'src>>) -> Self {
        let mut plan = Self {
            req_exprs: Vec::new(),
            subset_exprs: Vec::new(),
            forall_preds: Vec::new(),
            quorum_filters: Vec::new(),
            hamming1: None,
            skip: guards.len(),
        };
        for g in guards {
            match g {
                PowersetGuard::ReqElem(e) => plan.req_exprs.push(e),
                PowersetGuard::Subset(e) => plan.subset_exprs.push(e),
                PowersetGuard::ForAll(v, p) => plan.forall_preds.push((v, p)),
                PowersetGuard::Quorum((d, qf)) => plan.quorum_filters.push((d, qf)),
                PowersetGuard::Hamming1(c, excl) => plan.hamming1 = Some((c, excl)),
                PowersetGuard::Neq(_) => {}
            }
        }
        plan
    }

    const fn is_empty(&self) -> bool {
        self.skip == 0 && self.req_exprs.is_empty()
    }

    const fn will_narrow(&self) -> bool {
        !self.subset_exprs.is_empty()
            || !self.quorum_filters.is_empty()
            || !self.forall_preds.is_empty()
    }
}
