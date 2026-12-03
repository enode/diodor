//! Exact-parity quantifier guard hoisting, loop-invariant RHS hoisting, and
//! zero-allocation totality witnesses for the Tier 2 register bytecode VM.

use std::rc::Rc;

use diodor_syntax::{
    ExceptSelector, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind,
    OperatorName, QuantifierBindings, QuantifierKind,
};
use diodor_values::Value;

use crate::builtins::Builtin;
use crate::environment::{OperatorClosure, Parameter, Scope, Target};

use super::super::compile::{
    ElemScalarClass, ElemShape, LocalVal, RegTy, SeqLenSpec, VmCompiler, strip_group,
};
use super::super::ir::{Instr, IntBinOp, ShapeCheck};
use super::super::value::{FieldId, RefSlot, Reg};
use super::LoopHandle;

const SENTINEL_REF: RefSlot = u8::MAX;
const MAX_HOIST_DEPTH: usize = 24;

pub(super) enum HoistDomain {
    Table {
        low: i32,
        idx_reg: Reg,
        slices: Vec<Vec<Value>>,
        shape: Option<ElemShape>,
    },
    Dom {
        vals: Vec<Value>,
        shape: Option<ElemShape>,
    },
    IntRange {
        lo: i32,
        hi: i32,
    },
}

type HoistBranchPart<'ast, 'src> = (
    Vec<FlatConjunct<'ast, 'src>>,
    Vec<FlatConjunct<'ast, 'src>>,
    Vec<FlatConjunct<'ast, 'src>>,
    usize,
);

enum HoistRhsOutcome {
    Matched(Reg, bool),
    NotApplicable,
    Failed,
}

pub(super) struct FlatConjunct<'ast, 'src> {
    pub(super) expr: &'ast Expr<'src>,
    pub(super) scope: Scope<'ast, 'src>,
    pub(super) locals: Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    pub(super) primed: bool,
    uses_var: bool,
}

#[derive(Clone)]
pub(super) struct CaptExpr<'ast, 'src> {
    pub(super) expr: &'ast Expr<'src>,
    pub(super) scope: Scope<'ast, 'src>,
    pub(super) locals: Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    pub(super) primed: bool,
}

pub(super) enum Dep0Plan {
    None,
    HoistedVarEq {
        rhs: Reg,
        negate: bool,
    },
    HoistedRecConcat3 {
        target_seq: RefSlot,
        field: FieldId,
        off_reg: Reg,
        mid_len_reg: Reg,
    },
    HoistedOverlay {
        target_seq: Reg,
        field: FieldId,
        off_reg: Reg,
        len_reg: Reg,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProvenTy {
    Bool,
    Scalar(ElemScalarClass),
    SeqOf(ElemScalarClass),
    RecordSingleSeq {
        field: FieldId,
        elem: ElemScalarClass,
    },
}

#[derive(Clone, Copy)]
pub(super) struct CompilerCheckpoint {
    code_len: usize,
    next_reg: u8,
    max_reg: u8,
    next_pinned: u8,
    next_ref: u8,
    next_iter: u8,
    next_set_iter: u8,
    next_lazy_bit: u8,
    next_pure_lazy_bit: u8,
    pure_ops_len: usize,
    const_domains_len: usize,
    const_tables_len: usize,
    ref_shapes_len: usize,
    locals_len: usize,
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Detect an outer small constant integer range loop `lo..hi` whose direct inner
    /// quantifier domain can be pre-materialized into a [`ConstDomainTable`].
    pub(super) fn match_param_table_outer_range(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(i32, i32)> {
        let dom = strip_group(domain);
        let (lo_e, hi_e, rs, _) = self.match_range_expr(dom, scope, primed)?;
        let lo = self.try_eval_const(lo_e, &rs)?.as_int()?;
        let hi = self.try_eval_const(hi_e, &rs)?.as_int()?;
        if lo > hi || hi == i32::MAX {
            return None;
        }
        let ExprKind::Quantifier {
            kind: QuantifierKind::ForAll | QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            ..
        } = &strip_group(body).kind
        else {
            return None;
        };
        let first_bound = bounds.first()?;
        let inner_dom = strip_group(&first_bound.domain);
        if self
            .try_materialize_const_domain(inner_dom, scope)
            .is_some()
        {
            return None;
        }
        let slices = self.materialize_slices_for_int_var(inner_dom, scope, var, lo, hi)?;
        (!slices.is_empty()).then_some((lo, hi))
    }

    pub(super) fn try_compile_hoisted_quant(
        &mut self,
        is_forall: bool,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !is_forall && let Some(branches) = extract_disjuncts(body) {
            let hdom = self.resolve_hoist_domain(domain, scope, primed)?;
            let shape = hdom.shape();
            let cp = self.save_checkpoint();
            let compiled =
                self.compile_hoisted_exists_or(var, hdom, shape, &branches, (scope, primed));
            if compiled.is_none() {
                self.restore_checkpoint(cp);
            }
            return compiled;
        }
        let (antecedent, consequent) = extract_quant_ant_cons(is_forall, body)?;
        let hdom = self.resolve_hoist_domain(domain, scope, primed)?;
        let shape = hdom.shape();
        let cp = self.save_checkpoint();
        let compiled = self.compile_hoisted_quant_inner(
            (is_forall, var),
            hdom,
            shape,
            (antecedent, consequent),
            (scope, primed),
        );
        if compiled.is_none() {
            self.restore_checkpoint(cp);
        }
        compiled
    }

    fn compile_hoisted_exists_or(
        &mut self,
        var: &'src str,
        hdom: HoistDomain,
        shape: Option<ElemShape>,
        branches: &[&'ast Expr<'src>],
        (scope, primed): (&Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let saved_locals = self.locals.clone();
        let saved_shapes = self.ref_shapes.len();
        if let Some(sh) = shape {
            self.ref_shapes.push((SENTINEL_REF, sh));
        }
        self.locals.push((var, LocalVal::Ref(SENTINEL_REF)));
        let mut parts = Vec::with_capacity(branches.len());
        let mut ok = true;
        for &b in branches {
            let mut flat = Vec::new();
            if self
                .flatten_antecedent(b, scope, primed, shape, 0, &mut flat)
                .is_none()
            {
                ok = false;
                break;
            }
            let part = partition_conjuncts(flat);
            if (part.0.is_empty() && part.2.is_empty())
                || part.1.is_empty()
                || (!part.2.is_empty() && part.3 > 0 && shape.is_none())
            {
                ok = false;
                break;
            }
            parts.push(part);
        }
        self.locals = saved_locals;
        if !ok {
            self.ref_shapes.truncate(saved_shapes);
            return None;
        }
        let res = self.emit_hoisted_exists_or_body(var, hdom, shape, &parts);
        self.ref_shapes.truncate(saved_shapes);
        res
    }

    fn emit_hoisted_exists_or_body(
        &mut self,
        var: &'src str,
        hdom: HoistDomain,
        shape: Option<ElemShape>,
        parts: &[HoistBranchPart<'ast, 'src>],
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool { dst, val: false })?;
        let outer_saved_ref = self.next_ref;
        let mut branch_plans = Vec::with_capacity(parts.len());
        for (prefix, dep, suffix, witness_count) in parts {
            let bp =
                self.emit_exists_or_branch_pre((prefix, dep, suffix, *witness_count), shape, mark)?;
            branch_plans.push(bp);
        }
        let mut enter_jmps = Vec::with_capacity(branch_plans.len());
        for &(ok_reg, _) in &branch_plans {
            enter_jmps.push(self.emit(Instr::JumpIfTrue {
                cond: ok_reg,
                target: 0,
            })?);
        }
        let skip_all_jmp = self.emit(Instr::Jump { target: 0 })?;
        let loop_entry_pc = self.cur_pc()?;
        for j in enter_jmps {
            self.patch_jump(j, loop_entry_pc)?;
        }
        if let Some(res) = self.try_emit_exists_or_witness_narrowed(
            (dst, mark, skip_all_jmp, outer_saved_ref),
            &hdom,
            parts,
            &branch_plans,
        ) {
            return Some(res);
        }
        let saved_ref = self.next_ref;
        let saved_shapes = self.ref_shapes.len();
        let (handle, head_pc, done_jmp) = self.open_hoist_domain(hdom)?;
        let real_local = loop_handle_local(&handle);
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var, &handle);
        let hit_jmps =
            self.emit_exists_or_loop_inner(head_pc, mark, parts, &branch_plans, &real_local);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.ref_shapes.truncate(saved_shapes);
        self.next_ref = outer_saved_ref;
        let hit_jmps = hit_jmps?;
        let hit_pc = self.cur_pc()?;
        for j in hit_jmps {
            self.patch_jump(j, hit_pc)?;
        }
        self.emit(Instr::LoadBool { dst, val: true })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        self.patch_jump(skip_all_jmp, end_pc)?;
        Some((dst, RegTy::Bool))
    }

    fn emit_exists_or_branch_pre(
        &mut self,
        (prefix, dep, suffix, witness_count): (
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            &[FlatConjunct<'ast, 'src>],
            usize,
        ),
        shape: Option<ElemShape>,
        mark: u8,
    ) -> Option<(Reg, Dep0Plan)> {
        let ok_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBool {
            dst: ok_reg,
            val: true,
        })?;
        let mut prefix_fails = Vec::new();
        for c in prefix {
            let r = self.compile_flat_conjunct(c)?;
            prefix_fails.push(self.emit(Instr::JumpIfFalse { cond: r, target: 0 })?);
            self.reclaim_temps(mark);
        }
        let mut suffix_fails = Vec::new();
        for c in suffix {
            let r = self.compile_flat_conjunct(c)?;
            suffix_fails.push(self.emit(Instr::JumpIfFalse { cond: r, target: 0 })?);
            self.reclaim_temps(mark);
        }
        let (dep0_plan, pre_fails) = self.try_hoist_dep0(dep.first(), shape, mark)?;
        prefix_fails.extend(pre_fails);
        let done_ok_jmp = self.emit(Instr::Jump { target: 0 })?;
        if !suffix_fails.is_empty() && witness_count > 0 {
            let witness_pc = self.cur_pc()?;
            for j in suffix_fails {
                self.patch_jump(j, witness_pc)?;
            }
            let sh = shape?;
            for c in &dep[..witness_count] {
                self.emit_conjunct_witness(c, sh)?;
                self.reclaim_temps(mark);
            }
            let fail_pc = self.cur_pc()?;
            for j in prefix_fails {
                self.patch_jump(j, fail_pc)?;
            }
        } else {
            let fail_pc = self.cur_pc()?;
            for j in prefix_fails.into_iter().chain(suffix_fails) {
                self.patch_jump(j, fail_pc)?;
            }
        }
        self.emit(Instr::LoadBool {
            dst: ok_reg,
            val: false,
        })?;
        let after_pc = self.cur_pc()?;
        self.patch_jump(done_ok_jmp, after_pc)?;
        Some((ok_reg, dep0_plan))
    }

    fn try_emit_exists_or_witness_narrowed(
        &mut self,
        (dst, mark, skip_all_jmp, outer_saved_ref): (Reg, u8, u16, RefSlot),
        hdom: &HoistDomain,
        parts: &[HoistBranchPart<'ast, 'src>],
        branch_plans: &[(Reg, Dep0Plan)],
    ) -> Option<(Reg, RegTy)> {
        if let HoistDomain::Table { slices, .. } = hdom
            && slices.len() > super::witness::MAX_TABLE_WITNESS_SLICES
        {
            return None;
        }
        let all_unique =
            parts
                .iter()
                .zip(branch_plans.iter())
                .all(|((_, dep, _, _), (_, plan))| {
                    dep.len() == 1
                        && matches!(
                            plan,
                            Dep0Plan::HoistedVarEq { negate: false, .. }
                                | Dep0Plan::HoistedOverlay { .. }
                        )
                });
        if !all_unique {
            return None;
        }
        let rec_bitset = self.try_table_rec_seq_bitset(hdom);
        let cp = self.save_checkpoint();
        let res = (|| {
            let mut hit_jmps = Vec::with_capacity(branch_plans.len());
            for &(ok_reg, ref plan) in branch_plans {
                let hit =
                    self.emit_exists_or_branch_witness(ok_reg, plan, hdom, rec_bitset, mark)?;
                hit_jmps.push(hit);
            }
            let miss_jmp = self.emit(Instr::Jump { target: 0 })?;
            let hit_pc = self.cur_pc()?;
            for j in hit_jmps {
                self.patch_jump(j, hit_pc)?;
            }
            self.emit(Instr::LoadBool { dst, val: true })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(miss_jmp, end_pc)?;
            self.patch_jump(skip_all_jmp, end_pc)?;
            self.next_ref = outer_saved_ref;
            Some((dst, RegTy::Bool))
        })();
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn emit_exists_or_branch_witness(
        &mut self,
        ok_reg: Reg,
        plan: &Dep0Plan,
        hdom: &HoistDomain,
        rec_bitset: Option<(FieldId, super::super::value::UnivId, u64)>,
        mark: u8,
    ) -> Option<u16> {
        let skip = self.emit(Instr::JumpIfFalse {
            cond: ok_reg,
            target: 0,
        })?;
        let in_dom = match *plan {
            Dep0Plan::HoistedVarEq { rhs, .. } => self.emit_domain_membership(hdom, rhs)?,
            Dep0Plan::HoistedOverlay {
                target_seq,
                field,
                off_reg,
                len_reg,
            } => {
                if let Some((bf, univ, mask)) = rec_bitset
                    && bf == field
                {
                    self.emit_seq_slice_in_bitset(
                        super::witness::RecSliceSrc::Reg(target_seq),
                        (off_reg, len_reg),
                        (univ, mask),
                    )?
                } else {
                    let w_reg = self.emit_rec_slice_witness(
                        super::witness::RecSliceSrc::Reg(target_seq),
                        field,
                        off_reg,
                        len_reg,
                    )?;
                    self.emit_domain_membership(hdom, w_reg)?
                }
            }
            _ => return None,
        };
        let hit = self.emit(Instr::JumpIfTrue {
            cond: in_dom,
            target: 0,
        })?;
        self.reclaim_temps(mark);
        let next_pc = self.cur_pc()?;
        self.patch_jump(skip, next_pc)?;
        Some(hit)
    }

    fn emit_exists_or_loop_inner(
        &mut self,
        head_pc: u16,
        mark: u8,
        parts: &[HoistBranchPart<'ast, 'src>],
        branch_plans: &[(Reg, Dep0Plan)],
        real_local: &LocalVal<'ast, 'src>,
    ) -> Option<Vec<u16>> {
        let mut hit_jmps = Vec::with_capacity(parts.len());
        for ((_, dep, _, _), (ok_reg, dep0_plan)) in parts.iter().zip(branch_plans.iter()) {
            let mut next_jmps = vec![self.emit(Instr::JumpIfFalse {
                cond: *ok_reg,
                target: 0,
            })?];
            for (i, c) in dep.iter().enumerate() {
                let cond = if i == 0 && !matches!(dep0_plan, Dep0Plan::None) {
                    self.emit_dep0_fast_check(dep0_plan, real_local)?
                } else {
                    self.compile_dep_conjunct(c, real_local)?
                };
                next_jmps.push(self.emit(Instr::JumpIfFalse { cond, target: 0 })?);
                self.reclaim_temps(mark);
            }
            hit_jmps.push(self.emit(Instr::Jump { target: 0 })?);
            let next_pc = self.cur_pc()?;
            for j in next_jmps {
                self.patch_jump(j, next_pc)?;
            }
        }
        self.emit(Instr::Jump { target: head_pc })?;
        Some(hit_jmps)
    }

    fn compile_hoisted_quant_inner(
        &mut self,
        (is_forall, var): (bool, &'src str),
        hdom: HoistDomain,
        shape: Option<ElemShape>,
        (antecedent, consequent): (&'ast Expr<'src>, Option<&'ast Expr<'src>>),
        (scope, primed): (&Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let saved_locals = self.locals.clone();
        let saved_shapes = self.ref_shapes.len();
        if let Some(sh) = shape {
            self.ref_shapes.push((SENTINEL_REF, sh));
        }
        self.locals.push((var, LocalVal::Ref(SENTINEL_REF)));
        let mut flat = Vec::new();
        let ok = self.flatten_antecedent(antecedent, scope, primed, shape, 0, &mut flat);
        self.locals = saved_locals;
        ok?;
        let (prefix, dep, suffix, witness_count) = partition_conjuncts(flat);
        if let Some(res) = self.try_compile_witness_narrowed(
            (is_forall, var),
            &hdom,
            shape,
            (&prefix, &dep, &suffix, witness_count),
            (consequent, scope, primed),
        ) {
            self.ref_shapes.truncate(saved_shapes);
            return Some(res);
        }
        if prefix.is_empty() && suffix.is_empty() {
            self.ref_shapes.truncate(saved_shapes);
            return None;
        }
        if !suffix.is_empty() && witness_count > 0 && shape.is_none() {
            self.ref_shapes.truncate(saved_shapes);
            return None;
        }
        let res = self.emit_hoisted_quant_body(
            (is_forall, var),
            hdom,
            shape,
            (&prefix, &dep, &suffix, witness_count),
            (consequent, scope, primed),
        );
        self.ref_shapes.truncate(saved_shapes);
        res
    }

    fn emit_hoisted_quant_body(
        &mut self,
        (is_forall, var): (bool, &'src str),
        hdom: HoistDomain,
        shape: Option<ElemShape>,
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
        let outer_saved_ref = self.next_ref;
        let (dep0_plan, pre_fails) = self.try_hoist_dep0(dep.first(), shape, mark)?;
        prefix_fails.extend(pre_fails);
        let extra_short = self.try_emit_concat3_unique_witness(
            (is_forall, var, mark),
            (&hdom, shape, dep, &dep0_plan),
            (consequent, scope, primed),
            &mut prefix_fails,
        );
        let saved_ref = self.next_ref;
        let saved_shapes = self.ref_shapes.len();
        let (handle, head_pc, done_jmp) = self.open_hoist_domain(hdom)?;
        let real_local = loop_handle_local(&handle);
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var, &handle);
        let loop_ok = self.emit_hoisted_loop_inner(
            (is_forall, head_pc, mark),
            dep,
            &dep0_plan,
            &real_local,
            (consequent, scope, primed),
        );
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.ref_shapes.truncate(saved_shapes);
        let short_jmp = loop_ok?;
        let res = self.finish_hoisted_quant(
            (is_forall, dst, mark),
            (done_jmp, short_jmp, extra_short),
            (&prefix_fails, &suffix_fails),
            (&dep[..witness_count], shape),
        );
        self.next_ref = outer_saved_ref;
        res
    }

    fn try_emit_concat3_unique_witness(
        &mut self,
        (is_forall, var, mark): (bool, &'src str, u8),
        (hdom, shape, dep, dep0_plan): (
            &HoistDomain,
            Option<ElemShape>,
            &[FlatConjunct<'ast, 'src>],
            &Dep0Plan,
        ),
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
        end_fails: &mut Vec<u16>,
    ) -> Option<u16> {
        if dep.len() != 1 {
            return None;
        }
        let &Dep0Plan::HoistedRecConcat3 {
            target_seq,
            field,
            off_reg,
            mid_len_reg,
        } = dep0_plan
        else {
            return None;
        };
        let ElemShape::RecordSingleSeq { len: len_spec, .. } = shape? else {
            return None;
        };
        if let HoistDomain::Table { slices, .. } = hdom
            && slices.len() > super::witness::MAX_TABLE_WITNESS_SLICES
        {
            return None;
        }
        let cp = self.save_checkpoint();
        let saved_fails = end_fails.len();
        let rec_bitset = self.try_table_rec_seq_bitset(hdom);
        let res = (|| {
            if let Some((bf, univ, mask)) = rec_bitset
                && bf == field
            {
                self.emit_concat3_bitset_prefix(
                    (is_forall, var, mark),
                    (target_seq, field, off_reg, mid_len_reg),
                    (univ, mask),
                    (consequent, scope, primed),
                    end_fails,
                )?;
            }
            self.emit_concat3_exact_len_witness(
                (is_forall, var, mark),
                (hdom, len_spec, rec_bitset.is_some()),
                (target_seq, field, off_reg, mid_len_reg),
                (consequent, scope, primed),
                end_fails,
            )
        })();
        if res.is_none() {
            end_fails.truncate(saved_fails);
            self.restore_checkpoint(cp);
        }
        res
    }

    fn emit_concat3_bitset_prefix(
        &mut self,
        (is_forall, var, mark): (bool, &'src str, u8),
        (target_seq, field, off_reg, mid_len_reg): (RefSlot, FieldId, Reg, Reg),
        (univ, bits): (super::super::value::UnivId, u64),
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
        end_fails: &mut Vec<u16>,
    ) -> Option<()> {
        let prefix_ok = self.emit_seq_slice_in_bitset(
            super::witness::RecSliceSrc::Ref(target_seq),
            (off_reg, mid_len_reg),
            (univ, bits),
        )?;
        end_fails.push(self.emit(Instr::JumpIfFalse {
            cond: prefix_ok,
            target: 0,
        })?);
        self.reclaim_temps(mark);
        if is_forall
            && let Some(cons) = consequent
            && let Some((w_var, lo_e, hi_e, rs, body_e)) =
                self.match_prefix_slice_exists(cons, var, field, scope, primed)
        {
            let (lo_r, _) = self.compile_expr(lo_e, &rs, primed)?;
            let (hi_r, _) = self.compile_expr(hi_e, &rs, primed)?;
            let in_rng = self.alloc_reg()?;
            self.emit(Instr::IntInRange {
                dst: in_rng,
                val: mid_len_reg,
                lo: lo_r,
                hi: hi_r,
            })?;
            let skip_prefix = self.emit(Instr::JumpIfFalse {
                cond: in_rng,
                target: 0,
            })?;
            let w_reg = self.emit_rec_slice_witness(
                super::witness::RecSliceSrc::Ref(target_seq),
                field,
                off_reg,
                mid_len_reg,
            )?;
            let local_len = self.locals.len();
            self.locals.push((var, LocalVal::Reg(w_reg, RegTy::Boxed)));
            self.locals
                .push((w_var, LocalVal::Reg(mid_len_reg, RegTy::Int)));
            let compiled = self.compile_expr(body_e, scope, primed);
            self.locals.truncate(local_len);
            let (br, _) = compiled?;
            end_fails.push(self.emit(Instr::JumpIfTrue {
                cond: br,
                target: 0,
            })?);
            let after_pc = self.cur_pc()?;
            self.patch_jump(skip_prefix, after_pc)?;
            self.reclaim_temps(mark);
        }
        Some(())
    }

    fn emit_concat3_exact_len_witness(
        &mut self,
        (is_forall, var, mark): (bool, &'src str, u8),
        (hdom, len_spec, checked_bitset): (&HoistDomain, SeqLenSpec, bool),
        (target_seq, field, off_reg, mid_len_reg): (RefSlot, FieldId, Reg, Reg),
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
        end_fails: &mut Vec<u16>,
    ) -> Option<u16> {
        let dom_len_reg = match len_spec {
            SeqLenSpec::Const(n) => {
                let r = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst: r, imm: n })?;
                r
            }
            SeqLenSpec::Reg(r) => r,
        };
        let eq_len = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst: eq_len,
            lhs: mid_len_reg,
            rhs: dom_len_reg,
            negate: false,
        })?;
        let fallback_jmp = self.emit(Instr::JumpIfFalse {
            cond: eq_len,
            target: 0,
        })?;
        let w_reg = self.emit_rec_slice_witness(
            super::witness::RecSliceSrc::Ref(target_seq),
            field,
            off_reg,
            mid_len_reg,
        )?;
        if !checked_bitset {
            let in_dom = self.emit_domain_membership(hdom, w_reg)?;
            end_fails.push(self.emit(Instr::JumpIfFalse {
                cond: in_dom,
                target: 0,
            })?);
        }
        let short_jmp = self.emit_witness_consequent(
            (is_forall, var, mark),
            &LocalVal::Reg(w_reg, RegTy::Boxed),
            (consequent, scope, primed),
        )?;
        if consequent.is_some() {
            end_fails.push(self.emit(Instr::Jump { target: 0 })?);
        }
        let fallback_pc = self.cur_pc()?;
        self.patch_jump(fallback_jmp, fallback_pc)?;
        self.reclaim_temps(mark);
        Some(short_jmp)
    }

    fn match_prefix_slice_exists(
        &self,
        cons: &'ast Expr<'src>,
        var: &'src str,
        field: FieldId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(
        &'src str,
        &'ast Expr<'src>,
        &'ast Expr<'src>,
        Scope<'ast, 'src>,
        &'ast Expr<'src>,
    )> {
        let ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } = &strip_group(cons).kind
        else {
            return None;
        };
        let [bound] = bounds.as_slice() else {
            return None;
        };
        let diodor_syntax::Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [w_name] = names.as_slice() else {
            return None;
        };
        if w_name.text == var {
            return None;
        }
        let (lo_e, hi_e, rs, _) = self.match_range_expr(&bound.domain, scope, primed)?;
        let fname = self.fields.get(usize::from(field))?.as_ref();
        self.expr_uses_var_only_via_prefix_slice(body, (var, w_name.text, fname), scope, 0)
            .then_some((w_name.text, lo_e, hi_e, rs, body))
    }

    fn expr_uses_var_only_via_prefix_slice(
        &self,
        expr: &'ast Expr<'src>,
        (var, w_var, fname): (&'src str, &'src str, &str),
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth > 12 {
            return false;
        }
        let rec =
            |e| self.expr_uses_var_only_via_prefix_slice(e, (var, w_var, fname), scope, depth + 1);
        match &strip_group(expr).kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::StateRead { .. }
            | ExprKind::GlobalRead { .. }
            | ExprKind::ConstSlot { .. } => true,
            ExprKind::Identifier(n) => *n != var,
            ExprKind::Prefix { operand, .. }
            | ExprKind::Postfix { operand, .. }
            | ExprKind::Field {
                target: operand, ..
            } => rec(operand),
            ExprKind::Binary { left, right, .. } => rec(left) && rec(right),
            ExprKind::Call { name, arguments } => self.call_uses_var_only_via_prefix_slice(
                (name.text, None, arguments),
                (var, w_var, fname),
                scope,
                depth,
            ),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.call_uses_var_only_via_prefix_slice(
                (name.text, Some(*slot), arguments),
                (var, w_var, fname),
                scope,
                depth,
            ),
            ExprKind::Qualified {
                qualifier,
                arguments,
                ..
            } => rec(qualifier) && arguments.iter().all(rec),
            _ => false,
        }
    }

    fn call_uses_var_only_via_prefix_slice(
        &self,
        (name, slot, args): (&'src str, Option<usize>, &'ast [Expr<'src>]),
        (var, w_var, fname): (&'src str, &'src str, &str),
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if args.len() == 3
            && matches!(strip_group(&args[0]).kind, ExprKind::Identifier(n) if n == var)
            && matches!(strip_group(&args[1]).kind, ExprKind::Int(0))
            && matches!(strip_group(&args[2]).kind, ExprKind::Identifier(n) if n == w_var)
            && self.is_rec_zero_slice_op(name, slot, fname, scope)
        {
            return true;
        }
        args.iter().all(|a| {
            self.expr_uses_var_only_via_prefix_slice(a, (var, w_var, fname), scope, depth + 1)
        })
    }

    fn is_rec_zero_slice_op(
        &self,
        name: &'src str,
        slot: Option<usize>,
        fname: &str,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return false;
        }
        let Some(op) = self.resolve_global_op(name, slot) else {
            return false;
        };
        let Target::Definition { parameters, body } = op.target else {
            return false;
        };
        let mut it = parameters.iter();
        let (
            Some(Parameter::Value(p0)),
            Some(Parameter::Value(p1)),
            Some(Parameter::Value(p2)),
            None,
        ) = (it.next(), it.next(), it.next(), it.next())
        else {
            return false;
        };
        let ExprKind::Record(fields) = &strip_group(body).kind else {
            return false;
        };
        let [only] = fields.as_slice() else {
            return false;
        };
        if only.name.text != fname {
            return false;
        }
        let (sname, sub_slot, sargs) = match &strip_group(&only.value).kind {
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            _ => return false,
        };
        if sargs.len() != 3 || op.scope.lookup(sname).is_some() {
            return false;
        }
        let sub_ok = self
            .resolve_global_op(sname, sub_slot)
            .is_some_and(|s| matches!(s.target, Target::Builtin(Builtin::SubSeq)));
        sub_ok && Self::is_zero_slice_subseq_args(sargs, (p0, p1, p2), fname)
    }

    fn is_zero_slice_subseq_args(
        sargs: &[Expr<'_>],
        (p0, p1, p2): (&str, &str, &str),
        fname: &str,
    ) -> bool {
        matches!(
            &strip_group(&sargs[0]).kind,
            ExprKind::Field { target, field }
                if field.text == fname
                    && matches!(strip_group(target).kind, ExprKind::Identifier(n) if n == p0)
        ) && matches!(
            &strip_group(&sargs[1]).kind,
            ExprKind::Binary { left, operator, right }
                if operator.kind == OperatorKind::Plus
                    && matches!(strip_group(left).kind, ExprKind::Identifier(n) if n == p1)
                    && matches!(strip_group(right).kind, ExprKind::Int(1))
        ) && matches!(strip_group(&sargs[2]).kind, ExprKind::Identifier(n) if n == p2)
    }

    fn emit_hoisted_loop_inner(
        &mut self,
        (is_forall, head_pc, mark): (bool, u16, u8),
        dep: &[FlatConjunct<'ast, 'src>],
        dep0_plan: &Dep0Plan,
        real_local: &LocalVal<'ast, 'src>,
        (consequent, scope, primed): (Option<&'ast Expr<'src>>, &Scope<'ast, 'src>, bool),
    ) -> Option<u16> {
        for (i, c) in dep.iter().enumerate() {
            let cond = if i == 0 && !matches!(dep0_plan, Dep0Plan::None) {
                self.emit_dep0_fast_check(dep0_plan, real_local)?
            } else {
                self.compile_dep_conjunct(c, real_local)?
            };
            let _: u16 = self.emit(Instr::JumpIfFalse {
                cond,
                target: head_pc,
            })?;
            self.reclaim_temps(mark);
        }
        let short_jmp = if let Some(cons) = consequent {
            let (br, _) = self.compile_expr(cons, scope, primed)?;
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
            self.emit(Instr::Jump { target: head_pc })?;
            j
        } else {
            self.emit(Instr::Jump { target: 0 })?
        };
        Some(short_jmp)
    }

    fn finish_hoisted_quant(
        &mut self,
        (is_forall, dst, mark): (bool, Reg, u8),
        (done_jmp, short_jmp, extra_short): (u16, u16, Option<u16>),
        (prefix_fails, suffix_fails): (&[u16], &[u16]),
        (witness_deps, shape): (&[FlatConjunct<'ast, 'src>], Option<ElemShape>),
    ) -> Option<(Reg, RegTy)> {
        let short_pc = self.cur_pc()?;
        self.patch_jump(short_jmp, short_pc)?;
        if let Some(es) = extra_short {
            self.patch_jump(es, short_pc)?;
        }
        self.emit(Instr::LoadBool {
            dst,
            val: !is_forall,
        })?;
        let mut end_jumps = Vec::new();
        if !suffix_fails.is_empty() && !witness_deps.is_empty() {
            end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
            let done_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, done_pc)?;
            end_jumps.push(self.emit(Instr::Jump { target: 0 })?);
            let witness_pc = self.cur_pc()?;
            for &j in suffix_fails {
                self.patch_jump(j, witness_pc)?;
            }
            let sh = shape?;
            for c in witness_deps {
                self.emit_conjunct_witness(c, sh)?;
                self.reclaim_temps(mark);
            }
        } else {
            let done_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, done_pc)?;
            for &j in suffix_fails {
                self.patch_jump(j, done_pc)?;
            }
        }
        let end_pc = self.cur_pc()?;
        for &j in prefix_fails {
            self.patch_jump(j, end_pc)?;
        }
        for j in end_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some((dst, RegTy::Bool))
    }

    fn resolve_hoist_domain(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<HoistDomain> {
        let dom = strip_group(domain);
        if let Some((lo_e, hi_e, rs, _)) = self.match_range_expr(dom, scope, primed)
            && let (Some(lo), Some(hi)) = (
                self.try_eval_const(lo_e, &rs).and_then(|v| v.as_int()),
                self.try_eval_const(hi_e, &rs).and_then(|v| v.as_int()),
            )
            && lo <= hi
            && hi < i32::MAX
        {
            return Some(HoistDomain::IntRange { lo, hi });
        }
        if let Some(vals) = self.try_materialize_const_domain(dom, scope) {
            if vals.is_empty() {
                return None;
            }
            let shape = self.infer_domain_shape(&vals);
            return Some(HoistDomain::Dom { vals, shape });
        }
        if let Some((low, idx_reg, slices, shape)) =
            self.try_materialize_param_const_table(dom, scope)
            && slices.iter().all(|s| !s.is_empty())
        {
            return Some(HoistDomain::Table {
                low,
                idx_reg,
                slices,
                shape,
            });
        }
        None
    }

    fn open_hoist_domain(&mut self, hdom: HoistDomain) -> Option<(LoopHandle, u16, u16)> {
        match hdom {
            HoistDomain::Table {
                low,
                idx_reg,
                slices,
                shape,
            } => {
                let table = self.intern_const_domain_table(low, slices)?;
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
            HoistDomain::Dom { vals, .. } => {
                if let Some((u, mask)) = self.try_vals_as_bitset(&vals) {
                    return self.open_const_bitset_loop(u, mask);
                }
                self.open_const_dom_loop(vals)
            }
            HoistDomain::IntRange { lo, hi } => {
                let lo_r = self.alloc_reg()?;
                let hi_r = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst: lo_r, imm: lo })?;
                self.emit(Instr::LoadInt { dst: hi_r, imm: hi })?;
                let iter = self.alloc_iter()?;
                let reg = self.alloc_pinned_reg()?;
                self.emit(Instr::IterIntInit {
                    iter,
                    lo: lo_r,
                    hi: hi_r,
                })?;
                let head_pc = self.cur_pc()?;
                let done_jmp = self.emit(Instr::IterIntNext {
                    iter,
                    dst: reg,
                    done: 0,
                })?;
                let h = LoopHandle::Int {
                    reg,
                    const_range: None,
                };
                Some((h, head_pc, done_jmp))
            }
        }
    }

    fn flatten_antecedent(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        shape: Option<ElemShape>,
        depth: usize,
        out: &mut Vec<FlatConjunct<'ast, 'src>>,
    ) -> Option<()> {
        if depth >= MAX_HOIST_DEPTH {
            return None;
        }
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                for item in items {
                    self.flatten_antecedent(&item.operand, scope, primed, shape, depth + 1, out)?;
                }
                Some(())
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.flatten_antecedent(left, scope, primed, shape, depth + 1, out)?;
                self.flatten_antecedent(right, scope, primed, shape, depth + 1, out)
            }
            ExprKind::Let { definitions, body } => {
                self.flatten_let_antecedent((definitions, body), scope, primed, shape, depth, out)
            }
            ExprKind::Call { name, arguments } => self.flatten_call_antecedent(
                (name.text, None, arguments),
                expr,
                (scope, primed),
                shape,
                depth,
                out,
            ),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.flatten_call_antecedent(
                (name.text, Some(*slot), arguments),
                expr,
                (scope, primed),
                shape,
                depth,
                out,
            ),
            _ => {
                let uses_var = self.expr_uses_sentinel(expr, scope, &self.locals, shape, 0);
                out.push(FlatConjunct {
                    expr,
                    scope: scope.clone(),
                    locals: self.snapshot_locals(),
                    primed,
                    uses_var,
                });
                Some(())
            }
        }
    }

    fn flatten_let_antecedent(
        &mut self,
        (definitions, body): (&'ast [LocalDefinition<'src>], &'ast Expr<'src>),
        scope: &Scope<'ast, 'src>,
        primed: bool,
        shape: Option<ElemShape>,
        depth: usize,
        out: &mut Vec<FlatConjunct<'ast, 'src>>,
    ) -> Option<()> {
        let saved_len = self.locals.len();
        for def in definitions {
            let LocalDefinitionKind::Operator {
                name: OperatorName::Named(op_name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                self.locals.truncate(saved_len);
                return None;
            };
            let snap = self.snapshot_locals();
            let stack = self.snapshot_stack();
            let local_val = if parameters.is_empty() {
                let uses_var = self.expr_uses_sentinel(def_body, scope, &self.locals, shape, 0);
                if !uses_var
                    && let Some(bit) = self.alloc_lazy_bit()
                    && let Some(reg) = self.alloc_pinned_reg()
                {
                    if self.loop_depth > 0 {
                        self.emit(Instr::ClearLazyDone { bit })?;
                    }
                    LocalVal::Lazy {
                        bit,
                        reg,
                        expr: def_body,
                        scope: scope.clone(),
                        snap,
                        stack,
                        primed,
                    }
                } else {
                    LocalVal::Ast {
                        expr: def_body,
                        scope: scope.clone(),
                        snap,
                        stack,
                        primed,
                    }
                }
            } else {
                LocalVal::Op {
                    closure: OperatorClosure {
                        target: Target::Definition {
                            parameters: crate::environment::Parameters::Local(parameters),
                            body: def_body,
                        },
                        scope: scope.clone(),
                        local: None,
                    },
                    snap,
                }
            };
            self.locals.push((op_name.text, local_val));
        }
        let res = self.flatten_antecedent(body, scope, primed, shape, depth + 1, out);
        self.locals.truncate(saved_len);
        res
    }

    fn flatten_call_antecedent(
        &mut self,
        (name, slot, args): (&'src str, Option<usize>, &'ast [Expr<'src>]),
        orig_expr: &'ast Expr<'src>,
        (scope, primed): (&Scope<'ast, 'src>, bool),
        shape: Option<ElemShape>,
        depth: usize,
        out: &mut Vec<FlatConjunct<'ast, 'src>>,
    ) -> Option<()> {
        let arg_uses_var = args
            .iter()
            .any(|a| self.expr_uses_sentinel(a, scope, &self.locals, shape, 0));
        if !arg_uses_var || self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            out.push(FlatConjunct {
                expr: orig_expr,
                scope: scope.clone(),
                locals: self.snapshot_locals(),
                primed,
                uses_var: arg_uses_var,
            });
            return Some(());
        }
        let op = self.resolve_global_op(name, slot).cloned()?;
        let Target::Definition { parameters, body } = op.target else {
            out.push(FlatConjunct {
                expr: orig_expr,
                scope: scope.clone(),
                locals: self.snapshot_locals(),
                primed,
                uses_var: true,
            });
            return Some(());
        };
        if parameters.len() != args.len() {
            return None;
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        let bound = self.bind_hoist_args(parameters, args, scope, primed)?;
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.flatten_antecedent(body, &op.scope, primed, shape, depth + 1, out);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    fn bind_hoist_args(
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
            let local = if let ExprKind::Identifier(id) = strip_group(a).kind
                && let Some(loc) = self.lookup_local(id)
                && !matches!(loc, LocalVal::Op { .. })
            {
                loc
            } else if let Some(val) = self.try_eval_const(a, scope) {
                LocalVal::Const(val)
            } else {
                LocalVal::Ast {
                    expr: a,
                    scope: scope.clone(),
                    snap: Rc::clone(&snap),
                    stack: Rc::clone(&stack),
                    primed,
                }
            };
            bound.push((pname, local));
        }
        Some(bound)
    }

    pub(super) fn compile_flat_conjunct(&mut self, c: &FlatConjunct<'ast, 'src>) -> Option<Reg> {
        let saved = std::mem::replace(&mut self.locals, c.locals.to_vec());
        let res = self.compile_expr(c.expr, &c.scope, c.primed);
        self.locals = saved;
        res.map(|(r, _)| r)
    }

    pub(super) fn compile_dep_conjunct(
        &mut self,
        c: &FlatConjunct<'ast, 'src>,
        real_local: &LocalVal<'ast, 'src>,
    ) -> Option<Reg> {
        let replaced = replace_sentinel_slice(&c.locals, real_local);
        let saved = std::mem::replace(&mut self.locals, replaced);
        let res = self.compile_expr(c.expr, &c.scope, c.primed);
        self.locals = saved;
        res.map(|(r, _)| r)
    }

    fn try_hoist_dep0(
        &mut self,
        first: Option<&FlatConjunct<'ast, 'src>>,
        shape: Option<ElemShape>,
        mark: u8,
    ) -> Option<(Dep0Plan, Vec<u16>)> {
        let Some(c) = first else {
            return Some((Dep0Plan::None, Vec::new()));
        };
        match self.try_hoist_dep0_rhs(c, shape) {
            HoistRhsOutcome::Matched(rhs, negate) => {
                return Some((Dep0Plan::HoistedVarEq { rhs, negate }, Vec::new()));
            }
            HoistRhsOutcome::Failed => return None,
            HoistRhsOutcome::NotApplicable => {}
        }
        if let Some((plan, fails)) = self.try_hoist_dep0_concat3(c, shape, mark) {
            return Some((plan, fails));
        }
        if let Some((plan, fails)) = self.try_hoist_dep0_overlay(c, shape, mark) {
            return Some((plan, fails));
        }
        Some((Dep0Plan::None, Vec::new()))
    }

    fn try_hoist_dep0_rhs(
        &mut self,
        c: &FlatConjunct<'ast, 'src>,
        shape: Option<ElemShape>,
    ) -> HoistRhsOutcome {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(c.expr).kind
        else {
            return HoistRhsOutcome::NotApplicable;
        };
        if !matches!(operator.kind, OperatorKind::Equal | OperatorKind::NotEqual) {
            return HoistRhsOutcome::NotApplicable;
        }
        let negate = operator.kind == OperatorKind::NotEqual;
        let rhs_expr = if Self::expr_is_bare_sentinel(left, &c.locals)
            && !self.expr_uses_sentinel(right, &c.scope, &c.locals, shape, 0)
            && !is_trivial_expr(right)
        {
            right
        } else if Self::expr_is_bare_sentinel(right, &c.locals)
            && !self.expr_uses_sentinel(left, &c.scope, &c.locals, shape, 0)
            && !is_trivial_expr(left)
        {
            left
        } else {
            return HoistRhsOutcome::NotApplicable;
        };
        let saved = std::mem::replace(&mut self.locals, c.locals.to_vec());
        let compiled = self.compile_expr(rhs_expr, &c.scope, c.primed);
        self.locals = saved;
        let Some((tmp, _)) = compiled else {
            return HoistRhsOutcome::Failed;
        };
        let Some(pinned) = self.alloc_pinned_reg() else {
            return HoistRhsOutcome::Failed;
        };
        if self
            .emit(Instr::Move {
                dst: pinned,
                src: tmp,
            })
            .is_none()
        {
            return HoistRhsOutcome::Failed;
        }
        HoistRhsOutcome::Matched(pinned, negate)
    }

    fn try_hoist_dep0_concat3(
        &mut self,
        c: &FlatConjunct<'ast, 'src>,
        shape: Option<ElemShape>,
        mark: u8,
    ) -> Option<(Dep0Plan, Vec<u16>)> {
        let sh @ ElemShape::RecordSingleSeq {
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
        let fname = self.fields.get(usize::from(fid))?.to_string();
        let rhs_ce = CaptExpr {
            expr: rhs_e,
            scope: c.scope.clone(),
            locals: Rc::clone(&c.locals),
            primed: c.primed,
        };
        let (a_ce, lo_ce, hi_ce, c_ce) = self.match_rec_concat3(&rhs_ce, &fname, sh)?;
        let cp = self.save_checkpoint();
        let emitted = self.emit_hoisted_concat3_pre(
            (target_e, c),
            (&a_ce, &lo_ce, &hi_ce, &c_ce),
            (fid, len_spec, elem, mark),
        );
        if emitted.is_none() {
            self.restore_checkpoint(cp);
        }
        emitted
    }

    fn emit_hoisted_concat3_pre(
        &mut self,
        (target_e, c): (&'ast Expr<'src>, &FlatConjunct<'ast, 'src>),
        (a_ce, lo_ce, hi_ce, c_ce): (
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
            &CaptExpr<'ast, 'src>,
        ),
        (fid, len_spec, elem, mark): (FieldId, SeqLenSpec, ElemScalarClass, u8),
    ) -> Option<(Dep0Plan, Vec<u16>)> {
        let reg_a = self.compile_capt_expr(a_ce)?;
        let off_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::BoxLen {
            dst: off_reg,
            target: reg_a,
        })?;
        let mid_len_reg = self.emit_concat3_mid_bounds(lo_ce, hi_ce, len_spec)?;
        let reg_c = self.compile_capt_expr(c_ce)?;
        let len_c = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst: len_c,
            target: reg_c,
        })?;
        let target_seq = self.emit_borrow_checked_rec_seq(target_e, c, fid, elem)?;
        let pre_fails = self.emit_concat3_pre_checks(
            target_seq,
            (reg_a, reg_c),
            (off_reg, mid_len_reg, len_c),
        )?;
        self.reclaim_temps(mark);
        Some((
            Dep0Plan::HoistedRecConcat3 {
                target_seq,
                field: fid,
                off_reg,
                mid_len_reg,
            },
            pre_fails,
        ))
    }

    fn emit_concat3_mid_bounds(
        &mut self,
        lo_ce: &CaptExpr<'ast, 'src>,
        hi_ce: &CaptExpr<'ast, 'src>,
        len_spec: SeqLenSpec,
    ) -> Option<Reg> {
        let lo_r = self.compile_capt_expr(lo_ce)?;
        let hi_r = self.compile_capt_expr(hi_ce)?;
        let one_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt { dst: one_r, imm: 1 })?;
        let is_one = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst: is_one,
            lhs: lo_r,
            rhs: one_r,
            negate: false,
        })?;
        let ok_jmp = self.emit(Instr::JumpIfTrue {
            cond: is_one,
            target: 0,
        })?;
        self.emit(Instr::Deopt)?;
        let ok_pc = self.cur_pc()?;
        self.patch_jump(ok_jmp, ok_pc)?;
        let data_len_r = match len_spec {
            SeqLenSpec::Reg(r) => r,
            SeqLenSpec::Const(n) => {
                let r = self.alloc_reg()?;
                self.emit(Instr::LoadInt { dst: r, imm: n })?;
                r
            }
        };
        self.emit(Instr::CheckSubSeqLenBounds {
            len: data_len_r,
            lo: lo_r,
            hi: hi_r,
        })?;
        let zero_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: zero_r,
            imm: 0,
        })?;
        let mid_len_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IntBin {
            dst: mid_len_reg,
            op: IntBinOp::Max,
            lhs: zero_r,
            rhs: hi_r,
        })?;
        Some(mid_len_reg)
    }

    fn emit_borrow_checked_rec_seq(
        &mut self,
        target_e: &'ast Expr<'src>,
        c: &FlatConjunct<'ast, 'src>,
        fid: FieldId,
        elem: ElemScalarClass,
    ) -> Option<RefSlot> {
        let saved = std::mem::replace(&mut self.locals, c.locals.to_vec());
        let tref = self.try_compile_ref(target_e, &c.scope, c.primed);
        self.locals = saved;
        let tref = tref?;
        self.emit(Instr::CheckRefShape {
            src: tref,
            shape: rec_seq_shape(elem),
            field: fid,
        })?;
        let target_seq = self.alloc_ref()?;
        self.emit(Instr::BorrowField {
            dst: target_seq,
            base: tref,
            field: fid,
        })?;
        Some(target_seq)
    }

    fn emit_concat3_pre_checks(
        &mut self,
        target_seq: RefSlot,
        (reg_a, reg_c): (Reg, Reg),
        (off_reg, mid_len_reg, len_c): (Reg, Reg, Reg),
    ) -> Option<Vec<u16>> {
        let mut fails = Vec::with_capacity(3);
        let tlen = self.alloc_reg()?;
        self.emit(Instr::RefLen {
            dst: tlen,
            src: target_seq,
        })?;
        let c_off = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst: c_off,
            op: IntBinOp::Add,
            lhs: off_reg,
            rhs: mid_len_reg,
        })?;
        let exp_len = self.alloc_reg()?;
        self.emit(Instr::IntBin {
            dst: exp_len,
            op: IntBinOp::Add,
            lhs: c_off,
            rhs: len_c,
        })?;
        let len_ok = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst: len_ok,
            lhs: tlen,
            rhs: exp_len,
            negate: false,
        })?;
        fails.push(self.emit(Instr::JumpIfFalse {
            cond: len_ok,
            target: 0,
        })?);
        let zero_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: zero_r,
            imm: 0,
        })?;
        let a_ok = self.alloc_reg()?;
        self.emit(Instr::RefSeqEqRegAt {
            dst: a_ok,
            lhs: target_seq,
            rhs: reg_a,
            off: zero_r,
        })?;
        fails.push(self.emit(Instr::JumpIfFalse {
            cond: a_ok,
            target: 0,
        })?);
        let c_ok = self.alloc_reg()?;
        self.emit(Instr::RefSeqEqRegAt {
            dst: c_ok,
            lhs: target_seq,
            rhs: reg_c,
            off: c_off,
        })?;
        fails.push(self.emit(Instr::JumpIfFalse {
            cond: c_ok,
            target: 0,
        })?);
        Some(fails)
    }

    fn emit_dep0_fast_check(
        &mut self,
        plan: &Dep0Plan,
        real_local: &LocalVal<'ast, 'src>,
    ) -> Option<Reg> {
        match *plan {
            Dep0Plan::HoistedVarEq { rhs, negate } => {
                self.emit_eq_loop_var(real_local, rhs, negate)
            }
            Dep0Plan::HoistedRecConcat3 {
                target_seq,
                field,
                off_reg,
                mid_len_reg,
            } => {
                let LocalVal::Ref(data_slot) = *real_local else {
                    return None;
                };
                let saved_ref = self.next_ref;
                let data_seq = self.alloc_ref()?;
                self.emit(Instr::BorrowField {
                    dst: data_seq,
                    base: data_slot,
                    field,
                })?;
                let dst = self.alloc_reg()?;
                let ok = self.emit(Instr::RefSeqSliceEq {
                    dst,
                    lhs: target_seq,
                    rhs: data_seq,
                    off: off_reg,
                    len: mid_len_reg,
                });
                self.next_ref = saved_ref;
                ok?;
                Some(dst)
            }
            Dep0Plan::HoistedOverlay {
                target_seq,
                field,
                off_reg,
                len_reg,
            } => {
                let LocalVal::Ref(data_slot) = *real_local else {
                    return None;
                };
                let saved_ref = self.next_ref;
                let data_seq = self.alloc_ref()?;
                self.emit(Instr::BorrowField {
                    dst: data_seq,
                    base: data_slot,
                    field,
                })?;
                let dst = self.alloc_reg()?;
                let ok = self.emit(Instr::SeqSliceEqRef {
                    dst,
                    lhs: target_seq,
                    rhs: data_seq,
                    off: off_reg,
                    len: len_reg,
                });
                self.next_ref = saved_ref;
                ok?;
                Some(dst)
            }
            Dep0Plan::None => None,
        }
    }

    pub(super) fn compile_capt_expr(&mut self, ce: &CaptExpr<'ast, 'src>) -> Option<Reg> {
        let saved = std::mem::replace(&mut self.locals, ce.locals.to_vec());
        let res = self.compile_expr(ce.expr, &ce.scope, ce.primed);
        self.locals = saved;
        res.map(|(r, _)| r)
    }

    fn match_rec_concat3(
        &self,
        rhs: &CaptExpr<'ast, 'src>,
        fname: &str,
        shape: ElemShape,
    ) -> Option<(
        CaptExpr<'ast, 'src>,
        CaptExpr<'ast, 'src>,
        CaptExpr<'ast, 'src>,
        CaptExpr<'ast, 'src>,
    )> {
        let outer_seq = self.peel_rec_field(rhs, fname, 0)?;
        let (ab_ce, c_ce) = self.match_concat_pair(&outer_seq, fname, 0)?;
        if self.expr_uses_sentinel(c_ce.expr, &c_ce.scope, &c_ce.locals, Some(shape), 0) {
            return None;
        }
        let (head_ce, mid_ce) = self.match_concat_pair(&ab_ce, fname, 0)?;
        if self.expr_uses_sentinel(
            head_ce.expr,
            &head_ce.scope,
            &head_ce.locals,
            Some(shape),
            0,
        ) {
            return None;
        }
        let (lo_ce, hi_ce) = self.match_sentinel_subseq(&mid_ce, fname, 0)?;
        if self.expr_uses_sentinel(lo_ce.expr, &lo_ce.scope, &lo_ce.locals, Some(shape), 0)
            || self.expr_uses_sentinel(hi_ce.expr, &hi_ce.scope, &hi_ce.locals, Some(shape), 0)
        {
            return None;
        }
        Some((head_ce, lo_ce, hi_ce, c_ce))
    }

    pub(super) fn unwrap_capt_ast(ce: &CaptExpr<'ast, 'src>) -> CaptExpr<'ast, 'src> {
        let mut cur = ce.clone();
        cur.expr = strip_group(cur.expr);
        for _ in 0..8 {
            let ExprKind::Identifier(name) = cur.expr.kind else {
                break;
            };
            let found = cur
                .locals
                .iter()
                .rev()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v);
            let Some(
                LocalVal::Ast {
                    expr,
                    scope,
                    snap,
                    primed,
                    ..
                }
                | LocalVal::Lazy {
                    expr,
                    scope,
                    snap,
                    primed,
                    ..
                },
            ) = found
            else {
                break;
            };
            cur = CaptExpr {
                expr: strip_group(expr),
                scope: scope.clone(),
                locals: Rc::clone(snap),
                primed: cur.primed || *primed,
            };
        }
        cur
    }

    pub(super) fn peel_rec_field(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> Option<CaptExpr<'ast, 'src>> {
        if depth >= 8 {
            return None;
        }
        let cur = Self::unwrap_capt_ast(ce);
        match &cur.expr.kind {
            ExprKind::Record(fields) => {
                let [only] = fields.as_slice() else {
                    return None;
                };
                (only.name.text == fname).then(|| CaptExpr {
                    expr: &only.value,
                    scope: cur.scope,
                    locals: cur.locals,
                    primed: cur.primed,
                })
            }
            ExprKind::Let { definitions, body } => {
                let next = self.bind_capt_let(&cur, definitions, body)?;
                self.peel_rec_field(&next, fname, depth + 1)
            }
            ExprKind::Call { name, arguments } => {
                let inlined = self.inline_capt_call(&cur, name.text, None, arguments)?;
                self.peel_rec_field(&inlined, fname, depth + 1)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                let inlined = self.inline_capt_call(&cur, name.text, Some(*slot), arguments)?;
                self.peel_rec_field(&inlined, fname, depth + 1)
            }
            _ => None,
        }
    }

    fn peel_seq_expr(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> CaptExpr<'ast, 'src> {
        let cur = Self::unwrap_capt_ast(ce);
        if let ExprKind::Field { target, field } = &cur.expr.kind
            && field.text == fname
        {
            let target_ce = CaptExpr {
                expr: target,
                scope: cur.scope.clone(),
                locals: Rc::clone(&cur.locals),
                primed: cur.primed,
            };
            if let Some(inner) = self.peel_rec_field(&target_ce, fname, depth + 1) {
                return inner;
            }
        }
        cur
    }

    fn match_concat_pair(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> Option<(CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
        let cur = self.peel_seq_expr(ce, fname, depth);
        let (left, right) = match &cur.expr.kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Concat => (left.as_ref(), right.as_ref()),
            ExprKind::Call { name, arguments } if arguments.len() == 2 => {
                let op = self.resolve_capt_global_op(&cur, name.text, None)?;
                matches!(
                    op.target,
                    Target::Builtin(Builtin::Binary(OperatorKind::Concat))
                )
                .then_some((&arguments[0], &arguments[1]))?
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 2 => {
                let op = self.resolve_capt_global_op(&cur, name.text, Some(*slot))?;
                matches!(
                    op.target,
                    Target::Builtin(Builtin::Binary(OperatorKind::Concat))
                )
                .then_some((&arguments[0], &arguments[1]))?
            }
            _ => return None,
        };
        let mk = |e| CaptExpr {
            expr: e,
            scope: cur.scope.clone(),
            locals: Rc::clone(&cur.locals),
            primed: cur.primed,
        };
        Some((mk(left), mk(right)))
    }

    fn match_sentinel_subseq(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        fname: &str,
        depth: usize,
    ) -> Option<(CaptExpr<'ast, 'src>, CaptExpr<'ast, 'src>)> {
        let cur = self.peel_seq_expr(ce, fname, depth);
        let (name, slot, args) = match &cur.expr.kind {
            ExprKind::Call { name, arguments } if arguments.len() == 3 => {
                (name.text, None, arguments.as_slice())
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 3 => (name.text, Some(*slot), arguments.as_slice()),
            _ => return None,
        };
        let op = self.resolve_capt_global_op(&cur, name, slot)?;
        if !matches!(op.target, Target::Builtin(Builtin::SubSeq)) {
            return None;
        }
        if !Self::expr_is_sentinel_field(&args[0], fname, &cur.locals) {
            return None;
        }
        let mk = |e| CaptExpr {
            expr: e,
            scope: cur.scope.clone(),
            locals: Rc::clone(&cur.locals),
            primed: cur.primed,
        };
        Some((mk(&args[1]), mk(&args[2])))
    }

    pub(super) fn resolve_capt_global_op(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        name: &'src str,
        slot: Option<usize>,
    ) -> Option<&OperatorClosure<'ast, 'src>> {
        if ce.locals.iter().any(|(k, _)| *k == name) || ce.scope.lookup(name).is_some() {
            return None;
        }
        self.resolve_global_op(name, slot)
    }

    pub(super) fn inline_capt_call(
        &self,
        ce: &CaptExpr<'ast, 'src>,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
    ) -> Option<CaptExpr<'ast, 'src>> {
        let op = self.resolve_capt_global_op(ce, name, slot)?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != args.len() {
            return None;
        }
        let stack = self.snapshot_stack();
        let mut bound = Vec::with_capacity(args.len());
        for (p, a) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = p else {
                return None;
            };
            let local = if let ExprKind::Identifier(id) = strip_group(a).kind
                && let Some((_, loc)) = ce.locals.iter().rev().find(|(k, _)| *k == id)
                && !matches!(loc, LocalVal::Op { .. })
            {
                loc.clone()
            } else {
                LocalVal::Ast {
                    expr: a,
                    scope: ce.scope.clone(),
                    snap: Rc::clone(&ce.locals),
                    stack: Rc::clone(&stack),
                    primed: ce.primed,
                }
            };
            bound.push((pname, local));
        }
        Some(CaptExpr {
            expr: body,
            scope: op.scope.clone(),
            locals: Rc::from(bound),
            primed: ce.primed,
        })
    }

    fn emit_eq_loop_var(
        &mut self,
        real_local: &LocalVal<'ast, 'src>,
        rhs: Reg,
        negate: bool,
    ) -> Option<Reg> {
        let dst = self.alloc_reg()?;
        match *real_local {
            LocalVal::Ref(lhs) => {
                self.emit(Instr::RefEqVal {
                    dst,
                    lhs,
                    rhs,
                    negate,
                })?;
            }
            LocalVal::Reg(lhs, _) => {
                self.emit(Instr::ValEq {
                    dst,
                    lhs,
                    rhs,
                    negate,
                })?;
            }
            _ => return None,
        }
        Some(dst)
    }

    pub(super) fn expr_is_bare_sentinel(
        expr: &'ast Expr<'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> bool {
        let ExprKind::Identifier(name) = strip_group(expr).kind else {
            return false;
        };
        match locals
            .iter()
            .rev()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v)
        {
            Some(LocalVal::Ref(slot)) => *slot == SENTINEL_REF,
            Some(LocalVal::Ast { expr: e, snap, .. }) => Self::expr_is_bare_sentinel(e, snap),
            _ => false,
        }
    }

    pub(super) fn expr_uses_sentinel(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        shape: Option<ElemShape>,
        depth: usize,
    ) -> bool {
        if depth > 16 {
            return true;
        }
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. } => false,
            ExprKind::Identifier(name)
            | ExprKind::StateRead { name, .. }
            | ExprKind::GlobalRead { name, .. } => {
                self.ident_uses_sentinel(name, locals, shape, depth)
            }
            ExprKind::Prefix { operand, .. }
            | ExprKind::Postfix { operand, .. }
            | ExprKind::Field {
                target: operand, ..
            } => self.expr_uses_sentinel(operand, scope, locals, shape, depth + 1),
            ExprKind::Binary { left, right, .. } => {
                self.expr_uses_sentinel(left, scope, locals, shape, depth + 1)
                    || self.expr_uses_sentinel(right, scope, locals, shape, depth + 1)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .any(|i| self.expr_uses_sentinel(&i.operand, scope, locals, shape, depth + 1)),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_uses_sentinel(condition, scope, locals, shape, depth + 1)
                    || self.expr_uses_sentinel(then_branch, scope, locals, shape, depth + 1)
                    || self.expr_uses_sentinel(else_branch, scope, locals, shape, depth + 1)
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => items
                .iter()
                .any(|e| self.expr_uses_sentinel(e, scope, locals, shape, depth + 1)),
            ExprKind::Record(fields) => fields
                .iter()
                .any(|f| self.expr_uses_sentinel(&f.value, scope, locals, shape, depth + 1)),
            _ => self.expr_uses_sentinel_compound(expr, scope, locals, shape, depth),
        }
    }

    fn expr_uses_sentinel_compound(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        shape: Option<ElemShape>,
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::Index { target, arguments } => {
                self.expr_uses_sentinel(target, scope, locals, shape, depth + 1)
                    || arguments
                        .iter()
                        .any(|a| self.expr_uses_sentinel(a, scope, locals, shape, depth + 1))
            }
            ExprKind::Except { target, updates } => {
                self.expr_uses_sentinel(target, scope, locals, shape, depth + 1)
                    || updates.iter().any(|u| {
                        self.expr_uses_sentinel(&u.value, scope, locals, shape, depth + 1)
                            || u.selectors.iter().any(|s| match s {
                                ExceptSelector::Index { arguments, .. } => {
                                    arguments.iter().any(|a| {
                                        self.expr_uses_sentinel(a, scope, locals, shape, depth + 1)
                                    })
                                }
                                ExceptSelector::Field { .. } => false,
                            })
                    })
            }
            ExprKind::Call { name, arguments } => {
                self.call_uses_sentinel((name.text, None, arguments), scope, locals, shape, depth)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.call_uses_sentinel(
                (name.text, Some(*slot), arguments),
                scope,
                locals,
                shape,
                depth,
            ),
            _ => true,
        }
    }

    fn ident_uses_sentinel(
        &self,
        name: &str,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        shape: Option<ElemShape>,
        depth: usize,
    ) -> bool {
        let Some((_, loc)) = locals.iter().rev().find(|(k, _)| *k == name) else {
            return false;
        };
        match loc {
            LocalVal::Ref(slot) => *slot == SENTINEL_REF,
            LocalVal::Reg(_, _) | LocalVal::Const(_) | LocalVal::Op { .. } => false,
            LocalVal::Lazy {
                expr, scope, snap, ..
            }
            | LocalVal::Memo {
                expr, scope, snap, ..
            }
            | LocalVal::Ast {
                expr, scope, snap, ..
            } => self.expr_uses_sentinel(expr, scope, snap, shape, depth + 1),
        }
    }

    fn call_uses_sentinel(
        &self,
        (name, slot, args): (&'src str, Option<usize>, &'ast [Expr<'src>]),
        scope: &Scope<'ast, 'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        shape: Option<ElemShape>,
        depth: usize,
    ) -> bool {
        if self.call_folds_to_shape_len(name, slot, args, scope, locals, shape) {
            return false;
        }
        if locals.iter().any(|(k, _)| *k == name) {
            return true;
        }
        args.iter()
            .any(|a| self.expr_uses_sentinel(a, scope, locals, shape, depth + 1))
    }

    fn call_folds_to_shape_len(
        &self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        shape: Option<ElemShape>,
    ) -> bool {
        let Some(ElemShape::RecordSingleSeq { field: fid, .. }) = shape else {
            return false;
        };
        let Some(fname) = self.fields.get(usize::from(fid)).map(AsRef::as_ref) else {
            return false;
        };
        if locals.iter().any(|(k, _)| *k == name) || scope.lookup(name).is_some() {
            return false;
        }
        let Some(op) = self.resolve_global_op(name, slot) else {
            return false;
        };
        match op.target {
            Target::Builtin(Builtin::Len) if args.len() == 1 => {
                Self::expr_is_sentinel_field(&args[0], fname, locals)
            }
            Target::Definition { parameters, body } if args.len() == 1 && parameters.len() == 1 => {
                let Some(Parameter::Value(pname)) = parameters.iter().next() else {
                    return false;
                };
                Self::expr_is_bare_sentinel(&args[0], locals)
                    && self.body_is_len_param_field(body, pname, fname, &op.scope)
            }
            _ => false,
        }
    }

    fn expr_is_sentinel_field(
        expr: &'ast Expr<'src>,
        fname: &str,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> bool {
        let ExprKind::Field { target, field } = &strip_group(expr).kind else {
            return false;
        };
        field.text == fname && Self::expr_is_bare_sentinel(target, locals)
    }

    fn body_is_len_param_field(
        &self,
        body: &'ast Expr<'src>,
        pname: &str,
        fname: &str,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        let (cname, slot, args) = match &strip_group(body).kind {
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            _ => return false,
        };
        if args.len() != 1 || scope.lookup(cname).is_some() {
            return false;
        }
        let Some(op) = self.resolve_global_op(cname, slot) else {
            return false;
        };
        if !matches!(op.target, Target::Builtin(Builtin::Len)) {
            return false;
        }
        let ExprKind::Field { target, field } = &strip_group(&args[0]).kind else {
            return false;
        };
        field.text == fname
            && matches!(strip_group(target).kind, ExprKind::Identifier(id) if id == pname)
    }

    // --- Zero-allocation totality witness emitter ---

    pub(super) fn emit_conjunct_witness(
        &mut self,
        c: &FlatConjunct<'ast, 'src>,
        var_shape: ElemShape,
    ) -> Option<()> {
        let saved = std::mem::replace(&mut self.locals, c.locals.to_vec());
        let ty = self.prove_expr_total(c.expr, &c.scope, c.primed, var_shape, None, 0);
        self.locals = saved;
        (ty == Some(ProvenTy::Bool)).then_some(())
    }

    pub(super) fn prove_expr_total(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        var_shape: ElemShape,
        hint: Option<ProvenTy>,
        depth: usize,
    ) -> Option<ProvenTy> {
        if depth >= MAX_HOIST_DEPTH {
            return None;
        }
        let expr = strip_group(expr);
        if Self::expr_is_bare_sentinel(expr, &self.locals) {
            return Some(shape_to_proven(var_shape));
        }
        if let ExprKind::Postfix { operator, operand } = &expr.kind
            && operator.kind == OperatorKind::Prime
            && !primed
            && self.allow_primed
        {
            return self.prove_expr_total(operand, scope, true, var_shape, hint, depth + 1);
        }
        if let ExprKind::Identifier(name) = expr.kind
            && let Some(res) = self.prove_local_ast_total(name, primed, (var_shape, hint, depth))
        {
            return Some(res);
        }
        if matches!(
            expr.kind,
            ExprKind::Call { .. }
                | ExprKind::GlobalCall { .. }
                | ExprKind::Record(_)
                | ExprKind::Let { .. }
        ) && let Some(ov_ty) =
            self.try_prove_overlay_total(expr, scope, primed, var_shape, depth)
        {
            return Some(ov_ty);
        }
        self.prove_expr_total_kind(expr, scope, primed, (var_shape, hint, depth))
    }

    fn prove_expr_total_kind(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        match &expr.kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.prove_binary_total(
                operator.kind,
                (left, right),
                scope,
                primed,
                (var_shape, hint, depth),
            ),
            ExprKind::Record(fields) => {
                self.prove_record_total(fields, scope, primed, (var_shape, hint, depth))
            }
            ExprKind::Field { target, field } => {
                self.prove_field_total(target, field.text, scope, primed, (var_shape, hint, depth))
            }
            ExprKind::Index { target, arguments } if arguments.len() == 1 => {
                self.prove_index_total(target, &arguments[0], scope, primed, (var_shape, hint))
            }
            ExprKind::Except { target, updates } if updates.len() == 1 => self.prove_except_total(
                target,
                &updates[0],
                scope,
                primed,
                (var_shape, hint, depth),
            ),
            ExprKind::Call { name, arguments } => self.prove_call_total(
                (name.text, None, arguments),
                scope,
                primed,
                (var_shape, hint, depth),
            ),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.prove_call_total(
                (name.text, Some(*slot), arguments),
                scope,
                primed,
                (var_shape, hint, depth),
            ),
            _ => self.prove_borrowed_hint(expr, scope, primed, var_shape, hint),
        }
    }

    fn prove_local_ast_total(
        &mut self,
        name: &str,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        let (LocalVal::Ast {
            expr: inner,
            scope: inner_scope,
            snap,
            stack,
            primed: inner_primed,
        }
        | LocalVal::Lazy {
            expr: inner,
            scope: inner_scope,
            snap,
            stack,
            primed: inner_primed,
            ..
        }) = self.lookup_local(name)?
        else {
            return None;
        };
        let saved = std::mem::replace(&mut self.locals, snap.to_vec());
        let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
        let res = self.prove_expr_total(
            inner,
            &inner_scope,
            primed || inner_primed,
            var_shape,
            hint,
            depth + 1,
        );
        self.call_stack = saved_stack;
        self.locals = saved;
        res
    }

    fn prove_record_total(
        &mut self,
        fields: &'ast [diodor_syntax::RecordField<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        let [only] = fields else {
            return None;
        };
        let fid = self.intern_field(only.name.text)?;
        let inner_hint = match hint {
            Some(ProvenTy::RecordSingleSeq { elem, .. }) => Some(ProvenTy::SeqOf(elem)),
            _ => None,
        };
        let ProvenTy::SeqOf(elem) =
            self.prove_expr_total(&only.value, scope, primed, var_shape, inner_hint, depth + 1)?
        else {
            return None;
        };
        Some(ProvenTy::RecordSingleSeq { field: fid, elem })
    }

    fn prove_binary_total(
        &mut self,
        kind: OperatorKind,
        (left, right): (&'ast Expr<'src>, &'ast Expr<'src>),
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        let left_uses = self.expr_uses_sentinel(left, scope, &self.locals, Some(var_shape), 0);
        match kind {
            OperatorKind::Equal | OperatorKind::NotEqual => {
                let (ty_l, ty_r) = if left_uses {
                    let tl =
                        self.prove_expr_total(left, scope, primed, var_shape, None, depth + 1)?;
                    let tr = self.prove_expr_total(
                        right,
                        scope,
                        primed,
                        var_shape,
                        Some(tl),
                        depth + 1,
                    )?;
                    (tl, tr)
                } else {
                    let tr =
                        self.prove_expr_total(right, scope, primed, var_shape, None, depth + 1)?;
                    let tl =
                        self.prove_expr_total(left, scope, primed, var_shape, Some(tr), depth + 1)?;
                    (tl, tr)
                };
                (ty_l == ty_r).then_some(ProvenTy::Bool)
            }
            OperatorKind::Concat => {
                let (ty_l, ty_r) = if left_uses {
                    let tl =
                        self.prove_expr_total(left, scope, primed, var_shape, hint, depth + 1)?;
                    let tr = self.prove_expr_total(
                        right,
                        scope,
                        primed,
                        var_shape,
                        Some(tl),
                        depth + 1,
                    )?;
                    (tl, tr)
                } else {
                    let tr =
                        self.prove_expr_total(right, scope, primed, var_shape, hint, depth + 1)?;
                    let tl =
                        self.prove_expr_total(left, scope, primed, var_shape, Some(tr), depth + 1)?;
                    (tl, tr)
                };
                match (ty_l, ty_r) {
                    (ProvenTy::SeqOf(c1), ProvenTy::SeqOf(c2)) if c1 == c2 => {
                        Some(ProvenTy::SeqOf(c1))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn prove_field_total(
        &mut self,
        target: &'ast Expr<'src>,
        field: &'src str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        let fid = self.intern_field(field)?;
        let rec_hint = match hint {
            Some(ProvenTy::SeqOf(elem)) => Some(ProvenTy::RecordSingleSeq { field: fid, elem }),
            _ => None,
        };
        let ProvenTy::RecordSingleSeq { field: tf, elem } =
            self.prove_expr_total(target, scope, primed, var_shape, rec_hint, depth + 1)?
        else {
            return None;
        };
        (tf == fid).then_some(ProvenTy::SeqOf(elem))
    }

    fn prove_index_total(
        &mut self,
        target: &'ast Expr<'src>,
        idx: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint): (ElemShape, Option<ProvenTy>),
    ) -> Option<ProvenTy> {
        let Some(ProvenTy::Scalar(cls)) = hint else {
            return None;
        };
        if self.expr_uses_sentinel(idx, scope, &self.locals, Some(var_shape), 0)
            || self.expr_uses_sentinel(target, scope, &self.locals, Some(var_shape), 0)
        {
            return None;
        }
        let saved_ref = self.next_ref;
        let seq_ref = self.prove_borrow_seq_ref(target, scope, primed, cls)?;
        let (idx_reg, _) = self.compile_expr(idx, scope, primed)?;
        let ok = self.emit(Instr::CheckSubSeqBounds {
            seq: seq_ref,
            lo: idx_reg,
            hi: idx_reg,
        });
        self.next_ref = saved_ref;
        ok?;
        Some(ProvenTy::Scalar(cls))
    }

    fn prove_except_total(
        &mut self,
        target: &'ast Expr<'src>,
        update: &'ast diodor_syntax::ExceptUpdate<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        let [
            ExceptSelector::Field { name, .. },
            ExceptSelector::Index { arguments, .. },
        ] = update.selectors.as_slice()
        else {
            return None;
        };
        let [idx_expr] = arguments.as_slice() else {
            return None;
        };
        if self.expr_uses_sentinel(target, scope, &self.locals, Some(var_shape), 0)
            || self.expr_uses_sentinel(idx_expr, scope, &self.locals, Some(var_shape), 0)
        {
            return None;
        }
        let val_hint = match hint {
            Some(ProvenTy::RecordSingleSeq { elem, .. }) => Some(ProvenTy::Scalar(elem)),
            _ => None,
        };
        let ProvenTy::Scalar(cls) =
            self.prove_expr_total(&update.value, scope, primed, var_shape, val_hint, depth + 1)?
        else {
            return None;
        };
        let fid = self.intern_field(name.text)?;
        let saved_ref = self.next_ref;
        let base_ref = self.try_compile_ref(target, scope, primed)?;
        self.emit(Instr::CheckRefShape {
            src: base_ref,
            shape: rec_seq_shape(cls),
            field: fid,
        })?;
        let seq_ref = self.alloc_ref()?;
        self.emit(Instr::BorrowField {
            dst: seq_ref,
            base: base_ref,
            field: fid,
        })?;
        let (idx_reg, _) = self.compile_expr(idx_expr, scope, primed)?;
        let ok = self.emit(Instr::CheckSubSeqBounds {
            seq: seq_ref,
            lo: idx_reg,
            hi: idx_reg,
        });
        self.next_ref = saved_ref;
        ok?;
        Some(ProvenTy::RecordSingleSeq {
            field: fid,
            elem: cls,
        })
    }

    fn prove_call_total(
        &mut self,
        (name, slot, args): (&'src str, Option<usize>, &'ast [Expr<'src>]),
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint, depth): (ElemShape, Option<ProvenTy>, usize),
    ) -> Option<ProvenTy> {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = self.resolve_global_op(name, slot)?.clone();
        match op.target {
            Target::Builtin(Builtin::SubSeq) if args.len() == 3 => self.prove_subseq_total(
                (&args[0], &args[1], &args[2]),
                scope,
                primed,
                (var_shape, hint),
            ),
            Target::Builtin(Builtin::Binary(op)) if args.len() == 2 => self.prove_binary_total(
                op,
                (&args[0], &args[1]),
                scope,
                primed,
                (var_shape, hint, depth),
            ),
            Target::Definition { parameters, body } if parameters.len() == args.len() => {
                let body_addr = std::ptr::from_ref(body).addr();
                if self.call_stack.contains(&body_addr) {
                    return None;
                }
                let bound = self.bind_hoist_args(parameters, args, scope, primed)?;
                self.call_stack.push(body_addr);
                let saved = std::mem::replace(&mut self.locals, bound);
                let res =
                    self.prove_expr_total(body, &op.scope, primed, var_shape, hint, depth + 1);
                self.locals = saved;
                self.call_stack.pop();
                res
            }
            _ => None,
        }
    }

    fn prove_subseq_total(
        &mut self,
        (seq_e, lo_e, hi_e): (&'ast Expr<'src>, &'ast Expr<'src>, &'ast Expr<'src>),
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (var_shape, hint): (ElemShape, Option<ProvenTy>),
    ) -> Option<ProvenTy> {
        if self.expr_uses_sentinel(lo_e, scope, &self.locals, Some(var_shape), 0)
            || self.expr_uses_sentinel(hi_e, scope, &self.locals, Some(var_shape), 0)
        {
            return None;
        }
        let (lo_r, _) = self.compile_expr(lo_e, scope, primed)?;
        let (hi_r, _) = self.compile_expr(hi_e, scope, primed)?;
        if let ElemShape::RecordSingleSeq { field, len, elem } = var_shape
            && let Some(fname) = self.fields.get(usize::from(field)).map(AsRef::as_ref)
            && Self::expr_is_sentinel_field(seq_e, fname, &self.locals)
        {
            let len_r = match len {
                SeqLenSpec::Reg(r) => r,
                SeqLenSpec::Const(c) => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::LoadInt { dst: r, imm: c })?;
                    r
                }
            };
            self.emit(Instr::CheckSubSeqLenBounds {
                len: len_r,
                lo: lo_r,
                hi: hi_r,
            })?;
            return Some(ProvenTy::SeqOf(elem));
        }
        let Some(ProvenTy::SeqOf(cls)) = hint else {
            return None;
        };
        if self.expr_uses_sentinel(seq_e, scope, &self.locals, Some(var_shape), 0) {
            return None;
        }
        let saved_ref = self.next_ref;
        if let Some(seq_ref) = self.prove_borrow_seq_ref(seq_e, scope, primed, cls) {
            let ok = self.emit(Instr::CheckSubSeqBounds {
                seq: seq_ref,
                lo: lo_r,
                hi: hi_r,
            });
            self.next_ref = saved_ref;
            ok?;
            return Some(ProvenTy::SeqOf(cls));
        }
        self.next_ref = saved_ref;
        let seq_len = self.prove_reg_seq_len(seq_e, scope, primed, cls)?;
        self.emit(Instr::CheckSubSeqLenBounds {
            len: seq_len,
            lo: lo_r,
            hi: hi_r,
        })?;
        Some(ProvenTy::SeqOf(cls))
    }

    fn prove_reg_seq_len(
        &mut self,
        seq_e: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        cls: ElemScalarClass,
    ) -> Option<Reg> {
        if let ExprKind::Field { target, field } = &strip_group(seq_e).kind {
            let fid = self.intern_field(field.text)?;
            let (treg, _) = self.compile_expr(target, scope, primed)?;
            self.emit(Instr::CheckRegShape {
                src: treg,
                shape: rec_seq_shape(cls),
                field: fid,
            })?;
            let fseq = self.alloc_reg()?;
            self.emit(Instr::BoxField {
                dst: fseq,
                target: treg,
                field: fid,
            })?;
            let len = self.alloc_reg()?;
            self.emit(Instr::BoxLen {
                dst: len,
                target: fseq,
            })?;
            return Some(len);
        }
        let (sreg, _) = self.compile_expr(seq_e, scope, primed)?;
        self.emit(Instr::CheckRegShape {
            src: sreg,
            shape: seq_shape(cls),
            field: 0,
        })?;
        let len = self.alloc_reg()?;
        self.emit(Instr::BoxLen {
            dst: len,
            target: sreg,
        })?;
        Some(len)
    }

    fn prove_borrow_seq_ref(
        &mut self,
        seq_e: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        cls: ElemScalarClass,
    ) -> Option<RefSlot> {
        if let ExprKind::Field { target, field } = &strip_group(seq_e).kind
            && let Some(tref) = self.try_compile_ref(target, scope, primed)
        {
            let fid = self.intern_field(field.text)?;
            self.emit(Instr::CheckRefShape {
                src: tref,
                shape: rec_seq_shape(cls),
                field: fid,
            })?;
            let fref = self.alloc_ref()?;
            self.emit(Instr::BorrowField {
                dst: fref,
                base: tref,
                field: fid,
            })?;
            return Some(fref);
        }
        let sref = self.try_compile_ref(seq_e, scope, primed)?;
        self.emit(Instr::CheckRefShape {
            src: sref,
            shape: seq_shape(cls),
            field: 0,
        })?;
        Some(sref)
    }

    fn prove_borrowed_hint(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        var_shape: ElemShape,
        hint: Option<ProvenTy>,
    ) -> Option<ProvenTy> {
        let expected = hint?;
        if self.expr_uses_sentinel(expr, scope, &self.locals, Some(var_shape), 0) {
            return None;
        }
        let saved_ref = self.next_ref;
        if let Some(rslot) = self.try_compile_ref(expr, scope, primed) {
            let (shape, field) = match expected {
                ProvenTy::Scalar(c) => (scalar_shape(c), 0),
                ProvenTy::SeqOf(c) => (seq_shape(c), 0),
                ProvenTy::RecordSingleSeq { field, elem } => (rec_seq_shape(elem), field),
                ProvenTy::Bool => {
                    self.next_ref = saved_ref;
                    return None;
                }
            };
            let ok = self.emit(Instr::CheckRefShape {
                src: rslot,
                shape,
                field,
            });
            self.next_ref = saved_ref;
            ok?;
            return Some(expected);
        }
        self.next_ref = saved_ref;
        let (reg, _) = self.compile_expr(expr, scope, primed)?;
        self.emit_check_reg_shape_proven(reg, expected)
    }

    pub(super) fn resolve_global_op(
        &self,
        name: &'src str,
        slot: Option<usize>,
    ) -> Option<&OperatorClosure<'ast, 'src>> {
        slot.and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))
    }

    pub(super) const fn save_checkpoint(&self) -> CompilerCheckpoint {
        CompilerCheckpoint {
            code_len: self.code.len(),
            next_reg: self.next_reg,
            max_reg: self.max_reg,
            next_pinned: self.next_pinned,
            next_ref: self.next_ref,
            next_iter: self.next_iter,
            next_set_iter: self.next_set_iter,
            next_lazy_bit: self.next_lazy_bit,
            next_pure_lazy_bit: self.next_pure_lazy_bit,
            pure_ops_len: self.pure_ops.len(),
            const_domains_len: self.const_domains.len(),
            const_tables_len: self.const_domain_tables.len(),
            ref_shapes_len: self.ref_shapes.len(),
            locals_len: self.locals.len(),
        }
    }

    pub(super) fn restore_checkpoint(&mut self, cp: CompilerCheckpoint) {
        self.code.truncate(cp.code_len);
        self.next_reg = cp.next_reg;
        self.max_reg = cp.max_reg;
        self.next_pinned = cp.next_pinned;
        self.next_ref = cp.next_ref;
        self.next_iter = cp.next_iter;
        self.next_set_iter = cp.next_set_iter;
        self.next_lazy_bit = cp.next_lazy_bit;
        self.next_pure_lazy_bit = cp.next_pure_lazy_bit;
        self.pure_ops.truncate(cp.pure_ops_len);
        for stub in &mut self.pure_ops {
            stub.call_pcs.retain(|&pc| usize::from(pc) < cp.code_len);
        }
        self.const_domains.truncate(cp.const_domains_len);
        self.const_domain_tables.truncate(cp.const_tables_len);
        self.ref_shapes.truncate(cp.ref_shapes_len);
        self.locals.truncate(cp.locals_len);
    }
}

impl HoistDomain {
    const fn shape(&self) -> Option<ElemShape> {
        match self {
            Self::Table { shape, .. } | Self::Dom { shape, .. } => *shape,
            Self::IntRange { .. } => Some(ElemShape::Scalar(ElemScalarClass::Int)),
        }
    }
}

fn extract_disjuncts<'ast, 'src>(body: &'ast Expr<'src>) -> Option<Vec<&'ast Expr<'src>>> {
    let b = strip_group(body);
    let mut out = Vec::new();
    match &b.kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } if items.len() >= 2 && items.len() <= 4 => {
            for item in items {
                out.push(&item.operand);
            }
            Some(out)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            out.push(left);
            out.push(right);
            Some(out)
        }
        _ => None,
    }
}

fn extract_quant_ant_cons<'ast, 'src>(
    is_forall: bool,
    body: &'ast Expr<'src>,
) -> Option<(&'ast Expr<'src>, Option<&'ast Expr<'src>>)> {
    let b = strip_group(body);
    if is_forall {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &b.kind
        else {
            return None;
        };
        (operator.kind == OperatorKind::Implies).then_some((left, Some(right)))
    } else {
        Some((b, None))
    }
}

fn partition_conjuncts<'ast, 'src>(
    flat: Vec<FlatConjunct<'ast, 'src>>,
) -> (
    Vec<FlatConjunct<'ast, 'src>>,
    Vec<FlatConjunct<'ast, 'src>>,
    Vec<FlatConjunct<'ast, 'src>>,
    usize,
) {
    let mut prefix = Vec::new();
    let mut dep = Vec::new();
    let mut suffix = Vec::new();
    let mut seen_dep = false;
    let mut witness_count = 0_usize;
    for c in flat {
        if !seen_dep && !c.uses_var {
            prefix.push(c);
        } else if c.uses_var {
            seen_dep = true;
            dep.push(c);
        } else {
            witness_count = dep.len();
            suffix.push(c);
        }
    }
    (prefix, dep, suffix, witness_count)
}

const fn loop_handle_local<'ast, 'src>(handle: &LoopHandle) -> LocalVal<'ast, 'src> {
    match *handle {
        LoopHandle::Int { reg, .. } => LocalVal::Reg(reg, RegTy::Int),
        LoopHandle::BitsetPowerSet { reg, univ } => LocalVal::Reg(reg, RegTy::Bitset(univ)),
        LoopHandle::Bitset { reg, .. } | LoopHandle::Boxed { reg } => {
            LocalVal::Reg(reg, RegTy::Any)
        }
        LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => LocalVal::Ref(slot),
    }
}

fn replace_sentinel_slice<'ast, 'src>(
    locals: &[(&'src str, LocalVal<'ast, 'src>)],
    real: &LocalVal<'ast, 'src>,
) -> Vec<(&'src str, LocalVal<'ast, 'src>)> {
    locals
        .iter()
        .map(|(k, v)| (*k, replace_sentinel_val(v, real)))
        .collect()
}

fn replace_sentinel_val<'ast, 'src>(
    val: &LocalVal<'ast, 'src>,
    real: &LocalVal<'ast, 'src>,
) -> LocalVal<'ast, 'src> {
    match val {
        LocalVal::Ref(slot) if *slot == SENTINEL_REF => real.clone(),
        LocalVal::Ast {
            expr,
            scope,
            snap,
            stack,
            primed,
        } => LocalVal::Ast {
            expr,
            scope: scope.clone(),
            snap: Rc::from(replace_sentinel_slice(snap, real)),
            stack: Rc::clone(stack),
            primed: *primed,
        },
        LocalVal::Lazy {
            bit,
            reg,
            expr,
            scope,
            snap,
            stack,
            primed,
        } => LocalVal::Lazy {
            bit: *bit,
            reg: *reg,
            expr,
            scope: scope.clone(),
            snap: Rc::from(replace_sentinel_slice(snap, real)),
            stack: Rc::clone(stack),
            primed: *primed,
        },
        LocalVal::Op { closure, snap } => LocalVal::Op {
            closure: closure.clone(),
            snap: Rc::from(replace_sentinel_slice(snap, real)),
        },
        other => other.clone(),
    }
}

fn is_trivial_expr(expr: &Expr<'_>) -> bool {
    matches!(
        strip_group(expr).kind,
        ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::Identifier(_)
            | ExprKind::StateRead { .. }
            | ExprKind::ConstSlot { .. }
    )
}

const fn shape_to_proven(shape: ElemShape) -> ProvenTy {
    match shape {
        ElemShape::Scalar(c) => ProvenTy::Scalar(c),
        ElemShape::RecordSingleSeq { field, elem, .. } => ProvenTy::RecordSingleSeq { field, elem },
    }
}

pub(super) const fn scalar_shape(c: ElemScalarClass) -> ShapeCheck {
    match c {
        ElemScalarClass::Int => ShapeCheck::ScalarInt,
        ElemScalarClass::Bool => ShapeCheck::ScalarBool,
        ElemScalarClass::String => ShapeCheck::ScalarString,
        ElemScalarClass::UntypedModel => ShapeCheck::ScalarUntypedModel,
    }
}

pub(super) const fn seq_shape(c: ElemScalarClass) -> ShapeCheck {
    match c {
        ElemScalarClass::Int => ShapeCheck::SeqInt,
        ElemScalarClass::Bool => ShapeCheck::SeqBool,
        ElemScalarClass::String => ShapeCheck::SeqString,
        ElemScalarClass::UntypedModel => ShapeCheck::SeqUntypedModel,
    }
}

pub(super) const fn rec_seq_shape(c: ElemScalarClass) -> ShapeCheck {
    match c {
        ElemScalarClass::Int => ShapeCheck::RecSeqInt,
        ElemScalarClass::Bool => ShapeCheck::RecSeqBool,
        ElemScalarClass::String => ShapeCheck::RecSeqString,
        ElemScalarClass::UntypedModel => ShapeCheck::RecSeqUntypedModel,
    }
}
