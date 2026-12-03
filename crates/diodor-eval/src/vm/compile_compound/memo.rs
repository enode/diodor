//! Per-invocation universe- and loop-indexed pure memoization for the Tier 2 VM.
//!
//! When a pure unprimed `LET` binding, guard, assignment RHS, or global operator
//! call inside nested finite loops only depends on a subset of enclosing small-domain
//! loop variables (`product <= 64`), we memoize its successful `RegVal` results in a
//! per-invocation table with a 64-bit valid mask (`MemoLoad` / `MemoStore`).
//! Errors and deopts are never memoized, preserving 100% TLC diagnostic parity.

use std::rc::Rc;

use diodor_syntax::{Expr, ExprKind, LocalDefinitionKind, OperatorKind};

use crate::environment::Scope;
use crate::relation::compiled::expr_avoids_names;

use super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::{Instr, IntBinOp};
use super::super::value::{MAX_MEMO_TABLES, Reg, UnivId};
use super::LoopHandle;

/// Source of a dense `0..len` integer index for an enclosing finite loop variable.
#[derive(Clone, Copy)]
pub(in crate::vm) enum LoopIdxSource {
    /// Bit index (`0..len`) of register `reg` within universe `univ`.
    Univ { reg: Reg, univ: UnivId },
    /// Current 0-based element index of `IterConst` iterator `iter` bound to `slot`.
    ConstIter {
        slot: super::super::value::RefSlot,
        iter: u8,
    },
    /// Integer loop register `reg` with constant inclusive lower bound `low`.
    IntOffset { reg: Reg, low: i32 },
}

/// Indexing metadata for one enclosing finite loop variable (`1 <= len <= 64`).
#[derive(Clone, Copy)]
pub(in crate::vm) struct FiniteLoopInfo<'src> {
    pub(in crate::vm) var: &'src str,
    pub(in crate::vm) len: u8,
    pub(in crate::vm) source: LoopIdxSource,
}

impl FiniteLoopInfo<'_> {
    const fn matches_local(self, loc: &LocalVal<'_, '_>) -> bool {
        match (self.source, loc) {
            (
                LoopIdxSource::Univ { reg, .. } | LoopIdxSource::IntOffset { reg, .. },
                LocalVal::Reg(r, _),
            ) => *r == reg,
            (LoopIdxSource::ConstIter { slot, .. }, LocalVal::Ref(s)) => *s == slot,
            _ => false,
        }
    }
}

/// Stack entry for every enclosing loop variable (finite-indexed or unindexed).
#[derive(Clone, Copy)]
pub(in crate::vm) struct LoopVarEntry<'src> {
    pub(in crate::vm) var: &'src str,
    pub(in crate::vm) info: Option<FiniteLoopInfo<'src>>,
}

/// Return `true` if `expr` contains any primed, temporal, or effectful operator
/// (`Print`, `PrintT`, `Assert`, `TLCGet`, or any impure global operator).
pub(in crate::vm) fn expr_has_prime(expr: &Expr<'_>, env: &crate::Environment<'_, '_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
            expr_has_prime(inner, env)
        }
        ExprKind::Postfix { operator, operand } => {
            operator.kind == OperatorKind::Prime || expr_has_prime(operand, env)
        }
        ExprKind::Prefix { operator, operand } => {
            matches!(
                operator.kind,
                OperatorKind::Unchanged
                    | OperatorKind::Enabled
                    | OperatorKind::Always
                    | OperatorKind::Eventually
            ) || expr_has_prime(operand, env)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_has_prime(left, env) || expr_has_prime(right, env)
        }
        ExprKind::Junction { items, .. } => items.iter().any(|i| expr_has_prime(&i.operand, env)),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_has_prime(condition, env)
                || expr_has_prime(then_branch, env)
                || expr_has_prime(else_branch, env)
        }
        ExprKind::Index { target, arguments } => {
            expr_has_prime(target, env) || arguments.iter().any(|a| expr_has_prime(a, env))
        }
        ExprKind::Call { name, arguments } => {
            call_may_have_effects(name.text, None, env)
                || arguments.iter().any(|a| expr_has_prime(a, env))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => {
            call_may_have_effects(name.text, Some(*slot), env)
                || arguments.iter().any(|a| expr_has_prime(a, env))
        }
        ExprKind::Tuple(xs) | ExprKind::Set(xs) => xs.iter().any(|x| expr_has_prime(x, env)),
        ExprKind::Record(fs) | ExprKind::RecordSet(fs) => {
            fs.iter().any(|f| expr_has_prime(&f.value, env))
        }
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::Identifier(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::At => false,
        _ => expr_has_prime_compound(expr, env),
    }
}

fn call_may_have_effects(
    name: &str,
    slot: Option<usize>,
    env: &crate::Environment<'_, '_>,
) -> bool {
    if matches!(name, "Print" | "PrintT" | "Assert" | "TLCGet") {
        return true;
    }
    if let Some(binding) = slot
        .and_then(|s| env.global_slot(name, s))
        .or_else(|| env.global_slot_by_name_entry(name).map(|(_, b)| b))
    {
        return !binding.is_pure;
    }
    false
}

fn expr_has_prime_compound(expr: &Expr<'_>, env: &crate::Environment<'_, '_>) -> bool {
    match &expr.kind {
        ExprKind::Case { arms, other } => {
            arms.iter()
                .any(|a| expr_has_prime(&a.condition, env) || expr_has_prime(&a.value, env))
                || other.as_deref().is_some_and(|o| expr_has_prime(o, env))
        }
        ExprKind::SetFilter { bound, predicate } => {
            expr_has_prime(&bound.domain, env) || expr_has_prime(predicate, env)
        }
        ExprKind::SetMap { element, bounds }
        | ExprKind::Function {
            bounds,
            body: element,
        } => bounds.iter().any(|b| expr_has_prime(&b.domain, env)) || expr_has_prime(element, env),
        ExprKind::Quantifier {
            bindings: diodor_syntax::QuantifierBindings::Bounded(bounds),
            body,
            ..
        } => bounds.iter().any(|b| expr_has_prime(&b.domain, env)) || expr_has_prime(body, env),
        ExprKind::Choose {
            domain, predicate, ..
        } => {
            domain.as_deref().is_some_and(|d| expr_has_prime(d, env))
                || expr_has_prime(predicate, env)
        }
        ExprKind::Let { definitions, body } => {
            definitions.iter().any(|d| match &d.kind {
                LocalDefinitionKind::Operator { body: b, .. } => expr_has_prime(b, env),
                _ => true,
            }) || expr_has_prime(body, env)
        }
        ExprKind::Except { target, updates } => {
            expr_has_prime(target, env)
                || updates.iter().any(|u| {
                    expr_has_prime(&u.value, env)
                        || u.selectors.iter().any(|sel| match sel {
                            diodor_syntax::ExceptSelector::Field { .. } => false,
                            diodor_syntax::ExceptSelector::Index { arguments, .. } => {
                                arguments.iter().any(|a| expr_has_prime(a, env))
                            }
                        })
                })
        }
        _ => true,
    }
}

/// Return `true` if `expr` is expensive enough (set comprehensions, quantifiers,
/// `CHOOSE`, `LET`-heavy or recursive bodies) to justify cross-action `ParentMemo`
/// inside nested loops without thrashing the direct-mapped parent memo table.
fn expr_worth_parent_loop_memo(expr: &Expr<'_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::SetFilter { .. }
        | ExprKind::SetMap { .. }
        | ExprKind::Quantifier { .. }
        | ExprKind::Choose { .. }
        | ExprKind::Let { .. } => true,
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_worth_parent_loop_memo(condition)
                || expr_worth_parent_loop_memo(then_branch)
                || expr_worth_parent_loop_memo(else_branch)
        }
        _ => false,
    }
}

/// Return `true` if `expr` performs enough work to justify per-invocation memoization.
pub(in crate::vm) fn expr_worth_loop_memo(expr: &Expr<'_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::SetFilter { .. }
        | ExprKind::SetMap { .. }
        | ExprKind::Quantifier { .. }
        | ExprKind::Choose { .. }
        | ExprKind::Function { .. }
        | ExprKind::Let { .. }
        | ExprKind::Case { .. } => true,
        ExprKind::Call { name, .. } | ExprKind::GlobalCall { name, .. } => {
            !matches!(name.text, "Len" | "Head" | "Tail" | "Node" | "Round")
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_worth_loop_memo(condition)
                || expr_worth_loop_memo(then_branch)
                || expr_worth_loop_memo(else_branch)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_worth_loop_memo(left) || expr_worth_loop_memo(right)
        }
        ExprKind::Junction { items, .. } => items.iter().any(|i| expr_worth_loop_memo(&i.operand)),
        ExprKind::Prefix { operator, operand } => {
            matches!(
                operator.kind,
                OperatorKind::PowerSet | OperatorKind::BigUnion
            ) || expr_worth_loop_memo(operand)
        }
        _ => false,
    }
}

fn push_unique_dep<'src>(deps: &mut Vec<FiniteLoopInfo<'src>>, info: FiniteLoopInfo<'src>) {
    if !deps.iter().any(|d| d.var == info.var) {
        deps.push(info);
    }
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn alloc_memo_table(&mut self) -> Option<u8> {
        if usize::from(self.next_memo_table) >= MAX_MEMO_TABLES {
            return None;
        }
        let id = self.next_memo_table;
        self.next_memo_table = id.checked_add(1)?;
        Some(id)
    }

    pub(super) fn push_loop_var(&mut self, var: &'src str, handle: &LoopHandle) {
        let info = match *handle {
            LoopHandle::Bitset { reg, univ } => self
                .universes
                .get(usize::from(univ))
                .and_then(|u| u8::try_from(u.elems.len()).ok())
                .filter(|&len| len > 0 && len <= 64)
                .map(|len| FiniteLoopInfo {
                    var,
                    len,
                    source: LoopIdxSource::Univ { reg, univ },
                }),
            LoopHandle::ConstRef { slot, iter, len } if len > 0 && len <= 64 => {
                Some(FiniteLoopInfo {
                    var,
                    len,
                    source: LoopIdxSource::ConstIter { slot, iter },
                })
            }
            LoopHandle::Int {
                reg,
                const_range: Some((low, len)),
            } if len > 0 && len <= 64 => Some(FiniteLoopInfo {
                var,
                len,
                source: LoopIdxSource::IntOffset { reg, low },
            }),
            _ => None,
        };
        self.loop_vars.push(LoopVarEntry { var, info });
    }

    /// Resolve the finite loop variables that `exprs` transitively depend on.
    /// Returns `Some(deps)` when `exprs` are unprimed, invariant w.r.t. at least one
    /// enclosing loop variable, depend on no unindexed locals, and have `product(len) <= 64`.
    pub(in crate::vm) fn resolve_memo_deps(
        &self,
        exprs: &[&Expr<'src>],
    ) -> Option<Vec<FiniteLoopInfo<'src>>> {
        if self.loop_vars.is_empty()
            || self.sub_depth > 0
            || self.at_val.is_some()
            || self.at_ref.is_some()
        {
            return None;
        }
        let mut deps: Vec<FiniteLoopInfo<'src>> = Vec::new();
        self.collect_memo_deps(exprs, &self.locals, &mut deps, 0)?;
        if deps.len() >= self.loop_vars.len() {
            return None;
        }
        let mut product = 1_usize;
        for d in &deps {
            product = product.checked_mul(usize::from(d.len))?;
            if product > 64 {
                return None;
            }
        }
        Some(deps)
    }

    fn collect_memo_deps(
        &self,
        exprs: &[&Expr<'src>],
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        deps: &mut Vec<FiniteLoopInfo<'src>>,
        depth: usize,
    ) -> Option<()> {
        if depth > 4 || exprs.iter().any(|e| expr_has_prime(e, self.env)) {
            return None;
        }
        let mut seen_names: Vec<&'src str> = Vec::new();
        for (name, loc) in locals.iter().rev() {
            if seen_names.contains(name) {
                continue;
            }
            seen_names.push(name);
            if exprs.iter().all(|e| expr_avoids_names(e, &[*name])) {
                continue;
            }
            match loc {
                LocalVal::Const(_) => {}
                LocalVal::Memo { deps: mdeps, .. } => {
                    for &d in mdeps.iter() {
                        push_unique_dep(deps, d);
                    }
                }
                LocalVal::Ast {
                    expr: aexpr,
                    snap,
                    primed: false,
                    ..
                } => {
                    self.collect_memo_deps(&[aexpr], snap, deps, depth + 1)?;
                }
                LocalVal::Reg(..) | LocalVal::Ref(_) => {
                    let entry = self.loop_vars.iter().rev().find(|lv| lv.var == *name)?;
                    let info = entry.info?;
                    if !info.matches_local(loc) {
                        return None;
                    }
                    push_unique_dep(deps, info);
                }
                LocalVal::Lazy { .. }
                | LocalVal::Ast { primed: true, .. }
                | LocalVal::Op { .. } => {
                    return None;
                }
            }
        }
        Some(())
    }

    fn emit_memo_idx(&mut self, deps: &[FiniteLoopInfo<'src>]) -> Option<Reg> {
        let idx_reg = self.alloc_reg()?;
        if deps.is_empty() {
            self.emit(Instr::LoadInt {
                dst: idx_reg,
                imm: 0,
            })?;
            return Some(idx_reg);
        }
        let mark = self.next_reg;
        for (i, dep) in deps.iter().enumerate() {
            let cur = if i == 0 { idx_reg } else { self.alloc_reg()? };
            match dep.source {
                LoopIdxSource::Univ { reg, univ } => {
                    self.emit(Instr::UnivIdx {
                        dst: cur,
                        src: reg,
                        univ,
                    })?;
                }
                LoopIdxSource::ConstIter { iter, .. } => {
                    self.emit(Instr::IterConstIdx { dst: cur, iter })?;
                }
                LoopIdxSource::IntOffset { reg, low } => {
                    if low == 0 {
                        self.emit(Instr::Move { dst: cur, src: reg })?;
                    } else {
                        let lo_r = self.alloc_reg()?;
                        self.emit(Instr::LoadInt {
                            dst: lo_r,
                            imm: low,
                        })?;
                        self.emit(Instr::IntBin {
                            dst: cur,
                            op: IntBinOp::Sub,
                            lhs: reg,
                            rhs: lo_r,
                        })?;
                    }
                }
            }
            if i > 0 {
                let stride = self.alloc_reg()?;
                self.emit(Instr::LoadInt {
                    dst: stride,
                    imm: i32::from(dep.len),
                })?;
                self.emit(Instr::IntBin {
                    dst: idx_reg,
                    op: IntBinOp::Mul,
                    lhs: idx_reg,
                    rhs: stride,
                })?;
                self.emit(Instr::IntBin {
                    dst: idx_reg,
                    op: IntBinOp::Add,
                    lhs: idx_reg,
                    rhs: cur,
                })?;
                self.reclaim_temps(mark);
            }
        }
        Some(idx_reg)
    }

    pub(in crate::vm) fn emit_memoized_body(
        &mut self,
        table: u8,
        deps: &[FiniteLoopInfo<'src>],
        compile_body: impl FnOnce(&mut Self) -> Option<(Reg, RegTy)>,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let after_dst = self.next_reg;
        let idx_reg = self.emit_memo_idx(deps)?;
        let miss_jmp = self.emit(Instr::MemoLoad {
            dst,
            idx: idx_reg,
            table,
            miss: 0,
        })?;
        let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
        let miss_pc = self.cur_pc()?;
        self.patch_jump(miss_jmp, miss_pc)?;
        let body_mark = self.next_reg;
        let (val, ty) = compile_body(self)?;
        self.emit(Instr::MemoStore {
            val,
            idx: idx_reg,
            table,
        })?;
        if val != dst {
            self.emit(Instr::Move { dst, src: val })?;
        }
        self.reclaim_temps(body_mark);
        let done_pc = self.cur_pc()?;
        self.patch_jump(hit_jmp, done_pc)?;
        self.reclaim_temps(after_dst);
        Some((dst, ty))
    }

    pub(in crate::vm) fn eval_memo_local(
        &mut self,
        (table, primed): (u8, bool),
        deps: &Rc<[FiniteLoopInfo<'src>]>,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        stack: &Rc<[usize]>,
    ) -> Option<(Reg, RegTy)> {
        if primed {
            let saved = std::mem::replace(&mut self.locals, snap.to_vec());
            let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
            let res = self.compile_expr(expr, scope, true);
            self.call_stack = saved_stack;
            self.locals = saved;
            return res;
        }
        self.emit_memoized_body(table, deps, |c| {
            let saved = std::mem::replace(&mut c.locals, snap.to_vec());
            let saved_stack = std::mem::replace(&mut c.call_stack, stack.to_vec());
            let res = c.compile_expr(expr, scope, false);
            c.call_stack = saved_stack;
            c.locals = saved;
            res
        })
    }

    pub(in crate::vm) fn try_compile_memo_global_call(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if primed || self.loop_vars.is_empty() || self.sub_depth > 0 || args.is_empty() {
            return None;
        }
        let (_, binding) = slot
            .and_then(|s| Some((s, self.env.global_slot(name, s)?)))
            .or_else(|| self.env.global_slot_by_name_entry(name))?;
        if !binding.is_pure || binding.pure_state_independent {
            return None;
        }
        let op = binding.operator.as_ref()?;
        let crate::environment::Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != args.len() || !expr_worth_loop_memo(body) {
            return None;
        }
        let arg_refs: Vec<&Expr<'src>> = args.iter().collect();
        let deps = self.resolve_memo_deps(&arg_refs)?;
        let table = self.alloc_memo_table()?;
        let op = op.clone();
        self.emit_memoized_body(table, &deps, |c| c.inline_closure(&op, args, scope, false))
    }

    /// Cross-action/cross-edge per-parent memoization for pure global operator calls
    /// inside finite loops (e.g. `TruncateOrExtendFile(LogicalFileContent, offset)` in
    /// `braf` or `Linearize(dag, LeaderVertex(r-2))` / `Children(dag, ...)` in `Sailfish`).
    pub(in crate::vm) fn try_compile_parent_memo_loop_call(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !self.allow_primed
            || primed
            || self.loop_vars.is_empty()
            || self.sub_depth > 0
            || self.at_val.is_some()
            || self.at_ref.is_some()
            || args.is_empty()
        {
            return None;
        }
        let (op_slot, binding) = slot
            .and_then(|s| Some((s, self.env.global_slot(name, s)?)))
            .or_else(|| self.env.global_slot_by_name_entry(name))?;
        if !binding.is_pure {
            return None;
        }
        let op = binding.operator.as_ref()?;
        let crate::environment::Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != args.len()
            || !expr_worth_parent_loop_memo(body)
            || expr_has_prime(body, self.env)
        {
            return None;
        }
        let (site_id, deps) = self.resolve_parent_loop_call_site(op_slot, args, scope)?;
        if deps.len() >= self.loop_vars.len() {
            return None;
        }
        let site = self.intern_parent_memo_site(site_id, u16::MAX, false)?;
        let op = op.clone();
        self.emit_parent_memo_keyed(site, &deps, |c| c.inline_closure(&op, args, scope, false))
    }

    fn resolve_parent_loop_call_site(
        &self,
        op_slot: usize,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<(u64, Vec<FiniteLoopInfo<'src>>)> {
        let mut deps: Vec<FiniteLoopInfo<'src>> = Vec::new();
        let mut h = u64::try_from(op_slot)
            .unwrap_or(0)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::try_from(args.as_ptr().addr()).unwrap_or(0);
        let arg_refs: Vec<&Expr<'src>> = args.iter().collect();
        self.collect_parent_loop_deps(&arg_refs, scope, &self.locals, &mut deps, &mut h, 0)?;
        let mut product = 1_usize;
        for d in &deps {
            product = product.checked_mul(usize::from(d.len))?;
            if product > 64 {
                return None;
            }
            let fp = match d.source {
                LoopIdxSource::Univ { univ, .. } => {
                    universe_fingerprint(self.universes.get(usize::from(univ))?)
                }
                LoopIdxSource::IntOffset { low, .. } => {
                    u64::from(low.cast_unsigned()).wrapping_mul(0x517c_c1b7_2722_0a95)
                }
                LoopIdxSource::ConstIter { .. } => return None,
            };
            h = (h.rotate_left(7) ^ fp).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        Some((h ^ (h >> 32), deps))
    }

    fn collect_parent_loop_deps(
        &self,
        exprs: &[&Expr<'src>],
        scope: &Scope<'ast, 'src>,
        locals: &[(&'src str, LocalVal<'ast, 'src>)],
        deps: &mut Vec<FiniteLoopInfo<'src>>,
        hash: &mut u64,
        depth: usize,
    ) -> Option<()> {
        if depth > 4 || exprs.iter().any(|e| expr_has_prime(e, self.env)) {
            return None;
        }
        let mut seen: Vec<&'src str> = Vec::new();
        for (name, loc) in locals.iter().rev() {
            if seen.contains(name) {
                continue;
            }
            seen.push(name);
            if exprs.iter().all(|e| expr_avoids_names(e, &[*name])) {
                continue;
            }
            match loc {
                LocalVal::Const(v) => mix_named_val(hash, name, v),
                LocalVal::Memo { deps: mdeps, .. } => {
                    for &d in mdeps.iter() {
                        push_unique_dep(deps, d);
                    }
                }
                LocalVal::Ast {
                    expr: aexpr,
                    scope: ascope,
                    snap,
                    primed: false,
                    ..
                } => {
                    self.collect_parent_loop_deps(&[aexpr], ascope, snap, deps, hash, depth + 1)?;
                }
                LocalVal::Reg(..) | LocalVal::Ref(_) => {
                    let entry = self.loop_vars.iter().rev().find(|lv| lv.var == *name)?;
                    let info = entry.info?;
                    if !info.matches_local(loc) {
                        return None;
                    }
                    push_unique_dep(deps, info);
                }
                LocalVal::Lazy { .. }
                | LocalVal::Ast { primed: true, .. }
                | LocalVal::Op { .. } => return None,
            }
        }
        let ok = scope.visit_bindings(|name, binding| {
            if seen.contains(&name) || exprs.iter().all(|e| expr_avoids_names(e, &[name])) {
                return true;
            }
            let Some(crate::environment::Binding::Value(v)) = binding else {
                return false;
            };
            seen.push(name);
            mix_named_val(hash, name, v);
            true
        });
        ok.then_some(())
    }

    fn emit_parent_memo_keyed(
        &mut self,
        site: u8,
        deps: &[FiniteLoopInfo<'src>],
        compile_body: impl FnOnce(&mut Self) -> Option<(Reg, RegTy)>,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let after_dst = self.next_reg;
        let key_reg = self.emit_memo_idx(deps)?;
        let miss_jmp = self.emit(Instr::ParentMemoLoad {
            dst,
            key: key_reg,
            site,
            miss: 0,
        })?;
        let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
        let miss_pc = self.cur_pc()?;
        self.patch_jump(miss_jmp, miss_pc)?;
        let body_mark = self.next_reg;
        let (val, ty) = compile_body(self)?;
        self.emit(Instr::ParentMemoStore {
            val,
            key: key_reg,
            site,
        })?;
        if val != dst {
            self.emit(Instr::Move { dst, src: val })?;
        }
        self.reclaim_temps(body_mark);
        let done_pc = self.cur_pc()?;
        self.patch_jump(hit_jmp, done_pc)?;
        self.reclaim_temps(after_dst);
        Some((dst, ty))
    }

    fn resolve_parent_arg_idx(
        &self,
        arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(ParentArgKey, u64, u8)> {
        let stripped = strip_group(arg);
        if let Some(val) = self.try_eval_const(stripped, scope) {
            for u in &self.universes {
                if let Some(bit) = u.bit_of_value(&val, &self.atoms) {
                    let len = u8::try_from(u.elems.len()).ok()?;
                    return Some((ParentArgKey::Const(bit), universe_fingerprint(u), len));
                }
            }
            return None;
        }
        if let ExprKind::Identifier(name) = stripped.kind
            && let Some(loc) = self.lookup_local(name)
            && let Some(entry) = self.loop_vars.iter().rev().find(|lv| lv.var == name)
            && let Some(info) = entry.info
            && info.matches_local(&loc)
            && let LoopIdxSource::Univ { reg, univ } = info.source
        {
            let u = self.universes.get(usize::from(univ))?;
            return Some((
                ParentArgKey::UnivReg { reg, univ },
                universe_fingerprint(u),
                info.len,
            ));
        }
        None
    }

    fn emit_parent_arg_key(&mut self, key: ParentArgKey) -> Option<Reg> {
        let dst = self.alloc_reg()?;
        match key {
            ParentArgKey::Const(bit) => {
                self.emit(Instr::LoadInt {
                    dst,
                    imm: i32::from(bit),
                })?;
            }
            ParentArgKey::UnivReg { reg, univ } => {
                self.emit(Instr::UnivIdx {
                    dst,
                    src: reg,
                    univ,
                })?;
            }
        }
        Some(dst)
    }

    /// Cross-action per-parent memoization for 1-arg pure global operators returning a bitset
    /// over `univ` (e.g. `ServerViewOn(i)` across 60+ actions per parent state).
    pub(super) fn try_compile_parent_memo_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        if !self.in_action || primed || self.sub_depth > 0 {
            return None;
        }
        let (name, slot, arg) = match &strip_group(expr).kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } if arguments.len() == 1 => (name.text, Some(*slot), &arguments[0]),
            ExprKind::Call { name, arguments } if arguments.len() == 1 => {
                (name.text, None, &arguments[0])
            }
            _ => return None,
        };
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let (op_slot, binding) = slot
            .and_then(|s| Some((s, self.env.global_slot(name, s)?)))
            .or_else(|| self.env.global_slot_by_name_entry(name))?;
        if !binding.is_pure || binding.pure_state_independent {
            return None;
        }
        let (arg_key, arg_fp, _) = self.resolve_parent_arg_idx(arg, scope)?;
        let ret_fp = universe_fingerprint(self.universes.get(usize::from(univ))?);
        let site_id = hash_parent_site(op_slot, arg_fp, ret_fp);
        let site = self.intern_parent_memo_site(site_id, univ, false)?;
        self.emit_parent_memo_bitset(expr, univ, scope, arg_key, site)
    }

    fn emit_parent_memo_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: UnivId,
        scope: &Scope<'ast, 'src>,
        arg_key: ParentArgKey,
        site: u8,
    ) -> Option<Reg> {
        let saved = (self.code.len(), self.next_reg, self.next_ref);
        let compiled = (|| {
            let dst = self.alloc_reg()?;
            let after_dst = self.next_reg;
            let key_reg = self.emit_parent_arg_key(arg_key)?;
            let miss_jmp = self.emit(Instr::ParentMemoLoad {
                dst,
                key: key_reg,
                site,
                miss: 0,
            })?;
            let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
            let miss_pc = self.cur_pc()?;
            self.patch_jump(miss_jmp, miss_pc)?;
            let ref_mark = self.next_ref;
            let rslot = self.try_compile_ref(expr, scope, false)?;
            self.emit(Instr::RefUnboxBitset {
                dst,
                src: rslot,
                univ,
            })?;
            self.next_ref = ref_mark;
            self.emit(Instr::ParentMemoStore {
                val: dst,
                key: key_reg,
                site,
            })?;
            let done_pc = self.cur_pc()?;
            self.patch_jump(hit_jmp, done_pc)?;
            self.reclaim_temps(after_dst);
            Some(dst)
        })();
        if compiled.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
        }
        compiled
    }

    /// Compute a stable per-parent `site_id` for a pure unprimed expression in a
    /// constant-specialized action (`loop_depth == 0`), hashing its AST pointer and
    /// all concrete constant `scope`/`locals` values it transitively references.
    pub(in crate::vm) fn resolve_parent_expr_site(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<u64> {
        if !self.in_action
            || self.loop_depth > 0
            || self.sub_depth > 0
            || self.at_val.is_some()
            || self.at_ref.is_some()
            || !expr_worth_loop_memo(expr)
        {
            return None;
        }
        let addr = u64::try_from(std::ptr::from_ref(expr).addr()).unwrap_or(0);
        let mut h = addr.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut used_scope = 0_usize;
        let mut total_scope = 0_usize;
        hash_parent_expr_deps(
            expr,
            self.env,
            scope,
            &self.locals,
            &mut h,
            (&mut used_scope, &mut total_scope),
            0,
        )?;
        // Only parent-memoize when at least one outer scope binding is unused by `expr`,
        // guaranteeing reuse across multiple unrolled instances of the same action.
        (total_scope >= 2 && used_scope < total_scope).then_some(h ^ (h >> 32))
    }

    /// Lower `elem \in Op(arg)` (e.g. `j \in ServerViewOn(i)`) via cross-action per-parent
    /// bitset memoization when `elem` belongs to a seeded `<= 64`-element universe.
    pub(super) fn try_compile_parent_memo_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_stripped: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !self.in_action || primed || self.sub_depth > 0 {
            return None;
        }
        let val = self.try_eval_const(strip_group(elem_expr), scope)?;
        let univ = self.universes.iter().enumerate().find_map(|(idx, u)| {
            u.bit_of_value(&val, &self.atoms)
                .and_then(|_| UnivId::try_from(idx).ok())
        })?;
        let bs = self.try_compile_parent_memo_bitset(set_stripped, univ, scope, primed)?;
        let (elem, _) = self.emit_const_value(&val)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::BitsetTestBit {
            dst,
            set: bs,
            elem,
            univ,
            negate,
        })?;
        Some((dst, RegTy::Bool))
    }

    /// Wrap a pure expression in `ParentMemoLoad` / `ParentMemoStore` keyed by `site_id`.
    pub(in crate::vm) fn emit_parent_memo_expr(
        &mut self,
        site_id: u64,
        compile_body: impl FnOnce(&mut Self) -> Option<(Reg, RegTy)>,
    ) -> Option<(Reg, RegTy)> {
        self.emit_epoch_memo_expr(site_id, false, compile_body)
    }

    fn emit_epoch_memo_expr(
        &mut self,
        site_id: u64,
        is_target: bool,
        compile_body: impl FnOnce(&mut Self) -> Option<(Reg, RegTy)>,
    ) -> Option<(Reg, RegTy)> {
        let site = self.intern_parent_memo_site(site_id, u16::MAX, is_target)?;
        let dst = self.alloc_reg()?;
        let after_dst = self.next_reg;
        let key_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: key_reg,
            imm: 0,
        })?;
        let miss_jmp = self.emit(Instr::ParentMemoLoad {
            dst,
            key: key_reg,
            site,
            miss: 0,
        })?;
        let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
        let miss_pc = self.cur_pc()?;
        self.patch_jump(miss_jmp, miss_pc)?;
        let body_mark = self.next_reg;
        let (val, ty) = compile_body(self)?;
        self.emit(Instr::ParentMemoStore {
            val,
            key: key_reg,
            site,
        })?;
        if val != dst {
            self.emit(Instr::Move { dst, src: val })?;
        }
        self.reclaim_temps(body_mark);
        let done_pc = self.cur_pc()?;
        self.patch_jump(hit_jmp, done_pc)?;
        self.reclaim_temps(after_dst);
        Some((dst, ty))
    }

    /// Wrap a pure 0-arg global state operator (e.g. `p2aMessages`, `LogicalFileContent`)
    /// in cross-parent value-keyed memoization (when it reads a single state slot) or
    /// cross-action/cross-property per-parent (or per-target when primed in action properties)
    /// epoch memoization.
    pub(in crate::vm) fn try_compile_parent_memo_zero_arg(
        &mut self,
        slot: usize,
        op: &crate::environment::OperatorClosure<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if primed && (!self.allow_primed || self.in_action || self.enabled_primed.is_some()) {
            return None;
        }
        let crate::environment::Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != 0 || !expr_worth_loop_memo(body) || expr_has_prime(body, self.env) {
            return None;
        }
        if op.scope.is_empty()
            && let Some(read_slot) = single_read_slot(body, self.env, &[])
        {
            let site_id = hash_parent_site(slot, self.env.env_id ^ 0x5630_4152, 0);
            let op = op.clone();
            if let Some(res) = self.emit_value_memo_slot(site_id, read_slot, primed, |c| {
                c.inline_closure(&op, &[], &Scope::default(), primed)
            }) {
                return Some(res);
            }
        }
        if !self.allow_primed {
            return None;
        }
        let site_id = hash_parent_site(slot, 0x5055_5245, 0);
        let op = op.clone();
        self.emit_epoch_memo_expr(site_id, primed, |c| {
            c.inline_closure(&op, &[], &Scope::default(), primed)
        })
    }

    /// Wrap a pure 1-arg global operator stub (`PureSubKind::Call1`, e.g.
    /// `LastTerm(log[i])`, `GetConfigVersion(i)`, `ServerViewOn(i)`) in
    /// cross-parent value-keyed memoization (for state-independent helpers or
    /// single-slot-read helpers) or cross-action per-parent epoch memoization.
    pub(in crate::vm) fn try_compile_parent_memo_call1(
        &mut self,
        op_key: usize,
        op: &crate::environment::OperatorClosure<'ast, 'src>,
        arg: &super::super::compile::PureSubArg,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if op_key == usize::MAX || primed {
            return None;
        }
        if let Some(res) = self.try_compile_value_memo_call1(op_key, op, arg, primed) {
            return Some(res);
        }
        if !self.in_action {
            return None;
        }
        let (arg_bit, site_id) = self.parent_memo_call1_key(op_key, arg)?;
        self.emit_parent_memo_call1_epoch(site_id, arg_bit, op, arg, primed)
    }

    fn try_compile_value_memo_call1(
        &mut self,
        op_key: usize,
        op: &crate::environment::OperatorClosure<'ast, 'src>,
        arg: &super::super::compile::PureSubArg,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !op.scope.is_empty() {
            return None;
        }
        let crate::environment::Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if !expr_worth_loop_memo(body) {
            return None;
        }
        let crate::Parameter::Value(pname) = parameters.iter().next()? else {
            return None;
        };
        if let Some(Some((_, binding))) = self.env.global_slots.get(op_key)
            && binding.is_pure
            && binding.pure_state_independent
            && matches!(
                arg,
                super::super::compile::PureSubArg::Slot(_)
                    | super::super::compile::PureSubArg::SlotIndex { .. }
            )
            && let Some(res) =
                self.try_compile_value_memo_call1_indep(op_key, op, pname, body, arg, primed)
        {
            return Some(res);
        }
        if !self.in_action {
            return None;
        }
        let super::super::compile::PureSubArg::Const(val) = arg else {
            return None;
        };
        let (bit, univ_fp) = self.universes.iter().find_map(|u| {
            let b = u.bit_of_value(val, &self.atoms)?;
            Some((u16::from(b), universe_fingerprint(u)))
        })?;
        let read_slot = single_read_slot(body, self.env, &[pname])?;
        let val_site_id = hash_parent_site(
            op_key,
            self.env.env_id ^ univ_fp ^ 0x5643_3153,
            u64::from(bit).wrapping_add(1),
        );
        self.emit_value_memo_slot(val_site_id, read_slot, primed, |c| {
            c.compile_pure_call1_body(op, arg, primed)
        })
    }

    fn parent_memo_call1_key(
        &self,
        op_key: usize,
        arg: &super::super::compile::PureSubArg,
    ) -> Option<(u16, u64)> {
        match arg {
            super::super::compile::PureSubArg::Slot(slot) => {
                let slot_bit = u16::try_from(*slot).ok()?;
                Some((slot_bit, hash_parent_site(op_key, 0x534C_4F54, 0)))
            }
            super::super::compile::PureSubArg::Const(val) => {
                let (bit, univ_fp) = self.universes.iter().find_map(|u| {
                    let b = u.bit_of_value(val, &self.atoms)?;
                    Some((u16::from(b), universe_fingerprint(u)))
                })?;
                Some((bit, hash_parent_site(op_key, univ_fp ^ 0x4341_4C31, 0)))
            }
            super::super::compile::PureSubArg::SlotIndex { slot, key } => {
                let slot_tag = u64::try_from(*slot).ok()?.wrapping_add(1);
                let (bit, univ_fp) = self.universes.iter().find_map(|u| {
                    let b = u.bit_of_value(key, &self.atoms)?;
                    Some((u16::from(b), universe_fingerprint(u)))
                })?;
                Some((
                    bit,
                    hash_parent_site(op_key, univ_fp ^ 0x4341_4C31, slot_tag),
                ))
            }
        }
    }

    fn emit_parent_memo_call1_epoch(
        &mut self,
        site_id: u64,
        arg_bit: u16,
        op: &crate::environment::OperatorClosure<'ast, 'src>,
        arg: &super::super::compile::PureSubArg,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let site = self.intern_parent_memo_site(site_id, u16::MAX, false)?;
        let dst = self.alloc_reg()?;
        let after_dst = self.next_reg;
        let key_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: key_reg,
            imm: i32::from(arg_bit),
        })?;
        let miss_jmp = self.emit(Instr::ParentMemoLoad {
            dst,
            key: key_reg,
            site,
            miss: 0,
        })?;
        let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
        let miss_pc = self.cur_pc()?;
        self.patch_jump(miss_jmp, miss_pc)?;
        let body_mark = self.next_reg;
        let (val, ty) = self.compile_pure_call1_body(op, arg, primed)?;
        self.emit(Instr::ParentMemoStore {
            val,
            key: key_reg,
            site,
        })?;
        if val != dst {
            self.emit(Instr::Move { dst, src: val })?;
        }
        self.reclaim_temps(body_mark);
        let done_pc = self.cur_pc()?;
        self.patch_jump(hit_jmp, done_pc)?;
        self.reclaim_temps(after_dst);
        Some((dst, ty))
    }

    fn try_compile_value_memo_call1_indep(
        &mut self,
        op_key: usize,
        op: &crate::environment::OperatorClosure<'ast, 'src>,
        pname: &'src str,
        body: &'ast Expr<'src>,
        arg: &super::super::compile::PureSubArg,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.read_mask,
            self.primed_read_mask,
        );
        let compiled = (|| {
            let site_id = hash_parent_site(op_key, self.env.env_id ^ 0x564D_454D, 0);
            let site = self.intern_parent_memo_site(site_id, u16::MAX, false)?;
            let dst = self.alloc_reg()?;
            let after_dst = self.next_reg;
            let ref_mark = self.next_ref;
            let key_ref = match arg {
                super::super::compile::PureSubArg::Slot(slot) => {
                    self.emit_borrow_state_slot(*slot, primed)?
                }
                super::super::compile::PureSubArg::SlotIndex { slot, key } => {
                    self.emit_borrow_slot_const_index(*slot, key, primed)?
                }
                super::super::compile::PureSubArg::Const(_) => return None,
            };
            let miss_jmp = self.emit(Instr::ValueMemoLoad {
                dst,
                key: key_ref,
                site,
                miss: 0,
            })?;
            let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
            let miss_pc = self.cur_pc()?;
            self.patch_jump(miss_jmp, miss_pc)?;
            let body_mark = self.next_reg;
            let prev_locals =
                std::mem::replace(&mut self.locals, vec![(pname, LocalVal::Ref(key_ref))]);
            let body_res = self.compile_expr(body, &op.scope, primed);
            self.locals = prev_locals;
            let (val, ty) = body_res?;
            self.emit(Instr::ValueMemoStore {
                val,
                key: key_ref,
                site,
            })?;
            if val != dst {
                self.emit(Instr::Move { dst, src: val })?;
            }
            self.reclaim_temps(body_mark);
            let done_pc = self.cur_pc()?;
            self.patch_jump(hit_jmp, done_pc)?;
            self.next_ref = ref_mark;
            self.reclaim_temps(after_dst);
            Some((dst, ty))
        })();
        if compiled.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.read_mask = saved.3;
            self.primed_read_mask = saved.4;
        }
        compiled
    }

    fn emit_value_memo_slot(
        &mut self,
        site_id: u64,
        read_slot: usize,
        primed: bool,
        compile_body: impl FnOnce(&mut Self) -> Option<(Reg, RegTy)>,
    ) -> Option<(Reg, RegTy)> {
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.read_mask,
            self.primed_read_mask,
        );
        let compiled = (|| {
            let site = self.intern_parent_memo_site(site_id, u16::MAX, false)?;
            let dst = self.alloc_reg()?;
            let after_dst = self.next_reg;
            let ref_mark = self.next_ref;
            let key_ref = self.emit_borrow_state_slot(read_slot, primed)?;
            let miss_jmp = self.emit(Instr::ValueMemoLoad {
                dst,
                key: key_ref,
                site,
                miss: 0,
            })?;
            let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
            let miss_pc = self.cur_pc()?;
            self.patch_jump(miss_jmp, miss_pc)?;
            let body_mark = self.next_reg;
            let (val, ty) = compile_body(self)?;
            self.emit(Instr::ValueMemoStore {
                val,
                key: key_ref,
                site,
            })?;
            if val != dst {
                self.emit(Instr::Move { dst, src: val })?;
            }
            self.reclaim_temps(body_mark);
            let done_pc = self.cur_pc()?;
            self.patch_jump(hit_jmp, done_pc)?;
            self.next_ref = ref_mark;
            self.reclaim_temps(after_dst);
            Some((dst, ty))
        })();
        if compiled.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.read_mask = saved.3;
            self.primed_read_mask = saved.4;
        }
        compiled
    }
}

/// If `expr` is a pure unprimed expression that reads strictly one state slot
/// (`< 64`), return that slot index; otherwise return `None`.
fn single_read_slot<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &crate::Environment<'ast, 'src>,
    bound: &[&'src str],
) -> Option<usize> {
    let mut mask = 0_u64;
    let mut bound_buf = bound.to_vec();
    collect_read_slots(expr, env, &mut bound_buf, &mut mask, 0)?;
    mask.is_power_of_two()
        .then(|| usize::try_from(mask.trailing_zeros()).unwrap_or(0))
}

fn record_slot_bit(slot: usize, mask: &mut u64) -> Option<()> {
    if slot >= 64 {
        return None;
    }
    *mask |= 1_u64 << slot;
    (mask.count_ones() <= 1).then_some(())
}

fn collect_read_slots<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &crate::Environment<'ast, 'src>,
    bound: &mut Vec<&'src str>,
    mask: &mut u64,
    depth: usize,
) -> Option<()> {
    if depth > 4 || mask.count_ones() > 1 {
        return None;
    }
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => Some(()),
        ExprKind::StateRead { name, slot } => {
            if bound.contains(name) {
                return Some(());
            }
            record_slot_bit(*slot, mask)
        }
        ExprKind::Identifier(name) => {
            if bound.contains(name) {
                return Some(());
            }
            if let Some(slot) = env.variables.slot(name) {
                return record_slot_bit(slot, mask);
            }
            let (_, binding) = env.global_slot_by_name_entry(name)?;
            collect_zero_arg_binding_slots(binding, env, bound, mask, depth)
        }
        ExprKind::GlobalRead { name, slot } => {
            let binding = env.global_slot(name, *slot)?;
            collect_zero_arg_binding_slots(binding, env, bound, mask, depth)
        }
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => {
            collect_read_slots(inner, env, bound, mask, depth)
        }
        ExprKind::Binary { left, right, .. } => {
            collect_read_slots(left, env, bound, mask, depth)?;
            collect_read_slots(right, env, bound, mask, depth)
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_read_slots(condition, env, bound, mask, depth)?;
            collect_read_slots(then_branch, env, bound, mask, depth)?;
            collect_read_slots(else_branch, env, bound, mask, depth)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => collect_call_read_slots(name.text, Some(*slot), arguments, env, bound, mask, depth),
        ExprKind::Call { name, arguments } => {
            collect_call_read_slots(name.text, None, arguments, env, bound, mask, depth)
        }
        _ => collect_compound_read_slots(expr, env, bound, mask, depth),
    }
}

fn collect_compound_read_slots<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &crate::Environment<'ast, 'src>,
    bound: &mut Vec<&'src str>,
    mask: &mut u64,
    depth: usize,
) -> Option<()> {
    match &expr.kind {
        ExprKind::Index { target, arguments } => {
            collect_read_slots(target, env, bound, mask, depth)?;
            for arg in arguments {
                collect_read_slots(arg, env, bound, mask, depth)?;
            }
            Some(())
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            for item in items {
                collect_read_slots(item, env, bound, mask, depth)?;
            }
            Some(())
        }
        ExprKind::Record(fields) => {
            for field in fields {
                collect_read_slots(&field.value, env, bound, mask, depth)?;
            }
            Some(())
        }
        _ => collect_bound_read_slots(expr, env, bound, mask, depth),
    }
}

fn collect_zero_arg_binding_slots<'ast, 'src>(
    binding: &crate::environment::GlobalBinding<'ast, 'src>,
    env: &crate::Environment<'ast, 'src>,
    bound: &mut Vec<&'src str>,
    mask: &mut u64,
    depth: usize,
) -> Option<()> {
    if binding.constant.is_some() {
        return Some(());
    }
    let op = binding.operator.as_ref()?;
    if !binding.is_pure || !op.scope.is_empty() {
        return None;
    }
    let crate::environment::Target::Definition { parameters, body } = op.target else {
        return None;
    };
    if parameters.len() != 0 {
        return None;
    }
    collect_read_slots(body, env, bound, mask, depth + 1)
}

fn collect_bound_read_slots<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &crate::Environment<'ast, 'src>,
    bound: &mut Vec<&'src str>,
    mask: &mut u64,
    depth: usize,
) -> Option<()> {
    match &expr.kind {
        ExprKind::SetFilter {
            bound: filter_bound,
            predicate,
        } => {
            collect_read_slots(&filter_bound.domain, env, bound, mask, depth)?;
            let saved_len = bound.len();
            push_bound_names(filter_bound, bound);
            let res = collect_read_slots(predicate, env, bound, mask, depth);
            bound.truncate(saved_len);
            res
        }
        ExprKind::SetMap { element, bounds }
        | ExprKind::Function {
            body: element,
            bounds,
        } => {
            let saved_len = bound.len();
            for b in bounds {
                collect_read_slots(&b.domain, env, bound, mask, depth)?;
                push_bound_names(b, bound);
            }
            let res = collect_read_slots(element, env, bound, mask, depth);
            bound.truncate(saved_len);
            res
        }
        ExprKind::Quantifier {
            bindings: diodor_syntax::QuantifierBindings::Bounded(bounds),
            body,
            ..
        } => {
            let saved_len = bound.len();
            for b in bounds {
                collect_read_slots(&b.domain, env, bound, mask, depth)?;
                push_bound_names(b, bound);
            }
            let res = collect_read_slots(body, env, bound, mask, depth);
            bound.truncate(saved_len);
            res
        }
        ExprKind::Choose {
            binder,
            domain,
            predicate,
        } => {
            let dom = domain.as_deref()?;
            collect_read_slots(dom, env, bound, mask, depth)?;
            let saved_len = bound.len();
            push_binder_names(binder, bound);
            let res = collect_read_slots(predicate, env, bound, mask, depth);
            bound.truncate(saved_len);
            res
        }
        _ => None,
    }
}

fn collect_call_read_slots<'ast, 'src>(
    name: &'src str,
    slot: Option<usize>,
    arguments: &'ast [Expr<'src>],
    env: &crate::Environment<'ast, 'src>,
    bound: &mut Vec<&'src str>,
    mask: &mut u64,
    depth: usize,
) -> Option<()> {
    for arg in arguments {
        collect_read_slots(arg, env, bound, mask, depth)?;
    }
    let binding = slot
        .and_then(|s| env.global_slot(name, s))
        .or_else(|| env.global_slot_by_name_entry(name).map(|(_, b)| b))?;
    let op = binding.operator.as_ref()?;
    match op.target {
        crate::environment::Target::Builtin(_) => binding.is_pure.then_some(()),
        crate::environment::Target::Definition { parameters, body } => {
            if !binding.is_pure || !op.scope.is_empty() || parameters.len() != arguments.len() {
                return None;
            }
            let saved_len = bound.len();
            for p in parameters.iter() {
                let crate::Parameter::Value(pname) = p else {
                    bound.truncate(saved_len);
                    return None;
                };
                bound.push(pname);
            }
            let res = collect_read_slots(body, env, bound, mask, depth + 1);
            bound.truncate(saved_len);
            res
        }
        crate::environment::Target::Function { .. } => None,
    }
}

fn push_bound_names<'src>(b: &diodor_syntax::Bound<'src>, bound: &mut Vec<&'src str>) {
    push_binder_names(&b.binder, bound);
}

fn push_binder_names<'src>(binder: &diodor_syntax::Binder<'src>, bound: &mut Vec<&'src str>) {
    match binder {
        diodor_syntax::Binder::Names(ids) | diodor_syntax::Binder::Tuple { names: ids, .. } => {
            for id in ids {
                bound.push(id.text);
            }
        }
    }
}

fn hash_parent_expr_deps<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &crate::Environment<'_, '_>,
    scope: &Scope<'ast, 'src>,
    locals: &[(&'src str, LocalVal<'ast, 'src>)],
    hash: &mut u64,
    (used_scope, total_scope): (&mut usize, &mut usize),
    depth: usize,
) -> Option<()> {
    if depth > 4 || expr_has_prime(expr, env) {
        return None;
    }
    let mut seen: Vec<&'src str> = Vec::new();
    for (name, loc) in locals.iter().rev() {
        if seen.contains(name) {
            continue;
        }
        seen.push(name);
        if expr_avoids_names(expr, &[*name]) {
            continue;
        }
        match loc {
            LocalVal::Const(v) => {
                mix_named_val(hash, name, v);
            }
            LocalVal::Ast {
                expr: aexpr,
                scope: ascope,
                snap,
                primed: false,
                ..
            } => {
                hash_parent_expr_deps(
                    aexpr,
                    env,
                    ascope,
                    snap,
                    hash,
                    (used_scope, total_scope),
                    depth + 1,
                )?;
            }
            _ => return None,
        }
    }
    let ok = scope.visit_bindings(|name, binding| {
        if seen.contains(&name) {
            return true;
        }
        if depth == 0 && binding.is_some() {
            *total_scope += 1;
        }
        if expr_avoids_names(expr, &[name]) {
            return true;
        }
        let Some(crate::environment::Binding::Value(v)) = binding else {
            return false;
        };
        seen.push(name);
        if depth == 0 {
            *used_scope += 1;
        }
        mix_named_val(hash, name, v);
        true
    });
    ok.then_some(())
}

fn mix_named_val(hash: &mut u64, name: &str, val: &diodor_values::Value) {
    for &b in name.as_bytes() {
        *hash = (*hash ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    *hash = (hash.rotate_left(7) ^ diodor_values::fast_hash_value(val))
        .wrapping_mul(0x517c_c1b7_2722_0a95);
}

#[derive(Clone, Copy)]
enum ParentArgKey {
    Const(u8),
    UnivReg { reg: Reg, univ: UnivId },
}

fn universe_fingerprint(u: &super::super::value::Universe) -> u64 {
    let mut h = u64::try_from(u.elems.len())
        .unwrap_or(0)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for elem in &u.elems {
        h = (h.rotate_left(7) ^ diodor_values::fast_hash_value(elem))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

fn hash_parent_site(op_slot: usize, arg_fp: u64, ret_fp: u64) -> u64 {
    let mut h = u64::try_from(op_slot)
        .unwrap_or(0)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h = (h ^ arg_fp).wrapping_mul(0x517c_c1b7_2722_0a95);
    h = (h ^ ret_fp).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}
