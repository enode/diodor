//! General incremental delta checking for top-level `\A` invariants compiled to VM bytecode.
//!
//! When a parent state already satisfied a pure top-level `\A` conjunct:
//! - For grown explicit sets (`S' = S \cup \Delta`), we only evaluate `Body(x)` for
//!   `x \in \Delta` (or pairs touching `\Delta` for `\A x, y \in S`) whenever every
//!   other state slot read by `Body` is unchanged or appears only in monotone-positive
//!   positions (`\in V`, `\subseteq V`, `\E y \in V`) of sets that only grew.
//! - For constant-domain `\A x \in C : Body(x)` where function slots in `indexed_mask`
//!   are only read at `[x]` and all other slots are unchanged, we only evaluate `Body(k)`
//!   for keys `k` whose mapped value changed (`EXCEPT` / single-key updates).
//!
//! Any `Some(false)`, error, or unsupported case returns `false` so callers fall back
//! to full evaluation, preserving 100% TLC soundness and exact diagnostics.

use std::collections::HashSet;

use diodor_model::Model;
use diodor_syntax::{
    Binder, Bound, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind,
};
use diodor_values::{Kind, Native, Value};

use super::compile::as_binary;
use super::const_set::{
    const_small_set, elem_in_const_set_checked, explicit_set_appended_tail, strip_group,
};

/// Compiled incremental delta strategy for a VM-evaluated `\A` invariant conjunct.
#[derive(Debug)]
pub(crate) enum IncrementalVmCheck {
    /// `\A x \in S : Body(x)` or `\A x \in S \ ConstSet : Body(x)`.
    GrownSetSingle {
        dom_slot: usize,
        exclude_const: Option<Vec<Value>>,
        body_read_mask: u64,
        non_mono_mask: u64,
        body_vm: diodor_eval::vm::VmProgram,
    },
    /// `\A x, y \in S : Body(x, y)`.
    GrownSetPair {
        dom_slot: usize,
        body_read_mask: u64,
        non_mono_mask: u64,
        body_vm: diodor_eval::vm::VmProgram,
    },
    /// `\A x \in ConstDom : Body(x)` where function slots in `indexed_mask` are only read as `f[x]`.
    FuncKeyDelta {
        domain: Vec<Value>,
        indexed_mask: u64,
        other_mask: u64,
        body_vm: diodor_eval::vm::VmProgram,
    },
}

impl IncrementalVmCheck {
    /// Attempt to compile an incremental delta checker for a pure `\A` expression.
    #[must_use]
    pub(crate) fn compile(
        expr: &Expr<'_>,
        model: &Model<'_, '_, '_, '_>,
        env: &diodor_eval::Environment<'_, '_>,
        native: Native<'_>,
        read_mask: u64,
    ) -> Option<Self> {
        let ExprKind::Quantifier {
            kind: QuantifierKind::ForAll,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } = &strip_group(expr).kind
        else {
            return None;
        };
        let [bound] = bounds.as_slice() else {
            return None;
        };
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let dom = strip_group(&bound.domain);
        let body = strip_group(body);
        match names.as_slice() {
            [var] => compile_single(var.text, dom, body, model, env, native, read_mask),
            [v1, v2] => compile_pair(v1.text, v2.text, dom, body, env, native, read_mask),
            _ => None,
        }
    }

    /// Returns `true` ONLY when the delta proves the invariant holds in the child
    /// state given that the parent state already satisfied it with zero errors.
    #[inline]
    pub(crate) fn eval_proved_incremental<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value> + Copy,
        native: Native<'_>,
    ) -> bool {
        if diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::On {
            return false;
        }
        match self {
            Self::GrownSetSingle {
                dom_slot,
                exclude_const,
                body_read_mask,
                non_mono_mask,
                body_vm,
            } => eval_grown_set_single(
                *dom_slot,
                exclude_const.as_deref(),
                (*body_read_mask, *non_mono_mask),
                body_vm,
                parent_get,
                get,
                native,
            ),
            Self::GrownSetPair {
                dom_slot,
                body_read_mask,
                non_mono_mask,
                body_vm,
            } => eval_grown_set_pair(
                *dom_slot,
                (*body_read_mask, *non_mono_mask),
                body_vm,
                parent_get,
                get,
                native,
            ),
            Self::FuncKeyDelta {
                domain,
                indexed_mask,
                other_mask,
                body_vm,
            } => eval_func_key_delta(
                domain,
                *indexed_mask,
                *other_mask,
                body_vm,
                parent_get,
                get,
                native,
            ),
        }
    }
}

fn compile_single(
    var: &str,
    dom: &Expr<'_>,
    body: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
    read_mask: u64,
) -> Option<IncrementalVmCheck> {
    if let Some((dom_slot, exclude_const)) = match_set_or_set_diff(dom, model, env, native) {
        let body_vm = diodor_eval::vm::compile_predicate_with_params(
            body,
            &[var],
            env,
            &diodor_eval::LexicalScope::default(),
            native,
        )?;
        let body_read_mask = body_vm.read_mask;
        if body_read_mask == u64::MAX {
            return None;
        }
        let mut mono = MonoAnalysis::default();
        let non_mono_mask = if mono.visit_expr(body, true, env, &mut HashSet::from([var])) {
            mono.non_mono_mask
        } else {
            body_read_mask
        };
        return Some(IncrementalVmCheck::GrownSetSingle {
            dom_slot,
            exclude_const,
            body_read_mask,
            non_mono_mask,
            body_vm,
        });
    }
    let domain = const_small_set(dom, model, native)?;
    if domain.is_empty() || domain.len() > 64 {
        return None;
    }
    let mut fn_ana = FuncIndexAnalysis::default();
    if !fn_ana.visit_expr(body, var, env, &mut HashSet::from([var])) {
        return None;
    }
    let indexed_only = fn_ana.indexed_mask & !fn_ana.unindexed_mask;
    if indexed_only == 0 {
        return None;
    }
    let body_vm = diodor_eval::vm::compile_predicate_with_params(
        body,
        &[var],
        env,
        &diodor_eval::LexicalScope::default(),
        native,
    )?;
    if body_vm.read_mask == u64::MAX {
        return None;
    }
    let other_mask = (read_mask | body_vm.read_mask) & !indexed_only;
    Some(IncrementalVmCheck::FuncKeyDelta {
        domain,
        indexed_mask: indexed_only,
        other_mask,
        body_vm,
    })
}

fn compile_pair(
    v1: &str,
    v2: &str,
    dom: &Expr<'_>,
    body: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
    _read_mask: u64,
) -> Option<IncrementalVmCheck> {
    let ExprKind::StateRead { slot: dom_slot, .. } = &dom.kind else {
        return None;
    };
    let body_vm = diodor_eval::vm::compile_predicate_with_params(
        body,
        &[v1, v2],
        env,
        &diodor_eval::LexicalScope::default(),
        native,
    )?;
    let body_read_mask = body_vm.read_mask;
    if body_read_mask == u64::MAX {
        return None;
    }
    let mut mono = MonoAnalysis::default();
    let non_mono_mask = if mono.visit_expr(body, true, env, &mut HashSet::from([v1, v2])) {
        mono.non_mono_mask
    } else {
        body_read_mask
    };
    Some(IncrementalVmCheck::GrownSetPair {
        dom_slot: *dom_slot,
        body_read_mask,
        non_mono_mask,
        body_vm,
    })
}

fn match_set_or_set_diff(
    dom: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<(usize, Option<Vec<Value>>)> {
    if let ExprKind::StateRead { slot, .. } = &dom.kind {
        return Some((*slot, None));
    }
    let (lhs, OperatorKind::SetDifference, rhs) = as_binary(dom, env)? else {
        return None;
    };
    let ExprKind::StateRead { slot, .. } = &strip_group(lhs).kind else {
        return None;
    };
    let excl = const_small_set(strip_group(rhs), model, native)?;
    Some((*slot, Some(excl)))
}

#[inline]
fn body_slots_monotone_ok<'a>(
    body_read_mask: u64,
    non_mono_mask: u64,
    parent_get: &impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value>,
) -> bool {
    let mut rem = body_read_mask;
    while rem != 0 {
        let slot = usize::try_from(rem.trailing_zeros()).unwrap_or(0);
        rem &= rem - 1;
        let (Some(pv), Some(cv)) = (parent_get(slot), get(slot)) else {
            return false;
        };
        if pv.same_representation(cv) {
            continue;
        }
        if (non_mono_mask & (1_u64 << slot)) != 0 || explicit_set_appended_tail(pv, cv).is_none() {
            return false;
        }
    }
    true
}

fn eval_grown_set_single<'a>(
    dom_slot: usize,
    exclude_const: Option<&[Value]>,
    (body_read_mask, non_mono_mask): (u64, u64),
    body_vm: &diodor_eval::vm::VmProgram,
    parent_get: impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value> + Copy,
    native: Native<'_>,
) -> bool {
    let (Some(old_dom), Some(new_dom)) = (parent_get(dom_slot), get(dom_slot)) else {
        return false;
    };
    let Some(tail) = explicit_set_appended_tail(old_dom, new_dom) else {
        return false;
    };
    if !body_slots_monotone_ok(body_read_mask, non_mono_mask, &parent_get, get) {
        return false;
    }
    for elem in tail {
        if let Some(excl) = exclude_const {
            match elem_in_const_set_checked(elem, excl, native) {
                Some(true) => continue,
                Some(false) => {}
                None => return false,
            }
        }
        if diodor_eval::vm::eval_bool_with_params_by(body_vm, &[elem], get, native) != Some(true) {
            return false;
        }
    }
    true
}

fn eval_grown_set_pair<'a>(
    dom_slot: usize,
    (body_read_mask, non_mono_mask): (u64, u64),
    body_vm: &diodor_eval::vm::VmProgram,
    parent_get: impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value> + Copy,
    native: Native<'_>,
) -> bool {
    let (Some(old_dom), Some(new_dom)) = (parent_get(dom_slot), get(dom_slot)) else {
        return false;
    };
    let Some(tail) = explicit_set_appended_tail(old_dom, new_dom) else {
        return false;
    };
    if !body_slots_monotone_ok(body_read_mask, non_mono_mask, &parent_get, get) {
        return false;
    }
    if tail.is_empty() {
        return true;
    }
    let (Some(old_raw), Some(new_raw)) = (old_dom.explicit_set_raw(), new_dom.explicit_set_raw())
    else {
        return false;
    };
    let old_prefix = &new_raw[..old_raw.len()];
    for x in tail {
        for y in new_raw {
            if diodor_eval::vm::eval_bool_with_params_by(body_vm, &[x, y], get, native)
                != Some(true)
            {
                return false;
            }
        }
    }
    for x in old_prefix {
        for y in tail {
            if diodor_eval::vm::eval_bool_with_params_by(body_vm, &[x, y], get, native)
                != Some(true)
            {
                return false;
            }
        }
    }
    true
}

fn eval_func_key_delta<'a>(
    domain: &[Value],
    indexed_mask: u64,
    other_mask: u64,
    body_vm: &diodor_eval::vm::VmProgram,
    parent_get: impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value> + Copy,
    native: Native<'_>,
) -> bool {
    let mut rem_other = other_mask;
    while rem_other != 0 {
        let slot = usize::try_from(rem_other.trailing_zeros()).unwrap_or(0);
        rem_other &= rem_other - 1;
        let (Some(pv), Some(cv)) = (parent_get(slot), get(slot)) else {
            return false;
        };
        if !pv.same_representation(cv) {
            return false;
        }
    }
    let Some(mut changed_keys) =
        collect_changed_func_keys(domain, indexed_mask, &parent_get, get, native)
    else {
        return false;
    };
    while changed_keys != 0 {
        let idx = usize::try_from(changed_keys.trailing_zeros()).unwrap_or(0);
        changed_keys &= changed_keys - 1;
        if diodor_eval::vm::eval_bool_with_params_by(body_vm, &[&domain[idx]], get, native)
            != Some(true)
        {
            return false;
        }
    }
    true
}

fn collect_changed_func_keys<'a>(
    domain: &[Value],
    indexed_mask: u64,
    parent_get: &impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> Option<u64> {
    let mut changed_keys = 0_u64;
    let mut rem_fn = indexed_mask;
    while rem_fn != 0 {
        let slot = usize::try_from(rem_fn.trailing_zeros()).unwrap_or(0);
        rem_fn &= rem_fn - 1;
        let (old_fn, new_fn) = (parent_get(slot)?, get(slot)?);
        if old_fn.same_representation(new_fn) {
            continue;
        }
        if old_fn.kind() != Kind::Function || new_fn.kind() != Kind::Function {
            return None;
        }
        let (old_entries, new_entries) = (old_fn.entries().ok()?, new_fn.entries().ok()?);
        if old_entries.len() != domain.len() || new_entries.len() != domain.len() {
            return None;
        }
        for (i, (((ok, ov), (nk, nv)), dom)) in old_entries
            .into_iter()
            .zip(new_entries)
            .zip(domain)
            .enumerate()
        {
            if !ok.same_representation(&nk)
                || (!ok.same_representation(dom) && native.eq(&ok, dom).ok() != Some(true))
            {
                return None;
            }
            if !ov.same_representation(nv) {
                changed_keys |= 1_u64 << i;
            }
        }
    }
    Some(changed_keys)
}

#[derive(Default)]
struct MonoAnalysis {
    non_mono_mask: u64,
}

impl MonoAnalysis {
    fn mark_all_non_mono(&mut self, expr: &Expr<'_>, locals: &HashSet<&str>) -> bool {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::Identifier(_)
            | ExprKind::At => true,
            ExprKind::StateRead { name, slot } => {
                if !locals.contains(name) {
                    if *slot >= 64 {
                        return false;
                    }
                    self.non_mono_mask |= 1_u64 << *slot;
                }
                true
            }
            ExprKind::Group(inner)
            | ExprKind::Field { target: inner, .. }
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. } => self.mark_all_non_mono(inner, locals),
            ExprKind::Binary { left, right, .. }
            | ExprKind::FunctionSet {
                domain: left,
                range: right,
            } => self.mark_all_non_mono(left, locals) && self.mark_all_non_mono(right, locals),
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                items.iter().all(|e| self.mark_all_non_mono(e, locals))
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.mark_all_non_mono(&f.value, locals)),
            ExprKind::Index { target, arguments } => {
                self.mark_all_non_mono(target, locals)
                    && arguments.iter().all(|a| self.mark_all_non_mono(a, locals))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.mark_all_non_mono(condition, locals)
                    && self.mark_all_non_mono(then_branch, locals)
                    && self.mark_all_non_mono(else_branch, locals)
            }
            _ => self.mark_compound_non_mono(expr, locals),
        }
    }

    fn mark_compound_non_mono(&mut self, expr: &Expr<'_>, locals: &HashSet<&str>) -> bool {
        match &expr.kind {
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|it| self.mark_all_non_mono(&it.operand, locals)),
            ExprKind::Quantifier {
                bindings: QuantifierBindings::Bounded(bounds),
                body,
                ..
            }
            | ExprKind::Function { bounds, body } => {
                self.mark_bounds_non_mono(bounds, body, locals)
            }
            ExprKind::SetMap { element, bounds } => {
                self.mark_bounds_non_mono(bounds, element, locals)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.mark_bounds_non_mono(std::slice::from_ref(bound), predicate, locals)
            }
            _ => false,
        }
    }

    fn mark_bounds_non_mono(
        &mut self,
        bounds: &[Bound<'_>],
        body: &Expr<'_>,
        locals: &HashSet<&str>,
    ) -> bool {
        for b in bounds {
            if !self.mark_all_non_mono(&b.domain, locals) {
                return false;
            }
        }
        let mut inner = locals.clone();
        for b in bounds {
            insert_binder_names(&b.binder, &mut inner);
        }
        self.mark_all_non_mono(body, &inner)
    }

    fn visit_expr<'src>(
        &mut self,
        expr: &Expr<'src>,
        pos: bool,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &mut HashSet<&'src str>,
    ) -> bool {
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::Junction {
                kind: OperatorKind::And | OperatorKind::Or,
                items,
            } => items
                .iter()
                .all(|it| self.visit_expr(&it.operand, pos, env, locals)),
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Not => {
                self.visit_expr(operand, !pos, env, locals)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.mark_all_non_mono(condition, locals)
                    && self.visit_expr(then_branch, pos, env, locals)
                    && self.visit_expr(else_branch, pos, env, locals)
            }
            ExprKind::Quantifier {
                kind,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.visit_quantifier(*kind, bounds, body, pos, env, locals),
            _ => {
                if let Some((left, op, right)) = as_binary(expr, env) {
                    return self.visit_binary(left, op, right, pos, env, locals);
                }
                self.mark_all_non_mono(expr, locals)
            }
        }
    }

    fn visit_binary<'src>(
        &mut self,
        left: &Expr<'src>,
        op: OperatorKind,
        right: &Expr<'src>,
        pos: bool,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &mut HashSet<&'src str>,
    ) -> bool {
        match op {
            OperatorKind::And | OperatorKind::Or => {
                self.visit_expr(left, pos, env, locals) && self.visit_expr(right, pos, env, locals)
            }
            OperatorKind::Implies => {
                self.visit_expr(left, !pos, env, locals) && self.visit_expr(right, pos, env, locals)
            }
            OperatorKind::In | OperatorKind::SubsetEqual if pos => {
                if matches!(&strip_group(right).kind, ExprKind::StateRead { name, .. } if !locals.contains(name))
                {
                    return self.mark_all_non_mono(left, locals);
                }
                self.mark_all_non_mono(left, locals) && self.mark_all_non_mono(right, locals)
            }
            OperatorKind::NotIn if !pos => {
                if matches!(&strip_group(right).kind, ExprKind::StateRead { name, .. } if !locals.contains(name))
                {
                    return self.mark_all_non_mono(left, locals);
                }
                self.mark_all_non_mono(left, locals) && self.mark_all_non_mono(right, locals)
            }
            _ => self.mark_all_non_mono(left, locals) && self.mark_all_non_mono(right, locals),
        }
    }

    fn visit_quantifier<'src>(
        &mut self,
        kind: QuantifierKind,
        bounds: &[Bound<'src>],
        body: &Expr<'src>,
        pos: bool,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &HashSet<&'src str>,
    ) -> bool {
        let dom_monotone =
            (kind == QuantifierKind::Exists && pos) || (kind == QuantifierKind::ForAll && !pos);
        for b in bounds {
            let dom = strip_group(&b.domain);
            if dom_monotone
                && matches!(&dom.kind, ExprKind::StateRead { name, .. } if !locals.contains(name))
            {
                continue;
            }
            if !self.mark_all_non_mono(dom, locals) {
                return false;
            }
        }
        let mut inner = locals.clone();
        for b in bounds {
            insert_binder_names(&b.binder, &mut inner);
        }
        self.visit_expr(body, pos, env, &mut inner)
    }
}

#[derive(Default)]
struct FuncIndexAnalysis {
    indexed_mask: u64,
    unindexed_mask: u64,
}

impl FuncIndexAnalysis {
    fn visit_expr<'src>(
        &mut self,
        expr: &Expr<'src>,
        var: &str,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &mut HashSet<&'src str>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::Identifier(_)
            | ExprKind::At => true,
            ExprKind::StateRead { name, slot } => {
                if !locals.contains(name) {
                    if *slot >= 64 {
                        return false;
                    }
                    self.unindexed_mask |= 1_u64 << *slot;
                }
                true
            }
            ExprKind::GlobalRead { name, .. } => {
                locals.contains(name) || env.constant(name).is_some() || env.is_pure_builtin(name)
            }
            ExprKind::Call { name, arguments } => {
                !locals.contains(name.text)
                    && env.is_pure_builtin(name.text)
                    && arguments
                        .iter()
                        .all(|a| self.visit_expr(a, var, env, locals))
            }
            ExprKind::GlobalCall {
                name, arguments, ..
            } => {
                !locals.contains(name.text)
                    && env.is_pure_builtin(name.text)
                    && arguments
                        .iter()
                        .all(|a| self.visit_expr(a, var, env, locals))
            }
            ExprKind::Index { target, arguments } => {
                if let [arg] = arguments.as_slice()
                    && let ExprKind::StateRead { name, slot } = &strip_group(target).kind
                    && !locals.contains(name)
                    && matches!(&strip_group(arg).kind, ExprKind::Identifier(n) if *n == var)
                {
                    if *slot >= 64 {
                        return false;
                    }
                    self.indexed_mask |= 1_u64 << *slot;
                    return true;
                }
                self.visit_expr(target, var, env, locals)
                    && arguments
                        .iter()
                        .all(|a| self.visit_expr(a, var, env, locals))
            }
            ExprKind::Group(inner)
            | ExprKind::Field { target: inner, .. }
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. } => self.visit_expr(inner, var, env, locals),
            _ => self.visit_compound_expr(expr, var, env, locals),
        }
    }

    fn visit_compound_expr<'src>(
        &mut self,
        expr: &Expr<'src>,
        var: &str,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &mut HashSet<&'src str>,
    ) -> bool {
        match &expr.kind {
            ExprKind::Binary { left, right, .. }
            | ExprKind::FunctionSet {
                domain: left,
                range: right,
            } => {
                self.visit_expr(left, var, env, locals) && self.visit_expr(right, var, env, locals)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                items.iter().all(|e| self.visit_expr(e, var, env, locals))
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.visit_expr(&f.value, var, env, locals)),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.visit_expr(condition, var, env, locals)
                    && self.visit_expr(then_branch, var, env, locals)
                    && self.visit_expr(else_branch, var, env, locals)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|it| self.visit_expr(&it.operand, var, env, locals)),
            ExprKind::Quantifier {
                bindings: QuantifierBindings::Bounded(bounds),
                body,
                ..
            }
            | ExprKind::Function { bounds, body } => {
                self.visit_bounds(bounds, body, var, env, locals)
            }
            ExprKind::SetMap { element, bounds } => {
                self.visit_bounds(bounds, element, var, env, locals)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.visit_bounds(std::slice::from_ref(bound), predicate, var, env, locals)
            }
            _ => false,
        }
    }

    fn visit_bounds<'src>(
        &mut self,
        bounds: &[Bound<'src>],
        body: &Expr<'src>,
        var: &str,
        env: &diodor_eval::Environment<'_, '_>,
        locals: &mut HashSet<&'src str>,
    ) -> bool {
        for b in bounds {
            if !self.visit_expr(&b.domain, var, env, locals) {
                return false;
            }
        }
        let mut inner = locals.clone();
        for b in bounds {
            if binder_contains(&b.binder, var) {
                return false;
            }
            insert_binder_names(&b.binder, &mut inner);
        }
        self.visit_expr(body, var, env, &mut inner)
    }
}

fn binder_contains(binder: &Binder<'_>, var: &str) -> bool {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => names.iter().any(|n| n.text == var),
    }
}

fn insert_binder_names<'src>(binder: &Binder<'src>, locals: &mut HashSet<&'src str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for n in names {
                locals.insert(n.text);
            }
        }
    }
}
