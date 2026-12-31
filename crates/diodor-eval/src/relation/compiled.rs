//! Precompiled ordered `Next` action table for fast successor generation.
//!
//! Unrolls top-level disjunctions (`\/`) and constant-domain bounded
//! existentials (`\E`) once at startup into an ordered flat list of concrete
//! action instances with pre-built lexical scopes, pre-resolved action labels,
//! and optional pure leading guards with shared-guard group skipping.

mod analysis;
mod direct;
mod exists;
mod exists_or;
mod flatten;
mod guards;
#[cfg(test)]
mod tests;

use diodor_syntax::{Expr, ExprKind, OperatorKind, Span};
use diodor_values::Native;

use crate::Environment;
use crate::environment::{Scope, Target};

use super::compiled_fast::{CompiledGuard, FastRhs};
use super::direct_cache::{DirectCacheSpec, analyze_direct_cache};
use super::solve::Goal;
use super::{Action, Invocation};

pub(crate) use analysis::expr_avoids_names;
pub(super) use analysis::expr_is_constant;
pub(crate) use direct::{DirectCtx, Kept, compile_direct};

use analysis::mark_unchanged;
use flatten::NextCompiler;
use guards::{
    build_slot_guard_index, compute_first_guard_exclusion_masks, compute_forall_prefix_masks,
    compute_same_guard_masks, compute_skip_on_false,
};

const MAX_COMPILED_ACTIONS: usize = 512;

static NEXT_COMPILED_NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// 512-bit action mask covering all `MAX_COMPILED_ACTIONS` entries.
#[derive(Clone, Copy, Default)]
pub(super) struct ActionMask([u128; 4]);

impl ActionMask {
    #[inline]
    pub(super) const fn low_u64(self) -> u64 {
        let b = self.0[0].to_le_bytes();
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    #[inline]
    pub(super) const fn from_low_u64(bits: u64) -> Self {
        let b = bits.to_le_bytes();
        let word = u128::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], 0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        Self([word, 0, 0, 0])
    }

    #[inline]
    pub(super) const fn set(&mut self, idx: usize) {
        let word = idx / 128;
        if word < 4 {
            self.0[word] |= 1_u128 << (idx % 128);
        }
    }

    #[inline]
    pub(super) const fn contains(self, idx: usize) -> bool {
        let word = idx / 128;
        if word < 4 {
            (self.0[word] & (1_u128 << (idx % 128))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub(super) const fn contains_range(self, start: usize, end: usize) -> bool {
        if start >= end || end > MAX_COMPILED_ACTIONS {
            return false;
        }
        let mut word = start / 128;
        let last_word = (end - 1) / 128;
        while word <= last_word {
            let word_start = word * 128;
            let lo = start.saturating_sub(word_start);
            let hi = if end < word_start + 128 {
                end - word_start
            } else {
                128
            };
            let count = hi - lo;
            let bits = if count == 128 {
                u128::MAX
            } else {
                ((1_u128 << count) - 1) << lo
            };
            if (self.0[word] & bits) != bits {
                return false;
            }
            word += 1;
        }
        true
    }

    #[inline]
    pub(super) const fn is_empty(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    #[inline]
    pub(super) const fn or_assign(&mut self, other: Self) {
        self.0[0] |= other.0[0];
        self.0[1] |= other.0[1];
        self.0[2] |= other.0[2];
        self.0[3] |= other.0[3];
    }

    #[inline]
    pub(super) const fn or(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    #[inline]
    pub(super) const fn and(self, other: Self) -> Self {
        Self([
            self.0[0] & other.0[0],
            self.0[1] & other.0[1],
            self.0[2] & other.0[2],
            self.0[3] & other.0[3],
        ])
    }

    /// Return the smallest index `j` in `idx..limit` with `!self.contains(j)`,
    /// or `limit` if every index in `idx..limit` is set.
    #[inline]
    pub(super) fn next_active(self, idx: usize, limit: usize) -> usize {
        if idx >= limit {
            return limit;
        }
        let mut word = idx / 128;
        let mut bit = idx % 128;
        while word < 4 {
            let word_start = word * 128;
            if word_start >= limit {
                return limit;
            }
            let active = (!self.0[word]) & (u128::MAX << bit);
            if active != 0 {
                let next = word_start + usize::try_from(active.trailing_zeros()).unwrap_or(128);
                return next.min(limit);
            }
            word += 1;
            bit = 0;
        }
        limit.min(MAX_COMPILED_ACTIONS)
    }
}

/// Precomputed guard outcome bitmasks for a single state slot value.
#[derive(Clone, Copy, Default)]
pub(super) struct SlotGuardMasks {
    pub(super) lead_false: ActionMask,
    pub(super) lead_true: ActionMask,
    pub(super) body_false: ActionMask,
    pub(super) body_true: ActionMask,
}

impl SlotGuardMasks {
    #[inline]
    pub(super) const fn or_assign(&mut self, other: &Self) {
        self.lead_false.or_assign(other.lead_false);
        self.lead_true.or_assign(other.lead_true);
        self.body_false.or_assign(other.body_false);
        self.body_true.or_assign(other.body_true);
    }
}

/// Precomputed direct scalar-equality dispatch table for a single state slot or map entry.
pub(super) enum ScalarEqTable {
    Bool(Box<[SlotGuardMasks; 2]>),
    Int {
        vals: Box<[i32]>,
        masks: Box<[SlotGuardMasks]>,
        default: Box<SlotGuardMasks>,
    },
    String {
        vals: Box<[diodor_values::Value]>,
        masks: Box<[SlotGuardMasks]>,
        default: Box<SlotGuardMasks>,
    },
    Model {
        model_type: Option<diodor_values::ModelType>,
        vals: Box<[diodor_values::Value]>,
        masks: Box<[SlotGuardMasks]>,
        default: Box<SlotGuardMasks>,
    },
}

impl ScalarEqTable {
    #[inline]
    pub(super) fn lookup(&self, val: &diodor_values::Value) -> Option<&SlotGuardMasks> {
        match self {
            Self::Bool(masks) => Some(&masks[usize::from(val.as_bool()?)]),
            Self::Int {
                vals,
                masks,
                default,
            } => {
                let n = val.as_int()?;
                for (i, &v) in vals.iter().enumerate() {
                    if v == n {
                        return Some(&masks[i]);
                    }
                }
                Some(default.as_ref())
            }
            Self::String {
                vals,
                masks,
                default,
            } => {
                let s = val.as_str()?;
                for (i, v) in vals.iter().enumerate() {
                    if val.ptr_eq(v) || v.as_str() == Some(s) {
                        return Some(&masks[i]);
                    }
                }
                Some(default.as_ref())
            }
            Self::Model {
                model_type,
                vals,
                masks,
                default,
            } => {
                if val.kind() != diodor_values::Kind::Model || val.model_type() != *model_type {
                    return None;
                }
                for (i, v) in vals.iter().enumerate() {
                    if val.ptr_eq(v) || val.same_representation(v) {
                        return Some(&masks[i]);
                    }
                }
                Some(default.as_ref())
            }
        }
    }
}

/// Precomputed dispatch entry for one constant key of a `SlotIndexEqConst` guard group.
pub(super) struct IndexKeyDispatch {
    pub(super) key: diodor_values::Value,
    pub(super) table: ScalarEqTable,
}

/// Precomputed dispatch entry for one constant `(k1, k2)` pair of nested sequence guards
/// (`slot[k1][k2] = <<>>` / `# <<>>` and `Head(slot[k1][k2]).field = const`).
pub(super) struct Index2SeqHeadDispatch {
    pub(super) k1: diodor_values::Value,
    pub(super) k2: diodor_values::Value,
    pub(super) empty_masks: SlotGuardMasks,
    pub(super) nonempty_masks: SlotGuardMasks,
    pub(super) field: Option<(diodor_values::Value, ScalarEqTable)>,
}

/// Precomputed dispatch entry for a 1D flat sequence slot
/// (`slot = <<>>` / `# <<>>`, `Len(slot) = 0` / `> 0`, and `Head(slot).field = const`).
pub(super) struct SeqHeadDispatch {
    pub(super) empty_masks: SlotGuardMasks,
    pub(super) nonempty_masks: SlotGuardMasks,
    pub(super) field: Option<(diodor_values::Value, ScalarEqTable)>,
}

/// Optional cache-free direct dispatch for pure equality guards on a single state slot.
pub(super) enum SlotFastDispatch {
    None,
    Scalar(Box<ScalarEqTable>),
    SeqHead(Box<SeqHeadDispatch>),
    IndexScalar(Box<[IndexKeyDispatch]>),
    Index2SeqHead(Box<[Index2SeqHeadDispatch]>),
}

impl SlotFastDispatch {
    #[inline]
    pub(super) const fn is_direct(&self) -> bool {
        match self {
            Self::Scalar(_) | Self::SeqHead(_) | Self::Index2SeqHead(_) => true,
            Self::IndexScalar(groups) => groups.len() <= 8,
            Self::None => false,
        }
    }

    #[inline]
    pub(super) fn eval(
        &self,
        val: &diodor_values::Value,
        native: Native<'_>,
        out: &mut SlotGuardMasks,
    ) -> bool {
        match self {
            Self::None => false,
            Self::Scalar(table) => {
                let Some(masks) = table.lookup(val) else {
                    return false;
                };
                out.or_assign(masks);
                true
            }
            Self::SeqHead(group) => eval_seq_head_dispatch(group, val, native, out),
            Self::IndexScalar(groups) => eval_index_scalar_dispatch(groups, val, native, out),
            Self::Index2SeqHead(groups) => eval_index2_seq_head_dispatch(groups, val, native, out),
        }
    }
}

#[inline]
fn eval_seq_head_dispatch(
    group: &SeqHeadDispatch,
    val: &diodor_values::Value,
    native: Native<'_>,
    out: &mut SlotGuardMasks,
) -> bool {
    let Some(items) = val.as_tuple() else {
        return false;
    };
    if let Some(head) = items.first() {
        let mut local = group.nonempty_masks;
        if let Some((field_val, table)) = &group.field {
            let mut hint = 0_u8;
            let Ok(fv) = native.field_at_hint(head, field_val, &mut hint) else {
                return false;
            };
            let Some(masks) = table.lookup(fv) else {
                return false;
            };
            local.or_assign(masks);
        }
        out.or_assign(&local);
    } else {
        out.or_assign(&group.empty_masks);
    }
    true
}

#[inline]
fn eval_index2_seq_head_dispatch(
    groups: &[Index2SeqHeadDispatch],
    val: &diodor_values::Value,
    native: Native<'_>,
    out: &mut SlotGuardMasks,
) -> bool {
    let mut local = SlotGuardMasks::default();
    let mut cached_k1: Option<(&diodor_values::Value, &diodor_values::Value)> = None;
    let mut hint = 0_u8;
    for group in groups {
        let mid = if let Some((prev_k1, prev_mid)) = cached_k1
            && prev_k1.same_representation(&group.k1)
        {
            prev_mid
        } else {
            let Ok(m) = native.apply(val, &group.k1) else {
                return false;
            };
            cached_k1 = Some((&group.k1, m));
            m
        };
        let Ok(seq) = native.apply(mid, &group.k2) else {
            return false;
        };
        let Some(items) = seq.as_tuple() else {
            return false;
        };
        if let Some(head) = items.first() {
            local.or_assign(&group.nonempty_masks);
            if let Some((field_val, table)) = &group.field {
                let Ok(fv) = native.field_at_hint(head, field_val, &mut hint) else {
                    return false;
                };
                let Some(masks) = table.lookup(fv) else {
                    return false;
                };
                local.or_assign(masks);
            }
        } else {
            local.or_assign(&group.empty_masks);
        }
    }
    out.or_assign(&local);
    true
}

#[inline]
fn eval_index_scalar_dispatch(
    groups: &[IndexKeyDispatch],
    val: &diodor_values::Value,
    native: Native<'_>,
    out: &mut SlotGuardMasks,
) -> bool {
    let mut local = SlotGuardMasks::default();
    if let Ok(entries) = val.entries()
        && entries.len() == groups.len()
    {
        let mut positional_ok = true;
        for ((k, elem), group) in entries.zip(groups.iter()) {
            if !k.same_representation(&group.key) {
                positional_ok = false;
                break;
            }
            let Some(masks) = group.table.lookup(elem) else {
                return false;
            };
            local.or_assign(masks);
        }
        if positional_ok {
            out.or_assign(&local);
            return true;
        }
        local = SlotGuardMasks::default();
    }
    for group in groups {
        let Ok(elem) = native.apply(val, &group.key) else {
            return false;
        };
        let Some(masks) = group.table.lookup(elem) else {
            return false;
        };
        local.or_assign(masks);
    }
    out.or_assign(&local);
    true
}

/// Actions whose leading pure fast guard or direct first body guard depends solely on `slot`.
pub(super) struct SlotGuardIndex {
    pub(super) slot: usize,
    /// `(action_idx, is_whole_guard)` pairs for `leading_guard` in ascending `action_idx` order.
    pub(super) entries: Box<[(usize, bool)]>,
    /// `(action_idx, is_whole_guard)` pairs for `CompiledBody::Direct` `fast_first_guard(ops)`.
    pub(super) body_entries: Box<[(usize, bool)]>,
    /// Precomputed direct dispatch table when all guards on this slot are pure scalar equalities.
    pub(super) fast_dispatch: SlotFastDispatch,
}

pub(crate) struct DirectLet<'ast, 'src> {
    pub(crate) definitions: &'ast [diodor_syntax::LocalDefinition<'src>],
    pub(crate) scope: Scope<'ast, 'src>,
    pub(crate) ops: Vec<DirectOp<'ast, 'src>>,
    pub(crate) reads_primed: bool,
}

pub(crate) struct DirectIf<'ast, 'src> {
    pub(crate) condition: CompiledGuard<'ast, 'src>,
    pub(crate) then_ops: Vec<DirectOp<'ast, 'src>>,
    pub(crate) else_ops: Vec<DirectOp<'ast, 'src>>,
    pub(crate) reads_primed: bool,
}

pub(crate) struct DirectCaseArm<'ast, 'src> {
    pub(crate) condition: CompiledGuard<'ast, 'src>,
    pub(crate) ops: Vec<DirectOp<'ast, 'src>>,
}

pub(crate) struct DirectCase<'ast, 'src> {
    pub(crate) span: Span,
    pub(crate) arms: Vec<DirectCaseArm<'ast, 'src>>,
    pub(crate) other: Option<Vec<DirectOp<'ast, 'src>>>,
}

pub(crate) struct DirectCall<'ast, 'src> {
    pub(crate) parameters: crate::environment::Parameters<'ast, 'src>,
    pub(crate) arguments: &'ast [Expr<'src>],
    pub(crate) ops: Vec<DirectOp<'ast, 'src>>,
}

/// One step of a deterministic straight-line compiled action.
pub(crate) enum DirectOp<'ast, 'src> {
    Guard(CompiledGuard<'ast, 'src>),
    /// Unprimed bounded `\E binder \in domain : predicate` whose witness is unused outside;
    /// succeeds when `k >= 1` elements satisfy `predicate`, emitting the action `k` times.
    ExistsCount {
        binder: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
    },
    /// Unprimed multi-bound `\E` or operator call expanding to countable `\E` witnesses;
    /// succeeds when `k >= 1` witnesses match and multiplies emission multiplicity by `k`.
    WitnessCount(&'ast Expr<'src>),
    /// Unprimed branching disjunction (`A \/ B \/ ...`) optionally guarded by `P => (...)`;
    /// when `guard` holds (or is `None`), counts `k` true branches, failing if `k == 0`
    /// and multiplying the emission multiplicity by `k` to preserve exact TLC multiplicity.
    OrCount {
        guard: Option<&'ast Expr<'src>>,
        branches: Box<[&'ast Expr<'src>]>,
    },
    Assign {
        slot: usize,
        rhs: &'ast Expr<'src>,
        fast: FastRhs,
        reads_primed: bool,
    },
    UnionSingleton {
        slot: usize,
        elem: &'ast Expr<'src>,
        fast: FastRhs,
        cache_id: u64,
    },
    Let(Box<DirectLet<'ast, 'src>>),
    If(Box<DirectIf<'ast, 'src>>),
    Case(Box<DirectCase<'ast, 'src>>),
    Call(Box<DirectCall<'ast, 'src>>),
}

/// Domain source for an un-unrolled direct existential loop.
pub(super) enum ExistsDomain<'ast, 'src> {
    /// Pre-materialized pure static elements in `Enumeration::Bindings` order.
    Static(std::sync::Arc<[diodor_values::Value]>),
    /// Dynamic domain expression evaluated per parent state via `SetCursor`.
    Dynamic { expr: &'ast Expr<'src>, span: Span },
    /// Multiple bounded variables evaluated via `ProductCursor`.
    Multi {
        bounds: &'ast [diodor_syntax::Bound<'src>],
        bound_names: Box<[&'src str]>,
    },
}

/// Un-unrolled single-binder existential whose body compiles to `DirectOp`s.
pub(super) struct ExistsDirect<'ast, 'src> {
    pub(super) domain: ExistsDomain<'ast, 'src>,
    pub(super) bound_name: &'src str,
    pub(super) ops: Vec<DirectOp<'ast, 'src>>,
    pub(super) fallback: Goal<'ast, 'src>,
    pub(super) global_body: bool,
    pub(super) has_repeat: bool,
    pub(super) vm_body: Option<crate::vm::VmExistsAction>,
    pub(super) vm_multi: Option<crate::vm::VmMultiAction>,
}

/// Execution plan for a compiled action after its optional `leading_guard`.
pub(super) enum CompiledBody<'ast, 'src> {
    /// Deterministic straight-line action: every state variable is either
    /// assigned once from an unprimed RHS or statically `UNCHANGED`.
    Direct {
        ops: Vec<DirectOp<'ast, 'src>>,
        fallback: Goal<'ast, 'src>,
        cache: Option<DirectCacheSpec>,
        vm: Option<Box<crate::vm::VmAction>>,
        has_exists_count: bool,
    },
    /// Tight loop over a single-binder `\E` domain running `DirectOp`s directly.
    ExistsDirect(Box<ExistsDirect<'ast, 'src>>),
    /// General goal executed via `Solver::search`.
    Solver(Goal<'ast, 'src>),
}

/// One precompiled leaf action instance in exact native BFS discovery order.
pub(super) struct CompiledAction<'ast, 'src> {
    pub(super) action: Action<'src>,
    pub(super) scope: Scope<'ast, 'src>,
    pub(super) depth: usize,
    /// Optional pure unprimed leading guard evaluated before entering `Solver`.
    pub(super) leading_guard: Option<CompiledGuard<'ast, 'src>>,
    /// Compiled VM bytecode for `leading_guard` when `leading_guard.kind.contains_expr()`.
    pub(super) leading_guard_vm: Option<crate::vm::VmProgram>,
    /// Per-worker memoization spec when `leading_guard` is a pure non-fast AST expr.
    pub(super) leading_guard_cache: Option<DirectCacheSpec>,
    /// Dense table index for a single-slot pure `leading_guard` memoized by packed dict ID.
    pub(super) dense_guard_idx: Option<usize>,
    /// Maximal pure unprimed prefix guard for `CompiledBody::Solver` rejection.
    pub(super) solver_prefix_vm: Option<crate::vm::VmProgram>,
    /// Compiled multi-candidate VM program for `Solver` goals of shape `LET* prefix /\ \E ...`.
    pub(super) solver_multi_vm: Option<crate::vm::VmMultiAction>,
    /// Index to jump to when `leading_guard` evaluates to `FALSE` (skips the
    /// entire consecutive group sharing the same scope-independent or identical fast guard).
    pub(super) skip_on_false: usize,
    /// Whether `skip_on_false` relies on identical compiled fast `GuardKind` rather than
    /// a scope-independent AST pointer (so skipping is only valid when `eval_fast_guard` succeeds).
    pub(super) skip_fast_only: bool,
    /// Bitmask of all actions (even non-consecutive) sharing an identical pure fast
    /// `leading_guard` or identical scope-independent AST `leading_guard`.
    pub(super) same_guard_mask: ActionMask,
    /// Whether `same_guard_mask` relies on identical compiled fast `GuardKind` rather than
    /// a scope-independent AST pointer.
    pub(super) same_guard_fast_only: bool,
    /// Bitmask of later actions whose leading guard is a `\A` over a constant superset
    /// domain sharing this action's exact prefix in `Bindings` order (so `FALSE` here
    /// short-circuits them to `FALSE` with zero extra evaluation or error changes).
    pub(super) false_implies_mask: ActionMask,
    /// Bitmask of later actions with an equivalent `leading_guard` whose `fast_first_guard`
    /// tests the same scalar location against a distinct value of the same scalar kind
    /// (`String`/`Int`/`Bool`), so `Some(true)` here provably implies `Some(false)` there.
    pub(super) first_guard_true_skip_mask: ActionMask,
    /// Remaining execution body when `leading_guard` is `None` or `TRUE`.
    pub(super) body: CompiledBody<'ast, 'src>,
    /// State slots marked `UNCHANGED` outside an unrolled/peeled `\E` or `\/`.
    pub(super) outer_unchanged: Box<[usize]>,
    /// Whether TLC gives some of these a value after the body.
    pub(super) unchanged_later: bool,
}

/// Precompiled flat action table for a `Next` relation.
pub struct CompiledNext<'ast, 'src> {
    pub(super) compile_id: u64,
    pub(super) span: Span,
    pub(super) actions: Vec<CompiledAction<'ast, 'src>>,
    pub(super) groups: Vec<super::direct_cache::ActionGroupSpec>,
    pub(super) guard_index: Box<[SlotGuardIndex]>,
    pub(super) all_guards_direct: bool,
    pub(super) has_any_vm: bool,
    pub(super) dense_guard_count: usize,
    pub(super) no_leading_guard_mask: ActionMask,
}

impl CompiledNext<'_, '_> {
    /// Returns a unique AST identity token if this compiled relation contains a
    /// single uncaptured deterministic `Direct` action.
    #[must_use]
    pub fn single_direct_identity(&self) -> Option<usize> {
        if self.actions.len() != 1 || !self.actions[0].scope.is_empty() {
            return None;
        }
        direct_body_identity(&self.actions[0].body)
    }

    /// Returns the unique action ordinal of an uncaptured deterministic
    /// `Direct` action matching `identity`, if any.
    #[must_use]
    pub fn find_direct_ordinal_by_identity(&self, identity: usize) -> Option<usize> {
        let mut found = None;
        for entry in &self.actions {
            if entry.scope.is_empty() && direct_body_identity(&entry.body) == Some(identity) {
                if found.is_some() {
                    return None;
                }
                found = Some(entry.action.ordinal);
            }
        }
        found
    }

    /// If `target` consists of a single compiled action whose body, leading
    /// guard, `outer_unchanged` set, and captured value bindings match a unique
    /// entry in `self`, returns that entry's `(ordinal, span)`.
    #[must_use]
    pub fn find_matching_single_ordinal(
        &self,
        target: &Self,
        native: Native<'_>,
    ) -> Option<(usize, Span)> {
        let [t] = target.actions.as_slice() else {
            return None;
        };
        let t_body = action_body_identity(&t.body)?;
        let mut found: Option<(usize, Span)> = None;
        for entry in &self.actions {
            if action_body_identity(&entry.body) == Some(t_body)
                && leading_guards_match(entry.leading_guard.as_ref(), t.leading_guard.as_ref())
                && entry.outer_unchanged == t.outer_unchanged
                && entry.scope.same_value_bindings(&t.scope, native)
            {
                if found.is_some() {
                    return None;
                }
                found = Some((entry.action.ordinal, entry.action.span));
            }
        }
        let (ord, span) = found?;
        let unique_ord = self
            .actions
            .iter()
            .filter(|entry| entry.action.ordinal == ord)
            .count()
            == 1;
        unique_ord.then_some((ord, span))
    }
}

fn leading_guards_match(
    a: Option<&CompiledGuard<'_, '_>>,
    b: Option<&CompiledGuard<'_, '_>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(ga), Some(gb)) => std::ptr::eq(ga.expr, gb.expr),
        _ => false,
    }
}

fn action_body_identity(body: &CompiledBody<'_, '_>) -> Option<(u8, usize, usize)> {
    let goal = match body {
        CompiledBody::Direct { fallback, .. } | CompiledBody::Solver(fallback) => fallback,
        CompiledBody::ExistsDirect(ed) => &ed.fallback,
    };
    match goal {
        Goal::Expression(expr) => Some((0, std::ptr::from_ref(*expr).addr(), 0)),
        Goal::Junction(items, _) => Some((
            1,
            std::ptr::from_ref(*items).cast::<()>().addr(),
            items.len(),
        )),
        _ => None,
    }
}

fn direct_body_identity(body: &CompiledBody<'_, '_>) -> Option<usize> {
    let CompiledBody::Direct { fallback, .. } = body else {
        return None;
    };
    match fallback {
        Goal::Expression(expr) => Some(std::ptr::from_ref(*expr).addr()),
        Goal::Junction(items, _) => Some(std::ptr::from_ref(*items).cast::<()>().addr()),
        _ => None,
    }
}

impl std::fmt::Debug for CompiledNext<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledNext")
            .field("actions", &self.actions.len())
            .finish()
    }
}

impl<'ast, 'src> CompiledNext<'ast, 'src> {
    /// Iterate the pre-resolved [`Action`] metadata of all compiled entries.
    pub fn actions(&self) -> impl Iterator<Item = Action<'src>> + '_ {
        self.actions.iter().map(|entry| entry.action)
    }

    /// Whether this compiled table consists of a single deterministic
    /// straight-line `Direct` action.
    #[must_use]
    pub fn is_single_direct(&self) -> bool {
        self.actions.len() == 1
            && matches!(
                self.actions[0].body,
                CompiledBody::Direct {
                    has_exists_count: false,
                    ..
                }
            )
    }

    #[cfg(test)]
    pub(crate) fn vm_multi_codes(&self) -> Vec<&[crate::vm::ir::Instr]> {
        self.actions
            .iter()
            .filter_map(|a| match &a.body {
                CompiledBody::ExistsDirect(ed) => {
                    ed.vm_multi.as_ref().map(|m| m.program.code.as_ref())
                }
                _ => None,
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn find_direct_vm(&self, name: &str) -> Option<&crate::vm::VmAction> {
        self.actions.iter().find_map(|entry| {
            if entry.action.name == name
                && let CompiledBody::Direct { vm: Some(vm), .. } = &entry.body
            {
                Some(vm.as_ref())
            } else {
                None
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn first_solver_multi_vm(&self) -> Option<&crate::vm::VmMultiAction> {
        self.actions.iter().find_map(|entry| {
            entry.solver_multi_vm.as_ref().or(match &entry.body {
                CompiledBody::ExistsDirect(ed) => ed.vm_multi.as_ref(),
                _ => None,
            })
        })
    }

    /// Whether `subscript` is a pure tuple/alias covering every declared state
    /// variable so `<<A>>_subscript` changes iff any state variable changes.
    #[must_use]
    pub fn subscript_covers_all_vars(
        subscript: &Expr<'_>,
        environment: &Environment<'_, '_>,
    ) -> bool {
        let var_count = environment.variables.len();
        if var_count == 0 {
            return false;
        }
        let assigned = vec![false; var_count];
        let mut seen = vec![false; var_count];
        let empty_scope = Scope::default();
        mark_unchanged(
            subscript,
            environment,
            &empty_scope,
            &assigned,
            &mut seen,
            0,
        ) && seen.into_iter().all(|v| v)
    }

    /// Attempt to precompile `invocation` into a flat action table.
    ///
    /// Returns `None` when `Next` uses dynamic existential domains, runtime
    /// effects during domain evaluation, unsupported top-level forms, or
    /// exceeds the compiled action cap, in which case callers fall back to the
    /// general `Relation::next` interpreter.
    #[must_use]
    pub fn compile(
        invocation: Invocation<'_, 'ast, 'src>,
        environment: &Environment<'ast, 'src>,
        native: Native<'_>,
    ) -> Option<Self> {
        let (root_action, prepared) = invocation.prepare(environment);
        let (expr, scope) = prepared.ok()?;
        Self::compile_prepared(root_action, expr, &scope, environment, native)
    }

    /// Precompile an expression evaluated inside an existing lexical `scope`
    /// (for example a quantified fairness action such as `\A p \in Proc : WF_v(A(p))`).
    #[must_use]
    pub fn compile_in_scope(
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        environment: &Environment<'ast, 'src>,
        native: Native<'_>,
    ) -> Option<Self> {
        let root_action = Action {
            name: "Action",
            enclosing: "Action",
            span: expr.span,
            ordinal: 0,
        };
        Self::compile_prepared(root_action, expr, scope, environment, native)
    }

    fn compile_prepared(
        root_action: Action<'src>,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        environment: &Environment<'ast, 'src>,
        native: Native<'_>,
    ) -> Option<Self> {
        let mut compiler = NextCompiler {
            environment,
            native,
            actions: Vec::new(),
            guard_independent: Vec::new(),
            next_ordinal: 0,
            outer_unchanged: Kept::none(environment.variables.len()),
        };
        if !compiler.flatten(expr, scope, root_action.name, root_action.enclosing, 0, 0)
            || compiler.actions.is_empty()
        {
            return None;
        }
        // Compute shared-guard skip ranges for consecutive actions that share
        // the exact same scope-independent leading guard or identical pure fast GuardKind.
        compute_skip_on_false(&mut compiler.actions, &compiler.guard_independent);
        compute_same_guard_masks(&mut compiler.actions, &compiler.guard_independent);
        compute_forall_prefix_masks(&mut compiler.actions, environment, native);
        compute_first_guard_exclusion_masks(&mut compiler.actions, native);
        let groups = super::direct_cache::analyze_action_groups(&compiler.actions, environment);
        let mut group_idx = 0;
        for (idx, action) in compiler.actions.iter_mut().enumerate() {
            while group_idx < groups.len() && idx >= groups[group_idx].end {
                group_idx += 1;
            }
            let in_group = group_idx < groups.len() && idx >= groups[group_idx].start;
            if !in_group && let CompiledBody::Direct { ops, cache, .. } = &mut action.body {
                *cache = analyze_direct_cache(ops, environment, &action.scope);
            }
        }
        let guard_index = build_slot_guard_index(&compiler.actions);
        let all_guards_direct =
            !guard_index.is_empty() && guard_index.iter().all(|g| g.fast_dispatch.is_direct());
        let mut no_leading_guard_mask = ActionMask::default();
        for (idx, action) in compiler
            .actions
            .iter()
            .enumerate()
            .take(MAX_COMPILED_ACTIONS)
        {
            if action.leading_guard.is_none() {
                no_leading_guard_mask.set(idx);
            }
        }
        let (dense_guard_count, has_any_vm) =
            assign_dense_guards_and_vm_flag(&mut compiler.actions);
        let compile_id = NEXT_COMPILED_NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(Self {
            compile_id,
            span: root_action.span,
            actions: compiler.actions,
            groups,
            guard_index,
            all_guards_direct,
            has_any_vm,
            dense_guard_count,
            no_leading_guard_mask,
        })
    }
}

fn assign_dense_guards_and_vm_flag(actions: &mut [CompiledAction<'_, '_>]) -> (usize, bool) {
    let mut dense_guard_count = 0_usize;
    let mut has_any_vm = false;
    for action in actions {
        if action
            .leading_guard_cache
            .as_ref()
            .is_some_and(|spec| spec.read_slots.len() == 1)
        {
            action.dense_guard_idx = Some(dense_guard_count);
            dense_guard_count += 1;
        }
        has_any_vm |= action.leading_guard_vm.is_some()
            || action.solver_prefix_vm.is_some()
            || action.solver_multi_vm.is_some()
            || match &action.body {
                CompiledBody::Direct { vm, .. } => vm.is_some(),
                CompiledBody::ExistsDirect(e) => e.vm_body.is_some() || e.vm_multi.is_some(),
                CompiledBody::Solver(_) => false,
            };
    }
    (dense_guard_count, has_any_vm)
}

fn collect_and_conjuncts<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => {
            for item in items {
                collect_and_conjuncts(&item.operand, out);
            }
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            collect_and_conjuncts(left, out);
            collect_and_conjuncts(right, out);
        }
        _ => out.push(expr),
    }
}

fn resolve_global_operator<'e, 'ast, 'src>(
    environment: &'e Environment<'ast, 'src>,
    op_name: &str,
    slot: Option<usize>,
) -> Option<&'e crate::OperatorClosure<'ast, 'src>> {
    if let Some(slot) = slot {
        environment.global_slot(op_name, slot)?.operator.as_ref()
    } else {
        environment.operator(op_name)
    }
}

fn nullary_global_body<'ast, 'src>(
    name: &str,
    slot: Option<usize>,
    environment: &Environment<'ast, 'src>,
) -> Option<&'ast Expr<'src>> {
    let closure = if let Some(slot) = slot {
        let binding = environment.global_slot(name, slot)?;
        if binding.constant.is_some() {
            return None;
        }
        binding.operator.as_ref()?
    } else {
        if environment.constant(name).is_some() {
            return None;
        }
        environment.operator(name)?
    };
    if !closure.scope.is_empty() {
        return None;
    }
    match closure.target {
        Target::Definition { parameters, body } if parameters.len() == 0 => Some(body),
        _ => None,
    }
}

pub(super) fn strip_groups<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}
