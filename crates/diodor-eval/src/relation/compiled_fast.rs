//! Fast specialized guards and RHS assignments for `CompiledNext`.
//!
//! Matches common unprimed guard and assignment shapes at compile time so
//! `Solver::generate_compiled` can evaluate them directly against compact
//! state slots without constructing a `Run` or cloning intermediate `Value`s.
//! Any runtime type, overflow, or domain mismatch returns `None` and falls
//! back to the general AST evaluator for 100% TLC parity.

use std::sync::atomic::{AtomicU64, Ordering};

use diodor_syntax::{
    Binder, ExceptSelector, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind,
};
use diodor_values::{Enumeration, FunctionLayout, Kind, Native, RecordLayout, Value};

const EXCEPT_CACHE_SIZE: usize = 65536;
const EXCEPT_CACHE_MASK: usize = EXCEPT_CACHE_SIZE - 1;
const UNION_CACHE_SIZE: usize = 8192;
const UNION_CACHE_MASK: usize = UNION_CACHE_SIZE - 1;
const WORKER_CONST_CACHE_SIZE: usize = 256;
const WORKER_CONST_CACHE_MASK: usize = WORKER_CONST_CACHE_SIZE - 1;

static NEXT_EXCEPT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_CONST_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_UNION_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct ExceptCacheEntry {
    cache_id: u64,
    val_tag: u64,
    base: Value,
    result: Value,
}

pub(crate) struct UnionCacheEntry {
    cache_id: u64,
    base: Value,
    result: Value,
}

pub(super) fn next_union_cache_id() -> u64 {
    NEXT_UNION_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
fn clone_worker_const_in(
    id: u64,
    val: &Value,
    caches: &crate::worker_caches::WorkerCaches,
) -> Value {
    let idx = usize::try_from(id).unwrap_or(0) & WORKER_CONST_CACHE_MASK;
    let mut table = caches.worker_const_cache.borrow_mut();
    if table.is_empty() {
        table.resize_with(WORKER_CONST_CACHE_SIZE, || None);
    }
    if let Some((cached_id, cached_val)) = &table[idx]
        && *cached_id == id
    {
        return cached_val.clone();
    }
    let unique = val.deep_clone_unique();
    let out = unique.clone();
    table[idx] = Some((id, unique));
    out
}

use super::compiled::strip_groups as strip_group;
use crate::environment::{Binding, BindingId, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Environment, Evaluator, ValueFrame};

#[derive(Clone, Copy)]
pub(crate) enum IntOperand {
    Slot(usize),
    Const(i32),
}

#[derive(Clone, Copy)]
pub(crate) enum IntCmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

pub(crate) enum IntExpr {
    Const(i32),
    Slot(usize),
    SlotLen(usize),
    SlotHeadField(Box<(usize, String)>),
    SlotIndexConst(Box<(usize, Value)>),
    Add(Box<(Self, Self)>),
    Sub(Box<(Self, Self)>),
}

#[derive(Clone, Copy)]
enum IntExprSlot {
    Const,
    One(usize),
    Multiple,
}

impl IntExpr {
    fn single_slot(&self) -> IntExprSlot {
        match self {
            Self::Const(_) => IntExprSlot::Const,
            Self::Slot(s) | Self::SlotLen(s) => IntExprSlot::One(*s),
            Self::SlotHeadField(inner) => IntExprSlot::One(inner.0),
            Self::SlotIndexConst(inner) => IntExprSlot::One(inner.0),
            Self::Add(inner) | Self::Sub(inner) => {
                match (inner.0.single_slot(), inner.1.single_slot()) {
                    (IntExprSlot::Const, b) => b,
                    (a, IntExprSlot::Const) => a,
                    (IntExprSlot::One(a), IntExprSlot::One(b)) if a == b => IntExprSlot::One(a),
                    _ => IntExprSlot::Multiple,
                }
            }
        }
    }
}

pub(crate) enum GuardKind {
    ConstBool(bool),
    SlotBool {
        slot: usize,
        expected: bool,
    },
    SlotEqConst {
        slot: usize,
        value: Value,
        negate: bool,
        const_on_left: bool,
    },
    SlotEqSlot {
        left: usize,
        right: usize,
        negate: bool,
    },
    SlotLenZero {
        slot: usize,
        negate: bool,
    },
    SlotHeadFieldEqConst(Box<(usize, String, Value, bool)>),
    SlotIndexEqConst(Box<(usize, Value, Value, bool)>),
    SlotIndex2EqConst(Box<(usize, Value, Value, Value, bool)>),
    SlotIndex2HeadFieldEqConst(Box<(usize, Value, Value, String, Value, bool)>),
    SlotContainsConst(Box<(usize, Value, bool)>),
    SlotFieldEqConst(Box<(usize, String, Value, bool)>),
    SlotFieldEqSlot(Box<(usize, String, usize, bool, bool)>),
    SlotIntCmp {
        left_slot: usize,
        right: IntOperand,
        op: IntCmpOp,
    },
    SlotIndexIntCmp(Box<(usize, Value, IntOperand, IntCmpOp)>),
    IntExprCmp(Box<(IntExpr, IntCmpOp, IntExpr)>),
    Not(Box<Self>),
    And(Box<[Self]>),
    Or(Box<[Self]>),
    Expr,
}

impl GuardKind {
    /// Whether evaluating this guard may fall back to the general AST evaluator.
    pub(crate) fn contains_expr(&self) -> bool {
        match self {
            Self::Expr => true,
            Self::Not(inner) => inner.contains_expr(),
            Self::And(items) | Self::Or(items) => items.iter().any(Self::contains_expr),
            _ => false,
        }
    }

    /// Returns `Some((slot, prefix))` when this guard (or its leftmost short-circuit
    /// conjunct inside `And`) is a pure fast guard whose outcome depends solely on
    /// state slot `slot`. When `prefix` evaluates to `Some(false)`, the whole guard
    /// is guaranteed to short-circuit to `false` with no errors or effects.
    pub(super) fn single_slot_prefix(&self) -> Option<(usize, &Self)> {
        if let Some(slot) = self.single_slot() {
            return Some((slot, self));
        }
        if let Self::And(items) = self {
            for item in items {
                if matches!(item, Self::ConstBool(true)) {
                    continue;
                }
                return item.single_slot_prefix();
            }
        }
        None
    }

    /// Returns `Some(slot)` when this guard is a pure fast guard whose outcome
    /// depends solely on state slot `slot` (no AST fallback, no other slots).
    pub(super) fn single_slot(&self) -> Option<usize> {
        match self {
            Self::SlotBool { slot, .. }
            | Self::SlotEqConst { slot, .. }
            | Self::SlotLenZero { slot, .. } => Some(*slot),
            Self::SlotHeadFieldEqConst(inner) | Self::SlotFieldEqConst(inner) => Some(inner.0),
            Self::SlotIndexEqConst(inner) => Some(inner.0),
            Self::SlotIndex2EqConst(inner) => Some(inner.0),
            Self::SlotIndex2HeadFieldEqConst(inner) => Some(inner.0),
            Self::SlotContainsConst(inner) => Some(inner.0),
            Self::SlotIntCmp {
                left_slot,
                right: IntOperand::Const(_),
                ..
            } => Some(*left_slot),
            Self::SlotIndexIntCmp(inner) if matches!(inner.2, IntOperand::Const(_)) => {
                Some(inner.0)
            }
            Self::IntExprCmp(inner) => match (inner.0.single_slot(), inner.2.single_slot()) {
                (IntExprSlot::Const, IntExprSlot::One(s))
                | (IntExprSlot::One(s), IntExprSlot::Const) => Some(s),
                (IntExprSlot::One(a), IntExprSlot::One(b)) if a == b => Some(a),
                _ => None,
            },
            Self::Not(inner) => inner.single_slot(),
            Self::And(items) | Self::Or(items) => {
                let mut found: Option<usize> = None;
                for item in items {
                    if matches!(item, Self::ConstBool(_)) {
                        continue;
                    }
                    let slot = item.single_slot()?;
                    if let Some(prev) = found {
                        if prev != slot {
                            return None;
                        }
                    } else {
                        found = Some(slot);
                    }
                }
                found
            }
            _ => None,
        }
    }

    /// Whether `self` and `other` are structurally identical pure fast guards
    /// (zero AST fallback), guaranteeing identical Boolean outcomes on any state.
    pub(super) fn same_fast_guard(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::ConstBool(a), Self::ConstBool(b)) => a == b,
            (
                Self::SlotBool {
                    slot: s1,
                    expected: e1,
                },
                Self::SlotBool {
                    slot: s2,
                    expected: e2,
                },
            ) => s1 == s2 && e1 == e2,
            (
                Self::SlotEqConst {
                    slot: s1,
                    value: v1,
                    negate: n1,
                    const_on_left: c1,
                },
                Self::SlotEqConst {
                    slot: s2,
                    value: v2,
                    negate: n2,
                    const_on_left: c2,
                },
            ) => s1 == s2 && n1 == n2 && c1 == c2 && v1.same_representation(v2),
            (
                Self::SlotEqSlot {
                    left: l1,
                    right: r1,
                    negate: n1,
                },
                Self::SlotEqSlot {
                    left: l2,
                    right: r2,
                    negate: n2,
                },
            ) => l1 == l2 && r1 == r2 && n1 == n2,
            (Self::Not(a), Self::Not(b)) => a.same_fast_guard(b),
            (Self::And(a), Self::And(b)) | (Self::Or(a), Self::Or(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.same_fast_guard(y))
            }
            _ => self.same_indexed_fast_guard(other),
        }
    }

    fn same_indexed_fast_guard(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::SlotLenZero {
                    slot: s1,
                    negate: n1,
                },
                Self::SlotLenZero {
                    slot: s2,
                    negate: n2,
                },
            ) => s1 == s2 && n1 == n2,
            (Self::SlotHeadFieldEqConst(a), Self::SlotHeadFieldEqConst(b))
            | (Self::SlotFieldEqConst(a), Self::SlotFieldEqConst(b)) => {
                a.0 == b.0 && a.1 == b.1 && a.3 == b.3 && a.2.same_representation(&b.2)
            }
            (Self::SlotIndexEqConst(a), Self::SlotIndexEqConst(b)) => {
                a.0 == b.0
                    && a.3 == b.3
                    && a.1.same_representation(&b.1)
                    && a.2.same_representation(&b.2)
            }
            (Self::SlotIndex2EqConst(a), Self::SlotIndex2EqConst(b)) => {
                a.0 == b.0
                    && a.4 == b.4
                    && a.1.same_representation(&b.1)
                    && a.2.same_representation(&b.2)
                    && a.3.same_representation(&b.3)
            }
            (Self::SlotIndex2HeadFieldEqConst(a), Self::SlotIndex2HeadFieldEqConst(b)) => {
                a.0 == b.0
                    && a.3 == b.3
                    && a.5 == b.5
                    && a.1.same_representation(&b.1)
                    && a.2.same_representation(&b.2)
                    && a.4.same_representation(&b.4)
            }
            (Self::SlotContainsConst(a), Self::SlotContainsConst(b)) => {
                a.0 == b.0 && a.2 == b.2 && a.1.same_representation(&b.1)
            }
            _ => false,
        }
    }
}

pub(crate) struct CompiledGuard<'ast, 'src> {
    pub(crate) expr: &'ast Expr<'src>,
    pub(crate) kind: GuardKind,
}

pub(crate) enum RecordFieldRef {
    Const(Value),
    Slot(usize),
}

pub(crate) struct SlotExceptConstSpec {
    slot: usize,
    key: Value,
    value: Value,
    cache_id: u64,
}

pub(crate) struct ConstSetFilterSpec {
    guards: Box<[GuardKind]>,
    subsets: Box<[Value]>,
    cache_id_base: u64,
}

pub(crate) struct SlotMapReplaceSpec {
    slot: usize,
    domain_keys: Box<[Value]>,
    layout: FunctionLayout,
    match_val: Value,
    replacement: Value,
    cache_id: u64,
}

pub(crate) enum FastRhs {
    Const(Value),
    ConstArc(Box<(u64, Value)>),
    Slot(usize),
    SlotNot(usize),
    SlotAddConst { slot: usize, delta: i32 },
    SlotIndexConst(Box<(usize, Value)>),
    SlotField(Box<(usize, String)>),
    SlotHeadField(Box<(usize, String)>),
    SlotHeadFieldAdd(Box<(usize, String, i32)>),
    SlotTail(usize),
    SlotAppend(Box<(usize, Self)>),
    SlotDiffConst(Box<(usize, Value)>),
    SlotExceptConst(Box<SlotExceptConstSpec>),
    SlotExceptAtAdd(Box<(usize, Value, i32, u64)>),
    SlotExceptExpr(Box<(usize, Value, Self, u64)>),
    SlotMapReplaceConst(Box<SlotMapReplaceSpec>),
    RecordRef(Box<(RecordLayout, Vec<RecordFieldRef>)>),
    Record(Box<(RecordLayout, Vec<Self>)>),
    ConstSetFilter(Box<ConstSetFilterSpec>),
    If(Box<(GuardKind, Self, Self)>),
    Expr,
}

pub(super) fn compile_guard<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> CompiledGuard<'ast, 'src> {
    let kind = match_guard_kind(strip_group(expr), environment, scope, native, 0);
    CompiledGuard { expr, kind }
}

fn match_guard_kind<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> GuardKind {
    if depth > 24 {
        return GuardKind::Expr;
    }
    if let Some((body, inner_scope)) = resolve_nullary_local(expr, scope)
        .or_else(|| resolve_operator_rhs(expr, environment, scope, native))
    {
        return match_guard_kind(
            strip_group(body),
            environment,
            &inner_scope,
            native,
            depth + 1,
        );
    }
    if let Some(slot) = state_slot(expr, environment, scope) {
        return GuardKind::SlotBool {
            slot,
            expected: true,
        };
    }
    if let Some(b) = eval_const_value(expr, environment, scope, native).and_then(|v| v.as_bool()) {
        return GuardKind::ConstBool(b);
    }
    if let Some((left, op, right)) = as_binary(expr, environment, scope) {
        let left = strip_group(left);
        let right = strip_group(right);
        if matches!(op, OperatorKind::Equal | OperatorKind::NotEqual) {
            return match_eq_guard(
                left,
                right,
                op == OperatorKind::NotEqual,
                environment,
                scope,
                native,
            );
        }
        if matches!(op, OperatorKind::In | OperatorKind::NotIn)
            && let Some(slot) = state_slot(right, environment, scope)
            && let Some(value) = eval_const_value(left, environment, scope, native)
        {
            return GuardKind::SlotContainsConst(Box::new((
                slot,
                value,
                op == OperatorKind::NotIn,
            )));
        }
        if matches!(op, OperatorKind::And | OperatorKind::Or) {
            return match_bool_binary_guard(left, op, right, environment, scope, native, depth);
        }
        if op == OperatorKind::Implies {
            return match_implies_guard(left, right, environment, scope, native, depth);
        }
        if let Some(cmp) = int_cmp_op(op) {
            return match_int_cmp_guard(left, right, cmp, environment, scope, native);
        }
    }
    match_prefix_or_junction_guard(expr, environment, scope, native, depth)
}

fn match_bool_binary_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    op: OperatorKind,
    right: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> GuardKind {
    let lk = match_guard_kind(left, environment, scope, native, depth + 1);
    let rk = match_guard_kind(right, environment, scope, native, depth + 1);
    match (op, lk, rk) {
        (OperatorKind::And, GuardKind::ConstBool(false), _) => GuardKind::ConstBool(false),
        (OperatorKind::Or, GuardKind::ConstBool(true), _) => GuardKind::ConstBool(true),
        (OperatorKind::And, GuardKind::ConstBool(true), other)
        | (OperatorKind::Or, GuardKind::ConstBool(false), other)
        | (OperatorKind::And, other, GuardKind::ConstBool(true))
        | (OperatorKind::Or, other, GuardKind::ConstBool(false)) => other,
        (_, GuardKind::Expr, _) => GuardKind::Expr,
        (OperatorKind::And, l, r) => GuardKind::And(Box::new([l, r])),
        (OperatorKind::Or, l, r) => GuardKind::Or(Box::new([l, r])),
        _ => GuardKind::Expr,
    }
}

fn match_implies_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> GuardKind {
    let lk = match_guard_kind(left, environment, scope, native, depth + 1);
    let rk = match_guard_kind(right, environment, scope, native, depth + 1);
    match (lk, rk) {
        (GuardKind::ConstBool(false), _) => GuardKind::ConstBool(true),
        (GuardKind::ConstBool(true), r) => r,
        (GuardKind::Expr, _) => GuardKind::Expr,
        (l, GuardKind::ConstBool(true)) => GuardKind::Or(Box::new([
            GuardKind::Not(Box::new(l)),
            GuardKind::ConstBool(true),
        ])),
        (l, r) => GuardKind::Or(Box::new([GuardKind::Not(Box::new(l)), r])),
    }
}

fn const_small_set_elems(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    native: Native<'_>,
    max_len: usize,
) -> Option<Vec<Value>> {
    let stripped = strip_group(expr);
    let dom = eval_const_value(stripped, environment, scope, native).or_else(|| {
        super::compiled::expr_is_constant(stripped, environment, scope)
            .then(|| eval_const_expr(stripped, environment, scope, native))
            .flatten()
    })?;
    if dom.kind() != Kind::Set {
        return None;
    }
    if let Some((lo, hi)) = dom.interval_bounds()
        && (hi == i32::MAX
            || (hi >= lo && i64::from(hi) - i64::from(lo) >= i64::try_from(max_len).ok()?))
    {
        return None;
    }
    let elems: Vec<Value> = native
        .enumerate(&dom, Enumeration::Bindings)
        .ok()?
        .take(max_len + 1)
        .collect();
    (elems.len() <= max_len).then_some(elems)
}

fn match_quantifier_guard<'ast, 'src>(
    kind: QuantifierKind,
    bindings: &'ast QuantifierBindings<'src>,
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> GuardKind {
    if depth > 12 {
        return GuardKind::Expr;
    }
    let QuantifierBindings::Bounded(bounded) = bindings else {
        return GuardKind::Expr;
    };
    if bounded.len() != 1 {
        return GuardKind::Expr;
    }
    let Binder::Names(names) = &bounded[0].binder else {
        return GuardKind::Expr;
    };
    if names.len() != 1 {
        return GuardKind::Expr;
    }
    let name = names[0];
    let Some(elems) = const_small_set_elems(&bounded[0].domain, environment, scope, native, 8)
    else {
        return GuardKind::Expr;
    };
    let short = kind == QuantifierKind::Exists;
    let mut guards = Vec::with_capacity(elems.len());
    for elem in elems {
        let inner_scope = scope.extend([(name.text, Binding::Value(elem))]);
        match match_guard_kind(
            strip_group(body),
            environment,
            &inner_scope,
            native,
            depth + 1,
        ) {
            GuardKind::ConstBool(b) if b == short && guards.is_empty() => {
                return GuardKind::ConstBool(short);
            }
            GuardKind::ConstBool(b) if b == short => {
                guards.push(GuardKind::ConstBool(short));
                break;
            }
            GuardKind::ConstBool(_) => {}
            GuardKind::Expr if guards.is_empty() => return GuardKind::Expr,
            GuardKind::Expr => {
                guards.push(GuardKind::Expr);
                break;
            }
            other => guards.push(other),
        }
    }
    match guards.len() {
        0 => GuardKind::ConstBool(!short),
        1 => guards.pop().unwrap_or(GuardKind::Expr),
        _ if kind == QuantifierKind::ForAll => GuardKind::And(guards.into_boxed_slice()),
        _ => GuardKind::Or(guards.into_boxed_slice()),
    }
}

fn match_prefix_or_junction_guard<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> GuardKind {
    match &expr.kind {
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Not => {
            match match_guard_kind(strip_group(operand), environment, scope, native, depth + 1) {
                GuardKind::ConstBool(b) => GuardKind::ConstBool(!b),
                GuardKind::SlotBool { slot, expected } => GuardKind::SlotBool {
                    slot,
                    expected: !expected,
                },
                GuardKind::Expr => GuardKind::Expr,
                other => GuardKind::Not(Box::new(other)),
            }
        }
        ExprKind::Junction {
            kind: kind @ (OperatorKind::And | OperatorKind::Or),
            items,
        } => {
            let short = *kind == OperatorKind::Or;
            let mut guards = Vec::with_capacity(items.len());
            for item in items {
                match match_guard_kind(
                    strip_group(&item.operand),
                    environment,
                    scope,
                    native,
                    depth + 1,
                ) {
                    GuardKind::ConstBool(b) if b == short && guards.is_empty() => {
                        return GuardKind::ConstBool(short);
                    }
                    GuardKind::ConstBool(b) if b == short => {
                        guards.push(GuardKind::ConstBool(short));
                        break;
                    }
                    GuardKind::ConstBool(_) => {}
                    GuardKind::Expr if guards.is_empty() => return GuardKind::Expr,
                    GuardKind::Expr => {
                        guards.push(GuardKind::Expr);
                        break;
                    }
                    other => guards.push(other),
                }
            }
            match guards.len() {
                0 => GuardKind::ConstBool(!short),
                1 => guards.pop().unwrap_or(GuardKind::Expr),
                _ if *kind == OperatorKind::And => GuardKind::And(guards.into_boxed_slice()),
                _ => GuardKind::Or(guards.into_boxed_slice()),
            }
        }
        ExprKind::Quantifier {
            kind,
            bindings,
            body,
        } => match_quantifier_guard(*kind, bindings, body, environment, scope, native, depth),
        _ => GuardKind::Expr,
    }
}

fn match_eq_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    negate: bool,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> GuardKind {
    if let (Some(l_slot), Some(r_slot)) = (
        state_slot(left, environment, scope),
        state_slot(right, environment, scope),
    ) {
        return GuardKind::SlotEqSlot {
            left: l_slot,
            right: r_slot,
            negate,
        };
    }
    if let Some(slot) = state_slot(left, environment, scope)
        && let Some(value) = eval_eq_const(right, environment, scope, native)
    {
        return GuardKind::SlotEqConst {
            slot,
            value,
            negate,
            const_on_left: false,
        };
    }
    if let Some(slot) = state_slot(right, environment, scope)
        && let Some(value) = eval_eq_const(left, environment, scope, native)
    {
        return GuardKind::SlotEqConst {
            slot,
            value,
            negate,
            const_on_left: true,
        };
    }
    if let Some(kind) = match_indexed_eq_guard(left, right, negate, environment, scope, native) {
        return kind;
    }
    if let Some(lv) = eval_scalar_const(left, environment, scope, native)
        && let Some(rv) = eval_scalar_const(right, environment, scope, native)
        && let Ok(eq) = native.eq(&lv, &rv)
    {
        return GuardKind::ConstBool(if negate { !eq } else { eq });
    }
    GuardKind::Expr
}

fn match_indexed_eq_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    negate: bool,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<GuardKind> {
    if let Some(slot) = match_slot_len(left, environment, scope)
        && eval_const_value(right, environment, scope, native).and_then(|v| v.as_int()) == Some(0)
    {
        return Some(GuardKind::SlotLenZero { slot, negate });
    }
    if let Some(slot) = match_slot_len(right, environment, scope)
        && eval_const_value(left, environment, scope, native).and_then(|v| v.as_int()) == Some(0)
    {
        return Some(GuardKind::SlotLenZero { slot, negate });
    }
    if let Some((slot, field)) = match_slot_head_field(left, environment, scope)
        && let Some(value) = eval_scalar_const(right, environment, scope, native)
    {
        return Some(GuardKind::SlotHeadFieldEqConst(Box::new((
            slot, field, value, negate,
        ))));
    }
    if let Some((slot, key)) = match_slot_index(left, environment, scope, native)
        && let Some(value) = eval_index_eq_const_val(right, environment, scope, native)
    {
        return Some(GuardKind::SlotIndexEqConst(Box::new((
            slot, key, value, negate,
        ))));
    }
    if let Some((slot, k1, k2)) = match_slot_index2(left, environment, scope, native)
        && let Some(value) = eval_index_eq_const_val(right, environment, scope, native)
    {
        return Some(GuardKind::SlotIndex2EqConst(Box::new((
            slot, k1, k2, value, negate,
        ))));
    }
    if let Some((slot, k1, k2, field)) =
        match_slot_index2_head_field(left, environment, scope, native)
        && let Some(value) = eval_scalar_const(right, environment, scope, native)
    {
        return Some(GuardKind::SlotIndex2HeadFieldEqConst(Box::new((
            slot, k1, k2, field, value, negate,
        ))));
    }
    match_slot_field_eq_guard(left, right, negate, environment, scope, native)
}

fn match_slot_field_eq_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    negate: bool,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<GuardKind> {
    if let Some((slot, field)) = match_slot_field(left, environment, scope) {
        if let Some(value) = eval_scalar_const(right, environment, scope, native) {
            return Some(GuardKind::SlotFieldEqConst(Box::new((
                slot, field, value, negate,
            ))));
        }
        if let Some(other) = state_slot(right, environment, scope) {
            return Some(GuardKind::SlotFieldEqSlot(Box::new((
                slot, field, other, negate, true,
            ))));
        }
    }
    if let Some((slot, field)) = match_slot_field(right, environment, scope)
        && let Some(other) = state_slot(left, environment, scope)
    {
        return Some(GuardKind::SlotFieldEqSlot(Box::new((
            slot, field, other, negate, false,
        ))));
    }
    None
}

fn match_int_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> Option<IntExpr> {
    if depth > 6 {
        return None;
    }
    let expr = strip_group(expr);
    if let Some((body, inner_scope)) = resolve_nullary_local(expr, scope) {
        return match_int_expr(body, environment, &inner_scope, native, depth + 1);
    }
    if let Some(slot) = state_slot(expr, environment, scope) {
        return Some(IntExpr::Slot(slot));
    }
    if let Some(n) = eval_const_value(expr, environment, scope, native).and_then(|v| v.as_int()) {
        return Some(IntExpr::Const(n));
    }
    if let Some(slot) = match_slot_len(expr, environment, scope) {
        return Some(IntExpr::SlotLen(slot));
    }
    if let Some((slot, field)) = match_slot_head_field(expr, environment, scope) {
        return Some(IntExpr::SlotHeadField(Box::new((slot, field))));
    }
    if let Some((slot, key)) = match_slot_index(expr, environment, scope, native) {
        return Some(IntExpr::SlotIndexConst(Box::new((slot, key))));
    }
    if let Some((l, op, r)) = as_binary(expr, environment, scope)
        && matches!(op, OperatorKind::Plus | OperatorKind::Minus)
    {
        let le = match_int_expr(l, environment, scope, native, depth + 1)?;
        let re = match_int_expr(r, environment, scope, native, depth + 1)?;
        return Some(if op == OperatorKind::Plus {
            IntExpr::Add(Box::new((le, re)))
        } else {
            IntExpr::Sub(Box::new((le, re)))
        });
    }
    None
}

fn match_int_cmp_guard<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    op: IntCmpOp,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> GuardKind {
    if let Some(slot) = match_slot_len(left, environment, scope)
        && eval_const_value(right, environment, scope, native).and_then(|v| v.as_int()) == Some(0)
    {
        match op {
            IntCmpOp::Gt => return GuardKind::SlotLenZero { slot, negate: true },
            IntCmpOp::Le => {
                return GuardKind::SlotLenZero {
                    slot,
                    negate: false,
                };
            }
            IntCmpOp::Lt | IntCmpOp::Ge => {}
        }
    }
    if let Some(slot) = match_slot_len(right, environment, scope)
        && eval_const_value(left, environment, scope, native).and_then(|v| v.as_int()) == Some(0)
    {
        match op {
            IntCmpOp::Lt => return GuardKind::SlotLenZero { slot, negate: true },
            IntCmpOp::Ge => {
                return GuardKind::SlotLenZero {
                    slot,
                    negate: false,
                };
            }
            IntCmpOp::Gt | IntCmpOp::Le => {}
        }
    }
    if let Some(rhs) = state_slot(right, environment, scope)
        .map(IntOperand::Slot)
        .or_else(|| {
            eval_const_value(right, environment, scope, native)
                .and_then(|v| v.as_int())
                .map(IntOperand::Const)
        })
    {
        if let Some(left_slot) = state_slot(left, environment, scope) {
            return GuardKind::SlotIntCmp {
                left_slot,
                right: rhs,
                op,
            };
        }
        if let Some((slot, key)) = match_slot_index(left, environment, scope, native) {
            return GuardKind::SlotIndexIntCmp(Box::new((slot, key, rhs, op)));
        }
    }
    if let (Some(le), Some(re)) = (
        match_int_expr(left, environment, scope, native, 0),
        match_int_expr(right, environment, scope, native, 0),
    ) {
        return GuardKind::IntExprCmp(Box::new((le, op, re)));
    }
    GuardKind::Expr
}

pub(super) fn compile_rhs<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> FastRhs {
    compile_rhs_depth(expr, environment, scope, native, 0)
}

fn compile_rhs_depth<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> FastRhs {
    if depth > 8 {
        return FastRhs::Expr;
    }
    let expr = strip_group(expr);
    if let Some((body, inner_scope)) = resolve_nullary_local(expr, scope)
        .or_else(|| resolve_operator_rhs(expr, environment, scope, native))
    {
        return compile_rhs_depth(body, environment, &inner_scope, native, depth + 1);
    }
    if let Some(slot) = state_slot(expr, environment, scope) {
        return FastRhs::Slot(slot);
    }
    if let Some(val) = eval_const_value(expr, environment, scope, native) {
        if val.is_arc_backed() {
            let id = NEXT_CONST_ID.fetch_add(1, Ordering::Relaxed);
            return FastRhs::ConstArc(Box::new((id, val)));
        }
        return FastRhs::Const(val);
    }
    if let Some((left, op, right)) = as_binary(expr, environment, scope) {
        if matches!(op, OperatorKind::Plus | OperatorKind::Minus)
            && let Some(val) = eval_const_value(strip_group(right), environment, scope, native)
            && let Some(n) = val.as_int()
            && let Some(delta) = if op == OperatorKind::Plus {
                Some(n)
            } else {
                n.checked_neg()
            }
        {
            if let Some(slot) = resolved_state_slot(strip_group(left), environment, scope) {
                return FastRhs::SlotAddConst { slot, delta };
            }
            if let Some((slot, field)) =
                match_slot_head_field(strip_group(left), environment, scope)
            {
                return FastRhs::SlotHeadFieldAdd(Box::new((slot, field, delta)));
            }
        }
        if op == OperatorKind::SetDifference
            && let Some(slot) = resolved_state_slot(strip_group(left), environment, scope)
            && let ExprKind::Set(items) = &strip_group(right).kind
            && let [item_expr] = items.as_slice()
            && let Some(val) = eval_const_value(strip_group(item_expr), environment, scope, native)
        {
            return FastRhs::SlotDiffConst(Box::new((slot, val)));
        }
    }
    compile_rhs_kind(expr, environment, scope, native, depth)
}

fn compile_rhs_kind<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> FastRhs {
    match &expr.kind {
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Not => {
            if let Some(slot) = state_slot(strip_group(operand), environment, scope) {
                return FastRhs::SlotNot(slot);
            }
        }
        ExprKind::Index { .. } => {
            if let Some((slot, key)) = match_slot_index(expr, environment, scope, native) {
                return FastRhs::SlotIndexConst(Box::new((slot, key)));
            }
        }
        ExprKind::Field { .. } => {
            if let Some((slot, field)) = match_slot_field(expr, environment, scope) {
                return FastRhs::SlotField(Box::new((slot, field)));
            }
            if let Some((slot, field)) = match_slot_head_field(expr, environment, scope) {
                return FastRhs::SlotHeadField(Box::new((slot, field)));
            }
        }
        ExprKind::GlobalCall { .. } | ExprKind::Call { .. } => {
            return compile_call_rhs(expr, environment, scope, native, depth);
        }
        ExprKind::Except { target, updates } if updates.len() == 1 => {
            return compile_except_rhs(target, &updates[0], environment, scope, native);
        }
        ExprKind::Record(fields) => {
            return compile_record_rhs(fields, environment, scope, native);
        }
        ExprKind::Function { bounds, body } => {
            return compile_slot_map_replace_rhs(bounds, body, environment, scope, native)
                .map_or(FastRhs::Expr, |spec| {
                    FastRhs::SlotMapReplaceConst(Box::new(spec))
                });
        }
        ExprKind::SetFilter { bound, predicate } => {
            return compile_const_set_filter(bound, predicate, environment, scope, native, depth)
                .map_or(FastRhs::Expr, |spec| {
                    FastRhs::ConstSetFilter(Box::new(spec))
                });
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            return compile_if_rhs(
                (condition, then_branch, else_branch),
                environment,
                scope,
                native,
                depth,
            );
        }
        _ => {}
    }
    FastRhs::Expr
}

fn compile_call_rhs<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> FastRhs {
    if let Some(slot) = match_slot_tail(expr, environment, scope) {
        return FastRhs::SlotTail(slot);
    }
    if let Some((slot, elem_expr)) = match_slot_append(expr, environment, scope) {
        let elem_rhs = compile_rhs_depth(elem_expr, environment, scope, native, depth + 1);
        if !matches!(elem_rhs, FastRhs::Expr) {
            return FastRhs::SlotAppend(Box::new((slot, elem_rhs)));
        }
    }
    FastRhs::Expr
}

fn compile_except_rhs<'ast, 'src>(
    target: &'ast Expr<'src>,
    update: &'ast diodor_syntax::ExceptUpdate<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> FastRhs {
    let Some(slot) = state_slot(strip_group(target), environment, scope) else {
        return FastRhs::Expr;
    };
    let [ExceptSelector::Index { arguments, .. }] = update.selectors.as_slice() else {
        return FastRhs::Expr;
    };
    if arguments.len() != 1 {
        return FastRhs::Expr;
    }
    let Some(key) = eval_const_value(strip_group(&arguments[0]), environment, scope, native) else {
        return FastRhs::Expr;
    };
    let val_expr = strip_group(&update.value);
    if let Some(value) = eval_const_value(val_expr, environment, scope, native) {
        return FastRhs::SlotExceptConst(Box::new(SlotExceptConstSpec {
            slot,
            key,
            value,
            cache_id: NEXT_EXCEPT_ID.fetch_add(1, Ordering::Relaxed),
        }));
    }
    if let Some((left, op, right)) = as_binary(val_expr, environment, scope)
        && matches!(op, OperatorKind::Plus | OperatorKind::Minus)
        && matches!(strip_group(left).kind, ExprKind::At)
        && let Some(n) = eval_const_value(strip_group(right), environment, scope, native)
            .and_then(|v| v.as_int())
        && let Some(delta) = if op == OperatorKind::Plus {
            Some(n)
        } else {
            n.checked_neg()
        }
    {
        return FastRhs::SlotExceptAtAdd(Box::new((
            slot,
            key,
            delta,
            NEXT_EXCEPT_ID.fetch_add(1, Ordering::Relaxed),
        )));
    }
    let rhs = compile_rhs(val_expr, environment, scope, native);
    if !matches!(rhs, FastRhs::Expr) {
        return FastRhs::SlotExceptExpr(Box::new((
            slot,
            key,
            rhs,
            NEXT_EXCEPT_ID.fetch_add(1, Ordering::Relaxed),
        )));
    }
    FastRhs::Expr
}

fn compile_record_rhs<'ast, 'src>(
    fields: &'ast [diodor_syntax::RecordField<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> FastRhs {
    let Ok(layout) = RecordLayout::new(fields.iter().map(|f| f.name.text)) else {
        return FastRhs::Expr;
    };
    let mut compiled = Vec::with_capacity(fields.len());
    let mut all_const = true;
    let mut all_refs = fields.len() <= 8;
    for field in fields {
        let rhs = compile_rhs(&field.value, environment, scope, native);
        if matches!(rhs, FastRhs::Expr) {
            return FastRhs::Expr;
        }
        if !matches!(rhs, FastRhs::Const(_) | FastRhs::ConstArc(_)) {
            all_const = false;
        }
        if !matches!(
            rhs,
            FastRhs::Const(_) | FastRhs::ConstArc(_) | FastRhs::Slot(_)
        ) {
            all_refs = false;
        }
        compiled.push(rhs);
    }
    if all_const {
        let values: Vec<Value> = compiled
            .into_iter()
            .filter_map(|rhs| match rhs {
                FastRhs::Const(v) => Some(v),
                FastRhs::ConstArc(inner) => Some(inner.1),
                _ => None,
            })
            .collect();
        let rec = Value::record_with_layout(&layout, values);
        let id = NEXT_CONST_ID.fetch_add(1, Ordering::Relaxed);
        return FastRhs::ConstArc(Box::new((id, rec)));
    }
    if all_refs {
        let refs = compiled
            .into_iter()
            .filter_map(|rhs| match rhs {
                FastRhs::Const(v) => Some(RecordFieldRef::Const(v)),
                FastRhs::ConstArc(inner) => Some(RecordFieldRef::Const(inner.1)),
                FastRhs::Slot(s) => Some(RecordFieldRef::Slot(s)),
                _ => None,
            })
            .collect();
        return FastRhs::RecordRef(Box::new((layout, refs)));
    }
    FastRhs::Record(Box::new((layout, compiled)))
}

fn compile_slot_map_replace_rhs<'ast, 'src>(
    bounds: &'ast [diodor_syntax::Bound<'src>],
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<SlotMapReplaceSpec> {
    let [bound] = bounds else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [var] = names.as_slice() else {
        return None;
    };
    let domain_keys = const_small_set_elems(&bound.domain, environment, scope, native, 32)?;
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let (left, OperatorKind::Equal, right) = as_binary(strip_group(condition), environment, scope)?
    else {
        return None;
    };
    let match_slot_var_index = |e: &Expr<'_>| {
        let ExprKind::Index { target, arguments } = &strip_group(e).kind else {
            return None;
        };
        let [arg] = arguments.as_slice() else {
            return None;
        };
        if !matches!(&strip_group(arg).kind, ExprKind::Identifier(n) if *n == var.text) {
            return None;
        }
        let slot = state_slot(strip_group(target), environment, scope)?;
        (environment.variables.slot(var.text) != Some(slot)).then_some(slot)
    };
    let (slot, match_expr) = if let Some(s) = match_slot_var_index(left) {
        (s, right)
    } else {
        (match_slot_var_index(right)?, left)
    };
    if match_slot_var_index(else_branch) != Some(slot) {
        return None;
    }
    let match_val = eval_const_value(strip_group(match_expr), environment, scope, native)?;
    let replacement = eval_const_value(strip_group(then_branch), environment, scope, native)?;
    let layout = FunctionLayout::new(domain_keys.clone()).ok()?;
    Some(SlotMapReplaceSpec {
        slot,
        domain_keys: domain_keys.into_boxed_slice(),
        layout,
        match_val,
        replacement,
        cache_id: NEXT_EXCEPT_ID.fetch_add(1, Ordering::Relaxed),
    })
}

fn compile_if_rhs<'ast, 'src>(
    (condition, then_branch, else_branch): (&'ast Expr<'src>, &'ast Expr<'src>, &'ast Expr<'src>),
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> FastRhs {
    let cond = match_guard_kind(
        strip_group(condition),
        environment,
        scope,
        native,
        depth + 1,
    );
    if matches!(cond, GuardKind::Expr) {
        return FastRhs::Expr;
    }
    if let GuardKind::ConstBool(b) = cond {
        return compile_rhs_depth(
            if b { then_branch } else { else_branch },
            environment,
            scope,
            native,
            depth + 1,
        );
    }
    let then_rhs = compile_rhs_depth(then_branch, environment, scope, native, depth + 1);
    let else_rhs = compile_rhs_depth(else_branch, environment, scope, native, depth + 1);
    if matches!(then_rhs, FastRhs::Expr) || matches!(else_rhs, FastRhs::Expr) {
        return FastRhs::Expr;
    }
    FastRhs::If(Box::new((cond, then_rhs, else_rhs)))
}

#[inline]
pub(super) fn eval_fast_guard(
    kind: &GuardKind,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    match kind {
        GuardKind::ConstBool(b) => Some(*b),
        GuardKind::SlotBool { slot, expected } => {
            let b = slots.get(*slot)?.as_ref()?.as_bool()?;
            Some(b == *expected)
        }
        GuardKind::SlotEqConst {
            slot,
            value,
            negate,
            const_on_left,
        } => {
            let actual = slots.get(*slot)?.as_ref()?;
            let (l, r) = if *const_on_left {
                (value, actual)
            } else {
                (actual, value)
            };
            eval_eq_opt(l, r, *negate, native)
        }
        GuardKind::SlotEqSlot {
            left,
            right,
            negate,
        } => eval_eq_opt(
            slots.get(*left)?.as_ref()?,
            slots.get(*right)?.as_ref()?,
            *negate,
            native,
        ),
        GuardKind::SlotLenZero { slot, negate } => {
            let len = slots.get(*slot)?.as_ref()?.as_tuple()?.len();
            Some((len == 0) ^ *negate)
        }
        GuardKind::SlotHeadFieldEqConst(inner) => eval_head_field_eq_const(inner, slots, native),
        GuardKind::SlotIndexEqConst(inner) => eval_index_eq_const(inner, slots, native),
        GuardKind::SlotIndex2EqConst(inner) => eval_index2_eq_const(inner, slots, native),
        GuardKind::SlotIndex2HeadFieldEqConst(inner) => {
            eval_index2_head_field_eq_const(inner, slots, native)
        }
        GuardKind::SlotContainsConst(inner) => eval_contains_const(inner, slots, native),
        GuardKind::SlotFieldEqConst(inner) => eval_field_eq_const(inner, slots, native),
        GuardKind::SlotFieldEqSlot(inner) => eval_field_eq_slot(inner, slots, native),
        GuardKind::SlotIntCmp {
            left_slot,
            right,
            op,
        } => eval_int_cmp(
            slots.get(*left_slot)?.as_ref()?.as_int()?,
            *right,
            *op,
            slots,
        ),
        GuardKind::SlotIndexIntCmp(inner) => eval_index_int_cmp(inner, slots, native),
        GuardKind::IntExprCmp(inner) => eval_int_expr_cmp(inner, slots, native),
        GuardKind::Not(inner) => eval_fast_guard(inner, slots, native).map(|b| !b),
        GuardKind::And(items) => eval_fast_guard_list(items, true, slots, native),
        GuardKind::Or(items) => eval_fast_guard_list(items, false, slots, native),
        GuardKind::Expr => None,
    }
}

#[inline]
fn eval_fast_guard_list(
    items: &[GuardKind],
    is_and: bool,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    for item in items {
        let passed = eval_fast_guard(item, slots, native)?;
        if passed != is_and {
            return Some(passed);
        }
    }
    Some(is_and)
}

#[inline]
fn eval_index_eq_const(
    (slot, key, value, negate): &(usize, Value, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let actual = native.apply(slots.get(*slot)?.as_ref()?, key).ok()?;
    eval_eq_opt(actual, value, *negate, native)
}

#[inline]
fn eval_index2_eq_const(
    (slot, k1, k2, value, negate): &(usize, Value, Value, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let mid = native.apply(slots.get(*slot)?.as_ref()?, k1).ok()?;
    let actual = native.apply(mid, k2).ok()?;
    eval_eq_opt(actual, value, *negate, native)
}

#[inline]
fn eval_head_field_eq_const(
    (slot, field, value, negate): &(usize, String, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let head = slots.get(*slot)?.as_ref()?.as_tuple()?.first()?;
    let actual = native.field(head, field).ok()?;
    eval_eq_opt(actual, value, *negate, native)
}

#[inline]
fn eval_index2_head_field_eq_const(
    (slot, k1, k2, field, value, negate): &(usize, Value, Value, String, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let mid = native.apply(slots.get(*slot)?.as_ref()?, k1).ok()?;
    let seq = native.apply(mid, k2).ok()?;
    let head = seq.as_tuple()?.first()?;
    let actual = native.field(head, field).ok()?;
    eval_eq_opt(actual, value, *negate, native)
}

#[inline]
fn eval_contains_const(
    (slot, value, negate): &(usize, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let set = slots.get(*slot)?.as_ref()?;
    let converts = set.origin().converts();
    if set.is_empty_set() && !converts {
        return Some(*negate);
    }
    if let Some(n) = value.as_int().filter(|_| !converts) {
        if let Some((lo, hi)) = set.contiguous_int_bounds() {
            return Some((n >= lo && n <= hi) ^ *negate);
        }
        if let Some(raw) = set.explicit_set_raw()
            && raw.len() <= 4
            && raw.iter().all(|v| v.as_int().is_some())
        {
            return Some(raw.iter().any(|v| v.as_int() == Some(n)) ^ *negate);
        }
    }
    let has = native.contains(set, value).ok()?;
    Some(has ^ *negate)
}

#[inline]
fn eval_field_eq_const(
    (slot, field, value, negate): &(usize, String, Value, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let actual = native.field(slots.get(*slot)?.as_ref()?, field).ok()?;
    eval_eq_opt(actual, value, *negate, native)
}

#[inline]
fn eval_field_eq_slot(
    (slot, field, other, negate, field_on_left): &(usize, String, usize, bool, bool),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let actual = native.field(slots.get(*slot)?.as_ref()?, field).ok()?;
    let other_val = slots.get(*other)?.as_ref()?;
    let (left, right) = if *field_on_left {
        (actual, other_val)
    } else {
        (other_val, actual)
    };
    eval_eq_opt(left, right, *negate, native)
}

#[inline]
fn eval_index_int_cmp(
    (slot, key, right, op): &(usize, Value, IntOperand, IntCmpOp),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    let lhs = native
        .apply(slots.get(*slot)?.as_ref()?, key)
        .ok()?
        .as_int()?;
    eval_int_cmp(lhs, *right, *op, slots)
}

#[inline]
fn eval_eq_opt(left: &Value, right: &Value, negate: bool, native: Native<'_>) -> Option<bool> {
    if left.ptr_eq(right) {
        return Some(!negate);
    }
    if let (Some(a), Some(b)) = (left.as_int(), right.as_int()) {
        return Some((a == b) ^ negate);
    }
    if let (Some(a), Some(b)) = (left.as_str(), right.as_str()) {
        return Some((a == b) ^ negate);
    }
    if let (Some(a), Some(b)) = (left.as_bool(), right.as_bool()) {
        return Some((a == b) ^ negate);
    }
    if let (Some(a), Some(b)) = (left.as_tuple(), right.as_tuple())
        && (a.is_empty() || b.is_empty())
    {
        return Some((a.is_empty() && b.is_empty()) ^ negate);
    }
    if let (Some((l1, h1)), Some((l2, h2))) =
        (left.contiguous_int_bounds(), right.contiguous_int_bounds())
    {
        let eq = (h1 < l1 && h2 < l2) || (l1 == l2 && h1 == h2);
        return Some(eq ^ negate);
    }
    if let (Some(raw), Some((lo, hi))) = (left.explicit_set_raw(), right.interval_bounds())
        && lo <= hi
        && raw.len() <= 8
        && raw.iter().all(|v| v.as_int().is_some())
    {
        return Some(negate);
    }
    let eq = native.eq(left, right).ok()?;
    Some(eq ^ negate)
}

#[inline]
fn eval_int_expr_cmp(
    (le, op, re): &(IntExpr, IntCmpOp, IntExpr),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    Some(cmp_ints(
        eval_int_expr(le, slots, native)?,
        eval_int_expr(re, slots, native)?,
        *op,
    ))
}

#[inline]
fn eval_int_expr(expr: &IntExpr, slots: &[Option<Value>], native: Native<'_>) -> Option<i32> {
    match expr {
        IntExpr::Const(n) => Some(*n),
        IntExpr::Slot(slot) => slots.get(*slot)?.as_ref()?.as_int(),
        IntExpr::SlotLen(slot) => i32::try_from(slots.get(*slot)?.as_ref()?.as_tuple()?.len()).ok(),
        IntExpr::SlotHeadField(inner) => {
            let (slot, field) = inner.as_ref();
            let head = slots.get(*slot)?.as_ref()?.as_tuple()?.first()?;
            native.field(head, field).ok()?.as_int()
        }
        IntExpr::SlotIndexConst(inner) => {
            let (slot, key) = inner.as_ref();
            let func = slots.get(*slot)?.as_ref()?;
            native.apply(func, key).ok()?.as_int()
        }
        IntExpr::Add(inner) => {
            let (l, r) = inner.as_ref();
            eval_int_expr(l, slots, native)?.checked_add(eval_int_expr(r, slots, native)?)
        }
        IntExpr::Sub(inner) => {
            let (l, r) = inner.as_ref();
            eval_int_expr(l, slots, native)?.checked_sub(eval_int_expr(r, slots, native)?)
        }
    }
}

#[inline]
const fn cmp_ints(lhs: i32, rhs: i32, op: IntCmpOp) -> bool {
    match op {
        IntCmpOp::Lt => lhs < rhs,
        IntCmpOp::Le => lhs <= rhs,
        IntCmpOp::Gt => lhs > rhs,
        IntCmpOp::Ge => lhs >= rhs,
    }
}

#[inline]
fn eval_int_cmp(
    lhs: i32,
    right: IntOperand,
    op: IntCmpOp,
    slots: &[Option<Value>],
) -> Option<bool> {
    let rhs = match right {
        IntOperand::Slot(slot) => slots.get(slot)?.as_ref()?.as_int()?,
        IntOperand::Const(n) => n,
    };
    Some(cmp_ints(lhs, rhs, op))
}

#[inline]
pub(super) fn eval_fast_rhs(
    fast: &FastRhs,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<Value> {
    crate::worker_caches::with(|caches| eval_fast_rhs_in(fast, slots, native, caches))
}

#[inline]
pub(super) fn eval_fast_rhs_in(
    fast: &FastRhs,
    slots: &[Option<Value>],
    native: Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
) -> Option<Value> {
    match fast {
        FastRhs::Const(val) => Some(val.clone()),
        FastRhs::ConstArc(inner) => Some(clone_worker_const_in(inner.0, &inner.1, caches)),
        FastRhs::Slot(slot) => slots.get(*slot)?.clone(),
        FastRhs::SlotNot(slot) => Some(Value::bool(!slots.get(*slot)?.as_ref()?.as_bool()?)),
        FastRhs::SlotAddConst { slot, delta } => {
            let n = slots.get(*slot)?.as_ref()?.as_int()?;
            n.checked_add(*delta).map(Value::int)
        }
        FastRhs::SlotIndexConst(inner) => {
            let (slot, key) = inner.as_ref();
            let func = slots.get(*slot)?.as_ref()?;
            native.apply(func, key).ok().cloned()
        }
        FastRhs::SlotField(inner) => {
            let (slot, field) = inner.as_ref();
            let rec = slots.get(*slot)?.as_ref()?;
            native.field(rec, field).ok().cloned()
        }
        FastRhs::SlotExceptConst(spec) => eval_slot_except_const_cached_in(
            caches,
            spec.cache_id,
            slots.get(spec.slot)?.as_ref()?,
            &spec.key,
            &spec.value,
            native,
        ),
        FastRhs::SlotExceptAtAdd(inner) => {
            let (slot, key, delta, cache_id) = inner.as_ref();
            let func = slots.get(*slot)?.as_ref()?;
            eval_slot_except_cached_in(
                caches,
                *cache_id,
                0,
                func,
                key,
                |cur| cur.as_int()?.checked_add(*delta).map(Value::int),
                native,
            )
        }
        FastRhs::SlotExceptExpr(inner) => eval_slot_except_expr_in(caches, inner, slots, native),
        FastRhs::SlotMapReplaceConst(spec) => eval_slot_map_replace_in(caches, spec, slots, native),
        _ => eval_fast_rhs_compound_in(fast, slots, native, caches),
    }
}

#[inline]
fn eval_fast_rhs_compound_in(
    fast: &FastRhs,
    slots: &[Option<Value>],
    native: Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
) -> Option<Value> {
    match fast {
        FastRhs::SlotHeadField(inner) => {
            let (slot, field) = inner.as_ref();
            let head = slots.get(*slot)?.as_ref()?.as_tuple()?.first()?;
            native.field(head, field).ok().cloned()
        }
        FastRhs::SlotHeadFieldAdd(inner) => {
            let (slot, field, delta) = inner.as_ref();
            let head = slots.get(*slot)?.as_ref()?.as_tuple()?.first()?;
            let n = native.field(head, field).ok()?.as_int()?;
            n.checked_add(*delta).map(Value::int)
        }
        FastRhs::SlotTail(slot) => {
            let items = slots.get(*slot)?.as_ref()?.as_tuple()?;
            let (_, tail) = items.split_first()?;
            Value::tuple(tail.iter().cloned()).ok()
        }
        FastRhs::SlotAppend(inner) => {
            let (slot, elem_rhs) = inner.as_ref();
            let items = slots.get(*slot)?.as_ref()?.as_tuple()?;
            let elem = eval_fast_rhs_in(elem_rhs, slots, native, caches)?;
            let mut out = Vec::with_capacity(items.len() + 1);
            out.extend_from_slice(items);
            out.push(elem);
            Value::tuple(out).ok()
        }
        FastRhs::SlotDiffConst(inner) => eval_slot_diff_const(inner.0, &inner.1, slots, native),
        FastRhs::RecordRef(inner) => eval_record_ref_rhs(&inner.0, &inner.1, slots),
        FastRhs::Record(inner) => {
            let (layout, fields) = inner.as_ref();
            let mut values = Vec::with_capacity(fields.len());
            for field in fields {
                values.push(eval_fast_rhs_in(field, slots, native, caches)?);
            }
            Some(Value::record_with_layout(layout, values))
        }
        FastRhs::ConstSetFilter(spec) => eval_const_set_filter_rhs_in(caches, spec, slots, native),
        FastRhs::If(inner) => {
            let (cond, then_rhs, else_rhs) = inner.as_ref();
            let branch = if eval_fast_guard(cond, slots, native)? {
                then_rhs
            } else {
                else_rhs
            };
            eval_fast_rhs_in(branch, slots, native, caches)
        }
        _ => None,
    }
}

#[inline]
fn try_eval_slot_map_replace_positional(
    spec: &SlotMapReplaceSpec,
    func: &Value,
    native: Native<'_>,
) -> Option<Value> {
    let entries = func.entries().ok()?;
    if entries.len() != spec.domain_keys.len() {
        return None;
    }
    let mut values = Vec::with_capacity(spec.domain_keys.len());
    let mut changed = false;
    for ((k, cur), expected) in entries.zip(spec.domain_keys.iter()) {
        if !k.same_representation(expected) {
            return None;
        }
        if eval_eq_opt(cur, &spec.match_val, false, native)? {
            values.push(spec.replacement.clone());
            changed = true;
        } else {
            values.push(cur.clone());
        }
    }
    if !changed && func.kind() == Kind::Function {
        return Some(func.clone());
    }
    Some(Value::function_with_layout(&spec.layout, values))
}

#[inline]
fn eval_slot_map_replace_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &SlotMapReplaceSpec,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<Value> {
    let func = slots.get(spec.slot)?.as_ref()?;
    if let Some(hit) = lookup_except_cache_in(caches, spec.cache_id, 0, func) {
        return Some(hit);
    }
    let result = if let Some(res) = try_eval_slot_map_replace_positional(spec, func, native) {
        res
    } else {
        let mut values = Vec::with_capacity(spec.domain_keys.len());
        for key in &spec.domain_keys {
            let cur = native.apply(func, key).ok()?;
            let val = if eval_eq_opt(cur, &spec.match_val, false, native)? {
                spec.replacement.clone()
            } else {
                cur.clone()
            };
            values.push(val);
        }
        Value::function_with_layout(&spec.layout, values)
    };
    store_except_cache_in(caches, spec.cache_id, 0, func, &result);
    Some(result)
}

#[inline]
fn eval_const_set_filter_rhs_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &ConstSetFilterSpec,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<Value> {
    let mut mask = 0_usize;
    for (i, guard) in spec.guards.iter().enumerate() {
        if eval_fast_guard(guard, slots, native)? {
            mask |= 1 << i;
        }
    }
    let offset = u64::try_from(mask).unwrap_or(0);
    Some(clone_worker_const_in(
        spec.cache_id_base + offset,
        &spec.subsets[mask],
        caches,
    ))
}

fn eval_record_ref_rhs(
    layout: &RecordLayout,
    fields: &[RecordFieldRef],
    slots: &[Option<Value>],
) -> Option<Value> {
    let mut refs: [Option<&Value>; 8] = [None; 8];
    for (dst, field) in refs.iter_mut().zip(fields.iter()) {
        let val = match field {
            RecordFieldRef::Const(v) => v,
            RecordFieldRef::Slot(s) => slots.get(*s)?.as_ref()?,
        };
        *dst = Some(val);
    }
    let first = refs[0]?;
    let mut slice = [first; 8];
    for (i, item) in refs.iter().take(fields.len()).enumerate() {
        slice[i] = (*item)?;
    }
    Some(Value::record_with_layout_refs(
        layout,
        &slice[..fields.len()],
    ))
}

#[inline]
fn except_cache_index(cache_id: u64, val_tag: u64, base_addr: usize) -> usize {
    let base_key = u64::try_from(base_addr).unwrap_or(0) >> 4;
    let h = cache_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(base_key.wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ val_tag.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mask_u64 = u64::try_from(EXCEPT_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
fn union_cache_index(cache_id: u64, base_addr: usize) -> usize {
    let base_key = u64::try_from(base_addr).unwrap_or(0) >> 4;
    let h = cache_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(base_key.wrapping_mul(0x517c_c1b7_2722_0a95));
    let mask_u64 = u64::try_from(UNION_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
fn lookup_except_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    val_tag: u64,
    func: &Value,
) -> Option<Value> {
    let idx = except_cache_index(cache_id, val_tag, func.arc_ptr_addr()?);
    let table = caches.except_cache.borrow();
    let entry = table.get(idx)?.as_ref()?;
    (entry.cache_id == cache_id && entry.val_tag == val_tag && entry.base.ptr_eq(func))
        .then(|| entry.result.clone())
}

fn store_except_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    val_tag: u64,
    func: &Value,
    result: &Value,
) {
    let Some(addr) = func.arc_ptr_addr() else {
        return;
    };
    let idx = except_cache_index(cache_id, val_tag, addr);
    let entry = ExceptCacheEntry {
        cache_id,
        val_tag,
        base: func.clone(),
        result: result.clone(),
    };
    let mut table = caches.except_cache.borrow_mut();
    if table.is_empty() {
        table.resize_with(EXCEPT_CACHE_SIZE, || None);
    }
    table[idx] = Some(entry);
}

#[inline]
fn eval_slot_except_expr_in(
    caches: &crate::worker_caches::WorkerCaches,
    (slot, key, rhs, cache_id): &(usize, Value, FastRhs, u64),
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<Value> {
    let val = eval_fast_rhs_in(rhs, slots, native, caches)?;
    let func = slots.get(*slot)?.as_ref()?;
    if let Some(n) = val.as_int() {
        let tag = (1_u64 << 63) | u64::from(n.cast_unsigned());
        return eval_slot_except_cached_in(
            caches,
            *cache_id,
            tag,
            func,
            key,
            |_| Some(val),
            native,
        );
    }
    let (pos, _) = native.find_entry(func, key).ok()??;
    Some(native.update_entry_at(func, pos, val))
}

fn eval_slot_except_const_cached_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    func: &Value,
    key: &Value,
    new_val: &Value,
    native: Native<'_>,
) -> Option<Value> {
    if let Some(hit) = lookup_except_cache_in(caches, cache_id, 0, func) {
        return Some(hit);
    }
    let (pos, cur) = native.find_entry(func, key).ok()??;
    let result = if cur.same_representation(new_val) {
        func.clone()
    } else {
        native.update_entry_at(func, pos, new_val.clone())
    };
    store_except_cache_in(caches, cache_id, 0, func, &result);
    Some(result)
}

fn eval_slot_except_cached_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    val_tag: u64,
    func: &Value,
    key: &Value,
    make_val: impl FnOnce(&Value) -> Option<Value>,
    native: Native<'_>,
) -> Option<Value> {
    if let Some(hit) = lookup_except_cache_in(caches, cache_id, val_tag, func) {
        return Some(hit);
    }
    let (pos, cur) = native.find_entry(func, key).ok()??;
    let new_val = make_val(cur)?;
    let result = if cur.same_representation(&new_val) {
        func.clone()
    } else {
        native.update_entry_at(func, pos, new_val)
    };
    store_except_cache_in(caches, cache_id, val_tag, func, &result);
    Some(result)
}

#[inline]
pub(super) fn lookup_union_singleton_cache(cache_id: u64, set: &Value) -> Option<Value> {
    crate::worker_caches::with(|caches| lookup_union_singleton_cache_in(caches, cache_id, set))
}

#[inline]
pub(super) fn lookup_union_singleton_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    set: &Value,
) -> Option<Value> {
    if cache_id == 0 {
        return None;
    }
    let addr = set.arc_ptr_addr()?;
    let idx = union_cache_index(cache_id, addr);
    let table = caches.union_cache.borrow();
    let entry = table.get(idx)?.as_ref()?;
    (entry.cache_id == cache_id && entry.base.ptr_eq(set)).then(|| entry.result.clone())
}

#[inline]
pub(super) fn eval_union_singleton_cached(
    cache_id: u64,
    set: &Value,
    item: Value,
    native: Native<'_>,
) -> Option<Value> {
    crate::worker_caches::with(|caches| {
        eval_union_singleton_miss_in(caches, cache_id, set, item, native)
    })
}

#[inline]
pub(super) fn eval_union_singleton_miss_in(
    caches: &crate::worker_caches::WorkerCaches,
    cache_id: u64,
    set: &Value,
    item: Value,
    native: Native<'_>,
) -> Option<Value> {
    if set.kind() != Kind::Set || set.interval_bounds().is_some() {
        return None;
    }
    let result = if native.contains(set, &item).ok()? {
        set.clone()
    } else {
        set.set_insert(item)?
    };
    let result = result.grown_from(set);
    if cache_id != 0
        && let Some(addr) = set.arc_ptr_addr()
    {
        let idx = union_cache_index(cache_id, addr);
        let mut table = caches.union_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(UNION_CACHE_SIZE, || None);
        }
        table[idx] = Some(UnionCacheEntry {
            cache_id,
            base: set.clone(),
            result: result.clone(),
        });
    }
    Some(result)
}

fn is_overridden_binary_op(
    kind: OperatorKind,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    let symbol = match kind {
        OperatorKind::Plus => "+",
        OperatorKind::Minus => "-",
        OperatorKind::Less => "<",
        OperatorKind::LessEqual => "<=",
        OperatorKind::Greater => ">",
        OperatorKind::GreaterEqual => ">=",
        _ => return false,
    };
    scope.lookup(symbol).is_some()
        || env
            .operator(symbol)
            .is_some_and(|op| !matches!(op.target, Target::Builtin(_)))
}

fn as_binary<'a, 'src>(
    expr: &'a Expr<'src>,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<(&'a Expr<'src>, OperatorKind, &'a Expr<'src>)> {
    match &expr.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if !is_overridden_binary_op(operator.kind, env, scope) => {
            Some((left, operator.kind, right))
        }
        ExprKind::Call { name, arguments }
            if arguments.len() == 2 && scope.lookup(name.text).is_none() =>
        {
            Some((
                &arguments[0],
                env.builtin_binary_op(name.text)?,
                &arguments[1],
            ))
        }
        _ => None,
    }
}

fn resolved_state_slot(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<usize> {
    if let Some(slot) = state_slot(expr, environment, scope) {
        return Some(slot);
    }
    let (body, inner_scope) = resolve_nullary_local(expr, scope)?;
    state_slot(strip_group(body), environment, &inner_scope)
}

fn state_slot(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<usize> {
    match &expr.kind {
        ExprKind::StateRead { name, slot }
            if scope.lookup(name).is_none() && environment.variables.slot(name) == Some(*slot) =>
        {
            Some(*slot)
        }
        ExprKind::Identifier(name) if scope.lookup(name).is_none() => {
            environment.variables.slot(name)
        }
        _ => None,
    }
}

const fn int_cmp_op(kind: OperatorKind) -> Option<IntCmpOp> {
    match kind {
        OperatorKind::Less => Some(IntCmpOp::Lt),
        OperatorKind::LessEqual => Some(IntCmpOp::Le),
        OperatorKind::Greater => Some(IntCmpOp::Gt),
        OperatorKind::GreaterEqual => Some(IntCmpOp::Ge),
        _ => None,
    }
}

fn resolve_nullary_local<'ast, 'src>(
    expr: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<(&'ast Expr<'src>, Scope<'ast, 'src>)> {
    let ExprKind::Identifier(name) = &expr.kind else {
        return None;
    };
    match scope.lookup(name)? {
        Lookup::Operator(closure) => {
            let Target::Definition { parameters, body } = closure.target else {
                return None;
            };
            (parameters.len() == 0).then(|| (body, closure.scope.clone()))
        }
        Lookup::Binding(Binding::Expression { expr, scope, .. }) => Some((*expr, scope.clone())),
        _ => None,
    }
}

fn resolve_operator_rhs<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<(&'ast Expr<'src>, Scope<'ast, 'src>)> {
    match &expr.kind {
        ExprKind::GlobalRead { name, slot } if scope.lookup(name).is_none() => {
            let binding = environment.global_slot(name, *slot)?;
            if binding.constant.is_some() {
                return None;
            }
            let closure = binding.operator.as_ref()?;
            let Target::Definition { parameters, body } = closure.target else {
                return None;
            };
            (parameters.len() == 0).then(|| (body, closure.scope.clone()))
        }
        ExprKind::Identifier(name)
            if scope.lookup(name).is_none() && environment.constant(name).is_none() =>
        {
            let closure = environment.operator(name)?;
            let Target::Definition { parameters, body } = closure.target else {
                return None;
            };
            (parameters.len() == 0).then(|| (body, closure.scope.clone()))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if scope.lookup(name.text).is_none() && (1..=2).contains(&arguments.len()) => {
            let binding = environment.global_slot(name.text, *slot)?;
            if binding.constant.is_some() {
                return None;
            }
            bind_small_operator_rhs(
                binding.operator.as_ref()?,
                arguments,
                environment,
                scope,
                native,
            )
        }
        ExprKind::Call { name, arguments }
            if scope.lookup(name.text).is_none()
                && environment.constant(name.text).is_none()
                && (1..=2).contains(&arguments.len()) =>
        {
            bind_small_operator_rhs(
                environment.operator(name.text)?,
                arguments,
                environment,
                scope,
                native,
            )
        }
        _ => None,
    }
}

fn bind_small_operator_rhs<'ast, 'src>(
    closure: &crate::environment::OperatorClosure<'ast, 'src>,
    arguments: &'ast [Expr<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<(&'ast Expr<'src>, Scope<'ast, 'src>)> {
    let Target::Definition { parameters, body } = closure.target else {
        return None;
    };
    if parameters.len() != arguments.len() {
        return None;
    }
    let mut bindings = Vec::with_capacity(arguments.len());
    for (param, arg_expr) in parameters.iter().zip(arguments.iter()) {
        let crate::environment::Parameter::Value(param_name) = param else {
            return None;
        };
        let arg = strip_group(arg_expr);
        let binding = if let Some(val) = eval_const_value(arg, environment, scope, native) {
            Binding::Value(val)
        } else if state_slot(arg, environment, scope).is_some() {
            Binding::Expression {
                expr: arg,
                scope: scope.clone(),
                id: BindingId(crate::environment::next_binding_instance(), 0),
            }
        } else {
            return None;
        };
        bindings.push((param_name, binding));
    }
    Some((body, closure.scope.extend(bindings)))
}

fn elems_mutually_comparable(elems: &[Value], native: Native<'_>) -> bool {
    for (i, a) in elems.iter().enumerate() {
        for b in &elems[i + 1..] {
            if native.compare(a, b).is_err() || native.compare(b, a).is_err() {
                return false;
            }
        }
    }
    true
}

fn collect_set_filter_items<'ast, 'src>(
    bound: &'ast diodor_syntax::Bound<'src>,
    predicate: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> Option<(Vec<Value>, Vec<GuardKind>)> {
    if depth > 8 {
        return None;
    }
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    if names.len() != 1 {
        return None;
    }
    let name = names[0];
    let domain = strip_group(&bound.domain);
    let (domain, dom_scope) = resolve_nullary_local(domain, scope)
        .or_else(|| resolve_operator_rhs(domain, environment, scope, native))
        .unwrap_or_else(|| (domain, scope.clone()));
    let (elems, base_guards) = if let ExprKind::SetFilter {
        bound: inner_bound,
        predicate: inner_pred,
    } = &strip_group(domain).kind
    {
        let (e, g) = collect_set_filter_items(
            inner_bound,
            inner_pred,
            environment,
            &dom_scope,
            native,
            depth + 1,
        )?;
        if !elems_mutually_comparable(&e, native) {
            return None;
        }
        (e, Some(g))
    } else {
        (
            const_small_set_elems(domain, environment, &dom_scope, native, 4)?,
            None,
        )
    };
    let mut base_iter = base_guards.map(IntoIterator::into_iter);
    let mut guards = Vec::with_capacity(elems.len());
    for elem in &elems {
        let inner_scope = scope.extend([(name.text, Binding::Value(elem.clone()))]);
        let g = match_guard_kind(
            strip_group(predicate),
            environment,
            &inner_scope,
            native,
            depth + 1,
        );
        if g.contains_expr() {
            return None;
        }
        let combined = match base_iter.as_mut().and_then(Iterator::next) {
            Some(outer) => GuardKind::And(Box::new([outer, g])),
            None => g,
        };
        guards.push(combined);
    }
    Some((elems, guards))
}

fn compile_const_set_filter<'ast, 'src>(
    bound: &'ast diodor_syntax::Bound<'src>,
    predicate: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    depth: usize,
) -> Option<ConstSetFilterSpec> {
    let (elems, guards) =
        collect_set_filter_items(bound, predicate, environment, scope, native, depth)?;
    // TLC does not list a filter over a set that it does not list.
    let domain = eval_const_value(strip_group(&bound.domain), environment, scope, native)?;
    let origin = domain.origin().filtered().stored();
    let subset_count = 1_usize.checked_shl(u32::try_from(elems.len()).ok()?)?;
    let mut subsets = Vec::with_capacity(subset_count);
    for mask in 0..subset_count {
        let mut items = Vec::with_capacity(elems.len());
        for (i, elem) in elems.iter().enumerate() {
            if (mask & (1 << i)) != 0 {
                items.push(elem.clone());
            }
        }
        subsets.push(Value::set(items).with_origin(origin));
    }
    let count = u64::try_from(subsets.len()).unwrap_or(0);
    Some(ConstSetFilterSpec {
        guards: guards.into_boxed_slice(),
        subsets: subsets.into_boxed_slice(),
        cache_id_base: NEXT_CONST_ID.fetch_add(count, Ordering::Relaxed),
    })
}

fn match_slot_field(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<(usize, String)> {
    let ExprKind::Field { target, field } = &expr.kind else {
        return None;
    };
    let slot = state_slot(strip_group(target), environment, scope)?;
    Some((slot, field.text.to_owned()))
}

fn match_slot_index<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<(usize, Value)> {
    let ExprKind::Index { target, arguments } = &expr.kind else {
        return None;
    };
    if arguments.len() != 1 {
        return None;
    }
    let slot = state_slot(strip_group(target), environment, scope)?;
    let key = eval_const_value(strip_group(&arguments[0]), environment, scope, native)?;
    Some((slot, key))
}

fn match_slot_index2<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<(usize, Value, Value)> {
    let ExprKind::Index { target, arguments } = &expr.kind else {
        return None;
    };
    if arguments.len() != 1 {
        return None;
    }
    let (slot, k1) = match_slot_index(strip_group(target), environment, scope, native)?;
    let k2 = eval_const_value(strip_group(&arguments[0]), environment, scope, native)?;
    Some((slot, k1, k2))
}

fn eval_slot_diff_const(
    slot: usize,
    item: &Value,
    slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<Value> {
    let set = slots.get(slot)?.as_ref()?;
    if set.kind() != Kind::Set || set.interval_bounds().is_some() {
        return None;
    }
    if set.is_empty_set() {
        return Some(set.clone());
    }
    let raw = set.explicit_set_raw()?;
    let mut found = None;
    for (i, elem) in raw.iter().enumerate() {
        if native.eq(elem, item).ok()? {
            found = Some(i);
            break;
        }
    }
    match found {
        Some(idx) => Some(set.set_remove_raw(idx)?.shrunk_from(set)),
        None => Some(set.clone()),
    }
}

fn match_builtin_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    expected: crate::builtins::Builtin,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<&'ast [Expr<'src>]> {
    let (name, slot_hint, args) = match &expr.kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if scope.lookup(name.text).is_none() => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } if scope.lookup(name.text).is_none() => {
            (name.text, None, arguments.as_slice())
        }
        _ => return None,
    };
    let op = slot_hint
        .and_then(|s| environment.global_slot(name, s)?.operator.as_ref())
        .or_else(|| environment.operator(name))?;
    matches!(
        op.target,
        Target::Builtin(b) if std::mem::discriminant(&b) == std::mem::discriminant(&expected)
    )
    .then_some(args)
}

fn match_slot_len(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<usize> {
    let args = match_builtin_call(
        strip_group(expr),
        crate::builtins::Builtin::Len,
        environment,
        scope,
    )?;
    let [arg] = args else { return None };
    resolved_state_slot(strip_group(arg), environment, scope)
}

fn match_slot_tail(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<usize> {
    let args = match_builtin_call(
        strip_group(expr),
        crate::builtins::Builtin::Tail,
        environment,
        scope,
    )?;
    let [arg] = args else { return None };
    resolved_state_slot(strip_group(arg), environment, scope)
}

fn match_slot_append<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<(usize, &'ast Expr<'src>)> {
    let args = match_builtin_call(
        strip_group(expr),
        crate::builtins::Builtin::Append,
        environment,
        scope,
    )?;
    let [seq_arg, elem_arg] = args else {
        return None;
    };
    let slot = resolved_state_slot(strip_group(seq_arg), environment, scope)?;
    Some((slot, strip_group(elem_arg)))
}

fn match_slot_head_field(
    expr: &Expr<'_>,
    environment: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> Option<(usize, String)> {
    let mut cur = strip_group(expr);
    let mut cur_scope = scope.clone();
    if let Some((body, s)) = resolve_nullary_local(cur, &cur_scope) {
        cur = strip_group(body);
        cur_scope = s;
    }
    let ExprKind::Field { target, field } = &cur.kind else {
        return None;
    };
    let mut inner = strip_group(target);
    if let Some((body, s)) = resolve_nullary_local(inner, &cur_scope) {
        inner = strip_group(body);
        cur_scope = s;
    }
    let args = match_builtin_call(
        inner,
        crate::builtins::Builtin::Head,
        environment,
        &cur_scope,
    )?;
    let [arg] = args else { return None };
    let slot = resolved_state_slot(strip_group(arg), environment, &cur_scope)?;
    Some((slot, field.text.to_owned()))
}

fn match_slot_index2_head_field<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<(usize, Value, Value, String)> {
    let ExprKind::Field { target, field } = &expr.kind else {
        return None;
    };
    let mut inner = strip_group(target);
    let mut inner_scope = scope.clone();
    if let Some((body, s)) = resolve_nullary_local(inner, &inner_scope) {
        inner = strip_group(body);
        inner_scope = s;
    }
    let args = match_builtin_call(
        inner,
        crate::builtins::Builtin::Head,
        environment,
        &inner_scope,
    )?;
    let [arg] = args else { return None };
    let (slot, k1, k2) = match_slot_index2(strip_group(arg), environment, &inner_scope, native)?;
    Some((slot, k1, k2, field.text.to_owned()))
}

fn eval_index_eq_const_val<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    let value = eval_const_value(expr, environment, scope, native)?;
    match value.kind() {
        Kind::Bool | Kind::Int | Kind::String | Kind::Model | Kind::Set => Some(value),
        Kind::Tuple if value.as_tuple().is_some_and(<[Value]>::is_empty) => Some(value),
        _ => None,
    }
}

fn eval_eq_const<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    eval_index_eq_const_val(expr, environment, scope, native)
}

fn eval_scalar_const<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    let value = eval_const_value(expr, environment, scope, native)?;
    matches!(
        value.kind(),
        Kind::Bool | Kind::Int | Kind::String | Kind::Model
    )
    .then_some(value)
}

fn eval_const_value<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    match &expr.kind {
        ExprKind::Boolean(b) => Some(Value::bool(*b)),
        ExprKind::Int(n) => Some(Value::int(*n)),
        ExprKind::Integer(token) => diodor_values::parse_integer_literal(token)
            .ok()
            .map(Value::int),
        ExprKind::String(s) => Some(Value::string(s.as_ref())),
        ExprKind::Set(items) if items.len() <= 8 => {
            eval_const_set(items, environment, scope, native)
        }
        ExprKind::Tuple(items) if items.is_empty() => Value::tuple(Vec::new()).ok(),
        ExprKind::Record(fields) if fields.len() <= 8 => {
            let layout = RecordLayout::new(fields.iter().map(|f| f.name.text)).ok()?;
            let mut values = Vec::with_capacity(fields.len());
            for field in fields {
                values.push(eval_const_value(
                    strip_group(&field.value),
                    environment,
                    scope,
                    native,
                )?);
            }
            Some(Value::record_with_layout(&layout, values))
        }
        ExprKind::ConstSlot { slot, .. } => environment.const_slot(*slot).cloned(),
        ExprKind::Identifier(name) => match scope.lookup(name) {
            Some(Lookup::Binding(Binding::Value(v))) => Some(v.clone()),
            Some(Lookup::Operator(closure))
                if matches!(
                    closure.target,
                    Target::Definition { parameters, .. } if parameters.len() == 0
                ) =>
            {
                let Target::Definition { body, .. } = closure.target else {
                    return None;
                };
                if !super::compiled::expr_is_constant(body, environment, &closure.scope) {
                    return None;
                }
                eval_const_expr(body, environment, &closure.scope, native)
            }
            Some(_) => None,
            None => environment.constant(name).cloned(),
        },
        ExprKind::GlobalRead { name, slot } if scope.lookup(name).is_none() => {
            eval_const_global_read(expr, name, *slot, environment, scope, native)
        }
        _ => None,
    }
}

fn eval_const_set<'ast, 'src>(
    items: &'ast [Expr<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    if items.is_empty() {
        return Some(Value::empty_set());
    }
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        values.push(eval_const_value(
            strip_group(item),
            environment,
            scope,
            native,
        )?);
    }
    Some(Value::set(values))
}

fn eval_const_global_read<'ast, 'src>(
    expr: &'ast Expr<'src>,
    name: &'src str,
    slot: usize,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    if let Some(binding) = environment.global_slot(name, slot) {
        if let Some(val) = &binding.constant {
            return Some(val.clone());
        }
        if binding.pure_state_independent
            && let Some(op) = &binding.operator
            && matches!(
                op.target,
                Target::Definition { parameters, .. } if parameters.len() == 0
            )
        {
            return eval_const_expr(expr, environment, scope, native);
        }
    }
    if let Some(val) = environment.constant(name) {
        return Some(val.clone());
    }
    if !super::compiled::expr_is_constant(expr, environment, scope) {
        return None;
    }
    eval_const_expr(expr, environment, scope, native)
}

fn eval_const_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<Value> {
    let empty = ValueFrame::new();
    let context = Context::new(environment, &empty);
    let mut evaluator = Evaluator::new(native);
    let val = evaluator
        .run(context)
        .finite(expr, crate::View::default().in_scope(scope))
        .ok()?;
    evaluator.take_effects().is_empty().then_some(val)
}
