//! Leading guard extraction, branch-free checking, and shared-guard index masks.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::Native;

use crate::environment::{Binding, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Environment, Evaluator, ValueFrame};

use super::super::solve::Goal;
use super::super::ways::has_branching_argument;
use super::analysis::{
    domain_is_pure_static, expr_avoids_names, expr_is_constant, expr_is_unprimed,
};
use super::direct::{BoundDomain, DirectCtx, local_definition_names};
use super::exists::materialize_static_domain;
use super::{
    ActionMask, CompiledAction, MAX_COMPILED_ACTIONS, SlotGuardIndex, collect_and_conjuncts,
    strip_groups,
};

pub(super) fn compute_skip_on_false(
    actions: &mut [CompiledAction<'_, '_>],
    guard_independent: &[bool],
) {
    let len = actions.len();
    let mut i = 0;
    while i < len {
        let mut end = i + 1;
        let mut fast_only = false;
        if guard_independent[i]
            && let Some(guard) = &actions[i].leading_guard
        {
            let guard_ptr = guard.expr;
            while end < len
                && guard_independent[end]
                && actions[end]
                    .leading_guard
                    .as_ref()
                    .is_some_and(|other| std::ptr::eq(guard_ptr, other.expr))
            {
                end += 1;
            }
        }
        if end == i + 1
            && let Some(guard) = &actions[i].leading_guard
            && !guard.kind.contains_expr()
        {
            while end < len
                && actions[end].leading_guard.as_ref().is_some_and(|other| {
                    !other.kind.contains_expr() && guard.kind.same_fast_guard(&other.kind)
                })
            {
                end += 1;
            }
            fast_only = end > i + 1;
        }
        for action in &mut actions[i..end] {
            action.skip_on_false = end;
            action.skip_fast_only = fast_only;
        }
        i = end;
    }
}

pub(super) fn compute_same_guard_masks(
    actions: &mut [CompiledAction<'_, '_>],
    guard_independent: &[bool],
) {
    let limit = actions.len().min(MAX_COMPILED_ACTIONS);
    let mut visited = vec![false; limit];
    for i in 0..limit {
        if visited[i] {
            continue;
        }
        let Some(guard) = &actions[i].leading_guard else {
            continue;
        };
        let (mask, count, fast_only) = if !guard.kind.contains_expr() {
            let mut m = ActionMask::default();
            let mut c = 0_usize;
            for j in i..limit {
                if !visited[j]
                    && actions[j].leading_guard.as_ref().is_some_and(|other| {
                        !other.kind.contains_expr() && guard.kind.same_fast_guard(&other.kind)
                    })
                {
                    m.set(j);
                    c += 1;
                }
            }
            (m, c, true)
        } else if guard_independent[i] {
            let guard_ptr = guard.expr;
            let mut m = ActionMask::default();
            let mut c = 0_usize;
            for j in i..limit {
                if !visited[j]
                    && guard_independent[j]
                    && actions[j]
                        .leading_guard
                        .as_ref()
                        .is_some_and(|other| std::ptr::eq(guard_ptr, other.expr))
                {
                    m.set(j);
                    c += 1;
                }
            }
            (m, c, false)
        } else {
            continue;
        };
        if count >= 2 {
            for j in i..limit {
                if mask.contains(j) {
                    visited[j] = true;
                    actions[j].same_guard_mask = mask;
                    actions[j].same_guard_fast_only = fast_only;
                }
            }
        }
    }
}

struct ForAllPrefixKey<'ast, 'src> {
    body_ptr: usize,
    binder: &'src str,
    domain_elems: std::sync::Arc<[diodor_values::Value]>,
    body_expr: &'ast Expr<'src>,
}

fn extract_const_forall_prefix<'ast, 'src>(
    action: &CompiledAction<'ast, 'src>,
    env: &Environment<'ast, 'src>,
    native: Native<'_>,
) -> Option<ForAllPrefixKey<'ast, 'src>> {
    let guard = action.leading_guard.as_ref()?;
    if !guard.kind.contains_expr() {
        return None;
    }
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_groups(guard.expr).kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let diodor_syntax::Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [var] = names.as_slice() else {
        return None;
    };
    if !domain_is_pure_static(&bound.domain, env, &action.scope, 0) {
        return None;
    }
    let elems = materialize_static_domain(&bound.domain, bound.span, &action.scope, env, native)?;
    if elems.is_empty() || elems.len() > 16 {
        return None;
    }
    Some(ForAllPrefixKey {
        body_ptr: std::ptr::from_ref(body.as_ref()).addr(),
        binder: var.text,
        domain_elems: elems,
        body_expr: body,
    })
}

fn scopes_match_on_body(
    body: &Expr<'_>,
    binder: &str,
    a: &Scope<'_, '_>,
    b: &Scope<'_, '_>,
) -> bool {
    let mut names = Vec::new();
    if !collect_expr_free_idents(body, binder, &mut names) {
        return false;
    }
    for name in names {
        match (a.lookup(name), b.lookup(name)) {
            (None, None) => {}
            (
                Some(Lookup::Binding(Binding::Value(va)) | Lookup::Constant(va)),
                Some(Lookup::Binding(Binding::Value(vb)) | Lookup::Constant(vb)),
            ) if va.same_representation(vb) => {}
            _ => return false,
        }
    }
    true
}

fn collect_expr_free_idents<'src>(expr: &Expr<'src>, skip: &str, out: &mut Vec<&'src str>) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. } => true,
        ExprKind::Identifier(n) => {
            if *n != skip && !out.contains(n) {
                out.push(n);
            }
            true
        }
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => collect_expr_free_idents(inner, skip, out),
        ExprKind::Binary { left, right, .. } => {
            collect_expr_free_idents(left, skip, out) && collect_expr_free_idents(right, skip, out)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|item| collect_expr_free_idents(&item.operand, skip, out)),
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => arguments
            .iter()
            .all(|arg| collect_expr_free_idents(arg, skip, out)),
        ExprKind::Index { target, arguments } => {
            collect_expr_free_idents(target, skip, out)
                && arguments
                    .iter()
                    .all(|arg| collect_expr_free_idents(arg, skip, out))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .all(|item| collect_expr_free_idents(item, skip, out)),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_expr_free_idents(condition, skip, out)
                && collect_expr_free_idents(then_branch, skip, out)
                && collect_expr_free_idents(else_branch, skip, out)
        }
        ExprKind::Record(fields) => fields
            .iter()
            .all(|f| collect_expr_free_idents(&f.value, skip, out)),
        _ => false,
    }
}

pub(super) fn compute_forall_prefix_masks<'ast, 'src>(
    actions: &mut [CompiledAction<'ast, 'src>],
    env: &Environment<'ast, 'src>,
    native: Native<'_>,
) {
    let limit = actions.len().min(MAX_COMPILED_ACTIONS);
    let keys: Vec<Option<ForAllPrefixKey<'ast, 'src>>> = actions[..limit]
        .iter()
        .map(|a| extract_const_forall_prefix(a, env, native))
        .collect();
    for i in 0..limit {
        let Some(ki) = &keys[i] else {
            continue;
        };
        let mut mask = ActionMask::default();
        for j in (i + 1)..limit {
            let Some(kj) = &keys[j] else {
                continue;
            };
            if ki.body_ptr == kj.body_ptr
                && ki.binder == kj.binder
                && ki.domain_elems.len() <= kj.domain_elems.len()
                && ki
                    .domain_elems
                    .iter()
                    .zip(kj.domain_elems.iter())
                    .all(|(a, b)| a.same_representation(b))
                && scopes_match_on_body(
                    ki.body_expr,
                    ki.binder,
                    &actions[i].scope,
                    &actions[j].scope,
                )
            {
                mask.set(j);
            }
        }
        actions[i].false_implies_mask = mask;
    }
}

fn direct_first_fast_guard<'a>(
    ops: &'a [super::DirectOp<'_, '_>],
) -> Option<&'a super::super::compiled_fast::GuardKind> {
    match ops.first()? {
        super::DirectOp::Guard(g) if !g.kind.contains_expr() => Some(&g.kind),
        super::DirectOp::Let(let_op) => direct_first_fast_guard(&let_op.ops),
        _ => None,
    }
}

fn guards_mutually_exclusive(
    a: &super::super::compiled_fast::GuardKind,
    b: &super::super::compiled_fast::GuardKind,
    native: Native<'_>,
) -> bool {
    use super::super::compiled_fast::GuardKind;
    use diodor_values::Kind;
    let is_safe_scalar = |v: &diodor_values::Value| {
        matches!(
            v.kind(),
            Kind::String | Kind::Int | Kind::Bool | Kind::Model
        )
    };
    let distinct_same_scalar = |va: &diodor_values::Value, vb: &diodor_values::Value| {
        is_safe_scalar(va)
            && va.kind() == vb.kind()
            && !va.same_representation(vb)
            && native.eq(va, vb) == Ok(false)
    };
    match (a, b) {
        (
            GuardKind::SlotEqConst {
                slot: s1,
                value: v1,
                negate: false,
                ..
            },
            GuardKind::SlotEqConst {
                slot: s2,
                value: v2,
                negate: false,
                ..
            },
        ) => s1 == s2 && distinct_same_scalar(v1, v2),
        (GuardKind::SlotFieldEqConst(x), GuardKind::SlotFieldEqConst(y))
        | (GuardKind::SlotHeadFieldEqConst(x), GuardKind::SlotHeadFieldEqConst(y)) => {
            !x.3 && !y.3 && x.0 == y.0 && x.1 == y.1 && distinct_same_scalar(&x.2, &y.2)
        }
        (GuardKind::SlotIndexEqConst(x), GuardKind::SlotIndexEqConst(y)) => {
            !x.3 && !y.3
                && x.0 == y.0
                && x.1.same_representation(&y.1)
                && distinct_same_scalar(&x.2, &y.2)
        }
        (GuardKind::SlotIndex2EqConst(x), GuardKind::SlotIndex2EqConst(y)) => {
            !x.4 && !y.4
                && x.0 == y.0
                && x.1.same_representation(&y.1)
                && x.2.same_representation(&y.2)
                && distinct_same_scalar(&x.3, &y.3)
        }
        (GuardKind::SlotIndex2HeadFieldEqConst(x), GuardKind::SlotIndex2HeadFieldEqConst(y)) => {
            !x.5 && !y.5
                && x.0 == y.0
                && x.1.same_representation(&y.1)
                && x.2.same_representation(&y.2)
                && x.3 == y.3
                && distinct_same_scalar(&x.4, &y.4)
        }
        _ => false,
    }
}

fn same_leading_guard(a: &CompiledAction<'_, '_>, b: &CompiledAction<'_, '_>) -> bool {
    match (&a.leading_guard, &b.leading_guard) {
        (None, None) => true,
        (Some(ga), Some(gb)) => {
            !ga.kind.contains_expr()
                && !gb.kind.contains_expr()
                && ga.kind.same_fast_guard(&gb.kind)
        }
        _ => false,
    }
}

pub(super) fn compute_first_guard_exclusion_masks(
    actions: &mut [CompiledAction<'_, '_>],
    native: Native<'_>,
) {
    let limit = actions.len().min(MAX_COMPILED_ACTIONS);
    for i in 0..limit {
        let super::CompiledBody::Direct { ops, .. } = &actions[i].body else {
            continue;
        };
        let Some(gi) = direct_first_fast_guard(ops) else {
            continue;
        };
        let mut mask = ActionMask::default();
        for j in (i + 1)..limit {
            if !same_leading_guard(&actions[i], &actions[j]) {
                continue;
            }
            let super::CompiledBody::Direct { ops: ops_j, .. } = &actions[j].body else {
                continue;
            };
            if let Some(gj) = direct_first_fast_guard(ops_j)
                && guards_mutually_exclusive(gi, gj, native)
            {
                mask.set(j);
            }
        }
        actions[i].first_guard_true_skip_mask = mask;
    }
}

type SlotGuardBuckets = Vec<(usize, Vec<(usize, bool)>, Vec<(usize, bool)>)>;

fn push_slot_guard(
    by_slot: &mut SlotGuardBuckets,
    slot: usize,
    entry: (usize, bool),
    is_body: bool,
) {
    if let Some((_, lead, body)) = by_slot.iter_mut().find(|(s, _, _)| *s == slot) {
        if is_body {
            body.push(entry);
        } else {
            lead.push(entry);
        }
    } else if is_body {
        by_slot.push((slot, Vec::new(), vec![entry]));
    } else {
        by_slot.push((slot, vec![entry], Vec::new()));
    }
}

pub(super) fn build_slot_guard_index(actions: &[CompiledAction<'_, '_>]) -> Box<[SlotGuardIndex]> {
    let mut by_slot: SlotGuardBuckets = Vec::new();
    for (idx, action) in actions.iter().enumerate().take(MAX_COMPILED_ACTIONS) {
        if let Some(guard) = &action.leading_guard {
            let found = if let Some(slot) = guard.kind.single_slot() {
                Some((slot, true))
            } else {
                guard
                    .kind
                    .single_slot_prefix()
                    .map(|(slot, _)| (slot, false))
            };
            if let Some((slot, is_whole)) = found {
                push_slot_guard(&mut by_slot, slot, (idx, is_whole), false);
            }
        }
        if let super::CompiledBody::Direct {
            ops,
            has_exists_count: false,
            ..
        } = &action.body
            && let Some(first) = direct_first_fast_guard(ops)
        {
            let found = if let Some(slot) = first.single_slot() {
                Some((slot, true))
            } else {
                first.single_slot_prefix().map(|(slot, _)| (slot, false))
            };
            if let Some((slot, is_whole)) = found {
                push_slot_guard(&mut by_slot, slot, (idx, is_whole), true);
            }
        }
    }
    by_slot
        .into_iter()
        .map(|(slot, entries, body_entries)| {
            let fast_dispatch = build_slot_fast_dispatch(actions, &entries, &body_entries);
            SlotGuardIndex {
                slot,
                entries: entries.into_boxed_slice(),
                body_entries: body_entries.into_boxed_slice(),
                fast_dispatch,
            }
        })
        .collect()
}

#[derive(Clone)]
enum ScalarConst {
    Bool(bool),
    Int(i32),
    String(diodor_values::Value),
    Model(diodor_values::Value),
}

impl ScalarConst {
    fn from_value(val: &diodor_values::Value) -> Option<Self> {
        if let Some(b) = val.as_bool() {
            Some(Self::Bool(b))
        } else if let Some(n) = val.as_int() {
            Some(Self::Int(n))
        } else if val.as_str().is_some() {
            Some(Self::String(val.clone()))
        } else if val.kind() == diodor_values::Kind::Model {
            Some(Self::Model(val.clone()))
        } else {
            None
        }
    }

    fn same_kind(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(_), Self::Bool(_))
            | (Self::Int(_), Self::Int(_))
            | (Self::String(_), Self::String(_)) => true,
            (Self::Model(a), Self::Model(b)) => a.model_type() == b.model_type(),
            _ => false,
        }
    }

    fn eq_const(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::String(a), Self::String(b)) => a.as_str() == b.as_str(),
            (Self::Model(a), Self::Model(b)) => a.same_representation(b),
            _ => false,
        }
    }
}

enum ScalarMatcher {
    Single { val: ScalarConst, negate: bool },
    AnyOf(Vec<ScalarConst>),
}

impl ScalarMatcher {
    fn first_const(&self) -> Option<&ScalarConst> {
        match self {
            Self::Single { val, .. } => Some(val),
            Self::AnyOf(vals) => vals.first(),
        }
    }

    fn all_same_kind(&self, proto: &ScalarConst) -> bool {
        match self {
            Self::Single { val, .. } => val.same_kind(proto),
            Self::AnyOf(vals) => !vals.is_empty() && vals.iter().all(|v| v.same_kind(proto)),
        }
    }

    fn matches(&self, probe: &ScalarConst) -> bool {
        match self {
            Self::Single { val, negate } => val.eq_const(probe) ^ *negate,
            Self::AnyOf(vals) => vals.iter().any(|v| v.eq_const(probe)),
        }
    }

    const fn default_holds(&self) -> bool {
        match self {
            Self::Single { negate, .. } => *negate,
            Self::AnyOf(_) => false,
        }
    }
}

struct ScalarGuardItem {
    action_idx: usize,
    is_whole: bool,
    is_body: bool,
    matcher: ScalarMatcher,
}

impl ScalarGuardItem {
    const fn single(
        action_idx: usize,
        is_whole: bool,
        is_body: bool,
        val: ScalarConst,
        negate: bool,
    ) -> Self {
        Self {
            action_idx,
            is_whole,
            is_body,
            matcher: ScalarMatcher::Single { val, negate },
        }
    }
}

const fn record_guard_outcome(
    mask: &mut super::SlotGuardMasks,
    item: &ScalarGuardItem,
    holds: bool,
) {
    if !holds {
        if item.is_body {
            mask.body_false.set(item.action_idx);
        } else {
            mask.lead_false.set(item.action_idx);
        }
    } else if item.is_whole {
        if item.is_body {
            mask.body_true.set(item.action_idx);
        } else {
            mask.lead_true.set(item.action_idx);
        }
    }
}

fn push_unique_scalar(unique: &mut Vec<ScalarConst>, val: &ScalarConst) -> bool {
    if !unique.iter().any(|u| u.eq_const(val)) {
        if unique.len() >= 16 {
            return false;
        }
        unique.push(val.clone());
    }
    true
}

fn build_scalar_eq_table(items: &[ScalarGuardItem]) -> Option<super::ScalarEqTable> {
    let first = items.first()?.matcher.first_const()?;
    if !items.iter().all(|it| it.matcher.all_same_kind(first)) {
        return None;
    }
    if matches!(first, ScalarConst::Bool(_)) {
        return Some(build_bool_eq_table(items));
    }
    let mut unique: Vec<ScalarConst> = Vec::new();
    for it in items {
        match &it.matcher {
            ScalarMatcher::Single { val, .. } => {
                if !push_unique_scalar(&mut unique, val) {
                    return None;
                }
            }
            ScalarMatcher::AnyOf(vals) => {
                for val in vals {
                    if !push_unique_scalar(&mut unique, val) {
                        return None;
                    }
                }
            }
        }
    }
    let mut masks = vec![super::SlotGuardMasks::default(); unique.len()];
    for (u_idx, u) in unique.iter().enumerate() {
        for it in items {
            record_guard_outcome(&mut masks[u_idx], it, it.matcher.matches(u));
        }
    }
    let mut default = super::SlotGuardMasks::default();
    for it in items {
        record_guard_outcome(&mut default, it, it.matcher.default_holds());
    }
    finish_scalar_eq_table(first, unique, masks, default)
}

fn build_bool_eq_table(items: &[ScalarGuardItem]) -> super::ScalarEqTable {
    let mut masks = [super::SlotGuardMasks::default(); 2];
    for (idx, b) in [false, true].into_iter().enumerate() {
        let probe = ScalarConst::Bool(b);
        for it in items {
            record_guard_outcome(&mut masks[idx], it, it.matcher.matches(&probe));
        }
    }
    super::ScalarEqTable::Bool(Box::new(masks))
}

fn finish_scalar_eq_table(
    first: &ScalarConst,
    unique: Vec<ScalarConst>,
    masks: Vec<super::SlotGuardMasks>,
    default: super::SlotGuardMasks,
) -> Option<super::ScalarEqTable> {
    match first {
        ScalarConst::Int(_) => Some(super::ScalarEqTable::Int {
            vals: unique
                .into_iter()
                .map(|c| if let ScalarConst::Int(n) = c { n } else { 0 })
                .collect(),
            masks: masks.into_boxed_slice(),
            default: Box::new(default),
        }),
        ScalarConst::String(_) => Some(super::ScalarEqTable::String {
            vals: unique
                .into_iter()
                .map(|c| {
                    if let ScalarConst::String(v) = c {
                        v
                    } else {
                        diodor_values::Value::bool(false)
                    }
                })
                .collect(),
            masks: masks.into_boxed_slice(),
            default: Box::new(default),
        }),
        ScalarConst::Model(proto) => Some(super::ScalarEqTable::Model {
            model_type: proto.model_type(),
            vals: unique
                .into_iter()
                .map(|c| {
                    if let ScalarConst::Model(v) = c {
                        v
                    } else {
                        diodor_values::Value::bool(false)
                    }
                })
                .collect(),
            masks: masks.into_boxed_slice(),
            default: Box::new(default),
        }),
        ScalarConst::Bool(_) => None,
    }
}

fn collect_slot_guard_prefixes<'a>(
    actions: &'a [CompiledAction<'_, '_>],
    entries: &[(usize, bool)],
    body_entries: &[(usize, bool)],
) -> Option<
    Vec<(
        usize,
        bool,
        bool,
        &'a super::super::compiled_fast::GuardKind,
    )>,
> {
    let mut out = Vec::with_capacity(entries.len() + body_entries.len());
    for &(action_idx, is_whole) in entries {
        let guard = actions[action_idx].leading_guard.as_ref()?;
        let (_, prefix) = guard.kind.single_slot_prefix()?;
        out.push((action_idx, is_whole, false, prefix));
    }
    for &(action_idx, is_whole) in body_entries {
        let super::CompiledBody::Direct { ops, .. } = &actions[action_idx].body else {
            return None;
        };
        let first = direct_first_fast_guard(ops)?;
        let (_, prefix) = first.single_slot_prefix()?;
        out.push((action_idx, is_whole, true, prefix));
    }
    Some(out)
}

fn extract_scalar_guard_item(
    action_idx: usize,
    is_whole: bool,
    is_body: bool,
    prefix: &super::super::compiled_fast::GuardKind,
) -> Option<ScalarGuardItem> {
    use super::super::compiled_fast::GuardKind;
    match prefix {
        GuardKind::SlotBool { expected, .. } => Some(ScalarGuardItem::single(
            action_idx,
            is_whole,
            is_body,
            ScalarConst::Bool(*expected),
            false,
        )),
        GuardKind::SlotEqConst { value, negate, .. } => Some(ScalarGuardItem::single(
            action_idx,
            is_whole,
            is_body,
            ScalarConst::from_value(value)?,
            *negate,
        )),
        GuardKind::Or(items) => {
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                let GuardKind::SlotEqConst {
                    value,
                    negate: false,
                    ..
                } = item
                else {
                    return None;
                };
                vals.push(ScalarConst::from_value(value)?);
            }
            (!vals.is_empty()).then_some(ScalarGuardItem {
                action_idx,
                is_whole,
                is_body,
                matcher: ScalarMatcher::AnyOf(vals),
            })
        }
        _ => None,
    }
}

fn build_slot_fast_dispatch(
    actions: &[CompiledAction<'_, '_>],
    entries: &[(usize, bool)],
    body_entries: &[(usize, bool)],
) -> super::SlotFastDispatch {
    let Some(guards) = collect_slot_guard_prefixes(actions, entries, body_entries) else {
        return super::SlotFastDispatch::None;
    };
    if guards.is_empty() {
        return super::SlotFastDispatch::None;
    }
    let scalar_items: Option<Vec<_>> = guards
        .iter()
        .map(|&(action_idx, is_whole, is_body, prefix)| {
            extract_scalar_guard_item(action_idx, is_whole, is_body, prefix)
        })
        .collect();
    if let Some(items) = scalar_items
        && let Some(table) = build_scalar_eq_table(&items)
    {
        return super::SlotFastDispatch::Scalar(Box::new(table));
    }
    let seq_head = build_seq_head_dispatch(&guards);
    if !matches!(seq_head, super::SlotFastDispatch::None) {
        return seq_head;
    }
    let idx = build_index_scalar_dispatch(&guards);
    if !matches!(idx, super::SlotFastDispatch::None) {
        return idx;
    }
    build_index2_seq_head_dispatch(&guards)
}

fn build_seq_head_dispatch(
    guards: &[(usize, bool, bool, &super::super::compiled_fast::GuardKind)],
) -> super::SlotFastDispatch {
    use super::super::compiled_fast::GuardKind;
    let mut empty_masks = super::SlotGuardMasks::default();
    let mut nonempty_masks = super::SlotGuardMasks::default();
    let mut field_name: Option<String> = None;
    let mut field_items = Vec::new();
    for &(action_idx, is_whole, is_body, prefix) in guards {
        match prefix {
            GuardKind::SlotEqConst { value, negate, .. }
                if value.as_tuple().is_some_and(<[_]>::is_empty) =>
            {
                record_seq_empty_masks(
                    (&mut empty_masks, &mut nonempty_masks),
                    (action_idx, is_whole, is_body, *negate),
                );
            }
            GuardKind::SlotLenZero { negate, .. } => {
                record_seq_empty_masks(
                    (&mut empty_masks, &mut nonempty_masks),
                    (action_idx, is_whole, is_body, *negate),
                );
            }
            GuardKind::SlotHeadFieldEqConst(inner) => {
                let Some(val) = ScalarConst::from_value(&inner.2) else {
                    return super::SlotFastDispatch::None;
                };
                match &field_name {
                    Some(f) if f != &inner.1 => return super::SlotFastDispatch::None,
                    None => field_name = Some(inner.1.clone()),
                    Some(_) => {}
                }
                field_items.push(ScalarGuardItem::single(
                    action_idx, is_whole, is_body, val, inner.3,
                ));
            }
            _ => return super::SlotFastDispatch::None,
        }
    }
    let field = match field_name {
        Some(fname) => {
            let Some(table) = build_scalar_eq_table(&field_items) else {
                return super::SlotFastDispatch::None;
            };
            Some((diodor_values::Value::string(&fname), table))
        }
        None => None,
    };
    super::SlotFastDispatch::SeqHead(Box::new(super::SeqHeadDispatch {
        empty_masks,
        nonempty_masks,
        field,
    }))
}

const fn record_seq_empty_masks(
    (empty_masks, nonempty_masks): (&mut super::SlotGuardMasks, &mut super::SlotGuardMasks),
    (action_idx, is_whole, is_body, negate): (usize, bool, bool, bool),
) {
    let (true_m, false_m) = if negate {
        (nonempty_masks, empty_masks)
    } else {
        (empty_masks, nonempty_masks)
    };
    if is_body {
        false_m.body_false.set(action_idx);
        if is_whole {
            true_m.body_true.set(action_idx);
        }
    } else {
        false_m.lead_false.set(action_idx);
        if is_whole {
            true_m.lead_true.set(action_idx);
        }
    }
}

struct Index2SeqHeadAcc {
    k1: diodor_values::Value,
    k2: diodor_values::Value,
    empty_masks: super::SlotGuardMasks,
    nonempty_masks: super::SlotGuardMasks,
    field_name: Option<String>,
    field_items: Vec<ScalarGuardItem>,
}

const fn record_seq_empty_guard(
    acc: &mut Index2SeqHeadAcc,
    (action_idx, is_whole, is_body, negate): (usize, bool, bool, bool),
) {
    let empty_is_true = !negate;
    let (true_m, false_m) = if empty_is_true {
        (&mut acc.empty_masks, &mut acc.nonempty_masks)
    } else {
        (&mut acc.nonempty_masks, &mut acc.empty_masks)
    };
    if is_body {
        false_m.body_false.set(action_idx);
        if is_whole {
            true_m.body_true.set(action_idx);
        }
    } else {
        false_m.lead_false.set(action_idx);
        if is_whole {
            true_m.lead_true.set(action_idx);
        }
    }
}

fn find_or_push_index2_acc<'a>(
    groups: &'a mut Vec<Index2SeqHeadAcc>,
    k1: &diodor_values::Value,
    k2: &diodor_values::Value,
) -> Option<&'a mut Index2SeqHeadAcc> {
    if let Some(pos) = groups
        .iter()
        .position(|g| g.k1.same_representation(k1) && g.k2.same_representation(k2))
    {
        return Some(&mut groups[pos]);
    }
    if groups.len() >= 16 {
        return None;
    }
    groups.push(Index2SeqHeadAcc {
        k1: k1.clone(),
        k2: k2.clone(),
        empty_masks: super::SlotGuardMasks::default(),
        nonempty_masks: super::SlotGuardMasks::default(),
        field_name: None,
        field_items: Vec::new(),
    });
    groups.last_mut()
}

fn build_index2_seq_head_dispatch(
    guards: &[(usize, bool, bool, &super::super::compiled_fast::GuardKind)],
) -> super::SlotFastDispatch {
    use super::super::compiled_fast::GuardKind;
    let mut groups: Vec<Index2SeqHeadAcc> = Vec::new();
    for &(action_idx, is_whole, is_body, prefix) in guards {
        match prefix {
            GuardKind::SlotIndex2EqConst(inner)
                if inner.3.as_tuple().is_some_and(<[_]>::is_empty) =>
            {
                let Some(acc) = find_or_push_index2_acc(&mut groups, &inner.1, &inner.2) else {
                    return super::SlotFastDispatch::None;
                };
                record_seq_empty_guard(acc, (action_idx, is_whole, is_body, inner.4));
            }
            GuardKind::SlotIndex2HeadFieldEqConst(inner) => {
                let Some(val) = ScalarConst::from_value(&inner.4) else {
                    return super::SlotFastDispatch::None;
                };
                let Some(acc) = find_or_push_index2_acc(&mut groups, &inner.1, &inner.2) else {
                    return super::SlotFastDispatch::None;
                };
                match &acc.field_name {
                    Some(f) if f != &inner.3 => return super::SlotFastDispatch::None,
                    None => acc.field_name = Some(inner.3.clone()),
                    Some(_) => {}
                }
                acc.field_items.push(ScalarGuardItem::single(
                    action_idx, is_whole, is_body, val, inner.5,
                ));
            }
            _ => return super::SlotFastDispatch::None,
        }
    }
    groups.sort_by_key(|g| diodor_values::fast_hash_value(&g.k1));
    let mut out = Vec::with_capacity(groups.len());
    for g in groups {
        let field = match g.field_name {
            Some(fname) => {
                let Some(table) = build_scalar_eq_table(&g.field_items) else {
                    return super::SlotFastDispatch::None;
                };
                Some((diodor_values::Value::string(&fname), table))
            }
            None => None,
        };
        out.push(super::Index2SeqHeadDispatch {
            k1: g.k1,
            k2: g.k2,
            empty_masks: g.empty_masks,
            nonempty_masks: g.nonempty_masks,
            field,
        });
    }
    super::SlotFastDispatch::Index2SeqHead(out.into_boxed_slice())
}

fn extract_index_scalar_guard_item(
    action_idx: usize,
    is_whole: bool,
    is_body: bool,
    prefix: &super::super::compiled_fast::GuardKind,
) -> Option<(&diodor_values::Value, ScalarGuardItem)> {
    use super::super::compiled_fast::GuardKind;
    match prefix {
        GuardKind::SlotIndexEqConst(inner) => Some((
            &inner.1,
            ScalarGuardItem::single(
                action_idx,
                is_whole,
                is_body,
                ScalarConst::from_value(&inner.2)?,
                inner.3,
            ),
        )),
        GuardKind::Or(items) => {
            let mut key: Option<&diodor_values::Value> = None;
            let mut vals = Vec::with_capacity(items.len());
            for sub in items {
                let GuardKind::SlotIndexEqConst(inner) = sub else {
                    return None;
                };
                if inner.3 {
                    return None;
                }
                match key {
                    Some(k) if !k.same_representation(&inner.1) => return None,
                    None => key = Some(&inner.1),
                    Some(_) => {}
                }
                vals.push(ScalarConst::from_value(&inner.2)?);
            }
            let k = key.filter(|_| !vals.is_empty())?;
            Some((
                k,
                ScalarGuardItem {
                    action_idx,
                    is_whole,
                    is_body,
                    matcher: ScalarMatcher::AnyOf(vals),
                },
            ))
        }
        _ => None,
    }
}

fn build_index_scalar_dispatch(
    guards: &[(usize, bool, bool, &super::super::compiled_fast::GuardKind)],
) -> super::SlotFastDispatch {
    let mut by_key: Vec<(diodor_values::Value, Vec<ScalarGuardItem>)> = Vec::new();
    for &(action_idx, is_whole, is_body, prefix) in guards {
        let Some((key, item)) =
            extract_index_scalar_guard_item(action_idx, is_whole, is_body, prefix)
        else {
            return super::SlotFastDispatch::None;
        };
        if let Some((_, list)) = by_key.iter_mut().find(|(k, _)| k.same_representation(key)) {
            list.push(item);
        } else {
            if by_key.len() >= 16 {
                return super::SlotFastDispatch::None;
            }
            by_key.push((key.clone(), vec![item]));
        }
    }
    let mut groups = Vec::with_capacity(by_key.len());
    for (key, items) in by_key {
        let Some(table) = build_scalar_eq_table(&items) else {
            return super::SlotFastDispatch::None;
        };
        groups.push(super::IndexKeyDispatch { key, table });
    }
    super::SlotFastDispatch::IndexScalar(groups.into_boxed_slice())
}

pub(super) fn split_leading_guard<'ast, 'src>(
    body: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> (Option<&'ast Expr<'src>>, Goal<'ast, 'src>) {
    let ctx = DirectCtx {
        env: environment,
        native,
        bound_domains: &[],
        allow_exists_count: false,
    };
    match &body.kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() >= 2
            && expr_is_unprimed(&items[0].operand, environment, scope, 0)
            && guard_is_branch_free(&items[0].operand, ctx, scope, 0) =>
        {
            (
                Some(&items[0].operand),
                Goal::Junction(&items[1..], OperatorKind::And),
            )
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And
            && expr_is_unprimed(left, environment, scope, 0)
            && guard_is_branch_free(left, ctx, scope, 0) =>
        {
            (Some(left), Goal::Expression(right))
        }
        ExprKind::Let {
            definitions,
            body: let_body,
        } => {
            if let Some(let_names) = local_definition_names(definitions)
                && let Some(guard) = first_conjunct(strip_groups(let_body))
                && expr_avoids_names(guard, &let_names)
                && expr_is_unprimed(guard, environment, scope, 0)
                && guard_is_branch_free(guard, ctx, scope, 0)
            {
                return (Some(guard), Goal::Expression(body));
            }
            (None, Goal::Expression(body))
        }
        _ => (None, Goal::Expression(body)),
    }
}

pub(super) fn first_conjunct<'ast, 'src>(expr: &'ast Expr<'src>) -> Option<&'ast Expr<'src>> {
    match &expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() >= 2 => Some(&items[0].operand),
        ExprKind::Binary { left, operator, .. } if operator.kind == OperatorKind::And => Some(left),
        _ => None,
    }
}

pub(super) fn guard_is_branch_free<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    match &expr.kind {
        ExprKind::Group(inner) => guard_is_branch_free(inner, ctx, scope, depth),
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator.kind {
            OperatorKind::Or => or_branches_mutually_exclusive(expr, ctx, scope, depth),
            OperatorKind::And => {
                guard_is_branch_free(left, ctx, scope, depth)
                    && guard_is_branch_free(right, ctx, scope, depth)
            }
            OperatorKind::Implies => guard_is_branch_free(right, ctx, scope, depth),
            _ => true,
        },
        ExprKind::Junction { kind, items } => match kind {
            OperatorKind::And => items
                .iter()
                .all(|it| guard_is_branch_free(&it.operand, ctx, scope, depth)),
            OperatorKind::Or => or_branches_mutually_exclusive(expr, ctx, scope, depth),
            _ => false,
        },
        ExprKind::Quantifier { kind, .. } => matches!(kind, QuantifierKind::ForAll),
        ExprKind::Let { definitions, body } => {
            let let_scope = scope.with_definitions(definitions);
            let inner_ctx = DirectCtx {
                bound_domains: &[],
                ..ctx
            };
            guard_is_branch_free(body, inner_ctx, &let_scope, depth + 1)
        }
        ExprKind::If {
            then_branch,
            else_branch,
            ..
        } => {
            guard_is_branch_free(then_branch, ctx, scope, depth)
                && guard_is_branch_free(else_branch, ctx, scope, depth)
        }
        ExprKind::Case { arms, other } => {
            arms.iter()
                .all(|arm| guard_is_branch_free(&arm.value, ctx, scope, depth))
                && other
                    .as_deref()
                    .is_none_or(|e| guard_is_branch_free(e, ctx, scope, depth))
        }
        ExprKind::Identifier(_)
        | ExprKind::GlobalRead { .. }
        | ExprKind::GlobalCall { .. }
        | ExprKind::Call { .. } => guard_call_is_branch_free(expr, ctx, scope, depth),
        _ => true,
    }
}

fn collect_or_branches<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => {
            for item in items {
                collect_or_branches(&item.operand, out);
            }
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            collect_or_branches(left, out);
            collect_or_branches(right, out);
        }
        _ => out.push(expr),
    }
}

fn or_branches_mutually_exclusive<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    let mut branches = Vec::new();
    collect_or_branches(expr, &mut branches);
    if branches.len() < 2 || branches.len() > 8 {
        return false;
    }
    if !branches.iter().all(|b| {
        expr_is_unprimed(b, ctx.env, scope, depth) && guard_is_branch_free(b, ctx, scope, depth + 1)
    }) {
        return false;
    }
    for i in 0..branches.len() {
        let mut lhs_conjuncts = Vec::new();
        collect_and_conjuncts(branches[i], &mut lhs_conjuncts);
        for &rhs in &branches[i + 1..] {
            let rhs_first = leading_conjunct(rhs);
            if !lhs_conjuncts
                .iter()
                .any(|&p| conjunct_excludes(p, rhs_first, ctx, scope))
            {
                return false;
            }
        }
    }
    true
}

fn leading_conjunct<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    let mut steps = 0_usize;
    while steps < 64 {
        steps += 1;
        expr = strip_groups(expr);
        match &expr.kind {
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } if !items.is_empty() => expr = &items[0].operand,
            ExprKind::Binary { left, operator, .. } if operator.kind == OperatorKind::And => {
                expr = left;
            }
            _ => return expr,
        }
    }
    expr
}

fn conjunct_excludes<'ast, 'src>(
    p: &'ast Expr<'src>,
    q: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    let p = strip_groups(p);
    let q = strip_groups(q);
    if let ExprKind::Prefix { operator, operand } = &p.kind
        && operator.kind == OperatorKind::Not
        && exprs_syntactically_eq(operand, q)
    {
        return true;
    }
    if let ExprKind::Prefix { operator, operand } = &q.kind
        && operator.kind == OperatorKind::Not
        && exprs_syntactically_eq(p, operand)
    {
        return true;
    }
    let (Some((pl, pop, pr)), Some((ql, qop, qr))) =
        (match_binary_cmp(p, ctx.env), match_binary_cmp(q, ctx.env))
    else {
        return false;
    };
    if ops_mutually_exclusive_same_order(pop, qop)
        && exprs_syntactically_eq(pl, ql)
        && exprs_syntactically_eq(pr, qr)
    {
        return true;
    }
    if ops_mutually_exclusive_flipped(pop, qop)
        && exprs_syntactically_eq(pl, qr)
        && exprs_syntactically_eq(pr, ql)
    {
        return true;
    }
    if pop == OperatorKind::Equal && qop == OperatorKind::Equal {
        return eq_pairs_disjoint((pl, pr), (ql, qr), ctx, scope);
    }
    false
}

fn match_binary_cmp<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
) -> Option<(&'ast Expr<'src>, OperatorKind, &'ast Expr<'src>)> {
    let stripped = strip_groups(expr);
    let (left, kind, right, resolved_builtin) = match &stripped.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } => (left.as_ref(), operator.kind, right.as_ref(), false),
        ExprKind::Call { name, arguments } if arguments.len() == 2 => {
            let op = env.operator(name.text)?;
            let Target::Builtin(crate::builtins::Builtin::Binary(kind)) = op.target else {
                return None;
            };
            (&arguments[0], kind, &arguments[1], true)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 2 => {
            let op = env
                .global_slot(name.text, *slot)
                .and_then(|b| b.operator.as_ref())
                .or_else(|| env.operator(name.text))?;
            let Target::Builtin(crate::builtins::Builtin::Binary(kind)) = op.target else {
                return None;
            };
            (&arguments[0], kind, &arguments[1], true)
        }
        _ => return None,
    };
    let ok = match kind {
        OperatorKind::Equal | OperatorKind::NotEqual => true,
        OperatorKind::Less
        | OperatorKind::LessEqual
        | OperatorKind::Greater
        | OperatorKind::GreaterEqual => resolved_builtin || env.fast_binary(kind).is_some(),
        _ => false,
    };
    ok.then_some((left, kind, right))
}

const fn ops_mutually_exclusive_same_order(p: OperatorKind, q: OperatorKind) -> bool {
    use OperatorKind::{Equal, Greater, GreaterEqual, Less, LessEqual, NotEqual};
    matches!(
        (p, q),
        (Greater, LessEqual | Less | Equal)
            | (Less, GreaterEqual | Greater | Equal)
            | (GreaterEqual, Less)
            | (LessEqual, Greater)
            | (Equal, NotEqual)
            | (NotEqual, Equal)
    )
}

const fn ops_mutually_exclusive_flipped(p: OperatorKind, q: OperatorKind) -> bool {
    use OperatorKind::{Equal, Greater, GreaterEqual, Less, LessEqual, NotEqual};
    matches!(
        (p, q),
        (Greater, GreaterEqual | Greater | Equal)
            | (Less, LessEqual | Less | Equal)
            | (GreaterEqual, Greater)
            | (LessEqual, Less)
            | (Equal, NotEqual)
            | (NotEqual, Equal)
    )
}

fn eq_pairs_disjoint<'ast, 'src>(
    (pl, pr): (&'ast Expr<'src>, &'ast Expr<'src>),
    (ql, qr): (&'ast Expr<'src>, &'ast Expr<'src>),
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    let pairs = [
        (pl, ql, pr, qr),
        (pl, qr, pr, ql),
        (pr, ql, pl, qr),
        (pr, qr, pl, ql),
    ];
    pairs.into_iter().any(|(x1, x2, y1, y2)| {
        exprs_syntactically_eq(x1, x2) && values_provably_disjoint(y1, y2, ctx, scope)
    })
}

fn values_provably_disjoint<'ast, 'src>(
    y1: &'ast Expr<'src>,
    y2: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    let (Some(v1s), Some(v2s)) = (
        possible_const_values(y1, ctx, scope),
        possible_const_values(y2, ctx, scope),
    ) else {
        return false;
    };
    if v1s.is_empty() || v2s.is_empty() || v1s.len().saturating_mul(v2s.len()) > 64 {
        return false;
    }
    v1s.iter()
        .all(|a| v2s.iter().all(|b| matches!(ctx.native.eq(a, b), Ok(false))))
}

fn possible_const_values<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<Vec<diodor_values::Value>> {
    let expr = strip_groups(expr);
    if let ExprKind::Identifier(name) = expr.kind
        && let Some((_, dom)) = ctx.bound_domains.iter().rev().find(|(n, _)| *n == name)
    {
        return match dom {
            BoundDomain::Static(vals) => Some(vals.clone()),
            BoundDomain::Dynamic => None,
        };
    }
    if !ctx.bound_domains.is_empty() {
        let names: Vec<&str> = ctx.bound_domains.iter().map(|(n, _)| *n).collect();
        if !expr_avoids_names(expr, &names) {
            return None;
        }
    }
    if !expr_is_constant(expr, ctx.env, scope) {
        return None;
    }
    let empty = ValueFrame::new();
    let eval_ctx = Context::new(ctx.env, &empty);
    let mut evaluator = Evaluator::new(ctx.native).with_work_limit(1024);
    let val = evaluator
        .run(eval_ctx)
        .finite(expr, crate::View::default().in_scope(scope))
        .ok()?;
    evaluator.take_effects().is_empty().then(|| vec![val])
}

fn exprs_syntactically_eq(a: &Expr<'_>, b: &Expr<'_>) -> bool {
    let a = strip_groups(a);
    let b = strip_groups(b);
    match (&a.kind, &b.kind) {
        (ExprKind::Identifier(x), ExprKind::Identifier(y))
        | (ExprKind::Integer(x), ExprKind::Integer(y))
        | (ExprKind::Decimal(x), ExprKind::Decimal(y)) => x == y,
        (
            ExprKind::StateRead { name: n1, slot: s1 },
            ExprKind::StateRead { name: n2, slot: s2 },
        )
        | (
            ExprKind::GlobalRead { name: n1, slot: s1 },
            ExprKind::GlobalRead { name: n2, slot: s2 },
        ) => n1 == n2 && s1 == s2,
        (ExprKind::Boolean(x), ExprKind::Boolean(y)) => x == y,
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::String(x), ExprKind::String(y)) => x == y,
        (ExprKind::ConstSlot { slot: x, .. }, ExprKind::ConstSlot { slot: y, .. }) => x == y,
        _ => exprs_compound_syntactically_eq(a, b),
    }
}

fn exprs_compound_syntactically_eq(a: &Expr<'_>, b: &Expr<'_>) -> bool {
    let slices_eq = |a1: &[Expr<'_>], a2: &[Expr<'_>]| {
        a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| exprs_syntactically_eq(x, y))
    };
    match (&a.kind, &b.kind) {
        (
            ExprKind::Field {
                target: t1,
                field: f1,
            },
            ExprKind::Field {
                target: t2,
                field: f2,
            },
        ) => f1.text == f2.text && exprs_syntactically_eq(t1, t2),
        (
            ExprKind::Index {
                target: t1,
                arguments: a1,
            },
            ExprKind::Index {
                target: t2,
                arguments: a2,
            },
        ) => exprs_syntactically_eq(t1, t2) && slices_eq(a1, a2),
        (
            ExprKind::Prefix {
                operator: o1,
                operand: x1,
            },
            ExprKind::Prefix {
                operator: o2,
                operand: x2,
            },
        )
        | (
            ExprKind::Postfix {
                operator: o1,
                operand: x1,
            },
            ExprKind::Postfix {
                operator: o2,
                operand: x2,
            },
        ) => o1.kind == o2.kind && exprs_syntactically_eq(x1, x2),
        (
            ExprKind::Binary {
                left: l1,
                operator: o1,
                right: r1,
            },
            ExprKind::Binary {
                left: l2,
                operator: o2,
                right: r2,
            },
        ) => o1.kind == o2.kind && exprs_syntactically_eq(l1, l2) && exprs_syntactically_eq(r1, r2),
        (ExprKind::Call { .. }, ExprKind::Call { .. })
        | (ExprKind::GlobalCall { .. }, ExprKind::GlobalCall { .. }) => {
            exprs_call_syntactically_eq(a, b)
        }
        _ => false,
    }
}

fn exprs_call_syntactically_eq(a: &Expr<'_>, b: &Expr<'_>) -> bool {
    let slices_eq = |a1: &[Expr<'_>], a2: &[Expr<'_>]| {
        a1.len() == a2.len() && a1.iter().zip(a2).all(|(x, y)| exprs_syntactically_eq(x, y))
    };
    match (&a.kind, &b.kind) {
        (
            ExprKind::Call {
                name: n1,
                arguments: a1,
            },
            ExprKind::Call {
                name: n2,
                arguments: a2,
            },
        ) => n1.text == n2.text && slices_eq(a1, a2),
        (
            ExprKind::GlobalCall {
                name: n1,
                slot: s1,
                arguments: a1,
            },
            ExprKind::GlobalCall {
                name: n2,
                slot: s2,
                arguments: a2,
            },
        ) => n1.text == n2.text && s1 == s2 && slices_eq(a1, a2),
        _ => false,
    }
}

fn guard_closure_is_branch_free<'ast, 'src>(
    closure: &crate::OperatorClosure<'ast, 'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    depth: usize,
) -> bool {
    let inner_ctx = DirectCtx {
        bound_domains: &[],
        ..ctx
    };
    match closure.target {
        Target::Builtin(_) => true,
        Target::Definition { body, .. } => {
            guard_is_branch_free(body, inner_ctx, &closure.scope, depth + 1)
        }
        Target::Function { .. } => false,
    }
}

fn guard_call_is_branch_free<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: DirectCtx<'_, '_, 'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
) -> bool {
    let environment = ctx.env;
    // A name that is not known can be a parameter that stands for a condition.
    if has_branching_argument(expr, environment, scope) {
        return false;
    }
    match &expr.kind {
        ExprKind::Identifier(name) => {
            if let Some(lookup) = scope.lookup(name) {
                return match lookup {
                    Lookup::Binding(Binding::Value(_)) | Lookup::Constant(_) => true,
                    Lookup::Operator(closure) => guard_closure_is_branch_free(&closure, ctx, depth),
                    Lookup::Binding(_) | Lookup::UnsupportedLocal => false,
                };
            }
            let operator = environment.operator(name);
            environment.constant(name).is_some()
                || environment.variables.slot(name).is_some()
                || operator.is_some_and(|it| guard_closure_is_branch_free(it, ctx, depth))
        }
        ExprKind::GlobalRead { name, slot } => {
            scope.lookup(name).is_none()
                && (environment.constant(name).is_some()
                    || environment
                        .global_slot(name, *slot)
                        .and_then(|binding| binding.operator.as_ref())
                        .is_some_and(|closure| guard_closure_is_branch_free(closure, ctx, depth)))
        }
        ExprKind::GlobalCall { name, slot, .. } => {
            scope.lookup(name.text).is_none()
                && environment
                    .global_slot(name.text, *slot)
                    .and_then(|binding| binding.operator.as_ref())
                    .or_else(|| environment.operator(name.text))
                    .is_some_and(|closure| guard_closure_is_branch_free(closure, ctx, depth))
        }
        ExprKind::Call { name, .. } => match scope.lookup(name.text) {
            Some(Lookup::Operator(it)) => guard_closure_is_branch_free(&it, ctx, depth),
            Some(_) => false,
            None => environment
                .operator(name.text)
                .is_some_and(|it| guard_closure_is_branch_free(it, ctx, depth)),
        },
        _ => false,
    }
}
