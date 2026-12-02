//! Per-worker direct-mapped memoization for pure straight-line `Direct` actions.
//!
//! When a `CompiledBody::Direct` action contains non-fast AST ops (such as set
//! comprehensions, quantifiers, `IF`, or general `EXCEPT`) and depends on
//! at most `MAX_CACHED_READ_SLOTS` state variables, its output delta is a pure
//! function of those read slots. Caching the exact `(read_slot_values -> delta)`
//! mapping per worker thread with `same_representation` key checks eliminates
//! repeated `Run`/`Evaluator` execution while preserving 100% TLC parity.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

use tla_syntax::{Binder, Bound, ExceptSelector, Expr, ExprKind, OperatorKind, QuantifierBindings};
use tla_values::{Value, fast_hash_value};

use crate::Environment;
use crate::environment::{Binding, Scope, Target};
use crate::operators::Lookup;

use super::compiled::DirectOp;
use super::compiled_fast::FastRhs;

const MAX_CACHED_READ_SLOTS: usize = 8;
const MAX_GROUP_READ_SLOTS: usize = 5;
const INIT_CACHE_SIZE: usize = 512;
const MAX_CACHE_SIZE: usize = 8192;
const INIT_GROUP_CACHE_SIZE: usize = 256;
const MAX_GROUP_CACHE_SIZE: usize = 4096;

/// Dynamically growing direct-mapped cache table that starts small (`init_cap`)
/// and grows `4x` on store pressure up to `max_cap`, rehashing existing entries
/// by their cached `key_hash`.
pub(crate) struct DirectTable<T> {
    entries: Vec<Option<T>>,
    stores: u32,
    init_cap: usize,
    max_cap: usize,
}

impl<T> DirectTable<T> {
    pub(crate) const fn new(init_cap: usize, max_cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            stores: 0,
            init_cap,
            max_cap,
        }
    }

    pub(crate) const fn standard() -> Self {
        Self::new(INIT_CACHE_SIZE, MAX_CACHE_SIZE)
    }

    pub(crate) const fn group() -> Self {
        Self::new(INIT_GROUP_CACHE_SIZE, MAX_GROUP_CACHE_SIZE)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.stores = 0;
    }

    #[inline]
    pub(crate) fn get(&self, hash: u64) -> Option<&T> {
        if self.entries.is_empty() {
            return None;
        }
        let mask = u64::try_from(self.entries.len() - 1).unwrap_or(0);
        let idx = usize::try_from(hash & mask).unwrap_or(0);
        self.entries[idx].as_ref()
    }

    #[inline]
    pub(crate) fn insert(&mut self, hash: u64, entry: T, entry_hash: impl Fn(&T) -> u64) {
        if self.entries.is_empty() {
            self.entries.resize_with(self.init_cap, || None);
        } else if self.entries.len() < self.max_cap
            && usize::try_from(self.stores).unwrap_or(usize::MAX) >= self.entries.len()
        {
            self.grow(entry_hash);
        }
        let mask = u64::try_from(self.entries.len() - 1).unwrap_or(0);
        let idx = usize::try_from(hash & mask).unwrap_or(0);
        self.entries[idx] = Some(entry);
        self.stores = self.stores.saturating_add(1);
    }

    #[cold]
    fn grow(&mut self, entry_hash: impl Fn(&T) -> u64) {
        let new_cap = (self.entries.len() * 4).min(self.max_cap);
        let new_mask = u64::try_from(new_cap - 1).unwrap_or(0);
        let mut grown = Vec::with_capacity(new_cap);
        grown.resize_with(new_cap, || None);
        for old in self.entries.drain(..).flatten() {
            let new_idx = usize::try_from(entry_hash(&old) & new_mask).unwrap_or(0);
            grown[new_idx] = Some(old);
        }
        self.entries = grown;
    }
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Compile-time metadata for a contiguous projected-transition action group.
pub(super) struct ActionGroupSpec {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) group_id: u64,
    pub(super) read_slots: Vec<usize>,
    pub(super) prior_key_slots: Vec<usize>,
    pub(super) prior_excluded_slots: Vec<usize>,
    pub(super) min_ordinal: usize,
    pub(super) max_ordinal: usize,
}

type GroupEmission = (usize, Vec<(usize, Value)>);
type GroupEmissions = std::rc::Rc<[GroupEmission]>;

const INLINE_KEY_CAP: usize = 2;

/// Per-parent-state cache of `fast_hash_value(slots[s])` so multiple actions
/// probing `DirectCache` on the same parent state hash each variable at most once.
pub(super) struct SlotHashCache {
    valid_mask: u64,
    hashes: [u64; 16],
}

impl SlotHashCache {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            valid_mask: 0,
            hashes: [0; 16],
        }
    }

    #[inline]
    fn slot_hash(&mut self, slot: usize, val: &Value) -> u64 {
        if slot < self.hashes.len() {
            let bit = 1_u64 << slot;
            if (self.valid_mask & bit) != 0 {
                return self.hashes[slot];
            }
            let h = fast_hash_value(val);
            self.hashes[slot] = h;
            self.valid_mask |= bit;
            h
        } else {
            fast_hash_value(val)
        }
    }
}

enum CacheKey {
    U8 {
        packer_id: u64,
        packed: u64,
    },
    U16 {
        packer_id: u64,
        packed: u64,
    },
    Inline {
        len: u8,
        vals: [Value; INLINE_KEY_CAP],
    },
    Values(Box<[Value]>),
}

#[derive(Clone, Copy)]
enum PackedProbe {
    U8(u64, u64),
    U16(u64, u64),
}

#[inline]
fn pack_u8_key(read_slots: &[usize], row: &[u8]) -> Option<u64> {
    if read_slots.len() > 8 {
        return None;
    }
    let mut packed = 0_u64;
    for (i, &s) in read_slots.iter().enumerate() {
        packed |= u64::from(*row.get(s)?) << (i * 8);
    }
    Some(packed)
}

#[inline]
fn pack_u16_key(read_slots: &[usize], row: &[u16]) -> Option<u64> {
    if read_slots.len() > 4 {
        return None;
    }
    let mut packed = 0_u64;
    for (i, &s) in read_slots.iter().enumerate() {
        packed |= u64::from(*row.get(s)?) << (i * 16);
    }
    Some(packed)
}

#[inline]
const fn hash_packed_key(id: u64, packer_id: u64, packed: u64, tag: u64) -> u64 {
    let mut h = packed
        .wrapping_add(id.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add(packer_id.wrapping_mul(0x94d0_49bb_1331_11eb))
        ^ tag;
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn compute_lookup_key(
    id: u64,
    read_slots: &[usize],
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: Option<&mut SlotHashCache>,
) -> Option<(u64, Option<PackedProbe>)> {
    match packed_row {
        Some((packer_id, crate::environment::PackedRow::U8(row))) => {
            if let Some(packed) = pack_u8_key(read_slots, row) {
                return Some((
                    hash_packed_key(id, packer_id, packed, 0),
                    Some(PackedProbe::U8(packer_id, packed)),
                ));
            }
        }
        Some((packer_id, crate::environment::PackedRow::U16(row))) => {
            if let Some(packed) = pack_u16_key(read_slots, row) {
                return Some((
                    hash_packed_key(id, packer_id, packed, 0x517c_c1b7_2722_0a95),
                    Some(PackedProbe::U16(packer_id, packed)),
                ));
            }
        }
        None => {}
    }
    Some((hash_cache_key(id, read_slots, slots, slot_hashes)?, None))
}

#[inline]
fn values_key_matches(keys: &[Value], read_slots: &[usize], slots: &[Option<Value>]) -> bool {
    if keys.len() != read_slots.len() {
        return false;
    }
    for (cached_val, &slot) in keys.iter().zip(read_slots.iter()) {
        let Some(current) = slots.get(slot).and_then(Option::as_ref) else {
            return false;
        };
        if !cached_val.ptr_eq(current) && !cached_val.same_representation(current) {
            return false;
        }
    }
    true
}

#[inline]
fn cache_key_matches(
    key: &CacheKey,
    probe: Option<PackedProbe>,
    read_slots: &[usize],
    slots: &[Option<Value>],
) -> bool {
    match (key, probe) {
        (CacheKey::U8 { packer_id, packed }, Some(PackedProbe::U8(pid, p)))
        | (CacheKey::U16 { packer_id, packed }, Some(PackedProbe::U16(pid, p))) => {
            *packer_id == pid && *packed == p
        }
        (CacheKey::Inline { len, vals }, None) => {
            values_key_matches(&vals[..usize::from(*len)], read_slots, slots)
        }
        (CacheKey::Values(keys), None) => values_key_matches(keys, read_slots, slots),
        _ => false,
    }
}

fn capture_cache_key(
    id: u64,
    read_slots: &[usize],
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: Option<&mut SlotHashCache>,
) -> Option<(u64, CacheKey)> {
    match packed_row {
        Some((packer_id, crate::environment::PackedRow::U8(row))) => {
            if let Some(packed) = pack_u8_key(read_slots, row) {
                return Some((
                    hash_packed_key(id, packer_id, packed, 0),
                    CacheKey::U8 { packer_id, packed },
                ));
            }
        }
        Some((packer_id, crate::environment::PackedRow::U16(row))) => {
            if let Some(packed) = pack_u16_key(read_slots, row) {
                return Some((
                    hash_packed_key(id, packer_id, packed, 0x517c_c1b7_2722_0a95),
                    CacheKey::U16 { packer_id, packed },
                ));
            }
        }
        None => {}
    }
    let key_hash = hash_cache_key(id, read_slots, slots, slot_hashes)?;
    if read_slots.len() <= INLINE_KEY_CAP {
        let mut vals = [Value::bool(false), Value::bool(false)];
        for (dst, &s) in vals.iter_mut().zip(read_slots.iter()) {
            *dst = slots.get(s)?.as_ref()?.clone();
        }
        let len = u8::try_from(read_slots.len()).ok()?;
        return Some((key_hash, CacheKey::Inline { len, vals }));
    }
    let mut keys = Vec::with_capacity(read_slots.len());
    for &s in read_slots {
        keys.push(slots.get(s)?.as_ref()?.clone());
    }
    Some((key_hash, CacheKey::Values(keys.into_boxed_slice())))
}

pub(crate) struct GroupCacheEntry {
    group_id: u64,
    key_hash: u64,
    key: CacheKey,
    emitted: GroupEmissions,
}

/// Compile-time metadata enabling memoization for a pure zero-arg global operator.
#[derive(Clone, Debug)]
pub(crate) struct PureOpCacheSpec {
    op_id: u64,
    read_slots: Box<[usize]>,
}

/// Compile-time metadata enabling memoization for a pure 1..=3 value-arg global operator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PureCallSpec {
    pub(crate) op_id: u64,
    pub(crate) arity: u8,
    pub(crate) state_independent: bool,
}

pub(crate) struct PureCallCacheEntry {
    op_id: u64,
    key_hash: u64,
    arity: u8,
    args: [Value; 3],
    value: Value,
    work_cost: usize,
}

pub(crate) struct GlobalOpCacheEntry {
    op_id: u64,
    key_hash: u64,
    key: CacheKey,
    value: Value,
    work_cost: usize,
}

/// Compile-time metadata enabling memoization for a `CompiledBody::Direct` action.
pub(super) struct DirectCacheSpec {
    pub(super) action_id: u64,
    pub(super) read_slots: Vec<usize>,
}

pub(crate) struct CacheEntry {
    action_id: u64,
    key_hash: u64,
    key: CacheKey,
    result: Option<std::rc::Rc<[(usize, Value)]>>,
}

/// Cached outcome of a single-action `Direct` cache lookup.
pub(super) enum DirectCacheHit {
    /// Cached guard/body rejection (no successor emitted).
    Rejected,
    /// Cached successor delta slice, shared via worker-local `Rc`.
    Updates(std::rc::Rc<[(usize, Value)]>),
}

impl DirectCacheHit {
    #[inline]
    pub(super) fn updates(&self) -> Option<&[(usize, Value)]> {
        match self {
            Self::Rejected => None,
            Self::Updates(rc) => Some(rc),
        }
    }
}

pub(crate) struct GuardCacheEntry {
    action_id: u64,
    key_hash: u64,
    key: CacheKey,
    passed: bool,
}

fn expr_worth_memoizing(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::Prefix { operand: inner, .. } => {
            matches!(
                &expr.kind,
                ExprKind::Prefix { operator, .. }
                    if matches!(operator.kind, OperatorKind::PowerSet | OperatorKind::BigUnion)
            ) || expr_worth_memoizing(inner)
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_worth_memoizing(condition)
                || expr_worth_memoizing(then_branch)
                || expr_worth_memoizing(else_branch)
        }
        ExprKind::Binary {
            operator,
            left,
            right,
        } => {
            matches!(operator.kind, OperatorKind::Concat)
                || expr_worth_memoizing(left)
                || expr_worth_memoizing(right)
        }
        ExprKind::Index { target, arguments } => {
            expr_worth_memoizing(target) || arguments.iter().any(expr_worth_memoizing)
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items.iter().any(expr_worth_memoizing),
        ExprKind::Record(fields) => fields.iter().any(|f| expr_worth_memoizing(&f.value)),
        ExprKind::GlobalCall { name, .. } | ExprKind::Call { name, .. } => {
            !matches!(name.text, "Len" | "Head" | "Tail")
        }
        ExprKind::Let { .. }
        | ExprKind::Quantifier { .. }
        | ExprKind::SetFilter { .. }
        | ExprKind::SetMap { .. }
        | ExprKind::Function { .. }
        | ExprKind::Choose { .. }
        | ExprKind::Case { .. } => true,
        _ => false,
    }
}

/// Analyze a 1..=3 value-argument global operator closure (including `RECURSIVE`)
/// for pure call memoization. Returns `(is_pure, state_independent, pure_call_spec)`.
pub(crate) fn analyze_pure_call_op<'ast, 'src>(
    closure: &crate::environment::OperatorClosure<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> (bool, bool, Option<PureCallSpec>) {
    match closure.target {
        Target::Builtin(builtin) => {
            let pure = !matches!(
                builtin,
                crate::Builtin::Print
                    | crate::Builtin::PrintT
                    | crate::Builtin::Assert
                    | crate::Builtin::TlcGet
                    | crate::Builtin::Unsupported(..)
            );
            return (pure, pure, None);
        }
        Target::Function { bounds, body } => {
            return analyze_pure_function_reads(closure, bounds, body, env)
                .map_or((false, false, None), |mask| (true, mask == 0, None));
        }
        Target::Definition { .. } => {}
    }
    let Target::Definition { parameters, body } = closure.target else {
        return (false, false, None);
    };
    if !closure.scope.is_empty() {
        return (false, false, None);
    }
    let mut locals = HashSet::new();
    for param in parameters.iter() {
        let crate::Parameter::Value(name) = param else {
            return (false, false, None);
        };
        locals.insert(name);
    }
    let mut mask = 0_u64;
    let mut visiting = HashSet::new();
    visiting.insert(std::ptr::from_ref(body).addr());
    let mut ctx = ReadCtx {
        env,
        scope: &closure.scope,
        mask: &mut mask,
        visiting: &mut visiting,
    };
    if !collect_expr_reads(body, &mut ctx, &mut locals, 0) {
        return (false, false, None);
    }
    let state_independent = mask == 0;
    let arity = parameters.len();
    if !(1..=3).contains(&arity) || !expr_worth_memoizing(body) {
        return (true, state_independent, None);
    }
    let Ok(arity_u8) = u8::try_from(arity) else {
        return (true, state_independent, None);
    };
    (
        true,
        state_independent,
        Some(PureCallSpec {
            op_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            arity: arity_u8,
            state_independent,
        }),
    )
}

#[inline]
pub(crate) fn hash_pure_call_args(op_id: u64, args: &[Value]) -> u64 {
    let mut h = op_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for arg in args {
        h = (h.rotate_left(5) ^ fast_hash_value(arg)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

#[inline]
pub(crate) fn pure_call_args_match(cached: &[Value], args: &[Value]) -> bool {
    for (a, b) in cached.iter().zip(args.iter()) {
        if !a.ptr_eq(b) && !a.same_representation(b) {
            return false;
        }
    }
    true
}

pub(crate) struct DeferredEnumCacheEntry {
    hash: u64,
    field: Option<String>,
    domain: Option<Value>,
    range: Value,
    items: std::sync::Arc<[Value]>,
}

const DEFERRED_ENUM_CACHE_SIZE: usize = 64;
const DEFERRED_ENUM_CACHE_MASK: u64 = 63;

fn deferred_enum_hash(field: Option<&str>, domain: Option<&Value>, range: &Value) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95_u64;
    if let Some(name) = field {
        for &b in name.as_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    if let Some(dom) = domain {
        h = (h.rotate_left(7) ^ fast_hash_value(dom)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    h = (h.rotate_left(7) ^ fast_hash_value(range)).wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^ (h >> 32)
}

#[inline]
fn opt_val_eq(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.ptr_eq(y) || x.same_representation(y),
        _ => false,
    }
}

pub(crate) fn lookup_deferred_enum(
    field: Option<&str>,
    domain: Option<&Value>,
    range: &Value,
) -> Option<std::sync::Arc<[Value]>> {
    let hash = deferred_enum_hash(field, domain, range);
    let idx = usize::try_from(hash & DEFERRED_ENUM_CACHE_MASK).unwrap_or(0);
    crate::worker_caches::with(|caches| {
        let table = caches.deferred_enum_cache.borrow();
        let entry = table.get(idx)?.as_ref()?;
        if entry.hash != hash
            || entry.field.as_deref() != field
            || !opt_val_eq(entry.domain.as_ref(), domain)
            || (!entry.range.ptr_eq(range) && !entry.range.same_representation(range))
        {
            return None;
        }
        Some(std::sync::Arc::clone(&entry.items))
    })
}

pub(crate) fn store_deferred_enum(
    field: Option<&str>,
    domain: Option<&Value>,
    range: &Value,
    items: std::sync::Arc<[Value]>,
) {
    let hash = deferred_enum_hash(field, domain, range);
    let idx = usize::try_from(hash & DEFERRED_ENUM_CACHE_MASK).unwrap_or(0);
    let entry = DeferredEnumCacheEntry {
        hash,
        field: field.map(str::to_owned),
        domain: domain.cloned(),
        range: range.clone(),
        items,
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.deferred_enum_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(DEFERRED_ENUM_CACHE_SIZE, || None);
        }
        table[idx] = Some(entry);
    });
}

/// Probe the worker-local cross-state cache for a pure state-independent 1..=3 arg call.
#[inline]
pub(crate) fn lookup_pure_call(
    op_id: u64,
    key_hash: u64,
    args: &[Value],
) -> Option<(Value, usize)> {
    let arity = u8::try_from(args.len()).ok()?;
    crate::worker_caches::with(|caches| {
        let table = caches.pure_call_cache.borrow();
        let entry = table.get(key_hash)?;
        if entry.op_id != op_id || entry.key_hash != key_hash || entry.arity != arity {
            return None;
        }
        if !pure_call_args_match(&entry.args[..args.len()], args) {
            return None;
        }
        Some((entry.value.clone(), entry.work_cost))
    })
}

/// Store a pure state-independent 1..=3 arg call result in the worker-local cache.
pub(crate) fn store_pure_call(
    op_id: u64,
    key_hash: u64,
    args: &[Value],
    value: Value,
    work_cost: usize,
) {
    let Ok(arity) = u8::try_from(args.len()) else {
        return;
    };
    let mut stored = [Value::bool(false), Value::bool(false), Value::bool(false)];
    for (dst, src) in stored.iter_mut().zip(args.iter()) {
        *dst = src.clone();
    }
    let entry = PureCallCacheEntry {
        op_id,
        key_hash,
        arity,
        args: stored,
        value,
        work_cost,
    };
    crate::worker_caches::with(|caches| {
        caches
            .pure_call_cache
            .borrow_mut()
            .insert(key_hash, entry, |e| e.key_hash);
    });
}

fn expr_is_nontrivial_op(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) => expr_is_nontrivial_op(inner),
        ExprKind::If { .. }
        | ExprKind::Case { .. }
        | ExprKind::Let { .. }
        | ExprKind::Junction { .. }
        | ExprKind::Quantifier { .. }
        | ExprKind::SetFilter { .. }
        | ExprKind::SetMap { .. }
        | ExprKind::Function { .. }
        | ExprKind::Choose { .. }
        | ExprKind::Except { .. }
        | ExprKind::Call { .. }
        | ExprKind::GlobalCall { .. }
        | ExprKind::Binary { .. }
        | ExprKind::Prefix { .. } => true,
        ExprKind::Tuple(items) | ExprKind::Set(items) => !items.is_empty(),
        ExprKind::Record(fields) => !fields.is_empty(),
        _ => false,
    }
}

fn analyze_pure_function_reads<'ast, 'src>(
    closure: &crate::environment::OperatorClosure<'ast, 'src>,
    bounds: &'ast [Bound<'src>],
    body: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
) -> Option<u64> {
    if !closure.scope.is_empty() {
        return None;
    }
    let mut mask = 0_u64;
    let mut locals = HashSet::new();
    let mut visiting = HashSet::new();
    visiting.insert(std::ptr::from_ref(body).addr());
    let mut ctx = ReadCtx {
        env,
        scope: &closure.scope,
        mask: &mut mask,
        visiting: &mut visiting,
    };
    collect_bounded_reads(bounds, body, &mut ctx, &mut locals, 0).then_some(mask)
}

fn build_pure_op_cache_spec(mask: u64) -> (bool, Option<PureOpCacheSpec>) {
    let count = usize::try_from(mask.count_ones()).unwrap_or(usize::MAX);
    if count == 0 || count > MAX_CACHED_READ_SLOTS {
        return (true, None);
    }
    let mut read_slots = Vec::with_capacity(count);
    for slot in 0..64 {
        if (mask & (1_u64 << slot)) != 0 {
            read_slots.push(slot);
        }
    }
    let spec = PureOpCacheSpec {
        op_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
        read_slots: read_slots.into_boxed_slice(),
    };
    (true, Some(spec))
}

/// Analyze a zero-argument global operator closure for per-state and cross-state
/// pure memoization. Returns `(is_pure_state_op, cross_state_spec)`.
pub(crate) fn analyze_pure_state_op<'ast, 'src>(
    closure: &crate::environment::OperatorClosure<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> (bool, Option<PureOpCacheSpec>) {
    match closure.target {
        Target::Function { bounds, body } => {
            analyze_pure_function_reads(closure, bounds, body, env)
                .map_or((false, None), build_pure_op_cache_spec)
        }
        Target::Definition { parameters, body } => {
            if parameters.len() != 0 || !closure.scope.is_empty() || !expr_is_nontrivial_op(body) {
                return (false, None);
            }
            let mut mask = 0_u64;
            let mut locals = HashSet::new();
            let mut visiting = HashSet::new();
            visiting.insert(std::ptr::from_ref(body).addr());
            let mut ctx = ReadCtx {
                env,
                scope: &closure.scope,
                mask: &mut mask,
                visiting: &mut visiting,
            };
            if !collect_expr_reads(body, &mut ctx, &mut locals, 0) {
                return (false, None);
            }
            build_pure_op_cache_spec(mask)
        }
        Target::Builtin(_) => (false, None),
    }
}

/// Probe the worker-local cache for a pure zero-arg global operator.
#[inline]
pub(crate) fn lookup_global_op(
    spec: &PureOpCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
) -> Option<(Value, usize)> {
    let (key_hash, u8_probe) =
        compute_lookup_key(spec.op_id, &spec.read_slots, slots, packed_row, None)?;
    crate::worker_caches::with(|caches| {
        let table = caches.global_op_cache.borrow();
        let entry = table.get(key_hash)?;
        if entry.op_id != spec.op_id || entry.key_hash != key_hash {
            return None;
        }
        if !cache_key_matches(&entry.key, u8_probe, &spec.read_slots, slots) {
            return None;
        }
        Some((entry.value.clone(), entry.work_cost))
    })
}

/// Store a pure, effect-free zero-arg global operator result in the worker-local cache.
pub(crate) fn store_global_op(
    spec: &PureOpCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    value: Value,
    work_cost: usize,
) {
    let Some((key_hash, key)) =
        capture_cache_key(spec.op_id, &spec.read_slots, slots, packed_row, None)
    else {
        return;
    };
    let entry = GlobalOpCacheEntry {
        op_id: spec.op_id,
        key_hash,
        key,
        value,
        work_cost,
    };
    crate::worker_caches::with(|caches| {
        caches
            .global_op_cache
            .borrow_mut()
            .insert(key_hash, entry, |e| e.key_hash);
    });
}

/// Analyze contiguous runs of pure `Direct` actions whose union of read slots
/// is strictly smaller than the full state, enabling projected-transition caching.
pub(super) fn analyze_action_groups<'ast, 'src>(
    actions: &[super::compiled::CompiledAction<'ast, 'src>],
    environment: &Environment<'ast, 'src>,
) -> Vec<ActionGroupSpec> {
    let num_vars = environment.variables.len();
    if num_vars < 4 || actions.len() < 2 {
        return Vec::new();
    }
    let masks: Vec<Option<u64>> = actions
        .iter()
        .map(|a| action_pure_read_mask(a, environment))
        .collect();
    let mut groups = Vec::new();
    let mut i = 0;
    while i < actions.len() {
        let end = actions[i].skip_on_false;
        if end - i >= 2 && end <= actions.len() {
            let mut union_mask = 0_u64;
            let mut all_pure = true;
            for &m in &masks[i..end] {
                if let Some(m) = m {
                    union_mask |= m;
                } else {
                    all_pure = false;
                    break;
                }
            }
            let count = usize::try_from(union_mask.count_ones()).unwrap_or(usize::MAX);
            if all_pure && count <= MAX_GROUP_READ_SLOTS && count + 2 <= num_vars {
                let (prior_key_slots, prior_excluded_slots) =
                    compute_prior_key_slots(&actions[i..end], union_mask, num_vars);
                if end - i < 4 && prior_excluded_slots.is_empty() {
                    i += 1;
                    continue;
                }
                let mut read_slots = Vec::new();
                for slot in 0..64 {
                    if (union_mask & (1_u64 << slot)) != 0 {
                        read_slots.push(slot);
                    }
                }
                let min_ordinal = actions[i].action.ordinal;
                let max_ordinal = actions[end - 1].action.ordinal + 1;
                debug_assert!(
                    actions[i..end]
                        .windows(2)
                        .all(|w| w[0].action.ordinal <= w[1].action.ordinal),
                    "compiled action ordinals must be non-decreasing within an action group"
                );
                groups.push(ActionGroupSpec {
                    start: i,
                    end,
                    group_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
                    read_slots,
                    prior_key_slots,
                    prior_excluded_slots,
                    min_ordinal,
                    max_ordinal,
                });
                i = end;
                continue;
            }
        }
        i += 1;
    }
    groups
}

fn collect_common_written(ops: &[DirectOp<'_, '_>]) -> Option<u64> {
    let mut written = 0_u64;
    for op in ops {
        match op {
            DirectOp::Assign {
                slot,
                reads_primed: false,
                ..
            }
            | DirectOp::UnionSingleton { slot, .. }
                if *slot < 64 =>
            {
                written |= 1_u64 << *slot;
            }
            DirectOp::Guard(_) => {}
            DirectOp::Let(let_op) => {
                written |= collect_common_written(&let_op.ops)?;
            }
            DirectOp::If(if_op) => {
                let then_written = collect_common_written(&if_op.then_ops)?;
                let else_written = collect_common_written(&if_op.else_ops)?;
                written |= then_written & else_written;
            }
            DirectOp::Case(case_op) => {
                let mut common = u64::MAX;
                for arm in &case_op.arms {
                    common &= collect_common_written(&arm.ops)?;
                }
                if let Some(other) = &case_op.other {
                    common &= collect_common_written(other)?;
                }
                written |= common;
            }
            DirectOp::Call(call_op) => {
                written |= collect_common_written(&call_op.ops)?;
            }
            _ => return None,
        }
    }
    Some(written)
}

fn compute_prior_key_slots(
    actions: &[super::compiled::CompiledAction<'_, '_>],
    read_mask: u64,
    num_vars: usize,
) -> (Vec<usize>, Vec<usize>) {
    if num_vars >= 64 {
        return (Vec::new(), Vec::new());
    }
    let mut common_written = u64::MAX;
    for action in actions {
        let super::compiled::CompiledBody::Direct { ops, .. } = &action.body else {
            return (Vec::new(), Vec::new());
        };
        let Some(written) = collect_common_written(ops) else {
            return (Vec::new(), Vec::new());
        };
        common_written &= written;
    }
    let excluded_mask = common_written & !read_mask;
    if excluded_mask == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut key_slots = Vec::new();
    let mut excluded_slots = Vec::new();
    for slot in 0..num_vars {
        if (excluded_mask & (1_u64 << slot)) != 0 {
            excluded_slots.push(slot);
        } else {
            key_slots.push(slot);
        }
    }
    (key_slots, excluded_slots)
}

fn action_pure_read_mask<'ast, 'src>(
    action: &super::compiled::CompiledAction<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
) -> Option<u64> {
    let super::compiled::CompiledBody::Direct { ops, .. } = &action.body else {
        return None;
    };
    let mut mask = 0_u64;
    let mut locals = HashSet::new();
    let mut visiting = HashSet::new();
    let mut ctx = ReadCtx {
        env: environment,
        scope: &action.scope,
        mask: &mut mask,
        visiting: &mut visiting,
    };
    if let Some(guard) = &action.leading_guard
        && !collect_expr_reads(guard.expr, &mut ctx, &mut locals, 0)
    {
        return None;
    }
    if !collect_ops_reads(ops, &mut ctx, &mut locals, 0) {
        return None;
    }
    Some(mask)
}

pub(super) fn lookup_group_in<R>(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &ActionGroupSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
    mut emit: impl FnMut(usize, &[(usize, Value)]) -> std::ops::ControlFlow<R>,
) -> Option<std::ops::ControlFlow<R>> {
    let (key_hash, u8_probe) = compute_lookup_key(
        spec.group_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    )?;
    let emitted = {
        let table = caches.group_cache.try_borrow().ok()?;
        let entry = table.get(key_hash)?;
        if entry.group_id != spec.group_id
            || entry.key_hash != key_hash
            || !cache_key_matches(&entry.key, u8_probe, &spec.read_slots, slots)
        {
            return None;
        }
        std::rc::Rc::clone(&entry.emitted)
    };
    for (action_idx, updates) in emitted.iter() {
        if let std::ops::ControlFlow::Break(val) = emit(*action_idx, updates) {
            return Some(std::ops::ControlFlow::Break(val));
        }
    }
    Some(std::ops::ControlFlow::Continue(()))
}

pub(super) fn store_group_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &ActionGroupSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
    emitted: Vec<(usize, Vec<(usize, Value)>)>,
) {
    let Some((key_hash, key)) = capture_cache_key(
        spec.group_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    ) else {
        return;
    };
    let entry = GroupCacheEntry {
        group_id: spec.group_id,
        key_hash,
        key,
        emitted: std::rc::Rc::from(emitted),
    };
    if let Ok(mut table) = caches.group_cache.try_borrow_mut() {
        table.insert(key_hash, entry, |e| e.key_hash);
    }
}

/// Analyze `ops` and return a [`DirectCacheSpec`] when the action has at least
/// one non-fast AST op and reads at most [`MAX_CACHED_READ_SLOTS`] state slots.
pub(super) fn analyze_direct_cache<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<DirectCacheSpec> {
    if !ops_need_eval(ops) {
        return None;
    }
    let mut mask = 0_u64;
    let mut locals = HashSet::new();
    let mut visiting = HashSet::new();
    let mut ctx = ReadCtx {
        env: environment,
        scope,
        mask: &mut mask,
        visiting: &mut visiting,
    };
    if !collect_ops_reads(ops, &mut ctx, &mut locals, 0) {
        return None;
    }
    let mut read_slots = Vec::new();
    for slot in 0..64 {
        if (mask & (1_u64 << slot)) != 0 {
            read_slots.push(slot);
        }
    }
    if read_slots.len() > MAX_CACHED_READ_SLOTS {
        return None;
    }
    let action_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
    Some(DirectCacheSpec {
        action_id,
        read_slots,
    })
}

fn guard_worth_caching(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) | ExprKind::Prefix { operand: inner, .. } => {
            guard_worth_caching(inner)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            matches!(
                operator.kind,
                OperatorKind::In
                    | OperatorKind::NotIn
                    | OperatorKind::Subset
                    | OperatorKind::Union
                    | OperatorKind::Intersect
                    | OperatorKind::SetDifference
            ) || guard_worth_caching(left)
                || guard_worth_caching(right)
        }
        ExprKind::Quantifier { .. }
        | ExprKind::SetFilter { .. }
        | ExprKind::SetMap { .. }
        | ExprKind::Call { .. }
        | ExprKind::GlobalCall { .. } => true,
        _ => false,
    }
}

/// Analyze a non-fast leading guard expression and return a [`DirectCacheSpec`]
/// when it is pure, reads at most [`MAX_CACHED_READ_SLOTS`] state slots, and either
/// reads a single slot (eligible for dense dict-ID tri-state memoization) or is non-trivial.
pub(super) fn analyze_guard_cache<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> Option<DirectCacheSpec> {
    let mut mask = 0_u64;
    let mut locals = HashSet::new();
    let mut visiting = HashSet::new();
    let mut ctx = ReadCtx {
        env: environment,
        scope,
        mask: &mut mask,
        visiting: &mut visiting,
    };
    if !collect_expr_reads(expr, &mut ctx, &mut locals, 0) {
        return None;
    }
    let mut read_slots = Vec::new();
    for slot in 0..64 {
        if (mask & (1_u64 << slot)) != 0 {
            read_slots.push(slot);
        }
    }
    if read_slots.is_empty() || read_slots.len() > MAX_CACHED_READ_SLOTS {
        return None;
    }
    if read_slots.len() > 1 && !guard_worth_caching(expr) {
        return None;
    }
    let action_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
    Some(DirectCacheSpec {
        action_id,
        read_slots,
    })
}

/// Probe the worker-local guard cache for a boolean guard outcome.
#[inline]
pub(super) fn lookup_bool_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &DirectCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
) -> Option<bool> {
    let (key_hash, u8_probe) = compute_lookup_key(
        spec.action_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    )?;
    let table = caches.guard_cache.borrow();
    let entry = table.get(key_hash)?;
    if entry.action_id != spec.action_id
        || entry.key_hash != key_hash
        || !cache_key_matches(&entry.key, u8_probe, &spec.read_slots, slots)
    {
        return None;
    }
    Some(entry.passed)
}

/// Store a pure, effect-free boolean guard outcome in the worker-local guard cache.
#[inline]
pub(super) fn store_bool_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &DirectCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
    passed: bool,
) {
    let Some((key_hash, key)) = capture_cache_key(
        spec.action_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    ) else {
        return;
    };
    let entry = GuardCacheEntry {
        action_id: spec.action_id,
        key_hash,
        key,
        passed,
    };
    caches
        .guard_cache
        .borrow_mut()
        .insert(key_hash, entry, |e| e.key_hash);
}

fn ops_need_eval(ops: &[DirectOp<'_, '_>]) -> bool {
    ops.iter().any(|op| match op {
        DirectOp::Guard(g) => g.kind.contains_expr(),
        DirectOp::Assign {
            fast, reads_primed, ..
        } => *reads_primed || matches!(fast, FastRhs::Expr),
        DirectOp::UnionSingleton { fast, .. } => matches!(fast, FastRhs::Expr),
        DirectOp::Let(let_op) => ops_need_eval(&let_op.ops),
        DirectOp::If(if_op) => {
            if_op.condition.kind.contains_expr()
                || ops_need_eval(&if_op.then_ops)
                || ops_need_eval(&if_op.else_ops)
        }
        DirectOp::Case(case_op) => {
            case_op.other.is_none()
                || case_op
                    .arms
                    .iter()
                    .any(|arm| arm.condition.kind.contains_expr() || ops_need_eval(&arm.ops))
                || case_op.other.as_deref().is_some_and(ops_need_eval)
        }
        _ => true,
    })
}

#[inline]
fn hash_cache_key(
    action_id: u64,
    read_slots: &[usize],
    slots: &[Option<Value>],
    mut slot_hashes: Option<&mut SlotHashCache>,
) -> Option<u64> {
    let mut h = action_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &s in read_slots {
        let val = slots.get(s)?.as_ref()?;
        let sh = match slot_hashes.as_deref_mut() {
            Some(cache) => cache.slot_hash(s, val),
            None => fast_hash_value(val),
        };
        h = (h.rotate_left(5) ^ sh).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    Some(h ^ (h >> 32))
}

pub(crate) const ADAPT_SIZE: usize = 1024;
const ADAPT_MASK: usize = ADAPT_SIZE - 1;

/// Adaptive gate for `DirectCache` when `packed_row` is `None` and the VM is active:
/// keeps the cache enabled for high-hit-rate actions (e.g. `MCLamportMutex`) while
/// bypassing low-hit-rate actions (e.g. `Raft`) after 128 warmup probes.
#[inline]
pub(super) fn should_use_unpacked_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    action_id: u64,
) -> bool {
    let idx = usize::try_from(action_id).unwrap_or(0) & ADAPT_MASK;
    let (id, probes, hits) = caches.adapt_unpacked.borrow()[idx];
    id != action_id || probes < 128 || hits.saturating_mul(2) >= probes
}

/// Record one unpacked `DirectCache` probe outcome for adaptive hit-rate tracking.
#[inline]
pub(super) fn record_unpacked_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    action_id: u64,
    hit: bool,
) {
    let idx = usize::try_from(action_id).unwrap_or(0) & ADAPT_MASK;
    let mut table = caches.adapt_unpacked.borrow_mut();
    let entry = &mut table[idx];
    if entry.0 != action_id {
        *entry = (action_id, 1, u32::from(hit));
    } else if entry.1 < 4096 {
        entry.1 += 1;
        entry.2 += u32::from(hit);
    }
}

/// Probe the worker-local cache without cloning cached `Value`s.
#[inline]
pub(super) fn lookup_rc_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &DirectCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
) -> Option<DirectCacheHit> {
    let (key_hash, u8_probe) = compute_lookup_key(
        spec.action_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    )?;
    let table = caches.direct_cache.borrow();
    let entry = table.get(key_hash)?;
    if entry.action_id != spec.action_id
        || entry.key_hash != key_hash
        || !cache_key_matches(&entry.key, u8_probe, &spec.read_slots, slots)
    {
        return None;
    }
    Some(match &entry.result {
        Some(cached_updates) => DirectCacheHit::Updates(std::rc::Rc::clone(cached_updates)),
        None => DirectCacheHit::Rejected,
    })
}

/// Store a pure, effect-free `Direct` action outcome in the worker-local cache.
#[inline]
pub(super) fn store_in(
    caches: &crate::worker_caches::WorkerCaches,
    spec: &DirectCacheSpec,
    slots: &[Option<Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    slot_hashes: &mut SlotHashCache,
    result: Option<&[(usize, Value)]>,
) {
    let Some((key_hash, key)) = capture_cache_key(
        spec.action_id,
        &spec.read_slots,
        slots,
        packed_row,
        Some(slot_hashes),
    ) else {
        return;
    };
    let entry = CacheEntry {
        action_id: spec.action_id,
        key_hash,
        key,
        result: result.map(std::rc::Rc::from),
    };
    caches
        .direct_cache
        .borrow_mut()
        .insert(key_hash, entry, |e| e.key_hash);
}

struct ReadCtx<'a, 'ast, 'src> {
    env: &'a Environment<'ast, 'src>,
    scope: &'a Scope<'ast, 'src>,
    mask: &'a mut u64,
    visiting: &'a mut HashSet<usize>,
}

fn collect_ops_reads<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    for op in ops {
        let ok = match op {
            DirectOp::Guard(g) => collect_expr_reads(g.expr, ctx, locals, depth),
            DirectOp::Assign { rhs, .. } => collect_expr_reads(rhs, ctx, locals, depth),
            DirectOp::UnionSingleton { slot, elem, .. } => {
                if *slot < 64 {
                    *ctx.mask |= 1_u64 << *slot;
                    collect_expr_reads(elem, ctx, locals, depth)
                } else {
                    false
                }
            }
            DirectOp::Let(let_op) => collect_let_reads(let_op, ctx, locals, depth),
            DirectOp::If(if_op) => {
                collect_expr_reads(if_op.condition.expr, ctx, locals, depth)
                    && collect_ops_reads(&if_op.then_ops, ctx, locals, depth)
                    && collect_ops_reads(&if_op.else_ops, ctx, locals, depth)
            }
            DirectOp::Case(case_op) => {
                case_op.arms.iter().all(|arm| {
                    collect_expr_reads(arm.condition.expr, ctx, locals, depth)
                        && collect_ops_reads(&arm.ops, ctx, locals, depth)
                }) && case_op
                    .other
                    .as_deref()
                    .is_none_or(|o| collect_ops_reads(o, ctx, locals, depth))
            }
            DirectOp::Call(call_op) => collect_direct_call_reads(call_op, ctx, locals, depth),
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn collect_direct_call_reads<'ast, 'src>(
    call_op: &super::compiled::DirectCall<'ast, 'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    let args_ok = call_op
        .arguments
        .iter()
        .all(|arg| collect_expr_reads(arg, ctx, locals, depth));
    let mut callee_locals = HashSet::new();
    let params_ok = call_op.parameters.iter().all(|p| match p {
        crate::Parameter::Value(name) => {
            callee_locals.insert(name);
            true
        }
        crate::Parameter::Operator { .. } => false,
    });
    let empty_scope = Scope::default();
    let mut callee_ctx = ReadCtx {
        env: ctx.env,
        scope: &empty_scope,
        mask: ctx.mask,
        visiting: ctx.visiting,
    };
    args_ok
        && params_ok
        && collect_ops_reads(&call_op.ops, &mut callee_ctx, &mut callee_locals, depth + 1)
}

fn collect_let_reads<'ast, 'src>(
    let_op: &super::compiled::DirectLet<'ast, 'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &HashSet<&'src str>,
    depth: usize,
) -> bool {
    let mut inner = locals.clone();
    let defs_ok = let_op.definitions.iter().all(|def| match &def.kind {
        tla_syntax::LocalDefinitionKind::Operator {
            name: tla_syntax::OperatorName::Named(name),
            parameters,
            body,
            ..
        } => {
            let mut def_locals = inner.clone();
            for p in parameters {
                let tla_syntax::OperatorName::Named(pname) = p.name else {
                    return false;
                };
                def_locals.insert(pname.text);
            }
            let ok = collect_expr_reads(body, ctx, &mut def_locals, depth);
            inner.insert(name.text);
            ok
        }
        tla_syntax::LocalDefinitionKind::Operator { .. }
        | tla_syntax::LocalDefinitionKind::Function { .. }
        | tla_syntax::LocalDefinitionKind::Recursive(_)
        | tla_syntax::LocalDefinitionKind::Instance { .. } => false,
    });
    defs_ok && collect_ops_reads(&let_op.ops, ctx, &mut inner, depth)
}

fn collect_expr_reads<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::At => true,
        ExprKind::StateRead { slot, .. } => {
            if *slot < 64 {
                *ctx.mask |= 1_u64 << *slot;
                true
            } else {
                false
            }
        }
        ExprKind::Identifier(_)
        | ExprKind::GlobalRead { .. }
        | ExprKind::GlobalCall { .. }
        | ExprKind::Call { .. } => collect_call_reads(expr, ctx, locals, depth),
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
            collect_expr_reads(inner, ctx, locals, depth)
        }
        ExprKind::Prefix { operator, operand } => {
            !matches!(
                operator.kind,
                OperatorKind::Unchanged
                    | OperatorKind::Enabled
                    | OperatorKind::Always
                    | OperatorKind::Eventually
            ) && collect_expr_reads(operand, ctx, locals, depth)
        }
        ExprKind::Postfix { operator, .. } if operator.kind == OperatorKind::Prime => false,
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind != OperatorKind::LeadsTo => {
            let op_ok = ctx.env.fast_binary(operator.kind).is_some()
                || ctx
                    .env
                    .operator(crate::operators::symbol(*operator))
                    .is_none_or(|closure| collect_closure_reads(closure, ctx, depth + 1));
            op_ok
                && collect_expr_reads(left, ctx, locals, depth)
                && collect_expr_reads(right, ctx, locals, depth)
        }
        ExprKind::Index { target, arguments } => {
            collect_expr_reads(target, ctx, locals, depth)
                && arguments
                    .iter()
                    .all(|arg| collect_expr_reads(arg, ctx, locals, depth))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .all(|item| collect_expr_reads(item, ctx, locals, depth)),
        _ => collect_compound_reads(expr, ctx, locals, depth),
    }
}

fn collect_call_reads<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::Identifier(name) => {
            if locals.contains(name) || ctx.env.constant(name).is_some() {
                return true;
            }
            if let Some(lookup) = ctx.scope.lookup(name) {
                return matches!(lookup, Lookup::Binding(Binding::Value(_)));
            }
            if let Some(slot) = ctx.env.variables.slot(name) {
                if slot < 64 {
                    *ctx.mask |= 1_u64 << slot;
                }
                return slot < 64;
            }
            ctx.env
                .operator(name)
                .is_some_and(|closure| collect_closure_reads(closure, ctx, depth + 1))
        }
        ExprKind::GlobalRead { name, slot } => {
            if ctx.scope.lookup(name).is_some() {
                return false;
            }
            if ctx.env.constant(name).is_some() {
                return true;
            }
            ctx.env
                .global_slot(name, *slot)
                .and_then(|binding| binding.operator.as_ref())
                .or_else(|| ctx.env.operator(name))
                .is_some_and(|closure| collect_closure_reads(closure, ctx, depth + 1))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => {
            ctx.scope.lookup(name.text).is_none()
                && arguments
                    .iter()
                    .all(|arg| collect_expr_reads(arg, ctx, locals, depth))
                && ctx
                    .env
                    .global_slot(name.text, *slot)
                    .and_then(|binding| binding.operator.as_ref())
                    .or_else(|| ctx.env.operator(name.text))
                    .is_some_and(|closure| collect_closure_reads(closure, ctx, depth + 1))
        }
        ExprKind::Call { name, arguments } => {
            arguments
                .iter()
                .all(|arg| collect_expr_reads(arg, ctx, locals, depth))
                && (locals.contains(name.text)
                    || (ctx.scope.lookup(name.text).is_none()
                        && ctx
                            .env
                            .operator(name.text)
                            .is_some_and(|closure| collect_closure_reads(closure, ctx, depth + 1))))
        }
        _ => false,
    }
}

fn collect_closure_reads<'ast, 'src>(
    closure: &crate::OperatorClosure<'ast, 'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    depth: usize,
) -> bool {
    if !closure.scope.is_empty() {
        return false;
    }
    match closure.target {
        Target::Definition { parameters, body } => {
            let key = std::ptr::from_ref(body).addr();
            if !ctx.visiting.insert(key) {
                return true;
            }
            let mut locals = HashSet::new();
            for param in parameters.iter() {
                if let crate::Parameter::Value(name) = param {
                    locals.insert(name);
                } else {
                    ctx.visiting.remove(&key);
                    return false;
                }
            }
            let mut callee_ctx = ReadCtx {
                env: ctx.env,
                scope: &closure.scope,
                mask: ctx.mask,
                visiting: ctx.visiting,
            };
            let ok = collect_expr_reads(body, &mut callee_ctx, &mut locals, depth);
            ctx.visiting.remove(&key);
            ok
        }
        Target::Builtin(builtin) => !matches!(
            builtin,
            crate::Builtin::Print
                | crate::Builtin::PrintT
                | crate::Builtin::Assert
                | crate::Builtin::TlcGet
                | crate::Builtin::Unsupported(..)
        ),
        Target::Function { bounds, body } => {
            let key = std::ptr::from_ref(body).addr();
            if !ctx.visiting.insert(key) {
                return true;
            }
            let mut locals = HashSet::new();
            let mut callee_ctx = ReadCtx {
                env: ctx.env,
                scope: &closure.scope,
                mask: ctx.mask,
                visiting: ctx.visiting,
            };
            let ok = collect_bounded_reads(bounds, body, &mut callee_ctx, &mut locals, depth);
            ctx.visiting.remove(&key);
            ok
        }
    }
}

fn collect_except_reads<'ast, 'src>(
    target: &'ast Expr<'src>,
    updates: &'ast [tla_syntax::ExceptUpdate<'src>],
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    collect_expr_reads(target, ctx, locals, depth)
        && updates.iter().all(|u| {
            u.selectors.iter().all(|sel| match sel {
                ExceptSelector::Field { .. } => true,
                ExceptSelector::Index { arguments, .. } => arguments
                    .iter()
                    .all(|a| collect_expr_reads(a, ctx, locals, depth)),
            }) && collect_expr_reads(&u.value, ctx, locals, depth)
        })
}

fn collect_compound_reads<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_expr_reads(condition, ctx, locals, depth)
                && collect_expr_reads(then_branch, ctx, locals, depth)
                && collect_expr_reads(else_branch, ctx, locals, depth)
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .all(|f| collect_expr_reads(&f.value, ctx, locals, depth)),
        ExprKind::Except { target, updates } => {
            collect_except_reads(target, updates, ctx, locals, depth)
        }
        ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body,
            ..
        }
        | ExprKind::Function { bounds, body }
        | ExprKind::SetMap {
            element: body,
            bounds,
        } => collect_bounded_reads(bounds, body, ctx, locals, depth),
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|item| collect_expr_reads(&item.operand, ctx, locals, depth)),
        ExprKind::Case { arms, other } => {
            arms.iter().all(|arm| {
                collect_expr_reads(&arm.condition, ctx, locals, depth)
                    && collect_expr_reads(&arm.value, ctx, locals, depth)
            }) && other
                .as_deref()
                .is_none_or(|o| collect_expr_reads(o, ctx, locals, depth))
        }
        ExprKind::Let { definitions, body } => {
            collect_let_expr_reads(definitions, body, ctx, locals, depth)
        }
        ExprKind::Choose {
            binder,
            domain: Some(domain),
            predicate,
        } => {
            collect_expr_reads(domain, ctx, locals, depth) && {
                let mut inner = locals.clone();
                insert_binder_names(binder, &mut inner);
                collect_expr_reads(predicate, ctx, &mut inner, depth)
            }
        }
        ExprKind::FunctionSet { domain, range } => {
            collect_expr_reads(domain, ctx, locals, depth)
                && collect_expr_reads(range, ctx, locals, depth)
        }
        ExprKind::CartesianProduct { factors, .. } => factors
            .iter()
            .all(|f| collect_expr_reads(f, ctx, locals, depth)),
        ExprKind::SetFilter {
            bound, predicate, ..
        } => collect_bounded_reads(std::slice::from_ref(bound), predicate, ctx, locals, depth),
        _ => false,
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

fn collect_let_expr_reads<'ast, 'src>(
    definitions: &'ast [tla_syntax::LocalDefinition<'src>],
    body: &'ast Expr<'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &HashSet<&'src str>,
    depth: usize,
) -> bool {
    let mut inner = locals.clone();
    for def in definitions {
        match &def.kind {
            tla_syntax::LocalDefinitionKind::Operator {
                name: tla_syntax::OperatorName::Named(name),
                parameters,
                body: def_body,
                ..
            } => {
                let mut def_locals = inner.clone();
                for p in parameters {
                    let tla_syntax::OperatorName::Named(pname) = p.name else {
                        return false;
                    };
                    def_locals.insert(pname.text);
                }
                if !collect_expr_reads(def_body, ctx, &mut def_locals, depth) {
                    return false;
                }
                inner.insert(name.text);
            }
            _ => return false,
        }
    }
    collect_expr_reads(body, ctx, &mut inner, depth)
}

fn collect_bounded_reads<'ast, 'src>(
    bounds: &'ast [Bound<'src>],
    body: &'ast Expr<'src>,
    ctx: &mut ReadCtx<'_, 'ast, 'src>,
    locals: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    let mut inner = locals.clone();
    for bound in bounds {
        if !collect_expr_reads(&bound.domain, ctx, locals, depth) {
            return false;
        }
        match &bound.binder {
            Binder::Names(names) | Binder::Tuple { names, .. } => {
                for n in names {
                    inner.insert(n.text);
                }
            }
        }
    }
    collect_expr_reads(body, ctx, &mut inner, depth)
}

#[cfg(test)]
mod tests {
    use super::DirectTable;

    #[test]
    fn direct_table_starts_small_grows_4x_and_rehashes() {
        let mut table: DirectTable<(u64, u32)> = DirectTable::new(4, 64);
        assert!(table.get(1).is_none());
        assert_eq!(table.entries.len(), 0);

        // First insert allocates init_cap = 4.
        table.insert(1, (1, 10), |e| e.0);
        assert_eq!(table.entries.len(), 4);
        assert_eq!(table.get(1), Some(&(1, 10)));

        // Fill up to init_cap stores; next store grows 4 -> 16 and preserves entries.
        table.insert(2, (2, 20), |e| e.0);
        table.insert(3, (3, 30), |e| e.0);
        table.insert(0, (0, 40), |e| e.0);
        assert_eq!(table.entries.len(), 4);

        table.insert(5, (5, 50), |e| e.0);
        assert_eq!(table.entries.len(), 16);
        assert_eq!(table.get(1), Some(&(1, 10)));
        assert_eq!(table.get(5), Some(&(5, 50)));

        table.clear();
        assert_eq!(table.entries.len(), 0);
        assert!(table.get(1).is_none());
    }
}
