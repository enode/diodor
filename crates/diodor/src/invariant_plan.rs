//! Pure state-slot read-mask analysis for incremental invariant checking.
//!
//! When a successor state is generated from a parent state that has already
//! satisfied all configured invariants, any pure invariant (or top-level
//! conjunction item of a pure invariant) whose read state-variable slots are
//! unchanged between parent and successor is guaranteed to evaluate to `TRUE`
//! with no side effects and can be skipped.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use diodor_model::{DeclarationId, DeclarationKind, Model, Predicate, PropertyCheck, Term};
use diodor_syntax::{
    Binder, Bound, ExceptSelector, Expr, ExprKind, LocalDefinitionKind, OperatorKind, OperatorName,
    QuantifierBindings, QuantifierKind,
};
use diodor_values::{Native, Value, fast_hash_value};

use crate::invariant_fast::{
    FastInvCheck, IncrementalVmCheck, compile_fast_inv_check, compile_fast_inv_check_in_env,
};

const MAX_CACHED_INVARIANT_SLOTS: usize = 8;
const INVARIANT_CACHE_MIN_SIZE: usize = 1024;
const INVARIANT_CACHE_MAX_SIZE: usize = 32768;

static NEXT_INVARIANT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

fn expr_worth_caching(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) => expr_worth_caching(inner),
        ExprKind::Let { body, .. } => expr_worth_caching(body),
        ExprKind::Prefix { operand, .. } => expr_worth_caching(operand),
        ExprKind::Quantifier { .. } | ExprKind::GlobalRead { .. } => true,
        ExprKind::Binary { operator, .. } => matches!(
            operator.kind,
            OperatorKind::In
                | OperatorKind::Subset
                | OperatorKind::SubsetEqual
                | OperatorKind::Equal
                | OperatorKind::NotEqual
                | OperatorKind::Implies
                | OperatorKind::Or
        ),
        _ => false,
    }
}

fn expr_is_implies(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Group(inner) => expr_is_implies(inner),
        ExprKind::Let { body, .. } => expr_is_implies(body),
        ExprKind::Binary { operator, .. } => operator.kind == OperatorKind::Implies,
        _ => false,
    }
}

/// Compile-time metadata enabling per-worker memoization of a pure invariant conjunct.
#[derive(Debug)]
pub(crate) struct InvariantCacheSpec {
    check_id: u64,
    read_slots: Vec<usize>,
}

enum CacheKeys {
    Single(Value),
    Multi(Box<[Value]>),
}

pub(crate) struct InvariantCacheEntry {
    check_id: u64,
    key_hash: u64,
    keys: CacheKeys,
}

fn build_cache_spec(read_mask: Option<u64>, max_slots: usize) -> Option<InvariantCacheSpec> {
    let mask = read_mask?;
    let count = usize::try_from(mask.count_ones()).unwrap_or(usize::MAX);
    if mask == 0 || count > max_slots || count > MAX_CACHED_INVARIANT_SLOTS {
        return None;
    }
    let mut read_slots = Vec::with_capacity(count);
    for slot in 0..64 {
        if (mask & (1_u64 << slot)) != 0 {
            read_slots.push(slot);
        }
    }
    Some(InvariantCacheSpec {
        check_id: NEXT_INVARIANT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
        read_slots,
    })
}

#[inline]
fn hash_invariant_key_by<'a>(
    check_id: u64,
    read_slots: &[usize],
    get: &impl Fn(usize) -> Option<&'a Value>,
) -> Option<u64> {
    let mut h = check_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &s in read_slots {
        let val = get(s)?;
        h = (h.rotate_left(5) ^ fast_hash_value(val)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    Some(h ^ (h >> 32))
}

#[inline]
fn inv_cache_slot(hash: u64, mask: usize) -> usize {
    let mask_u64 = u64::try_from(mask).unwrap_or(0);
    usize::try_from(hash & mask_u64).unwrap_or(0)
}

#[cold]
fn grow_invariant_cache(table: &mut Vec<Option<InvariantCacheEntry>>) {
    let new_len = (table.len() * 4).min(INVARIANT_CACHE_MAX_SIZE);
    let mask = new_len - 1;
    let mut next = Vec::new();
    next.resize_with(new_len, || None);
    for entry in table.drain(..).flatten() {
        let idx = inv_cache_slot(entry.key_hash, mask);
        next[idx] = Some(entry);
    }
    *table = next;
}

/// Probes the worker-local invariant cache for `spec` using `get`.
/// Returns `Ok(())` on a hit, or `Err(Some(key_hash))` on a miss so the caller
/// can store without re-hashing the read slots.
pub(crate) fn probe_invariant_cache_by<'a>(
    spec: &InvariantCacheSpec,
    get: impl Fn(usize) -> Option<&'a Value>,
) -> Result<(), Option<u64>> {
    let Some(key_hash) = hash_invariant_key_by(spec.check_id, &spec.read_slots, &get) else {
        return Err(None);
    };
    let hit = crate::worker_caches::with(|caches| {
        let table = caches.invariant_cache.borrow();
        if table.is_empty() {
            return false;
        }
        let idx = inv_cache_slot(key_hash, table.len() - 1);
        let Some(entry) = table.get(idx).and_then(Option::as_ref) else {
            return false;
        };
        if entry.check_id != spec.check_id || entry.key_hash != key_hash {
            return false;
        }
        match (&entry.keys, spec.read_slots.as_slice()) {
            (CacheKeys::Single(cached), &[slot]) => {
                get(slot).is_some_and(|cur| cached.same_representation(cur))
            }
            (CacheKeys::Multi(keys), slots) if keys.len() == slots.len() => {
                keys.iter().zip(slots.iter()).all(|(cached, &slot)| {
                    get(slot).is_some_and(|cur| cached.same_representation(cur))
                })
            }
            _ => false,
        }
    });
    if hit { Ok(()) } else { Err(Some(key_hash)) }
}

/// Returns `true` if this worker has already proved `spec` holds without effects
/// for the exact representations returned by `get`.
pub(crate) fn lookup_invariant_cache_by<'a>(
    spec: &InvariantCacheSpec,
    get: impl Fn(usize) -> Option<&'a Value>,
) -> bool {
    probe_invariant_cache_by(spec, get).is_ok()
}

/// Returns `true` if this worker has already proved `spec` holds without effects
/// for the exact representations in `slots[spec.read_slots]`.
pub(crate) fn lookup_invariant_cache(spec: &InvariantCacheSpec, slots: &[Option<Value>]) -> bool {
    lookup_invariant_cache_by(spec, |s| slots.get(s).and_then(Option::as_ref))
}

/// Records an effect-free passing evaluation of `spec` in the worker-local cache
/// using a precomputed `key_hash` and values fetched via `get`.
pub(crate) fn store_invariant_cache_hashed_by<'a>(
    spec: &InvariantCacheSpec,
    key_hash: u64,
    get: impl Fn(usize) -> Option<&'a Value>,
) {
    let keys = if let &[slot] = spec.read_slots.as_slice() {
        let Some(val) = get(slot) else {
            return;
        };
        CacheKeys::Single(val.clone())
    } else {
        let mut vec = Vec::with_capacity(spec.read_slots.len());
        for &s in &spec.read_slots {
            let Some(val) = get(s) else {
                return;
            };
            vec.push(val.clone());
        }
        CacheKeys::Multi(vec.into_boxed_slice())
    };
    let entry = InvariantCacheEntry {
        check_id: spec.check_id,
        key_hash,
        keys,
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.invariant_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(INVARIANT_CACHE_MIN_SIZE, || None);
            caches.invariant_cache_stores.set(1);
        } else if table.len() < INVARIANT_CACHE_MAX_SIZE {
            let stores = caches.invariant_cache_stores.get().saturating_add(1);
            caches.invariant_cache_stores.set(stores);
            if stores >= table.len() * 2 {
                grow_invariant_cache(&mut table);
            }
        }
        let idx = inv_cache_slot(key_hash, table.len() - 1);
        table[idx] = Some(entry);
    });
}

/// Records an effect-free passing evaluation of `spec` in the worker-local cache.
pub(crate) fn store_invariant_cache(spec: &InvariantCacheSpec, slots: &[Option<Value>]) {
    let get = |s: usize| slots.get(s).and_then(Option::as_ref);
    if let Some(key_hash) = hash_invariant_key_by(spec.check_id, &spec.read_slots, &get) {
        store_invariant_cache_hashed_by(spec, key_hash, get);
    }
}

/// Fast-path guard for an implication invariant `guard => consequent`.
#[derive(Debug)]
pub(crate) enum FastInvGuard {
    SlotBool {
        slot: usize,
        expected: bool,
    },
    SlotEqConst {
        slot: usize,
        value: Value,
        negate: bool,
    },
    SlotFieldEqConst {
        slot: usize,
        field: std::sync::Arc<str>,
        value: Value,
    },
    SlotIntGeConst {
        slot: usize,
        lo: i32,
    },
    SlotEqConstAndBool {
        eq_slot: usize,
        value: Value,
        bool_slot: usize,
    },
    Eval,
}

impl FastInvGuard {
    #[inline]
    pub(crate) fn eval_fast(&self, slots: &[Option<Value>], native: Native<'_>) -> Option<bool> {
        self.eval_fast_by(|slot| slots.get(slot).and_then(Option::as_ref), native)
    }

    #[inline]
    pub(crate) fn eval_fast_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> Option<bool> {
        match self {
            Self::SlotBool { slot, expected } => Some(get(*slot)?.as_bool()? == *expected),
            Self::SlotEqConst {
                slot,
                value,
                negate,
            } => {
                let cur = get(*slot)?;
                let eq = native.eq(cur, value).ok()?;
                Some(if *negate { !eq } else { eq })
            }
            Self::SlotFieldEqConst { slot, field, value } => {
                let rec = get(*slot)?;
                let fval = native.field(rec, field).ok()?;
                native.eq(fval, value).ok()
            }
            Self::SlotIntGeConst { slot, lo } => Some(get(*slot)?.as_int()? >= *lo),
            Self::SlotEqConstAndBool {
                eq_slot,
                value,
                bool_slot,
            } => {
                let cur = get(*eq_slot)?;
                if !native.eq(cur, value).ok()? {
                    return Some(false);
                }
                get(*bool_slot)?.as_bool()
            }
            Self::Eval => None,
        }
    }
}

const SINGLE_SLOT_U16_WORDS: usize = 1024;
const TWO_SLOT_U8_WORDS: usize = 1024;
const MULTI_SLOT_CACHE_SIZE: usize = 8192;
const MULTI_SLOT_CACHE_MASK: u64 = 8191;
pub(crate) const TL_CONS_U8_CACHE_SIZE: usize = 8192;
const TL_CONS_U8_CACHE_MASK: usize = TL_CONS_U8_CACHE_SIZE - 1;
const TL_CONS_U8_L2_PENDING_CAP: usize = 8192;

static NEXT_TL_CONS_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TlConsequentU8Cache {
    packer_id: u64,
    table: Vec<u64>,
}

impl TlConsequentU8Cache {
    pub(crate) const fn new() -> Self {
        Self {
            packer_id: 0,
            table: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.packer_id = 0;
        self.table.clear();
    }

    #[inline]
    fn pack_key(check_id: u16, slots: [u8; 4], row_u8: &[u8]) -> Option<u64> {
        let a = *row_u8.get(usize::from(slots[0]))?;
        let b = *row_u8.get(usize::from(slots[1]))?;
        let c = *row_u8.get(usize::from(slots[2]))?;
        let d = *row_u8.get(usize::from(slots[3]))?;
        Some(
            (1_u64 << 63)
                | (u64::from(check_id) << 32)
                | u64::from(a)
                | (u64::from(b) << 8)
                | (u64::from(c) << 16)
                | (u64::from(d) << 24),
        )
    }

    #[inline]
    pub(crate) fn slot_index(key: u64) -> usize {
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        usize::try_from(h >> 51).unwrap_or(0) & TL_CONS_U8_CACHE_MASK
    }
}

#[inline]
pub(crate) fn tl_consequent_u8_ok(
    packer_id: u64,
    check_id: u16,
    slots: [u8; 4],
    row_u8: &[u8],
) -> bool {
    let Some(key) = TlConsequentU8Cache::pack_key(check_id, slots, row_u8) else {
        return false;
    };
    let idx = TlConsequentU8Cache::slot_index(key);
    crate::worker_caches::with(|caches| {
        let cache = caches.tl_cons_u8_cache.borrow();
        if cache.packer_id == packer_id && cache.table.get(idx).copied() == Some(key) {
            return true;
        }
        caches
            .worker_tl_cons_l2
            .borrow()
            .snapshot
            .as_ref()
            .is_some_and(|s| s.packer_id == packer_id && s.table.get(idx).copied() == Some(key))
    })
}

#[inline]
pub(crate) fn tl_mark_consequent_u8_ok(
    packer_id: u64,
    check_id: u16,
    slots: [u8; 4],
    row_u8: &[u8],
) {
    let Some(key) = TlConsequentU8Cache::pack_key(check_id, slots, row_u8) else {
        return;
    };
    let idx = TlConsequentU8Cache::slot_index(key);
    crate::worker_caches::with(|caches| {
        let mut cache = caches.tl_cons_u8_cache.borrow_mut();
        if cache.packer_id != packer_id {
            cache.packer_id = packer_id;
            if cache.table.is_empty() {
                cache.table.resize(TL_CONS_U8_CACHE_SIZE, 0);
            } else {
                cache.table.fill(0);
            }
        }
        cache.table[idx] = key;
        let mut w = caches.worker_tl_cons_l2.borrow_mut();
        if w.in_parallel_layer {
            if w.pending_packer_id != packer_id {
                w.pending_packer_id = packer_id;
                w.pending.clear();
            }
            if w.pending.len() < TL_CONS_U8_L2_PENDING_CAP {
                w.pending.push(key);
            }
        }
    });
}

fn alloc_atomic_table(len: usize) -> Box<[AtomicU64]> {
    let table: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
    table.into_boxed_slice()
}

/// 65,536-bit (8 KiB) lock-free bitmap of `u16` dictionary IDs for a single state slot.
///
/// When probed with `u8` rows, only the first 4 words (32 bytes) are touched.
#[derive(Debug)]
pub(crate) struct SingleSlotU16Bitmap {
    slot: usize,
    bits: Box<[AtomicU64; SINGLE_SLOT_U16_WORDS]>,
}

impl SingleSlotU16Bitmap {
    fn new(slot: usize) -> Self {
        Self {
            slot,
            bits: Box::new(std::array::from_fn(|_| AtomicU64::new(0))),
        }
    }

    fn from_guard(guard: &FastInvGuard) -> Option<Self> {
        let slot = match *guard {
            FastInvGuard::SlotBool { slot, .. }
            | FastInvGuard::SlotEqConst { slot, .. }
            | FastInvGuard::SlotFieldEqConst { slot, .. }
            | FastInvGuard::SlotIntGeConst { slot, .. } => slot,
            FastInvGuard::SlotEqConstAndBool { .. } | FastInvGuard::Eval => return None,
        };
        Some(Self::new(slot))
    }

    #[inline]
    fn is_bit_set(&self, idx: usize) -> bool {
        let bit = 1_u64 << (idx & 63);
        (self.bits[idx >> 6].load(Ordering::Relaxed) & bit) != 0
    }

    #[inline]
    fn mark_bit(&self, idx: usize) {
        let word = &self.bits[idx >> 6];
        let bit = 1_u64 << (idx & 63);
        if (word.load(Ordering::Relaxed) & bit) == 0 {
            word.fetch_or(bit, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn is_set(&self, row_u8: &[u8]) -> bool {
        row_u8
            .get(self.slot)
            .is_some_and(|&id| self.is_bit_set(usize::from(id)))
    }

    #[inline]
    pub(crate) fn mark(&self, row_u8: &[u8]) {
        if let Some(&id) = row_u8.get(self.slot) {
            self.mark_bit(usize::from(id));
        }
    }

    #[inline]
    pub(crate) fn is_set_u32(&self, row_u32: &[u32]) -> bool {
        row_u32
            .get(self.slot)
            .and_then(|&id| u16::try_from(id).ok())
            .is_some_and(|id| self.is_bit_set(usize::from(id)))
    }

    #[inline]
    pub(crate) fn mark_u32(&self, row_u32: &[u32]) {
        if let Some(id) = row_u32
            .get(self.slot)
            .and_then(|&id| u16::try_from(id).ok())
        {
            self.mark_bit(usize::from(id));
        }
    }
}

/// Lock-free direct-mapped cache of passing dictionary-ID tuples for pure
/// invariants reading `3..=7` state slots.
///
/// Key encoding (0 = empty, bit 63 = non-empty sentinel):
/// - bit 62 = 0: all `len` slots fit in `u8` (packed at `i * 8`).
/// - bit 62 = 1, `len == 3`: three 20-bit IDs (`< 1,048,576` each).
/// - bit 62 = 1, `len == 4..=6`: `len`-bit `wide_mask` in bits `(62 - len)..62`
///   marks `u16` vs `u8` slots packed tightly in the low bits (and for `len == 4`,
///   `wide_mask == 0` encodes four 14-bit IDs `< 16,384`).
#[derive(Debug)]
pub(crate) struct MultiSlotPackedCache {
    slots: [u8; 7],
    len: u8,
    table: Box<[AtomicU64]>,
}

impl MultiSlotPackedCache {
    fn from_mask(mask: u64) -> Option<Self> {
        let count = mask.count_ones();
        if !(3..=7).contains(&count) {
            return None;
        }
        let mut slots = [0_u8; 7];
        let mut len = 0_usize;
        let mut remaining = mask;
        while remaining != 0 {
            let slot = u8::try_from(remaining.trailing_zeros()).ok()?;
            slots[len] = slot;
            len += 1;
            remaining &= remaining - 1;
        }
        Some(Self {
            slots,
            len: u8::try_from(len).ok()?,
            table: alloc_atomic_table(MULTI_SLOT_CACHE_SIZE),
        })
    }

    #[inline]
    fn pack_key_u8(&self, row_u8: &[u8]) -> Option<u64> {
        let mut key = 1_u64 << 63;
        for (i, &slot) in self.slots.iter().enumerate().take(usize::from(self.len)) {
            let id = *row_u8.get(usize::from(slot))?;
            key |= u64::from(id) << (i * 8);
        }
        Some(key)
    }

    #[inline]
    fn pack_key_u32(&self, row_u32: &[u32]) -> Option<u64> {
        let len = usize::from(self.len);
        let mut ids = [0_u32; 7];
        let mut wide_mask = 0_u8;
        for i in 0..len {
            let id = *row_u32.get(usize::from(self.slots[i]))?;
            ids[i] = id;
            if id > u32::from(u8::MAX) {
                wide_mask |= 1_u8 << i;
            }
        }
        if wide_mask == 0 {
            let mut key = 1_u64 << 63;
            for (i, &id) in ids.iter().enumerate().take(len) {
                key |= u64::from(id) << (i * 8);
            }
            return Some(key);
        }
        Self::pack_wide_key(len, wide_mask, &ids)
    }

    #[inline]
    fn pack_wide_key(len: usize, wide_mask: u8, ids: &[u32; 7]) -> Option<u64> {
        if len == 3 {
            if ids[0] < (1_u32 << 20) && ids[1] < (1_u32 << 20) && ids[2] < (1_u32 << 20) {
                return Some(
                    (3_u64 << 62)
                        | u64::from(ids[0])
                        | (u64::from(ids[1]) << 20)
                        | (u64::from(ids[2]) << 40),
                );
            }
            return None;
        }
        if len == 4 && wide_mask == 0b1111 {
            if ids[..4].iter().all(|&id| id < (1_u32 << 14)) {
                return Some(
                    (3_u64 << 62)
                        | u64::from(ids[0])
                        | (u64::from(ids[1]) << 14)
                        | (u64::from(ids[2]) << 28)
                        | (u64::from(ids[3]) << 42),
                );
            }
            return None;
        }
        if len > 6 {
            return None;
        }
        let mask_shift = 62 - len;
        let mut shift = 0_usize;
        let mut key = (3_u64 << 62) | (u64::from(wide_mask) << mask_shift);
        for (i, &id) in ids.iter().enumerate().take(len) {
            let width = if (wide_mask & (1_u8 << i)) != 0 {
                if id > u32::from(u16::MAX) {
                    return None;
                }
                16
            } else {
                8
            };
            if shift + width > mask_shift {
                return None;
            }
            key |= u64::from(id) << shift;
            shift += width;
        }
        Some(key)
    }

    #[inline]
    fn index(key: u64) -> usize {
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        usize::try_from((h >> 51) & MULTI_SLOT_CACHE_MASK).unwrap_or(0)
    }

    #[inline]
    fn is_ok_key(&self, key: u64) -> bool {
        self.table[Self::index(key)].load(Ordering::Relaxed) == key
    }

    #[inline]
    fn mark_ok_key(&self, key: u64) {
        let slot = &self.table[Self::index(key)];
        if slot.load(Ordering::Relaxed) != key {
            slot.store(key, Ordering::Relaxed);
        }
    }

    #[inline]
    fn is_ok(&self, row_u8: &[u8]) -> bool {
        self.pack_key_u8(row_u8)
            .is_some_and(|key| self.is_ok_key(key))
    }

    #[inline]
    fn mark_ok(&self, row_u8: &[u8]) {
        if let Some(key) = self.pack_key_u8(row_u8) {
            self.mark_ok_key(key);
        }
    }

    #[inline]
    fn is_ok_u32(&self, row_u32: &[u32]) -> bool {
        self.pack_key_u32(row_u32)
            .is_some_and(|key| self.is_ok_key(key))
    }

    #[inline]
    fn mark_ok_u32(&self, row_u32: &[u32]) {
        if let Some(key) = self.pack_key_u32(row_u32) {
            self.mark_ok_key(key);
        }
    }
}

#[inline]
fn pack_two_overflow_key(id0: u32, id1: u32) -> Option<u64> {
    (id0 < (1_u32 << 31) && id1 < (1_u32 << 31))
        .then(|| (1_u64 << 63) | (u64::from(id0) << 31) | u64::from(id1))
}

/// Lock-free packed dictionary-ID verdict cache for a pure invariant check.
#[derive(Debug)]
pub(crate) enum PackedVerdictCache {
    Single(SingleSlotU16Bitmap),
    /// Exact 65,536-bit (8 KiB) collision-free bitmap for 2-slot `u8` pairs,
    /// plus a lazily allocated lock-free `AtomicU64` table when either slot
    /// exceeds 255.
    Two {
        slot0: usize,
        slot1: usize,
        bits: Box<[AtomicU64]>,
        overflow: std::sync::OnceLock<Box<[AtomicU64]>>,
    },
    Multi(MultiSlotPackedCache),
}

impl PackedVerdictCache {
    fn from_mask(read_mask: Option<u64>, allow_multi: bool) -> Option<Self> {
        let mask = read_mask?;
        if mask.is_power_of_two() {
            let slot = usize::try_from(mask.trailing_zeros()).ok()?;
            return Some(Self::Single(SingleSlotU16Bitmap::new(slot)));
        }
        if !allow_multi {
            return None;
        }
        if mask.count_ones() == 2 {
            let slot0 = usize::try_from(mask.trailing_zeros()).ok()?;
            let rem = mask & (mask - 1);
            let slot1 = usize::try_from(rem.trailing_zeros()).ok()?;
            return Some(Self::Two {
                slot0,
                slot1,
                bits: alloc_atomic_table(TWO_SLOT_U8_WORDS),
                overflow: std::sync::OnceLock::new(),
            });
        }
        MultiSlotPackedCache::from_mask(mask).map(Self::Multi)
    }

    #[inline]
    fn is_ok(&self, row_u8: &[u8]) -> bool {
        match self {
            Self::Single(bitmap) => bitmap.is_set(row_u8),
            Self::Two {
                slot0, slot1, bits, ..
            } => {
                let (Some(&id0), Some(&id1)) = (row_u8.get(*slot0), row_u8.get(*slot1)) else {
                    return false;
                };
                let idx = (usize::from(id0) << 8) | usize::from(id1);
                let bit = 1_u64 << (idx & 63);
                (bits[idx >> 6].load(Ordering::Relaxed) & bit) != 0
            }
            Self::Multi(cache) => cache.is_ok(row_u8),
        }
    }

    #[inline]
    fn mark_ok(&self, row_u8: &[u8]) {
        match self {
            Self::Single(bitmap) => bitmap.mark(row_u8),
            Self::Two {
                slot0, slot1, bits, ..
            } => {
                let (Some(&id0), Some(&id1)) = (row_u8.get(*slot0), row_u8.get(*slot1)) else {
                    return;
                };
                let idx = (usize::from(id0) << 8) | usize::from(id1);
                let word = &bits[idx >> 6];
                let bit = 1_u64 << (idx & 63);
                if (word.load(Ordering::Relaxed) & bit) == 0 {
                    word.fetch_or(bit, Ordering::Relaxed);
                }
            }
            Self::Multi(cache) => cache.mark_ok(row_u8),
        }
    }

    #[inline]
    fn is_ok_u32(&self, row_u32: &[u32]) -> bool {
        match self {
            Self::Single(bitmap) => bitmap.is_set_u32(row_u32),
            Self::Two {
                slot0,
                slot1,
                bits,
                overflow,
            } => {
                let (Some(&id0), Some(&id1)) = (row_u32.get(*slot0), row_u32.get(*slot1)) else {
                    return false;
                };
                if let (Ok(b0), Ok(b1)) = (u8::try_from(id0), u8::try_from(id1)) {
                    let idx = (usize::from(b0) << 8) | usize::from(b1);
                    let bit = 1_u64 << (idx & 63);
                    return (bits[idx >> 6].load(Ordering::Relaxed) & bit) != 0;
                }
                let Some(table) = overflow.get() else {
                    return false;
                };
                pack_two_overflow_key(id0, id1).is_some_and(|key| {
                    table[MultiSlotPackedCache::index(key)].load(Ordering::Relaxed) == key
                })
            }
            Self::Multi(cache) => cache.is_ok_u32(row_u32),
        }
    }

    #[inline]
    fn mark_ok_u32(&self, row_u32: &[u32]) {
        match self {
            Self::Single(bitmap) => bitmap.mark_u32(row_u32),
            Self::Two {
                slot0,
                slot1,
                bits,
                overflow,
            } => {
                let (Some(&id0), Some(&id1)) = (row_u32.get(*slot0), row_u32.get(*slot1)) else {
                    return;
                };
                if let (Ok(b0), Ok(b1)) = (u8::try_from(id0), u8::try_from(id1)) {
                    let idx = (usize::from(b0) << 8) | usize::from(b1);
                    let word = &bits[idx >> 6];
                    let bit = 1_u64 << (idx & 63);
                    if (word.load(Ordering::Relaxed) & bit) == 0 {
                        word.fetch_or(bit, Ordering::Relaxed);
                    }
                    return;
                }
                if let Some(key) = pack_two_overflow_key(id0, id1) {
                    let table = overflow.get_or_init(|| alloc_atomic_table(MULTI_SLOT_CACHE_SIZE));
                    let slot = &table[MultiSlotPackedCache::index(key)];
                    if slot.load(Ordering::Relaxed) != key {
                        slot.store(key, Ordering::Relaxed);
                    }
                }
            }
            Self::Multi(cache) => cache.mark_ok_u32(row_u32),
        }
    }
}

/// One ordered invariant check (either a flattened conjunct or a full term).
#[derive(Debug)]
pub(crate) struct PlannedCheck<'m, 'p> {
    pub(crate) name: std::borrow::Cow<'m, str>,
    pub(crate) kind: CheckKind<'m, 'p>,
    /// Bitmask of state variable slots (`0..64`) that this check may read,
    /// or `None` if the check may have side effects, read slots `>= 64`, or
    /// uses constructs outside the pure read-mask analysis.
    pub(crate) read_mask: Option<u64>,
    pub(crate) cache: Option<InvariantCacheSpec>,
    /// Optional incremental delta checker for VM-compiled `\A` invariants.
    pub(crate) inc_vm: Option<Box<IncrementalVmCheck>>,
    /// Lock-free cache of packed dictionary IDs (1–7 slots) already proved to
    /// satisfy this pure check with zero effects.
    pub(crate) packed_u8_ok: Option<PackedVerdictCache>,
}

impl PlannedCheck<'_, '_> {
    #[inline]
    pub(crate) fn is_packed_u8_ok(&self, row_u8: &[u8]) -> bool {
        self.packed_u8_ok
            .as_ref()
            .is_some_and(|cache| cache.is_ok(row_u8))
    }

    #[inline]
    pub(crate) fn mark_packed_u8_ok(&self, row_u8: &[u8]) {
        if let Some(cache) = &self.packed_u8_ok {
            cache.mark_ok(row_u8);
        }
    }

    #[inline]
    pub(crate) fn is_packed_u32_ok(&self, row_u32: &[u32]) -> bool {
        self.packed_u8_ok
            .as_ref()
            .is_some_and(|cache| cache.is_ok_u32(row_u32))
    }

    #[inline]
    pub(crate) fn mark_packed_u32_ok(&self, row_u32: &[u32]) {
        if let Some(cache) = &self.packed_u8_ok {
            cache.mark_ok_u32(row_u32);
        }
    }
}

/// Evaluation strategy for a [`PlannedCheck`].
#[derive(Debug)]
pub(crate) enum CheckKind<'m, 'p> {
    /// Uncaptured expression evaluated directly in the model environment.
    Expr {
        owner: DeclarationId,
        expr: &'m Expr<'p>,
        fast: Option<FastInvCheck>,
        vm: Option<diodor_eval::vm::VmProgram>,
    },
    /// Pure implication `guard => consequent` with fast guard evaluation and
    /// per-worker memoization of the consequent when the guard holds.
    GuardedExpr {
        owner: DeclarationId,
        guard: FastInvGuard,
        guard_false_u8: Option<SingleSlotU16Bitmap>,
        guard_expr: &'m Expr<'p>,
        consequent: &'m Expr<'p>,
        consequent_fast: Option<FastInvCheck>,
        consequent_vm: Option<diodor_eval::vm::VmProgram>,
        consequent_u8: Option<(u16, [u8; 4])>,
        consequent_cache: Option<InvariantCacheSpec>,
    },
    /// Factored term with lexical captures, evaluated via `Model::test_term`.
    Term(&'m Term<'m, 'p>),
    /// Configured literal or fallback predicate.
    Predicate(&'m Predicate<'m, 'p>),
}

/// Precomputed incremental invariant plan for a configured model.
#[derive(Debug)]
pub(crate) struct InvariantPlan<'m, 'p> {
    pub(crate) checks: Vec<PlannedCheck<'m, 'p>>,
    pub(crate) has_skippable: bool,
    pub(crate) all_read_mask: Option<u64>,
    /// When `checks.len() <= 64` and all checks have a `read_mask`, bit `c` of
    /// `slot_checks[s]` is set iff `checks[c]` may read state slot `s`.
    slot_checks: Option<[u64; 64]>,
    packer_id: AtomicU64,
}

/// Format the TLC 1.7.4 violation name for a `[]P` constituent of a `PROPERTIES` entry.
///
/// When a configured property has a single constituent (`P == []Body`), TLC reports
/// the configured property name (`P`). When a property is a conjunction of multiple
/// constituents (`P == [][A]_v /\ []Body`), TLC reports the `[]Body` constituent's
/// source span (`line L, col C to line L2, col C2 of module M`).
pub(crate) fn property_invariant_name<'m>(
    model: &Model<'_, '_, '_, '_>,
    property: &'m diodor_model::Property<'_, '_>,
    term: &Term<'_, '_>,
) -> std::borrow::Cow<'m, str> {
    if property.constituents.len() <= 1 {
        return std::borrow::Cow::Borrowed(property.selected.configured_name.value.as_str());
    }
    let span = term.expression.span;
    let end = span.end.column.saturating_sub(1).max(1);
    let module = model.executable().program().declaration(term.owner).module;
    std::borrow::Cow::Owned(format!(
        "line {}, col {} to line {}, col {end} of module {module}",
        span.start.line, span.start.column, span.end.line
    ))
}

impl<'m, 'p> InvariantPlan<'m, 'p> {
    /// Bitmask of check indices (`0..64`) affected by `dirty_mask`, or `None`
    /// if there are more than 64 checks or any check lacks a read mask.
    #[inline]
    pub(crate) fn affected_checks_mask(&self, dirty_mask: u64) -> Option<u64> {
        let table = self.slot_checks.as_ref()?;
        let mut affected = 0_u64;
        let mut remaining = dirty_mask;
        while remaining != 0 {
            let slot = usize::try_from(remaining.trailing_zeros()).unwrap_or(0);
            affected |= table[slot];
            remaining &= remaining - 1;
        }
        Some(affected)
    }

    /// Claim or verify the `FramePacker` ID bound to `packed_u8_ok` caches.
    #[inline]
    pub(crate) fn matches_packer(&self, id: u64) -> bool {
        let current = self.packer_id.load(Ordering::Relaxed);
        if current == id {
            return true;
        }
        if current != 0 {
            return false;
        }
        self.packer_id
            .compare_exchange(0, id, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
            || self.packer_id.load(Ordering::Relaxed) == id
    }

    /// Build an incremental invariant plan for `model`.
    #[must_use]
    pub(crate) fn build(model: &'m Model<'_, 'p, '_, '_>, native: Native<'_>) -> Self {
        let mut analyzer = ReadMaskAnalyzer::new(model, native);
        let mut checks = Vec::new();
        for selection in &model.invariants {
            let name = std::borrow::Cow::Borrowed(selection.configured_name.value.as_str());
            analyzer.plan_predicate(name, &selection.predicate, &mut checks);
        }
        for property in &model.properties {
            for check in &property.constituents {
                if let PropertyCheck::Invariant(term) = check {
                    let name = property_invariant_name(model, property, term);
                    analyzer.plan_term(name, term, &mut checks);
                }
            }
        }
        link_dag_edge_invariants(&mut checks);
        Self::from_checks(checks)
    }

    /// Build an incremental constraint plan for `model.constraints`.
    #[must_use]
    pub(crate) fn build_constraints(model: &'m Model<'_, 'p, '_, '_>, native: Native<'_>) -> Self {
        let mut analyzer = ReadMaskAnalyzer::new(model, native);
        let mut checks = Vec::new();
        for selection in &model.constraints {
            let name = std::borrow::Cow::Borrowed(selection.configured_name.value.as_str());
            analyzer.plan_predicate(name, &selection.predicate, &mut checks);
        }
        Self::from_checks(checks)
    }

    /// Build an incremental invariant/constraint plan for rewritten AST expressions
    /// evaluated in a flattened `env`.
    #[must_use]
    pub(crate) fn build_rewritten<'r, 'a>(
        model: &Model<'_, '_, '_, '_>,
        env: &'r diodor_eval::Environment<'r, 'a>,
        items: &'r [(std::borrow::Cow<'a, str>, DeclarationId, Expr<'a>)],
        native: Native<'_>,
    ) -> InvariantPlan<'r, 'a>
    where
        'a: 'r,
    {
        let mut builder = RewrittenPlanBuilder::new(model, env, native);
        let mut checks = Vec::new();
        for (name, owner, expr) in items {
            builder.flatten_conjuncts(
                std::borrow::Cow::Borrowed(name.as_ref()),
                *owner,
                expr,
                &mut checks,
            );
        }
        link_dag_edge_invariants(&mut checks);
        InvariantPlan::from_checks(checks)
    }

    fn from_checks(checks: Vec<PlannedCheck<'m, 'p>>) -> Self {
        let has_skippable = checks.iter().any(|check| check.read_mask.is_some());
        let all_read_mask = checks
            .iter()
            .try_fold(0_u64, |acc, check| check.read_mask.map(|m| acc | m));
        let slot_checks = (all_read_mask.is_some() && checks.len() <= 64).then(|| {
            let mut table = [0_u64; 64];
            for (check_idx, check) in checks.iter().enumerate() {
                let mut mask = check.read_mask.unwrap_or(0);
                while mask != 0 {
                    let slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
                    table[slot] |= 1_u64 << check_idx;
                    mask &= mask - 1;
                }
            }
            table
        });
        Self {
            checks,
            has_skippable,
            all_read_mask,
            slot_checks,
            packer_id: AtomicU64::new(0),
        }
    }
}

fn link_dag_edge_invariants(checks: &mut [PlannedCheck<'_, '_>]) {
    let pair_in_verts: Vec<(usize, usize)> = checks
        .iter()
        .filter_map(|check| match &check.kind {
            CheckKind::Expr {
                fast:
                    Some(FastInvCheck::ForAllPairTupleInSlot {
                        edge_slot,
                        vertex_slot,
                    }),
                ..
            } => Some((*vertex_slot, *edge_slot)),
            _ => None,
        })
        .collect();
    if pair_in_verts.is_empty() {
        return;
    }
    for check in checks {
        if let CheckKind::Expr {
            fast: Some(FastInvCheck::ForAllDagVertexTypedAndChildrenPrevRound(spec)),
            ..
        } = &mut check.kind
            && pair_in_verts.contains(&(spec.vertex_slot, spec.edge_slot))
        {
            spec.edges_in_verts_invariant = true;
        }
    }
}

struct ReadMaskAnalyzer<'m, 'c, 'p, 'ast, 'src, 'n> {
    model: &'m Model<'c, 'p, 'ast, 'src>,
    native: Native<'n>,
    has_symbolic_override: bool,
    decl_cache: HashMap<DeclarationId, Option<u64>>,
}

impl<'m, 'c, 'p, 'ast, 'src, 'n> ReadMaskAnalyzer<'m, 'c, 'p, 'ast, 'src, 'n> {
    fn new(model: &'m Model<'c, 'p, 'ast, 'src>, native: Native<'n>) -> Self {
        let decls = model.executable().program().declarations();
        let has_symbolic_override = decls.iter().any(|decl| {
            decl.kind == DeclarationKind::Operator
                && decl.name.is_some_and(|name| {
                    name.chars()
                        .next()
                        .is_some_and(|ch| !ch.is_ascii_alphabetic() && ch != '_')
                })
        });
        Self {
            model,
            native,
            has_symbolic_override,
            decl_cache: HashMap::new(),
        }
    }

    fn plan_predicate(
        &mut self,
        name: std::borrow::Cow<'m, str>,
        predicate: &'m Predicate<'m, 'p>,
        out: &mut Vec<PlannedCheck<'m, 'p>>,
    ) {
        match predicate {
            Predicate::Expression(term) => self.plan_term(name, term, out),
            Predicate::Literal(value) => {
                let read_mask = (value.as_bool() == Some(true)).then_some(0);
                out.push(PlannedCheck {
                    name,
                    kind: CheckKind::Predicate(predicate),
                    read_mask,
                    cache: None,
                    inc_vm: None,
                    packed_u8_ok: None,
                });
            }
        }
    }

    fn plan_term(
        &mut self,
        name: std::borrow::Cow<'m, str>,
        term: &'m Term<'m, 'p>,
        out: &mut Vec<PlannedCheck<'m, 'p>>,
    ) {
        if !term.captures.is_empty() {
            out.push(PlannedCheck {
                name,
                kind: CheckKind::Term(term),
                read_mask: None,
                cache: None,
                inc_vm: None,
                packed_u8_ok: None,
            });
            return;
        }
        let executable = self.model.executable();
        if executable
            .body(term.owner)
            .is_some_and(|body| std::ptr::eq(body, term.expression))
            && self
                .model
                .environment()
                .constant(executable.evaluator_name(term.owner))
                .is_some()
        {
            out.push(PlannedCheck {
                name,
                kind: CheckKind::Term(term),
                read_mask: Some(0),
                cache: None,
                inc_vm: None,
                packed_u8_ok: None,
            });
            return;
        }
        let mut expanded = HashSet::new();
        self.flatten_conjuncts(name, term.owner, term.expression, &mut expanded, out);
    }

    fn flatten_conjuncts(
        &mut self,
        name: std::borrow::Cow<'m, str>,
        owner: DeclarationId,
        expr: &'m Expr<'p>,
        expanded: &mut HashSet<DeclarationId>,
        out: &mut Vec<PlannedCheck<'m, 'p>>,
    ) {
        match &expr.kind {
            ExprKind::Group(inner) => {
                self.flatten_conjuncts(name, owner, inner, expanded, out);
            }
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                for item in items {
                    self.flatten_conjuncts(name.clone(), owner, &item.operand, expanded, out);
                }
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.flatten_conjuncts(name.clone(), owner, left, expanded, out);
                self.flatten_conjuncts(name, owner, right, expanded, out);
            }
            ExprKind::GlobalRead { slot, .. } => {
                if let Some((eff_id, body)) = self.nullary_operator_body(*slot)
                    && expanded.insert(eff_id)
                {
                    self.flatten_conjuncts(name, owner, body, expanded, out);
                    expanded.remove(&eff_id);
                    return;
                }
                let read_mask = self.expr_mask(expr, &mut HashSet::new(), &mut HashSet::new());
                out.push(self.build_expr_check(name, owner, expr, read_mask));
            }
            _ => {
                let read_mask = self.expr_mask(expr, &mut HashSet::new(), &mut HashSet::new());
                out.push(self.build_expr_check(name, owner, expr, read_mask));
            }
        }
    }

    fn compile_vm_predicate(&self, expr: &'m Expr<'p>) -> Option<diodor_eval::vm::VmProgram> {
        if self.has_symbolic_override {
            return None;
        }
        diodor_eval::vm::compile_predicate(
            expr,
            self.model.environment(),
            &diodor_eval::LexicalScope::default(),
            self.native,
            false,
        )
    }

    fn build_expr_check(
        &mut self,
        name: std::borrow::Cow<'m, str>,
        owner: DeclarationId,
        expr: &'m Expr<'p>,
        read_mask: Option<u64>,
    ) -> PlannedCheck<'m, 'p> {
        let name = match self.try_build_guarded_check(name, owner, expr, read_mask) {
            Ok(check) => return check,
            Err(name) => name,
        };
        let fast = read_mask
            .is_some()
            .then(|| compile_fast_inv_check(expr, self.model, self.native))
            .flatten();
        let vm = (read_mask.is_some() && fast.is_none())
            .then(|| self.compile_vm_predicate(expr))
            .flatten();
        let inc_vm = if fast.is_none()
            && !self.has_symbolic_override
            && let Some(mask) = read_mask
        {
            IncrementalVmCheck::compile(
                expr,
                self.model,
                self.model.environment(),
                self.native,
                mask,
            )
            .map(Box::new)
        } else {
            None
        };
        let allow_multi = fast.is_none();
        let cache_fast_compound = fast.as_ref().is_some_and(FastInvCheck::wants_value_cache);
        let max_cache_slots = if expr_is_implies(expr) {
            MAX_CACHED_INVARIANT_SLOTS
        } else {
            2
        };
        let cache = ((allow_multi && expr_worth_caching(expr)) || cache_fast_compound)
            .then(|| build_cache_spec(read_mask, max_cache_slots))
            .flatten();
        PlannedCheck {
            name,
            kind: CheckKind::Expr {
                owner,
                expr,
                fast,
                vm,
            },
            read_mask,
            cache,
            inc_vm,
            packed_u8_ok: PackedVerdictCache::from_mask(
                read_mask,
                allow_multi || cache_fast_compound,
            ),
        }
    }

    fn try_build_guarded_check(
        &mut self,
        name: std::borrow::Cow<'m, str>,
        owner: DeclarationId,
        expr: &'m Expr<'p>,
        read_mask: Option<u64>,
    ) -> Result<PlannedCheck<'m, 'p>, std::borrow::Cow<'m, str>> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_inv_group(expr).kind
        else {
            return Err(name);
        };
        if read_mask.is_none() || operator.kind != OperatorKind::Implies {
            return Err(name);
        }
        let cons_mask = self.expr_mask(right, &mut HashSet::new(), &mut HashSet::new());
        let cons_fast = cons_mask
            .is_some()
            .then(|| compile_fast_inv_check(right, self.model, self.native))
            .flatten();
        let cons_vm = (cons_mask.is_some() && cons_fast.is_none())
            .then(|| self.compile_vm_predicate(right))
            .flatten();
        let cons_cache = (cons_fast.is_none() && expr_worth_caching(right))
            .then(|| build_cache_spec(cons_mask, MAX_CACHED_INVARIANT_SLOTS))
            .flatten();
        let guard = compile_fast_inv_guard(left, self.model.environment(), self.native);
        if !(cons_fast.is_some()
            || cons_vm.is_some()
            || cons_cache.is_some()
            || !matches!(guard, FastInvGuard::Eval))
        {
            return Err(name);
        }
        let guard_false_u8 = SingleSlotU16Bitmap::from_guard(&guard);
        let consequent_u8 = cons_fast
            .as_ref()
            .and_then(FastInvCheck::set_filter_slots)
            .and_then(|slots| {
                u16::try_from(NEXT_TL_CONS_ID.fetch_add(1, Ordering::Relaxed))
                    .ok()
                    .map(|cid| (cid, slots))
            });
        let allow_multi = cons_fast.is_none() || consequent_u8.is_some();
        let check_cache = matches!(guard, FastInvGuard::Eval)
            .then(|| build_cache_spec(read_mask, MAX_CACHED_INVARIANT_SLOTS))
            .flatten();
        Ok(PlannedCheck {
            name,
            kind: CheckKind::GuardedExpr {
                owner,
                guard,
                guard_false_u8,
                guard_expr: left,
                consequent: right,
                consequent_fast: cons_fast,
                consequent_vm: cons_vm,
                consequent_u8,
                consequent_cache: cons_cache,
            },
            read_mask,
            cache: check_cache,
            inc_vm: None,
            packed_u8_ok: PackedVerdictCache::from_mask(read_mask, allow_multi),
        })
    }

    fn nullary_operator_body(&self, slot: usize) -> Option<(DeclarationId, &'m Expr<'p>)> {
        let executable = self.model.executable();
        let program = executable.program();
        let decl = program.declarations().get(slot)?;
        if decl.kind != DeclarationKind::Operator {
            return None;
        }
        let eff_id = self.model.effective_declaration(decl.id)?;
        let eff_decl = program.declaration(eff_id);
        if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != 0 {
            return None;
        }
        if self
            .model
            .environment()
            .constant(executable.evaluator_name(eff_id))
            .is_some()
        {
            return None;
        }
        let body = executable.body(eff_id)?;
        Some((eff_id, body))
    }

    fn decl_mask(&mut self, slot: usize, visiting: &mut HashSet<DeclarationId>) -> Option<u64> {
        let program = self.model.executable().program();
        let decl = program.declarations().get(slot)?;
        if matches!(
            decl.kind,
            DeclarationKind::Variable | DeclarationKind::Assumption | DeclarationKind::Theorem
        ) {
            return None;
        }
        let Some(eff_id) = self.model.effective_declaration(decl.id) else {
            return match decl.kind {
                DeclarationKind::Standard => is_pure_standard(decl.module, decl.name).then_some(0),
                _ => Some(0),
            };
        };
        if let Some(&cached) = self.decl_cache.get(&eff_id) {
            return cached;
        }
        let eff_decl = program.declaration(eff_id);
        if eff_decl.kind == DeclarationKind::Constant {
            self.decl_cache.insert(eff_id, Some(0));
            return Some(0);
        }
        if eff_decl.kind == DeclarationKind::Standard {
            let result = is_pure_standard(eff_decl.module, eff_decl.name).then_some(0);
            self.decl_cache.insert(eff_id, result);
            return result;
        }
        if eff_decl.kind != DeclarationKind::Operator {
            return None;
        }
        if eff_decl.arity == 0
            && self
                .model
                .environment()
                .constant(self.model.executable().evaluator_name(eff_id))
                .is_some()
        {
            self.decl_cache.insert(eff_id, Some(0));
            return Some(0);
        }
        let body = self.model.executable().body(eff_id)?;
        let signatures = self.model.executable().signatures(eff_id)?;
        if signatures.iter().any(|sig| sig.arity != 0) {
            return None;
        }
        if !visiting.insert(eff_id) {
            return None;
        }
        let mut locals = HashSet::new();
        for sig in signatures {
            locals.insert(sig.name.text);
        }
        let result = self.expr_mask(body, &mut locals, visiting);
        visiting.remove(&eff_id);
        self.decl_cache.insert(eff_id, result);
        result
    }

    fn expr_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::At => Some(0),
            ExprKind::StateRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else if *slot < 64 {
                    Some(1_u64 << *slot)
                } else {
                    None
                }
            }
            ExprKind::Identifier(name) => locals.contains(name).then_some(0),
            ExprKind::GlobalRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else {
                    self.decl_mask(*slot, visiting)
                }
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                if locals.contains(name.text) {
                    return None;
                }
                let args_mask = self.exprs_mask(arguments, locals, visiting)?;
                let callee_mask = self.decl_mask(*slot, visiting)?;
                Some(args_mask | callee_mask)
            }
            ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
                self.expr_mask(inner, locals, visiting)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                self.exprs_mask(items, locals, visiting)
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
                let mut mask = 0_u64;
                for field in fields {
                    mask |= self.expr_mask(&field.value, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::FunctionSet { domain, range } => Some(
                self.expr_mask(domain, locals, visiting)?
                    | self.expr_mask(range, locals, visiting)?,
            ),
            ExprKind::Index { target, arguments } => Some(
                self.expr_mask(target, locals, visiting)?
                    | self.exprs_mask(arguments, locals, visiting)?,
            ),
            _ => self.compound_expr_mask(expr, locals, visiting),
        }
    }

    fn compound_expr_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Prefix { .. }
            | ExprKind::Binary { .. }
            | ExprKind::Postfix { .. }
            | ExprKind::If { .. }
            | ExprKind::Junction { .. } => self.operator_expr_mask(expr, locals, visiting),
            ExprKind::Quantifier {
                kind: QuantifierKind::ForAll | QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            }
            | ExprKind::Function { bounds, body } => {
                self.bounds_expr_mask(bounds, body, locals, visiting)
            }
            ExprKind::SetMap { element, bounds } => {
                self.bounds_expr_mask(bounds, element, locals, visiting)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.bounds_expr_mask(std::slice::from_ref(bound), predicate, locals, visiting)
            }
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => {
                let dom_mask = self.expr_mask(domain, locals, visiting)?;
                let mut inner = locals.clone();
                insert_binder(binder, &mut inner);
                Some(dom_mask | self.expr_mask(predicate, &mut inner, visiting)?)
            }
            ExprKind::Case { .. } | ExprKind::Except { .. } | ExprKind::Let { .. } => {
                self.structured_expr_mask(expr, locals, visiting)
            }
            ExprKind::Call { name, arguments } => {
                if locals.contains(name.text)
                    || !self.model.environment().is_pure_builtin(name.text)
                {
                    return None;
                }
                self.exprs_mask(arguments, locals, visiting)
            }
            _ => None,
        }
    }

    fn operator_expr_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Prefix { operator, operand } => {
                if matches!(
                    operator.kind,
                    OperatorKind::Enabled
                        | OperatorKind::Unchanged
                        | OperatorKind::Always
                        | OperatorKind::Eventually
                ) {
                    return None;
                }
                self.expr_mask(operand, locals, visiting)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => {
                if self.has_symbolic_override || !is_pure_binary(operator.kind) {
                    return None;
                }
                Some(
                    self.expr_mask(left, locals, visiting)?
                        | self.expr_mask(right, locals, visiting)?,
                )
            }
            ExprKind::Postfix { operator, operand } => {
                if operator.kind == OperatorKind::Prime {
                    return None;
                }
                self.expr_mask(operand, locals, visiting)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => Some(
                self.expr_mask(condition, locals, visiting)?
                    | self.expr_mask(then_branch, locals, visiting)?
                    | self.expr_mask(else_branch, locals, visiting)?,
            ),
            ExprKind::Junction {
                kind: OperatorKind::And | OperatorKind::Or,
                items,
            } => {
                let mut mask = 0_u64;
                for item in items {
                    mask |= self.expr_mask(&item.operand, locals, visiting)?;
                }
                Some(mask)
            }
            _ => None,
        }
    }

    fn structured_expr_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Case { arms, other } => {
                let mut mask = 0_u64;
                for arm in arms {
                    mask |= self.expr_mask(&arm.condition, locals, visiting)?;
                    mask |= self.expr_mask(&arm.value, locals, visiting)?;
                }
                if let Some(other) = other {
                    mask |= self.expr_mask(other, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::Except { target, updates } => {
                let mut mask = self.expr_mask(target, locals, visiting)?;
                for update in updates {
                    for selector in &update.selectors {
                        if let ExceptSelector::Index { arguments, .. } = selector {
                            mask |= self.exprs_mask(arguments, locals, visiting)?;
                        }
                    }
                    mask |= self.expr_mask(&update.value, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::Let { definitions, body } => {
                let mut inner = locals.clone();
                let mut mask = 0_u64;
                for def in definitions {
                    let LocalDefinitionKind::Operator {
                        name: OperatorName::Named(name),
                        parameters,
                        body: def_body,
                        ..
                    } = &def.kind
                    else {
                        return None;
                    };
                    if !parameters.is_empty() {
                        return None;
                    }
                    mask |= self.expr_mask(def_body, &mut inner, visiting)?;
                    inner.insert(name.text);
                }
                Some(mask | self.expr_mask(body, &mut inner, visiting)?)
            }
            _ => None,
        }
    }

    fn exprs_mask(
        &mut self,
        exprs: &'m [Expr<'p>],
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        let mut mask = 0_u64;
        for expr in exprs {
            mask |= self.expr_mask(expr, locals, visiting)?;
        }
        Some(mask)
    }

    fn bounds_expr_mask(
        &mut self,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        locals: &HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        let mut outer = locals.clone();
        let mut mask = 0_u64;
        for bound in bounds {
            mask |= self.expr_mask(&bound.domain, &mut outer, visiting)?;
        }
        let mut inner = locals.clone();
        for bound in bounds {
            insert_binder(&bound.binder, &mut inner);
        }
        Some(mask | self.expr_mask(body, &mut inner, visiting)?)
    }
}

fn strip_inv_group<'m, 'p>(mut expr: &'m Expr<'p>) -> &'m Expr<'p> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

fn match_slot_eq_const(
    expr: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(usize, Value)> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_inv_group(expr).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let lhs = strip_inv_group(left);
    let rhs = strip_inv_group(right);
    if let ExprKind::StateRead { slot, .. } = &lhs.kind
        && let Some(val) = literal_value(rhs, env)
    {
        return Some((*slot, val));
    }
    None
}

fn literal_value(expr: &Expr<'_>, env: &diodor_eval::Environment<'_, '_>) -> Option<Value> {
    match &expr.kind {
        ExprKind::Boolean(b) => Some(Value::bool(*b)),
        ExprKind::Int(n) => Some(Value::int(*n)),
        ExprKind::String(s) => Some(Value::string(s.as_ref())),
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).cloned(),
        _ => None,
    }
}

fn eval_const_in_env(
    expr: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<Value> {
    if let Some(val) = literal_value(strip_inv_group(expr), env) {
        return Some(val);
    }
    let mut eval = diodor_eval::Evaluator::new(native);
    let frame = diodor_eval::ValueFrame::new();
    let val = eval
        .evaluate(expr, diodor_eval::Context::new(env, &frame))
        .ok()?;
    eval.effects().is_empty().then_some(val)
}

fn compile_binary_inv_guard(
    left: &Expr<'_>,
    op: OperatorKind,
    right: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> FastInvGuard {
    if op == OperatorKind::GreaterEqual
        && let ExprKind::StateRead { slot, .. } = &strip_inv_group(left).kind
        && let Some(lo) = eval_const_in_env(right, env, native).and_then(|v| v.as_int())
    {
        return FastInvGuard::SlotIntGeConst { slot: *slot, lo };
    }
    if op == OperatorKind::NotEqual
        && let ExprKind::StateRead { slot, .. } = &strip_inv_group(left).kind
        && let Some(value) = literal_value(strip_inv_group(right), env)
    {
        return FastInvGuard::SlotEqConst {
            slot: *slot,
            value,
            negate: true,
        };
    }
    if op == OperatorKind::Equal
        && let ExprKind::Field { target, field } = &strip_inv_group(left).kind
        && let ExprKind::StateRead { slot, .. } = &strip_inv_group(target).kind
        && let Some(value) = literal_value(strip_inv_group(right), env)
    {
        return FastInvGuard::SlotFieldEqConst {
            slot: *slot,
            field: std::sync::Arc::from(field.text),
            value,
        };
    }
    if op == OperatorKind::And
        && let Some((eq_slot, value)) = match_slot_eq_const(left, env)
        && let ExprKind::StateRead {
            slot: bool_slot, ..
        } = &strip_inv_group(right).kind
    {
        return FastInvGuard::SlotEqConstAndBool {
            eq_slot,
            value,
            bool_slot: *bool_slot,
        };
    }
    FastInvGuard::Eval
}

fn compile_fast_inv_guard(
    expr: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> FastInvGuard {
    let stripped = strip_inv_group(expr);
    if let ExprKind::StateRead { slot, .. } = &stripped.kind {
        return FastInvGuard::SlotBool {
            slot: *slot,
            expected: true,
        };
    }
    if let ExprKind::Prefix { operator, operand } = &stripped.kind
        && operator.kind == OperatorKind::Not
        && let ExprKind::StateRead { slot, .. } = &strip_inv_group(operand).kind
    {
        return FastInvGuard::SlotBool {
            slot: *slot,
            expected: false,
        };
    }
    if let Some((slot, value)) = match_slot_eq_const(stripped, env) {
        return FastInvGuard::SlotEqConst {
            slot,
            value,
            negate: false,
        };
    }
    if let ExprKind::Binary {
        left,
        operator,
        right,
    } = &stripped.kind
    {
        return compile_binary_inv_guard(left, operator.kind, right, env, native);
    }
    FastInvGuard::Eval
}

fn insert_binder<'p>(binder: &Binder<'p>, locals: &mut HashSet<&'p str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for name in names {
                locals.insert(name.text);
            }
        }
    }
}

const fn is_pure_binary(kind: OperatorKind) -> bool {
    use OperatorKind::{
        And, Concat, Equal, Equivalent, Greater, GreaterEqual, Implies, In, IntegerDivide,
        Intersect, Less, LessEqual, Minus, NotEqual, NotIn, Or, Override, Plus, Power, Range,
        Remainder, SetDifference, SingletonMapping, SubsetEqual, Times, Union,
    };
    matches!(
        kind,
        And | Or
            | Implies
            | Equivalent
            | Equal
            | NotEqual
            | In
            | NotIn
            | SubsetEqual
            | Union
            | Intersect
            | SetDifference
            | Plus
            | Minus
            | Times
            | Power
            | IntegerDivide
            | Remainder
            | Less
            | LessEqual
            | Greater
            | GreaterEqual
            | Range
            | Concat
            | Override
            | SingletonMapping
    )
}

fn is_pure_standard(module: &str, name: Option<&str>) -> bool {
    if module == "TLC" {
        return matches!(name, Some("@@" | ":>" | "Permutations" | "TLCEval"));
    }
    !matches!(name, Some("SelectSeq"))
}

struct RewrittenPlanBuilder<'r, 'a, 'm, 'c, 'p, 'ast, 'src, 'n> {
    model: &'m Model<'c, 'p, 'ast, 'src>,
    env: &'r diodor_eval::Environment<'r, 'a>,
    native: Native<'n>,
    has_symbolic_override: bool,
    global_cache: HashMap<usize, Option<u64>>,
}

impl<'r, 'a, 'm, 'c, 'p, 'ast, 'src, 'n> RewrittenPlanBuilder<'r, 'a, 'm, 'c, 'p, 'ast, 'src, 'n> {
    fn new(
        model: &'m Model<'c, 'p, 'ast, 'src>,
        env: &'r diodor_eval::Environment<'r, 'a>,
        native: Native<'n>,
    ) -> Self {
        let decls = model.executable().program().declarations();
        let has_symbolic_override = decls.iter().any(|decl| {
            decl.kind == DeclarationKind::Operator
                && decl.name.is_some_and(|name| {
                    name.chars()
                        .next()
                        .is_some_and(|ch| !ch.is_ascii_alphabetic() && ch != '_')
                })
        });
        Self {
            model,
            env,
            native,
            has_symbolic_override,
            global_cache: HashMap::new(),
        }
    }

    fn flatten_conjuncts(
        &mut self,
        name: std::borrow::Cow<'r, str>,
        owner: DeclarationId,
        expr: &'r Expr<'a>,
        out: &mut Vec<PlannedCheck<'r, 'a>>,
    ) {
        match &expr.kind {
            ExprKind::Group(inner) => self.flatten_conjuncts(name, owner, inner, out),
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                for item in items {
                    self.flatten_conjuncts(name.clone(), owner, &item.operand, out);
                }
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.flatten_conjuncts(name.clone(), owner, left, out);
                self.flatten_conjuncts(name, owner, right, out);
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Implies
                && self.expr_mask(left, &mut HashSet::new(), &mut HashSet::new()) == Some(0)
                && let Some(cond) =
                    eval_const_in_env(left, self.env, self.native).and_then(|v| v.as_bool()) =>
            {
                if cond {
                    self.flatten_conjuncts(name, owner, right, out);
                }
            }
            _ => {
                let read_mask = self.expr_mask(expr, &mut HashSet::new(), &mut HashSet::new());
                out.push(self.build_expr_check(name, owner, expr, read_mask));
            }
        }
    }

    fn compile_vm(&self, expr: &'r Expr<'a>) -> Option<diodor_eval::vm::VmProgram> {
        if self.has_symbolic_override {
            return None;
        }
        diodor_eval::vm::compile_predicate(
            expr,
            self.env,
            &diodor_eval::LexicalScope::default(),
            self.native,
            false,
        )
    }

    fn build_expr_check(
        &mut self,
        name: std::borrow::Cow<'r, str>,
        owner: DeclarationId,
        expr: &'r Expr<'a>,
        read_mask: Option<u64>,
    ) -> PlannedCheck<'r, 'a> {
        let name = match self.try_build_guarded(name, owner, expr, read_mask) {
            Ok(check) => return check,
            Err(name) => name,
        };
        let fast = read_mask
            .is_some()
            .then(|| compile_fast_inv_check_in_env(expr, self.model, self.env, self.native))
            .flatten();
        let vm = (read_mask.is_some() && fast.is_none())
            .then(|| self.compile_vm(expr))
            .flatten();
        let inc_vm = if fast.is_none()
            && !self.has_symbolic_override
            && let Some(mask) = read_mask
        {
            IncrementalVmCheck::compile(expr, self.model, self.env, self.native, mask).map(Box::new)
        } else {
            None
        };
        let allow_multi = fast.is_none();
        let cache_fast_compound = fast.as_ref().is_some_and(FastInvCheck::wants_value_cache);
        let max_cache_slots = if expr_is_implies(expr) {
            MAX_CACHED_INVARIANT_SLOTS
        } else {
            2
        };
        let cache = ((allow_multi && expr_worth_caching(expr)) || cache_fast_compound)
            .then(|| build_cache_spec(read_mask, max_cache_slots))
            .flatten();
        PlannedCheck {
            name,
            kind: CheckKind::Expr {
                owner,
                expr,
                fast,
                vm,
            },
            read_mask,
            cache,
            inc_vm,
            packed_u8_ok: PackedVerdictCache::from_mask(
                read_mask,
                allow_multi || cache_fast_compound,
            ),
        }
    }

    fn try_build_guarded(
        &mut self,
        name: std::borrow::Cow<'r, str>,
        owner: DeclarationId,
        expr: &'r Expr<'a>,
        read_mask: Option<u64>,
    ) -> Result<PlannedCheck<'r, 'a>, std::borrow::Cow<'r, str>> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_inv_group(expr).kind
        else {
            return Err(name);
        };
        if read_mask.is_none() || operator.kind != OperatorKind::Implies {
            return Err(name);
        }
        let cons_mask = self.expr_mask(right, &mut HashSet::new(), &mut HashSet::new());
        let cons_fast = cons_mask
            .is_some()
            .then(|| compile_fast_inv_check_in_env(right, self.model, self.env, self.native))
            .flatten();
        let cons_vm = (cons_mask.is_some() && cons_fast.is_none())
            .then(|| self.compile_vm(right))
            .flatten();
        let cons_cache = (cons_fast.is_none() && expr_worth_caching(right))
            .then(|| build_cache_spec(cons_mask, MAX_CACHED_INVARIANT_SLOTS))
            .flatten();
        let guard = compile_fast_inv_guard(left, self.env, self.native);
        if !(cons_fast.is_some()
            || cons_vm.is_some()
            || cons_cache.is_some()
            || !matches!(guard, FastInvGuard::Eval))
        {
            return Err(name);
        }
        let guard_false_u8 = SingleSlotU16Bitmap::from_guard(&guard);
        let allow_multi = cons_fast.is_none();
        let check_cache = matches!(guard, FastInvGuard::Eval)
            .then(|| build_cache_spec(read_mask, MAX_CACHED_INVARIANT_SLOTS))
            .flatten();
        Ok(PlannedCheck {
            name,
            kind: CheckKind::GuardedExpr {
                owner,
                guard,
                guard_false_u8,
                guard_expr: left,
                consequent: right,
                consequent_fast: cons_fast,
                consequent_vm: cons_vm,
                consequent_u8: None,
                consequent_cache: cons_cache,
            },
            read_mask,
            cache: check_cache,
            inc_vm: None,
            packed_u8_ok: PackedVerdictCache::from_mask(read_mask, allow_multi),
        })
    }

    fn global_mask(
        &mut self,
        name: &str,
        slot: usize,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        if let Some(&cached) = self.global_cache.get(&slot) {
            return cached;
        }
        if self.env.constant(name).is_some() || self.env.is_pure_builtin(name) {
            self.global_cache.insert(slot, Some(0));
            return Some(0);
        }
        let (params, body) = self.env.resolved_definition(name, Some(slot))?;
        if !visiting.insert(slot) {
            return None;
        }
        let mut locals = HashSet::new();
        for param in params {
            match *param {
                diodor_eval::Parameter::Value(n) => {
                    locals.insert(n);
                }
                diodor_eval::Parameter::Operator { .. } => {
                    visiting.remove(&slot);
                    return None;
                }
            }
        }
        let res = self.expr_mask(body, &mut locals, visiting);
        visiting.remove(&slot);
        self.global_cache.insert(slot, res);
        res
    }

    fn expr_mask(
        &mut self,
        expr: &'r Expr<'a>,
        locals: &mut HashSet<&'a str>,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::At => Some(0),
            ExprKind::StateRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else {
                    (*slot < 64).then(|| 1_u64 << *slot)
                }
            }
            ExprKind::Identifier(name) => locals.contains(name).then_some(0),
            ExprKind::GlobalRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else {
                    self.global_mask(name, *slot, visiting)
                }
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (!locals.contains(name.text)).then(|| {
                Some(
                    self.exprs_mask(arguments, locals, visiting)?
                        | self.global_mask(name.text, *slot, visiting)?,
                )
            })?,
            ExprKind::Call { name, arguments } => (!locals.contains(name.text)
                && self.env.is_pure_builtin(name.text))
            .then(|| self.exprs_mask(arguments, locals, visiting))?,
            ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
                self.expr_mask(inner, locals, visiting)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                self.exprs_mask(items, locals, visiting)
            }
            _ => self.expr_mask_ops(expr, locals, visiting),
        }
    }

    fn expr_mask_ops(
        &mut self,
        expr: &'r Expr<'a>,
        locals: &mut HashSet<&'a str>,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
                let mut mask = 0_u64;
                for f in fields {
                    mask |= self.expr_mask(&f.value, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::FunctionSet { domain, range } => Some(
                self.expr_mask(domain, locals, visiting)?
                    | self.expr_mask(range, locals, visiting)?,
            ),
            ExprKind::Index { target, arguments } => Some(
                self.expr_mask(target, locals, visiting)?
                    | self.exprs_mask(arguments, locals, visiting)?,
            ),
            ExprKind::Prefix { operator, operand } => {
                let banned = matches!(
                    operator.kind,
                    OperatorKind::Enabled
                        | OperatorKind::Unchanged
                        | OperatorKind::Always
                        | OperatorKind::Eventually
                );
                (!banned).then(|| self.expr_mask(operand, locals, visiting))?
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => (!self.has_symbolic_override && is_pure_binary(operator.kind)).then(|| {
                Some(
                    self.expr_mask(left, locals, visiting)?
                        | self.expr_mask(right, locals, visiting)?,
                )
            })?,
            ExprKind::Postfix { operator, operand } => (operator.kind != OperatorKind::Prime)
                .then(|| self.expr_mask(operand, locals, visiting))?,
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => Some(
                self.expr_mask(condition, locals, visiting)?
                    | self.expr_mask(then_branch, locals, visiting)?
                    | self.expr_mask(else_branch, locals, visiting)?,
            ),
            ExprKind::Junction { items, .. } => {
                let mut mask = 0_u64;
                for item in items {
                    mask |= self.expr_mask(&item.operand, locals, visiting)?;
                }
                Some(mask)
            }
            _ => self.expr_mask_scoped(expr, locals, visiting),
        }
    }

    fn expr_mask_scoped(
        &mut self,
        expr: &'r Expr<'a>,
        locals: &mut HashSet<&'a str>,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Quantifier {
                kind: QuantifierKind::ForAll | QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            }
            | ExprKind::Function { bounds, body } => {
                self.bounds_mask(bounds, body, locals, visiting)
            }
            ExprKind::SetMap { element, bounds } => {
                self.bounds_mask(bounds, element, locals, visiting)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.bounds_mask(std::slice::from_ref(bound), predicate, locals, visiting)
            }
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => {
                let dm = self.expr_mask(domain, locals, visiting)?;
                let mut inner = locals.clone();
                insert_binder(binder, &mut inner);
                Some(dm | self.expr_mask(predicate, &mut inner, visiting)?)
            }
            ExprKind::Let { definitions, body } => {
                let mut inner = locals.clone();
                let mut mask = 0_u64;
                for def in definitions {
                    let LocalDefinitionKind::Operator {
                        name: OperatorName::Named(n),
                        parameters,
                        body: def_body,
                        ..
                    } = &def.kind
                    else {
                        return None;
                    };
                    if !parameters.is_empty() {
                        return None;
                    }
                    mask |= self.expr_mask(def_body, &mut inner, visiting)?;
                    inner.insert(n.text);
                }
                Some(mask | self.expr_mask(body, &mut inner, visiting)?)
            }
            _ => None,
        }
    }

    fn bounds_mask(
        &mut self,
        bounds: &'r [Bound<'a>],
        body: &'r Expr<'a>,
        locals: &mut HashSet<&'a str>,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        let mut mask = 0_u64;
        for b in bounds {
            mask |= self.expr_mask(&b.domain, locals, visiting)?;
        }
        let mut inner = locals.clone();
        for b in bounds {
            insert_binder(&b.binder, &mut inner);
        }
        Some(mask | self.expr_mask(body, &mut inner, visiting)?)
    }

    fn exprs_mask(
        &mut self,
        exprs: &'r [Expr<'a>],
        locals: &mut HashSet<&'a str>,
        visiting: &mut HashSet<usize>,
    ) -> Option<u64> {
        let mut mask = 0_u64;
        for e in exprs {
            mask |= self.expr_mask(e, locals, visiting)?;
        }
        Some(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_slot_u16_bitmap_covers_u8_and_u16_ids() {
        let bitmap = SingleSlotU16Bitmap::new(1);
        assert!(!bitmap.is_set(&[0, 42]));
        bitmap.mark(&[0, 42]);
        assert!(bitmap.is_set(&[0, 42]));
        assert!(bitmap.is_set_u32(&[0, 42]));
        assert!(!bitmap.is_set_u32(&[0, 43]));

        assert!(!bitmap.is_set_u32(&[0, 300]));
        bitmap.mark_u32(&[0, 300]);
        assert!(bitmap.is_set_u32(&[0, 300]));
        assert!(!bitmap.is_set_u32(&[0, 44]));

        bitmap.mark_u32(&[0, u32::from(u16::MAX)]);
        assert!(bitmap.is_set_u32(&[0, u32::from(u16::MAX)]));
        // Out-of-range (>= 65,536) is safely ignored (never false-positive).
        bitmap.mark_u32(&[0, 70_000]);
        assert!(!bitmap.is_set_u32(&[0, 70_000]));
    }

    #[test]
    fn two_slot_verdict_cache_handles_u8_and_overflow_u32_pairs() {
        let cache = PackedVerdictCache::from_mask(Some(0b101), true).expect("two-slot cache");
        assert!(!cache.is_ok_u32(&[12, 0, 34]));
        cache.mark_ok_u32(&[12, 0, 34]);
        assert!(cache.is_ok(&[12, 99, 34]));
        assert!(cache.is_ok_u32(&[12, 777, 34]));
        assert!(!cache.is_ok_u32(&[12, 0, 35]));

        // Overflow path (> 255 in either slot).
        assert!(!cache.is_ok_u32(&[500, 0, 600]));
        cache.mark_ok_u32(&[500, 0, 600]);
        assert!(cache.is_ok_u32(&[500, 123, 600]));
        assert!(!cache.is_ok_u32(&[500, 0, 601]));
        assert!(!cache.is_ok_u32(&[244, 0, 88]));
    }

    #[test]
    fn multi_slot_packed_cache_supports_mixed_u8_and_u16_keys() {
        // 3 slots: up to 20-bit IDs each.
        let c3 = MultiSlotPackedCache::from_mask(0b111).expect("3-slot cache");
        c3.mark_ok_u32(&[1, 2, 3]);
        assert!(c3.is_ok(&[1, 2, 3]));
        assert!(c3.is_ok_u32(&[1, 2, 3]));
        c3.mark_ok_u32(&[1000, 2000, 3000]);
        assert!(c3.is_ok_u32(&[1000, 2000, 3000]));
        assert!(!c3.is_ok_u32(&[1000, 2000, 3001]));

        // 4 slots: 3 u16 + 1 u8, plus 4 x 14-bit fallback.
        let c4 = MultiSlotPackedCache::from_mask(0b1111).expect("4-slot cache");
        c4.mark_ok_u32(&[500, 10, 600, 700]);
        assert!(c4.is_ok_u32(&[500, 10, 600, 700]));
        assert!(!c4.is_ok_u32(&[500, 11, 600, 700]));
        c4.mark_ok_u32(&[400, 500, 600, 700]);
        assert!(c4.is_ok_u32(&[400, 500, 600, 700]));
        assert!(!c4.is_ok_u32(&[400, 500, 600, 701]));
        assert!(c4.pack_key_u32(&[20_000, 20_000, 20_000, 20_000]).is_none());

        // 5 slots: up to 2 u16 + 3 u8.
        let c5 = MultiSlotPackedCache::from_mask(0b1_1111).expect("5-slot cache");
        c5.mark_ok_u32(&[1, 500, 2, 600, 3]);
        assert!(c5.is_ok_u32(&[1, 500, 2, 600, 3]));
        assert!(!c5.is_ok_u32(&[1, 500, 2, 601, 3]));
        assert!(c5.pack_key_u32(&[500, 500, 500, 1, 2]).is_none());
    }
}
