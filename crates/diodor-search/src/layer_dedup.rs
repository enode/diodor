//! Sharded exact same-layer deduplication table for parallel BFS workers.
//!
//! When edge retention and raw-successor observation are disabled, workers can
//! deduplicate same-layer `UnseenDirect` successors directly against a 64-shard
//! table keyed by exact state equality and ordered by `(parent_idx, emit_seq)`.
//! Any successor whose order is strictly greater than the recorded minimum for
//! an equal state is a definite duplicate and collapses into a count on the
//! worker without crossing the coordinator channel.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use rayon::prelude::*;

const SHARD_COUNT: usize = 256;
const SHARD_MASK: usize = SHARD_COUNT - 1;
const ORDER_CHUNK_SHIFT: usize = 9;
const ORDER_CHUNK_SIZE: usize = 1 << ORDER_CHUNK_SHIFT;
const ORDER_CHUNK_MASK: usize = ORDER_CHUNK_SIZE - 1;
const ORDER_MAX_CHUNKS: usize = 256;

struct AtomicOrderSlab {
    chunks: Box<[OnceLock<Box<[AtomicU64]>>]>,
}

impl Default for AtomicOrderSlab {
    fn default() -> Self {
        let chunks: Vec<_> = (0..ORDER_MAX_CHUNKS).map(|_| OnceLock::new()).collect();
        Self {
            chunks: chunks.into_boxed_slice(),
        }
    }
}

impl AtomicOrderSlab {
    #[inline]
    fn set_initial(&self, idx: usize, order: u64) {
        let chunk_idx = idx >> ORDER_CHUNK_SHIFT;
        if let Some(cell) = self.chunks.get(chunk_idx) {
            let chunk = cell.get_or_init(|| {
                (0..ORDER_CHUNK_SIZE)
                    .map(|_| AtomicU64::new(u64::MAX))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            chunk[idx & ORDER_CHUNK_MASK].store(order, Ordering::Release);
        }
    }

    #[inline]
    fn fetch_min(&self, idx: usize, order: u64) -> u64 {
        let chunk_idx = idx >> ORDER_CHUNK_SHIFT;
        if let Some(chunk) = self.chunks.get(chunk_idx).and_then(OnceLock::get) {
            let slot = &chunk[idx & ORDER_CHUNK_MASK];
            let prev = slot.load(Ordering::Relaxed);
            if order < prev {
                slot.store(order, Ordering::Release);
            }
            return prev;
        }
        0
    }

    #[inline]
    fn load(&self, idx: usize) -> u64 {
        let chunk_idx = idx >> ORDER_CHUNK_SHIFT;
        self.chunks
            .get(chunk_idx)
            .and_then(OnceLock::get)
            .map_or(u64::MAX, |chunk| {
                chunk[idx & ORDER_CHUNK_MASK].load(Ordering::Acquire)
            })
    }
}

#[inline]
pub(crate) fn hash_lo32(hash: u64) -> u32 {
    u32::try_from(hash & u64::from(u32::MAX)).unwrap_or(0)
}

const SWAR_ONES: u64 = 0x0101_0101_0101_0101;
const SWAR_HIGHS: u64 = 0x8080_8080_8080_8080;

#[inline]
fn ctrl_byte(tag: u32) -> u8 {
    u8::try_from(tag >> 25).unwrap_or(0) | 0x80
}

#[inline]
fn ctrl_match_mask(ctrl: u64, needle: u8) -> u64 {
    let eq = ctrl ^ (u64::from(needle) * SWAR_ONES);
    eq.wrapping_sub(SWAR_ONES) & !eq & SWAR_HIGHS
}

#[inline]
const fn ctrl_empty_mask(ctrl: u64) -> u64 {
    !ctrl & SWAR_HIGHS
}

#[inline]
fn set_ctrl_byte(ctrls: &mut [u64], idx: usize, byte: u8) {
    let shift = (idx & 7) << 3;
    ctrls[idx >> 3] = (ctrls[idx >> 3] & !(0xff_u64 << shift)) | (u64::from(byte) << shift);
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SwarSlot {
    /// Low 32 bits of the 64-bit state hash.
    pub(crate) hash_lo: u32,
    /// Stored `u32` state or entry index (occupancy is tracked by `ctrls` high bits).
    pub(crate) val: u32,
}

/// 8-slot SWAR open-addressed hash table (7/8 load factor) shared by
/// `DirectVisited` shards and `PackedRowShard`.
#[derive(Clone, Default)]
pub(crate) struct SwarTable {
    ctrls: Vec<u64>,
    slots: Vec<SwarSlot>,
    len: usize,
    group_mask: usize,
}

impl SwarTable {
    pub(crate) fn with_initial_groups() -> Self {
        Self {
            ctrls: vec![0; 2],
            slots: vec![SwarSlot::default(); 16],
            len: 0,
            group_mask: 1,
        }
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn contains_hash(&self, tag: u32) -> bool {
        self.get(tag, |_| true).is_some()
    }

    #[inline]
    pub(crate) fn get(&self, tag: u32, matches: impl FnMut(u32) -> bool) -> Option<u32> {
        self.probe_or_vacant(tag, matches).ok()
    }

    #[inline]
    pub(crate) fn probe_or_vacant(
        &self,
        tag: u32,
        mut matches: impl FnMut(u32) -> bool,
    ) -> Result<u32, Option<usize>> {
        if self.ctrls.is_empty() {
            return Err(None);
        }
        let needle = ctrl_byte(tag);
        let mut g = usize::try_from(tag).unwrap_or(0) & self.group_mask;
        for _ in 0..self.ctrls.len() {
            let ctrl = self.ctrls[g];
            let mut hits = ctrl_match_mask(ctrl, needle);
            let base = g << 3;
            while hits != 0 {
                let lane = usize::try_from(hits.trailing_zeros() >> 3).unwrap_or(0);
                hits &= hits - 1;
                let slot = self.slots[base + lane];
                if slot.hash_lo == tag && matches(slot.val) {
                    return Ok(slot.val);
                }
            }
            let empty = ctrl_empty_mask(ctrl);
            if empty != 0 {
                let fits = (self.len + 1) * 8 < self.slots.len() * 7;
                let lane = usize::try_from(empty.trailing_zeros() >> 3).unwrap_or(0);
                return Err(fits.then_some(base + lane));
            }
            g = (g + 1) & self.group_mask;
        }
        Err(None)
    }

    #[inline]
    pub(crate) fn insert_at(&mut self, pos: usize, tag: u32, val: u32) {
        self.slots[pos] = SwarSlot { hash_lo: tag, val };
        set_ctrl_byte(&mut self.ctrls, pos, ctrl_byte(tag));
        self.len += 1;
    }

    #[inline]
    pub(crate) fn insert_unique_at_vacant(&mut self, tag: u32, val: u32, vacant: Option<usize>) {
        if let Some(pos) = vacant
            && pos < self.slots.len()
            && (self.ctrls[pos >> 3] >> ((pos & 7) << 3)) & 0x80 == 0
            && (self.len + 1) * 8 < self.slots.len() * 7
        {
            self.slots[pos] = SwarSlot { hash_lo: tag, val };
            set_ctrl_byte(&mut self.ctrls, pos, ctrl_byte(tag));
            self.len += 1;
            return;
        }
        self.insert_unique(tag, val);
    }

    pub(crate) fn get_or_insert(
        &mut self,
        tag: u32,
        matches: impl Fn(u32) -> bool,
        next_val: u32,
    ) -> (u32, bool) {
        if (self.len + 1) * 8 >= self.slots.len() * 7 {
            self.grow_to((self.slots.len() * 2).max(16));
        }
        match self.probe_or_vacant(tag, matches) {
            Ok(existing) => (existing, false),
            Err(Some(pos)) => {
                self.slots[pos] = SwarSlot {
                    hash_lo: tag,
                    val: next_val,
                };
                set_ctrl_byte(&mut self.ctrls, pos, ctrl_byte(tag));
                self.len += 1;
                (next_val, true)
            }
            Err(None) => {
                self.insert_unique(tag, next_val);
                (next_val, true)
            }
        }
    }

    pub(crate) fn reserve_for(&mut self, additional: usize) {
        let needed = self.len + additional;
        if needed * 8 >= self.slots.len() * 7 {
            let mut cap = self.slots.len().max(16);
            // bound: capacity doubles until it exceeds `needed * 8 / 7` (at most 64 iterations).
            while needed * 8 >= cap * 7 {
                cap *= 2;
            }
            self.grow_to(cap);
        }
    }

    pub(crate) fn extend_batch(&mut self, batch: &[SwarSlot]) {
        if batch.is_empty() {
            return;
        }
        self.reserve_for(batch.len());
        for &slot in batch {
            self.insert_unique_unchecked(slot);
        }
    }

    pub(crate) fn extend_table(&mut self, other: &Self) {
        if other.len == 0 {
            return;
        }
        self.reserve_for(other.len);
        for (og, &octrl) in other.ctrls.iter().enumerate() {
            let mut occ = octrl & SWAR_HIGHS;
            let obase = og << 3;
            while occ != 0 {
                let olane = usize::try_from(occ.trailing_zeros() >> 3).unwrap_or(0);
                occ &= occ - 1;
                self.insert_unique_unchecked(other.slots[obase + olane]);
            }
        }
    }

    pub(crate) fn grow_to(&mut self, new_cap: usize) {
        let groups = (new_cap >> 3).max(2);
        let old_ctrls = std::mem::replace(&mut self.ctrls, vec![0; groups]);
        let old_slots = std::mem::replace(&mut self.slots, vec![SwarSlot::default(); groups << 3]);
        self.group_mask = groups - 1;
        self.len = 0;
        for (og, &octrl) in old_ctrls.iter().enumerate() {
            let mut occ = octrl & SWAR_HIGHS;
            let obase = og << 3;
            while occ != 0 {
                let olane = usize::try_from(occ.trailing_zeros() >> 3).unwrap_or(0);
                occ &= occ - 1;
                self.insert_unique_unchecked(old_slots[obase + olane]);
            }
        }
    }

    pub(crate) fn insert_unique(&mut self, tag: u32, val: u32) {
        if (self.len + 1) * 8 >= self.slots.len() * 7 {
            self.grow_to((self.slots.len() * 2).max(16));
        }
        self.insert_unique_unchecked(SwarSlot { hash_lo: tag, val });
    }

    fn insert_unique_unchecked(&mut self, entry: SwarSlot) {
        let needle = ctrl_byte(entry.hash_lo);
        let mut g = usize::try_from(entry.hash_lo).unwrap_or(0) & self.group_mask;
        for _ in 0..self.ctrls.len() {
            let empty = ctrl_empty_mask(self.ctrls[g]);
            if empty != 0 {
                let lane = usize::try_from(empty.trailing_zeros() >> 3).unwrap_or(0);
                let pos = (g << 3) + lane;
                self.slots[pos] = entry;
                set_ctrl_byte(&mut self.ctrls, pos, needle);
                self.len += 1;
                return;
            }
            g = (g + 1) & self.group_mask;
        }
    }

    fn clear_for_next_layer(&mut self) {
        if self.len > 0 {
            if self.slots.len() > 256 && self.len * 16 < self.slots.len() {
                self.ctrls = vec![0; 32];
                self.slots = vec![SwarSlot::default(); 256];
                self.group_mask = 31;
            } else {
                self.ctrls.fill(0);
            }
            self.len = 0;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DedupSlot {
    /// Low 32 bits of the 64-bit state hash (shard selection uses bits 32..40).
    hash_lo: u32,
    /// `0` means empty; `idx + 1` indexes `DedupShard::entries` / `PackedRowShard`.
    idx_plus_one: u32,
}

struct DedupEntry<S> {
    state: Arc<S>,
    min_order: u64,
}

const LAYER_ORDER_CHUNK_SHIFT: usize = 8;
const LAYER_ORDER_CHUNK_SIZE: usize = 1 << LAYER_ORDER_CHUNK_SHIFT;
const LAYER_ORDER_CHUNK_MASK: usize = LAYER_ORDER_CHUNK_SIZE - 1;
const LAYER_ORDER_MAX_CHUNKS: usize = 16;
const LAYER_ORDER_CAPACITY: usize = LAYER_ORDER_MAX_CHUNKS * LAYER_ORDER_CHUNK_SIZE;

struct LayerOrderSlab {
    chunks: [OnceLock<Box<[AtomicU64]>>; LAYER_ORDER_MAX_CHUNKS],
}

impl Default for LayerOrderSlab {
    fn default() -> Self {
        Self {
            chunks: [const { OnceLock::new() }; LAYER_ORDER_MAX_CHUNKS],
        }
    }
}

impl LayerOrderSlab {
    #[inline]
    fn set_initial(&self, idx: usize, order: u64) {
        let chunk_idx = idx >> LAYER_ORDER_CHUNK_SHIFT;
        if let Some(cell) = self.chunks.get(chunk_idx) {
            let chunk = cell.get_or_init(|| {
                (0..LAYER_ORDER_CHUNK_SIZE)
                    .map(|_| AtomicU64::new(u64::MAX))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            chunk[idx & LAYER_ORDER_CHUNK_MASK].store(order, Ordering::Release);
        }
    }

    #[inline]
    fn store_min(&self, idx: usize, order: u64) {
        let chunk_idx = idx >> LAYER_ORDER_CHUNK_SHIFT;
        if let Some(chunk) = self.chunks.get(chunk_idx).and_then(OnceLock::get) {
            chunk[idx & LAYER_ORDER_CHUNK_MASK].store(order, Ordering::Release);
        }
    }

    #[inline]
    fn load(&self, idx: usize) -> u64 {
        let chunk_idx = idx >> LAYER_ORDER_CHUNK_SHIFT;
        self.chunks
            .get(chunk_idx)
            .and_then(OnceLock::get)
            .map_or(u64::MAX, |chunk| {
                chunk[idx & LAYER_ORDER_CHUNK_MASK].load(Ordering::Acquire)
            })
    }
}

struct DedupShard<S> {
    slots: Vec<DedupSlot>,
    entries: Vec<DedupEntry<S>>,
    mask: usize,
}

impl<S> Default for DedupShard<S> {
    fn default() -> Self {
        Self {
            slots: vec![DedupSlot::default(); 16],
            entries: Vec::new(),
            mask: 15,
        }
    }
}

impl<S> DedupShard<S> {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let old = std::mem::replace(&mut self.slots, vec![DedupSlot::default(); new_cap]);
        self.mask = new_cap - 1;
        for slot in old {
            if slot.idx_plus_one == 0 {
                continue;
            }
            let mut pos = usize::try_from(slot.hash_lo).unwrap_or(0) & self.mask;
            for _ in 0..self.slots.len() {
                if self.slots[pos].idx_plus_one == 0 {
                    self.slots[pos] = slot;
                    break;
                }
                pos = (pos + 1) & self.mask;
            }
        }
    }

    fn insert_unique_unchecked(
        &mut self,
        orders: &LayerOrderSlab,
        hash: u64,
        order: u64,
        state: S,
    ) -> (Arc<S>, u32) {
        let tag = hash_lo32(hash);
        let mut pos = usize::try_from(tag).unwrap_or(0) & self.mask;
        for _ in 0..self.slots.len() {
            if self.slots[pos].idx_plus_one == 0 {
                let entry_idx = self.entries.len();
                let idx = u32::try_from(entry_idx).unwrap_or(u32::MAX - 1);
                if entry_idx < LAYER_ORDER_CAPACITY {
                    orders.set_initial(entry_idx, order);
                }
                let arc = Arc::new(state);
                self.entries.push(DedupEntry {
                    state: Arc::clone(&arc),
                    min_order: order,
                });
                self.slots[pos] = DedupSlot {
                    hash_lo: tag,
                    idx_plus_one: idx + 1,
                };
                if self.entries.len() * 4 >= self.slots.len() * 3 {
                    self.grow();
                }
                return (arc, idx);
            }
            pos = (pos + 1) & self.mask;
        }
        self.grow();
        self.insert_unique_unchecked(orders, hash, order, state)
    }

    fn probe_or_insert(
        &mut self,
        orders: &LayerOrderSlab,
        hash: u64,
        order: u64,
        state: S,
        equals: impl Fn(&S, &S) -> bool,
    ) -> Result<(Arc<S>, u32), S> {
        let tag = hash_lo32(hash);
        let mut pos = usize::try_from(tag).unwrap_or(0) & self.mask;
        for _ in 0..self.slots.len() {
            let slot = self.slots[pos];
            if slot.idx_plus_one == 0 {
                let entry_idx = self.entries.len();
                let idx = u32::try_from(entry_idx).unwrap_or(u32::MAX - 1);
                if entry_idx < LAYER_ORDER_CAPACITY {
                    orders.set_initial(entry_idx, order);
                }
                let arc = Arc::new(state);
                self.entries.push(DedupEntry {
                    state: Arc::clone(&arc),
                    min_order: order,
                });
                self.slots[pos] = DedupSlot {
                    hash_lo: tag,
                    idx_plus_one: idx + 1,
                };
                if self.entries.len() * 4 >= self.slots.len() * 3 {
                    self.grow();
                }
                return Ok((arc, idx));
            }
            if slot.hash_lo == tag {
                let idx = slot.idx_plus_one - 1;
                let entry_idx = usize::try_from(idx).unwrap_or(0);
                if equals(&self.entries[entry_idx].state, &state) {
                    if order < self.entries[entry_idx].min_order {
                        self.entries[entry_idx].min_order = order;
                        if entry_idx < LAYER_ORDER_CAPACITY {
                            orders.store_min(entry_idx, order);
                        }
                        return Ok((Arc::new(state), idx));
                    }
                    return Err(state);
                }
            }
            pos = (pos + 1) & self.mask;
        }
        Err(state)
    }

    fn probe_existing_duplicate(
        &self,
        hash: u64,
        order: u64,
        mut matches: impl FnMut(&S) -> bool,
    ) -> bool {
        let tag = hash_lo32(hash);
        let mut pos = usize::try_from(tag).unwrap_or(0) & self.mask;
        for _ in 0..self.slots.len() {
            let slot = self.slots[pos];
            if slot.idx_plus_one == 0 {
                return false;
            }
            if slot.hash_lo == tag {
                let entry_idx = usize::try_from(slot.idx_plus_one - 1).unwrap_or(0);
                let entry = &self.entries[entry_idx];
                if matches(&entry.state) {
                    return order > entry.min_order;
                }
            }
            pos = (pos + 1) & self.mask;
        }
        false
    }
}

/// Result of probing [`LayerDedupTable`] for a candidate state.
pub(crate) enum DedupOutcome<S> {
    /// Definitely superseded by an equal state with a smaller `(parent, seq)`.
    Duplicate(S),
    /// Currently holds the smallest `(parent, seq)` seen for this state.
    Tentative {
        state: Arc<S>,
        shard_idx: u16,
        entry_idx: u32,
    },
}

#[repr(align(128))]
struct AlignedDedupShard<S> {
    bloom: [AtomicU64; 4],
    orders: LayerOrderSlab,
    shard: Mutex<DedupShard<S>>,
}

impl<S> Default for AlignedDedupShard<S> {
    fn default() -> Self {
        Self {
            bloom: [const { AtomicU64::new(0) }; 4],
            orders: LayerOrderSlab::default(),
            shard: Mutex::new(DedupShard::default()),
        }
    }
}

impl<S> AlignedDedupShard<S> {
    #[inline]
    fn bloom_bits(hash: u64) -> (usize, u64, usize, u64) {
        let h1 = usize::try_from(hash & 255).unwrap_or(0);
        let h2 = usize::try_from((hash >> 16) & 255).unwrap_or(0);
        (h1 >> 6, 1_u64 << (h1 & 63), h2 >> 6, 1_u64 << (h2 & 63))
    }

    #[inline]
    fn bloom_insert(&self, hash: u64) {
        let (w1, b1, w2, b2) = Self::bloom_bits(hash);
        if (self.bloom[w1].load(Ordering::Relaxed) & b1) == 0 {
            self.bloom[w1].fetch_or(b1, Ordering::Relaxed);
        }
        if (self.bloom[w2].load(Ordering::Relaxed) & b2) == 0 {
            self.bloom[w2].fetch_or(b2, Ordering::Relaxed);
        }
    }

    #[inline]
    fn bloom_may_contain(&self, hash: u64) -> bool {
        let (w1, b1, w2, b2) = Self::bloom_bits(hash);
        (self.bloom[w1].load(Ordering::Relaxed) & b1) != 0
            && (self.bloom[w2].load(Ordering::Relaxed) & b2) != 0
    }
}

/// 256-shard exact same-layer deduplication table shared across BFS workers.
pub(crate) struct LayerDedupTable<S> {
    shards: OnceLock<Box<[AlignedDedupShard<S>]>>,
}

impl<S> LayerDedupTable<S> {
    pub(crate) const fn new() -> Self {
        Self {
            shards: OnceLock::new(),
        }
    }

    #[inline]
    fn shards(&self) -> &[AlignedDedupShard<S>] {
        self.shards.get_or_init(|| {
            (0..SHARD_COUNT)
                .map(|_| AlignedDedupShard::default())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
    }

    #[inline]
    fn shard_index(hash: u64) -> usize {
        let mask_u64 = u64::try_from(SHARD_MASK).unwrap_or(0);
        usize::try_from((hash >> 32) & mask_u64).unwrap_or(0)
    }

    pub(crate) fn probe_or_insert(
        &self,
        hash: u64,
        order: u64,
        state: S,
        equals: impl Fn(&S, &S) -> bool,
    ) -> DedupOutcome<S> {
        let shard_idx = Self::shard_index(hash);
        let aligned = &self.shards()[shard_idx];
        let outcome = {
            let mut shard = aligned.shard.lock().unwrap_or_else(PoisonError::into_inner);
            if aligned.bloom_may_contain(hash) {
                let res = shard.probe_or_insert(&aligned.orders, hash, order, state, equals);
                if res.is_ok() {
                    aligned.bloom_insert(hash);
                }
                res
            } else {
                let inserted = shard.insert_unique_unchecked(&aligned.orders, hash, order, state);
                aligned.bloom_insert(hash);
                Ok(inserted)
            }
        };
        match outcome {
            Ok((state, entry_idx)) => DedupOutcome::Tentative {
                state,
                shard_idx: u16::try_from(shard_idx).unwrap_or(0),
                entry_idx,
            },
            Err(rejected) => DedupOutcome::Duplicate(rejected),
        }
    }

    pub(crate) fn probe_existing_duplicate(
        &self,
        hash: u64,
        order: u64,
        matches: impl FnMut(&S) -> bool,
    ) -> bool {
        let Some(shards) = self.shards.get() else {
            return false;
        };
        let aligned = &shards[Self::shard_index(hash)];
        if !aligned.bloom_may_contain(hash) {
            return false;
        }
        let shard = aligned.shard.lock().unwrap_or_else(PoisonError::into_inner);
        shard.probe_existing_duplicate(hash, order, matches)
    }

    #[inline]
    pub(crate) fn is_winner(&self, shard_idx: u16, entry_idx: u32, order: u64) -> bool {
        let Some(shards) = self.shards.get() else {
            return false;
        };
        let aligned = &shards[usize::from(shard_idx)];
        let idx = usize::try_from(entry_idx).unwrap_or(0);
        if idx < LAYER_ORDER_CAPACITY {
            return aligned.orders.load(idx) == order;
        }
        let shard = aligned.shard.lock().unwrap_or_else(PoisonError::into_inner);
        shard.entries[idx].min_order == order
    }
}

const EXACT_CACHE_SETS: usize = 256;
const EXACT_CACHE_MASK: u64 = 255;

enum CachedExact<T> {
    Shared(Arc<T>),
    Owned(T),
}

impl<T> CachedExact<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        match self {
            Self::Shared(arc) => arc,
            Self::Owned(val) => val,
        }
    }
}

type ExactCacheSet<T> = [Option<(u64, CachedExact<T>)>; 2];

/// Per-worker 2-way exact same-layer deduplication cache for states/keys that
/// bypass `PackedRowDedup`. Because a worker processes `(parent_id, emit_seq)`
/// in strictly increasing order within a layer, any exact repeat of an item
/// already inserted into the shared [`LayerDedupTable`] is guaranteed to have a
/// larger order and can be dropped locally without locking the shard mutex.
pub(crate) struct WorkerExactDedupCache<T> {
    sets: Vec<ExactCacheSet<T>>,
    #[cfg(debug_assertions)]
    last_order: Option<u64>,
}

impl<T> WorkerExactDedupCache<T> {
    pub(crate) const fn new() -> Self {
        Self {
            sets: Vec::new(),
            #[cfg(debug_assertions)]
            last_order: None,
        }
    }

    #[inline]
    fn set_index(hash: u64) -> usize {
        usize::try_from((hash ^ (hash >> 32)) & EXACT_CACHE_MASK).unwrap_or(0)
    }

    #[inline]
    pub(crate) fn assert_monotonic_order(&mut self, order: u64) {
        #[cfg(debug_assertions)]
        {
            if let Some(prev) = self.last_order {
                debug_assert!(
                    order > prev,
                    "worker exact dedup order must strictly increase within a layer"
                );
            }
            self.last_order = Some(order);
        }
        #[cfg(not(debug_assertions))]
        let _ = order;
    }

    #[inline]
    pub(crate) fn contains(&self, hash: u64, mut matches: impl FnMut(&T) -> bool) -> bool {
        if self.sets.is_empty() {
            return false;
        }
        let pair = &self.sets[Self::set_index(hash)];
        if let Some((h, val)) = &pair[0]
            && *h == hash
            && matches(val.as_ref())
        {
            return true;
        }
        if let Some((h, val)) = &pair[1]
            && *h == hash
            && matches(val.as_ref())
        {
            return true;
        }
        false
    }

    #[inline]
    fn insert_item(&mut self, hash: u64, item: CachedExact<T>) {
        if self.sets.is_empty() {
            self.sets.resize_with(EXACT_CACHE_SETS, || [None, None]);
        }
        let pair = &mut self.sets[Self::set_index(hash)];
        let prev = pair[0].replace((hash, item));
        pair[1] = prev;
    }

    #[inline]
    pub(crate) fn insert_shared(&mut self, hash: u64, value: Arc<T>) {
        self.insert_item(hash, CachedExact::Shared(value));
    }

    #[inline]
    pub(crate) fn insert_owned(&mut self, hash: u64, value: T) {
        self.insert_item(hash, CachedExact::Owned(value));
    }
}

enum ShardRows {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl ShardRows {
    const fn new() -> Self {
        Self::U8(Vec::new())
    }

    fn widen_to_u16(&mut self) {
        if let Self::U8(v) = self {
            let widened: Vec<u16> = v.iter().map(|&x| u16::from(x)).collect();
            *self = Self::U16(widened);
        }
    }

    fn widen_to_u32(&mut self) {
        match self {
            Self::U8(v) => {
                let widened: Vec<u32> = v.iter().map(|&x| u32::from(x)).collect();
                *self = Self::U32(widened);
            }
            Self::U16(v) => {
                let widened: Vec<u32> = v.iter().map(|&x| u32::from(x)).collect();
                *self = Self::U32(widened);
            }
            Self::U32(_) => {}
        }
    }

    #[inline]
    fn extend_from_u32_slice(&mut self, row: &[u32]) {
        match self {
            Self::U8(v) => {
                let start = v.len();
                v.reserve(row.len());
                for &x in row {
                    if let Ok(b) = u8::try_from(x) {
                        v.push(b);
                    } else {
                        v.truncate(start);
                        if row.iter().all(|&y| u16::try_from(y).is_ok()) {
                            self.widen_to_u16();
                            if let Self::U16(v16) = self {
                                v16.extend(row.iter().map(|&y| u16::try_from(y).unwrap_or(0)));
                            }
                        } else {
                            self.widen_to_u32();
                            if let Self::U32(v32) = self {
                                v32.extend_from_slice(row);
                            }
                        }
                        return;
                    }
                }
            }
            Self::U16(v) => {
                let start = v.len();
                v.reserve(row.len());
                for &x in row {
                    if let Ok(s) = u16::try_from(x) {
                        v.push(s);
                    } else {
                        v.truncate(start);
                        self.widen_to_u32();
                        if let Self::U32(v32) = self {
                            v32.extend_from_slice(row);
                        }
                        return;
                    }
                }
            }
            Self::U32(v) => v.extend_from_slice(row),
        }
    }

    #[inline]
    fn extend_from_u8_slice(&mut self, row: &[u8]) {
        match self {
            Self::U8(v) => v.extend_from_slice(row),
            Self::U16(v) => v.extend(row.iter().map(|&x| u16::from(x))),
            Self::U32(v) => v.extend(row.iter().map(|&x| u32::from(x))),
        }
    }

    #[inline]
    fn extend_from_u16_slice(&mut self, row: &[u16]) {
        match self {
            Self::U8(v) => {
                let start = v.len();
                v.reserve(row.len());
                for &x in row {
                    if let Ok(b) = u8::try_from(x) {
                        v.push(b);
                    } else {
                        v.truncate(start);
                        self.widen_to_u16();
                        if let Self::U16(v16) = self {
                            v16.extend_from_slice(row);
                        }
                        return;
                    }
                }
            }
            Self::U16(v) => v.extend_from_slice(row),
            Self::U32(v) => v.extend(row.iter().map(|&x| u32::from(x))),
        }
    }

    #[inline]
    fn row_equals_u8(&self, start: usize, row: &[u8]) -> bool {
        let width = row.len();
        match self {
            Self::U8(v) => v[start..start + width] == *row,
            Self::U16(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u16::from(b)),
            Self::U32(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u32::from(b)),
        }
    }

    #[inline]
    fn row_equals_u16(&self, start: usize, row: &[u16]) -> bool {
        let width = row.len();
        match self {
            Self::U8(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| u16::from(a) == b),
            Self::U16(v) => v[start..start + width] == *row,
            Self::U32(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u32::from(b)),
        }
    }

    #[inline]
    fn row_equals(&self, start: usize, row: &[u32]) -> bool {
        let width = row.len();
        match self {
            Self::U8(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| u32::from(a) == b),
            Self::U16(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| u32::from(a) == b),
            Self::U32(v) => v[start..start + width] == *row,
        }
    }

    #[inline]
    fn copy_row_into(&self, start: usize, width: usize, out: &mut Vec<u32>) {
        out.clear();
        match self {
            Self::U8(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
            Self::U16(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
            Self::U32(v) => out.extend_from_slice(&v[start..start + width]),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::U8(v) => v.clear(),
            Self::U16(_) | Self::U32(_) => *self = Self::U8(Vec::new()),
        }
    }
}

struct PackedRowShard {
    table: SwarTable,
    rows: ShardRows,
    row_width: usize,
}

#[repr(align(128))]
struct AlignedPackedShard(Mutex<PackedRowShard>);

impl Default for PackedRowShard {
    fn default() -> Self {
        Self {
            table: SwarTable::with_initial_groups(),
            rows: ShardRows::new(),
            row_width: 0,
        }
    }
}

/// Outcome of probing or inserting a packed row in [`PackedRowDedup`].
pub(crate) enum PackedRowProbe {
    /// This candidate is the current minimum-order winner for its packed row.
    Winner { shard_idx: u16, entry_idx: u32 },
    /// An earlier-order candidate for the same packed row already won.
    Duplicate,
    /// The target shard reached its slab capacity; caller must fall back to exact admission.
    Full,
}

enum ShardProbe {
    Winner(u32),
    Duplicate,
    Full,
}

impl PackedRowShard {
    #[inline]
    fn probe_or_insert_with(
        &mut self,
        orders: &AtomicOrderSlab,
        hash: u64,
        order: u64,
        width: usize,
        row_equals: impl Fn(&ShardRows, usize) -> bool,
        extend_row: impl FnOnce(&mut ShardRows),
    ) -> ShardProbe {
        if self.row_width == 0 {
            self.row_width = width;
        }
        let tag = hash_lo32(hash);
        match self.table.probe_or_vacant(tag, |idx| {
            let entry_idx = usize::try_from(idx).unwrap_or(0);
            row_equals(&self.rows, entry_idx * width)
        }) {
            Ok(idx) => {
                let entry_idx = usize::try_from(idx).unwrap_or(0);
                let prev = orders.fetch_min(entry_idx, order);
                if order <= prev {
                    ShardProbe::Winner(idx)
                } else {
                    ShardProbe::Duplicate
                }
            }
            Err(vacant) => {
                let entry_idx = self.table.len();
                if entry_idx >= ORDER_MAX_CHUNKS * ORDER_CHUNK_SIZE {
                    return ShardProbe::Full;
                }
                let Ok(idx) = u32::try_from(entry_idx) else {
                    return ShardProbe::Full;
                };
                orders.set_initial(entry_idx, order);
                extend_row(&mut self.rows);
                if let Some(pos) = vacant {
                    self.table.insert_at(pos, tag, idx);
                } else {
                    self.table.insert_unique(tag, idx);
                }
                ShardProbe::Winner(idx)
            }
        }
    }

    fn probe_or_insert_u8(
        &mut self,
        orders: &AtomicOrderSlab,
        hash: u64,
        order: u64,
        row: &[u8],
    ) -> ShardProbe {
        self.probe_or_insert_with(
            orders,
            hash,
            order,
            row.len(),
            |rows, start| rows.row_equals_u8(start, row),
            |rows| rows.extend_from_u8_slice(row),
        )
    }

    fn probe_or_insert_u16(
        &mut self,
        orders: &AtomicOrderSlab,
        hash: u64,
        order: u64,
        row: &[u16],
    ) -> ShardProbe {
        self.probe_or_insert_with(
            orders,
            hash,
            order,
            row.len(),
            |rows, start| rows.row_equals_u16(start, row),
            |rows| rows.extend_from_u16_slice(row),
        )
    }

    fn probe_or_insert(
        &mut self,
        orders: &AtomicOrderSlab,
        hash: u64,
        order: u64,
        row: &[u32],
    ) -> ShardProbe {
        self.probe_or_insert_with(
            orders,
            hash,
            order,
            row.len(),
            |rows, start| rows.row_equals(start, row),
            |rows| rows.extend_from_u32_slice(row),
        )
    }
}

/// 256-shard pre-materialization same-layer deduplication table keyed by exact
/// frozen-dictionary packed rows. `min_order` updates are serialized by the
/// shard mutex; `is_winner` reads them lock-free via acquire loads.
pub(crate) struct PackedRowDedup {
    shards: Box<[AlignedPackedShard]>,
    orders: Box<[AtomicOrderSlab]>,
}

impl PackedRowDedup {
    pub(crate) fn new() -> Self {
        let shards: Vec<_> = (0..SHARD_COUNT)
            .map(|_| AlignedPackedShard(Mutex::new(PackedRowShard::default())))
            .collect();
        let orders: Vec<_> = (0..SHARD_COUNT)
            .map(|_| AtomicOrderSlab::default())
            .collect();
        Self {
            shards: shards.into_boxed_slice(),
            orders: orders.into_boxed_slice(),
        }
    }

    #[inline]
    pub(crate) fn shard_index(hash: u64) -> u16 {
        let mask_u64 = u64::try_from(SHARD_MASK).unwrap_or(0);
        u16::try_from((hash >> 32) & mask_u64).unwrap_or(0)
    }

    #[inline]
    fn probe_or_insert_locked(
        &self,
        hash: u64,
        probe: impl FnOnce(&mut PackedRowShard, &AtomicOrderSlab) -> ShardProbe,
    ) -> PackedRowProbe {
        let mask_u64 = u64::try_from(SHARD_MASK).unwrap_or(0);
        let shard_idx = usize::try_from((hash >> 32) & mask_u64).unwrap_or(0);
        let mut shard = self.shards[shard_idx]
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match probe(&mut shard, &self.orders[shard_idx]) {
            ShardProbe::Winner(entry_idx) => PackedRowProbe::Winner {
                shard_idx: u16::try_from(shard_idx).unwrap_or(0),
                entry_idx,
            },
            ShardProbe::Duplicate => PackedRowProbe::Duplicate,
            ShardProbe::Full => PackedRowProbe::Full,
        }
    }

    pub(crate) fn probe_or_insert_u8(&self, hash: u64, order: u64, row: &[u8]) -> PackedRowProbe {
        self.probe_or_insert_locked(hash, |shard, orders| {
            shard.probe_or_insert_u8(orders, hash, order, row)
        })
    }

    pub(crate) fn probe_or_insert_u16(&self, hash: u64, order: u64, row: &[u16]) -> PackedRowProbe {
        self.probe_or_insert_locked(hash, |shard, orders| {
            shard.probe_or_insert_u16(orders, hash, order, row)
        })
    }

    pub(crate) fn probe_or_insert(&self, hash: u64, order: u64, row: &[u32]) -> PackedRowProbe {
        self.probe_or_insert_locked(hash, |shard, orders| {
            shard.probe_or_insert(orders, hash, order, row)
        })
    }

    #[inline]
    pub(crate) fn is_winner(&self, shard_idx: u16, entry_idx: u32, order: u64) -> bool {
        let idx = usize::try_from(entry_idx).unwrap_or(0);
        self.orders[usize::from(shard_idx)].load(idx) == order
    }

    pub(crate) fn copy_row(&self, shard_idx: u16, entry_idx: u32, out: &mut Vec<u32>) {
        let shard = self.shards[usize::from(shard_idx)]
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let idx = usize::try_from(entry_idx).unwrap_or(0);
        let start = idx * shard.row_width;
        shard.rows.copy_row_into(start, shard.row_width, out);
    }

    pub(crate) fn into_unlocked(self) -> UnlockedPackedRows {
        let shards = self
            .shards
            .into_vec()
            .into_iter()
            .map(|m| m.0.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect();
        UnlockedPackedRows {
            shards,
            orders: self.orders,
        }
    }
}

pub(crate) struct UnlockedPackedRows {
    shards: Vec<PackedRowShard>,
    orders: Box<[AtomicOrderSlab]>,
}

impl UnlockedPackedRows {
    #[inline]
    pub(crate) fn all_u8(&self) -> bool {
        self.shards
            .iter()
            .all(|s| matches!(s.rows, ShardRows::U8(_)))
    }

    #[inline]
    pub(crate) fn row_u8(&self, shard_idx: u16, entry_idx: u32) -> Option<&[u8]> {
        let shard = &self.shards[usize::from(shard_idx)];
        let ShardRows::U8(v) = &shard.rows else {
            return None;
        };
        let idx = usize::try_from(entry_idx).unwrap_or(0);
        let start = idx * shard.row_width;
        Some(&v[start..start + shard.row_width])
    }

    #[inline]
    pub(crate) fn copy_row_into(&self, shard_idx: u16, entry_idx: u32, out: &mut Vec<u32>) {
        let shard = &self.shards[usize::from(shard_idx)];
        let idx = usize::try_from(entry_idx).unwrap_or(0);
        let start = idx * shard.row_width;
        shard.rows.copy_row_into(start, shard.row_width, out);
    }

    fn clear_for_next_layer(mut shard: PackedRowShard) -> AlignedPackedShard {
        if shard.table.len() > 0 {
            shard.table.clear_for_next_layer();
            shard.rows.clear();
        }
        AlignedPackedShard(Mutex::new(shard))
    }

    pub(crate) fn into_cleared_dedup(self) -> PackedRowDedup {
        let total_entries: usize = self.shards.iter().map(|s| s.table.len()).sum();
        let shards: Vec<_> = if total_entries >= 4096 {
            self.shards
                .into_par_iter()
                .map(Self::clear_for_next_layer)
                .collect()
        } else {
            self.shards
                .into_iter()
                .map(Self::clear_for_next_layer)
                .collect()
        };
        PackedRowDedup {
            shards: shards.into_boxed_slice(),
            orders: self.orders,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        DedupOutcome, LayerDedupTable, PackedRowDedup, PackedRowProbe, WorkerExactDedupCache,
    };

    #[test]
    fn layer_dedup_lock_free_is_winner_and_worker_exact_cache() {
        let table = LayerDedupTable::<u64>::new();
        // Order 0 must work properly (not confused with uninitialized slab slots).
        let (shard_a, entry_a) = match table.probe_or_insert(0x100, 0, 42, |a, b| a == b) {
            DedupOutcome::Tentative {
                state,
                shard_idx,
                entry_idx,
            } => {
                assert_eq!(*state, 42);
                (shard_idx, entry_idx)
            }
            DedupOutcome::Duplicate(_) => panic!("first insert must win"),
        };
        assert!(table.is_winner(shard_a, entry_a, 0));
        assert!(!table.is_winner(shard_a, entry_a, 1));
        assert!(matches!(
            table.probe_or_insert(0x100, 5, 42, |a, b| a == b),
            DedupOutcome::Duplicate(42)
        ));

        // Lower order supersedes previous tentative winner in lock-free slab.
        let (shard_b, entry_b) = match table.probe_or_insert(0x200, 10, 99, |a, b| a == b) {
            DedupOutcome::Tentative {
                shard_idx,
                entry_idx,
                ..
            } => (shard_idx, entry_idx),
            DedupOutcome::Duplicate(_) => panic!("first insert must win"),
        };
        assert!(table.is_winner(shard_b, entry_b, 10));
        let (shard_b2, entry_b2) = match table.probe_or_insert(0x200, 3, 99, |a, b| a == b) {
            DedupOutcome::Tentative {
                shard_idx,
                entry_idx,
                ..
            } => (shard_idx, entry_idx),
            DedupOutcome::Duplicate(_) => panic!("smaller order must supersede"),
        };
        assert_eq!((shard_b, entry_b), (shard_b2, entry_b2));
        assert!(!table.is_winner(shard_b, entry_b, 10));
        assert!(table.is_winner(shard_b, entry_b, 3));

        // WorkerExactDedupCache 2-way behavior with shared + owned entries.
        let mut cache = WorkerExactDedupCache::<u64>::new();
        assert!(!cache.contains(0xabc, |v| *v == 1));
        cache.insert_shared(0xabc, Arc::new(1));
        cache.insert_owned(0xabc, 2);
        assert!(cache.contains(0xabc, |v| *v == 1));
        assert!(cache.contains(0xabc, |v| *v == 2));
        assert!(!cache.contains(0xabc, |v| *v == 3));
        // Third insert in same set evicts the oldest entry (1).
        cache.insert_owned(0xabc, 3);
        assert!(cache.contains(0xabc, |v| *v == 3));
        assert!(cache.contains(0xabc, |v| *v == 2));
        assert!(!cache.contains(0xabc, |v| *v == 1));
    }

    #[test]
    fn packed_row_dedup_grow_clear_reinsert_has_no_stale_matches() {
        let dedup = PackedRowDedup::new();
        // Insert enough rows into shard 0 (bits 32..38 == 0) to force multiple grows.
        for i in 0_u16..300 {
            let hash = u64::from(i.wrapping_mul(26543)) | (u64::from(i) << 40);
            let row = [
                u8::try_from(i & 0xff).unwrap_or(0),
                u8::try_from(i >> 8).unwrap_or(0),
            ];
            let order = u64::from(i) + 1;
            assert!(matches!(
                dedup.probe_or_insert_u8(hash, order, &row),
                PackedRowProbe::Winner { .. }
            ));
            // Higher order for same row must be reported as duplicate.
            assert!(matches!(
                dedup.probe_or_insert_u8(hash, order + 10_000, &row),
                PackedRowProbe::Duplicate
            ));
        }
        // Clear via ctrls-only layer reset and re-insert the exact same rows with higher orders.
        let cleared = dedup.into_unlocked().into_cleared_dedup();
        for i in 0_u16..300 {
            let hash = u64::from(i.wrapping_mul(26543)) | (u64::from(i) << 40);
            let row = [
                u8::try_from(i & 0xff).unwrap_or(0),
                u8::try_from(i >> 8).unwrap_or(0),
            ];
            let order = u64::from(i) + 50_000;
            assert!(matches!(
                cleared.probe_or_insert_u8(hash, order, &row),
                PackedRowProbe::Winner { .. }
            ));
        }
    }

    #[test]
    fn packed_row_dedup_native_u16_insert_and_dedup() {
        let dedup = PackedRowDedup::new();
        let row_a = [0_u16, 300, 1024, 7];
        let row_b = [0_u16, 301, 1024, 7];
        assert!(matches!(
            dedup.probe_or_insert_u16(0x1234_5678, 10, &row_a),
            PackedRowProbe::Winner { .. }
        ));
        assert!(matches!(
            dedup.probe_or_insert_u16(0x1234_5678, 20, &row_a),
            PackedRowProbe::Duplicate
        ));
        assert!(matches!(
            dedup.probe_or_insert_u16(0x1234_5678, 5, &row_a),
            PackedRowProbe::Winner { .. }
        ));
        assert!(matches!(
            dedup.probe_or_insert_u16(0x1234_5678, 15, &row_b),
            PackedRowProbe::Winner { .. }
        ));
    }
}
