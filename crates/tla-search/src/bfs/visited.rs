use std::hash::{BuildHasher as _, BuildHasherDefault, Hash, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::StateId;
use crate::layer_dedup::{SwarSlot, SwarTable, hash_lo32};

const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    const fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0_u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_ne_bytes(tail));
        }
        self.mix(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.mix(u64::try_from(value).unwrap_or(u64::MAX));
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.mix(u64::from(value.cast_unsigned()));
    }
}

pub(super) type FastBuildHasher = BuildHasherDefault<FastHasher>;

pub(super) const VISITED_SHARDS: usize = 64;
pub(super) const VISITED_SHARD_MASK: u64 = 63;

pub(super) type VisitedSlot = SwarSlot;
pub(super) type VisitedShard = SwarTable;

#[inline]
fn visited_shard_index(hash: u64) -> usize {
    usize::try_from((hash >> 32) & VISITED_SHARD_MASK).unwrap_or(0)
}

#[inline]
pub(super) fn slot_index(hash: u64, mask: usize) -> usize {
    let mask_u64 = u64::try_from(mask).unwrap_or(u64::MAX);
    usize::try_from(hash & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn state_id_from_u32(val: u32) -> StateId {
    StateId(usize::try_from(val).unwrap_or(0))
}

#[inline]
pub(super) fn u32_from_state_id(id: StateId) -> u32 {
    if let Ok(limit) = usize::try_from(u32::MAX - 1) {
        assert!(
            id.index() < limit,
            "state id exceeds 32-bit direct visited table capacity"
        );
    }
    u32::try_from(id.index()).unwrap_or(u32::MAX - 1)
}

#[derive(Default)]
pub(super) struct DirectVisited {
    shards: Box<[VisitedShard]>,
}

impl DirectVisited {
    pub(super) fn ensure_shards(&mut self) -> &mut [VisitedShard] {
        if self.shards.is_empty() {
            self.shards = vec![VisitedShard::default(); VISITED_SHARDS].into_boxed_slice();
        }
        &mut self.shards
    }

    #[inline]
    pub(super) fn contains_hash(&self, hash: u64) -> bool {
        if self.shards.is_empty() {
            return false;
        }
        self.shards[visited_shard_index(hash)].contains_hash(hash_lo32(hash))
    }

    pub(super) fn probe_or_vacant(
        &self,
        hash: u64,
        mut matches: impl FnMut(StateId) -> bool,
    ) -> Result<StateId, Option<(usize, usize)>> {
        if self.shards.is_empty() {
            return Err(None);
        }
        let shard_idx = visited_shard_index(hash);
        self.shards[shard_idx]
            .probe_or_vacant(hash_lo32(hash), |val| matches(state_id_from_u32(val)))
            .map(state_id_from_u32)
            .map_err(|opt| opt.map(|slot_idx| (shard_idx, slot_idx)))
    }

    pub(super) fn insert_unique_at_vacant(
        &mut self,
        hash: u64,
        id: StateId,
        vacant: Option<(usize, usize)>,
    ) {
        if let Some((shard_idx, slot_idx)) = vacant
            && let Some(shard) = self.shards.get_mut(shard_idx)
        {
            shard.insert_unique_at_vacant(hash_lo32(hash), u32_from_state_id(id), Some(slot_idx));
            return;
        }
        self.insert_unique(hash, id);
    }

    pub(super) fn get(
        &self,
        hash: u64,
        mut matches: impl FnMut(StateId) -> bool,
    ) -> Option<StateId> {
        if self.shards.is_empty() {
            return None;
        }
        self.shards[visited_shard_index(hash)]
            .get(hash_lo32(hash), |val| matches(state_id_from_u32(val)))
            .map(state_id_from_u32)
    }

    pub(super) fn get_or_insert(
        &mut self,
        hash: u64,
        matches: impl Fn(StateId) -> bool,
        next_id: StateId,
    ) -> (StateId, bool) {
        let shard = &mut self.ensure_shards()[visited_shard_index(hash)];
        let (val, inserted) = shard.get_or_insert(
            hash_lo32(hash),
            |v| matches(state_id_from_u32(v)),
            u32_from_state_id(next_id),
        );
        (state_id_from_u32(val), inserted)
    }

    pub(super) fn insert_unique(&mut self, hash: u64, id: StateId) {
        let shard = &mut self.ensure_shards()[visited_shard_index(hash)];
        shard.insert_unique(hash_lo32(hash), u32_from_state_id(id));
    }

    pub(super) fn extend_from_layer(&mut self, other: &LayerDirectVisited) {
        if other.pending_len > 0 {
            let shards = self.ensure_shards();
            if other.pending_len >= 1024 {
                shards
                    .par_iter_mut()
                    .zip(other.pending.par_iter())
                    .for_each(|(shard, batch)| shard.extend_batch(batch));
            } else {
                for (shard, batch) in shards.iter_mut().zip(other.pending.iter()) {
                    shard.extend_batch(batch);
                }
            }
            return;
        }
        if other.table.shards.is_empty() {
            return;
        }
        let shards = self.ensure_shards();
        let total: usize = other.table.shards.iter().map(SwarTable::len).sum();
        if total >= 1024 {
            shards
                .par_iter_mut()
                .zip(other.table.shards.par_iter())
                .for_each(|(dst, src)| dst.extend_table(src));
        } else {
            for (dst, src) in shards.iter_mut().zip(other.table.shards.iter()) {
                dst.extend_table(src);
            }
        }
    }
}

/// Sharded visited table for exact `TransitionProvider::Key` values that
/// supports both keyed lookup and zero-allocation hash-prefiltered probing.
pub(super) struct KeyVisited<K> {
    table: DirectVisited,
    entries: Vec<(Arc<K>, StateId)>,
}

impl<K> Default for KeyVisited<K> {
    fn default() -> Self {
        Self {
            table: DirectVisited::default(),
            entries: Vec::new(),
        }
    }
}

impl<K> KeyVisited<K> {
    pub(super) fn get(&self, key: &K) -> Option<StateId>
    where
        K: Hash + Eq,
    {
        let hash = FastBuildHasher::default().hash_one(key);
        let idx = self
            .table
            .get(hash, |slot| *self.entries[slot.index()].0 == *key)?;
        Some(self.entries[idx.index()].1)
    }

    pub(super) fn probe_by_u64_hash(
        &self,
        key_hash_u64: u64,
        mut matches: impl FnMut(&K) -> bool,
    ) -> Option<StateId> {
        let hash = FastBuildHasher::default().hash_one(key_hash_u64);
        let idx = self
            .table
            .get(hash, |slot| matches(&self.entries[slot.index()].0))?;
        Some(self.entries[idx.index()].1)
    }

    pub(super) fn get_or_insert(&mut self, key: Arc<K>, next_id: StateId) -> (StateId, bool)
    where
        K: Hash + Eq,
    {
        let hash = FastBuildHasher::default().hash_one(key.as_ref());
        let next_slot = StateId(self.entries.len());
        let entries = &self.entries;
        let (slot, inserted) =
            self.table
                .get_or_insert(hash, |id| *entries[id.index()].0 == *key, next_slot);
        if inserted {
            self.entries.push((key, next_id));
            (next_id, true)
        } else {
            (self.entries[slot.index()].1, false)
        }
    }

    pub(super) fn extend_from_layer(&mut self, other: LayerKeyVisited<K>) {
        let count = other.entries.len();
        if count == 0 {
            return;
        }
        let base = self.entries.len();
        self.entries.reserve(count);
        if count >= 1024 {
            let per_shard = (count / VISITED_SHARDS).max(8);
            let mut buckets: Vec<Vec<VisitedSlot>> = (0..VISITED_SHARDS)
                .map(|_| Vec::with_capacity(per_shard))
                .collect();
            for (i, (hash, key, id)) in other.entries.into_iter().enumerate() {
                self.entries.push((key, id));
                let slot = StateId(base + i);
                buckets[visited_shard_index(hash)].push(VisitedSlot {
                    hash_lo: hash_lo32(hash),
                    val: u32_from_state_id(slot),
                });
            }
            let shards = self.table.ensure_shards();
            shards
                .par_iter_mut()
                .zip(buckets.par_iter())
                .for_each(|(shard, batch)| shard.extend_batch(batch));
            return;
        }
        for (hash, key, id) in other.entries {
            let slot = StateId(self.entries.len());
            self.entries.push((key, id));
            self.table.insert_unique(hash, slot);
        }
    }
}

/// Per-layer visited key buffer that appends uniquely-deduped `FastKeyDedupWinner`
/// keys without hash-table probing and only materializes a hash table if a
/// fallback candidate needs `get_or_insert`.
pub(super) struct LayerKeyVisited<K> {
    table: DirectVisited,
    entries: Vec<(u64, Arc<K>, StateId)>,
}

impl<K> Default for LayerKeyVisited<K> {
    fn default() -> Self {
        Self {
            table: DirectVisited::default(),
            entries: Vec::new(),
        }
    }
}

impl<K> LayerKeyVisited<K> {
    #[inline]
    pub(super) fn push_unique(&mut self, hash: u64, key: Arc<K>, next_id: StateId) {
        let slot = StateId(self.entries.len());
        self.entries.push((hash, key, next_id));
        if !self.table.shards.is_empty() {
            self.table.insert_unique(hash, slot);
        }
    }

    pub(super) fn get_or_insert(&mut self, key: Arc<K>, next_id: StateId) -> (StateId, bool)
    where
        K: Hash + Eq,
    {
        if self.table.shards.is_empty() && !self.entries.is_empty() {
            for (i, &(h, _, _)) in self.entries.iter().enumerate() {
                self.table.insert_unique(h, StateId(i));
            }
        }
        let hash = FastBuildHasher::default().hash_one(key.as_ref());
        let next_slot = StateId(self.entries.len());
        let entries = &self.entries;
        let (slot, inserted) =
            self.table
                .get_or_insert(hash, |id| *entries[id.index()].1 == *key, next_slot);
        if inserted {
            self.entries.push((hash, key, next_id));
            (next_id, true)
        } else {
            (self.entries[slot.index()].2, false)
        }
    }
}

#[inline]
pub(super) fn sym_fp_hash(fp: u128) -> u64 {
    let lo = u64::try_from(fp & u128::from(u64::MAX)).unwrap_or(0);
    let hi = u64::try_from(fp >> 64).unwrap_or(0);
    lo ^ hi.rotate_left(17)
}

/// Sharded visited table for symmetry-reduced exact mode keyed by canonical
/// 128-bit fingerprint + `(StateId, winner_perm_idx)`.
#[derive(Default)]
pub(super) struct SymFpVisited {
    table: DirectVisited,
    entries: Vec<(u128, StateId, u16)>,
}

impl SymFpVisited {
    #[inline]
    pub(super) const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn get(
        &self,
        canon_fp: u128,
        mut matches: impl FnMut(StateId, u16) -> bool,
    ) -> Option<StateId> {
        let hash = sym_fp_hash(canon_fp);
        let idx = self.table.get(hash, |slot| {
            let (fp, id, perm) = self.entries[slot.index()];
            fp == canon_fp && matches(id, perm)
        })?;
        Some(self.entries[idx.index()].1)
    }

    pub(super) fn get_or_insert(
        &mut self,
        canon_fp: u128,
        perm: u16,
        mut matches: impl FnMut(StateId, u16) -> bool,
        next_id: StateId,
    ) -> (StateId, bool) {
        let hash = sym_fp_hash(canon_fp);
        let next_slot = StateId(self.entries.len());
        if let Some(slot) = self.table.get(hash, |slot| {
            let (fp, id, stored_perm) = self.entries[slot.index()];
            fp == canon_fp && matches(id, stored_perm)
        }) {
            return (self.entries[slot.index()].1, false);
        }
        self.entries.push((canon_fp, next_id, perm));
        self.table.insert_unique(hash, next_slot);
        (next_id, true)
    }

    pub(super) fn extend_from_layer(&mut self, other: LayerSymFpVisited) {
        let count = other.entries.len();
        if count == 0 {
            return;
        }
        let base = self.entries.len();
        self.entries.reserve(count);
        if count >= 1024 {
            let per_shard = (count / VISITED_SHARDS).max(8);
            let mut buckets: Vec<Vec<VisitedSlot>> = (0..VISITED_SHARDS)
                .map(|_| Vec::with_capacity(per_shard))
                .collect();
            for (i, (hash, fp, id, perm)) in other.entries.into_iter().enumerate() {
                self.entries.push((fp, id, perm));
                let slot = StateId(base + i);
                buckets[visited_shard_index(hash)].push(VisitedSlot {
                    hash_lo: hash_lo32(hash),
                    val: u32_from_state_id(slot),
                });
            }
            let shards = self.table.ensure_shards();
            shards
                .par_iter_mut()
                .zip(buckets.par_iter())
                .for_each(|(shard, batch)| shard.extend_batch(batch));
            return;
        }
        for (hash, fp, id, perm) in other.entries {
            let slot = StateId(self.entries.len());
            self.entries.push((fp, id, perm));
            self.table.insert_unique(hash, slot);
        }
    }
}

/// Per-layer exact symmetry-fp128 visited buffer.
#[derive(Default)]
pub(super) struct LayerSymFpVisited {
    table: DirectVisited,
    entries: Vec<(u64, u128, StateId, u16)>,
}

impl LayerSymFpVisited {
    #[inline]
    pub(super) fn push_unique(
        &mut self,
        fp_hash: u64,
        canon_fp: u128,
        next_id: StateId,
        perm: u16,
    ) {
        let slot = StateId(self.entries.len());
        self.entries.push((fp_hash, canon_fp, next_id, perm));
        if !self.table.shards.is_empty() {
            self.table.insert_unique(fp_hash, slot);
        }
    }

    pub(super) fn get_or_insert(
        &mut self,
        canon_fp: u128,
        perm: u16,
        mut matches: impl FnMut(StateId, u16) -> bool,
        next_id: StateId,
    ) -> (StateId, bool) {
        if self.table.shards.is_empty() && !self.entries.is_empty() {
            for (i, &(h, _, _, _)) in self.entries.iter().enumerate() {
                self.table.insert_unique(h, StateId(i));
            }
        }
        let hash = sym_fp_hash(canon_fp);
        if let Some(slot) = self.table.get(hash, |slot| {
            let (_, fp, id, stored_perm) = self.entries[slot.index()];
            fp == canon_fp && matches(id, stored_perm)
        }) {
            return (self.entries[slot.index()].2, false);
        }
        let next_slot = StateId(self.entries.len());
        self.entries.push((hash, canon_fp, next_id, perm));
        self.table.insert_unique(hash, next_slot);
        (next_id, true)
    }
}

/// Per-layer direct-visited set that buffers uniquely-deduped packed winners in
/// 64 pre-sharded dense `Vec<VisitedSlot>` buckets and only materializes a hash
/// table if a fallback candidate needs probing.
#[derive(Default)]
pub(super) struct LayerDirectVisited {
    pending: Vec<Vec<VisitedSlot>>,
    pending_len: usize,
    table: DirectVisited,
}

impl LayerDirectVisited {
    pub(super) fn from_pool(mut pending: Vec<Vec<VisitedSlot>>, hint: usize) -> Self {
        if pending.len() == VISITED_SHARDS {
            return Self {
                pending,
                pending_len: 0,
                table: DirectVisited::default(),
            };
        }
        pending.clear();
        if hint < VISITED_SHARDS {
            return Self::default();
        }
        let per_shard = (hint / VISITED_SHARDS).max(8);
        let pending = (0..VISITED_SHARDS)
            .map(|_| Vec::with_capacity(per_shard))
            .collect();
        Self {
            pending,
            pending_len: 0,
            table: DirectVisited::default(),
        }
    }

    pub(super) fn into_cleared_pending(mut self) -> Vec<Vec<VisitedSlot>> {
        for bucket in &mut self.pending {
            let len = bucket.len();
            bucket.clear();
            if bucket.capacity() > 16_384 && bucket.capacity() > len.saturating_mul(4) {
                bucket.shrink_to(len.saturating_mul(2).max(16_384));
            }
        }
        self.pending
    }

    #[inline]
    pub(super) fn insert_unique(&mut self, hash: u64, id: StateId) {
        if self.table.shards.is_empty() {
            if self.pending.is_empty() {
                self.pending = vec![Vec::new(); VISITED_SHARDS];
            }
            self.pending[visited_shard_index(hash)].push(VisitedSlot {
                hash_lo: hash_lo32(hash),
                val: u32_from_state_id(id),
            });
            self.pending_len += 1;
        } else {
            self.table.insert_unique(hash, id);
        }
    }

    pub(super) fn get_or_insert(
        &mut self,
        hash: u64,
        matches: impl Fn(StateId) -> bool,
        next_id: StateId,
    ) -> (StateId, bool) {
        if self.pending_len > 0 {
            let shards = self.table.ensure_shards();
            for (shard, batch) in shards.iter_mut().zip(self.pending.iter_mut()) {
                shard.extend_batch(batch);
                batch.clear();
            }
            self.pending_len = 0;
        }
        self.table.get_or_insert(hash, matches, next_id)
    }
}

const WORKER_DEDUP_SETS: usize = 2048;
const WORKER_DEDUP_MASK: usize = WORKER_DEDUP_SETS - 1;
pub(super) const WORKER_DEDUP_ROW_CAP: usize = 23;

#[derive(Clone, Copy)]
struct LocalDedupEntry {
    /// Upper 32 bits: nonzero global epoch; lower 32 bits: `hash_lo32(hash)`.
    key: u64,
    row: [u8; WORKER_DEDUP_ROW_CAP],
    is_prior: bool,
}

impl Default for LocalDedupEntry {
    fn default() -> Self {
        Self {
            key: 0,
            row: [0; WORKER_DEDUP_ROW_CAP],
            is_prior: false,
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub(crate) struct LocalDedupSet([LocalDedupEntry; 2]);

const WORKER_DEDUP_U32_SETS: usize = 1024;
const WORKER_DEDUP_U32_MASK: usize = WORKER_DEDUP_U32_SETS - 1;
pub(super) const WORKER_DEDUP_U32_ROW_CAP: usize = 28;

#[derive(Clone, Copy)]
struct LocalDedupU32Entry {
    /// Upper 32 bits: nonzero global epoch; lower 32 bits: `hash_lo32(hash)`.
    key: u64,
    row: [u32; WORKER_DEDUP_U32_ROW_CAP],
    is_prior: bool,
}

impl Default for LocalDedupU32Entry {
    fn default() -> Self {
        Self {
            key: 0,
            row: [0; WORKER_DEDUP_U32_ROW_CAP],
            is_prior: false,
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
pub(crate) struct LocalDedupU32Set([LocalDedupU32Entry; 2]);

static NEXT_DEDUP_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(super) struct WorkerLocalDedup {
    width: usize,
    epoch_hi: u64,
    entries: Vec<LocalDedupSet>,
    width_u32: usize,
    epoch_hi_u32: u64,
    entries_u32: Vec<LocalDedupU32Set>,
    #[cfg(debug_assertions)]
    last_order: u64,
}

impl Drop for WorkerLocalDedup {
    fn drop(&mut self) {
        if self.entries.len() == WORKER_DEDUP_SETS {
            let buf = std::mem::take(&mut self.entries);
            if crate::worker_caches::try_with(|caches| {
                if let Ok(mut slot) = caches.worker_dedup_pool.try_borrow_mut()
                    && slot.is_empty()
                {
                    *slot = buf;
                }
            })
            .is_err()
            {
                return;
            }
        }
        if self.entries_u32.len() == WORKER_DEDUP_U32_SETS {
            let buf = std::mem::take(&mut self.entries_u32);
            let Ok(()) = crate::worker_caches::try_with(|caches| {
                if let Ok(mut slot) = caches.worker_dedup_u32_pool.try_borrow_mut()
                    && slot.is_empty()
                {
                    *slot = buf;
                }
            }) else {
                return;
            };
        }
    }
}

impl WorkerLocalDedup {
    pub(super) const fn new() -> Self {
        Self {
            width: 0,
            epoch_hi: 0,
            entries: Vec::new(),
            width_u32: 0,
            epoch_hi_u32: 0,
            entries_u32: Vec::new(),
            #[cfg(debug_assertions)]
            last_order: 0,
        }
    }

    #[inline]
    fn set_index(hash: u64, mask: usize) -> usize {
        let mask_u64 = u64::try_from(mask).unwrap_or(0);
        usize::try_from((hash ^ (hash >> 32)) & mask_u64).unwrap_or(0)
    }

    #[inline]
    pub(super) fn assert_monotonic_order(&mut self, order: u64) {
        #[cfg(debug_assertions)]
        {
            debug_assert!(
                order > self.last_order,
                "worker packed dedup order must strictly increase within a layer"
            );
            self.last_order = order;
        }
        #[cfg(not(debug_assertions))]
        let _ = order;
    }

    #[inline]
    pub(super) fn lookup(&self, hash: u64, row: &[u8]) -> Option<bool> {
        if self.width != row.len() || self.entries.is_empty() {
            return None;
        }
        let key = self.epoch_hi | u64::from(hash_lo32(hash));
        let pair = &self.entries[Self::set_index(hash, WORKER_DEDUP_MASK)].0;
        if pair[0].key == key && &pair[0].row[..self.width] == row {
            return Some(pair[0].is_prior);
        }
        if pair[1].key == key && &pair[1].row[..self.width] == row {
            return Some(pair[1].is_prior);
        }
        None
    }

    #[inline]
    fn try_pack_u16_slice_bytes(
        row: &[u16],
        out: &mut [u8; WORKER_DEDUP_ROW_CAP],
    ) -> Option<usize> {
        let byte_width = row.len().checked_mul(2)?;
        if byte_width == 0 || byte_width > WORKER_DEDUP_ROW_CAP {
            return None;
        }
        for (dst, &val) in out.as_chunks_mut::<2>().0.iter_mut().zip(row.iter()) {
            *dst = val.to_ne_bytes();
        }
        Some(byte_width)
    }

    #[inline]
    pub(super) fn lookup_u16(&self, hash: u64, row: &[u16]) -> Option<bool> {
        if row.len() * 2 <= WORKER_DEDUP_ROW_CAP && self.width == row.len() * 2 {
            let mut packed = [0_u8; WORKER_DEDUP_ROW_CAP];
            if let Some(byte_width) = Self::try_pack_u16_slice_bytes(row, &mut packed) {
                return self.lookup(hash, &packed[..byte_width]);
            }
        }
        if self.width_u32 != row.len() || self.entries_u32.is_empty() {
            return None;
        }
        let key = self.epoch_hi_u32 | u64::from(hash_lo32(hash));
        let pair = &self.entries_u32[Self::set_index(hash, WORKER_DEDUP_U32_MASK)].0;
        if pair[0].key == key
            && pair[0].row[..self.width_u32]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u32::from(b))
        {
            return Some(pair[0].is_prior);
        }
        if pair[1].key == key
            && pair[1].row[..self.width_u32]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u32::from(b))
        {
            return Some(pair[1].is_prior);
        }
        None
    }

    #[inline]
    pub(super) fn insert_u16(&mut self, hash: u64, row: &[u16], is_prior: bool) {
        let mut packed = [0_u8; WORKER_DEDUP_ROW_CAP];
        if let Some(byte_width) = Self::try_pack_u16_slice_bytes(row, &mut packed) {
            if !self.entries.is_empty() && self.width != byte_width {
                let raw = NEXT_DEDUP_EPOCH.fetch_add(1, Ordering::Relaxed);
                if raw >= u64::from(u32::MAX) {
                    self.entries.fill(LocalDedupSet::default());
                    self.epoch_hi = 1_u64 << 32;
                } else {
                    self.epoch_hi = raw << 32;
                }
                self.width = byte_width;
            }
            self.insert(hash, &packed[..byte_width], is_prior);
            return;
        }
        if row.is_empty() || row.len() > WORKER_DEDUP_U32_ROW_CAP {
            return;
        }
        let mut widened = [0_u32; WORKER_DEDUP_U32_ROW_CAP];
        for (dst, &src) in widened.iter_mut().zip(row.iter()) {
            *dst = u32::from(src);
        }
        self.insert_u32(hash, &widened[..row.len()], is_prior);
    }

    #[inline]
    fn try_pack_u16_bytes(row: &[u32], out: &mut [u8; WORKER_DEDUP_ROW_CAP]) -> Option<usize> {
        let byte_width = row.len().checked_mul(2)?;
        if byte_width == 0 || byte_width > WORKER_DEDUP_ROW_CAP {
            return None;
        }
        for (dst, &val) in out.as_chunks_mut::<2>().0.iter_mut().zip(row.iter()) {
            *dst = u16::try_from(val).ok()?.to_ne_bytes();
        }
        Some(byte_width)
    }

    #[inline]
    pub(super) fn lookup_u32(&self, hash: u64, row: &[u32]) -> Option<bool> {
        if row.len() * 2 <= WORKER_DEDUP_ROW_CAP && self.width == row.len() * 2 {
            let mut packed = [0_u8; WORKER_DEDUP_ROW_CAP];
            if let Some(byte_width) = Self::try_pack_u16_bytes(row, &mut packed) {
                return self.lookup(hash, &packed[..byte_width]);
            }
        }
        if self.width_u32 != row.len() || self.entries_u32.is_empty() {
            return None;
        }
        let key = self.epoch_hi_u32 | u64::from(hash_lo32(hash));
        let pair = &self.entries_u32[Self::set_index(hash, WORKER_DEDUP_U32_MASK)].0;
        if pair[0].key == key && &pair[0].row[..self.width_u32] == row {
            return Some(pair[0].is_prior);
        }
        if pair[1].key == key && &pair[1].row[..self.width_u32] == row {
            return Some(pair[1].is_prior);
        }
        None
    }

    #[inline]
    pub(super) fn lookup_packed(
        &self,
        packed_u8: bool,
        hash: u64,
        row_u8: &[u8],
        row_u32: &[u32],
    ) -> Option<bool> {
        if packed_u8 {
            self.lookup(hash, row_u8)
        } else {
            self.lookup_u32(hash, row_u32)
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, hash: u64, row: &[u8], is_prior: bool) {
        if row.is_empty() || row.len() > WORKER_DEDUP_ROW_CAP {
            return;
        }
        if self.entries.is_empty() {
            self.width = row.len();
            let raw = NEXT_DEDUP_EPOCH.fetch_add(1, Ordering::Relaxed);
            let overflowed = raw >= u64::from(u32::MAX);
            self.epoch_hi = if overflowed { 1_u64 << 32 } else { raw << 32 };
            let mut reused = crate::worker_caches::try_with(|caches| {
                caches
                    .worker_dedup_pool
                    .try_borrow_mut()
                    .ok()
                    .map(|mut s| std::mem::take(&mut *s))
            })
            .ok()
            .flatten()
            .unwrap_or_default();
            if reused.len() == WORKER_DEDUP_SETS {
                if overflowed {
                    reused.fill(LocalDedupSet::default());
                }
                self.entries = reused;
            } else {
                self.entries = vec![LocalDedupSet::default(); WORKER_DEDUP_SETS];
            }
        } else if self.width != row.len() {
            return;
        }
        let key = self.epoch_hi | u64::from(hash_lo32(hash));
        let pair = &mut self.entries[Self::set_index(hash, WORKER_DEDUP_MASK)].0;
        pair[1] = pair[0];
        pair[0].key = key;
        pair[0].row[..self.width].copy_from_slice(row);
        pair[0].is_prior = is_prior;
    }

    #[inline]
    pub(super) fn insert_u32(&mut self, hash: u64, row: &[u32], is_prior: bool) {
        let mut packed = [0_u8; WORKER_DEDUP_ROW_CAP];
        if let Some(byte_width) = Self::try_pack_u16_bytes(row, &mut packed) {
            if !self.entries.is_empty() && self.width != byte_width {
                let raw = NEXT_DEDUP_EPOCH.fetch_add(1, Ordering::Relaxed);
                if raw >= u64::from(u32::MAX) {
                    self.entries.fill(LocalDedupSet::default());
                    self.epoch_hi = 1_u64 << 32;
                } else {
                    self.epoch_hi = raw << 32;
                }
                self.width = byte_width;
            }
            self.insert(hash, &packed[..byte_width], is_prior);
            return;
        }
        if row.is_empty() || row.len() > WORKER_DEDUP_U32_ROW_CAP {
            return;
        }
        if self.entries_u32.is_empty() {
            self.width_u32 = row.len();
            let raw = NEXT_DEDUP_EPOCH.fetch_add(1, Ordering::Relaxed);
            let overflowed = raw >= u64::from(u32::MAX);
            self.epoch_hi_u32 = if overflowed { 1_u64 << 32 } else { raw << 32 };
            let mut reused = crate::worker_caches::try_with(|caches| {
                caches
                    .worker_dedup_u32_pool
                    .try_borrow_mut()
                    .ok()
                    .map(|mut s| std::mem::take(&mut *s))
            })
            .ok()
            .flatten()
            .unwrap_or_default();
            if reused.len() == WORKER_DEDUP_U32_SETS {
                if overflowed {
                    reused.fill(LocalDedupU32Set::default());
                }
                self.entries_u32 = reused;
            } else {
                self.entries_u32 = vec![LocalDedupU32Set::default(); WORKER_DEDUP_U32_SETS];
            }
        } else if self.width_u32 != row.len() {
            return;
        }
        let key = self.epoch_hi_u32 | u64::from(hash_lo32(hash));
        let pair = &mut self.entries_u32[Self::set_index(hash, WORKER_DEDUP_U32_MASK)].0;
        pair[1] = pair[0];
        pair[0].key = key;
        pair[0].row[..self.width_u32].copy_from_slice(row);
        pair[0].is_prior = is_prior;
    }

    #[inline]
    pub(super) fn insert_packed(
        &mut self,
        packed_u8: bool,
        hash: u64,
        row_u8: &[u8],
        row_u32: &[u32],
        is_prior: bool,
    ) {
        if packed_u8 {
            self.insert(hash, row_u8, is_prior);
        } else {
            self.insert_u32(hash, row_u32, is_prior);
        }
    }
}

#[cfg(test)]
mod worker_dedup_tests {
    use super::WorkerLocalDedup;

    #[test]
    fn worker_local_dedup_handles_u32_rows() {
        let mut dedup = WorkerLocalDedup::new();
        let row_a = [0_u32, 300, 70_000, 1];
        let row_b = [0_u32, 301, 70_000, 1];
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &row_a), None);

        dedup.insert_u32(0x1234_5678_9abc_def0, &row_a, true);
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &row_a), Some(true));
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &row_b), None);

        dedup.insert_u32(0x1234_5678_9abc_def0, &row_b, false);
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &row_a), Some(true));
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &row_b), Some(false));

        // Width mismatch returns None without panicking.
        assert_eq!(dedup.lookup_u32(0x1234_5678_9abc_def0, &[0_u32, 300]), None);

        // Widening from u8 rows to u16 rows within the same dedup instance
        // bumps the epoch and avoids false hits from prior u8 entries.
        let mut widened = WorkerLocalDedup::new();
        widened.insert(0xabcd, &[1, 2, 3, 4], true);
        assert_eq!(widened.lookup(0xabcd, &[1, 2, 3, 4]), Some(true));
        widened.insert_u32(0xabcd, &[300, 2, 3, 4], false);
        assert_eq!(widened.lookup_u32(0xabcd, &[300, 2, 3, 4]), Some(false));
        assert_eq!(widened.lookup(0xabcd, &[1, 2, 3, 4]), None);
    }
}
