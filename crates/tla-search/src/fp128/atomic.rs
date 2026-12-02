use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use super::table::{FP_SHARD_MASK, FP_SHARDS, Fp128Shard, WorkerFp128Cache};

const ATOMIC_CURRENT_INITIAL_SHARD_CAP: usize = 16;
const ATOMIC_CURRENT_MAX_SHARD_CAP: usize = 65_536;
const ATOMIC_CURRENT_MAX_PROBES: usize = 16;
const ATOMIC_CLAIM_JOURNAL_CAP: usize = 16_384;

#[derive(Default)]
pub(super) struct ClaimJournal {
    pub(super) slots: Vec<u32>,
    pub(super) overflowed: bool,
}

impl ClaimJournal {
    #[inline]
    fn record(&mut self, slot_idx: u32) {
        if self.overflowed {
            return;
        }
        if slot_idx == u32::MAX || self.slots.len() >= ATOMIC_CLAIM_JOURNAL_CAP {
            self.overflowed = true;
            return;
        }
        self.slots.push(slot_idx);
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum AtomicProbe {
    Inserted(u32),
    Duplicate,
    Full,
}

pub(super) struct AtomicFp128Slot {
    pub(super) lo: AtomicU64,
    pub(super) hi: AtomicU64,
}

impl AtomicFp128Slot {
    const fn new() -> Self {
        Self {
            lo: AtomicU64::new(0),
            hi: AtomicU64::new(0),
        }
    }
}

#[repr(align(128))]
pub(super) struct AlignedFp128Shard(pub(super) Mutex<Fp128Shard>);

/// Two-tier multi-worker fingerprint table: immutable `prior` shards probed
/// lock-free during parallel BFS layer `L`, paired with a lock-free per-shard
/// atomic claim table (`atomic_slots`) and sharded `Mutex` overflow (`current`)
/// holding only newly discovered layer-`L` states.
pub(super) struct LayeredFp128Table {
    prior: Box<[Fp128Shard]>,
    pub(super) atomic_slots: Vec<AtomicFp128Slot>,
    atomic_dirty: Box<[AtomicBool]>,
    pub(super) atomic_shard_cap: usize,
    pub(super) current: Box<[AlignedFp128Shard]>,
}

impl LayeredFp128Table {
    pub(super) fn new() -> Self {
        let prior = (0..FP_SHARDS)
            .map(|_| Fp128Shard::default())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let atomic_shard_cap = ATOMIC_CURRENT_INITIAL_SHARD_CAP;
        let mut atomic_slots = Vec::new();
        atomic_slots.resize_with(FP_SHARDS * atomic_shard_cap, AtomicFp128Slot::new);
        let atomic_dirty = (0..FP_SHARDS)
            .map(|_| AtomicBool::new(false))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let current = (0..FP_SHARDS)
            .map(|_| AlignedFp128Shard(Mutex::new(Fp128Shard::default())))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            prior,
            atomic_slots,
            atomic_dirty,
            atomic_shard_cap,
            current,
        }
    }

    #[inline]
    fn shard_index(fp: u128) -> usize {
        let idx = usize::try_from((fp >> 64) & FP_SHARD_MASK).unwrap_or(0);
        debug_assert!(idx < FP_SHARDS, "fp128 shard index out of bounds");
        idx
    }

    #[inline]
    fn probe_or_insert_atomic(&self, shard_idx: usize, lo: u64, hi: u64) -> AtomicProbe {
        debug_assert!(
            shard_idx < FP_SHARDS,
            "atomic probe shard index out of bounds"
        );
        debug_assert_ne!(lo, 0, "atomic probe lo half must be non-zero");
        debug_assert_ne!(hi, 0, "atomic probe hi half must be non-zero");
        let cap = self.atomic_shard_cap;
        if cap == 0 {
            return AtomicProbe::Full;
        }
        debug_assert!(
            cap.is_power_of_two(),
            "atomic_shard_cap must be a power of two"
        );
        debug_assert_eq!(
            self.atomic_slots.len(),
            FP_SHARDS * cap,
            "atomic_slots length must equal FP_SHARDS * atomic_shard_cap"
        );
        let mask = cap - 1;
        let mask_u64 = u64::try_from(mask).unwrap_or(0);
        let start = usize::try_from(lo & mask_u64).unwrap_or(0);
        let base = shard_idx * cap;
        let shard_slots = &self.atomic_slots[base..base + cap];
        for step in 0..ATOMIC_CURRENT_MAX_PROBES.min(cap) {
            let idx = (start + step) & mask;
            let slot = &shard_slots[idx];
            let cur_lo = slot.lo.load(Ordering::Relaxed);
            if cur_lo == 0 {
                match slot
                    .lo
                    .compare_exchange(0, lo, Ordering::AcqRel, Ordering::Relaxed)
                {
                    Ok(_) => {
                        slot.hi.store(hi, Ordering::Release);
                        if !self.atomic_dirty[shard_idx].load(Ordering::Relaxed) {
                            self.atomic_dirty[shard_idx].store(true, Ordering::Relaxed);
                        }
                        return AtomicProbe::Inserted(
                            u32::try_from(base + idx).unwrap_or(u32::MAX),
                        );
                    }
                    Err(actual_lo) if actual_lo == lo => {
                        let mut cur_hi = slot.hi.load(Ordering::Acquire);
                        while cur_hi == 0 {
                            std::hint::spin_loop();
                            cur_hi = slot.hi.load(Ordering::Acquire);
                        }
                        if cur_hi == hi {
                            return AtomicProbe::Duplicate;
                        }
                    }
                    Err(_) => {}
                }
            } else if cur_lo == lo {
                let mut cur_hi = slot.hi.load(Ordering::Acquire);
                while cur_hi == 0 {
                    std::hint::spin_loop();
                    cur_hi = slot.hi.load(Ordering::Acquire);
                }
                if cur_hi == hi {
                    return AtomicProbe::Duplicate;
                }
            }
        }
        AtomicProbe::Full
    }

    #[inline]
    pub(super) fn probe_or_insert_parallel_journaled(
        &self,
        fp: u128,
        claimed: Option<&mut ClaimJournal>,
    ) -> bool {
        let shard_idx = Self::shard_index(fp);
        if self.prior[shard_idx].contains_normalized(fp) {
            return false;
        }
        let lo = u64::try_from(fp & u128::from(u64::MAX)).unwrap_or(0);
        let hi = u64::try_from(fp >> 64).unwrap_or(0);
        if lo != 0 && hi != 0 {
            match self.probe_or_insert_atomic(shard_idx, lo, hi) {
                AtomicProbe::Inserted(slot_idx) => {
                    if let Some(journal) = claimed {
                        journal.record(slot_idx);
                    }
                    return true;
                }
                AtomicProbe::Duplicate => return false,
                AtomicProbe::Full => {}
            }
        }
        let mut guard = self.current[shard_idx]
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert_normalized(fp)
    }

    #[inline]
    pub(super) fn probe_or_insert_parallel(&self, fp: u128) -> bool {
        self.probe_or_insert_parallel_journaled(fp, None)
    }

    #[inline]
    pub(super) fn insert_prior_unlocked(&mut self, fp: u128) -> bool {
        self.prior[Self::shard_index(fp)].insert_normalized(fp)
    }

    fn commit_sparse_journals(&mut self, journals: &[&[u32]], total_claimed: usize) {
        debug_assert!(
            self.atomic_shard_cap.is_power_of_two(),
            "atomic_shard_cap must be a power of two"
        );
        debug_assert_eq!(
            self.atomic_slots.len(),
            FP_SHARDS * self.atomic_shard_cap,
            "atomic_slots length must equal FP_SHARDS * atomic_shard_cap"
        );
        let cap_shift = self.atomic_shard_cap.trailing_zeros();
        let approx_per_shard = total_claimed / FP_SHARDS;
        if approx_per_shard > 0 {
            for prior in &mut self.prior {
                prior.reserve_for(approx_per_shard);
            }
        }
        for journal in journals {
            for &slot_idx in *journal {
                let idx = usize::try_from(slot_idx).unwrap_or(usize::MAX);
                if idx >= self.atomic_slots.len() {
                    continue;
                }
                let shard_idx = idx >> cap_shift;
                debug_assert!(
                    shard_idx < FP_SHARDS,
                    "decoded atomic shard_idx out of bounds"
                );
                let slot = &mut self.atomic_slots[idx];
                let lo_ref = slot.lo.get_mut();
                let lo = *lo_ref;
                if lo != 0 {
                    let hi_ref = slot.hi.get_mut();
                    let hi = *hi_ref;
                    debug_assert_ne!(
                        hi, 0,
                        "committed atomic slot must have published non-zero hi"
                    );
                    *lo_ref = 0;
                    *hi_ref = 0;
                    let fp = (u128::from(hi) << 64) | u128::from(lo);
                    self.prior[shard_idx].insert_unique_resizing(fp);
                }
            }
        }
        for ((prior, dirty), current) in self
            .prior
            .iter_mut()
            .zip(self.atomic_dirty.iter_mut())
            .zip(self.current.iter_mut())
        {
            *dirty.get_mut() = false;
            let cur = current
                .0
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            prior.merge_disjoint_from(cur);
        }
    }

    fn commit_dense_shards(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
        est_new: usize,
        use_parallel: bool,
    ) {
        let cap = self.atomic_shard_cap;
        let base_per_shard = est_new.div_ceil(FP_SHARDS);
        let approx_per_shard = if base_per_shard > 0 {
            base_per_shard + (base_per_shard >> 3) + 16
        } else {
            0
        };
        let merge_shard = |(((prior, atomic_chunk), dirty), current): (
            ((&mut Fp128Shard, &mut [AtomicFp128Slot]), &mut AtomicBool),
            &mut AlignedFp128Shard,
        )| {
            if *dirty.get_mut() {
                *dirty.get_mut() = false;
                if approx_per_shard > 0 {
                    prior.reserve_for(approx_per_shard);
                }
                for slot in atomic_chunk.iter_mut() {
                    let lo_ref = slot.lo.get_mut();
                    let lo = *lo_ref;
                    if lo != 0 {
                        let hi_ref = slot.hi.get_mut();
                        let hi = *hi_ref;
                        debug_assert_ne!(
                            hi, 0,
                            "committed atomic slot must have published non-zero hi"
                        );
                        *lo_ref = 0;
                        *hi_ref = 0;
                        let fp = (u128::from(hi) << 64) | u128::from(lo);
                        prior.insert_unique_resizing(fp);
                    }
                }
            }
            let cur = current
                .0
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            prior.merge_disjoint_from(cur);
        };
        if let Some(tp) = pool
            && use_parallel
        {
            tp.install(|| {
                self.prior
                    .par_iter_mut()
                    .zip(self.atomic_slots.par_chunks_mut(cap))
                    .zip(self.atomic_dirty.par_iter_mut())
                    .zip(self.current.par_iter_mut())
                    .for_each(merge_shard);
            });
        } else {
            self.prior
                .iter_mut()
                .zip(self.atomic_slots.chunks_mut(cap))
                .zip(self.atomic_dirty.iter_mut())
                .zip(self.current.iter_mut())
                .for_each(merge_shard);
        }
    }

    fn maybe_grow_atomic_table(&mut self, observed_new: usize) {
        if observed_new == 0 {
            return;
        }
        let target_cap = observed_new
            .div_ceil(FP_SHARDS)
            .saturating_mul(3)
            .next_power_of_two()
            .clamp(
                ATOMIC_CURRENT_INITIAL_SHARD_CAP,
                ATOMIC_CURRENT_MAX_SHARD_CAP,
            );
        if target_cap > self.atomic_shard_cap {
            let total = FP_SHARDS * target_cap;
            self.atomic_slots.resize_with(total, AtomicFp128Slot::new);
            self.atomic_shard_cap = target_cap;
        }
        debug_assert!(
            self.atomic_shard_cap.is_power_of_two(),
            "atomic_shard_cap must be a power of two"
        );
        debug_assert_eq!(
            self.atomic_slots.len(),
            FP_SHARDS * self.atomic_shard_cap,
            "atomic_slots length must equal FP_SHARDS * atomic_shard_cap"
        );
    }

    pub(super) fn commit_current_layer_with_journals(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
        layer_new: usize,
        journals: &[&[u32]],
        journal_complete: bool,
    ) {
        let total_claimed: usize = journals.iter().map(|j| j.len()).sum();
        if layer_new == 0 && total_claimed == 0 && journal_complete {
            return;
        }
        let total_atomic_slots = FP_SHARDS * self.atomic_shard_cap;
        let use_sparse_journal = journal_complete
            && !journals.is_empty()
            && if pool.is_some() {
                total_claimed < ATOMIC_CLAIM_JOURNAL_CAP
                    && total_claimed.saturating_mul(16) < total_atomic_slots
            } else {
                total_claimed.saturating_mul(8) < total_atomic_slots
            };
        if use_sparse_journal {
            self.commit_sparse_journals(journals, total_claimed);
        } else {
            let est_new = if layer_new != usize::MAX && layer_new > 0 {
                layer_new
            } else if journal_complete {
                total_claimed
            } else {
                0
            };
            self.commit_dense_shards(pool, est_new, layer_new >= 2048 || total_claimed >= 2048);
        }
        let observed_new = if layer_new == usize::MAX {
            total_claimed
        } else {
            layer_new
        };
        self.maybe_grow_atomic_table(observed_new);
    }

    #[cfg(test)]
    pub(super) fn commit_current_layer(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
        layer_new: usize,
    ) {
        self.commit_current_layer_with_journals(pool, layer_new, &[], false);
    }
}

pub(super) enum Fp128Visited {
    /// Single-worker flat open-addressed `u128` table (no shards, no mutexes).
    Flat(Fp128Shard),
    /// Multi-worker lock-free prior-layer + sharded current-layer table.
    Layered(LayeredFp128Table),
}

impl Fp128Visited {
    pub(super) fn new(worker_count: usize) -> Self {
        if worker_count <= 1 {
            let mut shard = Fp128Shard::default();
            shard.grow_to(16_384);
            Self::Flat(shard)
        } else {
            Self::Layered(LayeredFp128Table::new())
        }
    }

    #[inline]
    pub(super) fn insert_unlocked(&mut self, fp: u128) -> bool {
        let norm = Fp128Shard::normalize(fp);
        match self {
            Self::Flat(shard) => shard.insert_normalized(norm),
            Self::Layered(table) => table.insert_prior_unlocked(norm),
        }
    }

    pub(super) fn commit_layer_with_journals(
        &mut self,
        pool: Option<&rayon::ThreadPool>,
        layer_new: usize,
        journals: &[&[u32]],
        journal_complete: bool,
    ) {
        if let Self::Layered(table) = self {
            table.commit_current_layer_with_journals(pool, layer_new, journals, journal_complete);
        }
    }
}

pub(super) trait Fp128Store {
    fn probe_or_insert(&mut self, fp: u128, l1: &mut WorkerFp128Cache) -> bool;
}

impl Fp128Store for &mut Fp128Shard {
    #[inline]
    fn probe_or_insert(&mut self, fp: u128, l1: &mut WorkerFp128Cache) -> bool {
        l1.probe_or_insert(fp, |norm| self.insert_normalized(norm))
    }
}

pub(super) struct ParallelFp128Store<'a> {
    pub(super) table: &'a LayeredFp128Table,
    pub(super) claimed: &'a mut ClaimJournal,
}

impl Fp128Store for ParallelFp128Store<'_> {
    #[inline]
    fn probe_or_insert(&mut self, fp: u128, l1: &mut WorkerFp128Cache) -> bool {
        l1.probe_or_insert(fp, |norm| {
            self.table
                .probe_or_insert_parallel_journaled(norm, Some(self.claimed))
        })
    }
}

impl Fp128Store for &LayeredFp128Table {
    #[inline]
    fn probe_or_insert(&mut self, fp: u128, l1: &mut WorkerFp128Cache) -> bool {
        l1.probe_or_insert(fp, |norm| self.probe_or_insert_parallel(norm))
    }
}

impl Fp128Store for &mut LayeredFp128Table {
    #[inline]
    fn probe_or_insert(&mut self, fp: u128, _l1: &mut WorkerFp128Cache) -> bool {
        self.insert_prior_unlocked(fp)
    }
}
