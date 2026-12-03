//! Bitset boxing cache, iterator state, parent/value memo tables, and
//! worker-local [`VmScratch`] buffers for the Tier 2 register bytecode VM.

use std::sync::Arc;

use diodor_values::Value;

use super::{
    BITSET_CACHE_MASK, BITSET_CACHE_SIZE, DagLinState, FIELD_HINT_CACHE_SIZE, MAX_MEMO_TABLES,
    MAX_VEC_BUFS, PARENT_MEMO_MASK, PARENT_MEMO_SIZE, RegFile, RegVal, UnivId, VmShared,
    VmUpdateCache,
};

#[derive(Debug)]
struct BitsetBoxEntry {
    shared_id: u64,
    univ: UnivId,
    bits: u64,
    value: Value,
}

/// Worker-local direct-mapped cache converting small `Bitset64` masks to boxed sets.
const BITSET_UNBOX_CACHE_SIZE: usize = 64;
const BITSET_UNBOX_CACHE_MASK: usize = BITSET_UNBOX_CACHE_SIZE - 1;

#[derive(Debug)]
struct BitsetUnboxEntry {
    shared_id: u64,
    univ: UnivId,
    value: Value,
    bits: u64,
}

#[derive(Debug, Default)]
pub(crate) struct BitsetBoxCache {
    slots: Vec<Option<BitsetBoxEntry>>,
    unbox_slots: Vec<Option<BitsetUnboxEntry>>,
}

impl BitsetBoxCache {
    /// Convert a boxed set `val` to a bitmask over `(shared.id, univ)`, using a
    /// direct-mapped pointer-identity cache to avoid re-scanning shared sets.
    #[inline]
    pub(crate) fn unbox_mask(
        &mut self,
        shared: &VmShared,
        univ: UnivId,
        val: &Value,
    ) -> Option<u64> {
        if let Some(addr) = val.arc_ptr_addr() {
            let key = u64::try_from(addr)
                .unwrap_or(0)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ shared.id.wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ u64::from(univ);
            let idx = usize::try_from(
                (key ^ (key >> 32)) & u64::try_from(BITSET_UNBOX_CACHE_MASK).unwrap_or(0),
            )
            .unwrap_or(0);
            if let Some(Some(entry)) = self.unbox_slots.get(idx)
                && entry.shared_id == shared.id
                && entry.univ == univ
                && entry.value.ptr_eq(val)
            {
                return Some(entry.bits);
            }
            let u = shared.universes.get(usize::from(univ))?;
            let bits = u.value_to_mask(val, &shared.atoms)?;
            if self.unbox_slots.is_empty() {
                self.unbox_slots
                    .resize_with(BITSET_UNBOX_CACHE_SIZE, || None);
            }
            self.unbox_slots[idx] = Some(BitsetUnboxEntry {
                shared_id: shared.id,
                univ,
                value: val.clone(),
                bits,
            });
            return Some(bits);
        }
        let u = shared.universes.get(usize::from(univ))?;
        u.value_to_mask(val, &shared.atoms)
    }

    /// Return a cached boxed set for `(shared.id, univ, bits)`, caching on miss.
    #[inline]
    pub(crate) fn get_or_box(
        &mut self,
        shared: &VmShared,
        univ: UnivId,
        bits: u64,
    ) -> Option<Value> {
        if bits == 0 {
            return Some(Value::empty_set());
        }
        let universe = shared.universes.get(usize::from(univ))?;
        let key = bits.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ shared.id.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ u64::from(univ).wrapping_mul(0x94d0_49bb_1331_11eb);
        let idx =
            usize::try_from((key ^ (key >> 32)) & u64::try_from(BITSET_CACHE_MASK).unwrap_or(0))
                .unwrap_or(0);
        if let Some(Some(entry)) = self.slots.get(idx)
            && entry.shared_id == shared.id
            && entry.univ == univ
            && entry.bits == bits
        {
            return Some(entry.value.clone());
        }
        let value = universe.mask_to_value(bits);
        if universe.elems.len() <= 16 {
            if self.slots.is_empty() {
                self.slots.resize_with(BITSET_CACHE_SIZE, || None);
            }
            self.slots[idx] = Some(BitsetBoxEntry {
                shared_id: shared.id,
                univ,
                bits,
                value: value.clone(),
            });
        }
        Some(value)
    }
}

/// Runtime state of a non-borrowed VM loop iterator stored in thread-local scratch.
#[derive(Debug)]
pub(crate) enum IterState {
    /// Inactive iterator slot.
    Empty,
    /// Iterating set bits of a `Bitset64` in ascending bit order.
    Bitset {
        /// Universe index.
        univ: UnivId,
        /// Remaining unvisited bits.
        remaining: u64,
    },
    /// Iterating an inclusive integer range `cur..=high`.
    IntRange {
        /// Next integer to yield.
        cur: i32,
        /// Inclusive upper bound.
        high: i32,
        /// Set when iteration has finished.
        done: bool,
    },
    /// Iterating a pre-materialized constant domain in `VmProgram::const_domains`.
    ConstDom {
        /// Index into `VmProgram::const_domains`.
        dom: u16,
        /// Next element index.
        idx: usize,
    },
    /// Iterating a dynamically materialized slice of values.
    OwnedVec {
        /// Owned elements in `Bindings` order.
        vals: Arc<[Value]>,
        /// Next element index.
        idx: usize,
    },
    /// Iterating an explicit set directly via its `Value` (`Arc<SetData>`) and
    /// optional cached `Bindings` index permutation, avoiding per-element clones.
    OwnedSet {
        /// Explicit set value owning the `Arc<SetData>` backing slice.
        set: Value,
        /// Optional cached `Bindings` permutation (`None` means identity `0..raw.len()`).
        order: Option<Arc<[usize]>>,
        /// Next element index.
        idx: usize,
    },
    /// Iterating subsets of a small `Bitset64` in exact `PowerSetCursor` bitmask order.
    BitsetPowerSet {
        /// Universe index.
        univ: UnivId,
        /// Universe bit positions of set elements in `Normalized` order.
        elem_bits: [u8; 20],
        /// Number of elements in the base bitset (`<= 20`).
        count: u8,
        /// True when `elem_bits[i] == i` for all elements.
        identity: bool,
        /// Minimum subset cardinality (`0` = unconstrained).
        min_card: u8,
        /// Required subset-position bits (every yielded mask satisfies `(mask & req_mask) == req_mask`).
        req_mask: u32,
        /// Next subset bitmask.
        next_mask: u32,
        /// Exclusive upper bound (`1 << count`, or `(1 << count) - 1` when full set excluded).
        limit: u32,
        /// Optional radius-1 Hamming filter: `(center_pos_mask, exclude_center, phase)`.
        hamming1: Option<(u32, bool, u8)>,
    },
    /// Iterating subsets of a dynamic finite set (`1 <= |S| <= 64`) in exact `PowerSetCursor`
    /// bitmask order with pre-materialization bitmask & projected filters.
    PowerSet {
        /// Elements in `Enumeration::Normalized` order (`len <= 64`).
        elems: Arc<[Value]>,
        /// Required subset-position bits (every yielded mask satisfies `(mask & req_mask) == req_mask`).
        req_mask: u64,
        /// Free subset-position bits (`allowed & !req_mask`).
        free_mask: u64,
        /// Next free-bit submask to yield (`mask = req_mask | next_sub`).
        next_sub: u64,
        /// True once all valid masks have been yielded.
        done: bool,
        /// Minimum subset cardinality (`0` = unconstrained).
        min_card: u8,
        /// Maximum subset cardinality (`64` = unconstrained).
        max_card: u8,
        /// Exclude the full base set when true.
        exclude_full: bool,
        /// Optional radius-1 symmetric-difference filter: `(center_mask, exclude_center, phase)`.
        hamming1: Option<(u64, bool, u8)>,
        /// Optional projected prefilter (`|univ| <= 6` truth table or `|univ| <= 64` req/min-card).
        filter: Option<Box<DynamicPowersetFilter>>,
    },
}

/// Projected bitmask prefilter mode for a dynamic `IterState::PowerSet`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ProjectedPowersetFilter {
    /// 6-element universe truth table (`|univ| <= 6`, bit `ubits` must be 1).
    TruthTable(u64),
    /// Projected distinct-attribute cardinality bounds (`min_proj <= popcount(ubits) <= max_proj`).
    CardBounds { min_proj: u8, max_proj: u8 },
}

/// Projected bitmask prefilter attached to a dynamic `IterState::PowerSet`.
#[derive(Debug)]
pub(crate) struct DynamicPowersetFilter {
    /// Per-element mapped attribute/universe bit (`elem_bits[i] < 64` for `i < elems.len()`).
    pub(crate) elem_bits: [u8; 64],
    /// Filter mode: truth table (`|univ| <= 6`) or projected cardinality bounds (`<= 64`).
    pub(crate) kind: ProjectedPowersetFilter,
}

/// `VmShared`-independent value stored in the per-parent epoch memo table.
#[derive(Clone, Debug)]
pub(crate) enum ParentMemoVal {
    Int(i32),
    Bool(bool),
    Bitset(u64),
    Boxed(Value),
}

#[derive(Debug)]
struct ParentMemoEntry {
    epoch: u64,
    site_id: u64,
    arg_idx: u16,
    val: ParentMemoVal,
}

const EXTERNAL_EPOCH_BIT: u64 = 1_u64 << 63;

/// Cross-action per-parent epoch-stamped direct-mapped memo cache.
#[derive(Debug, Default)]
pub(crate) struct ParentMemoCache {
    epoch: u64,
    next_local_epoch: u64,
    active: bool,
    entries: Vec<Option<ParentMemoEntry>>,
}

impl ParentMemoCache {
    #[inline]
    pub(crate) const fn begin_epoch(&mut self) {
        let next = self.next_local_epoch.wrapping_add(1) & !EXTERNAL_EPOCH_BIT;
        self.next_local_epoch = if next == 0 { 1 } else { next };
        self.epoch = self.next_local_epoch;
        self.active = true;
    }

    #[inline]
    pub(crate) const fn resume_external_epoch(&mut self, external_epoch: u64) {
        self.epoch = external_epoch | EXTERNAL_EPOCH_BIT;
        self.active = true;
    }

    #[inline]
    pub(crate) const fn end_epoch(&mut self) {
        self.active = false;
    }

    #[inline]
    pub(crate) const fn current_epoch(&self) -> u64 {
        if self.active { self.epoch } else { 0 }
    }

    #[inline]
    pub(crate) fn lookup(&self, site_id: u64, arg_idx: u16) -> Option<ParentMemoVal> {
        if !self.active {
            return None;
        }
        let h = site_id.wrapping_add(u64::from(arg_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let idx = usize::try_from((h ^ (h >> 16)) & u64::try_from(PARENT_MEMO_MASK).unwrap_or(0))
            .unwrap_or(0);
        let entry = self.entries.get(idx)?.as_ref()?;
        (entry.epoch == self.epoch && entry.site_id == site_id && entry.arg_idx == arg_idx)
            .then(|| entry.val.clone())
    }

    #[inline]
    pub(crate) fn store(&mut self, site_id: u64, arg_idx: u16, val: ParentMemoVal) {
        if !self.active {
            return;
        }
        let h = site_id.wrapping_add(u64::from(arg_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let idx = usize::try_from((h ^ (h >> 16)) & u64::try_from(PARENT_MEMO_MASK).unwrap_or(0))
            .unwrap_or(0);
        if self.entries.is_empty() {
            self.entries.resize_with(PARENT_MEMO_SIZE, || None);
        }
        self.entries[idx] = Some(ParentMemoEntry {
            epoch: self.epoch,
            site_id,
            arg_idx,
            val,
        });
    }

    pub(crate) fn clear(&mut self) {
        self.active = false;
        self.entries.clear();
    }
}

const VALUE_MEMO_SIZE: usize = 512;
const VALUE_MEMO_MASK: usize = VALUE_MEMO_SIZE - 1;

#[derive(Debug)]
struct ValueMemoEntry {
    site_id: u64,
    key_hash: u64,
    key: Value,
    val: ParentMemoVal,
}

/// Cross-parent bounded direct-mapped memo cache keyed by strong owned `Value`
/// (`Arc::ptr_eq` fast path via `same_representation`, zero ABA/dangling-pointer risk).
#[derive(Debug, Default)]
pub(crate) struct ValueMemoCache {
    entries: Vec<Option<ValueMemoEntry>>,
}

impl ValueMemoCache {
    #[inline]
    pub(crate) fn lookup(&self, site_id: u64, key: &Value) -> Option<ParentMemoVal> {
        if self.entries.is_empty() {
            return None;
        }
        let key_hash = diodor_values::fast_hash_value(key);
        let h = site_id.wrapping_add(key_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let idx = usize::try_from((h ^ (h >> 16)) & u64::try_from(VALUE_MEMO_MASK).unwrap_or(0))
            .unwrap_or(0);
        let entry = self.entries.get(idx)?.as_ref()?;
        (entry.site_id == site_id
            && entry.key_hash == key_hash
            && entry.key.same_representation(key))
        .then(|| entry.val.clone())
    }

    #[inline]
    pub(crate) fn store(&mut self, site_id: u64, key: Value, val: ParentMemoVal) {
        let key_hash = diodor_values::fast_hash_value(&key);
        let h = site_id.wrapping_add(key_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let idx = usize::try_from((h ^ (h >> 16)) & u64::try_from(VALUE_MEMO_MASK).unwrap_or(0))
            .unwrap_or(0);
        if self.entries.is_empty() {
            self.entries.resize_with(VALUE_MEMO_SIZE, || None);
        }
        self.entries[idx] = Some(ValueMemoEntry {
            site_id,
            key_hash,
            key,
            val,
        });
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Reusable worker-local scratch memory for VM execution (zero per-call heap allocations).
#[derive(Debug)]
pub(crate) struct VmScratch {
    /// Split 256-slot virtual register file (`Copy` scalar bank + dirty-tracked boxed bank).
    pub regs: RegFile,
    /// Non-borrowed loop iterators.
    pub iters: Vec<IterState>,
    /// Compound builder buffers for tuples, records, functions, and sets.
    pub vec_bufs: [Vec<Value>; MAX_VEC_BUFS],
    /// Direct-mapped cache for boxing small universe bitsets.
    pub bitset_cache: BitsetBoxCache,
    /// Direct-mapped cache for small map `EXCEPT` and sequence/set updates.
    pub update_cache: VmUpdateCache,
    /// Per-invocation valid bitmasks for universe-indexed memo tables.
    pub memo_valid: [u64; MAX_MEMO_TABLES],
    /// Per-invocation value storage for universe-indexed memo tables (lazily grown).
    pub memo_vals: Vec<[RegVal; 64]>,
    /// Cross-action per-parent epoch-stamped direct-mapped memo table.
    pub parent_memo: ParentMemoCache,
    /// Cross-property per-target epoch-stamped direct-mapped memo table.
    pub target_memo: ParentMemoCache,
    /// Cross-parent pure helper memo table keyed by strong owned `Value`.
    pub value_memo: ValueMemoCache,
    /// Per-site record field position inline cache (`[u8; 256]`, L1-resident).
    pub field_hints: [u8; FIELD_HINT_CACHE_SIZE],
    /// Reusable scratch state for bitset-native fused DAG `Linearize` execution.
    pub dag_lin: DagLinState,
}

impl Default for VmScratch {
    fn default() -> Self {
        Self {
            regs: RegFile::default(),
            iters: Vec::with_capacity(8),
            vec_bufs: std::array::from_fn(|_| Vec::with_capacity(8)),
            bitset_cache: BitsetBoxCache::default(),
            update_cache: VmUpdateCache::default(),
            memo_valid: [0; MAX_MEMO_TABLES],
            memo_vals: Vec::new(),
            parent_memo: ParentMemoCache::default(),
            target_memo: ParentMemoCache::default(),
            value_memo: ValueMemoCache::default(),
            field_hints: [0; FIELD_HINT_CACHE_SIZE],
            dag_lin: DagLinState::default(),
        }
    }
}

impl VmScratch {
    /// Ensure scratch iterator storage has capacity for `num_iters` iterators.
    #[inline]
    pub(crate) fn prepare_iters(&mut self, num_iters: u8) {
        let need_iters = usize::from(num_iters);
        if self.iters.len() < need_iters {
            self.iters.resize_with(need_iters, || IterState::Empty);
        }
    }

    /// Reset valid masks and ensure backing storage for `num_tables` per-invocation memo tables.
    #[inline]
    pub(crate) fn prepare_memo_tables(&mut self, num_tables: u8) {
        let need = usize::from(num_tables);
        if need == 0 {
            return;
        }
        self.memo_valid[..need].fill(0);
        if self.memo_vals.len() < need {
            self.memo_vals
                .resize_with(need, || std::array::from_fn(|_| RegVal::Empty));
        }
    }

    /// Begin a fresh parent-state epoch for cross-action pure memoization.
    #[inline]
    pub(crate) const fn begin_parent_epoch(&mut self) {
        self.parent_memo.begin_epoch();
    }

    /// End the active parent-state epoch so subsequent standalone calls never read stale entries.
    #[inline]
    pub(crate) const fn end_parent_epoch(&mut self) {
        self.parent_memo.end_epoch();
    }

    #[inline]
    pub(crate) fn lookup_parent_memo(
        &self,
        site_id: u64,
        arg_idx: u16,
        is_target: bool,
    ) -> Option<ParentMemoVal> {
        if is_target {
            self.target_memo.lookup(site_id, arg_idx)
        } else {
            self.parent_memo.lookup(site_id, arg_idx)
        }
    }

    #[inline]
    pub(crate) fn store_parent_memo(
        &mut self,
        site_id: u64,
        arg_idx: u16,
        is_target: bool,
        val: ParentMemoVal,
    ) {
        if is_target {
            self.target_memo.store(site_id, arg_idx, val);
        } else {
            self.parent_memo.store(site_id, arg_idx, val);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.regs.clear();
        self.iters.clear();
        for buf in &mut self.vec_bufs {
            buf.clear();
        }
        self.bitset_cache.slots.clear();
        self.update_cache.clear();
        self.memo_valid = [0; MAX_MEMO_TABLES];
        self.memo_vals.clear();
        self.parent_memo.clear();
        self.target_memo.clear();
        self.value_memo.clear();
    }
}
