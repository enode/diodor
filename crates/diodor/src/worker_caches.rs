//! Consolidated per-worker thread-local caches and run-scoped L2 state for `diodor`.
//!
//! All provider reduction/prior caches, invariant memoization tables, packed
//! dictionary caches, action-property caches, packed-direct buffers, and
//! online edgeless counters live as separate [`RefCell`] / [`Cell`] fields
//! inside a single [`WorkerCaches`] struct so each worker thread has one TLS
//! slot while preserving independent interior mutability (zero nested-borrow
//! risk) and fail-closed epoch-boundary cleanup via [`clear_worker_caches`].
//!
//! Cross-worker layer L2 snapshots live on per-provider [`ReducedL2State`] and
//! [`TlConsL2State`] structs rather than process-global statics so sequential
//! and concurrent in-process checks remain strictly isolated.

use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex, PoisonError};

use crate::invariant_plan::{InvariantCacheEntry, TL_CONS_U8_CACHE_SIZE, TlConsequentU8Cache};
use crate::packed::{PackPtrEntry, WorkerDictCache};
use crate::provider::action_prop::ActionPropParentCache;
use crate::provider::caches::FamilyPriorEntry;
use crate::provider::flatten::packed_direct::PackedDirectTls;
use crate::provider::reduced::{
    PRIOR_ROW_CACHE_MIN_SETS, PriorRowCache, PriorRowEntry, PriorRowSet, ReducedKeyCacheSet,
    SYMMETRY_FP128_CACHE_MIN_SETS, SymmetryFp128CacheSet, SymmetryFp128Parent, ViewElemCacheEntry,
    apply_prior_row_entries, apply_sym_fp128_entries,
};

#[derive(Clone)]
pub(crate) struct TlConsU8L2Snapshot {
    pub(crate) packer_id: u64,
    pub(crate) table: Vec<u64>,
}

#[derive(Default)]
struct TlConsU8L2Pending {
    packer_id: u64,
    keys: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct WorkerTlConsU8L2 {
    pub(crate) in_parallel_layer: bool,
    pub(crate) snapshot: Option<Arc<TlConsU8L2Snapshot>>,
    pub(crate) pending_packer_id: u64,
    pub(crate) pending: Vec<u64>,
}

impl WorkerTlConsU8L2 {
    pub(crate) const fn new() -> Self {
        Self {
            in_parallel_layer: false,
            snapshot: None,
            pending_packer_id: 0,
            pending: Vec::new(),
        }
    }
}

/// Run-scoped L2 snapshot and pending buffer for packed-u8 consequent memoization.
#[derive(Default)]
pub(crate) struct TlConsL2State {
    published: Mutex<Option<Arc<TlConsU8L2Snapshot>>>,
    pending: Mutex<TlConsU8L2Pending>,
}

impl std::fmt::Debug for TlConsL2State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TlConsL2State").finish_non_exhaustive()
    }
}

impl TlConsL2State {
    pub(crate) fn refresh_worker(&self) {
        let snap = self
            .published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        with(|c| {
            let mut w = c.worker_tl_cons_l2.borrow_mut();
            w.in_parallel_layer = true;
            w.snapshot = snap;
        });
    }

    pub(crate) fn flush_worker(&self) {
        with(|c| {
            let mut w = c.worker_tl_cons_l2.borrow_mut();
            w.in_parallel_layer = false;
            w.snapshot = None;
            if !w.pending.is_empty() {
                let mut q = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
                if q.packer_id != w.pending_packer_id {
                    q.packer_id = w.pending_packer_id;
                    q.keys.clear();
                }
                q.keys.append(&mut w.pending);
            }
        });
    }

    pub(crate) fn publish_layer(&self) {
        let mut q = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        if q.keys.is_empty() {
            return;
        }
        let pid = q.packer_id;
        let mut guard = self
            .published
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard
            .as_ref()
            .is_none_or(|s| s.packer_id != pid || s.table.is_empty())
        {
            *guard = Some(Arc::new(TlConsU8L2Snapshot {
                packer_id: pid,
                table: vec![0; TL_CONS_U8_CACHE_SIZE],
            }));
        }
        if let Some(arc) = guard.as_mut() {
            let snap = Arc::make_mut(arc);
            for key in q.keys.drain(..) {
                snap.table[TlConsequentU8Cache::slot_index(key)] = key;
            }
        }
    }

    pub(crate) fn clear(&self) {
        *self
            .published
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        let mut q = self.pending.lock().unwrap_or_else(PoisonError::into_inner);
        q.packer_id = 0;
        q.keys.clear();
    }
}

#[derive(Clone)]
pub(crate) struct PriorRowL2Snapshot {
    pub(crate) search_epoch: u64,
    pub(crate) packer_id: u64,
    pub(crate) stores: usize,
    pub(crate) sets: Vec<PriorRowSet>,
}

#[derive(Default)]
struct PriorRowL2Pending {
    search_epoch: u64,
    packer_id: u64,
    entries: Vec<PriorRowEntry>,
}

#[derive(Default)]
pub(crate) struct WorkerPriorRowL2 {
    pub(crate) in_parallel_layer: bool,
    pub(crate) snapshot: Option<Arc<PriorRowL2Snapshot>>,
    pub(crate) pending_epoch: u64,
    pub(crate) pending_packer_id: u64,
    pub(crate) pending: Vec<PriorRowEntry>,
}

impl WorkerPriorRowL2 {
    pub(crate) const fn new() -> Self {
        Self {
            in_parallel_layer: false,
            snapshot: None,
            pending_epoch: 0,
            pending_packer_id: 0,
            pending: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct SymFp128L2Snapshot {
    pub(crate) search_epoch: u64,
    pub(crate) stores: usize,
    pub(crate) sets: Vec<SymmetryFp128CacheSet>,
}

#[derive(Default)]
struct SymFp128L2Pending {
    search_epoch: u64,
    entries: Vec<(u128, u128, u16)>,
}

#[derive(Default)]
pub(crate) struct WorkerSymFp128L2 {
    pub(crate) in_parallel_layer: bool,
    pub(crate) snapshot: Option<Arc<SymFp128L2Snapshot>>,
    pub(crate) pending_epoch: u64,
    pub(crate) pending: Vec<(u128, u128, u16)>,
}

impl WorkerSymFp128L2 {
    pub(crate) const fn new() -> Self {
        Self {
            in_parallel_layer: false,
            snapshot: None,
            pending_epoch: 0,
            pending: Vec::new(),
        }
    }
}

/// Run-scoped L2 snapshots and pending buffers for symmetry fingerprints and
/// exact prior rows, owned by each `ConfiguredProvider`.
#[derive(Default)]
pub(crate) struct ReducedL2State {
    prior_row_published: Mutex<Option<Arc<PriorRowL2Snapshot>>>,
    prior_row_pending: Mutex<PriorRowL2Pending>,
    sym_fp128_published: Mutex<Option<Arc<SymFp128L2Snapshot>>>,
    sym_fp128_pending: Mutex<SymFp128L2Pending>,
}

impl std::fmt::Debug for ReducedL2State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReducedL2State").finish_non_exhaustive()
    }
}

impl ReducedL2State {
    pub(crate) fn refresh_worker(&self) {
        let sym_snap = self
            .sym_fp128_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let prior_snap = self
            .prior_row_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        with(|caches| {
            let mut ws = caches.worker_sym_fp128_l2.borrow_mut();
            ws.in_parallel_layer = true;
            ws.snapshot = sym_snap;
            let mut wp = caches.worker_prior_row_l2.borrow_mut();
            wp.in_parallel_layer = true;
            wp.snapshot = prior_snap;
        });
    }

    pub(crate) fn flush_worker(&self) {
        with(|caches| {
            let mut ws = caches.worker_sym_fp128_l2.borrow_mut();
            ws.in_parallel_layer = false;
            ws.snapshot = None;
            if !ws.pending.is_empty() {
                let mut q = self
                    .sym_fp128_pending
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if q.search_epoch != ws.pending_epoch {
                    q.search_epoch = ws.pending_epoch;
                    q.entries.clear();
                }
                q.entries.append(&mut ws.pending);
            }
            let mut wp = caches.worker_prior_row_l2.borrow_mut();
            wp.in_parallel_layer = false;
            wp.snapshot = None;
            if !wp.pending.is_empty() {
                let mut q = self
                    .prior_row_pending
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if q.search_epoch != wp.pending_epoch || q.packer_id != wp.pending_packer_id {
                    q.search_epoch = wp.pending_epoch;
                    q.packer_id = wp.pending_packer_id;
                    q.entries.clear();
                }
                q.entries.append(&mut wp.pending);
            }
        });
    }

    pub(crate) fn publish_layer(&self) {
        self.publish_sym_fp128();
        self.publish_prior_rows();
    }

    fn publish_sym_fp128(&self) {
        let mut sym_q = self
            .sym_fp128_pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if sym_q.entries.is_empty() {
            return;
        }
        let epoch = sym_q.search_epoch;
        let mut pub_guard = self
            .sym_fp128_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if pub_guard
            .as_ref()
            .is_none_or(|s| s.search_epoch != epoch || s.sets.is_empty())
        {
            *pub_guard = Some(Arc::new(SymFp128L2Snapshot {
                search_epoch: epoch,
                stores: 0,
                sets: vec![SymmetryFp128CacheSet::default(); SYMMETRY_FP128_CACHE_MIN_SETS],
            }));
        }
        if let Some(arc) = pub_guard.as_mut() {
            let snap = Arc::make_mut(arc);
            apply_sym_fp128_entries(
                snap.search_epoch,
                &mut snap.stores,
                &mut snap.sets,
                &mut sym_q.entries,
            );
        }
    }

    fn publish_prior_rows(&self) {
        let mut prior_q = self
            .prior_row_pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if prior_q.entries.is_empty() {
            return;
        }
        let (epoch, pid) = (prior_q.search_epoch, prior_q.packer_id);
        let mut pub_guard = self
            .prior_row_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if pub_guard
            .as_ref()
            .is_none_or(|s| s.search_epoch != epoch || s.packer_id != pid || s.sets.is_empty())
        {
            *pub_guard = Some(Arc::new(PriorRowL2Snapshot {
                search_epoch: epoch,
                packer_id: pid,
                stores: 0,
                sets: vec![PriorRowSet::default(); PRIOR_ROW_CACHE_MIN_SETS],
            }));
        }
        if let Some(arc) = pub_guard.as_mut() {
            let snap = Arc::make_mut(arc);
            apply_prior_row_entries(&mut snap.stores, &mut snap.sets, &mut prior_q.entries);
        }
    }

    pub(crate) fn clear(&self) {
        *self
            .sym_fp128_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        let mut sq = self
            .sym_fp128_pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        sq.search_epoch = 0;
        sq.entries.clear();
        drop(sq);
        *self
            .prior_row_published
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        let mut pq = self
            .prior_row_pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        pq.search_epoch = 0;
        pq.packer_id = 0;
        pq.entries.clear();
    }
}

fn try_clear_slot<T>(cell: &RefCell<T>, bit: u32, dirty: &mut u32, clear: impl FnOnce(&mut T)) {
    if let Ok(mut guard) = cell.try_borrow_mut() {
        clear(&mut guard);
        *dirty &= !bit;
    } else {
        *dirty |= bit;
    }
}

pub(crate) struct WorkerCaches {
    clear_generation: Cell<u64>,
    dirty_mask: Cell<u32>,
    pub(crate) view_elem_cache: RefCell<Vec<Option<ViewElemCacheEntry>>>,
    pub(crate) reduced_key_cache: RefCell<Vec<ReducedKeyCacheSet>>,
    pub(crate) reduced_key_cache_stores: Cell<usize>,
    pub(crate) symmetry_fp128_cache: RefCell<Vec<SymmetryFp128CacheSet>>,
    pub(crate) symmetry_fp128_cache_stores: Cell<usize>,
    pub(crate) sym_fp128_parent: RefCell<Option<Box<SymmetryFp128Parent>>>,
    pub(crate) exact_prior_row_cache: RefCell<PriorRowCache>,
    pub(crate) worker_prior_row_l2: RefCell<WorkerPriorRowL2>,
    pub(crate) worker_sym_fp128_l2: RefCell<WorkerSymFp128L2>,
    pub(crate) family_prior_cache: RefCell<Vec<Option<FamilyPriorEntry>>>,
    pub(crate) invariant_cache: RefCell<Vec<Option<InvariantCacheEntry>>>,
    pub(crate) invariant_cache_stores: Cell<usize>,
    pub(crate) tl_cons_u8_cache: RefCell<TlConsequentU8Cache>,
    pub(crate) worker_tl_cons_l2: RefCell<WorkerTlConsU8L2>,
    pub(crate) online_checked_batch: Cell<(u64, usize)>,
    pub(crate) pack_ptr_cache: RefCell<Vec<Option<PackPtrEntry>>>,
    pub(crate) pack_ptr_cache_stores: Cell<usize>,
    pub(crate) worker_dict_cache: RefCell<WorkerDictCache>,
    pub(crate) action_prop_parent_cache: RefCell<ActionPropParentCache>,
    pub(crate) packed_direct_tls: RefCell<PackedDirectTls>,
}

impl WorkerCaches {
    const fn new() -> Self {
        Self {
            clear_generation: Cell::new(0),
            dirty_mask: Cell::new(0),
            view_elem_cache: RefCell::new(Vec::new()),
            reduced_key_cache: RefCell::new(Vec::new()),
            reduced_key_cache_stores: Cell::new(0),
            symmetry_fp128_cache: RefCell::new(Vec::new()),
            symmetry_fp128_cache_stores: Cell::new(0),
            sym_fp128_parent: RefCell::new(None),
            exact_prior_row_cache: RefCell::new(PriorRowCache::new()),
            worker_prior_row_l2: RefCell::new(WorkerPriorRowL2::new()),
            worker_sym_fp128_l2: RefCell::new(WorkerSymFp128L2::new()),
            family_prior_cache: RefCell::new(Vec::new()),
            invariant_cache: RefCell::new(Vec::new()),
            invariant_cache_stores: Cell::new(0),
            tl_cons_u8_cache: RefCell::new(TlConsequentU8Cache::new()),
            worker_tl_cons_l2: RefCell::new(WorkerTlConsU8L2::new()),
            online_checked_batch: Cell::new((0, 0)),
            pack_ptr_cache: RefCell::new(Vec::new()),
            pack_ptr_cache_stores: Cell::new(0),
            worker_dict_cache: RefCell::new(WorkerDictCache::new()),
            action_prop_parent_cache: RefCell::new(ActionPropParentCache::new()),
            packed_direct_tls: RefCell::new(PackedDirectTls::new()),
        }
    }

    fn clear(&self) {
        self.clear_generation
            .set(self.clear_generation.get().wrapping_add(1));
        self.reduced_key_cache_stores.set(0);
        self.symmetry_fp128_cache_stores.set(0);
        self.invariant_cache_stores.set(0);
        self.online_checked_batch.set((0, 0));
        self.pack_ptr_cache_stores.set(0);
        self.clear_slots(u32::MAX);
    }

    #[cold]
    fn flush_deferred_clears(&self) {
        let mask = self.dirty_mask.get();
        if mask != 0 {
            self.clear_slots(mask);
        }
    }

    fn clear_slots(&self, target_mask: u32) {
        let mut dirty = self.dirty_mask.get();
        macro_rules! clear_field {
            ($bit:expr, $field:expr, $op:expr) => {
                if (target_mask & (1_u32 << $bit)) != 0 {
                    try_clear_slot(&$field, 1_u32 << $bit, &mut dirty, $op);
                }
            };
        }
        clear_field!(0, self.view_elem_cache, Vec::clear);
        clear_field!(1, self.reduced_key_cache, Vec::clear);
        clear_field!(2, self.symmetry_fp128_cache, Vec::clear);
        clear_field!(3, self.sym_fp128_parent, |p| *p = None);
        clear_field!(4, self.exact_prior_row_cache, |c| *c = PriorRowCache::new());
        clear_field!(5, self.worker_prior_row_l2, |c| {
            *c = WorkerPriorRowL2::new();
        });
        clear_field!(6, self.worker_sym_fp128_l2, |c| {
            *c = WorkerSymFp128L2::new();
        });
        clear_field!(7, self.family_prior_cache, Vec::clear);
        clear_field!(8, self.invariant_cache, Vec::clear);
        clear_field!(9, self.tl_cons_u8_cache, TlConsequentU8Cache::clear);
        clear_field!(10, self.worker_tl_cons_l2, |c| *c = WorkerTlConsU8L2::new());
        clear_field!(11, self.pack_ptr_cache, Vec::clear);
        clear_field!(12, self.worker_dict_cache, WorkerDictCache::clear);
        clear_field!(13, self.action_prop_parent_cache, |c| {
            *c = ActionPropParentCache::new();
        });
        clear_field!(14, self.packed_direct_tls, |c| *c = PackedDirectTls::new());
        self.dirty_mask.set(dirty);
    }
}

thread_local! {
    static WORKER_CACHES: WorkerCaches = const { WorkerCaches::new() };
}

#[inline]
pub(crate) fn with<R>(f: impl FnOnce(&WorkerCaches) -> R) -> R {
    WORKER_CACHES.with(|caches| {
        if caches.dirty_mask.get() != 0 {
            caches.flush_deferred_clears();
        }
        f(caches)
    })
}

/// Clear all thread-local checker, evaluator, value, and search worker caches
/// on the calling thread so no stale `Arc<Value>` entries leak across
/// sequential checks.
pub fn clear_worker_caches() {
    diodor_eval::clear_worker_caches();
    diodor_values::clear_worker_caches();
    diodor_search::clear_worker_caches();
    let Ok(()) = WORKER_CACHES.try_with(WorkerCaches::clear) else {
        return;
    };
}

#[cfg(test)]
mod tests {
    use super::{WORKER_CACHES, clear_worker_caches, with};

    #[test]
    fn clear_worker_caches_is_fail_closed_when_borrowed() {
        clear_worker_caches();
        with(|caches| {
            caches.family_prior_cache.borrow_mut().push(None);
        });
        let gen_before = WORKER_CACHES.with(|c| c.clear_generation.get());
        WORKER_CACHES.with(|caches| {
            let guard = caches.family_prior_cache.borrow();
            assert!(!guard.is_empty());
            clear_worker_caches();
            assert_ne!(caches.dirty_mask.get(), 0);
            assert_eq!(caches.clear_generation.get(), gen_before.wrapping_add(1));
            drop(guard);
        });
        with(|caches| {
            assert_eq!(caches.dirty_mask.get(), 0);
            assert!(caches.family_prior_cache.borrow().is_empty());
        });
    }
}
