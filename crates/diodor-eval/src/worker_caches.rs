//! Consolidated per-worker thread-local caches for `diodor-eval`.
//!
//! All relation memoization tables, VM scratch/multi-action caches, compound
//! filter/layout caches, and solver scratch buffers live as separate
//! [`RefCell`] / [`Cell`] fields inside a single [`WorkerCaches`] struct so
//! each worker thread has one TLS slot while preserving independent interior
//! mutability (zero nested-borrow risk) and explicit epoch-boundary cleanup
//! via [`clear_worker_caches`].

use std::cell::{Cell, RefCell};

use diodor_values::{FastHashMap, RecordLayout, Value};

use crate::compounds::filter_index::{AdjIndexEntry, KeyFilterEntry};
use crate::relation::compiled_fast::{ExceptCacheEntry, UnionCacheEntry};
use crate::relation::direct_cache::{
    ADAPT_SIZE, CacheEntry, DeferredEnumCacheEntry, DirectTable, GlobalOpCacheEntry,
    GroupCacheEntry, GuardCacheEntry, PureCallCacheEntry,
};
use crate::relation::solve::guard_masks::{DenseGuardCache, GuardDispatchCache};
use crate::relation::solve::vm_bridge::MultiOutBuf;
use crate::vm::value::VmScratch;
use crate::vm::{ActionProjCache, ActionVerdictCache, MultiAdaptEntry, MultiCacheEntry};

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
    pub(crate) direct_cache: RefCell<DirectTable<CacheEntry>>,
    pub(crate) guard_cache: RefCell<DirectTable<GuardCacheEntry>>,
    pub(crate) group_cache: RefCell<DirectTable<GroupCacheEntry>>,
    pub(crate) global_op_cache: RefCell<DirectTable<GlobalOpCacheEntry>>,
    pub(crate) pure_call_cache: RefCell<DirectTable<PureCallCacheEntry>>,
    pub(crate) deferred_enum_cache: RefCell<Vec<Option<DeferredEnumCacheEntry>>>,
    pub(crate) adapt_unpacked: RefCell<[(u64, u32, u32); ADAPT_SIZE]>,
    pub(crate) except_cache: RefCell<Vec<Option<ExceptCacheEntry>>>,
    pub(crate) union_cache: RefCell<Vec<Option<UnionCacheEntry>>>,
    pub(crate) worker_const_cache: RefCell<Vec<Option<(u64, Value)>>>,
    pub(crate) vm_multi_out: RefCell<MultiOutBuf>,
    pub(crate) delta_updates: RefCell<Vec<(usize, Value)>>,
    pub(crate) guard_dispatch_cache: RefCell<GuardDispatchCache>,
    pub(crate) dense_guard_cache: RefCell<DenseGuardCache>,
    pub(crate) local_binding_id: Cell<(u64, u64)>,
    pub(crate) adj_filter_cache: RefCell<Vec<Option<AdjIndexEntry>>>,
    pub(crate) key_filter_cache: RefCell<Vec<Option<KeyFilterEntry>>>,
    pub(crate) record_layouts: RefCell<FastHashMap<usize, RecordLayout>>,
    pub(crate) vm_scratch: RefCell<VmScratch>,
    pub(crate) aux_vm_scratch: RefCell<VmScratch>,
    pub(crate) multi_action_cache: RefCell<DirectTable<MultiCacheEntry>>,
    pub(crate) adapt_multi: RefCell<Box<[MultiAdaptEntry]>>,
    pub(crate) action_verdict_cache: RefCell<ActionVerdictCache>,
    pub(crate) action_proj_cache: RefCell<ActionProjCache>,
    pub(crate) enabled_vm_cache: RefCell<FastHashMap<(usize, usize), Option<crate::vm::VmProgram>>>,
}

impl WorkerCaches {
    fn new() -> Self {
        Self {
            clear_generation: Cell::new(0),
            dirty_mask: Cell::new(0),
            direct_cache: RefCell::new(DirectTable::standard()),
            guard_cache: RefCell::new(DirectTable::standard()),
            group_cache: RefCell::new(DirectTable::group()),
            global_op_cache: RefCell::new(DirectTable::standard()),
            pure_call_cache: RefCell::new(DirectTable::standard()),
            deferred_enum_cache: RefCell::new(Vec::new()),
            adapt_unpacked: RefCell::new([(0, 0, 0); ADAPT_SIZE]),
            except_cache: RefCell::new(Vec::new()),
            union_cache: RefCell::new(Vec::new()),
            worker_const_cache: RefCell::new(Vec::new()),
            vm_multi_out: RefCell::new((Vec::new(), Vec::new())),
            delta_updates: RefCell::new(Vec::new()),
            guard_dispatch_cache: RefCell::new(GuardDispatchCache::new()),
            dense_guard_cache: RefCell::new(DenseGuardCache::new()),
            local_binding_id: Cell::new((0, 0)),
            adj_filter_cache: RefCell::new(Vec::new()),
            key_filter_cache: RefCell::new(Vec::new()),
            record_layouts: RefCell::new(FastHashMap::default()),
            vm_scratch: RefCell::new(VmScratch::default()),
            aux_vm_scratch: RefCell::new(VmScratch::default()),
            multi_action_cache: RefCell::new(DirectTable::standard()),
            adapt_multi: RefCell::new(vec![MultiAdaptEntry::EMPTY; ADAPT_SIZE].into_boxed_slice()),
            action_verdict_cache: RefCell::new(ActionVerdictCache::new()),
            action_proj_cache: RefCell::new(ActionProjCache::new()),
            enabled_vm_cache: RefCell::new(FastHashMap::default()),
        }
    }

    fn clear(&self) {
        self.clear_generation
            .set(self.clear_generation.get().wrapping_add(1));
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
        clear_field!(0, self.direct_cache, DirectTable::clear);
        clear_field!(1, self.guard_cache, DirectTable::clear);
        clear_field!(2, self.group_cache, DirectTable::clear);
        clear_field!(3, self.global_op_cache, DirectTable::clear);
        clear_field!(4, self.pure_call_cache, DirectTable::clear);
        clear_field!(5, self.deferred_enum_cache, Vec::clear);
        clear_field!(6, self.adapt_unpacked, |t| t.fill((0, 0, 0)));
        clear_field!(7, self.except_cache, Vec::clear);
        clear_field!(8, self.union_cache, Vec::clear);
        clear_field!(9, self.worker_const_cache, Vec::clear);
        clear_field!(10, self.vm_multi_out, |buf| {
            buf.0.clear();
            buf.1.clear();
        });
        clear_field!(11, self.delta_updates, Vec::clear);
        clear_field!(12, self.guard_dispatch_cache, GuardDispatchCache::clear);
        clear_field!(13, self.dense_guard_cache, DenseGuardCache::clear);
        clear_field!(14, self.adj_filter_cache, Vec::clear);
        clear_field!(15, self.key_filter_cache, Vec::clear);
        clear_field!(16, self.record_layouts, FastHashMap::clear);
        clear_field!(17, self.vm_scratch, VmScratch::clear);
        clear_field!(18, self.aux_vm_scratch, VmScratch::clear);
        clear_field!(19, self.multi_action_cache, DirectTable::clear);
        clear_field!(20, self.adapt_multi, |t| t.fill(MultiAdaptEntry::EMPTY));
        clear_field!(21, self.action_verdict_cache, ActionVerdictCache::clear);
        clear_field!(22, self.action_proj_cache, ActionProjCache::clear);
        clear_field!(23, self.enabled_vm_cache, FastHashMap::clear);
        self.dirty_mask.set(dirty);
    }
}

thread_local! {
    static WORKER_CACHES: WorkerCaches = WorkerCaches::new();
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

/// Clear all thread-local evaluator, relation, compound, and VM caches on the
/// calling thread so no stale `Arc<Value>` entries persist across sequential
/// checks.
pub fn clear_worker_caches() {
    let Ok(()) = WORKER_CACHES.try_with(WorkerCaches::clear) else {
        return;
    };
}

#[cfg(test)]
mod tests {
    use super::{WORKER_CACHES, clear_worker_caches, with};
    use diodor_values::Value;

    #[test]
    fn clear_worker_caches_is_fail_closed_when_borrowed() {
        clear_worker_caches();
        with(|caches| {
            caches
                .worker_const_cache
                .borrow_mut()
                .push(Some((42, Value::int(7))));
        });
        let gen_before = WORKER_CACHES.with(|c| c.clear_generation.get());
        WORKER_CACHES.with(|caches| {
            let guard = caches.worker_const_cache.borrow();
            assert!(!guard.is_empty());
            clear_worker_caches();
            assert_ne!(caches.dirty_mask.get(), 0);
            assert_eq!(caches.clear_generation.get(), gen_before.wrapping_add(1));
            drop(guard);
        });
        with(|caches| {
            assert_eq!(caches.dirty_mask.get(), 0);
            assert!(caches.worker_const_cache.borrow().is_empty());
        });
    }
}
