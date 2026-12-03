//! Consolidated per-worker thread-local caches for `diodor-search`.
//!
//! All worker-local dedup pools and flush scratch buffers live as separate
//! [`RefCell`] fields inside a single [`WorkerCaches`] struct so each worker
//! thread has one TLS slot with explicit cleanup via [`clear_worker_caches`].

use std::cell::{Cell, RefCell};

use crate::bfs::visited::{LocalDedupSet, LocalDedupU32Set};
use crate::fp128::WorkerFp128Cache;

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
    pub(crate) worker_dedup_pool: RefCell<Vec<LocalDedupSet>>,
    pub(crate) worker_dedup_u32_pool: RefCell<Vec<LocalDedupU32Set>>,
    pub(crate) flush_row_scratch: RefCell<Vec<u32>>,
    pub(crate) fp128_l1: RefCell<WorkerFp128Cache>,
}

impl WorkerCaches {
    const fn new() -> Self {
        Self {
            clear_generation: Cell::new(0),
            dirty_mask: Cell::new(0),
            worker_dedup_pool: RefCell::new(Vec::new()),
            worker_dedup_u32_pool: RefCell::new(Vec::new()),
            flush_row_scratch: RefCell::new(Vec::new()),
            fp128_l1: RefCell::new(WorkerFp128Cache::new()),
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
        clear_field!(0, self.worker_dedup_pool, Vec::clear);
        clear_field!(1, self.worker_dedup_u32_pool, Vec::clear);
        clear_field!(2, self.flush_row_scratch, Vec::clear);
        clear_field!(3, self.fp128_l1, WorkerFp128Cache::clear);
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

#[inline]
pub(crate) fn try_with<R>(
    f: impl FnOnce(&WorkerCaches) -> R,
) -> Result<R, std::thread::AccessError> {
    WORKER_CACHES.try_with(|caches| {
        if caches.dirty_mask.get() != 0 {
            caches.flush_deferred_clears();
        }
        f(caches)
    })
}

/// Clear all thread-local search dedup pools and scratch buffers on the calling
/// thread.
pub fn clear_worker_caches() {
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
            caches.flush_row_scratch.borrow_mut().push(7);
        });
        let gen_before = WORKER_CACHES.with(|c| c.clear_generation.get());
        WORKER_CACHES.with(|caches| {
            let guard = caches.flush_row_scratch.borrow();
            assert!(!guard.is_empty());
            clear_worker_caches();
            assert_ne!(caches.dirty_mask.get(), 0);
            assert_eq!(caches.clear_generation.get(), gen_before.wrapping_add(1));
            drop(guard);
        });
        with(|caches| {
            assert_eq!(caches.dirty_mask.get(), 0);
            assert!(caches.flush_row_scratch.borrow().is_empty());
        });
    }
}
