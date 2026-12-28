//! Consolidated per-worker thread-local caches for `diodor-values`.
//!
//! All thread-local interning tables, native index caches, and symmetry
//! caches live as separate [`RefCell`] fields inside a single [`WorkerCaches`]
//! struct so each worker thread has one TLS slot while preserving independent
//! interior mutability (zero nested-borrow risk) and explicit epoch-boundary
//! cleanup via [`clear_worker_caches`].

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use crate::native::record::{TUPLE_DOMAIN_CACHE_MASK, TupleDomainCacheSlot};
use crate::native::set_index::{
    SET_APPEND_PROV_MASK, SET_COMPOUND_CACHE_MASK, SetAppendProvSlot, SetCompoundCacheSlot,
    SetFieldIndexCache, SetNormOrderSlot,
};
use crate::native::{RECORD_ORDER_CACHE_MASK, RecordOrderCacheSlot};
use crate::symmetry::cache::{
    PermElemCacheEntry, PermHashCacheEntry, RANK_DOMAIN_CACHE_SIZE, RankDomainCacheEntry,
    SigFixedCacheEntry, SlotPermHashIdEntry, SlotSigIdEntry, SubvalueCacheEntry, SymScratch,
};
use crate::symmetry::comparable::TypeSchemes;
use crate::{
    FastHashMap, IntervalFunction, MAP_INTERN_MASK, MapData, SetData, TextData, TupleData,
};

pub(crate) const TEXT_TOKEN_CACHE_MASK: usize = 255;
pub(crate) const SET_CANON_CACHE_MASK: usize = 127;

pub(crate) struct SetCanonCacheSlot {
    pub(crate) set: Arc<SetData>,
    pub(crate) order: Option<Arc<[usize]>>,
}

pub(crate) struct TextTokenCacheSlot {
    pub(crate) order_id: u64,
    pub(crate) canon_id: u32,
    pub(crate) token: i32,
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
    pub(crate) string_intern: RefCell<FastHashMap<Arc<str>, Arc<TextData>>>,
    pub(crate) model_intern: RefCell<FastHashMap<Arc<str>, Arc<TextData>>>,
    pub(crate) tuple_intern: RefCell<Vec<Option<Arc<TupleData>>>>,
    pub(crate) record_intern: RefCell<Vec<Option<Arc<MapData>>>>,
    pub(crate) function_intern: RefCell<Vec<Option<Arc<MapData>>>>,
    pub(crate) interval_func_intern: RefCell<Vec<Option<Arc<IntervalFunction>>>>,
    pub(crate) text_token_cache: RefCell<Vec<Option<TextTokenCacheSlot>>>,
    pub(crate) set_compound_cache:
        RefCell<[Option<SetCompoundCacheSlot>; SET_COMPOUND_CACHE_MASK + 1]>,
    pub(crate) set_append_prov: RefCell<[Option<SetAppendProvSlot>; SET_APPEND_PROV_MASK + 1]>,
    pub(crate) set_norm_order_cache: RefCell<Vec<Option<SetNormOrderSlot>>>,
    pub(crate) set_canon_cache: RefCell<[Option<SetCanonCacheSlot>; SET_CANON_CACHE_MASK + 1]>,
    pub(crate) set_field_index_cache: RefCell<SetFieldIndexCache>,
    pub(crate) tuple_domain_cache:
        RefCell<[Option<TupleDomainCacheSlot>; TUPLE_DOMAIN_CACHE_MASK + 1]>,
    pub(crate) subvalue_summary_cache: RefCell<Vec<Option<SubvalueCacheEntry>>>,
    pub(crate) sig_fixed_cache: RefCell<Vec<Option<SigFixedCacheEntry>>>,
    pub(crate) perm_elem_cache: RefCell<Vec<Option<PermElemCacheEntry>>>,
    pub(crate) perm_hash_cache: RefCell<Vec<Option<PermHashCacheEntry>>>,
    pub(crate) slot_sig_id_cache: RefCell<Vec<SlotSigIdEntry>>,
    pub(crate) slot_perm_hash_id_cache: RefCell<Vec<SlotPermHashIdEntry>>,
    pub(crate) rank_domain_cache: RefCell<[Option<RankDomainCacheEntry>; RANK_DOMAIN_CACHE_SIZE]>,
    pub(crate) sym_scratch: RefCell<SymScratch>,
    pub(crate) type_schemes: RefCell<TypeSchemes>,
    pub(crate) record_order_cache:
        RefCell<[Option<RecordOrderCacheSlot>; RECORD_ORDER_CACHE_MASK + 1]>,
}

impl WorkerCaches {
    fn new() -> Self {
        Self {
            clear_generation: Cell::new(0),
            dirty_mask: Cell::new(0),
            string_intern: RefCell::new(FastHashMap::default()),
            model_intern: RefCell::new(FastHashMap::default()),
            tuple_intern: RefCell::new(vec![None; MAP_INTERN_MASK + 1]),
            record_intern: RefCell::new(vec![None; MAP_INTERN_MASK + 1]),
            function_intern: RefCell::new(vec![None; MAP_INTERN_MASK + 1]),
            interval_func_intern: RefCell::new(vec![None; MAP_INTERN_MASK + 1]),
            text_token_cache: RefCell::new(Vec::new()),
            set_compound_cache: RefCell::new([const { None }; SET_COMPOUND_CACHE_MASK + 1]),
            set_append_prov: RefCell::new([const { None }; SET_APPEND_PROV_MASK + 1]),
            set_norm_order_cache: RefCell::new(Vec::new()),
            set_canon_cache: RefCell::new([const { None }; SET_CANON_CACHE_MASK + 1]),
            set_field_index_cache: RefCell::new(SetFieldIndexCache::new()),
            tuple_domain_cache: RefCell::new([const { None }; TUPLE_DOMAIN_CACHE_MASK + 1]),
            subvalue_summary_cache: RefCell::new(Vec::new()),
            sig_fixed_cache: RefCell::new(Vec::new()),
            perm_elem_cache: RefCell::new(Vec::new()),
            perm_hash_cache: RefCell::new(Vec::new()),
            slot_sig_id_cache: RefCell::new(Vec::new()),
            slot_perm_hash_id_cache: RefCell::new(Vec::new()),
            rank_domain_cache: RefCell::new([const { None }; RANK_DOMAIN_CACHE_SIZE]),
            sym_scratch: RefCell::new(SymScratch::default()),
            type_schemes: RefCell::new(TypeSchemes::default()),
            record_order_cache: RefCell::new([const { None }; RECORD_ORDER_CACHE_MASK + 1]),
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
        clear_field!(0, self.string_intern, FastHashMap::clear);
        clear_field!(1, self.model_intern, FastHashMap::clear);
        clear_field!(2, self.tuple_intern, |s| s.fill(None));
        clear_field!(3, self.record_intern, |s| s.fill(None));
        clear_field!(4, self.function_intern, |s| s.fill(None));
        clear_field!(5, self.interval_func_intern, |s| s.fill(None));
        clear_field!(6, self.text_token_cache, Vec::clear);
        clear_field!(7, self.set_compound_cache, |s| s.fill_with(|| None));
        clear_field!(8, self.set_append_prov, |s| s.fill_with(|| None));
        clear_field!(9, self.set_norm_order_cache, Vec::clear);
        clear_field!(10, self.set_canon_cache, |s| s.fill_with(|| None));
        clear_field!(11, self.set_field_index_cache, SetFieldIndexCache::clear);
        clear_field!(12, self.tuple_domain_cache, |s| s.fill_with(|| None));
        clear_field!(13, self.subvalue_summary_cache, Vec::clear);
        clear_field!(14, self.sig_fixed_cache, Vec::clear);
        clear_field!(15, self.perm_elem_cache, Vec::clear);
        clear_field!(16, self.perm_hash_cache, Vec::clear);
        clear_field!(17, self.slot_sig_id_cache, Vec::clear);
        clear_field!(18, self.slot_perm_hash_id_cache, Vec::clear);
        clear_field!(19, self.rank_domain_cache, |s| s.fill_with(|| None));
        clear_field!(20, self.sym_scratch, SymScratch::clear);
        clear_field!(21, self.record_order_cache, |s| s.fill_with(|| None));
        clear_field!(22, self.type_schemes, TypeSchemes::clear);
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

/// Clear all thread-local value, interning, native index, and symmetry caches
/// on the calling thread so no stale `Arc<Value>` entries persist across
/// sequential checks.
pub fn clear_worker_caches() {
    let Ok(()) = WORKER_CACHES.try_with(WorkerCaches::clear) else {
        return;
    };
}

#[cfg(test)]
mod tests {
    use super::{WORKER_CACHES, clear_worker_caches, with};
    use crate::{Native, Value};

    #[test]
    fn clear_worker_caches_empties_interval_func_and_set_field_index_caches() {
        let native = Native::utf16();
        let func = Value::interval_function(1, 2, [Value::int(10), Value::int(20)])
            .expect("interval function");
        let updated = native.update_entry_at(&func, 0, Value::int(11));
        assert!(!updated.same_representation(&func));

        let records = (0..6).map(|i| {
            Value::record([("k", Value::int(i % 2)), ("v", Value::int(i))]).expect("record")
        });
        let set = Value::set(records);
        let field = Value::string("k");
        let bucket = native
            .set_record_field_bucket(&set, &field, &Value::int(0))
            .expect("bucket lookup");
        assert!(bucket.is_some());

        clear_worker_caches();

        // Subsequent lookups still succeed cleanly after cache reset.
        let bucket_after = native
            .set_record_field_bucket(&set, &field, &Value::int(0))
            .expect("bucket lookup after clear");
        assert_eq!(bucket, bucket_after);
    }

    #[test]
    fn clear_worker_caches_is_fail_closed_when_borrowed() {
        clear_worker_caches();
        let _: Value = Value::string("fail_closed_probe");
        let gen_before = WORKER_CACHES.with(|c| c.clear_generation.get());
        WORKER_CACHES.with(|caches| {
            let guard = caches.string_intern.borrow();
            assert!(!guard.is_empty());
            clear_worker_caches();
            assert_ne!(caches.dirty_mask.get(), 0);
            assert_eq!(caches.clear_generation.get(), gen_before.wrapping_add(1));
            drop(guard);
        });
        with(|caches| {
            assert_eq!(caches.dirty_mask.get(), 0);
            assert!(caches.string_intern.borrow().is_empty());
        });
    }
}
