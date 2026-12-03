use super::super::caches::mix_slot_hash;
use super::super::{Action, ExactKey, State};

const VIEW_ELEM_CACHE_SIZE: usize = 8192;
const VIEW_ELEM_CACHE_MASK: usize = VIEW_ELEM_CACHE_SIZE - 1;
const REDUCED_KEY_CACHE_MIN_SETS: usize = 1024;
const REDUCED_KEY_CACHE_MAX_SETS: usize = 32768;

pub(crate) struct ViewElemCacheEntry {
    cache_id: u64,
    key_hash: u64,
    inputs: Box<[diodor_values::Value]>,
    output: diodor_values::Value,
}

pub(super) const PACKED_PRIOR_ROW_CAP: usize = 32;
pub(crate) const PRIOR_ROW_CACHE_MIN_SETS: usize = 1024;
const PRIOR_ROW_CACHE_MAX_SETS: usize = 32768;
pub(crate) const PRIOR_ROW_L2_MAX_SETS: usize = 32768;
pub(crate) const SYMMETRY_FP128_L2_MAX_SETS: usize = 65536;
pub(super) const L2_PENDING_CAP: usize = 16384;

#[derive(Clone, Copy)]
pub(crate) struct PriorRowEntry {
    pub(crate) raw_hash: u64,
    pub(crate) len: u8,
    pub(crate) row: [u16; PACKED_PRIOR_ROW_CAP],
}

impl Default for PriorRowEntry {
    fn default() -> Self {
        Self {
            raw_hash: 0,
            len: 0,
            row: [0; PACKED_PRIOR_ROW_CAP],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PriorRowSet(pub(crate) [PriorRowEntry; 2]);

#[derive(Default)]
pub(crate) struct PriorRowCache {
    pub(super) search_epoch: u64,
    packer_id: u64,
    stores: usize,
    pub(super) sets: Vec<PriorRowSet>,
}

impl PriorRowCache {
    pub(crate) const fn new() -> Self {
        Self {
            search_epoch: 0,
            packer_id: 0,
            stores: 0,
            sets: Vec::new(),
        }
    }
}

pub(crate) fn apply_prior_row_entries(
    stores: &mut usize,
    sets: &mut Vec<PriorRowSet>,
    entries: &mut Vec<PriorRowEntry>,
) {
    for entry in entries.drain(..) {
        if sets.len() < PRIOR_ROW_L2_MAX_SETS {
            *stores = stores.saturating_add(1);
            if *stores >= sets.len() * 2 {
                grow_prior_row_cache_to(sets, PRIOR_ROW_L2_MAX_SETS);
            }
        }
        let idx = hash_cache_idx(entry.raw_hash, sets.len() - 1);
        let n = usize::from(entry.len);
        let pair = &mut sets[idx].0;
        if pair[0].len == entry.len
            && pair[0].raw_hash == entry.raw_hash
            && pair[0].row[..n] == entry.row[..n]
        {
            continue;
        }
        pair[1] = pair[0];
        pair[0] = entry;
    }
}

pub(crate) struct ReducedKeyCacheEntry {
    search_epoch: u64,
    raw_hash: u64,
    known_prior: bool,
    state: State,
    key: Option<ExactKey>,
}

pub(crate) struct ReducedKeyCacheSet([Option<ReducedKeyCacheEntry>; 2]);

pub(super) fn overlay_matches_slots(
    cached_slots: &[Option<diodor_values::Value>],
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
) -> bool {
    if cached_slots.len() != parent_slots.len() {
        return false;
    }
    for &(slot, ref val) in updates {
        let Some(cached) = cached_slots.get(slot).and_then(Option::as_ref) else {
            return false;
        };
        if !(cached.ptr_eq(val) || cached.same_representation(val)) {
            return false;
        }
    }
    for (slot, cached) in cached_slots.iter().enumerate() {
        if slot < 64 && (updated_mask & (1_u64 << slot)) != 0 {
            continue;
        }
        match (cached.as_ref(), parent_slots[slot].as_ref()) {
            (Some(x), Some(y)) if x.ptr_eq(y) || x.same_representation(y) => {}
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

pub(super) enum CachedExactHit {
    Prior,
    Unseen(State, ExactKey),
}

pub(super) fn try_pack_child_row_u16(
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
    updates: &[(usize, diodor_values::Value)],
    out_row: &mut [u16; PACKED_PRIOR_ROW_CAP],
    pack_ptr_cache: &mut Vec<Option<crate::packed::PackPtrEntry>>,
) -> Option<(u64, u8)> {
    let (packer_any, parent_id, _, _) = sink.packed_parent_hashes()?;
    let packer = packer_any.downcast_ref::<crate::packed::FramePacker>()?;
    let mut row_u32 = [0_u32; PACKED_PRIOR_ROW_CAP];
    let len =
        packer.try_pack_updates_u32_stack(parent_id, updates, &mut row_u32, pack_ptr_cache)?;
    for (dst, &src) in out_row[..len].iter_mut().zip(&row_u32[..len]) {
        *dst = u16::try_from(src).ok()?;
    }
    let len_u8 = u8::try_from(len).ok()?;
    Some((packer.id(), len_u8))
}

#[inline]
pub(super) fn hash_cache_idx(raw_hash: u64, mask: usize) -> usize {
    let mask_u64 = u64::try_from(mask).unwrap_or(0);
    usize::try_from((raw_hash ^ (raw_hash >> 32)) & mask_u64).unwrap_or(0)
}

#[cold]
fn grow_prior_row_cache_to(sets: &mut Vec<PriorRowSet>, max_sets: usize) {
    let new_len = (sets.len() * 4).min(max_sets);
    let mask = new_len - 1;
    let mut next = Vec::new();
    next.resize_with(new_len, PriorRowSet::default);
    for set in sets.iter() {
        for &entry in set.0.iter().rev() {
            if entry.len != 0 {
                let idx = hash_cache_idx(entry.raw_hash, mask);
                let pair = &mut next[idx].0;
                pair[1] = pair[0];
                pair[0] = entry;
            }
        }
    }
    *sets = next;
}

#[cold]
fn grow_prior_row_cache(sets: &mut Vec<PriorRowSet>) {
    grow_prior_row_cache_to(sets, PRIOR_ROW_CACHE_MAX_SETS);
}

#[cold]
fn grow_reduced_key_cache(table: &mut Vec<ReducedKeyCacheSet>) {
    let new_len = (table.len() * 4).min(REDUCED_KEY_CACHE_MAX_SETS);
    let mask = new_len - 1;
    let mut next = Vec::new();
    next.resize_with(new_len, || ReducedKeyCacheSet([None, None]));
    for set in table.drain(..) {
        let [first, second] = set.0;
        for entry in [second, first].into_iter().flatten() {
            let idx = hash_cache_idx(entry.raw_hash, mask);
            let pair = &mut next[idx].0;
            pair[1] = pair[0].take();
            pair[0] = Some(entry);
        }
    }
    *table = next;
}

fn prior_row_set_has_hash(set: &PriorRowSet, raw_hash: u64) -> bool {
    set.0
        .iter()
        .any(|entry| entry.len != 0 && entry.raw_hash == raw_hash)
}

fn prior_row_set_matches(set: &PriorRowSet, raw_hash: u64, len: u8, buf: &[u16]) -> bool {
    let n = usize::from(len);
    set.0
        .iter()
        .any(|entry| entry.len == len && entry.raw_hash == raw_hash && entry.row[..n] == buf[..n])
}

#[inline]
fn prior_sets_have_hash(sets: &[PriorRowSet], raw_hash: u64) -> bool {
    !sets.is_empty()
        && prior_row_set_has_hash(&sets[hash_cache_idx(raw_hash, sets.len() - 1)], raw_hash)
}

#[inline]
fn prior_sets_match(sets: &[PriorRowSet], raw_hash: u64, len: u8, buf: &[u16]) -> bool {
    !sets.is_empty()
        && prior_row_set_matches(
            &sets[hash_cache_idx(raw_hash, sets.len() - 1)],
            raw_hash,
            len,
            buf,
        )
}

pub(super) fn probe_exact_prior_row_cache(
    search_epoch: u64,
    raw_hash: u64,
    updates: &[(usize, diodor_values::Value)],
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> bool {
    let (l1_hit_hash, l2_hit_hash) = crate::worker_caches::with(|caches| {
        let cache = caches.exact_prior_row_cache.borrow();
        let l1 = cache.search_epoch == search_epoch && prior_sets_have_hash(&cache.sets, raw_hash);
        let l2 = !l1
            && caches
                .worker_prior_row_l2
                .borrow()
                .snapshot
                .as_ref()
                .is_some_and(|s| {
                    s.search_epoch == search_epoch && prior_sets_have_hash(&s.sets, raw_hash)
                });
        (l1, l2)
    });
    if !l1_hit_hash && !l2_hit_hash {
        return false;
    }
    let mut buf = [0_u16; PACKED_PRIOR_ROW_CAP];
    crate::worker_caches::with(|caches| {
        let Some((pid, len)) = try_pack_child_row_u16(
            sink,
            updates,
            &mut buf,
            &mut caches.pack_ptr_cache.borrow_mut(),
        ) else {
            return false;
        };
        if l1_hit_hash {
            let cache = caches.exact_prior_row_cache.borrow();
            if cache.search_epoch == search_epoch
                && cache.packer_id == pid
                && prior_sets_match(&cache.sets, raw_hash, len, &buf)
            {
                return true;
            }
        }
        caches
            .worker_prior_row_l2
            .borrow()
            .snapshot
            .as_ref()
            .is_some_and(|s| {
                s.search_epoch == search_epoch
                    && s.packer_id == pid
                    && prior_sets_match(&s.sets, raw_hash, len, &buf)
            })
    })
}

pub(super) fn store_exact_prior_row_cache(
    search_epoch: u64,
    raw_hash: u64,
    updates: &[(usize, diodor_values::Value)],
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) {
    let mut row = [0_u16; PACKED_PRIOR_ROW_CAP];
    crate::worker_caches::with(|caches| {
        let Some((packer_id, len)) = try_pack_child_row_u16(
            sink,
            updates,
            &mut row,
            &mut caches.pack_ptr_cache.borrow_mut(),
        ) else {
            return;
        };
        let entry = PriorRowEntry { raw_hash, len, row };
        let mut cache = caches.exact_prior_row_cache.borrow_mut();
        if cache.search_epoch != search_epoch
            || cache.packer_id != packer_id
            || cache.sets.is_empty()
        {
            cache.search_epoch = search_epoch;
            cache.packer_id = packer_id;
            cache.stores = 0;
            cache.sets.clear();
            cache
                .sets
                .resize_with(PRIOR_ROW_CACHE_MIN_SETS, PriorRowSet::default);
        }
        let idx = hash_cache_idx(raw_hash, cache.sets.len() - 1);
        let n = usize::from(len);
        let already_mru = cache.sets[idx].0[0].len == len
            && cache.sets[idx].0[0].raw_hash == raw_hash
            && cache.sets[idx].0[0].row[..n] == row[..n];
        if !already_mru {
            if cache.sets.len() < PRIOR_ROW_CACHE_MAX_SETS {
                cache.stores = cache.stores.saturating_add(1);
                if cache.stores >= cache.sets.len() * 2 {
                    grow_prior_row_cache(&mut cache.sets);
                }
            }
            let idx = hash_cache_idx(raw_hash, cache.sets.len() - 1);
            let pair = &mut cache.sets[idx].0;
            pair[1] = pair[0];
            pair[0] = entry;
        }
        drop(cache);
        let mut w = caches.worker_prior_row_l2.borrow_mut();
        if w.in_parallel_layer {
            if w.pending_epoch != search_epoch || w.pending_packer_id != packer_id {
                w.pending_epoch = search_epoch;
                w.pending_packer_id = packer_id;
                w.pending.clear();
            }
            if w.pending.len() < L2_PENDING_CAP {
                w.pending.push(entry);
            }
        }
    });
}

pub(super) fn probe_reduced_key_cache_overlay(
    search_epoch: u64,
    raw_hash: u64,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
    mut probe_key: impl FnMut(&ExactKey) -> bool,
) -> Option<CachedExactHit> {
    crate::worker_caches::with(|caches| {
        let mut table = caches.reduced_key_cache.borrow_mut();
        if table.is_empty() {
            return None;
        }
        let idx = hash_cache_idx(raw_hash, table.len() - 1);
        let set = table.get_mut(idx)?;
        for entry in set.0.iter_mut().flatten() {
            if entry.search_epoch != search_epoch || entry.raw_hash != raw_hash {
                continue;
            }
            let Some(cached_slots) = entry.state.compact_slots() else {
                continue;
            };
            if !overlay_matches_slots(cached_slots, parent_slots, updates, updated_mask) {
                continue;
            }
            if entry.known_prior {
                return Some(CachedExactHit::Prior);
            }
            let Some(key) = entry.key.as_ref() else {
                continue;
            };
            if probe_key(key) {
                entry.known_prior = true;
                entry.key = None;
                return Some(CachedExactHit::Prior);
            }
            return Some(CachedExactHit::Unseen(entry.state.clone(), key.clone()));
        }
        None
    })
}

pub(in crate::provider) fn lookup_reduced_key_cache(
    search_epoch: u64,
    raw_hash: u64,
    slots: &[Option<diodor_values::Value>],
) -> Option<ExactKey> {
    crate::worker_caches::with(|caches| {
        let table = caches.reduced_key_cache.borrow();
        if table.is_empty() {
            return None;
        }
        let idx = hash_cache_idx(raw_hash, table.len() - 1);
        let set = table.get(idx)?;
        for entry in set.0.iter().flatten() {
            if entry.search_epoch != search_epoch || entry.raw_hash != raw_hash {
                continue;
            }
            let Some(cached_slots) = entry.state.compact_slots() else {
                continue;
            };
            if cached_slots.len() != slots.len() {
                continue;
            }
            let all_match = cached_slots
                .iter()
                .zip(slots.iter())
                .all(|(a, b)| match (a, b) {
                    (Some(x), Some(y)) => x.ptr_eq(y) || x.same_representation(y),
                    (None, None) => true,
                    _ => false,
                });
            if all_match {
                return entry.key.clone();
            }
        }
        None
    })
}

pub(in crate::provider) fn store_reduced_key_cache(
    search_epoch: u64,
    raw_hash: u64,
    state: &State,
    key: &ExactKey,
) {
    store_reduced_key_cache_inner(search_epoch, raw_hash, false, state, key);
}

pub(super) fn store_reduced_key_cache_known_prior(search_epoch: u64, raw_hash: u64, state: &State) {
    let entry = ReducedKeyCacheEntry {
        search_epoch,
        raw_hash,
        known_prior: true,
        state: state.clone(),
        key: None,
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.reduced_key_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(REDUCED_KEY_CACHE_MIN_SETS, || {
                ReducedKeyCacheSet([None, None])
            });
            caches.reduced_key_cache_stores.set(1);
        } else if table.len() < REDUCED_KEY_CACHE_MAX_SETS {
            let stores = caches.reduced_key_cache_stores.get().saturating_add(1);
            caches.reduced_key_cache_stores.set(stores);
            if stores >= table.len() * 2 {
                grow_reduced_key_cache(&mut table);
            }
        }
        let idx = hash_cache_idx(raw_hash, table.len() - 1);
        let pair = &mut table[idx].0;
        pair[1] = pair[0].take();
        pair[0] = Some(entry);
    });
}

pub(super) fn store_reduced_key_cache_inner(
    search_epoch: u64,
    raw_hash: u64,
    known_prior: bool,
    state: &State,
    key: &ExactKey,
) {
    let entry = ReducedKeyCacheEntry {
        search_epoch,
        raw_hash,
        known_prior,
        state: state.clone(),
        key: Some(key.clone()),
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.reduced_key_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(REDUCED_KEY_CACHE_MIN_SETS, || {
                ReducedKeyCacheSet([None, None])
            });
            caches.reduced_key_cache_stores.set(1);
        } else if table.len() < REDUCED_KEY_CACHE_MAX_SETS {
            let stores = caches.reduced_key_cache_stores.get().saturating_add(1);
            caches.reduced_key_cache_stores.set(stores);
            if stores >= table.len() * 2 {
                grow_reduced_key_cache(&mut table);
            }
        }
        let idx = hash_cache_idx(raw_hash, table.len() - 1);
        let pair = &mut table[idx].0;
        pair[1] = pair[0].take();
        pair[0] = Some(entry);
    });
}

pub(in crate::provider) fn hash_view_elem_inputs(
    cache_id: u64,
    read_slots: &[usize],
    projected_slots: &[Option<diodor_values::Value>],
) -> Option<u64> {
    let mut hash = cache_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for (i, &slot) in read_slots.iter().enumerate() {
        let val = projected_slots.get(slot)?.as_ref()?;
        hash ^= mix_slot_hash(i, diodor_values::fast_hash_value(val));
    }
    Some(hash)
}

pub(in crate::provider) fn lookup_view_elem_cache(
    cache_id: u64,
    key_hash: u64,
    read_slots: &[usize],
    projected_slots: &[Option<diodor_values::Value>],
) -> Option<diodor_values::Value> {
    let mask_u64 = u64::try_from(VIEW_ELEM_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((key_hash ^ (key_hash >> 32)) & mask_u64).unwrap_or(0);
    crate::worker_caches::with(|caches| {
        let table = caches.view_elem_cache.borrow();
        let entry = table.get(idx)?.as_ref()?;
        if entry.cache_id != cache_id
            || entry.key_hash != key_hash
            || entry.inputs.len() != read_slots.len()
        {
            return None;
        }
        for (cached, &slot) in entry.inputs.iter().zip(read_slots.iter()) {
            let cur = projected_slots.get(slot)?.as_ref()?;
            if !cached.same_representation(cur) {
                return None;
            }
        }
        Some(entry.output.clone())
    })
}

pub(in crate::provider) fn store_view_elem_cache(
    cache_id: u64,
    key_hash: u64,
    read_slots: &[usize],
    projected_slots: &[Option<diodor_values::Value>],
    output: &diodor_values::Value,
) {
    let mut inputs = Vec::with_capacity(read_slots.len());
    for &slot in read_slots {
        let Some(val) = projected_slots.get(slot).and_then(Option::as_ref) else {
            return;
        };
        inputs.push(val.clone());
    }
    let mask_u64 = u64::try_from(VIEW_ELEM_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((key_hash ^ (key_hash >> 32)) & mask_u64).unwrap_or(0);
    let entry = ViewElemCacheEntry {
        cache_id,
        key_hash,
        inputs: inputs.into_boxed_slice(),
        output: output.clone(),
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.view_elem_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(VIEW_ELEM_CACHE_SIZE, || None);
        }
        table[idx] = Some(entry);
    });
}
