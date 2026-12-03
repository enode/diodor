use std::hash::{Hash as _, Hasher};
use std::ops::ControlFlow;

use super::next_fast::FastNextRunState;
use super::{Action, ExactKey, OnlineEdgelessState, State};

struct SeededHiHasher(u64);

impl SeededHiHasher {
    const fn new() -> Self {
        Self(0x243f_6a88_85a3_08d3)
    }

    #[inline]
    const fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(13) ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
}

impl Hasher for SeededHiHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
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
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }
}

#[inline]
pub(crate) const fn mix_raw_hash_hi(raw: u64) -> u64 {
    let mut x = raw.rotate_left(29) ^ 0x243f_6a88_85a3_08d3;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
pub(crate) fn mix_slot_hash_hi(slot: usize, h: u64) -> u64 {
    let s = u64::try_from(slot).unwrap_or(0).wrapping_add(0x9e37);
    let mut x = h ^ s.wrapping_mul(0x94d0_49bb_1331_11eb);
    x = (x ^ (x >> 31)).wrapping_mul(0xd6e8_feb8_6659_fd93);
    x ^ (x >> 29)
}

#[inline]
pub(super) fn hash_compact_slots_128(slots: &[Option<diodor_values::Value>]) -> u128 {
    let mut lo = 0_u64;
    let mut hi = 0_u64;
    for (slot, value) in slots.iter().enumerate() {
        if let Some(value) = value {
            let raw = diodor_values::fast_hash_value(value);
            lo = lo.wrapping_add(mix_slot_hash(slot, raw));
            hi = hi.wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
        }
    }
    (u128::from(hi) << 64) | u128::from(lo)
}

#[inline]
pub(super) fn hash_ordered_slots_128(env_slots: &[usize], values: &[diodor_values::Value]) -> u128 {
    let mut lo = 0_u64;
    let mut hi = 0_u64;
    for (&slot, value) in env_slots.iter().zip(values.iter()) {
        let raw = diodor_values::fast_hash_value(value);
        lo = lo.wrapping_add(mix_slot_hash(slot, raw));
        hi = hi.wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
    }
    (u128::from(hi) << 64) | u128::from(lo)
}

pub(super) fn hash_key_dual128(key: &ExactKey) -> u128 {
    let mut lo = diodor_values::FastHasher::default();
    key.hash(&mut lo);
    let mut hi = SeededHiHasher::new();
    match key {
        ExactKey::Frame { frame, .. } => {
            0_u8.hash(&mut hi);
            if let Some(slots) = frame.compact_slots() {
                for value in slots.iter().flatten() {
                    diodor_values::hash_value(value, &mut hi);
                }
            }
        }
        ExactKey::ViewValue { value, .. } => {
            2_u8.hash(&mut hi);
            diodor_values::hash_value(value, &mut hi);
        }
        ExactKey::Reduced { key: state_key, .. } => {
            1_u8.hash(&mut hi);
            state_key.hash(&mut hi);
        }
    }
    (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
}

#[inline]
pub(crate) fn mix_slot_hash(slot: usize, h: u64) -> u64 {
    let s = u64::try_from(slot).unwrap_or(0).wrapping_add(1);
    let mut x = h ^ s.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

#[inline]
pub(super) fn hash_compact_slots(slots: &[Option<diodor_values::Value>]) -> u64 {
    let mut acc = 0_u64;
    for (slot, value) in slots.iter().enumerate() {
        if let Some(value) = value {
            acc = acc.wrapping_add(mix_slot_hash(slot, diodor_values::fast_hash_value(value)));
        }
    }
    acc
}

pub(super) const INLINE_SLOT_HASH_CAP: usize = 32;

pub(super) struct ParentHashCache {
    pub(super) parent_hash: u64,
    pub(super) slot_hashes: [u64; INLINE_SLOT_HASH_CAP],
    pub(super) cached_len: usize,
}

pub(super) const UPDATE_HASH_CAP: usize = 16;

impl ParentHashCache {
    #[inline]
    pub(super) fn from_slots(slots: &[Option<diodor_values::Value>]) -> Self {
        let mut acc = 0_u64;
        let mut slot_hashes = [0_u64; INLINE_SLOT_HASH_CAP];
        let cached_len = slots.len().min(INLINE_SLOT_HASH_CAP);
        for (slot, value) in slots.iter().enumerate() {
            if let Some(value) = value {
                let mixed = mix_slot_hash(slot, diodor_values::fast_hash_value(value));
                if slot < INLINE_SLOT_HASH_CAP {
                    slot_hashes[slot] = mixed;
                }
                acc = acc.wrapping_add(mixed);
            }
        }
        Self {
            parent_hash: acc,
            slot_hashes,
            cached_len,
        }
    }

    #[inline]
    pub(super) fn delta_hash_with_dirty(
        &self,
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        dirty_hashes: &mut [u64; UPDATE_HASH_CAP],
    ) -> (u64, u64) {
        delta_hash_from_slice(
            self.parent_hash,
            &self.slot_hashes[..self.cached_len],
            parent_slots,
            updates,
            dirty_hashes,
        )
    }

    #[inline]
    pub(super) fn excluded_hash(
        &self,
        parent_slots: &[Option<diodor_values::Value>],
        excluded_slots: &[usize],
    ) -> u64 {
        excluded_hash_from_slice(
            self.parent_hash,
            &self.slot_hashes[..self.cached_len],
            parent_slots,
            excluded_slots,
        )
    }
}

#[inline]
pub(super) fn delta_hash_from_slice(
    parent_hash: u64,
    slot_hashes: &[u64],
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    dirty_hashes: &mut [u64; UPDATE_HASH_CAP],
) -> (u64, u64) {
    let mut hash = parent_hash;
    let small_frame = parent_slots.len() < 64;
    let mut dirty_mask = if small_frame { 0_u64 } else { u64::MAX };
    for (i, (slot, new_val)) in updates.iter().enumerate() {
        if small_frame {
            dirty_mask |= 1_u64 << *slot;
        }
        let new_raw = diodor_values::fast_hash_value(new_val);
        if i < UPDATE_HASH_CAP {
            dirty_hashes[i] = new_raw;
        }
        if new_val.is_arc_backed()
            && parent_slots[*slot]
                .as_ref()
                .is_some_and(|p| p.ptr_eq(new_val))
        {
            continue;
        }
        let old_mixed = if let Some(&cached) = slot_hashes.get(*slot) {
            cached
        } else if let Some(old_val) = parent_slots[*slot].as_ref() {
            mix_slot_hash(*slot, diodor_values::fast_hash_value(old_val))
        } else {
            0
        };
        hash = hash
            .wrapping_sub(old_mixed)
            .wrapping_add(mix_slot_hash(*slot, new_raw));
    }
    (hash, dirty_mask)
}

#[inline]
pub(super) fn excluded_hash_from_slice(
    parent_hash: u64,
    slot_hashes: &[u64],
    parent_slots: &[Option<diodor_values::Value>],
    excluded_slots: &[usize],
) -> u64 {
    let mut hash = parent_hash;
    for &slot in excluded_slots {
        let old_mixed = if let Some(&cached) = slot_hashes.get(slot) {
            cached
        } else if let Some(old_val) = parent_slots[slot].as_ref() {
            mix_slot_hash(slot, diodor_values::fast_hash_value(old_val))
        } else {
            0
        };
        hash = hash.wrapping_sub(old_mixed);
    }
    hash
}

const FAMILY_PRIOR_CACHE_SIZE: usize = 4096;
const FAMILY_PRIOR_CACHE_MASK: usize = FAMILY_PRIOR_CACHE_SIZE - 1;

pub(super) struct ActivePriorGroup {
    pub(super) group_id: u64,
    pub(super) count: usize,
    pub(super) all_known_prior: bool,
    pub(super) fair_cleared: bool,
}

pub(super) const FAMILY_PRIOR_U8_CAP: usize = 64;
const FAMILY_PRIOR_INLINE_U8_CAP: usize = 16;

enum FamilyPriorKey {
    U8Inline {
        packer_id: u64,
        len: u8,
        bytes: [u8; FAMILY_PRIOR_INLINE_U8_CAP],
    },
    U8Box {
        packer_id: u64,
        bytes: Box<[u8]>,
    },
    Values(Box<[diodor_values::Value]>),
}

pub(crate) struct FamilyPriorEntry {
    search_epoch: u64,
    group_id: u64,
    key_hash: u64,
    key: FamilyPriorKey,
    count: usize,
    fair_cleared: bool,
}

fn lookup_family_prior_cache(
    (search_epoch, group_id, key_hash, idx): (u64, u64, u64, usize),
    parent_slots: &[Option<diodor_values::Value>],
    key_slots: &[usize],
    packed_row: Option<(u64, &[u8])>,
) -> Option<(usize, bool)> {
    if key_slots.is_empty() {
        return None;
    }
    crate::worker_caches::with(|caches| {
        let table = caches.family_prior_cache.borrow();
        let entry = table.get(idx)?.as_ref()?;
        if entry.search_epoch != search_epoch
            || entry.group_id != group_id
            || entry.key_hash != key_hash
        {
            return None;
        }
        match &entry.key {
            FamilyPriorKey::U8Inline {
                packer_id,
                len,
                bytes,
            } => {
                let (pid, row) = packed_row?;
                if *packer_id != pid || usize::from(*len) != key_slots.len() {
                    return None;
                }
                for (&expected, &slot) in bytes.iter().zip(key_slots.iter()) {
                    if *row.get(slot)? != expected {
                        return None;
                    }
                }
            }
            FamilyPriorKey::U8Box { packer_id, bytes } => {
                let (pid, row) = packed_row?;
                if *packer_id != pid || bytes.len() != key_slots.len() {
                    return None;
                }
                for (&expected, &slot) in bytes.iter().zip(key_slots.iter()) {
                    if *row.get(slot)? != expected {
                        return None;
                    }
                }
            }
            FamilyPriorKey::Values(keys) => {
                if keys.len() != key_slots.len() {
                    return None;
                }
                for (cached, &slot) in keys.iter().zip(key_slots.iter()) {
                    let cur = parent_slots.get(slot)?.as_ref()?;
                    if !cached.same_representation(cur) {
                        return None;
                    }
                }
            }
        }
        Some((entry.count, entry.fair_cleared))
    })
}

#[inline]
fn compute_excluded_hash(
    parent_slots: &[Option<diodor_values::Value>],
    excluded_slots: &[usize],
    run: &mut FastNextRunState,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> u64 {
    if let Some((parent_hash, cached)) = sink.parent_slot_hashes()
        && cached.len() == parent_slots.len()
    {
        excluded_hash_from_slice(parent_hash, cached, parent_slots, excluded_slots)
    } else {
        let cache = run
            .parent_cache
            .get_or_insert_with(|| Box::new(ParentHashCache::from_slots(parent_slots)));
        cache.excluded_hash(parent_slots, excluded_slots)
    }
}

fn build_family_prior_key(
    parent_slots: &[Option<diodor_values::Value>],
    key_slots: &[usize],
    packed_row: Option<(u64, &[u8])>,
) -> Option<FamilyPriorKey> {
    if let Some((packer_id, row)) = packed_row
        && key_slots.iter().all(|&s| s < row.len())
    {
        if key_slots.len() <= FAMILY_PRIOR_INLINE_U8_CAP
            && let Ok(len) = u8::try_from(key_slots.len())
        {
            let mut bytes = [0_u8; FAMILY_PRIOR_INLINE_U8_CAP];
            for (dst, &slot) in bytes.iter_mut().zip(key_slots.iter()) {
                *dst = row[slot];
            }
            return Some(FamilyPriorKey::U8Inline {
                packer_id,
                len,
                bytes,
            });
        }
        let bytes = key_slots.iter().map(|&slot| row[slot]).collect();
        return Some(FamilyPriorKey::U8Box { packer_id, bytes });
    }
    let mut keys = Vec::with_capacity(key_slots.len());
    for &slot in key_slots {
        keys.push(parent_slots.get(slot)?.as_ref()?.clone());
    }
    Some(FamilyPriorKey::Values(keys.into_boxed_slice()))
}

pub(super) fn handle_group_begin(
    (search_epoch, group_id, min_ordinal, max_ordinal): (u64, u64, usize, usize),
    (needs_prior_action, online): (bool, Option<&OnlineEdgelessState>),
    (parent_slots, key_slots, excluded_slots): (
        &[Option<diodor_values::Value>],
        &[usize],
        &[usize],
    ),
    packed_row: Option<(u64, &[u8])>,
    run: &mut FastNextRunState,
    skip: &mut bool,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if needs_prior_action
        || search_epoch == 0
        || online.is_some_and(|o| {
            (min_ordinal..max_ordinal).contains(&o.fair_action_ordinal)
                && excluded_slots.contains(&o.p_slot)
        })
    {
        return ControlFlow::Continue(());
    }
    let excluded = compute_excluded_hash(parent_slots, excluded_slots, run, sink);
    let key_hash = excluded ^ group_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask_u64 = u64::try_from(FAMILY_PRIOR_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((key_hash ^ (key_hash >> 32)) & mask_u64).unwrap_or(0);
    if let Some((count, entry_fair_cleared)) = lookup_family_prior_cache(
        (search_epoch, group_id, key_hash, idx),
        parent_slots,
        key_slots,
        packed_row,
    ) {
        if entry_fair_cleared {
            run.fair_cleared = true;
        }
        *skip = true;
        return sink.emit(diodor_search::FastNextEvent::KnownPriorCountBatch(count));
    }
    run.active_group = Some(ActivePriorGroup {
        group_id,
        count: 0,
        all_known_prior: true,
        fair_cleared: false,
    });
    ControlFlow::Continue(())
}

pub(super) fn handle_group_end(
    (search_epoch, group_id): (u64, u64),
    (parent_slots, key_slots, excluded_slots): (
        &[Option<diodor_values::Value>],
        &[usize],
        &[usize],
    ),
    packed_row: Option<(u64, &[u8])>,
    run: &mut FastNextRunState,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) {
    let Some(group) = run.active_group.take() else {
        return;
    };
    if !group.all_known_prior
        || group.count == 0
        || group.group_id != group_id
        || key_slots.is_empty()
    {
        return;
    }
    let excluded = compute_excluded_hash(parent_slots, excluded_slots, run, sink);
    let key_hash = excluded ^ group_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let Some(key) = build_family_prior_key(parent_slots, key_slots, packed_row) else {
        return;
    };
    let mask_u64 = u64::try_from(FAMILY_PRIOR_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((key_hash ^ (key_hash >> 32)) & mask_u64).unwrap_or(0);
    let entry = FamilyPriorEntry {
        search_epoch,
        group_id,
        key_hash,
        key,
        count: group.count,
        fair_cleared: group.fair_cleared,
    };
    crate::worker_caches::with(|caches| {
        let mut table = caches.family_prior_cache.borrow_mut();
        if table.is_empty() {
            table.resize_with(FAMILY_PRIOR_CACHE_SIZE, || None);
        }
        table[idx] = Some(entry);
    });
}
