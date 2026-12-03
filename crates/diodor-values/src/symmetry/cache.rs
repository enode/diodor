use std::sync::atomic::AtomicU64;

use crate::Value;

use super::group::FastPermCtx;
use super::{SymmetryError, spend, storage_id};

const SUBVALUE_CACHE_SIZE: usize = 4096;
const SUBVALUE_CACHE_MASK: usize = SUBVALUE_CACHE_SIZE - 1;
const SIG_FIXED_CACHE_SIZE: usize = 4096;
const SIG_FIXED_CACHE_MASK: usize = SIG_FIXED_CACHE_SIZE - 1;
const PERM_ELEM_CACHE_SIZE: usize = 16_384;
const PERM_ELEM_CACHE_MASK: usize = PERM_ELEM_CACHE_SIZE - 1;
const PERM_HASH_CACHE_SIZE: usize = 8192;
const PERM_HASH_CACHE_MASK: usize = PERM_HASH_CACHE_SIZE - 1;
const SLOT_SIG_ID_CACHE_SIZE: usize = 1024;
const SLOT_SIG_ID_CACHE_MASK: usize = SLOT_SIG_ID_CACHE_SIZE - 1;
pub(super) const SLOT_SIG_ID_MAX_MOVED: usize = 8;
const SLOT_PERM_HASH_ID_CACHE_SIZE: usize = 4096;
const SLOT_PERM_HASH_ID_CACHE_MASK: usize = SLOT_PERM_HASH_ID_CACHE_SIZE - 1;
pub(crate) const RANK_DOMAIN_CACHE_SIZE: usize = 8;
pub(super) const RANK_DOMAIN_MAX_MOVED: usize = 16;

pub(super) static NEXT_SYMMETRY_GROUP_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug)]
pub(super) struct SubvalueSummary {
    pub(super) moved_mask: u64,
    pub(super) max_depth: u16,
    pub(super) work_cost: u32,
    pub(super) self_compare_safe: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ChildSummary {
    pub(super) moved_mask: u64,
    pub(super) max_depth: u16,
    pub(super) self_compare_safe: bool,
}

impl ChildSummary {
    pub(super) const EMPTY: Self = Self {
        moved_mask: 0,
        max_depth: 0,
        self_compare_safe: true,
    };

    pub(super) fn merge(&mut self, summary: SubvalueSummary) {
        self.moved_mask |= summary.moved_mask;
        self.max_depth = self.max_depth.max(summary.max_depth);
        self.self_compare_safe &= summary.self_compare_safe;
    }
}

pub(crate) struct SubvalueCacheEntry {
    group_id: u64,
    value: Value,
    summary: SubvalueSummary,
}

pub(crate) struct SigFixedCacheEntry {
    group_id: u64,
    value: Value,
}

pub(crate) struct PermElemCacheEntry {
    group_id: u64,
    perm_idx: usize,
    source: Value,
    result: Option<Value>,
    summary: SubvalueSummary,
}

pub(crate) struct PermHashCacheEntry {
    group_id: u64,
    perm_idx: usize,
    source: Value,
    raw_hash: u64,
    summary: SubvalueSummary,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SlotSigIdEntry {
    group_id: u64,
    packer_id: u64,
    slot: u16,
    packed_id: u32,
    sig: [u64; SLOT_SIG_ID_MAX_MOVED],
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SlotPermHashIdEntry {
    group_id: u64,
    packer_id: u64,
    slot_and_perm: u32,
    packed_id: u32,
    work_cost: u32,
    mixed_lo: u64,
    mixed_hi: u64,
}

/// Cached orbit-closed rank-function domain metadata keyed by shared
/// `Arc<MapDomain>` identity (retaining the `Arc` so it is ABA-free).
pub(crate) struct RankDomainCacheEntry {
    pub(super) group_id: u64,
    pub(super) domain: std::sync::Arc<crate::MapDomain>,
    pub(super) orbit_closed: bool,
    pub(super) key_moved_mask: u64,
    pub(super) id_to_pos: [u8; RANK_DOMAIN_MAX_MOVED],
    pub(super) key_ids: [u8; RANK_DOMAIN_MAX_MOVED],
}

#[derive(Clone)]
pub(super) enum PruneImage {
    Uncomputed,
    Same,
    Mapped(Value),
}

impl PruneImage {
    pub(super) fn from_applied(applied: Option<Value>) -> Self {
        applied.map_or(Self::Same, Self::Mapped)
    }

    pub(super) const fn as_value<'a>(&'a self, fallback: &'a Value) -> &'a Value {
        match self {
            Self::Mapped(v) => v,
            Self::Uncomputed | Self::Same => fallback,
        }
    }

    pub(super) fn take_mapped(&mut self) -> Option<Value> {
        match std::mem::replace(self, Self::Uncomputed) {
            Self::Mapped(v) => Some(v),
            Self::Uncomputed | Self::Same => None,
        }
    }
}

pub(super) const SLOT_SIG_CACHE_MAX_MOVED: usize = 16;

#[derive(Default)]
struct SlotSigWay {
    value: Option<Value>,
    sig: [u64; SLOT_SIG_CACHE_MAX_MOVED],
}

#[derive(Default)]
pub(super) struct SlotSigCache {
    group_id: u64,
    slots: Vec<[SlotSigWay; 2]>,
}

impl SlotSigCache {
    pub(super) fn clear(&mut self) {
        self.group_id = 0;
        self.slots.clear();
    }

    pub(super) fn prepare(&mut self, group_id: u64, num_slots: usize) {
        if self.group_id != group_id || self.slots.len() != num_slots {
            self.group_id = group_id;
            self.slots.clear();
            self.slots
                .resize_with(num_slots, || [SlotSigWay::default(), SlotSigWay::default()]);
        }
    }

    #[inline]
    pub(super) fn lookup(
        &mut self,
        slot: usize,
        val: &Value,
    ) -> Option<&[u64; SLOT_SIG_CACHE_MAX_MOVED]> {
        let pair = self.slots.get_mut(slot)?;
        if pair[0].value.as_ref().is_some_and(|v| fast_slot_eq(v, val)) {
            return Some(&pair[0].sig);
        }
        if pair[1].value.as_ref().is_some_and(|v| fast_slot_eq(v, val)) {
            pair.swap(0, 1);
            return Some(&pair[0].sig);
        }
        None
    }

    #[inline]
    pub(super) fn store(&mut self, slot: usize, val: &Value, sig: &[u64; 64], num_moved: usize) {
        debug_assert!(
            num_moved <= SLOT_SIG_CACHE_MAX_MOVED,
            "num_moved {num_moved} exceeds SLOT_SIG_CACHE_MAX_MOVED"
        );
        let Some(pair) = self.slots.get_mut(slot) else {
            return;
        };
        let target = if pair[0].value.is_none() {
            &mut pair[0]
        } else {
            &mut pair[1]
        };
        target.value = Some(val.clone());
        target.sig[..num_moved].copy_from_slice(&sig[..num_moved]);
    }
}

#[inline]
fn fast_slot_eq(cached: &Value, current: &Value) -> bool {
    cached.ptr_eq(current) || (!cached.is_compound_arc() && cached.same_representation(current))
}

#[derive(Default)]
pub(crate) struct SymScratch {
    pub(super) slot_order: Vec<usize>,
    pub(super) survivors: Vec<usize>,
    pub(super) next_survivors: Vec<usize>,
    pub(super) best_slots: Vec<Option<Value>>,
    pub(super) slot_locked: Vec<bool>,
    pub(super) slot_masks: Vec<u64>,
    pub(super) prune_images: Vec<PruneImage>,
    pub(super) slot_sig_cache: SlotSigCache,
}

impl SymScratch {
    pub(crate) fn clear(&mut self) {
        self.slot_order.clear();
        self.survivors.clear();
        self.next_survivors.clear();
        self.best_slots.clear();
        self.slot_locked.clear();
        self.slot_masks.clear();
        self.prune_images.clear();
        self.slot_sig_cache.clear();
    }

    pub(super) fn reset_slots(&mut self, n_slots: usize) {
        self.best_slots.clear();
        self.best_slots.resize(n_slots, None);
        self.slot_locked.clear();
        self.slot_locked.resize(n_slots, false);
        self.slot_masks.clear();
        self.slot_masks.resize(n_slots, 0);
    }
}

#[inline]
fn perm_elem_cache_slot(group_id: u64, perm_idx: usize, ptr_addr: usize) -> usize {
    let h = u64::try_from(ptr_addr >> 6)
        .unwrap_or(0)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::try_from(perm_idx)
            .unwrap_or(0)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ group_id.wrapping_mul(0x94d0_49bb_1331_11eb);
    let mask_u64 = u64::try_from(PERM_ELEM_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_perm_elem_cache_in(
    table: &[Option<PermElemCacheEntry>],
    group_id: u64,
    perm_idx: usize,
    ptr_addr: usize,
    value: &Value,
    depth: usize,
) -> Option<(Option<Value>, SubvalueSummary)> {
    let idx = perm_elem_cache_slot(group_id, perm_idx, ptr_addr);
    let entry = table.get(idx)?.as_ref()?;
    (entry.group_id == group_id
        && entry.perm_idx == perm_idx
        && depth > usize::from(entry.summary.max_depth)
        && entry.source.ptr_eq(value))
    .then(|| (entry.result.clone(), entry.summary))
}

#[inline]
pub(super) fn store_perm_elem_cache_in(
    table: &mut Vec<Option<PermElemCacheEntry>>,
    group_id: u64,
    perm_idx: usize,
    ptr_addr: usize,
    value: &Value,
    result: Option<&Value>,
    summary: SubvalueSummary,
) {
    let idx = perm_elem_cache_slot(group_id, perm_idx, ptr_addr);
    if table.is_empty() {
        table.resize_with(PERM_ELEM_CACHE_SIZE, || None);
    }
    table[idx] = Some(PermElemCacheEntry {
        group_id,
        perm_idx,
        source: value.clone(),
        result: result.cloned(),
        summary,
    });
}

#[inline]
fn perm_hash_cache_slot(group_id: u64, perm_idx: usize, ptr_addr: usize) -> usize {
    let h = u64::try_from(ptr_addr >> 6)
        .unwrap_or(0)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::try_from(perm_idx)
            .unwrap_or(0)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ group_id.wrapping_mul(0x94d0_49bb_1331_11eb);
    let mask_u64 = u64::try_from(PERM_HASH_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_perm_hash_cache_in(
    table: &[Option<PermHashCacheEntry>],
    group_id: u64,
    perm_idx: usize,
    ptr_addr: usize,
    value: &Value,
    depth: usize,
) -> Option<(u64, SubvalueSummary)> {
    let idx = perm_hash_cache_slot(group_id, perm_idx, ptr_addr);
    let entry = table.get(idx)?.as_ref()?;
    (entry.group_id == group_id
        && entry.perm_idx == perm_idx
        && depth > usize::from(entry.summary.max_depth)
        && entry.source.ptr_eq(value))
    .then_some((entry.raw_hash, entry.summary))
}

#[inline]
pub(super) fn store_perm_hash_cache_in(
    table: &mut Vec<Option<PermHashCacheEntry>>,
    group_id: u64,
    perm_idx: usize,
    ptr_addr: usize,
    value: &Value,
    raw_hash: u64,
    summary: SubvalueSummary,
) {
    let idx = perm_hash_cache_slot(group_id, perm_idx, ptr_addr);
    if table.is_empty() {
        table.resize_with(PERM_HASH_CACHE_SIZE, || None);
    }
    table[idx] = Some(PermHashCacheEntry {
        group_id,
        perm_idx,
        source: value.clone(),
        raw_hash,
        summary,
    });
}

#[inline]
fn slot_sig_id_idx(group_id: u64, packer_id: u64, slot: u16, dict_id: u32) -> usize {
    let h = u64::from(dict_id).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::from(slot).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ packer_id.wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ group_id;
    let mask_u64 = u64::try_from(SLOT_SIG_ID_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_slot_sig_id_in(
    table: &[SlotSigIdEntry],
    group_id: u64,
    packer_id: u64,
    slot: u16,
    dict_id: u32,
) -> Option<&[u64; SLOT_SIG_ID_MAX_MOVED]> {
    let idx = slot_sig_id_idx(group_id, packer_id, slot, dict_id);
    let entry = table.get(idx)?;
    (entry.group_id == group_id
        && entry.packer_id == packer_id
        && entry.slot == slot
        && entry.packed_id == dict_id)
        .then_some(&entry.sig)
}

#[inline]
pub(super) fn store_slot_sig_id_in(
    table: &mut Vec<SlotSigIdEntry>,
    (group_id, packer_id, slot, dict_id): (u64, u64, u16, u32),
    sig: &[u64; 64],
    num_moved: usize,
) {
    let idx = slot_sig_id_idx(group_id, packer_id, slot, dict_id);
    if table.is_empty() {
        table.resize(SLOT_SIG_ID_CACHE_SIZE, SlotSigIdEntry::default());
    }
    let mut stored = [0_u64; SLOT_SIG_ID_MAX_MOVED];
    stored[..num_moved].copy_from_slice(&sig[..num_moved]);
    table[idx] = SlotSigIdEntry {
        group_id,
        packer_id,
        slot,
        packed_id: dict_id,
        sig: stored,
    };
}

#[inline]
pub(super) fn pack_slot_and_perm(slot: usize, perm_idx: usize) -> Option<u32> {
    let s = u16::try_from(slot).ok()?;
    let p = u16::try_from(perm_idx).ok()?;
    Some((u32::from(s) << 16) | u32::from(p))
}

#[inline]
fn slot_perm_id_mix(group_id: u64, packer_id: u64, slot_and_perm: u32, dict_id: u32) -> u64 {
    let h = u64::from(dict_id).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::from(slot_and_perm).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ packer_id.wrapping_mul(0x94d0_49bb_1331_11eb)
        ^ group_id;
    h ^ (h >> 32)
}

#[inline]
pub(super) fn lookup_slot_perm_hash_id_in(
    table: &[SlotPermHashIdEntry],
    group_id: u64,
    packer_id: u64,
    slot_and_perm: u32,
    dict_id: u32,
) -> Option<(u64, u64, u32)> {
    let mask_u64 = u64::try_from(SLOT_PERM_HASH_ID_CACHE_MASK).unwrap_or(0);
    let idx =
        usize::try_from(slot_perm_id_mix(group_id, packer_id, slot_and_perm, dict_id) & mask_u64)
            .unwrap_or(0);
    let entry = table.get(idx)?;
    (entry.group_id == group_id
        && entry.packer_id == packer_id
        && entry.slot_and_perm == slot_and_perm
        && entry.packed_id == dict_id)
        .then_some((entry.mixed_lo, entry.mixed_hi, entry.work_cost))
}

#[inline]
pub(super) fn store_slot_perm_hash_id_in(
    table: &mut Vec<SlotPermHashIdEntry>,
    (group_id, packer_id, slot_and_perm, dict_id): (u64, u64, u32, u32),
    (mixed_lo, mixed_hi, work_cost): (u64, u64, u32),
) {
    let mask_u64 = u64::try_from(SLOT_PERM_HASH_ID_CACHE_MASK).unwrap_or(0);
    let idx =
        usize::try_from(slot_perm_id_mix(group_id, packer_id, slot_and_perm, dict_id) & mask_u64)
            .unwrap_or(0);
    if table.is_empty() {
        table.resize(SLOT_PERM_HASH_ID_CACHE_SIZE, SlotPermHashIdEntry::default());
    }
    table[idx] = SlotPermHashIdEntry {
        group_id,
        packer_id,
        slot_and_perm,
        packed_id: dict_id,
        work_cost,
        mixed_lo,
        mixed_hi,
    };
}

#[inline]
fn rank_domain_slot(group_id: u64, domain: &std::sync::Arc<crate::MapDomain>) -> usize {
    let addr = std::sync::Arc::as_ptr(domain).addr();
    let h = u64::try_from(addr >> 6).unwrap_or(0) ^ group_id;
    let mask_u64 = u64::try_from(RANK_DOMAIN_CACHE_SIZE - 1).unwrap_or(0);
    usize::try_from(h & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_rank_domain_in<'a>(
    table: &'a mut [Option<RankDomainCacheEntry>; RANK_DOMAIN_CACHE_SIZE],
    domain: &std::sync::Arc<crate::MapDomain>,
    orbit: &super::group::OrbitInfo,
) -> Option<&'a RankDomainCacheEntry> {
    let len = domain.keys.len();
    if len == 0 || len > RANK_DOMAIN_MAX_MOVED || orbit.num_moved > RANK_DOMAIN_MAX_MOVED {
        return None;
    }
    let idx = rank_domain_slot(orbit.group_id, domain);
    let hit = table[idx]
        .as_ref()
        .is_some_and(|e| e.group_id == orbit.group_id && std::sync::Arc::ptr_eq(&e.domain, domain));
    if !hit {
        let mut id_to_pos = [u8::MAX; RANK_DOMAIN_MAX_MOVED];
        let mut key_ids = [u8::MAX; RANK_DOMAIN_MAX_MOVED];
        let mut key_moved_mask = 0_u64;
        let mut all_model = true;
        for (i, key) in domain.keys.iter().enumerate() {
            let crate::Repr::Model(name) = &key.0 else {
                all_model = false;
                break;
            };
            if let Some(id) = orbit.lookup_model(name) {
                id_to_pos[usize::from(id)] = u8::try_from(i).unwrap_or(u8::MAX);
                key_ids[i] = id;
                key_moved_mask |= 1_u64 << id;
            }
        }
        let orbit_closed = all_model
            && orbit.orbit_masks.iter().all(|&om| {
                let inter = key_moved_mask & om;
                inter == 0 || inter == om
            });
        table[idx] = Some(RankDomainCacheEntry {
            group_id: orbit.group_id,
            domain: std::sync::Arc::clone(domain),
            orbit_closed,
            key_moved_mask,
            id_to_pos,
            key_ids,
        });
    }
    table[idx].as_ref().filter(|e| e.orbit_closed)
}

#[inline]
fn sig_fixed_cache_slot(group_id: u64, value: &Value) -> usize {
    let h = crate::fast_hash_value(value) ^ group_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask_u64 = u64::try_from(SIG_FIXED_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_sig_fixed(group_id: u64, value: &Value) -> bool {
    lookup_sig_fixed_hash(group_id, value).is_some()
}

#[inline]
pub(super) fn lookup_sig_fixed_hash_in(
    table: &[Option<SigFixedCacheEntry>],
    group_id: u64,
    value: &Value,
) -> Option<u64> {
    let raw = crate::fast_hash_value(value);
    let h = raw ^ group_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask_u64 = u64::try_from(SIG_FIXED_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0);
    let entry = table.get(idx)?.as_ref()?;
    (entry.group_id == group_id && entry.value.same_representation(value)).then_some(raw)
}

#[inline]
pub(super) fn lookup_sig_fixed_in(
    table: &[Option<SigFixedCacheEntry>],
    group_id: u64,
    value: &Value,
) -> bool {
    lookup_sig_fixed_hash_in(table, group_id, value).is_some()
}

pub(super) fn store_sig_fixed_in(
    table: &mut Vec<Option<SigFixedCacheEntry>>,
    group_id: u64,
    value: &Value,
) {
    let idx = sig_fixed_cache_slot(group_id, value);
    if table.is_empty() {
        table.resize_with(SIG_FIXED_CACHE_SIZE, || None);
    }
    table[idx] = Some(SigFixedCacheEntry {
        group_id,
        value: value.clone(),
    });
}

#[inline]
pub(super) fn lookup_sig_fixed_hash(group_id: u64, value: &Value) -> Option<u64> {
    crate::worker_caches::with(|caches| {
        let table = caches.sig_fixed_cache.borrow();
        lookup_sig_fixed_hash_in(&table, group_id, value)
    })
}

#[inline]
fn subvalue_cache_slot(group_id: u64, value: &Value) -> usize {
    let h = crate::fast_hash_value(value) ^ group_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask_u64 = u64::try_from(SUBVALUE_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask_u64).unwrap_or(0)
}

#[inline]
pub(super) fn lookup_subvalue_summary_in(
    table: &[Option<SubvalueCacheEntry>],
    group_id: u64,
    value: &Value,
) -> Option<SubvalueSummary> {
    let idx = subvalue_cache_slot(group_id, value);
    let entry = table.get(idx)?.as_ref()?;
    (entry.group_id == group_id && entry.value.same_representation(value)).then_some(entry.summary)
}

#[inline]
pub(super) fn lookup_subvalue_summary(group_id: u64, value: &Value) -> Option<SubvalueSummary> {
    crate::worker_caches::with(|caches| {
        let table = caches.subvalue_summary_cache.borrow();
        lookup_subvalue_summary_in(&table, group_id, value)
    })
}

pub(super) fn store_subvalue_summary_in(
    table: &mut Vec<Option<SubvalueCacheEntry>>,
    group_id: u64,
    value: &Value,
    summary: SubvalueSummary,
) {
    let idx = subvalue_cache_slot(group_id, value);
    if table.is_empty() {
        table.resize_with(SUBVALUE_CACHE_SIZE, || None);
    }
    table[idx] = Some(SubvalueCacheEntry {
        group_id,
        value: value.clone(),
        summary,
    });
}

pub(super) fn try_cached_fixed_summary_in(
    table: &[Option<SubvalueCacheEntry>],
    value: &Value,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<Option<SubvalueSummary>, SymmetryError> {
    if storage_id(value).is_some()
        && let Some(summary) = lookup_subvalue_summary_in(table, ctx.group_id, value)
        && (summary.moved_mask & ctx.perm_mask) == 0
        && depth > usize::from(summary.max_depth)
    {
        spend(
            budget,
            usize::try_from(summary.work_cost).unwrap_or(usize::MAX),
        )?;
        return Ok(Some(summary));
    }
    Ok(None)
}

pub(super) fn finish_subvalue_summary_in(
    table: &mut Vec<Option<SubvalueCacheEntry>>,
    value: &Value,
    budget_before: usize,
    budget_after: usize,
    child: ChildSummary,
    group_id: u64,
) -> SubvalueSummary {
    let work_cost = u32::try_from(budget_before.saturating_sub(budget_after)).unwrap_or(u32::MAX);
    let max_depth = child.max_depth.saturating_add(1);
    let summary = SubvalueSummary {
        moved_mask: child.moved_mask,
        max_depth,
        work_cost,
        self_compare_safe: child.self_compare_safe,
    };
    if storage_id(value).is_some() && work_cost < u32::MAX && max_depth < u16::MAX {
        store_subvalue_summary_in(table, group_id, value, summary);
    }
    summary
}
