//! Slot-indexed leading-guard masks and the worker caches behind them.

use super::super::compiled::SlotGuardMasks;
use super::delta::fast_first_guard;
use crate::Context;

const UNPACKED_GUARD_CACHE_SIZE: usize = 1024;
const UNPACKED_GUARD_CACHE_MASK: usize = UNPACKED_GUARD_CACHE_SIZE - 1;
const SMALL_GUARD_CACHE_SIZE: usize = 2048;
const SMALL_GUARD_CACHE_MASK: usize = SMALL_GUARD_CACHE_SIZE - 1;

#[derive(Clone, Copy, Default)]
struct SmallGuardMasks {
    lead_false: u64,
    lead_true: u64,
    body_false: u64,
    body_true: u64,
}

impl SmallGuardMasks {
    #[inline]
    const fn from_full(full: &SlotGuardMasks) -> Self {
        Self {
            lead_false: full.lead_false.low_u64(),
            lead_true: full.lead_true.low_u64(),
            body_false: full.body_false.low_u64(),
            body_true: full.body_true.low_u64(),
        }
    }

    #[inline]
    const fn or_assign(&mut self, other: &Self) {
        self.lead_false |= other.lead_false;
        self.lead_true |= other.lead_true;
        self.body_false |= other.body_false;
        self.body_true |= other.body_true;
    }

    #[inline]
    const fn into_full(self) -> SlotGuardMasks {
        SlotGuardMasks {
            lead_false: super::super::compiled::ActionMask::from_low_u64(self.lead_false),
            lead_true: super::super::compiled::ActionMask::from_low_u64(self.lead_true),
            body_false: super::super::compiled::ActionMask::from_low_u64(self.body_false),
            body_true: super::super::compiled::ActionMask::from_low_u64(self.body_true),
        }
    }
}

struct SmallUnpackedGuardEntry {
    tag: u64,
    val: diodor_values::Value,
    masks: SmallGuardMasks,
}

struct UnpackedGuardEntry {
    tag: u64,
    val: diodor_values::Value,
    masks: SlotGuardMasks,
}

pub(crate) struct DenseGuardCache {
    compile_id: u64,
    packer_id: u64,
    /// Tri-state table indexed by `[dense_idx][dict_id]`: 0 = unknown, 1 = false, 2 = true.
    tables: Vec<Vec<u8>>,
}

impl DenseGuardCache {
    pub(crate) const fn new() -> Self {
        Self {
            compile_id: 0,
            packer_id: 0,
            tables: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.compile_id = 0;
        self.packer_id = 0;
        self.tables.clear();
    }

    #[inline]
    pub(super) fn probe(
        &self,
        compile_id: u64,
        packer_id: u64,
        dense_idx: usize,
        dict_id: usize,
    ) -> Option<bool> {
        if self.compile_id != compile_id || self.packer_id != packer_id {
            return None;
        }
        match self.tables.get(dense_idx)?.get(dict_id).copied() {
            Some(1) => Some(false),
            Some(2) => Some(true),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn store(
        &mut self,
        compile_id: u64,
        packer_id: u64,
        dense_count: usize,
        dense_idx: usize,
        dict_id: usize,
        passed: bool,
    ) {
        if self.compile_id != compile_id
            || self.packer_id != packer_id
            || self.tables.len() != dense_count
        {
            self.compile_id = compile_id;
            self.packer_id = packer_id;
            self.tables.clear();
            self.tables.resize_with(dense_count, Vec::new);
        }
        let table = &mut self.tables[dense_idx];
        if dict_id >= table.len() {
            table.resize(dict_id + 1, 0);
        }
        table[dict_id] = if passed { 2 } else { 1 };
    }
}

/// How many consecutive parents an uncached `CompiledNext` must be the only one
/// evaluated before it takes the cache over from the current owner.
const OWNER_TAKEOVER_STREAK: u32 = 64;

/// Decides which `CompiledNext` may use the worker's guard cache.
///
/// Symmetry pruning compiles every member of an action family separately and
/// evaluates them in turn on each parent. Rebuilding the tables on every switch
/// costs far more than evaluating the guards, so an alternating program is
/// refused and a program that runs alone takes over.
#[derive(Default)]
struct GuardCacheOwner {
    compile_id: u64,
    challenger: u64,
    streak: u32,
}

impl GuardCacheOwner {
    const NONE: Self = Self {
        compile_id: 0,
        challenger: 0,
        streak: 0,
    };

    #[inline]
    const fn admits(&mut self, compile_id: u64) -> bool {
        if self.compile_id == compile_id {
            self.streak = 0;
            return true;
        }
        if self.challenger != compile_id {
            self.challenger = compile_id;
            self.streak = 0;
        }
        self.streak += 1;
        if self.compile_id == 0 || self.streak >= OWNER_TAKEOVER_STREAK {
            self.compile_id = compile_id;
            self.streak = 0;
            return true;
        }
        false
    }
}

pub(crate) struct GuardDispatchCache {
    owner: GuardCacheOwner,
    compile_id: u64,
    packer_id: u64,
    masks: Vec<Vec<Option<SlotGuardMasks>>>,
    small_masks: Vec<Vec<Option<SmallGuardMasks>>>,
    unpacked_compile_id: u64,
    unpacked_masks: Vec<Vec<Option<UnpackedGuardEntry>>>,
    unpacked_small: Vec<Vec<Option<SmallUnpackedGuardEntry>>>,
    unpacked_stats: Vec<(u32, u32)>,
}

impl GuardDispatchCache {
    pub(crate) const fn new() -> Self {
        Self {
            owner: GuardCacheOwner::NONE,
            compile_id: 0,
            packer_id: 0,
            masks: Vec::new(),
            small_masks: Vec::new(),
            unpacked_compile_id: 0,
            unpacked_masks: Vec::new(),
            unpacked_small: Vec::new(),
            unpacked_stats: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.owner = GuardCacheOwner::NONE;
        self.compile_id = 0;
        self.packer_id = 0;
        self.masks.clear();
        self.small_masks.clear();
        self.unpacked_compile_id = 0;
        self.unpacked_masks.clear();
        self.unpacked_small.clear();
        self.unpacked_stats.clear();
    }
}

pub(super) fn eval_slot_guard_masks(
    compiled: &super::super::CompiledNext<'_, '_>,
    gslot: &super::super::compiled::SlotGuardIndex,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    let mut out = SlotGuardMasks::default();
    if let Some(val) = slots.get(gslot.slot).and_then(Option::as_ref)
        && gslot.fast_dispatch.eval(val, native, &mut out)
    {
        return out;
    }
    for &(action_idx, is_whole_guard) in &gslot.entries {
        let Some(guard) = &compiled.actions[action_idx].leading_guard else {
            continue;
        };
        let Some((_, prefix)) = guard.kind.single_slot_prefix() else {
            continue;
        };
        match super::super::compiled_fast::eval_fast_guard(prefix, slots, native) {
            Some(false) => out.lead_false.set(action_idx),
            Some(true) if is_whole_guard => out.lead_true.set(action_idx),
            _ => {}
        }
    }
    for &(action_idx, is_whole_guard) in &gslot.body_entries {
        let super::super::compiled::CompiledBody::Direct { ops, .. } =
            &compiled.actions[action_idx].body
        else {
            continue;
        };
        let Some(first) = fast_first_guard(ops) else {
            continue;
        };
        let Some((_, prefix)) = first.single_slot_prefix() else {
            continue;
        };
        match super::super::compiled_fast::eval_fast_guard(prefix, slots, native) {
            Some(false) => out.body_false.set(action_idx),
            Some(true) if is_whole_guard => out.body_true.set(action_idx),
            _ => {}
        }
    }
    out
}

#[inline]
pub(super) fn next_unskipped_idx(
    skip_mask: super::super::compiled::ActionMask,
    idx: usize,
    compiled: &super::super::CompiledNext<'_, '_>,
    group_cursor: usize,
) -> usize {
    let limit = compiled
        .groups
        .get(group_cursor)
        .map_or(compiled.actions.len(), |g| g.start);
    skip_mask.next_active(idx, limit)
}

#[inline]
pub(super) fn compute_guard_masks(
    caches: &crate::worker_caches::WorkerCaches,
    compiled: &super::super::CompiledNext<'_, '_>,
    context: Context<'_, '_, '_>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    native: diodor_values::Native<'_>,
    vm_mode: crate::vm::VmMode,
) -> (
    super::super::compiled::ActionMask,
    super::super::compiled::ActionMask,
    super::super::compiled::ActionMask,
) {
    let Some(slots) = current_slots else {
        return Default::default();
    };
    if compiled.guard_index.is_empty() {
        return Default::default();
    }
    let packed_row = context.packed_row();
    // Unpacked direct guards are evaluated without the cache.
    let use_cache = (compiled.all_guards_direct && packed_row.is_none())
        || caches
            .guard_dispatch_cache
            .borrow_mut()
            .owner
            .admits(compiled.compile_id);
    let mut combined = if !use_cache {
        eval_direct_guard_slots(compiled, slots, native)
    } else if let Some((packer_id, row)) = packed_row {
        compute_guard_masks_packed(caches, compiled, (packer_id, row), slots, native)
    } else {
        compute_guard_masks_unpacked(caches, compiled, slots, native)
    };
    if vm_mode == crate::vm::VmMode::Check {
        (
            combined.lead_false,
            combined.lead_true,
            super::super::compiled::ActionMask::default(),
        )
    } else {
        let ready = compiled.no_leading_guard_mask.or(combined.lead_true);
        combined
            .lead_false
            .or_assign(combined.body_false.and(ready));
        (combined.lead_false, combined.lead_true, combined.body_true)
    }
}

pub(super) const MAX_PACKED_GUARD_DICT_ID: usize = 4096;

fn compute_guard_masks_packed_small(
    caches: &crate::worker_caches::WorkerCaches,
    compiled: &super::super::CompiledNext<'_, '_>,
    (packer_id, row): (u64, crate::environment::PackedRow<'_>),
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    let mut cache = caches.guard_dispatch_cache.borrow_mut();
    if cache.compile_id != compiled.compile_id
        || cache.packer_id != packer_id
        || cache.small_masks.len() != compiled.guard_index.len()
    {
        cache.compile_id = compiled.compile_id;
        cache.packer_id = packer_id;
        cache.masks.clear();
        cache.small_masks.clear();
        cache
            .small_masks
            .resize_with(compiled.guard_index.len(), Vec::new);
    }
    let mut combined = SmallGuardMasks::default();
    for (gi, gslot) in compiled.guard_index.iter().enumerate() {
        let Some(id) = row.get_id(gslot.slot) else {
            continue;
        };
        if id >= MAX_PACKED_GUARD_DICT_ID {
            let masks =
                SmallGuardMasks::from_full(&eval_slot_guard_masks(compiled, gslot, slots, native));
            combined.or_assign(&masks);
            continue;
        }
        let slot_masks = &mut cache.small_masks[gi];
        if id >= slot_masks.len() {
            slot_masks.resize(id + 1, None);
        }
        let masks = slot_masks[id].get_or_insert_with(|| {
            SmallGuardMasks::from_full(&eval_slot_guard_masks(compiled, gslot, slots, native))
        });
        combined.or_assign(masks);
    }
    combined.into_full()
}

fn compute_guard_masks_packed(
    caches: &crate::worker_caches::WorkerCaches,
    compiled: &super::super::CompiledNext<'_, '_>,
    (packer_id, row): (u64, crate::environment::PackedRow<'_>),
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    if compiled.actions.len() <= 64 {
        return compute_guard_masks_packed_small(caches, compiled, (packer_id, row), slots, native);
    }
    let mut cache = caches.guard_dispatch_cache.borrow_mut();
    if cache.compile_id != compiled.compile_id
        || cache.packer_id != packer_id
        || cache.masks.len() != compiled.guard_index.len()
    {
        cache.compile_id = compiled.compile_id;
        cache.packer_id = packer_id;
        cache.small_masks.clear();
        cache.masks.clear();
        cache
            .masks
            .resize_with(compiled.guard_index.len(), Vec::new);
    }
    let mut combined = SlotGuardMasks::default();
    for (gi, gslot) in compiled.guard_index.iter().enumerate() {
        let Some(id) = row.get_id(gslot.slot) else {
            continue;
        };
        if id >= MAX_PACKED_GUARD_DICT_ID {
            let masks = eval_slot_guard_masks(compiled, gslot, slots, native);
            combined.or_assign(&masks);
            continue;
        }
        let slot_masks = &mut cache.masks[gi];
        if id >= slot_masks.len() {
            slot_masks.resize(id + 1, None);
        }
        let masks = slot_masks[id]
            .get_or_insert_with(|| eval_slot_guard_masks(compiled, gslot, slots, native));
        combined.or_assign(masks);
    }
    combined
}

fn lookup_unpacked_guard_slot(
    table: &mut Vec<Option<UnpackedGuardEntry>>,
    stats: &mut (u32, u32),
    compiled: &super::super::CompiledNext<'_, '_>,
    gslot: &super::super::compiled::SlotGuardIndex,
    (slots, val, tag): (&[Option<diodor_values::Value>], &diodor_values::Value, u64),
    native: diodor_values::Native<'_>,
    combined: &mut SlotGuardMasks,
) {
    if table.is_empty() {
        table.resize_with(UNPACKED_GUARD_CACHE_SIZE, || None);
    }
    let h = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask = u64::try_from(UNPACKED_GUARD_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0);
    let hit = if let Some(entry) = &table[idx]
        && entry.tag == tag
        && (entry.val.ptr_eq(val) || entry.val.same_representation(val))
    {
        combined.or_assign(&entry.masks);
        true
    } else {
        let masks = eval_slot_guard_masks(compiled, gslot, slots, native);
        combined.or_assign(&masks);
        table[idx] = Some(UnpackedGuardEntry {
            tag,
            val: val.clone(),
            masks,
        });
        false
    };
    if stats.0 < 4096 {
        stats.0 += 1;
        stats.1 += u32::from(hit);
    }
}

fn lookup_small_unpacked_guard_slot(
    table: &mut Vec<Option<SmallUnpackedGuardEntry>>,
    stats: &mut (u32, u32),
    compiled: &super::super::CompiledNext<'_, '_>,
    gslot: &super::super::compiled::SlotGuardIndex,
    (slots, val, tag): (&[Option<diodor_values::Value>], &diodor_values::Value, u64),
    native: diodor_values::Native<'_>,
    combined: &mut SmallGuardMasks,
) {
    if table.is_empty() {
        table.resize_with(SMALL_GUARD_CACHE_SIZE, || None);
    }
    let h = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask = u64::try_from(SMALL_GUARD_CACHE_MASK).unwrap_or(0);
    let idx = usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0);
    let hit = if let Some(entry) = &table[idx]
        && entry.tag == tag
        && (entry.val.ptr_eq(val) || entry.val.same_representation(val))
    {
        combined.or_assign(&entry.masks);
        true
    } else {
        let masks =
            SmallGuardMasks::from_full(&eval_slot_guard_masks(compiled, gslot, slots, native));
        combined.or_assign(&masks);
        table[idx] = Some(SmallUnpackedGuardEntry {
            tag,
            val: val.clone(),
            masks,
        });
        false
    };
    if stats.0 < 4096 {
        stats.0 += 1;
        stats.1 += u32::from(hit);
    }
}

fn eval_direct_guard_slots_small(
    compiled: &super::super::CompiledNext<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    let mut out = SlotGuardMasks::default();
    for gslot in &compiled.guard_index {
        let Some(val) = slots.get(gslot.slot).and_then(Option::as_ref) else {
            continue;
        };
        if !gslot.fast_dispatch.eval(val, native, &mut out) {
            let fallback = eval_slot_guard_masks(compiled, gslot, slots, native);
            out.or_assign(&fallback);
        }
    }
    out
}

fn eval_direct_guard_slots(
    compiled: &super::super::CompiledNext<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    let mut out = SlotGuardMasks::default();
    for gslot in &compiled.guard_index {
        if let Some(val) = slots.get(gslot.slot).and_then(Option::as_ref)
            && !gslot.fast_dispatch.eval(val, native, &mut out)
        {
            let fallback = eval_slot_guard_masks(compiled, gslot, slots, native);
            out.or_assign(&fallback);
        }
    }
    out
}

fn compute_guard_masks_unpacked_small(
    caches: &crate::worker_caches::WorkerCaches,
    compiled: &super::super::CompiledNext<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    if compiled.all_guards_direct {
        return eval_direct_guard_slots_small(compiled, slots, native);
    }
    let mut cache = caches.guard_dispatch_cache.borrow_mut();
    if cache.unpacked_compile_id != compiled.compile_id
        || cache.unpacked_small.len() != compiled.guard_index.len()
    {
        cache.unpacked_compile_id = compiled.compile_id;
        cache.unpacked_masks.clear();
        cache.unpacked_small.clear();
        cache
            .unpacked_small
            .resize_with(compiled.guard_index.len(), Vec::new);
        cache.unpacked_stats.clear();
        cache
            .unpacked_stats
            .resize(compiled.guard_index.len(), (0, 0));
    }
    let mut combined = SmallGuardMasks::default();
    let GuardDispatchCache {
        unpacked_small,
        unpacked_stats,
        ..
    } = &mut *cache;
    for (gi, gslot) in compiled.guard_index.iter().enumerate() {
        let Some(val) = slots.get(gslot.slot).and_then(Option::as_ref) else {
            continue;
        };
        if gslot.fast_dispatch.is_direct() {
            let mut full = SlotGuardMasks::default();
            if gslot.fast_dispatch.eval(val, native, &mut full) {
                combined.or_assign(&SmallGuardMasks::from_full(&full));
                continue;
            }
        }
        let stats = &mut unpacked_stats[gi];
        if gslot.entries.is_empty() && stats.0 >= 256 && stats.1.saturating_mul(2) < stats.0 {
            continue;
        }
        if let Some(tag) = crate::vm::value::fast_val_tag(val) {
            lookup_small_unpacked_guard_slot(
                &mut unpacked_small[gi],
                stats,
                compiled,
                gslot,
                (slots, val, tag),
                native,
                &mut combined,
            );
        } else {
            let masks =
                SmallGuardMasks::from_full(&eval_slot_guard_masks(compiled, gslot, slots, native));
            combined.or_assign(&masks);
        }
    }
    combined.into_full()
}

fn compute_guard_masks_unpacked(
    caches: &crate::worker_caches::WorkerCaches,
    compiled: &super::super::CompiledNext<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
) -> SlotGuardMasks {
    if compiled.actions.len() <= 64 {
        return compute_guard_masks_unpacked_small(caches, compiled, slots, native);
    }
    if compiled.all_guards_direct {
        return eval_direct_guard_slots(compiled, slots, native);
    }
    let mut cache = caches.guard_dispatch_cache.borrow_mut();
    if cache.unpacked_compile_id != compiled.compile_id
        || cache.unpacked_masks.len() != compiled.guard_index.len()
    {
        cache.unpacked_compile_id = compiled.compile_id;
        cache.unpacked_small.clear();
        cache.unpacked_masks.clear();
        cache
            .unpacked_masks
            .resize_with(compiled.guard_index.len(), Vec::new);
        cache.unpacked_stats.clear();
        cache
            .unpacked_stats
            .resize(compiled.guard_index.len(), (0, 0));
    }
    let mut combined = SlotGuardMasks::default();
    let GuardDispatchCache {
        unpacked_masks,
        unpacked_stats,
        ..
    } = &mut *cache;
    for (gi, gslot) in compiled.guard_index.iter().enumerate() {
        let Some(val) = slots.get(gslot.slot).and_then(Option::as_ref) else {
            continue;
        };
        if gslot.fast_dispatch.is_direct() && gslot.fast_dispatch.eval(val, native, &mut combined) {
            continue;
        }
        let stats = &mut unpacked_stats[gi];
        if gslot.entries.is_empty() && stats.0 >= 256 && stats.1.saturating_mul(2) < stats.0 {
            continue;
        }
        if let Some(tag) = crate::vm::value::fast_val_tag(val) {
            lookup_unpacked_guard_slot(
                &mut unpacked_masks[gi],
                stats,
                compiled,
                gslot,
                (slots, val, tag),
                native,
                &mut combined,
            );
        } else {
            let masks = eval_slot_guard_masks(compiled, gslot, slots, native);
            combined.or_assign(&masks);
        }
    }
    combined
}

#[cfg(test)]
mod tests {
    use super::{GuardCacheOwner, OWNER_TAKEOVER_STREAK};

    #[test]
    fn alternating_programs_never_evict_the_owner() {
        let mut owner = GuardCacheOwner::NONE;
        assert!(owner.admits(1));
        for _ in 0..1000 {
            assert!(!owner.admits(2));
            assert!(!owner.admits(3));
            assert!(owner.admits(1));
        }
    }

    #[test]
    fn a_program_running_alone_takes_over() {
        let mut owner = GuardCacheOwner::NONE;
        assert!(owner.admits(1));
        let refused = (0..OWNER_TAKEOVER_STREAK)
            .take_while(|_| !owner.admits(2))
            .count();
        assert_eq!(refused + 1, usize::try_from(OWNER_TAKEOVER_STREAK).unwrap());
        assert!(owner.admits(2));
        assert!(!owner.admits(1));
    }
}
