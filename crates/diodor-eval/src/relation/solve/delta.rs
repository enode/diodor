use diodor_syntax::Expr;

use std::ops::ControlFlow;

use super::super::{Action, Effect};
use super::delta_exists::{run_exists_direct_delta, run_solver_fallback_delta};
use super::direct_exec::run_direct_ops;
use super::vm_bridge::{
    run_solver_with_prefix_vm, store_leading_guard_cache, try_direct_fast_with_parity_in,
    try_eval_direct_vm_delta, try_leading_guard_cache_or_vm,
};
use super::{Goal, Halt, SearchResult};
use crate::{
    BindingCache, BindingCacheSlot, CachePolicy, Context, ErrorKind, EvalError, Evaluator, Run,
    ValueFrame, View,
};

pub(super) struct LazyDeltaState<'r, 'order, 'ast, 'src> {
    relation: &'r super::super::Relation<'order>,
    pub(super) native: diodor_values::Native<'order>,
    evaluator: Option<Evaluator<'order>>,
    pub(super) remaining: usize,
    binding_cache: Option<BindingCache<'ast, 'src>>,
}

impl<'r, 'order, 'ast, 'src> LazyDeltaState<'r, 'order, 'ast, 'src> {
    #[inline]
    pub(super) fn new(relation: &'r super::super::Relation<'order>) -> Self {
        let remaining = relation.work_limit.unwrap_or_else(|| {
            if relation.deadline.is_some() {
                usize::MAX
            } else {
                crate::DEFAULT_WORK
            }
        });
        Self {
            relation,
            native: relation.native,
            evaluator: None,
            remaining,
            binding_cache: None,
        }
    }

    #[inline]
    pub(super) fn check_deadline(&self, span: diodor_syntax::Span) -> crate::error::Result<()> {
        if self
            .relation
            .deadline
            .is_some_and(|deadline| std::time::Instant::now() >= deadline)
        {
            return Err(EvalError::new(span, ErrorKind::DeadlineExceeded));
        }
        Ok(())
    }

    #[inline]
    pub(super) fn materialize(
        &mut self,
    ) -> (
        &mut Evaluator<'order>,
        &mut usize,
        &mut BindingCache<'ast, 'src>,
    ) {
        let ev = self
            .evaluator
            .get_or_insert_with(|| self.relation.evaluator());
        let bc = self.binding_cache.get_or_insert_with(BindingCache::default);
        (ev, &mut self.remaining, bc)
    }
}

pub(super) type DeltaRunState<'a, 'r, 'order, 'ast, 'src> =
    &'a mut LazyDeltaState<'r, 'order, 'ast, 'src>;

pub(super) struct DeltaKernel<'c> {
    pub(super) caches: &'c crate::worker_caches::WorkerCaches,
    pub(super) vm_scratch: Option<&'c mut crate::vm::value::VmScratch>,
    pub(super) vm_mode: crate::vm::VmMode,
    pub(super) compile_id: u64,
    pub(super) dense_guard_count: usize,
    pub(super) updates: &'c mut Vec<(usize, diodor_values::Value)>,
    pub(super) slot_hashes: super::super::direct_cache::SlotHashCache,
}

pub(super) fn run_compiled_delta_loop<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    current_action: &mut Action<'src>,
    compiled: &super::super::CompiledNext<'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    skip_frame_check: bool,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    state.check_deadline(compiled.span)?;
    if !skip_frame_check {
        super::super::check_frame(context.environment, context.current(), compiled.span, false)?;
    }
    let next_raw = context
        .next
        .ok_or_else(|| EvalError::new(compiled.span, ErrorKind::MissingNextState))?;
    let vm_mode = crate::vm::vm_mode();
    crate::worker_caches::with(|caches| {
        let mut primary_scratch = compiled
            .has_any_vm
            .then(|| caches.vm_scratch.try_borrow_mut());
        let mut fallback_scratch;
        let mut vm_scratch = match &mut primary_scratch {
            Some(Ok(s)) => Some(&mut **s),
            Some(Err(_)) => {
                fallback_scratch = caches.aux_vm_scratch.borrow_mut();
                Some(&mut *fallback_scratch)
            }
            None => None,
        };
        if let Some(scratch) = vm_scratch.as_deref_mut() {
            scratch.begin_parent_epoch();
        }
        let mut borrowed_updates = caches.delta_updates.try_borrow_mut();
        let mut local_updates;
        let updates = if let Ok(u) = &mut borrowed_updates {
            &mut **u
        } else {
            local_updates = Vec::with_capacity(8);
            &mut local_updates
        };
        updates.clear();
        let mut kernel = DeltaKernel {
            caches,
            vm_scratch,
            vm_mode,
            compile_id: compiled.compile_id,
            dense_guard_count: compiled.dense_guard_count,
            updates,
            slot_hashes: super::super::direct_cache::SlotHashCache::new(),
        };
        let outcome = run_compiled_delta_body(
            state,
            current_action,
            compiled,
            context,
            next_raw,
            &mut kernel,
            delta_callback,
        );
        if let Some(scratch) = kernel.vm_scratch {
            scratch.end_parent_epoch();
        }
        kernel.updates.clear();
        outcome
    })
}

pub(super) fn materialize_delta_slots(
    cur_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
) -> Vec<Option<diodor_values::Value>> {
    let mut out = cur_slots.to_vec();
    for (slot, val) in updates {
        if let Some(cell) = out.get_mut(*slot) {
            *cell = Some(val.clone());
        }
    }
    out
}

pub(super) fn record_direct_event_state(
    event: &super::super::DirectEvent<'_, '_>,
    cur_slots: &[Option<diodor_values::Value>],
    out: &mut Vec<Vec<Option<diodor_values::Value>>>,
) {
    match event {
        super::super::DirectEvent::Delta { updates, .. } => {
            out.push(materialize_delta_slots(cur_slots, updates));
        }
        super::super::DirectEvent::Candidate(cand) => {
            if let Some(slots) = cand.state.compact_slots() {
                out.push(slots.to_vec());
            }
        }
        _ => {}
    }
}

#[inline]
pub(super) fn next_group_at<'a>(
    groups: &'a [super::super::direct_cache::ActionGroupSpec],
    cursor: &mut usize,
    idx: usize,
) -> Option<&'a super::super::direct_cache::ActionGroupSpec> {
    while groups.get(*cursor).is_some_and(|g| g.start < idx) {
        *cursor += 1;
    }
    let group = groups.get(*cursor)?;
    (group.start == idx).then(|| {
        *cursor += 1;
        group
    })
}

const UNPACKED_GUARD_CACHE_SIZE: usize = 1024;
const UNPACKED_GUARD_CACHE_MASK: usize = UNPACKED_GUARD_CACHE_SIZE - 1;
const SMALL_GUARD_CACHE_SIZE: usize = 2048;
const SMALL_GUARD_CACHE_MASK: usize = SMALL_GUARD_CACHE_SIZE - 1;

use super::super::compiled::SlotGuardMasks;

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

pub(crate) struct GuardDispatchCache {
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
    let mut combined = if let Some((packer_id, row)) = context.packed_row() {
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

pub(super) fn run_compiled_delta_body<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    current_action: &mut Action<'src>,
    compiled: &super::super::CompiledNext<'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    next_raw: &ValueFrame,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut base_state: Option<ValueFrame> = None;
    let direct_ok =
        context.current().has_schema(&context.environment.variables) && next_raw.is_empty();
    let slots = direct_ok
        .then(|| context.current().compact_slots())
        .flatten();
    let (mut skip_mask, mut true_mask, body_true_mask) = compute_guard_masks(
        kernel.caches,
        compiled,
        context,
        slots,
        state.native,
        kernel.vm_mode,
    );
    let (mut idx, mut skip_guard_until, mut group_cursor) = (0, 0_usize, 0_usize);
    while idx < compiled.actions.len() {
        if let Some(cur_slots) = slots
            && let Some(group) = next_group_at(&compiled.groups, &mut group_cursor, idx)
        {
            if !skip_mask.contains_range(group.start, group.end) {
                let info = (compiled, group, true_mask.contains(group.start));
                run_action_group(
                    state,
                    current_action,
                    info,
                    context,
                    cur_slots,
                    kernel,
                    delta_callback,
                )?;
            }
            idx = group.end;
            continue;
        }
        if skip_mask.contains(idx) {
            idx = next_unskipped_idx(skip_mask, idx, compiled, group_cursor);
            continue;
        }
        idx = run_single_delta_action(
            state,
            current_action,
            (&compiled.actions[idx], idx, &mut skip_guard_until),
            (&mut skip_mask, &mut true_mask, body_true_mask.contains(idx)),
            (context, direct_ok, next_raw, &mut base_state, slots),
            kernel,
            delta_callback,
        )?;
    }
    Ok(())
}

type SingleActionCtx<'a, 'ast, 'src> = (
    Context<'a, 'ast, 'src>,
    bool,
    &'a ValueFrame,
    &'a mut Option<ValueFrame>,
    Option<&'a [Option<diodor_values::Value>]>,
);

#[inline]
fn run_single_delta_action<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    current_action: &mut Action<'src>,
    (entry, idx, skip_guard_until): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        usize,
        &mut usize,
    ),
    (skip_mask, true_mask, body_true): (
        &mut super::super::compiled::ActionMask,
        &mut super::super::compiled::ActionMask,
        bool,
    ),
    (context, direct_ok, next_raw, base_state, slots): SingleActionCtx<'_, 'ast, 'src>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<usize, Halt<B>> {
    *current_action = entry.action;
    if !true_mask.contains(idx)
        && let Some(next_idx) = check_leading_guard_delta_skip(
            state,
            context,
            (entry, idx, skip_guard_until),
            (skip_mask, true_mask),
            slots,
            kernel,
            delta_callback,
        )?
    {
        return Ok(next_idx);
    }
    let body_args = (entry, direct_ok, body_true, next_raw, base_state);
    run_action_body_delta(
        state,
        context,
        body_args,
        slots,
        skip_mask,
        kernel,
        delta_callback,
    )?;
    Ok(idx + 1)
}

type ActionBodyArgs<'a, 'ast, 'src> = (
    &'a super::super::compiled::CompiledAction<'ast, 'src>,
    bool,
    bool,
    &'a ValueFrame,
    &'a mut Option<ValueFrame>,
);

#[inline]
pub(super) fn run_action_body_delta<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, direct_ok, body_first_true, next_raw, base_state): ActionBodyArgs<'_, 'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    skip_mask: &mut super::super::compiled::ActionMask,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    use super::super::compiled::CompiledBody;
    if !direct_ok {
        let goal = match &entry.body {
            CompiledBody::Direct { fallback, .. } | CompiledBody::Solver(fallback) => *fallback,
            CompiledBody::ExistsDirect(exists) => exists.fallback,
        };
        return run_fallback_goal_delta(
            s,
            context,
            (entry, goal, next_raw, base_state),
            delta_callback,
        );
    }
    match &entry.body {
        CompiledBody::Direct {
            fallback,
            vm,
            has_exists_count: true,
            ..
        } => run_direct_repeat_delta(
            s,
            context,
            (entry, vm.as_deref(), *fallback, next_raw, base_state),
            current_slots,
            kernel,
            delta_callback,
        ),
        CompiledBody::Direct { ops, cache, vm, .. } => run_direct_entry(
            s,
            context,
            (entry, ops, cache.as_ref(), vm.as_deref(), body_first_true),
            current_slots,
            skip_mask,
            kernel,
            delta_callback,
        ),
        CompiledBody::ExistsDirect(exists) => run_exists_direct_delta(
            s,
            context,
            (entry, exists, next_raw, base_state),
            current_slots,
            kernel,
            delta_callback,
        ),
        CompiledBody::Solver(goal) => run_solver_with_prefix_vm(
            s,
            context,
            (entry, *goal, next_raw, base_state),
            current_slots,
            kernel,
            delta_callback,
        ),
    }
}

pub(super) fn run_fallback_goal_delta<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, goal, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    run_solver_fallback_delta(s, context, entry, goal, base.clone(), delta_callback)
}

fn check_direct_repeat_vm_parity<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, fallback, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    slots: &[Option<diodor_values::Value>],
    vm_states: &[Vec<Option<diodor_values::Value>>],
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut ref_states = Vec::new();
    let mut observe = |event: super::super::DirectEvent<'_, 'src>| {
        record_direct_event_state(&event, slots, &mut ref_states);
        delta_callback(event)
    };
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    let out = run_solver_fallback_delta(s, context, entry, fallback, base.clone(), &mut observe);
    if out.is_ok() {
        crate::vm::check_parity_multi_states("direct_repeat_delta", vm_states, &ref_states);
    }
    out
}

pub(super) fn run_direct_repeat_delta<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, vm, fallback, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Option<&crate::vm::VmAction>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    if let (Some(vm_action), Some(slots), Some(vm_scratch)) =
        (vm, current_slots, kernel.vm_scratch.as_deref_mut())
    {
        let res = crate::vm::eval_direct_action_in(
            vm_action,
            slots,
            false,
            s.native,
            kernel.vm_mode,
            vm_scratch,
            kernel.updates,
        );
        match (res, kernel.vm_mode) {
            (Some(count), crate::vm::VmMode::On) => {
                for _ in 0..count {
                    if let ControlFlow::Break(val) =
                        delta_callback(super::super::DirectEvent::Delta {
                            updates: kernel.updates,
                            action: entry.action,
                        })
                    {
                        return Err(Halt::Break(val));
                    }
                }
                return Ok(());
            }
            (Some(count), crate::vm::VmMode::Check) => {
                let vm_states: Vec<_> = (0..count)
                    .map(|_| materialize_delta_slots(slots, kernel.updates))
                    .collect();
                kernel.updates.clear();
                return check_direct_repeat_vm_parity(
                    s,
                    context,
                    (entry, fallback, next_raw, base_state),
                    slots,
                    &vm_states,
                    delta_callback,
                );
            }
            _ => {}
        }
    }
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    run_solver_fallback_delta(s, context, entry, fallback, base.clone(), delta_callback)
}

pub(super) fn run_direct_entry<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, ops, cache, vm, body_first_true): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &[super::super::compiled::DirectOp<'ast, 'src>],
        Option<&super::super::direct_cache::DirectCacheSpec>,
        Option<&crate::vm::VmAction>,
        bool,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    skip_mask: &mut super::super::compiled::ActionMask,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<(), Halt<B>> {
    let skip_first_guard = if body_first_true {
        if !entry.first_guard_true_skip_mask.is_empty() {
            skip_mask.or_assign(entry.first_guard_true_skip_mask);
        }
        true
    } else {
        let Some(skip) = check_fast_first_guard(
            entry,
            ops,
            current_slots,
            skip_mask,
            state.native,
            kernel.vm_mode,
        ) else {
            return Ok(());
        };
        skip
    };
    let store_cache = if cache.is_some() {
        let (handled, store) = probe_direct_cache_delta(
            kernel,
            entry.action,
            cache,
            vm,
            current_slots,
            context.packed_row(),
            delta_callback,
        )?;
        if handled {
            return Ok(());
        }
        store
    } else {
        None
    };
    if eval_direct_delta(
        state,
        context,
        entry,
        (ops, store_cache, vm, skip_first_guard),
        current_slots,
        kernel,
        delta_callback,
    )? && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
        updates: kernel.updates,
        action: entry.action,
    }) {
        return Err(Halt::Break(val));
    }
    Ok(())
}

#[inline]
fn check_fast_first_guard(
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    ops: &[super::super::compiled::DirectOp<'_, '_>],
    current_slots: Option<&[Option<diodor_values::Value>]>,
    skip_mask: &mut super::super::compiled::ActionMask,
    native: diodor_values::Native<'_>,
    vm_mode: crate::vm::VmMode,
) -> Option<bool> {
    let mut skip_first_guard = false;
    if let Some(slots) = current_slots
        && vm_mode != crate::vm::VmMode::Check
        && let Some(guard) = fast_first_guard(ops)
    {
        match super::super::compiled_fast::eval_fast_guard(guard, slots, native) {
            Some(false) => return None,
            Some(true) => {
                skip_first_guard = true;
                if !entry.first_guard_true_skip_mask.is_empty() {
                    skip_mask.or_assign(entry.first_guard_true_skip_mask);
                }
            }
            None => {}
        }
    }
    Some(skip_first_guard)
}

#[inline]
fn probe_direct_cache_delta<'a, 'src, B>(
    kernel: &mut DeltaKernel<'_>,
    action: Action<'src>,
    cache: Option<&'a super::super::direct_cache::DirectCacheSpec>,
    vm: Option<&crate::vm::VmAction>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<
    (
        bool,
        Option<&'a super::super::direct_cache::DirectCacheSpec>,
    ),
    Halt<B>,
> {
    let vm_active = vm.is_some_and(|v| {
        kernel.vm_mode == crate::vm::VmMode::On && !v.program.breaker.is_disabled()
    });
    let track_adapt = vm_active && packed_row.is_none();
    let use_cache = cache.is_some_and(|spec| {
        kernel.vm_mode != crate::vm::VmMode::Check
            && (!track_adapt
                || super::super::direct_cache::should_use_unpacked_cache_in(
                    kernel.caches,
                    spec.action_id,
                ))
    });
    if use_cache && let (Some(spec), Some(slots)) = (cache, current_slots) {
        let hit = super::super::direct_cache::lookup_rc_in(
            kernel.caches,
            spec,
            slots,
            packed_row,
            &mut kernel.slot_hashes,
        );
        if track_adapt {
            super::super::direct_cache::record_unpacked_cache_in(
                kernel.caches,
                spec.action_id,
                hit.is_some(),
            );
        }
        if let Some(hit) = hit {
            if let Some(cached) = hit.updates()
                && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
                    updates: cached,
                    action,
                })
            {
                return Err(Halt::Break(val));
            }
            return Ok((true, None));
        }
    }
    Ok((false, use_cache.then_some(cache).flatten()))
}

pub(super) fn run_action_group<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    current_action: &mut Action<'src>,
    (compiled, group, guard_known_true): (
        &super::super::CompiledNext<'ast, 'src>,
        &super::super::direct_cache::ActionGroupSpec,
        bool,
    ),
    context: Context<'_, 'ast, 'src>,
    slots: &[Option<diodor_values::Value>],
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let use_prior_group = !group.prior_key_slots.is_empty();
    if use_prior_group {
        let mut skip = false;
        if let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::GroupBegin {
            group_id: group.group_id,
            key_slots: &group.prior_key_slots,
            excluded_slots: &group.prior_excluded_slots,
            min_ordinal: group.min_ordinal,
            max_ordinal: group.max_ordinal,
            skip: &mut skip,
        }) {
            return Err(Halt::Break(val));
        }
        if skip {
            return Ok(());
        }
    }
    if let Some(flow) = super::super::direct_cache::lookup_group_in(
        kernel.caches,
        group,
        slots,
        context.packed_row(),
        &mut kernel.slot_hashes,
        |action_idx, cached| {
            let action = compiled.actions[action_idx].action;
            *current_action = action;
            delta_callback(super::super::DirectEvent::Delta {
                updates: cached,
                action,
            })
        },
    ) {
        return match flow {
            ControlFlow::Continue(()) => emit_group_end(use_prior_group, group, delta_callback),
            ControlFlow::Break(val) => Err(Halt::Break(val)),
        };
    }
    run_action_group_miss(
        state,
        current_action,
        (compiled, group, guard_known_true),
        context,
        slots,
        kernel,
        delta_callback,
    )?;
    emit_group_end(use_prior_group, group, delta_callback)
}

pub(super) fn emit_group_end<'src, B>(
    use_prior_group: bool,
    group: &super::super::direct_cache::ActionGroupSpec,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    if use_prior_group
        && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::GroupEnd {
            group_id: group.group_id,
            key_slots: &group.prior_key_slots,
            excluded_slots: &group.prior_excluded_slots,
        })
    {
        return Err(Halt::Break(val));
    }
    Ok(())
}

fn eval_group_miss_entry<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, i, action): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        usize,
        Action<'src>,
    ),
    slots: &[Option<diodor_values::Value>],
    kernel: &mut DeltaKernel<'_>,
    emitted: &mut Vec<(usize, Vec<(usize, diodor_values::Value)>)>,
    observe: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    if let super::super::compiled::CompiledBody::Direct { ops, vm, .. } = &entry.body
        && eval_direct_delta(
            s,
            context,
            entry,
            (ops, None, vm.as_deref(), false),
            Some(slots),
            kernel,
            observe,
        )?
    {
        emitted.push((i, kernel.updates.clone()));
        if let ControlFlow::Break(val) = observe(super::super::DirectEvent::Delta {
            updates: kernel.updates,
            action,
        }) {
            return Err(Halt::Break(val));
        }
    }
    Ok(())
}

pub(super) fn run_action_group_miss<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    current_action: &mut Action<'src>,
    (compiled, group, guard_known_true): (
        &super::super::CompiledNext<'ast, 'src>,
        &super::super::direct_cache::ActionGroupSpec,
        bool,
    ),
    context: Context<'_, 'ast, 'src>,
    slots: &[Option<diodor_values::Value>],
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut emitted = Vec::new();
    let mut had_effect = false;
    let mut i = group.start;
    let mut skip_guard_until = if guard_known_true { group.end } else { 0 };
    let mut unused_skip = super::super::compiled::ActionMask::default();
    let mut unused_true = super::super::compiled::ActionMask::default();
    while i < group.end {
        let entry = &compiled.actions[i];
        *current_action = entry.action;
        let mut observe = |event: super::super::DirectEvent<'_, 'src>| {
            if matches!(event, super::super::DirectEvent::Effect(_)) {
                had_effect = true;
            }
            delta_callback(event)
        };
        if let Some(next_i) = check_leading_guard_delta_skip(
            state,
            context,
            (entry, i, &mut skip_guard_until),
            (&mut unused_skip, &mut unused_true),
            Some(slots),
            kernel,
            &mut observe,
        )? {
            i = next_i;
            continue;
        }
        eval_group_miss_entry(
            state,
            context,
            (entry, i, *current_action),
            slots,
            kernel,
            &mut emitted,
            &mut observe,
        )?;
        i += 1;
    }
    if !had_effect {
        super::super::direct_cache::store_group_in(
            kernel.caches,
            group,
            slots,
            context.packed_row(),
            &mut kernel.slot_hashes,
            emitted,
        );
    }
    Ok(())
}

#[inline]
pub(super) fn fast_first_guard<'a>(
    ops: &'a [super::super::compiled::DirectOp<'_, '_>],
) -> Option<&'a super::super::compiled_fast::GuardKind> {
    match ops.first()? {
        super::super::compiled::DirectOp::Guard(g) if !g.kind.contains_expr() => Some(&g.kind),
        super::super::compiled::DirectOp::Let(let_op) => fast_first_guard(&let_op.ops),
        _ => None,
    }
}

pub(super) fn check_leading_guard_delta_skip<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, idx, skip_guard_until): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        usize,
        &mut usize,
    ),
    (skip_mask, true_mask): (
        &mut super::super::compiled::ActionMask,
        &mut super::super::compiled::ActionMask,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<Option<usize>, Halt<B>> {
    if idx < *skip_guard_until {
        return Ok(None);
    }
    let (passed, can_reuse, fast_exact) =
        check_leading_guard_delta(state, context, entry, current_slots, kernel, delta_callback)?;
    if (fast_exact || (can_reuse && !entry.same_guard_fast_only))
        && !entry.same_guard_mask.is_empty()
    {
        if passed {
            true_mask.or_assign(entry.same_guard_mask);
        } else {
            skip_mask.or_assign(entry.same_guard_mask);
        }
    }
    if passed {
        if can_reuse && entry.skip_on_false > idx + 1 {
            *skip_guard_until = entry.skip_on_false;
        }
        return Ok(None);
    }
    if can_reuse && !entry.false_implies_mask.is_empty() {
        skip_mask.or_assign(entry.false_implies_mask);
    }
    Ok(Some(if can_reuse {
        entry.skip_on_false
    } else {
        idx + 1
    }))
}

pub(super) fn check_leading_guard_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<(bool, bool, bool), Halt<B>> {
    let Some(guard) = &entry.leading_guard else {
        return Ok((true, false, false));
    };
    if let Some(passed) = current_slots.and_then(|slots| {
        super::super::compiled_fast::eval_fast_guard(&guard.kind, slots, state.native)
    }) {
        return Ok((passed, true, true));
    }
    let (use_guard_cache, vm_check) = match try_leading_guard_cache_or_vm(
        kernel,
        entry,
        current_slots,
        context.packed_row(),
        state.native,
    ) {
        ControlFlow::Break(passed) => return Ok((passed, !entry.skip_fast_only, false)),
        ControlFlow::Continue(pair) => pair,
    };
    let (evaluator, remaining, binding_cache) = state.materialize();
    let (passed, had_effects) = eval_guard_delta(
        evaluator,
        remaining,
        binding_cache,
        context,
        entry,
        guard.expr,
        delta_callback,
    )?;
    if let Some(vm_passed) = vm_check {
        crate::vm::check_parity_bool("leading_guard_delta", vm_passed, passed);
    }
    let can_reuse = !had_effects && !entry.skip_fast_only;
    if !had_effects
        && use_guard_cache
        && let Some(slots) = current_slots
    {
        store_leading_guard_cache(kernel, entry, slots, context.packed_row(), passed);
    }
    Ok((passed, can_reuse, false))
}

pub(super) fn eval_guard_delta<'ast, 'src, B>(
    evaluator: &mut Evaluator<'_>,
    remaining: &mut usize,
    binding_cache: &mut BindingCache<'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    guard: &'ast Expr<'src>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<(bool, bool), Halt<B>> {
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
    };
    let view = View {
        scope: Some(&entry.scope),
        inline: None,
        primed: false,
        depth: entry.depth + 1,
    };
    let result = run.boolean(guard, view);
    *remaining = run.remaining;
    let had_effects = evaluator.effects.len() > effect_start;
    if had_effects {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok((result?, had_effects))
}

type DirectEvalSpec<'a, 'ast, 'src> = (
    &'a [super::super::compiled::DirectOp<'ast, 'src>],
    Option<&'a super::super::direct_cache::DirectCacheSpec>,
    Option<&'a crate::vm::VmAction>,
    bool,
);

#[inline]
fn skip_proved_first_guard<'a, 'ast, 'src>(
    ops: &'a [super::super::compiled::DirectOp<'ast, 'src>],
    skip_first_guard: bool,
) -> &'a [super::super::compiled::DirectOp<'ast, 'src>] {
    if skip_first_guard
        && matches!(
            ops.first(),
            Some(super::super::compiled::DirectOp::Guard(_))
        )
    {
        &ops[1..]
    } else {
        ops
    }
}

#[inline]
pub(super) fn eval_direct_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    (ops, cache, vm, skip_first_guard): DirectEvalSpec<'_, 'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<bool, Halt<B>> {
    kernel.updates.clear();
    let (vm_done, vm_check) = try_eval_direct_vm_delta(
        kernel,
        vm,
        skip_first_guard,
        cache,
        context,
        current_slots,
        state.native,
    );
    if let Some(passed) = vm_done {
        return Ok(passed);
    }
    let effective_ops = skip_proved_first_guard(ops, skip_first_guard);
    let resume_idx = match try_direct_fast_with_parity_in(
        effective_ops,
        current_slots,
        state.native,
        kernel.caches,
        kernel.updates,
        vm_check.as_ref(),
        "direct_delta",
    ) {
        Ok(passed) => return Ok(passed),
        Err(idx) => idx,
    };
    eval_direct_delta_ast(
        state,
        context,
        entry,
        (&effective_ops[resume_idx..], cache, vm_check),
        current_slots,
        kernel,
        delta_callback,
    )
}

fn eval_direct_delta_ast<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    (ops, cache, vm_check): (
        &[super::super::compiled::DirectOp<'ast, 'src>],
        Option<&super::super::direct_cache::DirectCacheSpec>,
        super::vm_bridge::VmActionCheck,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<bool, Halt<B>> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
    };
    let outcome = run_direct_ops(
        &mut run,
        ops,
        current_slots,
        &entry.scope,
        entry.depth + 1,
        kernel.updates,
        false,
    );
    *remaining = run.remaining;
    let had_effects = flush_delta_effects(evaluator, effect_start, delta_callback)?;
    let passed = outcome?;
    if let Some((vm_p, vm_u)) = vm_check {
        crate::vm::check_parity_updates("direct_delta", vm_p, &vm_u, passed, kernel.updates);
    }
    if !had_effects && let (Some(spec), Some(slots)) = (cache, current_slots) {
        let res = passed.then_some(kernel.updates.as_slice());
        let (caches, sh) = (kernel.caches, &mut kernel.slot_hashes);
        super::super::direct_cache::store_in(caches, spec, slots, context.packed_row(), sh, res);
    }
    Ok(passed)
}

pub(super) fn flush_delta_effects<'src, B>(
    evaluator: &mut Evaluator<'_>,
    effect_start: usize,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<bool, Halt<B>> {
    let had_effects = evaluator.effects.len() > effect_start;
    if had_effects {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok(had_effects)
}
