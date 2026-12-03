use std::ops::ControlFlow;

use diodor_eval::relation;
use diodor_search::{Generation, Transition, TransitionProvider as _};

use crate::packed::{FramePacker, FusedPackOutcome, HybridFrontierChunk, PackPtrEntry};

use super::caches::{
    ActivePriorGroup, INLINE_SLOT_HASH_CAP, ParentHashCache, UPDATE_HASH_CAP,
    delta_hash_from_slice, handle_group_begin, handle_group_end, mix_raw_hash_hi, mix_slot_hash,
    mix_slot_hash_hi,
};
use super::invariants::{
    prove_hybrid_u8_invariants, prove_hybrid_u32_invariants, prove_single_packed_check,
    prove_single_packed_check_from_parent,
};
use super::reduced::eval_delta_constraints;
use super::{Action, ConfiguredProvider, Diagnostic, OnlineEdgelessState, Result, State};

/// Common interface shared by [`ConfiguredProvider`] and flattened providers
/// for zero-duplication fast successor generation and invariant proving.
pub(super) trait FastProvider<'m, 'p>: Sync
where
    'p: 'm,
{
    fn env(&self) -> &'m diodor_eval::Environment<'m, 'p>;
    fn native(&self) -> diodor_values::Native<'m>;
    fn invariant_plan(&self) -> &crate::invariant_plan::InvariantPlan<'m, 'p>;
    fn constraint_plan(&self) -> &crate::invariant_plan::InvariantPlan<'m, 'p>;
    fn is_reference(&self) -> bool;
    fn has_action_props(&self) -> bool;
    fn next_owner(&self) -> diodor_model::DeclarationId;
    fn resolve_action(&self, raw: relation::Action<'_>) -> Action;
    fn format_effect(
        &self,
        effect: relation::Effect<'_>,
        owner: diodor_model::DeclarationId,
    ) -> String;
    fn format_site(
        &self,
        owner: diodor_model::DeclarationId,
        span: diodor_syntax::Span,
    ) -> diodor_model::Location;
    fn map_next_failure(
        &self,
        failure: relation::Failure<'_>,
    ) -> diodor_search::ProviderError<Diagnostic>;
}

impl<'m, 'p> FastProvider<'m, 'p> for ConfiguredProvider<'m, '_, 'p, '_, '_> {
    #[inline]
    fn env(&self) -> &'m diodor_eval::Environment<'m, 'p> {
        self.model.environment()
    }
    #[inline]
    fn native(&self) -> diodor_values::Native<'m> {
        self.native
    }
    #[inline]
    fn invariant_plan(&self) -> &crate::invariant_plan::InvariantPlan<'m, 'p> {
        &self.invariant_plan
    }
    #[inline]
    fn constraint_plan(&self) -> &crate::invariant_plan::InvariantPlan<'m, 'p> {
        &self.constraint_plan
    }
    #[inline]
    fn is_reference(&self) -> bool {
        self.reference_mode
    }
    #[inline]
    fn has_action_props(&self) -> bool {
        self.has_action_properties()
    }
    #[inline]
    fn next_owner(&self) -> diodor_model::DeclarationId {
        self.next_owner
    }
    #[inline]
    fn resolve_action(&self, raw: relation::Action<'_>) -> Action {
        self.action(raw)
    }
    #[inline]
    fn format_effect(
        &self,
        effect: relation::Effect<'_>,
        owner: diodor_model::DeclarationId,
    ) -> String {
        self.effect(effect, owner)
    }
    #[inline]
    fn format_site(
        &self,
        owner: diodor_model::DeclarationId,
        span: diodor_syntax::Span,
    ) -> diodor_model::Location {
        self.site(owner, span)
    }
    #[inline]
    fn map_next_failure(
        &self,
        failure: relation::Failure<'_>,
    ) -> diodor_search::ProviderError<Diagnostic> {
        self.next_failure(failure)
    }
}

pub(super) enum HoistedPackedParent<'a> {
    None,
    Fp128(
        &'a FramePacker,
        diodor_search::StateId,
        diodor_search::ParentSlotHashes128<'a>,
    ),
    Exact(&'a FramePacker, diodor_search::StateId, u64, &'a [u64]),
}

pub(super) struct FastNextCtx<'a, P> {
    pub(super) provider: &'a P,
    pub(super) actions: &'a [Option<Action>],
    pub(super) state: &'a State,
    pub(super) parent_slots: &'a [Option<diodor_values::Value>],
    pub(super) packed_row: Option<(u64, &'a [u8])>,
    pub(super) hoisted_packer: HoistedPackedParent<'a>,
    pub(super) needs_prior_action: bool,
    pub(super) online: Option<&'a OnlineEdgelessState>,
    pub(super) search_epoch: u64,
    pub(super) p_holds: Option<bool>,
    pub(super) constraint_read_mask: u64,
}

impl<'a, P> FastNextCtx<'a, P> {
    #[inline]
    pub(super) const fn with_hoisted_packer<'b>(
        &self,
        hoisted_packer: HoistedPackedParent<'b>,
    ) -> FastNextCtx<'b, P>
    where
        'a: 'b,
    {
        FastNextCtx {
            provider: self.provider,
            actions: self.actions,
            state: self.state,
            parent_slots: self.parent_slots,
            packed_row: self.packed_row,
            hoisted_packer,
            needs_prior_action: self.needs_prior_action,
            online: self.online,
            search_epoch: self.search_epoch,
            p_holds: self.p_holds,
            constraint_read_mask: self.constraint_read_mask,
        }
    }
}

pub(super) struct FastNextRunState {
    pub(super) parent_cache: Option<Box<ParentHashCache>>,
    pub(super) fp_hi_cache: Option<Box<ParentHashCache>>,
    pub(super) scratch: Option<State>,
    pub(super) swap_buf: Vec<(usize, diodor_values::Value)>,
    pub(super) row_buf_u8: [u8; 64],
    pub(super) row_buf_u32: [u32; 64],
    pub(super) fair_cleared: bool,
    pub(super) active_group: Option<ActivePriorGroup>,
}

#[inline]
pub(super) fn handle_direct_event<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    event: relation::DirectEvent<'_, '_>,
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    match event {
        relation::DirectEvent::GroupBegin {
            group_id,
            key_slots,
            excluded_slots,
            min_ordinal,
            max_ordinal,
            skip,
        } => handle_group_begin(
            (ctx.search_epoch, group_id, min_ordinal, max_ordinal),
            (ctx.needs_prior_action, ctx.online),
            (ctx.parent_slots, key_slots, excluded_slots),
            ctx.packed_row,
            run,
            skip,
            sink,
        ),
        relation::DirectEvent::GroupEnd {
            group_id,
            key_slots,
            excluded_slots,
        } => {
            handle_group_end(
                (ctx.search_epoch, group_id),
                (ctx.parent_slots, key_slots, excluded_slots),
                ctx.packed_row,
                run,
                sink,
            );
            ControlFlow::Continue(())
        }
        relation::DirectEvent::Delta { updates, action } => {
            handle_delta_event(ctx, updates, action, run, pack_ptr_cache, sink)
        }
        relation::DirectEvent::Candidate(candidate) => {
            if let Some(g) = &mut run.active_group {
                g.all_known_prior = false;
            }
            invalidate_online_if_fair(ctx.online, candidate.action.ordinal);
            let resolved = resolve_compiled_action(ctx.provider, ctx.actions, candidate.action);
            sink.emit(diodor_search::FastNextEvent::Candidate(Transition {
                target: candidate.state.clone(),
                action: resolved,
            }))
        }
        relation::DirectEvent::Effect(effect) => {
            if let Some(g) = &mut run.active_group {
                g.all_known_prior = false;
            }
            sink.emit(diodor_search::FastNextEvent::Effect(
                ctx.provider
                    .format_effect(effect, ctx.provider.next_owner()),
            ))
        }
    }
}

#[inline]
pub(super) fn swap_with_updates(
    buf: &mut State,
    updates: &[(usize, diodor_values::Value)],
    dirty_mask: Option<u64>,
    swap_buf: &mut Vec<(usize, diodor_values::Value)>,
) -> bool {
    let restoring = !swap_buf.is_empty();
    if !restoring {
        swap_buf.extend_from_slice(updates);
    }
    let ok = match dirty_mask {
        Some(mask) => buf.swap_slots_with_dirty(swap_buf, mask),
        None => buf.swap_slots(swap_buf),
    };
    if restoring || !ok {
        swap_buf.clear();
    }
    ok
}

#[inline]
fn try_packed_delta_dedup<P>(
    ctx: &FastNextCtx<'_, P>,
    action: relation::Action<'_>,
    updates: &[(usize, diodor_values::Value)],
    swap_buf: &mut Vec<(usize, diodor_values::Value)>,
    (hash, dirty_mask, dirty_hashes): (u64, u64, &[u64]),
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> diodor_search::PackedDeltaOutcome {
    let action_ordinal = ctx
        .actions
        .get(action.ordinal)
        .and_then(Option::as_ref)
        .and_then(|_| u32::try_from(action.ordinal).ok());
    let outcome =
        sink.try_dedup_same_layer_packed(hash, dirty_mask, action_ordinal, &mut |op| match op {
            diodor_search::PackedDeltaOp::PackRow(packer_any, parent_id, row_buf) => {
                packer_any.downcast_ref::<FramePacker>().is_some_and(|p| {
                    p.try_pack_updates(parent_id, updates, dirty_hashes, row_buf, pack_ptr_cache)
                })
            }
            diodor_search::PackedDeltaOp::PackRowU8(
                packer_any,
                parent_id,
                row_buf,
                actual_dirty,
            ) => packer_any
                .downcast_ref::<FramePacker>()
                .and_then(|p| {
                    p.try_pack_updates_u8(parent_id, updates, dirty_hashes, row_buf, pack_ptr_cache)
                })
                .is_some_and(|mask| {
                    *actual_dirty = mask;
                    true
                }),
            diodor_search::PackedDeltaOp::Swap(buf) => {
                swap_with_updates(buf, updates, Some(dirty_mask), swap_buf)
            }
        });
    swap_buf.clear();
    outcome
}

#[inline]
fn compute_delta_hash(
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    dirty_hashes: &mut [u64; UPDATE_HASH_CAP],
    run: &mut FastNextRunState,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> (u64, u64) {
    if let Some((parent_hash, cached)) = sink.parent_slot_hashes()
        && cached.len() == parent_slots.len()
    {
        delta_hash_from_slice(parent_hash, cached, parent_slots, updates, dirty_hashes)
    } else {
        let cache = run
            .parent_cache
            .get_or_insert_with(|| Box::new(ParentHashCache::from_slots(parent_slots)));
        cache.delta_hash_with_dirty(parent_slots, updates, dirty_hashes)
    }
}

#[inline]
const fn handle_packed_delta_outcome(
    outcome: diodor_search::PackedDeltaOutcome,
    active_group: &mut Option<ActivePriorGroup>,
) -> Option<ControlFlow<()>> {
    match outcome {
        diodor_search::PackedDeltaOutcome::KnownPrior => {
            if let Some(g) = active_group {
                g.count += 1;
            }
            Some(ControlFlow::Continue(()))
        }
        diodor_search::PackedDeltaOutcome::HandledOther => {
            if let Some(g) = active_group {
                g.all_known_prior = false;
            }
            Some(ControlFlow::Continue(()))
        }
        diodor_search::PackedDeltaOutcome::Stop => {
            if let Some(g) = active_group {
                g.all_known_prior = false;
            }
            Some(ControlFlow::Break(()))
        }
        diodor_search::PackedDeltaOutcome::NotHandled => None,
    }
}

enum FusedPackedResult {
    /// Did not invoke the sink (packer absent or value not yet in `u8` dict).
    NotApplicable,
    /// Invoked `try_dedup_same_layer_packed` and handled the candidate completely.
    Handled(ControlFlow<()>),
    /// Invoked `try_dedup_same_layer_packed`, which returned `NotHandled`
    /// (for example an invariant violation recorded in `pending_packed_win`).
    /// Must NOT re-invoke `try_packed_delta_dedup`; proceed straight to
    /// `probe_delta_prior` / `UnseenDirect` with `(hash, dirty_mask)`.
    FallbackToDirect(u64, u64),
}

#[inline]
fn pack_fused_delta_row<P>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> (bool, FusedPackOutcome) {
    let (packer, parent_id, parent_hash, slot_hashes) =
        if let HoistedPackedParent::Exact(packer, parent_id, parent_hash, slot_hashes) =
            ctx.hoisted_packer
        {
            (packer, parent_id, parent_hash, slot_hashes)
        } else {
            let Some((packer_any, parent_id, parent_hash, slot_hashes)) =
                sink.packed_parent_hashes()
            else {
                return (false, FusedPackOutcome::NotApplicable);
            };
            let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
                return (false, FusedPackOutcome::NotApplicable);
            };
            (packer, parent_id, parent_hash, slot_hashes)
        };
    if packer.is_u8() {
        (
            true,
            packer.try_hash_and_pack_row_u8(
                parent_id,
                (parent_hash, slot_hashes),
                ctx.parent_slots,
                updates,
                &mut run.row_buf_u8,
                pack_ptr_cache,
            ),
        )
    } else {
        (
            false,
            packer.try_hash_and_pack_row_u32(
                parent_id,
                (parent_hash, slot_hashes),
                ctx.parent_slots,
                updates,
                &mut run.row_buf_u32,
                pack_ptr_cache,
            ),
        )
    }
}

#[inline]
fn try_fused_packed_delta<P>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    action: relation::Action<'_>,
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> FusedPackedResult {
    let (is_u8, outcome) = pack_fused_delta_row(ctx, updates, run, pack_ptr_cache, sink);
    let (hash, changed_mask, row_len) = match outcome {
        FusedPackOutcome::Packed {
            hash,
            changed_mask,
            row_len,
        } => (hash, changed_mask, row_len),
        FusedPackOutcome::MissingDict { hash, dirty_mask } => {
            return FusedPackedResult::FallbackToDirect(hash, dirty_mask);
        }
        FusedPackOutcome::NotApplicable => return FusedPackedResult::NotApplicable,
    };
    if changed_mask == 0 {
        if let Some(g) = &mut run.active_group {
            g.count += 1;
        }
        return FusedPackedResult::Handled(
            sink.emit(diodor_search::FastNextEvent::KnownPriorCount),
        );
    }
    let action_ordinal = ctx
        .actions
        .get(action.ordinal)
        .and_then(Option::as_ref)
        .and_then(|_| u32::try_from(action.ordinal).ok());
    let outcome = if is_u8 {
        sink.try_dedup_packed_u8(
            hash,
            changed_mask,
            action_ordinal,
            &run.row_buf_u8[..row_len],
            &mut |buf| swap_with_updates(buf, updates, None, &mut run.swap_buf),
        )
    } else {
        sink.try_dedup_packed_u32(
            hash,
            changed_mask,
            action_ordinal,
            &run.row_buf_u32[..row_len],
            &mut |buf| swap_with_updates(buf, updates, None, &mut run.swap_buf),
        )
    };
    run.swap_buf.clear();
    if let Some(flow) = handle_packed_delta_outcome(outcome, &mut run.active_group) {
        FusedPackedResult::Handled(flow)
    } else {
        let mut updated_mask = 0_u64;
        for &(slot, _) in updates {
            updated_mask |= 1_u64 << slot;
        }
        FusedPackedResult::FallbackToDirect(hash, updated_mask)
    }
}

pub(super) fn prove_delta_invariants_cached<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
) -> bool {
    let plan = provider.invariant_plan();
    if plan.checks.is_empty() {
        return true;
    }
    if updated_mask == u64::MAX {
        return false;
    }
    if plan
        .all_read_mask
        .is_some_and(|mask| (mask & updated_mask) == 0)
    {
        return true;
    }
    let get = |slot: usize| {
        updates
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
            .or_else(|| parent_slots.get(slot).and_then(Option::as_ref))
    };
    let check_one = |check: &crate::invariant_plan::PlannedCheck<'_, '_>| {
        prove_single_packed_check_from_parent(
            check,
            &[],
            Some(parent_slots),
            get,
            provider.native(),
            None,
        )
    };
    if let Some(mut affected) = plan.affected_checks_mask(updated_mask) {
        while affected != 0 {
            let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
            affected &= affected - 1;
            if !check_one(&plan.checks[idx]) {
                return false;
            }
        }
        return true;
    }
    for check in &plan.checks {
        let Some(mask) = check.read_mask else {
            return false;
        };
        if (mask & updated_mask) != 0 && !check_one(check) {
            return false;
        }
    }
    true
}

pub(super) fn prove_delta_invariants<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
) -> bool {
    let plan = provider.invariant_plan();
    if plan.checks.is_empty() {
        return true;
    }
    if updated_mask == u64::MAX {
        return false;
    }
    if plan
        .all_read_mask
        .is_some_and(|mask| (mask & updated_mask) == 0)
    {
        return true;
    }
    let get = |slot: usize| {
        updates
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
            .or_else(|| parent_slots.get(slot).and_then(Option::as_ref))
    };
    if let Some(mut affected) = plan.affected_checks_mask(updated_mask) {
        while affected != 0 {
            let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
            affected &= affected - 1;
            let check = &plan.checks[idx];
            if !prove_single_packed_check(check, &[], get, provider.native(), None) {
                return false;
            }
        }
        return true;
    }
    for check in &plan.checks {
        let Some(mask) = check.read_mask else {
            return false;
        };
        if (mask & updated_mask) != 0
            && !prove_single_packed_check(check, &[], get, provider.native(), None)
        {
            return false;
        }
    }
    true
}

fn try_emit_delta_constraint_candidate<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    action: relation::Action<'_>,
    active_group: &mut Option<ActivePriorGroup>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    if ctx.constraint_read_mask == 0 {
        return None;
    }
    let mut updated_mask = 0_u64;
    for &(slot, _) in updates {
        if slot < 64 {
            updated_mask |= 1_u64 << slot;
        } else {
            updated_mask = u64::MAX;
            break;
        }
    }
    if (updated_mask & ctx.constraint_read_mask) == 0 {
        return None;
    }
    let verdict = eval_delta_constraints(ctx.provider, ctx.parent_slots, updates, updated_mask);
    if verdict == Some(true) {
        return None;
    }
    if let Some(g) = active_group {
        g.all_known_prior = false;
    }
    if verdict == Some(false)
        && !ctx.provider.is_reference()
        && !ctx.provider.has_action_props()
        && prove_delta_invariants(ctx.provider, ctx.parent_slots, updates, updated_mask)
    {
        let event = if sink.is_fingerprint_mode() {
            diodor_search::FastNextEvent::ConstraintRejected
        } else {
            diodor_search::FastNextEvent::KnownPriorCount
        };
        return Some(sink.emit(event));
    }
    let target = ctx.state.clone_with_updates_masked(updates, updated_mask);
    Some(
        sink.emit(diodor_search::FastNextEvent::Candidate(Transition {
            target,
            action: resolve_compiled_action(ctx.provider, ctx.actions, action),
        })),
    )
}

#[inline]
fn slot_old_fp128(
    slot: usize,
    slot_lo: &[u64],
    slot_hi: &[u64],
    parent_slots: &[Option<diodor_values::Value>],
) -> (u64, u64) {
    if let (Some(&clo), Some(&chi)) = (slot_lo.get(slot), slot_hi.get(slot)) {
        (clo, chi)
    } else if let Some(old_val) = parent_slots[slot].as_ref() {
        let old_raw = diodor_values::fast_hash_value(old_val);
        (
            mix_slot_hash(slot, old_raw),
            mix_slot_hash_hi(slot, mix_raw_hash_hi(old_raw)),
        )
    } else {
        (0, 0)
    }
}

#[inline]
fn apply_fp128_slot_update(
    (lo, hi): &mut (u64, u64),
    (slot_lo, slot_hi): (&[u64], &[u64]),
    parent_slots: &[Option<diodor_values::Value>],
    slot: usize,
    new_val: &diodor_values::Value,
) -> Option<u64> {
    if let Some(prev) = parent_slots[slot].as_ref()
        && (if new_val.is_arc_backed() {
            prev.ptr_eq(new_val)
        } else {
            prev.same_representation(new_val)
        })
    {
        return None;
    }
    let raw = diodor_values::fast_hash_value(new_val);
    let (old_lo, old_hi) = slot_old_fp128(slot, slot_lo, slot_hi, parent_slots);
    let new_lo = mix_slot_hash(slot, raw);
    let new_hi = mix_slot_hash_hi(slot, mix_raw_hash_hi(raw));
    if new_lo == old_lo && new_hi == old_hi {
        return None;
    }
    *lo = lo.wrapping_sub(old_lo).wrapping_add(new_lo);
    *hi = hi.wrapping_sub(old_hi).wrapping_add(new_hi);
    Some(raw)
}

#[inline]
fn delta_fp128_from_slices(
    (parent_lo, slot_lo, parent_hi, slot_hi): (u64, &[u64], u64, &[u64]),
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
) -> (u64, u64, u64, (usize, u64)) {
    let small_frame = parent_slots.len() < 64;
    let mut acc = (parent_lo, parent_hi);
    if let [(slot, new_val)] = updates {
        let raw =
            apply_fp128_slot_update(&mut acc, (slot_lo, slot_hi), parent_slots, *slot, new_val);
        let mask = raw.map_or(0, |_| {
            if small_frame {
                1_u64 << *slot
            } else {
                u64::MAX
            }
        });
        return (acc.0, acc.1, mask, (*slot, raw.unwrap_or(0)));
    }
    let mut dirty_mask = 0_u64;
    let mut last = (usize::MAX, 0_u64);
    for &(slot, ref new_val) in updates {
        if let Some(raw) =
            apply_fp128_slot_update(&mut acc, (slot_lo, slot_hi), parent_slots, slot, new_val)
        {
            last = (slot, raw);
            dirty_mask = if small_frame {
                dirty_mask | (1_u64 << slot)
            } else {
                u64::MAX
            };
        }
    }
    (acc.0, acc.1, dirty_mask, last)
}

fn ensure_fp128_caches(parent_slots: &[Option<diodor_values::Value>], run: &mut FastNextRunState) {
    if run.parent_cache.is_some() && run.fp_hi_cache.is_some() {
        return;
    }
    let mut lo_sum = 0_u64;
    let mut hi_sum = 0_u64;
    let mut slot_lo = [0_u64; INLINE_SLOT_HASH_CAP];
    let mut slot_hi = [0_u64; INLINE_SLOT_HASH_CAP];
    let cached_len = parent_slots.len().min(INLINE_SLOT_HASH_CAP);
    for (slot, val) in parent_slots.iter().enumerate() {
        if let Some(v) = val {
            let raw = diodor_values::fast_hash_value(v);
            let mlo = mix_slot_hash(slot, raw);
            let mhi = mix_slot_hash_hi(slot, mix_raw_hash_hi(raw));
            if slot < INLINE_SLOT_HASH_CAP {
                slot_lo[slot] = mlo;
                slot_hi[slot] = mhi;
            }
            lo_sum = lo_sum.wrapping_add(mlo);
            hi_sum = hi_sum.wrapping_add(mhi);
        }
    }
    run.parent_cache = Some(Box::new(ParentHashCache {
        parent_hash: lo_sum,
        slot_hashes: slot_lo,
        cached_len,
    }));
    run.fp_hi_cache = Some(Box::new(ParentHashCache {
        parent_hash: hi_sum,
        slot_hashes: slot_hi,
        cached_len,
    }));
}

fn prepare_hybrid_fp128_with_packer<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    (packer, parent_id, parent_view): (
        &FramePacker,
        diodor_search::StateId,
        Option<crate::packed::FrontierParentRow<'_>>,
    ),
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    last_raw: (usize, u64),
    (row_buf_u8, row_buf_u32, pack_ptr_cache): (
        &mut [u8; 64],
        &mut [u32; 64],
        &mut Vec<Option<PackPtrEntry>>,
    ),
) -> Option<(u64, usize, bool, bool)> {
    if !packer.is_u8_or_hybrid() {
        return None;
    }
    if packer.is_u16_rows() {
        let (changed_mask, row_len) = packer.try_pack_hybrid_row_u32(
            (parent_id, parent_view),
            parent_slots,
            updates,
            last_raw,
            row_buf_u32,
            pack_ptr_cache,
        )?;
        if !prove_hybrid_u32_invariants(
            provider,
            packer,
            &row_buf_u32[..row_len],
            parent_slots,
            updates,
            changed_mask,
        ) {
            return None;
        }
        return Some((changed_mask, row_len, true, packer.has_raw_slot()));
    }
    let (changed_mask, row_len) = packer.try_pack_hybrid_row_only(
        parent_id,
        parent_view,
        parent_slots,
        updates,
        row_buf_u8,
        pack_ptr_cache,
    )?;
    if !prove_hybrid_u8_invariants(
        provider,
        packer,
        &row_buf_u8[..row_len],
        parent_slots,
        updates,
        changed_mask,
    ) {
        return None;
    }
    Some((changed_mask, row_len, false, packer.has_raw_slot()))
}

pub(super) fn prepare_hybrid_fp128_admission<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    (row_buf_u8, row_buf_u32, pack_ptr_cache): (
        &mut [u8; 64],
        &mut [u32; 64],
        &mut Vec<Option<PackPtrEntry>>,
    ),
    sink: &dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<(u64, usize, bool, bool)> {
    let (packer_any, parent_id, _) = sink.packed_parent_hashes128()?;
    let packer = packer_any.downcast_ref::<FramePacker>()?;
    let parent_view = packer.frontier_parent_row(parent_id);
    prepare_hybrid_fp128_with_packer(
        provider,
        (packer, parent_id, parent_view),
        parent_slots,
        updates,
        (usize::MAX, 0),
        (row_buf_u8, row_buf_u32, pack_ptr_cache),
    )
}

fn commit_hybrid_fp128_with_packer(
    hoisted: Option<(
        &FramePacker,
        diodor_search::StateId,
        Option<crate::packed::FrontierParentRow<'_>>,
    )>,
    (changed_mask, row_len, is_u16, has_raw): (u64, usize, bool, bool),
    (row_buf_u8, row_buf_u32): (&[u8; 64], &[u32; 64]),
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    hash_for: impl FnMut(usize, &diodor_values::Value) -> u64 + Copy,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if is_u16 {
        let row_slice = &row_buf_u32[..row_len];
        if !has_raw && row_len <= 64 {
            let mut row_u16 = [0_u16; 64];
            for (dst, &src) in row_u16.iter_mut().zip(row_slice.iter()) {
                *dst = u16::try_from(src).unwrap_or(0);
            }
            return sink.admit_fp128_packed_u16(&row_u16[..row_len]);
        }
        return sink.admit_fp128_hybrid(&mut |packer_any, parent_id, slot| {
            let resolved = hoisted.or_else(|| {
                packer_any
                    .downcast_ref::<FramePacker>()
                    .map(|p| (p, parent_id, p.frontier_parent_row(parent_id)))
            });
            if let Some((packer, pid, view)) = resolved {
                HybridFrontierChunk::push_from_delta_u32(
                    slot,
                    (packer, pid, view),
                    row_slice,
                    parent_slots,
                    updates,
                    changed_mask,
                    hash_for,
                );
            }
            false
        });
    }
    let row_slice = &row_buf_u8[..row_len];
    if !has_raw {
        return sink.admit_fp128_packed_u8(row_slice);
    }
    sink.admit_fp128_hybrid(&mut |packer_any, parent_id, slot| {
        let resolved = hoisted.or_else(|| {
            packer_any
                .downcast_ref::<FramePacker>()
                .map(|p| (p, parent_id, p.frontier_parent_row(parent_id)))
        });
        if let Some((packer, pid, view)) = resolved {
            HybridFrontierChunk::push_from_delta_u8(
                slot,
                (packer, pid, view),
                row_slice,
                parent_slots,
                updates,
                changed_mask,
                hash_for,
            );
        }
        false
    })
}

pub(super) fn commit_hybrid_fp128_admission(
    meta: (u64, usize, bool, bool),
    row_bufs: (&[u8; 64], &[u32; 64]),
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    hash_for: impl FnMut(usize, &diodor_values::Value) -> u64 + Copy,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    commit_hybrid_fp128_with_packer(None, meta, row_bufs, parent_slots, updates, hash_for, sink)
}

fn try_admit_fp128_hybrid<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    last_raw: (usize, u64),
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let hoisted = match ctx.hoisted_packer {
        HoistedPackedParent::Fp128(p, pid, _) => Some((p, pid, p.frontier_parent_row(pid))),
        _ => None,
    };
    let meta = if let Some(triple) = hoisted {
        prepare_hybrid_fp128_with_packer(
            ctx.provider,
            triple,
            ctx.parent_slots,
            updates,
            last_raw,
            (&mut run.row_buf_u8, &mut run.row_buf_u32, pack_ptr_cache),
        )?
    } else {
        prepare_hybrid_fp128_admission(
            ctx.provider,
            ctx.parent_slots,
            updates,
            (&mut run.row_buf_u8, &mut run.row_buf_u32, pack_ptr_cache),
            sink,
        )?
    };
    let hash_for = move |slot: usize, val: &diodor_values::Value| {
        if slot == last_raw.0 {
            last_raw.1
        } else {
            diodor_values::fast_hash_value(val)
        }
    };
    Some(commit_hybrid_fp128_with_packer(
        hoisted,
        meta,
        (&run.row_buf_u8, &run.row_buf_u32),
        ctx.parent_slots,
        updates,
        hash_for,
        sink,
    ))
}

pub(super) fn try_admit_fp128_sparse(
    hoisted: Option<(&FramePacker, diodor_search::StateId)>,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    last_raw: (usize, u64),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    let eligible = if let Some((p, pid)) = hoisted {
        p.is_u8_or_hybrid() && u32::try_from(pid.index()).is_ok()
    } else {
        sink.packed_parent_hashes128().is_some_and(|(pa, pid, _)| {
            pa.downcast_ref::<FramePacker>()
                .is_some_and(FramePacker::is_u8_or_hybrid)
                && u32::try_from(pid.index()).is_ok()
        })
    };
    if !eligible || parent_slots.len() > usize::from(u16::MAX) {
        return None;
    }
    Some(
        sink.admit_fp128_hybrid(&mut |_packer_any, parent_id, slot| {
            HybridFrontierChunk::push_sparse_patch(
                slot,
                parent_id,
                parent_slots,
                updates,
                last_raw,
            );
            true
        }),
    )
}

fn admit_fp128_unseen_delta<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    (dirty_mask, last_raw): (u64, (usize, u64)),
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if let Some(g) = &mut run.active_group {
        g.all_known_prior = false;
    }
    if let Some(flow) = try_admit_fp128_hybrid(ctx, updates, last_raw, run, pack_ptr_cache, sink) {
        return flow;
    }
    let inv_proved = !ctx.provider.is_reference()
        && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check
        && prove_delta_invariants_cached(ctx.provider, ctx.parent_slots, updates, dirty_mask);
    if inv_proved {
        let hoisted = match ctx.hoisted_packer {
            HoistedPackedParent::Fp128(p, pid, _) => Some((p, pid)),
            _ => None,
        };
        if let Some(flow) =
            try_admit_fp128_sparse(hoisted, ctx.parent_slots, updates, last_raw, sink)
        {
            return flow;
        }
    }
    let target = ctx.state.clone_with_updates(updates);
    sink.admit_fp128_state(target, inv_proved)
}

fn try_fp128_delta<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    _action: relation::Action<'_>,
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Option<ControlFlow<()>> {
    if !sink.is_fingerprint_mode() || ctx.provider.has_action_props() {
        return None;
    }
    let cached_opt = match ctx.hoisted_packer {
        HoistedPackedParent::Fp128(_, _, hashes128) => Some(hashes128),
        _ => sink.parent_slot_hashes128(),
    };
    let (lo, hi, dirty_mask, last_raw) = if let Some(cached) = cached_opt
        && cached.1.len() == ctx.parent_slots.len()
        && cached.3.len() == ctx.parent_slots.len()
    {
        delta_fp128_from_slices(cached, ctx.parent_slots, updates)
    } else {
        ensure_fp128_caches(ctx.parent_slots, run);
        let lo_c = run.parent_cache.as_ref()?;
        let hi_c = run.fp_hi_cache.as_ref()?;
        delta_fp128_from_slices(
            (
                lo_c.parent_hash,
                &lo_c.slot_hashes[..lo_c.cached_len],
                hi_c.parent_hash,
                &hi_c.slot_hashes[..hi_c.cached_len],
            ),
            ctx.parent_slots,
            updates,
        )
    };
    if dirty_mask == 0 {
        if let Some(g) = &mut run.active_group {
            g.count += 1;
        }
        return Some(sink.emit(diodor_search::FastNextEvent::KnownPriorCount));
    }
    let fp = (u128::from(hi) << 64) | u128::from(lo);
    if sink.probe_fp128_or_count(fp)? {
        if let Some(g) = &mut run.active_group {
            g.count += 1;
        }
        return Some(ControlFlow::Continue(()));
    }
    Some(admit_fp128_unseen_delta(
        ctx,
        updates,
        (dirty_mask, last_raw),
        run,
        pack_ptr_cache,
        sink,
    ))
}

pub(super) fn handle_delta_event<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    action: relation::Action<'_>,
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if let Some(flow) =
        try_emit_delta_constraint_candidate(ctx, updates, action, &mut run.active_group, sink)
            .or_else(|| try_fp128_delta(ctx, updates, action, run, pack_ptr_cache, sink))
    {
        return flow;
    }
    check_online_delta(
        ctx.online,
        ctx.p_holds,
        action.ordinal,
        updates,
        &mut run.fair_cleared,
        &mut run.active_group,
    );
    let (hash, dirty_mask) =
        match resolve_delta_hash_and_packed(ctx, updates, action, run, pack_ptr_cache, sink) {
            ControlFlow::Break(flow) => return flow,
            ControlFlow::Continue(pair) => pair,
        };
    if let Some(id) = probe_delta_prior(
        sink,
        (hash, dirty_mask),
        ctx.state,
        ctx.parent_slots,
        updates,
        &mut run.scratch,
        &mut run.swap_buf,
    ) {
        return emit_known_prior_delta(ctx, action, id, &mut run.active_group, sink);
    }
    if let Some(g) = &mut run.active_group {
        g.all_known_prior = false;
    }
    let target = ctx.state.clone_with_updates_masked(updates, dirty_mask);
    sink.emit(diodor_search::FastNextEvent::UnseenDirect {
        edge: Transition {
            target,
            action: resolve_compiled_action(ctx.provider, ctx.actions, action),
        },
        hash,
    })
}

fn resolve_delta_hash_and_packed<P>(
    ctx: &FastNextCtx<'_, P>,
    updates: &[(usize, diodor_values::Value)],
    action: relation::Action<'_>,
    run: &mut FastNextRunState,
    pack_ptr_cache: &mut Vec<Option<PackPtrEntry>>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<ControlFlow<()>, (u64, u64)> {
    if ctx.needs_prior_action {
        let mut dirty_hashes = [0_u64; UPDATE_HASH_CAP];
        return ControlFlow::Continue(compute_delta_hash(
            ctx.parent_slots,
            updates,
            &mut dirty_hashes,
            run,
            sink,
        ));
    }
    match try_fused_packed_delta(ctx, updates, action, run, pack_ptr_cache, sink) {
        FusedPackedResult::Handled(flow) => ControlFlow::Break(flow),
        FusedPackedResult::FallbackToDirect(h, mask) => ControlFlow::Continue((h, mask)),
        FusedPackedResult::NotApplicable => {
            let mut dirty_hashes = [0_u64; UPDATE_HASH_CAP];
            let (h, mask) =
                compute_delta_hash(ctx.parent_slots, updates, &mut dirty_hashes, run, sink);
            let dirty_hash_slice = &dirty_hashes[..updates.len().min(UPDATE_HASH_CAP)];
            let outcome = try_packed_delta_dedup(
                ctx,
                action,
                updates,
                &mut run.swap_buf,
                (h, mask, dirty_hash_slice),
                pack_ptr_cache,
                sink,
            );
            if let Some(flow) = handle_packed_delta_outcome(outcome, &mut run.active_group) {
                return ControlFlow::Break(flow);
            }
            ControlFlow::Continue((h, mask))
        }
    }
}

#[inline]
fn emit_known_prior_delta<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    ctx: &FastNextCtx<'_, P>,
    action: relation::Action<'_>,
    id: diodor_search::StateId,
    active_group: &mut Option<ActivePriorGroup>,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> ControlFlow<()> {
    if let Some(g) = active_group {
        g.count += 1;
    }
    sink.emit(if ctx.needs_prior_action {
        diodor_search::FastNextEvent::KnownPrior {
            id,
            action: resolve_compiled_action(ctx.provider, ctx.actions, action),
        }
    } else {
        diodor_search::FastNextEvent::KnownPriorCount
    })
}

fn probe_delta_prior(
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
    (hash, dirty_mask): (u64, u64),
    parent: &State,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    scratch: &mut Option<State>,
    swap_buf: &mut Vec<(usize, diodor_values::Value)>,
) -> Option<diodor_search::StateId> {
    if let Some(hit) = sink.probe_prior_dense(hash, &mut |canonical| {
        slots_equal_delta(parent_slots, updates, canonical)
    }) {
        return hit;
    }
    let packed_hit = sink.probe_prior_packed(hash, dirty_mask, &mut |buf| {
        swap_with_updates(buf, updates, None, swap_buf)
    });
    swap_buf.clear();
    if let Some(hit) = packed_hit {
        return hit;
    }
    if !sink.may_have_prior(hash) {
        return None;
    }
    let probe = scratch.get_or_insert_with(|| parent.clone_unique());
    swap_buf.clear();
    swap_buf.extend_from_slice(updates);
    if !probe.swap_slots(swap_buf) {
        swap_buf.clear();
        return None;
    }
    let hit = sink.probe_prior(hash, probe);
    probe.swap_slots(swap_buf);
    swap_buf.clear();
    hit
}

#[inline]
fn slots_equal_delta(
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    canonical: &State,
) -> bool {
    let Some(canon_slots) = canonical.compact_slots() else {
        return false;
    };
    if parent_slots.len() != canon_slots.len() {
        return false;
    }
    let mut dirty_mask = 0_u64;
    for &(slot, ref new_val) in updates {
        if slot < 64 {
            dirty_mask |= 1_u64 << slot;
        }
        let Some(c_val) = canon_slots.get(slot).and_then(Option::as_ref) else {
            return false;
        };
        if !diodor_values::equal_value(new_val, c_val) {
            return false;
        }
    }
    for (slot, (p_val, c_val)) in parent_slots.iter().zip(canon_slots.iter()).enumerate() {
        if (slot < 64 && (dirty_mask & (1_u64 << slot)) != 0)
            || (slot >= 64 && updates.iter().any(|(s, _)| *s == slot))
        {
            continue;
        }
        match (p_val, c_val) {
            (Some(a), Some(b)) if diodor_values::equal_value(a, b) => {}
            (None, None) => {}
            _ => return false,
        }
    }
    true
}

#[inline]
pub(super) fn can_fast_next(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    state: &State,
) -> bool {
    provider.model_fast_next_eligible
        && !provider.has_action_properties()
        && state.is_complete_for(provider.model.environment())
}

#[inline]
pub(super) fn online_p_holds(
    online: Option<&OnlineEdgelessState>,
    parent_slots: &[Option<diodor_values::Value>],
) -> Option<bool> {
    let o = online?;
    parent_slots
        .get(o.p_slot)
        .and_then(Option::as_ref)
        .and_then(diodor_values::Value::as_bool)
}

#[inline]
pub(super) fn check_online_delta(
    online: Option<&OnlineEdgelessState>,
    p_holds: Option<bool>,
    ordinal: usize,
    updates: &[(usize, diodor_values::Value)],
    fair_cleared: &mut bool,
    active_group: &mut Option<ActivePriorGroup>,
) {
    if online.is_some_and(|o| {
        ordinal == o.fair_action_ordinal
            && p_holds == Some(true)
            && updates
                .iter()
                .rev()
                .find(|(slot, _)| *slot == o.p_slot)
                .is_some_and(|(_, val)| val.as_bool() == Some(false))
    }) {
        *fair_cleared = true;
        if let Some(g) = active_group {
            g.fair_cleared = true;
        }
    }
}

#[inline]
pub(super) fn invalidate_online_if_fair(online: Option<&OnlineEdgelessState>, ordinal: usize) {
    if let Some(o) = online
        && ordinal == o.fair_action_ordinal
    {
        o.still_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn flush_online_checked_batch(o: &OnlineEdgelessState) {
    crate::worker_caches::with(|caches| {
        let cell = &caches.online_checked_batch;
        let (id, count) = cell.get();
        if id == o.id && count > 0 {
            o.checked_states
                .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
            cell.set((id, 0));
        }
    });
}

#[inline]
pub(super) fn finish_online_parent<E>(
    online: Option<&OnlineEdgelessState>,
    p_holds: Option<bool>,
    fair_cleared: bool,
    result: &std::result::Result<ControlFlow<()>, E>,
) {
    if let Some(o) = online {
        if matches!(result, Ok(ControlFlow::Continue(()))) {
            crate::worker_caches::with(|caches| {
                let cell = &caches.online_checked_batch;
                let (id, count) = cell.get();
                let next = if id == o.id { count + 1 } else { 1 };
                if next >= 256 {
                    o.checked_states
                        .fetch_add(next, std::sync::atomic::Ordering::Relaxed);
                    cell.set((o.id, 0));
                } else {
                    cell.set((o.id, next));
                }
            });
            if p_holds.is_none() || (p_holds == Some(true) && !fair_cleared) {
                o.still_valid
                    .store(false, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            o.still_valid
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub(super) fn next_fast_fallback(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    state: &State,
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<()> {
    if let Some(o) = provider.online_edgeless.get() {
        o.still_valid
            .store(false, std::sync::atomic::Ordering::Relaxed);
    }
    provider.next(state, &mut |event| match event {
        Generation::Candidate(edge) => sink.emit(diodor_search::FastNextEvent::Candidate(edge)),
        Generation::Effect(effect) => sink.emit(diodor_search::FastNextEvent::Effect(effect)),
    })
}

pub(super) fn resolve_compiled_action<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    actions: &[Option<Action>],
    raw: relation::Action<'_>,
) -> Action {
    actions
        .get(raw.ordinal)
        .and_then(Option::as_ref)
        .cloned()
        .unwrap_or_else(|| provider.resolve_action(raw))
}
