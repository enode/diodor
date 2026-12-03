mod cache;
mod driver;
mod exact;
mod exact_fp128;
mod fp128;
mod fp128_parent;
mod pruned;

use diodor_model::Model;
use diodor_syntax::{Expr, Span};

use crate::invariant_plan::CheckKind;

use super::invariants::eval_vm_by;
use super::{ConfiguredProvider, Result, State, require_uncaptured};

pub(crate) use cache::{
    PRIOR_ROW_CACHE_MIN_SETS, PriorRowCache, PriorRowEntry, PriorRowSet, ReducedKeyCacheSet,
    ViewElemCacheEntry, apply_prior_row_entries,
};
pub(super) use cache::{
    hash_view_elem_inputs, lookup_reduced_key_cache, lookup_view_elem_cache,
    store_reduced_key_cache, store_view_elem_cache,
};
pub(super) use driver::next_fast_reduced;
pub(crate) use fp128::{
    SYMMETRY_FP128_CACHE_MIN_SETS, SymmetryFp128CacheSet, apply_sym_fp128_entries,
};
pub(crate) use fp128_parent::SymmetryFp128Parent;
pub(super) use pruned::next_fast_reduced_pruned;

pub(super) const MAX_VIEW_CACHED_SLOTS: usize = 8;

pub(super) static NEXT_VIEW_ELEM_CACHE_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[derive(Debug)]
pub(super) enum ViewElem<'m, 'p> {
    DirectSlot(usize),
    CachedExpr {
        expr: &'m Expr<'p>,
        read_slots: Box<[usize]>,
        cache_id: u64,
    },
    EvalExpr(&'m Expr<'p>),
}

#[derive(Debug)]
pub(super) struct ViewPlan<'m, 'p> {
    pub(super) view_span: Span,
    pub(super) all_pure: bool,
    pub(super) elements: Vec<ViewElem<'m, 'p>>,
}

pub(super) fn compute_reduction_env_slots(
    model: &Model<'_, '_, '_, '_>,
    slots: &[&str],
) -> Option<Vec<usize>> {
    let mut vars: Vec<&str> = model
        .variables()
        .map(|decl| model.executable().evaluator_name(decl.id))
        .collect();
    vars.sort_unstable();
    vars.dedup();
    if vars.len() != slots.len() {
        return None;
    }
    slots
        .iter()
        .map(|slot| vars.binary_search(slot).ok())
        .collect()
}

pub(super) fn eval_delta_constraints<'m, 'p: 'm, P: super::next_fast::FastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
) -> Option<bool> {
    eval_delta_constraints_inner(provider, parent_slots, updates, updated_mask, true)
}

fn eval_single_delta_constraint<'a, 'm, 'p: 'm, P: super::next_fast::FastProvider<'m, 'p>>(
    provider: &P,
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    parent_get: impl Fn(usize) -> Option<&'a diodor_values::Value>,
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    parent_satisfied: bool,
) -> Option<bool> {
    if let CheckKind::Expr { fast, vm, .. } = &check.kind {
        if let Some(holds) = fast.as_ref().and_then(|f| {
            if parent_satisfied && !provider.is_reference() {
                f.eval_bool_incremental_by(parent_get, get, provider.native())
            } else {
                f.eval_bool_by(get, provider.native())
            }
        }) {
            return Some(holds);
        }
        let cache_hash = if let Some(spec) = check.cache.as_ref() {
            match crate::invariant_plan::probe_invariant_cache_by(spec, get) {
                Ok(()) => return Some(true),
                Err(h) => h,
            }
        } else {
            None
        };
        if let Some(prog) = vm
            && let Some(holds) = eval_vm_by(prog, get, provider.native())
        {
            if holds && let (Some(spec), Some(h)) = (check.cache.as_ref(), cache_hash) {
                crate::invariant_plan::store_invariant_cache_hashed_by(spec, h, get);
            }
            return Some(holds);
        }
    } else if check
        .cache
        .as_ref()
        .is_some_and(|spec| crate::invariant_plan::lookup_invariant_cache_by(spec, get))
    {
        return Some(true);
    }
    None
}

fn eval_delta_constraints_inner<'m, 'p: 'm, P: super::next_fast::FastProvider<'m, 'p>>(
    provider: &P,
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
    parent_satisfied: bool,
) -> Option<bool> {
    if updated_mask == u64::MAX {
        return None;
    }
    let get = |slot: usize| {
        updates
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
            .or_else(|| parent_slots.get(slot).and_then(Option::as_ref))
    };
    let parent_get = |slot: usize| parent_slots.get(slot).and_then(Option::as_ref);
    let plan = provider.constraint_plan();
    if let Some(mut affected) = plan.affected_checks_mask(updated_mask) {
        while affected != 0 {
            let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
            affected &= affected - 1;
            if !eval_single_delta_constraint(
                provider,
                &plan.checks[idx],
                parent_get,
                get,
                parent_satisfied,
            )? {
                return Some(false);
            }
        }
        return Some(true);
    }
    for check in &plan.checks {
        let mask = check.read_mask?;
        if (mask & updated_mask) != 0
            && !eval_single_delta_constraint(provider, check, parent_get, get, parent_satisfied)?
        {
            return Some(false);
        }
    }
    Some(true)
}

pub(super) fn can_reduced_delta_next(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    state: &State,
) -> bool {
    (provider.model.view.is_some()
        || provider.model.symmetry.is_some()
        || !provider.model.constraints.is_empty())
        && provider.model.action_constraints.is_empty()
        && state.is_complete_for(provider.model.environment())
}

pub(super) fn view_is_pure(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> bool {
    provider.model.view.is_none()
        || provider
            .view_plan
            .get()
            .and_then(Option::as_ref)
            .is_some_and(|plan| plan.all_pure)
}

fn is_stuttering_delta(
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
) -> bool {
    updates.iter().all(|(slot, val)| {
        parent_slots
            .get(*slot)
            .and_then(Option::as_ref)
            .is_some_and(|prev| prev.same_representation(val))
    })
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum DeltaActionPropOutcome {
    Unproved,
    ProvedFast,
    ProvedAlreadyEmitted,
}

impl DeltaActionPropOutcome {
    #[inline]
    pub(super) const fn is_proved(self) -> bool {
        !matches!(self, Self::Unproved)
    }
}

fn delta_action_properties_outcome(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    updates: &[(usize, diodor_values::Value)],
    updated_mask: u64,
    fp_parent: &mut SymmetryFp128Parent,
    parent_slot_hashes: Option<(u64, &[u64])>,
) -> DeltaActionPropOutcome {
    if provider.action_properties.is_empty() {
        return DeltaActionPropOutcome::ProvedFast;
    }
    let mut actual_changed = 0_u64;
    if updated_mask != 0 {
        for (slot, val) in updates {
            let unchanged = parent_slots
                .get(*slot)
                .and_then(Option::as_ref)
                .is_some_and(|prev| prev.same_representation(val));
            if !unchanged {
                actual_changed |= 1_u64 << *slot;
            }
        }
    }
    let mut all_fast = true;
    for planned in &provider.action_properties {
        if let Some(mask) = planned.pure_stutter_mask
            && (mask & actual_changed) == 0
        {
            continue;
        }
        if let Some(fast) = &planned.fast_action
            && fast.eval_proved(parent_slots, provider.native)
        {
            continue;
        }
        all_fast = false;
        break;
    }
    if all_fast {
        return DeltaActionPropOutcome::ProvedFast;
    }
    if !provider.reference_mode && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check {
        let target_hash = fp_parent.delta_raw_hash_lo(parent_slots, updates, parent_slot_hashes);
        if fp_parent.has_proved_action_target(target_hash, updated_mask, updates) {
            return DeltaActionPropOutcome::ProvedAlreadyEmitted;
        }
        if super::action_prop::lookup_action_prop_ok_overlay(
            provider.action_properties[0].plan_id,
            state,
            parent_slots,
            updates,
            target_hash,
        ) {
            fp_parent.record_proved_action_target(target_hash, updated_mask, updates);
            return DeltaActionPropOutcome::ProvedAlreadyEmitted;
        }
    }
    DeltaActionPropOutcome::Unproved
}

/// Common interface shared by [`ConfiguredProvider`] and flattened providers
/// for symmetry/view/constraint delta fast paths.
pub(super) trait ReducedFastProvider<'m, 'p>:
    super::next_fast::FastProvider<'m, 'p>
where
    'p: 'm,
{
    fn has_constraints(&self) -> bool;
    fn has_action_constraints(&self) -> bool;
    fn has_view(&self) -> bool;
    fn has_pure_view(&self) -> bool;
    fn all_action_props_pure_stutter(&self) -> bool;
    fn delta_action_props_outcome(
        &self,
        state_and_parent: (&State, &[Option<diodor_values::Value>]),
        updates: &[(usize, diodor_values::Value)],
        updated_mask: u64,
        fp_parent: &mut SymmetryFp128Parent,
        parent_slot_hashes: Option<(u64, &[u64])>,
    ) -> DeltaActionPropOutcome;
    fn symmetry_group_and_slots(&self) -> Option<(&diodor_values::SymmetryGroup, &[usize])>;
    fn reduced_search_epoch(&self) -> u64;
    fn clear_online_edgeless(&self);
    fn require_uncaptured_next(&self) -> Result<()>;
}

impl<'m, 'p> ReducedFastProvider<'m, 'p> for ConfiguredProvider<'m, '_, 'p, '_, '_> {
    #[inline]
    fn has_constraints(&self) -> bool {
        !self.model.constraints.is_empty()
    }
    #[inline]
    fn has_action_constraints(&self) -> bool {
        !self.model.action_constraints.is_empty()
    }
    #[inline]
    fn has_view(&self) -> bool {
        self.model.view.is_some()
    }
    #[inline]
    fn has_pure_view(&self) -> bool {
        view_is_pure(self)
    }
    #[inline]
    fn all_action_props_pure_stutter(&self) -> bool {
        self.all_action_properties_pure_stutter()
    }
    #[inline]
    fn delta_action_props_outcome(
        &self,
        state_and_parent: (&State, &[Option<diodor_values::Value>]),
        updates: &[(usize, diodor_values::Value)],
        updated_mask: u64,
        fp_parent: &mut SymmetryFp128Parent,
        parent_slot_hashes: Option<(u64, &[u64])>,
    ) -> DeltaActionPropOutcome {
        delta_action_properties_outcome(
            self,
            state_and_parent,
            updates,
            updated_mask,
            fp_parent,
            parent_slot_hashes,
        )
    }
    #[inline]
    fn symmetry_group_and_slots(&self) -> Option<(&diodor_values::SymmetryGroup, &[usize])> {
        self.model.symmetry.as_ref()?;
        let group = self.reduction.get()?.symmetry()?;
        let env_slots = self.reduction_env_slots.get()?.as_deref()?;
        Some((group, env_slots))
    }
    #[inline]
    fn reduced_search_epoch(&self) -> u64 {
        self.search_epoch.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[inline]
    fn clear_online_edgeless(&self) {
        if let Some(o) = self.online_edgeless.get() {
            o.still_valid
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[inline]
    fn require_uncaptured_next(&self) -> Result<()> {
        require_uncaptured(&self.model.behavior.next.action)
    }
}
