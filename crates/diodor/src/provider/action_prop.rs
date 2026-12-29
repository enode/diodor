mod antecedent;
mod antecedent_analyze;
mod antecedent_bind;
mod antecedent_classify;
mod antecedent_proof;
mod eval;
mod plan;
mod projection;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};

use diodor_values::Value;

use super::State;
use super::caches::hash_compact_slots;

pub(super) use plan::{
    PlannedActionProperty, action_properties_subscript_mask, build_action_property_plan,
};

const ACTION_PROP_CACHE_SETS: usize = 128;
const ACTION_PROP_CACHE_MASK: usize = ACTION_PROP_CACHE_SETS - 1;

static NEXT_ACTION_PROP_PLAN_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ACTION_PROP_PARENT_EPOCH: AtomicU64 = AtomicU64::new(1);

struct ActionPropTargetEntry {
    generation: u64,
    target_hash: u64,
    target: State,
}

pub(crate) struct ActionPropParentCache {
    plan_id: u64,
    generation: u64,
    memo_epoch: u64,
    parent: Option<State>,
    parent_hash: u64,
    sets: Vec<[Option<ActionPropTargetEntry>; 2]>,
}

impl ActionPropParentCache {
    pub(crate) const fn new() -> Self {
        Self {
            plan_id: 0,
            generation: 0,
            memo_epoch: 0,
            parent: None,
            parent_hash: 0,
            sets: Vec::new(),
        }
    }

    fn sync_parent(&mut self, plan_id: u64, from: &State, from_slots: &[Option<Value>]) -> bool {
        if self.plan_id == plan_id
            && let Some(cached) = &self.parent
        {
            if cached.shares_slots(from) {
                return true;
            }
            let from_hash = hash_compact_slots(from_slots);
            if self.parent_hash == from_hash
                && cached
                    .compact_slots()
                    .is_some_and(|cs| slots_same_repr(cs, from_slots))
            {
                self.parent = Some(from.clone());
                return true;
            }
            self.reset_parent(plan_id, from, from_hash);
            return false;
        }
        let from_hash = hash_compact_slots(from_slots);
        self.reset_parent(plan_id, from, from_hash);
        false
    }

    fn reset_parent(&mut self, plan_id: u64, from: &State, from_hash: u64) {
        self.plan_id = plan_id;
        self.generation = self.generation.wrapping_add(1).max(1);
        self.memo_epoch = NEXT_ACTION_PROP_PARENT_EPOCH
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        self.parent = Some(from.clone());
        self.parent_hash = from_hash;
    }
}

pub(super) fn sync_action_prop_parent_epoch(
    plan_id: u64,
    from: &State,
    from_slots: &[Option<Value>],
) -> u64 {
    crate::worker_caches::with(|caches| {
        let mut cache = caches.action_prop_parent_cache.borrow_mut();
        let _synced = cache.sync_parent(plan_id, from, from_slots);
        cache.memo_epoch
    })
}

#[inline]
fn slots_same_repr(a: &[Option<Value>], b: &[Option<Value>]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| match (x, y) {
            (Some(vx), Some(vy)) => vx.same_representation(vy),
            (None, None) => true,
            _ => false,
        })
}

#[inline]
fn with_borrowed_overlay<R>(
    parent: &[Option<Value>],
    updates: &[(usize, Value)],
    run: impl FnOnce(&[Option<&Value>]) -> R,
) -> R {
    if parent.len() <= 64 {
        let mut buf: [Option<&Value>; 64] = [None; 64];
        for (dst, src) in buf.iter_mut().zip(parent.iter()) {
            *dst = src.as_ref();
        }
        for (slot, val) in updates {
            if let Some(dst) = buf.get_mut(*slot) {
                *dst = Some(val);
            }
        }
        return run(&buf[..parent.len()]);
    }
    let mut buf: Vec<Option<&Value>> = parent.iter().map(Option::as_ref).collect();
    for (slot, val) in updates {
        if let Some(dst) = buf.get_mut(*slot) {
            *dst = Some(val);
        }
    }
    run(&buf)
}

#[inline]
fn slots_same_repr_overlay(
    cached: &[Option<Value>],
    parent_slots: &[Option<Value>],
    updates: &[(usize, Value)],
) -> bool {
    if cached.len() != parent_slots.len() {
        return false;
    }
    with_borrowed_overlay(parent_slots, updates, |next_view| {
        cached
            .iter()
            .zip(next_view.iter())
            .all(|(c, cur)| match (c.as_ref(), *cur) {
                (Some(vx), Some(vy)) => vx.same_representation(vy),
                (None, None) => true,
                _ => false,
            })
    })
}

#[inline]
fn action_prop_cache_set_idx(target_hash: u64) -> usize {
    let mask = u64::try_from(ACTION_PROP_CACHE_MASK).unwrap_or(0);
    usize::try_from(target_hash & mask).unwrap_or(0)
}

pub(super) fn lookup_action_prop_ok_overlay(
    plan_id: u64,
    from: &State,
    from_slots: &[Option<Value>],
    updates: &[(usize, Value)],
    target_hash: u64,
) -> bool {
    crate::worker_caches::with(|caches| {
        let mut cache = caches.action_prop_parent_cache.borrow_mut();
        if !cache.sync_parent(plan_id, from, from_slots) || cache.sets.is_empty() {
            return false;
        }
        let set_idx = action_prop_cache_set_idx(target_hash);
        let generation = cache.generation;
        for entry in cache.sets[set_idx].iter().flatten() {
            if entry.generation == generation
                && entry.target_hash == target_hash
                && entry
                    .target
                    .compact_slots()
                    .is_some_and(|cs| slots_same_repr_overlay(cs, from_slots, updates))
            {
                return true;
            }
        }
        false
    })
}

pub(super) fn probe_action_prop_ok(
    plan_id: u64,
    from: &State,
    from_slots: &[Option<Value>],
    target: &State,
    target_slots: &[Option<Value>],
    target_hash: u64,
) -> Result<(), u64> {
    crate::worker_caches::with(|caches| {
        let mut cache = caches.action_prop_parent_cache.borrow_mut();
        if !cache.sync_parent(plan_id, from, from_slots) || cache.sets.is_empty() {
            return Err(cache.memo_epoch);
        }
        let set_idx = action_prop_cache_set_idx(target_hash);
        let generation = cache.generation;
        for entry in cache.sets[set_idx].iter().flatten() {
            if entry.generation == generation
                && entry.target_hash == target_hash
                && (entry.target.shares_slots(target)
                    || entry
                        .target
                        .compact_slots()
                        .is_some_and(|cs| slots_same_repr(cs, target_slots)))
            {
                return Ok(());
            }
        }
        Err(cache.memo_epoch)
    })
}

pub(super) fn store_action_prop_ok(
    plan_id: u64,
    from: &State,
    from_slots: &[Option<Value>],
    target: &State,
    target_hash: u64,
) {
    crate::worker_caches::with(|caches| {
        let mut cache = caches.action_prop_parent_cache.borrow_mut();
        let _synced = cache.sync_parent(plan_id, from, from_slots);
        if cache.sets.is_empty() {
            cache
                .sets
                .resize_with(ACTION_PROP_CACHE_SETS, || [None, None]);
        }
        let set_idx = action_prop_cache_set_idx(target_hash);
        let generation = cache.generation;
        let pair = &mut cache.sets[set_idx];
        pair[1] = pair[0].take();
        pair[0] = Some(ActionPropTargetEntry {
            generation,
            target_hash,
            target: target.clone(),
        });
    });
}
