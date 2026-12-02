use std::cmp::Ordering;

use crate::{FastHashMap, Native, Repr, Value};

use super::apply::apply_fast_cached;
use super::cache::{PruneImage, SubvalueSummary, lookup_sig_fixed, lookup_subvalue_summary};
use super::group::{OrbitInfo, RestrictionKey};
use super::hash::{
    IndexOrder, PermRef, cmp_equal_card_bitmasks, cmp_permuted, cmp_permuted_set_orders,
    cmp_same_set_two_perms, scan_moved_mask, sorted_set_order, try_cmp_same_set_sparse_diff,
    try_moved_model_set_bits,
};
use super::{NESTING_LIMIT, SymmetryError, SymmetryGroup, is_scalar};

impl SymmetryGroup {
    pub(super) fn prune_slot(
        &self,
        value: &Value,
        survivors: &mut Vec<usize>,
        next_survivors: &mut Vec<usize>,
        prune_images: &mut Vec<PruneImage>,
        (native, cmp_mode, budget, orbit): (Native<'_>, SlotCompare<'_>, &mut usize, &OrbitInfo),
    ) -> Result<SlotPruneOutcome, SymmetryError> {
        match &value.0 {
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => Ok(SlotPruneOutcome::FIXED),
            Repr::Interval(_) => {
                if let SlotCompare::Native(nat) = cmp_mode {
                    nat.compare(value, value)?;
                }
                Ok(SlotPruneOutcome::FIXED)
            }
            Repr::IntervalFunction(_) => Err(SymmetryError::IntervalFunction),
            Repr::Model(name) => prune_model_slot(name, survivors, next_survivors, cmp_mode, orbit),
            _ => self.prune_compound_slot(
                value,
                survivors,
                next_survivors,
                prune_images,
                (native, cmp_mode, budget, orbit),
            ),
        }
    }

    fn prune_compound_slot(
        &self,
        value: &Value,
        survivors: &mut Vec<usize>,
        next_survivors: &mut Vec<usize>,
        prune_images: &mut Vec<PruneImage>,
        (native, cmp_mode, budget, orbit): (Native<'_>, SlotCompare<'_>, &mut usize, &OrbitInfo),
    ) -> Result<SlotPruneOutcome, SymmetryError> {
        debug_assert!(
            survivors.len() >= 2,
            "prune_compound_slot expects at least two surviving permutations"
        );
        let (summary, precomputed) = if let Some(summary) = lookup_subvalue_summary(self.id, value)
        {
            (summary, None)
        } else {
            let probe = if survivors[0] == 0 {
                survivors[1]
            } else {
                survivors[0]
            };
            let ctx = self.fast_ctx(probe, orbit);
            let (img, summary) = apply_fast_cached(value, native, budget, NESTING_LIMIT, ctx)?;
            (summary, Some((probe, img)))
        };
        if summary.moved_mask == 0 {
            if !summary.self_compare_safe
                && let SlotCompare::Native(nat) = cmp_mode
            {
                nat.compare(value, value)?;
            }
            return Ok(SlotPruneOutcome::FIXED);
        }
        let touched = collect_touched_orbits(summary.moved_mask, orbit);
        if touched.is_empty() {
            return Ok(SlotPruneOutcome::FIXED);
        }
        if touched.len() == 1 {
            return self.prune_single_orbit_slot(
                value,
                (touched[0], summary, precomputed),
                (survivors, next_survivors, prune_images),
                (native, cmp_mode, budget, orbit),
            );
        }
        self.prune_multi_orbit_slot(
            value,
            (&touched, summary, precomputed),
            (survivors, next_survivors),
            (native, cmp_mode, budget, orbit),
        )
    }

    fn ensure_single_orbit_image(
        &self,
        value: &Value,
        images: &mut [PruneImage],
        (act, perm_idx): (usize, usize),
        (native, budget, orbit): (Native<'_>, &mut usize, &OrbitInfo),
    ) -> Result<(), SymmetryError> {
        if matches!(images[act], PruneImage::Uncomputed) {
            let img = if act == 0 {
                None
            } else {
                let ctx = self.fast_ctx(perm_idx, orbit);
                apply_fast_cached(value, native, budget, NESTING_LIMIT, ctx)?.0
            };
            images[act] = PruneImage::from_applied(img);
        }
        Ok(())
    }

    fn prune_single_orbit_slot(
        &self,
        value: &Value,
        (orbit_idx, summary, precomputed): (usize, SubvalueSummary, PrecomputedImage),
        (survivors, next_survivors, images): (
            &mut Vec<usize>,
            &mut Vec<usize>,
            &mut Vec<PruneImage>,
        ),
        (native, cmp_mode, budget, orbit): (Native<'_>, SlotCompare<'_>, &mut usize, &OrbitInfo),
    ) -> Result<SlotPruneOutcome, SymmetryError> {
        let n_actions = orbit.orbit_action_counts[orbit_idx];
        debug_assert!(n_actions > 0, "orbit must have at least one action");
        images.clear();
        images.resize(n_actions, PruneImage::Uncomputed);
        let mut act_gen_inline = [0_u16; 64];
        let mut act_gen_heap = Vec::new();
        let act_gen: &mut [u16] = if n_actions <= act_gen_inline.len() {
            &mut act_gen_inline[..n_actions]
        } else {
            act_gen_heap.resize(n_actions, 0);
            &mut act_gen_heap
        };
        if let Some((probe_perm, probe_img)) = precomputed {
            images[orbit.action(probe_perm, orbit_idx)] = PruneImage::from_applied(probe_img);
        }
        let mut tracker = BestTracker::new();
        let mut distinct_seen: usize = 0;
        for &perm_idx in survivors.iter() {
            let act = orbit.action(perm_idx, orbit_idx);
            if act_gen[act] != 0 {
                continue;
            }
            distinct_seen += 1;
            self.ensure_single_orbit_image(
                value,
                images,
                (act, perm_idx),
                (native, budget, orbit),
            )?;
            let image_ref = images[act].as_value(value);
            let best_ref = tracker.best_idx.map(|b| images[b].as_value(value));
            act_gen[act] = tracker.record(
                act,
                image_ref,
                best_ref,
                cmp_mode,
                summary.self_compare_safe,
            )?;
        }
        if distinct_seen == 1 {
            let best_ref = tracker
                .best_idx
                .map_or(value, |act| images[act].as_value(value));
            check_single_image_compare(best_ref, summary.self_compare_safe, cmp_mode)?;
        }
        filter_survivors(survivors, next_survivors, |p| {
            act_gen[orbit.action(p, orbit_idx)] == tracker.win_gen
        });
        let best_value = (!tracker.tie_diff_repr)
            .then(|| tracker.best_idx.and_then(|act| images[act].take_mapped()))
            .flatten();
        Ok(SlotPruneOutcome::from_tracker(
            summary.moved_mask,
            best_value,
            &tracker,
        ))
    }

    fn prune_multi_orbit_slot(
        &self,
        value: &Value,
        (touched, summary, precomputed): (&[usize], SubvalueSummary, PrecomputedImage),
        (survivors, next_survivors): (&mut Vec<usize>, &mut Vec<usize>),
        (native, cmp_mode, budget, orbit): (Native<'_>, SlotCompare<'_>, &mut usize, &OrbitInfo),
    ) -> Result<SlotPruneOutcome, SymmetryError> {
        let mut key_to_idx: FastHashMap<RestrictionKey, usize> = FastHashMap::default();
        let mut images: Vec<Option<Value>> = Vec::new();
        let mut key_gen: Vec<u16> = Vec::new();
        let precomputed_key = precomputed
            .as_ref()
            .map(|(p, _)| orbit.restriction_key(*p, touched));
        let mut precomputed_img = precomputed.map(|(_, img)| img);
        let mut tracker = BestTracker::new();
        let mut perm_keys: Vec<usize> = Vec::with_capacity(survivors.len());
        for &perm_idx in survivors.iter() {
            let key = orbit.restriction_key(perm_idx, touched);
            if let Some(&idx) = key_to_idx.get(&key) {
                perm_keys.push(idx);
                continue;
            }
            let idx = images.len();
            let img = if perm_idx == 0 {
                None
            } else if precomputed_key.as_ref() == Some(&key) {
                precomputed_img.take().flatten()
            } else {
                let ctx = self.fast_ctx(perm_idx, orbit);
                apply_fast_cached(value, native, budget, NESTING_LIMIT, ctx)?.0
            };
            key_to_idx.insert(key, idx);
            images.push(img);
            perm_keys.push(idx);
            let image_ref = images[idx].as_ref().unwrap_or(value);
            let best_ref = tracker
                .best_idx
                .map(|b| images[b].as_ref().unwrap_or(value));
            let gen_tag = tracker.record(
                idx,
                image_ref,
                best_ref,
                cmp_mode,
                summary.self_compare_safe,
            )?;
            key_gen.push(gen_tag);
        }
        if images.len() == 1 {
            let best_ref = images[0].as_ref().unwrap_or(value);
            check_single_image_compare(best_ref, summary.self_compare_safe, cmp_mode)?;
        }
        next_survivors.clear();
        for (&p, &k) in survivors.iter().zip(perm_keys.iter()) {
            if key_gen[k] == tracker.win_gen {
                next_survivors.push(p);
            }
        }
        std::mem::swap(survivors, next_survivors);
        let best_value = (!tracker.tie_diff_repr)
            .then(|| tracker.best_idx.and_then(|idx| images[idx].take()))
            .flatten();
        Ok(SlotPruneOutcome::from_tracker(
            summary.moved_mask,
            best_value,
            &tracker,
        ))
    }
}

fn check_single_image_compare(
    best_ref: &Value,
    self_compare_safe: bool,
    cmp_mode: SlotCompare<'_>,
) -> Result<(), SymmetryError> {
    if !self_compare_safe && let SlotCompare::Native(nat) = cmp_mode {
        nat.compare(best_ref, best_ref)?;
    }
    Ok(())
}

type PrecomputedImage = Option<(usize, Option<Value>)>;

pub(super) struct SlotPruneOutcome {
    pub(super) moved_mask: u64,
    pub(super) best_value: Option<Value>,
    pub(super) locked: bool,
}

impl SlotPruneOutcome {
    const fn from_tracker(
        moved_mask: u64,
        best_value: Option<Value>,
        tracker: &BestTracker,
    ) -> Self {
        Self {
            moved_mask,
            best_value,
            locked: !tracker.tie_diff_repr,
        }
    }

    const FIXED: Self = Self {
        moved_mask: 0,
        best_value: None,
        locked: true,
    };
}

#[derive(Clone, Copy)]
pub(super) enum SlotCompare<'a> {
    Native(Native<'a>),
    Key,
}

impl SlotCompare<'_> {
    fn compare(
        self,
        image_ref: &Value,
        best_ref: &Value,
        self_compare_safe: bool,
    ) -> Result<Ordering, SymmetryError> {
        match self {
            Self::Native(native) => {
                if image_ref.same_representation(best_ref)
                    && (is_scalar(image_ref) || self_compare_safe)
                {
                    return Ok(Ordering::Equal);
                }
                Ok(native.compare(image_ref, best_ref)?)
            }
            Self::Key => {
                if image_ref.same_representation(best_ref) {
                    return Ok(Ordering::Equal);
                }
                Ok(crate::key::compare(image_ref, best_ref))
            }
        }
    }
}

struct BestTracker {
    best_idx: Option<usize>,
    win_gen: u16,
    tie_diff_repr: bool,
}

impl BestTracker {
    const fn new() -> Self {
        Self {
            best_idx: None,
            win_gen: 0,
            tie_diff_repr: false,
        }
    }

    fn record(
        &mut self,
        idx: usize,
        image_ref: &Value,
        best_ref: Option<&Value>,
        cmp_mode: SlotCompare<'_>,
        self_compare_safe: bool,
    ) -> Result<u16, SymmetryError> {
        let Some(best_ref) = best_ref else {
            self.win_gen = 1;
            self.best_idx = Some(idx);
            return Ok(self.win_gen);
        };
        let ord = cmp_mode.compare(image_ref, best_ref, self_compare_safe)?;
        match ord {
            Ordering::Less => {
                self.win_gen = self.win_gen.saturating_add(1);
                self.best_idx = Some(idx);
                self.tie_diff_repr = false;
                Ok(self.win_gen)
            }
            Ordering::Equal => {
                if !image_ref.same_representation(best_ref) {
                    self.tie_diff_repr = true;
                }
                Ok(self.win_gen)
            }
            Ordering::Greater => Ok(u16::MAX),
        }
    }
}

fn filter_survivors(
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    mut keep: impl FnMut(usize) -> bool,
) {
    let prev_len = survivors.len();
    next_survivors.clear();
    for &perm_idx in survivors.iter() {
        if keep(perm_idx) {
            next_survivors.push(perm_idx);
        }
    }
    std::mem::swap(survivors, next_survivors);
    debug_assert!(
        survivors.len() <= prev_len,
        "filter_survivors must not increase survivor count"
    );
}

pub(super) fn materialize_best_slots(
    best_slots: &mut [Option<Value>],
    ordered_values: &[&Value],
) -> Vec<Value> {
    debug_assert_eq!(
        best_slots.len(),
        ordered_values.len(),
        "materialize_best_slots slice length mismatch"
    );
    best_slots
        .iter_mut()
        .zip(ordered_values.iter())
        .map(|(applied, &original)| applied.take().unwrap_or_else(|| original.clone()))
        .collect()
}

pub(super) fn collect_touched_orbits(mask: u64, orbit: &OrbitInfo) -> Vec<usize> {
    orbit
        .orbit_masks
        .iter()
        .enumerate()
        .filter_map(|(idx, &orbit_mask)| ((mask & orbit_mask) != 0).then_some(idx))
        .collect()
}

fn shallow_size(value: &Value) -> usize {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Model(_) => 1,
        Repr::Interval(r) => r.native_len().unwrap_or(usize::MAX),
        Repr::Tuple(values) => values.elements.len(),
        Repr::Record(entries) | Repr::Function(entries) => entries.values.len(),
        Repr::Set(set) => set.elements.canonical_len(),
        Repr::IntervalFunction(function) => function.values.len(),
    }
}

fn slot_cost_key(value: &Value, slot: usize) -> (u8, usize, usize) {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Model(_) => (0, 1, slot),
        Repr::Tuple(values) => {
            if values.elements.iter().all(is_scalar) {
                (2, values.elements.len(), slot)
            } else {
                let weight = values
                    .elements
                    .iter()
                    .map(|v| 1_usize.saturating_add(shallow_size(v)))
                    .sum();
                (4, weight, slot)
            }
        }
        Repr::Record(entries) => {
            if entries.values.iter().all(is_scalar) {
                (2, entries.values.len(), slot)
            } else {
                let weight = entries
                    .values
                    .iter()
                    .map(|v| 1_usize.saturating_add(shallow_size(v)))
                    .sum();
                (4, weight, slot)
            }
        }
        Repr::Function(entries) => {
            if entries.domain.keys.iter().all(is_scalar) && entries.values.iter().all(is_scalar) {
                (2, entries.values.len(), slot)
            } else {
                let weight = entries
                    .domain
                    .keys
                    .iter()
                    .zip(entries.values.iter())
                    .map(|(k, v)| shallow_size(k).saturating_add(shallow_size(v)))
                    .sum();
                (4, weight, slot)
            }
        }
        Repr::Interval(r) => (6, r.native_len().unwrap_or(usize::MAX), slot),
        Repr::Set(set) => {
            let kind_cost = if set.elements.raw.iter().all(is_scalar) {
                6
            } else {
                7
            };
            (kind_cost, set.elements.canonical_len(), slot)
        }
        Repr::IntervalFunction(function) => (8, function.values.len(), slot),
    }
}

pub(super) fn fill_slot_order(ordered_values: &[&Value], order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..ordered_values.len());
    order.sort_unstable_by_key(|&slot| slot_cost_key(ordered_values[slot], slot));
}

pub(super) fn fill_slot_order_with_perm(
    ordered_values: &[&Value],
    slot_perm: Option<&super::slot_perm::FlatSlotPerm>,
    order: &mut Vec<usize>,
) {
    let Some(sp) = slot_perm else {
        fill_slot_order(ordered_values, order);
        return;
    };
    let n_groups = sp.group_slots.len();
    let mut group_cost = [(0_u8, 0_usize); 64];
    for (g, members) in sp.group_slots.iter().enumerate().take(64) {
        let mut max_kind = 0_u8;
        let mut sum_weight = 0_usize;
        for &m in members {
            let s = usize::from(m);
            let (k, w, _) = slot_cost_key(ordered_values[s], s);
            max_kind = max_kind.max(k);
            sum_weight = sum_weight.saturating_add(w);
        }
        group_cost[g] = (max_kind, sum_weight);
    }
    order.clear();
    order.extend(0..ordered_values.len());
    order.sort_unstable_by_key(|&slot| {
        let g = sp.slot_group_idx[slot];
        if g == u16::MAX || usize::from(g) >= n_groups.min(64) {
            slot_cost_key(ordered_values[slot], slot)
        } else {
            let (k, w) = group_cost[usize::from(g)];
            (k, w, slot)
        }
    });
}

fn cmp_non_model_values(a: &Value, b: &Value) -> Ordering {
    match (&a.0, &b.0) {
        (Repr::Int(x), Repr::Int(y)) => x.cmp(y),
        (Repr::Bool(x), Repr::Bool(y)) => x.cmp(y),
        (Repr::String(x), Repr::String(y)) => x.cmp_lex(y),
        _ if a.ptr_eq(b) => Ordering::Equal,
        _ => crate::key::compare(a, b),
    }
}

fn prune_permuted_slot_fixed_vals(
    dst_slot: usize,
    ordered_values: &[&Value],
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    sp: &super::slot_perm::FlatSlotPerm,
) {
    let first_perm = survivors[0];
    let first_src = sp.src_slot(first_perm, dst_slot);
    let mut best_val = ordered_values[first_src];
    let mut seen_mask = 1_u64 << first_src;
    let mut win_mask = seen_mask;
    next_survivors.clear();
    next_survivors.push(first_perm);
    for &perm_idx in &survivors[1..] {
        let src = sp.src_slot(perm_idx, dst_slot);
        let bit = 1_u64 << src;
        if (win_mask & bit) != 0 {
            next_survivors.push(perm_idx);
            continue;
        }
        if (seen_mask & bit) != 0 {
            continue;
        }
        seen_mask |= bit;
        let cand_val = ordered_values[src];
        match cmp_non_model_values(cand_val, best_val) {
            Ordering::Less => {
                best_val = cand_val;
                win_mask = bit;
                next_survivors.clear();
                next_survivors.push(perm_idx);
            }
            Ordering::Equal => {
                win_mask |= bit;
                next_survivors.push(perm_idx);
            }
            Ordering::Greater => {}
        }
    }
    std::mem::swap(survivors, next_survivors);
}

fn prune_permuted_slot_two_survivors(
    dst_slot: usize,
    ordered_values: &[&Value],
    survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
    sp: &super::slot_perm::FlatSlotPerm,
) {
    let (p0, p1) = (survivors[0], survivors[1]);
    let (s0, s1) = (sp.src_slot(p0, dst_slot), sp.src_slot(p1, dst_slot));
    let (v0, v1) = (ordered_values[s0], ordered_values[s1]);
    if s0 == s1 && (!v0.has_model_atom() || lookup_sig_fixed(orbit.group_id, v0)) {
        return;
    }
    let ord = if !v0.has_model_atom() && !v1.has_model_atom() {
        cmp_non_model_values(v1, v0)
    } else {
        cmp_permuted(
            v1,
            PermRef::from_orbit(orbit, p1),
            v0,
            PermRef::from_orbit(orbit, p0),
            orbit,
        )
    };
    match ord {
        Ordering::Less => {
            survivors[0] = p1;
            survivors.truncate(1);
        }
        Ordering::Greater => survivors.truncate(1),
        Ordering::Equal => {}
    }
}

pub(super) fn prune_permuted_slot_key_zero_alloc(
    dst_slot: usize,
    ordered_values: &[&Value],
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
    sp: &super::slot_perm::FlatSlotPerm,
) {
    let Some(&first_perm) = survivors.first() else {
        return;
    };
    if survivors.len() == 2 {
        prune_permuted_slot_two_survivors(dst_slot, ordered_values, survivors, orbit, sp);
        return;
    }
    let gidx = sp.slot_group_idx[dst_slot];
    if gidx != u16::MAX
        && ordered_values.len() <= 64
        && sp.group_slots[usize::from(gidx)]
            .iter()
            .all(|&s| !ordered_values[usize::from(s)].has_model_atom())
    {
        prune_permuted_slot_fixed_vals(dst_slot, ordered_values, survivors, next_survivors, sp);
        return;
    }
    let mut best_perm = first_perm;
    let mut best_val = ordered_values[sp.src_slot(best_perm, dst_slot)];
    next_survivors.clear();
    next_survivors.push(best_perm);
    for &perm_idx in &survivors[1..] {
        let cand_val = ordered_values[sp.src_slot(perm_idx, dst_slot)];
        let ord = cmp_permuted(
            cand_val,
            PermRef::from_orbit(orbit, perm_idx),
            best_val,
            PermRef::from_orbit(orbit, best_perm),
            orbit,
        );
        match ord {
            Ordering::Less => {
                best_perm = perm_idx;
                best_val = cand_val;
                next_survivors.clear();
                next_survivors.push(perm_idx);
            }
            Ordering::Equal => next_survivors.push(perm_idx),
            Ordering::Greater => {}
        }
    }
    std::mem::swap(survivors, next_survivors);
}

fn prune_model_slot(
    name: &crate::TextData,
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    cmp_mode: SlotCompare<'_>,
    orbit: &OrbitInfo,
) -> Result<SlotPruneOutcome, SymmetryError> {
    let Some(src_id) = orbit.lookup_model(name) else {
        return Ok(SlotPruneOutcome::FIXED);
    };
    let mut best_id: Option<u8> = None;
    next_survivors.clear();
    for &perm_idx in survivors.iter() {
        let img_id = orbit.perm_table(perm_idx)[usize::from(src_id)];
        match best_id {
            None => {
                best_id = Some(img_id);
                next_survivors.push(perm_idx);
            }
            Some(cur_best) if cur_best == img_id => next_survivors.push(perm_idx),
            Some(cur_best) => {
                let cand = &orbit.id_to_value[usize::from(img_id)];
                let best = &orbit.id_to_value[usize::from(cur_best)];
                match cmp_mode.compare(cand, best, true)? {
                    Ordering::Less => {
                        best_id = Some(img_id);
                        next_survivors.clear();
                        next_survivors.push(perm_idx);
                    }
                    Ordering::Equal => next_survivors.push(perm_idx),
                    Ordering::Greater => {}
                }
            }
        }
    }
    std::mem::swap(survivors, next_survivors);
    let best_value =
        best_id.and_then(|id| (id != src_id).then(|| orbit.id_to_value[usize::from(id)].clone()));
    Ok(SlotPruneOutcome {
        moved_mask: 1_u64 << src_id,
        best_value,
        locked: true,
    })
}

pub(super) fn record_winning_candidate(
    best: &mut Option<Vec<Value>>,
    candidate: &mut [Option<Value>],
    ordered_values: &[&Value],
) {
    let best_vec = best.get_or_insert_with(|| Vec::with_capacity(ordered_values.len()));
    best_vec.clear();
    for (applied, &original) in candidate.iter_mut().zip(ordered_values.iter()) {
        best_vec.push(applied.take().unwrap_or_else(|| original.clone()));
    }
}

pub(super) fn candidate_differs_from_best(
    best: Option<&[Value]>,
    candidate: &[Option<Value>],
    ordered_values: &[&Value],
) -> bool {
    candidate
        .iter()
        .zip(ordered_values)
        .enumerate()
        .any(|(slot, (applied, original))| {
            let image = applied.as_ref().unwrap_or(original);
            let minimum = best.map_or(*original, |best| &best[slot]);
            !image.same_representation(minimum) && !crate::equal_value(image, minimum)
        })
}

pub(super) fn prune_slot_key_zero_alloc(
    value: &Value,
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => {}
        Repr::Model(name) => {
            prune_model_slot_key(name, survivors, next_survivors, orbit);
        }
        _ => prune_compound_slot_key(value, survivors, next_survivors, orbit),
    }
}

fn prune_model_slot_key(
    name: &crate::TextData,
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    let Some(src_id) = orbit.lookup_model(name) else {
        return;
    };
    let mut best_id = u8::MAX;
    next_survivors.clear();
    for &perm_idx in survivors.iter() {
        let img_id = orbit.perm_table(perm_idx)[usize::from(src_id)];
        match img_id.cmp(&best_id) {
            Ordering::Less => {
                best_id = img_id;
                next_survivors.clear();
                next_survivors.push(perm_idx);
            }
            Ordering::Equal => next_survivors.push(perm_idx),
            Ordering::Greater => {}
        }
    }
    std::mem::swap(survivors, next_survivors);
}

fn prune_compound_slot_key(
    value: &Value,
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    if lookup_sig_fixed(orbit.group_id, value) {
        return;
    }
    if survivors.len() == 2 {
        let perm_l = PermRef::from_orbit(orbit, survivors[1]);
        let perm_r = PermRef::from_orbit(orbit, survivors[0]);
        let ord = match &value.0 {
            Repr::Set(set) => cmp_same_set_two_perms(set, perm_l, perm_r, orbit),
            _ => cmp_permuted(value, perm_l, value, perm_r, orbit),
        };
        match ord {
            Ordering::Less => {
                survivors[0] = survivors[1];
                survivors.truncate(1);
            }
            Ordering::Greater => survivors.truncate(1),
            Ordering::Equal => {}
        }
        return;
    }
    let moved_mask = scan_moved_mask(value, orbit);
    if moved_mask == 0 {
        return;
    }
    let mut touched_inline = [0_usize; 8];
    let touched_heap;
    let touched: &[usize] = if orbit.num_orbits() <= touched_inline.len() {
        let mut n = 0_usize;
        for (idx, &orbit_mask) in orbit.orbit_masks.iter().enumerate() {
            if (moved_mask & orbit_mask) != 0 {
                touched_inline[n] = idx;
                n += 1;
            }
        }
        &touched_inline[..n]
    } else {
        touched_heap = collect_touched_orbits(moved_mask, orbit);
        &touched_heap
    };
    if touched.is_empty() {
        return;
    }
    if touched.len() == 1 {
        prune_single_orbit_key_zero_alloc(value, touched[0], survivors, next_survivors, orbit);
    } else {
        prune_multi_orbit_key_zero_alloc(value, touched, survivors, next_survivors, orbit);
    }
}

struct BestPermCompare<'a> {
    value: &'a Value,
    best_perm: Option<usize>,
    best_set_order: Option<IndexOrder>,
    best_model_bits: Option<u64>,
    win_gen: u16,
}

impl<'a> BestPermCompare<'a> {
    const fn new(value: &'a Value) -> Self {
        Self {
            value,
            best_perm: None,
            best_set_order: None,
            best_model_bits: None,
            win_gen: 0,
        }
    }

    fn compare_set_against_best(
        set: &crate::SetData,
        best_ord: &IndexOrder,
        perm_l: PermRef<'_>,
        perm_r: PermRef<'_>,
        orbit: &OrbitInfo,
    ) -> (Ordering, Option<IndexOrder>) {
        if let Some(ord) = try_cmp_same_set_sparse_diff(set, perm_l, perm_r, orbit) {
            let cand_ord = ord.is_lt().then(|| sorted_set_order(set, perm_l, orbit));
            return (ord, cand_ord);
        }
        let n = set.elements.canonical_len();
        if n >= 4 && set.elements.has_no_dups() {
            let raw = &set.elements.raw;
            let best_min = &raw[best_ord.at(0)];
            if raw
                .iter()
                .all(|elem| cmp_permuted(elem, perm_l, best_min, perm_r, orbit).is_gt())
            {
                return (Ordering::Greater, None);
            }
        }
        let cand_ord = sorted_set_order(set, perm_l, orbit);
        let ord = cmp_permuted_set_orders(set, (&cand_ord, perm_l), (best_ord, perm_r), orbit);
        (ord, Some(cand_ord))
    }

    fn record(&mut self, perm_idx: usize, orbit: &OrbitInfo) -> u16 {
        let Some(best_p) = self.best_perm else {
            self.win_gen = 1;
            self.best_perm = Some(perm_idx);
            if let Repr::Set(set) = &self.value.0
                && set.key_range.is_none()
                && set.elements.canonical_len() > 1
            {
                let perm = PermRef::from_orbit(orbit, perm_idx);
                if let Some(bits) = try_moved_model_set_bits(set, perm, orbit) {
                    self.best_model_bits = Some(bits);
                } else {
                    self.best_set_order = Some(sorted_set_order(set, perm, orbit));
                }
            }
            return 1;
        };
        if let (Repr::Set(set), Some(best_bits)) = (&self.value.0, self.best_model_bits)
            && let Some(cand_bits) =
                try_moved_model_set_bits(set, PermRef::from_orbit(orbit, perm_idx), orbit)
        {
            return match cmp_equal_card_bitmasks(cand_bits, best_bits) {
                Ordering::Less => {
                    self.win_gen = self.win_gen.saturating_add(1);
                    self.best_perm = Some(perm_idx);
                    self.best_model_bits = Some(cand_bits);
                    self.win_gen
                }
                Ordering::Equal => self.win_gen,
                Ordering::Greater => u16::MAX,
            };
        }
        let perm_l = PermRef::from_orbit(orbit, perm_idx);
        let perm_r = PermRef::from_orbit(orbit, best_p);
        let (ord, cand_order) = if let (Repr::Set(set), Some(best_ord)) =
            (&self.value.0, self.best_set_order.as_ref())
        {
            Self::compare_set_against_best(set, best_ord, perm_l, perm_r, orbit)
        } else {
            (
                cmp_permuted(self.value, perm_l, self.value, perm_r, orbit),
                None,
            )
        };
        match ord {
            Ordering::Less => {
                self.win_gen = self.win_gen.saturating_add(1);
                self.best_perm = Some(perm_idx);
                if cand_order.is_some() {
                    self.best_set_order = cand_order;
                }
                self.win_gen
            }
            Ordering::Equal => self.win_gen,
            Ordering::Greater => u16::MAX,
        }
    }
}

fn prune_single_orbit_key_zero_alloc(
    value: &Value,
    orbit_idx: usize,
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    let n_actions = orbit.orbit_action_counts[orbit_idx];
    let mut act_gen_inline = [0_u16; 64];
    let mut act_gen_heap = Vec::new();
    let act_gen: &mut [u16] = if n_actions <= act_gen_inline.len() {
        &mut act_gen_inline[..n_actions]
    } else {
        act_gen_heap.resize(n_actions, 0);
        &mut act_gen_heap
    };
    let mut cmp = BestPermCompare::new(value);
    for &perm_idx in survivors.iter() {
        let act = orbit.action(perm_idx, orbit_idx);
        if act_gen[act] != 0 {
            continue;
        }
        act_gen[act] = cmp.record(perm_idx, orbit);
    }
    let win_gen = cmp.win_gen;
    filter_survivors(survivors, next_survivors, |p| {
        act_gen[orbit.action(p, orbit_idx)] == win_gen
    });
}

fn prune_multi_orbit_inline_key(
    value: &Value,
    touched: &[usize],
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    let mut keys = [0_u64; 16];
    let mut key_gen = [0_u16; 16];
    let mut perm_keys = [0_u8; 16];
    let mut n_keys = 0_usize;
    let mut cmp = BestPermCompare::new(value);
    for (s_idx, &perm_idx) in survivors.iter().enumerate() {
        let mut packed = 0_u64;
        for (shift_idx, &orbit_idx) in touched.iter().enumerate() {
            let act =
                u64::from(orbit.perm_orbit_actions[perm_idx * orbit.num_orbits() + orbit_idx]);
            packed |= act << (shift_idx * 16);
        }
        if let Some(pos) = keys[..n_keys].iter().position(|&k| k == packed) {
            perm_keys[s_idx] = u8::try_from(pos).unwrap_or(0);
            continue;
        }
        let idx = n_keys;
        keys[idx] = packed;
        n_keys += 1;
        perm_keys[s_idx] = u8::try_from(idx).unwrap_or(0);
        key_gen[idx] = cmp.record(perm_idx, orbit);
    }
    let win_gen = cmp.win_gen;
    next_survivors.clear();
    for (&p, &k) in survivors.iter().zip(perm_keys.iter()) {
        if key_gen[usize::from(k)] == win_gen {
            next_survivors.push(p);
        }
    }
    std::mem::swap(survivors, next_survivors);
}

fn prune_multi_orbit_key_zero_alloc(
    value: &Value,
    touched: &[usize],
    survivors: &mut Vec<usize>,
    next_survivors: &mut Vec<usize>,
    orbit: &OrbitInfo,
) {
    if survivors.len() <= 16 && touched.len() <= 4 {
        prune_multi_orbit_inline_key(value, touched, survivors, next_survivors, orbit);
        return;
    }
    let mut key_to_idx: FastHashMap<RestrictionKey, usize> = FastHashMap::default();
    let mut key_gen: Vec<u16> = Vec::new();
    let mut perm_keys: Vec<usize> = Vec::with_capacity(survivors.len());
    let mut cmp = BestPermCompare::new(value);
    for &perm_idx in survivors.iter() {
        let key = orbit.restriction_key(perm_idx, touched);
        if let Some(&idx) = key_to_idx.get(&key) {
            perm_keys.push(idx);
            continue;
        }
        let idx = key_gen.len();
        key_to_idx.insert(key, idx);
        perm_keys.push(idx);
        key_gen.push(cmp.record(perm_idx, orbit));
    }
    let win_gen = cmp.win_gen;
    next_survivors.clear();
    for (&p, &k) in survivors.iter().zip(perm_keys.iter()) {
        if key_gen[k] == win_gen {
            next_survivors.push(p);
        }
    }
    std::mem::swap(survivors, next_survivors);
}
