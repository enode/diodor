use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::{Entry, Indexed, MapData, Native, Repr, SetData, Value, native::Indices};

use super::cache::{
    ChildSummary, PermElemCacheEntry, RANK_DOMAIN_CACHE_SIZE, RankDomainCacheEntry,
    SubvalueCacheEntry, SubvalueSummary, finish_subvalue_summary_in, lookup_perm_elem_cache_in,
    lookup_rank_domain_in, store_perm_elem_cache_in, try_cached_fixed_summary_in,
};
use super::group::FastPermCtx;
use super::{
    ModelPermutation, NESTING_LIMIT, SymmetryError, WORK_LIMIT, check_key_depth, spend, storage_id,
    update_items,
};

const SMALL_SET_INSERTION_SORT_LIMIT: usize = 16;

impl ModelPermutation {
    pub(super) fn from_function(value: &Value, budget: &mut usize) -> Result<Self, SymmetryError> {
        match &value.0 {
            Repr::Function(_) => {}
            Repr::IntervalFunction(_) => return Err(SymmetryError::IntervalFunction),
            _ => return Err(SymmetryError::ExpectedSetOfFunctions),
        }
        let mut domain = BTreeSet::new();
        let mut range = BTreeSet::new();
        let mut renamed = BTreeMap::new();
        for (key, value) in value.entries()? {
            spend(budget, 1)?;
            let (Repr::Model(source), Repr::Model(target)) = (&key.0, &value.0) else {
                return Err(SymmetryError::ExpectedModelValues);
            };
            if key.model_type() != value.model_type() {
                return Err(SymmetryError::CrossModelType {
                    source: source.text.to_string(),
                    target: target.text.to_string(),
                });
            }
            domain.insert(Arc::clone(&source.text));
            range.insert(Arc::clone(&target.text));
            if source.text != target.text {
                renamed.insert(Arc::clone(&source.text), Arc::clone(&target.text));
            }
        }
        if domain != range {
            return Err(SymmetryError::NotBijective);
        }
        debug_assert!(
            renamed.iter().all(|(k, v)| k != v),
            "ModelPermutation must not store fixed points"
        );
        Ok(Self(renamed))
    }

    /// Apply self and then right. Their domains may overlap.
    pub(super) fn then(&self, right: &Self, budget: &mut usize) -> Result<Self, SymmetryError> {
        spend(budget, 1 + self.0.len() + right.0.len())?;
        let mut result = BTreeMap::new();
        for (source, mid) in &self.0 {
            let target = right.0.get(mid).unwrap_or(mid);
            if source != target {
                result.insert(Arc::clone(source), Arc::clone(target));
            }
        }
        for (source, target) in &right.0 {
            if !self.0.contains_key(source) {
                result.insert(Arc::clone(source), Arc::clone(target));
            }
        }
        debug_assert!(
            result.iter().all(|(k, v)| k != v),
            "composed ModelPermutation must not store fixed points"
        );
        Ok(Self(result))
    }

    /// Returns the image of a model name, or the name itself when fixed.
    #[must_use]
    pub fn image_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.0.get(name).map_or(name, |image| image.as_ref())
    }

    /// Substitutes model names recursively in a concrete value.
    ///
    /// # Errors
    ///
    /// A nonidentity permutation can fail on an interval-backed function,
    /// during native map operations, or when it exceeds a work or nesting budget.
    pub fn apply(&self, value: &Value, native: Native<'_>) -> Result<Value, SymmetryError> {
        if self.0.is_empty() {
            return Ok(value.clone());
        }
        let mut budget = WORK_LIMIT;
        Ok(self
            .apply_inner(value, native, &mut budget, NESTING_LIMIT)?
            .unwrap_or_else(|| value.clone()))
    }

    pub(super) fn apply_inner(
        &self,
        value: &Value,
        native: Native<'_>,
        budget: &mut usize,
        depth: usize,
    ) -> Result<Option<Value>, SymmetryError> {
        let depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
        spend(budget, 1)?;
        Ok(match &value.0 {
            Repr::Model(name) => self.0.get(&name.text).map(Value::model),
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => None,
            Repr::Tuple(values) => update_items(&values.elements, |item| {
                self.apply_inner(item, native, budget, depth)
            })?
            .map(Value::tuple)
            .transpose()?,
            Repr::Set(set) => update_items(&set.elements.raw, |item| {
                self.apply_inner(item, native, budget, depth)
            })?
            .map(Value::set),
            Repr::Record(entries) | Repr::Function(entries) => {
                self.apply_map_entries(entries, value.kind(), native, budget, depth)?
            }
            Repr::IntervalFunction(_) => return Err(SymmetryError::IntervalFunction),
        })
    }

    fn apply_map_entries(
        &self,
        entries: &MapData,
        kind: crate::Kind,
        native: Native<'_>,
        budget: &mut usize,
        depth: usize,
    ) -> Result<Option<Value>, SymmetryError> {
        debug_assert_eq!(
            entries.domain.keys.len(),
            entries.values.len(),
            "MapData domain/values length mismatch"
        );
        for key in &entries.domain.keys {
            check_key_depth(key, depth)?;
        }
        let order = native.map_indices(entries)?;
        let len = entries.values.len();
        let mut new_values: Option<Vec<Value>> = None;
        for (index, pos) in order.positions().enumerate() {
            let val = &entries.values[pos];
            if let Some(image) = self.apply_inner(val, native, budget, depth)? {
                let vec = new_values.get_or_insert_with(|| {
                    order
                        .positions()
                        .take(index)
                        .map(|prev_pos| entries.values[prev_pos].clone())
                        .collect()
                });
                vec.push(image);
            } else if let Some(vec) = &mut new_values {
                vec.push(val.clone());
            }
        }
        if kind == crate::Kind::Record {
            if len > 0 {
                depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
                spend(budget, len)?;
            }
            let Some(values) = new_values else {
                return Ok(None);
            };
            let mapped: Vec<_> = order
                .positions()
                .zip(values)
                .map(|(pos, val)| (entries.domain.keys[pos].clone(), val))
                .collect();
            return Ok(Some(Value::explicit_map(mapped, kind)?));
        }
        self.apply_function_keys((entries, &order, kind), new_values, native, budget, depth)
    }

    fn apply_function_keys(
        &self,
        (entries, order, kind): (&MapData, &Indices<'_>, crate::Kind),
        new_values: Option<Vec<Value>>,
        native: Native<'_>,
        budget: &mut usize,
        depth: usize,
    ) -> Result<Option<Value>, SymmetryError> {
        if let Some(values) = new_values {
            let mapped = order
                .positions()
                .zip(values)
                .map(|(pos, val)| {
                    let key = &entries.domain.keys[pos];
                    let mapped_key = self
                        .apply_inner(key, native, budget, depth)?
                        .unwrap_or_else(|| key.clone());
                    Ok((mapped_key, val))
                })
                .collect::<Result<Vec<_>, SymmetryError>>()?;
            return Ok(Some(Value::explicit_map(mapped, kind)?));
        }
        let mut mapped: Option<Vec<(Value, Value)>> = None;
        for (index, pos) in order.positions().enumerate() {
            let key = &entries.domain.keys[pos];
            let val = &entries.values[pos];
            if let Some(mapped_key) = self.apply_inner(key, native, budget, depth)? {
                let vec = mapped.get_or_insert_with(|| {
                    order
                        .positions()
                        .take(index)
                        .map(|prev_pos| {
                            (
                                entries.domain.keys[prev_pos].clone(),
                                entries.values[prev_pos].clone(),
                            )
                        })
                        .collect()
                });
                vec.push((mapped_key, val.clone()));
            } else if let Some(vec) = &mut mapped {
                vec.push((key.clone(), val.clone()));
            }
        }
        mapped
            .map(|entries| Value::explicit_map(entries, kind))
            .transpose()
            .map_err(Into::into)
    }
}

fn sort_permuted_set_elements(elems: &mut Vec<Value>, had_dups: bool) {
    if elems.len() <= SMALL_SET_INSERTION_SORT_LIMIT {
        for i in 1..elems.len() {
            let mut j = i;
            while j > 0 && crate::key::compare(&elems[j], &elems[j - 1]).is_lt() {
                elems.swap(j, j - 1);
                j -= 1;
            }
        }
    } else {
        elems.sort_unstable_by(crate::key::compare);
    }
    if had_dups {
        elems.dedup_by(|a, b| crate::key::compare(a, b).is_eq());
    }
}

fn build_permuted_set(mut elems: Vec<Value>, had_dups: bool) -> Value {
    if elems.is_empty() {
        return Value::empty_set();
    }
    sort_permuted_set_elements(&mut elems, had_dups);
    let elements = Indexed::eager(elems.into_boxed_slice(), None);
    let key_range = crate::key::contiguous_range(&elements);
    let hash = crate::key::hash_set_data(&elements, key_range);
    Value(Repr::Set(Arc::new(SetData::new(
        elements, false, key_range, hash,
    ))))
}

#[inline]
fn try_apply_scalar_fast(
    value: &Value,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<Option<(Option<Value>, SubvalueSummary)>, SymmetryError> {
    match &value.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            Ok(Some((
                None,
                SubvalueSummary {
                    moved_mask: 0,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: true,
                },
            )))
        }
        Repr::Model(name) => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            let (applied, child) = apply_model_fast(name, ctx);
            Ok(Some((
                applied,
                SubvalueSummary {
                    moved_mask: child.moved_mask,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: true,
                },
            )))
        }
        _ if !value.has_model_atom() => {
            depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
            spend(budget, 1)?;
            Ok(Some((
                None,
                SubvalueSummary {
                    moved_mask: 0,
                    max_depth: 1,
                    work_cost: 1,
                    self_compare_safe: value.is_self_compare_safe(),
                },
            )))
        }
        _ => Ok(None),
    }
}

pub(super) struct ApplyCaches<'a> {
    pub(super) summary: &'a mut Vec<Option<SubvalueCacheEntry>>,
    pub(super) perm_elem: &'a mut Vec<Option<PermElemCacheEntry>>,
    pub(super) rank_domain: &'a mut [Option<RankDomainCacheEntry>; RANK_DOMAIN_CACHE_SIZE],
}

pub(super) fn apply_fast_cached(
    value: &Value,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<(Option<Value>, SubvalueSummary), SymmetryError> {
    crate::worker_caches::with(|caches| {
        let mut summary = caches.subvalue_summary_cache.borrow_mut();
        let mut perm_elem = caches.perm_elem_cache.borrow_mut();
        let mut rank_domain = caches.rank_domain_cache.borrow_mut();
        let mut apply_caches = ApplyCaches {
            summary: &mut summary,
            perm_elem: &mut perm_elem,
            rank_domain: &mut rank_domain,
        };
        apply_fast_cached_in(value, native, budget, depth, ctx, &mut apply_caches)
    })
}

pub(super) fn apply_fast_cached_in(
    value: &Value,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, SubvalueSummary), SymmetryError> {
    if let Some(res) = try_apply_scalar_fast(value, budget, depth, ctx)? {
        return Ok(res);
    }
    let ptr = storage_id(value);
    if let Some(ptr_addr) = ptr
        && let Some((cached, summary)) = lookup_perm_elem_cache_in(
            caches.perm_elem,
            ctx.group_id,
            ctx.perm_idx,
            ptr_addr,
            value,
            depth,
        )
    {
        spend(
            budget,
            usize::try_from(summary.work_cost).unwrap_or(usize::MAX),
        )?;
        return Ok((cached, summary));
    }
    if let Some(summary) = try_cached_fixed_summary_in(caches.summary, value, budget, depth, ctx)? {
        return Ok((None, summary));
    }
    let budget_before = *budget;
    let inner_depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, 1)?;
    let (applied, child) =
        apply_fast_cached_inner(value, native, budget, inner_depth, ctx, caches)?;
    let summary = build_apply_summary(caches.summary, value, budget_before, *budget, child, ctx);
    if let Some(ptr_addr) = ptr
        && summary.work_cost < u32::MAX
        && summary.max_depth < u16::MAX
    {
        store_perm_elem_cache_in(
            caches.perm_elem,
            ctx.group_id,
            ctx.perm_idx,
            ptr_addr,
            value,
            applied.as_ref(),
            summary,
        );
    }
    Ok((applied, summary))
}

#[inline]
fn build_apply_summary(
    summary_cache: &mut Vec<Option<SubvalueCacheEntry>>,
    value: &Value,
    budget_before: usize,
    budget_after: usize,
    child: ChildSummary,
    ctx: FastPermCtx<'_>,
) -> SubvalueSummary {
    if child.moved_mask == 0 {
        return finish_subvalue_summary_in(
            summary_cache,
            value,
            budget_before,
            budget_after,
            child,
            ctx.group_id,
        );
    }
    SubvalueSummary {
        moved_mask: child.moved_mask,
        max_depth: child.max_depth.saturating_add(1),
        work_cost: u32::try_from(budget_before.saturating_sub(budget_after)).unwrap_or(u32::MAX),
        self_compare_safe: child.self_compare_safe,
    }
}

fn try_apply_moved_model_set(
    set: &SetData,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
) -> Result<Option<(Option<Value>, ChildSummary)>, SymmetryError> {
    let n = set.elements.canonical_len();
    let canon = set.elements.canonical_order_cow();
    let mut src_mask = 0_u64;
    let mut img_mask = 0_u64;
    for i in 0..n {
        let elem = &set.elements.raw[canon.as_deref().map_or(i, |o| o[i])];
        let Repr::Model(name) = &elem.0 else {
            return Ok(None);
        };
        let Some(id) = ctx.orbit.lookup_model(name) else {
            return Ok(None);
        };
        src_mask |= 1_u64 << id;
        img_mask |= 1_u64 << ctx.perm_table[usize::from(id)];
    }
    depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, set.elements.raw.len())?;
    let child = ChildSummary {
        moved_mask: src_mask,
        max_depth: 1,
        self_compare_safe: set.elements.raw.len() <= 1,
    };
    if img_mask == src_mask && canon.is_none() {
        return Ok(Some((None, child)));
    }
    let mut elems = Vec::with_capacity(n);
    let mut sum = 0_u64;
    let mut bits = img_mask;
    while bits != 0 {
        let img_id = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
        bits &= bits - 1;
        elems.push(ctx.orbit.id_to_value[img_id].clone());
        sum = sum.wrapping_add(crate::key::mix_set_elem(ctx.orbit.moved_hashes[img_id]));
    }
    let elements = Indexed::eager(elems.into_boxed_slice(), None);
    let hash = crate::key::finalize_set_hash(n, sum);
    let sym_flags = crate::SYM_HAS_MODEL | if n > 1 { crate::SYM_UNSAFE_SELF_CMP } else { 0 };
    Ok(Some((
        Some(Value(Repr::Set(Arc::new(SetData::with_flags(
            elements, false, sym_flags, None, hash,
        ))))),
        child,
    )))
}

fn apply_fast_cached_inner(
    value: &Value,
    native: Native<'_>,
    budget: &mut usize,
    inner_depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    Ok(match &value.0 {
        Repr::Model(name) => apply_model_fast(name, ctx),
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => (None, ChildSummary::EMPTY),
        Repr::Interval(_) => (
            None,
            ChildSummary {
                self_compare_safe: false,
                ..ChildSummary::EMPTY
            },
        ),
        Repr::Tuple(values) => {
            let (updated, child) = apply_items_fast_cached(
                &values.elements,
                native,
                budget,
                inner_depth,
                ctx,
                caches,
            )?;
            (updated.map(Value::tuple).transpose()?, child)
        }
        Repr::Set(set) => {
            if let Some(res) = try_apply_moved_model_set(set, budget, inner_depth, ctx)? {
                return Ok(res);
            }
            let (updated, mut child) = apply_items_fast_cached(
                &set.elements.raw,
                native,
                budget,
                inner_depth,
                ctx,
                caches,
            )?;
            child.self_compare_safe = set.elements.raw.is_empty()
                || (set.elements.raw.len() == 1 && child.self_compare_safe);
            let had_dups = set.elements.canonical_len() < set.elements.raw.len();
            (
                updated.map(|elems| build_permuted_set(elems, had_dups)),
                child,
            )
        }
        Repr::Record(entries) => {
            apply_record_fast_cached(entries, native, budget, inner_depth, ctx, caches)?
        }
        Repr::Function(entries) => {
            apply_function_fast_cached(entries, native, budget, inner_depth, ctx, caches)?
        }
        Repr::IntervalFunction(_) => return Err(SymmetryError::IntervalFunction),
    })
}

#[inline]
fn apply_model_fast(name: &crate::TextData, ctx: FastPermCtx<'_>) -> (Option<Value>, ChildSummary) {
    let Some(id) = ctx.orbit.lookup_model(name) else {
        return (None, ChildSummary::EMPTY);
    };
    let img_id = ctx.perm_table[usize::from(id)];
    let applied = (img_id != id).then(|| ctx.orbit.id_to_value[usize::from(img_id)].clone());
    (
        applied,
        ChildSummary {
            moved_mask: 1_u64 << id,
            max_depth: 0,
            self_compare_safe: true,
        },
    )
}

fn apply_items_fast_cached(
    items: &[Value],
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Vec<Value>>, ChildSummary), SymmetryError> {
    let mut child = ChildSummary::EMPTY;
    let updated = update_items(items, |item| {
        let (mapped, summary) = apply_fast_cached_in(item, native, budget, depth, ctx, caches)?;
        child.merge(summary);
        Ok(mapped)
    })?;
    Ok((updated, child))
}

fn apply_record_fast_cached(
    entries: &MapData,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    let len = entries.values.len();
    let mut child = ChildSummary::EMPTY;
    if len > 0 {
        depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
        spend(budget, len)?;
        child.max_depth = 1;
    }
    let updated = update_items(&entries.values, |val| match &val.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => {
            spend(budget, 1)?;
            Ok(None)
        }
        Repr::Model(name) => {
            spend(budget, 1)?;
            let (mapped, leaf) = apply_model_fast(name, ctx);
            child.moved_mask |= leaf.moved_mask;
            Ok(mapped)
        }
        _ => {
            let (mapped, summary) = apply_fast_cached_in(val, native, budget, depth, ctx, caches)?;
            child.merge(summary);
            Ok(mapped)
        }
    })?;
    let Some(new_values) = updated else {
        return Ok((None, child));
    };
    let values = new_values.into_boxed_slice();
    let hash = crate::key::hash_domain_values(&entries.domain, &values);
    Ok((
        Some(Value(Repr::Record(Arc::new(MapData::with_flags(
            Arc::clone(&entries.domain),
            values,
            hash,
            entries.sym_flags,
        ))))),
        child,
    ))
}

fn apply_function_fast_cached(
    entries: &MapData,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    if let Some(result) = try_apply_rank_function_fast(entries, native, budget, depth, ctx, caches)?
    {
        return Ok(result);
    }
    apply_function_general_fast_cached(entries, native, budget, depth, ctx, caches)
}

pub(super) fn check_rank_function_domain(
    entries: &MapData,
    ctx: FastPermCtx<'_>,
) -> Option<([u8; 64], [u8; 64], u64, bool)> {
    let len = entries.domain.keys.len();
    if len == 0 || len > 64 {
        return None;
    }
    let mut id_to_pos = [u8::MAX; 64];
    let mut key_ids = [u8::MAX; 64];
    let mut key_moved_mask = 0_u64;
    for (idx, key) in entries.domain.keys.iter().enumerate() {
        let Repr::Model(name) = &key.0 else {
            return None;
        };
        if let Some(id) = ctx.orbit.lookup_model(name) {
            id_to_pos[usize::from(id)] = u8::try_from(idx).ok()?;
            key_ids[idx] = id;
            key_moved_mask |= 1_u64 << id;
        }
    }
    let mut domain_changed = false;
    for &id in &key_ids[..len] {
        if id != u8::MAX {
            let img_id = ctx.perm_table[usize::from(id)];
            if img_id != id {
                domain_changed = true;
            }
            if id_to_pos[usize::from(img_id)] == u8::MAX {
                return None;
            }
        }
    }
    Some((id_to_pos, key_ids, key_moved_mask, domain_changed))
}

fn apply_rank_function_values(
    entries: &MapData,
    (id_to_pos, key_ids, key_moved_mask, domain_changed): (&[u8], &[u8], u64, bool),
    (native, budget, depth, ctx): (Native<'_>, &mut usize, usize, FastPermCtx<'_>),
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    let len = entries.values.len();
    depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, len)?;
    let mut child = ChildSummary {
        moved_mask: key_moved_mask,
        max_depth: 1,
        self_compare_safe: true,
    };
    if !domain_changed {
        let updated = update_items(&entries.values, |val| {
            let (mapped, summary) = apply_fast_cached_in(val, native, budget, depth, ctx, caches)?;
            child.merge(summary);
            Ok(mapped)
        })?;
        let Some(new_values) = updated else {
            return Ok((None, child));
        };
        return Ok((Some(build_same_domain_function(entries, new_values)), child));
    }
    let inv_table = ctx.orbit.inv_perm_table(ctx.perm_idx);
    let mut new_values = Vec::with_capacity(len);
    for (dst_idx, &dst_id) in key_ids.iter().enumerate().take(len) {
        let src_idx = if dst_id == u8::MAX {
            dst_idx
        } else {
            usize::from(id_to_pos[usize::from(inv_table[usize::from(dst_id)])])
        };
        let src_val = &entries.values[src_idx];
        let mapped = match &src_val.0 {
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => {
                spend(budget, 1)?;
                src_val.clone()
            }
            Repr::Model(name) => {
                spend(budget, 1)?;
                let (m, leaf) = apply_model_fast(name, ctx);
                child.moved_mask |= leaf.moved_mask;
                m.unwrap_or_else(|| src_val.clone())
            }
            _ if !src_val.has_model_atom() => {
                spend(budget, 1)?;
                child.self_compare_safe &= src_val.is_self_compare_safe();
                src_val.clone()
            }
            _ => {
                let (m, summary) =
                    apply_fast_cached_in(src_val, native, budget, depth, ctx, caches)?;
                child.merge(summary);
                m.unwrap_or_else(|| src_val.clone())
            }
        };
        new_values.push(mapped);
    }
    Ok((Some(build_same_domain_function(entries, new_values)), child))
}

fn try_apply_rank_function_fast(
    entries: &MapData,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<Option<(Option<Value>, ChildSummary)>, SymmetryError> {
    if let Some(cached) = lookup_rank_domain_in(caches.rank_domain, &entries.domain, ctx.orbit) {
        let id_to_pos = cached.id_to_pos;
        let key_ids = cached.key_ids;
        let key_moved_mask = cached.key_moved_mask;
        let domain_changed = (key_moved_mask & ctx.perm_mask) != 0;
        return apply_rank_function_values(
            entries,
            (&id_to_pos, &key_ids, key_moved_mask, domain_changed),
            (native, budget, depth, ctx),
            caches,
        )
        .map(Some);
    }
    let Some((id_to_pos, key_ids, key_moved_mask, domain_changed)) =
        check_rank_function_domain(entries, ctx)
    else {
        return Ok(None);
    };
    apply_rank_function_values(
        entries,
        (&id_to_pos, &key_ids, key_moved_mask, domain_changed),
        (native, budget, depth, ctx),
        caches,
    )
    .map(Some)
}

fn build_same_domain_function(entries: &MapData, new_values: Vec<Value>) -> Value {
    let values = new_values.into_boxed_slice();
    let hash = crate::key::hash_domain_values(&entries.domain, &values);
    Value(Repr::Function(Arc::new(MapData::with_flags(
        Arc::clone(&entries.domain),
        values,
        hash,
        entries.sym_flags,
    ))))
}

fn apply_function_general_fast_cached(
    entries: &MapData,
    native: Native<'_>,
    budget: &mut usize,
    depth: usize,
    ctx: FastPermCtx<'_>,
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    for key in &entries.domain.keys {
        check_key_depth(key, depth)?;
    }
    let order = native.map_indices(entries)?;
    let mut child = ChildSummary::EMPTY;
    let mut new_values: Option<Vec<Value>> = None;
    for (index, pos) in order.positions().enumerate() {
        let val = &entries.values[pos];
        let (applied, summary) = apply_fast_cached_in(val, native, budget, depth, ctx, caches)?;
        child.merge(summary);
        if let Some(image) = applied {
            let vec = new_values.get_or_insert_with(|| {
                order
                    .positions()
                    .take(index)
                    .map(|prev_pos| entries.values[prev_pos].clone())
                    .collect()
            });
            vec.push(image);
        } else if let Some(vec) = &mut new_values {
            vec.push(val.clone());
        }
    }
    finish_general_function_keys(
        (entries, &order),
        (new_values, child),
        (native, budget, depth, ctx),
        caches,
    )
}

fn finish_general_function_keys(
    (entries, order): (&MapData, &Indices<'_>),
    (new_values, mut child): (Option<Vec<Value>>, ChildSummary),
    (native, budget, depth, ctx): (Native<'_>, &mut usize, usize, FastPermCtx<'_>),
    caches: &mut ApplyCaches<'_>,
) -> Result<(Option<Value>, ChildSummary), SymmetryError> {
    if let Some(values) = new_values {
        let mut mapped = Vec::with_capacity(values.len());
        for (pos, val) in order.positions().zip(values) {
            let key = &entries.domain.keys[pos];
            let (applied_key, summary) =
                apply_fast_cached_in(key, native, budget, depth, ctx, caches)?;
            child.merge(summary);
            mapped.push((applied_key.unwrap_or_else(|| key.clone()), val));
        }
        return Ok((
            Some(Value::explicit_map(mapped, crate::Kind::Function)?),
            child,
        ));
    }
    let mut mapped: Option<Vec<Entry>> = None;
    for (index, pos) in order.positions().enumerate() {
        let key = &entries.domain.keys[pos];
        let val = &entries.values[pos];
        let (applied_key, summary) = apply_fast_cached_in(key, native, budget, depth, ctx, caches)?;
        child.merge(summary);
        if let Some(mapped_key) = applied_key {
            let vec = mapped.get_or_insert_with(|| {
                order
                    .positions()
                    .take(index)
                    .map(|prev_pos| {
                        (
                            entries.domain.keys[prev_pos].clone(),
                            entries.values[prev_pos].clone(),
                        )
                    })
                    .collect()
            });
            vec.push((mapped_key, val.clone()));
        } else if let Some(vec) = &mut mapped {
            vec.push((key.clone(), val.clone()));
        }
    }
    let result = mapped
        .map(|entries| Value::explicit_map(entries, crate::Kind::Function))
        .transpose()?;
    Ok((result, child))
}
