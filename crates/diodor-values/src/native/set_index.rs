use std::cmp::Ordering::{Equal, Greater, Less};
use std::sync::{Arc, PoisonError, Weak};

mod flat_fast;

use crate::{
    FastHashMap, IntRange, Kind, Map, MapData, ModelType, Repr, SetData, TextData, Value,
    ValueError, ValueKey, check_size,
};

use super::record::{MAX_UNIFORM_TUPLE_ARITY, find_field_pos_text};
use super::{
    BindingSource, Enumeration, Indices, MapView, Native, SetBindingOrder, SetElements, SetView,
};

impl Native<'_> {
    /// Enumerates a concrete finite set with an exact size, without expanding
    /// intervals in memory. For direct binding traversal without a native
    /// size check on the interval, use [`Native::enumerate_bindings`].
    ///
    /// # Errors
    ///
    /// Returns an error for non-sets, sets beyond TLC's size limit, failed
    /// normalization, or exact-size binding traversal ending at `i32::MAX`.
    pub fn enumerate(self, set: &Value, order: Enumeration) -> Result<SetElements<'_>, ValueError> {
        if let Repr::Interval(range) = set.0
            && order == Enumeration::Bindings
            && range.high == i32::MAX
        {
            return Err(ValueError::UnsupportedIntervalEnumeration);
        }
        let view = self.set_view(set, order)?;
        let indices = 0..view.len();
        Ok(SetElements { view, indices })
    }

    /// Borrowed zero-clone element ordering for a concrete finite set in exact
    /// [`Enumeration::Bindings`] order.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Native::enumerate`] for `Enumeration::Bindings`.
    pub fn set_binding_order(self, set: &Value) -> Result<SetBindingOrder<'_>, ValueError> {
        match &set.0 {
            Repr::Interval(range) => {
                if range.high == i32::MAX {
                    return Err(ValueError::UnsupportedIntervalEnumeration);
                }
                let _: usize = range.native_len()?;
                Ok(SetBindingOrder::Interval {
                    low: range.low,
                    high: range.high,
                })
            }
            Repr::Set(data) => {
                let indices = self.explicit_set_order(data, Enumeration::Bindings)?;
                let raw = &data.elements.raw;
                Ok(match indices.order {
                    None => SetBindingOrder::Identity(&raw[..indices.len]),
                    Some(order) => SetBindingOrder::Indexed {
                        raw,
                        order: order.into_cow(),
                    },
                })
            }
            _ => Err(ValueError::ExpectedSet { actual: set.kind() }),
        }
    }

    /// Traverses bindings in TLC order, yielding at most `limit` candidates.
    /// Explicit sets normalize before traversal. Intervals advance in constant
    /// space using TLC's signed cursor. When the upper bound is `i32::MAX`,
    /// the cursor wraps to `i32::MIN` and the traversal has no natural end.
    ///
    /// A pull beyond the limit yields [`ValueError::BindingLimitExceeded`]
    /// if another candidate exists, then the iterator ends. Stop pulling once
    /// the predicate decides the result. Callers should propagate the limit
    /// error and check any deadline before pulling and during predicate work.
    ///
    /// # Errors
    ///
    /// Returns an error before traversal for non-sets or if an explicit set
    /// cannot be sized or normalized. The binding limit error is an iterator item.
    pub fn enumerate_bindings(
        self,
        set: &Value,
        limit: u64,
    ) -> Result<impl Iterator<Item = Result<Value, ValueError>> + use<'_>, ValueError> {
        let mut source = match set.0 {
            Repr::Interval(IntRange { low, high }) => BindingSource::Interval { next: low, high },
            _ => BindingSource::Explicit(self.enumerate(set, Enumeration::Bindings)?),
        };
        let mut remaining = Some(limit);
        Ok(std::iter::from_fn(move || {
            let budget = remaining?;
            let value = match &mut source {
                BindingSource::Interval { next, high } => {
                    if *next > *high {
                        return None;
                    }
                    let value = Value::int(*next);
                    *next = next.wrapping_add(1);
                    value
                }
                BindingSource::Explicit(elements) => elements.next()?,
            };
            remaining = budget.checked_sub(1);
            Some(
                remaining
                    .map(|_| value)
                    .ok_or(ValueError::BindingLimitExceeded { limit }),
            )
        }))
    }

    /// Look up raw indices (in exact `Enumeration::Bindings` order) of all
    /// records in `set` whose named `field` equals `target`.
    ///
    /// Returns `Ok(None)` when `set` is too small, not an indexable record set,
    /// or `target` has an incompatible type so callers fall back to scanning.
    ///
    /// # Errors
    ///
    /// Propagates set-normalization errors from [`Native::set_binding_order`].
    pub fn set_record_field_bucket(
        self,
        set: &Value,
        field: &Value,
        target: &Value,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        self.set_record_field_bucket_with_order(set, field, target, false)
    }

    /// Look up raw indices (in arbitrary duplicate-free order) of all records
    /// in `set` whose named `field` equals `target`. Skips `explicit_set_order`
    /// when `set` is a uniform comparable record set.
    ///
    /// # Errors
    ///
    /// Propagates set-normalization errors when falling back to ordered indexing.
    pub fn set_record_field_bucket_unordered(
        self,
        set: &Value,
        field: &Value,
        target: &Value,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        self.set_record_field_bucket_with_order(set, field, target, true)
    }

    fn set_record_field_bucket_with_order(
        self,
        set: &Value,
        field: &Value,
        target: &Value,
        unordered: bool,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        let (Repr::Set(data), Repr::String(field_text)) = (&set.0, &field.0) else {
            return Ok(None);
        };
        if data.elements.raw.is_empty() {
            return Ok(Some(empty_bucket()));
        }
        if data.elements.raw.len() < SET_FIELD_INDEX_MIN_LEN {
            return Ok(None);
        }
        let key = FieldIndexKeyRef::RecordField(field_text);
        self.lookup_set_field_bucket(data, key, FieldProbeTarget::One(target), unordered)
    }

    /// Look up raw indices of all records in `set` whose `fields.0` equals
    /// `targets.0` and `fields.1` equals `targets.1`.
    ///
    /// # Errors
    ///
    /// Propagates set-normalization errors from [`Native::set_binding_order`].
    pub fn set_record_two_field_bucket(
        self,
        set: &Value,
        fields: (&Value, &Value),
        targets: (&Value, &Value),
        unordered: bool,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        let (Repr::Set(data), Repr::String(f1), Repr::String(f2)) =
            (&set.0, &fields.0.0, &fields.1.0)
        else {
            return Ok(None);
        };
        if data.elements.raw.is_empty() {
            return Ok(Some(empty_bucket()));
        }
        if data.elements.raw.len() < SET_TWO_FIELD_INDEX_MIN_LEN {
            return Ok(None);
        }
        let key = FieldIndexKeyRef::RecordTwoFields(f1, f2);
        self.lookup_set_field_bucket(
            data,
            key,
            FieldProbeTarget::Two(targets.0, targets.1),
            unordered,
        )
    }

    /// Look up raw indices (in exact `Enumeration::Bindings` order) of all
    /// tuples in `set` whose 0-based element `idx` (or `0` for `<<>>` when
    /// `empty_zero`) equals `target`.
    ///
    /// Returns `Ok(None)` when `set` is too small, not an indexable tuple set,
    /// or `target` has an incompatible type so callers fall back to scanning.
    ///
    /// # Errors
    ///
    /// Propagates set-normalization errors from [`Native::set_binding_order`].
    pub fn set_tuple_elem_bucket(
        self,
        set: &Value,
        idx: usize,
        empty_zero: bool,
        target: &Value,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        let Repr::Set(data) = &set.0 else {
            return Ok(None);
        };
        if data.elements.raw.is_empty() {
            return Ok(Some(empty_bucket()));
        }
        if data.elements.raw.len() < SET_FIELD_INDEX_MIN_LEN {
            return Ok(None);
        }
        let key = FieldIndexKeyRef::TupleElem { idx, empty_zero };
        self.lookup_set_field_bucket(data, key, FieldProbeTarget::One(target), false)
    }

    fn lookup_set_field_bucket(
        self,
        data: &Arc<SetData>,
        key: FieldIndexKeyRef<'_>,
        target: FieldProbeTarget<'_>,
        unordered: bool,
    ) -> Result<Option<Arc<[usize]>>, ValueError> {
        let text_order_key = self.text_order.map_or(0, |order| order.id);
        let bucket_idx = set_field_cache_bucket(data, key);
        let cached = crate::worker_caches::with(|caches| {
            let mut cache = caches.set_field_index_cache.borrow_mut();
            cache.probe(bucket_idx, data, text_order_key, unordered, key, target)
        });
        if let FieldCacheProbe::Hit(hit) = cached {
            return Ok(hit);
        }
        let (state, is_ordered) = if data.elements.raw.len() > SET_APPEND_PROV_MIN_LEN
            && matches!(
                key,
                FieldIndexKeyRef::RecordField(_) | FieldIndexKeyRef::RecordTwoFields(..)
            )
            && let Some(extended) =
                self.try_extend_set_field_index(data, key, unordered, text_order_key)
        {
            extended
        } else {
            self.build_set_field_index(data, key, unordered)?
        };
        let result = probe_field_index_state(&state, target);
        crate::worker_caches::with(|caches| {
            caches.set_field_index_cache.borrow_mut().insert(
                bucket_idx,
                data,
                text_order_key,
                !is_ordered,
                key.to_owned_key(),
                state,
            );
        });
        Ok(result)
    }

    fn build_set_field_index(
        self,
        data: &Arc<SetData>,
        key: FieldIndexKeyRef<'_>,
        unordered: bool,
    ) -> Result<(SetFieldIndexState, bool), ValueError> {
        let skip_order = unordered && is_uniform_record_set(data);
        let indices = if skip_order {
            None
        } else {
            Some(self.explicit_set_order(data, Enumeration::Bindings)?)
        };
        let state = match key {
            FieldIndexKeyRef::RecordTwoFields(f1, f2) => {
                build_two_field_index(self, data, indices.as_ref(), f1, f2)
            }
            _ => build_single_field_index(data, indices.as_ref(), key),
        };
        Ok((state, !skip_order))
    }

    fn try_extend_set_field_index(
        self,
        data: &Arc<SetData>,
        key: FieldIndexKeyRef<'_>,
        unordered: bool,
        text_order_key: u64,
    ) -> Option<(SetFieldIndexState, bool)> {
        if !unordered && self.observed_sets.is_some() {
            return None;
        }
        let (parent, base_len, added_len, added_raw) = lookup_set_append_prov(data)?;
        if parent.elements.raw.len() != base_len || data.elements.raw.len() < base_len {
            return None;
        }
        let added = &added_raw[..usize::from(added_len)];
        if !extend_record_compound_shape(&parent, data, added) {
            return None;
        }
        let parent_bucket = set_field_cache_bucket(&parent, key);
        let mut state = crate::worker_caches::with(|caches| {
            caches.set_field_index_cache.borrow().clone_state(
                parent_bucket,
                &parent,
                text_order_key,
                unordered,
                key,
            )
        })?;
        let keep_ordered = !unordered;
        let ok = match (&mut state, key) {
            (SetFieldIndexState::Indexed(index), _) => {
                self.extend_single_field_index(index, data, added, key, keep_ordered)
            }
            (SetFieldIndexState::IndexedTwo(index), FieldIndexKeyRef::RecordTwoFields(f1, f2)) => {
                self.extend_two_field_index(index, data, added, (f1, f2), keep_ordered)
            }
            _ => false,
        };
        ok.then_some((state, keep_ordered))
    }

    fn extend_single_field_index(
        self,
        index: &mut SetFieldIndex,
        data: &SetData,
        added: &[usize],
        key: FieldIndexKeyRef<'_>,
        keep_ordered: bool,
    ) -> bool {
        let raw = &data.elements.raw;
        let zero = Value::int(0);
        let mut domain_cache = [(0_usize, 0_usize); 16];
        let mut domain_cache_len = 0_usize;
        let mut key_type = Some(index.key_type.clone());
        for &raw_idx in added {
            let Some(elem) = raw.get(raw_idx) else {
                return false;
            };
            let Some(val) =
                extract_field_index_ref(elem, key, &zero, &mut domain_cache, &mut domain_cache_len)
            else {
                return false;
            };
            if !update_field_key_type(&mut key_type, val) {
                return false;
            }
            if !insert_single_bucket(&mut index.buckets, val, raw_idx, raw, keep_ordered, self) {
                return false;
            }
        }
        if let Some(updated) = key_type {
            index.key_type = updated;
        }
        true
    }

    fn extend_two_field_index(
        self,
        index: &mut SetTwoFieldIndex,
        data: &SetData,
        added: &[usize],
        (f1, f2): (&Arc<TextData>, &Arc<TextData>),
        keep_ordered: bool,
    ) -> bool {
        let raw = &data.elements.raw;
        let mut domain_cache = [(0_usize, 0_usize, None); 16];
        let mut domain_cache_len = 0_usize;
        let mut key_type1 = Some(index.key_type1.clone());
        let mut key_type2 = Some(index.key_type2.clone());
        let mut poisoned = index.poisoned_f1.to_vec();
        for &raw_idx in added {
            let Some(elem) = raw.get(raw_idx) else {
                return false;
            };
            if !flat_fast::record_all_ordered(self, elem) {
                return false;
            }
            match flat_fast::extract_two_field_or_poison(
                elem,
                f1,
                f2,
                &mut domain_cache,
                &mut domain_cache_len,
            ) {
                flat_fast::TwoFieldExtract::Both(v1, v2) => {
                    if !update_field_key_type(&mut key_type1, v1)
                        || !update_field_key_type(&mut key_type2, v2)
                    {
                        return false;
                    }
                    if !insert_two_bucket(
                        &mut index.buckets,
                        (v1, v2),
                        raw_idx,
                        raw,
                        keep_ordered,
                        self,
                    ) {
                        return false;
                    }
                }
                flat_fast::TwoFieldExtract::OnlyFirst(v1) => {
                    if !update_field_key_type(&mut key_type1, v1) {
                        return false;
                    }
                    if !poisoned.iter().any(|p| fast_index_key_eq(p, v1)) {
                        if poisoned.len() >= 8 {
                            return false;
                        }
                        poisoned.push(v1.clone());
                    }
                }
                flat_fast::TwoFieldExtract::MissingFirst => return false,
            }
        }
        if let (Some(k1), Some(k2)) = (key_type1, key_type2) {
            index.key_type1 = k1;
            index.key_type2 = k2;
            if poisoned.len() != index.poisoned_f1.len() {
                index.poisoned_f1 = poisoned.into_boxed_slice();
            }
        }
        true
    }

    /// Native membership on the stored representation. Unnormalized explicit
    /// sets use directional equality and short-circuit in storage order.
    ///
    /// # Errors
    ///
    /// Returns an error for non-sets, unsupported interval members, or a
    /// failed comparison or normalization reached during lookup.
    pub fn contains(self, set: &Value, element: &Value) -> Result<bool, ValueError> {
        match &set.0 {
            Repr::Interval(range) => interval_member(*range, element),
            Repr::Set(data) => {
                if let Some(range) = data.key_range
                    && let Repr::Int(value) = element.0
                {
                    return Ok(range.low <= value && value <= range.high);
                }
                if data.normalized {
                    self.contains_normalized(set, element)
                } else {
                    if let Some(found) = contains_uniform_atom(data, element) {
                        return Ok(found);
                    }
                    if let Some(found) = flat_fast::contains_uniform_compound(self, data, element) {
                        return Ok(found);
                    }
                    for candidate in &data.elements.raw {
                        if self.eq(candidate, element)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
            }
            _ => self.contains_normalized(set, element),
        }
    }

    /// Native membership after normalization of an explicit set. TLC uses a
    /// binary search with ordering comparisons in this case.
    ///
    /// # Errors
    ///
    /// Returns an error for non-sets, unsupported interval members, or
    /// failures sizing, normalizing, or searching the set.
    pub fn contains_normalized(self, set: &Value, element: &Value) -> Result<bool, ValueError> {
        if let Repr::Interval(range) = set.0 {
            return interval_member(range, element);
        }
        let view = self.set_view(set, Enumeration::Normalized)?;
        let mut low = 0;
        let mut high = view.len();
        while low < high {
            let mid = low + (high - low) / 2;
            match self.compare(element, &view.at(mid))? {
                Less => high = mid,
                Equal => return Ok(true),
                Greater => low = mid + 1,
            }
        }
        Ok(false)
    }

    pub(super) fn set_view(
        self,
        set: &Value,
        order: Enumeration,
    ) -> Result<SetView<'_>, ValueError> {
        match &set.0 {
            Repr::Interval(range) => Ok(SetView::Range(*range, range.native_len()?)),
            Repr::Set(set) => Ok(SetView::Explicit(
                &set.elements.raw,
                self.explicit_set_order(set, order)?,
            )),
            _ => Err(ValueError::ExpectedSet { actual: set.kind() }),
        }
    }

    pub(crate) fn explicit_set_order(
        self,
        set: &Arc<SetData>,
        order: Enumeration,
    ) -> Result<Indices<'_>, ValueError> {
        self.explicit_set_order_with_error(set, order, |error, _, _| error)
    }

    pub(crate) fn explicit_set_order_with_error(
        self,
        set: &Arc<SetData>,
        order: Enumeration,
        on_error: impl Fn(ValueError, &Value, &Value) -> ValueError,
    ) -> Result<Indices<'_>, ValueError> {
        let len = check_size(set.elements.raw.len() as u64)?;
        if order == Enumeration::Stored {
            return Ok(Indices::identity(len));
        }
        let indices = self.set_indices(set, on_error)?;
        if let Some(sets) = self.observed_sets {
            sets.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(Arc::as_ptr(set).addr())
                .or_insert_with(|| Arc::clone(set));
        }
        Ok(indices)
    }

    fn set_indices(
        self,
        set: &Arc<SetData>,
        on_error: impl Fn(ValueError, &Value, &Value) -> ValueError,
    ) -> Result<Indices<'_>, ValueError> {
        let elements = &set.elements;
        let len = elements.raw.len();
        if len <= 1 {
            return Ok(Indices::identity(len));
        }
        let first_kind = elements.raw[0].kind();
        if matches!(first_kind, Kind::Int | Kind::Bool)
            && elements.raw[1..]
                .iter()
                .all(|item| item.kind() == first_kind)
        {
            return Ok(Indices::canonical_set(set));
        }
        let text_order_key = self.text_order.map_or(0, |order| order.id);
        if len >= 3
            && let Some(cached) = lookup_set_norm_order(set, text_order_key)
        {
            return Ok(match cached {
                CachedSetOrder::Identity(cached_len) => Indices::identity(cached_len),
                CachedSetOrder::Order(order) => Indices::shared(order),
            });
        }
        if let Some(indices) = self.atom_order_set(set, true) {
            let indices = indices?;
            if len >= 3 {
                store_set_norm_order(set, text_order_key, &indices);
            }
            return Ok(indices);
        }
        // TLC uses binary insertion, including the comparison direction and
        // the first stored representative when ordering declares a duplicate.
        let mut order: Vec<usize> = Vec::with_capacity(len);
        'next_element: for (i, item) in elements.raw.iter().enumerate() {
            let mut low = 0;
            let mut high = order.len();
            while low < high {
                let mid = low + (high - low) / 2;
                let other = &elements.raw[order[mid]];
                match self
                    .compare(item, other)
                    .map_err(|error| on_error(error, item, other))?
                {
                    Less => high = mid,
                    Equal => continue 'next_element,
                    Greater => low = mid + 1,
                }
            }
            order.insert(low, i);
        }
        let indices = if order.len() == len && order.iter().copied().eq(0..len) {
            Indices::identity(len)
        } else {
            Indices::owned(order)
        };
        if len >= 3 {
            store_set_norm_order(set, text_order_key, &indices);
        }
        Ok(indices)
    }

    pub(crate) fn map_view(self, map: Map<'_>) -> Result<MapView<'_>, ValueError> {
        let indices = match map {
            Map::Range(..) => Indices::identity(map.len()),
            Map::Explicit(entries) => self.map_indices(entries)?,
        };
        Ok(MapView { map, indices })
    }

    pub(crate) fn map_indices(self, entries: &MapData) -> Result<Indices<'_>, ValueError> {
        let keys = &entries.domain.keys;
        if let Some(indices) =
            self.atom_order_slice(keys, entries.domain.canonical.as_deref(), |key| key, false)
        {
            return indices;
        }
        let duplicate = || ValueError::DuplicateDomainKey {
            kind: Kind::Function,
        };
        let mut order: Vec<_> = (0..keys.len()).collect();
        // The native function normalizer brings a minimum to the front,
        // then inserts the remaining entries without changing their pairs.
        for i in 1..order.len() {
            match self.compare(&keys[order[0]], &keys[order[i]])? {
                Greater => order.swap(0, i),
                Equal => return Err(duplicate()),
                Less => {}
            }
        }
        for i in 2..order.len() {
            let current = order[i];
            let mut at = i;
            while at > 0 {
                match self.compare(&keys[current], &keys[order[at - 1]])? {
                    Less => order[at] = order[at - 1],
                    Equal => return Err(duplicate()),
                    Greater => break,
                }
                at -= 1;
            }
            if at == 0 {
                return Err(ValueError::UnsupportedFunctionDomainOrder);
            }
            order[at] = current;
        }
        Ok(Indices::owned(order))
    }

    // Homogeneous atom ordering is total once token ranks are supplied. It
    // can use Rust's sort (or reuse the exact-key index for ints and bools).
    fn atom_order_set(
        self,
        set: &Arc<SetData>,
        dedup: bool,
    ) -> Option<Result<Indices<'_>, ValueError>> {
        let raw = &set.elements.raw;
        if raw.len() <= 1 {
            return Some(Ok(Indices::identity(raw.len())));
        }
        let kind = raw.first()?.kind();
        if !raw.iter().all(|item| item.kind() == kind) {
            return None;
        }
        match kind {
            Kind::Int | Kind::Bool => Some(Ok(Indices::canonical_set(set))),
            _ => self.atom_order_slice(raw, None, |value| value, dedup),
        }
    }

    fn atom_order_slice<'a, T>(
        self,
        raw: &'a [T],
        canonical: Option<&'a [usize]>,
        value: impl Fn(&T) -> &Value,
        dedup: bool,
    ) -> Option<Result<Indices<'a>, ValueError>> {
        let first = raw.first().map(&value);
        if raw.len() <= 1 {
            return Some(Ok(Indices::identity(raw.len())));
        }
        let kind = first?.kind();
        if !raw.iter().all(|item| value(item).kind() == kind) {
            return None;
        }
        match kind {
            Kind::Int | Kind::Bool => Some(Ok(Indices::from_canonical_slice(raw.len(), canonical))),
            Kind::String | Kind::Model => {
                let text = |i: usize| {
                    let value = value(&raw[i]);
                    value
                        .as_str()
                        .or_else(|| value.model_name())
                        .expect("text atom")
                };
                let len = raw.len();
                if dedup && (1..len).all(|i| text(i) == text(0)) {
                    return Some(Ok(Indices::identity(1)));
                }
                if let Some(tokens) = self.text_order
                    && len <= 16
                {
                    return Some(small_text_atom_order(raw, &value, tokens, dedup));
                }
                let mut order: Vec<_> = (0..len).collect();
                if let Some(tokens) = self.text_order {
                    let ranks: Option<Vec<_>> =
                        order.iter().map(|&i| tokens.token(text(i))).collect();
                    let Some(ranks) = ranks else {
                        return Some(Err(ValueError::MissingTextOrder));
                    };
                    order.sort_unstable_by_key(|&i| (ranks[i], i));
                } else {
                    order.sort_unstable_by(|&a, &b| {
                        text(a)
                            .encode_utf16()
                            .cmp(text(b).encode_utf16())
                            .then(a.cmp(&b))
                    });
                }
                if dedup {
                    order.dedup_by(|a, b| text(*a) == text(*b));
                }
                if order.len() == len && order.iter().copied().eq(0..len) {
                    Some(Ok(Indices::identity(len)))
                } else {
                    Some(Ok(Indices::owned(order)))
                }
            }
            _ => None,
        }
    }
}

fn small_text_atom_order<'a, T>(
    raw: &[T],
    value: &impl Fn(&T) -> &Value,
    tokens: &super::TextOrder,
    dedup: bool,
) -> Result<Indices<'a>, ValueError> {
    let len = raw.len();
    let mut ranks = [0_i32; 16];
    let mut strictly_sorted = true;
    let mut prev_rank = i32::MIN;
    for (i, slot) in ranks.iter_mut().enumerate().take(len) {
        let r = match &value(&raw[i]).0 {
            Repr::String(t) | Repr::Model(t) => {
                tokens.token_cached(t).ok_or(ValueError::MissingTextOrder)?
            }
            _ => return Err(ValueError::MissingTextOrder),
        };
        if i > 0 && prev_rank >= r {
            strictly_sorted = false;
        }
        prev_rank = r;
        *slot = r;
    }
    if strictly_sorted {
        return Ok(Indices::identity(len));
    }
    let mut order = [0_usize; 16];
    for (i, slot) in order.iter_mut().enumerate().take(len) {
        *slot = i;
    }
    for i in 1..len {
        let mut j = i;
        while j > 0 && (ranks[order[j]], order[j]) < (ranks[order[j - 1]], order[j - 1]) {
            order.swap(j, j - 1);
            j -= 1;
        }
    }
    let out_len = if dedup {
        let mut write = 1;
        for read in 1..len {
            if ranks[order[write - 1]] != ranks[order[read]] {
                order[write] = order[read];
                write += 1;
            }
        }
        write
    } else {
        len
    };
    Ok(Indices::owned(order[..out_len].to_vec()))
}

fn interval_member(interval: IntRange, element: &Value) -> Result<bool, ValueError> {
    match element.as_int() {
        Some(n) => Ok(interval.index_of(n).is_some()),
        None if interval.is_empty() || element.model_type() == Some(ModelType::Untyped) => {
            Ok(false)
        }
        None => Err(ValueError::IntervalMemberKind {
            actual: element.kind(),
        }),
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum SearchableAtom {
    Bool,
    Int,
    String,
    Model(ModelType),
}

#[inline]
pub(super) fn searchable_atom(value: &Value) -> Option<SearchableAtom> {
    match &value.0 {
        Repr::Bool(_) => Some(SearchableAtom::Bool),
        Repr::Int(_) => Some(SearchableAtom::Int),
        Repr::String(_) => Some(SearchableAtom::String),
        Repr::Model(name) => Some(SearchableAtom::Model(name.model_type)),
        _ => None,
    }
}

#[inline]
pub(super) fn uniform_bounds_match(atom: SearchableAtom, first: &Value, last: &Value) -> bool {
    match atom {
        SearchableAtom::Model(ModelType::Untyped) => {
            first.kind() == Kind::Model && last.kind() == Kind::Model
        }
        _ => searchable_atom(first) == Some(atom) && searchable_atom(last) == Some(atom),
    }
}

#[inline]
fn contains_uniform_atom(data: &SetData, element: &Value) -> Option<bool> {
    let atom = searchable_atom(element)?;
    let raw = &data.elements.raw;
    if raw.is_empty() {
        return Some(false);
    }
    if !data.elements.is_canonical_ready() {
        return None;
    }
    let canon_opt = data.elements.canonical_order_cow();
    match canon_opt.as_deref() {
        None => {
            if !uniform_bounds_match(atom, &raw[0], &raw[raw.len() - 1]) {
                return None;
            }
            Some(
                raw.binary_search_by(|candidate| crate::key::compare(candidate, element))
                    .is_ok(),
            )
        }
        Some(canon) => {
            let first = *canon.first()?;
            let last = *canon.last()?;
            if !uniform_bounds_match(atom, &raw[first], &raw[last]) {
                return None;
            }
            Some(
                canon
                    .binary_search_by(|&idx| crate::key::compare(&raw[idx], element))
                    .is_ok(),
            )
        }
    }
}

const SET_COMPOUND_MIN_LEN: usize = 4;
pub(crate) const SET_APPEND_PROV_MIN_LEN: usize = 8;
pub(crate) const SET_COMPOUND_CACHE_MASK: usize = 63;
pub(crate) const SET_APPEND_PROV_MASK: usize = 63;
pub(crate) const MAX_APPEND_PROV_ADDED: usize = 4;
pub(crate) const SET_NORM_CACHE_MASK: usize = 255;
const MAX_ELEM_TYPE_DEPTH: usize = 4;
const MAX_RECORD_SCHEMAS: usize = 8;

pub(crate) struct SetAppendProvSlot {
    child: Weak<SetData>,
    parent: Weak<SetData>,
    base_len: usize,
    added_len: u8,
    added_raw: [usize; MAX_APPEND_PROV_ADDED],
}

pub(crate) fn record_set_append_prov(
    child: &Arc<SetData>,
    parent: &Arc<SetData>,
    base_len: usize,
    added: &[usize],
) {
    let Ok(added_len) = u8::try_from(added.len()) else {
        return;
    };
    if added.len() > MAX_APPEND_PROV_ADDED {
        return;
    }
    let mut added_raw = [0_usize; MAX_APPEND_PROV_ADDED];
    added_raw[..added.len()].copy_from_slice(added);
    let slot_idx = set_cache_slot(child, SET_APPEND_PROV_MASK);
    let entry = SetAppendProvSlot {
        child: Arc::downgrade(child),
        parent: Arc::downgrade(parent),
        base_len,
        added_len,
        added_raw,
    };
    crate::worker_caches::with(|caches| {
        caches.set_append_prov.borrow_mut()[slot_idx] = Some(entry);
    });
}

fn lookup_set_append_prov(
    child: &Arc<SetData>,
) -> Option<(Arc<SetData>, usize, u8, [usize; MAX_APPEND_PROV_ADDED])> {
    let slot_idx = set_cache_slot(child, SET_APPEND_PROV_MASK);
    let child_ptr = Arc::as_ptr(child);
    crate::worker_caches::with(|caches| {
        let slots = caches.set_append_prov.borrow();
        let entry = slots[slot_idx].as_ref()?;
        if entry.child.as_ptr() != child_ptr || entry.child.strong_count() == 0 {
            return None;
        }
        let parent = entry.parent.upgrade()?;
        Some((parent, entry.base_len, entry.added_len, entry.added_raw))
    })
}

#[derive(Clone, Eq, PartialEq)]
enum ElemType {
    Atom(SearchableAtom),
    EmptyTuple,
    Tuple {
        allow_empty: bool,
        fields: Box<[Self]>,
    },
    Record(Box<RecordElemSchema>),
}

#[derive(Clone, Eq, PartialEq)]
struct RecordElemSchema {
    field_names: Box<[Arc<str>]>,
    field_types: Box<[ElemType]>,
}

#[derive(Clone)]
struct FlatRecordDomain {
    domain: Arc<crate::MapDomain>,
    len: usize,
    field_atoms: [Option<SearchableAtom>; 8],
}

#[derive(Clone)]
enum SetCompoundShape {
    UniformTuple(ElemType),
    UniformRecords(Box<[RecordElemSchema]>),
    FlatScalarRecords(Box<[FlatRecordDomain]>),
    Unsupported,
}

pub(crate) struct SetCompoundCacheSlot {
    set: Arc<SetData>,
    shape: SetCompoundShape,
}

enum CachedSetOrder {
    Identity(usize),
    Order(Arc<[usize]>),
}

pub(crate) struct SetNormOrderSlot {
    set: Arc<SetData>,
    text_order_key: u64,
    len: usize,
    order: Option<Arc<[usize]>>,
}

#[inline]
fn set_cache_slot(set: &Arc<SetData>, mask: usize) -> usize {
    let addr = Arc::as_ptr(set).addr();
    ((addr >> 6) ^ (addr >> 16)) & mask
}

fn lookup_set_norm_order(set: &Arc<SetData>, text_order_key: u64) -> Option<CachedSetOrder> {
    let slot_idx = set_cache_slot(set, SET_NORM_CACHE_MASK);
    crate::worker_caches::with(|caches| {
        let slots = caches.set_norm_order_cache.borrow();
        let entry = slots.get(slot_idx)?.as_ref()?;
        (entry.text_order_key == text_order_key && Arc::ptr_eq(&entry.set, set)).then(|| {
            match &entry.order {
                None => CachedSetOrder::Identity(entry.len),
                Some(order) => CachedSetOrder::Order(Arc::clone(order)),
            }
        })
    })
}

fn store_set_norm_order(set: &Arc<SetData>, text_order_key: u64, indices: &Indices<'_>) {
    let slot_idx = set_cache_slot(set, SET_NORM_CACHE_MASK);
    let order = indices.order.as_ref().map(|ord| match ord {
        super::IndexOrder::Shared(arc) => Arc::clone(arc),
        other => Arc::from(other.as_slice()),
    });
    let entry = SetNormOrderSlot {
        set: Arc::clone(set),
        text_order_key,
        len: indices.len,
        order,
    };
    crate::worker_caches::with(|caches| {
        let mut slots = caches.set_norm_order_cache.borrow_mut();
        if slots.is_empty() {
            slots.resize_with(SET_NORM_CACHE_MASK + 1, || None);
        }
        slots[slot_idx] = Some(entry);
    });
}

fn atoms_eq_safe(left: SearchableAtom, right: SearchableAtom) -> Option<SearchableAtom> {
    if left == right {
        return Some(left);
    }
    match (left, right) {
        (SearchableAtom::Model(ModelType::Untyped), SearchableAtom::Model(t))
        | (SearchableAtom::Model(t), SearchableAtom::Model(ModelType::Untyped)) => {
            Some(SearchableAtom::Model(t))
        }
        _ => None,
    }
}

fn classify_elem_type(value: &Value, depth: usize) -> Option<ElemType> {
    if depth == 0 {
        return None;
    }
    if let Some(atom) = searchable_atom(value) {
        return Some(ElemType::Atom(atom));
    }
    match &value.0 {
        Repr::Tuple(tuple) => {
            if tuple.elements.is_empty() {
                return Some(ElemType::EmptyTuple);
            }
            if tuple.elements.len() > MAX_UNIFORM_TUPLE_ARITY {
                return None;
            }
            let fields = tuple
                .elements
                .iter()
                .map(|elem| classify_elem_type(elem, depth - 1))
                .collect::<Option<Vec<_>>>()?
                .into_boxed_slice();
            Some(ElemType::Tuple {
                allow_empty: false,
                fields,
            })
        }
        Repr::Record(entries) => {
            let schema = classify_record_schema(entries, depth - 1)?;
            Some(ElemType::Record(Box::new(schema)))
        }
        _ => None,
    }
}

fn classify_record_schema(entries: &MapData, depth: usize) -> Option<RecordElemSchema> {
    let len = entries.values.len();
    if len > super::FAST_RECORD_LIMIT {
        return None;
    }
    let mut field_names = Vec::with_capacity(len);
    let mut field_types = Vec::with_capacity(len);
    for idx in 0..len {
        let pos = entries.domain.canonical_idx(idx);
        let Repr::String(name) = &entries.domain.keys[pos].0 else {
            return None;
        };
        field_names.push(Arc::clone(&name.text));
        field_types.push(classify_elem_type(&entries.values[pos], depth)?);
    }
    Some(RecordElemSchema {
        field_names: field_names.into_boxed_slice(),
        field_types: field_types.into_boxed_slice(),
    })
}

fn merge_elem_types(left: &mut ElemType, right: &ElemType) -> bool {
    match (left, right) {
        (ElemType::Atom(a), ElemType::Atom(b)) => {
            if let Some(merged) = atoms_eq_safe(*a, *b) {
                *a = merged;
                true
            } else {
                false
            }
        }
        (ElemType::EmptyTuple, ElemType::EmptyTuple) => true,
        (slot @ ElemType::EmptyTuple, ElemType::Tuple { fields, .. }) => {
            *slot = ElemType::Tuple {
                allow_empty: true,
                fields: fields.clone(),
            };
            true
        }
        (ElemType::Tuple { allow_empty, .. }, ElemType::EmptyTuple) => {
            *allow_empty = true;
            true
        }
        (
            ElemType::Tuple {
                allow_empty: a_empty,
                fields: a_fields,
            },
            ElemType::Tuple {
                allow_empty: b_empty,
                fields: b_fields,
            },
        ) => {
            if a_fields.len() != b_fields.len() {
                return false;
            }
            *a_empty |= *b_empty;
            a_fields
                .iter_mut()
                .zip(b_fields.iter())
                .all(|(x, y)| merge_elem_types(x, y))
        }
        (ElemType::Record(a), ElemType::Record(b)) => merge_record_schemas(a, b),
        _ => false,
    }
}

fn merge_record_schemas(left: &mut RecordElemSchema, right: &RecordElemSchema) -> bool {
    left.field_names == right.field_names
        && left
            .field_types
            .iter_mut()
            .zip(right.field_types.iter())
            .all(|(x, y)| merge_elem_types(x, y))
}

fn probe_matches_elem_type(value: &Value, expected: &ElemType) -> bool {
    match expected {
        ElemType::Atom(expected_atom) => {
            searchable_atom(value).is_some_and(|a| atoms_eq_safe(a, *expected_atom).is_some())
        }
        ElemType::EmptyTuple => {
            matches!(&value.0, Repr::Tuple(t) if t.elements.is_empty())
        }
        ElemType::Tuple {
            allow_empty,
            fields,
        } => {
            let Repr::Tuple(tuple) = &value.0 else {
                return false;
            };
            if tuple.elements.is_empty() {
                return *allow_empty;
            }
            tuple.elements.len() == fields.len()
                && tuple
                    .elements
                    .iter()
                    .zip(fields.iter())
                    .all(|(elem, ty)| probe_matches_elem_type(elem, ty))
        }
        ElemType::Record(schema) => {
            let Repr::Record(entries) = &value.0 else {
                return false;
            };
            record_matches_schema(entries, schema) == RecordProbeMatch::Matched
        }
    }
}

#[derive(Eq, PartialEq)]
enum RecordProbeMatch {
    Matched,
    DifferentFields,
    IncompatibleFieldValue,
}

fn record_matches_schema(entries: &MapData, schema: &RecordElemSchema) -> RecordProbeMatch {
    let len = entries.values.len();
    if len != schema.field_names.len() {
        return RecordProbeMatch::DifferentFields;
    }
    for idx in 0..len {
        let pos = entries.domain.canonical_idx(idx);
        let Repr::String(name) = &entries.domain.keys[pos].0 else {
            return RecordProbeMatch::IncompatibleFieldValue;
        };
        if name.text != schema.field_names[idx] {
            return RecordProbeMatch::DifferentFields;
        }
    }
    for idx in 0..len {
        let pos = entries.domain.canonical_idx(idx);
        if !probe_matches_elem_type(&entries.values[pos], &schema.field_types[idx]) {
            return RecordProbeMatch::IncompatibleFieldValue;
        }
    }
    RecordProbeMatch::Matched
}

fn classify_set_compound(data: &SetData) -> SetCompoundShape {
    let raw = &data.elements.raw;
    match raw.first().map(|v| &v.0) {
        Some(Repr::Tuple(_)) => {
            let Some(mut ty) = classify_elem_type(&raw[0], MAX_ELEM_TYPE_DEPTH) else {
                return SetCompoundShape::Unsupported;
            };
            for elem in &raw[1..] {
                let Some(next_ty) = classify_elem_type(elem, MAX_ELEM_TYPE_DEPTH) else {
                    return SetCompoundShape::Unsupported;
                };
                if !merge_elem_types(&mut ty, &next_ty) {
                    return SetCompoundShape::Unsupported;
                }
            }
            SetCompoundShape::UniformTuple(ty)
        }
        Some(Repr::Record(_)) if !super::record::exceeds_record_widths(raw, MAX_RECORD_SCHEMAS) => {
            classify_record_set(raw)
        }
        _ => SetCompoundShape::Unsupported,
    }
}

fn classify_record_set(raw: &[Value]) -> SetCompoundShape {
    let mut schemas: Vec<RecordElemSchema> = Vec::new();
    for elem in raw {
        let Repr::Record(entries) = &elem.0 else {
            return SetCompoundShape::Unsupported;
        };
        let Some(schema) = classify_record_schema(entries, MAX_ELEM_TYPE_DEPTH - 1) else {
            return SetCompoundShape::Unsupported;
        };
        if let Some(existing) = schemas
            .iter_mut()
            .find(|existing| existing.field_names == schema.field_names)
        {
            if !merge_record_schemas(existing, &schema) {
                return SetCompoundShape::Unsupported;
            }
        } else if schemas.len() < MAX_RECORD_SCHEMAS
            && !schemas
                .iter()
                .any(|existing| existing.field_names.len() == schema.field_names.len())
        {
            schemas.push(schema);
        } else {
            return SetCompoundShape::Unsupported;
        }
    }
    SetCompoundShape::UniformRecords(schemas.into_boxed_slice())
}

fn binary_search_set(data: &SetData, element: &Value) -> bool {
    let raw = &data.elements.raw;
    if !data.elements.is_canonical_ready() {
        let h = crate::fast_hash_value(element);
        return raw
            .iter()
            .any(|cand| crate::fast_hash_value(cand) == h && crate::equal_value(cand, element));
    }
    let canon_opt = data.elements.canonical_order_cow();
    match canon_opt.as_deref() {
        None => raw
            .binary_search_by(|candidate| crate::key::compare(candidate, element))
            .is_ok(),
        Some(canon) => canon
            .binary_search_by(|&idx| crate::key::compare(&raw[idx], element))
            .is_ok(),
    }
}

fn is_uniform_record_set(data: &Arc<SetData>) -> bool {
    if data.elements.raw.len() < SET_APPEND_PROV_MIN_LEN
        && try_classify_flat_scalar_records(&data.elements.raw).is_some()
    {
        return true;
    }
    let slot_idx = set_cache_slot(data, SET_COMPOUND_CACHE_MASK);
    crate::worker_caches::with(|caches| {
        let mut slots = caches.set_compound_cache.borrow_mut();
        let hit = slots[slot_idx]
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(&cached.set, data));
        if !hit {
            let shape = try_classify_flat_scalar_records(&data.elements.raw)
                .unwrap_or_else(|| classify_set_compound(data));
            slots[slot_idx] = Some(SetCompoundCacheSlot {
                set: Arc::clone(data),
                shape,
            });
        }
        matches!(
            slots[slot_idx].as_ref().map(|c| &c.shape),
            Some(SetCompoundShape::UniformRecords(_) | SetCompoundShape::FlatScalarRecords(_))
        )
    })
}

fn try_classify_flat_scalar_records(raw: &[Value]) -> Option<SetCompoundShape> {
    if !matches!(raw.first().map(|v| &v.0), Some(Repr::Record(_))) {
        return None;
    }
    let mut domains: Vec<FlatRecordDomain> = Vec::new();
    for elem in raw {
        if !flat_fast::merge_flat_scalar_record(&mut domains, elem) {
            return None;
        }
    }
    (!domains.is_empty()).then(|| SetCompoundShape::FlatScalarRecords(domains.into_boxed_slice()))
}

fn extend_record_compound_shape(
    parent: &Arc<SetData>,
    child: &Arc<SetData>,
    added_raw: &[usize],
) -> bool {
    let parent_slot = set_cache_slot(parent, SET_COMPOUND_CACHE_MASK);
    let child_slot = set_cache_slot(child, SET_COMPOUND_CACHE_MASK);
    let raw = &child.elements.raw;
    crate::worker_caches::with(|caches| {
        let mut slots = caches.set_compound_cache.borrow_mut();
        let Some(parent_shape) = slots[parent_slot]
            .as_ref()
            .filter(|c| Arc::ptr_eq(&c.set, parent))
            .map(|c| c.shape.clone())
        else {
            return false;
        };
        let next_shape = match parent_shape {
            SetCompoundShape::FlatScalarRecords(prev) => {
                let mut domains = prev.into_vec();
                for &idx in added_raw {
                    let Some(elem) = raw.get(idx) else {
                        return false;
                    };
                    if !flat_fast::merge_flat_scalar_record(&mut domains, elem) {
                        return false;
                    }
                }
                SetCompoundShape::FlatScalarRecords(domains.into_boxed_slice())
            }
            SetCompoundShape::UniformRecords(schemas) => {
                let mut next = schemas.into_vec();
                for &idx in added_raw {
                    let Some(Repr::Record(entries)) = raw.get(idx).map(|v| &v.0) else {
                        return false;
                    };
                    let Some(schema) = classify_record_schema(entries, MAX_ELEM_TYPE_DEPTH - 1)
                    else {
                        return false;
                    };
                    if let Some(existing) = next
                        .iter_mut()
                        .find(|e| e.field_names == schema.field_names)
                    {
                        if !merge_record_schemas(existing, &schema) {
                            return false;
                        }
                    } else if next.len() < MAX_RECORD_SCHEMAS
                        && !next
                            .iter()
                            .any(|e| e.field_names.len() == schema.field_names.len())
                    {
                        next.push(schema);
                    } else {
                        return false;
                    }
                }
                SetCompoundShape::UniformRecords(next.into_boxed_slice())
            }
            _ => return false,
        };
        slots[child_slot] = Some(SetCompoundCacheSlot {
            set: Arc::clone(child),
            shape: next_shape,
        });
        true
    })
}

const SET_FIELD_INDEX_MIN_LEN: usize = 4;
const SET_TWO_FIELD_INDEX_MIN_LEN: usize = 8;
const SET_FIELD_CACHE_BUCKETS: usize = 64;
const SET_FIELD_CACHE_MASK: usize = SET_FIELD_CACHE_BUCKETS - 1;
const SMALL_FIELD_BUCKET_CAP: usize = 16;

#[derive(Clone, Copy)]
enum FieldProbeTarget<'a> {
    One(&'a Value),
    Two(&'a Value, &'a Value),
}

#[derive(Clone, Copy)]
enum FieldIndexKeyRef<'a> {
    RecordField(&'a Arc<TextData>),
    RecordTwoFields(&'a Arc<TextData>, &'a Arc<TextData>),
    TupleElem { idx: usize, empty_zero: bool },
}

impl FieldIndexKeyRef<'_> {
    #[inline]
    fn hash_mix(self) -> usize {
        match self {
            Self::RecordField(t) => usize::try_from(t.hash & 0xffff_ffff).unwrap_or(0),
            Self::RecordTwoFields(a, b) => {
                let h = a.hash.rotate_left(13) ^ b.hash ^ 0x55a5;
                usize::try_from(h & 0xffff_ffff).unwrap_or(0)
            }
            Self::TupleElem { idx, empty_zero } => (idx << 2) | usize::from(empty_zero) | 0x80,
        }
    }

    fn to_owned_key(self) -> FieldIndexKey {
        match self {
            Self::RecordField(t) => FieldIndexKey::RecordField(Arc::clone(t)),
            Self::RecordTwoFields(a, b) => {
                FieldIndexKey::RecordTwoFields(Arc::clone(a), Arc::clone(b))
            }
            Self::TupleElem { idx, empty_zero } => FieldIndexKey::TupleElem { idx, empty_zero },
        }
    }
}

#[derive(Clone)]
enum FieldIndexKey {
    RecordField(Arc<TextData>),
    RecordTwoFields(Arc<TextData>, Arc<TextData>),
    TupleElem { idx: usize, empty_zero: bool },
}

impl FieldIndexKey {
    #[inline]
    fn matches_ref(&self, other: FieldIndexKeyRef<'_>) -> bool {
        match (self, other) {
            (Self::RecordField(a), FieldIndexKeyRef::RecordField(b)) => a.same_text(b),
            (Self::RecordTwoFields(a1, a2), FieldIndexKeyRef::RecordTwoFields(b1, b2)) => {
                a1.same_text(b1) && a2.same_text(b2)
            }
            (
                Self::TupleElem {
                    idx: i1,
                    empty_zero: e1,
                },
                FieldIndexKeyRef::TupleElem {
                    idx: i2,
                    empty_zero: e2,
                },
            ) => *i1 == i2 && *e1 == e2,
            _ => false,
        }
    }
}

enum FieldBucketBuilder {
    Small(Vec<(Value, Vec<usize>)>),
    Map(FastHashMap<ValueKey, Vec<usize>>),
}

impl FieldBucketBuilder {
    #[inline]
    fn new() -> Self {
        Self::Small(Vec::with_capacity(4))
    }

    #[inline]
    fn push(&mut self, val: &Value, raw_idx: usize) {
        match self {
            Self::Small(entries) => {
                for (k, bucket) in entries.iter_mut() {
                    if fast_index_key_eq(k, val) {
                        bucket.push(raw_idx);
                        return;
                    }
                }
                if entries.len() < SMALL_FIELD_BUCKET_CAP {
                    entries.push((val.clone(), vec![raw_idx]));
                    return;
                }
                let mut map = FastHashMap::default();
                map.reserve(SMALL_FIELD_BUCKET_CAP + 4);
                for (k, v) in entries.drain(..) {
                    map.insert(ValueKey(k), v);
                }
                map.entry(ValueKey(val.clone())).or_default().push(raw_idx);
                *self = Self::Map(map);
            }
            Self::Map(map) => {
                map.entry(ValueKey(val.clone())).or_default().push(raw_idx);
            }
        }
    }

    fn finish(self) -> FieldIndexBuckets {
        match self {
            Self::Small(entries) => FieldIndexBuckets::Small(
                entries
                    .into_iter()
                    .map(|(k, v)| (k, Arc::<[usize]>::from(v)))
                    .collect(),
            ),
            Self::Map(map) => FieldIndexBuckets::Map(
                map.into_iter()
                    .map(|(k, v)| (k, Arc::<[usize]>::from(v)))
                    .collect(),
            ),
        }
    }
}

enum TwoFieldBucketBuilder {
    Small(Vec<(Value, Value, Vec<usize>)>),
    Map(FastHashMap<(ValueKey, ValueKey), Vec<usize>>),
}

impl TwoFieldBucketBuilder {
    #[inline]
    fn new() -> Self {
        Self::Small(Vec::with_capacity(4))
    }

    #[inline]
    fn push(&mut self, v1: &Value, v2: &Value, raw_idx: usize) {
        match self {
            Self::Small(entries) => {
                for (k1, k2, bucket) in entries.iter_mut() {
                    if fast_index_key_eq(k1, v1) && fast_index_key_eq(k2, v2) {
                        bucket.push(raw_idx);
                        return;
                    }
                }
                if entries.len() < SMALL_FIELD_BUCKET_CAP {
                    entries.push((v1.clone(), v2.clone(), vec![raw_idx]));
                    return;
                }
                let mut map = FastHashMap::default();
                map.reserve(SMALL_FIELD_BUCKET_CAP + 4);
                for (k1, k2, v) in entries.drain(..) {
                    map.insert((ValueKey(k1), ValueKey(k2)), v);
                }
                map.entry((ValueKey(v1.clone()), ValueKey(v2.clone())))
                    .or_default()
                    .push(raw_idx);
                *self = Self::Map(map);
            }
            Self::Map(map) => {
                map.entry((ValueKey(v1.clone()), ValueKey(v2.clone())))
                    .or_default()
                    .push(raw_idx);
            }
        }
    }

    fn finish(self) -> TwoFieldIndexBuckets {
        match self {
            Self::Small(entries) => TwoFieldIndexBuckets::Small(
                entries
                    .into_iter()
                    .map(|(k1, k2, v)| (k1, k2, Arc::<[usize]>::from(v)))
                    .collect(),
            ),
            Self::Map(map) => TwoFieldIndexBuckets::Map(
                map.into_iter()
                    .map(|(k, v)| (k, Arc::<[usize]>::from(v)))
                    .collect(),
            ),
        }
    }
}

#[derive(Clone)]
enum FieldIndexBuckets {
    Small(Box<[(Value, Arc<[usize]>)]>),
    Map(FastHashMap<ValueKey, Arc<[usize]>>),
}

type TwoFieldSmallEntry = (Value, Value, Arc<[usize]>);

#[derive(Clone)]
enum TwoFieldIndexBuckets {
    Small(Box<[TwoFieldSmallEntry]>),
    Map(FastHashMap<(ValueKey, ValueKey), Arc<[usize]>>),
}

#[derive(Clone)]
struct SetFieldIndex {
    key_type: ElemType,
    buckets: FieldIndexBuckets,
}

#[derive(Clone)]
struct SetTwoFieldIndex {
    key_type1: ElemType,
    key_type2: ElemType,
    poisoned_f1: Box<[Value]>,
    buckets: TwoFieldIndexBuckets,
}

#[derive(Clone)]
enum SetFieldIndexState {
    Indexed(SetFieldIndex),
    IndexedTwo(SetTwoFieldIndex),
    Unsupported,
}

struct SetFieldIndexSlot {
    set: Arc<SetData>,
    text_order_key: u64,
    unordered: bool,
    key: FieldIndexKey,
    state: SetFieldIndexState,
    stamp: u64,
}

pub(crate) struct SetFieldIndexCache {
    clock: u64,
    slots: Box<[Option<SetFieldIndexSlot>]>,
    empty: Arc<[usize]>,
}

enum FieldCacheProbe {
    Hit(Option<Arc<[usize]>>),
    Miss,
}

impl SetFieldIndexCache {
    pub(crate) fn new() -> Self {
        Self {
            clock: 0,
            slots: (0..SET_FIELD_CACHE_BUCKETS * 2).map(|_| None).collect(),
            empty: Arc::from([]),
        }
    }

    fn probe(
        &mut self,
        bucket: usize,
        set: &Arc<SetData>,
        text_order_key: u64,
        unordered: bool,
        key: FieldIndexKeyRef<'_>,
        target: FieldProbeTarget<'_>,
    ) -> FieldCacheProbe {
        let base = bucket * 2;
        for slot in &mut self.slots[base..base + 2] {
            if let Some(entry) = slot
                && entry.text_order_key == text_order_key
                && (unordered || !entry.unordered)
                && Arc::ptr_eq(&entry.set, set)
                && entry.key.matches_ref(key)
            {
                self.clock = self.clock.wrapping_add(1);
                entry.stamp = self.clock;
                return FieldCacheProbe::Hit(probe_field_index_state_with_empty(
                    &entry.state,
                    target,
                    &self.empty,
                ));
            }
        }
        FieldCacheProbe::Miss
    }

    fn clone_state(
        &self,
        bucket: usize,
        set: &Arc<SetData>,
        text_order_key: u64,
        unordered: bool,
        key: FieldIndexKeyRef<'_>,
    ) -> Option<SetFieldIndexState> {
        let base = bucket * 2;
        for entry in self.slots[base..base + 2].iter().flatten() {
            if entry.text_order_key == text_order_key
                && (unordered || !entry.unordered)
                && Arc::ptr_eq(&entry.set, set)
                && entry.key.matches_ref(key)
                && !matches!(entry.state, SetFieldIndexState::Unsupported)
            {
                return Some(entry.state.clone());
            }
        }
        None
    }

    fn insert(
        &mut self,
        bucket: usize,
        set: &Arc<SetData>,
        text_order_key: u64,
        unordered: bool,
        key: FieldIndexKey,
        state: SetFieldIndexState,
    ) {
        self.clock = self.clock.wrapping_add(1);
        let base = bucket * 2;
        let victim = match (&self.slots[base], &self.slots[base + 1]) {
            (None, _) => base,
            (Some(a), Some(b)) if a.stamp <= b.stamp => base,
            _ => base + 1,
        };
        self.slots[victim] = Some(SetFieldIndexSlot {
            set: Arc::clone(set),
            text_order_key,
            unordered,
            key,
            state,
            stamp: self.clock,
        });
    }
    pub(crate) fn clear(&mut self) {
        self.clock = 0;
        self.slots.fill_with(|| None);
    }
}

fn append_to_bucket(
    bucket: &mut Arc<[usize]>,
    raw_idx: usize,
    raw: &[Value],
    keep_ordered: bool,
    native: Native<'_>,
) -> bool {
    let mut vec = Vec::with_capacity(bucket.len() + 1);
    if !keep_ordered {
        vec.extend_from_slice(bucket);
        vec.push(raw_idx);
        *bucket = Arc::from(vec);
        return true;
    }
    let item = &raw[raw_idx];
    let mut low = 0;
    let mut high = bucket.len();
    while low < high {
        let mid = low + (high - low) / 2;
        let Ok(ord) = native.compare(item, &raw[bucket[mid]]) else {
            return false;
        };
        match ord {
            Less => high = mid,
            Equal => return false,
            Greater => low = mid + 1,
        }
    }
    vec.extend_from_slice(&bucket[..low]);
    vec.push(raw_idx);
    vec.extend_from_slice(&bucket[low..]);
    *bucket = Arc::from(vec);
    true
}

fn insert_single_bucket(
    buckets: &mut FieldIndexBuckets,
    val: &Value,
    raw_idx: usize,
    raw: &[Value],
    keep_ordered: bool,
    native: Native<'_>,
) -> bool {
    match buckets {
        FieldIndexBuckets::Small(entries) => {
            for (k, bucket) in entries.iter_mut() {
                if fast_index_key_eq(k, val) {
                    return append_to_bucket(bucket, raw_idx, raw, keep_ordered, native);
                }
            }
            if entries.len() < SMALL_FIELD_BUCKET_CAP {
                let mut vec = std::mem::take(entries).into_vec();
                vec.push((val.clone(), Arc::from([raw_idx])));
                *entries = vec.into_boxed_slice();
                return true;
            }
            let mut map = FastHashMap::default();
            map.reserve(SMALL_FIELD_BUCKET_CAP + 4);
            for (k, v) in std::mem::take(entries).into_vec() {
                map.insert(ValueKey(k), v);
            }
            map.insert(ValueKey(val.clone()), Arc::from([raw_idx]));
            *buckets = FieldIndexBuckets::Map(map);
        }
        FieldIndexBuckets::Map(map) => {
            if let Some(bucket) = map.get_mut(&ValueKey(val.clone())) {
                return append_to_bucket(bucket, raw_idx, raw, keep_ordered, native);
            }
            map.insert(ValueKey(val.clone()), Arc::from([raw_idx]));
        }
    }
    true
}

fn insert_two_bucket(
    buckets: &mut TwoFieldIndexBuckets,
    (v1, v2): (&Value, &Value),
    raw_idx: usize,
    raw: &[Value],
    keep_ordered: bool,
    native: Native<'_>,
) -> bool {
    match buckets {
        TwoFieldIndexBuckets::Small(entries) => {
            for (k1, k2, bucket) in entries.iter_mut() {
                if fast_index_key_eq(k1, v1) && fast_index_key_eq(k2, v2) {
                    return append_to_bucket(bucket, raw_idx, raw, keep_ordered, native);
                }
            }
            if entries.len() < SMALL_FIELD_BUCKET_CAP {
                let mut vec = std::mem::take(entries).into_vec();
                vec.push((v1.clone(), v2.clone(), Arc::from([raw_idx])));
                *entries = vec.into_boxed_slice();
                return true;
            }
            let mut map = FastHashMap::default();
            map.reserve(SMALL_FIELD_BUCKET_CAP + 4);
            for (k1, k2, v) in std::mem::take(entries).into_vec() {
                map.insert((ValueKey(k1), ValueKey(k2)), v);
            }
            map.insert(
                (ValueKey(v1.clone()), ValueKey(v2.clone())),
                Arc::from([raw_idx]),
            );
            *buckets = TwoFieldIndexBuckets::Map(map);
        }
        TwoFieldIndexBuckets::Map(map) => {
            let key = (ValueKey(v1.clone()), ValueKey(v2.clone()));
            if let Some(bucket) = map.get_mut(&key) {
                return append_to_bucket(bucket, raw_idx, raw, keep_ordered, native);
            }
            map.insert(key, Arc::from([raw_idx]));
        }
    }
    true
}

fn index_len_and_raw_idx<'a>(
    data: &'a SetData,
    indices: Option<&'a Indices<'a>>,
) -> (usize, Option<&'a [usize]>) {
    match indices {
        Some(idx) => (idx.len, idx.order.as_ref().map(super::IndexOrder::as_slice)),
        None if data.elements.has_no_dups() => (data.elements.raw.len(), None),
        None => (
            data.elements.canonical_len(),
            match &data.elements.canonical {
                crate::CanonicalState::Sorted(arc) => Some(arc.as_ref()),
                _ => None,
            },
        ),
    }
}

fn build_single_field_index(
    data: &SetData,
    indices: Option<&Indices<'_>>,
    key: FieldIndexKeyRef<'_>,
) -> SetFieldIndexState {
    let raw = &data.elements.raw;
    let (len, order) = index_len_and_raw_idx(data, indices);
    let zero = Value::int(0);
    let mut domain_cache = [(0_usize, 0_usize); 16];
    let mut domain_cache_len = 0_usize;
    let mut key_type: Option<ElemType> = None;
    let mut builder = FieldBucketBuilder::new();
    for pos in 0..len {
        let raw_idx = order.map_or(pos, |o| o[pos]);
        let Some(val) = extract_field_index_ref(
            &raw[raw_idx],
            key,
            &zero,
            &mut domain_cache,
            &mut domain_cache_len,
        ) else {
            return SetFieldIndexState::Unsupported;
        };
        if !update_field_key_type(&mut key_type, val) {
            return SetFieldIndexState::Unsupported;
        }
        builder.push(val, raw_idx);
    }
    let Some(key_type) = key_type else {
        return SetFieldIndexState::Unsupported;
    };
    SetFieldIndexState::Indexed(SetFieldIndex {
        key_type,
        buckets: builder.finish(),
    })
}

fn build_two_field_index(
    native: Native<'_>,
    data: &SetData,
    indices: Option<&Indices<'_>>,
    f1: &Arc<TextData>,
    f2: &Arc<TextData>,
) -> SetFieldIndexState {
    let raw = &data.elements.raw;
    let (len, order) = index_len_and_raw_idx(data, indices);
    let mut domain_cache = [(0_usize, 0_usize, None); 16];
    let mut domain_cache_len = 0_usize;
    let mut key_type1: Option<ElemType> = None;
    let mut key_type2: Option<ElemType> = None;
    let mut poisoned_f1: Vec<Value> = Vec::new();
    let mut builder = TwoFieldBucketBuilder::new();
    for pos in 0..len {
        let raw_idx = order.map_or(pos, |o| o[pos]);
        if indices.is_none() && !flat_fast::record_all_ordered(native, &raw[raw_idx]) {
            return SetFieldIndexState::Unsupported;
        }
        match flat_fast::extract_two_field_or_poison(
            &raw[raw_idx],
            f1,
            f2,
            &mut domain_cache,
            &mut domain_cache_len,
        ) {
            flat_fast::TwoFieldExtract::Both(v1, v2) => {
                if !update_field_key_type(&mut key_type1, v1)
                    || !update_field_key_type(&mut key_type2, v2)
                {
                    return SetFieldIndexState::Unsupported;
                }
                builder.push(v1, v2, raw_idx);
            }
            flat_fast::TwoFieldExtract::OnlyFirst(v1) => {
                if !update_field_key_type(&mut key_type1, v1) {
                    return SetFieldIndexState::Unsupported;
                }
                if !poisoned_f1.iter().any(|p| fast_index_key_eq(p, v1)) {
                    if poisoned_f1.len() >= 8 {
                        return SetFieldIndexState::Unsupported;
                    }
                    poisoned_f1.push(v1.clone());
                }
            }
            flat_fast::TwoFieldExtract::MissingFirst => return SetFieldIndexState::Unsupported,
        }
    }
    let (Some(key_type1), Some(key_type2)) = (key_type1, key_type2) else {
        return SetFieldIndexState::Unsupported;
    };
    SetFieldIndexState::IndexedTwo(SetTwoFieldIndex {
        key_type1,
        key_type2,
        poisoned_f1: poisoned_f1.into_boxed_slice(),
        buckets: builder.finish(),
    })
}

#[inline]
fn empty_bucket() -> Arc<[usize]> {
    crate::worker_caches::with(|caches| Arc::clone(&caches.set_field_index_cache.borrow().empty))
}

#[inline]
fn set_field_cache_bucket(set: &Arc<SetData>, key: FieldIndexKeyRef<'_>) -> usize {
    ((Arc::as_ptr(set).addr() >> 6) ^ key.hash_mix()) & SET_FIELD_CACHE_MASK
}

#[inline]
fn update_field_key_type(key_type: &mut Option<ElemType>, val: &Value) -> bool {
    if let Some(atom) = searchable_atom(val) {
        return match key_type {
            None => {
                *key_type = Some(ElemType::Atom(atom));
                true
            }
            Some(ElemType::Atom(acc)) if *acc == atom => true,
            Some(ElemType::Atom(acc)) => {
                if let Some(merged) = atoms_eq_safe(*acc, atom) {
                    *acc = merged;
                    true
                } else {
                    false
                }
            }
            Some(_) => false,
        };
    }
    let Some(ty) = classify_elem_type(val, MAX_ELEM_TYPE_DEPTH) else {
        return false;
    };
    match key_type {
        None => {
            *key_type = Some(ty);
            true
        }
        Some(acc) => merge_elem_types(acc, &ty),
    }
}

#[inline]
fn extract_field_index_ref<'a>(
    elem: &'a Value,
    key: FieldIndexKeyRef<'_>,
    zero: &'a Value,
    domain_cache: &mut [(usize, usize)],
    domain_cache_len: &mut usize,
) -> Option<&'a Value> {
    match key {
        FieldIndexKeyRef::RecordField(field) => {
            let Repr::Record(entries) = &elem.0 else {
                return None;
            };
            if let Some(atom_pos) = &entries.domain.atom_pos
                && atom_pos.kind == crate::AtomPosKind::String
            {
                return atom_pos
                    .get_nonzero(field.canon_id())
                    .map(|pos| &entries.values[pos]);
            }
            let addr = Arc::as_ptr(&entries.domain).addr();
            for &(cached_addr, cached_pos) in &domain_cache[..*domain_cache_len] {
                if cached_addr == addr {
                    return entries.values.get(cached_pos);
                }
            }
            let (pos, val) = find_field_pos_text(entries, field)?;
            if *domain_cache_len < domain_cache.len() {
                domain_cache[*domain_cache_len] = (addr, pos);
                *domain_cache_len += 1;
            }
            Some(val)
        }
        FieldIndexKeyRef::RecordTwoFields(..) => None,
        FieldIndexKeyRef::TupleElem { idx, empty_zero } => {
            let Repr::Tuple(tuple) = &elem.0 else {
                return None;
            };
            if tuple.elements.is_empty() {
                return empty_zero.then_some(zero);
            }
            tuple.elements.get(idx)
        }
    }
}

#[inline]
fn probe_field_index_state(
    state: &SetFieldIndexState,
    target: FieldProbeTarget<'_>,
) -> Option<Arc<[usize]>> {
    let empty = empty_bucket();
    probe_field_index_state_with_empty(state, target, &empty)
}

#[inline]
fn fast_index_key_eq(a: &Value, b: &Value) -> bool {
    match (&a.0, &b.0) {
        (Repr::Int(x), Repr::Int(y)) => x == y,
        (Repr::Bool(x), Repr::Bool(y)) => x == y,
        (Repr::String(x), Repr::String(y)) | (Repr::Model(x), Repr::Model(y)) => x.same_text(y),
        _ => crate::key::equal_value(a, b),
    }
}

#[inline]
fn probe_field_index_state_with_empty(
    state: &SetFieldIndexState,
    target: FieldProbeTarget<'_>,
    empty: &Arc<[usize]>,
) -> Option<Arc<[usize]>> {
    match (state, target) {
        (SetFieldIndexState::Indexed(index), FieldProbeTarget::One(target)) => {
            if !probe_matches_elem_type(target, &index.key_type) {
                return None;
            }
            match &index.buckets {
                FieldIndexBuckets::Small(entries) => {
                    for (k, bucket) in entries {
                        if fast_index_key_eq(k, target) {
                            return Some(Arc::clone(bucket));
                        }
                    }
                    Some(Arc::clone(empty))
                }
                FieldIndexBuckets::Map(map) => Some(
                    map.get(&ValueKey(target.clone()))
                        .map_or_else(|| Arc::clone(empty), Arc::clone),
                ),
            }
        }
        (SetFieldIndexState::IndexedTwo(index), FieldProbeTarget::Two(t1, t2)) => {
            if !probe_matches_elem_type(t1, &index.key_type1)
                || index.poisoned_f1.iter().any(|p| fast_index_key_eq(p, t1))
                || !probe_matches_elem_type(t2, &index.key_type2)
            {
                return None;
            }
            match &index.buckets {
                TwoFieldIndexBuckets::Small(entries) => {
                    for (k1, k2, bucket) in entries {
                        if fast_index_key_eq(k1, t1) && fast_index_key_eq(k2, t2) {
                            return Some(Arc::clone(bucket));
                        }
                    }
                    Some(Arc::clone(empty))
                }
                TwoFieldIndexBuckets::Map(map) => Some(
                    map.get(&(ValueKey(t1.clone()), ValueKey(t2.clone())))
                        .map_or_else(|| Arc::clone(empty), Arc::clone),
                ),
            }
        }
        _ => None,
    }
}
