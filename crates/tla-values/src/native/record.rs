use std::cmp::Ordering::{Equal, Greater, Less};
use std::sync::Arc;

use crate::{IntRange, IntervalFunction, Kind, Map, MapData, MapDomain, Repr, Value, ValueError};

use super::Native;
use super::set_index::{SearchableAtom, searchable_atom, uniform_bounds_match};

impl Value {
    /// Returns the borrowed field keys, values, and precomputed field-key hashes
    /// if this value is a record.
    #[must_use]
    pub fn as_record_parts(&self) -> Option<(&[Self], &[Self], &[u64])> {
        match &self.0 {
            Repr::Record(entries) => Some((
                &entries.domain.keys,
                &entries.values,
                &entries.domain.key_hashes,
            )),
            _ => None,
        }
    }

    /// Returns whether this value is an explicit set marked as normalized.
    #[must_use]
    pub fn is_normalized_explicit_set(&self) -> bool {
        matches!(&self.0, Repr::Set(set) if set.normalized)
    }

    /// Returns a cloned [`crate::RecordLayout`] sharing this record's domain, if this value is a record.
    #[must_use]
    pub fn record_layout(&self) -> Option<crate::RecordLayout> {
        match &self.0 {
            Repr::Record(entries) => Some(crate::RecordLayout {
                domain: Arc::clone(&entries.domain),
            }),
            _ => None,
        }
    }

    /// Returns the pointer address of this record's shared field domain, if this value is a record.
    #[must_use]
    pub fn record_domain_addr(&self) -> Option<usize> {
        match &self.0 {
            Repr::Record(entries) => Some(Arc::as_ptr(&entries.domain).addr()),
            _ => None,
        }
    }
}

impl crate::RecordLayout {
    /// Returns the pointer address of this layout's shared field domain.
    #[must_use]
    pub fn domain_addr(&self) -> usize {
        Arc::as_ptr(&self.domain).addr()
    }
}

pub(super) fn exceeds_record_widths(raw: &[Value], cap: usize) -> bool {
    let mut len_mask = 0_u64;
    for elem in raw {
        let Repr::Record(entries) = &elem.0 else {
            return true;
        };
        if let Some(bit) = 1_u64.checked_shl(u32::try_from(entries.values.len()).unwrap_or(64)) {
            len_mask |= bit;
            if usize::try_from(len_mask.count_ones()).unwrap_or(usize::MAX) > cap {
                return true;
            }
        }
    }
    false
}

impl Native<'_> {
    /// Partial application lookup. A valid argument outside the domain yields
    /// `None`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-map targets, the wrong index kind for a record
    /// or integer domain, or a failed native comparison with an explicit key.
    pub fn select<'v>(
        self,
        target: &'v Value,
        index: &Value,
    ) -> Result<Option<&'v Value>, ValueError> {
        match &target.0 {
            Repr::Record(entries) => {
                let Repr::String(name) = &index.0 else {
                    return Err(wrong_index(target, index, Kind::String));
                };
                Ok(find_field_pos_text(entries, name).map(|(_, value)| value))
            }
            Repr::Function(entries) => {
                if let Some(range) = entries.domain.int_range
                    && let Some(idx) = index.as_int()
                {
                    return Ok(range.index_of(idx).map(|pos| &entries.values[pos]));
                }
                match find_uniform_atom_entry(entries, index) {
                    UniformLookup::Hit(_, value) => return Ok(Some(value)),
                    UniformLookup::Miss => return Ok(None),
                    UniformLookup::Unsupported => {}
                }
                for (pos, key) in entries.domain.keys.iter().enumerate() {
                    if self.eq(key, index)? {
                        return Ok(Some(&entries.values[pos]));
                    }
                }
                Ok(None)
            }
            _ => {
                let (domain, values) =
                    target.range_map().ok_or_else(|| ValueError::NotAFunction {
                        actual: target.kind(),
                    })?;
                let index = index
                    .as_int()
                    .ok_or_else(|| wrong_index(target, index, Kind::Int))?;
                Ok(domain.index_of(index).map(|i| &values[i]))
            }
        }
    }

    /// Locate the storage index and current value of `key` in a concrete map.
    /// Returns `Ok(None)` when `key` is outside the map's domain.
    ///
    /// # Errors
    ///
    /// Propagates native key-kind and key-comparison errors.
    pub fn find_entry<'v>(
        self,
        target: &'v Value,
        key: &Value,
    ) -> Result<Option<(usize, &'v Value)>, ValueError> {
        match &target.0 {
            Repr::IntervalFunction(function) => {
                let index = key
                    .as_int()
                    .ok_or_else(|| wrong_index(target, key, Kind::Int))?;
                Ok(function
                    .domain
                    .index_of(index)
                    .map(|pos| (pos, &function.values[pos])))
            }
            Repr::Tuple(items) => {
                let index = key
                    .as_int()
                    .ok_or_else(|| wrong_index(target, key, Kind::Int))?;
                let domain = IntRange {
                    low: 1,
                    high: i32::try_from(items.elements.len()).unwrap_or(i32::MAX),
                };
                Ok(domain
                    .index_of(index)
                    .map(|pos| (pos, &items.elements[pos])))
            }
            Repr::Record(entries) => {
                let Repr::String(name) = &key.0 else {
                    return Err(wrong_index(target, key, Kind::String));
                };
                Ok(find_field_pos_text(entries, name))
            }
            Repr::Function(entries) => {
                if let Some(range) = entries.domain.int_range
                    && let Some(idx) = key.as_int()
                {
                    return Ok(range.index_of(idx).map(|pos| (pos, &entries.values[pos])));
                }
                match find_uniform_atom_entry(entries, key) {
                    UniformLookup::Hit(pos, value) => return Ok(Some((pos, value))),
                    UniformLookup::Miss => return Ok(None),
                    UniformLookup::Unsupported => {}
                }
                for (pos, entry_key) in entries.domain.keys.iter().enumerate() {
                    if self.eq(entry_key, key)? {
                        return Ok(Some((pos, &entries.values[pos])));
                    }
                }
                Ok(None)
            }
            _ => Err(ValueError::NotAFunction {
                actual: target.kind(),
            }),
        }
    }

    /// Locate the storage index and current value of a named record/function field.
    ///
    /// # Errors
    ///
    /// Propagates native key-kind and key-comparison errors.
    pub fn find_field<'v>(
        self,
        target: &'v Value,
        name: &str,
    ) -> Result<Option<(usize, &'v Value)>, ValueError> {
        if let Repr::Record(entries) = &target.0 {
            return Ok(find_field_pos(entries, name));
        }
        let key = Value::string(name);
        self.find_entry(target, &key)
    }

    /// Clone a record's field values with entry `pos` replaced by `replacement`,
    /// returning `None` if `target` is not a record or the value at `pos` already
    /// has the same representation (avoiding all key and value clones on no-op).
    #[must_use]
    pub fn record_values_with_update(
        self,
        target: &Value,
        pos: usize,
        replacement: Value,
    ) -> Option<Vec<Value>> {
        let Repr::Record(entries) = &target.0 else {
            return None;
        };
        if entries.values.get(pos)?.same_representation(&replacement) {
            return None;
        }
        let mut vals = Vec::with_capacity(entries.values.len());
        vals.extend_from_slice(&entries.values[..pos]);
        vals.push(replacement);
        vals.extend_from_slice(&entries.values[pos + 1..]);
        Some(vals)
    }

    /// Rebuild a record sharing the exact key layout and canonical order of
    /// `target` with new field values in storage order.
    #[must_use]
    pub fn rebuild_record_with_values(self, target: &Value, values: Vec<Value>) -> Value {
        let Repr::Record(entries) = &target.0 else {
            return target.clone();
        };
        debug_assert_eq!(
            entries.values.len(),
            values.len(),
            "record values length must match target field count"
        );
        let values = values.into_boxed_slice();
        let hash = crate::key::hash_domain_values(&entries.domain, &values);
        Value(Repr::Record(Arc::new(MapData::new(
            Arc::clone(&entries.domain),
            values,
            hash,
        ))))
    }

    /// Return a copy of a concrete map with entry `pos` (from [`Self::find_entry`]
    /// or [`Self::find_field`]) replaced by `replacement`, reusing `target` when
    /// the stored representation is unchanged.
    #[must_use]
    pub fn update_entry_at(self, target: &Value, pos: usize, replacement: Value) -> Value {
        match &target.0 {
            Repr::IntervalFunction(function) => {
                if function.values[pos].same_representation(&replacement) {
                    return target.clone();
                }
                intern_interval_function_replaced(
                    function.hash,
                    function.domain,
                    &function.values,
                    pos,
                    replacement,
                )
            }
            Repr::Tuple(items) => {
                if items.elements[pos].same_representation(&replacement) {
                    return target.clone();
                }
                crate::intern_tuple_replaced(items.hash, &items.elements, pos, replacement)
            }
            Repr::Record(entries) => {
                if entries.values[pos].same_representation(&replacement) {
                    return target.clone();
                }
                crate::intern_updated_map(true, entries, pos, replacement)
            }
            Repr::Function(entries) => {
                if entries.values[pos].same_representation(&replacement) {
                    return target.clone();
                }
                crate::intern_updated_map(false, entries, pos, replacement)
            }
            _ => target.clone(),
        }
    }

    /// Return a copy of a concrete map with two distinct entries `pos1` and `pos2`
    /// replaced in a single allocation, preserving canonical order.
    #[must_use]
    pub fn update_pair_at(
        self,
        target: &Value,
        pos1: usize,
        val1: Value,
        pos2: usize,
        val2: Value,
    ) -> Value {
        debug_assert_ne!(pos1, pos2, "update_pair_at requires distinct positions");
        match &target.0 {
            Repr::IntervalFunction(function) => {
                if function.values[pos1].same_representation(&val1)
                    && function.values[pos2].same_representation(&val2)
                {
                    return target.clone();
                }
                intern_interval_function_pair_replaced(
                    function.hash,
                    function.domain,
                    &function.values,
                    (pos1, val1),
                    (pos2, val2),
                )
            }
            Repr::Tuple(items) => {
                if items.elements[pos1].same_representation(&val1)
                    && items.elements[pos2].same_representation(&val2)
                {
                    return target.clone();
                }
                crate::intern_tuple_pair_replaced(
                    items.hash,
                    &items.elements,
                    (pos1, val1),
                    (pos2, val2),
                )
            }
            Repr::Record(entries) => {
                if entries.values[pos1].same_representation(&val1)
                    && entries.values[pos2].same_representation(&val2)
                {
                    return target.clone();
                }
                crate::intern_updated_pair_map(true, entries, (pos1, val1), (pos2, val2))
            }
            Repr::Function(entries) => {
                if entries.values[pos1].same_representation(&val1)
                    && entries.values[pos2].same_representation(&val2)
                {
                    return target.clone();
                }
                crate::intern_updated_pair_map(false, entries, (pos1, val1), (pos2, val2))
            }
            _ => target.clone(),
        }
    }

    /// Return a copy of a concrete map with a single existing key replaced by
    /// `replacement`, preserving the map's representation and canonical order.
    /// Returns `Ok(None)` when `key` is outside the map's domain.
    ///
    /// # Errors
    ///
    /// Propagates native key-kind and key-comparison errors.
    pub fn update_entry(
        self,
        target: &Value,
        key: &Value,
        replacement: Value,
    ) -> Result<Option<Value>, ValueError> {
        let Some((pos, _)) = self.find_entry(target, key)? else {
            return Ok(None);
        };
        Ok(Some(self.update_entry_at(target, pos, replacement)))
    }

    /// Function application with a typed error for an absent argument.
    ///
    /// # Errors
    ///
    /// Propagates [`Native::select`] errors and reports an absent record field
    /// or an argument outside another map's domain.
    pub fn apply<'v>(self, target: &'v Value, index: &Value) -> Result<&'v Value, ValueError> {
        self.select(target, index)?
            .ok_or_else(|| match (target.kind(), index.as_str()) {
                (Kind::Record, Some(field)) => ValueError::MissingField {
                    field: field.into(),
                },
                (target, _) => ValueError::OutsideDomain { target },
            })
    }

    /// Dot selection. TLC accepts explicit functions with string keys too.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported targets, missing fields or keys, or
    /// failed native comparisons during function lookup.
    pub fn field<'v>(self, target: &'v Value, name: &str) -> Result<&'v Value, ValueError> {
        match &target.0 {
            Repr::Record(entries) => find_field(entries, name)
                .ok_or_else(|| ValueError::MissingField { field: name.into() }),
            Repr::Function(_) | Repr::IntervalFunction(_) => {
                self.apply(target, &Value::string(name))
            }
            Repr::Tuple(_) => Err(ValueError::WrongIndexKind {
                target: Kind::Function,
                expected: Kind::Int,
                actual: Kind::String,
            }),
            _ => Err(ValueError::NotARecord {
                actual: target.kind(),
            }),
        }
    }

    /// Dot selection with a per-site position `hint` and interned string `name`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Native::field`].
    #[inline]
    pub fn field_at_hint<'v>(
        self,
        target: &'v Value,
        name: &Value,
        hint: &mut u8,
    ) -> Result<&'v Value, ValueError> {
        match (&target.0, &name.0) {
            (Repr::Record(entries), Repr::String(text)) => find_field_pos_hint(entries, text, hint)
                .map(|(_, value)| value)
                .ok_or_else(|| ValueError::MissingField {
                    field: text.text.as_ref().into(),
                }),
            (Repr::Function(_) | Repr::IntervalFunction(_), Repr::String(_)) => {
                self.apply(target, name)
            }
            (Repr::Tuple(_), _) => Err(ValueError::WrongIndexKind {
                target: Kind::Function,
                expected: Kind::Int,
                actual: Kind::String,
            }),
            _ => Err(ValueError::NotARecord {
                actual: target.kind(),
            }),
        }
    }

    /// Check whether `target` (record or string-keyed function) contains field `name`,
    /// probing `hint` first.
    ///
    /// # Errors
    ///
    /// Propagates [`Native::select`] errors on non-record targets.
    #[inline]
    pub fn has_field_at_hint(
        self,
        target: &Value,
        name: &Value,
        hint: &mut u8,
    ) -> Result<bool, ValueError> {
        if let (Repr::Record(entries), Repr::String(text)) = (&target.0, &name.0) {
            return Ok(find_field_pos_hint(entries, text, hint).is_some());
        }
        Ok(self.select(target, name)?.is_some())
    }

    /// Locate `(pos, &value)` of named field `name` in `target`, probing `hint` first.
    ///
    /// # Errors
    ///
    /// Propagates [`Native::find_entry`] errors on non-record targets.
    #[inline]
    pub fn find_field_at_hint<'v>(
        self,
        target: &'v Value,
        name: &Value,
        hint: &mut u8,
    ) -> Result<Option<(usize, &'v Value)>, ValueError> {
        if let (Repr::Record(entries), Repr::String(text)) = (&target.0, &name.0) {
            return Ok(find_field_pos_hint(entries, text, hint));
        }
        self.find_entry(target, name)
    }

    /// Update named field `name` in `target` to `replacement`, probing `hint` first.
    ///
    /// # Errors
    ///
    /// Propagates [`Native::find_entry`] errors on non-record targets.
    #[inline]
    pub fn except_field_at_hint(
        self,
        target: &Value,
        name: &Value,
        replacement: Value,
        hint: &mut u8,
    ) -> Result<Option<Value>, ValueError> {
        let Some((pos, _)) = self.find_field_at_hint(target, name, hint)? else {
            return Ok(None);
        };
        Ok(Some(self.update_entry_at(target, pos, replacement)))
    }

    /// The concrete set of arguments accepted by a map value.
    ///
    /// # Errors
    ///
    /// Returns an error for non-map targets or if native ordering of an
    /// explicit function's keys fails.
    pub fn domain(self, target: &Value) -> Result<Value, ValueError> {
        match target.map()? {
            Map::Range(domain, _) => Ok(Value::interval(domain.low, domain.high)),
            Map::Explicit(entries) if target.kind() == Kind::Record => {
                Ok(Value::set(entries.domain.keys.iter().cloned()))
            }
            map @ Map::Explicit(_) => {
                let view = self.map_view(map)?;
                let keys = (0..view.len()).map(|i| view.at(i).0.into_owned()).collect();
                Ok(Value::set_with_order(keys, true))
            }
        }
    }
}

enum UniformLookup<'v> {
    Hit(usize, &'v Value),
    Miss,
    Unsupported,
}

pub(super) const MAX_UNIFORM_TUPLE_ARITY: usize = 8;
pub(crate) const TUPLE_DOMAIN_CACHE_MASK: usize = 31;

#[derive(Clone, Copy)]
enum TupleDomainShape {
    Uniform {
        arity: usize,
        atoms: [SearchableAtom; MAX_UNIFORM_TUPLE_ARITY],
    },
    NonUniform,
}

pub(crate) struct TupleDomainCacheSlot {
    domain: Arc<MapDomain>,
    shape: TupleDomainShape,
}

#[inline]
fn tuple_domain_cache_slot(domain: &Arc<MapDomain>) -> usize {
    (Arc::as_ptr(domain).addr() >> 6) & TUPLE_DOMAIN_CACHE_MASK
}

fn classify_tuple_domain(domain: &MapDomain) -> TupleDomainShape {
    let Some(first_key) = domain.keys.first() else {
        return TupleDomainShape::NonUniform;
    };
    let Repr::Tuple(first_tuple) = &first_key.0 else {
        return TupleDomainShape::NonUniform;
    };
    let arity = first_tuple.elements.len();
    if arity == 0 || arity > MAX_UNIFORM_TUPLE_ARITY {
        return TupleDomainShape::NonUniform;
    }
    let mut atoms = [SearchableAtom::Int; MAX_UNIFORM_TUPLE_ARITY];
    for (slot, elem) in atoms.iter_mut().zip(first_tuple.elements.iter()) {
        let Some(atom) = searchable_atom(elem) else {
            return TupleDomainShape::NonUniform;
        };
        *slot = atom;
    }
    for entry_key in &domain.keys[1..] {
        let Repr::Tuple(tuple) = &entry_key.0 else {
            return TupleDomainShape::NonUniform;
        };
        if tuple.elements.len() != arity {
            return TupleDomainShape::NonUniform;
        }
        for (expected, elem) in atoms[..arity].iter().zip(tuple.elements.iter()) {
            if searchable_atom(elem) != Some(*expected) {
                return TupleDomainShape::NonUniform;
            }
        }
    }
    TupleDomainShape::Uniform { arity, atoms }
}

fn tuple_domain_shape(domain: &Arc<MapDomain>) -> TupleDomainShape {
    let slot_idx = tuple_domain_cache_slot(domain);
    crate::worker_caches::with(|caches| {
        let mut slots = caches.tuple_domain_cache.borrow_mut();
        if let Some(cached) = &slots[slot_idx]
            && Arc::ptr_eq(&cached.domain, domain)
        {
            return cached.shape;
        }
        let shape = classify_tuple_domain(domain);
        slots[slot_idx] = Some(TupleDomainCacheSlot {
            domain: Arc::clone(domain),
            shape,
        });
        shape
    })
}

#[inline]
fn binary_search_entries<'v>(entries: &'v MapData, key: &Value) -> UniformLookup<'v> {
    let keys = &entries.domain.keys;
    match &entries.domain.canonical {
        None => match keys.binary_search_by(|entry_key| crate::key::compare(entry_key, key)) {
            Ok(pos) => UniformLookup::Hit(pos, &entries.values[pos]),
            Err(_) => UniformLookup::Miss,
        },
        Some(canon) => match canon.binary_search_by(|&idx| crate::key::compare(&keys[idx], key)) {
            Ok(c_idx) => {
                let pos = canon[c_idx];
                UniformLookup::Hit(pos, &entries.values[pos])
            }
            Err(_) => UniformLookup::Miss,
        },
    }
}

fn find_uniform_tuple_entry<'v>(
    entries: &'v MapData,
    key: &Value,
    target: &crate::TupleData,
) -> UniformLookup<'v> {
    let arity = target.elements.len();
    if arity == 0 || arity > MAX_UNIFORM_TUPLE_ARITY {
        return UniformLookup::Unsupported;
    }
    let TupleDomainShape::Uniform {
        arity: domain_arity,
        atoms,
    } = tuple_domain_shape(&entries.domain)
    else {
        return UniformLookup::Unsupported;
    };
    if domain_arity != arity {
        return UniformLookup::Unsupported;
    }
    for (expected, elem) in atoms[..arity].iter().zip(target.elements.iter()) {
        if searchable_atom(elem) != Some(*expected) {
            return UniformLookup::Unsupported;
        }
    }
    binary_search_entries(entries, key)
}

const SMALL_FUNC_LINEAR_LIMIT: usize = 8;

#[inline]
fn find_small_atom_entry<'v>(entries: &'v MapData, key: &Value) -> UniformLookup<'v> {
    let keys = &entries.domain.keys;
    match &key.0 {
        Repr::Model(target) if target.model_type == crate::ModelType::Untyped => {
            for (pos, entry_key) in keys.iter().enumerate() {
                if let Repr::Model(k) = &entry_key.0
                    && k.same_text(target)
                {
                    return UniformLookup::Hit(pos, &entries.values[pos]);
                }
            }
            UniformLookup::Miss
        }
        Repr::Int(target) => {
            for (pos, entry_key) in keys.iter().enumerate() {
                match entry_key.0 {
                    Repr::Int(k) if k == *target => {
                        return UniformLookup::Hit(pos, &entries.values[pos]);
                    }
                    Repr::Int(_) => {}
                    _ => return UniformLookup::Unsupported,
                }
            }
            UniformLookup::Miss
        }
        Repr::String(target) => {
            for (pos, entry_key) in keys.iter().enumerate() {
                match &entry_key.0 {
                    Repr::String(k) if k.same_text(target) => {
                        return UniformLookup::Hit(pos, &entries.values[pos]);
                    }
                    Repr::String(_) => {}
                    _ => return UniformLookup::Unsupported,
                }
            }
            UniformLookup::Miss
        }
        Repr::Bool(target) => {
            for (pos, entry_key) in keys.iter().enumerate() {
                match entry_key.0 {
                    Repr::Bool(k) if k == *target => {
                        return UniformLookup::Hit(pos, &entries.values[pos]);
                    }
                    Repr::Bool(_) => {}
                    _ => return UniformLookup::Unsupported,
                }
            }
            UniformLookup::Miss
        }
        _ => UniformLookup::Unsupported,
    }
}

#[inline]
fn lookup_atom_pos<'v>(entries: &'v MapData, key: &Value) -> UniformLookup<'v> {
    let Some(atom_pos) = &entries.domain.atom_pos else {
        return UniformLookup::Unsupported;
    };
    let target_id = match (&key.0, atom_pos.kind) {
        (Repr::Model(t), crate::AtomPosKind::String)
            if t.model_type == crate::ModelType::Untyped =>
        {
            return UniformLookup::Miss;
        }
        (Repr::String(t), crate::AtomPosKind::String)
        | (Repr::Model(t), crate::AtomPosKind::ModelUntyped) => t.canon_id(),
        (Repr::Model(t), crate::AtomPosKind::ModelTyped(c))
            if t.model_type == crate::ModelType::Untyped
                || t.model_type == crate::ModelType::Typed(c) =>
        {
            t.canon_id()
        }
        (Repr::Model(t), crate::AtomPosKind::ModelMixed)
            if t.model_type == crate::ModelType::Untyped =>
        {
            t.canon_id()
        }
        _ => return UniformLookup::Unsupported,
    };
    match atom_pos.get_nonzero(target_id) {
        Some(pos) => UniformLookup::Hit(pos, &entries.values[pos]),
        None => UniformLookup::Miss,
    }
}

#[inline]
fn find_uniform_atom_entry<'v>(entries: &'v MapData, key: &Value) -> UniformLookup<'v> {
    match lookup_atom_pos(entries, key) {
        UniformLookup::Unsupported => {}
        other => return other,
    }
    let keys = &entries.domain.keys;
    if keys.len() <= SMALL_FUNC_LINEAR_LIMIT {
        match find_small_atom_entry(entries, key) {
            UniformLookup::Unsupported => {}
            other => return other,
        }
    }
    if keys.len() < 4 {
        return UniformLookup::Unsupported;
    }
    if let Repr::Tuple(target) = &key.0 {
        return find_uniform_tuple_entry(entries, key, target);
    }
    let Some(atom) = searchable_atom(key) else {
        return UniformLookup::Unsupported;
    };
    let (first, last) = match &entries.domain.canonical {
        None => (0, keys.len() - 1),
        Some(canon) => match (canon.first(), canon.last()) {
            (Some(&first), Some(&last)) => (first, last),
            _ => return UniformLookup::Miss,
        },
    };
    if !uniform_bounds_match(atom, &keys[first], &keys[last]) {
        return UniformLookup::Unsupported;
    }
    binary_search_entries(entries, key)
}

const INTERVAL_FUNC_INTERN_MAX_LEN: usize = 8;

#[inline]
fn intern_interval_function_replaced(
    old_hash: u64,
    domain: IntRange,
    base: &[Value],
    pos: usize,
    replacement: Value,
) -> Value {
    let hash =
        crate::key::hash_interval_function_replaced(old_hash, domain, base, pos, &replacement);
    if base.len() <= INTERVAL_FUNC_INTERN_MAX_LEN {
        let mask_u64 = u64::try_from(crate::MAP_INTERN_MASK).unwrap_or(0);
        let slot_idx = usize::try_from((hash ^ (hash >> 16)) & mask_u64).unwrap_or(0);
        let (arc, _evicted) = crate::worker_caches::with(|caches| {
            let mut slots = caches.interval_func_intern.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && existing.domain == domain
                && existing.values.len() == base.len()
                && existing.values.iter().enumerate().all(|(i, ev)| {
                    ev.same_representation(if i == pos { &replacement } else { &base[i] })
                })
            {
                return (Arc::clone(existing), None);
            }
            let arc = Arc::new(IntervalFunction {
                domain,
                values: crate::clone_slice_replaced(base, pos, replacement),
                hash,
            });
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return Value(Repr::IntervalFunction(arc));
    }
    Value(Repr::IntervalFunction(Arc::new(IntervalFunction {
        domain,
        values: crate::clone_slice_replaced(base, pos, replacement),
        hash,
    })))
}

#[inline]
fn intern_interval_function_pair_replaced(
    old_hash: u64,
    domain: IntRange,
    base: &[Value],
    (pos1, val1): (usize, Value),
    (pos2, val2): (usize, Value),
) -> Value {
    let hash = crate::key::hash_interval_function_pair_replaced(
        old_hash,
        domain,
        base,
        (pos1, &val1),
        (pos2, &val2),
    );
    if base.len() <= INTERVAL_FUNC_INTERN_MAX_LEN {
        let mask_u64 = u64::try_from(crate::MAP_INTERN_MASK).unwrap_or(0);
        let slot_idx = usize::try_from((hash ^ (hash >> 16)) & mask_u64).unwrap_or(0);
        let (arc, _evicted) = crate::worker_caches::with(|caches| {
            let mut slots = caches.interval_func_intern.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && existing.domain == domain
                && existing.values.len() == base.len()
                && existing.values.iter().enumerate().all(|(i, ev)| {
                    let expected = if i == pos1 {
                        &val1
                    } else if i == pos2 {
                        &val2
                    } else {
                        &base[i]
                    };
                    ev.same_representation(expected)
                })
            {
                return (Arc::clone(existing), None);
            }
            let arc = Arc::new(IntervalFunction {
                domain,
                values: crate::clone_slice_pair_replaced(base, (pos1, val1), (pos2, val2)),
                hash,
            });
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return Value(Repr::IntervalFunction(arc));
    }
    Value(Repr::IntervalFunction(Arc::new(IntervalFunction {
        domain,
        values: crate::clone_slice_pair_replaced(base, (pos1, val1), (pos2, val2)),
        hash,
    })))
}

#[inline]
fn find_field_pos_hint<'v>(
    entries: &'v MapData,
    target: &Arc<crate::TextData>,
    hint: &mut u8,
) -> Option<(usize, &'v Value)> {
    let h = usize::from(*hint);
    if let Some(key) = entries.domain.keys.get(h)
        && let Repr::String(k) = &key.0
        && k.same_text(target)
    {
        return Some((h, &entries.values[h]));
    }
    let found = find_field_pos_text(entries, target)?;
    if let Ok(pos_u8) = u8::try_from(found.0) {
        *hint = pos_u8;
    }
    Some(found)
}

#[inline]
pub(super) fn find_field_pos_text<'v>(
    entries: &'v MapData,
    target: &Arc<crate::TextData>,
) -> Option<(usize, &'v Value)> {
    if let Some(atom_pos) = &entries.domain.atom_pos
        && atom_pos.kind == crate::AtomPosKind::String
    {
        return atom_pos
            .get_nonzero(target.canon_id())
            .map(|pos| (pos, &entries.values[pos]));
    }
    let keys = &entries.domain.keys;
    if keys.len() <= SMALL_FUNC_LINEAR_LIMIT {
        for (pos, key) in keys.iter().enumerate() {
            if let Repr::String(k) = &key.0
                && k.same_text(target)
            {
                return Some((pos, &entries.values[pos]));
            }
        }
        return None;
    }
    find_field_pos_binary_text(entries, target)
}

#[inline]
fn find_field_pos_binary_text<'v>(
    entries: &'v MapData,
    target: &crate::TextData,
) -> Option<(usize, &'v Value)> {
    let keys = &entries.domain.keys;
    let mut low = 0;
    let mut high = keys.len();
    while low < high {
        let mid = low + (high - low) / 2;
        let pos = entries.domain.canonical_idx(mid);
        let cmp = match &keys[pos].0 {
            Repr::String(k) => target.cmp_lex(k),
            _ => Greater,
        };
        match cmp {
            Less => high = mid,
            Equal => return Some((pos, &entries.values[pos])),
            Greater => low = mid + 1,
        }
    }
    None
}

#[inline]
fn find_field_pos<'v>(entries: &'v MapData, name: &str) -> Option<(usize, &'v Value)> {
    let keys = &entries.domain.keys;
    let name_bytes = name.as_bytes();
    if keys.len() <= SMALL_FUNC_LINEAR_LIMIT {
        let name_len = name_bytes.len();
        let b0 = name_bytes.first().copied().unwrap_or(0);
        for (pos, key) in keys.iter().enumerate() {
            if let Repr::String(k) = &key.0 {
                let kb = k.text.as_bytes();
                if kb.len() == name_len && (name_len == 0 || (kb[0] == b0 && kb == name_bytes)) {
                    return Some((pos, &entries.values[pos]));
                }
            }
        }
        return None;
    }
    find_field_pos_binary(entries, name_bytes)
}

#[inline]
fn find_field_pos_binary<'v>(
    entries: &'v MapData,
    name_bytes: &[u8],
) -> Option<(usize, &'v Value)> {
    let keys = &entries.domain.keys;
    let mut low = 0;
    let mut high = keys.len();
    while low < high {
        let mid = low + (high - low) / 2;
        let pos = entries.domain.canonical_idx(mid);
        let cmp = match &keys[pos].0 {
            Repr::String(k) => name_bytes.cmp(k.text.as_bytes()),
            _ => Greater,
        };
        match cmp {
            Less => high = mid,
            Equal => return Some((pos, &entries.values[pos])),
            Greater => low = mid + 1,
        }
    }
    None
}

#[inline]
fn find_field<'v>(entries: &'v MapData, name: &str) -> Option<&'v Value> {
    find_field_pos(entries, name).map(|(_, value)| value)
}

const fn wrong_index(target: &Value, index: &Value, expected: Kind) -> ValueError {
    ValueError::WrongIndexKind {
        target: target.kind(),
        expected,
        actual: index.kind(),
    }
}
