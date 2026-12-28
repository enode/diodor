//! Fast flat-scalar-record membership, provenance lookup, and two-field extraction.

use std::sync::Arc;

use crate::{MapDomain, Repr, SetData, TextData, Value};

use super::super::record::find_field_pos_text;
use super::super::{FAST_RECORD_LIMIT, Native};
use super::{
    FlatRecordDomain, MAX_APPEND_PROV_ADDED, MAX_RECORD_SCHEMAS, RecordProbeMatch,
    SET_COMPOUND_CACHE_MASK, SET_COMPOUND_MIN_LEN, SetCompoundCacheSlot, SetCompoundShape,
    atoms_eq_safe, binary_search_set,
    compound_shape::{classify_set_compound, merge_int_function},
    lookup_set_append_prov, probe_matches_elem_type, record_matches_schema, searchable_atom,
    set_cache_slot, try_classify_flat_scalar_records,
};

#[inline]
fn same_record_key_order(a: &MapDomain, b: &MapDomain) -> bool {
    a.keys.len() == b.keys.len()
        && a.keys
            .iter()
            .zip(b.keys.iter())
            .all(|(ak, bk)| ak.as_str().zip(bk.as_str()).is_some_and(|(a, b)| a == b))
}

pub(super) fn merge_flat_scalar_record(domains: &mut Vec<FlatRecordDomain>, elem: &Value) -> bool {
    let Repr::Record(entries) = &elem.0 else {
        return false;
    };
    let n = entries.values.len();
    if n > 8 {
        return false;
    }
    for domain in domains.iter_mut() {
        if domain.len != n {
            continue;
        }
        if !Arc::ptr_eq(&domain.domain, &entries.domain)
            && !same_record_key_order(&domain.domain, &entries.domain)
        {
            return false;
        }
        return entries
            .values
            .iter()
            .zip(domain.field_atoms.iter_mut().take(n))
            .all(|(v, acc)| {
                if let (Some(a), Some(b)) = (searchable_atom(v), *acc)
                    && let Some(m) = atoms_eq_safe(b, a)
                {
                    *acc = Some(m);
                    true
                } else {
                    false
                }
            });
    }
    if domains.len() >= MAX_RECORD_SCHEMAS {
        return false;
    }
    let mut field_atoms = [None; 8];
    for (v, dst) in entries.values.iter().zip(field_atoms.iter_mut().take(n)) {
        let Some(atom) = searchable_atom(v) else {
            return false;
        };
        *dst = Some(atom);
    }
    domains.push(FlatRecordDomain {
        domain: Arc::clone(&entries.domain),
        len: n,
        field_atoms,
    });
    true
}

pub(super) fn contains_uniform_compound(
    native: Native<'_>,
    data: &Arc<SetData>,
    element: &Value,
) -> Option<bool> {
    if data.elements.raw.len() < SET_COMPOUND_MIN_LEN {
        return None;
    }
    if !matches!(
        element.0,
        Repr::Tuple(_) | Repr::Record(_) | Repr::Function(_) | Repr::IntervalFunction(_)
    ) {
        return None;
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
        let shape = &slots[slot_idx].as_ref()?.shape;
        match_compound_shape(native, data, shape, element)
    })
}

fn match_compound_shape(
    native: Native<'_>,
    data: &SetData,
    shape: &SetCompoundShape,
    element: &Value,
) -> Option<bool> {
    match shape {
        SetCompoundShape::UniformTuple(ty) => {
            probe_matches_elem_type(element, ty).then(|| binary_search_set(data, element))
        }
        SetCompoundShape::IntFunctions(atom) => {
            let mut probe_atom = *atom;
            merge_int_function(&mut probe_atom, element).then(|| binary_search_set(data, element))
        }
        SetCompoundShape::UniformRecords(schemas) => {
            let Repr::Record(entries) = &element.0 else {
                return None;
            };
            let mut same_len = false;
            for schema in schemas {
                same_len |= schema.field_names.len() == entries.values.len();
                match record_matches_schema(entries, schema) {
                    RecordProbeMatch::Matched => {
                        return native
                            .record_keys_ordered(element)
                            .then(|| binary_search_set(data, element));
                    }
                    RecordProbeMatch::IncompatibleFieldValue => return None,
                    RecordProbeMatch::DifferentFields => {}
                }
            }
            (!same_len && entries.values.len() <= FAST_RECORD_LIMIT).then_some(false)
        }
        SetCompoundShape::FlatScalarRecords(domains) => {
            let Repr::Record(entries) = &element.0 else {
                return None;
            };
            let mut same_len = false;
            for domain in domains {
                if domain.len != entries.values.len() {
                    continue;
                }
                same_len = true;
                if Arc::ptr_eq(&domain.domain, &entries.domain)
                    || same_record_key_order(&domain.domain, &entries.domain)
                {
                    let matched = entries
                        .values
                        .iter()
                        .zip(domain.field_atoms.iter().take(domain.len))
                        .all(|(v, acc)| {
                            searchable_atom(v)
                                .zip(*acc)
                                .is_some_and(|(a, b)| atoms_eq_safe(b, a).is_some())
                        });
                    return matched.then(|| binary_search_set(data, element));
                }
            }
            (!same_len && entries.values.len() <= FAST_RECORD_LIMIT).then_some(false)
        }
        SetCompoundShape::Unsupported => None,
    }
}

pub(super) enum TwoFieldExtract<'a> {
    Both(&'a Value, &'a Value),
    OnlyFirst(&'a Value),
    MissingFirst,
}

pub(super) fn record_all_ordered(native: Native<'_>, elem: &Value) -> bool {
    let Repr::Record(entries) = &elem.0 else {
        return false;
    };
    let Some(tokens) = native.text_order else {
        return true;
    };
    entries.domain.keys.iter().all(|k| match &k.0 {
        Repr::String(text) => tokens.token_cached(text).is_some(),
        _ => false,
    }) && entries.values.iter().all(|v| match &v.0 {
        Repr::String(text) | Repr::Model(text) => tokens.token_cached(text).is_some(),
        Repr::Int(_) | Repr::Bool(_) => true,
        _ => false,
    })
}

#[inline]
pub(super) fn extract_two_field_or_poison<'a>(
    elem: &'a Value,
    f1: &Arc<TextData>,
    f2: &Arc<TextData>,
    domain_cache: &mut [(usize, usize, Option<usize>)],
    domain_cache_len: &mut usize,
) -> TwoFieldExtract<'a> {
    let Repr::Record(entries) = &elem.0 else {
        return TwoFieldExtract::MissingFirst;
    };
    if let Some(atom_pos) = &entries.domain.atom_pos
        && atom_pos.kind == crate::AtomPosKind::String
    {
        let Some(p1) = atom_pos.get_nonzero(f1.canon_id()) else {
            return TwoFieldExtract::MissingFirst;
        };
        return match atom_pos.get_nonzero(f2.canon_id()) {
            Some(p2) => TwoFieldExtract::Both(&entries.values[p1], &entries.values[p2]),
            None => TwoFieldExtract::OnlyFirst(&entries.values[p1]),
        };
    }
    let addr = Arc::as_ptr(&entries.domain).addr();
    for &(cached_addr, p1, p2) in domain_cache.iter().take(*domain_cache_len) {
        if cached_addr == addr {
            let Some(v1) = entries.values.get(p1) else {
                return TwoFieldExtract::MissingFirst;
            };
            return match p2.and_then(|p2| entries.values.get(p2)) {
                Some(v2) => TwoFieldExtract::Both(v1, v2),
                None => TwoFieldExtract::OnlyFirst(v1),
            };
        }
    }
    let Some((p1, v1)) = find_field_pos_text(entries, f1) else {
        return TwoFieldExtract::MissingFirst;
    };
    let p2_opt = find_field_pos_text(entries, f2);
    if *domain_cache_len < domain_cache.len() {
        domain_cache[*domain_cache_len] = (addr, p1, p2_opt.map(|(p, _)| p));
        *domain_cache_len += 1;
    }
    match p2_opt {
        Some((_, v2)) => TwoFieldExtract::Both(v1, v2),
        None => TwoFieldExtract::OnlyFirst(v1),
    }
}

impl Native<'_> {
    /// If `set` is an explicit set produced by appending `1..=4` elements to
    /// `parent` while copying `parent`'s raw prefix verbatim, returns
    /// `(parent_value, base_len)`.
    #[must_use]
    pub fn set_append_provenance(self, set: &Value) -> Option<(Value, usize)> {
        let Repr::Set(data) = &set.0 else {
            return None;
        };
        let (parent, base_len, _, _) = lookup_set_append_prov(data)?;
        let raw_len = data.elements.raw.len();
        if parent.elements.raw.len() != base_len
            || raw_len <= base_len
            || raw_len > base_len.saturating_add(MAX_APPEND_PROV_ADDED)
        {
            return None;
        }
        Some((Value(Repr::Set(parent)), base_len))
    }
}
