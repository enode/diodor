use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, PoisonError};

use crate::{
    Enumeration, FastHashMap, Native, Repr, SetData, Value, ValueError,
    native::{Indices, ObservedSets},
};

mod apply;
pub(crate) mod cache;
mod closure;
pub(crate) mod comparable;
mod group;
mod hash;
mod prune;
mod signature;
mod slot_perm;

pub use self::group::ExactSymRep;
use self::group::OrbitInfo;
pub use self::signature::ParentOrbitSig;
pub use self::slot_perm::FlatSlotSpec;

/// Monotonic packed dictionary slot IDs for a state in loader slot order.
///
/// Each entry is either a monotonic `SlotDict` ID or [`u32::MAX`] for
/// unpacked, raw, or updated slots. Keying worker-local symmetry caches by
/// `(group_id, packer_id, slot, packed_id)` is ABA-free because packed
/// dictionary IDs are immutable for the lifetime of `packer_id`.
#[derive(Clone, Copy, Debug)]
pub struct PackedSlotIds<'a> {
    /// Monotonic identifier of the `FramePacker` that owns `ids`.
    pub packer_id: u64,
    /// Slot dictionary IDs in loader slot order (`u32::MAX` = unpacked).
    pub ids: &'a [u32],
}

const WORK_LIMIT: usize = 1_000_000;
const NESTING_LIMIT: usize = 128;

/// A finite symmetry group, with the identity first.
#[derive(Debug)]
pub struct SymmetryGroup {
    id: u64,
    permutations: Vec<ModelPermutation>,
    orbit_info: Option<OrbitInfo>,
    perm_masks: Vec<u64>,
    /// Leading `permutations` (identity included) that generate the rest.
    generators: usize,
    /// Slots in the order TLC compares them, if not the slot order.
    compare_order: Option<Vec<usize>>,
}

/// A bijective substitution on model names. Unlisted names are fixed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ModelPermutation(BTreeMap<Arc<str>, Arc<str>>);

/// Failure to build or apply a native symmetry reduction.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SymmetryError {
    /// The symmetry specification must be an explicit set of functions.
    ExpectedSetOfFunctions,
    /// A permutation's keys and images must be model values.
    ExpectedModelValues,
    /// A permutation must map its domain bijectively onto itself.
    NotBijective,
    /// A permutation attempts to rename a model value across types.
    CrossModelType {
        /// Original model value name.
        source: String,
        /// Proposed image name.
        target: String,
    },
    /// TLC cannot permute an interval-backed function.
    IntervalFunction,
    /// Native normalization equates extensionally distinct set elements.
    NormalizationAlias,
    /// Native ordering ties extensionally distinct minimum representatives.
    AmbiguousRepresentative,
    /// Building or applying the reduction exceeded its work budget.
    WorkLimit,
    /// Applying the reduction exceeded its supported nesting depth.
    NestingLimit,
    /// A native operation failed while building or applying the reduction.
    Value(ValueError),
}

impl fmt::Display for SymmetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExpectedSetOfFunctions => f.write_str("SYMMETRY requires a finite set of functions"),
            Self::ExpectedModelValues => f.write_str("SYMMETRY functions require model values as keys and images"),
            Self::NotBijective => f.write_str("SYMMETRY function must be a bijection of its domain"),
            Self::CrossModelType { source, target } => write!(f, "SYMMETRY cannot rename {source} to {target} across model value types"),
            Self::IntervalFunction => f.write_str("native permutation of an interval-backed function record is undefined (TLC 1.7.4 NullPointerException)"),
            Self::NormalizationAlias => f.write_str("native set normalization equates structurally distinct elements"),
            Self::AmbiguousRepresentative => f.write_str("native state comparison equates structurally distinct symmetry images"),
            Self::WorkLimit => write!(f, "state reduction exceeded its {WORK_LIMIT}-operation budget"),
            Self::NestingLimit => write!(f, "state reduction exceeded its nesting limit of {NESTING_LIMIT}"),
            Self::Value(error) => error.fmt(f),
        }
    }
}

impl Native<'_> {
    /// Deeply normalize a finite value using the native ordering. Unchanged
    /// components retain their immutable storage.
    ///
    /// # Errors
    ///
    /// Returns a native normalization error or a work or nesting limit.
    pub fn deep_normalize(self, value: &Value) -> Result<Value, SymmetryError> {
        if storage_id(value).is_none() {
            return Ok(value.clone());
        }
        let mut budget = WORK_LIMIT;
        self.normalize_value(
            value,
            &mut FastHashMap::default(),
            &mut budget,
            NESTING_LIMIT,
        )
        .map(|updated| updated.unwrap_or_else(|| value.clone()))
    }

    /// Selects the same representative as the safety key and prepares its
    /// values for `VIEW`, exposing native set normalization on private bindings
    /// of both shared and permuted values. Unchanged components retain their
    /// immutable storage.
    ///
    /// # Errors
    ///
    /// Returns an error if representative selection or native normalization
    /// fails, if normalization merges distinct elements, or if preparation
    /// exceeds the work or nesting budget.
    pub fn representative_for_view(
        self,
        symmetry: Option<&SymmetryGroup>,
        ordered: &[&Value],
    ) -> Result<ViewState, SymmetryError> {
        let (representative, observed) =
            if let Some(group) = symmetry.filter(|group| group.order() > 1) {
                let observed = ObservedSets::default();
                let representative = group.representative_inner(
                    self.observe_normalized_sets(&observed),
                    ordered,
                    true,
                )?;
                // The observer is local to this reduction and discarded on unwind.
                let observed = observed
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner);
                (representative, observed)
            } else {
                (None, BTreeMap::new())
            };
        let mut budget = WORK_LIMIT;
        let mut normalized = FastHashMap::default();
        let Some(representative) = representative else {
            let view_bindings =
                self.normalize_ordered_values(ordered, &mut normalized, &mut budget)?;
            return Ok(ViewState {
                representative: None,
                view_bindings,
            });
        };
        for &value in ordered {
            if storage_id(value).is_none() {
                spend(&mut budget, 1)?;
                continue;
            }
            self.normalize_value(value, &mut normalized, &mut budget, NESTING_LIMIT)?;
        }
        let view_bindings = representative
            .iter()
            .map(|value| {
                if storage_id(value).is_none() {
                    spend(&mut budget, 1)?;
                    return Ok(value.clone());
                }
                view_image(
                    value,
                    self,
                    &normalized,
                    &observed,
                    &mut budget,
                    NESTING_LIMIT,
                )
                .map(|updated| updated.unwrap_or_else(|| value.clone()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ViewState {
            representative: Some(representative),
            view_bindings,
        })
    }

    fn normalize_value(
        self,
        value: &Value,
        normalized: &mut FastHashMap<usize, Option<Value>>,
        budget: &mut usize,
        depth: usize,
    ) -> Result<Option<Value>, SymmetryError> {
        let depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
        spend(budget, 1)?;
        let Some(id) = storage_id(value) else {
            return Ok(None);
        };
        if let Some(copy) = normalized.get(&id) {
            return Ok(copy.clone());
        }
        let normalize = |value: &Value| self.normalize_value(value, normalized, budget, depth);
        let copy = match &value.0 {
            Repr::Tuple(values) => update_items(&values.elements, normalize)?
                .map(Value::tuple)
                .transpose()?,
            Repr::Set(set) => {
                let updated = update_items(&set.elements.raw, normalize)?;
                normalize_view_set(self, set, updated)?
            }
            Repr::Record(entries) | Repr::Function(entries) => {
                for key in &entries.domain.keys {
                    check_key_depth(key, depth)?;
                }
                let updated = update_items(&entries.values, normalize)?;
                // The first rebuild used the same validated keys and length.
                // Native ordering depends only on those keys.
                let order = self.map_indices(entries)?;
                if order.is_identity(entries.values.len()) {
                    updated.map(|values| {
                        let values = values.into_boxed_slice();
                        let hash = crate::key::hash_domain_values(&entries.domain, &values);
                        let data = Arc::new(crate::MapData::new(
                            Arc::clone(&entries.domain),
                            values,
                            hash,
                        ));
                        Value(match value.kind() {
                            crate::Kind::Record => Repr::Record(data),
                            _ => Repr::Function(data),
                        })
                    })
                } else {
                    let vals = updated.as_deref().unwrap_or(&entries.values);
                    let pairs: Vec<_> = order
                        .positions()
                        .map(|i| (entries.domain.keys[i].clone(), vals[i].clone()))
                        .collect();
                    Some(Value::explicit_map(pairs, value.kind())?)
                }
            }
            Repr::IntervalFunction(function) => update_items(&function.values, normalize)?
                .map(|values| {
                    Value::interval_function(function.domain.low, function.domain.high, values)
                })
                .transpose()?,
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Model(_) | Repr::Interval(_) => {
                return Ok(None);
            }
        };
        normalized.insert(id, copy.clone());
        Ok(copy)
    }

    fn normalize_ordered_values(
        self,
        ordered: &[&Value],
        normalized: &mut FastHashMap<usize, Option<Value>>,
        budget: &mut usize,
    ) -> Result<Vec<Value>, SymmetryError> {
        let mut view_bindings = Vec::with_capacity(ordered.len());
        for &value in ordered {
            if storage_id(value).is_none() {
                spend(budget, 1)?;
                view_bindings.push(value.clone());
            } else {
                let updated = self.normalize_value(value, normalized, budget, NESTING_LIMIT)?;
                view_bindings.push(updated.unwrap_or_else(|| value.clone()));
            }
        }
        spend(budget, ordered.len())?;
        Ok(view_bindings)
    }
}

/// Private bindings for VIEW and the exact representative that was selected.
#[derive(Debug)]
pub struct ViewState {
    /// The chosen image in slot order, or `None` if the original state won.
    pub representative: Option<Vec<Value>>,
    /// Private values in slot order with the native normalization visible to `VIEW`.
    pub view_bindings: Vec<Value>,
}

fn view_set_order<'s>(
    native: Native<'_>,
    set: &'s Arc<SetData>,
) -> Result<Indices<'s>, SymmetryError> {
    let order = native.explicit_set_order_with_error(
        set,
        Enumeration::Normalized,
        |error, left, right| match (left.as_bool(), right.as_int()) {
            (Some(boolean), Some(integer)) => {
                ValueError::BooleanIntegerOrdering { boolean, integer }
            }
            _ => error,
        },
    )?;
    if order.positions().len() != set.elements.canonical_len() {
        return Err(SymmetryError::NormalizationAlias);
    }
    Ok(order)
}

fn normalize_view_set(
    native: Native<'_>,
    original: &Arc<SetData>,
    updated: Option<Vec<Value>>,
) -> Result<Option<Value>, SymmetryError> {
    let updated = updated.map(|members| Value::set_with_order(members, true));
    let set = match &updated {
        Some(Value(Repr::Set(set))) => set,
        _ => original,
    };
    let order = view_set_order(native, set)?;
    if !order.is_identity(set.elements.raw.len()) {
        let members = order.positions().map(|i| set.elements.raw[i].clone());
        let sorted = Value::set_with_order(members.collect(), true);
        return Ok(Some(sorted.with_origin(original.origin)));
    }
    if set.normalized {
        return Ok(updated.map(|set| set.with_origin(original.origin)));
    }
    let set = Value(Repr::Set(Arc::new(SetData::with_flags(
        set.elements.clone(),
        true,
        set.sym_flags,
        set.key_range,
        set.hash,
    ))));
    Ok(Some(set.with_origin(original.origin)))
}

// Visit in source order even when every item can retain its existing storage.
fn update_items<T: Clone>(
    items: &[T],
    mut update: impl FnMut(&T) -> Result<Option<T>, SymmetryError>,
) -> Result<Option<Vec<T>>, SymmetryError> {
    for (index, item) in items.iter().enumerate() {
        if let Some(replacement) = update(item)? {
            let mut result = Vec::with_capacity(items.len());
            result.extend_from_slice(&items[..index]);
            result.push(replacement);
            for item in &items[index + 1..] {
                result.push(update(item)?.unwrap_or_else(|| item.clone()));
            }
            return Ok(Some(result));
        }
    }
    Ok(None)
}

// TLC normalizes shared compound values in place. The map is local to one
// reduction, and every source allocation remains alive while its ID is used.
fn storage_id(value: &Value) -> Option<usize> {
    let pointer = match &value.0 {
        Repr::Set(set) => Arc::as_ptr(set).cast::<()>(),
        Repr::Tuple(items) => Arc::as_ptr(items).cast::<()>(),
        Repr::Record(entries) | Repr::Function(entries) => Arc::as_ptr(entries).cast::<()>(),
        Repr::IntervalFunction(function) => Arc::as_ptr(function).cast::<()>(),
        _ => return None,
    };
    Some(pointer.addr())
}

const fn is_scalar(value: &Value) -> bool {
    matches!(
        value.0,
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Model(_)
    )
}

fn view_image(
    value: &Value,
    native: Native<'_>,
    normalized: &FastHashMap<usize, Option<Value>>,
    compared: &BTreeMap<usize, Arc<SetData>>,
    budget: &mut usize,
    depth: usize,
) -> Result<Option<Value>, SymmetryError> {
    let depth = depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
    spend(budget, 1)?;
    let Some(id) = storage_id(value) else {
        return Ok(None);
    };
    if let Some(copy) = normalized.get(&id) {
        return Ok(copy.clone());
    }
    let mut restore =
        |value: &Value| view_image(value, native, normalized, compared, budget, depth);
    Ok(match &value.0 {
        Repr::Tuple(values) => update_items(&values.elements, restore)?
            .map(Value::tuple)
            .transpose()?,
        Repr::Set(set) => {
            if !compared.is_empty() && compared.contains_key(&Arc::as_ptr(set).addr()) {
                let order = view_set_order(native, set)?;
                if !set.normalized || !order.is_identity(set.elements.raw.len()) {
                    let members = order
                        .positions()
                        .map(|i| {
                            let member = &set.elements.raw[i];
                            Ok(restore(member)?.unwrap_or_else(|| member.clone()))
                        })
                        .collect::<Result<Vec<_>, SymmetryError>>()?;
                    return Ok(Some(Value::set_with_order(members, true)));
                }
            }
            update_items(&set.elements.raw, restore)?
                .map(|members| Value::set_with_order(members, set.normalized))
        }
        Repr::Record(entries) => {
            view_image_record(entries, native, normalized, compared, budget, depth)?
        }
        Repr::Function(entries) => view_image_function(entries, restore)?,
        _ => None,
    })
}

fn view_image_record(
    entries: &crate::MapData,
    native: Native<'_>,
    normalized: &FastHashMap<usize, Option<Value>>,
    compared: &BTreeMap<usize, Arc<SetData>>,
    budget: &mut usize,
    depth: usize,
) -> Result<Option<Value>, SymmetryError> {
    let updated = update_items(&entries.values, |value| {
        depth.checked_sub(1).ok_or(SymmetryError::NestingLimit)?;
        spend(budget, 1)?;
        view_image(value, native, normalized, compared, budget, depth)
    })?;
    Ok(updated.map(|values| {
        let values = values.into_boxed_slice();
        let hash = crate::key::hash_domain_values(&entries.domain, &values);
        Value(Repr::Record(Arc::new(crate::MapData::new(
            Arc::clone(&entries.domain),
            values,
            hash,
        ))))
    }))
}

fn view_image_function(
    entries: &crate::MapData,
    mut restore: impl FnMut(&Value) -> Result<Option<Value>, SymmetryError>,
) -> Result<Option<Value>, SymmetryError> {
    let pairs: Vec<_> = entries
        .domain
        .keys
        .iter()
        .zip(entries.values.iter())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    update_items(&pairs, |(key, value)| {
        let updated_key = restore(key)?;
        let updated_value = restore(value)?;
        Ok((updated_key.is_some() || updated_value.is_some()).then(|| {
            (
                updated_key.unwrap_or_else(|| key.clone()),
                updated_value.unwrap_or_else(|| value.clone()),
            )
        }))
    })?
    .map(|entries| Value::explicit_map(entries, crate::Kind::Function))
    .transpose()
    .map_err(Into::into)
}

fn check_key_depth(value: &Value, depth: usize) -> Result<(), SymmetryError> {
    crate::fingerprint::check_depth(value, depth).map_err(|_| SymmetryError::NestingLimit)
}

impl std::error::Error for SymmetryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Value(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ValueError> for SymmetryError {
    fn from(error: ValueError) -> Self {
        Self::Value(error)
    }
}

fn spend(budget: &mut usize, work: usize) -> Result<(), SymmetryError> {
    *budget = budget.checked_sub(work).ok_or(SymmetryError::WorkLimit)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Enumeration, Native, SymmetryError, SymmetryGroup, Value, storage_id};

    #[test]
    fn view_keeps_unchanged_compound_storage_in_original_and_winning_image() {
        let tuple = Value::tuple([Value::int(7)]).unwrap();
        let record = Value::record([("value", tuple.clone())]).unwrap();
        let function = Value::function([(Value::string("value"), tuple.clone())]).unwrap();
        let interval = Value::interval_function(3, 3, [tuple.clone()]).unwrap();
        let native = Native::utf16();
        let original = [&tuple, &record, &function, &interval, &tuple];
        let result = native.representative_for_view(None, &original).unwrap();
        assert!(result.representative.is_none());
        for (source, binding) in original.into_iter().zip(&result.view_bindings) {
            assert_eq!(storage_id(source), storage_id(binding));
            assert_eq!(source.kind(), binding.kind());
        }

        let a = Value::model("a");
        let b = Value::model("b");
        let swap = Value::function([(a.clone(), b.clone()), (b.clone(), a)]).unwrap();
        let group = SymmetryGroup::from_value(&Value::set([swap]), native).unwrap();
        let image = Value::tuple([b, record, function, tuple]).unwrap();
        let result = native
            .representative_for_view(Some(&group), &[&image])
            .unwrap();
        let representative = &result.representative.unwrap()[0];
        let binding = &result.view_bindings[0];
        assert_eq!(binding.as_tuple().unwrap()[0].model_name(), Some("a"));
        assert_eq!(storage_id(representative), storage_id(binding));
    }

    #[test]
    fn view_normalizes_shared_nested_sets_without_mutating_the_source() {
        let order = crate::TextOrder::from_interned(["b", "a"]);
        let native = Native::interned(&order);
        let set = Value::set([Value::model("a"), Value::model("b"), Value::model("a")]);
        let nested = Value::set([Value::tuple([set.clone()]).unwrap()]);
        let interval = Value::interval_function(3, 3, [set.clone()]).unwrap();
        let result = native
            .representative_for_view(None, &[&set, &nested, &interval, &set])
            .unwrap();
        let bindings = &result.view_bindings;
        let member = native
            .enumerate(&bindings[1], Enumeration::Stored)
            .unwrap()
            .next()
            .unwrap();
        let shared = [
            &bindings[0],
            &member.as_tuple().unwrap()[0],
            native.apply(&bindings[2], &Value::int(3)).unwrap(),
            &bindings[3],
        ];
        for binding in shared {
            assert_eq!(storage_id(binding), storage_id(&bindings[0]));
            assert_eq!(binding.key(), set.key());
        }
        let names = |set: &Value, enumeration| {
            native
                .enumerate(set, enumeration)
                .unwrap()
                .map(|v| v.model_name().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&set, Enumeration::Stored), ["a", "b", "a"]);
        assert_eq!(names(&set, Enumeration::Normalized), ["b", "a"]);
        assert_eq!(names(&bindings[0], Enumeration::Stored), ["b", "a"]);
        assert_eq!(
            native.domain(&bindings[2]).unwrap().interval_bounds(),
            Some((3, 3))
        );

        let swap = Value::function([
            (Value::model("a"), Value::model("b")),
            (Value::model("b"), Value::model("a")),
        ])
        .unwrap();
        let group = SymmetryGroup::from_value(&Value::set([swap]), native).unwrap();
        assert!(matches!(
            native.representative_for_view(Some(&group), &[&interval]),
            Err(SymmetryError::IntervalFunction)
        ));
    }

    #[test]
    fn view_restores_only_the_winning_sets_that_were_compared() {
        let order = crate::TextOrder::from_interned(["a", "b", "fixed"]);
        let native = Native::interned(&order);
        let a = Value::model("a");
        let b = Value::model("b");
        let swap = Value::function([(a.clone(), b.clone()), (b.clone(), a)]).unwrap();
        let group = SymmetryGroup::from_value(&Value::set([swap]), native).unwrap();
        let set = Value::set([Value::model("fixed"), b.clone(), b]);
        let result = native
            .representative_for_view(Some(&group), &[&set, &set])
            .unwrap();
        let image = result.representative.unwrap();
        let names = |set: &Value, enumeration| {
            native
                .enumerate(set, enumeration)
                .unwrap()
                .map(|v| v.model_name().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&image[0], Enumeration::Stored), ["fixed", "a", "a"]);
        assert_eq!(names(&set, Enumeration::Stored), ["fixed", "b", "b"]);
        assert_eq!(
            names(&result.view_bindings[0], Enumeration::Stored),
            ["a", "fixed"]
        );
        assert_eq!(
            names(&result.view_bindings[1], Enumeration::Stored),
            ["fixed", "a", "a"]
        );
        assert_eq!(
            names(&result.view_bindings[1], Enumeration::Normalized),
            ["a", "fixed"]
        );
    }

    #[test]
    fn view_normalization_keeps_the_first_native_equal_representation() {
        let native = Native::utf16();
        let record = Value::record([("x", Value::int(3))]).unwrap();
        let function = Value::function([(Value::string("x"), Value::int(3))]).unwrap();
        assert_eq!(record.key(), function.key());
        for (first, other) in [(&record, &function), (&function, &record)] {
            let set = Value::set([first.clone(), other.clone()]);
            let result = native.representative_for_view(None, &[&set]).unwrap();
            let mut members = native
                .enumerate(&result.view_bindings[0], Enumeration::Stored)
                .unwrap();
            assert_eq!(members.len(), 1);
            let member = members.next().unwrap();
            assert_eq!(member.kind(), first.kind());
            assert_eq!(storage_id(&member), storage_id(first));
        }
        let different = Value::set([
            Value::string("x"),
            Value::tuple([Value::string("x")]).unwrap(),
        ]);
        assert!(matches!(
            native.representative_for_view(None, &[&different]),
            Err(SymmetryError::Value(crate::ValueError::Incompatible { .. }))
        ));
    }

    #[test]
    fn representative_bypasses_fixed_subvalues_and_preserves_ties_and_errors() {
        let order = crate::TextOrder::from_interned(["a", "b", "c", "d", "fixed", "k", "status"]);
        let native = Native::interned(&order);
        let a = Value::model("a");
        let b = Value::model("b");
        let c = Value::model("c");
        let d = Value::model("d");
        let swap_ab = Value::function([(a.clone(), b.clone()), (b.clone(), a.clone())]).unwrap();
        let swap_cd = Value::function([(c.clone(), d.clone()), (d.clone(), c.clone())]).unwrap();
        let group = SymmetryGroup::from_value(&Value::set([swap_ab, swap_cd]), native).unwrap();

        let task_rec =
            Value::record([("status", Value::string("fixed")), ("k", Value::int(7))]).unwrap();
        let fixed_tasks = Value::function([(
            Value::tuple([Value::string("k"), Value::model("fixed")]).unwrap(),
            task_rec,
        )])
        .unwrap();
        let ab_record = Value::record([("k", b.clone()), ("status", Value::int(1))]).unwrap();

        let representative = |state: [&Value; 3]| {
            let rep = group.representative(native, &state).unwrap();
            rep.unwrap_or_else(|| state.into_iter().cloned().collect())
        };
        let swapped = Value::record([("k", a.clone()), ("status", Value::int(1))]).unwrap();
        let rep = representative([&fixed_tasks, &ab_record, &d]);
        for state in [
            [&fixed_tasks, &ab_record, &c],
            [&fixed_tasks, &swapped, &c],
            [&fixed_tasks, &swapped, &d],
        ] {
            let other = representative(state);
            assert_eq!(storage_id(&other[0]), storage_id(&fixed_tasks));
            assert!(crate::equal_value(&other[1], &rep[1]));
            assert!(crate::equal_value(&other[2], &rep[2]));
        }

        // A state equal to its images keeps its storage.
        let sym_tie = Value::function([(a, Value::int(1)), (b, Value::int(1))]).unwrap();
        assert!(group.representative(native, &[&sym_tie]).unwrap().is_none());

        // Mixed unorderable set still errors even when fixed by the group.
        let mixed = Value::set([Value::int(1), Value::bool(true)]);
        assert!(matches!(
            group.representative(native, &[&fixed_tasks, &mixed]),
            Err(SymmetryError::Value(_))
        ));
    }

    #[test]
    fn invariance_check_sorts_nested_sets_on_demand() {
        let native = Native::utf16();
        let group = symmetric_group_from_sets(&[&["a", "b"]], native);
        let pair = |first: Value, second: Value| {
            let set = Value::set([first]);
            set.set_insert_unique(second).unwrap()
        };
        let record = |low: i32, name: &str| {
            let numbers = pair(Value::int(low), Value::int(low + 2));
            Value::record([("k", numbers), ("m", Value::model(name))]).unwrap()
        };
        assert!(!group.is_value_invariant(&pair(record(1, "a"), record(2, "b"))));
        assert!(group.is_value_invariant(&pair(record(1, "a"), record(1, "b"))));
    }

    fn symmetric_group_from_sets(sets: &[&[&str]], native: Native<'_>) -> SymmetryGroup {
        let mut gens = Vec::new();
        for names in sets {
            for i in 0..names.len() {
                for j in (i + 1)..names.len() {
                    let entries = names.iter().enumerate().map(|(k, &name)| {
                        let target = if k == i {
                            names[j]
                        } else if k == j {
                            names[i]
                        } else {
                            name
                        };
                        (Value::model(name), Value::model(target))
                    });
                    gens.push(Value::function(entries).unwrap());
                }
            }
        }
        SymmetryGroup::from_value(&Value::set(gens), native).unwrap()
    }

    fn reference_hash_ordered_slots_128(env_slots: &[usize], values: &[Value]) -> u128 {
        super::hash::hash_ordered_slot_values_128(env_slots, values)
    }

    fn assert_streaming_matches_reference(
        group: &SymmetryGroup,
        native: Native<'_>,
        env_slots: &[usize],
        ordered: &[&Value],
    ) {
        let raw_owned: Vec<Value> = ordered.iter().map(|v| (*v).clone()).collect();
        let raw_fp = reference_hash_ordered_slots_128(env_slots, &raw_owned);
        for (perm_idx, perm) in group.permutations().enumerate() {
            let applied: Vec<Value> = ordered
                .iter()
                .map(|v| perm.apply(v, native).unwrap())
                .collect();
            let expected = reference_hash_ordered_slots_128(env_slots, &applied);
            let actual = group
                .hash_permuted_128(native, env_slots, ordered, perm_idx)
                .unwrap();
            assert_eq!(actual, expected, "perm_idx={perm_idx} hash mismatch");
        }
        let rep = group.representative(native, ordered).unwrap();
        let expected_canon = match rep {
            Some(vals) => reference_hash_ordered_slots_128(env_slots, &vals),
            None => raw_fp,
        };
        let actual_canon = group
            .representative_fp128_overlay(native, env_slots, ordered, raw_fp, None)
            .unwrap();
        assert_eq!(actual_canon, expected_canon, "overlay canonical mismatch");
    }

    #[test]
    fn hash_permuted_128_matches_apply_across_types_and_s4_group() {
        let native = Native::utf16();
        let group = symmetric_group_from_sets(&[&["s1", "s2", "s3", "s4"]], native);
        assert_eq!(group.order(), 24);
        let s1 = Value::model("s1");
        let s2 = Value::model("s2");
        let s3 = Value::model("s3");
        let s4 = Value::model("s4");
        let fixed = Value::model("fixed");

        // Raft-shaped slots + Interval + Record + Tuple + Set + general Function.
        let configs = Value::tuple([
            Value::set([s3.clone(), s1.clone()]),
            Value::set([s4.clone(), s2.clone(), s1.clone()]),
        ])
        .unwrap();
        let committed = Value::set([
            Value::record([("term", Value::int(0)), ("index", Value::int(1))]).unwrap(),
            Value::record([("term", Value::int(2)), ("index", Value::int(2))]).unwrap(),
        ]);
        let current_term = Value::function([
            (s1.clone(), Value::int(1)),
            (s2.clone(), Value::int(3)),
            (s3.clone(), Value::int(1)),
            (s4.clone(), Value::int(2)),
        ])
        .unwrap();
        let state_fn = Value::function([
            (s1.clone(), Value::string("Follower")),
            (s2.clone(), Value::string("Leader")),
            (s3.clone(), Value::string("Follower")),
            (s4.clone(), Value::string("Candidate")),
        ])
        .unwrap();
        let log_entry = Value::record([("term", Value::int(2)), ("v", Value::int(1))]).unwrap();
        let log_fn = Value::function([
            (s1.clone(), Value::tuple([log_entry.clone()]).unwrap()),
            (s2.clone(), Value::empty_tuple()),
            (s3.clone(), Value::tuple([log_entry.clone()]).unwrap()),
            (
                s4.clone(),
                Value::tuple([log_entry.clone(), log_entry]).unwrap(),
            ),
        ])
        .unwrap();
        let interval = Value::interval(1, 5);
        let mixed_set = Value::set([s4.clone(), fixed.clone(), s2.clone(), s4.clone()]);
        let compound_fn = Value::function([
            (
                Value::tuple([s3.clone(), Value::int(1)]).unwrap(),
                s1.clone(),
            ),
            (
                Value::tuple([s1.clone(), Value::int(2)]).unwrap(),
                s4.clone(),
            ),
        ])
        .unwrap();
        let partial_fn = Value::function([
            (s2.clone(), Value::set([s3.clone(), fixed])),
            (s4.clone(), Value::interval(2, 4)),
        ])
        .unwrap();

        let env_slots = [4, 1, 0, 3, 2, 5, 6, 7, 8];
        let ordered = [
            &configs,
            &committed,
            &current_term,
            &state_fn,
            &log_fn,
            &interval,
            &mixed_set,
            &compound_fn,
            &partial_fn,
        ];
        assert_streaming_matches_reference(&group, native, &env_slots, &ordered);

        // Symmetric tying state where multiple permutations tie in orbit signature.
        let sym_term = Value::function([
            (s1.clone(), Value::int(1)),
            (s2.clone(), Value::int(1)),
            (s3.clone(), Value::int(1)),
            (s4, Value::int(1)),
        ])
        .unwrap();
        let sym_cfg = Value::tuple([Value::set([s2.clone(), s3])]).unwrap();
        assert_streaming_matches_reference(&group, native, &[1, 0], &[&sym_term, &sym_cfg]);

        // IntervalFunction still errors on non-identity permutation.
        let interval_fn = Value::interval_function(1, 2, [s2, s1]).unwrap();
        assert!(matches!(
            group.hash_permuted_128(native, &[0], &[&interval_fn], 1),
            Err(SymmetryError::IntervalFunction)
        ));
    }

    #[test]
    fn hash_permuted_128_and_incremental_sig_match_on_144_element_s4_x_s3_group() {
        let native = Native::utf16();
        let group =
            symmetric_group_from_sets(&[&["r1", "r2", "r3", "r4"], &["v1", "v2", "v3"]], native);
        assert_eq!(group.order(), 144);
        let r1 = Value::model("r1");
        let r2 = Value::model("r2");
        let r3 = Value::model("r3");
        let r4 = Value::model("r4");
        let v1 = Value::model("v1");
        let v2 = Value::model("v2");
        let v3 = Value::model("v3");
        let none = Value::model("none");
        let any = Value::model("any");

        let max_ballot = Value::function([
            (r1.clone(), Value::int(1)),
            (r2.clone(), Value::int(2)),
            (r3.clone(), Value::int(1)),
            (r4.clone(), Value::int(0)),
        ])
        .unwrap();
        let max_val = Value::function([
            (r1.clone(), v3.clone()),
            (r2.clone(), v1.clone()),
            (r3.clone(), v3.clone()),
            (r4, none.clone()),
        ])
        .unwrap();
        let p2a = Value::record([
            ("type", Value::string("P2a")),
            ("ballot", Value::int(1)),
            ("value", any),
        ])
        .unwrap();
        let p2b_1 = Value::record([
            ("type", Value::string("P2b")),
            ("ballot", Value::int(1)),
            ("acceptor", r3),
            ("value", v3.clone()),
        ])
        .unwrap();
        let p2b_2 = Value::record([
            ("type", Value::string("P2b")),
            ("ballot", Value::int(2)),
            ("acceptor", r2),
            ("value", v1),
        ])
        .unwrap();
        let p2b_3 = Value::record([
            ("type", Value::string("P2b")),
            ("ballot", Value::int(1)),
            ("acceptor", r1),
            ("value", v2.clone()),
        ])
        .unwrap();
        let messages = Value::set([p2a.clone(), p2b_1.clone(), p2b_2.clone()]);
        let env_slots = [2, 0, 4, 3, 1];
        let parent_ordered = [&v2, &none, &max_ballot, &max_val, &messages];
        assert_streaming_matches_reference(&group, native, &env_slots, &parent_ordered);

        // Incremental O(1) additive orbit signature check across 1-slot & 2-slot deltas.
        let parent_sig = group.parent_orbit_sig(&parent_ordered).unwrap();
        let messages_next = Value::set([p2a, p2b_1, p2b_2, p2b_3]);
        let child_ordered = [&v2, &v3, &max_ballot, &max_val, &messages_next];
        let mut inc_sig = [0_u64; 64];
        assert!(
            group.delta_orbit_sig(&parent_sig, &[(1, &v3), (4, &messages_next)], &mut inc_sig,),
            "incremental delta signature must succeed"
        );
        let full_child = group.parent_orbit_sig(&child_ordered).unwrap();
        let orbit = group.orbit_info.as_ref().unwrap();
        assert_eq!(
            inc_sig[..orbit.num_moved],
            full_child.parent_sig[..orbit.num_moved],
            "incremental signature must equal full signature bit-for-bit"
        );

        let child_raw = reference_hash_ordered_slots_128(
            &env_slots,
            &child_ordered
                .iter()
                .map(|v| (*v).clone())
                .collect::<Vec<_>>(),
        );
        let fp_inc = group
            .representative_fp128_overlay(
                native,
                &env_slots,
                &child_ordered,
                child_raw,
                Some(&inc_sig),
            )
            .unwrap();
        let fp_full = group
            .representative_fp128_overlay(native, &env_slots, &child_ordered, child_raw, None)
            .unwrap();
        let rep = group.representative(native, &child_ordered).unwrap();
        let fp_ref = match rep {
            Some(vals) => reference_hash_ordered_slots_128(&env_slots, &vals),
            None => child_raw,
        };
        assert_eq!(fp_inc, fp_ref);
        assert_eq!(fp_full, fp_ref);
    }

    fn perm_fn(pairs: &[(&Value, &Value)]) -> Value {
        Value::function(pairs.iter().map(|&(k, v)| (k.clone(), v.clone()))).unwrap()
    }

    #[test]
    fn stabilizer_pruning_and_perm_hash_cache_preserve_s4_orbit_invariance() {
        let native = Native::utf16();
        let s4_models: Vec<Value> = ["s1", "s2", "s3", "s4"]
            .into_iter()
            .map(Value::model)
            .collect();
        let s4 = SymmetryGroup::from_value(
            &Value::set([
                perm_fn(&[
                    (&s4_models[0], &s4_models[1]),
                    (&s4_models[1], &s4_models[0]),
                ]),
                perm_fn(&[
                    (&s4_models[0], &s4_models[1]),
                    (&s4_models[1], &s4_models[2]),
                    (&s4_models[2], &s4_models[3]),
                    (&s4_models[3], &s4_models[0]),
                ]),
            ]),
            native,
        )
        .unwrap();
        assert_eq!(s4.order(), 24);
        let (s1, s2, s3, s4m) = (&s4_models[0], &s4_models[1], &s4_models[2], &s4_models[3]);
        let cycle_edges = Value::set([
            Value::tuple([s1.clone(), s2.clone()]).unwrap(),
            Value::tuple([s2.clone(), s3.clone()]).unwrap(),
            Value::tuple([s3.clone(), s4m.clone()]).unwrap(),
            Value::tuple([s4m.clone(), s1.clone()]).unwrap(),
        ]);
        let pair_fn = Value::function([
            (s1.clone(), Value::int(1)),
            (s2.clone(), Value::int(1)),
            (s3.clone(), Value::int(2)),
            (s4m.clone(), Value::int(2)),
        ])
        .unwrap();
        let all_sym_fn = Value::function([
            (s1.clone(), Value::int(0)),
            (s2.clone(), Value::int(0)),
            (s3.clone(), Value::int(0)),
            (s4m.clone(), Value::int(0)),
        ])
        .unwrap();
        let env_slots = [0, 1, 2];
        for state in [
            vec![all_sym_fn.clone(), Value::set([]), Value::int(1)],
            vec![pair_fn, Value::set([s1.clone(), s2.clone()]), Value::int(2)],
            vec![all_sym_fn, cycle_edges, Value::int(3)],
        ] {
            let refs: Vec<&Value> = state.iter().collect();
            let base_raw = reference_hash_ordered_slots_128(&env_slots, &state);
            let base_fp = s4
                .representative_fp128_overlay(native, &env_slots, &refs, base_raw, None)
                .unwrap();
            let base_rep = s4
                .representative(native, &refs)
                .unwrap()
                .unwrap_or_else(|| state.clone());
            for perm in s4.permutations() {
                let permuted: Vec<Value> = state
                    .iter()
                    .map(|v| perm.apply(v, native).unwrap())
                    .collect();
                let p_refs: Vec<&Value> = permuted.iter().collect();
                let p_raw = reference_hash_ordered_slots_128(&env_slots, &permuted);
                assert_eq!(
                    s4.representative_fp128_overlay(native, &env_slots, &p_refs, p_raw, None)
                        .unwrap(),
                    base_fp
                );
                let p_rep = s4
                    .representative(native, &p_refs)
                    .unwrap()
                    .unwrap_or_else(|| permuted.clone());
                assert!(
                    p_rep
                        .iter()
                        .zip(base_rep.iter())
                        .all(|(a, b)| crate::equal_value(a, b))
                );
            }
        }
    }

    #[test]
    fn stabilizer_pruning_and_perm_hash_cache_preserve_s4_x_s3_orbit_invariance() {
        let native = Native::utf16();
        let r: Vec<Value> = ["r1", "r2", "r3", "r4"]
            .into_iter()
            .map(Value::model)
            .collect();
        let v: Vec<Value> = ["v1", "v2", "v3"].into_iter().map(Value::model).collect();
        let s4xs3 = SymmetryGroup::from_value(
            &Value::set([
                perm_fn(&[(&r[0], &r[1]), (&r[1], &r[0])]),
                perm_fn(&[
                    (&r[0], &r[1]),
                    (&r[1], &r[2]),
                    (&r[2], &r[3]),
                    (&r[3], &r[0]),
                ]),
                perm_fn(&[(&v[0], &v[1]), (&v[1], &v[0])]),
                perm_fn(&[(&v[0], &v[1]), (&v[1], &v[2]), (&v[2], &v[0])]),
            ]),
            native,
        )
        .unwrap();
        assert_eq!(s4xs3.order(), 144);
        let diag_msgs = Value::set([
            Value::record([("a", r[0].clone()), ("v", v[0].clone())]).unwrap(),
            Value::record([("a", r[1].clone()), ("v", v[1].clone())]).unwrap(),
        ]);
        let r_fn = Value::function([
            (r[0].clone(), Value::int(1)),
            (r[1].clone(), Value::int(1)),
            (r[2].clone(), Value::int(0)),
            (r[3].clone(), Value::int(0)),
        ])
        .unwrap();
        let env_slots = [0, 1, 2];
        let state = vec![r_fn, diag_msgs, Value::set([v[2].clone()])];
        let refs: Vec<&Value> = state.iter().collect();
        let base_raw = reference_hash_ordered_slots_128(&env_slots, &state);
        let base_fp = s4xs3
            .representative_fp128_overlay(native, &env_slots, &refs, base_raw, None)
            .unwrap();
        for perm in s4xs3.permutations().step_by(3) {
            let permuted: Vec<Value> = state
                .iter()
                .map(|val| perm.apply(val, native).unwrap())
                .collect();
            let p_refs: Vec<&Value> = permuted.iter().collect();
            let p_raw = reference_hash_ordered_slots_128(&env_slots, &permuted);
            assert_eq!(
                s4xs3
                    .representative_fp128_overlay(native, &env_slots, &p_refs, p_raw, None)
                    .unwrap(),
                base_fp
            );
        }
    }

    #[test]
    fn id_space_symmetry_caches_preserve_orbit_invariance_and_packer_isolation() {
        let native = Native::utf16();
        let s4 = symmetric_group_from_sets(&[&["s1", "s2", "s3", "s4"]], native);
        let (s1, s2, s3, s4m) = (
            Value::model("s1"),
            Value::model("s2"),
            Value::model("s3"),
            Value::model("s4"),
        );
        let state_a = [
            Value::function([
                (s1.clone(), Value::int(2)),
                (s2.clone(), Value::int(1)),
                (s3.clone(), Value::int(1)),
                (s4m.clone(), Value::int(0)),
            ])
            .unwrap(),
            Value::set([s2.clone(), s3.clone(), s4m.clone()]),
        ];
        let state_b = [
            Value::function([
                (s1.clone(), Value::int(0)),
                (s2.clone(), Value::int(3)),
                (s3, Value::int(0)),
                (s4m, Value::int(0)),
            ])
            .unwrap(),
            Value::set([s1, s2]),
        ];
        let env_slots = [1, 0];
        let assert_packed_matches = |state: &[Value], packer_id: u64, ids: &[u32]| -> u128 {
            let refs: Vec<&Value> = state.iter().collect();
            let raw = reference_hash_ordered_slots_128(&env_slots, state);
            let packed = super::PackedSlotIds { packer_id, ids };
            let parent_sig = s4.parent_orbit_sig_packed(&refs, Some(packed)).unwrap();
            let mut sig = [0_u64; 64];
            assert!(s4.delta_orbit_sig_packed(&parent_sig, &[], Some(packed), &mut sig));
            let expected = s4
                .representative_fp128_overlay(native, &env_slots, &refs, raw, None)
                .unwrap();
            for _ in 0..2 {
                let actual = s4
                    .representative_fp128_overlay_packed(
                        native,
                        &env_slots,
                        &refs,
                        raw,
                        Some(&sig),
                        Some(packed),
                    )
                    .unwrap();
                assert_eq!(actual, expected);
            }
            expected
        };
        let fp_a = assert_packed_matches(&state_a, 101, &[7, 3]);
        // Different packer_id with identical (slot, packed_id) must never alias.
        let fp_b = assert_packed_matches(&state_b, 102, &[7, 3]);
        assert_ne!(fp_a, fp_b);
        // u32::MAX sentinel bypasses ID caches; clear_worker_caches resets cleanly.
        assert_eq!(
            assert_packed_matches(&state_b, 101, &[u32::MAX, u32::MAX]),
            fp_b
        );
        crate::clear_worker_caches();
        assert_eq!(assert_packed_matches(&state_a, 101, &[7, 3]), fp_a);
    }

    #[test]
    fn moved_model_set_apply_and_swap_automorphism_match_reference() {
        let native = Native::utf16();
        let s4xs3 =
            symmetric_group_from_sets(&[&["r1", "r2", "r3", "r4"], &["v1", "v2", "v3"]], native);
        let (r1, r2, r3, r4) = (
            Value::model("r1"),
            Value::model("r2"),
            Value::model("r3"),
            Value::model("r4"),
        );
        let (v1, v2, v3) = (Value::model("v1"), Value::model("v2"), Value::model("v3"));
        let quorum = Value::set([r2.clone(), r3.clone(), r4.clone()]);
        let msgs = Value::set([
            Value::record([
                ("acceptor", r2.clone()),
                ("ballot", Value::int(1)),
                ("type", Value::string("P2b")),
                ("value", v2.clone()),
            ])
            .unwrap(),
            Value::record([
                ("acceptor", r3.clone()),
                ("ballot", Value::int(1)),
                ("type", Value::string("P2b")),
                ("value", v2.clone()),
            ])
            .unwrap(),
            Value::record([
                ("ballot", Value::int(1)),
                ("type", Value::string("P2a")),
                ("value", Value::model("any")),
            ])
            .unwrap(),
        ]);
        let max_val = Value::function([(r1, v1), (r2, v2.clone()), (r3, v2), (r4, v3)]).unwrap();
        let state = [quorum, msgs, max_val];
        let refs: Vec<&Value> = state.iter().collect();
        let base_rep = s4xs3
            .representative(native, &refs)
            .unwrap()
            .unwrap_or_else(|| state.to_vec());
        for perm in s4xs3.permutations().step_by(6) {
            let permuted: Vec<Value> = state
                .iter()
                .map(|v| perm.apply(v, native).unwrap())
                .collect();
            let p_refs: Vec<&Value> = permuted.iter().collect();
            let rep = s4xs3
                .representative(native, &p_refs)
                .unwrap()
                .unwrap_or_else(|| permuted.clone());
            assert!(
                rep.iter()
                    .zip(base_rep.iter())
                    .all(|(a, b)| crate::equal_value(a, b))
            );
        }
    }

    fn apply_logical_and_flatten(
        perm: &super::ModelPermutation,
        native: Native<'_>,
        keys: &[Value],
        fns: &[Value],
        extras: &[Value],
    ) -> Vec<Value> {
        let mut flat = Vec::new();
        for f in fns {
            let pf = perm.apply(f, native).unwrap();
            for k in keys {
                flat.push(native.apply(&pf, k).unwrap().clone());
            }
        }
        for e in extras {
            flat.push(perm.apply(e, native).unwrap());
        }
        flat
    }

    fn assert_flat_orbit_soundness(
        base_group: &SymmetryGroup,
        flat_group: &SymmetryGroup,
        native: Native<'_>,
        keys: &[Value],
        fns: &[Value],
        extras: &[Value],
    ) {
        let base_flat = apply_logical_and_flatten(
            base_group.permutations().next().unwrap(),
            native,
            keys,
            fns,
            extras,
        );
        let env_slots: Vec<usize> = (0..base_flat.len()).collect();
        let base_refs: Vec<&Value> = base_flat.iter().collect();
        let base_raw_fp = reference_hash_ordered_slots_128(&env_slots, &base_flat);
        let base_rep = flat_group
            .representative(native, &base_refs)
            .unwrap()
            .unwrap_or_else(|| base_flat.clone());
        let base_canon_fp = flat_group
            .representative_fp128_overlay(native, &env_slots, &base_refs, base_raw_fp, None)
            .unwrap();
        assert_eq!(
            base_canon_fp,
            reference_hash_ordered_slots_128(&env_slots, &base_rep)
        );
        for (perm_idx, perm) in base_group.permutations().enumerate() {
            let p_flat = apply_logical_and_flatten(perm, native, keys, fns, extras);
            let expected_hash = reference_hash_ordered_slots_128(&env_slots, &p_flat);
            let streamed_hash = flat_group
                .hash_permuted_128(native, &env_slots, &base_refs, perm_idx)
                .unwrap();
            assert_eq!(
                streamed_hash, expected_hash,
                "perm_idx={perm_idx} (g(f))[x] == g(f[g^-1(x)])"
            );
            let p_refs: Vec<&Value> = p_flat.iter().collect();
            let p_rep = flat_group
                .representative(native, &p_refs)
                .unwrap()
                .unwrap_or_else(|| p_flat.clone());
            assert!(
                p_rep
                    .iter()
                    .zip(base_rep.iter())
                    .all(|(a, b)| crate::equal_value(a, b)),
                "perm_idx={perm_idx} representative mismatch"
            );
            let p_canon_fp = flat_group
                .representative_fp128_overlay(native, &env_slots, &p_refs, expected_hash, None)
                .unwrap();
            assert_eq!(
                p_canon_fp, base_canon_fp,
                "perm_idx={perm_idx} fp128 mismatch"
            );
        }
    }

    #[test]
    fn flat_orbit_1d_soundness_on_s4_and_delta_sig() {
        let native = Native::utf16();
        let s4 = symmetric_group_from_sets(&[&["s1", "s2", "s3", "s4"]], native);
        let keys = ["s1", "s2", "s3", "s4"].map(Value::model);
        assert!(s4.is_orbit_closed_model_domain(&keys));
        assert!(!s4.is_orbit_closed_model_domain(&keys[..3]));
        let mut specs: Vec<super::FlatSlotSpec> = (0_u32..3)
            .flat_map(|vg| {
                keys.iter().map(move |k| super::FlatSlotSpec::Orbit1D {
                    var_group: vg,
                    key: k.clone(),
                })
            })
            .collect();
        specs.push(super::FlatSlotSpec::Fixed);
        let flat_s4 = s4.with_flat_slots(&specs).unwrap();
        let terms =
            Value::function(keys.iter().cloned().zip([2, 0, 2, 1].map(Value::int))).unwrap();
        let states = Value::function(
            keys.iter()
                .cloned()
                .zip(["Leader", "Follower", "Follower", "Candidate"].map(Value::string)),
        )
        .unwrap();
        let voted = Value::function([
            (keys[0].clone(), keys[0].clone()),
            (keys[1].clone(), keys[2].clone()),
            (keys[2].clone(), Value::model("nil")),
            (keys[3].clone(), keys[0].clone()),
        ])
        .unwrap();
        let configs = Value::tuple([Value::set([keys[0].clone(), keys[2].clone()])]).unwrap();
        let funcs = [terms, states, voted];
        let fixed = [configs];
        assert_flat_orbit_soundness(&s4, &flat_s4, native, &keys, &funcs, &fixed);
        let base_flat = apply_logical_and_flatten(
            s4.permutations().next().unwrap(),
            native,
            &keys,
            &funcs,
            &fixed,
        );
        let base_refs: Vec<&Value> = base_flat.iter().collect();
        let mut parent_sig = super::ParentOrbitSig::empty();
        assert!(flat_s4.fill_parent_orbit_sig_packed(&base_refs, None, &mut parent_sig));
        let mut child = base_flat;
        child[1] = Value::int(3);
        child[9] = keys[1].clone();
        let mut delta_sig = [0_u64; 64];
        assert!(flat_s4.delta_orbit_sig(
            &parent_sig,
            &[(1, &child[1]), (9, &child[9])],
            &mut delta_sig
        ));
        let child_refs: Vec<&Value> = child.iter().collect();
        let full_sig = flat_s4.parent_orbit_sig(&child_refs).unwrap();
        assert_eq!(delta_sig[..4], full_sig.parent_sig[..4]);
        let env_slots: Vec<usize> = (0..child.len()).collect();
        let raw = reference_hash_ordered_slots_128(&env_slots, &child);
        let with_sig = flat_s4
            .representative_fp128_overlay(native, &env_slots, &child_refs, raw, Some(&delta_sig))
            .unwrap();
        let no_sig = flat_s4
            .representative_fp128_overlay(native, &env_slots, &child_refs, raw, None)
            .unwrap();
        assert_eq!(with_sig, no_sig);
    }

    #[test]
    fn flat_orbit_2d_and_grow_set_delta_sig_soundness() {
        let native = Native::utf16();
        let s3 = symmetric_group_from_sets(&[&["a", "b", "c"]], native);
        let keys = ["a", "b", "c"].map(Value::model);
        let mut specs: Vec<super::FlatSlotSpec> = keys
            .iter()
            .flat_map(|k1| {
                keys.iter().map(move |k2| super::FlatSlotSpec::Orbit2D {
                    var_group: 0,
                    key1: k1.clone(),
                    key2: k2.clone(),
                })
            })
            .collect();
        specs.push(super::FlatSlotSpec::Fixed);
        let flat_s3 = s3.with_flat_slots(&specs).unwrap();
        let vals = [
            Value::int(0),
            Value::int(1),
            Value::int(2),
            Value::int(2),
            Value::int(0),
            Value::int(1),
            Value::int(1),
            Value::int(0),
            Value::int(3),
            Value::set([
                Value::record([("src", keys[2].clone()), ("v", Value::int(1))]).unwrap(),
                Value::record([("src", keys[0].clone()), ("v", Value::int(2))]).unwrap(),
            ]),
        ];
        let env_slots: Vec<usize> = (0..vals.len()).collect();
        let refs: Vec<&Value> = vals.iter().collect();
        let raw_fp = reference_hash_ordered_slots_128(&env_slots, &vals);
        let base_fp = flat_s3
            .representative_fp128_overlay(native, &env_slots, &refs, raw_fp, None)
            .unwrap();
        let base_rep = flat_s3
            .representative(native, &refs)
            .unwrap()
            .unwrap_or_else(|| vals.to_vec());
        for (perm_idx, perm) in s3.permutations().enumerate() {
            let p_vals: Vec<Value> = (0..vals.len())
                .map(|dst| {
                    let src = flat_s3.orbit_info.as_ref().unwrap().src_slot(perm_idx, dst);
                    perm.apply(&vals[src], native).unwrap()
                })
                .collect();
            let p_refs: Vec<&Value> = p_vals.iter().collect();
            let p_raw = reference_hash_ordered_slots_128(&env_slots, &p_vals);
            assert_eq!(
                flat_s3
                    .hash_permuted_128(native, &env_slots, &refs, perm_idx)
                    .unwrap(),
                p_raw
            );
            assert_eq!(
                flat_s3
                    .representative_fp128_overlay(native, &env_slots, &p_refs, p_raw, None)
                    .unwrap(),
                base_fp
            );
            let p_rep = flat_s3
                .representative(native, &p_refs)
                .unwrap()
                .unwrap_or_else(|| p_vals.clone());
            assert!(
                p_rep
                    .iter()
                    .zip(base_rep.iter())
                    .all(|(x, y)| crate::equal_value(x, y))
            );
        }
        let parent_sig = flat_s3.parent_orbit_sig(&refs).unwrap();
        let extra = Value::record([("src", keys[1].clone()), ("v", Value::int(0))]).unwrap();
        let mut child = vals.to_vec();
        child[9] = vals[9].set_union_slice(&[extra]).unwrap();
        let child_refs: Vec<&Value> = child.iter().collect();
        let mut delta_sig = [0_u64; 64];
        assert!(flat_s3.delta_orbit_sig_packed_with_old(
            &parent_sig,
            &[(9, &child[9])],
            &[Some(&vals[9])],
            None,
            &mut delta_sig
        ));
        assert_eq!(
            delta_sig[..3],
            flat_s3.parent_orbit_sig(&child_refs).unwrap().parent_sig[..3]
        );
    }

    #[test]
    fn flat_orbit_1d_soundness_on_s4_cross_s3_and_s2() {
        let native = Native::utf16();
        let s4xs3 =
            symmetric_group_from_sets(&[&["r1", "r2", "r3", "r4"], &["v1", "v2", "v3"]], native);
        let replicas = [
            Value::model("r1"),
            Value::model("r2"),
            Value::model("r3"),
            Value::model("r4"),
        ];
        let (v1, v2, v3) = (Value::model("v1"), Value::model("v2"), Value::model("v3"));
        let mut specs: Vec<super::FlatSlotSpec> = Vec::new();
        for vg in 0_u32..2 {
            for r in &replicas {
                specs.push(super::FlatSlotSpec::Orbit1D {
                    var_group: vg,
                    key: r.clone(),
                });
            }
        }
        specs.push(super::FlatSlotSpec::Fixed);
        let flat_g = s4xs3.with_flat_slots(&specs).unwrap();
        let max_ballot = Value::function([
            (replicas[0].clone(), Value::int(1)),
            (replicas[1].clone(), Value::int(1)),
            (replicas[2].clone(), Value::int(3)),
            (replicas[3].clone(), Value::int(0)),
        ])
        .unwrap();
        let max_value = Value::function([
            (replicas[0].clone(), v2.clone()),
            (replicas[1].clone(), v2.clone()),
            (replicas[2].clone(), v3),
            (replicas[3].clone(), Value::model("none")),
        ])
        .unwrap();
        let msgs = Value::set([
            Value::record([
                ("acceptor", replicas[0].clone()),
                ("ballot", Value::int(1)),
                ("value", v2),
            ])
            .unwrap(),
            Value::record([
                ("acceptor", replicas[2].clone()),
                ("ballot", Value::int(3)),
                ("value", v1),
            ])
            .unwrap(),
        ]);
        assert_flat_orbit_soundness(
            &s4xs3,
            &flat_g,
            native,
            &replicas,
            &[max_ballot, max_value],
            &[msgs],
        );

        // Also verify small group (order 2, sequential path).
        let s2 = symmetric_group_from_sets(&[&["a", "b"]], native);
        let ab = [Value::model("a"), Value::model("b")];
        let flat_s2 = s2
            .with_flat_slots(&[
                super::FlatSlotSpec::Orbit1D {
                    var_group: 0,
                    key: ab[0].clone(),
                },
                super::FlatSlotSpec::Orbit1D {
                    var_group: 0,
                    key: ab[1].clone(),
                },
            ])
            .unwrap();
        let f_ab = Value::function([
            (ab[0].clone(), Value::int(9)),
            (ab[1].clone(), Value::int(4)),
        ])
        .unwrap();
        assert_flat_orbit_soundness(&s2, &flat_s2, native, &ab, &[f_ab], &[]);
    }
}
