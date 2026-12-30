//! Functions that TLC cannot compare because of their domains.
//!
//! TLC stops when it compares a function over an interval with one that has a
//! model value in its domain, but not when the integers are a listed set. The
//! values here do not say which of the two they are.

use std::collections::HashMap;

use diodor_values::{Enumeration, Kind, ModelType, Native, Value, ValueKey};

/// Whether values that can meet in a comparison include, at the same place, a
/// function of integers and a function of model values.
pub(super) fn clash<'v>(native: Native<'_>, values: impl IntoIterator<Item = &'v Value>) -> bool {
    let compound = |value: &Value| {
        matches!(
            value.kind(),
            Kind::Set | Kind::Function | Kind::Tuple | Kind::Record
        )
    };
    let (mut integers, mut models) = (false, false);
    let (mut elements, mut keys) = (Vec::new(), Vec::new());
    let mut fields: HashMap<ValueKey, Vec<Value>> = HashMap::new();
    for value in values.into_iter().filter(|value| compound(value)) {
        if value.contiguous_int_bounds().is_some() {
            continue;
        }
        if value.kind() == Kind::Set {
            let listed = native.enumerate(value, Enumeration::Normalized);
            elements.extend(listed.into_iter().flatten().filter(compound));
            continue;
        }
        for (key, value) in value.entries().into_iter().flatten() {
            integers |= key.as_int().is_some();
            models |= key.model_type() == Some(ModelType::Untyped);
            if compound(value) {
                fields.entry(key.key()).or_default().push(value.clone());
            }
            if compound(&key) {
                keys.push(key);
            }
        }
        if integers && models {
            return true;
        }
    }
    let nested = fields.into_values().chain([elements, keys]);
    nested
        .filter(|values| !values.is_empty())
        .any(|values| clash(native, &values))
}
