//! Classification of explicit-set elements whose native equality never errors
//! and coincides with extensional equality, so membership can binary-search.

use crate::{Repr, SetData, Value};

use super::{
    MAX_ELEM_TYPE_DEPTH, MAX_RECORD_SCHEMAS, SearchableAtom, SetCompoundShape, atoms_eq_safe,
    classify_elem_type, classify_record_set, merge_elem_types, searchable_atom,
};

pub(super) fn classify_set_compound(data: &SetData) -> SetCompoundShape {
    let raw = &data.elements.raw;
    // `<<>>` is the empty function, so it sorts first among integer functions.
    if raw
        .iter()
        .any(|elem| matches!(elem.0, Repr::Function(_) | Repr::IntervalFunction(_)))
    {
        let mut atom = None;
        return if raw.iter().all(|elem| merge_int_function(&mut atom, elem)) {
            SetCompoundShape::IntFunctions(atom)
        } else {
            SetCompoundShape::Unsupported
        };
    }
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
        Some(Repr::Record(_))
            if !super::super::record::exceeds_record_widths(raw, MAX_RECORD_SCHEMAS) =>
        {
            classify_record_set(raw)
        }
        _ => SetCompoundShape::Unsupported,
    }
}

/// Folds the value type of an integer-interval-domain function into `atom`.
///
/// Returns `false` unless comparing `value` natively with every function already
/// folded in is error-free: lengths compare first, then integer keys, then
/// values of one mutually comparable atom type.
pub(super) fn merge_int_function(atom: &mut Option<SearchableAtom>, value: &Value) -> bool {
    let values = match &value.0 {
        Repr::Tuple(tuple) if tuple.elements.is_empty() => return true,
        Repr::IntervalFunction(function) => &function.values,
        Repr::Function(entries)
            if entries.values.is_empty() || entries.domain.int_range.is_some() =>
        {
            &entries.values
        }
        _ => return false,
    };
    values.iter().all(|value| {
        let Some(next) = searchable_atom(value) else {
            return false;
        };
        let merged = match *atom {
            Some(seen) => atoms_eq_safe(seen, next),
            None => Some(next),
        };
        *atom = merged;
        merged.is_some()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Native, ValueError};

    fn function(low: i32, values: &[Value]) -> Value {
        let high = low + i32::try_from(values.len()).unwrap() - 1;
        Value::function(
            (low..=high)
                .map(Value::int)
                .zip(values.iter().cloned())
                .collect::<Vec<_>>(),
        )
        .unwrap()
    }

    fn linear(set: &Value, element: &Value) -> Result<bool, ValueError> {
        for candidate in set.explicit_set_raw().unwrap_or_default() {
            if Native::utf16().eq(candidate, element)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[test]
    fn int_function_membership_matches_linear_native_equality() {
        let digits = |mut n: i32, len: usize| {
            (0..len)
                .map(|_| {
                    let digit = Value::int(n % 3);
                    n /= 3;
                    digit
                })
                .collect::<Vec<_>>()
        };
        let mut elements = vec![Value::empty_tuple()];
        for len in 1..5_usize {
            for n in 0..3_i32.pow(u32::try_from(len).unwrap()) {
                if n % 4 != 0 {
                    elements.push(function(0, &digits(n, len)));
                }
            }
        }
        let set = Value::set(elements);
        let Repr::Set(data) = &set.0 else {
            panic!("explicit set")
        };
        assert!(matches!(
            classify_set_compound(data),
            SetCompoundShape::IntFunctions(Some(SearchableAtom::Int))
        ));
        let mut probes = vec![Value::empty_tuple(), Value::int(1), Value::string("x")];
        for len in 1..6_usize {
            for n in 0..3_i32.pow(u32::try_from(len).unwrap()) {
                probes.push(function(0, &digits(n, len)));
                probes.push(function(1, &digits(n, len)));
            }
        }
        probes.push(function(0, &[Value::string("x")]));
        probes.push(function(0, &[Value::int(9), Value::string("x")]));
        probes.push(Value::tuple([Value::int(1)]).unwrap());
        for probe in &probes {
            assert_eq!(
                Native::utf16().contains(&set, probe),
                linear(&set, probe),
                "{probe:?}"
            );
        }
    }

    #[test]
    fn mixed_value_kinds_keep_the_erroring_scan() {
        let set = Value::set((0..12).map(|n| {
            let value = if n == 5 {
                Value::bool(true)
            } else {
                Value::int(n)
            };
            function(0, &[value])
        }));
        let probe = function(0, &[Value::int(99)]);
        linear(&set, &probe).unwrap_err();
        assert_eq!(Native::utf16().contains(&set, &probe), linear(&set, &probe));
    }
}
