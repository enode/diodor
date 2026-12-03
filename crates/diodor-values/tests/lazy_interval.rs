//! TLC interval binding and exact-size traversal behavior.

#![cfg(test)]

use diodor_values::{Enumeration, Native, TextOrder, Value, ValueError};

fn bindings(
    set: &Value,
    limit: u64,
) -> Result<impl Iterator<Item = Result<Value, ValueError>>, ValueError> {
    Native::utf16().enumerate_bindings(set, limit)
}

fn has_witness(set: &Value, predicate: impl Fn(i32) -> bool) -> Result<bool, ValueError> {
    for value in bindings(set, 1)?.take(2) {
        if predicate(value?.as_int().unwrap()) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[test]
fn max_singleton_yields_its_witness() {
    assert_eq!(
        has_witness(&Value::interval(i32::MAX, i32::MAX), |n| n == i32::MAX),
        Ok(true)
    );
}

#[test]
fn full_i32_interval_yields_a_negative_witness() {
    assert_eq!(
        has_witness(&Value::interval(i32::MIN, i32::MAX), |n| n < 0),
        Ok(true)
    );
}

#[test]
fn binding_budget_is_independent_of_native_size() {
    let set = Value::interval(i32::MIN, i32::MAX - 1);
    let native = Native::utf16();
    let mut elements = native.enumerate_bindings(&set, 1).unwrap();
    assert_eq!(elements.next().unwrap().unwrap().as_int(), Some(i32::MIN));
    assert_eq!(
        elements.next().unwrap().unwrap_err(),
        ValueError::BindingLimitExceeded { limit: 1 }
    );
    assert!(elements.next().is_none());

    assert_eq!(
        bindings(&set, 0).unwrap().next().unwrap().unwrap_err(),
        ValueError::BindingLimitExceeded { limit: 0 }
    );
    for order in [Enumeration::Stored, Enumeration::Normalized] {
        assert_eq!(
            native.enumerate(&set, order).err(),
            Some(ValueError::SizeOverflow {
                len: u64::from(u32::MAX)
            })
        );
    }
}

#[test]
fn empty_and_normal_intervals_end() {
    let empty = Value::interval(i32::MIN + 1, i32::MIN);
    assert!(bindings(&empty, 0).unwrap().next().is_none());

    let normal = Value::interval(-1, 1);
    let mut elements = bindings(&normal, 3).unwrap();
    for expected in -1..=1 {
        assert_eq!(elements.next().unwrap().unwrap().as_int(), Some(expected));
    }
    assert!(elements.next().is_none());

    let before_max = Value::interval(i32::MAX - 1, i32::MAX - 1);
    let mut elements = bindings(&before_max, 1).unwrap();
    assert_eq!(
        elements.next().unwrap().unwrap().as_int(),
        Some(i32::MAX - 1)
    );
    assert!(elements.next().is_none());
}

#[test]
fn max_ended_interval_wraps_and_hits_the_work_limit() {
    let end = Value::interval(i32::MAX - 1, i32::MAX);
    let mut elements = bindings(&end, 4).unwrap();
    for expected in [i32::MAX - 1, i32::MAX, i32::MIN, i32::MIN + 1] {
        assert_eq!(elements.next().unwrap().unwrap().as_int(), Some(expected));
    }
    assert_eq!(
        elements.next().unwrap().unwrap_err(),
        ValueError::BindingLimitExceeded { limit: 4 }
    );
    assert!(elements.next().is_none());
}

#[test]
fn explicit_bindings_keep_native_normalization() {
    let order = TextOrder::from_interned(["z", "a"]);
    let native = Native::interned(&order);
    let set = Value::set([Value::string("a"), Value::string("z"), Value::string("a")]);
    let mut elements = native.enumerate_bindings(&set, 2).unwrap();
    assert_eq!(elements.next().unwrap().unwrap().as_str(), Some("z"));
    assert_eq!(elements.next().unwrap().unwrap().as_str(), Some("a"));
    assert!(elements.next().is_none());

    let incompatible = Value::set([Value::int(1), Value::bool(true)]);
    assert!(matches!(
        native.enumerate_bindings(&incompatible, 0),
        Err(ValueError::Incompatible { .. })
    ));
}
