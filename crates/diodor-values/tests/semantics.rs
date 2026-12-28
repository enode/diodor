//! Exact value identity and native TLC operations.

#![cfg(test)]

use std::cmp::Ordering::{Equal, Greater, Less};
use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use diodor_values::{
    ArithmeticError, ArithmeticOp, Comparison, Enumeration, Kind, LiteralError, ModelType, Native,
    TextOrder, Value, ValueError, arithmetic, negate, parse_integer_literal,
};

const fn int(value: i32) -> Value {
    Value::int(value)
}

fn tuple<const N: usize>(values: [Value; N]) -> Value {
    Value::tuple(values).unwrap()
}

fn function<const N: usize>(entries: [(Value, Value); N]) -> Value {
    Value::function(entries).unwrap()
}

#[test]
fn measured_native_equality_is_separate_from_extensional_identity() {
    let native = Native::utf16();
    let yes = Value::bool(true);
    let one = int(1);
    assert_ne!(yes.key(), one.key());
    assert_eq!(
        native.eq(&yes, &one),
        Err(ValueError::Incompatible {
            operation: Comparison::Equality,
            left: Kind::Bool,
            right: Kind::Int,
        })
    );
    let record = Value::record([("a", int(7)), ("b", int(8))]).unwrap();
    let string_fcn = function([(Value::string("b"), int(8)), (Value::string("a"), int(7))]);
    let seq = tuple([int(7), int(8)]);
    let int_fcn = function([(int(2), int(8)), (int(1), int(7))]);
    assert_eq!(
        native.eq(&record, &seq),
        Err(ValueError::IntervalKey {
            operation: Comparison::Equality,
            actual: Kind::String,
        })
    );
    assert_eq!(
        native.eq(&seq, &record),
        Err(ValueError::IntervalKey {
            operation: Comparison::Equality,
            actual: Kind::String,
        })
    );
    for (a, b) in [(&record, &string_fcn), (&seq, &int_fcn)] {
        assert_eq!(native.eq(a, b), Ok(true));
        assert_eq!(native.eq(b, a), Ok(true));
        assert_eq!(native.compare(a, b), Ok(Equal));
        assert_eq!(a.key(), b.key());
        assert_ne!(a.kind(), b.kind());
    }
    assert_eq!(native.eq(&seq, &function([(int(2), int(7))])), Ok(false));
    assert_eq!(
        native.compare(&yes, &one),
        Err(ValueError::Incompatible {
            operation: Comparison::Ordering,
            left: Kind::Bool,
            right: Kind::Int,
        })
    );
}

#[test]
fn recursive_keys_survive_forced_hash_collisions() {
    #[derive(Default)]
    struct Collision;
    impl Hasher for Collision {
        fn finish(&self) -> u64 {
            0
        }
        fn write(&mut self, _: &[u8]) {}
    }
    let seq = tuple([int(7), int(9)]);
    let seq_fcn = function([(int(2), int(9)), (int(1), int(7))]);
    let a = Value::record([("r", Value::set([seq, seq_fcn.clone()]))]).unwrap();
    let b = function([(Value::string("r"), Value::set([seq_fcn]))]);
    let c = function([(Value::string("r"), Value::set([tuple([int(7), int(8)])]))]);
    let a = function([(a, int(1))]);
    let b = function([(b, int(1))]);
    let c = function([(c, int(1))]);
    let native = Native::utf16();
    assert_eq!(native.eq(&a, &b), Ok(true));
    assert_eq!(native.eq(&a, &c), Ok(false));
    let mut visited = HashMap::<_, _, BuildHasherDefault<Collision>>::default();
    visited.insert(a.key(), 1);
    visited.insert(c.key(), 2);
    assert_eq!(visited.get(&b.key()), Some(&1));
    assert_eq!(visited.get(&c.key()), Some(&2));
    assert_eq!(visited.len(), 2);
    let ordinary = HashMap::from([(a.key(), 1), (c.key(), 2)]);
    assert_eq!(ordinary.get(&b.key()), Some(&1));
    assert_eq!(BTreeSet::from([a.key(), b.key(), c.key()]).len(), 2);
}

#[test]
fn empty_domains_share_keys_and_keep_native_forms() {
    let native = Native::utf16();
    let seq = tuple([]);
    let record = Value::record(std::iter::empty::<(&str, Value)>()).unwrap();
    let empty = function([]);
    let range_fcn = Value::interval_function(2, 1, []).unwrap();
    for value in [&record, &empty, &range_fcn] {
        assert_eq!(seq.key(), value.key());
        assert_eq!(native.eq(&seq, value), Ok(true));
        assert_eq!(native.domain(value).unwrap().key(), Value::set([]).key());
    }
    assert_eq!(native.eq(&record, &range_fcn), Ok(true));
    assert_eq!(native.eq(&range_fcn, &record), Ok(true));
    assert_eq!(native.compare(&seq, &range_fcn), Ok(Equal));
    assert_eq!(native.compare(&range_fcn, &seq), Ok(Equal));
    assert_eq!(native.format(&seq).unwrap(), "<<>>");
    assert_eq!(native.format(&empty).unwrap(), "<< >>");
    assert_eq!(native.format(&native.domain(&seq).unwrap()).unwrap(), "{}");
    assert_ne!(seq.key(), Value::string("").key());
}

#[test]
fn native_set_operations_preserve_normalization_and_error_timing() {
    let native = Native::utf16();
    let list = Value::set([int(3), int(2), int(1), int(2)]);
    let keys = |order| {
        native
            .enumerate(&list, order)
            .unwrap()
            .map(|v| v.as_int().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(Enumeration::Stored), [3, 2, 1, 2]);
    assert_eq!(keys(Enumeration::Normalized), [1, 2, 3]);
    assert_eq!(keys(Enumeration::Bindings), [1, 2, 3]);
    assert_eq!(list.key(), Value::interval(1, 3).key());
    assert_eq!(native.eq(&list, &Value::interval(1, 3)), Ok(true));
    assert_eq!(native.format(&list).unwrap(), "{1, 2, 3}");

    let yes = Value::bool(true);
    let hit_first = Value::set([int(1), yes.clone()]);
    let fail_first = Value::set([yes, int(1)]);
    assert_eq!(hit_first.key(), fail_first.key());
    assert_eq!(native.contains(&hit_first, &int(1)), Ok(true));
    assert!(matches!(
        native.contains(&fail_first, &int(1)),
        Err(ValueError::Incompatible {
            operation: Comparison::Equality,
            left: Kind::Bool,
            right: Kind::Int,
        })
    ));
    assert!(matches!(
        native.enumerate(&hit_first, Enumeration::Normalized),
        Err(ValueError::Incompatible {
            operation: Comparison::Ordering,
            ..
        })
    ));
    assert!(matches!(
        native.format(&hit_first),
        Err(ValueError::Incompatible { .. })
    ));
}

#[test]
fn native_order_can_use_tlc_tokens_or_utf16() {
    let supplementary = Value::string("\u{10000}");
    let bmp = Value::string("\u{e000}");
    let native = Native::utf16();
    assert_eq!(native.compare(&supplementary, &bmp), Ok(Less));
    assert_eq!(supplementary.key().cmp(&bmp.key()), Greater);
    let set = Value::set([bmp.clone(), supplementary.clone()]);
    assert_eq!(
        native.format(&set).unwrap(),
        "{\"\u{10000}\", \"\u{e000}\"}"
    );

    let z = Value::string("z1");
    let a = Value::string("a1");
    let set = Value::set([a.clone(), z]);
    let tokens = TextOrder::from_interned(["z1", "a1", "\u{e000}", "\u{10000}"]);
    let pinned = Native::interned(&tokens);
    assert_eq!(pinned.compare(&supplementary, &bmp), Ok(Greater));
    assert_eq!(pinned.format(&set).unwrap(), "{\"z1\", \"a1\"}");
    assert_eq!(
        pinned.compare(&a, &Value::string("missing")),
        Err(ValueError::MissingTextOrder)
    );
}

#[test]
fn typed_model_values_compare_only_with_their_own_type() {
    let plain = Value::model("plain");
    let a = Value::model("a_alpha");
    let b = Value::model("b_beta");
    assert_eq!(a.model_type(), Some(ModelType::Typed('a')));
    assert_eq!(Value::model("a_").model_type(), Some(ModelType::Untyped));
    assert_eq!(Value::model("🐈_x").model_type(), Some(ModelType::Untyped));
    let tokens = TextOrder::from_interned(["a_zeta", "a_alpha", "plain", "b_beta"]);
    let native = Native::interned(&tokens);
    assert_eq!(native.eq(&a, &plain), Ok(false));
    assert_eq!(native.eq(&plain, &int(1)), Ok(false));
    assert!(matches!(
        native.eq(&a, &b),
        Err(ValueError::ModelTypeMismatch { .. })
    ));
    assert!(matches!(
        native.eq(&int(1), &a),
        Err(ValueError::TypedModelWithConcrete { .. })
    ));
    assert!(matches!(
        native.compare(&b, &a),
        Err(ValueError::ModelTypeMismatch { .. })
    ));
    assert!(matches!(
        native.compare(&a, &int(1)),
        Err(ValueError::TypedModelWithConcrete { .. })
    ));
    assert_eq!(native.compare(&plain, &a), Ok(Greater));
    assert_eq!(native.compare(&plain, &int(1)), Ok(Less));
    let models = Value::set([plain, a.clone(), Value::model("a_zeta")]);
    assert_eq!(native.format(&models).unwrap(), "{a_zeta, a_alpha, plain}");
    native.format(&Value::set([b, a.clone()])).unwrap_err();
    let concrete = Value::set([int(1)]);
    assert!(matches!(
        native.contains(&concrete, &a),
        Err(ValueError::TypedModelWithConcrete { .. })
    ));
    native.contains_normalized(&concrete, &a).unwrap_err();
    assert_eq!(native.contains(&Value::set([]), &a), Ok(false));
}

#[test]
fn function_application_and_fields_preserve_form_and_errors() {
    let native = Native::utf16();
    let seq = tuple([int(11), int(22)]);
    let record = Value::record([("b", int(22)), ("a", int(11))]).unwrap();
    let string_fcn = function([(Value::string("a"), int(11)), (Value::string("b"), int(22))]);
    let int_fcn = Value::interval_function(1, 2, [int(11), int(22)]).unwrap();
    assert_eq!(int_fcn.key(), seq.key());
    assert_eq!(native.apply(&seq, &int(2)).unwrap().as_int(), Some(22));
    assert_eq!(native.apply(&int_fcn, &int(1)).unwrap().as_int(), Some(11));
    assert_eq!(native.field(&record, "a").unwrap().as_int(), Some(11));
    assert_eq!(native.field(&string_fcn, "a").unwrap().as_int(), Some(11));
    assert!(matches!(
        native.field(&record, "c"),
        Err(ValueError::MissingField { .. })
    ));
    assert!(matches!(
        native.field(&string_fcn, "c"),
        Err(ValueError::OutsideDomain { .. })
    ));
    assert_eq!(
        native.apply(&record, &Value::string("c")).unwrap_err(),
        ValueError::MissingField { field: "c".into() }
    );
    assert_eq!(
        native.apply(&record, &int(1)).unwrap_err(),
        ValueError::WrongIndexKind {
            target: Kind::Record,
            expected: Kind::String,
            actual: Kind::Int,
        }
    );
    assert!(matches!(
        native.apply(&seq, &int(0)),
        Err(ValueError::OutsideDomain { .. })
    ));
    assert!(matches!(
        native.apply(&seq, &Value::string("1")),
        Err(ValueError::WrongIndexKind { .. })
    ));
    assert!(matches!(
        native.apply(&int_fcn, &Value::string("1")),
        Err(ValueError::WrongIndexKind { .. })
    ));
    assert!(matches!(
        native.apply(&function([(int(1), int(11))]), &Value::string("1")),
        Err(ValueError::Incompatible { .. })
    ));
    assert!(matches!(
        native.apply(&Value::bool(false), &int(1)),
        Err(ValueError::NotAFunction { .. })
    ));
    assert_eq!(
        native.format(&native.domain(&seq).unwrap()).unwrap(),
        "1..2"
    );
    assert_eq!(native.domain(&seq).unwrap().interval_bounds(), Some((1, 2)));
    let entries = seq
        .entries()
        .unwrap()
        .map(|(k, v)| (k.as_int(), v.as_int()))
        .collect::<Vec<_>>();
    assert_eq!(entries, [(Some(1), Some(11)), (Some(2), Some(22))]);
    assert!(matches!(
        Value::function([(seq, int(1)), (int_fcn, int(2))]),
        Err(ValueError::DuplicateDomainKey { .. })
    ));
}

#[test]
fn formats_small_values_with_native_spelling() {
    let native = Native::utf16();
    let function = function([
        (int(2), Value::bool(true)),
        (int(4), Value::string("\"\\\t\n\u{c}\r")),
    ]);
    assert_eq!(
        native.format(&function).unwrap(),
        r#"(2 :> TRUE @@ 4 :> "\"\\\t\n\f\r")"#
    );
    let record = Value::record([("b", int(2)), ("a", int(1))]).unwrap();
    assert_eq!(native.format(&record).unwrap(), "[a |-> 1, b |-> 2]");
    let field =
        Value::function([(Value::string("with-space here"), Value::model("plain"))]).unwrap();
    assert_eq!(
        native.format(&field).unwrap(),
        "(\"with-space here\" :> plain)"
    );
}

#[test]
fn checked_arithmetic_and_literal_errors_match_native_distinctions() {
    use ArithmeticOp::{Add, Div, Mod, Mul, Pow, Sub};
    assert_eq!(
        arithmetic(Add, i32::MAX, 1),
        Err(ArithmeticError::Overflow { op: Add })
    );
    assert_eq!(arithmetic(Sub, -i32::MAX, 1), Ok(i32::MIN));
    assert_eq!(
        arithmetic(Mul, i32::MIN, -1),
        Err(ArithmeticError::Overflow { op: Mul })
    );
    assert_eq!(negate(i32::MIN), Err(ArithmeticError::NegationOverflow));
    assert_eq!(arithmetic(Div, -7, 2), Ok(-4));
    assert_eq!(arithmetic(Div, 7, -2), Ok(-4));
    assert_eq!(arithmetic(Div, -7, -2), Ok(3));
    assert_eq!(
        arithmetic(Div, i32::MIN, -1),
        Err(ArithmeticError::Overflow { op: Div })
    );
    assert_eq!(arithmetic(Div, 7, 0), Err(ArithmeticError::DivisionByZero));
    assert_eq!(arithmetic(Mod, -7, 2), Ok(1));
    assert_eq!(arithmetic(Mod, i32::MIN, i32::MAX), Ok(i32::MAX - 1));
    assert_eq!(
        arithmetic(Mod, 7, -2),
        Err(ArithmeticError::NonPositiveModulus { modulus: -2 })
    );
    assert_eq!(
        arithmetic(Mod, 7, 0),
        Err(ArithmeticError::NonPositiveModulus { modulus: 0 })
    );
    assert_eq!(
        arithmetic(Pow, 2, -1),
        Err(ArithmeticError::NegativeExponent { exponent: -1 })
    );
    assert_eq!(arithmetic(Pow, 0, 0), Err(ArithmeticError::ZeroToZero));
    assert_eq!(arithmetic(Pow, -2, 31), Ok(i32::MIN));
    assert_eq!(
        arithmetic(Pow, 2, 31),
        Err(ArithmeticError::Overflow { op: Pow })
    );
    assert_eq!(parse_integer_literal("2147483647"), Ok(i32::MAX));
    assert_eq!(
        parse_integer_literal("2147483648"),
        Err(LiteralError::OutOfRange { radix: 10 })
    );
    assert_eq!(
        parse_integer_literal("-2147483648"),
        Err(LiteralError::InvalidDigits { radix: 10 })
    );
    assert_eq!(
        parse_integer_literal("00000000000000000000000000000000007"),
        Ok(7)
    );
    assert_eq!(parse_integer_literal(r"\H7FFFFFFF"), Ok(i32::MAX));
    assert_eq!(
        parse_integer_literal(r"\h80000000"),
        Err(LiteralError::OutOfRange { radix: 16 })
    );
    assert_eq!(parse_integer_literal(r"\o17"), Ok(15));
    assert_eq!(parse_integer_literal(r"\B10"), Ok(2));
    assert_eq!(
        parse_integer_literal(r"\b102"),
        Err(LiteralError::InvalidDigits { radix: 2 })
    );
}

#[test]
fn intervals_keep_exact_identity_across_native_size_errors() {
    let native = Native::utf16();
    let huge = Value::interval(i32::MIN, i32::MAX);
    let err = || ValueError::SizeOverflow { len: 1_u64 << 32 };
    assert_eq!(HashMap::from([(huge.key(), 1)]).get(&huge.key()), Some(&1));
    assert_eq!(native.contains(&huge, &int(i32::MIN)), Ok(true));
    assert_eq!(native.contains(&huge, &int(i32::MAX)), Ok(true));
    assert_eq!(native.eq(&huge, &Value::model("plain")), Err(err()));
    assert_eq!(native.eq(&Value::model("plain"), &huge), Ok(false));
    assert_eq!(native.eq(&huge, &Value::bool(true)), Err(err()));
    assert_eq!(
        native.enumerate(&huge, Enumeration::Normalized).err(),
        Some(err())
    );
    let last = Value::interval(i32::MAX, i32::MAX);
    assert_eq!(
        native.enumerate(&last, Enumeration::Bindings).err(),
        Some(ValueError::UnsupportedIntervalEnumeration)
    );
    let mut choose = native.enumerate(&last, Enumeration::Normalized).unwrap();
    assert_eq!(choose.next().unwrap().as_int(), Some(i32::MAX));
    assert!(choose.next().is_none());
    assert_eq!(
        native.contains(&Value::interval(2, 1), &Value::bool(true)),
        Ok(false)
    );
    assert!(matches!(
        native.contains(&last, &Value::model("a_alpha")),
        Err(ValueError::IntervalMemberKind { .. })
    ));
}

#[test]
fn domain_and_comparison_are_ordered_in_the_callers_context() {
    let a = Value::string("a");
    let z = Value::string("z");
    let map = function([(a.clone(), int(1)), (z.clone(), int(2))]);
    let domain = Native::utf16().domain(&map).unwrap();
    let tokens = TextOrder::from_interned(["z", "a"]);
    let native = Native::interned(&tokens);
    assert_eq!(native.contains(&domain, &a), Ok(true));
    assert_eq!(native.contains(&domain, &z), Ok(true));
    assert_eq!(native.format(&domain).unwrap(), "{\"z\", \"a\"}");
}

#[test]
fn strings_and_tuples_do_not_compare() {
    let native = Native::utf16();
    let seq = tuple([Value::string("a"), Value::string("b")]);
    let text = Value::string("ab");
    for (left, right) in [(&seq, &text), (&text, &seq)] {
        for (operation, result) in [
            (Comparison::Equality, native.eq(left, right).map(|_| ())),
            (
                Comparison::Ordering,
                native.compare(left, right).map(|_| ()),
            ),
        ] {
            assert_eq!(
                result,
                Err(ValueError::Incompatible {
                    operation,
                    left: left.kind(),
                    right: right.kind(),
                })
            );
        }
    }
}

#[test]
fn records_compare_as_functions_with_domains_before_values() {
    let native = Native::utf16();
    let record = |fields: [(&str, Value); 2]| Value::record(fields).unwrap();
    // The names differ, so the incomparable values of `a` are never reached.
    let left = record([("a", int(0)), ("c", int(0))]);
    let right = record([("a", Value::string("x")), ("b", int(0))]);
    assert_eq!(native.compare(&left, &right), Ok(Greater));
    assert_eq!(native.eq(&left, &right), Ok(false));
    // The later name decides before the values of `a` do.
    let larger = record([("a", int(2)), ("c", int(0))]);
    let smaller = record([("a", int(1)), ("d", int(0))]);
    assert_eq!(native.compare(&larger, &smaller), Ok(Less));

    let one = tuple([int(1)]);
    let two = tuple([int(1), int(2)]);
    let single = Value::record([("k", int(0))]).unwrap();
    assert_eq!(native.eq(&single, &two), Ok(false));
    assert_eq!(native.compare(&single, &two), Ok(Less));
    native.eq(&single, &one).unwrap_err();
}

#[test]
fn finite_map_error_paths_do_not_fall_back_to_key_equality() {
    let native = Native::utf16();
    let a = Value::model("a_key");
    let b = Value::model("b_key");
    let typed = function([(a.clone(), int(7))]);
    assert_eq!(
        native.select(&typed, &a).unwrap().and_then(Value::as_int),
        Some(7)
    );
    assert!(matches!(
        native.apply(&typed, &b),
        Err(ValueError::ModelTypeMismatch { .. })
    ));
    assert!(matches!(
        native.apply(&typed, &int(1)),
        Err(ValueError::TypedModelWithConcrete { .. })
    ));
    assert!(matches!(
        native.apply(&typed, &Value::model("plain")),
        Err(ValueError::OutsideDomain { .. })
    ));
    let duplicate = Value::record([("a", int(1)), ("a", int(2))]);
    assert!(matches!(
        duplicate,
        Err(ValueError::DuplicateDomainKey { kind: Kind::Record })
    ));
    let general = function([(Value::string("é"), int(1))]);
    assert_eq!(
        native.format(&general),
        Err(ValueError::UnsupportedFunctionFieldName)
    );
}

#[test]
fn uniform_tuple_and_record_set_membership_preserves_tlc_semantics() {
    let native = Native::utf16();
    let genesis = tuple([]);
    let v11 = tuple([Value::model("n1"), int(1)]);
    let v21 = tuple([Value::model("n2"), int(1)]);
    let v31 = tuple([Value::model("n3"), int(1)]);
    let v12 = tuple([Value::model("n1"), int(2)]);
    let vs = Value::set([
        genesis.clone(),
        v11.clone(),
        v21.clone(),
        v31.clone(),
        v12.clone(),
    ]);
    let es = Value::set([
        tuple([v11.clone(), genesis.clone()]),
        tuple([v21.clone(), genesis.clone()]),
        tuple([v31, genesis.clone()]),
        tuple([v12.clone(), v11.clone()]),
    ]);

    // Exercise both cache-miss classification and cache-hit fast path.
    for _ in 0..2 {
        assert!(native.contains(&vs, &genesis).unwrap());
        assert!(native.contains(&vs, &v12).unwrap());
        assert!(
            !native
                .contains(&vs, &tuple([Value::model("n2"), int(2)]))
                .unwrap()
        );
        // A string does not compare with a tuple, not even when both are empty.
        native.contains(&vs, &Value::string("")).unwrap_err();
        // Incompatible field type must still error.
        assert!(matches!(
            native.contains(&vs, &tuple([Value::model("n1"), Value::string("bad")])),
            Err(ValueError::Incompatible { .. })
        ));
        assert!(
            native
                .contains(&es, &tuple([v11.clone(), genesis.clone()]))
                .unwrap()
        );
        assert!(
            native
                .contains(&es, &tuple([v12.clone(), v11.clone()]))
                .unwrap()
        );
        assert!(
            !native
                .contains(&es, &tuple([v12.clone(), v21.clone()]))
                .unwrap()
        );
    }
}

#[test]
fn uniform_record_set_membership_and_norm_cache_preserve_tlc_semantics() {
    let native = Native::utf16();
    // Multi-schema record set (like FastPaxos P2a + P2b messages).
    let p2a = |b, v| {
        Value::record([
            ("type", Value::string("P2a")),
            ("ballot", int(b)),
            ("value", Value::model(v)),
        ])
        .unwrap()
    };
    let p2b = |b, a, v| {
        Value::record([
            ("type", Value::string("P2b")),
            ("ballot", int(b)),
            ("acceptor", Value::model(a)),
            ("value", Value::model(v)),
        ])
        .unwrap()
    };
    let messages = Value::set([
        p2a(1, "any"),
        p2a(2, "v1"),
        p2b(1, "r1", "v1"),
        p2b(1, "r2", "v2"),
        p2b(2, "r3", "v1"),
    ]);
    for _ in 0..2 {
        assert!(native.contains(&messages, &p2a(2, "v1")).unwrap());
        assert!(native.contains(&messages, &p2b(1, "r2", "v2")).unwrap());
        assert!(!native.contains(&messages, &p2b(1, "r2", "v3")).unwrap());
        // Different record schema is a valid O(1) miss.
        let other_rec = Value::record([("x", int(1))]).unwrap();
        assert!(!native.contains(&messages, &other_rec).unwrap());
        // Function with string keys equals record in TLC.
        let fn_probe = function([
            (Value::string("type"), Value::string("P2a")),
            (Value::string("ballot"), int(2)),
            (Value::string("value"), Value::model("v1")),
        ]);
        assert!(native.contains(&messages, &fn_probe).unwrap());
        // Incompatible field value on matching schema must still error.
        let bad_p2a = Value::record([
            ("type", Value::string("P2a")),
            ("ballot", Value::bool(true)),
            ("value", Value::model("v1")),
        ])
        .unwrap();
        assert!(matches!(
            native.contains(&messages, &bad_p2a),
            Err(ValueError::Incompatible { .. })
        ));
    }

    // Cached normalized order preserves exact enumeration and containment.
    let norm_a: Vec<_> = native
        .enumerate(&messages, Enumeration::Normalized)
        .unwrap()
        .collect();
    let norm_b: Vec<_> = native
        .enumerate(&messages, Enumeration::Normalized)
        .unwrap()
        .collect();
    assert_eq!(norm_a.len(), norm_b.len());
    for (x, y) in norm_a.iter().zip(norm_b.iter()) {
        assert!(native.eq(x, y).unwrap());
    }
}
