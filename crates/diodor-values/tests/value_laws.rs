//! Property-based tests for TLC value algebraic laws:
//! - Hash/Eq congruence across all representations (`IntRange` vs `Set`,
//!   `Tuple` vs 1-indexed `Function`, `Record` vs string-domain `Function`)
//! - Total order reflexivity, antisymmetry, transitivity, and equality
//!   consistency under `Native::utf16()`.

#![cfg(test)]

use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher as _;

use diodor_values::{Native, Value, equal_value, hash_value};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let Ok(upper_u64) = u64::try_from(upper) else {
            return 0;
        };
        usize::try_from(self.next_u64() % upper_u64).unwrap_or(0)
    }

    fn gen_i32_range(&mut self, low: i32, high_inclusive: i32) -> i32 {
        let span = i64::from(high_inclusive) - i64::from(low) + 1;
        let Ok(span_u64) = u64::try_from(span) else {
            return low;
        };
        let offset = i64::try_from(self.next_u64() % span_u64).unwrap_or(0);
        i32::try_from(i64::from(low) + offset).unwrap_or(low)
    }
}

fn value_hash(value: &Value) -> u64 {
    let mut hasher = DefaultHasher::new();
    hash_value(value, &mut hasher);
    hasher.finish()
}

fn random_scalar(rng: &mut SplitMix64) -> Value {
    match rng.gen_range(4) {
        0 => Value::bool(rng.gen_range(2) == 0),
        1 => Value::int(rng.gen_i32_range(-3, 5)),
        2 => {
            const STRINGS: [&str; 6] = ["", "a", "b", "c", "ab", "x"];
            Value::string(STRINGS[rng.gen_range(STRINGS.len())])
        }
        _ => {
            const MODELS: [&str; 4] = ["m1", "m2", "t_a", "t_b"];
            Value::model(MODELS[rng.gen_range(MODELS.len())])
        }
    }
}

fn random_value(rng: &mut SplitMix64, depth: usize) -> Value {
    if depth == 0 {
        return random_scalar(rng);
    }
    match rng.gen_range(7) {
        0..=2 => random_scalar(rng),
        3 => {
            let low = rng.gen_i32_range(-2, 3);
            let high = rng.gen_i32_range(-2, 4);
            Value::interval(low, high)
        }
        4 => {
            let len = rng.gen_range(5);
            let elems: Vec<_> = (0..len).map(|_| random_value(rng, depth - 1)).collect();
            Value::set(elems)
        }
        5 => {
            let len = rng.gen_range(4);
            let elems: Vec<_> = (0..len).map(|_| random_value(rng, depth - 1)).collect();
            Value::tuple(elems).expect("small tuple")
        }
        _ => {
            const FIELDS: [&str; 4] = ["a", "b", "c", "d"];
            let len = rng.gen_range(4);
            let mut entries = Vec::with_capacity(len);
            for field in &FIELDS[..len] {
                entries.push((*field, random_value(rng, depth - 1)));
            }
            Value::record(entries).expect("distinct record fields")
        }
    }
}

fn pbt_cases() -> usize {
    std::env::var("PBT_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500)
}

#[test]
fn extensional_representations_have_identical_hashes_and_equality() {
    let cases = pbt_cases();
    let mut rng = SplitMix64::new(0xdead_beef_2026_1125);
    let native = Native::utf16();

    for case in 0..cases {
        // 1. IntRange vs explicit Set (including empty intervals where low > high)
        let low = rng.gen_i32_range(-4, 5);
        let high = rng.gen_i32_range(-4, 5);
        let range = Value::interval(low, high);
        let explicit = Value::set((low..=high).map(Value::int));
        assert!(
            equal_value(&range, &explicit),
            "case {case}: interval {low}..{high}"
        );
        assert_eq!(
            value_hash(&range),
            value_hash(&explicit),
            "case {case}: hash mismatch for interval {low}..{high}"
        );
        assert_eq!(
            native.compare(&range, &explicit),
            Ok(Ordering::Equal),
            "case {case}: native.compare mismatch for interval {low}..{high}"
        );

        // 2. Tuple vs 1..n Function
        let len = rng.gen_range(5);
        let elems: Vec<_> = (0..len).map(|_| random_value(&mut rng, 1)).collect();
        let tuple = Value::tuple(elems.clone()).expect("small tuple");
        let func = Value::function(
            elems
                .into_iter()
                .enumerate()
                .map(|(i, v)| (Value::int(i32::try_from(i + 1).expect("small")), v)),
        )
        .expect("distinct integer keys");
        assert!(
            equal_value(&tuple, &func),
            "case {case}: tuple vs function len={len}"
        );
        assert_eq!(
            value_hash(&tuple),
            value_hash(&func),
            "case {case}: tuple vs function hash mismatch"
        );
        if let Ok(ord) = native.compare(&tuple, &func) {
            assert_eq!(
                ord,
                Ordering::Equal,
                "case {case}: tuple vs function native.compare mismatch"
            );
        }

        // 3. Record vs string-domain Function (in shuffled key order)
        let mut fields = vec!["a", "b", "c", "d"];
        let rec_len = rng.gen_range(fields.len() + 1);
        fields.truncate(rec_len);
        let pairs: Vec<_> = fields
            .iter()
            .map(|&f| (f, random_value(&mut rng, 1)))
            .collect();
        let record = Value::record(pairs.clone()).expect("distinct record keys");
        let mut reversed_pairs = pairs;
        reversed_pairs.reverse();
        let rec_func = Value::function(
            reversed_pairs
                .into_iter()
                .map(|(k, v)| (Value::string(k), v)),
        )
        .expect("distinct string keys");
        assert!(
            equal_value(&record, &rec_func),
            "case {case}: record vs function"
        );
        assert_eq!(
            value_hash(&record),
            value_hash(&rec_func),
            "case {case}: record vs function hash mismatch"
        );
        if let Ok(ord) = native.compare(&record, &rec_func) {
            assert_eq!(
                ord,
                Ordering::Equal,
                "case {case}: record vs function native.compare mismatch"
            );
        }
    }
}

#[test]
fn random_values_obey_hash_congruence_and_order_laws() {
    let cases = pbt_cases();
    let mut rng = SplitMix64::new(0x1234_5678_9abc_def0);
    let native = Native::utf16();

    let values: Vec<Value> = (0..cases.min(120))
        .map(|_| random_value(&mut rng, 2))
        .collect();

    for a in &values {
        assert!(equal_value(a, a));
        if let Ok(ord) = native.compare(a, a) {
            assert_eq!(ord, Ordering::Equal, "reflexivity failed for {a:?}");
        }
    }

    for (i, a) in values.iter().enumerate() {
        for (j, b) in values.iter().enumerate() {
            let eq = equal_value(a, b);
            if eq {
                assert_eq!(
                    value_hash(a),
                    value_hash(b),
                    "hash/eq congruence failed for values[{i}] and values[{j}]: {a:?} vs {b:?}"
                );
            }
            if let (Ok(ab), Ok(ba)) = (native.compare(a, b), native.compare(b, a)) {
                assert_eq!(ab, ba.reverse(), "antisymmetry failed for {a:?} vs {b:?}");
                assert_eq!(
                    ab == Ordering::Equal,
                    eq,
                    "compare/eq mismatch for {a:?} vs {b:?}"
                );
            }
        }
    }

    // Spot-check transitivity on random triples.
    for _ in 0..cases * 4 {
        let a = &values[rng.gen_range(values.len())];
        let b = &values[rng.gen_range(values.len())];
        let c = &values[rng.gen_range(values.len())];
        if let (Ok(ab), Ok(bc)) = (native.compare(a, b), native.compare(b, c))
            && ab != Ordering::Greater
            && bc != Ordering::Greater
            && let Ok(ac) = native.compare(a, c)
        {
            assert_ne!(
                ac,
                Ordering::Greater,
                "transitivity failed: {a:?} <= {b:?} <= {c:?} but a > c"
            );
        }
    }
}
