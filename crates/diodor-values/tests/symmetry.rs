//! TLC symmetry group construction and permutation behavior.

#![cfg(test)]

use diodor_values::{Native, SymmetryError, SymmetryGroup, TextOrder, Value};

fn cycle(source: &[&str], target: &[&str]) -> Value {
    Value::function(
        source
            .iter()
            .zip(target)
            .map(|(&a, &b)| (Value::model(a), Value::model(b))),
    )
    .unwrap()
}

#[test]
fn symmetry_maps_inside_compound_function_keys_alongside_their_values() {
    let order = TextOrder::from_interned(["b", "a", "fixed"]);
    let native = Native::interned(&order);
    let group =
        SymmetryGroup::from_value(&Value::set([cycle(&["a", "b"], &["b", "a"])]), native).unwrap();
    let swap = group.permutations().nth(1).unwrap();
    let key =
        |name| Value::tuple([Value::set([Value::model(name), Value::model("fixed")])]).unwrap();
    let value =
        Value::function([(key("a"), Value::model("b")), (key("b"), Value::int(5))]).unwrap();
    let image = swap.apply(&value, native).unwrap();
    assert_eq!(
        native.apply(&image, &key("b")).unwrap().model_name(),
        Some("a")
    );
    assert_eq!(native.apply(&image, &key("a")).unwrap().as_int(), Some(5));
    assert_eq!(
        native.format(&image).unwrap(),
        "(<<{b, fixed}>> :> a @@ <<{a, fixed}>> :> 5)"
    );
    assert_eq!(swap.apply(&image, native).unwrap().key(), value.key());
}

#[test]
fn generator_deduplication_keeps_native_order() {
    let order = TextOrder::from_interned(["d", "c", "b", "a"]);
    let native = Native::interned(&order);
    let generators = Value::set([
        cycle(&["a", "b"], &["b", "a"]),
        cycle(&["c", "d"], &["d", "c"]),
        cycle(&["b", "a"], &["a", "b"]),
    ]);
    let group = SymmetryGroup::from_value(&generators, native).unwrap();
    assert_eq!(group.order(), 4);
    let images: Vec<_> = group
        .permutations()
        .map(|permutation| (permutation.image_name("a"), permutation.image_name("c")))
        .collect();
    assert_eq!(images, [("a", "c"), ("a", "d"), ("b", "c"), ("b", "d")]);
}

#[test]
fn concrete_interval_storage_errors_only_if_a_nonidentity_image_reaches_it() {
    let native = Native::utf16();
    let group =
        SymmetryGroup::from_value(&Value::set([cycle(&["a", "b"], &["b", "a"])]), native).unwrap();
    let a = Value::model("a");
    let b = Value::model("b");
    let interval = Value::interval_function(1, 1, [a.clone()]).unwrap();
    assert_eq!(
        group
            .permutations()
            .next()
            .unwrap()
            .apply(&interval, native)
            .unwrap()
            .key(),
        interval.key()
    );
    assert!(
        group
            .representative(native, &[&a, &interval])
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        group.representative(native, &[&b, &interval]),
        Err(SymmetryError::IntervalFunction)
    ));

    let explicit = Value::function([(Value::int(1), a)]).unwrap();
    let representative = group
        .representative(native, &[&b, &explicit])
        .unwrap()
        .unwrap();
    assert_eq!(
        native
            .apply(&representative[1], &Value::int(1))
            .unwrap()
            .model_name(),
        Some("b")
    );
}

#[test]
fn malformed_generators_and_unrepresentable_images_fail_explicitly() {
    let native = Native::utf16();
    let nonbijective = Value::set([cycle(&["a", "b"], &["a", "a"])]);
    assert!(matches!(
        SymmetryGroup::from_value(&nonbijective, native),
        Err(SymmetryError::NotBijective)
    ));
    let concrete = Value::set([Value::function([(Value::int(0), Value::int(0))]).unwrap()]);
    assert!(matches!(
        SymmetryGroup::from_value(&concrete, native),
        Err(SymmetryError::ExpectedModelValues)
    ));
    let models = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
    let generators = Value::set(
        models
            .windows(2)
            .map(|pair| cycle(pair, &[pair[1], pair[0]])),
    );
    assert!(matches!(
        SymmetryGroup::from_value(&generators, native),
        Err(SymmetryError::WorkLimit)
    ));

    let pair = Value::set([cycle(&["a", "b"], &["b", "a"])]);
    let group = SymmetryGroup::from_value(&pair, native).unwrap();
    let nested = (0..129).fold(Value::model("b"), |value, _| Value::tuple([value]).unwrap());
    assert!(matches!(
        group.representative(native, &[&nested]),
        Err(SymmetryError::NestingLimit)
    ));
    let mixed = Value::set([Value::int(1), Value::bool(true)]);
    assert!(matches!(
        group.representative(native, &[&mixed]),
        Err(SymmetryError::Value(_))
    ));
}

#[test]
fn canonical_representative_is_orbit_invariant_for_144_element_product_group() {
    let order = TextOrder::from_interned([
        "r1", "r2", "r3", "r4", "v1", "v2", "v3", "none", "any", "P2a", "P2b", "type", "ballot",
        "acceptor", "value",
    ]);
    let native = Native::interned(&order);
    let generators = Value::set([
        cycle(&["r1", "r2"], &["r2", "r1"]),
        cycle(&["r1", "r2", "r3", "r4"], &["r2", "r3", "r4", "r1"]),
        cycle(&["v1", "v2"], &["v2", "v1"]),
        cycle(&["v1", "v2", "v3"], &["v2", "v3", "v1"]),
    ]);
    let group = SymmetryGroup::from_value(&generators, native).unwrap();
    assert_eq!(group.order(), 144);

    let r = |n| Value::model(n);
    let msg = |b, a, v| {
        Value::record([
            ("type", Value::string("P2b")),
            ("ballot", Value::int(b)),
            ("acceptor", r(a)),
            ("value", r(v)),
        ])
        .unwrap()
    };
    let max_ballot = Value::function([
        (r("r1"), Value::int(2)),
        (r("r2"), Value::int(1)),
        (r("r3"), Value::int(2)),
        (r("r4"), Value::int(0)),
    ])
    .unwrap();
    let max_value = Value::function([
        (r("r1"), r("v3")),
        (r("r2"), r("v1")),
        (r("r3"), r("v3")),
        (r("r4"), r("none")),
    ])
    .unwrap();
    // Large set (> 16 elements) plus small set (<= 16 elements) and partial function.
    let mut big_messages = Vec::new();
    for b in 0..3 {
        for rep in ["r1", "r2", "r3", "r4"] {
            for val in ["v1", "v2"] {
                big_messages.push(msg(b, rep, val));
            }
        }
    }
    big_messages.push(msg(3, "r2", "v3"));
    let big_set = Value::set(big_messages);
    let small_set = Value::set([r("v3"), r("v1")]);
    let partial_fn = Value::function([(r("r3"), r("v2")), (r("r1"), r("v3"))]).unwrap();
    let states: Vec<Vec<Value>> = vec![
        vec![big_set, max_ballot, max_value, small_set, r("v2")],
        vec![
            partial_fn,
            Value::set([msg(1, "r4", "v2"), msg(2, "r1", "v3"), msg(1, "r2", "v1")]),
            Value::function([
                (r("r1"), Value::int(1)),
                (r("r2"), Value::int(1)),
                (r("r3"), Value::int(1)),
                (r("r4"), Value::int(1)),
            ])
            .unwrap(),
            Value::tuple([r("r3"), r("v2"), Value::int(7)]).unwrap(),
        ],
    ];

    for state in &states {
        let refs: Vec<&Value> = state.iter().collect();
        let canon = group
            .representative(native, &refs)
            .unwrap()
            .unwrap_or_else(|| state.clone());
        let canon_keys: Vec<_> = canon.iter().map(Value::key).collect();
        for perm in group.permutations() {
            let permuted: Vec<Value> = state
                .iter()
                .map(|v| perm.apply(v, native).unwrap())
                .collect();
            let p_refs: Vec<&Value> = permuted.iter().collect();
            let p_canon = group
                .representative(native, &p_refs)
                .unwrap()
                .unwrap_or(permuted);
            let p_keys: Vec<_> = p_canon.iter().map(Value::key).collect();
            assert_eq!(p_keys, canon_keys, "orbit invariance violated for {perm:?}");
        }
    }
}

#[test]
fn raft_shaped_s4_representative_is_orbit_and_representation_invariant() {
    let order = TextOrder::from_interned([
        "s1", "s2", "s3", "s4", "Follower", "Leader", "term", "v", "index",
    ]);
    let native = Native::interned(&order);
    let generators = Value::set([
        cycle(&["s1", "s2"], &["s2", "s1"]),
        cycle(&["s1", "s2", "s3", "s4"], &["s2", "s3", "s4", "s1"]),
    ]);
    let group = SymmetryGroup::from_value(&generators, native).unwrap();
    assert_eq!(group.order(), 24);

    let s = |n| Value::model(n);
    let entry = |t, v| Value::record([("term", Value::int(t)), ("v", Value::int(v))]).unwrap();
    let e0 = entry(0, 1);
    let e1 = entry(1, 2);
    // Tuple log vs extensionally equal 1..k Function log (like RollbackOplog in RaftWithReconfig!).
    let log_tuple_s1 = Value::tuple([e0.clone()]).unwrap();
    let log_fn_s1 = Value::function([(Value::int(1), e0.clone())]).unwrap();
    assert_eq!(log_tuple_s1.key(), log_fn_s1.key());
    let log_2 = Value::tuple([e0.clone(), e1.clone()]).unwrap();
    let log_2_fn = Value::function([(Value::int(1), e0), (Value::int(2), e1)]).unwrap();
    assert_eq!(log_2.key(), log_2_fn.key());

    let configs = Value::tuple([
        Value::set([s("s1"), s("s2"), s("s3")]),
        Value::set([s("s2"), s("s3")]),
    ])
    .unwrap();
    let committed = Value::set([
        Value::record([("term", Value::int(0)), ("index", Value::int(1))]).unwrap(),
        Value::record([("term", Value::int(1)), ("index", Value::int(2))]).unwrap(),
    ]);
    let current_term = Value::function([
        (s("s1"), Value::int(1)),
        (s("s2"), Value::int(1)),
        (s("s3"), Value::int(0)),
        (s("s4"), Value::int(0)),
    ])
    .unwrap();
    let state_fn = Value::function([
        (s("s1"), Value::string("Follower")),
        (s("s2"), Value::string("Leader")),
        (s("s3"), Value::string("Follower")),
        (s("s4"), Value::string("Follower")),
    ])
    .unwrap();
    let log_as_tuples = Value::function([
        (s("s1"), log_tuple_s1.clone()),
        (s("s2"), log_2),
        (s("s3"), log_tuple_s1.clone()),
        (s("s4"), log_tuple_s1.clone()),
    ])
    .unwrap();
    let log_mixed_repr = Value::function([
        (s("s1"), log_fn_s1),
        (s("s2"), log_2_fn),
        (s("s3"), log_tuple_s1.clone()),
        (s("s4"), log_tuple_s1),
    ])
    .unwrap();
    assert_eq!(log_as_tuples.key(), log_mixed_repr.key());

    let base_state = vec![
        configs.clone(),
        committed.clone(),
        current_term.clone(),
        state_fn.clone(),
        log_as_tuples,
    ];
    let mixed_state = vec![configs, committed, current_term, state_fn, log_mixed_repr];

    let base_refs: Vec<&Value> = base_state.iter().collect();
    let canon = group
        .representative(native, &base_refs)
        .unwrap()
        .unwrap_or_else(|| base_state.clone());
    let canon_keys: Vec<_> = canon.iter().map(Value::key).collect();

    for state in [&base_state, &mixed_state] {
        for perm in group.permutations() {
            let permuted: Vec<Value> = state
                .iter()
                .map(|v| perm.apply(v, native).unwrap())
                .collect();
            let p_refs: Vec<&Value> = permuted.iter().collect();
            let p_canon = group
                .representative(native, &p_refs)
                .unwrap()
                .unwrap_or(permuted);
            let p_keys: Vec<_> = p_canon.iter().map(Value::key).collect();
            assert_eq!(
                p_keys, canon_keys,
                "Raft orbit/representation invariance violated for {perm:?}"
            );
        }
    }
}

fn assert_orbit_and_fp128_invariance(group: &SymmetryGroup, native: Native<'_>, state: &[Value]) {
    let env_slots: Vec<usize> = (0..state.len()).collect();
    let refs: Vec<&Value> = state.iter().collect();
    let canon = group
        .representative(native, &refs)
        .unwrap()
        .unwrap_or_else(|| state.to_vec());
    let canon_keys: Vec<_> = canon.iter().map(Value::key).collect();
    let canon_refs: Vec<&Value> = canon.iter().collect();
    let expected_fp = group
        .hash_permuted_128(native, &env_slots, &canon_refs, 0)
        .unwrap();
    let base_raw_fp = group
        .hash_permuted_128(native, &env_slots, &refs, 0)
        .unwrap();
    assert_eq!(
        group
            .representative_fp128_overlay(native, &env_slots, &refs, base_raw_fp, None)
            .unwrap(),
        expected_fp
    );
    for perm in group.permutations() {
        let permuted: Vec<Value> = state
            .iter()
            .map(|v| perm.apply(v, native).unwrap())
            .collect();
        let p_refs: Vec<&Value> = permuted.iter().collect();
        let p_canon = group
            .representative(native, &p_refs)
            .unwrap()
            .unwrap_or_else(|| permuted.clone());
        let p_keys: Vec<_> = p_canon.iter().map(Value::key).collect();
        assert_eq!(p_keys, canon_keys, "orbit invariance violated for {perm:?}");
        let raw_fp = group
            .hash_permuted_128(native, &env_slots, &p_refs, 0)
            .unwrap();
        let overlay_fp = group
            .representative_fp128_overlay(native, &env_slots, &p_refs, raw_fp, None)
            .unwrap();
        assert_eq!(
            overlay_fp, expected_fp,
            "fp128 overlay invariance violated for {perm:?}"
        );
    }
}

#[test]
fn tie_aware_direct_product_s4_and_s4_x_s3_orbit_invariance() {
    let native = Native::utf16();
    let m = Value::model;
    let s4 = SymmetryGroup::from_value(
        &Value::set([
            cycle(&["s1", "s2"], &["s2", "s1"]),
            cycle(&["s1", "s2", "s3", "s4"], &["s2", "s3", "s4", "s1"]),
        ]),
        native,
    )
    .unwrap();
    assert_eq!(s4.order(), 24);
    let fixed_slot = Value::set([Value::int(1), Value::int(2), Value::int(3)]);
    let s4_states = [
        // 1 pair tied (s3, s4)
        vec![
            Value::function([
                (m("s1"), Value::int(2)),
                (m("s2"), Value::int(1)),
                (m("s3"), Value::int(0)),
                (m("s4"), Value::int(0)),
            ])
            .unwrap(),
            fixed_slot.clone(),
        ],
        // 2 pairs tied ({s1, s2} and {s3, s4})
        vec![
            Value::function([
                (m("s1"), Value::int(1)),
                (m("s2"), Value::int(1)),
                (m("s3"), Value::int(0)),
                (m("s4"), Value::int(0)),
            ])
            .unwrap(),
            Value::set([m("s1"), m("s3")]),
        ],
        // 3-way tie (s2, s3, s4)
        vec![
            Value::function([
                (m("s1"), Value::string("Leader")),
                (m("s2"), Value::string("Follower")),
                (m("s3"), Value::string("Follower")),
                (m("s4"), Value::string("Follower")),
            ])
            .unwrap(),
            fixed_slot.clone(),
        ],
        // full 4-way tie
        vec![
            Value::function([
                (m("s1"), Value::int(0)),
                (m("s2"), Value::int(0)),
                (m("s3"), Value::int(0)),
                (m("s4"), Value::int(0)),
            ])
            .unwrap(),
            fixed_slot.clone(),
        ],
    ];
    for state in &s4_states {
        assert_orbit_and_fp128_invariance(&s4, native, state);
    }

    let s4_x_s3 = SymmetryGroup::from_value(
        &Value::set([
            cycle(&["a1", "a2"], &["a2", "a1"]),
            cycle(&["a1", "a2", "a3", "a4"], &["a2", "a3", "a4", "a1"]),
            cycle(&["v1", "v2"], &["v2", "v1"]),
            cycle(&["v1", "v2", "v3"], &["v2", "v3", "v1"]),
        ]),
        native,
    )
    .unwrap();
    assert_eq!(s4_x_s3.order(), 144);
    let prod_states = [
        // 1 pair tied in S4, 1 pair tied in S3
        vec![
            Value::function([
                (m("a1"), m("v1")),
                (m("a2"), m("v2")),
                (m("a3"), m("v2")),
                (m("a4"), Value::int(0)),
            ])
            .unwrap(),
            Value::set([m("v1"), m("v3")]),
            fixed_slot.clone(),
        ],
        // 2 pairs tied in S4, full tie in S3
        vec![
            Value::function([
                (m("a1"), Value::int(1)),
                (m("a2"), Value::int(1)),
                (m("a3"), Value::int(2)),
                (m("a4"), Value::int(2)),
            ])
            .unwrap(),
            Value::set([m("v1"), m("v2"), m("v3")]),
            fixed_slot,
        ],
    ];
    for state in &prod_states {
        assert_orbit_and_fp128_invariance(&s4_x_s3, native, state);
    }
}

#[test]
fn functions_with_many_compound_entries_reduce() {
    let native = Native::utf16();
    let group =
        SymmetryGroup::from_value(&Value::set([cycle(&["m0", "m1"], &["m1", "m0"])]), native)
            .unwrap();
    let names: Vec<String> = (0..17).map(|i| format!("m{i}")).collect();
    let entries = names.iter().map(|name| {
        let key = Value::model(name.as_str());
        let value = Value::tuple([key.clone()]).unwrap();
        (key, value)
    });
    let function = Value::function(entries).unwrap();
    assert!(
        group
            .representative(native, &[&function])
            .unwrap()
            .is_none()
    );
}
