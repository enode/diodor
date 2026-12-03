use std::thread;

use super::{Native, TextOrder, Value, ValueError, next_token};

#[test]
fn token_allocation_checks_the_signed_rank_limit() {
    let startup_len = 1;
    let limit = usize::try_from(i32::MAX).unwrap();
    assert_eq!(next_token(startup_len, limit - 2), Ok(i32::MAX));
    assert_eq!(
        next_token(startup_len, limit - 1),
        Err(ValueError::SizeOverflow { len: 1_u64 << 31 })
    );
}

#[test]
fn runtime_order_survives_poisoning_without_changing_ownership() {
    let mut order = TextOrder::from_interned(["z"]);
    order.start_runtime();
    let native = Native::interned(&order);
    let first = native.runtime_string("a").unwrap();
    let worker_order = order.clone();
    assert!(
        thread::spawn(move || {
            let _guard = worker_order
                .runtime
                .as_ref()
                .unwrap()
                .ranks
                .write()
                .unwrap();
            panic!("poison the runtime rank table");
        })
        .join()
        .is_err()
    );

    let worker_order = order.clone();
    thread::spawn(move || {
        let worker = Native::interned(&worker_order);
        assert_eq!(worker.runtime_string("z").unwrap().as_str(), Some("z"));
        assert_eq!(worker.runtime_string("a").unwrap().as_str(), Some("a"));
        assert_eq!(worker_order.token("a"), Some(2));
        assert!(matches!(
            worker.runtime_string("b"),
            Err(ValueError::UnorderedRuntimeString)
        ));
    })
    .join()
    .unwrap();

    assert_eq!(order.token("b"), None);
    assert_eq!(native.runtime_string("a").unwrap().as_str(), Some("a"));
    let second = native.runtime_string("b").unwrap();
    assert_eq!(order.token("b"), Some(3));
    assert!(native.compare(&Value::string("z"), &first).unwrap().is_lt());
    assert!(native.compare(&first, &second).unwrap().is_lt());
}

#[test]
fn runtime_tokens_can_be_read_by_other_threads_but_only_the_owner_allocates() {
    let mut order = TextOrder::from_interned(["literal"]);
    order.start_runtime();
    let native = Native::interned(&order);
    native.runtime_string("constructed").unwrap();
    thread::scope(|scope| {
        scope.spawn(|| {
            for text in ["literal", "constructed", "constructed"] {
                assert_eq!(native.runtime_string(text).unwrap().as_str(), Some(text));
            }
            assert_eq!(
                native.runtime_string("unknown").unwrap_err(),
                ValueError::UnorderedRuntimeString
            );
        });
    });
    assert_eq!(order.token("constructed"), Some(2));
    assert_eq!(order.token("unknown"), None);
    native.runtime_string("unknown").unwrap();
    assert_eq!(order.token("unknown"), Some(3));
}

#[test]
fn merge_set_union_matches_value_set_order_and_hash() {
    let base_sorted = Value::set((0..24).map(|i| Value::int(i * 2)));
    let base_unsorted = Value::set([10, 2, 18, 6, 14, 0, 22, 4, 20, 8, 16, 12].map(Value::int));
    let mixed_base = Value::set([
        Value::bool(false),
        Value::int(5),
        Value::string("alpha"),
        Value::model("m1"),
    ]);

    let extras: &[&[Value]] = &[
        &[Value::int(7)],
        &[Value::int(6)],
        &[
            Value::int(25),
            Value::int(-3),
            Value::int(6),
            Value::int(11),
        ],
        &[
            Value::int(1),
            Value::int(3),
            Value::int(5),
            Value::int(7),
            Value::int(9),
            Value::int(11),
            Value::int(13),
            Value::int(15),
        ],
        &[Value::string("beta"), Value::int(5), Value::bool(true)],
    ];

    for base in [
        &base_sorted,
        &base_unsorted,
        &mixed_base,
        &Value::empty_set(),
    ] {
        let base_raw = base.explicit_set_raw().unwrap();
        for added in extras {
            let mut combined = base_raw.to_vec();
            combined.extend_from_slice(added);
            let expected = Value::set(combined);

            let via_slice = base.set_union_slice(added).unwrap();
            assert_eq!(via_slice.key(), expected.key());
            assert_eq!(
                crate::fast_hash_value(&via_slice),
                crate::fast_hash_value(&expected)
            );
            assert!(via_slice.same_representation(&expected));

            let rhs = Value::set(added.iter().cloned());
            let via_union = base.set_union(&rhs).unwrap();
            assert_eq!(via_union.key(), expected.key());
            assert_eq!(
                crate::fast_hash_value(&via_union),
                crate::fast_hash_value(&expected)
            );
        }
    }

    // Intervals return None from explicit-set fast union helpers.
    assert!(
        Value::interval(1, 5)
            .set_union_slice(&[Value::int(6)])
            .is_none()
    );
    assert!(Value::interval(1, 5).set_union(&base_sorted).is_none());
    assert!(base_sorted.set_union(&Value::interval(1, 5)).is_none());
}

#[test]
fn record_field_lookup_matches_for_small_and_large_records() {
    let native = Native::utf16();
    let small = Value::record([
        ("a", Value::int(1)),
        ("bal", Value::int(2)),
        ("val", Value::int(3)),
        ("type", Value::string("p2a")),
    ])
    .unwrap();
    for (name, expected) in [
        ("a", Value::int(1)),
        ("bal", Value::int(2)),
        ("val", Value::int(3)),
        ("type", Value::string("p2a")),
    ] {
        let key = Value::string(name);
        assert_eq!(native.field(&small, name).unwrap().key(), expected.key());
        assert_eq!(
            native.select(&small, &key).unwrap().unwrap().key(),
            expected.key()
        );
        assert_eq!(
            native.find_field(&small, name).unwrap().unwrap().1.key(),
            expected.key()
        );
        assert_eq!(
            native.find_entry(&small, &key).unwrap().unwrap().1.key(),
            expected.key()
        );
    }
    assert!(matches!(
        native.field(&small, "missing"),
        Err(ValueError::MissingField { .. })
    ));
    assert!(
        native
            .select(&small, &Value::string("missing"))
            .unwrap()
            .is_none()
    );

    let large_fields: Vec<(String, Value)> = (0..12)
        .rev()
        .map(|i| (format!("f{i:02}"), Value::int(i)))
        .collect();
    let large = Value::record(large_fields.iter().map(|(k, v)| (k.as_str(), v.clone()))).unwrap();
    for (k, v) in &large_fields {
        assert_eq!(native.field(&large, k).unwrap().key(), v.key());
        assert_eq!(
            native
                .select(&large, &Value::string(k))
                .unwrap()
                .unwrap()
                .key(),
            v.key()
        );
    }
    assert!(matches!(
        native.field(&large, "f99"),
        Err(ValueError::MissingField { .. })
    ));
}

#[test]
fn field_hint_and_update_pair_at_preserve_semantics_and_interning() {
    let native = Native::utf16();
    let r1 = Value::record([("a", Value::int(1)), ("type", Value::string("P2a"))]).unwrap();
    let r2 = Value::record([
        ("acceptor", Value::string("r1")),
        ("ballot", Value::int(2)),
        ("type", Value::string("P2b")),
    ])
    .unwrap();
    let f_type = Value::string("type");
    let f_missing = Value::string("missing");
    let mut hint = 0_u8;
    assert_eq!(
        native.field_at_hint(&r1, &f_type, &mut hint).unwrap().key(),
        Value::string("P2a").key()
    );
    assert_eq!(hint, 1);
    assert_eq!(
        native.field_at_hint(&r2, &f_type, &mut hint).unwrap().key(),
        Value::string("P2b").key()
    );
    assert_eq!(hint, 2);
    assert!(native.has_field_at_hint(&r2, &f_type, &mut hint).unwrap());
    assert!(
        !native
            .has_field_at_hint(&r2, &f_missing, &mut hint)
            .unwrap()
    );
    let updated = native
        .except_field_at_hint(&r1, &f_type, Value::string("P1a"), &mut hint)
        .unwrap()
        .unwrap();
    assert_eq!(
        native.field(&updated, "type").unwrap().key(),
        Value::string("P1a").key()
    );

    let iv =
        Value::interval_function(1, 3, [Value::int(10), Value::int(20), Value::int(30)]).unwrap();
    let p1 = native.update_pair_at(&iv, 0, Value::int(99), 2, Value::int(77));
    let p2 = native.update_pair_at(&iv, 0, Value::int(99), 2, Value::int(77));
    assert!(p1.ptr_eq(&p2));
    assert_eq!(
        native.apply(&p1, &Value::int(1)).unwrap().as_int(),
        Some(99)
    );
    assert_eq!(
        native.apply(&p1, &Value::int(2)).unwrap().as_int(),
        Some(20)
    );
    assert_eq!(
        native.apply(&p1, &Value::int(3)).unwrap().as_int(),
        Some(77)
    );
}

#[test]
fn set_field_index_buckets_preserve_bindings_order_and_type_guards() {
    let native = Native::utf16();
    let recs = Value::set([
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(2))]).unwrap(),
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(2))]).unwrap(),
    ]);
    let f_type = Value::string("type");
    let p2b = native
        .set_record_field_bucket(&recs, &f_type, &Value::string("P2b"))
        .unwrap()
        .expect("indexed");
    let raw = recs.explicit_set_raw().unwrap();
    let got_ballots: Vec<i32> = p2b
        .iter()
        .map(|&i| native.field(&raw[i], "ballot").unwrap().as_int().unwrap())
        .collect();
    assert_eq!(got_ballots, vec![1, 2]);
    let empty = native
        .set_record_field_bucket(&recs, &f_type, &Value::string("P1a"))
        .unwrap()
        .expect("empty bucket");
    assert!(empty.is_empty());
    assert!(
        native
            .set_record_field_bucket(&recs, &f_type, &Value::int(1))
            .unwrap()
            .is_none()
    );

    let verts = Value::set([
        Value::empty_tuple(),
        Value::tuple([Value::string("n2"), Value::int(2)]).unwrap(),
        Value::tuple([Value::string("n1"), Value::int(1)]).unwrap(),
        Value::tuple([Value::string("n2"), Value::int(1)]).unwrap(),
    ]);
    let r1 = native
        .set_tuple_elem_bucket(&verts, 1, true, &Value::int(1))
        .unwrap()
        .expect("tuple indexed");
    assert_eq!(r1.len(), 2);
    let r0 = native
        .set_tuple_elem_bucket(&verts, 1, true, &Value::int(0))
        .unwrap()
        .expect("empty_zero indexed");
    assert_eq!(r0.len(), 1);

    let f_ballot = Value::string("ballot");
    let p2b_unord = native
        .set_record_field_bucket_unordered(&recs, &f_type, &Value::string("P2b"))
        .unwrap()
        .expect("unordered indexed");
    assert_eq!(p2b_unord.len(), 2);
    let recs8 = Value::set([
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(2))]).unwrap(),
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(2))]).unwrap(),
        Value::record([("type", Value::string("P1a")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P1a")), ("ballot", Value::int(2))]).unwrap(),
        Value::record([("type", Value::string("P1b")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P1b")), ("ballot", Value::int(2))]).unwrap(),
    ]);
    let raw8 = recs8.explicit_set_raw().unwrap();
    let two = native
        .set_record_two_field_bucket(
            &recs8,
            (&f_type, &f_ballot),
            (&Value::string("P2b"), &Value::int(2)),
            false,
        )
        .unwrap()
        .expect("two-field indexed");
    assert_eq!(two.len(), 1);
    assert_eq!(
        native.field(&raw8[two[0]], "ballot").unwrap().as_int(),
        Some(2)
    );
    assert!(
        native
            .set_record_two_field_bucket(
                &recs8,
                (&f_type, &f_ballot),
                (&Value::string("P2b"), &Value::string("bad")),
                true,
            )
            .unwrap()
            .is_none()
    );
}

#[test]
fn has_model_atom_tracks_nested_containers_and_mutations() {
    let native = Native::utf16();
    assert!(!Value::int(1).has_model_atom());
    assert!(!Value::bool(true).has_model_atom());
    assert!(!Value::string("a").has_model_atom());
    assert!(!Value::interval(1, 5).has_model_atom());
    assert!(Value::model("m1").has_model_atom());

    let log_entry = Value::tuple([Value::int(1), Value::string("cmd")]).unwrap();
    let log = Value::tuple([log_entry.clone(), log_entry]).unwrap();
    assert!(!log.has_model_atom());
    let log_with_model = Value::tuple([log.clone(), Value::model("m1")]).unwrap();
    assert!(log_with_model.has_model_atom());

    let rec_clean = Value::record([("a", Value::int(1)), ("b", log.clone())]).unwrap();
    assert!(!rec_clean.has_model_atom());
    let rec_dirty = native.update_entry_at(&rec_clean, 0, Value::model("m2"));
    assert!(rec_dirty.has_model_atom());

    let fn_key_model =
        Value::function([(Value::model("s1"), log.clone()), (Value::model("s2"), log)]).unwrap();
    assert!(fn_key_model.has_model_atom());

    let set_clean = Value::set([Value::int(1), Value::int(2)]);
    assert!(!set_clean.has_model_atom());
    let set_dirty = set_clean.set_insert(Value::model("m3")).unwrap();
    assert!(set_dirty.has_model_atom());
    let set_union_dirty = set_clean.set_union(&set_dirty).unwrap();
    assert!(set_union_dirty.has_model_atom());

    let iv_fn = Value::interval_function(1, 2, [Value::int(10), Value::int(20)]).unwrap();
    assert!(iv_fn.has_model_atom());
}

#[test]
fn atom_pos_lookup_preserves_model_and_string_semantics() {
    let native = Native::utf16();
    let s1 = Value::model("atom_pos_s1");
    let s2 = Value::model("atom_pos_s2");
    let s3 = Value::model("atom_pos_s3");
    let f_untyped =
        Value::function([(s1.clone(), Value::int(10)), (s2.clone(), Value::int(20))]).unwrap();
    assert_eq!(
        native
            .select(&f_untyped, &s1)
            .unwrap()
            .and_then(Value::as_int),
        Some(10)
    );
    assert_eq!(
        native
            .select(&f_untyped, &s2)
            .unwrap()
            .and_then(Value::as_int),
        Some(20)
    );
    assert!(native.select(&f_untyped, &s3).unwrap().is_none());
    assert!(
        native
            .select(&f_untyped, &Value::model("a_typed"))
            .unwrap()
            .is_none()
    );

    let a1 = Value::model("a_pos1");
    let a2 = Value::model("a_pos2");
    let b1 = Value::model("b_pos1");
    let f_typed = Value::function([(a1, Value::int(1)), (a2.clone(), Value::int(2))]).unwrap();
    assert_eq!(
        native
            .select(&f_typed, &a2)
            .unwrap()
            .and_then(Value::as_int),
        Some(2)
    );
    assert!(native.select(&f_typed, &s1).unwrap().is_none());
    assert!(matches!(
        native.select(&f_typed, &b1),
        Err(ValueError::ModelTypeMismatch { .. })
    ));

    let f_str = Value::function([
        (Value::string("atom_pos_k1"), Value::int(7)),
        (Value::string("atom_pos_k2"), Value::int(8)),
    ])
    .unwrap();
    assert_eq!(
        native
            .select(&f_str, &Value::string("atom_pos_k2"))
            .unwrap()
            .and_then(Value::as_int),
        Some(8)
    );
    assert!(
        native
            .select(&f_str, &Value::string("atom_pos_k3"))
            .unwrap()
            .is_none()
    );
    assert!(native.select(&f_str, &s1).unwrap().is_none());
}

#[test]
fn incremental_set_field_index_matches_full_build_for_insert_and_union() {
    let native = Native::utf16();
    let f_type = Value::string("type");
    let f_ballot = Value::string("ballot");
    let rec = |t: &str, b: i32| {
        Value::record([("type", Value::string(t)), ("ballot", Value::int(b))]).unwrap()
    };
    let base = Value::set([
        rec("P1a", 1),
        rec("P2a", 2),
        rec("P2b", 1),
        rec("P2b", 3),
        rec("P1b", 2),
        rec("P2a", 4),
        rec("P1a", 3),
        rec("P2b", 2),
    ]);
    assert!(
        native
            .set_record_field_bucket_unordered(&base, &f_type, &Value::string("P2b"))
            .unwrap()
            .is_some()
    );
    assert!(
        native
            .set_record_field_bucket(&base, &f_type, &Value::string("P2b"))
            .unwrap()
            .is_some()
    );
    assert!(
        native
            .set_record_two_field_bucket(
                &base,
                (&f_type, &f_ballot),
                (&Value::string("P2b"), &Value::int(2)),
                true,
            )
            .unwrap()
            .is_some()
    );

    let child1 = base.set_insert(rec("P2b", 0)).unwrap();
    let ord1 = native
        .set_record_field_bucket(&child1, &f_type, &Value::string("P2b"))
        .unwrap()
        .expect("ordered child1");
    let raw1 = child1.explicit_set_raw().unwrap();
    let ballots1: Vec<i32> = ord1
        .iter()
        .map(|&i| native.field(&raw1[i], "ballot").unwrap().as_int().unwrap())
        .collect();
    assert_eq!(ballots1, vec![0, 1, 2, 3]);

    let child2 = child1
        .set_union_slice(&[rec("P2b", 2), rec("P2b", 5), rec("P2a", 1)])
        .unwrap();
    let unord2 = native
        .set_record_field_bucket_unordered(&child2, &f_type, &Value::string("P2b"))
        .unwrap()
        .expect("unordered child2");
    let raw2 = child2.explicit_set_raw().unwrap();
    let mut ballots2: Vec<i32> = unord2
        .iter()
        .map(|&i| native.field(&raw2[i], "ballot").unwrap().as_int().unwrap())
        .collect();
    ballots2.sort_unstable();
    assert_eq!(ballots2, vec![0, 1, 2, 3, 5]);

    let two2 = native
        .set_record_two_field_bucket(
            &child2,
            (&f_type, &f_ballot),
            (&Value::string("P2b"), &Value::int(5)),
            true,
        )
        .unwrap()
        .expect("two-field child2");
    assert_eq!(two2.len(), 1);
    assert_eq!(
        native.field(&raw2[two2[0]], "ballot").unwrap().as_int(),
        Some(5)
    );

    let bad = base.set_insert(Value::int(99)).unwrap();
    let _err = native
        .set_record_field_bucket_unordered(&bad, &f_type, &Value::string("P2b"))
        .unwrap_err();
}

#[test]
fn two_field_index_poisons_missing_second_field_and_keeps_other_buckets_fast() {
    let order = TextOrder::from_interned([
        "type", "ins", "bal", "phase1b", "phase2a", "Commit", "r1", "r2",
    ]);
    let native = Native::interned(&order);
    let f_type = Value::string("type");
    let f_ins = Value::string("ins");

    let mut elems: Vec<Value> = (0..4_i32)
        .map(|b| {
            Value::record([
                ("type", Value::string("phase1b")),
                ("ins", Value::model("r1")),
                ("bal", Value::int(b)),
            ])
            .unwrap()
        })
        .collect();
    for b in 0..4_i32 {
        elems.push(
            Value::record([
                ("type", Value::string("phase2a")),
                ("ins", Value::model("r2")),
                ("bal", Value::int(b)),
            ])
            .unwrap(),
        );
    }
    // 1-field record missing "ins" poisons ONLY ("Commit", _), not ("phase1b", r1).
    let commit = Value::record([("type", Value::string("Commit"))]).unwrap();
    elems.push(commit.clone());
    let set = Value::set(elems);

    let bucket = native
        .set_record_two_field_bucket(
            &set,
            (&f_type, &f_ins),
            (&Value::string("phase1b"), &Value::model("r1")),
            false,
        )
        .unwrap()
        .expect("non-poisoned two-field bucket must stay indexed");
    assert_eq!(bucket.len(), 4);

    // Probing the poisoned first-field value must return Ok(None) so callers scan and raise FieldNotFound.
    assert!(
        native
            .set_record_two_field_bucket(
                &set,
                (&f_type, &f_ins),
                (&Value::string("Commit"), &Value::model("r1")),
                false,
            )
            .unwrap()
            .is_none()
    );

    // Incremental extension with a missing-f2 record must also poison only that f1 value.
    let base = Value::set((0..9_i32).map(|b| {
        Value::record([
            ("type", Value::string("phase1b")),
            ("ins", Value::model("r1")),
            ("bal", Value::int(b)),
        ])
        .unwrap()
    }));
    let _warm = native
        .set_record_two_field_bucket(
            &base,
            (&f_type, &f_ins),
            (&Value::string("phase1b"), &Value::model("r1")),
            false,
        )
        .unwrap()
        .expect("warm");
    let extended = base.set_insert(commit).unwrap();
    assert_eq!(
        native
            .set_record_two_field_bucket(
                &extended,
                (&f_type, &f_ins),
                (&Value::string("phase1b"), &Value::model("r1")),
                false,
            )
            .unwrap()
            .expect("extended non-poisoned")
            .len(),
        9
    );
    assert!(
        native
            .set_record_two_field_bucket(
                &extended,
                (&f_type, &f_ins),
                (&Value::string("Commit"), &Value::model("r1")),
                false,
            )
            .unwrap()
            .is_none()
    );
}

#[test]
fn multi_schema_contains_and_two_field_preserve_incompatible_and_wide_missing_order() {
    // Same-width multi-schema unnormalized set must not skip Incompatible on an earlier schema.
    let order = TextOrder::from_interned(["a", "b", "c", "d", "e", "x", "y", "z"]);
    let native = Native::interned(&order);
    let r_bad = Value::record([("a", Value::bool(true)), ("z", Value::int(0))]).unwrap();
    let r_probe = Value::record([("a", Value::int(1)), ("b", Value::int(0))]).unwrap();
    let set = Value::set([
        r_bad,
        r_probe.clone(),
        Value::record([("c", Value::int(0))]).unwrap(),
        Value::record([("d", Value::int(0))]).unwrap(),
        Value::record([("e", Value::int(0))]).unwrap(),
    ]);
    assert!(matches!(
        native.contains(&set, &r_probe),
        Err(ValueError::Incompatible { .. })
    ));

    // Partially poisoned two-field lookup must still raise Incompatible when same-width
    // records disagree on an earlier-ranked field during domain normalization.
    let mut mixed: Vec<Value> = (1..=7_i32)
        .map(|i| {
            Value::record([
                ("a", Value::int(1)),
                ("x", Value::int(1)),
                ("y", Value::int(i)),
            ])
            .unwrap()
        })
        .collect();
    mixed.push(
        Value::record([
            ("a", Value::bool(true)),
            ("x", Value::int(0)),
            ("z", Value::int(0)),
        ])
        .unwrap(),
    );
    let mixed_set = Value::set(mixed);
    let fx = Value::string("x");
    let fy = Value::string("y");
    assert!(matches!(
        native.set_record_two_field_bucket(
            &mixed_set,
            (&fx, &fy),
            (&Value::int(1), &Value::int(1)),
            true
        ),
        Err(ValueError::Incompatible { .. })
    ));

    // Width-only fast negative must not suppress MissingTextOrder for >64-field probes.
    let small_order = TextOrder::from_interned(["x"]);
    let small_native = Native::interned(&small_order);
    let one_field_set =
        Value::set((0..4_i32).map(|i| Value::record([("x", Value::int(i))]).unwrap()));
    let wide_fields: Vec<(String, Value)> =
        (0..65).map(|i| (format!("f{i}"), Value::int(0))).collect();
    let wide_probe =
        Value::record(wide_fields.iter().map(|(k, v)| (k.as_str(), v.clone()))).unwrap();
    assert!(matches!(
        small_native.contains(&one_field_set, &wide_probe),
        Err(ValueError::MissingTextOrder)
    ));

    // Reversed operands: wide (>64-field) stored records probed by a 1-field record must also raise MissingTextOrder.
    let wide_set = Value::set((0..4_i32).map(|k| {
        let mut fields = wide_fields.clone();
        fields[0].1 = Value::int(k);
        Value::record(fields.iter().map(|(n, v)| (n.as_str(), v.clone()))).unwrap()
    }));
    let narrow_probe = Value::record([("x", Value::int(0))]).unwrap();
    assert!(matches!(
        small_native.contains(&wide_set, &narrow_probe),
        Err(ValueError::MissingTextOrder)
    ));
}

#[test]
fn two_field_index_unordered_cache_isolates_text_order_and_checks_complete_records() {
    let fx = Value::string("x");
    let fy = Value::string("y");
    let partial_order = TextOrder::from_interned(["x", "y", "ok", "narrow"]);
    let partial_native = Native::interned(&partial_order);
    let mut unranked: Vec<Value> = (0..6_i32)
        .map(|i| Value::record([("x", Value::string("ok")), ("y", Value::int(i))]).unwrap())
        .collect();
    unranked
        .push(Value::record([("x", Value::string("missing_tok")), ("y", Value::int(7))]).unwrap());
    unranked.push(Value::record([("x", Value::string("narrow"))]).unwrap());
    let unranked_set = Value::set(unranked);
    // Warm the cache under a full order including missing_tok, then re-query under partial_order:
    // the unordered two-field cache must not reuse the entry across distinct TextOrders.
    let full_order = TextOrder::from_interned(["x", "y", "ok", "narrow", "missing_tok"]);
    let full_native = Native::interned(&full_order);
    let _warm = full_native
        .set_record_two_field_bucket(
            &unranked_set,
            (&fx, &fy),
            (&Value::string("ok"), &Value::int(0)),
            true,
        )
        .unwrap()
        .expect("full order must index");
    assert!(
        partial_native
            .set_record_two_field_bucket(
                &unranked_set,
                (&fx, &fy),
                (&Value::string("ok"), &Value::int(0)),
                true,
            )
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        partial_native.set_binding_order(&unranked_set),
        Err(ValueError::MissingTextOrder)
    ));
}

#[test]
fn flat_scalar_records_merge_distinct_same_order_domains_and_provenance() {
    let native = Native::utf16();
    // Build 10 scalar records whose MapDomains have distinct Arc addresses (deep_clone_unique)
    // but identical key order ["a", "b"].
    let base_elems: Vec<Value> = (0..10_i32)
        .map(|i| {
            Value::record([("a", Value::string("ok")), ("b", Value::int(i))])
                .unwrap()
                .deep_clone_unique()
        })
        .collect();
    let parent = Value::set(base_elems);
    let hit_probe = Value::record([("a", Value::string("ok")), ("b", Value::int(3))])
        .unwrap()
        .deep_clone_unique();
    let miss_probe = Value::record([("a", Value::string("ok")), ("b", Value::int(99))])
        .unwrap()
        .deep_clone_unique();
    let bad_type_probe = Value::record([("a", Value::int(1)), ("b", Value::int(3))])
        .unwrap()
        .deep_clone_unique();
    assert!(native.contains(&parent, &hit_probe).unwrap());
    assert!(!native.contains(&parent, &miss_probe).unwrap());
    assert!(matches!(
        native.contains(&parent, &bad_type_probe),
        Err(ValueError::Incompatible { .. })
    ));

    // Same-order distinct-domain probes match Native::eq without needing TextOrder on field names,
    // whereas permuted same-width probes must still enforce MissingTextOrder.
    let partial_order = TextOrder::from_interned(["a", "ok"]);
    let partial_native = Native::interned(&partial_order);
    assert!(partial_native.contains(&parent, &hit_probe).unwrap());
    assert!(!partial_native.contains(&parent, &miss_probe).unwrap());
    assert!(
        partial_native
            .eq(&parent.explicit_set_raw().unwrap()[3], &hit_probe)
            .unwrap()
    );
    let permuted_probe = Value::record([("b", Value::int(3)), ("a", Value::string("ok"))]).unwrap();
    assert!(matches!(
        partial_native.contains(&parent, &permuted_probe),
        Err(ValueError::MissingTextOrder)
    ));

    // Appending a record with a fresh MapDomain records provenance and extends two-field index.
    let extra = Value::record([("a", Value::string("ok")), ("b", Value::int(10))])
        .unwrap()
        .deep_clone_unique();
    let child = parent.set_insert_unique(extra.clone()).unwrap();
    let (prov_parent, base_len) = native
        .set_append_provenance(&child)
        .expect("append provenance");
    assert!(prov_parent.ptr_eq(&parent));
    assert_eq!(base_len, 10);

    let fa = Value::string("a");
    let fb = Value::string("b");
    let _warm_parent = native
        .set_record_two_field_bucket(
            &parent,
            (&fa, &fb),
            (&Value::string("ok"), &Value::int(3)),
            false,
        )
        .unwrap()
        .expect("parent indexed");
    let child_bucket = native
        .set_record_two_field_bucket(
            &child,
            (&fa, &fb),
            (&Value::string("ok"), &Value::int(10)),
            false,
        )
        .unwrap()
        .expect("child indexed incrementally");
    assert_eq!(child_bucket.len(), 1);
    assert!(
        native
            .eq(&child.explicit_set_raw().unwrap()[child_bucket[0]], &extra)
            .unwrap()
    );
}
