use std::sync::Arc;

use diodor_values::{Kind, Native, Value};

use super::const_set::{
    elem_in_const_set_spec, elem_in_func_set, elem_in_record_set, elem_in_record_set_union,
    eval_slot_subset_pred, proved_not_in_normalized_set,
};
use super::eval::{eval_forall_pair_not_both_eq, eval_set_card_le_one};
use super::{ConstFuncDomain, ConstSetSpec, FastInvCheck, ForAllPairNotBothEqSpec};

fn native() -> Native<'static> {
    Native::utf16()
}

#[test]
fn record_set_and_subset_fast_checks_preserve_soundness() {
    let nat = native();
    let fields = vec![
        (
            Arc::from("kind"),
            ConstSetSpec::Finite(vec![Value::string("acq"), Value::string("rel")]),
        ),
        (
            Arc::from("tok"),
            ConstSetSpec::ScalarUnion {
                kind: Kind::Int,
                left: Box::new(ConstSetSpec::Finite(vec![Value::int(-1)])),
                right: Box::new(ConstSetSpec::IntRange { lo: 1, hi: 4 }),
            },
        ),
        (Arc::from("ok"), ConstSetSpec::Bool),
    ];

    let valid = Value::record([
        ("kind", Value::string("acq")),
        ("tok", Value::int(-1)),
        ("ok", Value::bool(true)),
    ]);
    let valid2 = Value::record([
        ("kind", Value::string("rel")),
        ("tok", Value::int(3)),
        ("ok", Value::bool(false)),
    ]);
    let bad_val = Value::record([
        ("kind", Value::string("acq")),
        ("tok", Value::int(0)),
        ("ok", Value::bool(true)),
    ]);
    let extra_field = Value::record([
        ("kind", Value::string("acq")),
        ("tok", Value::int(1)),
        ("ok", Value::bool(true)),
        ("extra", Value::int(0)),
    ]);
    let wrong_type = Value::int(42);

    assert!(valid.is_ok());
    assert!(valid2.is_ok());
    assert!(bad_val.is_ok());
    assert!(extra_field.is_ok());
    let (Ok(valid), Ok(valid2), Ok(bad_val), Ok(extra_field)) =
        (valid, valid2, bad_val, extra_field)
    else {
        return;
    };

    assert!(elem_in_record_set(&valid, &fields, nat));
    assert!(elem_in_record_set(&valid2, &fields, nat));
    assert!(!elem_in_record_set(&bad_val, &fields, nat));
    assert!(!elem_in_record_set(&extra_field, &fields, nat));
    assert!(!elem_in_record_set(&wrong_type, &fields, nat));

    let valid_set = Value::set([valid.clone(), valid2]);
    let mixed_set = Value::set([valid, wrong_type.clone()]);
    let empty_set = Value::set(Vec::<Value>::new());

    assert!(eval_slot_subset_pred(&empty_set, nat, |v| {
        elem_in_record_set(v, &fields, nat)
    }));
    assert!(eval_slot_subset_pred(&valid_set, nat, |v| {
        elem_in_record_set(v, &fields, nat)
    }));
    assert!(!eval_slot_subset_pred(&mixed_set, nat, |v| {
        elem_in_record_set(v, &fields, nat)
    }));
    assert!(!eval_slot_subset_pred(&wrong_type, nat, |v| {
        elem_in_record_set(v, &fields, nat)
    }));
}

#[test]
fn func_set_fast_checks_preserve_soundness() {
    let nat = native();
    let domain = ConstFuncDomain::IntRange { lo: 1, hi: 2 };
    let range = ConstSetSpec::IntRange { lo: 0, hi: 5 };

    let interval_fn = Value::interval_function(1, 2, [Value::int(0), Value::int(5)]);
    let tuple_ok = Value::tuple([Value::int(1), Value::int(2)]);
    let tuple_bad_len = Value::tuple([Value::int(1)]);
    let tuple_bad_val = Value::tuple([Value::int(1), Value::int(9)]);
    assert!(interval_fn.is_ok());
    assert!(tuple_ok.is_ok());
    assert!(tuple_bad_len.is_ok());
    assert!(tuple_bad_val.is_ok());
    let (Ok(interval_fn), Ok(tuple_ok), Ok(tuple_bad_len), Ok(tuple_bad_val)) =
        (interval_fn, tuple_ok, tuple_bad_len, tuple_bad_val)
    else {
        return;
    };
    let non_fn = Value::string("not a function");

    assert!(elem_in_func_set(&interval_fn, &domain, &range, nat));
    assert!(elem_in_func_set(&tuple_ok, &domain, &range, nat));
    assert!(!elem_in_func_set(&tuple_bad_len, &domain, &range, nat));
    assert!(!elem_in_func_set(&tuple_bad_val, &domain, &range, nat));
    assert!(!elem_in_func_set(&non_fn, &domain, &range, nat));

    // Typed model mismatch must return false so Evaluator reports TLC error.
    let model_dom = ConstFuncDomain::Finite(vec![Value::model("a_1")]);
    let mismatched_fn = Value::function([(Value::model("b_1"), Value::int(1))]);
    assert!(mismatched_fn.is_ok());
    let Ok(mismatched_fn) = mismatched_fn else {
        return;
    };
    assert!(!elem_in_func_set(&mismatched_fn, &model_dom, &range, nat));

    // Empty domain accepts empty tuple.
    let empty_dom = ConstFuncDomain::IntRange { lo: 1, hi: 0 };
    let empty_tuple = Value::tuple(Vec::<Value>::new());
    assert!(empty_tuple.is_ok());
    let Ok(empty_tuple) = empty_tuple else {
        return;
    };
    assert!(elem_in_func_set(&empty_tuple, &empty_dom, &range, nat));
}

#[test]
fn record_set_union_seq_and_forall_fast_checks_preserve_soundness() {
    let nat = native();
    let variants = vec![
        vec![
            (
                Arc::from("kind"),
                ConstSetSpec::Finite(vec![Value::string("prepared")]),
            ),
            (
                Arc::from("from"),
                ConstSetSpec::Finite(vec![Value::string("p1"), Value::string("p2")]),
            ),
        ],
        vec![(
            Arc::from("kind"),
            ConstSetSpec::Finite(vec![Value::string("commit"), Value::string("abort")]),
        )],
    ];
    let Ok(r_prep) = Value::record([
        ("kind", Value::string("prepared")),
        ("from", Value::string("p1")),
    ]) else {
        return;
    };
    let Ok(r_commit) = Value::record([("kind", Value::string("commit"))]) else {
        return;
    };
    let Ok(r_bad) = Value::record([("kind", Value::string("unknown"))]) else {
        return;
    };
    assert!(elem_in_record_set_union(&r_prep, &variants, nat));
    assert!(elem_in_record_set_union(&r_commit, &variants, nat));
    assert!(!elem_in_record_set_union(&r_bad, &variants, nat));
    assert!(!elem_in_record_set_union(&Value::int(1), &variants, nat));

    let seq_spec = ConstSetSpec::Seq(Box::new(ConstSetSpec::IntRange { lo: 1, hi: 3 }));
    let Ok(ok_seq) = Value::tuple([Value::int(1), Value::int(3)]) else {
        return;
    };
    let Ok(bad_seq) = Value::tuple([Value::int(1), Value::int(9)]) else {
        return;
    };
    assert!(elem_in_const_set_spec(&ok_seq, &seq_spec, nat));
    assert!(!elem_in_const_set_spec(&bad_seq, &seq_spec, nat));
    assert!(!elem_in_const_set_spec(&Value::int(1), &seq_spec, nat));

    let pair_spec = ForAllPairNotBothEqSpec {
        slot: 0,
        domain: vec![Value::string("p1"), Value::string("p2")],
        val_a: Value::string("aborted"),
        val_b: Value::string("committed"),
    };
    let Ok(ok_fn) = Value::function([
        (Value::string("p1"), Value::string("aborted")),
        (Value::string("p2"), Value::string("working")),
    ]) else {
        return;
    };
    let Ok(bad_fn) = Value::function([
        (Value::string("p1"), Value::string("aborted")),
        (Value::string("p2"), Value::string("committed")),
    ]) else {
        return;
    };
    assert!(eval_forall_pair_not_both_eq(&ok_fn, &pair_spec, nat));
    assert!(!eval_forall_pair_not_both_eq(&bad_fn, &pair_spec, nat));

    assert!(eval_set_card_le_one(&Value::set(Vec::<Value>::new()), nat));
    assert!(eval_set_card_le_one(&Value::set([Value::int(1)]), nat));
    assert!(!eval_set_card_le_one(
        &Value::set([Value::int(1), Value::int(2)]),
        nat
    ));
}

#[test]
fn cartesian_product_and_general_union_fast_checks_preserve_soundness() {
    let nat = native();
    let nodes = ConstSetSpec::Finite(vec![Value::model("n1"), Value::model("n2")]);
    let rounds = ConstSetSpec::IntRange { lo: 1, hi: 3 };
    let v_spec = ConstSetSpec::CartesianProduct(vec![nodes, rounds]);
    let Ok(genesis) = Value::tuple(Vec::<Value>::new()) else {
        return;
    };
    let v_or_gen = ConstSetSpec::GeneralUnion {
        left: Box::new(ConstSetSpec::CartesianProduct(vec![
            ConstSetSpec::Finite(vec![Value::model("n1"), Value::model("n2")]),
            ConstSetSpec::IntRange { lo: 1, hi: 3 },
        ])),
        right: Box::new(ConstSetSpec::Finite(vec![genesis.clone()])),
    };
    let edge_spec = ConstSetSpec::CartesianProduct(vec![v_spec, v_or_gen]);
    let Ok(v1) = Value::tuple([Value::model("n1"), Value::int(1)]) else {
        return;
    };
    let Ok(v2) = Value::tuple([Value::model("n2"), Value::int(2)]) else {
        return;
    };
    let Ok(e_ok) = Value::tuple([v1.clone(), genesis.clone()]) else {
        return;
    };
    let Ok(e_ok2) = Value::tuple([v2, v1]) else {
        return;
    };
    let Ok(e_bad) = Value::tuple([genesis, Value::int(99)]) else {
        return;
    };
    assert!(elem_in_const_set_spec(&e_ok, &edge_spec, nat));
    assert!(elem_in_const_set_spec(&e_ok2, &edge_spec, nat));
    assert!(!elem_in_const_set_spec(&e_bad, &edge_spec, nat));
    assert!(!elem_in_const_set_spec(&Value::int(1), &edge_spec, nat));
    let check = FastInvCheck::SlotSubsetConstSpec {
        slot: 0,
        spec: edge_spec,
    };
    assert!(check.eval_proved(&[Some(Value::set([e_ok, e_ok2]))], nat));
    assert!(!check.eval_proved(&[Some(Value::set([e_bad]))], nat));
}

#[test]
fn grow_only_incremental_pair_tuples_pass_and_catch_violation() {
    let nat = native();
    let Ok(genesis) = Value::tuple(Vec::<Value>::new()) else {
        return;
    };
    let Ok(v1) = Value::tuple([Value::model("n1"), Value::int(1)]) else {
        return;
    };
    let Ok(v2) = Value::tuple([Value::model("n2"), Value::int(2)]) else {
        return;
    };
    let Ok(v_bad) = Value::tuple([Value::model("n3"), Value::int(2)]) else {
        return;
    };
    let Ok(e1) = Value::tuple([v1.clone(), genesis.clone()]) else {
        return;
    };
    let Ok(e2) = Value::tuple([v2.clone(), v1.clone()]) else {
        return;
    };
    let Ok(e_bad_vert) = Value::tuple([v_bad, v1.clone()]) else {
        return;
    };
    let parent_verts = Value::set([genesis, v1]);
    let parent_edges = Value::set([e1]);
    let child_verts = parent_verts.set_insert(v2).unwrap();
    let child_edges = parent_edges.set_insert(e2).unwrap();
    let bad_edges = parent_edges.set_insert(e_bad_vert).unwrap();

    let pair_check = FastInvCheck::ForAllPairTupleInSlot {
        edge_slot: 0,
        vertex_slot: 1,
    };
    let p_slots = [Some(parent_edges), Some(parent_verts)];
    let c_ok = [Some(child_edges), Some(child_verts.clone())];
    let c_bad = [Some(bad_edges), Some(child_verts)];
    assert!(pair_check.eval_proved(&p_slots, nat));
    assert_eq!(
        pair_check.eval_bool_incremental(&p_slots, &c_ok, nat),
        Some(true)
    );
    assert_eq!(
        pair_check.eval_bool_incremental(&p_slots, &c_bad, nat),
        None
    );
}

#[test]
fn grow_only_incremental_dag_vertex_check_pass_and_catch_violation() {
    let nat = native();
    let Ok(genesis) = Value::tuple(Vec::<Value>::new()) else {
        return;
    };
    let Ok(v1) = Value::tuple([Value::model("n1"), Value::int(1)]) else {
        return;
    };
    let Ok(v2) = Value::tuple([Value::model("n2"), Value::int(2)]) else {
        return;
    };
    let Ok(v_bad) = Value::tuple([Value::model("n3"), Value::int(2)]) else {
        return;
    };
    let Ok(e1) = Value::tuple([v1.clone(), genesis.clone()]) else {
        return;
    };
    let Ok(e2) = Value::tuple([v2.clone(), v1.clone()]) else {
        return;
    };
    let Ok(e_bad_round) = Value::tuple([v2.clone(), genesis.clone()]) else {
        return;
    };
    let parent_verts = Value::set([genesis, v1]);
    let parent_edges = Value::set([e1]);
    let child_verts = parent_verts.set_insert(v2).unwrap();
    let child_edges = parent_edges.set_insert(e2).unwrap();
    let dag_check = FastInvCheck::ForAllDagVertexTypedAndChildrenPrevRound(Box::new(
        super::DagVertexTypeSpec {
            vertex_slot: 1,
            edge_slot: 0,
            nodes: vec![Value::model("n1"), Value::model("n2")],
            edges_in_verts_invariant: false,
        },
    ));
    let dag_check_linked = FastInvCheck::ForAllDagVertexTypedAndChildrenPrevRound(Box::new(
        super::DagVertexTypeSpec {
            vertex_slot: 1,
            edge_slot: 0,
            nodes: vec![Value::model("n1"), Value::model("n2")],
            edges_in_verts_invariant: true,
        },
    ));
    let p_slots = [Some(parent_edges.clone()), Some(parent_verts.clone())];
    let c_ok = [Some(child_edges), Some(child_verts.clone())];
    let c_bad_round = [
        Some(parent_edges.set_insert(e_bad_round).unwrap()),
        Some(child_verts),
    ];
    let c_bad_node = [
        Some(parent_edges),
        Some(parent_verts.set_insert(v_bad).unwrap()),
    ];
    for check in [&dag_check, &dag_check_linked] {
        assert!(check.eval_proved(&p_slots, nat));
        assert_eq!(
            check.eval_bool_incremental(&p_slots, &c_ok, nat),
            Some(true)
        );
        assert_eq!(
            check.eval_bool_incremental(&p_slots, &c_bad_round, nat),
            None
        );
        assert_eq!(
            check.eval_bool_incremental(&p_slots, &c_bad_node, nat),
            None
        );
    }
}

#[test]
fn incremental_func_set_and_nested_len_pass_and_catch_violation() {
    let nat = native();
    let nodes = vec![Value::model("n1"), Value::model("n2")];
    let seq_ok = Value::tuple([Value::int(1)]).unwrap();
    let seq_ok2 = Value::tuple([Value::int(1), Value::int(2)]).unwrap();
    let seq_too_long = Value::tuple([Value::int(1), Value::int(2), Value::int(3)]).unwrap();
    let seq_bad_elem = Value::tuple([Value::int(99)]).unwrap();

    let inner1 = Value::function([
        (Value::model("n1"), seq_ok.clone()),
        (Value::model("n2"), seq_ok),
    ])
    .unwrap();
    let inner2 = inner1.clone();
    let parent_net = Value::function([
        (Value::model("n1"), inner1.clone()),
        (Value::model("n2"), inner2),
    ])
    .unwrap();
    let child_inner_ok = nat.update_entry_at(&inner1, 1, seq_ok2);
    let child_net_ok = nat.update_entry_at(&parent_net, 0, child_inner_ok);
    let child_inner_bad_len = nat.update_entry_at(&inner1, 1, seq_too_long);
    let child_net_bad_len = nat.update_entry_at(&parent_net, 0, child_inner_bad_len);
    let child_inner_bad_elem = nat.update_entry_at(&inner1, 1, seq_bad_elem);
    let child_net_bad_elem = nat.update_entry_at(&parent_net, 0, child_inner_bad_elem);

    let func_check = FastInvCheck::SlotInFuncSet {
        slot: 0,
        domain: ConstFuncDomain::Finite(nodes.clone()),
        range: ConstSetSpec::FuncSet {
            domain: ConstFuncDomain::Finite(nodes.clone()),
            range: Box::new(ConstSetSpec::Seq(Box::new(ConstSetSpec::IntRange {
                lo: 0,
                hi: 10,
            }))),
        },
    };
    let len_check =
        FastInvCheck::ForAllNestedFuncLenLeConst(Box::new(super::ForAllNestedFuncLenLeSpec {
            slot: 0,
            dom_outer: nodes.clone(),
            dom_inner: nodes,
            bound: 2,
        }));

    let p = [Some(parent_net)];
    let c_ok = [Some(child_net_ok)];
    let c_bad_len = [Some(child_net_bad_len)];
    let c_bad_elem = [Some(child_net_bad_elem)];

    assert!(func_check.eval_proved(&p, nat));
    assert_eq!(func_check.eval_bool_incremental(&p, &c_ok, nat), Some(true));
    assert_eq!(func_check.eval_bool_incremental(&p, &c_bad_elem, nat), None);
    assert!(len_check.eval_proved(&p, nat));
    assert_eq!(len_check.eval_bool_incremental(&p, &c_ok, nat), Some(true));
    assert_eq!(len_check.eval_bool_incremental(&p, &c_bad_len, nat), None);
}

#[test]
fn one_pass_prefix_and_pair_field_and_flat_seq_checks() {
    let nat = native();
    let s0 = Value::tuple([]).unwrap();
    let s1 = Value::tuple([Value::int(1)]).unwrap();
    let s12 = Value::tuple([Value::int(1), Value::int(2)]).unwrap();
    let s13 = Value::tuple([Value::int(1), Value::int(3)]).unwrap();

    let compat = FastInvCheck::SlotSeqPrefixCompatible { left: 0, right: 1 };
    assert!(compat.eval_proved(&[Some(s1.clone()), Some(s12.clone())], nat));
    assert!(compat.eval_proved(&[Some(s12.clone()), Some(s12.clone())], nat));
    assert!(!compat.eval_proved(&[Some(s12.clone()), Some(s13.clone())], nat));
    assert!(!compat.eval_proved(&[Some(Value::int(1)), Some(Value::int(1))], nat));

    let contains = FastInvCheck::SlotSeqContainsConst {
        slot: 0,
        target: Value::int(2),
    };
    assert!(contains.eval_proved(&[Some(s12.clone())], nat));
    assert!(!contains.eval_proved(&[Some(s1.clone())], nat));
    assert!(!contains.eval_proved(&[Some(s0)], nat));

    let dom = vec![Value::model("n1"), Value::model("n2"), Value::model("n3")];
    let ok_fn = Value::function([
        (Value::model("n1"), s1.clone()),
        (Value::model("n2"), s12.clone()),
        (Value::model("n3"), s1),
    ])
    .unwrap();
    let bad_fn = Value::function([
        (Value::model("n1"), s12),
        (Value::model("n2"), s13),
        (Value::model("n3"), Value::tuple([]).unwrap()),
    ])
    .unwrap();
    let agree = FastInvCheck::ForAllPairFuncSeqPrefixCompatible(Box::new(
        super::ForAllPairFuncSeqPrefixSpec {
            slot: 0,
            domain: dom,
        },
    ));
    assert!(agree.eval_proved(&[Some(ok_fn)], nat));
    assert!(!agree.eval_proved(&[Some(bad_fn)], nat));

    let r1 = Value::record([("index", Value::int(1)), ("term", Value::int(2))]).unwrap();
    let r2 = Value::record([("index", Value::int(40)), ("term", Value::int(3))]).unwrap();
    let r1_conflict = Value::record([("index", Value::int(1)), ("term", Value::int(9))]).unwrap();
    let r_str = Value::record([("index", Value::string("a")), ("term", Value::int(1))]).unwrap();
    let committed =
        FastInvCheck::ForAllSetPairFieldImpliesFieldEq(Box::new(super::ForAllSetPairFieldSpec {
            slot: 0,
            key_field: Arc::from("index"),
            val_field: Arc::from("term"),
        }));
    assert!(committed.eval_proved(&[Some(Value::set([r1.clone(), r2]))], nat));
    assert!(!committed.eval_proved(&[Some(Value::set([r1, r1_conflict]))], nat));
    assert!(committed.eval_proved(&[Some(Value::set([r_str]))], nat));
}

#[test]
fn proved_not_in_normalized_set_hash_prefilter_preserves_soundness() {
    let nat = native();
    let p00 = Value::tuple([Value::int(0), Value::int(0)]).unwrap();
    let p01 = Value::tuple([Value::int(0), Value::int(1)]).unwrap();
    let p13 = Value::tuple([Value::int(1), Value::int(3)]).unwrap();
    let p14 = Value::tuple([Value::int(1), Value::int(4)]).unwrap();

    let piece_a = Value::set([p00, p01]);
    let piece_goal = Value::set([p13.clone(), p14.clone()]);
    let piece_goal_reordered = Value::set([p14, p13]);
    let empty = Value::set(Vec::<Value>::new());

    // Disjoint set of tuple-sets proves non-membership without error.
    let board_no_goal = Value::set([piece_a.clone(), empty.clone()]);
    assert!(proved_not_in_normalized_set(
        &board_no_goal,
        &piece_goal,
        nat
    ));

    // Extensional equality (different stored order) must return false.
    let board_with_goal = Value::set([piece_a.clone(), piece_goal_reordered]);
    assert!(!proved_not_in_normalized_set(
        &board_with_goal,
        &piece_goal,
        nat
    ));

    // Incomparable element in set must return false so Evaluator reports TLC error.
    let board_mixed = Value::set([piece_a.clone(), Value::int(7)]);
    assert!(!proved_not_in_normalized_set(
        &board_mixed,
        &piece_goal,
        nat
    ));

    // Incompatible nested set element shapes of matching cardinality must return false.
    let bool_pair_a = Value::tuple([Value::bool(true), Value::bool(true)]).unwrap();
    let bool_pair_b = Value::tuple([Value::bool(false), Value::bool(false)]).unwrap();
    let board_bad_nested = Value::set([piece_a, Value::set([bool_pair_a, bool_pair_b])]);
    assert!(!proved_not_in_normalized_set(
        &board_bad_nested,
        &piece_goal,
        nat
    ));

    // Empty set element present in set must return false.
    let set_with_empty = Value::set([empty.clone()]);
    assert!(!proved_not_in_normalized_set(&set_with_empty, &empty, nat));
}

#[test]
fn incremental_set_pair_and_func_prefix_checks_preserve_soundness() {
    let nat = native();
    let r1 = Value::record([("index", Value::int(1)), ("term", Value::int(2))]).unwrap();
    let r2 = Value::record([("index", Value::int(2)), ("term", Value::int(3))]).unwrap();
    let r3 = Value::record([("index", Value::int(3)), ("term", Value::int(3))]).unwrap();
    let r1_bad = Value::record([("index", Value::int(1)), ("term", Value::int(9))]).unwrap();

    let committed =
        FastInvCheck::ForAllSetPairFieldImpliesFieldEq(Box::new(super::ForAllSetPairFieldSpec {
            slot: 0,
            key_field: Arc::from("index"),
            val_field: Arc::from("term"),
        }));
    let parent_set = Value::set([r1, r2]);
    let child_ok = parent_set.set_insert_unique(r3).unwrap();
    let child_bad = parent_set.set_insert_unique(r1_bad).unwrap();
    assert!(committed.eval_proved_incremental(|_| Some(&parent_set), |_| Some(&child_ok), nat,));
    assert!(!committed.eval_proved_incremental(|_| Some(&parent_set), |_| Some(&child_bad), nat,));

    let dom = vec![Value::model("n1"), Value::model("n2")];
    let s1 = Value::tuple([Value::int(1)]).unwrap();
    let s12 = Value::tuple([Value::int(1), Value::int(2)]).unwrap();
    let s9 = Value::tuple([Value::int(9)]).unwrap();
    let parent_fn =
        Value::function([(dom[0].clone(), s1.clone()), (dom[1].clone(), s1.clone())]).unwrap();
    let child_fn_ok =
        Value::function([(dom[0].clone(), s12), (dom[1].clone(), s1.clone())]).unwrap();
    let child_fn_bad = Value::function([(dom[0].clone(), s9), (dom[1].clone(), s1)]).unwrap();
    let agree = FastInvCheck::ForAllPairFuncSeqPrefixCompatible(Box::new(
        super::ForAllPairFuncSeqPrefixSpec {
            slot: 0,
            domain: dom,
        },
    ));
    assert!(agree.eval_proved_incremental(|_| Some(&parent_fn), |_| Some(&child_fn_ok), nat,));
    assert!(!agree.eval_proved_incremental(|_| Some(&parent_fn), |_| Some(&child_fn_bad), nat,));
}
