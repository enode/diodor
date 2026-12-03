use std::ops::ControlFlow;

use diodor_syntax::module::{Declaration, parse_module};
use diodor_values::{Native, Value};

use super::*;
use crate::relation::{Event, Relation};
use crate::{Context, OperatorClosure, Parameter, StandardModule, ValueFrame};

fn load_env<'ast>(declarations: &'ast [Declaration<'static>]) -> Environment<'ast, 'static> {
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Tlc)
        .with_variables(["s"]);
    for decl in declarations {
        if let Declaration::Definition(def) = decl {
            let params: Vec<_> = def
                .parameters
                .iter()
                .map(|p| Parameter::Value(p.name.text))
                .collect();
            let params_slice: &'static [Parameter<'static>] = Box::leak(params.into_boxed_slice());
            env = env.with_operator(def.name.text, OperatorClosure::new(params_slice, &def.body));
        }
    }
    env
}

#[test]
fn large_exists_and_dynamic_exists_compile_with_sound_guard_hoisting() {
    let source = r"---- MODULE CompiledExistsTest ----
EXTENDS Naturals, TLC
VARIABLE s
Events == [a : 1..25, b : 1..25]
Observe(e) ==
  /\ ~s.sealed
  /\ e.a = 1 /\ e.b = 1
  /\ s' = [s EXCEPT !.count = @ + 1]
Tick ==
  LET next == [s EXCEPT !.count = @ + 10]
  IN /\ s' = next
Restart(x) ==
  /\ s.sealed
  /\ s' = [s EXCEPT !.count = x]
Next == (\E e \in Events : Observe(e)) \/ Tick \/ (\E x \in s.opts : Restart(x))
====";
    let module = parse_module(source).expect("parse module");
    let env = load_env(&module.declarations);
    let native = Native::utf16();
    let compiled = CompiledNext::compile(Invocation::Named("Next"), &env, native)
        .expect("Next should compile despite 625-element Events and dynamic s.opts");
    assert_eq!(compiled.actions.len(), 3);
    assert!(
        compiled.actions[0].leading_guard.is_some(),
        "~s.sealed should be hoisted out of large static Observe(e)"
    );
    assert!(
        matches!(compiled.actions[0].body, CompiledBody::ExistsDirect(_)),
        "large static Observe(e) should compile as ExistsDirect"
    );
    assert!(
        matches!(compiled.actions[1].body, CompiledBody::Direct { .. }),
        "LET-bodied Tick should compile as Direct"
    );
    assert!(
        compiled.actions[2].leading_guard.is_none(),
        "dynamic domain s.opts must not hoist guard"
    );
    assert!(
        matches!(compiled.actions[2].body, CompiledBody::ExistsDirect(_)),
        "dynamic Restart(x) should compile as ExistsDirect"
    );

    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    for (sealed, expected) in [(true, vec![10, 7]), (false, vec![1, 10])] {
        let state = ValueFrame::from([(
            "s".into(),
            Value::record([
                ("sealed", Value::bool(sealed)),
                ("count", Value::int(0)),
                ("opts", Value::set([Value::int(7)])),
            ])
            .unwrap(),
        )]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let mut compiled_counts = Vec::new();
        assert_eq!(
            relation
                .next_compiled(&compiled, ctx, |ev| {
                    if let Event::Candidate(cand) = ev {
                        compiled_counts.push(
                            native
                                .field(&cand.state["s"], "count")
                                .unwrap()
                                .as_int()
                                .unwrap(),
                        );
                    }
                    ControlFlow::<()>::Continue(())
                })
                .expect("next_compiled"),
            ControlFlow::Continue(())
        );
        let mut interp_counts = Vec::new();
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |ev| {
                    if let Event::Candidate(cand) = ev {
                        interp_counts.push(
                            native
                                .field(&cand.state["s"], "count")
                                .unwrap()
                                .as_int()
                                .unwrap(),
                        );
                    }
                    ControlFlow::<()>::Continue(())
                })
                .expect("next"),
            ControlFlow::Continue(())
        );
        assert_eq!(compiled_counts, expected);
        assert_eq!(compiled_counts, interp_counts);
    }
}

fn load_three_var_env<'ast>(
    declarations: &'ast [Declaration<'static>],
) -> Environment<'ast, 'static> {
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Tlc)
        .with_variables(["a", "b", "c"]);
    for decl in declarations {
        if let Declaration::Definition(def) = decl {
            let params: Vec<_> = def
                .parameters
                .iter()
                .map(|p| Parameter::Value(p.name.text))
                .collect();
            let params_slice: &'static [Parameter<'static>] = Box::leak(params.into_boxed_slice());
            env = env.with_operator(def.name.text, OperatorClosure::new(params_slice, &def.body));
        }
    }
    env
}

#[test]
fn direct_case_call_mixed_if_let_guard_and_multi_exists_match_interpreter() {
    let source = r"---- MODULE DirectCompilerFeatures ----
EXTENDS Naturals, TLC
VARIABLES a, b, c
AddA(k, v) == a' = [a EXCEPT ![k] = v]
Catch(x) ==
CASE x = 1 -> b' = 10
  [] x = 2 -> b' = 20
  [] OTHER -> UNCHANGED b
ResetFn ==
/\ a' = [k \in 1..2 |-> CASE k = 1 -> 0 [] OTHER -> 1]
/\ b' = CHOOSE m \in {1, 2} : m = 2
/\ c' = ([{1} -> {1, 2}] = [{1} -> {1, 2}])
MixedIf ==
/\ IF c THEN UNCHANGED b ELSE b' = 99
/\ UNCHANGED <<a, c>>
LetGuarded ==
LET nextB == b + 1
IN /\ c
   /\ b' = nextB
   /\ UNCHANGED <<a, c>>
CallAction ==
/\ AddA(1, b + 1)
/\ Catch(b)
/\ UNCHANGED c
MultiExists ==
\E x \in {1, 2}, y \in {b, b + 1} :
    /\ AddA(x, y)
    /\ UNCHANGED <<b, c>>
Next == ResetFn \/ MixedIf \/ LetGuarded \/ CallAction \/ MultiExists
====";
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations);
    let native = Native::utf16();
    let compiled =
        CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile Next");
    assert_eq!(compiled.actions.len(), 5);
    assert!(matches!(
        compiled.actions[0].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[1].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[2].body,
        CompiledBody::Direct { .. }
    ));
    assert!(compiled.actions[2].leading_guard.is_some());
    assert!(matches!(
        compiled.actions[3].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[4].body,
        CompiledBody::ExistsDirect(_)
    ));
    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    let init_a = Value::tuple([Value::int(0), Value::int(0)]).expect("tuple");
    for (b_val, c_val) in [(0, true), (1, false), (2, true)] {
        let state = ValueFrame::from([
            ("a".into(), init_a.clone()),
            ("b".into(), Value::int(b_val)),
            ("c".into(), Value::bool(c_val)),
        ]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let mut compiled_states = Vec::new();
        let mut interp_states = Vec::new();
        let collect = |out: &mut Vec<String>, ev: Event<'_, '_>| {
            if let Event::Candidate(cand) = ev {
                out.push(format!(
                    "{:?}|{:?}|{:?}",
                    cand.state["a"], cand.state["b"], cand.state["c"]
                ));
            }
            ControlFlow::<()>::Continue(())
        };
        assert_eq!(
            relation
                .next_compiled(&compiled, ctx, |ev| collect(&mut compiled_states, ev))
                .expect("next_compiled"),
            ControlFlow::Continue(())
        );
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |ev| collect(
                    &mut interp_states,
                    ev
                ))
                .expect("next"),
            ControlFlow::Continue(())
        );
        assert_eq!(compiled_states, interp_states);
    }
}

#[test]
fn direct_case_missing_arm_errors_like_interpreter() {
    let source = r"---- MODULE DirectCaseError ----
EXTENDS Naturals
VARIABLES a, b, c
NoOtherCase ==
/\ CASE b = 1 -> b' = 2
     [] b = 2 -> b' = 3
/\ UNCHANGED <<a, c>>
====";
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations);
    let native = Native::utf16();
    let compiled_case = CompiledNext::compile(Invocation::Named("NoOtherCase"), &env, native)
        .expect("compile NoOtherCase");
    assert!(matches!(
        compiled_case.actions[0].body,
        CompiledBody::Direct { .. }
    ));
    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    let bad_state = ValueFrame::from([
        ("a".into(), Value::int(0)),
        ("b".into(), Value::int(99)),
        ("c".into(), Value::bool(true)),
    ]);
    let ctx = Context::new(&env, &bad_state).with_next(&empty);
    let compiled_err = relation
        .next_compiled(&compiled_case, ctx, |_| ControlFlow::<()>::Continue(()))
        .expect_err("missing CASE arm must error");
    let interp_err = relation
        .next(Invocation::Named("NoOtherCase"), ctx, |_| {
            ControlFlow::<()>::Continue(())
        })
        .expect_err("interpreter missing CASE arm must error");
    assert_eq!(compiled_err.error.kind, crate::ErrorKind::NoCaseArm);
    assert_eq!(compiled_err.error.kind, interp_err.error.kind);
}

#[test]
fn subset_exists_hoists_pure_leading_guard_and_matches_interpreter() {
    let source = r#"---- MODULE CompiledSubsetHoist ----
EXTENDS Naturals, TLC
VARIABLE s
Artifacts == {"a", "b"}
Skips == {"none", "skip"}
Required(w) == {x \in Artifacts : x \in s.needed}
Compute(w, ok, kind) ==
  /\ s.phase = "running"
  /\ s' = [s EXCEPT !.count = @ + 1]
UnsafeCompute(ok) ==
  /\ s.phase = "running"
  /\ s' = [s EXCEPT !.count = @ + 1]
Next ==
  (\E ok \in SUBSET Required("w1"), kind \in Skips : Compute("w1", ok, kind))
  \/ (\E ok \in SUBSET s.maybe_set : UnsafeCompute(ok))
===="#;
    let Ok(module) = parse_module(source) else {
        panic!("parse module");
    };
    let env = load_env(&module.declarations);
    let native = Native::utf16();
    let Some(compiled) = CompiledNext::compile(Invocation::Named("Next"), &env, native) else {
        panic!("Next should compile");
    };
    assert_eq!(compiled.actions.len(), 2);
    assert!(
        compiled.actions[0].leading_guard.is_some(),
        "pure leading guard should hoist past SUBSET Required(w)"
    );
    assert!(
        compiled.actions[1].leading_guard.is_none(),
        "SUBSET s.maybe_set must NOT hoist because s.maybe_set is not statically proven a Set"
    );

    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    let maybe_set = Value::set([Value::int(1)]);
    let needed = Value::set([Value::string("a"), Value::string("b")]);
    for phase in ["idle", "running"] {
        let Ok(rec) = Value::record([
            ("phase", Value::string(phase)),
            ("count", Value::int(0)),
            ("needed", needed.clone()),
            ("maybe_set", maybe_set.clone()),
        ]) else {
            panic!("record");
        };
        let state = ValueFrame::from([("s".into(), rec)]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let mut compiled_count = 0_usize;
        let Ok(_) = relation.next_compiled(&compiled, ctx, |ev| {
            if matches!(ev, Event::Candidate(_)) {
                compiled_count += 1;
            }
            ControlFlow::<()>::Continue(())
        }) else {
            panic!("next_compiled");
        };
        let mut interp_count = 0_usize;
        let Ok(_) = relation.next(Invocation::Named("Next"), ctx, |ev| {
            if matches!(ev, Event::Candidate(_)) {
                interp_count += 1;
            }
            ControlFlow::<()>::Continue(())
        }) else {
            panic!("next");
        };
        assert_eq!(compiled_count, interp_count);
        assert_eq!(compiled_count, if phase == "running" { 10 } else { 0 });
    }
}

#[test]
fn outer_unchanged_peeling_send_message_and_guard_helper_match_interpreter() {
    let source = r"---- MODULE PeelingAndInlining ----
EXTENDS Naturals
VARIABLES a, b, c
SendMsg(m) == a' = a \cup {m}
CanStep(x, y) == b = x /\ c = y
PeeledStatic ==
/\ UNCHANGED <<b, c>>
/\ \E v \in {1, 2} : SendMsg([val |-> v])
PeeledDynamic ==
/\ UNCHANGED <<c>>
/\ \E m \in a, d \in {10, 20} :
    /\ b' = m.val + d
    /\ SendMsg([val |-> m.val + d])
GuardedHelper ==
/\ CanStep(0, TRUE)
/\ b' = 1
/\ UNCHANGED <<a, c>>
Next == PeeledStatic \/ PeeledDynamic \/ GuardedHelper
====";
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations);
    let native = Native::utf16();
    let compiled =
        CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile Next");
    // PeeledStatic unrolls into 2 Direct actions with UnionSingleton,
    // PeeledDynamic compiles to 1 ExistsDirect, GuardedHelper compiles to 1 Direct with fast guard.
    assert_eq!(compiled.actions.len(), 4);
    assert!(matches!(
        compiled.actions[0].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[1].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[2].body,
        CompiledBody::ExistsDirect(_)
    ));
    assert!(matches!(
        compiled.actions[3].body,
        CompiledBody::Direct { .. }
    ));
    assert!(
        compiled.actions[3]
            .leading_guard
            .as_ref()
            .is_some_and(|g| !g.kind.contains_expr()),
        "CanStep(0, TRUE) should expand to a fast guard"
    );
    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    let msg0 = Value::record([("val", Value::int(1))]).expect("rec");
    for (b_val, c_val) in [(0, true), (1, false)] {
        let state = ValueFrame::from([
            ("a".into(), Value::set([msg0.clone()])),
            ("b".into(), Value::int(b_val)),
            ("c".into(), Value::bool(c_val)),
        ]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let mut compiled_states = Vec::new();
        let mut interp_states = Vec::new();
        let collect = |out: &mut Vec<String>, ev: Event<'_, '_>| {
            if let Event::Candidate(cand) = ev {
                out.push(format!(
                    "{:?}|{:?}|{:?}",
                    cand.state["a"], cand.state["b"], cand.state["c"]
                ));
            }
            ControlFlow::<()>::Continue(())
        };
        assert_eq!(
            relation
                .next_compiled(&compiled, ctx, |ev| collect(&mut compiled_states, ev))
                .expect("next_compiled"),
            ControlFlow::Continue(())
        );
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |ev| collect(
                    &mut interp_states,
                    ev
                ))
                .expect("next"),
            ControlFlow::Continue(())
        );
        assert_eq!(compiled_states, interp_states);
    }
}

#[test]
fn const_record_in_slot_map_replace_and_subset_pruning_match_interpreter() {
    let source = r#"---- MODULE FastPathParity ----
EXTENDS Naturals, FiniteSets
VARIABLES a, b, c
Seats == 0..2
SendPrepared(p) == a' = a \cup {[kind |-> "prepared", from |-> p]}
StepPrepare ==
/\ b = 0
/\ SendPrepared(1)
/\ b' = 1
/\ UNCHANGED c
StepRecv ==
/\ [kind |-> "prepared", from |-> 1] \in a
/\ c' = [k \in Seats |-> IF c[k] = 1 THEN 9 ELSE c[k]]
/\ UNCHANGED <<a, b>>
StepSubset ==
/\ \E sub \in SUBSET {1, 2, 3} :
    /\ Cardinality(sub) >= 2
    /\ b' = Cardinality(sub)
    /\ UNCHANGED <<a, c>>
Next == StepPrepare \/ StepRecv \/ StepSubset
===="#;
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations).with_standard(StandardModule::FiniteSets);
    let native = Native::utf16();
    let compiled =
        CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile Next");
    assert_eq!(compiled.actions.len(), 3);
    assert!(matches!(
        compiled.actions[0].body,
        CompiledBody::Direct { .. }
    ));
    assert!(matches!(
        compiled.actions[1].body,
        CompiledBody::Direct { .. }
    ));
    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    let c_init = Value::function([
        (Value::int(0), Value::int(1)),
        (Value::int(1), Value::int(2)),
        (Value::int(2), Value::int(1)),
    ])
    .expect("func");
    let prep =
        Value::record([("kind", Value::string("prepared")), ("from", Value::int(1))]).expect("rec");
    for (a_val, b_val) in [(Value::empty_set(), 0), (Value::set([prep]), 1)] {
        let state = ValueFrame::from([
            ("a".into(), a_val),
            ("b".into(), Value::int(b_val)),
            ("c".into(), c_init.clone()),
        ]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let mut compiled_states = Vec::new();
        let mut interp_states = Vec::new();
        let collect = |out: &mut Vec<String>, ev: Event<'_, '_>| {
            if let Event::Candidate(cand) = ev {
                out.push(format!(
                    "{:?}|{:?}|{:?}",
                    cand.state["a"], cand.state["b"], cand.state["c"]
                ));
            }
            ControlFlow::<()>::Continue(())
        };
        assert_eq!(
            relation
                .next_compiled(&compiled, ctx, |ev| collect(&mut compiled_states, ev))
                .expect("next_compiled"),
            ControlFlow::Continue(())
        );
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |ev| collect(
                    &mut interp_states,
                    ev
                ))
                .expect("next"),
            ControlFlow::Continue(())
        );
        assert_eq!(compiled_states, interp_states);
    }
}

fn run_flat_seq_case(
    env: &Environment<'_, '_>,
    compiled: &CompiledNext<'_, '_>,
    relation: &Relation<'_>,
    idx: usize,
    (q_val, ack_val, clk): (Value, Value, i32),
) {
    let empty = ValueFrame::new();
    let state = ValueFrame::from([
        ("a".into(), q_val),
        ("b".into(), ack_val),
        ("c".into(), Value::int(clk)),
    ])
    .in_schema(&env.variables);
    let row = [u8::try_from(idx).unwrap_or(0); 3];
    let ctx = Context::new(env, &state)
        .with_next(&empty)
        .with_packed_row(77, &row);
    let (mut compiled_states, mut interp_states) = (Vec::new(), Vec::new());
    let collect = |out: &mut Vec<String>, ev: Event<'_, '_>| {
        if let Event::Candidate(cand) = ev {
            out.push(format!(
                "{:?}|{:?}|{:?}",
                cand.state["a"], cand.state["b"], cand.state["c"]
            ));
        }
        ControlFlow::<()>::Continue(())
    };
    assert_eq!(
        relation
            .next_compiled(compiled, ctx, |ev| collect(&mut compiled_states, ev))
            .expect("next_compiled"),
        ControlFlow::Continue(())
    );
    assert_eq!(
        relation
            .next(Invocation::Named("Next"), ctx, |ev| {
                collect(&mut interp_states, ev)
            })
            .expect("next"),
        ControlFlow::Continue(())
    );
    assert_eq!(compiled_states, interp_states);
}

#[test]
fn flat_seq_guards_rhs_and_dense_leading_guard_cache_match_interpreter() {
    let source = r#"---- MODULE FlatSeqAndDenseGuard ----
EXTENDS Naturals, Sequences
VARIABLES a, b, c
Proc == 1..2
ReqMsg(x) == [type |-> "req", clock |-> x]
StepSend ==
/\ Len(a) = 0
/\ a' = Append(a, ReqMsg(c))
/\ b' = {1}
/\ UNCHANGED c
StepRecvReq ==
/\ a # <<>>
/\ LET m == Head(a)
       k == m.clock
   IN  /\ m.type = "req"
       /\ a' = Tail(a)
       /\ c' = IF k > c THEN k + 1 ELSE c + 1
       /\ b' = b \ {1}
StepRecvAck ==
/\ Len(a) > 0
/\ Head(a).type = "ack"
/\ a' = Tail(a)
/\ UNCHANGED <<b, c>>
StepEnter ==
/\ b = Proc
/\ \A p \in Proc \ {1} : c >= p
/\ c' = c + 1
/\ UNCHANGED <<a, b>>
StepDense ==
/\ (IF c = 1 THEN {1, 2} ELSE {1}) = Proc
/\ c' = c + 1
/\ UNCHANGED <<a, b>>
Next == StepSend \/ StepRecvReq \/ StepRecvAck \/ StepEnter \/ StepDense
===="#;
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations).with_standard(StandardModule::Sequences);
    let native = Native::utf16();
    let compiled =
        CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile Next");
    assert!(compiled.dense_guard_count >= 1);
    let relation = Relation::new(native);
    let req = Value::record([("type", Value::string("req")), ("clock", Value::int(2))]).expect("r");
    let ack = Value::record([("type", Value::string("ack")), ("clock", Value::int(0))]).expect("a");
    let cases = [
        (Value::tuple([]).expect("t"), Value::empty_set(), 1),
        (
            Value::tuple([req]).expect("t"),
            Value::set([Value::int(1)]),
            1,
        ),
        (
            Value::tuple([ack]).expect("t"),
            Value::set([Value::int(1), Value::int(2)]),
            2,
        ),
    ];
    for (idx, triple) in cases.into_iter().enumerate() {
        run_flat_seq_case(&env, &compiled, &relation, idx, triple);
    }
    crate::clear_worker_caches();
}

#[test]
fn speculate_multi_vm_handles_multiple_disjuncts_stutters_and_overflow() {
    let source = r"---- MODULE MultiSpecVm ----
EXTENDS Naturals
VARIABLES a, b, c
vars == <<a, b, c>>
IncA == /\ a < 3 /\ a' = a + 1 /\ UNCHANGED <<b, c>>
IncB == /\ b < 2 /\ b' = b + 1 /\ UNCHANGED <<a, c>>
Stutter == /\ a' = a /\ b' = b /\ c' = c
ManyC == /\ c = 0 /\ \E k \in 1..5 : c' = k /\ UNCHANGED <<a, b>>
Act2 == IncA \/ IncB \/ Stutter
ActOverflow == IncA \/ ManyC
====";
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations);
    let native = Native::utf16();
    let compiled2 =
        CompiledNext::compile(Invocation::Named("Act2"), &env, native).expect("compile Act2");
    assert!(compiled2.actions.len() > 1);
    let compiled_ov = CompiledNext::compile(Invocation::Named("ActOverflow"), &env, native)
        .expect("compile ActOverflow");
    assert!(compiled_ov.actions.len() > 1);
    let relation = Relation::new(native);
    let vars_expr = diodor_syntax::parse_expression("<<a, b, c>>").expect("vars");

    // Disabled (only Stutter fires -> all vars unchanged -> Disabled).
    let s_dis = ValueFrame::from([
        ("a".into(), Value::int(3)),
        ("b".into(), Value::int(2)),
        ("c".into(), Value::int(0)),
    ])
    .in_schema(&env.variables);
    let w_dis = relation
        .speculate_direct_witness(&compiled2, &vars_expr, true, Context::new(&env, &s_dis))
        .expect("disabled");
    assert!(matches!(w_dis, crate::AngleWitness::Disabled));

    // Unique (only IncA fires).
    let s_uniq = ValueFrame::from([
        ("a".into(), Value::int(1)),
        ("b".into(), Value::int(2)),
        ("c".into(), Value::int(0)),
    ])
    .in_schema(&env.variables);
    let w_uniq = relation
        .speculate_direct_witness(&compiled2, &vars_expr, true, Context::new(&env, &s_uniq))
        .expect("unique");
    assert!(matches!(w_uniq, crate::AngleWitness::Unique(_)));

    // Small (both IncA and IncB fire, Stutter is skipped).
    let s_small = ValueFrame::from([
        ("a".into(), Value::int(1)),
        ("b".into(), Value::int(0)),
        ("c".into(), Value::int(0)),
    ])
    .in_schema(&env.variables);
    let w_small = relation
        .speculate_direct_witness(&compiled2, &vars_expr, true, Context::new(&env, &s_small))
        .expect("small");
    assert!(matches!(w_small, crate::AngleWitness::Small(ref t) if t.len() == 2));

    // Overflow (> 4 targets -> Enabled).
    let w_ov = relation
        .speculate_direct_witness(&compiled_ov, &vars_expr, true, Context::new(&env, &s_small))
        .expect("overflow");
    assert!(matches!(w_ov, crate::AngleWitness::Enabled));
    crate::clear_worker_caches();
}

#[test]
fn model_value_and_or_guard_slot_fast_dispatch_matches_interpreter() {
    let source = "---- MODULE ModelTrigger ----
CONSTANTS S1, S2, Leader, Follower, NoneVal, V1, V2
VARIABLES state, cval, out
Next ==
    \\/ (state[S1] = Leader /\\ out' = 1 /\\ UNCHANGED <<state, cval>>)
    \\/ (state[S1] = Follower /\\ out' = 2 /\\ UNCHANGED <<state, cval>>)
    \\/ (state[S2] # Leader /\\ out' = 3 /\\ UNCHANGED <<state, cval>>)
    \\/ ((cval = NoneVal \\/ cval = V1) /\\ out' = 4 /\\ UNCHANGED <<state, cval>>)
====";
    let module = parse_module(source).expect("parse module");
    let mut env = Environment::default().with_variables(["state", "cval", "out"]);
    for name in ["S1", "S2", "Leader", "Follower", "NoneVal", "V1", "V2"] {
        env.cache_value(name.to_owned(), Value::model(name));
    }
    for decl in &module.declarations {
        if let Declaration::Definition(def) = decl {
            env = env.with_operator(def.name.text, OperatorClosure::new(&[], &def.body));
        }
    }
    let native = Native::utf16();
    let compiled =
        CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile Next");
    assert!(
        compiled.all_guards_direct,
        "expected model-value IndexScalar + Or Scalar guards to be direct"
    );

    let s1 = Value::model("S1");
    let s2 = Value::model("S2");
    let leader = Value::model("Leader");
    let follower = Value::model("Follower");
    let states = [
        (
            Value::function([(s1.clone(), leader.clone()), (s2.clone(), follower.clone())])
                .expect("fn1"),
            Value::model("NoneVal"),
        ),
        (
            Value::function([(s1.clone(), follower.clone()), (s2.clone(), leader)]).expect("fn2"),
            Value::model("V2"),
        ),
        (
            Value::function([(s1, follower), (s2, Value::model("V1"))]).expect("fn3"),
            Value::model("V1"),
        ),
    ];

    let empty = ValueFrame::new();
    let relation = Relation::new(native);
    for (st_fn, cv) in states {
        let current = ValueFrame::from([
            ("state".into(), st_fn),
            ("cval".into(), cv),
            ("out".into(), Value::int(0)),
        ])
        .in_schema(&env.variables);
        let ctx = Context::new(&env, &current).with_next(&empty);
        let mut expected = Vec::new();
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |ev| {
                    if let Event::Candidate(cand) = ev {
                        expected.push(cand.state["out"].clone());
                    }
                    ControlFlow::<()>::Continue(())
                })
                .expect("interpreter"),
            ControlFlow::Continue(())
        );
        let mut got = Vec::new();
        assert_eq!(
            relation
                .next_compiled(&compiled, ctx, |ev| {
                    if let Event::Candidate(cand) = ev {
                        got.push(cand.state["out"].clone());
                    }
                    ControlFlow::<()>::Continue(())
                })
                .expect("compiled"),
            ControlFlow::Continue(())
        );
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!(a.same_representation(b));
        }
    }
    crate::clear_worker_caches();
}

#[test]
fn packed_leading_guard_adaptation_keeps_multi_slot_packed_and_adapts_dense_overflow() {
    let source = r"---- MODULE PackedGuardAdapt ----
EXTENDS Naturals
VARIABLES a, b, c
TwoSlot == /\ ~(\A x \in a : x # b) /\ c' = c + 1 /\ UNCHANGED <<a, b>>
OneSlot == /\ ~(\A x \in a : x <= 1000) /\ c' = c + 2 /\ UNCHANGED <<a, b>>
Other == /\ c = 999 /\ a' \in SUBSET a /\ UNCHANGED <<b, c>>
Next == TwoSlot \/ OneSlot \/ Other
====";
    let module = parse_module(source).expect("parse module");
    let env = load_three_var_env(&module.declarations);
    let native = Native::utf16();
    let compiled = CompiledNext::compile(Invocation::Named("Next"), &env, native).expect("compile");
    let find_guard_id = |n: usize| {
        let act = compiled
            .actions
            .iter()
            .find(|a| {
                a.leading_guard_cache
                    .as_ref()
                    .is_some_and(|s| s.read_slots.len() == n)
            })
            .expect("leading guard action");
        assert!(act.leading_guard_vm.is_some());
        assert_eq!(act.dense_guard_idx.is_some(), n == 1);
        act.leading_guard_cache.as_ref().expect("spec").action_id
    };
    let (two_id, one_id) = (find_guard_id(2), find_guard_id(1));
    crate::clear_worker_caches();
    let relation = Relation::new(native);
    let empty = ValueFrame::new();
    let mk_state = |i: i32| {
        ValueFrame::from([
            ("a".into(), Value::set([Value::int(i), Value::int(i + 1)])),
            ("b".into(), Value::int(i)),
            ("c".into(), Value::int(0)),
        ])
        .in_schema(&env.variables)
    };
    for i in 0_i32..140 {
        let state = mk_state(i);
        let row = [
            u16::try_from(5000 + i).expect("u16"),
            u16::try_from(i).expect("u16"),
            0,
        ];
        let ctx = Context::new(&env, &state)
            .with_next(&empty)
            .with_packed_row_u16(91, &row);
        let mut count = 0_usize;
        assert_eq!(
            relation
                .next_compiled_delta(&compiled, ctx, |ev| {
                    count += usize::from(matches!(ev, crate::relation::DirectEvent::Delta { .. }));
                    ControlFlow::<()>::Continue(())
                })
                .expect("compiled"),
            ControlFlow::Continue(())
        );
        assert_eq!(count, 1);
    }
    crate::worker_caches::with(|caches| {
        assert!(super::super::direct_cache::should_use_unpacked_cache_in(
            caches, two_id
        ));
        assert!(!super::super::direct_cache::should_use_unpacked_cache_in(
            caches, one_id
        ));
    });
    let (last_state, last_row) = (mk_state(139), [5139_u16, 139_u16, 0_u16]);
    let ctx = Context::new(&env, &last_state)
        .with_next(&empty)
        .with_packed_row_u16(91, &last_row);
    assert_delta_c_parity(
        &relation,
        &compiled,
        ctx,
        env.variables.slot("c").expect("c"),
    );
    crate::clear_worker_caches();
}

fn assert_delta_c_parity<'ast, 'src>(
    relation: &Relation<'_>,
    compiled: &CompiledNext<'ast, 'src>,
    ctx: Context<'_, 'ast, 'src>,
    c_slot: usize,
) {
    let (mut got, mut expected) = (Vec::new(), Vec::new());
    assert_eq!(
        relation
            .next_compiled_delta(compiled, ctx, |ev| {
                if let crate::relation::DirectEvent::Delta { updates, .. } = ev
                    && let Some((_, val)) = updates.iter().find(|&&(s, _)| s == c_slot)
                {
                    got.push(val.clone());
                }
                ControlFlow::<()>::Continue(())
            })
            .expect("compiled repeat"),
        ControlFlow::Continue(())
    );
    assert_eq!(
        relation
            .next(Invocation::Named("Next"), ctx, |ev| {
                if let Event::Candidate(cand) = ev {
                    expected.push(cand.state["c"].clone());
                }
                ControlFlow::<()>::Continue(())
            })
            .expect("interp repeat"),
        ControlFlow::Continue(())
    );
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected.iter()) {
        assert!(a.same_representation(b));
    }
}
