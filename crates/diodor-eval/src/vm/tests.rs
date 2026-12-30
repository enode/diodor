//! Unit and differential parity tests for the Tier 2 register bytecode VM.

use std::sync::Arc;

use diodor_syntax::module::{Declaration, parse_module};
use diodor_syntax::parse_expression;
use diodor_values::{Native, Value, equal_value};

use crate::environment::{Binding, Environment, OperatorClosure, Parameter, Scope};
use crate::{Context, Evaluator, StandardModule, ValueFrame};

use super::ir::Instr;
use super::{compile_expr, compile_predicate, eval_bool, eval_bool_by, eval_value};

fn base_env<'ast>() -> Environment<'ast, 'static> {
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["x", "y", "s", "f", "r", "log", "msgs"]);
    env.cache_value(
        "Server".to_owned(),
        Value::set([Value::model("s1"), Value::model("s2"), Value::model("s3")]),
    );
    env
}

fn make_frame(env: &Environment<'_, '_>, pairs: &[(&str, Value)]) -> ValueFrame {
    let mut frame = ValueFrame::new().in_schema(&env.variables);
    if let Some(slots) = frame.compact_slots_mut() {
        for (name, val) in pairs {
            if let Some(slot) = env.variables.slot(name) {
                slots[slot] = Some(val.clone());
            }
        }
    }
    frame
}

fn assert_pred_parity(
    expr_src: &str,
    env: &Environment<'_, '_>,
    cur: &ValueFrame,
    next: Option<&ValueFrame>,
    must_complete: bool,
) {
    let expr = parse_expression(expr_src).expect("parse expr");
    let native = Native::utf16();
    let prog = compile_predicate(&expr, env, &Scope::default(), native, next.is_some());
    if must_complete {
        assert!(prog.is_some(), "expected VM to compile: {expr_src}");
    }
    let mut evaluator = Evaluator::new(native);
    let mut ctx = Context::new(env, cur);
    if let Some(n) = next {
        ctx = ctx.with_next(n);
    }
    let expected = evaluator.predicate(&expr, ctx);
    if let Some(prog) = prog {
        let cur_slots = cur.compact_slots().expect("cur slots");
        let next_slots = next.and_then(ValueFrame::compact_slots);
        let got = eval_bool(&prog, cur_slots, next_slots, native);
        if must_complete {
            assert!(
                got.is_some(),
                "expected VM completion without deopt: {expr_src}"
            );
        }
        if let Some(vm_bool) = got {
            let eval_bool_res = expected.expect("VM succeeded where Evaluator errored");
            assert_eq!(vm_bool, eval_bool_res, "bool mismatch for: {expr_src}");
        } else {
            // Deopt is always sound (both Ok and Err are valid fallback outcomes).
            drop(expected);
        }
    }
}

fn assert_val_parity(
    expr_src: &str,
    env: &Environment<'_, '_>,
    cur: &ValueFrame,
    next: Option<&ValueFrame>,
    must_complete: bool,
) {
    let expr = parse_expression(expr_src).expect("parse expr");
    let native = Native::utf16();
    let prog = compile_expr(&expr, env, &Scope::default(), native, next.is_some());
    if must_complete {
        assert!(prog.is_some(), "expected VM to compile: {expr_src}");
    }
    let mut evaluator = Evaluator::new(native);
    let mut ctx = Context::new(env, cur);
    if let Some(n) = next {
        ctx = ctx.with_next(n);
    }
    let expected = evaluator.evaluate(&expr, ctx);
    if let Some(prog) = prog {
        let cur_slots = cur.compact_slots().expect("cur slots");
        let next_slots = next.and_then(ValueFrame::compact_slots);
        let got = eval_value(&prog, cur_slots, next_slots, native);
        if must_complete {
            assert!(
                got.is_some(),
                "expected VM completion without deopt: {expr_src}"
            );
        }
        if let Some(vm_val) = got {
            let eval_val = expected.expect("VM succeeded where Evaluator errored");
            assert!(
                equal_value(&vm_val, &eval_val),
                "value mismatch for {expr_src}: vm={vm_val:?} eval={eval_val:?}"
            );
        }
    }
}

#[test]
fn instr_fits_in_eight_bytes() {
    assert!(size_of::<Instr>() <= 8);
}

#[test]
fn scalar_arith_cmp_and_deopt_edge_cases() {
    let env = base_env();
    let cur = make_frame(
        &env,
        &[
            ("x", Value::int(7)),
            ("y", Value::int(0)),
            ("s", Value::int(i32::MAX)),
            ("f", Value::int(-7)),
            ("r", Value::model("a_1")),
            ("log", Value::model("b_1")),
            ("msgs", Value::string("hello")),
        ],
    );
    assert_pred_parity(
        "x + 3 = 10 /\\ x - 2 = 5 /\\ x * 3 = 21",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity("(-7) \\div 3 = -3 /\\ (-7) % 3 = 2", &env, &cur, None, true);
    assert_pred_parity(
        "f \\div 3 = -3 /\\ f % 3 = 2 /\\ -x = -7",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "x \\in 1..10 /\\ ~(x \\in 8..10) /\\ ~(x \\in 5..3)",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity("FALSE => (x \\div y = 0)", &env, &cur, None, true);
    assert_pred_parity("(y = 0) \\/ (x \\div y = 0)", &env, &cur, None, true);
    assert_pred_parity("(y # 0) /\\ (x \\div y = 0)", &env, &cur, None, true);
    // Overflow, div-by-0, mod-by-0, ModelTypeMismatch, heterogeneous = must deopt!
    for err_expr in [
        "s + 1 = 0",
        "x \\div y = 0",
        "x % y = 0",
        "x % (-2) = 0",
        "r = log",
        "x = msgs",
    ] {
        let expr = parse_expression(err_expr).expect("parse");
        let prog = compile_predicate(&expr, &env, &Scope::default(), Native::utf16(), false)
            .expect("compile");
        let slots = cur.compact_slots().expect("slots");
        assert!(
            eval_bool(&prog, slots, None, Native::utf16()).is_none(),
            "must deopt on TLC error: {err_expr}"
        );
    }
}

#[test]
fn bitset_quorum_filter_and_quantifier_fusion() {
    let src = r#"---- MODULE QuorumTest ----
EXTENDS Naturals, FiniteSets, Sequences
CONSTANTS Server
VARIABLES s, msgs
Quorum == {sub \in SUBSET Server : Cardinality(sub) * 2 > Cardinality(Server)}
p2a == {m \in msgs : m.type = "P2a"}
TestQuorum == s \in Quorum
TestSubset == s \subseteq {n \in Server : n # "never"}
TestFusedForAll == \A m \in p2a : m.val >= 1
TestFusedExists == \E m \in p2a : m.val = 2
TestFusedCard == Cardinality({m \in msgs : m.type = "P2a"}) = 2
====
"#;
    let module = parse_module(src).expect("parse");
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::FiniteSets)
        .with_standard(StandardModule::Sequences)
        .with_variables(["s", "msgs"]);
    env.cache_value(
        "Server".to_owned(),
        Value::set([Value::model("s1"), Value::model("s2"), Value::model("s3")]),
    );
    for decl in &module.declarations {
        if let Declaration::Definition(def) = decl {
            let params: Vec<_> = def
                .parameters
                .iter()
                .map(|p| Parameter::Value(p.name.text))
                .collect();
            let params_slice: &'static [Parameter<'static>] = Box::leak(params.into_boxed_slice());
            let body: &'static diodor_syntax::Expr<'static> = Box::leak(Box::new(def.body.clone()));
            env = env.with_operator(def.name.text, OperatorClosure::new(params_slice, body));
        }
    }
    let m1 = Value::record([("type", Value::string("P2a")), ("val", Value::int(1))]).expect("rec");
    let m2 = Value::record([("type", Value::string("P2a")), ("val", Value::int(2))]).expect("rec");
    let m3 = Value::record([("type", Value::string("P2b")), ("val", Value::int(0))]).expect("rec");
    let cur = make_frame(
        &env,
        &[
            ("s", Value::set([Value::model("s1"), Value::model("s2")])),
            ("msgs", Value::set([m1, m2, m3])),
        ],
    );
    assert_pred_parity("TestQuorum", &env, &cur, None, true);
    assert_pred_parity("TestFusedForAll", &env, &cur, None, true);
    assert_pred_parity("TestFusedExists", &env, &cur, None, true);
    assert_pred_parity("TestFusedCard", &env, &cur, None, true);

    // Also verify eval_bool_by (lazy PackedRows path)
    let expr = parse_expression("TestQuorum").expect("parse");
    let prog =
        compile_predicate(&expr, &env, &Scope::default(), Native::utf16(), false).expect("compile");
    let slots = cur.compact_slots().expect("slots");
    assert_eq!(
        eval_bool_by(
            &prog,
            |i| slots.get(i).and_then(Option::as_ref),
            Native::utf16()
        ),
        Some(true)
    );
}

fn make_compound_frames(env: &Environment<'_, '_>) -> (ValueFrame, ValueFrame) {
    let rec = Value::record([
        ("a", Value::int(1)),
        (
            "elems",
            Value::tuple([Value::int(10), Value::int(20), Value::int(30)]).expect("tup"),
        ),
    ])
    .expect("rec");
    let nested_fn = Value::function([
        (
            Value::int(1),
            Value::function([
                (Value::int(1), Value::int(5)),
                (Value::int(2), Value::int(6)),
            ])
            .expect("fn"),
        ),
        (
            Value::int(2),
            Value::function([
                (Value::int(1), Value::int(7)),
                (Value::int(2), Value::int(8)),
            ])
            .expect("fn"),
        ),
    ])
    .expect("fn");
    let cur = make_frame(
        env,
        &[
            ("x", Value::int(2)),
            ("y", Value::int(3)),
            (
                "s",
                Value::set([Value::int(3), Value::int(1), Value::int(2)]),
            ),
            ("f", nested_fn),
            ("r", rec.clone()),
            (
                "log",
                Value::tuple([
                    Value::record([("term", Value::int(1)), ("v", Value::int(1))]).expect("rec"),
                    Value::record([("term", Value::int(2)), ("v", Value::int(2))]).expect("rec"),
                ])
                .expect("tup"),
            ),
            ("msgs", Value::empty_set()),
        ],
    );
    let nxt = make_frame(
        env,
        &[
            ("x", Value::int(5)),
            ("y", Value::int(3)),
            (
                "s",
                Value::set([Value::int(3), Value::int(1), Value::int(2)]),
            ),
            (
                "f",
                cur.compact_slots().expect("s")[env.variables.slot("f").expect("f")]
                    .clone()
                    .expect("v"),
            ),
            ("r", rec),
            (
                "log",
                cur.compact_slots().expect("s")[env.variables.slot("log").expect("l")]
                    .clone()
                    .expect("v"),
            ),
            ("msgs", Value::empty_set()),
        ],
    );
    (cur, nxt)
}

#[test]
fn compound_except_choose_sequences_and_primed_let() {
    let env = base_env();
    let (cur, nxt) = make_compound_frames(&env);

    assert_val_parity("[r EXCEPT !.a = @ + 10]", &env, &cur, None, true);
    assert_val_parity("[r EXCEPT !.elems[2] = 99]", &env, &cur, None, true);
    assert_val_parity(
        "[f EXCEPT ![1][2] = @ + 100, ![2][1] = 0]",
        &env,
        &cur,
        None,
        true,
    );
    assert_val_parity(
        "CHOOSE z \\in s : \\A w \\in s : z <= w",
        &env,
        &cur,
        None,
        true,
    );
    assert_val_parity("SubSeq(r.elems, 2, 3) \\o <<40>>", &env, &cur, None, true);
    assert_val_parity("Append(Tail(r.elems), 99)", &env, &cur, None, true);
    assert_val_parity(
        "[i \\in 1..Len(log) |-> log[i].term]",
        &env,
        &cur,
        None,
        true,
    );
    assert_val_parity(
        "msgs \\union {[term |-> log[i].term, idx |-> i] : i \\in DOMAIN log}",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "LET t == x + 1 IN t = 3 /\\ t' = 6 /\\ UNCHANGED <<y, s>>",
        &env,
        &cur,
        Some(&nxt),
        true,
    );

    // Empty CHOOSE must deopt!
    let empty_choose = parse_expression("CHOOSE z \\in s : z > 100").expect("parse");
    let prog = compile_expr(
        &empty_choose,
        &env,
        &Scope::default(),
        Native::utf16(),
        false,
    )
    .expect("compile");
    assert!(
        eval_value(
            &prog,
            cur.compact_slots().expect("slots"),
            None,
            Native::utf16()
        )
        .is_none()
    );

    // Ensure Arc import is exercised cleanly with shared pool IDs.
    assert!(Arc::ptr_eq(&prog.shared, &prog.shared));
}

#[test]
fn slice2_hoisted_quant_explicit_interval_fn_and_set_ops() {
    let env = base_env();
    let (cur, _) = make_compound_frames(&env);

    // Hoisted 2-variable quantifiers (`~(P(a) /\ Q(b))`, `P(a) => Q(b)`, `P(a) /\ Q(b)`).
    assert_pred_parity(
        "\\A a, b \\in {1, 2, 3} : ~(a = 2 /\\ b = 4)",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "\\A a, b \\in {1, 2, 3} : ~(a = 2 /\\ b = 3)",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "\\A a, b \\in {1, 2, 3} : (a = 2) => (b > 0)",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "\\E a, b \\in {1, 2, 3} : a = 2 /\\ b = 3",
        &env,
        &cur,
        None,
        true,
    );

    // Zero-clone set union singleton & remove elem, plus explicit-key interval function.
    assert_val_parity("s \\union {9}", &env, &cur, None, true);
    assert_val_parity("s \\ {2}", &env, &cur, None, true);
    let interval_fn = parse_expression("[i \\in 1..Len(log) |-> log[i].term]").expect("parse");
    let prog = compile_expr(
        &interval_fn,
        &env,
        &Scope::default(),
        Native::utf16(),
        false,
    )
    .expect("compile");
    let val = eval_value(
        &prog,
        cur.compact_slots().expect("slots"),
        None,
        Native::utf16(),
    )
    .expect("eval");
    assert_eq!(val.kind(), diodor_values::Kind::Function);
}

fn hoist_test_env() -> Environment<'static, 'static> {
    let source = r"
---- MODULE HoistTest ----
EXTENDS Naturals, Sequences
CONSTANT Symbols, ArbitrarySymbol, MaxOffset, BuffSz
VARIABLE dirty, length, curr, lo, buff
SymbolOrArbitrary == Symbols \union {ArbitrarySymbol}
Min(a, b) == IF a <= b THEN a ELSE b
Max(a, b) == IF a <= b THEN b ELSE a
Array(T, len) == [elems: [1..len -> T]]
ArrayOfAnyLength(T) == [elems: Seq(T)]
ArrayLen(a) == Len(a.elems)
ArrayGet(a, i) == a.elems[i + 1]
ArraySet(a, i, x) == [a EXCEPT !.elems[i + 1] = x]
ArraySlice(a, s, e) == [elems |-> SubSeq(a.elems, s + 1, e)]
ArrayConcat(a1, a2) == [elems |-> a1.elems \o a2.elems]
Inv2 == lo <= curr /\ curr < lo + BuffSz
WriteAtMost(data) ==
    LET numW == Min(ArrayLen(data), lo + BuffSz - curr)
        buffOff == curr - lo
    IN
    /\ Inv2
    /\ curr + numW <= MaxOffset
    /\ buff' = ArrayConcat(ArrayConcat(
            ArraySlice(buff, 0, buffOff),
            ArraySlice(data, 0, numW)),
            ArraySlice(buff, buffOff + numW, ArrayLen(buff)))
    /\ dirty' = TRUE
    /\ curr' = curr + numW
    /\ length' = Max(length, curr')
    /\ UNCHANGED <<lo>>
Read(data) ==
    LET numR == Min(lo + BuffSz, length) - curr IN
    /\ Inv2
    /\ numR >= 0
    /\ LET numToRead == Min(ArrayLen(data), numR)
           buffOff == curr - lo
       IN
        /\ data = ArraySlice(buff, buffOff, buffOff + numToRead)
        /\ curr' = curr + numToRead
    /\ UNCHANGED <<buff, dirty, length, lo>>
Write1(byte) ==
    /\ curr + 1 <= MaxOffset
    /\ Inv2
    /\ buff' = ArraySet(buff, curr - lo, byte)
    /\ curr' = curr + 1
    /\ dirty' = TRUE
    /\ length' = Max(length, curr')
    /\ UNCHANGED <<lo>>
Read1(byte) ==
    /\ Inv2
    /\ curr < length
    /\ byte = ArrayGet(buff, curr - lo)
    /\ curr' = curr + 1
    /\ UNCHANGED <<buff, dirty, length, lo>>
====
";
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Sequences)
        .with_variables(["dirty", "length", "curr", "lo", "buff"]);
    env.cache_value(
        "Symbols".to_owned(),
        Value::set([Value::model("A"), Value::model("B")]),
    );
    env.cache_value(
        "ArbitrarySymbol".to_owned(),
        Value::model("ArbitrarySymbol"),
    );
    env.cache_value("MaxOffset".to_owned(), Value::int(3));
    env.cache_value("BuffSz".to_owned(), Value::int(2));
    load_module_ops(source, env)
}

fn hoist_test_frames(
    env: &Environment<'_, '_>,
) -> (ValueFrame, ValueFrame, ValueFrame, ValueFrame) {
    let sym_a = Value::model("A");
    let sym_b = Value::model("B");
    let buff_rec = |x: Value, y: Value| {
        Value::record([("elems", Value::tuple([x, y]).expect("tup"))]).expect("rec")
    };
    let mk = |dirty, curr, x, y| {
        make_frame(
            env,
            &[
                ("dirty", Value::bool(dirty)),
                ("length", Value::int(2)),
                ("curr", Value::int(curr)),
                ("lo", Value::int(0)),
                ("buff", buff_rec(x, y)),
            ],
        )
    };
    (
        mk(false, 0, sym_a.clone(), sym_b.clone()),
        mk(false, 1, sym_a.clone(), sym_b.clone()),
        mk(true, 2, sym_b, sym_a),
        mk(false, 1, Value::int(1), Value::int(2)),
    )
}

#[test]
fn type_sets_param_tables_and_hoisted_quant_parity() {
    let env = hoist_test_env();
    let (cur, nxt_non_write, nxt_write, bad_nxt) = hoist_test_frames(&env);

    assert_pred_parity(
        "buff \\in Array(SymbolOrArbitrary, BuffSz)",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity(
        "buff \\in ArrayOfAnyLength(SymbolOrArbitrary)",
        &env,
        &cur,
        None,
        true,
    );

    for (label, text, expect_table) in [
        (
            "WriteAtMost",
            "\\A len \\in 1..MaxOffset : \\A data \\in Array(SymbolOrArbitrary, len) : WriteAtMost(data) => TRUE",
            true,
        ),
        (
            "Read",
            "\\A len \\in 1..MaxOffset : \\A data \\in Array(SymbolOrArbitrary, len) : Read(data) => TRUE",
            // Algebraic witness narrowing collapses `data = ArraySlice(...)` without a table loop.
            false,
        ),
        (
            "Write1",
            "\\A byte \\in SymbolOrArbitrary : Write1(byte) => TRUE",
            false,
        ),
        (
            "Read1",
            "\\A byte \\in SymbolOrArbitrary : Read1(byte) => TRUE",
            false,
        ),
    ] {
        let expr = parse_expression(text).expect("parse");
        let prog = compile_predicate(&expr, &env, &Scope::default(), Native::utf16(), true)
            .unwrap_or_else(|| panic!("{label} failed to compile"));
        assert!(
            prog.code
                .iter()
                .any(|i| matches!(i, Instr::CheckRefShape { .. })),
            "{label} did NOT emit CheckRefShape"
        );
        assert_eq!(
            !prog.const_domain_tables.is_empty(),
            expect_table,
            "{label}"
        );
        if label == "WriteAtMost" {
            assert!(
                prog.code
                    .iter()
                    .any(|i| matches!(i, Instr::RefSeqSliceEq { .. })),
                "WriteAtMost did NOT emit RefSeqSliceEq"
            );
        }
        assert_pred_parity(text, &env, &cur, Some(&nxt_non_write), true);
        assert_pred_parity(text, &env, &cur, Some(&nxt_write), true);
    }

    let expr = parse_expression(
        "\\A len \\in 1..MaxOffset : \\A data \\in Array(SymbolOrArbitrary, len) : WriteAtMost(data) => TRUE",
    )
    .expect("parse");
    let prog =
        compile_predicate(&expr, &env, &Scope::default(), Native::utf16(), true).expect("compile");
    assert!(
        eval_bool(
            &prog,
            cur.compact_slots().expect("cur"),
            Some(bad_nxt.compact_slots().expect("bad")),
            Native::utf16(),
        )
        .is_none(),
        "ill-typed buff' must deopt to preserve TLC error order"
    );
}

fn load_module_ops<'a>(
    source: &'static str,
    mut env: Environment<'a, 'static>,
) -> Environment<'a, 'static> {
    let parsed = parse_module(source).expect("parse");
    for decl in &parsed.declarations {
        if let Declaration::Definition(def) = decl {
            let params: Vec<_> = def
                .parameters
                .iter()
                .map(|p| Parameter::Value(p.name.text))
                .collect();
            let params_slice: &'static [Parameter<'static>] = Box::leak(params.into_boxed_slice());
            let body: &'static diodor_syntax::Expr<'static> = Box::leak(Box::new(def.body.clone()));
            env = env.with_operator(def.name.text, OperatorClosure::new(params_slice, body));
        }
    }
    env
}

fn braf_overlay_env() -> Environment<'static, 'static> {
    let source = r"
---- MODULE OverlayTest ----
EXTENDS Naturals, Sequences
CONSTANT Symbols, ArbitrarySymbol, MaxOffset
VARIABLE file, off
SymbolOrArbitrary == Symbols \union {ArbitrarySymbol}
Max(a, b) == IF a <= b THEN b ELSE a
Array(T, len) == [elems: [1..len -> T]]
ArrayLen(a) == Len(a.elems)
ArrayGet(a, i) == a.elems[i + 1]
ArraySlice(a, s, e) == [elems |-> SubSeq(a.elems, s + 1, e)]
MkArray(len, f) == [elems |-> [i \in 1..len |-> f[i - 1]]]
WriteToFile(f, offset, data_to_write) ==
    LET file_len == ArrayLen(f)
        data_len == ArrayLen(data_to_write)
        length == Max(file_len, offset + data_len)
    IN MkArray(
        length,
        [i \in 0..(length - 1) |->
            CASE i < offset -> IF i < file_len THEN ArrayGet(f, i) ELSE ArbitrarySymbol
              [] i >= offset /\ i < offset + data_len -> ArrayGet(data_to_write, i - offset)
              [] i >= offset + data_len -> ArrayGet(f, i)])
StepWrite(data) ==
    /\ off + ArrayLen(data) <= MaxOffset
    /\ file' = WriteToFile(file, off, data)
    /\ off' = off + ArrayLen(data)
StepRead(data) ==
    /\ off + ArrayLen(data) <= ArrayLen(file)
    /\ data = ArraySlice(file, off, off + ArrayLen(data))
    /\ off' = off + ArrayLen(data)
    /\ UNCHANGED file
====
";
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Sequences)
        .with_variables(["file", "off"]);
    env.cache_value(
        "Symbols".to_owned(),
        Value::set([Value::model("A"), Value::model("B")]),
    );
    env.cache_value(
        "ArbitrarySymbol".to_owned(),
        Value::model("ArbitrarySymbol"),
    );
    env.cache_value("MaxOffset".to_owned(), Value::int(3));
    load_module_ops(source, env)
}

#[test]
fn braf_overlay_and_disjunctive_hoist_parity() {
    let env = braf_overlay_env();
    let (sym_a, sym_b, arb) = (
        Value::model("A"),
        Value::model("B"),
        Value::model("ArbitrarySymbol"),
    );
    let arr =
        |xs: Vec<Value>| Value::record([("elems", Value::tuple(xs).expect("tup"))]).expect("rec");
    let cur = make_frame(
        &env,
        &[("file", arr(vec![sym_a.clone()])), ("off", Value::int(2))],
    );
    let nxt_pad = make_frame(
        &env,
        &[
            ("file", arr(vec![sym_a.clone(), arb, sym_b.clone()])),
            ("off", Value::int(3)),
        ],
    );
    let cur_read = make_frame(
        &env,
        &[
            ("file", arr(vec![sym_a.clone(), sym_b.clone()])),
            ("off", Value::int(0)),
        ],
    );
    let nxt_read = make_frame(
        &env,
        &[("file", arr(vec![sym_a, sym_b])), ("off", Value::int(1))],
    );
    let safety = "\\E len \\in 1..MaxOffset : \\E data \\in Array(SymbolOrArbitrary, len) : StepWrite(data) \\/ StepRead(data)";
    let expr = parse_expression(safety).expect("parse");
    let prog = compile_predicate(&expr, &env, &Scope::default(), Native::utf16(), true)
        .expect("compile safety");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::SeqOverlayOuterEq { .. })),
        "expected SeqOverlayOuterEq in Safety overlay bytecode"
    );
    assert_pred_parity(safety, &env, &cur, Some(&nxt_pad), true);
    assert_pred_parity(safety, &env, &cur_read, Some(&nxt_read), true);
    assert_pred_parity(safety, &env, &cur, Some(&cur), true);
    let bad_nxt = make_frame(
        &env,
        &[
            (
                "file",
                arr(vec![Value::int(1), Value::int(2), Value::int(3)]),
            ),
            ("off", Value::int(3)),
        ],
    );
    assert!(
        eval_bool(
            &prog,
            cur.compact_slots().expect("cur"),
            Some(bad_nxt.compact_slots().expect("bad")),
            Native::utf16(),
        )
        .is_none()
    );
}

fn lamport_mutex_env() -> Environment<'static, 'static> {
    let source = r#"
---- MODULE LamportTest ----
EXTENDS Naturals, Sequences
CONSTANT N
VARIABLE clock, req, ack, network, crit
Proc == 1..N
Clock == 1..4
ReqMessage(c) == [type |-> "req", clock |-> c]
AckMessage == [type |-> "ack", clock |-> 0]
RelMessage == [type |-> "rel", clock |-> 0]
Message == {AckMessage, RelMessage, ReqMessage(1), ReqMessage(2), ReqMessage(3), ReqMessage(4)}
TypeOK ==
    /\ clock \in [Proc -> Clock]
    /\ req \in [Proc -> [Proc -> 0..4]]
    /\ ack \in [Proc -> SUBSET Proc]
    /\ network \in [Proc -> [Proc -> Seq(Message)]]
    /\ crit \in SUBSET Proc
Broadcast(s, m) ==
    [r \in Proc |-> IF s = r THEN network[s][r] ELSE Append(network[s][r], m)]
Request(p) ==
    /\ req[p][p] = 0
    /\ req' = [req EXCEPT ![p][p] = clock[p]]
    /\ network' = [network EXCEPT ![p] = Broadcast(p, ReqMessage(clock[p]))]
    /\ ack' = [ack EXCEPT ![p] = {p}]
    /\ UNCHANGED <<clock, crit>>
ReceiveRequest(p, q) ==
    /\ network[q][p] # <<>>
    /\ LET m == Head(network[q][p])
           c == m.clock
       IN /\ m.type = "req"
          /\ req' = [req EXCEPT ![p][q] = c]
          /\ clock' = [clock EXCEPT ![p] = IF c > clock[p] THEN c + 1 ELSE @ + 1]
          /\ network' = [network EXCEPT ![q][p] = Tail(@),
                                        ![p][q] = Append(@, AckMessage)]
          /\ UNCHANGED <<ack, crit>>
Next ==
    \/ \E p \in Proc : Request(p)
    \/ \E p \in Proc : \E q \in Proc \ {p} : ReceiveRequest(p, q)
====
"#;
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Sequences)
        .with_variables(["clock", "req", "ack", "network", "crit"]);
    env.cache_value("N".to_owned(), Value::int(2));
    load_module_ops(source, env)
}

#[test]
fn lamport_mutex_vm_actions_and_type_sets_parity() {
    let env = lamport_mutex_env();
    let req_msg =
        Value::record([("type", Value::string("req")), ("clock", Value::int(2))]).expect("rec");
    let net_row_1 =
        Value::interval_function(1, 2, [Value::empty_tuple(), Value::empty_tuple()]).expect("row1");
    let net_row_2 = Value::interval_function(
        1,
        2,
        [Value::tuple([req_msg]).expect("tup"), Value::empty_tuple()],
    )
    .expect("row2");
    let cur = make_frame(
        &env,
        &[
            (
                "clock",
                Value::interval_function(1, 2, [Value::int(1), Value::int(2)]).expect("c"),
            ),
            (
                "req",
                Value::interval_function(
                    1,
                    2,
                    [
                        Value::interval_function(1, 2, [Value::int(0), Value::int(0)]).expect("r1"),
                        Value::interval_function(1, 2, [Value::int(0), Value::int(2)]).expect("r2"),
                    ],
                )
                .expect("req"),
            ),
            (
                "ack",
                Value::interval_function(1, 2, [Value::empty_set(), Value::set([Value::int(2)])])
                    .expect("a"),
            ),
            (
                "network",
                Value::interval_function(1, 2, [net_row_1, net_row_2]).expect("net"),
            ),
            ("crit", Value::empty_set()),
        ],
    );
    assert_pred_parity("TypeOK", &env, &cur, None, true);
    let pair_src = "[network EXCEPT ![2][1] = Tail(@), ![1][2] = Append(@, AckMessage)]";
    assert_val_parity(pair_src, &env, &cur, None, true);
    let pair_expr = parse_expression(pair_src).expect("parse");
    let pair_prog = compile_expr(&pair_expr, &env, &Scope::default(), Native::utf16(), false)
        .expect("compile pair");
    assert!(
        pair_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::RefExceptPair { .. })),
        "expected RefExceptPair for disjoint 2-update EXCEPT"
    );
    assert_val_parity("Broadcast(1, ReqMessage(clock[1]))", &env, &cur, None, true);
    let next_expr = parse_expression("Next").expect("parse");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        Native::utf16(),
    )
    .expect("compile Next");
    let recv_vm = compiled
        .find_direct_vm("ReceiveRequest")
        .expect("ReceiveRequest compiled to VmAction");
    assert!(recv_vm.post_guard_pc > 0, "expected post_guard_pc > 0");
    assert!(
        recv_vm
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::JumpIfLazyDone { .. })),
        "expected c == m.clock cached via JumpIfLazyDone"
    );
    assert!(
        recv_vm
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::RefExceptPair { .. })),
        "expected RefExceptPair in ReceiveRequest"
    );
}

fn load_module_full<'a>(
    source: &'static str,
    mut env: Environment<'a, 'static>,
) -> Environment<'a, 'static> {
    use crate::environment::Target;
    let parsed = Box::leak(Box::new(parse_module(source).expect("parse")));
    let mut names = Vec::new();
    for decl in &parsed.declarations {
        match decl {
            Declaration::Definition(def) => {
                let params: Vec<_> = def
                    .parameters
                    .iter()
                    .map(|p| {
                        if p.arity == 0 {
                            Parameter::Value(p.name.text)
                        } else {
                            Parameter::Operator {
                                name: p.name.text,
                                arity: p.arity,
                            }
                        }
                    })
                    .collect();
                let params_slice: &'static [Parameter<'static>] =
                    Box::leak(params.into_boxed_slice());
                env =
                    env.with_operator(def.name.text, OperatorClosure::new(params_slice, &def.body));
                names.push(def.name.text);
            }
            Declaration::Function {
                name, bounds, body, ..
            } => {
                env = env.with_operator(
                    name.text,
                    OperatorClosure {
                        target: Target::Function { bounds, body },
                        scope: Scope::default(),
                        local: None,
                    },
                );
                names.push(name.text);
            }
            _ => {}
        }
    }
    env.with_resolved_global_slots(names.iter().enumerate().map(|(i, &n)| (i, n)))
}

#[test]
fn game_of_life_vm_action_sum_and_tuple_binder_parity() {
    let source = r"
---- MODULE GolParity ----
EXTENDS Integers
CONSTANT N
VARIABLE grid
RECURSIVE Sum(_, _)
Sum(f, S) == IF S = {} THEN 0
             ELSE LET x == CHOOSE x \in S : TRUE
                  IN f[x] + Sum(f, S \ {x})
Pos == {<<x, y>> : x, y \in 1..N}
sc[<<x, y>> \in (0..N+1) \X (0..N+1)] ==
    CASE \/ x = 0 \/ y = 0 \/ x > N \/ y > N \/ ~grid[<<x, y>>] -> 0
      [] OTHER -> 1
score(p) == LET nbrs == {x \in {-1, 0, 1} \X {-1, 0, 1} : x /= <<0, 0>>}
                points == {<<p[1] + x, p[2] + y>> : <<x, y>> \in nbrs}
            IN Sum(sc, points)
Next == grid' = [p \in Pos |-> IF \/ (grid[p] /\ score(p) \in {2, 3})
                                  \/ (~grid[p] /\ score(p) = 3)
                                THEN TRUE ELSE FALSE]
====
";
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["grid"]);
    env.cache_value("N".to_owned(), Value::int(3));
    let env = load_module_full(source, env);
    let native = Native::utf16();

    let pos_expr = parse_expression("Pos").expect("parse");
    let mut ev = Evaluator::new(native);
    let pos_val = ev
        .run(Context::new(&env, &ValueFrame::new()))
        .finite(&pos_expr, crate::View::default())
        .expect("Pos");
    let entries: Vec<(Value, Value)> = pos_val
        .explicit_set_raw()
        .expect("set")
        .iter()
        .enumerate()
        .map(|(i, p)| (p.clone(), Value::bool(i % 2 == 0)))
        .collect();
    let cur = make_frame(&env, &[("grid", Value::function(entries).expect("fn"))]);
    let cur_slots = cur.compact_slots().expect("slots");

    let next_expr = parse_expression("Next").expect("parse Next");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile Next");
    let vm = compiled
        .find_direct_vm("Next")
        .expect("GameOfLife Next must compile to VmAction");
    let mut updates = Vec::new();
    let count = crate::vm::eval_direct_action(vm, cur_slots, native, &mut updates);
    assert_eq!(count, Some(1));
    assert_eq!(updates.len(), 1);
    let rhs = parse_expression(
        "[p \\in Pos |-> IF (grid[p] /\\ score(p) \\in {2, 3}) \\/ (~grid[p] /\\ score(p) = 3) THEN TRUE ELSE FALSE]",
    )
    .expect("rhs");
    let expected = ev.evaluate(&rhs, Context::new(&env, &cur)).expect("ref");
    assert!(equal_value(&updates[0].1, &expected));

    // Sum soundness: empty, negative values, and overflow deopt parity.
    assert_val_parity("Sum([k \\in 1..3 |-> k - 2], {})", &env, &cur, None, true);
    assert_val_parity("Sum([k \\in 1..3 |-> k - 2], 1..3)", &env, &cur, None, true);
    assert_val_parity(
        "Sum([k \\in 1..2 |-> IF k = 1 THEN 2000000000 ELSE -2000000000], 1..2)",
        &env,
        &cur,
        None,
        false,
    );
    // Tuple binder soundness: valid tuples succeed; wrong arity / non-tuple deopts cleanly.
    assert_val_parity(
        "{a + b : <<a, b>> \\in {<<1, 2>>, <<3, 4>>}}",
        &env,
        &cur,
        None,
        true,
    );
    assert_val_parity(
        "{<<a, b>> \\in {<<1, 2>>, <<3, 1>>} : a < b}",
        &env,
        &cur,
        None,
        true,
    );
    assert_val_parity("{a + b : <<a, b>> \\in {1, 2}}", &env, &cur, None, false);
    assert_val_parity(
        "{a + b : <<a, b>> \\in {<<1, 2, 3>>}}",
        &env,
        &cur,
        None,
        false,
    );
}

fn assert_multi_action_parity(
    action_name: &str,
    env: &Environment<'_, '_>,
    cur: &ValueFrame,
    var_name: &str,
    expected_count: Option<usize>,
) {
    let native = Native::utf16();
    let cur_slots = cur.compact_slots().expect("slots");
    let next_expr = parse_expression(action_name).expect("parse");
    let compiled =
        crate::relation::CompiledNext::compile_in_scope(&next_expr, &Scope::default(), env, native)
            .expect("compile");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("expected solver_multi_vm");
    let mut updates = Vec::new();
    let mut ranges = Vec::new();
    assert!(
        crate::vm::eval_multi_action(multi, cur_slots, native, &mut updates, &mut ranges).is_some(),
        "{action_name} must execute without deopt"
    );
    let vm_vals: Vec<Value> = ranges
        .iter()
        .map(|&(s, e)| {
            assert_eq!(e - s, 1);
            updates[s].1.clone()
        })
        .collect();
    let mut ref_vals = Vec::new();
    let rel = crate::relation::Relation::new(native);
    let empty_next = ValueFrame::new().in_schema(&env.variables);
    let flow = rel
        .next(
            crate::relation::Invocation::Expression {
                name: action_name,
                expression: &next_expr,
            },
            Context::new(env, cur).with_next(&empty_next),
            |ev| {
                if let crate::relation::Event::Candidate(cand) = ev {
                    ref_vals.push(cand.state.get(var_name).expect("var").clone());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("ref next");
    assert!(flow.is_continue());
    assert_eq!(
        vm_vals.len(),
        ref_vals.len(),
        "count mismatch for {action_name}"
    );
    for (i, (v, r)) in vm_vals.iter().zip(ref_vals.iter()).enumerate() {
        assert!(
            equal_value(v, r),
            "order/value mismatch at #{i} for {action_name}: vm={v:?} ref={r:?}"
        );
    }
    if let Some(cnt) = expected_count {
        assert_eq!(
            vm_vals.len(),
            cnt,
            "expected {cnt} candidates for {action_name}"
        );
    }
}

#[test]
fn sliding_puzzles_vm_multi_member_stream_and_lambda_parity() {
    let source = r"
---- MODULE SlidingParity ----
EXTENDS Integers
VARIABLE board
Pos == (0..2) \X (0..2)
Piece == SUBSET Pos
ChooseOne(S, P(_)) == CHOOSE x \in S : P(x) /\ \A y \in S : P(y) => y = x
TypeOK == board \in SUBSET Piece
dir(p, es) == LET dset == {<<1, 0>>, <<0, 1>>, <<-1, 0>>, <<0, -1>>}
              IN {d \in dset : /\ <<p[1] + d[1], p[2] + d[2]>> \in Pos
                               /\ <<p[1] + d[1], p[2] + d[2]>> \notin es}
move(p, d) == LET s == <<p[1] + d[1], p[2] + d[2]>>
                  pc == ChooseOne(board, LAMBDA pc : s \in pc)
              IN <<pc, {<<q[1] - d[1], q[2] - d[2]>> : q \in pc}>>
update(e, es) == LET dirs == dir(e, es)
                     moved == {move(e, d) : d \in dirs}
                     free == {<<pc, m>> \in moved :
                                /\ m \cap (UNION (board \ {pc})) = {}
                                /\ \A p \in m : p \in Pos}
                 IN {(board \ {pc}) \cup {m} : <<pc, m>> \in free}
Next == LET empty == Pos \ UNION board
        IN \E e \in empty : board' \in update(e, empty)
DupNext == LET d == {board} IN \E e \in d : board' \in {y % 2 : y \in 1..4}
====
";
    let env = load_module_full(
        source,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["board"]),
    );
    let board_expr = parse_expression(
        "{{<<0, 0>>, <<0, 1>>}, {<<1, 0>>}, {<<2, 0>>, <<2, 1>>}, {<<0, 2>>}, {<<1, 2>>}}",
    )
    .expect("parse board");
    let mut ev = Evaluator::new(Native::utf16());
    let board_val = ev
        .evaluate(&board_expr, Context::new(&env, &ValueFrame::new()))
        .expect("board");
    let cur = make_frame(&env, &[("board", board_val)]);

    assert_pred_parity("TypeOK", &env, &cur, None, true);
    let oob_piece = Value::set([Value::tuple([Value::int(9), Value::int(9)]).expect("tup")]);
    let oob_cur = make_frame(&env, &[("board", Value::set([oob_piece]))]);
    assert_pred_parity("TypeOK", &env, &oob_cur, None, true);
    let bad_cur = make_frame(&env, &[("board", Value::set([Value::int(7)]))]);
    assert_pred_parity("TypeOK", &env, &bad_cur, None, false);
    assert_pred_parity("({1, 2} \\cap {3, 4}) = {}", &env, &cur, None, true);
    assert_pred_parity(
        "({1, 2} \\cap UNION {{3}, {4}}) = {}",
        &env,
        &cur,
        None,
        true,
    );
    assert_pred_parity("({1, 2} \\cap UNION {3}) = {}", &env, &cur, None, false);

    assert_multi_action_parity("Next", &env, &cur, "board", None);
    assert_multi_action_parity("DupNext", &env, &cur, "board", Some(2));
}

const SAILFISH_DAG_TEST_SPEC: &str = r"
---- MODULE SailfishVmParity ----
EXTENDS Integers, Sequences
CONSTANT n1, n2, n3
VARIABLE vs, es, round, log
N == {n1, n2, n3}
F == {n1}
R == 1..3
IsQuorum(Q) == Q \in {{n1, n3}, {n2, n3}, {n1, n2, n3}}
Leader(r) == IF r = 1 THEN n1 ELSE IF r = 2 THEN n2 ELSE n3
Node(v) == v[1]
Round(v) == IF v = <<>> THEN 0 ELSE v[2]
LeaderVertex(r) == IF r > 0 THEN <<Leader(r), r>> ELSE <<>>
IsLeader(v) == LeaderVertex(Round(v)) = v
Vertices(d) == d[1]
Edges(d) == d[2]
Children(d, v) == {c \in Vertices(d) : <<v, c>> \in Edges(d)}
dag == <<vs, es>>
RECURSIVE OrderSet(_)
OrderSet(S) == IF S = {} THEN <<>> ELSE
    LET e == CHOOSE e \in S : TRUE IN Append(OrderSet(S \ {e}), e)
RECURSIVE Descendants(_, _)
Descendants(d, cur) == IF cur = {} THEN {} ELSE
    LET ch == {c \in Vertices(d) : \E v \in cur : <<v, c>> \in Edges(d)}
    IN ch \cup Descendants(d, ch)
SubDag(d, roots) == LET vs2 == Descendants(d, roots) \cup roots
                        es2 == {e \in Edges(d) : e[1] \in vs2}
                    IN <<vs2, es2>>
PreviousLeader(d, r) == CHOOSE l \in Vertices(d) :
    /\ IsLeader(l)
    /\ \A l2 \in Vertices(d) : (IsLeader(l2) /\ Round(l2) < r) => Round(l2) <= Round(l)
RECURSIVE Linearize(_, _)
Linearize(d, l) == IF Vertices(d) = {<<>>} THEN <<>> ELSE
    LET dL == SubDag(d, {l})
        prevL == PreviousLeader(dL, Round(l))
        dP == SubDag(d, {prevL})
        rem == Vertices(dL) \ Vertices(dP)
    IN Linearize(dP, prevL) \o OrderSet(rem \ {l}) \o <<l>>
TypeOK ==
    /\ \A v \in vs \ {<<>>} :
        /\ Node(v) \in N /\ Round(v) \in Nat \ {0}
        /\ \A c \in Children(dag, v) : Round(c) = Round(v) - 1
    /\ \A e \in es : e = <<e[1], e[2]>> /\ {e[1], e[2]} \subseteq vs
    /\ \A n \in N \ F : round[n] \in Nat
Step(self) ==
    \E r \in {r \in R : r > round[self]} :
        \E delivered \in SUBSET {v \in vs : Round(v) = r - 1} :
            /\ IsQuorum({Node(v) : v \in delivered})
            /\ LeaderVertex(r - 1) \in delivered =>
                 (LeaderVertex(r - 2) \in Children(dag, LeaderVertex(r - 1)) \/ r = 2)
            /\ round' = [round EXCEPT ![self] = r]
            /\ vs' = vs \cup {<<self, r>>}
            /\ es' = es \cup {<<<<self, r>>, pv>> : pv \in delivered}
            /\ log' = [log EXCEPT ![self] = IF r > 2 THEN Linearize(dag, LeaderVertex(r - 2)) ELSE @]
Next == \E self \in N \ F : Step(self)
====
";

fn build_sailfish_dag_test_fixture() -> (Environment<'static, 'static>, ValueFrame) {
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_variables(["vs", "es", "round", "log"]);
    let (n1, n2, n3) = (Value::model("n1"), Value::model("n2"), Value::model("n3"));
    env.cache_value("n1".to_owned(), n1.clone());
    env.cache_value("n2".to_owned(), n2.clone());
    env.cache_value("n3".to_owned(), n3.clone());
    let env = load_module_full(SAILFISH_DAG_TEST_SPEC, env);
    let genesis = Value::empty_tuple();
    let v = |n: &Value, r: i32| Value::tuple([n.clone(), Value::int(r)]).expect("v");
    let e = |a: &Value, b: &Value| Value::tuple([a.clone(), b.clone()]).expect("e");
    let (v11, v21, v31) = (v(&n1, 1), v(&n2, 1), v(&n3, 1));
    let (v12, v22, v32) = (v(&n1, 2), v(&n2, 2), v(&n3, 2));
    let (v13, v23) = (v(&n1, 3), v(&n2, 3));
    let vs = Value::set([
        genesis.clone(),
        v11.clone(),
        v21.clone(),
        v31.clone(),
        v12.clone(),
        v22.clone(),
        v32.clone(),
        v13.clone(),
        v23,
    ]);
    let es = Value::set([
        e(&v11, &genesis),
        e(&v21, &genesis),
        e(&v31, &genesis),
        e(&v12, &v11),
        e(&v12, &v31),
        e(&v22, &v11),
        e(&v22, &v21),
        e(&v22, &v31),
        e(&v32, &v21),
        e(&v32, &v31),
        e(&v13, &v12),
        e(&v13, &v32),
    ]);
    let round =
        Value::function([(n2.clone(), Value::int(1)), (n3.clone(), Value::int(1))]).expect("r");
    let log = Value::function([(n2, Value::empty_tuple()), (n3, Value::empty_tuple())]).expect("l");
    let cur = make_frame(
        &env,
        &[("vs", vs), ("es", es), ("round", round), ("log", log)],
    );
    (env, cur)
}

#[test]
fn sailfish_dag_vm_typeok_and_symbolic_sets_parity() {
    let (env, cur) = build_sailfish_dag_test_fixture();
    let typeok_expr = parse_expression("TypeOK").expect("parse");
    let typeok_prog = compile_predicate(
        &typeok_expr,
        &env,
        &Scope::default(),
        Native::utf16(),
        false,
    )
    .expect("compile TypeOK");
    assert!(
        typeok_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::RefIsTupleLen { .. }))
    );
    assert!(
        typeok_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::CheckSymSet { .. }))
    );
    assert!(
        typeok_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPairEdgesRefInit { .. }))
    );
    assert_pred_parity("TypeOK", &env, &cur, None, true);
    assert_pred_parity("0 \\in Nat \\ {0}", &env, &cur, None, true);
    assert_pred_parity("-1 \\in Nat", &env, &cur, None, true);
    assert_pred_parity("-1 \\in Int", &env, &cur, None, true);
    assert_pred_parity("\"ok\" \\in STRING", &env, &cur, None, true);
    assert_pred_parity("n1 \\in Nat", &env, &cur, None, true);
    assert_pred_parity("vs = {}", &env, &cur, None, true);
    assert_pred_parity("1 \\in vs", &env, &cur, None, false);
    assert_pred_parity("<<1, 2>> \\in es", &env, &cur, None, false);

    let genesis = Value::empty_tuple();
    let mk_edge_frame = |edge: Value| {
        make_frame(
            &env,
            &[
                ("vs", Value::set([genesis.clone()])),
                ("es", Value::set([edge])),
                (
                    "round",
                    Value::function([
                        (Value::model("n2"), Value::int(0)),
                        (Value::model("n3"), Value::int(0)),
                    ])
                    .expect("r"),
                ),
                (
                    "log",
                    Value::function([
                        (Value::model("n2"), genesis.clone()),
                        (Value::model("n3"), genesis.clone()),
                    ])
                    .expect("l"),
                ),
            ],
        )
    };
    let tup3 = Value::tuple([Value::int(1), Value::int(2), Value::int(3)]).expect("t3");
    assert_pred_parity(
        "\\A e \\in es : e = <<e[1], e[2]>>",
        &env,
        &mk_edge_frame(tup3),
        None,
        true,
    );
    assert_pred_parity(
        "\\A e \\in es : e = <<e[1], e[2]>>",
        &env,
        &mk_edge_frame(genesis.clone()),
        None,
        false,
    );
}

#[test]
fn sailfish_dag_vm_recursion_and_quorum_multi_parity() {
    let (env, cur) = build_sailfish_dag_test_fixture();
    assert_val_parity("OrderSet(vs)", &env, &cur, None, true);
    assert_val_parity("Descendants(dag, {<<n2, 2>>})", &env, &cur, None, true);
    assert_val_parity("Linearize(dag, <<n2, 2>>)", &env, &cur, None, true);
    assert_val_parity(
        "Linearize(dag, <<n2, 2>>) \\o Linearize(dag, <<n2, 2>>)",
        &env,
        &cur,
        None,
        true,
    );
    let next_expr = parse_expression("Next").expect("parse Next");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        Native::utf16(),
    )
    .expect("compile Next");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("Step solver_multi_vm");
    assert!(
        multi
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPowerSetFilter { .. }))
    );
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            multi,
            cur.compact_slots().expect("slots"),
            Native::utf16(),
            &mut updates,
            &mut ranges,
        )
        .is_some()
    );
    assert!(ranges.len() >= 2);
}

const RAFT_VM_TEST_SPEC: &str = r#"
---- MODULE RaftVmParity ----
EXTENDS Integers, FiniteSets, Sequences
CONSTANT s1, s2, s3
VARIABLE state, currentTerm, log, configs, committed
Server == {s1, s2, s3}
Follower == "Follower"
Leader == "Leader"
LastTerm(x) == IF Len(x) = 0 THEN 0 ELSE x[Len(x)].term
ServerViewOn(i) == configs[log[i][Len(log[i])].v]
Quorum(me) == {sub \in SUBSET ServerViewOn(me) : Cardinality(sub) * 2 > Cardinality(ServerViewOn(me))}
Agree(me, idx) == {n \in ServerViewOn(me) : Len(log[n]) >= idx /\ log[me][idx].term = log[n][idx].term}
CanRollback(i, j) ==
    /\ state[i] # Leader
    /\ j \in ServerViewOn(i)
    /\ Len(log[i]) > 0
    /\ LastTerm(log[i]) < LastTerm(log[j])
Rollback(i, j) ==
    /\ CanRollback(i, j)
    /\ log' = [log EXCEPT ![i] = SubSeq(@, 1, Len(@) - 1)]
    /\ UNCHANGED <<state, currentTerm, configs, committed>>
UpdateTerm(i, j) ==
    /\ j \in ServerViewOn(i)
    /\ currentTerm[j] > currentTerm[i]
    /\ currentTerm' = [currentTerm EXCEPT ![i] = currentTerm[j]]
    /\ state' = [state EXCEPT ![i] = Follower]
    /\ UNCHANGED <<log, configs, committed>>
BecomePrimary(i, aye) ==
    /\ i \in aye
    /\ \A j \in aye : i \in ServerViewOn(j) /\ currentTerm[j] <= currentTerm[i]
    /\ aye \in Quorum(i)
    /\ state' = [k \in Server |-> IF k \notin aye THEN state[k] ELSE IF k = i THEN Leader ELSE Follower]
    /\ currentTerm' = [k \in Server |-> IF k \in aye THEN currentTerm[i] + 1 ELSE currentTerm[k]]
    /\ UNCHANGED <<log, configs, committed>>
Reconfig(i, cfg) ==
    /\ state[i] = Leader
    /\ cfg # ServerViewOn(i)
    /\ i \in cfg
    /\ \E e \in committed : e.term = currentTerm[i]
    /\ configs' = Append(configs, cfg)
    /\ UNCHANGED <<state, currentTerm, log, committed>>
Next ==
    \/ \E i, j \in Server : Rollback(i, j)
    \/ \E i, j \in Server : UpdateTerm(i, j)
    \/ \E i \in Server : \E aye \in ((SUBSET Server) \ {Server}) : BecomePrimary(i, aye)
    \/ \E i \in Server : \E cfg \in SUBSET Server : Reconfig(i, cfg)
====
"#;

fn build_raft_vm_test_fixture() -> (Environment<'static, 'static>, ValueFrame) {
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::FiniteSets)
        .with_standard(StandardModule::Sequences)
        .with_variables(["state", "currentTerm", "log", "configs", "committed"]);
    let (s1, s2, s3) = (Value::model("s1"), Value::model("s2"), Value::model("s3"));
    env.cache_value("s1".to_owned(), s1.clone());
    env.cache_value("s2".to_owned(), s2.clone());
    env.cache_value("s3".to_owned(), s3.clone());
    let env = load_module_full(RAFT_VM_TEST_SPEC, env);
    let rec = |t: i32, v: i32| {
        Value::record([("term", Value::int(t)), ("v", Value::int(v))]).expect("rec")
    };
    let c1 = Value::record([("term", Value::int(1)), ("index", Value::int(1))]).expect("c1");
    let c2 = Value::record([("term", Value::int(1)), ("index", Value::int(2))]).expect("c2");
    let cur = make_frame(
        &env,
        &[
            (
                "state",
                Value::function([
                    (s1.clone(), Value::string("Leader")),
                    (s2.clone(), Value::string("Follower")),
                    (s3.clone(), Value::string("Follower")),
                ])
                .expect("st"),
            ),
            (
                "currentTerm",
                Value::function([
                    (s1.clone(), Value::int(1)),
                    (s2.clone(), Value::int(0)),
                    (s3.clone(), Value::int(1)),
                ])
                .expect("ct"),
            ),
            (
                "log",
                Value::function([
                    (
                        s1.clone(),
                        Value::tuple([rec(0, 1), rec(1, 1)]).expect("l1"),
                    ),
                    (s2.clone(), Value::tuple([rec(0, 1)]).expect("l2")),
                    (
                        s3.clone(),
                        Value::tuple([rec(0, 1), rec(1, 1)]).expect("l3"),
                    ),
                ])
                .expect("log"),
            ),
            (
                "configs",
                Value::tuple([Value::set([s1, s2, s3])]).expect("cfgs"),
            ),
            ("committed", Value::set([c1, c2])),
        ],
    );
    (env, cur)
}

#[test]
fn raft_powerset_split_exists_and_memo_forall_parity() {
    let (env, cur) = build_raft_vm_test_fixture();
    let native = Native::utf16();
    let next_expr = parse_expression("Next").expect("parse Next");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile Next");
    let mut compiled_states: Vec<ValueFrame> = Vec::new();
    let empty_next = ValueFrame::new().in_schema(&env.variables);
    let flow = crate::relation::Relation::new(native)
        .next_compiled_delta(
            &compiled,
            Context::new(&env, &cur).with_next(&empty_next),
            |event| {
                match event {
                    crate::relation::DirectEvent::Delta { updates, .. } => {
                        let mut st = cur.clone();
                        for (slot, val) in updates {
                            *st.slot_at_mut(*slot).expect("slot") = Some(val.clone());
                        }
                        compiled_states.push(st);
                    }
                    crate::relation::DirectEvent::Candidate(cand) => {
                        compiled_states.push(cand.state.clone());
                    }
                    _ => {}
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("compiled delta");
    assert!(flow.is_continue());
    let mut ref_states: Vec<ValueFrame> = Vec::new();
    let ref_flow = crate::relation::Relation::new(native)
        .next(
            crate::relation::Invocation::Expression {
                name: "Next",
                expression: &next_expr,
            },
            Context::new(&env, &cur).with_next(&empty_next),
            |event| {
                if let crate::relation::Event::Candidate(cand) = event {
                    ref_states.push(cand.state.clone());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("ref next");
    assert!(ref_flow.is_continue());
    assert_eq!(compiled_states.len(), ref_states.len());
    assert!(compiled_states.len() >= 6);
    for (idx, (got, want)) in compiled_states.iter().zip(ref_states.iter()).enumerate() {
        for slot in 0..env.variables.len() {
            let gv = got.get_slot(slot).expect("got slot");
            let wv = want.get_slot(slot).expect("want slot");
            assert!(equal_value(gv, wv), "state #{idx} slot {slot} mismatch");
        }
    }
}

const EXISTS_OR_COUNT_FALLBACK_SPEC: &str = r"
---- MODULE ExistsOrCountFallback ----
EXTENDS Naturals, Sequences
VARIABLES now, log, flag
RECURSIVE Replace(_, _, _)
Replace(h, x, found) ==
  IF h = <<>> THEN <<x>>
  ELSE IF found THEN Replace(Tail(h), x, TRUE)
  ELSE <<Head(h)>> \o Replace(Tail(h), x, TRUE)
Reaches == ~flag \/ now = 0
SetVal(e) ==
  /\ Reaches
  /\ log' = Replace(log, e, FALSE)
  /\ UNCHANGED <<now, flag>>
Advance == now < 2 /\ now' = now + 1 /\ UNCHANGED <<log, flag>>
Next == (\E e \in (now + 1)..2 : SetVal(e)) \/ Advance
====
";

#[test]
fn exists_direct_or_count_fallback_compiled_next_parity() {
    let env = load_module_full(
        EXISTS_OR_COUNT_FALLBACK_SPEC,
        Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Sequences)
            .with_variables(["now", "log", "flag"]),
    );
    let native = Native::utf16();
    let cur = make_frame(
        &env,
        &[
            ("now", Value::int(0)),
            ("log", Value::tuple([]).expect("empty seq")),
            ("flag", Value::bool(false)),
        ],
    );
    let next_expr = parse_expression("Next").expect("parse Next");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile Next");
    let empty_next = ValueFrame::new().in_schema(&env.variables);
    let rel = crate::relation::Relation::new(native);
    let mut got = Vec::new();
    let mut want = Vec::new();
    let compiled_flow = rel
        .next_compiled(
            &compiled,
            Context::new(&env, &cur).with_next(&empty_next),
            |ev| {
                if let crate::relation::Event::Candidate(c) = ev {
                    got.push(c.state.clone());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("next_compiled");
    let ref_flow = rel
        .next(
            crate::relation::Invocation::Expression {
                name: "Next",
                expression: &next_expr,
            },
            Context::new(&env, &cur).with_next(&empty_next),
            |ev| {
                if let crate::relation::Event::Candidate(c) = ev {
                    want.push(c.state.clone());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("ref next");
    assert!(compiled_flow.is_continue() && ref_flow.is_continue());
    assert_eq!(got.len(), 5, "2x2 SetVal branches + 1 Advance = 5");
    assert_eq!(got.len(), want.len());
    for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.same_representation(w), "state #{idx} mismatch");
    }
}

#[test]
fn ref_filter_tuple_field_eq_emits_and_matches_ast() {
    let spec = r"
---- MODULE TupleFieldFilter ----
EXTENDS Integers
VARIABLE vs, r
Round(v) == IF v = <<>> THEN 0 ELSE v[2]
Filtered == {v \in vs : Round(v) = r - 1}
====
";
    let env = load_module_full(
        spec,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["vs", "r"]),
    );
    let native = Native::utf16();
    let expr = parse_expression("Filtered").expect("parse Filtered");
    let prog = compile_expr(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        prog.code.iter().any(|i| matches!(
            i,
            Instr::RefFilterTupleFieldEq {
                idx: 2,
                empty_zero: true,
                ..
            }
        )),
        "expected RefFilterTupleFieldEq opcode"
    );
    let genesis = Value::empty_tuple();
    let v1 = Value::tuple([Value::model("n1"), Value::int(1)]).expect("v1");
    let v2 = Value::tuple([Value::model("n2"), Value::int(2)]).expect("v2");
    let v3 = Value::tuple([Value::model("n3"), Value::int(2)]).expect("v3");
    let vs = Value::set([genesis, v1, v2, v3]);
    for round_val in [1_i32, 2, 3, 4] {
        let cur = make_frame(&env, &[("vs", vs.clone()), ("r", Value::int(round_val))]);
        let vm_val =
            eval_value(&prog, cur.compact_slots().expect("slots"), None, native).expect("vm eval");
        let ast_val = Evaluator::new(native)
            .evaluate(&expr, Context::new(&env, &cur))
            .expect("ast eval");
        assert!(
            native.eq(&vm_val, &ast_val).expect("eq"),
            "round {round_val}: vm={vm_val:?} ast={ast_val:?}"
        );
    }
}

#[test]
fn bitset_powerset_filter_emits_on_raft_actions() {
    let (env, cur) = build_raft_vm_test_fixture();
    let native = Native::utf16();
    let dom = parse_expression(r"(SUBSET Server) \ {Server}").expect("parse dom");
    let guard = parse_expression(r"s1 \in aye").expect("parse guard");
    let assign = parse_expression("currentTerm").expect("parse assign");
    let body_ops = vec![
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &guard,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Assign {
            slot: env.variables.slot("currentTerm").expect("slot"),
            rhs: &assign,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "aye",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::IterPowerSetBitsetFilter {
                has_req: true,
                exclude_full: true,
                ..
            }
        )),
        "expected IterPowerSetBitsetFilter"
    );
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            &multi,
            cur.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .is_some()
    );
    assert_eq!(ranges.len(), 3);
}

#[test]
fn bitset_powerset_strict_subset_does_not_skip_guard() {
    let (env, cur) = build_raft_vm_test_fixture();
    let native = Native::utf16();
    let dom = parse_expression("SUBSET Server").expect("parse dom");
    let assign = parse_expression("currentTerm").expect("parse assign");
    let slot = env.variables.slot("currentTerm").expect("slot");
    let strict_guard = parse_expression(r"aye \subset {s1, s2}").expect("parse strict");
    let nonstrict_guard = parse_expression(r"aye \subseteq {s1, s2}").expect("parse nonstrict");
    for (guard, want_count) in [(&strict_guard, 3_usize), (&nonstrict_guard, 4_usize)] {
        let body_ops = vec![
            crate::relation::compiled::DirectOp::Guard(
                crate::relation::compiled_fast::CompiledGuard {
                    expr: guard,
                    kind: crate::relation::compiled_fast::GuardKind::Expr,
                },
            ),
            crate::relation::compiled::DirectOp::Assign {
                slot,
                rhs: &assign,
                fast: crate::relation::compiled_fast::FastRhs::Expr,
                reads_primed: false,
            },
        ];
        let multi = crate::vm::compile_multi_action(
            &[],
            &[],
            crate::vm::MultiBounds::Dynamic {
                var: "aye",
                domain: &dom,
                body_global: false,
            },
            &body_ops,
            &env,
            &Scope::default(),
            native,
        )
        .expect("compile multi");
        let (mut updates, mut ranges) = (Vec::new(), Vec::new());
        assert!(
            crate::vm::eval_multi_action(
                &multi,
                cur.compact_slots().expect("slots"),
                native,
                &mut updates,
                &mut ranges,
            )
            .is_some()
        );
        assert_eq!(ranges.len(), want_count);
    }
}

#[test]
fn algebraic_powerset_forall_and_quorum_emits_and_matches() {
    let (env, cur) = build_raft_vm_test_fixture();
    let native = Native::utf16();
    let dom = parse_expression(r"(SUBSET Server) \ {Server}").expect("dom");
    let g0 = parse_expression(r"s1 \in aye").expect("g0");
    let g1 = parse_expression(r"\A j \in aye : currentTerm[j] <= currentTerm[s1]").expect("g1");
    let g2 = parse_expression(r"aye \in Quorum(s1)").expect("g2");
    let assign = parse_expression("aye").expect("assign");
    let slot = env.variables.slot("currentTerm").expect("slot");
    let guard_op = |expr| {
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        })
    };
    let body_ops = vec![
        guard_op(&g0),
        guard_op(&g1),
        guard_op(&g2),
        crate::relation::compiled::DirectOp::Assign {
            slot,
            rhs: &assign,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "aye",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::IterPowerSetBitsetMinCard {
                half_plus_one: true,
                ..
            }
        )),
        "expected IterPowerSetBitsetMinCard"
    );
    assert!(
        multi
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPowerSetBitsetExcludeSet { .. })),
        "expected IterPowerSetBitsetExcludeSet"
    );
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            &multi,
            cur.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .is_some()
    );
    // ServerViewOn(s1) = {s1, s2, s3}, currentTerm = [s1|->1, s2|->1, s3|->1],
    // valid quorums excluding {s1,s2,s3} and containing s1 are {s1,s2} and {s1,s3}.
    assert_eq!(ranges.len(), 2);
}

#[test]
fn algebraic_powerset_hamming1_emits_and_preserves_order() {
    let (env, cur) = build_raft_vm_test_fixture();
    let native = Native::utf16();
    let dom = parse_expression("SUBSET Server").expect("dom");
    let g0 = parse_expression("nc # ServerViewOn(s1)").expect("g0");
    let g1 = parse_expression(r"s1 \in nc").expect("g1");
    let g2 = parse_expression(
        r"Cardinality(ServerViewOn(s1) \ nc) + Cardinality(nc \ ServerViewOn(s1)) <= 1",
    )
    .expect("g2");
    let assign = parse_expression("nc").expect("assign");
    let slot = env.variables.slot("currentTerm").expect("slot");
    let guard_op = |expr| {
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        })
    };
    let body_ops = vec![
        guard_op(&g0),
        guard_op(&g1),
        guard_op(&g2),
        crate::relation::compiled::DirectOp::Assign {
            slot,
            rhs: &assign,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "nc",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::IterPowerSetBitsetHamming1 {
                exclude_center: true,
                ..
            }
        )),
        "expected IterPowerSetBitsetHamming1"
    );
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            &multi,
            cur.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .is_some()
    );
    // ServerViewOn(s1) = {s1, s2, s3}, Hamming-1 subsets containing s1 in ascending mask order:
    // {s1, s2} (0b011) then {s1, s3} (0b101).
    let got: Vec<&Value> = ranges.iter().map(|&(s, _)| &updates[s].1).collect();
    let want = [
        Value::set([Value::model("s1"), Value::model("s2")]),
        Value::set([Value::model("s1"), Value::model("s3")]),
    ];
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want.iter()) {
        assert!(native.eq(g, w).expect("eq"), "got={g:?} want={w:?}");
    }
}

#[test]
fn const_fold_call_and_eager_first_arg_parity() {
    let spec = r"---- MODULE ConstFoldEagerTest ----
EXTENDS Integers, Sequences
VARIABLE x, log
Max(S) == CHOOSE m \in S : \A y \in S : y <= m
GetTerm(idx) == IF idx = 0 THEN 0 ELSE log[idx]
UseMax == x < Max(1..5)
UseGetTerm == GetTerm(Len(log))
====
";
    let env = load_module_full(
        spec,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Sequences)
            .with_variables(["x", "log"]),
    );
    let native = Native::utf16();
    let max_expr = parse_expression("UseMax").expect("parse UseMax");
    let max_prog = compile_predicate(&max_expr, &env, &Scope::default(), native, false)
        .expect("compile UseMax");
    assert!(
        !max_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterIntInit { .. } | Instr::IterSetInit { .. })),
        "Max(1..5) should fold at compile time"
    );
    let term_expr = parse_expression("GetTerm(Len(log))").expect("parse GetTerm");
    let term_prog =
        compile_expr(&term_expr, &env, &Scope::default(), native, false).expect("compile GetTerm");
    assert!(
        !term_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::JumpIfLazyDone { .. })),
        "strictly-first-evaluated arg idx should compile eagerly"
    );
    for (x_val, log_val) in [
        (3, Value::empty_tuple()),
        (
            5,
            Value::tuple([Value::int(10), Value::int(20)]).expect("log"),
        ),
    ] {
        let cur = make_frame(&env, &[("x", Value::int(x_val)), ("log", log_val)]);
        assert_pred_parity("UseMax", &env, &cur, None, true);
        assert_val_parity("GetTerm(Len(log))", &env, &cur, None, true);
    }
}

#[test]
fn unordered_forall_set_and_pair_edges_parity() {
    let spec = r"---- MODULE UnorderedForAllTest ----
EXTENDS Integers
VARIABLE vs, es
EdgesPairs == \A e \in es : e = <<e[1], e[2]>>
AllTargetsInVs == \A v \in vs : \A u \in {u \in vs : <<v, u>> \in es} : u[2] = 1
====
";
    let env = load_module_full(
        spec,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["vs", "es"]),
    );
    let native = Native::utf16();
    let ep_expr = parse_expression("EdgesPairs").expect("parse");
    let ep_prog =
        compile_predicate(&ep_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(ep_prog.code.iter().any(|i| matches!(
        i,
        Instr::IterSetInit {
            unordered: true,
            ..
        }
    )));
    assert!(
        ep_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::RefIsTupleLen { len: 2, .. }))
    );
    let at_expr = parse_expression("AllTargetsInVs").expect("parse");
    let at_prog =
        compile_predicate(&at_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(at_prog.code.iter().any(|i| matches!(
        i,
        Instr::IterPairEdgesRefInit {
            unordered: true,
            ..
        }
    )));
    let v1 = Value::tuple([Value::model("n1"), Value::int(1)]).expect("v1");
    let v2 = Value::tuple([Value::model("n2"), Value::int(1)]).expect("v2");
    let v3 = Value::tuple([Value::model("n3"), Value::int(2)]).expect("v3");
    let good = make_frame(
        &env,
        &[
            ("vs", Value::set([v1.clone(), v2.clone()])),
            (
                "es",
                Value::set([Value::tuple([v1.clone(), v2.clone()]).expect("e1")]),
            ),
        ],
    );
    let bad_edges = make_frame(
        &env,
        &[
            ("vs", Value::set([v1.clone(), v2.clone(), v3.clone()])),
            (
                "es",
                Value::set([
                    Value::tuple([v1.clone(), v3.clone()]).expect("e1"),
                    Value::tuple([v1.clone(), v2.clone(), Value::int(0)]).expect("e3"),
                ]),
            ),
        ],
    );
    let bad_target = make_frame(
        &env,
        &[
            ("vs", Value::set([v1.clone(), v2, v3.clone()])),
            ("es", Value::set([Value::tuple([v1, v3]).expect("e1")])),
        ],
    );
    assert_pred_parity("EdgesPairs", &env, &good, None, true);
    assert_pred_parity("EdgesPairs", &env, &bad_edges, None, true);
    assert_pred_parity("AllTargetsInVs", &env, &good, None, true);
    assert_pred_parity("AllTargetsInVs", &env, &bad_target, None, true);
}

#[test]
fn conditional_powerset_table_narrowing_parity() {
    let spec = r"---- MODULE CondPowersetTest ----
EXTENDS Integers, FiniteSets
CONSTANT Req
VARIABLE vs, r
Node(v) == v[1]
====
";
    let mut env = load_module_full(
        spec,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::FiniteSets)
            .with_variables(["vs", "r"]),
    );
    env.cache_value(
        "Req".to_owned(),
        Value::set([Value::model("n1"), Value::model("n2")]),
    );
    let native = Native::utf16();
    let dom = parse_expression("SUBSET vs").expect("dom");
    let g0 = parse_expression("Cardinality(delivered) >= 2").expect("g0");
    let g1 = parse_expression(r"r >= 3 => Req \subseteq {Node(v) : v \in delivered}").expect("g1");
    let assign = parse_expression("r").expect("assign");
    let slot = env.variables.slot("r").expect("slot");
    let body_ops = vec![
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g0,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g1,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Assign {
            slot,
            rhs: &assign,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "delivered",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    let vs = Value::set([
        Value::tuple([Value::model("n1"), Value::int(1)]).expect("v1"),
        Value::tuple([Value::model("n2"), Value::int(1)]).expect("v2"),
        Value::tuple([Value::model("n3"), Value::int(1)]).expect("v3"),
    ]);
    for (r_val, want) in [(2_i32, 4_usize), (3_i32, 2_usize)] {
        let cur = make_frame(&env, &[("vs", vs.clone()), ("r", Value::int(r_val))]);
        let (mut updates, mut ranges) = (Vec::new(), Vec::new());
        assert!(
            crate::vm::eval_multi_action(
                &multi,
                cur.compact_slots().expect("slots"),
                native,
                &mut updates,
                &mut ranges,
            )
            .is_some()
        );
        assert_eq!(ranges.len(), want, "r={r_val}");
    }
}

#[test]
fn unordered_forall_does_not_leak_into_nested_choose() {
    let env = base_env();
    let native = Native::utf16();
    let expr_src = r"\A i \in 1..(CHOOSE z \in s : TRUE) : i = 1";
    let expr = parse_expression(expr_src).expect("parse");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        !prog.code.iter().any(|i| matches!(
            i,
            Instr::IterSetInit {
                unordered: true,
                ..
            }
        )),
        "CHOOSE inside \\A domain must not inherit unordered set iteration"
    );
    let cur = make_frame(
        &env,
        &[(
            "s",
            Value::set([Value::int(3), Value::int(1), Value::int(2)]),
        )],
    );
    assert_pred_parity(expr_src, &env, &cur, None, true);
}

#[test]
fn backedge_and_call_budget_deopt_and_high_register_index_works() {
    use std::sync::Arc;

    use super::ir::{DeoptCircuitBreaker, VmProgram};
    use super::value::{AtomPool, VmShared};

    let native = Native::utf16();
    let shared = Arc::new(VmShared {
        id: VmShared::next_id(),
        atoms: AtomPool::default(),
        universes: Box::default(),
        fields: Box::default(),
        field_vals: Box::default(),
        record_layouts: Box::default(),
        func_layouts: Box::default(),
    });
    let make_prog = |code: Vec<Instr>, num_regs: u8| VmProgram {
        shared: Arc::clone(&shared),
        code: code.into_boxed_slice(),
        bitsets: Box::default(),
        consts: Box::default(),
        const_domains: Box::default(),
        const_domain_tables: Box::default(),
        rec_op_ids: Box::default(),
        parent_memo_sites: Box::default(),
        field_pairs: Box::default(),
        quorum_covers: Box::default(),
        read_mask: 0,
        primed_read_mask: 0,
        num_regs,
        num_refs: 0,
        num_iters: 0,
        num_set_iters: 0,
        num_memo_tables: 0,
        reads_primed: false,
        breaker: DeoptCircuitBreaker::default(),
    };

    // Infinite backward jump must deopt via back-edge budget.
    let loop_prog = make_prog(vec![Instr::Jump { target: 0 }], 1);
    assert!(eval_value(&loop_prog, &[], None, native).is_none());

    // Infinite subroutine call must deopt via call budget / stack limit.
    let call_prog = make_prog(vec![Instr::CallSub { target: 0 }], 1);
    assert!(eval_value(&call_prog, &[], None, native).is_none());

    // High register index (r255) works bounds-check-free in the fixed 256-slot bank.
    let high_reg_prog = make_prog(
        vec![
            Instr::LoadInt { dst: 255, imm: 42 },
            Instr::Return { src: 255 },
        ],
        255,
    );
    let val = eval_value(&high_reg_prog, &[], None, native).expect("high reg return");
    assert_eq!(val.as_int(), Some(42));
}

#[test]
fn multi_slot_vm_multi_action_cache_preserves_order_and_invalidation() {
    use super::eval_multi_action;

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_variables(["a", "b", "c"]);
    let native = Native::utf16();
    let dom = parse_expression("1..3").expect("parse dom");
    let guard = parse_expression("a + x <= b").expect("parse guard");
    let assign = parse_expression("a + x").expect("parse assign");
    let body_ops = vec![
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &guard,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Assign {
            slot: env.variables.slot("c").expect("slot"),
            rhs: &assign,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "x",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    assert_eq!(multi.program.read_mask.count_ones(), 2);

    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    let s1 = [
        Some(Value::int(1)),
        Some(Value::int(3)),
        Some(Value::int(10)),
    ];
    let s2 = [
        Some(Value::int(1)),
        Some(Value::int(3)),
        Some(Value::int(99)),
    ];
    let s3 = [
        Some(Value::int(5)),
        Some(Value::int(3)),
        Some(Value::int(99)),
    ];

    assert!(eval_multi_action(&multi, &s1, native, &mut updates, &mut ranges).is_some());
    let first_vals: Vec<_> = ranges
        .iter()
        .map(|&(st, en)| updates[st..en][0].1.as_int())
        .collect();
    assert_eq!(first_vals, vec![Some(2), Some(3)]);

    // Cache hit when only unread slot `c` changes: exact same binding order.
    assert!(eval_multi_action(&multi, &s2, native, &mut updates, &mut ranges).is_some());
    let hit_vals: Vec<_> = ranges
        .iter()
        .map(|&(st, en)| updates[st..en][0].1.as_int())
        .collect();
    assert_eq!(hit_vals, vec![Some(2), Some(3)]);

    // Cache miss + empty result when read slot `a` changes, then empty cache hit.
    assert!(eval_multi_action(&multi, &s3, native, &mut updates, &mut ranges).is_some());
    assert_eq!(ranges, Vec::new());
    assert!(eval_multi_action(&multi, &s3, native, &mut updates, &mut ranges).is_some());
    assert_eq!(ranges, Vec::new());
}

#[test]
fn memo_table_and_parent_epoch_respect_soundness_and_boundaries() {
    use super::ir::DeoptCircuitBreaker;
    use super::value::{AtomPool, VmScratch};
    use super::{RegVal, VmProgram, VmShared};

    let native = Native::utf16();
    let shared = Arc::new(VmShared {
        id: VmShared::next_id(),
        atoms: AtomPool::default(),
        universes: Box::default(),
        fields: Box::default(),
        field_vals: Box::default(),
        record_layouts: Box::default(),
        func_layouts: Box::default(),
    });
    // Program using MemoLoad/MemoStore (table 0, idx 0) and ParentMemoLoad/ParentMemoStore.
    let prog = VmProgram {
        shared,
        code: vec![
            Instr::LoadInt { dst: 0, imm: 0 },
            Instr::ParentMemoLoad {
                dst: 1,
                key: 0,
                site: 0,
                miss: 3,
            },
            Instr::Return { src: 1 },
            Instr::LoadSlotScalar {
                dst: 1,
                slot: 0,
                primed: false,
            },
            Instr::ParentMemoStore {
                val: 1,
                key: 0,
                site: 0,
            },
            Instr::Return { src: 1 },
        ]
        .into_boxed_slice(),
        bitsets: Box::default(),
        consts: Box::default(),
        const_domains: Box::default(),
        const_domain_tables: Box::default(),
        rec_op_ids: Box::default(),
        parent_memo_sites: vec![(0x1234_5678, u16::MAX, false)].into_boxed_slice(),
        field_pairs: Box::default(),
        quorum_covers: Box::default(),
        read_mask: 1,
        primed_read_mask: 0,
        num_regs: 2,
        num_refs: 0,
        num_iters: 0,
        num_set_iters: 0,
        num_memo_tables: 1,
        reads_primed: false,
        breaker: DeoptCircuitBreaker::default(),
    };
    let mut scratch = VmScratch::default();
    let s1 = [Some(Value::int(7))];
    let s2 = [Some(Value::int(42))];

    // Within one parent epoch, second call returns cached 7.
    scratch.begin_parent_epoch();
    let r1 = super::exec::run_program(
        &prog,
        &mut scratch,
        super::exec::SlotView::Owned(&s1),
        None,
        native,
    );
    assert!(matches!(r1, Some(RegVal::Int(7))));
    let r2 = super::exec::run_program(
        &prog,
        &mut scratch,
        super::exec::SlotView::Owned(&s2),
        None,
        native,
    );
    assert!(matches!(r2, Some(RegVal::Int(7))));
    scratch.end_parent_epoch();

    // Outside parent epoch (or in next epoch), never reads stale value.
    let r3 = super::exec::run_program(
        &prog,
        &mut scratch,
        super::exec::SlotView::Owned(&s2),
        None,
        native,
    );
    assert!(matches!(r3, Some(RegVal::Int(42))));
    scratch.begin_parent_epoch();
    let r4 = super::exec::run_program(
        &prog,
        &mut scratch,
        super::exec::SlotView::Owned(&s2),
        None,
        native,
    );
    assert!(matches!(r4, Some(RegVal::Int(42))));
    scratch.end_parent_epoch();
}

#[test]
fn target_memo_isolates_across_edges() {
    use super::ir::DeoptCircuitBreaker;
    use super::value::{AtomPool, VmScratch};
    use super::{RegVal, VmProgram, VmShared};

    let native = Native::utf16();
    let shared = Arc::new(VmShared {
        id: VmShared::next_id(),
        atoms: AtomPool::default(),
        universes: Box::default(),
        fields: Box::default(),
        field_vals: Box::default(),
        record_layouts: Box::default(),
        func_layouts: Box::default(),
    });
    let prog = VmProgram {
        shared,
        code: vec![
            Instr::LoadInt { dst: 0, imm: 0 },
            Instr::ParentMemoLoad {
                dst: 1,
                key: 0,
                site: 0,
                miss: 3,
            },
            Instr::Return { src: 1 },
            Instr::LoadSlotScalar {
                dst: 1,
                slot: 0,
                primed: true,
            },
            Instr::ParentMemoStore {
                val: 1,
                key: 0,
                site: 0,
            },
            Instr::Return { src: 1 },
        ]
        .into_boxed_slice(),
        bitsets: Box::default(),
        consts: Box::default(),
        const_domains: Box::default(),
        const_domain_tables: Box::default(),
        rec_op_ids: Box::default(),
        parent_memo_sites: vec![(0x5555_aaaa, u16::MAX, true)].into_boxed_slice(),
        field_pairs: Box::default(),
        quorum_covers: Box::default(),
        read_mask: 0,
        primed_read_mask: 1,
        num_regs: 2,
        num_refs: 0,
        num_iters: 0,
        num_set_iters: 0,
        num_memo_tables: 0,
        reads_primed: true,
        breaker: DeoptCircuitBreaker::default(),
    };
    let mut scratch = VmScratch::default();
    let cur = [Some(Value::int(1))];
    let t1 = [Some(Value::int(11))];
    let t2 = [Some(Value::int(22))];
    let run = |s: &mut VmScratch, t: &[Option<Value>]| {
        super::exec::run_program(
            &prog,
            s,
            super::exec::SlotView::Owned(&cur),
            Some(super::exec::SlotView::Owned(t)),
            native,
        )
    };
    scratch.target_memo.begin_epoch();
    assert!(matches!(run(&mut scratch, &t1), Some(RegVal::Int(11))));
    assert!(matches!(run(&mut scratch, &t2), Some(RegVal::Int(11))));
    scratch.target_memo.end_epoch();
    assert!(matches!(run(&mut scratch, &t2), Some(RegVal::Int(22))));
}

#[test]
fn shadowing_let_in_nested_loops_never_reuses_outer_loop_memo_key() {
    use super::eval_multi_action;
    use diodor_syntax::ExprKind;

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_variables(["x"]);
    let native = Native::utf16();
    // Nested loops bind `server` (outer) and `client` (inner), then a LET shadows `server`
    // with an expression depending on BOTH `server` and `client`.
    let body_expr = parse_expression(
        "\\E server \\in 1..2, client \\in 1..2 : \
         LET server == (IF server = 1 THEN client ELSE client + 10) IN \
         (\\E k \\in {server} : k = client \\/ k = client + 10)",
    )
    .expect("parse shadowing let");
    let ExprKind::Quantifier {
        bindings: diodor_syntax::QuantifierBindings::Bounded(bounds),
        body,
        ..
    } = &body_expr.kind
    else {
        panic!("expected bounded exists");
    };
    let ExprKind::Let {
        definitions,
        body: guard_expr,
    } = &body.kind
    else {
        panic!("expected let");
    };
    let rhs = parse_expression("server").expect("parse rhs");
    let let_op =
        crate::relation::compiled::DirectOp::Let(Box::new(crate::relation::compiled::DirectLet {
            definitions,
            scope: Scope::default(),
            reads_primed: false,
            ops: vec![
                crate::relation::compiled::DirectOp::Guard(
                    crate::relation::compiled_fast::CompiledGuard {
                        expr: guard_expr,
                        kind: crate::relation::compiled_fast::GuardKind::Expr,
                    },
                ),
                crate::relation::compiled::DirectOp::Assign {
                    slot: env.variables.slot("x").expect("slot"),
                    rhs: &rhs,
                    fast: crate::relation::compiled_fast::FastRhs::Expr,
                    reads_primed: false,
                },
            ],
        }));
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Ast(bounds),
        &[let_op],
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    let cur = [Some(Value::int(0))];
    assert!(eval_multi_action(&multi, &cur, native, &mut updates, &mut ranges).is_some());
    let mut vals: Vec<i32> = ranges
        .iter()
        .map(|&(st, en)| updates[st..en][0].1.as_int().expect("int"))
        .collect();
    vals.sort_unstable();
    assert_eq!(vals, vec![1, 2, 11, 12]);
}

#[test]
fn set_field_index_iter_emits_and_matches_ast() {
    let env = base_env();
    let native = Native::utf16();
    let src = "\\E m \\in {x \\in msgs : x.type = \"P2b\"} : m.ballot = 2";
    let expr = parse_expression(src).expect("parse expr");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::IterSetFieldInit { .. })),
        "expected IterSetFieldInit in compiled bytecode"
    );
    let msgs = Value::set([
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(1))]).unwrap(),
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(2))]).unwrap(),
        Value::record([("type", Value::string("P2b")), ("ballot", Value::int(2))]).unwrap(),
    ]);
    let frame = make_frame(&env, &[("msgs", msgs)]);
    assert_pred_parity(src, &env, &frame, None, true);

    let forall_src = "\\A m \\in {x \\in msgs : x.type = \"P2b\"} : m.ballot >= 1";
    let forall_expr = parse_expression(forall_src).expect("parse forall");
    let forall_prog =
        compile_predicate(&forall_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        forall_prog.code.iter().any(|i| matches!(
            i,
            Instr::IterSetFieldInit {
                unordered: true,
                ..
            }
        )),
        "expected unordered IterSetFieldInit for \\A"
    );
    assert_pred_parity(forall_src, &env, &frame, None, true);

    let two_src = "\\E m \\in {y \\in {x \\in msgs : x.type = \"P2b\"} : y.ballot = 2 /\\ y.ballot > 0} : m.type = \"P2b\"";
    let two_expr = parse_expression(two_src).expect("parse two-field");
    let two_prog =
        compile_predicate(&two_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        two_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterSetField2Init { .. })),
        "expected IterSetField2Init for nested 2-field record filter"
    );
    assert_pred_parity(two_src, &env, &frame, None, true);
}

#[test]
fn atom_pool_and_universe_canon_id_dense_lookup_handles_deep_clone_and_misses() {
    use super::value::{AtomPool, Universe};

    let native = Native::utf16();
    let mut pool = AtomPool::default();
    let s_a = Value::string("alpha_canon");
    let s_b = Value::string("beta_canon");
    let m_a = Value::model("n1_canon");
    let m_b = Value::model("n2_canon");
    let first_str_id = pool.intern_value(&s_a).expect("intern str a");
    let second_str_id = pool.intern_value(&s_b).expect("intern str b");
    let first_model_id = pool.intern_value(&m_a).expect("intern model a");
    let second_model_id = pool.intern_value(&m_b).expect("intern model b");

    // Deep-cloned values have distinct Arc pointers but identical canon_id.
    assert_eq!(
        pool.lookup_value(&s_a.deep_clone_unique()),
        Some(first_str_id)
    );
    assert_eq!(
        pool.lookup_value(&s_b.deep_clone_unique()),
        Some(second_str_id)
    );
    assert_eq!(
        pool.lookup_value(&m_a.deep_clone_unique()),
        Some(first_model_id)
    );
    assert_eq!(
        pool.lookup_value(&m_b.deep_clone_unique()),
        Some(second_model_id)
    );
    // String vs model with identical spelling must never collide.
    assert_eq!(pool.lookup_value(&Value::model("alpha_canon")), None);
    assert_eq!(pool.lookup_value(&Value::string("n1_canon")), None);
    assert_eq!(pool.lookup_value(&Value::int(42)), None);

    let set = Value::set([m_a.clone(), m_b.clone()]);
    let univ = Universe::from_set(&set, &mut pool, native).expect("model universe");
    let b_a = univ.bit_of_value(&m_a.deep_clone_unique(), &pool);
    let b_b = univ.bit_of_value(&m_b.deep_clone_unique(), &pool);
    assert!(b_a.is_some() && b_b.is_some() && b_a != b_b);
    assert_eq!(
        univ.bit_of_value(&Value::model("missing_canon"), &pool),
        None
    );
    assert_eq!(univ.bit_of_value(&Value::string("n1_canon"), &pool), None);
}

#[test]
fn dag_descendants_emits_bitset_instr_and_falls_back_safely_on_cycles_and_bad_edges() {
    let (env, cur) = build_sailfish_dag_test_fixture();
    let native = Native::utf16();
    let expr = parse_expression("Descendants(dag, {<<n2, 2>>})").expect("parse");
    let prog = compile_expr(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::DagDescendants { .. })),
        "expected DagDescendants instruction for Descendants(dag, ...)"
    );
    assert_val_parity("Descendants(dag, {<<n2, 2>>})", &env, &cur, None, true);
    assert_val_parity("Descendants(dag, {<<>>})", &env, &cur, None, true);
    assert_val_parity("Descendants(dag, {})", &env, &cur, None, true);

    // Cycle in edges must fail closed (deopt -> None) rather than hanging or returning wrong set.
    let v1 = Value::int(1);
    let v2 = Value::int(2);
    let cyc_verts = Value::set([v1.clone(), v2.clone()]);
    let cyc_edges = Value::set([
        Value::tuple([v1.clone(), v2.clone()]).unwrap(),
        Value::tuple([v2.clone(), v1.clone()]).unwrap(),
    ]);
    let cyc_frame = make_frame(&env, &[("vs", cyc_verts), ("es", cyc_edges)]);
    let cyc_expr = parse_expression("Descendants(dag, {1})").expect("parse cyc");
    let cyc_prog =
        compile_expr(&cyc_expr, &env, &Scope::default(), native, false).expect("compile");
    let cyc_res = eval_value(&cyc_prog, cyc_frame.compact_slots().unwrap(), None, native);
    assert!(cyc_res.is_none(), "cyclic graph must fail closed and deopt");

    // Malformed edge (non-2-tuple) must also fail closed and deopt.
    let bad_edges = Value::set([Value::tuple([v1.clone(), v2.clone(), v1.clone()]).unwrap()]);
    let bad_frame = make_frame(&env, &[("vs", Value::set([v1, v2])), ("es", bad_edges)]);
    let malformed_res = eval_value(&cyc_prog, bad_frame.compact_slots().unwrap(), None, native);
    assert!(
        malformed_res.is_none(),
        "malformed edge must fail closed and deopt"
    );
}

#[test]
fn dag_linearize_fuses_both_forms_and_deopts_on_cycles_and_bad_graphs() {
    let (env, cur) = build_sailfish_dag_test_fixture();
    let native = Native::utf16();
    let expr = parse_expression("Linearize(dag, <<n2, 2>>)").expect("parse");
    let prog = compile_expr(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::DagLinInit { .. }))
            && prog.code.iter().any(|i| matches!(
                i,
                Instr::DagLinRun {
                    exact_max: false,
                    ..
                }
            )),
        "expected DagLinInit/DagLinRun for Sailfish Linearize, got: {:?}",
        prog.code
    );
    assert_val_parity("Linearize(dag, <<n2, 2>>)", &env, &cur, None, true);
    assert_val_parity("Linearize(dag, <<n1, 1>>)", &env, &cur, None, true);
    assert_val_parity("Linearize(<<{<<>>}, {}>>, <<>>)", &env, &cur, None, true);

    let env1 = build_sailfish_form1_env();
    let prog1 = compile_expr(&expr, &env1, &Scope::default(), native, false).expect("compile f1");
    assert!(
        prog1.code.iter().any(|i| matches!(
            i,
            Instr::DagLinRun {
                exact_max: true,
                ..
            }
        )),
        "expected exact_max DagLinRun for BlockDag Form 1, got: {:?}",
        prog1.code
    );
    assert_val_parity("Linearize(dag, <<n2, 2>>)", &env1, &cur, None, true);
    assert_val_parity("Linearize(dag, <<n1, 1>>)", &env1, &cur, None, true);
    assert_dag_linearize_deopts(&env1, &prog1, native);
}

fn build_sailfish_form1_env() -> Environment<'static, 'static> {
    let form1_src: &'static str = Box::leak(
        SAILFISH_DAG_TEST_SPEC
            .replace(
                "PreviousLeader(d, r) == CHOOSE l \\in Vertices(d) :\n    /\\ IsLeader(l)\n    /\\ \\A l2 \\in Vertices(d) : (IsLeader(l2) /\\ Round(l2) < r) => Round(l2) <= Round(l)",
                "Max(S) == CHOOSE x \\in S : \\A y \\in S : y <= x\nPreviousLeader(d, r) == CHOOSE l \\in Vertices(d) :\n    /\\ IsLeader(l)\n    /\\ Round(l) = Max({Round(l2) : l2 \\in {l2 \\in Vertices(d) : IsLeader(l2) /\\ Round(l2) < r}})",
            )
            .into_boxed_str(),
    );
    let mut env1 = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_variables(["vs", "es", "round", "log"]);
    for n in ["n1", "n2", "n3"] {
        env1.cache_value(n.to_owned(), Value::model(n));
    }
    load_module_full(form1_src, env1)
}

fn assert_dag_linearize_deopts(
    env1: &Environment<'_, '_>,
    prog1: &super::VmProgram,
    native: Native<'_>,
) {
    let (n1, n2) = (Value::model("n1"), Value::model("n2"));
    let v11 = Value::tuple([n1, Value::int(1)]).unwrap();
    let v22 = Value::tuple([n2, Value::int(2)]).unwrap();
    let genesis = Value::empty_tuple();
    let cyc_edges = Value::set([
        Value::tuple([v22.clone(), v11.clone()]).unwrap(),
        Value::tuple([v11.clone(), v22.clone()]).unwrap(),
    ]);
    let cyc_frame = make_frame(
        env1,
        &[
            (
                "vs",
                Value::set([genesis.clone(), v11.clone(), v22.clone()]),
            ),
            ("es", cyc_edges),
        ],
    );
    assert!(
        eval_value(prog1, cyc_frame.compact_slots().unwrap(), None, native).is_none(),
        "cyclic DAG must deopt"
    );
    let bad_edges =
        Value::set([Value::tuple([v22.clone(), v11.clone(), genesis.clone()]).unwrap()]);
    let bad_frame = make_frame(
        env1,
        &[
            ("vs", Value::set([genesis.clone(), v11.clone(), v22])),
            ("es", bad_edges),
        ],
    );
    assert!(
        eval_value(prog1, bad_frame.compact_slots().unwrap(), None, native).is_none(),
        "malformed edge must deopt"
    );
    let missing_frame = make_frame(
        env1,
        &[
            ("vs", Value::set([genesis, v11])),
            ("es", Value::empty_set()),
        ],
    );
    assert!(
        eval_value(prog1, missing_frame.compact_slots().unwrap(), None, native).is_none(),
        "missing leader vertex must deopt"
    );
}

#[test]
fn split_reg_file_isolates_scalar_and_boxed_banks_and_clears_dirty_slots() {
    use super::value::{RegFile, RegVal, ScalarReg};

    let mut regs = RegFile::default();
    let boxed_a = Value::tuple([Value::int(1), Value::int(2)]).unwrap();
    let boxed_b = Value::set([Value::int(3), Value::int(4)]);

    // Store boxed values across different 64-bit dirty-mask words (0 and 200).
    regs.set_boxed(3, boxed_a.clone());
    regs.set_boxed(200, boxed_b.clone());
    assert!(matches!(regs.get(3), ScalarReg::Boxed));
    assert_eq!(
        regs.get_boxed(3).map(|v| v.same_representation(&boxed_a)),
        Some(true)
    );
    assert_eq!(
        regs.get_boxed(200).map(|v| v.same_representation(&boxed_b)),
        Some(true)
    );

    // Copy boxed register to another slot and verify both banks agree.
    regs.copy_reg(130, 3);
    assert!(matches!(regs.get(130), ScalarReg::Boxed));
    assert_eq!(
        regs.get_boxed(130).map(|v| v.same_representation(&boxed_a)),
        Some(true)
    );

    // Overwrite a boxed slot with a scalar without disturbing other boxed slots.
    regs.set_int(3, 42);
    assert!(matches!(regs.get(3), ScalarReg::Int(42)));
    assert!(matches!(regs.get_reg_val(3), RegVal::Int(42)));
    assert!(matches!(regs.take_reg_val(130), RegVal::Boxed(v) if v.same_representation(&boxed_a)));
    assert!(matches!(regs.get(130), ScalarReg::Empty));
    assert!(regs.get_boxed(130).is_none());

    // Copy scalar register and verify zero-boxed behavior.
    regs.set_bitset(10, 2, 0b1011);
    regs.copy_reg(11, 10);
    assert!(matches!(
        regs.get(11),
        ScalarReg::Bitset64 {
            univ: 2,
            bits: 0b1011
        }
    ));

    // Clear must reset all scalars and every dirty boxed slot (including overwritten slot 3 and 200).
    regs.clear();
    assert!(matches!(regs.get(3), ScalarReg::Empty));
    assert!(matches!(regs.get(11), ScalarReg::Empty));
    assert!(matches!(regs.get(200), ScalarReg::Empty));
    assert!(regs.get_boxed(3).is_none());
    assert!(regs.get_boxed(200).is_none());
}

#[test]
fn primed_read_mask_and_projected_verdict_cache_soundness() {
    use super::{compile_predicate, eval_bool_action_prop};

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_variables(["x", "y", "z"]);
    let native = Native::utf16();
    // Reads cur[x], next[y], and UNCHANGED z (cur[z] & next[z]) via a loop so cache is eligible.
    let expr = parse_expression(r"(\E i \in 1..3 : i = x /\ y' = i + 1) /\ UNCHANGED z")
        .expect("parse expr");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, true)
        .expect("compile action prop");
    let sx = env.variables.slot("x").expect("x");
    let sy = env.variables.slot("y").expect("y");
    let sz = env.variables.slot("z").expect("z");
    assert_ne!(prog.read_mask & (1_u64 << sx), 0);
    assert_ne!(prog.read_mask & (1_u64 << sz), 0);
    assert_eq!(prog.read_mask & (1_u64 << sy), 0);
    assert_ne!(prog.primed_read_mask & (1_u64 << sy), 0);
    assert_ne!(prog.primed_read_mask & (1_u64 << sz), 0);
    assert_eq!(prog.primed_read_mask & (1_u64 << sx), 0);

    let cur1 = [
        Some(Value::int(2)),
        Some(Value::int(10)),
        Some(Value::int(7)),
    ];
    let nxt1 = [
        Some(Value::int(99)),
        Some(Value::int(3)),
        Some(Value::int(7)),
    ];
    let cur2 = [
        Some(Value::int(2)),
        Some(Value::int(55)),
        Some(Value::int(7)),
    ];
    let nxt2 = [
        Some(Value::int(88)),
        Some(Value::int(4)),
        Some(Value::int(7)),
    ];

    assert_eq!(
        eval_bool_action_prop(&prog, &cur1, &nxt1, native),
        Some(true)
    );
    // Unread slots cur[y] and next[x] changed; projected key matches -> true.
    assert_eq!(
        eval_bool_action_prop(&prog, &cur2, &nxt1, native),
        Some(true)
    );
    // Projected slot next[y] changed -> false.
    assert_eq!(
        eval_bool_action_prop(&prog, &cur2, &nxt2, native),
        Some(false)
    );
    crate::clear_worker_caches();
    assert_eq!(
        eval_bool_action_prop(&prog, &cur1, &nxt1, native),
        Some(true)
    );
}

#[test]
fn witness_narrowing_direct_and_affine_parity() {
    use super::{compile_predicate, eval_bool};

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_variables(["c", "x"]);
    let native = Native::utf16();

    // Direct equality witness: `\A k \in 0..5 : (k = c' /\ c' > 1) => k >= 2`
    let direct =
        parse_expression(r"\A k \in 0..5 : (k = c' /\ c' > 1) => k >= 2").expect("parse direct");
    let prog_d =
        compile_predicate(&direct, &env, &Scope::default(), native, true).expect("compile direct");
    assert_eq!(prog_d.num_iters, 0, "direct witness should eliminate loop");
    for c_next in [-1, 0, 1, 2, 5, 6] {
        let cur = [Some(Value::int(0)), Some(Value::int(0))];
        let nxt = [Some(Value::int(c_next)), Some(Value::int(0))];
        assert_eq!(eval_bool(&prog_d, &cur, Some(&nxt), native), Some(true));
    }

    // Affine witness: `\E d \in 1..3 : c' = c + d /\ x' = d`
    let affine = parse_expression(r"\E d \in 1..3 : c' = c + d /\ x' = d").expect("parse affine");
    let prog_a =
        compile_predicate(&affine, &env, &Scope::default(), native, true).expect("compile affine");
    assert_eq!(prog_a.num_iters, 0, "affine witness should eliminate loop");
    let cur = [Some(Value::int(10)), Some(Value::int(0))];
    assert_eq!(
        eval_bool(
            &prog_a,
            &cur,
            Some(&[Some(Value::int(12)), Some(Value::int(2))]),
            native
        ),
        Some(true)
    );
    assert_eq!(
        eval_bool(
            &prog_a,
            &cur,
            Some(&[Some(Value::int(12)), Some(Value::int(3))]),
            native
        ),
        Some(false)
    );
    assert_eq!(
        eval_bool(
            &prog_a,
            &cur,
            Some(&[Some(Value::int(14)), Some(Value::int(4))]),
            native
        ),
        Some(false)
    );
    // Overflow deopt parity: `i32::MAX + d` must deopt rather than return false.
    let ov_cur = [Some(Value::int(i32::MAX)), Some(Value::int(0))];
    assert_eq!(
        eval_bool(
            &prog_a,
            &ov_cur,
            Some(&[Some(Value::int(0)), Some(Value::int(1))]),
            native
        ),
        None
    );
}

#[test]
fn make_tuple2_make_set1_and_choose_min_max_pair_parity() {
    use super::{compile_expr, eval_value};

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Sequences)
        .with_variables(["x", "y"]);
    let native = Native::utf16();

    let pair_expr = parse_expression("<<x, y>>").expect("parse pair");
    let pair_prog =
        compile_expr(&pair_expr, &env, &Scope::default(), native, false).expect("compile pair");
    assert!(
        pair_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::MakeTuple2 { .. })),
        "expected MakeTuple2 instruction"
    );

    let set1_expr = parse_expression("{x}").expect("parse set1");
    let set1_prog =
        compile_expr(&set1_expr, &env, &Scope::default(), native, false).expect("compile set1");
    assert!(
        set1_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::MakeSet1 { .. })),
        "expected MakeSet1 instruction"
    );

    let min_expr = parse_expression(r"LET S == {x, y} IN CHOOSE a \in S : \A b \in S : a <= b")
        .expect("parse min");
    let min_prog =
        compile_expr(&min_expr, &env, &Scope::default(), native, false).expect("compile min");
    assert_eq!(
        min_prog.num_iters, 0,
        "Min({{x, y}}) should eliminate loops"
    );

    let cur = [Some(Value::int(7)), Some(Value::int(3))];
    let p1 = eval_value(&pair_prog, &cur, None, native).expect("eval pair 1");
    let p2 = eval_value(&pair_prog, &cur, None, native).expect("eval pair 2");
    assert!(p1.ptr_eq(&p2), "Tuple2Cache should return shared Arc");
    let s1 = eval_value(&set1_prog, &cur, None, native).expect("eval set1");
    assert!(native.eq(&s1, &Value::set([Value::int(7)])).expect("eq"));
    let min_v = eval_value(&min_prog, &cur, None, native).expect("eval min");
    assert_eq!(min_v.as_int(), Some(3));
}

#[test]
fn seq_identity_slice_and_concat_cache_parity() {
    use super::{compile_expr, eval_value};

    let env = Environment::new(ValueFrame::new())
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Sequences)
        .with_variables(["s", "t"]);
    let native = Native::utf16();

    let slice_expr = parse_expression("SubSeq(s, 1, Len(s))").expect("parse slice");
    let slice_prog =
        compile_expr(&slice_expr, &env, &Scope::default(), native, false).expect("compile slice");
    let concat_expr = parse_expression(r"s \o t").expect("parse concat");
    let concat_prog =
        compile_expr(&concat_expr, &env, &Scope::default(), native, false).expect("compile concat");

    let s = Value::tuple([Value::int(10), Value::int(20)]).expect("tuple");
    let empty = Value::empty_tuple();
    let cur_empty = [Some(s.clone()), Some(empty)];
    let sliced = eval_value(&slice_prog, &cur_empty, None, native).expect("eval slice");
    assert!(sliced.ptr_eq(&s), "full slice should reuse source tuple");
    let cat_empty = eval_value(&concat_prog, &cur_empty, None, native).expect("eval concat empty");
    assert!(
        cat_empty.ptr_eq(&s),
        "concat with empty rhs should reuse lhs tuple"
    );

    let t = Value::tuple([Value::int(30)]).expect("tuple");
    let cur_both = [Some(s), Some(t)];
    let c1 = eval_value(&concat_prog, &cur_both, None, native).expect("eval concat 1");
    let c2 = eval_value(&concat_prog, &cur_both, None, native).expect("eval concat 2");
    assert!(c1.ptr_eq(&c2), "cached concat should return shared Arc");
    let expected = Value::tuple([Value::int(10), Value::int(20), Value::int(30)]).expect("tuple");
    assert!(native.eq(&c1, &expected).expect("eq"));
}

#[test]
fn fastpaxos_coverage_distinct_card_and_two_field_forall_parity() {
    use super::{compile_expr, compile_predicate, eval_value};

    let (env, r1, r2, r3, v1, v2) = build_fastpaxos_opt_env();
    let native = Native::utf16();
    let specs = [
        ("CheckCov", true),
        ("CheckCard", false),
        ("NoP2a", false),
        ("NoDup", false),
    ];
    let progs: Vec<_> = specs
        .iter()
        .map(|&(src, _)| {
            let e = parse_expression(src).expect("parse");
            compile_predicate(&e, &env, &Scope::default(), native, false).expect("compile")
        })
        .collect();
    assert!(
        progs[0]
            .code
            .iter()
            .any(|i| matches!(i, Instr::BitsetSubset { .. }))
    );
    assert!(
        progs[1]
            .code
            .iter()
            .any(|i| matches!(i, Instr::BitsetCard { .. }))
    );
    assert!(
        progs[2]
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterSetField2Init { .. }))
    );
    assert!(
        progs[3]
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterSetField2Init { .. }))
    );

    let p2b = |bal: i32, acc: &Value, val: &Value| {
        Value::record([
            ("type", Value::string("P2b")),
            ("ballot", Value::int(bal)),
            ("acceptor", acc.clone()),
            ("value", val.clone()),
        ])
        .expect("rec")
    };
    let p2a = |bal: i32| {
        Value::record([("type", Value::string("P2a")), ("ballot", Value::int(bal))]).expect("rec")
    };
    let states = [
        Value::empty_set(),
        Value::set([p2b(1, &r1, &v1), p2a(2)]),
        Value::set([p2b(1, &r1, &v1), p2b(1, &r2, &v2), p2a(1)]),
        Value::set([p2b(1, &r2, &v1), p2b(1, &r3, &v1)]),
    ];
    for msgs in states {
        let frame = make_frame(
            &env,
            &[("msgs", msgs), ("b", Value::int(1)), ("a", r1.clone())],
        );
        for &(src, _) in &specs {
            assert_val_parity(src, &env, &frame, None, false);
        }
    }
    let card_direct = parse_expression(r#"CardV({"r1", "r2"})"#).expect("card direct");
    let card_direct_p =
        compile_expr(&card_direct, &env, &Scope::default(), native, false).expect("compile card");
    let oob_msgs = Value::set([p2b(1, &r1, &Value::string("other"))]);
    let oob_frame = make_frame(&env, &[("msgs", oob_msgs), ("b", Value::int(1)), ("a", r1)]);
    assert!(
        eval_value(
            &card_direct_p,
            oob_frame.compact_slots().expect("s"),
            None,
            native
        )
        .is_none()
    );
}

fn build_fastpaxos_opt_env() -> (
    Environment<'static, 'static>,
    Value,
    Value,
    Value,
    Value,
    Value,
) {
    let src = r#"---- MODULE FastPaxosOptTest ----
EXTENDS Naturals, FiniteSets
CONSTANTS Replicas, Values, Quorums
VARIABLE msgs, b, a
p2a == {m \in msgs : m.type = "P2a"}
p2b == {m \in msgs : m.type = "P2b"}
M(q) == {m \in p2b : m.ballot = b /\ m.acceptor \in q}
Cov(q) == \A r \in q : \E m \in M(q) : m.acceptor = r
CardV(q) == Cardinality({w \in Values : \E m \in M(q) : w = m.value})
NoP2a == \A m \in p2a : m.ballot # b
NoDup == \A n \in p2b : ~(n.ballot = b /\ n.acceptor = a)
CheckCov == \E q \in Quorums : Cov(q)
CheckCard == \E q \in Quorums : CardV(q) = 2
===="#;
    let r1 = Value::string("r1");
    let r2 = Value::string("r2");
    let r3 = Value::string("r3");
    let v1 = Value::string("v1");
    let v2 = Value::string("v2");
    let mut env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["msgs", "b", "a"]);
    env.cache_value(
        "Replicas".to_owned(),
        Value::set([r1.clone(), r2.clone(), r3.clone()]),
    );
    env.cache_value("Values".to_owned(), Value::set([v1.clone(), v2.clone()]));
    env.cache_value(
        "Quorums".to_owned(),
        Value::set([
            Value::set([r1.clone(), r2.clone()]),
            Value::set([r2.clone(), r3.clone()]),
        ]),
    );
    (load_module_full(src, env), r1, r2, r3, v1, v2)
}

#[test]
fn raft_flattened_if_unrolled_forall_and_leading_invariant_guard_parity() {
    use super::{MultiBounds, compile_multi_action, eval_multi_action};
    use crate::relation::compiled::{DirectLet, DirectOp};
    use crate::relation::compiled_fast::{CompiledGuard, FastRhs, GuardKind};

    let (env, s1, s2) = build_raft_flat_opt_env();
    let native = Native::utf16();
    let dom = parse_expression("SUBSET Server").expect("dom");
    let g_req = parse_expression(r#""s1" \in v"#).expect("g_req");
    let g_fa = parse_expression(
        r#"\A j \in v : LastTerm(IF j = "s1" THEN log1 ELSE log2) <= LastTerm(IF "s1" = "s1" THEN log1 ELSE log2) /\ (IF j = "s1" THEN term1 ELSE term2) <= term1"#,
    )
    .expect("g_fa");
    let g_quo = parse_expression(r"v \in Quorum").expect("g_quo");
    let let_expr = parse_expression(r#"LET t == TermOf("s1") IN t > 0"#).expect("let");
    let diodor_syntax::ExprKind::Let { definitions, body } = &let_expr.kind else {
        panic!("expected LET");
    };
    let rhs = parse_expression("v").expect("rhs");
    let guard = |expr| {
        DirectOp::Guard(CompiledGuard {
            expr,
            kind: GuardKind::Expr,
        })
    };
    let body_ops = vec![
        guard(&g_req),
        guard(&g_fa),
        guard(&g_quo),
        DirectOp::Let(Box::new(DirectLet {
            definitions: definitions.as_slice(),
            scope: Scope::default(),
            reads_primed: false,
            ops: vec![guard(body)],
        })),
        DirectOp::Assign {
            slot: env.variables.slot("out").expect("out slot"),
            rhs: &rhs,
            fast: FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let prog = compile_multi_action(
        &[],
        &[],
        MultiBounds::Dynamic {
            var: "v",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    assert!(
        prog.program
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPowerSetBitsetMinCard { .. }))
    );
    assert!(
        !prog
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::BoxIndex { .. } | Instr::BoxField { .. }))
    );

    let rec = |t: i32| Value::record([("term", Value::int(t))]).expect("rec");
    let l1 = Value::tuple([rec(2)]).expect("l1");
    let l2 = Value::tuple([rec(1)]).expect("l2");
    for t1 in [0, 2] {
        let frame = make_frame(
            &env,
            &[
                ("log1", l1.clone()),
                ("log2", l2.clone()),
                ("term1", Value::int(t1)),
                ("term2", Value::int(1)),
                ("cfg", Value::set([s1.clone(), s2.clone()])),
                ("out", Value::empty_set()),
            ],
        );
        let (mut updates, mut ranges) = (Vec::new(), Vec::new());
        eval_multi_action(
            &prog,
            frame.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .expect("eval multi");
        assert_eq!(ranges.len(), usize::from(t1 > 0));
    }
}

fn build_raft_flat_opt_env() -> (Environment<'static, 'static>, Value, Value) {
    let src = r#"---- MODULE RaftFlatOptTest ----
EXTENDS Naturals, FiniteSets, Sequences
VARIABLE log1, log2, term1, term2, cfg, out
Server == {"s1", "s2"}
TermOf(x) == IF x = "s1" THEN term1 ELSE term2
LastTerm(xl) == IF Len(xl) = 0 THEN 0 ELSE xl[Len(xl)].term
Quorum == {sub \in SUBSET cfg : Cardinality(sub) * 2 > Cardinality(cfg)}
===="#;
    let s1 = Value::string("s1");
    let s2 = Value::string("s2");
    let env = Environment::default()
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::FiniteSets)
        .with_standard(StandardModule::Sequences)
        .with_variables(["log1", "log2", "term1", "term2", "cfg", "out"]);
    (load_module_full(src, env), s1, s2)
}

#[test]
fn closed_record_universe_bitset_roundtrip_and_membership() {
    use super::value::{AtomPool, Universe};

    let native = Native::utf16();
    let mut pool = AtomPool::default();
    let rec_commit = Value::record([("kind", Value::string("commit"))]).expect("rec");
    let rec_abort = Value::record([("kind", Value::string("abort"))]).expect("rec");
    let rec_prep = Value::record([
        ("from", Value::model("p1")),
        ("kind", Value::string("prepared")),
    ])
    .expect("rec");
    let rec_other = Value::record([("kind", Value::string("other"))]).expect("rec");
    let dom = Value::set([rec_commit.clone(), rec_abort, rec_prep.clone()]);
    let univ = Universe::from_set(&dom, &mut pool, native).expect("record universe");
    assert_eq!(univ.elems.len(), 3);
    assert_eq!(univ.full_mask, 0b111);
    assert!(univ.bit_of_value(&rec_other, &pool).is_none());
    let sub = Value::set([rec_commit, rec_prep]);
    let mask = univ.value_to_mask(&sub, &pool).expect("sub mask");
    assert_eq!(mask.count_ones(), 2);
    let restored = univ.mask_to_value(mask);
    assert!(native.eq(&restored, &sub).expect("eq"));
}

#[test]
fn borrow_slot_index_field_unbox_and_enabled_vm_parity() {
    let src = r"---- MODULE EnabledAndFieldFuseTest ----
EXTENDS Naturals, Sequences
VARIABLE log, dirty, x
LastTerm(xl) == IF Len(xl) = 0 THEN 0 ELSE xl[Len(xl)].term
Flush == /\ dirty
         /\ dirty' = FALSE
         /\ LET nx == x + 1 IN x' = nx
         /\ UNCHANGED log
SeekPos(p) == /\ x' = p
              /\ IF p > 0 THEN /\ ~dirty /\ LET d == x' IN dirty' = (d > 10) ELSE UNCHANGED dirty
              /\ UNCHANGED log
==== ";
    let env = load_module_full(
        src,
        Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Sequences)
            .with_variables(["log", "dirty", "x"]),
    );
    let native = Native::utf16();
    let pred = parse_expression("LastTerm(log) = 3").expect("parse");
    let prog =
        compile_predicate(&pred, &env, &Scope::default(), native, false).expect("compile LastTerm");
    assert!(
        prog.code.iter().any(|i| matches!(
            i,
            Instr::BorrowSlotIndexFieldUnbox { .. } | Instr::BorrowIndexFieldUnbox { .. }
        )),
        "expected fused index+field unbox opcode in {:?}",
        prog.code
    );
    let rec = |t: i32| Value::record([("term", Value::int(t))]).expect("rec");
    let l = Value::tuple([rec(1), rec(3)]).expect("log");
    let frame_dirty = make_frame(
        &env,
        &[
            ("log", l.clone()),
            ("dirty", Value::bool(true)),
            ("x", Value::int(2)),
        ],
    );
    let frame_clean = make_frame(
        &env,
        &[
            ("log", l),
            ("dirty", Value::bool(false)),
            ("x", Value::int(2)),
        ],
    );
    assert_eq!(
        eval_bool(
            &prog,
            frame_dirty.compact_slots().expect("slots"),
            None,
            native
        ),
        Some(true)
    );
    // Compiled ENABLED programs are cached by expression address, so both must stay alive.
    let enabled = ["ENABLED Flush", "ENABLED SeekPos(x)"]
        .map(|expr_src| (expr_src, parse_expression(expr_src).expect("parse")));
    for (expr_src, e) in &enabled {
        let ep =
            compile_predicate(e, &env, &Scope::default(), native, false).expect("compile ENABLED");
        for frame in [&frame_dirty, &frame_clean] {
            let vm_val = eval_bool(&ep, frame.compact_slots().expect("slots"), None, native);
            let mut eval = Evaluator::new(native);
            let ast_val = eval
                .predicate(e, Context::new(&env, frame))
                .expect("ast enabled");
            assert_eq!(vm_val, Some(ast_val), "ENABLED parity for {expr_src}");
        }
    }
}

#[test]
fn unordered_set_box_iter_small_set_eq_and_bitset_unbox_cache_parity() {
    let module = r"
---- MODULE SetFastPaths ----
EXTENDS Integers
CONSTANTS S1, S2, S3
VARIABLES board, cfg
Servers == {S1, S2, S3}
MovePairs == {<<pc, {<<q[1] + 1, q[2]>> : q \in pc}>> : pc \in board}
FreePairs == {<<pc, m>> \in MovePairs : m \cap (UNION (board \ {pc})) = {}}
UpdatedBoards == {(board \ {pc}) \cup {m} : <<pc, m>> \in FreePairs}
HasGoal == {<<1, 0>>, <<1, 1>>} \in board
InCfg == S1 \in cfg /\ cfg \subseteq Servers
====
";
    let mut base_env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["board", "cfg"]);
    base_env.cache_value("S1".to_owned(), Value::model("S1"));
    base_env.cache_value("S2".to_owned(), Value::model("S2"));
    base_env.cache_value("S3".to_owned(), Value::model("S3"));
    let env = load_module_full(module, base_env);
    let native = Native::utf16();
    let pair = |a: i32, b: i32| Value::tuple([Value::int(a), Value::int(b)]).expect("pair");
    let p1 = Value::set([pair(0, 0), pair(0, 1)]);
    let p2 = Value::set([pair(2, 0), pair(2, 1)]);
    let board = Value::set([p1, p2]);
    let cfg = Value::set([Value::model("S1"), Value::model("S2")]);
    let frame = make_frame(&env, &[("board", board), ("cfg", cfg)]);

    let expr = parse_expression("UpdatedBoards").expect("parse UpdatedBoards");
    let prog = compile_expr(&expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        prog.code.iter().any(|i| matches!(
            i,
            Instr::IterSetInitBox {
                unordered: true,
                ..
            }
        )),
        "expected unordered IterSetInitBox in {:?}",
        prog.code
    );
    assert_val_parity("UpdatedBoards", &env, &frame, None, true);
    assert_val_parity("UNION board", &env, &frame, None, true);
    assert_pred_parity("HasGoal", &env, &frame, None, true);
    assert_pred_parity("InCfg", &env, &frame, None, true);
    // Repeated evaluation exercises BitsetBoxCache::unbox_mask hit path.
    assert_pred_parity("InCfg", &env, &frame, None, true);
    // Mixed-type small set equality and incomparable UNION families must deopt cleanly to preserve TLC errors.
    let bad = make_frame(
        &env,
        &[
            ("board", Value::set([Value::int(1), Value::string("a")])),
            ("cfg", Value::set([Value::model("S1")])),
        ],
    );
    assert_pred_parity("board = {1, 2}", &env, &bad, None, false);
    let bad_family = make_frame(
        &env,
        &[
            (
                "board",
                Value::set([Value::set([Value::int(1)]), Value::set([Value::bool(true)])]),
            ),
            ("cfg", Value::set([Value::model("S1")])),
        ],
    );
    assert_val_parity("UNION board", &env, &bad_family, None, false);
    assert_pred_parity(
        "{1} \\cap (UNION board) = {}",
        &env,
        &bad_family,
        None,
        false,
    );
}

#[test]
fn bitset_disjoint_family_cov_index_and_set_replace_elem_parity() {
    let src = r"---- MODULE SetOptParity ----
EXTENDS Integers
CONSTANTS U
VARIABLE board, pc, m, s1, s2
BitsetDisj == \E x \in U : ((s1 \cap U) \cap (s2 \ {x}) = {}) /\ ((s1 \cap U) \cap (s1 \cup {x}) # {})
FamDisj == m \cap (UNION (board \ {pc})) = {}
FamNotDisj == m \cap (UNION (board \ {pc})) # {}
ReplaceBoard == (board \ {pc}) \cup {m}
==== ";
    let u1 = Value::model("u1");
    let u2 = Value::model("u2");
    let u3 = Value::model("u3");
    let u4 = Value::model("u4");
    let u5 = Value::model("u5");
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["board", "pc", "m", "s1", "s2"]);
    env.cache_value(
        "U".to_owned(),
        Value::set([u1.clone(), u2.clone(), u3, u4, u5]),
    );
    let env = load_module_full(src, env);
    let native = Native::utf16();

    let bitset_expr = parse_expression("BitsetDisj").expect("BitsetDisj");
    let bitset_prog = compile_predicate(&bitset_expr, &env, &Scope::default(), native, false)
        .expect("compile BitsetDisj");
    assert!(
        bitset_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::BitsetDisjoint { .. })),
        "expected BitsetDisjoint in {:?}",
        bitset_prog.code
    );

    let fam_expr = parse_expression("FamDisj").expect("FamDisj");
    let fam_prog = compile_predicate(&fam_expr, &env, &Scope::default(), native, false)
        .expect("compile FamDisj");
    assert!(
        fam_prog.code.iter().any(|i| matches!(
            i,
            Instr::RefSetDisjointBigUnionExcept { .. } | Instr::SetDisjointBigUnionExcept { .. }
        )),
        "expected *SetDisjointBigUnionExcept in {:?}",
        fam_prog.code
    );

    let rep_expr = parse_expression("ReplaceBoard").expect("ReplaceBoard");
    let rep_prog = compile_expr(&rep_expr, &env, &Scope::default(), native, false)
        .expect("compile ReplaceBoard");
    assert!(
        rep_prog.code.iter().any(|i| matches!(
            i,
            Instr::RefSetReplaceElem { .. } | Instr::SetReplaceElem { .. }
        )),
        "expected *SetReplaceElem in {:?}",
        rep_prog.code
    );

    let p = |x, y| Value::tuple([Value::int(x), Value::int(y)]).expect("pair");
    let (p00, p01, p10, p11) = (p(0, 0), p(0, 1), p(1, 0), p(1, 1));
    let piece_a = Value::set([p00, p01.clone()]);
    let piece_b = Value::set([p10.clone()]);
    let moved_ok = Value::set([p01, p11.clone()]);
    let moved_hit = Value::set([p10, p11]);
    let board = Value::set([piece_a.clone(), piece_b.clone()]);
    let (s1, s2) = (Value::set([u1]), Value::set([u2]));
    for (pc_v, m_v) in [
        (&piece_a, &moved_ok),
        (&piece_a, &moved_hit),
        (&piece_a, &piece_a),
        (&piece_a, &piece_b),
        (&moved_ok, &moved_hit),
    ] {
        let frame = make_frame(
            &env,
            &[
                ("board", board.clone()),
                ("pc", pc_v.clone()),
                ("m", m_v.clone()),
                ("s1", s1.clone()),
                ("s2", s2.clone()),
            ],
        );
        for pred in ["BitsetDisj", "FamDisj", "FamNotDisj"] {
            assert_pred_parity(pred, &env, &frame, None, true);
        }
        assert_val_parity("ReplaceBoard", &env, &frame, None, true);
    }
    let bad = make_frame(
        &env,
        &[
            ("board", board),
            ("pc", piece_a),
            ("m", Value::set([Value::int(99)])),
            ("s1", s1),
            ("s2", s2),
        ],
    );
    assert_pred_parity("FamDisj", &env, &bad, None, false);
}

#[test]
fn cross_parent_value_memo_reuses_across_epochs_and_isolates_envs() {
    let src = r"
---- MODULE CrossParentMemoTest ----
EXTENDS Naturals, Sequences
CONSTANT C
VARIABLES log, other
LastTerm(xlog) == LET n == Len(xlog) IN IF n = 0 THEN 0 ELSE xlog[n] + C
Check == LastTerm(log) > 2 /\ other >= 0
====
";
    let mk_env = |c_val: i32| {
        let mut env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Sequences)
            .with_variables(["log", "other"]);
        env.cache_value("C".to_owned(), Value::int(c_val));
        load_module_full(src, env)
    };
    let env1 = mk_env(1);
    let env2 = mk_env(10);
    let native = Native::utf16();

    let check_expr = parse_expression("LastTerm(log) > 2 /\\ other >= 0").expect("Check");
    let check1 = compile_predicate(&check_expr, &env1, &Scope::default(), native, false)
        .expect("compile Check env1");
    assert!(
        check1
            .code
            .iter()
            .any(|i| matches!(i, Instr::ValueMemoLoad { .. }))
            && check1
                .code
                .iter()
                .any(|i| matches!(i, Instr::ValueMemoStore { .. })),
        "expected ValueMemoLoad/ValueMemoStore in {:?}",
        check1.code
    );
    let check2 = compile_predicate(&check_expr, &env2, &Scope::default(), native, false)
        .expect("compile Check env2");

    let log_a = Value::tuple([Value::int(1)]).expect("log_a");
    let log_b = Value::tuple([Value::int(5)]).expect("log_b");
    let f1_p1 = make_frame(&env1, &[("log", log_a.clone()), ("other", Value::int(0))]);
    let f1_p2 = make_frame(&env1, &[("log", log_a.clone()), ("other", Value::int(9))]);
    let f1_p3 = make_frame(&env1, &[("log", log_b), ("other", Value::int(0))]);
    let f2_p1 = make_frame(&env2, &[("log", log_a), ("other", Value::int(0))]);

    // Parent 1 (env1, C=1, log=<<1>>): LastTerm=2, Check=false
    assert_eq!(
        eval_bool(&check1, f1_p1.compact_slots().expect("s"), None, native),
        Some(false)
    );
    // Parent 2 (env1, C=1, same Arc log=<<1>>, different other): hits ValueMemoCache across epochs
    assert_eq!(
        eval_bool(&check1, f1_p2.compact_slots().expect("s"), None, native),
        Some(false)
    );
    // Parent 3 (env1, C=1, log=<<5>>): LastTerm=6, Check=true
    assert_eq!(
        eval_bool(&check1, f1_p3.compact_slots().expect("s"), None, native),
        Some(true)
    );
    // Different Environment (env2, C=10, same Arc log=<<1>>): must NOT hit env1's entry!
    // LastTerm = 1 + 10 = 11 > 2 => true.
    assert_eq!(
        eval_bool(&check2, f2_p1.compact_slots().expect("s"), None, native),
        Some(true)
    );
}

#[test]
fn choose_unique_owner_inverse_index_parity() {
    let src = r"---- MODULE ChooseOwnerParity ----
EXTENDS Integers
VARIABLE board, s
ChooseOne(S, P(_)) == CHOOSE x \in S : P(x) /\ \A y \in S : P(y) => y = x
FindUnique == ChooseOne(board, LAMBDA pc : s \in pc)
FindDirect == CHOOSE x \in board : s \in x
==== ";
    let env = load_module_full(
        src,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["board", "s"]),
    );
    let native = Native::utf16();

    let uniq_expr = parse_expression("FindUnique").expect("FindUnique");
    let uniq_prog = compile_expr(&uniq_expr, &env, &Scope::default(), native, false)
        .expect("compile FindUnique");
    assert!(
        uniq_prog.code.iter().any(|i| matches!(
            i,
            Instr::RefChooseUniqueOwner { .. } | Instr::ChooseUniqueOwner { .. }
        )),
        "expected *ChooseUniqueOwner in {:?}",
        uniq_prog.code
    );

    let dir_expr = parse_expression("FindDirect").expect("FindDirect");
    let dir_prog = compile_expr(&dir_expr, &env, &Scope::default(), native, false)
        .expect("compile FindDirect");
    assert!(
        dir_prog.code.iter().any(|i| matches!(
            i,
            Instr::RefChooseUniqueOwner { .. } | Instr::ChooseUniqueOwner { .. }
        )),
        "expected *ChooseUniqueOwner in {:?}",
        dir_prog.code
    );

    let p = |x, y| Value::tuple([Value::int(x), Value::int(y)]).expect("pair");
    let (p00, p01, p10, p99) = (p(0, 0), p(0, 1), p(1, 0), p(9, 9));
    let piece_a = Value::set([p00, p01.clone()]);
    let piece_b = Value::set([p10.clone()]);
    let disjoint_board = Value::set([piece_a.clone(), piece_b]);
    let overlap_board = Value::set([piece_a.clone(), Value::set([p01.clone(), p10])]);

    // Unique owner hit
    let f_hit = make_frame(
        &env,
        &[("board", disjoint_board.clone()), ("s", p01.clone())],
    );
    let got_uniq = eval_value(&uniq_prog, f_hit.compact_slots().expect("s"), None, native)
        .expect("unique owner");
    assert!(native.eq(&got_uniq, &piece_a).expect("eq"));
    let got_dir = eval_value(&dir_prog, f_hit.compact_slots().expect("s"), None, native)
        .expect("direct unique owner");
    assert!(native.eq(&got_dir, &piece_a).expect("eq"));

    // 0 owners: both deopt cleanly to preserve exact TLC CHOOSE error
    let f_miss = make_frame(&env, &[("board", disjoint_board), ("s", p99)]);
    assert!(eval_value(&uniq_prog, f_miss.compact_slots().expect("s"), None, native).is_none());
    assert!(eval_value(&dir_prog, f_miss.compact_slots().expect("s"), None, native).is_none());

    // >= 2 owners: ChooseOne deopts (errors in TLC), direct CHOOSE falls back and matches AST
    let f_dup = make_frame(&env, &[("board", overlap_board), ("s", p01)]);
    assert!(eval_value(&uniq_prog, f_dup.compact_slots().expect("s"), None, native).is_none());
    let mut evaluator = Evaluator::new(native);
    let ctx = Context::new(&env, &f_dup);
    let expected = evaluator
        .evaluate(&dir_expr, ctx)
        .expect("ast direct choose");
    let got_dup = eval_value(&dir_prog, f_dup.compact_slots().expect("s"), None, native)
        .expect("fallback direct choose");
    assert!(native.eq(&got_dup, &expected).expect("eq"));
}

#[test]
fn nested_multi_plan_powerset_hoisting_and_record_bucket_parity() {
    let src = r#"---- MODULE UnifiedBinderParity ----
EXTENDS Integers, FiniteSets
CONSTANTS Server, Replicas, Values, any
VARIABLE state, view, messages, out
Quorum(me) == {sub \in SUBSET view[me] : Cardinality(sub) * 2 > Cardinality(view[me])}
p2aMessages == {m \in messages : m.type = "P2a"}
NestedReconfig ==
    \E i \in Server : \E newConfig \in SUBSET Server :
        /\ state[i] = "Leader"
        /\ newConfig # view[i]
        /\ i \in newConfig
        /\ Cardinality(view[i] \ newConfig) + Cardinality(newConfig \ view[i]) <= 1
        /\ out' = newConfig
        /\ UNCHANGED <<state, view, messages>>
FastJoin ==
    /\ UNCHANGED <<state, view, messages>>
    /\ \E a \in Replicas, m \in messages, v \in Values :
        /\ m.type = "P2a"
        /\ m.value = any
        /\ out' = <<a, m.ballot, v>>
==== "#;
    let s1 = Value::model("s1");
    let s2 = Value::model("s2");
    let s3 = Value::model("s3");
    let v1 = Value::model("v1");
    let any_v = Value::model("any");
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["state", "view", "messages", "out"]);
    let srv_set = Value::set([s1.clone(), s2.clone(), s3.clone()]);
    env.cache_value("Server".to_owned(), srv_set.clone());
    env.cache_value("Replicas".to_owned(), Value::set([s1.clone(), s2.clone()]));
    env.cache_value("Values".to_owned(), Value::set([v1.clone()]));
    env.cache_value("any".to_owned(), any_v.clone());
    let env = load_module_full(src, env);
    let native = Native::utf16();

    let reconfig_expr = parse_expression("NestedReconfig").expect("NestedReconfig");
    let join_expr = parse_expression("FastJoin").expect("FastJoin");

    let state_fn = Value::function([
        (s1.clone(), Value::string("Leader")),
        (s2.clone(), Value::string("Follower")),
        (s3.clone(), Value::string("Follower")),
    ])
    .expect("state_fn");
    let view_fn = Value::function([
        (s1.clone(), Value::set([s1, s2.clone()])),
        (s2, srv_set.clone()),
        (s3, srv_set),
    ])
    .expect("view_fn");
    let m1 = Value::record([
        ("type", Value::string("P2a")),
        ("ballot", Value::int(1)),
        ("value", any_v),
    ])
    .expect("m1");
    let m2 = Value::record([
        ("type", Value::string("P2a")),
        ("ballot", Value::int(2)),
        ("value", v1),
    ])
    .expect("m2");
    let m3 = Value::record([
        ("type", Value::string("P2b")),
        ("ballot", Value::int(1)),
        ("value", Value::int(0)),
    ])
    .expect("m3");
    let frame = make_frame(
        &env,
        &[
            ("state", state_fn),
            ("view", view_fn),
            ("messages", Value::set([m1, m2, m3])),
            ("out", Value::int(0)),
        ],
    );
    assert_compiled_next_matches_ref(&env, &frame, native, "NestedReconfig", &reconfig_expr);
    assert_compiled_next_matches_ref(&env, &frame, native, "FastJoin", &join_expr);
}

fn assert_compiled_next_matches_ref(
    env: &Environment<'_, '_>,
    frame: &ValueFrame,
    native: Native<'_>,
    name: &str,
    expr: &diodor_syntax::Expr<'_>,
) {
    let compiled =
        crate::relation::CompiledNext::compile_in_scope(expr, &Scope::default(), env, native)
            .expect("compile action");
    let empty_next = ValueFrame::new().in_schema(&env.variables);
    let mut compiled_states: Vec<ValueFrame> = Vec::new();
    let flow = crate::relation::Relation::new(native)
        .next_compiled_delta(
            &compiled,
            Context::new(env, frame).with_next(&empty_next),
            |event| {
                match event {
                    crate::relation::DirectEvent::Delta { updates, .. } => {
                        let mut st = frame.clone();
                        for (slot, val) in updates {
                            *st.slot_at_mut(*slot).expect("slot") = Some(val.clone());
                        }
                        compiled_states.push(st);
                    }
                    crate::relation::DirectEvent::Candidate(cand) => {
                        compiled_states.push(cand.state.clone());
                    }
                    _ => {}
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("compiled delta");
    assert!(flow.is_continue());

    let mut ref_states: Vec<ValueFrame> = Vec::new();
    let ref_flow = crate::relation::Relation::new(native)
        .next(
            crate::relation::Invocation::Expression {
                name,
                expression: expr,
            },
            Context::new(env, frame).with_next(&empty_next),
            |event| {
                if let crate::relation::Event::Candidate(cand) = event {
                    ref_states.push(cand.state.clone());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("ref eval");
    assert!(ref_flow.is_continue());
    assert_eq!(compiled_states.len(), ref_states.len(), "{name} count");
    assert!(
        !compiled_states.is_empty(),
        "{name} should yield transitions"
    );
    for (got, want) in compiled_states.iter().zip(ref_states.iter()) {
        let gs = got.compact_slots().expect("got slots");
        let ws = want.compact_slots().expect("want slots");
        for (g, w) in gs.iter().zip(ws.iter()) {
            match (g, w) {
                (Some(gv), Some(wv)) => assert!(native.eq(gv, wv).expect("eq")),
                (None, None) => {}
                _ => panic!("{name} slot mismatch"),
            }
        }
    }
}

#[test]
fn prefix_batch_and_static_witness_parity() {
    let native = Native::utf16();
    let src = r"---- MODULE BrafBatch ----
Max(a, b) == IF a <= b THEN b ELSE a
Min(a, b) == IF a <= b THEN a ELSE b
ArrayLen(a) == Len(a.elems)
ArraySlice(a, s, e) == [elems |-> SubSeq(a.elems, s + 1, e)]
ArrayConcat(a1, a2) == [elems |-> a1.elems \o a2.elems]
Inv2 == lo <= curr /\ curr < lo + 2
WriteAtMost(data) ==
    LET numW == Min(ArrayLen(data), lo + 2 - curr) buffOff == curr - lo IN
    /\ Inv2 /\ curr + numW <= 3
    /\ buff' = ArrayConcat(ArrayConcat(ArraySlice(buff, 0, buffOff), ArraySlice(data, 0, numW)), ArraySlice(buff, buffOff + numW, ArrayLen(buff)))
    /\ dirty' = TRUE /\ curr' = curr + numW /\ length' = Max(length, curr') /\ UNCHANGED <<lo>>
Read(data) ==
    LET numR == Min(lo + 2, length) - curr IN
    /\ Inv2 /\ numR >= 0
    /\ LET numToRead == Min(ArrayLen(data), numR) buffOff == curr - lo IN
       /\ data = ArraySlice(buff, buffOff, buffOff + numToRead) /\ curr' = curr + numToRead
    /\ UNCHANGED <<buff, dirty, length, lo>>
====";
    let sym_a = Value::model("A");
    let sym_b = Value::model("B");
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_variables(["buff", "dirty", "curr", "length", "lo"]);
    env.cache_value(
        "Syms".to_owned(),
        Value::set([sym_a.clone(), sym_b.clone(), Value::model("Arb")]),
    );
    let env = load_module_ops(src, env);
    let buff_val =
        Value::record([("elems", Value::tuple([sym_a, sym_b]).expect("buff"))]).expect("rec");
    let mk_frame = |curr: i32| {
        make_frame(
            &env,
            &[
                ("buff", buff_val.clone()),
                ("dirty", Value::bool(false)),
                ("curr", Value::int(curr)),
                ("length", Value::int(2)),
                ("lo", Value::int(0)),
            ],
        )
    };
    let write_expr = parse_expression("\\E data \\in [elems : [1..3 -> Syms]] : WriteAtMost(data)")
        .expect("write_expr");
    let compiled_w = crate::relation::CompiledNext::compile_in_scope(
        &write_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile write");
    let w_codes = compiled_w.vm_multi_codes();
    assert_eq!(w_codes.len(), 1);
    assert!(
        w_codes[0]
            .iter()
            .any(|i| matches!(i, Instr::SetRepeat { .. }))
    );
    assert!(
        w_codes[0]
            .iter()
            .any(|i| matches!(i, Instr::IterConstTableInit { .. }))
    );
    assert_compiled_next_matches_ref(
        &env,
        &mk_frame(1),
        native,
        "braf_write_at_most",
        &write_expr,
    );

    let read_expr =
        parse_expression("\\E data \\in [elems : [1..2 -> Syms]] : Read(data)").expect("read_expr");
    let compiled_r = crate::relation::CompiledNext::compile_in_scope(
        &read_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile read");
    let r_codes = compiled_r.vm_multi_codes();
    assert_eq!(r_codes.len(), 1);
    assert!(r_codes[0].iter().any(|i| matches!(
        i,
        Instr::RefSetContains { .. } | Instr::RefSetContainsJumpIfFalse { .. }
    )));
    assert!(
        !r_codes[0]
            .iter()
            .any(|i| matches!(i, Instr::IterConstNextRef { .. }))
    );
    assert_compiled_next_matches_ref(&env, &mk_frame(0), native, "braf_read", &read_expr);
}

#[test]
fn dead_quant_and_int_range_subseq_parity() {
    let native = Native::utf16();
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_variables(["buff", "curr"]);
    let buff_val = Value::record([(
        "elems",
        Value::tuple([Value::model("A"), Value::model("B")]).expect("buff"),
    )])
    .expect("rec");
    let frame = ValueFrame::from([("buff".into(), buff_val), ("curr".into(), Value::int(1))])
        .in_schema(&env.variables);
    let dead_expr =
        parse_expression("\\E d \\in 1..9 : curr' = curr + 1 /\\ UNCHANGED buff").expect("dead");
    let compiled_d = crate::relation::CompiledNext::compile_in_scope(
        &dead_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile dead");
    let d_codes = compiled_d.vm_multi_codes();
    assert_eq!(d_codes.len(), 1);
    assert!(
        d_codes[0]
            .iter()
            .any(|i| matches!(i, Instr::SetRepeat { .. }))
    );
    assert_compiled_next_matches_ref(&env, &frame, native, "dead_quant", &dead_expr);

    let subseq_expr =
        parse_expression("[i \\in 1..(Len(buff.elems) - 1) |-> buff.elems[i]]").expect("subseq");
    let prog =
        compile_expr(&subseq_expr, &env, &Scope::default(), native, false).expect("compile subseq");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::RefSeqSubSeq { .. }))
    );
    let actual =
        eval_value(&prog, frame.compact_slots().expect("slots"), None, native).expect("eval");
    let expected = Value::tuple([Value::model("A")]).expect("exp");
    assert!(native.eq(&actual, &expected).expect("eq"));
}

#[test]
fn compact_exists_order_direct_witness_and_pure_len_let() {
    let native = Native::utf16();

    // 1: \E x \in 1..9 : (x' = x) \/ (x' = x + 10) must preserve per-x callback order.
    let env_order = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["x"]);
    let frame_order = make_frame(&env_order, &[("x", Value::int(0))]);
    let order_expr =
        parse_expression("\\E v \\in 1..9 : (x' = v) \\/ (x' = v + 10)").expect("order_expr");
    assert_compiled_next_matches_ref(
        &env_order,
        &frame_order,
        native,
        "compact_exists_or_order",
        &order_expr,
    );

    // 2: Mixed-length single-field sequence records must not peel Len(d.elems) via values[0].
    let env_mixed = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_variables(["out", "target"]);
    let mk_rec = |items: &[i32]| {
        Value::record([(
            "elems",
            Value::tuple(items.iter().copied().map(Value::int)).expect("tup"),
        )])
        .expect("rec")
    };
    let mixed_dom = Value::set([
        mk_rec(&[1]),
        mk_rec(&[1, 2]),
        mk_rec(&[1, 2, 3]),
        mk_rec(&[1, 2, 3, 4]),
    ]);
    let mut env_mixed = env_mixed;
    env_mixed.cache_value("MixedDom".to_owned(), mixed_dom);
    let frame_mixed = make_frame(
        &env_mixed,
        &[("out", Value::int(0)), ("target", mk_rec(&[1, 2, 3]))],
    );
    let mixed_expr = parse_expression(
        "\\E d \\in MixedDom : LET n == Len(d.elems) IN d = target /\\ out' = n /\\ UNCHANGED target",
    )
    .expect("mixed_expr");
    assert_compiled_next_matches_ref(
        &env_mixed,
        &frame_mixed,
        native,
        "mixed_len_direct_witness",
        &mixed_expr,
    );

    // 3: Effectful Print/Assert in a Len-only LET must not be lifted by prefix batching.
    let src = r"
---- MODULE PureLenTest ----
EXTENDS Naturals, Sequences, TLC
Array(T, len) == [elems : [1..len -> T]]
EffectfulWrite(data) ==
    LET n == Print(Len(data.elems), 1)
    IN /\ out' = SubSeq(data.elems, 1, n)
====";
    let mut env_eff = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::Sequences)
        .with_standard(StandardModule::Tlc)
        .with_variables(["out"]);
    env_eff.cache_value(
        "Syms".to_owned(),
        Value::set([Value::model("A"), Value::model("B"), Value::model("C")]),
    );
    let env_eff = load_module_ops(src, env_eff);
    let eff_expr =
        parse_expression("\\E data \\in Array(Syms, 2) : EffectfulWrite(data)").expect("eff_expr");
    let compiled_eff = crate::relation::CompiledNext::compile_in_scope(
        &eff_expr,
        &Scope::default(),
        &env_eff,
        native,
    )
    .expect("compile eff");
    assert!(
        !compiled_eff
            .vm_multi_codes()
            .iter()
            .any(|code| code.iter().any(|i| matches!(i, Instr::SetRepeat { .. }))),
        "effectful Print LET must not be lifted into SetRepeat prefix batching"
    );

    // Dead-quant with effectful Print over operator-wrapped static domain must not emit SetRepeat.
    let dead_eff_expr = parse_expression("\\E d \\in Array(Syms, 2) : Print(1, TRUE) /\\ out' = 1")
        .expect("dead_eff_expr");
    let compiled_dead_eff = crate::relation::CompiledNext::compile_in_scope(
        &dead_eff_expr,
        &Scope::default(),
        &env_eff,
        native,
    )
    .expect("compile dead eff");
    assert!(
        !compiled_dead_eff
            .vm_multi_codes()
            .iter()
            .any(|code| code.iter().any(|i| matches!(i, Instr::SetRepeat { .. }))),
        "effectful dead-quant Print must not be lifted into SetRepeat"
    );
}

#[test]
fn dynamic_powerset_bitmask_guards_and_wide_64_parity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["s", "t", "out"]);
    env.cache_value("Req".to_owned(), Value::int(2));
    env.cache_value("Forb".to_owned(), Value::int(5));

    // Dynamic operand `SUBSET s` with ReqElem, ForbidElem, SubsetOf, MinCard, MaxCard, CondReqElem.
    let next_expr = parse_expression(
        "\\E d \\in SUBSET s : \
            /\\ Req \\in d \
            /\\ Forb \\notin d \
            /\\ d \\subseteq t \
            /\\ Cardinality(d) >= 2 \
            /\\ Cardinality(d) <= 3 \
            /\\ (IF 1 = 1 THEN (3 \\in d \\/ 1 = 2) ELSE TRUE) \
            /\\ out' = d \
            /\\ UNCHANGED <<s, t>>",
    )
    .expect("parse dyn powerset");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile dyn powerset");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("expected multi VM for dyn powerset");
    assert!(
        multi
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPowerSetDynGuard { .. })),
        "expected IterPowerSetDynGuard in {:?}",
        multi.program.code
    );

    // 25-element dynamic set (> old 20-elem cap!) narrowed by `d \subseteq t` where |t| = 5.
    let s25 = Value::set((1..=25).map(Value::int));
    let t5 = Value::set([1, 2, 3, 4, 5].into_iter().map(Value::int));
    let cur = make_frame(&env, &[("s", s25), ("t", t5), ("out", Value::empty_set())]);
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            multi,
            cur.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .is_some(),
        "25-element dynamic powerset should execute on u64 bitmask path without deopt"
    );
    // Required: {2, 3}; Forbidden: 5; Allowed from t: {1, 2, 3, 4}; Card in 2..=3.
    // Valid subsets: {2,3}, {1,2,3}, {2,3,4} -> exactly 3 subsets!
    assert_eq!(ranges.len(), 3);
    let mut got: Vec<Value> = ranges
        .iter()
        .map(|&(lo, hi)| updates[lo..hi][0].1.clone())
        .collect();
    got.sort_by(|a, b| native.compare(a, b).unwrap());
    let expected = vec![
        Value::set([Value::int(1), Value::int(2), Value::int(3)]),
        Value::set([Value::int(2), Value::int(3)]),
        Value::set([Value::int(2), Value::int(3), Value::int(4)]),
    ];
    let mut exp_sorted = expected;
    exp_sorted.sort_by(|a, b| native.compare(a, b).unwrap());
    assert_eq!(got.len(), exp_sorted.len());
    for (g, e) in got.iter().zip(exp_sorted.iter()) {
        assert!(g.same_representation(e), "mismatch: got {g:?}, exp {e:?}");
    }
}

#[test]
fn projected_powerset_cardinality_and_junction_cond_req_elem_parity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["s", "out"]);
    let pair = |a: i32, b: i32| Value::tuple([Value::int(a), Value::int(b)]).expect("pair");
    env.cache_value("LeaderV".to_owned(), pair(1, 10));

    let next_expr = parse_expression(
        "\\E d \\in SUBSET s : \
            /\\ Cardinality({v[1] : v \\in d}) >= 2 \
            /\\ (1 = 1 => LeaderV \\in d) \
            /\\ out' = d \
            /\\ UNCHANGED s",
    )
    .expect("parse proj card powerset");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile proj card powerset");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("expected multi VM for proj card powerset");
    assert!(
        multi
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::IterPowerSetProjGuard { .. })),
        "expected IterPowerSetProjGuard in {:?}",
        multi.program.code
    );
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::IterPowerSetDynGuard {
                kind: crate::vm::ir::DynPowersetGuard::ReqElem,
                ..
            }
        )),
        "expected IterPowerSetDynGuard::ReqElem in {:?}",
        multi.program.code
    );

    // Elements: <<1,10>>, <<1,20>>, <<2,10>>.
    // Distinct first-coordinates >= 2 AND <<1,10>> \in d =>
    // valid subsets: {<<1,10>>, <<2,10>>}, {<<1,10>>, <<1,20>>, <<2,10>>}.
    let s = Value::set([pair(1, 10), pair(1, 20), pair(2, 10)]);
    let cur = make_frame(&env, &[("s", s), ("out", Value::empty_set())]);
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(
            multi,
            cur.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges,
        )
        .is_some()
    );
    assert_eq!(ranges.len(), 2);
}

#[test]
fn consumer_to_producer_big_union_and_set_filter_bitset_parity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["board", "s"]);
    let pair = |x: i32, y: i32| Value::tuple([Value::int(x), Value::int(y)]).expect("pair");
    let pos = Value::set((0..2).flat_map(|x| (0..2).map(move |y| pair(x, y))));
    env.cache_value("Pos".to_owned(), pos);

    // 1. `Pos \ UNION board` emits `RefBigUnionToBitset` without `BoxToBitset`.
    let expr = parse_expression("Pos \\ UNION board").expect("parse Pos \\ UNION board");
    let prog = compile_expr(&expr, &env, &Scope::default(), native, false)
        .expect("compile Pos \\ UNION board");
    assert!(
        prog.code
            .iter()
            .any(|i| matches!(i, Instr::RefBigUnionToBitset { .. })),
        "expected RefBigUnionToBitset in {:?}",
        prog.code
    );
    assert!(
        !prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::BoxToBitset { .. })),
        "unexpected BoxToBitset in {:?}",
        prog.code
    );

    // In-domain board: all piece cells inside Pos -> fast bitset path matches AST.
    let in_dom_board = Value::set([
        Value::set([pair(0, 0)]),
        Value::set([pair(1, 0), pair(1, 1)]),
    ]);
    let cur_in = make_frame(&env, &[("board", in_dom_board), ("s", Value::empty_set())]);
    assert_val_parity("Pos \\ UNION board", &env, &cur_in, None, true);

    // Out-of-domain element `<<9, 9>>` in `UNION board`: must deopt cleanly (return None from VM)
    // while AST evaluates `Pos \ UNION board` to the exact remaining cells.
    let ood_board = Value::set([Value::set([pair(0, 0)]), Value::set([pair(9, 9)])]);
    let cur_ood = make_frame(&env, &[("board", ood_board), ("s", Value::empty_set())]);
    assert!(
        eval_value(&prog, cur_ood.compact_slots().expect("slots"), None, native).is_none(),
        "out-of-domain element in UNION board must deopt cleanly"
    );

    // 2. `Pos \ {p \in s : p[1] = 0}` lowers SetFilter directly to Bitset without BoxToBitset.
    let filter_expr =
        parse_expression("Pos \\ {p \\in s : p[1] = 0}").expect("parse Pos \\ SetFilter");
    let filter_prog = compile_expr(&filter_expr, &env, &Scope::default(), native, false)
        .expect("compile Pos \\ SetFilter");
    assert!(
        !filter_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::BoxToBitset { .. })),
        "expected SetFilter lowered directly to Bitset in {:?}",
        filter_prog.code
    );
    let s_val = Value::set([pair(0, 0), pair(1, 1)]);
    let cur_f = make_frame(&env, &[("board", Value::empty_set()), ("s", s_val)]);
    assert_val_parity("Pos \\ {p \\in s : p[1] = 0}", &env, &cur_f, None, true);
}

#[test]
fn action_prop_overlay_and_borrowed_indexed_last_update_wins() {
    use super::{
        compile_predicate, eval_bool_action_prop, eval_bool_action_prop_borrowed,
        eval_bool_action_prop_overlay,
    };

    let native = Native::utf16();
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["x", "y", "z"]);
    let expr = parse_expression("x' = x + 1 /\\ y' = y /\\ z' = 9").expect("parse");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, true).expect("compile");
    let cur_frame = make_frame(
        &env,
        &[
            ("x", Value::int(3)),
            ("y", Value::int(7)),
            ("z", Value::int(0)),
        ],
    );
    let cur = cur_frame.compact_slots().expect("cur slots");
    let sx = env.variables.slot("x").expect("x slot");
    let sz = env.variables.slot("z").expect("z slot");

    // Duplicate updates for the same slot: last update must win.
    let updates_ok = vec![
        (sx, Value::int(99)),
        (sz, Value::int(1)),
        (sx, Value::int(4)),
        (sz, Value::int(9)),
    ];
    let updates_bad = vec![
        (sx, Value::int(4)),
        (sz, Value::int(9)),
        (sx, Value::int(5)),
    ];

    let mut mat_ok = cur.to_vec();
    mat_ok[sx] = Some(Value::int(4));
    mat_ok[sz] = Some(Value::int(9));
    let mut mat_bad = cur.to_vec();
    mat_bad[sx] = Some(Value::int(5));
    mat_bad[sz] = Some(Value::int(9));

    assert_eq!(
        eval_bool_action_prop_overlay(&prog, cur, &updates_ok, native),
        eval_bool_action_prop(&prog, cur, &mat_ok, native)
    );
    assert_eq!(
        eval_bool_action_prop_overlay(&prog, cur, &updates_ok, native),
        Some(true)
    );
    assert_eq!(
        eval_bool_action_prop_overlay(&prog, cur, &updates_bad, native),
        eval_bool_action_prop(&prog, cur, &mat_bad, native)
    );
    assert_eq!(
        eval_bool_action_prop_overlay(&prog, cur, &updates_bad, native),
        Some(false)
    );

    let borrowed_ok: Vec<Option<&Value>> = mat_ok.iter().map(Option::as_ref).collect();
    let borrowed_bad: Vec<Option<&Value>> = mat_bad.iter().map(Option::as_ref).collect();
    assert_eq!(
        eval_bool_action_prop_borrowed(&prog, cur, &borrowed_ok, native),
        Some(true)
    );
    assert_eq!(
        eval_bool_action_prop_borrowed(&prog, cur, &borrowed_bad, native),
        Some(false)
    );
}

#[test]
fn outer_loop_non_leading_invariant_guard_uses_lazy_done() {
    use super::eval_multi_action;

    let native = Native::utf16();
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["x", "y"]);
    let dom = parse_expression("{1, 2, 3}").expect("dom");
    let g_dep = parse_expression("v > 1").expect("g_dep");
    let g_inv = parse_expression("x > 0").expect("g_inv");
    let rhs_x = parse_expression("v").expect("rhs_x");
    let body_ops = [
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g_dep,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g_inv,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Assign {
            slot: env.variables.slot("x").expect("x slot"),
            rhs: &rhs_x,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = crate::vm::compile_multi_action(
        &[],
        &[],
        crate::vm::MultiBounds::Dynamic {
            var: "v",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("compile multi");
    let loop_done = multi
        .program
        .code
        .iter()
        .find_map(|i| match *i {
            Instr::IterConstNextRef { done, .. }
            | Instr::IterBitsetNext { done, .. }
            | Instr::IterSetNextRef { done, .. }
            | Instr::IterSetNextBox { done, .. } => Some(done),
            _ => None,
        })
        .expect("outer loop done pc");
    assert!(
        multi
            .program
            .code
            .iter()
            .any(|i| matches!(i, Instr::JumpIfLazyDone { .. })),
        "expected JumpIfLazyDone for non-leading loop-invariant guard in {:?}",
        multi.program.code
    );
    assert!(
        multi.program.code.iter().any(|i| matches!(
            *i,
            Instr::JumpIfFalse { target, .. } | Instr::IntCmpImmJumpIfFalse { target, .. }
                if target == loop_done
        )),
        "expected break jump to loop_done={loop_done} in {:?}",
        multi.program.code
    );

    let mut updates = Vec::new();
    let mut ranges = Vec::new();
    let cur_pos = make_frame(&env, &[("x", Value::int(1)), ("y", Value::int(0))]);
    assert_eq!(
        eval_multi_action(
            &multi,
            cur_pos.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges
        ),
        Some(())
    );
    assert_eq!(ranges.len(), 2);

    updates.clear();
    ranges.clear();
    let cur_zero = make_frame(&env, &[("x", Value::int(0)), ("y", Value::int(0))]);
    assert_eq!(
        eval_multi_action(
            &multi,
            cur_zero.compact_slots().expect("slots"),
            native,
            &mut updates,
            &mut ranges
        ),
        Some(())
    );
    assert_eq!(ranges, []);
}

#[test]
fn member_filter_powerset_domain_cse_and_capture_guard() {
    let env = base_env();
    let f_val = Value::function([
        (
            Value::int(1),
            Value::set([Value::int(1), Value::int(2), Value::int(3)]),
        ),
        (Value::int(2), Value::set([Value::int(10)])),
    ])
    .expect("fn");
    for x_set in [
        Value::set([Value::int(1), Value::int(2)]),
        Value::set([Value::int(1)]),
        Value::set([Value::int(1), Value::int(99)]),
    ] {
        let cur = make_frame(
            &env,
            &[("x", x_set), ("y", Value::int(1)), ("f", f_val.clone())],
        );
        assert_pred_parity(
            "x \\in {sub \\in SUBSET f[y] : Cardinality(sub) * 2 > Cardinality(f[y])}",
            &env,
            &cur,
            None,
            true,
        );
        assert_pred_parity(
            "x \\in {sub \\in SUBSET f[y] : \\E y \\in {1, 2} : Cardinality(sub) = Cardinality(f[y])}",
            &env,
            &cur,
            None,
            true,
        );
    }
}

#[test]
fn dyn_powerset_max_sym_diff1_pruning() {
    let native = Native::utf16();
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_standard(StandardModule::FiniteSets)
        .with_variables(["s", "a", "y"]);
    let dom = parse_expression("SUBSET s").expect("dom");
    let g_neq = parse_expression("nc # a").expect("g_neq");
    let g_sym =
        parse_expression("Cardinality(a \\ nc) + Cardinality(nc \\ a) <= 1").expect("g_sym");
    let rhs_y = parse_expression("nc").expect("rhs_y");
    let body_ops = [
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g_neq,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Guard(crate::relation::compiled_fast::CompiledGuard {
            expr: &g_sym,
            kind: crate::relation::compiled_fast::GuardKind::Expr,
        }),
        crate::relation::compiled::DirectOp::Assign {
            slot: env.variables.slot("y").expect("y slot"),
            rhs: &rhs_y,
            fast: crate::relation::compiled_fast::FastRhs::Expr,
            reads_primed: false,
        },
    ];
    let multi = super::compile_multi_action(
        &[],
        &[],
        super::MultiBounds::Dynamic {
            var: "nc",
            domain: &dom,
            body_global: false,
        },
        &body_ops,
        &env,
        &Scope::default(),
        native,
    )
    .expect("vm multi action");
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::IterPowerSetDynGuard {
                kind: super::ir::DynPowersetGuard::MaxSymDiff1
                    | super::ir::DynPowersetGuard::MaxSymDiff1Excl,
                ..
            }
        )),
        "expected MaxSymDiff1 dyn guard in {:?}",
        multi.program.code
    );
    let s_val = Value::set([Value::int(1), Value::int(2), Value::int(3), Value::int(4)]);
    for (a_val, expected_count) in [
        // |a \ s| == 0: 4 single-bit flips (center excluded by nc # a)
        (Value::set([Value::int(1), Value::int(2)]), 4_usize),
        // |a \ s| == 1: only {1, 2} = a \cap s has sym diff <= 1
        (
            Value::set([Value::int(1), Value::int(2), Value::int(9)]),
            1_usize,
        ),
        // |a \ s| == 2: impossible
        (
            Value::set([Value::int(1), Value::int(8), Value::int(9)]),
            0_usize,
        ),
    ] {
        let cur = make_frame(
            &env,
            &[
                ("s", s_val.clone()),
                ("a", a_val),
                ("y", Value::empty_set()),
            ],
        );
        let mut updates = Vec::new();
        let mut ranges = Vec::new();
        assert_eq!(
            super::eval_multi_action(
                &multi,
                cur.compact_slots().expect("slots"),
                native,
                &mut updates,
                &mut ranges
            ),
            Some(())
        );
        assert_eq!(ranges.len(), expected_count);
    }
}

#[test]
fn bitset_family_and_int_pair_grid_ops() {
    let mut env = base_env();
    let mut pos_elems = Vec::new();
    for x in 0..3 {
        for y in 0..4 {
            pos_elems.push(Value::tuple([Value::int(x), Value::int(y)]).expect("pair"));
        }
    }
    env.cache_value("Pos".to_owned(), Value::set(pos_elems));
    let p00 = Value::tuple([Value::int(0), Value::int(0)]).expect("pair");
    let p01 = Value::tuple([Value::int(0), Value::int(1)]).expect("pair");
    let p10 = Value::tuple([Value::int(1), Value::int(0)]).expect("pair");
    let p_oob = Value::tuple([Value::int(-1), Value::int(0)]).expect("pair");
    let pc1 = Value::set([p00.clone(), p01.clone()]);
    let pc2 = Value::set([p10.clone()]);
    let disjoint_board = Value::set([pc1.clone(), pc2]);
    let overlap_board = Value::set([pc1.clone(), Value::set([p01, p10.clone()])]);
    let moved_ok = Value::set([p00.clone(), p_oob]);
    let moved_hit = Value::set([p10]);
    for board in [disjoint_board, overlap_board] {
        for moved in [moved_ok.clone(), moved_hit.clone()] {
            let cur = make_frame(
                &env,
                &[
                    ("s", board.clone()),
                    ("x", p00.clone()),
                    ("y", pc1.clone()),
                    ("r", moved),
                ],
            );
            assert_pred_parity(
                "(Pos \\ UNION s) # {} /\\ (r \\cap UNION (s \\ {y})) = {}",
                &env,
                &cur,
                None,
                true,
            );
            assert_pred_parity(
                "(Pos \\ UNION s) # {} /\\ (CHOOSE pc \\in s : x \\in pc /\\ \\A q \\in s : x \\in q => q = pc) = y",
                &env,
                &cur,
                None,
                true,
            );
        }
    }
}

#[test]
fn record_set_hash_index_handles_heterogeneous_records_and_preserves_type_errors() {
    let native = Native::utf16();
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["msgs"]);
    let mut elems = Vec::new();
    for i in 0..8 {
        elems.push(
            Value::record([
                ("type", Value::string("phase2b")),
                ("ins", Value::model("r1")),
                ("bal", Value::int(i)),
                ("val", Value::string("prepared")),
            ])
            .expect("rec"),
        );
    }
    elems.push(
        Value::record([
            ("type", Value::string("phase1a")),
            ("ins", Value::model("r1")),
            ("bal", Value::int(1)),
        ])
        .expect("rec"),
    );
    elems.push(Value::record([("type", Value::string("Commit"))]).expect("rec"));
    let msgs = Value::set(elems);
    let cur = make_frame(&env, &[("msgs", msgs.clone())]);

    // Verify record index actually engages on `msgs`.
    let mut cache = super::value::VmUpdateCache::default();
    let raw = msgs.explicit_set_raw().expect("raw");
    let idx = cache
        .get_or_build_record_set_index(&msgs, raw)
        .expect("expected heterogeneous scalar-record index to build");
    assert_eq!(idx.schemas.len(), 3, "expected 3 distinct message schemas");

    // Hits (same order & reordered fields), value miss, and missing-domain fast miss.
    for pred in [
        r#"[type |-> "Commit"] \in msgs"#,
        r#"[type |-> "Abort"] \in msgs"#,
        r#"[bal |-> 3, val |-> "prepared", type |-> "phase2b", ins |-> "r1"] \in msgs"#,
        r#"[type |-> "phase1a", ins |-> "r1", bal |-> 99] \in msgs"#,
        r"[other |-> 1] \in msgs",
    ] {
        assert_pred_parity(pred, &env, &cur, None, true);
    }

    // Same domain (`type`, `ins`, `bal`) with incompatible field kind (`bal` is Bool instead of Int)
    // must bail cleanly from the VM so AST raises the exact TLC Incompatible error.
    let bad_expr = parse_expression(r#"[type |-> "phase1a", ins |-> "r1", bal |-> TRUE] \in msgs"#)
        .expect("parse bad pred");
    let bad_prog = compile_predicate(&bad_expr, &env, &Scope::default(), native, false)
        .expect("compile bad pred");
    assert!(
        eval_bool(&bad_prog, cur.compact_slots().expect("slots"), None, native).is_none(),
        "incompatible field kind on matching domain must deopt cleanly to AST"
    );
}

fn assert_multi_matches_solver(
    env: &Environment<'_, '_>,
    next_expr: &diodor_syntax::Expr<'_>,
    multi: &super::VmMultiAction,
    cur: &ValueFrame,
    native: Native<'_>,
    expected_count: usize,
) {
    let slots = cur.compact_slots().expect("slots");
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        crate::vm::eval_multi_action(multi, slots, native, &mut updates, &mut ranges).is_some(),
        "vm multi must execute without deopt"
    );
    assert_eq!(ranges.len(), expected_count, "expected branch count");
    let mut ref_out = Vec::new();
    let solver = crate::relation::Relation::new(native);
    let empty = ValueFrame::new();
    let flow = solver
        .next(
            crate::relation::Invocation::Expression {
                name: "Decide",
                expression: next_expr,
            },
            Context::new(env, cur).with_next(&empty),
            |ev| {
                if let crate::relation::Event::Candidate(cand) = ev {
                    ref_out.push(cand.state.compact_slots().expect("ref slots").to_vec());
                }
                std::ops::ControlFlow::<()>::Continue(())
            },
        )
        .expect("ref solver ok");
    assert!(flow.is_continue());
    assert_eq!(ranges.len(), ref_out.len(), "exact witness count parity");
    for ((lo, hi), r) in ranges.into_iter().zip(ref_out.iter()) {
        let mut s = slots.to_vec();
        for (slot, val) in &updates[lo..hi] {
            s[*slot] = Some(val.clone());
        }
        for (vs, rs) in s.iter().zip(r.iter()) {
            assert!(
                native
                    .eq(vs.as_ref().expect("v"), rs.as_ref().expect("r"))
                    .expect("eq"),
                "slot parity mismatch: vm={vs:?} ref={rs:?}"
            );
        }
    }
}

#[test]
fn multi_plan_or_compiles_let_disjunction_action_and_matches_parity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["x", "msgs"]);
    let rm = Value::set([Value::model("r1"), Value::model("r2")]);
    env.cache_value("RM".to_owned(), rm);

    let decide_src = r#"
        /\ LET Has(r, v) == [ins |-> r, val |-> v] \in msgs
           IN  \/ /\ \A r \in RM : Has(r, "ok")
                  /\ msgs' = msgs \cup {[type |-> "Commit"]}
               \/ /\ \E r \in RM : Has(r, "bad")
                  /\ msgs' = msgs \cup {[type |-> "Abort"]}
        /\ UNCHANGED x
    "#;
    let next_expr = parse_expression(decide_src).expect("parse decide");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile decide");
    let multi = compiled.first_solver_multi_vm().expect("solver_multi_vm");

    let m_r1_ok =
        Value::record([("ins", Value::model("r1")), ("val", Value::string("ok"))]).expect("r");
    let m_r2_ok =
        Value::record([("ins", Value::model("r2")), ("val", Value::string("ok"))]).expect("r");
    let m_r1_bad =
        Value::record([("ins", Value::model("r1")), ("val", Value::string("bad"))]).expect("r");

    for (msgs_set, expected_count) in [
        (Value::empty_set(), 0_usize),
        (Value::set([m_r1_ok.clone(), m_r2_ok.clone()]), 1),
        (Value::set([m_r1_bad.clone()]), 1),
        (Value::set([m_r1_ok, m_r2_ok, m_r1_bad]), 2),
    ] {
        let cur = make_frame(&env, &[("x", Value::int(7)), ("msgs", msgs_set)]);
        assert_multi_matches_solver(&env, &next_expr, multi, &cur, native, expected_count);
    }
}

#[test]
fn multi_plan_or_nested_exists_count_matches_paxos_decide_multiplicity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["x", "msgs"]);
    env.cache_value(
        "RM".to_owned(),
        Value::set([Value::model("r1"), Value::model("r2")]),
    );
    env.cache_value(
        "Ballot".to_owned(),
        Value::set([Value::int(0), Value::int(1)]),
    );
    env.cache_value(
        "Majority".to_owned(),
        Value::set([
            Value::set([Value::model("a1"), Value::model("a2")]),
            Value::set([Value::model("a2"), Value::model("a3")]),
        ]),
    );

    let decide_src = r#"
        /\ LET Decided(rm, v) ==
                 \E b \in Ballot, MS \in Majority :
                   \A ac \in MS :
                     [ins |-> rm, bal |-> b, val |-> v, acc |-> ac] \in msgs
           IN  \/ /\ \A rm \in RM : Decided(rm, "prepared")
                  /\ msgs' = msgs \cup {[type |-> "Commit"]}
               \/ /\ \E rm \in RM : Decided(rm, "aborted")
                  /\ msgs' = msgs \cup {[type |-> "Abort"]}
        /\ UNCHANGED x
    "#;
    let next_expr = parse_expression(decide_src).expect("parse paxos decide");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile paxos decide");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("PaxosCommit Decide shape must compile into solver_multi_vm");

    let mk = |rm: &str, bal: i32, val: &str, acc: &str| {
        Value::record([
            ("ins", Value::model(rm)),
            ("bal", Value::int(bal)),
            ("val", Value::string(val)),
            ("acc", Value::model(acc)),
        ])
        .expect("rec")
    };
    let msgs = Value::set([
        mk("r1", 0, "aborted", "a1"),
        mk("r1", 0, "aborted", "a2"),
        mk("r1", 0, "aborted", "a3"),
        mk("r2", 1, "aborted", "a1"),
        mk("r2", 1, "aborted", "a2"),
        mk("r1", 0, "prepared", "a1"),
        mk("r1", 0, "prepared", "a2"),
        mk("r2", 0, "prepared", "a2"),
        mk("r2", 0, "prepared", "a3"),
    ]);
    let cur = make_frame(&env, &[("x", Value::int(1)), ("msgs", msgs)]);
    assert_multi_matches_solver(&env, &next_expr, multi, &cur, native, 4);
}

const PHASE2A_VM_SPEC: &str = r#"
---- MODULE Phase2aVmTest ----
EXTENDS Integers
VARIABLES rmState, msgs
CONSTANT Majority

Maximum(S) ==
  LET Max[T \in SUBSET S] ==
        IF T = {} THEN -1
                  ELSE LET n == CHOOSE n \in T : TRUE
                           rmax == Max[T \ {n}]
                       IN  IF n >= rmax THEN n ELSE rmax
  IN  Max[S]

Send(m) == msgs' = msgs \cup {m}

Phase2a(bal, rm) ==
  /\ ~\E m \in msgs : /\ m.type = "phase2a"
                      /\ m.bal = bal
                      /\ m.ins = rm
  /\ \E MS \in Majority :
        LET mset == {m \in msgs : /\ m.type = "phase1b"
                                  /\ m.ins  = rm
                                  /\ m.mbal = bal
                                  /\ m.acc  \in MS}
            maxbal == Maximum({m.bal : m \in mset})
            val == IF maxbal = -1
                     THEN "aborted"
                     ELSE (CHOOSE m \in mset : m.bal = maxbal).val
        IN  /\ \A ac \in MS : \E m \in mset : m.acc = ac
            /\ Send([type |-> "phase2a", ins |-> rm, bal |-> bal, val |-> val])
  /\ UNCHANGED rmState

Next == Phase2a(1, "r1")
====
"#;

#[test]
fn phase2a_and_maximum_compile_into_vm_and_match_parity() {
    let source = PHASE2A_VM_SPEC;
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["rmState", "msgs"]);
    env.cache_value(
        "Majority".to_owned(),
        Value::set([
            Value::set([Value::model("a1"), Value::model("a2")]),
            Value::set([Value::model("a2"), Value::model("a3")]),
        ]),
    );
    let env = load_module_full(source, env);

    // 1. Scalar Maximum parity: empty, all-below-default, positive, non-int deopt.
    let dummy = make_frame(
        &env,
        &[("rmState", Value::int(0)), ("msgs", Value::empty_set())],
    );
    assert_val_parity("Maximum({})", &env, &dummy, None, true);
    assert_val_parity("Maximum({-5, -2})", &env, &dummy, None, true);
    assert_val_parity("Maximum({0, 3, 1})", &env, &dummy, None, true);
    let bad_max = parse_expression(r#"Maximum({"a"})"#).expect("parse bad max");
    let bad_prog = compile_expr(&bad_max, &env, &Scope::default(), native, false).expect("prog");
    assert!(eval_value(&bad_prog, dummy.compact_slots().expect("s"), None, native).is_none());

    // 2. Full Phase2a compiles into solver_multi_vm and matches AST across 0, aborted, prepared.
    let next_expr = parse_expression("Next").expect("parse Next");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &next_expr,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile Phase2a");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("Phase2a must compile into solver_multi_vm");

    let p1b = |acc: &str, bal: i32, val: &str| {
        Value::record([
            ("type", Value::string("phase1b")),
            ("ins", Value::string("r1")),
            ("mbal", Value::int(1)),
            ("bal", Value::int(bal)),
            ("val", Value::string(val)),
            ("acc", Value::model(acc)),
        ])
        .expect("rec")
    };
    let s_empty = make_frame(
        &env,
        &[("rmState", Value::int(0)), ("msgs", Value::empty_set())],
    );
    assert_multi_matches_solver(&env, &next_expr, multi, &s_empty, native, 0);

    let s_abort = make_frame(
        &env,
        &[
            ("rmState", Value::int(0)),
            (
                "msgs",
                Value::set([p1b("a1", -1, "none"), p1b("a2", -1, "none")]),
            ),
        ],
    );
    assert_multi_matches_solver(&env, &next_expr, multi, &s_abort, native, 1);

    let s_prep = make_frame(
        &env,
        &[
            ("rmState", Value::int(0)),
            (
                "msgs",
                Value::set([
                    p1b("a1", -1, "none"),
                    p1b("a2", 0, "prepared"),
                    p1b("a3", -1, "none"),
                ]),
            ),
        ],
    );
    assert_multi_matches_solver(&env, &next_expr, multi, &s_prep, native, 2);
}

#[test]
fn set_subset_verified_rhs_fast_path_preserves_errors_and_strict_parity() {
    let native = Native::utf16();
    let mut env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["lhs", "rhs"]);
    let mk = |t: &str, v: i32| {
        Value::record([("type", Value::string(t)), ("val", Value::int(v))]).expect("rec")
    };
    let big_rhs = Value::set((0..12).map(|i| mk("m", i)));
    let valid_lhs = Value::set([mk("m", 1), mk("m", 5), mk("m", 9)]);
    let miss_lhs = Value::set([mk("m", 1), mk("m", 99)]);
    let bad_lhs = Value::set([mk("m", 1), Value::int(7)]);
    env.cache_value("Big".to_owned(), big_rhs.clone());

    for (lhs, rhs) in [
        (valid_lhs, big_rhs.clone()),
        (miss_lhs, big_rhs.clone()),
        (
            Value::empty_set(),
            Value::set([Value::int(1), Value::string("a")]),
        ),
    ] {
        let cur = make_frame(&env, &[("lhs", lhs), ("rhs", rhs)]);
        assert_val_parity(r"lhs \subseteq rhs", &env, &cur, None, true);
        assert_val_parity(r"lhs \in SUBSET rhs", &env, &cur, None, true);
    }
    // Heterogeneous uncomparable lhs must deopt cleanly so AST raises exact TLC Incompatible error.
    let bad_cur = make_frame(&env, &[("lhs", bad_lhs), ("rhs", big_rhs)]);
    let sub_expr = parse_expression(r"lhs \subseteq rhs").expect("parse");
    let sub_prog = compile_predicate(&sub_expr, &env, &Scope::default(), native, false)
        .expect("compile subset");
    assert!(
        eval_bool(&sub_prog, bad_cur.compact_slots().expect("s"), None, native).is_none(),
        "uncomparable lhs must deopt to AST"
    );
}

#[test]
fn review_regressions_record_miss_set_max_let_and_repeat_leak() {
    let native = Native::utf16();
    // 1. A record with other field names is not a member, whatever its values are.
    let env_rec = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s"]);
    let set8 = Value::set(
        (0..8).map(|i| Value::record([("a", Value::int(i)), ("b", Value::int(0))]).expect("rec")),
    );
    let cur_rec = make_frame(&env_rec, &[("s", set8)]);
    let probe = parse_expression(r"[a |-> TRUE, c |-> 0] \in s").expect("parse");
    let prog = compile_predicate(&probe, &env_rec, &Scope::default(), native, false).expect("prog");
    assert_eq!(
        eval_bool(&prog, cur_rec.compact_slots().expect("s"), None, native),
        Some(false)
    );

    // 2. Maximum({(LET y == x + 1 IN y) : x \in 1..n}) must clear lazy LET per iteration.
    let env_max = load_module_full(
        PHASE2A_VM_SPEC,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["rmState", "msgs"]),
    );
    let cur_max = make_frame(
        &env_max,
        &[("rmState", Value::int(3)), ("msgs", Value::empty_set())],
    );
    assert_val_parity(
        "Maximum({(LET y == x + 1 IN y) : x \\in 1..rmState})",
        &env_max,
        &cur_max,
        None,
        true,
    );

    // 3. SetRepeat followed by failing guard inside outer loop must not leak repeat multiplier.
    let env_repeat = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s", "x"]);
    let rep_expr = parse_expression(
        r"\E i \in s : (\E j \in {1, 2} : TRUE) /\ i > 1 /\ x' = i /\ UNCHANGED s",
    )
    .expect("parse rep");
    let rep_compiled = crate::relation::CompiledNext::compile_in_scope(
        &rep_expr,
        &Scope::default(),
        &env_repeat,
        native,
    )
    .expect("compile rep");
    let multi = rep_compiled
        .first_solver_multi_vm()
        .expect("dynamic outer \\E with inner witness count must compile to solver_multi_vm");
    let cur_repeat = make_frame(
        &env_repeat,
        &[
            ("s", Value::set([Value::int(1), Value::int(2)])),
            ("x", Value::int(0)),
        ],
    );
    assert_multi_matches_solver(&env_repeat, &rep_expr, multi, &cur_repeat, native, 2);
}

#[test]
fn review_regressions_schema_hit_and_outer_const_shadowing() {
    let native = Native::utf16();
    // 6. Multi-schema set with two same-length schemas must not build a RecordSetIndexEntry
    // that skips comparing against the other same-length schema on a schema-hit miss.
    let env_rec = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s"]);
    let mut elems: Vec<Value> = (0..7)
        .map(|i| Value::record([("a", Value::int(i)), ("b", Value::int(0))]).expect("rec"))
        .collect();
    elems.push(Value::record([("a", Value::bool(true)), ("c", Value::int(0))]).expect("rec"));
    let cur_rec = make_frame(&env_rec, &[("s", Value::set(elems))]);
    let probe = parse_expression(r"[a |-> 99, b |-> 0] \in s").expect("parse");
    let prog = compile_predicate(&probe, &env_rec, &Scope::default(), native, false).expect("prog");
    assert_eq!(
        eval_bool(&prog, cur_rec.compact_slots().expect("s"), None, native),
        Some(false)
    );

    // 7a. Multi-witness existential prefix before Or must decline MultiPlan::Or so
    // witness-first order (1, 2, 1, 2) is preserved rather than reordered (1, 1, 2, 2).
    let mut consts = ValueFrame::new();
    consts.insert("i".to_owned(), Value::int(3));
    let env_shadow = Environment::new(consts)
        .with_standard(StandardModule::Integers)
        .with_variables(["x"]);
    let prefix_or_expr =
        parse_expression(r"(\E i \in {1, 2} : TRUE) /\ (x' = 1 \/ x' = 2)").expect("parse prefix");
    let prefix_or_compiled = crate::relation::CompiledNext::compile_in_scope(
        &prefix_or_expr,
        &Scope::default(),
        &env_shadow,
        native,
    )
    .expect("compile prefix");
    assert!(
        prefix_or_compiled.first_solver_multi_vm().is_none(),
        "multi-witness existential prefix before Or must decline MultiPlan::Or"
    );

    // 7b. Simultaneous multi-bound WitnessCount after Or (both branches succeeding) must
    // evaluate later domains in outer scope (i = 3 => 6 witnesses per branch = 12 total)
    // and match solver candidate order exactly. TLC counts witnesses only while a
    // variable has no next value.
    let mut consts = ValueFrame::new();
    consts.insert("i".to_owned(), Value::int(3));
    let env_shadow = Environment::new(consts)
        .with_standard(StandardModule::Integers)
        .with_variables(["x", "y"]);
    let cur_shadow = make_frame(&env_shadow, &[("x", Value::int(0)), ("y", Value::int(0))]);
    for (source, expected) in [
        (
            r"(x' = 1 \/ x' = 2) /\ (\E i \in 1..2, j \in 1..i : TRUE) /\ y' = 0",
            12,
        ),
        (
            r"y' = 0 /\ (x' = 1 \/ x' = 2) /\ (\E i \in 1..2, j \in 1..i : TRUE)",
            2,
        ),
    ] {
        let shadow_expr = parse_expression(source).expect("parse shadow");
        let shadow_compiled = crate::relation::CompiledNext::compile_in_scope(
            &shadow_expr,
            &Scope::default(),
            &env_shadow,
            native,
        )
        .expect("compile shadow");
        let multi = shadow_compiled
            .first_solver_multi_vm()
            .expect("Or with a multi-bound witness count must compile to solver_multi_vm");
        assert_multi_matches_solver(
            &env_shadow,
            &shadow_expr,
            multi,
            &cur_shadow,
            native,
            expected,
        );
    }
}

#[test]
fn review_regressions_dynamic_multi_bound_and_effectful_or() {
    let native = Native::utf16();
    // 4. Dynamic multi-bound WitnessCount with empty first bound must not swallow bad second bound.
    let env_dyn = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s", "d", "x"]);
    let dyn_expr =
        parse_expression(r"\E i \in s, j \in d : TRUE /\ (x' = 1 \/ x' = 2) /\ UNCHANGED <<s, d>>")
            .expect("parse dyn");
    let dyn_compiled = crate::relation::CompiledNext::compile_in_scope(
        &dyn_expr,
        &Scope::default(),
        &env_dyn,
        native,
    )
    .expect("compile dyn");
    if let Some(multi) = dyn_compiled.first_solver_multi_vm() {
        let cur_bad = make_frame(
            &env_dyn,
            &[
                ("s", Value::empty_set()),
                ("d", Value::int(1)),
                ("x", Value::int(0)),
            ],
        );
        let (mut u, mut r) = (Vec::new(), Vec::new());
        assert!(
            crate::vm::eval_multi_action(
                multi,
                cur_bad.compact_slots().expect("s"),
                native,
                &mut u,
                &mut r,
            )
            .is_none(),
            "dynamic second domain error must not be suppressed by empty first bound"
        );
    }

    // 5. PrintT in a prefix before MultiPlan::Or must not compile into solver_multi_vm.
    let env_eff = Environment::default()
        .with_standard(StandardModule::Tlc)
        .with_variables(["x"]);
    let eff_expr = parse_expression(r#"PrintT("hi") /\ (x' = 1 \/ x' = 2)"#).expect("parse eff");
    let eff_compiled = crate::relation::CompiledNext::compile_in_scope(
        &eff_expr,
        &Scope::default(),
        &env_eff,
        native,
    )
    .expect("compile eff");
    assert!(
        eff_compiled.first_solver_multi_vm().is_none(),
        "effectful PrintT prefix must not compile into MultiPlan::Or"
    );
}

#[test]
fn review_regression_normalized_record_domain_missing_text_order() {
    let order = diodor_values::TextOrder::from_interned(["a", "b"]);
    let native = Native::interned(&order);
    let probe_val = Value::record([("b", Value::int(0)), ("c", Value::int(0))]).expect("probe");
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s"]);
    let expr = parse_expression(r"[b |-> 0, c |-> 0] \in s").expect("parse");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, false).expect("prog");
    for n in [48_i32, 49_i32] {
        let func = Value::function((0..n).map(|i| {
            (
                Value::record([("a", Value::int(i))]).expect("rec"),
                Value::int(i),
            )
        }))
        .expect("func");
        let dom = native.domain(&func).expect("dom");
        assert!(dom.is_normalized_explicit_set());
        assert!(
            matches!(
                native.contains(&dom, &probe_val),
                Err(diodor_values::ValueError::MissingTextOrder)
            ),
            "native membership on normalized {n}-key domain must fail with MissingTextOrder"
        );
        let cur = make_frame(&env, &[("s", dom)]);
        assert!(
            eval_bool(&prog, cur.compact_slots().expect("s"), None, native).is_none(),
            "VM must deopt on normalized {n}-key record set so MissingTextOrder is not suppressed"
        );
    }

    // Failed SetMax mapped-element lowering must abort compilation cleanly instead of
    // leaving an unpatched loop in the bytecode buffer and falling through to generic inlining.
    let env_max = load_module_full(
        PHASE2A_VM_SPEC,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc)
            .with_variables(["rmState", "msgs"]),
    );
    let bad_max =
        parse_expression("Maximum({Print(x, x) : x \\in 1..rmState}) = 0").expect("parse");
    assert!(
        compile_predicate(
            &bad_max,
            &env_max,
            &Scope::default(),
            Native::utf16(),
            false
        )
        .is_none(),
        "failed SetMax body compilation must abort instead of leaving partial loop bytecode"
    );
}

#[test]
fn review_regression_reversed_field_order_missing_text_order() {
    // Unnormalized 5-schema record set (widths 2..=6) probed with reversed width-2 fields
    // where one field name is absent from TextOrder must preserve MissingTextOrder (VM deopt).
    let env = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s"]);
    let order_rev = diodor_values::TextOrder::from_interned(["a", "c", "d", "e", "f"]);
    let native_rev = Native::interned(&order_rev);
    let set5 = Value::set([
        Value::record([("a", Value::int(0)), ("z", Value::int(0))]).expect("w2a"),
        Value::record([("a", Value::int(1)), ("z", Value::int(0))]).expect("w2b"),
        Value::record([("a", Value::int(2)), ("z", Value::int(0))]).expect("w2c"),
        Value::record([("a", Value::int(3)), ("z", Value::int(0))]).expect("w2d"),
        Value::record([
            ("a", Value::int(0)),
            ("c", Value::int(0)),
            ("d", Value::int(0)),
        ])
        .expect("w3"),
        Value::record([
            ("a", Value::int(0)),
            ("c", Value::int(0)),
            ("d", Value::int(0)),
            ("e", Value::int(0)),
        ])
        .expect("w4"),
        Value::record([
            ("a", Value::int(0)),
            ("c", Value::int(0)),
            ("d", Value::int(0)),
            ("e", Value::int(0)),
            ("f", Value::int(0)),
        ])
        .expect("w5"),
        Value::record([
            ("a", Value::int(0)),
            ("c", Value::int(0)),
            ("d", Value::int(0)),
            ("e", Value::int(0)),
            ("f", Value::int(0)),
            ("z", Value::int(0)),
        ])
        .expect("w6"),
    ]);
    let probe_rev = Value::record([("z", Value::int(0)), ("a", Value::int(99))]).expect("rev");
    assert!(
        matches!(
            native_rev.contains(&set5, &probe_rev),
            Err(diodor_values::ValueError::MissingTextOrder)
        ),
        "native membership on 5-schema set with reversed uninterned field must fail with MissingTextOrder"
    );
    let mut cache = crate::vm::value::VmUpdateCache::default();
    let raw5 = set5.explicit_set_raw().expect("raw");
    assert!(
        cache
            .record_set_contains_cached(&set5, raw5, &probe_rev, native_rev)
            .is_none(),
        "record_set_contains_cached must deopt on reversed field order"
    );
    let rev_expr = parse_expression(r"[z |-> 0, a |-> 99] \in s").expect("parse rev");
    let rev_prog =
        compile_predicate(&rev_expr, &env, &Scope::default(), native_rev, false).expect("prog");
    let cur5 = make_frame(&env, &[("s", set5.clone())]);
    assert!(
        eval_bool(
            &rev_prog,
            cur5.compact_slots().expect("s"),
            None,
            native_rev
        )
        .is_none(),
        "VM must deopt on reversed field order so MissingTextOrder is not suppressed"
    );

    // When all fields ARE in TextOrder, permuted-order probes hit RecordSetIndexEntry cleanly.
    let order_full = diodor_values::TextOrder::from_interned(["a", "c", "d", "e", "f", "z"]);
    let native_full = Native::interned(&order_full);
    let hit_rev = Value::record([("z", Value::int(0)), ("a", Value::int(2))]).expect("hit_rev");
    assert_eq!(
        cache.record_set_contains_cached(&set5, raw5, &hit_rev, native_full),
        Some(true),
        "permuted probe with all fields ordered must hit RecordSetIndexEntry"
    );
    assert_eq!(
        cache.record_set_contains_cached(&set5, raw5, &probe_rev, native_full),
        Some(false),
        "absent permuted probe with all fields ordered must return Some(false)"
    );
}

#[test]
fn review_regression_normalized_singleton_union_missing_text_order() {
    // Normalized 49-key untyped model domain unioned with a fresh uninterned model value
    // must bypass both hash indexes and preserve MissingTextOrder via VM deopt.
    let model_names: Vec<String> = (0..49_i32).map(|i| format!("m{i}")).collect();
    let model_order =
        diodor_values::TextOrder::from_interned(model_names.iter().map(String::as_str));
    let native_m = Native::interned(&model_order);
    let func_m = Value::function(
        model_names
            .iter()
            .zip(0..49_i32)
            .map(|(name, i)| (Value::model(name.as_str()), Value::int(i))),
    )
    .expect("func_m");
    let dom_m = native_m.domain(&func_m).expect("dom_m");
    let fresh_m = Value::model("unregistered_model");
    assert!(
        matches!(
            native_m.contains(&dom_m, &fresh_m),
            Err(diodor_values::ValueError::MissingTextOrder)
        ),
        "native membership on normalized 49-model domain must fail with MissingTextOrder"
    );
    let env_u = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s", "m"]);
    let union_expr = parse_expression(r"(s \cup {m}) = s").expect("parse union");
    let union_prog =
        compile_predicate(&union_expr, &env_u, &Scope::default(), native_m, false).expect("prog");
    let cur_u = make_frame(&env_u, &[("s", dom_m), ("m", fresh_m)]);
    assert!(
        eval_bool(
            &union_prog,
            cur_u.compact_slots().expect("s"),
            None,
            native_m
        )
        .is_none(),
        "singleton union on normalized set must deopt so MissingTextOrder is not suppressed"
    );

    // Same worker, normalized 8-key model domain (<= MAX_CACHED_SET_LEN): first evaluate
    // under an order containing `m`, then under an order omitting `m`; the union result
    // cache must not serve the first result and hide MissingTextOrder on the second call.
    let small_names: Vec<String> = (0..8_i32).map(|i| format!("k{i}")).collect();
    let mut with_m: Vec<&str> = small_names.iter().map(String::as_str).collect();
    with_m.push("probe_m");
    let order_with_m = diodor_values::TextOrder::from_interned(with_m);
    let order_without_m =
        diodor_values::TextOrder::from_interned(small_names.iter().map(String::as_str));
    let native_with_m = Native::interned(&order_with_m);
    let native_without_m = Native::interned(&order_without_m);
    let func8 = Value::function(
        small_names
            .iter()
            .zip(0..8_i32)
            .map(|(name, i)| (Value::model(name.as_str()), Value::int(i))),
    )
    .expect("func8");
    let dom8 = native_with_m.domain(&func8).expect("dom8");
    let probe_m = Value::model("probe_m");
    let cur8 = make_frame(&env_u, &[("s", dom8), ("m", probe_m)]);
    let prog_with = compile_predicate(&union_expr, &env_u, &Scope::default(), native_with_m, false)
        .expect("prog_with");
    assert_eq!(
        eval_bool(
            &prog_with,
            cur8.compact_slots().expect("s"),
            None,
            native_with_m
        ),
        Some(false),
        "first call with probe_m in TextOrder should succeed cleanly"
    );
    let prog_without = compile_predicate(
        &union_expr,
        &env_u,
        &Scope::default(),
        native_without_m,
        false,
    )
    .expect("prog_without");
    assert!(
        eval_bool(
            &prog_without,
            cur8.compact_slots().expect("s"),
            None,
            native_without_m
        )
        .is_none(),
        "second call omitting probe_m from TextOrder must not hit union result cache"
    );
}

#[test]
fn review_regression_update_cache_isolates_text_order() {
    // Unnormalized small record set across two TextOrders on the same worker:
    // s = {[a |-> 0, b |-> TRUE]}, m = [a |-> 1, b |-> 7].
    // Under a < b, 0 /= 1 short-circuits and both union/remove succeed; under b < a,
    // TRUE vs 7 raises Incompatible so the second call must deopt instead of reusing cache.
    let env_u = Environment::default()
        .with_standard(StandardModule::Integers)
        .with_variables(["s", "m"]);
    let order_ab = diodor_values::TextOrder::from_interned(["a", "b"]);
    let order_ba = diodor_values::TextOrder::from_interned(["b", "a"]);
    let native_ab = Native::interned(&order_ab);
    let native_ba = Native::interned(&order_ba);
    let rec_s =
        Value::set([Value::record([("a", Value::int(0)), ("b", Value::bool(true))]).expect("rs")]);
    let rec_m = Value::record([("a", Value::int(1)), ("b", Value::int(7))]).expect("rm");
    let cur_rec = make_frame(&env_u, &[("s", rec_s), ("m", rec_m)]);
    for src in [r"(s \cup {m}) = s", r"(s \ {m}) = s"] {
        let expr = parse_expression(src).expect("parse rec set op");
        let prog_ab =
            compile_predicate(&expr, &env_u, &Scope::default(), native_ab, false).expect("ab");
        assert!(
            eval_bool(
                &prog_ab,
                cur_rec.compact_slots().expect("s"),
                None,
                native_ab
            )
            .is_some(),
            "{src} under a < b must evaluate cleanly"
        );
        let prog_ba =
            compile_predicate(&expr, &env_u, &Scope::default(), native_ba, false).expect("ba");
        assert!(
            eval_bool(
                &prog_ba,
                cur_rec.compact_slots().expect("s"),
                None,
                native_ba
            )
            .is_none(),
            "{src} under b < a must not reuse a < b result cache and must deopt"
        );
    }
}

#[test]
fn record_set_index_cached_domain_perm_and_kind_guard_parity() {
    let order_full = diodor_values::TextOrder::from_interned(["a", "b", "c", "d", "e"]);
    let order_missing = diodor_values::TextOrder::from_interned(["a", "c", "d", "e"]);
    let native_full = Native::interned(&order_full);
    let native_missing = Native::interned(&order_missing);

    let ly_ab = diodor_values::RecordLayout::new(["a", "b"]).expect("ly_ab");
    let ly_ba = diodor_values::RecordLayout::new(["b", "a"]).expect("ly_ba");
    let set8 = Value::set(
        (0..8_i32)
            .map(|i| Value::record_with_layout(&ly_ab, vec![Value::int(i), Value::string("ok")])),
    );
    let raw8 = set8.explicit_set_raw().expect("raw8");
    let mut cache = crate::vm::value::VmUpdateCache::default();

    // Fast path A (same-order domain ptr hit + kind mismatch deopt).
    let same_hit = Value::record_with_layout(&ly_ab, vec![Value::int(3), Value::string("ok")]);
    let same_miss = Value::record_with_layout(&ly_ab, vec![Value::int(99), Value::string("ok")]);
    let same_bad_kind =
        Value::record_with_layout(&ly_ab, vec![Value::bool(true), Value::string("ok")]);
    assert_eq!(
        cache.record_set_contains_cached(&set8, raw8, &same_hit, native_full),
        Some(true)
    );
    assert_eq!(
        cache.record_set_contains_cached(&set8, raw8, &same_miss, native_full),
        Some(false)
    );
    assert!(
        cache
            .record_set_contains_cached(&set8, raw8, &same_bad_kind, native_full)
            .is_none()
    );

    // Fast path B (permuted domain cached on 1st call, hit on 2nd, kind mismatch deopt on 3rd).
    let perm_hit = Value::record_with_layout(&ly_ba, vec![Value::string("ok"), Value::int(5)]);
    let perm_miss = Value::record_with_layout(&ly_ba, vec![Value::string("no"), Value::int(5)]);
    let perm_bad_kind = Value::record_with_layout(&ly_ba, vec![Value::int(0), Value::int(5)]);
    assert_eq!(
        cache.record_set_contains_cached(&set8, raw8, &perm_hit, native_full),
        Some(true)
    );
    assert_eq!(
        cache.record_set_contains_cached(&set8, raw8, &perm_miss, native_full),
        Some(false)
    );
    assert!(
        cache
            .record_set_contains_cached(&set8, raw8, &perm_bad_kind, native_full)
            .is_none()
    );

    // Switching to a TextOrder omitting "b" must invalidate cached perm_domain and deopt.
    assert!(
        cache
            .record_set_contains_cached(&set8, raw8, &perm_miss, native_missing)
            .is_none()
    );
}

fn quorum_cover_test_env() -> (diodor_values::TextOrder, Environment<'static, 'static>) {
    let order = diodor_values::TextOrder::from_interned([
        "type", "ins", "bal", "val", "acc", "phase2b", "phase1a", "prepared", "aborted", "r1",
        "r2", "a1", "a2", "a3",
    ]);
    let ballot = Value::set([Value::int(0), Value::int(1)]);
    let majority = Value::set([
        Value::set([Value::model("a1"), Value::model("a2")]),
        Value::set([Value::model("a1"), Value::model("a3")]),
        Value::set([Value::model("a2"), Value::model("a3")]),
    ]);
    let mut env = Environment::default().with_variables(["msgs", "rm"]);
    env.cache_value("Ballot".to_owned(), ballot);
    env.cache_value("Majority".to_owned(), majority);
    env.cache_value("r1".to_owned(), Value::model("r1"));
    env.cache_value("r2".to_owned(), Value::model("r2"));
    (order, env)
}

fn phase2b_msg(ins: &str, bal: i32, val: &str, acc: &str) -> Value {
    Value::record([
        ("type", Value::string("phase2b")),
        ("ins", Value::model(ins)),
        ("bal", Value::int(bal)),
        ("val", Value::string(val)),
        ("acc", Value::model(acc)),
    ])
    .expect("p2b")
}

#[test]
fn quorum_record_cover_boolean_and_error_parity() {
    let (order, env) = quorum_cover_test_env();
    let native = Native::interned(&order);
    let bool_expr = parse_expression(
        r#"\E b \in Ballot, MS \in Majority : \A ac \in MS : [type |-> "phase2b", ins |-> rm, bal |-> b, val |-> "prepared", acc |-> ac] \in msgs"#,
    )
    .expect("parse bool");
    let bool_prog =
        compile_predicate(&bool_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        bool_prog.code.iter().any(|i| matches!(
            i,
            Instr::RefQuorumRecordCover {
                count_mode: false,
                ..
            }
        )),
        "expected RefQuorumRecordCover (boolean) in {:?}",
        bool_prog.code
    );
    let make_phase1a = |ins: &str, bal: i32| {
        Value::record([
            ("type", Value::string("phase1a")),
            ("ins", Value::model(ins)),
            ("bal", Value::int(bal)),
        ])
        .expect("p1a")
    };
    let cases = [
        (Value::set([]), false),
        (Value::set([make_phase1a("r1", 1)]), false),
        (
            Value::set([
                make_phase1a("r1", 1),
                phase2b_msg("r1", 0, "prepared", "a1"),
            ]),
            false,
        ),
        (
            Value::set([
                make_phase1a("r1", 1),
                phase2b_msg("r1", 0, "prepared", "a1"),
                phase2b_msg("r1", 1, "prepared", "a2"),
            ]),
            false,
        ),
        (
            Value::set([
                make_phase1a("r1", 1),
                phase2b_msg("r1", 0, "prepared", "a1"),
                phase2b_msg("r1", 0, "prepared", "a2"),
            ]),
            true,
        ),
        (
            Value::set([
                phase2b_msg("r1", 1, "prepared", "a2"),
                phase2b_msg("r1", 1, "prepared", "a3"),
            ])
            .deep_clone_unique(),
            true,
        ),
    ];
    for (msgs, want) in cases {
        let frame = make_frame(&env, &[("msgs", msgs), ("rm", Value::model("r1"))]);
        assert_eq!(
            eval_bool(&bool_prog, frame.compact_slots().expect("s"), None, native),
            Some(want)
        );
    }

    // Permuted field order with missing TextOrder must deopt cleanly (preserve MissingTextOrder).
    let order_missing = diodor_values::TextOrder::from_interned([
        "type", "ins", "bal", "val", "phase2b", "prepared", "r1", "a1", "a2", "a3",
    ]);
    let native_missing = Native::interned(&order_missing);
    let perm_msgs = Value::set([Value::record([
        ("acc", Value::model("a1")),
        ("type", Value::string("phase2b")),
        ("ins", Value::model("r1")),
        ("bal", Value::int(0)),
        ("val", Value::string("prepared")),
    ])
    .expect("perm")]);
    let perm_frame = make_frame(&env, &[("msgs", perm_msgs), ("rm", Value::model("r1"))]);
    assert!(
        eval_bool(
            &bool_prog,
            perm_frame.compact_slots().expect("s"),
            None,
            native_missing
        )
        .is_none(),
        "permuted record with uninterned field must deopt to preserve MissingTextOrder"
    );
}

#[test]
fn quorum_record_cover_count_multiplicity_parity() {
    let (order, env) = quorum_cover_test_env();
    let native = Native::interned(&order);
    let count_action = parse_expression(
        r#"
        /\ LET Decided(v) ==
                 \E b \in Ballot, MS \in Majority :
                   \A ac \in MS :
                     [type |-> "phase2b", ins |-> r1, bal |-> b, val |-> v, acc |-> ac] \in msgs
           IN  \/ /\ Decided("aborted")
                  /\ msgs' = msgs
               \/ /\ FALSE
                  /\ Decided("prepared")
                  /\ msgs' = msgs
        /\ UNCHANGED rm
        "#,
    )
    .expect("parse count");
    let compiled = crate::relation::CompiledNext::compile_in_scope(
        &count_action,
        &Scope::default(),
        &env,
        native,
    )
    .expect("compile count action");
    let multi = compiled
        .first_solver_multi_vm()
        .expect("expected solver_multi_vm");
    assert!(
        multi.program.code.iter().any(|i| matches!(
            i,
            Instr::RefQuorumRecordCover {
                count_mode: true,
                ..
            }
        )),
        "expected RefQuorumRecordCover (count) in {:?}",
        multi.program.code
    );
    // All 3 acceptors at ballot 0 (3 majorities) + 2 acceptors at ballot 1 (1 majority) = 4 witnesses.
    let msgs_4 = Value::set([
        phase2b_msg("r1", 0, "aborted", "a1"),
        phase2b_msg("r1", 0, "aborted", "a2"),
        phase2b_msg("r1", 0, "aborted", "a3"),
        phase2b_msg("r1", 1, "aborted", "a1"),
        phase2b_msg("r1", 1, "aborted", "a3"),
    ])
    .deep_clone_unique();
    let frame_4 = make_frame(&env, &[("msgs", msgs_4), ("rm", Value::model("r1"))]);
    let (mut updates, mut ranges) = (Vec::new(), Vec::new());
    assert!(
        super::eval_multi_action(
            multi,
            frame_4.compact_slots().expect("s"),
            native,
            &mut updates,
            &mut ranges
        )
        .is_some()
    );
    assert_eq!(ranges.len(), 4, "expected exact 4 (b, MS) witnesses");
}

#[test]
fn quorum_record_cover_shadowing_text_order_rollback_interval_and_generic_fallback() {
    let (order, mut env) = quorum_cover_test_env();
    let native = Native::interned(&order);
    env.cache_value("F1".to_owned(), Value::set([Value::set([Value::int(1)])]));
    env.cache_value(
        "BigF".to_owned(),
        Value::set([Value::interval(1, 1_000_000_000)]),
    );
    env.cache_value("ac".to_owned(), Value::int(0));
    let cur_inst_body = parse_expression("rm").expect("parse CurInst");
    let env = env.with_operator("CurInst", OperatorClosure::new(&[], &cur_inst_body));

    // Shadowed quorum member inside IF must NOT be hoisted out of the binder.
    let shadow_expr = parse_expression(
        r"\E MS \in F1 : \A ac \in MS : [ins |-> ac, bal |-> IF ac = 1 THEN 1 ELSE 0] \in msgs",
    )
    .expect("parse shadow");
    let shadow_prog =
        compile_predicate(&shadow_expr, &env, &Scope::default(), native, false).expect("compile");
    let rec_11 = Value::record([("ins", Value::int(1)), ("bal", Value::int(1))]).expect("rec");
    let frame_11 = make_frame(
        &env,
        &[("msgs", Value::set([rec_11])), ("rm", Value::model("r1"))],
    );
    assert_eq!(
        eval_bool(
            &shadow_prog,
            frame_11.compact_slots().expect("s"),
            None,
            native
        ),
        Some(true),
        "IF referencing ac must read inner ac=1, not outer ac=0"
    );

    // Different execution TextOrder must deopt even on S = {}.
    let bool_expr = parse_expression(
        r#"\E b \in Ballot, MS \in Majority : \A ac \in MS : [type |-> "phase2b", ins |-> rm, bal |-> b, val |-> "prepared", acc |-> ac] \in msgs"#,
    )
    .expect("parse bool");
    let bool_prog =
        compile_predicate(&bool_expr, &env, &Scope::default(), native, false).expect("compile");
    let other_order = diodor_values::TextOrder::from_interned(["type", "ins", "bal", "val"]);
    let empty_frame = make_frame(
        &env,
        &[("msgs", Value::set([])), ("rm", Value::model("r1"))],
    );
    assert!(
        eval_bool(
            &bool_prog,
            empty_frame.compact_slots().expect("s"),
            None,
            Native::interned(&other_order)
        )
        .is_none(),
        "mismatched TextOrder must deopt before empty-set fast return"
    );

    // Rejected quorum cover after a zero-arg state op (CurInst) must cleanly roll back call_pcs.
    let rollback_expr = parse_expression(
        r#"\E b \in Ballot, MS \in Majority : \A ac \in MS : [type |-> "phase2b", ins |-> CurInst, bal |-> b, val |-> IF b = 0 THEN "prepared" ELSE "aborted", acc |-> ac] \in msgs"#,
    )
    .expect("parse rollback");
    let rollback_prog = compile_predicate(&rollback_expr, &env, &Scope::default(), native, false)
        .expect("rollback compile must succeed cleanly");
    let msgs_hit = Value::set([
        phase2b_msg("r1", 0, "prepared", "a1"),
        phase2b_msg("r1", 0, "prepared", "a2"),
    ]);
    let frame_hit = make_frame(&env, &[("msgs", msgs_hit), ("rm", Value::model("r1"))]);
    assert_eq!(
        eval_bool(
            &rollback_prog,
            frame_hit.compact_slots().expect("s"),
            None,
            native
        ),
        Some(true)
    );

    // Huge interval quorum {1..1_000_000_000} must bail cleanly without OOM.
    let huge_expr = parse_expression(r"\E MS \in BigF : \A ac \in MS : [bal |-> ac] \in msgs")
        .expect("parse huge");
    let huge_prog =
        compile_predicate(&huge_expr, &env, &Scope::default(), native, false).expect("compile");
    assert!(
        !huge_prog
            .code
            .iter()
            .any(|i| matches!(i, Instr::RefQuorumRecordCover { .. }))
    );
}

#[test]
fn quorum_record_cover_generic_fallback_and_incompatible_deopt() {
    let (_, env) = quorum_cover_test_env();
    let full_order = diodor_values::TextOrder::from_interned([
        "type", "ins", "bal", "val", "acc", "extra", "phase2b", "prepared", "aborted", "r1", "r2",
        "a1", "a2", "a3",
    ]);
    let full_native = Native::interned(&full_order);
    let bool_expr = parse_expression(
        r#"\E b \in Ballot, MS \in Majority : \A ac \in MS : [type |-> "phase2b", ins |-> rm, bal |-> b, val |-> "prepared", acc |-> ac] \in msgs"#,
    )
    .expect("parse bool");
    let full_prog = compile_predicate(&bool_expr, &env, &Scope::default(), full_native, false)
        .expect("compile full");
    let other_five = Value::record([
        ("type", Value::string("phase2b")),
        ("ins", Value::model("r1")),
        ("bal", Value::int(0)),
        ("val", Value::string("prepared")),
        ("extra", Value::int(7)),
    ])
    .expect("other5");
    let multi_schema = Value::set([
        other_five,
        phase2b_msg("r1", 0, "prepared", "a1"),
        phase2b_msg("r1", 0, "prepared", "a2"),
    ]);
    let frame_ms = make_frame(&env, &[("msgs", multi_schema), ("rm", Value::model("r1"))]);
    assert_eq!(
        eval_bool(
            &full_prog,
            frame_ms.compact_slots().expect("s"),
            None,
            full_native
        ),
        Some(true),
        "same-width multi-schema set must evaluate in generic fallback without deopting"
    );
    let bad_rec = Value::record([
        ("type", Value::int(99)),
        ("ins", Value::model("r1")),
        ("bal", Value::int(0)),
        ("val", Value::string("prepared")),
        ("acc", Value::model("a1")),
    ])
    .expect("bad");
    let frame_bad = make_frame(
        &env,
        &[("msgs", Value::set([bad_rec])), ("rm", Value::model("r1"))],
    );
    assert!(
        eval_bool(
            &full_prog,
            frame_bad.compact_slots().expect("s"),
            None,
            full_native
        )
        .is_none(),
        "incompatible field type must still deopt"
    );
}

#[test]
fn quorum_record_cover_generic_fallback_asymmetric_eq_and_typed_model_deopt() {
    let order = diodor_values::TextOrder::from_interned(["m", "f", "a", "T_a"]);
    let native = Native::interned(&order);
    let mut env = Environment::default().with_variables(["msgs"]);
    env.cache_value(
        "FA".to_owned(),
        Value::set([Value::set([Value::string("a")])]),
    );
    env.cache_value("F1".to_owned(), Value::set([Value::set([Value::int(1)])]));

    // Tuple <<"a">> in member slot vs string quorum {{"a"}} must deopt (not drop witness).
    let str_expr =
        parse_expression(r"\E MS \in FA : \A ac \in MS : [m |-> ac] \in msgs").expect("parse str");
    let str_prog =
        compile_predicate(&str_expr, &env, &Scope::default(), native, false).expect("compile");
    let tup_rec =
        Value::record([("m", Value::tuple([Value::string("a")]).expect("tup"))]).expect("rec");
    let frame_tup = make_frame(&env, &[("msgs", Value::set([tup_rec]))]);
    assert!(
        eval_bool(
            &str_prog,
            frame_tup.compact_slots().expect("s"),
            None,
            native
        )
        .is_none(),
        "non-scalar tuple in string member slot must deopt"
    );

    // Typed model value in int member slot must deopt to preserve TypedModelWithConcrete.
    let int_expr =
        parse_expression(r"\E MS \in F1 : \A ac \in MS : [m |-> ac] \in msgs").expect("parse int");
    let int_prog =
        compile_predicate(&int_expr, &env, &Scope::default(), native, false).expect("compile");
    let typed_rec = Value::record([("m", Value::model("T_a"))]).expect("typed");
    let frame_typed = make_frame(&env, &[("msgs", Value::set([typed_rec]))]);
    assert!(
        eval_bool(
            &int_prog,
            frame_typed.compact_slots().expect("s"),
            None,
            native
        )
        .is_none(),
        "typed model vs int member must deopt"
    );

    // Normalized {[m |-> 1, f |-> <<"a">>]} probed with f="a" must deopt (probe-left Incompatible).
    let norm_expr =
        parse_expression(r#"\E MS \in F1 : \A ac \in MS : [m |-> ac, f |-> "a"] \in msgs"#)
            .expect("parse norm");
    let norm_prog =
        compile_predicate(&norm_expr, &env, &Scope::default(), native, false).expect("compile");
    let norm_rec = Value::record([
        ("m", Value::int(1)),
        ("f", Value::tuple([Value::string("a")]).expect("tup")),
    ])
    .expect("rec");
    let norm_set = native
        .deep_normalize(&Value::set([norm_rec]))
        .expect("norm");
    let frame_norm = make_frame(&env, &[("msgs", norm_set)]);
    assert!(
        eval_bool(
            &norm_prog,
            frame_norm.compact_slots().expect("s"),
            None,
            native
        )
        .is_none(),
        "asymmetric string-vs-tuple fixed field must deopt"
    );

    // Normalized set containing a string unranked under the active TextOrder must deopt
    // even when probe record width differs from stored records.
    let norm_full_order = diodor_values::TextOrder::from_interned(["x", "y", "a", "b", "m"]);
    let norm_full_native = Native::interned(&norm_full_order);
    let xy_set = norm_full_native
        .deep_normalize(&Value::set([
            Value::record([("x", Value::string("a")), ("y", Value::int(0))]).expect("r1"),
            Value::record([("x", Value::string("b")), ("y", Value::int(0))]).expect("r2"),
        ]))
        .expect("norm xy");
    let norm_partial_order = diodor_values::TextOrder::from_interned(["x", "y", "a", "m"]);
    let norm_partial_native = Native::interned(&norm_partial_order);
    let partial_prog = compile_predicate(
        &int_expr,
        &env,
        &Scope::default(),
        norm_partial_native,
        false,
    )
    .expect("compile partial");
    let frame_xy = make_frame(&env, &[("msgs", xy_set)]);
    assert!(
        eval_bool(
            &partial_prog,
            frame_xy.compact_slots().expect("s"),
            None,
            norm_partial_native
        )
        .is_none(),
        "normalized set with unranked stored string must deopt to preserve MissingTextOrder"
    );
}

#[test]
fn incremental_set_subset_provenance_and_multi_domain_record_schema_parity() {
    let env = Environment::default().with_variables(["msgs", "Message"]);
    let native = Native::utf16();
    let expr = parse_expression(r"msgs \subseteq Message").expect("parse subset");
    let prog = compile_predicate(&expr, &env, &Scope::default(), native, false).expect("compile");

    let message = Value::set((0..20_i32).map(|i| {
        Value::record([("type", Value::string("p1")), ("val", Value::int(i))]).expect("msg")
    }));
    let parent = Value::set((0..10_i32).map(|i| {
        Value::record([("type", Value::string("p1")), ("val", Value::int(i))])
            .expect("rec")
            .deep_clone_unique()
    }));
    // Sibling 1 warms (parent, Message) -> true via full check + distinct same-order MapDomains.
    let add_ok_1 = Value::record([("type", Value::string("p1")), ("val", Value::int(11))])
        .expect("r11")
        .deep_clone_unique();
    let sib_1 = parent.set_insert_unique(add_ok_1).expect("sib1");
    let f1 = make_frame(&env, &[("msgs", sib_1), ("Message", message.clone())]);
    assert_eq!(
        eval_bool(&prog, f1.compact_slots().expect("s"), None, native),
        Some(true)
    );

    // Sibling 2 hits OP_SET_SUBSET_TRUE on parent and validates only appended slice (including dup).
    let add_dup = Value::record([("type", Value::string("p1")), ("val", Value::int(0))])
        .expect("dup")
        .deep_clone_unique();
    let add_ok_2 = Value::record([("type", Value::string("p1")), ("val", Value::int(12))])
        .expect("r12")
        .deep_clone_unique();
    let sib_2 = parent.set_union_slice(&[add_dup, add_ok_2]).expect("sib2");
    let f2 = make_frame(&env, &[("msgs", sib_2), ("Message", message.clone())]);
    assert_eq!(
        eval_bool(&prog, f2.compact_slots().expect("s"), None, native),
        Some(true)
    );

    // Sibling 3 appends an out-of-range record: incremental check must return false.
    let add_miss = Value::record([("type", Value::string("p1")), ("val", Value::int(99))])
        .expect("miss")
        .deep_clone_unique();
    let sib_3 = parent.set_insert_unique(add_miss).expect("sib3");
    let f3 = make_frame(&env, &[("msgs", sib_3), ("Message", message.clone())]);
    assert_eq!(
        eval_bool(&prog, f3.compact_slots().expect("s"), None, native),
        Some(false)
    );

    // Sibling 4 appends a record with incompatible field type: must deopt to preserve TLC error.
    let add_bad = Value::record([("type", Value::int(1)), ("val", Value::int(13))])
        .expect("bad")
        .deep_clone_unique();
    let sib_4 = parent.set_insert_unique(add_bad).expect("sib4");
    let f4 = make_frame(&env, &[("msgs", sib_4), ("Message", message)]);
    assert_eq!(
        eval_bool(&prog, f4.compact_slots().expect("s"), None, native),
        None
    );
}

#[test]
fn multi_permuted_record_domains_cache_and_preserve_text_order_errors() {
    let mut cache = super::value::VmUpdateCache::default();
    let msg =
        Value::set((0..12_i32).map(|i| {
            Value::record([("a", Value::string("ok")), ("b", Value::int(i))]).expect("msg")
        }));
    let raw = msg.explicit_set_raw().expect("raw");
    let full_order = diodor_values::TextOrder::from_interned(["a", "b", "ok"]);
    let full_native = Native::interned(&full_order);
    let ly1 = diodor_values::RecordLayout::new(["b", "a"]).expect("ly1");
    let ly2 = diodor_values::RecordLayout::new(["b", "a"]).expect("ly2");
    assert_ne!(ly1.domain_addr(), ly2.domain_addr());

    let hit1 = Value::record_with_layout(&ly1, vec![Value::int(1), Value::string("ok")]);
    let hit2 = Value::record_with_layout(&ly2, vec![Value::int(2), Value::string("ok")]);
    assert_eq!(
        cache.record_set_contains_cached(&msg, raw, &hit1, full_native),
        Some(true)
    );
    assert_eq!(
        cache.record_set_contains_cached(&msg, raw, &hit2, full_native),
        Some(true)
    );
    let idx = cache
        .get_or_build_record_set_index(&msg, raw)
        .expect("record set index");
    let cached_addrs: Vec<usize> = idx.schemas[0]
        .perm_domains
        .iter()
        .map(|(d, _)| d.domain_addr())
        .collect();
    assert!(cached_addrs.contains(&ly1.domain_addr()));
    assert!(cached_addrs.contains(&ly2.domain_addr()));

    // Reuse the second warmed layout for a miss, a wrong-kind probe, and a partial TextOrder switch.
    let miss2 = Value::record_with_layout(&ly2, vec![Value::int(99), Value::string("ok")]);
    let bad2 = Value::record_with_layout(&ly2, vec![Value::string("bad"), Value::string("ok")]);
    assert_eq!(
        cache.record_set_contains_cached(&msg, raw, &miss2, full_native),
        Some(false)
    );
    assert_eq!(
        cache.record_set_contains_cached(&msg, raw, &bad2, full_native),
        None
    );
    let partial_order = diodor_values::TextOrder::from_interned(["a", "ok"]);
    let partial_native = Native::interned(&partial_order);
    assert_eq!(
        cache.record_set_contains_cached(&msg, raw, &hit2, partial_native),
        None
    );
}

#[test]
fn adaptive_union_cache_bypasses_low_hit_recovers_and_keeps_high_hit() {
    let mut cache = super::value::VmUpdateCache::default();
    for _ in 0..300 {
        assert!(cache.should_use_union_cache());
        cache.record_union_cache(true);
    }
    cache.clear();
    for _ in 0..256 {
        assert!(cache.should_use_union_cache());
        cache.record_union_cache(false);
    }
    for _ in 0..16_384 {
        assert!(!cache.should_use_union_cache());
    }
    assert!(cache.should_use_union_cache());

    // Rollover at 1024 with 128 hits (exact 12.5%): the next miss must halve first and count (64/513 -> bypass).
    cache.clear();
    for i in 0..1024 {
        assert!(cache.should_use_union_cache());
        cache.record_union_cache(i < 128);
    }
    assert!(cache.should_use_union_cache());
    cache.record_union_cache(false);
    assert!(!cache.should_use_union_cache());
}

/// A variable that starts as a set which TLC does not list, and changes one
/// element at a time, is not left to the interpreter.
#[test]
fn sets_that_tlc_does_not_list_change_in_the_vm() {
    let source = r"
---- MODULE Unlisted ----
EXTENDS Integers, FiniteSets
VARIABLE avail
====
";
    let env = load_module_full(
        source,
        Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::FiniteSets)
            .with_variables(["avail"]),
    );
    for (set, item, other, outside) in [
        (r"(1..3) \X (1..3)", "<<1, 2>>", "<<4, 4>>", "7"),
        (
            "[a : 1..3, b : 1..3]",
            "[a |-> 1, b |-> 2]",
            "[a |-> 4, b |-> 4]",
            "<<1>>",
        ),
        ("SUBSET (1..3)", "{1, 2}", "{4}", "7"),
    ] {
        let mut evaluator = Evaluator::new(Native::utf16());
        let expression = parse_expression(set).expect("set");
        let start = evaluator
            .evaluate(&expression, Context::new(&env, &ValueFrame::new()))
            .expect("value");
        assert!(start.origin().converts(), "{set}");
        let frame = make_frame(&env, &[("avail", start.clone())]);
        for changed in [
            format!(r"avail \ {{{item}}}"),
            format!(r"avail \cup {{{other}}}"),
            format!(r"(avail \ {{{item}}}) \cup {{{other}}}"),
            format!(r"avail \cup {{{item}, {other}}}"),
            format!(r"avail \ {{{item}, {other}}}"),
        ] {
            assert_val_parity(&changed, &env, &frame, None, true);
            let expression = parse_expression(&changed).expect("change");
            let program =
                compile_expr(&expression, &env, &Scope::default(), Native::utf16(), false)
                    .expect("program");
            let slots = frame.compact_slots().expect("slots");
            let made = eval_value(&program, slots, None, Native::utf16()).expect("value");
            assert!(made.origin().converts_as(start.origin()), "{changed}");
        }
        for test in [
            format!(r"{item} \in avail"),
            format!(r"{other} \in avail"),
            format!(r"avail \cap {{{other}}} = {{}}"),
        ] {
            assert_pred_parity(&test, &env, &frame, None, true);
        }
        assert_pred_parity(&format!(r"{outside} \in avail"), &env, &frame, None, false);
    }
}

/// A constant filter is not a plain set where an item is tested against it, and
/// the VM still tests it.
#[test]
fn a_constant_filter_is_tested_in_the_vm() {
    let native = Native::utf16();
    let edges = parse_expression(r"{e \in {1, 2} \X {1, 2} : e[1] < e[2]}").expect("edges");
    let base = Environment::default().with_standard(StandardModule::Integers);
    let edges = Evaluator::new(native)
        .evaluate(&edges, Context::new(&base, &ValueFrame::new()))
        .expect("value");
    let product = diodor_values::Origin::from(diodor_values::Members::Tuples);
    let edges = edges.with_origin(product.filtered());
    let env = base.with_variables(["x"]);
    let scope = Scope::default().extend_one("Edges", Binding::Value(edges));
    let frame = make_frame(&env, &[("x", Value::int(1))]);
    let slots = frame.compact_slots().expect("slots");
    for (test, expected) in [
        (r"<<x, 2>> \in Edges", Some(true)),
        (r"<<2, x>> \in Edges", Some(false)),
        (r"x \in Edges", None),
    ] {
        let expression = parse_expression(test).expect("test");
        let program = compile_predicate(&expression, &env, &scope, native, false).expect("program");
        assert_eq!(eval_bool(&program, slots, None, native), expected, "{test}");
    }
    // As part of another value it is a plain set.
    let kept = parse_expression("<<Edges>>").expect("tuple");
    let program = compile_expr(&kept, &env, &scope, native, false).expect("program");
    let value = eval_value(&program, slots, None, native).expect("value");
    assert!(!value.as_tuple().expect("tuple")[0].origin().converts());
}
