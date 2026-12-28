//! Regression tests for `FuzzTLA` (`tlaplus/model-checker-hardening`) edge cases
//! and soundness regression cases against TLC 1.7.4 semantics.

#![cfg(test)]

use std::fs;

fn run_spec(module_name: &str, tla: &str, cfg: &str, extra_args: &[&str]) -> (u8, String) {
    let dir = tempfile::tempdir().expect("tempdir");
    let tla_path = dir.path().join(format!("{module_name}.tla"));
    let cfg_path = dir.path().join(format!("{module_name}.cfg"));
    fs::write(&tla_path, tla).expect("write tla");
    fs::write(&cfg_path, cfg).expect("write cfg");
    let mut args = vec!["check", "-config", cfg_path.to_str().expect("utf8")];
    args.extend_from_slice(extra_args);
    args.push(tla_path.to_str().expect("utf8"));
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = diodor::run(args, &mut stdout, &mut stderr);
    let mut combined = String::from_utf8(stdout).expect("utf8 stdout");
    combined.push_str(&String::from_utf8(stderr).expect("utf8 stderr"));
    (code, combined)
}

#[test]
fn const_not_in_slot_fast_path_matches_serial_on_mixed_sets() {
    // Verifies that the ConstNotInSlot fast path (which falls back on
    // incomparable set members) agrees with serial evaluation across worker counts.
    let tla = r#"---- MODULE MixedSetNotIn ----
VARIABLES n, s
Init == n = 0 /\ s = {}
Next == n' = n /\ s' = {<<n>>}
Inv == "bb" \notin s
===="#;
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let (code1, out1) = run_spec("MixedSetNotIn", tla, cfg, &["-workers", "1"]);
    let (code4, out4) = run_spec("MixedSetNotIn", tla, cfg, &["-workers", "4"]);
    assert_eq!(code1, code4, "1w vs 4w mismatch:\n1w: {out1}\n4w: {out4}");

    // Typed model values must still raise TLC's membership errors (not be
    // falsely proved safe by ConstNotInSlot).
    for (name, next_set) in [
        ("TypedVsInt", "{1}"),
        ("TypedVsOtherType", "{b_beta}"),
        ("TypedVsInterval", "1..2"),
    ] {
        let typed_tla = format!(
            "---- MODULE {name} ----\nEXTENDS Integers\nCONSTANTS a_alpha, b_beta\nVARIABLE s\nInit == s = {{}}\nNext == s' = {next_set}\nInv == a_alpha \\notin s\n===="
        );
        let typed_cfg = "CONSTANTS\n  a_alpha = a_alpha\n  b_beta = b_beta\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
        for workers in ["1", "4"] {
            let (code, out) = run_spec(name, &typed_tla, typed_cfg, &["-workers", workers]);
            assert_ne!(
                code, 0,
                "{name} (workers={workers}): typed model membership must fail like TLC: {out}"
            );
        }
    }
}

#[test]
fn fuzztla_edge_cases_match_tlc_verdicts() {
    // 1. Empty function set [{} -> S] has cardinality 1 (the empty function <<>>).
    let (code, out) = run_spec(
        "EmptyFnSet",
        r"---- MODULE EmptyFnSet ----
EXTENDS FiniteSets
VARIABLE x
Init == x \in [{} -> {1, 2}]
Next == UNCHANGED x
Inv == Cardinality([{} -> {1, 2}]) = 1 /\ x = <<>>
====",
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        &["-workers", "2"],
    );
    assert_eq!(code, 0, "EmptyFnSet failed: {out}");
    assert!(
        out.contains("1 distinct states found"),
        "EmptyFnSet distinct mismatch: {out}"
    );

    // 2. Vacuous initial predicate (0 initial states) succeeds with 0 states.
    let (code, out) = run_spec(
        "VacuousInit",
        r"---- MODULE VacuousInit ----
VARIABLE x
Init == x \in {}
Next == UNCHANGED x
====",
        "INIT Init\nNEXT Next\n",
        &["-workers", "2"],
    );
    assert_eq!(code, 0, "VacuousInit failed: {out}");
    assert!(
        out.contains("0 distinct states found"),
        "VacuousInit distinct mismatch: {out}"
    );

    // 3. Head/Tail of empty sequence must report an evaluation error (not panic or succeed).
    for (name, expr) in [
        ("HeadEmpty", "Head(<<>>)"),
        ("TailEmpty", "Tail(<<>>)"),
        ("ChooseNone", r"CHOOSE y \in {1, 2} : y > 5"),
        ("CaseNoArm", "CASE FALSE -> 1"),
    ] {
        let tla = format!(
            "---- MODULE {name} ----\nEXTENDS Sequences, Integers\nVARIABLE x\nInit == x = 0\nNext == x' = {expr}\n===="
        );
        let (code, out) = run_spec(name, &tla, "INIT Init\nNEXT Next\n", &["-workers", "2"]);
        assert_ne!(
            code, 0,
            "{name}: expected evaluation failure, got exit 0: {out}"
        );
    }
}

#[test]
fn sequence_heavy_spec_runs_parallel_and_matches_serial() {
    // Verifies that specs using Head/Tail/Append/SubSeq on sequences run in
    // parallel without hitting UnorderedRuntimeString and match serial counts.
    let tla = r"---- MODULE SeqParallel ----
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = <<>>
Next ==
  \/ (Len(q) < 4 /\ \E v \in {1, 2} : q' = Append(q, v))
  \/ (Len(q) > 0 /\ q' = Tail(q))
  \/ (Len(q) >= 2 /\ q' = SubSeq(q, 1, Len(q) - 1))
Inv == Len(q) <= 4
====";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let (code1, out1) = run_spec("SeqParallel", tla, cfg, &["-workers", "1"]);
    let (code4, out4) = run_spec("SeqParallel", tla, cfg, &["-workers", "4"]);
    assert_eq!(code1, 0, "serial failed: {out1}");
    assert_eq!(code4, 0, "parallel failed: {out4}");
    assert!(
        !out4.contains("Using 1 worker for native startup effects"),
        "sequence-only spec should not downgrade to 1 worker: {out4}"
    );
    let line1 = out1.lines().find(|l| l.contains("distinct states found"));
    let line4 = out4.lines().find(|l| l.contains("distinct states found"));
    assert_eq!(line1, line4, "serial vs parallel count mismatch");
}

#[test]
fn packed_row_coordinator_tla_spec_verifies_itself_on_diodor() {
    // Dogfooding: diodor verifies its own PackedRowCoordinator.tla concurrency
    // protocol (matching TLC 1.7.4's exact 1988 generated / 711 distinct states).
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../verification/search/PackedRowCoordinator.tla");
    let cfg = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../verification/search/PackedRowCoordinator.cfg");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = diodor::run(
        [
            "check",
            "-workers",
            "4",
            "-config",
            cfg.to_str().expect("utf8"),
            root.to_str().expect("utf8"),
        ],
        &mut stdout,
        &mut stderr,
    );
    let out = String::from_utf8(stdout).expect("utf8");
    assert_eq!(code, 0, "PackedRowCoordinator.tla failed: {out}");
    assert!(
        out.contains("1988 states generated, 711 distinct states found, 0 states left on queue."),
        "PackedRowCoordinator.tla count mismatch vs TLC 1.7.4: {out}"
    );
}

#[test]
fn multi_constituent_property_box_state_reports_tlc_location() {
    let spec = "\
---- MODULE PropLoc ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1
P == [][x' >= x]_x /\\ [](x = 0)
====
";
    let (code, out) = run_spec("PropLoc", spec, "INIT Init\nNEXT Next\nPROPERTIES P\n", &[]);
    assert_eq!(code, 12, "expected invariant violation exit 12: {out}");
    assert!(
        out.contains("Error: Invariant line 6, col ")
            && out.contains("of module PropLoc is violated."),
        "expected TLC location format for multi-constituent []P property, got: {out}"
    );
}

#[test]
fn deep_left_spine_operator_chain_is_rejected_without_stack_overflow() {
    let mut chain = String::from("0");
    for _ in 0..400 {
        chain.push_str(" + 1");
    }
    let spec = format!(
        "---- MODULE DeepSpine ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = {chain}\nNext == x' = x\n====\n"
    );
    let (code, out) = run_spec("DeepSpine", &spec, "INIT Init\nNEXT Next\n", &[]);
    assert_ne!(code, 0, "expected parser rejection: {out}");
    assert!(
        out.contains("256") || out.contains("depth"),
        "expected depth diagnostic, got out={out}"
    );
}

#[test]
fn exponential_string_concat_hits_work_limit_instead_of_oom() {
    let spec = "\
---- MODULE StrBomb ----
EXTENDS Sequences
VARIABLE x
Init ==
  LET s0 == \"aaaa\"
      s1 == s0 \\o s0
      s2 == s1 \\o s1
      s3 == s2 \\o s2
      s4 == s3 \\o s3
      s5 == s4 \\o s4
      s6 == s5 \\o s5
      s7 == s6 \\o s6
      s8 == s7 \\o s7
      s9 == s8 \\o s8
      s10 == s9 \\o s9
      s11 == s10 \\o s10
      s12 == s11 \\o s11
      s13 == s12 \\o s12
      s14 == s13 \\o s13
      s15 == s14 \\o s14
      s16 == s15 \\o s15
      s17 == s16 \\o s16
      s18 == s17 \\o s17
      s19 == s18 \\o s18
      s20 == s19 \\o s19
  IN x = s20
Next == x' = x
====
";
    let (code, out) = run_spec("StrBomb", spec, "INIT Init\nNEXT Next\n", &[]);
    assert_eq!(
        code, 4,
        "expected exit 4 (work limit) on string bomb, got code={code} out={out}"
    );
}

#[test]
fn module_instance_and_qualified_operators_match_tlc() {
    let dir = tempfile::tempdir().expect("tempdir");
    let helper = "\
---- MODULE CounterMod ----
EXTENDS Naturals
CONSTANT Limit
VARIABLE c
CInit == c = 0
CStep == c < Limit /\\ c' = c + 1
CSafe == c <= Limit
====
";
    let root = "\
---- MODULE RootInst ----
EXTENDS Naturals, Sequences
VARIABLE x
M == INSTANCE CounterMod WITH Limit <- 2, c <- x
P(n) == INSTANCE CounterMod WITH Limit <- n, c <- x
Init == M!CInit
Next == M!CStep \\/ (x = 2 /\\ UNCHANGED x)
Inv ==
  /\\ M!CSafe
  /\\ P(3)!CSafe
  /\\ (LET L == INSTANCE CounterMod WITH Limit <- 4, c <- x IN L!CSafe)
  /\\ Sequences!Len(<<x>>) = 1
====
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let helper_path = dir.path().join("CounterMod.tla");
    let root_path = dir.path().join("RootInst.tla");
    let cfg_path = dir.path().join("RootInst.cfg");
    fs::write(&helper_path, helper).expect("write helper");
    fs::write(&root_path, root).expect("write root");
    fs::write(&cfg_path, cfg).expect("write cfg");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = diodor::run(
        [
            "check",
            "-config",
            cfg_path.to_str().expect("utf8"),
            root_path.to_str().expect("utf8"),
        ],
        &mut stdout,
        &mut stderr,
    );
    let out = String::from_utf8(stdout).expect("utf8");
    let err = String::from_utf8(stderr).expect("utf8");
    assert_eq!(code, 0, "RootInst failed: out={out} err={err}");
    assert!(
        out.contains("3 distinct states found"),
        "expected 3 distinct states, got: {out}"
    );
}

#[test]
fn postcondition_and_tlc_get_stats_match_tlc_v180() {
    let tla = "\
---- MODULE PostCondSpec ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE 2
PostOk ==
  /\\ TLCGet(\"distinct\") = 3
  /\\ TLCGet(\"generated\") = 4
  /\\ TLCGet(\"level\") = 3
  /\\ TLCGet(\"stats\").distinct = 3
PostFail == TLCGet(\"distinct\") = 99
====
";
    let (code_ok, out_ok) = run_spec(
        "PostCondSpec",
        tla,
        "INIT Init\nNEXT Next\nPOSTCONDITION PostOk\n",
        &[],
    );
    assert_eq!(code_ok, 0, "PostOk failed: {out_ok}");

    let (code_fail, out_fail) = run_spec(
        "PostCondSpec",
        tla,
        "INIT Init\nNEXT Next\nPOSTCONDITION PostFail\n",
        &[],
    );
    assert_eq!(code_fail, 10, "expected exit 10 for PostFail: {out_fail}");
    assert!(
        out_fail.contains("Error: Postcondition PostFail is false."),
        "expected TLC postcondition message, got: {out_fail}"
    );
}

#[test]
fn alias_formats_error_trace_fields_like_tlc_v180() {
    let tla = "\
---- MODULE AliasSpec ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Inv == x < 2
TraceAlias == [x |-> x, doubled |-> x + x]
====
";
    let (code, out) = run_spec(
        "AliasSpec",
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nALIAS TraceAlias\n",
        &[],
    );
    assert_eq!(code, 12, "expected invariant violation exit 12: {out}");
    assert!(
        out.contains("doubled = 4") && out.contains("x = 2"),
        "expected ALIAS fields in error trace, got: {out}"
    );
}

#[test]
fn instance_scoping_shadowed_locals_and_primed_substitutions_match_tlc() {
    let dir = tempfile::tempdir().expect("tempdir");
    let inner = "\
---- MODULE InnerScope ----
EXTENDS Naturals
CONSTANT Limit
VARIABLE a, b
InnerVal == 42
Init == a = 0 /\\ b = 10
Step == a < Limit /\\ a' = a + 1 /\\ b' = b
PrimedSum == (a + b)' = a + b + 1
ShadowedQuant == \\E x \\in {0, 1, 2} : a = x
ShadowedParam(a) == a + 100
SameParamName(k) == k + Limit
====
";
    let outer = "\
---- MODULE OuterScope ----
EXTENDS Naturals
VARIABLE x, y
M == INSTANCE InnerScope WITH Limit <- 2, a <- x, b <- y
P(k) == INSTANCE InnerScope WITH Limit <- k, a <- x, b <- y
OuterLocalIsolation(InnerVal) ==
  LET L == INSTANCE InnerScope WITH Limit <- 5, a <- x, b <- y
  IN L!InnerVal = 42 /\\ InnerVal = 99
Init == M!Init
Next == (M!Step /\\ M!PrimedSum) \\/ (x = 2 /\\ UNCHANGED <<x, y>>)
Inv ==
  /\\ M!ShadowedQuant
  /\\ M!ShadowedParam(7) = 107
  /\\ P(3)!SameParamName(4) = 7
  /\\ OuterLocalIsolation(99)
====
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    let inner_path = dir.path().join("InnerScope.tla");
    let outer_path = dir.path().join("OuterScope.tla");
    let cfg_path = dir.path().join("OuterScope.cfg");
    fs::write(&inner_path, inner).expect("write inner");
    fs::write(&outer_path, outer).expect("write outer");
    fs::write(&cfg_path, cfg).expect("write cfg");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let code = diodor::run(
        [
            "check",
            "-config",
            cfg_path.to_str().expect("utf8"),
            outer_path.to_str().expect("utf8"),
        ],
        &mut stdout,
        &mut stderr,
    );
    let out = String::from_utf8(stdout).expect("utf8");
    let err = String::from_utf8(stderr).expect("utf8");
    assert_eq!(code, 0, "OuterScope failed: out={out} err={err}");
    assert!(
        out.contains("3 distinct states found"),
        "expected 3 distinct states, got: {out}"
    );
}

#[test]
fn symmetry_over_mixed_types_fails_like_tlc() {
    // TLC compares the symmetric images of each state, and stops with an
    // evaluation error (75) when that compares values of different types. An
    // untyped model value compares with everything.
    for (update, expected) in [
        ("IF f[p] = 0 THEN 1 ELSE \"a\"", 75),
        ("<<p>>", 75),
        ("IF f[p] = 0 THEN [k |-> p] ELSE <<p>>", 75),
        ("NULL", 0),
        ("IF f[p] = 0 THEN 1 ELSE NULL", 0),
    ] {
        let tla = format!(
            "---- MODULE MixedSymmetry ----\nEXTENDS Integers, TLC\nCONSTANTS P, NULL\nVARIABLE f\nSym == Permutations(P)\nInit == f = [p \\in P |-> 0]\nNext == \\E p \\in P : f' = [f EXCEPT ![p] = {update}]\n===="
        );
        for names in ["p1, p2", "p1, p2, p3", "p1, p2, p3, p4"] {
            let cfg = format!(
                "CONSTANTS\nP = {{{names}}}\nNULL = NULL\nINIT Init\nNEXT Next\nSYMMETRY Sym\n"
            );
            for args in [
                &["-workers", "1"][..],
                &["-workers", "4"],
                &["-workers", "1", "--fingerprint"],
            ] {
                let (code, out) = run_spec("MixedSymmetry", &tla, &cfg, args);
                assert_eq!(code, expected, "{update} over {names} with {args:?}: {out}");
            }
        }
    }
}

#[test]
fn symmetry_compares_variables_in_declaration_order() {
    // TLC compares the images variable by variable and stops at the first
    // difference, so the untroubled variable shields the mixed one only when it
    // comes first.
    for (fun, node, expected) in [("F", "G", 75), ("g", "f", 0)] {
        let tla = format!(
            "---- MODULE CompareOrder ----\nEXTENDS Integers, TLC\nCONSTANT P\nVARIABLES {first}, {second}\nSym == Permutations(P)\nInit == {node} \\in P /\\ {fun} = [p \\in P |-> IF p = {node} THEN 0 ELSE \"x\"]\nNext == UNCHANGED <<{fun}, {node}>>\n====",
            first = fun.min(node),
            second = fun.max(node),
        );
        let cfg = "CONSTANT P = {a, b}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n";
        for workers in ["1", "4"] {
            let (code, out) = run_spec("CompareOrder", &tla, cfg, &["-workers", workers]);
            assert_eq!(code, expected, "{fun}, {node}: {out}");
        }
    }
}

#[test]
fn symmetry_rejects_model_values_of_different_types() {
    let tla = "---- MODULE TypedModels ----\nEXTENDS TLC\nCONSTANTS P, A_one, B_two\nVARIABLE f\nSym == Permutations(P)\nInit == f = [p \\in P |-> A_one]\nNext == \\E p \\in P : f' = [f EXCEPT ![p] = B_two]\n====";
    let cfg =
        "CONSTANTS\nP = {p, q}\nA_one = A_one\nB_two = B_two\nINIT Init\nNEXT Next\nSYMMETRY Sym\n";
    for workers in ["1", "4"] {
        let (code, out) = run_spec("TypedModels", tla, cfg, &["-workers", workers]);
        assert_eq!(code, 75, "{out}");
    }
}

#[test]
fn comparing_an_unsortable_set_is_an_error() {
    // TLC sorts both sets before it compares them.
    for other in ["{2, 3}", "{}"] {
        let tla = format!(
            "---- MODULE Unsortable ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\nInv == {{x, \"a\"}} # {other}\n===="
        );
        let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
        let (code, out) = run_spec("Unsortable", &tla, cfg, &["-workers", "1"]);
        assert_eq!(code, 75, "{other}: {out}");
    }
}

#[test]
fn unused_definition_comparing_typed_model_values_is_ignored() {
    let tla = "---- MODULE StartupTyped ----\nEXTENDS TLC\nCONSTANTS A, B\nVARIABLE x\nUnused == IF {A, B} = {A} THEN PrintT(0) ELSE TRUE\nInit == x = 0\nNext == UNCHANGED x\n====";
    let cfg = "CONSTANTS A = A_one B = B_two\nINIT Init\nNEXT Next\n";
    let (code, out) = run_spec("StartupTyped", tla, cfg, &["-workers", "1"]);
    assert_eq!(code, 0, "{out}");
}
