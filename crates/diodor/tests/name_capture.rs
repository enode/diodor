//! Names that meet in one scope after inlining or `INSTANCE` substitution must
//! keep their own bindings. Expected counts come from TLC v1.8.0.

#![cfg(test)]

use std::fs;
use std::num::NonZeroUsize;

use diodor::{CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile};
use tempfile::TempDir;

const CFG: &str = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

fn run(tla: &str, check: &str, profile: ExecutionProfile, workers: usize) -> (u8, String) {
    let dir = TempDir::new().expect("tempdir");
    fs::write(dir.path().join("Spec.tla"), tla).expect("write tla");
    fs::write(dir.path().join("Spec.cfg"), format!("{CFG}{check}\n")).expect("write cfg");
    let mut options = CheckOptions::new();
    options.workers = NonZeroUsize::new(workers).map(Workers::Count);
    let request = CheckRequest {
        root: dir.path().join("Spec.tla"),
        config: Some(dir.path().join("Spec.cfg")),
        options,
    };
    let mut out = Vec::new();
    let code = check_with_profile(&request, dir.path(), profile, &mut out).expect("check");
    (code, String::from_utf8_lossy(&out).into_owned())
}

fn assert_counts(label: &str, tla: &str, generated: usize, distinct: usize) {
    assert_result(label, tla, "", 0, (generated, distinct));
}

fn assert_result(
    label: &str,
    tla: &str,
    check: &str,
    expected_code: u8,
    (generated, distinct): (usize, usize),
) {
    let expected = format!("{generated} states generated, {distinct} distinct states found");
    for (profile, workers) in [
        (ExecutionProfile::Reference, 1),
        (ExecutionProfile::Optimized, 1),
        (ExecutionProfile::Optimized, 4),
    ] {
        let (code, out) = run(tla, check, profile, workers);
        assert_eq!(code, expected_code, "{label} ({workers} workers)\n{out}");
        assert!(
            // Counts at a violation depend on how far parallel workers got.
            code != 0 || out.contains(&expected),
            "{label} ({workers} workers): expected {expected}\n{out}"
        );
    }
}

/// `Inner` binds `i`, and its variable `u` is instantiated with the root's `i`.
fn instance_spec(inner: &str) -> String {
    format!(
        r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
VARIABLE u
{inner}
====
VARIABLES f, i, h
M == INSTANCE Inner WITH u <- i
Init == f = [k \in {{1, 2}} |-> 0] /\ i = 1 /\ h = 0
Next == M!Accept /\ h = 0 /\ h' = 1 /\ UNCHANGED <<f, i>>
===="
    )
}

#[test]
fn instance_binders_do_not_hide_substituted_variables() {
    for (inner, enabled) in [
        (r"Accept == \E i \in {1, 2} : i # u", true),
        (r"Accept == \E i \in {1, 2}, j \in {u} : i # j", true),
        (r"Accept == \A i \in {1, 2} : i = u", false),
        (r"Accept == LET i == 2 IN i = u", false),
        ("P(i) == i = u\nAccept == P(2)", false),
        (r"Accept == [i \in {1, 2} |-> u][2] = 2", false),
        (r"Accept == {i \in 1..3 : i = u} = {1}", true),
        (r"Accept == {i + u : i \in 1..2} = {2, 3}", true),
        (r"Accept == (CHOOSE i \in 1..3 : i > u) = 2", true),
        (
            r"Accept == \A <<i, k>> \in {<<5, 6>>} : i = 5 /\ u = 1",
            true,
        ),
        (
            "RECURSIVE Q(_)\nQ(i) == IF i = 2 THEN i # u ELSE Q(i + 1)\nAccept == Q(1)",
            true,
        ),
        (
            "F[i \\in 1..3] == IF i = 3 THEN u ELSE F[i + 1]\nAccept == F[1] = 1",
            true,
        ),
        (
            r"Accept == LET i[j \in 1..2] == IF j = 1 THEN u ELSE i[j - 1] IN i[2] = 1",
            true,
        ),
        (
            r"Accept == LET RECURSIVE i(_) i(j) == IF j = 1 THEN u ELSE i(j - 1) IN i(2) = 1",
            true,
        ),
    ] {
        let states = if enabled { 2 } else { 1 };
        assert_counts(inner, &instance_spec(inner), states, states);
    }
}

#[test]
fn local_instance_binders_do_not_hide_outer_binders() {
    let tla = r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
Accept == \E i \in {1, 2} : i # u
Above(i) == i > u
====
VARIABLE h
Init == h = 0
Next ==
  /\ \E i \in {1} : LET M == INSTANCE Inner WITH u <- i IN M!Accept /\ M!Above(2)
  /\ h = 0
  /\ h' = 1
====";
    assert_counts("local instance", tla, 2, 2);
}

#[test]
fn inlined_calls_keep_state_reads_and_binders_apart() {
    let relay = r"---- MODULE Spec ----
---- MODULE Inner ----
VARIABLES g, u
Read(k) == g[k] = u
Relay(x) == Read(x)
====
VARIABLES f, x, h
M == INSTANCE Inner WITH g <- f, u <- x
Init == f = [i \in {1, 2} |-> 2] /\ x = 1 /\ h = 0
Next == M!Relay(f[1]) /\ h' = 1 /\ UNCHANGED <<f, x>>
====";
    assert_counts("relayed parameter", relay, 1, 1);

    let nested_domain = r"---- MODULE Spec ----
VARIABLE m
D == {1, 2}
Init == m = [i \in D |-> [j \in D |-> 0]]
Reset == m' = [i \in D |-> [j \in (IF i = 1 THEN D ELSE {1}) |-> 0]]
Step(i) == i = 1 /\ Reset
Next == Step(1) /\ 2 \in DOMAIN m[2]
====";
    assert_counts("nested domain", nested_domain, 2, 2);

    let row_at = r"---- MODULE Spec ----
VARIABLE m
D == {1, 2}
Init == m = [i \in D |-> [j \in D |-> 0]]
Row(v) == [j \in D |-> v]
Next == m' = [m EXCEPT ![1] = Row(CASE TRUE -> @[1] [] OTHER -> 0)]
====";
    assert_counts("@ in a row argument", row_at, 2, 1);
}

#[test]
fn recursive_function_used_twice_in_one_state() {
    let tla = r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, h
F[i \in 1..9] == IF i = 9 THEN x ELSE F[i + 1]
Init == x = 1 /\ h = 0
Next == F[1] = 1 /\ F[2] = 1 /\ h = 0 /\ h' = 1 /\ UNCHANGED x
====";
    assert_counts("recursive function", tla, 2, 2);
}

/// Specs that once gave a wrong verdict, wrong states or a false error.
#[test]
fn reused_names_match_tlc() {
    for (label, tla, check, code, generated, distinct) in [
        (
            "property_arguments_swap_names",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
Second(b, a) == a
Relay(a, b) == Second(b, a)
====
VARIABLES a, b
M == INSTANCE Inner
Init == a = TRUE /\ b = FALSE
Next == a' = FALSE /\ UNCHANGED b
P == [][M!Relay(a, b) => a' = a]_a
====",
            "PROPERTY P",
            13,
            2,
            2,
        ),
        (
            "primed_function_after_backtracking",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
F[i \in {1, 2}] == IF i = 1 THEN x ELSE F[1]
Init == x = 0
Next == x' \in {0, 1} /\ (F[2])' = x'
Safe == x = 0
====",
            "INVARIANT Safe",
            12,
            3,
            2,
        ),
        (
            "function_after_backtracking_in_init",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
F[i \in {1, 2}] == IF i = 1 THEN x ELSE F[1]
Init == x \in {0, 1, 2} /\ F[2] = x
Next == UNCHANGED x
====",
            "",
            0,
            6,
            3,
        ),
        (
            "sets_after_backtracking",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
G(k) == {i \in 0..3 : i < x + k}
A == {i \in 0..3 : i < x}
Init == \E y \in 0..2 : x = y /\ A = 0..(x - 1) /\ G(1) = 0..x
Next == x' \in 0..2 /\ A' = 0..(x' - 1) /\ (G(1))' = 0..x'
====",
            "",
            0,
            12,
            3,
        ),
        (
            "instance_parameter_key",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
OK == \E __inst_p0 \in {2} : u = __inst_p0
====
VARIABLE x
M(p) == INSTANCE Inner WITH u <- p
Init == x = 0
Next == M(1)!OK /\ x' = 1
====",
            "",
            0,
            1,
            1,
        ),
        (
            "local_instance_operator_key",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
Id(z) == z
====
VARIABLE __inst_op
Init == __inst_op = 0
Next == LET M == INSTANCE Inner
        IN __inst_op' = M!Id(__inst_op)
====",
            "",
            0,
            2,
            1,
        ),
        (
            "substituted_operator_as_argument",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT C(_)
Apply(F(_)) == F(0)
OK == Apply(C)
====
VARIABLE x
C(n) == TRUE
Reject(n) == FALSE
M == INSTANCE Inner WITH C <- Reject
Init == x = 0
Next == M!OK /\ x' = 1
====",
            "",
            0,
            1,
            1,
        ),
        (
            "instance_parameter_before_operator",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
Apply(F(_)) == F(u)
====
VARIABLE x
M(k) == INSTANCE Inner WITH u <- k
Init == x = 0
Next == M(1)!Apply(LAMBDA t: t = 1) /\ x' = 1
====",
            "",
            0,
            3,
            2,
        ),
        (
            "local_instance_function",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
F[i \in {1, 2}] == u
====
VARIABLE x
Init == x = 0
Next == (LET L == INSTANCE Inner WITH u <- <<0>>
         IN 2 \in DOMAIN (L!F)) /\ x' = 1
====",
            "",
            0,
            3,
            2,
        ),
        (
            "local_instance_qualifier",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Leaf ----
EXTENDS Naturals
CONSTANT c
OK == c
====
---- MODULE Inner ----
EXTENDS Naturals
L == INSTANCE Leaf WITH c <- FALSE
Guard == L!OK
====
VARIABLE x
Init == x = 0
Next == (LET L == INSTANCE Leaf WITH c <- TRUE
             M == INSTANCE Inner
         IN M!Guard) /\ x' = 1
====",
            "",
            0,
            1,
            1,
        ),
        (
            "at_in_a_record_set",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLE f
Init == f = [i \in {1, 2} |-> TRUE]
Next == f' = [f EXCEPT ![1] =
                  [a |-> TRUE] \in [a : {@}]]
====",
            "",
            0,
            2,
            1,
        ),
        (
            "many_nested_reused_names",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
K == \A a, b, c, d, e, f \in {1} : TRUE
====
VARIABLE x
Init == x = 0
Next ==
  /\ \E a, b, c, d, e, f \in {1} :
       LET L == INSTANCE Inner
       IN L!K /\ L!K /\ L!K /\ L!K /\ L!K /\ L!K
  /\ x' = 1
====",
            "",
            0,
            3,
            2,
        ),
        (
            "enabled_keeps_primed_values_apart",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, y
P == x + 0
Init == x = 0 /\ y = 0
Next == \E k \in {1} :
          /\ x' = k
          /\ ENABLED (x' = 5 /\ P' = 5)
          /\ y' = P'
Inv == y # 5
====",
            "INVARIANT Inv",
            0,
            3,
            2,
        ),
        (
            "exhausted_choice_leaves_no_primed_value",
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, y
P == x + 0
Init == x = 0 /\ y = 0
Next == /\ x' \in {1, 2}
        /\ y' = P'
        /\ \E s \in {t \in SUBSET {2} : t = {P'}} : TRUE
Inv == x = y
====",
            "INVARIANT Inv",
            0,
            3,
            2,
        ),
        (
            "local_instance_operator_argument",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
Apply(G(_), a) == G(a)
====
VARIABLE x
Inc(n) == n + 1
Init == x = 0
Next == LET I == INSTANCE Inner IN x' = I!Apply(Inc, 0)
====",
            "",
            0,
            3,
            2,
        ),
        (
            "local_instance_lambda_argument",
            r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
Apply(G(_), a) == G(a)
====
VARIABLE x
Init == x = 0
Next == LET I == INSTANCE Inner IN x' = I!Apply(LAMBDA q : q + 2, 0)
====",
            "",
            0,
            3,
            2,
        ),
    ] {
        assert_result(label, tla, check, code, (generated, distinct));
    }
}

/// Expanding only the referenced member would drop the substitution here.
#[test]
fn local_instance_helper_that_needs_the_substitution_is_rejected() {
    let tla = r"---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
VARIABLE v
Helper == v = 0
Op == Helper
====
VARIABLE w
Init == w = 1
Next == UNCHANGED w
Inv == LET I == INSTANCE Inner WITH v <- w IN I!Op
====";
    let (code, out) = run(tla, "INVARIANT Inv", ExecutionProfile::Optimized, 1);
    assert_eq!(code, 3, "{out}");
    assert!(out.contains("define the instance at module level"), "{out}");
}
