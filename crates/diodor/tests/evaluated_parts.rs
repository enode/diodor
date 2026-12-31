//! Parts of an expression that TLC v1.8.0 evaluates or compares although the
//! result does not depend on them. Every expected exit code comes from TLC.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

/// Exit codes with the typed engine, without it, with checked VM programs, and
/// without VM programs.
fn exits(condition: &str) -> [Option<i32>; 4] {
    let spec = format!(
        "---- MODULE Spec ----\nEXTENDS Integers, Sequences, FiniteSets\nCONSTANTS m, a_1, a_2, b_2\nVARIABLES x, s\nOwn[i \\in 1..2] == IF i = 0 THEN Own[i] ELSE 1 \\div 0\nInit == x = 0 /\\ s = {{}}\nNext == UNCHANGED <<x, s>>\nInv == ({condition}) \\/ TRUE\n====\n"
    );
    run(
        &spec,
        "CONSTANTS m = m a_1 = a_1 a_2 = a_2 b_2 = b_2\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
    )
}

fn run(spec: &str, cfg: &str) -> [Option<i32>; 4] {
    let dir = TempDir::new().expect("tempdir");
    fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
    fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
    [("", ""), ("off", ""), ("off", "check"), ("off", "off")].map(|(typed, vm)| {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(dir.path())
            .env("DIODOR_TYPED", typed)
            .env("DIODOR_VM", vm)
            .arg("Spec.tla")
            .output()
            .expect("run diodor");
        output.status.code()
    })
}

fn assert_exits(cases: &[(&str, i32)]) {
    for (condition, expected) in cases {
        assert_eq!(exits(condition), [Some(*expected); 4], "{condition}");
    }
}

#[test]
fn a_union_compares_its_elements() {
    assert_exits(&[
        (r#"s \subseteq UNION {{x}, {"a"}}"#, 75),
        (r#"IsFiniteSet(UNION {{x}, {"a"}})"#, 75),
        (r#"Cardinality(UNION {t \in {{x}, {"a"}} : TRUE}) = 2"#, 75),
        (r"s \subseteq UNION {{x}, {m}}", 0),
        (r#"s \subseteq UNION {{m, "a"}, {"b", m}}"#, 0),
        (r"s \subseteq UNION {{<<x>>}, {<<1, 2>>}}", 0),
        (r#"{1} \in UNION {{{1}}, {{"a"}}}"#, 75),
        (r#"[a |-> 1] \in UNION {{[a |-> 1]}, {[a |-> "x"]}}"#, 75),
        (r#"[a |-> 1] \in UNION {{[a |-> 1]}, {[b |-> "x"]}}"#, 0),
        (r#"<<1>> \in UNION {{<<1>>}, {<<"a">>}}"#, 75),
        (r#"<<1>> \in UNION {{<<1>>}, {<<"a", 1>>}}"#, 0),
        (r"s \subseteq UNION {{{}}, {{1}}, {{m}}}", 0),
        (r"s \subseteq UNION {{a_1}, {b_2}}", 75),
        (r"s \subseteq UNION {{a_1}, {a_2}, {m}}", 0),
    ]);
}

#[test]
fn a_union_that_is_not_listed_compares_when_it_is_read() {
    assert_exits(&[
        (r#"s \subseteq UNION {1..5000, {"a"}}"#, 0),
        (r#"5 \in UNION {1..5000, {"a"}}"#, 75),
        (r#""a" \in UNION {1..5000, {"a"}}"#, 0),
        (r#"IsFiniteSet(UNION {{i : i \in 1..5000}, {"a"}})"#, 75),
        (r#"{UNION {1..5, {"a"}}} = {}"#, 0),
        (r#"s \subseteq UNION {SUBSET {1}, {{"a"}}}"#, 0),
        (r#"{1} \in UNION {SUBSET {1}, {{"a"}}}"#, 75),
        (r#"Cardinality(UNION {SUBSET {1}, SUBSET {"a"}}) = 3"#, 75),
    ]);
}

#[test]
fn nat_and_int_can_be_joined() {
    assert_exits(&[
        (r"x \in UNION {Nat}", 0),
        (r"x \in UNION {Int, Int}", 0),
        (r"x \in UNION {Nat, Nat, Nat}", 0),
        (r"0 - 1 \in UNION {Int, Nat}", 0),
        (r#""a" \in UNION {STRING, STRING}"#, 0),
        (r"<<2>> \in UNION {Seq({1}), Seq({2, 3})}", 0),
        (r"x \in UNION {Nat, {5}}", 75),
        (r"x \in UNION {Nat, 1..2}", 75),
        (r"x \in UNION {Int, {}}", 75),
        (r"m \in UNION {{m}, Int}", 75),
        ("IsFiniteSet(UNION {Int, {1}})", 75),
        (r"s \subseteq UNION {Nat, {5}}", 0),
        (r"x \in UNION {{m}, 0..3}", 0),
    ]);
}

#[test]
fn a_listed_set_is_tested_before_an_infinite_one() {
    assert_exits(&[
        (r#"x \in Nat \cup {"a"}"#, 75),
        (r#"x \in {"a"} \cup Nat"#, 75),
        (r#""a" \in Nat \cup {"a"}"#, 0),
        (r"x \in Nat \cup {m}", 0),
        (r"m \in Nat \cup {m}", 0),
    ]);
}

#[test]
fn a_function_over_listed_sets_is_evaluated_before_its_domain_is_read() {
    assert_exits(&[
        (r"DOMAIN [i \in 1..3 |-> 1 \div x] = 1..3", 75),
        (r"1 \in DOMAIN [i \in {1, 2} |-> 1 \div x]", 75),
        (
            r"s \subseteq DOMAIN [i \in {j \in 1..2 : j > 0} |-> 1 \div x]",
            75,
        ),
        (
            r"s \subseteq DOMAIN [i \in UNION {{1}, {2}} |-> 1 \div x]",
            75,
        ),
        (
            r"s \subseteq DOMAIN [i \in (1..2) \cap Nat |-> 1 \div x]",
            75,
        ),
        (
            r"s \subseteq DOMAIN [i \in 1..2, j \in {3} |-> 1 \div x]",
            75,
        ),
        (
            r"s \subseteq DOMAIN [i \in 1..2 |-> [j \in {1} |-> 1 \div x]]",
            75,
        ),
        (
            r"LET f[i \in 1..3] == IF i = 1 THEN 1 ELSE 1 \div x IN DOMAIN f = 1..3",
            75,
        ),
        (
            r"LET f[i \in 1..3] == IF i = 1 THEN 1 ELSE 1 \div x IN f[1] = 1",
            0,
        ),
    ]);
}

#[test]
fn a_function_over_another_set_stays_unevaluated() {
    assert_exits(&[
        (r"s \subseteq DOMAIN [t \in SUBSET {1} |-> 1 \div x]", 0),
        (
            r"s \subseteq DOMAIN [t \in {u \in SUBSET {1} : TRUE} |-> 1 \div x]",
            0,
        ),
        (
            r"s \subseteq DOMAIN [i \in UNION {1..1, 2..2} |-> 1 \div x]",
            0,
        ),
        (
            r"s \subseteq DOMAIN [i \in 1..2, t \in SUBSET {1} |-> 1 \div x]",
            0,
        ),
        (r"s \subseteq DOMAIN [t \in {1} \X {1} |-> 1 \div x]", 0),
        (r"s \subseteq DOMAIN [t \in [a : {1}] |-> 1 \div x]", 0),
        (
            r"s \subseteq DOMAIN [i \in 1..2 |-> [t \in SUBSET {1} |-> 1 \div x]]",
            0,
        ),
        (r"s \subseteq DOMAIN [t \in SUBSET (1..25) |-> 0]", 0),
        (
            r"<<1, 1>> \in DOMAIN [t \in (1..50000) \X (1..50000) |-> 0]",
            0,
        ),
        (
            r"LET f[i \in 1..3] == IF i = 1 THEN 1 ELSE f[1] + 1 \div x IN DOMAIN f = 1..3",
            0,
        ),
        (r"s \subseteq DOMAIN Own", 0),
    ]);
}

#[test]
fn set_operators_test_what_tlc_lists() {
    assert_exits(&[
        (r"<<1>> \in ([{1} -> {1}] \cap [a : {1}])", 75),
        (r"<<2>> \in ([{1} -> {1}] \cap [a : {1}])", 0),
        (r"<<1>> \in ([a : {1}] \cup [{1} -> {1}])", 75),
        (r"s \subseteq ((SUBSET {x}) \cap STRING)", 0),
        (r#"s \subseteq ((SUBSET {x}) \ {"a"})"#, 0),
        (r#"s \subseteq ({x} \ {"a"})"#, 75),
        (r"x \in SUBSET {1}", 75),
        (r"{} \in ((SUBSET {x}) \ {{}})", 0),
    ]);
}

#[test]
fn choose_takes_a_smaller_set_first() {
    assert_exits(&[
        (
            r"(IF Cardinality(CHOOSE t \in {u \in SUBSET {1, 2, 3} : x = 0} : t = {1, 2} \/ t = {3}) = 1 THEN 1 ELSE 1 \div 0) = 1",
            0,
        ),
        // The filter reads no variable, so the set is listed once.
        (
            r"(IF Cardinality(CHOOSE t \in {u \in SUBSET {1, 2, 3} : u = {1, 2} \/ u = {3}} : TRUE) = 1 THEN 1 ELSE 1 \div 0) = 1",
            0,
        ),
        (
            r"(IF Cardinality(CHOOSE t \in {u \in SUBSET {1, 2, 3} : u = {1, 2} \/ u = {3}} : x = x) = 1 THEN 1 ELSE 1 \div 0) = 1",
            0,
        ),
    ]);
}

/// Each definition reads the one before it twice, 2^40 times in all.
#[test]
fn definitions_that_share_earlier_ones_are_analyzed_once() {
    use std::fmt::Write as _;

    let mut condition = "LET s0 == {x}".to_owned();
    for level in 1..=40 {
        let before = level - 1;
        write!(
            condition,
            "\n    s{level} == IF x = 0 THEN s{before} ELSE s{before}"
        )
        .expect("write definition");
    }
    condition.push_str("\n    IN s40 = {0}");
    assert_eq!(exits(&condition), [Some(0); 4]);
}

#[test]
fn a_domain_evaluates_the_functions_inside_a_value() {
    assert_exits(&[
        (r#"DOMAIN [a |-> [i \in {1} |-> 1 \div x]] = {"a"}"#, 75),
        (r"DOMAIN <<[i \in {1} |-> 1 \div x]>> = {1}", 75),
        (
            r"DOMAIN [[i \in {1, 2} |-> 1 \div (x + i - 2)] EXCEPT ![1] = 5] = {1, 2}",
            75,
        ),
        (
            r#"DOMAIN [a |-> [i \in SUBSET {1} |-> 1 \div x]] = {"a"}"#,
            0,
        ),
        (r#"DOMAIN [a |-> [i \in {1} |-> x]] = {"a"}"#, 0),
    ]);
}

/// A function over more elements than the work limit allows is evaluated once
/// if its body does not depend on them. TLC evaluates it for each of them.
#[test]
fn a_domain_of_many_elements() {
    let test = |body: &str| format!(r"1 \in DOMAIN [i \in 1..20000000 |-> {body}]");
    for (body, expected) in [
        (r"1 \div x", 75),
        (r"1 \div (x + 1)", 0),
        ("i", 0),
        ("<<i, i>>", 0),
        // TLC passes after 20 million steps.
        ("i + 1", 4),
    ] {
        assert_eq!(exits(&test(body)), [Some(expected); 4], "{body}");
    }
}

/// Each element is still taken apart.
#[test]
fn a_domain_of_many_elements_fits_its_pattern() {
    assert_exits(&[
        (r"DOMAIN [<<a, b>> \in 1..70000 |-> a] # {}", 75),
        (r"DOMAIN [<<a, b>> \in 1..70000 |-> 0] # {}", 75),
        (
            r"DOMAIN [<<a, b>> \in ({<<i, j>> : i, j \in 1..256} \cup {<<1>>}) |-> 0] # {}",
            75,
        ),
        (
            r"DOMAIN [<<a, b>> \in {<<i, j>> : i, j \in 1..257} |-> a] # {}",
            0,
        ),
    ]);
}

/// TLC compares the sizes of sets that it sorts, as 32-bit integers.
#[test]
fn a_size_that_overflows_stops() {
    assert_exits(&[
        (r"{} \in UNION {{x}, SUBSET (1..31)}", 75),
        (r"IsFiniteSet(UNION {{x}, SUBSET (1..31)})", 75),
        (r"{} \in UNION {{{x}}, SUBSET (1..40)}", 75),
        (r"\E t \in UNION {{{x}}, SUBSET (1..31)} : TRUE", 75),
        (r"Cardinality(SUBSET (1..31)) > 0", 75),
        (r"Cardinality(SUBSET (1..30)) > 0", 0),
        (r"1 \notin UNION {{x}, [1..100 -> 0..1]}", 75),
        (
            r"<<1, 1, 1>> \in UNION {{<<x>>}, (1..2000) \X (1..2000) \X (1..2000)}",
            75,
        ),
        (
            r"[a |-> 1, b |-> 1] \in UNION {{[a |-> x]}, [a : 1..70000, b : 1..70000]}",
            75,
        ),
    ]);
}

/// Work that TLC does not do is not charged to the evaluation.
#[test]
fn a_set_that_is_not_needed_can_be_made_many_times() {
    let large = r"{p \in (1..1000) \X (1..1000) : TRUE}";
    let test = format!(r"\A i \in 1..200 : <<1, 1>> \in ({{<<1, 1>>}} \cup {large})");
    assert_exits(&[(&test, 0)]);
}

/// TLC tests the first set, which has the item, and does not list the other.
#[test]
fn a_set_that_is_not_needed_takes_little_work() {
    assert_exits(&[
        (r"x \in UNION ({0..1000000000})", 0),
        (r"x \in UNION {0..1000000000, 5..6}", 0),
        (r"s \in ({{}} \cup {t \in SUBSET (1..25) : TRUE})", 0),
        (r"s \in ({{}} \cup {t \in SUBSET {1} : 1 \div 0 = 1})", 0),
    ]);
}

/// A function between two tuples does not hide that they cannot be compared.
#[test]
fn a_function_between_tuples_hides_nothing() {
    let sets = [
        (r#"{<<1, "a">>}, {[i \in {1} |-> 0]}, {<<1, 2>>}"#, 75),
        (r#"{<<1, "a">>}, {[i \in {5} |-> "z"]}, {<<1, 2>>}"#, 75),
        (
            r#"{[a |-> 1, b |-> "a"]}, {[i \in {"a"} |-> 0]}, {[a |-> 1, b |-> 2]}"#,
            75,
        ),
        (r#"{<<1, "a">>}, {[i \in {1} |-> 0]}, {<<2, 2>>}"#, 0),
    ];
    for (sets, expected) in sets {
        assert_exits(&[(&format!(r"{{}} \subseteq UNION {{{sets}}}"), expected)]);
    }
}

/// Each element of the first set makes another set that nobody reads.
#[test]
fn a_set_that_is_not_needed_can_hold_others() {
    let inner = r"LET u == {p} \cup {q \in UNION {1..30000} : q # x} IN p \in u";
    let outer = format!(r"{{1}} \cup {{p \in UNION {{1..60}} : ({inner}) /\ x < 1}}");
    assert_exits(&[(&format!(r"LET w == {outer} IN 1 \in w"), 0)]);
}

#[test]
fn an_empty_product_is_an_empty_domain() {
    assert_exits(&[
        (r"1 \div Cardinality([({} \X {1}) -> {}]) = 1", 0),
        (r"1 \div Cardinality([({1} \X {1}) -> {}]) = 1", 75),
    ]);
}

/// An action does not list a set that it does not need either.
#[test]
fn an_action_does_not_list_a_long_interval() {
    let spec = "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x \\in UNION {1..1000000000, {5}} /\\ x' = 3 - x\n====\n";
    assert_eq!(run(spec, "INIT Init\nNEXT Next\n"), [Some(0); 4]);
}
