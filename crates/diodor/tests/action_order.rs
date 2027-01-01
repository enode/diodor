//! The order in which TLC v1.8.0 evaluates the parts of an action. Expected exit
//! codes and counts come from TLC.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

/// What a run printed, with the typed engine, without it, with checked VM
/// programs, without VM programs, and without splitting functions into columns.
fn runs(spec: &str) -> [(Option<i32>, String); 5] {
    let dir = TempDir::new().expect("tempdir");
    fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
    [
        ("", "", ""),
        ("off", "", ""),
        ("off", "check", ""),
        ("off", "off", ""),
        ("off", "", "off"),
    ]
    .map(|(typed, vm, flatten)| {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(dir.path())
            .env("DIODOR_TYPED", typed)
            .env("DIODOR_VM", vm)
            .env("DIODOR_FLATTEN", flatten)
            .arg("Spec.tla")
            .output()
            .expect("run diodor");
        let text = String::from_utf8_lossy(&output.stdout).into_owned();
        (output.status.code(), text)
    })
}

fn assert_exits(spec: &str, expected: i32) {
    for (code, text) in runs(spec) {
        assert_eq!(code, Some(expected), "{spec}\n{text}");
    }
}

/// An action over a function that the search splits into columns.
fn conditional(next: &str) -> String {
    format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y, f\ng == [i \\in 1..2 |-> i]\nEither(k) == k = 0 \\/ g[k] = 1\nInit == x = 0 /\\ y = 0 /\\ f = [i \\in 0..2 |-> 0]\nNext == {next}\n====\n"
    )
}

/// Conditions that hold in one way and fail in another.
const CONDITIONS: [&str; 7] = [
    r"x = 0 \/ g[x] > 1",
    r"x = 0 => (x = 0 \/ g[x] > 1)",
    r"\E i \in 0..1 : i = 0 \/ g[i + 5] = 1",
    r"IF x = 0 THEN (x = 0 \/ g[x] = 1) ELSE FALSE",
    r"CASE x = 0 -> (x = 0 \/ g[x] = 1) [] OTHER -> FALSE",
    "Either(x)",
    r"LET k == x IN k = 0 \/ g[k] = 1",
];

#[test]
fn a_condition_after_the_last_assignment_is_only_tested() {
    for next in [
        r"x' = 0 /\ UNCHANGED <<y, f>> /\ (@)",
        r"UNCHANGED <<y, f>> /\ x' = 0 /\ (@)",
        r"UNCHANGED <<x, y, f>> /\ (@)",
        r"f' = [f EXCEPT ![x] = 0] /\ UNCHANGED <<x, y>> /\ (@)",
        r"\E v \in {0} : x' = v /\ UNCHANGED <<y, f>> /\ (@)",
    ] {
        for condition in CONDITIONS {
            assert_exits(&conditional(&next.replace('@', condition)), 0);
        }
    }
}

#[test]
fn a_condition_before_an_assignment_is_followed_in_every_way() {
    for next in [
        r"(@) /\ x' = 0 /\ UNCHANGED <<y, f>>",
        r"x' = 0 /\ (@) /\ UNCHANGED <<y, f>>",
        r"(\E v \in {0} : x' = v /\ (@)) /\ UNCHANGED <<y, f>>",
        r"UNCHANGED <<x, y>> /\ (@) /\ f' = [f EXCEPT ![x] = 0]",
    ] {
        for condition in CONDITIONS {
            assert_exits(&conditional(&next.replace('@', condition)), 75);
        }
    }
}

#[test]
fn successors_are_counted_for_each_way_before_the_last_assignment() {
    for (next, generated) in [
        (r"x' = 0 /\ UNCHANGED <<y, f>> /\ (x = 0 \/ x < 5)", 2),
        (r"x' = 0 /\ (x = 0 \/ x < 5) /\ UNCHANGED <<y, f>>", 3),
        (r"(x = 0 \/ x < 5) /\ x' = 0 /\ UNCHANGED <<y, f>>", 3),
        (r"x' = 0 /\ UNCHANGED <<y, f>> /\ \E i \in 0..3 : i < 3", 2),
        (
            r"x' = 0 /\ (\E i \in 0..3 : i < 3) /\ UNCHANGED <<y, f>>",
            4,
        ),
    ] {
        let expected = format!("{generated} states generated, 1 distinct");
        for (_, text) in runs(&conditional(next)) {
            assert!(text.contains(&expected), "{next}: {expected}\n{text}");
        }
    }
}

/// `f[x]` fails at x = 3, whatever a later condition says.
#[test]
fn a_false_condition_does_not_hide_an_error_before_it() {
    for (next, expected) in [
        (r"x' = 3 /\ r' = f[x] /\ x = 9 /\ UNCHANGED f", 75),
        (r"x = 9 /\ x' = 3 /\ r' = f[x] /\ UNCHANGED f", 0),
        (r"f[x] = 0 /\ x = 9 /\ x' = 3 /\ UNCHANGED <<r, f>>", 75),
        (r"x = 9 /\ f[x] = 0 /\ x' = 3 /\ UNCHANGED <<r, f>>", 0),
        (r"x' = 3 /\ r' = 1 /\ x = 9 /\ UNCHANGED f", 0),
        (r"UNCHANGED f /\ x' = 3 /\ f[x] = 0 /\ x = 9 /\ r' = 1", 75),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, r, f\nInit == x \\in 0..3 /\\ r = 0 /\\ f = [i \\in 0..2 |-> 0]\nNext == {next}\n====\n"
        );
        assert_exits(&spec, expected);
    }
}

fn pair(next: &str) -> String {
    format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nNext == {next}\n====\n"
    )
}

/// `[A]_v` is `A \/ UNCHANGED v`.
#[test]
fn an_action_in_square_brackets_is_a_disjunction() {
    assert_exits(&pair(r"x' = 0 /\ y' = 0 /\ [x = 0]_(1 \div 0)"), 0);
    assert_exits(&pair(r"x' = 0 /\ [x = 0]_(1 \div 0) /\ y' = 0"), 75);
    for (next, generated) in [
        (r"x' = 0 /\ y' = 0 /\ [x' = 0]_x", 2),
        (r"x' = 0 /\ [x' = 0]_x /\ y' = 0", 3),
    ] {
        let expected = format!("{generated} states generated, 1 distinct");
        for (_, text) in runs(&pair(next)) {
            assert!(text.contains(&expected), "{next}: {expected}\n{text}");
        }
    }
}

/// `UNCHANGED y` comes last, so `y' = 1` does not stop the disjunct before it.
#[test]
fn a_later_unchanged_does_not_decide_an_earlier_assignment() {
    for (next, expected) in [
        (
            r"((x' = 1 /\ y' = 1 /\ 1 \div 0 = 0) \/ (x' = 2 /\ y' = 0)) /\ UNCHANGED y",
            75,
        ),
        (
            r"((x' = 1 /\ y' = 1) \/ (x' = 2 /\ y' = 0)) /\ UNCHANGED y",
            0,
        ),
    ] {
        assert_exits(&pair(next), expected);
    }
}

#[test]
fn a_union_of_other_types_stops() {
    for (x, y, expected) in [
        ("{1}", r#"{"a"}"#, 75),
        ("{1}", "{}", 0),
        ("{<<1>>}", "{[a |-> 1, b |-> 2]}", 0),
        ("{1, 2}", "{2, 3}", 0),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y, z\nInit == x = {x} /\\ y = {y} /\\ z = {{}}\nNext == z' = x \\cup y /\\ UNCHANGED <<x, y>>\n====\n"
        );
        assert_exits(&spec, expected);
    }
}

/// A primed parameter can be the variable that `UNCHANGED` names later.
#[test]
fn an_operator_can_assign_a_variable_before_a_later_unchanged() {
    let set = "Set(v, w) == v' = w\nInit";
    for (action, expected) in [
        (r#"x' = 1 /\ (x = 0 \/ (Set(y, "a") /\ FALSE))"#, 0),
        (
            r#"(x' = 1 /\ x = 0) \/ (Set(y, "a") /\ x' = 2 /\ FALSE)"#,
            0,
        ),
        (r#"IF x = 0 THEN x' = 1 ELSE Set(y, "a") /\ FALSE"#, 0),
        (
            r#"LET Q(v) == v' = "a" IN x' = 1 /\ (x = 0 \/ (Q(y) /\ FALSE))"#,
            0,
        ),
        (r"(x' = 1 /\ x = 0) \/ (Set(y, 0) /\ x' = 2)", 0),
        (r#"(x' = 1 /\ x = 0) \/ (Set(y, "a") /\ x' = 2)"#, 75),
    ] {
        let spec = pair(&format!(r"({action}) /\ UNCHANGED y")).replacen("Init", set, 1);
        assert_exits(&spec, expected);
    }
}

/// An error stops TLC although a condition after it does not hold.
#[test]
fn a_later_false_condition_does_not_hide_an_error() {
    for error in [r"1 \div y = 1", r#"y = "a""#, r"y \in 3", "f[2] = 0"] {
        for later in ["x = 2", "x > 1", r"x \in {}"] {
            for next in [
                format!(r"{error} /\ {later} /\ x' = 0 /\ y' = y /\ f' = f"),
                format!(r"x' = 0 /\ {error} /\ {later} /\ y' = y /\ f' = f"),
                format!(r"x' = 0 /\ UNCHANGED <<y, f>> /\ {error} /\ {later}"),
            ] {
                assert_exits(&columns(&next), 75);
            }
            assert_exits(
                &columns(&format!(
                    r"{later} /\ {error} /\ x' = 0 /\ UNCHANGED <<y, f>>"
                )),
                0,
            );
        }
    }
}

fn columns(next: &str) -> String {
    format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y, f\nInit == x \\in 0..1 /\\ y = 0 /\\ f = [i \\in 0..1 |-> i]\nNext == {next}\n====\n"
    )
}

/// TLC makes a successor for each witness of `\E`, and tests them all.
#[test]
fn a_quantifier_as_a_guard_counts_its_witnesses() {
    let rest = r"x' = 1 - x /\ UNCHANGED <<y, f>>";
    for (guard, generated) in [
        (r"\E i \in 0..2 : i > 0", 6),
        (r"\E i \in 0..2 : i > 1", 4),
        (r"\E i \in 0..2 : i > 2", 2),
        (r"\E i \in 0..1 : i = 0 \/ f[1] = 1", 8),
        (r"LET k == y IN \E i \in 0..2 : i > k", 6),
    ] {
        let spec = columns(&format!(r"({guard}) /\ {rest}"));
        for (code, text) in runs(&spec) {
            assert_eq!(code, Some(0), "{guard}\n{text}");
            let expected = format!("{generated} states generated, ");
            assert!(text.contains(&expected), "{guard}: {expected}\n{text}");
        }
    }
    let fails = r"\E i \in 0..2 : IF i = 0 THEN TRUE ELSE 1 \div (i - 1) = 0";
    assert_exits(&columns(&format!(r"({fails}) /\ {rest}")), 75);
}

/// A disjunct after one that holds can fail, also if a later condition is false.
#[test]
fn a_false_condition_does_not_hide_a_later_disjunct() {
    for action in [
        r"(y = 0 \/ 1 \div y = 1) /\ x = 2 /\ Set(x', 0) /\ UNCHANGED y",
        r"(\E k \in 0..1 : k = 0 \/ 1 \div y = 1) /\ x = 2 /\ x' = 0 /\ UNCHANGED y",
        r"(\E k \in 0..1 : k = 0 \/ 1 \div y = 1) /\ x = 2 /\ Set(x', 0) /\ UNCHANGED y",
    ] {
        let spec = pair(action).replacen("Init", "Set(v, w) == v = w\nInit", 1);
        assert_exits(&spec, 75);
    }
    let first = r"x = 2 /\ (y = 0 \/ 1 \div y = 1) /\ x' = 0 /\ UNCHANGED y";
    assert_exits(&pair(first), 0);
}

/// Conditions that branch in a definition or in an argument.
fn hidden(next: &str) -> String {
    format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES f, tag\nSame(k) == k\nTwo(k) == k /\\ k\nInSome(k) == \\E i \\in 0..1 : k\nCall(P(_)) == P(1)\nMany(n) == \\E w \\in 0..n : w >= 0\nConst == \\E w \\in 0..1 : w >= 0\nInit == f = [i \\in 1..2 |-> 0] /\\ tag = <<>>\nNext == {next}\n====\n"
    )
}

/// TLC follows each way in which a definition or an argument holds.
#[test]
fn the_ways_of_a_condition_are_seen_through_definitions() {
    for (guard, generated) in [
        (r"LET P == \E w \in 0..1 : w >= 0 IN P", 5),
        (r"LET P(n) == \E w \in 0..n : w >= 0 IN P(1)", 5),
        (r"LET P == TRUE \/ f[1] >= 0 IN Same(P)", 5),
        (r"Same(\E w \in 0..1 : w >= 0)", 5),
        (r"Same(\E w \in 0..1 : w >= f[1])", 4),
        (r"Two(TRUE \/ f[1] >= 0)", 9),
        (r"Two(TRUE \/ TRUE)", 9),
        (r"InSome(f[1] >= 0 \/ TRUE)", 9),
        ("Call(Many)", 5),
        // TLC evaluates a constant definition once.
        ("Const", 3),
        ("Same(Const)", 3),
    ] {
        let rest = r"f' = [f EXCEPT ![1] = @ + 1] /\ tag' = <<1>>";
        for (code, text) in runs(&hidden(&format!(r"f[1] < 2 /\ ({guard}) /\ {rest}"))) {
            assert_eq!(code, Some(0), "{guard}\n{text}");
            let expected = format!("{generated} states generated, 3 distinct");
            assert!(text.contains(&expected), "{guard}: {expected}\n{text}");
        }
    }
}

#[test]
fn a_false_condition_does_not_hide_a_disjunct_in_a_definition() {
    let step = r"f' = [f EXCEPT ![1] = 1] /\ tag' = <<1>>";
    for guard in [
        r"f[1] >= 0 \/ 1 \div 0 = 0",
        r"LET P == f[1] >= 0 \/ 1 \div 0 = 0 IN P",
        r"Same(f[1] >= 0 \/ 1 \div 0 = 0)",
    ] {
        let next = format!(r"(({guard}) /\ f[2] = 1 /\ {step}) \/ (f[1] = 0 /\ {step})");
        assert_exits(&hidden(&next), 75);
    }
    // The search tests what comes before a relation that it cannot compile.
    let solved = r"f[1] >= 0 /\ Same(f[1] = 0 \/ 1 \div 0 = 0) /\ f[1] = 1 /\ (f' = f \/ f' = [f EXCEPT ![1] = 1]) /\ tag' = tag";
    assert_exits(&hidden(solved), 75);
}

/// `Init` walks the sets of a `UNION` one after another, also through a name.
/// It evaluates the expression once.
#[test]
fn a_union_in_init_is_walked_and_printed_once() {
    let first = |set: &str| {
        format!(
            "---- MODULE Spec ----\nEXTENDS Integers, TLC\nVARIABLES y, x\nNamed == UNION {{y..1, 1..2}}\nInit == y = 0 /\\ {set}\nNext == UNCHANGED <<x, y>>\n====\n"
        )
    };
    for (init, generated, printed) in [
        (r"x \in UNION {y..1, 1..2}", 7, 0),
        (r"LET u == UNION {y..1, 1..2} IN x \in u", 7, 0),
        (r"x \in Named", 7, 0),
        (r"x \in UNION {{y, 1}, {1, 2}}", 6, 0),
        (r#"x \in UNION {Print("once", {0})}"#, 2, 1),
        (r#"x \in UNION {Print("once", 0..1)}"#, 4, 1),
        (
            r#"x = 0 /\ [a |-> {}, b |-> {1}] \notin [a : {s \in SUBSET {1} : PrintT("once")}, b : {s \in SUBSET {1} : FALSE}]"#,
            2,
            1,
        ),
        (
            r#"x = 0 /\ [i \in {1, 3} |-> {}] \notin [{1, 3} -> {s \in SUBSET {1} : PrintT("once") /\ FALSE}]"#,
            2,
            1,
        ),
    ] {
        for (code, text) in runs(&first(init)) {
            assert_eq!(code, Some(0), "{init}\n{text}");
            let states = format!("{generated} states generated");
            assert!(text.contains(&states), "{init}\n{text}");
            assert_eq!(text.matches("once").count(), printed, "{init}\n{text}");
        }
    }
}

/// `DOMAIN` prints for each element, also if the body does not depend on it.
#[test]
fn a_large_domain_prints_for_each_element() {
    let spec = "---- MODULE Spec ----\nEXTENDS Integers, TLC\nVARIABLE x\nInit == x = 0 /\\ DOMAIN [i \\in 1..65537 |-> PrintT(\"once\")] # {}\nNext == x' = x\n====\n";
    for (code, text) in runs(spec) {
        assert_eq!(code, Some(0));
        assert_eq!(text.matches("once").count(), 65_537);
    }
}

/// An integer is not a set. The interval is not listed to find that.
#[test]
fn a_union_of_a_long_interval_stops_at_once() {
    let spec = "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x \\in UNION (1..100000000)\nNext == x' = x\n====\n";
    assert_exits(spec, 75);
}

/// TLC runs out of stack for a function that never ends.
#[test]
fn a_domain_of_a_function_without_end_stops() {
    let spec = "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nRECURSIVE F(_)\nF(n) == IF n = 0 THEN [i \\in {1} |-> F(0)] ELSE 0\nInit == x = 0\nNext == DOMAIN F(x) = {1} /\\ x' = x\n====\n";
    assert_exits(spec, 4);
}
