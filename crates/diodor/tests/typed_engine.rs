//! The typed engine must report what TLC does, or leave the specification to
//! the ordinary engine. Expected counts come from TLC v1.8.0.
//!
//! `DIODOR_TYPED=only` turns a declined specification into an error that names
//! the reason, and `DIODOR_TYPED=off` runs only the ordinary engine.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

const CFG: &str = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
const STOPPED: &str = "violation, deadlock or evaluation error";

struct Spec(TempDir);

impl Spec {
    fn new(tla: &str, cfg: &str) -> Self {
        let dir = TempDir::new().expect("tempdir");
        fs::write(dir.path().join("Spec.tla"), tla).expect("write tla");
        fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
        Self(dir)
    }

    /// Exit code and output without the time and date.
    fn run(&self, mode: &str, workers: &str) -> (Option<i32>, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(self.0.path())
            .env("DIODOR_TYPED", mode)
            .args(["-workers", workers, "Spec.tla"])
            .output()
            .expect("run diodor");
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        text.push_str(&String::from_utf8_lossy(&output.stderr));
        let lines = text.lines().filter(|line| !line.starts_with("Finished in"));
        (output.status.code(), lines.collect::<Vec<_>>().join("\n"))
    }

    /// The typed engine explores the state space and agrees with TLC.
    fn assert_counts(&self, label: &str, generated: usize, distinct: usize) {
        let expected = format!("{generated} states generated, {distinct} distinct states found");
        let (code, one) = self.run("only", "1");
        assert_eq!(code, Some(0), "{label}\n{one}");
        assert!(
            one.contains(&expected),
            "{label}: expected {expected}\n{one}"
        );
        for (mode, workers) in [("only", "4"), ("", "1")] {
            assert_eq!(
                self.run(mode, workers),
                (code, one.clone()),
                "{label} ({mode:?}, {workers} workers)"
            );
        }
    }

    /// The typed engine gives up for `reason`, which changes nothing about the
    /// result.
    fn assert_declined(&self, label: &str, reason: &str, expected: i32) {
        let (code, out) = self.run("only", "1");
        assert_eq!(code, Some(3), "{label}\n{out}");
        assert!(
            out.contains("typed engine: ") && out.contains(reason),
            "{label}: expected {reason}\n{out}"
        );
        let ordinary = self.run("off", "1");
        assert_eq!(ordinary.0, Some(expected), "{label}\n{}", ordinary.1);
        assert_eq!(self.run("", "1"), ordinary, "{label}");
    }
}

fn module(body: &str) -> String {
    format!("---- MODULE Spec ----\nEXTENDS Integers, FiniteSets, Sequences, TLC\n{body}\n====\n")
}

/// One variable that starts at 0.
fn counter(next: &str) -> String {
    module(&format!("VARIABLE x\nInit == x = 0\nNext == {next}"))
}

/// Two steps, and an invariant over a variable, a set, a function and a record.
fn invariant(inv: &str) -> Spec {
    let body = format!(
        r#"VARIABLES x, s, f, r
Init == x = 0 /\ s = {{}} /\ f = [i \in 1..2 |-> 0] /\ r = [a |-> 0, b |-> "p"]
Next == /\ x < 2 /\ x' = x + 1 /\ s' = s \cup {{x}} /\ f' = [f EXCEPT ![x + 1] = x]
        /\ r' = [r EXCEPT !.a = x + 1]
Part(i) == [j \in 0..1 |-> j][i]
Inv == {inv}"#
    );
    Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"))
}

#[test]
fn conditions_generate_a_successor_for_each_way_they_hold() {
    for (next, generated, distinct) in [
        (r"x < 2 /\ (\E w \in 0..1 : TRUE) /\ x' = x + 1", 5, 3),
        (r"x < 2 /\ (x < 5 \/ x < 6) /\ x' = x + 1", 5, 3),
        (
            r"x < 2 /\ (x < 1 => \E w \in 0..1 : TRUE) /\ x' = x + 1",
            4,
            3,
        ),
        (
            r"x < 2 /\ ((x < 1 \/ x < 2) => (x < 5 \/ x < 6)) /\ x' = x + 1",
            5,
            3,
        ),
        (
            r"x < 2 /\ (x < 1 <=> \E w \in 0..1 : x < 1) /\ x' = x + 1",
            3,
            3,
        ),
        (
            r"x < 2 /\ ~(x < 1 /\ \E w \in 0..1 : x = 1) /\ x' = x + 1",
            3,
            3,
        ),
        (
            r"CASE x < 2 -> (x < 5 \/ x < 6) /\ x' = x + 1 [] OTHER -> x' = 0",
            6,
            3,
        ),
        (
            r"x < 2 /\ (LET P(a) == \E w \in 0..a : TRUE IN P(x)) /\ x' = x + 1",
            4,
            3,
        ),
        (
            r"x < 2 /\ [i \in 0..2 |-> \E w \in 0..1 : TRUE][x] /\ x' = x + 1",
            3,
            3,
        ),
    ] {
        Spec::new(&counter(next), CFG).assert_counts(next, generated, distinct);
    }
}

#[test]
fn a_universal_condition_multiplies_the_ways_of_its_parts() {
    for (next, generated, distinct) in [
        (
            r"x < 2 /\ (\A v \in 0..1 : \E w \in 0..1 : TRUE) /\ x' = x + 1",
            9,
            3,
        ),
        (
            r"x < 2 /\ (\A v \in 0..1 : x < 1 => \E w \in 0..1 : TRUE) /\ x' = x + 1",
            6,
            3,
        ),
        (
            r"x < 2 /\ (\A v \in 0..1 : v = x => \E w \in 0..2 : w > x) /\ x' = x + 1",
            4,
            3,
        ),
        (
            r"\A v \in 0..1 : (\E w \in 0..3 : w > v) /\ (x' = 1 \/ x' = 2)",
            19,
            3,
        ),
    ] {
        Spec::new(&counter(next), CFG).assert_counts(next, generated, distinct);
    }
}

#[test]
fn conditions_after_the_last_assignment_are_only_tested() {
    for (next, generated, distinct) in [
        (r"x' = 1 /\ x = 0 /\ (\E w \in 0..3 : x = 0)", 2, 2),
        (r"x' = 1 /\ x = 0 /\ (x' = 1 \/ x' = 1)", 2, 2),
        (
            r"x = 0 /\ (x' = 1 \/ x' = 1) /\ (\E w \in 0..3 : w >= x')",
            3,
            2,
        ),
        (r"x' = 1 /\ x = 0 /\ (x' \in {1, 2} \/ UNCHANGED x)", 2, 2),
        (
            r"(x' = 1 /\ x = 0) \/ (x' = 1 /\ (x = 0 \/ x = 1 \/ x < 5))",
            4,
            2,
        ),
        (r"\E v \in 0..1 : x' = v /\ (\E w \in 0..3 : w > v)", 5, 2),
    ] {
        Spec::new(&counter(next), CFG).assert_counts(next, generated, distinct);
    }
}

#[test]
fn a_set_that_can_repeat_elements_is_not_assigned_from() {
    let reason = "assignment from a set that can repeat elements";
    for next in [
        r"x < 2 /\ x' \in UNION {{0, x}, 1..3, {1}}",
        r"x < 2 /\ x' \in {y \in UNION {0..1, x..2} : TRUE}",
        r"x < 2 /\ (LET s == UNION {0..1, x..2} IN x' \in s)",
        r"x < 2 /\ (\E s \in {UNION {0..1, x..2}} : x' \in s)",
    ] {
        Spec::new(&counter(next), CFG).assert_declined(next, reason, 0);
    }
    for (next, generated, distinct) in [
        (r"x < 2 /\ x' \in {0, x} \cup (1..3)", 9, 4),
        (r"x < 2 /\ x' \in {y \in (0..1) \cup (x..2) : TRUE}", 7, 3),
        (r"x < 2 /\ x' \in {y \div 2 : y \in 0..3}", 5, 2),
        (r"x < 2 /\ (\E w \in UNION {0..1, x..2} : x' = w)", 7, 3),
    ] {
        Spec::new(&counter(next), CFG).assert_counts(next, generated, distinct);
    }
}

#[test]
fn values_of_every_shape_are_checked() {
    for inv in [
        r"x \in 0..2 /\ s \subseteq 0..1 /\ Cardinality(s) = x",
        r"f \in [1..2 -> 0..1] /\ DOMAIN f = {1, 2}",
        r#"r \in [a : 0..2, b : {"p", "q"}] /\ r.a = x"#,
        r"\A i \in s : \E j \in 1..2 : f[j] = i \/ i = 0",
        r"(CHOOSE i \in 0..2 : i \notin s) = x",
        r"x > 1 => Part(x - 1) = 1",
        r"<<x, r.a>> = <<r.a, x>> /\ UNION {s, {x}} = 0..x",
        r"LET n[i \in 0..2] == i * i IN n[x] = x * x",
    ] {
        invariant(inv).assert_counts(inv, 3, 3);
    }
}

/// TLC stops at each of these. An order of evaluation that skips the failing
/// part would report success instead.
#[test]
fn an_error_is_never_hidden() {
    for inv in [
        // Outside a function's domain, wherever the value ends up.
        r"Part(x) \in 0..2",
        r"x \in {0, 1, 2, Part(x)}",
        r"[a |-> x, b |-> Part(x)].a = x",
        r"<<x, Part(x)>>[1] = x",
        r"{x, Part(x)} # {}",
        r"[i \in 0..1 |-> Part(x + i)][0] >= 0",
        r"[f EXCEPT ![1] = Part(x)][2] >= 0",
        r"Cardinality({Part(x + i) : i \in 0..1}) >= 0",
        r"{i \in 0..1 : Part(x + i) >= 0} # {5}",
        r"Part(x) = 0 \/ TRUE",
        r"(Part(x) = 0) => TRUE",
        // One element of a quantifier fails and another one decides it.
        r"\E i \in 0..1 : Part(x + i) >= 0",
        r"\A i \in 0..1 : Part(1 - i + x) >= 0",
        r"\E i \in {j \in 0..1 : Part(x + j) >= 0} : TRUE",
        // Memberships whose first part already decides them.
        r"~(9 \in {8} \cup {Part(x)})",
        r"~([a |-> 9, b |-> 0] \in [a : 0..1, b : {Part(x)}])",
        r"~({9} \in SUBSET {Part(x)})",
        r"~(9 \in 0..Part(x))",
        // No value to choose, and no arm that holds.
        r"(CHOOSE i \in 0..2 : i > x) > 0",
        r"(CASE x < 2 -> TRUE)",
        // Values that cannot be compared or combined.
        r#"x < 2 \/ x = "a""#,
        r"x < 2 \/ x + r.b > 0",
        r#"x < 2 \/ x \in {1, "a"}"#,
        r"x < 2 \/ s = 3",
        r"x < 2 \/ (x /\ TRUE)",
        r"x < 2 \/ r.c = 0",
        r"x < 2 \/ 2147483647 + x > 0",
        r"x < 2 \/ x \div (x - 2) = 0",
    ] {
        invariant(inv).assert_declined(inv, "", 75);
    }
}

/// TLC builds a filtered interval before it tests anything against it.
#[test]
fn a_filtered_interval_is_tested_for_every_element() {
    for inv in [
        r"~(5 \in {i \in 0..1 : Part(x + i) = 0})",
        r"~(5 \in {i \in (0..1) \cap Nat : Part(x + i) = 0})",
        r"({x} \cap {}) \subseteq {i \in 0..1 : Part(x + i) = 0}",
    ] {
        let (code, out) = invariant(inv).run("only", "1");
        assert_eq!(code, Some(3), "{inv}\n{out}");
        assert!(out.contains(STOPPED), "{inv}\n{out}");
    }
}

#[test]
fn an_error_in_an_action_is_never_hidden() {
    let part = |next: &str| {
        module(&format!(
            "VARIABLES x, y\nPart(i) == [j \\in 0..1 |-> j][i]\nInit == x = 0 /\\ y = 0\nNext == {next}"
        ))
    };
    for next in [
        r"y' = Part(x) /\ x' = x + 1 /\ x < 2",
        r"x' = x + 1 /\ x < 9 /\ y' = [a |-> 0, b |-> Part(x)].a",
        r"x' = x + 1 /\ x < 9 /\ y' \in {0, Part(x)}",
        r"(\E i \in {Part(x)} : i > 5 /\ x' = 0 /\ y' = 0) \/ (x' = x + 1 /\ y' = y)",
        r"x' = x + 1 /\ y' = y /\ (\E i \in 0..1 : Part(x + i) >= 0)",
        r"x' = x + 1 /\ y' = y /\ (Part(x) > 5 => x > 9)",
        r"x' = x + 1 /\ (CASE x < 2 -> y' = 0)",
    ] {
        Spec::new(&part(next), CFG).assert_declined(next, STOPPED, 75);
    }
}

#[test]
fn violations_and_deadlocks_come_from_the_ordinary_engine() {
    let steps = |rest: &str| {
        module(&format!(
            "VARIABLE x\nInit == x = 0\nNext == x < 3 /\\ x' = x + 1\n{rest}"
        ))
    };
    let small = steps("Inv == x < 3\nCon == x < 2");
    Spec::new(&small, &format!("{CFG}INVARIANT Inv\n")).assert_declined("invariant", STOPPED, 12);
    Spec::new(&small, "INIT Init\nNEXT Next\n").assert_declined("deadlock", STOPPED, 11);
    // A state outside the constraint is still checked, but has no successors.
    let edge = steps("Inv == x < 2\nCon == x < 2");
    Spec::new(&edge, &format!("{CFG}INVARIANT Inv\nCONSTRAINT Con\n")).assert_declined(
        "constrained state",
        STOPPED,
        12,
    );
    Spec::new(
        &small,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Con\n",
    )
    .assert_counts("constraint", 3, 2);
}

#[test]
fn unsupported_checks_and_effects_are_declined() {
    let spec = module(
        r#"CONSTANT P
VARIABLE x
Init == x \in P
Next == x' \in P
Spec == Init /\ [][Next]_x
Live == Spec /\ WF_x(Next)
Inv == x \in P
Loud == Print("seen", x \in P)
Sym == Permutations(P)
View == <<x>>
Act == x' \in P"#,
    );
    let constants = "CONSTANT P = {a, b}\nCHECK_DEADLOCK FALSE\n";
    let plain = format!("{constants}INIT Init\nNEXT Next\n");
    for (cfg, expected) in [
        (format!("{constants}SPECIFICATION Live\n"), 0),
        (format!("{plain}INVARIANT Loud\n"), 0),
        (format!("{plain}SYMMETRY Sym\n"), 0),
        (format!("{plain}VIEW View\n"), 0),
        (format!("{plain}ACTION_CONSTRAINT Act\n"), 0),
    ] {
        Spec::new(&spec, &cfg).assert_declined(&cfg, "", expected);
    }
    let supported = format!("{constants}SPECIFICATION Spec\nINVARIANT Inv\n");
    Spec::new(&spec, &supported).assert_counts("specification", 6, 2);
}
