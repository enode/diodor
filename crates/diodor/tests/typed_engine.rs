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
        // The ordinary engine can count the generated states differently.
        let found = |out: &str| {
            let counts = out
                .lines()
                .filter(|line| line.contains("distinct states found"));
            let distinct = counts.map(|line| line.split(", ").nth(1).map(str::to_owned));
            let depth = out.lines().filter(|line| line.contains("depth"));
            (
                distinct.collect::<Vec<_>>(),
                depth.map(str::to_owned).collect::<Vec<_>>(),
            )
        };
        let ordinary = self.run("off", "1");
        assert_eq!(
            (ordinary.0, found(&ordinary.1)),
            (code, found(&one)),
            "{label}"
        );
        assert_eq!(found(&one).1.len(), 1, "{label}\n{one}");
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

/// The definition reads `x'` only through the domain of a function.
#[test]
fn a_definition_is_evaluated_for_each_successor() {
    let next = |used: &str, first: &str, second: &str| {
        module(&format!(
            "VARIABLES x, y\nInit == x = 0 /\\ y = 0\nNext == LET f[i \\in {used}] == i\n            a == {first}\n        IN (x' = 2 /\\ y' = {second}) \\/ (x' = 1 /\\ y' = {second})\nInv == y = 0"
        ))
    };
    let cfg = format!("{CFG}INVARIANT Inv\n");
    let changing = next("{x'}", r"2 \in DOMAIN f", "IF a THEN 0 ELSE 1");
    Spec::new(&changing, &cfg).assert_declined("changing", STOPPED, 12);
    // The operator is renamed, since it has a variable's name.
    let renamed = module(
        r"VARIABLES x, y, z
Init == x = 0 /\ y = 0 /\ z = 0
Next == y' = 0 /\ (LET y(n) == x' + n
                      a == y(1)
                  IN (x' = 2 /\ z' = a) \/ (x' = 1 /\ z' = a))
Inv == z \in {0, 3}",
    );
    Spec::new(&renamed, &cfg).assert_declined("renamed", STOPPED, 12);
    let failing = next("0..x'", "f[2]", "a - a");
    Spec::new(&failing, &cfg).assert_declined("failing", STOPPED, 75);
}

/// TLC cannot compare the keys of an interval with a model value.
#[test]
fn an_interval_is_not_compared_with_model_values() {
    for inv in [
        r"<<x>> # [i \in {m} |-> x]",
        r"[i \in 2..2 |-> x] # [i \in {m} |-> x]",
        r"[i \in 2..2 |-> x] \notin {[i \in {m} |-> 0]}",
        r"(IF x = 0 THEN [i \in {1} |-> 0] ELSE <<0>>) # [i \in {m} |-> 0]",
        r"<<x, [i \in 1..1 |-> 0]>> # <<x, [i \in {m} |-> 0]>>",
        r"[k \in {[i \in {m} |-> 0], [i \in {1} |-> 0]} |-> x][<<0>>] = x",
        r"[f \in {[i \in 2..2 |-> 0]} |-> x] \notin [{[k \in {m} |-> 0]} -> {0}]",
        r"\E f \in {[i \in 1..1 |-> 0], [i \in {m} |-> 0]} : f # <<>> \/ x > 9",
    ] {
        let body = format!(
            "CONSTANT m\nVARIABLE x\nInit == x = 0\nNext == x < 2 /\\ x' = x + 1\nInv == {inv}"
        );
        let cfg = format!("{CFG}CONSTANT m = m\nINVARIANT Inv\n");
        let (code, out) = Spec::new(&module(&body), &cfg).run("only", "1");
        assert_eq!(code, Some(3), "{inv}\n{out}");
    }
}

#[test]
fn a_count_too_large_to_follow_is_declined() {
    let ways = r"(\A v \in 1..20 : \E w \in 0..1 : TRUE)";
    let next = format!(r"{ways} /\ {ways} /\ {ways} /\ {ways} /\ x' = 0");
    let (code, out) = Spec::new(&counter(&next), CFG).run("only", "1");
    assert_eq!(code, Some(3), "{out}");
    assert!(out.contains(STOPPED), "{out}");
    // 16 ^ 16 is 0 in 64 bits, and the empty set makes the whole product 0.
    let part = |part: &str| format!("            /\\ {part}\n");
    let ways = part(r"\E a \in 1..4, b \in 1..4 : TRUE").repeat(16);
    let rest = part(r"1 \div 0 = 0") + &part(r"\E k \in {} : TRUE");
    let next =
        format!("\n    \\/ (\\A i \\in {{0}} :\n{ways}{rest}       ) /\\ x' = 1\n    \\/ x' = 0");
    Spec::new(&counter(&next), CFG).assert_declined("product", "very many ways", 75);
}

/// TLC evaluates arguments that read no variable while it splits the relation
/// into actions. Inside an action it follows the ways in which they hold.
#[test]
fn a_constant_argument_is_one_value_where_the_relation_splits() {
    for (next, generated) in [
        ("A(TRUE \\/ TRUE)", 4),
        (r"A(\E i \in 1..3 : TRUE)", 4),
        (r"\E i \in 1..2 : A(i > 0 \/ i > 1)", 7),
        (r"TRUE /\ A(TRUE \/ TRUE)", 7),
        (r"\E i \in 1..2 : TRUE /\ A(i > 0 \/ i > 1)", 10),
        (r"\E i \in {j \in 1..2 : j > x - 9} : A(i > 0 \/ i > 1)", 10),
        (r"IF x < 9 THEN A(TRUE \/ TRUE) ELSE A(TRUE)", 7),
        (r"LET q == TRUE \/ TRUE IN A(q)", 4),
        (r"B(\E i \in 0..1 : i >= 0) /\ A(TRUE)", 7),
        (r"A(x < 5 \/ x < 6)", 7),
        (r"LET q == TRUE \/ TRUE IN q /\ A(TRUE)", 7),
    ] {
        let body = format!(
            "VARIABLE x\nA(p) == p /\\ x < 3 /\\ x' = x + 1\nB(p) == p\nInit == x = 0\nNext == {next}"
        );
        Spec::new(&module(&body), CFG).assert_counts(next, generated, 4);
    }
}

#[test]
fn a_definition_without_an_end_is_declined() {
    let body = "VARIABLES x, y\nRECURSIVE R\nR == R\nInit == x = 0 /\\ y = 0\nNext == (x < 2 /\\ x' = x + 1 /\\ y' = 0) \\/ (x * x = 3 /\\ UNCHANGED R)";
    let spec = Spec::new(&module(body), CFG);
    spec.assert_declined("recursion", "deep recursion", 0);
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
            r"x < 2 /\ x' = x + 1 /\ (\A v \in 0..2 : x' > v \/ x' < 9)",
            3,
            3,
        ),
    ] {
        Spec::new(&counter(next), CFG).assert_counts(next, generated, distinct);
    }
    let argument = "VARIABLE x\nB(p) == p\nInit == x = 0\nNext == x < 3 /\\ (\\A i \\in 1..2 : B(i > 0 \\/ i > 1)) /\\ x' = x + 1";
    Spec::new(&module(argument), CFG).assert_counts("in an argument", 7, 4);
    let two = "VARIABLES x, y\nInit == x = 0 /\\ y = 0\nNext == x < 2 /\\ x' = x + 1 /\\ (\\A v \\in 0..2 : x' > v \\/ x' < 9) /\\ y' = 0";
    Spec::new(&module(two), CFG).assert_counts("before the last assignment", 7, 3);
}

/// TLC visits the first element and then the others from the last one, which
/// decides what is assigned, what is only tested, and which error is reached.
#[test]
fn an_assignment_in_a_universal_quantifier_is_declined() {
    for (next, expected) in [
        (
            r"\A v \in 0..1 : (\E w \in 0..3 : w > v) /\ (x' = 1 \/ x' = 2)",
            None,
        ),
        (
            r"x < 3 /\ (\A i \in 1..3 : i # 2 /\ (i # 3 \/ <<1>>[i] = 1) /\ x' = x + 1)",
            Some(75),
        ),
        (
            r"x < 3 /\ (\A i \in 1..3 : IF i = 2 THEN x' = x + 1 ELSE (x >= 0 \/ x < 9))",
            None,
        ),
    ] {
        let (code, out) = Spec::new(&counter(next), CFG).run("only", "1");
        assert_eq!(code, Some(3), "{next}\n{out}");
        assert!(out.contains("typed engine: "), "{next}\n{out}");
        if expected.is_some() {
            assert_eq!(
                Spec::new(&counter(next), CFG).run("", "1").0,
                expected,
                "{next}"
            );
        }
    }
}

/// Evaluation recurses as deep as the graph, on every thread.
#[test]
fn a_long_chain_fits_the_stack() {
    let body = r"VARIABLES x, y
Init == x \in 0..599 /\ y = 0
Next == y < 1 /\ y' = y + 1 /\ x' = x
Inv == \A i \in 0..80, j \in 0..80 : i * 200 + j # x + 30000 + y";
    let spec = Spec::new(&module(body), &format!("{CFG}INVARIANT Inv\n"));
    for workers in ["1", "4"] {
        let (code, out) = spec.run("only", workers);
        assert_eq!(code, Some(0), "{workers} workers\n{out}");
        assert!(out.contains("1200 distinct states found"), "{out}");
    }
}

/// More states in a layer than one worker takes, so that several add rows to
/// the visited set at once.
#[test]
fn workers_share_a_wide_layer() {
    let body = r"VARIABLES x, y
Init == x \in 0..1999 /\ y = 0
Next == y < 3 /\ y' = y + 1 /\ (x' = x \/ x' = (x * 7 + y) % 2000 \/ x' = (x + 1) % 2000)
Inv == x \in 0..1999";
    let cfg = format!("{CFG}INVARIANT Inv\n");
    let spec = Spec::new(&module(body), &cfg);
    let ordinary = spec.run("off", "1");
    assert_eq!(ordinary.0, Some(0), "{}", ordinary.1);
    for workers in ["1", "2", "4", "8"] {
        assert_eq!(spec.run("only", workers), ordinary, "{workers} workers");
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
    let stored = module(
        "VARIABLES x, s\nInit == x = 0 /\\ s = {}\nNext == x < 2 /\\ s' = UNION {s, 0..x + 1} /\\ x' \\in (0..1) \\cup s",
    );
    Spec::new(&stored, CFG).assert_declined("stored union", reason, 0);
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
        r#"{} \subseteq (Nat \cap {"a"})"#,
        r#"~({x} \cap {} \subseteq ((0..1) \cup {"a"}))"#,
        r"{} \subseteq ((x..2) \cap STRING)",
        r"{} \subseteq ((x..2) \ STRING)",
        r"{} \subseteq (((x..2) \cap Nat) \cap STRING)",
        r#"{} \subseteq (((x..2) \cap Nat) \cup {"a"})"#,
        r"~(5 \in ((0..1) \cap {i \in Nat : Part(x + i) >= 0}))",
        r#"~([b |-> x] \in [a : 1.."a"])"#,
        r#"~([a |-> x] \in [a : 9..10, b : 1.."a"])"#,
        // An element or field that is replaced.
        r"[<<Part(x)>> EXCEPT ![1] = 2] = <<2>>",
        r"[[a |-> Part(x)] EXCEPT !.a = 1].a = 1",
        r"[[i \in 1..2 |-> Part(x)] EXCEPT ![1] = 1, ![2] = 1] = <<1, 1>>",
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
        r"x' = x + 1 /\ y' = [<<Part(x)>> EXCEPT ![1] = 2][1]",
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

/// TLC warns about these, or enumerates past the largest integer.
#[test]
fn what_only_the_ordinary_engine_does_is_left_to_it() {
    for next in [
        r"(x' = 1 /\ UNCHANGED x) \/ x' = 0",
        r"x' = 1 /\ (UNCHANGED x \/ TRUE)",
        r"x' = 0 /\ (\E i \in 2147483646..2147483647 : i > x)",
        r#"x' = 0 /\ [a |-> "q", b |-> x] \notin [c : {0}, a : {0}]"#,
        r"x' = 0 /\ (LET P(n) == n + 1 IN LET P(n) == IF n = 0 THEN 9 ELSE P(0) IN P(x) = 9)",
    ] {
        let (code, out) = Spec::new(&counter(next), CFG).run("only", "1");
        assert_eq!(code, Some(3), "{next}\n{out}");
        assert!(out.contains("typed engine: "), "{next}\n{out}");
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
    let local = steps(r"Inv == x \in Nat /\ LET Nat(n) == {n} IN x \in Nat(0)");
    Spec::new(&local, &format!("{CFG}INVARIANT Inv\n")).assert_declined("local", STOPPED, 12);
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
        (format!("{plain}INVARIANT Loud\n"), 0),
        (format!("{plain}VIEW View\n"), 0),
        (format!("{plain}ACTION_CONSTRAINT Act\n"), 0),
    ] {
        Spec::new(&spec, &cfg).assert_declined(&cfg, "", expected);
    }
    // Fairness only matters to a temporal property, and there is none.
    for name in ["Spec", "Live"] {
        let supported = format!("{constants}SPECIFICATION {name}\nINVARIANT Inv\n");
        Spec::new(&spec, &supported).assert_counts(name, 6, 2);
    }
}

/// The ordinary engine stops where TLC cannot convert an item.
#[test]
fn an_item_that_cannot_be_converted_is_declined() {
    let wide = "VARIABLE x\nInit == x = 0\nNext == x < 5000 /\\ x' = x + 1\nInv == ";
    let few = wide.replace("5000", "1");
    let filter = r"x \notin {y \in {0} \cup [a : {}] : y = 0} \/ x = 0";
    let convert = "cannot convert";
    for (start, condition, reason) in [
        (wide, filter, convert),
        (
            wide,
            r"x \notin {y \in {0} \cup [a : {}] : y = x} \/ x = 0",
            convert,
        ),
        (wide, r"x \notin UNION {{0}, [a : {}]} \/ x = 0", convert),
        (&few, filter, STOPPED),
    ] {
        let spec = Spec::new(
            &module(&format!("{start}{condition}")),
            &format!("{CFG}INVARIANT Inv\n"),
        );
        spec.assert_declined(condition, reason, 75);
    }
}

/// The state decides how often these operators call themselves.
#[test]
fn recursion_that_depends_on_the_state_is_unrolled() {
    let walk = r#"VARIABLES p, q
I == 1..4
RECURSIVE Up(_)
Up(i) == IF i = 0 THEN TRUE ELSE IF q[i] = "a" THEN Up(p[i]) ELSE FALSE
RECURSIVE Path(_)
Path(i) == IF p[i] = 0 THEN {i} ELSE {i} \cup Path(p[i])
Init == p = [i \in I |-> 0] /\ q = [i \in I |-> "a"]
Next == \E i \in I :
  \/ \E j \in 0..(i - 1) : p' = [p EXCEPT ![i] = j] /\ UNCHANGED q
  \/ q' = [q EXCEPT ![i] = IF Up(i) THEN "b" ELSE "a"] /\ UNCHANGED p
Inv == \A i \in I : Cardinality(Path(i)) <= i /\ i \in Path(i)"#;
    let sum = r"VARIABLES s, t
RECURSIVE Sum(_)
Sum(S) == IF S = {} THEN 0 ELSE LET x == CHOOSE y \in S : TRUE IN x + Sum(S \ {x})
Init == s = {} /\ t = 0
Next == \E x \in 1..5 : /\ s' = (IF x \in s THEN s \ {x} ELSE s \cup {x})
                       /\ t' = Sum(s')
Inv == t = Sum(s)";
    let function = r"VARIABLES p, k
U == LET F[i \in 0..4] == IF i = 0 THEN 0 ELSE 1 + F[p[i]] IN F[k]
Init == p = [i \in 1..4 |-> 0] /\ k = 0
Next == \/ k' \in 0..4 /\ UNCHANGED p
        \/ \E i \in 1..4, j \in 0..3 : j < i /\ p' = [p EXCEPT ![i] = j] /\ UNCHANGED k
Inv == U <= k";
    let cfg = format!("{CFG}INVARIANT Inv\n");
    for (label, body, generated, distinct) in [
        ("walk", walk, 5377, 384),
        ("sum", sum, 161, 32),
        ("function", function, 1801, 120),
        ("as deep as supported", &down(30), 31, 31),
    ] {
        Spec::new(&module(body), &cfg).assert_counts(label, generated, distinct);
    }
    // A state that needs more calls leaves the search to the ordinary engine.
    let deep = Spec::new(&module(&down(60)), &cfg);
    deep.assert_declined("too deep", STOPPED, 0);
}

fn down(to: u32) -> String {
    format!(
        "VARIABLES n, m\nRECURSIVE Down(_)\nDown(i) == IF i = 0 THEN 0 ELSE Down(i - 1)\nInit == n = 0 /\\ m = 0\nNext == n < {to} /\\ n' = n + 1 /\\ m' = Down(n)\nInv == Down(n) = 0"
    )
}

/// The relation is compiled for the first 64 initial states. Later ones can
/// have values of their own.
#[test]
fn many_initial_states_can_need_other_types_than_the_first() {
    for (last, generated) in [(60, 60), (64, 64), (70, 70), (99, 128)] {
        let body = format!(
            "VARIABLES x, y\nInit == x \\in 1..{last} /\\ y = IF x > 70 THEN \"late\" ELSE \"early\"\nNext == y = \"late\" /\\ y' = \"early\" /\\ x' = x\nInv == x > 0 /\\ (y = \"late\" => x > 70)"
        );
        let spec = Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"));
        spec.assert_counts(&format!("{last} initial states"), generated, generated);
    }
}

/// Three nodes that `SYMMETRY` makes interchangeable.
fn symmetric(body: &str, symmetry: bool) -> Spec {
    let body = format!("CONSTANTS P, n1, n2, n3, None\nSym == Permutations(P)\n{body}");
    let constants =
        "CONSTANTS\nn1 = n1\nn2 = n2\nn3 = n3\nNone = None\nP = {n1, n2, n3}\nINVARIANT Inv\n";
    let symmetry = if symmetry { "SYMMETRY Sym\n" } else { "" };
    Spec::new(&module(&body), &format!("{CFG}{constants}{symmetry}"))
}

#[test]
fn symmetric_states_are_counted_once() {
    let choice = |guard: &str| {
        format!(
            "VARIABLES h, w\nInit == h = None /\\ w = {{}}\nNext == (\\E p \\in P : {guard} /\\ w' = w \\cup {{p}} /\\ UNCHANGED h) \\/ (w # {{}} /\\ h' = (CHOOSE p \\in w : TRUE) /\\ w' = {{}})\nInv == TRUE"
        )
    };
    for (label, body, generated, distinct) in [
        (
            "set of all nodes",
            "VARIABLES h\nQ == {n1, n2, n3}\nInit == h = [p \\in Q |-> 0]\nNext == \\E p \\in Q : h[p] < 2 /\\ h' = [h EXCEPT ![p] = @ + 1]\nInv == h \\in [P -> 0..2]",
            21,
            10,
        ),
        (
            "set of records",
            "VARIABLES m\nInit == m = {}\nNext == \\E p, q \\in P : p # q /\\ Cardinality(m) < 3 /\\ m' = m \\cup {[from |-> p, to |-> q]}\nInv == \\A x \\in m : x.from # x.to",
            37,
            10,
        ),
        (
            "function of functions",
            "VARIABLES f\nInit == f = [p \\in P |-> [q \\in P |-> FALSE]]\nNext == \\E p, q \\in P : f' = [f EXCEPT ![p][q] = ~@]\nInv == TRUE",
            937,
            104,
        ),
        (
            "set of sets",
            "VARIABLES s\nInit == s = {}\nNext == \\E q \\in SUBSET P : s' = (IF q \\in s THEN s \\ {q} ELSE s \\cup {q})\nInv == TRUE",
            641,
            80,
        ),
        (
            "tuple",
            "VARIABLES t\nInit == t = <<None, None, 0>>\nNext == (\\E p \\in P, i \\in 1..2 : t' = [t EXCEPT ![i] = p]) \\/ (t[1] = t[2] /\\ t' = [t EXCEPT ![3] = 1 - @])\nInv == TRUE",
            65,
            10,
        ),
        (
            "node or model value",
            "VARIABLES f\nInit == f = [p \\in P |-> None]\nNext == \\E p, q \\in P : f[p] = None /\\ f' = [f EXCEPT ![p] = q]\nInv == TRUE",
            40,
            16,
        ),
        (
            "uneven initial state",
            "VARIABLES f\nInit == f = [p \\in P |-> IF p = n1 THEN 1 ELSE 0]\nNext == \\E p \\in P : f[p] < 2 /\\ f' = [f EXCEPT ![p] = @ + 1]\nInv == TRUE",
            18,
            9,
        ),
        ("the only choice", &choice("Cardinality(w) < 1"), 10, 5),
    ] {
        symmetric(body, true).assert_counts(label, generated, distinct);
    }
}

/// What TLC counts then depends on the order in which it finds the states.
#[test]
fn a_specification_that_tells_symmetric_values_apart_is_declined() {
    let next = |step: &str| {
        format!(
            "VARIABLES h, w\nIsFirst(p) == p = n1\nApply(Op(_), p) == Op(p)\nNamed(p) == Apply(IsFirst, p)\nF == CHOOSE p \\in P : TRUE\nInit == h = None /\\ w = {{}}\nNext == (\\E p \\in P : w' = w \\cup {{p}} /\\ UNCHANGED h) \\/ ({step})\nInv == TRUE"
        )
    };
    let uneven = "not treated alike";
    for (step, reason, generated) in [
        ("F \\in w /\\ h' = F /\\ w' = {}", uneven, 37),
        ("n1 \\in w /\\ h' = None /\\ w' = {n1}", uneven, 0),
        (
            "(\\E p \\in w : Apply(IsFirst, p)) /\\ h' = None /\\ w' = {}",
            uneven,
            0,
        ),
        (
            "(\\E p \\in w : Named(p)) /\\ h' = None /\\ w' = {}",
            uneven,
            0,
        ),
        (
            "w # {} /\\ h' = (CHOOSE p \\in w : TRUE) /\\ w' = {}",
            STOPPED,
            39,
        ),
    ] {
        symmetric(&next(step), true).assert_declined(step, reason, 0);
        let plain = symmetric(&next(step), false).run("only", "1");
        assert_eq!(plain.0, Some(0), "{step} without symmetry\n{}", plain.1);
        if generated > 0 {
            let counted = symmetric(&next(step), true).run("", "1").1;
            let expected = format!("{generated} states generated");
            assert!(counted.contains(&expected), "{step}\n{counted}");
        }
    }
}

/// An operator given as an argument reads what it reads when it is called.
#[test]
fn operators_as_arguments_keep_what_they_read() {
    let body = |next: &str| {
        format!(
            "VARIABLES x, y\nApply(F(_), v) == F(v)\nLater(z) == x' + z\nNow(z) == x + z\nD == Apply(Later, 0)\nInit == x = 0 /\\ y = 0\nNext == {next}\nInv == Apply(Now, 0) = x"
        )
    };
    let cfg = format!("{CFG}INVARIANT Inv\n");
    for next in [
        "LET d == Apply(Later, 0) IN (x' = 0 /\\ y' = d) \\/ (x' = 1 /\\ y' = d)",
        "(x' = 0 /\\ y' = D) \\/ (x' = 1 /\\ y' = D)",
        "(x' = 1 - Apply(Now, 0) /\\ y' = D) \\/ (x' = Apply(Now, 0) /\\ y' = D)",
    ] {
        Spec::new(&module(&body(next)), &cfg).assert_counts(next, 5, 2);
    }
}

/// TLC goes through the nodes in an order of its own, so an error that it meets
/// for one of them can be hidden for another.
#[test]
fn an_error_that_depends_on_the_order_of_symmetric_values_is_declined() {
    for safe in [
        "\\E p \\in P : IF p = v THEN TRUE ELSE [q \\in {v} |-> TRUE][p]",
        "~(\\A p \\in P : IF p = v THEN FALSE ELSE [q \\in {v} |-> TRUE][p])",
        "[p \\in P |-> IF p = v THEN 1 ELSE \"s\"] # [p \\in P |-> 2]",
    ] {
        let body = format!(
            "VARIABLE x\nSafe(v) == {safe}\nInit == x = CHOOSE p \\in P : p # (CHOOSE q \\in P : TRUE)\nNext == UNCHANGED x\nInv == Safe(x)"
        );
        symmetric(&body, true).assert_declined(safe, "not treated alike", 75);
    }
}

#[test]
fn only_calls_count_towards_the_depth_of_recursion() {
    let body = |to: u32| {
        format!(
            "VARIABLES n, flag\nRECURSIVE Down(_)\nDown(i) == IF i = 0 THEN 0 ELSE IF flag THEN IF flag THEN Down(i - 1) ELSE 1 ELSE 1\nInit == n \\in 0..{to} /\\ flag = TRUE\nNext == UNCHANGED <<n, flag>>\nInv == Down(n) = 0"
        )
    };
    let cfg = format!("{CFG}INVARIANT Inv\n");
    Spec::new(&module(&body(20)), &cfg).assert_counts("20 calls", 42, 21);
}

/// `{}` and `[f : {}]` are equal, but TLC converts an item only for the second.
#[test]
fn equal_sets_that_convert_different_items_are_told_apart() {
    for (set, test) in [
        ("IF v = 1 THEN {} ELSE [f : {}]", "1 \\notin F(x)"),
        ("IF v = 2 THEN {} ELSE [f : {}]", "1 \\notin F(x)"),
        (
            "IF v = 1 THEN <<{}>> ELSE <<[f : {}]>>",
            "1 \\notin F(x)[1]",
        ),
        ("IF v = x THEN {} ELSE [f : {}]", "1 \\notin F(1)"),
    ] {
        let body =
            format!("VARIABLE x\nF(v) == {set}\nInit == x = 1\nNext == x' = 3 - x\nInv == {test}");
        let spec = Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"));
        spec.assert_declined(set, "", 75);
    }
    let body = "VARIABLE x\nFirst == CHOOSE p \\in P : TRUE\nF(v) == IF v = First THEN {} ELSE [f : {}]\nInit == x = CHOOSE p \\in P : p # First\nNext == UNCHANGED x\nInv == 1 \\notin F(x)";
    symmetric(body, true).assert_declined("symmetric", "", 75);
}

/// The same where the set is part of another value.
#[test]
fn a_nested_set_keeps_the_items_it_converts() {
    for (init, safe) in [
        ("x = <<1, [f : {}]>>", "t[1] \\in 1..2 /\\ 1 \\notin t[2]"),
        (
            "x = [a |-> 1, b |-> [f : {}]]",
            "t.a \\in 1..2 /\\ 1 \\notin t.b",
        ),
        (
            "x = <<1, <<[f : {}]>>>>",
            "t[1] \\in 1..2 /\\ 1 \\notin t[2][1]",
        ),
        (
            "x \\in {<<1, [f : {}]>>, <<2, {}>>}",
            "t[1] \\in 1..2 /\\ 1 \\notin t[2]",
        ),
    ] {
        let body = format!(
            "VARIABLE x\nSafe(t) == {safe}\nInit == {init}\nNext == UNCHANGED x\nInv == Safe(x)"
        );
        let spec = Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"));
        spec.assert_declined(init, "", 75);
    }
    let body = "VARIABLE x\nSafe(t) == t[1] \\in P /\\ 1 \\notin t[2]\nInit == \\E p \\in P : x = <<p, [f : {}]>>\nNext == UNCHANGED x\nInv == Safe(x)";
    symmetric(body, true).assert_declined("symmetric", "", 75);
}

/// The same where the set is an element, or a part of one.
#[test]
fn an_element_keeps_the_items_it_converts() {
    for (first, second, test) in [
        ("{{}}", "{[f : {}]}", "\\A s \\in x : 1 \\notin s"),
        (
            "{<<{}>>}",
            "{<<[f : {}]>>}",
            "\\A s \\in x : 1 \\notin s[1]",
        ),
        (
            "<<{{}}>>",
            "<<{[f : {}]}>>",
            "\\A s \\in x[1] : 1 \\notin s",
        ),
    ] {
        let init = |rest: &str| format!("Init == x = {first} /\\ done = FALSE{rest}");
        let next = |rest: &str| format!("Next == x' = {second} /\\ done' = TRUE{rest}");
        let plain = format!(
            "VARIABLES x, done\n{}\n{}\nInv == {test}",
            init(""),
            next("")
        );
        let ordinary = Spec::new(&module(&plain), &format!("{CFG}INVARIANT Inv\n"));
        let (code, out) = ordinary.run("off", "1");
        assert!(matches!(code, Some(75 | 76)), "{second}\n{out}");
        assert_eq!(ordinary.run("", "1"), (code, out), "{second}");
        assert_eq!(ordinary.run("only", "1").0, Some(3), "{second}");
        let even = format!(
            "VARIABLES x, done, p\n{}\n{}\nInv == {test}",
            init(" /\\ p \\in P"),
            next(" /\\ UNCHANGED p")
        );
        assert_eq!(
            symmetric(&even, true).run("only", "1").0,
            Some(3),
            "{second}"
        );
    }
}

/// TLC lists a filter when a state gets it, and converts items until then.
#[test]
fn a_filter_in_an_argument_converts_items() {
    for (argument, test) in [
        ("<<{r \\in [f : {1}] : FALSE}>>", "1 \\notin z[1]"),
        ("[a |-> {r \\in [f : {1}] : FALSE}]", "1 \\notin z.a"),
        ("<<[f : {1}] \\ {[f |-> 1]}>>", "1 \\notin z[1]"),
    ] {
        let body = format!(
            "VARIABLE x\nSafe(z) == x \\in 1..2 /\\ {test}\nInit == x = 1\nNext == x' = 3 - x\nInv == Safe({argument})"
        );
        let spec = Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"));
        spec.assert_declined(argument, "", 75);
    }
}

/// Equal sets that are made in other ways test an item in other ways too.
#[test]
fn a_choice_of_sets_that_convert_items_is_declined() {
    let union = "([d : {0}, aa : {0}] \\cup [d : {1}, aa : {0}])";
    let whole = "[d : {0, 1}, aa : {0}]";
    let item = "[d |-> \"s\", bb |-> 0]";
    for (one, other) in [(union, whole), (whole, union)] {
        let set = format!("IF v = 1 THEN {one} ELSE {other}");
        for test in [
            format!("{item} \\notin F(x)"),
            format!("{item} \\notin (LET v == x IN {set})"),
        ] {
            let body = format!(
                "VARIABLE x\nF(v) == {set}\nInit == x = 1\nNext == x' = 3 - x\nInv == {test}"
            );
            let spec = Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"));
            spec.assert_declined(&test, "", 75);
        }
    }
    let body = "VARIABLE x\nF(v) == IF v = 1 THEN [k \\in {{}} |-> 1] ELSE [k \\in {[f : {}]} |-> 2]\nInit == x = 1\nNext == x' = 3 - x\nInv == \\A s \\in DOMAIN F(x) : 1 \\notin s";
    let spec = Spec::new(&module(body), &format!("{CFG}INVARIANT Inv\n"));
    spec.assert_declined("domain", "", 75);
}

/// TLC compares functions key by key, and stops at the first difference.
#[test]
fn a_comparison_that_fails_for_some_symmetric_states_is_declined() {
    let one = "[p \\in P |-> <<p = x, \"s\">>]";
    let other = "[p \\in P |-> <<FALSE, 1>>]";
    for test in [
        format!("{one} \\notin {{{other}}}"),
        format!("{one} # {other}"),
        format!("\\A f \\in {{{other}}} : f # {one}"),
    ] {
        let body = format!(
            "VARIABLE x\nFirst == CHOOSE p \\in P : TRUE\nInit == x = CHOOSE p \\in P : p # First\nNext == UNCHANGED x\nInv == {test}"
        );
        symmetric(&body, true).assert_declined(&test, "", 75);
    }
}

#[test]
fn function_keys_that_convert_items_are_declined() {
    let body = "VARIABLES x, y\nF(v) == IF v = 1 THEN [k \\in {{}} |-> y] ELSE [k \\in {[f : {}]} |-> y + 1]\nInit == x = 1 /\\ y = 0\nNext == x' = 3 - x /\\ y' = 1 - y\nInv == \\A s \\in DOMAIN F(x) : 1 \\notin s";
    let spec = Spec::new(&module(body), &format!("{CFG}INVARIANT Inv\n"));
    spec.assert_declined("state-dependent values", "", 75);
}

/// Counts come from TLC.
#[test]
fn values_that_change_shape_are_checked() {
    for (body, generated, distinct) in [
        (
            r"VARIABLE q
Init == q = <<>>
Next == \/ \E i \in 1..2 : Len(q) < 3 /\ q' = Append(q, i)
        \/ q # <<>> /\ q' = Tail(q)",
            29,
            15,
        ),
        (
            r"VARIABLE q
Init == q = <<1>>
Next == \/ Len(q) < 3 /\ q' = q \o <<Len(q)>>
        \/ Len(q) > 1 /\ q' = SubSeq(q, 2, Len(q))
        \/ q' = SelectSeq(q, LAMBDA v : v # 1)",
            39,
            16,
        ),
        (
            r#"VARIABLE f
Init == f = <<>>
Next == \/ \E k \in {"a", "b"}, v \in 0..1 : f' = (k :> v) @@ f
        \/ \E k \in DOMAIN f : f' = [j \in DOMAIN f \ {k} |-> f[j]]"#,
            49,
            9,
        ),
        // A number, a string or a tuple.
        (
            r#"VARIABLES k, x
Init == k = 0 /\ x = "none"
Next == \/ k = 0 /\ k' = 1 /\ x' \in 0..30
        \/ k = 1 /\ k' = 2 /\ x' = <<k, 3>>
        \/ k = 2 /\ k' = 1 /\ x' = x[1]
        \/ k = 1 /\ x = 2 /\ k' = 0 /\ x' = "none""#,
            65,
            33,
        ),
        (
            r#"VARIABLE m
Init == m = [kind |-> "none"]
Next == \/ m.kind = "none" /\ \E i \in 0..40 : m' = [kind |-> "some", value |-> i]
        \/ m.kind = "some" /\ m.value > 2 /\ m' = [m EXCEPT !.value = @ - 1]
        \/ m.kind = "some" /\ m' = [kind |-> "none"]"#,
            121,
            42,
        ),
        // The length is tested before `Append`, which keeps the type short.
        (
            r"VARIABLES p, q
Init == p = <<>> /\ q = [i \in 1..2 |-> <<>>]
Next == \/ \E i \in 1..2 : Len(q[i]) < 2 /\ q' = [q EXCEPT ![i] = Append(@, i)] /\ UNCHANGED p
        \/ \E i \in DOMAIN q : q[i] # <<>> /\ p = <<>> /\ p' = q[i] /\ q' = [q EXCEPT ![i] = Tail(@)]
        \/ p # <<>> /\ p' = <<>> /\ UNCHANGED q",
            93,
            39,
        ),
    ] {
        Spec::new(&module(body), CFG).assert_counts(body, generated, distinct);
    }
}

/// A function over `1..Len(q)` is a sequence. The types of one branch must not
/// undo those that another one needs, which lost its successors.
#[test]
fn functions_over_a_changing_domain_are_checked() {
    for (body, generated, distinct) in [
        (
            r"VARIABLES q, n
Init == q = <<>> /\ n = 0
Next == \/ n < 2 /\ n' = n + 1 /\ q' = [i \in 1..Len(q) |-> i + n]
        \/ q' = <<0>> /\ UNCHANGED n
        \/ q' = Append([i \in DOMAIN q |-> 3], 1) /\ Len(q) < 2 /\ UNCHANGED n",
            35,
            15,
        ),
        (
            r"VARIABLES q, n
Init == q = <<>> /\ n = 0
Next == \/ n < 2 /\ q' = [i \in 1..Len(q) |-> i] /\ n' = n + 1
        \/ q' = <<0>> /\ UNCHANGED n",
            14,
            8,
        ),
        (
            r"VARIABLE f
Init == f = <<>>
Next == \/ f' = <<0>>
        \/ f' = [i \in {j \in {1} : f # <<>>} |-> 7]",
            7,
            3,
        ),
    ] {
        Spec::new(&module(body), CFG).assert_counts(body, generated, distinct);
    }
}

/// A sequence, a function that gets its key later, and a value that is a string
/// before it is a number.
fn changing(inv: &str) -> Spec {
    let body = format!(
        r#"VARIABLES q, f, o
Init == q = <<>> /\ f = <<>> /\ o = "none"
Next == \/ Len(q) < 2 /\ q' = Append(q, Len(q)) /\ UNCHANGED <<f, o>>
        \/ f = <<>> /\ f' = ("a" :> 1) @@ f /\ UNCHANGED <<q, o>>
        \/ Len(q) = 2 /\ o' = Len(q) /\ UNCHANGED <<q, f>>
Inv == {inv}"#
    );
    Spec::new(&module(&body), &format!("{CFG}INVARIANT Inv\n"))
}

#[test]
fn values_that_change_shape_can_be_read() {
    for inv in [
        r"Len(q) < 3 /\ \A i \in DOMAIN q : q[i] = i - 1",
        r#"DOMAIN f \subseteq {"a"} /\ (f # <<>> => f["a"] = 1)"#,
        r"q = <<>> \/ Head(q) = 0",
        r"Len(q) = Cardinality(DOMAIN q)",
        r"SelectSeq(q, LAMBDA v : v > 0) \in {<<>>, <<1>>}",
        r"q \in Seq(0..1)",
        r"[i \in DOMAIN q |-> q[i] + 1] \in {<<>>, <<1>>, <<1, 2>>}",
    ] {
        changing(inv).assert_counts(inv, 13, 8);
    }
}

/// TLC stops at each of these.
#[test]
fn an_error_in_a_value_that_changes_shape_is_never_hidden() {
    for inv in [
        r"Head(q) \in 0..1",
        r"Len(Tail(q)) < 2",
        r"q[1] = 0",
        r"q[Len(q)] \in 0..1",
        r"q[Len(q) + 1] = 0",
        r#"f["a"] = 1"#,
        r#"f["b"] = 1 \/ TRUE"#,
        r#"[f EXCEPT !["a"] = Head(q)] = f"#,
        r#"q # <<"a">>"#,
        r"o # 2",
        r"o = 2 \/ Len(q) < 2",
        r#"o # "none" => Len(q) = 2"#,
        r"o + 1 > 0",
        r"Len(SubSeq(q, 1, 2)) = 2",
        r"Len(q \o o) < 9",
        r"f.a > 0",
    ] {
        changing(inv).assert_declined(inv, "", 75);
    }
}

/// Each of these was reported as a success once. The ordinary engine and TLC
/// stop with the exit code.
#[test]
fn a_value_out_of_bounds_or_of_another_kind_is_not_hidden() {
    let long = "<<1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1>>";
    let long = format!(
        "Init == x \\in {{<<1>>, {long}}}\nNext == x' = x\nInv == Len(x) = 17 => Len(x \\o x) = 0"
    );
    for (body, code) in [
        // A sequence that gets longer than the table of lengths.
        (
            r"Init == x = <<>>
Next == x' = x \o <<0>>
Inv == Len(x) < 33",
            12,
        ),
        (&long, 12),
        // The length of a sequence that is known to be empty.
        (
            r"F(b) == IF b THEN <<1, 2>> ELSE <<>>
Init == x \in {0, 1}
Next == x' = x
Inv == Len(F(x < 0)) = 2",
            12,
        ),
        // An empty sequence that fails.
        (
            r"Ok(q) == q = <<>>
Init == x \in {0, 1}
Next == x' = x
Inv == Ok(SubSeq(<<>>, 1, 1 \div x))",
            75,
        ),
        // A condition that is tested again after another one.
        (
            r"Init == x \in {<<0, 0>>, <<1, 1>>, <<2, 0>>}
Next == x' = x
Inv == ~((2 \div x[1] = 1) /\ ((x[2] = 1) /\ (2 \div x[1] = 1)))",
            75,
        ),
        // A model value is no set, and TLC does not say that it is not in this.
        (
            r"Init == x = m
Next == x' = x
Inv == ~(x \in SUBSET {1})",
            75,
        ),
        // A sequence and a function of a model value.
        (
            r"Init == x \in {<<<<>>, <<>>>>, <<<<1>>, <<>>>>, <<<<1>>, m :> 1>>}
Next == x' = x
Inv == x[1] = <<1>> => x[1] # x[2]",
            75,
        ),
        // A number in one state and one of two records in the next.
        (
            r"Init == x \in {<<0, [a |-> 1]>>, <<0, [b |-> 2]>>}
Next == x' = <<x[2], x[2]>>
Inv == x[1] = 0",
            75,
        ),
    ] {
        let body = module(&format!("CONSTANT m\nVARIABLE x\n{body}"));
        let cfg = format!("{CFG}CONSTANT m = m\nINVARIANT Inv\n");
        Spec::new(&body, &cfg).assert_declined(&body, "", code);
    }
}

/// TLC compares the images of a state, and with them a sequence and a function
/// of a model value.
#[test]
fn symmetric_functions_of_integers_and_of_model_values_are_declined() {
    let body = r"CONSTANTS m1, m2
VARIABLE g
Sym == Permutations({m1, m2})
Init == g = (m1 :> <<10, 20>>) @@ (m2 :> ((1 :> 10) @@ (m1 :> 20)))
Next == g' = g";
    let cfg = format!("{CFG}CONSTANTS m1 = m1 m2 = m2\nSYMMETRY Sym\n");
    Spec::new(&module(body), &cfg).assert_declined(body, "", 75);
}

/// What `t` holds after its end must not depend on the sequence that it came
/// from.
#[test]
fn a_missing_element_leaves_nothing_behind() {
    let body = r"VARIABLES s, t
Init == s \in {<<>>, <<1, 2>>} /\ t \in {<<0>>, <<1, 0>>, <<1, 2>>}
Next == s' = s /\ IF Len(s) < 2 THEN t' = Append(s, 0) ELSE t' = t";
    Spec::new(&module(body), CFG).assert_counts(body, 12, 6);
}

/// `(a :> 0) @@ (b :> 0)` and `(b :> 0) @@ (a :> 0)` are equal. With one worker
/// the ordinary engine counted both if one state led to them.
#[test]
fn equal_functions_built_in_another_order_are_one_value() {
    let body = r"CONSTANTS n1, n2, P, None
VARIABLES opt, fun, log, cnt, own
Init == opt = [p \in P |-> None] /\ fun = <<>> /\ log = <<>> /\ cnt = 0 /\ own = n1
A == fun' = <<>> /\ log' = Append(log, 0) /\ UNCHANGED <<opt, cnt, own>>
B == \E v \in P : fun' = (v :> Len(log)) @@ fun /\ cnt' = cnt + 1 /\ own' = v /\ UNCHANGED <<opt, log>>
C == \E v \in P : log' = Append(log, 1) /\ fun' = (v :> 0) @@ fun /\ cnt' = cnt + 1 /\ UNCHANGED <<opt, own>>
Next == A \/ B \/ C
Con == cnt < 7 /\ Len(log) < 3";
    let cfg =
        format!("{CFG}CONSTRAINT Con\nCONSTANTS n1 = n1 n2 = n2 P = {{n1, n2}} None = None\n");
    Spec::new(&module(body), &cfg).assert_counts(body, 1546, 309);
}
