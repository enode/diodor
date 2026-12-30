//! Ordinary checker startup controls measured with TLC 1.7.4.

#![cfg(test)]

use std::{fs, process::Command};

const BEHAVIOR: &str = "INIT Init\nNEXT Next\n";
const SIMPLE: &str = "Init == x = 0\nNext == UNCHANGED x";
const CHOICE: &str = r#"Init == x = "0"
Next == IF x = "0" THEN x' = CHOOSE t \in {"v" \o x, "q" \o "Q"} : TRUE ELSE UNCHANGED x
AvoidQ == IF x = "0" THEN TRUE ELSE x # ("q" \o "Q")"#;

fn check(ext: &str, body: &str, config: &str) -> (i32, String) {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("Startup.tla"),
        format!("---- MODULE Startup ----\nEXTENDS {ext}\nVARIABLE x\n{body}\n====\n"),
    )
    .unwrap();
    fs::write(
        directory.path().join("Startup.cfg"),
        format!("{BEHAVIOR}{config}"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
        .current_dir(directory.path())
        .args([
            "-deadlock",
            "-workers",
            "1",
            "-seed",
            "-52",
            "-fp",
            "13",
            "Startup.tla",
        ])
        .output()
        .unwrap();
    (
        output.status.code().unwrap(),
        String::from_utf8(output.stdout).unwrap(),
    )
}

#[test]
fn a_finite_map_interns_all_elements_before_exists_short_circuits() {
    let body = format!(
        r#"Unused == \E y \in {{IF k = 1 THEN "a" \o "1" ELSE "q" \o "Q" : k \in {{1, 2}}}} : TRUE
{CHOICE}"#
    );
    let (exit, out) = check("Sequences", &body, "INVARIANT AvoidQ\n");
    assert_eq!(exit, 12, "{out}");
    assert!(
        out.contains("Invariant AvoidQ is violated") && out.contains("x = \"qQ\""),
        "{out}"
    );
}

#[test]
fn a_record_product_with_a_cartesian_field_folds_before_initial_states() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("RecordUnionEdgeCheck.tla"),
        include_str!("fixtures/RecordUnionEdgeCheck.tla"),
    )
    .unwrap();
    let expected_effects = [r#""d"  1..1"#, r#""s"  [a |-> 0, b |-> <<1, 2>>]"#];
    let mut failures = Vec::new();
    for (invariant, expected_exit) in [
        ("IncompHit", 0),
        ("IncompSkip", 151),
        ("IncompErr", 75),
        ("DiffNamesErr", 75),
        ("RevDeclOrder", 75),
        ("NameFirstMis", 151),
        ("RevIncompSing", 75),
        ("FallbackOnce", 0),
    ] {
        fs::write(
            directory.path().join("main.cfg"),
            format!("{BEHAVIOR}INVARIANT {invariant}\n"),
        )
        .unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(directory.path())
            .args([
                "check",
                "-deadlock",
                "-workers",
                "1",
                "-seed",
                "19",
                "-fp",
                "0",
                "-metadir",
                "m",
                "-config",
                "main.cfg",
                "RecordUnionEdgeCheck.tla",
            ])
            .output()
            .unwrap();
        let exit = output.status.code().unwrap();
        let out = String::from_utf8(output.stdout).unwrap();
        let effects: Vec<_> = out.lines().filter(|line| line.starts_with('"')).collect();
        let startup_end = if expected_exit == 151 {
            format!("Error: The invariant of {invariant} is equal to FALSE")
        } else {
            "Computing initial states...".to_owned()
        };
        let startup_effects = out.split_once(&startup_end).map(|(startup, _)| {
            startup
                .lines()
                .filter(|line| line.starts_with('"'))
                .collect::<Vec<_>>()
        });
        if exit != expected_exit
            || effects != expected_effects
            || startup_effects.as_deref() != Some(expected_effects.as_slice())
        {
            failures.push(format!(
                "{invariant} expected exit {expected_exit}, got {exit}\n{out}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_constant_replacement_interns_before_independent_definitions() {
    let (exit, out) = check(
        "Sequences",
        r#"CONSTANT C
First == "v" \o "0"
Second == "q" \o "Q"
Init == x = "0"
Next == IF x = "0" THEN x' = CHOOSE t \in {First, C} : TRUE ELSE UNCHANGED x
AvoidQ == IF x = "0" THEN TRUE ELSE x # ("q" \o "Q")"#,
        "INVARIANT AvoidQ\nCONSTANT C <- Second\n",
    );
    assert_eq!(exit, 12, "{out}");
    assert!(
        out.contains("Invariant AvoidQ is violated.") && out.contains("x = \"qQ\""),
        "{out}"
    );
    assert_counts(&out, 2, 2, Some(2));
}

#[test]
fn a_view_replacement_keeps_its_definition() {
    let body = format!("Projection == x\nReplacement == 3 + 4\n{SIMPLE}");
    let (exit, out) = check(
        "Integers, Sequences",
        &body,
        "VIEW Projection\nCONSTANT Projection <- Replacement\n",
    );
    assert_eq!(exit, 0, "{out}");
    assert_counts(&out, 2, 1, Some(1));
}

#[test]
fn an_unassigned_constant_reports_its_declared_name() {
    for name in ["K", "Limit"] {
        let body = format!("CONSTANT {name}\nReplacement == 7\nProjection == x\n{SIMPLE}");
        let config = "VIEW Projection\nCONSTANT Projection <- Replacement\n";
        let (exit, out) = check("Integers, Sequences", &body, config);
        assert_eq!(exit, 151, "{out}");
        assert_eq!(
            out.lines().collect::<Vec<_>>(),
            [format!(
                "Error: The constant parameter {name} is not assigned a value by the configuration file."
            )],
            "{out}"
        );

        let config = format!("{config}CONSTANT {name} = 7\n");
        let (exit, out) = check("Integers, Sequences", &body, &config);
        assert_eq!(exit, 0, "{out}");
        assert_counts(&out, 2, 1, Some(1));
    }
}

#[test]
fn constant_replacements_visit_declarations_before_operators() {
    let (exit, out) = check(
        "Sequences, TLC",
        r#"CONSTANT B, A
Before == Print("before", "v" \o "0")
AValue == Print("A-value", "a" \o "A")
BValue == Print("B-value", "b" \o "B")
Init == x = 0
Next == UNCHANGED x"#,
        "CONSTANT B <- BValue A <- AValue\nVIEW AValue\n",
    );
    assert_eq!(exit, 0, "{out}");
    let effects: Vec<_> = out.lines().filter(|line| line.starts_with('"')).collect();
    assert_eq!(
        &effects[..effects.len().min(3)],
        [
            r#""A-value"  "aA""#,
            r#""B-value"  "bB""#,
            r#""before"  "v0""#
        ],
        "{out}"
    );
    assert_counts(&out, 2, 1, Some(1));
}

#[test]
fn a_source_alias_of_a_constant_replacement_folds_at_its_own_slot() {
    let (exit, out) = check(
        "Sequences, TLC",
        r#"CONSTANT C
Before == Print("before", "v" \o "0")
Target == Print("target", "q" \o "Q")
Alias == C
After == PrintT("after")
Init == x = Alias
Next == x' = Target"#,
        "CONSTANT C <- Target\n",
    );
    assert_eq!(exit, 0, "{out}");
    let effects: Vec<_> = out.lines().filter(|line| line.starts_with('"')).collect();
    assert_eq!(
        effects,
        [
            r#""target"  "qQ""#,
            r#""before"  "v0""#,
            r#""target"  "qQ""#,
            r#""after""#
        ],
        "{out}"
    );
}

#[test]
fn an_unselected_pure_replacement_can_remain_lazy() {
    let (exit, out) = check(
        "FiniteSets",
        r"CONSTANT Rank
DefaultRank == [k \in SUBSET {1, 2} |-> Cardinality(k)]
Init == x = Rank[{1}]
Next == UNCHANGED x",
        "CONSTANT Rank <- DefaultRank\n",
    );
    assert_eq!(exit, 0, "{out}");
    assert_counts(&out, 2, 1, Some(1));
}

#[test]
fn a_failed_view_fold_is_evaluated_on_the_first_initial_state() {
    let comparison = "Error: Attempted to compare boolean TRUE with non-boolean:\n1\n";
    for (projection, message) in [
        ("{1, TRUE}", comparison),
        ("<<{1, TRUE}>>", comparison),
        (r"1 \div 0", r"The second argument of \div is 0."),
    ] {
        let body = format!("Log == PrintT(\"fold\")\nProjection == {projection}\n{SIMPLE}");
        let (exit, out) = check("Integers, TLC", &body, "VIEW Projection\n");
        assert_eq!(exit, 75, "{out}");
        assert!(out.contains(message), "{out}");
        assert_eq!(out.matches("\"fold\"\n").count(), 1, "{out}");
        assert_counts(&out, 1, 0, None);
    }
}

#[test]
fn constant_init_is_reported_before_view_after_fold_effects() {
    let (exit, out) = check(
        "Sequences, TLC",
        r#"Log == PrintT("fold")
Projection == "q" \o "Q"
Init == TRUE
Next == UNCHANGED x"#,
        "VIEW Projection\n",
    );
    assert_eq!(exit, 151, "{out}");
    assert!(
        out.contains("\"fold\"\nError: The initial predicate Init cannot be a constant."),
        "{out}"
    );
    assert_eq!(out.matches("\"fold\"\n").count(), 1, "{out}");
    assert!(!out.contains("Computing initial states"), "{out}");
}

fn assert_counts(out: &str, generated: usize, distinct: usize, depth: Option<usize>) {
    assert!(
        out.contains(&format!(
            "{generated} states generated, {distinct} distinct states found, 0 states left on queue."
        )),
        "{out}"
    );
    if let Some(depth) = depth {
        assert!(
            out.contains(&format!(
                "The depth of the complete state graph search is {depth}."
            )),
            "{out}"
        );
    } else {
        assert!(
            !out.contains("The depth of the complete state graph"),
            "{out}"
        );
    }
}

#[test]
fn constructive_implication_counts_overlapping_let_case_branches() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("CycleMultiplicity.tla"),
        include_str!("fixtures/CycleMultiplicity.tla"),
    )
    .unwrap();
    fs::write(
        directory.path().join("run.cfg"),
        format!("{BEHAVIOR}INVARIANT Safe\nCONSTRAINT Keep\n"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
        .current_dir(directory.path())
        .args([
            "check",
            "-deadlock",
            "-workers",
            "1",
            "-seed",
            "-7948654450969468609",
            "-fp",
            "84",
            "-config",
            "run.cfg",
            "CycleMultiplicity.tla",
        ])
        .output()
        .unwrap();
    let out = String::from_utf8(output.stdout).unwrap();
    assert_eq!(output.status.code(), Some(0), "{out}");
    assert_counts(&out, 9, 6, Some(2));
}

#[test]
fn a_cached_string_view_is_rejected_during_startup() {
    for (projection, exit) in [(r#""q" \o "Q""#, 151), ("7", 0)] {
        let body = format!("Projection == {projection}\n{SIMPLE}");
        let (actual, out) = check("Sequences", &body, "VIEW Projection\n");
        assert_eq!(actual, exit, "{out}");
        if exit == 151 {
            assert!(
                out.contains("The view function Projection cannot be a constant."),
                "{out}"
            );
            assert!(!out.contains("Computing initial states"), "{out}");
        }
    }
}

#[test]
fn cached_constant_properties_keep_their_identity_through_factoring() {
    for (property, exit) in [
        (r#"PrintT("once") /\ TRUE"#, 0),
        (r#"(PrintT("once"))"#, 0),
        (r#"PrintT("once") /\ FALSE /\ PrintT("unreachable")"#, 151),
    ] {
        let body = format!("Prop == {property}\n{SIMPLE}");
        let (actual, out) = check("TLC", &body, "PROPERTY Prop\n");
        assert_eq!(actual, exit, "{out}");
        assert_eq!(out.matches("\"once\"\n").count(), 1, "{out}");
        assert!(!out.contains("\"unreachable\""), "{out}");
        if exit == 151 {
            assert!(
                out.contains("The property of Prop is equal to FALSE"),
                "{out}"
            );
        }
    }
}

#[test]
fn a_reached_lazy_domain_is_declined_without_visiting_an_untaken_branch() {
    let map = r#"1 \in {Len("q" \o "Q") : k \in SUBSET {1, 2}}"#;
    let body = format!("Unused == {map}\n{SIMPLE}");
    let (exit, out) = check("Sequences", &body, "");
    assert_eq!(exit, 3, "{out}");
    assert!(out.contains("deferred startup computation"), "{out}");
    let body = format!("Unused == TRUE \\/ ({map})\n{SIMPLE}");
    let (exit, out) = check("Sequences", &body, "");
    assert_eq!(exit, 0, "{out}");
}

#[test]
fn an_order_sensitive_assumption_also_checks_its_domain_eagerness() {
    let body = format!(
        r#"ASSUME \E y \in {{Print(k, "q" \o "Q") : k \in {{1, 2}}}} : TRUE
{SIMPLE}"#
    );
    let (exit, out) = check("Sequences, TLC", &body, "");
    assert_eq!(exit, 3, "{out}");
    assert!(out.contains("deferred startup computation"), "{out}");
}

#[test]
fn an_inconclusive_startup_level_does_not_silently_skip_a_definition() {
    let chain = (1..=65)
        .map(|i| format!("F{i} == F{}", i - 1))
        .collect::<Vec<_>>()
        .join("\n              ");
    let body = format!(
        "Unused == LET F0 == \"q\" \\o \"Q\"\n              {chain}\n          IN F65\n{CHOICE}"
    );
    let (exit, out) = check("Sequences", &body, "INVARIANT AvoidQ\n");
    assert_eq!(exit, 3, "{out}");
    assert!(
        out.contains("startup definition Startup!Unused")
            && out.contains("could not establish level"),
        "{out}"
    );
}

#[test]
fn an_unused_stateful_let_definition_can_change_native_startup_eligibility() {
    let body = format!(
        r#"Unused == LET Ignore == x IN "q" \o "Q"
{CHOICE}"#
    );
    let (exit, out) = check("Sequences", &body, "INVARIANT AvoidQ\n");
    assert_eq!(exit, 3, "{out}");
    assert!(
        out.contains("startup definition Startup!Unused") && out.contains("state reference"),
        "{out}"
    );
}

#[test]
fn an_eager_finite_function_interns_before_search() {
    let body = format!(
        r#"Unused == [k \in {{1, 2}} |-> "q" \o "Q"]
{CHOICE}"#
    );
    let (exit, out) = check("Sequences", &body, "INVARIANT AvoidQ\n");
    assert_eq!(exit, 12, "{out}");
    assert!(
        out.contains("Invariant AvoidQ is violated") && out.contains("x = \"qQ\""),
        "{out}"
    );
}

#[test]
fn an_indexed_function_can_remain_lazy_in_native_startup() {
    let body = format!(
        r#"Unused == [k \in {{1, 2}} |-> IF k = 1 THEN "a" \o "1" ELSE "q" \o "Q"][1]
{CHOICE}"#
    );
    let (exit, out) = check("Sequences", &body, "INVARIANT AvoidQ\n");
    assert_eq!(exit, 3, "{out}");
    assert!(out.contains("deferred startup computation"), "{out}");
}

#[test]
fn a_recursive_sum_reads_its_arguments_in_definition_order() {
    const SUM: &str = "RECURSIVE Sum(_, _)
Sum(f, S) == IF S = {} THEN 0 ELSE LET e == CHOOSE e \\in S : TRUE IN f[e] + Sum(f, S \\ {e})
Next == UNCHANGED x";
    // The function is never read, so the string it would build gets no rank.
    let body = format!(
        r#"{SUM}
Init == x = "0"
Inv == /\ Sum(Print("q" \o x, <<1>>), {{}}) = 0
       /\ (CHOOSE t \in {{"v" \o x, "q" \o x}} : TRUE) = "v0""#
    );
    let (exit, out) = check("Integers, Sequences, TLC", &body, "INVARIANT Inv\n");
    assert_eq!(exit, 0, "{out}");
    assert!(!out.contains("q0"), "{out}");
    // Only the summed keys are evaluated, once each, and a printed set stays printed.
    let body = format!(
        r"{SUM}
Init == x = 0
Inv == /\ LET D == Print(x + 7, {{1}}) IN Sum(<<1>>, D) = 1
       /\ Sum([i \in 1..5 |-> IF PrintT(i + 20) THEN i + x ELSE 0], {{1, 3}}) = 4"
    );
    let (exit, out) = check("Integers, TLC", &body, "INVARIANT Inv\n");
    assert_eq!(exit, 0, "{out}");
    let printed: Vec<_> = out
        .lines()
        .filter(|line| ["7", "21", "22", "23"].iter().any(|n| line.starts_with(n)))
        .collect();
    assert_eq!(printed, ["7  {1}", "21", "23"], "{out}");
}

#[test]
fn a_recursive_sum_with_the_recursion_on_the_left_reads_the_last_key_first() {
    let body = r#"RECURSIVE Sum(_, _)
Sum(f, S) == IF S = {} THEN 0 ELSE LET e == CHOOSE e \in S : TRUE IN Sum(f, S \ {e}) + f[e]
Name(i) == IF i = 1 THEN "a" ELSE "b"
Init == x = "0"
Next == UNCHANGED x
Inv == /\ Sum([i \in 1..2 |-> IF PrintT(Name(i) \o x) THEN i ELSE 0], {1, 2}) = 3
       /\ (CHOOSE t \in {"a" \o x, "b" \o x} : TRUE) = "b0""#;
    let (exit, out) = check("Integers, Sequences, TLC", body, "INVARIANT Inv\n");
    assert_eq!(exit, 0, "{out}");
    assert!(
        out.find("\"b0\"").unwrap() < out.find("\"a0\"").unwrap(),
        "{out}"
    );
}

#[test]
fn a_recursive_sum_over_a_huge_interval_reaches_the_work_limit() {
    let body = r"RECURSIVE Sum(_, _)
Sum(f, S) == IF S = {} THEN 0 ELSE LET e == CHOOSE e \in S : TRUE IN f[e] + Sum(f, S \ {e})
Init == x = 1000000000
Next == UNCHANGED x
Inv == Sum([i \in 1..x |-> IF i > 0 THEN 0 ELSE 1], 1..x) = 0";
    let (exit, out) = check("Integers", body, "INVARIANT Inv\n");
    assert_eq!(exit, 4, "{out}");
    assert!(out.contains("evaluation work limit reached"), "{out}");
}
