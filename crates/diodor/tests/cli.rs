//! End-to-end checks for the checker CLI and native output.

#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use diodor::provider::{Action, State};
use diodor::{Command as CliCommand, InputFile, RunError, execute, parse_args};
use diodor_search::Edge;
use diodor_values::Native;

fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_diodor"))
        .args(args)
        .output()
        .expect("run diodor")
}

fn assert_failure(output: &Output, status: i32, diagnostic: &str) {
    assert_eq!(output.status.code(), Some(status), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(diagnostic),
        "{output:?}"
    );
}

#[test]
fn help_describes_both_invocations() {
    for args in [&["--help"][..], &["check", "--help"]] {
        let output = invoke(args);
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        let help = String::from_utf8(output.stdout).expect("UTF-8 help");
        for expected in [
            "diodor check",
            "diodor [",
            "-workers",
            "-config",
            "-deadlock",
            "case-insensitive auto",
            "2147483647",
            "root path with its extension replaced",
            "module's directory if missing",
            "safety",
        ] {
            assert!(help.contains(expected), "missing {expected:?} in {help:?}");
        }
    }
}

#[test]
fn malformed_arguments_fail_before_accessing_inputs() {
    for (args, diagnostic) in [
        (&[][..], "root module"),
        (&["check", "-workers", "0", "Missing.tla"][..], "-workers"),
        (&["-workers", "2147483648", "Missing.tla"][..], "-workers"),
        (&["-coverage", "2147483648", "Missing.tla"][..], "-coverage"),
        (&["-config", "-deadlock", "Missing.tla"][..], "-config"),
        (&["-dump", "", "Missing.tla"][..], "-dump"),
        (&["-metadir", "-config", "Missing.tla"][..], "-metadir"),
        (&["-fp", "-seed", "1", "Missing.tla"][..], "-fp"),
        (&["-Xmx1g", "Missing.tla"][..], "-Xmx1g"),
        (&["-lncheck", "default", "Missing.tla"][..], "-lncheck"),
        (&["-lncheck", "seqfinal", "Missing.tla"][..], "-lncheck"),
        (&["-lncheck", "none", "Missing.tla"][..], "-lncheck"),
        (&["Missing.tla", "Another.tla"][..], "Another.tla"),
    ] {
        assert_failure(&invoke(args), 2, diagnostic);
    }
}

#[test]
fn missing_input_is_an_io_failure() {
    let output = invoke(&["check", "nonexistent-cli-test-directory/Model.tla"]);
    assert_failure(&output, 1, "nonexistent-cli-test-directory/Model.tla");
}

#[test]
fn plain_dump_contains_only_admitted_concrete_states_in_discovery_order() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r#"---- MODULE Model ----
EXTENDS Integers
VARIABLES x, y
Init == /\ x \in {0, 1}
        /\ y = [key |-> <<"a", "b">>]
Next == /\ x' \in {x, x + 2}
        /\ UNCHANGED y
Inside == x < 3
====
"#,
    );
    dir.write("Model.cfg", "INIT Init NEXT Next CONSTRAINT Inside");
    dir.write("dump folder/keep", "");
    let relative = "dump folder/graph.snapshot";
    let absolute = dir.0.join("absolute.dump");
    for (workers, path) in [("1", relative), ("8", absolute.to_str().unwrap())] {
        let output = dir.invoke(&["-workers", workers, "-dump", path, "Model"]);
        assert!(output.stderr.is_empty(), "{output:?}");
        checked(output, 0, "3 distinct states found");
    }
    let serial = fs::read(dir.0.join("dump folder/graph.snapshot.dump")).unwrap();
    assert_eq!(serial, fs::read(absolute).unwrap());
    let dump = String::from_utf8(serial).unwrap();
    assert!(dump.starts_with("State 1:\n"), "{dump}");
    assert_eq!(dump.matches("State ").count(), 3, "{dump}");
    for x in 0..3 {
        assert!(dump.contains(&format!("/\\ x = {x}\n")), "{dump}");
    }
    assert_eq!(
        dump.matches(r#"/\ y = [key |-> <<"a", "b">>]"#).count(),
        3,
        "{dump}"
    );
}

#[test]
fn dump_write_failure_is_reported_on_stderr_and_exits_unsuccessfully() {
    let dir = Fixture::new();
    let output = dir.invoke(&["-dump", "missing/failure.dump", "Model"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("missing/failure.dump"),
        "{output:?}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains("No error has been found"),
        "{output:?}"
    );
}

#[test]
fn dump_write_failure_preserves_its_error_class_and_resolved_path() {
    let dir = Fixture::new();
    let destination = dir.0.join("missing/graph.snapshot");
    let command = parse_args([
        Path::new("-dump"),
        destination.as_path(),
        dir.0.join("Model.tla").as_path(),
    ])
    .expect("decode dump request");
    let error = execute(command, &mut Vec::new()).expect_err("missing dump directory");
    assert_eq!(error.exit_code(), 1);
    let RunError::Dump { path, source } = error else {
        panic!("expected a dump error, got {error:?}");
    };
    assert_eq!(path, dir.0.join("missing/graph.snapshot.dump"));
    assert_eq!(source.kind(), std::io::ErrorKind::NotFound);
}

#[test]
fn dump_wraps_long_values_and_preserves_the_search_violation() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r#"---- MODULE Model ----
VARIABLE x
Init == x = <<>>
Next == x' = <<"first contains , and >>", "second contains \",", "a third string longer than the remaining width">>
Safe == x = <<>>
====
"#,
    );
    dir.write("Model.cfg", "INIT Init NEXT Next INVARIANT Safe");
    let output = dir.invoke(&["-dump", "graph", "Model"]);
    assert!(output.stderr.is_empty(), "{output:?}");
    checked(output, 12, "Error: Invariant Safe is violated.");
    let output = dir.invoke(&["-dump", "missing/failure.dump", "Model"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("missing/failure.dump"),
        "{output:?}"
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Error: Invariant Safe is violated."),
        "{output:?}"
    );
    let dump = fs::read_to_string(dir.0.join("graph.dump")).unwrap();
    assert_eq!(
        dump,
        r#"State 1:
x = <<>>

State 2:
x = << "first contains , and >>",
   "second contains \",",
   "a third string longer than the remaining width" >>

"#
    );
}

#[test]
fn requested_coverage_never_falls_back_to_an_uninstrumented_check() {
    let dir = Fixture::new();
    for (workers, interval) in [("1", "0"), ("1", "1"), ("8", "1")] {
        let output = dir.invoke(&["-workers", workers, "-coverage", interval, "Model"]);
        assert!(output.stderr.is_empty(), "{output:?}");
        let stdout = checked(output, 3, "Error: unsupported: -coverage");
        assert!(!stdout.contains("No error has been found"), "{stdout}");
    }
    let stdout = checked(dir.invoke(&["Model"]), 0, "No error has been found");
    assert!(!stdout.contains("The coverage statistics"), "{stdout}");
}

#[test]
fn terminal_counts_are_decimal_tokens_the_shell_driver_matches() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x + 1
Inside == x <= 1000
====
",
    );
    dir.write("Model.cfg", "INIT Init NEXT Next CONSTRAINT Inside");
    let output = dir.invoke(&["Model"]);
    assert!(output.stderr.is_empty(), "{output:?}");
    checked(
        output,
        0,
        "1002 states generated, 1001 distinct states found, 0 states left on queue.",
    );
}

#[test]
fn fresh_models_run_through_both_entry_points() {
    let dir = Fixture::new();
    for args in [
        &["check", "Model"][..],
        &["-workers", "auto", "Model.tla", "-config", "Model.cfg"],
    ] {
        let output = checked(
            dir.invoke(args),
            0,
            "Model checking completed. No error has been found.",
        );
        assert!(
            output.contains("3 states generated, 2 distinct states found, 0 states left on queue.")
        );
        assert!(output.contains("The depth of the complete state graph search is 2."));
        let finished = output.lines().last().expect("completion line");
        let (_, time) = finished
            .split_once(" at (")
            .expect("completion time delimiter");
        let utc = time.strip_suffix(')').expect("closing parenthesis");
        assert_eq!(utc.len(), 19, "expected a UTC timestamp through seconds");
        let (date_str, time_str) = utc.split_once(' ').expect("date and time");
        let d: Vec<u32> = date_str
            .split('-')
            .map(|p| p.parse().expect("numeric date part"))
            .collect();
        let t: Vec<u32> = time_str
            .split(':')
            .map(|p| p.parse().expect("numeric time part"))
            .collect();
        assert_eq!(d.len(), 3);
        assert_eq!(t.len(), 3);
        assert!((1970..=9999).contains(&d[0]));
        assert!((1..=12).contains(&d[1]));
        assert!((1..=31).contains(&d[2]));
        assert!(t[0] <= 23 && t[1] <= 59 && t[2] <= 59);
    }
    assert_failure(
        &dir.invoke(&["Model.tla", "-config", "Absent.cfg"]),
        1,
        "Absent.cfg",
    );
}

fn checked(output: Output, status: i32, diagnostic: &str) -> String {
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        output.status.code(),
        Some(status),
        "{stdout}\n{:?}",
        output.stderr
    );
    assert!(
        stdout.contains(diagnostic),
        "missing {diagnostic:?} in {stdout}"
    );
    stdout
}

const MODEL: &str = r#"---- MODULE Model ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Selected == Init
Sibling == Init
Cwd == x = 1
Retried == Init
Absolute == Init
First == x = 0 /\ x' = 1
Second == x = 0 /\ x' = 2
Next == IF x = 0 THEN First ELSE UNCHANGED x
Branching == First \/ Second \/ (x # 0 /\ UNCHANGED x)
Safe == x < 2
Fail == x = 0
Other == x = 0
Positive == x > 0
ActionOK == [][x' = 0]_x
Filter == x = 0
FilterEdge == x' = 0
NoEdge == x = 8 /\ UNCHANGED x
Boom == Assert(FALSE, "live assertion") /\ UNCHANGED x
InitBoom == Assert(FALSE, "live initial assertion") /\ x = 0
Partial == x = 0
FalseConstant == 1 = 2
Liveness == <>Positive
Spec == Init /\ [][Next]_x /\ WF_x(Next)
====
"#;

#[test]
fn checks_native_failure_classes_and_terminal_field_presence() {
    let dir = Fixture::new();
    for (behavior, status, diagnostic, counts, depth) in [
        (
            "INIT Init NEXT Next INVARIANT Positive",
            12,
            "Invariant Positive is violated by the initial state:",
            false,
            false,
        ),
        (
            "INIT Init NEXT Next PROPERTY Positive",
            13,
            "Property Positive is violated by the initial state:",
            false,
            false,
        ),
        (
            "INIT Init NEXT Next PROPERTY ActionOK",
            13,
            "Action property ActionOK is violated.",
            true,
            true,
        ),
        (
            "INIT Init NEXT Partial",
            75,
            "The following variable is not assigned: x.",
            true,
            true,
        ),
        (
            "INIT Init NEXT Boom",
            14,
            "The first argument of Assert evaluated to FALSE",
            true,
            false,
        ),
        (
            "INIT InitBoom NEXT Next",
            75,
            "\"live initial assertion\"",
            true,
            false,
        ),
        (
            "INIT Init NEXT Next INVARIANT FalseConstant",
            151,
            "The invariant of FalseConstant is equal to FALSE",
            false,
            false,
        ),
        (
            "INIT Init NEXT Next PROPERTY FalseConstant",
            151,
            "The property of FalseConstant is equal to FALSE",
            false,
            false,
        ),
        (
            "INIT Init NEXT Next CONSTRAINT FalseConstant",
            151,
            "The constraint of FalseConstant is equal to FALSE",
            false,
            false,
        ),
        ("INIT Init NEXT NoEdge", 11, "Deadlock reached.", true, true),
        (
            "INIT Init NEXT Next ACTION_CONSTRAINT FilterEdge",
            0,
            "2 states generated, 1 distinct states found",
            true,
            true,
        ),
        (
            "INIT Init NEXT Next CONSTRAINT Filter",
            0,
            "2 states generated, 1 distinct states found",
            true,
            true,
        ),
    ] {
        dir.write("Model.cfg", behavior);
        let output = checked(dir.invoke(&["check", "Model"]), status, diagnostic);
        assert_eq!(
            output.contains("distinct states found,"),
            counts,
            "{output}"
        );
        assert_eq!(
            output.contains("depth of the complete state graph"),
            depth,
            "{output}"
        );
    }
    assert_deadlock_switches(&dir);
}

fn assert_deadlock_switches(dir: &Fixture) {
    dir.write("Model.cfg", "INIT Init NEXT NoEdge CHECK_DEADLOCK FALSE");
    checked(
        dir.invoke(&["Model"]),
        0,
        "1 states generated, 1 distinct states found",
    );
    dir.write("Model.cfg", "INIT Init NEXT NoEdge CHECK_DEADLOCK TRUE");
    checked(
        dir.invoke(&["-deadlock", "Model"]),
        0,
        "1 states generated, 1 distinct states found",
    );
}

#[test]
fn commits_named_invariants_and_shortest_witnesses_in_callback_order() {
    let dir = Fixture::new();
    dir.write("Model.cfg", "INIT Init NEXT Branching INVARIANT Safe");
    let second = checked(dir.invoke(&["Model"]), 12, "Invariant Safe is violated.");
    assert!(second.contains("State 2: <Second line"), "{second}");
    assert!(second.contains("x = 2"), "{second}");

    dir.write(
        "Model.cfg",
        "INIT Init NEXT Branching INVARIANTS Other Fail",
    );
    let first = checked(dir.invoke(&["Model"]), 12, "Invariant Other is violated.");
    assert!(first.contains("State 2: <First line"), "{first}");
    assert!(first.contains("x = 1"), "{first}");

    dir.write("Model.cfg", "INIT Init NEXT Branching");
    let serial = checked(
        dir.invoke(&["Model", "-workers", "1"]),
        0,
        "5 states generated, 3 distinct states found",
    );
    let parallel = checked(
        dir.invoke(&["-workers", "8", "Model"]),
        0,
        "5 states generated, 3 distinct states found",
    );
    let mut serial_lines = serial.lines();
    let mut parallel_lines = parallel.lines();
    for lines in [&mut serial_lines, &mut parallel_lines] {
        let finish = lines.next_back().expect("completion line");
        assert!(
            finish.starts_with("Finished in ") && finish.ends_with(')'),
            "unexpected completion line {finish:?}"
        );
    }
    assert_eq!(
        serial_lines.collect::<Vec<_>>(),
        parallel_lines.collect::<Vec<_>>(),
        "worker counts must preserve every model-checking message"
    );
    dir.write("Model.cfg", "INIT Init NEXT Branching PROPERTY Safe");
    checked(
        dir.invoke(&["Model"]),
        0,
        "5 states generated, 3 distinct states found",
    );
}

#[test]
fn configured_fairness_and_unhandled_requests() {
    let dir = Fixture::new();
    dir.write("Model.cfg", "SPECIFICATION Spec");
    checked(
        dir.invoke(&["Model"]),
        0,
        "3 states generated, 2 distinct states found",
    );
    dir.write("Model.cfg", "SPECIFICATION Spec PROPERTY Liveness");
    checked(
        dir.invoke(&["Model"]),
        0,
        "Model checking completed. No error has been found.",
    );
    dir.write("Model.cfg", "INIT Init NEXT Next INVARIANT Unknown");
    checked(
        dir.invoke(&["Model"]),
        151,
        "The invariant Unknown specified in the configuration file",
    );
    dir.write("Model.cfg", "INIT Init NEXT Next");
    checked(
        dir.invoke(&["Model", "-continue"]),
        3,
        "unsupported: -continue",
    );
}

#[test]
fn temporal_stutters_respect_fairness_outside_the_admitted_graph() {
    let dir = Fixture::new();
    write_stutter_model(&dir);
    dir.write("Model.cfg", "SPECIFICATION IdleOnly PROPERTY EventuallyOne");
    let output = checked(dir.invoke(&["Model"]), 13, "State 2: Stuttering");
    assert!(output.lines().any(|line| {
        line.starts_with("Progress(1) at ")
            && line
                .ends_with("2 states generated, 1 distinct states found, 0 states left on queue.")
    }));
    assert!(!output.contains("The depth of the complete state graph search"));
    for (config, status, message) in [
        (
            "SPECIFICATION Unfair PROPERTY EventuallyOne",
            13,
            "Stuttering",
        ),
        (
            "SPECIFICATION Fair PROPERTY EventuallyOne",
            0,
            "No error has been found",
        ),
        (
            "SPECIFICATION Outside PROPERTY EventuallyOne",
            0,
            "No error has been found",
        ),
        (
            "SPECIFICATION Fair CONSTRAINT Admitted PROPERTY EventuallyOne",
            0,
            "No error has been found",
        ),
        (
            "SPECIFICATION Fair ACTION_CONSTRAINT EdgeAdmitted PROPERTY EventuallyOne",
            0,
            "No error has been found",
        ),
        (
            "SPECIFICATION Assumed PROPERTY EventuallyOne",
            0,
            "No error has been found",
        ),
        (
            "SPECIFICATION Fair PROPERTY EventuallyTwo",
            13,
            "<Advance line",
        ),
        (
            "SPECIFICATION Fair PROPERTIES EventuallyOne NeverOne",
            12,
            "Invariant NeverOne is violated",
        ),
        (
            "SPECIFICATION Fair PROPERTIES EventuallyOne ActionSafe",
            13,
            "Action property ActionSafe is violated",
        ),
        (
            "SPECIFICATION Fair PROPERTIES EventuallyOne ConstantSafe",
            151,
            "The property of ConstantSafe is equal to FALSE",
        ),
        (
            "SPECIFICATION Fair PROPERTY BadLabel",
            75,
            "labeling temporal state",
        ),
        (
            "SPECIFICATION Fair PROPERTY BadEdge",
            75,
            "labeling temporal edge",
        ),
        ("SPECIFICATION Fair PROPERTY BadCompile", 3, "temporal"),
        (
            "INIT Init NEXT BadNext PROPERTY EventuallyOne",
            75,
            r"Error: The second argument of \div is 0.",
        ),
    ] {
        dir.write("Model.cfg", config);
        let output = checked(dir.invoke(&["Model", "-lncheck", "final"]), status, message);
        assert_eq!(output.contains("No error has been found"), status == 0);
    }
}

fn write_stutter_model(dir: &Fixture) {
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Advance == x = 0 /\ x' = 1
Idle == UNCHANGED x
Next == Advance \/ (x = 1 /\ Idle)
Unfair == Init /\ [][Next]_x
Fair == Unfair /\ WF_x(Advance)
Outside == Init /\ [][Idle]_x /\ SF_x(Advance)
IdleOnly == Init /\ [][Idle]_x
Admitted == x = 0
EdgeAdmitted == x' = 0
EventuallyOne == <>(x = 1)
Assumed == Unfair /\ EventuallyOne
NeverOne == [](x = 0)
EventuallyTwo == <>(x = 2)
ActionSafe == [][x' = 0]_x
ConstantSafe == FALSE
BadLabel == <>(x \div 0 = 1)
BadEdge == <>([][x' \div 0 = 1]_x)
BadCompile == \E n \in {x}: <>(x = n)
BadNext == x' = x \div 0
====
",
    );
}

#[test]
fn temporal_cycle_reports_original_actions_and_concrete_states() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Advance == x = 0 /\ x' = 1
Return == x = 1 /\ x' = 0
Next == Advance \/ Return
MustAdvance == x' = 1 /\ x = 0
Spec == Init /\ [][Next]_x /\ WF_x(MustAdvance) /\ WF_x(Return)
EventuallyTwo == <>(x = 2)
EventuallyThree == <>(x = 3)
View == x = 0
====
",
    );
    dir.write(
        "Model.cfg",
        "SPECIFICATION Spec PROPERTIES EventuallyTwo EventuallyThree",
    );
    let output = checked(
        dir.invoke(&["Model"]),
        13,
        "Temporal property EventuallyTwo is violated",
    );
    assert!(output.contains(concat!(
        "Error: Temporal properties were violated.\n",
        "Error: Temporal property EventuallyTwo is violated.\n",
        "Error: The following behavior constitutes a counter-example:\n",
    )));
    assert!(!output.contains("EventuallyThree"));
    assert!(output.contains("State 1: <Initial predicate>\nx = 0"));
    assert!(output.contains("<Advance line") && output.contains("\nx = 1\n"));
    assert!(output.contains("Back to state ") && output.contains("<Return line"));

    dir.write(
        "Model.cfg",
        "SPECIFICATION Spec PROPERTY EventuallyTwo VIEW View",
    );
    checked(
        dir.invoke(&["Model"]),
        3,
        "temporal checking with VIEW or SYMMETRY",
    );
}

#[test]
fn configured_substitutions_and_compound_state_changes_are_evaluated() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers, TLC
CONSTANT C
VARIABLE f
One == 1
ASSUME C = One
Init == f = [i \in 1..2 |-> [value |-> C]]
Change == f[1].value = 1 /\ f' = [f EXCEPT ![1].value = @ + 1]
Next == Change \/ (f[1].value = 2 /\ UNCHANGED f)
Safe == f[1].value <= 2 /\ f[2].value = 1
====
",
    );
    dir.write(
        "Model.cfg",
        "INIT Init NEXT Next INVARIANT Safe CONSTANTS C <- One C = 2 C = 2",
    );
    checked(
        dir.invoke(&["Model"]),
        0,
        "3 states generated, 2 distinct states found",
    );
}

#[test]
fn effect_checks_include_duplicate_and_rejected_successors_in_native_order() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r#"---- MODULE Model ----
EXTENDS TLC
VARIABLE x
Init == x = 0
First == x = 0 /\ x' = 1
Duplicate == First
Excluded == x = 0 /\ x' = 2
Repeat == x = 1 /\ x' = 1
Next == First \/ Duplicate \/ Excluded \/ Repeat
StateOK == Print(<<"SC", x>>, x # 2)
Inv == Print(<<"I", x>>, TRUE)
Edge == Print(<<"P", x, x'>>, TRUE)
EdgeProp == [][Edge]_x
====
"#,
    );
    dir.write(
        "Model.cfg",
        "INIT Init NEXT Next CONSTRAINT StateOK INVARIANT Inv PROPERTY EdgeProp",
    );
    let output = checked(
        dir.invoke(&["-workers", "8", "Model"]),
        0,
        "5 states generated, 2 distinct states found",
    );
    assert_eq!(
        output
            .lines()
            .filter(|line| line.starts_with("<<"))
            .collect::<Vec<_>>(),
        [
            r#"<<"SC", 0>>  TRUE"#,
            r#"<<"I", 0>>  TRUE"#,
            r#"<<"SC", 1>>  TRUE"#,
            r#"<<"I", 1>>  TRUE"#,
            r#"<<"P", 0, 1>>  TRUE"#,
            r#"<<"SC", 1>>  TRUE"#,
            r#"<<"P", 0, 1>>  TRUE"#,
            r#"<<"SC", 2>>  FALSE"#,
            r#"<<"I", 2>>  TRUE"#,
            r#"<<"P", 0, 2>>  TRUE"#,
            r#"<<"SC", 1>>  TRUE"#,
            r#"<<"P", 1, 1>>  TRUE"#,
        ]
    );
}

#[test]
fn mapped_next_counts_distinct_domain_values() {
    let dir = Fixture::new();
    dir.write(
        "MapCallbacks.tla",
        r#"---- MODULE MapCallbacks ----
EXTENDS Integers
CONSTANT Mode
VARIABLE x

Init == x = 0
Rows == {1, 2}
Mapped == {IF Mode = "injective" THEN x + r ELSE x + 1 : r \in Rows}
Domain == IF Mode = "explicit" THEN {x + 1, x + 1} ELSE Mapped
Next == /\ x = 0
        /\ \E v \in Domain : x' = v
Allowed == x \in {0, 1, 2}
====
"#,
    );
    for (mode, count) in [("mapped", 2), ("injective", 3), ("explicit", 2)] {
        dir.write(
            "MapCallbacks.cfg",
            &format!("INIT Init\nNEXT Next\nCONSTANT Mode = \"{mode}\"\nINVARIANT Allowed\n"),
        );
        checked(
            dir.invoke(&["-workers", "1", "-deadlock", "MapCallbacks"]),
            0,
            &format!(
                "{count} states generated, {count} distinct states found, 0 states left on queue."
            ),
        );
    }
}

#[test]
fn mapped_next_materializes_images_before_binding() {
    use diodor::provider::ConfiguredProvider;
    use diodor_model::Program;
    use diodor_search::{
        NativeErrorKind, Observer, Outcome, Phase, ProviderError, Violation, Workers,
    };
    use diodor_syntax::module::parse_module;

    #[derive(Default)]
    struct Effects(Vec<String>);

    impl Observer<ConfiguredProvider<'_, '_, '_, '_, '_>> for Effects {
        fn effect(&mut self, effect: String) {
            self.0.push(effect);
        }
    }

    // Observe the native fixture at the search boundary. The log covers one
    // evaluation attempt, before the CLI can replay a diagnostic.
    let modules = [parse_module(
        r#"---- MODULE MapBindingSemantics ----
EXTENDS Integers, TLC
CONSTANT Mode
VARIABLE x

Init == x = 0
Rows == {1, 2, 3}
ValueFor(r) ==
    IF Mode = "late-error" /\ r = 3
    THEN Assert(FALSE, "image-third")
    ELSE IF r = 2 THEN 1 ELSE 2
Domain == {Print(<<"image", r>>, ValueFor(r)) : r \in Rows}
Aliased == Domain
Next == /\ x = 0
        /\ \E v \in Aliased :
             /\ Print(<<"consumer", v>>, TRUE)
             /\ x' = IF Mode = "same-target" THEN 1 ELSE v
Check == IF Mode = "first-stop" THEN x = 0 ELSE TRUE
====
"#,
    )
    .unwrap()];
    let program = Program::check("MapBindingSemantics", &modules).unwrap();
    let executable = program.lower().unwrap();
    let images = [
        r#"<<"image", 1>>  2"#,
        r#"<<"image", 2>>  1"#,
        r#"<<"image", 3>>  2"#,
    ];
    let consumers = [r#"<<"consumer", 1>>  TRUE"#, r#"<<"consumer", 2>>  TRUE"#];

    for (mode, status, generated, distinct, image_count, consumer_count) in [
        ("ordered", 0, 3, 3, 3, 2),
        ("first-stop", 12, 2, 2, 3, 1),
        ("late-error", 14, 1, 1, 2, 0),
        ("same-target", 0, 3, 2, 3, 2),
    ] {
        let cfg = format!(
            "INIT Init\nNEXT Next\nCONSTANT Mode = \"{mode}\"\nINVARIANT Check\nCHECK_DEADLOCK FALSE\n"
        );
        let config = diodor_config::parse(&cfg).unwrap();
        let model = executable.bind(&config).unwrap();
        let provider = ConfiguredProvider::new(&model, Native::utf16());
        let mut effects = Effects::default();
        let report = provider.check(Workers::Serial, false, false, &mut effects);
        let counters = report.counters.expect("native terminal counters");
        assert_eq!(report.native_exit_code, Some(status), "{mode}: {report:?}");
        assert_eq!(
            (counters.generated, counters.distinct, counters.queued),
            (generated, distinct, 0),
            "{mode}: {report:?}"
        );
        assert_eq!(
            effects.0,
            [&images[..image_count], &consumers[..consumer_count]].concat(),
            "{mode}"
        );

        match &report.outcome {
            Outcome::Success if status == 0 => {}
            Outcome::Violation {
                kind: Violation::Invariant(name),
                witness: Some(witness),
            } if mode == "first-stop" => {
                let x = executable.evaluator_name(model.variables().next().unwrap().id);
                assert_eq!(name, "Check");
                assert_eq!(witness.steps.len(), 1, "{witness:?}");
                assert_eq!(witness.initial[x].as_int(), Some(0));
                assert_eq!(witness.steps[0].target[x].as_int(), Some(1));
            }
            Outcome::Error {
                phase: Phase::Next,
                error:
                    ProviderError::Native {
                        kind: NativeErrorKind::Assertion,
                        diagnostic,
                    },
            } if mode == "late-error" => {
                assert_eq!(
                    diagnostic.to_string(),
                    "The first argument of Assert evaluated to FALSE; the second argument was:\n\"image-third\""
                );
            }
            outcome => panic!("{mode}: unexpected outcome {outcome:?}"),
        }
    }
}

#[test]
fn mapped_next_uses_exact_compound_value_equality() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Domain == {[items |-> IF r = 1 THEN {2, 1}
                      ELSE IF r = 2 THEN 2..3 ELSE 1..2] : r \in {1, 2, 3}}
Next == /\ x = 0
        /\ \E v \in Domain : x' = IF 1 \in v.items THEN 1 ELSE 2
====
",
    );
    checked(
        dir.invoke(&["-workers", "1", "-deadlock", "Model"]),
        0,
        "3 states generated, 3 distinct states found, 0 states left on queue.",
    );
}

#[test]
fn mapped_next_rejects_an_unsupported_image_before_binding() {
    let dir = Fixture::new();
    dir.write(
        "Model.tla",
        r#"---- MODULE Model ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Domain == {IF r = 1 THEN 1 ELSE Nat : r \in {1, 2}}
Next == /\ x = 0
        /\ \E v \in Domain : PrintT("consumer") /\ x' = v
====
"#,
    );
    let output = checked(
        dir.invoke(&["-workers", "1", "Model"]),
        3,
        "Nat cannot be used as a concrete value",
    );
    assert!(!output.contains("consumer"), "{output}");
}

#[test]
fn reproduces_native_cache_context_effects() {
    let baseline: serde_json::Value =
        serde_json::from_str(include_str!("../../../baseline/cache-context.json")).unwrap();
    let cases = baseline["cases"].as_array().unwrap();
    let repeats = baseline["full_driver_repeat_cases"].as_array().unwrap();
    assert_eq!((cases.len(), repeats.len()), (2, 2));
    let mut mismatches = Vec::new();
    for (case, repeat) in cases.iter().zip(repeats) {
        assert_eq!(case["model"], repeat["model"]);
        assert_eq!(
            (case["native_exit"].as_i64(), repeat["native_exit"].as_i64()),
            (Some(0), Some(0))
        );
        assert_eq!(repeat["same_entry_groups"], true);
        let model = case["model"].as_str().unwrap();
        let expected: Vec<_> = case["entry_groups"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|group| {
                group["effect_events"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .chain(std::iter::once(&group["reported_result"]))
                    .map(|event| event["native_display"].as_str().unwrap())
            })
            .collect();
        let args: Vec<_> = case["main_and_args"].as_array().unwrap()[1..]
            .iter()
            .map(|arg| arg.as_str().unwrap())
            .collect();
        let counts = case["printed_state_counts"].as_array().unwrap();
        for run in 1..=2 {
            let dir = Fixture::new();
            for (path, file) in case["files"].as_object().unwrap() {
                dir.write(path, file["text"].as_str().unwrap());
            }
            let output = dir.invoke(&args);
            assert_eq!(
                output.status.code(),
                Some(0),
                "{model} run {run}: {output:?}"
            );
            assert!(output.stderr.is_empty(), "{model} run {run}: {output:?}");
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert!(
                stdout.contains(&format!(
                    "{} states generated, {} distinct states found, {} states left on queue.",
                    counts[0], counts[1], counts[2],
                )),
                "{model} run {run}: {stdout}"
            );
            let (before_terminal, _) = stdout
                .split_once("Model checking completed. No error has been found.")
                .unwrap_or_else(|| panic!("missing completion for {model} run {run}: {stdout}"));
            let actual: Vec<_> = before_terminal
                .lines()
                .filter(|line| *line != "Computing initial states...")
                .collect();
            if actual != expected {
                mismatches.push(format!(
                    "{model} run {run}:\nactual {actual:#?}\nexpected {expected:#?}"
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn shows_native_fallback_labels_and_accepts_factored_lexical_properties() {
    let dir = Fixture::new();
    dir.write(
        "Aux.tla",
        r"---- MODULE Aux ----
VARIABLE x
Move(n) == x' = n
====
",
    );
    dir.write(
        "Model.tla",
        r"---- MODULE Model ----
EXTENDS Integers, Aux
Init == x = 0
Next == Move(x+1)
Inline == Init /\ [][Next /\ x' > x]_x
Cap(n) == [][x' <= n]_x
Safe == Cap(0)
Quantified == \E n \in 1..2 : Move(n)
====
",
    );
    dir.write("Model.cfg", "INIT Init NEXT Next PROPERTY Safe");
    let output = checked(
        dir.invoke(&["Model"]),
        13,
        "Action property Safe is violated.",
    );
    assert!(
        output.contains("State 2: <Move line 4, col 9 to line 4, col 17 of module Model>"),
        "{output}"
    );

    dir.write("Model.cfg", "SPECIFICATION Inline PROPERTY Safe");
    let output = checked(
        dir.invoke(&["Model"]),
        13,
        "Action property Safe is violated.",
    );
    assert!(
        output.contains("State 2: <Action line 5, col 22 to line 5, col 35 of module Model>"),
        "{output}"
    );

    dir.write("Model.cfg", "INIT Init NEXT Quantified PROPERTY Safe");
    let output = checked(
        dir.invoke(&["Model"]),
        13,
        "Action property Safe is violated.",
    );
    assert!(
        output.contains("State 2: <Move line 3, col 12 to line 3, col 17 of module Aux>"),
        "{output}"
    );
}

#[test]
fn configured_state_reductions_match_the_four_native_searches() {
    let receipt: serde_json::Value =
        serde_json::from_str(include_str!("../../../baseline/view-symmetry-control.json")).unwrap();
    let dir = Fixture::new();
    dir.write(
        "ViewSymmetryControl.tla",
        receipt["module"].as_str().unwrap(),
    );
    for arm in receipt["results"].as_array().unwrap() {
        dir.write("Reduction.cfg", arm["config"].as_str().unwrap());
        let expected = format!(
            "{} states generated, {} distinct states found, 0 states left on queue.",
            arm["generated"], arm["distinct"]
        );
        for width in ["1", "8"] {
            let output = dir.invoke(&[
                "-workers",
                width,
                "-config",
                "Reduction.cfg",
                "ViewSymmetryControl",
            ]);
            checked(output, 0, &expected);
        }
    }
}

#[test]
fn raw_callbacks_replay_the_concrete_bfs_witness() {
    use diodor::provider::ConfiguredProvider;
    use diodor_model::Program;
    use diodor_search::{Generation, Outcome, TransitionProvider as _, Violation, Workers};
    use diodor_syntax::module::parse_module;
    use diodor_values::Native;
    use std::ops::ControlFlow;

    let modules = [parse_module(MODEL).unwrap()];
    let program = Program::check("Model", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Branching INVARIANT Safe").unwrap();
    let model = executable.bind(&config).unwrap();
    let provider = ConfiguredProvider::new(&model, Native::utf16());

    let report = provider.check(Workers::Serial, false, false, &mut ());
    assert!(report.graph.edges.is_none());
    let Outcome::Violation {
        kind: Violation::Invariant(name),
        witness: Some(witness),
    } = report.outcome
    else {
        panic!("expected the second raw edge to violate Safe");
    };
    assert_eq!(name, "Safe");
    let [step] = witness.steps.as_slice() else {
        panic!("expected a shortest witness")
    };
    assert!(
        provider
            .matches_next(&witness.initial, &step.target)
            .unwrap()
    );

    let mut keys = Vec::new();
    provider
        .next(&witness.initial, &mut |event| {
            let Generation::Candidate(edge) = event else {
                panic!("unexpected effect")
            };
            keys.push(provider.visited_key(&edge.target, &mut |_| {}).unwrap());
            if edge.action.name.as_ref() == "Second" {
                assert_eq!(&edge.action, step.action.as_ref());
                assert_eq!(edge.target["x"].as_int(), step.target["x"].as_int());
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert_eq!(keys.len(), 2);
    assert_ne!(keys[0], keys[1]);
}

#[test]
fn configured_assumptions_errors_and_resource_limits_are_distinct() {
    let dir = Fixture::new();
    for (declarations, config, status, marker) in [
        ("ASSUME 1 = 2", "INIT Init NEXT Next", 10, "Assumption line"),
        (
            "ASSUME TLCSet(0, TRUE)",
            "INIT Init NEXT Next",
            3,
            "unsupported expression: TLC!TLCSet",
        ),
        (
            "Bad == Absent",
            "INIT Init NEXT Next INVARIANT Bad",
            150,
            "unknown name \"Absent\"",
        ),
        (
            "RECURSIVE Repeat(_)\nRepeat(n) == Repeat(n)\nTooDeep == Repeat(x)",
            "INIT Init NEXT Next INVARIANT TooDeep",
            4,
            "resource limit",
        ),
    ] {
        dir.write(
            "Model.tla",
            &MODEL.replace("====", &format!("{declarations}\n====")),
        );
        dir.write("Model.cfg", config);
        checked(dir.invoke(&["Model"]), status, marker);
    }
}

#[cfg(test)]
mod integer_domains {
    use super::{Fixture, MODEL, checked};

    #[test]
    fn configured_integer_domain_assumptions_run_through_the_cli() {
        let dir = Fixture::new();
        dir.write(
            "Model.tla",
            &MODEL.replace(
                "====",
                r"CONSTANT Limit, Epochs
PositiveInts == Nat \ {0}
ASSUME Limit \in PositiveInts
ASSUME Epochs \subseteq PositiveInts
====",
            ),
        );
        for (limit, epochs, status, marker) in [
            (
                2,
                "{1, 2}",
                0,
                "Model checking completed. No error has been found.",
            ),
            (0, "{1, 2}", 10, "Assumption line"),
            (2, "{0, 1}", 10, "Assumption line"),
        ] {
            dir.write(
            "Model.cfg",
            &format!(
                "CONSTANTS Limit = {limit} Epochs = {epochs}\nSPECIFICATION Spec\nPROPERTY Liveness"
            ),
        );
            checked(dir.invoke(&["check", "Model.tla"]), status, marker);
        }
    }
}

#[test]
fn reports_committed_init_effects_before_the_assertion_and_during_diagnostic_replay() {
    let dir = Fixture::new();
    dir.write("Model.tla", &MODEL.replace(
        "InitBoom == Assert(FALSE, \"live initial assertion\") /\\ x = 0",
        "InitBoom == x = 0 /\\ PrintT(<<\"before assert\", x>>) /\\ Assert(FALSE, \"live initial assertion\")",
    ));
    dir.write("Model.cfg", "INIT InitBoom NEXT Next");
    let output = checked(
        dir.invoke(&["Model"]),
        75,
        "The first argument of Assert evaluated to FALSE",
    );
    let print = "<<\"before assert\", 0>>";
    let offsets = output
        .match_indices(print)
        .map(|(offset, _)| offset)
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), 2, "{output}");
    let asserted = output.find("The first argument of Assert").unwrap();
    let stack = output
        .find("expressions at the following positions:")
        .unwrap();
    assert!(
        offsets[0] < asserted && asserted < offsets[1] && offsets[1] < stack,
        "{output}"
    );
}

#[test]
fn explicit_config_checks_the_suffixed_path() {
    let dir = Fixture::new();
    for (arg, selected) in [
        ("Companion", "Companion.cfg"),
        ("Dotted.input", "Dotted.input.cfg"),
        ("Upper.CFG", "Upper.CFG.cfg"),
        ("Already.cfg", "Already.cfg"),
    ] {
        if arg != selected {
            dir.write(arg, "invalid extensionless or non-cfg input");
        }
        let contents = "INIT Selected\nNEXT Next\n";
        let path = dir.write(selected, contents);
        let args = ["-config", arg, "Model"];
        dir.assert_selects(&args, selected, contents);

        fs::remove_file(&path).unwrap();
        assert_failure(&dir.invoke(&args), 1, selected);
    }
}

#[test]
fn relative_config_retries_the_same_path_beside_the_module() {
    let dir = Fixture::new();
    dir.write("nested/Model.tla", MODEL);
    for (relative_config, beside_module) in [
        ("SiblingOnly.cfg", "nested/SiblingOnly.cfg"),
        ("options/Choice.cfg", "nested/options/Choice.cfg"),
    ] {
        let sibling_config = "INIT Sibling\nNEXT Next\n";
        let selected = dir.write(beside_module, sibling_config);
        let args = ["nested/Model.tla", "-config", relative_config];
        dir.assert_selects(&args, beside_module, sibling_config);

        let cwd_config = "INIT Cwd\nNEXT Next\n";
        let cwd_path = dir.write(relative_config, cwd_config);
        dir.assert_selects(&args, relative_config, cwd_config);

        fs::remove_file(&cwd_path).unwrap();
        fs::create_dir_all(&cwd_path).unwrap();
        let output = dir.invoke(&args);
        assert_failure(&output, 1, relative_config);
        assert_failure(&output, 1, "expected a regular file");

        fs::remove_dir(&cwd_path).unwrap();
        fs::remove_file(selected).unwrap();
        assert_failure(&dir.invoke(&args), 1, relative_config);
    }
}

#[test]
fn relative_config_can_retry_when_a_cwd_parent_is_a_file() {
    let dir = Fixture::new();
    dir.write("nested/Model.tla", MODEL);
    dir.write("options", "regular file");
    let config = "INIT Sibling\nNEXT Next\n";
    dir.write("nested/options/Choice.cfg", config);
    let args = ["nested/Model.tla", "-config", "options/Choice.cfg"];
    dir.assert_selects(&args, "nested/options/Choice.cfg", config);
}

#[test]
fn implicit_config_includes_the_roots_directory_in_the_lookup_name() {
    let dir = Fixture::new();
    dir.write("nested/Model.tla", MODEL);
    let args = ["nested/Model.tla"];
    assert_failure(&dir.invoke(&args), 1, "Model.cfg");

    let retried = "INIT Retried\nNEXT Next\n";
    dir.write("nested/nested/Model.cfg", retried);
    dir.assert_selects(&args, "nested/nested/Model.cfg", retried);

    let sibling = "INIT Sibling\nNEXT Next\n";
    let sibling_path = dir.write("nested/Model.cfg", sibling);
    dir.assert_selects(&args, "nested/Model.cfg", sibling);
    dir.assert_selects(
        &["nested/Model.tla", "-config", "Model.cfg"],
        "Model.cfg",
        "INIT Init\nNEXT Next\n",
    );

    fs::remove_file(&sibling_path).unwrap();
    fs::create_dir(sibling_path).unwrap();
    let output = dir.invoke(&args);
    assert_failure(&output, 1, "nested/Model.cfg");
    assert_failure(&output, 1, "expected a regular file");
}

#[test]
fn absolute_config_preserves_the_specific_path() {
    let dir = Fixture::new();
    dir.write("nested/Model.tla", MODEL);
    dir.write("nested/Choice.cfg", "INIT Sibling\nNEXT Next\n");
    dir.write("Choice.cfg", "INIT Cwd\nNEXT Next\n");
    dir.write("other/Choice", "invalid extensionless input");
    let contents = "INIT Absolute\nNEXT Next\n";
    let path = dir.write("other/Choice.cfg", contents);
    let absolute = dir.0.join("other/../other/Choice.cfg");
    let absolute_stem = absolute.with_extension("");
    for config in [&absolute, &absolute_stem] {
        let args = ["nested/Model.tla", "-config", config.to_str().unwrap()];
        dir.assert_selects(&args, absolute.to_str().unwrap(), contents);
    }

    fs::remove_file(path).unwrap();
    let args = ["nested/Model.tla", "-config", absolute.to_str().unwrap()];
    let CliCommand::Check(request) = parse_args(args).unwrap() else {
        panic!("expected a check request");
    };
    assert!(matches!(
        request.resolve_inputs(&dir.0),
        Err(RunError::Input { file: InputFile::Config, path, source })
            if path.as_os_str() == absolute.as_os_str() && source.kind() == std::io::ErrorKind::NotFound
    ));
    assert_failure(&dir.invoke(&args), 1, "Choice.cfg");
}

#[test]
fn repeated_config_and_workers_reach_the_selected_path() {
    let dir = Fixture::new();
    let args = [
        "-config",
        "Absent.cfg",
        "-workers",
        "1",
        "-config",
        "Model",
        "-workers",
        "AUTO",
        "Model.tla",
    ];
    checked(
        dir.invoke(&args),
        0,
        "3 states generated, 2 distinct states found",
    );
    fs::remove_file(dir.0.join("Model.cfg")).unwrap();
    assert_failure(&dir.invoke(&args), 1, "Model.cfg");
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "diodor-cli-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("create fixture directory");
        let dir = Self(path);
        dir.write("Model.tla", MODEL);
        dir.write("Model.cfg", "INIT Init\nNEXT Next\n");
        dir
    }

    fn write(&self, path: &str, contents: &str) -> PathBuf {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, contents).unwrap();
        path
    }

    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(&self.0)
            .env("PATH", "")
            .args(args)
            .output()
            .expect("run diodor")
    }

    fn assert_selects(&self, args: &[&str], expected: &str, contents: &str) {
        let CliCommand::Check(request) = parse_args(args.iter().copied()).unwrap() else {
            panic!("expected a check request");
        };
        let resolved = request.resolve_inputs(&self.0).unwrap();
        assert_eq!(
            resolved.root,
            self.0.join(request.root),
            "resolved root for {args:?}"
        );
        assert_eq!(
            resolved.config,
            self.0.join(expected),
            "resolved config for {args:?}"
        );
        if Path::new(expected).is_absolute() {
            assert_eq!(
                resolved.config.as_os_str(),
                expected,
                "absolute config for {args:?}"
            );
        }
        assert_eq!(
            fs::read_to_string(resolved.config).unwrap(),
            contents,
            "config bytes for {args:?}"
        );
        let generated = if contents.contains("INIT Cwd") { 2 } else { 3 };
        checked(
            self.invoke(args),
            0,
            &format!("{generated} states generated"),
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

#[test]
fn retained_action_sharing_preserves_concrete_search() {
    use diodor::provider::ConfiguredProvider;
    use diodor_model::Program;
    use diodor_search::{Observer, Options, StateId, Transition, Workers};
    use diodor_syntax::module::parse_module;

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Edge(usize, Action, String),
        Effect(String),
    }

    #[derive(Default)]
    struct Log(Vec<Event>);

    impl Observer<ConfiguredProvider<'_, '_, '_, '_, '_>> for Log {
        fn raw_successor(&mut self, parent: StateId, edge: &Transition<State, Action>) {
            self.0.push(Event::Edge(
                parent.index(),
                edge.action.clone(),
                Native::utf16().format(&edge.target["x"]).unwrap(),
            ));
        }

        fn effect(&mut self, effect: String) {
            self.0.push(Event::Effect(effect));
        }
    }

    let modules = [parse_module(
        r#"---- MODULE Pool ----
EXTENDS Integers, TLC
VARIABLE x
Init == x \in {{}, {3}}
Copy == PrintT(x) /\ x' = {1, 2}
Range == x' = 1..2
Third == x' = {3}
Next == Copy \/ Copy \/ Range \/ Third
Admit == x' # {3}
Safe == [][~(x = {3} /\ x' = {1, 2})]_x
Crash == x = {1, 2} /\ Assert(FALSE, "pool test") /\ UNCHANGED x
Broken == Next \/ Crash
====
"#,
    )
    .unwrap()];
    let program = Program::check("Pool", &modules).unwrap();
    let executable = program.lower().unwrap();
    for (configuration, exit) in [
        ("INIT Init NEXT Next PROPERTY Safe", 13),
        ("INIT Init NEXT Broken", 14),
        ("INIT Init NEXT Next ACTION_CONSTRAINT Admit", 0),
    ] {
        let config = diodor_config::parse(configuration).unwrap();
        let model = executable.bind(&config).unwrap();
        let native = Native::utf16();
        let provider = ConfiguredProvider::new(&model, native);
        let mut original_log = Log::default();
        let original = diodor_search::search(
            &provider,
            Options {
                retain_edges: true,
                ..Options::default()
            },
            &mut original_log,
        );
        let original_edges = original.graph.edges.as_ref().unwrap();

        for workers in [Workers::Serial, Workers::Auto] {
            let mut log = Log::default();
            let report = provider.check(workers, false, true, &mut log);
            assert_eq!(log.0, original_log.0);
            assert_eq!(report.native_exit_code, Some(exit));
            assert_eq!(report.counters, original.counters);
            assert_eq!(report.depth, original.depth);
            assert_eq!(
                format!("{:?}", report.graph),
                format!("{:?}", original.graph)
            );
            assert_eq!(
                format!("{:?}", report.error_trace),
                format!("{:?}", original.error_trace),
            );
            assert_eq!(
                format!("{:?}", report.outcome),
                format!("{:?}", original.outcome)
            );

            let edges = report.graph.edges.as_ref().unwrap();
            for (edge, original_edge) in edges.iter().zip(original_edges) {
                assert_eq!(
                    native.format(&edge.target["x"]).unwrap(),
                    native.format(&original_edge.target["x"]).unwrap(),
                );
            }
            if exit == 0 {
                assert_retained_action_owners(native, edges, original_edges);
            }
        }
    }
}

fn assert_retained_action_owners(
    native: Native<'_>,
    edges: &[Edge<State, Action>],
    original_edges: &[Edge<State, Action>],
) {
    assert_eq!(edges.len(), 9);
    assert_eq!(edges[0].to, edges[2].to);
    assert_eq!(native.format(&edges[0].target["x"]).unwrap(), "{1, 2}");
    assert_eq!(native.format(&edges[2].target["x"]).unwrap(), "1..2");

    assert_eq!(edges[0].action.name, edges[1].action.name);
    assert_eq!(edges[0].action.module, edges[1].action.module);
    assert_eq!(edges[0].action.span, edges[1].action.span);
    assert_ne!(edges[0].action.ordinal, edges[1].action.ordinal);
    assert!(!Arc::ptr_eq(&edges[0].action, &edges[1].action));
    assert_ne!(edges[0].action.span, edges[2].action.span);
    assert!(!Arc::ptr_eq(&edges[0].action, &edges[2].action));

    assert_eq!(edges[0].action, edges[3].action);
    assert!(!Arc::ptr_eq(
        &original_edges[0].action,
        &original_edges[3].action
    ));
    assert!(
        Arc::ptr_eq(&edges[0].action, &edges[3].action),
        "exact retained action tuples share one allocation",
    );
}

#[test]
fn frontier_audit_soundness_regressions() {
    // 1. GLOBAL_OP_CACHE must not cache zero-arg operators that read primed variables.
    let dir1 = Fixture::new();
    let root1 = dir1.write(
        "PrimedOp.tla",
        "---- MODULE PrimedOp ----\nVARIABLE x\nInit == x = 0\nNext == x' = 0 \\/ x' = 1\nGood == x' = 0\nProp == [][Good]_x\n====\n",
    );
    let cfg1 = dir1.write("PrimedOp.cfg", "INIT Init\nNEXT Next\nPROPERTY Prop\n");
    let out1 = invoke(&["-config", cfg1.to_str().unwrap(), root1.to_str().unwrap()]);
    assert_eq!(out1.status.code(), Some(13), "{out1:?}");

    // 2. Compiled equality guards must preserve typed model value comparison errors.
    let dir2 = Fixture::new();
    let root2 = dir2.write(
        "TypedModel.tla",
        "---- MODULE TypedModel ----\nCONSTANTS A, B\nVARIABLE x\nInit == x = A\nNext == (x = B /\\ x' = B) \\/ (TRUE /\\ x' = x)\n====\n",
    );
    let cfg2 = dir2.write(
        "TypedModel.cfg",
        "CONSTANTS A = A_a B = B_b\nINIT Init\nNEXT Next\n",
    );
    let out2 = invoke(&["-config", cfg2.to_str().unwrap(), root2.to_str().unwrap()]);
    assert_eq!(out2.status.code(), Some(75), "{out2:?}");

    // 3. Fast membership invariants must not swallow comparison errors before a later match.
    let dir3 = Fixture::new();
    let root3 = dir3.write(
        "MixedSet.tla",
        "---- MODULE MixedSet ----\nVARIABLES f, x\nInit == f = FALSE /\\ x = 1\nNext == f' = TRUE /\\ UNCHANGED x\nInv == f => x \\in {FALSE, 1}\n====\n",
    );
    let cfg3 = dir3.write("MixedSet.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    let out3 = invoke(&[
        "-deadlock",
        "-config",
        cfg3.to_str().unwrap(),
        root3.to_str().unwrap(),
    ]);
    assert_eq!(out3.status.code(), Some(75), "{out3:?}");

    // 4. Online edgeless temporal must not confuse same-span actions in distinct modules.
    let dir4 = Fixture::new();
    dir4.write("Vars.tla", "---- MODULE Vars ----\nVARIABLE p\n====\n");
    dir4.write(
        "Move.tla",
        "---- MODULE Move ----\nEXTENDS Vars\nNext == TRUE /\\ p' = ~ p\n====\n",
    );
    dir4.write(
        "Idle.tla",
        "---- MODULE Idle ----\nEXTENDS Vars\nFair == TRUE /\\ p' = (p)\n====\n",
    );
    let root4 = dir4.write(
        "SameSpan.tla",
        "---- MODULE SameSpan ----\nEXTENDS Move, Idle\nInit == p = TRUE\nSpec == Init /\\ [][Next]_p /\\ WF_p(Fair)\nProp == p ~> ~p\n====\n",
    );
    let cfg4 = dir4.write("SameSpan.cfg", "SPECIFICATION Spec\nPROPERTY Prop\n");
    let out4 = invoke(&["-config", cfg4.to_str().unwrap(), root4.to_str().unwrap()]);
    assert_eq!(out4.status.code(), Some(13), "{out4:?}");

    // 5. Action-position disjunctions inside/before LET must branch, not collapse.
    let dir5 = Fixture::new();
    let root5 = dir5.write(
        "BranchLet.tla",
        "---- MODULE BranchLet ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nHas == x = 0 \\/ x < 1\nNext == x = 0 /\\ Has /\\ LET v == 1 IN x' = v\n====\n",
    );
    let cfg5 = dir5.write("BranchLet.cfg", "INIT Init\nNEXT Next\n");
    let out5 = invoke(&[
        "-deadlock",
        "-config",
        cfg5.to_str().unwrap(),
        root5.to_str().unwrap(),
    ]);
    assert_eq!(out5.status.code(), Some(0), "{out5:?}");
    let stdout5 = String::from_utf8_lossy(&out5.stdout);
    assert!(
        stdout5.contains("3 states generated, 2 distinct states found"),
        "branching guard must preserve TLC generated count:\n{stdout5}"
    );

    // 6. Action-position OR must not swallow an evaluation error in the second disjunct.
    let dir6 = Fixture::new();
    let root6 = dir6.write(
        "DivOr.tla",
        "---- MODULE DivOr ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == (x = 0 \\/ (1 \\div x = 0)) /\\ x' = x\n====\n",
    );
    let cfg6 = dir6.write("DivOr.cfg", "INIT Init\nNEXT Next\n");
    let out6 = invoke(&["-config", cfg6.to_str().unwrap(), root6.to_str().unwrap()]);
    assert_eq!(out6.status.code(), Some(75), "{out6:?}");

    // 7. Directional equality & small set literal membership must preserve operand order.
    let dir7 = Fixture::new();
    let root7 = dir7.write(
        "DirEq.tla",
        "---- MODULE DirEq ----\nVARIABLE x\nInit == x = <<\"a\", \"b\">>\nNext == (\"ab\" = x /\\ x' = x) \\/ (TRUE /\\ x' = x)\n====\n",
    );
    let cfg7 = dir7.write("DirEq.cfg", "INIT Init\nNEXT Next\n");
    let out7 = invoke(&["-config", cfg7.to_str().unwrap(), root7.to_str().unwrap()]);
    assert_eq!(out7.status.code(), Some(75), "{out7:?}");

    let dir8 = Fixture::new();
    let root8 = dir8.write(
        "SmallSet.tla",
        "---- MODULE SmallSet ----\nVARIABLES x, s\nInit == x = <<\"a\", \"b\">> /\\ s = \"ab\"\nNext == x \\in {s} /\\ UNCHANGED <<x, s>>\n====\n",
    );
    let cfg8 = dir8.write("SmallSet.cfg", "INIT Init\nNEXT Next\n");
    let out8 = invoke(&["-config", cfg8.to_str().unwrap(), root8.to_str().unwrap()]);
    assert_eq!(out8.status.code(), Some(75), "{out8:?}");
}

#[test]
fn primed_enabled_does_not_reuse_parent_packed_op_cache() {
    let dir = Fixture::new();
    let root = dir.write(
        "PrimedEnabledCache.tla",
        "---- MODULE PrimedEnabledCache ----\nVARIABLE x\nInit == x = 0\nIsOne == x = 1\nStay == IF IsOne THEN UNCHANGED x ELSE FALSE\nNext == x' = 1 /\\ ~IsOne /\\ (ENABLED Stay)'\nSafe == x = 0\n====\n",
    );
    let cfg = dir.write(
        "PrimedEnabledCache.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Safe\n",
    );
    for workers in ["1", "2"] {
        let out = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg.to_str().unwrap(),
            root.to_str().unwrap(),
        ]);
        checked(out, 12, "Error: Invariant Safe is violated.");
    }
}

#[test]
fn effectful_false_shared_guard_runs_for_every_disjunct() {
    let dir = Fixture::new();
    let root = dir.write(
        "EffectfulFalseGuard.tla",
        "---- MODULE EffectfulFalseGuard ----\nEXTENDS TLC\nVARIABLE x\nInit == x = 0\nG == Print(\"G\", x = 99)\nNext == (\\E i \\in {1, 2} : G /\\ x' = i) \\/ x' = x\n====\n",
    );
    let cfg = dir.write("EffectfulFalseGuard.cfg", "INIT Init\nNEXT Next\n");
    let dump = dir.0.join("states.dump");
    for extra in [&[][..], &["-dump", dump.to_str().unwrap()][..]] {
        let mut args = vec![
            "-workers",
            "1",
            "-deadlock",
            "-config",
            cfg.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        args.push(root.to_str().unwrap());
        let out = invoke(&args);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let hits = stdout.matches("\"G\"").count();
        assert_eq!(
            hits, 2,
            "shared effectful false guard must print once per disjunct (extra={extra:?}):\n{stdout}"
        );
    }
}

#[test]
fn parallel_packed_invariant_violation_is_never_dropped() {
    let dir = Fixture::new();
    // 3 counters in 0..29 produce wide layers (>400 parents/layer, well above the
    // 128-parent parallel threshold) and exceed the packed flush threshold before
    // hitting Safe == ~(x = 18 /\ y = 18 /\ z = 18).
    let root = dir.write(
        "ParallelPackedInv.tla",
        "---- MODULE ParallelPackedInv ----\nEXTENDS Integers\nVARIABLES x, y, z\nInit == x = 0 /\\ y = 0 /\\ z = 0\nNext == (x < 29 /\\ x' = x + 1 /\\ y' = y /\\ z' = z) \\/ (y < 29 /\\ y' = y + 1 /\\ x' = x /\\ z' = z) \\/ (z < 29 /\\ z' = z + 1 /\\ x' = x /\\ y' = y)\nSafe == ~(x = 18 /\\ y = 18 /\\ z = 18)\n====\n",
    );
    let cfg = dir.write(
        "ParallelPackedInv.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Safe\n",
    );
    for workers in ["1", "4"] {
        let out = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg.to_str().unwrap(),
            root.to_str().unwrap(),
        ]);
        checked(out, 12, "Error: Invariant Safe is violated.");
    }
}

#[test]
fn slot_field_eq_slot_preserves_operand_order_and_incomparable_set_filter_errors() {
    // 1a. `s = r.f` (<<"a">> = "a") is TRUE in TLC (directional tuple-vs-string conversion),
    //     so `step' = 1` is reached (2 distinct states, exit 0).
    let dir = Fixture::new();
    let root_ok = dir.write(
        "FieldEqOrderOk.tla",
        "---- MODULE FieldEqOrderOk ----\n\
         VARIABLES r, s, step\n\
         Init == r = [f |-> \"a\"] /\\ s = <<\"a\">> /\\ step = 0\n\
         Next == step = 0 /\\ s = r.f /\\ step' = 1 /\\ UNCHANGED <<r, s>>\n\
         ====\n",
    );
    let cfg_ok = dir.write("FieldEqOrderOk.cfg", "INIT Init\nNEXT Next\n");
    let out_ok = invoke(&[
        "-workers",
        "1",
        "-deadlock",
        "-config",
        cfg_ok.to_str().unwrap(),
        root_ok.to_str().unwrap(),
    ]);
    checked(out_ok, 0, "2 distinct states found");

    // 1b. `r.f = s` ("a" = <<"a">>) raises TLC's incomparable-value eval error (exit 75).
    let root_err = dir.write(
        "FieldEqOrderErr.tla",
        "---- MODULE FieldEqOrderErr ----\n\
         VARIABLES r, s, step\n\
         Init == r = [f |-> \"a\"] /\\ s = <<\"a\">> /\\ step = 0\n\
         Next == step = 0 /\\ r.f = s /\\ step' = 1 /\\ UNCHANGED <<r, s>>\n\
         ====\n",
    );
    let cfg_err = dir.write("FieldEqOrderErr.cfg", "INIT Init\nNEXT Next\n");
    let out_err = invoke(&[
        "-workers",
        "1",
        "-deadlock",
        "-config",
        cfg_err.to_str().unwrap(),
        root_err.to_str().unwrap(),
    ]);
    assert_eq!(out_err.status.code(), Some(75));

    // 2. Guarded set-filter invariant with incomparable constant domain `{<<"a">>, "a"}`
    //    must raise TLC's binding-normalization error when guard flips TRUE, never caching a false pass.
    let root2 = dir.write(
        "GuardedSetFilterErr.tla",
        "---- MODULE GuardedSetFilterErr ----\n\
         EXTENDS Integers, TLC\n\
         VARIABLES g, f, b, s\n\
         Init == g = FALSE /\\ f = (<<\"a\">> :> 1) /\\ b = 0 /\\ s = {}\n\
         Next == /\\ g = FALSE /\\ g' = TRUE /\\ UNCHANGED <<f, b, s>>\n\
         Inv == g => {e \\in {<<\"a\">>, \"a\"} : f[e] <= b /\\ f[e] # 0} \\subseteq s\n\
         ====\n",
    );
    let cfg2 = dir.write(
        "GuardedSetFilterErr.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    for workers in ["1", "4"] {
        let out2 = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg2.to_str().unwrap(),
            root2.to_str().unwrap(),
        ]);
        assert_eq!(out2.status.code(), Some(75));
    }
}

#[test]
fn slot_except_expr_integer_cache_distinguishes_distinct_values_on_same_base() {
    let dir = Fixture::new();
    // Exercises `FastRhs::SlotExceptExpr` with two different integer RHS values
    // (`n = 1` and `n = 2`) applied to the exact same base function `f = <<0, 0>>`.
    // If `EXCEPT_CACHE` failed to key on `val_tag`, `f'[1]` would return stale `1`
    // when `n = 2`, missing states or violating `Inv`.
    let root = dir.write(
        "ExceptIntCache.tla",
        "---- MODULE ExceptIntCache ----\n\
         EXTENDS Integers\n\
         VARIABLES n, f, done\n\
         Init == n \\in {1, 2} /\\ f = <<0, 0>> /\\ done = FALSE\n\
         Next == /\\ ~done\n\
                 /\\ f' = [f EXCEPT ![1] = n]\n\
                 /\\ done' = TRUE\n\
                 /\\ UNCHANGED n\n\
         Inv == done => f[1] = n\n\
         ====\n",
    );
    let cfg = dir.write(
        "ExceptIntCache.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    for workers in ["1", "4"] {
        let out = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg.to_str().unwrap(),
            root.to_str().unwrap(),
        ]);
        checked(out, 0, "4 distinct states found");
    }
}

#[test]
fn guarded_const_set_membership_preserves_typed_model_mismatch_error() {
    let dir = Fixture::new();
    // TLC parity regression: `armed => x \in {B, A}` with `x = A_a`, `B = B_b`,
    // `A = A_a` must compare `B_b` first in source order and raise TLC's typed-model
    // comparison error (exit 75) when `armed` flips TRUE.
    let root = dir.write(
        "TypedModelSetErr.tla",
        "---- MODULE TypedModelSetErr ----\n\
         CONSTANTS A, B\n\
         VARIABLES armed, x\n\
         Init == armed = FALSE /\\ x = A\n\
         Next == ~armed /\\ armed' = TRUE /\\ UNCHANGED x\n\
         Inv == armed => x \\in {B, A}\n\
         ====\n",
    );
    let cfg = dir.write(
        "TypedModelSetErr.cfg",
        "CONSTANTS\n  A = A_a\n  B = B_b\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    for workers in ["1", "4"] {
        let out = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg.to_str().unwrap(),
            root.to_str().unwrap(),
        ]);
        assert_eq!(out.status.code(), Some(75));
    }

    // Regression: untyped `first` (`Aa`) followed by two distinct
    // typed model values (`C_c`, `B_b`) must still decline the fast path and raise exit 75.
    let root2 = dir.write(
        "UntypedFirstModelSetErr.tla",
        "---- MODULE UntypedFirstModelSetErr ----\n\
         CONSTANTS A, B, C\n\
         VARIABLES armed, x\n\
         Init == armed = FALSE /\\ x = B\n\
         Next == ~armed /\\ armed' = TRUE /\\ UNCHANGED x\n\
         Inv == armed => x \\in {A, C, B}\n\
         ====\n",
    );
    let cfg2 = dir.write(
        "UntypedFirstModelSetErr.cfg",
        "CONSTANTS\n  A = Aa\n  B = B_b\n  C = C_c\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    for workers in ["1", "4"] {
        let out = invoke(&[
            "-workers",
            workers,
            "-deadlock",
            "-config",
            cfg2.to_str().unwrap(),
            root2.to_str().unwrap(),
        ]);
        assert_eq!(out.status.code(), Some(75));
    }
}

#[test]
fn assume_only_config_checks_assumes_and_postcondition() {
    let dir = Fixture::new();
    let pass_tla = dir.write(
        "AssumePass.tla",
        "---- MODULE AssumePass ----\n\
         EXTENDS Naturals\n\
         CONSTANT N\n\
         a ** b == a * b\n\
         ASSUME N ** 2 = 8\n\
         Post == TRUE\n\
         ====\n",
    );
    let pass_cfg = dir.write("AssumePass.cfg", "CONSTANT N = 4\nPOSTCONDITION Post\n");
    let out = invoke(&[
        "-config",
        pass_cfg.to_str().unwrap(),
        pass_tla.to_str().unwrap(),
    ]);
    checked(
        out,
        0,
        "0 states generated, 0 distinct states found, 0 states left on queue.",
    );

    let fail_cfg = dir.write("AssumeFail.cfg", "CONSTANT N = 3\n");
    let out = invoke(&[
        "-config",
        fail_cfg.to_str().unwrap(),
        pass_tla.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(10));

    let half_cfg = dir.write("HalfSpec.cfg", "CONSTANT N = 4\nINIT Post\n");
    let out = invoke(&[
        "-config",
        half_cfg.to_str().unwrap(),
        pass_tla.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(151));
}
