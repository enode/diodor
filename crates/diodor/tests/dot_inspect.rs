//! Integration tests for DOT state graph dumps, `diodor inspect`, `--max-states`, and `-I`.

#![cfg(test)]

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

use serde::Deserialize;
use tempfile::TempDir;

struct Fixture(TempDir);

impl Fixture {
    fn new() -> Self {
        Self(TempDir::new().expect("create temp dir"))
    }

    fn write(&self, relative: &str, content: &str) -> PathBuf {
        let path = self.0.path().join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&path, content).expect("write fixture file");
        path
    }

    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(self.0.path())
            .args(args)
            .output()
            .expect("run diodor")
    }
}

#[derive(Debug, Deserialize)]
struct InspectJson {
    module: String,
    variables: Vec<String>,
    constants: Vec<String>,
    definitions: Vec<DefinitionJson>,
}

#[derive(Debug, Deserialize)]
struct DefinitionJson {
    name: String,
    kind: String,
    arity: usize,
    level: u8,
    module: String,
}

#[test]
fn dump_dot_actionlabels_matches_tlc_format() {
    let dir = Fixture::new();
    dir.write(
        "Toggle.tla",
        r#"---- MODULE Toggle ----
VARIABLES on, label
Init == /\ on = FALSE
        /\ label = "hi \"there\""
FlipOn == /\ ~on
          /\ on' = TRUE
          /\ label' = label
FlipOff == /\ on
           /\ on' = FALSE
           /\ label' = label
Next == FlipOn \/ FlipOff
====
"#,
    );
    dir.write("Toggle.cfg", "INIT Init\nNEXT Next\n");

    let output = dir.invoke(&[
        "-workers",
        "1",
        "-dump",
        "dot,actionlabels",
        "graph",
        "Toggle.tla",
    ]);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");

    let dot = fs::read_to_string(dir.0.path().join("graph.dot")).expect("read graph.dot");
    assert!(dot.starts_with("digraph DiskGraph {\n"), "{dot}");
    // Initial state has `,style = filled` and escaped quotes/backslashes.
    assert!(
        dot.contains(
            r#"0 [label="/\\ on = FALSE\n/\\ label = \"hi \\\"there\\\"\"",style = filled];"#
        ),
        "{dot}"
    );
    // Non-initial state does not have `,style = filled`.
    assert!(
        dot.contains(r#"1 [label="/\\ on = TRUE\n/\\ label = \"hi \\\"there\\\"\""];"#),
        "{dot}"
    );
    // Action labels on edges.
    assert!(dot.contains(r#"0 -> 1 [label="FlipOn"];"#), "{dot}");
    assert!(dot.contains(r#"1 -> 0 [label="FlipOff"];"#), "{dot}");
}

#[test]
fn dump_dot_without_actionlabels_emits_unlabeled_edges_and_keeps_dot_extension() {
    let dir = Fixture::new();
    dir.write(
        "Single.tla",
        r"---- MODULE Single ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Step == x' = 1 - x
====
",
    );
    dir.write("Single.cfg", "INIT Init\nNEXT Step\n");

    let output = dir.invoke(&["-dump", "dot", "out.dot", "Single.tla"]);
    assert!(output.status.success(), "{output:?}");

    let dot = fs::read_to_string(dir.0.path().join("out.dot")).expect("read out.dot");
    assert!(dot.contains("0 [label=\"x = 0\",style = filled];"), "{dot}");
    assert!(dot.contains("1 [label=\"x = 1\"];"), "{dot}");
    assert!(dot.contains("0 -> 1;\n"), "{dot}");
    assert!(dot.contains("1 -> 0;\n"), "{dot}");
    assert!(!dot.contains("[label=\"Step\"]"), "{dot}");
}

#[test]
fn inspect_json_reports_variables_constants_and_sany_levels() {
    let dir = Fixture::new();
    dir.write(
        "Base.tla",
        r"---- MODULE Base ----
EXTENDS Naturals
CONSTANT Limit
VARIABLE count
BaseInit == count = 0
====
",
    );
    dir.write(
        "Spec.tla",
        r"---- MODULE Spec ----
EXTENDS Base
VARIABLE flag
ConstOp == Limit + 1
StateOp == count < Limit /\ flag = FALSE
ActionOp == count' = count + 1 /\ flag' = ~flag
TemporalOp == <>[](count = Limit)
ParamOp(a) == a + count
Spec == BaseInit /\ flag = FALSE /\ [][ActionOp]_<<count, flag>>
====
",
    );

    let output = dir.invoke(&["inspect", "--json", "Spec.tla"]);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");

    let parsed: InspectJson = serde_json::from_slice(&output.stdout).expect("parse inspect JSON");
    assert_eq!(parsed.module, "Spec");
    assert_eq!(parsed.variables, vec!["count", "flag"]);
    assert_eq!(parsed.constants, vec!["Limit"]);

    let find = |name: &str| {
        parsed
            .definitions
            .iter()
            .find(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing definition {name} in {:?}", parsed.definitions))
    };

    assert_eq!(find("Limit").kind, "constant");
    assert_eq!(find("Limit").level, 0);
    assert_eq!(find("Limit").module, "Base");
    assert_eq!(find("count").kind, "variable");
    assert_eq!(find("count").level, 1);
    assert_eq!(find("count").module, "Base");
    assert_eq!(find("flag").kind, "variable");
    assert_eq!(find("flag").level, 1);
    assert_eq!(find("flag").module, "Spec");
    assert_eq!(find("ConstOp").level, 0);
    assert_eq!(find("StateOp").level, 1);
    assert_eq!(find("ActionOp").level, 2);
    assert_eq!(find("TemporalOp").level, 3);
    assert_eq!(find("ParamOp").arity, 1);
    assert_eq!(find("ParamOp").level, 1);
    assert_eq!(find("Spec").level, 3);
}

#[test]
fn max_states_bounds_bfs_cleanly_and_supports_dot_dump() {
    let dir = Fixture::new();
    dir.write(
        "Counter.tla",
        r"---- MODULE Counter ----
EXTENDS Naturals
VARIABLE n
Init == n = 0
Inc == n < 1000 /\ n' = n + 1
====
",
    );
    dir.write("Counter.cfg", "INIT Init\nNEXT Inc\n");

    let output = dir.invoke(&[
        "-workers",
        "1",
        "-deadlock",
        "--max-states",
        "5",
        "-dump",
        "dot,actionlabels",
        "bounded",
        "Counter.tla",
    ]);
    assert_eq!(output.status.code(), Some(4), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(stdout.contains("search is incomplete"), "{stdout}");
    assert!(
        !stdout.contains("Model checking completed. No error has been found."),
        "{stdout}"
    );
    assert!(!stdout.contains("complete state graph search"), "{stdout}");
    assert!(stdout.contains("5 distinct states found"), "{stdout}");

    let dot = fs::read_to_string(dir.0.path().join("bounded.dot")).expect("read bounded.dot");
    assert!(dot.contains("0 [label=\"n = 0\",style = filled];"), "{dot}");
    assert!(dot.contains("4 [label=\"n = 4\"];"), "{dot}");
    assert!(!dot.contains("5 [label="), "{dot}");
}

#[test]
fn max_states_exits_zero_when_full_state_space_fits_within_limit() {
    let dir = Fixture::new();
    dir.write(
        "SmallCounter.tla",
        r"---- MODULE SmallCounter ----
EXTENDS Naturals
VARIABLE n
Init == n = 0
Inc == IF n < 3 THEN n' = n + 1 ELSE n' = 0
====
",
    );
    dir.write("SmallCounter.cfg", "INIT Init\nNEXT Inc\n");

    let output = dir.invoke(&["-workers", "1", "--max-states", "10", "SmallCounter.tla"]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(
        stdout.contains("Model checking completed. No error has been found."),
        "{stdout}"
    );
    assert!(
        stdout.contains("4 distinct states found, 0 states left on queue."),
        "{stdout}"
    );
}

#[test]
fn max_states_fingerprint_mode_reports_incomplete_and_complete_accurately() {
    let dir = Fixture::new();
    dir.write(
        "FpCounter.tla",
        r"---- MODULE FpCounter ----
EXTENDS Naturals
VARIABLE n
Init == n = 0
Inc == IF n < 50 THEN n' = n + 1 ELSE n' = 0
====
",
    );
    dir.write("FpCounter.cfg", "INIT Init\nNEXT Inc\n");

    let truncated = dir.invoke(&[
        "--fingerprint",
        "-workers",
        "1",
        "--max-states",
        "5",
        "FpCounter.tla",
    ]);
    assert_eq!(truncated.status.code(), Some(4), "{truncated:?}");
    let trunc_out = String::from_utf8(truncated.stdout).expect("utf8 stdout");
    assert!(trunc_out.contains("search is incomplete"), "{trunc_out}");
    assert!(
        !trunc_out.contains("Model checking completed. No error has been found."),
        "{trunc_out}"
    );

    let completed = dir.invoke(&[
        "--fingerprint",
        "-workers",
        "1",
        "--max-states",
        "100",
        "FpCounter.tla",
    ]);
    assert!(completed.status.success(), "{completed:?}");
    let done_out = String::from_utf8(completed.stdout).expect("utf8 stdout");
    assert!(
        done_out.contains("Model checking completed. No error has been found."),
        "{done_out}"
    );
    assert!(
        done_out.contains("51 distinct states found, 0 states left on queue."),
        "{done_out}"
    );
}

#[test]
fn library_flag_resolves_extends_from_other_directory_with_print_t_and_dot() {
    let dir = Fixture::new();
    let spec_dir = dir.0.path().join("specs");
    dir.write(
        "specs/Light.tla",
        r#"---- MODULE Light ----
VARIABLE color
Init == color = "red"
Next == color' = IF color = "red" THEN "green" ELSE "red"
Safe == color # "green"
====
"#,
    );
    dir.write(
        "work/ChartRun.tla",
        r#"---- MODULE ChartRun ----
EXTENDS Light, TLC
ChartBroken == IF ~Safe THEN {"Safe"} ELSE {}
ChartMark == ChartBroken = {} \/ PrintT(<<"tag", <<color>>, ChartBroken>>)
====
"#,
    );
    dir.write(
        "work/ChartRun.cfg",
        "INIT Init\nNEXT Next\nINVARIANT ChartMark\n",
    );

    let output = dir.invoke(&[
        "-workers",
        "1",
        "-deadlock",
        "-I",
        spec_dir.to_str().expect("utf8 path"),
        "-config",
        "work/ChartRun.cfg",
        "-dump",
        "dot,actionlabels",
        "work/graph",
        "work/ChartRun.tla",
    ]);
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(
        stdout.contains(r#"<<"tag", <<"green">>, {"Safe"}>>"#),
        "{stdout}"
    );
    let dot = fs::read_to_string(dir.0.path().join("work/graph.dot")).expect("read graph.dot");
    assert!(
        dot.contains(r#"0 [label="color = \"red\"",style = filled];"#),
        "{dot}"
    );
    assert!(dot.contains(r#"1 [label="color = \"green\""];"#), "{dot}");
    assert!(dot.contains(r#"0 -> 1 [label="Next"];"#), "{dot}");
}
