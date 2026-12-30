//! Integration tests for the typed `diodor` Rust library facade.

#![cfg(test)]

use std::fs;

use diodor::{
    CheckError, CheckOptions, CheckStatus, DefinitionKind, DefinitionLevel, LivenessSchedule,
    Sources, StateIdentity, StopReason, ViolationKind, Workers, check, inspect,
};
use tempfile::TempDir;

const COUNTER_SPEC: &str = "\
---- MODULE Counter ----
EXTENDS Integers
CONSTANT Max
VARIABLE x

Init == x = 0
Inc == x < Max /\\ x' = x + 1
Reset == x = Max /\\ x' = 0
Next == Inc \\/ Reset
TypeOK == x \\in 0..Max
Safe == x < Max
====
";

#[test]
fn in_memory_check_satisfies_invariant() {
    let sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    let cfg = "CONSTANT Max = 3\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let report = check(&sources, cfg, &CheckOptions::new()).expect("check succeeds");

    assert_eq!(
        report.status,
        CheckStatus::Satisfied,
        "expected satisfied status"
    );
    assert_eq!(report.distinct_states, 4, "expected 4 distinct states");
    assert_eq!(report.generated_states, 5, "expected 5 generated states");
    assert_eq!(report.depth, Some(4), "expected depth 4");
}

#[test]
fn in_memory_check_returns_invariant_counterexample() {
    let sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    let cfg = "CONSTANT Max = 2\nINIT Init\nNEXT Next\nINVARIANT Safe\n";
    let report = check(&sources, cfg, &CheckOptions::new()).expect("check returns report");

    let CheckStatus::Violated(counterexample) = report.status else {
        panic!("expected invariant violation, got {:?}", report.status);
    };
    assert_eq!(
        counterexample.kind,
        ViolationKind::Invariant("Safe".to_owned()),
        "expected Safe invariant violation"
    );
    assert_eq!(counterexample.loop_start, None, "safety trace has no loop");
    assert_eq!(counterexample.steps.len(), 3, "expected 3 states in trace");
    assert_eq!(
        counterexample.steps[0].action, None,
        "initial step has no action"
    );
    assert_eq!(
        counterexample.steps[0].assignments,
        vec![("x".to_owned(), "0".to_owned())],
        "initial state x = 0"
    );
    assert_eq!(
        counterexample.steps[2].assignments,
        vec![("x".to_owned(), "2".to_owned())],
        "violating state x = 2"
    );
}

#[test]
fn fingerprint_128_opt_in_matches_exact() {
    let sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    let cfg = "CONSTANT Max = 5\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let options = CheckOptions::new()
        .workers(Workers::Auto)
        .deadlock(true)
        .seed(42)
        .state_identity(StateIdentity::Fingerprint128);
    let report = check(&sources, cfg, &options).expect("fp128 check succeeds");

    assert_eq!(
        report.status,
        CheckStatus::Satisfied,
        "expected satisfied status in fp128 mode"
    );
    assert_eq!(report.distinct_states, 6, "expected 6 distinct states");
}

#[test]
fn max_states_stops_cleanly_as_incomplete() {
    let sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    let cfg = "CONSTANT Max = 100\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    let options = CheckOptions::new().max_states(5);
    let report = check(&sources, cfg, &options).expect("bounded check succeeds");

    assert_eq!(
        report.status,
        CheckStatus::Incomplete(StopReason::MaxStatesReached),
        "expected incomplete status"
    );
    assert_eq!(report.distinct_states, 5, "expected 5 distinct states");
}

#[test]
fn inspect_reports_variables_constants_and_levels() {
    let sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    let info = inspect(&sources).expect("inspect succeeds");

    assert_eq!(info.module, "Counter", "root module name");
    assert_eq!(info.variables, vec!["x".to_owned()], "state variables");
    assert_eq!(info.constants, vec!["Max".to_owned()], "constants");

    let inc = info
        .definitions
        .iter()
        .find(|def| def.name == "Inc")
        .expect("Inc operator present");
    assert_eq!(inc.kind, DefinitionKind::Operator, "Inc is an operator");
    assert_eq!(inc.arity, 0, "Inc arity");
    assert_eq!(inc.level, DefinitionLevel::Action, "Inc is action-level");
    assert_eq!(inc.module, "Counter", "Inc defining module");

    let type_ok = info
        .definitions
        .iter()
        .find(|def| def.name == "TypeOK")
        .expect("TypeOK operator present");
    assert_eq!(
        type_ok.level,
        DefinitionLevel::State,
        "TypeOK is state-level"
    );
}

#[test]
fn load_from_disk_and_check_liveness_final_only() {
    let dir = TempDir::new().expect("tempdir");
    let spec_path = dir.path().join("Live.tla");
    fs::write(
        &spec_path,
        "\
---- MODULE Live ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\\ [][Next]_x
EventuallyOne == <>(x = 1)
====
",
    )
    .expect("write spec");

    let sources = Sources::load(&spec_path, &[]).expect("load from disk");
    let options = CheckOptions::new()
        .deadlock(false)
        .liveness_schedule(LivenessSchedule::FinalOnly);
    let report = check(
        &sources,
        "SPECIFICATION Spec\nPROPERTY EventuallyOne\n",
        &options,
    )
    .expect("check");

    let CheckStatus::Violated(ce) = report.status else {
        panic!("expected temporal violation, got {:?}", report.status);
    };
    assert_eq!(
        ce.kind,
        ViolationKind::TemporalProperty("EventuallyOne".to_owned()),
        "expected EventuallyOne temporal violation"
    );
    assert_eq!(ce.loop_start, Some(0), "stuttering loop starts at state 0");
    assert!(!ce.steps.is_empty(), "lasso trace should be non-empty");
}

#[test]
fn typed_errors_do_not_leak_exit_codes() {
    let bad_sources = Sources::from_modules("Bad", [("Bad", "not valid tla+")]);
    assert!(
        matches!(inspect(&bad_sources), Err(CheckError::Syntax(_))),
        "expected typed syntax error"
    );

    let good_sources = Sources::from_modules("Counter", [("Counter", COUNTER_SPEC)]);
    assert!(
        matches!(
            check(&good_sources, "INVALID_DIRECTIVE ???", &CheckOptions::new()),
            Err(CheckError::Config(_))
        ),
        "expected typed config error"
    );
}

#[test]
fn check_supplies_the_bags_module() {
    let spec = "---- MODULE Spec ----\nEXTENDS Bags\nVARIABLE b\nInit == b = EmptyBag\n\
        Next == b' = SetToBag({1, 2})\nInv == BagCardinality(b (+) b) \\in {0, 4}\n====\n";
    let sources = Sources::from_modules("Spec", [("Spec", spec)]);
    let report = check(
        &sources,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        &CheckOptions::new(),
    )
    .unwrap();
    assert_eq!(report.status, CheckStatus::Satisfied);
    assert_eq!(report.distinct_states, 2);
}
