use super::*;
use diodor_model::{Model, Program};
use diodor_search::{Outcome, Workers};
use diodor_syntax::module::parse_module;
use diodor_values::Value;

mod typed;

const COUNTER: &str = r"---- MODULE Counter ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == /\ x < 2 /\ x' = x + 1
Safe == x < 2
Keep == x < 2
KeepEdge == x' < 2
BadConstraint == IF x = 2 THEN 1 \div 0 = 0 ELSE TRUE
BadActionConstraint == IF x' = 2 THEN 1 \div 0 = 0 ELSE TRUE
MaxStep == [][x' < 2]_x
Goal == <>(x = 2)
OtherGoal == <>(x = 3)
InitialFail == x > 0
Fair == Init /\ [][Next]_x /\ WF_x(Next)
Later == Init /\ [][Next]_x /\ <>(x = 2)
BrokenVars == IF x = 1 THEN 1 \div 0 ELSE x
BrokenSpec == Init /\ [][Next]_BrokenVars
View == x % 2
====";

const ONE_STEP: &str = r"---- MODULE OneStep ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Spec == Init /\ [][Next]_x
Impossible == Spec /\ <>(x = 2) /\ ~<>(x = 2)
Safe == x = 0
InitialOK == x = 0
ActionOK == [][x' = 1]_x
InvariantOK == x < 2
Goal == []<>(x = 2)
====";

const CONSTRAINT_PROBE: &str = r"---- MODULE ConstraintProbe ----
EXTENDS TLC
VARIABLE x
Init == x = 0
Next == x' = 1
C == PrintT(0) /\ TRUE
ShortCircuit == TRUE \/ PrintT(0)
Deferred == (x = 0) /\ PrintT(x)
Reject == FALSE
====";

fn with_model<T>(source: &str, config: &str, run: impl FnOnce(&Model<'_, '_, '_, '_>) -> T) -> T {
    let modules = [parse_module(source).unwrap()];
    let program = Program::check(modules[0].name.text, &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse(config).unwrap();
    run(&executable.bind(&config).unwrap())
}

fn counter(values: &[i32]) -> Vec<ValueFrame> {
    values
        .iter()
        .map(|&x| ValueFrame::from([("x".into(), Value::int(x))]))
        .collect()
}

#[test]
fn verifies_the_generated_shortest_path_to_an_invariant_violation() {
    with_model(COUNTER, "INIT Init NEXT Next INVARIANT Safe", |model| {
        let native = Native::utf16();
        let report =
            ConfiguredProvider::new(model, native).check(Workers::Serial, false, false, &mut ());
        let Outcome::Violation {
            kind,
            witness: Some(witness),
        } = report.outcome
        else {
            panic!("expected a concrete invariant violation");
        };

        // Init fixes x to 0 and Next adds exactly 1. Safe first fails at x = 2.
        assert_eq!(witness.steps.len(), 2);
        let path: Vec<_> = std::iter::once(witness.initial.as_ref())
            .chain(witness.steps.iter().map(|step| step.target.as_ref()))
            .cloned()
            .collect();
        assert_eq!(kind, Violation::Invariant("Safe".into()));
        assert_eq!(
            verify(model, native, &path, Ending::Finite, Limits::default()).unwrap(),
            Verified::Finite(Some(kind)),
        );
    });
}

#[test]
fn checks_invariants_on_exact_paths_including_excluded_final_candidates() {
    for constraints in [
        "",
        "CONSTRAINT Keep",
        "ACTION_CONSTRAINT KeepEdge",
        "CONSTRAINT Keep ACTION_CONSTRAINT BadActionConstraint",
    ] {
        with_model(
            COUNTER,
            &format!("INIT Init NEXT Next INVARIANT Safe {constraints}"),
            |model| {
                assert!(matches!(
                    replay(model, &counter(&[0, 1, 2]), Ending::Finite),
                    Ok(Verified::Finite(Some(Violation::Invariant(name)))) if name == "Safe"
                ));
                assert!(matches!(
                    replay(model, &counter(&[0, 1]), Ending::Finite),
                    Ok(Verified::Finite(None))
                ));
                assert!(matches!(
                    replay(model, &counter(&[0, 2]), Ending::Finite),
                    Err(Error::MissingCandidate {
                        position: 1,
                        phase: Phase::Next
                    })
                ));
            },
        );
    }
}

#[test]
fn only_the_terminal_candidate_may_establish_a_safety_failure() {
    with_model(
        COUNTER,
        "INIT Init NEXT Next CONSTRAINT InitialFail PROPERTY InitialFail",
        |model| {
            let path = counter(&[0, 1]);
            assert_eq!(
                replay(model, &path[..1], Ending::Finite).unwrap(),
                Verified::Finite(Some(Violation::ImpliedInitialProperty(
                    "InitialFail".into()
                ))),
            );
            assert!(matches!(
                replay(model, &path, Ending::Finite),
                Err(Error::SafetyViolation { position: 0, .. })
            ));
        },
    );
}

#[test]
fn respects_failure_and_effect_order_within_a_generator() {
    let source = r"---- MODULE Ordered ----
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Good == x = 0 /\ x' = 1
Bad == x = 0 /\ x' = 2 /\ 1 \div 0 = 0
Effect == x = 0 /\ PrintT(x) /\ x' = 2
LateFailure == Good \/ Bad
EarlyFailure == Bad \/ Good
EarlyEffect == Effect \/ Good
Safe == x = 0
AlwaysSafe == x < 2
====";
    let path = counter(&[0, 1]);
    with_model(
        source,
        "INIT Init NEXT LateFailure INVARIANT Safe",
        |model| {
            assert_eq!(
                replay(model, &path, Ending::Finite).unwrap(),
                Verified::Finite(Some(Violation::Invariant("Safe".into()))),
            );
        },
    );
    for config in [
        "INIT Init NEXT EarlyFailure INVARIANT Safe",
        "INIT Init NEXT LateFailure INVARIANT AlwaysSafe",
    ] {
        with_model(source, config, |model| {
            assert!(matches!(
                replay(model, &path, Ending::Finite),
                Err(Error::Provider {
                    position: 1,
                    phase: Phase::Next,
                    ..
                })
            ));
        });
    }
    with_model(
        source,
        "INIT Init NEXT EarlyEffect INVARIANT Safe",
        |model| {
            assert!(matches!(
                replay(model, &path, Ending::Finite),
                Err(Error::Effect {
                    position: 1,
                    phase: Phase::Next
                })
            ));
        },
    );
}

#[test]
fn reports_invalid_incomplete_and_ambiguous_evidence() {
    with_model(COUNTER, "INIT Init NEXT Next PROPERTY Goal", |model| {
        let path = counter(&[0, 1]);
        let mut limits = Limits {
            max_candidates: 1,
            ..Limits::default()
        };
        assert!(matches!(
            verify(model, Native::utf16(), &path, Ending::Finite, limits),
            Err(Error::CandidateLimit {
                position: 1,
                phase: Phase::Next
            })
        ));
        limits.max_states = 1;
        assert!(matches!(
            verify(model, Native::utf16(), &path, Ending::Finite, limits),
            Err(Error::StateLimit)
        ));
        assert!(matches!(
            replay(model, &path, Ending::Loop(2)),
            Err(Error::LoopEntry(2))
        ));
        assert!(matches!(
            replay(model, &[ValueFrame::new()], Ending::Finite),
            Err(Error::StateShape(0))
        ));
        let wrong_variable = ValueFrame::from([("y".into(), Value::int(0))]);
        assert!(matches!(
            replay(model, &[wrong_variable], Ending::Finite),
            Err(Error::StateShape(0))
        ));
        assert!(matches!(
            replay(model, &path[1..], Ending::Finite),
            Err(Error::MissingCandidate {
                position: 0,
                phase: Phase::Init
            })
        ));
    });
    with_model(
        COUNTER,
        "INIT Init NEXT Next PROPERTY Goal OtherGoal",
        |model| {
            assert!(matches!(
                replay(model, &counter(&[0, 1]), Ending::Stutter),
                Err(Error::AmbiguousTemporal(names)) if names == ["Goal", "OtherGoal"]
            ));
        },
    );
    with_model(COUNTER, "INIT Init NEXT Next VIEW View", |model| {
        assert!(matches!(
            replay(model, &counter(&[0]), Ending::Finite),
            Err(Error::Unsupported(_))
        ));
    });
}

#[test]
fn honors_admission_errors_on_earlier_raw_candidates() {
    let source = r"---- MODULE Branch ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
One == x = 0 /\ x' = 1
Two == x = 0 /\ x' = 2
Next == One \/ Two
Keep == IF x = 1 THEN 1 \div 0 = 0 ELSE TRUE
Safe == x < 2
====";
    with_model(
        source,
        "INIT Init NEXT Next CONSTRAINT Keep INVARIANT Safe",
        |model| {
            assert!(matches!(
                replay(model, &counter(&[0, 2]), Ending::Finite),
                Err(Error::Provider {
                    position: 1,
                    phase: Phase::StateConstraint,
                    ..
                })
            ));
        },
    );
}

#[test]
fn effectful_temporal_labels_cannot_certify_a_violation() {
    let source = r"---- MODULE PrintGoal ----
EXTENDS TLC
VARIABLE x
Init == x = 0
Next == x' = 1
Goal == <>(PrintT(x) /\ x = 1)
====";
    with_model(source, "INIT Init NEXT Next PROPERTY Goal", |model| {
        assert!(matches!(
            replay(model, &counter(&[0]), Ending::Stutter),
            Err(Error::Unsupported(_))
        ));
    });
}

#[test]
fn rejects_printing_in_a_constant_action_constraint_probe() {
    with_model(
        CONSTRAINT_PROBE,
        "INIT Init NEXT Next ACTION_CONSTRAINT C CHECK_DEADLOCK FALSE",
        |model| {
            let result = replay(model, &counter(&[0]), Ending::Finite);
            assert!(
                matches!(
                    result,
                    Err(Error::Effect {
                        position: 0,
                        phase: Phase::Preprocess,
                    })
                ),
                "{result:?}"
            );
        },
    );
}

#[test]
fn finite_replay_allows_unused_and_unevaluated_printing() {
    let path = counter(&[0, 1]);
    for selection in [
        "",
        "ACTION_CONSTRAINT ShortCircuit",
        "ACTION_CONSTRAINT Deferred",
    ] {
        with_model(
            CONSTRAINT_PROBE,
            &format!("INIT Init NEXT Next CHECK_DEADLOCK FALSE {selection}"),
            |model| {
                assert_eq!(
                    replay(model, &path[..1], Ending::Finite).unwrap(),
                    Verified::Finite(None)
                );
            },
        );
    }
    with_model(
        CONSTRAINT_PROBE,
        "INIT Init NEXT Next ACTION_CONSTRAINT Deferred CHECK_DEADLOCK FALSE",
        |model| {
            assert!(matches!(
                replay(model, &path, Ending::Finite),
                Err(Error::Effect {
                    position: 1,
                    phase: Phase::ActionConstraint,
                })
            ));
        },
    );
}

#[test]
fn a_false_constant_constraint_remains_a_preprocessing_failure() {
    with_model(
        CONSTRAINT_PROBE,
        "INIT Init NEXT Next ACTION_CONSTRAINT Reject CHECK_DEADLOCK FALSE",
        |model| {
            assert!(matches!(
                replay(model, &counter(&[0]), Ending::Finite),
                Err(Error::Provider {
                    position: 0,
                    phase: Phase::Preprocess,
                    error: ProviderError::Native {
                        kind: diodor_search::NativeErrorKind::FalseConstraint,
                        diagnostic: Diagnostic::FalseConstraint(name),
                    },
                }) if name == "Reject"
            ));
        },
    );
}

#[test]
fn action_property_and_constraint_failure_keep_their_meanings() {
    with_model(
        COUNTER,
        "INIT Init NEXT Next PROPERTY MaxStep ACTION_CONSTRAINT KeepEdge",
        |model| {
            assert!(matches!(
                replay(model, &counter(&[0, 1, 2]), Ending::Finite),
                Ok(Verified::Finite(Some(Violation::ActionProperty(name)))) if name == "MaxStep"
            ));
        },
    );
    with_model(
        COUNTER,
        "INIT Init NEXT Next INVARIANT Safe CONSTRAINT BadConstraint",
        |model| {
            assert!(matches!(
                replay(model, &counter(&[0, 1, 2]), Ending::Finite),
                Err(Error::Provider {
                    position: 2,
                    phase: Phase::StateConstraint,
                    ..
                })
            ));
        },
    );
}

#[test]
fn deadlock_uses_raw_candidates_and_configured_switch() {
    for (config, deadlock) in [
        ("INIT Init NEXT Next", true),
        ("INIT Init NEXT Next CHECK_DEADLOCK FALSE", false),
    ] {
        with_model(COUNTER, config, |model| {
            assert!(matches!(
                replay(model, &counter(&[0, 1, 2]), Ending::Finite),
                Ok(Verified::Finite(result)) if matches!(result, Some(Violation::Deadlock)) == deadlock
            ));
        });
    }
    with_model(COUNTER, "INIT Init NEXT Next CONSTRAINT Keep", |model| {
        assert!(matches!(
            replay(model, &counter(&[0, 1]), Ending::Finite),
            Ok(Verified::Finite(None))
        ));
        assert!(matches!(
            replay(model, &counter(&[0, 1, 2]), Ending::Finite),
            Err(Error::Excluded { position: 2, .. })
        ));
    });
}

#[test]
fn finite_safety_prefix_can_have_an_unsatisfiable_temporal_residual() {
    let path = counter(&[0, 1]);
    with_model(
        ONE_STEP,
        "SPECIFICATION Impossible INVARIANT Safe PROPERTY Goal",
        |model| {
            assert_eq!(
                replay(model, &path, Ending::Finite).unwrap(),
                Verified::Finite(Some(Violation::Invariant("Safe".into()))),
            );
        },
    );
    with_model(
        ONE_STEP,
        "SPECIFICATION Impossible PROPERTY Goal",
        |model| {
            assert!(matches!(
                replay(model, &path, Ending::Stutter),
                Err(Error::SpecificationFalse)
            ));
        },
    );
}

#[test]
fn an_exact_tail_stutter_can_close_a_lasso_at_a_raw_deadlock() {
    with_model(ONE_STEP, "SPECIFICATION Spec PROPERTY Goal", |model| {
        let path = counter(&[0, 1]);
        assert_eq!(
            replay(model, &path, Ending::Finite).unwrap(),
            Verified::Finite(Some(Violation::Deadlock)),
        );
        let mut limits = Limits::default();
        limits.temporal.max_witness_edges = path.len();
        assert_eq!(
            verify(model, Native::utf16(), &path, Ending::Stutter, limits).unwrap(),
            Verified::Temporal(vec![("Goal".into(), false)]),
        );
        limits.temporal.max_witness_edges -= 1;
        assert!(matches!(
            verify(model, Native::utf16(), &path, Ending::Stutter, limits),
            Err(Error::TemporalKernel(
                diodor_temporal::Error::LimitExceeded(diodor_temporal::Resource::WitnessEdges)
            ))
        ));
        assert!(matches!(
            replay(model, &path, Ending::Loop(1)),
            Err(Error::MissingCandidate {
                position: 1,
                phase: Phase::Next,
            })
        ));
    });
}

#[test]
fn a_lasso_reports_temporal_level_properties_and_checks_safety_locally() {
    let path = counter(&[0, 1]);
    with_model(
        ONE_STEP,
        "SPECIFICATION Spec INVARIANT InvariantOK PROPERTY InitialOK ActionOK Goal",
        |model| {
            assert_eq!(
                replay(model, &path, Ending::Stutter).unwrap(),
                Verified::Temporal(vec![("ActionOK".into(), true), ("Goal".into(), false)]),
            );
        },
    );
    with_model(
        ONE_STEP,
        "SPECIFICATION Spec INVARIANT Safe PROPERTY InitialOK ActionOK Goal",
        |model| {
            assert!(matches!(
                replay(model, &path, Ending::Stutter),
                Err(Error::SafetyViolation {
                    position: 1,
                    violation: Violation::Invariant(name),
                }) if name == "Safe"
            ));
        },
    );
}

#[test]
fn source_stutter_fairness_and_residual_specification_are_checked() {
    for (config, expected) in [
        ("SPECIFICATION Fair PROPERTY Goal", "fairness"),
        ("SPECIFICATION Later PROPERTY Goal", "specification"),
    ] {
        with_model(COUNTER, config, |model| {
            let result = replay(model, &counter(&[0, 1]), Ending::Stutter);
            assert!(match expected {
                "fairness" => matches!(result, Err(Error::Unfair(_))),
                _ => matches!(result, Err(Error::SpecificationFalse)),
            });
            assert_temporal(model, &counter(&[0, 1, 2]), Ending::Stutter, true);
            assert!(matches!(
                replay(model, &counter(&[0, 1]), Ending::Loop(0)),
                Err(Error::MissingCandidate {
                    position: 0,
                    phase: Phase::Next
                })
            ));
        });
    }
    with_model(COUNTER, "SPECIFICATION BrokenSpec PROPERTY Goal", |model| {
        assert!(matches!(
            replay(model, &counter(&[0, 1]), Ending::Stutter),
            Err(Error::StutterEvaluation(_))
        ));
    });
}

fn replay(model: &Model<'_, '_, '_, '_>, path: &[ValueFrame], ending: Ending) -> Result<Verified> {
    verify(model, Native::utf16(), path, ending, Limits::default())
}

fn assert_temporal(
    model: &Model<'_, '_, '_, '_>,
    path: &[ValueFrame],
    ending: Ending,
    holds: bool,
) {
    let name = &model.properties[0].selected.configured_name.value;
    assert_eq!(
        replay(model, path, ending).unwrap(),
        Verified::Temporal(vec![(name.clone(), holds)]),
    );
}

#[test]
fn checks_the_closing_edge_and_distinguishes_weak_and_strong_fairness() {
    let source = r"---- MODULE Turn ----
VARIABLE x
Init == x = 0
Go == x = 0 /\ x' = 1
Return == x = 1 /\ x' = 0
Next == Go \/ Return
Serve == x = 0 /\ x' = 2
Weak == Init /\ [][Next]_x /\ WF_x(Serve)
Strong == Init /\ [][Next]_x /\ SF_x(Serve)
Returns == <> <<Return>>_x
Served == <>(x = 2)
====";
    with_model(
        source,
        "SPECIFICATION Weak PROPERTY Returns Served",
        |model| {
            let names = &model.properties;
            assert!(matches!(
                replay(model, &counter(&[0, 1]), Ending::Loop(0)),
                Ok(Verified::Temporal(truth)) if truth == [
                    (names[0].selected.configured_name.value.clone(), true),
                    (names[1].selected.configured_name.value.clone(), false),
                ]
            ));
        },
    );
    with_model(source, "SPECIFICATION Strong PROPERTY Served", |model| {
        assert!(matches!(
            replay(model, &counter(&[0, 1]), Ending::Loop(0)),
            Err(Error::Unfair(clauses)) if matches!(clauses.as_slice(), [Fairness::Strong(_)])
        ));
    });
}

const SYNC_RECOVERY: &str = r#"---- MODULE SyncRecovery ----
EXTENDS Naturals
CONSTANTS AllowFinish, RecordMark, CheckConsistent
VARIABLES pc, version, readVersion, marked, finished

vars == <<pc, version, readVersion, marked, finished>>

Init ==
    /\ pc = "start"
    /\ version = 0
    /\ readVersion = 0
    /\ marked = FALSE
    /\ finished = FALSE

Advance ==
    /\ pc = "start"
    /\ pc' = "sync"
    /\ version' = 1
    /\ readVersion' = 0
    /\ marked' = RecordMark
    /\ finished' = FALSE

Finish ==
    /\ pc = "sync"
    /\ AllowFinish
    /\ pc' = "done"
    /\ version' = version
    /\ readVersion' = version
    /\ marked' = marked
    /\ finished' = TRUE

Next == Advance \/ Finish
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

Consistent == CheckConsistent => (finished => marked)
EventuallyClean == <>(finished /\ ~marked)
StuckOrDone == <>(pc = "sync")
===="#;

#[test]
fn sync_recovery_paths_check_fairness_stutter_and_invariants() {
    let initial_unmarked = [
        sync_state("start", 0, 0, false, false),
        sync_state("sync", 1, 0, true, false),
        sync_state("done", 1, 1, true, true),
    ];
    with_model(
        SYNC_RECOVERY,
        "SPECIFICATION Spec\nCONSTANTS AllowFinish = TRUE RecordMark = TRUE CheckConsistent = FALSE\nPROPERTY EventuallyClean\n",
        |model| {
            assert_temporal(model, &initial_unmarked, Ending::Stutter, false);
            assert!(matches!(
                replay(model, &initial_unmarked[..2], Ending::Stutter),
                Err(Error::Unfair(_))
            ));
        },
    );
    with_model(
        SYNC_RECOVERY,
        "SPECIFICATION Spec\nCONSTANTS AllowFinish = FALSE RecordMark = TRUE CheckConsistent = FALSE\nPROPERTY StuckOrDone\n",
        |model| {
            // When AllowFinish is FALSE, Finish is disabled so stuttering at "sync" is fair.
            assert_temporal(model, &initial_unmarked[..2], Ending::Stutter, true);
            assert!(matches!(
                replay(model, &initial_unmarked, Ending::Stutter),
                Err(Error::MissingCandidate { position: 2, .. })
            ));
        },
    );
    with_model(
        SYNC_RECOVERY,
        "SPECIFICATION Spec\nCONSTANTS AllowFinish = TRUE RecordMark = FALSE CheckConsistent = TRUE\nINVARIANT Consistent\n",
        |model| {
            let unmarked = [
                sync_state("start", 0, 0, false, false),
                sync_state("sync", 1, 0, false, false),
                sync_state("done", 1, 1, false, true),
            ];
            let name = &model.invariants[0].configured_name.value;
            assert!(matches!(
                replay(model, &unmarked, Ending::Finite),
                Ok(Verified::Finite(Some(Violation::Invariant(actual)))) if &actual == name
            ));
        },
    );
}

fn sync_state(
    pc: &str,
    version: i32,
    read_version: i32,
    marked: bool,
    finished: bool,
) -> ValueFrame {
    ValueFrame::from([
        ("pc".into(), Value::string(pc)),
        ("version".into(), Value::int(version)),
        ("readVersion".into(), Value::int(read_version)),
        ("marked".into(), Value::bool(marked)),
        ("finished".into(), Value::bool(finished)),
    ])
}

const QUEUE_DRAIN: &str = r#"---- MODULE QueueDrain ----
CONSTANTS FairOrder
VARIABLES phase, epoch, pending, selected

vars == <<phase, epoch, pending, selected>>

Init ==
    /\ phase = "read"
    /\ epoch = "a"
    /\ pending = {"busy", "quiet"}
    /\ selected = "busy"

Select ==
    /\ phase = "read"
    /\ pending # {}
    /\ phase' = "lock"
    /\ selected' = IF FairOrder /\ "quiet" \in pending THEN "quiet"
                   ELSE IF "busy" \in pending THEN "busy"
                   ELSE "quiet"
    /\ UNCHANGED <<epoch, pending>>

RetryBusy ==
    /\ phase = "lock"
    /\ selected = "busy"
    /\ ~FairOrder
    /\ phase' = "read"
    /\ epoch' = IF epoch = "a" THEN "b" ELSE "a"
    /\ UNCHANGED <<pending, selected>>

Drain ==
    /\ phase = "lock"
    /\ (FairOrder \/ selected # "busy")
    /\ phase' = "read"
    /\ pending' = pending \ {selected}
    /\ UNCHANGED <<epoch, selected>>

Next == Select \/ RetryBusy \/ Drain
Spec ==
    /\ Init
    /\ [][Next]_vars
    /\ WF_vars(Select)
    /\ WF_vars(RetryBusy)
    /\ WF_vars(Drain)

QuietDrained == <>("quiet" \notin pending)
===="#;

#[test]
fn queue_drain_checks_synthetic_retry_lasso_and_drain_paths() {
    let both = &["busy", "quiet"];
    let busy = &["busy"];
    let retry_lasso = [
        queue_state("read", "a", both, "busy"),
        queue_state("lock", "a", both, "busy"),
        queue_state("read", "b", both, "busy"),
        queue_state("lock", "b", both, "busy"),
    ];
    with_model(
        QUEUE_DRAIN,
        "SPECIFICATION Spec\nCONSTANT FairOrder = FALSE\nPROPERTY QuietDrained\n",
        |model| {
            assert_temporal(model, &retry_lasso, Ending::Loop(0), false);
        },
    );
    with_model(
        QUEUE_DRAIN,
        "SPECIFICATION Spec\nCONSTANT FairOrder = TRUE\nPROPERTY QuietDrained\n",
        |model| {
            assert!(matches!(
                replay(model, &retry_lasso, Ending::Loop(0)),
                Err(Error::MissingCandidate { position: 1, .. })
            ));
            let drain = [
                queue_state("read", "a", both, "busy"),
                queue_state("lock", "a", both, "quiet"),
                queue_state("read", "a", busy, "quiet"),
                queue_state("lock", "a", busy, "busy"),
                queue_state("read", "a", &[], "busy"),
            ];
            assert_temporal(model, &drain, Ending::Stutter, true);
        },
    );
}

fn queue_state(phase: &str, epoch: &str, pending: &[&str], selected: &str) -> ValueFrame {
    ValueFrame::from([
        ("phase".into(), Value::string(phase)),
        ("epoch".into(), Value::string(epoch)),
        (
            "pending".into(),
            Value::set(pending.iter().map(|s| Value::string(*s))),
        ),
        ("selected".into(), Value::string(selected)),
    ])
}
