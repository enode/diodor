use super::*;
use crate::temporal::{self, ConcreteGraph};
use diodor_temporal::EdgeKind::{Step, Stutter};

const TWO_STATES: &str = r"---- MODULE TwoStates ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Go == x = 0 /\ x' = 1
Back == x = 1 /\ x' = 0
Stay == x = 0 /\ UNCHANGED x
RoundTrip == Go \/ Back
Next == Go \/ Stay
BrokenNext == Go \/ (x = 0 /\ x' = 2 /\ 1 \div 0 = 0)
Spec == Init /\ [][Go]_x
Weak == Init /\ [][Next]_x /\ WF_x(Next)
Strong == Init /\ [][Next]_x /\ SF_x(Next)
BrokenVars == IF x = 0 THEN 1 \div 0 ELSE x
Broken == Init /\ [][Go]_BrokenVars
AssumesStutter == Init /\ [][RoundTrip]_x /\ ((x' = x) \/ <>(x = 2))
MustAdvance == []((x' # x) \/ <>(x = 2))
Goal == ~((x' = x) /\ <>(x = 1))
KeepEdge == x' # x
BrokenConstraint == IF x' = 1 THEN 1 \div 0 = 0 ELSE TRUE
====";

fn typed(
    model: &Model<'_, '_, '_, '_>,
    path: &[ValueFrame],
    kinds: &[EdgeKind],
    entry: usize,
) -> Result<Verified> {
    verify_lasso_path(
        model,
        Native::utf16(),
        path,
        kinds,
        entry,
        Limits::default(),
    )
}

fn production_walk(
    graph: &ConcreteGraph,
    lasso: &Lasso,
) -> std::result::Result<(Vec<ValueFrame>, Vec<EdgeKind>, usize), &'static str> {
    let steps = graph.edges.as_ref().ok_or("missing retained edges")?;
    let initial = usize::try_from(lasso.initial.0).map_err(|_| "initial ID overflow")?;
    let node = graph.states.get(initial).ok_or("missing initial state")?;
    if node.depth != 1 || node.predecessor.is_some() {
        return Err("lasso does not start at an initial node");
    }
    let (&closing, cycle_steps) = lasso.cycle.split_last().ok_or("empty cycle")?;
    let entry = lasso.prefix.len();
    let declared_entry = usize::try_from(lasso.loop_entry.0).map_err(|_| "loop entry overflow")?;
    let mut current = initial;
    let mut path = vec![node.state.as_ref().clone()];
    let mut kinds = Vec::new();
    for (position, &EdgeId(id)) in lasso
        .prefix
        .iter()
        .chain(cycle_steps)
        .chain([&closing])
        .enumerate()
    {
        if position == entry && current != declared_entry {
            return Err("wrong loop entry");
        }
        let id = usize::try_from(id).map_err(|_| "edge ID overflow")?;
        let (from, to, target, kind) = if let Some(step) = steps.get(id) {
            (
                step.from.index(),
                step.to.index(),
                step.target.as_ref(),
                Step,
            )
        } else {
            let state = id - steps.len();
            let node = graph.states.get(state).ok_or("invalid implicit edge ID")?;
            (state, state, node.state.as_ref(), Stutter)
        };
        let source = graph.states.get(from).ok_or("invalid edge source ID")?;
        if from != current || !exact(&path[position], &source.state) || to >= graph.states.len() {
            return Err("edge endpoints disagree with the exact frame chain");
        }
        kinds.push(kind);
        if position == entry + cycle_steps.len() {
            if to != declared_entry || !exact(target, &path[entry]) {
                return Err("closing edge disagrees with exact loop entry");
            }
        } else {
            path.push(target.clone());
            current = to;
        }
    }
    Ok((path, kinds, entry))
}

#[test]
fn production_lasso_has_an_interior_stutter() {
    with_model(TWO_STATES, "SPECIFICATION Spec PROPERTY Goal", |model| {
        let native = Native::utf16();
        let mut provider = ConfiguredProvider::new(model, native);
        let compiled = provider.compile_temporal().unwrap().unwrap();
        let report = provider.check(Workers::Serial, true, true, &mut ());
        assert!(matches!(report.outcome, Outcome::Success));
        let (name, lasso) = temporal::check(&compiled, &report.graph).unwrap().unwrap();
        let (path, mut kinds, entry) = production_walk(&report.graph, &lasso).unwrap();
        assert_eq!(report.graph.states.len(), 2);
        assert!(kinds[..entry].starts_with(&[Stutter, Step]));
        for ending in [Ending::Finite, Ending::Stutter, Ending::Loop(entry)] {
            assert!(matches!(
                replay(model, &path, ending),
                Err(Error::MissingCandidate {
                    position: 1,
                    phase: Phase::Next
                })
            ));
        }
        assert_eq!(
            typed(model, &path, &kinds, entry).unwrap(),
            Verified::Temporal(vec![(name.into(), false)])
        );
        kinds[0] = Step;
        assert!(matches!(
            typed(model, &path, &kinds, entry),
            Err(Error::MissingCandidate {
                position: 1,
                phase: Phase::Next
            })
        ));
    });
}

#[test]
fn a_filtered_raw_self_step_and_a_stutter_have_different_admission() {
    with_model(
        TWO_STATES,
        "INIT Init NEXT Next ACTION_CONSTRAINT KeepEdge PROPERTY Goal",
        |model| {
            let path = counter(&[0, 0, 1]);
            assert_eq!(
                typed(model, &path, &[Stutter, Step, Stutter], 2).unwrap(),
                Verified::Temporal(vec![("Goal".into(), false)])
            );
            assert!(matches!(
                typed(model, &path, &[Step, Step, Stutter], 2),
                Err(Error::Excluded {
                    position: 1,
                    phase: Phase::ActionConstraint
                })
            ));
        },
    );
}

#[test]
fn repeatable_cycle_preserves_stutter_occurrences_and_the_entry_position() {
    with_model(
        TWO_STATES,
        "INIT Init NEXT RoundTrip PROPERTY MustAdvance",
        |model| {
            let ordinary = counter(&[0, 1]);
            assert_eq!(
                typed(model, &ordinary, &[Step, Step], 0).unwrap(),
                replay(model, &ordinary, Ending::Loop(0)).unwrap(),
            );
            assert_temporal(model, &ordinary, Ending::Loop(0), true);

            let path = counter(&[0, 1, 1, 1, 0, 1]);
            let kinds = [Step, Stutter, Stutter, Step, Step, Stutter];
            // The last edge closes to an earlier occurrence of the same state,
            // and the cycle subsequently returns to 0 through a raw step.
            assert_eq!(
                typed(model, &path, &kinds, 1).unwrap(),
                Verified::Temporal(vec![("MustAdvance".into(), false)]),
            );
        },
    );
}

#[test]
fn stutters_preserve_residual_action_atoms_and_check_the_subscript() {
    with_model(
        TWO_STATES,
        "SPECIFICATION AssumesStutter PROPERTY Goal",
        |model| {
            assert!(matches!(
                typed(model, &counter(&[0, 1]), &[Step, Step], 0),
                Err(Error::SpecificationFalse)
            ));
            assert_eq!(
                typed(model, &counter(&[0, 0, 1]), &[Stutter, Step, Step], 1).unwrap(),
                Verified::Temporal(vec![("Goal".into(), false)]),
            );
        },
    );
    with_model(TWO_STATES, "SPECIFICATION Broken PROPERTY Goal", |model| {
        assert!(matches!(
            typed(model, &counter(&[0, 0, 1]), &[Stutter, Step, Stutter], 2),
            Err(Error::StutterEvaluation(_))
        ));
    });
}

#[test]
fn a_stutter_exhausts_next_and_checks_raw_candidate_admission() {
    for (config, phase) in [
        ("INIT Init NEXT BrokenNext", Phase::Next),
        (
            "INIT Init NEXT Go ACTION_CONSTRAINT BrokenConstraint",
            Phase::ActionConstraint,
        ),
    ] {
        with_model(TWO_STATES, config, |model| {
            assert!(matches!(
                typed(model, &counter(&[0, 0, 1]), &[Stutter, Step, Stutter], 2),
                Err(Error::Provider { position: 1, phase: actual, .. }) if actual == phase
            ));
        });
    }
}

#[test]
fn neither_kind_of_self_edge_takes_an_enabled_fair_action() {
    for specification in ["Weak", "Strong"] {
        with_model(
            TWO_STATES,
            &format!("SPECIFICATION {specification} PROPERTY Goal"),
            |model| {
                for kind in [Step, Stutter] {
                    match typed(model, &counter(&[0, 0]), &[Stutter, kind], 1) {
                        Err(Error::Unfair(clauses)) if specification == "Weak" => {
                            assert!(matches!(clauses.as_slice(), [Fairness::Weak(_)]));
                        }
                        Err(Error::Unfair(clauses)) => {
                            assert!(matches!(clauses.as_slice(), [Fairness::Strong(_)]));
                        }
                        result => panic!(
                            "expected {specification} fairness to reject {kind:?}: {result:?}"
                        ),
                    }
                }
            },
        );
    }
}

#[test]
fn validates_tags_concrete_endpoints_and_existing_limits() {
    with_model(TWO_STATES, "SPECIFICATION Spec PROPERTY Goal", |model| {
        let path = counter(&[0, 1]);
        assert!(matches!(typed(model, &[], &[], 0), Err(Error::EmptyPath)));
        assert!(matches!(
            typed(model, &path, &[Step, Stutter], 2),
            Err(Error::LoopEntry(2))
        ));
        for kinds in [&[Step][..], &[Step, Stutter, Step]] {
            assert!(matches!(
                typed(model, &path, kinds, 1),
                Err(Error::Unsupported(_))
            ));
        }
        for (kinds, edge) in [([Stutter, Stutter], 0), ([Step, Stutter], 1)] {
            assert!(
                matches!(typed(model, &path, &kinds, 0), Err(Error::TemporalKernel(diodor_temporal::Error::InvalidStutter(id))) if id == EdgeId(edge))
            );
        }
        assert!(matches!(
            typed(model, &[ValueFrame::new()], &[Stutter], 0),
            Err(Error::StateShape(0))
        ));
        assert!(matches!(
            replay(model, &path, Ending::Finite),
            Ok(Verified::Finite(Some(Violation::Deadlock)))
        ));
        assert_eq!(
            typed(model, &path, &[Step, Stutter], 1).unwrap(),
            replay(model, &path, Ending::Stutter).unwrap(),
        );
        let path = counter(&[0, 0, 1]);
        let kinds = [Stutter, Step, Stutter];
        let check = |limits| verify_lasso_path(model, Native::utf16(), &path, &kinds, 2, limits);
        assert!(matches!(
            check(Limits {
                max_states: 2,
                ..Limits::default()
            }),
            Err(Error::StateLimit)
        ));
        assert!(matches!(
            check(Limits {
                max_candidates: 1,
                ..Limits::default()
            }),
            Err(Error::CandidateLimit {
                position: 1,
                phase: Phase::Next
            })
        ));
        let mut limits = Limits::default();
        limits.temporal.max_witness_edges = 2;
        assert!(matches!(
            check(limits),
            Err(Error::TemporalKernel(
                diodor_temporal::Error::LimitExceeded(diodor_temporal::Resource::WitnessEdges)
            ))
        ));
    });
    with_model(COUNTER, "INIT Init NEXT Next VIEW View", |model| {
        assert!(matches!(
            typed(model, &counter(&[0, 2]), &[Stutter, Stutter], 1),
            Err(Error::Unsupported("VIEW or SYMMETRY on a concrete path"))
        ));
    });
}
