use std::time::{Duration, Instant};

use diodor_model::Program;
use diodor_search::{Outcome, Workers};
use diodor_syntax::module::parse_module;
use diodor_temporal::verify_lasso;
use diodor_values::Native;

use super::*;
use crate::provider::ConfiguredProvider;

const RING: &str = r"---- MODULE Ring ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 24
Spec == Init /\ [][Next]_x
Fair == Spec /\ WF_x(Next)
Assumed == Spec /\ [] <> <<Next>>_x
Guarantee == \A n \in {0, 1, 2}: []<>(x = n)
Broken == \A n \in {0, 24, 25}: []<>(x = n)
====";

const ROOMY: Limits = Limits {
    max_allocated_bytes: 256 * 1024,
    deadline: None,
    max_formula_nodes: usize::MAX,
    max_product_states: usize::MAX,
    max_product_edges: usize::MAX,
    max_work: usize::MAX,
    max_witness_edges: usize::MAX,
};
const MEMORY: diodor_temporal::Error = diodor_temporal::Error::LimitExceeded(Resource::Memory);

fn with_model(
    spec: &str,
    property: &str,
    run: impl FnOnce(&CompiledTemporal<'_, '_, '_, '_>, &ConcreteGraph, &Graph),
) {
    let modules = [parse_module(RING).unwrap()];
    let program = Program::check(modules[0].name.text, &modules).unwrap();
    let executable = program.lower().unwrap();
    let config_text = format!("SPECIFICATION {spec} PROPERTY {property}");
    let config = diodor_config::parse(&config_text).unwrap();
    let model = executable.bind(&config).unwrap();
    let mut provider = ConfiguredProvider::new(&model, Native::utf16());
    let compiled = provider.compile_temporal().unwrap().unwrap();
    let report = provider.check(Workers::Serial, false, true, &mut ());
    assert!(matches!(report.outcome, Outcome::Success));
    let graph = labeled_graph(&compiled, &report.graph, ROOMY, 1).unwrap();
    run(&compiled, &report.graph, &graph);
}

// Find the byte immediately below the whole check's minimum peak budget.
// This keeps the fixture independent of allocator accounting and word size.
fn below_whole_peak(graph: &Graph, goal: &Formula, fairness: &[Fairness]) -> Limits {
    diodor_temporal::check(graph, goal, fairness, ROOMY).expect("the high-budget control must fit");
    let (mut low, mut high) = (0, ROOMY.max_allocated_bytes);
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        let limits = Limits {
            max_allocated_bytes: mid,
            ..ROOMY
        };
        match diodor_temporal::check(graph, goal, fairness, limits) {
            Ok(_) => high = mid,
            Err(MEMORY) => low = mid,
            Err(error) => panic!("unexpected kernel error: {error}"),
        }
    }
    Limits {
        max_allocated_bytes: low,
        ..ROOMY
    }
}

#[test]
fn conjunction_retries_under_shared_fairness() {
    with_model("Fair", "Guarantee", |compiled, source, graph| {
        let goal = compiled.goal(&compiled.properties()[0]);
        let fairness = compiled.fairness();
        let Formula::And(parts) = &goal else {
            panic!("the compiler must expand the finite universal property");
        };
        assert_eq!(parts.len(), 3);
        assert_eq!(source.states.len(), 24);
        assert_eq!(fairness.len(), 1);
        let limits = below_whole_peak(graph, &goal, fairness);
        assert_eq!(
            diodor_temporal::check(graph, &goal, fairness, limits),
            Err(MEMORY)
        );
        for part in parts {
            assert_eq!(
                diodor_temporal::check(graph, part, fairness, limits),
                Ok(Verdict::Holds)
            );
        }
        assert!(matches!(
            diodor_temporal::check(graph, &goal, &[], ROOMY),
            Ok(Verdict::Violated(_))
        ));
        let whole = diodor_temporal::check(graph, &goal, fairness, ROOMY).unwrap();
        assert_eq!(whole, Verdict::Holds);
        assert_eq!(
            check_goal(graph, &goal, fairness, limits, false).unwrap(),
            whole
        );
    });
}

#[test]
fn conjunction_replays_a_fair_violation_and_preserves_completed_witness() {
    with_model("Fair", "Broken", |compiled, source, graph| {
        let goal = compiled.goal(&compiled.properties()[0]);
        let fairness = compiled.fairness();
        let Formula::And(parts) = &goal else {
            panic!("expected the expanded conjunction");
        };
        let limits = below_whole_peak(graph, &goal, fairness);
        assert_eq!(
            diodor_temporal::check(graph, &goal, fairness, limits),
            Err(MEMORY)
        );
        assert_eq!(
            diodor_temporal::check(graph, &parts[0], fairness, limits),
            Ok(Verdict::Holds)
        );
        for part in &parts[1..] {
            assert!(matches!(
                diodor_temporal::check(graph, part, fairness, limits),
                Ok(Verdict::Violated(_))
            ));
        }
        let Verdict::Violated(whole) =
            diodor_temporal::check(graph, &goal, fairness, ROOMY).unwrap()
        else {
            panic!("expected a monolithic violation");
        };
        assert_eq!(check(compiled, source).unwrap(), Some(("Broken", whole)));

        let Verdict::Violated(retried) = check_goal(graph, &goal, fairness, limits, false).unwrap()
        else {
            panic!("expected a violation after retry");
        };
        let replay = verify_lasso(graph, &goal, fairness, &retried, limits).unwrap();
        assert!(replay.is_counterexample());
    });
}

#[test]
fn conjunction_keeps_the_residual_specification_antecedent() {
    with_model("Assumed", "Guarantee", |compiled, _, graph| {
        let goal = compiled.goal(&compiled.properties()[0]);
        let Formula::Implies(antecedent, consequent) = &goal else {
            panic!("expected a residual specification implication");
        };
        let Formula::And(parts) = consequent.as_ref() else {
            panic!("expected the expanded conjunction");
        };
        let fairness = compiled.fairness();
        assert!(matches!(
            diodor_temporal::check(graph, consequent, fairness, ROOMY),
            Ok(Verdict::Violated(_))
        ));
        let limits = below_whole_peak(graph, &goal, fairness);
        for part in parts {
            let goal = Formula::Implies(antecedent.clone(), Box::new(part.clone()));
            assert_eq!(
                diodor_temporal::check(graph, &goal, fairness, limits),
                Ok(Verdict::Holds)
            );
        }
        let whole = diodor_temporal::check(graph, &goal, fairness, ROOMY).unwrap();
        assert_eq!(whole, Verdict::Holds);
        assert_eq!(
            check_goal(graph, &goal, fairness, limits, true).unwrap(),
            whole
        );
    });
}

#[test]
fn conjunction_leaves_other_shapes_and_explicit_limits_unchanged() {
    with_model("Fair", "Guarantee", |compiled, _, graph| {
        let goal = compiled.goal(&compiled.properties()[0]);
        let fairness = compiled.fairness();
        let Formula::And(parts) = &goal else {
            panic!("expected the expanded conjunction");
        };
        for ineligible in [
            Formula::Or(parts.clone()),
            Formula::Always(Box::new(goal.clone())),
            Formula::Not(Box::new(goal.clone())),
            Formula::Implies(Box::new(Formula::True), Box::new(goal.clone())),
            Formula::And(vec![goal.clone()]),
            Formula::And(vec![goal.clone(), Formula::True]),
        ] {
            let limits = below_whole_peak(graph, &ineligible, fairness);
            assert!(
                matches!(
                    check_goal(graph, &ineligible, fairness, limits, false),
                    Err(Error::Kernel(MEMORY))
                ),
                "unexpected retry of {ineligible:?}"
            );
        }

        let limits = below_whole_peak(graph, &goal, fairness);
        for explicit in [
            Limits {
                max_formula_nodes: 100,
                ..limits
            },
            Limits {
                max_product_states: 10_000,
                ..limits
            },
            Limits {
                max_product_edges: 10_000,
                ..limits
            },
            Limits {
                max_work: 1_000_000,
                ..limits
            },
            Limits {
                max_witness_edges: 10_000,
                ..limits
            },
            Limits {
                deadline: Some(Instant::now() + Duration::from_secs(60)),
                ..limits
            },
        ] {
            assert_eq!(
                diodor_temporal::check(graph, &goal, fairness, explicit),
                Err(MEMORY)
            );
            assert!(matches!(
                check_goal(graph, &goal, fairness, explicit, false),
                Err(Error::Kernel(MEMORY))
            ));
        }

        let truncated = Limits {
            max_product_edges: 1,
            ..ROOMY
        };
        assert!(matches!(
            check_goal(graph, &goal, fairness, truncated, false),
            Err(Error::Kernel(diodor_temporal::Error::LimitExceeded(
                Resource::ProductEdges
            )))
        ));
    });
}

#[test]
fn conjunction_cannot_succeed_with_an_unfinished_arm_or_missing_edges() {
    with_model("Fair", "Guarantee", |compiled, _, graph| {
        let goal = compiled.goal(&compiled.properties()[0]);
        let fairness = compiled.fairness();
        let limits = below_whole_peak(graph, &goal, fairness);
        let easy = Formula::Eventually(Box::new(Formula::True));
        let unfinished = Formula::And(vec![easy.clone(), goal.clone()]);
        assert_eq!(
            diodor_temporal::check(graph, &easy, fairness, limits),
            Ok(Verdict::Holds)
        );
        assert_eq!(
            diodor_temporal::check(graph, &goal, fairness, limits),
            Err(MEMORY)
        );
        assert_eq!(
            diodor_temporal::check(graph, &unfinished, fairness, limits),
            Err(MEMORY)
        );
        assert!(matches!(
            check_goal(graph, &unfinished, fairness, limits, false),
            Err(Error::Kernel(MEMORY))
        ));
        assert!(matches!(
            check(
                compiled,
                &ConcreteGraph {
                    states: Vec::new(),
                    edges: None
                }
            ),
            Err(Error::MissingEdges)
        ));
    });
}

#[test]
fn bfs_fairness_witness_reuse_handles_quantified_stutter_constrained_and_failing_lassos() {
    let spec_src = r"---- MODULE BfsFairReuse ----
EXTENDS Naturals, FiniteSets
VARIABLES x, done
vars == <<x, done>>
Actors == {1, 2}
Step(p) == /\ p \notin done /\ x' = p /\ done' = done \cup {p}
Reset == /\ done = Actors /\ x' = 0 /\ done' = {}
Stutter == /\ x' = x /\ done' = done
Next == (\E p \in Actors : Step(p)) \/ Reset \/ Stutter
Init == x = 0 /\ done = {}
Fair == Init /\ [][Next]_vars /\ (\A p \in Actors : WF_vars(Step(p))) /\ WF_vars(Reset)
UnfairReset == Init /\ [][Next]_vars /\ (\A p \in Actors : WF_vars(Step(p)))
Limit == x <= 1
AllReached == \A p \in Actors : []<>(p \in done)
ReachZero == []<>(x = 0)
ReachTwo == []<>(2 \in done)
====";
    let modules = [parse_module(spec_src).unwrap()];
    let program = Program::check(modules[0].name.text, &modules).unwrap();
    let executable = program.lower().unwrap();

    // 1. Unconstrained: all 3 fairness clauses match Next ordinals and AllReached holds.
    let cfg_ok = diodor_config::parse("SPECIFICATION Fair\nPROPERTY AllReached").unwrap();
    let model_ok = executable.bind(&cfg_ok).unwrap();
    let mut prov_ok = ConfiguredProvider::new(&model_ok, Native::utf16());
    let compiled_ok = prov_ok.compile_temporal().unwrap().unwrap();
    assert_eq!(compiled_ok.fairness_next_ordinals().len(), 3);
    assert!(
        compiled_ok
            .fairness_next_ordinals()
            .iter()
            .all(Option::is_some),
        "expected all quantified and nullary fairness actions to match Next ordinals"
    );
    let rep_ok = prov_ok.check(Workers::Serial, false, true, &mut ());
    assert!(matches!(rep_ok.outcome, Outcome::Success));
    assert_eq!(check(&compiled_ok, &rep_ok.graph).unwrap(), None);

    // 2. Failing lasso: without WF(Reset), stuttering at done = Actors violates []<>(x = 0).
    let cfg_fail = diodor_config::parse("SPECIFICATION UnfairReset\nPROPERTY ReachZero").unwrap();
    let model_fail = executable.bind(&cfg_fail).unwrap();
    let mut prov_fail = ConfiguredProvider::new(&model_fail, Native::utf16());
    let compiled_fail = prov_fail.compile_temporal().unwrap().unwrap();
    assert_eq!(compiled_fail.fairness_next_ordinals().len(), 2);
    assert!(
        compiled_fail
            .fairness_next_ordinals()
            .iter()
            .all(Option::is_some)
    );
    let rep_fail = prov_fail.check(Workers::Serial, false, true, &mut ());
    assert!(matches!(rep_fail.outcome, Outcome::Success));
    assert!(check(&compiled_fail, &rep_fail.graph).unwrap().is_some());

    // 3. Constrained model: BFS witness reuse MUST be disabled so constrained-out Step(2)
    // stays enabled in (x = 1, done = {1}), making WF_vars(Step(2)) rule out stuttering.
    let cfg_con =
        diodor_config::parse("SPECIFICATION Fair\nCONSTRAINT Limit\nPROPERTY ReachTwo").unwrap();
    let model_con = executable.bind(&cfg_con).unwrap();
    let mut prov_con = ConfiguredProvider::new(&model_con, Native::utf16());
    let compiled_con = prov_con.compile_temporal().unwrap().unwrap();
    assert!(
        compiled_con
            .fairness_next_ordinals()
            .iter()
            .all(Option::is_none),
        "BFS witness reuse must be disabled when CONSTRAINT is present"
    );
    let rep_con = prov_con.check(Workers::Serial, false, true, &mut ());
    assert!(matches!(rep_con.outcome, Outcome::Success));
    assert_eq!(check(&compiled_con, &rep_con.graph).unwrap(), None);
}
