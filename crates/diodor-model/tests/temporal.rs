//! Checks temporal compilation and labels consumed by the graph kernels.

#![cfg(test)]

use diodor_eval::ValueFrame;
use diodor_model::{
    DiagnosticKind, Location, Program,
    temporal::{EdgeInput, PropertyClass},
};
use diodor_syntax::module::parse_module;
use diodor_temporal::{
    Completeness, EdgeId, EdgeKind, Fairness, Formula, Graph, GraphInput, Lasso, Limits, StateId,
    Verdict, check, verify_lasso,
};
use diodor_values::{ArithmeticError, Native, Value};

#[test]
fn preserves_instantiated_binders_calls_and_state_predicates() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLE x
Init == x = 0
Next == x' = 1
Stable(p) == <>[]p
With(Apply(_), p) == Apply(p)
Helper(n) ==
    LET P(p) == With(Stable, p)
    IN P(IF x = n THEN \A k \in {n}: k = x ELSE FALSE)
Guarantee ==
    \A <<n, m>> \in {<<0, 1>>, <<1, 0>>}: Helper(n) => ((x = m) ~> (x = n))
Alias == Guarantee
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next PROPERTY Alias").unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    let [property] = compiled.properties() else {
        panic!("expected one property")
    };
    assert_eq!(property.class, PropertyClass::ProperTemporal);
    assert_eq!(property.selection.configured_name.value, "Alias");
    let declaration = program.declaration(property.selection.declaration);
    assert_eq!(
        (declaration.name, declaration.span.unwrap().start.line),
        (Some("Alias"), 12)
    );
    let Formula::And(instances) = &property.formula else {
        panic!("expected quantifier instances")
    };
    assert_eq!(instances.len(), 2);
    for formula in instances {
        let Formula::Implies(premise, conclusion) = formula else {
            panic!("expected implication")
        };
        assert!(matches!(premise.as_ref(), Formula::Eventually(always)
            if matches!(always.as_ref(), Formula::Always(atom)
                if matches!(atom.as_ref(), Formula::State(_)))));
        assert!(matches!(conclusion.as_ref(), Formula::LeadsTo(_, _)));
    }
    assert_eq!(compiled.state_atoms().len(), 6);
    let zero = compiled.evaluate_state(StateId(0), &state(0)).unwrap();
    let one = compiled.evaluate_state(StateId(1), &state(1)).unwrap();
    assert_eq!(zero.atoms, [true, false, true, false, true, false]);
    assert_eq!(one.atoms, [false, true, false, true, false, true]);
}

#[test]
fn uses_concrete_edges_and_unconstrained_enabledness_in_both_kernels() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLE x
Init == x = 0
Next == x' = x
Admitted == x = 0
AdmittedEdge == x' = x
Move(n) == x = 0 /\ x' \in {0, n}
Square == [x' = 1]_x
Fair(n) == LET F(a) == WF_x(a) IN F(Move(n))
Spec == Init /\ [][Next]_x
             /\ (\A n \in {1}: Fair(n))
             /\ SF_x(Move(1))
             /\ (<> (x = 1) \/ ~WF_x(Move(1)))
EventuallyOne == <> (x = 1)
Safe == []Square
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse(
        "SPECIFICATION Spec CONSTRAINT Admitted ACTION_CONSTRAINT AdmittedEdge PROPERTY EventuallyOne Safe",
    )
    .unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    assert!(matches!(
        compiled.fairness(),
        [Fairness::Weak(_), Fairness::Strong(_)]
    ));
    assert_eq!(compiled.fairness_inputs().len(), 3);
    let [property, safety] = compiled.properties() else {
        panic!("expected two properties")
    };
    assert_eq!(safety.class, PropertyClass::ActionSafety);
    assert!(matches!(safety.formula, Formula::Always(ref atom)
        if matches!(atom.as_ref(), Formula::Edge(_))));
    let EdgeInput::Predicate(square) = &compiled.edge_atoms().last().unwrap().input else {
        panic!("expected action atom");
    };
    assert_eq!(
        executable.reference_at(square.owner, square.term.expression.span),
        program.lookup("Sample", "Square"),
    );
    let strong_action = &compiled.fairness_inputs()[1].action;
    assert_eq!(
        executable.reference_at(strong_action.owner, strong_action.term.expression.span),
        program.lookup("Sample", "Move"),
    );

    let (row, loop_edge) = check_concrete_labels(&compiled);
    let initial = row.id;
    let edge_id = loop_edge.id;
    let graph = Graph::new(GraphInput {
        completeness: Completeness::Complete,
        initial: vec![initial],
        state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
        edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
        actions: compiled
            .fairness_inputs()
            .iter()
            .map(|action| action.id)
            .collect(),
        states: vec![row],
        edges: vec![loop_edge],
    })
    .unwrap();
    let lasso = Lasso {
        initial,
        prefix: vec![],
        loop_entry: initial,
        cycle: vec![edge_id],
    };
    let limits = Limits::default();
    let goal = compiled.goal(property);
    assert!(matches!(
        check(&graph, &goal, &[], limits).unwrap(),
        Verdict::Violated(_)
    ));
    assert_eq!(
        check(&graph, &goal, compiled.fairness(), limits).unwrap(),
        Verdict::Holds
    );
    let result = verify_lasso(&graph, &goal, compiled.fairness(), &lasso, limits).unwrap();
    assert!(!result.property_holds);
    assert_eq!(result.violated_fairness, compiled.fairness());
}

fn check_concrete_labels(
    compiled: &diodor_model::temporal::CompiledTemporal<'_, '_, '_, '_>,
) -> (diodor_temporal::State, diodor_temporal::Edge) {
    let zero = state(0);
    let one = state(1);
    let two = state(2);
    let initial = StateId(0);
    let edge_id = EdgeId(0);
    let row = compiled.evaluate_state(initial, &zero).unwrap();
    let loop_edge = compiled
        .evaluate_edge(edge_id, initial, initial, EdgeKind::Step, &zero, &zero)
        .unwrap();
    let move_edge = compiled
        .evaluate_edge(EdgeId(1), initial, StateId(1), EdgeKind::Step, &zero, &one)
        .unwrap();
    let other_edge = compiled
        .evaluate_edge(EdgeId(2), initial, StateId(2), EdgeKind::Step, &zero, &two)
        .unwrap();
    assert!(row.enabled.iter().all(|value| *value));
    assert!(
        compiled
            .evaluate_state(StateId(1), &one)
            .unwrap()
            .enabled
            .iter()
            .all(|value| !*value)
    );
    assert!(loop_edge.taken.iter().all(|value| !*value));
    assert!(move_edge.taken.iter().all(|value| *value));
    assert!(other_edge.taken.iter().all(|value| !*value));
    assert_eq!(loop_edge.atoms.last(), Some(&true));
    assert_eq!(other_edge.atoms.last(), Some(&false));

    (row, loop_edge)
}

const GUARDED_FAIRNESS_MODEL: &str = r#"---- MODULE Sample ----
EXTENDS Integers, TLC
CONSTANT Scenario
VARIABLE x
Workers == {1, 2}
Init == x = 0
Serve(worker) == x = 0 /\ x' = worker
Reset == x \in Workers /\ x' = 0
Next == (\E worker \in Workers: Serve(worker)) \/ Reset
Behavior == Init /\ [][Next]_x
Valid == x \in {0, 1, 2}
ActionSafe == [][x' \in {0, 1, 2}]_x
EventuallyOne == <>(x = 1)
Branch == /\ []Valid
          /\ (\A worker \in Workers: WF_x(Serve(worker)))
          /\ SF_x(Reset)
ModeName == "retry"
Guard(Scenario) == IF Scenario = "safety" THEN TRUE ELSE WF_x(Serve(1))
FairIf == IF Scenario = "safety" THEN TRUE ELSE WF_x(Serve(1))
"#;

#[test]
fn configured_string_selects_a_temporal_spec_conjunct() {
    for branch in [
        r#"IF Scenario = "safety" THEN TRUE ELSE Branch"#,
        r#"IF Scenario = "retry" THEN Branch ELSE TRUE"#,
        r#"IF "retry" = Scenario THEN Branch ELSE FALSE"#,
        r#"LET EnabledHere == TRUE IN IF "safety" = Scenario THEN FALSE ELSE Branch"#,
    ] {
        let source = format!("{GUARDED_FAIRNESS_MODEL}Spec == Behavior /\\ ({branch})\n====");
        let modules = [parse_module(&source).unwrap()];
        let program = Program::check("Sample", &modules).unwrap();
        let executable = program.lower().unwrap();
        let config = diodor_config::parse(
            r#"SPECIFICATION Spec CONSTANT Scenario = "retry" PROPERTIES ActionSafe EventuallyOne"#,
        )
        .unwrap();
        let model = executable.bind(&config).unwrap();
        let compiled = model.compile_temporal(Native::utf16()).unwrap();
        assert!(
            matches!(
                compiled.fairness(),
                [Fairness::Weak(_), Fairness::Weak(_), Fairness::Strong(_)]
            ),
            "{branch}"
        );
        assert_eq!(compiled.fairness_inputs().len(), 3);
        assert_eq!(
            compiled.state_atoms().len(),
            2,
            "only Valid and EventuallyOne"
        );
        assert_eq!(compiled.edge_atoms().len(), 1, "only ActionSafe");
        assert_eq!(compiled.properties()[0].class, PropertyClass::ActionSafety);
        assert_eq!(
            compiled.properties()[1].class,
            PropertyClass::ProperTemporal
        );
        assert_eq!(
            compiled.assumptions().len(),
            1,
            "[]Valid remains an assumption"
        );

        let zero = compiled.evaluate_state(StateId(0), &state(0)).unwrap();
        let outside = compiled.evaluate_state(StateId(3), &state(3)).unwrap();
        assert_eq!(zero.enabled, [true, true, false]);
        assert_eq!(outside.atoms, [false, false]);
        let served = compiled
            .evaluate_edge(
                EdgeId(0),
                StateId(0),
                StateId(1),
                EdgeKind::Step,
                &state(0),
                &state(1),
            )
            .unwrap();
        assert_eq!(served.taken, [true, false, false]);
    }
}

#[test]
fn unproven_or_nonpositive_guards_keep_fairness_in_the_formula() {
    let literal = r#"CONSTANT Scenario = "retry""#;
    for (spec, property, assignment) in [
        ("TRUE", "FairIf", literal),
        ("~FairIf", "EventuallyOne", literal),
        (r"FairIf \/ EventuallyOne", "EventuallyOne", literal),
        ("TRUE => FairIf", "EventuallyOne", literal),
        ("FairIf <=> EventuallyOne", "EventuallyOne", literal),
        ("[]FairIf", "EventuallyOne", literal),
        (r"\E n \in {1}: FairIf", "EventuallyOne", literal),
        (
            "IF x = 0 THEN TRUE ELSE WF_x(Serve(1))",
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF Print("selector", Scenario) = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF Scenario = "retry" THEN WF_x(Serve(1)) ELSE PrintT("inactive")"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF Scenario # "safety" THEN WF_x(Serve(1)) ELSE TRUE"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF "retry" = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF Scenario = "retry" THEN WF_x(Serve(1)) ELSE TRUE"#,
            "EventuallyOne",
            r#"CONSTANT Scenario = "safety""#,
        ),
        ("FairIf", "EventuallyOne", r#"CONSTANT Scenario = "safety""#),
        ("FairIf", "EventuallyOne", "CONSTANT Scenario = retry"),
        ("FairIf", "EventuallyOne", "CONSTANT Scenario <- ModeName"),
        (
            "FairIf",
            "EventuallyOne",
            r#"CONSTANTS Scenario <- ModeName ModeName = "retry""#,
        ),
        (
            "FairIf",
            "EventuallyOne",
            r#"CONSTANTS Scenario = "safety" Scenario = "retry""#,
        ),
        (
            r#"IF ModeName = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"IF ModeName = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            r#"CONSTANTS Scenario = "retry" ModeName = "retry""#,
        ),
        (r#"Guard("retry")"#, "EventuallyOne", literal),
        (
            r#"LET Scenario == "retry" IN IF Scenario = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            literal,
        ),
        (
            r#"\A Scenario \in {"retry"}: IF Scenario = "safety" THEN TRUE ELSE WF_x(Serve(1))"#,
            "EventuallyOne",
            literal,
        ),
    ] {
        let source = format!("{GUARDED_FAIRNESS_MODEL}Spec == Behavior /\\ ({spec})\n====");
        let modules = [parse_module(&source).unwrap()];
        let program = Program::check("Sample", &modules).unwrap();
        let executable = program.lower().unwrap();
        let config = diodor_config::parse(&format!(
            "SPECIFICATION Spec PROPERTY {property} {assignment}"
        ))
        .unwrap();
        let model = executable.bind(&config).unwrap();
        let compiled = model.compile_temporal(Native::utf16()).unwrap();
        assert!(
            compiled.fairness().is_empty(),
            "{spec}, {property}, {assignment}"
        );
        assert!(
            !compiled.fairness_inputs().is_empty(),
            "{spec}, {property}, {assignment}"
        );
        assert!(
            compiled
                .edge_atoms()
                .iter()
                .all(|atom| matches!(atom.input, EdgeInput::Taken(_)))
        );
        assert!(!compiled.edge_atoms().is_empty());
    }
}

#[test]
fn guarded_fairness_preserves_selector_and_inactive_branch_errors() {
    for guarded in [
        r"IF 1 \div 0 = 0 THEN TRUE ELSE WF_x(Serve(1))",
        r#"IF Scenario = "retry" THEN WF_x(Serve(1)) ELSE 1 \div 0 = 0"#,
    ] {
        let source = format!("{GUARDED_FAIRNESS_MODEL}Spec == Behavior /\\ ({guarded})\n====");
        let modules = [parse_module(&source).unwrap()];
        let program = Program::check("Sample", &modules).unwrap();
        let executable = program.lower().unwrap();
        let config =
            diodor_config::parse(r#"SPECIFICATION Spec CONSTANT Scenario = "retry""#).unwrap();
        let model = executable.bind(&config).unwrap();
        let compiled = model.compile_temporal(Native::utf16()).unwrap();
        assert!(compiled.fairness().is_empty(), "{guarded}");
        let error = compiled.evaluate_state(StateId(0), &state(0)).unwrap_err();
        assert_eq!(
            error.kind,
            diodor_eval::ErrorKind::Arithmetic(ArithmeticError::DivisionByZero)
        );
    }
}

#[test]
fn intermittent_enabledness_separates_weak_and_strong_fairness_inside_a_property() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLES x, y
Init == x = 0 /\ y = 0
Next == x' \in {0, 1} /\ UNCHANGED y
Move == x = 0 /\ y' = 1 /\ UNCHANGED x
Property == WF_y(Move) /\ ~SF_y(Move)
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next PROPERTY Property").unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    assert_eq!(compiled.fairness(), []);
    let frames = [0, 1]
        .map(|x| ValueFrame::from([("x".into(), Value::int(x)), ("y".into(), Value::int(0))]));
    let states = (0..2)
        .map(|i| {
            compiled
                .evaluate_state(StateId(i as u64), &frames[i])
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(states[0].enabled, [true, true]);
    assert_eq!(states[1].enabled, [false, false]);

    let mut edges = Vec::new();
    for (from, current) in frames.iter().enumerate() {
        for (to, next) in frames.iter().enumerate() {
            edges.push(
                compiled
                    .evaluate_edge(
                        EdgeId(edges.len() as u64),
                        StateId(from as u64),
                        StateId(to as u64),
                        EdgeKind::Step,
                        current,
                        next,
                    )
                    .unwrap(),
            );
        }
    }
    assert!(edges.iter().all(|edge| edge.taken == [false, false]));
    let initial = StateId(0);
    let graph = Graph::new(GraphInput {
        completeness: Completeness::Complete,
        initial: vec![initial],
        state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
        edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
        actions: compiled
            .fairness_inputs()
            .iter()
            .map(|action| action.id)
            .collect(),
        states,
        edges,
    })
    .unwrap();
    let lasso = Lasso {
        initial,
        prefix: vec![],
        loop_entry: initial,
        cycle: vec![EdgeId(1), EdgeId(2)],
    };
    let goal = compiled.goal(&compiled.properties()[0]);
    assert!(
        verify_lasso(&graph, &goal, &[], &lasso, Limits::default())
            .unwrap()
            .property_holds
    );
}

#[test]
fn embedded_weak_fairness_fits_product_limit() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Move(n) == x = 1 /\ x' = n
Spec == Init /\ [][Next]_x
             /\ IF x = 0 THEN \A n \in {1, 2, 3, 4, 5}: WF_x(Move(n))
                         ELSE <> (x = 1)
EventuallyOne == <> (x = 1)
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("SPECIFICATION Spec PROPERTY EventuallyOne").unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    let initial = StateId(0);
    let current = state(0);
    let graph = Graph::new(GraphInput {
        completeness: Completeness::Complete,
        initial: vec![initial],
        state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
        edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
        actions: compiled
            .fairness_inputs()
            .iter()
            .map(|action| action.id)
            .collect(),
        states: vec![compiled.evaluate_state(initial, &current).unwrap()],
        edges: [EdgeKind::Step, EdgeKind::Stutter]
            .into_iter()
            .enumerate()
            .map(|(index, kind)| {
                compiled
                    .evaluate_edge(
                        EdgeId(index as u64),
                        initial,
                        initial,
                        kind,
                        &current,
                        &current,
                    )
                    .unwrap()
            })
            .collect(),
    })
    .unwrap();
    let goal = compiled.goal(&compiled.properties()[0]);
    let fairness = compiled.fairness();
    let limits = Limits {
        max_product_states: 100,
        ..Limits::default()
    };
    let Verdict::Violated(lasso) = check(&graph, &goal, fairness, limits).unwrap() else {
        panic!("the admitted stutter is fair and never reaches one");
    };
    assert!(
        verify_lasso(&graph, &goal, fairness, &lasso, limits)
            .unwrap()
            .is_counterexample()
    );
}

#[test]
fn residual_spec_formula_is_an_antecedent() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLE x
Init == x = 0
Stay == x' = x
Spec == Init /\ [][Stay]_x /\ (<> (x = 1) \/ ~WF_x(Stay))
Property == <> (x = 1)
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("SPECIFICATION Spec PROPERTY Property").unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    assert_eq!(compiled.fairness(), []);
    let state = state(0);
    let initial = StateId(0);
    let edge_id = EdgeId(0);
    let graph = Graph::new(GraphInput {
        completeness: Completeness::Complete,
        initial: vec![initial],
        state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
        edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
        actions: compiled
            .fairness_inputs()
            .iter()
            .map(|action| action.id)
            .collect(),
        states: vec![compiled.evaluate_state(initial, &state).unwrap()],
        edges: vec![
            compiled
                .evaluate_edge(edge_id, initial, initial, EdgeKind::Step, &state, &state)
                .unwrap(),
        ],
    })
    .unwrap();
    let property = &compiled.properties()[0];
    let lasso = Lasso {
        initial,
        prefix: vec![],
        loop_entry: initial,
        cycle: vec![edge_id],
    };
    let limits = Limits::default();
    assert!(
        !verify_lasso(&graph, &property.formula, &[], &lasso, limits)
            .unwrap()
            .property_holds
    );
    // WF on Stay holds vacuously because Stay can never change x.
    assert!(
        verify_lasso(&graph, &compiled.goal(property), &[], &lasso, limits)
            .unwrap()
            .property_holds
    );
}

#[test]
fn expands_temporal_actuals_and_uses_the_captured_domain() {
    let modules = [parse_module(
        r"---- MODULE Sample ----
VARIABLE x
Init == x = 0
Next == x' = x
Wrap(p) == p
Stable(p) == <>[]p
Property ==
    \A n \in {0, 1}:
        LET Domain == {n} IN \E m \in Domain: Wrap(<>(x = m))
====",
    )
    .unwrap()];
    let program = Program::check("Sample", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config =
        diodor_config::parse("INIT Init NEXT Next CONSTANT Wrap <- Stable PROPERTY Property")
            .unwrap();
    let model = executable.bind(&config).unwrap();
    let compiled = model.compile_temporal(Native::utf16()).unwrap();
    let Formula::And(instances) = &compiled.properties()[0].formula else {
        panic!("expected universal")
    };
    assert_eq!(instances.len(), 2);
    assert!(
        instances
            .iter()
            .all(|formula| matches!(formula, Formula::Or(children)
        if matches!(children.as_slice(), [Formula::Eventually(always)]
            if matches!(always.as_ref(), Formula::Always(again)
                if matches!(again.as_ref(), Formula::Eventually(_))))))
    );
    assert_eq!(
        compiled
            .evaluate_state(StateId(0), &state(0))
            .unwrap()
            .atoms,
        [true, false]
    );
    assert_eq!(
        compiled
            .evaluate_state(StateId(1), &state(1))
            .unwrap()
            .atoms,
        [false, true]
    );
    assert!(matches!(
        compiled
            .evaluate_state(StateId(2), &ValueFrame::new())
            .unwrap_err()
            .kind,
        diodor_eval::ErrorKind::MissingStateValue { primed: false, .. }
    ));
}

#[test]
fn rejects_nonconstant_and_nonfinite_temporal_domains_at_their_source() {
    for (quantifier, kind, at) in [
        (
            r"\A n \in {x}: <> (x = n)",
            DiagnosticKind::InvalidLevel,
            "{x}",
        ),
        (
            r"\A n \in {}, m \in Nat: <> (x = m)",
            DiagnosticKind::Unsupported("temporal quantifier domain"),
            "Nat",
        ),
        (
            r"\AA n: <> (x = n)",
            DiagnosticKind::Unsupported("temporal expression"),
            r"\AA n: <> (x = n)",
        ),
    ] {
        let source = format!(
            "---- MODULE Sample ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\nNext == x' = x\nProperty == {quantifier}\n===="
        );
        let modules = [parse_module(&source).unwrap()];
        let program = Program::check("Sample", &modules).unwrap();
        let executable = program.lower().unwrap();
        let config = diodor_config::parse("INIT Init NEXT Next PROPERTY Property").unwrap();
        let model = executable.bind(&config).unwrap();
        let error = model.compile_temporal(Native::utf16()).unwrap_err();
        assert_eq!(error.kind, kind);
        let Location::Source { module, span } = &error.location else {
            panic!("expected source diagnostic")
        };
        assert_eq!(module, "Sample");
        assert_eq!(source.get(span.start.offset..span.end.offset), Some(at));
    }
}

#[test]
fn temporal_literal_is_reported_at_the_configured_property() {
    let modules = [parse_module(
        "---- MODULE Root ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nP == TRUE\n====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next PROPERTY P CONSTANT P = TRUE").unwrap();
    let mut model = executable.bind(&config).unwrap();
    let selected = &mut model.properties[0].selected;
    selected.level = diodor_model::Level::Temporal;
    let span = selected.configured_name.span;

    let diagnostic = model.compile_temporal(Native::utf16()).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::InvalidLevel);
    assert_eq!(diagnostic.location, Location::Config(span));
}

fn state(x: i32) -> ValueFrame {
    ValueFrame::from([("x".into(), Value::int(x))])
}
