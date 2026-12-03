//! Checks declaration resolution, configuration binding, and diagnostics.

#![cfg(test)]

use std::ops::ControlFlow;

use diodor_config::parse;
use diodor_model::{DiagnosticKind, Model, Program};
use diodor_syntax::module::parse_module;

fn failure(source: &str, cfg: &str) -> DiagnosticKind {
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Root", &modules).unwrap_or_else(|errors| panic!("{errors}"));
    let executable = program.lower().unwrap_or_else(|errors| panic!("{errors}"));
    executable
        .bind(&parse(cfg).unwrap())
        .unwrap_err()
        .diagnostics()[0]
        .kind
}

#[test]
fn missing_import_is_a_source_error() {
    let module = parse_module("---- MODULE Root ----\nEXTENDS Missing\n====").unwrap();
    let errors = Program::check("Root", &[module]).unwrap_err();
    assert_eq!(errors.diagnostics()[0].kind, DiagnosticKind::MissingModule);
}

#[test]
fn module_instance_checks_standard_module() {
    let source = "---- MODULE Root ----\nINSTANCE Naturals\n====";
    let module = parse_module(source).unwrap();
    Program::check("Root", &[module]).unwrap();
}

#[test]
fn top_level_function_definitions_support_multi_param_tuples_state_and_recursion() {
    let source = r"---- MODULE Root ----
EXTENDS Integers
VARIABLE x
ConstFn[i \in 1..3] == i * 10
MultiFn[a, b \in 1..2] == a + b
TupleFn[<<a, b>> \in (1..2) \X (1..2)] == a * b
StateFn[i \in 1..2] == x + i
Fact[n \in 0..5] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Init == x = 0
Next == x' = IF x < 2 THEN x + 1 ELSE x
Inv == /\ ConstFn[2] = 20
       /\ MultiFn[1, 2] = 3
       /\ TupleFn[<<2, 2>>] = 4
       /\ StateFn[2] = x + 2
       /\ Fact[5] = 120
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse("INIT Init\nNEXT Next\nINVARIANT Inv\n").unwrap();
    let model = executable.bind(&config).unwrap();
    let native = Native::utf16();
    let mut evaluator = Evaluator::new(native);
    let mut frame = ValueFrame::new();
    frame.insert("x".to_owned(), Value::int(1));
    let inv = &model.invariants[0];
    let context = Context::new(model.environment(), &frame);
    assert_eq!(
        evaluator
            .evaluate(executable.body(inv.declaration).unwrap(), context)
            .unwrap()
            .as_bool(),
        Some(true)
    );
}

#[test]
fn top_level_function_domain_cannot_reference_itself() {
    let source = "---- MODULE Root ----\nBad[x \\in Bad] == x\n====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let errors = program.lower().unwrap_err();
    assert_eq!(
        errors.diagnostics()[0].kind,
        DiagnosticKind::ForwardReference
    );
}

#[test]
fn a_formal_cannot_be_a_config_substitution_target() {
    assert_eq!(
        failure(
            "---- MODULE Root ----\nVARIABLE x\nF(bound) == bound\nStart == x = F(0)\nStep == x' = x\nR == 2\n====",
            "INIT Start NEXT Step CONSTANT bound <- [Root] R",
        ),
        DiagnosticKind::UnknownName,
    );
}

#[test]
fn spec_requires_initialization_even_when_it_has_a_next_relation() {
    assert_eq!(
        failure(
            "---- MODULE Root ----\nVARIABLE x\nStep == x' = x\nBehavior == [][Step]_x\n====",
            "SPECIFICATION Behavior",
        ),
        DiagnosticKind::IncompleteSpecification,
    );
}

use diodor_eval::relation::{Event, Invocation, Relation};
use diodor_eval::{Context, Environment, ErrorKind, Evaluator, OperatorClosure, ValueFrame};
use diodor_model::{Capture, ConstantCheckErrorKind, Predicate, PropertyCheck, TemporalConjunct};
use diodor_syntax::{ExprKind, FairnessKind, LocalDefinitionKind, parse_expression};
use diodor_values::{Native, Value};

#[test]
fn state_slot_reads_keep_lexical_scope_and_partial_frame_errors() {
    let modules = [
        parse_module("---- MODULE Left ----\nVARIABLE z\nRead == z\n====").unwrap(),
        parse_module("---- MODULE Right ----\nLOCAL Read(z) == z\nReadOther == Read(6)\n====")
            .unwrap(),
        parse_module(
            r"---- MODULE Root ----
EXTENDS Left, Right, Naturals
VARIABLE a
Formal(z) == z
Local == LET z == 4 IN z
Pick == CHOOSE z \in {3, 2}: z <= Read
Init == /\ a = 0 /\ z = 3
Keep == <<(z), a>>
Next == /\ Formal(5) = 5 /\ Local = 4 /\ Pick = 2
        /\ (LET z == 7 IN UNCHANGED z)
        /\ UNCHANGED Keep
Partial == a' = Read
Probe == ENABLED (Next \/ (a' = 1 /\ z' = 1 \div 0))
Primed == z'
====",
        )
        .unwrap(),
    ];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse("INIT Init NEXT Next").unwrap();
    let model = executable.bind(&config).unwrap();
    let relation = Relation::new(Native::utf16());
    let empty = ValueFrame::new();
    let mut initial = None;
    assert!(
        relation
            .init(
                Invocation::Named(
                    executable.evaluator_name(program.lookup("Root", "Init").unwrap())
                ),
                Context::new(model.environment(), &empty),
                |event| {
                    if let Event::Candidate(candidate) = event {
                        assert!(candidate.complete);
                        initial = Some(candidate.state.clone());
                    }
                    ControlFlow::<()>::Continue(())
                },
            )
            .unwrap()
            .is_continue()
    );
    let initial = initial.unwrap();
    let ctx = Context::new(model.environment(), &initial);
    let mut evaluator = Evaluator::new(Native::utf16());
    let format = |value: &Value| Native::utf16().format(value).unwrap();
    let probe = executable
        .body(program.lookup("Root", "Probe").unwrap())
        .unwrap();
    assert_eq!(format(&evaluator.evaluate(probe, ctx).unwrap()), "TRUE");
    let mut candidates = Vec::new();
    for name in ["Next", "Partial"] {
        assert!(
            relation
                .next(
                    Invocation::Named(
                        executable.evaluator_name(program.lookup("Root", name).unwrap())
                    ),
                    ctx.with_next(&empty),
                    |event| {
                        if let Event::Candidate(candidate) = event {
                            candidates.push((candidate.complete, candidate.state.clone()));
                        }
                        ControlFlow::<()>::Continue(())
                    },
                )
                .unwrap()
                .is_continue()
        );
    }
    let [(true, complete), (false, partial)] = candidates.as_slice() else {
        panic!("unexpected candidate sequence: {candidates:?}");
    };
    assert_eq!(format(&complete["z"]), "3");
    assert_eq!(format(&complete["a"]), "0");
    assert_eq!(format(&partial["a"]), "3");
    assert!(partial.get("z").is_none());

    assert_bound_state_reads(&model, &mut evaluator, &initial, partial);
    assert_unchanged_with_foreign_frame(&model, &relation, &empty);
}

fn assert_bound_state_reads(
    model: &Model<'_, '_, '_, '_>,
    evaluator: &mut Evaluator<'_>,
    initial: &ValueFrame,
    partial: &ValueFrame,
) {
    let executable = model.executable();
    let body = |module, name| {
        executable
            .body(executable.program().lookup(module, name).unwrap())
            .unwrap()
    };
    let ctx = Context::new(model.environment(), initial);
    let format = |value: &Value| Native::utf16().format(value).unwrap();
    assert_eq!(
        format(&evaluator.evaluate(body("Right", "ReadOther"), ctx).unwrap()),
        "6"
    );

    let read = body("Left", "Read");
    let primed = body("Root", "Primed");
    let mut missing = evaluator
        .evaluate(read, Context::new(model.environment(), partial))
        .unwrap_err();
    assert_eq!(missing.span, read.span);
    assert_eq!(
        missing.kind,
        ErrorKind::MissingStateValue {
            name: "z".into(),
            primed: false
        }
    );
    missing = evaluator
        .evaluate(primed, ctx.with_next(partial))
        .unwrap_err();
    assert_eq!(
        missing.kind,
        ErrorKind::MissingStateValue {
            name: "z".into(),
            primed: true
        }
    );
    let no_next = evaluator.evaluate(primed, ctx).unwrap_err();
    assert_eq!(
        (no_next.kind, no_next.span),
        (ErrorKind::MissingNextState, missing.span)
    );
    let limited = Evaluator::new(Native::utf16())
        .with_work_limit(1)
        .evaluate(primed, ctx)
        .unwrap_err();
    assert_eq!(
        (limited.kind, limited.span),
        (ErrorKind::WorkLimit, missing.span)
    );

    let closure = OperatorClosure::new(&[], read).with_bindings([("z", Value::int(7).into())]);
    assert_eq!(
        format(&evaluator.call(&closure, &[], ctx, read.span).unwrap()),
        "7"
    );
    assert!(matches!(
        read.kind,
        ExprKind::StateRead { name: "z", slot: 1 }
    ));
}

fn assert_unchanged_with_foreign_frame(
    model: &Model<'_, '_, '_, '_>,
    relation: &Relation<'_>,
    empty: &ValueFrame,
) {
    let executable = model.executable();
    let next = executable.evaluator_name(executable.program().lookup("Root", "Next").unwrap());
    let other_layout = Environment::default().with_variables(["a", "aa", "z"]);
    let foreign_init = parse_expression(r"a = 0 /\ aa = 8 /\ z = 3").unwrap();
    let mut foreign = None;
    assert!(
        relation
            .init(
                Invocation::Expression {
                    name: "Init",
                    expression: &foreign_init
                },
                Context::new(&other_layout, empty),
                |event| {
                    if let Event::Candidate(candidate) = event {
                        foreign = Some(candidate.state.clone());
                    }
                    ControlFlow::<()>::Continue(())
                },
            )
            .unwrap()
            .is_continue()
    );
    let foreign = foreign.unwrap();
    assert!(
        relation
            .next(
                Invocation::Named(next),
                Context::new(model.environment(), &foreign).with_next(empty),
                |event| {
                    if let Event::Candidate(candidate) = event {
                        assert!(candidate.complete);
                        assert_eq!(Native::utf16().format(&candidate.state["z"]).unwrap(), "3");
                        return ControlFlow::Break(());
                    }
                    ControlFlow::Continue(())
                },
            )
            .unwrap()
            .is_break()
    );
}

fn capture_frame(event: Event<'_, '_>) -> ControlFlow<ValueFrame> {
    match event {
        Event::Candidate(candidate) => ControlFlow::Break(candidate.state.clone()),
        Event::Effect(effect) => panic!("unexpected effect: {effect:?}"),
    }
}

fn unchanged_with_state_slot(name: &str, slot: usize) -> diodor_syntax::Expr<'_> {
    let mut expression = parse_expression("UNCHANGED z").unwrap();
    let ExprKind::Prefix { operand, .. } = &mut expression.kind else {
        panic!("expected UNCHANGED");
    };
    operand.kind = ExprKind::StateRead { name, slot };
    expression
}

#[test]
fn manual_state_slot_hints_respect_bindings_and_compact_frames() {
    let key = String::from("z");
    let environment = Environment::default()
        .with_variables(["a", key.as_str()])
        .with_resolved_state_names([key.as_str()]);
    let foreign_environment = Environment::default().with_variables(["a", "aa", "z"]);
    let empty = ValueFrame::new();
    let relation = Relation::new(Native::utf16());
    let init = parse_expression(r"a = 0 /\ z = 3").unwrap();
    let foreign_init = parse_expression(r"a = 0 /\ aa = 8").unwrap();
    let current = relation
        .init(
            Invocation::Expression {
                name: "Init",
                expression: &init,
            },
            Context::new(&environment, &empty),
            capture_frame,
        )
        .unwrap()
        .break_value()
        .unwrap();
    let foreign = relation
        .init(
            Invocation::Expression {
                name: "Init",
                expression: &foreign_init,
            },
            Context::new(&foreign_environment, &empty),
            capture_frame,
        )
        .unwrap()
        .break_value()
        .unwrap();
    let native = Native::utf16();
    for (slot, seed) in [(0, &empty), (usize::MAX, &empty), (1, &foreign)] {
        let expression = unchanged_with_state_slot(&key, slot);
        let candidate = relation
            .next(
                Invocation::Expression {
                    name: "Next",
                    expression: &expression,
                },
                Context::new(&environment, &current).with_next(seed),
                capture_frame,
            )
            .unwrap()
            .break_value()
            .unwrap();
        assert_eq!(candidate.get("z").and_then(Value::as_int), Some(3));
        assert_eq!(
            candidate.get("a").and_then(Value::as_int),
            seed.get("a").and_then(Value::as_int)
        );
    }

    let invalid = unchanged_with_state_slot(&key, usize::MAX);
    let ExprKind::Prefix { operand, .. } = &invalid.kind else {
        panic!("expected UNCHANGED");
    };
    let error = Evaluator::new(native)
        .evaluate(operand, Context::new(&environment, &empty))
        .unwrap_err();
    assert_eq!(error.span, operand.span);
    assert_eq!(
        error.kind,
        ErrorKind::MissingStateValue {
            name: "z".into(),
            primed: false,
        },
    );

    assert_shadowed_slot_preserves_proposal(&relation, environment, &current, &key);
}

fn assert_shadowed_slot_preserves_proposal(
    relation: &Relation<'_>,
    environment: Environment<'_, '_>,
    current: &ValueFrame,
    key: &str,
) {
    let local_value = parse_expression("7").unwrap();
    let proposal = ValueFrame::from([("z".into(), Value::int(8))]);
    let expression = unchanged_with_state_slot(key, 1);
    let closure =
        OperatorClosure::new(&[], &expression).with_bindings([(key, Value::int(7).into())]);
    let candidate = relation
        .next(
            Invocation::Closure {
                name: "Next",
                operator: &closure,
                arguments: &[],
            },
            Context::new(&environment, current).with_next(&proposal),
            capture_frame,
        )
        .unwrap()
        .break_value()
        .unwrap();
    assert_eq!(candidate.get("z").and_then(Value::as_int), Some(8));

    let environment = environment.with_operator(key, OperatorClosure::new(&[], &local_value));
    let candidate = relation
        .next(
            Invocation::Expression {
                name: "Next",
                expression: &expression,
            },
            Context::new(&environment, current).with_next(&proposal),
            capture_frame,
        )
        .unwrap()
        .break_value()
        .unwrap();
    assert_eq!(candidate.get("z").and_then(Value::as_int), Some(8));
}

#[test]
fn simple_repeated_assignments_follow_native_precedence() {
    let modules = [parse_module(
        "---- MODULE Root ----\nCONSTANT C\nVARIABLE x\nOne == 1\nTwo == 2\nInit == x = C\nNext == UNCHANGED x\nValue == C\n====",
    ).unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    for (assignments, expected) in [
        ("C = 1 C = 1", "1"),
        ("C = 1 C = 2", "2"),
        ("C = {1, 2} C = {1, 2}", "{1, 2}"),
        ("C = {1, 2} C = {2, 1}", "{1, 2}"),
        ("C = {1, 2} C = {1, 3}", "{1, 3}"),
        ("C <- One C <- One", "1"),
        ("C <- One C <- Two", "2"),
        ("C = 2 C <- One", "1"),
        ("C <- One C = 2", "1"),
        ("C = 1 Foo = 2", "1"),
        ("C = {a} a = a a = a", "{a}"),
        ("C = {a} a = a", "{a}"),
    ] {
        let config = parse(&format!(
            "INIT Init NEXT Next VIEW Value CONSTANTS {assignments}"
        ))
        .unwrap();
        let model = executable
            .bind(&config)
            .unwrap_or_else(|error| panic!("{assignments}: {error}"));
        let value = model
            .invoke(
                model.view.as_ref().unwrap(),
                &mut Evaluator::new(Native::utf16()),
                &ValueFrame::new(),
                None,
            )
            .unwrap();
        assert_eq!(
            Native::utf16().format(&value).unwrap(),
            expected,
            "{assignments}"
        );
        assert_eq!(
            model.assignments().len(),
            assignments.matches(" = ").count() + assignments.matches(" <- ").count()
        );
    }
}

#[test]
fn lexical_module_identity_survives_configured_replacement_and_execution() {
    let modules = [
        parse_module("---- MODULE Left ----\nLOCAL Hidden == 1\nLeftValue == Hidden\n====")
            .unwrap(),
        parse_module("---- MODULE Right ----\nLOCAL Hidden == 2\nRightValue == Hidden\n====")
            .unwrap(),
        parse_module(
            r"---- MODULE Root ----
EXTENDS Left, Right
CONSTANT Flag, Data, Label, Token, Fold(_)
VARIABLE x
LOCAL Hidden == 3
Replacement == 9
Identity(n) == n
Start == x = <<LeftValue, RightValue, Hidden, Fold(Flag), Data>>
Advance == x' = <<LeftValue, RightValue, Hidden, Fold(Flag), Data>>
Keep == Flag
KeepEdge == x' = x
Look == x
Sym == {}
ASSUME Flag
====",
        )
        .unwrap(),
    ];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse(
        r#"INIT Start NEXT Advance
CONSTANTS Flag = TRUE Data = {{2}, {3, 4}, {}} Label = "x" Token = atom Fold <- Identity
          Hidden <- [Left] Replacement Spare = Spare
CONSTRAINT Keep ACTION_CONSTRAINT KeepEdge INVARIANT Keep
SYMMETRY Sym VIEW Look CHECK_DEADLOCK FALSE"#,
    )
    .unwrap();
    let model = executable.bind(&config).unwrap();
    let original = program.lookup("Left", "Hidden").unwrap();
    let right = program.lookup("Right", "Hidden").unwrap();
    let root = program.lookup("Root", "Hidden").unwrap();
    assert_ne!(original, right);
    assert_ne!(root, right);
    assert_eq!(
        model.effective_declaration(original),
        program.lookup("Root", "Replacement")
    );
    assert_eq!(model.effective_declaration(right), Some(right));
    assert_eq!(model.assignments().len(), 7);
    assert!(model.assignments()[6].declaration.is_none());
    assert!(!model.constants().contains_key("Spare"));
    assert_eq!(model.constants()["Label"].as_str(), Some("x"));
    assert_eq!(model.constants()["Token"].model_name(), Some("atom"));
    assert_eq!(model.variables().next().unwrap().name, Some("x"));
    assert_eq!(model.view.as_ref().unwrap().configured_name.value, "Look");
    assert_eq!(
        model.symmetry.as_ref().unwrap().configured_name.value,
        "Sym"
    );
    assert!(!model.check_deadlock);
    assert_eq!(
        (
            model.constraints.len(),
            model.action_constraints.len(),
            model.invariants.len()
        ),
        (1, 1, 1)
    );
    assert_eq!(model.invariants[0].configured_name.value, "Keep");
    assert_eq!(
        model.action_constraints[0].configured_name.value,
        "KeepEdge"
    );
    let nested = Value::set([
        Value::set([Value::int(2)]),
        Value::set([Value::int(3), Value::int(4)]),
        Value::set([]),
    ]);
    assert!(
        Native::utf16()
            .eq(&model.constants()["Data"], &nested)
            .unwrap()
    );
    check_configured_init_and_next(&model, nested);
}

fn check_configured_init_and_next(model: &Model<'_, '_, '_, '_>, nested: Value) {
    let frame = ValueFrame::from([(
        "x".into(),
        Value::tuple([
            Value::int(9),
            Value::int(2),
            Value::int(3),
            Value::bool(true),
            nested,
        ])
        .unwrap(),
    )]);
    let mut evaluator = Evaluator::new(Native::utf16());
    let Predicate::Expression(init) = &model.behavior.initial[0] else {
        panic!()
    };
    assert!(
        evaluator
            .predicate(init.expression, Context::new(model.environment(), &frame))
            .unwrap()
    );
    let Predicate::Expression(next) = &model.behavior.next.action else {
        panic!()
    };
    assert!(
        evaluator
            .predicate(
                next.expression,
                Context::new(model.environment(), &frame).with_next(&frame)
            )
            .unwrap()
    );
    model.check_constants(&mut evaluator).unwrap();
}

#[test]
fn nested_spec_retains_inline_relations_and_ordered_fairness_contexts() {
    let modules = [
        parse_module(
            r"---- MODULE Impl ----
VARIABLE x
Delta(n) == x' = n
Advance == [Delta(1)]_x
Base == (x = 0 /\ (TRUE /\ []Advance))
Fair(n) == WF_x(Delta(n)) /\ SF_x(Delta(n))
====",
        )
        .unwrap(),
        parse_module(
            r"---- MODULE Root ----
EXTENDS Impl
Fairness == \A n \in {1, 2}: Fair(n)
Guarantee == <> (x = 1)
Behavior == /\ Base
            /\ Fairness
            /\ Guarantee
Mixed == /\ x = 0
         /\ [](x = 1)
         /\ []Advance
         /\ Guarantee
         /\ FALSE
====",
        )
        .unwrap(),
    ];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse("SPECIFICATION Behavior PROPERTY Mixed").unwrap();
    let model = executable.bind(&config).unwrap();
    assert_eq!(model.behavior.initial.len(), 2);
    let relation = &model.behavior.next;
    let Predicate::Expression(next) = &relation.action else {
        panic!()
    };
    assert_eq!(program.declaration(next.owner).name, Some("Advance"));
    let subscript = relation.subscript.as_ref().unwrap();
    let identity = executable
        .reference_at(subscript.owner, subscript.expression.span)
        .unwrap();
    assert_eq!(program.declaration(identity).name, Some("x"));
    let temporal = &model.behavior.temporal;
    let [
        TemporalConjunct::Fairness(weak),
        TemporalConjunct::Fairness(strong),
        TemporalConjunct::Formula(guarantee),
    ] = temporal.as_slice()
    else {
        panic!("unexpected temporal conjuncts {temporal:?}");
    };
    assert_eq!(
        (weak.kind, strong.kind),
        (FairnessKind::Weak, FairnessKind::Strong)
    );
    assert_eq!(program.declaration(guarantee.owner).name, Some("Guarantee"));
    assert!(matches!(
        weak.action.captures.as_slice(), [Capture::ForAll { bounds, .. }, Capture::Call { arguments, .. }]
            if bounds.len() == 1 && arguments.len() == 1
    ));
    assert!(matches!(
        model.properties[0].constituents.as_slice(),
        [
            PropertyCheck::Initial(_),
            PropertyCheck::Invariant(_),
            PropertyCheck::Action(_),
            PropertyCheck::Temporal(_),
            PropertyCheck::Constant(_)
        ]
    ));
    let mut evaluator = Evaluator::new(Native::utf16());
    let error = model.check_constants(&mut evaluator).unwrap_err();
    assert!(
        matches!(error.kind, ConstantCheckErrorKind::PropertyViolation { name } if name == "Mixed")
    );
}

#[test]
fn tlc_local_standard_instances_do_not_export_len_or_arithmetic() {
    for (source, spelling) in [("Value == Len(<<1>>)", "Len"), ("Value == 1 + 2", "+")] {
        let tla = format!("---- MODULE Root ----\nEXTENDS TLC\n{source}\n====");
        let modules = [parse_module(&tla).unwrap()];
        let program = Program::check("Root", &modules).unwrap();
        let errors = program.lower().unwrap_err();
        assert!(errors.diagnostics().iter().any(|error| {
            error.kind == DiagnosticKind::UnknownName && error.message.contains(spelling)
        }));
    }

    let source = "---- MODULE Root ----\nEXTENDS TLC\na + b == a\nValue == 1 + 2\n====";
    let diagnostic = parse_module(source).unwrap_err();
    assert_eq!(
        source.get(diagnostic.span.start.offset..diagnostic.span.end.offset),
        Some("+")
    );

    let modules = [parse_module(
        "---- MODULE Root ----\nEXTENDS TLC, Sequences, Naturals\nVARIABLE x\nStart == x = Len(<<1>>) + 2\nStep == x' = x\n====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    assert!(program.lookup("TLC", "Len").is_none());
    assert_ne!(program.lookup("Root", "Len"), None);
    let executable = program.lower().unwrap();
    let config = parse("INIT Start NEXT Step").unwrap();
    let model = executable.bind(&config).unwrap();
    let Predicate::Expression(init) = &model.behavior.initial[0] else {
        panic!()
    };
    let state = ValueFrame::from([("x".to_owned(), Value::int(3))]);
    assert!(
        Evaluator::new(Native::utf16())
            .predicate(init.expression, Context::new(model.environment(), &state))
            .unwrap()
    );

    let modules = [parse_module(
        "---- MODULE Root ----\nEXTENDS TLC\nValue == LET a + b == a IN 1 + 2\n====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let value = program.lookup("Root", "Value").unwrap();
    let ExprKind::Let { definitions, body } = &executable.body(value).unwrap().kind else {
        panic!()
    };
    assert!(
        matches!(&definitions[0].kind, LocalDefinitionKind::Operator { name, .. }
        if matches!(name, diodor_syntax::OperatorName::Named(name) if name.text == "+"))
    );
    assert!(matches!(&body.kind, ExprKind::Call { name, .. } if name.text == "+"));
}

#[test]
fn source_order_arity_and_recursive_section_checked_before_binding() {
    for (body, expected) in [
        ("A == Later\nLater == 1", DiagnosticKind::ForwardReference),
        ("A(n) == n\nB == A", DiagnosticKind::Arity),
        ("A(n, n) == n", DiagnosticKind::DuplicateName),
        ("RECURSIVE F(_)\nF == TRUE", DiagnosticKind::Arity),
        (
            "RECURSIVE F(_)\nASSUME TRUE\nF(n) == n",
            DiagnosticKind::RecursiveSection,
        ),
        (
            "RECURSIVE F(_)\nG(n) == F(n)",
            DiagnosticKind::MissingRecursiveDefinition,
        ),
    ] {
        let source = format!("---- MODULE Root ----\n{body}\n====");
        let modules = [parse_module(&source).unwrap()];
        let diagnostics = match Program::check("Root", &modules) {
            Err(error) => error,
            Ok(program) => program.lower().unwrap_err(),
        };
        assert!(
            diagnostics
                .diagnostics()
                .iter()
                .any(|issue| issue.kind == expected),
            "{diagnostics}"
        );
    }
}

#[test]
fn recursive_operator_is_callable_with_a_declared_operator_actual() {
    let modules = [parse_module(
        r"---- MODULE Root ----
EXTENDS Naturals
VARIABLE x
RECURSIVE Even(_), Odd(_)
Even(n) == IF n = 0 THEN TRUE ELSE Odd(n - 1)
Odd(n) == IF n = 0 THEN FALSE ELSE Even(n - 1)
Apply(Op(_), n) == Op(n)
Begin == x = Apply(Even, 4)
Move == x' = Apply(Odd, 3)
====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse("INIT Begin NEXT Move").unwrap();
    let model = executable.bind(&config).unwrap();
    let current = ValueFrame::from([("x".into(), Value::bool(true))]);
    let Predicate::Expression(action) = &model.behavior.next.action else {
        panic!()
    };
    let mut evaluator = Evaluator::new(Native::utf16());
    assert!(
        evaluator
            .predicate(
                action.expression,
                Context::new(model.environment(), &current).with_next(&current)
            )
            .unwrap()
    );
}

#[test]
fn override_cannot_create_a_cycle_through_a_body() {
    assert_eq!(
        failure(
            "---- MODULE Root ----\nVARIABLE x\nOld == 1\nReplacement == Old\nStart == x = Old\nStep == x' = x\n====",
            "INIT Start NEXT Step CONSTANT Old <- Replacement",
        ),
        DiagnosticKind::OverrideCycle,
    );
}

#[test]
fn unfinished_init_stays_a_strict_parser_diagnostic() {
    let source = "---- MODULE Root ----\nVARIABLE x\nStart == /\\ x = 0 /\\\nStep == x' = x\n====";
    let error = parse_module(source).unwrap_err();
    assert_eq!(error.span.start.line, 3);
}

#[test]
fn invalid_configuration_accounts_for_each_property_and_override() {
    let modules = [parse_module(
        "---- MODULE Root ----\nVARIABLE x\nF(n) == n\nStart == x = 0\nStep == x' = x\n====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let cfg = parse(
        "INIT Start NEXT Step CONSTANT F(0) = 1 Missing <- F PROPERTIES Missing F TYPE Start",
    )
    .unwrap();
    let errors = executable.bind(&cfg).unwrap_err();
    let kinds = errors
        .diagnostics()
        .iter()
        .map(|error| error.kind)
        .collect::<Vec<_>>();
    assert_eq!(
        kinds,
        [
            DiagnosticKind::Unsupported("configuration operator table"),
            DiagnosticKind::UnknownName,
            DiagnosticKind::UnknownName,
            DiagnosticKind::Arity,
            DiagnosticKind::Unsupported("TYPE/TYPE_CONSTRAINT"),
        ]
    );
}

#[test]
fn binding_diagnostics_keep_phase_and_directive_order() {
    let modules = [parse_module(
        "---- MODULE Root ----\nCONSTANTS Missing, C\nVARIABLE x\nReplacement == x\nASSUME x = 0\n====",
    )
    .unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse(
        "INVARIANT MissingInvariant\nNEXT MissingNext\nINIT MissingInit\nCONSTANT C <- Replacement\nACTION_CONSTRAINT MissingAction",
    )
    .unwrap();
    let errors = executable.bind(&config).unwrap_err();
    let diagnostics = errors
        .diagnostics()
        .iter()
        .map(|diagnostic| {
            let line = match &diagnostic.location {
                diodor_model::Location::Source { span, .. } => span.start.line,
                diodor_model::Location::Config(span) => span.start.line,
                diodor_model::Location::ModuleClosure => {
                    panic!("expected a source or config span")
                }
            };
            (diagnostic.kind, line)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        diagnostics,
        [
            (DiagnosticKind::MissingConstant, 2),
            (DiagnosticKind::InvalidLevel, 2),
            (DiagnosticKind::UnknownName, 3),
            (DiagnosticKind::UnknownName, 2),
            (DiagnosticKind::UnknownName, 1),
            (DiagnosticKind::UnknownName, 5),
            (DiagnosticKind::InvalidLevel, 5),
        ],
        "{errors}"
    );
}

#[test]
fn bind_reports_a_keyword_with_a_mismatched_payload() {
    let modules =
        [
            parse_module("---- MODULE Root ----\nVARIABLE x\nStart == x = 0\nStep == x' = x\n====")
                .unwrap(),
        ];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let mut config = parse("INIT Start NEXT Step INVARIANT Start").unwrap();
    config.directives[2].keyword = diodor_config::Keyword::Constant;

    let errors = executable.bind(&config).unwrap_err();
    assert_eq!(errors.diagnostics()[0].kind, DiagnosticKind::Configuration);
    assert_eq!(
        errors.diagnostics()[0].location,
        diodor_model::Location::Config(config.directives[2].span)
    );
}

#[test]
fn standalone_except_reference_has_a_level_diagnostic() {
    let modules =
        [
            parse_module("---- MODULE Root ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====")
                .unwrap(),
        ];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = parse("INIT Init NEXT Next").unwrap();
    let model = executable.bind(&config).unwrap();
    let owner = program.lookup("Root", "Init").unwrap();
    let expression = diodor_syntax::Expr {
        kind: ExprKind::At,
        span: executable.body(owner).unwrap().span,
    };
    let term = diodor_model::Term {
        owner,
        expression: &expression,
        captures: Vec::new(),
    };

    let diagnostic = model.uncaptured_level(&term).unwrap_err();
    assert_eq!(diagnostic.kind, DiagnosticKind::UnknownName);
    assert_eq!(diagnostic.message, "@ requires an EXCEPT replacement");
}

#[test]
fn standard_operator_argument_uses_the_checked_module_binding() {
    let modules = [parse_module(
        "---- MODULE Root ----\nEXTENDS Naturals\nVARIABLE x\nApply(F(_,_), a, b) == F(a,b)\nStart == x = Apply(+, 5, 2)\nStay == x' = x\n====",
    ).unwrap()];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let cfg = parse("INIT Start NEXT Stay").unwrap();
    let model = executable.bind(&cfg).unwrap();
    let diodor_model::BehaviorSelection::InitNext { init, .. } = &model.behavior.selected else {
        panic!()
    };
    let state = ValueFrame::from([("x".to_owned(), Value::int(7))]);
    let value = model
        .invoke(init, &mut Evaluator::new(Native::utf16()), &state, None)
        .unwrap();
    assert_eq!(value.as_bool(), Some(true));
}

#[test]
fn instance_exports_named_assume_and_axiom_facts() {
    let inner = parse_module(
        "---- MODULE Inner ----
EXTENDS Naturals
CONSTANT N
ASSUME Positive == N > 0
AXIOM Small == N < 10
ASSUME N > 100
====",
    )
    .unwrap();
    let root = parse_module(
        "---- MODULE Root ----
EXTENDS Naturals
VARIABLE x
N == 3
INSTANCE Inner
M == INSTANCE Inner WITH N <- 5
P(k) == INSTANCE Inner WITH N <- k
ASSUME Positive
ASSUME Small
ASSUME M!Positive
ASSUME M!Small
ASSUME P(7)!Positive
Init == x = 0
Next == x' = x
====",
    )
    .unwrap();
    let modules = [root, inner];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let cfg = parse("INIT Init NEXT Next").unwrap();
    let model = executable.bind(&cfg).unwrap();
    // Only the 5 root ASSUMEs are checked (Inner's unnamed `N > 100` is NOT auto-checked).
    assert_eq!(model.assumptions.len(), 5);
    let mut evaluator = Evaluator::new(Native::utf16());
    let empty = ValueFrame::new();
    for assumption in &model.assumptions {
        let value = evaluator
            .evaluate(
                assumption.expression,
                Context::new(model.environment(), &empty),
            )
            .unwrap();
        assert_eq!(value.as_bool(), Some(true));
    }
}

#[test]
fn nested_instance_exports_transitive_assumptions_and_extended_helpers() {
    let helper = parse_module(
        "---- MODULE Helper ----
EXTENDS Naturals
Inc(k) == k + 1
====",
    )
    .unwrap();
    let leaf = parse_module(
        "---- MODULE Leaf ----
EXTENDS Helper
CONSTANT N
ASSUME LeafOk == Inc(N) > 1
LeafVal == Inc(N)
====",
    )
    .unwrap();
    let mid = parse_module(
        "---- MODULE Mid ----
CONSTANT N
INSTANCE Leaf
ASSUME LeafOk
MidVal == LeafVal
====",
    )
    .unwrap();
    let root = parse_module(
        "---- MODULE Root ----
VARIABLE x
N == 4
INSTANCE Mid
ASSUME LeafOk
Init == x = MidVal
Next == x' = x
====",
    )
    .unwrap();
    let modules = [root, mid, leaf, helper];
    let program = Program::check("Root", &modules).unwrap();
    let executable = program.lower().unwrap();
    let cfg = parse("INIT Init NEXT Next").unwrap();
    let model = executable.bind(&cfg).unwrap();
    assert_eq!(model.assumptions.len(), 1);
    let mut evaluator = Evaluator::new(Native::utf16());
    let empty = ValueFrame::new();
    let ok = evaluator
        .evaluate(
            model.assumptions[0].expression,
            Context::new(model.environment(), &empty),
        )
        .unwrap();
    assert_eq!(ok.as_bool(), Some(true));
    let diodor_model::BehaviorSelection::InitNext { init, .. } = &model.behavior.selected else {
        panic!()
    };
    let state = ValueFrame::from([("x".to_owned(), Value::int(5))]);
    let init_ok = model.invoke(init, &mut evaluator, &state, None).unwrap();
    assert_eq!(init_ok.as_bool(), Some(true));
}
