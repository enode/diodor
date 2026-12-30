//! Checks relation generation, callback order, and pinned first steps.

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::ops::ControlFlow;
    use std::time::{Duration, Instant};

    use diodor_eval::relation::{Event, Invocation, Phase, Relation};
    use diodor_eval::{
        Context, Environment, ErrorKind, OperatorClosure, Parameter, StandardModule, ValueFrame,
    };
    use diodor_syntax::module::{Declaration, Definition, Module, SymbolKind, parse_module};
    use diodor_values::{Native, Value};
    use serde_json::Value as Json;

    fn definitions<'ast, 'src>(module: &'ast Module<'src>) -> Vec<&'ast Definition<'src>> {
        module
            .declarations
            .iter()
            .filter_map(|decl| match decl {
                Declaration::Definition(definition) => Some(definition),
                _ => None,
            })
            .collect()
    }

    fn parameters<'src>(definitions: &[&Definition<'src>]) -> Vec<Vec<Parameter<'src>>> {
        definitions
            .iter()
            .map(|def| {
                def.parameters
                    .iter()
                    .map(|p| {
                        if p.arity == 0 {
                            Parameter::Value(p.name.text)
                        } else {
                            Parameter::Operator {
                                name: p.name.text,
                                arity: p.arity,
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn environment<'ast, 'src>(
        module: &Module<'src>,
        definitions: &[&'ast Definition<'src>],
        params: &'ast [Vec<Parameter<'src>>],
        constants: ValueFrame,
    ) -> Environment<'ast, 'src> {
        let mut env = Environment::new(constants).with_variables(
            module
                .symbols()
                .filter(|s| s.kind == SymbolKind::Variable)
                .map(|s| s.name.text),
        );
        for ext in &module.extends {
            env = env.with_standard(match ext.text {
                "Naturals" => StandardModule::Naturals,
                "Integers" => StandardModule::Integers,
                "TLC" => StandardModule::Tlc,
                other => panic!("unbound test import {other}"),
            });
        }
        for (def, params) in definitions.iter().zip(params) {
            env = env.with_operator(def.name.text, OperatorClosure::new(params, &def.body));
        }
        env
    }

    fn render(state: &ValueFrame, variables: &[&str]) -> String {
        let slots = variables
            .iter()
            .map(|&name| {
                let value = state.get(name).map_or_else(
                    || "<unassigned>".to_owned(),
                    |value| Native::utf16().format(value).unwrap(),
                );
                format!("{name}={value}")
            })
            .collect::<Vec<_>>();
        format!("{{{}}}", slots.join(", "))
    }

    fn position(event: &str) -> (usize, usize) {
        let (_, tail) = event.rsplit_once("line ").unwrap();
        let (line, tail) = tail.split_once(", col ").unwrap();
        let column = tail.split_whitespace().next().unwrap();
        (line.parse().unwrap(), column.parse().unwrap())
    }

    #[test]
    fn pinned_raw_callbacks_and_failures() {
        let receipt: Json =
            serde_json::from_str(include_str!("../../../baseline/action-generation.json")).unwrap();
        let cases = receipt["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 17);
        let (mut callbacks, mut errors) = (0, 0);

        for case in cases {
            let source = case["tla"].as_str().unwrap();
            let module = parse_module(source).unwrap();
            let name = module.name.text;
            let defs = definitions(&module);
            let params = parameters(&defs);
            let env = environment(&module, &defs, &params, BTreeMap::new().into());
            let mut variables: Vec<_> = module
                .symbols()
                .filter(|s| s.kind == SymbolKind::Variable)
                .map(|s| s.name.text)
                .collect();
            variables.sort_unstable();
            let seed = ValueFrame::new();
            let mut initials = Vec::new();
            let mut got: Vec<Vec<String>> = Vec::new();
            let relation = Relation::new(Native::utf16());
            let result = relation.init(
                Invocation::Named("Init"),
                Context::new(&env, &seed),
                |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("{name} unexpected Init effect")
                    };
                    callbacks += 1;
                    let frame = render(candidate.state, &variables);
                    got.push(vec![
                        "init".into(),
                        frame.clone(),
                        candidate.complete.to_string(),
                    ]);
                    if candidate.complete && initials.iter().all(|(key, _)| key != &frame) {
                        initials.push((frame, candidate.state.clone()));
                    }
                    ControlFlow::<()>::Continue(())
                },
            );

            if let Err(error) = result {
                errors += 1;
                assert_eq!(error.phase, Phase::Init);
                got.push(missing_event(*error.error, "init", false));
            } else {
                assert_eq!(result.unwrap(), ControlFlow::Continue(()));
                got.push(vec!["init-finished".into()]);
            }

            for (before, initial) in initials {
                got.push(vec!["next-start".into(), before.clone()]);
                let ctx = Context::new(&env, &initial).with_next(&seed);
                let result = relation.next(Invocation::Named("Next"), ctx, |event| {
                    match event {
                        Event::Candidate(candidate) => {
                            callbacks += 1;
                            let action = candidate.action;
                            let (start, end) = (action.span.start, action.span.end);
                            let location = format!(
                                "<{} line {}, col {} to line {}, col {} of module {name}>",
                                action.name,
                                start.line,
                                start.column,
                                end.line,
                                end.column - 1
                            );
                            got.push(vec![
                                "next".into(),
                                before.clone(),
                                action.name.into(),
                                location,
                                render(candidate.state, &variables),
                                candidate.complete.to_string(),
                            ]);
                        }
                        Event::Effect(effect) => {
                            got.push(vec!["native-log".into(), effect.to_string()]);
                        }
                    }
                    ControlFlow::<()>::Continue(())
                });
                if let Err(error) = result {
                    errors += 1;
                    assert_eq!(error.phase, Phase::Next);
                    got.push(missing_event(*error.error, "next", true));
                } else {
                    assert_eq!(result.unwrap(), ControlFlow::Continue(()));
                    got.push(vec!["next-finished".into()]);
                }
            }
            let want = expected_events(case);
            assert_eq!(got, want, "{name}");
        }
        assert_eq!((callbacks, errors), (36, 7));
    }

    fn expected_events(case: &Json) -> Vec<Vec<String>> {
        case["events"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|event| {
                let mut fields: Vec<_> = event
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|value| value.as_str().unwrap().to_owned())
                    .collect();
                match fields[0].as_str() {
                    "declared-action" => return None,
                    "next-finished" => fields.truncate(1),
                    "error" => {
                        let message = &fields[3];
                        let variable = message
                            .split("identifier ")
                            .nth(1)
                            .unwrap()
                            .split_whitespace()
                            .next()
                            .unwrap();
                        let (line, column) = position(message);
                        fields = vec![
                            "error".into(),
                            fields[1].clone(),
                            variable.into(),
                            format!("{line}:{column}"),
                        ];
                    }
                    _ => {}
                }
                Some(fields)
            })
            .collect()
    }

    fn missing_event(error: diodor_eval::EvalError, phase: &str, primed: bool) -> Vec<String> {
        let ErrorKind::MissingStateValue {
            name,
            primed: got_primed,
        } = error.kind
        else {
            panic!("{phase} expected an unassigned variable, got {error}");
        };
        assert_eq!(got_primed, primed);
        vec![
            "error".into(),
            phase.into(),
            name,
            format!("{}:{}", error.span.start.line, error.span.start.column),
        ]
    }

    #[test]
    fn outside_next_enabled_and_frozen_subscripts() {
        let receipt: Json = serde_json::from_str(include_str!(
            "../../../baseline/action-evaluation-order.json"
        ))
        .unwrap();
        let module = parse_module(
            receipt["sources"]["OutsideEnabled.tla"]["text"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let start = ValueFrame::from([("x".into(), Value::int(0))]);
        let end = ValueFrame::from([("x".into(), Value::int(1))]);
        let here = Context::new(&env, &start);
        let relation = Relation::new(Native::utf16());
        let outside = diodor_syntax::parse_expression("ENABLED Outside").unwrap();
        assert!(
            diodor_eval::Evaluator::new(Native::utf16())
                .predicate(&outside, here)
                .unwrap()
        );
        assert!(
            relation
                .matches(Invocation::Named("IsEnabled"), here)
                .unwrap()
        );
        assert!(
            relation
                .enabled(Invocation::Named("Outside"), here)
                .unwrap()
        );
        assert!(
            !relation
                .matches(Invocation::Named("Next"), here.with_next(&end))
                .unwrap()
        );
        assert!(
            relation
                .matches(Invocation::Named("Outside"), here.with_next(&end))
                .unwrap()
        );
        assert!(
            !relation
                .matches(Invocation::Named("Admit"), Context::new(&env, &end))
                .unwrap()
        );
    }

    #[test]
    fn assigns_a_constructed_function_and_yields_the_first_interval_binding() {
        let module = parse_module(
            r"---- MODULE Construct ----
EXTENDS Naturals
VARIABLE x
Start == x = [k \in {1} |-> k + 2]
Step == x' \in 2147483646..2147483647
====",
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let empty = ValueFrame::new();
        let native = Native::utf16();
        let relation = Relation::new(native).with_work_limit(64);
        let ControlFlow::Break(initial) = relation
            .init(
                Invocation::Named("Start"),
                Context::new(&env, &empty),
                |event| match event {
                    Event::Candidate(candidate) => ControlFlow::Break(candidate.state.clone()),
                    Event::Effect(_) => ControlFlow::Continue(()),
                },
            )
            .unwrap()
        else {
            panic!("missing initial state");
        };
        assert_eq!(
            native
                .apply(&initial["x"], &Value::int(1))
                .unwrap()
                .as_int(),
            Some(3)
        );
        let result = relation
            .next(
                Invocation::Named("Step"),
                Context::new(&env, &initial).with_next(&empty),
                |event| match event {
                    Event::Candidate(candidate) => {
                        ControlFlow::Break(candidate.state["x"].as_int())
                    }
                    Event::Effect(_) => ControlFlow::Continue(()),
                },
            )
            .unwrap();
        assert_eq!(result, ControlFlow::Break(Some(i32::MAX - 1)));
    }

    // TLC 1.7.4 FastTool raw callbacks on these whole modules. For each
    // quantifier the leftmost binder advances fastest.
    type Observed = (i32, &'static str, usize);
    const BRANCH_CASES: [(&str, &[Observed]); 6] = [
        (
            r"---- MODULE BindOrder ----
EXTENDS Integers
VARIABLE x
Init == x = 0
One(a,b) == x' = 10 * a + b
Next == \E a,b \in {2,1}: One(a,b)
====
",
            &[
                (11, "One", 0),
                (21, "One", 1),
                (12, "One", 2),
                (22, "One", 3),
            ],
        ),
        (
            r"---- MODULE BoundDomain ----
EXTENDS Integers
VARIABLE x
Init == x = 2
One(a,b) == x' = 10 * a + b
Next == \E a \in {2,1}, b \in 1..x: One(a,b)
====
",
            &[
                (11, "Next", 0),
                (21, "Next", 0),
                (12, "Next", 0),
                (22, "Next", 0),
            ],
        ),
        (
            r"---- MODULE CaseOrder ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == CASE x = 0 -> x' = 1 [] x < 2 -> x' = 2 [] OTHER -> x' = 3
====
",
            &[(1, "Next", 0)],
        ),
        (
            r"---- MODULE BoxOrder ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Fire == x' \in {2,0,1}
Next == [Fire]_x
====
",
            &[
                (0, "Next", 0),
                (1, "Next", 0),
                (2, "Next", 0),
                (0, "Next", 0),
            ],
        ),
        (
            r"---- MODULE LocalRecursion ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == LET RECURSIVE Down(_)
            Down(n) == IF n = 0 THEN x' = 9
                       ELSE (x' = n \/ Down(n - 1))
        IN Down(2)
====
",
            &[(2, "Down", 0), (1, "Down", 0), (9, "Down", 0)],
        ),
        (
            r"---- MODULE AliasOrder ----
EXTENDS Integers
VARIABLE x
Init == x = 0
N == 2
Pair(a) == x' = a \/ x' = a + 1
Alias == Pair(N)
Next == Alias \/ Pair(x)
====
",
            &[
                (2, "Pair", 0),
                (3, "Pair", 1),
                (0, "Pair", 2),
                (1, "Pair", 2),
            ],
        ),
    ];

    #[test]
    fn fresh_native_branch_controls() {
        for (source, expected) in BRANCH_CASES {
            let model = parse_module(source).unwrap();
            let defs = definitions(&model);
            let params = parameters(&defs);
            let seed = ValueFrame::new();
            let env = environment(&model, &defs, &params, ValueFrame::new());
            let relation = Relation::new(Native::utf16());
            let init = relation
                .init(
                    Invocation::Named("Init"),
                    Context::new(&env, &seed),
                    |event| {
                        let Event::Candidate(candidate) = event else {
                            panic!("unexpected Init effect")
                        };
                        ControlFlow::Break(candidate.state.clone())
                    },
                )
                .unwrap()
                .break_value()
                .unwrap();
            let pair = Context::new(&env, &init).with_next(&seed);
            let mut got = Vec::new();
            let outcome = relation
                .next(Invocation::Named("Next"), pair, |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("unexpected Next effect")
                    };
                    assert!(candidate.complete);
                    assert!(
                        relation
                            .matches(Invocation::Named("Next"), pair.with_next(candidate.state))
                            .unwrap()
                    );
                    got.push((
                        candidate.state["x"].as_int().unwrap(),
                        candidate.action.name,
                        candidate.action.ordinal,
                    ));
                    ControlFlow::<()>::Continue(())
                })
                .unwrap();
            assert_eq!(outcome, ControlFlow::Continue(()));
            assert_eq!(got, expected, "{}", model.name.text);
        }
    }

    const RECORD_SET_ACTIONS: &str = r"---- MODULE RecordSetActions ----
EXTENDS Integers, TLC
VARIABLE q
Targets == 1..2
StaticDomain == [target : Targets, pad : {0,1}]
DynamicDomain == [target : 1..q, pad : {0,1}]
EffectDomain == [target : Targets, pad : {PrintT(7), FALSE}]
Observe(e) == q' = e.target
Fallback == q' = 3
Next ==
    \/ (\E e \in StaticDomain : Observe(e))
    \/ Fallback
DynamicNext ==
    \/ (\E e \in DynamicDomain : Observe(e))
    \/ Fallback
EffectNext ==
    \/ (\E e \in EffectDomain : Observe(e))
    \/ Fallback
====
";

    fn assert_record_set_action_trace(
        next: &'static str,
        discovers_observe: bool,
        expected_effects: &[(usize, String)],
    ) {
        use diodor_eval::relation::{Action, Effect};
        use diodor_syntax::ExprKind;

        let model = parse_module(RECORD_SET_ACTIONS).unwrap();
        let defs = definitions(&model);
        let params = parameters(&defs);
        let env = environment(&model, &defs, &params, ValueFrame::new());
        let current = ValueFrame::from([("q".into(), Value::int(2))]);
        let seed = ValueFrame::new();
        let pair = Context::new(&env, &current).with_next(&seed);
        let body = |name| &defs.iter().find(|def| def.name.text == name).unwrap().body;
        let ExprKind::Junction { items, .. } = &body(next).kind else {
            panic!("expected a disjunction for {next}");
        };
        let ExprKind::Group(quantifier) = &items[0].operand.kind else {
            panic!("expected a parenthesized quantifier for {next}");
        };

        let mut candidates = Vec::new();
        let mut effects = Vec::new();
        let outcome = Relation::new(Native::utf16())
            .next(Invocation::Named(next), pair, |event| {
                match event {
                    Event::Candidate(candidate) => {
                        assert_eq!(candidate.phase, Phase::Next);
                        assert!(candidate.complete);
                        assert_eq!(candidate.state.iter().count(), 1);
                        candidates.push((candidate.state["q"].as_int().unwrap(), candidate.action));
                    }
                    Event::Effect(Effect::Output(output)) => {
                        effects.push((candidates.len(), output.to_owned()));
                    }
                    Event::Effect(effect) => panic!("unexpected effect {effect}"),
                }
                ControlFlow::<()>::Continue(())
            })
            .unwrap();
        assert_eq!(outcome, ControlFlow::Continue(()));
        assert_eq!(effects, expected_effects);

        // The pad column produces two distinct records per target, both of
        // which must reach the callback even though their states are equal.
        let (name, span) = if discovers_observe {
            ("Observe", body("Observe").span)
        } else {
            (next, quantifier.span)
        };
        let mut expected = [1, 2, 1, 2]
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                let ordinal = if discovers_observe { index } else { 0 };
                (
                    value,
                    Action {
                        name,
                        enclosing: name,
                        span,
                        ordinal,
                    },
                )
            })
            .collect::<Vec<_>>();
        expected.push((
            3,
            Action {
                name: "Fallback",
                enclosing: "Fallback",
                span: body("Fallback").span,
                ordinal: if discovers_observe { 4 } else { 1 },
            },
        ));
        assert_eq!(candidates, expected, "{next}");
    }

    #[test]
    fn record_set_action_provenance_static() {
        assert_record_set_action_trace("Next", true, &[]);
    }

    #[test]
    fn record_set_action_provenance_conservative() {
        assert_record_set_action_trace("DynamicNext", false, &[]);
        assert_record_set_action_trace("EffectNext", false, &[(0, "7".into())]);
    }

    const RELATION_CONDITIONS: &str = r#"---- MODULE RelationConditions ----
EXTENDS Integers, TLC
VARIABLES x, y
vars == <<x, y>>
Init == x \in {0, 1} /\ y = 0
Next == x' = x /\ UNCHANGED y
Outside == x = 0 /\ x' \in {0, 1} /\ UNCHANGED y
Admit == x = 0
Moved == <<Outside>>_vars
Square == [Outside]_vars
Partial == <<x' = 1>>_vars
PartialSame == <<x' = 0>>_vars
Free == <<TRUE>>_vars
Virtual == <<x' = 1>>_(x + y)
Bare == ENABLED (x' = 1)
CanMove == ENABLED Moved
CanPartial == ENABLED Partial
CanPartialSame == ENABLED PartialSame
CanFree == ENABLED Free
CanVirtual == ENABLED Virtual
CannotEarly == ENABLED (x' > 0 /\ x' = 1)
CanInert == ENABLED <<UNCHANGED vars>>_vars
Fail == Assert(x' = 1, "explosive")
FailSquare == [Fail]_vars
FailAngle == <<Fail>>_vars
Noisy == PrintT(x) /\ x' = 1 /\ UNCHANGED y
CanPrint == ENABLED <<Noisy>>_vars
Check == CanPrint /\ UNCHANGED vars
====
"#;

    #[test]
    fn fresh_native_enabled_and_pair_controls() {
        let module = parse_module(RELATION_CONDITIONS).unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let start = ValueFrame::from([("x".into(), Value::int(0)), ("y".into(), Value::int(0))]);
        let mut end = start.clone();
        end.insert("x".into(), Value::int(1));
        let here = Context::new(&env, &start);
        let relation = Relation::new(Native::utf16());

        for (name, same, changed) in [
            ("Outside", true, true),
            ("Moved", false, true),
            ("Square", true, true),
            ("Bare", true, true),
            ("CanMove", true, true),
            ("CanInert", false, false),
            ("CanPrint", true, true),
        ] {
            assert_eq!(
                relation
                    .matches(Invocation::Named(name), here.with_next(&start))
                    .unwrap(),
                same,
                "{name}"
            );
            assert_eq!(
                relation
                    .matches(Invocation::Named(name), here.with_next(&end))
                    .unwrap(),
                changed,
                "{name}"
            );
        }
        for (name, variable) in [
            ("CanPartial", "y"),
            ("CanPartialSame", "y"),
            ("CanFree", "x"),
            ("CanVirtual", "y"),
            ("CannotEarly", "x"),
        ] {
            let failure = relation.matches(Invocation::Named(name), here).unwrap_err();
            assert_eq!(
                failure.error.kind,
                ErrorKind::MissingStateValue {
                    name: variable.into(),
                    primed: true
                },
                "{name}"
            );
        }
        for name in ["FailSquare", "FailAngle"] {
            let error = relation
                .matches(Invocation::Named(name), here.with_next(&start))
                .unwrap_err();
            assert!(
                matches!(error.error.kind, ErrorKind::AssertionFailed(_)),
                "{name}"
            );
            assert!(
                relation
                    .matches(Invocation::Named(name), here.with_next(&end))
                    .unwrap(),
                "{name}"
            );
        }
        let seed = ValueFrame::new();
        let stopped = relation
            .next(Invocation::Named("Check"), here.with_next(&seed), |event| {
                let Event::Candidate(candidate) = event else {
                    panic!("speculative Print escaped")
                };
                assert!(candidate.complete);
                ControlFlow::Break(())
            })
            .unwrap();
        assert_eq!(stopped, ControlFlow::Break(()));
    }

    #[test]
    fn effects_failures_and_break_preserve_the_prefix() {
        let module = parse_module(
            r#"---- MODULE RelationEffects ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Rejected == PrintT(x + 4) /\ FALSE
Good == x' = 1 /\ PrintT(x')
Bad == PrintT(x + 2) /\ Assert(x > 0, "stop")
Late == PrintT(x + 3) /\ x' = 3
Next == Rejected \/ Good \/ Bad \/ Late
Wide == x' \in 1..1000000000
RECURSIVE Spin(_)
Spin(n) == Spin(n + 1)
Infinite == Spin(0)
====
"#,
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let empty = ValueFrame::new();
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let state = ValueFrame::from([("x".into(), Value::int(0))]);
        let ctx = Context::new(&env, &state).with_next(&empty);
        let relation = Relation::new(Native::utf16());
        let mut trace = Vec::new();
        let failure = relation
            .next(Invocation::Named("Next"), ctx, |event| {
                trace.push(match event {
                    Event::Candidate(candidate) => candidate.action.name.into(),
                    Event::Effect(effect) => effect.to_string(),
                });
                ControlFlow::<()>::Continue(())
            })
            .unwrap_err();
        assert_eq!(trace, ["4", "1", "Good", "2"]);
        assert_eq!(failure.action.name, "Bad");
        assert_eq!(failure.phase, Phase::Next);
        assert_eq!(
            failure.error.kind,
            ErrorKind::AssertionFailed("\"stop\"".into())
        );

        trace.clear();
        let stopped = relation
            .next(Invocation::Named("Next"), ctx, |event| match event {
                Event::Candidate(candidate) => ControlFlow::Break(candidate.action.name),
                Event::Effect(effect) => {
                    trace.push(effect.to_string());
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(stopped, ControlFlow::Break("Good"));
        assert_eq!(trace, ["4", "1"]);
        assert!(relation.enabled(Invocation::Named("Next"), ctx).unwrap());

        let first = relation
            .next(Invocation::Named("Wide"), ctx, |event| {
                let Event::Candidate(candidate) = event else {
                    panic!("unexpected effect")
                };
                ControlFlow::Break(candidate.state["x"].as_int().unwrap())
            })
            .unwrap();
        assert_eq!(first, ControlFlow::Break(1));
        let mut seen = 0;
        let failure = Relation::new(Native::utf16())
            .with_work_limit(20)
            .next(Invocation::Named("Wide"), ctx, |_| {
                seen += 1;
                ControlFlow::<()>::Continue(())
            })
            .unwrap_err();
        assert!(seen > 0);
        assert_eq!(failure.error.kind, ErrorKind::WorkLimit);
        let failure = relation
            .next(Invocation::Named("Infinite"), ctx, |_| -> ControlFlow<()> {
                panic!("recursive loop emitted a candidate")
            })
            .unwrap_err();
        assert_eq!(failure.error.kind, ErrorKind::DepthLimit);
    }

    #[test]
    fn constructive_implication_preserves_raw_order_and_action() {
        let module = parse_module(
            r#"---- MODULE Implication ----
EXTENDS TLC
VARIABLE x
Skipped == /\ ((PrintT(0) /\ FALSE) => (PrintT(99) /\ Assert(FALSE, "skipped")))
           /\ x' = 0
First == PrintT(1) /\ x' = 1
Again == PrintT(2) /\ x' = 1
Second == PrintT(3) /\ x' = 2
Bad == PrintT(4) /\ Assert(FALSE, "rhs")
Guarded == (PrintT(10) \/ Assert(FALSE, "antecedent")) => (First \/ Again \/ Second \/ Bad)
Later == x' = 3
Next == Skipped \/ Guarded \/ Later
Scalar == TRUE => (PrintT(20) \/ Assert(FALSE, "scalar"))
====
"#,
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let span = |name| {
            defs.iter()
                .find(|def| def.name.text == name)
                .unwrap()
                .body
                .span
        };
        let current = ValueFrame::from([("x".into(), Value::int(0))]);
        let empty = ValueFrame::new();
        let ctx = Context::new(&env, &current).with_next(&empty);
        let relation = Relation::new(Native::utf16());
        let mut trace = Vec::new();
        let failure = relation
            .next(Invocation::Named("Next"), ctx, |event| {
                trace.push(match event {
                    Event::Effect(effect) => effect.to_string(),
                    Event::Candidate(candidate) => {
                        assert!(candidate.complete);
                        let action = candidate.action;
                        assert_eq!(action.enclosing, action.name);
                        assert_eq!(action.span, span(action.name));
                        format!(
                            "{} {} x={}",
                            action.name,
                            action.ordinal,
                            candidate.state["x"].as_int().unwrap()
                        )
                    }
                });
                ControlFlow::<()>::Continue(())
            })
            .unwrap_err();
        assert_eq!(
            trace,
            [
                "0",
                "Skipped 0 x=0",
                "10",
                "1",
                "Guarded 1 x=1",
                "2",
                "Guarded 1 x=1",
                "3",
                "Guarded 1 x=2",
                "4"
            ]
        );
        assert_eq!(failure.phase, Phase::Next);
        assert_eq!(failure.action.name, "Guarded");
        assert_eq!(failure.action.enclosing, "Guarded");
        assert_eq!(failure.action.span, span("Guarded"));
        assert_eq!(failure.action.ordinal, 1);
        assert_eq!(failure.error.span.start.line, span("Bad").start.line);
        assert_eq!(
            failure.error.kind,
            ErrorKind::AssertionFailed("\"rhs\"".into())
        );

        trace.clear();
        let stopped = relation
            .next(Invocation::Named("Guarded"), ctx, |event| match event {
                Event::Candidate(candidate) => ControlFlow::Break(candidate.action.name),
                Event::Effect(effect) => {
                    trace.push(effect.to_string());
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(stopped, ControlFlow::Break("Guarded"));
        assert_eq!(trace, ["10", "1"]);
        assert!(relation.enabled(Invocation::Named("Guarded"), ctx).unwrap());
        assert!(
            relation
                .matches(Invocation::Named("Scalar"), ctx.with_next(&current))
                .unwrap()
        );
    }

    #[test]
    fn constructive_implication_false_guard_preserves_work_allowance() {
        let empty = ValueFrame::new();
        let env = Environment::new(ValueFrame::new());
        let ctx = Context::new(&env, &empty).with_next(&empty);
        let expression = diodor_syntax::parse_expression("FALSE => 1").unwrap();
        let run = |relation: Relation<'_>, expression| {
            relation.next(
                Invocation::Expression {
                    name: "Guarded",
                    expression,
                },
                ctx,
                |_| ControlFlow::Break(()),
            )
        };
        let native = Native::utf16();
        let failure = run(Relation::new(native).with_work_limit(3), &expression).unwrap_err();
        assert_eq!(failure.error.kind, ErrorKind::WorkLimit);
        assert_eq!(failure.error.span.end.offset, "FALSE".len());
        assert_eq!(
            run(Relation::new(native).with_work_limit(4), &expression).unwrap(),
            ControlFlow::Break(())
        );
    }

    #[test]
    fn flat_rows_restore_sibling_depth_and_keep_branch_order() {
        let variables = (0..32).map(|i| format!("v{i}")).collect::<Vec<_>>();
        let names = variables.join(", ");
        let flags = std::iter::repeat_n("    /\\ Pass\n", 24).collect::<String>();
        let source = format!(
            r"---- MODULE FlatRows ----
EXTENDS Integers, TLC
VARIABLES x, {names}
Fields == <<{names}>>
Pass == TRUE
Next ==
    /\ x' \in {{2, 1}}
{flags}    /\ UNCHANGED Fields
    /\ (PrintT(x') \/ PrintT(x' + 10))
====
"
        );
        let module = parse_module(&source).unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let mut current = ValueFrame::from([("x".into(), Value::int(0))]);
        current.extend(variables.into_iter().map(|name| (name, Value::int(5))));
        let seed = ValueFrame::from([("v31".into(), Value::int(5))]);
        let ctx = Context::new(&env, &current).with_next(&seed);
        let relation = Relation::new(Native::utf16());
        let mut trace = Vec::new();
        assert_eq!(
            relation
                .next(Invocation::Named("Next"), ctx, |event| {
                    match event {
                        Event::Effect(effect) => trace.push(effect.to_string()),
                        Event::Candidate(candidate) => {
                            assert!(candidate.complete);
                            assert_eq!(candidate.state["v31"].as_int(), Some(5));
                            trace.push(format!("x={}", candidate.state["x"].as_int().unwrap()));
                        }
                    }
                    ControlFlow::<()>::Continue(())
                })
                .unwrap(),
            ControlFlow::Continue(())
        );
        // The state is complete, so TLC stops at the first part that holds.
        assert_eq!(trace, ["1", "x=1", "2", "x=2"]);
        assert!(relation.enabled(Invocation::Named("Next"), ctx).unwrap());
    }

    #[test]
    fn recursive_function_and_enabled_reentry_are_depth_limited_on_a_worker() {
        std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(|| {
                let module = parse_module(
                    r"---- MODULE DeepRelation ----
EXTENDS Integers
VARIABLE x
Function == LET f[n \in 0..10000] == IF n = 0 THEN 0 ELSE f[n - 1]
            IN x' = f[10000]
RECURSIVE Probe
Probe == ENABLED Probe
====",
                )
                .unwrap();
                let defs = definitions(&module);
                let params = parameters(&defs);
                let env = environment(&module, &defs, &params, ValueFrame::new());
                let current = ValueFrame::from([("x".into(), Value::int(0))]);
                let empty = ValueFrame::new();
                let ctx = Context::new(&env, &current).with_next(&empty);
                let relation = Relation::new(Native::utf16());
                for name in ["Function", "Probe"] {
                    let failure = relation
                        .next(Invocation::Named(name), ctx, |_| -> ControlFlow<()> {
                            panic!("deep relation emitted a candidate")
                        })
                        .unwrap_err();
                    assert_eq!(failure.error.kind, ErrorKind::DepthLimit, "{name}");
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn relation_deadline_and_explicit_budget_report_typed_exhaustion() {
        let module = parse_module(
            r"---- MODULE RelationLimits ----
EXTENDS Integers
VARIABLE x
Next == x' \in 2147483647..2147483647
====",
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let current = ValueFrame::from([("x".into(), Value::int(0))]);
        let empty = ValueFrame::new();
        let ctx = Context::new(&env, &current).with_next(&empty);
        let next = Invocation::Named("Next");

        let expired = Relation::new(Native::utf16()).with_deadline(Instant::now());
        assert_eq!(
            expired.enabled(next, ctx).unwrap_err().error.kind,
            ErrorKind::DeadlineExceeded
        );

        let bounded = Relation::new(Native::utf16())
            .with_deadline(Instant::now() + Duration::from_secs(60))
            .with_work_limit(24);
        let mut first = Vec::new();
        let failure = bounded
            .next(next, ctx, |event| {
                let Event::Candidate(candidate) = event else {
                    panic!("unexpected effect")
                };
                first.push(candidate.state["x"].as_int().unwrap());
                ControlFlow::<()>::Continue(())
            })
            .unwrap_err();
        assert_eq!(&first[..2], &[i32::MAX, i32::MIN]);
        assert_eq!(failure.error.kind, ErrorKind::WorkLimit);
    }

    const RECORD_BINDING_PROBE: &str = r#"---- MODULE RecordBindingProbe ----
EXTENDS Naturals
CONSTANT Mode
VARIABLE q
RecordsA == [z : {1,0}, m : {1,0}, a : {1,0}]
RecordsB == [a : {1,0}, z : {1,0}, m : {1,0}]
RecordsS == [z : {"mm","aa","zz"}, a : {1,0}]
RecordCode(r) == 4*r.z + 2*r.m + r.a
StringCode(s) == IF s = "zz" THEN 0 ELSE IF s = "aa" THEN 1 ELSE 2
Init ==
    CASE Mode = 0 -> \E r \in RecordsA : q = RecordCode(r)
      [] Mode = 1 -> \E r \in RecordsB : q = RecordCode(r)
      [] Mode = 2 -> \E r \in RecordsS : q = 2*StringCode(r.z) + r.a
      [] Mode = 3 -> \E t \in {1,0} \X {1,0} \X {1,0} : q = 4*t[1] + 2*t[2] + t[3]
      [] Mode = 4 -> \E i \in {1,0}, j \in {1,0}, k \in {1,0} : q = 4*i + 2*j + k
      [] OTHER -> \E r \in RecordsB : /\ r.m = 1 /\ q = r.z
Next ==
    /\ q < 10
    /\ CASE Mode = 0 -> \E r \in RecordsA : q' = 10 + RecordCode(r)
         [] Mode = 1 -> \E r \in RecordsB : q' = 10 + RecordCode(r)
         [] Mode = 2 -> \E r \in RecordsS : q' = 10 + 2*StringCode(r.z) + r.a
         [] Mode = 3 -> \E t \in {1,0} \X {1,0} \X {1,0} : q' = 10 + 4*t[1] + 2*t[2] + t[3]
         [] Mode = 4 -> \E i \in {1,0}, j \in {1,0}, k \in {1,0} : q' = 10 + 4*i + 2*j + k
         [] OTHER -> \E r \in RecordsB : /\ r.m = 1 /\ q' = 10 + r.z
EmitRecord == \E r \in RecordsB : q = r
DuplicateLabels == \E r \in [z : {0}, a : {0}, z : {1}] : q = r.z
===="#;

    fn record_binding_callbacks(mode: i32, phase: Phase) -> Vec<i32> {
        let module = parse_module(RECORD_BINDING_PROBE).unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(
            &module,
            &defs,
            &params,
            ValueFrame::from([("Mode".into(), Value::int(mode))]),
        );
        let order = diodor_values::TextOrder::from_interned(["z", "m", "a", "zz", "aa", "mm"]);
        let relation = Relation::new(Native::interned(&order));
        let seed = ValueFrame::new();
        let current = ValueFrame::from([("q".into(), Value::int(0))]);
        let mut callbacks = Vec::new();
        let visit = |event: Event<'_, '_>| {
            let Event::Candidate(candidate) = event else {
                panic!("unexpected record binding effect");
            };
            assert_eq!(candidate.phase, phase);
            assert!(candidate.complete);
            callbacks.push(candidate.state["q"].as_int().unwrap());
            ControlFlow::<()>::Continue(())
        };
        let outcome = match phase {
            Phase::Init => {
                relation.init(Invocation::Named("Init"), Context::new(&env, &seed), visit)
            }
            Phase::Next => relation.next(
                Invocation::Named("Next"),
                Context::new(&env, &current).with_next(&seed),
                visit,
            ),
            _ => panic!("expected a generation phase"),
        };
        assert_eq!(outcome.unwrap(), ControlFlow::Continue(()));
        callbacks
    }

    #[test]
    fn record_set_binding_init_token_order() {
        let expected = [0, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(record_binding_callbacks(0, Phase::Init), expected);
        assert_eq!(
            record_binding_callbacks(1, Phase::Init),
            expected,
            "RECORD_SET_BINDING_INIT_TOKEN_ORDER"
        );
    }

    #[test]
    fn record_set_binding_next_token_order() {
        let expected = [10, 11, 12, 13, 14, 15, 16, 17];
        assert_eq!(record_binding_callbacks(0, Phase::Next), expected);
        assert_eq!(
            record_binding_callbacks(1, Phase::Next),
            expected,
            "RECORD_SET_BINDING_NEXT_TOKEN_ORDER"
        );
    }

    #[test]
    fn record_set_binding_order_controls() {
        for (phase, offset) in [(Phase::Init, 0), (Phase::Next, 10)] {
            for (mode, expected) in [
                (2, &[0, 1, 2, 3, 4, 5][..]),
                (3, &[0, 1, 2, 3, 4, 5, 6, 7][..]),
                (4, &[0, 4, 2, 6, 1, 5, 3, 7][..]),
            ] {
                assert_eq!(
                    record_binding_callbacks(mode, phase),
                    expected
                        .iter()
                        .map(|value| offset + value)
                        .collect::<Vec<_>>(),
                    "{phase:?} mode {mode}"
                );
            }
            let mut raw = record_binding_callbacks(5, phase);
            raw.sort_unstable();
            assert_eq!(raw, [offset, offset, offset + 1, offset + 1]);
        }
    }

    #[test]
    fn record_set_binding_storage_and_choose_controls() {
        use diodor_eval::Evaluator;
        use diodor_syntax::parse_expression;
        use diodor_values::{Enumeration, TextOrder};

        let module = parse_module(RECORD_BINDING_PROBE).unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let order = TextOrder::from_interned(["z", "m", "a"]);
        let native = Native::interned(&order);
        let seed = ValueFrame::new();
        let ctx = Context::new(&env, &seed);
        let field_names = |record: &Value| {
            record
                .entries()
                .unwrap()
                .map(|(key, _)| key.as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };

        let mut eval = Evaluator::new(native);
        let choose = parse_expression(r"CHOOSE r \in RecordsB : RecordCode(r) > 0").unwrap();
        let chosen = eval.evaluate(&choose, ctx).unwrap();
        assert_eq!(field_names(&chosen), ["z", "m", "a"]);
        assert_eq!(native.field(&chosen, "a").unwrap().as_int(), Some(1));

        let literal = parse_expression("[a |-> 1, z |-> 2, m |-> 3]").unwrap();
        assert_eq!(
            field_names(&eval.evaluate(&literal, ctx).unwrap()),
            ["a", "z", "m"]
        );

        let records = parse_expression("RecordsB").unwrap();
        let stored = eval.evaluate(&records, ctx).unwrap();
        let stored_codes = native
            .enumerate(&stored, Enumeration::Stored)
            .unwrap()
            .map(|record| {
                assert_eq!(field_names(&record), ["a", "z", "m"]);
                let int = |name| native.field(&record, name).unwrap().as_int().unwrap();
                4 * int("z") + 2 * int("m") + int("a")
            })
            .collect::<Vec<_>>();
        assert_eq!(stored_codes, [0, 2, 4, 6, 1, 3, 5, 7]);

        let mut count = 0;
        let relation = Relation::new(native);
        let outcome = relation
            .init(Invocation::Named("EmitRecord"), ctx, |event| {
                let Event::Candidate(candidate) = event else {
                    panic!("unexpected record binding effect");
                };
                assert_eq!(field_names(&candidate.state["q"]), ["a", "z", "m"]);
                count += 1;
                ControlFlow::<()>::Continue(())
            })
            .unwrap();
        assert_eq!(outcome, ControlFlow::Continue(()));
        assert_eq!(count, 8);

        let failure = relation
            .init(
                Invocation::Named("DuplicateLabels"),
                ctx,
                |_| -> ControlFlow<()> {
                    panic!("duplicate record labels emitted a candidate");
                },
            )
            .unwrap_err();
        assert_eq!(
            failure.error.kind,
            ErrorKind::Value(diodor_values::ValueError::DuplicateDomainKey {
                kind: diodor_values::Kind::Record,
            })
        );
    }

    #[test]
    fn closure_bindings_partial_frames_and_text_order() {
        use diodor_eval::Argument;
        use diodor_values::TextOrder;

        let module = parse_module(
            r#"---- MODULE RelationClosures ----
EXTENDS Integers
CONSTANT base
VARIABLES x, y
Init == x = base /\ y \in {"a", "z"}
Apply(F(_), n) == F(n) /\ UNCHANGED y
Add(n) == x' = base + n
TuplePattern == \E <<a, b>> \in {<<2, 1>>, <<1, 2>>}: x' = a /\ y' = b
Derived == x' \in {1, 2} /\ y' = 2 - x' /\ UNCHANGED (x + y)
====
"#,
        )
        .unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(
            &module,
            &defs,
            &params,
            ValueFrame::from([("base".into(), Value::int(7))]),
        );
        let order = TextOrder::from_interned(["z", "a"]);
        let relation = Relation::new(Native::interned(&order));
        let partial = ValueFrame::from([("x".into(), Value::int(7))]);
        let mut got = Vec::new();
        let outcome = relation
            .init(
                Invocation::Named("Init"),
                Context::new(&env, &partial),
                |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("unexpected effect")
                    };
                    assert!(candidate.complete);
                    got.push(candidate.state["y"].as_str().unwrap().to_owned());
                    ControlFlow::<()>::Continue(())
                },
            )
            .unwrap();
        assert_eq!(outcome, ControlFlow::Continue(()));
        assert_eq!(got, ["z", "a"]);

        let apply = OperatorClosure::new(&params[1], &defs[1].body);
        let add = OperatorClosure::new(&params[2], &defs[2].body)
            .with_bindings([("base", Value::int(11).into())]);
        let arguments = [Argument::Operator(add), Value::int(2).into()];
        let call = Invocation::Closure {
            name: "BoundApply",
            operator: &apply,
            arguments: &arguments,
        };
        let current = ValueFrame::from([("x".into(), Value::int(1)), ("y".into(), Value::int(1))]);
        let proposed = ValueFrame::from([("x".into(), Value::int(13))]);
        let ctx = Context::new(&env, &current).with_next(&proposed);
        assert_eq!(
            relation
                .next(call, ctx, |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("unexpected effect")
                    };
                    assert!(candidate.complete);
                    assert_eq!(candidate.action.name, "BoundApply");
                    assert_eq!(candidate.state["x"].as_int(), Some(13));
                    assert_eq!(candidate.state["y"].as_int(), Some(1));
                    ControlFlow::Break(())
                })
                .unwrap(),
            ControlFlow::Break(())
        );

        let empty = ValueFrame::new();
        for name in ["TuplePattern", "Derived"] {
            let mut states = Vec::new();
            let outcome = relation
                .next(Invocation::Named(name), ctx.with_next(&empty), |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("unexpected effect")
                    };
                    assert!(
                        relation
                            .matches(Invocation::Named(name), ctx.with_next(candidate.state))
                            .unwrap()
                    );
                    states.push((
                        candidate.state["x"].as_int().unwrap(),
                        candidate.state["y"].as_int().unwrap(),
                    ));
                    ControlFlow::<()>::Continue(())
                })
                .unwrap();
            assert_eq!(outcome, ControlFlow::Continue(()));
            let expected = if name == "TuplePattern" {
                [(1, 2), (2, 1)]
            } else {
                [(1, 1), (2, 0)]
            };
            assert_eq!(states, expected, "{name}");
        }
    }

    #[test]
    fn constructed_frames_share_storage_until_an_independent_write() {
        let source = r"---- MODULE SharedFrames ----
EXTENDS Naturals
VARIABLES z, x
Alias == x
NextAlias == Alias'
Init == /\ z = 7 /\ x = 0
Next == /\ Alias' \in {1, 2}
        /\ z' = z
        /\ LET x == 42 IN x # Alias /\ NextAlias \in {1, 2}
====";
        let module = parse_module(source).unwrap();
        let defs = definitions(&module);
        let params = parameters(&defs);
        let env = environment(&module, &defs, &params, ValueFrame::new());
        let relation = Relation::new(Native::utf16());
        let seed = ValueFrame::from([("z".into(), Value::int(7))]);
        let initial = relation
            .init(
                Invocation::Named("Init"),
                Context::new(&env, &seed),
                |event| {
                    let Event::Candidate(candidate) = event else {
                        panic!("unexpected Init effect");
                    };
                    assert!(candidate.complete);
                    ControlFlow::Break(candidate.state.clone())
                },
            )
            .unwrap();
        let ControlFlow::Break(mut current) = initial else {
            panic!("missing Init candidate");
        };

        let mut branches = Vec::new();
        let result = relation.next(
            Invocation::Named("Next"),
            Context::new(&env, &current).with_next(&seed),
            |event| {
                let Event::Candidate(candidate) = event else {
                    panic!("unexpected Next effect");
                };
                assert!(candidate.complete);
                let snapshot = candidate.state.clone();
                assert!(std::ptr::eq(
                    &raw const snapshot["x"],
                    &raw const candidate.state["x"]
                ));
                assert!(
                    snapshot
                        .iter()
                        .map(|(name, _)| name.as_str())
                        .eq(["x", "z"])
                );
                branches.push(snapshot);
                ControlFlow::<()>::Continue(())
            },
        );
        assert_eq!(result.unwrap(), ControlFlow::Continue(()));
        assert_eq!(
            branches
                .iter()
                .map(|state| render(state, &["z", "x"]))
                .collect::<Vec<_>>(),
            ["{z=7, x=1}", "{z=7, x=2}"]
        );
        let snapshot = current.clone();
        current.insert("x".into(), Value::int(9));
        branches[0].insert("z".into(), Value::int(5));
        assert_eq!(snapshot["x"].as_int(), Some(0));
        assert_eq!(branches[1]["z"].as_int(), Some(7));
        assert_eq!(seed["z"].as_int(), Some(7));
        assert!(seed.get("x").is_none());
    }
}
