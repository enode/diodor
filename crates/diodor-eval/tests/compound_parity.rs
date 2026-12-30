//! Checks compound evaluation against native TLC observations.

#[cfg(test)]
mod tests {
    use diodor_eval::{
        Bounded, Context, Environment, ErrorKind, Evaluator, OperatorClosure, Parameter,
        StandardModule, ValueFrame,
    };
    use diodor_syntax::{
        module::{Declaration, parse_module},
        parse_expression,
    };
    use diodor_values::{Native, Value};
    use serde_json::Value as Json;

    fn held_out(case: &str) {
        let receipts: Json = serde_json::from_str(include_str!(
            "../../../baseline/compound-expression-controls.json"
        ))
        .unwrap();
        let row = receipts["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["case"] == case)
            .unwrap();
        let module = parse_module(row["source"].as_str().unwrap()).unwrap();
        let declaration = module
            .declarations
            .iter()
            .find_map(|entry| match entry {
                Declaration::Definition(definition) if definition.name.text == "Probe" => {
                    Some(definition)
                }
                _ => None,
            })
            .unwrap();
        let mut env = Environment::default();
        for import in module.extends {
            env = env.with_standard(match import.text {
                "Naturals" => StandardModule::Naturals,
                "TLC" => StandardModule::Tlc,
                "FiniteSets" => StandardModule::FiniteSets,
                other => panic!("unexpected import {other}"),
            });
        }
        let parameters = [Parameter::Value(declaration.parameters[0].name.text)];
        let probe = OperatorClosure::new(&parameters, &declaration.body);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native);
        let value = eval
            .call(
                &probe,
                &[Value::int(0).into()],
                Context::new(&env, &ValueFrame::new()),
                declaration.body.span,
            )
            .unwrap();
        let mut prints = eval.take_effects();
        prints.push(
            native
                .format(&Value::tuple([Value::string("ORACLE_RESULT"), value]).unwrap())
                .unwrap(),
        );
        let expected: Vec<_> = row["ordered_prints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|event| event["native_display"].as_str().unwrap())
            .collect();
        assert_eq!(prints, expected);
    }

    #[test]
    fn sequential_except_with_scoped_previous_values() {
        held_out("except-sequential-scoped");
    }

    #[test]
    fn parent_child_and_sibling_except() {
        held_out("except-order-sibling-selectors");
    }

    #[test]
    fn bounded_binder_effects() {
        held_out("binder-effects-and-exists");
    }

    #[test]
    fn let_filter_in_choose_and_case() {
        held_out("choose-filter-case");
    }

    #[test]
    fn short_circuit_bindings_before_interval_wrap() {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_variables(["D"]);
        let state = ValueFrame::from([("D".into(), Value::interval(1, i32::MAX))]);
        let context = Context::new(&env, &state);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native).with_work_limit(100);
        for (source, expected) in [
            (r"\E i \in D : i = 1", Value::bool(true)),
            (r"\A i \in D : i # 1", Value::bool(false)),
            (r"CHOOSE i \in D : i = 1", Value::int(1)),
            (r"\E f \in [{1} -> D] : f[1] = 1", Value::bool(true)),
        ] {
            let expr = parse_expression(source).unwrap();
            assert!(
                native
                    .eq(&eval.evaluate(&expr, context).unwrap(), &expected)
                    .unwrap(),
                "{source}"
            );
        }
        let expr = parse_expression(r"\E i \in D : FALSE").unwrap();
        assert_eq!(
            eval.evaluate(&expr, context).unwrap_err().kind,
            ErrorKind::WorkLimit
        );

        let domain = parse_expression(r"DOMAIN [i \in D |-> 1 \div 0]").unwrap();
        let body = parse_expression("i = 1").unwrap();
        let parameters = [Parameter::Value("i")];
        let closure = OperatorClosure::new(&parameters, &body);
        assert_eq!(
            eval.bounded(Bounded::Choose, &domain, &closure, context, domain.span)
                .unwrap()
                .as_int(),
            Some(1)
        );
        assert_eq!(
            eval.bounded(Bounded::Exists, &domain, &closure, context, domain.span)
                .unwrap()
                .as_bool(),
            Some(true)
        );

        let wrap = ValueFrame::from([("D".into(), Value::interval(i32::MAX, i32::MAX))]);
        let wrap_context = Context::new(&env, &wrap);
        let expr = parse_expression(r"\E i \in D : i < 0").unwrap();
        assert!(eval.predicate(&expr, wrap_context).unwrap());
        let expr = parse_expression(r"CHOOSE i \in D : i < 0").unwrap();
        assert_eq!(
            eval.evaluate(&expr, wrap_context).unwrap_err().kind,
            ErrorKind::EmptyChoice
        );
    }

    #[test]
    fn binder_lists_and_cartesian_factors_have_distinct_orders() {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut eval = Evaluator::new(Native::utf16());

        for source in [
            r"\A a,b \in {2,1} : PrintT(<<a,b>>)",
            r"TLCEval([a,b \in {2,1} |-> Print(<<a,b>>,a+b)])",
            r"{Print(<<a,b>>,a+b) : a,b \in {2,1}}",
        ] {
            let expression = parse_expression(source).unwrap();
            eval.evaluate(&expression, context).unwrap();
            let effects = eval.take_effects();
            let pairs: Vec<_> = effects
                .iter()
                .map(|line| line.split("  ").next().unwrap())
                .collect();
            assert_eq!(
                pairs,
                ["<<1, 1>>", "<<2, 1>>", "<<1, 2>>", "<<2, 2>>"],
                "{source}"
            );
        }

        let expression =
            parse_expression(r"\A <<a,b>> \in ({2,1} \X {4,3}) : PrintT(<<a,b>>)").unwrap();
        assert!(eval.predicate(&expression, context).unwrap());
        assert_eq!(
            eval.take_effects(),
            ["<<1, 3>>", "<<1, 4>>", "<<2, 3>>", "<<2, 4>>"]
        );
    }

    #[test]
    fn finite_filter_is_demanded_per_lexical_binding_and_prime_view() {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc)
            .with_standard(StandardModule::FiniteSets)
            .with_variables(["x"]);
        let current = ValueFrame::from([("x".into(), Value::int(0))]);
        let next = ValueFrame::from([("x".into(), Value::int(1))]);
        let context = Context::new(&env, &current).with_next(&next);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native);
        let expr = parse_expression(
            r#"
        LET Check(k) ==
          LET S == {i \in 1..3 : Print(<<k,i>>,i > k)}
              Unused == {i \in {1} : PrintT("unused") /\ 1 \div 0 = 1}
          IN <<PrintT("enter"),
               CASE Cardinality(S) > 0 -> CHOOSE i \in S : TRUE
                    [] OTHER -> CHOOSE i \in Unused : TRUE,
               CHOOSE i \in S : TRUE, S>>
        IN <<Check(0), Check(1)>>
    "#,
        )
        .unwrap();
        assert_eq!(
            native
                .format(&eval.evaluate(&expr, context).unwrap())
                .unwrap(),
            "<<<<TRUE, 1, 1, {1, 2, 3}>>, <<TRUE, 2, 2, {2, 3}>>>>"
        );
        assert_eq!(
            eval.take_effects(),
            [
                r#""enter""#,
                "<<0, 1>>  TRUE",
                "<<0, 2>>  TRUE",
                "<<0, 3>>  TRUE",
                r#""enter""#,
                "<<1, 1>>  FALSE",
                "<<1, 2>>  TRUE",
                "<<1, 3>>  TRUE",
            ]
        );

        let expr = parse_expression(
            r"
        LET S == {i \in {1,2} : Print(<<x,i>>, i>x)}
        IN <<Cardinality(S), Cardinality(S'), CHOOSE i \in S : TRUE, CHOOSE i \in S' : TRUE>>
    ",
        )
        .unwrap();
        assert_eq!(
            native
                .format(&eval.evaluate(&expr, context).unwrap())
                .unwrap(),
            "<<2, 1, 1, 2>>"
        );
        assert_eq!(
            eval.take_effects(),
            [
                "<<0, 1>>  TRUE",
                "<<0, 2>>  TRUE",
                "<<1, 1>>  FALSE",
                "<<1, 2>>  TRUE",
                "<<1, 1>>  FALSE",
                "<<1, 2>>  TRUE",
            ]
        );
    }

    #[test]
    fn except_uses_the_replaced_shape_and_only_the_selected_lazy_range() {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut eval = Evaluator::new(Native::utf16());
        // Only force the fields we access. The other function entries would fail.
        let expr = parse_expression(
            r#"
        LET F[i \in 1..100000000] ==
              IF i = 2 THEN Print("lookup",7) ELSE 1 \div 0
            R == [[q |-> <<0>>, f |-> F]
                  EXCEPT !.q = <<2,3>>, !.q[2] = Print("new",@+4),
                         !.f[2] = @+1, !.f[2] = @+@,
                         !.q = <<@[1], @[2], @[2]>>, !.q[4] = Print("missing",@)]
        IN <<R.q,R.f[2]>>
    "#,
        )
        .unwrap();
        let native = Native::utf16();
        assert_eq!(
            native
                .format(&eval.evaluate(&expr, context).unwrap())
                .unwrap(),
            "<<<<2, 7, 7>>, 16>>"
        );
        assert_eq!(eval.take_effects(), [r#""new"  7"#, r#""lookup"  7"#]);
    }

    #[test]
    fn callback_bindings_stream_through_a_lazy_domain() {
        use std::ops::ControlFlow;

        use diodor_eval::relation::{Event, Invocation, Relation};

        let native = Native::utf16();
        let relation = Relation::new(native).with_work_limit(200);
        let env = Environment::new(ValueFrame::from([(
            "D".into(),
            Value::interval(2_147_483_646, i32::MAX),
        )]))
        .with_standard(StandardModule::Naturals)
        .with_standard(StandardModule::Tlc)
        .with_variables(["r", "picked"]);
        let empty = ValueFrame::new();
        let init = parse_expression(
            r"
        /\ r = [f |-> [k \in 1..2 |-> k+3]]
        /\ picked = 0
    ",
        )
        .unwrap();
        let ControlFlow::Break(initial) = relation
            .init(
                Invocation::Expression {
                    name: "Init",
                    expression: &init,
                },
                Context::new(&env, &empty),
                |event| match event {
                    Event::Candidate(candidate) => ControlFlow::Break(candidate.state.clone()),
                    Event::Effect(_) => ControlFlow::Continue(()),
                },
            )
            .unwrap()
        else {
            panic!("missing initial state")
        };
        assert_eq!(native.format(&initial["r"]).unwrap(), "[f |-> <<4, 5>>]");

        let context = Context::new(&env, &initial).with_next(&empty);
        let source = |body: &str| {
            format!(
                r"
        /\ r' = [f |-> [k \in 1..2 |-> r.f[k]+1]]
        /\ \E <<i,a,b>> \in
                 {{<<j,p,q>> \in ((DOMAIN [k \in D |-> {body}]) \X {{7}} \X {{8}}) : PrintT(j)}} :
                picked' = <<i, a, b, r'.f[2]>>
    "
            )
        };
        // TLC evaluates the function before it reads the domain.
        let failing = source(r"1 \div 0");
        let failing = parse_expression(&failing).unwrap();
        let failing = Invocation::Expression {
            name: "Next",
            expression: &failing,
        };
        let failure = relation
            .next(failing, context, |_| ControlFlow::<()>::Continue(()))
            .unwrap_err();
        assert!(matches!(failure.error.kind, ErrorKind::Arithmetic(_)));

        let next = source("k");
        let next = parse_expression(&next).unwrap();
        let mut effects = Vec::new();
        let result = relation
            .next(
                Invocation::Expression {
                    name: "Next",
                    expression: &next,
                },
                context,
                |event| match event {
                    Event::Candidate(candidate) => ControlFlow::Break(candidate.state.clone()),
                    Event::Effect(effect) => {
                        effects.push(effect.to_string());
                        ControlFlow::Continue(())
                    }
                },
            )
            .unwrap();
        let ControlFlow::Break(state) = result else {
            panic!("missing successor")
        };
        assert_eq!(effects, ["2147483646"]);
        assert_eq!(native.format(&state["r"]).unwrap(), "[f |-> <<5, 6>>]");
        assert_eq!(
            native.format(&state["picked"]).unwrap(),
            "<<2147483646, 7, 8, 6>>"
        );

        let no_witness = parse_expression(r"\E i \in D : FALSE").unwrap();
        let failure = relation
            .matches(
                Invocation::Expression {
                    name: "NoWitness",
                    expression: &no_witness,
                },
                context.with_next(&state),
            )
            .unwrap_err();
        assert_eq!(failure.error.kind, ErrorKind::WorkLimit);

        assert_guarded_bindings(&relation, context);
    }

    fn assert_guarded_bindings(
        relation: &diodor_eval::relation::Relation<'_>,
        context: Context<'_, '_, '_>,
    ) {
        use std::ops::ControlFlow;

        use diodor_eval::relation::{Event, Invocation};

        let guarded = parse_expression(
            r#"
        LET S == {i \in D: IF i = 2147483646 THEN PrintT(i)
                           ELSE PrintT("before assertion") /\ Assert(FALSE, "late member")}
        IN picked' \in S /\ UNCHANGED r
        "#,
        )
        .unwrap();
        let invocation = Invocation::Expression {
            name: "Guarded",
            expression: &guarded,
        };
        for stop in [true, false] {
            let mut events = Vec::new();
            let result = relation.next(invocation, context, |event| match event {
                Event::Effect(effect) => {
                    events.push(effect.to_string());
                    ControlFlow::Continue(())
                }
                Event::Candidate(_) => {
                    events.push("candidate".into());
                    if stop {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                }
            });
            if stop {
                assert_eq!(result.unwrap(), ControlFlow::Break(()));
                assert_eq!(events, ["2147483646", "candidate"]);
            } else {
                assert_eq!(
                    result.unwrap_err().error.kind,
                    ErrorKind::AssertionFailed(r#""late member""#.into())
                );
                assert_eq!(events, ["2147483646", "candidate", r#""before assertion""#]);
            }
        }
    }

    #[test]
    fn reused_lexical_scope_does_not_cache_across_pairs_or_enabled_probes() {
        let body = parse_expression(r"ENABLED (x' = v) /\ v = x /\ v = x").unwrap();
        let call = parse_expression(r#"Check(Print("actual", x))"#).unwrap();
        let diodor_syntax::ExprKind::Call { name, arguments } = &call.kind else {
            panic!("expected a call");
        };
        let parameters = [Parameter::Value("v")];
        let env = Environment::default()
            .with_standard(StandardModule::Tlc)
            .with_variables(["x"])
            .with_operator("Check", OperatorClosure::new(&parameters, &body));
        let empty = ValueFrame::new();
        let mut evaluator = Evaluator::new(Native::utf16());
        let term = evaluator
            .expand_call(
                name.text,
                arguments,
                call.span,
                Context::new(&env, &empty),
                &diodor_eval::LexicalScope::default(),
            )
            .unwrap()
            .unwrap();
        for x in [0, 1, 0] {
            let current = ValueFrame::from([("x".into(), Value::int(x))]);
            assert!(
                evaluator
                    .scoped_predicate(&term, Context::new(&env, &current))
                    .unwrap()
            );
            assert_eq!(evaluator.take_effects(), [format!(r#""actual"  {x}"#)]);
        }
    }

    #[test]
    fn cardinality_materializes_a_deferred_filter_for_later_membership() {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::Tlc)
            .with_standard(StandardModule::FiniteSets);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native);
        let expr = parse_expression(
            r"
        LET S == {<<a,b>> \in ((1..2) \X (3..4)) : Print(<<a,b>>,a=1)}
        IN <<<<1,3>> \in S, Cardinality(S), <<1,4>> \in S,
             CHOOSE <<a,b>> \in S : PrintT(<<b,a>>)>>
    ",
        )
        .unwrap();
        assert_eq!(
            native
                .format(&eval.evaluate(&expr, context).unwrap())
                .unwrap(),
            "<<TRUE, 2, TRUE, <<1, 3>>>>"
        );
        assert_eq!(
            eval.take_effects(),
            [
                "<<1, 3>>  TRUE",
                "<<1, 3>>  TRUE",
                "<<1, 4>>  TRUE",
                "<<2, 3>>  FALSE",
                "<<2, 4>>  FALSE",
                "<<3, 1>>",
            ]
        );
    }
}
