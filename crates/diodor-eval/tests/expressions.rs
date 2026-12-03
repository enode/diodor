//! Checks scalar expressions, lexical bindings, and symbolic domains.

#[cfg(test)]
mod support;

#[cfg(test)]
mod tests {
    use super::support;

    use diodor_eval::{
        Argument, Bounded, Context, Environment, ErrorKind, Evaluator, OperatorClosure, Parameter,
        StandardModule, ValueFrame,
    };
    use diodor_syntax::{Expr, OperatorKind, parse_expression};
    use diodor_values::{ArithmeticError, Kind, Native, TextOrder, Value, ValueError};

    const SOURCE: &str = include_str!("fixtures/FreshExpressions.tla");
    const VALUES: &str = include_str!("fixtures/FreshValues.tla");

    fn definition(name: &str) -> Expr<'static> {
        support::ast(SOURCE, name)
    }

    fn state(x: i32) -> ValueFrame {
        ValueFrame::from([("x".into(), Value::int(x))])
    }

    #[test]
    fn concrete_init_and_next_and_later_read() {
        let shift = definition("Shift");
        let read = definition("Read");
        let via_formal = definition("ViaFormal");
        let init = definition("Init");
        let next = definition("Next");
        let constants = ValueFrame::from([("Offset".into(), Value::int(4))]);
        let environment = Environment::new(constants)
            .with_standard(StandardModule::Integers)
            .with_variables(["x"])
            .with_operator(
                "Shift",
                OperatorClosure::new(&[Parameter::Value("a")], &shift),
            )
            .with_operator("Read", OperatorClosure::new(&[], &read))
            .with_operator(
                "ViaFormal",
                OperatorClosure::new(&[Parameter::Value("a")], &via_formal),
            );
        let current = state(6);
        let accepted = state(10);
        let rejected = state(8);
        let empty = ValueFrame::new();
        let init_context = Context::new(&environment, &current);
        let mut eval = Evaluator::new(Native::utf16());

        assert!(eval.predicate(&init, init_context).unwrap());
        assert!(
            eval.predicate(&next, init_context.with_next(&accepted))
                .unwrap()
        );
        assert!(
            !eval
                .predicate(&next, init_context.with_next(&rejected))
                .unwrap()
        );
        assert!(
            !eval
                .predicate(&next, Context::new(&environment, &rejected))
                .unwrap()
        );
        assert_eq!(
            eval.predicate(&next, init_context).unwrap_err().kind,
            ErrorKind::MissingNextState
        );
        assert_eq!(
            eval.predicate(&next, init_context.with_next(&empty))
                .unwrap_err()
                .kind,
            ErrorKind::MissingStateValue {
                name: "x".into(),
                primed: true
            },
        );
        assert_eq!(
            eval.predicate(&init, Context::new(&environment, &empty))
                .unwrap_err()
                .kind,
            ErrorKind::MissingStateValue {
                name: "x".into(),
                primed: false
            },
        );
    }

    #[test]
    fn closures_use_definition_scope_and_can_be_passed_by_the_caller() {
        let shift = definition("Shift");
        let apply = definition("Apply");
        let closure_expr = definition("Closure");
        let shift = OperatorClosure::new(&[Parameter::Value("a")], &shift)
            .with_bindings([("Offset", Value::int(20).into())]);
        let captured = [
            Parameter::Operator {
                name: "F",
                arity: 1,
            },
            Parameter::Value("n"),
        ];
        let apply = OperatorClosure::new(&captured, &apply)
            .with_bindings([("Offset", Value::int(3).into())]);
        let constants = ValueFrame::from([("Offset".into(), Value::int(123))]);
        let env = Environment::new(constants)
            .with_standard(StandardModule::Integers)
            .with_operator("Shift", shift.clone())
            .with_operator("Apply", apply.clone())
            .with_operator("PrintT", shift.clone())
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut eval = Evaluator::new(Native::utf16());

        assert_eq!(
            eval.evaluate(&closure_expr, context).unwrap().as_int(),
            Some(26)
        );
        assert_eq!(
            eval.call(
                &apply,
                &[Argument::Operator(shift), Value::int(8).into()],
                context,
                closure_expr.span
            )
            .unwrap()
            .as_int(),
            Some(28),
        );
        let shadow = parse_expression("PrintT(9)").unwrap();
        assert_eq!(eval.evaluate(&shadow, context).unwrap().as_int(), Some(29));
        assert_eq!(eval.effects(), Vec::<String>::new());
        let bad = parse_expression("Apply(8, 9)").unwrap();
        let error = eval.evaluate(&bad, context).unwrap_err();
        assert_eq!(error.kind, ErrorKind::ExpectedOperator);
        assert_eq!(error.span.start.column, 7);

        let actual = parse_expression("Offset").unwrap();
        let lexical = parse_expression("Apply(Shift, Offset)").unwrap();
        let global_read = OperatorClosure::new(&[], &actual);
        let caller =
            OperatorClosure::new(&[], &lexical).with_bindings([("Offset", Value::int(11).into())]);
        assert_eq!(
            eval.call(&caller, &[], context, lexical.span)
                .unwrap()
                .as_int(),
            Some(31)
        );
        assert_eq!(
            eval.call(&global_read, &[], context, actual.span)
                .unwrap()
                .as_int(),
            Some(123)
        );
    }

    #[test]
    fn module_value_and_operator_bindings_keep_their_lookup_precedence() {
        let body = parse_expression("left = right").unwrap();
        let constant = parse_expression("Entry").unwrap();
        let alias = parse_expression("1 <= 2").unwrap();
        let shadow = parse_expression("LET Entry == x IN <<Entry, Entry'>>").unwrap();
        let parameters = [Parameter::Value("left"), Parameter::Value("right")];
        let environment = Environment::new(ValueFrame::from([("Entry".into(), Value::int(3))]))
            .with_operator("Entry", OperatorClosure::new(&parameters, &body))
            .with_operator("=<", OperatorClosure::new(&parameters, &body))
            .with_standard(StandardModule::Integers)
            .with_variables(["Entry", "x"]);
        let mut current = state(6);
        current.insert("Entry".into(), Value::int(9));
        let next = state(8);
        let context = Context::new(&environment, &current).with_next(&next);
        let mut eval = Evaluator::new(Native::utf16());

        assert_eq!(eval.evaluate(&constant, context).unwrap().as_int(), Some(3));
        assert_eq!(environment.operator("Entry").unwrap().arity(), 2);
        assert_eq!(environment.operator("<=").unwrap().arity(), 2);
        assert!(!eval.predicate(&alias, context).unwrap());
        let value = eval.evaluate(&shadow, context).unwrap();
        assert_eq!(eval.native().format(&value).unwrap(), "<<6, 8>>");
    }

    #[test]
    fn short_circuit_skips_errors_and_keeps_effect_order() {
        let bomb = definition("Bomb");
        let lazy = definition("Lazy");
        let junction = definition("Junction");
        let disjunction = parse_expression(
            r#"\/ PrintT("left")
\/ Bomb"#,
        )
        .unwrap();
        let ignored_body = parse_expression("IF FALSE THEN ignored ELSE 99").unwrap();
        let ignored_call = parse_expression("Ignore(Bomb)").unwrap();
        let environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc)
            .with_operator("Bomb", OperatorClosure::new(&[], &bomb))
            .with_operator(
                "Ignore",
                OperatorClosure::new(&[Parameter::Value("ignored")], &ignored_body),
            );
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native);
        let value = eval.evaluate(&lazy, context).unwrap();
        assert_eq!(
            native.format(&value).unwrap(),
            "<<41, TRUE, FALSE, TRUE, TRUE>>"
        );
        assert!(!eval.predicate(&junction, context).unwrap());
        assert!(eval.predicate(&disjunction, context).unwrap());
        assert_eq!(
            eval.evaluate(&ignored_call, context).unwrap().as_int(),
            Some(99)
        );
        assert_eq!(
            eval.take_effects(),
            ["\"test\"", "\"chosen\"  41", "\"first\"", "\"left\""]
        );

        let live = parse_expression(r#"PrintT("before") /\ Bomb"#).unwrap();
        let error = eval.evaluate(&live, context).unwrap_err();
        assert_eq!(
            error.kind,
            ErrorKind::Arithmetic(ArithmeticError::DivisionByZero)
        );
        assert_eq!(
            support::body(SOURCE, "Bomb")
                .get(error.span.start.offset..error.span.end.offset)
                .unwrap(),
            r"\div"
        );
        assert_eq!(eval.take_effects(), ["\"before\""]);
    }

    #[test]
    fn recursion_and_work_are_guarded() {
        let count = definition("Count");
        let forever = definition("Loop");
        let finite = parse_expression("Count(10)").unwrap();
        let state = ValueFrame::new();
        let environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_operator(
                "Count",
                OperatorClosure::new(&[Parameter::Value("n")], &count),
            )
            .with_operator("Loop", OperatorClosure::new(&[], &forever));
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(Native::utf16());
        assert_eq!(eval.evaluate(&finite, context).unwrap().as_int(), Some(10));
        assert_eq!(
            eval.evaluate(&forever, context).unwrap_err().kind,
            ErrorKind::DepthLimit
        );
        let huge = parse_expression("SUBSET (1..30)").unwrap();
        assert_eq!(
            eval.evaluate(&huge, context).unwrap_err().kind,
            ErrorKind::WorkLimit
        );
        assert_eq!(eval.evaluate(&finite, context).unwrap().as_int(), Some(10));
    }

    #[test]
    fn indexing_records_functions_and_tuples_uses_native_operations() {
        let select = support::ast(VALUES, "Select");
        let record = Value::record([("field", Value::int(19))]).unwrap();
        let key = Value::tuple([Value::int(9), Value::string("k")]).unwrap();
        let function = Value::function([(key, record)]).unwrap();
        let env = Environment::new(ValueFrame::from([("map".into(), function)]))
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut eval = Evaluator::new(Native::utf16());
        assert_eq!(eval.evaluate(&select, context).unwrap().as_int(), Some(7));
        let field = parse_expression(r#"map[9, "k"].field"#).unwrap();
        assert_eq!(eval.evaluate(&field, context).unwrap().as_int(), Some(19));
        let missing = parse_expression(r#"map[7, "k"].field"#).unwrap();
        let error = eval.evaluate(&missing, context).unwrap_err();
        assert_eq!(
            error.kind,
            ErrorKind::Value(ValueError::OutsideDomain {
                target: Kind::Function
            })
        );
        let bad = parse_expression("<<1>>.field").unwrap();
        let error = eval.evaluate(&bad, context).unwrap_err();
        assert!(matches!(
            error.kind,
            ErrorKind::Value(ValueError::WrongIndexKind { .. })
        ));
        assert_eq!(error.span.start.column, 7);
    }

    #[test]
    fn set_and_sequence_operations_work_on_fresh_data() {
        let state = ValueFrame::new();
        let env = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::FiniteSets)
            .with_standard(StandardModule::Sequences);
        let context = Context::new(&env, &state);
        let native = Native::utf16();
        let mut eval = Evaluator::new(native);

        for (name, expected) in [
            ("Sets", "<<4, {1, 2, 4}, {2}, {4}, TRUE>>"),
            ("SequenceProbe", r#"<<2, "a", <<8>>, <<1, 4>>, <<3, 5>>>>"#),
        ] {
            let expression = support::ast(VALUES, name);
            assert_eq!(
                native
                    .format(&eval.evaluate(&expression, context).unwrap())
                    .unwrap(),
                expected
            );
        }
        for input in [
            r#"(-3 \in Int) /\ (0 \in Nat) /\ (-3 \notin Nat) /\ ("ok" \in STRING)"#,
            r"(Cardinality(BOOLEAN) = 2) /\ (~IsFiniteSet(Int))",
            r"1 \in {1, TRUE}",
            r"({1, 2} \cup {4, 2}) = {4, 2, 1}",
            r"(<<2>> \o <<9>>) = <<2, 9>>",
        ] {
            assert!(
                eval.predicate(&parse_expression(input).unwrap(), context)
                    .unwrap(),
                "{input}"
            );
        }
        let mixed = parse_expression(r"1 \in {TRUE, 1}").unwrap();
        assert!(matches!(
            eval.evaluate(&mixed, context).unwrap_err().kind,
            ErrorKind::Value(ValueError::Incompatible { .. })
        ));
        let infinite = parse_expression("Cardinality(Int)").unwrap();
        assert!(matches!(
            eval.evaluate(&infinite, context).unwrap_err().kind,
            ErrorKind::NonEnumerable(_)
        ));
    }

    #[cfg(test)]
    mod integer_domains {
        use super::{
            ArithmeticError, Context, Environment, ErrorKind, Evaluator, Kind, Native,
            StandardModule, ValueError, ValueFrame, parse_expression,
        };
        use diodor_eval::SymbolicSet;

        #[test]
        fn membership_and_finite_subsets_of_integer_domains_with_exclusions() {
            let state = ValueFrame::new();
            let env = Environment::default().with_standard(StandardModule::Integers);
            let context = Context::new(&env, &state);
            let mut eval = Evaluator::new(Native::utf16());
            for (input, expected) in [
                (r"2 \in ((1..3) \ {1, 3})", true),
                (r"1 \in ((1..3) \ {1, 3})", false),
                (r"1 \in (Nat \ {0})", true),
                (r"0 \in (Nat \ {0})", false),
                (r"-1 \in (Nat \ {0})", false),
                (r"-2 \in (Int \ {-1, 0})", true),
                (r"-1 \notin (Int \ {-1, 0})", true),
                (r"{1, 3} \subseteq (Nat \ {0, 2})", true),
                (r"{1, 2} \subseteq (Nat \ {0, 2})", false),
                (r"{-1, 1} \subseteq (Nat \ {0})", false),
                (r"{} \subseteq (Nat \ {0})", true),
                (r"(1..3) \subseteq (Nat \ (4..6))", true),
                (r"(1..3) \subseteq (Int \ (3..6))", false),
                (r"3 \in ((Nat \ ({0} \cup {1})) \ {2})", true),
                (r"1 \in ((Nat \ ({0} \cup {1})) \ {2})", false),
                (r"{0, 1, 2} \ (Nat \ {0}) = {0}", true),
                (r"-1 \in (Nat \ {TRUE, 1})", false),
                (r"1 \in ((Nat \ {1}) \ {TRUE})", false),
            ] {
                let expression = parse_expression(input).expect("membership or subset expression");
                assert_eq!(
                    eval.evaluate(&expression, context)
                        .map(|value| value.as_bool()),
                    Ok(Some(expected)),
                    "{input}"
                );
            }
        }

        #[test]
        fn integer_domain_exclusions_preserve_effects_and_errors() {
            let state = ValueFrame::new();
            let env = Environment::default()
                .with_standard(StandardModule::Integers)
                .with_standard(StandardModule::FiniteSets)
                .with_standard(StandardModule::Tlc);
            let context = Context::new(&env, &state);
            let mut eval = Evaluator::new(Native::utf16());
            let input = parse_expression(
        r#"Print("item", -1) \in ((IF PrintT("base") THEN Nat ELSE Int) \ {Print("exclusion", 0)})"#,
    )
    .expect("effectful membership expression");
            assert_eq!(eval.predicate(&input, context), Ok(false));
            assert_eq!(
                eval.take_effects(),
                ["\"item\"  -1", "\"base\"", "\"exclusion\"  0"]
            );
            let finite_check =
                parse_expression(r"IsFiniteSet(Nat \ {0})").expect("finiteness check");
            assert_eq!(eval.predicate(&finite_check, context), Ok(false));

            for (input, expected) in [
                (
                    r"TRUE \in (Nat \ {0})",
                    ErrorKind::SymbolicMembership {
                        set: SymbolicSet::Nat,
                        actual: Kind::Bool,
                    },
                ),
                (
                    r"(Nat \ {0}) \subseteq {1, 2}",
                    ErrorKind::NonEnumerable(SymbolicSet::Nat),
                ),
                (
                    r"Cardinality(Nat \ {0})",
                    ErrorKind::NonEnumerable(SymbolicSet::Nat),
                ),
                (
                    r"\E n \in (Nat \ {0}): n = 1",
                    ErrorKind::NonEnumerable(SymbolicSet::Nat),
                ),
                (
                    r"0 \in (Nat \ {1 \div 0})",
                    ErrorKind::Arithmetic(ArithmeticError::DivisionByZero),
                ),
                (
                    r"~([n \in (Nat \ {0}) |-> n] \in [{n \in Nat: n > 0} -> Nat])",
                    ErrorKind::Unsupported("equality of symbolic domains"),
                ),
            ] {
                let expression =
                    parse_expression(input).expect("expression with an evaluation error");
                assert_eq!(
                    eval.evaluate(&expression, context).expect_err(input).kind,
                    expected,
                    "{input}"
                );
            }
            let incomparable =
                parse_expression(r"1 \in (Nat \ {TRUE, 1})").expect("membership expression");
            assert!(matches!(
                eval.evaluate(&incomparable, context)
                    .expect_err("Boolean exclusion is incomparable with an integer")
                    .kind,
                ErrorKind::Value(ValueError::Incompatible { .. })
            ));
        }
    }

    #[test]
    fn unsupported_syntax_and_native_text_order_are_explicit() {
        let state = ValueFrame::new();
        let env = Environment::default().with_standard(StandardModule::Tlc);
        let context = Context::new(&env, &state);
        let order = TextOrder::from_interned(["z", "a"]);
        let mut eval = Evaluator::new(Native::interned(&order));
        let expression = parse_expression(r#"PrintT({"a", "z"})"#).unwrap();
        assert!(eval.predicate(&expression, context).unwrap());
        assert_eq!(eval.take_effects(), [r#"{"z", "a"}"#]);
        let missing_rank = parse_expression(r#"PrintT({"a", "missing"})"#).unwrap();
        assert_eq!(
            eval.evaluate(&missing_rank, context).unwrap_err().kind,
            ErrorKind::Value(ValueError::MissingTextOrder)
        );
        assert_eq!(eval.effects(), Vec::<String>::new());

        let divide = parse_expression("1 / 2").unwrap();
        assert_eq!(
            eval.evaluate(&divide, context).unwrap_err().kind,
            ErrorKind::UnsupportedOperator(OperatorKind::Divide)
        );
        let decimal = parse_expression("1.25").unwrap();
        assert_eq!(
            eval.evaluate(&decimal, context).unwrap_err().kind,
            ErrorKind::Unsupported("decimal literal")
        );
        let unknown = parse_expression("Unknown").unwrap();
        assert_eq!(
            eval.evaluate(&unknown, context).unwrap_err().kind,
            ErrorKind::UnknownName("Unknown".into())
        );

        let enabled = parse_expression("ENABLED A").unwrap();
        assert_eq!(
            eval.evaluate(&enabled, context).unwrap_err().kind,
            ErrorKind::UnknownName("A".into())
        );
        for source in [r"\E i : TRUE", r"CHOOSE i : TRUE", "[]TRUE", "WF_x(A)"] {
            let expression = parse_expression(source).unwrap();
            assert!(
                matches!(
                    eval.evaluate(&expression, context).unwrap_err().kind,
                    ErrorKind::Unsupported(_) | ErrorKind::UnsupportedOperator(_)
                ),
                "{source}"
            );
        }
    }

    #[test]
    fn compiled_bindings_use_native_order_and_short_circuit() {
        let state = ValueFrame::new();
        let bomb = definition("Bomb");
        let env = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc)
            .with_operator("Bomb", OperatorClosure::new(&[], &bomb));
        let context = Context::new(&env, &state);
        let domain = parse_expression("{3, 2, 1, 2}").unwrap();
        let body = parse_expression(r"IF i = 3 THEN Bomb ELSE PrintT(i) /\ (i > 1)").unwrap();
        let map_body = parse_expression("i * 2").unwrap();
        let params = [Parameter::Value("i")];
        let predicate = OperatorClosure::new(&params, &body);
        let mapper = OperatorClosure::new(&params, &map_body);
        let order = TextOrder::from_interned(["z", "a"]);
        let native = Native::interned(&order);
        let mut eval = Evaluator::new(native);
        for (operation, expected, effects) in [
            (Bounded::Choose, "2", &["1", "2"][..]),
            (Bounded::Exists, "TRUE", &["1", "2"][..]),
            (Bounded::ForAll, "FALSE", &["1"][..]),
        ] {
            let result = eval
                .bounded(operation, &domain, &predicate, context, domain.span)
                .unwrap();
            assert_eq!(native.format(&result).unwrap(), expected);
            assert_eq!(eval.take_effects(), effects);
        }
        let string_domain = parse_expression(r#"{"a", "z"}"#).unwrap();
        let always = parse_expression("TRUE").unwrap();
        let always = OperatorClosure::new(&params, &always);
        let result = eval
            .bounded(
                Bounded::Choose,
                &string_domain,
                &always,
                context,
                string_domain.span,
            )
            .unwrap();
        assert_eq!(result.as_str(), Some("z"));

        let result = eval
            .bounded(Bounded::Map, &domain, &mapper, context, domain.span)
            .unwrap();
        assert_eq!(native.format(&result).unwrap(), "{2, 4, 6}");
        let range = parse_expression("3..5").unwrap();
        let result = eval
            .bounded(Bounded::Function, &range, &mapper, context, range.span)
            .unwrap();
        assert_eq!(
            native.domain(&result).unwrap().interval_bounds(),
            Some((3, 5))
        );
        assert_eq!(
            native.apply(&result, &Value::int(5)).unwrap().as_int(),
            Some(10)
        );
    }
}
