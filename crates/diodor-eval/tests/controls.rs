//! Replays evaluator controls against the frozen native observations.

#[cfg(test)]
mod support;

#[cfg(test)]
mod tests {
    use super::support;

    use diodor_eval::{
        Bounded, Context, Environment, ErrorKind, Evaluator, OperatorClosure, Parameter,
        StandardModule, SymbolicSet, ValueFrame,
    };
    use diodor_syntax::{
        module::{Declaration, parse_module},
        parse_expression,
    };
    use diodor_values::{
        ArithmeticError, ArithmeticOp, Comparison, Kind, LiteralError, ModelType, Native, Value,
        ValueError,
    };
    use serde_json::Value as Json;

    use support::{ast, body};

    fn design() -> Json {
        serde_json::from_str(include_str!("../../../baseline/design-controls.json")).unwrap()
    }

    fn finite() -> Json {
        serde_json::from_str(include_str!("../../../baseline/finite-value-controls.json")).unwrap()
    }

    #[test]
    fn design_number_receipts() {
        let design = design();
        let records = design["controls"]["numbers"]["observations"]["records"]
            .as_array()
            .unwrap();
        let environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::from([("x".into(), Value::int(0))]);
        let mut checked = 0;
        for record in records {
            let name = record["name"].as_str().unwrap();
            let expression = ast(record["model"].as_str().unwrap(), "Init");
            let mut eval = Evaluator::new(Native::utf16());
            let result = eval.evaluate(&expression, Context::new(&environment, &state));
            match (name, record["exit"].as_i64().unwrap()) {
                ("i32-max" | "negative-floor", 0) => {
                    assert_eq!(result.unwrap().as_bool(), Some(true));
                    assert_eq!(eval.effects(), [record["observed"][0].as_str().unwrap()]);
                }
                ("i32-add-overflow", 75) => {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(
                            error.kind,
                            ErrorKind::Arithmetic(ArithmeticError::Overflow {
                                op: ArithmeticOp::Add
                            })
                        ),
                        "{error:?}"
                    );
                }
                ("oversize-literal", 255) => {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(
                            error.kind,
                            ErrorKind::Literal(LiteralError::OutOfRange { radix: 10 })
                        ),
                        "{error:?}"
                    );
                }
                ("empty-choice", 75) => {
                    assert_eq!(result.unwrap_err().kind, ErrorKind::EmptyChoice);
                    assert_eq!(eval.effects(), Vec::<String>::new());
                }
                ("bool-int-eq", 75) => {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(
                            error.kind,
                            ErrorKind::Value(ValueError::Incompatible {
                                operation: Comparison::Equality,
                                left: Kind::Bool,
                                right: Kind::Int
                            })
                        ),
                        "{error:?}"
                    );
                }
                _ => panic!("unexpected numeric receipt {record}"),
            }
            checked += 1;
        }
        assert_eq!(checked, 6);
    }

    #[test]
    fn finite_value_receipts_without_module_loading() {
        let receipts = finite();
        let source = receipts["sources"]["FiniteValues.tla"]["text"]
            .as_str()
            .unwrap();
        let smallest = ast(source, "Smallest");
        let state = ValueFrame::new();
        for name in [
            "ModelAtoms",
            "Nested",
            "NegativeDiv",
            "MinBoundary",
            "TypedCross",
            "NegativeMod",
            "MinNegate",
        ] {
            let config = format!("{name}.cfg");
            let receipt = receipts["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|receipt| receipt["config"] == config)
                .unwrap();
            let constants = receipts["sources"][&config]["text"]
                .as_str()
                .unwrap()
                .lines()
                .filter_map(|line| line.trim().split_once(" = "))
                .map(|(name, value)| (name.into(), Value::model(value)))
                .collect();
            let environment = Environment::new(constants)
                .with_standard(StandardModule::Integers)
                .with_operator("Smallest", OperatorClosure::new(&[], &smallest));
            let expr = ast(source, name);
            let mut eval = Evaluator::new(Native::utf16());
            let result = eval.evaluate(&expr, Context::new(&environment, &state));
            if let Some(expected) = receipt["stdout_value"].as_str() {
                assert_eq!(receipt["status"], 0);
                assert_eq!(Native::utf16().format(&result.unwrap()).unwrap(), expected);
            } else {
                assert_eq!(receipt["classification"], "configuration-evaluation-error");
                assert_eq!(receipt["status"], 151);
                let error = result.unwrap_err();
                let expected = match name {
                    "TypedCross" => ErrorKind::Value(ValueError::ModelTypeMismatch {
                        left: ModelType::Typed('T'),
                        right: ModelType::Typed('S'),
                    }),
                    "NegativeMod" => {
                        ErrorKind::Arithmetic(ArithmeticError::NonPositiveModulus { modulus: -2 })
                    }
                    "MinNegate" => ErrorKind::Arithmetic(ArithmeticError::NegationOverflow),
                    _ => panic!("unexpected failure {name}"),
                };
                assert_eq!(error.kind, expected, "{name}");
            }
            assert_eq!(eval.effects(), Vec::<String>::new());
        }
    }

    #[test]
    fn design_lazy_probes_match_native_values_errors_and_effects() {
        let document = design();
        let fixtures = document["controls"]["evaluation"]["observations"]["results"]
            .as_array()
            .unwrap();
        let native = Native::utf16();
        let state = ValueFrame::from([("x".into(), Value::int(0))]);
        let mut count = 0;
        for fixture in fixtures {
            let name = fixture["case"].as_str().unwrap();
            if matches!(name, "value-equality" | "choose-lookup-model-values") {
                continue;
            }
            let source = fixture["module"].as_str().unwrap();
            let probe = ast(source, "Probe");
            let init = ast(source, "Init");
            let env = Environment::default()
                .with_standard(StandardModule::Integers)
                .with_standard(StandardModule::Tlc)
                .with_operator(
                    "Probe",
                    OperatorClosure::new(&[Parameter::Value("n")], &probe),
                );
            let context = Context::new(&env, &state);
            let mut eval = Evaluator::new(native);
            let effects: Vec<_> = fixture["printed_lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|line| line.as_str().unwrap())
                .collect();
            match (name, fixture["native_exit"].as_i64().unwrap()) {
                ("if-skips" | "implication-skips" | "and-skips" | "print-and-assert-pass", 0) => {
                    assert!(eval.predicate(&init, context).unwrap(), "{name}");
                    assert_eq!(eval.effects(), effects, "{name}");
                }
                ("if-takes-error" | "and-evaluates-left", 75) => {
                    let error = eval.predicate(&init, context).unwrap_err();
                    assert_eq!(
                        error.kind,
                        ErrorKind::Arithmetic(ArithmeticError::DivisionByZero)
                    );
                    assert_eq!(
                        body(source, "Probe")
                            .get(error.span.start.offset..error.span.end.offset)
                            .unwrap(),
                        r"\div"
                    );
                    assert_eq!(eval.effects(), effects, "{name}");
                }
                ("print-and-assert-fail", 75) => {
                    let error = eval.predicate(&init, context).unwrap_err();
                    assert_eq!(
                        error.kind,
                        ErrorKind::AssertionFailed("\"synthetic assertion\"".into())
                    );
                    // TLC's checker replays the failing expression for diagnostics.
                    // Repeated effects only occur when the caller requests a replay.
                    assert_eq!(eval.effects(), &effects[..1]);
                    assert_eq!(eval.predicate(&init, context).unwrap_err(), error);
                    assert_eq!(eval.effects(), effects);
                }
                _ => panic!("unexpected evaluator receipt {fixture}"),
            }
            count += 1;
        }
        assert_eq!(count, 7);
    }

    #[test]
    fn remaining_finite_receipts_match_frozen_values_and_errors() {
        let receipts = finite();
        for name in [
            "EmptyVals",
            "Lazy",
            "NonEnumerated",
            "RuntimeEnum",
            "RuntimeTyped",
            "RuntimeMod",
            "UnicodeValues",
            "EmptyRecord",
        ] {
            let config = format!("{name}.cfg");
            let receipt = receipts["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|receipt| receipt["config"] == config)
                .unwrap();
            let source_name = match name {
                "UnicodeValues" | "EmptyRecord" => name,
                _ if name.starts_with("Runtime") => "RuntimeValues",
                _ => "FiniteValues",
            };
            let source = receipts["sources"][format!("{source_name}.tla")]["text"]
                .as_str()
                .unwrap();
            let module = parse_module(source);
            if matches!(name, "UnicodeValues" | "EmptyRecord") {
                assert_eq!(receipt["status"], 150);
                assert!(module.is_err(), "{name}");
                continue;
            }
            let module = module.unwrap();
            let constants = match name {
                "RuntimeEnum" => {
                    ValueFrame::from([("CaseName".into(), Value::string("enumerate"))])
                }
                "RuntimeTyped" => ValueFrame::from([
                    ("CaseName".into(), Value::string("typed")),
                    ("T1".into(), Value::model("T_a")),
                    ("S1".into(), Value::model("S_a")),
                ]),
                "RuntimeMod" => ValueFrame::from([("CaseName".into(), Value::string("mod"))]),
                _ => ValueFrame::new(),
            };
            let mut env = Environment::new(constants)
                .with_standard(StandardModule::Integers)
                .with_standard(StandardModule::Tlc);
            let definition = if name.starts_with("Runtime") {
                "Eval"
            } else {
                name
            };
            let mut expression = None;
            for declaration in &module.declarations {
                if let Declaration::Definition(def) = declaration {
                    env = env.with_operator(def.name.text, OperatorClosure::new(&[], &def.body));
                    if def.name.text == definition {
                        expression = Some(&def.body);
                    }
                }
            }
            let state = ValueFrame::from([("x".into(), Value::int(0))]);
            let native = Native::utf16();
            let result =
                Evaluator::new(native).evaluate(expression.unwrap(), Context::new(&env, &state));
            if let Some(expected) = receipt["stdout_value"].as_str() {
                assert_eq!(receipt["status"], 0);
                assert_eq!(native.format(&result.unwrap()).unwrap(), expected, "{name}");
            } else {
                let (status, kind) = match name {
                    "NonEnumerated" => (151, ErrorKind::NonEnumerable(SymbolicSet::Int)),
                    "RuntimeEnum" => (75, ErrorKind::NonEnumerable(SymbolicSet::Int)),
                    "RuntimeTyped" => (
                        75,
                        ErrorKind::Value(ValueError::ModelTypeMismatch {
                            left: ModelType::Typed('T'),
                            right: ModelType::Typed('S'),
                        }),
                    ),
                    "RuntimeMod" => (
                        255,
                        ErrorKind::Arithmetic(ArithmeticError::NonPositiveModulus { modulus: -2 }),
                    ),
                    _ => panic!("{name}"),
                };
                assert_eq!(receipt["status"], status);
                assert_eq!(result.unwrap_err().kind, kind, "{name}");
            }
        }
    }

    #[test]
    fn frozen_compound_design_receipts_match_values_and_effects() {
        let design = design();
        let fixtures = design["controls"]["evaluation"]["observations"]["results"]
            .as_array()
            .unwrap();
        for case in ["value-equality", "choose-lookup-model-values"] {
            let fixture = fixtures
                .iter()
                .find(|fixture| fixture["case"] == case)
                .unwrap();
            let module = parse_module(fixture["module"].as_str().unwrap()).unwrap();
            let mut env = Environment::new(ValueFrame::from([
                ("A".into(), Value::model("a")),
                ("B".into(), Value::model("b")),
            ]))
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc);
            let mut init = None;
            for entry in &module.declarations {
                if let Declaration::Definition(def) = entry {
                    let parameters = if def.name.text == "Probe" {
                        &[Parameter::Value("n")][..]
                    } else {
                        &[]
                    };
                    env = env
                        .with_operator(def.name.text, OperatorClosure::new(parameters, &def.body));
                    if def.name.text == "Init" {
                        init = Some(&def.body);
                    }
                }
            }
            let state = ValueFrame::from([("x".into(), Value::int(0))]);
            let mut eval = Evaluator::new(Native::utf16());
            let result = eval.predicate(init.unwrap(), Context::new(&env, &state));
            if case == "value-equality" {
                assert_eq!(fixture["native_exit"], 75);
                assert_eq!(
                    result.unwrap_err().kind,
                    ErrorKind::Value(ValueError::Incompatible {
                        operation: Comparison::Equality,
                        left: Kind::Record,
                        right: Kind::Tuple,
                    })
                );
            } else {
                assert_eq!(fixture["native_exit"], 0);
                assert!(result.unwrap());
            }
            let effects: Vec<_> = fixture["printed_lines"]
                .as_array()
                .unwrap()
                .iter()
                .map(|line| line.as_str().unwrap())
                .collect();
            assert_eq!(eval.effects(), effects, "{case}");
        }
    }

    #[test]
    fn compiled_binding_errors_match_the_frozen_failure_classes() {
        let design = design();
        let records = design["controls"]["numbers"]["observations"]["records"]
            .as_array()
            .unwrap();
        let choice = records
            .iter()
            .find(|record| record["name"] == "empty-choice")
            .unwrap();
        assert_eq!(choice["exit"], 75);
        assert!(
            choice["observed"][1]
                .as_str()
                .unwrap()
                .contains("no element")
        );
        let finite = finite();
        let infinite = finite["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| record["config"] == "NonEnumerated.cfg")
            .unwrap();
        assert_eq!(infinite["status"], 151);
        assert!(
            infinite["diagnostic_lines"][0]
                .as_str()
                .unwrap()
                .contains("non-enumerable quantifier bound")
        );

        let env = Environment::default().with_standard(StandardModule::Integers);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let predicate = parse_expression("TRUE").unwrap();
        let parameters = [Parameter::Value("i")];
        let closure = OperatorClosure::new(&parameters, &predicate);
        let mut eval = Evaluator::new(Native::utf16());
        let empty = parse_expression("{}").unwrap();
        let nonenumerable = parse_expression("Int").unwrap();

        let error = eval
            .bounded(Bounded::Choose, &empty, &closure, context, empty.span)
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::EmptyChoice);
        let error = eval
            .bounded(
                Bounded::Exists,
                &nonenumerable,
                &closure,
                context,
                nonenumerable.span,
            )
            .unwrap_err();
        assert_eq!(error.kind, ErrorKind::NonEnumerable(SymbolicSet::Int));
    }
}
