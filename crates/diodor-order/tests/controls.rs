//! Checks native startup and evaluator ordering against recorded TLC controls.

#[cfg(test)]
mod tests {
    use diodor_order::{FreshOrder, Release, RuntimeAllocation, java_hash};
    use serde_json::Value;

    const PRELUDE: &str = include_str!("fixtures/loader-prelude.json");

    fn compute(files: &Value, root: &str) -> FreshOrder {
        let cfg = diodor_config::parse(files["Control.cfg"].as_str().unwrap()).unwrap();
        let files = files.as_object().unwrap();
        FreshOrder::compute(Release::V1_7_4, &cfg, root, |name| {
            files.get(&format!("{name}.tla")).and_then(Value::as_str)
        })
        .unwrap()
    }

    #[test]
    fn fresh_fasttool_controls() {
        let fixtures: Value =
            serde_json::from_str(include_str!("fixtures/loader-order-controls.json")).unwrap();
        for arm in fixtures["arms"].as_array().unwrap() {
            let mut order = compute(&arm["inputs"], "LoaderFixture");
            // These controls have no evaluator-created startup strings.
            order.allocate(RuntimeAllocation::FirstAction);
            let expected = arm["interns"].as_array().unwrap();
            for (position, (actual, wanted)) in order.spellings().zip(expected).enumerate() {
                assert_eq!(
                    actual,
                    wanted[1].as_str().unwrap(),
                    "{} token {}",
                    arm["name"],
                    position + 1
                );
            }
            assert_eq!(order.spellings().len(), expected.len(), "{}", arm["name"]);
            let arm_name = arm["name"].as_str().unwrap();
            compare_context(&order, &arm["root_context"], arm_name);
            compare_slots(&order, &arm["variable_slots"], arm_name);
            for (model, expected) in order
                .model_values()
                .iter()
                .zip(arm["model_values"].as_array().unwrap())
            {
                assert_eq!(model.name, expected["name"].as_str().unwrap());
                assert_eq!(model.index, number(&expected["index"]));
                assert_eq!(i64::from(model.token), expected["token"].as_i64().unwrap());
            }
            for (actual, expected) in order
                .context_entries()
                .iter()
                .zip(arm["context_entries"].as_array().unwrap())
            {
                assert_eq!(actual.name, expected["name"].as_str().unwrap());
                assert_eq!(actual.bucket, number(&expected["bucket"]));
                assert_eq!(actual.chain, number(&expected["chain"]));
            }
        }
    }

    /// Every name that TLC v1.8.0 interns before its Java overrides, whose own
    /// order differs from run to run.
    #[test]
    fn model_checker_controls() {
        let fixtures: Value =
            serde_json::from_str(include_str!("fixtures/checker-order-controls.json")).unwrap();
        let strings = |value: &Value| {
            let items = value.as_array().unwrap().iter();
            items
                .map(|item| item.as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        for arm in fixtures["arms"].as_array().unwrap() {
            let name = &arm["name"];
            let release = if arm["trace_module"] == true {
                Release::V1_8_0
            } else {
                Release::V1_8_0WithoutTrace
            };
            let config = diodor_config::parse(arm["cfg"].as_str().unwrap()).unwrap();
            let files = &arm["files"];
            let resolve = |module: &str| files.get(module).and_then(Value::as_str);
            let order = FreshOrder::compute(release, &config, "Spec", resolve).unwrap();
            let expected: Vec<_> = arm["names"].as_str().unwrap().lines().collect();
            for (position, (actual, wanted)) in order.spellings().zip(&expected).enumerate() {
                assert_eq!(&actual, wanted, "{name} token {}", position + 1);
            }
            assert!(order.spellings().len() >= expected.len(), "{name}");
            assert_eq!(order.constants(), strings(&arm["constants"]), "{name}");
            let slots = order.state_slots().iter().map(|slot| slot.name.clone());
            assert_eq!(
                slots.collect::<Vec<_>>(),
                strings(&arm["variables"]),
                "{name}"
            );
        }
    }

    #[test]
    fn diamonds_preserve_the_two_dependency_orders() {
        let prelude: Value = serde_json::from_str(PRELUDE).unwrap();
        for (name, control) in prelude["controls"].as_object().unwrap() {
            let order = compute(&control["files"], "RootFixture");
            let strings = |key: &str| {
                control[key]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                order.parser_discovery(),
                strings("parser_discovery"),
                "{name}"
            );
            assert_eq!(order.semantic_order(), strings("module_vector"), "{name}");
            assert_eq!(
                order.context_entries().len(),
                number(&control["context_sizes_and_capacities"]["RootFixture"][0]),
                "{name}"
            );
            for (actual, wanted) in order
                .state_slots()
                .iter()
                .zip(control["root_slots"].as_array().unwrap())
            {
                assert_eq!(actual.name, wanted[0].as_str().unwrap(), "{name}");
                assert_eq!(actual.slot, number(&wanted[1]), "{name}");
                assert_eq!(
                    i64::from(actual.token),
                    wanted[2].as_i64().unwrap(),
                    "{name}"
                );
            }
            for row in control["root_after_global_copy_oldest_first"]
                .as_array()
                .unwrap()
            {
                assert_eq!(
                    order.token(row[0].as_str().unwrap()).map(i64::from),
                    Some(row[2].as_i64().unwrap()),
                    "{name} {}",
                    row[0]
                );
            }
        }
    }

    fn compare_slots(order: &FreshOrder, rows: &Value, arm: &str) {
        let expected = rows.as_array().unwrap();
        assert_eq!(
            order.state_slots().len(),
            expected.len(),
            "{arm} slot count"
        );
        for (position, (actual, wanted)) in order.state_slots().iter().zip(expected).enumerate() {
            assert_eq!(
                actual.name,
                wanted["name"].as_str().unwrap(),
                "{arm} slot {position} name"
            );
            assert_eq!(
                actual.slot,
                number(&wanted["slot"]),
                "{arm} slot {position} index"
            );
            assert_eq!(
                i64::from(actual.token),
                wanted["token"].as_i64().unwrap(),
                "{arm} slot {position} token"
            );
            assert_eq!(
                i64::from(actual.hash),
                wanted["hash"].as_i64().unwrap(),
                "{arm} slot {position} observed hash"
            );
            assert_eq!(
                actual.hash,
                java_hash(&actual.name),
                "{arm} slot {position} Java hash"
            );
        }
    }

    fn compare_context(order: &FreshOrder, wanted: &Value, arm: &str) {
        assert_eq!(
            order.context_capacity(),
            number(&wanted["capacity"]),
            "{arm} context capacity"
        );
        assert_eq!(
            order.context_threshold(),
            number(&wanted["threshold"]),
            "{arm} context threshold"
        );
        assert_eq!(
            order.context_entries().len(),
            number(&wanted["size"]),
            "{arm} context size"
        );
    }

    fn number(value: &Value) -> usize {
        usize::try_from(value.as_u64().unwrap()).unwrap()
    }

    #[test]
    fn computed_order_drives_bounded_choose() {
        use diodor_eval::{
            Bounded, Context, Environment, Evaluator, OperatorClosure, Parameter, ValueFrame,
        };
        use diodor_syntax::module::{Declaration, parse_module};
        use diodor_syntax::{Binder, ExprKind};
        use diodor_values::Value as TlaValue;

        let fixtures: Value =
            serde_json::from_str(include_str!("fixtures/loader-order-controls.json")).unwrap();
        for arm in fixtures["arms"].as_array().unwrap() {
            let order = compute(&arm["inputs"], "LoaderFixture");
            let module =
                parse_module(arm["inputs"]["LoaderFixture.tla"].as_str().unwrap()).unwrap();
            let expression = |name| {
                module
                    .declarations
                    .iter()
                    .find_map(|item| {
                        if let Declaration::Definition(definition) = item
                            && definition.name.text == name
                        {
                            Some(&definition.body)
                        } else {
                            None
                        }
                    })
                    .unwrap()
            };
            let reversed = arm["name"] == "reversed";
            let (first, second, text) = if reversed {
                ("modelB", "modelA", "alphaInput")
            } else {
                ("modelA", "modelB", "zetaInput")
            };
            let env = Environment::new(ValueFrame::from([
                ("First".into(), TlaValue::model(first)),
                ("Second".into(), TlaValue::model(second)),
            ]));
            let state = ValueFrame::new();
            let mut evaluator = Evaluator::new(order.native());
            let context = Context::new(&env, &state);
            let mut choose = |name| {
                let expr = expression(name);
                let ExprKind::Choose {
                    binder: Binder::Names(names),
                    domain: Some(domain),
                    predicate,
                } = &expr.kind
                else {
                    panic!("expected one bounded CHOOSE")
                };
                let parameters = [Parameter::Value(names[0].text)];
                let body = OperatorClosure::new(&parameters, predicate);
                evaluator
                    .bounded(Bounded::Choose, domain, &body, context, expr.span)
                    .unwrap()
            };
            assert_eq!(choose("StringChoice").as_str(), Some(text),);
            assert_eq!(choose("ModelChoice").model_name(), Some(first),);
        }
    }

    #[test]
    fn computed_slots_and_explicit_model_ids_drive_fp64() {
        use diodor_values::Value as TlaValue;

        let vectors: Value = serde_json::from_str(include_str!(
            "../../../baseline/native-fingerprint-vectors.json"
        ))
        .unwrap();
        let sources = &vectors["synthetic_module_and_cfg_utf8_by_sha256"];
        for trial in vectors["state_trials"].as_array().unwrap() {
            // The noise arm explicitly preallocates tokens in the launcher.
            if trial["launcher_tail"][3] != "0" {
                continue;
            }
            let files = &trial["input_names_and_sha256"];
            let cfg = diodor_config::parse(
                sources[files["Control.cfg"].as_str().unwrap()]
                    .as_str()
                    .unwrap(),
            )
            .unwrap();
            let root = sources[files["FpState.tla"].as_str().unwrap()]
                .as_str()
                .unwrap();
            let order = FreshOrder::compute(Release::V1_7_4, &cfg, "FpState", |name| {
                (name == "FpState").then_some(root)
            })
            .unwrap();
            let state_fp = order.state_fingerprint(17).unwrap();
            for row in trial["observations"]["states"]
                .as_object()
                .unwrap()
                .values()
            {
                let names = row["slots"].as_array().unwrap();
                for (slot, expected) in order.state_slots().iter().zip(names) {
                    assert_eq!(slot.name, expected["name"].as_str().unwrap());
                    assert_eq!(slot.slot, number(&expected["slot"]));
                }
                let model = TlaValue::model(row["owner"].as_str().unwrap());
                let flag = TlaValue::bool(row["flag"].as_bool().unwrap());
                let fixed = TlaValue::int(
                    i32::try_from(row["fixed"].as_i64().unwrap())
                        .expect("observed fixed value fits in a TLC integer"),
                );
                let colliding = names.iter().any(|slot| slot["name"] == "Aa");
                let (flag_name, fixed_name) = if colliding { ("Aa", "BB") } else { ("a", "m") };
                let bindings = [("z", &model), (flag_name, &flag), (fixed_name, &fixed)];
                assert_eq!(
                    format!("{:016x}", state_fp.fingerprint(&bindings).unwrap()),
                    row["full_fp"].as_str().unwrap(),
                    "{}",
                    trial["name"],
                );
                assert_eq!(
                    order.token(model.model_name().unwrap()).map(i64::from),
                    row["model_token"].as_i64(),
                );
            }
        }
    }

    #[test]
    fn source_shapes_work_without_an_order_fixture() {
        let source = r#"---- MODULE SmallProbe ----
VARIABLES Aa, BB, z
ASSUME Assumed == TRUE
THEOREM Proven == TRUE
AA == [baz |-> "z", foo |-> "a"]
Unused == {"body" : v \in {"domain"}}
Function[v \in {"fDomain"}] == "fBody"
Init == /\ Aa = (AA.foo)
        /\ BB = (AA.baz)
        /\ z = "<<raw>>"
Next == UNCHANGED <<Aa, BB, z>>
===="#;
        let cfg = diodor_config::parse("INIT Init\nNEXT Next").unwrap();
        let mut order = FreshOrder::compute(Release::V1_7_4, &cfg, "SmallProbe", |name| {
            (name == "SmallProbe").then_some(source)
        })
        .unwrap();

        // Independent FastTool trace, pinned TLC 1.7.4 and Temurin 25.0.5.1+2.
        assert_eq!(order.context_entries().len(), 82);
        assert_eq!(
            order
                .state_slots()
                .iter()
                .map(|slot| (&*slot.name, slot.token))
                .collect::<Vec<_>>(),
            [("Aa", 294), ("BB", 296), ("z", 297)]
        );
        assert_eq!(order.token("\"body\""), Some(313));
        assert_eq!(order.token("\"domain\""), Some(316));
        assert_eq!(order.token("domain"), Some(346));
        assert_eq!(order.token("body"), Some(347));
        assert_eq!(order.token("UnnamedAction"), None);
        assert_eq!(order.allocate(RuntimeAllocation::FirstAction), 351);
        for scoped in ["v", "baz", "foo"] {
            assert!(order.token(scoped).is_some());
            assert!(
                order
                    .context_entries()
                    .iter()
                    .all(|entry| entry.name != scoped)
            );
        }
    }

    #[test]
    fn typed_runtime_allocations_extend_the_startup_prefix() {
        use diodor_values::{Value as TlaValue, ValueError};
        use std::cmp::Ordering;

        let source = r#"---- MODULE DynamicProbe ----
EXTENDS TLC, Sequences
VARIABLE x
Early == Head("unique")
Late == Tail("unique")
Init == x = Early
Next == x' = Late
===="#;
        let cfg = diodor_config::parse("INIT Init\nNEXT Next").unwrap();
        let mut order = FreshOrder::compute(Release::V1_7_4, &cfg, "DynamicProbe", |name| {
            (name == "DynamicProbe").then_some(source)
        })
        .unwrap();
        let head = TlaValue::string("u");
        let tail = TlaValue::string("nique");
        // Both strings were created by native constant evaluation before Action
        // was initialized. A caller can supply the same sequence during execution.
        assert_eq!(
            order.native().compare(&head, &tail),
            Err(ValueError::MissingTextOrder)
        );
        assert_eq!(order.token("unique"), Some(413));
        assert_eq!(order.allocate(RuntimeAllocation::StringValue("u")), 424);
        assert_eq!(order.allocate(RuntimeAllocation::StringValue("nique")), 425);
        assert_eq!(order.allocate(RuntimeAllocation::FirstAction), 426);
        assert_eq!(order.allocate(RuntimeAllocation::StringValue("u")), 424);
        assert_eq!(order.native().compare(&head, &tail), Ok(Ordering::Less));
    }

    #[test]
    fn unsupported_source_returns_the_phase_and_span() {
        use diodor_order::Phase;

        let cfg = diodor_config::parse("INIT Init\nNEXT Next").unwrap();
        let unsupported = "---- MODULE Plain ----\nEXTENDS Missing\nVARIABLE x\n====";
        let error = FreshOrder::compute(Release::V1_7_4, &cfg, "Plain", |name| {
            (name == "Plain").then_some(unsupported)
        })
        .unwrap_err();
        assert_eq!(error.phase, Phase::Dependencies);
        assert_eq!(error.module, "Plain");
        assert_eq!(error.span.unwrap().start.column, 9);
        assert!(error.message.contains("Missing"));
    }

    #[test]
    fn context_bucket_masks_the_sign_bit_of_the_java_hash() {
        let cfg = diodor_config::parse("").unwrap();
        let source = "---- MODULE Probe ----\nVARIABLE HashProbe\n====";
        let order = FreshOrder::compute(Release::V1_7_4, &cfg, "Probe", |name| {
            (name == "Probe").then_some(source)
        })
        .unwrap();
        let entry = order
            .context_entries()
            .iter()
            .find(|entry| entry.name == "HashProbe")
            .unwrap();

        assert_eq!(order.state_slots()[0].hash, -1_995_264_222);
        assert_eq!(entry.bucket, 152_219_426 % order.context_capacity());
    }

    #[test]
    fn syntax_allocation_reports_the_decimal_before_a_semantic_conflict() {
        use diodor_order::Phase;

        let cfg = diodor_config::parse("").unwrap();
        let source = "---- MODULE Probe ----\nVARIABLE x\nx == .3\n====";
        let error = FreshOrder::compute(Release::V1_7_4, &cfg, "Probe", |name| {
            (name == "Probe").then_some(source)
        })
        .unwrap_err();
        let start = error.span.unwrap().start;
        assert_eq!(error.phase, Phase::Syntax);
        assert_eq!(error.module, "Probe");
        assert_eq!((start.line, start.column), (3, 6));
        assert_eq!(error.message, "a SANY decimal needs digits before the dot");
    }

    #[test]
    fn cfg_keeps_escapes_and_registers_models_in_argument_order() {
        use diodor_values::Value as TlaValue;
        use std::cmp::Ordering;

        let cfg = diodor_config::parse(
            r#"
CONSTANTS Colors = {"hello\n", "green", green, {blue, green}, "blue"}
Lookup(red, "x") = yellow
Unchanged <- Override
"#,
        )
        .unwrap();
        let source = r#"---- MODULE Untitled ----
CONSTANTS Colors, Lookup(_, _), Unchanged
Unused == <<"hello\n", "blue", "x">>
Override == 0
===="#;
        let order = FreshOrder::compute(Release::V1_7_4, &cfg, "Untitled", |name| {
            (name == "Untitled").then_some(source)
        })
        .unwrap();
        assert_eq!(
            order
                .model_values()
                .iter()
                .map(|model| (&*model.name, model.index, model.token))
                .collect::<Vec<_>>(),
            [
                ("green", 0, 2),
                ("blue", 1, 3),
                ("red", 2, 4),
                ("yellow", 3, 6)
            ],
        );
        assert_eq!(order.token(r"hello\n"), Some(1));
        assert_eq!(order.token("x"), Some(5));
        assert!(order.token(r#""hello\n""#) < order.token("\"hello\n\""));
        assert!(order.token("\"hello\n\"") < order.token("hello\n"));
        assert_eq!(
            order
                .native()
                .compare(&TlaValue::string(r"hello\n"), &TlaValue::string("hello\n")),
            Ok(Ordering::Less),
        );
        assert_eq!(
            order
                .native()
                .compare(&TlaValue::string("x"), &TlaValue::string("blue")),
            Ok(Ordering::Greater),
        );
    }
}
