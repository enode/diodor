//! Checks native symmetry and view reductions against measured fixtures.

#![cfg(test)]

use std::{collections::BTreeSet, ops::ControlFlow};

use diodor_eval::{
    Context, Evaluator, ValueFrame,
    relation::{Event, Invocation, Relation},
};
use diodor_model::{Model, Predicate, Program};
use diodor_syntax::module::parse_module;
use diodor_values::{Fingerprint, Native, Value, ValueKey};
use serde_json::Value as Json;

fn algebra() -> Json {
    serde_json::from_str(include_str!("../../../baseline/symmetry-algebra.json")).unwrap()
}

fn names(value: &Json) -> Vec<&str> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect()
}

fn decode(row: &Json) -> Value {
    let data = &row[1];
    match row[0].as_str().unwrap() {
        "model" => Value::model(data.as_str().unwrap()),
        "tuple" => Value::tuple(data.as_array().unwrap().iter().map(decode)).unwrap(),
        "set" => Value::set(data.as_array().unwrap().iter().map(decode)),
        "record" => Value::record(
            data.as_array()
                .unwrap()
                .iter()
                .map(|entry| (entry[0].as_str().unwrap(), decode(&entry[1]))),
        )
        .unwrap(),
        "function" => Value::function(
            data.as_array()
                .unwrap()
                .iter()
                .map(|entry| (decode(&entry[0]), decode(&entry[1]))),
        )
        .unwrap(),
        tag => panic!("unexpected receipt value {tag}"),
    }
}

fn state_keys(state: &ValueFrame, slots: &[&str]) -> Vec<ValueKey> {
    slots.iter().map(|slot| state[*slot].key()).collect()
}

fn receipt_keys(row: &Json) -> Vec<ValueKey> {
    row.as_array()
        .unwrap()
        .iter()
        .map(|value| decode(value).key())
        .collect()
}

fn invocation<'a, 'src>(
    predicate: &'a Predicate<'_, 'src>,
    name: &'src str,
) -> Invocation<'a, 'a, 'src> {
    let Predicate::Expression(term) = predicate else {
        panic!("expected source expression")
    };
    assert!(term.captures.is_empty());
    Invocation::Expression {
        name,
        expression: term.expression,
    }
}

fn initials(model: &Model<'_, '_, '_, '_>, native: Native<'_>) -> Vec<ValueFrame> {
    let [init] = model.behavior.initial.as_slice() else {
        panic!("expected one Init")
    };
    let mut initials = Vec::new();
    let empty = ValueFrame::new();
    let result = Relation::new(native)
        .init(
            invocation(init, "Init"),
            Context::new(model.environment(), &empty),
            |event| {
                if let Event::Candidate(candidate) = event {
                    assert!(candidate.complete);
                    initials.push(candidate.state.clone());
                }
                ControlFlow::<()>::Continue(())
            },
        )
        .unwrap();
    assert!(result.is_continue());
    initials
}

fn fixture_tokens(models: &[Json]) -> impl Iterator<Item = (&str, i32)> {
    // Field tokens need only preserve the native relative order here. Only
    // the model token IDs themselves enter the FP bytes.
    models
        .iter()
        .map(|m| {
            (
                m[0].as_str().unwrap(),
                i32::try_from(m[3].as_i64().unwrap()).expect("native token ID fits i32"),
            )
        })
        .chain(
            ["tag", "bag", "members", "table", "after", "pair"]
                .into_iter()
                .zip(1000..),
        )
}

#[test]
fn configured_nested_representatives_and_view_match_native_receipts() {
    for (case, row) in algebra()["synthetic"].as_object().unwrap() {
        let source = row["inputs"]["SymmetryControl.tla"].as_str().unwrap();
        let config = diodor_config::parse(row["inputs"]["Control.cfg"].as_str().unwrap()).unwrap();
        let modules = [parse_module(source).unwrap()];
        let program = Program::check("SymmetryControl", &modules).unwrap();
        let executable = program.lower().unwrap();
        let model = executable.bind(&config).unwrap();
        let models = row["models"].as_array().unwrap();
        let model_names: Vec<_> = models.iter().map(|m| m[0].as_str().unwrap()).collect();
        let fingerprints = Fingerprint::new(17, None, fixture_tokens(models)).unwrap();
        let native = fingerprints.native();
        let mut evaluator = Evaluator::new(native);
        let slots = names(&row["slot_order"]);
        let [input]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
        assert_eq!(
            state_keys(&input, &slots),
            receipt_keys(&row["input_state"]),
            "{case}"
        );
        let reduction = model.state_reduction(&mut evaluator, &slots).unwrap();
        let group = reduction.symmetry().unwrap();
        assert_eq!(
            group.order() as u64,
            row["group_size_including_identity"],
            "{case}"
        );
        let native_group: BTreeSet<_> = row["stored_group"]
            .as_array()
            .unwrap()
            .iter()
            .map(names)
            .chain([model_names.clone()])
            .collect();
        let actual_group: BTreeSet<Vec<_>> = group
            .permutations()
            .map(|p| model_names.iter().map(|&name| p.image_name(name)).collect())
            .collect();
        assert_eq!(actual_group, native_group, "{case}");
        let reduced = reduction.reduce(&input, &mut evaluator).unwrap();
        let orbit: BTreeSet<Vec<_>> = group
            .permutations()
            .map(|p| {
                slots
                    .iter()
                    .map(|&slot| p.apply(&input[slot], native).unwrap().key())
                    .collect()
            })
            .collect();
        assert_eq!(orbit.len() as u64, row["concrete_orbit_size"], "{case}");
        assert_eq!(
            state_keys(reduced.representative(), &slots),
            receipt_keys(&row["representative"]),
            "{case}"
        );
        assert_eq!(
            reduced.view().unwrap().key(),
            decode(&row["representative_view"]).key(),
            "{case}"
        );
        assert_ne!(
            reduced.view().unwrap().key(),
            decode(&row["input_view"]).key(),
            "{case}"
        );
        assert_eq!(
            format!("{:016x}", reduced.fingerprint(&fingerprints).unwrap()),
            row["fingerprints"][0],
            "{case}"
        );
        assert_eq!(
            format!(
                "{:016x}",
                fingerprints
                    .fingerprint_state(
                        &slots,
                        &reduced
                            .representative()
                            .iter()
                            .map(|(k, v)| (k.as_str(), v))
                            .collect::<Vec<_>>()
                    )
                    .unwrap()
            ),
            row["fingerprints"][2],
            "{case}"
        );
        assert_eq!(
            state_keys(&input, &slots),
            receipt_keys(&row["input_state"]),
            "{case}"
        );
    }
}

struct ConfiguredSafety<'a, 'model, 'ast, 'src> {
    model: &'a Model<'ast, 'src, 'model, 'model>,
    reduction: &'a diodor_model::StateReduction<'a, 'ast, 'src>,
    native: Native<'a>,
}

impl<'src> diodor_search::TransitionProvider for ConfiguredSafety<'_, '_, '_, 'src> {
    type State = ValueFrame;
    type Key = diodor_model::StateKey;
    type Action = diodor_eval::relation::Action<'src>;
    type Effect = String;
    type Error = String;
    type Property = String;

    fn init(
        &self,
        emit: &mut diodor_search::InitCallback<'_, Self>,
    ) -> Result<(), diodor_search::ProviderError<String>> {
        let [init] = self.model.behavior.initial.as_slice() else {
            return Err(diodor_search::ProviderError::Unsupported(
                "expected one Init".into(),
            ));
        };
        let empty = ValueFrame::new();
        let mut incomplete = false;
        let result = Relation::new(self.native).init(
            invocation(init, "Init"),
            Context::new(self.model.environment(), &empty),
            |event| {
                emit(match event {
                    Event::Candidate(candidate) if !candidate.complete => {
                        incomplete = true;
                        return ControlFlow::Break(());
                    }
                    Event::Candidate(candidate) => {
                        diodor_search::Generation::Candidate(candidate.state.clone())
                    }
                    Event::Effect(effect) => diodor_search::Generation::Effect(effect.to_string()),
                })
            },
        );
        if incomplete {
            return Err(diodor_search::ProviderError::Unsupported(
                "Init generated an incomplete candidate".into(),
            ));
        }
        match result {
            Ok(_) => Ok(()),
            Err(error) => Err(diodor_search::ProviderError::Evaluation(error.to_string())),
        }
    }

    fn next(
        &self,
        state: &ValueFrame,
        emit: &mut diodor_search::NextCallback<'_, Self>,
    ) -> Result<(), diodor_search::ProviderError<String>> {
        let empty = ValueFrame::new();
        let mut incomplete = false;
        let result = Relation::new(self.native).next(
            invocation(&self.model.behavior.next.action, "Next"),
            Context::new(self.model.environment(), state).with_next(&empty),
            |event| {
                emit(match event {
                    Event::Candidate(candidate) if !candidate.complete => {
                        incomplete = true;
                        return ControlFlow::Break(());
                    }
                    Event::Candidate(candidate) => {
                        diodor_search::Generation::Candidate(diodor_search::Transition {
                            action: candidate.action,
                            target: candidate.state.clone(),
                        })
                    }
                    Event::Effect(effect) => diodor_search::Generation::Effect(effect.to_string()),
                })
            },
        );
        if incomplete {
            return Err(diodor_search::ProviderError::Unsupported(
                "Next generated an incomplete candidate".into(),
            ));
        }
        match result {
            Ok(_) => Ok(()),
            Err(error) => Err(diodor_search::ProviderError::Evaluation(error.to_string())),
        }
    }

    fn visited_key(
        &self,
        state: &ValueFrame,
        emit: &mut dyn FnMut(String),
    ) -> Result<Self::Key, diodor_search::ProviderError<String>> {
        let mut evaluator = Evaluator::new(self.native);
        let reduced = self.reduction.reduce(state, &mut evaluator);
        evaluator.take_effects().into_iter().for_each(emit);
        reduced
            .map(|result| result.exact_key())
            .map_err(|error| diodor_search::ProviderError::Evaluation(error.to_string()))
    }

    fn invariant(
        &self,
        state: &ValueFrame,
        emit: &mut dyn FnMut(String),
    ) -> Result<Option<String>, diodor_search::ProviderError<String>> {
        let mut evaluator = Evaluator::new(self.native);
        for invariant in &self.model.invariants {
            let result = self.model.invoke(invariant, &mut evaluator, state, None);
            evaluator.take_effects().into_iter().for_each(&mut *emit);
            match result
                .map_err(|error| diodor_search::ProviderError::Evaluation(error.to_string()))?
                .as_bool()
            {
                Some(true) => {}
                Some(false) => return Ok(Some(invariant.configured_name.value.clone())),
                None => {
                    return Err(diodor_search::ProviderError::Unsupported(
                        "invariant must evaluate to Boolean".into(),
                    ));
                }
            }
        }
        Ok(None)
    }
}

#[derive(Default)]
struct Raw {
    initial: Vec<ValueFrame>,
    edges: Vec<(diodor_search::StateId, ValueFrame)>,
}

impl diodor_search::Observer<ConfiguredSafety<'_, '_, '_, '_>> for Raw {
    fn raw_initial(&mut self, state: &ValueFrame) {
        self.initial.push(state.clone());
    }

    fn raw_successor(
        &mut self,
        from: diodor_search::StateId,
        edge: &diodor_search::Transition<ValueFrame, diodor_eval::relation::Action<'_>>,
    ) {
        self.edges.push((from, edge.target.clone()));
    }
}

#[test]
fn four_arm_search_matches_native_counts_and_observes_concrete_states() {
    let fixture: Json =
        serde_json::from_str(include_str!("../../../baseline/view-symmetry-control.json")).unwrap();
    let modules = [parse_module(fixture["module"].as_str().unwrap()).unwrap()];
    let program = Program::check("ViewSymmetryControl", &modules).unwrap();
    let executable = program.lower().unwrap();
    let fp = Fingerprint::new(17, None, [("a", 1), ("b", 2)]).unwrap();
    let native = fp.native();
    let slots = ["hidden", "owner"];
    for arm in fixture["results"].as_array().unwrap() {
        let config = diodor_config::parse(arm["config"].as_str().unwrap()).unwrap();
        let model = executable.bind(&config).unwrap();
        let mut evaluator = Evaluator::new(native);
        let reduction = model.state_reduction(&mut evaluator, &slots).unwrap();
        let provider = ConfiguredSafety {
            model: &model,
            reduction: &reduction,
            native,
        };
        let mut raw = Raw::default();
        let report = diodor_search::search(
            &provider,
            diodor_search::Options {
                retain_edges: true,
                ..Default::default()
            },
            &mut raw,
        );
        assert!(
            matches!(report.outcome, diodor_search::Outcome::Success),
            "{:?}",
            report.outcome
        );
        let counters = report.counters.unwrap();
        assert_eq!(counters.distinct as u64, arm["distinct"]);
        assert_eq!(counters.generated as u64, arm["generated"]);
        assert_eq!(raw.initial.len(), 4);
        assert_eq!(raw.edges.len(), 4 * counters.distinct);
        let mut edge_sets = vec![BTreeSet::new(); counters.distinct];
        let mut fp_sets = vec![BTreeSet::new(); counters.distinct];
        for (from, concrete) in raw.edges {
            edge_sets[from.index()].insert(state_keys(&concrete, &slots));
            fp_sets[from.index()].insert(
                reduction
                    .reduce(&concrete, &mut evaluator)
                    .unwrap()
                    .fingerprint(&fp)
                    .unwrap(),
            );
        }
        assert!(edge_sets.iter().all(|children| children.len() == 4));
        assert!(
            fp_sets
                .iter()
                .all(|children| children.len() == counters.distinct)
        );
        assert!(
            report
                .graph
                .states
                .iter()
                .all(|node| node.predecessor.is_none())
        );
        // Edges with a reduced target still carry that actual generated target.
        let expected_concrete_variants = arm["arm"] != "neither";
        assert_eq!(
            report
                .graph
                .edges
                .unwrap()
                .iter()
                .any(|edge| state_keys(&edge.target, &slots)
                    != state_keys(&report.graph.states[edge.to.index()].state, &slots)),
            expected_concrete_variants
        );
    }
}

#[test]
fn exact_visited_keys_survive_native_fp_collision_with_or_without_view() {
    let source = r"---- MODULE Collision ----
VARIABLE x
CONSTANT A, B
Init == x \in {A, B}
Next == x' \in {A, B}
Project == <<x>>
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Collision", &modules).unwrap();
    let executable = program.lower().unwrap();
    let fingerprints = Fingerprint::new(17, None, [("A", 1), ("Ł", 2)]).unwrap();
    let native = fingerprints.native();
    for view in ["", "VIEW Project"] {
        let config = format!(r#"INIT Init NEXT Next CONSTANTS A = "A" B = "Ł" {view}"#);
        let config = diodor_config::parse(&config).unwrap();
        let model = executable.bind(&config).unwrap();
        let mut evaluator = Evaluator::new(native);
        let reduction = model.state_reduction(&mut evaluator, &["x"]).unwrap();
        let provider = ConfiguredSafety {
            model: &model,
            reduction: &reduction,
            native,
        };
        let report = diodor_search::search(&provider, diodor_search::Options::default(), &mut ());
        assert!(matches!(report.outcome, diodor_search::Outcome::Success));
        assert_eq!(report.counters.unwrap().distinct, 2);
        let [a, b] = report.graph.states.as_slice() else {
            panic!("expected two concrete states")
        };
        let a = reduction.reduce(&a.state, &mut evaluator).unwrap();
        let b = reduction.reduce(&b.state, &mut evaluator).unwrap();
        assert_eq!(
            a.fingerprint(&fingerprints).unwrap(),
            b.fingerprint(&fingerprints).unwrap()
        );
        assert_ne!(a.exact_key(), b.exact_key());
    }
}

#[test]
fn symmetry_chooses_slots_before_view_and_actions_compare_concrete_values() {
    let source = r"---- MODULE Concrete ----
EXTENDS TLC
VARIABLES z, a
CONSTANTS A, B
Init == /\ z = A /\ a = B
Next == /\ a' = z /\ z' = a
vars == <<z, a>>
Same == UNCHANGED vars
Changed == <<Next>>_vars
NotChanged == <<Same>>_vars
Sym == Permutations({A, B})
Projection == IF a = A THEN 99 ELSE 0
Live == <> (a = A)
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Concrete", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse(
        "INIT Init NEXT Next CONSTANTS A = a B = b SYMMETRY Sym VIEW Projection",
    )
    .unwrap();
    let model = executable.bind(&config).unwrap();
    let order = diodor_values::TextOrder::from_interned(["a", "b"]);
    let native = Native::interned(&order);
    let mut evaluator = Evaluator::new(native);
    assert!(matches!(
        model.state_reduction(&mut evaluator, &["a", "a"]),
        Err(diodor_model::ReductionError::SlotsDoNotMatchModel)
    ));
    let reduction = model.state_reduction(&mut evaluator, &["a", "z"]).unwrap();
    assert!(matches!(
        reduction.require_concrete_for_temporal(),
        Err(diodor_model::ReductionError::TemporalReduction)
    ));
    let [initial]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
    let reduced = reduction.reduce(&initial, &mut evaluator).unwrap();
    assert_eq!(reduced.representative()["a"].model_name(), Some("a"));
    assert_eq!(reduced.view().unwrap().as_int(), Some(99));
    assert_eq!(initial["a"].model_name(), Some("b"));
    let provider = ConfiguredSafety {
        model: &model,
        reduction: &reduction,
        native,
    };
    let mut raw = Raw::default();
    let report = diodor_search::search(
        &provider,
        diodor_search::Options {
            retain_edges: true,
            ..Default::default()
        },
        &mut raw,
    );
    assert!(matches!(report.outcome, diodor_search::Outcome::Success));
    assert_eq!(
        report.counters.unwrap(),
        diodor_search::Counters {
            distinct: 1,
            generated: 2,
            queued: 0
        }
    );
    let [(_, target)] = raw.edges.as_slice() else {
        panic!("expected one Next callback")
    };
    assert_eq!(target["a"].model_name(), Some("a"));
    assert_eq!(report.graph.states[0].state["a"].model_name(), Some("b"));
    let context = Context::new(model.environment(), &initial).with_next(target);
    for (operator, expected) in [("Same", false), ("Changed", true), ("NotChanged", false)] {
        let id = program.lookup("Concrete", operator).unwrap();
        let invocation = Invocation::Closure {
            name: operator,
            operator: model.operator(id).unwrap(),
            arguments: &[],
        };
        assert_eq!(
            Relation::new(native).matches(invocation, context).unwrap(),
            expected
        );
    }

    let config = diodor_config::parse(
        "INIT Init NEXT Next CONSTANTS A = a B = b SYMMETRY Sym PROPERTY Live",
    )
    .unwrap();
    let temporal_model = executable.bind(&config).unwrap();
    assert!(matches!(
        temporal_model.state_reduction(&mut evaluator, &["a", "z"]),
        Err(diodor_model::ReductionError::TemporalReduction)
    ));
}

#[test]
fn identity_only_config_reports_disabled_symmetry_and_keeps_the_native_fp() {
    let source = r"---- MODULE Identity ----
EXTENDS TLC
VARIABLE x
CONSTANT Family
Init == x = CHOOSE f \in Family : TRUE
Next == UNCHANGED x
Sym == Permutations(Family)
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Identity", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config =
        diodor_config::parse("INIT Init NEXT Next CONSTANT Family = {only} SYMMETRY Sym").unwrap();
    let model = executable.bind(&config).unwrap();
    let fingerprints = Fingerprint::new(17, None, [("only", 1)]).unwrap();
    let native = fingerprints.native();
    let mut evaluator = Evaluator::new(native);
    let reduction = model.state_reduction(&mut evaluator, &["x"]).unwrap();
    assert_eq!(reduction.symmetry().unwrap().order(), 1);
    assert!(reduction.symmetry_diagnostic().is_some());
    reduction.require_concrete_for_temporal().unwrap();
    let [state]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
    let reduced = reduction.reduce(&state, &mut evaluator).unwrap();
    assert_eq!(
        reduced.fingerprint(&fingerprints).unwrap(),
        fingerprints
            .fingerprint_state(&["x"], &[("x", &state["x"])])
            .unwrap()
    );
}

#[test]
fn view_sees_native_normalization_of_unchanged_values_inside_a_winning_image() {
    let source = r"---- MODULE Shared ----
EXTENDS TLC
VARIABLES z, a
CONSTANTS A, B, Alpha, Beta
Init == /\ z = [bag |-> {Beta, Alpha}, tag |-> A]
        /\ a = B
Next == UNCHANGED <<z, a>>
Sym == Permutations({A, B})
Projection == /\ Alpha \in z.bag
              /\ (CHOOSE element \in z.bag : TRUE) = Alpha
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Shared", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next CONSTANTS A = a B = b Alpha = A_alpha Beta = A_beta SYMMETRY Sym VIEW Projection").unwrap();
    let model = executable.bind(&config).unwrap();
    let native = Native::utf16();
    let mut evaluator = Evaluator::new(native);
    let reduction = model.state_reduction(&mut evaluator, &["a", "z"]).unwrap();
    let [state]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
    let reduced = reduction.reduce(&state, &mut evaluator).unwrap();
    assert_eq!(reduced.representative()["a"].model_name(), Some("a"));
    assert_eq!(reduced.view().unwrap().as_bool(), Some(true));
}

#[test]
fn view_sees_sets_normalized_by_the_comparison_that_selected_the_image() {
    let source = r"---- MODULE Compared ----
EXTENDS TLC
VARIABLE a
CONSTANTS Left, Right, Beta
Init == a = {Beta, Right}
Next == UNCHANGED a
Sym == Permutations({Left, Right})
Projection == Left \in a
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Compared", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next CONSTANTS Left = A_left Right = A_right Beta = A_beta SYMMETRY Sym VIEW Projection").unwrap();
    let model = executable.bind(&config).unwrap();
    let native = Native::utf16();
    let mut evaluator = Evaluator::new(native);
    let reduction = model.state_reduction(&mut evaluator, &["a"]).unwrap();
    let [state]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
    let reduced = reduction.reduce(&state, &mut evaluator).unwrap();
    assert_eq!(reduced.view().unwrap().as_bool(), Some(true));
}

#[test]
fn comparing_images_rejects_model_values_of_different_types() {
    let source = r"---- MODULE Mixed ----
EXTENDS TLC
VARIABLE a
CONSTANTS Left, Right, Beta
Init == a = {Beta, Right}
Next == UNCHANGED a
Sym == Permutations({Left, Right})
Projection == Left \in a
====";
    let modules = [parse_module(source).unwrap()];
    let program = Program::check("Mixed", &modules).unwrap();
    let executable = program.lower().unwrap();
    let config = diodor_config::parse("INIT Init NEXT Next CONSTANTS Left = A_left Right = A_right Beta = B_beta SYMMETRY Sym VIEW Projection").unwrap();
    let model = executable.bind(&config).unwrap();
    let native = Native::utf16();
    let mut evaluator = Evaluator::new(native);
    let reduction = model.state_reduction(&mut evaluator, &["a"]).unwrap();
    let [state]: [ValueFrame; 1] = initials(&model, native).try_into().unwrap();
    reduction.reduce(&state, &mut evaluator).unwrap_err();
}
