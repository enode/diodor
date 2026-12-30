use std::ops::ControlFlow;

use diodor_search::{Generation, Transition};
use diodor_syntax::Position;
use diodor_syntax::module::parse_module;

use super::*;

const ACTION_PROP_SPEC: &str = r#"
---- MODULE ActionPropFastPath ----
EXTENDS Naturals, TLC
VARIABLE x, y
vars == <<x, y>>
Init == x = 0 /\ y = 0
Next == (x' = x /\ y' = y) \/ (x' = 1 /\ y' = y)
PureFalse == [][FALSE]_vars
DivZeroAction == [][1 \div 0 = 0]_vars
PrintAction == [][PrintT("seen") /\ FALSE]_vars
====
"#;

fn dummy_action() -> Action {
    Action {
        name: Arc::from("Next"),
        module: Arc::from("ActionPropFastPath"),
        span: Span {
            start: Position {
                offset: 0,
                line: 1,
                column: 1,
            },
            end: Position {
                offset: 0,
                line: 1,
                column: 1,
            },
        },
        ordinal: 0,
    }
}

fn first_init_state(provider: &ConfiguredProvider<'_, '_, '_, '_, '_>) -> Option<State> {
    let mut init = None;
    provider
        .init(&mut |event| {
            if let Generation::Candidate(state) = event {
                init = Some(state);
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .ok()?;
    init
}

#[test]
fn action_property_short_circuits_pure_stutter_and_detects_violation() {
    let Ok(module) = parse_module(ACTION_PROP_SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("ActionPropFastPath", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    let Ok(cfg) = diodor_config::parse("INIT Init NEXT Next PROPERTY PureFalse") else {
        return;
    };
    let Ok(model) = executable.bind(&cfg) else {
        return;
    };
    let provider = ConfiguredProvider::new(&model, Native::utf16());
    assert!(provider.all_action_properties_pure_stutter());
    let Some(s0) = first_init_state(&provider) else {
        return;
    };
    let s1 = s0.clone_with_updates(&[(0, diodor_values::Value::int(1))]);
    let mut effects = Vec::new();
    let stutter = Transition {
        target: s0.clone(),
        action: dummy_action(),
    };
    assert!(matches!(
        provider.action_property(&s0, &stutter, &mut |e| effects.push(e)),
        Ok(None)
    ));
    let step = Transition {
        target: s1,
        action: dummy_action(),
    };
    assert!(matches!(
        provider.action_property(&s0, &step, &mut |e| effects.push(e)),
        Ok(Some(name)) if name == "PureFalse"
    ));
    assert_eq!(effects.len(), 0);
}

#[test]
fn action_property_preserves_impure_errors_and_effects_on_stutter() {
    let Ok(module) = parse_module(ACTION_PROP_SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("ActionPropFastPath", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    let Ok(cfg_div) = diodor_config::parse("INIT Init NEXT Next PROPERTY DivZeroAction") else {
        return;
    };
    let Ok(model_div) = executable.bind(&cfg_div) else {
        return;
    };
    let provider_div = ConfiguredProvider::new(&model_div, Native::utf16());
    assert!(!provider_div.all_action_properties_pure_stutter());
    let Some(s0) = first_init_state(&provider_div) else {
        return;
    };
    let stutter = Transition {
        target: s0.clone(),
        action: dummy_action(),
    };
    let mut effects = Vec::new();
    assert!(matches!(
        provider_div.action_property(&s0, &stutter, &mut |e| effects.push(e)),
        Err(ProviderError::Evaluation(_))
    ));

    let Ok(cfg_print) = diodor_config::parse("INIT Init NEXT Next PROPERTY PrintAction") else {
        return;
    };
    let Ok(model_print) = executable.bind(&cfg_print) else {
        return;
    };
    let provider_print = ConfiguredProvider::new(&model_print, Native::utf16());
    assert!(!provider_print.all_action_properties_pure_stutter());
    let Some(s0) = first_init_state(&provider_print) else {
        return;
    };
    let stutter = Transition {
        target: s0.clone(),
        action: dummy_action(),
    };
    effects.clear();
    assert!(matches!(
        provider_print.action_property(&s0, &stutter, &mut |e| effects.push(e)),
        Ok(None)
    ));
    assert_eq!(effects.len(), 1);
}

#[test]
fn action_property_compiles_fast_slot_eq_const_check() {
    const SPEC: &str = "\
---- MODULE FastBoxAction ----
VARIABLES decision
Init == decision = \"none\"
Next == decision' = \"v1\"
Consistency == [][decision = \"none\"]_<<decision>>
====";
    let Ok(module) = parse_module(SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("FastBoxAction", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    let Ok(cfg) = diodor_config::parse("INIT Init NEXT Next PROPERTY Consistency") else {
        return;
    };
    let Ok(model) = executable.bind(&cfg) else {
        return;
    };
    let provider = ConfiguredProvider::new(&model, Native::utf16());
    assert!(provider.action_properties[0].fast_action.is_some());
    assert!(provider.action_property_subscript_mask.is_some());
    let Some(s_none) = first_init_state(&provider) else {
        return;
    };
    let s_v1 = s_none.clone_with_updates(&[(0, diodor_values::Value::string("v1"))]);
    let s_v2 = s_none.clone_with_updates(&[(0, diodor_values::Value::string("v2"))]);
    let mut effects = Vec::new();
    let t_ok = Transition {
        target: s_v1.clone(),
        action: dummy_action(),
    };
    assert!(matches!(
        provider.action_property(&s_none, &t_ok, &mut |e| effects.push(e)),
        Ok(None)
    ));
    let t_stutter = Transition {
        target: s_v1.clone(),
        action: dummy_action(),
    };
    assert!(matches!(
        provider.action_property(&s_v1, &t_stutter, &mut |e| effects.push(e)),
        Ok(None)
    ));
    let t_bad = Transition {
        target: s_v2,
        action: dummy_action(),
    };
    assert!(matches!(
        provider.action_property(&s_v1, &t_bad, &mut |e| effects.push(e)),
        Ok(Some(name)) if name == "Consistency"
    ));
    assert_eq!(effects.len(), 0);
}

#[test]
fn action_property_per_parent_cache_skips_dup_and_preserves_violations_and_effects() {
    let Ok(module) = parse_module(ACTION_PROP_SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("ActionPropFastPath", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    // 1. Effectful action property must NOT be cached: duplicate edge must still emit effect.
    let Ok(cfg_print) = diodor_config::parse("INIT Init NEXT Next PROPERTY PrintAction") else {
        return;
    };
    let Ok(model_print) = executable.bind(&cfg_print) else {
        return;
    };
    let provider_print = ConfiguredProvider::new(&model_print, Native::utf16());
    let Some(s0) = first_init_state(&provider_print) else {
        return;
    };
    let step1 = Transition {
        target: s0.clone_with_updates(&[(0, diodor_values::Value::int(0))]),
        action: dummy_action(),
    };
    let step2 = Transition {
        target: s0.clone_with_updates(&[(0, diodor_values::Value::int(0))]),
        action: dummy_action(),
    };
    let mut effects = Vec::new();
    assert!(matches!(
        provider_print.action_property(&s0, &step1, &mut |e| effects.push(e)),
        Ok(None)
    ));
    assert!(matches!(
        provider_print.action_property(&s0, &step2, &mut |e| effects.push(e)),
        Ok(None)
    ));
    assert_eq!(effects.len(), 2);

    // 2. Violation must NEVER be cached as Ok(None): repeated edge must report violation again.
    let Ok(cfg_false) = diodor_config::parse("INIT Init NEXT Next PROPERTY PureFalse") else {
        return;
    };
    let Ok(model_false) = executable.bind(&cfg_false) else {
        return;
    };
    let provider_false = ConfiguredProvider::new(&model_false, Native::utf16());
    let Some(f0) = first_init_state(&provider_false) else {
        return;
    };
    let f1 = Transition {
        target: f0.clone_with_updates(&[(0, diodor_values::Value::int(1))]),
        action: dummy_action(),
    };
    let f2 = Transition {
        target: f0.clone_with_updates(&[(0, diodor_values::Value::int(1))]),
        action: dummy_action(),
    };
    assert!(matches!(
        provider_false.action_property(&f0, &f1, &mut |_| {}),
        Ok(Some(name)) if name == "PureFalse"
    ));
    assert!(matches!(
        provider_false.action_property(&f0, &f2, &mut |_| {}),
        Ok(Some(name)) if name == "PureFalse"
    ));
}

const GUARDED_GROW_SPEC: &str = "\
---- MODULE GuardedGrowInv ----
VARIABLES guard, s
Init == guard = FALSE /\\ s = {99}
Next == guard' = TRUE /\\ s' = s \\cup {1}
Inv == guard => s \\subseteq {1, 2}
====
";

#[test]
fn guarded_grow_only_consequent_catches_preexisting_violation_when_guard_becomes_true() {
    let Ok(module) = parse_module(GUARDED_GROW_SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("GuardedGrowInv", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    let Ok(cfg) = diodor_config::parse("INIT Init NEXT Next INVARIANT Inv") else {
        return;
    };
    let Ok(model) = executable.bind(&cfg) else {
        return;
    };
    let provider = ConfiguredProvider::new(&model, Native::utf16());
    let Some(parent) = first_init_state(&provider) else {
        return;
    };
    assert!(matches!(provider.invariant(&parent, &mut |_| {}), Ok(None)));
    let parent_s = parent
        .compact_slots()
        .and_then(|slots| slots.get(1))
        .and_then(Option::as_ref)
        .cloned()
        .unwrap_or_else(|| diodor_values::Value::set([diodor_values::Value::int(99)]));
    let child_s = parent_s
        .set_insert(diodor_values::Value::int(1))
        .unwrap_or(parent_s);
    let child = parent.clone_with_updates(&[(0, diodor_values::Value::bool(true)), (1, child_s)]);
    assert!(matches!(
        provider.invariant_from_parent(&parent, &child, &mut |_| {}),
        Ok(Some(name)) if name == "Inv"
    ));
}

const ANTECEDENT_PREFILTER_SPEC: &str = "\
---- MODULE AntecedentPrefilterTest ----
EXTENDS Naturals, TLC
VARIABLE dirty, curr, other
vars == <<dirty, curr, other>>
Init == dirty = FALSE /\\ curr = 0 /\\ other = 0
Next ==
    \\/ (dirty' = TRUE /\\ curr' = curr + 1 /\\ other' = other)
    \\/ (dirty' = FALSE /\\ curr' = curr /\\ other' = other + 1)
StepA == dirty /\\ curr' = curr + 1 /\\ UNCHANGED other
PropShortCircuit == [][StepA => FALSE]_vars
PropNonTotalPrefix == [][(1 \\div 0 = 0 /\\ UNCHANGED other) => FALSE]_vars
PropEffectPrefix == [][(PrintT(\"hit\") /\\ UNCHANGED other) => FALSE]_vars
====
";

#[test]
fn antecedent_prefilter_short_circuits_and_preserves_nontotal_prefix_errors_and_effects() {
    let module = parse_module(ANTECEDENT_PREFILTER_SPEC).expect("parse");
    let modules = [module];
    let program = diodor_model::Program::check("AntecedentPrefilterTest", &modules).expect("check");
    let executable = program.lower().expect("lower");
    let parse_cfg = |prop: &str| {
        diodor_config::parse(&format!("INIT Init\nNEXT Next\nPROPERTY {prop}\n")).expect("config")
    };

    let cfg_ok = parse_cfg("PropShortCircuit");
    let model_ok = executable.bind(&cfg_ok).expect("bind");
    let provider_ok = ConfiguredProvider::new(&model_ok, Native::utf16());
    assert!(
        provider_ok.action_properties[0]
            .antecedent_prefilter
            .is_some()
    );
    let s0 = first_init_state(&provider_ok).expect("init");
    let s1 = s0.clone_with_updates(&[
        (0, diodor_values::Value::int(1)),
        (1, diodor_values::Value::bool(true)),
        (2, diodor_values::Value::int(1)),
    ]);
    let step = Transition {
        target: s1,
        action: dummy_action(),
    };
    let mut effects = Vec::new();
    assert!(matches!(
        provider_ok.action_property(&s0, &step, &mut |e| effects.push(e)),
        Ok(None)
    ));
    // When antecedent actually holds, violation is still detected!
    let s_dirty = s0.clone_with_updates(&[(1, diodor_values::Value::bool(true))]);
    let s_match = s_dirty.clone_with_updates(&[(0, diodor_values::Value::int(1))]);
    let matching = Transition {
        target: s_match,
        action: dummy_action(),
    };
    assert!(matches!(
        provider_ok.action_property(&s_dirty, &matching, &mut |e| effects.push(e)),
        Ok(Some(name)) if name == "PropShortCircuit"
    ));

    // Non-total prefix (`1 \div 0 = 0`) MUST NOT be skipped by trailing `UNCHANGED other`!
    let cfg_div = parse_cfg("PropNonTotalPrefix");
    let model_div = executable.bind(&cfg_div).expect("bind");
    let provider_div = ConfiguredProvider::new(&model_div, Native::utf16());
    assert!(
        provider_div.action_properties[0]
            .antecedent_prefilter
            .is_none()
    );
    let _err = provider_div
        .action_property(&s0, &step, &mut |e| effects.push(e))
        .expect_err("div by zero must error");

    // Effectful prefix (`PrintT("hit")`) MUST NOT be skipped by trailing `UNCHANGED other`!
    let cfg_print = parse_cfg("PropEffectPrefix");
    let model_print = executable.bind(&cfg_print).expect("bind");
    let provider_print = ConfiguredProvider::new(&model_print, Native::utf16());
    assert!(
        provider_print.action_properties[0]
            .antecedent_prefilter
            .is_none()
    );
    effects.clear();
    assert!(matches!(
        provider_print.action_property(&s0, &step, &mut |e| effects.push(e)),
        Ok(None)
    ));
    assert_eq!(effects.len(), 1);
}

#[test]
fn symmetry_exact_frame_overlay_matches_exact_key_hash_and_eq() {
    let spec = r"
---- MODULE SymOverlayTest ----
EXTENDS Naturals, TLC
CONSTANT S
VARIABLE a, b, f, msgs
Init == a \in S /\ b \in S /\ f = [s \in S |-> 0] /\ msgs = {[src |-> a, dst |-> b]}
Next == a' \in S /\ b' \in S /\ f' = [f EXCEPT ![a'] = @ + 1] /\ msgs' = msgs \union {[src |-> a', dst |-> b']}
Sym == Permutations(S)
====
";
    let module = parse_module(spec).expect("parse");
    let modules = [module];
    let program = diodor_model::Program::check("SymOverlayTest", &modules).expect("check");
    let executable = program.lower().expect("lower");
    let cfg =
        diodor_config::parse("INIT Init\nNEXT Next\nCONSTANT S = {s1, s2, s3}\nSYMMETRY Sym\n")
            .expect("cfg");
    let model = executable.bind(&cfg).expect("bind");
    let order = diodor_order::FreshOrder::compute(
        diodor_order::Release::default(),
        &cfg,
        "SymOverlayTest",
        |name| (name == "SymOverlayTest").then_some(spec),
    )
    .expect("order");
    let provider = ConfiguredProvider::from_order(&model, &order);
    provider.preprocess(&mut |_| {}).expect("preprocess");
    let group = provider.reduction.get().unwrap().symmetry().unwrap();
    let env_slots = provider
        .reduction_env_slots
        .get()
        .unwrap()
        .as_deref()
        .unwrap();
    assert_eq!(group.order(), 6);

    let s0 = first_init_state(&provider).expect("init");
    let s1 = s0.clone_with_updates(&[
        (0, diodor_values::Value::model("s3")),
        (1, diodor_values::Value::model("s2")),
    ]);
    let key = provider.visited_key(&s1, &mut |_| {}).expect("key");
    let ExactKey::Frame {
        hash: expected_hash,
        ..
    } = &key
    else {
        panic!("expected ExactKey::Frame");
    };
    let slots = s1.compact_slots().unwrap();
    let ordered: Vec<&diodor_values::Value> = env_slots
        .iter()
        .map(|&es| slots[es].as_ref().unwrap())
        .collect();
    let repr = group
        .representative(provider.native, &ordered)
        .expect("repr");
    let canon_frame = match repr {
        Some(values) => {
            let mut by_env = vec![None; env_slots.len()];
            for (&es, val) in env_slots.iter().zip(values) {
                by_env[es] = Some(val);
            }
            s1.with_compact_slots(by_env)
        }
        None => s1.clone(),
    };
    let delta_key = ExactKey::from_frame(canon_frame);
    assert_eq!(delta_key, key);
    let ExactKey::Frame {
        hash: delta_hash, ..
    } = &delta_key
    else {
        panic!("expected ExactKey::Frame");
    };
    assert_eq!(*delta_hash, *expected_hash);
}

#[test]
fn action_property_vm_unchanged_and_mid_if_member_loop_next_match_reference() {
    const SPEC: &str = r"
---- MODULE MidIfMemberAndUnchanged ----
EXTENDS Naturals
VARIABLE x, y, z
Abstract == IF x > 0 THEN x + 10 ELSE x
Init == x = 0 /\ y = 0 /\ z = 0
Next ==
    /\ x' = (IF x < 2 THEN x + 1 ELSE 0)
    /\ IF x = 0 THEN y' = 1 ELSE y' \in 0..2
    /\ z' = y'
PropA == [][Abstract' = Abstract + 1]_<<Abstract>>
PropB == [][x' = x => Abstract' = Abstract]_<<x, y, z>>
====
";
    let Ok(module) = parse_module(SPEC) else {
        return;
    };
    let modules = [module];
    let Ok(program) = diodor_model::Program::check("MidIfMemberAndUnchanged", &modules) else {
        return;
    };
    let Ok(executable) = program.lower() else {
        return;
    };
    let Ok(cfg) = diodor_config::parse("INIT Init NEXT Next PROPERTY PropA PROPERTY PropB") else {
        return;
    };
    let Ok(model) = executable.bind(&cfg) else {
        return;
    };
    let provider = ConfiguredProvider::new(&model, Native::utf16());
    let ref_provider = ConfiguredProvider::new(&model, Native::utf16()).with_reference_mode(true);
    assert!(provider.action_properties[0].vm_unchanged.is_some());
    let Some(s0) = first_init_state(&provider) else {
        return;
    };
    let mut fast_targets = Vec::new();
    assert!(matches!(
        provider.next(&s0, &mut |ev| {
            if let Generation::Candidate(t) = ev {
                fast_targets.push(t);
            }
            ControlFlow::Continue(())
        }),
        Ok(())
    ));
    let mut ref_targets = Vec::new();
    assert!(matches!(
        ref_provider.next(&s0, &mut |ev| {
            if let Generation::Candidate(t) = ev {
                ref_targets.push(t);
            }
            ControlFlow::Continue(())
        }),
        Ok(())
    ));
    assert_eq!(fast_targets.len(), ref_targets.len());
    for t in &fast_targets {
        let fast_ap = provider.action_property(&s0, t, &mut |_| {});
        let ref_ap = ref_provider.action_property(&s0, t, &mut |_| {});
        assert_eq!(fast_ap.ok(), ref_ap.ok());
    }
}
