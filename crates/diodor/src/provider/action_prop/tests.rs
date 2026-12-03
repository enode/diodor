use diodor_values::Native;

use super::super::ConfiguredProvider;
use super::*;

mod proj_tests {
    use super::*;

    const REFINEMENT_SPEC: &str = r"
---- MODULE AbstractProj ----
EXTENDS Naturals
VARIABLE abs
Init == abs = 0
Next == abs' = abs + 1 \/ abs' = abs
Spec == Init /\ [][Next]_abs
====
---- MODULE ConcreteProj ----
EXTENDS Naturals
VARIABLE a, b, noise
vars == <<a, b, noise>>
Sum == a + b
Abs == INSTANCE AbstractProj WITH abs <- Sum
Init == a = 0 /\ b = 0 /\ noise = 0
Next == (a' = a + 1 /\ b' = b /\ noise' = noise + 1)
     \/ (a' = a /\ b' = b /\ noise' = noise + 1)
Safety == Abs!Spec
====
";

    #[test]
    fn extracts_refinement_projection_plan_for_instance_with_mapping() {
        let modules = diodor_syntax::module::parse_modules(REFINEMENT_SPEC).expect("parse");
        let program = diodor_model::Program::check("ConcreteProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg = diodor_config::parse("SPECIFICATION Init /\\ [][Next]_vars\nPROPERTY Safety")
            .unwrap_or_else(|_| {
                diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY Safety").expect("cfg")
            });
        let model = executable.bind(&cfg).expect("bind");
        let plan = build_action_property_plan(&model, Native::utf16());
        assert_eq!(plan.len(), 1);
        let proj = plan[0]
            .projection_plan
            .as_ref()
            .expect("expected projection plan for refinement mapping");
        assert_eq!(proj.computed_unprimed.len(), 1);
        assert_eq!(proj.computed_primed.len(), 1);
        assert_eq!(proj.direct_unprimed_mask, 0);
        assert_eq!(proj.direct_primed_mask, 0);
    }

    #[test]
    fn projection_extractor_tracks_primed_formal_and_let_aliases() {
        let src = r"
---- MODULE PrimedAliasProj ----
EXTENDS Naturals
VARIABLE x, y
vars == <<x, y>>
Inc(v) == v' = v + 1
Init == x = 0 /\ y = 0
Next == (x' = 1 \/ x' = 2) /\ y' = y
PropFormal == [][Inc(x) /\ UNCHANGED y]_vars
PropLet == [][LET u == x IN u' = u + 1 /\ UNCHANGED y]_vars
====
";
        let modules = diodor_syntax::module::parse_modules(src).expect("parse");
        let program = diodor_model::Program::check("PrimedAliasProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg =
            diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY PropFormal\nPROPERTY PropLet")
                .expect("cfg");
        let model = executable.bind(&cfg).expect("bind");
        let provider = ConfiguredProvider::new(&model, Native::utf16());
        assert_eq!(provider.action_properties.len(), 2);
        for planned in &provider.action_properties {
            let proj = planned
                .projection_plan
                .as_ref()
                .expect("expected projection plan");
            assert_eq!(proj.direct_unprimed_mask, 1);
            assert_eq!(proj.direct_primed_mask, 1);
            assert_eq!(proj.unchanged_only_mask, 2);
        }
        let s0 = State::from_env_slots(
            model.environment(),
            vec![Some(Value::int(0)), Some(Value::int(0))],
        );
        let s1 = s0.clone_with_updates(&[(0, Value::int(1))]);
        let s2 = s0.clone_with_updates(&[(0, Value::int(2))]);
        let mut eval = None;
        let mut emit = |_msg: String| {};
        for planned in &provider.action_properties {
            assert!(
                provider
                    .action_property_holds(
                        planned,
                        &s0,
                        &s1,
                        Some((false, 1)),
                        &mut eval,
                        &mut emit
                    )
                    .expect("s0->s1")
            );
            assert!(
                !provider
                    .action_property_holds(
                        planned,
                        &s0,
                        &s2,
                        Some((false, 1)),
                        &mut eval,
                        &mut emit
                    )
                    .expect("s0->s2")
            );
        }
    }

    #[test]
    fn projection_cache_uses_extensional_equality_for_subscript_unchanged() {
        let src = r"
---- MODULE SubscriptExtEqProj ----
EXTENDS Integers
VARIABLE x, y, z
vars == <<x, y, z>>
Init == x = 0 /\ y = 1..2 /\ z = 0
Next == x' = x /\ z' = z /\ (y' = {1, 2} \/ y' = {1, 3})
Prop == [][x' = x + 1 /\ UNCHANGED z]_vars
====
";
        let modules = diodor_syntax::module::parse_modules(src).expect("parse");
        let program = diodor_model::Program::check("SubscriptExtEqProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg = diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY Prop").expect("cfg");
        let model = executable.bind(&cfg).expect("bind");
        let provider = ConfiguredProvider::new(&model, Native::utf16());
        assert_eq!(provider.action_properties.len(), 1);
        let planned = &provider.action_properties[0];
        let proj = planned
            .projection_plan
            .as_ref()
            .expect("expected projection plan");
        assert_eq!(proj.direct_unprimed_mask, 1);
        assert_eq!(proj.direct_primed_mask, 1);
        assert_eq!(proj.unchanged_only_mask, 4);
        assert_eq!(proj.subscript_read_mask, Some(7));

        let interval_1_2 = Value::interval(1, 2);
        let set_1_2 = Value::set([Value::int(1), Value::int(2)]);
        let set_1_3 = Value::set([Value::int(1), Value::int(3)]);
        assert!(!interval_1_2.same_representation(&set_1_2));

        let s0 = State::from_env_slots(
            model.environment(),
            vec![
                Some(Value::int(0)),
                Some(interval_1_2.clone()),
                Some(Value::int(0)),
            ],
        );
        let eq_next = s0.clone_with_updates(&[(1, set_1_2.clone())]);
        let ne_next = s0.clone_with_updates(&[(1, set_1_3.clone())]);
        let mut eval = None;
        let mut emit = |_msg: String| {};
        // Both successors have changed_mask = 2 (y representation changed) and identical x, x', z, z'.
        // Edge s0 -> eq_next satisfies UNCHANGED <<x, y, z>> extensionally (1..2 = {1, 2}).
        assert!(
            provider
                .action_property_holds(
                    planned,
                    &s0,
                    &eq_next,
                    Some((false, 2)),
                    &mut eval,
                    &mut emit,
                )
                .expect("s0->eq_next")
        );
        // Edge s0 -> ne_next genuinely changes y (1..2 /= {1, 3}) and must NOT hit the cached true.
        assert!(
            !provider
                .action_property_holds(
                    planned,
                    &s0,
                    &ne_next,
                    Some((false, 2)),
                    &mut eval,
                    &mut emit,
                )
                .expect("s0->ne_next")
        );
        // Reverse order on a fresh x value: false verdict must NOT poison an extensionally equal edge.
        let rev_from = State::from_env_slots(
            model.environment(),
            vec![Some(Value::int(1)), Some(interval_1_2), Some(Value::int(0))],
        );
        let rev_ne = rev_from.clone_with_updates(&[(1, set_1_3)]);
        let rev_eq = rev_from.clone_with_updates(&[(1, set_1_2)]);
        assert!(
            !provider
                .action_property_holds(
                    planned,
                    &rev_from,
                    &rev_ne,
                    Some((false, 2)),
                    &mut eval,
                    &mut emit,
                )
                .expect("rev_from->rev_ne")
        );
        assert!(
            provider
                .action_property_holds(
                    planned,
                    &rev_from,
                    &rev_eq,
                    Some((false, 2)),
                    &mut eval,
                    &mut emit,
                )
                .expect("rev_from->rev_eq")
        );
    }

    #[test]
    fn projection_extractor_handles_self_shadowing_bound_param() {
        let src = r"
---- MODULE SelfShadowProj ----
EXTENDS Naturals
VARIABLE a, b, noise
vars == <<a, b, noise>>
Sum == a + b
Arr(n) == [1..n -> {0, 1}]
Init == a = 0 /\ b = 0 /\ noise = 0
Next == a' = a /\ b' = b /\ noise' = noise
Prop == [][\E n \in 1..2 : \E d \in Arr(n) : Sum' = Sum /\ d[1] \in {0, 1}]_<<Sum>>
====
";
        let modules = diodor_syntax::module::parse_modules(src).expect("parse");
        let program = diodor_model::Program::check("SelfShadowProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg = diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY Prop").expect("cfg");
        let model = executable.bind(&cfg).expect("bind");
        let plan = build_action_property_plan(&model, Native::utf16());
        assert_eq!(plan.len(), 1);
        let proj = plan[0]
            .projection_plan
            .as_ref()
            .expect("expected projection plan despite formal parameter shadowing bound variable n");
        assert_eq!(proj.computed_unprimed.len(), 1);
        assert_eq!(proj.computed_primed.len(), 1);
    }

    #[test]
    fn borrowed_delta_action_prop_prover_hits_cache_and_falls_back_cleanly() {
        let modules = diodor_syntax::module::parse_modules(REFINEMENT_SPEC).expect("parse");
        let program = diodor_model::Program::check("ConcreteProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg = diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY Safety").expect("cfg");
        let model = executable.bind(&cfg).expect("bind");
        let provider = ConfiguredProvider::new(&model, Native::utf16());
        assert_eq!(provider.action_properties.len(), 1);
        let planned = &provider.action_properties[0];

        let s0 = State::from_env_slots(
            model.environment(),
            vec![
                Some(Value::int(0)),
                Some(Value::int(0)),
                Some(Value::int(0)),
            ],
        );
        let s1 = s0.clone_with_updates(&[(0, Value::int(1)), (2, Value::int(1))]);
        let mut eval = None;
        let mut emit = |_msg: String| {};
        // Warm ActionProjCache on materialized edge (a: 0->1, b: 0->0, noise: 0->1).
        assert!(
            provider
                .action_property_holds(
                    planned,
                    &s0,
                    &s1,
                    Some((false, 0b101)),
                    &mut eval,
                    &mut emit
                )
                .expect("s0->s1")
        );

        let parent_slots = s0.compact_slots().expect("parent slots");
        // Borrowed delta with different `noise` (noise: 0->99) has the same Sum projection (0->1):
        // must prove `true` directly on the borrowed delta without materializing a State.
        let hit_updates = vec![(0, Value::int(1)), (2, Value::int(99))];
        assert!(provider.prove_action_properties_delta_borrowed(
            &s0,
            parent_slots,
            &hit_updates,
            0b101,
        ));

        // Violating delta (a: 0->5, Sum: 0->5) must NOT be proved true; returns false for fallback.
        let bad_updates = vec![(0, Value::int(5)), (2, Value::int(2))];
        assert!(!provider.prove_action_properties_delta_borrowed(
            &s0,
            parent_slots,
            &bad_updates,
            0b101,
        ));
    }

    #[test]
    fn borrowed_delta_action_prop_prover_runs_vm_on_cache_miss_and_unchanged() {
        let modules = diodor_syntax::module::parse_modules(REFINEMENT_SPEC).expect("parse");
        let program = diodor_model::Program::check("ConcreteProj", &modules).expect("check");
        let executable = program.lower().expect("lower");
        let cfg = diodor_config::parse("INIT Init\nNEXT Next\nPROPERTY Safety").expect("cfg");
        let model = executable.bind(&cfg).expect("bind");
        let provider = ConfiguredProvider::new(&model, Native::utf16());
        assert_eq!(provider.action_properties.len(), 1);
        assert!(provider.action_properties[0].vm_action.is_some());
        assert!(provider.action_properties[0].vm_unchanged.is_some());

        // Fresh parent state (cold ActionProjCache: every probe below is a cache MISS).
        let s0 = State::from_env_slots(
            model.environment(),
            vec![
                Some(Value::int(1)),
                Some(Value::int(2)),
                Some(Value::int(0)),
            ],
        );
        let parent_slots = s0.compact_slots().expect("parent slots");

        // 1. Cold miss where `vm_action` holds (`Sum' = Sum + 1`: a: 1->2, b: 2->2, noise: 0->7).
        let action_ok = vec![(0, Value::int(2)), (2, Value::int(7))];
        assert!(provider.prove_action_properties_delta_borrowed(
            &s0,
            parent_slots,
            &action_ok,
            0b101,
        ));

        // 2. Cold miss where `vm_action` is false, `a` and `b` both change, but `vm_unchanged`
        //    proves `Sum' = Sum` (a: 1->2, b: 2->1 -> Sum stays 3!).
        let unchanged_ok = vec![(0, Value::int(2)), (1, Value::int(1))];
        assert!(provider.prove_action_properties_delta_borrowed(
            &s0,
            parent_slots,
            &unchanged_ok,
            0b011,
        ));

        // 3. Cold miss where both `vm_action` and `vm_unchanged` are false (a: 1->9) -> fallback.
        let bad = vec![(0, Value::int(9))];
        assert!(!provider.prove_action_properties_delta_borrowed(&s0, parent_slots, &bad, 0b001,));
    }
}
