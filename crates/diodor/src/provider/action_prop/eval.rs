use diodor_eval::{Context, Evaluator};
use diodor_model::Term;
use diodor_syntax::Expr;
use diodor_values::Value;

use super::super::{ConfiguredProvider, Emit, Result, State, evaluation};
use super::plan::PlannedActionProperty;
use super::{sync_action_prop_parent_epoch, with_borrowed_overlay};

impl<'m, 'p> ConfiguredProvider<'m, '_, 'p, '_, '_> {
    pub(in crate::provider) fn all_action_properties_pure_stutter(&self) -> bool {
        !self.reference_mode
            && self
                .action_properties
                .iter()
                .all(|prop| prop.pure_stutter_mask.is_some())
    }

    fn try_vm_bool(
        &self,
        prog: Option<&diodor_eval::vm::VmProgram>,
        current: &State,
        next: &State,
    ) -> (Option<bool>, Option<bool>) {
        if self.reference_mode {
            return (None, None);
        }
        let (Some(prog), Some(from_slots), Some(next_slots)) =
            (prog, current.compact_slots(), next.compact_slots())
        else {
            return (None, None);
        };
        let res = diodor_eval::vm::eval_bool_action_prop(prog, from_slots, next_slots, self.native);
        match diodor_eval::vm::vm_mode() {
            diodor_eval::vm::VmMode::On => (res, None),
            diodor_eval::vm::VmMode::Check => (None, res),
            diodor_eval::vm::VmMode::Off => (None, None),
        }
    }

    fn try_fast_action_property(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        current: &State,
        stutter_info: Option<(bool, u64)>,
    ) -> bool {
        if self.reference_mode {
            return false;
        }
        let (Some(fast), Some(from_slots)) = (&planned.fast_action, current.compact_slots()) else {
            return false;
        };
        if fast.eval_proved(from_slots, self.native) {
            return true;
        }
        let (Some(mask), Some((exact_stutter, changed_mask))) =
            (planned.subscript_read_mask, stutter_info)
        else {
            return false;
        };
        (exact_stutter || (mask & changed_mask) == 0)
            && matches!(
                fast,
                crate::invariant_fast::FastInvCheck::SlotEqConst { slot, value }
                    if from_slots
                        .get(*slot)
                        .and_then(Option::as_ref)
                        .is_some_and(|v| self.native.eq(v, value).is_ok())
            )
    }

    fn try_antecedent_prefilter(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        current: &State,
        next: &State,
        stutter_info: Option<(bool, u64)>,
    ) -> bool {
        !self.reference_mode
            && matches!(
                (
                    &planned.antecedent_prefilter,
                    current.compact_slots(),
                    next.compact_slots(),
                ),
                (Some(pre), Some(from_s), Some(next_s))
                    if pre.proves_antecedent_false(
                        from_s,
                        next_s,
                        stutter_info.map(|(_, cm)| cm),
                        self.native,
                    )
            )
    }

    /// Prove all action properties directly on a borrowed successor delta
    /// `(parent_slots, updates)` without cloning the target state frame.
    /// Returns `true` only when every property is proved to hold (via stutter,
    /// antecedent prefilter, fast action, or `ActionProjCache` hit); returns
    /// `false` on any miss, violation, or bypass so the caller falls back
    /// cleanly to materialized evaluation.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "wired into reduced.rs in follow-up round")
    )]
    pub(in crate::provider) fn prove_action_properties_delta_borrowed(
        &self,
        from: &State,
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        actual_changed: u64,
    ) -> bool {
        if self.action_properties.is_empty() {
            return true;
        }
        if self.reference_mode || diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::Check {
            return false;
        }
        let parent_epoch =
            sync_action_prop_parent_epoch(self.action_properties[0].plan_id, from, parent_slots);
        let stutter_info = Some((actual_changed == 0, actual_changed));
        with_borrowed_overlay(parent_slots, updates, |next_slots| {
            diodor_eval::vm::with_action_prop_memo_epochs(Some(parent_epoch), || {
                for planned in &self.action_properties {
                    if let Some(mask) = planned.pure_stutter_mask
                        && (mask & actual_changed) == 0
                    {
                        continue;
                    }
                    if let Some(pre) = &planned.antecedent_prefilter
                        && pre.proves_antecedent_false_borrowed(
                            parent_slots,
                            next_slots,
                            Some(actual_changed),
                            self.native,
                        )
                    {
                        continue;
                    }
                    if self.try_fast_action_property(planned, from, stutter_info) {
                        continue;
                    }
                    let proj_probe = if let Some(proj) = planned.projection_plan.as_ref() {
                        let probe = diodor_eval::vm::probe_action_prop_projection_borrowed(
                            proj,
                            parent_slots,
                            next_slots,
                            stutter_info,
                            self.native,
                        );
                        match probe {
                            diodor_eval::vm::ProjProbe::Hit(true) => continue,
                            diodor_eval::vm::ProjProbe::Hit(false) => return false,
                            other => other,
                        }
                    } else {
                        diodor_eval::vm::ProjProbe::Bypass
                    };
                    if self.try_prove_action_prop_vm_borrowed(
                        planned,
                        parent_slots,
                        next_slots,
                        stutter_info,
                    ) {
                        if let diodor_eval::vm::ProjProbe::Miss(token) = proj_probe {
                            diodor_eval::vm::store_action_prop_projection(token, true);
                        }
                        continue;
                    }
                    return false;
                }
                true
            })
        })
    }

    fn try_prove_action_prop_vm_borrowed(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        parent_slots: &[Option<Value>],
        next_slots: &[Option<&Value>],
        stutter_info: Option<(bool, u64)>,
    ) -> bool {
        let Some(action_prog) = planned.vm_action.as_ref() else {
            return false;
        };
        match diodor_eval::vm::eval_bool_action_prop_borrowed(
            action_prog,
            parent_slots,
            next_slots,
            self.native,
        ) {
            Some(true) => return true,
            None => return false,
            Some(false) => {}
        }
        if planned.relation.subscript.is_none() {
            return false;
        }
        if let (Some(mask), Some((exact_stutter, changed_mask))) =
            (planned.subscript_read_mask, stutter_info)
            && (exact_stutter || (mask & changed_mask) == 0)
        {
            return true;
        }
        planned.vm_unchanged.as_ref().is_some_and(|unch_prog| {
            diodor_eval::vm::eval_bool_action_prop_borrowed(
                unch_prog,
                parent_slots,
                next_slots,
                self.native,
            ) == Some(true)
        })
    }

    pub(in crate::provider) fn action_property_holds(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        current: &State,
        next: &State,
        stutter_info: Option<(bool, u64)>,
        evaluator: &mut Option<Evaluator<'m>>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let stutter_info = (!self.reference_mode).then_some(stutter_info).flatten();
        if let (Some(mask), Some((exact_stutter, changed_mask))) =
            (planned.pure_stutter_mask, stutter_info)
            && (exact_stutter || (mask & changed_mask) == 0)
        {
            return Ok(true);
        }
        let prefilter_proved = self.try_antecedent_prefilter(planned, current, next, stutter_info);
        if prefilter_proved && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check {
            return Ok(true);
        }
        if self.try_fast_action_property(planned, current, stutter_info) {
            return Ok(true);
        }
        let proj_probe = self.try_probe_projection(planned, current, next, stutter_info);
        let proj_check = match proj_probe {
            diodor_eval::vm::ProjProbe::Hit(verdict)
                if diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check =>
            {
                return Ok(verdict);
            }
            diodor_eval::vm::ProjProbe::Hit(verdict) => Some(verdict),
            _ => None,
        };
        let mut had_effects = false;
        let mut tracking_emit = |effect: String| {
            had_effects = true;
            emit(effect);
        };
        let holds = self.eval_action_property_body(
            planned,
            (current, next, stutter_info),
            prefilter_proved,
            evaluator,
            &mut tracking_emit,
        )?;
        if let Some(cached) = proj_check {
            diodor_eval::vm::check_parity_bool("action_prop_projection", cached, holds);
        }
        if !had_effects && let diodor_eval::vm::ProjProbe::Miss(token) = proj_probe {
            diodor_eval::vm::store_action_prop_projection(token, holds);
        }
        Ok(holds)
    }

    fn try_probe_projection(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        current: &State,
        next: &State,
        stutter_info: Option<(bool, u64)>,
    ) -> diodor_eval::vm::ProjProbe {
        if self.reference_mode {
            return diodor_eval::vm::ProjProbe::Bypass;
        }
        let (Some(proj), Some(from_s), Some(next_s)) = (
            planned.projection_plan.as_ref(),
            current.compact_slots(),
            next.compact_slots(),
        ) else {
            return diodor_eval::vm::ProjProbe::Bypass;
        };
        diodor_eval::vm::probe_action_prop_projection(
            proj,
            from_s,
            next_s,
            stutter_info,
            self.native,
        )
    }

    fn eval_action_property_body(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        (current, next, stutter_info): (&State, &State, Option<(bool, u64)>),
        prefilter_proved: bool,
        evaluator: &mut Option<Evaluator<'m>>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let (vm_action_on, vm_check) = self.try_vm_bool(planned.vm_action.as_ref(), current, next);
        if vm_action_on == Some(true) {
            return Ok(true);
        }
        if vm_action_on.is_none() {
            let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
            let action_holds = self.predicate_with_eval(
                &planned.relation.action,
                eval,
                current,
                Some(next),
                emit,
            )?;
            if prefilter_proved {
                diodor_eval::vm::check_parity_bool("action_prop_prefilter", true, action_holds);
            }
            if let Some(vm_holds) = vm_check {
                diodor_eval::vm::check_parity_bool("action_property", vm_holds, action_holds);
            }
            if action_holds {
                return Ok(true);
            }
        }
        self.action_subscript_holds(planned, current, next, stutter_info, evaluator, emit)
    }

    fn action_subscript_holds(
        &self,
        planned: &PlannedActionProperty<'m, 'p>,
        current: &State,
        next: &State,
        stutter_info: Option<(bool, u64)>,
        evaluator: &mut Option<Evaluator<'m>>,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let (Some(subscript), Some(unchanged_expr)) =
            (&planned.relation.subscript, &planned.unchanged_expr)
        else {
            return Ok(false);
        };
        if let (Some(mask), Some((exact_stutter, changed_mask))) =
            (planned.subscript_read_mask, stutter_info)
            && (exact_stutter || (mask & changed_mask) == 0)
        {
            return Ok(true);
        }
        let (vm_on, vm_check) = self.try_vm_bool(planned.vm_unchanged.as_ref(), current, next);
        if let Some(holds) = vm_on {
            return Ok(holds);
        }
        let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
        let holds = self.eval_action_subscript_unchanged(
            subscript,
            unchanged_expr,
            eval,
            current,
            next,
            emit,
        )?;
        if let Some(vm_holds) = vm_check {
            diodor_eval::vm::check_parity_bool("action_prop_unchanged", vm_holds, holds);
        }
        Ok(holds)
    }

    fn eval_action_subscript_unchanged(
        &self,
        subscript: &Term<'m, 'p>,
        unchanged_expr: &Expr<'p>,
        eval: &mut Evaluator<'m>,
        current: &State,
        next: &State,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        if subscript.captures.is_empty() {
            let context = Context::new(self.model.environment(), current).with_next(next);
            let result = eval.predicate(unchanged_expr, context);
            if !eval.effects().is_empty() {
                eval.take_effects().into_iter().for_each(emit);
            }
            return result
                .map_err(|error| evaluation(self.site(subscript.owner, error.span), error));
        }
        let mut term = subscript.clone();
        term.expression = unchanged_expr;
        self.scalar_with_eval(&term, eval, current, Some(next), emit)
    }
}
