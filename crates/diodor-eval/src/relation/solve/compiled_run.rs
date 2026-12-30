use diodor_syntax::{Bound, Expr, Span};
use diodor_values::Enumeration;

use super::super::{Candidate, Effect, Event, Phase};
use super::delta_exists::build_exists_product;
use super::direct_exec::{apply_outer_unchanged, run_direct_ops};
use super::vm_bridge::{
    put_vm_multi_buf, take_vm_multi_buf, try_direct_fast_with_parity, try_eval_direct_vm,
};
use super::{Goal, Halt, SearchResult, Site, Solver};
use crate::compounds::{ProductCursor, SetCursor};
use crate::environment::{Binding, Scope};
use crate::{BindingCacheSlot, Context, ErrorKind, EvalError, Run, ValueFrame, View};

impl<'ast, 'src, B> Solver<'_, '_, '_, 'ast, 'src, B> {
    pub(super) fn run_compiled_actions(
        &mut self,
        compiled: &super::super::CompiledNext<'ast, 'src>,
    ) -> SearchResult<B> {
        self.evaluator.check_deadline(compiled.span)?;
        super::super::check_frame(
            self.context.environment,
            self.context.current(),
            compiled.span,
            false,
        )?;
        let base_state = self
            .context
            .next
            .ok_or_else(|| EvalError::new(compiled.span, ErrorKind::MissingNextState))?
            .in_schema(&self.context.environment.variables);
        let direct_ok = self
            .context
            .current()
            .has_schema(&self.context.environment.variables)
            && self.context.next.is_some_and(ValueFrame::is_empty);
        let current_slots = if direct_ok {
            self.context.current().compact_slots()
        } else {
            None
        };
        let mut updates = Vec::with_capacity(8);
        let mut idx = 0;
        let mut skip_guard_until = 0_usize;
        while idx < compiled.actions.len() {
            let entry = &compiled.actions[idx];
            self.action = entry.action;
            if let Some(next_idx) =
                self.check_compiled_guard_skip(entry, idx, current_slots, &mut skip_guard_until)?
            {
                idx = next_idx;
                continue;
            }
            self.run_compiled_action_body(
                entry,
                direct_ok,
                &base_state,
                current_slots,
                &mut updates,
            )?;
            idx += 1;
        }
        Ok(())
    }

    fn run_compiled_action_body(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        direct_ok: bool,
        base_state: &ValueFrame,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
    ) -> SearchResult<B> {
        match &entry.body {
            super::super::compiled::CompiledBody::Direct {
                ops,
                vm,
                fallback,
                has_exists_count,
                ..
            } if direct_ok => {
                if *has_exists_count {
                    self.run_direct_repeat(
                        entry,
                        vm.as_deref(),
                        *fallback,
                        base_state,
                        current_slots,
                        updates,
                    )
                } else {
                    self.run_direct(entry, ops, vm.as_deref(), current_slots, updates)
                }
            }
            super::super::compiled::CompiledBody::ExistsDirect(exists) if direct_ok => {
                self.run_exists_direct(entry, exists, base_state, current_slots, updates)
            }
            super::super::compiled::CompiledBody::Solver(goal) if direct_ok => {
                self.run_compiled_solver(entry, *goal, base_state, current_slots)
            }
            super::super::compiled::CompiledBody::Direct { fallback: goal, .. }
            | super::super::compiled::CompiledBody::Solver(goal) => {
                self.run_compiled_fallback(entry, *goal, base_state)
            }
            super::super::compiled::CompiledBody::ExistsDirect(exists) => {
                self.run_compiled_fallback(entry, exists.fallback, base_state)
            }
        }
    }

    fn run_direct_repeat(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        vm: Option<&crate::vm::VmAction>,
        fallback: Goal<'ast, 'src>,
        base_state: &ValueFrame,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
    ) -> SearchResult<B> {
        if let (Some(vm_action), Some(slots)) = (vm, current_slots)
            && crate::vm::vm_mode() == crate::vm::VmMode::On
            && let Some(count) =
                crate::vm::eval_direct_action(vm_action, slots, self.evaluator.native, updates)
        {
            for _ in 0..count {
                self.emit_direct_candidate(updates)?;
            }
            return Ok(());
        }
        self.run_compiled_fallback(entry, fallback, base_state)
    }

    fn run_compiled_solver(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        goal: Goal<'ast, 'src>,
        base_state: &ValueFrame,
        current_slots: Option<&[Option<diodor_values::Value>]>,
    ) -> SearchResult<B> {
        if crate::vm::vm_mode() == crate::vm::VmMode::On
            && let Some(slots) = current_slots
        {
            if let Some(multi) = &entry.solver_multi_vm
                && self.try_emit_multi_vm(multi, slots)?
            {
                return Ok(());
            }
            if let Some(prog) = &entry.solver_prefix_vm
                && crate::vm::eval_bool(prog, slots, None, self.evaluator.native) == Some(false)
            {
                return Ok(());
            }
        }
        self.run_compiled_fallback(entry, goal, base_state)
    }

    fn try_emit_multi_vm(
        &mut self,
        multi: &crate::vm::VmMultiAction,
        slots: &[Option<diodor_values::Value>],
    ) -> Result<bool, Halt<B>> {
        let (mut m_updates, mut m_ranges) = take_vm_multi_buf();
        let ok = crate::vm::eval_multi_action(
            multi,
            slots,
            self.evaluator.native,
            &mut m_updates,
            &mut m_ranges,
        )
        .is_some();
        let res = if ok {
            let mut flow = Ok(true);
            for &(start, end) in &m_ranges {
                if let Err(e) = self.emit_direct_candidate(&m_updates[start..end]) {
                    flow = Err(e);
                    break;
                }
            }
            flow
        } else {
            Ok(false)
        };
        put_vm_multi_buf(m_updates, m_ranges);
        res
    }

    fn run_compiled_fallback(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        goal: Goal<'ast, 'src>,
        base_state: &ValueFrame,
    ) -> SearchResult<B> {
        let site = Site {
            scope: entry.scope.clone(),
            depth: entry.depth,
            discover: None,
            enclosing: entry.action.enclosing,
        };
        self.choices.clear();
        self.forget_candidate();
        let mut state = base_state.clone();
        if apply_outer_unchanged(
            &entry.outer_unchanged,
            self.context,
            &mut state,
            self.evaluator.native,
        ) == Some(false)
        {
            return Ok(());
        }
        self.assigns_later = entry.unchanged_later;
        let result = self.search(goal, site, state);
        self.assigns_later = false;
        result
    }

    fn check_compiled_guard_skip(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        idx: usize,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        skip_guard_until: &mut usize,
    ) -> Result<Option<usize>, Halt<B>> {
        if idx < *skip_guard_until {
            return Ok(None);
        }
        let Some(guard) = &entry.leading_guard else {
            return Ok(None);
        };
        let fast = current_slots.and_then(|slots| {
            super::super::compiled_fast::eval_fast_guard(&guard.kind, slots, self.evaluator.native)
        });
        let fast_hit = fast.is_some();
        let (passes, had_effects) = if let Some(b) = fast {
            (b, false)
        } else {
            let vm =
                entry
                    .leading_guard_vm
                    .as_ref()
                    .zip(current_slots)
                    .and_then(|(prog, slots)| {
                        crate::vm::eval_bool(prog, slots, None, self.evaluator.native)
                    });
            match (vm, crate::vm::vm_mode()) {
                (Some(b), crate::vm::VmMode::On) => (b, false),
                (Some(vm_b), crate::vm::VmMode::Check) => {
                    let (eval_b, had_effects) = self.eval_compiled_guard(entry, guard.expr)?;
                    crate::vm::check_parity_bool("leading_guard", vm_b, eval_b);
                    (eval_b, had_effects)
                }
                _ => self.eval_compiled_guard(entry, guard.expr)?,
            }
        };
        let can_skip = !had_effects && (!entry.skip_fast_only || fast_hit);
        if passes {
            if can_skip && entry.skip_on_false > idx + 1 {
                *skip_guard_until = entry.skip_on_false;
            }
            return Ok(None);
        }
        Ok(Some(if can_skip {
            entry.skip_on_false
        } else {
            idx + 1
        }))
    }

    fn eval_compiled_guard(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        guard: &'ast Expr<'src>,
    ) -> Result<(bool, bool), Halt<B>> {
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let view = View {
            scope: Some(&entry.scope),
            inline: None,
            primed: false,
            depth: entry.depth + 1,
        };
        let result = run.boolean(guard, view);
        self.remaining = run.remaining;
        let had_effects = self.evaluator.effects.len() > effect_start;
        if had_effects {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok((result?, had_effects))
    }

    fn run_direct(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        ops: &[super::super::compiled::DirectOp<'ast, 'src>],
        vm: Option<&crate::vm::VmAction>,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
    ) -> SearchResult<B> {
        updates.clear();
        let (vm_done, vm_check) =
            try_eval_direct_vm(vm, current_slots, self.evaluator.native, updates);
        if let Some(passed) = vm_done {
            return if passed {
                self.emit_direct_candidate(updates)
            } else {
                Ok(())
            };
        }
        let resume_idx = match try_direct_fast_with_parity(
            ops,
            current_slots,
            self.evaluator.native,
            updates,
            vm_check.as_ref(),
            "direct",
        ) {
            Ok(passed) => {
                return if passed {
                    self.emit_direct_candidate(updates)
                } else {
                    Ok(())
                };
            }
            Err(idx) => idx,
        };
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let outcome = run_direct_ops(
            &mut run,
            &ops[resume_idx..],
            current_slots,
            &entry.scope,
            entry.depth + 1,
            updates,
            false,
        );
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        let passed = outcome?;
        if let Some((vm_p, vm_u)) = vm_check {
            crate::vm::check_parity_updates("direct", vm_p, &vm_u, passed, updates);
        }
        if passed {
            self.emit_direct_candidate(updates)?;
        }
        Ok(())
    }

    fn emit_direct_candidate(
        &mut self,
        updates: &[(usize, diodor_values::Value)],
    ) -> SearchResult<B> {
        let next_state = self.context.current().clone_with_updates(updates);
        self.emit(Event::Candidate(Candidate {
            phase: Phase::Next,
            state: &next_state,
            complete: true,
            action: self.action,
        }))
    }

    fn run_exists_direct(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        exists: &super::super::compiled::ExistsDirect<'ast, 'src>,
        base_state: &ValueFrame,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
    ) -> SearchResult<B> {
        if crate::vm::vm_mode() == crate::vm::VmMode::On
            && let (Some(multi), Some(slots)) = (&exists.vm_multi, current_slots)
            && self.try_emit_multi_vm(multi, slots)?
        {
            return Ok(());
        }
        if exists.has_repeat {
            return self.run_compiled_fallback(entry, exists.fallback, base_state);
        }
        let base_scope = if exists.global_body {
            Scope::default()
        } else {
            entry.scope.clone()
        };
        let mut iter_scope = base_scope.extend_one(
            exists.bound_name,
            Binding::Value(diodor_values::Value::bool(false)),
        );
        match &exists.domain {
            super::super::compiled::ExistsDomain::Static(values) => {
                for elem in values.iter() {
                    self.run_exists_direct_one(
                        (entry, exists),
                        &mut iter_scope,
                        elem.clone(),
                        current_slots,
                        updates,
                        true,
                    )?;
                }
            }
            super::super::compiled::ExistsDomain::Dynamic { expr, span } => {
                let mut cursor = self.open_exists_cursor(entry, expr, *span)?;
                while let Some(elem) = self.next_exists_elem(&mut cursor)? {
                    self.run_exists_direct_one(
                        (entry, exists),
                        &mut iter_scope,
                        elem,
                        current_slots,
                        updates,
                        false,
                    )?;
                }
            }
            super::super::compiled::ExistsDomain::Multi {
                bounds,
                bound_names,
            } => self.run_exists_direct_multi(
                (entry, exists),
                (bounds, bound_names),
                current_slots,
                updates,
            )?,
        }
        Ok(())
    }

    fn run_exists_direct_multi(
        &mut self,
        (entry, exists): (
            &super::super::compiled::CompiledAction<'ast, 'src>,
            &super::super::compiled::ExistsDirect<'ast, 'src>,
        ),
        (bounds, bound_names): (&'ast [Bound<'src>], &[&'src str]),
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
    ) -> SearchResult<B> {
        let mut product = self.open_exists_product(entry, bounds)?;
        while let Some(row) = self.next_exists_product(&mut product)? {
            let row_scope = entry.scope.extend(
                bound_names
                    .iter()
                    .copied()
                    .zip(row.into_iter().map(Binding::Value)),
            );
            self.run_exists_direct_scope(
                (entry, exists),
                &row_scope,
                current_slots,
                updates,
                false,
            )?;
        }
        Ok(())
    }

    fn open_exists_product(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        bounds: &'ast [Bound<'src>],
    ) -> Result<ProductCursor<'ast, 'src>, Halt<B>> {
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let view = View {
            scope: Some(&entry.scope),
            inline: None,
            primed: false,
            depth: entry.depth + 1,
        };
        let res = build_exists_product(&mut run, bounds, view);
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok(res?)
    }

    fn next_exists_product(
        &mut self,
        product: &mut ProductCursor<'ast, 'src>,
    ) -> Result<Option<Vec<diodor_values::Value>>, Halt<B>> {
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let next = product
            .next(&mut run, |_, _| Ok(()))
            .map(|row| row.map(<[diodor_values::Value]>::to_vec));
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok(next?)
    }

    fn run_exists_direct_scope(
        &mut self,
        (entry, exists): (
            &super::super::compiled::CompiledAction<'ast, 'src>,
            &super::super::compiled::ExistsDirect<'ast, 'src>,
        ),
        iter_scope: &Scope<'ast, 'src>,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
        charge_step: bool,
    ) -> SearchResult<B> {
        updates.clear();
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let outcome = (if charge_step {
            run.spend(1, entry.action.span)
        } else {
            Ok(())
        })
        .and_then(|()| {
            run_direct_ops(
                &mut run,
                &exists.ops,
                current_slots,
                iter_scope,
                entry.depth + 2,
                updates,
                true,
            )
        });
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        if outcome? {
            let next_state = self.context.current().clone_with_updates(updates);
            self.emit(Event::Candidate(Candidate {
                phase: Phase::Next,
                state: &next_state,
                complete: true,
                action: self.action,
            }))?;
        }
        Ok(())
    }

    fn open_exists_cursor(
        &mut self,
        entry: &super::super::compiled::CompiledAction<'ast, 'src>,
        expr: &'ast Expr<'src>,
        span: Span,
    ) -> Result<SetCursor<'ast, 'src>, Halt<B>> {
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let view = View {
            scope: Some(&entry.scope),
            inline: None,
            primed: false,
            depth: entry.depth + 1,
        };
        let cursor_res = run.eval(expr, view).and_then(|domain| {
            Ok(
                SetCursor::new(&run, &domain, Enumeration::Bindings, span, entry.depth + 1)?
                    .with_record_binding_order(),
            )
        });
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok(cursor_res?)
    }

    fn next_exists_elem(
        &mut self,
        cursor: &mut SetCursor<'ast, 'src>,
    ) -> Result<Option<diodor_values::Value>, Halt<B>> {
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let next = cursor.next(&mut run);
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok(next?)
    }

    fn run_exists_direct_one(
        &mut self,
        (entry, exists): (
            &super::super::compiled::CompiledAction<'ast, 'src>,
            &super::super::compiled::ExistsDirect<'ast, 'src>,
        ),
        iter_scope: &mut Scope<'ast, 'src>,
        elem: diodor_values::Value,
        current_slots: Option<&[Option<diodor_values::Value>]>,
        updates: &mut Vec<(usize, diodor_values::Value)>,
        charge_step: bool,
    ) -> SearchResult<B> {
        iter_scope.set_one_value(exists.bound_name, elem);
        updates.clear();
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context: Context::new(self.context.environment, self.context.current()),
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let outcome = (if charge_step {
            run.spend(1, entry.action.span)
        } else {
            Ok(())
        })
        .and_then(|()| {
            run_direct_ops(
                &mut run,
                &exists.ops,
                current_slots,
                iter_scope,
                entry.depth + 2,
                updates,
                true,
            )
        });
        self.remaining = run.remaining;
        if self.evaluator.effects.len() > effect_start {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        if outcome? {
            let next_state = self.context.current().clone_with_updates(updates);
            self.emit(Event::Candidate(Candidate {
                phase: Phase::Next,
                state: &next_state,
                complete: true,
                action: self.action,
            }))?;
        }
        Ok(())
    }
}
