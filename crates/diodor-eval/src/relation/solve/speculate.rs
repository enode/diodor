use std::ops::ControlFlow;

use diodor_syntax::{Expr, Span};

use super::super::{Action, Event, Relation};
use super::direct_exec::direct_subscript_changed;
use super::{Goal, Halt, Mode, Site, Solver};
use crate::error::Result as EvalResult;
use crate::{BindingCache, CachePolicy, Context, Evaluator, Run, ValueFrame, View};

impl<'ast, 'src> Solver<'_, '_, '_, 'ast, 'src, ()> {
    pub(in crate::relation) fn speculate(
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        goal: Goal<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
        enabled: bool,
    ) -> EvalResult<bool> {
        let mut callback = |_: Event<'_, '_>| ControlFlow::Break(());
        let binding_cache = if enabled {
            BindingCache::default()
        } else {
            std::mem::take(run.values.as_mut())
        };
        let mut solver = Solver {
            evaluator: run.evaluator,
            context: run.context,
            remaining: run.remaining,
            mode: if enabled {
                Mode::Enabled
            } else {
                Mode::Predicate
            },
            action: Action {
                name: "",
                enclosing: "",
                span,
                ordinal: 0,
            },
            next_ordinal: 0,
            choices: Vec::new(),
            binding_cache,
            stream_effects: false,
            cache_policy: run.cache_policy,
            assigns_later: false,
            callback: &mut callback,
        };
        let site = Site {
            scope: view.materialize_scope(),
            depth: view.depth,
            discover: None,
            enclosing: "",
        };
        let mut state = ValueFrame::new();
        if enabled {
            state = state.in_schema(&run.context.environment.variables);
        }
        let result = solver.search(goal, site, state);
        run.remaining = solver.remaining;
        if !enabled {
            *run.values.as_mut() = solver.binding_cache;
        }
        match result {
            Ok(()) => Ok(false),
            Err(Halt::Break(())) => Ok(true),
            Err(Halt::Error(error)) => Err(error),
        }
    }

    pub(in crate::relation) fn speculate_direct_witness(
        relation: &Relation<'_>,
        compiled: &super::super::CompiledNext<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        if !compiled.is_single_direct() {
            return Self::speculate_multi_direct_witness(
                relation,
                compiled,
                subscript,
                subscript_all_vars,
                context,
            );
        }
        if let Some(res) = try_speculate_direct_vm(
            relation,
            &compiled.actions[0],
            subscript,
            subscript_all_vars,
            context,
        ) {
            return res;
        }
        Self::speculate_direct_witness_fallback(
            relation,
            compiled,
            subscript,
            subscript_all_vars,
            context,
        )
    }

    fn speculate_direct_witness_fallback(
        relation: &Relation<'_>,
        compiled: &super::super::CompiledNext<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        let mut witness: Option<ValueFrame> = None;
        let mut callback = |event: Event<'_, '_>| match event {
            Event::Candidate(candidate) => {
                witness = Some(candidate.state.clone());
                ControlFlow::Break(())
            }
            Event::Effect(_) => ControlFlow::Continue(()),
        };
        let empty = ValueFrame::new();
        let next_ctx = context.with_next(&empty);
        let mut evaluator = relation.evaluator();
        let entry = &compiled.actions[0];
        let mut solver = Solver {
            remaining: evaluator.work_limit,
            evaluator: &mut evaluator,
            context: next_ctx,
            mode: Mode::Enabled,
            action: entry.action,
            next_ordinal: 0,
            choices: Vec::new(),
            binding_cache: BindingCache::default(),
            stream_effects: false,
            cache_policy: CachePolicy::LocalsAndActuals,
            assigns_later: false,
            callback: &mut callback,
        };
        let run_result = solver.run_compiled_actions(compiled);
        match run_result {
            Ok(()) => return Ok(super::super::eval::AngleWitness::Disabled),
            Err(Halt::Break(())) => {}
            Err(Halt::Error(error)) => return Err(error),
        }
        let Some(next_state) = witness else {
            return Ok(super::super::eval::AngleWitness::Disabled);
        };
        if next_state.same_representation(context.current()) {
            return Ok(super::super::eval::AngleWitness::Disabled);
        }
        match direct_subscript_changed(
            relation.native,
            &mut evaluator,
            subscript,
            subscript_all_vars,
            context,
            &next_state,
        )? {
            Some(true) => Ok(super::super::eval::AngleWitness::Unique(next_state)),
            Some(false) => Ok(super::super::eval::AngleWitness::Disabled),
            None => Ok(super::super::eval::AngleWitness::Enabled),
        }
    }

    fn classify_witness_targets(
        relation: &Relation<'_>,
        evaluator: &mut Evaluator<'_>,
        targets: Vec<ValueFrame>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        let mut changing = Vec::with_capacity(targets.len());
        for next_state in targets {
            match direct_subscript_changed(
                relation.native,
                evaluator,
                subscript,
                subscript_all_vars,
                context,
                &next_state,
            )? {
                Some(true) => changing.push(next_state),
                Some(false) => {}
                None => return Ok(super::super::eval::AngleWitness::Enabled),
            }
        }
        let mut iter = changing.into_iter();
        match (iter.next(), iter.next()) {
            (None, _) => Ok(super::super::eval::AngleWitness::Disabled),
            (Some(only), None) => Ok(super::super::eval::AngleWitness::Unique(only)),
            (Some(first), Some(second)) => {
                let mut all = Vec::with_capacity(2 + iter.len());
                all.push(first);
                all.push(second);
                all.extend(iter);
                Ok(super::super::eval::AngleWitness::Small(all))
            }
        }
    }

    fn speculate_multi_direct_witness(
        relation: &Relation<'_>,
        compiled: &super::super::CompiledNext<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        const SMALL_WITNESS_CAP: usize = 4;
        if let Some(res) = try_speculate_multi_vm(
            relation,
            compiled,
            subscript,
            subscript_all_vars,
            context,
            SMALL_WITNESS_CAP,
        ) {
            return res;
        }
        Self::speculate_multi_direct_witness_fallback(
            relation,
            compiled,
            subscript,
            subscript_all_vars,
            context,
            SMALL_WITNESS_CAP,
        )
    }

    fn speculate_multi_direct_witness_fallback(
        relation: &Relation<'_>,
        compiled: &super::super::CompiledNext<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        subscript_all_vars: bool,
        context: Context<'_, 'ast, 'src>,
        small_witness_cap: usize,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        let current = context.current();
        let env = context.environment;
        let mut targets: Vec<ValueFrame> = Vec::new();
        let mut overflow = false;
        let mut callback = |event: Event<'_, '_>| match event {
            Event::Candidate(candidate) => {
                if candidate.state.same_representation(current) {
                    return ControlFlow::Continue(());
                }
                if !candidate.state.is_complete_for(env) || targets.len() >= small_witness_cap {
                    overflow = true;
                    return ControlFlow::Break(());
                }
                targets.push(candidate.state.clone());
                ControlFlow::Continue(())
            }
            Event::Effect(_) => {
                overflow = true;
                ControlFlow::Continue(())
            }
        };
        let empty = ValueFrame::new();
        let next_ctx = context.with_next(&empty);
        let mut evaluator = relation.evaluator();
        let entry = &compiled.actions[0];
        let mut solver = Solver {
            remaining: evaluator.work_limit,
            evaluator: &mut evaluator,
            context: next_ctx,
            mode: Mode::Enabled,
            action: entry.action,
            next_ordinal: 0,
            choices: Vec::new(),
            binding_cache: BindingCache::default(),
            stream_effects: false,
            cache_policy: CachePolicy::LocalsAndActuals,
            assigns_later: false,
            callback: &mut callback,
        };
        match solver.run_compiled_actions(compiled) {
            Ok(()) | Err(Halt::Break(())) => {}
            Err(Halt::Error(error)) => return Err(error),
        }
        if overflow {
            return Ok(super::super::eval::AngleWitness::Enabled);
        }
        Self::classify_witness_targets(
            relation,
            &mut evaluator,
            targets,
            subscript,
            subscript_all_vars,
            context,
        )
    }

    pub(in crate::relation) fn speculate_witness(
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        goal: Goal<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> EvalResult<super::super::eval::AngleWitness> {
        let mut witness: Option<ValueFrame> = None;
        let mut callback = |event: Event<'_, '_>| match event {
            Event::Candidate(candidate) => {
                witness = Some(candidate.state.clone());
                ControlFlow::Break(())
            }
            Event::Effect(_) => ControlFlow::Continue(()),
        };
        let mut solver = Solver {
            evaluator: run.evaluator,
            context: run.context,
            remaining: run.remaining,
            mode: Mode::Enabled,
            action: Action {
                name: "",
                enclosing: "",
                span,
                ordinal: 0,
            },
            next_ordinal: 0,
            choices: Vec::new(),
            binding_cache: BindingCache::default(),
            stream_effects: false,
            cache_policy: run.cache_policy,
            assigns_later: false,
            callback: &mut callback,
        };
        let site = Site {
            scope: view.materialize_scope(),
            depth: view.depth,
            discover: None,
            enclosing: "",
        };
        let state = ValueFrame::new().in_schema(&run.context.environment.variables);
        let result = solver.search(goal, site, state);
        let deterministic = solver.choices.is_empty();
        run.remaining = solver.remaining;
        match result {
            Ok(()) => Ok(super::super::eval::AngleWitness::Disabled),
            Err(Halt::Break(())) => {
                if deterministic
                    && let Some(frame) = witness
                    && frame.is_complete_for(run.context.environment)
                {
                    Ok(super::super::eval::AngleWitness::Unique(frame))
                } else {
                    Ok(super::super::eval::AngleWitness::Enabled)
                }
            }
            Err(Halt::Error(error)) => Err(error),
        }
    }
}

fn delta_changes_any_slot(
    cur_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    native: diodor_values::Native<'_>,
) -> Option<bool> {
    let mut changed = false;
    for (slot, val) in updates {
        let cur = cur_slots.get(*slot)?.as_ref()?;
        if val.same_representation(cur) {
            continue;
        }
        if !native.eq(val, cur).ok()? {
            changed = true;
        }
    }
    Some(changed)
}

fn apply_delta_frame(
    current: &ValueFrame,
    updates: &[(usize, diodor_values::Value)],
) -> Option<ValueFrame> {
    let mut next_state = current.clone();
    let slots = next_state.compact_slots_mut()?;
    for (slot, val) in updates {
        *slots.get_mut(*slot)? = Some(val.clone());
    }
    Some(next_state)
}

fn try_speculate_direct_vm<'ast, 'src>(
    relation: &Relation<'_>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    subscript: &'ast Expr<'src>,
    subscript_all_vars: bool,
    context: Context<'_, 'ast, 'src>,
) -> Option<EvalResult<super::super::eval::AngleWitness>> {
    if crate::vm::vm_mode() != crate::vm::VmMode::On || !entry.outer_unchanged.is_empty() {
        return None;
    }
    let super::super::compiled::CompiledBody::Direct {
        vm: Some(vm_act), ..
    } = &entry.body
    else {
        return None;
    };
    let cur_slots = context.current().compact_slots()?;
    let mut updates = Vec::new();
    let count = crate::vm::eval_direct_action(vm_act, cur_slots, relation.native, &mut updates)?;
    if count == 0 {
        return Some(Ok(super::super::eval::AngleWitness::Disabled));
    }
    if subscript_all_vars {
        let changed = delta_changes_any_slot(cur_slots, &updates, relation.native)?;
        if !changed {
            return Some(Ok(super::super::eval::AngleWitness::Disabled));
        }
        let next_state = apply_delta_frame(context.current(), &updates)?;
        return Some(Ok(super::super::eval::AngleWitness::Unique(next_state)));
    }
    let next_state = apply_delta_frame(context.current(), &updates)?;
    if next_state.same_representation(context.current()) {
        return Some(Ok(super::super::eval::AngleWitness::Disabled));
    }
    let mut evaluator = relation.evaluator();
    Some(
        direct_subscript_changed(
            relation.native,
            &mut evaluator,
            subscript,
            false,
            context,
            &next_state,
        )
        .map(|opt| match opt {
            Some(true) => super::super::eval::AngleWitness::Unique(next_state),
            Some(false) => super::super::eval::AngleWitness::Disabled,
            None => super::super::eval::AngleWitness::Enabled,
        }),
    )
}

type MultiVmBufs<'a> = (
    &'a mut Vec<(usize, diodor_values::Value)>,
    &'a mut Vec<(usize, usize)>,
);

fn try_speculate_multi_vm<'ast, 'src>(
    relation: &Relation<'_>,
    compiled: &super::super::CompiledNext<'ast, 'src>,
    subscript: &'ast Expr<'src>,
    subscript_all_vars: bool,
    context: Context<'_, 'ast, 'src>,
    cap: usize,
) -> Option<EvalResult<super::super::eval::AngleWitness>> {
    if crate::vm::vm_mode() != crate::vm::VmMode::On || compiled.actions.is_empty() {
        return None;
    }
    let cur_slots = context.current().compact_slots()?;
    let (mut updates, mut ranges) = super::vm_bridge::take_vm_multi_buf();
    let mut direct_updates = Vec::new();
    let mut targets = Vec::new();
    let mut overflow = false;
    let all_ok = crate::worker_caches::with(|caches| {
        let Ok(mut scratch) = caches.vm_scratch.try_borrow_mut() else {
            return false;
        };
        for entry in &compiled.actions {
            if !eval_speculate_entry_vm(
                relation,
                entry,
                (caches, &mut scratch),
                (&mut direct_updates, (&mut updates, &mut ranges)),
                (subscript_all_vars, cap),
                (context, cur_slots),
                (&mut targets, &mut overflow),
            ) {
                return false;
            }
            if overflow {
                return true;
            }
        }
        true
    });
    super::vm_bridge::put_vm_multi_buf(updates, ranges);
    if !all_ok {
        return None;
    }
    if overflow {
        return Some(Ok(super::super::eval::AngleWitness::Enabled));
    }
    if subscript_all_vars {
        return Some(Ok(classify_all_vars_targets(targets)));
    }
    let mut evaluator = relation.evaluator();
    Some(Solver::classify_witness_targets(
        relation,
        &mut evaluator,
        targets,
        subscript,
        false,
        context,
    ))
}

fn classify_all_vars_targets(targets: Vec<ValueFrame>) -> super::super::eval::AngleWitness {
    let mut iter = targets.into_iter();
    match (iter.next(), iter.next()) {
        (None, _) => super::super::eval::AngleWitness::Disabled,
        (Some(only), None) => super::super::eval::AngleWitness::Unique(only),
        (Some(first), Some(second)) => {
            let mut all = Vec::with_capacity(2 + iter.len());
            all.push(first);
            all.push(second);
            all.extend(iter);
            super::super::eval::AngleWitness::Small(all)
        }
    }
}

fn eval_speculate_leading_guard(
    relation: &Relation<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    cur_slots: &[Option<diodor_values::Value>],
    scratch: &mut crate::vm::value::VmScratch,
) -> Option<bool> {
    let Some(guard) = &entry.leading_guard else {
        return Some(true);
    };
    super::super::compiled_fast::eval_fast_guard(&guard.kind, cur_slots, relation.native).or_else(
        || {
            entry.leading_guard_vm.as_ref().and_then(|prog| {
                crate::vm::eval_bool_in(
                    prog,
                    cur_slots,
                    None,
                    relation.native,
                    crate::vm::VmMode::On,
                    scratch,
                )
            })
        },
    )
}

fn eval_speculate_entry_vm(
    relation: &Relation<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    (caches, scratch): (
        &crate::worker_caches::WorkerCaches,
        &mut crate::vm::value::VmScratch,
    ),
    (direct_updates, multi_bufs): (&mut Vec<(usize, diodor_values::Value)>, MultiVmBufs<'_>),
    (subscript_all_vars, cap): (bool, usize),
    (context, cur_slots): (Context<'_, '_, '_>, &[Option<diodor_values::Value>]),
    (targets, overflow): (&mut Vec<ValueFrame>, &mut bool),
) -> bool {
    if !entry.outer_unchanged.is_empty() {
        return false;
    }
    match eval_speculate_leading_guard(relation, entry, cur_slots, scratch) {
        Some(false) => return true,
        Some(true) => {}
        None => return false,
    }
    let multi = match &entry.body {
        super::super::compiled::CompiledBody::Direct {
            vm: Some(vm_act), ..
        } => {
            direct_updates.clear();
            let Some(count) = crate::vm::eval_direct_action_in(
                vm_act,
                cur_slots,
                false,
                relation.native,
                crate::vm::VmMode::On,
                scratch,
                direct_updates,
            ) else {
                return false;
            };
            if count > 0
                && !push_multi_vm_slice(
                    relation,
                    direct_updates,
                    (subscript_all_vars, cap),
                    (context, cur_slots),
                    targets,
                )
            {
                *overflow = true;
            }
            return true;
        }
        super::super::compiled::CompiledBody::ExistsDirect(ed) => ed.vm_multi.as_ref(),
        super::super::compiled::CompiledBody::Solver(_) => entry.solver_multi_vm.as_ref(),
        super::super::compiled::CompiledBody::Direct { vm: None, .. } => None,
    };
    multi.is_some_and(|m| {
        eval_multi_vm_disjunct(
            relation,
            m,
            (caches, scratch),
            multi_bufs,
            (subscript_all_vars, cap),
            (context, cur_slots),
            (targets, overflow),
        )
    })
}

fn eval_multi_vm_disjunct(
    relation: &Relation<'_>,
    multi: &crate::vm::VmMultiAction,
    (caches, scratch): (
        &crate::worker_caches::WorkerCaches,
        &mut crate::vm::value::VmScratch,
    ),
    (updates, ranges): MultiVmBufs<'_>,
    (subscript_all_vars, cap): (bool, usize),
    (context, cur_slots): (Context<'_, '_, '_>, &[Option<diodor_values::Value>]),
    (targets, overflow): (&mut Vec<ValueFrame>, &mut bool),
) -> bool {
    updates.clear();
    ranges.clear();
    let outcome = crate::vm::eval_multi_action_in(
        multi,
        cur_slots,
        relation.native,
        crate::vm::VmMode::On,
        caches,
        scratch,
        (updates, ranges),
    );
    match outcome {
        None => false,
        Some(crate::vm::MultiEvalOutcome::Cached(None)) => true,
        Some(crate::vm::MultiEvalOutcome::Cached(Some((u, r)))) => {
            for &(start, end) in r.iter() {
                if !push_multi_vm_slice(
                    relation,
                    &u[start..end],
                    (subscript_all_vars, cap),
                    (context, cur_slots),
                    targets,
                ) {
                    *overflow = true;
                    return true;
                }
            }
            true
        }
        Some(crate::vm::MultiEvalOutcome::Fresh) => {
            for &(start, end) in ranges.iter() {
                if !push_multi_vm_slice(
                    relation,
                    &updates[start..end],
                    (subscript_all_vars, cap),
                    (context, cur_slots),
                    targets,
                ) {
                    *overflow = true;
                    return true;
                }
            }
            true
        }
    }
}

/// Returns `false` if witness collection overflowed `cap` or could not classify
/// a delta without falling back to `AngleWitness::Enabled`.
fn push_multi_vm_slice(
    relation: &Relation<'_>,
    slice: &[(usize, diodor_values::Value)],
    (subscript_all_vars, cap): (bool, usize),
    (context, cur_slots): (Context<'_, '_, '_>, &[Option<diodor_values::Value>]),
    targets: &mut Vec<ValueFrame>,
) -> bool {
    if subscript_all_vars {
        match delta_changes_any_slot(cur_slots, slice, relation.native) {
            Some(false) => return true,
            Some(true) => {}
            None => return false,
        }
    }
    if targets.len() >= cap {
        return false;
    }
    let Some(next_state) = apply_delta_frame(context.current(), slice) else {
        return false;
    };
    if !subscript_all_vars && next_state.same_representation(context.current()) {
        return true;
    }
    targets.push(next_state);
    true
}
