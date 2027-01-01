use diodor_syntax::{Binder, Bound, Expr, Span};
use diodor_values::Enumeration;

use std::ops::ControlFlow;

use super::super::{Effect, Event};
use super::delta::{DeltaKernel, DeltaRunState, record_direct_event_state};
use super::direct_exec::{apply_outer_unchanged, run_direct_ops};
use super::vm_bridge::{VmActionCheck, VmExistsStep, try_exists_vm_delta, try_run_multi_vm_delta};
use super::{Goal, Halt, Mode, SearchResult, Site, Solver};
use crate::compounds::{Deferred, ProductCursor, SetCursor};
use crate::environment::{Binding, Datum, Scope};
use crate::error::Result as EvalResult;
use crate::{BindingCacheSlot, CachePolicy, Context, Run, ValueFrame, View};

pub(super) fn build_exists_iter_scope<'ast, 'src>(
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    exists: &super::super::compiled::ExistsDirect<'ast, 'src>,
) -> Scope<'ast, 'src> {
    let base_scope = if exists.global_body {
        Scope::default()
    } else {
        entry.scope.clone()
    };
    base_scope.extend_one(
        exists.bound_name,
        Binding::Value(diodor_values::Value::bool(false)),
    )
}

pub(super) fn run_exists_direct_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    if let (Some(multi), Some(slots)) = (&exists.vm_multi, current_slots)
        && let Some(check_states) = try_run_multi_vm_delta(
            kernel,
            multi,
            entry.action,
            slots,
            state.native,
            delta_callback,
        )?
    {
        let Some(vm_states) = check_states else {
            return Ok(());
        };
        return run_exists_direct_vm_check(
            state,
            context,
            (entry, exists, next_raw, base_state),
            (slots, current_slots, &vm_states),
            kernel,
            delta_callback,
        );
    }
    if exists.has_repeat {
        let base =
            base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
        return run_solver_fallback_delta(
            state,
            context,
            entry,
            exists.fallback,
            base.clone(),
            delta_callback,
        );
    }
    run_exists_direct_delta_loop(
        state,
        context,
        (entry, exists),
        current_slots,
        kernel,
        delta_callback,
    )
}

type ExistsVmCheckArgs<'a> = (
    &'a [Option<diodor_values::Value>],
    Option<&'a [Option<diodor_values::Value>]>,
    &'a [Vec<Option<diodor_values::Value>>],
);

fn run_exists_direct_vm_check<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    (slots, current_slots, vm_states): ExistsVmCheckArgs<'_>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut ref_states = Vec::new();
    let mut observe = |event: super::super::DirectEvent<'_, 'src>| {
        record_direct_event_state(&event, slots, &mut ref_states);
        delta_callback(event)
    };
    let out = if exists.has_repeat {
        let base =
            base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
        run_solver_fallback_delta(
            state,
            context,
            entry,
            exists.fallback,
            base.clone(),
            &mut observe,
        )
    } else {
        run_exists_direct_delta_loop(
            state,
            context,
            (entry, exists),
            current_slots,
            kernel,
            &mut observe,
        )
    };
    if out.is_ok() {
        crate::vm::check_parity_multi_states("exists_multi_vm", vm_states, &ref_states);
    }
    out
}

pub(super) fn run_exists_direct_delta_loop<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut iter_scope: Option<Scope<'ast, 'src>> = None;
    match &exists.domain {
        super::super::compiled::ExistsDomain::Static(values) => {
            for elem in values.iter() {
                let VmExistsStep::Fallback(vm_check) = try_exists_vm_delta(
                    kernel,
                    (exists, entry.action),
                    (&mut state.remaining, true),
                    current_slots,
                    &[elem],
                    state.native,
                    delta_callback,
                )?
                else {
                    continue;
                };
                let scope =
                    iter_scope.get_or_insert_with(|| build_exists_iter_scope(entry, exists));
                run_exists_direct_delta_one(
                    state,
                    context,
                    (entry, exists),
                    (scope, elem.clone(), true),
                    (current_slots, kernel.updates),
                    vm_check,
                    delta_callback,
                )?;
            }
        }
        super::super::compiled::ExistsDomain::Dynamic { expr, span } => run_exists_dynamic_delta(
            state,
            context,
            (entry, exists, expr, *span),
            &mut iter_scope,
            current_slots,
            kernel,
            delta_callback,
        )?,
        super::super::compiled::ExistsDomain::Multi {
            bounds,
            bound_names,
        } => run_exists_multi_delta(
            state,
            context,
            (entry, exists, bounds, bound_names),
            current_slots,
            kernel,
            delta_callback,
        )?,
    }
    Ok(())
}

pub(super) fn run_exists_dynamic_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists, expr, span): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
        &'ast Expr<'src>,
        Span,
    ),
    iter_scope: &mut Option<Scope<'ast, 'src>>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut cursor = open_exists_cursor_delta(state, context, (entry, expr, span), delta_callback)?;
    while let Some(elem) = next_exists_elem_delta(state, context, &mut cursor, delta_callback)? {
        let VmExistsStep::Fallback(vm_check) = try_exists_vm_delta(
            kernel,
            (exists, entry.action),
            (&mut state.remaining, false),
            current_slots,
            &[&elem],
            state.native,
            delta_callback,
        )?
        else {
            continue;
        };
        let scope = iter_scope.get_or_insert_with(|| build_exists_iter_scope(entry, exists));
        run_exists_direct_delta_one(
            state,
            context,
            (entry, exists),
            (scope, elem, false),
            (current_slots, kernel.updates),
            vm_check,
            delta_callback,
        )?;
    }
    Ok(())
}

pub(super) fn run_exists_multi_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists, bounds, bound_names): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
        &'ast [Bound<'src>],
        &[&'src str],
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut product = open_exists_product_delta(state, context, (entry, bounds), delta_callback)?;
    while let Some(row) = next_exists_product_delta(state, context, &mut product, delta_callback)? {
        let vm_check = if !row.is_empty() && row.len() <= 8 {
            let mut refs = [&row[0]; 8];
            for (dst, val) in refs.iter_mut().zip(row.iter()) {
                *dst = val;
            }
            match try_exists_vm_delta(
                kernel,
                (exists, entry.action),
                (&mut state.remaining, false),
                current_slots,
                &refs[..row.len()],
                state.native,
                delta_callback,
            )? {
                VmExistsStep::Handled => continue,
                VmExistsStep::Fallback(check) => check,
            }
        } else {
            None
        };
        let row_scope = entry.scope.extend(
            bound_names
                .iter()
                .copied()
                .zip(row.into_iter().map(Binding::Value)),
        );
        run_exists_direct_delta_scope(
            state,
            context,
            (entry, exists),
            (&row_scope, false),
            (current_slots, kernel.updates),
            vm_check,
            delta_callback,
        )?;
    }
    Ok(())
}

pub(super) fn build_exists_product<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    bounds: &'ast [Bound<'src>],
    view: View<'_, 'ast, 'src>,
) -> EvalResult<ProductCursor<'ast, 'src>> {
    let mut columns = Vec::new();
    for bound in bounds {
        run.spend(1, bound.span)?;
        let mut value = run.eval(&bound.domain, view)?;
        if let Datum::Deferred(set) = &value
            && matches!(set.as_ref(), Deferred::Map { .. })
        {
            value = run.force_set(set, bound.domain.span, view.depth)?.into();
        }
        let cursor = SetCursor::new(
            run,
            &value,
            Enumeration::Bindings,
            bound.domain.span,
            view.depth,
        )?
        .with_record_binding_order();
        if let Binder::Names(names) = &bound.binder {
            columns.extend(std::iter::repeat_n(cursor, names.len()));
        }
    }
    Ok(ProductCursor::new(columns, true))
}

pub(super) fn open_exists_product_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, bounds): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &'ast [Bound<'src>],
    ),
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<ProductCursor<'ast, 'src>, Halt<B>> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
    };
    let view = View {
        scope: Some(&entry.scope),
        inline: None,
        primed: false,
        depth: entry.depth + 1,
    };
    let res = build_exists_product(&mut run, bounds, view);
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok(res?)
}

pub(super) fn next_exists_product_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    product: &mut ProductCursor<'ast, 'src>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<Option<Vec<diodor_values::Value>>, Halt<B>> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
    };
    let next = product
        .next(&mut run, |_, _| Ok(()))
        .map(|row| row.map(<[diodor_values::Value]>::to_vec));
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok(next?)
}

pub(super) fn run_exists_direct_delta_scope<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
    ),
    (iter_scope, charge_step): (&Scope<'ast, 'src>, bool),
    (current_slots, updates): DirectSlotBuf<'_>,
    vm_check: VmActionCheck,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    updates.clear();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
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
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    let passed = outcome?;
    if let Some((vm_p, vm_u)) = vm_check {
        crate::vm::check_parity_updates("exists_multi_delta", vm_p, &vm_u, passed, updates);
    }
    if passed
        && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
            updates,
            action: entry.action,
        })
    {
        return Err(Halt::Break(val));
    }
    Ok(())
}

pub(super) fn open_exists_cursor_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, expr, span): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &'ast Expr<'src>,
        Span,
    ),
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<SetCursor<'ast, 'src>, Halt<B>> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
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
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok(cursor_res?)
}

pub(super) fn next_exists_elem_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    cursor: &mut SetCursor<'ast, 'src>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<Option<diodor_values::Value>, Halt<B>> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
    };
    let next = cursor.next(&mut run);
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    Ok(next?)
}

pub(super) type DirectSlotBuf<'a> = (
    Option<&'a [Option<diodor_values::Value>]>,
    &'a mut Vec<(usize, diodor_values::Value)>,
);

pub(super) fn run_exists_direct_delta_one<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, exists): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        &super::super::compiled::ExistsDirect<'ast, 'src>,
    ),
    (iter_scope, elem, charge_step): (&mut Scope<'ast, 'src>, diodor_values::Value, bool),
    (current_slots, updates): DirectSlotBuf<'_>,
    vm_check: VmActionCheck,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    iter_scope.set_one_value(exists.bound_name, elem);
    updates.clear();
    let effect_start = evaluator.effects.len();
    let mut run = Run {
        evaluator,
        context: context.without_next(),
        remaining: *remaining,
        relation_context: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        values: BindingCacheSlot::Borrowed(binding_cache),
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
    *remaining = run.remaining;
    if evaluator.effects.len() > effect_start {
        for output in evaluator.effects.split_off(effect_start) {
            if let ControlFlow::Break(val) =
                delta_callback(super::super::DirectEvent::Effect(Effect::Output(&output)))
            {
                return Err(Halt::Break(val));
            }
        }
    }
    let passed = outcome?;
    if let Some((vm_p, vm_u)) = vm_check {
        crate::vm::check_parity_updates("exists_direct_delta", vm_p, &vm_u, passed, updates);
    }
    if passed
        && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
            updates,
            action: entry.action,
        })
    {
        return Err(Halt::Break(val));
    }
    Ok(())
}

pub(super) fn run_solver_fallback_delta<'ast, 'src, B>(
    state: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    entry: &super::super::compiled::CompiledAction<'ast, 'src>,
    goal: Goal<'ast, 'src>,
    base_state: ValueFrame,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let (evaluator, remaining, binding_cache) = state.materialize();
    let mut bridged = |event: Event<'_, 'src>| match event {
        Event::Candidate(c) => delta_callback(super::super::DirectEvent::Candidate(c)),
        Event::Effect(e) => delta_callback(super::super::DirectEvent::Effect(e)),
    };
    let mut solver = Solver {
        remaining: *remaining,
        evaluator,
        context,
        mode: Mode::Next,
        action: entry.action,
        next_ordinal: 0,
        choices: Vec::with_capacity(4),
        binding_cache: std::mem::take(binding_cache),
        stream_effects: true,
        cache_policy: CachePolicy::LocalsAndActuals,
        assigns_later: entry.unchanged_later,
        callback: &mut bridged,
    };
    let site = Site {
        scope: entry.scope.clone(),
        depth: entry.depth,
        discover: None,
        enclosing: entry.action.enclosing,
    };
    solver.forget_candidate();
    let mut state = base_state;
    if apply_outer_unchanged(
        &entry.outer_unchanged,
        context,
        &mut state,
        solver.evaluator.native,
    ) == Some(false)
    {
        *remaining = solver.remaining;
        *binding_cache = solver.binding_cache;
        return Ok(());
    }
    let res = solver.search(goal, site, state);
    *remaining = solver.remaining;
    *binding_cache = solver.binding_cache;
    res
}
