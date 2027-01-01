use diodor_syntax::Expr;

use crate::builtins::Builtin;
use crate::environment::{Scope, Target};
use crate::error::{At as _, Result as EvalResult};
use crate::{BindingCacheSlot, Context, ErrorKind, EvalError, Evaluator, Run, ValueFrame, View};

pub(super) fn apply_outer_unchanged(
    slots: &[usize],
    context: Context<'_, '_, '_>,
    state: &mut ValueFrame,
    native: diodor_values::Native<'_>,
) -> Option<bool> {
    if slots.is_empty() {
        return Some(true);
    }
    let current_in_schema;
    let cur = if let Some(c) = context.current().compact_slots() {
        c
    } else {
        current_in_schema = context.current().in_schema(&context.environment.variables);
        current_in_schema.compact_slots()?
    };
    let dst = state.compact_slots_mut()?;
    for &slot in slots {
        let cur_val = cur.get(slot)?.as_ref()?;
        if let Some(existing) = dst.get(slot)?.as_ref() {
            if !native.eq(existing, cur_val).ok()? {
                return Some(false);
            }
        } else {
            dst[slot] = Some(cur_val.clone());
        }
    }
    Some(true)
}

#[inline]
pub(super) fn try_run_direct_fast(
    ops: &[super::super::compiled::DirectOp<'_, '_>],
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> Result<bool, usize> {
    for (idx, op) in ops.iter().enumerate() {
        if !try_run_direct_fast_op(op, slots, native, caches, updates).map_err(|()| idx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
fn try_run_direct_union_fast(
    slot: usize,
    fast: &super::super::compiled_fast::FastRhs,
    cache_id: u64,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> Result<bool, ()> {
    let set = slots.get(slot).and_then(Option::as_ref).ok_or(())?;
    if let Some(hit) =
        super::super::compiled_fast::lookup_union_singleton_cache_in(caches, cache_id, set)
    {
        updates.push((slot, hit));
        return Ok(true);
    }
    let item =
        super::super::compiled_fast::eval_fast_rhs_in(fast, slots, native, caches).ok_or(())?;
    let next_set = super::super::compiled_fast::eval_union_singleton_miss_in(
        caches, cache_id, set, item, native,
    )
    .ok_or(())?;
    updates.push((slot, next_set));
    Ok(true)
}

#[inline]
pub(super) fn try_run_direct_fast_op(
    op: &super::super::compiled::DirectOp<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> Result<bool, ()> {
    match op {
        super::super::compiled::DirectOp::Guard(guard) => {
            super::super::compiled_fast::eval_fast_guard(&guard.kind, slots, native).ok_or(())
        }
        super::super::compiled::DirectOp::Assign {
            slot,
            fast,
            reads_primed,
            ..
        } => {
            if *reads_primed {
                return Err(());
            }
            let val = super::super::compiled_fast::eval_fast_rhs_in(fast, slots, native, caches)
                .ok_or(())?;
            updates.push((*slot, val));
            Ok(true)
        }
        super::super::compiled::DirectOp::UnionSingleton {
            slot,
            fast,
            cache_id,
            ..
        } => try_run_direct_union_fast(*slot, fast, *cache_id, slots, native, caches, updates),
        super::super::compiled::DirectOp::Let(let_op) => {
            if let_op.reads_primed {
                return Err(());
            }
            let saved_len = updates.len();
            if let Ok(ok) = try_run_direct_fast(&let_op.ops, slots, native, caches, updates) {
                Ok(ok)
            } else {
                updates.truncate(saved_len);
                Err(())
            }
        }
        super::super::compiled::DirectOp::If(if_op) => {
            if if_op.reads_primed {
                return Err(());
            }
            try_run_direct_if(if_op, slots, native, caches, updates)
        }
        super::super::compiled::DirectOp::Case(case_op) => {
            try_run_direct_case(case_op, slots, native, caches, updates)
        }
        super::super::compiled::DirectOp::Call(_)
        | super::super::compiled::DirectOp::ExistsCount { .. }
        | super::super::compiled::DirectOp::WitnessCount(_)
        | super::super::compiled::DirectOp::OrCount { .. } => Err(()),
    }
}

#[inline]
pub(super) fn try_run_direct_case(
    case_op: &super::super::compiled::DirectCase<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> Result<bool, ()> {
    for arm in &case_op.arms {
        let cond = super::super::compiled_fast::eval_fast_guard(&arm.condition.kind, slots, native)
            .ok_or(())?;
        if cond {
            let saved_len = updates.len();
            return if let Ok(passed) = try_run_direct_fast(&arm.ops, slots, native, caches, updates)
            {
                Ok(passed)
            } else {
                updates.truncate(saved_len);
                Err(())
            };
        }
    }
    let other_ops = case_op.other.as_deref().ok_or(())?;
    let saved_len = updates.len();
    if let Ok(passed) = try_run_direct_fast(other_ops, slots, native, caches, updates) {
        Ok(passed)
    } else {
        updates.truncate(saved_len);
        Err(())
    }
}

#[inline]
pub(super) fn try_run_direct_if(
    if_op: &super::super::compiled::DirectIf<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> Result<bool, ()> {
    let cond = super::super::compiled_fast::eval_fast_guard(&if_op.condition.kind, slots, native)
        .ok_or(())?;
    let branch = if cond {
        &if_op.then_ops
    } else {
        &if_op.else_ops
    };
    let saved_len = updates.len();
    if let Ok(passed) = try_run_direct_fast(branch, slots, native, caches, updates) {
        Ok(passed)
    } else {
        updates.truncate(saved_len);
        Err(())
    }
}

pub(super) fn eval_direct_assign<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    (rhs, fast, reads_primed): (
        &'ast Expr<'src>,
        &super::super::compiled_fast::FastRhs,
        bool,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &[(usize, diodor_values::Value)],
) -> EvalResult<diodor_values::Value> {
    if reads_primed {
        return eval_direct_primed_rhs(run, rhs, view, updates);
    }
    let native = run.evaluator.native;
    if let Some(val) = current_slots
        .and_then(|slots| super::super::compiled_fast::eval_fast_rhs(fast, slots, native))
    {
        return Ok(val);
    }
    run.variable_value(rhs, view)
}

pub(super) fn eval_direct_primed_rhs<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    rhs: &'ast Expr<'src>,
    view: View<'_, 'ast, 'src>,
    updates: &[(usize, diodor_values::Value)],
) -> EvalResult<diodor_values::Value> {
    let mut next_frame = ValueFrame::new().in_schema(&run.context.environment.variables);
    if let Some(slots) = next_frame.compact_slots_mut() {
        for (slot, val) in updates {
            slots[*slot] = Some(val.clone());
        }
    }
    let mut primed_run = Run {
        evaluator: run.evaluator,
        context: Context::new(run.context.environment, run.context.current())
            .with_next(&next_frame),
        remaining: run.remaining,
        relation_context: run.relation_context,
        cache_policy: run.cache_policy,
        values: BindingCacheSlot::Borrowed(run.values.as_mut()),
    };
    let result = primed_run.variable_value(rhs, view);
    run.remaining = primed_run.remaining;
    result
}

pub(super) fn run_direct_union_singleton<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    (slot, elem, fast, cache_id): (
        usize,
        &'ast Expr<'src>,
        &super::super::compiled_fast::FastRhs,
        u64,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> EvalResult<()> {
    let set = current_slots
        .and_then(|s| s.get(slot))
        .and_then(Option::as_ref)
        .ok_or_else(|| EvalError::new(elem.span, ErrorKind::Unsupported("missing state slot")))?;
    if let Some(hit) = super::super::compiled_fast::lookup_union_singleton_cache(cache_id, set) {
        updates.push((slot, hit));
        return Ok(());
    }
    let item = eval_direct_assign(run, (elem, fast, false), current_slots, view, updates)?;
    let next_set = if let Some(u) = super::super::compiled_fast::eval_union_singleton_cached(
        cache_id,
        set,
        item.clone(),
        run.evaluator.native,
    ) {
        u
    } else {
        let made = run.union_singleton(&set.clone().into(), item, elem.span, view.depth)?;
        run.stored_value(made, elem.span, view.depth)?
    };
    updates.push((slot, next_set));
    Ok(())
}

pub(super) fn run_direct_ops<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    ops: &[super::super::compiled::DirectOp<'ast, 'src>],
    current_slots: Option<&[Option<diodor_values::Value>]>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    dynamic_scope: bool,
) -> EvalResult<bool> {
    let view = View {
        scope: Some(scope),
        inline: None,
        primed: false,
        depth,
    };
    for op in ops {
        if !run_direct_op(run, op, current_slots, view, updates, dynamic_scope)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn run_direct_op<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    op: &super::super::compiled::DirectOp<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    dynamic_scope: bool,
) -> EvalResult<bool> {
    match op {
        super::super::compiled::DirectOp::Guard(guard) => {
            eval_direct_guard(run, guard, current_slots, view)
        }
        super::super::compiled::DirectOp::Assign {
            slot,
            rhs,
            fast,
            reads_primed,
        } => {
            let val = eval_direct_assign(
                run,
                (rhs, fast, *reads_primed),
                current_slots,
                view,
                updates,
            )?;
            updates.push((*slot, val));
            Ok(true)
        }
        super::super::compiled::DirectOp::UnionSingleton {
            slot,
            elem,
            fast,
            cache_id,
        } => {
            run_direct_union_singleton(
                run,
                (*slot, elem, fast, *cache_id),
                current_slots,
                view,
                updates,
            )?;
            Ok(true)
        }
        super::super::compiled::DirectOp::Let(let_op) => run_direct_let(
            run,
            let_op,
            current_slots,
            view.scope.unwrap_or(&let_op.scope),
            view.depth,
            updates,
            dynamic_scope,
        ),
        super::super::compiled::DirectOp::If(if_op) => {
            run_direct_if(run, if_op, current_slots, view, updates, dynamic_scope)
        }
        super::super::compiled::DirectOp::Case(case_op) => {
            run_direct_case(run, case_op, current_slots, view, updates, dynamic_scope)
        }
        super::super::compiled::DirectOp::Call(call_op) => {
            run_direct_call(run, call_op, current_slots, view, updates)
        }
        super::super::compiled::DirectOp::ExistsCount { .. }
        | super::super::compiled::DirectOp::WitnessCount(_)
        | super::super::compiled::DirectOp::OrCount { .. } => Ok(false),
    }
}

pub(super) fn run_direct_case<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    case_op: &super::super::compiled::DirectCase<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    dynamic_scope: bool,
) -> EvalResult<bool> {
    let Some(scope) = view.scope else {
        return Ok(false);
    };
    for arm in &case_op.arms {
        if eval_direct_guard(run, &arm.condition, current_slots, view)? {
            return run_direct_ops(
                run,
                &arm.ops,
                current_slots,
                scope,
                view.depth + 1,
                updates,
                dynamic_scope,
            );
        }
    }
    let Some(other_ops) = &case_op.other else {
        return Err(EvalError::new(case_op.span, ErrorKind::NoCaseArm));
    };
    run_direct_ops(
        run,
        other_ops,
        current_slots,
        scope,
        view.depth + 1,
        updates,
        dynamic_scope,
    )
}

pub(super) fn run_direct_call<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    call_op: &super::super::compiled::DirectCall<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> EvalResult<bool> {
    let closure = crate::OperatorClosure {
        target: Target::Builtin(Builtin::Print),
        scope: Scope::default(),
        local: None,
    };
    let call_scope =
        run.application_scope(&closure, call_op.parameters, call_op.arguments, view)?;
    let ok = run_direct_ops(
        run,
        &call_op.ops,
        current_slots,
        &call_scope,
        view.depth + 1,
        updates,
        true,
    )?;
    Ok(ok)
}

pub(super) fn run_direct_if<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    if_op: &super::super::compiled::DirectIf<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    dynamic_scope: bool,
) -> EvalResult<bool> {
    let passed = if if_op.reads_primed {
        eval_direct_primed_bool(run, if_op.condition.expr, view, updates)?
    } else {
        eval_direct_guard(run, &if_op.condition, current_slots, view)?
    };
    let branch = if passed {
        &if_op.then_ops
    } else {
        &if_op.else_ops
    };
    let Some(scope) = view.scope else {
        return Ok(false);
    };
    run_direct_ops(
        run,
        branch,
        current_slots,
        scope,
        view.depth + 1,
        updates,
        dynamic_scope,
    )
}

fn eval_direct_primed_bool<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    expr: &'ast Expr<'src>,
    view: View<'_, 'ast, 'src>,
    updates: &[(usize, diodor_values::Value)],
) -> EvalResult<bool> {
    let mut next_frame = ValueFrame::new().in_schema(&run.context.environment.variables);
    if let Some(slots) = next_frame.compact_slots_mut() {
        for (slot, val) in updates {
            slots[*slot] = Some(val.clone());
        }
    }
    let mut primed_run = Run {
        evaluator: run.evaluator,
        context: Context::new(run.context.environment, run.context.current())
            .with_next(&next_frame),
        remaining: run.remaining,
        relation_context: run.relation_context,
        cache_policy: run.cache_policy,
        values: BindingCacheSlot::Borrowed(run.values.as_mut()),
    };
    let result = primed_run.boolean(expr, view);
    run.remaining = primed_run.remaining;
    result
}

pub(super) fn run_direct_let<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    let_op: &super::super::compiled::DirectLet<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    scope: &Scope<'ast, 'src>,
    depth: usize,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    dynamic_scope: bool,
) -> EvalResult<bool> {
    let dynamic_let_scope;
    let let_scope = if dynamic_scope {
        dynamic_let_scope = scope.with_definitions(let_op.definitions);
        &dynamic_let_scope
    } else {
        &let_op.scope
    };
    let ok = run_direct_ops(
        run,
        &let_op.ops,
        current_slots,
        let_scope,
        depth + 1,
        updates,
        dynamic_scope,
    )?;
    run.values.clear();
    Ok(ok)
}

#[inline]
pub(super) fn eval_direct_guard<'ast, 'src>(
    run: &mut Run<'_, '_, '_, 'ast, 'src>,
    guard: &super::super::compiled_fast::CompiledGuard<'ast, 'src>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    view: View<'_, 'ast, 'src>,
) -> EvalResult<bool> {
    let native = run.evaluator.native;
    current_slots
        .and_then(|s| super::super::compiled_fast::eval_fast_guard(&guard.kind, s, native))
        .map_or_else(|| run.boolean(guard.expr, view), Ok)
}

pub(super) fn direct_subscript_changed<'ast, 'src>(
    native: diodor_values::Native<'_>,
    evaluator: &mut Evaluator<'_>,
    subscript: &'ast Expr<'src>,
    subscript_all_vars: bool,
    context: Context<'_, 'ast, 'src>,
    next_state: &ValueFrame,
) -> EvalResult<Option<bool>> {
    if subscript_all_vars
        && let (Some(sa), Some(sb)) = (
            context.current().compact_slots(),
            next_state.compact_slots(),
        )
        && sa.len() == sb.len()
    {
        for (a, b) in sa.iter().zip(sb.iter()) {
            let (Some(va), Some(vb)) = (a, b) else {
                return Ok(None);
            };
            if !va.same_representation(vb) && !native.eq(va, vb).at(subscript.span)? {
                return Ok(Some(true));
            }
        }
        return Ok(Some(false));
    }
    let before = evaluator.evaluate(subscript, context)?;
    let after = evaluator.evaluate(subscript, Context::new(context.environment, next_state))?;
    Ok(Some(!native.eq(&before, &after).at(subscript.span)?))
}
