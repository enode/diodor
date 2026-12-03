use diodor_eval::{Context, Evaluator};
use diodor_model::DeclarationId;
use diodor_syntax::Expr;
use diodor_values::Native;

use crate::invariant_plan::CheckKind;

use super::next_fast::FastProvider;
use super::{ConfiguredProvider, Emit, Result, State, evaluation};

type StateSlotCtx<'a> = (
    &'a State,
    Option<&'a [Option<diodor_values::Value>]>,
    &'a [Option<diodor_values::Value>],
);

pub(super) fn eval_expr_with_vm<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    (owner, expr, fast, vm): (
        DeclarationId,
        &'m Expr<'p>,
        Option<&crate::invariant_fast::FastInvCheck>,
        Option<&diodor_eval::vm::VmProgram>,
    ),
    (state, parent_slots, state_slots): StateSlotCtx<'_>,
    evaluator: &mut Option<Evaluator<'m>>,
    emit: &mut Emit<'_>,
) -> Result<(bool, bool)> {
    let fast_holds = fast.and_then(|f| match parent_slots {
        Some(p_slots) if !provider.is_reference() => {
            f.eval_bool_incremental(p_slots, state_slots, provider.native())
        }
        _ => f.eval_bool(state_slots, provider.native()),
    });
    if let Some(holds) = fast_holds {
        return Ok((holds, false));
    }
    let vm_check = if let Some(prog) = vm {
        let res = diodor_eval::vm::eval_bool(prog, state_slots, None, provider.native());
        match (res, diodor_eval::vm::vm_mode()) {
            (Some(holds), diodor_eval::vm::VmMode::On) => return Ok((holds, false)),
            (Some(holds), diodor_eval::vm::VmMode::Check) => Some(holds),
            _ => None,
        }
    } else {
        None
    };
    let eval = evaluator.get_or_insert_with(|| Evaluator::new(provider.native()));
    let result = eval.predicate(expr, Context::new(provider.env(), state));
    let effects = eval.take_effects();
    let had_effects = !effects.is_empty();
    effects.into_iter().for_each(&mut *emit);
    let holds =
        result.map_err(|error| evaluation(provider.format_site(owner, error.span), error))?;
    if let Some(vm_holds) = vm_check {
        diodor_eval::vm::check_parity_bool("planned_check", vm_holds, holds);
    }
    Ok((holds, had_effects))
}

pub(super) fn eval_guarded_check<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    (owner, guard, guard_expr, consequent, consequent_fast, consequent_vm, consequent_cache): (
        DeclarationId,
        &crate::invariant_plan::FastInvGuard,
        &'m Expr<'p>,
        &'m Expr<'p>,
        Option<&crate::invariant_fast::FastInvCheck>,
        Option<&diodor_eval::vm::VmProgram>,
        Option<&crate::invariant_plan::InvariantCacheSpec>,
    ),
    (state, state_slots): (&State, &[Option<diodor_values::Value>]),
    evaluator: &mut Option<Evaluator<'m>>,
    emit: &mut Emit<'_>,
) -> Result<(bool, bool)> {
    let (guard_holds, mut had_effects) = if let Some(b) =
        guard.eval_fast(state_slots, provider.native())
    {
        (b, false)
    } else {
        let eval = evaluator.get_or_insert_with(|| Evaluator::new(provider.native()));
        let res = eval.predicate(guard_expr, Context::new(provider.env(), state));
        let effects = eval.take_effects();
        let had = !effects.is_empty();
        effects.into_iter().for_each(&mut *emit);
        let b = res.map_err(|error| evaluation(provider.format_site(owner, error.span), error))?;
        (b, had)
    };
    if !guard_holds {
        return Ok((true, had_effects));
    }
    if let Some(spec) = consequent_cache
        && diodor_eval::vm::vm_mode() != diodor_eval::vm::VmMode::Check
        && crate::invariant_plan::lookup_invariant_cache(spec, state_slots)
    {
        return Ok((true, had_effects));
    }
    // Never pass parent_slots into a guarded consequent: the parent may have
    // satisfied the implication vacuously with `guard = FALSE` while its
    // grow-only set already contained a violating element.
    let (holds, cons_effects) = eval_expr_with_vm(
        provider,
        (owner, consequent, consequent_fast, consequent_vm),
        (state, None, state_slots),
        evaluator,
        emit,
    )?;
    had_effects |= cons_effects;
    if holds
        && !cons_effects
        && let Some(spec) = consequent_cache
    {
        crate::invariant_plan::store_invariant_cache(spec, state_slots);
    }
    Ok((holds, had_effects))
}

#[inline]
pub(super) fn eval_vm_by<'a>(
    prog: &diodor_eval::vm::VmProgram,
    get: impl Fn(usize) -> Option<&'a diodor_values::Value>,
    native: Native<'_>,
) -> Option<bool> {
    (diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::On)
        .then(|| diodor_eval::vm::eval_bool_by(prog, get, native))
        .flatten()
}

#[inline]
pub(super) fn prove_vm_by<'a>(
    prog: &diodor_eval::vm::VmProgram,
    get: impl Fn(usize) -> Option<&'a diodor_values::Value>,
    native: Native<'_>,
) -> bool {
    eval_vm_by(prog, get, native) == Some(true)
}

#[derive(Clone, Copy)]
struct GuardedConsequent<'a> {
    fast: Option<&'a crate::invariant_fast::FastInvCheck>,
    vm: Option<&'a diodor_eval::vm::VmProgram>,
    u8_cache: Option<&'a (u16, [u8; 4])>,
    cache: Option<&'a crate::invariant_plan::InvariantCacheSpec>,
}

#[inline]
fn prove_guarded_consequent_u8<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u8: &[u8],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packer_id: Option<u64>,
    cons: GuardedConsequent<'_>,
) -> bool {
    let fast_or_vm = || {
        cons.fast.is_some_and(|f| f.eval_proved_by(get, native))
            || cons.vm.is_some_and(|prog| prove_vm_by(prog, get, native))
    };
    if let (Some(pid), Some(&(cid, slots))) = (packer_id, cons.u8_cache) {
        if crate::invariant_plan::tl_consequent_u8_ok(pid, cid, slots, row_u8) {
            return true;
        }
        if fast_or_vm() {
            crate::invariant_plan::tl_mark_consequent_u8_ok(pid, cid, slots, row_u8);
            return true;
        }
        return false;
    }
    if packer_id.is_some() && check.is_packed_u8_ok(row_u8) {
        return true;
    }
    let missed_hash = if packer_id.is_none()
        && let Some(spec) = cons.cache
    {
        match crate::invariant_plan::probe_invariant_cache_by(spec, get) {
            Ok(()) => return true,
            Err(h) => h,
        }
    } else {
        None
    };
    let ok = fast_or_vm()
        || (packer_id.is_some()
            && cons
                .cache
                .is_some_and(|spec| crate::invariant_plan::lookup_invariant_cache_by(spec, get)));
    if ok {
        if packer_id.is_some() {
            check.mark_packed_u8_ok(row_u8);
        } else if let (Some(spec), Some(key_hash)) = (cons.cache, missed_hash) {
            crate::invariant_plan::store_invariant_cache_hashed_by(spec, key_hash, get);
        }
    }
    ok
}

#[inline]
pub(super) fn prove_guarded_packed_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u8: &[u8],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packer_id: Option<u64>,
) -> bool {
    let CheckKind::GuardedExpr {
        guard,
        guard_false_u8,
        consequent_fast,
        consequent_vm,
        consequent_u8,
        consequent_cache,
        ..
    } = &check.kind
    else {
        return false;
    };
    if packer_id.is_some()
        && guard_false_u8
            .as_ref()
            .is_some_and(|cache| cache.is_set(row_u8))
    {
        return true;
    }
    match guard.eval_fast_by(get, native) {
        Some(false) => {
            if packer_id.is_some()
                && let Some(cache) = guard_false_u8
            {
                cache.mark(row_u8);
            }
            true
        }
        Some(true) => prove_guarded_consequent_u8(
            check,
            row_u8,
            get,
            native,
            packer_id,
            GuardedConsequent {
                fast: consequent_fast.as_ref(),
                vm: consequent_vm.as_ref(),
                u8_cache: consequent_u8.as_ref(),
                cache: consequent_cache.as_ref(),
            },
        ),
        None => false,
    }
}

#[inline]
pub(super) fn prove_single_packed_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u8: &[u8],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packer_id: Option<u64>,
) -> bool {
    prove_single_packed_check_from_parent(check, row_u8, None, get, native, packer_id)
}

#[inline]
pub(super) fn prove_single_packed_check_from_parent<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u8: &[u8],
    parent_slots: Option<&'a [Option<diodor_values::Value>]>,
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packer_id: Option<u64>,
) -> bool {
    if matches!(check.kind, CheckKind::GuardedExpr { .. }) {
        return prove_guarded_packed_check(check, row_u8, get, native, packer_id);
    }
    let has_bitset = packer_id.is_some() && check.packed_u8_ok.is_some();
    if has_bitset && check.is_packed_u8_ok(row_u8) {
        return true;
    }
    let missed_hash = if !has_bitset && let Some(spec) = &check.cache {
        match crate::invariant_plan::probe_invariant_cache_by(spec, get) {
            Ok(()) => return true,
            Err(h) => h,
        }
    } else {
        None
    };
    let proved = match &check.kind {
        CheckKind::Expr { fast: Some(f), .. } => match parent_slots {
            Some(p_slots) => {
                f.eval_proved_incremental(|s| p_slots.get(s).and_then(Option::as_ref), get, native)
            }
            None => f.eval_proved_by(get, native),
        },
        CheckKind::Expr { vm, .. } => {
            if let (Some(inc), Some(p_slots)) = (&check.inc_vm, parent_slots)
                && inc.eval_proved_incremental(
                    |s| p_slots.get(s).and_then(Option::as_ref),
                    get,
                    native,
                )
            {
                true
            } else {
                vm.as_ref()
                    .is_some_and(|prog| prove_vm_by(prog, get, native))
            }
        }
        _ => false,
    };
    if proved {
        if packer_id.is_some() {
            check.mark_packed_u8_ok(row_u8);
        } else if let (Some(spec), Some(key_hash)) = (&check.cache, missed_hash) {
            crate::invariant_plan::store_invariant_cache_hashed_by(spec, key_hash, get);
        }
    }
    proved
}

/// Prove all affected invariants for a delta candidate whose non-raw slots are
/// packed in `row_u8`. Uses `PackedVerdictCache` for every check whose
/// `read_mask` lies strictly within packed slots (`(mask & raw_slot_mask) == 0`),
/// and evaluates checks touching raw slots directly from `updates`/`parent_slots`
/// without allocating a `State`.
pub(super) fn prove_hybrid_u8_invariants<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    packer: &crate::packed::FramePacker,
    row_u8: &[u8],
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    changed_mask: u64,
) -> bool {
    let plan = provider.invariant_plan();
    if provider.is_reference() || changed_mask == u64::MAX {
        return false;
    }
    if plan.checks.is_empty() {
        return true;
    }
    if plan
        .all_read_mask
        .is_some_and(|mask| (mask & changed_mask) == 0)
    {
        return true;
    }
    let packer_id = plan.matches_packer(packer.id()).then(|| packer.id());
    let raw_mask = packer.raw_slot_mask();
    let get = |slot: usize| {
        updates
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
            .or_else(|| parent_slots.get(slot).and_then(Option::as_ref))
    };
    let check_one = |check: &crate::invariant_plan::PlannedCheck<'_, '_>| {
        let Some(mask) = check.read_mask else {
            return false;
        };
        let pid = ((mask & raw_mask) == 0).then_some(packer_id).flatten();
        prove_single_packed_check_from_parent(
            check,
            row_u8,
            Some(parent_slots),
            get,
            provider.native(),
            pid,
        )
    };
    if let Some(mut affected) = plan.affected_checks_mask(changed_mask) {
        while affected != 0 {
            let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
            affected &= affected - 1;
            if !check_one(&plan.checks[idx]) {
                return false;
            }
        }
        return true;
    }
    for check in &plan.checks {
        let Some(mask) = check.read_mask else {
            return false;
        };
        if (mask & changed_mask) != 0 && !check_one(check) {
            return false;
        }
    }
    true
}

#[inline]
fn prove_guarded_hybrid_u32_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u32: &[u32],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packed_ok: bool,
) -> bool {
    let CheckKind::GuardedExpr {
        guard,
        guard_false_u8,
        consequent_fast,
        consequent_vm,
        consequent_cache,
        ..
    } = &check.kind
    else {
        return false;
    };
    if packed_ok
        && guard_false_u8
            .as_ref()
            .is_some_and(|cache| cache.is_set_u32(row_u32))
    {
        return true;
    }
    match guard.eval_fast_by(get, native) {
        Some(false) => {
            if packed_ok && let Some(cache) = guard_false_u8 {
                cache.mark_u32(row_u32);
            }
            true
        }
        Some(true) => {
            if packed_ok && check.is_packed_u32_ok(row_u32) {
                return true;
            }
            let missed = (!packed_ok)
                .then_some(consequent_cache.as_ref())
                .flatten()
                .map(|spec| {
                    (
                        spec,
                        crate::invariant_plan::probe_invariant_cache_by(spec, get),
                    )
                });
            if matches!(missed, Some((_, Ok(())))) {
                return true;
            }
            let ok = consequent_fast
                .as_ref()
                .is_some_and(|f| f.eval_proved_by(get, native))
                || consequent_vm
                    .as_ref()
                    .is_some_and(|prog| prove_vm_by(prog, get, native));
            if ok {
                if packed_ok {
                    check.mark_packed_u32_ok(row_u32);
                } else if let Some((spec, Err(Some(h)))) = missed {
                    crate::invariant_plan::store_invariant_cache_hashed_by(spec, h, get);
                }
            }
            ok
        }
        None => false,
    }
}

#[inline]
fn prove_single_hybrid_u32_check<'a>(
    check: &crate::invariant_plan::PlannedCheck<'_, '_>,
    row_u32: &[u32],
    parent_slots: &'a [Option<diodor_values::Value>],
    get: impl Fn(usize) -> Option<&'a diodor_values::Value> + Copy,
    native: Native<'_>,
    packed_ok: bool,
) -> bool {
    if matches!(check.kind, CheckKind::GuardedExpr { .. }) {
        return prove_guarded_hybrid_u32_check(check, row_u32, get, native, packed_ok);
    }
    let has_bitset = packed_ok && check.packed_u8_ok.is_some();
    if has_bitset && check.is_packed_u32_ok(row_u32) {
        return true;
    }
    let missed = (!has_bitset)
        .then_some(check.cache.as_ref())
        .flatten()
        .map(|spec| {
            (
                spec,
                crate::invariant_plan::probe_invariant_cache_by(spec, get),
            )
        });
    if matches!(missed, Some((_, Ok(())))) {
        return true;
    }
    let proved = match &check.kind {
        CheckKind::Expr { fast: Some(f), .. } => f.eval_proved_incremental(
            |s| parent_slots.get(s).and_then(Option::as_ref),
            get,
            native,
        ),
        CheckKind::Expr { vm, .. } => {
            if let Some(inc) = &check.inc_vm
                && inc.eval_proved_incremental(
                    |s| parent_slots.get(s).and_then(Option::as_ref),
                    get,
                    native,
                )
            {
                true
            } else {
                vm.as_ref()
                    .is_some_and(|prog| prove_vm_by(prog, get, native))
            }
        }
        _ => false,
    };
    if proved {
        if packed_ok {
            check.mark_packed_u32_ok(row_u32);
        } else if let Some((spec, Err(Some(h)))) = missed {
            crate::invariant_plan::store_invariant_cache_hashed_by(spec, h, get);
        }
    }
    proved
}

/// Prove all affected invariants for a delta candidate whose non-raw slots are
/// packed in `row_u32` (for `u16` frontiers).
pub(super) fn prove_hybrid_u32_invariants<'m, 'p: 'm, P: FastProvider<'m, 'p>>(
    provider: &P,
    packer: &crate::packed::FramePacker,
    row_u32: &[u32],
    parent_slots: &[Option<diodor_values::Value>],
    updates: &[(usize, diodor_values::Value)],
    changed_mask: u64,
) -> bool {
    let plan = provider.invariant_plan();
    if provider.is_reference() || changed_mask == u64::MAX {
        return false;
    }
    if plan.checks.is_empty()
        || plan
            .all_read_mask
            .is_some_and(|mask| (mask & changed_mask) == 0)
    {
        return true;
    }
    let packer_ok = plan.matches_packer(packer.id());
    let raw_mask = packer.raw_slot_mask();
    let get = |slot: usize| {
        updates
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
            .or_else(|| parent_slots.get(slot).and_then(Option::as_ref))
    };
    let check_one = |check: &crate::invariant_plan::PlannedCheck<'_, '_>| {
        let Some(mask) = check.read_mask else {
            return false;
        };
        let ok = packer_ok && (mask & raw_mask) == 0;
        prove_single_hybrid_u32_check(check, row_u32, parent_slots, get, provider.native(), ok)
    };
    if let Some(mut affected) = plan.affected_checks_mask(changed_mask) {
        while affected != 0 {
            let idx = usize::try_from(affected.trailing_zeros()).unwrap_or(0);
            affected &= affected - 1;
            if !check_one(&plan.checks[idx]) {
                return false;
            }
        }
        return true;
    }
    for check in &plan.checks {
        let Some(mask) = check.read_mask else {
            return false;
        };
        if (mask & changed_mask) != 0 && !check_one(check) {
            return false;
        }
    }
    true
}

pub(super) fn eval_planned_state_constraints(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    state: &State,
    emit: &mut Emit<'_>,
) -> Result<bool> {
    let Some(state_slots) = state.compact_slots() else {
        return Ok(provider
            .selections(&provider.model.constraints, state, None, emit)?
            .is_none());
    };
    if state_slots.len() > 64 {
        return Ok(provider
            .selections(&provider.model.constraints, state, None, emit)?
            .is_none());
    }
    let dirty = state.dirty_mask().filter(|&mask| mask != u64::MAX);
    let mut evaluator = None;
    for check in &provider.constraint_plan.checks {
        if let (Some(dirty_mask), Some(read_mask)) = (dirty, check.read_mask)
            && (read_mask & dirty_mask) == 0
        {
            continue;
        }
        if let Some(spec) = &check.cache
            && crate::invariant_plan::lookup_invariant_cache(spec, state_slots)
        {
            continue;
        }
        let (holds, had_effects) = eval_planned_check(
            provider,
            check,
            state,
            None,
            state_slots,
            &mut evaluator,
            emit,
        )?;
        if !holds {
            return Ok(false);
        }
        if !had_effects && let Some(spec) = &check.cache {
            crate::invariant_plan::store_invariant_cache(spec, state_slots);
        }
    }
    Ok(true)
}

fn prove_inc_vm_slots(
    inc: Option<&crate::invariant_fast::IncrementalVmCheck>,
    parent_slots: Option<&[Option<diodor_values::Value>]>,
    state_slots: &[Option<diodor_values::Value>],
    is_reference: bool,
    native: Native<'_>,
) -> bool {
    !is_reference
        && inc.is_some_and(|inc| {
            parent_slots.is_some_and(|p_slots| {
                inc.eval_proved_incremental(
                    |s| p_slots.get(s).and_then(Option::as_ref),
                    |s| state_slots.get(s).and_then(Option::as_ref),
                    native,
                )
            })
        })
}

pub(super) fn eval_planned_check<'m, 'p>(
    provider: &ConfiguredProvider<'m, '_, 'p, '_, '_>,
    check: &crate::invariant_plan::PlannedCheck<'m, 'p>,
    state: &State,
    parent_slots: Option<&[Option<diodor_values::Value>]>,
    state_slots: &[Option<diodor_values::Value>],
    evaluator: &mut Option<Evaluator<'m>>,
    emit: &mut Emit<'_>,
) -> Result<(bool, bool)> {
    if prove_inc_vm_slots(
        check.inc_vm.as_deref(),
        parent_slots,
        state_slots,
        provider.is_reference(),
        provider.native(),
    ) {
        return Ok((true, false));
    }
    eval_planned_check_body(
        provider,
        check,
        (state, parent_slots, state_slots),
        evaluator,
        emit,
    )
}

fn eval_planned_check_body<'m, 'p>(
    provider: &ConfiguredProvider<'m, '_, 'p, '_, '_>,
    check: &crate::invariant_plan::PlannedCheck<'m, 'p>,
    (state, parent_slots, state_slots): StateSlotCtx<'_>,
    evaluator: &mut Option<Evaluator<'m>>,
    emit: &mut Emit<'_>,
) -> Result<(bool, bool)> {
    match &check.kind {
        CheckKind::Expr {
            owner,
            expr,
            fast,
            vm,
        } => eval_expr_with_vm(
            provider,
            (*owner, expr, fast.as_ref(), vm.as_ref()),
            (state, parent_slots, state_slots),
            evaluator,
            emit,
        ),
        CheckKind::GuardedExpr {
            owner,
            guard,
            guard_expr,
            consequent,
            consequent_fast,
            consequent_vm,
            consequent_cache,
            ..
        } => eval_guarded_check(
            provider,
            (
                *owner,
                guard,
                guard_expr,
                consequent,
                consequent_fast.as_ref(),
                consequent_vm.as_ref(),
                consequent_cache.as_ref(),
            ),
            (state, state_slots),
            evaluator,
            emit,
        ),
        CheckKind::Term(term) => {
            let eval = evaluator.get_or_insert_with(|| Evaluator::new(provider.native));
            let result = provider.model.test_term(term, eval, state, None);
            let effects = eval.take_effects();
            let had_effects = !effects.is_empty();
            effects.into_iter().for_each(&mut *emit);
            let holds =
                result.map_err(|error| evaluation(provider.site(term.owner, error.span), error))?;
            Ok((holds, had_effects))
        }
        CheckKind::Predicate(predicate) => {
            let mut had_effects = false;
            let holds = provider.predicate(predicate, state, None, &mut |effect| {
                had_effects = true;
                emit(effect);
            })?;
            Ok((holds, had_effects))
        }
    }
}

#[inline]
pub(super) fn compute_changed_mask_for(
    parent_slots: &[Option<diodor_values::Value>],
    state_slots: &[Option<diodor_values::Value>],
    dirty_mask: Option<u64>,
    interesting_mask: u64,
) -> u64 {
    let mut mask = dirty_mask.map_or(interesting_mask, |dirty| dirty & interesting_mask);
    let mut changed_mask = 0_u64;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
        mask &= mask - 1;
        let unchanged = match (parent_slots.get(slot), state_slots.get(slot)) {
            (Some(Some(a)), Some(Some(b))) => a.ptr_eq(b) || a.same_representation(b),
            (Some(None), Some(None)) => true,
            _ => false,
        };
        if !unchanged {
            changed_mask |= 1_u64 << slot;
        }
    }
    changed_mask
}

#[inline]
pub(super) fn compute_changed_mask(
    parent_slots: &[Option<diodor_values::Value>],
    state_slots: &[Option<diodor_values::Value>],
    dirty_mask: Option<u64>,
) -> u64 {
    let mut changed_mask = 0_u64;
    if let Some(mut dirty) = dirty_mask {
        while dirty != 0 {
            let slot = usize::try_from(dirty.trailing_zeros()).unwrap_or(0);
            dirty &= dirty - 1;
            let unchanged = match (parent_slots.get(slot), state_slots.get(slot)) {
                (Some(Some(a)), Some(Some(b))) => a.same_representation(b),
                (Some(None), Some(None)) => true,
                _ => false,
            };
            if !unchanged {
                changed_mask |= 1_u64 << slot;
            }
        }
        return changed_mask;
    }
    for (slot, (prev, next)) in parent_slots.iter().zip(state_slots.iter()).enumerate() {
        let unchanged = match (prev, next) {
            (Some(a), Some(b)) => a.same_representation(b),
            (None, None) => true,
            _ => false,
        };
        if !unchanged {
            changed_mask |= 1_u64 << slot;
        }
    }
    changed_mask
}
