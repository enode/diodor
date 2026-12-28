use std::ops::ControlFlow;

use super::super::Action;
use super::delta::{
    DeltaKernel, DeltaRunState, materialize_delta_slots, record_direct_event_state,
};
use super::delta_exists::run_solver_fallback_delta;
use super::direct_exec::try_run_direct_fast;
use super::guard_masks::MAX_PACKED_GUARD_DICT_ID;
use super::{Goal, Halt, SearchResult};
use crate::{Context, ValueFrame};

pub(crate) type MultiOutBuf = (Vec<(usize, diodor_values::Value)>, Vec<(usize, usize)>);

#[inline]
pub(super) fn take_vm_multi_buf() -> MultiOutBuf {
    crate::worker_caches::with(|caches| {
        if let Ok(mut slot) = caches.vm_multi_out.try_borrow_mut() {
            std::mem::take(&mut *slot)
        } else {
            (Vec::new(), Vec::new())
        }
    })
}

#[inline]
pub(super) fn put_vm_multi_buf(
    mut updates: Vec<(usize, diodor_values::Value)>,
    mut ranges: Vec<(usize, usize)>,
) {
    updates.clear();
    ranges.clear();
    crate::worker_caches::with(|caches| {
        if let Ok(mut slot) = caches.vm_multi_out.try_borrow_mut()
            && (slot.0.capacity() < updates.capacity() || slot.1.capacity() < ranges.capacity())
        {
            *slot = (updates, ranges);
        }
    });
}

pub(super) type MultiVmCheck = Option<Vec<Vec<Option<diodor_values::Value>>>>;

pub(super) fn try_run_multi_vm_delta<'src, B>(
    kernel: &mut DeltaKernel<'_>,
    multi: &crate::vm::VmMultiAction,
    action: Action<'src>,
    slots: &[Option<diodor_values::Value>],
    native: diodor_values::Native<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<Option<MultiVmCheck>, Halt<B>> {
    let Some(vm_scratch) = kernel.vm_scratch.as_deref_mut() else {
        return Ok(None);
    };
    let mut borrowed = kernel.caches.vm_multi_out.try_borrow_mut();
    let mut local;
    let (m_updates, m_ranges) = if let Ok(b) = &mut borrowed {
        let pair = &mut **b;
        (&mut pair.0, &mut pair.1)
    } else {
        local = (Vec::new(), Vec::new());
        (&mut local.0, &mut local.1)
    };
    let outcome = crate::vm::eval_multi_action_in(
        multi,
        slots,
        native,
        kernel.vm_mode,
        kernel.caches,
        vm_scratch,
        (m_updates, m_ranges),
    );
    let res = match outcome {
        None => Ok(None),
        Some(crate::vm::MultiEvalOutcome::Cached(None)) => Ok(Some(None)),
        Some(crate::vm::MultiEvalOutcome::Cached(Some((u, r)))) => {
            replay_multi_deltas(&u, &r, action, delta_callback)
        }
        Some(crate::vm::MultiEvalOutcome::Fresh) if kernel.vm_mode == crate::vm::VmMode::Check => {
            let states: Vec<_> = m_ranges
                .iter()
                .map(|&(start, end)| materialize_delta_slots(slots, &m_updates[start..end]))
                .collect();
            Ok(Some(Some(states)))
        }
        Some(crate::vm::MultiEvalOutcome::Fresh) => {
            replay_multi_deltas(m_updates, m_ranges, action, delta_callback)
        }
    };
    m_updates.clear();
    m_ranges.clear();
    res
}

fn replay_multi_deltas<'src, B>(
    updates: &[(usize, diodor_values::Value)],
    ranges: &[(usize, usize)],
    action: Action<'src>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<Option<MultiVmCheck>, Halt<B>> {
    for &(start, end) in ranges {
        if let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
            updates: &updates[start..end],
            action,
        }) {
            return Err(Halt::Break(val));
        }
    }
    Ok(Some(None))
}

fn check_solver_multi_vm_parity<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, goal, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    slots: &[Option<diodor_values::Value>],
    vm_states: &[Vec<Option<diodor_values::Value>>],
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut ref_states = Vec::new();
    let mut observe = |event: super::super::DirectEvent<'_, 'src>| {
        record_direct_event_state(&event, slots, &mut ref_states);
        delta_callback(event)
    };
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    let out = run_solver_fallback_delta(s, context, entry, goal, base.clone(), &mut observe);
    if out.is_ok() {
        crate::vm::check_parity_multi_states("solver_multi_vm", vm_states, &ref_states);
    }
    out
}

pub(super) fn run_solver_with_prefix_vm<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, goal, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    kernel: &mut DeltaKernel<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    if let (Some(multi), Some(slots)) = (&entry.solver_multi_vm, current_slots)
        && let Some(check_states) =
            try_run_multi_vm_delta(kernel, multi, entry.action, slots, s.native, delta_callback)?
    {
        return match check_states {
            None => Ok(()),
            Some(vm_states) => check_solver_multi_vm_parity(
                s,
                context,
                (entry, goal, next_raw, base_state),
                slots,
                &vm_states,
                delta_callback,
            ),
        };
    }
    let vm_rejected = entry
        .solver_prefix_vm
        .as_ref()
        .zip(current_slots)
        .and_then(|(p, sl)| {
            let vm_scratch = kernel.vm_scratch.as_deref_mut()?;
            crate::vm::eval_bool_in(p, sl, None, s.native, kernel.vm_mode, vm_scratch)
        })
        == Some(false);
    if vm_rejected {
        match kernel.vm_mode {
            crate::vm::VmMode::On => return Ok(()),
            crate::vm::VmMode::Check => {
                let args = (entry, goal, next_raw, base_state);
                return check_solver_prefix_vm_rejected(s, context, args, delta_callback);
            }
            crate::vm::VmMode::Off => {}
        }
    }
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    run_solver_fallback_delta(s, context, entry, goal, base.clone(), delta_callback)
}

pub(super) fn check_solver_prefix_vm_rejected<'ast, 'src, B>(
    s: DeltaRunState<'_, '_, '_, 'ast, 'src>,
    context: Context<'_, 'ast, 'src>,
    (entry, goal, next_raw, base_state): (
        &super::super::compiled::CompiledAction<'ast, 'src>,
        Goal<'ast, 'src>,
        &ValueFrame,
        &mut Option<ValueFrame>,
    ),
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> SearchResult<B> {
    let mut emitted = 0_usize;
    let mut observe = |event: super::super::DirectEvent<'_, 'src>| {
        if matches!(
            event,
            super::super::DirectEvent::Delta { .. } | super::super::DirectEvent::Candidate(_)
        ) {
            emitted += 1;
        }
        delta_callback(event)
    };
    let base = base_state.get_or_insert_with(|| next_raw.in_schema(&context.environment.variables));
    let res = run_solver_fallback_delta(s, context, entry, goal, base.clone(), &mut observe);
    if res.is_ok() {
        crate::vm::check_parity_zero_candidates("solver_prefix_vm", emitted);
    }
    res
}

#[inline]
fn dense_guard_key(
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
) -> Option<(usize, u64, usize)> {
    let spec = entry.leading_guard_cache.as_ref()?;
    if spec.read_slots.len() != 1 {
        return None;
    }
    let (dense_idx, (packer_id, row)) = (entry.dense_guard_idx?, packed_row?);
    let dict_id = row.get_id(spec.read_slots[0])?;
    (dict_id < MAX_PACKED_GUARD_DICT_ID).then_some((dense_idx, packer_id, dict_id))
}

#[inline]
fn leading_guard_should_adapt(
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
) -> bool {
    let Some((_, row)) = packed_row else {
        return true;
    };
    entry.leading_guard_cache.as_ref().is_some_and(|s| {
        s.read_slots.len() == 1
            && row
                .get_id(s.read_slots[0])
                .is_none_or(|id| id >= MAX_PACKED_GUARD_DICT_ID)
    })
}

pub(super) fn try_leading_guard_cache_or_vm(
    kernel: &mut DeltaKernel<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    native: diodor_values::Native<'_>,
) -> ControlFlow<bool, (bool, Option<bool>)> {
    let vm_active = entry
        .leading_guard_vm
        .as_ref()
        .is_some_and(|prog| kernel.vm_mode == crate::vm::VmMode::On && !prog.breaker.is_disabled());
    let dense_key = dense_guard_key(entry, packed_row);
    let unpacked_adapt = vm_active && leading_guard_should_adapt(entry, packed_row);
    let use_guard_cache = !unpacked_adapt
        || entry.leading_guard_cache.as_ref().is_some_and(|s| {
            super::super::direct_cache::should_use_unpacked_cache_in(kernel.caches, s.action_id)
        });
    if let Some(passed) = probe_leading_guard_cache(
        kernel,
        entry,
        current_slots,
        packed_row,
        dense_key,
        use_guard_cache,
        unpacked_adapt,
    ) {
        return ControlFlow::Break(passed);
    }
    match eval_leading_guard_vm_delta(
        kernel,
        entry,
        current_slots,
        packed_row,
        use_guard_cache,
        native,
    ) {
        ControlFlow::Break(passed) => ControlFlow::Break(passed),
        ControlFlow::Continue(check) => ControlFlow::Continue((use_guard_cache, check)),
    }
}

#[inline]
pub(super) fn store_leading_guard_cache(
    kernel: &mut DeltaKernel<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    slots: &[Option<diodor_values::Value>],
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    passed: bool,
) {
    let Some(spec) = &entry.leading_guard_cache else {
        return;
    };
    if let Some((dense_idx, packer_id, dict_id)) = dense_guard_key(entry, packed_row) {
        kernel.caches.dense_guard_cache.borrow_mut().store(
            kernel.compile_id,
            packer_id,
            kernel.dense_guard_count,
            dense_idx,
            dict_id,
            passed,
        );
        return;
    }
    super::super::direct_cache::store_bool_in(
        kernel.caches,
        spec,
        slots,
        packed_row,
        &mut kernel.slot_hashes,
        passed,
    );
}

fn probe_leading_guard_cache(
    kernel: &mut DeltaKernel<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    dense_key: Option<(usize, u64, usize)>,
    use_guard_cache: bool,
    unpacked_adapt: bool,
) -> Option<bool> {
    if !use_guard_cache || kernel.vm_mode == crate::vm::VmMode::Check {
        return None;
    }
    let (Some(spec), Some(slots)) = (&entry.leading_guard_cache, current_slots) else {
        return None;
    };
    if let Some((dense_idx, packer_id, dict_id)) = dense_key {
        return kernel.caches.dense_guard_cache.borrow().probe(
            kernel.compile_id,
            packer_id,
            dense_idx,
            dict_id,
        );
    }
    if let Some(passed) = super::super::direct_cache::lookup_bool_in(
        kernel.caches,
        spec,
        slots,
        packed_row,
        &mut kernel.slot_hashes,
    ) {
        if unpacked_adapt {
            super::super::direct_cache::record_unpacked_cache_in(
                kernel.caches,
                spec.action_id,
                true,
            );
        }
        return Some(passed);
    }
    if unpacked_adapt {
        super::super::direct_cache::record_unpacked_cache_in(kernel.caches, spec.action_id, false);
    }
    None
}

#[inline]
pub(super) fn eval_leading_guard_vm_delta(
    kernel: &mut DeltaKernel<'_>,
    entry: &super::super::compiled::CompiledAction<'_, '_>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    packed_row: Option<(u64, crate::environment::PackedRow<'_>)>,
    use_guard_cache: bool,
    native: diodor_values::Native<'_>,
) -> ControlFlow<bool, Option<bool>> {
    let (Some(prog), Some(slots), Some(vm_scratch)) = (
        &entry.leading_guard_vm,
        current_slots,
        kernel.vm_scratch.as_deref_mut(),
    ) else {
        return ControlFlow::Continue(None);
    };
    let res = crate::vm::eval_bool_in(prog, slots, None, native, kernel.vm_mode, vm_scratch);
    match (res, kernel.vm_mode) {
        (Some(passed), crate::vm::VmMode::On) => {
            if use_guard_cache {
                store_leading_guard_cache(kernel, entry, slots, packed_row, passed);
            }
            ControlFlow::Break(passed)
        }
        (Some(passed), crate::vm::VmMode::Check) => ControlFlow::Continue(Some(passed)),
        _ => ControlFlow::Continue(None),
    }
}

pub(super) type DirectVmResult = (Option<bool>, VmActionCheck);

#[inline]
pub(super) fn try_eval_direct_vm_delta(
    kernel: &mut DeltaKernel<'_>,
    vm: Option<&crate::vm::VmAction>,
    skip_first_guard: bool,
    cache: Option<&super::super::direct_cache::DirectCacheSpec>,
    context: Context<'_, '_, '_>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    native: diodor_values::Native<'_>,
) -> DirectVmResult {
    let (Some(vm_action), Some(slots), Some(vm_scratch)) =
        (vm, current_slots, kernel.vm_scratch.as_deref_mut())
    else {
        return (None, None);
    };
    let res = crate::vm::eval_direct_action_in(
        vm_action,
        slots,
        skip_first_guard,
        native,
        kernel.vm_mode,
        vm_scratch,
        kernel.updates,
    )
    .map(|k| k > 0);
    match (res, kernel.vm_mode) {
        (Some(passed), crate::vm::VmMode::On) => {
            if let Some(spec) = cache {
                let slice = passed.then_some(kernel.updates.as_slice());
                super::super::direct_cache::store_in(
                    kernel.caches,
                    spec,
                    slots,
                    context.packed_row(),
                    &mut kernel.slot_hashes,
                    slice,
                );
            }
            (Some(passed), None)
        }
        (Some(passed), crate::vm::VmMode::Check) => {
            let check = (passed, kernel.updates.clone());
            kernel.updates.clear();
            (None, Some(check))
        }
        _ => (None, None),
    }
}

pub(super) fn try_eval_direct_vm(
    vm: Option<&crate::vm::VmAction>,
    current_slots: Option<&[Option<diodor_values::Value>]>,
    native: diodor_values::Native<'_>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
) -> (Option<bool>, VmActionCheck) {
    let (Some(vm_action), Some(slots)) = (vm, current_slots) else {
        return (None, None);
    };
    match (
        crate::vm::eval_direct_action(vm_action, slots, native, updates).map(|k| k > 0),
        crate::vm::vm_mode(),
    ) {
        (Some(passed), crate::vm::VmMode::On) => (Some(passed), None),
        (Some(passed), crate::vm::VmMode::Check) => {
            let check = (passed, updates.clone());
            updates.clear();
            (None, Some(check))
        }
        _ => (None, None),
    }
}

#[inline]
pub(super) fn try_direct_fast_with_parity_in(
    ops: &[super::super::compiled::DirectOp<'_, '_>],
    current_slots: Option<&[Option<diodor_values::Value>]>,
    native: diodor_values::Native<'_>,
    caches: &crate::worker_caches::WorkerCaches,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    vm_check: Option<&(bool, Vec<(usize, diodor_values::Value)>)>,
    label: &str,
) -> Result<bool, usize> {
    let Some(slots) = current_slots else {
        return Err(0);
    };
    let passed = try_run_direct_fast(ops, slots, native, caches, updates)?;
    if let Some((vm_p, vm_u)) = vm_check {
        crate::vm::check_parity_updates(label, *vm_p, vm_u, passed, updates);
    }
    Ok(passed)
}

#[inline]
pub(super) fn try_direct_fast_with_parity(
    ops: &[super::super::compiled::DirectOp<'_, '_>],
    current_slots: Option<&[Option<diodor_values::Value>]>,
    native: diodor_values::Native<'_>,
    updates: &mut Vec<(usize, diodor_values::Value)>,
    vm_check: Option<&(bool, Vec<(usize, diodor_values::Value)>)>,
    label: &str,
) -> Result<bool, usize> {
    crate::worker_caches::with(|caches| {
        try_direct_fast_with_parity_in(ops, current_slots, native, caches, updates, vm_check, label)
    })
}

pub(super) type VmActionCheck = Option<(bool, Vec<(usize, diodor_values::Value)>)>;

pub(super) enum VmExistsStep {
    Handled,
    Fallback(VmActionCheck),
}

pub(super) fn try_exists_vm_delta<'src, B>(
    kernel: &mut DeltaKernel<'_>,
    (exists, action): (
        &super::super::compiled::ExistsDirect<'_, 'src>,
        Action<'src>,
    ),
    (remaining, charge_step): (&mut usize, bool),
    current_slots: Option<&[Option<diodor_values::Value>]>,
    bound_vals: &[&diodor_values::Value],
    native: diodor_values::Native<'_>,
    delta_callback: &mut (dyn FnMut(super::super::DirectEvent<'_, 'src>) -> ControlFlow<B> + '_),
) -> Result<VmExistsStep, Halt<B>> {
    let (Some(vm), Some(slots), Some(vm_scratch)) = (
        &exists.vm_body,
        current_slots,
        kernel.vm_scratch.as_deref_mut(),
    ) else {
        return Ok(VmExistsStep::Fallback(None));
    };
    if charge_step && *remaining <= 1 {
        return Ok(VmExistsStep::Fallback(None));
    }
    let res = crate::vm::eval_exists_action_in(
        vm,
        slots,
        bound_vals,
        native,
        kernel.vm_mode,
        vm_scratch,
        kernel.updates,
    );
    match (res, kernel.vm_mode) {
        (Some(passed), crate::vm::VmMode::On) => {
            if charge_step {
                *remaining -= 1;
            }
            if passed
                && let ControlFlow::Break(val) = delta_callback(super::super::DirectEvent::Delta {
                    updates: kernel.updates,
                    action,
                })
            {
                return Err(Halt::Break(val));
            }
            Ok(VmExistsStep::Handled)
        }
        (Some(passed), crate::vm::VmMode::Check) => {
            let check = Some((passed, kernel.updates.clone()));
            kernel.updates.clear();
            Ok(VmExistsStep::Fallback(check))
        }
        _ => Ok(VmExistsStep::Fallback(None)),
    }
}
