//! Cached guard/write/constraint evaluation and sparse VM execution environment.

use std::ops::ControlFlow;

use diodor_eval::relation::{Event, Invocation, Relation};
use diodor_eval::{Context, Evaluator, ValueFrame};
use diodor_search::{StateId, StatePacker as _};
use diodor_values::Value;

use crate::packed::FramePacker;

use super::super::super::State;
use super::super::FlattenedProvider;
use super::caches::{
    EmittedPacked, GuardCache, MultiGuardEntry, MultiWriteEntry, PackedDirectTls, WriteCache,
};
use super::{
    GuardItem, GuardSpec, MAX_WRITE_SLOTS, MULTI_GUARD_MASK, MULTI_GUARD_SIZE, MULTI_WRITE_MASK,
    MULTI_WRITE_SIZE, WriteItem, WriteSpec,
};

pub(super) enum ParentRow<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
}

impl ParentRow<'_> {
    #[inline]
    pub(super) fn get_u16(&self, slot: usize) -> u16 {
        match *self {
            Self::U8(r) => u16::from(r[slot]),
            Self::U16(r) => r[slot],
        }
    }

    #[inline]
    pub(super) const fn len(&self) -> usize {
        match *self {
            Self::U8(r) => r.len(),
            Self::U16(r) => r.len(),
        }
    }
}

enum WriteResult {
    Packed(u16),
    Raw(Value),
}

pub(super) struct RunEnv<'run, 'r, 'a, 'm, 'c, 'p, 'ast, 'src> {
    pub(super) provider: &'run FlattenedProvider<'r, 'a, 'm, 'c, 'p, 'ast, 'src>,
    pub(super) packer_any: &'run dyn std::any::Any,
    pub(super) packer: &'run FramePacker,
    pub(super) parent_id: StateId,
    pub(super) parent_row: ParentRow<'run>,
    pub(super) decoded_parent: bool,
}

impl<'r, 'a, 'm, 'p> RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    pub(super) fn ensure_decoded<'b>(
        &mut self,
        tls: &'b mut PackedDirectTls,
    ) -> Option<&'b mut State> {
        if !self.decoded_parent {
            let _: &State = self.packer.decode_into(
                self.parent_id,
                &mut tls.scratch_row,
                &mut tls.scratch_parent,
            );
            self.decoded_parent = true;
        }
        tls.scratch_parent.as_mut()
    }

    pub(super) fn materialize_target(
        &mut self,
        em: &EmittedPacked,
        tls: &mut PackedDirectTls,
    ) -> Option<State> {
        let len = usize::from(em.len);
        let r_len = usize::from(em.raw_len);
        let mut updates: Vec<(usize, Value)> = Vec::with_capacity(len + r_len);
        let mut dirty = 0_u64;
        for i in 0..len {
            let slot = usize::from(em.slots[i]);
            if let Some(v) = self.packer.slot_value(slot, u32::from(em.out_ids[i])) {
                updates.push((slot, v.clone()));
                dirty |= 1_u64 << slot;
            }
        }
        if r_len != 0 {
            let r_start = usize::from(em.raw_start);
            for (slot_u8, val) in &tls.raw_writes[r_start..r_start + r_len] {
                let slot = usize::from(*slot_u8);
                updates.push((slot, val.clone()));
                dirty |= 1_u64 << slot;
            }
        }
        let parent_state = self.ensure_decoded(tls)?;
        Some(parent_state.clone_with_updates_masked(&updates, dirty))
    }

    fn eval_guard_bool(
        &mut self,
        guard: &GuardItem<'_, 'a>,
        vm: Option<&diodor_eval::vm::VmProgram>,
        tls: &mut PackedDirectTls,
    ) -> Result<bool, ()> {
        let g_expr = guard.expr.as_expr();
        if guard.is_counted {
            return self.has_one_way(guard, vm, tls);
        }
        if let Some(prog) = vm
            && diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::On
            && let Some(holds) = diodor_eval::vm::eval_bool_by(
                prog,
                |slot| {
                    self.packer
                        .slot_value(slot, u32::from(self.parent_row.get_u16(slot)))
                },
                self.provider.base.native,
            )
        {
            return Ok(holds);
        }
        let parent_state = self.ensure_decoded(tls).ok_or(())?;
        let mut evaluator = Evaluator::new(self.provider.base.native);
        let ctx = Context::new(self.provider.flat_env, parent_state);
        let val = evaluator.evaluate(g_expr, ctx).map_err(|_| ())?;
        if !evaluator.effects().is_empty() {
            return Err(());
        }
        val.as_bool().ok_or(())
    }

    /// Whether a counted guard holds in one way. The ordinary search makes the
    /// successors if there are more, from now on.
    fn has_one_way(
        &mut self,
        guard: &GuardItem<'_, 'a>,
        vm: Option<&diodor_eval::vm::VmProgram>,
        tls: &mut PackedDirectTls,
    ) -> Result<bool, ()> {
        // The program lists the witnesses.
        if let Some(prog) = vm
            && diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::On
            && let Some(set) = self.eval_vm_sparse(prog, guard.spec.slots(), &mut tls.vm_slots)
            && let Some(witnesses) = set.explicit_set_raw()
        {
            tls.gave_up = witnesses.len() > 1;
            return if tls.gave_up {
                Err(())
            } else {
                Ok(!witnesses.is_empty())
            };
        }
        let parent = self.ensure_decoded(tls).ok_or(())?;
        let relation = Relation::new(self.provider.base.native);
        let empty = ValueFrame::new();
        let context = Context::new(self.provider.flat_env, parent).with_next(&empty);
        let call = Invocation::Expression {
            name: "Guard",
            expression: guard.expr.as_expr(),
        };
        let mut found = false;
        let flow = relation.next(call, context, |event| match event {
            Event::Candidate(_) if !found => {
                found = true;
                ControlFlow::Continue(())
            }
            _ => ControlFlow::Break(()),
        });
        match flow {
            Ok(ControlFlow::Continue(())) => Ok(found),
            Ok(ControlFlow::Break(())) => {
                tls.gave_up = true;
                Err(())
            }
            Err(_) => Err(()),
        }
    }

    /// Run a program that reads only the given slots.
    fn eval_vm_sparse(
        &self,
        prog: &diodor_eval::vm::VmProgram,
        slots: &[u8],
        vm_slots: &mut [Option<Value>],
    ) -> Option<Value> {
        let known = slots.iter().all(|&slot| {
            let slot = usize::from(slot);
            let id = u32::from(self.parent_row.get_u16(slot));
            vm_slots[slot] = self.packer.slot_value(slot, id).cloned();
            vm_slots[slot].is_some()
        });
        let native = self.provider.base.native;
        let value = known
            .then(|| diodor_eval::vm::eval_value(prog, vm_slots, None, native))
            .flatten();
        for &slot in slots {
            vm_slots[usize::from(slot)] = None;
        }
        value
    }

    fn eval_write_val(
        &mut self,
        write: &WriteItem<'r, 'a>,
        vm: Option<&diodor_eval::vm::VmProgram>,
        tls: &mut PackedDirectTls,
    ) -> Result<WriteResult, ()> {
        let target_slot = usize::from(write.target_slot);
        if let Some(prog) = vm
            && diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::On
        {
            let val_opt = if self.decoded_parent {
                tls.scratch_parent
                    .as_ref()
                    .and_then(State::compact_slots)
                    .and_then(|slots| {
                        diodor_eval::vm::eval_value(prog, slots, None, self.provider.base.native)
                    })
            } else {
                self.eval_vm_sparse(prog, write.spec.slots(), &mut tls.vm_slots)
            };
            if let Some(val) = val_opt {
                return Ok(
                    if let Some(id) =
                        self.packer
                            .lookup_slot_u16(target_slot, &val, &mut tls.pack_ptr_cache)
                    {
                        WriteResult::Packed(id)
                    } else {
                        WriteResult::Raw(val)
                    },
                );
            }
        }
        let parent_state = self.ensure_decoded(tls).ok_or(())?;
        let mut evaluator = Evaluator::new(self.provider.base.native);
        let ctx = Context::new(self.provider.flat_env, parent_state);
        let val = evaluator
            .evaluate(write.expr.as_expr(), ctx)
            .map_err(|_| ())?;
        if !evaluator.effects().is_empty() {
            return Err(());
        }
        Ok(
            if let Some(id) =
                self.packer
                    .lookup_slot_u16(target_slot, &val, &mut tls.pack_ptr_cache)
            {
                WriteResult::Packed(id)
            } else {
                WriteResult::Raw(val)
            },
        )
    }
}

#[inline]
pub(super) fn hash_key_index(key: u128, mask: u64) -> usize {
    let b = key.to_le_bytes();
    let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let hi = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    let h = (lo ^ hi.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
pub(super) fn pack_read_key(row: &ParentRow<'_>, read_slots: &[u8]) -> u128 {
    let mut key = 0_u128;
    for (i, &slot) in read_slots.iter().enumerate() {
        key |= u128::from(row.get_u16(usize::from(slot))) << (i * 16);
    }
    key
}

pub(super) fn collect_decomposed_action<'r, 'a, 'm, 'p>(
    ordinal: u32,
    writes: &[WriteItem<'r, 'a>],
    noop_filter_mask: u64,
    write_vms: &[Option<diodor_eval::vm::VmProgram>],
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    tls: &mut PackedDirectTls,
) -> bool
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let mut out_slots = [0_u8; MAX_WRITE_SLOTS];
    let mut out_ids = [0_u16; MAX_WRITE_SLOTS];
    let mut out_len = 0_usize;
    let raw_start = u16::try_from(tls.raw_writes.len()).unwrap_or(u16::MAX);
    let mut raw_len = 0_u8;
    for w in writes {
        match eval_cached_write(env, w, write_vms, tls) {
            Ok(WriteResult::Packed(new_id)) => {
                let can_skip_noop = (noop_filter_mask & (1_u64 << w.target_slot)) != 0;
                if !can_skip_noop || new_id != env.parent_row.get_u16(usize::from(w.target_slot)) {
                    out_slots[out_len] = w.target_slot;
                    out_ids[out_len] = new_id;
                    out_len += 1;
                }
            }
            Ok(WriteResult::Raw(val)) => {
                if raw_start == u16::MAX || raw_len == u8::MAX {
                    return false;
                }
                tls.raw_writes.push((w.target_slot, val));
                raw_len += 1;
            }
            Err(()) => return false,
        }
    }
    let Ok(len_u8) = u8::try_from(out_len) else {
        return false;
    };
    tls.emitted.push(EmittedPacked {
        action_ordinal: ordinal,
        out_ids,
        slots: out_slots,
        len: len_u8,
        raw_start,
        raw_len,
        constraint_rejected: false,
    });
    true
}

#[inline]
pub(super) fn eval_cached_guard_multi<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    guard: &GuardItem<'r, 'a>,
    vm: Option<&diodor_eval::vm::VmProgram>,
    slots: &[u8],
    tls: &mut PackedDirectTls,
) -> Result<bool, ()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let key = pack_read_key(&env.parent_row, slots);
    let idx = hash_key_index(key, MULTI_GUARD_MASK);
    if let GuardCache::Multi(vec) = &mut tls.guards[guard.cache_idx] {
        let set = &mut vec[idx];
        if set[0].verdict != 0 && set[0].key == key {
            return Ok(set[0].verdict == 2);
        }
        if set[1].verdict != 0 && set[1].key == key {
            set.swap(0, 1);
            return Ok(set[0].verdict == 2);
        }
    }
    let holds = env.eval_guard_bool(guard, vm, tls)?;
    if !matches!(tls.guards[guard.cache_idx], GuardCache::Multi(_)) {
        tls.guards[guard.cache_idx] =
            GuardCache::Multi(vec![[MultiGuardEntry::EMPTY; 2]; MULTI_GUARD_SIZE]);
    }
    if let GuardCache::Multi(vec) = &mut tls.guards[guard.cache_idx] {
        let set = &mut vec[idx];
        set[1] = set[0];
        set[0] = MultiGuardEntry {
            key,
            verdict: if holds { 2 } else { 1 },
        };
    }
    Ok(holds)
}

#[inline]
pub(super) fn eval_cached_guard<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    guard: &GuardItem<'r, 'a>,
    guard_vms: &[Option<diodor_eval::vm::VmProgram>],
    tls: &mut PackedDirectTls,
) -> Result<bool, ()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let vm = guard_vms.get(guard.cache_idx).and_then(Option::as_ref);
    match &guard.spec {
        GuardSpec::Const => {
            if let GuardCache::Const(v) = tls.guards[guard.cache_idx] {
                return Ok(v == 2);
            }
            let holds = env.eval_guard_bool(guard, vm, tls)?;
            tls.guards[guard.cache_idx] = GuardCache::Const(if holds { 2 } else { 1 });
            Ok(holds)
        }
        GuardSpec::Single(slot) => {
            let id = usize::from(env.parent_row.get_u16(usize::from(*slot)));
            if let GuardCache::Single(vec) = &tls.guards[guard.cache_idx]
                && id < vec.len()
            {
                let v = vec[id];
                if v != 0 {
                    return Ok(v == 2);
                }
            }
            let holds = env.eval_guard_bool(guard, vm, tls)?;
            if !matches!(tls.guards[guard.cache_idx], GuardCache::Single(_)) {
                tls.guards[guard.cache_idx] = GuardCache::Single(Vec::new());
            }
            if let GuardCache::Single(vec) = &mut tls.guards[guard.cache_idx] {
                if id >= vec.len() {
                    vec.resize(id + 1, 0);
                }
                vec[id] = if holds { 2 } else { 1 };
            }
            Ok(holds)
        }
        GuardSpec::Multi(slots) => eval_cached_guard_multi(env, guard, vm, slots, tls),
    }
}

#[inline]
fn eval_cached_write_multi<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    write: &WriteItem<'r, 'a>,
    vm: Option<&diodor_eval::vm::VmProgram>,
    slots: &[u8],
    tls: &mut PackedDirectTls,
) -> Result<WriteResult, ()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let key = pack_read_key(&env.parent_row, slots);
    let idx = hash_key_index(key, MULTI_WRITE_MASK);
    if let WriteCache::Multi(vec) = &mut tls.writes[write.cache_idx] {
        let set = &mut vec[idx];
        if set[0].valid && set[0].key == key {
            return Ok(WriteResult::Packed(set[0].out_id));
        }
        if set[1].valid && set[1].key == key {
            set.swap(0, 1);
            return Ok(WriteResult::Packed(set[0].out_id));
        }
    }
    let res = env.eval_write_val(write, vm, tls)?;
    if let WriteResult::Packed(out_id) = res {
        if !matches!(tls.writes[write.cache_idx], WriteCache::Multi(_)) {
            tls.writes[write.cache_idx] =
                WriteCache::Multi(vec![[MultiWriteEntry::EMPTY; 2]; MULTI_WRITE_SIZE]);
        }
        if let WriteCache::Multi(vec) = &mut tls.writes[write.cache_idx] {
            let set = &mut vec[idx];
            set[1] = set[0];
            set[0] = MultiWriteEntry {
                key,
                out_id,
                valid: true,
            };
        }
    }
    Ok(res)
}

#[inline]
fn eval_cached_write<'r, 'a, 'm, 'p>(
    env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
    write: &WriteItem<'r, 'a>,
    write_vms: &[Option<diodor_eval::vm::VmProgram>],
    tls: &mut PackedDirectTls,
) -> Result<WriteResult, ()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let vm = write_vms.get(write.cache_idx).and_then(Option::as_ref);
    match &write.spec {
        WriteSpec::Const => {
            if let WriteCache::Const(Some(id)) = tls.writes[write.cache_idx] {
                return Ok(WriteResult::Packed(id));
            }
            let res = env.eval_write_val(write, vm, tls)?;
            if let WriteResult::Packed(id) = res {
                tls.writes[write.cache_idx] = WriteCache::Const(Some(id));
            }
            Ok(res)
        }
        WriteSpec::Single(slot) => {
            let in_id = usize::from(env.parent_row.get_u16(usize::from(*slot)));
            if let WriteCache::Single(vec) = &tls.writes[write.cache_idx]
                && in_id < vec.len()
            {
                let out_id = vec[in_id];
                if out_id != u16::MAX {
                    return Ok(WriteResult::Packed(out_id));
                }
            }
            let res = env.eval_write_val(write, vm, tls)?;
            if let WriteResult::Packed(out_id) = res
                && out_id != u16::MAX
            {
                if !matches!(tls.writes[write.cache_idx], WriteCache::Single(_)) {
                    tls.writes[write.cache_idx] = WriteCache::Single(Vec::new());
                }
                if let WriteCache::Single(vec) = &mut tls.writes[write.cache_idx] {
                    if in_id >= vec.len() {
                        vec.resize(in_id + 1, u16::MAX);
                    }
                    vec[in_id] = out_id;
                }
            }
            Ok(res)
        }
        WriteSpec::Multi(slots) => eval_cached_write_multi(env, write, vm, slots, tls),
    }
}

pub(super) fn eval_single_slot_constraint<'r, 'a, 'm, 'p>(
    provider: &FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>,
    check_idx: usize,
    slot: usize,
    val: &Value,
    scratch: &mut State,
) -> Result<bool, ()>
where
    'm: 'a,
    'p: 'a,
    'a: 'r,
{
    let mut updates = [(slot, val.clone())];
    if !scratch.swap_slots(&mut updates) {
        return Err(());
    }
    let check = &provider.constraint_plan.checks[check_idx];
    let mut evaluator = None;
    let mut had_emit = false;
    let mut emit = |_eff: String| {
        had_emit = true;
    };
    let res = scratch.compact_slots().ok_or(()).and_then(|state_slots| {
        provider
            .eval_planned_flat_check(check, scratch, None, state_slots, &mut evaluator, &mut emit)
            .map_err(|_| ())
    });
    let _restored = scratch.swap_slots(&mut updates);
    let (holds, had_effects) = res?;
    if had_effects || had_emit {
        return Err(());
    }
    Ok(holds)
}
