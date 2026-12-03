//! Transition collection phases (linear, bitmask-indexed, projection-blocked, compiled).

use std::ops::ControlFlow;

use diodor_eval::Context;
use diodor_eval::relation::{CompiledNext, DirectEvent, Relation};
use diodor_search::TransitionProvider as _;

use super::super::super::State;
use super::caches::{
    EmittedPacked, PackedDirectTls, PackedTransEntry, SlotMaskEntry, SlotMaskWideEntry,
};
use super::emit::{
    all_u8, build_u8_row, build_u16_row_dirty, pack_compiled_updates, push_fallback_delta,
    record_compiled_result,
};
use super::eval::{
    ParentRow, RunEnv, collect_decomposed_action, eval_cached_guard, eval_single_slot_constraint,
    hash_key_index, pack_read_key,
};
use super::{
    ActionBody, BitmaskGuardIndex, DISABLED_LEN, EMPTY_LEN, IndexedSlotActions,
    MAX_WIDE_SLOT_MASK_ID, MAX_WRITE_SLOTS, PROJ_BLOCK_MASK, PROJ_BLOCK_SINGLE_MAX_ID,
    PackedDirectAction, PackedDirectPlan, ProjBlock, ProjBlockPlan, SLOT_MASK_WORDS,
    TRANS_SET_COUNT, TRANS_SET_MASK,
};

impl<'r, 'a> PackedDirectPlan<'r, 'a> {
    fn populate_slot_mask<'m, 'p>(
        &self,
        slot_pos: usize,
        islot: &IndexedSlotActions,
        id: usize,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
        all_actions_mask: u64,
    ) -> SlotMaskEntry
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let mut active = all_actions_mask;
        let mut recheck = 0_u64;
        for (act_u8, guard_indices) in &islot.actions {
            let act_idx = usize::from(*act_u8);
            let action = &self.actions[act_idx];
            for &g_idx in guard_indices {
                match eval_cached_guard(env, &action.guards[g_idx], &self.guard_vms, tls) {
                    Ok(true) => {}
                    Ok(false) => {
                        active &= !(1_u64 << act_idx);
                        break;
                    }
                    Err(()) => {
                        recheck |= 1_u64 << act_idx;
                        break;
                    }
                }
            }
        }
        let entry = SlotMaskEntry {
            active,
            recheck,
            populated: true,
        };
        let table = &mut tls.slot_masks[slot_pos];
        if id >= table.len() {
            table.resize(id + 1, SlotMaskEntry::default());
        }
        table[id] = entry;
        entry
    }

    fn populate_slot_mask_wide<'m, 'p>(
        &self,
        slot_pos: usize,
        islot: &IndexedSlotActions,
        id: usize,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
        all_actions_mask: [u64; SLOT_MASK_WORDS],
    ) -> SlotMaskWideEntry
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let mut active = all_actions_mask;
        let mut recheck = [0_u64; SLOT_MASK_WORDS];
        for (act_u8, guard_indices) in &islot.actions {
            let act_idx = usize::from(*act_u8);
            let word = act_idx >> 6;
            let bit = 1_u64 << (act_idx & 63);
            let action = &self.actions[act_idx];
            for &g_idx in guard_indices {
                match eval_cached_guard(env, &action.guards[g_idx], &self.guard_vms, tls) {
                    Ok(true) => {}
                    Ok(false) => {
                        active[word] &= !bit;
                        break;
                    }
                    Err(()) => {
                        recheck[word] |= bit;
                        break;
                    }
                }
            }
        }
        let entry = SlotMaskWideEntry {
            active,
            recheck,
            populated: true,
        };
        let table = &mut tls.slot_masks_wide[slot_pos];
        if id >= table.len() {
            table.resize(id + 1, SlotMaskWideEntry::default());
        }
        table[id] = entry;
        entry
    }

    fn collect_action_body<'m, 'p>(
        &self,
        action: &PackedDirectAction<'r, 'a>,
        noop_filter_mask: u64,
        (relation, empty): (&Relation<'_>, &State),
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        match &action.body {
            ActionBody::Decomposed { writes } => collect_decomposed_action(
                action.ordinal,
                writes,
                noop_filter_mask,
                &self.write_vms,
                env,
                tls,
            ),
            ActionBody::Compiled {
                cache_idx,
                read_slots,
                single,
            } => self.collect_compiled_action(
                action.ordinal,
                (*cache_idx, read_slots, single),
                (relation, empty),
                env,
                tls,
            ),
            ActionBody::Fallback { compiled } => {
                self.collect_fallback_action(action.ordinal, compiled, (relation, empty), env, tls)
            }
        }
    }

    fn collect_fallback_action<'m, 'p>(
        &self,
        base_ordinal: u32,
        compiled: &CompiledNext<'r, 'a>,
        (relation, empty): (&Relation<'_>, &State),
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        if env.ensure_decoded(tls).is_none() {
            return false;
        }
        let Some(parent_state) = tls.scratch_parent.as_ref() else {
            return false;
        };
        let mut aborted = false;
        let mut ctx = Context::new(env.provider.flat_env, parent_state).with_next(empty);
        match env.parent_row {
            ParentRow::U8(r) => ctx = ctx.with_packed_row(env.packer.id(), r),
            ParentRow::U16(r) => ctx = ctx.with_packed_row_u16(env.packer.id(), r),
        }
        let res = relation.next_compiled_delta_complete(compiled, ctx, |ev| match ev {
            DirectEvent::GroupBegin { .. } | DirectEvent::GroupEnd { .. } => {
                ControlFlow::Continue(())
            }
            DirectEvent::Delta { updates, action } => {
                let ordinal =
                    base_ordinal.saturating_add(u32::try_from(action.ordinal).unwrap_or(0));
                if !push_fallback_delta(
                    self.num_vars,
                    ordinal,
                    env.packer,
                    &env.parent_row,
                    updates,
                    (
                        &mut tls.emitted,
                        &mut tls.raw_writes,
                        &mut tls.pack_ptr_cache,
                    ),
                ) {
                    aborted = true;
                    return ControlFlow::Break(());
                }
                ControlFlow::Continue(())
            }
            DirectEvent::Candidate(_) | DirectEvent::Effect(_) => {
                aborted = true;
                ControlFlow::Break(())
            }
        });
        res.is_ok() && !aborted
    }

    fn collect_phase_linear<'m, 'p>(
        &self,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let empty = State::new();
        let relation = Relation::new(env.provider.base.native);
        'actions: for action in &self.actions {
            for g in &action.guards {
                match eval_cached_guard(env, g, &self.guard_vms, tls) {
                    Ok(true) => {}
                    Ok(false) => continue 'actions,
                    Err(()) => return false,
                }
            }
            if !self.collect_action_body(action, u64::MAX, (&relation, &empty), env, tls) {
                return false;
            }
        }
        self.constraints.is_empty() || self.check_constraints_phase(env, tls)
    }

    fn collect_proj_block<'m, 'p>(
        &self,
        b_idx: usize,
        block: &ProjBlock,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let single_id = (block.read_slots.len() == 1)
            .then(|| usize::from(env.parent_row.get_u16(usize::from(block.read_slots[0]))))
            .filter(|&id| id < PROJ_BLOCK_SINGLE_MAX_ID);
        let (key, set_idx) = if single_id.is_some() {
            (0_u128, 0_usize)
        } else {
            let k = pack_read_key(&env.parent_row, &block.read_slots);
            (k, hash_key_index(k, PROJ_BLOCK_MASK))
        };
        if let Some(hit) = tls.proj_blocks[b_idx].probe(single_id, (key, set_idx)) {
            tls.emitted.extend_from_slice(hit);
            return true;
        }
        let emit_before = tls.emitted.len();
        let raw_before = tls.raw_writes.len();
        let empty = State::new();
        let relation = Relation::new(env.provider.base.native);
        'actions: for &act_idx in &block.action_indices {
            let action = &self.actions[act_idx];
            for g in &action.guards {
                match eval_cached_guard(env, g, &self.guard_vms, tls) {
                    Ok(true) => {}
                    Ok(false) => continue 'actions,
                    Err(()) => return false,
                }
            }
            if !self.collect_action_body(action, block.read_mask, (&relation, &empty), env, tls) {
                return false;
            }
        }
        if tls.raw_writes.len() == raw_before {
            tls.proj_blocks[b_idx].store(single_id, (key, set_idx), &tls.emitted[emit_before..]);
        }
        true
    }

    fn collect_phase_with_proj<'m, 'p>(
        &self,
        plan: &ProjBlockPlan,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        for (b_idx, block) in plan.blocks.iter().enumerate() {
            if !self.collect_proj_block(b_idx, block, env, tls) {
                return false;
            }
        }
        if !plan.has_uncached {
            return true;
        }
        match &self.guard_index {
            Some(BitmaskGuardIndex::Narrow {
                all_actions_mask,
                slots,
            }) => {
                self.collect_phase_narrow(*all_actions_mask & plan.uncached_narrow, slots, env, tls)
            }
            Some(BitmaskGuardIndex::Wide {
                word_count,
                all_actions_mask,
                slots,
            }) => {
                let mut mask = *all_actions_mask;
                for (m, &u) in mask
                    .iter_mut()
                    .zip(plan.uncached_wide.iter())
                    .take(*word_count)
                {
                    *m &= u;
                }
                self.collect_phase_wide(*word_count, mask, slots, env, tls)
            }
            None => self.collect_masked_linear(&plan.uncached_wide, env, tls),
        }
    }

    pub(super) fn collect_phase<'m, 'p>(
        &self,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        tls.emitted.clear();
        tls.raw_writes.clear();
        let ok = if let Some(plan) = &self.proj_blocks {
            self.collect_phase_with_proj(plan, env, tls)
        } else if let Some(index) = &self.guard_index {
            match index {
                BitmaskGuardIndex::Narrow {
                    all_actions_mask,
                    slots,
                } => self.collect_phase_narrow(*all_actions_mask, slots, env, tls),
                BitmaskGuardIndex::Wide {
                    word_count,
                    all_actions_mask,
                    slots,
                } => self.collect_phase_wide(*word_count, *all_actions_mask, slots, env, tls),
            }
        } else {
            return self.collect_phase_linear(env, tls);
        };
        ok && (self.constraints.is_empty() || self.check_constraints_phase(env, tls))
    }

    fn collect_masked_linear<'m, 'p>(
        &self,
        mask: &[u64; SLOT_MASK_WORDS],
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let empty = State::new();
        let relation = Relation::new(env.provider.base.native);
        for (word_idx, &word_bits) in mask.iter().enumerate() {
            let mut bits = word_bits;
            let base = word_idx * 64;
            'actions: while bits != 0 {
                let act_idx = base + usize::try_from(bits.trailing_zeros()).unwrap_or(0);
                bits &= bits - 1;
                let action = &self.actions[act_idx];
                for g in &action.guards {
                    match eval_cached_guard(env, g, &self.guard_vms, tls) {
                        Ok(true) => {}
                        Ok(false) => continue 'actions,
                        Err(()) => return false,
                    }
                }
                if !self.collect_action_body(action, u64::MAX, (&relation, &empty), env, tls) {
                    return false;
                }
            }
        }
        true
    }

    fn collect_phase_narrow<'m, 'p>(
        &self,
        all_actions_mask: u64,
        slots: &[IndexedSlotActions],
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let mut enabled = all_actions_mask;
        let mut recheck_any = 0_u64;
        for (slot_pos, islot) in slots.iter().enumerate() {
            let id = usize::from(env.parent_row.get_u16(usize::from(islot.slot)));
            let entry = match tls.slot_masks[slot_pos].get(id).copied() {
                Some(e) if e.populated => e,
                _ => self.populate_slot_mask(slot_pos, islot, id, env, tls, all_actions_mask),
            };
            enabled &= entry.active;
            recheck_any |= entry.recheck & all_actions_mask;
            if enabled == 0 && recheck_any == 0 {
                return true;
            }
        }
        if recheck_any != 0 {
            return self.collect_masked_linear(&[all_actions_mask, 0, 0, 0], env, tls);
        }
        let empty = State::new();
        let relation = Relation::new(env.provider.base.native);
        'actions: while enabled != 0 {
            let act_idx = usize::try_from(enabled.trailing_zeros()).unwrap_or(0);
            enabled &= enabled - 1;
            let action = &self.actions[act_idx];
            for &g_idx in &action.remaining_guards {
                match eval_cached_guard(env, &action.guards[g_idx], &self.guard_vms, tls) {
                    Ok(true) => {}
                    Ok(false) => continue 'actions,
                    Err(()) => return false,
                }
            }
            if !self.collect_action_body(action, u64::MAX, (&relation, &empty), env, tls) {
                return false;
            }
        }
        true
    }

    fn collect_phase_wide<'m, 'p>(
        &self,
        word_count: usize,
        all_actions_mask: [u64; SLOT_MASK_WORDS],
        slots: &[IndexedSlotActions],
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let mut enabled = all_actions_mask;
        let mut recheck_any = 0_u64;
        for (slot_pos, islot) in slots.iter().enumerate() {
            let id = usize::from(env.parent_row.get_u16(usize::from(islot.slot)));
            if id >= MAX_WIDE_SLOT_MASK_ID {
                return self.collect_masked_linear(&all_actions_mask, env, tls);
            }
            let entry = match tls.slot_masks_wide[slot_pos].get(id).copied() {
                Some(e) if e.populated => e,
                _ => self.populate_slot_mask_wide(slot_pos, islot, id, env, tls, all_actions_mask),
            };
            let mut any_enabled = 0_u64;
            for w in 0..word_count {
                enabled[w] &= entry.active[w];
                any_enabled |= enabled[w];
                recheck_any |= entry.recheck[w] & all_actions_mask[w];
            }
            if any_enabled == 0 && recheck_any == 0 {
                return true;
            }
        }
        if recheck_any != 0 {
            return self.collect_masked_linear(&all_actions_mask, env, tls);
        }
        let empty = State::new();
        let relation = Relation::new(env.provider.base.native);
        for (word_idx, &word_bits) in enabled.iter().enumerate().take(word_count) {
            let mut bits = word_bits;
            let base = word_idx * 64;
            'actions: while bits != 0 {
                let act_idx = base + usize::try_from(bits.trailing_zeros()).unwrap_or(0);
                bits &= bits - 1;
                let action = &self.actions[act_idx];
                for &g_idx in &action.remaining_guards {
                    match eval_cached_guard(env, &action.guards[g_idx], &self.guard_vms, tls) {
                        Ok(true) => {}
                        Ok(false) => continue 'actions,
                        Err(()) => return false,
                    }
                }
                if !self.collect_action_body(action, u64::MAX, (&relation, &empty), env, tls) {
                    return false;
                }
            }
        }
        true
    }

    fn collect_compiled_action<'m, 'p>(
        &self,
        ordinal: u32,
        (cache_idx, read_slots, single): (usize, &[u8], &CompiledNext<'r, 'a>),
        (relation, empty): (&Relation<'_>, &State),
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let key = pack_read_key(&env.parent_row, read_slots);
        let set_idx = hash_key_index(key, TRANS_SET_MASK);
        let table = &mut tls.compiled[cache_idx];
        if table.is_empty() {
            table.resize(TRANS_SET_COUNT, [PackedTransEntry::EMPTY; 2]);
        }
        let set = &mut table[set_idx];
        let hit = if set[0].len != EMPTY_LEN && set[0].key == key {
            Some(set[0])
        } else if set[1].len != EMPTY_LEN && set[1].key == key {
            set.swap(0, 1);
            Some(set[0])
        } else {
            None
        };
        if let Some(entry) = hit {
            if entry.len != DISABLED_LEN {
                tls.emitted.push(EmittedPacked {
                    action_ordinal: ordinal,
                    out_ids: entry.out_ids,
                    slots: entry.slots,
                    len: entry.len,
                    raw_start: 0,
                    raw_len: 0,
                    constraint_rejected: false,
                });
            }
            return true;
        }
        self.eval_compiled_miss(
            ordinal,
            (cache_idx, key, set_idx, single),
            (relation, empty),
            env,
            tls,
        )
    }

    fn eval_compiled_miss<'m, 'p>(
        &self,
        ordinal: u32,
        (cache_idx, key, idx, single): (usize, u128, usize, &CompiledNext<'r, 'a>),
        (relation, empty): (&Relation<'_>, &State),
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        if env.ensure_decoded(tls).is_none() {
            return false;
        }
        let Some(parent_state) = tls.scratch_parent.as_ref() else {
            return false;
        };
        let mut found = false;
        let mut aborted = false;
        let mut out_slots = [0_u8; MAX_WRITE_SLOTS];
        let mut out_ids = [0_u16; MAX_WRITE_SLOTS];
        let mut out_len = 0_usize;
        let raw_start = u16::try_from(tls.raw_writes.len()).unwrap_or(u16::MAX);
        let mut raw_len = 0_u8;
        let ctx = Context::new(env.provider.flat_env, parent_state).with_next(empty);
        let res = relation.next_compiled_delta_complete(single, ctx, |ev| {
            let DirectEvent::Delta { updates, .. } = ev else {
                aborted = true;
                return ControlFlow::Break(());
            };
            if found
                || !pack_compiled_updates(
                    self.num_vars,
                    env.packer,
                    updates,
                    (&mut out_slots, &mut out_ids, &mut out_len),
                    (raw_start, &mut raw_len, &mut tls.raw_writes),
                    &mut tls.pack_ptr_cache,
                )
            {
                aborted = true;
                return ControlFlow::Break(());
            }
            found = true;
            ControlFlow::Continue(())
        });
        if res.is_err() || aborted {
            return false;
        }
        record_compiled_result(
            ordinal,
            (cache_idx, key, idx, found),
            (out_slots, out_ids, out_len),
            (raw_start, raw_len),
            tls,
        )
    }

    fn eval_slot_constraints<'m, 'p>(
        &self,
        slot: u8,
        out_id_u16: u16,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> Result<bool, ()>
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        let out_id = usize::from(out_id_u16);
        for (c_pos, &(check_idx, c_slot)) in self.constraints.iter().enumerate() {
            if c_slot != slot {
                continue;
            }
            let verdict =
                if out_id < tls.constraints[c_pos].len() && tls.constraints[c_pos][out_id] != 0 {
                    tls.constraints[c_pos][out_id]
                } else {
                    let val = env
                        .packer
                        .slot_value(usize::from(slot), u32::from(out_id_u16))
                        .ok_or(())?;
                    let parent_state = env.ensure_decoded(tls).ok_or(())?;
                    let holds = eval_single_slot_constraint(
                        env.provider,
                        check_idx,
                        usize::from(slot),
                        val,
                        parent_state,
                    )?;
                    let c_table = &mut tls.constraints[c_pos];
                    if out_id >= c_table.len() {
                        c_table.resize(out_id + 1, 0);
                    }
                    let v = if holds { 2 } else { 1 };
                    c_table[out_id] = v;
                    v
                };
            if verdict == 1 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn check_constraints_phase<'m, 'p>(
        &self,
        env: &mut RunEnv<'_, 'r, 'a, 'm, '_, 'p, '_, '_>,
        tls: &mut PackedDirectTls,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        for idx in 0..tls.emitted.len() {
            let em = tls.emitted[idx];
            if em.raw_len != 0 {
                return false;
            }
            let mut rejected = false;
            for i in 0..usize::from(em.len) {
                let slot = em.slots[i];
                if (self.constraint_slot_mask & (1_u64 << slot)) == 0
                    || em.out_ids[i] == env.parent_row.get_u16(usize::from(slot))
                {
                    continue;
                }
                let Ok(allowed) = self.eval_slot_constraints(slot, em.out_ids[i], env, tls) else {
                    return false;
                };
                if !allowed {
                    rejected = true;
                    break;
                }
            }
            if rejected {
                let proved = match env.parent_row {
                    ParentRow::U8(r) if all_u8(&em) => {
                        let dirty = build_u8_row(r, &em, &mut tls.row_u8);
                        env.provider
                            .prove_packed_u8_invariant(env.packer_any, &tls.row_u8, dirty)
                    }
                    _ => {
                        let dirty = build_u16_row_dirty(&env.parent_row, &em, &mut tls.row_u16);
                        env.provider
                            .prove_packed_u16_invariant(env.packer_any, &tls.row_u16, dirty)
                    }
                };
                if !proved {
                    return false;
                }
                tls.emitted[idx].constraint_rejected = true;
            }
        }
        true
    }
}
