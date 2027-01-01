//! Plan construction, bitmask guard indexing, projection blocks, and VM compilation.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;

use diodor_eval::relation::{CompiledNext, Invocation, Ways, ways};
use diodor_eval::{Context, Environment, Evaluator, LexicalScope};
use diodor_syntax::Expr;
use diodor_values::Native;

use crate::invariant_plan::InvariantPlan;

use super::super::super::State;
use super::ast::{ReadWalkCtx, WalkOut, collect_and_conjuncts, unroll_top_level_or, walk_expr};
use super::decompose::{
    intern_guard, make_guard_spec, mask_to_slots, try_decompose_leaf, witnesses,
};
use super::{
    ActionBody, BitmaskGuardIndex, GlobalOpEntry, GlobalOpMap, GuardItem, GuardSpec,
    IndexedSlotActions, MAX_PACKED_DIRECT_ACTIONS, MAX_READ_SLOTS, NEXT_PLAN_ID,
    PackedDirectAction, PackedDirectPlan, PlanExpr, ProjBlock, ProjBlockPlan, SLOT_MASK_WORDS,
    WriteSpec,
};

struct BuildState<'r, 'a> {
    flat_env: &'r Environment<'r, 'a>,
    native: Native<'r>,
    num_vars: usize,
    global_ops: GlobalOpMap<'r, 'a>,
    var_index: HashMap<&'a str, usize>,
    interned_guards: Vec<(GuardSpec, PlanExpr<'r, 'a>)>,
    write_count: usize,
    compiled_count: usize,
}

impl<'r, 'a> BuildState<'r, 'a> {
    fn collect_leading_pure_guards(
        &mut self,
        conjuncts: &[&'r Expr<'a>],
    ) -> Vec<GuardItem<'r, 'a>> {
        let pure_ctx = ReadWalkCtx {
            env: self.flat_env,
            var_index: &self.var_index,
            global_ops: &self.global_ops,
            let_names: &[],
            allow_top_assignments: false,
        };
        let mut guards = Vec::new();
        for &c in conjuncts {
            let mut g_out = WalkOut::default();
            let mut g_bound = HashSet::new();
            if walk_expr(c, &pure_ctx, &mut g_bound, &mut g_out, 0)
                && g_out.read_mask.count_ones() <= 1
                && let Some(spec) = make_guard_spec(g_out.read_mask)
            {
                guards.push(intern_guard(
                    spec,
                    PlanExpr::Borrowed(c),
                    &mut self.interned_guards,
                ));
                // A guard after it could hide an error in one of its ways.
                if ways(c, self.flat_env, &LexicalScope::default()) == Ways::One {
                    continue;
                }
            }
            break;
        }
        guards
    }

    fn build_compiled_or_fallback_action(
        &mut self,
        ord: u32,
        leaf: &'r Expr<'a>,
        conjuncts: &[&'r Expr<'a>],
    ) -> Option<(PackedDirectAction<'r, 'a>, usize)> {
        let invocation = Invocation::Expression {
            name: "Action",
            expression: leaf,
        };
        let compiled = CompiledNext::compile(invocation, self.flat_env, self.native)?;
        let action_count = compiled.actions().count();
        if action_count == 0 {
            return None;
        }
        let guards = self.collect_leading_pure_guards(conjuncts);
        if compiled.is_single_direct() {
            let action_ctx = ReadWalkCtx {
                env: self.flat_env,
                var_index: &self.var_index,
                global_ops: &self.global_ops,
                let_names: &[],
                allow_top_assignments: true,
            };
            let mut out = WalkOut::default();
            let mut bound = HashSet::new();
            if walk_expr(leaf, &action_ctx, &mut bound, &mut out, 0)
                && let Some(read_slots) = mask_to_slots(out.read_mask)
            {
                let cache_idx = self.compiled_count;
                self.compiled_count += 1;
                return Some((
                    PackedDirectAction {
                        ordinal: ord,
                        guards,
                        remaining_guards: Vec::new(),
                        body: ActionBody::Compiled {
                            cache_idx,
                            read_slots,
                            single: Box::new(compiled),
                        },
                    },
                    action_count,
                ));
            }
        }
        if guards.is_empty() {
            return None;
        }
        Some((
            PackedDirectAction {
                ordinal: ord,
                guards,
                remaining_guards: Vec::new(),
                body: ActionBody::Fallback {
                    compiled: Box::new(compiled),
                },
            },
            action_count,
        ))
    }

    fn build_action(
        &mut self,
        ord: usize,
        leaf: &'r Expr<'a>,
    ) -> Option<(PackedDirectAction<'r, 'a>, usize)> {
        let ordinal = u32::try_from(ord).ok()?;
        let mut conjuncts = Vec::new();
        collect_and_conjuncts(leaf, &self.global_ops, &mut conjuncts, 0);
        let pure_ctx = ReadWalkCtx {
            env: self.flat_env,
            var_index: &self.var_index,
            global_ops: &self.global_ops,
            let_names: &[],
            allow_top_assignments: false,
        };
        let saved_guards = self.interned_guards.len();
        let saved_writes = self.write_count;
        if let Some((guards, writes)) = try_decompose_leaf(
            &conjuncts,
            &pure_ctx,
            self.num_vars,
            &mut self.interned_guards,
            &mut self.write_count,
        ) {
            return Some((
                PackedDirectAction {
                    ordinal,
                    guards,
                    remaining_guards: Vec::new(),
                    body: ActionBody::Decomposed { writes },
                },
                1,
            ));
        }
        self.interned_guards.truncate(saved_guards);
        self.write_count = saved_writes;
        self.build_compiled_or_fallback_action(ordinal, leaf, &conjuncts)
    }
}

fn finalize_bitmask_guard_index(
    action_count: usize,
    slots: Vec<IndexedSlotActions>,
) -> BitmaskGuardIndex {
    if action_count <= 64 {
        let all_actions_mask = if action_count == 64 {
            u64::MAX
        } else {
            (1_u64 << action_count) - 1
        };
        return BitmaskGuardIndex::Narrow {
            all_actions_mask,
            slots,
        };
    }
    let word_count = action_count.div_ceil(64);
    let mut all_actions_mask = [0_u64; SLOT_MASK_WORDS];
    for (w, slot_word) in all_actions_mask.iter_mut().enumerate().take(word_count) {
        let rem = action_count - w * 64;
        *slot_word = if rem >= 64 {
            u64::MAX
        } else {
            (1_u64 << rem) - 1
        };
    }
    BitmaskGuardIndex::Wide {
        word_count,
        all_actions_mask,
        slots,
    }
}

/// Whether a guard that reads no variable has a value.
fn is_constant_truth<'r, 'a>(
    guard: &GuardItem<'r, 'a>,
    flat_env: &'r Environment<'r, 'a>,
    native: Native<'r>,
) -> bool {
    let empty = State::new();
    let mut evaluator = Evaluator::new(native);
    let context = Context::new(flat_env, &empty);
    let value = evaluator.evaluate(guard.expr.as_expr(), context);
    value.is_ok_and(|value| value.as_bool().is_some()) && evaluator.effects().is_empty()
}

fn build_bitmask_guard_index<'r, 'a>(
    num_vars: usize,
    actions: &mut [PackedDirectAction<'r, 'a>],
    flat_env: &'r Environment<'r, 'a>,
    native: Native<'r>,
) -> Option<BitmaskGuardIndex> {
    if actions.is_empty() || actions.len() > MAX_PACKED_DIRECT_ACTIONS {
        return None;
    }
    let mut per_slot: Vec<Vec<(u8, Vec<usize>)>> = vec![Vec::new(); num_vars];
    for (act_idx, action) in actions.iter_mut().enumerate() {
        let act_u8 = u8::try_from(act_idx).ok()?;
        // A guard that the index tests out of order could hide the error of one
        // before it that is evaluated later.
        let mut seen_later = false;
        let mut slot_guard_pos: HashMap<usize, usize> = HashMap::new();
        for (g_idx, g) in action.guards.iter().enumerate() {
            match g.spec {
                GuardSpec::Single(slot) if !seen_later => {
                    let s = usize::from(slot);
                    if let Some(&pos) = slot_guard_pos.get(&s) {
                        per_slot[s][pos].1.push(g_idx);
                    } else {
                        slot_guard_pos.insert(s, per_slot[s].len());
                        per_slot[s].push((act_u8, vec![g_idx]));
                    }
                }
                GuardSpec::Const if is_constant_truth(g, flat_env, native) => {
                    action.remaining_guards.push(g_idx);
                }
                _ => {
                    seen_later = true;
                    action.remaining_guards.push(g_idx);
                }
            }
        }
    }
    let slots: Vec<IndexedSlotActions> = per_slot
        .into_iter()
        .enumerate()
        .filter_map(|(s, acts)| {
            (!acts.is_empty())
                .then(|| u8::try_from(s).ok())
                .flatten()
                .map(|slot| IndexedSlotActions {
                    slot,
                    actions: acts,
                })
        })
        .collect();
    (!slots.is_empty()).then(|| finalize_bitmask_guard_index(actions.len(), slots))
}

fn action_read_mask(action: &PackedDirectAction<'_, '_>) -> Option<u64> {
    let mut mask = 0_u64;
    for g in &action.guards {
        match &g.spec {
            GuardSpec::Const => {}
            GuardSpec::Single(s) => mask |= 1_u64 << *s,
            GuardSpec::Multi(slots) => {
                for &s in slots {
                    mask |= 1_u64 << s;
                }
            }
        }
    }
    match &action.body {
        ActionBody::Decomposed { writes } => {
            for w in writes {
                match &w.spec {
                    WriteSpec::Const => {}
                    WriteSpec::Single(s) => mask |= 1_u64 << *s,
                    WriteSpec::Multi(slots) => {
                        for &s in slots {
                            mask |= 1_u64 << s;
                        }
                    }
                }
            }
            Some(mask)
        }
        ActionBody::Compiled { read_slots, .. } => {
            for &s in read_slots {
                mask |= 1_u64 << s;
            }
            Some(mask)
        }
        ActionBody::Fallback { .. } => None,
    }
}

fn merge_singleton_proj_groups(groups: &mut [(u64, Vec<usize>)]) {
    groups.sort_by_key(|(m, _)| std::cmp::Reverse(m.count_ones()));
    let mut i = groups.len();
    while i > 0 {
        i -= 1;
        if groups[i].1.len() >= 2 {
            continue;
        }
        let sub_mask = groups[i].0;
        let mut best: Option<(usize, u32)> = None;
        for (j, (sup_mask, _)) in groups.iter().enumerate() {
            if j != i && (*sup_mask & sub_mask) == sub_mask {
                let pc = sup_mask.count_ones();
                if best.is_none_or(|(_, bpc)| pc < bpc) {
                    best = Some((j, pc));
                }
            }
        }
        if let Some((target, _)) = best {
            let moved = std::mem::take(&mut groups[i].1);
            groups[target].1.extend(moved);
        }
    }
}

fn build_proj_block_plan(
    num_vars: usize,
    actions: &[PackedDirectAction<'_, '_>],
) -> Option<ProjBlockPlan> {
    if actions.len() < 4 || num_vars < 2 {
        return None;
    }
    let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
    for (idx, action) in actions.iter().enumerate() {
        let Some(mask) = action_read_mask(action) else {
            continue;
        };
        let ones = usize::try_from(mask.count_ones()).unwrap_or(usize::MAX);
        if ones == 0 || ones > MAX_READ_SLOTS || ones >= num_vars {
            continue;
        }
        if let Some((_, list)) = groups.iter_mut().find(|(m, _)| *m == mask) {
            list.push(idx);
        } else {
            groups.push((mask, vec![idx]));
        }
    }
    merge_singleton_proj_groups(&mut groups);
    let mut blocks = Vec::new();
    let mut covered = vec![false; actions.len()];
    let mut total_covered = 0_usize;
    for (mask, mut action_indices) in groups {
        if action_indices.len() < 4 {
            continue;
        }
        action_indices.sort_unstable();
        let Some(read_slots) = mask_to_slots(mask) else {
            continue;
        };
        for &idx in &action_indices {
            covered[idx] = true;
        }
        total_covered += action_indices.len();
        blocks.push(ProjBlock {
            read_slots,
            read_mask: mask,
            action_indices,
        });
    }
    if blocks.is_empty() || blocks.len() > 4 || total_covered < 4 {
        return None;
    }
    let (uncached_narrow, uncached_wide, has_uncached) = build_uncached_masks(&covered);
    Some(ProjBlockPlan {
        blocks,
        uncached_narrow,
        uncached_wide,
        has_uncached,
    })
}

fn build_uncached_masks(covered: &[bool]) -> (u64, [u64; SLOT_MASK_WORDS], bool) {
    let mut uncached_narrow = 0_u64;
    let mut uncached_wide = [0_u64; SLOT_MASK_WORDS];
    let mut has_uncached = false;
    for (idx, &is_cov) in covered.iter().enumerate() {
        if !is_cov {
            has_uncached = true;
            if idx < 64 {
                uncached_narrow |= 1_u64 << idx;
            }
            uncached_wide[idx / 64] |= 1_u64 << (idx % 64);
        }
    }
    (uncached_narrow, uncached_wide, has_uncached)
}

fn collect_single_slot_constraints(
    constraint_plan: &InvariantPlan<'_, '_>,
) -> Option<(Vec<(usize, u8)>, u64)> {
    let mut constraints = Vec::new();
    let mut constraint_slot_mask = 0_u64;
    for (idx, check) in constraint_plan.checks.iter().enumerate() {
        let mask = check.read_mask?;
        if mask.count_ones() != 1 {
            return None;
        }
        let slot = u8::try_from(mask.trailing_zeros()).ok()?;
        constraints.push((idx, slot));
        constraint_slot_mask |= mask;
    }
    Some((constraints, constraint_slot_mask))
}

fn compile_guard_vms<'r, 'a>(
    interned_guards: &[(GuardSpec, PlanExpr<'r, 'a>)],
    flat_env: &'r Environment<'r, 'a>,
    native: Native<'r>,
) -> Vec<Option<diodor_eval::vm::VmProgram>> {
    let empty_scope = LexicalScope::default();
    interned_guards
        .iter()
        .map(|(_, expr)| {
            if let Some(witnesses) = witnesses(expr.as_expr()) {
                return diodor_eval::vm::compile_expr(
                    &witnesses,
                    flat_env,
                    &empty_scope,
                    native,
                    false,
                );
            }
            diodor_eval::vm::compile_predicate(
                expr.as_expr(),
                flat_env,
                &empty_scope,
                native,
                false,
            )
        })
        .collect()
}

fn compile_write_vms<'r, 'a>(
    actions: &[PackedDirectAction<'r, 'a>],
    write_count: usize,
    flat_env: &'r Environment<'r, 'a>,
    native: Native<'r>,
) -> Vec<Option<diodor_eval::vm::VmProgram>> {
    let empty_scope = LexicalScope::default();
    let mut write_vms = Vec::with_capacity(write_count);
    write_vms.resize_with(write_count, || None);
    for action in actions {
        if let ActionBody::Decomposed { writes } = &action.body {
            for w in writes {
                write_vms[w.cache_idx] = diodor_eval::vm::compile_expr(
                    w.expr.as_expr(),
                    flat_env,
                    &empty_scope,
                    native,
                    false,
                );
            }
        }
    }
    write_vms
}

impl<'r, 'a> PackedDirectPlan<'r, 'a> {
    pub(in super::super) fn build(
        flat_next: &'r Expr<'a>,
        flat_env: &'r Environment<'r, 'a>,
        phys_names: &'a [String],
        global_ops_slice: &'r [GlobalOpEntry<'a>],
        native: Native<'r>,
        compiled_next: &CompiledNext<'r, 'a>,
        constraint_plan: &InvariantPlan<'r, 'a>,
    ) -> Option<Self> {
        let num_vars = phys_names.len();
        if num_vars == 0 || num_vars > 64 {
            return None;
        }
        let (constraints, constraint_slot_mask) = collect_single_slot_constraints(constraint_plan)?;
        let global_ops: GlobalOpMap<'r, 'a> = global_ops_slice
            .iter()
            .map(|(_, name, params, body)| (*name, (params.as_slice(), body)))
            .collect();
        let mut leaves = Vec::new();
        if !unroll_top_level_or(flat_next, &global_ops, &mut leaves, 0)
            || leaves.is_empty()
            || leaves.len() > MAX_PACKED_DIRECT_ACTIONS
        {
            return None;
        }
        let expected_actions = compiled_next.actions().count();
        let var_index: HashMap<&'a str, usize> = phys_names
            .iter()
            .enumerate()
            .map(|(idx, name)| (name.as_str(), idx))
            .collect();
        let mut state = BuildState {
            flat_env,
            native,
            num_vars,
            global_ops,
            var_index,
            interned_guards: Vec::new(),
            write_count: 0,
            compiled_count: 0,
        };
        let mut actions = Vec::with_capacity(leaves.len());
        let mut next_ord = 0_usize;
        let mut has_fast_action = false;
        for &leaf in &leaves {
            let (action, count) = state.build_action(next_ord, leaf)?;
            has_fast_action |= !matches!(action.body, ActionBody::Fallback { .. });
            next_ord += count;
            actions.push(action);
        }
        if !has_fast_action || next_ord != expected_actions {
            return None;
        }
        let guard_index = build_bitmask_guard_index(num_vars, &mut actions, flat_env, native);
        Some(Self {
            plan_id: NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            num_vars,
            proj_blocks: build_proj_block_plan(num_vars, &actions),
            guard_count: state.interned_guards.len(),
            guard_vms: compile_guard_vms(&state.interned_guards, flat_env, native),
            guard_index,
            write_count: state.write_count,
            write_vms: compile_write_vms(&actions, state.write_count, flat_env, native),
            compiled_count: state.compiled_count,
            actions,
            constraints,
            constraint_slot_mask,
        })
    }
}
