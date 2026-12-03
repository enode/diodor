use std::ops::ControlFlow;

use diodor_eval::Context;
use diodor_eval::relation::{self, Relation};

use super::super::caches::FAMILY_PRIOR_U8_CAP;
use super::super::{Action, Result, State};
use super::ReducedFastProvider;
use super::driver::{
    ReducedDeltaConfig, SymFpParentGuard, attach_reduced_packed_row, build_reduced_delta_config,
    flush_pending_priors, handle_reduced_candidate_event, handle_reduced_delta,
};
use super::fp128_parent::SymmetryFp128Parent;

fn compute_parent_stabilizer(
    group: &diodor_values::SymmetryGroup,
    env_slots: &[usize],
    parent_slots: &[Option<diodor_values::Value>],
    fp_parent: &mut SymmetryFp128Parent,
) -> bool {
    fp_parent.stabilizer_perms.clear();
    if env_slots.is_empty() || env_slots.len() > 64 {
        return false;
    }
    let Some(first) = parent_slots.get(env_slots[0]).and_then(Option::as_ref) else {
        return false;
    };
    let mut ordered = [first; 64];
    for (loader_slot, &env_slot) in env_slots.iter().enumerate() {
        let Some(val) = parent_slots.get(env_slot).and_then(Option::as_ref) else {
            return false;
        };
        ordered[loader_slot] = val;
    }
    let precomputed_sig = fp_parent
        .sig_state
        .is_valid()
        .then_some(fp_parent.parent_sig.parent_sig_slice());
    group.stabilizer_with_sig(
        &ordered[..env_slots.len()],
        precomputed_sig,
        &mut fp_parent.stabilizer_perms,
    )
}

fn eval_pruned_member<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    (provider, relation): (&P, &Relation<'m>),
    (compiled, actions): (&relation::CompiledNext<'m, 'p>, &[Option<Action>]),
    context: Context<'_, '_, '_>,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    delta_cfg: &ReducedDeltaConfig<'_>,
    (fp_parent, pending_priors): (&mut SymmetryFp128Parent, &mut usize),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<(ControlFlow<()>, usize, bool)> {
    let mut member_count = 0_usize;
    let mut had_effect = false;
    let flow = relation
        .next_compiled_delta_complete(compiled, context, |event| match event {
            relation::DirectEvent::GroupBegin { .. } | relation::DirectEvent::GroupEnd { .. } => {
                ControlFlow::Continue(())
            }
            relation::DirectEvent::Delta { updates, action } => {
                member_count += 1;
                handle_reduced_delta(
                    provider,
                    actions,
                    (state, parent_slots),
                    delta_cfg,
                    (updates, action),
                    (fp_parent, pending_priors),
                    sink,
                )
            }
            relation::DirectEvent::Candidate(candidate) => {
                member_count += 1;
                handle_reduced_candidate_event(
                    provider,
                    actions,
                    (state, parent_slots),
                    delta_cfg,
                    &candidate,
                    (fp_parent, pending_priors),
                    sink,
                )
            }
            relation::DirectEvent::Effect(effect) => {
                had_effect = true;
                fp_parent.clear_last_delta();
                if flush_pending_priors(pending_priors, sink).is_break() {
                    return ControlFlow::Break(());
                }
                sink.emit(diodor_search::FastNextEvent::Effect(
                    provider.format_effect(effect, provider.next_owner()),
                ))
            }
        })
        .map_err(|failure| provider.map_next_failure(failure))?;
    Ok((flow, member_count, had_effect))
}

type CompiledActionMember<'m, 'p> = (relation::CompiledNext<'m, 'p>, Vec<Option<Action>>);

fn eval_pruned_family<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    (provider, relation): (&P, &Relation<'m>),
    (members, perm_table, n): (&[CompiledActionMember<'m, 'p>], &[u16], usize),
    context: Context<'_, '_, '_>,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    delta_cfg: &ReducedDeltaConfig<'_>,
    (fp_parent, pending_priors): (&mut SymmetryFp128Parent, &mut usize),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<ControlFlow<()>> {
    let mut rep_of_inline = [u16::MAX; 64];
    let mut rep_count_inline = [0_usize; 64];
    let mut rep_of_heap = Vec::new();
    let mut rep_count_heap = Vec::new();
    let (rep_of, rep_count): (&mut [u16], &mut [usize]) = if n <= 64 {
        (&mut rep_of_inline[..n], &mut rep_count_inline[..n])
    } else {
        rep_of_heap.resize(n, u16::MAX);
        rep_count_heap.resize(n, 0);
        (&mut rep_of_heap[..n], &mut rep_count_heap[..n])
    };
    for (m, (compiled, actions)) in members.iter().enumerate() {
        if rep_of[m] != u16::MAX {
            *pending_priors += rep_count[usize::from(rep_of[m])];
            continue;
        }
        let (flow, member_count, had_effect) = eval_pruned_member(
            (provider, relation),
            (compiled, actions),
            context,
            (state, parent_slots),
            delta_cfg,
            (fp_parent, pending_priors),
            sink,
        )?;
        if flow.is_break() {
            return Ok(ControlFlow::Break(()));
        }
        if !had_effect {
            rep_count[m] = member_count;
            if let Ok(m_u16) = u16::try_from(m) {
                for &p in &fp_parent.stabilizer_perms {
                    let img = usize::from(perm_table[p * n + m]);
                    if img > m && rep_of[img] == u16::MAX {
                        rep_of[img] = m_u16;
                    }
                }
            }
        }
    }
    Ok(ControlFlow::Continue(()))
}

fn eval_pruned_groups<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    (provider, relation): (&P, &Relation<'m>),
    groups: &[super::super::flatten::sym_prune::SymActionGroup<'m, 'p>],
    context: Context<'_, '_, '_>,
    (state, parent_slots): (&State, &[Option<diodor_values::Value>]),
    delta_cfg: &ReducedDeltaConfig<'_>,
    (fp_parent, pending_priors): (&mut SymmetryFp128Parent, &mut usize),
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<ControlFlow<()>> {
    for group in groups {
        let flow = match group {
            super::super::flatten::sym_prune::SymActionGroup::Single { compiled, actions } => {
                eval_pruned_member(
                    (provider, relation),
                    (compiled, actions),
                    context,
                    (state, parent_slots),
                    delta_cfg,
                    (fp_parent, pending_priors),
                    sink,
                )?
                .0
            }
            super::super::flatten::sym_prune::SymActionGroup::Family {
                members,
                perm_table,
                num_members,
            } => eval_pruned_family(
                (provider, relation),
                (members, perm_table, *num_members),
                context,
                (state, parent_slots),
                delta_cfg,
                (fp_parent, pending_priors),
                sink,
            )?,
        };
        if flow.is_break() {
            return Ok(ControlFlow::Break(()));
        }
    }
    Ok(ControlFlow::Continue(()))
}

/// Stabilizer-pruned successor generation for flattened symmetry models.
///
/// Computes `Stab(s) = { pi in G : pi(s) == s }` once per parent state `s`
/// and evaluates only orbit-minimal disjuncts of each `G`-equivariant action
/// family in TLC enumeration order. Non-minimal disjuncts `b = pi(r)` (`r < b`)
/// are skipped completely and contribute `rep_count[r]` to `pending_priors`.
pub(in crate::provider) fn next_fast_reduced_pruned<'m, 'p: 'm, P: ReducedFastProvider<'m, 'p>>(
    provider: &P,
    (full_compiled, full_actions): (&relation::CompiledNext<'m, 'p>, &[Option<Action>]),
    plan: &super::super::flatten::sym_prune::SymActionPlan<'m, 'p>,
    state: &State,
    parent_slots: &[Option<diodor_values::Value>],
    sink: &mut dyn diodor_search::FastNextSink<State, Action, String>,
) -> Result<()> {
    provider.clear_online_edgeless();
    provider.require_uncaptured_next()?;
    let empty = State::new();
    let relation = Relation::new(provider.native());
    let mut row_u8_buf = [0_u8; FAMILY_PRIOR_U8_CAP];
    let mut row_u16_buf = [0_u16; FAMILY_PRIOR_U8_CAP];
    let context = attach_reduced_packed_row(
        Context::new(provider.env(), state).with_next(&empty),
        sink,
        &mut row_u8_buf,
        &mut row_u16_buf,
    );
    let delta_cfg = build_reduced_delta_config(provider, parent_slots.len(), sink);
    let mut fp_guard = SymFpParentGuard::acquire();
    let fp_parent = fp_guard.as_mut();
    let has_stab = provider
        .symmetry_group_and_slots()
        .is_some_and(|(group, env_slots)| {
            fp_parent.ensure_packed_parent(sink);
            fp_parent.ensure_orbit_sig(group, env_slots, parent_slots);
            compute_parent_stabilizer(group, env_slots, parent_slots, fp_parent)
        })
        && !fp_parent.stabilizer_perms.is_empty();
    let mut pending_priors = 0_usize;
    let flow = if has_stab {
        eval_pruned_groups(
            (provider, &relation),
            &plan.groups,
            context,
            (state, parent_slots),
            &delta_cfg,
            (fp_parent, &mut pending_priors),
            sink,
        )?
    } else {
        eval_pruned_member(
            (provider, &relation),
            (full_compiled, full_actions),
            context,
            (state, parent_slots),
            &delta_cfg,
            (fp_parent, &mut pending_priors),
            sink,
        )?
        .0
    };
    if flow.is_continue() {
        let _flow = flush_pending_priors(&mut pending_priors, sink);
    }
    Ok(())
}
