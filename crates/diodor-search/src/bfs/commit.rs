use std::ops::Range;
use std::sync::Arc;

use crate::layer_dedup::PackedRowDedup;
use crate::{
    Edge, ErrorTrace, NativeErrorKind, Node, Observer, Outcome, Phase, Predecessor, ProviderError,
    StateId, TransitionProvider, Violation,
};

use super::layer_batch::{
    LayerCommit, LayerEntry, PackedRowEntry, commit_eval_error, replay_effects,
};
use super::parallel::{
    CheckedMessage, ChunkSlot, FastDedupWinnerMsg, FastKeyDedupWinnerMsg, FastKnownPriorMsg,
    FastKnownPriorSharedMsg, FastSymFpWinnerMsg, FastUnseenDirectMsg, FrozenStates,
    PACKED_PARENT_END_BIT, PreparedCandidate, WorkerDecision,
};
use super::trace::first_predecessor;
use super::{EvalResult, NextEdge, SearchResult};

pub(super) type CheckOutcome<P> = (
    Vec<<P as TransitionProvider>::Effect>,
    EvalResult<P, Option<<P as TransitionProvider>::Property>>,
);

pub(super) type OptionalCheckOutcome<P> = (
    Vec<<P as TransitionProvider>::Effect>,
    Option<EvalResult<P, Option<<P as TransitionProvider>::Property>>>,
);

struct ResolvedDecision<P: TransitionProvider> {
    admitted: bool,
    target_id: Option<StateId>,
    new: bool,
    pre_shared: Option<Arc<P::State>>,
    violation: Option<Violation<P::Property>>,
}

pub(super) fn drain_checked_chunk<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    commit: &mut LayerCommit<'_, P, O, F, S>,
    slot: &ChunkSlot<CheckedMessage<P>>,
    local_batch: &mut Vec<CheckedMessage<P>>,
    range: Range<usize>,
    head: &mut usize,
    check_deadlock: bool,
) -> SearchResult<P> {
    let mut cur = range.start;
    *head = cur + 1;
    let mut before = *commit.generated;
    let mut finished = false;
    while !finished {
        finished = slot.take_batch(local_batch);
        for message in local_batch.drain(..) {
            match message {
                CheckedMessage::ParentEnd(prior_count) => {
                    *commit.generated += prior_count;
                    if *commit.generated == before && check_deadlock {
                        return Err(Outcome::Violation {
                            kind: Violation::Deadlock,
                            witness: Some(commit.frozen_states.trace(StateId(cur))),
                        });
                    }
                    cur += 1;
                    if cur < range.end {
                        *head = cur + 1;
                        before = *commit.generated;
                    }
                }
                CheckedMessage::PriorParents(parents, generated) => {
                    *commit.generated += generated;
                    cur += usize::try_from(parents).unwrap_or(0);
                    *head = (cur + 1).min(range.end);
                    if cur < range.end {
                        before = *commit.generated;
                    }
                }
                CheckedMessage::FastPackedRowWinner {
                    hash,
                    entry_idx,
                    emit_seq,
                    action_ordinal,
                    priors,
                } => {
                    commit_packed_row_msg(
                        commit,
                        (hash, entry_idx, emit_seq, action_ordinal, priors),
                        range.end,
                        (&mut cur, head, &mut before),
                    );
                }
                other => commit_checked_message(commit, StateId(cur), other)?,
            }
        }
    }
    Ok(())
}

#[inline]
fn commit_packed_row_msg<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    commit: &mut LayerCommit<'_, P, O, F, S>,
    (hash, entry_idx, emit_seq, action_ordinal, priors): (u64, u32, u32, u16, u16),
    range_end: usize,
    (cur, head, before): (&mut usize, &mut usize, &mut usize),
) {
    *commit.generated += usize::from(priors);
    let raw_seq = emit_seq & !PACKED_PARENT_END_BIT;
    let order = ((u64::try_from(*cur).unwrap_or(0) << 24) | u64::from(raw_seq)) + 1;
    let shard_idx = PackedRowDedup::shard_index(hash);
    commit_fast_packed_row_winner(
        commit,
        StateId(*cur),
        action_ordinal,
        (hash, order, shard_idx, entry_idx),
    );
    if (emit_seq & PACKED_PARENT_END_BIT) != 0 {
        *cur += 1;
        if *cur < range_end {
            *head = *cur + 1;
            *before = *commit.generated;
        }
    }
}

fn commit_checked_message<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    commit: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    message: CheckedMessage<P>,
) -> SearchResult<P> {
    match message {
        CheckedMessage::Effect(effect) => commit.observer.try_effect(*effect)?,
        CheckedMessage::FastKnownPrior(msg) => {
            let FastKnownPriorMsg {
                edge,
                id,
                shared_target,
            } = *msg;
            commit_fast_known_prior(commit, parent, edge, id, shared_target)?;
        }
        CheckedMessage::FastKnownPriorShared(msg) => {
            let FastKnownPriorSharedMsg { action, id, target } = *msg;
            *commit.generated += 1;
            if let Some(edges) = commit.edges.as_deref_mut() {
                edges.push(Edge {
                    from: parent,
                    to: id,
                    target,
                    action: (commit.retain_edge_action)(action),
                });
            }
        }
        CheckedMessage::FastPriorCount(count) => {
            *commit.generated += count;
        }
        CheckedMessage::FastUnseenDirect(msg) => {
            let FastUnseenDirectMsg {
                edge,
                hash,
                inv_passed,
            } = *msg;
            commit_fast_unseen_direct(commit, parent, edge, hash, inv_passed)?;
        }
        CheckedMessage::FastDedupWinner(msg) => commit_fast_dedup_winner(commit, parent, *msg)?,
        CheckedMessage::FastKeyDedupWinner(msg) => {
            commit_fast_key_dedup_winner(commit, parent, *msg)?;
        }
        CheckedMessage::FastSymFpWinner(msg) => {
            commit_fast_sym_fp_winner(commit, parent, *msg)?;
        }
        CheckedMessage::Candidate(candidate) => {
            commit_prepared(commit, parent, *candidate)?;
        }
        CheckedMessage::Error(error) => {
            let res = commit_eval_error(commit.provider, commit.observer, Phase::Next, *error);
            if matches!(
                res,
                Err(Outcome::Error {
                    error: ProviderError::Native {
                        kind: NativeErrorKind::Assertion,
                        ..
                    },
                    ..
                })
            ) {
                *commit.error_trace =
                    Some(ErrorTrace::Behavior(commit.frozen_states.trace(parent)));
            }
            return res;
        }
        CheckedMessage::FastPackedRowWinner { .. }
        | CheckedMessage::ParentEnd(_)
        | CheckedMessage::PriorParents(_, _) => {}
    }
    Ok(())
}

fn commit_validation_error<P: TransitionProvider, O: Observer<P>, T>(
    provider: &P,
    observer: &mut O,
    frozen_states: FrozenStates<'_, P::State, P::Action>,
    error_trace: &mut Option<ErrorTrace<P::State, P::Action>>,
    parent: StateId,
    edge: NextEdge<P>,
    error: ProviderError<P::Error>,
) -> SearchResult<P, T> {
    let result = commit_eval_error::<P, O, T>(provider, observer, Phase::ValidateState, error);
    if matches!(
        result,
        Err(Outcome::Error {
            error: ProviderError::Native {
                kind: NativeErrorKind::IncompleteState,
                ..
            },
            ..
        })
    ) {
        *error_trace = Some(ErrorTrace::Behavior(frozen_states.trace_through(
            parent,
            Arc::new(edge.target),
            Arc::new(edge.action),
            None,
        )));
    }
    result
}

pub(super) fn eval_invariant_from_parent<P: TransitionProvider>(
    provider: &P,
    parent: &P::State,
    state: &P::State,
) -> CheckOutcome<P> {
    let mut effects = Vec::new();
    let result = provider.invariant_from_parent(parent, state, &mut |effect| {
        effects.push(effect);
    });
    (effects, result)
}

fn resolve_decision<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: NextEdge<P>,
    decision: WorkerDecision<P>,
) -> SearchResult<P, (NextEdge<P>, ResolvedDecision<P>)> {
    let resolved = match decision {
        WorkerDecision::ValidationError(error) => {
            return commit_validation_error(
                ctx.provider,
                ctx.observer,
                ctx.frozen_states,
                ctx.error_trace,
                parent,
                edge,
                error,
            );
        }
        WorkerDecision::StateConstraintError(error) => {
            return commit_eval_error(ctx.provider, ctx.observer, Phase::StateConstraint, error);
        }
        WorkerDecision::ActionConstraintError(error) => {
            return commit_eval_error(ctx.provider, ctx.observer, Phase::ActionConstraint, error);
        }
        WorkerDecision::VisitedKeyError(error) => {
            return commit_eval_error(ctx.provider, ctx.observer, Phase::VisitedKey, error);
        }
        WorkerDecision::Rejected {
            inv_effects,
            inv,
            act_effects,
            act,
        } => {
            let violation = commit_checks(
                ctx.provider,
                ctx.observer,
                ctx.frozen_states,
                parent,
                &edge,
                Some((inv_effects, inv)),
                (act_effects, act),
            )?;
            ResolvedDecision {
                admitted: false,
                target_id: None,
                new: false,
                pre_shared: None,
                violation,
            }
        }
        WorkerDecision::KnownPrior {
            id,
            shared_target,
            act_effects,
            act,
        } => {
            replay_effects::<P, O>(ctx.observer, act_effects)?;
            let violation = match act {
                Ok(property) => property.map(Violation::ActionProperty),
                Err(error) => {
                    return commit_eval_error(
                        ctx.provider,
                        ctx.observer,
                        Phase::ActionProperty,
                        error,
                    );
                }
            };
            ResolvedDecision {
                admitted: true,
                target_id: Some(id),
                new: false,
                pre_shared: shared_target,
                violation,
            }
        }
        WorkerDecision::UnseenInPrior {
            key,
            inv_check,
            act_check,
        } => resolve_unseen_in_prior(ctx, parent, &edge, key, inv_check, act_check)?,
        WorkerDecision::UnseenDirect {
            hash,
            inv_check,
            act_check,
        } => resolve_unseen_direct(ctx, parent, &edge, hash, inv_check, act_check)?,
        WorkerDecision::UnseenSymFp {
            canon_fp,
            cand_perm,
            inv_check,
            act_check,
        } => resolve_unseen_sym_fp(
            ctx,
            parent,
            &edge,
            (canon_fp, cand_perm),
            inv_check,
            act_check,
        )?,
    };
    Ok((edge, resolved))
}

fn resolve_unseen_direct<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: &NextEdge<P>,
    hash: u64,
    inv_check: Option<CheckOutcome<P>>,
    act_check: OptionalCheckOutcome<P>,
) -> SearchResult<P, ResolvedDecision<P>> {
    let (id, new) = if ctx.edges.is_some()
        && let Some(frozen_id) = ctx.frozen_direct_visited.get(hash, |id| {
            ctx.frozen_states
                .equals_direct(id, &edge.target, ctx.provider)
        }) {
        (frozen_id, false)
    } else {
        ctx.insert_layer_state(hash, &edge.target)
    };
    let inv = new.then(|| {
        inv_check.unwrap_or_else(|| {
            let parent_state = ctx.frozen_states.state(parent);
            eval_invariant_from_parent(ctx.provider, &parent_state, &edge.target)
        })
    });
    let violation = commit_checks(
        ctx.provider,
        ctx.observer,
        ctx.frozen_states,
        parent,
        edge,
        inv,
        act_check,
    )?;
    Ok(ResolvedDecision {
        admitted: true,
        target_id: Some(id),
        new,
        pre_shared: None,
        violation,
    })
}

fn resolve_unseen_in_prior<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: &NextEdge<P>,
    key: Arc<P::Key>,
    inv_check: Option<CheckOutcome<P>>,
    act_check: OptionalCheckOutcome<P>,
) -> SearchResult<P, ResolvedDecision<P>> {
    let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
    ctx.key_fallback_flags |= 1;
    let (id, new) = ctx.layer_visited.get_or_insert(key, next_id);
    let inv = new.then(|| {
        inv_check.unwrap_or_else(|| {
            let parent_state = ctx.frozen_states.state(parent);
            eval_invariant_from_parent(ctx.provider, &parent_state, &edge.target)
        })
    });
    let violation = commit_checks(
        ctx.provider,
        ctx.observer,
        ctx.frozen_states,
        parent,
        edge,
        inv,
        act_check,
    )?;
    Ok(ResolvedDecision {
        admitted: true,
        target_id: Some(id),
        new,
        pre_shared: None,
        violation,
    })
}

fn commit_fast_known_prior<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: NextEdge<P>,
    id: StateId,
    shared_target: Option<Arc<P::State>>,
) -> SearchResult<P> {
    *ctx.generated += 1;
    ctx.observer.try_raw_successor(parent, &edge)?;
    let Some(edges) = ctx.edges.as_deref_mut() else {
        return Ok(());
    };
    let target = shared_target.unwrap_or_else(|| Arc::new(edge.target));
    let action = (ctx.retain_edge_action)(edge.action);
    edges.push(Edge {
        from: parent,
        to: id,
        target,
        action,
    });
    Ok(())
}

fn commit_fast_unseen_direct<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: NextEdge<P>,
    hash: u64,
    inv_passed: bool,
) -> SearchResult<P> {
    ctx.had_fallback_candidate = true;
    *ctx.generated += 1;
    ctx.observer.try_raw_successor(parent, &edge)?;
    let (id, new) = if ctx.edges.is_some()
        && let Some(frozen_id) = ctx.frozen_direct_visited.get(hash, |id| {
            ctx.frozen_states
                .equals_direct(id, &edge.target, ctx.provider)
        }) {
        (frozen_id, false)
    } else {
        ctx.insert_layer_state(hash, &edge.target)
    };
    let violation = if new && !inv_passed {
        let parent_state = ctx.frozen_states.state(parent);
        let (inv_effects, inv) =
            eval_invariant_from_parent(ctx.provider, &parent_state, &edge.target);
        replay_effects::<P, O>(ctx.observer, inv_effects)?;
        match inv {
            Ok(property) => property.map(Violation::Invariant),
            Err(error) => {
                return commit_eval_error(ctx.provider, ctx.observer, Phase::Invariant, error);
            }
        }
    } else {
        None
    };
    let retain_edge = ctx.edges.is_some();
    if !new && !retain_edge && violation.is_none() {
        return Ok(());
    }
    let target = if !new && violation.is_none() {
        let canonical = if id.index() < ctx.layer_end {
            ctx.frozen_states.shared_state(id)
        } else {
            ctx.layer_entries[id.index() - ctx.layer_end].dense_state(ctx.dense_nodes)
        };
        if let Some(canonical) = canonical
            && (ctx.can_share_target)(&edge.target, canonical)
        {
            Arc::clone(canonical)
        } else {
            Arc::new(edge.target)
        }
    } else {
        Arc::new(edge.target)
    };
    let action = (ctx.retain_edge_action)(edge.action);
    if let Some((from, depth)) = first_predecessor(new, parent, |id| ctx.frozen_states.depth(id)) {
        ctx.push_dense(Node {
            state: Arc::clone(&target),
            depth,
            predecessor: Some(Predecessor {
                from,
                action: Arc::clone(&action),
            }),
        });
    }
    if let Some(edges) = ctx.edges.as_deref_mut() {
        edges.push(Edge {
            from: parent,
            to: id,
            target: Arc::clone(&target),
            action: Arc::clone(&action),
        });
    }
    if let Some(kind) = violation {
        if new {
            *ctx.violating_tail = true;
        }
        return Err(Outcome::Violation {
            kind,
            witness: Some(
                ctx.frozen_states
                    .trace_through(parent, target, action, Some(id)),
            ),
        });
    }
    Ok(())
}

pub(super) fn layer_entry_equals_state<P: TransitionProvider>(
    entry: LayerEntry,
    dense_nodes: &[Node<P::State, P::Action>],
    state: &P::State,
    provider: &P,
    frozen_states: FrozenStates<'_, P::State, P::Action>,
    packed_dedup: Option<&PackedRowDedup>,
) -> bool {
    match entry {
        LayerEntry::Dense(idx) => dense_nodes
            .get(usize::try_from(idx).unwrap_or(usize::MAX))
            .is_some_and(|node| provider.direct_states_equal(&node.state, state)),
        LayerEntry::Packed(p) => {
            let (Some(dedup), FrozenStates::Packed(packer)) = (packed_dedup, frozen_states) else {
                return false;
            };
            let mut row = Vec::new();
            dedup.copy_row(u16::from(p.shard_idx), p.entry_idx, &mut row);
            packer
                .decode_row(&row)
                .is_some_and(|decoded| provider.direct_states_equal(&decoded, state))
        }
    }
}

fn commit_fast_packed_row_winner<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    action_ordinal: u16,
    (hash, order, shard_idx, entry_idx): (u64, u64, u16, u32),
) {
    *ctx.generated += 1;
    let Some(packed_dedup) = ctx.packed_dedup else {
        return;
    };
    if !packed_dedup.is_winner(shard_idx, entry_idx, order) {
        return;
    }
    let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
    let from_u32 = u32::try_from(parent.index()).unwrap_or(u32::MAX);
    let shard_u8 = u8::try_from(shard_idx).unwrap_or(0);
    let entry = LayerEntry::Packed(PackedRowEntry {
        entry_idx,
        from: from_u32,
        action_ordinal,
        shard_idx: shard_u8,
    });
    if !ctx.had_fallback_candidate {
        ctx.layer_direct_visited.insert_unique(hash, next_id);
        *ctx.has_packed = true;
        ctx.layer_entries.push(entry);
        return;
    }
    let layer_end = ctx.layer_end;
    let layer_entries = &ctx.layer_entries;
    let dense_nodes = &ctx.dense_nodes;
    let provider = ctx.provider;
    let frozen_states = ctx.frozen_states;
    let has_alias = ctx.has_extensional_alias;
    let (_, new) = ctx.layer_direct_visited.get_or_insert(
        hash,
        |id| {
            let existing = layer_entries[id.index() - layer_end];
            if matches!(existing, LayerEntry::Packed(_)) && !has_alias {
                return false;
            }
            let FrozenStates::Packed(packer) = frozen_states else {
                return false;
            };
            let mut row = Vec::new();
            packed_dedup.copy_row(shard_idx, entry_idx, &mut row);
            packer.decode_row(&row).is_some_and(|state| {
                layer_entry_equals_state(
                    existing,
                    dense_nodes,
                    &state,
                    provider,
                    frozen_states,
                    Some(packed_dedup),
                )
            })
        },
        next_id,
    );
    if new {
        *ctx.has_packed = true;
        ctx.layer_entries.push(entry);
    }
}

fn is_dedup_winner<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    (order, shard_idx, entry_idx, from_packed): (u64, u16, u32, bool),
) -> bool {
    if from_packed {
        ctx.packed_dedup
            .is_none_or(|d| d.is_winner(shard_idx, entry_idx, order))
    } else {
        if ctx
            .layer_dedup
            .is_some_and(|d| !d.is_winner(shard_idx, entry_idx, order))
        {
            return false;
        }
        if ctx.packed_dedup.is_some() {
            ctx.had_fallback_candidate = true;
        }
        true
    }
}

fn finish_dedup_winner_commit<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    id: StateId,
    (state, action): (Arc<P::State>, P::Action),
    inv_check: Option<Box<CheckOutcome<P>>>,
) -> SearchResult<P> {
    let violation = if let Some(inv_box) = inv_check {
        let (inv_effects, inv) = *inv_box;
        replay_effects::<P, O>(ctx.observer, inv_effects)?;
        match inv {
            Ok(property) => property.map(Violation::Invariant),
            Err(error) => {
                return commit_eval_error(ctx.provider, ctx.observer, Phase::Invariant, error);
            }
        }
    } else {
        None
    };
    let action = (ctx.retain_edge_action)(action);
    if let Some((from, depth)) = first_predecessor(true, parent, |id| ctx.frozen_states.depth(id)) {
        ctx.push_dense(Node {
            state: Arc::clone(&state),
            depth,
            predecessor: Some(Predecessor {
                from,
                action: Arc::clone(&action),
            }),
        });
    }
    if let Some(kind) = violation {
        *ctx.violating_tail = true;
        return Err(Outcome::Violation {
            kind,
            witness: Some(
                ctx.frozen_states
                    .trace_through(parent, state, action, Some(id)),
            ),
        });
    }
    Ok(())
}

fn commit_fast_dedup_winner<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    msg: FastDedupWinnerMsg<P>,
) -> SearchResult<P> {
    let FastDedupWinnerMsg {
        state,
        action,
        hash,
        order,
        shard_idx,
        entry_idx,
        from_packed,
        inv_check,
    } = msg;
    *ctx.generated += 1;
    if !is_dedup_winner(ctx, (order, shard_idx, entry_idx, from_packed)) {
        return Ok(());
    }
    let id = if ctx.had_fallback_candidate {
        let (id, new) = ctx.insert_layer_state(hash, state.as_ref());
        if !new {
            return Ok(());
        }
        id
    } else {
        let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
        ctx.layer_direct_visited.insert_unique(hash, next_id);
        next_id
    };
    finish_dedup_winner_commit(ctx, parent, id, (state, action), inv_check)
}

fn resolve_unseen_sym_fp<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    edge: &NextEdge<P>,
    (canon_fp, cand_perm): (u128, u16),
    inv_check: Option<CheckOutcome<P>>,
    act_check: OptionalCheckOutcome<P>,
) -> SearchResult<P, ResolvedDecision<P>> {
    let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
    ctx.key_fallback_flags |= 2;
    let (layer_end, entries, dense_nodes, provider) = (
        ctx.layer_end,
        &ctx.layer_entries,
        &ctx.dense_nodes,
        ctx.provider,
    );
    let (id, new) = ctx.layer_sym_fp_visited.get_or_insert(
        canon_fp,
        cand_perm,
        |id, stored_perm| {
            entries[id.index() - layer_end]
                .dense_state(dense_nodes)
                .is_some_and(|st| {
                    provider.exact_sym_states_equal(&edge.target, cand_perm, st, stored_perm)
                })
        },
        next_id,
    );
    let inv = new.then(|| {
        inv_check.unwrap_or_else(|| {
            let parent_state = ctx.frozen_states.state(parent);
            eval_invariant_from_parent(ctx.provider, &parent_state, &edge.target)
        })
    });
    let violation = commit_checks(
        ctx.provider,
        ctx.observer,
        ctx.frozen_states,
        parent,
        edge,
        inv,
        act_check,
    )?;
    Ok(ResolvedDecision {
        admitted: true,
        target_id: Some(id),
        new,
        pre_shared: None,
        violation,
    })
}

fn commit_fast_sym_fp_winner<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    msg: FastSymFpWinnerMsg<P>,
) -> SearchResult<P> {
    let FastSymFpWinnerMsg {
        state,
        action,
        canon_fp,
        cand_perm,
        fp_hash,
        order,
        shard_idx,
        entry_idx,
        inv_check,
    } = msg;
    *ctx.generated += 1;
    if ctx
        .layer_sym_fp_dedup
        .is_some_and(|d| !d.is_winner(shard_idx, entry_idx, order))
    {
        return Ok(());
    }
    let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
    let id = if (ctx.key_fallback_flags & 2) != 0 {
        let (layer_end, entries, dense_nodes, provider) = (
            ctx.layer_end,
            &ctx.layer_entries,
            &ctx.dense_nodes,
            ctx.provider,
        );
        let (id, new) = ctx.layer_sym_fp_visited.get_or_insert(
            canon_fp,
            cand_perm,
            |id, stored_perm| {
                entries[id.index() - layer_end]
                    .dense_state(dense_nodes)
                    .is_some_and(|st| {
                        provider.exact_sym_states_equal(&state, cand_perm, st, stored_perm)
                    })
            },
            next_id,
        );
        if !new {
            return Ok(());
        }
        id
    } else {
        ctx.layer_sym_fp_visited
            .push_unique(fp_hash, canon_fp, next_id, cand_perm);
        next_id
    };
    finish_dedup_winner_commit(ctx, parent, id, (state, action), inv_check)
}

fn commit_fast_key_dedup_winner<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    msg: FastKeyDedupWinnerMsg<P>,
) -> SearchResult<P> {
    let FastKeyDedupWinnerMsg {
        state,
        action,
        key,
        key_hash,
        order,
        shard_idx,
        entry_idx,
        inv_check,
    } = msg;
    *ctx.generated += 1;
    if ctx
        .layer_key_dedup
        .is_some_and(|d| !d.is_winner(shard_idx, entry_idx, order))
    {
        return Ok(());
    }
    let next_id = StateId(ctx.layer_end + ctx.layer_entries.len());
    let id = if (ctx.key_fallback_flags & 1) != 0 {
        let (id, new) = ctx.layer_visited.get_or_insert(key, next_id);
        if !new {
            return Ok(());
        }
        id
    } else {
        ctx.layer_visited.push_unique(key_hash, key, next_id);
        next_id
    };
    finish_dedup_winner_commit(ctx, parent, id, (state, action), inv_check)
}

fn commit_prepared<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool,
>(
    ctx: &mut LayerCommit<'_, P, O, F, S>,
    parent: StateId,
    candidate: PreparedCandidate<P>,
) -> SearchResult<P> {
    ctx.had_fallback_candidate = true;
    *ctx.generated += 1;
    ctx.observer.try_raw_successor(parent, &candidate.edge)?;
    replay_effects::<P, O>(ctx.observer, candidate.pre_effects)?;

    let (
        edge,
        ResolvedDecision {
            admitted,
            target_id,
            new,
            pre_shared,
            violation,
        },
    ) = resolve_decision(ctx, parent, candidate.edge, candidate.decision)?;

    let retain_edge = admitted && ctx.edges.is_some();
    if !new && !retain_edge && violation.is_none() {
        return Ok(());
    }

    let target = if let Some(shared) = pre_shared
        && violation.is_none()
    {
        shared
    } else if !new
        && violation.is_none()
        && let Some(to) = target_id
    {
        let canonical = if to.index() < ctx.layer_end {
            ctx.frozen_states.shared_state(to)
        } else {
            ctx.layer_entries[to.index() - ctx.layer_end].dense_state(ctx.dense_nodes)
        };
        if let Some(canonical) = canonical
            && (ctx.can_share_target)(&edge.target, canonical)
        {
            Arc::clone(canonical)
        } else {
            Arc::new(edge.target)
        }
    } else {
        Arc::new(edge.target)
    };
    let action = (ctx.retain_edge_action)(edge.action);
    if let Some((from, depth)) = first_predecessor(new, parent, |id| ctx.frozen_states.depth(id)) {
        ctx.push_dense(Node {
            state: Arc::clone(&target),
            depth,
            predecessor: Some(Predecessor {
                from,
                action: Arc::clone(&action),
            }),
        });
    }
    if let (Some(to), Some(edges)) = (target_id, ctx.edges.as_deref_mut()) {
        edges.push(Edge {
            from: parent,
            to,
            target: Arc::clone(&target),
            action: Arc::clone(&action),
        });
    }
    if let Some(kind) = violation {
        if new {
            *ctx.violating_tail = true;
        }
        return Err(Outcome::Violation {
            kind,
            witness: Some(
                ctx.frozen_states
                    .trace_through(parent, target, action, target_id),
            ),
        });
    }
    Ok(())
}

fn commit_checks<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    observer: &mut O,
    frozen_states: FrozenStates<'_, P::State, P::Action>,
    parent: StateId,
    edge: &NextEdge<P>,
    inv_check: Option<CheckOutcome<P>>,
    (act_effects, act): OptionalCheckOutcome<P>,
) -> SearchResult<P, Option<Violation<P::Property>>> {
    if let Some((inv_effects, inv)) = inv_check {
        replay_effects::<P, O>(observer, inv_effects)?;
        match inv {
            Ok(Some(property)) => return Ok(Some(Violation::Invariant(property))),
            Ok(None) => {}
            Err(error) => return commit_eval_error(provider, observer, Phase::Invariant, error),
        }
    }
    if let Some(act) = act {
        replay_effects::<P, O>(observer, act_effects)?;
        match act {
            Ok(property) => Ok(property.map(Violation::ActionProperty)),
            Err(error) => commit_eval_error(provider, observer, Phase::ActionProperty, error),
        }
    } else {
        let parent_state = frozen_states.state(parent);
        let mut written = Ok(());
        let res = provider.action_property(&parent_state, edge, &mut |effect| {
            if written.is_ok() {
                written = observer.try_effect(effect);
            }
        });
        written?;
        match res {
            Ok(property) => Ok(property.map(Violation::ActionProperty)),
            Err(error) => commit_eval_error(provider, observer, Phase::ActionProperty, error),
        }
    }
}
