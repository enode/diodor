use std::ops::ControlFlow;
use std::sync::Arc;

use crate::layer_dedup::{DedupOutcome, PackedRowDedup, PackedRowProbe, WorkerExactDedupCache};
use crate::{
    FastNextEvent, FastNextSink, Generation, PackedDeltaOp, ProviderError, StateId, StatePacker,
    TransitionProvider,
};

use super::commit::eval_invariant_from_parent;
use super::parallel::{
    CheckedMessage, ChunkRing, ChunkSlot, FastDedupWinnerMsg, FastKeyDedupWinnerMsg,
    FastKnownPriorSharedMsg, FastSymFpWinnerMsg, FastUnseenDirectMsg, FrozenStates,
    PACKED_PARENT_END_BIT, PreparedCandidate, SymFpDedupEntry, WorkerDecision, WorkerLayerCtx,
    prepare_message,
};
use super::serial::{
    PackedRowSlice, check_packed_delta_invariant, is_known_prior_candidate, pack_candidate_row,
    probe_packed_dedup_row,
};
use super::visited::{DirectVisited, WorkerLocalDedup};
use super::{EvalResult, FLUSH_THRESHOLD, NextEdge};

struct WorkerFastSink<'a, P: TransitionProvider, S> {
    ctx: &'a WorkerLayerCtx<'a, P, S>,
    slot: &'a ChunkSlot<CheckedMessage<P>>,
    parent_id: StateId,
    parent: Option<&'a P::State>,
    parent_hashes: Option<(u64, &'a [u64])>,
    buf: &'a mut Vec<CheckedMessage<P>>,
    scratch_row: &'a mut Vec<u32>,
    scratch_buf: &'a mut Option<P::State>,
    row_buf: &'a mut Vec<u32>,
    row_buf_u8: &'a mut Vec<u8>,
    local_dedup: &'a mut WorkerLocalDedup,
    exact_state_dedup: &'a mut WorkerExactDedupCache<P::State>,
    exact_key_dedup: &'a mut WorkerExactDedupCache<P::Key>,
    exact_sym_fp_dedup: &'a mut WorkerExactDedupCache<SymFpDedupEntry<P::State>>,
    pending_packed_win: Option<(u64, u64, u16, u32)>,
    pending_priors: usize,
    emit_seq: u32,
    last_prior_miss_hash: Option<u64>,
}

#[inline]
pub(super) fn is_known_prior_packed_row_u8<S, A>(
    frozen: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    hash: u64,
    row: &[u8],
) -> bool {
    frozen
        .get(hash, |id| packer.equals_packed_row_u8(id, row))
        .is_some()
}

#[inline]
pub(super) fn is_known_prior_packed_row_u16<S, A>(
    frozen: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    hash: u64,
    row: &[u16],
) -> bool {
    frozen
        .get(hash, |id| packer.equals_packed_row_u16(id, row))
        .is_some()
}

#[inline]
pub(super) fn is_known_prior_packed_row<S, A>(
    frozen: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    hash: u64,
    row: &[u32],
) -> bool {
    frozen
        .get(hash, |id| packer.equals_packed_row(id, row))
        .is_some()
}

impl<P: TransitionProvider, S> WorkerFastSink<'_, P, S> {
    const fn record_packed_prior(&mut self) {
        self.emit_seq = self.emit_seq.saturating_add(1);
        self.pending_priors += 1;
    }

    fn probe_same_layer_packed_row(
        &mut self,
        packed_dedup: &PackedRowDedup,
        packer: &dyn StatePacker<P::State, P::Action>,
        (hash, actual_dirty, packed_u8, action_ordinal): (u64, u64, bool, Option<u32>),
        op: &mut dyn FnMut(PackedDeltaOp<'_, P::State>) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let order = ((u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
            | u64::from(self.emit_seq))
            + 1;
        self.local_dedup.assert_monotonic_order(order);
        let (shard_idx, entry_idx) = match probe_packed_dedup_row(
            packed_dedup,
            (hash, order, packed_u8),
            self.row_buf_u8,
            self.row_buf,
        ) {
            PackedRowProbe::Winner {
                shard_idx,
                entry_idx,
            } => (shard_idx, entry_idx),
            PackedRowProbe::Duplicate => {
                self.local_dedup.insert_packed(
                    packed_u8,
                    hash,
                    self.row_buf_u8,
                    self.row_buf,
                    false,
                );
                self.record_packed_prior();
                return crate::PackedDeltaOutcome::HandledOther;
            }
            PackedRowProbe::Full => return crate::PackedDeltaOutcome::NotHandled,
        };
        let outcome = self.finish_packed_row_winner(
            packer,
            (actual_dirty, packed_u8, action_ordinal),
            (hash, order, shard_idx, entry_idx),
            op,
        );
        if outcome != crate::PackedDeltaOutcome::NotHandled {
            self.local_dedup
                .insert_packed(packed_u8, hash, self.row_buf_u8, self.row_buf, false);
        }
        outcome
    }

    fn finish_packed_u8_same_layer(
        &mut self,
        packed_dedup: &PackedRowDedup,
        packer: &dyn StatePacker<P::State, P::Action>,
        (hash, actual_dirty, action_ordinal): (u64, u64, Option<u32>),
        row_u8: &[u8],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let order = ((u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
            | u64::from(self.emit_seq))
            + 1;
        self.local_dedup.assert_monotonic_order(order);
        let (shard_idx, entry_idx) = match packed_dedup.probe_or_insert_u8(hash, order, row_u8) {
            PackedRowProbe::Winner {
                shard_idx,
                entry_idx,
            } => (shard_idx, entry_idx),
            PackedRowProbe::Duplicate => {
                self.local_dedup.insert(hash, row_u8, false);
                self.record_packed_prior();
                return crate::PackedDeltaOutcome::HandledOther;
            }
            PackedRowProbe::Full => return crate::PackedDeltaOutcome::NotHandled,
        };
        let inv_ok = action_ordinal.filter(|_| {
            check_packed_delta_invariant(
                self.ctx.provider,
                packer,
                (
                    self.parent_id,
                    self.parent,
                    actual_dirty,
                    PackedRowSlice::U8(row_u8),
                ),
                (self.scratch_row, self.scratch_buf),
                swap,
            )
        });
        let Some(ord) = inv_ok.filter(|&o| u16::try_from(o).is_ok()) else {
            self.pending_packed_win = Some((hash, order, shard_idx, entry_idx));
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let outcome = if self.push_packed_row_winner(ord, hash, entry_idx).is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        };
        self.local_dedup.insert(hash, row_u8, false);
        outcome
    }

    fn finish_packed_u16_same_layer(
        &mut self,
        packed_dedup: &PackedRowDedup,
        packer: &dyn StatePacker<P::State, P::Action>,
        (hash, actual_dirty, action_ordinal): (u64, u64, Option<u32>),
        row_u16: &[u16],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let order = ((u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
            | u64::from(self.emit_seq))
            + 1;
        self.local_dedup.assert_monotonic_order(order);
        let (shard_idx, entry_idx) = match packed_dedup.probe_or_insert_u16(hash, order, row_u16) {
            PackedRowProbe::Winner {
                shard_idx,
                entry_idx,
            } => (shard_idx, entry_idx),
            PackedRowProbe::Duplicate => {
                self.local_dedup.insert_u16(hash, row_u16, false);
                self.record_packed_prior();
                return crate::PackedDeltaOutcome::HandledOther;
            }
            PackedRowProbe::Full => return crate::PackedDeltaOutcome::NotHandled,
        };
        let inv_ok = action_ordinal.filter(|_| {
            check_packed_delta_invariant(
                self.ctx.provider,
                packer,
                (
                    self.parent_id,
                    self.parent,
                    actual_dirty,
                    PackedRowSlice::U16(row_u16),
                ),
                (self.scratch_row, self.scratch_buf),
                swap,
            )
        });
        let Some(ord) = inv_ok.filter(|&o| u16::try_from(o).is_ok()) else {
            self.pending_packed_win = Some((hash, order, shard_idx, entry_idx));
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let outcome = if self.push_packed_row_winner(ord, hash, entry_idx).is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        };
        self.local_dedup.insert_u16(hash, row_u16, false);
        outcome
    }

    fn finish_packed_u32_same_layer(
        &mut self,
        packed_dedup: &PackedRowDedup,
        packer: &dyn StatePacker<P::State, P::Action>,
        (hash, actual_dirty, action_ordinal): (u64, u64, Option<u32>),
        row_u32: &[u32],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let order = ((u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
            | u64::from(self.emit_seq))
            + 1;
        self.local_dedup.assert_monotonic_order(order);
        let (shard_idx, entry_idx) = match packed_dedup.probe_or_insert(hash, order, row_u32) {
            PackedRowProbe::Winner {
                shard_idx,
                entry_idx,
            } => (shard_idx, entry_idx),
            PackedRowProbe::Duplicate => {
                self.local_dedup.insert_u32(hash, row_u32, false);
                self.record_packed_prior();
                return crate::PackedDeltaOutcome::HandledOther;
            }
            PackedRowProbe::Full => return crate::PackedDeltaOutcome::NotHandled,
        };
        let inv_ok = action_ordinal.filter(|_| {
            check_packed_delta_invariant(
                self.ctx.provider,
                packer,
                (
                    self.parent_id,
                    self.parent,
                    actual_dirty,
                    PackedRowSlice::U32(row_u32),
                ),
                (self.scratch_row, self.scratch_buf),
                swap,
            )
        });
        let Some(ord) = inv_ok.filter(|&o| u16::try_from(o).is_ok()) else {
            self.pending_packed_win = Some((hash, order, shard_idx, entry_idx));
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let outcome = if self.push_packed_row_winner(ord, hash, entry_idx).is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        };
        self.local_dedup.insert_u32(hash, row_u32, false);
        outcome
    }

    fn finish_packed_row_winner(
        &mut self,
        packer: &dyn StatePacker<P::State, P::Action>,
        (dirty_mask, packed_u8, action_ordinal): (u64, bool, Option<u32>),
        (hash, order, shard_idx, entry_idx): (u64, u64, u16, u32),
        op: &mut dyn FnMut(PackedDeltaOp<'_, P::State>) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let row_slice = if packed_u8 {
            PackedRowSlice::U8(self.row_buf_u8.as_slice())
        } else {
            PackedRowSlice::U32(self.row_buf.as_slice())
        };
        let inv_ok = action_ordinal.filter(|_| {
            check_packed_delta_invariant(
                self.ctx.provider,
                packer,
                (self.parent_id, self.parent, dirty_mask, row_slice),
                (self.scratch_row, self.scratch_buf),
                &mut |buf| op(PackedDeltaOp::Swap(buf)),
            )
        });
        let Some(ord) = inv_ok.filter(|&o| u16::try_from(o).is_ok()) else {
            self.pending_packed_win = Some((hash, order, shard_idx, entry_idx));
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if self.push_packed_row_winner(ord, hash, entry_idx).is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        }
    }

    fn push_packed_row_winner(
        &mut self,
        action_ordinal: u32,
        hash: u64,
        entry_idx: u32,
    ) -> ControlFlow<()> {
        let priors = if let Ok(p) = u16::try_from(self.pending_priors) {
            self.pending_priors = 0;
            p
        } else {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
            0
        };
        let emit_seq = self.emit_seq;
        self.buf.push(CheckedMessage::FastPackedRowWinner {
            hash,
            entry_idx,
            emit_seq,
            action_ordinal: u16::try_from(action_ordinal).unwrap_or(u16::MAX),
            priors,
        });
        self.emit_seq = self.emit_seq.saturating_add(1);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    const fn next_emit_seq(&mut self) -> u32 {
        let seq = self.emit_seq;
        self.emit_seq = self.emit_seq.saturating_add(1);
        seq
    }
}

impl<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync> WorkerFastSink<'_, P, S> {
    fn probe_keyed_dedup(
        &mut self,
        dedup: &crate::layer_dedup::LayerDedupTable<P::Key>,
        raw_key: P::Key,
        key_hash: u64,
        order: u64,
    ) -> Option<(Arc<P::Key>, u16, u32)> {
        self.exact_key_dedup.assert_monotonic_order(order);
        if self.exact_key_dedup.contains(key_hash, |k| *k == raw_key) {
            return None;
        }
        match dedup.probe_or_insert(key_hash, order, raw_key, |a, b| a == b) {
            DedupOutcome::Duplicate(rejected) => {
                self.exact_key_dedup.insert_owned(key_hash, rejected);
                None
            }
            DedupOutcome::Tentative {
                state,
                shard_idx,
                entry_idx,
            } => {
                self.exact_key_dedup
                    .insert_shared(key_hash, Arc::clone(&state));
                Some((state, shard_idx, entry_idx))
            }
        }
    }

    fn emit_unseen_keyed_dedup(
        &mut self,
        dedup: &crate::layer_dedup::LayerDedupTable<P::Key>,
        edge: NextEdge<P>,
        raw_key: P::Key,
        seq: u32,
        prove_inv: &mut dyn FnMut() -> bool,
    ) -> ControlFlow<()> {
        let key_hash =
            std::hash::BuildHasher::hash_one(&super::visited::FastBuildHasher::default(), &raw_key);
        let order = (u64::try_from(self.parent_id.index()).unwrap_or(0) << 24) | u64::from(seq);
        let Some((key_arc, shard_idx, entry_idx)) =
            self.probe_keyed_dedup(dedup, raw_key, key_hash, order)
        else {
            self.pending_priors += 1;
            return ControlFlow::Continue(());
        };
        let state = Arc::new(edge.target);
        let inv_check = if prove_inv() {
            None
        } else {
            let owned_parent;
            let parent = if let Some(p) = self.parent {
                p
            } else {
                owned_parent = self.ctx.frozen_states.state(self.parent_id);
                &owned_parent
            };
            let (inv_effects, inv) = eval_invariant_from_parent(self.ctx.provider, parent, &state);
            if inv_effects.is_empty() && matches!(inv, Ok(None)) {
                None
            } else {
                Some(Box::new((inv_effects, inv)))
            }
        };
        if self.pending_priors > 0 {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
        }
        self.buf.push(CheckedMessage::FastKeyDedupWinner(Box::new(
            FastKeyDedupWinnerMsg {
                state,
                action: edge.action,
                key: key_arc,
                key_hash,
                order,
                shard_idx,
                entry_idx,
                inv_check,
            },
        )));
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        }
    }

    fn probe_sym_fp_dedup(
        &mut self,
        dedup: &crate::layer_dedup::LayerDedupTable<SymFpDedupEntry<P::State>>,
        target: P::State,
        (canon_fp, cand_perm, fp_hash, order): (u128, u16, u64, u64),
    ) -> Option<(Arc<P::State>, u16, u32)> {
        let provider = self.ctx.provider;
        self.exact_sym_fp_dedup.assert_monotonic_order(order);
        if self.exact_sym_fp_dedup.contains(fp_hash, |e| {
            e.0 == canon_fp && provider.exact_sym_states_equal(&target, cand_perm, &e.2, e.1)
        }) {
            return None;
        }
        let state = Arc::new(target);
        match dedup.probe_or_insert(fp_hash, order, (canon_fp, cand_perm, state), |a, b| {
            a.0 == b.0 && provider.exact_sym_states_equal(&b.2, b.1, &a.2, a.1)
        }) {
            DedupOutcome::Duplicate(rejected) => {
                self.exact_sym_fp_dedup.insert_owned(fp_hash, rejected);
                None
            }
            DedupOutcome::Tentative {
                state: entry_arc,
                shard_idx,
                entry_idx,
            } => {
                let state = Arc::clone(&entry_arc.2);
                self.exact_sym_fp_dedup.insert_shared(fp_hash, entry_arc);
                Some((state, shard_idx, entry_idx))
            }
        }
    }

    fn emit_unseen_sym_fp_dedup(
        &mut self,
        dedup: &crate::layer_dedup::LayerDedupTable<SymFpDedupEntry<P::State>>,
        edge: NextEdge<P>,
        (canon_fp, cand_perm, seq): (u128, u16, u32),
        prove_inv: &mut dyn FnMut() -> bool,
    ) -> ControlFlow<()> {
        let fp_hash = super::visited::sym_fp_hash(canon_fp);
        let order = (u64::try_from(self.parent_id.index()).unwrap_or(0) << 24) | u64::from(seq);
        let Some((state, shard_idx, entry_idx)) =
            self.probe_sym_fp_dedup(dedup, edge.target, (canon_fp, cand_perm, fp_hash, order))
        else {
            self.pending_priors += 1;
            return ControlFlow::Continue(());
        };
        let inv_check = if prove_inv() {
            None
        } else {
            let owned_parent;
            let parent = if let Some(p) = self.parent {
                p
            } else {
                owned_parent = self.ctx.frozen_states.state(self.parent_id);
                &owned_parent
            };
            let (inv_effects, inv) = eval_invariant_from_parent(self.ctx.provider, parent, &state);
            if inv_effects.is_empty() && matches!(inv, Ok(None)) {
                None
            } else {
                Some(Box::new((inv_effects, inv)))
            }
        };
        if self.pending_priors > 0 {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
        }
        self.buf.push(CheckedMessage::FastSymFpWinner(Box::new(
            FastSymFpWinnerMsg {
                state,
                action: edge.action,
                canon_fp,
                cand_perm,
                fp_hash,
                order,
                shard_idx,
                entry_idx,
                inv_check,
            },
        )));
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        }
    }

    fn emit_unseen_direct(
        &mut self,
        pending_win: Option<(u64, u64, u16, u32)>,
        edge: NextEdge<P>,
        hash: u64,
    ) -> CheckedMessage<P> {
        let seq = self.next_emit_seq();
        let owned_parent;
        let parent = if let Some(p) = self.parent {
            p
        } else {
            owned_parent = self.ctx.frozen_states.state(self.parent_id);
            &owned_parent
        };
        if let Some((win_hash, order, shard_idx, entry_idx)) = pending_win
            && win_hash == hash
        {
            return prepare_packed_dedup_winner(
                self.ctx,
                parent,
                edge,
                hash,
                (order, shard_idx, entry_idx),
            );
        }
        prepare_fast_unseen_direct_message(
            self.ctx,
            self.parent_id,
            seq,
            parent,
            edge,
            hash,
            self.exact_state_dedup,
        )
    }
}

impl<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>
    FastNextSink<P::State, P::Action, P::Effect> for WorkerFastSink<'_, P, S>
{
    #[inline]
    fn needs_prior_action(&self) -> bool {
        self.ctx.retain_edges
    }

    fn probe_prior_key(&mut self, key: &dyn std::any::Any) -> Option<StateId> {
        if self.ctx.retain_edges || self.ctx.observes_raw_successors {
            return None;
        }
        let key = key.downcast_ref::<P::Key>()?;
        self.ctx.frozen_visited.get(key)
    }

    fn probe_prior_key_by_hash(
        &mut self,
        key_hash_u64: u64,
        matches: &mut dyn FnMut(&dyn std::any::Any) -> bool,
    ) -> bool {
        if self.ctx.retain_edges || self.ctx.observes_raw_successors {
            return false;
        }
        if self
            .ctx
            .frozen_visited
            .probe_by_u64_hash(key_hash_u64, |k| matches(k))
            .is_some()
        {
            return true;
        }
        if let Some(dedup) = self.ctx.layer_key_dedup
            && self.emit_seq < (1 << 24)
            && self.parent_id.index() < (1 << 40)
        {
            let key_hash = std::hash::BuildHasher::hash_one(
                &super::visited::FastBuildHasher::default(),
                key_hash_u64,
            );
            if self.exact_key_dedup.contains(key_hash, |k| matches(k)) {
                return true;
            }
            let order = (u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
                | u64::from(self.emit_seq);
            return dedup.probe_existing_duplicate(key_hash, order, |k| matches(k));
        }
        false
    }

    fn emit_unseen_keyed(
        &mut self,
        edge: NextEdge<P>,
        key: Box<dyn std::any::Any>,
        prove_inv: &mut dyn FnMut() -> bool,
    ) -> Result<ControlFlow<()>, NextEdge<P>> {
        if self.ctx.retain_edges || self.ctx.observes_raw_successors {
            return Err(edge);
        }
        let Ok(raw_key_box) = key.downcast::<P::Key>() else {
            return Err(edge);
        };
        let raw_key = *raw_key_box;
        let seq = self.next_emit_seq();
        if let Some(dedup) = self.ctx.layer_key_dedup
            && seq < (1 << 24)
            && self.parent_id.index() < (1 << 40)
        {
            return Ok(self.emit_unseen_keyed_dedup(dedup, edge, raw_key, seq, prove_inv));
        }
        let key_arc = Arc::new(raw_key);
        let inv_check = if prove_inv() {
            Some((Vec::new(), Ok(None)))
        } else {
            let owned_parent;
            let parent = if let Some(p) = self.parent {
                p
            } else {
                owned_parent = self.ctx.frozen_states.state(self.parent_id);
                &owned_parent
            };
            Some(eval_invariant_from_parent(
                self.ctx.provider,
                parent,
                &edge.target,
            ))
        };
        if self.pending_priors > 0 {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
        }
        self.buf
            .push(CheckedMessage::Candidate(Box::new(PreparedCandidate {
                edge,
                pre_effects: Vec::new(),
                decision: WorkerDecision::UnseenInPrior {
                    key: key_arc,
                    inv_check,
                    act_check: (Vec::new(), Some(Ok(None))),
                },
            })));
        Ok(if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        })
    }

    #[inline]
    fn supports_sym_fp_exact(&self) -> bool {
        !self.ctx.retain_edges
            && !self.ctx.observes_raw_successors
            && !self.ctx.frozen_sym_fp_visited.is_empty()
    }

    fn probe_sym_fp_exact(
        &mut self,
        canon_fp: u128,
        matches_packed: &mut dyn FnMut(&dyn std::any::Any, StateId, u16) -> Option<bool>,
        matches_state: &mut dyn FnMut(&P::State, u16) -> bool,
    ) -> Option<bool> {
        if self.ctx.retain_edges
            || self.ctx.observes_raw_successors
            || self.ctx.frozen_sym_fp_visited.is_empty()
        {
            return None;
        }
        let frozen_states = self.ctx.frozen_states;
        let scratch_row = &mut *self.scratch_row;
        let scratch_buf = &mut *self.scratch_buf;
        if self
            .ctx
            .frozen_sym_fp_visited
            .get(canon_fp, |id, stored_perm| {
                if let FrozenStates::Packed(packer) = frozen_states {
                    if let Some(packer_any) = packer.as_any()
                        && let Some(eq) = matches_packed(packer_any, id, stored_perm)
                    {
                        return eq;
                    }
                    let stored = packer.decode_into(id, scratch_row, scratch_buf);
                    return matches_state(stored, stored_perm);
                }
                let stored = frozen_states.state(id);
                matches_state(&stored, stored_perm)
            })
            .is_some()
        {
            return Some(true);
        }
        if let Some(dedup) = self.ctx.layer_sym_fp_dedup
            && self.emit_seq < (1 << 24)
            && self.parent_id.index() < (1 << 40)
        {
            let fp_hash = super::visited::sym_fp_hash(canon_fp);
            if self
                .exact_sym_fp_dedup
                .contains(fp_hash, |e| e.0 == canon_fp && matches_state(&e.2, e.1))
            {
                return Some(true);
            }
            let order = (u64::try_from(self.parent_id.index()).unwrap_or(0) << 24)
                | u64::from(self.emit_seq);
            return Some(dedup.probe_existing_duplicate(fp_hash, order, |e| {
                e.0 == canon_fp && matches_state(&e.2, e.1)
            }));
        }
        Some(false)
    }

    fn emit_unseen_sym_fp_exact(
        &mut self,
        edge: NextEdge<P>,
        canon_fp: u128,
        cand_perm: u16,
        prove_inv: &mut dyn FnMut() -> bool,
    ) -> Result<ControlFlow<()>, NextEdge<P>> {
        if self.ctx.retain_edges
            || self.ctx.observes_raw_successors
            || self.ctx.frozen_sym_fp_visited.is_empty()
        {
            return Err(edge);
        }
        let seq = self.next_emit_seq();
        if let Some(dedup) = self.ctx.layer_sym_fp_dedup
            && seq < (1 << 24)
            && self.parent_id.index() < (1 << 40)
        {
            return Ok(self.emit_unseen_sym_fp_dedup(
                dedup,
                edge,
                (canon_fp, cand_perm, seq),
                prove_inv,
            ));
        }
        let inv_check = if prove_inv() {
            Some((Vec::new(), Ok(None)))
        } else {
            let owned_parent;
            let parent = if let Some(p) = self.parent {
                p
            } else {
                owned_parent = self.ctx.frozen_states.state(self.parent_id);
                &owned_parent
            };
            Some(eval_invariant_from_parent(
                self.ctx.provider,
                parent,
                &edge.target,
            ))
        };
        if self.pending_priors > 0 {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
        }
        self.buf
            .push(CheckedMessage::Candidate(Box::new(PreparedCandidate {
                edge,
                pre_effects: Vec::new(),
                decision: WorkerDecision::UnseenSymFp {
                    canon_fp,
                    cand_perm,
                    inv_check,
                    act_check: (Vec::new(), Some(Ok(None))),
                },
            })));
        Ok(if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        })
    }

    fn probe_prior_dense(
        &mut self,
        hash: u64,
        matches: &mut dyn FnMut(&P::State) -> bool,
    ) -> Option<Option<StateId>> {
        if self.ctx.retain_edges {
            return None;
        }
        let FrozenStates::Dense(nodes) = self.ctx.frozen_states else {
            return None;
        };
        let hit = self
            .ctx
            .frozen_direct_visited
            .get(hash, |id| matches(&nodes[id.index()].state));
        Some(hit)
    }

    fn probe_prior_packed(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> Option<Option<StateId>> {
        let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
            return None;
        };
        if dirty_mask == u64::MAX || !packer.supports_packed_delta() {
            if !self.ctx.frozen_direct_visited.contains_hash(hash) {
                return Some(None);
            }
            let _: &P::State =
                packer.decode_into(self.parent_id, self.scratch_row, self.scratch_buf);
            let Some(scratch) = self.scratch_buf.as_mut() else {
                return Some(None);
            };
            if !swap(scratch) {
                return Some(None);
            }
            let hit = self
                .ctx
                .frozen_direct_visited
                .get(hash, |id| packer.equals_packed(id, scratch));
            let _: bool = swap(scratch);
            return Some(hit);
        }
        let mut swapped = false;
        let hit = self.ctx.frozen_direct_visited.get(hash, |id| {
            if !swapped {
                // `equals_packed_delta` reads only `dirty_mask` slots from `scratch`
                // (overwritten by `swap`) and unchanged slots from `self.parent_id` in `packer`.
                let scratch = self
                    .scratch_buf
                    .get_or_insert_with(|| packer.decode(self.parent_id));
                if !swap(scratch) {
                    return false;
                }
                swapped = true;
            }
            self.scratch_buf.as_ref().is_some_and(|scratch| {
                packer.equals_packed_delta(id, self.parent_id, dirty_mask, scratch)
            })
        });
        if swapped && let Some(scratch) = self.scratch_buf.as_mut() {
            let _: bool = swap(scratch);
        }
        Some(hit)
    }

    #[inline]
    fn parent_slot_hashes(&self) -> Option<(u64, &[u64])> {
        self.parent_hashes
    }

    #[inline]
    fn packed_parent_hashes(&self) -> Option<(&dyn std::any::Any, StateId, u64, &[u64])> {
        let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
            return None;
        };
        let (parent_hash, slot_hashes) = self.parent_hashes?;
        Some((packer.as_any()?, self.parent_id, parent_hash, slot_hashes))
    }

    #[inline]
    fn with_split_packed_parent(
        &mut self,
        f: &mut crate::SplitPackedParentFn<'_, P::State, P::Action, P::Effect>,
    ) -> bool {
        let (packer_any, parent_id, parent_hash, slot_hashes) = {
            let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
                return false;
            };
            let (Some(packer_any), Some((parent_hash, slot_hashes))) =
                (packer.as_any(), self.parent_hashes)
            else {
                return false;
            };
            (packer_any, self.parent_id, parent_hash, slot_hashes)
        };
        f(packer_any, parent_id, parent_hash, slot_hashes, self);
        true
    }

    fn copy_parent_row_u8(&self, out: &mut [u8]) -> Option<(u64, usize)> {
        let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
            return None;
        };
        packer.copy_row_u8(self.parent_id, out)
    }

    fn copy_parent_row_u16(&self, out: &mut [u16]) -> Option<(u64, usize)> {
        let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
            return None;
        };
        packer.copy_row_u16(self.parent_id, out)
    }

    fn probe_prior_packed_delta_ids(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        slots: &[u8],
        out_ids: &[u16],
    ) -> Option<bool> {
        let FrozenStates::Packed(packer) = self.ctx.frozen_states else {
            return None;
        };
        if self.ctx.retain_edges
            || self.ctx.observes_raw_successors
            || self.emit_seq >= (1 << 24)
            || u32::try_from(self.parent_id.index()).is_err()
        {
            return None;
        }
        let parent = self.parent_id;
        if self
            .ctx
            .frozen_direct_visited
            .get(hash, |id| {
                packer.equals_packed_delta_ids(id, parent, dirty_mask, slots, out_ids)
            })
            .is_some()
        {
            self.last_prior_miss_hash = None;
            self.record_packed_prior();
            return Some(true);
        }
        self.last_prior_miss_hash = Some(hash);
        Some(false)
    }

    fn try_dedup_packed_u8(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u8: &[u8],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let prior_missed = self.last_prior_miss_hash.take() == Some(hash);
        self.pending_packed_win = None;
        let (Some(packed_dedup), FrozenStates::Packed(packer)) =
            (self.ctx.packed_dedup, self.ctx.frozen_states)
        else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX
            || self.emit_seq >= (1 << 24)
            || u32::try_from(self.parent_id.index()).is_err()
        {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if let Some(is_prior) = self.local_dedup.lookup(hash, row_u8) {
            self.record_packed_prior();
            return if is_prior {
                crate::PackedDeltaOutcome::KnownPrior
            } else {
                crate::PackedDeltaOutcome::HandledOther
            };
        }
        if !prior_missed
            && is_known_prior_candidate(
                self.ctx.frozen_direct_visited,
                packer,
                (hash, true, actual_dirty),
                (row_u8, &[]),
            )
        {
            self.local_dedup.insert(hash, row_u8, true);
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        self.finish_packed_u8_same_layer(
            packed_dedup,
            packer,
            (hash, actual_dirty, action_ordinal),
            row_u8,
            swap,
        )
    }

    fn try_dedup_packed_u16(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u16: &[u16],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let prior_missed = self.last_prior_miss_hash.take() == Some(hash);
        self.pending_packed_win = None;
        let (Some(packed_dedup), FrozenStates::Packed(packer)) =
            (self.ctx.packed_dedup, self.ctx.frozen_states)
        else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX
            || self.emit_seq >= (1 << 24)
            || u32::try_from(self.parent_id.index()).is_err()
        {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if let Some(is_prior) = self.local_dedup.lookup_u16(hash, row_u16) {
            self.record_packed_prior();
            return if is_prior {
                crate::PackedDeltaOutcome::KnownPrior
            } else {
                crate::PackedDeltaOutcome::HandledOther
            };
        }
        if !prior_missed
            && is_known_prior_packed_row_u16(self.ctx.frozen_direct_visited, packer, hash, row_u16)
        {
            self.local_dedup.insert_u16(hash, row_u16, true);
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        self.finish_packed_u16_same_layer(
            packed_dedup,
            packer,
            (hash, actual_dirty, action_ordinal),
            row_u16,
            swap,
        )
    }

    fn try_dedup_packed_u32(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u32: &[u32],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let prior_missed = self.last_prior_miss_hash.take() == Some(hash);
        self.pending_packed_win = None;
        let (Some(packed_dedup), FrozenStates::Packed(packer)) =
            (self.ctx.packed_dedup, self.ctx.frozen_states)
        else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX
            || self.emit_seq >= (1 << 24)
            || u32::try_from(self.parent_id.index()).is_err()
        {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if let Some(is_prior) = self.local_dedup.lookup_u32(hash, row_u32) {
            self.record_packed_prior();
            return if is_prior {
                crate::PackedDeltaOutcome::KnownPrior
            } else {
                crate::PackedDeltaOutcome::HandledOther
            };
        }
        if !prior_missed
            && is_known_prior_candidate(
                self.ctx.frozen_direct_visited,
                packer,
                (hash, false, actual_dirty),
                (&[], row_u32),
            )
        {
            self.local_dedup.insert_u32(hash, row_u32, true);
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        self.finish_packed_u32_same_layer(
            packed_dedup,
            packer,
            (hash, actual_dirty, action_ordinal),
            row_u32,
            swap,
        )
    }

    fn try_dedup_same_layer_packed(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        action_ordinal: Option<u32>,
        op: &mut dyn FnMut(PackedDeltaOp<'_, P::State>) -> bool,
    ) -> crate::PackedDeltaOutcome {
        self.pending_packed_win = None;
        let (Some(packed_dedup), FrozenStates::Packed(packer)) =
            (self.ctx.packed_dedup, self.ctx.frozen_states)
        else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if dirty_mask == u64::MAX
            || self.emit_seq >= (1 << 24)
            || u32::try_from(self.parent_id.index()).is_err()
        {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        let mut actual_dirty = dirty_mask;
        let Some(packed_u8) = pack_candidate_row(
            packer,
            self.parent_id,
            &mut actual_dirty,
            self.row_buf_u8,
            self.row_buf,
            op,
        ) else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if packed_u8 && actual_dirty == 0 {
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if let Some(is_prior) =
            self.local_dedup
                .lookup_packed(packed_u8, hash, self.row_buf_u8, self.row_buf)
        {
            self.record_packed_prior();
            return if is_prior {
                crate::PackedDeltaOutcome::KnownPrior
            } else {
                crate::PackedDeltaOutcome::HandledOther
            };
        }
        if is_known_prior_candidate(
            self.ctx.frozen_direct_visited,
            packer,
            (hash, packed_u8, actual_dirty),
            (self.row_buf_u8, self.row_buf),
        ) {
            self.local_dedup
                .insert_packed(packed_u8, hash, self.row_buf_u8, self.row_buf, true);
            self.record_packed_prior();
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        self.probe_same_layer_packed_row(
            packed_dedup,
            packer,
            (hash, actual_dirty, packed_u8, action_ordinal),
            op,
        )
    }

    #[inline]
    fn may_have_prior(&self, hash: u64) -> bool {
        self.ctx.frozen_direct_visited.contains_hash(hash)
    }

    fn probe_prior(&mut self, hash: u64, state: &P::State) -> Option<StateId> {
        let id = self.ctx.frozen_direct_visited.get(hash, |id| {
            self.ctx
                .frozen_states
                .equals_direct(id, state, self.ctx.provider)
        })?;
        if self.ctx.retain_edges {
            let canonical = self.ctx.frozen_states.shared_state(id)?;
            if !(self.ctx.can_share_target)(state, canonical) {
                return None;
            }
        }
        Some(id)
    }

    fn emit(&mut self, event: FastNextEvent<P::State, P::Action, P::Effect>) -> ControlFlow<()> {
        let pending_win = self.pending_packed_win.take();
        let message = match event {
            FastNextEvent::KnownPriorCount | FastNextEvent::ConstraintRejected => {
                self.pending_priors += 1;
                return ControlFlow::Continue(());
            }
            FastNextEvent::KnownPriorCountBatch(count) => {
                self.pending_priors += count;
                return ControlFlow::Continue(());
            }
            FastNextEvent::KnownPrior { id, action } => {
                if !self.ctx.retain_edges {
                    self.pending_priors += 1;
                    return ControlFlow::Continue(());
                }
                let Some(canonical) = self.ctx.frozen_states.shared_state(id) else {
                    self.pending_priors += 1;
                    return ControlFlow::Continue(());
                };
                CheckedMessage::FastKnownPriorShared(Box::new(FastKnownPriorSharedMsg {
                    action,
                    id,
                    target: Arc::clone(canonical),
                }))
            }
            FastNextEvent::UnseenDirect { edge, hash } => {
                self.emit_unseen_direct(pending_win, edge, hash)
            }
            FastNextEvent::Candidate(edge) => {
                let seq = self.next_emit_seq();
                let owned_parent;
                let parent = if let Some(p) = self.parent {
                    p
                } else {
                    owned_parent = self.ctx.frozen_states.state(self.parent_id);
                    &owned_parent
                };
                prepare_message(self.ctx, parent, (self.parent_id, seq), edge)
            }
            FastNextEvent::Effect(effect) => CheckedMessage::Effect(Box::new(effect)),
        };
        if let CheckedMessage::FastPriorCount(count) = message {
            self.pending_priors += count;
            return ControlFlow::Continue(());
        }
        if self.pending_priors > 0 {
            self.buf
                .push(CheckedMessage::FastPriorCount(self.pending_priors));
            self.pending_priors = 0;
        }
        self.buf.push(message);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.slot.push_events(self.buf)
        } else {
            ControlFlow::Continue(())
        }
    }
}

fn prepare_packed_dedup_winner<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    edge: NextEdge<P>,
    hash: u64,
    (order, shard_idx, entry_idx): (u64, u16, u32),
) -> CheckedMessage<P> {
    let state = Arc::new(edge.target);
    let (inv_effects, inv) = eval_invariant_from_parent(ctx.provider, parent, &state);
    let inv_check = if inv_effects.is_empty() && matches!(inv, Ok(None)) {
        None
    } else {
        Some(Box::new((inv_effects, inv)))
    };
    CheckedMessage::FastDedupWinner(Box::new(FastDedupWinnerMsg {
        state,
        action: edge.action,
        hash,
        order,
        shard_idx,
        entry_idx,
        from_packed: true,
        inv_check,
    }))
}

fn dedup_fast_unseen_direct<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    dedup: &crate::layer_dedup::LayerDedupTable<P::State>,
    (parent_id, emit_seq): (StateId, u32),
    parent: &P::State,
    edge: NextEdge<P>,
    hash: u64,
    exact_state_dedup: &mut WorkerExactDedupCache<P::State>,
) -> CheckedMessage<P> {
    let order = (u64::try_from(parent_id.index()).unwrap_or(0) << 24) | u64::from(emit_seq);
    exact_state_dedup.assert_monotonic_order(order);
    if exact_state_dedup.contains(hash, |s| ctx.provider.direct_states_equal(s, &edge.target)) {
        return CheckedMessage::FastPriorCount(1);
    }
    match dedup.probe_or_insert(hash, order, edge.target, |a, b| {
        ctx.provider.direct_states_equal(a, b)
    }) {
        DedupOutcome::Duplicate(rejected) => {
            exact_state_dedup.insert_owned(hash, rejected);
            CheckedMessage::FastPriorCount(1)
        }
        DedupOutcome::Tentative {
            state,
            shard_idx,
            entry_idx,
        } => {
            exact_state_dedup.insert_shared(hash, Arc::clone(&state));
            let (inv_effects, inv) = eval_invariant_from_parent(ctx.provider, parent, &state);
            let inv_check = if inv_effects.is_empty() && matches!(inv, Ok(None)) {
                None
            } else {
                Some(Box::new((inv_effects, inv)))
            };
            CheckedMessage::FastDedupWinner(Box::new(FastDedupWinnerMsg {
                state,
                action: edge.action,
                hash,
                order,
                shard_idx,
                entry_idx,
                from_packed: false,
                inv_check,
            }))
        }
    }
}

fn prepare_fast_unseen_direct_message<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent_id: StateId,
    emit_seq: u32,
    parent: &P::State,
    edge: NextEdge<P>,
    hash: u64,
    exact_state_dedup: &mut WorkerExactDedupCache<P::State>,
) -> CheckedMessage<P> {
    if let Some(dedup) = ctx.layer_dedup
        && emit_seq < (1 << 24)
        && parent_id.index() < (1 << 40)
    {
        return dedup_fast_unseen_direct(
            ctx,
            dedup,
            (parent_id, emit_seq),
            parent,
            edge,
            hash,
            exact_state_dedup,
        );
    }
    if ctx.claim_hash(hash) {
        let (inv_effects, inv) = eval_invariant_from_parent(ctx.provider, parent, &edge.target);
        if inv_effects.is_empty() && matches!(inv, Ok(None)) {
            return CheckedMessage::FastUnseenDirect(Box::new(FastUnseenDirectMsg {
                edge,
                hash,
                inv_passed: true,
            }));
        }
        return CheckedMessage::Candidate(Box::new(PreparedCandidate {
            edge,
            pre_effects: Vec::new(),
            decision: WorkerDecision::UnseenDirect {
                hash,
                inv_check: Some((inv_effects, inv)),
                act_check: (Vec::new(), Some(Ok(None))),
            },
        }));
    }
    CheckedMessage::FastUnseenDirect(Box::new(FastUnseenDirectMsg {
        edge,
        hash,
        inv_passed: false,
    }))
}

fn expand_raw_parent<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    slot: &ChunkSlot<CheckedMessage<P>>,
    parent_state: &P::State,
    buf: &mut Vec<CheckedMessage<P>>,
) -> (EvalResult<P, ()>, usize) {
    let mut pending = 0_usize;
    let res = ctx.provider.next(parent_state, &mut |event| {
        let message = match event {
            Generation::Effect(effect) => CheckedMessage::Effect(Box::new(effect)),
            Generation::Candidate(edge) => {
                prepare_message(ctx, parent_state, (StateId(0), 0), edge)
            }
        };
        if let CheckedMessage::FastPriorCount(count) = message {
            pending += count;
            return ControlFlow::Continue(());
        }
        if pending > 0 {
            buf.push(CheckedMessage::FastPriorCount(pending));
            pending = 0;
        }
        buf.push(message);
        if buf.len() >= FLUSH_THRESHOLD {
            slot.push_events(buf)
        } else {
            ControlFlow::Continue(())
        }
    });
    (res, pending)
}

struct ChunkAbortGuard<'a, M> {
    ring: &'a ChunkRing<M>,
    armed: bool,
}

impl<M> Drop for ChunkAbortGuard<'_, M> {
    fn drop(&mut self) {
        if self.armed {
            self.ring.close_all();
        }
    }
}

struct WorkerScratch<S, K> {
    prev_row: Vec<u32>,
    parent_slot_hashes: Vec<u64>,
    parent_hash: u64,
    packed_buf: Option<S>,
    scratch_row: Vec<u32>,
    scratch_buf: Option<S>,
    row_buf: Vec<u32>,
    row_buf_u8: Vec<u8>,
    local_dedup: WorkerLocalDedup,
    exact_state_dedup: WorkerExactDedupCache<S>,
    exact_key_dedup: WorkerExactDedupCache<K>,
    exact_sym_fp_dedup: WorkerExactDedupCache<SymFpDedupEntry<S>>,
}

impl<S, K> Default for WorkerScratch<S, K> {
    fn default() -> Self {
        Self {
            prev_row: Vec::new(),
            parent_slot_hashes: Vec::new(),
            parent_hash: 0,
            packed_buf: None,
            scratch_row: Vec::new(),
            scratch_buf: None,
            row_buf: Vec::new(),
            row_buf_u8: Vec::new(),
            local_dedup: WorkerLocalDedup::new(),
            exact_state_dedup: WorkerExactDedupCache::new(),
            exact_key_dedup: WorkerExactDedupCache::new(),
            exact_sym_fp_dedup: WorkerExactDedupCache::new(),
        }
    }
}

const fn new_worker_fast_sink<'a, P: TransitionProvider, S>(
    ctx: &'a WorkerLayerCtx<'a, P, S>,
    slot: &'a ChunkSlot<CheckedMessage<P>>,
    parent_id: StateId,
    parent: Option<&'a P::State>,
    parent_hashes: Option<(u64, &'a [u64])>,
    buf: &'a mut Vec<CheckedMessage<P>>,
    w: &'a mut WorkerScratch<P::State, P::Key>,
) -> WorkerFastSink<'a, P, S> {
    WorkerFastSink {
        ctx,
        slot,
        parent_id,
        parent,
        parent_hashes,
        buf,
        scratch_row: &mut w.scratch_row,
        scratch_buf: &mut w.scratch_buf,
        row_buf: &mut w.row_buf,
        row_buf_u8: &mut w.row_buf_u8,
        local_dedup: &mut w.local_dedup,
        exact_state_dedup: &mut w.exact_state_dedup,
        exact_key_dedup: &mut w.exact_key_dedup,
        exact_sym_fp_dedup: &mut w.exact_sym_fp_dedup,
        pending_packed_win: None,
        pending_priors: 0,
        emit_seq: 0,
        last_prior_miss_hash: None,
    }
}

fn expand_checked_parent_decoded<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    slot: &ChunkSlot<CheckedMessage<P>>,
    parent_id: StateId,
    buf: &mut Vec<CheckedMessage<P>>,
    w: &mut WorkerScratch<P::State, P::Key>,
) -> (Result<(), ProviderError<P::Error>>, usize) {
    let (parent_state, hashes_valid) = ctx.frozen_states.borrow_state_with_hashes(
        parent_id,
        &mut w.prev_row,
        &mut w.parent_slot_hashes,
        &mut w.parent_hash,
        &mut w.packed_buf,
    );
    if ctx.observes_raw_successors {
        return expand_raw_parent(ctx, slot, parent_state, buf);
    }
    let parent_hashes = hashes_valid.then_some((w.parent_hash, w.parent_slot_hashes.as_slice()));
    let mut sink = WorkerFastSink {
        ctx,
        slot,
        parent_id,
        parent: Some(parent_state),
        parent_hashes,
        buf,
        scratch_row: &mut w.scratch_row,
        scratch_buf: &mut w.scratch_buf,
        row_buf: &mut w.row_buf,
        row_buf_u8: &mut w.row_buf_u8,
        local_dedup: &mut w.local_dedup,
        exact_state_dedup: &mut w.exact_state_dedup,
        exact_key_dedup: &mut w.exact_key_dedup,
        exact_sym_fp_dedup: &mut w.exact_sym_fp_dedup,
        pending_packed_win: None,
        pending_priors: 0,
        emit_seq: 0,
        last_prior_miss_hash: None,
    };
    let res = ctx.provider.next_fast(parent_state, &mut sink);
    (res, sink.pending_priors)
}

fn commit_checked_parent_result<P: TransitionProvider>(
    slot: &ChunkSlot<CheckedMessage<P>>,
    buf: &mut Vec<CheckedMessage<P>>,
    before_len: usize,
    result: Result<(), ProviderError<P::Error>>,
    pending_priors: usize,
    closed: &mut bool,
) -> bool {
    if let Err(error) = result {
        if pending_priors > 0 {
            buf.push(CheckedMessage::FastPriorCount(pending_priors));
        }
        buf.push(CheckedMessage::Error(Box::new(error)));
        *closed = slot.push_events(buf).is_break();
        return false;
    }
    if pending_priors > 0 && buf.len() == before_len {
        if let Some(CheckedMessage::PriorParents(parents, gen_count)) = buf.last_mut()
            && *parents < u32::MAX
        {
            *parents += 1;
            *gen_count += pending_priors;
        } else {
            buf.push(CheckedMessage::PriorParents(1, pending_priors));
        }
    } else if buf.len() > before_len
        && let Some(CheckedMessage::FastPackedRowWinner {
            emit_seq, priors, ..
        }) = buf.last_mut()
        && let Ok(extra) = u16::try_from(pending_priors)
        && let Some(sum) = priors.checked_add(extra)
    {
        *priors = sum;
        *emit_seq |= PACKED_PARENT_END_BIT;
    } else {
        buf.push(CheckedMessage::ParentEnd(pending_priors));
    }
    if buf.len() >= FLUSH_THRESHOLD && slot.push_events(buf).is_break() {
        *closed = true;
        return false;
    }
    true
}

fn expand_checked_parent<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    slot: &ChunkSlot<CheckedMessage<P>>,
    parent_id: StateId,
    buf: &mut Vec<CheckedMessage<P>>,
    w: &mut WorkerScratch<P::State, P::Key>,
) -> (Result<(), ProviderError<P::Error>>, usize) {
    if !ctx.observes_raw_successors
        && !ctx.retain_edges
        && ctx.provider.supports_packed_direct()
        && let FrozenStates::Packed(packer) = ctx.frozen_states
        && let Some(packer_any) = packer.as_any()
    {
        let mut sink = new_worker_fast_sink(ctx, slot, parent_id, None, None, buf, w);
        if let Some(res) = ctx
            .provider
            .next_packed_direct(packer_any, parent_id, &mut sink)
        {
            return (res, sink.pending_priors);
        }
    }
    expand_checked_parent_decoded(ctx, slot, parent_id, buf, w)
}

fn try_run_checked_chunk_slice<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    slot: &ChunkSlot<CheckedMessage<P>>,
    range: std::ops::Range<usize>,
    buf: &mut Vec<CheckedMessage<P>>,
    scratch: &mut WorkerScratch<P::State, P::Key>,
    closed: &mut bool,
) -> bool {
    let FrozenStates::Packed(packer) = ctx.frozen_states else {
        return false;
    };
    let Some(packer_any) = packer.as_any() else {
        return false;
    };
    ctx.provider
        .next_packed_direct_slice(packer_any, range, &mut |parent_id, run| {
            let before_len = buf.len();
            let direct = {
                let mut sink = new_worker_fast_sink(ctx, slot, parent_id, None, None, buf, scratch);
                run(&mut sink).map(|res| (res, sink.pending_priors))
            };
            let (result, pending_priors) = direct.unwrap_or_else(|| {
                expand_checked_parent_decoded(ctx, slot, parent_id, buf, scratch)
            });
            commit_checked_parent_result(slot, buf, before_len, result, pending_priors, closed)
        })
}

pub(super) fn run_checked_chunk_worker<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ring: &ChunkRing<CheckedMessage<P>>,
    ctx: &WorkerLayerCtx<'_, P, S>,
) {
    ctx.provider.start_worker_layer();
    let mut buf = Vec::with_capacity(FLUSH_THRESHOLD + 8);
    let mut scratch = WorkerScratch::default();
    let ring_len = ring.slots.len();
    while let Some((chunk_idx, range)) = ring.claim_next() {
        let slot = &ring.slots[chunk_idx % ring_len];
        if slot.wait_turn(chunk_idx).is_break() {
            break;
        }
        let mut closed = false;
        let mut abort_guard = ChunkAbortGuard { ring, armed: true };
        let use_slice = !ctx.observes_raw_successors
            && !ctx.retain_edges
            && ctx.provider.supports_packed_direct();
        let handled_slice = use_slice
            && try_run_checked_chunk_slice(
                ctx,
                slot,
                range.clone(),
                &mut buf,
                &mut scratch,
                &mut closed,
            );
        if !handled_slice {
            for idx in range {
                let before_len = buf.len();
                let (result, pending_priors) =
                    expand_checked_parent(ctx, slot, StateId(idx), &mut buf, &mut scratch);
                if !commit_checked_parent_result(
                    slot,
                    &mut buf,
                    before_len,
                    result,
                    pending_priors,
                    &mut closed,
                ) {
                    break;
                }
            }
        }
        abort_guard.armed = false;
        if !closed {
            slot.finish_chunk(&mut buf);
        }
        buf.clear();
        if closed {
            break;
        }
    }
    ctx.provider.finish_worker_chunk();
    ctx.provider.finish_worker_layer();
}
