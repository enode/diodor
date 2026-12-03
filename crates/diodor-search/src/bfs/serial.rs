use std::ops::ControlFlow;
use std::sync::Arc;

use crate::layer_dedup::{PackedRowDedup, PackedRowProbe};
use crate::{
    Edge, FastNextEvent, FastNextSink, Generation, Node, Observer, Outcome, PackedDeltaOp, Phase,
    Predecessor, StateId, StatePacker, Transition, TransitionProvider, Violation,
};

use super::commit::eval_invariant_from_parent;
use super::decoded_parent::DecodedParent;
use super::packed::{is_known_prior_packed_row, is_known_prior_packed_row_u8};
use super::trace::commit_callback;
use super::visited::{DirectVisited, WorkerLocalDedup};
use super::{Search, SearchResult};

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
> Search<'_, P, O, F, S>
{
    pub(super) fn run_serial_parent(
        &mut self,
        scratch: &mut SerialScratch<P::State, P::Action>,
    ) -> SearchResult<P> {
        let parent = self.dequeue();
        if let Some(res) = self.try_run_serial_packed_direct(parent, scratch) {
            return res;
        }
        let owned_state;
        let (state, parent_hashes): (&P::State, Option<(u64, &[u64])>) = if let Some(packer) =
            &self.packed
            && parent.index() < packer.len()
        {
            scratch.parent.decode_with_hashes(packer.as_ref(), parent)
        } else {
            let offset = self.packed.as_ref().map_or(0, |p| p.len());
            owned_state = Arc::clone(&self.graph.states[parent.index() - offset].state);
            (owned_state.as_ref(), None)
        };
        let before = self.generated;
        let mut committed = Ok(());
        let result = if self.observer.observes_raw_successors() {
            self.provider.next(state, &mut |event| {
                commit_callback::<P>(&mut committed, || self.next_event(parent, state, event))
            })
        } else {
            let packed_eligible = serial_packed_eligible(self, parent);
            let mut sink = SerialFastSink {
                search: self,
                parent,
                parent_state: state,
                parent_hashes,
                packed_eligible,
                probe_row: &mut scratch.probe_row,
                probe_buf: &mut scratch.probe_buf,
                row_buf: &mut scratch.row_buf,
                row_buf_u8: &mut scratch.row_buf_u8,
                local_dedup: &mut scratch.local_dedup,
                committed: &mut committed,
            };
            let provider = sink.search.provider;
            provider.next_fast(state, &mut sink)
        };
        committed?;
        if let Err(error) = result {
            return self.next_error(parent, error);
        }
        self.finish_parent(parent, before)
    }

    fn try_run_serial_packed_direct(
        &mut self,
        parent: StateId,
        scratch: &mut SerialScratch<P::State, P::Action>,
    ) -> Option<SearchResult<P>> {
        if self.observer.observes_raw_successors()
            || self.graph.edges.is_some()
            || !self.provider.supports_packed_direct()
            || !self.provider.has_pure_invariants()
            || !self.graph.states.is_empty()
        {
            return None;
        }
        let (res, pending_count, parent_decoded) = {
            let packer = self.packed.as_deref()?;
            if parent.index() >= packer.len() {
                return None;
            }
            let packer_any = packer.as_any()?;
            let inv_read_mask = self.provider.invariant_read_mask();
            scratch.pending.clear();
            let mut sink = SerialPackedDirectSink {
                provider: self.provider,
                packer,
                direct_visited: &self.direct_visited,
                inv_read_mask,
                parent,
                parent_cache: &mut scratch.parent,
                parent_decoded: false,
                probe_row: &mut scratch.probe_row,
                probe_buf: &mut scratch.probe_buf,
                pending: &mut scratch.pending,
                pending_count: 0,
                last_probe_hash: 0,
                last_probe_valid: false,
                last_vacant: None,
            };
            let res = self
                .provider
                .next_packed_direct(packer_any, parent, &mut sink)?;
            (res, sink.pending_count, sink.parent_decoded)
        };
        if pending_count > 0 {
            scratch
                .pending
                .events
                .push(SerialPendingEvent::Count(pending_count));
        }
        let before = self.generated;
        if let Err(outcome) = self.flush_serial_packed_direct(parent, parent_decoded, scratch) {
            return Some(Err(outcome));
        }
        if let Err(error) = res {
            return Some(self.next_error(parent, error));
        }
        Some(self.finish_parent(parent, before))
    }

    fn flush_serial_candidate(
        &mut self,
        parent: StateId,
        edge: Transition<P::State, P::Action>,
        decoded_parent: &mut bool,
        committed_rows: &mut usize,
        scratch: &mut SerialScratch<P::State, P::Action>,
    ) -> SearchResult<P> {
        if !*decoded_parent {
            if let Some(packer) = self.packed.as_deref() {
                let _: &P::State = scratch.parent.decode_plain(packer, parent);
            }
            *decoded_parent = true;
        }
        if let Some(parent_state) = scratch.parent.state() {
            self.next_event(parent, parent_state, Generation::Candidate(edge))?;
        }
        if !self.graph.states.is_empty() {
            self.flush_to_packed();
            *committed_rows += 1;
        }
        Ok(())
    }

    fn flush_serial_packed_event(
        &mut self,
        parent: StateId,
        event: SerialPendingEvent<P::State, P::Action>,
        (decoded_parent, had_candidate): (&mut bool, &mut bool),
        (dirty_shards, committed_rows): (&mut u64, &mut usize),
        scratch: &mut SerialScratch<P::State, P::Action>,
    ) -> SearchResult<P> {
        let (meta, row) = match event {
            SerialPendingEvent::Count(n) => {
                self.generated += n;
                return Ok(());
            }
            SerialPendingEvent::U8 {
                hash,
                ord,
                start,
                len,
                vacant,
            } => (
                (hash, ord, vacant),
                PackedRowSlice::U8(&scratch.pending.u8_rows[start..start + len]),
            ),
            SerialPendingEvent::U16 {
                hash,
                ord,
                start,
                len,
                vacant,
            } => (
                (hash, ord, vacant),
                PackedRowSlice::U16(&scratch.pending.u16_rows[start..start + len]),
            ),
            SerialPendingEvent::U32 {
                hash,
                ord,
                start,
                len,
                vacant,
            } => (
                (hash, ord, vacant),
                PackedRowSlice::U32(&scratch.pending.u32_rows[start..start + len]),
            ),
            SerialPendingEvent::Candidate(edge) => {
                *had_candidate = true;
                return self.flush_serial_candidate(
                    parent,
                    edge,
                    decoded_parent,
                    committed_rows,
                    scratch,
                );
            }
        };
        self.commit_pending_packed_row(
            parent,
            meta,
            row,
            (dirty_shards, *had_candidate),
            committed_rows,
        );
        Ok(())
    }

    fn flush_serial_packed_direct(
        &mut self,
        parent: StateId,
        mut decoded_parent: bool,
        scratch: &mut SerialScratch<P::State, P::Action>,
    ) -> SearchResult<P> {
        let mut committed_rows = 0_usize;
        let mut dirty_shards = 0_u64;
        let mut had_candidate = false;
        let mut events = std::mem::take(&mut scratch.pending.events);
        let mut result = Ok(());
        for slot in &mut events {
            let event = std::mem::replace(slot, SerialPendingEvent::Count(0));
            if let Err(outcome) = self.flush_serial_packed_event(
                parent,
                event,
                (&mut decoded_parent, &mut had_candidate),
                (&mut dirty_shards, &mut committed_rows),
                scratch,
            ) {
                result = Err(outcome);
                break;
            }
        }
        events.clear();
        scratch.pending.events = events;
        scratch.pending.clear();
        result
    }

    fn commit_pending_packed_row(
        &mut self,
        parent: StateId,
        (hash, ord, vacant): (u64, u32, Option<(usize, usize)>),
        row: PackedRowSlice<'_>,
        (dirty_shards, had_candidate): (&mut u64, bool),
        committed_rows: &mut usize,
    ) {
        let shard_bit = 1_u64 << ((hash >> 32) & 63);
        let final_vacant = if had_candidate {
            let Some(packer) = self.packed.as_deref() else {
                return;
            };
            match probe_prior_or_vacant_slice(&self.direct_visited, packer, hash, row) {
                Ok(_) => {
                    self.generated += 1;
                    return;
                }
                Err(fresh) => fresh,
            }
        } else if (*dirty_shards & shard_bit) == 0 {
            vacant
        } else {
            None
        };
        if commit_serial_packed_row_slice(self, parent, (hash, ord, final_vacant), row) {
            *dirty_shards |= shard_bit;
            *committed_rows += 1;
        }
    }

    fn fast_known_prior_serial(&mut self, parent: StateId, id: StateId, action: P::Action) {
        self.generated += 1;
        let Some(edges) = self.graph.edges.as_mut() else {
            return;
        };
        let target = if let Some(packer) = &self.packed
            && id.index() < packer.len()
        {
            Arc::new(packer.decode(id))
        } else {
            let offset = self.packed.as_ref().map_or(0, |p| p.len());
            Arc::clone(&self.graph.states[id.index() - offset].state)
        };
        let action = (self.retain_edge_action)(action);
        edges.push(Edge {
            from: parent,
            to: id,
            target,
            action,
        });
    }

    fn fast_unseen_direct_serial(
        &mut self,
        parent: StateId,
        parent_state: &P::State,
        edge: Transition<P::State, P::Action>,
        hash: u64,
    ) -> SearchResult<P> {
        self.generated += 1;
        let next_id = StateId(self.total_states());
        let packed = self.packed.as_deref();
        let packed_len = packed.map_or(0, StatePacker::len);
        let states = &self.graph.states;
        let provider = self.provider;
        let (id, new) = self.direct_visited.get_or_insert(
            hash,
            |id| {
                if let Some(packer) = packed
                    && id.index() < packed_len
                {
                    packer.equals_packed(id, &edge.target)
                } else {
                    provider
                        .direct_states_equal(&states[id.index() - packed_len].state, &edge.target)
                }
            },
            next_id,
        );
        let violation = if new {
            self.evaluate(Phase::Invariant, |p, emit| {
                p.invariant_from_parent(parent_state, &edge.target, emit)
            })?
            .map(Violation::Invariant)
        } else {
            None
        };
        if !new && self.graph.edges.is_none() && violation.is_none() {
            return Ok(());
        }
        let target = if !new && violation.is_none() {
            let offset = self.packed.as_ref().map_or(0, |p| p.len());
            let canonical = Arc::clone(&self.graph.states[id.index() - offset].state);
            if (self.can_share_target)(&edge.target, &canonical) {
                canonical
            } else {
                Arc::new(edge.target)
            }
        } else {
            Arc::new(edge.target)
        };
        let action = (self.retain_edge_action)(edge.action);
        if new {
            self.record_serial_direct_node(parent, Arc::clone(&target), Arc::clone(&action));
        }
        if let Some(edges) = self.graph.edges.as_mut() {
            edges.push(Edge {
                from: parent,
                to: id,
                target: Arc::clone(&target),
                action: Arc::clone(&action),
            });
        }
        if let Some(kind) = violation {
            return Err(Outcome::Violation {
                kind,
                witness: Some(self.trace_through(parent, target, action, Some(id))),
            });
        }
        self.ready = self.total_states();
        Ok(())
    }

    fn record_serial_direct_node(
        &mut self,
        parent: StateId,
        target: Arc<P::State>,
        action: Arc<P::Action>,
    ) {
        let depth = if let Some(packer) = &self.packed
            && parent.index() < packer.len()
        {
            packer.depth(parent) + 1
        } else {
            let offset = self.packed.as_ref().map_or(0, |p| p.len());
            self.graph.states[parent.index() - offset].depth + 1
        };
        self.max_depth = self.max_depth.max(depth);
        self.graph.states.push(Node {
            state: target,
            depth,
            predecessor: Some(Predecessor {
                from: parent,
                action,
            }),
        });
    }
}

enum SerialPendingEvent<S, A> {
    Count(usize),
    U8 {
        hash: u64,
        ord: u32,
        start: usize,
        len: usize,
        vacant: Option<(usize, usize)>,
    },
    U16 {
        hash: u64,
        ord: u32,
        start: usize,
        len: usize,
        vacant: Option<(usize, usize)>,
    },
    U32 {
        hash: u64,
        ord: u32,
        start: usize,
        len: usize,
        vacant: Option<(usize, usize)>,
    },
    Candidate(Transition<S, A>),
}

struct SerialPendingDirect<S, A> {
    events: Vec<SerialPendingEvent<S, A>>,
    u8_rows: Vec<u8>,
    u16_rows: Vec<u16>,
    u32_rows: Vec<u32>,
}

impl<S, A> Default for SerialPendingDirect<S, A> {
    fn default() -> Self {
        Self {
            events: Vec::new(),
            u8_rows: Vec::new(),
            u16_rows: Vec::new(),
            u32_rows: Vec::new(),
        }
    }
}

impl<S, A> SerialPendingDirect<S, A> {
    fn clear(&mut self) {
        self.events.clear();
        self.u8_rows.clear();
        self.u16_rows.clear();
        self.u32_rows.clear();
    }
}

pub(super) struct SerialScratch<S, A> {
    parent: DecodedParent<S>,
    probe_row: Vec<u32>,
    probe_buf: Option<S>,
    row_buf: Vec<u32>,
    row_buf_u8: Vec<u8>,
    local_dedup: WorkerLocalDedup,
    pending: SerialPendingDirect<S, A>,
}

impl<S, A> Default for SerialScratch<S, A> {
    fn default() -> Self {
        Self {
            parent: DecodedParent::default(),
            probe_row: Vec::new(),
            probe_buf: None,
            row_buf: Vec::new(),
            row_buf_u8: Vec::new(),
            local_dedup: WorkerLocalDedup::new(),
            pending: SerialPendingDirect::default(),
        }
    }
}

struct SerialPackedDirectSink<'a, P: TransitionProvider> {
    provider: &'a P,
    packer: &'a dyn StatePacker<P::State, P::Action>,
    direct_visited: &'a DirectVisited,
    inv_read_mask: Option<u64>,
    parent: StateId,
    parent_cache: &'a mut DecodedParent<P::State>,
    parent_decoded: bool,
    probe_row: &'a mut Vec<u32>,
    probe_buf: &'a mut Option<P::State>,
    pending: &'a mut SerialPendingDirect<P::State, P::Action>,
    pending_count: usize,
    last_probe_hash: u64,
    last_probe_valid: bool,
    last_vacant: Option<(usize, usize)>,
}

impl<P: TransitionProvider> SerialPackedDirectSink<'_, P> {
    #[inline]
    fn flush_pending_count(&mut self) {
        if self.pending_count > 0 {
            let n = std::mem::take(&mut self.pending_count);
            self.pending.events.push(SerialPendingEvent::Count(n));
        }
    }

    #[inline]
    fn has_pending_u8(&self, hash: u64, row_u8: &[u8]) -> bool {
        self.pending.events.iter().any(|ev| match *ev {
            SerialPendingEvent::U8 {
                hash: h,
                start,
                len,
                ..
            } => h == hash && &self.pending.u8_rows[start..start + len] == row_u8,
            _ => false,
        })
    }

    #[inline]
    fn has_pending_u16(&self, hash: u64, row_u16: &[u16]) -> bool {
        self.pending.events.iter().any(|ev| match *ev {
            SerialPendingEvent::U16 {
                hash: h,
                start,
                len,
                ..
            } => h == hash && &self.pending.u16_rows[start..start + len] == row_u16,
            _ => false,
        })
    }

    #[inline]
    fn has_pending_u32(&self, hash: u64, row_u32: &[u32]) -> bool {
        self.pending.events.iter().any(|ev| match *ev {
            SerialPendingEvent::U32 {
                hash: h,
                start,
                len,
                ..
            } => h == hash && &self.pending.u32_rows[start..start + len] == row_u32,
            _ => false,
        })
    }

    fn check_invariant_lazy(
        &mut self,
        actual_dirty: u64,
        row: PackedRowSlice<'_>,
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> bool {
        if actual_dirty != u64::MAX
            && self
                .inv_read_mask
                .is_some_and(|mask| (mask & actual_dirty) == 0)
        {
            return true;
        }
        if let Some(packer_any) = self.packer.as_any() {
            let proved = match row {
                PackedRowSlice::U8(row_u8) => {
                    self.provider
                        .prove_packed_u8_invariant(packer_any, row_u8, actual_dirty)
                }
                PackedRowSlice::U16(row_u16) => {
                    self.provider
                        .prove_packed_u16_invariant(packer_any, row_u16, actual_dirty)
                }
                PackedRowSlice::U32(row_u32) => {
                    self.provider
                        .prove_packed_u32_invariant(packer_any, row_u32, actual_dirty)
                }
            };
            if proved {
                return true;
            }
        }
        if !self.parent_decoded {
            let _: &P::State = self.parent_cache.decode_plain(self.packer, self.parent);
            self.parent_decoded = true;
        }
        let Some(parent_state) = self.parent_cache.state() else {
            return false;
        };
        let _: &P::State = self
            .packer
            .decode_into(self.parent, self.probe_row, self.probe_buf);
        let Some(scratch) = self.probe_buf.as_mut() else {
            return false;
        };
        if !swap(scratch) {
            return false;
        }
        let (inv_effects, inv) = eval_invariant_from_parent(self.provider, parent_state, scratch);
        if !swap(scratch) {
            self.probe_row.clear();
            *self.probe_buf = None;
        }
        let ok = inv_effects.is_empty() && matches!(inv, Ok(None));
        if ok
            && let PackedRowSlice::U8(row_u8) = row
            && let Some(packer_any) = self.packer.as_any()
        {
            self.provider
                .record_packed_u8_invariant_ok(packer_any, row_u8, actual_dirty);
        }
        ok
    }
}

impl<P: TransitionProvider> FastNextSink<P::State, P::Action, P::Effect>
    for SerialPackedDirectSink<'_, P>
{
    #[inline]
    fn needs_prior_action(&self) -> bool {
        false
    }

    fn probe_prior_packed_delta_ids(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        slots: &[u8],
        out_ids: &[u16],
    ) -> Option<bool> {
        let packer = self.packer;
        let parent = self.parent;
        match self.direct_visited.probe_or_vacant(hash, |id| {
            packer.equals_packed_delta_ids(id, parent, dirty_mask, slots, out_ids)
        }) {
            Ok(_) => {
                self.last_probe_valid = false;
                self.pending_count += 1;
                Some(true)
            }
            Err(vacant) => {
                self.last_probe_hash = hash;
                self.last_probe_valid = true;
                self.last_vacant = vacant;
                Some(false)
            }
        }
    }

    fn try_dedup_packed_u8(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u8: &[u8],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let probe_valid = std::mem::take(&mut self.last_probe_valid);
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 || self.has_pending_u8(hash, row_u8) {
            self.pending_count += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let vacant = if probe_valid && self.last_probe_hash == hash {
            self.last_vacant
        } else {
            match probe_prior_or_vacant(
                self.direct_visited,
                self.packer,
                (hash, true),
                (row_u8, &[]),
            ) {
                Ok(_) => {
                    self.pending_count += 1;
                    return crate::PackedDeltaOutcome::KnownPrior;
                }
                Err(v) => v,
            }
        };
        if !self.check_invariant_lazy(actual_dirty, PackedRowSlice::U8(row_u8), swap) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        self.flush_pending_count();
        let start = self.pending.u8_rows.len();
        self.pending.u8_rows.extend_from_slice(row_u8);
        self.pending.events.push(SerialPendingEvent::U8 {
            hash,
            ord,
            start,
            len: row_u8.len(),
            vacant,
        });
        crate::PackedDeltaOutcome::HandledOther
    }

    fn try_dedup_packed_u16(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u16: &[u16],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let probe_valid = std::mem::take(&mut self.last_probe_valid);
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 || self.has_pending_u16(hash, row_u16) {
            self.pending_count += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let vacant = if probe_valid && self.last_probe_hash == hash {
            self.last_vacant
        } else {
            match probe_prior_or_vacant_slice(
                self.direct_visited,
                self.packer,
                hash,
                PackedRowSlice::U16(row_u16),
            ) {
                Ok(_) => {
                    self.pending_count += 1;
                    return crate::PackedDeltaOutcome::KnownPrior;
                }
                Err(v) => v,
            }
        };
        if !self.check_invariant_lazy(actual_dirty, PackedRowSlice::U16(row_u16), swap) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        self.flush_pending_count();
        let start = self.pending.u16_rows.len();
        self.pending.u16_rows.extend_from_slice(row_u16);
        self.pending.events.push(SerialPendingEvent::U16 {
            hash,
            ord,
            start,
            len: row_u16.len(),
            vacant,
        });
        crate::PackedDeltaOutcome::HandledOther
    }

    fn try_dedup_packed_u32(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u32: &[u32],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let probe_valid = std::mem::take(&mut self.last_probe_valid);
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if actual_dirty == u64::MAX {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 || self.has_pending_u32(hash, row_u32) {
            self.pending_count += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let vacant = if probe_valid && self.last_probe_hash == hash {
            self.last_vacant
        } else {
            match probe_prior_or_vacant(
                self.direct_visited,
                self.packer,
                (hash, false),
                (&[], row_u32),
            ) {
                Ok(_) => {
                    self.pending_count += 1;
                    return crate::PackedDeltaOutcome::KnownPrior;
                }
                Err(v) => v,
            }
        };
        if !self.check_invariant_lazy(actual_dirty, PackedRowSlice::U32(row_u32), swap) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        self.flush_pending_count();
        let start = self.pending.u32_rows.len();
        self.pending.u32_rows.extend_from_slice(row_u32);
        self.pending.events.push(SerialPendingEvent::U32 {
            hash,
            ord,
            start,
            len: row_u32.len(),
            vacant,
        });
        crate::PackedDeltaOutcome::HandledOther
    }

    fn probe_prior(&mut self, _hash: u64, _state: &P::State) -> Option<StateId> {
        None
    }

    fn emit(&mut self, event: FastNextEvent<P::State, P::Action, P::Effect>) -> ControlFlow<()> {
        match event {
            FastNextEvent::KnownPriorCount | FastNextEvent::ConstraintRejected => {
                self.pending_count += 1;
                ControlFlow::Continue(())
            }
            FastNextEvent::KnownPriorCountBatch(count) => {
                self.pending_count += count;
                ControlFlow::Continue(())
            }
            FastNextEvent::Candidate(edge) => {
                self.flush_pending_count();
                self.pending
                    .events
                    .push(SerialPendingEvent::Candidate(edge));
                ControlFlow::Continue(())
            }
            FastNextEvent::KnownPrior { .. }
            | FastNextEvent::UnseenDirect { .. }
            | FastNextEvent::Effect(_) => ControlFlow::Break(()),
        }
    }
}

struct SerialFastSink<'a, 'b, P: TransitionProvider, O, F, S> {
    search: &'a mut Search<'b, P, O, F, S>,
    parent: StateId,
    parent_state: &'a P::State,
    parent_hashes: Option<(u64, &'a [u64])>,
    packed_eligible: bool,
    probe_row: &'a mut Vec<u32>,
    probe_buf: &'a mut Option<P::State>,
    row_buf: &'a mut Vec<u32>,
    row_buf_u8: &'a mut Vec<u8>,
    local_dedup: &'a mut WorkerLocalDedup,
    committed: &'a mut SearchResult<P>,
}

pub(super) fn pack_candidate_row<S, A>(
    packer: &dyn StatePacker<S, A>,
    parent_id: StateId,
    dirty_mask: &mut u64,
    row_buf_u8: &mut Vec<u8>,
    row_buf: &mut Vec<u32>,
    op: &mut dyn FnMut(PackedDeltaOp<'_, S>) -> bool,
) -> Option<bool> {
    let packer_any = packer.as_any()?;
    if packer.is_u8_rows() {
        return op(PackedDeltaOp::PackRowU8(
            packer_any, parent_id, row_buf_u8, dirty_mask,
        ))
        .then_some(true);
    }
    op(PackedDeltaOp::PackRow(packer_any, parent_id, row_buf)).then_some(false)
}

#[inline]
pub(super) fn is_known_prior_candidate<S, A>(
    visited: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    (hash, packed_u8, actual_dirty): (u64, bool, u64),
    (row_buf_u8, row_buf): (&[u8], &[u32]),
) -> bool {
    if packed_u8 {
        actual_dirty == 0 || is_known_prior_packed_row_u8(visited, packer, hash, row_buf_u8)
    } else {
        is_known_prior_packed_row(visited, packer, hash, row_buf)
    }
}

#[inline]
pub(super) fn probe_prior_or_vacant<S, A>(
    visited: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    (hash, packed_u8): (u64, bool),
    (row_buf_u8, row_buf): (&[u8], &[u32]),
) -> Result<StateId, Option<(usize, usize)>> {
    if packed_u8 {
        visited.probe_or_vacant(hash, |id| packer.equals_packed_row_u8(id, row_buf_u8))
    } else {
        visited.probe_or_vacant(hash, |id| packer.equals_packed_row(id, row_buf))
    }
}

#[inline]
fn probe_prior_or_vacant_slice<S, A>(
    visited: &DirectVisited,
    packer: &dyn StatePacker<S, A>,
    hash: u64,
    row: PackedRowSlice<'_>,
) -> Result<StateId, Option<(usize, usize)>> {
    match row {
        PackedRowSlice::U8(r) => {
            visited.probe_or_vacant(hash, |id| packer.equals_packed_row_u8(id, r))
        }
        PackedRowSlice::U16(r) => {
            visited.probe_or_vacant(hash, |id| packer.equals_packed_row_u16(id, r))
        }
        PackedRowSlice::U32(r) => {
            visited.probe_or_vacant(hash, |id| packer.equals_packed_row(id, r))
        }
    }
}

fn serial_packed_eligible<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
>(
    search: &mut Search<'_, P, O, F, S>,
    parent: StateId,
) -> bool {
    if search.graph.edges.is_some()
        || search.observer.observes_raw_successors()
        || !search.provider.has_pure_invariants()
    {
        return false;
    }
    if !search.graph.states.is_empty() {
        search.flush_to_packed();
    }
    search
        .packed
        .as_deref()
        .is_some_and(|packer| parent.index() < packer.len())
}

fn finish_serial_packed_commit<P: TransitionProvider, O, F, S>(
    search: &mut Search<'_, P, O, F, S>,
    local_dedup: &mut WorkerLocalDedup,
    parent: StateId,
    (hash, ord, packed_u8, vacant): (u64, u32, bool, Option<(usize, usize)>),
    (row_buf_u8, row_buf): (&[u8], &[u32]),
) -> crate::PackedDeltaOutcome {
    if commit_serial_packed_row(
        search,
        parent,
        (hash, ord, packed_u8, vacant),
        (row_buf_u8, row_buf),
    ) {
        local_dedup.insert_packed(packed_u8, hash, row_buf_u8, row_buf, true);
        crate::PackedDeltaOutcome::HandledOther
    } else {
        crate::PackedDeltaOutcome::NotHandled
    }
}

fn commit_serial_packed_row_slice<P: TransitionProvider, O, F, S>(
    search: &mut Search<'_, P, O, F, S>,
    parent: StateId,
    (hash, ord, vacant): (u64, u32, Option<(usize, usize)>),
    row: PackedRowSlice<'_>,
) -> bool {
    let Some(packer) = search.packed.as_deref_mut() else {
        return false;
    };
    let depth = packer.depth(parent) + 1;
    let next_id = StateId(packer.len());
    search
        .direct_visited
        .insert_unique_at_vacant(hash, next_id, vacant);
    match row {
        PackedRowSlice::U8(r) => packer.append_packed_row_u8_ordinal(r, parent, ord, depth),
        PackedRowSlice::U16(r) => packer.append_packed_row_u16_ordinal(r, parent, ord, depth),
        PackedRowSlice::U32(r) => packer.append_packed_row_ordinal(r, parent, ord, depth),
    }
    search.max_depth = search.max_depth.max(depth);
    search.ready = packer.len();
    search.generated += 1;
    true
}

fn commit_serial_packed_row<P: TransitionProvider, O, F, S>(
    search: &mut Search<'_, P, O, F, S>,
    parent: StateId,
    (hash, ord, packed_u8, vacant): (u64, u32, bool, Option<(usize, usize)>),
    (row_buf_u8, row_buf): (&[u8], &[u32]),
) -> bool {
    let row = packed_row_slice(packed_u8, row_buf_u8, row_buf);
    commit_serial_packed_row_slice(search, parent, (hash, ord, vacant), row)
}

#[inline]
pub(super) fn probe_packed_dedup_row(
    packed_dedup: &PackedRowDedup,
    (hash, order, packed_u8): (u64, u64, bool),
    row_buf_u8: &[u8],
    row_buf: &[u32],
) -> PackedRowProbe {
    if packed_u8 {
        packed_dedup.probe_or_insert_u8(hash, order, row_buf_u8)
    } else {
        packed_dedup.probe_or_insert(hash, order, row_buf)
    }
}

#[derive(Clone, Copy)]
pub(super) enum PackedRowSlice<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
}

pub(super) const fn packed_row_slice<'a>(
    packed_u8: bool,
    row_u8: &'a [u8],
    row_u32: &'a [u32],
) -> PackedRowSlice<'a> {
    if packed_u8 {
        PackedRowSlice::U8(row_u8)
    } else {
        PackedRowSlice::U32(row_u32)
    }
}

pub(super) fn check_packed_delta_invariant<P: TransitionProvider>(
    provider: &P,
    packer: &dyn StatePacker<P::State, P::Action>,
    (parent_id, parent_state, dirty_mask, packed_row): (
        StateId,
        Option<&P::State>,
        u64,
        PackedRowSlice<'_>,
    ),
    (scratch_row, scratch_buf): (&mut Vec<u32>, &mut Option<P::State>),
    swap: &mut dyn FnMut(&mut P::State) -> bool,
) -> bool {
    if dirty_mask != u64::MAX
        && provider
            .invariant_read_mask()
            .is_some_and(|mask| (mask & dirty_mask) == 0)
    {
        return true;
    }
    if let Some(packer_any) = packer.as_any() {
        let proved = match packed_row {
            PackedRowSlice::U8(row_u8) => {
                provider.prove_packed_u8_invariant(packer_any, row_u8, dirty_mask)
            }
            PackedRowSlice::U16(row_u16) => {
                provider.prove_packed_u16_invariant(packer_any, row_u16, dirty_mask)
            }
            PackedRowSlice::U32(row_u32) => {
                provider.prove_packed_u32_invariant(packer_any, row_u32, dirty_mask)
            }
        };
        if proved {
            return true;
        }
    }
    let decoded_parent;
    let parent_ref = if let Some(parent_state) = parent_state {
        parent_state
    } else {
        decoded_parent = packer.decode(parent_id);
        &decoded_parent
    };
    let _: &P::State = packer.decode_into(parent_id, scratch_row, scratch_buf);
    let Some(scratch) = scratch_buf.as_mut() else {
        return false;
    };
    if !swap(scratch) {
        return false;
    }
    let (inv_effects, inv) = eval_invariant_from_parent(provider, parent_ref, scratch);
    if !swap(scratch) {
        scratch_row.clear();
        *scratch_buf = None;
    }
    let ok = inv_effects.is_empty() && matches!(inv, Ok(None));
    if ok
        && let PackedRowSlice::U8(row_u8) = packed_row
        && let Some(packer_any) = packer.as_any()
    {
        provider.record_packed_u8_invariant_ok(packer_any, row_u8, dirty_mask);
    }
    ok
}

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
> FastNextSink<P::State, P::Action, P::Effect> for SerialFastSink<'_, '_, P, O, F, S>
{
    #[inline]
    fn needs_prior_action(&self) -> bool {
        self.search.graph.edges.is_some()
    }

    fn probe_prior_key(&mut self, key: &dyn std::any::Any) -> Option<StateId> {
        if self.search.graph.edges.is_some() || self.search.observer.observes_raw_successors() {
            return None;
        }
        let key = key.downcast_ref::<P::Key>()?;
        self.search.visited.get(key)
    }

    fn probe_prior_key_by_hash(
        &mut self,
        key_hash_u64: u64,
        matches: &mut dyn FnMut(&dyn std::any::Any) -> bool,
    ) -> bool {
        if self.search.graph.edges.is_some() || self.search.observer.observes_raw_successors() {
            return false;
        }
        self.search
            .visited
            .probe_by_u64_hash(key_hash_u64, |k| matches(k))
            .is_some()
    }

    #[inline]
    fn parent_slot_hashes(&self) -> Option<(u64, &[u64])> {
        self.parent_hashes
    }

    #[inline]
    fn packed_parent_hashes(&self) -> Option<(&dyn std::any::Any, StateId, u64, &[u64])> {
        if !self.packed_eligible || !self.search.graph.states.is_empty() {
            return None;
        }
        let (parent_hash, slot_hashes) = self.parent_hashes?;
        let packer = self.search.packed.as_deref()?;
        Some((packer.as_any()?, self.parent, parent_hash, slot_hashes))
    }

    fn copy_parent_row_u8(&self, out: &mut [u8]) -> Option<(u64, usize)> {
        self.search.packed.as_deref()?.copy_row_u8(self.parent, out)
    }

    fn copy_parent_row_u16(&self, out: &mut [u16]) -> Option<(u64, usize)> {
        self.search
            .packed
            .as_deref()?
            .copy_row_u16(self.parent, out)
    }

    fn try_dedup_packed_u8(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u8: &[u8],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if !self.packed_eligible || actual_dirty == u64::MAX || self.committed.is_err() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if self.local_dedup.lookup(hash, row_u8).is_some() {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if !self.search.graph.states.is_empty() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        let Some(packer) = self.search.packed.as_deref() else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let Err(vacant) = probe_prior_or_vacant(
            &self.search.direct_visited,
            packer,
            (hash, true),
            (row_u8, &[]),
        ) else {
            self.local_dedup.insert(hash, row_u8, true);
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        };
        let inv_args = (
            self.parent,
            Some(self.parent_state),
            actual_dirty,
            PackedRowSlice::U8(row_u8),
        );
        if !check_packed_delta_invariant(
            self.search.provider,
            packer,
            inv_args,
            (self.probe_row, self.probe_buf),
            swap,
        ) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if commit_serial_packed_row(
            self.search,
            self.parent,
            (hash, ord, true, vacant),
            (row_u8, &[]),
        ) {
            self.local_dedup.insert(hash, row_u8, true);
            crate::PackedDeltaOutcome::HandledOther
        } else {
            crate::PackedDeltaOutcome::NotHandled
        }
    }

    fn try_dedup_packed_u16(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u16: &[u16],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if !self.packed_eligible || actual_dirty == u64::MAX || self.committed.is_err() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if self.local_dedup.lookup_u16(hash, row_u16).is_some() {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if !self.search.graph.states.is_empty() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        let Some(packer) = self.search.packed.as_deref() else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let Err(vacant) = probe_prior_or_vacant_slice(
            &self.search.direct_visited,
            packer,
            hash,
            PackedRowSlice::U16(row_u16),
        ) else {
            self.local_dedup.insert_u16(hash, row_u16, true);
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        };
        let inv_args = (
            self.parent,
            Some(self.parent_state),
            actual_dirty,
            PackedRowSlice::U16(row_u16),
        );
        if !check_packed_delta_invariant(
            self.search.provider,
            packer,
            inv_args,
            (self.probe_row, self.probe_buf),
            swap,
        ) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if commit_serial_packed_row_slice(
            self.search,
            self.parent,
            (hash, ord, vacant),
            PackedRowSlice::U16(row_u16),
        ) {
            self.local_dedup.insert_u16(hash, row_u16, true);
            crate::PackedDeltaOutcome::HandledOther
        } else {
            crate::PackedDeltaOutcome::NotHandled
        }
    }

    fn try_dedup_packed_u32(
        &mut self,
        hash: u64,
        actual_dirty: u64,
        action_ordinal: Option<u32>,
        row_u32: &[u32],
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if !self.packed_eligible || actual_dirty == u64::MAX || self.committed.is_err() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if actual_dirty == 0 {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if self.local_dedup.lookup_u32(hash, row_u32).is_some() {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        if !self.search.graph.states.is_empty() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        let Some(packer) = self.search.packed.as_deref() else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let Err(vacant) = probe_prior_or_vacant(
            &self.search.direct_visited,
            packer,
            (hash, false),
            (&[], row_u32),
        ) else {
            self.local_dedup.insert_u32(hash, row_u32, true);
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        };
        let inv_args = (
            self.parent,
            Some(self.parent_state),
            actual_dirty,
            PackedRowSlice::U32(row_u32),
        );
        if !check_packed_delta_invariant(
            self.search.provider,
            packer,
            inv_args,
            (self.probe_row, self.probe_buf),
            swap,
        ) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        finish_serial_packed_commit(
            self.search,
            self.local_dedup,
            self.parent,
            (hash, ord, false, vacant),
            (&[], row_u32),
        )
    }

    fn try_dedup_same_layer_packed(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        action_ordinal: Option<u32>,
        op: &mut dyn FnMut(PackedDeltaOp<'_, P::State>) -> bool,
    ) -> crate::PackedDeltaOutcome {
        let Some(ord) = action_ordinal else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if !self.packed_eligible || dirty_mask == u64::MAX || self.committed.is_err() {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        if !self.search.graph.states.is_empty() {
            self.search.flush_to_packed();
        }
        let Some(packer) = self.search.packed.as_deref() else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        let mut actual_dirty = dirty_mask;
        let Some(packed_u8) = pack_candidate_row(
            packer,
            self.parent,
            &mut actual_dirty,
            self.row_buf_u8,
            self.row_buf,
            op,
        ) else {
            return crate::PackedDeltaOutcome::NotHandled;
        };
        if (packed_u8 && actual_dirty == 0)
            || self
                .local_dedup
                .lookup_packed(packed_u8, hash, self.row_buf_u8, self.row_buf)
                .is_some()
        {
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let Err(vacant) = probe_prior_or_vacant(
            &self.search.direct_visited,
            packer,
            (hash, packed_u8),
            (self.row_buf_u8, self.row_buf),
        ) else {
            self.local_dedup
                .insert_packed(packed_u8, hash, self.row_buf_u8, self.row_buf, true);
            self.search.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        };
        let slice = packed_row_slice(packed_u8, self.row_buf_u8, self.row_buf);
        let args = (self.parent, Some(self.parent_state), actual_dirty, slice);
        let probe = (&mut *self.probe_row, &mut *self.probe_buf);
        if !check_packed_delta_invariant(self.search.provider, packer, args, probe, &mut |b| {
            op(PackedDeltaOp::Swap(b))
        }) {
            return crate::PackedDeltaOutcome::NotHandled;
        }
        finish_serial_packed_commit(
            self.search,
            self.local_dedup,
            self.parent,
            (hash, ord, packed_u8, vacant),
            (self.row_buf_u8, self.row_buf),
        )
    }

    fn probe_prior_dense(
        &mut self,
        hash: u64,
        matches: &mut dyn FnMut(&P::State) -> bool,
    ) -> Option<Option<StateId>> {
        if self.search.packed.is_some() || self.search.graph.edges.is_some() {
            return None;
        }
        let states = &self.search.graph.states;
        let hit = self
            .search
            .direct_visited
            .get(hash, |id| matches(&states[id.index()].state));
        Some(hit)
    }

    fn probe_prior_packed(
        &mut self,
        hash: u64,
        dirty_mask: u64,
        swap: &mut dyn FnMut(&mut P::State) -> bool,
    ) -> Option<Option<StateId>> {
        if self.search.graph.edges.is_some() || dirty_mask == u64::MAX {
            return None;
        }
        let packer = self.search.packed.as_deref()?;
        let packed_len = packer.len();
        if self.parent.index() >= packed_len {
            return None;
        }
        let states = &self.search.graph.states;
        let provider = self.search.provider;
        let mut swapped = false;
        let mut synced_parent = false;
        let hit = self.search.direct_visited.get(hash, |id| {
            if id.index() < packed_len && packer.supports_packed_delta() {
                if !swapped {
                    // `equals_packed_delta` reads only `dirty_mask` slots from `scratch`
                    // (overwritten by `swap`) and unchanged slots from `self.parent` in `packer`.
                    let scratch = self
                        .probe_buf
                        .get_or_insert_with(|| packer.decode(self.parent));
                    if !swap(scratch) {
                        return false;
                    }
                    swapped = true;
                }
                self.probe_buf.as_ref().is_some_and(|scratch| {
                    packer.equals_packed_delta(id, self.parent, dirty_mask, scratch)
                })
            } else {
                if !synced_parent {
                    if swapped {
                        if let Some(scratch) = self.probe_buf.as_mut() {
                            let _: bool = swap(scratch);
                        }
                        swapped = false;
                    }
                    let _: &P::State =
                        packer.decode_into(self.parent, self.probe_row, self.probe_buf);
                    synced_parent = true;
                }
                if !swapped {
                    let Some(scratch) = self.probe_buf.as_mut() else {
                        return false;
                    };
                    if !swap(scratch) {
                        return false;
                    }
                    swapped = true;
                }
                self.probe_buf.as_ref().is_some_and(|scratch| {
                    if id.index() < packed_len {
                        packer.equals_packed(id, scratch)
                    } else {
                        provider
                            .direct_states_equal(&states[id.index() - packed_len].state, scratch)
                    }
                })
            }
        });
        if swapped && let Some(scratch) = self.probe_buf.as_mut() {
            let _: bool = swap(scratch);
        }
        Some(hit)
    }

    #[inline]
    fn may_have_prior(&self, hash: u64) -> bool {
        self.search.direct_visited.contains_hash(hash)
    }

    fn probe_prior(&mut self, hash: u64, state: &P::State) -> Option<StateId> {
        let packed = self.search.packed.as_deref();
        let packed_len = packed.map_or(0, StatePacker::len);
        let states = &self.search.graph.states;
        let provider = self.search.provider;
        let id = self.search.direct_visited.get(hash, |id| {
            if let Some(packer) = packed
                && id.index() < packed_len
            {
                packer.equals_packed(id, state)
            } else {
                provider.direct_states_equal(&states[id.index() - packed_len].state, state)
            }
        })?;
        if self.search.graph.edges.is_some()
            && id.index() >= packed_len
            && !(self.search.can_share_target)(state, &states[id.index() - packed_len].state)
        {
            return None;
        }
        Some(id)
    }

    fn emit(&mut self, event: FastNextEvent<P::State, P::Action, P::Effect>) -> ControlFlow<()> {
        commit_callback::<P>(self.committed, || match event {
            FastNextEvent::KnownPriorCount | FastNextEvent::ConstraintRejected => {
                self.search.generated += 1;
                Ok(())
            }
            FastNextEvent::KnownPriorCountBatch(count) => {
                self.search.generated += count;
                Ok(())
            }
            FastNextEvent::KnownPrior { id, action } => {
                self.search.fast_known_prior_serial(self.parent, id, action);
                Ok(())
            }
            FastNextEvent::UnseenDirect { edge, hash } => {
                self.search
                    .fast_unseen_direct_serial(self.parent, self.parent_state, edge, hash)
            }
            FastNextEvent::Candidate(edge) => {
                self.search
                    .next_event(self.parent, self.parent_state, Generation::Candidate(edge))
            }
            FastNextEvent::Effect(effect) => {
                self.search
                    .next_event(self.parent, self.parent_state, Generation::Effect(effect))
            }
        })
    }
}
