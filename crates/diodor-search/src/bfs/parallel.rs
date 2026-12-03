use std::collections::VecDeque;
use std::hash::BuildHasher as _;
use std::ops::{ControlFlow, Range};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use rayon::ThreadPool;

use crate::layer_dedup::{LayerDedupTable, PackedRowDedup};
use crate::{
    Node, Observer, ProviderError, StateId, StatePacker, TraceStep, TransitionProvider, Witness,
};

use super::commit::{CheckOutcome, OptionalCheckOutcome, eval_invariant_from_parent};
use super::trace::trace_in;
use super::visited::{DirectVisited, FastBuildHasher, slot_index};
use super::{
    BUFFERED_EVENTS_PER_CHUNK, BUFFERED_EVENTS_PER_PARENT, EvalResult, FLUSH_THRESHOLD, NextEdge,
    ProducerMessage, Search, SearchResult,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotPhase {
    Running,
    Done,
    Closed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Waiter {
    None,
    Consumer,
    Producer,
}

struct SlotState<S, M> {
    parent: Option<Arc<S>>,
    events: VecDeque<M>,
    phase: SlotPhase,
    waiter: Waiter,
    shutdown: bool,
}

struct WorkerSlot<S, M> {
    state: Mutex<SlotState<S, M>>,
    ready: Condvar,
}

impl<S, M> WorkerSlot<S, M> {
    pub(super) fn new(initial: Arc<S>) -> Self {
        Self {
            state: Mutex::new(SlotState {
                parent: Some(initial),
                events: VecDeque::with_capacity(32),
                phase: SlotPhase::Running,
                waiter: Waiter::None,
                shutdown: false,
            }),
            ready: Condvar::new(),
        }
    }

    fn push_event(&self, message: M) -> ControlFlow<()> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.phase != SlotPhase::Closed && guard.events.len() >= BUFFERED_EVENTS_PER_PARENT {
            guard.waiter = Waiter::Producer;
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if guard.phase == SlotPhase::Closed {
            return ControlFlow::Break(());
        }
        guard.events.push_back(message);
        if guard.waiter == Waiter::Consumer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
        ControlFlow::Continue(())
    }

    fn finish_parent(&self, trailing: Option<M>) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(message) = trailing
            && guard.phase != SlotPhase::Closed
        {
            guard.events.push_back(message);
        }
        if guard.phase != SlotPhase::Closed {
            guard.phase = SlotPhase::Done;
        }
        if guard.waiter == Waiter::Consumer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
    }

    fn next_parent(&self) -> Option<Arc<S>> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.parent.is_none() && !guard.shutdown {
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        guard.parent.take()
    }

    pub(super) fn take_batch(&self, batch: &mut VecDeque<M>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.events.is_empty() && guard.phase == SlotPhase::Running && !guard.shutdown {
            guard.waiter = Waiter::Consumer;
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        std::mem::swap(batch, &mut guard.events);
        let finished = guard.phase != SlotPhase::Running || guard.shutdown;
        if guard.waiter == Waiter::Producer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
        finished
    }

    fn assign(&self, next: Option<Arc<S>>) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(state) = next {
            if !guard.shutdown {
                guard.parent = Some(state);
                guard.phase = SlotPhase::Running;
            }
        } else {
            guard.shutdown = true;
        }
        self.ready.notify_one();
    }

    pub(super) fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.phase = SlotPhase::Closed;
        guard.shutdown = true;
        self.ready.notify_all();
    }
}

struct SlotAbortGuard<'a, S, M> {
    slot: &'a WorkerSlot<S, M>,
    armed: bool,
}

impl<S, M> Drop for SlotAbortGuard<'_, S, M> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.close();
        }
    }
}

fn run_slot_worker<P: TransitionProvider>(
    slot: &WorkerSlot<P::State, ProducerMessage<P>>,
    provider: &P,
) {
    while let Some(parent) = slot.next_parent() {
        let mut guard = SlotAbortGuard { slot, armed: true };
        let result = provider.next(&parent, &mut |event| slot.push_event(Ok(event)));
        guard.armed = false;
        slot.finish_parent(result.err().map(Err));
    }
}

struct ShutdownGuard<'a, S, M> {
    slots: &'a [Arc<WorkerSlot<S, M>>],
}

impl<S, M> Drop for ShutdownGuard<'_, S, M> {
    fn drop(&mut self) {
        for slot in self.slots {
            slot.close();
        }
    }
}

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
> Search<'_, P, O, F, S>
{
    pub(super) fn run_parallel_layer(
        &mut self,
        pool: &ThreadPool,
        window: usize,
        layer_end: usize,
    ) -> SearchResult<P> {
        let provider = self.provider;
        let initial = window.min(layer_end - self.head);
        let mut next_spawn = self.head + initial;
        let mut parent_states = Vec::with_capacity(initial);
        let mut slots = Vec::with_capacity(initial);
        for node in &self.graph.states[self.head..next_spawn] {
            let state = Arc::clone(&node.state);
            slots.push(Arc::new(WorkerSlot::new(Arc::clone(&state))));
            parent_states.push(state);
        }

        // Spawn exactly `initial` persistent workers for this layer, one per
        // slot. Each slot streams events immediately and reuses its buffer.
        pool.in_place_scope_fifo(|scope| {
            let _guard = ShutdownGuard { slots: &slots };
            for slot in &slots {
                let slot = Arc::clone(slot);
                scope.spawn_fifo(move |_| run_slot_worker(&slot, provider));
            }

            let mut local_batch = VecDeque::with_capacity(32);
            let mut slot_idx = 0;
            let total = layer_end - self.head;
            for _ in 0..total {
                let parent = self.dequeue();
                let before = self.generated;
                let mut finished = false;
                while !finished {
                    finished = slots[slot_idx].take_batch(&mut local_batch);
                    while let Some(message) = local_batch.pop_front() {
                        match message {
                            Ok(event) => {
                                self.next_event(parent, &parent_states[slot_idx], event)?;
                            }
                            Err(error) => return self.next_error(parent, error),
                        }
                    }
                }
                self.finish_parent(parent, before)?;
                if next_spawn < layer_end {
                    let next_state = Arc::clone(&self.graph.states[next_spawn].state);
                    parent_states[slot_idx] = Arc::clone(&next_state);
                    slots[slot_idx].assign(Some(next_state));
                    next_spawn += 1;
                } else {
                    slots[slot_idx].assign(None);
                }
                slot_idx = (slot_idx + 1) % initial;
            }
            Ok(())
        })
    }
}

pub(super) struct FastKnownPriorMsg<P: TransitionProvider> {
    pub(super) edge: NextEdge<P>,
    pub(super) id: StateId,
    pub(super) shared_target: Option<Arc<P::State>>,
}

pub(super) struct FastKnownPriorSharedMsg<P: TransitionProvider> {
    pub(super) action: P::Action,
    pub(super) id: StateId,
    pub(super) target: Arc<P::State>,
}

pub(super) struct FastUnseenDirectMsg<P: TransitionProvider> {
    pub(super) edge: NextEdge<P>,
    pub(super) hash: u64,
    pub(super) inv_passed: bool,
}

pub(super) struct FastDedupWinnerMsg<P: TransitionProvider> {
    pub(super) state: Arc<P::State>,
    pub(super) action: P::Action,
    pub(super) hash: u64,
    pub(super) order: u64,
    pub(super) shard_idx: u16,
    pub(super) entry_idx: u32,
    pub(super) from_packed: bool,
    pub(super) inv_check: Option<Box<CheckOutcome<P>>>,
}

pub(super) struct FastKeyDedupWinnerMsg<P: TransitionProvider> {
    pub(super) state: Arc<P::State>,
    pub(super) action: P::Action,
    pub(super) key: Arc<P::Key>,
    pub(super) key_hash: u64,
    pub(super) order: u64,
    pub(super) shard_idx: u16,
    pub(super) entry_idx: u32,
    pub(super) inv_check: Option<Box<CheckOutcome<P>>>,
}

pub(super) type SymFpDedupEntry<S> = (u128, u16, Arc<S>);

pub(super) struct FastSymFpWinnerMsg<P: TransitionProvider> {
    pub(super) state: Arc<P::State>,
    pub(super) action: P::Action,
    pub(super) canon_fp: u128,
    pub(super) cand_perm: u16,
    pub(super) fp_hash: u64,
    pub(super) order: u64,
    pub(super) shard_idx: u16,
    pub(super) entry_idx: u32,
    pub(super) inv_check: Option<Box<CheckOutcome<P>>>,
}

pub(super) const PACKED_PARENT_END_BIT: u32 = 1 << 31;

pub(super) enum CheckedMessage<P: TransitionProvider> {
    FastKnownPrior(Box<FastKnownPriorMsg<P>>),
    FastKnownPriorShared(Box<FastKnownPriorSharedMsg<P>>),
    FastPriorCount(usize),
    FastUnseenDirect(Box<FastUnseenDirectMsg<P>>),
    FastDedupWinner(Box<FastDedupWinnerMsg<P>>),
    FastKeyDedupWinner(Box<FastKeyDedupWinnerMsg<P>>),
    FastSymFpWinner(Box<FastSymFpWinnerMsg<P>>),
    FastPackedRowWinner {
        hash: u64,
        entry_idx: u32,
        emit_seq: u32,
        action_ordinal: u16,
        priors: u16,
    },
    Candidate(Box<PreparedCandidate<P>>),
    Effect(Box<P::Effect>),
    Error(Box<ProviderError<P::Error>>),
    ParentEnd(usize),
    /// Run of consecutive parents that each had `> 0` known-prior successors
    /// and emitted no other messages: `(parent_count, total_generated)`.
    PriorParents(u32, usize),
}

struct ChunkSlotState<M> {
    turn: usize,
    events: Vec<M>,
    phase: SlotPhase,
    waiter: Waiter,
    shutdown: bool,
}

#[repr(align(128))]
pub(super) struct ChunkSlot<M> {
    state: Mutex<ChunkSlotState<M>>,
    ready: Condvar,
    turn_ready: Condvar,
}

impl<M> ChunkSlot<M> {
    pub(super) fn new(initial_turn: usize) -> Self {
        Self {
            state: Mutex::new(ChunkSlotState {
                turn: initial_turn,
                events: Vec::with_capacity(FLUSH_THRESHOLD),
                phase: SlotPhase::Running,
                waiter: Waiter::None,
                shutdown: false,
            }),
            ready: Condvar::new(),
            turn_ready: Condvar::new(),
        }
    }

    pub(super) fn wait_turn(&self, chunk_idx: usize) -> ControlFlow<()> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.turn < chunk_idx && !guard.shutdown {
            guard = self
                .turn_ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if guard.shutdown {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    pub(super) fn push_events(&self, buf: &mut Vec<M>) -> ControlFlow<()> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.phase != SlotPhase::Closed && guard.events.len() >= BUFFERED_EVENTS_PER_CHUNK {
            guard.waiter = Waiter::Producer;
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if guard.phase == SlotPhase::Closed {
            return ControlFlow::Break(());
        }
        if guard.events.is_empty() {
            std::mem::swap(&mut guard.events, buf);
        } else {
            guard.events.append(buf);
        }
        if guard.waiter == Waiter::Consumer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
        ControlFlow::Continue(())
    }

    pub(super) fn finish_chunk(&self, buf: &mut Vec<M>) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.phase != SlotPhase::Closed {
            if !buf.is_empty() {
                if guard.events.is_empty() {
                    std::mem::swap(&mut guard.events, buf);
                } else {
                    guard.events.append(buf);
                }
            }
            guard.phase = SlotPhase::Done;
        }
        if guard.waiter == Waiter::Consumer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
    }

    pub(super) fn take_batch(&self, batch: &mut Vec<M>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.events.is_empty() && guard.phase == SlotPhase::Running && !guard.shutdown {
            guard.waiter = Waiter::Consumer;
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        std::mem::swap(batch, &mut guard.events);
        let finished = guard.phase != SlotPhase::Running || guard.shutdown;
        if guard.waiter == Waiter::Producer {
            guard.waiter = Waiter::None;
            self.ready.notify_one();
        }
        finished
    }

    pub(super) fn advance_turn(&self, next_turn: usize) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.turn = next_turn;
        if !guard.shutdown {
            guard.phase = SlotPhase::Running;
        }
        self.turn_ready.notify_all();
    }

    pub(super) fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        guard.phase = SlotPhase::Closed;
        guard.shutdown = true;
        self.ready.notify_all();
        self.turn_ready.notify_all();
    }
}

pub(super) struct ChunkRing<M> {
    pub(super) slots: Box<[ChunkSlot<M>]>,
    pub(super) next_chunk: AtomicUsize,
    pub(super) closed: AtomicBool,
    pub(super) layer_start: usize,
    pub(super) layer_end: usize,
    pub(super) chunk_size: usize,
}

impl<M> ChunkRing<M> {
    pub(super) fn new(
        layer_start: usize,
        layer_end: usize,
        window: usize,
        chunk_size: usize,
    ) -> Self {
        let num_chunks = (layer_end - layer_start).div_ceil(chunk_size);
        let ring_len = (window * 4).min(num_chunks).max(1);
        let slots: Vec<_> = (0..ring_len).map(ChunkSlot::new).collect();
        Self {
            slots: slots.into_boxed_slice(),
            next_chunk: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
            layer_start,
            layer_end,
            chunk_size,
        }
    }

    pub(super) fn claim_next(&self) -> Option<(usize, Range<usize>)> {
        if self.closed.load(Ordering::Relaxed) {
            return None;
        }
        let chunk_idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        let start = self
            .layer_start
            .saturating_add(chunk_idx.saturating_mul(self.chunk_size));
        if start >= self.layer_end {
            return None;
        }
        let end = (start + self.chunk_size).min(self.layer_end);
        Some((chunk_idx, start..end))
    }

    pub(super) fn close_all(&self) {
        self.closed.store(true, Ordering::Relaxed);
        for slot in &self.slots {
            slot.close();
        }
    }
}

pub(super) struct ChunkShutdownGuard<'a, M> {
    pub(super) ring: &'a ChunkRing<M>,
}

impl<M> Drop for ChunkShutdownGuard<'_, M> {
    fn drop(&mut self) {
        self.ring.close_all();
    }
}

pub(super) struct PreparedCandidate<P: TransitionProvider> {
    pub(super) edge: NextEdge<P>,
    pub(super) pre_effects: Vec<P::Effect>,
    pub(super) decision: WorkerDecision<P>,
}

pub(super) enum WorkerDecision<P: TransitionProvider> {
    ValidationError(ProviderError<P::Error>),
    StateConstraintError(ProviderError<P::Error>),
    ActionConstraintError(ProviderError<P::Error>),
    VisitedKeyError(ProviderError<P::Error>),
    Rejected {
        inv_effects: Vec<P::Effect>,
        inv: EvalResult<P, Option<P::Property>>,
        act_effects: Vec<P::Effect>,
        act: Option<EvalResult<P, Option<P::Property>>>,
    },
    KnownPrior {
        id: StateId,
        shared_target: Option<Arc<P::State>>,
        act_effects: Vec<P::Effect>,
        act: EvalResult<P, Option<P::Property>>,
    },
    UnseenInPrior {
        key: Arc<P::Key>,
        inv_check: Option<CheckOutcome<P>>,
        act_check: OptionalCheckOutcome<P>,
    },
    UnseenDirect {
        hash: u64,
        inv_check: Option<CheckOutcome<P>>,
        act_check: OptionalCheckOutcome<P>,
    },
    UnseenSymFp {
        canon_fp: u128,
        cand_perm: u16,
        inv_check: Option<CheckOutcome<P>>,
        act_check: OptionalCheckOutcome<P>,
    },
}

pub(super) struct LayerClaimSet {
    slots: Box<[AtomicU64]>,
    mask: usize,
}

impl LayerClaimSet {
    pub(super) fn new(layer_size: usize) -> Self {
        let cap = (layer_size.saturating_mul(8))
            .next_power_of_two()
            .clamp(4096, 1 << 21);
        let slots: Vec<AtomicU64> = (0..cap).map(|_| AtomicU64::new(0)).collect();
        Self {
            slots: slots.into_boxed_slice(),
            mask: cap - 1,
        }
    }

    pub(super) fn claim(&self, hash: u64) -> bool {
        let tag = hash.max(1);
        let mut idx = slot_index(hash, self.mask);
        for _ in 0..4 {
            let slot = &self.slots[idx];
            let prev = slot.load(Ordering::Relaxed);
            if prev == tag {
                return false;
            }
            if prev == 0 {
                match slot.compare_exchange(0, tag, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return true,
                    Err(actual) if actual == tag => return false,
                    Err(_) => {}
                }
            }
            idx = (idx + 1) & self.mask;
        }
        false
    }
}

pub(super) enum StateRef<'a, S> {
    Borrowed(&'a S),
    Owned(S),
}

impl<S> std::ops::Deref for StateRef<'_, S> {
    type Target = S;

    fn deref(&self) -> &S {
        match self {
            Self::Borrowed(state) => state,
            Self::Owned(state) => state,
        }
    }
}

pub(super) enum FrozenStates<'a, S, A> {
    Dense(&'a [Node<S, A>]),
    Packed(&'a dyn StatePacker<S, A>),
}

impl<S, A> Copy for FrozenStates<'_, S, A> {}

impl<S, A> Clone for FrozenStates<'_, S, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S, A> FrozenStates<'a, S, A> {
    pub(super) fn state(&self, id: StateId) -> StateRef<'a, S> {
        match *self {
            Self::Dense(nodes) => StateRef::Borrowed(&nodes[id.index()].state),
            Self::Packed(packer) => StateRef::Owned(packer.decode(id)),
        }
    }

    pub(super) fn borrow_state_with_hashes<'b>(
        &self,
        id: StateId,
        prev_row: &mut Vec<u32>,
        slot_hashes: &mut Vec<u64>,
        total_hash: &mut u64,
        packed_buf: &'b mut Option<S>,
    ) -> (&'b S, bool)
    where
        'a: 'b,
    {
        match *self {
            Self::Dense(nodes) => (&nodes[id.index()].state, false),
            Self::Packed(packer) => packer.decode_into_with_hashes(
                id,
                prev_row,
                slot_hashes,
                total_hash,
                packed_buf,
                true,
            ),
        }
    }

    pub(super) const fn shared_state(&self, id: StateId) -> Option<&'a Arc<S>> {
        match *self {
            Self::Dense(nodes) => Some(&nodes[id.index()].state),
            Self::Packed(_) => None,
        }
    }

    pub(super) fn depth(&self, id: StateId) -> usize {
        match *self {
            Self::Dense(nodes) => nodes[id.index()].depth,
            Self::Packed(packer) => packer.depth(id),
        }
    }

    pub(super) fn equals_direct<P: TransitionProvider<State = S>>(
        &self,
        id: StateId,
        state: &S,
        provider: &P,
    ) -> bool {
        match *self {
            Self::Dense(nodes) => provider.direct_states_equal(&nodes[id.index()].state, state),
            Self::Packed(packer) => packer.equals_packed(id, state),
        }
    }

    pub(super) fn trace(&self, id: StateId) -> Witness<S, A> {
        match *self {
            Self::Dense(nodes) => trace_in(nodes, id),
            Self::Packed(packer) => packer.trace(id),
        }
    }

    pub(super) fn trace_through(
        &self,
        parent: StateId,
        target: Arc<S>,
        action: Arc<A>,
        target_id: Option<StateId>,
    ) -> Witness<S, A> {
        let mut witness = self.trace(parent);
        witness.steps.push(TraceStep {
            action,
            target,
            target_id,
        });
        witness
    }
}

pub(super) struct WorkerLayerCtx<'a, P: TransitionProvider, S> {
    pub(super) provider: &'a P,
    pub(super) frozen_visited: &'a super::visited::KeyVisited<P::Key>,
    pub(super) frozen_direct_visited: &'a DirectVisited,
    pub(super) frozen_sym_fp_visited: &'a super::visited::SymFpVisited,
    pub(super) frozen_states: FrozenStates<'a, P::State, P::Action>,
    pub(super) layer_claims: &'a std::sync::OnceLock<LayerClaimSet>,
    pub(super) layer_size: usize,
    pub(super) layer_dedup: Option<&'a LayerDedupTable<P::State>>,
    pub(super) layer_key_dedup: Option<&'a LayerDedupTable<P::Key>>,
    pub(super) layer_sym_fp_dedup: Option<&'a LayerDedupTable<SymFpDedupEntry<P::State>>>,
    pub(super) packed_dedup: Option<&'a PackedRowDedup>,
    pub(super) retain_edges: bool,
    pub(super) observes_raw_successors: bool,
    pub(super) can_share_target: &'a S,
}

impl<P: TransitionProvider, S> WorkerLayerCtx<'_, P, S> {
    pub(super) fn claim_hash(&self, hash: u64) -> bool {
        self.layer_claims
            .get_or_init(|| LayerClaimSet::new(self.layer_size))
            .claim(hash)
    }
}

pub(super) fn prepare_known_prior<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    edge: NextEdge<P>,
    pre_effects: Vec<P::Effect>,
    id: StateId,
) -> PreparedCandidate<P> {
    let mut act_effects = Vec::new();
    let act = ctx
        .provider
        .action_property(parent, &edge, &mut |e| act_effects.push(e));
    let shared_target = (ctx.retain_edges && matches!(act, Ok(None)))
        .then(|| ctx.frozen_states.shared_state(id))
        .flatten()
        .filter(|canonical| (ctx.can_share_target)(&edge.target, canonical))
        .map(Arc::clone);
    PreparedCandidate {
        edge,
        pre_effects,
        decision: WorkerDecision::KnownPrior {
            id,
            shared_target,
            act_effects,
            act,
        },
    }
}

pub(super) fn prepare_unseen_checks<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    edge: &NextEdge<P>,
    hash: u64,
) -> (Option<CheckOutcome<P>>, OptionalCheckOutcome<P>) {
    let inv_check = ctx
        .claim_hash(hash)
        .then(|| eval_invariant_from_parent(ctx.provider, parent, &edge.target));
    let mut act_effects = Vec::new();
    let act = (!matches!(inv_check, Some((_, Ok(Some(_)) | Err(_))))).then(|| {
        ctx.provider
            .action_property(parent, edge, &mut |e| act_effects.push(e))
    });
    (inv_check, (act_effects, act))
}

pub(super) fn prepare_candidate<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    edge: NextEdge<P>,
) -> PreparedCandidate<P> {
    let provider = ctx.provider;
    let mut pre_effects = Vec::new();
    if let Err(error) = provider.validate_state(&edge.target, &mut |e| pre_effects.push(e)) {
        return PreparedCandidate {
            edge,
            pre_effects,
            decision: WorkerDecision::ValidationError(error),
        };
    }
    let state_ok = match provider.state_constraint(&edge.target, &mut |e| pre_effects.push(e)) {
        Ok(ok) => ok,
        Err(error) => {
            return PreparedCandidate {
                edge,
                pre_effects,
                decision: WorkerDecision::StateConstraintError(error),
            };
        }
    };
    let admitted = if state_ok {
        match provider.action_constraint(parent, &edge, &mut |e| pre_effects.push(e)) {
            Ok(ok) => ok,
            Err(error) => {
                return PreparedCandidate {
                    edge,
                    pre_effects,
                    decision: WorkerDecision::ActionConstraintError(error),
                };
            }
        }
    } else {
        false
    };
    if !admitted {
        let (inv_effects, inv) = eval_invariant_from_parent(provider, parent, &edge.target);
        let mut act_effects = Vec::new();
        let act = matches!(inv, Ok(None))
            .then(|| provider.action_property(parent, &edge, &mut |e| act_effects.push(e)));
        return PreparedCandidate {
            edge,
            pre_effects,
            decision: WorkerDecision::Rejected {
                inv_effects,
                inv,
                act_effects,
                act,
            },
        };
    }
    if let Some(hash) = provider.direct_state_hash(&edge.target) {
        if let Some(id) = ctx.frozen_direct_visited.get(hash, |id| {
            ctx.frozen_states.equals_direct(id, &edge.target, provider)
        }) {
            return prepare_known_prior(ctx, parent, edge, pre_effects, id);
        }
        let (inv_check, act_check) = prepare_unseen_checks(ctx, parent, &edge, hash);
        return PreparedCandidate {
            edge,
            pre_effects,
            decision: WorkerDecision::UnseenDirect {
                hash,
                inv_check,
                act_check,
            },
        };
    }
    if let Some(res) = provider.exact_sym_fp128(&edge.target) {
        return prepare_candidate_sym_fp(ctx, parent, edge, pre_effects, res);
    }
    let key = match provider.visited_key(&edge.target, &mut |e| pre_effects.push(e)) {
        Ok(key) => key,
        Err(error) => {
            return PreparedCandidate {
                edge,
                pre_effects,
                decision: WorkerDecision::VisitedKeyError(error),
            };
        }
    };
    if let Some(id) = ctx.frozen_visited.get(&key) {
        return prepare_known_prior(ctx, parent, edge, pre_effects, id);
    }
    let key_hash = FastBuildHasher::default().hash_one(&key);
    let (inv_check, act_check) = prepare_unseen_checks(ctx, parent, &edge, key_hash);
    PreparedCandidate {
        edge,
        pre_effects,
        decision: WorkerDecision::UnseenInPrior {
            key: Arc::new(key),
            inv_check,
            act_check,
        },
    }
}

fn prepare_candidate_sym_fp<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    edge: NextEdge<P>,
    pre_effects: Vec<P::Effect>,
    res: crate::ExactSymFpResult<P::Error>,
) -> PreparedCandidate<P> {
    let (canon_fp, cand_perm) = match res {
        Ok(pair) => pair,
        Err(error) => {
            return PreparedCandidate {
                edge,
                pre_effects,
                decision: WorkerDecision::VisitedKeyError(error),
            };
        }
    };
    if let Some(id) = ctx.frozen_sym_fp_visited.get(canon_fp, |id, stored_perm| {
        let stored = ctx.frozen_states.state(id);
        ctx.provider
            .exact_sym_states_equal(&edge.target, cand_perm, &stored, stored_perm)
    }) {
        return prepare_known_prior(ctx, parent, edge, pre_effects, id);
    }
    let fp_hash = super::visited::sym_fp_hash(canon_fp);
    let (inv_check, act_check) = prepare_unseen_checks(ctx, parent, &edge, fp_hash);
    PreparedCandidate {
        edge,
        pre_effects,
        decision: WorkerDecision::UnseenSymFp {
            canon_fp,
            cand_perm,
            inv_check,
            act_check,
        },
    }
}

fn collapse_known_prior_message<P: TransitionProvider, S>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    edge: NextEdge<P>,
    id: StateId,
    shared_target: Option<Arc<P::State>>,
) -> CheckedMessage<P> {
    if !ctx.observes_raw_successors {
        if !ctx.retain_edges {
            return CheckedMessage::FastPriorCount(1);
        }
        if let Some(target) = shared_target {
            return CheckedMessage::FastKnownPriorShared(Box::new(FastKnownPriorSharedMsg {
                action: edge.action,
                id,
                target,
            }));
        }
    }
    CheckedMessage::FastKnownPrior(Box::new(FastKnownPriorMsg {
        edge,
        id,
        shared_target,
    }))
}

fn dedup_unseen_direct_candidate<
    P: TransitionProvider,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    (parent_id, emit_seq): (StateId, u32),
    edge: NextEdge<P>,
    hash: u64,
    inv_check: Option<CheckOutcome<P>>,
) -> CheckedMessage<P> {
    let Some(dedup) = ctx.layer_dedup else {
        return CheckedMessage::FastUnseenDirect(Box::new(FastUnseenDirectMsg {
            edge,
            hash,
            inv_passed: inv_check
                .as_ref()
                .is_some_and(|(eff, res)| eff.is_empty() && matches!(res, Ok(None))),
        }));
    };
    let order = (u64::try_from(parent_id.index()).unwrap_or(0) << 24) | u64::from(emit_seq);
    match dedup.probe_or_insert(hash, order, edge.target, |a, b| {
        ctx.provider.direct_states_equal(a, b)
    }) {
        crate::layer_dedup::DedupOutcome::Duplicate(_) => CheckedMessage::FastPriorCount(1),
        crate::layer_dedup::DedupOutcome::Tentative {
            state,
            shard_idx,
            entry_idx,
        } => {
            let (inv_effects, inv) = inv_check
                .unwrap_or_else(|| eval_invariant_from_parent(ctx.provider, parent, &state));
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

fn prepare_unseen_direct_msg<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    (parent_id, emit_seq): (StateId, u32),
    edge: NextEdge<P>,
    hash: u64,
    inv_check: Option<CheckOutcome<P>>,
) -> CheckedMessage<P> {
    if ctx.layer_dedup.is_some() && emit_seq < (1 << 24) && parent_id.index() < (1 << 40) {
        return dedup_unseen_direct_candidate(
            ctx,
            parent,
            (parent_id, emit_seq),
            edge,
            hash,
            inv_check,
        );
    }
    CheckedMessage::FastUnseenDirect(Box::new(FastUnseenDirectMsg {
        edge,
        hash,
        inv_passed: inv_check.is_some(),
    }))
}

fn dedup_unseen_keyed_msg<P: TransitionProvider, S>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    (parent_id, emit_seq): (StateId, u32),
    edge: NextEdge<P>,
    pre_effects: Vec<P::Effect>,
    key: Arc<P::Key>,
    (inv_check, act_check): (CheckOutcome<P>, OptionalCheckOutcome<P>),
) -> CheckedMessage<P> {
    if let Some(dedup) = ctx.layer_key_dedup
        && emit_seq < (1 << 24)
        && parent_id.index() < (1 << 40)
    {
        match Arc::try_unwrap(key) {
            Ok(raw_key) => {
                let key_hash = FastBuildHasher::default().hash_one(&raw_key);
                let order =
                    (u64::try_from(parent_id.index()).unwrap_or(0) << 24) | u64::from(emit_seq);
                return match dedup.probe_or_insert(key_hash, order, raw_key, |a, b| a == b) {
                    crate::layer_dedup::DedupOutcome::Duplicate(_) => {
                        CheckedMessage::FastPriorCount(1)
                    }
                    crate::layer_dedup::DedupOutcome::Tentative { state: key_arc, .. } => {
                        CheckedMessage::Candidate(Box::new(PreparedCandidate {
                            edge,
                            pre_effects,
                            decision: WorkerDecision::UnseenInPrior {
                                key: key_arc,
                                inv_check: Some(inv_check),
                                act_check,
                            },
                        }))
                    }
                };
            }
            Err(shared_key) => {
                return CheckedMessage::Candidate(Box::new(PreparedCandidate {
                    edge,
                    pre_effects,
                    decision: WorkerDecision::UnseenInPrior {
                        key: shared_key,
                        inv_check: Some(inv_check),
                        act_check,
                    },
                }));
            }
        }
    }
    CheckedMessage::Candidate(Box::new(PreparedCandidate {
        edge,
        pre_effects,
        decision: WorkerDecision::UnseenInPrior {
            key,
            inv_check: Some(inv_check),
            act_check,
        },
    }))
}

pub(super) fn prepare_message<P: TransitionProvider, S: Fn(&P::State, &P::State) -> bool + Sync>(
    ctx: &WorkerLayerCtx<'_, P, S>,
    parent: &P::State,
    (parent_id, emit_seq): (StateId, u32),
    edge: NextEdge<P>,
) -> CheckedMessage<P> {
    let prepared = prepare_candidate(ctx, parent, edge);
    if !prepared.pre_effects.is_empty() {
        return CheckedMessage::Candidate(Box::new(prepared));
    }
    match prepared.decision {
        WorkerDecision::KnownPrior {
            id,
            shared_target,
            act_effects,
            act: Ok(None),
        } if act_effects.is_empty() => {
            collapse_known_prior_message(ctx, prepared.edge, id, shared_target)
        }
        WorkerDecision::UnseenDirect {
            hash,
            inv_check: Some((inv_effects, Ok(None))),
            act_check: (ref act_effects, Some(Ok(None))),
        } if inv_effects.is_empty() && act_effects.is_empty() => prepare_unseen_direct_msg(
            ctx,
            parent,
            (parent_id, emit_seq),
            prepared.edge,
            hash,
            Some((inv_effects, Ok(None))),
        ),
        WorkerDecision::UnseenDirect {
            hash,
            inv_check: None,
            act_check: (ref act_effects, Some(Ok(None))),
        } if act_effects.is_empty() => prepare_unseen_direct_msg(
            ctx,
            parent,
            (parent_id, emit_seq),
            prepared.edge,
            hash,
            None,
        ),
        WorkerDecision::UnseenInPrior {
            key,
            inv_check: Some((inv_effects, Ok(None))),
            act_check: (act_effects, Some(Ok(None))),
        } if inv_effects.is_empty() && act_effects.is_empty() => dedup_unseen_keyed_msg(
            ctx,
            (parent_id, emit_seq),
            prepared.edge,
            prepared.pre_effects,
            key,
            ((inv_effects, Ok(None)), (act_effects, Some(Ok(None)))),
        ),
        WorkerDecision::Rejected {
            ref inv_effects,
            inv: Ok(None),
            ref act_effects,
            act: Some(Ok(None)) | None,
        } if !ctx.observes_raw_successors && inv_effects.is_empty() && act_effects.is_empty() => {
            CheckedMessage::FastPriorCount(1)
        }
        decision => CheckedMessage::Candidate(Box::new(PreparedCandidate {
            edge: prepared.edge,
            pre_effects: prepared.pre_effects,
            decision,
        })),
    }
}
