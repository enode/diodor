use std::sync::Arc;

use rayon::ThreadPool;

use crate::layer_dedup::{LayerDedupTable, PackedRowDedup, UnlockedPackedRows};
use crate::{
    Edge, ErrorTrace, NativeErrorKind, Node, Observer, Outcome, Phase, ProviderError, StateId,
    StatePacker, TransitionProvider,
};

use super::commit::{drain_checked_chunk, layer_entry_equals_state};
use super::packed::run_checked_chunk_worker;
use super::parallel::{
    ChunkRing, ChunkShutdownGuard, FrozenStates, SymFpDedupEntry, WorkerLayerCtx,
};
use super::visited::{DirectVisited, LayerDirectVisited, LayerKeyVisited, LayerSymFpVisited};
use super::{FLUSH_THRESHOLD, Search, SearchResult};

#[inline]
fn adaptive_bfs_chunk_size(total: usize, window: usize) -> usize {
    if total < 256 {
        (total / (window * 4)).clamp(1, 8)
    } else if total < 4096 {
        (total / (window * 6)).clamp(8, 32)
    } else {
        (total / (window * 4)).clamp(32, 512)
    }
}

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool + Sync,
> Search<'_, P, O, F, S>
where
    P::Key: Send + Sync,
    P::Property: Send,
    P::Action: Sync,
{
    pub(super) fn run_parallel_layer_checked(
        &mut self,
        pool: &ThreadPool,
        window: usize,
        layer_end: usize,
    ) -> SearchResult<P> {
        let retain_edges = self.graph.edges.is_some();
        let (layer_dedup, packed_dedup, has_extensional_alias) =
            self.prepare_layer_dedups(retain_edges);
        let (provider, can_share_target) = (self.provider, &self.can_share_target);
        let layer_start = self.head;
        let total = layer_end - layer_start;
        let chunk_size = adaptive_bfs_chunk_size(total, window);
        let ring = ChunkRing::new(layer_start, layer_end, window, chunk_size);
        let workers = window.min(ring.slots.len());
        let frozen_states = match self.packed.as_deref() {
            Some(packer) => FrozenStates::Packed(packer),
            None => FrozenStates::Dense(&self.graph.states[..layer_end]),
        };
        let use_key_dedup = layer_dedup.is_some() && self.provider.has_pure_invariants();
        let layer_key_dedup =
            (use_key_dedup && self.sym_fp_visited.is_empty()).then(LayerDedupTable::<P::Key>::new);
        let layer_sym_fp_dedup = (use_key_dedup && !self.sym_fp_visited.is_empty())
            .then(LayerDedupTable::<SymFpDedupEntry<P::State>>::new);
        let layer_claims = std::sync::OnceLock::new();
        let worker_ctx = WorkerLayerCtx {
            provider,
            frozen_visited: &self.visited,
            frozen_direct_visited: &self.direct_visited,
            frozen_sym_fp_visited: &self.sym_fp_visited,
            frozen_states,
            layer_claims: &layer_claims,
            layer_size: total,
            layer_dedup: layer_dedup.as_ref(),
            layer_key_dedup: layer_key_dedup.as_ref(),
            layer_sym_fp_dedup: layer_sym_fp_dedup.as_ref(),
            packed_dedup: packed_dedup.as_ref(),
            retain_edges,
            observes_raw_successors: self.observer.observes_raw_successors(),
            can_share_target,
        };
        let hint = if packed_dedup.is_some() { total } else { 0 };
        let (mut layer_visited, mut layer_sym_fp_visited) = (
            LayerKeyVisited::<P::Key>::default(),
            LayerSymFpVisited::default(),
        );
        let mut layer_direct_visited = LayerDirectVisited::from_pool(
            std::mem::take(&mut self.layer_scratch.direct_pending),
            hint,
        );
        let mut batch = CheckedLayerBatch::from_pool(
            std::mem::take(&mut self.layer_scratch.entries),
            std::mem::take(&mut self.layer_scratch.dense_nodes),
            hint,
            frozen_states.depth(StateId(layer_start)) + 1,
        );
        let (mut generated, mut head, mut error_trace) = (self.generated, self.head, None);
        let mut commit = LayerCommit {
            provider,
            observer: &mut *self.observer,
            retain_edge_action: &mut self.retain_edge_action,
            can_share_target,
            frozen_states,
            frozen_direct_visited: &self.direct_visited,
            layer_dedup: layer_dedup.as_ref(),
            layer_key_dedup: layer_key_dedup.as_ref(),
            layer_sym_fp_dedup: layer_sym_fp_dedup.as_ref(),
            packed_dedup: packed_dedup.as_ref(),
            has_extensional_alias,
            had_fallback_candidate: has_extensional_alias,
            key_fallback_flags: 0,
            layer_visited: &mut layer_visited,
            layer_sym_fp_visited: &mut layer_sym_fp_visited,
            layer_direct_visited: &mut layer_direct_visited,
            layer_entries: &mut batch.entries,
            dense_nodes: &mut batch.dense_nodes,
            has_packed: &mut batch.has_packed,
            violating_tail: &mut batch.violating_tail,
            edges: self.graph.edges.as_mut(),
            generated: &mut generated,
            error_trace: &mut error_trace,
            layer_end,
        };
        let check_deadlock =
            self.options.check_deadlock.unwrap_or(true) && !self.options.cli_deadlock_disabled;
        let result = run_checked_ring(
            pool,
            &ring,
            &worker_ctx,
            &mut commit,
            (workers, layer_start, layer_end, chunk_size),
            &mut head,
            check_deadlock,
        );
        drop((layer_dedup, layer_key_dedup, layer_sym_fp_dedup));
        batch.unlocked_rows = packed_dedup.map(PackedRowDedup::into_unlocked);
        self.commit_checked_layer(
            pool,
            (generated, head),
            error_trace,
            batch,
            (layer_direct_visited, layer_visited, layer_sym_fp_visited),
        );
        self.provider.on_layer_barrier();
        result
    }

    fn prepare_layer_dedups(
        &mut self,
        retain_edges: bool,
    ) -> (
        Option<LayerDedupTable<P::State>>,
        Option<PackedRowDedup>,
        bool,
    ) {
        let layer_dedup =
            (!retain_edges && !self.observer.observes_raw_successors()).then(LayerDedupTable::new);
        let packed_dedup =
            (layer_dedup.is_some() && self.packed.is_some() && self.provider.has_pure_invariants())
                .then(|| {
                    self.packed_dedup_pool
                        .take()
                        .unwrap_or_else(PackedRowDedup::new)
                });
        let had_alias = self
            .packed
            .as_deref()
            .is_some_and(StatePacker::has_extensional_alias);
        (layer_dedup, packed_dedup, had_alias)
    }

    fn commit_checked_layer(
        &mut self,
        pool: &ThreadPool,
        (generated, head): (usize, usize),
        error_trace: Option<ErrorTrace<P::State, P::Action>>,
        mut batch: CheckedLayerBatch<P>,
        (layer_direct_visited, layer_visited, layer_sym_fp_visited): (
            LayerDirectVisited,
            LayerKeyVisited<P::Key>,
            LayerSymFpVisited,
        ),
    ) {
        let unqueued_tail = usize::from(batch.violating_tail);
        self.generated = generated;
        self.head = head;
        if error_trace.is_some() {
            self.error_trace = error_trace;
        }
        if let Some(last) = batch.entries.last() {
            self.max_depth = self
                .max_depth
                .max(last.depth(batch.child_depth, &batch.dense_nodes));
        }
        let total_added = batch.entries.len();
        if let Some(packer) = &mut self.packed {
            let mut recycled = None;
            if total_added >= 1024 {
                let direct = &mut self.direct_visited;
                let visited = &mut self.visited;
                let sym_fp = &mut self.sym_fp_visited;
                pool.install(|| {
                    rayon::join(
                        || recycled = batch.append_to_packer(packer),
                        || {
                            direct.extend_from_layer(&layer_direct_visited);
                            visited.extend_from_layer(layer_visited);
                            sym_fp.extend_from_layer(layer_sym_fp_visited);
                        },
                    );
                });
            } else {
                recycled = batch.append_to_packer(packer);
                self.direct_visited.extend_from_layer(&layer_direct_visited);
                self.visited.extend_from_layer(layer_visited);
                self.sym_fp_visited.extend_from_layer(layer_sym_fp_visited);
            }
            self.packed_dedup_pool = recycled;
            self.ready = packer.len().saturating_sub(unqueued_tail);
        } else {
            self.graph.states.append(&mut batch.dense_nodes);
            self.ready = self.graph.states.len().saturating_sub(unqueued_tail);
            if total_added >= 4096 {
                let direct = &mut self.direct_visited;
                pool.install(|| direct.extend_from_layer(&layer_direct_visited));
            } else {
                self.direct_visited.extend_from_layer(&layer_direct_visited);
            }
            self.visited.extend_from_layer(layer_visited);
            self.sym_fp_visited.extend_from_layer(layer_sym_fp_visited);
        }
        batch.entries.clear();
        batch.dense_nodes.clear();
        Self::shrink_layer_batch_capacity(&mut batch.entries, total_added);
        self.layer_scratch.entries = batch.entries;
        self.layer_scratch.dense_nodes = batch.dense_nodes;
        self.layer_scratch.direct_pending = layer_direct_visited.into_cleared_pending();
    }

    fn shrink_layer_batch_capacity<T>(entries: &mut Vec<T>, total_added: usize) {
        if entries.capacity() > 65_536 && entries.capacity() > total_added.saturating_mul(4) {
            entries.shrink_to(total_added.saturating_mul(2).max(65_536));
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PackedRowEntry {
    pub(super) entry_idx: u32,
    pub(super) from: u32,
    pub(super) action_ordinal: u16,
    pub(super) shard_idx: u8,
}

pub(super) fn encode_wide_packed_row(
    unlocked: &UnlockedPackedRows,
    p: PackedRowEntry,
    dst: &mut [u8],
) -> (StateId, u32) {
    crate::worker_caches::with(|caches| {
        let mut buf = caches.flush_row_scratch.borrow_mut();
        unlocked.copy_row_into(u16::from(p.shard_idx), p.entry_idx, &mut buf);
        if dst.len() == buf.len() * 2 {
            for (chunk, &val) in dst.as_chunks_mut::<2>().0.iter_mut().zip(buf.iter()) {
                *chunk = u16::try_from(val).unwrap_or(0).to_le_bytes();
            }
        } else if dst.len() == buf.len() * 4 {
            for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(buf.iter()) {
                *chunk = val.to_le_bytes();
            }
        } else if dst.len() == buf.len() {
            for (cell, &val) in dst.iter_mut().zip(buf.iter()) {
                *cell = u8::try_from(val).unwrap_or(0);
            }
        }
    });
    (
        StateId(usize::try_from(p.from).unwrap_or(0)),
        u32::from(p.action_ordinal),
    )
}

#[derive(Clone, Copy)]
pub(super) enum LayerEntry {
    Dense(u32),
    Packed(PackedRowEntry),
}

impl LayerEntry {
    pub(super) fn depth<S, A>(self, packed_depth: usize, dense_nodes: &[Node<S, A>]) -> usize {
        match self {
            Self::Dense(idx) => dense_nodes
                .get(usize::try_from(idx).unwrap_or(usize::MAX))
                .map_or(packed_depth, |n| n.depth),
            Self::Packed(_) => packed_depth,
        }
    }

    pub(super) fn dense_state<S, A>(self, dense_nodes: &[Node<S, A>]) -> Option<&Arc<S>> {
        match self {
            Self::Dense(idx) => dense_nodes
                .get(usize::try_from(idx).unwrap_or(usize::MAX))
                .map(|n| &n.state),
            Self::Packed(_) => None,
        }
    }
}

pub(super) struct CheckedLayerBatch<P: TransitionProvider> {
    pub(super) entries: Vec<LayerEntry>,
    pub(super) dense_nodes: Vec<Node<P::State, P::Action>>,
    pub(super) has_packed: bool,
    pub(super) violating_tail: bool,
    pub(super) child_depth: usize,
    pub(super) unlocked_rows: Option<UnlockedPackedRows>,
}

impl<P: TransitionProvider> CheckedLayerBatch<P> {
    pub(super) fn from_pool(
        mut entries: Vec<LayerEntry>,
        mut dense_nodes: Vec<Node<P::State, P::Action>>,
        cap: usize,
        child_depth: usize,
    ) -> Self {
        entries.clear();
        dense_nodes.clear();
        if entries.capacity() < cap {
            entries.reserve(cap - entries.capacity());
        }
        Self {
            entries,
            dense_nodes,
            has_packed: false,
            violating_tail: false,
            child_depth,
            unlocked_rows: None,
        }
    }

    pub(super) fn flush_packed_slice(
        slice: &[LayerEntry],
        depth: usize,
        unlocked: &UnlockedPackedRows,
        packer: &mut Box<dyn StatePacker<P::State, P::Action>>,
        row_buf: &mut Vec<u32>,
    ) where
        P::State: Sync,
        P::Action: Sync,
    {
        if slice.is_empty() {
            return;
        }
        if slice.len() >= 1024 {
            if packer.is_u8_rows()
                && unlocked.all_u8()
                && packer.append_packed_u8_batch(slice.len(), depth, &|idx, dst| {
                    if let LayerEntry::Packed(p) = slice[idx] {
                        if let Some(src) = unlocked.row_u8(u16::from(p.shard_idx), p.entry_idx) {
                            dst.copy_from_slice(src);
                        }
                        (
                            StateId(usize::try_from(p.from).unwrap_or(0)),
                            u32::from(p.action_ordinal),
                        )
                    } else {
                        (StateId(0), 0)
                    }
                })
            {
                return;
            }
            if !packer.is_u8_rows()
                && packer.append_packed_u8_batch(slice.len(), depth, &|idx, dst| {
                    if let LayerEntry::Packed(p) = slice[idx] {
                        encode_wide_packed_row(unlocked, p, dst)
                    } else {
                        (StateId(0), 0)
                    }
                })
            {
                return;
            }
        }
        for entry in slice {
            if let LayerEntry::Packed(p) = *entry {
                let shard_u16 = u16::from(p.shard_idx);
                let from_id = StateId(usize::try_from(p.from).unwrap_or(0));
                let ord_u32 = u32::from(p.action_ordinal);
                if let Some(u8_row) = unlocked.row_u8(shard_u16, p.entry_idx) {
                    packer.append_packed_row_u8_ordinal(u8_row, from_id, ord_u32, depth);
                } else {
                    unlocked.copy_row_into(shard_u16, p.entry_idx, row_buf);
                    packer.append_packed_row_ordinal(row_buf, from_id, ord_u32, depth);
                }
            }
        }
    }

    pub(super) fn append_to_packer(
        &mut self,
        packer: &mut Box<dyn StatePacker<P::State, P::Action>>,
    ) -> Option<PackedRowDedup>
    where
        P::State: Sync,
        P::Action: Sync,
    {
        if self.has_packed
            && let Some(unlocked) = self.unlocked_rows.take()
        {
            packer.reserve(self.entries.len());
            let mut row_buf = Vec::new();
            let mut dense_iter = self.dense_nodes.drain(..);
            let mut i = 0;
            let len = self.entries.len();
            while i < len {
                match self.entries[i] {
                    LayerEntry::Packed(_) => {
                        let start = i;
                        i += 1;
                        while i < len && matches!(self.entries[i], LayerEntry::Packed(_)) {
                            i += 1;
                        }
                        Self::flush_packed_slice(
                            &self.entries[start..i],
                            self.child_depth,
                            &unlocked,
                            packer,
                            &mut row_buf,
                        );
                    }
                    LayerEntry::Dense(_) => {
                        let start = i;
                        i += 1;
                        while i < len && matches!(self.entries[i], LayerEntry::Dense(_)) {
                            i += 1;
                        }
                        let run_len = i - start;
                        if run_len == 1 {
                            if let Some(node) = dense_iter.next() {
                                packer.append_node(node);
                            }
                        } else {
                            let batch: Vec<_> = dense_iter.by_ref().take(run_len).collect();
                            packer.append_nodes(batch);
                        }
                    }
                }
            }
            drop(dense_iter);
            self.entries.clear();
            return Some(unlocked.into_cleared_dedup());
        }
        let nodes = std::mem::take(&mut self.dense_nodes);
        self.entries.clear();
        packer.append_nodes(nodes);
        self.unlocked_rows
            .take()
            .map(UnlockedPackedRows::into_cleared_dedup)
    }
}

pub(super) struct LayerCommit<'a, P: TransitionProvider, O, F, S> {
    pub(super) provider: &'a P,
    pub(super) observer: &'a mut O,
    pub(super) retain_edge_action: &'a mut F,
    pub(super) can_share_target: &'a S,
    pub(super) frozen_states: FrozenStates<'a, P::State, P::Action>,
    pub(super) frozen_direct_visited: &'a DirectVisited,
    pub(super) layer_dedup: Option<&'a LayerDedupTable<P::State>>,
    pub(super) layer_key_dedup: Option<&'a LayerDedupTable<P::Key>>,
    pub(super) layer_sym_fp_dedup: Option<&'a LayerDedupTable<SymFpDedupEntry<P::State>>>,
    pub(super) packed_dedup: Option<&'a PackedRowDedup>,
    pub(super) has_extensional_alias: bool,
    pub(super) had_fallback_candidate: bool,
    pub(super) key_fallback_flags: u8,
    pub(super) layer_visited: &'a mut LayerKeyVisited<P::Key>,
    pub(super) layer_sym_fp_visited: &'a mut LayerSymFpVisited,
    pub(super) layer_direct_visited: &'a mut LayerDirectVisited,
    pub(super) layer_entries: &'a mut Vec<LayerEntry>,
    pub(super) dense_nodes: &'a mut Vec<Node<P::State, P::Action>>,
    pub(super) has_packed: &'a mut bool,
    pub(super) violating_tail: &'a mut bool,
    pub(super) edges: Option<&'a mut Vec<Edge<P::State, P::Action>>>,
    pub(super) generated: &'a mut usize,
    pub(super) error_trace: &'a mut Option<ErrorTrace<P::State, P::Action>>,
    pub(super) layer_end: usize,
}

impl<P: TransitionProvider, O, F, S> LayerCommit<'_, P, O, F, S> {
    pub(super) fn push_dense(&mut self, node: Node<P::State, P::Action>) {
        let idx = u32::try_from(self.dense_nodes.len()).unwrap_or(u32::MAX);
        self.dense_nodes.push(node);
        self.layer_entries.push(LayerEntry::Dense(idx));
    }

    pub(super) fn insert_layer_state(&mut self, hash: u64, state: &P::State) -> (StateId, bool) {
        let next_id = StateId(self.layer_end + self.layer_entries.len());
        let (layer_end, entries, dense_nodes, provider, frozen, dedup) = (
            self.layer_end,
            &self.layer_entries,
            &self.dense_nodes,
            self.provider,
            self.frozen_states,
            self.packed_dedup,
        );
        self.layer_direct_visited.get_or_insert(
            hash,
            |id| {
                layer_entry_equals_state(
                    entries[id.index() - layer_end],
                    dense_nodes,
                    state,
                    provider,
                    frozen,
                    dedup,
                )
            },
            next_id,
        )
    }
}

pub(super) fn replay_effects<P: TransitionProvider, O: Observer<P>>(
    observer: &mut O,
    effects: Vec<P::Effect>,
) -> SearchResult<P> {
    for effect in effects {
        observer.try_effect(effect)?;
    }
    Ok(())
}

pub(super) fn commit_eval_error<P: TransitionProvider, O: Observer<P>, T>(
    provider: &P,
    observer: &mut O,
    phase: Phase,
    error: ProviderError<P::Error>,
) -> SearchResult<P, T> {
    match &error {
        ProviderError::Evaluation(diagnostic)
        | ProviderError::Native {
            kind: NativeErrorKind::Assertion | NativeErrorKind::ViewEvaluation,
            diagnostic,
        } => {
            let mut written = Ok(());
            provider.on_evaluation_error(phase, diagnostic, &mut |effect| {
                if written.is_ok() {
                    written = observer.try_effect(effect);
                }
            });
            written?;
        }
        _ => {}
    }
    Err(Outcome::Error { phase, error })
}

fn run_checked_ring<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: Fn(&P::State, &P::State) -> bool + Sync,
>(
    pool: &ThreadPool,
    ring: &ChunkRing<super::parallel::CheckedMessage<P>>,
    worker_ctx: &WorkerLayerCtx<'_, P, S>,
    commit: &mut LayerCommit<'_, P, O, F, S>,
    (workers, layer_start, layer_end, chunk_size): (usize, usize, usize, usize),
    head: &mut usize,
    check_deadlock: bool,
) -> SearchResult<P>
where
    P::Key: Send + Sync,
    P::Property: Send,
    P::Action: Sync,
{
    pool.in_place_scope_fifo(|scope| {
        let _guard = ChunkShutdownGuard { ring };
        for _ in 0..workers {
            scope.spawn_fifo(move |_| {
                run_checked_chunk_worker(ring, worker_ctx);
            });
        }

        let mut local_batch = Vec::with_capacity(FLUSH_THRESHOLD * 2);
        let ring_len = ring.slots.len();
        let mut chunk_idx = 0;
        while *head < layer_end {
            let start = layer_start + chunk_idx * chunk_size;
            let end = (start + chunk_size).min(layer_end);
            let slot = &ring.slots[chunk_idx % ring_len];
            drain_checked_chunk(
                commit,
                slot,
                &mut local_batch,
                start..end,
                head,
                check_deadlock,
            )?;
            slot.advance_turn(chunk_idx + ring_len);
            chunk_idx += 1;
        }
        Ok(())
    })
}
