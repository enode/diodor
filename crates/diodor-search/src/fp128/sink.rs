use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::{FastNextEvent, FastNextSink, StateId, StatePacker, Transition, TransitionProvider};

use super::atomic::{ClaimJournal, Fp128Store};
use super::table::{Fp128Shard, WorkerFp128Cache};
use super::trace::TraceParent;
use super::{Fp128Violation, fp_lo32, state_fp128};

pub(super) struct SharedControl<'a> {
    pub(super) search_id: u64,
    pub(super) distinct: &'a AtomicUsize,
    pub(super) max_states: Option<usize>,
    pub(super) abort: &'a AtomicBool,
    pub(super) record_trace: &'a AtomicBool,
    pub(super) check_deadlock: bool,
}

pub(super) struct ChunkOutput<S, F> {
    pub(super) generated: usize,
    pub(super) distinct_added: usize,
    pub(super) next_states: Vec<(Option<StateId>, S)>,
    pub(super) next_packed_rows: Vec<u8>,
    pub(super) next_packed_rows_u16: Vec<u16>,
    pub(super) next_hybrid: Option<Box<dyn std::any::Any + Send>>,
    pub(super) packed_parents: Vec<TraceParent>,
    pub(super) packed_u16_parents: Vec<TraceParent>,
    pub(super) hybrid_row_parents: Vec<TraceParent>,
    pub(super) hybrid_sparse_parents: Vec<TraceParent>,
    pub(super) state_parents: Vec<TraceParent>,
    pub(super) claimed_atomic_slots: ClaimJournal,
    pub(super) effects: Vec<F>,
    pub(super) violation: Option<Fp128Violation<S>>,
    pub(super) needs_replay: bool,
    pub(super) hit_limit: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SinkStop {
    None,
    NeedsReplay,
    Violation,
    HitLimit,
}

pub(super) struct PackedParent<'a, S, A> {
    pub(super) packer: &'a dyn StatePacker<S, A>,
    pub(super) parent_id: StateId,
    pub(super) parent_hashes128: Option<(u64, &'a [u64], u64, &'a [u64])>,
}

pub(super) struct Fp128Sink<'a, P: TransitionProvider, V: Fp128Store> {
    pub(super) provider: &'a P,
    pub(super) parent: Option<&'a P::State>,
    pub(super) parent_idx: u32,
    pub(super) packed_parent: Option<PackedParent<'a, P::State, P::Action>>,
    pub(super) visited: &'a mut V,
    pub(super) l1: &'a mut WorkerFp128Cache,
    pub(super) ctrl: &'a SharedControl<'a>,
    pub(super) record_trace: bool,
    pub(super) generated: usize,
    pub(super) distinct_added: usize,
    pub(super) last_probe_inserted: bool,
    pub(super) last_probe_fp: u128,
    pub(super) stop: SinkStop,
    pub(super) violation: Option<Fp128Violation<P::State>>,
    pub(super) next_states: &'a mut Vec<(Option<StateId>, P::State)>,
    pub(super) next_packed_rows: &'a mut Vec<u8>,
    pub(super) next_packed_rows_u16: &'a mut Vec<u16>,
    pub(super) next_hybrid: &'a mut Option<Box<dyn std::any::Any + Send>>,
    pub(super) packed_parents: &'a mut Vec<TraceParent>,
    pub(super) packed_u16_parents: &'a mut Vec<TraceParent>,
    pub(super) hybrid_row_parents: &'a mut Vec<TraceParent>,
    pub(super) hybrid_sparse_parents: &'a mut Vec<TraceParent>,
    pub(super) state_parents: &'a mut Vec<TraceParent>,
    pub(super) effects: &'a mut Vec<P::Effect>,
}

impl<P: TransitionProvider, V: Fp128Store> Fp128Sink<'_, P, V> {
    #[inline]
    fn insert_fp(&mut self, fp: u128) -> bool {
        let norm = Fp128Shard::normalize(fp);
        let is_new = self.visited.probe_or_insert(norm, self.l1);
        if is_new {
            self.last_probe_fp = norm;
        }
        is_new
    }

    #[inline]
    fn current_trace_parent(&self) -> TraceParent {
        debug_assert_ne!(
            self.last_probe_fp, 0,
            "current_trace_parent requires a prior normalized fingerprint probe"
        );
        TraceParent {
            parent_idx: self.parent_idx,
            fp_lo32: fp_lo32(self.last_probe_fp),
        }
    }

    fn trigger_replay(&mut self) -> ControlFlow<()> {
        self.stop = SinkStop::NeedsReplay;
        self.ctrl.abort.store(true, Ordering::Relaxed);
        ControlFlow::Break(())
    }

    fn trigger_violation(&mut self, violation: Fp128Violation<P::State>) -> ControlFlow<()> {
        self.violation = Some(violation);
        self.stop = SinkStop::Violation;
        self.ctrl.abort.store(true, Ordering::Relaxed);
        ControlFlow::Break(())
    }

    #[inline]
    fn record_distinct(&mut self) -> ControlFlow<()> {
        if let Some(max) = self.ctrl.max_states {
            let new_distinct = self.ctrl.distinct.fetch_add(1, Ordering::Relaxed) + 1;
            if new_distinct >= max {
                self.stop = SinkStop::HitLimit;
                self.ctrl.abort.store(true, Ordering::Relaxed);
                return ControlFlow::Break(());
            }
        } else {
            self.distinct_added += 1;
        }
        ControlFlow::Continue(())
    }

    fn admit_new_state(&mut self, target: P::State) -> ControlFlow<()> {
        let mut emit = |eff| self.effects.push(eff);
        let inv_res = match self.parent {
            Some(parent) => self
                .provider
                .invariant_from_parent(parent, &target, &mut emit),
            None => self.provider.invariant(&target, &mut emit),
        };
        match inv_res {
            Ok(None) => {}
            Ok(Some(_)) => {
                return self.trigger_violation(Fp128Violation::Invariant {
                    parent_idx: self.parent_idx,
                    target,
                    admitted_target: true,
                });
            }
            Err(_) => return self.trigger_replay(),
        }
        let parent_id = self.packed_parent.as_ref().map(|p| p.parent_id);
        self.next_states.push((parent_id, target));
        if self.record_trace {
            let entry = self.current_trace_parent();
            self.state_parents.push(entry);
        }
        self.record_distinct()
    }

    fn check_excluded_candidate(
        &mut self,
        parent: &P::State,
        edge: Transition<P::State, P::Action>,
    ) -> ControlFlow<()> {
        let mut emit = |eff| self.effects.push(eff);
        match self
            .provider
            .invariant_from_parent(parent, &edge.target, &mut emit)
        {
            Ok(None) => {}
            Ok(Some(_)) => {
                return self.trigger_violation(Fp128Violation::Invariant {
                    parent_idx: self.parent_idx,
                    target: edge.target,
                    admitted_target: false,
                });
            }
            Err(_) => return self.trigger_replay(),
        }
        match self.provider.action_property(parent, &edge, &mut emit) {
            Ok(None) => ControlFlow::Continue(()),
            Ok(Some(_)) => self.trigger_violation(Fp128Violation::ActionProperty {
                parent_idx: self.parent_idx,
                target: edge.target,
            }),
            Err(_) => self.trigger_replay(),
        }
    }

    fn handle_candidate(&mut self, edge: Transition<P::State, P::Action>) -> ControlFlow<()> {
        let Some(parent) = self.parent else {
            return self.trigger_replay();
        };
        self.generated += 1;
        let mut emit = |eff| self.effects.push(eff);
        if self
            .provider
            .validate_state(&edge.target, &mut emit)
            .is_err()
        {
            return self.trigger_replay();
        }
        let admitted = match self.provider.state_constraint(&edge.target, &mut emit) {
            Ok(true) => match self.provider.action_constraint(parent, &edge, &mut emit) {
                Ok(admitted) => admitted,
                Err(_) => return self.trigger_replay(),
            },
            Ok(false) => false,
            Err(_) => return self.trigger_replay(),
        };
        if !admitted {
            return self.check_excluded_candidate(parent, edge);
        }
        match self.provider.action_property(parent, &edge, &mut emit) {
            Ok(None) => {}
            Ok(Some(_)) => {
                return self.trigger_violation(Fp128Violation::ActionProperty {
                    parent_idx: self.parent_idx,
                    target: edge.target,
                });
            }
            Err(_) => return self.trigger_replay(),
        }
        let Ok(fp) = state_fp128(self.provider, &edge.target, &mut emit) else {
            return self.trigger_replay();
        };
        if !self.insert_fp(fp) {
            return ControlFlow::Continue(());
        }
        self.admit_new_state(edge.target)
    }

    fn handle_unseen_direct(&mut self, edge: Transition<P::State, P::Action>) -> ControlFlow<()> {
        let Some(parent) = self.parent else {
            return self.trigger_replay();
        };
        self.generated += 1;
        let already_inserted = std::mem::take(&mut self.last_probe_inserted);
        let mut emit = |eff| self.effects.push(eff);
        match self.provider.action_property(parent, &edge, &mut emit) {
            Ok(None) => {}
            Ok(Some(_)) => {
                return self.trigger_violation(Fp128Violation::ActionProperty {
                    parent_idx: self.parent_idx,
                    target: edge.target,
                });
            }
            Err(_) => return self.trigger_replay(),
        }
        if !already_inserted {
            let Ok(fp) = state_fp128(self.provider, &edge.target, &mut emit) else {
                return self.trigger_replay();
            };
            if !self.insert_fp(fp) {
                return ControlFlow::Continue(());
            }
        }
        self.admit_new_state(edge.target)
    }
}

impl<P: TransitionProvider, V: Fp128Store> FastNextSink<P::State, P::Action, P::Effect>
    for Fp128Sink<'_, P, V>
{
    fn needs_prior_action(&self) -> bool {
        false
    }

    fn is_fingerprint_mode(&self) -> bool {
        true
    }

    #[inline]
    fn parent_slot_hashes(&self) -> Option<(u64, &[u64])> {
        let (lo, slot_lo, _, _) = self.packed_parent.as_ref()?.parent_hashes128?;
        Some((lo, slot_lo))
    }

    #[inline]
    fn parent_slot_hashes128(&self) -> Option<crate::ParentSlotHashes128<'_>> {
        self.packed_parent.as_ref()?.parent_hashes128
    }

    #[inline]
    fn packed_parent_hashes128(&self) -> Option<crate::PackedParentHashes128<'_>> {
        let packed = self.packed_parent.as_ref()?;
        let hashes = packed.parent_hashes128?;
        Some((packed.packer.as_any()?, packed.parent_id, hashes))
    }

    #[inline]
    fn with_split_packed_parent128(
        &mut self,
        f: &mut crate::SplitPackedParent128Fn<'_, P::State, P::Action, P::Effect>,
    ) -> bool {
        let (packer_any, parent_id, hashes128) = {
            let Some(packed) = self.packed_parent.as_ref() else {
                return false;
            };
            let (Some(packer_any), Some(hashes128)) =
                (packed.packer.as_any(), packed.parent_hashes128)
            else {
                return false;
            };
            (packer_any, packed.parent_id, hashes128)
        };
        f(packer_any, parent_id, hashes128, self);
        true
    }

    #[inline]
    fn copy_parent_row_u8(&self, out: &mut [u8]) -> Option<(u64, usize)> {
        let packed = self.packed_parent.as_ref()?;
        packed.packer.copy_row_u8(packed.parent_id, out)
    }

    #[inline]
    fn copy_parent_row_u16(&self, out: &mut [u16]) -> Option<(u64, usize)> {
        let packed = self.packed_parent.as_ref()?;
        packed.packer.copy_row_u16(packed.parent_id, out)
    }

    fn probe_prior(&mut self, _hash: u64, _state: &P::State) -> Option<StateId> {
        None
    }

    fn probe_fp128(&mut self, fp: u128) -> Option<bool> {
        let is_new = self.insert_fp(fp);
        self.last_probe_inserted = is_new;
        Some(!is_new)
    }

    fn probe_fp128_or_count(&mut self, fp: u128) -> Option<bool> {
        let is_new = self.insert_fp(fp);
        if !is_new {
            self.generated += 1;
            return Some(true);
        }
        self.last_probe_inserted = true;
        Some(false)
    }

    fn admit_fp128_state(&mut self, target: P::State, inv_proved: bool) -> ControlFlow<()> {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        self.generated += 1;
        self.last_probe_inserted = false;
        if inv_proved {
            let parent_id = self.packed_parent.as_ref().map(|p| p.parent_id);
            self.next_states.push((parent_id, target));
            if self.record_trace {
                let entry = self.current_trace_parent();
                self.state_parents.push(entry);
            }
            return self.record_distinct();
        }
        self.admit_new_state(target)
    }

    fn probe_fp128_packed_u8(
        &mut self,
        fp: u128,
        dirty_mask: u64,
        row_u8: &[u8],
    ) -> crate::PackedDeltaOutcome {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return crate::PackedDeltaOutcome::Stop;
        }
        if dirty_mask == 0 || !self.insert_fp(fp) {
            self.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let proved = self
            .packed_parent
            .as_ref()
            .and_then(|p| p.packer.as_any())
            .is_some_and(|packer_any| {
                self.provider
                    .prove_packed_u8_invariant(packer_any, row_u8, dirty_mask)
            });
        if !proved {
            self.last_probe_inserted = true;
            return crate::PackedDeltaOutcome::NotHandled;
        }
        self.generated += 1;
        self.next_packed_rows.extend_from_slice(row_u8);
        if self.record_trace {
            let entry = self.current_trace_parent();
            self.packed_parents.push(entry);
        }
        if self.record_distinct().is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        }
    }

    fn probe_fp128_packed_u16(
        &mut self,
        fp: u128,
        dirty_mask: u64,
        row_u16: &[u16],
    ) -> crate::PackedDeltaOutcome {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return crate::PackedDeltaOutcome::Stop;
        }
        if dirty_mask == 0 || !self.insert_fp(fp) {
            self.generated += 1;
            return crate::PackedDeltaOutcome::KnownPrior;
        }
        let proved = self
            .packed_parent
            .as_ref()
            .and_then(|p| p.packer.as_any())
            .is_some_and(|packer_any| {
                self.provider
                    .prove_packed_u16_invariant(packer_any, row_u16, dirty_mask)
            });
        if !proved {
            self.last_probe_inserted = true;
            return crate::PackedDeltaOutcome::NotHandled;
        }
        self.generated += 1;
        self.next_packed_rows_u16.extend_from_slice(row_u16);
        if self.record_trace {
            let entry = self.current_trace_parent();
            self.packed_u16_parents.push(entry);
        }
        if self.record_distinct().is_break() {
            crate::PackedDeltaOutcome::Stop
        } else {
            crate::PackedDeltaOutcome::HandledOther
        }
    }

    fn admit_fp128_packed_u8(&mut self, row_u8: &[u8]) -> ControlFlow<()> {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        self.generated += 1;
        self.last_probe_inserted = false;
        self.next_packed_rows.extend_from_slice(row_u8);
        if self.record_trace {
            let entry = self.current_trace_parent();
            self.packed_parents.push(entry);
        }
        self.record_distinct()
    }

    fn admit_fp128_packed_u16(&mut self, row_u16: &[u16]) -> ControlFlow<()> {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        self.generated += 1;
        self.last_probe_inserted = false;
        self.next_packed_rows_u16.extend_from_slice(row_u16);
        if self.record_trace {
            let entry = self.current_trace_parent();
            self.packed_u16_parents.push(entry);
        }
        self.record_distinct()
    }

    fn admit_fp128_hybrid(&mut self, push: &mut crate::HybridChunkPush<'_>) -> ControlFlow<()> {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        let Some(packed) = &self.packed_parent else {
            return ControlFlow::Break(());
        };
        let Some(packer_any) = packed.packer.as_any() else {
            return ControlFlow::Break(());
        };
        self.generated += 1;
        self.last_probe_inserted = false;
        let is_sparse = push(packer_any, packed.parent_id, self.next_hybrid);
        if self.record_trace {
            let entry = self.current_trace_parent();
            if is_sparse {
                self.hybrid_sparse_parents.push(entry);
            } else {
                self.hybrid_row_parents.push(entry);
            }
        }
        self.record_distinct()
    }

    fn emit(&mut self, event: FastNextEvent<P::State, P::Action, P::Effect>) -> ControlFlow<()> {
        if self.ctrl.abort.load(Ordering::Relaxed) {
            return ControlFlow::Break(());
        }
        match event {
            FastNextEvent::KnownPriorCount
            | FastNextEvent::KnownPrior { .. }
            | FastNextEvent::ConstraintRejected => {
                self.generated += 1;
                ControlFlow::Continue(())
            }
            FastNextEvent::KnownPriorCountBatch(count) => {
                self.generated += count;
                ControlFlow::Continue(())
            }
            FastNextEvent::UnseenDirect { edge, .. } => self.handle_unseen_direct(edge),
            FastNextEvent::Candidate(edge) => self.handle_candidate(edge),
            FastNextEvent::Effect(eff) => {
                self.effects.push(eff);
                ControlFlow::Continue(())
            }
        }
    }
}

pub(super) fn new_chunk_output<S, F>() -> ChunkOutput<S, F> {
    ChunkOutput {
        generated: 0,
        distinct_added: 0,
        next_states: Vec::new(),
        next_packed_rows: Vec::new(),
        next_packed_rows_u16: Vec::new(),
        next_hybrid: None,
        packed_parents: Vec::new(),
        packed_u16_parents: Vec::new(),
        hybrid_row_parents: Vec::new(),
        hybrid_sparse_parents: Vec::new(),
        state_parents: Vec::new(),
        claimed_atomic_slots: ClaimJournal::default(),
        effects: Vec::new(),
        violation: None,
        needs_replay: false,
        hit_limit: false,
    }
}
