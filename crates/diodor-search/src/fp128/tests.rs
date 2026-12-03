use std::num::NonZeroUsize;

use super::atomic::{ClaimJournal, LayeredFp128Table};
use super::table::{FP_SHARDS, Fp128Shard, WorkerFp128Cache};
use super::{FingerprintOutcome, search_fingerprint, search_fingerprint_packed};
use crate::{
    FastNextEvent, FastNextSink, Generation, InitCallback, NextCallback, Node, Options, Outcome,
    ProviderError, StateId, StatePacker, Transition, TransitionProvider, Witness, Workers,
};

struct RingProvider {
    modulus: u64,
}

impl TransitionProvider for RingProvider {
    type State = u64;
    type Key = u64;
    type Action = u8;
    type Effect = ();
    type Error = ();
    type Property = ();

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Self::Error>> {
        if emit(Generation::Candidate(0)).is_break() {
            return Ok(());
        }
        Ok(())
    }

    fn next(
        &self,
        state: &Self::State,
        emit: &mut NextCallback<'_, Self>,
    ) -> Result<(), ProviderError<Self::Error>> {
        for step in [0_u64, 1, 2, 7] {
            let target = (state + step) % self.modulus;
            if emit(Generation::Candidate(Transition { target, action: 0 })).is_break() {
                break;
            }
        }
        Ok(())
    }

    fn visited_key(
        &self,
        state: &Self::State,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<Self::Key, ProviderError<Self::Error>> {
        Ok(*state)
    }

    fn direct_fingerprint128(&self, state: &Self::State) -> Option<u128> {
        // Exercise zero fingerprint normalization on state 0 as well as general u128s.
        if *state == 0 {
            Some(0)
        } else {
            Some((u128::from(*state) << 64) ^ u128::from(state.wrapping_mul(0x9e37_79b9)))
        }
    }
}

#[test]
fn layered_fp128_table_probes_prior_lock_free_and_merges_disjoint_layers() {
    let mut table = LayeredFp128Table::new();
    let layer0: Vec<u128> = (0_u128..1000)
        .map(|i| Fp128Shard::normalize((i << 64) ^ (i.wrapping_mul(0x9e37_79b9) + 7)))
        .collect();
    for &fp in &layer0 {
        assert!(table.insert_prior_unlocked(fp));
        assert!(!table.insert_prior_unlocked(fp));
    }
    // Prior hits must return false without touching current shards.
    for &fp in &layer0 {
        assert!(!table.probe_or_insert_parallel(fp));
    }
    assert!(
        table
            .current
            .iter_mut()
            .all(|s| s.0.get_mut().expect("unpoisoned").len == 0)
    );
    // Layer 1 inserts go to current shards and deduplicate within layer 1.
    let layer1: Vec<u128> = (1000_u128..4000)
        .map(|i| Fp128Shard::normalize((i << 64) ^ (i.wrapping_mul(0x9e37_79b9) + 7)))
        .collect();
    for &fp in &layer1 {
        assert!(table.probe_or_insert_parallel(fp));
        assert!(!table.probe_or_insert_parallel(fp));
    }
    table.commit_current_layer(None, layer1.len());
    // After commit, all layer 0 and layer 1 fingerprints live in prior, and current is empty.
    for &fp in layer0.iter().chain(layer1.iter()) {
        assert!(!table.probe_or_insert_parallel(fp));
    }
    assert!(
        table
            .current
            .iter_mut()
            .all(|s| s.0.get_mut().expect("unpoisoned").len == 0)
    );
    assert!(
        table
            .atomic_slots
            .iter_mut()
            .all(|s| *s.lo.get_mut() == 0 && *s.hi.get_mut() == 0)
    );
}

#[test]
fn layered_fp128_table_atomic_insert_handles_concurrency_overflow_and_resize() {
    let mut table = LayeredFp128Table::new();
    // Unnormalized edge cases (lo == 0 or hi == 0) safely fall back to overflow.
    assert!(table.probe_or_insert_parallel(1));
    assert!(!table.probe_or_insert_parallel(1));
    assert!(table.probe_or_insert_parallel(1_u128 << 64));
    assert!(!table.probe_or_insert_parallel(1_u128 << 64));
    table.commit_current_layer(None, 2);

    // Concurrent duplicates + overflow within a single shard across 4 threads.
    let fps: Vec<u128> = (0_u128..2000)
        .map(|i| {
            // Force all entries into shard 0 so atomic slots overflow into the mutex shard.
            let lo = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
            let hi = (i + 1) << 8;
            Fp128Shard::normalize((hi << 64) | lo)
        })
        .collect();
    let inserted = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            let t = &table;
            let fps_ref = &fps;
            let count = &inserted;
            s.spawn(move || {
                for &fp in fps_ref {
                    if t.probe_or_insert_parallel(fp) {
                        count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(
        inserted.load(std::sync::atomic::Ordering::Relaxed),
        fps.len()
    );
    table.commit_current_layer(None, 20_000);
    assert!(table.atomic_shard_cap >= 256);
    for &fp in &fps {
        assert!(!table.probe_or_insert_parallel(fp));
    }
}

#[test]
fn worker_l1_cache_isolates_search_ids_and_evicts_two_way() {
    let mut cache = WorkerFp128Cache::new();
    cache.prepare(1);
    let fp0 = Fp128Shard::normalize(0);
    let fp1 = Fp128Shard::normalize(0x1234_5678);
    assert!(!cache.contains(fp0), "empty cache must miss");
    cache.record(fp0);
    cache.record(fp1);
    assert!(cache.contains(fp0), "recorded fp0 must hit");
    assert!(cache.contains(fp1), "recorded fp1 must hit");

    cache.prepare(2);
    assert!(!cache.contains(fp0), "new search_id must reset L1");
    assert!(!cache.contains(fp1), "new search_id must reset L1");
}

#[test]
fn search_fingerprint_1w_unlocked_and_4w_l1_produce_exact_counts_across_runs() {
    let provider = RingProvider { modulus: 500 };
    for workers in [
        Workers::Serial,
        Workers::Count(NonZeroUsize::new(4).unwrap()),
        Workers::Serial,
    ] {
        let options = Options {
            workers,
            check_deadlock: Some(true),
            cli_deadlock_disabled: false,
            retain_edges: false,
        };
        let outcome = search_fingerprint(&provider, options, &mut ());
        let FingerprintOutcome::Complete(report) = outcome else {
            panic!("expected complete fingerprint search");
        };
        assert_eq!(report.outcome, Outcome::Success);
        let counters = report.counters.expect("counters present");
        assert_eq!(counters.distinct, 500);
        assert_eq!(counters.generated, 1 + 500 * 4);
    }
}

struct RingPacker {
    frontier: Vec<u64>,
}

impl StatePacker<u64, u8> for RingPacker {
    fn len(&self) -> usize {
        self.frontier.len()
    }

    fn append_nodes(&mut self, _nodes: Vec<Node<u64, u8>>) {}

    fn decode(&self, id: StateId) -> u64 {
        self.frontier[id.index()]
    }

    fn copy_row_u8(&self, id: StateId, out: &mut [u8]) -> Option<(u64, usize)> {
        let val = u8::try_from(self.frontier[id.index()]).ok()?;
        *out.first_mut()? = val;
        Some((7, 1))
    }

    fn replace_frontier(
        &mut self,
        states: Vec<(Option<StateId>, u64)>,
    ) -> Result<usize, Vec<(Option<StateId>, u64)>> {
        self.frontier = states.into_iter().map(|(_, s)| s).collect();
        Ok(self.frontier.len())
    }

    fn depth(&self, _id: StateId) -> usize {
        0
    }

    fn equals_packed(&self, id: StateId, state: &u64) -> bool {
        self.frontier[id.index()] == *state
    }

    fn trace(&self, id: StateId) -> Witness<u64, u8> {
        Witness {
            initial: std::sync::Arc::new(self.frontier[id.index()]),
            steps: Vec::new(),
        }
    }
}

#[test]
fn search_fingerprint_packed_matches_dense_1w_and_4w() {
    let provider = RingProvider { modulus: 200 };
    for workers in [
        Workers::Serial,
        Workers::Count(NonZeroUsize::new(4).unwrap()),
    ] {
        let options = Options {
            workers,
            check_deadlock: Some(true),
            cli_deadlock_disabled: false,
            retain_edges: false,
        };
        let outcome = search_fingerprint_packed(
            &provider,
            options,
            &mut (),
            Box::new(RingPacker {
                frontier: Vec::new(),
            }),
        );
        let FingerprintOutcome::Complete(report) = outcome else {
            panic!("expected complete packed fingerprint search");
        };
        assert!(matches!(report.outcome, Outcome::Success));
        let counters = report.counters.expect("counters present");
        assert_eq!(counters.distinct, 200);
        assert_eq!(counters.generated, 1 + 200 * 4);
        assert_eq!(counters.queued, 0);
    }
}

struct BoundedConstraintProvider {
    limit: u64,
    emit_fast_rejected: bool,
    true_deadlock: bool,
    fail_invariant_at: Option<u64>,
    fail_action_prop_at: Option<u64>,
    reject_via_action_constraint: bool,
}

impl TransitionProvider for BoundedConstraintProvider {
    type State = u64;
    type Key = u64;
    type Action = u8;
    type Effect = ();
    type Error = ();
    type Property = ();

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Self::Error>> {
        if emit(Generation::Candidate(0)).is_break() {
            return Ok(());
        }
        Ok(())
    }

    fn next(
        &self,
        state: &Self::State,
        emit: &mut NextCallback<'_, Self>,
    ) -> Result<(), ProviderError<Self::Error>> {
        if self.true_deadlock && *state == self.limit {
            return Ok(());
        }
        if emit(Generation::Candidate(Transition {
            target: state + 1,
            action: 0,
        }))
        .is_break()
        {
            return Ok(());
        }
        Ok(())
    }

    fn next_fast(
        &self,
        state: &Self::State,
        sink: &mut dyn FastNextSink<Self::State, Self::Action, Self::Effect>,
    ) -> Result<(), ProviderError<Self::Error>> {
        if self.true_deadlock && *state == self.limit {
            return Ok(());
        }
        if self.emit_fast_rejected && *state >= self.limit {
            if sink.emit(FastNextEvent::ConstraintRejected).is_break() {
                return Ok(());
            }
            return Ok(());
        }
        if sink
            .emit(FastNextEvent::Candidate(Transition {
                target: state + 1,
                action: 0,
            }))
            .is_break()
        {
            return Ok(());
        }
        Ok(())
    }

    fn state_constraint(
        &self,
        state: &Self::State,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<bool, ProviderError<Self::Error>> {
        if self.reject_via_action_constraint {
            return Ok(true);
        }
        Ok(*state <= self.limit)
    }

    fn action_constraint(
        &self,
        _from: &Self::State,
        edge: &Transition<Self::State, Self::Action>,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<bool, ProviderError<Self::Error>> {
        if !self.reject_via_action_constraint {
            return Ok(true);
        }
        Ok(edge.target <= self.limit)
    }

    fn invariant(
        &self,
        state: &Self::State,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<Option<Self::Property>, ProviderError<Self::Error>> {
        if self.fail_invariant_at == Some(*state) {
            return Ok(Some(()));
        }
        Ok(None)
    }

    fn action_property(
        &self,
        _from: &Self::State,
        edge: &Transition<Self::State, Self::Action>,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<Option<Self::Property>, ProviderError<Self::Error>> {
        if self.fail_action_prop_at == Some(edge.target) {
            return Ok(Some(()));
        }
        Ok(None)
    }

    fn visited_key(
        &self,
        state: &Self::State,
        _: &mut dyn FnMut(Self::Effect),
    ) -> Result<Self::Key, ProviderError<Self::Error>> {
        Ok(*state)
    }

    fn direct_fingerprint128(&self, state: &Self::State) -> Option<u128> {
        Some(u128::from(*state) + 1)
    }
}

#[test]
fn constraint_rejected_successors_do_not_trigger_false_deadlock_replay() {
    let options = Options {
        workers: Workers::Serial,
        check_deadlock: Some(true),
        cli_deadlock_disabled: false,
        retain_edges: false,
    };
    for emit_fast_rejected in [false, true] {
        let provider = BoundedConstraintProvider {
            limit: 5,
            emit_fast_rejected,
            true_deadlock: false,
            fail_invariant_at: None,
            fail_action_prop_at: None,
            reject_via_action_constraint: false,
        };
        let FingerprintOutcome::Complete(report) = search_fingerprint(&provider, options, &mut ())
        else {
            panic!("constraint-rejected boundary must not trigger NeedsExactReplay");
        };
        assert!(matches!(report.outcome, Outcome::Success));
        let counters = report.counters.expect("counters present");
        assert_eq!(counters.distinct, 6);
        assert_eq!(counters.generated, 7);
    }
    let deadlock_provider = BoundedConstraintProvider {
        limit: 5,
        emit_fast_rejected: false,
        true_deadlock: true,
        fail_invariant_at: None,
        fail_action_prop_at: None,
        reject_via_action_constraint: false,
    };
    let FingerprintOutcome::Complete(deadlock_report) =
        search_fingerprint(&deadlock_provider, options, &mut ())
    else {
        panic!("deadlock must reconstruct violation trace without full replay");
    };
    assert!(matches!(
        deadlock_report.outcome,
        Outcome::Violation {
            kind: crate::Violation::Deadlock,
            witness: Some(ref w),
        } if *w.initial == 0 && w.steps.len() == 5
    ));
}

#[test]
fn constraint_excluded_successor_still_checks_invariant_and_action_property() {
    let options = Options {
        workers: Workers::Serial,
        check_deadlock: Some(true),
        cli_deadlock_disabled: false,
        retain_edges: false,
    };
    for reject_via_action_constraint in [false, true] {
        let inv_provider = BoundedConstraintProvider {
            limit: 5,
            emit_fast_rejected: false,
            true_deadlock: false,
            fail_invariant_at: Some(6),
            fail_action_prop_at: None,
            reject_via_action_constraint,
        };
        let FingerprintOutcome::Complete(inv_report) =
            search_fingerprint(&inv_provider, options, &mut ())
        else {
            panic!("excluded successor violating invariant must produce violation report");
        };
        assert!(matches!(
            inv_report.outcome,
            Outcome::Violation {
                kind: crate::Violation::Invariant(()),
                witness: Some(ref w),
            } if *w.initial == 0 && w.steps.len() == 6
        ));

        let prop_provider = BoundedConstraintProvider {
            limit: 5,
            emit_fast_rejected: false,
            true_deadlock: false,
            fail_invariant_at: None,
            fail_action_prop_at: Some(6),
            reject_via_action_constraint,
        };
        let FingerprintOutcome::Complete(prop_report) =
            search_fingerprint(&prop_provider, options, &mut ())
        else {
            panic!("excluded successor violating action property must produce violation report");
        };
        assert!(matches!(
            prop_report.outcome,
            Outcome::Violation {
                kind: crate::Violation::ActionProperty(()),
                witness: Some(ref w),
            } if *w.initial == 0 && w.steps.len() == 6
        ));
    }
}

#[test]
fn claim_journal_sparse_commit_and_cap_expansion_preserve_exact_set() {
    let mut table = LayeredFp128Table::new();
    // Grow atomic_shard_cap beyond the previous 4096 ceiling (e.g. 500k layer -> 8192/shard).
    table.commit_current_layer_with_journals(None, 500_000, &[], false);
    assert_eq!(table.atomic_shard_cap, 8192);
    assert_eq!(table.atomic_slots.len(), FP_SHARDS * 8192);

    // Sparse layer: insert 64 fingerprints via ClaimJournal and commit via sparse journal path.
    let mut journal = ClaimJournal::default();
    let fps: Vec<u128> = (1_u128..=64)
        .map(|i| {
            let raw = (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 64)
                | i.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            Fp128Shard::normalize(raw)
        })
        .collect();
    for &fp in &fps {
        assert!(table.probe_or_insert_parallel_journaled(fp, Some(&mut journal)));
        assert!(!table.probe_or_insert_parallel_journaled(fp, Some(&mut journal)));
    }
    assert!(!journal.overflowed);
    assert_eq!(journal.slots.len(), fps.len());
    let journals = [journal.slots.as_slice()];
    table.commit_current_layer_with_journals(None, fps.len(), &journals, true);

    // Every committed fingerprint must now be present in `prior` and all atomic slots cleared.
    for &fp in &fps {
        assert!(!table.probe_or_insert_parallel(fp));
    }
    for slot in &mut table.atomic_slots {
        assert_eq!(*slot.lo.get_mut(), 0);
        assert_eq!(*slot.hi.get_mut(), 0);
    }
}

#[test]
fn claim_journal_overflow_falls_back_to_contiguous_scan() {
    let mut table = LayeredFp128Table::new();
    let mut journal = ClaimJournal {
        overflowed: true,
        ..ClaimJournal::default()
    };
    let fp = Fp128Shard::normalize((7_u128 << 64) | 0x1234_5678);
    assert!(table.probe_or_insert_parallel_journaled(fp, Some(&mut journal)));
    assert_eq!(journal.slots, Vec::<u32>::new());
    let journals = [journal.slots.as_slice()];
    table.commit_current_layer_with_journals(None, 1, &journals, false);
    assert!(!table.probe_or_insert_parallel(fp));
    for slot in &mut table.atomic_slots {
        assert_eq!(*slot.lo.get_mut(), 0);
        assert_eq!(*slot.hi.get_mut(), 0);
    }
}
