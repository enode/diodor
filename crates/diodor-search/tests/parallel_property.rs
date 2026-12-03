//! Property-based equivalence tests comparing serial `search`,
//! `search_parallel_checked`, and `search_parallel_packed` across random
//! directed graphs and worker counts.

#![cfg(test)]

use std::collections::hash_map::DefaultHasher;
use std::convert::Infallible;
use std::hash::{Hash as _, Hasher as _};
use std::num::NonZeroUsize;
use std::sync::Arc;

use diodor_search::{
    FastNextEvent, FastNextSink, Generation, InitCallback, NextCallback, Node, Observer, Options,
    Outcome, ProviderError, StateId, StatePacker, TraceStep, Transition, TransitionProvider,
    Witness, Workers, search, search_parallel_checked, search_parallel_packed,
};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let Ok(upper_u64) = u64::try_from(upper) else {
            return 0;
        };
        usize::try_from(self.next_u64() % upper_u64).unwrap_or(0)
    }
}

struct RandomGraph {
    inits: Vec<usize>,
    adj: Vec<Vec<usize>>,
    bad: Vec<bool>,
    pure_invariants: bool,
    force_collision: bool,
}

impl RandomGraph {
    fn generate(rng: &mut SplitMix64) -> Self {
        let n = 1 + rng.gen_range(48);
        let init_count = 1 + rng.gen_range(4.min(n));
        let mut inits = Vec::with_capacity(init_count);
        for _ in 0..init_count {
            inits.push(rng.gen_range(n));
        }
        let mut adj = Vec::with_capacity(n);
        for _ in 0..n {
            // ~15% dead-end vertices to exercise deadlock detection.
            let deg = if rng.gen_range(100) < 15 {
                0
            } else {
                1 + rng.gen_range(6)
            };
            let mut edges = Vec::with_capacity(deg);
            for _ in 0..deg {
                edges.push(rng.gen_range(n));
            }
            adj.push(edges);
        }
        // ~8% bad vertices (~30% of graphs have no bad vertices at all).
        let allow_bad = rng.gen_range(100) < 70;
        let bad = (0..n)
            .map(|_| allow_bad && rng.gen_range(100) < 8)
            .collect();
        let pure_invariants = rng.gen_range(2) == 0;
        // ~20% of graphs force 100% hash collisions to stress dedup/SwarTable probing.
        let force_collision = rng.gen_range(5) == 0;
        Self {
            inits,
            adj,
            bad,
            pure_invariants,
            force_collision,
        }
    }
}

impl TransitionProvider for RandomGraph {
    type State = usize;
    type Key = usize;
    type Action = (usize, usize);
    type Effect = ();
    type Error = Infallible;
    type Property = &'static str;

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Infallible>> {
        for &state in &self.inits {
            if emit(Generation::Candidate(state)).is_break() {
                break;
            }
        }
        Ok(())
    }

    fn next(
        &self,
        from: &usize,
        emit: &mut NextCallback<'_, Self>,
    ) -> Result<(), ProviderError<Infallible>> {
        for &to in &self.adj[*from] {
            if emit(Generation::Candidate(Transition {
                target: to,
                action: (*from, to),
            }))
            .is_break()
            {
                break;
            }
        }
        Ok(())
    }

    fn visited_key(
        &self,
        state: &usize,
        _: &mut dyn FnMut(()),
    ) -> Result<usize, ProviderError<Infallible>> {
        Ok(*state)
    }

    fn direct_state_hash(&self, state: &usize) -> Option<u64> {
        if self.force_collision {
            return Some(0x42);
        }
        let mut hasher = DefaultHasher::new();
        state.hash(&mut hasher);
        Some(hasher.finish())
    }

    fn direct_states_equal(&self, left: &usize, right: &usize) -> bool {
        left == right
    }

    fn has_pure_invariants(&self) -> bool {
        self.pure_invariants
    }

    fn invariant(
        &self,
        state: &usize,
        _: &mut dyn FnMut(()),
    ) -> Result<Option<&'static str>, ProviderError<Infallible>> {
        Ok(self.bad[*state].then_some("SafeVertex"))
    }
}

#[derive(Default)]
struct NoopObserver;

impl Observer<RandomGraph> for NoopObserver {}

#[derive(Default)]
struct SimplePacker {
    nodes: Vec<Node<usize, (usize, usize)>>,
}

impl StatePacker<usize, (usize, usize)> for SimplePacker {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn append_nodes(&mut self, nodes: Vec<Node<usize, (usize, usize)>>) {
        self.nodes.extend(nodes);
    }

    fn decode(&self, id: StateId) -> usize {
        *self.nodes[id.index()].state
    }

    fn depth(&self, id: StateId) -> usize {
        self.nodes[id.index()].depth
    }

    fn equals_packed(&self, id: StateId, state: &usize) -> bool {
        *self.nodes[id.index()].state == *state
    }

    fn trace(&self, id: StateId) -> Witness<usize, (usize, usize)> {
        let mut chain = Vec::new();
        let mut cursor = id;
        while let Some(pred) = &self.nodes[cursor.index()].predecessor {
            chain.push((
                Arc::clone(&pred.action),
                Arc::clone(&self.nodes[cursor.index()].state),
                cursor,
            ));
            cursor = pred.from;
        }
        chain.reverse();
        Witness {
            initial: Arc::clone(&self.nodes[cursor.index()].state),
            steps: chain
                .into_iter()
                .map(|(action, target, target_id)| TraceStep {
                    action,
                    target,
                    target_id: Some(target_id),
                })
                .collect(),
        }
    }
}

fn pbt_cases() -> usize {
    std::env::var("PBT_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200)
}

#[test]
fn parallel_checked_and_packed_match_serial_bfs_on_random_graphs() {
    let cases = pbt_cases();
    let mut rng = SplitMix64::new(0x51a7_2026_cafe_babe);
    let worker_counts = [
        NonZeroUsize::new(2).expect("nonzero"),
        NonZeroUsize::new(4).expect("nonzero"),
        NonZeroUsize::new(8).expect("nonzero"),
    ];

    for case in 0..cases {
        let graph = RandomGraph::generate(&mut rng);
        let check_deadlock = rng.gen_range(2) == 0;
        let serial_opts = Options {
            workers: Workers::Serial,
            check_deadlock: Some(check_deadlock),
            cli_deadlock_disabled: false,
            retain_edges: false,
        };
        let baseline = search(&graph, serial_opts, &mut NoopObserver);

        for &w in &worker_counts {
            for retain_edges in [false, true] {
                let checked_opts = Options {
                    workers: Workers::Count(w),
                    check_deadlock: Some(check_deadlock),
                    cli_deadlock_disabled: false,
                    retain_edges,
                };
                let checked = search_parallel_checked(
                    &graph,
                    checked_opts,
                    &mut NoopObserver,
                    Arc::new,
                    |a, b| a == b,
                );
                assert_eq!(
                    checked.outcome, baseline.outcome,
                    "case {case} checked(w={w}, retain_edges={retain_edges}) outcome mismatch"
                );
                assert_eq!(
                    checked.counters, baseline.counters,
                    "case {case} checked(w={w}, retain_edges={retain_edges}) counters mismatch"
                );
                assert_eq!(
                    checked.depth, baseline.depth,
                    "case {case} checked(w={w}, retain_edges={retain_edges}) depth mismatch"
                );
                assert_eq!(
                    checked.native_exit_code, baseline.native_exit_code,
                    "case {case} checked(w={w}, retain_edges={retain_edges}) exit mismatch"
                );
            }

            let packed_opts = Options {
                workers: Workers::Count(w),
                check_deadlock: Some(check_deadlock),
                cli_deadlock_disabled: false,
                retain_edges: false,
            };
            let packed = search_parallel_packed(
                &graph,
                packed_opts,
                &mut NoopObserver,
                Arc::new,
                |a, b| a == b,
                Box::new(SimplePacker::default()),
            );
            assert_eq!(
                packed.outcome, baseline.outcome,
                "case {case} packed(w={w}) outcome mismatch"
            );
            assert_eq!(
                packed.counters, baseline.counters,
                "case {case} packed(w={w}) counters mismatch"
            );
            assert_eq!(
                packed.depth, baseline.depth,
                "case {case} packed(w={w}) depth mismatch"
            );
            assert_eq!(
                packed.native_exit_code, baseline.native_exit_code,
                "case {case} packed(w={w}) exit mismatch"
            );
            if matches!(baseline.outcome, Outcome::Success) {
                assert_eq!(
                    packed.graph.states.len(),
                    0,
                    "packed search should not duplicate concrete graph states on success"
                );
            }
        }
    }
}

struct PanickingProvider {
    parents: usize,
    panic_on: usize,
}

impl PanickingProvider {
    fn check_injected_panic(&self, from: usize) {
        assert!(from != self.panic_on, "injected worker panic");
    }
}

impl TransitionProvider for PanickingProvider {
    type State = usize;
    type Key = usize;
    type Action = usize;
    type Effect = ();
    type Error = Infallible;
    type Property = &'static str;

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Infallible>> {
        for s in 0..self.parents {
            if emit(Generation::Candidate(s)).is_break() {
                break;
            }
        }
        Ok(())
    }

    fn next(
        &self,
        from: &usize,
        emit: &mut NextCallback<'_, Self>,
    ) -> Result<(), ProviderError<Infallible>> {
        self.check_injected_panic(*from);
        let _flow = emit(Generation::Candidate(Transition {
            target: *from,
            action: *from,
        }));
        Ok(())
    }

    fn visited_key(
        &self,
        state: &usize,
        _: &mut dyn FnMut(()),
    ) -> Result<usize, ProviderError<Infallible>> {
        Ok(*state)
    }

    fn direct_state_hash(&self, state: &usize) -> Option<u64> {
        Some(u64::try_from(*state).unwrap_or(0))
    }

    fn direct_states_equal(&self, left: &usize, right: &usize) -> bool {
        left == right
    }
}

#[derive(Default)]
struct PanicNoopObserver;

impl Observer<PanickingProvider> for PanicNoopObserver {}

#[test]
#[should_panic(expected = "injected worker panic")]
fn worker_panic_before_first_publish_does_not_hang_coordinator() {
    // Regression test:
    // With >128 parents and 2 workers (ring slot reuse), a worker panicking
    // before publishing must close the ring and propagate the panic cleanly
    // instead of hanging the coordinator on the next turn.
    let provider = PanickingProvider {
        parents: 140,
        panic_on: 1,
    };
    let opts = Options {
        workers: Workers::Count(NonZeroUsize::new(2).expect("nonzero")),
        check_deadlock: Some(false),
        cli_deadlock_disabled: true,
        retain_edges: false,
    };
    let _report =
        search_parallel_checked(&provider, opts, &mut PanicNoopObserver, Arc::new, |a, b| {
            a == b
        });
}

struct DeltaCollisionProvider;

impl TransitionProvider for DeltaCollisionProvider {
    type State = (u8, u8);
    type Key = (u8, u8);
    type Action = u8;
    type Effect = ();
    type Error = Infallible;
    type Property = &'static str;

    fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Infallible>> {
        if emit(Generation::Candidate((0, 0))).is_continue() {
            let _flow = emit(Generation::Candidate((0, 1)));
        }
        Ok(())
    }

    fn next(
        &self,
        from: &(u8, u8),
        emit: &mut NextCallback<'_, Self>,
    ) -> Result<(), ProviderError<Infallible>> {
        let _flow = emit(Generation::Candidate(Transition {
            target: (1, from.1),
            action: 1,
        }));
        Ok(())
    }

    fn next_fast(
        &self,
        from: &(u8, u8),
        sink: &mut dyn FastNextSink<Self::State, Self::Action, Self::Effect>,
    ) -> Result<(), ProviderError<Infallible>> {
        let target = (1, from.1);
        let mut slot0 = 1_u8;
        if sink
            .probe_prior_packed(0x42, 1_u64, &mut |scratch| {
                std::mem::swap(&mut scratch.0, &mut slot0);
                true
            })
            .is_some_and(|hit| hit.is_none())
        {
            let _flow = sink.emit(FastNextEvent::Candidate(Transition { target, action: 1 }));
        }
        Ok(())
    }

    fn visited_key(
        &self,
        state: &(u8, u8),
        _: &mut dyn FnMut(()),
    ) -> Result<(u8, u8), ProviderError<Infallible>> {
        Ok(*state)
    }

    fn direct_state_hash(&self, _: &(u8, u8)) -> Option<u64> {
        Some(0x42)
    }

    fn direct_states_equal(&self, left: &(u8, u8), right: &(u8, u8)) -> bool {
        left == right
    }
}

#[derive(Default)]
struct DeltaCollisionObs;

impl Observer<DeltaCollisionProvider> for DeltaCollisionObs {
    fn observes_raw_successors(&self) -> bool {
        false
    }
}

#[derive(Default)]
struct DefaultDeltaPacker {
    nodes: Vec<Node<(u8, u8), u8>>,
}

impl StatePacker<(u8, u8), u8> for DefaultDeltaPacker {
    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn append_nodes(&mut self, nodes: Vec<Node<(u8, u8), u8>>) {
        self.nodes.extend(nodes);
    }

    fn decode(&self, id: StateId) -> (u8, u8) {
        *self.nodes[id.index()].state
    }

    fn depth(&self, id: StateId) -> usize {
        self.nodes[id.index()].depth
    }

    fn equals_packed(&self, id: StateId, state: &(u8, u8)) -> bool {
        *self.nodes[id.index()].state == *state
    }

    fn trace(&self, id: StateId) -> Witness<(u8, u8), u8> {
        Witness {
            initial: Arc::clone(&self.nodes[id.index()].state),
            steps: Vec::new(),
        }
    }
}

#[test]
fn default_state_packer_delta_probe_does_not_drop_states_on_hash_collision() {
    // Regression test:
    // Parents (0,0) and (0,1) only update slot 0 (x' = 1) with identical hash 0x42.
    // A StatePacker using default equals_packed_delta (supports_packed_delta == false)
    // must materialize the current parent before checking equality so (1,1) is not
    // suppressed as matching stale scratch (1,0).
    let opts = Options {
        workers: Workers::Count(NonZeroUsize::new(2).expect("nonzero")),
        check_deadlock: Some(false),
        cli_deadlock_disabled: true,
        retain_edges: false,
    };
    let report = search_parallel_packed(
        &DeltaCollisionProvider,
        opts,
        &mut DeltaCollisionObs,
        Arc::new,
        |a, b| a == b,
        Box::new(DefaultDeltaPacker::default()),
    );
    assert_eq!(report.outcome, Outcome::Success);
    let counters = report.counters.expect("counters");
    assert_eq!(
        counters.distinct, 4,
        "expected (0,0), (0,1), (1,0), (1,1) to all be discovered: {counters:?}"
    );
}
