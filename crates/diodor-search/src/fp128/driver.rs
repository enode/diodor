use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::ThreadPoolBuilder;

use crate::{
    Counters, Generation, Graph, Observer, Options, Outcome, Report, SearchOutcome, StateId,
    StatePacker, TransitionProvider, Violation,
};

use super::atomic::Fp128Visited;
use super::expand::PackedScratch;
use super::frontier::{BfsLayersDone, Frontier, expand_frontier_layer};
use super::sink::{ChunkOutput, SharedControl};
use super::table::{Fp128Shard, NEXT_FP128_SEARCH_ID};
use super::trace::{TraceLog, TraceParent, finish_layer_violation};
use super::{FingerprintOutcome, Fp128Violation, fp_lo32, resolve_worker_count, state_fp128};

struct InitResult<S> {
    states: Vec<S>,
    init_fps: Vec<u32>,
    generated: usize,
    hit_limit: bool,
}

struct InitialCtx<'a, P: TransitionProvider> {
    provider: &'a P,
    visited: &'a mut Fp128Visited,
    distinct: &'a AtomicUsize,
    max_states: Option<usize>,
    states: Vec<P::State>,
    init_fps: Vec<u32>,
    effects: Vec<P::Effect>,
    generated: usize,
    needs_replay: bool,
    hit_limit: bool,
}

impl<P: TransitionProvider> InitialCtx<'_, P> {
    fn handle_event(&mut self, gen_ev: Generation<P::State, P::Effect>) -> ControlFlow<()> {
        match gen_ev {
            Generation::Effect(eff) => {
                self.effects.push(eff);
                ControlFlow::Continue(())
            }
            Generation::Candidate(state) => self.handle_candidate(state),
        }
    }

    fn handle_candidate(&mut self, state: P::State) -> ControlFlow<()> {
        self.generated += 1;
        let mut emit = |eff| self.effects.push(eff);
        if self.provider.validate_state(&state, &mut emit).is_err() {
            self.needs_replay = true;
            return ControlFlow::Break(());
        }
        let Ok(allowed) = self.provider.state_constraint(&state, &mut emit) else {
            self.needs_replay = true;
            return ControlFlow::Break(());
        };
        if !allowed {
            let inv_ok = matches!(self.provider.invariant(&state, &mut emit), Ok(None));
            let prop_ok =
                inv_ok && matches!(self.provider.initial_property(&state, &mut emit), Ok(None));
            if !prop_ok {
                self.needs_replay = true;
                return ControlFlow::Break(());
            }
            return ControlFlow::Continue(());
        }
        let Ok(fp) = state_fp128(self.provider, &state, &mut emit) else {
            self.needs_replay = true;
            return ControlFlow::Break(());
        };
        if !self.visited.insert_unlocked(fp) {
            return ControlFlow::Continue(());
        }
        let inv_ok = matches!(self.provider.invariant(&state, &mut emit), Ok(None));
        let prop_ok =
            inv_ok && matches!(self.provider.initial_property(&state, &mut emit), Ok(None));
        if !prop_ok {
            self.needs_replay = true;
            return ControlFlow::Break(());
        }
        let d = self.distinct.fetch_add(1, Ordering::Relaxed) + 1;
        self.states.push(state);
        self.init_fps.push(fp_lo32(Fp128Shard::normalize(fp)));
        if self.max_states.is_some_and(|max| d >= max) {
            self.hit_limit = true;
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }
}

fn run_initial_phase<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    observer: &mut O,
    visited: &mut Fp128Visited,
    distinct: &AtomicUsize,
    max_states: Option<usize>,
) -> Result<Result<InitResult<P::State>, FingerprintOutcome<P>>, std::io::Error> {
    observer.try_initial_started()?;
    let mut ctx = InitialCtx {
        provider,
        visited,
        distinct,
        max_states,
        states: Vec::new(),
        init_fps: Vec::new(),
        effects: Vec::new(),
        generated: 0,
        needs_replay: false,
        hit_limit: false,
    };
    let res = provider.init(&mut |ev| ctx.handle_event(ev));
    for eff in ctx.effects {
        observer.try_effect(eff)?;
    }
    if res.is_err() || ctx.needs_replay {
        return Ok(Err(FingerprintOutcome::NeedsExactReplay));
    }
    Ok(Ok(InitResult {
        states: ctx.states,
        init_fps: ctx.init_fps,
        generated: ctx.generated,
        hit_limit: ctx.hit_limit,
    }))
}

pub(super) fn finish_report<P: TransitionProvider, O: Observer<P>>(
    observer: &mut O,
    mut outcome: SearchOutcome<P>,
    counters: Counters,
    depth: usize,
) -> FingerprintOutcome<P> {
    if !matches!(outcome, Outcome::ObserverError { .. })
        && let Err(error) = observer.finish()
    {
        outcome = error.into();
    }
    let native_exit_code = match &outcome {
        Outcome::Success => Some(0),
        Outcome::Violation { kind, .. } => match kind {
            Violation::Deadlock => Some(11),
            Violation::Invariant(_) | Violation::InitialInvariant(_) => Some(12),
            Violation::ActionProperty(_) | Violation::ImpliedInitialProperty(_) => Some(13),
            Violation::ConstantInvariant(_) | Violation::ConstantProperty(_) => Some(151),
        },
        _ => None,
    };
    FingerprintOutcome::Complete(Box::new(Report {
        outcome,
        native_exit_code,
        counters: Some(counters),
        depth: Some(depth),
        error_trace: None,
        graph: Graph {
            states: Vec::new(),
            edges: None,
        },
    }))
}

struct CollectedLayer<S> {
    next_packed_u8_chunks: Vec<Vec<u8>>,
    next_packed_u16_chunks: Vec<Vec<u16>>,
    next_hybrid: Vec<Box<dyn std::any::Any + Send>>,
    next_layer: Vec<(Option<StateId>, S)>,
    total_rows: usize,
    layer_parents: Option<Vec<TraceParent>>,
    hit_limit: bool,
}

fn merge_parent_buckets(buckets: [Vec<TraceParent>; 5]) -> Vec<TraceParent> {
    let total: usize = buckets.iter().map(Vec::len).sum();
    let mut combined = Vec::with_capacity(total);
    for bucket in buckets {
        combined.extend(bucket);
    }
    combined
}

fn emit_chunk_effects<P: TransitionProvider, O: Observer<P>>(
    effects: Vec<P::Effect>,
    observer: &mut O,
    ctrl: &SharedControl<'_>,
    (generated, layer_distinct, queued, depth): (usize, usize, usize, usize),
) -> Result<(), FingerprintOutcome<P>> {
    for eff in effects {
        if let Err(err) = observer.try_effect(eff) {
            if layer_distinct > 0 {
                ctrl.distinct.fetch_add(layer_distinct, Ordering::Relaxed);
            }
            let counters = Counters {
                generated,
                distinct: ctrl.distinct.load(Ordering::Relaxed),
                queued,
            };
            return Err(finish_report(observer, err.into(), counters, depth));
        }
    }
    Ok(())
}

struct LayerAccum<S> {
    next_packed_u8_chunks: Vec<Vec<u8>>,
    next_packed_u16_chunks: Vec<Vec<u16>>,
    next_hybrid: Vec<Box<dyn std::any::Any + Send>>,
    next_layer: Vec<(Option<StateId>, S)>,
    parent_buckets: [Vec<TraceParent>; 5],
    record_trace: bool,
}

impl<S> LayerAccum<S> {
    fn new<F>(chunks_out: &[ChunkOutput<S, F>], record_trace: bool) -> Self {
        let total_next: usize = chunks_out.iter().map(|out| out.next_states.len()).sum();
        Self {
            next_packed_u8_chunks: Vec::with_capacity(chunks_out.len()),
            next_packed_u16_chunks: Vec::with_capacity(chunks_out.len()),
            next_hybrid: Vec::with_capacity(chunks_out.len()),
            next_layer: Vec::with_capacity(total_next),
            parent_buckets: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            record_trace,
        }
    }

    fn push_chunk<F>(&mut self, out: ChunkOutput<S, F>) {
        if !out.next_packed_rows.is_empty() {
            self.next_packed_u8_chunks.push(out.next_packed_rows);
        }
        if !out.next_packed_rows_u16.is_empty() {
            self.next_packed_u16_chunks.push(out.next_packed_rows_u16);
        }
        if let Some(hybrid) = out.next_hybrid {
            self.next_hybrid.push(hybrid);
        }
        self.next_layer.extend(out.next_states);
        if self.record_trace {
            self.parent_buckets[0].extend(out.packed_parents);
            self.parent_buckets[1].extend(out.packed_u16_parents);
            self.parent_buckets[2].extend(out.hybrid_row_parents);
            self.parent_buckets[3].extend(out.hybrid_sparse_parents);
            self.parent_buckets[4].extend(out.state_parents);
        }
    }

    fn into_collected(self, total_rows: usize, hit_limit: bool) -> CollectedLayer<S> {
        CollectedLayer {
            next_packed_u8_chunks: self.next_packed_u8_chunks,
            next_packed_u16_chunks: self.next_packed_u16_chunks,
            next_hybrid: self.next_hybrid,
            next_layer: self.next_layer,
            total_rows,
            layer_parents: self
                .record_trace
                .then(|| merge_parent_buckets(self.parent_buckets)),
            hit_limit,
        }
    }
}

fn collect_layer_outputs<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    chunks_out: Vec<ChunkOutput<P::State, P::Effect>>,
    observer: &mut O,
    ctrl: &SharedControl<'_>,
    trace_log: Option<&TraceLog>,
    (generated, frontier_len, depth): (&mut usize, usize, usize),
) -> Result<CollectedLayer<P::State>, FingerprintOutcome<P>> {
    let mut accum = LayerAccum::new(&chunks_out, trace_log.is_some());
    let mut layer_distinct = 0_usize;
    let mut hit_limit = false;
    let mut first_violation: Option<Fp128Violation<P::State>> = None;
    let mut needs_replay = false;
    for mut out in chunks_out {
        *generated += out.generated;
        layer_distinct += out.distinct_added;
        let effects = std::mem::take(&mut out.effects);
        emit_chunk_effects(
            effects,
            observer,
            ctrl,
            (*generated, layer_distinct, accum.next_layer.len(), depth),
        )?;
        needs_replay |= out.needs_replay;
        if let Some(viol) = out.violation.take()
            && first_violation
                .as_ref()
                .is_none_or(|best| viol.parent_idx() < best.parent_idx())
        {
            first_violation = Some(viol);
        }
        hit_limit |= out.hit_limit;
        accum.push_chunk(out);
    }
    if needs_replay {
        return Err(FingerprintOutcome::NeedsExactReplay);
    }
    if let Some(viol) = first_violation {
        return Err(finish_layer_violation(
            provider,
            observer,
            ctrl,
            trace_log,
            viol,
            (*generated, layer_distinct, frontier_len),
        ));
    }
    if layer_distinct > 0 {
        ctrl.distinct.fetch_add(layer_distinct, Ordering::Relaxed);
    }
    Ok(accum.into_collected(layer_distinct, hit_limit))
}

fn record_layer_parents(
    trace_log: &mut Option<TraceLog>,
    ctrl: &SharedControl<'_>,
    parents: Option<Vec<TraceParent>>,
    frontier_len: usize,
) {
    if let Some(log) = trace_log.as_mut() {
        let ok = parents.is_some_and(|p| log.push_layer(p, frontier_len));
        if !ok {
            *trace_log = None;
            ctrl.record_trace.store(false, Ordering::Relaxed);
        }
    }
}

fn commit_parallel_layer<S, F>(
    visited: &mut Fp128Visited,
    pool: Option<&rayon::ThreadPool>,
    ctrl: &SharedControl<'_>,
    chunks: &[ChunkOutput<S, F>],
) {
    let layer_new: usize = if ctrl.max_states.is_some() {
        usize::MAX
    } else {
        chunks.iter().map(|c| c.distinct_added).sum()
    };
    let journal_complete = chunks.iter().all(|c| !c.claimed_atomic_slots.overflowed);
    let journals: Vec<&[u32]> = chunks
        .iter()
        .map(|c| c.claimed_atomic_slots.slots.as_slice())
        .collect();
    visited.commit_layer_with_journals(pool, layer_new, &journals, journal_complete);
}

fn step_bfs_layer<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    frontier: &mut Frontier<P::State, P::Action>,
    visited: &mut Fp128Visited,
    (observer, ctrl, pool): (&mut O, &SharedControl<'_>, Option<&rayon::ThreadPool>),
    (trace_log, serial_scratch): (&mut Option<TraceLog>, &mut PackedScratch<P::State>),
    (generated, depth): (&mut usize, &mut usize),
) -> Result<bool, FingerprintOutcome<P>> {
    let frontier_len = frontier.len();
    let expanded = expand_frontier_layer(provider, frontier, visited, ctrl, pool, serial_scratch);
    if expanded.used_parallel {
        commit_parallel_layer(visited, pool, ctrl, &expanded.chunks);
        provider.on_layer_barrier();
    }
    let collected = collect_layer_outputs(
        provider,
        expanded.chunks,
        observer,
        ctrl,
        trace_log.as_ref(),
        (generated, frontier_len, *depth),
    )?;
    frontier.advance(
        collected.next_packed_u8_chunks,
        collected.next_packed_u16_chunks,
        collected.next_hybrid,
        collected.next_layer,
        collected.total_rows,
        pool,
    );
    record_layer_parents(trace_log, ctrl, collected.layer_parents, frontier.len());
    *depth += usize::from(!frontier.is_empty());
    Ok(collected.hit_limit)
}

fn run_bfs_layers<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    observer: &mut O,
    visited: &mut Fp128Visited,
    ctrl: &SharedControl<'_>,
    pool: Option<&rayon::ThreadPool>,
    init: InitResult<P::State>,
    packer: Option<Box<dyn StatePacker<P::State, P::Action>>>,
) -> Result<BfsLayersDone<P::State, P::Action>, FingerprintOutcome<P>> {
    let mut generated = init.generated;
    let mut trace_log = TraceLog::new(init.init_fps);
    if trace_log.is_none() {
        ctrl.record_trace.store(false, Ordering::Relaxed);
    }
    let mut frontier = Frontier::from_initial(packer, init.states, pool);
    let mut depth = usize::from(!frontier.is_empty());
    let mut hit_limit = init.hit_limit;
    let mut serial_scratch = PackedScratch::default();
    while !frontier.is_empty() && !hit_limit {
        hit_limit = step_bfs_layer(
            provider,
            &mut frontier,
            visited,
            (observer, ctrl, pool),
            (&mut trace_log, &mut serial_scratch),
            (&mut generated, &mut depth),
        )?;
    }
    Ok(BfsLayersDone {
        generated,
        depth,
        frontier,
    })
}

/// Run safety-only breadth-first search using a 64-shard 128-bit fingerprint
/// visited set without retaining historical state layers.
///
/// # Panics
///
/// Panics if the internal rayon thread pool cannot be constructed.
pub fn search_fingerprint<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    options: Options,
    observer: &mut O,
) -> FingerprintOutcome<P> {
    search_fingerprint_impl(provider, options, observer, None)
}

/// Run safety-only breadth-first search using a 64-shard 128-bit fingerprint
/// visited set and a rolling packed frontier backed by `packer`.
///
/// # Panics
///
/// Panics if the internal rayon thread pool cannot be constructed.
pub fn search_fingerprint_packed<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    options: Options,
    observer: &mut O,
    packer: Box<dyn StatePacker<P::State, P::Action>>,
) -> FingerprintOutcome<P> {
    search_fingerprint_impl(provider, options, observer, Some(packer))
}

fn build_fp128_pool(worker_count: usize) -> Option<rayon::ThreadPool> {
    (worker_count > 1)
        .then(|| {
            ThreadPoolBuilder::new()
                .num_threads(worker_count)
                .build()
                .ok()
        })
        .flatten()
}

fn search_fingerprint_impl<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    options: Options,
    observer: &mut O,
    packer: Option<Box<dyn StatePacker<P::State, P::Action>>>,
) -> FingerprintOutcome<P> {
    let mut pre_effects = Vec::new();
    let pre = provider.preprocess(&mut |eff| pre_effects.push(eff));
    let zero = Counters {
        generated: 0,
        distinct: 0,
        queued: 0,
    };
    for eff in pre_effects {
        if let Err(err) = observer.try_effect(eff) {
            return finish_report(observer, err.into(), zero, 0);
        }
    }
    if pre.is_err() {
        return FingerprintOutcome::NeedsExactReplay;
    }
    let worker_count = resolve_worker_count(options.workers);
    let mut visited = Fp128Visited::new(worker_count);
    let distinct = AtomicUsize::new(0);
    let max_states = observer.max_states();
    let init = match run_initial_phase(provider, observer, &mut visited, &distinct, max_states) {
        Ok(Ok(init)) => init,
        Ok(Err(early)) => return early,
        Err(err) => return finish_report(observer, err.into(), zero, 0),
    };
    let pool = build_fp128_pool(worker_count);
    let check_deadlock = options.check_deadlock.unwrap_or(true) && !options.cli_deadlock_disabled;
    let abort = AtomicBool::new(false);
    let record_trace = AtomicBool::new(true);
    let search_id = NEXT_FP128_SEARCH_ID.fetch_add(1, Ordering::Relaxed);
    let ctrl = SharedControl {
        search_id,
        distinct: &distinct,
        max_states,
        abort: &abort,
        record_trace: &record_trace,
        check_deadlock,
    };
    let done = match run_bfs_layers(
        provider,
        observer,
        &mut visited,
        &ctrl,
        pool.as_ref(),
        init,
        packer,
    ) {
        Ok(done) => done,
        Err(early) => return early,
    };
    let counters = Counters {
        generated: done.generated,
        distinct: distinct.load(Ordering::Relaxed),
        queued: done.frontier.len(),
    };
    if crate::process_exit_fast_drop() {
        let _: &mut _ = Box::leak(Box::new((visited, done.frontier, pool)));
    }
    finish_report(observer, Outcome::Success, counters, done.depth)
}
