mod commit;
mod decoded_parent;
#[cfg(kani)]
mod kani_proofs;
mod layer_batch;
mod packed;
mod parallel;
mod serial;
mod serial_commit;
mod trace;
pub(crate) mod visited;

use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::thread::available_parallelism;

use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::layer_dedup::PackedRowDedup;
use crate::{
    Counters, Edge, ErrorTrace, Generation, Graph, NativeErrorKind, Node, Observer, Options,
    Outcome, Phase, Predecessor, Preprocess, ProviderError, Report, SearchOutcome, StateId,
    StatePacker, Transition, TransitionProvider, Violation, Witness, Workers,
};

use layer_batch::LayerEntry;
use serial::SerialScratch;
use trace::{commit_callback, first_predecessor};
use visited::{DirectVisited, VisitedSlot};

const BUFFERED_EVENTS_PER_PARENT: usize = 32;
const BUFFERED_EVENTS_PER_CHUNK: usize = 4096;
const FLUSH_THRESHOLD: usize = 512;

type SearchResult<P, T = ()> = Result<T, SearchOutcome<P>>;
type NextEdge<P> = Transition<<P as TransitionProvider>::State, <P as TransitionProvider>::Action>;
type NextEvent<P> = Generation<NextEdge<P>, <P as TransitionProvider>::Effect>;
type EvalResult<P, T> = Result<T, ProviderError<<P as TransitionProvider>::Error>>;
type ProducerMessage<P> = Result<NextEvent<P>, ProviderError<<P as TransitionProvider>::Error>>;

/// Search to exhaustion or stop at the first violation or error in BFS order.
///
/// Next can run concurrently within a layer. Raw candidates and effects are
/// committed in parent discovery order and then in each parent's callback
/// order. Pool construction failures reduce the worker count, down to direct
/// evaluation if needed.
///
/// The report records provider and observer failures with the committed graph
/// prefix. A failure while finalizing observer output replaces the prior outcome.
///
/// # Panics
///
/// Panics from the provider or observer propagate to the caller, including
/// panics during speculative Next evaluation.
pub fn search<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
) -> Report<P> {
    search_with_edge_actions(provider, options, observer, Arc::new)
}

/// Run [search] with a custom allocation policy for retained edge actions.
///
/// The callback takes the raw action and must return an equivalent one. Search
/// calls it on the calling thread after raw observation and checks, only when
/// the admitted edge is stored. The edge can share that action with its
/// discovery predecessor and its witness step.
///
/// # Panics
///
/// Panics from the provider, observer, or action callback propagate to the caller.
pub fn search_with_edge_actions<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
    retain_edge_action: impl FnMut(P::Action) -> Arc<P::Action>,
) -> Report<P> {
    run_search(provider, options, observer, retain_edge_action, |_, _| {
        false
    })
}

/// Run [`search_with_edge_actions`] while reusing the canonical destination
/// state backing on revisited retained edges whenever `can_share_target`
/// confirms the candidate and canonical destination states are interchangeable.
///
/// # Panics
///
/// Panics from the provider, observer, or callbacks propagate to the caller.
pub fn search_with_shared_revisited_targets<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
    retain_edge_action: impl FnMut(P::Action) -> Arc<P::Action>,
    can_share_target: impl FnMut(&P::State, &P::State) -> bool,
) -> Report<P> {
    run_search(
        provider,
        options,
        observer,
        retain_edge_action,
        can_share_target,
    )
}

/// Run [`search_with_shared_revisited_targets`] while also offloading pure
/// per-successor validation, constraints, visited-key hashing, frozen
/// prior-layer deduplication, and speculative invariant/action checks to
/// worker threads.
///
/// # Panics
///
/// Panics from the provider, observer, or callbacks propagate to the caller.
pub fn search_parallel_checked<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
    retain_edge_action: impl FnMut(P::Action) -> Arc<P::Action>,
    can_share_target: impl Fn(&P::State, &P::State) -> bool + Sync,
) -> Report<P>
where
    P::Key: Send + Sync,
    P::Property: Send,
    P::Action: Sync,
{
    run_search_with(
        provider,
        options,
        observer,
        retain_edge_action,
        can_share_target,
        None,
        Search::run_parallel_layer_checked,
    )
}

/// Run [`search_parallel_checked`] with compact packed state storage for
/// safety-only runs that do not retain concrete edges or state dumps.
///
/// # Panics
///
/// Panics from the provider, observer, packer, or callbacks propagate to the caller.
pub fn search_parallel_packed<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
    retain_edge_action: impl FnMut(P::Action) -> Arc<P::Action>,
    can_share_target: impl Fn(&P::State, &P::State) -> bool + Sync,
    packer: Box<dyn StatePacker<P::State, P::Action>>,
) -> Report<P>
where
    P::Key: Send + Sync,
    P::Property: Send,
    P::Action: Sync,
{
    run_search_with(
        provider,
        options,
        observer,
        retain_edge_action,
        can_share_target,
        Some(packer),
        Search::run_parallel_layer_checked,
    )
}

fn run_search<P: TransitionProvider>(
    provider: &P,
    options: Options,
    observer: &mut impl Observer<P>,
    retain_edge_action: impl FnMut(P::Action) -> Arc<P::Action>,
    can_share_target: impl FnMut(&P::State, &P::State) -> bool,
) -> Report<P> {
    run_search_with(
        provider,
        options,
        observer,
        retain_edge_action,
        can_share_target,
        None,
        Search::run_parallel_layer,
    )
}

fn run_search_with<
    'a,
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
>(
    provider: &'a P,
    options: Options,
    observer: &'a mut O,
    retain_edge_action: F,
    can_share_target: S,
    packed: Option<Box<dyn StatePacker<P::State, P::Action>>>,
    run_layer: impl FnMut(&mut Search<'a, P, O, F, S>, &ThreadPool, usize, usize) -> SearchResult<P>,
) -> Report<P> {
    let mut search = Search {
        provider,
        observer,
        retain_edge_action,
        can_share_target,
        options,
        visited: visited::KeyVisited::default(),
        direct_visited: DirectVisited::default(),
        sym_fp_visited: visited::SymFpVisited::default(),
        packed,
        packed_dedup_pool: None,
        layer_scratch: LayerScratchPool::default(),
        max_depth: 1,
        graph: Graph {
            states: Vec::new(),
            edges: options.retain_edges.then(Vec::new),
        },
        generated: 0,
        head: 0,
        ready: 0,
        initialized: false,
        error_trace: None,
    };
    let mut outcome = search.run(run_layer).err().unwrap_or(Outcome::Success);
    if !matches!(outcome, Outcome::ObserverError { .. })
        && let Err(error) = search.observer.finish()
    {
        outcome = error.into();
        search.error_trace = None;
    }
    let (native_exit_code, counters, depth) = search.native_fields(&outcome);
    let report = Report {
        outcome,
        native_exit_code,
        counters,
        depth,
        error_trace: search.error_trace,
        graph: search.graph,
    };
    if crate::process_exit_fast_drop() {
        leak_on_exit((
            search.visited,
            search.direct_visited,
            search.sym_fp_visited,
            search.packed,
            search.packed_dedup_pool,
            search.layer_scratch,
        ));
    }
    report
}

struct LayerScratchPool<S, A> {
    direct_pending: Vec<Vec<VisitedSlot>>,
    entries: Vec<LayerEntry>,
    dense_nodes: Vec<Node<S, A>>,
}

impl<S, A> Default for LayerScratchPool<S, A> {
    fn default() -> Self {
        Self {
            direct_pending: Vec::new(),
            entries: Vec::new(),
            dense_nodes: Vec::new(),
        }
    }
}

struct Search<'a, P: TransitionProvider, O, F, S> {
    provider: &'a P,
    observer: &'a mut O,
    retain_edge_action: F,
    can_share_target: S,
    options: Options,
    visited: visited::KeyVisited<P::Key>,
    direct_visited: DirectVisited,
    sym_fp_visited: visited::SymFpVisited,
    packed: Option<Box<dyn StatePacker<P::State, P::Action>>>,
    packed_dedup_pool: Option<PackedRowDedup>,
    layer_scratch: LayerScratchPool<P::State, P::Action>,
    max_depth: usize,
    graph: Graph<P::State, P::Action>,
    generated: usize,
    // The ready FIFO is states[head..ready]. A new successor joins the FIFO
    // after its checks, even though its key is already in visited.
    head: usize,
    ready: usize,
    initialized: bool,
    error_trace: Option<ErrorTrace<P::State, P::Action>>,
}

fn leak_on_exit<T>(val: T) {
    let _: &mut T = Box::leak(Box::new(val));
}

struct FastExitDrop<T>(Option<T>);

impl<T> Drop for FastExitDrop<T> {
    fn drop(&mut self) {
        if crate::process_exit_fast_drop()
            && let Some(val) = self.0.take()
        {
            leak_on_exit(val);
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
    fn total_states(&self) -> usize {
        self.packed.as_ref().map_or(0, |packer| packer.len()) + self.graph.states.len()
    }

    fn flush_to_packed(&mut self) {
        if let Some(packer) = &mut self.packed
            && !self.graph.states.is_empty()
        {
            if let Some(last) = self.graph.states.last() {
                self.max_depth = self.max_depth.max(last.depth);
            }
            packer.append_nodes(std::mem::take(&mut self.graph.states));
            self.ready = packer.len();
        }
    }

    fn native_fields(
        &self,
        outcome: &SearchOutcome<P>,
    ) -> (Option<u8>, Option<Counters>, Option<usize>) {
        let counters = Some(Counters {
            generated: self.generated,
            distinct: self.total_states(),
            queued: self.ready - self.head,
        });
        let depth = Some(
            self.graph
                .states
                .last()
                .map_or(self.max_depth, |node| node.depth.max(self.max_depth)),
        );
        let (code, counters, depth) = match outcome {
            Outcome::Success => (0, counters, depth),
            Outcome::Violation { kind, .. } => match kind {
                Violation::ConstantInvariant(_) | Violation::ConstantProperty(_) => {
                    (151, None, None)
                }
                Violation::InitialInvariant(_) => (12, None, None),
                Violation::ImpliedInitialProperty(_) => (13, None, None),
                Violation::Invariant(_) => (12, counters, depth),
                Violation::ActionProperty(_) => (13, counters, depth),
                Violation::Deadlock => (11, counters, depth),
            },
            Outcome::Error {
                phase,
                error: ProviderError::Native { kind, .. },
            } => match (phase, kind, self.initialized) {
                (
                    Phase::Preprocess,
                    NativeErrorKind::ConstantInit
                    | NativeErrorKind::ConstantNext
                    | NativeErrorKind::FalseConstraint
                    | NativeErrorKind::TrivialSpecification,
                    _,
                ) => (151, None, None),
                (Phase::Preprocess, NativeErrorKind::FalseAssumption, _) => (10, None, None),
                (Phase::Preprocess, _, _) => return (None, None, None),
                (_, NativeErrorKind::Assertion, false)
                | (Phase::VisitedKey, NativeErrorKind::ViewEvaluation, false) => {
                    (75, counters, None)
                }
                (Phase::Next, NativeErrorKind::Assertion, true) => (14, counters, None),
                (Phase::ValidateState, NativeErrorKind::IncompleteState, false) => {
                    (255, None, None)
                }
                (Phase::ValidateState, NativeErrorKind::IncompleteState, true) => {
                    (75, counters, depth)
                }
                _ => return (None, None, None),
            },
            _ => return (None, None, None),
        };
        (Some(code), counters, depth)
    }

    fn run(
        &mut self,
        mut run_layer: impl FnMut(&mut Self, &ThreadPool, usize, usize) -> SearchResult<P>,
    ) -> SearchResult<P> {
        let violation = match self.evaluate(Phase::Preprocess, |p, emit| p.preprocess(emit))? {
            Preprocess::Search => None,
            Preprocess::ConstantInvariant(property) => Some(Violation::ConstantInvariant(property)),
            Preprocess::ConstantProperty(property) => Some(Violation::ConstantProperty(property)),
        };
        if let Some(kind) = violation {
            return Err(Outcome::Violation {
                kind,
                witness: None,
            });
        }
        self.run_init()?;
        self.flush_to_packed();
        self.initialized = true;
        if self.max_states_reached() {
            return Ok(());
        }
        let mut workers = self.initial_worker_count();
        let mut pool: FastExitDrop<ThreadPool> = FastExitDrop(None);
        let mut serial_scratch = SerialScratch::default();
        while self.head < self.ready && !self.max_states_reached() {
            let layer_end = self.ready;
            while self.head < layer_end && !self.max_states_reached() {
                let remaining = layer_end - self.head;
                let mut window = if self.packed.is_some() && remaining < 16 {
                    1
                } else {
                    workers.min(remaining)
                };
                while window > 1 {
                    if let Some(pool) = pool
                        .0
                        .as_ref()
                        .filter(|pool| pool.current_num_threads() >= window)
                    {
                        run_layer(self, pool, window, layer_end)?;
                        break;
                    }
                    drop(pool.0.take());
                    if let Ok(created) = Self::build_worker_pool(window) {
                        pool.0 = Some(created);
                    } else {
                        // No callbacks have been committed for this window.
                        // Retry with fewer producers after a spawn failure.
                        workers = window.div_ceil(2).min(window - 1);
                        window = workers;
                    }
                }
                if window == 1 {
                    self.run_serial_parent(&mut serial_scratch)?;
                    self.flush_to_packed();
                }
            }
            if self.stop_after_layer() {
                break;
            }
        }
        Ok(())
    }

    fn initial_worker_count(&self) -> usize {
        let requested = match self.options.workers {
            Workers::Serial => 1,
            Workers::Count(workers) => workers.get(),
            Workers::Auto => rayon::max_num_threads(),
        };
        if requested == 1 {
            1
        } else {
            let hardware = available_parallelism().map_or(1, NonZeroUsize::get);
            requested.min(hardware).min(rayon::max_num_threads())
        }
    }

    fn max_states_reached(&self) -> bool {
        self.observer
            .max_states()
            .is_some_and(|limit| self.total_states() >= limit)
    }

    fn stop_after_layer(&mut self) -> bool {
        self.max_states_reached()
            || self.graph.edges.as_deref().is_some_and(|edges| {
                self.observer
                    .after_layer(self.head, &self.graph.states, edges)
                    .is_break()
            })
    }

    fn build_worker_pool(window: usize) -> Result<ThreadPool, rayon::ThreadPoolBuildError> {
        ThreadPoolBuilder::new()
            .num_threads(window)
            .stack_size(8 * 1024 * 1024)
            .build()
    }

    fn evaluate<T>(
        &mut self,
        phase: Phase,
        evaluate: impl FnOnce(&P, &mut dyn FnMut(P::Effect)) -> EvalResult<P, T>,
    ) -> SearchResult<P, T> {
        let error = match self.with_effects(evaluate)? {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        match &error {
            ProviderError::Evaluation(diagnostic)
            | ProviderError::Native {
                kind: NativeErrorKind::Assertion | NativeErrorKind::ViewEvaluation,
                diagnostic,
            } => self.with_effects(|p, emit| p.on_evaluation_error(phase, diagnostic, emit))?,
            _ => {}
        }
        Err(Outcome::Error { phase, error })
    }

    fn with_effects<T>(
        &mut self,
        call: impl FnOnce(&P, &mut dyn FnMut(P::Effect)) -> T,
    ) -> SearchResult<P, T> {
        let mut written = Ok(());
        let result = call(self.provider, &mut |effect| {
            if written.is_ok() {
                written = self.observer.try_effect(effect);
            }
        });
        written?;
        Ok(result)
    }

    fn run_init(&mut self) -> SearchResult<P> {
        self.observer.try_initial_started()?;
        let mut committed = Ok(());
        let result = self.provider.init(&mut |event| {
            let flow = commit_callback::<P>(&mut committed, || match event {
                Generation::Effect(effect) => {
                    self.observer.try_effect(effect)?;
                    Ok(())
                }
                Generation::Candidate(state) => self.initial(state),
            });
            if flow.is_break() || self.max_states_reached() {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        committed?;
        self.evaluate(Phase::Init, |_, _| result)
    }

    fn initial(&mut self, state: P::State) -> SearchResult<P> {
        self.generated += 1;
        self.observer.try_raw_initial(&state)?;
        let state = Arc::new(state);
        let result = self.initial_candidate(&state);
        if matches!(
            result,
            Err(Outcome::Error {
                error: ProviderError::Native {
                    kind: NativeErrorKind::Assertion,
                    ..
                },
                ..
            } | Outcome::Error {
                phase: Phase::ValidateState,
                error: ProviderError::Native {
                    kind: NativeErrorKind::IncompleteState,
                    ..
                },
            })
        ) {
            self.error_trace = Some(ErrorTrace::Initial(state));
        }
        result
    }

    fn initial_candidate(&mut self, state: &Arc<P::State>) -> SearchResult<P> {
        self.evaluate(Phase::ValidateState, |p, emit| {
            p.validate_state(state, emit)
        })?;
        let allowed = self.evaluate(Phase::StateConstraint, |p, emit| {
            p.state_constraint(state, emit)
        })?;
        if allowed {
            if !self.visit(state)?.1 {
                return Ok(());
            }
            self.graph.states.push(Node {
                state: Arc::clone(state),
                depth: 1,
                predecessor: None,
            });
            self.ready = self.graph.states.len();
        }
        let violation = if let Some(property) =
            self.evaluate(Phase::InitialInvariant, |p, emit| p.invariant(state, emit))?
        {
            Some(Violation::InitialInvariant(property))
        } else {
            self.evaluate(Phase::InitialProperty, |p, emit| {
                p.initial_property(state, emit)
            })?
            .map(Violation::ImpliedInitialProperty)
        };
        if let Some(kind) = violation {
            return Err(Outcome::Violation {
                kind,
                witness: Some(Witness {
                    initial: Arc::clone(state),
                    steps: Vec::new(),
                }),
            });
        }
        Ok(())
    }

    fn visit(&mut self, state: &P::State) -> SearchResult<P, (StateId, bool)> {
        let next_id = StateId(self.total_states());
        if let Some(hash) = self.provider.direct_state_hash(state) {
            let packed = self.packed.as_deref();
            let packed_len = packed.map_or(0, StatePacker::len);
            let states = &self.graph.states;
            let provider = self.provider;
            return Ok(self.direct_visited.get_or_insert(
                hash,
                |id| {
                    if let Some(packer) = packed
                        && id.index() < packed_len
                    {
                        packer.equals_packed(id, state)
                    } else {
                        provider.direct_states_equal(&states[id.index() - packed_len].state, state)
                    }
                },
                next_id,
            ));
        }
        if let Some(res) = self.provider.exact_sym_fp128(state) {
            let (canon_fp, cand_perm) = self.evaluate(Phase::VisitedKey, |_, _| res)?;
            let packed = self.packed.as_deref();
            let packed_len = packed.map_or(0, StatePacker::len);
            let states = &self.graph.states;
            let provider = self.provider;
            let mut decode_row = Vec::new();
            let mut decode_buf = None;
            return Ok(self.sym_fp_visited.get_or_insert(
                canon_fp,
                cand_perm,
                |id, stored_perm| {
                    if let Some(packer) = packed
                        && id.index() < packed_len
                    {
                        let stored = packer.decode_into(id, &mut decode_row, &mut decode_buf);
                        provider.exact_sym_states_equal(state, cand_perm, stored, stored_perm)
                    } else {
                        provider.exact_sym_states_equal(
                            state,
                            cand_perm,
                            &states[id.index() - packed_len].state,
                            stored_perm,
                        )
                    }
                },
                next_id,
            ));
        }
        let key = self.evaluate(Phase::VisitedKey, |p, emit| p.visited_key(state, emit))?;
        Ok(self.visited.get_or_insert(Arc::new(key), next_id))
    }

    const fn dequeue(&mut self) -> StateId {
        let parent = StateId(self.head);
        self.head += 1;
        parent
    }

    fn next_error(&mut self, parent: StateId, error: ProviderError<P::Error>) -> SearchResult<P> {
        let result = self.evaluate(Phase::Next, |_, _| Err(error));
        if matches!(
            result,
            Err(Outcome::Error {
                error: ProviderError::Native {
                    kind: NativeErrorKind::Assertion,
                    ..
                },
                ..
            })
        ) {
            self.error_trace = Some(ErrorTrace::Behavior(self.trace_to(parent)));
        }
        result
    }

    fn finish_parent(&self, parent: StateId, before: usize) -> SearchResult<P> {
        if self.generated == before
            && self.options.check_deadlock.unwrap_or(true)
            && !self.options.cli_deadlock_disabled
        {
            return Err(Outcome::Violation {
                kind: Violation::Deadlock,
                witness: Some(self.trace_to(parent)),
            });
        }
        Ok(())
    }

    fn next_event(
        &mut self,
        parent: StateId,
        state: &P::State,
        event: NextEvent<P>,
    ) -> SearchResult<P> {
        match event {
            Generation::Effect(effect) => {
                self.observer.try_effect(effect)?;
                Ok(())
            }
            Generation::Candidate(edge) => self.successor(parent, state, edge),
        }
    }

    fn successor(
        &mut self,
        parent: StateId,
        state: &P::State,
        edge: NextEdge<P>,
    ) -> SearchResult<P> {
        self.generated += 1;
        self.observer.try_raw_successor(parent, &edge)?;
        if let Err(error) = self.evaluate(Phase::ValidateState, |p, emit| {
            p.validate_state(&edge.target, emit)
        }) {
            if matches!(
                error,
                Outcome::Error {
                    error: ProviderError::Native {
                        kind: NativeErrorKind::IncompleteState,
                        ..
                    },
                    ..
                }
            ) {
                let witness =
                    self.trace_through(parent, Arc::new(edge.target), Arc::new(edge.action), None);
                self.error_trace = Some(ErrorTrace::Behavior(witness));
            }
            return Err(error);
        }
        let admitted = self.evaluate(Phase::StateConstraint, |p, emit| {
            p.state_constraint(&edge.target, emit)
        })? && self.evaluate(Phase::ActionConstraint, |p, emit| {
            p.action_constraint(state, &edge, emit)
        })?;
        let (target_id, new) = if admitted {
            let (id, new) = self.visit(&edge.target)?;
            (Some(id), new)
        } else {
            (None, false)
        };

        let checked = self.check_edge(state, &edge, new || !admitted);
        self.record_successor(parent, edge, (target_id, new), checked)
    }

    /// Store a checked successor in the graph, then report its violation or
    /// error. An unadmitted successor has no target ID.
    fn record_successor(
        &mut self,
        parent: StateId,
        edge: NextEdge<P>,
        (target_id, new): (Option<StateId>, bool),
        checked: SearchResult<P, Option<Violation<P::Property>>>,
    ) -> SearchResult<P> {
        let retain_edge = target_id.is_some() && self.graph.edges.is_some();
        if !new && !retain_edge && !matches!(checked, Ok(Some(_))) {
            return checked.map(|_| ());
        }

        let packed_len = self.packed.as_ref().map_or(0, |p| p.len());
        let target = if !new
            && !matches!(checked, Ok(Some(_)))
            && let Some(to) = target_id
            && to.index() >= packed_len
            && (self.can_share_target)(
                &edge.target,
                &self.graph.states[to.index() - packed_len].state,
            ) {
            Arc::clone(&self.graph.states[to.index() - packed_len].state)
        } else {
            Arc::new(edge.target)
        };
        let action = (self.retain_edge_action)(edge.action);
        if let Some((from, depth)) = first_predecessor(new, parent, |id| {
            if let Some(packer) = &self.packed
                && id.index() < packed_len
            {
                packer.depth(id)
            } else {
                self.graph.states[id.index() - packed_len].depth
            }
        }) {
            self.graph.states.push(Node {
                state: Arc::clone(&target),
                depth,
                predecessor: Some(Predecessor {
                    from,
                    action: Arc::clone(&action),
                }),
            });
        }
        if let (Some(to), Some(edges)) = (target_id, &mut self.graph.edges) {
            edges.push(Edge {
                from: parent,
                to,
                target: Arc::clone(&target),
                action: Arc::clone(&action),
            });
        }
        if let Some(kind) = checked? {
            return Err(Outcome::Violation {
                kind,
                witness: Some(self.trace_through(parent, target, action, target_id)),
            });
        }
        self.ready = self.total_states();
        Ok(())
    }

    fn check_edge(
        &mut self,
        state: &P::State,
        edge: &NextEdge<P>,
        check_invariant: bool,
    ) -> SearchResult<P, Option<Violation<P::Property>>> {
        if check_invariant {
            let property = self.evaluate(Phase::Invariant, |p, emit| {
                p.invariant_from_parent(state, &edge.target, emit)
            })?;
            if let Some(property) = property {
                return Ok(Some(Violation::Invariant(property)));
            }
        }
        self.evaluate(Phase::ActionProperty, |p, emit| {
            p.action_property(state, edge, emit)
        })
        .map(|property| property.map(Violation::ActionProperty))
    }
}
