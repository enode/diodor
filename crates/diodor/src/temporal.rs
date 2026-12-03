use std::fmt;

use diodor_eval::{AngleWitness, ErrorKind, EvalError};
use diodor_model::temporal::{CompiledTemporal, HashedWitness, PropertyClass, hash_frame};
use diodor_temporal::{
    Completeness, Edge, EdgeId, EdgeKind, Fairness, Formula, Graph, GraphInput, Lasso, Limits,
    Resource, StateId, Verdict,
};

use crate::provider::{Action, State};

#[cfg(test)]
mod tests;

pub(crate) type ConcreteGraph = diodor_search::Graph<State, Action>;

#[derive(Debug)]
pub(crate) enum Error {
    StateLabel(StateId, EvalError),
    EdgeLabel(EdgeId, EvalError),
    Kernel(diodor_temporal::Error),
    MissingEdges,
    InvalidWitness,
}

impl Error {
    pub(crate) const fn status(&self) -> u8 {
        match self {
            Self::Kernel(
                diodor_temporal::Error::AllocationFailed
                | diodor_temporal::Error::GraphSizeOverflow
                | diodor_temporal::Error::LimitExceeded(_),
            ) => 4,
            Self::StateLabel(_, error) | Self::EdgeLabel(_, error) => match error.kind {
                ErrorKind::DepthLimit | ErrorKind::WorkLimit => 4,
                ErrorKind::Unsupported(_)
                | ErrorKind::UnsupportedOperator(_)
                | ErrorKind::NonEnumerable(_)
                | ErrorKind::SymbolicValue(_) => 3,
                _ => 75,
            },
            _ => 75,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StateLabel(id, error) => write!(f, "labeling temporal state {}: {error}", id.0),
            Self::EdgeLabel(id, error) => write!(f, "labeling temporal edge {}: {error}", id.0),
            Self::Kernel(error) => write!(f, "temporal check: {error}"),
            Self::MissingEdges => {
                f.write_str("temporal check requires the complete concrete edges")
            }
            Self::InvalidWitness => f.write_str("temporal lasso failed independent verification"),
        }
    }
}

impl From<diodor_temporal::Error> for Error {
    fn from(error: diodor_temporal::Error) -> Self {
        Self::Kernel(error)
    }
}

#[cfg(test)]
pub(crate) fn check<'m>(
    compiled: &CompiledTemporal<'m, '_, '_, '_>,
    source: &ConcreteGraph,
) -> Result<Option<(&'m str, Lasso)>, Error> {
    check_with_workers(compiled, source, 1)
}

fn can_try_edgeless(
    model: &diodor_model::Model<'_, '_, '_, '_>,
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
) -> bool {
    if model.view.is_some()
        || model.symmetry.is_some()
        || !model.constraints.is_empty()
        || !model.action_constraints.is_empty()
        || !compiled.edge_atoms().is_empty()
        || compiled.fairness().is_empty()
    {
        return false;
    }
    let mut has_proper = false;
    for property in compiled.properties() {
        if property.class != PropertyClass::ProperTemporal {
            continue;
        }
        has_proper = true;
        if leads_to_shape(&compiled.goal(property)).is_none() {
            return false;
        }
    }
    has_proper
}

pub(crate) fn plan_online_edgeless(
    model: &diodor_model::Model<'_, '_, '_, '_>,
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    compiled_next: &diodor_eval::relation::CompiledNext<'_, '_>,
) -> Option<(usize, usize)> {
    if !can_try_edgeless(model, compiled) {
        return None;
    }
    let goals = collect_edgeless_goals(compiled)?;
    if goals.len() != 1 {
        return None;
    }
    let (p_idx, q_idx) = goals[0];
    let (p_slot, false) = compiled.state_atom_bool_slot(p_idx)? else {
        return None;
    };
    if let Some(q) = q_idx
        && compiled.state_atom_bool_slot(q) != Some((p_slot, true))
    {
        return None;
    }
    for &clause in compiled.fairness() {
        let (Fairness::Weak(action_id) | Fairness::Strong(action_id)) = clause;
        let Some(act_idx) = compiled
            .fairness_inputs()
            .iter()
            .position(|input| input.id == action_id)
        else {
            continue;
        };
        if let Some(identity) = compiled.fairness_direct_all_vars_identity(act_idx)
            && let Some(ordinal) = compiled_next.find_direct_ordinal_by_identity(identity)
        {
            return Some((p_slot, ordinal));
        }
    }
    None
}

pub(crate) fn try_check_edgeless(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source: &ConcreteGraph,
    workers: usize,
) -> Result<bool, Error> {
    let workers = workers.max(1);
    let Some(goals) = collect_edgeless_goals(compiled) else {
        return Ok(false);
    };
    for (p_idx, q_idx) in goals {
        let mut proved = false;
        for &clause in compiled.fairness() {
            let (Fairness::Weak(action_id) | Fairness::Strong(action_id)) = clause;
            let Some(act_idx) = compiled
                .fairness_inputs()
                .iter()
                .position(|input| input.id == action_id)
            else {
                continue;
            };
            if stream_edgeless_clause(compiled, source, p_idx, q_idx, act_idx, workers)? {
                proved = true;
                break;
            }
        }
        if !proved {
            return Ok(false);
        }
    }
    Ok(true)
}

fn check_edgeless_node(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    node: &diodor_search::Node<State, Action>,
    sid: StateId,
    (p_idx, q_idx, act_idx): (usize, Option<usize>, usize),
) -> Result<bool, Error> {
    let Some(p_res) = compiled.evaluate_state_predicate_atom(p_idx, &node.state) else {
        return Ok(false);
    };
    let p_holds = p_res.map_err(|err| Error::StateLabel(sid, err))?;
    if let Some(q) = q_idx {
        let Some(q_res) = compiled.evaluate_state_predicate_atom(q, &node.state) else {
            return Ok(false);
        };
        let q_holds = q_res.map_err(|err| Error::StateLabel(sid, err))?;
        if q_holds == p_holds {
            return Ok(false);
        }
    }
    if !p_holds {
        return Ok(true);
    }
    let witness = compiled
        .evaluate_fairness_witness(act_idx, &node.state)
        .map_err(|err| Error::StateLabel(sid, err))?;
    let AngleWitness::Unique(target) = witness else {
        return Ok(false);
    };
    Ok(match q_idx {
        None => matches!(
            compiled.evaluate_state_predicate_atom(p_idx, &target),
            Some(Ok(false))
        ),
        Some(q) => matches!(
            compiled.evaluate_state_predicate_atom(q, &target),
            Some(Ok(true))
        ),
    })
}

fn stream_edgeless_clause(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source: &ConcreteGraph,
    p_idx: usize,
    q_idx: Option<usize>,
    act_idx: usize,
    workers: usize,
) -> Result<bool, Error> {
    let check_chunk =
        |start: usize, chunk: &[diodor_search::Node<State, Action>]| -> Result<bool, Error> {
            for (offset, node) in chunk.iter().enumerate() {
                let sid = StateId(u64::try_from(start + offset).unwrap_or(u64::MAX));
                if !check_edgeless_node(compiled, node, sid, (p_idx, q_idx, act_idx))? {
                    return Ok(false);
                }
            }
            Ok(true)
        };
    if workers <= 1 || source.states.len() < 1024 {
        return check_chunk(0, &source.states);
    }
    let chunk_size = source.states.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = source
            .states
            .chunks(chunk_size)
            .enumerate()
            .map(|(idx, chunk)| {
                let start = idx * chunk_size;
                scope.spawn(move || check_chunk(start, chunk))
            })
            .collect();
        for handle in handles {
            let ok = handle
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload))?;
            if !ok {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

fn collect_edgeless_goals(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
) -> Option<Vec<(usize, Option<usize>)>> {
    let atom_index = |id| compiled.state_atoms().iter().position(|atom| atom.id == id);
    let mut goals = Vec::new();
    for property in compiled.properties() {
        if property.class != PropertyClass::ProperTemporal {
            continue;
        }
        match leads_to_shape(&compiled.goal(property))? {
            LeadsToShape::NotSelf(p_id) => goals.push((atom_index(p_id)?, None)),
            LeadsToShape::Pair(p_id, q_id) => {
                goals.push((atom_index(p_id)?, Some(atom_index(q_id)?)));
            }
        }
    }
    (!goals.is_empty()).then_some(goals)
}

fn cli_limits() -> Limits {
    let defaults = Limits::default();
    Limits {
        max_allocated_bytes: defaults.max_allocated_bytes.saturating_mul(4),
        ..defaults
    }
}

/// Incremental cache of labeled temporal states, pre-hashed fairness witnesses,
/// and extensional target-state hashes reused across periodic prefix checks and
/// the final complete-graph check.
#[derive(Default)]
pub(crate) struct TemporalStateCache {
    states: Vec<diodor_temporal::State>,
    witnesses: Vec<Vec<HashedWitness>>,
    state_hashes: Vec<Option<u64>>,
}

impl TemporalStateCache {
    pub(crate) const fn new() -> Self {
        Self {
            states: Vec::new(),
            witnesses: Vec::new(),
            state_hashes: Vec::new(),
        }
    }

    fn extend_to(
        &mut self,
        compiled: &CompiledTemporal<'_, '_, '_, '_>,
        source_states: &[diodor_search::Node<State, Action>],
        steps: &[diodor_search::Edge<State, Action>],
        workers: usize,
    ) -> Result<(), Error> {
        let start = self.states.len();
        if start >= source_states.len() {
            return Ok(());
        }
        let delta = source_states.len() - start;
        self.states
            .try_reserve(delta)
            .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
        self.witnesses
            .try_reserve(delta)
            .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
        self.state_hashes
            .try_reserve(delta)
            .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
        let bfs_witnesses = build_bfs_fairness_table(compiled, start, source_states.len(), steps);
        let base_hashes_len = self.state_hashes.len();
        compute_state_hashes_range(&source_states[start..], &mut self.state_hashes, workers);
        let state_hashes_snapshot = &self.state_hashes[..];
        let mut new_states = Vec::new();
        let mut new_witnesses = Vec::new();
        new_states
            .try_reserve(delta)
            .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
        new_witnesses
            .try_reserve(delta)
            .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
        label_states_range(
            compiled,
            source_states,
            start,
            (bfs_witnesses.as_ref(), state_hashes_snapshot),
            (&mut new_states, &mut new_witnesses),
            workers,
        )
        .inspect_err(|_| {
            self.state_hashes.truncate(base_hashes_len);
        })?;
        self.states.extend(new_states);
        self.witnesses.extend(new_witnesses);
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn check_with_workers<'m>(
    compiled: &CompiledTemporal<'m, '_, '_, '_>,
    source: &ConcreteGraph,
    workers: usize,
) -> Result<Option<(&'m str, Lasso)>, Error> {
    check_with_workers_cached(compiled, source, workers, None)
}

pub(crate) fn check_with_workers_cached<'m>(
    compiled: &CompiledTemporal<'m, '_, '_, '_>,
    source: &ConcreteGraph,
    workers: usize,
    cache: Option<TemporalStateCache>,
) -> Result<Option<(&'m str, Lasso)>, Error> {
    let workers = workers.max(1);
    let steps = source.edges.as_ref().ok_or(Error::MissingEdges)?;
    let limits = cli_limits();
    let mut cache = cache.unwrap_or_default();
    if cache.states.len() > source.states.len() {
        cache = TemporalStateCache::new();
    }
    cache.extend_to(compiled, &source.states, steps, workers)?;
    let TemporalStateCache {
        states,
        witnesses,
        state_hashes,
    } = cache;
    if try_fast_leads_to_not_self(compiled, steps, &states, &witnesses, workers) {
        return Ok(None);
    }
    let graph = build_labeled_graph(
        compiled,
        &source.states,
        steps,
        (states, witnesses, state_hashes),
        limits,
        workers,
    )?;
    check_properties(&graph, compiled, limits, workers)
}

/// Check temporal properties on the induced subgraph of fully-expanded BFS
/// states `expanded_states` (`0..expanded_states.len()`), keeping only edges
/// whose endpoints both lie in `0..expanded_states.len()` and preserving their
/// original indices in `all_edges` as [`EdgeId`]s so witness rendering matches
/// `all_edges`.
///
/// Reuses and extends `cache` incrementally so states labeled in earlier
/// checkpoints (and the final check) are never re-labeled.
pub(crate) fn check_prefix_with_workers<'m>(
    compiled: &CompiledTemporal<'m, '_, '_, '_>,
    expanded_states: &[diodor_search::Node<State, Action>],
    all_edges: &[diodor_search::Edge<State, Action>],
    workers: usize,
    cache: &mut TemporalStateCache,
) -> Result<Option<(&'m str, Lasso)>, Error> {
    if expanded_states.is_empty() {
        return Ok(None);
    }
    let workers = workers.max(1);
    let limits = cli_limits();
    cache.extend_to(compiled, expanded_states, all_edges, workers)?;
    let states = cache.states[..expanded_states.len()].to_vec();
    let witnesses = &cache.witnesses[..expanded_states.len()];
    let state_hashes = &cache.state_hashes[..expanded_states.len()];
    let kept: Vec<(usize, &diodor_search::Edge<State, Action>)> = all_edges
        .iter()
        .enumerate()
        .filter(|(_, edge)| {
            edge.from.index() < expanded_states.len() && edge.to.index() < expanded_states.len()
        })
        .collect();
    let edge_count = kept
        .len()
        .checked_add(expanded_states.len())
        .ok_or(diodor_temporal::Error::GraphSizeOverflow)?;
    let initial_count = expanded_states
        .iter()
        .take_while(|node| node.depth == 1)
        .count();
    let mut initial = reserved(initial_count)?;
    for index in 0..initial_count {
        initial.push(StateId(graph_index(index)?));
    }
    let mut edges = reserved(edge_count)?;
    label_prefix_edges(
        compiled,
        expanded_states,
        &kept,
        (witnesses, state_hashes),
        (all_edges.len(), workers),
        &mut edges,
    )?;
    let graph = Graph::new_with_limits(
        GraphInput {
            completeness: Completeness::Complete,
            initial,
            state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
            edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
            actions: compiled
                .fairness_inputs()
                .iter()
                .map(|input| input.id)
                .collect(),
            states,
            edges,
        },
        limits,
    )?;
    check_properties(&graph, compiled, limits, workers)
}

fn label_prefix_step_chunk(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    expanded_states: &[diodor_search::Node<State, Action>],
    kept: &[(usize, &diodor_search::Edge<State, Action>)],
    (witnesses, state_hashes): (&[Vec<HashedWitness>], &[Option<u64>]),
    edges: &mut Vec<Edge>,
) -> Result<(), Error> {
    for &(orig_idx, step) in kept {
        let from = step.from.index();
        let to = step.to.index();
        let id = EdgeId(graph_index(orig_idx)?);
        edges.push(
            compiled
                .evaluate_edge_with_hashed_witnesses(
                    id,
                    (
                        StateId(graph_index(from)?),
                        StateId(graph_index(to)?),
                        EdgeKind::Step,
                    ),
                    (&expanded_states[from].state, &step.target),
                    state_hashes[to],
                    &witnesses[from],
                )
                .map_err(|error| Error::EdgeLabel(id, error))?,
        );
    }
    Ok(())
}

fn label_prefix_edges(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    expanded_states: &[diodor_search::Node<State, Action>],
    kept: &[(usize, &diodor_search::Edge<State, Action>)],
    (witnesses, state_hashes): (&[Vec<HashedWitness>], &[Option<u64>]),
    (stutter_offset, workers): (usize, usize),
    edges: &mut Vec<Edge>,
) -> Result<(), Error> {
    if workers <= 1 || kept.len() < 2048 {
        label_prefix_step_chunk(
            compiled,
            expanded_states,
            kept,
            (witnesses, state_hashes),
            edges,
        )?;
        return label_stutter_chunk(
            compiled,
            expanded_states,
            witnesses,
            0,
            stutter_offset,
            edges,
        );
    }
    let step_chunk = kept.len().div_ceil(workers);
    let step_results: Vec<Result<Vec<Edge>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = kept
            .chunks(step_chunk)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    label_prefix_step_chunk(
                        compiled,
                        expanded_states,
                        chunk,
                        (witnesses, state_hashes),
                        &mut out,
                    )?;
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for chunk in step_results {
        edges.extend(chunk?);
    }
    label_stutters_parallel(
        compiled,
        expanded_states,
        witnesses,
        stutter_offset,
        workers,
        edges,
    )
}

fn label_stutters_parallel(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    witnesses: &[Vec<HashedWitness>],
    base_id: usize,
    workers: usize,
    edges: &mut Vec<Edge>,
) -> Result<(), Error> {
    let stutter_chunk = source_states.len().div_ceil(workers);
    let stutter_results: Vec<Result<Vec<Edge>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = source_states
            .chunks(stutter_chunk)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let start = chunk_idx * stutter_chunk;
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    label_stutter_chunk(compiled, chunk, witnesses, start, base_id, &mut out)?;
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for chunk in stutter_results {
        edges.extend(chunk?);
    }
    Ok(())
}

fn check_properties<'m>(
    graph: &Graph,
    compiled: &CompiledTemporal<'m, '_, '_, '_>,
    limits: Limits,
    workers: usize,
) -> Result<Option<(&'m str, Lasso)>, Error> {
    let fairness = compiled.fairness();
    let has_spec_assumptions = !compiled.assumptions().is_empty();
    for property in compiled.properties() {
        if property.class != PropertyClass::ProperTemporal {
            continue;
        }
        let goal = compiled.goal(property);
        if let Verdict::Violated(lasso) = check_goal_with_workers(
            graph,
            &goal,
            fairness,
            limits,
            has_spec_assumptions,
            workers,
        )? {
            return Ok(Some((&property.selection.configured_name.value, lasso)));
        }
    }
    Ok(None)
}

enum LeadsToShape {
    NotSelf(diodor_temporal::StateAtomId),
    Pair(diodor_temporal::StateAtomId, diodor_temporal::StateAtomId),
}

fn leads_to_shape(mut formula: &Formula) -> Option<LeadsToShape> {
    while let Formula::Implies(_, consequent) = formula {
        formula = consequent;
    }
    let Formula::LeadsTo(lhs, rhs) = formula else {
        return None;
    };
    let Formula::State(p_id) = lhs.as_ref() else {
        return None;
    };
    match rhs.as_ref() {
        Formula::Not(inner) => match inner.as_ref() {
            Formula::State(q_id) if q_id == p_id => Some(LeadsToShape::NotSelf(*p_id)),
            _ => None,
        },
        Formula::State(q_id) => Some(LeadsToShape::Pair(*p_id, *q_id)),
        _ => None,
    }
}

fn try_fast_leads_to_not_self(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    steps: &[diodor_search::Edge<State, Action>],
    states: &[diodor_temporal::State],
    witnesses: &[Vec<HashedWitness>],
    workers: usize,
) -> bool {
    if !compiled.edge_atoms().is_empty() || compiled.fairness().is_empty() {
        return false;
    }
    if !witnesses
        .iter()
        .all(|row| row.iter().all(|w| !matches!(w, HashedWitness::Enabled)))
    {
        return false;
    }
    let Some(required_atoms) = collect_leads_to_not_self_atoms(compiled, states) else {
        return false;
    };
    required_atoms.into_iter().all(|atom_idx| {
        compiled.fairness().iter().any(|&clause| {
            let (Fairness::Weak(action_id) | Fairness::Strong(action_id)) = clause;
            let Some(act_idx) = compiled
                .fairness_inputs()
                .iter()
                .position(|input| input.id == action_id)
            else {
                return false;
            };
            let always_enabled = states
                .iter()
                .enumerate()
                .filter(|(_, state)| state.atoms[atom_idx])
                .all(|(idx, state)| {
                    state.enabled[act_idx]
                        && matches!(witnesses[idx][act_idx], HashedWitness::Unique { .. })
                });
            always_enabled
                && steps_clear_atom(
                    compiled, steps, states, witnesses, atom_idx, act_idx, workers,
                )
        })
    })
}

fn collect_leads_to_not_self_atoms(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    states: &[diodor_temporal::State],
) -> Option<Vec<usize>> {
    let atom_index = |id| compiled.state_atoms().iter().position(|atom| atom.id == id);
    let mut required_atoms = Vec::new();
    for property in compiled.properties() {
        if property.class != PropertyClass::ProperTemporal {
            continue;
        }
        let goal = compiled.goal(property);
        let atom_idx = match leads_to_shape(&goal) {
            Some(LeadsToShape::NotSelf(p_id)) => atom_index(p_id)?,
            Some(LeadsToShape::Pair(p_id, q_id)) => {
                let (p_idx, q_idx) = (atom_index(p_id)?, atom_index(q_id)?);
                if !states
                    .iter()
                    .all(|state| state.atoms[q_idx] != state.atoms[p_idx])
                {
                    return None;
                }
                p_idx
            }
            None => return None,
        };
        required_atoms.push(atom_idx);
    }
    (!required_atoms.is_empty()).then_some(required_atoms)
}

fn steps_clear_atom(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    steps: &[diodor_search::Edge<State, Action>],
    states: &[diodor_temporal::State],
    witnesses: &[Vec<HashedWitness>],
    atom_idx: usize,
    act_idx: usize,
    workers: usize,
) -> bool {
    let check_chunk = |chunk: &[diodor_search::Edge<State, Action>]| -> bool {
        for step in chunk {
            let from = step.from.index();
            let to = step.to.index();
            if from == to || !states[from].atoms[atom_idx] || !states[to].atoms[atom_idx] {
                continue;
            }
            let HashedWitness::Unique { target, .. } = &witnesses[from][act_idx] else {
                return false;
            };
            match compiled.matches_unique_target(&step.target, target) {
                Ok(false) => {}
                Ok(true) | Err(_) => return false,
            }
        }
        true
    };
    if workers <= 1 || steps.len() < 4096 {
        return check_chunk(steps);
    }
    let chunk_size = steps.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = steps
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || check_chunk(chunk)))
            .collect();
        handles.into_iter().all(|handle| {
            handle
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
        })
    })
}

const fn limits_allow_conjunction_split(limits: Limits) -> bool {
    matches!(
        limits,
        Limits {
            deadline: None,
            max_formula_nodes: usize::MAX,
            max_product_states: usize::MAX,
            max_product_edges: usize::MAX,
            max_work: usize::MAX,
            max_witness_edges: usize::MAX,
            ..
        }
    )
}

fn split_temporal_conjunction(
    goal: &Formula,
    has_spec_assumptions: bool,
) -> Option<(Option<&Formula>, &[Formula])> {
    let (antecedent, parts) = match (has_spec_assumptions, goal) {
        (false, Formula::And(parts)) => (None, parts.as_slice()),
        // CompiledTemporal::goal supplies this outer implication when the
        // specification has residual assumptions.
        (true, Formula::Implies(antecedent, consequent)) => {
            let Formula::And(parts) = consequent.as_ref() else {
                return None;
            };
            (Some(antecedent.as_ref()), parts.as_slice())
        }
        _ => return None,
    };
    (parts.len() >= 2 && parts.iter().all(has_temporal_operator)).then_some((antecedent, parts))
}

#[cfg(test)]
fn check_goal(
    graph: &Graph,
    goal: &Formula,
    fairness: &[Fairness],
    limits: Limits,
    has_spec_assumptions: bool,
) -> Result<Verdict, Error> {
    check_goal_with_workers(graph, goal, fairness, limits, has_spec_assumptions, 1)
}

fn check_goal_with_workers(
    graph: &Graph,
    goal: &Formula,
    fairness: &[Fairness],
    limits: Limits,
    has_spec_assumptions: bool,
    workers: usize,
) -> Result<Verdict, Error> {
    let verdict = if workers > 1
        && limits_allow_conjunction_split(limits)
        && let Some((antecedent, parts)) = split_temporal_conjunction(goal, has_spec_assumptions)
    {
        match check_conjunction_parallel(graph, antecedent, parts, fairness, limits, workers) {
            Err(diodor_temporal::Error::LimitExceeded(Resource::Memory)) => {
                retry_conjunction(graph, goal, fairness, limits, has_spec_assumptions)?
            }
            result => result?,
        }
    } else {
        match diodor_temporal::check(graph, goal, fairness, limits) {
            Err(diodor_temporal::Error::LimitExceeded(Resource::Memory))
                if limits_allow_conjunction_split(limits) =>
            {
                retry_conjunction(graph, goal, fairness, limits, has_spec_assumptions)?
            }
            result => result?,
        }
    };
    if let Verdict::Violated(lasso) = &verdict
        && !diodor_temporal::verify_lasso(graph, goal, fairness, lasso, limits)?.is_counterexample()
    {
        return Err(Error::InvalidWitness);
    }
    Ok(verdict)
}

fn check_conjunction_parallel(
    graph: &Graph,
    antecedent: Option<&Formula>,
    parts: &[Formula],
    fairness: &[Fairness],
    limits: Limits,
    workers: usize,
) -> Result<Verdict, diodor_temporal::Error> {
    let threads = workers.min(parts.len());
    let chunk_size = parts.len().div_ceil(threads);
    let results: Vec<Result<Verdict, diodor_temporal::Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = parts
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    for part in chunk {
                        let wrapped = antecedent.map(|spec| {
                            Formula::Implies(Box::new(spec.clone()), Box::new(part.clone()))
                        });
                        if let verdict @ Verdict::Violated(_) = diodor_temporal::check(
                            graph,
                            wrapped.as_ref().unwrap_or(part),
                            fairness,
                            limits,
                        )? {
                            return Ok(verdict);
                        }
                    }
                    Ok(Verdict::Holds)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for result in results {
        if let verdict @ Verdict::Violated(_) = result? {
            return Ok(verdict);
        }
    }
    Ok(Verdict::Holds)
}

fn retry_conjunction(
    graph: &Graph,
    goal: &Formula,
    fairness: &[Fairness],
    limits: Limits,
    has_spec_assumptions: bool,
) -> Result<Verdict, diodor_temporal::Error> {
    let memory = diodor_temporal::Error::LimitExceeded(Resource::Memory);
    let Some((antecedent, parts)) = split_temporal_conjunction(goal, has_spec_assumptions) else {
        return Err(memory);
    };
    // A fair violation of any conjunct violates the whole goal. Keep one
    // product live at a time, with the original per-call allocation ceiling.
    for part in parts {
        let wrapped =
            antecedent.map(|spec| Formula::Implies(Box::new(spec.clone()), Box::new(part.clone())));
        if let verdict @ Verdict::Violated(_) =
            diodor_temporal::check(graph, wrapped.as_ref().unwrap_or(part), fairness, limits)?
        {
            return Ok(verdict);
        }
    }
    Ok(Verdict::Holds)
}

fn has_temporal_operator(formula: &Formula) -> bool {
    match formula {
        Formula::Always(_) | Formula::Eventually(_) | Formula::LeadsTo(..) => true,
        Formula::And(parts) | Formula::Or(parts) => parts.iter().any(has_temporal_operator),
        Formula::Not(part) => has_temporal_operator(part),
        Formula::Implies(left, right) => {
            has_temporal_operator(left) || has_temporal_operator(right)
        }
        Formula::True | Formula::False | Formula::State(_) | Formula::Edge(_) => false,
    }
}

#[cfg(test)]
fn labeled_graph(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source: &ConcreteGraph,
    limits: Limits,
    workers: usize,
) -> Result<Graph, Error> {
    let steps = source.edges.as_ref().ok_or(Error::MissingEdges)?;
    let mut cache = TemporalStateCache::new();
    cache.extend_to(compiled, &source.states, steps, workers)?;
    build_labeled_graph(
        compiled,
        &source.states,
        steps,
        (cache.states, cache.witnesses, cache.state_hashes),
        limits,
        workers,
    )
}

fn build_labeled_graph(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    steps: &[diodor_search::Edge<State, Action>],
    (states, witnesses, state_hashes): (
        Vec<diodor_temporal::State>,
        Vec<Vec<HashedWitness>>,
        Vec<Option<u64>>,
    ),
    limits: Limits,
    workers: usize,
) -> Result<Graph, Error> {
    let edge_count = steps
        .len()
        .checked_add(source_states.len())
        .ok_or(diodor_temporal::Error::GraphSizeOverflow)?;
    let initial_count = source_states
        .iter()
        .take_while(|node| node.depth == 1)
        .count();
    // Reserve the large frontend tables before evaluating labels. The kernel
    // separately budgets packing and checking, including its product graph.
    let mut initial = reserved(initial_count)?;
    for index in 0..initial_count {
        initial.push(StateId(graph_index(index)?));
    }
    let mut edges = reserved(edge_count)?;
    label_edges(
        compiled,
        source_states,
        steps,
        (&witnesses, &state_hashes),
        &mut edges,
        workers,
    )?;
    drop(witnesses);
    drop(state_hashes);
    Ok(Graph::new_with_limits(
        GraphInput {
            completeness: Completeness::Complete,
            initial,
            state_atoms: compiled.state_atoms().iter().map(|atom| atom.id).collect(),
            edge_atoms: compiled.edge_atoms().iter().map(|atom| atom.id).collect(),
            actions: compiled
                .fairness_inputs()
                .iter()
                .map(|input| input.id)
                .collect(),
            states,
            edges,
        },
        limits,
    )?)
}

type StateChunkResult = Result<(Vec<diodor_temporal::State>, Vec<Vec<HashedWitness>>), Error>;

const BFS_SMALL_WITNESS_CAP: usize = 4;

#[derive(Clone)]
enum BfsWitnessAcc {
    Unmatched,
    Empty,
    One(usize, Option<State>),
    Small(Vec<(usize, Option<State>)>),
    Overflow,
}

impl BfsWitnessAcc {
    fn push(&mut self, to: usize, target: Option<&State>) {
        match self {
            Self::Unmatched | Self::Overflow => {}
            Self::Empty => *self = Self::One(to, target.cloned()),
            Self::One(first_to, first_target) => {
                if *first_to == to {
                    return;
                }
                let mut targets = Vec::with_capacity(BFS_SMALL_WITNESS_CAP);
                targets.push((*first_to, first_target.clone()));
                targets.push((to, target.cloned()));
                *self = Self::Small(targets);
            }
            Self::Small(targets) => {
                if targets.iter().any(|(id, _)| *id == to) {
                    return;
                }
                if targets.len() >= BFS_SMALL_WITNESS_CAP {
                    *self = Self::Overflow;
                } else {
                    targets.push((to, target.cloned()));
                }
            }
        }
    }

    fn to_hashed_witness(
        &self,
        source_states: &[diodor_search::Node<State, Action>],
        state_hashes: &[Option<u64>],
    ) -> Option<HashedWitness> {
        let resolve = |to: usize, fallback: &Option<State>| -> Option<(State, Option<u64>)> {
            if let Some(node) = source_states.get(to) {
                Some((
                    (*node.state).clone(),
                    state_hashes.get(to).copied().flatten(),
                ))
            } else {
                let target = fallback.as_ref()?.clone();
                let hash = hash_frame(&target);
                Some((target, hash))
            }
        };
        match self {
            Self::Unmatched => None,
            Self::Empty => Some(HashedWitness::Disabled),
            Self::One(to, fallback) => {
                let (target, hash) = resolve(*to, fallback)?;
                Some(HashedWitness::Unique { target, hash })
            }
            Self::Small(targets) => Some(HashedWitness::Small(
                targets
                    .iter()
                    .map(|(to, fallback)| resolve(*to, fallback))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Overflow => Some(HashedWitness::Enabled),
        }
    }
}

struct BfsFairnessTable {
    fairness_len: usize,
    base_state: usize,
    flat: Vec<BfsWitnessAcc>,
}

impl BfsFairnessTable {
    fn row(&self, state_index: usize) -> &[BfsWitnessAcc] {
        let offset = (state_index - self.base_state) * self.fairness_len;
        &self.flat[offset..offset + self.fairness_len]
    }
}

fn build_bfs_fairness_table(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    start: usize,
    end: usize,
    steps: &[diodor_search::Edge<State, Action>],
) -> Option<BfsFairnessTable> {
    let ordinals = compiled.fairness_next_ordinals();
    let max_ord = ordinals.iter().flatten().map(|&(ord, _)| ord).max()?;
    let fairness_len = ordinals.len();
    let state_count = end.saturating_sub(start);
    if state_count == 0 || fairness_len == 0 {
        return None;
    }
    let mut ord_to_fair: Vec<Vec<(usize, diodor_syntax::Span)>> = vec![Vec::new(); max_ord + 1];
    for (fair_idx, slot) in ordinals.iter().enumerate() {
        if let Some((ord, span)) = *slot {
            ord_to_fair[ord].push((fair_idx, span));
        }
    }
    let mut flat = Vec::with_capacity(state_count.saturating_mul(fairness_len));
    for _ in 0..state_count {
        for slot in ordinals {
            flat.push(if slot.is_some() {
                BfsWitnessAcc::Empty
            } else {
                BfsWitnessAcc::Unmatched
            });
        }
    }
    for step in steps {
        let from = step.from.index();
        if from < start || from >= end {
            continue;
        }
        let to = step.to.index();
        if from == to {
            continue;
        }
        let Some(entries) = ord_to_fair.get(step.action.ordinal) else {
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        let row_base = (from - start) * fairness_len;
        let fallback_target = (to >= end).then_some(step.target.as_ref());
        for &(fair_idx, expected_span) in entries {
            if step.action.span == expected_span {
                flat[row_base + fair_idx].push(to, fallback_target);
            }
        }
    }
    Some(BfsFairnessTable {
        fairness_len,
        base_state: start,
        flat,
    })
}

fn compute_state_hashes_range(
    slice: &[diodor_search::Node<State, Action>],
    out: &mut Vec<Option<u64>>,
    workers: usize,
) {
    if workers <= 1 || slice.len() < 1024 {
        out.extend(slice.iter().map(|node| hash_frame(&node.state)));
        return;
    }
    let chunk_size = slice.len().div_ceil(workers);
    let results: Vec<Vec<Option<u64>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = slice
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|node| hash_frame(&node.state))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for chunk in results {
        out.extend(chunk);
    }
}

fn label_states_chunk(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    chunk: &[diodor_search::Node<State, Action>],
    start: usize,
    (bfs_witnesses, state_hashes): (Option<&BfsFairnessTable>, &[Option<u64>]),
    (states, witnesses): (
        &mut Vec<diodor_temporal::State>,
        &mut Vec<Vec<HashedWitness>>,
    ),
) -> Result<(), Error> {
    let mut prefilled_buf: Vec<Option<HashedWitness>> = Vec::new();
    for (offset, node) in chunk.iter().enumerate() {
        let state_index = start + offset;
        let id = StateId(graph_index(state_index)?);
        let (state, hashed_witnesses) = if let Some(table) = bfs_witnesses {
            prefilled_buf.clear();
            prefilled_buf.extend(
                table
                    .row(state_index)
                    .iter()
                    .map(|acc| acc.to_hashed_witness(source_states, state_hashes)),
            );
            diodor_eval::vm::with_action_prop_memo_epochs(None, || {
                compiled
                    .evaluate_state_with_prefilled_hashed_witnesses(id, &node.state, &prefilled_buf)
                    .map_err(|error| Error::StateLabel(id, error))
            })?
        } else {
            let (state, state_witnesses) =
                diodor_eval::vm::with_action_prop_memo_epochs(None, || {
                    compiled
                        .evaluate_state_with_witnesses(id, &node.state)
                        .map_err(|error| Error::StateLabel(id, error))
                })?;
            let hashed = state_witnesses
                .into_iter()
                .map(HashedWitness::from_angle)
                .collect();
            (state, hashed)
        };
        states.push(state);
        witnesses.push(hashed_witnesses);
    }
    Ok(())
}

fn label_states_range(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    base_index: usize,
    (bfs_witnesses, state_hashes): (Option<&BfsFairnessTable>, &[Option<u64>]),
    (states, witnesses): (
        &mut Vec<diodor_temporal::State>,
        &mut Vec<Vec<HashedWitness>>,
    ),
    workers: usize,
) -> Result<(), Error> {
    let slice = &source_states[base_index..];
    if workers <= 1 || slice.len() < 1024 {
        return label_states_chunk(
            compiled,
            source_states,
            slice,
            base_index,
            (bfs_witnesses, state_hashes),
            (states, witnesses),
        );
    }
    let chunk_size = slice.len().div_ceil(workers);
    let results: Vec<StateChunkResult> = std::thread::scope(|scope| {
        let handles: Vec<_> = slice
            .chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let start = base_index + chunk_idx * chunk_size;
                scope.spawn(move || {
                    let mut out_states = Vec::with_capacity(chunk.len());
                    let mut out_witnesses = Vec::with_capacity(chunk.len());
                    label_states_chunk(
                        compiled,
                        source_states,
                        chunk,
                        start,
                        (bfs_witnesses, state_hashes),
                        (&mut out_states, &mut out_witnesses),
                    )?;
                    Ok((out_states, out_witnesses))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for chunk in results {
        let (chunk_states, chunk_witnesses) = chunk?;
        states.extend(chunk_states);
        witnesses.extend(chunk_witnesses);
    }
    Ok(())
}

fn label_edges(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    steps: &[diodor_search::Edge<State, Action>],
    (witnesses, state_hashes): (&[Vec<HashedWitness>], &[Option<u64>]),
    edges: &mut Vec<Edge>,
    workers: usize,
) -> Result<(), Error> {
    if workers <= 1 || steps.len() < 2048 {
        label_step_chunk(
            compiled,
            source_states,
            steps,
            (witnesses, state_hashes),
            0,
            edges,
        )?;
        label_stutter_chunk(compiled, source_states, witnesses, 0, steps.len(), edges)?;
        return Ok(());
    }
    let step_chunk = steps.len().div_ceil(workers);
    let step_results: Vec<Result<Vec<Edge>, Error>> = std::thread::scope(|scope| {
        let handles: Vec<_> = steps
            .chunks(step_chunk)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let start = chunk_idx * step_chunk;
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    label_step_chunk(
                        compiled,
                        source_states,
                        chunk,
                        (witnesses, state_hashes),
                        start,
                        &mut out,
                    )?;
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
            .collect()
    });
    for chunk in step_results {
        edges.extend(chunk?);
    }
    label_stutters_parallel(
        compiled,
        source_states,
        witnesses,
        steps.len(),
        workers,
        edges,
    )
}

fn label_step_chunk(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    source_states: &[diodor_search::Node<State, Action>],
    chunk: &[diodor_search::Edge<State, Action>],
    (witnesses, state_hashes): (&[Vec<HashedWitness>], &[Option<u64>]),
    start: usize,
    out: &mut Vec<Edge>,
) -> Result<(), Error> {
    for (offset, step) in chunk.iter().enumerate() {
        let from = step.from.index();
        let to = step.to.index();
        let id = EdgeId(graph_index(start + offset)?);
        out.push(
            compiled
                .evaluate_edge_with_hashed_witnesses(
                    id,
                    (
                        StateId(graph_index(from)?),
                        StateId(graph_index(to)?),
                        EdgeKind::Step,
                    ),
                    (&source_states[from].state, &step.target),
                    state_hashes[to],
                    &witnesses[from],
                )
                .map_err(|error| Error::EdgeLabel(id, error))?,
        );
    }
    Ok(())
}

fn label_stutter_chunk(
    compiled: &CompiledTemporal<'_, '_, '_, '_>,
    chunk: &[diodor_search::Node<State, Action>],
    witnesses: &[Vec<HashedWitness>],
    start: usize,
    base_id: usize,
    out: &mut Vec<Edge>,
) -> Result<(), Error> {
    // TLC's liveness graph includes a stuttering edge at every admitted state.
    // IDs after the concrete edges identify these implicit edges in the trace.
    if compiled.edge_atoms().is_empty() {
        let taken_len = compiled.fairness_inputs().len();
        for offset in 0..chunk.len() {
            let index = start + offset;
            let state = StateId(graph_index(index)?);
            let id = EdgeId(graph_index(base_id + index)?);
            out.push(Edge {
                id,
                from: state,
                to: state,
                kind: EdgeKind::Stutter,
                atoms: Vec::new(),
                taken: vec![false; taken_len],
            });
        }
        return Ok(());
    }
    for (offset, node) in chunk.iter().enumerate() {
        let index = start + offset;
        let state = StateId(graph_index(index)?);
        let id = EdgeId(graph_index(base_id + index)?);
        out.push(
            compiled
                .evaluate_edge_with_hashed_witnesses(
                    id,
                    (state, state, EdgeKind::Stutter),
                    (&node.state, &node.state),
                    None,
                    &witnesses[index],
                )
                .map_err(|error| Error::EdgeLabel(id, error))?,
        );
    }
    Ok(())
}

fn graph_index(index: usize) -> Result<u64, diodor_temporal::Error> {
    u64::try_from(index).map_err(|_| diodor_temporal::Error::GraphSizeOverflow)
}

fn reserved<T>(capacity: usize) -> Result<Vec<T>, Error> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| diodor_temporal::Error::LimitExceeded(Resource::Memory))?;
    Ok(values)
}
