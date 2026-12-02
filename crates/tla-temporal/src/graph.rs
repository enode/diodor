use std::{collections::HashMap, hash::Hash, ops::Deref};

use crate::{
    ActionId, Completeness, Edge, EdgeAtomId, EdgeId, EdgeInfo, EdgeKind, Error, Fairness,
    GraphInput, Identifier, Label, Limits, StateAtomId, StateId,
    resource::{Budget, Buffer, Table},
};

#[derive(Debug)]
enum IdIndex<T> {
    Dense(usize),
    Map(HashMap<T, usize>),
}

enum IdIndexBuilder<'a, T> {
    Dense(usize),
    Map(Table<'a, T, usize>),
}

impl<T: Copy + Hash + Eq> IdIndexBuilder<'_, T> {
    fn get(&self, id: T, raw: u64) -> Option<usize> {
        match self {
            Self::Dense(len) => usize::try_from(raw).ok().filter(|&i| i < *len),
            Self::Map(map) => map.get(&id).copied(),
        }
    }

    fn finish(self) -> IdIndex<T> {
        match self {
            Self::Dense(len) => IdIndex::Dense(len),
            Self::Map(map) => IdIndex::Map(map.finish()),
        }
    }
}

impl<T: Copy + Hash + Eq> IdIndex<T> {
    fn get(&self, id: T, raw: u64) -> Option<usize> {
        match self {
            Self::Dense(len) => usize::try_from(raw).ok().filter(|&i| i < *len),
            Self::Map(map) => map.get(&id).copied(),
        }
    }
}

/// Validated admitted graph with dense internal indices, packed truth tables
/// and outgoing adjacency stored as offsets into a single edge-index array.
#[derive(Debug)]
pub struct Graph {
    pub(super) initial: Vec<usize>,
    pub(super) states: Vec<StateId>,
    pub(super) edges: Vec<ConcreteEdge>,
    state_atoms: HashMap<StateAtomId, usize>,
    edge_atoms: HashMap<EdgeAtomId, usize>,
    state_labels: Bits,
    edge_labels: Bits,
    enabled: Bits,
    taken: Bits,
    state_ids: IdIndex<StateId>,
    edge_ids: IdIndex<EdgeId>,
    actions: HashMap<ActionId, usize>,
    offsets: Vec<usize>,
    adjacency: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ConcreteEdge {
    pub(super) id: EdgeId,
    pub(super) from: usize,
    pub(super) to: usize,
    kind: EdgeKind,
}

pub(super) struct FairAction {
    pub(super) action: usize,
    pub(super) clause: Fairness,
}

impl FairAction {
    pub(super) const fn strong(&self) -> bool {
        matches!(self.clause, Fairness::Strong(_))
    }
}

impl Graph {
    /// Validate completeness, ID references, label widths and stutter shape.
    /// False values must be supplied explicitly. An action marked taken must
    /// be enabled at the source. Every concrete self-edge takes no fair action.
    ///
    /// # Errors
    ///
    /// Returns the validation and allocation errors described by
    /// [`Self::new_with_limits`], using the default limits.
    pub fn new(input: GraphInput) -> Result<Self, Error> {
        Self::new_with_limits(input, Limits::default())
    }

    /// Validate and pack the graph within the caller's conversion budget.
    ///
    /// # Errors
    ///
    /// Rejects partial graphs, duplicate IDs, unknown initial or endpoint IDs,
    /// incorrect label widths, stutters that change state or take an action,
    /// and steps that take an action on a self-edge or while disabled at the
    /// source. Returns an error if dimensions overflow, allocation fails, or
    /// the memory, deadline or work limit is exceeded.
    pub fn new_with_limits(input: GraphInput, limits: Limits) -> Result<Self, Error> {
        if input.completeness != Completeness::Complete {
            return Err(Error::PartialGraph);
        }
        let budget = Budget::new(limits)?;
        let state_atoms = index(
            input.state_atoms.iter().copied(),
            Identifier::StateAtom,
            &budget,
        )?;
        let edge_atoms = index(
            input.edge_atoms.iter().copied(),
            Identifier::EdgeAtom,
            &budget,
        )?;
        let actions = index(input.actions.iter().copied(), Identifier::Action, &budget)?;
        let state_ids = index_dense_or_map(
            input.states.iter().map(|s| s.id),
            |id| id.0,
            Identifier::State,
            &budget,
        )?;
        let edge_ids = index_dense_or_map(
            input.edges.iter().map(|e| e.id),
            |id| id.0,
            Identifier::Edge,
            &budget,
        )?;
        let state_at = |id: StateId| {
            state_ids
                .get(id, id.0)
                .ok_or(Error::Unknown(Identifier::State(id)))
        };
        let initial = collect_initial_states(input.initial, state_at, &budget)?;

        let PackedStates {
            states,
            state_labels,
            enabled,
        } = pack_states(input.states, state_atoms.len(), actions.len(), &budget)?;

        let packed = pack_edges(
            input.edges,
            &input.actions,
            edge_atoms.len(),
            states.len(),
            &enabled,
            state_at,
            &budget,
        )?;

        budget.check_deadline()?;
        Ok(Self {
            initial: initial.finish(),
            states: states.finish(),
            edges: packed.edges.finish(),
            state_atoms: state_atoms.finish(),
            edge_atoms: edge_atoms.finish(),
            state_labels: state_labels.finish(),
            edge_labels: packed.edge_labels.finish(),
            enabled: enabled.finish(),
            taken: packed.taken.finish(),
            state_ids: state_ids.finish(),
            edge_ids: edge_ids.finish(),
            actions: actions.finish(),
            offsets: packed.offsets.finish(),
            adjacency: packed.adjacency.finish(),
        })
    }

    /// Look up a concrete edge by its ID. Unknown IDs return `None`.
    #[must_use]
    pub fn edge(&self, id: EdgeId) -> Option<EdgeInfo> {
        let edge = self.edges[self.edge_ids.get(id, id.0)?];
        Some(EdgeInfo {
            id,
            from: self.states[edge.from],
            to: self.states[edge.to],
            kind: edge.kind,
        })
    }

    pub(super) fn state_atom_index(&self, id: StateAtomId) -> Result<usize, Error> {
        self.state_atoms
            .get(&id)
            .copied()
            .ok_or(Error::Unknown(Identifier::StateAtom(id)))
    }

    pub(super) fn edge_atom_index(&self, id: EdgeAtomId) -> Result<usize, Error> {
        self.edge_atoms
            .get(&id)
            .copied()
            .ok_or(Error::Unknown(Identifier::EdgeAtom(id)))
    }

    pub(super) fn state_index(&self, id: StateId) -> Result<usize, Error> {
        self.state_ids
            .get(id, id.0)
            .ok_or(Error::Unknown(Identifier::State(id)))
    }

    pub(super) fn edge_index(&self, id: EdgeId) -> Result<usize, Error> {
        self.edge_ids
            .get(id, id.0)
            .ok_or(Error::Unknown(Identifier::Edge(id)))
    }

    pub(super) fn state_label(&self, state: usize, atom: usize) -> bool {
        self.state_labels.get(state, atom)
    }

    pub(super) fn edge_label(&self, edge: usize, atom: usize) -> bool {
        self.edge_labels.get(edge, atom)
    }

    pub(super) fn action_enabled(&self, state: usize, action: usize) -> bool {
        self.enabled.get(state, action)
    }

    pub(super) fn action_taken(&self, edge: usize, action: usize) -> bool {
        self.taken.get(edge, action)
    }

    pub(super) fn outgoing(&self, state: usize) -> &[usize] {
        &self.adjacency[self.offsets[state]..self.offsets[state + 1]]
    }

    pub(super) fn resolve_fairness<'a>(
        &self,
        fairness: &[Fairness],
        budget: &'a Budget,
    ) -> Result<Buffer<'a, FairAction>, Error> {
        let mut resolved = Buffer::with_capacity(fairness.len(), budget)?;
        for &clause in fairness {
            budget.charge(1)?;
            let (Fairness::Weak(id) | Fairness::Strong(id)) = clause;
            let action = self
                .actions
                .get(&id)
                .copied()
                .ok_or(Error::Unknown(Identifier::Action(id)))?;
            resolved.push(FairAction { action, clause })?;
        }
        Ok(resolved)
    }
}

fn collect_initial_states(
    input_initial: Vec<StateId>,
    state_at: impl Fn(StateId) -> Result<usize, Error>,
    budget: &Budget,
) -> Result<Buffer<'_, usize>, Error> {
    let mut initial = Buffer::with_capacity(input_initial.len(), budget)?;
    for id in input_initial {
        budget.charge(1)?;
        initial.push(state_at(id)?)?;
    }
    initial.sort_unstable();
    initial.dedup();
    Ok(initial)
}

struct PackedStates<'a> {
    states: Buffer<'a, StateId>,
    state_labels: Bits<Buffer<'a, u64>>,
    enabled: Bits<Buffer<'a, u64>>,
}

fn pack_states(
    input_states: Vec<crate::State>,
    atom_count: usize,
    action_count: usize,
    budget: &Budget,
) -> Result<PackedStates<'_>, Error> {
    let mut state_labels = Bits::new(input_states.len(), atom_count, budget)?;
    let mut enabled = Bits::new(input_states.len(), action_count, budget)?;
    let mut states = Buffer::with_capacity(input_states.len(), budget)?;
    for (row, state) in input_states.into_iter().enumerate() {
        budget.charge(1)?;
        let owner = Identifier::State(state.id);
        state_labels.write(row, &state.atoms, owner, Label::Atoms, budget)?;
        enabled.write(row, &state.enabled, owner, Label::Enabled, budget)?;
        states.push(state.id)?;
    }
    Ok(PackedStates {
        states,
        state_labels,
        enabled,
    })
}

struct PackedEdges<'a> {
    edges: Buffer<'a, ConcreteEdge>,
    edge_labels: Bits<Buffer<'a, u64>>,
    taken: Bits<Buffer<'a, u64>>,
    offsets: Buffer<'a, usize>,
    adjacency: Buffer<'a, usize>,
}

fn pack_edges<'a>(
    input_edges: Vec<Edge>,
    actions: &[ActionId],
    label_width: usize,
    state_count: usize,
    enabled: &Bits<Buffer<'_, u64>>,
    state_at: impl Fn(StateId) -> Result<usize, Error>,
    budget: &'a Budget,
) -> Result<PackedEdges<'a>, Error> {
    let mut edge_labels = Bits::new(input_edges.len(), label_width, budget)?;
    let mut taken = Bits::new(input_edges.len(), actions.len(), budget)?;
    let mut edges = Buffer::with_capacity(input_edges.len(), budget)?;
    let offset_count = state_count.checked_add(1).ok_or(Error::GraphSizeOverflow)?;
    let mut offsets = Buffer::filled(offset_count, 0, budget)?;
    for (row, edge) in input_edges.into_iter().enumerate() {
        budget.charge(1)?;
        let from = state_at(edge.from)?;
        let to = state_at(edge.to)?;
        let owner = Identifier::Edge(edge.id);
        edge_labels.write(row, &edge.atoms, owner, Label::Atoms, budget)?;
        taken.write(row, &edge.taken, owner, Label::Taken, budget)?;
        validate_taking(&edge, from, to, actions, enabled, budget)?;
        offsets[from + 1] += 1;
        edges.push(ConcreteEdge {
            id: edge.id,
            from,
            to,
            kind: edge.kind,
        })?;
    }
    for i in 1..offsets.len() {
        budget.charge(1)?;
        offsets[i] += offsets[i - 1];
    }
    let mut adjacency = Buffer::filled(edges.len(), 0, budget)?;
    // Fill backwards by decrementing end offsets. A rotation then
    // restores the sentinel and leaves the original input order intact.
    for (edge, data) in edges.iter().enumerate().rev() {
        budget.charge(1)?;
        let end = &mut offsets[data.from + 1];
        *end -= 1;
        adjacency[*end] = edge;
    }
    offsets.rotate_left(1);
    offsets[state_count] = edges.len();

    Ok(PackedEdges {
        edges,
        edge_labels,
        taken,
        offsets,
        adjacency,
    })
}

fn validate_taking(
    edge: &Edge,
    from: usize,
    to: usize,
    actions: &[ActionId],
    enabled: &Bits<Buffer<'_, u64>>,
    budget: &Budget,
) -> Result<(), Error> {
    if edge.kind == EdgeKind::Stutter && from != to {
        return Err(Error::InvalidStutter(edge.id));
    }
    for (action, &is_taken) in edge.taken.iter().enumerate() {
        budget.charge(1)?;
        if !is_taken {
            continue;
        }
        if from == to {
            if edge.kind == EdgeKind::Stutter {
                return Err(Error::InvalidStutter(edge.id));
            }
            return Err(Error::TakingOnSelfEdge {
                edge: edge.id,
                action: actions[action],
            });
        }
        if !enabled.get(from, action) {
            return Err(Error::TakingDisabledAction {
                edge: edge.id,
                action: actions[action],
            });
        }
    }
    Ok(())
}

fn index_dense_or_map<T: Copy + Hash + Eq>(
    ids: impl ExactSizeIterator<Item = T> + Clone,
    raw: impl Fn(T) -> u64,
    name: impl Fn(T) -> Identifier,
    budget: &Budget,
) -> Result<IdIndexBuilder<'_, T>, Error> {
    let len = ids.len();
    let dense = ids
        .clone()
        .enumerate()
        .all(|(slot, id)| u64::try_from(slot).ok() == Some(raw(id)));
    if dense {
        budget.charge(len)?;
        return Ok(IdIndexBuilder::Dense(len));
    }
    Ok(IdIndexBuilder::Map(index(ids, name, budget)?))
}

fn index<T: Copy + Hash + Eq>(
    ids: impl ExactSizeIterator<Item = T>,
    name: impl Fn(T) -> Identifier,
    budget: &Budget,
) -> Result<Table<'_, T, usize>, Error> {
    let mut positions = Table::with_capacity(ids.len(), budget)?;
    for (slot, id) in ids.enumerate() {
        budget.charge(1)?;
        if positions.insert(id, slot)?.is_some() {
            return Err(Error::Duplicate(name(id)));
        }
    }
    Ok(positions)
}

#[derive(Debug)]
struct Bits<Words = Vec<u64>> {
    width: usize,
    words: Words,
}

impl<'a> Bits<Buffer<'a, u64>> {
    fn new(rows: usize, width: usize, budget: &'a Budget) -> Result<Self, Error> {
        let bits = rows.checked_mul(width).ok_or(Error::GraphSizeOverflow)?;
        Ok(Self {
            width,
            words: Buffer::filled(bits.div_ceil(64), 0, budget)?,
        })
    }

    fn write(
        &mut self,
        row: usize,
        labels: &[bool],
        owner: Identifier,
        label: Label,
        budget: &Budget,
    ) -> Result<(), Error> {
        if labels.len() != self.width {
            return Err(Error::LabelWidth {
                owner,
                label,
                expected: self.width,
                actual: labels.len(),
            });
        }
        for (column, &value) in labels.iter().enumerate() {
            budget.charge(1)?;
            if value {
                let bit = row * self.width + column;
                self.words[bit / 64] |= 1 << (bit % 64);
            }
        }
        Ok(())
    }

    fn finish(self) -> Bits {
        Bits {
            width: self.width,
            words: self.words.finish(),
        }
    }
}

impl<Words: Deref<Target = [u64]>> Bits<Words> {
    fn get(&self, row: usize, column: usize) -> bool {
        let bit = row * self.width + column;
        self.words[bit / 64] & (1 << (bit % 64)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_label_dimensions_cannot_wrap() {
        let budget = Budget::new(Limits::default()).unwrap();
        assert!(matches!(
            Bits::new(usize::MAX, 2, &budget),
            Err(Error::GraphSizeOverflow)
        ));
    }
}
