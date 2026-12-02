use crate::{
    Error, Graph, Limits, Resource,
    formula::Term,
    resource::{Budget, Buffer, Table},
};

type FormulaId = usize;
type ResidualId = usize;

#[derive(PartialEq, Eq, Hash)]
enum Nnf<'a> {
    Constant(bool),
    State(usize, bool),
    Edge(usize, bool),
    And(Buffer<'a, FormulaId>),
    Or(Buffer<'a, FormulaId>),
    Until(FormulaId, FormulaId),
    Release(FormulaId, FormulaId),
}

struct Interner<'a> {
    nodes: Buffer<'a, Nnf<'a>>,
    ids: Table<'a, Nnf<'a>, FormulaId>,
    until: Buffer<'a, FormulaId>,
}

impl<'a> Interner<'a> {
    fn intern(&mut self, node: Nnf<'a>, budget: &'a Budget) -> Result<FormulaId, Error> {
        if let Some(&id) = self.ids.get(&node) {
            return Ok(id);
        }
        let id = self.nodes.len();
        let copy = match &node {
            Nnf::Constant(value) => Nnf::Constant(*value),
            Nnf::State(atom, value) => Nnf::State(*atom, *value),
            Nnf::Edge(atom, value) => Nnf::Edge(*atom, *value),
            Nnf::And(children) => Nnf::And(Buffer::from_slice(children, budget)?),
            Nnf::Or(children) => Nnf::Or(Buffer::from_slice(children, budget)?),
            Nnf::Until(left, right) => {
                self.until.push(id)?;
                Nnf::Until(*left, *right)
            }
            Nnf::Release(left, right) => Nnf::Release(*left, *right),
        };
        self.nodes.push(copy)?;
        self.ids.insert(node, id)?;
        Ok(id)
    }
}

pub(super) struct Tableau<'a> {
    nodes: Buffer<'a, Nnf<'a>>,
    until: Buffer<'a, FormulaId>,
    root: FormulaId,
    has_edge_atoms: bool,
    used_state_atoms: Buffer<'a, usize>,
}

impl<'a> Tableau<'a> {
    pub(super) fn new(terms: &[Term], budget: &'a Budget) -> Result<Self, Error> {
        let negative = compute_polarities(terms, budget)?;
        let (nnf, root) = intern_nnf_nodes(terms, &negative, budget)?;
        let mut has_edge_atoms = false;
        let mut used_state_atoms = Buffer::new(budget);
        let mut seen_state_atoms = Table::new(budget);
        for node in nnf.nodes.iter() {
            match node {
                Nnf::Edge(_, _) => has_edge_atoms = true,
                Nnf::State(atom, _) if seen_state_atoms.insert(*atom, ())?.is_none() => {
                    used_state_atoms.push(*atom)?;
                }
                _ => {}
            }
        }
        drop(seen_state_atoms);
        Ok(Self {
            nodes: nnf.nodes,
            until: nnf.until,
            root,
            has_edge_atoms,
            used_state_atoms,
        })
    }

    // Expand one letter from a conjunction of residual formulas. A postponed
    // Until registers itself in the next residual. All other branches for that
    // Until either discharge it now or never require it at this position.
    fn successors(
        &self,
        residual: ResidualId,
        graph: &Graph,
        edge: usize,
        residuals: &mut Residuals<'a>,
        expansion: &mut Expansion<'a>,
        budget: &'a Budget,
    ) -> Result<(), Error> {
        let state = graph.edges[edge].from;
        let residual = &residuals.values[residual];
        budget.charge(residual.len())?;
        expansion.reset(budget);
        let mut first = expansion.branch(budget);
        first.pending.extend(residual.iter().copied())?;
        expansion.pending.push(first)?;
        while let Some(mut branch) = expansion.pending.pop() {
            budget.charge(1)?;
            if self.expand_letter_branch(&mut branch, graph, state, edge, expansion, budget)? {
                // Each temporal node is expanded once per branch. Only its
                // own deferral can put its ID into next, so next is a set.
                budget.charge(branch.next.len())?;
                branch.next.sort_unstable();
                let id = residuals.intern(&branch.next, budget)?;
                if expansion.unique.insert(id, ())?.is_none() {
                    expansion.results.push(id)?;
                }
            }
            expansion.recycle(branch);
        }
        Ok(())
    }

    fn expand_letter_branch(
        &self,
        branch: &mut Branch<'a>,
        graph: &Graph,
        state: usize,
        edge: usize,
        expansion: &mut Expansion<'a>,
        budget: &'a Budget,
    ) -> Result<bool, Error> {
        while let Some(id) = branch.pending.pop() {
            budget.charge(1)?;
            if branch.seen.insert(id, ())?.is_some() {
                continue;
            }
            match &self.nodes[id] {
                Nnf::Constant(true) => {}
                Nnf::Constant(false) => return Ok(false),
                Nnf::State(atom, expected) => {
                    if graph.state_label(state, *atom) != *expected {
                        return Ok(false);
                    }
                }
                Nnf::Edge(atom, expected) => {
                    if graph.edge_label(edge, *atom) != *expected {
                        return Ok(false);
                    }
                }
                Nnf::And(children) => {
                    budget.charge(children.len())?;
                    branch.pending.extend(children.iter().rev().copied())?;
                }
                Nnf::Or(children) => {
                    let Some((&first, alternatives)) = children.split_first() else {
                        return Ok(false);
                    };
                    for &child in alternatives.iter().rev() {
                        let mut alternative = expansion.copy(branch, budget)?;
                        alternative.pending.push(child)?;
                        expansion.pending.push(alternative)?;
                    }
                    branch.pending.push(first)?;
                }
                Nnf::Until(left, right) => {
                    let mut defer = expansion.copy(branch, budget)?;
                    defer.pending.push(*left)?;
                    defer.next.push(id)?;
                    expansion.pending.push(defer)?;
                    branch.pending.push(*right)?;
                }
                Nnf::Release(left, right) => {
                    branch.pending.push(*right)?;
                    let mut defer = expansion.copy(branch, budget)?;
                    defer.next.push(id)?;
                    expansion.pending.push(defer)?;
                    branch.pending.push(*left)?;
                }
            }
        }
        Ok(true)
    }

    fn state_atom_bits(&self, graph: &Graph, state: usize) -> u64 {
        let mut bits = 0_u64;
        for (i, &atom) in self.used_state_atoms.iter().enumerate() {
            if graph.state_label(state, atom) {
                bits |= 1_u64 << i;
            }
        }
        bits
    }

    fn push_next_residuals(
        from: usize,
        edges: &[usize],
        next_residuals: &[ResidualId],
        graph: &Graph,
        (builder, outgoing): (&mut ProductBuilder<'a>, &mut Buffer<'a, Transition>),
        (limits, budget): (Limits, &'a Budget),
    ) -> Result<(), Error> {
        for &edge in edges {
            budget.charge(1)?;
            let to_state = graph.edges[edge].to;
            for &next in next_residuals {
                if outgoing.len() == limits.max_product_edges {
                    return Err(Error::LimitExceeded(Resource::ProductEdges));
                }
                let to = builder.intern(to_state, next, Some((from, edge)), limits, budget)?;
                outgoing.push(Transition { to, edge })?;
            }
        }
        Ok(())
    }

    fn expand_edge_atoms(
        &self,
        (from, residual): (usize, ResidualId),
        edges: &[usize],
        graph: &Graph,
        (residuals, expansion): (&mut Residuals<'a>, &mut Expansion<'a>),
        (builder, outgoing): (&mut ProductBuilder<'a>, &mut Buffer<'a, Transition>),
        (limits, budget): (Limits, &'a Budget),
    ) -> Result<(), Error> {
        for &edge in edges {
            budget.charge(1)?;
            let to_state = graph.edges[edge].to;
            self.successors(residual, graph, edge, residuals, expansion, budget)?;
            for &next in expansion.results.iter() {
                if outgoing.len() == limits.max_product_edges {
                    return Err(Error::LimitExceeded(Resource::ProductEdges));
                }
                let to = builder.intern(to_state, next, Some((from, edge)), limits, budget)?;
                outgoing.push(Transition { to, edge })?;
            }
        }
        Ok(())
    }

    pub(super) fn explore(
        self,
        graph: &Graph,
        limits: Limits,
        budget: &'a Budget,
    ) -> Result<Product<'a>, Error> {
        let mut residuals = Residuals {
            values: Buffer::new(budget),
            ids: Table::new(budget),
        };
        let start = residuals.intern(&[self.root], budget)?;
        let mut builder = ProductBuilder {
            nodes: Buffer::new(budget),
            ids: Table::new(budget),
        };
        let mut outgoing = Buffer::new(budget);
        let mut expansion = Expansion::new(budget);
        let use_state_cache = !self.has_edge_atoms && self.used_state_atoms.len() <= 64;
        let mut state_cache = StateAtomCache {
            table: Table::new(budget),
            next: Buffer::new(budget),
        };
        for &initial in &graph.initial {
            builder.intern(initial, start, None, limits, budget)?;
        }
        let mut from = 0;
        while from < builder.nodes.len() {
            budget.charge(1)?;
            builder.nodes[from].outgoing_start = outgoing.len();
            let node = &builder.nodes[from];
            let (state, residual) = (node.state, node.residual);
            let edges = graph.outgoing(state);
            if self.has_edge_atoms {
                self.expand_edge_atoms(
                    (from, residual),
                    edges,
                    graph,
                    (&mut residuals, &mut expansion),
                    (&mut builder, &mut outgoing),
                    (limits, budget),
                )?;
            } else if let Some(&first_edge) = edges.first() {
                self.expand_state_atoms(
                    (from, state, residual, first_edge, use_state_cache),
                    (edges, graph),
                    &mut state_cache,
                    (&mut residuals, &mut expansion),
                    (&mut builder, &mut outgoing),
                    (limits, budget),
                )?;
            }
            from += 1;
        }
        drop((state_cache, builder.ids, residuals.ids));
        drop((expansion, self.nodes));

        let nodes = builder.nodes;
        let (incoming, incoming_offsets) = build_incoming_edges(&nodes, &outgoing, budget)?;

        Ok(Product {
            nodes,
            residuals: residuals.values,
            until: self.until,
            outgoing,
            incoming,
            incoming_offsets,
        })
    }

    fn expand_state_atoms(
        &self,
        (from, state, residual, first_edge, use_state_cache): (
            usize,
            usize,
            ResidualId,
            usize,
            bool,
        ),
        (edges, graph): (&[usize], &Graph),
        cache: &mut StateAtomCache<'a>,
        (residuals, expansion): (&mut Residuals<'a>, &mut Expansion<'a>),
        (builder, outgoing): (&mut ProductBuilder<'a>, &mut Buffer<'a, Transition>),
        (limits, budget): (Limits, &'a Budget),
    ) -> Result<(), Error> {
        if use_state_cache {
            let bits = self.state_atom_bits(graph, state);
            let range = if let Some(range) = cache.table.get(&(residual, bits)) {
                range.clone()
            } else {
                self.successors(residual, graph, first_edge, residuals, expansion, budget)?;
                let start_idx = cache.next.len();
                cache.next.extend(expansion.results.iter().copied())?;
                let range = start_idx..cache.next.len();
                cache.table.insert((residual, bits), range.clone())?;
                range
            };
            Self::push_next_residuals(
                from,
                edges,
                &cache.next[range],
                graph,
                (builder, outgoing),
                (limits, budget),
            )
        } else {
            self.successors(residual, graph, first_edge, residuals, expansion, budget)?;
            Self::push_next_residuals(
                from,
                edges,
                &expansion.results,
                graph,
                (builder, outgoing),
                (limits, budget),
            )
        }
    }
}

struct StateAtomCache<'a> {
    table: Table<'a, (ResidualId, u64), std::ops::Range<usize>>,
    next: Buffer<'a, ResidualId>,
}

fn compute_polarities<'a>(terms: &[Term], budget: &'a Budget) -> Result<Buffer<'a, bool>, Error> {
    let mut negative = Buffer::filled(terms.len(), false, budget)?;
    negative[0] = true;
    for (i, term) in terms.iter().enumerate() {
        budget.charge(1)?;
        let negated = negative[i];
        match term {
            Term::Not(child) => negative[*child] = !negated,
            Term::Always(child) | Term::Eventually(child) => negative[*child] = negated,
            Term::And(children) | Term::Or(children) => {
                budget.charge(children.len())?;
                negative[children.clone()].fill(negated);
            }
            Term::Implies(left, right) | Term::LeadsTo(left, right) => {
                negative[*left] = !negated;
                negative[*right] = negated;
            }
            Term::True | Term::False | Term::State(_) | Term::Edge(_) => {}
        }
    }
    Ok(negative)
}

fn intern_nnf_nodes<'a>(
    terms: &[Term],
    negative: &Buffer<'a, bool>,
    budget: &'a Budget,
) -> Result<(Interner<'a>, usize), Error> {
    let mut memo = Buffer::filled(terms.len(), 0, budget)?;
    let mut nnf = Interner {
        nodes: Buffer::new(budget),
        ids: Table::new(budget),
        until: Buffer::new(budget),
    };
    let truth = nnf.intern(Nnf::Constant(true), budget)?;
    let falsity = nnf.intern(Nnf::Constant(false), budget)?;
    for (i, term) in terms.iter().enumerate().rev() {
        budget.charge(1)?;
        let negated = negative[i];
        let node = match term {
            Term::True => Nnf::Constant(!negated),
            Term::False => Nnf::Constant(negated),
            Term::State(atom) => Nnf::State(*atom, !negated),
            Term::Edge(atom) => Nnf::Edge(*atom, !negated),
            Term::Not(child) => {
                memo[i] = memo[*child];
                continue;
            }
            Term::And(children) | Term::Or(children) => {
                budget.charge(children.len())?;
                let children = Buffer::from_slice(&memo[children.clone()], budget)?;
                if matches!(term, Term::And(_)) == negated {
                    Nnf::Or(children)
                } else {
                    Nnf::And(children)
                }
            }
            Term::Implies(left, right) => {
                let children = Buffer::from_slice(&[memo[*left], memo[*right]], budget)?;
                if negated {
                    Nnf::And(children)
                } else {
                    Nnf::Or(children)
                }
            }
            Term::Always(child) if negated => Nnf::Until(truth, memo[*child]),
            Term::Always(child) => Nnf::Release(falsity, memo[*child]),
            Term::Eventually(child) if negated => Nnf::Release(falsity, memo[*child]),
            Term::Eventually(child) => Nnf::Until(truth, memo[*child]),
            Term::LeadsTo(left, right) if negated => {
                let forever = nnf.intern(Nnf::Release(falsity, memo[*right]), budget)?;
                let children = Buffer::from_slice(&[memo[*left], forever], budget)?;
                let failure = nnf.intern(Nnf::And(children), budget)?;
                Nnf::Until(truth, failure)
            }
            Term::LeadsTo(left, right) => {
                let eventual = nnf.intern(Nnf::Until(truth, memo[*right]), budget)?;
                let children = Buffer::from_slice(&[memo[*left], eventual], budget)?;
                let implication = nnf.intern(Nnf::Or(children), budget)?;
                Nnf::Release(falsity, implication)
            }
        };
        memo[i] = nnf.intern(node, budget)?;
    }
    Ok((nnf, memo[0]))
}

fn build_incoming_edges<'a>(
    nodes: &Buffer<'a, Node>,
    outgoing: &Buffer<'a, Transition>,
    budget: &'a Budget,
) -> Result<(Buffer<'a, usize>, Buffer<'a, usize>), Error> {
    let offset_count = nodes
        .len()
        .checked_add(1)
        .ok_or(Error::LimitExceeded(Resource::ProductStates))?;
    let mut incoming_offsets = Buffer::filled(offset_count, 0, budget)?;
    for arc in outgoing.iter() {
        budget.charge(1)?;
        incoming_offsets[arc.to + 1] += 1;
    }
    for i in 1..incoming_offsets.len() {
        budget.charge(1)?;
        incoming_offsets[i] += incoming_offsets[i - 1];
    }
    let mut incoming = Buffer::filled(outgoing.len(), 0, budget)?;
    for from in (0..nodes.len()).rev() {
        budget.charge(1)?;
        for arc in outgoing_at(nodes, outgoing, from).iter().rev() {
            budget.charge(1)?;
            let end = &mut incoming_offsets[arc.to + 1];
            *end -= 1;
            incoming[*end] = from;
        }
    }
    incoming_offsets.rotate_left(1);
    incoming_offsets[nodes.len()] = outgoing.len();
    Ok((incoming, incoming_offsets))
}

struct Branch<'a> {
    pending: Buffer<'a, FormulaId>,
    seen: Table<'a, FormulaId, ()>,
    next: Buffer<'a, FormulaId>,
}

struct Expansion<'a> {
    pending: Buffer<'a, Branch<'a>>,
    spare: [Option<Branch<'a>>; 4],
    unique: Table<'a, ResidualId, ()>,
    results: Buffer<'a, ResidualId>,
}

impl<'a> Expansion<'a> {
    const RETAINED_CAPACITY: usize = 64;

    fn new(budget: &'a Budget) -> Self {
        Self {
            pending: Buffer::new(budget),
            spare: Default::default(),
            unique: Table::new(budget),
            results: Buffer::new(budget),
        }
    }

    fn reset(&mut self, budget: &'a Budget) {
        if self
            .pending
            .capacity()
            .max(self.unique.capacity())
            .max(self.results.capacity())
            > Self::RETAINED_CAPACITY
        {
            self.pending = Buffer::new(budget);
            self.unique = Table::new(budget);
            self.results = Buffer::new(budget);
        } else {
            self.results.clear();
            self.unique.clear();
        }
    }

    fn branch(&mut self, budget: &'a Budget) -> Branch<'a> {
        self.spare
            .iter_mut()
            .find_map(Option::take)
            .unwrap_or_else(|| Branch {
                pending: Buffer::new(budget),
                seen: Table::new(budget),
                next: Buffer::new(budget),
            })
    }

    fn copy(&mut self, from: &Branch<'a>, budget: &'a Budget) -> Result<Branch<'a>, Error> {
        budget.charge(1)?;
        budget.charge(from.pending.len())?;
        budget.charge(from.seen.capacity())?;
        budget.charge(from.next.len())?;
        let mut branch = self.branch(budget);
        branch.pending.extend(from.pending.iter().copied())?;
        branch.next.extend(from.next.iter().copied())?;
        // Copy only the membership set. Pending and next retain branch order.
        from.seen
            .keys()
            .try_for_each(|&id| branch.seen.insert(id, ()).map(|_| ()))?;
        Ok(branch)
    }

    fn recycle(&mut self, mut branch: Branch<'a>) {
        // Reuse small branches across graph edges. Large branches release
        // their allocations as soon as the current letter is processed.
        if branch
            .pending
            .capacity()
            .max(branch.seen.capacity())
            .max(branch.next.capacity())
            <= Self::RETAINED_CAPACITY
            && let Some(slot) = self.spare.iter_mut().find(|slot| slot.is_none())
        {
            branch.pending.clear();
            branch.seen.clear();
            branch.next.clear();
            *slot = Some(branch);
        }
    }
}

struct Residuals<'a> {
    values: Buffer<'a, Buffer<'a, FormulaId>>,
    ids: Table<'a, Buffer<'a, FormulaId>, ResidualId>,
}

impl<'a> Residuals<'a> {
    fn intern(&mut self, residual: &[FormulaId], budget: &'a Budget) -> Result<ResidualId, Error> {
        budget.charge(residual.len())?;
        if let Some(&id) = self.ids.get(residual) {
            return Ok(id);
        }
        let id = self.values.len();
        self.values.push(Buffer::from_slice(residual, budget)?)?;
        self.ids.insert(Buffer::from_slice(residual, budget)?, id)?;
        Ok(id)
    }
}

pub(super) struct Product<'a> {
    pub(super) nodes: Buffer<'a, Node>,
    pub(super) residuals: Buffer<'a, Buffer<'a, FormulaId>>,
    pub(super) until: Buffer<'a, FormulaId>,
    outgoing: Buffer<'a, Transition>,
    incoming: Buffer<'a, usize>,
    incoming_offsets: Buffer<'a, usize>,
}

impl Product<'_> {
    pub(super) fn outgoing(&self, node: usize) -> &[Transition] {
        outgoing_at(&self.nodes, &self.outgoing, node)
    }

    pub(super) fn incoming(&self, node: usize) -> &[usize] {
        &self.incoming[self.incoming_offsets[node]..self.incoming_offsets[node + 1]]
    }
}

// Nodes are expanded in discovery order, making their outgoing arcs contiguous.
fn outgoing_at<'a>(nodes: &[Node], outgoing: &'a [Transition], node: usize) -> &'a [Transition] {
    let end = nodes
        .get(node + 1)
        .map_or(outgoing.len(), |next| next.outgoing_start);
    &outgoing[nodes[node].outgoing_start..end]
}

pub(super) struct Node {
    pub(super) state: usize,
    pub(super) residual: ResidualId,
    pub(super) predecessor: Option<(usize, usize)>,
    outgoing_start: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Transition {
    pub(super) to: usize,
    pub(super) edge: usize,
}

struct ProductBuilder<'a> {
    nodes: Buffer<'a, Node>,
    ids: Table<'a, (usize, ResidualId), usize>,
}

impl ProductBuilder<'_> {
    fn intern(
        &mut self,
        state: usize,
        residual: ResidualId,
        predecessor: Option<(usize, usize)>,
        limits: Limits,
        budget: &Budget,
    ) -> Result<usize, Error> {
        budget.charge(1)?;
        let key = (state, residual);
        if let Some(&id) = self.ids.get(&key) {
            return Ok(id);
        }
        let id = self.nodes.len();
        if id == limits.max_product_states {
            return Err(Error::LimitExceeded(Resource::ProductStates));
        }
        self.nodes.push(Node {
            state,
            residual,
            predecessor,
            outgoing_start: 0,
        })?;
        self.ids.insert(key, id)?;
        Ok(id)
    }
}
