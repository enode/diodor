use crate::{
    EdgeId, Error, Graph, Lasso, Limits, Resource,
    graph::FairAction,
    resource::{Budget, Buffer, Table},
    tableau::{Product, Transition},
};

pub(super) fn find(
    graph: &Graph,
    product: &Product<'_>,
    fairness: &[FairAction],
    limits: Limits,
    budget: &Budget,
) -> Result<Option<Lasso>, Error> {
    budget.charge(product.nodes.len())?;
    let mut scc = Scc::new(product.nodes.len(), budget)?;
    let mut all = Buffer::with_capacity(product.nodes.len(), budget)?;
    all.extend(0..product.nodes.len())?;
    let mut candidates = scc.cyclic_components(product, &all, budget)?;
    drop(all);
    while let Some(component) = candidates.pop() {
        scc.mark(&component, true, budget)?;
        let remaining = match acceptance(graph, product, fairness, &component, &scc.active, budget)?
        {
            Acceptance::Reject => Buffer::new(budget),
            Acceptance::Prune(actions) => {
                let mut remaining = Buffer::new(budget);
                'vertex: for &node in component.iter() {
                    for &action in actions.iter() {
                        budget.charge(1)?;
                        if graph.action_enabled(product.nodes[node].state, action) {
                            continue 'vertex;
                        }
                    }
                    remaining.push(node)?;
                }
                remaining
            }
            Acceptance::Accept(mut goals) => {
                let mut seen = Table::new(budget);
                let mut unique = Buffer::new(budget);
                for goal in goals.drain(..) {
                    budget.charge(1)?;
                    if seen.insert(goal, ())?.is_none() {
                        unique.push(goal)?;
                    }
                }
                drop(seen);
                drop(goals);
                let start = component[0];
                return witness(graph, product, &scc.active, start, &unique, limits, budget)
                    .map(Some);
            }
        };
        scc.mark(&component, false, budget)?;
        if !remaining.is_empty() {
            // Every reachable product vertex keeps its original prefix. The
            // restriction applies only to the part that repeats infinitely.
            drop(component);
            candidates.extend(
                scc.cyclic_components(product, &remaining, budget)?
                    .drain(..),
            )?;
        }
    }
    Ok(None)
}

struct Scc<'a> {
    active: Buffer<'a, bool>,
    seen: Buffer<'a, bool>,
}

impl<'a> Scc<'a> {
    fn new(nodes: usize, budget: &'a Budget) -> Result<Self, Error> {
        Ok(Self {
            active: Buffer::filled(nodes, false, budget)?,
            seen: Buffer::filled(nodes, false, budget)?,
        })
    }

    fn mark(&mut self, nodes: &[usize], value: bool, budget: &Budget) -> Result<(), Error> {
        for &node in nodes {
            budget.charge(1)?;
            self.active[node] = value;
            self.seen[node] = false;
        }
        Ok(())
    }

    // Iterative Kosaraju on the induced subgraph, including nonbottom SCCs.
    fn cyclic_components(
        &mut self,
        product: &Product<'_>,
        vertices: &[usize],
        budget: &'a Budget,
    ) -> Result<Buffer<'a, Buffer<'a, usize>>, Error> {
        self.mark(vertices, true, budget)?;
        let mut finished = Buffer::with_capacity(vertices.len(), budget)?;
        let mut dfs = Buffer::new(budget);
        for &start in vertices {
            budget.charge(1)?;
            if self.seen[start] {
                continue;
            }
            self.seen[start] = true;
            dfs.push((start, 0))?;
            while let Some((node, next)) = dfs.last_mut() {
                budget.charge(1)?;
                if let Some(arc) = product.outgoing(*node).get(*next) {
                    *next += 1;
                    if self.active[arc.to] && !self.seen[arc.to] {
                        self.seen[arc.to] = true;
                        dfs.push((arc.to, 0))?;
                    }
                } else {
                    finished.push(*node)?;
                    dfs.pop();
                }
            }
        }
        drop(dfs);

        self.mark(vertices, true, budget)?;
        let mut result = Buffer::new(budget);
        let mut stack = Buffer::new(budget);
        while let Some(start) = finished.pop() {
            budget.charge(1)?;
            if self.seen[start] {
                continue;
            }
            let mut component = Buffer::new(budget);
            self.seen[start] = true;
            stack.push(start)?;
            while let Some(node) = stack.pop() {
                component.push(node)?;
                let incoming = product.incoming(node);
                for &from in incoming {
                    budget.charge(1)?;
                    if self.active[from] && !self.seen[from] {
                        self.seen[from] = true;
                        stack.push(from)?;
                    }
                }
            }
            if component.len() > 1 || Self::has_self_loop(product, start, budget)? {
                result.push(component)?;
            }
        }
        self.mark(vertices, false, budget)?;
        Ok(result)
    }

    fn has_self_loop(product: &Product<'_>, node: usize, budget: &Budget) -> Result<bool, Error> {
        for arc in product.outgoing(node) {
            budget.charge(1)?;
            if arc.to == node {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Goal {
    Visit(usize),
    Take(usize, Transition),
}

enum Acceptance<'a> {
    Reject,
    Prune(Buffer<'a, usize>),
    Accept(Buffer<'a, Goal>),
}

fn acceptance<'a>(
    graph: &Graph,
    product: &Product<'_>,
    fairness: &[FairAction],
    component: &[usize],
    active: &[bool],
    budget: &'a Budget,
) -> Result<Acceptance<'a>, Error> {
    let mut goals = Buffer::new(budget);
    for &until in product.until.iter() {
        let mut visited = None;
        for &node in component {
            let residual = &product.residuals[product.nodes[node].residual];
            budget.charge(1 + residual.len().checked_ilog2().unwrap_or(0) as usize)?;
            // A recurrent visit is reached by an internal edge that did not
            // defer this Until. This is the transition Büchi condition.
            if residual.binary_search(&until).is_err() {
                visited = Some(node);
                break;
            }
        }
        let Some(node) = visited else {
            return Ok(Acceptance::Reject);
        };
        goals.push(Goal::Visit(node))?;
    }

    let mut prune = Buffer::new(budget);
    for clause in fairness {
        let mut enabled = false;
        let mut disabled = None;
        for &node in component {
            budget.charge(1)?;
            if graph.action_enabled(product.nodes[node].state, clause.action) {
                enabled = true;
            } else {
                disabled = Some(node);
            }
            if (clause.strong() && enabled) || (!clause.strong() && disabled.is_some()) {
                break;
            }
        }
        if clause.strong() && !enabled {
            continue;
        }
        if !clause.strong()
            && let Some(node) = disabled
        {
            goals.push(Goal::Visit(node))?;
            continue;
        }
        match taking_edge(graph, product, component, active, clause.action, budget)? {
            Some(goal) => goals.push(goal)?,
            None if clause.strong() => prune.push(clause.action)?,
            None => return Ok(Acceptance::Reject),
        }
    }
    if prune.is_empty() {
        Ok(Acceptance::Accept(goals))
    } else {
        Ok(Acceptance::Prune(prune))
    }
}

fn taking_edge(
    graph: &Graph,
    product: &Product<'_>,
    component: &[usize],
    active: &[bool],
    action: usize,
    budget: &Budget,
) -> Result<Option<Goal>, Error> {
    for &node in component {
        for &arc in product.outgoing(node) {
            budget.charge(1)?;
            if active[arc.to] && graph.action_taken(arc.edge, action) {
                return Ok(Some(Goal::Take(node, arc)));
            }
        }
    }
    Ok(None)
}

fn witness(
    graph: &Graph,
    product: &Product<'_>,
    active: &[bool],
    start: usize,
    goals: &[Goal],
    limits: Limits,
    budget: &Budget,
) -> Result<Lasso, Error> {
    let mut remaining = limits.max_witness_edges;
    let mut prefix = Buffer::new(budget);
    let mut initial = start;
    while let Some((from, edge)) = product.nodes[initial].predecessor {
        push(&mut prefix, graph.edges[edge].id, &mut remaining, budget)?;
        initial = from;
    }
    prefix.reverse();

    budget.charge(product.nodes.len())?;
    let mut walk = Walk {
        graph,
        product,
        active,
        parent: Buffer::filled(product.nodes.len(), None, budget)?,
        queue: Buffer::new(budget),
        edges: Buffer::new(budget),
        at: start,
        remaining,
    };
    for &goal in goals {
        budget.charge(1)?;
        match goal {
            Goal::Visit(node) => walk.connect(node, budget)?,
            Goal::Take(from, arc) => {
                walk.connect(from, budget)?;
                walk.take(arc, budget)?;
            }
        }
    }
    if walk.edges.is_empty() {
        let outgoing = product.outgoing(start);
        budget.charge(outgoing.len())?;
        let arc = outgoing
            .iter()
            .copied()
            .find(|arc| active[arc.to])
            .ok_or(Error::InconsistentProduct)?;
        walk.take(arc, budget)?;
    }
    walk.connect(start, budget)?;

    Ok(Lasso {
        initial: graph.states[product.nodes[initial].state],
        prefix: prefix.finish(),
        loop_entry: graph.states[product.nodes[start].state],
        cycle: walk.edges.finish(),
    })
}

struct Walk<'a> {
    graph: &'a Graph,
    product: &'a Product<'a>,
    active: &'a [bool],
    parent: Buffer<'a, Option<(usize, usize)>>,
    queue: Buffer<'a, usize>,
    edges: Buffer<'a, EdgeId>,
    at: usize,
    remaining: usize,
}

impl Walk<'_> {
    fn take(&mut self, arc: Transition, budget: &Budget) -> Result<(), Error> {
        push(
            &mut self.edges,
            self.graph.edges[arc.edge].id,
            &mut self.remaining,
            budget,
        )?;
        self.at = arc.to;
        Ok(())
    }

    fn connect(&mut self, target: usize, budget: &Budget) -> Result<(), Error> {
        if self.at == target {
            return Ok(());
        }
        self.parent[self.at] = Some((self.at, 0));
        self.queue.push(self.at)?;
        let mut next = 0;
        'paths: while let Some(&from) = self.queue.get(next) {
            budget.charge(1)?;
            next += 1;
            for arc in self.product.outgoing(from) {
                budget.charge(1)?;
                if self.active[arc.to] && self.parent[arc.to].is_none() {
                    self.parent[arc.to] = Some((from, arc.edge));
                    self.queue.push(arc.to)?;
                    if arc.to == target {
                        break 'paths;
                    }
                }
            }
        }

        let start = self.edges.len();
        let mut node = target;
        while node != self.at {
            let (from, edge) = self.parent[node].ok_or(Error::InconsistentProduct)?;
            push(
                &mut self.edges,
                self.graph.edges[edge].id,
                &mut self.remaining,
                budget,
            )?;
            node = from;
        }
        self.edges[start..].reverse();
        self.at = target;
        budget.charge(self.queue.len())?;
        for node in self.queue.drain(..) {
            self.parent[node] = None;
        }
        Ok(())
    }
}

fn push(
    edges: &mut Buffer<'_, EdgeId>,
    edge: EdgeId,
    remaining: &mut usize,
    budget: &Budget,
) -> Result<(), Error> {
    *remaining = remaining
        .checked_sub(1)
        .ok_or(Error::LimitExceeded(Resource::WitnessEdges))?;
    budget.charge(1)?;
    edges.push(edge)
}
