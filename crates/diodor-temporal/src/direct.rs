use crate::{
    EdgeId, Error, Graph, Lasso, Limits, Resource, Verdict,
    formula::Term,
    graph::FairAction,
    resource::{Budget, Buffer, Table},
};

#[derive(Clone, Copy)]
enum DirectGoal {
    /// `[]<>P`: counterexample is a fair cycle in `G[!P]`.
    Recurrence(usize),
    /// `<>[]P`: counterexample is a fair cycle in `G` visiting some `!P` state.
    Persistence(usize),
    /// `P ~> Q`: counterexample is a path `init -> p` (`P(p) && !Q(p)`), then in `G[!Q]` to a fair cycle.
    Response(usize, usize),
}

pub(super) fn try_check(
    graph: &Graph,
    terms: &[Term],
    fairness: &[FairAction],
    limits: Limits,
    budget: &Budget,
) -> Result<Option<Verdict>, Error> {
    let Some(goals) = classify_goals(terms, budget)? else {
        return Ok(None);
    };
    let reach = bfs_from_initials(graph, budget)?;
    if reach.order.is_empty() {
        return Ok(Some(Verdict::Holds));
    }
    let incoming = build_incoming(graph, &reach.order, &reach.visited, budget)?;
    let mut scc = DirectScc::new(graph.states.len(), budget)?;
    for &goal in goals.iter() {
        budget.check_deadline()?;
        if let Some(lasso) = solve_goal(
            (graph, terms, fairness),
            goal,
            (&reach, &incoming),
            &mut scc,
            limits,
            budget,
        )? {
            return Ok(Some(Verdict::Violated(lasso)));
        }
    }
    Ok(Some(Verdict::Holds))
}

fn is_state_only(terms: &[Term], root: usize, budget: &Budget) -> Result<bool, Error> {
    let mut stack = Buffer::new(budget);
    stack.push(root)?;
    while let Some(idx) = stack.pop() {
        budget.charge(1)?;
        match &terms[idx] {
            Term::True | Term::False | Term::State(_) => {}
            Term::Not(child) => stack.push(*child)?,
            Term::And(children) | Term::Or(children) => {
                for child in children.clone() {
                    stack.push(child)?;
                }
            }
            Term::Implies(left, right) => {
                stack.push(*left)?;
                stack.push(*right)?;
            }
            Term::Edge(_) | Term::Always(_) | Term::Eventually(_) | Term::LeadsTo(..) => {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn classify_single(
    terms: &[Term],
    idx: usize,
    budget: &Budget,
) -> Result<Option<DirectGoal>, Error> {
    match &terms[idx] {
        Term::Always(inner) => {
            if let Term::Eventually(pred) = &terms[*inner]
                && is_state_only(terms, *pred, budget)?
            {
                return Ok(Some(DirectGoal::Recurrence(*pred)));
            }
            Ok(None)
        }
        Term::Eventually(inner) => {
            if let Term::Always(pred) = &terms[*inner]
                && is_state_only(terms, *pred, budget)?
            {
                return Ok(Some(DirectGoal::Persistence(*pred)));
            }
            Ok(None)
        }
        Term::LeadsTo(lhs, rhs) => {
            if is_state_only(terms, *lhs, budget)? && is_state_only(terms, *rhs, budget)? {
                return Ok(Some(DirectGoal::Response(*lhs, *rhs)));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn classify_goals<'a>(
    terms: &[Term],
    budget: &'a Budget,
) -> Result<Option<Buffer<'a, DirectGoal>>, Error> {
    let mut goals = Buffer::new(budget);
    let mut stack = Buffer::new(budget);
    stack.push(0)?;
    while let Some(idx) = stack.pop() {
        budget.charge(1)?;
        if let Some(goal) = classify_single(terms, idx, budget)? {
            goals.push(goal)?;
        } else if let Term::And(children) = &terms[idx]
            && !children.is_empty()
        {
            for child in children.clone().rev() {
                stack.push(child)?;
            }
        } else {
            return Ok(None);
        }
    }
    Ok((!goals.is_empty()).then_some(goals))
}

fn eval_state_prop_all<'a>(
    graph: &Graph,
    terms: &[Term],
    root: usize,
    budget: &'a Budget,
) -> Result<Buffer<'a, bool>, Error> {
    let n = graph.states.len();
    let mut result = Buffer::filled(n, false, budget)?;
    match &terms[root] {
        Term::True => {
            budget.charge(n)?;
            result.fill(true);
            return Ok(result);
        }
        Term::False => {
            budget.charge(n)?;
            return Ok(result);
        }
        Term::State(atom) => {
            budget.charge(n)?;
            for (state, slot) in result.iter_mut().enumerate() {
                *slot = graph.state_label(state, *atom);
            }
            return Ok(result);
        }
        Term::Not(inner) if matches!(terms[*inner], Term::State(_)) => {
            if let Term::State(atom) = terms[*inner] {
                budget.charge(n)?;
                for (state, slot) in result.iter_mut().enumerate() {
                    *slot = !graph.state_label(state, atom);
                }
                return Ok(result);
            }
        }
        _ => {}
    }
    let postorder = collect_postorder(terms, root, budget)?;
    let mut scratch = Buffer::filled(terms.len(), false, budget)?;
    for (state, slot) in result.iter_mut().enumerate() {
        budget.charge(postorder.len())?;
        for &idx in postorder.iter() {
            scratch[idx] = eval_term_at_state(graph, &terms[idx], state, &scratch);
        }
        *slot = scratch[root];
    }
    Ok(result)
}

fn collect_postorder<'a>(
    terms: &[Term],
    root: usize,
    budget: &'a Budget,
) -> Result<Buffer<'a, usize>, Error> {
    let mut stack = Buffer::new(budget);
    let mut order = Buffer::new(budget);
    stack.push((root, false))?;
    while let Some((idx, expanded)) = stack.pop() {
        budget.charge(1)?;
        if expanded {
            order.push(idx)?;
            continue;
        }
        stack.push((idx, true))?;
        match &terms[idx] {
            Term::Not(child) => stack.push((*child, false))?,
            Term::And(children) | Term::Or(children) => {
                for child in children.clone() {
                    stack.push((child, false))?;
                }
            }
            Term::Implies(left, right) => {
                stack.push((*left, false))?;
                stack.push((*right, false))?;
            }
            _ => {}
        }
    }
    Ok(order)
}

fn eval_term_at_state(graph: &Graph, term: &Term, state: usize, vals: &[bool]) -> bool {
    match term {
        Term::True => true,
        Term::State(atom) => graph.state_label(state, *atom),
        Term::Not(child) => !vals[*child],
        Term::And(children) => children.clone().all(|c| vals[c]),
        Term::Or(children) => children.clone().any(|c| vals[c]),
        Term::Implies(left, right) => !vals[*left] || vals[*right],
        Term::False | Term::Edge(_) | Term::Always(_) | Term::Eventually(_) | Term::LeadsTo(..) => {
            false
        }
    }
}

struct Reachability<'a> {
    visited: Buffer<'a, bool>,
    pred: Buffer<'a, Option<(usize, usize)>>,
    order: Buffer<'a, usize>,
}

fn bfs_from_initials<'a>(graph: &Graph, budget: &'a Budget) -> Result<Reachability<'a>, Error> {
    let n = graph.states.len();
    let mut visited = Buffer::filled(n, false, budget)?;
    let mut pred = Buffer::filled(n, None, budget)?;
    let mut order = Buffer::new(budget);
    for &init in &graph.initial {
        budget.charge(1)?;
        if !visited[init] {
            visited[init] = true;
            order.push(init)?;
        }
    }
    let mut head = 0;
    while let Some(&from) = order.get(head) {
        budget.charge(1)?;
        head += 1;
        for &edge in graph.outgoing(from) {
            budget.charge(1)?;
            let to = graph.edges[edge].to;
            if !visited[to] {
                visited[to] = true;
                pred[to] = Some((from, edge));
                order.push(to)?;
            }
        }
    }
    Ok(Reachability {
        visited,
        pred,
        order,
    })
}

fn bfs_restricted<'a>(
    graph: &Graph,
    seeds: &[usize],
    allowed: &[bool],
    budget: &'a Budget,
) -> Result<Reachability<'a>, Error> {
    let n = graph.states.len();
    let mut visited = Buffer::filled(n, false, budget)?;
    let mut pred = Buffer::filled(n, None, budget)?;
    let mut order = Buffer::with_capacity(seeds.len(), budget)?;
    for &seed in seeds {
        budget.charge(1)?;
        if allowed[seed] && !visited[seed] {
            visited[seed] = true;
            order.push(seed)?;
        }
    }
    let mut head = 0;
    while let Some(&from) = order.get(head) {
        budget.charge(1)?;
        head += 1;
        for &edge in graph.outgoing(from) {
            budget.charge(1)?;
            let to = graph.edges[edge].to;
            if allowed[to] && !visited[to] {
                visited[to] = true;
                pred[to] = Some((from, edge));
                order.push(to)?;
            }
        }
    }
    Ok(Reachability {
        visited,
        pred,
        order,
    })
}

struct Incoming<'a> {
    offsets: Buffer<'a, usize>,
    froms: Buffer<'a, usize>,
}

impl Incoming<'_> {
    fn of(&self, state: usize) -> &[usize] {
        &self.froms[self.offsets[state]..self.offsets[state + 1]]
    }
}

fn build_incoming<'a>(
    graph: &Graph,
    reachable: &[usize],
    is_reachable: &[bool],
    budget: &'a Budget,
) -> Result<Incoming<'a>, Error> {
    let n = graph.states.len();
    let mut offsets = Buffer::filled(n + 1, 0, budget)?;
    let mut total = 0_usize;
    for &from in reachable {
        budget.charge(1)?;
        for &edge in graph.outgoing(from) {
            budget.charge(1)?;
            let to = graph.edges[edge].to;
            if is_reachable[to] {
                offsets[to + 1] += 1;
                total += 1;
            }
        }
    }
    for i in 1..offsets.len() {
        budget.charge(1)?;
        offsets[i] += offsets[i - 1];
    }
    let mut froms = Buffer::filled(total, 0, budget)?;
    for &from in reachable {
        for &edge in graph.outgoing(from) {
            budget.charge(1)?;
            let to = graph.edges[edge].to;
            if is_reachable[to] {
                let end = &mut offsets[to + 1];
                *end -= 1;
                froms[*end] = from;
            }
        }
    }
    offsets.rotate_left(1);
    offsets[n] = total;
    Ok(Incoming { offsets, froms })
}

fn solve_goal<'a>(
    ctx: (&Graph, &[Term], &[FairAction]),
    goal: DirectGoal,
    (reach, incoming): (&Reachability<'_>, &Incoming<'_>),
    scc: &mut DirectScc<'a>,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Option<Lasso>, Error> {
    match goal {
        DirectGoal::Recurrence(pred) => {
            solve_recurrence(ctx, pred, (reach, incoming), scc, limits, budget)
        }
        DirectGoal::Persistence(pred) => {
            solve_persistence(ctx, pred, (reach, incoming), scc, limits, budget)
        }
        DirectGoal::Response(lhs, rhs) => {
            solve_response(ctx, (lhs, rhs), (reach, incoming), scc, limits, budget)
        }
    }
}

fn solve_recurrence<'a>(
    (graph, terms, fairness): (&Graph, &[Term], &[FairAction]),
    pred: usize,
    (reach, incoming): (&Reachability<'_>, &Incoming<'_>),
    scc: &mut DirectScc<'a>,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Option<Lasso>, Error> {
    let p_holds = eval_state_prop_all(graph, terms, pred, budget)?;
    let mut sub = Buffer::new(budget);
    for &state in reach.order.iter() {
        budget.charge(1)?;
        if !p_holds[state] {
            sub.push(state)?;
        }
    }
    if sub.is_empty() {
        return Ok(None);
    }
    find_fair_lasso(
        graph,
        fairness,
        (&sub, None),
        (incoming, &reach.pred, None),
        scc,
        limits,
        budget,
    )
}

fn solve_persistence<'a>(
    (graph, terms, fairness): (&Graph, &[Term], &[FairAction]),
    pred: usize,
    (reach, incoming): (&Reachability<'_>, &Incoming<'_>),
    scc: &mut DirectScc<'a>,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Option<Lasso>, Error> {
    let mut not_p = eval_state_prop_all(graph, terms, pred, budget)?;
    let mut any_not_p = false;
    for &state in reach.order.iter() {
        budget.charge(1)?;
        let neg = !not_p[state];
        not_p[state] = neg;
        any_not_p |= neg;
    }
    if !any_not_p {
        return Ok(None);
    }
    find_fair_lasso(
        graph,
        fairness,
        (&reach.order, Some(&not_p)),
        (incoming, &reach.pred, None),
        scc,
        limits,
        budget,
    )
}

fn solve_response<'a>(
    (graph, terms, fairness): (&Graph, &[Term], &[FairAction]),
    (lhs, rhs): (usize, usize),
    (reach, incoming): (&Reachability<'_>, &Incoming<'_>),
    scc: &mut DirectScc<'a>,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Option<Lasso>, Error> {
    let p_holds = eval_state_prop_all(graph, terms, lhs, budget)?;
    let mut not_q = eval_state_prop_all(graph, terms, rhs, budget)?;
    for v in not_q.iter_mut() {
        *v = !*v;
    }
    let mut seeds = Buffer::new(budget);
    for &state in reach.order.iter() {
        budget.charge(1)?;
        if p_holds[state] && not_q[state] {
            seeds.push(state)?;
        }
    }
    if seeds.is_empty() {
        return Ok(None);
    }
    let reach2 = bfs_restricted(graph, &seeds, &not_q, budget)?;
    find_fair_lasso(
        graph,
        fairness,
        (&reach2.order, None),
        (incoming, &reach.pred, Some(&reach2.pred)),
        scc,
        limits,
        budget,
    )
}

struct DirectScc<'a> {
    active: Buffer<'a, bool>,
    seen: Buffer<'a, bool>,
}

impl<'a> DirectScc<'a> {
    fn new(states: usize, budget: &'a Budget) -> Result<Self, Error> {
        Ok(Self {
            active: Buffer::filled(states, false, budget)?,
            seen: Buffer::filled(states, false, budget)?,
        })
    }

    fn mark(&mut self, states: &[usize], value: bool, budget: &Budget) -> Result<(), Error> {
        for &state in states {
            budget.charge(1)?;
            self.active[state] = value;
            self.seen[state] = false;
        }
        Ok(())
    }

    fn cyclic_components(
        &mut self,
        graph: &Graph,
        incoming: &Incoming<'_>,
        vertices: &[usize],
        budget: &'a Budget,
    ) -> Result<Buffer<'a, Buffer<'a, usize>>, Error> {
        self.mark(vertices, true, budget)?;
        let finished = self.kosaraju_finish_order(graph, vertices, budget)?;
        self.mark(vertices, true, budget)?;
        let result = self.kosaraju_collect(graph, incoming, finished, budget)?;
        self.mark(vertices, false, budget)?;
        Ok(result)
    }

    fn kosaraju_finish_order(
        &mut self,
        graph: &Graph,
        vertices: &[usize],
        budget: &'a Budget,
    ) -> Result<Buffer<'a, usize>, Error> {
        let mut finished = Buffer::with_capacity(vertices.len(), budget)?;
        let mut dfs = Buffer::new(budget);
        for &start in vertices {
            budget.charge(1)?;
            if self.seen[start] {
                continue;
            }
            self.seen[start] = true;
            dfs.push((start, 0))?;
            while let Some((state, next)) = dfs.last_mut() {
                budget.charge(1)?;
                if let Some(&edge) = graph.outgoing(*state).get(*next) {
                    *next += 1;
                    let to = graph.edges[edge].to;
                    if self.active[to] && !self.seen[to] {
                        self.seen[to] = true;
                        dfs.push((to, 0))?;
                    }
                } else {
                    finished.push(*state)?;
                    dfs.pop();
                }
            }
        }
        Ok(finished)
    }

    fn kosaraju_collect(
        &mut self,
        graph: &Graph,
        incoming: &Incoming<'_>,
        mut finished: Buffer<'a, usize>,
        budget: &'a Budget,
    ) -> Result<Buffer<'a, Buffer<'a, usize>>, Error> {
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
            while let Some(state) = stack.pop() {
                component.push(state)?;
                for &from in incoming.of(state) {
                    budget.charge(1)?;
                    if self.active[from] && !self.seen[from] {
                        self.seen[from] = true;
                        stack.push(from)?;
                    }
                }
            }
            if component.len() > 1 || has_self_loop(graph, start, budget)? {
                result.push(component)?;
            }
        }
        Ok(result)
    }
}

fn has_self_loop(graph: &Graph, state: usize, budget: &Budget) -> Result<bool, Error> {
    for &edge in graph.outgoing(state) {
        budget.charge(1)?;
        if graph.edges[edge].to == state {
            return Ok(true);
        }
    }
    Ok(false)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DirectCycleGoal {
    Visit(usize),
    Take(usize, usize),
}

enum DirectAcceptance<'a> {
    Reject,
    Prune(Buffer<'a, usize>),
    Accept(Buffer<'a, DirectCycleGoal>),
}

type PredSlice<'a> = &'a [Option<(usize, usize)>];
type PredPair<'a> = (&'a Incoming<'a>, PredSlice<'a>, Option<PredSlice<'a>>);

fn find_fair_lasso<'a>(
    graph: &Graph,
    fairness: &[FairAction],
    (vertices, must_visit): (&[usize], Option<&[bool]>),
    (incoming, pred1, pred2): PredPair<'_>,
    scc: &mut DirectScc<'a>,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Option<Lasso>, Error> {
    let mut candidates = scc.cyclic_components(graph, incoming, vertices, budget)?;
    while let Some(component) = candidates.pop() {
        scc.mark(&component, true, budget)?;
        let remaining =
            match check_acceptance(graph, fairness, &component, must_visit, &scc.active, budget)? {
                DirectAcceptance::Reject => Buffer::new(budget),
                DirectAcceptance::Prune(actions) => {
                    prune_enabled_vertices(graph, &component, &actions, budget)?
                }
                DirectAcceptance::Accept(goals) => {
                    let unique = dedup_goals(goals, budget)?;
                    let start = component[0];
                    let lasso = build_lasso(
                        graph,
                        &scc.active,
                        (pred1, pred2),
                        start,
                        &unique,
                        limits,
                        budget,
                    )?;
                    scc.mark(&component, false, budget)?;
                    return Ok(Some(lasso));
                }
            };
        scc.mark(&component, false, budget)?;
        if !remaining.is_empty() {
            drop(component);
            candidates.extend(
                scc.cyclic_components(graph, incoming, &remaining, budget)?
                    .drain(..),
            )?;
        }
    }
    Ok(None)
}

fn prune_enabled_vertices<'a>(
    graph: &Graph,
    component: &[usize],
    actions: &[usize],
    budget: &'a Budget,
) -> Result<Buffer<'a, usize>, Error> {
    let mut remaining = Buffer::new(budget);
    'vertex: for &state in component {
        for &action in actions {
            budget.charge(1)?;
            if graph.action_enabled(state, action) {
                continue 'vertex;
            }
        }
        remaining.push(state)?;
    }
    Ok(remaining)
}

fn dedup_goals<'a>(
    mut goals: Buffer<'a, DirectCycleGoal>,
    budget: &'a Budget,
) -> Result<Buffer<'a, DirectCycleGoal>, Error> {
    let mut seen = Table::new(budget);
    let mut unique = Buffer::new(budget);
    for goal in goals.drain(..) {
        budget.charge(1)?;
        if seen.insert(goal, ())?.is_none() {
            unique.push(goal)?;
        }
    }
    Ok(unique)
}

fn check_acceptance<'a>(
    graph: &Graph,
    fairness: &[FairAction],
    component: &[usize],
    must_visit: Option<&[bool]>,
    active: &[bool],
    budget: &'a Budget,
) -> Result<DirectAcceptance<'a>, Error> {
    let mut goals = Buffer::new(budget);
    if let Some(req) = must_visit {
        let Some(&hit) = component.iter().find(|&&s| req[s]) else {
            return Ok(DirectAcceptance::Reject);
        };
        budget.charge(1)?;
        goals.push(DirectCycleGoal::Visit(hit))?;
    }
    let mut prune = Buffer::new(budget);
    for clause in fairness {
        let mut enabled = false;
        let mut disabled = None;
        for &state in component {
            budget.charge(1)?;
            if graph.action_enabled(state, clause.action) {
                enabled = true;
            } else {
                disabled = Some(state);
            }
            if (clause.strong() && enabled) || (!clause.strong() && disabled.is_some()) {
                break;
            }
        }
        if clause.strong() && !enabled {
            continue;
        }
        if !clause.strong()
            && let Some(state) = disabled
        {
            goals.push(DirectCycleGoal::Visit(state))?;
            continue;
        }
        match find_taking_edge(graph, component, active, clause.action, budget)? {
            Some(goal) => goals.push(goal)?,
            None if clause.strong() => prune.push(clause.action)?,
            None => return Ok(DirectAcceptance::Reject),
        }
    }
    if prune.is_empty() {
        Ok(DirectAcceptance::Accept(goals))
    } else {
        Ok(DirectAcceptance::Prune(prune))
    }
}

fn find_taking_edge(
    graph: &Graph,
    component: &[usize],
    active: &[bool],
    action: usize,
    budget: &Budget,
) -> Result<Option<DirectCycleGoal>, Error> {
    for &state in component {
        for &edge in graph.outgoing(state) {
            budget.charge(1)?;
            if active[graph.edges[edge].to] && graph.action_taken(edge, action) {
                return Ok(Some(DirectCycleGoal::Take(state, edge)));
            }
        }
    }
    Ok(None)
}

fn build_lasso(
    graph: &Graph,
    active: &[bool],
    (pred1, pred2): (PredSlice<'_>, Option<PredSlice<'_>>),
    start: usize,
    goals: &[DirectCycleGoal],
    limits: Limits,
    budget: &Budget,
) -> Result<Lasso, Error> {
    let mut remaining = limits.max_witness_edges;
    let mut prefix = Buffer::new(budget);
    let mut cur = start;
    if let Some(p2) = pred2 {
        while let Some((from, edge)) = p2[cur] {
            push_edge(&mut prefix, graph.edges[edge].id, &mut remaining, budget)?;
            cur = from;
        }
    }
    while let Some((from, edge)) = pred1[cur] {
        push_edge(&mut prefix, graph.edges[edge].id, &mut remaining, budget)?;
        cur = from;
    }
    prefix.reverse();

    budget.charge(graph.states.len())?;
    let mut walk = DirectWalk {
        graph,
        active,
        parent: Buffer::filled(graph.states.len(), None, budget)?,
        queue: Buffer::new(budget),
        edges: Buffer::new(budget),
        at: start,
        remaining,
    };
    for &goal in goals {
        budget.charge(1)?;
        match goal {
            DirectCycleGoal::Visit(state) => walk.connect(state, budget)?,
            DirectCycleGoal::Take(from, edge) => {
                walk.connect(from, budget)?;
                walk.take(edge, budget)?;
            }
        }
    }
    if walk.edges.is_empty() {
        let outgoing = graph.outgoing(start);
        budget.charge(outgoing.len())?;
        let edge = outgoing
            .iter()
            .copied()
            .find(|&e| active[graph.edges[e].to])
            .ok_or(Error::InconsistentProduct)?;
        walk.take(edge, budget)?;
    }
    walk.connect(start, budget)?;

    Ok(Lasso {
        initial: graph.states[cur],
        prefix: prefix.finish(),
        loop_entry: graph.states[start],
        cycle: walk.edges.finish(),
    })
}

struct DirectWalk<'a> {
    graph: &'a Graph,
    active: &'a [bool],
    parent: Buffer<'a, Option<(usize, usize)>>,
    queue: Buffer<'a, usize>,
    edges: Buffer<'a, EdgeId>,
    at: usize,
    remaining: usize,
}

impl DirectWalk<'_> {
    fn take(&mut self, edge: usize, budget: &Budget) -> Result<(), Error> {
        push_edge(
            &mut self.edges,
            self.graph.edges[edge].id,
            &mut self.remaining,
            budget,
        )?;
        self.at = self.graph.edges[edge].to;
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
            for &edge in self.graph.outgoing(from) {
                budget.charge(1)?;
                let to = self.graph.edges[edge].to;
                if self.active[to] && self.parent[to].is_none() {
                    self.parent[to] = Some((from, edge));
                    self.queue.push(to)?;
                    if to == target {
                        break 'paths;
                    }
                }
            }
        }
        let start = self.edges.len();
        let mut state = target;
        while state != self.at {
            let (from, edge) = self.parent[state].ok_or(Error::InconsistentProduct)?;
            push_edge(
                &mut self.edges,
                self.graph.edges[edge].id,
                &mut self.remaining,
                budget,
            )?;
            state = from;
        }
        self.edges[start..].reverse();
        self.at = target;
        budget.charge(self.queue.len())?;
        for state in self.queue.drain(..) {
            self.parent[state] = None;
        }
        Ok(())
    }
}

fn push_edge(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ActionId, Completeness, Edge, EdgeKind, Fairness, Formula, GraphInput, State, StateAtomId,
        StateId, check, verify_lasso,
    };

    fn check_tableau(graph: &Graph, property: &Formula, fairness: &[Fairness]) -> Verdict {
        let limits = Limits {
            max_product_states: usize::MAX - 1,
            ..Limits::default()
        };
        check(graph, property, fairness, limits).expect("tableau check")
    }

    fn assert_equiv(graph: &Graph, property: &Formula, fairness: &[Fairness]) {
        let direct_v = check(graph, property, fairness, Limits::default()).expect("direct check");
        let tableau_v = check_tableau(graph, property, fairness);
        assert_eq!(
            matches!(direct_v, Verdict::Holds),
            matches!(tableau_v, Verdict::Holds),
            "verdict mismatch for {property:?} with {fairness:?}"
        );
        if let Verdict::Violated(lasso) = direct_v {
            let eval = verify_lasso(graph, property, fairness, &lasso, Limits::default())
                .expect("verify_lasso");
            assert!(
                eval.is_counterexample(),
                "direct lasso failed verify_lasso: {eval:?}"
            );
        }
    }

    fn random_graph(
        seed: &mut u64,
        p: StateAtomId,
        q: StateAtomId,
        a0: ActionId,
        a1: ActionId,
    ) -> Graph {
        let mut next_u64 = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            *seed
        };
        let n = usize::try_from(2 + (next_u64() % 6)).unwrap();
        let mut states = Vec::with_capacity(n);
        let mut enabled_tbl = Vec::with_capacity(n);
        for i in 0..n {
            let r = next_u64();
            let en = vec![(r & 4) != 0, (r & 8) != 0];
            enabled_tbl.push(en.clone());
            states.push(State {
                id: StateId(i as u64),
                atoms: vec![(r & 1) != 0, (r & 2) != 0],
                enabled: en,
            });
        }
        let mut edges = Vec::new();
        let mut eid = 0_u64;
        for (i, enabled) in enabled_tbl.iter().enumerate() {
            if (next_u64() & 1) != 0 {
                edges.push(Edge {
                    id: EdgeId(eid),
                    from: StateId(i as u64),
                    to: StateId(i as u64),
                    kind: EdgeKind::Stutter,
                    atoms: vec![],
                    taken: vec![false, false],
                });
                eid += 1;
            }
            let deg = usize::try_from(next_u64() % 4).unwrap();
            for _ in 0..deg {
                let to = usize::try_from(next_u64() % (n as u64)).unwrap();
                let r = next_u64();
                let t0 = i != to && enabled[0] && (r & 1) != 0;
                let t1 = i != to && enabled[1] && (r & 2) != 0;
                edges.push(Edge {
                    id: EdgeId(eid),
                    from: StateId(i as u64),
                    to: StateId(to as u64),
                    kind: EdgeKind::Step,
                    atoms: vec![],
                    taken: vec![t0, t1],
                });
                eid += 1;
            }
        }
        Graph::new(GraphInput {
            completeness: Completeness::Complete,
            initial: vec![StateId(0)],
            state_atoms: vec![p, q],
            edge_atoms: vec![],
            actions: vec![a0, a1],
            states,
            edges,
        })
        .expect("valid random graph")
    }

    #[test]
    fn differential_random_graphs_wf_sf_stutters_unreachable() {
        let mut seed = 0x1234_5678_9abc_def0_u64;
        let p = StateAtomId(0);
        let q = StateAtomId(1);
        let a0 = ActionId(0);
        let a1 = ActionId(1);
        let formulas = [
            Formula::Always(Box::new(Formula::Eventually(Box::new(Formula::State(p))))),
            Formula::Eventually(Box::new(Formula::Always(Box::new(Formula::State(p))))),
            Formula::LeadsTo(Box::new(Formula::State(p)), Box::new(Formula::State(q))),
            Formula::LeadsTo(
                Box::new(Formula::And(vec![
                    Formula::State(p),
                    Formula::Not(Box::new(Formula::State(q))),
                ])),
                Box::new(Formula::Or(vec![
                    Formula::State(q),
                    Formula::Not(Box::new(Formula::State(p))),
                ])),
            ),
            Formula::And(vec![
                Formula::Always(Box::new(Formula::Eventually(Box::new(Formula::State(p))))),
                Formula::Always(Box::new(Formula::Eventually(Box::new(Formula::Not(
                    Box::new(Formula::State(q)),
                ))))),
                Formula::LeadsTo(Box::new(Formula::State(p)), Box::new(Formula::State(q))),
            ]),
        ];
        let fairness_sets: [&[Fairness]; 5] = [
            &[],
            &[Fairness::Weak(a0)],
            &[Fairness::Strong(a0)],
            &[Fairness::Weak(a0), Fairness::Strong(a1)],
            &[Fairness::Strong(a0), Fairness::Strong(a1)],
        ];
        for _ in 0..80 {
            let graph = random_graph(&mut seed, p, q, a0, a1);
            for f in &formulas {
                for fair in fairness_sets {
                    assert_equiv(&graph, f, fair);
                }
            }
        }
    }
}
