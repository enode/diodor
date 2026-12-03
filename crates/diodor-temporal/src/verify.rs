use std::mem;

use crate::{
    Error, Fairness, Formula, Graph, Lasso, LassoError, LassoEvaluation, Limits, Resource,
    formula::{self, Term},
    resource::{Budget, Buffer},
};

/// Replay a concrete lasso and evaluate the original property and every
/// fairness clause. This uses finite-lasso recurrences independently of the
/// tableau, and also accepts lassos produced by a different checker.
///
/// # Errors
///
/// Returns an error for undeclared atoms, actions, states or edges, or if the
/// walk fails the initial-state, connectivity, loop-entry or cycle checks.
/// Allocation failure and exhaustion of the formula, witness, work, memory
/// or deadline budget also prevent a result.
pub fn verify_lasso(
    graph: &Graph,
    property: &Formula,
    fairness: &[Fairness],
    lasso: &Lasso,
    limits: Limits,
) -> Result<LassoEvaluation, Error> {
    let budget = Budget::new(limits)?;
    let terms = formula::resolve(property, graph, limits, &budget)?;
    let fairness = graph.resolve_fairness(fairness, &budget)?;
    if lasso.cycle.is_empty() {
        return Err(Error::InvalidLasso(LassoError::EmptyCycle));
    }
    let positions = lasso
        .prefix
        .len()
        .checked_add(lasso.cycle.len())
        .filter(|&n| n <= limits.max_witness_edges)
        .ok_or(Error::LimitExceeded(Resource::WitnessEdges))?;
    let cells = positions
        .checked_mul(terms.len())
        .ok_or(Error::LimitExceeded(Resource::Work))?;
    budget.charge(cells)?;

    let edges = resolve_lasso_edges(graph, lasso, positions, &budget)?;
    let entry = lasso.prefix.len();
    let violated_fairness = collect_violated_fairness(graph, &edges[entry..], &fairness, &budget)?;
    let property_holds = evaluate(graph, &edges, entry, &terms, &budget)?;
    budget.check_deadline()?;
    Ok(LassoEvaluation {
        property_holds,
        violated_fairness: violated_fairness.finish(),
    })
}

fn resolve_lasso_edges<'a>(
    graph: &Graph,
    lasso: &Lasso,
    positions: usize,
    budget: &'a Budget,
) -> Result<Buffer<'a, usize>, Error> {
    let mut at = graph.state_index(lasso.initial)?;
    if graph.initial.binary_search(&at).is_err() {
        return Err(Error::InvalidLasso(LassoError::NonInitial(lasso.initial)));
    }
    let loop_entry = graph.state_index(lasso.loop_entry)?;
    let entry = lasso.prefix.len();
    let mut edges = Buffer::with_capacity(positions, budget)?;
    for (i, &id) in lasso.prefix.iter().chain(&lasso.cycle).enumerate() {
        budget.charge(1)?;
        if i == entry && at != loop_entry {
            return Err(Error::InvalidLasso(LassoError::WrongLoopEntry));
        }
        let edge = graph.edge_index(id)?;
        if graph.edges[edge].from != at {
            return Err(Error::InvalidLasso(LassoError::DisconnectedEdge(id)));
        }
        edges.push(edge)?;
        at = graph.edges[edge].to;
    }
    if at != loop_entry {
        return Err(Error::InvalidLasso(LassoError::OpenCycle));
    }
    Ok(edges)
}

fn collect_violated_fairness<'a>(
    graph: &Graph,
    cycle_edges: &[usize],
    fairness: &[crate::graph::FairAction],
    budget: &'a Budget,
) -> Result<Buffer<'a, Fairness>, Error> {
    let mut violated_fairness = Buffer::new(budget);
    for clause in fairness {
        // WF starts with "enabled everywhere", SF with "enabled somewhere".
        let mut needs_taking = !clause.strong();
        let mut taken = false;
        for &edge in cycle_edges {
            budget.charge(1)?;
            if graph.action_taken(edge, clause.action) {
                taken = true;
                break;
            }
            let enabled = graph.action_enabled(graph.edges[edge].from, clause.action);
            if clause.strong() {
                needs_taking |= enabled;
            } else {
                needs_taking &= enabled;
            }
        }
        if needs_taking && !taken {
            violated_fairness.push(clause.clause)?;
        }
    }
    Ok(violated_fairness)
}

fn evaluate(
    graph: &Graph,
    edges: &[usize],
    entry: usize,
    terms: &[Term],
    budget: &Budget,
) -> Result<bool, Error> {
    let empty = || Buffer::new(budget);
    let mut values = Buffer::with_capacity(terms.len(), budget)?;
    values.extend((0..terms.len()).map(|_| empty()))?;
    for (i, term) in terms.iter().enumerate().rev() {
        budget.check_deadline()?;
        values[i] = evaluate_term(term, graph, edges, entry, &mut values, budget)?;
    }
    Ok(values[0][0])
}

fn evaluate_term<'a>(
    term: &Term,
    graph: &Graph,
    edges: &[usize],
    entry: usize,
    values: &mut [Buffer<'a, bool>],
    budget: &'a Budget,
) -> Result<Buffer<'a, bool>, Error> {
    let empty = || Buffer::new(budget);
    Ok(match term {
        Term::True | Term::False => {
            Buffer::filled(edges.len(), matches!(term, Term::True), budget)?
        }
        Term::State(atom) => {
            let mut value = Buffer::with_capacity(edges.len(), budget)?;
            value.extend(
                edges
                    .iter()
                    .map(|&edge| graph.state_label(graph.edges[edge].from, *atom)),
            )?;
            value
        }
        Term::Edge(atom) => {
            let mut value = Buffer::with_capacity(edges.len(), budget)?;
            value.extend(edges.iter().map(|&edge| graph.edge_label(edge, *atom)))?;
            value
        }
        Term::Not(child) => {
            let mut value = mem::replace(&mut values[*child], empty());
            value.iter_mut().for_each(|v| *v = !*v);
            value
        }
        Term::And(children) | Term::Or(children) => {
            let is_and = matches!(term, Term::And(_));
            let mut value = Buffer::filled(edges.len(), is_and, budget)?;
            for row in &mut values[children.clone()] {
                budget.check_deadline()?;
                let row = mem::replace(row, empty());
                for (out, &input) in value.iter_mut().zip(row.iter()) {
                    *out = combine(*out, input, is_and);
                }
            }
            value
        }
        Term::Implies(left, right) | Term::LeadsTo(left, right) => {
            let leads_to = matches!(term, Term::LeadsTo(..));
            let mut right = mem::replace(&mut values[*right], empty());
            if leads_to {
                temporal(&mut right, entry, false);
            }
            let left = mem::replace(&mut values[*left], empty());
            for (q, &p) in right.iter_mut().zip(left.iter()) {
                *q |= !p;
            }
            if leads_to {
                temporal(&mut right, entry, true);
            }
            right
        }
        Term::Always(child) | Term::Eventually(child) => {
            let mut value = mem::replace(&mut values[*child], empty());
            temporal(&mut value, entry, matches!(term, Term::Always(_)));
            value
        }
    })
}

// On the period, Always/Eventually have the same value at every position.
// Compute that fixed point, then propagate it back through the prefix.
fn temporal(values: &mut [bool], entry: usize, always: bool) {
    let (prefix, cycle) = values.split_at_mut(entry);
    let mut value = if always {
        cycle.iter().all(|&v| v)
    } else {
        cycle.iter().any(|&v| v)
    };
    cycle.fill(value);
    for current in prefix.iter_mut().rev() {
        value = combine(*current, value, always);
        *current = value;
    }
}

const fn combine(left: bool, right: bool, conjunction: bool) -> bool {
    if conjunction {
        left && right
    } else {
        left || right
    }
}
