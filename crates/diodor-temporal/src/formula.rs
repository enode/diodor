use std::{ops::Range, slice};

use crate::{
    Error, Formula, Graph, Limits, Resource,
    resource::{Budget, Buffer},
};

// A flat copy of the public AST with resolved atom columns. Each child has a
// greater index than its parent, so either direction can be processed iteratively.
pub(super) enum Term {
    True,
    False,
    State(usize),
    Edge(usize),
    Not(usize),
    And(Range<usize>),
    Or(Range<usize>),
    Implies(usize, usize),
    Always(usize),
    Eventually(usize),
    LeadsTo(usize, usize),
}

pub(super) fn resolve<'a, 'f>(
    formula: &'f Formula,
    graph: &Graph,
    limits: Limits,
    budget: &'a Budget,
) -> Result<Buffer<'a, Term>, Error> {
    let exceeded = Error::LimitExceeded(Resource::FormulaNodes);
    if limits.max_formula_nodes == 0 {
        return Err(exceeded);
    }
    budget.charge(1)?;
    let mut pending = Buffer::new(budget);
    pending.push(formula)?;
    let mut terms = Buffer::new(budget);
    while let Some(&formula) = pending.get(terms.len()) {
        let mut add = |children: &'f [Formula]| {
            let start = pending.len();
            let end = start
                .checked_add(children.len())
                .filter(|&n| n <= limits.max_formula_nodes)
                .ok_or(Error::LimitExceeded(Resource::FormulaNodes))?;
            budget.charge(children.len())?;
            pending.extend(children.iter())?;
            Ok::<_, Error>(start..end)
        };
        let term = match formula {
            Formula::True => Term::True,
            Formula::False => Term::False,
            Formula::State(id) => Term::State(graph.state_atom_index(*id)?),
            Formula::Edge(id) => Term::Edge(graph.edge_atom_index(*id)?),
            Formula::Not(child) => Term::Not(add(slice::from_ref(child.as_ref()))?.start),
            Formula::And(children) => Term::And(add(children)?),
            Formula::Or(children) => Term::Or(add(children)?),
            Formula::Implies(left, right) => Term::Implies(
                add(slice::from_ref(left.as_ref()))?.start,
                add(slice::from_ref(right.as_ref()))?.start,
            ),
            Formula::Always(child) => Term::Always(add(slice::from_ref(child.as_ref()))?.start),
            Formula::Eventually(child) => {
                Term::Eventually(add(slice::from_ref(child.as_ref()))?.start)
            }
            Formula::LeadsTo(left, right) => Term::LeadsTo(
                add(slice::from_ref(left.as_ref()))?.start,
                add(slice::from_ref(right.as_ref()))?.start,
            ),
        };
        terms.push(term)?;
    }
    Ok(terms)
}
