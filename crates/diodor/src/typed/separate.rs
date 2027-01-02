//! Separate what a node's value is from where evaluating it fails.
//!
//! The compiler marks failures on the values they belong to. Here, each failure
//! becomes a condition of its own, which is tested once for each place that
//! uses the value, and the values need no marks.

use super::action::Step;
use super::graph::{Graph, Node, Op, to_int};
use super::member::INT;

/// A condition or value to use, and the condition under which it fails.
#[derive(Clone, Copy, Debug)]
pub(super) struct Check {
    pub(super) value: Node,
    pub(super) fails: Option<Node>,
}

/// The leaves of a successor that change.
#[derive(Debug)]
pub(super) struct Writes {
    pub(super) leaves: Vec<(u32, Node)>,
    pub(super) fails: Option<Node>,
}

/// The relation with separate failures.
pub(super) type Relation = Step<Writes, Check>;

/// Compiled conditions and the relation, as nodes of one graph.
#[derive(Debug)]
pub(super) struct Roots<S> {
    pub(super) step: S,
    pub(super) constraints: Vec<Check>,
    pub(super) invariants: Vec<Check>,
}

#[derive(Debug)]
struct Separator {
    graph: Graph,
    /// The new form of each node so far.
    checks: Vec<Check>,
}

/// Rebuild the operations, of which each comes after its operands.
pub(super) fn separate(
    ops: &[Op],
    step: Step<Vec<(u32, Node)>>,
    constraints: &[Node],
    invariants: &[Node],
) -> (Graph, Roots<Relation>) {
    let mut separator = Separator {
        graph: Graph::default(),
        checks: Vec::with_capacity(ops.len()),
    };
    for op in ops {
        let value = separator.value(op);
        let fails = separator.fails(op, value);
        separator.checks.push(Check { value, fails });
    }
    let all = |separator: &Separator, nodes: &[Node]| {
        let checks = nodes.iter().map(|node| separator.check(*node));
        checks.collect()
    };
    let roots = Roots {
        constraints: all(&separator, constraints),
        invariants: all(&separator, invariants),
        step: separator.step(step),
    };
    (separator.graph, roots)
}

impl Separator {
    fn check(&self, node: Node) -> Check {
        self.checks[node.index()]
    }

    fn value(&mut self, op: &Op) -> Node {
        let op = op.renamed(|node| self.check(node).value);
        let graph = &mut self.graph;
        match op {
            Op::After(_, value) => value,
            Op::Fail => graph.constant(0),
            Op::And(a, b) => graph.and(a, b),
            Op::Or(a, b) => graph.or(a, b),
            Op::Not(a) => graph.not(a),
            Op::Select(condition, a, b) => graph.select(condition, a, b),
            Op::Eq(a, b) => graph.eq(a, b),
            Op::Join(a, b) => graph.join(a, b),
            Op::Meet(a, b) => graph.meet(a, b),
            Op::Table(index, entries) => {
                let entries = entries.iter().map(|entry| entry.or(Some(0))).collect();
                graph.table(index, entries)
            }
            Op::Arith(arith, a, b, _) => graph.add(Op::Arith(arith, a, b, false)),
            op => graph.add(op),
        }
    }

    fn fails(&mut self, op: &Op, value: Node) -> Option<Node> {
        let of = |node: Node| self.checks[node.index()].fails;
        match op {
            Op::Fail => Some(self.graph.truth(true)),
            Op::And(a, b) => {
                let (first, second, a) = (of(*a), of(*b), self.check(*a).value);
                let second = second.map(|fails| self.graph.and(a, fails));
                self.either(first, second)
            }
            Op::Or(a, b) => {
                let (first, second, a) = (of(*a), of(*b), self.check(*a).value);
                let second = second.map(|fails| {
                    let otherwise = self.graph.not(a);
                    self.graph.and(otherwise, fails)
                });
                self.either(first, second)
            }
            Op::Select(condition, a, b) => {
                let (first, one, other) = (of(*condition), of(*a), of(*b));
                let condition = self.check(*condition).value;
                let side = if one == other {
                    one
                } else {
                    let one = one.map(|fails| self.graph.and(condition, fails));
                    let other = other.map(|fails| {
                        let otherwise = self.graph.not(condition);
                        self.graph.and(otherwise, fails)
                    });
                    self.either(one, other)
                };
                self.either(first, side)
            }
            Op::Table(index, entries) => {
                let own = entries.contains(&None).then(|| {
                    let missing = entries
                        .iter()
                        .map(|entry| Some(u128::from(entry.is_none())));
                    let index = self.check(*index).value;
                    self.graph.table(index, missing.collect())
                });
                let first = self.checks[index.index()].fails;
                self.either(first, own)
            }
            Op::Arith(_, a, b, overflows) => {
                let first = (of(*a), of(*b));
                let own = overflows.then(|| {
                    let (least, most) = (self.graph.int(INT.0), self.graph.int(INT.1));
                    let (low, high) = (self.graph.less(value, least), self.graph.less(most, value));
                    self.graph.or(low, high)
                });
                let operands = self.either(first.0, first.1);
                self.either(operands, own)
            }
            op => {
                let mut all = None;
                for operand in op.operands().into_iter().flatten() {
                    let fails = self.check(operand).fails;
                    all = self.either(all, fails);
                }
                all
            }
        }
    }

    fn either(&mut self, a: Option<Node>, b: Option<Node>) -> Option<Node> {
        let fails = match (a, b) {
            (Some(a), Some(b)) => self.graph.or(a, b),
            (a, b) => a.or(b)?,
        };
        (!self.graph.is_false(fails)).then_some(fails)
    }

    fn step(&mut self, step: Step<Vec<(u32, Node)>>) -> Relation {
        match step {
            Step::All(steps) => Step::All(steps.into_iter().map(|step| self.step(step)).collect()),
            Step::When(condition, step) => {
                Step::When(self.check(condition), Box::new(self.step(*step)))
            }
            Step::Times(count, step) => Step::Times(self.check(count), Box::new(self.step(*step))),
            Step::Emit(writes) => {
                let mut fails = None;
                let mut leaves = Vec::with_capacity(writes.len());
                for (leaf, node) in writes {
                    let check = self.check(node);
                    fails = self.either(fails, check.fails);
                    leaves.push((leaf, check.value));
                }
                Step::Emit(Writes { leaves, fails })
            }
        }
    }
}

impl Roots<Relation> {
    /// Call `each` for every node that is used directly.
    pub(super) fn each_node(&mut self, each: &mut impl FnMut(&mut Node)) {
        for check in self.constraints.iter_mut().chain(&mut self.invariants) {
            check.each_node(each);
        }
        self.step.each_node(each);
    }
}

impl Check {
    fn each_node(&mut self, each: &mut impl FnMut(&mut Node)) {
        each(&mut self.value);
        self.fails.iter_mut().for_each(each);
    }
}

impl Relation {
    fn each_node(&mut self, each: &mut impl FnMut(&mut Node)) {
        match self {
            Self::All(steps) => steps.iter_mut().for_each(|step| step.each_node(each)),
            Self::When(check, step) | Self::Times(check, step) => {
                check.each_node(each);
                step.each_node(each);
            }
            Self::Emit(writes) => {
                writes.leaves.iter_mut().for_each(|(_, node)| each(node));
                writes.fails.iter_mut().for_each(each);
            }
        }
    }
}

/// Whether an integer constant is its own truth value.
pub(super) fn is_truth(op: &Op) -> bool {
    matches!(op, Op::Const(word) if matches!(to_int(*word), 0 | 1))
}
