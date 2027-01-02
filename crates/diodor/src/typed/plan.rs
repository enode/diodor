//! Work out the variables' types and compile the specification for them.

use std::rc::Rc;

use diodor_model::{Model, Predicate, Term};
use diodor_syntax::Expr;
use diodor_values::{Native, Value};

use super::action::Step;
use super::compile::{Compiler, Place, Successor};
use super::graph::{Graph, Node, Op, Word, high, to_int};
use super::layout::{Layout, Leaf, Type, clamp, encode, same, widen};
use super::lookup::Lookup;
use super::scope::Scope;
use super::separate::{Relation, Roots, is_truth, separate};
use super::symmetry::{Group, RowGroup};
use super::value::Val;
use super::{Decline, Guess, Result};

/// Rounds before the bounds of a growing integer are widened to constants
/// that the relation compares with, and before they are given up.
const SMALL_ROUNDS: usize = 6;
const CONSTANT_ROUNDS: usize = 9;
const MAX_ROUNDS: usize = 40;
/// Successors that one step of the relation is unrolled to.
const MAX_BRANCHES: usize = 20_000;
/// Words of a row, including spare ones.
pub(super) const MAX_WORDS: usize = 16;

/// A specification compiled for a layout of its variables.
#[derive(Debug)]
pub(super) struct Plan {
    pub(super) ops: Vec<Op>,
    /// Nodes kept as one bit for each state.
    pub(super) truth: Vec<bool>,
    /// Nodes whose words can need more than 64 bits.
    pub(super) wide: Vec<bool>,
    /// The tables of the nodes that look up a value.
    pub(super) lookups: Vec<Option<Lookup>>,
    pub(super) leaves: Vec<Leaf>,
    pub(super) words: usize,
    pub(super) roots: Roots<Relation>,
    /// The initial states' rows, one after another.
    pub(super) initial: Vec<u64>,
    /// Permutations that lead to states that count as the same.
    pub(super) symmetry: Option<RowGroup>,
    /// Whether a larger guess could help a state that fails.
    pub(super) guessed: bool,
}

/// What the types are inferred from and checked against.
pub(super) struct Subject<'m, 'p, 'n> {
    pub(super) model: &'m Model<'m, 'p, 'm, 'm>,
    pub(super) native: Native<'n>,
    /// Each initial state's values, in the order of the variables' slots.
    pub(super) initial: &'m [Vec<Value>],
    pub(super) group: Option<&'m Group>,
    pub(super) guess: Option<Guess>,
}

/// A plan and the types it was compiled for.
pub(super) struct Draft {
    types: Vec<Type>,
    plan: Plan,
}

impl Draft {
    /// The plan for the initial states it was compiled for.
    pub(super) fn into_plan(self) -> Plan {
        self.plan
    }

    /// The rows of other initial states, if the plan is right for them too.
    pub(super) fn pack(&self, initial: &[Vec<Value>]) -> Option<Vec<u64>> {
        // A set that converts items is part of what a plan is compiled for.
        if initial.iter().flatten().any(Value::holds_converting) {
            return None;
        }
        rows(&self.types, &self.plan.leaves, self.plan.words, initial)
    }
}

struct Compiled {
    /// Whether every successor fits the types. One that does not has no writes.
    is_complete: bool,
    step: Step<Vec<(u32, Node)>>,
    layout: Layout,
}

pub(super) fn compile(subject: &Subject<'_, '_, '_>) -> Result<Draft> {
    let mut compiler = Compiler::new(subject.model, subject.native, subject.group);
    if let Some(guess) = subject.guess {
        compiler.build.bounds.longest = guess.length;
        compiler.build.bounds.bits = Some(guess.bits);
    }
    let mut types = initial_types(&mut compiler, subject.initial)?;
    if let Some(group) = subject.group {
        group.close(&mut compiler.build, &mut types)?;
    }
    let Predicate::Expression(next) = &subject.model.behavior.next.action else {
        return Err(Decline("constant next-state relation"));
    };
    for round in 0..MAX_ROUNDS {
        let (relation, mut grown) = compile_round(&mut compiler, next, &types)?;
        if let Some(group) = subject.group {
            group.close(&mut compiler.build, &mut grown)?;
        }
        let settled =
            relation.is_complete && grown.iter().zip(&types).all(|(new, old)| same(new, old));
        if settled {
            let plan = finish(compiler, subject, &types, relation)?;
            return Ok(Draft { types, plan });
        }
        if round >= SMALL_ROUNDS {
            let constants = if round < CONSTANT_ROUNDS {
                compared_constants(&compiler.build.graph)
            } else {
                Vec::new()
            };
            for (new, old) in grown.iter_mut().zip(&types) {
                widen(new, old, &constants);
                compiler.build.lengthen(new, old)?;
                if let Some(bits) = compiler.build.bounds.bits {
                    clamp(new, bits);
                }
            }
        }
        types = grown;
    }
    Err(Decline("variables whose types keep growing"))
}

fn initial_types(compiler: &mut Compiler<'_, '_, '_>, states: &[Vec<Value>]) -> Result<Vec<Type>> {
    let first = states.first().ok_or(Decline("no initial state"))?;
    let mut types: Vec<Type> = first
        .iter()
        .map(|value| compiler.build.type_of(&Val::Const(value.clone())))
        .collect::<Result<_>>()?;
    for (slot, known) in types.iter_mut().enumerate() {
        let mut leaves = scratch(compiler, known);
        for state in states {
            let value = state.get(slot).ok_or(Decline("incomplete initial state"))?;
            let converts = value.holds_converting();
            compiler.build.converts |= converts;
            let mut row = [0; MAX_WORDS];
            if !converts
                && leaves.words() <= MAX_WORDS
                && encode(known, value, &mut leaves.leaves.iter(), &mut row).is_some()
            {
                continue;
            }
            let own = compiler.build.type_of(&Val::Const(value.clone()))?;
            *known = compiler.build.join_types(known, &own)?;
            leaves = scratch(compiler, known);
            if leaves.words() > MAX_WORDS {
                return Err(Decline("large variable"));
            }
        }
    }
    Ok(types)
}

fn scratch(compiler: &mut Compiler<'_, '_, '_>, of: &Type) -> Layout {
    let mut layout = Layout::default();
    compiler.build.read(of, &mut layout);
    layout
}

/// Compile the relation once, and return the types its successors need.
fn compile_round<'m, 'p>(
    compiler: &mut Compiler<'m, 'p, '_>,
    next: &'m Term<'m, 'p>,
    types: &[Type],
) -> Result<(Compiled, Vec<Type>)> {
    compiler.restart();
    let mut layout = Layout::default();
    let mut starts = Vec::with_capacity(types.len());
    for of in types {
        starts.push(u32::try_from(layout.leaves.len()).map_err(|_| Decline("large state"))?);
        let value = compiler.build.read(of, &mut layout);
        compiler.variables.push(value);
    }
    if layout.words() > MAX_WORDS {
        return Err(Decline("large state"));
    }
    let place = Place {
        scope: compiler.term_scope(next)?,
        successor: Rc::new(vec![None; types.len()]),
        primed: false,
        splits: true,
    };
    let mut grown = types.to_vec();
    let mut branches = 0;
    let mut is_complete = true;
    // Only states that meet the constraints have successors, which can bound
    // what the variables hold.
    let constraints = compiler.model.constraints.iter();
    let constraints = conditions(compiler, constraints.map(|one| &one.predicate))?;
    let step = compiler.assuming_all(&constraints, |compiler| {
        compiler.action(next.expression, &place, &mut |this, successor| {
            branches += 1;
            if branches > MAX_BRANCHES {
                return Err(Decline("next-state relation with many branches"));
            }
            let writes = emit(this, successor, (types, &starts), &mut grown)?;
            is_complete &= writes.is_some();
            Ok(Step::Emit(writes.unwrap_or_default()))
        })
    })?;
    let relation = Compiled {
        is_complete,
        step,
        layout,
    };
    Ok((relation, grown))
}

/// The writes of a successor, or nothing if it does not fit the types.
fn emit(
    compiler: &mut Compiler<'_, '_, '_>,
    successor: &Successor,
    (types, starts): (&[Type], &[u32]),
    grown: &mut [Type],
) -> Result<Option<Vec<(u32, Node)>>> {
    let mut writes = Vec::new();
    let mut all_fit = true;
    for (slot, value) in successor.iter().enumerate() {
        let value = value
            .as_ref()
            .ok_or(Decline("successor that leaves a variable unassigned"))?;
        let own = compiler.build.type_of(value)?;
        let mut joined = compiler.build.join_types(&grown[slot], &own)?;
        if let Some(bits) = compiler.build.bounds.bits {
            compiler.build.bounds.guessed |= clamp(&mut joined, bits);
        }
        let fits = same(&joined, &types[slot]);
        grown[slot] = joined;
        all_fit &= fits;
        if fits {
            let mut at = starts[slot];
            compiler
                .build
                .write(&types[slot], value, &mut at, &mut writes)?;
        }
    }
    Ok(all_fit.then_some(writes))
}

/// Integers near those that the relation compares with, in order.
fn compared_constants(graph: &Graph) -> Vec<i64> {
    let mut constants = Vec::new();
    for op in graph.ops() {
        let Op::Less(a, b) = op else {
            continue;
        };
        for node in [*a, *b] {
            if let Some(word) = graph.known(node)
                && high(word) == 0
            {
                let value = to_int(word);
                constants.extend([value.saturating_sub(1), value, value.saturating_add(1)]);
            }
        }
    }
    constants.sort_unstable();
    constants.dedup();
    constants
}

/// Decline what compiled into something that TLC evaluates in another way.
fn check(compiler: &mut Compiler<'_, '_, '_>) -> Result<()> {
    compiler.within_limits()?;
    if compiler.build.converts && compiler.build.mixes {
        return Err(Decline("test against a set that TLC does not list"));
    }
    if !compiler.build.wrong_kinds.is_empty() {
        return Err(Decline("operand of several kinds"));
    }
    if compiler.uneven {
        return Err(Decline("model values that are not treated alike"));
    }
    if compiler.printed() {
        return Err(Decline("constant that prints"));
    }
    Ok(())
}

fn finish<'m, 'p>(
    mut compiler: Compiler<'m, 'p, '_>,
    subject: &Subject<'m, 'p, '_>,
    types: &[Type],
    Compiled { step, layout, .. }: Compiled,
) -> Result<Plan> {
    let model = subject.model;
    let constraints = model
        .constraints
        .iter()
        .map(|selection| &selection.predicate);
    let constraints = conditions(&mut compiler, constraints)?;
    let invariants = model
        .invariants
        .iter()
        .map(|selection| &selection.predicate);
    let invariants = conditions(&mut compiler, invariants)?;
    check(&mut compiler)?;
    let words = layout.words();
    let initial = rows(types, &layout.leaves, words, subject.initial);
    let initial = initial.ok_or(Decline("initial state"))?;
    let symmetry = subject
        .group
        .map(|group| group.on_rows(subject.native, types, &layout.leaves, words))
        .transpose()?;
    let mut used = Vec::new();
    step.each_node(&mut |node| used.push(node));
    used.extend(constraints.iter().chain(&invariants).copied());
    let (ops, names) = reachable(&compiler.build.graph, &used);
    let rename =
        |nodes: &[Node]| -> Vec<Node> { nodes.iter().map(|node| names[node.index()]).collect() };
    let (graph, mut roots) = separate(
        &ops,
        rename_step(step, &names),
        &rename(&constraints),
        &rename(&invariants),
    );
    // Values that only mattered for their failures are gone now.
    let mut used = Vec::new();
    roots.each_node(&mut |node| used.push(*node));
    let (ops, names) = reachable(&graph, &used);
    roots.each_node(&mut |node| *node = names[node.index()]);
    let (truth, wide) = forms(&ops, &layout.leaves);
    let lookup = |op: &Op| match op {
        Op::Table(_, entries) => Some(Lookup::new(entries)),
        _ => None,
    };
    let lookups = ops.iter().map(lookup).collect();
    Ok(Plan {
        roots,
        leaves: layout.leaves,
        ops,
        truth,
        wide,
        lookups,
        words,
        initial,
        symmetry,
        guessed: compiler.build.bounds.guessed,
    })
}

/// Pack states one after another, unless a value does not fit its type.
fn rows(types: &[Type], leaves: &[Leaf], words: usize, states: &[Vec<Value>]) -> Option<Vec<u64>> {
    let mut rows = vec![0; words * states.len()];
    for (state, row) in states.iter().zip(rows.chunks_exact_mut(words)) {
        let mut leaves = leaves.iter();
        for (of, value) in types.iter().zip(state) {
            encode(of, value, &mut leaves, row)?;
        }
    }
    Some(rows)
}

fn conditions<'m, 'p: 'm>(
    compiler: &mut Compiler<'m, 'p, '_>,
    predicates: impl Iterator<Item = &'m Predicate<'m, 'p>>,
) -> Result<Vec<Node>> {
    let mut nodes = Vec::new();
    for predicate in predicates {
        let Predicate::Expression(term) = predicate else {
            return Err(Decline("configured constant condition"));
        };
        let scope: Scope<'m, 'p> = compiler.term_scope(term)?;
        let place = Place {
            scope,
            successor: Rc::new(Vec::new()),
            primed: false,
            splits: false,
        };
        let expression: &'m Expr<'p> = term.expression;
        let node = compiler.condition(expression, &place)?;
        if !compiler.build.graph.is_true(node) {
            nodes.push(node);
        }
    }
    Ok(nodes)
}

/// The nodes that are used, numbered from zero, and every node's new name.
fn reachable(graph: &Graph, roots: &[Node]) -> (Vec<Op>, Vec<Node>) {
    let mut used = vec![false; graph.len()];
    for node in roots {
        used[node.index()] = true;
    }
    // Operands always come before the nodes that use them.
    for at in (0..graph.len()).rev() {
        if used[at] {
            for operand in graph.ops()[at].operands().into_iter().flatten() {
                used[operand.index()] = true;
            }
        }
    }
    let mut names = vec![Node(0); graph.len()];
    let mut ops = Vec::new();
    for (at, op) in graph.ops().iter().enumerate() {
        if used[at] {
            names[at] = Node(u32::try_from(ops.len()).unwrap_or(u32::MAX));
            ops.push(op.renamed(|node| names[node.index()]));
        }
    }
    (ops, names)
}

fn rename_step(step: Step<Vec<(u32, Node)>>, names: &[Node]) -> Step<Vec<(u32, Node)>> {
    match step {
        Step::All(steps) => Step::All(
            steps
                .into_iter()
                .map(|step| rename_step(step, names))
                .collect(),
        ),
        Step::When(condition, step) => Step::When(
            names[condition.index()],
            Box::new(rename_step(*step, names)),
        ),
        Step::Times(count, step) => {
            Step::Times(names[count.index()], Box::new(rename_step(*step, names)))
        }
        Step::Emit(writes) => Step::Emit(
            writes
                .into_iter()
                .map(|(leaf, node)| (leaf, names[node.index()]))
                .collect(),
        ),
    }
}

/// Which nodes are truth values, and which can need two words.
fn forms(ops: &[Op], leaves: &[Leaf]) -> (Vec<bool>, Vec<bool>) {
    let (mut truth, mut wide) = (Vec::with_capacity(ops.len()), Vec::with_capacity(ops.len()));
    let long = |word: &Word| high(*word) != 0;
    for op in ops {
        truth.push(match op {
            Op::And(..) | Op::Or(..) | Op::Not(_) | Op::Eq(..) | Op::Less(..) | Op::Bit(..) => true,
            Op::Select(_, a, b) => {
                let (one, other): (bool, bool) = (truth[a.index()], truth[b.index()]);
                let (two, both) = (other || is_truth(&ops[b.index()]), one && other);
                both || (one && two) || (other && is_truth(&ops[a.index()]))
            }
            _ => false,
        });
        let is_wide = |node: &Node| wide[node.index()];
        wide.push(match op {
            Op::Const(word) => long(word),
            Op::Leaf(leaf) => usize::try_from(*leaf)
                .ok()
                .and_then(|leaf| leaves.get(leaf))
                .is_some_and(|leaf| leaf.width > 64),
            Op::Table(_, table) => table.iter().flatten().any(long),
            Op::Remap(_, positions) => positions.iter().any(|position| *position >= 64),
            Op::Select(_, a, b) | Op::Join(a, b) => is_wide(a) || is_wide(b),
            Op::Meet(a, b) => is_wide(a) && is_wide(b),
            Op::Without(a, _) => is_wide(a),
            _ => false,
        });
    }
    (truth, wide)
}
