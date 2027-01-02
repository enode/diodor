//! Hash-consed expression graph over machine words, folded as it is built.
//!
//! A node has one value per state. It can also *fail*, where TLC would report
//! an evaluation error. Folding never drops a node that can fail.

use std::collections::HashMap;
use std::sync::Arc;

/// A node's value: a truth value, an index, an offset integer or a bit set.
pub(super) type Word = u128;

/// Words a table maps its index to. `None` is a failure.
pub(super) type Table = Arc<[Option<Word>]>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct Node(pub(super) u32);

impl Node {
    pub(super) fn index(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum Op {
    Const(Word),
    /// A field of the packed state row.
    Leaf(u32),
    And(Node, Node),
    Or(Node, Node),
    Not(Node),
    Select(Node, Node, Node),
    Eq(Node, Node),
    Less(Node, Node),
    /// Integer arithmetic, and whether the result can overflow 32 bits. A
    /// divisor is always positive.
    Arith(Arith, Node, Node, bool),
    /// Add a constant that cannot overflow.
    Offset(Node, i64),
    Meet(Node, Node),
    Join(Node, Node),
    Without(Node, Node),
    Bit(Node, u8),
    Table(Node, Table),
    /// `a * k + b`, the index of a pair.
    Radix(Node, u32, Node),
    /// Move each bit of a set to its position in another universe.
    Remap(Node, Arc<[u8]>),
    Count(Node),
    /// The value of the second node, failing where either one fails.
    After(Node, Node),
    Fail,
}

impl Op {
    pub(super) const fn operands(&self) -> [Option<Node>; 3] {
        match self {
            Self::Const(_) | Self::Leaf(_) | Self::Fail => [None, None, None],
            Self::Not(a)
            | Self::Offset(a, _)
            | Self::Bit(a, _)
            | Self::Table(a, _)
            | Self::Remap(a, _)
            | Self::Count(a) => [Some(*a), None, None],
            Self::Select(a, b, c) => [Some(*a), Some(*b), Some(*c)],
            Self::And(a, b)
            | Self::Or(a, b)
            | Self::Eq(a, b)
            | Self::Less(a, b)
            | Self::Arith(_, a, b, _)
            | Self::Meet(a, b)
            | Self::Join(a, b)
            | Self::Without(a, b)
            | Self::Radix(a, _, b)
            | Self::After(a, b) => [Some(*a), Some(*b), None],
        }
    }

    /// The same operation on other operands.
    pub(super) fn renamed(&self, to: impl Fn(Node) -> Node) -> Self {
        match self {
            Self::Const(_) | Self::Leaf(_) | Self::Fail => self.clone(),
            Self::Not(a) => Self::Not(to(*a)),
            Self::Offset(a, by) => Self::Offset(to(*a), *by),
            Self::Bit(a, at) => Self::Bit(to(*a), *at),
            Self::Table(a, table) => Self::Table(to(*a), Arc::clone(table)),
            Self::Remap(a, positions) => Self::Remap(to(*a), Arc::clone(positions)),
            Self::Count(a) => Self::Count(to(*a)),
            Self::Select(a, b, c) => Self::Select(to(*a), to(*b), to(*c)),
            Self::And(a, b) => Self::And(to(*a), to(*b)),
            Self::Or(a, b) => Self::Or(to(*a), to(*b)),
            Self::Eq(a, b) => Self::Eq(to(*a), to(*b)),
            Self::Less(a, b) => Self::Less(to(*a), to(*b)),
            Self::Arith(op, a, b, overflows) => Self::Arith(*op, to(*a), to(*b), *overflows),
            Self::Meet(a, b) => Self::Meet(to(*a), to(*b)),
            Self::Join(a, b) => Self::Join(to(*a), to(*b)),
            Self::Without(a, b) => Self::Without(to(*a), to(*b)),
            Self::Radix(a, size, b) => Self::Radix(to(*a), *size, to(*b)),
            Self::After(a, b) => Self::After(to(*a), to(*b)),
        }
    }
}

/// Integers are stored in two's complement in the low 64 bits.
pub(super) fn from_int(value: i64) -> Word {
    Word::from(value.cast_unsigned())
}

pub(super) fn to_int(word: Word) -> i64 {
    low(word).cast_signed()
}

pub(super) fn low(word: Word) -> u64 {
    u64::try_from(word & Word::from(u64::MAX)).unwrap_or(u64::MAX)
}

pub(super) fn high(word: Word) -> u64 {
    low(word >> 64)
}

/// Bits outside the universe are dropped. Only states whose value is not used
/// have them.
pub(super) fn remap_bits(word: Word, to: &[u8]) -> Word {
    to.iter()
        .enumerate()
        .filter(|(from, _)| (word >> from) & 1 == 1)
        .fold(0, |out, (_, to)| out | (1 << to))
}

#[derive(Debug, Default)]
pub(super) struct Graph {
    ops: Vec<Op>,
    fails: Vec<bool>,
    /// Nodes that fail where another one does and are true elsewhere, by that
    /// other node.
    failures: HashMap<Node, Node>,
    /// Nodes on the longest path below each node, and the longest of all.
    depths: Vec<usize>,
    deepest: usize,
    known: HashMap<Op, Node>,
    /// Sets that were moved before, which other sets can share.
    remapped: HashMap<(Node, Arc<[u8]>), Node>,
}

impl Graph {
    pub(super) const fn len(&self) -> usize {
        self.ops.len()
    }

    /// How deep evaluating a node can recurse.
    pub(super) const fn deepest(&self) -> usize {
        self.deepest
    }

    pub(super) fn op(&self, node: Node) -> &Op {
        &self.ops[node.index()]
    }

    pub(super) fn ops(&self) -> &[Op] {
        &self.ops
    }

    pub(super) fn failure_of(&self, node: Node) -> Option<Node> {
        self.failures.get(&node).copied()
    }

    pub(super) fn set_failure(&mut self, node: Node, failure: Node) {
        self.failures.insert(node, failure);
    }

    /// Whether evaluating `node` can fail in some state.
    pub(super) fn can_fail(&self, node: Node) -> bool {
        self.fails[node.index()]
    }

    pub(super) fn add(&mut self, op: Op) -> Node {
        if let Some(&node) = self.known.get(&op) {
            return node;
        }
        let node = Node(u32::try_from(self.ops.len()).unwrap_or(u32::MAX));
        self.fails.push(self.op_can_fail(&op));
        let operands = op.operands().into_iter().flatten();
        let below = operands.map(|node| self.depths[node.index()]).max();
        let depth = below.map_or(1, |below| below + 1);
        self.depths.push(depth);
        self.deepest = self.deepest.max(depth);
        self.ops.push(op.clone());
        self.known.insert(op, node);
        node
    }

    fn op_can_fail(&self, op: &Op) -> bool {
        let own = match op {
            Op::Fail => true,
            Op::Arith(_, _, _, overflows) => *overflows,
            Op::Table(_, table) => table.contains(&None),
            _ => false,
        };
        own || op
            .operands()
            .into_iter()
            .flatten()
            .any(|node| self.can_fail(node))
    }

    pub(super) fn constant(&mut self, word: Word) -> Node {
        self.add(Op::Const(word))
    }

    pub(super) fn truth(&mut self, value: bool) -> Node {
        self.constant(Word::from(value))
    }

    pub(super) fn int(&mut self, value: i64) -> Node {
        self.constant(from_int(value))
    }

    pub(super) fn fail(&mut self) -> Node {
        self.add(Op::Fail)
    }

    pub(super) fn known(&self, node: Node) -> Option<Word> {
        match self.op(node) {
            Op::Const(word) => Some(*word),
            _ => None,
        }
    }

    pub(super) fn is_true(&self, node: Node) -> bool {
        self.known(node) == Some(1)
    }

    pub(super) fn is_false(&self, node: Node) -> bool {
        self.known(node) == Some(0)
    }

    /// `node`, failing also where `first` fails.
    pub(super) fn after(&mut self, first: Node, node: Node) -> Node {
        if !self.can_fail(first) || first == node || matches!(self.op(node), Op::Fail) {
            return node;
        }
        self.add(Op::After(first, node))
    }

    /// The node whose value this one has, if its failures do not matter.
    pub(super) fn bare(&self, mut node: Node) -> Node {
        while let Op::After(_, value) = self.op(node) {
            node = *value;
        }
        node
    }

    pub(super) fn and(&mut self, a: Node, b: Node) -> Node {
        if self.is_false(a) || self.is_true(b) || a == b {
            return a;
        }
        if self.is_true(a) || (self.is_false(b) && !self.can_fail(a)) {
            return b;
        }
        match *self.op(b) {
            Op::And(x, y) if a == x || (a == y && !self.can_fail(a)) => return b,
            _ => {}
        }
        match *self.op(a) {
            Op::And(x, y) if (b == x || b == y) && !self.can_fail(a) => return a,
            _ => {}
        }
        self.add(Op::And(a, b))
    }

    pub(super) fn or(&mut self, a: Node, b: Node) -> Node {
        if self.is_true(a) || self.is_false(b) || a == b {
            return a;
        }
        if self.is_false(a) || (self.is_true(b) && !self.can_fail(a)) {
            return b;
        }
        if !self.can_fail(a) && !self.can_fail(b) {
            // `a \/ b` where one is part of the other.
            for (whole, part) in [(a, b), (b, a)] {
                match *self.op(whole) {
                    Op::Or(x, y) if part == x || part == y => return whole,
                    Op::And(x, y) if part == x || part == y => return part,
                    _ => {}
                }
            }
        }
        self.add(Op::Or(a, b))
    }

    pub(super) fn not(&mut self, a: Node) -> Node {
        if let Some(word) = self.known(a) {
            return self.constant(word ^ 1);
        }
        match *self.op(a) {
            Op::Not(inner) => inner,
            Op::Fail => a,
            _ => self.add(Op::Not(a)),
        }
    }

    pub(super) fn select(&mut self, condition: Node, a: Node, b: Node) -> Node {
        match self.known(condition) {
            Some(0) => b,
            Some(_) => a,
            None if a == b => self.after(condition, a),
            None => self.add(Op::Select(condition, a, b)),
        }
    }

    pub(super) fn eq(&mut self, a: Node, b: Node) -> Node {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.truth(x == y);
        }
        if a == b {
            let yes = self.truth(true);
            return self.after(a, yes);
        }
        // Constants go second, which the evaluator has a shorter loop for.
        let (a, b) = if self.known(a).is_some() || (a > b && self.known(b).is_none()) {
            (b, a)
        } else {
            (a, b)
        };
        self.add(Op::Eq(a, b))
    }

    pub(super) fn less(&mut self, a: Node, b: Node) -> Node {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.truth(to_int(x) < to_int(y));
        }
        self.add(Op::Less(a, b))
    }

    pub(super) fn offset(&mut self, a: Node, by: i64) -> Node {
        if by == 0 {
            return a;
        }
        if let Some(word) = self.known(a) {
            return self.int(to_int(word).wrapping_add(by));
        }
        match *self.op(a) {
            Op::Offset(inner, first) => self.offset(inner, first.wrapping_add(by)),
            _ => self.add(Op::Offset(a, by)),
        }
    }

    pub(super) fn meet(&mut self, a: Node, b: Node) -> Node {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.constant(x & y);
        }
        if a == b || (self.is_false(a) && !self.can_fail(b)) {
            return a;
        }
        if self.is_false(b) && !self.can_fail(a) {
            return b;
        }
        self.add(Op::Meet(a, b))
    }

    pub(super) fn join(&mut self, a: Node, b: Node) -> Node {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.constant(x | y);
        }
        if self.is_false(a) {
            return b;
        }
        if self.is_false(b) || a == b {
            return a;
        }
        self.add(Op::Join(a, b))
    }

    pub(super) fn without(&mut self, a: Node, b: Node) -> Node {
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.constant(x & !y);
        }
        if self.is_false(b) || (self.is_false(a) && !self.can_fail(b)) {
            return a;
        }
        self.add(Op::Without(a, b))
    }

    pub(super) fn bit(&mut self, a: Node, position: usize) -> Node {
        if let Some(word) = self.known(a) {
            return self.constant((word >> position) & 1);
        }
        self.add(Op::Bit(a, u8::try_from(position).unwrap_or(u8::MAX)))
    }

    pub(super) fn table(&mut self, index: Node, entries: Vec<Option<Word>>) -> Node {
        if entries.is_empty() {
            return self.fail();
        }
        if let Some(word) = self.known(index) {
            let entry = usize::try_from(word).ok().and_then(|i| entries.get(i));
            return match entry {
                Some(Some(word)) => self.constant(*word),
                _ => self.fail(),
            };
        }
        if let Some(Some(first)) = entries.first()
            && entries.iter().all(|entry| *entry == Some(*first))
        {
            let value = self.constant(*first);
            return self.after(index, value);
        }
        let identity = |(at, entry): (usize, &Option<Word>)| {
            entry.is_some_and(|word| usize::try_from(word) == Ok(at))
        };
        if entries.iter().enumerate().all(identity) {
            return index;
        }
        if let Op::Table(inner, first) = self.op(index) {
            let (inner, first) = (*inner, Arc::clone(first));
            let composed = first
                .iter()
                .map(|entry| {
                    let at = usize::try_from((*entry)?).ok()?;
                    *entries.get(at)?
                })
                .collect();
            return self.table(inner, composed);
        }
        self.add(Op::Table(index, entries.into()))
    }

    /// The index of a pair whose second part has `size` values.
    pub(super) fn radix(&mut self, a: Node, size: usize, b: Node) -> Node {
        if size == 1 {
            return self.after(b, a);
        }
        if self.is_false(a) {
            return b;
        }
        if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
            return self.constant(x * Word::try_from(size).unwrap_or(0) + y);
        }
        let size = u32::try_from(size).unwrap_or(u32::MAX);
        self.add(Op::Radix(a, size, b))
    }

    pub(super) fn remap(&mut self, a: Node, to: &Arc<[u8]>) -> Node {
        if to
            .iter()
            .enumerate()
            .all(|(from, &to)| from == usize::from(to))
        {
            return a;
        }
        if let Some(&node) = self.remapped.get(&(a, Arc::clone(to))) {
            return node;
        }
        let node = self.remap_parts(a, to);
        self.remapped.insert((a, Arc::clone(to)), node);
        node
    }

    fn remap_parts(&mut self, a: Node, to: &Arc<[u8]>) -> Node {
        match self.op(a).clone() {
            Op::Const(word) => self.constant(remap_bits(word, to)),
            Op::Table(index, entries) => {
                let mapped = entries
                    .iter()
                    .map(|entry| entry.map(|word| remap_bits(word, to)))
                    .collect();
                self.table(index, mapped)
            }
            Op::Join(x, y) => {
                let (x, y) = (self.remap(x, to), self.remap(y, to));
                self.join(x, y)
            }
            Op::Select(condition, x, y) => {
                let (x, y) = (self.remap(x, to), self.remap(y, to));
                self.select(condition, x, y)
            }
            Op::After(first, x) => {
                let x = self.remap(x, to);
                self.after(first, x)
            }
            Op::Fail => a,
            _ => self.add(Op::Remap(a, Arc::clone(to))),
        }
    }

    pub(super) fn count(&mut self, a: Node) -> Node {
        if let Some(word) = self.known(a) {
            return self.constant(Word::from(word.count_ones()));
        }
        self.add(Op::Count(a))
    }
}
