//! Evaluate a compiled specification for 64 states at a time.
//!
//! Each node has a column with one word per state, or one bit per state for a
//! truth value. A column is computed when a step first needs it. States where
//! TLC would report an error are marked in `fails`, and count only where the
//! node's value is used.

use super::action::Step;
use super::graph::{Arith, Node, Op, high, low, remap_bits};
use super::layout::Leaf;
use super::plan::Plan;
use super::times::MAX_TIMES;

/// States in one block.
pub(super) const BLOCK: usize = 64;

pub(super) type Column = [u64; BLOCK];

/// One bit for each state of a block.
type Mask = u64;

#[derive(Debug)]
pub(super) struct Machine<'c> {
    plan: &'c Plan,
    low: Vec<Option<Box<Column>>>,
    /// Words above 64 bits, for the nodes that have them.
    high: Vec<Option<Box<Column>>>,
    truth: Vec<Mask>,
    fails: Vec<Mask>,
    /// The block each column and mask was computed for.
    column_at: Vec<u32>,
    truth_at: Vec<u32>,
    block: u32,
    /// The rows of the block, by word.
    pub(super) rows: Vec<Column>,
    /// Whether a state that matters failed.
    pub(super) failed: bool,
}

/// A truth value for each state.
fn mask_of(column: &Column, test: impl Fn(u64) -> bool) -> Mask {
    column
        .iter()
        .enumerate()
        .fold(0, |mask, (at, word)| mask | (u64::from(test(*word)) << at))
}

fn mask_of_pair(a: &Column, b: &Column, test: impl Fn(u64, u64) -> bool) -> Mask {
    a.iter().zip(b).enumerate().fold(0, |mask, (at, (a, b))| {
        mask | (u64::from(test(*a, *b)) << at)
    })
}

fn each(out: &mut Column, a: &Column, op: impl Fn(u64) -> u64) {
    for (out, a) in out.iter_mut().zip(a) {
        *out = op(*a);
    }
}

fn each_pair(out: &mut Column, a: &Column, b: &Column, op: impl Fn(u64, u64) -> u64) {
    for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
        *out = op(*a, *b);
    }
}

const ZEROS: Column = [0; BLOCK];

impl<'c> Machine<'c> {
    pub(super) fn new(plan: &'c Plan) -> Self {
        let nodes = plan.ops.len();
        Self {
            plan,
            low: vec![None; nodes],
            high: vec![None; nodes],
            truth: vec![0; nodes],
            fails: vec![0; nodes],
            column_at: vec![0; nodes],
            truth_at: vec![0; nodes],
            block: 0,
            rows: vec![ZEROS; plan.words],
            failed: false,
        }
    }

    /// Start on the block of states in `rows`.
    pub(super) fn start(&mut self) {
        self.block = self.block.wrapping_add(1);
        if self.block == 0 {
            self.column_at.fill(0);
            self.truth_at.fill(0);
            self.block = 1;
        }
    }

    fn low(&self, node: Node) -> &Column {
        let node = self.plan.value_of[node.index()];
        self.low[node.index()].as_deref().unwrap_or(&ZEROS)
    }

    fn high(&self, node: Node) -> &Column {
        if self.plan.wide[node.index()] {
            let node = self.plan.value_of[node.index()];
            self.high[node.index()].as_deref().unwrap_or(&ZEROS)
        } else {
            &ZEROS
        }
    }

    fn fails(&self, node: Node) -> Mask {
        self.fails[node.index()]
    }

    /// The states in `live` where a condition holds.
    pub(super) fn holds(&mut self, node: Node, live: Mask) -> Mask {
        let mask = self.truth(node);
        self.failed |= self.fails(node) & live != 0;
        mask & live
    }

    fn truth(&mut self, node: Node) -> Mask {
        let at = node.index();
        if self.truth_at[at] == self.block {
            return self.truth[at];
        }
        let plan = self.plan;
        let (mask, fails) = match &plan.ops[at] {
            Op::Const(word) => (if *word == 0 { 0 } else { Mask::MAX }, 0),
            Op::And(a, b) => {
                let (x, fails) = (self.truth(*a), self.fails(*a));
                if x == 0 {
                    (0, fails)
                } else {
                    let y = self.truth(*b);
                    (x & y, fails | (x & self.fails(*b)))
                }
            }
            Op::Or(a, b) => {
                let (x, fails) = (self.truth(*a), self.fails(*a));
                if x == Mask::MAX {
                    (x, fails)
                } else {
                    let y = self.truth(*b);
                    (x | y, fails | (!x & self.fails(*b)))
                }
            }
            Op::Not(a) => (!self.truth(*a), self.fails(*a)),
            Op::After(a, b) if plan.truth[b.index()] => {
                self.touch(*a);
                (self.truth(*b), self.fails(*a) | self.fails(*b))
            }
            Op::Bit(a, position) => {
                self.column(*a);
                let words = if *position < 64 {
                    self.low(*a)
                } else {
                    self.high(*a)
                };
                let shift = position % 64;
                (
                    mask_of(words, |word| (word >> shift) & 1 == 1),
                    self.fails(*a),
                )
            }
            Op::Eq(a, b) => self.equal(*a, *b),
            Op::Less(a, b) => {
                self.column(*a);
                self.column(*b);
                let less = |x: u64, y: u64| x.cast_signed() < y.cast_signed();
                (
                    mask_of_pair(self.low(*a), self.low(*b), less),
                    self.fails(*a) | self.fails(*b),
                )
            }
            _ => {
                self.column(node);
                (mask_of(self.low(node), |word| word != 0), self.fails(node))
            }
        };
        self.truth[at] = mask;
        self.fails[at] = fails;
        self.truth_at[at] = self.block;
        mask
    }

    fn equal(&mut self, a: Node, b: Node) -> (Mask, Mask) {
        let plan = self.plan;
        if plan.truth[a.index()] && plan.truth[b.index()] {
            let (x, y) = (self.truth(a), self.truth(b));
            return (!(x ^ y), self.fails(a) | self.fails(b));
        }
        self.column(a);
        if let Op::Const(word) = &plan.ops[b.index()]
            && !plan.wide[a.index()]
        {
            let mask = if high(*word) == 0 {
                let word = low(*word);
                mask_of(self.low(a), |own| own == word)
            } else {
                0
            };
            return (mask, self.fails(a));
        }
        self.column(b);
        let mut mask = mask_of_pair(self.low(a), self.low(b), |x, y| x == y);
        if plan.wide[a.index()] || plan.wide[b.index()] {
            mask &= mask_of_pair(self.high(a), self.high(b), |x, y| x == y);
        }
        (mask, self.fails(a) | self.fails(b))
    }

    /// Compute whichever form a node is kept in, for its failures.
    fn touch(&mut self, node: Node) {
        if self.plan.truth[node.index()] {
            self.truth(node);
        } else {
            self.column(node);
        }
    }

    /// Compute the column of a node.
    fn column(&mut self, node: Node) {
        let at = node.index();
        if self.column_at[at] == self.block {
            return;
        }
        if let Op::After(first, value) = &self.plan.ops[at]
            && !self.plan.truth[at]
        {
            self.touch(*first);
            self.column(*value);
            self.fails[at] = self.fails(*first) | self.fails(*value);
            self.column_at[at] = self.block;
            return;
        }
        let mut out = self.low[at].take().unwrap_or_else(|| Box::new(ZEROS));
        if self.plan.truth[at] {
            let mask = self.truth(node);
            for (position, out) in out.iter_mut().enumerate() {
                *out = (mask >> position) & 1;
            }
        } else {
            let mut top =
                self.plan.wide[at].then(|| self.high[at].take().unwrap_or_else(|| Box::new(ZEROS)));
            self.fails[at] = self.compute(at, &mut out, top.as_deref_mut());
            self.high[at] = top;
        }
        self.low[at] = Some(out);
        self.column_at[at] = self.block;
    }

    /// Fill a column and return the states that fail.
    fn compute(&mut self, at: usize, out: &mut Column, top: Option<&mut Column>) -> Mask {
        let plan = self.plan;
        let op = &plan.ops[at];
        if let Op::Select(condition, a, b) = op {
            return self.compute_select((*condition, *a, *b), out, top);
        }
        let mut fails = 0;
        for operand in op.operands().into_iter().flatten() {
            self.column(operand);
            fails |= self.fails(operand);
        }
        match op {
            Op::Const(word) => {
                out.fill(low(*word));
                if let Some(top) = top {
                    top.fill(high(*word));
                }
            }
            Op::Leaf(leaf) => self.read(plan.leaves[to_index(*leaf)], out, top),
            Op::Offset(a, by) => {
                let by = by.cast_unsigned();
                each(out, self.low(*a), |word| word.wrapping_add(by));
            }
            Op::Radix(a, size, b) => {
                let size = u64::from(*size);
                each_pair(out, self.low(*a), self.low(*b), |a, b| {
                    a.wrapping_mul(size).wrapping_add(b)
                });
            }
            Op::Meet(a, b) => self.bitwise(*a, *b, out, top, |a, b| a & b),
            Op::Join(a, b) => self.bitwise(*a, *b, out, top, |a, b| a | b),
            Op::Without(a, b) => self.bitwise(*a, *b, out, top, |a, b| a & !b),
            Op::Count(a) => {
                each_pair(out, self.low(*a), self.high(*a), |low, high| {
                    u64::from(low.count_ones() + high.count_ones())
                });
            }
            Op::Arith(arith, a, b, overflows) => {
                self.arithmetic(*arith, *a, *b, out);
                if *overflows {
                    fails |= mask_of(out, |word| i32::try_from(word.cast_signed()).is_err());
                }
            }
            Op::Table(a, table) => fails |= self.look_up(*a, table, out, top),
            Op::Remap(a, positions) => self.remap(*a, positions, out, top),
            _ => {
                out.fill(0);
                fails = Mask::MAX;
            }
        }
        fails
    }

    fn compute_select(
        &mut self,
        (condition, a, b): (Node, Node, Node),
        out: &mut Column,
        top: Option<&mut Column>,
    ) -> Mask {
        let mask = self.truth(condition);
        let mut fails = self.fails(condition);
        if mask != 0 {
            self.column(a);
            fails |= mask & self.fails(a);
        }
        if mask != Mask::MAX {
            self.column(b);
            fails |= !mask & self.fails(b);
        }
        // A side that is not computed here is not read below either.
        let blend = |out: &mut Column, a: &Column, b: &Column| {
            for (position, ((out, a), b)) in out.iter_mut().zip(a).zip(b).enumerate() {
                let all = 0_u64.wrapping_sub((mask >> position) & 1);
                *out = (a & all) | (b & !all);
            }
        };
        blend(out, self.low(a), self.low(b));
        if let Some(top) = top {
            blend(top, self.high(a), self.high(b));
        }
        fails
    }

    fn read(&self, leaf: Leaf, out: &mut Column, top: Option<&mut Column>) {
        let words = &self.rows[leaf.word];
        if let Some(top) = top {
            let mask = leaf.mask();
            out.copy_from_slice(words);
            each(top, &self.rows[leaf.word + 1], |word| word & mask);
            return;
        }
        let (mask, by) = (leaf.mask(), leaf.low.cast_unsigned());
        each(out, words, |word| {
            ((word >> leaf.shift) & mask).wrapping_add(by)
        });
    }

    fn bitwise(
        &self,
        a: Node,
        b: Node,
        out: &mut Column,
        top: Option<&mut Column>,
        op: impl Fn(u64, u64) -> u64,
    ) {
        each_pair(out, self.low(a), self.low(b), &op);
        if let Some(top) = top {
            each_pair(top, self.high(a), self.high(b), &op);
        }
    }

    fn arithmetic(&self, arith: Arith, a: Node, b: Node, out: &mut Column) {
        let (a, b) = (self.low(a), self.low(b));
        let floor = |divide: fn(i64, i64) -> i64| {
            move |a: u64, b: u64| {
                // Rows that are never read can hold any divisor.
                let divisor = b.cast_signed().max(1);
                divide(a.cast_signed(), divisor).cast_unsigned()
            }
        };
        match arith {
            Arith::Add => each_pair(out, a, b, u64::wrapping_add),
            Arith::Sub => each_pair(out, a, b, u64::wrapping_sub),
            Arith::Mul => each_pair(out, a, b, u64::wrapping_mul),
            Arith::Div => each_pair(out, a, b, floor(i64::wrapping_div_euclid)),
            Arith::Mod => each_pair(out, a, b, floor(i64::wrapping_rem_euclid)),
        }
    }

    fn look_up(
        &self,
        index: Node,
        table: &[Option<u128>],
        out: &mut Column,
        mut top: Option<&mut Column>,
    ) -> Mask {
        let mut fails = 0;
        for (position, index) in self.low(index).iter().enumerate() {
            let entry = usize::try_from(*index)
                .ok()
                .and_then(|index| table.get(index).copied().flatten());
            if entry.is_none() {
                fails |= 1 << position;
            }
            let word = entry.unwrap_or(0);
            out[position] = low(word);
            if let Some(top) = &mut top {
                top[position] = high(word);
            }
        }
        fails
    }

    fn remap(&self, set: Node, positions: &[u8], out: &mut Column, mut top: Option<&mut Column>) {
        for (at, (low_bits, high_bits)) in self.low(set).iter().zip(self.high(set)).enumerate() {
            let word = u128::from(*low_bits) | (u128::from(*high_bits) << 64);
            let word = remap_bits(word, positions);
            out[at] = low(word);
            if let Some(top) = &mut top {
                top[at] = high(word);
            }
        }
    }

    /// Generate the successors of the states in `live`. `emit` gets the rows
    /// of one successor for each state in its mask, and how many times each
    /// one is generated if that is not once.
    pub(super) fn step<const L: usize>(
        &mut self,
        step: &Step<Vec<(u32, Node)>>,
        (live, times): (Mask, Option<&Column>),
        emit: &mut impl FnMut(&[Column; L], Mask, Option<&Column>),
    ) {
        match step {
            Step::All(steps) => {
                for step in steps {
                    self.step(step, (live, times), emit);
                }
            }
            Step::When(condition, step) => {
                let live = self.holds(*condition, live);
                if live != 0 {
                    self.step(step, (live, times), emit);
                }
            }
            Step::Times(count, step) => {
                let live = self.holds(*count, live);
                if live != 0 {
                    self.column(*count);
                    let mut all = *self.low(*count);
                    for (all, times) in all.iter_mut().zip(times.into_iter().flatten()) {
                        *all = all.saturating_mul(*times);
                    }
                    self.failed |= live & mask_of(&all, |times| times > MAX_TIMES) != 0;
                    self.step(step, (live, Some(&all)), emit);
                }
            }
            Step::Emit(writes) => {
                let mut rows = [ZEROS; L];
                for (row, own) in rows.iter_mut().zip(&self.rows) {
                    *row = *own;
                }
                for (leaf, node) in writes {
                    self.column(*node);
                    let leaf = self.plan.leaves[to_index(*leaf)];
                    let unusable = self.fails(*node) | self.misfits(leaf, *node);
                    self.failed |= unusable & live != 0;
                    self.store(leaf, *node, &mut rows);
                }
                emit(&rows, live, times);
            }
        }
    }

    /// States whose value is outside the range that was inferred for it. There
    /// should be none, and storing one would make it another value.
    fn misfits(&self, leaf: Leaf, node: Node) -> Mask {
        let (mask, by) = (leaf.mask(), leaf.low.cast_unsigned());
        if leaf.width > 64 {
            return mask_of(self.high(node), |word| word & !mask != 0);
        }
        let outside = self
            .low(node)
            .iter()
            .fold(0, |all, word| all | (word.wrapping_sub(by) & !mask));
        if outside == 0 {
            return 0;
        }
        mask_of(self.low(node), |word| word.wrapping_sub(by) & !mask != 0)
    }

    fn store(&self, leaf: Leaf, node: Node, rows: &mut [Column]) {
        if leaf.width > 64 {
            let mask = leaf.mask();
            rows[leaf.word] = *self.low(node);
            for (row, word) in rows[leaf.word + 1].iter_mut().zip(self.high(node)) {
                *row = (*row & !mask) | (word & mask);
            }
            return;
        }
        let (mask, by) = (leaf.mask() << leaf.shift, leaf.low.cast_unsigned());
        for (row, word) in rows[leaf.word].iter_mut().zip(self.low(node)) {
            *row = (*row & !mask) | ((word.wrapping_sub(by) << leaf.shift) & mask);
        }
    }
}

fn to_index(leaf: u32) -> usize {
    usize::try_from(leaf).unwrap_or(usize::MAX)
}
