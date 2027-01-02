//! Values whose shape is known when a specification is compiled.
//!
//! A function, tuple or record is a list of values under constant keys. Its
//! leaves are graph nodes: truth values, integers with bounds, indexes into a
//! finite universe of values, and bit sets over such a universe.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use diodor_values::{Enumeration, Kind, Native, Origin, Value, ValueKey};

use super::choice::Choice;
use super::graph::{Graph, Node, Op, Word};
use super::keys::clash;
use super::partial::Partial;
use super::{Decline, Result};

/// Largest universe of a set, one bit for each element.
pub(super) const MAX_SET: usize = 128;
/// Largest number of cases a table can have.
pub(super) const MAX_CASES: usize = 4096;
/// Largest constant set that is unrolled.
const MAX_ELEMENTS: usize = 5000;

/// Distinct comparable values in TLC's normalized order.
#[derive(Debug)]
pub(super) struct Universe {
    pub(super) values: Vec<Value>,
    index: HashMap<ValueKey, usize>,
    /// How TLC holds the sets over this universe, all of them together. An
    /// element does not tell: `{1} \cup [a : {}]` converts an item to a record.
    pub(super) origin: Origin,
}

impl Universe {
    pub(super) fn position(&self, value: &Value) -> Option<usize> {
        self.index.get(&value.key()).copied()
    }

    pub(super) const fn len(&self) -> usize {
        self.values.len()
    }

    pub(super) fn covers(&self, other: &Self) -> bool {
        other
            .values
            .iter()
            .all(|value| self.position(value).is_some())
            && self.origin.with(other.origin).converts_as(self.origin)
    }

    /// Decline items that TLC cannot convert to test them against such a set.
    pub(super) fn admits(&self, items: &[Value]) -> Result<()> {
        let admits = |item| self.origin.admit(item).is_ok();
        if self.origin.converts() && !items.iter().all(admits) {
            return Err(Decline("item that TLC cannot convert"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Fields {
    pub(super) keys: Rc<[Value]>,
    pub(super) values: Vec<Val>,
}

impl Fields {
    pub(super) fn get(&self, key: &Value) -> Option<&Val> {
        let key = key.key();
        let at = self.keys.iter().position(|other| other.key() == key)?;
        self.values.get(at)
    }
}

#[derive(Clone, Debug)]
pub(super) enum Val {
    Const(Value),
    Truth(Node),
    /// An integer between two bounds.
    Int(i64, i64, Node),
    /// An index into a universe.
    Atom(Rc<Universe>, Node),
    /// One bit for each element of a universe.
    Set(Rc<Universe>, Node),
    Map(Rc<Fields>),
    /// A function that does not always have the same keys.
    Part(Rc<Partial>),
    /// A value that is not always of the same kind.
    Either(Rc<Choice>),
    /// Evaluation always fails.
    Fail,
}

/// Which comparison applies to a value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Shape {
    Truth,
    Int,
    Atom,
    Set,
    Map,
    Fail,
}

impl Val {
    pub(super) const fn shape(&self) -> Shape {
        match self {
            Self::Truth(_) => Shape::Truth,
            Self::Int(..) => Shape::Int,
            Self::Atom(..) | Self::Either(_) => Shape::Atom,
            Self::Set(..) => Shape::Set,
            Self::Map(_) | Self::Part(_) => Shape::Map,
            Self::Fail => Shape::Fail,
            Self::Const(value) => match value.kind() {
                Kind::Bool => Shape::Truth,
                Kind::Int => Shape::Int,
                Kind::Set => Shape::Set,
                Kind::Function | Kind::Tuple | Kind::Record => Shape::Map,
                _ => Shape::Atom,
            },
        }
    }

    /// How TLC holds a set.
    pub(super) fn origin(&self) -> Origin {
        match self {
            Self::Const(value) => value.origin(),
            Self::Set(universe, _) => universe.origin,
            _ => Origin::LISTED,
        }
    }

    /// Whether a part is a computed set for which TLC can fail to convert an
    /// item. Its possible values, listed one by one, no longer tell that.
    pub(super) fn holds_computed_converting(&self) -> bool {
        match self {
            Self::Set(universe, _) => universe.origin.converts(),
            Self::Map(fields) => fields.values.iter().any(Self::holds_computed_converting),
            Self::Part(partial) => {
                let mut values = partial.values.iter();
                values.any(Self::holds_computed_converting)
            }
            Self::Either(choice) => choice.parts.iter().any(Self::holds_computed_converting),
            _ => false,
        }
    }

    pub(super) const fn is_fail(&self) -> bool {
        matches!(self, Self::Fail)
    }
}

/// Every value an expression can have, and the index of the current one.
pub(super) type Cases = (Vec<Value>, Node);

/// Bounds of an integer node that hold in the part being compiled.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fact {
    /// Tells this fact from every other one.
    pub(super) id: u32,
    pub(super) node: Node,
    pub(super) low: i64,
    pub(super) high: i64,
}

/// Builds values on a graph.
#[derive(Debug)]
pub(super) struct Builder<'n> {
    pub(super) graph: Graph,
    pub(super) native: Native<'n>,
    pub(super) facts: Vec<Fact>,
    /// Whether a computed set can come from one such as `[S -> T]` or `[a : S]`.
    /// TLC does not list these, and stops if it cannot convert an item.
    pub(super) converts: bool,
    /// Whether an item is tested against elements of another type.
    pub(super) mixes: bool,
    /// Whether symmetric states count as one. TLC compares the parts of values in
    /// an order that depends on the names of model values, so a comparison that
    /// fails for one of them can end before that for another.
    pub(super) symmetric: bool,
    /// Integers whose bounds were read for the values being recorded.
    pub(super) consulted: Vec<Node>,
    /// Values being computed that will be reused.
    pub(super) recording: usize,
    /// Longest sequence. A state that needs a longer one fails.
    pub(super) longest: usize,
    /// Bits of an integer that the specification does not bound. A state that
    /// needs more fails.
    pub(super) bits: Option<u32>,
    /// Whether a value outside a guessed bound fails somewhere.
    pub(super) guessed: bool,
    /// Fail where an operand is of another kind than the operator needs.
    pub(super) wrong_kinds: Vec<Node>,
}

/// A value to reuse wherever the same facts hold for the integers it was
/// computed from.
#[derive(Debug)]
pub(super) struct Memo {
    value: Val,
    consulted: Vec<Node>,
    /// The last fact about one of them.
    last: Option<u32>,
}

impl Builder<'_> {
    /// The last fact in force about one of `nodes`, which are in order. Facts are
    /// added and dropped at the end, so the ones before it are the same too.
    fn last_fact(&self, nodes: &[Node]) -> Option<u32> {
        let mut facts = self.facts.iter().rev();
        facts
            .find(|fact| nodes.binary_search(&fact.node).is_ok())
            .map(|fact| fact.id)
    }

    /// Finish recording a value that began when `start` integers were read.
    pub(super) fn recorded(&mut self, value: &Val, start: usize) -> Memo {
        let mut consulted = self.consulted.split_off(start);
        consulted.sort_unstable();
        consulted.dedup();
        self.recording -= 1;
        if self.recording > 0 {
            self.consulted.extend(&consulted);
        }
        Memo {
            value: value.clone(),
            last: self.last_fact(&consulted),
            consulted,
        }
    }

    pub(super) fn recall(&mut self, memo: &Memo) -> Option<Val> {
        if self.last_fact(&memo.consulted) != memo.last {
            return None;
        }
        if self.recording > 0 {
            self.consulted.extend(&memo.consulted);
        }
        Some(memo.value.clone())
    }

    /// The bounds of an integer, tightened by the facts in force.
    fn narrowed(&mut self, low: i64, high: i64, node: Node) -> (i64, i64) {
        let (base, by) = match *self.graph.op(node) {
            Op::Offset(base, by) => (base, by),
            _ => (node, 0),
        };
        if self.recording > 0 {
            self.consulted.push(base);
        }
        let mut bounds = (low, high);
        for fact in self.facts.iter().filter(|fact| fact.node == base) {
            bounds.0 = bounds.0.max(fact.low.saturating_add(by));
            bounds.1 = bounds.1.min(fact.high.saturating_add(by));
        }
        // Contradicting facts mean that this part is never reached.
        if bounds.0 > bounds.1 {
            return (low, high);
        }
        bounds
    }

    pub(super) fn elements(&self, set: &Value) -> Result<Vec<Value>> {
        let elements = self
            .native
            .enumerate(set, Enumeration::Normalized)
            .map_err(|_| Decline("set that cannot be enumerated"))?;
        if elements.len() > MAX_ELEMENTS {
            return Err(Decline("large constant set"));
        }
        let elements: Vec<_> = elements.collect();
        // TLC's enumeration of an interval up to this integer wraps.
        if elements
            .iter()
            .any(|value| value.as_int() == Some(i32::MAX))
        {
            return Err(Decline("set with the largest integer"));
        }
        Ok(elements)
    }

    /// Decline values that TLC might not be able to compare.
    pub(super) fn meet<'v>(&self, values: impl IntoIterator<Item = &'v Value>) -> Result<()> {
        if clash(self.native, values) {
            return Err(Decline("functions of integers and of model values"));
        }
        Ok(())
    }

    pub(super) fn universe(&self, values: Vec<Value>) -> Result<Rc<Universe>> {
        self.universe_of(values, Origin::LISTED)
    }

    pub(super) fn universe_of(&self, values: Vec<Value>, origin: Origin) -> Result<Rc<Universe>> {
        // Values are told apart by what they equal, which leaves out how TLC
        // holds a set in them.
        if values.iter().any(Value::holds_converting) {
            return Err(Decline("element with a set that TLC does not list"));
        }
        self.meet(&values)?;
        let values = self.elements(&Value::set(values))?;
        let index = values
            .iter()
            .enumerate()
            .map(|(at, value)| (value.key(), at))
            .collect();
        Ok(Rc::new(Universe {
            values,
            index,
            origin,
        }))
    }

    /// A universe with one value before the others, which keep their order.
    pub(super) fn universe_after(&self, first: Value, others: &[Value]) -> Result<Rc<Universe>> {
        let key = first.key();
        let others = others.iter().filter(|value| value.key() != key).cloned();
        let values: Vec<Value> = std::iter::once(first).chain(others).collect();
        // The order of an index into a universe has no meaning.
        let sorted = self.universe(values.clone())?;
        if sorted.len() != values.len() {
            return Err(Decline("value that is equal to another one"));
        }
        let index = values.iter().enumerate();
        let index = index.map(|(at, value)| (value.key(), at)).collect();
        Ok(Rc::new(Universe {
            values,
            index,
            origin: sorted.origin,
        }))
    }

    pub(super) fn merge(&self, a: &Rc<Universe>, b: &Rc<Universe>) -> Result<Rc<Universe>> {
        if Rc::ptr_eq(a, b) || a.covers(b) {
            return Ok(Rc::clone(a));
        }
        if b.covers(a) {
            return Ok(Rc::clone(b));
        }
        let values = a.values.iter().chain(&b.values).cloned().collect();
        self.universe_of(values, a.origin.with(b.origin))
    }

    /// Whether TLC can compare every pair without an error.
    pub(super) fn comparable(&self, a: &[Value], b: &[Value]) -> bool {
        let plain = |values: &[Value], kind| values.iter().all(|value| value.kind() == kind);
        if [Kind::Int, Kind::Bool, Kind::String]
            .into_iter()
            .any(|kind| plain(a, kind) && plain(b, kind))
        {
            return true;
        }
        a.len().saturating_mul(b.len()) <= MAX_CASES * 16
            && a.iter()
                .all(|x| b.iter().all(|y| self.native.eq(x, y).is_ok()))
    }

    /// A function, tuple or record as its fields.
    pub(super) fn fields(value: &Val) -> Option<Rc<Fields>> {
        match value {
            Val::Map(fields) => Some(Rc::clone(fields)),
            Val::Const(value) if value.kind() != Kind::Set => {
                let (mut keys, mut values) = (Vec::new(), Vec::new());
                for (key, value) in value.entries().ok()? {
                    keys.push(key);
                    values.push(Val::Const(value.clone()));
                }
                Some(Rc::new(Fields {
                    keys: keys.into(),
                    values,
                }))
            }
            _ => None,
        }
    }

    pub(super) fn truth(&mut self, value: &Val) -> Result<Node> {
        match value {
            Val::Truth(node) => Ok(*node),
            Val::Const(value) => Ok(match value.as_bool() {
                Some(truth) => self.graph.truth(truth),
                None => self.graph.fail(),
            }),
            Val::Fail => Ok(self.graph.fail()),
            _ if let Some(value) = self.with_shape(value, Shape::Truth)? => self.truth(&value),
            _ => Err(Decline("condition that is not a truth value")),
        }
    }

    pub(super) fn int(&mut self, value: &Val) -> Result<(i64, i64, Node)> {
        match value {
            Val::Int(low, high, node) => {
                let (low, high) = self.narrowed(*low, *high, *node);
                Ok((low, high, *node))
            }
            Val::Const(value) if let Some(value) = value.as_int() => {
                let value = i64::from(value);
                Ok((value, value, self.graph.int(value)))
            }
            _ if let Some(value) = self.with_shape(value, Shape::Int)? => self.int(&value),
            _ => Err(Decline("arithmetic on a value that is not an integer")),
        }
    }

    pub(super) fn set(&mut self, value: &Val) -> Result<(Rc<Universe>, Node)> {
        match value {
            Val::Set(universe, node) => Ok((Rc::clone(universe), *node)),
            Val::Const(value) if value.kind() == Kind::Set => {
                let elements = self.elements(value)?;
                let mask = full_mask(elements.len())?;
                let node = self.graph.constant(mask);
                Ok((self.universe_of(elements, value.origin())?, node))
            }
            _ if let Some(value) = self.with_shape(value, Shape::Set)? => self.set(&value),
            _ => Err(Decline("set operation on a value that is not a set")),
        }
    }

    /// Two sets over one universe.
    pub(super) fn aligned(&mut self, a: &Val, b: &Val) -> Result<(Rc<Universe>, Node, Node)> {
        for side in [a, b] {
            if let Val::Const(set) = side {
                self.converts |= set.origin().converts();
            }
        }
        let ((ua, a), (ub, b)) = (self.set(a)?, self.set(b)?);
        let universe = self.merge(&ua, &ub)?;
        full_mask(universe.len())?;
        let a = self.lift(a, &ua, &universe)?;
        let b = self.lift(b, &ub, &universe)?;
        Ok((universe, a, b))
    }

    /// Move a set to a larger universe.
    pub(super) fn lift(&mut self, node: Node, from: &Universe, to: &Universe) -> Result<Node> {
        let positions: Option<Arc<[u8]>> = from
            .values
            .iter()
            .map(|value| u8::try_from(to.position(value)?).ok())
            .collect();
        let positions = positions.ok_or(Decline("element outside its universe"))?;
        Ok(self.graph.remap(node, &positions))
    }

    /// A node that fails where any part of `value` fails, if one can.
    pub(super) fn failure(&mut self, value: &Val) -> Option<Node> {
        match value {
            Val::Const(_) => None,
            Val::Fail => Some(self.graph.fail()),
            Val::Truth(node) | Val::Int(_, _, node) | Val::Atom(_, node) | Val::Set(_, node) => {
                self.node_failure(*node)
            }
            Val::Map(fields) => {
                let mut all = None;
                for value in &fields.values {
                    let next = self.failure(value);
                    all = self.either_failure(all, next);
                }
                all
            }
            Val::Part(partial) => self.partial_failure(partial),
            Val::Either(choice) => self.choice_failure(choice),
        }
    }

    fn node_failure(&mut self, node: Node) -> Option<Node> {
        if !self.graph.can_fail(node) {
            return None;
        }
        if let Some(known) = self.graph.failure_of(node) {
            return Some(known);
        }
        let failure = if let Op::After(first, rest) = *self.graph.op(node) {
            // Often the same for all the parts of a value.
            let (first, rest) = (self.node_failure(first), self.node_failure(rest));
            self.either_failure(first, rest)?
        } else {
            let yes = self.graph.truth(true);
            self.graph.after(node, yes)
        };
        self.graph.set_failure(node, failure);
        Some(failure)
    }

    pub(super) fn either_failure(&mut self, a: Option<Node>, b: Option<Node>) -> Option<Node> {
        match (a, b) {
            (Some(a), Some(b)) if a != b => Some(self.graph.after(a, b)),
            (a, b) => a.or(b),
        }
    }

    /// `value`, failing also where `first` fails, in whichever part is read.
    pub(super) fn guarded(&mut self, first: Option<Node>, value: Val) -> Result<Val> {
        let Some(first) = first else {
            return Ok(value);
        };
        let node = match &value {
            Val::Fail => return Ok(value),
            Val::Map(fields) => return self.guarded_fields(first, fields),
            Val::Part(partial) => return self.guarded_partial(first, partial),
            Val::Either(choice) => return self.guarded_choice(first, choice),
            Val::Const(constant) => match value.shape() {
                Shape::Truth => self.truth(&value)?,
                Shape::Int => self.int(&value)?.2,
                Shape::Set => self.set(&value)?.1,
                Shape::Map if constant.entries().is_ok_and(|mut e| e.next().is_some()) => {
                    let fields = Self::fields(&value).ok_or(Decline("function value"))?;
                    return self.guarded_fields(first, &fields);
                }
                _ => self.graph.constant(0),
            },
            Val::Truth(node) | Val::Int(_, _, node) | Val::Atom(_, node) | Val::Set(_, node) => {
                *node
            }
        };
        let node = self.graph.after(first, node);
        Ok(match (&value, value.shape()) {
            (_, Shape::Truth) => Val::Truth(node),
            (_, Shape::Int) => {
                let (low, high, _) = self.int(&value)?;
                Val::Int(low, high, node)
            }
            (_, Shape::Set) => Val::Set(self.set(&value)?.0, node),
            (Val::Atom(universe, _), _) => Val::Atom(Rc::clone(universe), node),
            (Val::Const(constant), _) => Val::Atom(self.universe(vec![constant.clone()])?, node),
            _ => Val::Fail,
        })
    }

    fn guarded_fields(&mut self, first: Node, fields: &Fields) -> Result<Val> {
        let values = fields
            .values
            .iter()
            .map(|value| self.guarded(Some(first), value.clone()))
            .collect::<Result<_>>()?;
        Ok(Val::Map(Rc::new(Fields {
            keys: Rc::clone(&fields.keys),
            values,
        })))
    }

    /// A function, tuple or record. TLC builds it in full, so reading any part
    /// fails where another part does.
    pub(super) fn map(&mut self, keys: Vec<Value>, values: Vec<Val>) -> Result<Val> {
        if keys.iter().any(Value::holds_converting) {
            return Err(Decline("function key with a set that TLC does not list"));
        }
        if values.iter().any(Val::is_fail) {
            return Ok(Val::Fail);
        }
        let constants: Option<Vec<Value>> = values
            .iter()
            .map(|value| match value {
                Val::Const(value) => Some(value.clone()),
                _ => None,
            })
            .collect();
        if let Some(constants) = constants {
            return constant_map(&keys, constants)
                .map(Val::Const)
                .ok_or(Decline("function with repeated keys"));
        }
        let value = Val::Map(Rc::new(Fields {
            keys: keys.into(),
            values,
        }));
        let failure = self.failure(&value);
        self.guarded(failure, value)
    }

    /// How many values `value` can take. Counting them is much less work than
    /// listing them.
    pub(super) fn count_cases(&mut self, value: &Val) -> usize {
        match value {
            Val::Const(_) => 1,
            Val::Truth(_) => 2,
            Val::Int(low, high, node) => {
                let (low, high) = self.narrowed(*low, *high, *node);
                usize::try_from(high - low).map_or(usize::MAX, |count| count.saturating_add(1))
            }
            Val::Atom(universe, _) => universe.len(),
            Val::Set(universe, _) => {
                let bits = u32::try_from(universe.len()).unwrap_or(u32::MAX);
                1_usize.checked_shl(bits).unwrap_or(usize::MAX)
            }
            Val::Map(fields) => fields.values.iter().fold(1, |count: usize, value| {
                count.saturating_mul(self.count_cases(value))
            }),
            Val::Part(partial) if partial.is_sequence => {
                let (mut all, mut own) = (1_usize, 1_usize);
                for value in &partial.values {
                    own = own.saturating_mul(self.count_cases(value));
                    all = all.saturating_add(own);
                }
                all
            }
            Val::Part(partial) => partial.values.iter().fold(1, |count: usize, value| {
                count.saturating_mul(self.count_cases(value).saturating_add(1))
            }),
            Val::Either(choice) => choice.parts.iter().fold(0, |count: usize, part| {
                count.saturating_add(self.count_cases(part))
            }),
            Val::Fail => 1,
        }
    }

    /// Every value `value` can take, if there are at most `limit`.
    pub(super) fn cases(&mut self, value: &Val, limit: usize) -> Option<Cases> {
        if self.count_cases(value) > limit {
            return None;
        }
        match value {
            Val::Const(value) => Some((vec![value.clone()], self.graph.constant(0))),
            Val::Truth(node) => Some((vec![Value::bool(false), Value::bool(true)], *node)),
            Val::Int(low, high, node) => {
                let (low, high) = self.narrowed(*low, *high, *node);
                if usize::try_from(high - low).ok()? >= limit {
                    return None;
                }
                let values = (low..=high)
                    .map(|value| i32::try_from(value).ok().map(Value::int))
                    .collect::<Option<_>>()?;
                Some((values, self.graph.offset(*node, -low)))
            }
            Val::Atom(universe, node) => {
                (universe.len() <= limit).then(|| (universe.values.clone(), *node))
            }
            Val::Set(universe, node) => Some((subsets(universe, limit)?, *node)),
            Val::Map(fields) => {
                let parts = fields
                    .values
                    .iter()
                    .map(|value| self.cases(value, limit))
                    .collect::<Option<Vec<_>>>()?;
                let (rows, node) = self.product(&parts, limit)?;
                let values = rows
                    .into_iter()
                    .map(|row| constant_map(&fields.keys, row))
                    .collect::<Option<_>>()?;
                Some((values, node))
            }
            Val::Part(partial) => self.partial_every(partial, limit),
            Val::Either(choice) => self.choice_cases(choice, limit),
            Val::Fail => None,
        }
    }

    /// Every combination of the parts, and the index of the current one.
    pub(super) fn product(
        &mut self,
        parts: &[Cases],
        limit: usize,
    ) -> Option<(Vec<Vec<Value>>, Node)> {
        // Most calls fail here, so do not build the first parts' rows for them.
        let count = parts.iter().fold(1_usize, |count, (values, _)| {
            count.saturating_mul(values.len().max(1))
        });
        if count > limit {
            return None;
        }
        let mut rows = vec![Vec::new()];
        let mut node = self.graph.constant(0);
        for (values, part) in parts {
            rows = rows
                .iter()
                .flat_map(|row| {
                    values.iter().map(move |value| {
                        let mut row = row.clone();
                        row.push(value.clone());
                        row
                    })
                })
                .collect();
            node = self.graph.radix(node, values.len(), *part);
        }
        Some((rows, node))
    }

    /// The value listed at `index`. `None` entries fail.
    pub(super) fn lookup(&mut self, entries: &[Option<Value>], index: Node) -> Result<Val> {
        let listed: Vec<&Value> = entries.iter().flatten().collect();
        let Some(&first) = listed.first() else {
            return Ok(Val::Fail);
        };
        if listed.len() == entries.len() && listed.iter().all(|v| v.key() == first.key()) {
            let failure = self.failure(&Val::Truth(index));
            return self.guarded(failure, Val::Const(first.clone()));
        }
        let all = |kind| listed.iter().all(|value| value.kind() == kind);
        if all(Kind::Bool) {
            return Ok(self.lookup_truth(entries, index));
        }
        if all(Kind::Int) {
            return Ok(self.lookup_int(entries, index));
        }
        if all(Kind::Set) {
            return self.lookup_set(entries, index);
        }
        if listed.len() == entries.len()
            && let Some(value) = self.lookup_map(&listed, index)?
        {
            return Ok(value);
        }
        let universe = self.universe(listed.into_iter().cloned().collect())?;
        let positions = entries
            .iter()
            .map(|entry| Word::try_from(universe.position(entry.as_ref()?)?).ok())
            .collect();
        let node = self.graph.table(index, positions);
        Ok(Val::Atom(universe, node))
    }

    fn lookup_truth(&mut self, entries: &[Option<Value>], index: Node) -> Val {
        let words = entries
            .iter()
            .map(|entry| entry.as_ref()?.as_bool().map(Word::from))
            .collect();
        Val::Truth(self.graph.table(index, words))
    }

    fn lookup_int(&mut self, entries: &[Option<Value>], index: Node) -> Val {
        let ints: Vec<Option<i64>> = entries
            .iter()
            .map(|entry| entry.as_ref()?.as_int().map(i64::from))
            .collect();
        let low = ints.iter().flatten().copied().min().unwrap_or(0);
        let high = ints.iter().flatten().copied().max().unwrap_or(0);
        let words = ints
            .into_iter()
            .map(|value| Word::try_from(value? - low).ok())
            .collect();
        let node = self.graph.table(index, words);
        Val::Int(low, high, self.graph.offset(node, low))
    }

    fn lookup_set(&mut self, entries: &[Option<Value>], index: Node) -> Result<Val> {
        let sets: Vec<Option<Vec<Value>>> = entries
            .iter()
            .map(|entry| entry.as_ref().map(|set| self.elements(set)).transpose())
            .collect::<Result<_>>()?;
        let origin = entries
            .iter()
            .flatten()
            .fold(Origin::LISTED, |all, set| all.with(set.origin()));
        let values = sets.iter().flatten().flatten().cloned().collect();
        let universe = self.universe_of(values, origin)?;
        full_mask(universe.len())?;
        let words = sets
            .into_iter()
            .map(|set| {
                set?.iter()
                    .map(|element| universe.position(element))
                    .try_fold(0, |mask, at| Some(mask | (1 << at?)))
            })
            .collect();
        let node = self.graph.table(index, words);
        Ok(Val::Set(universe, node))
    }

    /// Functions with the same keys, split by key.
    fn lookup_map(&mut self, listed: &[&Value], index: Node) -> Result<Option<Val>> {
        let maps: Option<Vec<Rc<Fields>>> = listed
            .iter()
            .map(|value| Self::fields(&Val::Const((*value).clone())))
            .collect();
        let Some(maps) = maps else {
            return Ok(None);
        };
        let keys = Rc::clone(&maps[0].keys);
        if keys.is_empty() {
            return Ok(None);
        }
        let mut values = Vec::with_capacity(keys.len());
        for key in keys.iter() {
            let mut column = Vec::with_capacity(maps.len());
            for map in &maps {
                match map.get(key) {
                    Some(Val::Const(value)) if map.keys.len() == keys.len() => {
                        column.push(Some(value.clone()));
                    }
                    _ => return Ok(None),
                }
            }
            values.push(self.lookup(&column, index)?);
        }
        Ok(Some(Val::Map(Rc::new(Fields { keys, values }))))
    }

    /// Any finite value as an index into a universe.
    pub(super) fn atom(&mut self, value: &Val) -> Result<(Rc<Universe>, Node)> {
        if let Val::Atom(universe, node) = value {
            return Ok((Rc::clone(universe), *node));
        }
        let (values, index) = self
            .cases(value, MAX_CASES)
            .ok_or(Decline("value with too many cases"))?;
        let universe = self.universe(values.clone())?;
        let positions = values
            .iter()
            .map(|value| Word::try_from(universe.position(value)?).ok())
            .collect();
        let node = self.graph.table(index, positions);
        Ok((universe, node))
    }

    /// Move an index to a larger universe.
    pub(super) fn reindex(&mut self, node: Node, from: &Universe, to: &Universe) -> Node {
        let positions = from
            .values
            .iter()
            .map(|value| Word::try_from(to.position(value)?).ok())
            .collect();
        self.graph.table(node, positions)
    }
}

/// A constant tuple, record or function, whichever its keys make it.
pub(super) fn constant_map(keys: &[Value], values: Vec<Value>) -> Option<Value> {
    let numbered = keys
        .iter()
        .zip(1..)
        .all(|(key, position)| key.as_int() == Some(position));
    if numbered {
        return Value::tuple(values).ok();
    }
    // TLC compares the keys of an interval in a way of its own.
    if let Some(low) = keys.first().and_then(Value::as_int)
        && keys
            .iter()
            .zip(low..)
            .all(|(key, position)| key.as_int() == Some(position))
        && let Ok(count) = i32::try_from(keys.len())
    {
        return Value::interval_function(low, low.checked_add(count - 1)?, values).ok();
    }
    let names: Option<Vec<&str>> = keys.iter().map(Value::as_str).collect();
    if let Some(names) = names {
        return Value::record(names.into_iter().zip(values)).ok();
    }
    Value::function(keys.iter().cloned().zip(values)).ok()
}

/// The set of all `len` elements.
pub(super) const fn full_mask(len: usize) -> Result<Word> {
    match len {
        MAX_SET => Ok(Word::MAX),
        0..MAX_SET => Ok((1 << len) - 1),
        _ => Err(Decline("set over more than 128 elements")),
    }
}

pub(super) fn subsets(universe: &Universe, limit: usize) -> Option<Vec<Value>> {
    let count = 1_usize.checked_shl(u32::try_from(universe.len()).ok()?)?;
    if universe.len() > 12 || count > limit {
        return None;
    }
    let member = |mask: usize| {
        universe
            .values
            .iter()
            .enumerate()
            .filter(move |(at, _)| (mask >> at) & 1 == 1)
            .map(|(_, value)| value.clone())
    };
    let set = |mask| Value::set(member(mask)).with_origin(universe.origin);
    Some((0..count).map(set).collect())
}
