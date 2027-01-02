//! The type of each variable and its place in a packed state row.

use std::rc::Rc;

use diodor_values::{Kind, Value};

use super::choice::{Choice, MAX_MIXED, kind_rank, type_rank};
use super::graph::{Node, Op, Word, high, low};
use super::partial::Partial;
use super::value::{Builder, Fields, MAX_CASES, Universe, Val, full_mask};
use super::{Decline, Result};

/// Largest number of keys a function in a variable is split by.
const MAX_KEYS: usize = 128;

/// Every value a variable has had so far, as a shape.
#[derive(Clone, Debug)]
pub(super) enum Type {
    Truth,
    Int(i64, i64),
    Atom(Rc<Universe>),
    Set(Rc<Universe>),
    Map(Rc<[Value]>, Vec<Self>),
    /// A function that can miss some of these keys, and whether it is a
    /// sequence.
    Part(Rc<Universe>, Vec<Self>, bool),
    /// Values of several kinds, one type for each.
    Either(Vec<Self>),
}

/// Bits of a row that hold one leaf. An integer is stored above its `low`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Leaf {
    pub(super) word: usize,
    pub(super) shift: u32,
    pub(super) width: u32,
    pub(super) low: i64,
}

impl Leaf {
    /// The bits this leaf has in its word, or in the second of two words.
    pub(super) const fn mask(self) -> u64 {
        match self.width {
            64 | 128 => u64::MAX,
            0..64 => (1 << self.width) - 1,
            _ => (1 << (self.width - 64)) - 1,
        }
    }

    pub(super) fn store(self, row: &mut [u64], value: Word) {
        if self.width > 64 {
            row[self.word] = low(value);
            row[self.word + 1] |= high(value);
        } else {
            let bits = low(value).wrapping_sub(self.low.cast_unsigned());
            row[self.word] |= (bits & self.mask()) << self.shift;
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Layout {
    pub(super) leaves: Vec<Leaf>,
    word: usize,
    used: u32,
}

impl Layout {
    /// Words in a row. The top bit of the last one is always free.
    pub(super) const fn words(&self) -> usize {
        self.word + 1
    }

    fn leaf(&mut self, width: u32, low: i64) -> usize {
        if self.used > 0 && self.used + width > 64 {
            self.word += 1;
            self.used = 0;
        }
        self.leaves.push(Leaf {
            word: self.word,
            shift: self.used,
            width,
            low,
        });
        self.used += width;
        while self.used >= 64 {
            self.word += 1;
            self.used -= 64;
        }
        self.leaves.len() - 1
    }
}

/// Bits needed to tell `count` values apart.
const fn width(count: u64) -> u32 {
    count.saturating_sub(1).bit_width()
}

fn universe_width(universe: &Universe) -> u32 {
    width(u64::try_from(universe.len()).unwrap_or(u64::MAX))
}

const fn range_width(low: i64, high: i64) -> u32 {
    width(high.abs_diff(low).saturating_add(1))
}

fn set_width(universe: &Universe) -> u32 {
    u32::try_from(universe.len()).unwrap_or(u32::MAX)
}

/// A set as bits over `universe`, unless it has an element outside.
fn set_bits(universe: &Universe, set: &Value) -> Option<Word> {
    let add = |mask: Word, element: &Value| Some(mask | (1 << universe.position(element)?));
    if let Some((low, high)) = set.interval_bounds() {
        if high.checked_sub(low)? >= 128 {
            return None;
        }
        return (low..=high).try_fold(0, |mask, element| add(mask, &Value::int(element)));
    }
    set.explicit_set_raw()?.iter().try_fold(0, add)
}

/// The parts of a function under `keys`, unless its domain is another set.
fn parts<'v>(value: &'v Value, keys: &[Value]) -> Option<Vec<&'v Value>> {
    if !matches!(value.kind(), Kind::Function | Kind::Tuple | Kind::Record) {
        return None;
    }
    let entries: Vec<_> = value.entries().ok()?.collect();
    if entries.len() != keys.len() {
        return None;
    }
    let equal = |a: &Value, b: &Value| diodor_values::equal_value(a, b);
    keys.iter()
        .zip(&entries)
        .map(|(key, (own, value))| {
            if equal(key, own) {
                return Some(*value);
            }
            let found = entries.iter().find(|(own, _)| equal(key, own));
            found.map(|(_, value)| *value)
        })
        .collect()
}

/// Leaves that a value of this type takes up in a row.
pub(super) fn leaf_count(of: &Type) -> usize {
    match of {
        Type::Truth => 1,
        Type::Int(low, high) => usize::from(low != high),
        Type::Atom(universe) => usize::from(universe.len() > 1),
        Type::Set(universe) => usize::from(universe.len() > 0),
        Type::Map(_, parts) => parts.iter().map(leaf_count).sum(),
        Type::Part(keys, parts, _) => {
            usize::from(keys.len() > 0) + parts.iter().map(leaf_count).sum::<usize>()
        }
        Type::Either(parts) => 1 + parts.iter().map(leaf_count).sum::<usize>(),
    }
}

pub(super) fn same(a: &Type, b: &Type) -> bool {
    match (a, b) {
        (Type::Truth, Type::Truth) => true,
        (Type::Int(a, b), Type::Int(c, d)) => a == c && b == d,
        (Type::Atom(a), Type::Atom(b)) | (Type::Set(a), Type::Set(b)) => {
            a.len() == b.len() && a.covers(b)
        }
        (Type::Map(k, a), Type::Map(l, b)) => {
            k.len() == l.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Type::Either(a), Type::Either(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Type::Part(k, a, one), Type::Part(l, b, other)) => {
            one == other
                && k.len() == l.len()
                && k.covers(l)
                && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        _ => false,
    }
}

/// Move the bounds of an integer that is still growing to the next constant
/// in the specification, then to TLC's limits.
pub(super) fn widen(new: &mut Type, old: &Type, constants: &[i64]) {
    match (new, old) {
        (Type::Int(low, high), Type::Int(old_low, old_high)) => {
            let limits = super::member::INT;
            if *low < *old_low {
                let next = constants.iter().rev().find(|constant| **constant <= *low);
                *low = next.copied().unwrap_or(limits.0).max(limits.0);
            }
            if *high > *old_high {
                let next = constants.iter().find(|constant| **constant >= *high);
                *high = next.copied().unwrap_or(limits.1).min(limits.1);
            }
        }
        (Type::Map(_, new), Type::Map(_, old)) if new.len() == old.len() => {
            for (new, old) in new.iter_mut().zip(old) {
                widen(new, old, constants);
            }
        }
        (Type::Either(new), Type::Either(old)) => {
            for new in new {
                let old = old.iter().find(|old| type_rank(old) == type_rank(new));
                if let Some(old) = old {
                    widen(new, old, constants);
                }
            }
        }
        (Type::Part(keys, new, _), Type::Part(others, old, _)) => {
            for (key, old) in others.values.iter().zip(old) {
                if let Some(new) = keys.position(key).and_then(|at| new.get_mut(at)) {
                    widen(new, old, constants);
                }
            }
        }
        _ => {}
    }
}

/// Bound integers to ranges that fill this many bits, so that no other value
/// fits in them. Returns whether that left any out.
pub(super) fn clamp(of: &mut Type, bits: u32) -> bool {
    match of {
        Type::Int(low, high) => {
            let size = 1_i64 << bits;
            if *high - *low < size {
                return false;
            }
            *low = (*low).max(-(size / 2));
            *high = *low + size - 1;
            true
        }
        Type::Map(_, parts) | Type::Part(_, parts, _) | Type::Either(parts) => {
            let mut any = false;
            for part in parts {
                any |= clamp(part, bits);
            }
            any
        }
        _ => false,
    }
}

/// `parts`, listed under `keys`, in the order of the same keys in `like`.
fn reordered<'t>(like: &[Value], keys: &[Value], parts: &'t [Type]) -> Option<Vec<&'t Type>> {
    if like.len() != keys.len() {
        return None;
    }
    like.iter()
        .map(|key| {
            let at = keys.iter().position(|own| own.key() == key.key())?;
            parts.get(at)
        })
        .collect()
}

impl Builder<'_> {
    pub(super) fn type_of(&mut self, value: &Val) -> Result<Type> {
        if let Val::Const(value) = value {
            self.converts = self.converts || value.holds_converting();
        }
        match value {
            Val::Truth(_) => Ok(Type::Truth),
            Val::Int(..) => {
                let (low, high, _) = self.int(value)?;
                Ok(Type::Int(low, high))
            }
            Val::Atom(universe, _) => Ok(Type::Atom(Rc::clone(universe))),
            Val::Set(universe, _) => Ok(Type::Set(Rc::clone(universe))),
            Val::Map(fields) => self.type_of_fields(fields),
            Val::Part(partial) => {
                let parts = partial.values.iter().map(|value| self.type_of(value));
                let parts = parts.collect::<Result<_>>()?;
                Ok(Type::Part(
                    Rc::clone(&partial.keys),
                    parts,
                    partial.is_sequence,
                ))
            }
            Val::Const(constant) => match constant.kind() {
                Kind::Bool => Ok(Type::Truth),
                Kind::Int => {
                    let (low, high, _) = self.int(value)?;
                    Ok(Type::Int(low, high))
                }
                Kind::Set => {
                    let elements = self.elements(constant)?;
                    full_mask(elements.len())?;
                    Ok(Type::Set(self.universe_of(elements, constant.origin())?))
                }
                Kind::Function | Kind::Tuple | Kind::Record => {
                    let fields = Self::fields(value).ok_or(Decline("function value"))?;
                    if fields.keys.is_empty() {
                        return Ok(Type::Part(self.universe(Vec::new())?, Vec::new(), true));
                    }
                    self.type_of_fields(&fields)
                }
                _ => Ok(Type::Atom(self.universe(vec![constant.clone()])?)),
            },
            Val::Either(choice) => {
                let parts = choice.parts.iter().map(|part| self.type_of(part));
                Ok(Type::Either(parts.collect::<Result<_>>()?))
            }
            Val::Fail => Err(Decline("variable whose value always fails")),
        }
    }

    fn type_of_fields(&mut self, fields: &Fields) -> Result<Type> {
        if fields.keys.len() > MAX_KEYS {
            return Err(Decline("function with many keys in a variable"));
        }
        // Equal keys can hold sets that TLC holds in different ways.
        if fields.keys.iter().any(Value::holds_converting) {
            return Err(Decline("function whose domain holds an unlisted set"));
        }
        let parts = fields
            .values
            .iter()
            .map(|value| self.type_of(value))
            .collect::<Result<_>>()?;
        Ok(Type::Map(Rc::clone(&fields.keys), parts))
    }

    /// The smallest type that covers both.
    pub(super) fn join_types(&mut self, a: &Type, b: &Type) -> Result<Type> {
        match (a, b) {
            (Type::Truth, Type::Truth) => Ok(Type::Truth),
            (Type::Int(low, high), Type::Int(least, most)) => {
                Ok(Type::Int(*low.min(least), *high.max(most)))
            }
            (Type::Atom(one), Type::Atom(other)) => {
                let mut all = one.values.iter().chain(&other.values);
                let splits = all.any(|value| kind_rank(value) != 0);
                match self.merge(one, other) {
                    Ok(universe) => Ok(Type::Atom(universe)),
                    // Values of several kinds can have no common order.
                    Err(_) if splits => self.join_kinds(a, b),
                    Err(error) => Err(error),
                }
            }
            (Type::Set(one), Type::Set(other)) => {
                let universe = self.merge(one, other)?;
                full_mask(universe.len())?;
                Ok(Type::Set(universe))
            }
            (Type::Map(keys, parts), Type::Map(others, theirs))
                if let Some(theirs) = reordered(keys, others, theirs) =>
            {
                let parts = parts
                    .iter()
                    .zip(theirs)
                    .map(|(own, their)| self.join_types(own, their))
                    .collect::<Result<_>>()?;
                Ok(Type::Map(Rc::clone(keys), parts))
            }
            _ => {
                let functions = match (self.type_parts(a)?, self.type_parts(b)?) {
                    // A partial function stays one, or the types of a round
                    // could change back and forth.
                    (Some(one), Some(other))
                        if one.2 && other.2
                            || matches!(a, Type::Part(..))
                            || matches!(b, Type::Part(..)) =>
                    {
                        return self.join_parts(&one, &other);
                    }
                    (Some(one), Some(other)) => Some((one, other)),
                    _ => None,
                };
                let (one, other) = (self.type_values(a), self.type_values(b));
                let is_either = matches!(a, Type::Either(_)) || matches!(b, Type::Either(_));
                let mixed = match (one, other) {
                    (Ok(mut values), Ok(more))
                        if !is_either && values.len() + more.len() <= MAX_MIXED =>
                    {
                        values.extend(more);
                        self.universe(values).ok()
                    }
                    _ => None,
                };
                match mixed {
                    Some(universe) => Ok(Type::Atom(universe)),
                    None => match functions {
                        Some((one, other)) => self.join_parts(&one, &other),
                        None => self.join_kinds(a, b),
                    },
                }
            }
        }
    }

    fn type_values(&mut self, of: &Type) -> Result<Vec<Value>> {
        // Placeholders: only the values are used, not the index.
        let value = self.placeholder(of);
        let cases = self.cases(&value, MAX_CASES);
        Ok(cases.ok_or(Decline("variable of several large types"))?.0)
    }

    fn placeholder(&mut self, of: &Type) -> Val {
        let node = self.graph.add(Op::Leaf(u32::MAX));
        match of {
            Type::Truth => Val::Truth(node),
            Type::Int(low, high) => Val::Int(*low, *high, node),
            Type::Atom(universe) => Val::Atom(Rc::clone(universe), node),
            Type::Set(universe) => Val::Set(Rc::clone(universe), node),
            Type::Map(keys, parts) => {
                let values = parts.iter().map(|part| self.placeholder(part)).collect();
                Val::Map(Rc::new(Fields {
                    keys: Rc::clone(keys),
                    values,
                }))
            }
            Type::Part(keys, parts, is_sequence) => {
                let values = parts.iter().map(|part| self.placeholder(part)).collect();
                Val::Part(Rc::new(Partial {
                    keys: Rc::clone(keys),
                    present: node,
                    values,
                    is_sequence: *is_sequence,
                    is_blank: false,
                }))
            }
            Type::Either(parts) => Val::Either(Rc::new(Choice {
                which: node,
                parts: parts.iter().map(|part| self.placeholder(part)).collect(),
            })),
        }
    }

    /// Lay out a variable and read it from the row.
    pub(super) fn read(&mut self, of: &Type, layout: &mut Layout) -> Val {
        let mut leaf = |bits: u32, low: i64| {
            if bits == 0 {
                return self.graph.int(low);
            }
            let at = u32::try_from(layout.leaf(bits, low)).unwrap_or(u32::MAX);
            self.graph.add(Op::Leaf(at))
        };
        match of {
            Type::Truth => Val::Truth(leaf(1, 0)),
            Type::Int(low, high) => Val::Int(*low, *high, leaf(range_width(*low, *high), *low)),
            Type::Atom(universe) => {
                let node = leaf(universe_width(universe), 0);
                Val::Atom(Rc::clone(universe), node)
            }
            Type::Set(universe) => {
                let node = leaf(set_width(universe), 0);
                Val::Set(Rc::clone(universe), node)
            }
            Type::Map(keys, parts) => {
                let values = parts.iter().map(|part| self.read(part, layout)).collect();
                Val::Map(Rc::new(Fields {
                    keys: Rc::clone(keys),
                    values,
                }))
            }
            Type::Part(keys, parts, is_sequence) => {
                let present = leaf(set_width(keys), 0);
                let values = parts.iter().map(|part| self.read(part, layout)).collect();
                Val::Part(Rc::new(Partial {
                    keys: Rc::clone(keys),
                    present,
                    values,
                    is_sequence: *is_sequence,
                    is_blank: true,
                }))
            }
            Type::Either(parts) => {
                let which = leaf(width(u64::try_from(parts.len()).unwrap_or(0)), 0);
                let parts = parts.iter().map(|part| self.read(part, layout));
                let parts = parts.collect();
                Val::Either(Rc::new(Choice { which, parts }))
            }
        }
    }

    /// The leaves that change when a variable becomes `value`.
    pub(super) fn write(
        &mut self,
        of: &Type,
        value: &Val,
        at: &mut u32,
        out: &mut Vec<(u32, Node)>,
    ) -> Result<()> {
        let (node, bits) = match of {
            Type::Truth => (self.truth(value)?, 1),
            Type::Int(low, high) => (self.int(value)?.2, range_width(*low, *high)),
            Type::Atom(universe) => {
                let (from, node) = self.atom(value)?;
                (
                    self.reindex(node, &from, universe),
                    universe_width(universe),
                )
            }
            Type::Set(universe) => {
                let (from, node) = self.set(value)?;
                (self.lift(node, &from, universe)?, set_width(universe))
            }
            Type::Map(keys, parts) => {
                let fields = Self::fields(value).ok_or(Decline("function value"))?;
                for (key, part) in keys.iter().zip(parts) {
                    let value = fields.get(key).ok_or(Decline("function key"))?;
                    self.write(part, value, at, out)?;
                }
                return Ok(());
            }
            Type::Part(keys, parts, _) => {
                return self.write_partial((keys, parts), value, at, out);
            }
            Type::Either(parts) => {
                let mut end = *at;
                if self.is_kept(of, value, &mut end) {
                    *at = end;
                    return Ok(());
                }
                return self.write_choice(parts, value, at, out);
            }
        };
        if bits > 0 {
            // The relation already stops where a value fails.
            let node = self.graph.bare(node);
            if self.graph.op(node) != &Op::Leaf(*at) {
                out.push((*at, node));
            }
            *at += 1;
        }
        Ok(())
    }
}

/// Store a constant in the row, leaf by leaf. `None` if the type does not
/// cover it.
pub(super) fn encode(
    of: &Type,
    value: &Value,
    leaves: &mut std::slice::Iter<'_, Leaf>,
    row: &mut [u64],
) -> Option<()> {
    let (word, bits) = match of {
        Type::Truth => (Word::from(value.as_bool()?), 1),
        Type::Int(low, high) => {
            let value = i64::from(value.as_int()?);
            if !(*low..=*high).contains(&value) {
                return None;
            }
            (super::graph::from_int(value), range_width(*low, *high))
        }
        Type::Atom(universe) => (
            Word::try_from(universe.position(value)?).ok()?,
            universe_width(universe),
        ),
        Type::Set(universe) => (set_bits(universe, value)?, set_width(universe)),
        Type::Map(keys, types) => {
            for (value, part) in parts(value, keys)?.into_iter().zip(types) {
                encode(part, value, leaves, row)?;
            }
            return Some(());
        }
        Type::Either(parts) => {
            let own = super::choice::part_of(parts, value)?;
            leaves.next()?.store(row, Word::try_from(own).ok()?);
            for (at, part) in parts.iter().enumerate() {
                if at == own {
                    encode(part, value, leaves, row)?;
                } else {
                    leaves.by_ref().take(leaf_count(part)).for_each(drop);
                }
            }
            return Some(());
        }
        Type::Part(keys, parts, is_sequence) => {
            let present = Builder::present_bits(keys, value)?;
            // The type claims that the keys of a sequence come in order.
            if *is_sequence && present & (present + 1) != 0 {
                return None;
            }
            if keys.len() > 0 {
                leaves.next()?.store(row, present);
            }
            let entries: Vec<_> = value.entries().ok()?.collect();
            for (key, part) in keys.values.iter().zip(parts) {
                match entries.iter().find(|(own, _)| own.key() == key.key()) {
                    Some((_, value)) => encode(part, value, leaves, row)?,
                    None => leaves.by_ref().take(leaf_count(part)).for_each(drop),
                }
            }
            return Some(());
        }
    };
    if bits > 0 {
        leaves.next()?.store(row, word);
    }
    Some(())
}
