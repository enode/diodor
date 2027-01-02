//! Functions whose domain depends on the state, such as sequences.

use std::rc::Rc;
use std::sync::Arc;

use diodor_values::{Kind, Value};

use super::graph::{Arith, Node, Op, Word};
use super::layout::Type;
use super::value::{
    Builder, Cases, Fields, MAX_CASES, Shape, Universe, Val, constant_map, full_mask,
};
use super::{Decline, Result};

/// Longest sequence. A state that needs a longer one fails.
pub(super) const MAX_LENGTH: usize = 32;
/// Largest number of keys.
const MAX_KEYS: usize = 64;

/// A function that has a value under each key whose bit in `present` is set.
/// The other values mean nothing, and can fail.
#[derive(Debug)]
pub(super) struct Partial {
    pub(super) keys: Rc<Universe>,
    pub(super) present: Node,
    pub(super) values: Vec<Val>,
    /// Whether the keys are 1, 2, ... and those present always come first.
    pub(super) is_sequence: bool,
    /// Whether the other values are blank, as they are in a row.
    pub(super) is_blank: bool,
}

/// Whether the keys are those of a sequence.
pub(super) fn numbered(keys: &[Value]) -> bool {
    let mut keys = (1..).zip(keys);
    keys.all(|(position, key)| key.as_int() == Some(position))
}

const fn is_function(value: &Value) -> bool {
    matches!(value.kind(), Kind::Function | Kind::Tuple | Kind::Record)
}

/// Whether TLC can stop when it compares two domains with some of these keys. It
/// does for an interval and a set with a model value.
pub(super) fn mixes_keys(keys: &[Value]) -> bool {
    keys.iter().any(|key| key.as_int().is_some())
        && keys.iter().any(|key| key.model_type().is_some())
}

/// Whether the zero bits of a missing value stand for the same value in both.
pub(super) fn same_blank(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::Truth(_), Val::Truth(_)) | (Val::Set(..), Val::Set(..)) => true,
        (Val::Int(low, ..), Val::Int(least, ..)) => low == least,
        (Val::Atom(one, _), Val::Atom(other, _)) => {
            match (one.values.first(), other.values.first()) {
                (Some(a), Some(b)) => a.key() == b.key(),
                _ => false,
            }
        }
        (Val::Map(one), Val::Map(other)) => {
            one.values.len() == other.values.len()
                && one
                    .values
                    .iter()
                    .zip(&other.values)
                    .all(|(a, b)| same_blank(a, b))
        }
        (Val::Part(one), Val::Part(other)) => one.is_blank && other.is_blank,
        _ => false,
    }
}

/// The keys of a function type, whether one of them can be missing, and
/// whether it is a sequence.
type Parts = (Rc<Universe>, Vec<Type>, bool);

impl Builder<'_> {
    /// A function as a partial one.
    pub(super) fn partial(&mut self, value: &Val) -> Result<Rc<Partial>> {
        const OTHER: Decline = Decline("function operation on another value");
        match value {
            Val::Part(partial) => return Ok(Rc::clone(partial)),
            Val::Atom(universe, index) if universe.values.iter().all(is_function) => {
                return self.partial_cases(&universe.values, *index);
            }
            _ if let Some(value) = self.with_shape(value, Shape::Map)? => {
                return self.partial(&value);
            }
            _ => {}
        }
        let fields = Self::fields(value).ok_or(OTHER)?;
        if matches!(value, Val::Const(value) if !is_function(value)) {
            return Err(OTHER);
        }
        let keys = self.universe(fields.keys.to_vec())?;
        let values = keys.values.iter();
        let values = values.map(|key| fields.get(key).cloned().ok_or(OTHER));
        Ok(Rc::new(Partial {
            present: self.graph.constant(full_mask(keys.len())?),
            values: values.collect::<Result<_>>()?,
            is_sequence: numbered(&keys.values),
            is_blank: false,
            keys,
        }))
    }

    /// Split a choice between constant functions by key.
    fn partial_cases(&mut self, functions: &[Value], index: Node) -> Result<Rc<Partial>> {
        let maps: Vec<Rc<Fields>> = functions
            .iter()
            .filter_map(|value| Self::fields(&Val::Const(value.clone())))
            .collect();
        let keys = maps.iter().flat_map(|map| map.keys.iter().cloned());
        let keys = self.universe(keys.collect())?;
        full_mask(keys.len())?;
        let mut masks = Vec::with_capacity(maps.len());
        for map in &maps {
            let mut positions = map.keys.iter().map(|key| keys.position(key));
            let mask = positions.try_fold(0, |mask, at| Some(mask | (1 << at?)));
            masks.push(mask);
        }
        let mut values = Vec::with_capacity(keys.len());
        for key in &keys.values {
            let column: Vec<Option<Value>> = maps
                .iter()
                .map(|map| match map.get(key) {
                    Some(Val::Const(value)) => Some(value.clone()),
                    _ => None,
                })
                .collect();
            // Any value will do where there is none.
            let spare = column.iter().flatten().next().cloned();
            let column: Vec<_> = column
                .into_iter()
                .map(|value| value.or_else(|| spare.clone()))
                .collect();
            values.push(self.lookup(&column, index)?);
        }
        Ok(Rc::new(Partial {
            present: self.graph.table(index, masks),
            values,
            is_sequence: functions.iter().all(|value| value.kind() == Kind::Tuple),
            is_blank: false,
            keys,
        }))
    }

    pub(super) fn present(&mut self, partial: &Partial, at: usize) -> Node {
        self.graph.bit(partial.present, at)
    }

    /// A function that fails where one of its values does. Keys that are never
    /// present are left out.
    pub(super) fn build_partial(&mut self, partial: Partial) -> Result<Val> {
        if partial.keys.len() > MAX_KEYS {
            return Err(Decline("function with many keys that can be missing"));
        }
        if let Some(mask) = self.graph.known(partial.present) {
            let (mut keys, mut values) = (Vec::new(), Vec::new());
            for (at, (key, value)) in partial.keys.values.iter().zip(partial.values).enumerate() {
                if (mask >> at) & 1 == 1 {
                    keys.push(key.clone());
                    values.push(value);
                }
            }
            return self.map(keys, values);
        }
        let value = Val::Part(Rc::new(partial));
        let failure = self.failure(&value);
        self.guarded(failure, value)
    }

    /// Fails where the function or one of the values it has fails.
    pub(super) fn partial_failure(&mut self, partial: &Partial) -> Option<Node> {
        let yes = self.graph.truth(true);
        let mut all = self
            .graph
            .can_fail(partial.present)
            .then(|| self.graph.after(partial.present, yes));
        for (at, value) in partial.values.iter().enumerate() {
            let Some(fails) = self.failure(value) else {
                continue;
            };
            let present = self.present(partial, at);
            let fails = self.graph.select(present, fails, yes);
            let fails = self.graph.can_fail(fails).then_some(fails);
            all = self.either_failure(all, fails);
        }
        all
    }

    pub(super) fn guarded_partial(&mut self, first: Node, partial: &Partial) -> Result<Val> {
        let values = partial.values.iter();
        let values = values.map(|value| self.guarded(Some(first), value.clone()));
        let values = values.collect::<Result<_>>()?;
        Ok(Val::Part(Rc::new(Partial {
            keys: Rc::clone(&partial.keys),
            present: self.graph.after(first, partial.present),
            values,
            is_sequence: partial.is_sequence,
            is_blank: partial.is_blank,
        })))
    }

    pub(super) fn domain(&mut self, value: &Val) -> Result<Val> {
        let partial = self.partial(value)?;
        Ok(Val::Set(Rc::clone(&partial.keys), partial.present))
    }

    /// The value under `key`. Fails where there is none.
    pub(super) fn partial_value(&mut self, partial: &Partial, key: &Val) -> Result<Val> {
        if let Val::Const(key) = key {
            self.meet(partial.keys.values.iter().chain([key]))?;
            let Some(at) = partial.keys.position(key) else {
                return Ok(Val::Fail);
            };
            let present = self.present(partial, at);
            return self.only_where(present, &partial.values[at]);
        }
        let mut result = Val::Fail;
        for (at, other) in partial.keys.values.iter().enumerate().rev() {
            let matches = self.equal(key, &Val::Const(other.clone()))?;
            let present = self.present(partial, at);
            let matches = self.graph.and(matches, present);
            if !self.graph.is_false(matches) {
                result = self.select(matches, &partial.values[at], &result)?;
            }
        }
        Ok(result)
    }

    /// The keys of two functions that can meet in a comparison.
    fn merge_keys(&self, a: &Rc<Universe>, b: &Rc<Universe>) -> Result<Rc<Universe>> {
        let keys = self.merge(a, b)?;
        if mixes_keys(&keys.values) {
            return Err(Decline("functions of integers and of model values"));
        }
        Ok(keys)
    }

    pub(super) fn equal_partial(&mut self, a: &Val, b: &Val) -> Result<Node> {
        let (Ok(x), Ok(y)) = (self.partial(a), self.partial(b)) else {
            return self.equal_kinds(a, b);
        };
        let keys = self.merge_keys(&x.keys, &y.keys)?;
        full_mask(keys.len())?;
        let first = self.lift(x.present, &x.keys, &keys)?;
        let second = self.lift(y.present, &y.keys, &keys)?;
        let same = self.graph.eq(first, second);
        let mut parts = Vec::with_capacity(x.values.len());
        for (at, (key, value)) in x.keys.values.iter().zip(&x.values).enumerate() {
            let Some(other) = y.keys.position(key) else {
                continue;
            };
            let present = self.present(&x, at);
            let both = self.graph.and(same, present);
            if !self.graph.is_false(both) {
                parts.push((both, self.equal(value, &y.values[other])?));
            }
        }
        // TLC can compare the parts in another order.
        let equal = self.quantify(&parts, true);
        Ok(self.graph.and(same, equal))
    }

    pub(super) fn select_partial(&mut self, condition: Node, a: &Val, b: &Val) -> Result<Val> {
        let (x, y) = (self.partial(a)?, self.partial(b)?);
        let keys = self.merge_keys(&x.keys, &y.keys)?;
        full_mask(keys.len())?;
        let first = self.lift(x.present, &x.keys, &keys)?;
        let second = self.lift(y.present, &y.keys, &keys)?;
        let mut values = Vec::with_capacity(keys.len());
        for key in &keys.values {
            let one = x.keys.position(key).map(|at| &x.values[at]);
            let other = y.keys.position(key).map(|at| &y.values[at]);
            values.push(match (one, other) {
                (Some(one), Some(other)) => self.select(condition, one, other)?,
                (one, other) => one.or(other).cloned().unwrap_or(Val::Fail),
            });
        }
        let present = self.graph.select(condition, first, second);
        self.build_partial(Partial {
            keys,
            present,
            values,
            is_sequence: x.is_sequence && y.is_sequence,
            is_blank: false,
        })
    }

    /// Every function that `partial` can be, and the index of the current one.
    pub(super) fn partial_every(&mut self, partial: &Partial, limit: usize) -> Option<Cases> {
        let mut parts = Vec::with_capacity(partial.values.len());
        for value in &partial.values {
            parts.push(self.cases(value, limit)?);
        }
        if !partial.is_sequence {
            return self.any_keys(partial, parts, limit);
        }
        // Without this, `Append` could make a type longer although its length is
        // tested first.
        let count = self.graph.count(partial.present);
        let most = i64::try_from(parts.len()).ok()?;
        let (_, most) = self.narrowed(0, most, count);
        let (mut all, mut index) = (Vec::new(), self.graph.constant(0));
        for length in 0..=usize::try_from(most).ok()? {
            let (rows, node) = self.product(&parts[..length], limit)?;
            let before = i64::try_from(all.len()).ok()?;
            for row in rows {
                all.push(constant_map(&partial.keys.values[..length], row)?);
            }
            if all.len() > limit {
                return None;
            }
            if let Some(last) = length.checked_sub(1) {
                let node = self.graph.offset(node, before);
                let reached = self.present(partial, last);
                index = self.graph.select(reached, node, index);
            }
        }
        // An empty sequence can fail as well.
        Some((all, self.graph.after(partial.present, index)))
    }

    fn any_keys(
        &mut self,
        partial: &Partial,
        mut parts: Vec<Cases>,
        limit: usize,
    ) -> Option<Cases> {
        // The first case of each key stands for its absence.
        for (at, (values, index)) in parts.iter_mut().enumerate() {
            values.insert(0, values.first()?.clone());
            let (present, next) = (self.present(partial, at), self.graph.offset(*index, 1));
            let none = self.graph.constant(0);
            *index = self.graph.select(present, next, none);
        }
        let sizes: Vec<usize> = parts.iter().map(|(values, _)| values.len()).collect();
        let (rows, index) = self.product(&parts, limit)?;
        let mut all = Vec::with_capacity(rows.len());
        for (at, row) in rows.into_iter().enumerate() {
            let (mut keys, mut values, mut rest) = (Vec::new(), Vec::new(), at);
            let mut slots: Vec<_> = partial.keys.values.iter().zip(row).zip(&sizes).collect();
            while let Some(((key, value), size)) = slots.pop() {
                if rest % size != 0 {
                    keys.insert(0, key.clone());
                    values.insert(0, value);
                }
                rest /= size;
            }
            all.push(constant_map(&keys, values)?);
        }
        Some((all, self.graph.after(partial.present, index)))
    }

    /// Whether the value is always a function.
    pub(super) fn is_function(value: &Val) -> bool {
        match value {
            Val::Atom(universe, _) => universe.values.iter().all(is_function),
            Val::Map(_) | Val::Part(_) => true,
            Val::Const(value) => is_function(value),
            _ => false,
        }
    }

    /// The keys and part types of a function type.
    pub(super) fn type_parts(&mut self, of: &Type) -> Result<Option<Parts>> {
        Ok(match of {
            Type::Part(keys, parts, is_sequence) => {
                Some((Rc::clone(keys), parts.clone(), *is_sequence))
            }
            Type::Map(keys, parts) => {
                let universe = self.universe(keys.to_vec())?;
                let mut ordered = Vec::with_capacity(parts.len());
                for key in &universe.values {
                    let at = keys.iter().position(|own| own.key() == key.key());
                    ordered.extend(at.and_then(|at| parts.get(at)).cloned());
                }
                let is_sequence = numbered(&universe.values);
                Some((universe, ordered, is_sequence))
            }
            Type::Atom(universe) if universe.values.iter().all(is_function) => {
                let index = self.graph.add(Op::Leaf(u32::MAX));
                let partial = self.partial_cases(&universe.values, index)?;
                let parts = partial.values.iter().map(|value| self.type_of(value));
                let parts = parts.collect::<Result<_>>()?;
                Some((Rc::clone(&partial.keys), parts, partial.is_sequence))
            }
            _ => None,
        })
    }

    pub(super) fn join_parts(&mut self, a: &Parts, b: &Parts) -> Result<Type> {
        let keys = self.merge_keys(&a.0, &b.0)?;
        if keys.len() > MAX_KEYS {
            return Err(Decline("function with many keys that can be missing"));
        }
        let mut parts = Vec::with_capacity(keys.len());
        for key in &keys.values {
            let one = a.0.position(key).map(|at| &a.1[at]);
            let other = b.0.position(key).map(|at| &b.1[at]);
            parts.push(match (one, other) {
                (Some(one), Some(other)) => self.join_types(one, other)?,
                (one, other) => one.or(other).cloned().ok_or(Decline("function key"))?,
            });
        }
        Ok(Type::Part(keys, parts, a.2 && b.2))
    }

    /// Make room for longer sequences at once, if they are still growing.
    pub(super) fn lengthen(&mut self, new: &mut Type, old: &Type) -> Result<()> {
        match (new, old) {
            (Type::Map(_, new), Type::Map(_, old)) if new.len() == old.len() => {
                for (new, old) in new.iter_mut().zip(old) {
                    self.lengthen(new, old)?;
                }
            }
            (Type::Part(keys, parts, true), Type::Part(old, ..)) if keys.len() > old.len() => {
                let length = (keys.len() + 1)
                    .next_power_of_two()
                    .min(self.bounds.longest);
                let Some(last) = parts.last().cloned() else {
                    return Ok(());
                };
                *keys = self.positions(length)?;
                parts.resize(keys.len(), last);
            }
            _ => {}
        }
        Ok(())
    }

    /// The keys of a sequence of this length.
    fn positions(&self, length: usize) -> Result<Rc<Universe>> {
        self.universe((1..).map(Value::int).take(length).collect())
    }

    /// A sequence and its length. Fails where a function is not a sequence.
    fn sequence(&mut self, value: &Val) -> Result<(Rc<Partial>, (usize, usize, Node))> {
        let partial = self.partial(value)?;
        if !partial.is_sequence {
            return Err(Decline("sequence operation on another function"));
        }
        let length = self.graph.count(partial.present);
        let most = i64::try_from(partial.keys.len()).unwrap_or(i64::MAX);
        let (low, high, node) = self.int(&Val::Int(0, most, length))?;
        let index = |bound: i64| usize::try_from(bound).unwrap_or(0);
        Ok((partial, (index(low), index(high), node)))
    }

    pub(super) fn length(&mut self, value: &Val) -> Result<Val> {
        let (partial, _) = self.sequence(value)?;
        let most = i64::try_from(partial.keys.len()).unwrap_or(i64::MAX);
        let length = self.graph.count(partial.present);
        Ok(match self.graph.known(length) {
            Some(known) => Val::Const(Value::int(
                i32::try_from(known).map_err(|_| Decline("long sequence"))?,
            )),
            None => Val::Int(0, most, length),
        })
    }

    pub(super) fn append(&mut self, sequence: &Val, value: &Val) -> Result<Val> {
        let (old, (low, high, length)) = self.sequence(sequence)?;
        let keys = self.positions((high + 1).min(self.bounds.longest))?;
        let mut values = Vec::with_capacity(keys.len());
        for at in 0..keys.len() {
            values.push(match old.values.get(at) {
                Some(own) if at < low => own.clone(),
                Some(own) => {
                    // What comes after the new element stays as it is.
                    let present = self.present(&old, at);
                    let absent = self.graph.not(present);
                    let here = match at.checked_sub(1) {
                        Some(last) => {
                            let before = self.present(&old, last);
                            self.graph.and(before, absent)
                        }
                        None => absent,
                    };
                    self.select(here, value, own)?
                }
                None => value.clone(),
            });
        }
        let is_blank = old.is_blank
            && keys.len() == old.keys.len()
            && old
                .values
                .iter()
                .zip(&values)
                .all(|(a, b)| same_blank(a, b));
        self.bounds.guessed |= high >= self.bounds.longest;
        // A bit past the end is never set, as the length has an upper bound.
        let up = |at: usize| u8::try_from((at + 1).min(keys.len() - 1)).unwrap_or(0);
        let up: Arc<[u8]> = (0..old.keys.len()).map(up).collect();
        let moved = self.graph.remap(old.present, &up);
        let first = self.graph.constant(1);
        let partial = Partial {
            present: self.graph.join(moved, first),
            keys,
            values,
            is_sequence: true,
            is_blank,
        };
        let result = self.build_partial(partial)?;
        if high < self.bounds.longest {
            return Ok(result);
        }
        let most = self
            .graph
            .int(i64::try_from(self.bounds.longest).unwrap_or(0));
        let fits = self.graph.less(length, most);
        self.only_where(fits, &result)
    }

    /// The function `key :> value`.
    pub(super) fn single(&mut self, key: &Val, value: &Val) -> Result<Val> {
        if let Val::Const(key) = key {
            return self.map(vec![key.clone()], vec![value.clone()]);
        }
        let cases = self.cases(key, MAX_KEYS);
        let (keys, index) = cases.ok_or(Decline("function with many keys that can be missing"))?;
        let universe = self.universe(keys.clone())?;
        let present = self.singles(&universe, &keys, index);
        let failure = self.failure(key);
        let result = self.build_partial(Partial {
            present,
            values: vec![value.clone(); universe.len()],
            keys: universe,
            is_sequence: false,
            is_blank: false,
        })?;
        self.guarded(failure, result)
    }

    /// The function `a @@ b`, which has the values of `a` where both have a key.
    pub(super) fn combine_functions(&mut self, a: &Val, b: &Val) -> Result<Val> {
        let (x, y) = (self.partial(a)?, self.partial(b)?);
        let keys = self.merge_keys(&x.keys, &y.keys)?;
        full_mask(keys.len())?;
        let first = self.lift(x.present, &x.keys, &keys)?;
        let second = self.lift(y.present, &y.keys, &keys)?;
        let mut values = Vec::with_capacity(keys.len());
        for key in &keys.values {
            let one = x.keys.position(key);
            let other = y.keys.position(key).map(|at| &y.values[at]);
            values.push(match (one, other) {
                (Some(at), Some(other)) => {
                    let present = self.present(&x, at);
                    self.select(present, &x.values[at], other)?
                }
                (Some(at), None) => x.values[at].clone(),
                (None, other) => other.cloned().ok_or(Decline("function key"))?,
            });
        }
        let present = self.graph.join(first, second);
        self.build_partial(Partial {
            present,
            keys,
            values,
            is_sequence: x.is_sequence && y.is_sequence,
            is_blank: false,
        })
    }

    pub(super) fn head(&mut self, sequence: &Val) -> Result<Val> {
        let (own, _) = self.sequence(sequence)?;
        self.partial_value(&own, &Val::Const(Value::int(1)))
    }

    pub(super) fn tail(&mut self, sequence: &Val) -> Result<Val> {
        let (own, (_, high, _)) = self.sequence(sequence)?;
        if high == 0 {
            return Ok(Val::Fail);
        }
        let rest = self.graph.constant(full_mask(own.keys.len())? & !1);
        let rest = self.graph.meet(own.present, rest);
        let down = |at: usize| u8::try_from(at.saturating_sub(1)).unwrap_or(0);
        let down: Arc<[u8]> = (0..own.keys.len()).map(down).collect();
        let present = self.graph.remap(rest, &down);
        let result = self.build_partial(Partial {
            keys: self.positions(high - 1)?,
            present,
            values: own.values[1..high].to_vec(),
            is_sequence: true,
            is_blank: own.is_blank,
        })?;
        let any = self.present(&own, 0);
        self.only_where(any, &result)
    }

    /// The `present` bits for each length up to `most`. Longer ones fail.
    fn prefix(&mut self, length: Node, most: usize) -> Result<Node> {
        self.bounds.guessed |= most > self.bounds.longest;
        let masks = (0..=most.min(self.bounds.longest)).map(|length| full_mask(length).map(Some));
        let masks = masks.collect::<Result<_>>()?;
        let present = self.graph.table(length, masks);
        if most <= self.bounds.longest {
            return Ok(present);
        }
        // The table has no entry to fail with there.
        let limit = i64::try_from(self.bounds.longest).unwrap_or(0);
        let limit = self.graph.int(limit);
        let too_long = self.graph.less(limit, length);
        let (yes, no) = (self.graph.truth(true), self.graph.fail());
        let fits = self.graph.select(too_long, no, yes);
        Ok(self.graph.after(fits, present))
    }

    pub(super) fn concatenate(&mut self, a: &Val, b: &Val) -> Result<Val> {
        let (x, (low, high, length)) = self.sequence(a)?;
        let (y, (_, more, other)) = self.sequence(b)?;
        let keys = self.positions((high + more).min(self.bounds.longest))?;
        let mut values = Vec::with_capacity(keys.len());
        for at in 0..keys.len() {
            let mut value = Val::Fail;
            for before in low..=high.min(at) {
                if let Some(theirs) = y.values.get(at - before) {
                    let word = self.graph.int(i64::try_from(before).unwrap_or(0));
                    let here = self.graph.eq(length, word);
                    value = self.select(here, theirs, &value)?;
                }
            }
            if let Some(own) = x.values.get(at) {
                let present = self.present(&x, at);
                value = self.select(present, own, &value)?;
            }
            values.push(value);
        }
        let graph = &mut self.graph;
        let total = match (graph.known(length), graph.known(other)) {
            (Some(a), Some(b)) => graph.constant(a + b),
            _ => graph.add(Op::Arith(Arith::Add, length, other, false)),
        };
        let present = self.prefix(total, high + more)?;
        self.build_partial(Partial {
            present,
            keys,
            values,
            is_sequence: true,
            is_blank: false,
        })
    }

    pub(super) fn sub_sequence(&mut self, sequence: &Val, from: &Val, to: &Val) -> Result<Val> {
        let (own, (_, high, length)) = self.sequence(sequence)?;
        let ((low, most, first), (_, end, last)) = (self.int(from)?, self.int(to)?);
        let longest = i64::try_from(high).unwrap_or(0).min(end - low.max(1) + 1);
        let longest = usize::try_from(longest.max(0)).unwrap_or(0);
        let keys = self.positions(longest)?;
        let mut values = Vec::with_capacity(longest);
        for at in 0..longest {
            let mut value = Val::Fail;
            for start in low.max(1)..=most.min(i64::try_from(high).unwrap_or(0)) {
                let source = usize::try_from(start - 1).unwrap_or(usize::MAX);
                if let Some(theirs) = own.values.get(source.saturating_add(at)) {
                    let word = self.graph.int(start);
                    let here = self.graph.eq(first, word);
                    value = self.select(here, theirs, &value)?;
                }
            }
            values.push(value);
        }
        // `last < first` gives an empty sequence, whatever the bounds are.
        let graph = &mut self.graph;
        let (zero, one) = (graph.int(0), graph.int(1));
        let empty = graph.less(last, first);
        let count = graph.add(Op::Arith(Arith::Sub, last, first, false));
        let count = graph.offset(count, 1);
        let count = graph.select(empty, zero, count);
        let (early, late) = (graph.less(first, one), graph.less(length, last));
        let outside = graph.or(early, late);
        let inside = graph.not(outside);
        let fine = graph.or(empty, inside);
        let present = self.prefix(count, longest)?;
        // The count only makes sense where the bounds do.
        let none = self.graph.constant(0);
        let present = self.graph.select(fine, present, none);
        let result = self.build_partial(Partial {
            keys,
            present,
            values,
            is_sequence: true,
            is_blank: false,
        })?;
        self.only_where(fine, &result)
    }

    /// The value that stands for no value in a row, where all bits are zero.
    pub(super) fn blank(of: &Type) -> Result<Val> {
        Ok(Val::Const(match of {
            Type::Truth => Value::bool(false),
            Type::Int(low, _) => {
                Value::int(i32::try_from(*low).map_err(|_| Decline("large integer"))?)
            }
            Type::Atom(universe) => universe.values.first().ok_or(Decline("atom"))?.clone(),
            Type::Set(_) => Value::empty_set(),
            Type::Map(keys, parts) => {
                let mut values = Vec::with_capacity(parts.len());
                for part in parts {
                    if let Val::Const(value) = Self::blank(part)? {
                        values.push(value);
                    }
                }
                constant_map(keys, values).ok_or(Decline("function value"))?
            }
            Type::Part(..) => constant_map(&[], Vec::new()).ok_or(Decline("function value"))?,
            Type::Either(parts) => return Self::blank(parts.first().ok_or(Decline("choice"))?),
        }))
    }

    /// Whether `value` is what the row already has from leaf `at` on.
    pub(super) fn is_kept(&self, of: &Type, value: &Val, at: &mut u32) -> bool {
        let mut leaf = |node: Node, bits: bool| {
            let own = !bits || self.graph.op(self.graph.bare(node)) == &Op::Leaf(*at);
            *at += u32::from(bits);
            own
        };
        match (of, value) {
            (Type::Truth, Val::Truth(node)) => leaf(*node, true),
            (Type::Int(low, high), Val::Int(least, most, node)) => {
                leaf(*node, low != high) && (low != high || (least == low && most == high))
            }
            (Type::Atom(own), Val::Atom(other, node)) => {
                Rc::ptr_eq(own, other) && leaf(*node, own.len() > 1)
            }
            (Type::Set(own), Val::Set(other, node)) => {
                Rc::ptr_eq(own, other) && leaf(*node, own.len() > 0)
            }
            (Type::Map(keys, parts), Val::Map(fields)) => {
                Rc::ptr_eq(keys, &fields.keys)
                    && parts
                        .iter()
                        .zip(&fields.values)
                        .all(|(part, value)| self.is_kept(part, value, at))
            }
            (Type::Part(keys, parts, _), Val::Part(partial)) => {
                Rc::ptr_eq(keys, &partial.keys)
                    && leaf(partial.present, keys.len() > 0)
                    && parts
                        .iter()
                        .zip(&partial.values)
                        .all(|(part, value)| self.is_kept(part, value, at))
            }
            (Type::Either(parts), Val::Either(choice)) => {
                parts.len() == choice.parts.len()
                    && leaf(choice.which, true)
                    && parts
                        .iter()
                        .zip(&choice.parts)
                        .all(|(part, value)| self.is_kept(part, value, at))
            }
            _ => false,
        }
    }

    /// The leaves that change when a variable becomes this function. What is
    /// not present is blank, so that equal functions have equal rows.
    pub(super) fn write_partial(
        &mut self,
        (keys, parts): (&Rc<Universe>, &[Type]),
        value: &Val,
        at: &mut u32,
        out: &mut Vec<(u32, Node)>,
    ) -> Result<()> {
        let partial = self.partial(value)?;
        let present = self.graph.bare(partial.present);
        let present = self.lift(present, &partial.keys, keys)?;
        let mut same_keys = true;
        if keys.len() > 0 {
            same_keys = self.graph.op(present) == &Op::Leaf(*at);
            if !same_keys {
                out.push((*at, present));
            }
            *at += 1;
        }
        for (key, part) in keys.values.iter().zip(parts) {
            let blank = Self::blank(part)?;
            let Some(position) = partial.keys.position(key) else {
                self.write(part, &blank, at, out)?;
                continue;
            };
            let value = &partial.values[position];
            let mut end = *at;
            if same_keys && self.is_kept(part, value, &mut end) {
                *at = end;
                continue;
            }
            if partial.is_blank && is_zero_blank(part, value) {
                self.write(part, value, at, out)?;
                continue;
            }
            let there = self.graph.bit(partial.present, position);
            let value = self.select(there, value, &blank)?;
            self.write(part, &value, at, out)?;
        }
        Ok(())
    }

    /// The bits of `present` for a constant function, unless it has other keys.
    pub(super) fn present_bits(keys: &Universe, value: &Value) -> Option<Word> {
        if !is_function(value) {
            return None;
        }
        let mut entries = value.entries().ok()?;
        entries.try_fold(0, |mask, (key, _)| Some(mask | (1 << keys.position(&key)?)))
    }

    /// Whether comparing these as partial functions is better than case by case.
    pub(super) fn prefers_partial(&mut self, a: &Val, b: &Val) -> bool {
        if matches!(a, Val::Part(_)) || matches!(b, Val::Part(_)) {
            return true;
        }
        let sequences = |value: &Val| match value {
            Val::Atom(universe, _) => universe
                .values
                .iter()
                .all(|value| value.kind() == Kind::Tuple),
            _ => Self::fields(value).is_some_and(|fields| numbered(&fields.keys)),
        };
        if sequences(a) && sequences(b) {
            return true;
        }
        let functions = |value: &Val| match value {
            Val::Atom(universe, _) => universe.values.iter().all(is_function),
            _ => Self::fields(value).is_some(),
        };
        functions(a)
            && functions(b)
            && (self.count_cases(a) > MAX_CASES || self.count_cases(b) > MAX_CASES)
    }
}

/// Whether a blank value of another row is blank in this type too.
fn is_zero_blank(of: &Type, value: &Val) -> bool {
    match (of, value) {
        (Type::Truth, Val::Truth(_)) | (Type::Set(_), Val::Set(..)) => true,
        (Type::Int(low, _), Val::Int(least, ..)) => low == least,
        (Type::Atom(own), Val::Atom(other, _)) => {
            match (own.values.first(), other.values.first()) {
                (Some(a), Some(b)) => a.key() == b.key(),
                _ => false,
            }
        }
        (Type::Map(_, parts), Val::Map(fields)) => {
            parts.len() == fields.values.len()
                && parts
                    .iter()
                    .zip(&fields.values)
                    .all(|(part, value)| is_zero_blank(part, value))
        }
        (Type::Part(..), Val::Part(partial)) => partial.is_blank,
        _ => false,
    }
}
