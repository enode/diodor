//! Equality, membership and branches over typed values.

use std::collections::HashMap;
use std::rc::Rc;

use diodor_values::{Kind, Members, ModelType, Origin, Value};

use super::choice::MAX_MIXED;
use super::graph::{Node, Word};
use super::value::{Builder, Fields, MAX_CASES, Shape, Universe, Val};
use super::{Decline, Result};

impl Builder<'_> {
    pub(super) fn equal(&mut self, a: &Val, b: &Val) -> Result<Node> {
        let node = self.equal_parts(a, b)?;
        // Both sides are evaluated in full before they are compared.
        let (a, b) = (self.failure(a), self.failure(b));
        let failure = self.either_failure(a, b);
        Ok(self.guarded_node(failure, node))
    }

    /// Whether an unchanged variable has the `same` value. TLC prints a warning
    /// where it does not, which is left to the ordinary engine.
    pub(super) fn warned(&mut self, same: Node) -> Node {
        let (yes, no) = (self.graph.truth(true), self.graph.fail());
        self.graph.select(same, yes, no)
    }

    pub(super) fn guarded_node(&mut self, failure: Option<Node>, node: Node) -> Node {
        failure.map_or(node, |failure| self.graph.after(failure, node))
    }

    /// Decline a comparison that TLC cannot make, if it matters which of several
    /// symmetric states it is made in.
    const fn even_failure(&self) -> Result<()> {
        if self.symmetric {
            return Err(Decline("comparison that can fail, with symmetry"));
        }
        Ok(())
    }

    fn equal_parts(&mut self, a: &Val, b: &Val) -> Result<Node> {
        if let (Val::Const(a), Val::Const(b)) = (a, b) {
            self.meet([a, b])?;
            if let Ok(equal) = self.native.eq(a, b) {
                return Ok(self.graph.truth(equal));
            }
            self.even_failure()?;
            return Ok(self.graph.fail());
        }
        if matches!(a, Val::Either(_)) || matches!(b, Val::Either(_)) {
            if a.is_fail() || b.is_fail() {
                return Ok(self.graph.fail());
            }
            return self.equal_kinds(a, b);
        }
        match (a.shape(), b.shape()) {
            (Shape::Fail, _) | (_, Shape::Fail) => Ok(self.graph.fail()),
            (Shape::Truth, Shape::Truth) => {
                let (a, b) = (self.truth(a)?, self.truth(b)?);
                Ok(self.graph.eq(a, b))
            }
            (Shape::Int, Shape::Int) => {
                let (a, b) = (self.int(a)?, self.int(b)?);
                Ok(if a.1 < b.0 || b.1 < a.0 {
                    self.graph.truth(false)
                } else {
                    self.graph.eq(a.2, b.2)
                })
            }
            (Shape::Set, Shape::Set) => {
                let (_, a, b) = self.aligned(a, b)?;
                Ok(self.graph.eq(a, b))
            }
            (Shape::Map, Shape::Map) => self.equal_maps(a, b),
            _ if matches!(a, Val::Part(_)) || matches!(b, Val::Part(_)) => self.equal_partial(a, b),
            (x, y)
                if x != y
                    && (self.count_cases(a) > MAX_MIXED || self.count_cases(b) > MAX_MIXED) =>
            {
                self.equal_kinds(a, b)
            }
            _ => self.equal_cases(a, b),
        }
    }

    fn equal_maps(&mut self, a: &Val, b: &Val) -> Result<Node> {
        if matches!(a, Val::Part(_)) || matches!(b, Val::Part(_)) {
            return self.equal_partial(a, b);
        }
        let (Some(x), Some(y)) = (Self::fields(a), Self::fields(b)) else {
            return self.equal_cases(a, b);
        };
        if !same_keys(&x, &y) {
            return self.different_domains(&x, &y);
        }
        let mut equal = self.graph.truth(true);
        let mut failure = None;
        for (key, value) in x.keys.iter().zip(&x.values) {
            let other = y.get(key).ok_or(Decline("function key"))?;
            let part = self.equal_parts(value, other)?;
            let fails = self.failure(&Val::Truth(part));
            failure = self.either_failure(failure, fails);
            equal = self.graph.and(equal, part);
        }
        // TLC can compare the parts in another order.
        Ok(self.guarded_node(failure, equal))
    }

    /// Functions with different domains differ, unless TLC cannot compare them.
    fn different_domains(&mut self, a: &Fields, b: &Fields) -> Result<Node> {
        let blank = |keys: &[Value]| {
            super::value::constant_map(keys, vec![Value::int(0); keys.len()])
                .ok_or(Decline("function domain"))
        };
        let (a, b) = (blank(&a.keys)?, blank(&b.keys)?);
        self.meet([&a, &b])?;
        match self.native.eq(&a, &b) {
            Ok(false) => Ok(self.graph.truth(false)),
            _ => Err(Decline("comparison of different domains")),
        }
    }

    /// Compare two finite values case by case.
    pub(super) fn equal_cases(&mut self, a: &Val, b: &Val) -> Result<Node> {
        let (Some(left), Some(right)) = (self.cases(a, MAX_CASES), self.cases(b, MAX_CASES)) else {
            return Err(Decline("comparison of values with too many cases"));
        };
        self.meet(left.0.iter().chain(&right.0))?;
        for (many, one) in [(&left, &right), (&right, &left)] {
            if let [only] = &one.0[..]
                && let Some(node) = self.equal_constant(&many.0, many.1, only)
            {
                return Ok(node);
            }
        }
        let same = left.0.len() == right.0.len()
            && left.0.iter().zip(&right.0).all(|(x, y)| x.key() == y.key());
        if same && self.comparable(&left.0, &left.0) {
            return Ok(self.graph.eq(left.1, right.1));
        }
        let (rows, index) = self
            .product(&[left, right], MAX_CASES)
            .ok_or(Decline("comparison with too many cases"))?;
        let entries = rows
            .iter()
            .map(|row| self.native.eq(&row[0], &row[1]).ok().map(Word::from))
            .collect::<Vec<_>>();
        if entries.contains(&None) {
            self.even_failure()?;
        }
        Ok(self.graph.table(index, entries))
    }

    fn equal_constant(&mut self, many: &[Value], index: Node, one: &Value) -> Option<Node> {
        let mut found = None;
        for (at, value) in many.iter().enumerate() {
            if self.native.eq(value, one).ok()? && found.replace(at).is_some() {
                return None;
            }
        }
        Some(match found {
            None => self.graph.truth(false),
            Some(at) => {
                let at = self.graph.constant(Word::try_from(at).ok()?);
                self.graph.eq(index, at)
            }
        })
    }

    /// Whether `item` is in a computed set.
    pub(super) fn member(&mut self, item: &Val, set: &Val) -> Result<Node> {
        if item.is_fail() || set.is_fail() {
            return Ok(self.graph.fail());
        }
        let node = self.member_parts(item, set)?;
        let (item, set) = (self.failure(item), self.failure(set));
        let failure = self.either_failure(item, set);
        Ok(self.guarded_node(failure, node))
    }

    fn member_parts(&mut self, item: &Val, set: &Val) -> Result<Node> {
        if let Val::Either(_) = item
            && self.count_cases(item) > MAX_MIXED
        {
            let mut parts = Vec::new();
            for (here, piece) in self.pieces(item)? {
                parts.push((here, self.member(&piece, set)?));
            }
            return Ok(self.quantify(&parts, false));
        }
        if let Val::Const(set) = set {
            if let Val::Int(..) = item
                && !set.origin().converts()
                && let Some(bounds) = set.contiguous_int_bounds()
            {
                return self.within(item, i64::from(bounds.0), i64::from(bounds.1));
            }
            let Some((values, index)) = self.cases(item, MAX_CASES) else {
                self.mixes |= set.is_empty_set();
                return self.member_by_element(item, &Val::Const(set.clone()));
            };
            let single = Value::set(values.iter().cloned());
            self.meet([set, &single])?;
            // An empty set can come from one that TLC does not list.
            self.mixes |= set.is_empty_set() && !alike(&values, &[]);
            let entries = values
                .iter()
                .map(|value| self.native.contains(set, value).ok().map(Word::from))
                .collect::<Vec<_>>();
            if entries.contains(&None) {
                self.even_failure()?;
            }
            return Ok(self.graph.table(index, entries));
        }
        let (universe, bits) = self.set(set)?;
        let Some((values, index)) = self.cases(item, MAX_CASES) else {
            self.mixes |= universe.len() == 0;
            return self.member_by_element(item, set);
        };
        self.meet(values.iter().chain(&universe.values))?;
        if !self.comparable(&values, &universe.values) {
            return Err(Decline("membership of a value of another type"));
        }
        self.mixes |= !alike(&values, &universe.values);
        universe.admits(&values)?;
        if let [value] = &values[..] {
            return Ok(match universe.position(value) {
                Some(at) => self.graph.bit(bits, at),
                None => self.graph.truth(false),
            });
        }
        let singles = values
            .iter()
            .map(|value| Some(universe.position(value).map_or(0, |at| 1 << at)))
            .collect();
        let single = self.graph.table(index, singles);
        let common = self.graph.meet(bits, single);
        let none = self.graph.constant(0);
        let absent = self.graph.eq(common, none);
        Ok(self.graph.not(absent))
    }

    /// Note whether testing the elements of `a` against `b` meets other types.
    pub(super) fn note_tests(&mut self, a: &Val, b: &Val) -> Result<()> {
        let ((a, _), (b, _)) = (self.set(a)?, self.set(b)?);
        self.mixes |= !alike(&a.values, &b.values);
        b.admits(&a.values)
    }

    /// Note a set that is always empty, and whose elements' type is not known.
    pub(super) fn note_empty(&mut self, set: &Val) -> Result<()> {
        self.mixes |= !matches!(set, Val::Const(_)) && self.set(set)?.0.len() == 0;
        Ok(())
    }

    /// Decline an item with many values if TLC cannot convert one of them.
    fn admits_any(item: &Val, origin: Origin) -> Result<()> {
        if !origin.converts() {
            return Ok(());
        }
        let any = match item {
            Val::Atom(universe, _) => universe.values.clone(),
            Val::Truth(_) => vec![Value::bool(false)],
            Val::Int(..) => vec![Value::int(0)],
            Val::Set(..) => vec![Value::set([])],
            Val::Const(value) => vec![value.clone()],
            // Only the keys count.
            Val::Map(fields) => {
                let entries = fields.keys.iter().map(|key| (key.clone(), Value::int(0)));
                Value::function(entries).into_iter().collect()
            }
            Val::Part(_) | Val::Either(_) => {
                return Err(Decline("item that TLC cannot convert"));
            }
            Val::Fail => return Ok(()),
        };
        if any.is_empty() || any.iter().any(|item| origin.admit(item).is_err()) {
            return Err(Decline("item that TLC cannot convert"));
        }
        Ok(())
    }

    fn member_by_element(&mut self, item: &Val, set: &Val) -> Result<Node> {
        Self::admits_any(item, set.origin())?;
        let mut parts = Vec::new();
        let fields = Self::fields(item);
        for (present, element) in self.each(set)? {
            let own = Self::fields(&Val::Const(element.clone()));
            self.mixes |= match (&fields, own) {
                (Some(item), Some(own)) => !same_keys(item, &own),
                (item, own) => item.is_some() || own.is_some(),
            };
            let equal = self.equal(item, &Val::Const(element))?;
            parts.push((present, equal));
        }
        Ok(self.quantify(&parts, false))
    }

    /// Whether an integer is between two bounds.
    pub(super) fn within(&mut self, item: &Val, low: i64, high: i64) -> Result<Node> {
        let (from, to, node) = self.int(item)?;
        if to < low || from > high {
            return Ok(self.graph.truth(false));
        }
        let (least, most) = (self.graph.int(low), self.graph.int(high));
        let below = if from < low {
            self.graph.less(node, least)
        } else {
            self.graph.truth(false)
        };
        let above = if to > high {
            self.graph.less(most, node)
        } else {
            self.graph.truth(false)
        };
        let (enough, not_above) = (self.graph.not(below), self.graph.not(above));
        Ok(self.graph.and(enough, not_above))
    }

    /// `a` where `condition` holds and `b` elsewhere.
    pub(super) fn select(&mut self, condition: Node, a: &Val, b: &Val) -> Result<Val> {
        match self.graph.known(condition) {
            Some(0) => return Ok(b.clone()),
            Some(_) => return Ok(a.clone()),
            None => {}
        }
        for side in [a, b] {
            if matches!(side, Val::Const(value) if value.holds_converting()) {
                return Err(Decline("choice of a set that TLC does not list"));
            }
        }
        if let (Val::Const(x), Val::Const(y)) = (a, b)
            && x.key() == y.key()
        {
            let failure = self.failure(&Val::Truth(condition));
            return self.guarded(failure, a.clone());
        }
        match (a.shape(), b.shape()) {
            (Shape::Fail, Shape::Fail) => Ok(Val::Fail),
            (Shape::Fail, _) => {
                let otherwise = self.graph.not(condition);
                self.only_where(otherwise, b)
            }
            (_, Shape::Fail) => self.only_where(condition, a),
            (Shape::Truth, Shape::Truth) => {
                let (a, b) = (self.truth(a)?, self.truth(b)?);
                Ok(Val::Truth(self.graph.select(condition, a, b)))
            }
            (Shape::Int, Shape::Int) => {
                let (a, b) = (self.int(a)?, self.int(b)?);
                let node = self.graph.select(condition, a.2, b.2);
                Ok(Val::Int(a.0.min(b.0), a.1.max(b.1), node))
            }
            (Shape::Set, Shape::Set) => {
                let (universe, a, b) = self.aligned(a, b)?;
                Ok(Val::Set(universe, self.graph.select(condition, a, b)))
            }
            _ => self.select_other(condition, a, b),
        }
    }

    fn select_other(&mut self, condition: Node, a: &Val, b: &Val) -> Result<Val> {
        if let (Some(x), Some(y)) = (Self::fields(a), Self::fields(b))
            && !x.keys.is_empty()
            && same_keys(&x, &y)
        {
            let mut values = Vec::with_capacity(x.keys.len());
            for (key, value) in x.keys.iter().zip(&x.values) {
                let other = y.get(key).ok_or(Decline("function key"))?;
                values.push(self.select(condition, value, other)?);
            }
            let keys = Rc::clone(&x.keys);
            return Ok(Val::Map(Rc::new(Fields { keys, values })));
        }
        if self.prefers_partial(a, b) {
            return self.select_partial(condition, a, b);
        }
        let either = matches!(a, Val::Either(_)) || matches!(b, Val::Either(_));
        if either || a.shape() != b.shape() {
            let few = |this: &mut Self, value| this.count_cases(value) <= MAX_MIXED;
            if either || !few(self, a) || !few(self, b) {
                return self.select_kinds(condition, a, b);
            }
        }
        let ((ua, a), (ub, b)) = (self.atom(a)?, self.atom(b)?);
        let universe = self.merge(&ua, &ub)?;
        let a = self.reindex(a, &ua, &universe);
        let b = self.reindex(b, &ub, &universe);
        Ok(Val::Atom(universe, self.graph.select(condition, a, b)))
    }

    /// `value` where `condition` holds; evaluation fails elsewhere.
    pub(super) fn only_where(&mut self, condition: Node, value: &Val) -> Result<Val> {
        let (yes, no) = (self.graph.truth(true), self.graph.fail());
        let failure = self.graph.select(condition, yes, no);
        if self.graph.is_true(failure) {
            return Ok(value.clone());
        }
        self.guarded(Some(failure), value.clone())
    }

    /// The set holding each value where its condition holds.
    pub(super) fn collect(&mut self, parts: &[(Node, Val)]) -> Result<Val> {
        if let Some(set) = self.constant_set(parts) {
            return Ok(Val::Const(set));
        }
        let mut cases = Vec::with_capacity(parts.len());
        let mut failure = None;
        for (condition, value) in parts {
            if self.graph.is_false(*condition) {
                continue;
            }
            if value.is_fail() {
                let absent = self.graph.not(*condition);
                let node = self.only_where(absent, &Val::Const(Value::bool(true)))?;
                let node = self.failure(&node);
                failure = self.either_failure(failure, node);
                continue;
            }
            let (values, index) = self
                .cases(value, MAX_CASES)
                .ok_or(Decline("set element with too many cases"))?;
            cases.push((*condition, values, index));
        }
        // A value that is there is never the placeholder.
        let blank = super::value::blank_value().key();
        let all = cases.iter().flat_map(|(_, values, _)| values.iter());
        let all = all.filter(|value| value.key() != blank).cloned();
        let universe = self.universe(all.collect())?;
        super::value::full_mask(universe.len())?;
        let none = self.graph.constant(0);
        let mut bits = none;
        for (condition, values, index) in cases {
            let single = self.singles(&universe, &values, index);
            let present = self.graph.select(condition, single, none);
            bits = self.graph.join(bits, present);
        }
        self.guarded(failure, Val::Set(universe, bits))
    }

    /// The set of all subsets of a small set.
    pub(super) fn subsets_of(&mut self, set: &Val) -> Result<Val> {
        const MANY: Decline = Decline("SUBSET of a large set that depends on the state");
        let (universe, node) = self.set(set)?;
        let Some(all) = super::value::subsets(&universe, super::value::MAX_SET) else {
            return Err(MANY);
        };
        let subsets = self.universe_of(all.clone(), Members::Subsets.into())?;
        let positions: Option<Vec<usize>> = all.iter().map(|set| subsets.position(set)).collect();
        let positions = positions.ok_or(MANY)?;
        // `all` lists the subsets by their bits.
        let inside = |of: usize| {
            let mut bits = 0;
            for (part, position) in positions.iter().enumerate() {
                if part & !of == 0 {
                    bits |= 1 << position;
                }
            }
            Some(bits)
        };
        let table = (0..positions.len()).map(inside).collect();
        Ok(Val::Set(subsets, self.graph.table(node, table)))
    }

    /// The constants whose conditions hold, as part of a set that TLC does not
    /// list. TLC still tests an item against all of that set.
    pub(super) fn part_of(&mut self, parts: &[(Node, Val)], origin: Origin) -> Result<Val> {
        let mut elements = Vec::with_capacity(parts.len());
        for (_, value) in parts {
            if let Val::Const(value) = value {
                elements.push(value.clone());
            }
        }
        let universe = self.universe_of(elements, origin)?;
        super::value::full_mask(universe.len())?;
        let none = self.graph.constant(0);
        let mut bits = none;
        for (condition, value) in parts {
            if let Val::Const(value) = value
                && let Some(at) = universe.position(value)
            {
                let single = self.graph.constant(1 << at);
                let present = self.graph.select(*condition, single, none);
                bits = self.graph.join(bits, present);
            }
        }
        Ok(Val::Set(universe, bits))
    }

    /// The union of the sets whose conditions hold.
    pub(super) fn union(&mut self, parts: &[(Node, Val)]) -> Result<Val> {
        let none = Val::Const(Value::empty_set());
        let mut union = none.clone();
        let mut failure = None;
        for (present, set) in parts {
            if self.graph.is_false(*present) {
                continue;
            }
            let part = self.select(*present, set, &none)?;
            if part.is_fail() {
                return Ok(Val::Fail);
            }
            let fails = self.failure(&part);
            failure = self.either_failure(failure, fails);
            let (universe, a, b) = self.aligned(&union, &part)?;
            union = Val::Set(universe, self.graph.join(a, b));
        }
        self.guarded(failure, union)
    }

    pub(super) fn singles(&mut self, universe: &Universe, values: &[Value], index: Node) -> Node {
        let entries = values
            .iter()
            .map(|value| universe.position(value).map(|at| 1 << at))
            .collect();
        self.graph.table(index, entries)
    }

    fn constant_set(&self, parts: &[(Node, Val)]) -> Option<Value> {
        let mut elements = Vec::with_capacity(parts.len());
        for (condition, value) in parts {
            match (self.graph.known(*condition)?, value) {
                (0, _) => {}
                (_, Val::Const(value)) => elements.push(value.clone()),
                _ => return None,
            }
        }
        let set = Value::set(elements);
        // Elements of different types are an error in TLC.
        self.elements(&set).is_ok().then_some(set)
    }

    /// The elements of a set, each with the condition for its presence.
    pub(super) fn each(&mut self, set: &Val) -> Result<Vec<(Node, Value)>> {
        if let Val::Const(set) = set {
            if set.kind() != Kind::Set {
                return Err(Decline("quantifier over a value that is not a set"));
            }
            let yes = self.graph.truth(true);
            let elements = self.elements(set)?;
            return Ok(elements.into_iter().map(|value| (yes, value)).collect());
        }
        let (universe, bits) = self.set(set)?;
        Ok(universe
            .values
            .iter()
            .enumerate()
            .map(|(at, value)| (self.graph.bit(bits, at), value.clone()))
            .collect())
    }

    /// Fold conditions over elements that TLC can visit in another order. The
    /// result fails where any element that is present fails.
    pub(super) fn quantify(&mut self, parts: &[(Node, Node)], every: bool) -> Node {
        let mut result = self.graph.truth(every);
        let mut failure = None;
        for &(present, holds) in parts {
            let both = self.graph.and(present, holds);
            let fails = self.failure(&Val::Truth(both));
            failure = self.either_failure(failure, fails);
            result = if every {
                let absent = self.graph.not(present);
                let either = self.graph.or(absent, holds);
                self.graph.and(result, either)
            } else {
                self.graph.or(result, both)
            };
        }
        self.guarded_node(failure, result)
    }
}

/// Whether an item can be tested against a set without converting it to another
/// kind of value or meeting a part of another type.
pub(super) fn alike(items: &[Value], elements: &[Value]) -> bool {
    let typed = |values: &'_ [Value]| {
        let typed = |value: &&Value| value.model_type() != Some(ModelType::Untyped);
        values.iter().filter(typed).cloned().collect::<Vec<_>>()
    };
    let is_untyped = |value: &Value| value.model_type() == Some(ModelType::Untyped);
    let holds_untyped = items.iter().any(is_untyped);
    let is_empty = elements.is_empty();
    let (items, elements) = (typed(items), typed(elements));
    let Some(kind) = elements.first().map(Value::kind) else {
        return items.is_empty() && !(holds_untyped && is_empty);
    };
    // A model value is no set, which an item of `SUBSET S` must be.
    if holds_untyped && kind == Kind::Set {
        return false;
    }
    if items.is_empty() {
        return true;
    }
    let mut all = items;
    all.extend(elements);
    all.iter().all(|value| value.kind() == kind)
        && diodor_values::Shape::accepts_all(&all)
        && (kind != Kind::Record || fields_alike(&all))
}

/// Whether fields of one name hold values of one type in all the records.
fn fields_alike(records: &[Value]) -> bool {
    let mut fields: HashMap<String, diodor_values::Shape> = HashMap::new();
    records.iter().all(|record| {
        record.entries().is_ok_and(|mut entries| {
            entries.all(|(name, value)| {
                let name = name.as_str().unwrap_or_default().to_owned();
                fields.entry(name).or_default().accept(value)
            })
        })
    })
}

pub(super) fn same_keys(a: &Fields, b: &Fields) -> bool {
    a.keys.len() == b.keys.len() && a.keys.iter().all(|key| b.get(key).is_some())
}
