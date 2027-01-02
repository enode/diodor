//! Membership in sets that are not built, and standard operators.
//!
//! `[S -> T]`, `SUBSET S`, `[a : S]` and `Nat` are never enumerated. TLC still
//! evaluates the sets they are made of, so the test fails where those do.

use std::rc::Rc;

use diodor_syntax::{Bound, Expr, ExprKind, OperatorKind};
use diodor_values::{Kind, Value};

use super::compile::{Compiler, Place};
use super::graph::{Arith, Node, Op, to_int};
use super::partial::Partial;
use super::scope::{Binding, Callee, bind_element, find, ungroup};
use super::value::{Builder, Fields, Shape, Val};
use super::{Decline, Result};

/// Largest interval with bounds that depend on the state.
const MAX_INTERVAL: i64 = 64;
/// TLC's integers have 32 bits.
pub(super) const INT: (i64, i64) = (-2_147_483_648, 2_147_483_647);

/// A set expression decided by its parts.
enum Special<'m, 'p> {
    Functions(&'m Expr<'p>, &'m Expr<'p>),
    Records(&'m [diodor_syntax::RecordField<'p>]),
    Tuples(&'m [Expr<'p>]),
    Subsets(&'m Expr<'p>),
    Combined(OperatorKind, &'m Expr<'p>, &'m Expr<'p>),
    Filter(&'m Bound<'p>, &'m Expr<'p>),
    Interval(&'m Expr<'p>, &'m Expr<'p>),
    Integers,
    Naturals,
    Strings,
    Sequences(&'m Expr<'p>),
}

impl<'m, 'p> Compiler<'m, 'p, '_> {
    /// Classify a set, looking through names. `None` is a set to build.
    fn special(
        &mut self,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Option<(Special<'m, 'p>, Place<'m, 'p>)>> {
        self.enter()?;
        let special = self.special_here(set, at);
        self.leave();
        special
    }

    fn special_here(
        &mut self,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Option<(Special<'m, 'p>, Place<'m, 'p>)>> {
        let special = match &set.kind {
            ExprKind::Group(inner) => return self.special(inner, at),
            ExprKind::FunctionSet { domain, range } => Special::Functions(domain, range),
            ExprKind::RecordSet(fields) => Special::Records(fields),
            ExprKind::CartesianProduct { factors, .. } => Special::Tuples(factors),
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::PowerSet => {
                Special::Subsets(operand)
            }
            // TLC tests an item against the sets of a union in turn.
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::BigUnion => {
                return match &ungroup(operand).kind {
                    ExprKind::Set(items) if let [only] = items.as_slice() => {
                        if self.listed(only, at)? {
                            return Ok(None);
                        }
                        self.special(only, at)
                    }
                    _ => Ok(None),
                };
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if matches!(
                operator.kind,
                OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference
            ) =>
            {
                // TLC builds the set, and compares its elements, if it can.
                if self.listed(left, at)? && self.listed(right, at)? {
                    return Ok(None);
                }
                Special::Combined(operator.kind, left, right)
            }
            ExprKind::SetFilter { bound, predicate } => {
                // TLC tests the elements of other sets, such as an interval,
                // all at once, so any of them can fail.
                match self.special(&bound.domain, at)? {
                    None | Some((Special::Interval(..) | Special::Combined(..), _)) => {
                        return Ok(None);
                    }
                    Some(_) => Special::Filter(bound, predicate),
                }
            }
            ExprKind::GlobalRead { name, .. } => return self.special_call(name, &[], at),
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => {
                return self.special_call(name.text, arguments, at);
            }
            ExprKind::Identifier(name) => {
                let Some(frame) = find(&at.scope, name) else {
                    return Ok(None);
                };
                return match &frame.binding {
                    Binding::Lazy(lazy) => self.special(lazy.expr, &at.within(lazy.scope.clone())),
                    _ => Ok(None),
                };
            }
            _ => return Ok(None),
        };
        Ok(Some((special, at.clone())))
    }

    /// Whether TLC builds the set rather than keeping its description.
    fn listed(&mut self, set: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<bool> {
        Ok(match self.special(set, at)? {
            None | Some((Special::Interval(..), _)) => true,
            Some((Special::Combined(OperatorKind::Union, ..), _)) => false,
            Some((Special::Combined(..), _)) => !self.endless(set, at)?,
            Some(_) => false,
        })
    }

    /// Whether the set has infinitely many elements.
    fn endless(&mut self, set: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<bool> {
        let Some((special, place)) = self.special(set, at)? else {
            return Ok(false);
        };
        Ok(match special {
            Special::Integers | Special::Naturals | Special::Strings | Special::Sequences(_) => {
                true
            }
            Special::Filter(bound, _) => self.endless(&bound.domain, &place)?,
            Special::Combined(operator, a, b) => {
                let (a, b) = (self.endless(a, &place)?, self.endless(b, &place)?);
                match operator {
                    OperatorKind::Union => a || b,
                    OperatorKind::Intersect => a && b,
                    _ => a,
                }
            }
            _ => false,
        })
    }

    /// The first element of a set written as an interval.
    pub(super) fn interval_start(
        &mut self,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Option<Val>> {
        Ok(match self.special(set, at)? {
            Some((Special::Interval(low, _), place)) => Some(self.expression(low, &place)?),
            _ => None,
        })
    }

    fn special_call(
        &mut self,
        name: &str,
        arguments: &'m [Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Option<(Special<'m, 'p>, Place<'m, 'p>)>> {
        let special = match self.standard_name(name) {
            Some("Nat") => Special::Naturals,
            Some("Int") => Special::Integers,
            Some("STRING") => Special::Strings,
            Some("Seq") => match arguments {
                [elements] => Special::Sequences(elements),
                _ => return Ok(None),
            },
            Some("..") => match arguments {
                [low, high] => Special::Interval(low, high),
                _ => return Ok(None),
            },
            Some(_) => return Ok(None),
            None => {
                let configured = self.model.executable().reference(name);
                if configured.is_some_and(|id| self.model.literal(id).is_some()) {
                    return Ok(None);
                }
                let Callee::Body {
                    parameters,
                    body,
                    scope,
                } = self.callee(name, &at.scope)?
                else {
                    return Ok(None);
                };
                let scope = self.pass(&parameters, arguments, &scope, &at.scope)?;
                return self.special(body, &at.within(scope));
            }
        };
        Ok(Some((special, at.clone())))
    }

    /// Fails where evaluating a part of the set fails, as TLC evaluates every
    /// part even if the first one decides the membership.
    fn settled(&mut self, set: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Option<Node>> {
        let Some((special, place)) = self.special(set, at)? else {
            let value = self.expression(set, at)?;
            if !matches!(value.shape(), Shape::Set | Shape::Fail) {
                return Err(Decline("membership in a value that is not a set"));
            }
            return Ok(self.build.failure(&value));
        };
        let parts = match special {
            Special::Functions(a, b) | Special::Combined(_, a, b) => vec![a, b],
            Special::Interval(low, high) => {
                let (low, high) = (
                    self.expression(low, &place)?,
                    self.expression(high, &place)?,
                );
                for bound in [&low, &high] {
                    if !matches!(bound.shape(), Shape::Int | Shape::Fail) {
                        return Err(Decline("interval between values that are not integers"));
                    }
                }
                let (low, high) = (self.build.failure(&low), self.build.failure(&high));
                return Ok(self.build.either_failure(low, high));
            }
            Special::Records(fields) => fields.iter().map(|field| &field.value).collect(),
            Special::Tuples(factors) => factors.iter().collect(),
            Special::Subsets(set) | Special::Sequences(set) => vec![set],
            Special::Filter(bound, _) => vec![&bound.domain],
            Special::Integers | Special::Naturals | Special::Strings => Vec::new(),
        };
        let mut failure = None;
        for part in parts {
            let next = self.settled(part, &place)?;
            failure = self.build.either_failure(failure, next);
        }
        // TLC builds these by testing each element of the side it can list.
        let tested = match special {
            Special::Combined(OperatorKind::Intersect, a, b) => vec![(a, b), (b, a)],
            Special::Combined(OperatorKind::SetDifference, a, b) => vec![(a, b)],
            _ => Vec::new(),
        };
        for (listed, other) in tested {
            if !self.endless(listed, &place)? {
                let elements = self.expression(listed, &place)?;
                let inside = self.subset_settled(&elements, other, &place)?;
                let next = self.build.failure(&Val::Truth(inside));
                failure = self.build.either_failure(failure, next);
            }
        }
        Ok(failure)
    }

    /// Whether `item` is in the set `set` evaluates to.
    pub(super) fn member_of(
        &mut self,
        item: &Val,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        if item.is_fail() {
            return Ok(self.build.graph.fail());
        }
        let settled = self.settled(set, at)?;
        let node = self.member_settled(item, set, at)?;
        let failure = self.build.failure(item);
        let failure = self.build.either_failure(settled, failure);
        Ok(self.build.guarded_node(failure, node))
    }

    /// The test of each kind that the item can be, if there are several.
    fn member_pieces(
        &mut self,
        item: &Val,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Option<Node>> {
        if !matches!(item, Val::Either(_) | Val::Atom(..)) {
            return Ok(None);
        }
        let pieces = self.build.pieces(item)?;
        if pieces.len() < 2 {
            return Ok(None);
        }
        // TLC only tests what it has to.
        let mut parts = Vec::with_capacity(pieces.len());
        for (here, piece) in pieces {
            parts.push((here, self.member_settled(&piece, set, at)?));
        }
        Ok(Some(self.build.quantify(&parts, false)))
    }

    fn member_strings(&mut self, item: &Val) -> Result<Node> {
        let cases = self.build.cases(item, super::value::MAX_CASES);
        if cases.is_none_or(|(all, _)| all.iter().any(|one| one.kind() != Kind::String)) {
            return Err(Decline("STRING membership of another value"));
        }
        Ok(self.build.graph.truth(true))
    }

    fn member_combined(
        &mut self,
        item: &Val,
        operator: OperatorKind,
        (left, right): (&'m Expr<'p>, &'m Expr<'p>),
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let a = self.member_settled(item, left, at)?;
        let b = self.member_settled(item, right, at)?;
        let yes = self.build.graph.truth(true);
        Ok(match operator {
            OperatorKind::Union => self.build.quantify(&[(yes, a), (yes, b)], false),
            OperatorKind::Intersect => self.build.quantify(&[(yes, a), (yes, b)], true),
            _ => {
                let outside = self.build.graph.not(b);
                self.build.quantify(&[(yes, a), (yes, outside)], true)
            }
        })
    }

    fn member_settled(
        &mut self,
        item: &Val,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let Some((special, place)) = self.special(set, at)? else {
            let set = self.expression(set, at)?;
            return self.build.member(item, &set);
        };
        if let Some(node) = self.member_pieces(item, set, at)? {
            return Ok(node);
        }
        let is_other = matches!(
            special,
            Special::Integers
                | Special::Naturals
                | Special::Functions(..)
                | Special::Records(_)
                | Special::Tuples(_)
                | Special::Subsets(_)
                | Special::Sequences(_)
        );
        if is_other && item.shape() == Shape::Atom && !Builder::is_function(item) {
            // A model value is in none of these, and TLC converts nothing else.
            let integer = Val::Const(Value::int(0));
            return Ok(self.build.unlike(item, &integer));
        }
        match special {
            Special::Functions(domain, range) => self.member_functions(item, domain, range, &place),
            Special::Records(fields) => self.member_records(item, fields, &place),
            Special::Tuples(factors) => self.member_tuples(item, factors, &place),
            Special::Subsets(set) => self.subset_settled(item, set, &place),
            Special::Combined(operator, left, right) => {
                self.member_combined(item, operator, (left, right), &place)
            }
            Special::Filter(bound, predicate) => {
                let inside = self.member_settled(item, &bound.domain, &place)?;
                let fields = Builder::fields(item);
                let scope = bind_element(&place.scope, &bound.binder, 0, item, fields.as_deref())?;
                let holds = self.condition(predicate, &place.within(scope))?;
                Ok(self.build.graph.and(inside, holds))
            }
            Special::Interval(low, high) => {
                let low = self.expression(low, &place)?;
                let high = self.expression(high, &place)?;
                self.member_interval(item, &low, &high)
            }
            Special::Sequences(elements) => {
                let partial = self.build.partial(item)?;
                if !partial.is_sequence {
                    return Err(Decline("sequence set membership of another value"));
                }
                self.every_value(&partial, elements, &place)
            }
            Special::Integers => {
                self.build.int(item)?;
                Ok(self.build.graph.truth(true))
            }
            Special::Naturals => self.build.within(item, 0, INT.1),
            Special::Strings => self.member_strings(item),
        }
    }

    fn member_functions(
        &mut self,
        item: &Val,
        domain: &'m Expr<'p>,
        range: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let domain = self.expression(domain, at)?;
        let (Val::Const(domain), Some(fields)) = (&domain, Builder::fields(item)) else {
            if domain.is_fail() {
                return Ok(self.build.graph.fail());
            }
            let partial = self.build.partial(item)?;
            let own = Val::Set(Rc::clone(&partial.keys), partial.present);
            let same = self.build.equal(&own, &domain)?;
            let every = self.every_value(&partial, range, at)?;
            return Ok(self.build.graph.and(same, every));
        };
        let keys = Value::set(fields.keys.iter().cloned());
        self.build.meet([domain, &keys])?;
        match self.build.native.eq(domain, &keys) {
            Ok(true) => {}
            Ok(false) => return Ok(self.build.graph.truth(false)),
            Err(_) => return Err(Decline("function set over other keys")),
        }
        let yes = self.build.graph.truth(true);
        let mut parts = Vec::with_capacity(fields.values.len());
        for value in &fields.values {
            parts.push((yes, self.member_settled(value, range, at)?));
        }
        Ok(self.build.quantify(&parts, true))
    }

    /// Whether every value that a function has is in a set.
    fn every_value(
        &mut self,
        partial: &Partial,
        set: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let mut parts = Vec::with_capacity(partial.values.len());
        for (position, value) in partial.values.iter().enumerate() {
            let present = self.build.present(partial, position);
            if !self.build.graph.is_false(present) {
                parts.push((present, self.member_settled(value, set, at)?));
            }
        }
        Ok(self.build.quantify(&parts, true))
    }

    fn member_records(
        &mut self,
        item: &Val,
        expected: &'m [diodor_syntax::RecordField<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        if let Val::Part(partial) = item {
            return self.member_partial_records(partial, expected, at);
        }
        let fields = Builder::fields(item)
            .filter(|fields| fields.keys.iter().all(|key| key.as_str().is_some()))
            .ok_or(Decline("record set membership of another value"))?;
        let (yes, no) = (self.build.graph.truth(true), self.build.graph.truth(false));
        if fields.keys.len() != expected.len() {
            return Ok(no);
        }
        // TLC can test a field that both have before it finds one that is not
        // expected.
        let mut parts = Vec::with_capacity(expected.len());
        for field in expected {
            let holds = match fields.get(&Value::string(field.name.text)) {
                Some(value) => self.member_settled(value, &field.value, at)?,
                None => no,
            };
            parts.push((yes, holds));
        }
        Ok(self.build.quantify(&parts, true))
    }

    /// The same for a record that does not always have the same fields.
    fn member_partial_records(
        &mut self,
        item: &Partial,
        expected: &'m [diodor_syntax::RecordField<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        if item.keys.values.iter().any(|key| key.as_str().is_none()) {
            return Err(Decline("record set membership of another value"));
        }
        let (mut wanted, mut has_all) = (0, true);
        let mut parts = Vec::with_capacity(expected.len());
        for field in expected {
            let key = item.keys.position(&Value::string(field.name.text));
            // Not in any of them, but the others can still fail.
            let Some(position) = key else {
                has_all = false;
                continue;
            };
            wanted |= 1 << position;
            let present = self.build.present(item, position);
            let holds = self.member_settled(&item.values[position], &field.value, at)?;
            parts.push((present, holds));
        }
        let wanted = self.build.graph.constant(wanted);
        let same = if has_all {
            self.build.graph.eq(item.present, wanted)
        } else {
            self.build.graph.truth(false)
        };
        let every = self.build.quantify(&parts, true);
        // TLC can test a field that both have before it finds one that is not
        // expected.
        let failure = self.build.failure(&Val::Truth(every));
        let both = self.build.graph.and(same, every);
        Ok(self.build.guarded_node(failure, both))
    }

    fn member_tuples(
        &mut self,
        item: &Val,
        factors: &'m [Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let numbered = |fields: &Rc<Fields>| {
            let mut keys = (1..).zip(fields.keys.iter());
            keys.all(|(position, key)| key.as_int() == Some(position))
        };
        let fields = Builder::fields(item)
            .filter(numbered)
            .ok_or(Decline("tuple set membership of another value"))?;
        if fields.keys.len() != factors.len() {
            return Ok(self.build.graph.truth(false));
        }
        let yes = self.build.graph.truth(true);
        let mut parts = Vec::with_capacity(factors.len());
        for (value, factor) in fields.values.iter().zip(factors) {
            parts.push((yes, self.member_settled(value, factor, at)?));
        }
        Ok(self.build.quantify(&parts, true))
    }

    fn member_interval(&mut self, item: &Val, low: &Val, high: &Val) -> Result<Node> {
        let (_, _, item) = self.build.int(item)?;
        let (low, high) = (self.build.int(low)?.2, self.build.int(high)?.2);
        let graph = &mut self.build.graph;
        let (below, above) = (graph.less(item, low), graph.less(high, item));
        let (not_below, not_above) = (graph.not(below), graph.not(above));
        Ok(graph.and(not_below, not_above))
    }

    /// Whether every element of `set` is in the set `of` evaluates to.
    pub(super) fn subset_of(
        &mut self,
        set: &Val,
        of: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        if set.is_fail() {
            return Ok(self.build.graph.fail());
        }
        let settled = self.settled(of, at)?;
        let node = self.subset_settled(set, of, at)?;
        let failure = self.build.failure(set);
        let failure = self.build.either_failure(settled, failure);
        Ok(self.build.guarded_node(failure, node))
    }

    /// Whether a set that TLC does not list has every element of `set`.
    fn subset_of_converting(&mut self, set: &Val, of: &Value) -> Result<Node> {
        let (universe, bits) = self.build.set(set)?;
        self.build.meet(universe.values.iter().chain([of]))?;
        let mut outside = 0;
        super::value::full_mask(universe.len())?;
        for (position, element) in universe.values.iter().enumerate() {
            match self.build.native.contains(of, element) {
                Ok(true) => {}
                Ok(false) => outside |= 1 << position,
                Err(_) => return Err(Decline("test of an element of another type")),
            }
        }
        let outside = self.build.graph.constant(outside);
        let empty = self.build.graph.constant(0);
        let common = self.build.graph.meet(bits, outside);
        Ok(self.build.graph.eq(common, empty))
    }

    fn subset_settled(&mut self, set: &Val, of: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Node> {
        if self.special(of, at)?.is_none() {
            let of = self.expression(of, at)?;
            if of.is_fail() {
                return Ok(self.build.graph.fail());
            }
            let failure = self.build.failure(&of);
            if let Val::Const(whole) = &of
                && whole.origin().converts()
            {
                return self.subset_of_converting(set, whole);
            }
            self.build.note_tests(set, &of)?;
            let (_, own, allowed) = self.build.aligned(set, &of)?;
            let empty = self.build.graph.constant(0);
            let extra = self.build.graph.without(own, allowed);
            let node = self.build.graph.eq(extra, empty);
            return Ok(self.build.guarded_node(failure, node));
        }
        let mut outside = 0;
        let mut parts = Vec::new();
        let (universe, bits) = self.build.set(set)?;
        super::value::full_mask(universe.len())?;
        for (position, element) in universe.values.iter().enumerate() {
            let inside = self.member_settled(&Val::Const(element.clone()), of, at)?;
            match self.build.graph.known(inside) {
                Some(0) => outside |= 1 << position,
                Some(_) => {}
                None => {
                    let present = self.build.graph.bit(bits, position);
                    parts.push((present, inside));
                }
            }
        }
        let outside = self.build.graph.constant(outside);
        let empty = self.build.graph.constant(0);
        let common = self.build.graph.meet(bits, outside);
        let inside = self.build.graph.eq(common, empty);
        let rest = self.build.quantify(&parts, true);
        // Elements that are certain can hide a failure of one that is not.
        let failure = self.build.failure(&Val::Truth(rest));
        let node = self.build.graph.and(inside, rest);
        Ok(self.build.guarded_node(failure, node))
    }

    /// Apply an operator of a standard module.
    pub(super) fn standard(&mut self, name: &str, arguments: &[Val]) -> Result<Val> {
        if arguments.iter().any(Val::is_fail) {
            return Ok(Val::Fail);
        }
        let mut failure = None;
        for argument in arguments {
            let next = self.build.failure(argument);
            failure = self.build.either_failure(failure, next);
        }
        let result = match (name, arguments) {
            ("Cardinality", [set]) => {
                let (universe, node) = self.build.set(set)?;
                let most = i64::try_from(universe.len()).unwrap_or(INT.1);
                Val::Int(0, most, self.build.graph.count(node))
            }
            ("IsFiniteSet", [set]) => {
                self.build.set(set)?;
                Val::Const(Value::bool(true))
            }
            ("Len", [value]) => self.build.length(value)?,
            ("Append", [sequence, value]) => self.build.append(sequence, value)?,
            (":>", [key, value]) => self.build.single(key, value)?,
            ("@@", [a, b]) => self.build.combine_functions(a, b)?,
            ("Head", [sequence]) => self.build.head(sequence)?,
            ("Tail", [sequence]) => self.build.tail(sequence)?,
            (r"\o", [a, b]) => self.build.concatenate(a, b)?,
            ("SubSeq", [sequence, from, to]) => self.build.sub_sequence(sequence, from, to)?,
            ("-.", [value]) => {
                let zero = Val::Const(Value::int(0));
                self.arithmetic("-", &zero, value)?
            }
            ("..", [low, high]) => self.interval(low, high)?,
            (_, [a, b]) => self.arithmetic(name, a, b)?,
            _ => return Err(Decline("unsupported standard operator")),
        };
        self.build.guarded(failure, result)
    }

    fn interval(&mut self, low: &Val, high: &Val) -> Result<Val> {
        let ((from, _, low), (_, to, high)) = (self.build.int(low)?, self.build.int(high)?);
        // TLC's enumeration of an interval up to its largest integer wraps.
        if to - from >= MAX_INTERVAL || to >= INT.1 {
            return Err(Decline("large interval with changing bounds"));
        }
        let mut parts = Vec::new();
        for value in from..=to {
            let graph = &mut self.build.graph;
            let node = graph.int(value);
            let (below, above) = (graph.less(node, low), graph.less(high, node));
            let (not_below, not_above) = (graph.not(below), graph.not(above));
            let present = graph.and(not_below, not_above);
            let value = i32::try_from(value).map_err(|_| Decline("large integer"))?;
            parts.push((present, Val::Const(Value::int(value))));
        }
        self.build.collect(&parts)
    }

    fn arithmetic(&mut self, name: &str, a: &Val, b: &Val) -> Result<Val> {
        let ((al, ah, x), (bl, bh, y)) = (self.build.int(a)?, self.build.int(b)?);
        if matches!(name, "%" | r"\div") && bl < 1 && bh > 0 {
            // TLC stops at most of the divisors that are not positive.
            let one = self.build.graph.int(1);
            let small = self.build.graph.less(y, one);
            let positive = self.build.graph.not(small);
            let result = self.arithmetic(name, a, &Val::Int(1, bh, y))?;
            return self.build.only_where(positive, &result);
        }
        let corners = |of: fn(i64, i64) -> i64| {
            let all = [of(al, bl), of(al, bh), of(ah, bl), of(ah, bh)];
            let low = all.into_iter().min().unwrap_or(INT.0);
            (low, all.into_iter().max().unwrap_or(INT.1))
        };
        let (op, (low, high)) = match name {
            "<" => return Ok(Val::Truth(self.less((ah, x), (bl, y), (al, bh)))),
            ">" => return Ok(Val::Truth(self.less((bh, y), (al, x), (bl, ah)))),
            r"\leq" => {
                let above = self.less((bh, y), (al, x), (bl, ah));
                return Ok(Val::Truth(self.build.graph.not(above)));
            }
            r"\geq" => {
                let below = self.less((ah, x), (bl, y), (al, bh));
                return Ok(Val::Truth(self.build.graph.not(below)));
            }
            "+" => (Arith::Add, corners(|a, b| a + b)),
            "-" => (Arith::Sub, corners(|a, b| a - b)),
            "*" => (Arith::Mul, corners(|a, b| a * b)),
            "%" if bl > 0 && al >= 0 => (Arith::Mod, (0, ah.min(bh - 1))),
            "%" if bl > 0 => (Arith::Mod, (0, bh - 1)),
            r"\div" if bl > 0 => (Arith::Div, corners(i64::div_euclid)),
            "%" | r"\div" => return Err(Decline("division by a value that can be zero")),
            _ => return Err(Decline("unsupported standard operator")),
        };
        let overflows = low < INT.0 || high > INT.1;
        let graph = &mut self.build.graph;
        // Without a possible overflow, a constant can be added directly.
        let node = match (op, graph.known(x), graph.known(y)) {
            (Arith::Add, _, Some(by)) if !overflows => graph.offset(x, to_int(by)),
            (Arith::Add, Some(by), _) if !overflows => graph.offset(y, to_int(by)),
            (Arith::Sub, _, Some(by)) if !overflows => graph.offset(x, -to_int(by)),
            _ => graph.add(Op::Arith(op, x, y, overflows)),
        };
        Ok(Val::Int(low.max(INT.0), high.min(INT.1), node))
    }

    /// `x < y`, given the largest `x`, the smallest `y`, and the reverse.
    fn less(&mut self, x: (i64, Node), y: (i64, Node), (low, high): (i64, i64)) -> Node {
        if x.0 < y.0 {
            self.build.graph.truth(true)
        } else if low >= high {
            self.build.graph.truth(false)
        } else {
            self.build.graph.less(x.1, y.1)
        }
    }
}
