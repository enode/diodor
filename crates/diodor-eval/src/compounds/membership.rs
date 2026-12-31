//! Membership in sets of functions, records, tuples and sequences.
//!
//! TLC converts the item to what the set holds and stops if it cannot, unless
//! the item is a model value, which is in no such set.

use std::cmp::Ordering;

use diodor_syntax::{Expr, ExprKind, OperatorKind, Span};
use diodor_values::{Comparison, Enumeration, Kind, Members, Origin, Shape, Value, ValueError};

use crate::builtins::tuple_items;
use crate::environment::Datum;
use crate::error::{At as _, Result};
use crate::sets::AHEAD_WORK;
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run, SymbolicSet, View};

use super::{Deferred, SetCursor};

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn tuple_set_contains(
        &mut self,
        factors: &[Datum<'ast, 'src>],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !Members::Tuples.admit(item).at(span)? {
            return Ok(false);
        }
        let items = tuple_items(item, span)?;
        if items.len() != factors.len() {
            return Ok(false);
        }
        for (factor, element) in factors.iter().zip(items.iter()) {
            if !self.member_at(factor, element, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn sequence_set_contains(
        &mut self,
        domain: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !Members::Sequences.admit(item).at(span)? {
            return Ok(false);
        }
        for element in tuple_items(item, span)?.iter() {
            if !self.member_at(domain, element, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn record_set_contains(
        &mut self,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !Members::Records.admit(item).at(span)? {
            return Ok(false);
        }
        // Any order finds that all fields fit. If one does not, TLC's order
        // decides whether it meets an error first, and what it prints.
        let printed = self.evaluator.effects.len();
        let mut fits = item.entries().at(span)?.len() == fields.len();
        for (name, domain) in fields {
            if !fits {
                break;
            }
            fits = match self.evaluator.native.field(item, name) {
                Ok(value) => matches!(self.member_at(domain, value, span, depth), Ok(true)),
                Err(_) => false,
            };
        }
        if fits {
            return Ok(true);
        }
        self.evaluator.effects.truncate(printed);
        self.ordered_record_contains(fields, item, span, &mut |run, domain, value| {
            run.member_at(domain, value, span, depth)
        })
    }

    /// Compare fields in the order of their names, as TLC does.
    pub(crate) fn ordered_record_contains(
        &mut self,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        item: &Value,
        span: Span,
        test: &mut dyn FnMut(&mut Self, &Datum<'ast, 'src>, &Value) -> Result<bool>,
    ) -> Result<bool> {
        if item.entries().at(span)?.len() != fields.len() {
            return Ok(false);
        }
        let native = self.evaluator.native;
        let expected = Value::set(fields.iter().map(|(name, _)| Value::string(*name)));
        let actual = native.domain(item).at(span)?;
        let expected = native
            .enumerate(&expected, Enumeration::Normalized)
            .at(span)?;
        let actual = native
            .enumerate(&actual, Enumeration::Normalized)
            .at(span)?;
        for (name, actual) in expected.zip(actual) {
            self.spend(1, span)?;
            if name.as_str() != actual.as_str() {
                return Ok(false);
            }
            let Some((_, domain)) = fields
                .iter()
                .find(|(field, _)| Some(*field) == name.as_str())
            else {
                return Ok(false);
            };
            let value = native.apply(item, &name).at(span)?;
            if !test(self, domain, value)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn function_set_contains(
        &mut self,
        domain: &Datum<'ast, 'src>,
        range: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !Members::Functions.admit(item).at(span)? {
            return Ok(false);
        }
        let native = self.evaluator.native;
        let actual = native.domain(item).at(span)?;
        if !self.domain_matches(domain, &actual, span, depth)? {
            return Ok(false);
        }
        let printed = self.evaluator.effects.len();
        let mut fits = Ok(true);
        for (_, value) in item.entries().at(span)? {
            self.spend(1, span)?;
            fits = self.member_at(range, value, span, depth);
            if !matches!(fits, Ok(true)) {
                break;
            }
        }
        if matches!(fits, Ok(true)) || item.kind() != Kind::Function {
            return fits;
        }
        // The entries can be stored in another order than TLC's, which decides
        // whether an error comes first, and what TLC prints.
        self.evaluator.effects.truncate(printed);
        for key in native
            .enumerate(&actual, Enumeration::Normalized)
            .at(span)?
        {
            self.spend(1, span)?;
            let value = native.apply(item, &key).at(span)?;
            if !self.member_at(range, value, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl<'ast, 'src> Deferred<'ast, 'src> {
    /// The sets that a product, a set of records or a set of functions is made of.
    pub(crate) fn parts(&self) -> Vec<&Datum<'ast, 'src>> {
        match self {
            Self::Product(sets) => sets.iter().collect(),
            Self::RecordSet(fields) => fields.iter().map(|(_, set)| set).collect(),
            Self::FunctionSet { domain, range } => vec![domain, range],
            _ => Vec::new(),
        }
    }

    /// How TLC holds the set, seen through filters and unions.
    pub(crate) fn origin(&self) -> Origin {
        match self {
            Self::FunctionSet { .. } => Members::Functions.into(),
            Self::RecordSet(_) => Members::Records.into(),
            Self::Product(_) => Members::Tuples.into(),
            Self::SequenceSet(_) => Members::Sequences.into(),
            Self::PowerSet(_) => Members::Subsets.into(),
            // TLC lists a map, and a filter over a listed set.
            Self::Map { .. } => Origin::LISTED,
            Self::Filter { domain, .. } => domain.origin().filtered(),
            Self::Union(items) | Self::BigUnion(items) => items
                .iter()
                .fold(Origin::LAZY, |all, item| all.with(item.origin())),
            // An item outside the first set is not tested against the second.
            Self::Intersection(left, _) | Self::Difference(left, _) => match left {
                Datum::Finite(value) => value.part_origin(),
                _ => left.origin().part(),
            },
            _ => Origin::LAZY,
        }
    }
}

impl Datum<'_, '_> {
    /// How TLC holds the set.
    pub(crate) fn origin(&self) -> Origin {
        match self {
            Self::Finite(value) => value.origin(),
            Self::Deferred(set) => set.origin(),
            Self::Symbolic { .. } => Origin::LAZY,
        }
    }

    pub(crate) fn is_listed(&self) -> bool {
        self.origin().is_listed()
    }

    /// Whether TLC holds the elements in a list, which an interval is not.
    fn is_enumeration(&self) -> bool {
        self.is_listed()
            && !matches!(self, Self::Finite(value) if value.interval_bounds().is_some())
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    /// The value of a definition or of another whole expression.
    pub(crate) fn definition_value(
        &mut self,
        expression: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if matches!(expression.kind, ExprKind::SetMap { .. }) {
            return self.finite(expression, view);
        }
        let value = self.eval(expression, view)?;
        let origin = value.origin();
        let value = self.force(value, expression.span, 0)?;
        // A definition is still a filter if TLC does not list what it filters.
        Ok(if origin.stored() == origin || origin.is_reduced() {
            value
        } else {
            value.with_origin(origin)
        })
    }

    /// The value of a variable. TLC sorts it to compare the state with others,
    /// so a union whose elements cannot be compared stops here.
    pub(crate) fn variable_value(
        &mut self,
        expression: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if let ExprKind::SetMap { .. } = &expression.kind {
            return self.finite(expression, view);
        }
        let span = expression.span;
        let value = self.eval(expression, view)?;
        self.stored_value(value, span, view.depth)
    }

    /// The value that a state holds.
    pub(crate) fn stored_value(
        &mut self,
        value: Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let value = match value {
            Datum::Finite(value) => return Ok(value.stored()),
            value => value,
        };
        let is_union = matches!(&value, Datum::Deferred(set)
            if matches!(set.as_ref(), Deferred::Union(_) | Deferred::BigUnion(_)));
        let value = self.force(value, span, depth)?;
        if is_union {
            let native = self.evaluator.native;
            native.enumerate(&value, Enumeration::Normalized).at(span)?;
        }
        Ok(value)
    }

    /// Compare the elements of a union as TLC does when it lists the result. It
    /// compares each element with all those before it that are not equal, so
    /// any two that it cannot compare stop it.
    pub(crate) fn check_comparable(&mut self, elements: &[Value], span: Span) -> Result<()> {
        if Shape::accepts_all(elements) {
            return Ok(());
        }
        // Only elements of different groups can be impossible to compare.
        let mut groups: Vec<(Shape, Vec<&Value>)> = Vec::new();
        for element in elements {
            self.spend(1 + groups.len(), span)?;
            let group = groups
                .iter_mut()
                .find_map(|(shape, group)| shape.accept(element).then_some(group));
            if let Some(group) = group {
                group.push(element);
                continue;
            }
            let mut shape = Shape::default();
            shape.accept(element);
            groups.push((shape, vec![element]));
        }
        let native = self.evaluator.native;
        for (index, (_, group)) in groups.iter().enumerate() {
            for (_, earlier) in &groups[..index] {
                for element in group {
                    self.spend(1 + earlier.len() / 16, span)?;
                    for other in earlier {
                        native.eq(other, element).at(span)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The two sets in the order in which TLC tests them for `\cup`: a set that
    /// it lists comes first. An empty listed set adds nothing.
    fn cup_order<'v>(
        left: &'v Datum<'ast, 'src>,
        right: &'v Datum<'ast, 'src>,
    ) -> (&'v Datum<'ast, 'src>, &'v Datum<'ast, 'src>) {
        if right.is_listed() && !left.is_listed() {
            (right, left)
        } else {
            (left, right)
        }
    }

    /// `S \cup T`. TLC lists the result only if it lists both sets.
    pub(crate) fn cup(
        &mut self,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if (left.is_listed() && right.is_listed()) || self.evaluator.startup.is_some() {
            let origin = lazy_pair(left, right);
            return Ok(self
                .union(left, right, span, depth)?
                .with_origin(origin)
                .into());
        }
        Self::ensure_set_datum(left, span)?;
        Self::ensure_set_datum(right, span)?;
        let (first, second) = Self::cup_order(left, right);
        if first.is_listed() && self.known_empty(first, span)? {
            return Ok(second.clone());
        }
        let as_written = Deferred::Union(vec![first.clone(), second.clone()]).into();
        if self.is_kept(first, span, depth)? || self.is_kept(second, span, depth)? {
            return Ok(as_written);
        }
        // List the result now if that meets no error, which TLC would not meet
        // before it reads the elements.
        let origin = lazy_pair(left, right);
        self.list_or(as_written, |run| {
            let value = run.union(left, right, span, depth)?;
            run.check_comparable(value.explicit_set_raw().unwrap_or_default(), span)?;
            Ok((value, origin))
        })
    }

    /// Whether a set stays as it is written, because it is infinite or can be
    /// tested without listing it and without evaluating a condition.
    fn is_kept(&mut self, set: &Datum<'ast, 'src>, span: Span, depth: usize) -> Result<bool> {
        Ok(match set {
            Datum::Finite(_) => false,
            Datum::Symbolic { .. } => true,
            // TLC compares an item with what the domain of a filter is made of.
            Datum::Deferred(filter) if matches!(filter.as_ref(), Deferred::Filter { domain, .. } if domain.origin().converts()) => {
                true
            }
            Datum::Deferred(_) => {
                Self::is_pure_deferred_set(set) || !self.is_finite(set, span, depth)?
            }
        })
    }

    /// List a set that TLC does not list, or keep it as written if an element
    /// cannot be evaluated or compared, prints, or is one of many. TLC does this
    /// only when it reads the elements, and it may not read them.
    fn list_or(
        &mut self,
        as_written: Datum<'ast, 'src>,
        list: impl FnOnce(&mut Self) -> Result<(Value, Origin)>,
    ) -> Result<Datum<'ast, 'src>> {
        let printed = self.evaluator.effects.len();
        match self.ahead(list) {
            Ok((value, origin)) if self.evaluator.effects.len() == printed => {
                // An item that one of the sets has could still stop TLC when it
                // tests another set first.
                let elements = value.explicit_set_raw().unwrap_or_default();
                if !origin.converts() || elements.iter().all(|item| origin.admit(item).is_ok()) {
                    return Ok(value.with_origin(origin).into());
                }
            }
            Err(error) if matches!(error.kind, ErrorKind::DeadlineExceeded) => return Err(error),
            _ => {}
        }
        self.evaluator.effects.truncate(printed);
        Ok(as_written)
    }

    /// Do some work that TLC does later or never, with an allowance of its own.
    fn ahead<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let allowance = self.evaluator.ahead_limit.min(AHEAD_WORK);
        let own = std::mem::replace(&mut self.remaining, allowance);
        let done = work(self);
        // Such work inside this work has already used some of it.
        let used = allowance - self.remaining;
        self.evaluator.ahead_limit = self.evaluator.ahead_limit.saturating_sub(used);
        self.remaining = own;
        done
    }

    /// `S \cap T` and `S \ T`. TLC lists the first set that it can list and
    /// tests its elements, or keeps the expression.
    pub(crate) fn cap_or_minus(
        &mut self,
        op: OperatorKind,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        let intersect = op == OperatorKind::Intersect;
        let (source, other) = if intersect && right.is_listed() && !left.is_listed() {
            (right, left)
        } else {
            (left, right)
        };
        if source.is_listed() || self.evaluator.startup.is_some() {
            return self.select_elements(op, source, other, span, depth);
        }
        Self::ensure_set_datum(left, span)?;
        Self::ensure_set_datum(right, span)?;
        let as_written = if intersect {
            Deferred::Intersection(left.clone(), right.clone())
        } else {
            Deferred::Difference(left.clone(), right.clone())
        };
        let as_written = Datum::from(as_written);
        let origin = as_written.origin();
        // The elements that are left do not tell what TLC compares an item with.
        if origin.converts() || right.origin().converts() || self.is_kept(left, span, depth)? {
            return Ok(as_written);
        }
        self.list_or(as_written, |run| {
            let made = run.select_elements(op, left, right, span, depth)?;
            Ok((run.force(made, span, depth)?, origin))
        })
    }

    /// `UNION` of a set that holds the given sets.
    pub(crate) fn union_of(
        &mut self,
        sets: &[Datum<'ast, 'src>],
        outer_is_listed: bool,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if self.evaluator.startup.is_some() {
            return Ok(self.union_evaluated_items(sets, span, depth)?.into());
        }
        if outer_is_listed && sets.iter().all(Datum::is_enumeration) {
            // TLC lists the result and compares each element with those before.
            let value = self.union_evaluated_items(sets, span, depth)?;
            if let Some(elements) = value.explicit_set_raw() {
                self.check_comparable(elements, span)?;
            }
            return Ok(value.into());
        }
        let mut keep = false;
        for set in sets {
            keep |= self.is_kept(set, span, depth)?;
        }
        let as_written = Datum::from(Deferred::BigUnion(sets.to_vec()));
        if keep {
            return Ok(as_written);
        }
        let mut origin = as_written.origin();
        self.list_or(as_written, |run| {
            if origin.converts() {
                // TLC drops a set that equals an earlier one, whatever their kinds.
                let distinct = run.sorted_sets(sets, span, depth)?;
                origin = Deferred::BigUnion(distinct).origin();
            }
            let value = run.union_evaluated_items(sets, span, depth)?;
            if let Some(elements) = value.explicit_set_raw() {
                run.check_comparable(elements, span)?;
            }
            Ok((value, origin))
        })
    }

    /// `IsFiniteSet(S)`, which sorts the sets of each `UNION` that it asks.
    pub(crate) fn is_finite_set(
        &mut self,
        set: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let Datum::Deferred(combined) = set else {
            return self.is_finite(set, span, depth);
        };
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let depth = depth + 1;
        let unknown = Err(EvalError::new(span, ErrorKind::UnknownFiniteness));
        let every = |run: &mut Self, sets: &[&Datum<'ast, 'src>]| {
            sets.iter().try_fold(true, |all, set| {
                Ok(all && run.is_finite_set(set, span, depth)?)
            })
        };
        match combined.as_ref() {
            Deferred::BigUnion(sets) => {
                let sorted = self.sorted_sets(sets, span, depth)?;
                every(self, &sorted.iter().collect::<Vec<_>>())
            }
            Deferred::Union(sets) => every(self, &sets.iter().collect::<Vec<_>>()),
            Deferred::Product(_) | Deferred::RecordSet(_) | Deferred::FunctionSet { .. } => {
                let parts = combined.parts();
                Ok(every(self, &parts)? || self.has_empty(&parts, span, depth)?)
            }
            // TLC stops at a filter over an infinite set.
            Deferred::Filter { domain, .. } => {
                if self.is_finite_set(domain, span, depth)? {
                    Ok(true)
                } else {
                    unknown
                }
            }
            Deferred::PowerSet(of) => self.is_finite_set(of, span, depth),
            // It also stops if neither set is finite.
            Deferred::Difference(left, right) => {
                let finite = self.is_finite_set(left, span, depth)?;
                if !finite && !self.is_finite_set(right, span, depth)? {
                    return unknown;
                }
                Ok(finite)
            }
            Deferred::Intersection(left, right) => {
                if !self.is_finite_set(left, span, depth)?
                    && !self.is_finite_set(right, span, depth)?
                {
                    return unknown;
                }
                Ok(true)
            }
            _ => self.is_finite(set, span, depth),
        }
    }

    pub(crate) fn all_finite<'v>(
        &mut self,
        mut sets: impl Iterator<Item = &'v Datum<'ast, 'src>>,
        span: Span,
        depth: usize,
    ) -> Result<bool>
    where
        'ast: 'v,
        'src: 'v,
    {
        sets.try_fold(
            true,
            |all, set| Ok(all && self.is_finite(set, span, depth)?),
        )
    }

    /// The sets of a `UNION` in TLC's order. TLC sorts them before it reads
    /// one, and it can compare an infinite set only with `Nat`, `Int`, `STRING`
    /// or `Seq(S)` of the same type.
    pub(crate) fn sorted_sets(
        &mut self,
        sets: &[Datum<'ast, 'src>],
        span: Span,
        depth: usize,
    ) -> Result<Vec<Datum<'ast, 'src>>> {
        let mut sorted: Vec<(Datum<'ast, 'src>, bool)> = Vec::with_capacity(sets.len());
        for (index, set) in sets.iter().enumerate() {
            // A filter keeps its elements once TLC compares it with the sets
            // before it. The first set is only compared with later ones.
            let listed = match set {
                Datum::Deferred(filter)
                    if sets.len() > 1 && matches!(filter.as_ref(), Deferred::Filter { .. }) =>
                {
                    Datum::Finite(self.force(set.clone(), span, depth)?)
                }
                _ => set.clone(),
            };
            let (mut low, mut high) = (0, sorted.len());
            let mut present = false;
            while low < high {
                let middle = usize::midpoint(low, high);
                match self.compare_sets(&listed, &sorted[middle].0, span, depth)? {
                    Ordering::Less => high = middle,
                    Ordering::Greater => low = middle + 1,
                    Ordering::Equal => {
                        present = true;
                        break;
                    }
                }
            }
            if !present {
                sorted.insert(low, (listed, index == 0));
            }
        }
        let as_compared = |(set, first): (_, bool)| if first { sets[0].clone() } else { set };
        Ok(sorted.into_iter().map(as_compared).collect())
    }

    fn compare_sets(
        &mut self,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Ordering> {
        let rank = |set: &Datum<'_, '_>| match set {
            Datum::Symbolic { domain, exclusions } if exclusions.is_empty() => Some(*domain),
            _ => None,
        };
        match (rank(left), rank(right)) {
            (Some(SymbolicSet::Nat), Some(SymbolicSet::Int)) => return Ok(Ordering::Less),
            (Some(SymbolicSet::Int), Some(SymbolicSet::Nat)) => return Ok(Ordering::Greater),
            (Some(left), Some(right)) if left == right => return Ok(Ordering::Equal),
            _ => {}
        }
        if let (Datum::Deferred(a), Datum::Deferred(b)) = (left, right)
            && let (Deferred::SequenceSet(a), Deferred::SequenceSet(b))
            | (Deferred::PowerSet(a), Deferred::PowerSet(b)) = (a.as_ref(), b.as_ref())
        {
            return self.compare_sets(a, b, span, depth);
        }
        if !self.is_finite(left, span, depth)? || !self.is_finite(right, span, depth)? {
            return Err(EvalError::new(
                span,
                ValueError::Incompatible {
                    operation: Comparison::Ordering,
                    left: Kind::Set,
                    right: Kind::Set,
                },
            ));
        }
        let native = self.evaluator.native;
        if let (Datum::Finite(left), Datum::Finite(right)) = (left, right) {
            return native.compare(left, right).at(span);
        }
        let sizes = [left, right].map(|set| self.known_size(set, span, depth));
        let [left_size, right_size] = sizes;
        let (Some(left_size), Some(right_size)) = (left_size?, right_size?) else {
            let left = self.force(left.clone(), span, depth)?;
            let right = self.force(right.clone(), span, depth)?;
            return native.compare(&left, &right).at(span);
        };
        // TLC compares elements only if the sizes are the same.
        if left_size != right_size {
            return Ok(left_size.cmp(&right_size));
        }
        // The first elements that differ decide, so most are not listed.
        let mut cursors = Vec::with_capacity(2);
        for set in [left, right] {
            let order = Enumeration::Normalized;
            cursors.push(SetCursor::new(self, set, order, span, depth)?);
        }
        while let Some(left) = cursors[0].next(self)? {
            let Some(right) = cursors[1].next(self)? else {
                return Ok(Ordering::Greater);
            };
            match native.compare(&left, &right).at(span)? {
                Ordering::Equal => {}
                order => return Ok(order),
            }
        }
        Ok(Ordering::Equal)
    }

    /// The size of a finite set, if it is known without listing it.
    fn known_size(
        &mut self,
        set: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Option<i32>> {
        if let Datum::Deferred(set) = set
            && !matches!(
                set.as_ref(),
                Deferred::PowerSet(_)
                    | Deferred::FunctionSet { .. }
                    | Deferred::RecordSet(_)
                    | Deferred::Product(_)
            )
        {
            return Ok(None);
        }
        self.cardinality(set, span, depth).map(Some)
    }

    pub(crate) fn big_union_member(
        &mut self,
        sets: &[Datum<'ast, 'src>],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let own = self.remaining;
        self.remaining = own.min(AHEAD_WORK);
        let allowance = self.remaining;
        let sorted = self.sorted_sets(sets, span, depth);
        let used = allowance - self.remaining;
        self.remaining = own - used;
        match sorted {
            Ok(sorted) => return self.any_has(&sorted, item, span, depth),
            Err(error) if !matches!(error.kind, ErrorKind::WorkLimit) => return Err(error),
            Err(_) => {
                let returned = used.min(self.evaluator.ahead_limit);
                self.evaluator.ahead_limit -= returned;
                self.remaining += returned;
            }
        }
        // Large sets that begin with the same elements stay in the order in
        // which they are written.
        let mut sizes = Vec::with_capacity(sets.len());
        for set in sets {
            let size = if self.is_finite(set, span, depth)? {
                self.known_size(set, span, depth)?
            } else {
                None
            };
            let Some(size) = size else {
                let sorted = self.sorted_sets(sets, span, depth)?;
                return self.any_has(&sorted, item, span, depth);
            };
            sizes.push((size, set));
        }
        sizes.sort_by_key(|(size, _)| *size);
        for (_, set) in sizes {
            if self.member_at(set, item, span, depth)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(crate) fn any_has(
        &mut self,
        sets: &[Datum<'ast, 'src>],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        for set in sets {
            if self.member_at(set, item, span, depth)? {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn lazy_pair(left: &Datum<'_, '_>, right: &Datum<'_, '_>) -> Origin {
    if left.is_listed() && right.is_listed() {
        Origin::LISTED
    } else {
        left.origin().with(right.origin())
    }
}

/// Fail as TLC does for an item that no function set can hold.
pub(crate) fn not_a_function(item: Kind, span: Span) -> EvalError {
    EvalError::new(
        span,
        ValueError::MemberKind {
            set: Members::Functions,
            actual: item,
        },
    )
}
