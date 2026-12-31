use std::sync::{Arc, OnceLock};

use diodor_syntax::{Binder, Expr, Span};
use diodor_values::{Enumeration, Kind, Members, Value, ValueError};

use crate::environment::{Datum, Scope};
use crate::error::{At as _, Result};
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run, View, WORK_CHECK_INTERVAL};

use super::Deferred;
use super::SetCursor;
use super::bindings::bind_element;

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn eval_filter_finite(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &Value,
        predicate: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        let made = self.filter_elements(binder, domain, predicate, span, view)?;
        Ok(made.with_origin(domain.origin().filtered()))
    }

    fn filter_elements(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &Value,
        predicate: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if domain.is_empty_set() {
            return Ok(Value::empty_set());
        }
        if view.depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let materialized;
        let empty = Scope::default();
        let outer = if view.inline.is_some() {
            materialized = view.materialize_scope();
            &materialized
        } else {
            view.scope.unwrap_or(&empty)
        };
        let single_name = match binder {
            Binder::Names(names) => match names.as_slice() {
                [name] => Some(name.text),
                _ => None,
            },
            Binder::Tuple { .. } => None,
        };
        if let Some(var_name) = single_name
            && let Some(indexed) =
                self.try_eval_indexed_filter(var_name, domain, predicate, span, view)?
        {
            return Ok(indexed);
        }
        let eval_view = View {
            scope: Some(outer),
            inline: None,
            primed: view.primed,
            depth: view.depth + 1,
        };
        let mut accepted = Vec::new();
        if let Some((low, high)) = domain
            .contiguous_int_bounds()
            .or_else(|| domain.interval_bounds())
        {
            return self.eval_filter_interval(
                outer,
                (binder, single_name),
                (low, high),
                predicate,
                span,
                eval_view,
            );
        }
        let native = self.evaluator.native;
        let elements = native.enumerate(domain, Enumeration::Bindings).at(span)?;
        for (i, item) in elements.enumerate() {
            if i % WORK_CHECK_INTERVAL == 0 {
                self.evaluator.check_deadline(span)?;
            }
            self.spend(1, span)?;
            if self.eval_filter_item(outer, (binder, single_name), &item, predicate, eval_view)? {
                accepted.push(item);
            }
        }
        Ok(Value::set(accepted))
    }

    fn eval_filter_interval(
        &mut self,
        outer: &Scope<'ast, 'src>,
        binding: (&'ast Binder<'src>, Option<&'src str>),
        (low, high): (i32, i32),
        predicate: &'ast Expr<'src>,
        span: Span,
        eval_view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        let mut accepted = Vec::new();
        let mut cur = (low <= high).then_some(low);
        while let Some(n) = cur {
            self.spend(1, span)?;
            let item = Value::int(n);
            if self.eval_filter_item(outer, binding, &item, predicate, eval_view)? {
                accepted.push(item);
            }
            cur = n.checked_add(1).filter(|&next| next <= high);
        }
        Ok(Value::set(accepted))
    }

    fn eval_filter_item(
        &mut self,
        outer: &Scope<'ast, 'src>,
        (binder, single_name): (&'ast Binder<'src>, Option<&'src str>),
        item: &Value,
        predicate: &'ast Expr<'src>,
        eval_view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        if let Some(name) = single_name {
            let node = crate::InlineBinding::value(name, item, None);
            self.boolean(
                predicate,
                View {
                    scope: Some(outer),
                    inline: Some(&node),
                    ..eval_view
                },
            )
        } else {
            let scope = bind_element(outer, binder, item)?;
            self.boolean(
                predicate,
                View {
                    scope: Some(&scope),
                    inline: None,
                    ..eval_view
                },
            )
        }
    }

    pub(crate) fn eval_map_finite_single(
        &mut self,
        var_name: &'src str,
        domain: &Value,
        element: &'ast Expr<'src>,
        domain_span: Span,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if domain.is_empty_set() {
            return Ok(Value::empty_set());
        }
        if view.depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let materialized;
        let empty = Scope::default();
        let outer = if view.inline.is_some() {
            materialized = view.materialize_scope();
            &materialized
        } else {
            view.scope.unwrap_or(&empty)
        };
        let eval_view = View {
            scope: Some(outer),
            inline: None,
            primed: view.primed,
            depth: view.depth + 1,
        };
        let mut mapped = Vec::new();
        if let Some((low, high)) = domain
            .contiguous_int_bounds()
            .or_else(|| domain.interval_bounds())
        {
            let mut cur = (low <= high).then_some(low);
            while let Some(n) = cur {
                self.spend(1, domain_span)?;
                let item = Value::int(n);
                let node = crate::InlineBinding::value(var_name, &item, None);
                mapped.push(self.finite(
                    element,
                    View {
                        inline: Some(&node),
                        ..eval_view
                    },
                )?);
                cur = n.checked_add(1).filter(|&next| next <= high);
            }
            return Ok(Value::set(mapped));
        }
        let native = self.evaluator.native;
        let elements = native
            .enumerate(domain, Enumeration::Bindings)
            .at(domain_span)?;
        for (i, item) in elements.enumerate() {
            if i % WORK_CHECK_INTERVAL == 0 {
                self.evaluator.check_deadline(domain_span)?;
            }
            self.spend(1, domain_span)?;
            let node = crate::InlineBinding::value(var_name, &item, None);
            mapped.push(self.finite(
                element,
                View {
                    inline: Some(&node),
                    ..eval_view
                },
            )?);
        }
        Ok(Value::set(mapped))
    }

    pub(crate) fn eval_finite_map(
        &mut self,
        bounds: &'ast [diodor_syntax::Bound<'src>],
        element: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if let [bound] = bounds
            && let Binder::Names(names) = &bound.binder
            && let [name] = names.as_slice()
        {
            let domain = self.eval(&bound.domain, view)?;
            if let Datum::Finite(domain_val) = &domain
                && domain_val.kind() == Kind::Set
            {
                return self.eval_map_finite_single(
                    name.text,
                    domain_val,
                    element,
                    bound.domain.span,
                    span,
                    view,
                );
            }
            let dimensions = vec![super::Dimension::from_single_name(
                name.text,
                domain,
                bound.domain.span,
            )];
            let map = Arc::new(Deferred::Map {
                dimensions,
                element,
                scope: view.materialize_scope(),
                primed: view.primed,
            });
            return self.force_set(&map, span, view.depth);
        }
        let value = self.map_set(bounds, element, view)?;
        self.force(value, span, view.depth)
    }

    pub(crate) fn force_set(
        &mut self,
        set: &Arc<Deferred<'ast, 'src>>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        if let Deferred::Map {
            dimensions,
            element,
            scope,
            primed,
        } = set.as_ref()
            && let [dim] = dimensions.as_slice()
            && let Some(var_name) = dim.single_name()
            && let Datum::Finite(domain) = &dim.domain
            && domain.kind() == Kind::Set
        {
            return self.eval_map_finite_single(
                var_name,
                domain,
                element,
                dim.span,
                span,
                View {
                    scope: Some(scope),
                    inline: None,
                    primed: *primed,
                    depth,
                },
            );
        }
        if let Deferred::Union(sets) | Deferred::BigUnion(sets) = set.as_ref() {
            // The elements are compared only by what reads them in order.
            let value = self.union_evaluated_items(sets, span, depth)?;
            let mut origin = set.origin();
            if origin.converts() && matches!(set.as_ref(), Deferred::BigUnion(_)) {
                // TLC drops a set that equals an earlier one, whatever their
                // kinds. What the sets print was printed above.
                let printed = self.evaluator.effects.len();
                if let Ok(distinct) = self.sorted_sets(sets, span, depth) {
                    origin = Deferred::BigUnion(distinct).origin();
                }
                self.evaluator.effects.truncate(printed);
            }
            return Ok(value.with_origin(origin.stored()));
        }
        let mut cursor = SetCursor::new(
            self,
            &Datum::Deferred(Arc::clone(set)),
            Enumeration::Bindings,
            span,
            depth,
        )?;
        let mut values = Vec::new();
        while let Some(value) = cursor.next(self)? {
            values.push(value);
        }
        Ok(Value::set(values).with_origin(set.origin().stored()))
    }

    pub(crate) fn cardinality(
        &mut self,
        set: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<i32> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let overflow = || {
            EvalError::new(
                span,
                ValueError::SizeOverflow {
                    len: i32::MAX as u64 + 1,
                },
            )
        };
        let depth = depth + 1;
        if let Datum::Deferred(set) = set {
            let product = |run: &mut Self, parts: &[&Datum<'ast, 'src>]| {
                for part in parts {
                    if run.known_empty(part, span)? {
                        return Ok(0);
                    }
                }
                parts.iter().try_fold(1_i32, |count, part| {
                    count
                        .checked_mul(run.cardinality(part, span, depth)?)
                        .ok_or_else(overflow)
                })
            };
            match set.as_ref() {
                Deferred::FunctionSet { domain, range } => {
                    if self.is_empty(domain, span, depth)? {
                        return Ok(1);
                    }
                    if self.known_empty(range, span)? {
                        return Ok(0);
                    }
                    let domain = self.cardinality(domain, span, depth)?;
                    if domain == 0 {
                        return Ok(1);
                    }
                    let range = self.cardinality(range, span, depth)?;
                    return range
                        .checked_pow(domain.cast_unsigned())
                        .ok_or_else(overflow);
                }
                Deferred::RecordSet(_) | Deferred::Product(_) => {
                    return product(self, &set.parts());
                }
                Deferred::PowerSet(of) => {
                    let size = self.cardinality(of, span, depth)?;
                    return 1_i32
                        .checked_shl(size.cast_unsigned())
                        .filter(|size| *size > 0)
                        .ok_or_else(overflow);
                }
                Deferred::Filter { materialized, .. } => {
                    return self.filter_cardinality(set, materialized, span, depth);
                }
                _ => {}
            }
        }
        let set = self.enumerable(set.clone(), span, depth)?;
        let count = self.elements(&set, Enumeration::Normalized, span)?.len();
        i32::try_from(count)
            .map_err(|_| EvalError::new(span, ValueError::SizeOverflow { len: count as u64 }))
    }

    fn filter_cardinality(
        &mut self,
        set: &Arc<Deferred<'ast, 'src>>,
        materialized: &OnceLock<Value>,
        span: Span,
        depth: usize,
    ) -> Result<i32> {
        // SetPredValue.size replaces the lazy filter with its explicit result.
        // A plain enumeration can still stop early.
        let values = if let Some(values) = materialized.get() {
            values
        } else {
            let value = self.force_set(set, span, depth)?;
            materialized.get_or_init(|| value)
        };
        let count = self
            .evaluator
            .native
            .enumerate(values, Enumeration::Normalized)
            .at(span)?
            .len();
        // Retain the original signed 32-bit count for a realized filter.
        let [a, b, c, d, ..] = count.to_le_bytes();
        Ok(i32::from_le_bytes([a, b, c, d]))
    }

    pub(crate) fn is_finite(
        &mut self,
        set: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        match set {
            Datum::Symbolic { .. } => Ok(false),
            Datum::Finite(value) if value.kind() == Kind::Set => Ok(true),
            Datum::Deferred(set) => {
                let depth = depth + 1;
                match set.as_ref() {
                    Deferred::Union(sets) | Deferred::BigUnion(sets) => {
                        self.all_finite(sets.iter(), span, depth)
                    }
                    Deferred::Product(_)
                    | Deferred::RecordSet(_)
                    | Deferred::FunctionSet { .. } => {
                        let parts = set.parts();
                        Ok(self.all_finite(parts.iter().copied(), span, depth)?
                            || self.has_empty(&parts, span, depth)?)
                    }
                    Deferred::Filter { domain, .. } | Deferred::PowerSet(domain) => {
                        self.is_finite(domain, span, depth)
                    }
                    Deferred::Map { dimensions, .. } => {
                        for dimension in dimensions {
                            if !self.is_finite(&dimension.domain, span, depth)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Deferred::SequenceSet(domain) => self.is_empty(domain, span, depth),
                    Deferred::Intersection(left, right) => {
                        Ok(self.is_finite(left, span, depth)?
                            || self.is_finite(right, span, depth)?)
                    }
                    Deferred::Difference(left, _) => self.is_finite(left, span, depth),
                    Deferred::Function(_) | Deferred::Aggregate(_) | Deferred::Patched(_) => Err(
                        EvalError::new(span, ValueError::ExpectedSet { actual: set.kind() }),
                    ),
                }
            }
            Datum::Finite(_) => Err(EvalError::new(
                span,
                ValueError::ExpectedSet { actual: set.kind() },
            )),
        }
    }

    /// Whether one of the parts of a product, a set of records or a set of
    /// functions is empty, which makes the set finite.
    pub(crate) fn has_empty(
        &mut self,
        parts: &[&Datum<'ast, 'src>],
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        parts.iter().try_fold(false, |any, part| {
            Ok(any || self.is_empty(part, span, depth)?)
        })
    }

    fn is_empty(&mut self, set: &Datum<'ast, 'src>, span: Span, depth: usize) -> Result<bool> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let depth = depth + 1;
        match set {
            Datum::Symbolic { .. } => Ok(false),
            Datum::Deferred(combined) => match combined.as_ref() {
                Deferred::Product(_) | Deferred::RecordSet(_) => {
                    self.has_empty(&combined.parts(), span, depth)
                }
                // Each has the empty set or the empty sequence.
                Deferred::PowerSet(_) | Deferred::SequenceSet(_) => Ok(false),
                Deferred::FunctionSet { domain, range } => Ok(!self
                    .is_empty(domain, span, depth)?
                    && self.is_empty(range, span, depth)?),
                Deferred::Union(sets) | Deferred::BigUnion(sets) => sets
                    .iter()
                    .try_fold(true, |all, set| Ok(all && self.is_empty(set, span, depth)?)),
                _ if self.is_finite(set, span, depth)? => {
                    // This order needs only the first element.
                    let order = Enumeration::Bindings;
                    let mut cursor = SetCursor::new(self, set, order, span, depth)?;
                    Ok(cursor.next(self)?.is_none())
                }
                _ => Ok(false),
            },
            Datum::Finite(_) => self.known_empty(set, span),
        }
    }

    pub(super) fn known_empty(&self, set: &Datum<'ast, 'src>, span: Span) -> Result<bool> {
        if let Datum::Finite(value) = set {
            if let Some((low, high)) = value.interval_bounds() {
                return Ok(high < low);
            }
            return Ok(self
                .evaluator
                .native
                .enumerate(value, Enumeration::Stored)
                .at(span)?
                .len()
                == 0);
        }
        Ok(false)
    }

    pub(crate) fn deferred_member(
        &mut self,
        set: &Arc<Deferred<'ast, 'src>>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let depth = depth + 1;
        match set.as_ref() {
            Deferred::Product(factors) => self.tuple_set_contains(factors, item, span, depth),
            Deferred::RecordSet(fields) => self.record_set_contains(fields, item, span, depth),
            Deferred::FunctionSet { domain, range } => {
                self.function_set_contains(domain, range, item, span, depth)
            }
            Deferred::Filter {
                binder,
                domain,
                predicate,
                scope,
                primed,
                materialized,
            } => {
                if let Some(values) = materialized.get() {
                    return self.evaluator.native.contains(values, item).at(span);
                }
                if !self.member_at(domain, item, span, depth)? {
                    return Ok(false);
                }
                let scope = bind_element(scope, binder, item)?;
                self.boolean(
                    predicate,
                    View {
                        scope: Some(&scope),
                        inline: None,
                        primed: *primed,
                        depth,
                    },
                )
            }
            Deferred::Map { .. } => {
                let set = self.force_set(set, span, depth)?;
                self.evaluator.native.contains(&set, item).at(span)
            }
            Deferred::PowerSet(domain) => self.subset(&item.clone().into(), domain, span, depth),
            Deferred::SequenceSet(domain) => self.sequence_set_contains(domain, item, span, depth),
            Deferred::Union(items) => self.any_has(items, item, span, depth),
            Deferred::BigUnion(items) => self.big_union_member(items, item, span, depth),
            Deferred::Intersection(left, right) => Ok(self.member_at(left, item, span, depth)?
                && self.member_at(right, item, span, depth)?),
            Deferred::Difference(left, right) => Ok(self.member_at(left, item, span, depth)?
                && !self.member_at(right, item, span, depth)?),
            Deferred::Function(_) | Deferred::Aggregate(_) | Deferred::Patched(_) => Err(
                EvalError::new(span, ValueError::ExpectedSet { actual: set.kind() }),
            ),
        }
    }

    pub(crate) fn finite_record_union_member(
        &mut self,
        explicit: &Datum<'ast, 'src>,
        records: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<Option<bool>> {
        let Datum::Deferred(records) = records else {
            return Ok(None);
        };
        let Deferred::RecordSet(fields) = records.as_ref() else {
            return Ok(None);
        };
        if !fields.iter().enumerate().all(|(index, (name, domain))| {
            matches!(domain, Datum::Finite(value) if value.kind() == Kind::Set)
                && fields[..index].iter().all(|(earlier, _)| earlier != name)
        }) {
            return Ok(None);
        }
        self.record_union_member(explicit, fields, item, span, depth)
            .map(Some)
    }

    pub(crate) fn record_union_member(
        &mut self,
        explicit: &Datum<'ast, 'src>,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        // TLC dispatches cup to the explicit operand in either orientation.
        // Its lazy union tests the explicit set before the record product.
        if self.member_at(explicit, item, span, depth)? {
            return Ok(true);
        }
        self.ordered_record_member(fields, item, span, depth)
    }

    fn ordered_record_member(
        &mut self,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !Members::Records.admit(item).at(span)? {
            return Ok(false);
        }
        self.ordered_record_contains(fields, item, span, &mut |run, domain, value| {
            // Startup admits Cartesian fields only for direct tuple probes.
            // TLC has separate error and coercion paths for other value kinds.
            if matches!(domain, Datum::Deferred(_)) && value.kind() != Kind::Tuple {
                return Err(Self::deferred_startup(span));
            }
            run.member_at(domain, value, span, depth)
        })
    }
}
