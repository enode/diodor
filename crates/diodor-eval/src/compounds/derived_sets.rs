use std::sync::{Arc, OnceLock};

use diodor_syntax::{Binder, Expr, Span};
use diodor_values::{Enumeration, Kind, Value, ValueError};

use crate::builtins::tuple_items;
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
        Ok(Value::set(values))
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
                    if self.known_empty(domain, span)? {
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
                Deferred::RecordSet(fields) => {
                    return product(
                        self,
                        &fields.iter().map(|(_, domain)| domain).collect::<Vec<_>>(),
                    );
                }
                Deferred::Product(factors) => {
                    return product(self, &factors.iter().collect::<Vec<_>>());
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
                    Deferred::Product(factors) => {
                        for set in factors {
                            if !self.is_finite(set, span, depth)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Deferred::RecordSet(fields) => {
                        for (_, set) in fields {
                            if !self.is_finite(set, span, depth)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
                    Deferred::FunctionSet { domain, range } => {
                        if self.known_empty(domain, span)? || self.known_empty(range, span)? {
                            return Ok(true);
                        }
                        Ok(self.is_finite(domain, span, depth)?
                            && self.is_finite(range, span, depth)?)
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
                    Deferred::SequenceSet(domain) => self.known_empty(domain, span),
                    Deferred::Union(items) => {
                        for item in items {
                            if !self.is_finite(item, span, depth)? {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    }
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
            Deferred::Product(factors) => {
                let Ok(items) = tuple_items(item, span) else {
                    return Ok(false);
                };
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
            Deferred::SequenceSet(domain) => self.sequence_set_member(domain, item, span, depth),
            Deferred::Union(items) => self.union_member(items, item, span, depth),
            Deferred::Function(_) | Deferred::Aggregate(_) | Deferred::Patched(_) => Err(
                EvalError::new(span, ValueError::ExpectedSet { actual: set.kind() }),
            ),
        }
    }

    fn sequence_set_member(
        &mut self,
        domain: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let Ok(items) = tuple_items(item, span) else {
            return Ok(false);
        };
        for elem in items.iter() {
            if !self.member_at(domain, elem, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn union_member(
        &mut self,
        items: &[Datum<'ast, 'src>],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        for set in items {
            if self.member_at(set, item, span, depth)? {
                return Ok(true);
            }
        }
        Ok(false)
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
        if item.entries().at(span)?.len() != fields.len() {
            return Ok(false);
        }
        let native = self.evaluator.native;
        let product_names = Value::set(fields.iter().map(|(name, _)| Value::string(*name)));
        let item_names = native.domain(item).at(span)?;
        let names = native
            .enumerate(&product_names, Enumeration::Normalized)
            .at(span)?;
        let item_names = native
            .enumerate(&item_names, Enumeration::Normalized)
            .at(span)?;
        for (name, actual) in names.zip(item_names) {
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
            // Startup admits Cartesian fields only for direct tuple probes.
            // TLC has separate error and coercion paths for other value kinds.
            if matches!(domain, Datum::Deferred(_)) && value.kind() != Kind::Tuple {
                return Err(Self::deferred_startup(span));
            }
            if !self.member_at(domain, value, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn record_set_contains(
        &mut self,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !matches!(item.kind(), Kind::Record | Kind::Function | Kind::Tuple) {
            return Ok(false);
        }
        if item.entries().at(span)?.len() != fields.len() {
            return Ok(false);
        }
        for (name, domain) in fields {
            if item.kind() == Kind::Tuple {
                return Ok(false);
            }
            let Some(value) = self
                .evaluator
                .native
                .select(item, &Value::string(*name))
                .at(span)?
            else {
                return Ok(false);
            };
            if !self.member_at(domain, value, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn function_set_contains(
        &mut self,
        domain: &Datum<'ast, 'src>,
        range: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if !matches!(item.kind(), Kind::Record | Kind::Function | Kind::Tuple) {
            return Ok(false);
        }
        let actual = self.evaluator.native.domain(item).at(span)?;
        if !self.domain_matches(domain, &actual, span, depth)? {
            return Ok(false);
        }
        for (_, value) in item.entries().at(span)? {
            self.spend(1, span)?;
            if !self.member_at(range, value, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
