use std::ops::ControlFlow::{Break, Continue};

use diodor_syntax::{Bound, Expr, ExprKind, OperatorKind, Span};
use diodor_values::{Enumeration, Kind, Value, ValueError};

use crate::builtins::tuple_items;
use crate::environment::{Datum, Scope};
use crate::error::{At as _, Result};
use crate::sets::{AHEAD_WORK, interval_len};
use crate::{ErrorKind, EvalError, Lookup, MAX_DEPTH, Run, Startup, Target, View};

use super::Deferred;
use super::bindings::{Dimension, bind_dimensions, concrete_startup_domain};

/// Whether an expression reads a name that passes the test.
fn mentions(expr: &Expr<'_>, is_own: &dyn Fn(&str) -> bool) -> bool {
    match &expr.kind {
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => is_own(name),
        _ => expr.any_child(&mut |child| mentions(child, is_own)),
    }
}

fn strip_groups<'a, 'src>(mut expr: &'a Expr<'src>) -> &'a Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

#[derive(Clone, Debug)]
pub(crate) struct Function<'ast, 'src> {
    dimensions: Vec<Dimension<'ast, 'src>>,
    body: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    primed: bool,
}

impl<'ast, 'src> Function<'ast, 'src> {
    fn domain(&self) -> Datum<'ast, 'src> {
        match self.dimensions.as_slice() {
            [dimension] => dimension.domain.clone(),
            dimensions => {
                Deferred::Product(dimensions.iter().map(|dim| dim.domain.clone()).collect()).into()
            }
        }
    }

    fn binds(&self, name: &str) -> bool {
        self.dimensions
            .iter()
            .any(|dimension| dimension.binds(name))
    }

    /// Whether the function has the same value for each element of its domain.
    fn has_constant_body(&self) -> bool {
        !mentions(self.body, &|name| self.binds(name))
    }

    /// Whether the value is an argument, or a tuple of them, which always
    /// exists.
    fn has_plain_body(&self) -> bool {
        match &strip_groups(self.body).kind {
            ExprKind::Tuple(items) => items.iter().all(|item| self.is_argument(item)),
            _ => self.is_argument(self.body),
        }
    }

    fn is_argument(&self, expr: &Expr<'_>) -> bool {
        matches!(&strip_groups(expr).kind, ExprKind::Identifier(name) if self.binds(name))
    }

    /// Return the exact/upper-bound finite domain cardinality if every dimension
    /// has a known concrete finite set or Cartesian product of finite sets with
    /// total cardinality `<= max_len`.
    pub(crate) fn small_finite_domain_len(&self, max_len: usize) -> Option<usize> {
        let mut total = 1_usize;
        for dim in &self.dimensions {
            let n = datum_small_set_len(&dim.domain, max_len)?;
            total = total.checked_mul(n)?;
            if total > max_len {
                return None;
            }
        }
        Some(total)
    }
}

fn datum_small_set_len(datum: &Datum<'_, '_>, max_len: usize) -> Option<usize> {
    match datum {
        Datum::Finite(value) if value.kind() == Kind::Set => {
            if let Some((low, high)) = value.interval_bounds() {
                if high < low {
                    return Some(0);
                }
                if high == i32::MAX {
                    return None;
                }
                let span = i64::from(high) - i64::from(low) + 1;
                return usize::try_from(span).ok().filter(|&n| n <= max_len);
            }
            value
                .explicit_set_raw()
                .map(<[Value]>::len)
                .filter(|&n| n <= max_len)
        }
        Datum::Deferred(deferred) => match deferred.as_ref() {
            Deferred::Product(factors) => {
                let mut total = 1_usize;
                for factor in factors {
                    let n = datum_small_set_len(factor, max_len)?;
                    total = total.checked_mul(n)?;
                    if total > max_len {
                        return None;
                    }
                }
                Some(total)
            }
            _ => None,
        },
        _ => None,
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn function(
        &mut self,
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let function = Function {
            dimensions: self.dimensions(bounds, view, body.span)?,
            body,
            scope: view.materialize_scope(),
            primed: view.primed,
        };
        // FastTool eagerly builds a top-level function over a reducible
        // domain. Nested callers such as indexing can request a lazy
        // function instead, so leave their forcing order unverified.
        if self.evaluator.startup == Some(Startup::Tokens)
            && view.depth == 1
            && let [bound] = bounds
            && (matches!(
                bound.domain.kind,
                ExprKind::Set(_) | ExprKind::ConstSlot { .. }
            ) || matches!(&bound.domain.kind, ExprKind::Binary { operator, .. }
                    if operator.kind == OperatorKind::Range))
            && concrete_startup_domain(&function.dimensions)
        {
            return self
                .force_function(&function, body.span, view.depth)
                .map(Datum::Finite);
        }
        Ok(Deferred::Function(function).into())
    }

    /// Whether a function definition applies itself. TLC evaluates such a
    /// function only where it is applied.
    fn is_recursive(&self, function: &Function<'ast, 'src>) -> bool {
        let environment = self.context.environment;
        let is_own = |name: &str| {
            let Some(Lookup::Operator(closure)) = environment.lookup(Some(&function.scope), name)
            else {
                return false;
            };
            let body = match closure.target {
                Target::Function { body, .. } => body,
                // A definition of the module holds the function as a whole.
                Target::Definition { body, .. } => match &strip_groups(body).kind {
                    ExprKind::Function { body, .. } => body,
                    _ => return false,
                },
                Target::Builtin(_) => return false,
            };
            std::ptr::eq(body, function.body)
        };
        mentions(function.body, &is_own)
    }

    /// `DOMAIN f`. TLC evaluates the function for every element first, if it
    /// lists the domain or the domain is an interval. For another domain, such
    /// as `SUBSET S`, it evaluates the function only where it is applied.
    pub(crate) fn evaluated_domain(
        &mut self,
        target: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        let domain = self.domain(target, span)?;
        self.evaluate_as_written(target, span, depth)?;
        Ok(domain)
    }

    /// Evaluate what TLC evaluates when it evaluates the expression: a function
    /// over sets that it lists, but no body of another function or filter.
    fn evaluate_as_written(
        &mut self,
        value: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<()> {
        let Datum::Deferred(deferred) = value else {
            return Ok(());
        };
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let depth = depth + 1;
        match deferred.as_ref() {
            Deferred::Function(function) => {
                if function
                    .dimensions
                    .iter()
                    .all(|dimension| dimension.domain.is_listed())
                    && !self.is_recursive(function)
                {
                    self.evaluate_all(value, function, span, depth)?;
                }
                Ok(())
            }
            Deferred::Aggregate(aggregate) => aggregate
                .values
                .iter()
                .try_for_each(|value| self.evaluate_as_written(value, span, depth)),
            Deferred::Patched(patch) => {
                self.evaluate_as_written(&patch.base, span, depth)?;
                patch
                    .updates
                    .iter()
                    .try_for_each(|(_, value)| self.evaluate_as_written(value, span, depth))
            }
            _ if value.is_listed() => self.force(value.clone(), span, depth).map(drop),
            _ => Ok(()),
        }
    }

    /// The number of elements in the domain of a function.
    fn domain_len(
        &mut self,
        function: &Function<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<usize> {
        let mut len = 1_usize;
        for dimension in &function.dimensions {
            let part = match &dimension.domain {
                Datum::Finite(value) if let Some((low, high)) = value.interval_bounds() => {
                    usize::try_from(interval_len(low, high)).unwrap_or(usize::MAX)
                }
                domain => usize::try_from(self.cardinality(domain, span, depth)?).unwrap_or(0),
            };
            len = len.saturating_mul(part);
        }
        Ok(len)
    }

    fn evaluate_all(
        &mut self,
        value: &Datum<'ast, 'src>,
        function: &Function<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<()> {
        if self.domain_len(function, span, depth)? > AHEAD_WORK
            && (function.has_plain_body() || function.has_constant_body())
        {
            for dimension in function.dimensions.iter().filter(|dim| dim.is_tuple()) {
                let dimension = std::slice::from_ref(dimension);
                let _done = self.each_dimension(dimension, depth, &mut |_, items| {
                    bind_dimensions(&function.scope, dimension, items)?;
                    Ok(Continue(()))
                })?;
            }
            if function.has_plain_body() {
                return Ok(());
            }
            if function.has_constant_body() {
                let printed = self.evaluator.effects.len();
                let first = self.each_dimension(&function.dimensions, depth, &mut |run, items| {
                    let value = run.function_body(function, items, depth)?;
                    run.evaluate_as_written(&value, function.body.span, depth)?;
                    // TLC prints for each element.
                    Ok(if run.evaluator.effects.len() == printed {
                        Break(Value::bool(true))
                    } else {
                        Continue(())
                    })
                });
                return first.map(drop);
            }
        }
        // Bindings to an interval that ends at the largest integer never end.
        if let [dimension] = function.dimensions.as_slice()
            && let Datum::Finite(keys) = &dimension.domain
        {
            let native = self.evaluator.native;
            for key in native.enumerate(keys, Enumeration::Normalized).at(span)? {
                if let Some(value) = self.select(value, &key, span, depth)? {
                    self.evaluate_as_written(&value, span, depth)?;
                }
            }
            return Ok(());
        }
        let _flow = self.each_dimension(&function.dimensions, depth, &mut |run, items| {
            let value = run.function_body(function, items, depth)?;
            run.evaluate_as_written(&value, function.body.span, depth)?;
            Ok(Continue(()))
        })?;
        Ok(())
    }

    pub(crate) fn domain(
        &self,
        target: &Datum<'ast, 'src>,
        span: Span,
    ) -> Result<Datum<'ast, 'src>> {
        let mut target = target;
        while let Datum::Deferred(value) = target {
            match value.as_ref() {
                Deferred::Function(function) => return Ok(function.domain()),
                Deferred::Aggregate(aggregate) => {
                    return Ok(self
                        .evaluator
                        .native
                        .domain(&aggregate.slots)
                        .at(span)?
                        .into());
                }
                Deferred::Patched(patch) => target = &patch.base,
                _ => break,
            }
        }
        if !matches!(target.kind(), Kind::Tuple | Kind::Record | Kind::Function) {
            return Err(EvalError::new(
                span,
                ValueError::NotAFunction {
                    actual: target.kind(),
                },
            ));
        }
        Ok(self
            .evaluator
            .native
            .domain(target.concrete(span)?)
            .at(span)?
            .into())
    }

    pub(crate) fn index(
        &mut self,
        target: Datum<'ast, 'src>,
        key: &Value,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Datum<'ast, 'src>> {
        let kind = target.kind();
        if let Datum::Finite(target) = target {
            return Ok(self
                .evaluator
                .native
                .apply(&target, key)
                .at(span)?
                .clone()
                .into());
        }
        self.select(&target, key, span, view.depth)?.ok_or_else(|| {
            EvalError::new(
                span,
                if kind == Kind::Record {
                    ValueError::MissingField {
                        field: key.as_str().expect("record index has been checked").into(),
                    }
                } else {
                    ValueError::OutsideDomain { target: kind }
                },
            )
        })
    }

    pub(super) fn select(
        &mut self,
        target: &Datum<'ast, 'src>,
        key: &Value,
        span: Span,
        depth: usize,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        if let Datum::Deferred(value) = target {
            match value.as_ref() {
                Deferred::Function(function) => {
                    return self.select_function(function, key, depth, span);
                }
                Deferred::Patched(patch) => return self.select_patch(patch, key, span, depth),
                Deferred::Aggregate(aggregate) => {
                    return Ok(self
                        .evaluator
                        .native
                        .select(&aggregate.slots, key)
                        .at(span)?
                        .and_then(|index| usize::try_from(index.as_int()?).ok())
                        .and_then(|index| aggregate.values.get(index))
                        .cloned());
                }
                _ => {}
            }
        }
        if !matches!(target.kind(), Kind::Tuple | Kind::Record | Kind::Function) {
            return Err(EvalError::new(
                span,
                ValueError::NotAFunction {
                    actual: target.kind(),
                },
            ));
        }
        Ok(self
            .evaluator
            .native
            .select(target.concrete(span)?, key)
            .at(span)?
            .cloned()
            .map(Datum::Finite))
    }

    fn select_function(
        &mut self,
        function: &Function<'ast, 'src>,
        key: &Value,
        depth: usize,
        span: Span,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        let dimensions = &function.dimensions;
        let tuple;
        let items = if dimensions.len() == 1 {
            std::slice::from_ref(key)
        } else {
            tuple = match tuple_items(key, span) {
                Ok(items) if items.len() == dimensions.len() => items,
                _ => return Ok(None),
            };
            &tuple
        };
        for (dimension, item) in dimensions.iter().zip(items) {
            if !self.member_at(&dimension.domain, item, span, depth)? {
                return Ok(None);
            }
        }
        self.function_body(function, items, depth).map(Some)
    }

    fn function_body(
        &mut self,
        function: &Function<'ast, 'src>,
        items: &[Value],
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        let scope = bind_dimensions(&function.scope, &function.dimensions, items)?;
        self.eval(
            function.body,
            View {
                scope: Some(&scope),
                inline: None,
                primed: function.primed,
                depth,
            },
        )
    }

    pub(crate) fn force_function(
        &mut self,
        function: &Function<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let mut entries = Vec::new();
        let _flow = self.each_dimension(&function.dimensions, depth, &mut |run, items| {
            let value = run.function_body(function, items, depth)?;
            let value = run.force(value, function.body.span, depth)?;
            entries.push((product_key(items, span)?, value));
            Ok(Continue(()))
        })?;
        // TLC materializes lambda functions with explicit keys for every domain.
        Value::function(entries).at(span)
    }

    pub(crate) fn function_set_member(
        &mut self,
        domain: &Datum<'ast, 'src>,
        range: &Datum<'ast, 'src>,
        function: &Function<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let function_domain = function.domain();
        // Reject an incompatible domain before touching the function body.
        let same_domain = self.domains_equal(domain, &function_domain, span, depth)?;
        if !same_domain {
            return Ok(false);
        }
        let result = self.each_dimension(&function.dimensions, depth, &mut |run, items| {
            let value = run.function_body(function, items, depth)?;
            if run.contains_at(range, value, span, depth + 1)? {
                Ok(Continue(()))
            } else {
                Ok(Break(Value::bool(false)))
            }
        })?;
        Ok(matches!(result, Continue(())))
    }

    pub(crate) fn deferred_map_member(
        &mut self,
        domain: &Datum<'ast, 'src>,
        range: &Datum<'ast, 'src>,
        map: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let actual = self.domain(map, span)?;
        if !self.domains_equal(domain, &actual, span, depth)? {
            return Ok(false);
        }
        let result = self.each(
            &actual,
            Enumeration::Bindings,
            span,
            depth,
            &mut |run, key| {
                let Some(value) = run.select(map, &key, span, depth)? else {
                    return Ok(Break(Value::bool(false)));
                };
                if run.contains_at(range, value, span, depth + 1)? {
                    Ok(Continue(()))
                } else {
                    Ok(Break(Value::bool(false)))
                }
            },
        )?;
        Ok(matches!(result, Continue(())))
    }

    fn domains_equal(
        &mut self,
        expected: &Datum<'ast, 'src>,
        actual: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        if [expected, actual]
            .into_iter()
            .any(|set| matches!(set, Datum::Symbolic { exclusions, .. } if !exclusions.is_empty()))
        {
            return self.equal(expected, actual, span, depth);
        }
        match (expected, actual) {
            (Datum::Finite(expected), Datum::Finite(actual)) => {
                self.evaluator.native.eq(expected, actual).at(span)
            }
            (Datum::Symbolic { domain: left, .. }, Datum::Symbolic { domain: right, .. }) => {
                Ok(left == right)
            }
            (Datum::Symbolic { .. }, _) | (_, Datum::Symbolic { .. }) => Ok(false),
            (expected, Datum::Finite(actual)) => self.domain_matches(expected, actual, span, depth),
            (Datum::Finite(expected), actual) => self.domain_matches(actual, expected, span, depth),
            (Datum::Deferred(left), Datum::Deferred(right)) => {
                if let (Deferred::Product(left), Deferred::Product(right)) =
                    (left.as_ref(), right.as_ref())
                {
                    let mut equal = left.len() == right.len();
                    if equal {
                        for (left, right) in left.iter().zip(right) {
                            if !self.domains_equal(left, right, span, depth + 1)? {
                                equal = false;
                                break;
                            }
                        }
                    }
                    if equal {
                        return Ok(true);
                    }
                    if left
                        .iter()
                        .chain(right)
                        .all(|set| !matches!(set, Datum::Deferred(_)))
                    {
                        let is_empty = |sets: &[Datum<'ast, 'src>]| {
                            for set in sets {
                                if self.known_empty(set, span)? {
                                    return Ok(true);
                                }
                            }
                            Ok(false)
                        };
                        return Ok(is_empty(left)? && is_empty(right)?);
                    }
                }
                let actual = self.force(actual.clone(), span, depth)?;
                self.domain_matches(expected, &actual, span, depth)
            }
        }
    }

    pub(super) fn domain_matches(
        &mut self,
        expected: &Datum<'ast, 'src>,
        actual: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if matches!(expected, Datum::Symbolic { .. }) {
            return Ok(false);
        }
        if let Datum::Finite(expected) = expected {
            return self.evaluator.native.eq(expected, actual).at(span);
        }
        let actual_len = self
            .evaluator
            .native
            .enumerate(actual, Enumeration::Normalized)
            .at(span)?
            .len();
        let mut len = 0;
        let result = self.each(
            expected,
            Enumeration::Bindings,
            span,
            depth,
            &mut |run, key| {
                len += 1;
                if len > actual_len || !run.evaluator.native.contains(actual, &key).at(span)? {
                    Ok(Break(Value::bool(false)))
                } else {
                    Ok(Continue(()))
                }
            },
        )?;
        Ok(matches!(result, Continue(())) && len == actual_len)
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    /// Compute a small cached function in full, unless that is already under way.
    pub(crate) fn maybe_materialize_cached_fn(
        &mut self,
        slot: usize,
        datum: Datum<'ast, 'src>,
        effect_start: usize,
        span: Span,
        depth: usize,
    ) -> Datum<'ast, 'src> {
        if self.evaluator.effects.len() == effect_start
            && let Datum::Deferred(deferred) = &datum
            && let Deferred::Function(function) = deferred.as_ref()
            && function.small_finite_domain_len(64).is_some()
            // A recursive function reaches itself here; restarting would never finish.
            && !self.evaluator.materializing.contains(&slot)
        {
            let saved_remaining = self.remaining;
            self.evaluator.materializing.push(slot);
            let forced = self.force_function(function, span, depth);
            self.evaluator.materializing.pop();
            if let Ok(val) = forced
                && self.evaluator.effects.len() == effect_start
            {
                return Datum::Finite(val);
            }
            self.remaining = saved_remaining;
        }
        datum
    }
}

fn product_key(items: &[Value], span: Span) -> Result<Value> {
    match items {
        [item] => Ok(item.clone()),
        _ => Value::tuple(items.iter().cloned()).at(span),
    }
}
