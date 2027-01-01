use std::cmp::Ordering;
use std::sync::Arc;

use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, Span};
use diodor_values::{Enumeration, Kind, RecordLayout, Value, ValueError};

use crate::environment::{Datum, Environment, Scope, Target};
use crate::error::{At as _, Result};
use crate::sets::interval_len;
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run, View, WORK_CHECK_INTERVAL};

use super::Deferred;
use super::bindings::{bind_dimensions, bind_element};

/// A resumable enumeration of a set in the state pair that produced it.
#[derive(Clone)]
pub(crate) struct SetCursor<'ast, 'src> {
    state: CursorState<'ast, 'src>,
    order: Enumeration,
    span: Span,
    depth: usize,
    rank_record_bindings: bool,
    min_card: u32,
}

#[derive(Clone)]
enum CursorState<'ast, 'src> {
    Interval { next: Option<i32>, high: i32 },
    Explicit { values: Arc<[Value]>, next: usize },
    Unopened(Datum<'ast, 'src>),
    Product(ProductCursor<'ast, 'src>),
    Record(RecordCursor<'ast, 'src>),
    Map(Arc<Deferred<'ast, 'src>>, ProductCursor<'ast, 'src>),
    Filter(FilterCursor<'ast, 'src>),
    PowerSet(PowerSetCursor),
    Functions(FunctionCursor),
    Single(Option<Value>),
}

#[derive(Clone)]
struct PowerSetCursor {
    elements: Arc<[Value]>,
    next_mask: usize,
    limit: usize,
    min_card: u32,
}

impl PowerSetCursor {
    fn open<'ast, 'src>(
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        domain: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
        min_card: u32,
    ) -> Result<Self> {
        let domain = run.enumerable(domain.clone(), span, depth)?;
        let elements = run.elements(&domain, Enumeration::Normalized, span)?;
        let limit = u32::try_from(elements.len())
            .ok()
            .and_then(|n| 1_usize.checked_shl(n))
            .ok_or_else(|| EvalError::new(span, ErrorKind::WorkLimit))?;
        Ok(Self {
            elements: elements.collect(),
            next_mask: 0,
            limit,
            min_card,
        })
    }

    fn next(&mut self, run: &mut Run<'_, '_, '_, '_, '_>, span: Span) -> Result<Option<Value>> {
        while self.next_mask < self.limit {
            let mask = self.next_mask;
            self.next_mask += 1;
            let card = mask.count_ones();
            if card < self.min_card {
                continue;
            }
            run.spend(1, span)?;
            let mut subset = Vec::with_capacity(usize::try_from(card).unwrap_or(0));
            let mut bits = mask;
            while bits != 0 {
                let idx = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
                bits &= bits - 1;
                subset.push(self.elements[idx].clone());
            }
            return Ok(Some(Value::set(subset)));
        }
        Ok(None)
    }
}

#[derive(Clone)]
struct RecordCursor<'ast, 'src> {
    layout: std::result::Result<Arc<RecordLayout>, ValueError>,
    indices: Vec<usize>,
    rows: ProductCursor<'ast, 'src>,
}

fn emit_record_with_layout(layout: &RecordLayout, indices: &[usize], items: &[Value]) -> Value {
    const INLINE_REF_CAP: usize = 8;
    if indices.is_empty() {
        return Value::record_with_layout_refs(layout, &[]);
    }
    if indices.len() <= INLINE_REF_CAP {
        let mut refs = [&items[0]; INLINE_REF_CAP];
        for (slot, &i) in refs.iter_mut().zip(indices) {
            *slot = &items[i];
        }
        return Value::record_with_layout_refs(layout, &refs[..indices.len()]);
    }
    let values = indices.iter().map(|&i| items[i].clone()).collect();
    Value::record_with_layout(layout, values)
}

#[derive(Clone)]
struct FilterCursor<'ast, 'src> {
    domain: Box<SetCursor<'ast, 'src>>,
    binder: &'ast Binder<'src>,
    predicate: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    primed: bool,
}

impl<'ast, 'src> SetCursor<'ast, 'src> {
    pub(crate) fn new(
        run: &Run<'_, '_, '_, 'ast, 'src>,
        set: &Datum<'ast, 'src>,
        order: Enumeration,
        span: Span,
        depth: usize,
    ) -> Result<Self> {
        let state = match set {
            Datum::Finite(value)
                if order != Enumeration::Stored
                    && let Some((low, high)) = value.contiguous_int_bounds() =>
            {
                CursorState::Interval {
                    next: (low <= high).then_some(low),
                    high,
                }
            }
            Datum::Finite(value) if let Some((low, high)) = value.interval_bounds() => {
                CursorState::Interval {
                    next: (low <= high).then_some(low),
                    high,
                }
            }
            Datum::Deferred(set) if set.kind() == Kind::Set => {
                CursorState::Unopened(Datum::Deferred(Arc::clone(set)))
            }
            _ => {
                let ordered = run.elements(set, order, span)?;
                let mut values = Vec::new();
                // Keep one extra value so a pull past the allowance reports WorkLimit.
                for (i, value) in ordered.take(run.remaining.saturating_add(1)).enumerate() {
                    if i % WORK_CHECK_INTERVAL == 0 {
                        run.evaluator.check_deadline(span)?;
                    }
                    values.push(value);
                }
                CursorState::Explicit {
                    values: Arc::from(values),
                    next: 0,
                }
            }
        };
        Ok(Self {
            state,
            order,
            span,
            depth,
            rank_record_bindings: false,
            min_card: 0,
        })
    }

    pub(crate) const fn with_record_binding_order(mut self) -> Self {
        self.rank_record_bindings = true;
        self
    }

    pub(crate) const fn with_min_cardinality(mut self, min_card: u32) -> Self {
        self.min_card = min_card;
        self
    }

    pub(crate) fn is_empty(&self) -> bool {
        match &self.state {
            CursorState::Interval { next, .. } => next.is_none(),
            CursorState::Explicit { values, next } => *next == values.len(),
            CursorState::PowerSet(ps) => ps.next_mask >= ps.limit,
            CursorState::Single(value) => value.is_none(),
            _ => false,
        }
    }

    pub(crate) fn is_concrete_nonempty(&self) -> bool {
        match &self.state {
            CursorState::Interval { next, .. } => next.is_some(),
            CursorState::Explicit { values, next } => *next < values.len(),
            CursorState::PowerSet(ps) => ps.next_mask < ps.limit && ps.min_card == 0,
            CursorState::Single(value) => value.is_some(),
            _ => false,
        }
    }

    pub(crate) fn next(&mut self, run: &mut Run<'_, '_, '_, 'ast, 'src>) -> Result<Option<Value>> {
        let span = self.span;
        if self.is_empty() {
            return Ok(None);
        }
        if let CursorState::Unopened(set) = &self.state {
            self.state = match set {
                Datum::Deferred(set) if set.kind() == Kind::Set => self.open(run, set)?,
                _ => Self::new(run, set, self.order, span, self.depth)?.state,
            };
            if self.is_empty() {
                return Ok(None);
            }
        }
        let value = match &mut self.state {
            CursorState::Interval { next, high } => {
                let Some(current) = *next else {
                    return Ok(None);
                };
                run.spend(1, span)?;
                // TLC binding traversal wraps at MAX. Normalization uses a finite end.
                *next = if *high == i32::MAX && self.order == Enumeration::Bindings {
                    Some(current.wrapping_add(1))
                } else {
                    current.checked_add(1).filter(|value| value <= high)
                };
                Some(Value::int(current))
            }
            CursorState::Explicit { values, next } => {
                run.spend(1, span)?;
                let value = values[*next].clone();
                *next += 1;
                Some(value)
            }
            CursorState::Product(rows) => rows
                .next(run, |_, _| Ok(()))?
                .map(|items| Value::tuple(items.iter().cloned()).at(span))
                .transpose()?,
            CursorState::Record(record) => record
                .rows
                .next(run, |_, _| Ok(()))?
                .map(|items| {
                    let layout = record
                        .layout
                        .as_ref()
                        .map_err(|error| EvalError::new(span, error.clone()))?;
                    Ok(emit_record_with_layout(layout, &record.indices, items))
                })
                .transpose()?,
            CursorState::Map(set, rows) => {
                let Deferred::Map {
                    dimensions,
                    element,
                    scope,
                    primed,
                } = set.as_ref()
                else {
                    return Err(EvalError::new(
                        span,
                        ErrorKind::Unsupported("invalid mapped set cursor"),
                    ));
                };
                let Some(items) = rows.next(run, |_, _| Ok(()))? else {
                    return Ok(None);
                };
                let scope = bind_dimensions(scope, dimensions, items)?;
                Some(run.finite(
                    element,
                    View {
                        scope: Some(&scope),
                        inline: None,
                        primed: *primed,
                        depth: self.depth + 1,
                    },
                )?)
            }
            CursorState::Filter(filter) => filter.next(run, self.depth + 1)?,
            CursorState::PowerSet(ps) => ps.next(run, span)?,
            CursorState::Functions(functions) => functions.next(run, span)?,
            CursorState::Single(value) => value.take(),
            CursorState::Unopened(_) => {
                return Err(EvalError::new(
                    span,
                    ErrorKind::Unsupported("deferred set requires enumeration"),
                ));
            }
        };
        Ok(value)
    }

    fn open(
        &self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        set: &Arc<Deferred<'ast, 'src>>,
    ) -> Result<CursorState<'ast, 'src>> {
        let span = self.span;
        if self.depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let depth = self.depth + 1;
        let order = self.order;
        let cursor =
            |run: &Run<'_, '_, '_, 'ast, 'src>, domain| Self::new(run, domain, order, span, depth);
        let explicit = |run: &Run<'_, '_, '_, 'ast, 'src>, value: Value| {
            Ok(Self::new(run, &value.into(), order, span, depth)?.state)
        };
        Ok(match set.as_ref() {
            Deferred::Product(factors) => CursorState::Product(ProductCursor::from_domains(
                run,
                factors.iter().map(|domain| (domain, span)),
                order,
                depth,
                span,
                false,
            )?),
            Deferred::RecordSet(fields) => self.open_record(run, fields, depth)?,
            Deferred::FunctionSet { domain, range } => {
                let mut domain = cursor(run, domain)?;
                let mut keys = Vec::new();
                while let Some(key) = domain.next(run)? {
                    keys.push(key);
                }
                if keys.is_empty() {
                    CursorState::Single(Some(Value::function([]).at(span)?))
                } else {
                    CursorState::Functions(FunctionCursor::new(
                        run, keys, range, order, span, depth,
                    )?)
                }
            }
            Deferred::Filter {
                binder,
                domain,
                predicate,
                scope,
                primed,
                materialized,
            } => self.open_filter(
                run,
                (binder, domain, predicate, scope, *primed, materialized),
                depth,
            )?,
            Deferred::Map { dimensions, .. } => {
                if order == Enumeration::Normalized {
                    let values = run.force_set(set, span, depth)?;
                    return explicit(run, values);
                }
                let rows = ProductCursor::from_domains(
                    run,
                    dimensions.iter().map(|dim| (&dim.domain, dim.span)),
                    Enumeration::Bindings,
                    depth,
                    span,
                    true,
                )?;
                CursorState::Map(Arc::clone(set), rows)
            }
            Deferred::PowerSet(domain) => {
                if order == Enumeration::Bindings {
                    return Ok(CursorState::PowerSet(PowerSetCursor::open(
                        run,
                        domain,
                        span,
                        depth,
                        self.min_card,
                    )?));
                }
                let values = run.power_set(domain, span, depth)?;
                return explicit(run, values);
            }
            Deferred::SequenceSet(domain) => Self::open_sequence_set(run, domain, span)?,
            _ => {
                let made = Self::list_combined(run, set, span, depth)?;
                return Ok(cursor(run, &made)?.state);
            }
        })
    }

    /// List a set made from others that TLC does not list.
    fn list_combined(
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        set: &Deferred<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        match set {
            Deferred::BigUnion(sets) => {
                // Sets that TLC cannot sort hold elements that it cannot sort
                // either, so whatever reads the elements in order still fails.
                let sets = match run.sorted_sets(sets, span, depth) {
                    Err(error)
                        if matches!(
                            error.kind,
                            ErrorKind::DeadlineExceeded
                                | ErrorKind::Value(ValueError::SizeOverflow { .. })
                        ) =>
                    {
                        return Err(error);
                    }
                    sorted => sorted.unwrap_or_else(|_| sets.clone()),
                };
                Ok(run.union_evaluated_items(&sets, span, depth)?.into())
            }
            Deferred::Intersection(left, right) => {
                let (source, other) = if run.is_finite(left, span, depth)? {
                    (left, right)
                } else {
                    (right, left)
                };
                run.select_elements(OperatorKind::Intersect, source, other, span, depth)
            }
            Deferred::Difference(left, right) => {
                run.select_elements(OperatorKind::SetDifference, left, right, span, depth)
            }
            Deferred::Union(sets) => Ok(run.union_evaluated_items(sets, span, depth)?.into()),
            _ => Err(EvalError::new(
                span,
                ValueError::ExpectedSet { actual: set.kind() },
            )),
        }
    }

    fn open_sequence_set(
        run: &Run<'_, '_, '_, 'ast, 'src>,
        domain: &Datum<'ast, 'src>,
        span: Span,
    ) -> Result<CursorState<'ast, 'src>> {
        if run.known_empty(domain, span)? {
            return Ok(CursorState::Single(Some(Value::tuple([]).at(span)?)));
        }
        Err(EvalError::new(
            span,
            ErrorKind::Unsupported("enumeration of Seq"),
        ))
    }
    fn open_filter(
        &self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        (binder, domain, predicate, scope, primed, materialized): (
            &'ast Binder<'src>,
            &Datum<'ast, 'src>,
            &'ast Expr<'src>,
            &Scope<'ast, 'src>,
            bool,
            &std::sync::OnceLock<Value>,
        ),
        depth: usize,
    ) -> Result<CursorState<'ast, 'src>> {
        if let Some(values) = materialized.get() {
            return Ok(Self::new(run, &values.clone().into(), self.order, self.span, depth)?.state);
        }
        let mut domain_cursor = Self::new(run, domain, self.order, self.span, depth)?;
        if self.order == Enumeration::Bindings
            && let Binder::Names(names) = binder
            && let [name] = names.as_slice()
        {
            let min_card = powerset_min_card(predicate, name.text, run.context.environment, scope);
            if min_card > 0 {
                domain_cursor = domain_cursor.with_min_cardinality(min_card);
            }
        }
        let mut filter = FilterCursor {
            domain: Box::new(domain_cursor),
            binder,
            predicate,
            scope: scope.clone(),
            primed,
        };
        if self.order == Enumeration::Normalized {
            let mut accepted = Vec::new();
            while let Some(value) = filter.next(run, depth)? {
                accepted.push(value);
            }
            return Ok(Self::new(
                run,
                &Value::set(accepted).into(),
                self.order,
                self.span,
                depth,
            )?
            .state);
        }
        Ok(CursorState::Filter(filter))
    }

    fn open_record(
        &self,
        run: &Run<'_, '_, '_, 'ast, 'src>,
        fields: &[(&'src str, Datum<'ast, 'src>)],
        depth: usize,
    ) -> Result<CursorState<'ast, 'src>> {
        let span = self.span;
        let order = self.order;
        let ordered_fields;
        let fields = if order == Enumeration::Normalized {
            let name_set = Value::set(fields.iter().map(|(name, _)| Value::string(*name)));
            let ordered = run.evaluator.native.enumerate(&name_set, order).at(span)?;
            if ordered.len() != fields.len() {
                return Err(EvalError::new(
                    span,
                    ValueError::DuplicateDomainKey { kind: Kind::Record },
                ));
            }
            ordered_fields = ordered
                .map(|name| {
                    fields
                        .iter()
                        .find(|(field, _)| Some(*field) == name.as_str())
                        .expect("enumerated record field")
                        .clone()
                })
                .collect::<Vec<_>>();
            &ordered_fields
        } else {
            fields
        };
        let mut rows = ProductCursor::from_domains(
            run,
            fields.iter().map(|(_, domain)| (domain, span)),
            order,
            depth,
            span,
            false,
        )?;
        let mut indices = (0..fields.len()).collect::<Vec<_>>();
        // Reorder only concrete binding factors after validation in source order.
        // Lazy factors and wrapping intervals keep their original demand order.
        if self.rank_record_bindings
            && !rows.done
            && fields.len() > 1
            && fields.iter().all(|(_, domain)| {
                matches!(domain, Datum::Finite(value)
                    if !matches!(value.interval_bounds(), Some((_, i32::MAX))))
            })
            && let Some(factors) = self.record_binding_factors(run, fields)?
        {
            // Product order and record storage order are independent.
            rows.sources = factors.iter().map(|&i| rows.sources[i].clone()).collect();
            rows.cursors.clone_from(&rows.sources);
            for (i, field) in factors.into_iter().enumerate() {
                indices[field] = i;
            }
        }
        let layout = RecordLayout::new(fields.iter().map(|(name, _)| *name)).map(Arc::new);
        Ok(CursorState::Record(RecordCursor {
            layout,
            indices,
            rows,
        }))
    }

    fn record_binding_factors(
        &self,
        run: &Run<'_, '_, '_, 'ast, 'src>,
        fields: &[(&'src str, Datum<'ast, 'src>)],
    ) -> Result<Option<Vec<usize>>> {
        let mut ranked = Vec::with_capacity(fields.len());
        for (i, (name, _)) in fields.iter().enumerate() {
            let name = Value::string(*name);
            let mut at = ranked.len();
            for (_, other) in ranked.iter().rev() {
                match run.evaluator.native.compare(&name, other) {
                    Ok(Ordering::Less) => at -= 1,
                    Ok(Ordering::Greater) => break,
                    // Duplicate labels still fail in Value::record when a row is emitted.
                    Ok(Ordering::Equal) | Err(ValueError::MissingTextOrder) => return Ok(None),
                    Err(error) => return Err(EvalError::new(self.span, error)),
                }
            }
            ranked.insert(at, (i, name));
        }
        if ranked.iter().map(|(i, _)| *i).eq(0..fields.len()) {
            return Ok(None);
        }
        Ok(Some(ranked.into_iter().map(|(i, _)| i).collect()))
    }
}

impl<'ast, 'src> FilterCursor<'ast, 'src> {
    fn next(
        &mut self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        depth: usize,
    ) -> Result<Option<Value>> {
        let single_name = match self.binder {
            Binder::Names(names) => match names.as_slice() {
                [name] => Some(name.text),
                _ => None,
            },
            Binder::Tuple { .. } => None,
        };
        while let Some(item) = self.domain.next(run)? {
            let passes = if let Some(name) = single_name {
                let node = crate::InlineBinding::value(name, &item, None);
                run.boolean(
                    self.predicate,
                    View {
                        scope: Some(&self.scope),
                        inline: Some(&node),
                        primed: self.primed,
                        depth,
                    },
                )?
            } else {
                let scope = bind_element(&self.scope, self.binder, &item)?;
                run.boolean(
                    self.predicate,
                    View {
                        scope: Some(&scope),
                        inline: None,
                        primed: self.primed,
                        depth,
                    },
                )?
            };
            if passes {
                return Ok(Some(item));
            }
        }
        Ok(None)
    }
}

/// Extract a sound cardinality lower bound on `var_name` from the leading pure
/// conjunct of `predicate` (for pruning `SUBSET S` enumeration before allocating
/// `Value::set`). Returns `0` when no sound lower bound is known.
pub(crate) fn powerset_min_card(
    predicate: &Expr<'_>,
    var_name: &str,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> u32 {
    powerset_min_card_depth(predicate, var_name, env, scope, 0)
}

fn powerset_min_card_depth(
    mut expr: &Expr<'_>,
    var_name: &str,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
    depth: usize,
) -> u32 {
    if depth > 4 {
        return 0;
    }
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    match &expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => items.first().map_or(0, |first| {
            powerset_min_card_depth(&first.operand, var_name, env, scope, depth)
        }),
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator.kind {
            OperatorKind::And => powerset_min_card_depth(left, var_name, env, scope, depth),
            OperatorKind::NotEqual => u32::from(
                (is_var_ident(left, var_name) && is_empty_set_literal(right))
                    || (is_empty_set_literal(left) && is_var_ident(right, var_name)),
            ),
            OperatorKind::GreaterEqual | OperatorKind::Greater => card_bound_min(
                left,
                right,
                operator.kind == OperatorKind::Greater,
                var_name,
                env,
                scope,
            ),
            OperatorKind::LessEqual | OperatorKind::Less => card_bound_min(
                right,
                left,
                operator.kind == OperatorKind::Less,
                var_name,
                env,
                scope,
            ),
            OperatorKind::In if is_var_ident(left, var_name) => const_set_of_sets_min_card(right),
            _ => 0,
        },
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 1 && scope.lookup(name.text).is_none() => {
            powerset_call_min_card(name.text, Some(*slot), &arguments[0], var_name, env, depth)
        }
        ExprKind::Call { name, arguments }
            if arguments.len() == 1 && scope.lookup(name.text).is_none() =>
        {
            powerset_call_min_card(name.text, None, &arguments[0], var_name, env, depth)
        }
        _ => 0,
    }
}

fn card_bound_min(
    card_expr: &Expr<'_>,
    bound_expr: &Expr<'_>,
    strict: bool,
    var_name: &str,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> u32 {
    if is_cardinality_of(card_expr, var_name, env, scope)
        && let Some(k) = const_nonneg_int(bound_expr)
    {
        if strict { k.saturating_add(1) } else { k }
    } else {
        0
    }
}

fn powerset_call_min_card(
    op_name: &str,
    slot: Option<usize>,
    arg: &Expr<'_>,
    var_name: &str,
    env: &Environment<'_, '_>,
    depth: usize,
) -> u32 {
    let closure = if let Some(slot) = slot {
        env.global_slot(op_name, slot)
            .filter(|b| b.constant.is_none())
            .and_then(|b| b.operator.as_ref())
    } else if env.constant(op_name).is_none() {
        env.operator(op_name)
    } else {
        None
    };
    let Some(closure) = closure else {
        return 0;
    };
    let Target::Definition { parameters, body } = closure.target else {
        return 0;
    };
    if parameters.len() != 1 || !closure.scope.is_empty() {
        return 0;
    }
    let Some(crate::Parameter::Value(param_name)) = parameters.iter().next() else {
        return 0;
    };
    if is_var_ident(arg, var_name) {
        return powerset_min_card_depth(body, param_name, env, &closure.scope, depth + 1);
    }
    // For Op({e : v \in var}), skipping empty set `{}` (min_card = 1) never skips
    // any evaluation of `e`, so it is 100% error-preserving whenever Op({}) is FALSE.
    if let ExprKind::SetMap { bounds, .. } = &strip_groups_ref(arg).kind
        && let [bound] = bounds.as_slice()
        && is_var_ident(&bound.domain, var_name)
        && powerset_min_card_depth(body, param_name, env, &closure.scope, depth + 1) >= 1
    {
        return 1;
    }
    0
}

fn strip_groups_ref<'a, 'src>(mut expr: &'a Expr<'src>) -> &'a Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

fn is_var_ident(expr: &Expr<'_>, var_name: &str) -> bool {
    matches!(&strip_groups_ref(expr).kind, ExprKind::Identifier(n) if *n == var_name)
}

fn is_empty_set_literal(expr: &Expr<'_>) -> bool {
    matches!(&strip_groups_ref(expr).kind, ExprKind::Set(items) if items.is_empty())
}

fn const_nonneg_int(expr: &Expr<'_>) -> Option<u32> {
    match &strip_groups_ref(expr).kind {
        ExprKind::Int(n) => u32::try_from(*n).ok(),
        ExprKind::Integer(tok) => diodor_values::parse_integer_literal(tok)
            .ok()
            .and_then(|n| u32::try_from(n).ok()),
        _ => None,
    }
}

fn is_cardinality_of(
    expr: &Expr<'_>,
    var_name: &str,
    env: &Environment<'_, '_>,
    scope: &Scope<'_, '_>,
) -> bool {
    let (name, slot, args) = match &strip_groups_ref(expr).kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        _ => return false,
    };
    if args.len() != 1 || scope.lookup(name).is_some() || !is_var_ident(&args[0], var_name) {
        return false;
    }
    let op = if let Some(slot) = slot {
        env.global_slot(name, slot)
            .and_then(|b| b.operator.as_ref())
    } else {
        env.operator(name)
    };
    matches!(
        op.map(|c| c.target),
        Some(Target::Builtin(crate::builtins::Builtin::Cardinality))
    )
}

fn const_set_of_sets_min_card(expr: &Expr<'_>) -> u32 {
    let ExprKind::Set(items) = &strip_groups_ref(expr).kind else {
        return 0;
    };
    if items.is_empty() {
        return 0;
    }
    let mut min_len = u32::MAX;
    for item in items {
        let ExprKind::Set(inner) = &strip_groups_ref(item).kind else {
            return 0;
        };
        if inner.is_empty() {
            return 0;
        }
        // Distinctness of inner elements isn't guaranteed for arbitrary expressions,
        // so any non-empty inner set literal guarantees cardinality >= 1.
        min_len = min_len.min(1);
    }
    if min_len == u32::MAX { 0 } else { min_len }
}

/// Cartesian traversal with a resettable cursor for each factor.
#[derive(Clone)]
pub(crate) struct ProductCursor<'ast, 'src> {
    sources: Vec<SetCursor<'ast, 'src>>,
    cursors: Vec<SetCursor<'ast, 'src>>,
    items: Vec<Value>,
    // Binder lists advance the first dimension fastest. Tuple products use the last.
    first_fastest: bool,
    active: usize,
    done: bool,
}

impl<'ast, 'src> ProductCursor<'ast, 'src> {
    pub(super) fn from_domains<'v>(
        run: &Run<'_, '_, '_, 'ast, 'src>,
        domains: impl ExactSizeIterator<Item = (&'v Datum<'ast, 'src>, Span)>,
        order: Enumeration,
        depth: usize,
        span: Span,
        first_fastest: bool,
    ) -> Result<Self>
    where
        'ast: 'v,
        'src: 'v,
    {
        if domains.len() > MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        let mut sources = Vec::with_capacity(domains.len());
        for (domain, span) in domains {
            if run.known_empty(domain, span)? {
                let mut rows = Self::new(Vec::new(), first_fastest);
                rows.done = true;
                return Ok(rows);
            }
            sources.push(SetCursor {
                state: CursorState::Unopened(domain.clone()),
                order,
                depth,
                span,
                rank_record_bindings: false,
                min_card: 0,
            });
        }
        Ok(Self::new(sources, first_fastest))
    }

    pub(crate) fn new(sources: Vec<SetCursor<'ast, 'src>>, first_fastest: bool) -> Self {
        Self {
            cursors: sources.clone(),
            items: vec![Value::bool(false); sources.len()],
            done: sources.iter().any(SetCursor::is_empty),
            sources,
            first_fastest,
            active: 0,
        }
    }

    pub(crate) fn next(
        &mut self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        mut validate: impl FnMut(usize, &Value) -> Result<()>,
    ) -> Result<Option<&[Value]>> {
        if self.done {
            return Ok(None);
        }
        let len = self.sources.len();
        if len == 0 {
            self.done = true;
            return Ok(Some(&self.items));
        }
        while !self.done {
            let i = if self.first_fastest {
                len - 1 - self.active
            } else {
                self.active
            };
            if let Some(item) = self.cursors[i].next(run)? {
                validate(i, &item)?;
                self.items[i] = item;
                if self.active + 1 == len {
                    return Ok(Some(&self.items));
                }
                self.active += 1;
            } else {
                if self.active == 0 {
                    self.done = true;
                    return Ok(None);
                }
                self.cursors[i] = self.sources[i].clone();
                self.active -= 1;
            }
        }
        Ok(None)
    }
}

#[derive(Clone)]
struct FunctionCursor {
    keys: Vec<Value>,
    layout: Option<Arc<diodor_values::FunctionLayout>>,
    range: FunctionRange,
    size: usize,
    digits: Vec<usize>,
    done: bool,
}

#[derive(Clone)]
enum FunctionRange {
    Interval(i32),
    Explicit(Vec<Value>),
}

impl FunctionCursor {
    fn new<'ast, 'src>(
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        keys: Vec<Value>,
        range: &Datum<'ast, 'src>,
        order: Enumeration,
        span: Span,
        depth: usize,
    ) -> Result<Self> {
        let range = run.enumerable(range.clone(), span, depth)?;
        let (range, size) = match &range {
            Datum::Finite(value) if let Some((low, high)) = value.interval_bounds() => (
                FunctionRange::Interval(low),
                usize::try_from(interval_len(low, high))
                    .map_err(|_| EvalError::new(span, ErrorKind::WorkLimit))?,
            ),
            _ => {
                let values = run.elements(&range, order, span)?;
                let size = values.len();
                run.spend(size, span)?;
                (FunctionRange::Explicit(values.collect()), size)
            }
        };
        let layout = diodor_values::FunctionLayout::new(keys.clone())
            .ok()
            .map(Arc::new);
        Ok(Self {
            digits: vec![0; keys.len()],
            keys,
            layout,
            range,
            size,
            done: size == 0,
        })
    }

    fn range_value(&self, digit: usize) -> Value {
        match &self.range {
            FunctionRange::Interval(low) => {
                // An i32 interval has at most 2^32 distinct offsets.
                let [a, b, c, d, ..] = digit.to_le_bytes();
                Value::int(low.wrapping_add_unsigned(u32::from_le_bytes([a, b, c, d])))
            }
            FunctionRange::Explicit(values) => values[digit].clone(),
        }
    }

    fn next(&mut self, run: &mut Run<'_, '_, '_, '_, '_>, span: Span) -> Result<Option<Value>> {
        if self.done {
            return Ok(None);
        }
        run.spend(self.keys.len() + 1, span)?;
        let value = if let Some(layout) = &self.layout {
            let vals: Vec<Value> = self.digits.iter().map(|&d| self.range_value(d)).collect();
            Value::function_with_layout(layout, vals)
        } else {
            Value::function(
                self.keys
                    .iter()
                    .cloned()
                    .zip(self.digits.iter().map(|&d| self.range_value(d))),
            )
            .at(span)?
        };
        self.done = true;
        for digit in self.digits.iter_mut().rev() {
            *digit += 1;
            if *digit < self.size {
                self.done = false;
                break;
            }
            *digit = 0;
        }
        Ok(Some(value))
    }
}
