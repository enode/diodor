use std::ops::ControlFlow::{self, Break, Continue};

use diodor_syntax::{
    Binder, Bound, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span,
};
use diodor_values::{Enumeration, Kind, Value};

use crate::builtins::{Builtin, tuple_items};
use crate::environment::{Binding, Datum, Scope, Target};
use crate::error::Result;
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run, Startup, View, arity};

use super::{Deferred, ProductCursor, SetCursor};

impl crate::Evaluator<'_> {
    /// Enumerate finite binder tuples in the enclosing scope. Each resulting
    /// scope contains the concrete values bound by one tuple, including any
    /// destructured tuple patterns. No state or next frame is supplied.
    /// The instance limit also bounds the number of retained frames.
    ///
    /// # Errors
    ///
    /// Returns an error if a domain cannot be enumerated, an element cannot be
    /// bound to its pattern, or a work, depth, or instance limit is exceeded.
    pub fn binding_instances<'ast, 'src>(
        &mut self,
        bounds: &'ast [Bound<'src>],
        scope: &Scope<'ast, 'src>,
        environment: &crate::Environment<'ast, 'src>,
        span: Span,
        max_instances: usize,
    ) -> Result<Vec<Scope<'ast, 'src>>> {
        let empty = crate::ValueFrame::new();
        let mut run = self.run(crate::Context::new(environment, &empty));
        let dims = run.dimensions(bounds, View::default().in_scope(scope), span)?;
        for dim in &dims {
            // Validate every domain before taking the Cartesian product.
            // An empty earlier dimension must not conceal an infinite domain.
            if matches!(dim.domain, Datum::Symbolic { .. }) || dim.domain.kind() != Kind::Set {
                run.elements(&dim.domain, Enumeration::Bindings, dim.span)?;
            }
        }
        let mut instances = Vec::new();
        let _flow = run.each_dimension(&dims, 0, &mut |_, items| {
            if instances.len() == max_instances {
                return Err(EvalError::new(span, ErrorKind::WorkLimit));
            }
            instances.push(bind_dimensions(scope, &dims, items)?);
            Ok(Continue(()))
        })?;
        Ok(instances)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Dimension<'ast, 'src> {
    pattern: Pattern<'ast, 'src>,
    pub(super) domain: Datum<'ast, 'src>,
    pub(super) span: Span,
}

impl<'ast, 'src> Dimension<'ast, 'src> {
    pub(super) fn binds(&self, name: &str) -> bool {
        match &self.pattern {
            Pattern::Name(own) => *own == name,
            Pattern::Tuple(names, _) => names.iter().any(|own| own.text == name),
        }
    }

    /// Whether it takes each element apart, as in `<<a, b>> \in S`.
    pub(super) const fn is_tuple(&self) -> bool {
        matches!(self.pattern, Pattern::Tuple(..))
    }

    pub(super) const fn from_single_name(
        name: &'src str,
        domain: Datum<'ast, 'src>,
        span: Span,
    ) -> Self {
        Self {
            pattern: Pattern::Name(name),
            domain,
            span,
        }
    }

    pub(super) const fn single_name(&self) -> Option<&'src str> {
        match self.pattern {
            Pattern::Name(name) => Some(name),
            Pattern::Tuple(_, _) => None,
        }
    }
}

pub(super) fn concrete_startup_domain(dimensions: &[Dimension<'_, '_>]) -> bool {
    matches!(dimensions, [dimension] if matches!(&dimension.domain, Datum::Finite(value)
        if value.kind() == Kind::Set && value.interval_bounds().is_none_or(|(_, high)| high != i32::MAX)))
}

#[derive(Clone, Copy, Debug)]
enum Pattern<'ast, 'src> {
    Name(&'src str),
    Tuple(&'ast [diodor_syntax::Name<'src>], Span),
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(super) fn dimensions(
        &mut self,
        bounds: &'ast [Bound<'src>],
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Vec<Dimension<'ast, 'src>>> {
        let mut dimensions = Vec::new();
        for bound in bounds {
            // A domain expression is evaluated once in the enclosing scope.
            // Names grouped on its left are separate Cartesian dimensions.
            let domain = self.eval(&bound.domain, view)?;
            dimensions.extend(patterns(&bound.binder).map(|pattern| Dimension {
                pattern,
                domain: domain.clone(),
                span: bound.domain.span,
            }));
        }
        if dimensions.len() > MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        Ok(dimensions)
    }

    pub(crate) fn map_set(
        &mut self,
        bounds: &'ast [Bound<'src>],
        element: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let dimensions = self.dimensions(bounds, view, element.span)?;
        // At startup an order-sensitive map over an unbuilt domain is declined
        // by the operator that inspects it.
        let lazy = self.evaluator.startup.is_some()
            && !(self.evaluator.startup == Some(Startup::Tokens)
                && concrete_startup_domain(&dimensions));
        let map = Deferred::Map {
            dimensions,
            element,
            scope: view.materialize_scope(),
            primed: view.primed,
        };
        if lazy {
            return Ok(map.into());
        }
        // TLC evaluates every image before the enclosing operator can inspect
        // the set. Two images can be equal, and only the finished set visits
        // each distinct value once.
        self.force_set(&std::sync::Arc::new(map), element.span, view.depth)
            .map(Datum::Finite)
    }

    pub(crate) fn comprehend(
        &mut self,
        operation: crate::Bounded,
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        use crate::Bounded::{Exists, ForAll};
        if let [bound] = bounds
            && let Binder::Names(names) = &bound.binder
            && let [name] = names.as_slice()
        {
            let domain = self.eval(&bound.domain, view)?;
            if let Some(items) =
                self.try_cached_deferred_enum(&domain, bound.domain.span, view.depth)?
            {
                for item in items.iter() {
                    self.spend(1, bound.domain.span)?;
                    let node = crate::InlineBinding::value(name.text, item, view.inline);
                    let passes = self.boolean(body, view.push_inline(&node))?;
                    match operation {
                        Exists if passes => return Ok(Value::bool(true)),
                        ForAll if !passes => return Ok(Value::bool(false)),
                        _ => {}
                    }
                }
                return Ok(Value::bool(operation == ForAll));
            }
            let mut cursor = SetCursor::new(
                self,
                &domain,
                Enumeration::Bindings,
                bound.domain.span,
                view.depth,
            )?;
            while let Some(item) = cursor.next(self)? {
                let node = crate::InlineBinding::value(name.text, &item, view.inline);
                let passes = self.boolean(body, view.push_inline(&node))?;
                match operation {
                    Exists if passes => return Ok(Value::bool(true)),
                    ForAll if !passes => return Ok(Value::bool(false)),
                    _ => {}
                }
            }
            return Ok(Value::bool(operation == ForAll));
        }
        let dims = self.dimensions(bounds, view, span)?;
        let outer = view.materialize_scope();
        let result = self.each_dimension(&dims, view.depth, &mut |run, items| {
            let scope = bind_dimensions(&outer, &dims, items)?;
            let view = view.in_scope(&scope);
            match operation {
                Exists if run.boolean(body, view)? => return Ok(Break(Value::bool(true))),
                ForAll if !run.boolean(body, view)? => return Ok(Break(Value::bool(false))),
                _ => {}
            }
            Ok(Continue(()))
        })?;
        Ok(match result {
            Break(value) => value,
            Continue(()) => Value::bool(operation == ForAll),
        })
    }

    fn try_cached_deferred_enum(
        &mut self,
        domain: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Option<std::sync::Arc<[Value]>>> {
        if self.evaluator.startup.is_some() {
            return Ok(None);
        }
        let Datum::Deferred(set) = domain else {
            return Ok(None);
        };
        let key = match set.as_ref() {
            Deferred::FunctionSet {
                domain: Datum::Finite(dom),
                range: Datum::Finite(rng),
            } if dom.kind() == Kind::Set && rng.kind() == Kind::Set => (None, Some(dom), rng),
            Deferred::RecordSet(fields) if fields.len() == 1 => {
                let (field, fdom) = &fields[0];
                match fdom {
                    Datum::Finite(rng) if rng.kind() == Kind::Set => (Some(*field), None, rng),
                    Datum::Deferred(inner) => match inner.as_ref() {
                        Deferred::FunctionSet {
                            domain: Datum::Finite(dom),
                            range: Datum::Finite(rng),
                        } if dom.kind() == Kind::Set && rng.kind() == Kind::Set => {
                            (Some(*field), Some(dom), rng)
                        }
                        _ => return Ok(None),
                    },
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        };
        let (field, dom, rng) = key;
        if let Some(items) = crate::relation::direct_cache::lookup_deferred_enum(field, dom, rng) {
            return Ok(Some(items));
        }
        let card = self.cardinality(domain, span, depth)?;
        if !(0..=256).contains(&card) {
            return Ok(None);
        }
        let effect_start = self.evaluator.effects.len();
        let mut cursor = SetCursor::new(self, domain, Enumeration::Bindings, span, depth)?;
        let mut items = Vec::with_capacity(usize::try_from(card).unwrap_or(0));
        while let Some(item) = cursor.next(self)? {
            items.push(item);
        }
        let arc: std::sync::Arc<[Value]> = items.into();
        if self.evaluator.effects.len() == effect_start {
            crate::relation::direct_cache::store_deferred_enum(
                field,
                dom,
                rng,
                std::sync::Arc::clone(&arc),
            );
        }
        Ok(Some(arc))
    }

    pub(crate) fn choose(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        if self.evaluator.startup.is_none()
            && let Some(result) =
                self.try_choose_bijection(binder, domain, predicate, view, span)?
        {
            return Ok(result);
        }
        let set = self.eval(domain, view)?;
        if self.evaluator.startup.is_none()
            && let Some(result) =
                self.try_choose_extremum(binder, domain, predicate, &set, view, span)
        {
            return result;
        }
        let outer = view.materialize_scope();
        let result = if let Binder::Names(names) = binder
            && let [name] = names.as_slice()
        {
            self.each(
                &set,
                Enumeration::Normalized,
                domain.span,
                view.depth,
                &mut |run, item| {
                    let node = crate::InlineBinding::value(name.text, &item, None);
                    if run.boolean(predicate, view.with_inline_node(&outer, &node))? {
                        Ok(Break(item))
                    } else {
                        Ok(Continue(()))
                    }
                },
            )?
        } else {
            self.each(
                &set,
                Enumeration::Normalized,
                domain.span,
                view.depth,
                &mut |run, item| {
                    let scope = bind_element(&outer, binder, &item)?;
                    if run.boolean(predicate, view.in_scope(&scope))? {
                        Ok(Break(item))
                    } else {
                        Ok(Continue(()))
                    }
                },
            )?
        };
        match result {
            Break(value) => Ok(value),
            Continue(()) => Err(EvalError::new(span, ErrorKind::EmptyChoice)),
        }
    }

    fn try_choose_extremum(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        set: &Datum<'ast, 'src>,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Option<Result<Value>> {
        let mode = match_extremum_choose(binder, domain, predicate)?;
        match set {
            Datum::Finite(value) => self.scan_finite_extremum(value, mode, span),
            Datum::Deferred(deferred) => match deferred.as_ref() {
                Deferred::Map {
                    dimensions,
                    element,
                    scope,
                    primed,
                } => self.scan_map_extremum(
                    (dimensions, element),
                    (scope, *primed),
                    mode,
                    view.depth,
                    span,
                ),
                _ => None,
            },
            Datum::Symbolic { .. } => None,
        }
    }

    fn scan_finite_extremum(
        &mut self,
        value: &Value,
        mode: Extremum,
        span: Span,
    ) -> Option<Result<Value>> {
        if let Some((low, high)) = value.interval_bounds() {
            if high < low {
                return Some(Err(EvalError::new(span, ErrorKind::EmptyChoice)));
            }
            if let Err(err) = self.spend(1, span) {
                return Some(Err(err));
            }
            let chosen = match mode {
                Extremum::Max => high,
                Extremum::Min => low,
            };
            return Some(Ok(Value::int(chosen)));
        }
        if value.kind() != Kind::Set {
            return None;
        }
        let elements = self
            .evaluator
            .native
            .enumerate(value, Enumeration::Stored)
            .ok()?;
        let mut best: Option<i32> = None;
        for item in elements {
            if let Err(err) = self.spend(1, span) {
                return Some(Err(err));
            }
            let num = item.as_int()?;
            best = Some(match best {
                Some(cur) => mode.pick(cur, num),
                None => num,
            });
        }
        Some(
            best.map(Value::int)
                .ok_or_else(|| EvalError::new(span, ErrorKind::EmptyChoice)),
        )
    }

    fn scan_map_extremum(
        &mut self,
        (dimensions, element): (&[Dimension<'ast, 'src>], &'ast Expr<'src>),
        (scope, primed): (&Scope<'ast, 'src>, bool),
        mode: Extremum,
        depth: usize,
        span: Span,
    ) -> Option<Result<Value>> {
        let [dim] = dimensions else {
            return None;
        };
        let Pattern::Name(var_name) = dim.pattern else {
            return None;
        };
        if !expr_is_pure_simple(element) {
            return None;
        }
        let field_proj = match_var_field_projection(element, var_name);
        let mut cursor = SetCursor::new(
            self,
            &dim.domain,
            Enumeration::Bindings,
            dim.span,
            depth.saturating_add(1),
        )
        .ok()?;
        let mut best: Option<i32> = None;
        while let Some(item) = cursor.next(self).ok()? {
            if let Err(err) = self.spend(1, span) {
                return Some(Err(err));
            }
            let num = if let Some(field_name) = field_proj {
                self.evaluator
                    .native
                    .field(&item, field_name)
                    .ok()?
                    .as_int()?
            } else {
                let item_scope = scope.extend_one(var_name, Binding::Value(item));
                let item_view = View {
                    scope: Some(&item_scope),
                    inline: None,
                    primed,
                    depth: depth.saturating_add(1),
                };
                self.finite(element, item_view).ok()?.as_int()?
            };
            best = Some(match best {
                Some(cur) => mode.pick(cur, num),
                None => num,
            });
        }
        Some(
            best.map(Value::int)
                .ok_or_else(|| EvalError::new(span, ErrorKind::EmptyChoice)),
        )
    }

    fn try_choose_bijection(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Option<Value>> {
        let Some(range_expr) = match_bijection_choose(binder, domain, predicate) else {
            return Ok(None);
        };
        if !self.is_standard_builtin("Cardinality", |b| matches!(b, Builtin::Cardinality), view)
            || !self.is_standard_builtin("Len", |b| matches!(b, Builtin::Len), view)
        {
            return Ok(None);
        }
        let Datum::Finite(set_val) = self.eval(range_expr, view)? else {
            return Ok(None);
        };
        if set_val.kind() != Kind::Set {
            return Ok(None);
        }
        let Ok(elements) = self
            .evaluator
            .native
            .enumerate(&set_val, Enumeration::Normalized)
        else {
            return Ok(None);
        };
        let sorted: Vec<Value> = elements.collect();
        if sorted.len() == 1 && self.evaluator.native.eq(&sorted[0], &sorted[0]).is_err() {
            return Ok(None);
        }
        let Ok(n) = i32::try_from(sorted.len()) else {
            return Ok(None);
        };
        self.spend(sorted.len() + 1, span)?;
        let entries = (1..=n).zip(sorted).map(|(i, v)| (Value::int(i), v));
        let Ok(func) = Value::function(entries) else {
            return Ok(None);
        };
        Ok(Some(func))
    }

    fn is_standard_builtin(
        &self,
        name: &str,
        expected: impl FnOnce(Builtin) -> bool,
        view: View<'_, 'ast, 'src>,
    ) -> bool {
        if view.has_local(name) {
            return false;
        }
        matches!(
            self.context.environment.operator(name).map(|op| op.target),
            Some(Target::Builtin(builtin)) if expected(builtin)
        )
    }

    pub(crate) fn each(
        &mut self,
        set: &Datum<'ast, 'src>,
        order: Enumeration,
        span: Span,
        depth: usize,
        visit: &mut Visitor<'_, Self, Value>,
    ) -> Result<ControlFlow<Value>> {
        let mut cursor = SetCursor::new(self, set, order, span, depth)?;
        while let Some(item) = cursor.next(self)? {
            if let Break(value) = visit(self, item)? {
                return Ok(Break(value));
            }
        }
        Ok(Continue(()))
    }

    // Quantifiers, mapped sets, and function parameters all advance the first
    // declared dimension fastest. Bind the resulting items in source order.
    pub(super) fn each_dimension(
        &mut self,
        dimensions: &[Dimension<'ast, 'src>],
        depth: usize,
        visit: &mut ProductVisitor<'_, Self>,
    ) -> Result<ControlFlow<Value>> {
        let Some(first) = dimensions.first() else {
            return visit(self, &[]);
        };
        let mut rows = ProductCursor::from_domains(
            self,
            dimensions.iter().map(|dim| (&dim.domain, dim.span)),
            Enumeration::Bindings,
            depth,
            first.span,
            true,
        )?;
        while let Some(items) = rows.next(self, |_, _| Ok(()))? {
            if let Break(value) = visit(self, items)? {
                return Ok(Break(value));
            }
        }
        Ok(Continue(()))
    }
}

type ProductVisitor<'a, Run> = dyn FnMut(&mut Run, &[Value]) -> Result<ControlFlow<Value>> + 'a;
pub(super) type Visitor<'a, Run, Item> =
    dyn FnMut(&mut Run, Item) -> Result<ControlFlow<Value>> + 'a;

pub(super) fn bind_dimensions<'ast, 'src>(
    scope: &Scope<'ast, 'src>,
    dimensions: &[Dimension<'ast, 'src>],
    items: &[Value],
) -> Result<Scope<'ast, 'src>> {
    if let ([dimension], [item]) = (dimensions, items)
        && let Pattern::Name(name) = dimension.pattern
    {
        return Ok(scope.extend_one(name, Binding::Value(item.clone())));
    }
    let mut bindings = Vec::new();
    for (dimension, item) in dimensions.iter().zip(items) {
        dimension.pattern.bind(item, &mut bindings)?;
    }
    Ok(scope.extend(bindings))
}

fn patterns<'ast, 'src>(binder: &'ast Binder<'src>) -> impl Iterator<Item = Pattern<'ast, 'src>> {
    let (names, tuple) = match binder {
        Binder::Names(names) => (names.as_slice(), None),
        Binder::Tuple { names, span } => (&[][..], Some(Pattern::Tuple(names, *span))),
    };
    names
        .iter()
        .map(|name| Pattern::Name(name.text))
        .chain(tuple)
}

pub(super) fn bind_element<'ast, 'src>(
    outer: &Scope<'ast, 'src>,
    binder: &'ast Binder<'src>,
    value: &Value,
) -> Result<Scope<'ast, 'src>> {
    if let Binder::Names(names) = binder
        && let [name] = names.as_slice()
    {
        return Ok(outer.extend_one(name.text, Binding::Value(value.clone())));
    }
    let mut bindings = Vec::new();
    for pattern in patterns(binder) {
        pattern.bind(value, &mut bindings)?;
    }
    Ok(outer.extend(bindings))
}

impl<'ast, 'src> Pattern<'ast, 'src> {
    fn bind(
        self,
        value: &Value,
        bindings: &mut Vec<(&'src str, Binding<'ast, 'src>)>,
    ) -> Result<()> {
        match self {
            Self::Name(name) => bindings.push((name, Binding::Value(value.clone()))),
            Self::Tuple(names, span) => {
                let items = tuple_items(value, span)?;
                arity(names.len(), items.len(), span)?;
                bindings.extend(
                    names
                        .iter()
                        .zip(items.iter())
                        .map(|(name, item)| (name.text, Binding::Value(item.clone()))),
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Extremum {
    Max,
    Min,
}

impl Extremum {
    const fn pick(self, current: i32, candidate: i32) -> i32 {
        match self {
            Self::Max => {
                if candidate > current {
                    candidate
                } else {
                    current
                }
            }
            Self::Min => {
                if candidate < current {
                    candidate
                } else {
                    current
                }
            }
        }
    }
}

fn strip_groups<'ast, 'src>(mut expr: &'ast Expr<'src>) -> &'ast Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

const fn single_binder_name<'src>(binder: &Binder<'src>) -> Option<&'src str> {
    let Binder::Names(names) = binder else {
        return None;
    };
    let [name] = names.as_slice() else {
        return None;
    };
    Some(name.text)
}

fn same_simple_ref(left: &Expr<'_>, right: &Expr<'_>, shadowed: &str) -> bool {
    match (&strip_groups(left).kind, &strip_groups(right).kind) {
        (ExprKind::Identifier(a), ExprKind::Identifier(b)) => a == b && *a != shadowed,
        (ExprKind::StateRead { name: a, slot: sa }, ExprKind::StateRead { name: b, slot: sb }) => {
            a == b && sa == sb && *a != shadowed
        }
        (
            ExprKind::GlobalRead { name: a, slot: sa },
            ExprKind::GlobalRead { name: b, slot: sb },
        ) => a == b && sa == sb && *a != shadowed,
        (ExprKind::ConstSlot { slot: sa, .. }, ExprKind::ConstSlot { slot: sb, .. }) => sa == sb,
        (
            ExprKind::Field {
                target: t1,
                field: f1,
            },
            ExprKind::Field {
                target: t2,
                field: f2,
            },
        ) => f1.text == f2.text && same_simple_ref(t1, t2, shadowed),
        _ => false,
    }
}

fn match_extremum_choose(
    binder: &Binder<'_>,
    domain: &Expr<'_>,
    predicate: &Expr<'_>,
) -> Option<Extremum> {
    let m_name = single_binder_name(binder)?;
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_groups(predicate).kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let x_name = single_binder_name(&bound.binder)?;
    if x_name == m_name || !same_simple_ref(domain, &bound.domain, m_name) {
        return None;
    }
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(body).kind
    else {
        return None;
    };
    let (ExprKind::Identifier(lhs), ExprKind::Identifier(rhs)) =
        (&strip_groups(left).kind, &strip_groups(right).kind)
    else {
        return None;
    };
    match (operator.kind, *lhs, *rhs) {
        (OperatorKind::LessEqual, a, b) if a == x_name && b == m_name => Some(Extremum::Max),
        (OperatorKind::GreaterEqual, a, b) if a == m_name && b == x_name => Some(Extremum::Max),
        (OperatorKind::GreaterEqual, a, b) if a == x_name && b == m_name => Some(Extremum::Min),
        (OperatorKind::LessEqual, a, b) if a == m_name && b == x_name => Some(Extremum::Min),
        _ => None,
    }
}

fn match_var_field_projection<'src>(expr: &Expr<'src>, var_name: &str) -> Option<&'src str> {
    let ExprKind::Field { target, field } = &strip_groups(expr).kind else {
        return None;
    };
    matches!(&strip_groups(target).kind, ExprKind::Identifier(name) if *name == var_name)
        .then_some(field.text)
}

fn expr_is_pure_simple(expr: &Expr<'_>) -> bool {
    match &strip_groups(expr).kind {
        ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Field { target, .. } => expr_is_pure_simple(target),
        ExprKind::Index { target, arguments } => {
            expr_is_pure_simple(target) && arguments.iter().all(expr_is_pure_simple)
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Minus => {
            expr_is_pure_simple(operand)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if matches!(
            operator.kind,
            OperatorKind::Plus | OperatorKind::Minus | OperatorKind::Times
        ) =>
        {
            expr_is_pure_simple(left) && expr_is_pure_simple(right)
        }
        _ => false,
    }
}

fn is_int_one(expr: &Expr<'_>) -> bool {
    matches!(
        &strip_groups(expr).kind,
        ExprKind::Int(1) | ExprKind::Integer("1")
    )
}

fn match_unary_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    expected_name: &str,
) -> Option<&'ast Expr<'src>> {
    match &strip_groups(expr).kind {
        ExprKind::Call { name, arguments }
        | ExprKind::GlobalCall {
            name, arguments, ..
        } if name.text == expected_name => {
            let [arg] = arguments.as_slice() else {
                return None;
            };
            Some(arg)
        }
        _ => None,
    }
}

fn is_one_to_len_or_card(expr: &Expr<'_>, q_name: &str, range_expr: &Expr<'_>) -> bool {
    if let ExprKind::Prefix { operator, operand } = &strip_groups(expr).kind
        && operator.kind == OperatorKind::Domain
        && matches!(&strip_groups(operand).kind, ExprKind::Identifier(n) if *n == q_name)
    {
        return true;
    }
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(expr).kind
    else {
        return false;
    };
    if operator.kind != OperatorKind::Range || !is_int_one(left) {
        return false;
    }
    if let Some(arg) = match_unary_call(right, "Len") {
        return matches!(&strip_groups(arg).kind, ExprKind::Identifier(n) if *n == q_name);
    }
    if let Some(arg) = match_unary_call(right, "Cardinality") {
        return same_simple_ref(arg, range_expr, q_name);
    }
    false
}

fn is_len_eq_card(left: &Expr<'_>, right: &Expr<'_>, q_name: &str, range_expr: &Expr<'_>) -> bool {
    let check = |a: &Expr<'_>, b: &Expr<'_>| {
        match_unary_call(a, "Len").is_some_and(
            |arg| matches!(&strip_groups(arg).kind, ExprKind::Identifier(n) if *n == q_name),
        ) && match_unary_call(b, "Cardinality")
            .is_some_and(|arg| same_simple_ref(arg, range_expr, q_name))
    };
    check(left, right) || check(right, left)
}

fn is_image_eq_range(
    left: &Expr<'_>,
    right: &Expr<'_>,
    q_name: &str,
    range_expr: &Expr<'_>,
) -> bool {
    let check = |map_expr: &Expr<'_>, set_expr: &Expr<'_>| {
        if !same_simple_ref(set_expr, range_expr, q_name) {
            return false;
        }
        let ExprKind::SetMap { element, bounds } = &strip_groups(map_expr).kind else {
            return false;
        };
        let [bound] = bounds.as_slice() else {
            return false;
        };
        let Some(i_name) = single_binder_name(&bound.binder) else {
            return false;
        };
        if i_name == q_name || !is_one_to_len_or_card(&bound.domain, q_name, range_expr) {
            return false;
        }
        let ExprKind::Index { target, arguments } = &strip_groups(element).kind else {
            return false;
        };
        let [arg] = arguments.as_slice() else {
            return false;
        };
        matches!(&strip_groups(target).kind, ExprKind::Identifier(n) if *n == q_name)
            && matches!(&strip_groups(arg).kind, ExprKind::Identifier(n) if *n == i_name)
    };
    check(left, right) || check(right, left)
}

fn collect_conjuncts<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            collect_conjuncts(left, out);
            collect_conjuncts(right, out);
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => {
            for item in items {
                collect_conjuncts(&item.operand, out);
            }
        }
        _ => out.push(expr),
    }
}

fn match_bijection_choose<'ast, 'src>(
    binder: &Binder<'src>,
    domain: &'ast Expr<'src>,
    predicate: &'ast Expr<'src>,
) -> Option<&'ast Expr<'src>> {
    let q_name = single_binder_name(binder)?;
    let ExprKind::FunctionSet {
        domain: dom_expr,
        range: range_expr,
    } = &strip_groups(domain).kind
    else {
        return None;
    };
    if !same_simple_ref(range_expr, range_expr, q_name) {
        return None;
    }
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(dom_expr).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Range || !is_int_one(left) {
        return None;
    }
    let card_arg = match_unary_call(right, "Cardinality")?;
    if !same_simple_ref(card_arg, range_expr, q_name) {
        return None;
    }
    let mut conjuncts = Vec::new();
    collect_conjuncts(predicate, &mut conjuncts);
    let mut saw_image = false;
    for conjunct in conjuncts {
        let ExprKind::Binary {
            left: c_left,
            operator: c_op,
            right: c_right,
        } = &strip_groups(conjunct).kind
        else {
            return None;
        };
        if c_op.kind != OperatorKind::Equal {
            return None;
        }
        if is_image_eq_range(c_left, c_right, q_name, range_expr) {
            saw_image = true;
        } else if !is_len_eq_card(c_left, c_right, q_name, range_expr) {
            return None;
        }
    }
    saw_image.then_some(range_expr)
}

#[cfg(test)]
mod choose_fast_tests {
    use diodor_syntax::parse_expression;
    use diodor_values::{Native, TextOrder, ValueError};

    use crate::{Context, Environment, ErrorKind, Evaluator, StandardModule, ValueFrame};

    fn eval_fmt(source: &str, native: Native<'_>) -> String {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::FiniteSets)
            .with_standard(StandardModule::Sequences);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut evaluator = Evaluator::new(native);
        let Ok(expr) = parse_expression(source) else {
            panic!("parse failed: {source}");
        };
        let Ok(value) = evaluator.evaluate(&expr, context) else {
            panic!("eval failed: {source}");
        };
        let Ok(formatted) = native.format(&value) else {
            panic!("format failed");
        };
        formatted
    }

    fn eval_err(source: &str) -> ErrorKind {
        let env = Environment::default()
            .with_standard(StandardModule::Naturals)
            .with_standard(StandardModule::FiniteSets)
            .with_standard(StandardModule::Sequences);
        let state = ValueFrame::new();
        let context = Context::new(&env, &state);
        let mut evaluator = Evaluator::new(Native::utf16());
        let Ok(expr) = parse_expression(source) else {
            panic!("parse failed: {source}");
        };
        match evaluator.evaluate(&expr, context) {
            Ok(_) => panic!("expected error for: {source}"),
            Err(err) => err.kind,
        }
    }

    #[test]
    fn choose_extremum_fused_map_and_error_parity() {
        let native = Native::utf16();
        assert_eq!(
            eval_fmt(
                r"LET Max(S) == CHOOSE m \in S : \A x \in S : x <= m
                   IN Max({e.at : e \in {[at |-> 3], [at |-> 9], [at |-> 1]}})",
                native
            ),
            "9"
        );
        assert_eq!(
            eval_fmt(
                r"LET Min(S) == CHOOSE m \in S : \A x \in S : x >= m
                   IN Min({e.at : e \in {[at |-> 3], [at |-> 9], [at |-> 1]}})",
                native
            ),
            "1"
        );
        assert_eq!(
            eval_fmt(
                r"LET Max(S) == CHOOSE m \in S : \A x \in S : x <= m
                   IN Max(2..10)",
                native
            ),
            "10"
        );
        assert!(matches!(
            eval_err(
                r"LET Max(S) == CHOOSE m \in S : \A x \in S : x <= m
                   IN Max({})"
            ),
            ErrorKind::EmptyChoice
        ));
        assert!(matches!(
            eval_err(
                r#"LET Max(S) == CHOOSE m \in S : \A x \in S : x <= m
                   IN Max({1, "a"})"#
            ),
            ErrorKind::Value(ValueError::Incompatible { .. })
        ));
        assert!(matches!(
            eval_err(
                r#"LET Max(S) == CHOOSE m \in S : \A x \in S : x <= m
                   IN Max({"a"})"#
            ),
            ErrorKind::Type {
                expected: diodor_values::Kind::Int,
                ..
            }
        ));
    }

    #[test]
    fn choose_bijection_matches_tlc_normalized_order_and_errors() {
        let order = TextOrder::from_interned(["b", "a", "c"]);
        let native = Native::interned(&order);
        assert_eq!(
            eval_fmt(
                r#"LET S == {"c", "a", "b"}
                   IN CHOOSE q \in [1..Cardinality(S) -> S] :
                        Len(q) = Cardinality(S) /\ {q[i] : i \in 1..Len(q)} = S"#,
                native
            ),
            "<<\"b\", \"a\", \"c\">>"
        );
        assert_eq!(
            eval_fmt(
                r"LET S == {}
                   IN CHOOSE q \in [1..Cardinality(S) -> S] :
                        Len(q) = Cardinality(S) /\ {q[i] : i \in 1..Len(q)} = S",
                native
            ),
            "<< >>"
        );
        assert_eq!(
            eval_fmt(
                r"LET S == {42}
                   IN CHOOSE q \in [1..Cardinality(S) -> S] :
                        Len(q) = Cardinality(S) /\ {q[i] : i \in 1..Len(q)} = S",
                native
            ),
            "<<42>>"
        );
        // Incomparable elements must still raise exact TLC error via fallback.
        assert!(matches!(
            eval_err(
                r#"LET S == {1, "a"}
                   IN CHOOSE q \in [1..Cardinality(S) -> S] :
                        Len(q) = Cardinality(S) /\ {q[i] : i \in 1..Len(q)} = S"#
            ),
            ErrorKind::Value(ValueError::Incompatible { .. })
        ));
        assert!(matches!(
            eval_err(
                r#"LET S == {{1, "a"}}
                   IN CHOOSE q \in [1..Cardinality(S) -> S] :
                        Len(q) = Cardinality(S) /\ {q[i] : i \in 1..Len(q)} = S"#
            ),
            ErrorKind::Value(ValueError::Incompatible { .. })
        ));
    }
}
