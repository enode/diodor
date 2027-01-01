use std::ops::ControlFlow;

use diodor_syntax::{Binder, Bound, Expr, ExprKind, OperatorKind, Span};
use diodor_values::{Enumeration, Value};

use super::super::enumeration::Pattern;
use super::super::{Candidate, Effect, Event};
use super::{
    Alternatives, Goal, Halt, Mode, Peeled, ProductAlternatives, SearchResult, Site, Solver, Walk,
};
use crate::compounds::{Deferred, ProductCursor, SetCursor};
use crate::environment::{Binding, Datum, Scope, Target};
use crate::error::{At as _, Result as EvalResult};
use crate::operators::Lookup;
use crate::{BindingCacheSlot, Context, ErrorKind, EvalError, MAX_DEPTH, Run, ValueFrame, View};

impl<'ast, 'src, B> Solver<'_, '_, '_, 'ast, 'src, B> {
    pub(super) fn state_reference(
        &mut self,
        expression: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> EvalResult<(Option<&'src str>, Option<usize>, bool)> {
        let Peeled {
            expr,
            scope,
            primed,
            ..
        } = self.peel(expression, scope, depth, None)?;
        let environment = self.context.environment;
        let (name, slot) = match expr.kind {
            ExprKind::StateRead { name, slot }
                if environment.matches_state_read(name, slot) && scope.lookup(name).is_none() =>
            {
                (Some(name), Some(slot))
            }
            ExprKind::Identifier(name)
            | ExprKind::StateRead { name, .. }
            | ExprKind::GlobalRead { name, .. }
                if (environment.variables.contains(name)
                    || self.context.current().contains_key(name))
                    && environment.lookup(Some(&scope), name).is_none() =>
            {
                (Some(name), None)
            }
            _ => (None, None),
        };
        Ok((name, slot, primed))
    }

    // Unwrap references without evaluating them. A prime on a formal or alias
    // remains in effect when following it into the declaration's lexical scope.
    fn peel(
        &mut self,
        mut expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
        unchanged_next: Option<&ValueFrame>,
    ) -> EvalResult<Peeled<'ast, 'src>> {
        let mut scope = scope.clone();
        let mut primed = false;
        for depth in depth..MAX_DEPTH {
            self.spend(expr.span)?;
            let slot = match &expr.kind {
                ExprKind::Group(inner) => {
                    expr = inner;
                    continue;
                }
                ExprKind::Postfix { operator, operand }
                    if unchanged_next.is_none() && operator.kind == OperatorKind::Prime =>
                {
                    if primed {
                        return Err(EvalError::new(operator.span, ErrorKind::NestedPrime));
                    }
                    primed = true;
                    expr = operand;
                    continue;
                }
                ExprKind::StateRead { name, slot }
                    if let Some(next) = unchanged_next
                        && self.can_read_slot(name, *slot, &scope, next) =>
                {
                    Some(*slot)
                }
                ExprKind::Identifier(name)
                | ExprKind::StateRead { name, .. }
                | ExprKind::GlobalRead { name, .. } => {
                    if let Some((body, captured)) = self.alias_body(name, &scope) {
                        expr = body;
                        scope = captured;
                        continue;
                    }
                    None
                }
                _ => None,
            };
            return Ok(Peeled {
                expr,
                scope,
                primed,
                depth,
                slot,
            });
        }
        Err(EvalError::new(expr.span, ErrorKind::DepthLimit))
    }

    fn alias_body(
        &self,
        name: &str,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(&'ast Expr<'src>, Scope<'ast, 'src>)> {
        let closure = match self.context.environment.lookup(Some(scope), name) {
            Some(Lookup::Binding(Binding::Expression { expr, scope, .. })) => {
                return Some((expr, scope.clone()));
            }
            Some(Lookup::Operator(operator)) => operator.into_owned(),
            Some(Lookup::Binding(Binding::Operator(operator))) => operator.clone(),
            _ => return None,
        };
        match closure.target {
            Target::Definition { parameters, body } if parameters.len() == 0 => {
                Some((body, closure.scope))
            }
            _ => None,
        }
    }

    fn can_read_slot(
        &self,
        name: &str,
        slot: usize,
        scope: &Scope<'ast, 'src>,
        next: &ValueFrame,
    ) -> bool {
        let environment = self.context.environment;
        environment.matches_state_read(name, slot)
            && self.context.current().has_schema(&environment.variables)
            && next.has_schema(&environment.variables)
            && scope.lookup(name).is_none()
    }

    pub(super) fn bind(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        kind: OperatorKind,
        right: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        if kind == OperatorKind::Equal {
            let value = self.scalar(walk, site, |run, view| run.variable_value(right, view))?;
            if let Some(index) = slot
                && let Some(target) = walk.state.slot_at_mut(index)
            {
                *target = Some(value);
            } else {
                walk.state.assign(name, value);
            }
            return Ok(true);
        }
        if self.mode == Mode::Init && self.bind_union(name, right, site, walk)? {
            return Ok(false);
        }
        let members = self.scalar(walk, site, |run, view| {
            let value = run.eval(right, view)?;
            SetCursor::new(run, &value, Enumeration::Bindings, right.span, view.depth)
        })?;
        self.defer(
            walk,
            Alternatives::Bind {
                name,
                members,
                site: site.clone(),
            },
        );
        Ok(false)
    }

    /// Bind to the elements of `UNION S`. TLC walks the sets one after another,
    /// and meets an element again that is in two of them, unless it lists all of
    /// them. It does not list an interval or a set such as `[S -> T]`.
    fn bind_union(
        &mut self,
        name: &'src str,
        right: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        let peeled = self.peel(right, &site.scope, site.depth, None)?;
        let ExprKind::Prefix { operator, operand } = &peeled.expr.kind else {
            return Ok(false);
        };
        if operator.kind != OperatorKind::BigUnion || peeled.primed {
            return Ok(false);
        }
        let inner = Site {
            scope: peeled.scope,
            depth: peeled.depth,
            ..*site
        };
        let sets: Option<Vec<Value>> = self.scalar(walk, &inner, |run, view| {
            let printed = run.evaluator.effects.len();
            let outer = run.finite(operand, view)?;
            // The ordinary evaluation stops at the first integer.
            if outer.interval_bounds().is_some() {
                run.evaluator.effects.truncate(printed);
                return Ok(None);
            }
            let native = run.evaluator.native;
            let sets = native
                .enumerate(&outer, Enumeration::Normalized)
                .at(operand.span)?;
            let sets: Vec<_> = sets.collect();
            let walked = sets
                .iter()
                .any(|set| set.interval_bounds().is_some() || !set.origin().is_listed());
            if !walked {
                // The ordinary evaluation prints it again.
                run.evaluator.effects.truncate(printed);
            }
            Ok(walked.then_some(sets))
        })?;
        let Some(sets) = sets else {
            return Ok(false);
        };
        // The last choice is taken first.
        for set in sets.into_iter().rev() {
            let members = self.scalar(walk, site, |run, view| {
                SetCursor::new(
                    run,
                    &set.into(),
                    Enumeration::Bindings,
                    right.span,
                    view.depth,
                )
            })?;
            self.defer(
                walk,
                Alternatives::Bind {
                    name,
                    members,
                    site: site.clone(),
                },
            );
        }
        Ok(true)
    }

    pub(super) fn unchanged(
        &mut self,
        expr: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        if self.mode == Mode::Init {
            return Err(EvalError::new(expr.span, ErrorKind::MissingNextState).into());
        }
        let source = expr.span;
        if let ExprKind::StateRead { name, slot } = expr.kind
            && self.can_read_slot(name, slot, &site.scope, &walk.state)
        {
            if site.depth >= MAX_DEPTH {
                return Err(EvalError::new(expr.span, ErrorKind::DepthLimit).into());
            }
            self.spend(expr.span)?;
            return self.retain_value(name, Some(slot), expr.span, source, &mut walk.state);
        }
        if let ExprKind::Tuple(items) = &expr.kind {
            return self.unchanged_tuple(items, site, walk);
        }
        let Peeled {
            expr,
            scope,
            depth,
            slot,
            ..
        } = self.peel(expr, &site.scope, site.depth, Some(&walk.state))?;
        match &expr.kind {
            ExprKind::Tuple(items) => {
                let tuple_site = Site {
                    scope,
                    depth,
                    ..*site
                };
                self.unchanged_tuple(items, &tuple_site, walk)
            }
            ExprKind::Identifier(name)
            | ExprKind::StateRead { name, .. }
            | ExprKind::GlobalRead { name, .. }
                if slot.is_some()
                    || ((self.context.environment.variables.contains(name)
                        || self.context.current().contains_key(name))
                        && self
                            .context
                            .environment
                            .lookup(Some(&scope), name)
                            .is_none()) =>
            {
                self.retain_value(name, slot, expr.span, source, &mut walk.state)
            }
            _ => {
                let site = Site {
                    scope,
                    depth,
                    ..*site
                };
                self.scalar(walk, &site, |run, view| run.unchanged(expr, view))
            }
        }
    }

    fn unchanged_tuple(
        &mut self,
        items: &'ast [Expr<'src>],
        site: &Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        let tuple_depth = site.depth + 1;
        if tuple_depth >= MAX_DEPTH {
            return Err(EvalError::new(self.action.span, ErrorKind::DepthLimit).into());
        }
        self.spend(self.action.span)?;
        let env = self.context.environment;
        let fast_schema = self.context.current().has_schema(&env.variables)
            && walk.state.has_schema(&env.variables);
        let mut tuple_site = None;
        if fast_schema && let Some(cur_slots) = self.context.current().compact_slots() {
            for item in items {
                self.spend(item.span)?;
                if let ExprKind::StateRead { name, slot } = item.kind
                    && env.matches_state_read(name, slot)
                    && site.scope.lookup(name).is_none()
                {
                    self.spend(item.span)?;
                    let Some(before) = cur_slots.get(slot).and_then(Option::as_ref) else {
                        return Err(EvalError::new(
                            item.span,
                            ErrorKind::MissingStateValue {
                                name: name.into(),
                                primed: false,
                            },
                        )
                        .into());
                    };
                    if let Some(after) = walk.state.get_slot(slot) {
                        if !self.evaluator.native.eq(before, after).at(item.span)? {
                            if self.stream_effects {
                                self.emit(Event::Effect(Effect::UnchangedConflict {
                                    variable: name,
                                    span: item.span,
                                }))?;
                            }
                            return Ok(false);
                        }
                    } else if let Some(next_slots) = walk.state.compact_slots_mut() {
                        next_slots[slot] = Some(before.clone());
                    }
                    continue;
                }
                let nested = tuple_site.get_or_insert_with(|| Site {
                    scope: site.scope.clone(),
                    depth: tuple_depth,
                    ..*site
                });
                if !self.unchanged(item, nested, walk)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let nested = Site {
            scope: site.scope.clone(),
            depth: tuple_depth,
            ..*site
        };
        for item in items {
            self.spend(item.span)?;
            if !self.unchanged(item, &nested, walk)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn retain_value(
        &mut self,
        name: &str,
        slot: Option<usize>,
        span: Span,
        source: Span,
        next: &mut ValueFrame,
    ) -> Result<bool, Halt<B>> {
        let before = match slot {
            Some(slot) => self.context.current().get_slot(slot),
            None => self.context.current().get(name),
        };
        let before = before.ok_or_else(|| {
            EvalError::new(
                span,
                ErrorKind::MissingStateValue {
                    name: name.into(),
                    primed: false,
                },
            )
        })?;
        let after = match slot {
            Some(slot) => next.get_slot(slot),
            None => next.get(name),
        };
        if let Some(after) = after {
            if !self.evaluator.native.eq(before, after).at(span)? {
                if self.stream_effects {
                    self.emit(Event::Effect(Effect::UnchangedConflict {
                        variable: name,
                        span: source,
                    }))?;
                }
                return Ok(false);
            }
        } else if let Some(cell) = slot.and_then(|index| next.slot_at_mut(index)) {
            *cell = Some(before.clone());
        } else {
            next.assign(name, before.clone());
        }
        Ok(true)
    }

    pub(super) fn single_bound(
        &mut self,
        (name, domain, span): (&'src str, &'ast Expr<'src>, Span),
        body: Goal<'ast, 'src>,
        site: Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
        primed: bool,
    ) -> Result<bool, Halt<B>> {
        let rank_record_bindings = matches!(self.mode, Mode::Init | Mode::Next);
        let materialize_maps = self.mode == Mode::Next;
        self.spend(span)?;
        let cursor = self.eval_bound_cursor(
            domain,
            &site,
            walk,
            primed,
            materialize_maps,
            rank_record_bindings,
        )?;
        let members = self.with_single_bound_min_card(cursor, name, body, &site.scope);
        self.defer(
            walk,
            Alternatives::SingleBind {
                name,
                members,
                body,
                site,
            },
        );
        Ok(false)
    }

    pub(super) fn bounds(
        &mut self,
        bounds: &'ast [Bound<'src>],
        body: Goal<'ast, 'src>,
        site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
        primed: bool,
    ) -> Result<bool, Halt<B>> {
        if let [bound] = bounds
            && let Binder::Names(names) = &bound.binder
            && let [name] = names.as_slice()
        {
            return self.single_bound(
                (name.text, &bound.domain, bound.span),
                body,
                site,
                walk,
                primed,
            );
        }
        let rank_record_bindings = matches!(self.mode, Mode::Init | Mode::Next);
        let materialize_maps = self.mode == Mode::Next;
        let (patterns, columns) = self.collect_bound_columns(
            bounds,
            &site,
            walk,
            primed,
            materialize_maps,
            rank_record_bindings,
        )?;
        if columns.is_empty() {
            walk.push(body, site);
            return Ok(true);
        }
        if columns.iter().any(SetCursor::is_empty) {
            return Ok(false);
        }
        if !primed
            && matches!(self.mode, Mode::Next | Mode::Enabled)
            && columns.len() >= 2
            && columns.iter().all(SetCursor::is_concrete_nonempty)
            && let Goal::Expression(body_expr) = body
            && patterns.iter().all(|p| matches!(p, Pattern::Name(_)))
            && self.try_defer_staged_exists(&patterns, body_expr, &columns, &site, walk)
        {
            return Ok(false);
        }
        self.defer(
            walk,
            Alternatives::Product(Box::new(ProductAlternatives {
                product: ProductCursor::new(columns, true),
                patterns,
                body,
                site,
            })),
        );
        Ok(false)
    }

    fn collect_bound_columns(
        &mut self,
        bounds: &'ast [Bound<'src>],
        site: &Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
        primed: bool,
        materialize_maps: bool,
        rank_record_bindings: bool,
    ) -> Result<(Vec<Pattern<'ast, 'src>>, Vec<SetCursor<'ast, 'src>>), Halt<B>> {
        let mut patterns = Vec::new();
        let mut columns = Vec::new();
        for bound in bounds {
            self.spend(bound.span)?;
            let members = self.eval_bound_cursor(
                &bound.domain,
                site,
                walk,
                primed,
                materialize_maps,
                rank_record_bindings,
            )?;
            match &bound.binder {
                Binder::Names(names) => {
                    patterns.extend(names.iter().copied().map(Pattern::Name));
                    columns.extend(std::iter::repeat_n(members, names.len()));
                }
                Binder::Tuple {
                    names,
                    span: binder,
                } => {
                    patterns.push(Pattern::Tuple(names, *binder));
                    columns.push(members);
                }
            }
        }
        Ok((patterns, columns))
    }

    fn try_defer_staged_exists(
        &mut self,
        patterns: &[Pattern<'ast, 'src>],
        body_expr: &'ast Expr<'src>,
        columns: &[SetCursor<'ast, 'src>],
        site: &Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
    ) -> bool {
        let bound_names: Vec<&'src str> = patterns
            .iter()
            .filter_map(|p| match p {
                Pattern::Name(n) => Some(n.text),
                Pattern::Tuple(_, _) => None,
            })
            .collect();
        let Some(plan) = super::super::hoist::plan_staged_exists(
            bound_names,
            body_expr,
            self.context.environment,
            &site.scope,
        ) else {
            return false;
        };
        let staged =
            super::super::hoist::StagedExistsState::new(plan, columns.to_vec(), site.clone());
        self.defer(walk, Alternatives::StagedExists(Box::new(staged)));
        true
    }

    fn with_single_bound_min_card(
        &self,
        cursor: SetCursor<'ast, 'src>,
        name: &str,
        body: Goal<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> SetCursor<'ast, 'src> {
        if let Goal::Expression(body_expr) | Goal::Predicate(body_expr, _) = body {
            let min_card = crate::compounds::powerset_min_card(
                body_expr,
                name,
                self.context.environment,
                scope,
            );
            if min_card > 0 {
                return cursor.with_min_cardinality(min_card);
            }
        }
        cursor
    }

    fn eval_bound_cursor(
        &mut self,
        domain: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
        primed: bool,
        materialize_maps: bool,
        rank_record_bindings: bool,
    ) -> Result<SetCursor<'ast, 'src>, Halt<B>> {
        let span = domain.span;
        self.scalar(walk, site, |run, view| {
            let mut value = run.eval(domain, View { primed, ..view })?;
            if materialize_maps
                && let Datum::Deferred(set) = &value
                && matches!(set.as_ref(), Deferred::Map { .. })
            {
                // Evaluate every image before binding. The explicit set
                // cursor then visits each distinct value in normalized order.
                value = run.force_set(set, span, view.depth)?.into();
            }
            let cursor = SetCursor::new(run, &value, Enumeration::Bindings, span, view.depth)?;
            Ok(if rank_record_bindings {
                cursor.with_record_binding_order()
            } else {
                cursor
            })
        })
    }

    pub(super) fn scalar<T>(
        &mut self,
        walk: &Walk<'ast, 'src>,
        site: &Site<'ast, 'src>,
        eval: impl FnOnce(&mut Run<'_, '_, '_, 'ast, 'src>, View<'_, 'ast, 'src>) -> EvalResult<T>,
    ) -> Result<T, Halt<B>> {
        let context = match self.mode {
            Mode::Init => Context::new(self.context.environment, &walk.state),
            Mode::Next | Mode::Enabled => self.context.with_next(&walk.state),
            Mode::Predicate => self.context,
        };
        let effect_start = self.evaluator.effects.len();
        let mut run = Run {
            evaluator: self.evaluator,
            context,
            remaining: self.remaining,
            relation_context: true,
            cache_policy: self.cache_policy,
            values: BindingCacheSlot::Borrowed(&mut self.binding_cache),
        };
        let result = eval(
            &mut run,
            View {
                scope: Some(&site.scope),
                inline: None,
                primed: false,
                depth: site.depth,
            },
        );
        self.remaining = run.remaining;
        if self.mode == Mode::Enabled {
            self.evaluator.effects.truncate(effect_start);
        } else if self.stream_effects {
            for output in self.evaluator.effects.split_off(effect_start) {
                self.emit(Event::Effect(Effect::Output(&output)))?;
            }
        }
        Ok(result?)
    }

    pub(super) fn spend(&mut self, span: Span) -> EvalResult<()> {
        self.evaluator.charge(&mut self.remaining, 1, span)
    }

    pub(super) fn emit(&mut self, event: Event<'_, 'src>) -> SearchResult<B> {
        match (self.callback)(event) {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(value) => Err(Halt::Break(value)),
        }
    }

    pub(super) fn candidate(&mut self, state: &ValueFrame) -> SearchResult<B> {
        let complete = self
            .context
            .environment
            .variables
            .first_missing(state)
            .is_none();
        self.emit(Event::Candidate(Candidate {
            phase: self.mode.phase(),
            state,
            complete,
            action: self.action,
        }))
    }
}
