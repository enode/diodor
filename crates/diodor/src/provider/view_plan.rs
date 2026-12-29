use std::collections::HashSet;

use diodor_eval::{Context, Evaluator};
use diodor_model::{
    DeclarationId, DeclarationKind, Model, Predicate, ReductionError, StateReduction,
};
use diodor_syntax::{
    Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span,
};

use super::caches::hash_compact_slots;
use super::reduced::{
    MAX_VIEW_CACHED_SLOTS, NEXT_VIEW_ELEM_CACHE_ID, ViewElem, ViewPlan, hash_view_elem_inputs,
    lookup_reduced_key_cache, lookup_view_elem_cache, store_reduced_key_cache,
    store_view_elem_cache,
};
use super::{ConfiguredProvider, Emit, ExactKey, Result, State, unsupported};

impl<'m, 'c, 'p> ConfiguredProvider<'m, 'c, 'p, '_, '_> {
    pub(super) fn reduced_visited_key(
        &self,
        state: &State,
        emit: &mut Emit<'_>,
    ) -> Result<ExactKey> {
        let Some(reduction) = self.reduction.get() else {
            return unsupported("configured state identity requires preprocessing");
        };
        let search_epoch = self.search_epoch.load(std::sync::atomic::Ordering::Relaxed);
        let compact = state
            .is_complete_for(self.model.environment())
            .then(|| state.compact_slots())
            .flatten();
        let raw_hash = if search_epoch != 0
            && let Some(slots) = compact
        {
            let h = hash_compact_slots(slots);
            if let Some(cached) = lookup_reduced_key_cache(search_epoch, h, slots) {
                return Ok(cached);
            }
            Some(h)
        } else {
            None
        };
        let mut had_effects = false;
        let mut emit_tracked = |effect: String| {
            had_effects = true;
            emit(effect);
        };
        let key = self.compute_reduced_key(reduction, state, compact, &mut emit_tracked)?;
        if !had_effects && let Some(h) = raw_hash {
            store_reduced_key_cache(search_epoch, h, state, &key);
        }
        Ok(key)
    }

    fn compute_reduced_key(
        &self,
        reduction: &StateReduction<'m, 'c, 'p>,
        state: &State,
        compact: Option<&[Option<diodor_values::Value>]>,
        emit: &mut Emit<'_>,
    ) -> Result<ExactKey> {
        if self.model.view.is_some() {
            if let Some(plan) = self.view_plan.get().and_then(Option::as_ref)
                && let Some(env_slots) = self.reduction_env_slots.get().and_then(Option::as_ref)
                && let Some(slots) = compact
                && slots.len() == env_slots.len()
            {
                return self.eval_view_plan(reduction, plan, env_slots, state, slots, emit);
            }
            let mut evaluator = Evaluator::new(self.native);
            let result = reduction.reduce_view(state, &mut evaluator);
            evaluator.take_effects().into_iter().for_each(emit);
            return match result {
                Ok(Some(view)) => Ok(ExactKey::from_view(view)),
                Ok(None) => unsupported("configured VIEW did not produce a view value"),
                Err(error) => Err(self.reduction_failure(error)),
            };
        }
        if let Some(env_slots) = self.reduction_env_slots.get().and_then(Option::as_ref)
            && let Some(slots) = compact
            && slots.len() == env_slots.len()
        {
            return self.eval_symmetry_frame_key(reduction, env_slots, state, slots);
        }
        let mut evaluator = Evaluator::new(self.native);
        let result = reduction.reduce_key(state, &mut evaluator);
        evaluator.take_effects().into_iter().for_each(emit);
        result
            .map(ExactKey::from_reduced)
            .map_err(|error| self.reduction_failure(error))
    }

    fn eval_symmetry_frame_key(
        &self,
        reduction: &StateReduction<'m, 'c, 'p>,
        env_slots: &[usize],
        state: &State,
        slots: &[Option<diodor_values::Value>],
    ) -> Result<ExactKey> {
        let representative = if !env_slots.is_empty() && env_slots.len() <= 64 {
            let first = slots
                .get(env_slots[0])
                .and_then(Option::as_ref)
                .ok_or_else(|| self.reduction_failure(ReductionError::StateDoesNotMatchSlots))?;
            let mut ordered = [first; 64];
            for (dst, &env_slot) in ordered.iter_mut().zip(env_slots.iter()) {
                *dst = slots
                    .get(env_slot)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        self.reduction_failure(ReductionError::StateDoesNotMatchSlots)
                    })?;
            }
            reduction
                .symmetry()
                .map(|group| group.representative(self.native, &ordered[..env_slots.len()]))
                .transpose()
                .map_err(|err| self.reduction_failure(ReductionError::Symmetry(err)))?
                .flatten()
        } else {
            let mut ordered = Vec::with_capacity(env_slots.len());
            for &env_slot in env_slots {
                let Some(val) = slots.get(env_slot).and_then(Option::as_ref) else {
                    return Err(self.reduction_failure(ReductionError::StateDoesNotMatchSlots));
                };
                ordered.push(val);
            }
            reduction
                .symmetry()
                .map(|group| group.representative(self.native, &ordered))
                .transpose()
                .map_err(|err| self.reduction_failure(ReductionError::Symmetry(err)))?
                .flatten()
        };
        let frame = match representative {
            Some(values) => {
                let mut by_env = vec![None; env_slots.len()];
                for (&env_slot, val) in env_slots.iter().zip(values) {
                    by_env[env_slot] = Some(val);
                }
                state.with_compact_slots(by_env)
            }
            None => state.clone(),
        };
        Ok(ExactKey::from_frame(frame))
    }

    fn eval_view_plan(
        &self,
        reduction: &StateReduction<'m, 'c, 'p>,
        plan: &ViewPlan<'m, 'p>,
        env_slots: &[usize],
        state: &State,
        slots: &[Option<diodor_values::Value>],
        emit: &mut Emit<'_>,
    ) -> Result<ExactKey> {
        let mut ordered = Vec::with_capacity(env_slots.len());
        for &env_slot in env_slots {
            let Some(val) = slots.get(env_slot).and_then(Option::as_ref) else {
                return Err(self.reduction_failure(ReductionError::StateDoesNotMatchSlots));
            };
            ordered.push(val);
        }
        let prepared = self
            .native
            .representative_for_view(reduction.symmetry(), &ordered)
            .map_err(|err| self.reduction_failure(ReductionError::Symmetry(err)))?;
        let mut projected_slots = vec![None; env_slots.len()];
        for (&env_slot, val) in env_slots.iter().zip(prepared.view_bindings) {
            projected_slots[env_slot] = Some(val);
        }
        let mut projected_frame: Option<State> = None;
        let mut evaluator: Option<Evaluator<'m>> = None;
        let mut out = Vec::with_capacity(plan.elements.len());
        for elem in &plan.elements {
            out.push(self.eval_view_elem(
                elem,
                plan.view_span,
                (
                    state,
                    &projected_slots,
                    &mut projected_frame,
                    &mut evaluator,
                ),
                emit,
            )?);
        }
        if let Ok(tuple) = diodor_values::Value::tuple(out) {
            return Ok(ExactKey::from_view(tuple));
        }
        let mut fallback_eval = Evaluator::new(self.native);
        let result = reduction.reduce_view(state, &mut fallback_eval);
        fallback_eval.take_effects().into_iter().for_each(emit);
        match result {
            Ok(Some(view)) => Ok(ExactKey::from_view(view)),
            Ok(None) => unsupported("configured VIEW did not produce a view value"),
            Err(error) => Err(self.reduction_failure(error)),
        }
    }

    fn eval_view_elem(
        &self,
        elem: &ViewElem<'m, 'p>,
        view_span: Span,
        ctx: (
            &State,
            &[Option<diodor_values::Value>],
            &mut Option<State>,
            &mut Option<Evaluator<'m>>,
        ),
        emit: &mut Emit<'_>,
    ) -> Result<diodor_values::Value> {
        match elem {
            ViewElem::DirectSlot(slot) => ctx
                .1
                .get(*slot)
                .and_then(Option::as_ref)
                .cloned()
                .ok_or_else(|| self.reduction_failure(ReductionError::StateDoesNotMatchSlots)),
            ViewElem::CachedExpr {
                expr,
                read_slots,
                cache_id,
            } => self.eval_cached_view_elem((*cache_id, expr, read_slots, view_span), ctx, emit),
            ViewElem::EvalExpr(expr) => Ok(self.eval_view_subexpr((expr, view_span), ctx, emit)?.0),
        }
    }

    fn eval_cached_view_elem(
        &self,
        (cache_id, expr, read_slots, view_span): (u64, &'m Expr<'p>, &[usize], Span),
        (state, projected_slots, projected_frame, evaluator): (
            &State,
            &[Option<diodor_values::Value>],
            &mut Option<State>,
            &mut Option<Evaluator<'m>>,
        ),
        emit: &mut Emit<'_>,
    ) -> Result<diodor_values::Value> {
        let key_hash = hash_view_elem_inputs(cache_id, read_slots, projected_slots);
        if let Some(h) = key_hash
            && let Some(cached) = lookup_view_elem_cache(cache_id, h, read_slots, projected_slots)
        {
            return Ok(cached);
        }
        let (val, had_effects) = self.eval_view_subexpr(
            (expr, view_span),
            (state, projected_slots, projected_frame, evaluator),
            emit,
        )?;
        if !had_effects && let Some(h) = key_hash {
            store_view_elem_cache(cache_id, h, read_slots, projected_slots, &val);
        }
        Ok(val)
    }

    fn eval_view_subexpr(
        &self,
        (expr, view_span): (&'m Expr<'p>, Span),
        (state, projected_slots, projected_frame, evaluator): (
            &State,
            &[Option<diodor_values::Value>],
            &mut Option<State>,
            &mut Option<Evaluator<'m>>,
        ),
        emit: &mut Emit<'_>,
    ) -> Result<(diodor_values::Value, bool)> {
        let frame = projected_frame
            .get_or_insert_with(|| state.with_compact_slots(projected_slots.iter().cloned()));
        let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
        let res = eval
            .evaluate(expr, Context::new(self.model.environment(), frame))
            .and_then(|v| eval.normalize_value(&v, view_span));
        let effects = eval.take_effects();
        let had_effects = !effects.is_empty();
        effects.into_iter().for_each(emit);
        let val = res
            .map_err(|err| self.reduction_failure(ReductionError::ViewEvaluation(Box::new(err))))?;
        Ok((val, had_effects))
    }
}

pub(super) fn build_view_plan<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
) -> Option<ViewPlan<'m, 'p>> {
    let selection = model.view.as_ref()?;
    let Predicate::Expression(term) = &selection.predicate else {
        return None;
    };
    if !term.captures.is_empty() {
        return None;
    }
    let num_vars = model.variables().count();
    if num_vars == 0 || num_vars > 64 {
        return None;
    }
    let mut analyzer = ViewMaskAnalyzer::new(model);
    let body = analyzer.resolve_nullary(term.expression, &mut HashSet::new());
    let ExprKind::Tuple(items) = &body.kind else {
        return None;
    };
    if items.len() < 2 {
        return None;
    }
    let mut all_pure = true;
    let mut elements = Vec::with_capacity(items.len());
    for item in items {
        let stripped = strip_view_group(item);
        if let ExprKind::StateRead { slot, .. } = &stripped.kind
            && *slot < num_vars
        {
            elements.push(ViewElem::DirectSlot(*slot));
            continue;
        }
        let mask = analyzer.expr_mask(stripped, &mut HashSet::new(), &mut HashSet::new());
        if let Some(mut bits) = mask {
            let mut read_slots = Vec::new();
            while bits != 0 {
                let slot = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
                read_slots.push(slot);
                bits &= bits - 1;
            }
            if read_slots.len() <= MAX_VIEW_CACHED_SLOTS {
                let cache_id =
                    NEXT_VIEW_ELEM_CACHE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                elements.push(ViewElem::CachedExpr {
                    expr: stripped,
                    read_slots: read_slots.into_boxed_slice(),
                    cache_id,
                });
                continue;
            }
            elements.push(ViewElem::EvalExpr(stripped));
            continue;
        }
        all_pure = false;
        elements.push(ViewElem::EvalExpr(stripped));
    }
    Some(ViewPlan {
        view_span: term.expression.span,
        all_pure,
        elements,
    })
}

fn strip_view_group<'m, 'p>(mut expr: &'m Expr<'p>) -> &'m Expr<'p> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

pub(super) struct ViewMaskAnalyzer<'m, 'c, 'p, 'ast, 'src> {
    model: &'m Model<'c, 'p, 'ast, 'src>,
    has_symbolic_override: bool,
    decl_cache: diodor_values::FastHashMap<DeclarationId, Option<u64>>,
}

impl<'m, 'c, 'p, 'ast, 'src> ViewMaskAnalyzer<'m, 'c, 'p, 'ast, 'src> {
    pub(super) fn new(model: &'m Model<'c, 'p, 'ast, 'src>) -> Self {
        let has_symbolic_override =
            model
                .executable()
                .program()
                .declarations()
                .iter()
                .any(|decl| {
                    decl.kind == DeclarationKind::Operator
                        && decl.name.is_some_and(|name| {
                            name.chars()
                                .next()
                                .is_some_and(|ch| !ch.is_ascii_alphabetic() && ch != '_')
                        })
                });
        Self {
            model,
            has_symbolic_override,
            decl_cache: diodor_values::FastHashMap::default(),
        }
    }

    fn resolve_nullary(
        &self,
        expr: &'m Expr<'p>,
        expanded: &mut HashSet<DeclarationId>,
    ) -> &'m Expr<'p> {
        let stripped = strip_view_group(expr);
        if let ExprKind::GlobalRead { slot, .. } = &stripped.kind
            && let Some((eff_id, body)) = self.nullary_body(*slot)
            && expanded.insert(eff_id)
        {
            return self.resolve_nullary(body, expanded);
        }
        stripped
    }

    fn nullary_body(&self, slot: usize) -> Option<(DeclarationId, &'m Expr<'p>)> {
        let executable = self.model.executable();
        let program = executable.program();
        let decl = program.declarations().get(slot)?;
        if decl.kind != DeclarationKind::Operator {
            return None;
        }
        let eff_id = self.model.effective_declaration(decl.id)?;
        let eff_decl = program.declaration(eff_id);
        if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != 0 {
            return None;
        }
        if self
            .model
            .environment()
            .constant(executable.evaluator_name(eff_id))
            .is_some()
        {
            return None;
        }
        let body = executable.body(eff_id)?;
        Some((eff_id, body))
    }

    fn decl_mask(&mut self, slot: usize, visiting: &mut HashSet<DeclarationId>) -> Option<u64> {
        let program = self.model.executable().program();
        let decl = program.declarations().get(slot)?;
        if matches!(
            decl.kind,
            DeclarationKind::Variable | DeclarationKind::Assumption | DeclarationKind::Theorem
        ) {
            return None;
        }
        let Some(eff_id) = self.model.effective_declaration(decl.id) else {
            return match decl.kind {
                DeclarationKind::Standard => {
                    is_view_pure_standard(decl.module, decl.name).then_some(0)
                }
                _ => Some(0),
            };
        };
        if let Some(&cached) = self.decl_cache.get(&eff_id) {
            return cached;
        }
        let eff_decl = program.declaration(eff_id);
        if eff_decl.kind == DeclarationKind::Constant {
            self.decl_cache.insert(eff_id, Some(0));
            return Some(0);
        }
        if eff_decl.kind == DeclarationKind::Standard {
            let res = is_view_pure_standard(eff_decl.module, eff_decl.name).then_some(0);
            self.decl_cache.insert(eff_id, res);
            return res;
        }
        if eff_decl.kind != DeclarationKind::Operator {
            return None;
        }
        if eff_decl.arity == 0
            && self
                .model
                .environment()
                .constant(self.model.executable().evaluator_name(eff_id))
                .is_some()
        {
            self.decl_cache.insert(eff_id, Some(0));
            return Some(0);
        }
        let body = self.model.executable().body(eff_id)?;
        let signatures = self.model.executable().signatures(eff_id)?;
        if signatures.iter().any(|sig| sig.arity != 0) {
            return None;
        }
        if !visiting.insert(eff_id) {
            return None;
        }
        let mut locals = HashSet::new();
        for sig in signatures {
            locals.insert(sig.name.text);
        }
        let result = self.expr_mask(body, &mut locals, visiting);
        visiting.remove(&eff_id);
        self.decl_cache.insert(eff_id, result);
        result
    }

    pub(super) fn expr_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::At => Some(0),
            ExprKind::StateRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else if *slot < 64 {
                    Some(1_u64 << *slot)
                } else {
                    None
                }
            }
            ExprKind::Identifier(name) => locals.contains(name).then_some(0),
            ExprKind::GlobalRead { name, slot } => {
                if locals.contains(name) {
                    Some(0)
                } else {
                    self.decl_mask(*slot, visiting)
                }
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                if locals.contains(name.text) {
                    return None;
                }
                Some(
                    self.exprs_mask(arguments, locals, visiting)?
                        | self.decl_mask(*slot, visiting)?,
                )
            }
            ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
                self.expr_mask(inner, locals, visiting)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                self.exprs_mask(items, locals, visiting)
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
                let mut mask = 0_u64;
                for field in fields {
                    mask |= self.expr_mask(&field.value, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::FunctionSet { domain, range } => Some(
                self.expr_mask(domain, locals, visiting)?
                    | self.expr_mask(range, locals, visiting)?,
            ),
            ExprKind::Index { target, arguments } => Some(
                self.expr_mask(target, locals, visiting)?
                    | self.exprs_mask(arguments, locals, visiting)?,
            ),
            _ => self.compound_mask(expr, locals, visiting),
        }
    }

    fn compound_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Prefix { .. } | ExprKind::Binary { .. } | ExprKind::Postfix { .. } => {
                self.operator_mask(expr, locals, visiting)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => Some(
                self.expr_mask(condition, locals, visiting)?
                    | self.expr_mask(then_branch, locals, visiting)?
                    | self.expr_mask(else_branch, locals, visiting)?,
            ),
            ExprKind::Junction {
                kind: OperatorKind::And | OperatorKind::Or,
                items,
            } => {
                let mut mask = 0_u64;
                for item in items {
                    mask |= self.expr_mask(&item.operand, locals, visiting)?;
                }
                Some(mask)
            }
            ExprKind::Quantifier {
                kind: QuantifierKind::ForAll | QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            }
            | ExprKind::Function { bounds, body } => {
                self.bounds_mask(bounds, body, locals, visiting)
            }
            ExprKind::SetMap { element, bounds } => {
                self.bounds_mask(bounds, element, locals, visiting)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.bounds_mask(std::slice::from_ref(bound), predicate, locals, visiting)
            }
            ExprKind::Call { name, arguments } => {
                if locals.contains(name.text)
                    || !self.model.environment().is_pure_builtin(name.text)
                {
                    return None;
                }
                self.exprs_mask(arguments, locals, visiting)
            }
            _ => None,
        }
    }

    fn operator_mask(
        &mut self,
        expr: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        match &expr.kind {
            ExprKind::Prefix { operator, operand } => (!matches!(
                operator.kind,
                OperatorKind::Enabled
                    | OperatorKind::Unchanged
                    | OperatorKind::Always
                    | OperatorKind::Eventually
            ))
            .then(|| self.expr_mask(operand, locals, visiting))
            .flatten(),
            ExprKind::Binary {
                left,
                operator,
                right,
            } => (!self.has_symbolic_override && is_view_pure_binary(operator.kind))
                .then(|| {
                    Some(
                        self.expr_mask(left, locals, visiting)?
                            | self.expr_mask(right, locals, visiting)?,
                    )
                })
                .flatten(),
            ExprKind::Postfix { operator, operand } => (operator.kind != OperatorKind::Prime)
                .then(|| self.expr_mask(operand, locals, visiting))
                .flatten(),
            _ => None,
        }
    }

    fn bounds_mask(
        &mut self,
        bounds: &'m [diodor_syntax::Bound<'p>],
        body: &'m Expr<'p>,
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        let mut mask = 0_u64;
        for bound in bounds {
            mask |= self.expr_mask(&bound.domain, locals, visiting)?;
        }
        let mut inner = locals.clone();
        for bound in bounds {
            insert_view_binder(&bound.binder, &mut inner);
        }
        Some(mask | self.expr_mask(body, &mut inner, visiting)?)
    }

    fn exprs_mask(
        &mut self,
        exprs: &'m [Expr<'p>],
        locals: &mut HashSet<&'p str>,
        visiting: &mut HashSet<DeclarationId>,
    ) -> Option<u64> {
        let mut mask = 0_u64;
        for expr in exprs {
            mask |= self.expr_mask(expr, locals, visiting)?;
        }
        Some(mask)
    }
}

fn insert_view_binder<'p>(binder: &Binder<'p>, locals: &mut HashSet<&'p str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for name in names {
                locals.insert(name.text);
            }
        }
    }
}

const fn is_view_pure_binary(kind: OperatorKind) -> bool {
    use OperatorKind::{
        And, Concat, Equal, Equivalent, Greater, GreaterEqual, Implies, In, IntegerDivide,
        Intersect, Less, LessEqual, Minus, NotEqual, NotIn, Or, Override, Plus, Power, Range,
        Remainder, SetDifference, SingletonMapping, SubsetEqual, Times, Union,
    };
    matches!(
        kind,
        And | Or
            | Implies
            | Equivalent
            | Equal
            | NotEqual
            | In
            | NotIn
            | SubsetEqual
            | Union
            | Intersect
            | SetDifference
            | Plus
            | Minus
            | Times
            | Power
            | IntegerDivide
            | Remainder
            | Less
            | LessEqual
            | Greater
            | GreaterEqual
            | Range
            | Concat
            | Override
            | SingletonMapping
    )
}

fn is_view_pure_standard(module: &str, name: Option<&str>) -> bool {
    if module == "TLC" {
        return matches!(name, Some("@@" | ":>" | "Permutations" | "TLCEval"));
    }
    !matches!(name, Some("SelectSeq"))
}
