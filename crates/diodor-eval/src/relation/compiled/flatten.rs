//! Top-level `Next` disjunction and existential flattening into concrete actions.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span};
use diodor_values::Native;

use crate::environment::{Binding, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Environment, Evaluator, Parameter, ValueFrame};

use super::super::Action;
use super::super::compiled_fast::compile_guard;
use super::super::direct_cache::analyze_guard_cache;
use super::super::solve::Goal;
use super::super::ways::has_branching_argument;
use super::analysis::{
    domain_is_pure_static, expr_is_constant, expr_is_guaranteed_pure_set, is_scope_independent,
    mark_unchanged, may_assign,
};
use super::direct::{DirectCtx, Kept, compile_direct, specialize_direct_ops};
use super::exists::{
    analyze_hoistable_exists, analyze_hoistable_single_var, compile_solver_prefix_vm,
    materialize_static_domain, ops_has_exists_count, ops_needs_vm, try_compile_exists_direct,
    try_compile_solver_multi_vm, try_compile_split_exists_direct,
};
use super::guards::split_leading_guard;
use super::{
    ActionMask, CompiledAction, CompiledBody, DirectOp, MAX_COMPILED_ACTIONS,
    collect_and_conjuncts, resolve_global_operator, strip_groups,
};

pub(super) struct NextCompiler<'env, 'order, 'ast, 'src> {
    pub(super) environment: &'env Environment<'ast, 'src>,
    pub(super) native: Native<'order>,
    pub(super) actions: Vec<CompiledAction<'ast, 'src>>,
    pub(super) guard_independent: Vec<bool>,
    pub(super) next_ordinal: usize,
    pub(super) outer_unchanged: Kept,
}

impl<'ast, 'src> NextCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn flatten(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        name: &'src str,
        enclosing: &'src str,
        depth: usize,
        expand_depth: usize,
    ) -> bool {
        if self.actions.len() >= MAX_COMPILED_ACTIONS || expand_depth > 16 {
            return false;
        }
        let names = (name, enclosing);
        let depths = (depth, expand_depth);
        match &expr.kind {
            ExprKind::Group(inner) => {
                self.flatten(inner, scope, name, enclosing, depth + 1, expand_depth)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Or => {
                self.flatten_binary_or(left, right, scope, names, depths)
            }
            ExprKind::Junction {
                kind: OperatorKind::Or,
                items,
            } => items
                .iter()
                .all(|i| self.flatten(&i.operand, scope, name, enclosing, depth + 1, expand_depth)),
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.flatten_exists(expr, bounds, body, scope, names, depths),
            ExprKind::GlobalRead { .. }
            | ExprKind::GlobalCall { .. }
            | ExprKind::Identifier(_)
            | ExprKind::Call { .. } => self.flatten_call_expr(expr, scope, depth, expand_depth),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.flatten_if(
                (expr, condition, then_branch, else_branch),
                scope,
                names,
                depths,
            ),
            ExprKind::Junction {
                kind: OperatorKind::And,
                ..
            } => self.flatten_and_peel(expr, scope, names, depths),
            ExprKind::Binary { operator, .. } if operator.kind == OperatorKind::And => {
                self.flatten_and_peel(expr, scope, names, depths)
            }
            // TLC still splits the body of a `LET`, and evaluates arguments first.
            _ if is_leaf_action_expr(expr)
                && !calls_with_branches(expr, self.environment, scope) =>
            {
                self.push_leaf(expr, scope, name, enclosing, depth);
                true
            }
            _ => false,
        }
    }

    fn flatten_and_peel(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        (name, enclosing): (&'src str, &'src str),
        (depth, expand_depth): (usize, usize),
    ) -> bool {
        let mut conjuncts = Vec::new();
        collect_and_conjuncts(expr, &mut conjuncts);
        let mut target: Option<&'ast Expr<'src>> = None;
        let assigned = vec![false; self.outer_unchanged.len()];
        let mut next_unchanged = self.outer_unchanged.clone();
        let mut peeled = 0_usize;
        for c in conjuncts {
            if let ExprKind::Prefix { operator, operand } = &strip_groups(c).kind
                && operator.kind == OperatorKind::Unchanged
                && mark_unchanged(
                    operand,
                    self.environment,
                    scope,
                    &assigned,
                    &mut next_unchanged,
                    0,
                )
            {
                if target.is_some_and(|body| may_assign(body, self.environment, &next_unchanged)) {
                    self.push_leaf(expr, scope, name, enclosing, depth);
                    return true;
                }
                peeled += 1;
                next_unchanged.later |= target.is_some();
            } else if target.is_none()
                && is_expandable_body(c)
                && !next_unchanged.completes(&assigned)
            {
                target = Some(c);
            } else {
                self.push_leaf(expr, scope, name, enclosing, depth);
                return true;
            }
        }
        let Some(body) = target.filter(|_| peeled > 0) else {
            self.push_leaf(expr, scope, name, enclosing, depth);
            return true;
        };
        let saved_len = self.actions.len();
        let saved_ordinal = self.next_ordinal;
        let saved_unchanged = std::mem::replace(&mut self.outer_unchanged, next_unchanged);
        let ok = self.flatten(body, scope, name, enclosing, depth + 1, expand_depth);
        self.outer_unchanged = saved_unchanged;
        if !ok {
            self.actions.truncate(saved_len);
            self.guard_independent.truncate(saved_len);
            self.next_ordinal = saved_ordinal;
            self.push_leaf(expr, scope, name, enclosing, depth);
        }
        true
    }

    fn outer_unchanged_slots(&self) -> Box<[usize]> {
        self.outer_unchanged
            .iter()
            .enumerate()
            .filter_map(|(slot, &is_unchanged)| is_unchanged.then_some(slot))
            .collect()
    }

    fn flatten_if(
        &mut self,
        (expr, condition, then_branch, else_branch): (
            &'ast Expr<'src>,
            &'ast Expr<'src>,
            &'ast Expr<'src>,
            &'ast Expr<'src>,
        ),
        scope: &Scope<'ast, 'src>,
        (name, enclosing): (&'src str, &'src str),
        (depth, expand_depth): (usize, usize),
    ) -> bool {
        if let Some(constant) = self.eval_constant_guard(condition, scope) {
            let branch = if constant { then_branch } else { else_branch };
            self.flatten(branch, scope, name, enclosing, depth + 1, expand_depth)
        } else {
            self.push_leaf(expr, scope, name, enclosing, depth);
            true
        }
    }

    fn flatten_call_expr(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
        expand_depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::GlobalRead { name, slot } => {
                self.flatten_call(name, Some(*slot), &[], scope, depth, expand_depth)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.flatten_call(
                name.text,
                Some(*slot),
                arguments,
                scope,
                depth,
                expand_depth,
            ),
            ExprKind::Identifier(name) => {
                self.flatten_call(name, None, &[], scope, depth, expand_depth)
            }
            ExprKind::Call { name, arguments } => {
                self.flatten_call(name.text, None, arguments, scope, depth, expand_depth)
            }
            _ => false,
        }
    }

    fn flatten_binary_or(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depths: (usize, usize),
    ) -> bool {
        let is_or = |e: &Expr<'_>| {
            matches!(
                e.kind,
                ExprKind::Binary { operator, .. } if operator.kind == OperatorKind::Or
            )
        };
        let (name, enclosing) = names;
        let (depth, expand_depth) = depths;
        let left_depth = if is_or(left) { depth } else { depth + 1 };
        let right_depth = if is_or(right) { depth } else { depth + 1 };
        self.flatten(left, scope, name, enclosing, left_depth, expand_depth)
            && self.flatten(right, scope, name, enclosing, right_depth, expand_depth)
    }

    fn bounds_guaranteed_nonempty_pure(
        &self,
        bounds: &'ast [diodor_syntax::Bound<'src>],
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        if bounds.is_empty() {
            return false;
        }
        bounds
            .iter()
            .all(|bound| self.bound_is_nonempty_pure(bound, scope))
    }

    fn bound_is_nonempty_pure(
        &self,
        bound: &'ast diodor_syntax::Bound<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        if domain_is_pure_static(&bound.domain, self.environment, scope, 0) {
            let mut evaluator = Evaluator::new(self.native);
            let res = evaluator.binding_instances(
                std::slice::from_ref(bound),
                scope,
                self.environment,
                bound.span,
                1,
            );
            if !evaluator.take_effects().is_empty() {
                return false;
            }
            return match res {
                Ok(instances) => !instances.is_empty(),
                Err(error) => matches!(error.kind, crate::ErrorKind::WorkLimit),
            };
        }
        if let ExprKind::Prefix { operator, operand } = &strip_groups(&bound.domain).kind
            && operator.kind == OperatorKind::PowerSet
        {
            return expr_is_guaranteed_pure_set(operand, self.environment, scope, self.native, 0);
        }
        false
    }

    fn try_push_split_exists_direct(
        &mut self,
        (expr, bounds, body): (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depth: usize,
    ) -> bool {
        let [bound] = bounds else { return false };
        let diodor_syntax::Binder::Names(bnames) = &bound.binder else {
            return false;
        };
        let [outer_var, inner_var] = bnames.as_slice() else {
            return false;
        };
        let Some(vals) = materialize_static_domain(
            &bound.domain,
            bound.span,
            scope,
            self.environment,
            self.native,
        ) else {
            return false;
        };
        if vals.len() < 3 || vals.len() > 64 {
            return false;
        }
        let saved = (self.actions.len(), self.next_ordinal);
        for val in vals.iter() {
            let inst_scope = scope.extend_one(outer_var.text, Binding::Value(val.clone()));
            if !self.push_one_split_exists(
                (expr, bound, inner_var.text, body),
                &inst_scope,
                names,
                depth + 1,
            ) {
                self.actions.truncate(saved.0);
                self.guard_independent.truncate(saved.0);
                self.next_ordinal = saved.1;
                return false;
            }
        }
        true
    }

    fn push_one_split_exists(
        &mut self,
        (expr, bound, inner_var, body): (
            &'ast Expr<'src>,
            &'ast diodor_syntax::Bound<'src>,
            &'src str,
            &'ast Expr<'src>,
        ),
        inst_scope: &Scope<'ast, 'src>,
        (name, enclosing): (&'src str, &'src str),
        depth: usize,
    ) -> bool {
        let (hoisted, label) = analyze_hoistable_single_var(
            inner_var,
            body,
            self.environment,
            inst_scope,
            self.native,
        );
        let Some(ed) = try_compile_split_exists_direct(
            (bound, inner_var, body),
            hoisted,
            &self.outer_unchanged,
            (self.environment, inst_scope, self.native),
        ) else {
            return false;
        };
        if ed.vm_multi.is_none() || ed.has_repeat {
            return false;
        }
        let (leaf_name, leaf_enclosing, leaf_span) = label.unwrap_or((name, enclosing, expr.span));
        self.push_compiled_leaf(
            CompiledBody::ExistsDirect(Box::new(ed)),
            hoisted,
            inst_scope,
            (leaf_name, leaf_enclosing, leaf_span),
            depth,
        );
        true
    }

    fn try_push_compact_exists(
        &mut self,
        target: (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        instance_count: usize,
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depth: usize,
    ) -> bool {
        if instance_count >= 4
            && super::exists::is_single_powerset_bound(target.1)
            && self.try_push_powerset_exists_direct(target, scope, names, depth)
        {
            return true;
        }
        if instance_count >= 9 && self.try_push_split_exists_direct(target, scope, names, depth) {
            return true;
        }
        instance_count >= 9 && self.try_push_single_var_compact_exists(target, scope, names, depth)
    }

    fn try_push_single_var_compact_exists(
        &mut self,
        (expr, bounds, body): (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depth: usize,
    ) -> bool {
        let [bound] = bounds else { return false };
        let diodor_syntax::Binder::Names(bnames) = &bound.binder else {
            return false;
        };
        let [bound_var] = bnames.as_slice() else {
            return false;
        };
        let mut disjuncts = Vec::new();
        collect_or_disjuncts(body, &mut disjuncts);
        let [disj] = disjuncts.as_slice() else {
            return false;
        };
        let saved = (self.actions.len(), self.next_ordinal);
        if !self.push_one_split_exists((expr, bound, bound_var.text, disj), scope, names, depth + 1)
        {
            self.actions.truncate(saved.0);
            self.guard_independent.truncate(saved.0);
            self.next_ordinal = saved.1;
            return false;
        }
        true
    }

    fn try_push_powerset_exists_direct(
        &mut self,
        (expr, bounds, body): (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        scope: &Scope<'ast, 'src>,
        (name, enclosing): (&'src str, &'src str),
        depth: usize,
    ) -> bool {
        let (hoisted, label) =
            analyze_hoistable_exists(bounds, body, self.environment, scope, self.native);
        let Some(ed) = try_compile_exists_direct(
            expr,
            bounds,
            body,
            (hoisted, true),
            &self.outer_unchanged,
            (self.environment, scope, self.native),
        ) else {
            return false;
        };
        if ed.vm_multi.is_none() {
            return false;
        }
        let (leaf_name, leaf_enclosing, leaf_span) = label.unwrap_or((name, enclosing, expr.span));
        self.push_compiled_leaf(
            CompiledBody::ExistsDirect(Box::new(ed)),
            hoisted,
            scope,
            (leaf_name, leaf_enclosing, leaf_span),
            depth,
        );
        true
    }

    fn push_exists_solver_leaf(
        &mut self,
        (expr, bounds, body): (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depth: usize,
        (hoistable, pure_static_domains): (bool, bool),
    ) {
        let (name, enclosing) = names;
        let (hoisted, label) = if hoistable {
            analyze_hoistable_exists(bounds, body, self.environment, scope, self.native)
        } else {
            (None, None)
        };
        let (leaf_name, leaf_enclosing, leaf_span) = label.unwrap_or((name, enclosing, expr.span));
        let compiled_body = try_compile_exists_direct(
            expr,
            bounds,
            body,
            (hoisted, pure_static_domains),
            &self.outer_unchanged,
            (self.environment, scope, self.native),
        )
        .map_or(CompiledBody::Solver(Goal::Expression(expr)), |ed| {
            CompiledBody::ExistsDirect(Box::new(ed))
        });
        self.push_compiled_leaf(
            compiled_body,
            hoisted,
            scope,
            (leaf_name, leaf_enclosing, leaf_span),
            depth,
        );
    }

    fn flatten_exists(
        &mut self,
        expr: &'ast Expr<'src>,
        bounds: &'ast [diodor_syntax::Bound<'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depths: (usize, usize),
    ) -> bool {
        let remaining = MAX_COMPILED_ACTIONS.saturating_sub(self.actions.len());
        if remaining == 0 {
            return false;
        }
        let (name, enclosing) = names;
        let depth = depths.0;
        let mut evaluator = Evaluator::new(self.native);
        let result =
            evaluator.binding_instances(bounds, scope, self.environment, expr.span, remaining);
        let had_effects = !evaluator.take_effects().is_empty();
        let pure_static_domains = !had_effects
            && bounds
                .iter()
                .all(|bound| domain_is_pure_static(&bound.domain, self.environment, scope, 0));
        match result {
            Ok(instances) if !had_effects => self.flatten_exists_instances(
                (expr, bounds, body),
                instances,
                scope,
                names,
                depths,
                pure_static_domains,
            ),
            Err(error) => {
                let hoistable = (pure_static_domains
                    && matches!(error.kind, crate::ErrorKind::WorkLimit))
                    || self.bounds_guaranteed_nonempty_pure(bounds, scope);
                self.push_exists_solver_leaf(
                    (expr, bounds, body),
                    scope,
                    names,
                    depth,
                    (hoistable, pure_static_domains),
                );
                true
            }
            Ok(_) => {
                self.push_compiled_leaf(
                    CompiledBody::Solver(Goal::Expression(expr)),
                    None,
                    scope,
                    (name, enclosing, expr.span),
                    depth,
                );
                true
            }
        }
    }

    fn flatten_exists_instances(
        &mut self,
        target: (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        instances: Vec<Scope<'ast, 'src>>,
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        depths: (usize, usize),
        pure_static_domains: bool,
    ) -> bool {
        if pure_static_domains
            && self.try_push_compact_exists(target, instances.len(), scope, names, depths.0)
        {
            return true;
        }
        self.unroll_exists_instances(target, instances, scope, names, depths, pure_static_domains)
    }

    fn unroll_exists_instances(
        &mut self,
        (expr, bounds, body): (
            &'ast Expr<'src>,
            &'ast [diodor_syntax::Bound<'src>],
            &'ast Expr<'src>,
        ),
        instances: Vec<Scope<'ast, 'src>>,
        scope: &Scope<'ast, 'src>,
        names: (&'src str, &'src str),
        (depth, expand_depth): (usize, usize),
        pure_static_domains: bool,
    ) -> bool {
        let (name, enclosing) = names;
        let saved = (self.actions.len(), self.next_ordinal);
        let non_empty = !instances.is_empty();
        let unrolled = instances.into_iter().all(|instance_scope| {
            self.flatten(
                body,
                &instance_scope,
                name,
                enclosing,
                depth + 1,
                expand_depth,
            )
        });
        if !unrolled {
            let hit_cap = self.actions.len() >= MAX_COMPILED_ACTIONS;
            self.actions.truncate(saved.0);
            self.guard_independent.truncate(saved.0);
            self.next_ordinal = saved.1;
            if !hit_cap {
                return false;
            }
            let hoistable = pure_static_domains && non_empty;
            self.push_exists_solver_leaf(
                (expr, bounds, body),
                scope,
                names,
                depth,
                (hoistable, pure_static_domains),
            );
        }
        true
    }

    fn flatten_call(
        &mut self,
        op_name: &'src str,
        slot: Option<usize>,
        arguments: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        depth: usize,
        expand_depth: usize,
    ) -> bool {
        if scope.lookup(op_name).is_some() {
            return false;
        }
        let Some(operator) = resolve_global_operator(self.environment, op_name, slot) else {
            return false;
        };
        let Target::Definition { parameters, body } = operator.target else {
            return false;
        };
        if parameters.len() != arguments.len()
            || !parameters
                .iter()
                .all(|param| matches!(param, Parameter::Value(_)))
        {
            return false;
        }
        let Some(call_scope) =
            self.bind_constant_args(&operator.scope, parameters, arguments, scope)
        else {
            return false;
        };
        let next_depth = depth + 1;
        if is_expandable_body(body) {
            self.flatten(
                body,
                &call_scope,
                op_name,
                op_name,
                next_depth,
                expand_depth + 1,
            )
        } else if is_leaf_action_expr(body) {
            self.push_leaf(body, &call_scope, op_name, op_name, next_depth);
            true
        } else {
            false
        }
    }

    fn bind_constant_args(
        &self,
        closure_scope: &Scope<'ast, 'src>,
        parameters: crate::environment::Parameters<'ast, 'src>,
        arguments: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
    ) -> Option<Scope<'ast, 'src>> {
        if parameters.len() == 0 {
            return Some(closure_scope.clone());
        }
        let empty = ValueFrame::new();
        let mut evaluator = Evaluator::new(self.native);
        let mut bindings = Vec::with_capacity(parameters.len());
        for (param, arg) in parameters.iter().zip(arguments.iter()) {
            let value = match &arg.kind {
                ExprKind::Identifier(name)
                | ExprKind::StateRead { name, .. }
                | ExprKind::GlobalRead { name, .. }
                    if let Some(Lookup::Binding(Binding::Value(val))) =
                        caller_scope.lookup(name) =>
                {
                    val.clone()
                }
                _ => {
                    let context = Context::new(self.environment, &empty);
                    let val = evaluator
                        .run(context)
                        .finite(arg, crate::View::default().in_scope(caller_scope))
                        .ok()?;
                    if !evaluator.take_effects().is_empty() {
                        return None;
                    }
                    val
                }
            };
            bindings.push((param.name(), Binding::Value(value)));
        }
        if bindings.len() == 1
            && let Some((name, binding)) = bindings.pop()
        {
            return Some(closure_scope.extend_one(name, binding));
        }
        Some(closure_scope.extend(bindings))
    }

    fn push_compiled_leaf(
        &mut self,
        mut compiled_body: CompiledBody<'ast, 'src>,
        mut leading_guard: Option<&'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        label: (&'src str, &'src str, Span),
        depth: usize,
    ) {
        let (name, enclosing, span) = label;
        let ordinal = self.next_ordinal;
        self.next_ordinal += 1;
        if !self.prune_constant_guard(&mut leading_guard, &mut compiled_body, scope) {
            return;
        }
        let independent = leading_guard.is_some_and(|guard| is_scope_independent(guard, scope));
        let compiled_guard =
            leading_guard.map(|guard| compile_guard(guard, self.environment, scope, self.native));
        let leading_guard_vm = compiled_guard.as_ref().and_then(|guard| {
            guard
                .kind
                .contains_expr()
                .then(|| {
                    crate::vm::compile_predicate(
                        guard.expr,
                        self.environment,
                        scope,
                        self.native,
                        false,
                    )
                })
                .flatten()
        });
        let leading_guard_cache = compiled_guard.as_ref().and_then(|guard| {
            guard
                .kind
                .contains_expr()
                .then(|| analyze_guard_cache(guard.expr, self.environment, scope))
                .flatten()
        });
        let (solver_multi_vm, solver_prefix_vm) =
            self.compile_leaf_solver_vms(&compiled_body, scope);
        let idx = self.actions.len();
        self.actions.push(CompiledAction {
            action: Action {
                name,
                enclosing,
                span,
                ordinal,
            },
            scope: scope.clone(),
            depth,
            leading_guard: compiled_guard,
            leading_guard_vm,
            leading_guard_cache,
            dense_guard_idx: None,
            solver_prefix_vm,
            solver_multi_vm,
            skip_on_false: idx + 1,
            skip_fast_only: false,
            same_guard_mask: ActionMask::default(),
            same_guard_fast_only: true,
            false_implies_mask: ActionMask::default(),
            first_guard_true_skip_mask: ActionMask::default(),
            body: compiled_body,
            outer_unchanged: self.outer_unchanged_slots(),
            unchanged_later: self.outer_unchanged.later,
        });
        self.guard_independent.push(independent);
    }

    fn compile_leaf_solver_vms(
        &self,
        compiled_body: &CompiledBody<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> (
        Option<crate::vm::VmMultiAction>,
        Option<crate::vm::VmProgram>,
    ) {
        let CompiledBody::Solver(goal) = compiled_body else {
            return (None, None);
        };
        let multi = try_compile_solver_multi_vm(
            *goal,
            &self.outer_unchanged,
            self.environment,
            scope,
            self.native,
        );
        let prefix = multi
            .is_none()
            .then(|| compile_solver_prefix_vm(*goal, self.environment, scope, self.native))
            .flatten();
        (multi, prefix)
    }

    fn compile_leaf_body(
        &self,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> (Option<&'ast Expr<'src>>, CompiledBody<'ast, 'src>) {
        if let Some((guard, mut ops)) = compile_direct(
            body,
            DirectCtx {
                env: self.environment,
                native: self.native,
                bound_domains: &[],
                allow_exists_count: true,
            },
            scope,
            &self.outer_unchanged,
        ) {
            let fallback = if let Some(g) = guard {
                let (split_guard, split_goal) =
                    split_leading_guard(body, self.environment, scope, self.native);
                if split_guard.is_some_and(|sg| std::ptr::eq(sg, g)) {
                    split_goal
                } else {
                    Goal::Expression(body)
                }
            } else {
                Goal::Expression(body)
            };
            let has_exists_count = ops_has_exists_count(&ops);
            specialize_direct_ops(&mut ops, self.environment, scope, self.native);
            (
                guard,
                CompiledBody::Direct {
                    ops,
                    fallback,
                    cache: None,
                    vm: None,
                    has_exists_count,
                },
            )
        } else {
            let (guard, goal) = split_leading_guard(body, self.environment, scope, self.native);
            (guard, CompiledBody::Solver(goal))
        }
    }

    fn push_leaf(
        &mut self,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        name: &'src str,
        enclosing: &'src str,
        depth: usize,
    ) {
        let (leading_guard, compiled_body) = self.compile_leaf_body(body, scope);
        self.push_compiled_leaf(
            compiled_body,
            leading_guard,
            scope,
            (name, enclosing, body.span),
            depth,
        );
    }

    fn prune_constant_guard(
        &self,
        leading_guard: &mut Option<&'ast Expr<'src>>,
        compiled_body: &mut CompiledBody<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> bool {
        while let Some(guard) = *leading_guard {
            let Some(constant) = self.eval_constant_guard(guard, scope) else {
                break;
            };
            if !constant {
                return false;
            }
            if let CompiledBody::Direct { ops, .. } = compiled_body {
                *leading_guard = match ops.first() {
                    Some(DirectOp::Guard(next_guard)) => {
                        let next_guard = next_guard.expr;
                        ops.remove(0);
                        Some(next_guard)
                    }
                    _ => None,
                };
            } else {
                *leading_guard = None;
                break;
            }
        }
        if let CompiledBody::Direct { ops, vm, .. } = compiled_body
            && vm.is_none()
            && ops_needs_vm(ops)
        {
            *vm = crate::vm::compile_direct_action(ops, self.environment, scope, self.native)
                .map(Box::new);
        }
        true
    }

    fn eval_constant_guard(
        &self,
        guard: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<bool> {
        if let super::super::compiled_fast::GuardKind::ConstBool(b) =
            compile_guard(guard, self.environment, scope, self.native).kind
        {
            return Some(b);
        }
        if !expr_is_constant(guard, self.environment, scope) {
            return None;
        }
        let empty = ValueFrame::new();
        let context = Context::new(self.environment, &empty);
        let mut evaluator = Evaluator::new(self.native);
        let value = evaluator
            .run(context)
            .boolean(guard, crate::View::default().in_scope(scope))
            .ok()?;
        if !evaluator.take_effects().is_empty() {
            return None;
        }
        Some(value)
    }
}

/// Whether one of the actions in `expr` is a call with an argument that branches.
fn calls_with_branches<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
) -> bool {
    let any = |expr: &'ast Expr<'src>| calls_with_branches(expr, environment, scope);
    match &expr.kind {
        ExprKind::Group(inner) => any(inner),
        ExprKind::Let { definitions, body } => {
            calls_with_branches(body, environment, &scope.with_definitions(definitions))
        }
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => items.iter().any(|item| any(&item.operand)),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => any(left) || any(right),
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            body,
            ..
        } => any(body),
        _ => has_branching_argument(expr, environment, scope),
    }
}

const fn is_leaf_action_expr(expr: &Expr<'_>) -> bool {
    matches!(
        expr.kind,
        ExprKind::Junction {
            kind: OperatorKind::And,
            ..
        } | ExprKind::Binary {
            operator: diodor_syntax::Operator {
                kind: OperatorKind::And | OperatorKind::Equal,
                ..
            },
            ..
        } | ExprKind::Let { .. }
            | ExprKind::If { .. }
            | ExprKind::Case { .. }
    )
}

const fn is_expandable_body(expr: &Expr<'_>) -> bool {
    matches!(
        expr.kind,
        ExprKind::Group(_)
            | ExprKind::Junction {
                kind: OperatorKind::Or | OperatorKind::And,
                ..
            }
            | ExprKind::Binary {
                operator: diodor_syntax::Operator {
                    kind: OperatorKind::Or | OperatorKind::And,
                    ..
                },
                ..
            }
            | ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                ..
            }
            | ExprKind::If { .. }
            | ExprKind::Call { .. }
            | ExprKind::GlobalCall { .. }
            | ExprKind::Identifier(_)
            | ExprKind::GlobalRead { .. }
    )
}

fn collect_or_disjuncts<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &strip_groups(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Or => {
            collect_or_disjuncts(left, out);
            collect_or_disjuncts(right, out);
        }
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items,
        } => {
            for item in items {
                collect_or_disjuncts(&item.operand, out);
            }
        }
        _ => out.push(expr),
    }
}
