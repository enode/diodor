use diodor_syntax::{ActionKind, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};

use super::super::Action;
use super::super::ways::any_branches;
use super::{
    Alternatives, Choice, Goal, Halt, Mode, ProductAlternatives, SearchResult, Site, Solver, Walk,
};
use crate::builtins::Builtin;
use crate::environment::{Binding, BindingId, Scope, Target};
use crate::error::Result as EvalResult;
use crate::operators::Lookup;
use crate::{ErrorKind, EvalError, MAX_DEPTH, OperatorClosure, ValueFrame, View, arity};

impl<'ast, 'src, B> Solver<'_, '_, '_, 'ast, 'src, B> {
    pub(super) fn search(
        &mut self,
        goal: Goal<'ast, 'src>,
        site: Site<'ast, 'src>,
        state: ValueFrame,
    ) -> SearchResult<B> {
        let mut next_walk = Some(Walk {
            state,
            head: Some((goal, site)),
            tail: None,
        });
        while let Some(mut walk) = next_walk {
            // After a goal succeeds, its sibling resumes at the saved depth
            // and scope, with the assignments made on the current branch.
            let mut failed = false;
            while let Some((goal, site)) = walk.pop() {
                if !self.step(goal, site, &mut walk)? {
                    failed = true;
                    break;
                }
            }
            if !failed {
                self.candidate(&walk.state)?;
            }
            drop(walk);
            next_walk = self.backtrack()?;
        }
        Ok(())
    }

    /// Drop values read from a candidate state that is being abandoned.
    pub(super) fn forget_candidate(&mut self) {
        if self.mode == Mode::Predicate {
            return;
        }
        self.binding_cache.clear();
        self.evaluator.primed_state_op_cache.clear();
        if self.mode == Mode::Init {
            self.evaluator.state_op_cache.clear();
            self.evaluator.state_call_cache.clear();
        }
    }

    fn backtrack(&mut self) -> Result<Option<Walk<'ast, 'src>>, Halt<B>> {
        while let Some(mut choice) = self.choices.pop() {
            self.forget_candidate();
            let walk = match &mut choice.alternatives {
                Alternatives::Goal(goal, site) => {
                    choice.walk.push(*goal, site.clone());
                    choice.walk
                }
                Alternatives::Bind {
                    name,
                    members,
                    site,
                } => {
                    let Some(member) =
                        self.scalar(&choice.walk, site, |run, _| members.next(run))?
                    else {
                        continue;
                    };
                    let name = *name;
                    let mut branch = if members.is_empty() {
                        choice.walk
                    } else {
                        let branch = choice.walk.clone();
                        self.choices.push(choice);
                        branch
                    };
                    branch.state.assign(name, member);
                    branch
                }
                Alternatives::SingleBind {
                    name,
                    members,
                    body,
                    site,
                } => {
                    let Some(member) =
                        self.scalar(&choice.walk, site, |run, _| members.next(run))?
                    else {
                        continue;
                    };
                    let scope = site.scope.extend_one(name, Binding::Value(member));
                    let body = *body;
                    let next_site = Site {
                        scope,
                        ..site.clone()
                    };
                    let mut branch = if members.is_empty() {
                        choice.walk
                    } else {
                        let branch = choice.walk.clone();
                        self.choices.push(choice);
                        branch
                    };
                    branch.push(body, next_site);
                    branch
                }
                Alternatives::Product(inner) => {
                    let ProductAlternatives {
                        product,
                        patterns,
                        body,
                        site,
                    } = inner.as_mut();
                    let scope = self.scalar(&choice.walk, site, |run, _| {
                        let Some(items) =
                            product.next(run, |i, item| patterns[i].validate(item))?
                        else {
                            return Ok(None);
                        };
                        let bindings = patterns
                            .iter()
                            .zip(items)
                            .flat_map(|(pattern, item)| pattern.bindings(item));
                        Ok(Some(site.scope.extend(bindings)))
                    })?;
                    let Some(scope) = scope else {
                        continue;
                    };
                    let mut branch = choice.walk.clone();
                    branch.push(
                        *body,
                        Site {
                            scope,
                            ..site.clone()
                        },
                    );
                    self.choices.push(choice);
                    branch
                }
                Alternatives::StagedExists(_) => {
                    let Some(branch) = self.advance_staged_exists(choice)? else {
                        continue;
                    };
                    branch
                }
            };
            return Ok(Some(walk));
        }
        Ok(None)
    }

    fn advance_staged_exists(
        &mut self,
        mut choice: Choice<'ast, 'src>,
    ) -> Result<Option<Walk<'ast, 'src>>, Halt<B>> {
        let Alternatives::StagedExists(staged) = &mut choice.alternatives else {
            return Ok(None);
        };
        let site = staged.site.clone();
        let Some((scope, use_full_body)) =
            self.scalar(&choice.walk, &site, |run, _| staged.next(run))?
        else {
            return Ok(None);
        };
        let next_site = Site { scope, ..site };
        let mut branch = choice.walk.clone();
        if use_full_body {
            branch.push(Goal::Expression(staged.plan.original_body), next_site);
        } else {
            for &expr in staged.plan.remaining.iter().rev() {
                branch.push(Goal::Expression(expr), next_site.clone());
            }
        }
        self.choices.push(choice);
        Ok(Some(branch))
    }

    pub(super) fn defer(
        &mut self,
        walk: &Walk<'ast, 'src>,
        alternatives: Alternatives<'ast, 'src>,
    ) {
        self.choices.push(Choice {
            walk: walk.clone(),
            alternatives,
        });
    }

    // False ends this walk. A binding can schedule alternatives before yielding
    // to backtracking, while a failed predicate simply discards this walk.
    const fn goal_span(&self, goal: Goal<'ast, 'src>) -> diodor_syntax::Span {
        match goal {
            Goal::Expression(expr)
            | Goal::Unchanged(expr)
            | Goal::Changed(expr)
            | Goal::Predicate(expr, _) => expr.span,
            Goal::Angle { action, .. } => action.span,
            Goal::Exists { body, .. } | Goal::SingleExists { body, .. } => body.span,
            Goal::Junction(_, _) => self.action.span,
        }
    }

    fn step(
        &mut self,
        goal: Goal<'ast, 'src>,
        site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        let span = self.goal_span(goal);
        if site.depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit).into());
        }
        self.spend(span)?;
        match goal {
            Goal::Expression(expr) => return self.expression(expr, site, walk),
            Goal::Angle { action, subscript } => Self::angle(action, subscript, site, walk),
            Goal::Junction([first, rest @ ..], kind) => {
                if !rest.is_empty() {
                    let remaining = Goal::Junction(rest, kind);
                    if kind == OperatorKind::And {
                        walk.push(remaining, site.clone());
                    } else {
                        self.defer(walk, Alternatives::Goal(remaining, site.clone()));
                    }
                }
                if site.depth >= MAX_DEPTH {
                    return Err(EvalError::new(first.operand.span, ErrorKind::DepthLimit).into());
                }
                self.spend(first.operand.span)?;
                return self.expression(&first.operand, site, walk);
            }
            Goal::Unchanged(expr) => return self.unchanged(expr, &site, walk),
            Goal::Changed(expr) => {
                return Ok(!self.scalar(walk, &site, |run, view| run.unchanged(expr, view))?);
            }
            Goal::Exists {
                bounds,
                body,
                primed,
            } => return self.bounds(bounds, Goal::Predicate(body, primed), site, walk, primed),
            Goal::SingleExists {
                var,
                domain,
                span,
                body,
            } => {
                return self.single_bound(
                    (var, domain, span),
                    Goal::Expression(body),
                    site.nested(),
                    walk,
                    false,
                );
            }
            Goal::Predicate(expr, primed) => {
                return self.scalar(walk, &site, |run, view| {
                    run.boolean(expr, View { primed, ..view })
                });
            }
            Goal::Junction([], _) => {}
        }
        Ok(true)
    }

    fn expression(
        &mut self,
        expr: &'ast Expr<'src>,
        mut site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        // Once a state is complete, TLC tests what is left instead of making
        // the state again for each way in which it holds.
        let tested = match self.mode {
            Mode::Init => true,
            Mode::Next => !self.assigns_later && has_alternatives(expr),
            _ => false,
        };
        if tested
            && self
                .context
                .environment
                .variables
                .first_missing(&walk.state)
                .is_none()
        {
            self.finish_action(&mut site);
            return self.eval_predicate_inline(expr, &site, walk);
        }
        self.split_expression(expr, site, walk)
    }

    fn split_expression(
        &mut self,
        expr: &'ast Expr<'src>,
        mut site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        use ExprKind::{Binary, Call, Group, Identifier, Junction, Let, Quantifier};
        use OperatorKind::{Implies, Or};

        if let Some(name) = site.discover {
            self.action = Action {
                name,
                enclosing: site.enclosing,
                span: expr.span,
                ordinal: self.next_ordinal,
            };
        }
        match &expr.kind {
            Group(inner) => return self.eval_expr_inline(inner, site.nested(), walk),
            Binary {
                left,
                operator,
                right,
            } if operator.kind == Or => {
                let right_site = infix_operand(&site, right, Or);
                self.defer(
                    walk,
                    Alternatives::Goal(Goal::Expression(right), right_site),
                );
                return self.eval_expr_inline(left, infix_operand(&site, left, Or), walk);
            }
            Junction { kind: Or, items } => {
                walk.push(Goal::Junction(items, Or), site.nested());
                return Ok(true);
            }
            Binary {
                left,
                operator,
                right,
            } if operator.kind == Implies => {
                // The RHS branches belong to this action.
                self.finish_action(&mut site);
                let child = site.nested();
                // Keep the predicate step and scalar implication charges before the guard.
                self.spend(expr.span)?;
                if self.scalar(walk, &child, |run, view| {
                    run.spend(1, expr.span)?;
                    run.boolean(left, view)
                })? {
                    return self.eval_expr_inline(right, child, walk);
                }
                return Ok(true);
            }
            Let { definitions, body } => {
                let scope = site.scope.with_definitions(definitions);
                return self.eval_expr_inline(
                    body,
                    Site {
                        scope,
                        ..site.nested()
                    },
                    walk,
                );
            }
            Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                if site.discover.is_some()
                    && !self.constant_inputs(
                        bounds.iter().map(|bound| &bound.domain),
                        &site.scope,
                        site.depth + 1,
                    )?
                {
                    self.finish_action(&mut site);
                }
                return self.bounds(bounds, Goal::Expression(body), site.nested(), walk, false);
            }
            Identifier(name) | ExprKind::StateRead { name, .. } => {
                return self.reference(expr, name, None, &[], site, walk);
            }
            ExprKind::GlobalRead { name, slot } => {
                return self.reference(expr, name, Some(*slot), &[], site, walk);
            }
            Call { name, arguments } => {
                return self.reference(expr, name.text, None, arguments, site, walk);
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                return self.reference(expr, name.text, Some(*slot), arguments, site, walk);
            }
            _ => self.finish_action(&mut site),
        }
        self.solve_expression(expr, &site, walk)
    }

    fn eval_expr_inline(
        &mut self,
        expr: &'ast Expr<'src>,
        site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        if site.depth >= MAX_DEPTH {
            return Err(EvalError::new(expr.span, ErrorKind::DepthLimit).into());
        }
        self.spend(expr.span)?;
        self.expression(expr, site, walk)
    }

    fn eval_unchanged_inline(
        &mut self,
        operand: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        if site.depth >= MAX_DEPTH {
            return Err(EvalError::new(operand.span, ErrorKind::DepthLimit).into());
        }
        self.spend(operand.span)?;
        self.unchanged(operand, site, walk)
    }

    fn eval_predicate_inline(
        &mut self,
        expr: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        if site.depth >= MAX_DEPTH {
            return Err(EvalError::new(expr.span, ErrorKind::DepthLimit).into());
        }
        self.spend(expr.span)?;
        self.scalar(walk, site, |run, view| run.boolean(expr, view))
    }

    fn solve_expression(
        &mut self,
        expr: &'ast Expr<'src>,
        site: &Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        use ExprKind::{Action, Binary, Case, If, Junction, Prefix, Quantifier};
        use OperatorKind::{And, Equal, In, Unchanged};

        let child = site.nested();
        match &expr.kind {
            Binary {
                left,
                operator,
                right,
            } if operator.kind == And => {
                walk.push(Goal::Expression(right), infix_operand(site, right, And));
                return self.eval_expr_inline(left, infix_operand(site, left, And), walk);
            }
            Junction { kind: And, items } => walk.push(Goal::Junction(items, And), child),
            Binary {
                left,
                operator,
                right,
            } if matches!(operator.kind, Equal | In) => {
                let (target, slot, primed) =
                    self.state_reference(left, &child.scope, child.depth)?;
                if let Some(name) = target
                    && primed == (self.mode != Mode::Init)
                {
                    let already_bound = slot.map_or_else(
                        || walk.state.contains_key(name),
                        |index| walk.state.get_slot(index).is_some(),
                    );
                    if !already_bound {
                        return self.bind(name, slot, operator.kind, right, &child, walk);
                    }
                }
                return self.eval_predicate_inline(expr, site, walk);
            }
            If {
                condition,
                then_branch,
                else_branch,
            } => {
                let branch =
                    if self.scalar(walk, &child, |run, view| run.boolean(condition, view))? {
                        then_branch
                    } else {
                        else_branch
                    };
                walk.push(Goal::Expression(branch), child);
            }
            Case { arms, other } => {
                for arm in arms {
                    if self.scalar(walk, &child, |run, view| run.boolean(&arm.condition, view))? {
                        walk.push(Goal::Expression(&arm.value), child);
                        return Ok(true);
                    }
                }
                let branch = other
                    .as_deref()
                    .ok_or_else(|| EvalError::new(expr.span, ErrorKind::NoCaseArm))?;
                walk.push(Goal::Expression(branch), child);
            }
            Prefix { operator, operand } if operator.kind == Unchanged => {
                return self.eval_unchanged_inline(operand, &child, walk);
            }
            Action {
                kind,
                actions,
                subscript,
            } => {
                let [action] = actions.as_slice() else {
                    return Err(EvalError::new(
                        expr.span,
                        ErrorKind::Unsupported("multiple angle actions"),
                    )
                    .into());
                };
                match kind {
                    ActionKind::Square => {
                        self.defer(
                            walk,
                            Alternatives::Goal(Goal::Unchanged(subscript), child.clone()),
                        );
                        walk.push(Goal::Expression(action), child);
                    }
                    ActionKind::Angle => Self::angle(action, subscript, child, walk),
                }
            }
            Quantifier {
                kind: QuantifierKind::Exists,
                ..
            } => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("unbounded existential relation"),
                )
                .into());
            }
            _ => return self.eval_predicate_inline(expr, site, walk),
        }
        Ok(true)
    }

    fn angle(
        action: &'ast Expr<'src>,
        subscript: &'ast Expr<'src>,
        site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) {
        walk.push(Goal::Changed(subscript), site.clone());
        walk.push(Goal::Expression(action), site);
    }

    const fn finish_action(&mut self, site: &mut Site<'ast, 'src>) {
        if site.discover.take().is_some() {
            self.next_ordinal += 1;
        }
    }

    fn lookup_reference<'a>(
        &'a self,
        scope: &'a Scope<'ast, 'src>,
        name: &str,
        slot: Option<usize>,
    ) -> Option<Lookup<'a, 'ast, 'src>> {
        if let Some(binding) = scope.lookup(name) {
            return Some(binding);
        }
        let environment = self.context.environment;
        if let Some(slot) = slot
            && let Some(binding) = environment.global_slot(name, slot)
        {
            if let Some(value) = &binding.constant {
                return Some(Lookup::Constant(value));
            }
            return binding
                .operator
                .as_ref()
                .map(|operator| Lookup::Operator(std::borrow::Cow::Borrowed(operator)));
        }
        environment.lookup(None, name)
    }

    fn reference(
        &mut self,
        expr: &'ast Expr<'src>,
        name: &'src str,
        slot: Option<usize>,
        arguments: &'ast [Expr<'src>],
        mut site: Site<'ast, 'src>,
        walk: &mut Walk<'ast, 'src>,
    ) -> Result<bool, Halt<B>> {
        let mut has_values = false;
        let closure = match self.lookup_reference(&site.scope, name, slot) {
            Some(Lookup::Binding(Binding::Expression {
                expr: actual,
                scope,
                ..
            })) => {
                arity(0, arguments.len(), expr.span)?;
                let actual = *actual;
                let scope = scope.clone();
                self.finish_action(&mut site);
                return self.eval_expr_inline(
                    actual,
                    Site {
                        scope,
                        ..site.nested()
                    },
                    walk,
                );
            }
            Some(Lookup::Binding(Binding::Operator(operator))) => {
                let operator = operator.clone();
                self.finish_action(&mut site);
                operator
            }
            Some(Lookup::Operator(operator)) => {
                let operator = operator.into_owned();
                arity(operator.arity(), arguments.len(), expr.span)?;
                has_values = self.split_call(&operator, (name, slot), arguments, &mut site)?;
                operator
            }
            _ => {
                self.finish_action(&mut site);
                return self.eval_predicate_inline(expr, &site, walk);
            }
        };
        arity(closure.arity(), arguments.len(), expr.span)?;
        match closure.target {
            Target::Definition { parameters, body } => {
                let scope = if parameters.len() == 0 {
                    closure.scope
                } else if has_values {
                    let values = self.scalar(walk, &site, |run, view| {
                        run.values(parameters, arguments, view)
                    })?;
                    closure.scope.extend(values)
                } else if parameters.len() == 1
                    && closure.scope.is_empty()
                    && let Some(crate::Parameter::Value(param_name)) = parameters.iter().next()
                    && let [arg] = arguments
                    && let ExprKind::Identifier(arg_name) = arg.kind
                {
                    if param_name == arg_name && site.scope.is_single_value_binding(param_name) {
                        site.scope.clone()
                    } else if let Some(Lookup::Binding(Binding::Value(val))) =
                        site.scope.lookup(arg_name)
                    {
                        Scope::default().extend_one(param_name, Binding::Value(val.clone()))
                    } else {
                        self.scalar(walk, &site, |run, view| {
                            run.application_scope(&closure, parameters, arguments, view)
                        })?
                    }
                } else {
                    self.scalar(walk, &site, |run, view| {
                        run.application_scope(&closure, parameters, arguments, view)
                    })?
                };
                self.eval_expr_inline(
                    body,
                    Site {
                        scope,
                        ..site.nested()
                    },
                    walk,
                )
            }
            Target::Builtin(_) | Target::Function { .. } => {
                self.finish_action(&mut site);
                self.eval_predicate_inline(expr, &site, walk)
            }
        }
    }

    /// Go on splitting the relation into actions in a called operator, if its
    /// arguments are constant. TLC evaluates them then, so none of them branches.
    /// Returns whether one of them would.
    fn split_call(
        &mut self,
        operator: &OperatorClosure<'ast, 'src>,
        (name, slot): (&'src str, Option<usize>),
        arguments: &'ast [Expr<'src>],
        site: &mut Site<'ast, 'src>,
    ) -> EvalResult<bool> {
        let Target::Definition { parameters, .. } = operator.target else {
            return Ok(false);
        };
        if site.discover.is_none() {
            return Ok(false);
        }
        self.action.name = name;
        if !self.constant_inputs(arguments.iter(), &site.scope, site.depth + 1)?
            || !parameters
                .iter()
                .all(|parameter| matches!(parameter, crate::Parameter::Value(_)))
        {
            self.finish_action(site);
            return Ok(false);
        }
        site.discover = Some(name);
        let environment = self.context.environment;
        let is_global = slot.is_some_and(|slot| {
            environment
                .global_slot(name, slot)
                .is_some_and(|binding| binding.operator.is_some())
        }) || environment.operator(name).is_some();
        if is_global {
            site.enclosing = name;
        }
        Ok(any_branches(arguments, environment, &site.scope))
    }

    fn constant_inputs(
        &mut self,
        expressions: impl IntoIterator<Item = &'ast Expr<'src>>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> EvalResult<bool> {
        for expression in expressions {
            if !self.constant_actual(expression, scope, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    // State-dependent actuals and higher-order calls keep their call-site
    // label. Discovery inspects syntax without evaluating an unused actual.
    fn constant_actual(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> EvalResult<bool> {
        if depth >= MAX_DEPTH {
            return Ok(false);
        }
        self.spend(expr.span)?;
        let nested = depth + 1;
        Ok(match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. } => true,
            ExprKind::Group(inner) => self.constant_actual(inner, scope, nested)?,
            ExprKind::Set(items) | ExprKind::Tuple(items) => {
                self.constant_inputs(items, scope, nested)?
            }
            ExprKind::RecordSet(fields) => {
                self.constant_inputs(fields.iter().map(|field| &field.value), scope, nested)?
            }
            ExprKind::Binary { left, right, .. } => {
                self.constant_inputs([left.as_ref(), right.as_ref()], scope, nested)?
            }
            ExprKind::Identifier(name)
            | ExprKind::StateRead { name, .. }
            | ExprKind::GlobalRead { name, .. } => self.constant_call(name, &[], scope, nested)?,
            ExprKind::Call { name, arguments }
            | ExprKind::GlobalCall {
                name, arguments, ..
            } => self.constant_call(name.text, arguments, scope, nested)?,
            _ => false,
        })
    }

    fn constant_call(
        &mut self,
        name: &str,
        arguments: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> EvalResult<bool> {
        match self.context.environment.lookup(Some(scope), name) {
            Some(Lookup::Constant(_) | Lookup::Binding(Binding::Value(_))) => {
                Ok(arguments.is_empty())
            }
            Some(Lookup::Binding(Binding::Expression { expr, scope, .. }))
                if arguments.is_empty() =>
            {
                self.constant_actual(expr, scope, depth)
            }
            Some(Lookup::Operator(operator)) => match operator.target {
                Target::Builtin(builtin)
                    if !matches!(
                        builtin,
                        Builtin::Print
                            | Builtin::PrintT
                            | Builtin::Assert
                            | Builtin::Unsupported(..)
                    ) =>
                {
                    self.constant_inputs(arguments, scope, depth)
                }
                Target::Definition { parameters, body }
                    if parameters.len() == arguments.len()
                        && parameters
                            .iter()
                            .all(|parameter| matches!(parameter, crate::Parameter::Value(_))) =>
                {
                    let bindings = parameters.iter().zip(arguments).map(|(parameter, expr)| {
                        (
                            parameter.name(),
                            Binding::Expression {
                                expr,
                                scope: scope.clone(),
                                id: BindingId::fresh(),
                            },
                        )
                    });
                    self.constant_actual(body, &operator.scope.extend(bindings), depth)
                }
                _ => Ok(false),
            },
            _ => Ok(false),
        }
    }
}

// Infix chains have a binary AST but visit a flat sequence of siblings.
// Explicit groups and different operators still introduce nesting.
fn infix_operand<'ast, 'src>(
    site: &Site<'ast, 'src>,
    expr: &Expr<'src>,
    kind: OperatorKind,
) -> Site<'ast, 'src> {
    if matches!(&expr.kind, ExprKind::Binary { operator, .. } if operator.kind == kind) {
        site.clone()
    } else {
        site.nested()
    }
}

/// Whether the solver follows several ways in which an expression can hold.
const fn has_alternatives(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Binary { operator, .. } => {
            matches!(operator.kind, OperatorKind::Or | OperatorKind::Implies)
        }
        ExprKind::Junction { kind, .. } => matches!(kind, OperatorKind::Or),
        ExprKind::Quantifier { kind, .. } => matches!(kind, QuantifierKind::Exists),
        ExprKind::Case { .. }
        | ExprKind::Action {
            kind: ActionKind::Square,
            ..
        } => true,
        _ => false,
    }
}
