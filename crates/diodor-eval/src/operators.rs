use std::borrow::Cow;
use std::sync::Arc;

use diodor_syntax::{
    Expr, ExprKind, LocalDefinition, LocalDefinitionKind, Operator, OperatorKind, OperatorName,
    Span,
};

use crate::builtins::Builtin;
use crate::environment::{
    Binding, BindingId, Datum, Environment, Parameters, Scope, ScopeBindings, ScopeFrame, Target,
    name_mask_bit, next_binding_instance,
};
use diodor_values::Value;

use crate::error::{At as _, Result};
use crate::{ErrorKind, EvalError, OperatorClosure, Run, View, arity};

pub(crate) fn canonical_symbol(name: &str) -> &str {
    canonical_alias(name).unwrap_or(name)
}

fn canonical_alias(name: &str) -> Option<&'static str> {
    match name {
        "<=" | "=<" => Some(r"\leq"),
        ">=" => Some(r"\geq"),
        r"\circ" => Some(r"\o"),
        _ => None,
    }
}

pub(crate) fn symbol(op: Operator<'_>) -> &str {
    canonical_symbol(op.text)
}

fn local_name(name: OperatorName<'_>) -> &str {
    match name {
        OperatorName::Named(name) => name.text,
        OperatorName::Symbolic(op) => symbol(op),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Locals<'ast, 'src> {
    all: &'ast [LocalDefinition<'src>],
    visible: usize,
    instance: u64,
}

impl<'ast, 'src> Locals<'ast, 'src> {
    pub(crate) fn visible_defs(&self) -> &'ast [LocalDefinition<'src>] {
        &self.all[..self.visible]
    }
}

pub(crate) enum Lookup<'a, 'ast, 'src> {
    Binding(&'a Binding<'ast, 'src>),
    Constant(&'a Value),
    Operator(Cow<'a, OperatorClosure<'ast, 'src>>),
    UnsupportedLocal,
}

pub(crate) enum EvalLookup<'a, 'ast, 'src> {
    Binding(&'a Binding<'ast, 'src>),
    LocalNullary {
        id: BindingId,
        body: &'ast Expr<'src>,
        locals: &'a Locals<'ast, 'src>,
        outer: &'a Scope<'ast, 'src>,
        visible: usize,
    },
    Operator(Cow<'a, OperatorClosure<'ast, 'src>>),
    UnsupportedLocal,
}

impl<'ast, 'src> Scope<'ast, 'src> {
    /// Enter one lexical LET instance and its visible definition prefixes.
    #[must_use]
    pub fn with_definitions(&self, definitions: &'ast [LocalDefinition<'src>]) -> Self {
        self.with_locals(Locals {
            all: definitions,
            visible: definitions.len(),
            instance: next_binding_instance(),
        })
    }

    fn with_locals(&self, locals: Locals<'ast, 'src>) -> Self {
        if locals.visible == 0 {
            return self.clone();
        }
        let mut names_mask = self.names_mask();
        for definition in &locals.all[..locals.visible] {
            match &definition.kind {
                LocalDefinitionKind::Operator { name, .. } => {
                    names_mask |= name_mask_bit(local_name(*name));
                }
                LocalDefinitionKind::Function { name, .. } => {
                    names_mask |= name_mask_bit(name.text);
                }
                LocalDefinitionKind::Recursive(signatures) => {
                    for formal in signatures {
                        names_mask |= name_mask_bit(local_name(formal.name));
                    }
                }
                LocalDefinitionKind::Instance { .. } => {}
            }
        }
        Self(Some(Arc::new(ScopeFrame {
            parent: self.clone(),
            bindings: ScopeBindings::Empty,
            locals: Some(locals),
            names_mask,
        })))
    }

    #[inline]
    pub(crate) fn lookup(&self, name: &str) -> Option<Lookup<'_, 'ast, 'src>> {
        let frame = self.0.as_deref()?;
        let bit = name_mask_bit(name);
        if (frame.names_mask & bit) == 0 {
            return None;
        }
        if let ScopeBindings::One(key, binding) = &frame.bindings
            && *key == name
        {
            return Some(Lookup::Binding(binding));
        }
        lookup_slow(frame, name, bit)
    }

    #[inline]
    pub(crate) fn lookup_eval(&self, name: &str) -> Option<EvalLookup<'_, 'ast, 'src>> {
        let frame = self.0.as_deref()?;
        let bit = name_mask_bit(name);
        if (frame.names_mask & bit) == 0 {
            return None;
        }
        if let ScopeBindings::One(key, binding) = &frame.bindings
            && *key == name
        {
            return Some(EvalLookup::Binding(binding));
        }
        lookup_eval_slow(frame, name, bit)
    }
}

fn lookup_eval_slow<'a, 'ast, 'src>(
    frame: &'a ScopeFrame<'ast, 'src>,
    name: &str,
    bit: u64,
) -> Option<EvalLookup<'a, 'ast, 'src>> {
    let mut cursor = Some(frame);
    while let Some(frame) = cursor {
        match &frame.bindings {
            ScopeBindings::One(key, binding) if *key == name => {
                return Some(EvalLookup::Binding(binding));
            }
            ScopeBindings::Empty | ScopeBindings::One(_, _) => {}
            ScopeBindings::Many(bindings) => {
                if let Some((_, binding)) = bindings.iter().rev().find(|(key, _)| *key == name) {
                    return Some(EvalLookup::Binding(binding));
                }
            }
        }
        if let Some(local) = frame
            .locals
            .as_ref()
            .and_then(|locals| locals.lookup_eval(name, &frame.parent))
        {
            return Some(local);
        }
        cursor = frame
            .parent
            .0
            .as_deref()
            .filter(|next| (next.names_mask & bit) != 0);
    }
    None
}

fn lookup_slow<'a, 'ast, 'src>(
    frame: &'a ScopeFrame<'ast, 'src>,
    name: &str,
    bit: u64,
) -> Option<Lookup<'a, 'ast, 'src>> {
    let mut cursor = Some(frame);
    while let Some(frame) = cursor {
        match &frame.bindings {
            ScopeBindings::One(key, binding) if *key == name => {
                return Some(Lookup::Binding(binding));
            }
            ScopeBindings::Empty | ScopeBindings::One(_, _) => {}
            ScopeBindings::Many(bindings) => {
                if let Some((_, binding)) = bindings.iter().rev().find(|(key, _)| *key == name) {
                    return Some(Lookup::Binding(binding));
                }
            }
        }
        if let Some(local) = frame
            .locals
            .as_ref()
            .and_then(|locals| locals.lookup(name, &frame.parent))
        {
            return Some(local);
        }
        cursor = frame
            .parent
            .0
            .as_deref()
            .filter(|next| (next.names_mask & bit) != 0);
    }
    None
}

impl<'ast, 'src> Locals<'ast, 'src> {
    fn lookup<'a>(&self, name: &str, outer: &Scope<'ast, 'src>) -> Option<Lookup<'a, 'ast, 'src>> {
        for (index, definition) in self.all[..self.visible].iter().enumerate().rev() {
            match &definition.kind {
                LocalDefinitionKind::Operator {
                    name: declared,
                    parameters,
                    body,
                    ..
                } if local_name(*declared) == name => {
                    return Some(self.closure(
                        Target::Definition {
                            parameters: Parameters::Local(parameters),
                            body,
                        },
                        outer,
                        index,
                    ));
                }
                LocalDefinitionKind::Function {
                    name: declared,
                    bounds,
                    body,
                    ..
                } if declared.text == name => {
                    return Some(self.closure(Target::Function { bounds, body }, outer, index + 1));
                }
                LocalDefinitionKind::Recursive(signatures)
                    if signatures
                        .iter()
                        .any(|formal| local_name(formal.name) == name) =>
                {
                    // Resolve a forward declaration without putting a cycle in
                    // the captured scope. The operator sees its defining prefix.
                    return self.all[self.visible..]
                        .iter()
                        .enumerate()
                        .find_map(|(offset, definition)| match &definition.kind {
                            LocalDefinitionKind::Operator {
                                name: declared,
                                parameters,
                                body,
                                ..
                            } if local_name(*declared) == name => Some(self.closure(
                                Target::Definition {
                                    parameters: Parameters::Local(parameters),
                                    body,
                                },
                                outer,
                                self.visible + offset,
                            )),
                            _ => None,
                        })
                        .or(Some(Lookup::UnsupportedLocal));
                }
                _ => {}
            }
        }
        None
    }

    pub(crate) fn scope_at(&self, outer: &Scope<'ast, 'src>, visible: usize) -> Scope<'ast, 'src> {
        outer.with_locals(Self {
            visible,
            ..self.clone()
        })
    }

    fn eval_operator<'a>(
        &'a self,
        parameters: &'ast [diodor_syntax::FormalParameter<'src>],
        body: &'ast Expr<'src>,
        outer: &'a Scope<'ast, 'src>,
        visible: usize,
    ) -> EvalLookup<'a, 'ast, 'src> {
        if parameters.is_empty() {
            EvalLookup::LocalNullary {
                id: BindingId(self.instance, visible),
                body,
                locals: self,
                outer,
                visible,
            }
        } else {
            EvalLookup::Operator(Cow::Owned(OperatorClosure {
                target: Target::Definition {
                    parameters: Parameters::Local(parameters),
                    body,
                },
                scope: self.scope_at(outer, visible),
                local: None,
            }))
        }
    }

    fn lookup_eval<'a>(
        &'a self,
        name: &str,
        outer: &'a Scope<'ast, 'src>,
    ) -> Option<EvalLookup<'a, 'ast, 'src>> {
        for (index, definition) in self.all[..self.visible].iter().enumerate().rev() {
            match &definition.kind {
                LocalDefinitionKind::Operator {
                    name: declared,
                    parameters,
                    body,
                    ..
                } if local_name(*declared) == name => {
                    return Some(self.eval_operator(parameters, body, outer, index));
                }
                LocalDefinitionKind::Function {
                    name: declared,
                    bounds,
                    body,
                    ..
                } if declared.text == name => {
                    return Some(EvalLookup::Operator(Cow::Owned(OperatorClosure {
                        target: Target::Function { bounds, body },
                        scope: self.scope_at(outer, index + 1),
                        local: None,
                    })));
                }
                LocalDefinitionKind::Recursive(signatures)
                    if signatures
                        .iter()
                        .any(|formal| local_name(formal.name) == name) =>
                {
                    return self.all[self.visible..]
                        .iter()
                        .enumerate()
                        .find_map(|(offset, definition)| match &definition.kind {
                            LocalDefinitionKind::Operator {
                                name: declared,
                                parameters,
                                body,
                                ..
                            } if local_name(*declared) == name => Some(self.eval_operator(
                                parameters,
                                body,
                                outer,
                                self.visible + offset,
                            )),
                            _ => None,
                        })
                        .or(Some(EvalLookup::UnsupportedLocal));
                }
                _ => {}
            }
        }
        None
    }

    fn closure<'a>(
        &self,
        target: Target<'ast, 'src>,
        outer: &Scope<'ast, 'src>,
        visible: usize,
    ) -> Lookup<'a, 'ast, 'src> {
        Lookup::Operator(Cow::Owned(OperatorClosure {
            target,
            scope: outer.with_locals(Self {
                visible,
                ..self.clone()
            }),
            local: match target {
                Target::Definition { parameters, .. } if parameters.len() == 0 => {
                    Some(BindingId(self.instance, visible))
                }
                _ => None,
            },
        }))
    }
}

impl<'ast, 'src> Environment<'ast, 'src> {
    pub(crate) fn lookup<'a>(
        &'a self,
        scope: Option<&'a Scope<'ast, 'src>>,
        name: &str,
    ) -> Option<Lookup<'a, 'ast, 'src>> {
        if let Some(binding) = scope.and_then(|scope| scope.lookup(name)) {
            return Some(binding);
        }

        let exact = self.globals.get(name);
        if let Some(value) = exact.and_then(|binding| binding.constant.as_ref()) {
            return Some(Lookup::Constant(value));
        }
        let binding = if let Some(canonical) = canonical_alias(name) {
            // Only operators use the canonical spelling. A constant at
            // that spelling cannot shadow an operator reached via an alias.
            self.globals.get(canonical)
        } else {
            exact
        }?;
        binding
            .operator
            .as_ref()
            .map(|operator| Lookup::Operator(Cow::Borrowed(operator)))
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn operator(
        &self,
        name: &str,
        view: View<'_, 'ast, 'src>,
    ) -> Option<OperatorClosure<'ast, 'src>> {
        if view.lookup_inline(name).is_some() {
            return None;
        }
        match self.context.environment.lookup(view.scope, name)? {
            Lookup::Operator(closure) => Some(closure.into_owned()),
            Lookup::Binding(Binding::Operator(closure)) => Some(closure.clone()),
            _ => None,
        }
    }

    /// Bind each parameter to the value of its argument.
    pub(crate) fn values(
        &mut self,
        parameters: Parameters<'ast, 'src>,
        arguments: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Vec<(&'src str, Binding<'ast, 'src>)>> {
        let mut values = Vec::with_capacity(arguments.len());
        for (parameter, argument) in parameters.iter().zip(arguments) {
            values.push((parameter.name(), Binding::Data(self.eval(argument, view)?)));
        }
        Ok(values)
    }

    pub(crate) fn operator_argument(
        &self,
        mut argument: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<OperatorClosure<'ast, 'src>> {
        while let ExprKind::Group(inner) = &argument.kind {
            argument = inner;
        }
        let closure = match &argument.kind {
            ExprKind::Identifier(name)
            | ExprKind::StateRead { name, .. }
            | ExprKind::GlobalRead { name, .. } => self.operator(name, view),
            ExprKind::OperatorArgument(op) => self.symbolic_operator(*op, view).or_else(|| {
                use OperatorKind::{
                    And, BigUnion, Domain, Equal, Equivalent, Implies, In, Intersect, Not,
                    NotEqual, NotIn, Or, PowerSet, SetDifference, SubsetEqual, Union,
                };
                let builtin = match op.kind {
                    Not | Domain | BigUnion | PowerSet => Builtin::Unary(op.kind),
                    And | Or | Implies | Equivalent | Equal | NotEqual | In | NotIn
                    | SubsetEqual | Intersect | Union | SetDifference => Builtin::Binary(op.kind),
                    _ => return None,
                };
                Some(OperatorClosure::builtin(builtin))
            }),
            ExprKind::Lambda { parameters, body } => Some(OperatorClosure {
                target: Target::Definition {
                    parameters: Parameters::Lambda(parameters),
                    body,
                },
                scope: view.materialize_scope(),
                local: None,
            }),
            _ => None,
        };
        closure.ok_or_else(|| EvalError::new(argument.span, ErrorKind::ExpectedOperator))
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CallArgs<'a, 'ast, 'src> {
    Slice(&'ast [Expr<'src>]),
    Refs(&'a [&'ast Expr<'src>]),
}

impl<'a, 'ast, 'src> CallArgs<'a, 'ast, 'src> {
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Slice(items) => items.len(),
            Self::Refs(items) => items.len(),
        }
    }

    pub(crate) const fn get(self, index: usize) -> &'ast Expr<'src> {
        match self {
            Self::Slice(items) => &items[index],
            Self::Refs(items) => items[index],
        }
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = &'ast Expr<'src>> + 'a {
        (0..self.len()).map(move |index| self.get(index))
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn apply_args(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        arity(closure.arity(), arguments.len(), span)?;
        match closure.target {
            Target::Builtin(Builtin::SelectSeq) => {
                let operator = self.operator_argument(arguments.get(1), view)?;
                arity(1, operator.arity(), arguments.get(1).span)?;
                let value = self.eval(arguments.get(0), view)?;
                self.select_sequence(value, &operator, span, view)
            }
            Target::Builtin(Builtin::Unsupported(form, _)) => {
                Err(EvalError::new(span, ErrorKind::Unsupported(form)))
            }
            Target::Builtin(Builtin::Binary(
                op @ (OperatorKind::And | OperatorKind::Or | OperatorKind::Implies),
            )) => self.logical(op, arguments.get(0), arguments.get(1), view),
            Target::Builtin(builtin) => match arguments.len() {
                0 => self.builtin(builtin, &[], span, view.depth),
                1 => {
                    let a = self.eval(arguments.get(0), view)?;
                    self.builtin(builtin, &[a], span, view.depth)
                }
                2 => {
                    let a = self.eval(arguments.get(0), view)?;
                    let b = self.eval(arguments.get(1), view)?;
                    self.builtin(builtin, &[a, b], span, view.depth)
                }
                3 => {
                    let a = self.eval(arguments.get(0), view)?;
                    let b = self.eval(arguments.get(1), view)?;
                    let c = self.eval(arguments.get(2), view)?;
                    self.builtin(builtin, &[a, b, c], span, view.depth)
                }
                _ => {
                    let values = arguments
                        .iter()
                        .map(|arg| self.eval(arg, view))
                        .collect::<Result<Vec<_>>>()?;
                    self.builtin(builtin, &values, span, view.depth)
                }
            },
            Target::Function { bounds, body } => {
                self.function(bounds, body, view.in_scope(&closure.scope))
            }
            Target::Definition { parameters, body } => {
                self.apply_definition(closure, parameters, body, arguments, view)
            }
        }
    }

    fn apply_definition(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        parameters: Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if let Some(id) = closure.local {
            return self.eval_binding(id, body, view.in_scope(&closure.scope));
        }
        if parameters.len() == 0 {
            return self.eval(body, view.in_scope(&closure.scope));
        }
        if parameters.len() == 1
            && let Some(crate::Parameter::Value(param_name)) = parameters.iter().next()
        {
            let arg0 = arguments.get(0);
            if let Some(val) = Self::resolved_value_ref(self.context.environment, arg0, view) {
                let node = crate::InlineBinding::value(param_name, val, None);
                return self.eval(body, view.with_inline_node(&closure.scope, &node));
            }
            if let ExprKind::StateRead { name, slot } = &arg0.kind
                && let Some((val, cost)) = self.try_borrow_state_read(name, *slot, view)
            {
                let val = val.clone();
                self.spend(cost, arg0.span)?;
                let node = crate::InlineBinding::value(param_name, &val, None);
                return self.eval(body, view.with_inline_node(&closure.scope, &node));
            }
        }
        if parameters.len() == 2
            && closure.scope.is_empty()
            && let Some(res) = self.try_eval_fast_min_max(parameters, body, arguments, view)?
        {
            return Ok(res.into());
        }
        if parameters.len() == 2
            && closure.scope.is_empty()
            && self.evaluator.startup.is_none()
            && let Some(res) = self.try_eval_fast_set_sum(parameters, body, arguments, view)?
        {
            return Ok(res.into());
        }
        let scope = self.application_scope(closure, parameters, arguments.iter(), view)?;
        self.eval(body, view.in_scope(&scope))
    }

    fn match_min_max_body(
        &self,
        parameters: Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Option<(Span, bool)> {
        let mut iter = parameters.iter();
        let (Some(crate::Parameter::Value(p0)), Some(crate::Parameter::Value(p1))) =
            (iter.next(), iter.next())
        else {
            return None;
        };
        let ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } = &body.kind
        else {
            return None;
        };
        let ExprKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::LessEqual
            || !matches!(
                self.symbolic_operator(*operator, view),
                Some(OperatorClosure {
                    target: Target::Builtin(Builtin::Binary(OperatorKind::LessEqual)),
                    ..
                })
            )
        {
            return None;
        }
        let (
            ExprKind::Identifier(lhs),
            ExprKind::Identifier(rhs),
            ExprKind::Identifier(then_id),
            ExprKind::Identifier(else_id),
        ) = (
            &left.kind,
            &right.kind,
            &then_branch.kind,
            &else_branch.kind,
        )
        else {
            return None;
        };
        let is_min = match (*lhs == p0 && *rhs == p1, *then_id == p0 && *else_id == p1) {
            (true, true) => true,
            (true, false) if *then_id == p1 && *else_id == p0 => false,
            _ => return None,
        };
        Some((condition.span, is_min))
    }

    fn try_eval_fast_min_max(
        &mut self,
        parameters: Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        let Some((cond_span, is_min)) = self.match_min_max_body(parameters, body, view) else {
            return Ok(None);
        };
        if self.arg_may_emit_effects(arguments.get(0), view, 0)
            || self.arg_may_emit_effects(arguments.get(1), view, 0)
        {
            return Ok(None);
        }
        let saved = self.remaining;
        let Ok(Datum::Finite(first)) = self.eval(arguments.get(0), view) else {
            self.remaining = saved;
            return Ok(None);
        };
        let Ok(Datum::Finite(second)) = self.eval(arguments.get(1), view) else {
            self.remaining = saved;
            return Ok(None);
        };
        let (Some(first_i), Some(second_i)) = (first.as_int(), second.as_int()) else {
            self.remaining = saved;
            return Ok(None);
        };
        self.spend(1, cond_span)?;
        let take_first = if is_min {
            first_i <= second_i
        } else {
            first_i > second_i
        };
        Ok(Some(if take_first { first } else { second }))
    }

    pub(crate) fn try_eval_finite_set_sum(
        &mut self,
        func: &Value,
        set: &Value,
        span: Span,
    ) -> Result<Option<Value>> {
        if set.kind() != diodor_values::Kind::Set
            || !matches!(
                func.kind(),
                diodor_values::Kind::Function
                    | diodor_values::Kind::Record
                    | diodor_values::Kind::Tuple
            )
        {
            return Ok(None);
        }
        let Ok(elements) = self
            .evaluator
            .native
            .enumerate(set, diodor_values::Enumeration::Normalized)
        else {
            return Ok(None);
        };
        let mut nums = Vec::new();
        for elem in elements {
            let Ok(val) = self.evaluator.native.apply(func, &elem) else {
                return Ok(None);
            };
            let Some(n) = val.as_int() else {
                return Ok(None);
            };
            nums.push(n);
        }
        let mut acc = 0_i32;
        for &n in nums.iter().rev() {
            let Some(next) = n.checked_add(acc) else {
                return Ok(None);
            };
            acc = next;
        }
        self.spend(nums.len().saturating_mul(2).max(1), span)?;
        Ok(Some(Value::int(acc)))
    }

    fn try_eval_fast_set_sum(
        &mut self,
        parameters: Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        let Some(pat) = match_set_sum_body(parameters, body, self.context.environment) else {
            return Ok(None);
        };
        // Follow the recursive definition's evaluation order: the set, then
        // `f[x]` for each element, then the additions from the innermost out.
        let span = pat.sum_span;
        let set = self.finite(arguments.get(pat.set_arg_idx), view)?;
        if set.kind() != diodor_values::Kind::Set {
            return Ok(None);
        }
        let elements = self
            .evaluator
            .native
            .enumerate(&set, diodor_values::Enumeration::Normalized)
            .at(span)?;
        if elements.len() == 0 {
            return Ok(Some(Value::int(0)));
        }
        if pat.recursion_first {
            // Nothing is read until the recursion has emptied the set.
            self.spend(elements.len(), span)?;
        }
        let function = self.eval(arguments.get(pat.func_arg_idx), view)?;
        if let Datum::Finite(function) = &function
            && let Some(sum) = self.try_eval_finite_set_sum(function, &set, span)?
        {
            return Ok(Some(sum));
        }
        let plus = Builtin::Binary(OperatorKind::Plus);
        let mut sum = Datum::Finite(Value::int(0));
        if pat.recursion_first {
            let elements: Vec<Value> = elements.collect();
            for element in elements.iter().rev() {
                let term = self.summed_term(&function, element, view, span)?;
                sum = self.builtin(plus, &[sum, term], span, view.depth)?;
            }
        } else {
            let mut terms = Vec::new();
            for element in elements {
                terms.push(self.summed_term(&function, &element, view, span)?);
            }
            for term in terms.into_iter().rev() {
                sum = self.builtin(plus, &[term, sum], span, view.depth)?;
            }
        }
        self.force(sum, span, view.depth).map(Some)
    }

    fn summed_term(
        &mut self,
        function: &Datum<'ast, 'src>,
        element: &Value,
        view: View<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Datum<'ast, 'src>> {
        self.spend(2, span)?;
        let term = self.index(function.clone(), element, view, span)?;
        self.force(term, span, view.depth).map(Datum::Finite)
    }

    pub(crate) fn apply(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        arguments: &[&'ast Expr<'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        self.apply_args(closure, CallArgs::Refs(arguments), span, view)
    }

    pub(crate) fn symbolic_operator(
        &self,
        op: Operator<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Option<OperatorClosure<'ast, 'src>> {
        use OperatorKind::{
            Concat, Divide, Dollar, Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus,
            Other, Override, Plus, PostfixHash, PostfixPlus, PostfixStar, Power, Range, Remainder,
            SingletonMapping, Subset, Superset, SupersetEqual, Times,
        };
        match op.kind {
            Less | LessEqual | Greater | GreaterEqual | Range | Plus | Minus | Times | Divide
            | IntegerDivide | Remainder | Power | Concat | Override | SingletonMapping | Subset
            | Superset | SupersetEqual | Dollar | Other | PostfixPlus | PostfixStar
            | PostfixHash => self.operator(symbol(op), view),
            _ => None,
        }
    }

    pub(crate) fn logical(
        &mut self,
        op: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let left = self.boolean(left, view)?;
        let answer = match op {
            OperatorKind::And if !left => false,
            OperatorKind::Or if left => true,
            OperatorKind::Implies if !left => true,
            _ => self.boolean(right, view)?,
        };
        Ok(Value::bool(answer).into())
    }

    pub(crate) fn check_symbol(op: Operator<'_>) -> Result<()> {
        use OperatorKind::{
            Concat, Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus, Override, Plus,
            Power, Range, Remainder, SingletonMapping, Times,
        };
        match op.kind {
            Less | LessEqual | Greater | GreaterEqual | Range | Plus | Minus | Times
            | IntegerDivide | Remainder | Power | Concat | Override | SingletonMapping => Err(
                EvalError::new(op.span, ErrorKind::UnknownName(symbol(op).into())),
            ),
            _ => Err(EvalError::new(
                op.span,
                ErrorKind::UnsupportedOperator(op.kind),
            )),
        }
    }

    pub(crate) fn arithmetic_prefix(
        &mut self,
        op: Operator<'src>,
        operand: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        // The parser also accepts "-" as prefix shorthand for native "-.".
        let prefix = Operator { text: "-.", ..op };
        let Some(closure) = self.symbolic_operator(prefix, view) else {
            return Err(EvalError::new(
                prefix.span,
                ErrorKind::UnknownName(prefix.text.into()),
            ));
        };
        self.apply(&closure, &[operand], op.span, view)
    }
}

/// Matched 2-argument recursive set-sum operator:
/// `Sum(f, S) == IF S = {} THEN 0 ELSE LET x == CHOOSE x \in S : TRUE IN f[x] + Sum(f, S \ {x})`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SetSumPattern {
    pub(crate) func_arg_idx: usize,
    pub(crate) set_arg_idx: usize,
    /// Whether the recursive call is the left operand of the addition.
    pub(crate) recursion_first: bool,
    /// The addition in the recursive branch.
    pub(crate) sum_span: Span,
}

fn strip_expr_groups<'a, 'src>(mut expr: &'a Expr<'src>) -> &'a Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

fn is_ident(expr: &Expr<'_>, name: &str) -> bool {
    matches!(strip_expr_groups(expr).kind, ExprKind::Identifier(n) if n == name)
}

fn is_empty_set_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> bool {
    match &strip_expr_groups(expr).kind {
        ExprKind::Set(items) => items.is_empty(),
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).is_some_and(Value::is_empty_set),
        _ => false,
    }
}

fn is_zero_int_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> bool {
    match &strip_expr_groups(expr).kind {
        ExprKind::Int(0) | ExprKind::Integer("0") => true,
        ExprKind::ConstSlot { slot, .. } => {
            env.const_slot(*slot).and_then(Value::as_int) == Some(0)
        }
        _ => false,
    }
}

fn match_choose_any_in<'src>(expr: &Expr<'src>, set_param: &str) -> Option<&'src str> {
    let ExprKind::Choose {
        binder,
        domain: Some(domain),
        predicate,
    } = &strip_expr_groups(expr).kind
    else {
        return None;
    };
    let diodor_syntax::Binder::Names(names) = binder else {
        return None;
    };
    let [bound] = names.as_slice() else {
        return None;
    };
    (is_ident(domain, set_param)
        && matches!(strip_expr_groups(predicate).kind, ExprKind::Boolean(true)))
    .then_some(bound.text)
}

fn is_func_index(expr: &Expr<'_>, func_param: &str, elem_var: &str) -> bool {
    matches!(
        &strip_expr_groups(expr).kind,
        ExprKind::Index { target, arguments }
            if is_ident(target, func_param)
                && matches!(arguments.as_slice(), [arg] if is_ident(arg, elem_var))
    )
}

fn is_set_diff_singleton(expr: &Expr<'_>, set_param: &str, elem_var: &str) -> bool {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_expr_groups(expr).kind
    else {
        return false;
    };
    operator.kind == OperatorKind::SetDifference
        && is_ident(left, set_param)
        && matches!(
            &strip_expr_groups(right).kind,
            ExprKind::Set(items) if matches!(items.as_slice(), [item] if is_ident(item, elem_var))
        )
}

fn is_recursive_sum_call<'ast, 'src>(
    expr: &Expr<'src>,
    self_body: &'ast Expr<'src>,
    (func_param, set_param, elem_var): (&str, &str, &str),
    (func_idx, set_idx): (usize, usize),
    env: &Environment<'ast, 'src>,
) -> bool {
    let (name, slot, args) = match &strip_expr_groups(expr).kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        _ => return false,
    };
    if args.len() != 2 {
        return false;
    }
    let op = slot
        .and_then(|s| env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| env.operator(name));
    let Some(OperatorClosure {
        target: Target::Definition { body, .. },
        ..
    }) = op
    else {
        return false;
    };
    std::ptr::eq(*body, self_body)
        && is_ident(&args[func_idx], func_param)
        && is_set_diff_singleton(&args[set_idx], set_param, elem_var)
}

fn match_plus_expr<'a, 'src>(
    expr: &'a Expr<'src>,
    env: &Environment<'_, 'src>,
) -> Option<(&'a Expr<'src>, &'a Expr<'src>)> {
    match &strip_expr_groups(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Plus
            && matches!(
                env.fast_binary(OperatorKind::Plus),
                Some(Builtin::Binary(OperatorKind::Plus))
            ) =>
        {
            Some((left, right))
        }
        ExprKind::Call { name, arguments } if arguments.len() == 2 => {
            let op = env.operator(name.text)?;
            matches!(
                op.target,
                Target::Builtin(Builtin::Binary(OperatorKind::Plus))
            )
            .then_some((&arguments[0], &arguments[1]))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 2 => {
            let op = env
                .global_slot(name.text, *slot)
                .and_then(|b| b.operator.as_ref())
                .or_else(|| env.operator(name.text))?;
            matches!(
                op.target,
                Target::Builtin(Builtin::Binary(OperatorKind::Plus))
            )
            .then_some((&arguments[0], &arguments[1]))
        }
        _ => None,
    }
}

/// Match a 2-argument recursive set-sum operator body (`Sum(f, S)` or `Sum(S, f)`).
pub(crate) fn match_set_sum_body<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
) -> Option<SetSumPattern> {
    let mut iter = parameters.iter();
    let (Some(crate::Parameter::Value(p0)), Some(crate::Parameter::Value(p1)), None) =
        (iter.next(), iter.next(), iter.next())
    else {
        return None;
    };
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_expr_groups(body).kind
    else {
        return None;
    };
    if !is_zero_int_expr(then_branch, env) {
        return None;
    }
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_expr_groups(condition).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let (func_arg_idx, set_arg_idx, func_param, set_param) = if (is_ident(left, p1)
        && is_empty_set_expr(right, env))
        || (is_empty_set_expr(left, env) && is_ident(right, p1))
    {
        (0, 1, p0, p1)
    } else if (is_ident(left, p0) && is_empty_set_expr(right, env))
        || (is_empty_set_expr(left, env) && is_ident(right, p0))
    {
        (1, 0, p1, p0)
    } else {
        return None;
    };
    match_set_sum_else(
        else_branch,
        body,
        (func_param, set_param),
        (func_arg_idx, set_arg_idx),
        env,
    )
}

fn match_set_sum_else<'ast, 'src>(
    else_branch: &Expr<'src>,
    self_body: &'ast Expr<'src>,
    (func_param, set_param): (&str, &str),
    (func_arg_idx, set_arg_idx): (usize, usize),
    env: &Environment<'ast, 'src>,
) -> Option<SetSumPattern> {
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_expr_groups(else_branch).kind
    else {
        return None;
    };
    let [def] = definitions.as_slice() else {
        return None;
    };
    let LocalDefinitionKind::Operator {
        name: OperatorName::Named(x_name),
        parameters: def_params,
        body: def_body,
        ..
    } = &def.kind
    else {
        return None;
    };
    if !def_params.is_empty() || match_choose_any_in(def_body, set_param).is_none() {
        return None;
    }
    let (add_l, add_r) = match_plus_expr(let_body, env)?;
    let elem = x_name.text;
    let calls_itself = |expr| {
        is_recursive_sum_call(
            expr,
            self_body,
            (func_param, set_param, elem),
            (func_arg_idx, set_arg_idx),
            env,
        )
    };
    let recursion_first = if is_func_index(add_l, func_param, elem) && calls_itself(add_r) {
        false
    } else if is_func_index(add_r, func_param, elem) && calls_itself(add_l) {
        true
    } else {
        return None;
    };
    Some(SetSumPattern {
        func_arg_idx,
        set_arg_idx,
        recursion_first,
        sum_span: let_body.span,
    })
}

/// Recognized recursive integer set-maximum operator (`Maximum(S)`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SetMaxPattern {
    pub(crate) empty_default: i32,
}

fn match_const_int_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> Option<i32> {
    match &strip_expr_groups(expr).kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Integer(text) => text.parse::<i32>().ok(),
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Minus => matches!(
            env.operator("-.").map(|op| &op.target),
            Some(Target::Builtin(Builtin::Negate))
        )
        .then(|| match_const_int_expr(operand, env).and_then(i32::checked_neg))
        .flatten(),
        ExprKind::Call { name, arguments } if arguments.len() == 1 => {
            let op = env.operator(name.text)?;
            matches!(
                op.target,
                Target::Builtin(Builtin::Negate | Builtin::Unary(OperatorKind::Minus))
            )
            .then(|| match_const_int_expr(&arguments[0], env).and_then(i32::checked_neg))
            .flatten()
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 1 => {
            let op = env
                .global_slot(name.text, *slot)
                .and_then(|b| b.operator.as_ref())
                .or_else(|| env.operator(name.text))?;
            matches!(
                op.target,
                Target::Builtin(Builtin::Negate | Builtin::Unary(OperatorKind::Minus))
            )
            .then(|| match_const_int_expr(&arguments[0], env).and_then(i32::checked_neg))
            .flatten()
        }
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).and_then(Value::as_int),
        _ => None,
    }
}

fn match_int_cmp_expr<'a, 'src>(
    expr: &'a Expr<'src>,
    env: &Environment<'_, 'src>,
) -> Option<(OperatorKind, &'a Expr<'src>, &'a Expr<'src>)> {
    match &strip_expr_groups(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if matches!(
            operator.kind,
            OperatorKind::GreaterEqual
                | OperatorKind::Greater
                | OperatorKind::LessEqual
                | OperatorKind::Less
        ) && matches!(
            env.fast_binary(operator.kind),
            Some(Builtin::Binary(k)) if k == operator.kind
        ) =>
        {
            Some((operator.kind, left, right))
        }
        ExprKind::Call { name, arguments } if arguments.len() == 2 => {
            let op = env.operator(name.text)?;
            match op.target {
                Target::Builtin(Builtin::Binary(
                    k @ (OperatorKind::GreaterEqual
                    | OperatorKind::Greater
                    | OperatorKind::LessEqual
                    | OperatorKind::Less),
                )) => Some((k, &arguments[0], &arguments[1])),
                _ => None,
            }
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 2 => {
            let op = env
                .global_slot(name.text, *slot)
                .and_then(|b| b.operator.as_ref())
                .or_else(|| env.operator(name.text))?;
            match op.target {
                Target::Builtin(Builtin::Binary(
                    k @ (OperatorKind::GreaterEqual
                    | OperatorKind::Greater
                    | OperatorKind::LessEqual
                    | OperatorKind::Less),
                )) => Some((k, &arguments[0], &arguments[1])),
                _ => None,
            }
        }
        _ => None,
    }
}

fn is_max_if_expr(
    expr: &Expr<'_>,
    left_var: &str,
    right_var: &str,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_expr_groups(expr).kind
    else {
        return false;
    };
    let Some((op_kind, left, right)) = match_int_cmp_expr(condition, env) else {
        return false;
    };
    let cmp_lr = is_ident(left, left_var) && is_ident(right, right_var);
    let cmp_rl = is_ident(left, right_var) && is_ident(right, left_var);
    let then_l_else_r = is_ident(then_branch, left_var) && is_ident(else_branch, right_var);
    let then_r_else_l = is_ident(then_branch, right_var) && is_ident(else_branch, left_var);
    match op_kind {
        OperatorKind::GreaterEqual | OperatorKind::Greater => {
            (cmp_lr && then_l_else_r) || (cmp_rl && then_r_else_l)
        }
        OperatorKind::LessEqual | OperatorKind::Less => {
            (cmp_lr && then_r_else_l) || (cmp_rl && then_l_else_r)
        }
        _ => false,
    }
}

fn match_set_max_else(
    else_branch: &Expr<'_>,
    f_name: &str,
    t_var: &str,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_expr_groups(else_branch).kind
    else {
        return false;
    };
    let [d1, d2] = definitions.as_slice() else {
        return false;
    };
    let (
        LocalDefinitionKind::Operator {
            name: OperatorName::Named(n_name),
            parameters: p1,
            body: b1,
            ..
        },
        LocalDefinitionKind::Operator {
            name: OperatorName::Named(rmax_name),
            parameters: p2,
            body: b2,
            ..
        },
    ) = (&d1.kind, &d2.kind)
    else {
        return false;
    };
    if !p1.is_empty() || !p2.is_empty() || match_choose_any_in(b1, t_var).is_none() {
        return false;
    }
    let rec_ok = matches!(
        &strip_expr_groups(b2).kind,
        ExprKind::Index { target, arguments }
            if is_ident(target, f_name)
                && matches!(arguments.as_slice(), [arg] if is_set_diff_singleton(arg, t_var, n_name.text))
    );
    rec_ok && is_max_if_expr(let_body, n_name.text, rmax_name.text, env)
}

fn match_empty_set_if<'a, 'src>(
    expr: &'a Expr<'src>,
    t_var: &str,
    env: &Environment<'_, 'src>,
) -> Option<(i32, &'a Expr<'src>)> {
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_expr_groups(expr).kind
    else {
        return None;
    };
    let ExprKind::Binary {
        left,
        operator: eq_op,
        right,
    } = &strip_expr_groups(condition).kind
    else {
        return None;
    };
    let is_empty_check = eq_op.kind == OperatorKind::Equal
        && ((is_ident(left, t_var) && is_empty_set_expr(right, env))
            || (is_empty_set_expr(left, env) && is_ident(right, t_var)));
    if !is_empty_check {
        return None;
    }
    let empty_default = match_const_int_expr(then_branch, env)?;
    Some((empty_default, else_branch))
}

/// Match `LET Max[T \in SUBSET S] == IF T = {} THEN base ELSE LET n == CHOOSE n \in T : TRUE
/// rmax == Max[T \ {n}] IN IF n >= rmax THEN n ELSE rmax IN Max[S]`.
pub(crate) fn match_set_max_body<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
) -> Option<SetMaxPattern> {
    let mut iter = parameters.iter();
    let (Some(crate::Parameter::Value(s_param)), None) = (iter.next(), iter.next()) else {
        return None;
    };
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_expr_groups(body).kind
    else {
        return None;
    };
    let [def] = definitions.as_slice() else {
        return None;
    };
    let LocalDefinitionKind::Function {
        name: f_name,
        bounds,
        body: f_body,
        ..
    } = &def.kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let diodor_syntax::Binder::Names(t_names) = &bound.binder else {
        return None;
    };
    let [t_var] = t_names.as_slice() else {
        return None;
    };
    let ExprKind::Prefix { operator, operand } = &strip_expr_groups(&bound.domain).kind else {
        return None;
    };
    if operator.kind != OperatorKind::PowerSet
        || !is_ident(operand, s_param)
        || !is_func_index(let_body, f_name.text, s_param)
    {
        return None;
    }
    let (empty_default, else_branch) = match_empty_set_if(f_body, t_var.text, env)?;
    match_set_max_else(else_branch, f_name.text, t_var.text, env)
        .then_some(SetMaxPattern { empty_default })
}
