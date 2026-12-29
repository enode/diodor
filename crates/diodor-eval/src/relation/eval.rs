use diodor_syntax::{Bound, Expr, Span};

use super::solve::{Goal, Solver};
use crate::environment::{Binding, BindingId, Parameters, Scope};
use crate::error::Result;
use crate::{
    Argument, Context, ErrorKind, EvalError, Evaluator, OperatorClosure, Parameter, Run,
    ScopedExpression, ValueFrame, View, arity,
};

/// Result of constructive `ENABLED <<A>>_v` evaluation, preserving a unique
/// deterministic target frame when the action has no remaining choice points.
#[derive(Clone, Debug)]
pub enum AngleWitness {
    /// No changing witness exists from the current state.
    Disabled,
    /// Exactly one complete changing witness exists, and it is this frame.
    Unique(ValueFrame),
    /// A small complete set (`2..=4`) of all changing witnesses exists.
    Small(Vec<ValueFrame>),
    /// At least one changing witness exists, and others may also exist.
    Enabled,
}

impl AngleWitness {
    /// Whether the action is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

impl Evaluator<'_> {
    /// Construct a changing action witness without Next or admission constraints.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete current state or a failure while
    /// constructing a successor or testing whether its subscript changed.
    pub fn scoped_angle_enabled<'ast, 'src>(
        &mut self,
        action: &ScopedExpression<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool> {
        super::check_frame(
            context.environment,
            context.current(),
            action.expression.span,
            false,
        )?;
        self.run(context).speculate(
            Goal::Angle {
                action: action.expression,
                subscript,
            },
            action.expression.span,
            View::default().in_scope(&action.scope),
            true,
        )
    }

    /// Construct a changing action witness and retain it when the action is
    /// deterministic with no remaining choice points and no side effects.
    ///
    /// # Errors
    ///
    /// Returns an error for an incomplete current state or a failure while
    /// constructing a successor or testing whether its subscript changed.
    pub fn scoped_angle_enabled_witness<'ast, 'src>(
        &mut self,
        action: &ScopedExpression<'ast, 'src>,
        subscript: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<AngleWitness> {
        super::check_frame(
            context.environment,
            context.current(),
            action.expression.span,
            false,
        )?;
        let mark = self.effects.len();
        let result = Solver::speculate_witness(
            &mut self.run(context),
            Goal::Angle {
                action: action.expression,
                subscript,
            },
            action.expression.span,
            View::default().in_scope(&action.scope),
        );
        let had_effects = self.effects.len() > mark;
        self.effects.truncate(mark);
        match result {
            Ok(AngleWitness::Unique(_)) if had_effects => Ok(AngleWitness::Enabled),
            other => other,
        }
    }
}

impl<'ast, 'src> OperatorClosure<'ast, 'src> {
    pub(crate) fn value_scope(
        &self,
        parameters: Parameters<'ast, 'src>,
        arguments: &[Argument<'ast, 'src>],
        span: Span,
    ) -> Result<Scope<'ast, 'src>> {
        if parameters.len() == 0 {
            return Ok(self.scope.clone());
        }
        if parameters.len() == 1
            && let (Some(parameter), [argument]) = (parameters.iter().next(), arguments)
        {
            let (name, binding) = bind_value_argument(parameter, argument, span)?;
            return Ok(self.scope.extend_one(name, binding));
        }
        let bindings = parameters
            .iter()
            .zip(arguments)
            .map(|(parameter, argument)| bind_value_argument(parameter, argument, span))
            .collect::<Result<Vec<_>>>()?;
        Ok(self.scope.extend(bindings))
    }
}

fn bind_value_argument<'ast, 'src>(
    parameter: Parameter<'src>,
    argument: &Argument<'ast, 'src>,
    span: Span,
) -> Result<(&'src str, Binding<'ast, 'src>)> {
    match (parameter, argument) {
        (Parameter::Value(_), Argument::Value(_)) => {}
        (
            Parameter::Operator {
                arity: expected, ..
            },
            Argument::Operator(operator),
        ) => {
            arity(expected, operator.arity(), span)?;
        }
        (Parameter::Operator { .. }, _) => {
            return Err(EvalError::new(span, ErrorKind::ExpectedOperator));
        }
        _ => {
            return Err(EvalError::new(
                span,
                ErrorKind::Unsupported("operator used as a value"),
            ));
        }
    }
    Ok((parameter.name(), argument.clone().into()))
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn application_scope(
        &self,
        closure: &OperatorClosure<'ast, 'src>,
        parameters: Parameters<'ast, 'src>,
        arguments: impl IntoIterator<Item = &'ast Expr<'src>>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Scope<'ast, 'src>> {
        if parameters.len() == 0 {
            return Ok(closure.scope.clone());
        }
        let mut args = arguments.into_iter();
        if parameters.len() == 1
            && let (Some(parameter), Some(argument)) = (parameters.iter().next(), args.next())
        {
            if closure.scope.is_empty()
                && view.inline.is_none()
                && let Parameter::Value(param_name) = parameter
                && let diodor_syntax::ExprKind::Identifier(arg_name) = argument.kind
                && param_name == arg_name
                && let Some(scope) = view.scope
                && scope.is_single_value_binding(param_name)
            {
                return Ok(scope.clone());
            }
            let binding = self.bind_call_argument(parameter, argument, view)?;
            return Ok(closure.scope.extend_one(parameter.name(), binding));
        }
        let mut bindings = Vec::with_capacity(parameters.len());
        for (parameter, argument) in parameters.iter().zip(args) {
            let binding = self.bind_call_argument(parameter, argument, view)?;
            bindings.push((parameter.name(), binding));
        }
        Ok(closure.scope.extend(bindings))
    }

    fn bind_call_argument(
        &self,
        parameter: Parameter<'src>,
        argument: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Binding<'ast, 'src>> {
        match parameter {
            Parameter::Value(_) => {
                if let Some(value) = self.resolved_value_argument(argument, view) {
                    return Ok(Binding::Value(value));
                }
                Ok(Binding::Expression {
                    expr: argument,
                    scope: view.materialize_scope(),
                    id: BindingId::fresh(),
                })
            }
            Parameter::Operator {
                arity: expected, ..
            } => {
                let operator = self.operator_argument(argument, view)?;
                arity(expected, operator.arity(), argument.span)?;
                Ok(Binding::Operator(operator))
            }
        }
    }

    pub(crate) fn resolved_value_ref<'a>(
        environment: &'a crate::Environment<'ast, 'src>,
        argument: &'ast Expr<'src>,
        view: View<'a, 'ast, 'src>,
    ) -> Option<&'a diodor_values::Value> {
        match &argument.kind {
            diodor_syntax::ExprKind::Identifier(name)
            | diodor_syntax::ExprKind::StateRead { name, .. }
            | diodor_syntax::ExprKind::GlobalRead { name, .. } => {
                if let Some(value) = view.lookup_inline(name) {
                    return Some(value);
                }
                match view.scope?.lookup(name)? {
                    crate::operators::Lookup::Binding(Binding::Value(value)) => Some(value),
                    _ => None,
                }
            }
            diodor_syntax::ExprKind::ConstSlot { slot, .. } => environment.const_slot(*slot),
            _ => None,
        }
    }

    fn resolved_value_argument(
        &self,
        argument: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Option<diodor_values::Value> {
        if let Some(value) = Self::resolved_value_ref(self.context.environment, argument, view) {
            return Some(value.clone());
        }
        match &argument.kind {
            diodor_syntax::ExprKind::Boolean(value) => Some(diodor_values::Value::bool(*value)),
            diodor_syntax::ExprKind::Int(value) => Some(diodor_values::Value::int(*value)),
            _ => None,
        }
    }

    pub(crate) fn bound_exists(
        &mut self,
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        self.speculate(
            Goal::Exists {
                bounds,
                body,
                primed: view.primed,
            },
            body.span,
            view,
            false,
        )
    }

    pub(crate) fn enabled_action(
        &mut self,
        action: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        // Under a prime, ENABLED starts from the primed state of the caller.
        let current = if view.primed {
            self.context
                .next
                .ok_or_else(|| EvalError::new(action.span, ErrorKind::MissingNextState))?
        } else {
            self.context.current()
        };
        super::check_frame(self.context.environment, current, action.span, false)?;
        let vm_check = if !view.primed
            && view.scope.is_none_or(Scope::is_empty)
            && let Some(slots) = current.compact_slots()
        {
            self.try_eval_enabled_vm(action, slots)
        } else {
            None
        };
        if let Some(enabled) = vm_check
            && crate::vm::vm_mode() == crate::vm::VmMode::On
        {
            return Ok(enabled);
        }
        let previous = self.context;
        if view.primed {
            self.evaluator.state_op_cache.clear();
            self.evaluator.primed_state_op_cache.clear();
            self.evaluator.state_call_cache.clear();
            self.context = self.context.with_current(current);
        }
        let result = self.speculate(Goal::Expression(action), action.span, view, true);
        if view.primed {
            self.evaluator.state_op_cache.clear();
            self.evaluator.primed_state_op_cache.clear();
            self.evaluator.state_call_cache.clear();
        }
        self.context = previous;
        if let (Some(vm_b), Ok(ref_b)) = (vm_check, &result) {
            crate::vm::check_parity_bool("enabled_action", vm_b, *ref_b);
        }
        result
    }

    fn try_eval_enabled_vm(
        &self,
        action: &'ast Expr<'src>,
        slots: &[Option<diodor_values::Value>],
    ) -> Option<bool> {
        let mode = crate::vm::vm_mode();
        if mode == crate::vm::VmMode::Off {
            return None;
        }
        let key = (
            std::ptr::from_ref(self.context.environment).addr(),
            std::ptr::from_ref(action).addr(),
        );
        crate::worker_caches::with(|caches| {
            let mut cache = caches.enabled_vm_cache.try_borrow_mut().ok()?;
            let entry = cache.entry(key).or_insert_with(|| {
                crate::vm::compile_enabled_action(
                    action,
                    self.context.environment,
                    &Scope::default(),
                    self.evaluator.native,
                )
            });
            let prog = entry.as_ref()?;
            let mut scratch = caches.vm_scratch.try_borrow_mut().ok();
            let mut aux = if scratch.is_none() {
                caches.aux_vm_scratch.try_borrow_mut().ok()
            } else {
                None
            };
            let sc = scratch.as_deref_mut().or(aux.as_deref_mut())?;
            crate::vm::eval_bool_in(prog, slots, None, self.evaluator.native, mode, sc)
        })
    }

    fn speculate(
        &mut self,
        goal: Goal<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
        enabled: bool,
    ) -> Result<bool> {
        let mark = self.evaluator.effects.len();
        // The witness state has its own primed values.
        let primed = std::mem::replace(
            &mut self.evaluator.primed_state_op_cache,
            crate::StateOpCache::new(),
        );
        let result = Solver::speculate(self, goal, span, view, enabled);
        self.evaluator.primed_state_op_cache = primed;
        if enabled {
            self.evaluator.effects.truncate(mark);
        }
        result
    }
}
