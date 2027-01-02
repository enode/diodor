//! Names, operators and what an expression depends on.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use diodor_eval::Parameter;
use diodor_model::{Capture, DeclarationId, Model, Term};
use diodor_syntax::{
    Binder, Bound, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
};
use diodor_values::Value;

use super::compile::Compiler;
use super::symmetry::Group;
use super::value::{Memo, Val};
use super::{Decline, Result};

/// The names visible at an expression, innermost first.
pub(super) type Scope<'m, 'p> = Option<Rc<Frame<'m, 'p>>>;

pub(super) struct Frame<'m, 'p> {
    name: &'p str,
    pub(super) binding: Binding<'m, 'p>,
    parent: Scope<'m, 'p>,
}

/// An unevaluated definition or argument with its own scope.
#[derive(Clone)]
pub(super) struct Lazy<'m, 'p> {
    pub(super) expr: &'m Expr<'p>,
    pub(super) scope: Scope<'m, 'p>,
    pub(super) memo: Rc<RefCell<Option<Memo>>>,
    flags: Rc<Cell<Option<Flags>>>,
    /// Whether TLC evaluates this to a value, so that a condition in it does not
    /// branch for each way it holds.
    pub(super) is_value: bool,
}

pub(super) type Names<'p> = Rc<[&'p str]>;

#[derive(Clone)]
pub(super) enum Binding<'m, 'p> {
    Value(Val),
    Lazy(Lazy<'m, 'p>),
    /// An operator, evaluated in the scope of its own frame.
    Operator(Names<'p>, &'m Expr<'p>),
    /// A function definition, evaluated in the scope of its own frame.
    Function(&'m [Bound<'p>], &'m Expr<'p>),
    /// An operator argument, named in the caller's scope.
    Alias(&'m Expr<'p>, Scope<'m, 'p>),
}

/// What a call runs.
pub(super) enum Callee<'m, 'p> {
    Body {
        parameters: Names<'p>,
        body: &'m Expr<'p>,
        scope: Scope<'m, 'p>,
    },
    Standard(&'m str),
}

/// What an expression mentions, including through the operators it calls.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct Flags(u8);

impl Flags {
    /// Reads a state variable.
    pub(super) const STATE: Self = Self(1);
    /// Reads a successor's variable.
    pub(super) const PRIMED: Self = Self(2);
    pub(super) const CHOOSE: Self = Self(4);
    /// Builds a set that TLC does not enumerate in normalized order.
    pub(super) const UNORDERED: Self = Self(8);
    /// Can tell model values apart: makes a choice, or names one of them.
    pub(super) const PICKS: Self = Self(16);
    const ALL: Self = Self(31);

    /// Whether any flag of `other` is set.
    pub(super) const fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Debug, Default)]
pub(super) struct Info<'p> {
    /// Local names, including those bound inside the expression.
    pub(super) names: Vec<&'p str>,
    pub(super) flags: Flags,
}

/// `scope` with one more name.
pub(super) fn bind<'m, 'p>(
    scope: &Scope<'m, 'p>,
    name: &'p str,
    binding: Binding<'m, 'p>,
) -> Scope<'m, 'p> {
    let parent = scope.clone();
    Scope::from(Rc::new(Frame {
        name,
        binding,
        parent,
    }))
}

pub(super) fn find<'m, 'p>(scope: &Scope<'m, 'p>, name: &str) -> Option<Rc<Frame<'m, 'p>>> {
    let mut frame = scope.as_ref();
    while let Some(current) = frame {
        if current.name == name {
            return Some(Rc::clone(current));
        }
        frame = current.parent.as_ref();
    }
    None
}

fn lazy<'m, 'p>(expr: &'m Expr<'p>, scope: &Scope<'m, 'p>, is_value: bool) -> Binding<'m, 'p> {
    Binding::Lazy(Lazy {
        expr,
        scope: scope.clone(),
        memo: Rc::default(),
        flags: Rc::default(),
        is_value,
    })
}

pub(super) fn ungroup<'m, 'p>(mut expr: &'m Expr<'p>) -> &'m Expr<'p> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

/// The declaration a resolved name stands for, after configuration.
pub(super) fn declaration(model: &Model<'_, '_, '_, '_>, name: &str) -> Option<DeclarationId> {
    model.effective_declaration(model.executable().reference(name)?)
}

/// Standard operators whose result depends on the names of model values, or on
/// more than the arguments.
const TELLS_APART: [&str; 9] = [
    "ToString",
    "JavaTime",
    "RandomElement",
    "Random",
    "TLCGet",
    "TLCSet",
    "TLCFP",
    "Print",
    "PrintT",
];

/// What each declared operator depends on, followed through its calls.
pub(super) fn declared_flags<'m>(
    model: &'m Model<'m, '_, 'm, 'm>,
    group: Option<&Group>,
) -> Vec<Flags> {
    let executable = model.executable();
    let declarations = executable.program().declarations();
    let mut flags = Vec::with_capacity(declarations.len());
    let mut calls: Vec<Vec<usize>> = Vec::with_capacity(declarations.len());
    let positions: HashMap<DeclarationId, usize> = declarations
        .iter()
        .enumerate()
        .map(|(at, declaration)| (declaration.id, at))
        .collect();
    for declaration in declarations {
        let mut own = Flags::default();
        let mut called = Vec::new();
        if let Some(body) = executable.body(declaration.id) {
            visit(body, &mut |expr| {
                own = own.or(direct_flags(expr));
                own = own.or(literal_flags(model, group, expr));
                let target = global_name(expr).and_then(|name| self::declaration(model, name));
                called.extend(target.and_then(|id| positions.get(&id)));
            });
        } else if declaration
            .name
            .is_some_and(|name| TELLS_APART.contains(&name))
        {
            own = Flags::PICKS;
        }
        flags.push(own);
        calls.push(called);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for at in 0..flags.len() {
            let all = calls[at]
                .iter()
                .fold(flags[at], |all, &callee| all.or(flags[callee]));
            changed |= all != flags[at];
            flags[at] = all;
        }
    }
    flags
}

fn visit<'e, 'p>(expr: &'e Expr<'p>, see: &mut dyn FnMut(&'e Expr<'p>)) {
    see(expr);
    expr.any_child(&mut |child| {
        visit(child, see);
        false
    });
}

fn global_name<'p>(expr: &Expr<'p>) -> Option<&'p str> {
    match &expr.kind {
        ExprKind::GlobalRead { name, .. } => Some(name),
        ExprKind::GlobalCall { name, .. } => Some(name.text),
        ExprKind::Call { name, .. } if name.text.starts_with('!') => Some(name.text),
        // An operator passed as an argument.
        ExprKind::Identifier(name) if name.starts_with('!') => Some(name),
        _ => None,
    }
}

/// Whether an expression names a model value that symmetry moves.
fn literal_flags(model: &Model<'_, '_, '_, '_>, group: Option<&Group>, expr: &Expr<'_>) -> Flags {
    let value = global_name(expr)
        .and_then(|name| model.executable().reference(name))
        .and_then(|id| model.literal(id));
    match (group, value) {
        (Some(group), Some(value)) if !group.preserves(value) => Flags::PICKS,
        _ => Flags::default(),
    }
}

fn direct_flags(expr: &Expr<'_>) -> Flags {
    let next_state = Flags::STATE.or(Flags::PRIMED);
    match &expr.kind {
        ExprKind::StateRead { .. } => Flags::STATE,
        ExprKind::Choose { .. } => Flags::CHOOSE.or(Flags::PICKS),
        ExprKind::FunctionSet { .. }
        | ExprKind::RecordSet(_)
        | ExprKind::CartesianProduct { .. } => Flags::UNORDERED,
        ExprKind::Prefix { operator, .. } => match operator.kind {
            OperatorKind::PowerSet | OperatorKind::BigUnion => Flags::UNORDERED,
            OperatorKind::Unchanged | OperatorKind::Enabled => next_state,
            _ => Flags::default(),
        },
        ExprKind::Postfix { operator, .. } if operator.kind == OperatorKind::Prime => next_state,
        ExprKind::Action { .. } | ExprKind::Fairness { .. } => next_state,
        _ => Flags::default(),
    }
}

impl<'m, 'p> Compiler<'m, 'p, '_> {
    pub(super) fn info(&mut self, expr: &'m Expr<'p>) -> Rc<Info<'p>> {
        let key = std::ptr::from_ref(expr);
        if let Some(info) = self.infos.get(&key) {
            return Rc::clone(info);
        }
        let mut info = Info::default();
        let model = self.model;
        let (declared, group) = (&self.declared, self.group);
        visit(expr, &mut |expr| {
            info.flags = info.flags.or(direct_flags(expr));
            info.flags = info.flags.or(literal_flags(model, group, expr));
            match &expr.kind {
                ExprKind::Identifier(name) if model.executable().reference(name).is_none() => {
                    info.names.push(name);
                }
                ExprKind::At => info.names.push("@"),
                // A local operator can be renamed to a key like a global's.
                ExprKind::Call { name, .. }
                    if model.executable().reference(name.text).is_none() =>
                {
                    info.names.push(name.text);
                }
                _ => {
                    let called = global_name(expr).and_then(|name| declaration(model, name));
                    if let Some(flags) = called.and_then(|id| declared.get(&id)) {
                        info.flags = info.flags.or(*flags);
                    }
                }
            }
        });
        info.names.sort_unstable();
        info.names.dedup();
        let info = Rc::new(info);
        self.infos.insert(key, Rc::clone(&info));
        info
    }

    /// Whether an expression reads no variable.
    pub(super) fn reads_nothing(&mut self, expr: &'m Expr<'p>, scope: &Scope<'m, 'p>) -> bool {
        !self.deep_flags(expr, scope).has(Flags::STATE)
    }

    pub(super) fn lazy_flags(&mut self, lazy: &Lazy<'m, 'p>) -> Flags {
        if let Some(flags) = lazy.flags.get() {
            return flags;
        }
        let flags = self.deep_flags(lazy.expr, &lazy.scope);
        lazy.flags.set(Some(flags));
        flags
    }

    /// The flags of `expr` and of every definition it reads in `scope`.
    pub(super) fn deep_flags(&mut self, expr: &'m Expr<'p>, scope: &Scope<'m, 'p>) -> Flags {
        let info = self.info(expr);
        let mut flags = info.flags;
        for name in &info.names {
            let Some(frame) = find(scope, name) else {
                continue;
            };
            flags = flags.or(match &frame.binding {
                Binding::Value(_) => Flags::default(),
                Binding::Lazy(lazy) => self.lazy_flags(lazy),
                Binding::Alias(expr, scope) => self.deep_flags(expr, scope),
                Binding::Operator(_, body) => self.definition_flags(&frame, [*body]),
                Binding::Function(bounds, body) => {
                    let domains = bounds.iter().map(|bound| &bound.domain);
                    self.definition_flags(&frame, domains.chain([*body]))
                }
            });
        }
        flags
    }

    /// The definition can call itself, so look no further than its own parts.
    fn definition_flags(
        &mut self,
        frame: &Frame<'m, 'p>,
        parts: impl IntoIterator<Item = &'m Expr<'p>>,
    ) -> Flags {
        let mut flags = Flags::default();
        for part in parts {
            let own = self.info(part);
            flags = flags.or(own.flags);
            for inner in own.names.iter().filter(|inner| **inner != frame.name) {
                if let Some(outer) = find(&frame.parent, inner) {
                    flags = flags.or(self.binding_flags(&outer.binding));
                }
            }
        }
        flags
    }

    /// Whether TLC visits the elements of the set `expr` evaluates to in
    /// normalized order. Sets such as `SUBSET S` have an order of their own.
    pub(super) fn ordered(&mut self, expr: &'m Expr<'p>, scope: &Scope<'m, 'p>) -> Result<bool> {
        self.enter()?;
        let ordered = match &expr.kind {
            ExprKind::Group(inner) => self.ordered(inner, scope)?,
            ExprKind::Set(_) | ExprKind::SetMap { .. } | ExprKind::StateRead { .. } => true,
            ExprKind::SetFilter { bound, .. } => self.ordered(&bound.domain, scope)?,
            ExprKind::Binary {
                left,
                operator,
                right,
            } if matches!(
                operator.kind,
                OperatorKind::Union | OperatorKind::Intersect | OperatorKind::SetDifference
            ) =>
            {
                self.ordered(left, scope)? && self.ordered(right, scope)?
            }
            ExprKind::Let { definitions, body } => {
                self.ordered(body, &define(definitions, scope)?)?
            }
            ExprKind::Identifier(name) => match find(scope, name) {
                Some(frame) => match &frame.binding {
                    Binding::Value(_) => true,
                    Binding::Lazy(lazy) => self.ordered(lazy.expr, &lazy.scope)?,
                    _ => false,
                },
                None => false,
            },
            ExprKind::GlobalRead { name, .. } => self.ordered_call(name, &[], scope)?,
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => {
                self.ordered_call(name.text, arguments, scope)?
            }
            _ => !self.deep_flags(expr, scope).has(Flags::UNORDERED),
        };
        self.leave();
        Ok(ordered)
    }

    fn ordered_call(
        &mut self,
        name: &str,
        arguments: &'m [Expr<'p>],
        scope: &Scope<'m, 'p>,
    ) -> Result<bool> {
        let configured = self.model.executable().reference(name);
        if configured.is_some_and(|id| self.model.literal(id).is_some()) {
            return Ok(true);
        }
        match self.callee(name, scope)? {
            Callee::Body {
                parameters,
                body,
                scope: own,
            } => {
                let own = self.pass(&parameters, arguments, &own, scope)?;
                self.ordered(body, &own)
            }
            Callee::Standard(name) => Ok(name == ".."),
        }
    }

    fn binding_flags(&mut self, binding: &Binding<'m, 'p>) -> Flags {
        match binding {
            Binding::Value(_) => Flags::default(),
            Binding::Lazy(lazy) => self.lazy_flags(lazy),
            Binding::Alias(expr, scope) => self.deep_flags(expr, scope),
            // Assume the worst for a definition nested in a definition.
            Binding::Operator(..) | Binding::Function(..) => Flags::ALL,
        }
    }

    /// The scope a factored predicate is evaluated in.
    pub(super) fn term_scope(&self, term: &'m Term<'m, 'p>) -> Result<Scope<'m, 'p>> {
        let mut scope = None;
        for capture in &term.captures {
            scope = match capture {
                Capture::Let { definitions, .. } => define(definitions, &scope)?,
                Capture::Call {
                    callee, arguments, ..
                } => {
                    let parameters = self
                        .model
                        .executable()
                        .parameters(*callee)
                        .map(parameter_names)
                        .ok_or(Decline("captured call"))?;
                    self.pass(&parameters, arguments, &None, &scope)?
                }
                Capture::ForAll { .. } => return Err(Decline("captured quantifier")),
            };
        }
        Ok(scope)
    }

    /// Bind the arguments of a call, unevaluated.
    pub(super) fn pass(
        &self,
        parameters: &[&'p str],
        arguments: &'m [Expr<'p>],
        scope: &Scope<'m, 'p>,
        caller: &Scope<'m, 'p>,
    ) -> Result<Scope<'m, 'p>> {
        self.pass_as(parameters, arguments, scope, caller, false)
    }

    /// Bind arguments that TLC evaluates to values, or only when they are read.
    pub(super) fn pass_as(
        &self,
        parameters: &[&'p str],
        arguments: &'m [Expr<'p>],
        scope: &Scope<'m, 'p>,
        caller: &Scope<'m, 'p>,
        is_value: bool,
    ) -> Result<Scope<'m, 'p>> {
        if parameters.len() != arguments.len() {
            return Err(Decline("call with another number of arguments"));
        }
        let mut scope = scope.clone();
        for (parameter, argument) in parameters.iter().zip(arguments) {
            let binding = if self.is_operator(argument, caller) {
                Binding::Alias(argument, caller.clone())
            } else {
                lazy(argument, caller, is_value)
            };
            scope = bind(&scope, parameter, binding);
        }
        Ok(scope)
    }

    fn is_operator(&self, argument: &Expr<'p>, caller: &Scope<'m, 'p>) -> bool {
        match &argument.kind {
            ExprKind::Lambda { .. } | ExprKind::OperatorArgument(_) => true,
            ExprKind::Identifier(name) if let Some(frame) = find(caller, name) => {
                matches!(frame.binding, Binding::Operator(..) | Binding::Alias(..))
            }
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                declaration(self.model, name)
                    .and_then(|id| self.model.executable().parameters(id))
                    .is_some_and(|parameters| !parameters.is_empty())
            }
            _ => false,
        }
    }

    /// Resolve the operator or nullary definition called `name`.
    pub(super) fn callee(&self, name: &str, scope: &Scope<'m, 'p>) -> Result<Callee<'m, 'p>> {
        if let Some(frame) = find(scope, name) {
            return match &frame.binding {
                Binding::Operator(parameters, body) => Ok(Callee::Body {
                    parameters: Rc::clone(parameters),
                    body,
                    scope: Some(Rc::clone(&frame)),
                }),
                Binding::Lazy(lazy) => Ok(Callee::Body {
                    parameters: Rc::new([]),
                    body: lazy.expr,
                    scope: lazy.scope.clone(),
                }),
                Binding::Alias(expr, scope) => self.aliased(expr, scope),
                Binding::Value(_) | Binding::Function(..) => Err(Decline("call of a value")),
            };
        }
        let id = declaration(self.model, name).ok_or(Decline("unresolved operator"))?;
        let executable = self.model.executable();
        if let (Some(body), Some(parameters)) = (executable.body(id), executable.parameters(id)) {
            return Ok(Callee::Body {
                parameters: parameter_names(parameters),
                body,
                scope: None,
            });
        }
        executable
            .program()
            .declaration(id)
            .name
            .map(Callee::Standard)
            .ok_or(Decline("operator without a body"))
    }

    fn aliased(&self, expr: &'m Expr<'p>, scope: &Scope<'m, 'p>) -> Result<Callee<'m, 'p>> {
        match &expr.kind {
            ExprKind::Lambda { parameters, body } => Ok(Callee::Body {
                parameters: parameters.iter().map(|name| name.text).collect(),
                body,
                scope: scope.clone(),
            }),
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                self.callee(name, scope)
            }
            _ => Err(Decline("operator argument")),
        }
    }
}

fn parameter_names<'p>(parameters: &[Parameter<'p>]) -> Names<'p> {
    parameters
        .iter()
        .map(|parameter| match *parameter {
            Parameter::Value(name) | Parameter::Operator { name, .. } => name,
        })
        .collect()
}

/// Enter the definitions of a `LET`.
pub(super) fn define<'m, 'p>(
    definitions: &'m [LocalDefinition<'p>],
    scope: &Scope<'m, 'p>,
) -> Result<Scope<'m, 'p>> {
    let mut scope = scope.clone();
    for definition in definitions {
        // TLC rejects this. Here, the body would see its own definition.
        if let LocalDefinitionKind::Operator {
            name: OperatorName::Named(name),
            ..
        }
        | LocalDefinitionKind::Function { name, .. } = &definition.kind
            && find(&scope, name.text).is_some()
        {
            return Err(Decline("definition that shadows another one"));
        }
        scope = match &definition.kind {
            LocalDefinitionKind::Recursive(_) => scope,
            LocalDefinitionKind::Operator {
                name: OperatorName::Named(name),
                parameters,
                body,
                ..
            } => {
                let names: Option<Names<'p>> = parameters
                    .iter()
                    .map(|parameter| match parameter.name {
                        OperatorName::Named(name) => Some(name.text),
                        OperatorName::Symbolic(_) => None,
                    })
                    .collect();
                let names = names.ok_or(Decline("symbolic parameter"))?;
                let binding = if names.is_empty() {
                    lazy(body, &scope, false)
                } else {
                    Binding::Operator(names, body)
                };
                bind(&scope, name.text, binding)
            }
            LocalDefinitionKind::Function {
                name, bounds, body, ..
            } => bind(&scope, name.text, Binding::Function(bounds, body)),
            _ => return Err(Decline("local instance")),
        };
    }
    Ok(scope)
}

/// Bind one element to a name or a tuple of names.
pub(super) fn bind_element<'m, 'p>(
    scope: &Scope<'m, 'p>,
    binder: &'m Binder<'p>,
    at: usize,
    value: &Val,
    fields: Option<&super::value::Fields>,
) -> Result<Scope<'m, 'p>> {
    let names = match binder {
        Binder::Names(names) => {
            let name = names.get(at).ok_or(Decline("binder"))?;
            return Ok(bind(scope, name.text, Binding::Value(value.clone())));
        }
        Binder::Tuple { names, .. } => names,
    };
    let fields = fields.ok_or(Decline("tuple pattern over another type"))?;
    if fields.keys.len() != names.len() {
        return Err(Decline("tuple pattern of another length"));
    }
    let mut scope = scope.clone();
    for (name, position) in names.iter().zip(1..) {
        let value = fields
            .get(&Value::int(position))
            .ok_or(Decline("tuple pattern over another type"))?;
        scope = bind(&scope, name.text, Binding::Value(value.clone()));
    }
    Ok(scope)
}
