use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use diodor_syntax::{
    ActionKind, Bound, ExceptSelector, Expr, ExprKind as E, LocalDefinition,
    LocalDefinitionKind as L, OperatorKind as O, QuantifierBindings, QuantifierKind, Span,
};

use crate::{
    DeclarationId, DeclarationKind, Diagnostic, DiagnosticKind as Kind, Executable, Location,
    configured::{Binding, formal_arity},
    resolve::{binder_names, formal_name, operator_name},
};

/// Computational level of a selected expression.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub enum Level {
    /// Depends only on constants and bound values.
    #[default]
    Constant,
    /// Can depend on the current state.
    State,
    /// Can depend on a transition's current and successor states.
    Action,
    /// Can constrain a sequence of states or transitions.
    Temporal,
}

type Result<T> = std::result::Result<T, Box<Diagnostic>>;
type Key = (DeclarationId, Vec<Level>);

#[derive(Clone)]
enum Input<'a, 'src> {
    Value(Level),
    Actual {
        level: Level,
        owner: DeclarationId,
        scope: Rc<Scope<'a, 'src>>,
    },
    Operator(Callable<'a, 'src>),
}

impl Input<'_, '_> {
    const fn value_level(&self) -> Option<Level> {
        match self {
            Self::Value(level) | Self::Actual { level, .. } => Some(*level),
            Self::Operator(_) => None,
        }
    }
}

#[derive(Clone)]
enum Callable<'a, 'src> {
    Global(DeclarationId),
    Local(Rc<Local<'a, 'src>>),
    /// Forward-declared `RECURSIVE` local operator whose recursive call contributes
    /// the max level of its value arguments.
    RecursiveLocal(Vec<usize>),
}

struct Local<'a, 'src> {
    owner: DeclarationId,
    formals: Vec<(&'src str, usize)>,
    body: &'a Expr<'src>,
    scope: Scope<'a, 'src>,
    /// Levels for value arguments, and the pass that found them.
    memo: RefCell<BTreeMap<Vec<Level>, (usize, Level)>>,
}

#[derive(Clone, Default)]
pub(crate) struct Scope<'a, 'src> {
    bindings: BTreeMap<&'src str, Input<'a, 'src>>,
}

pub(crate) struct Analyzer<'bindings, 'a, 'p, 'ast, 'src> {
    executable: &'a Executable<'p, 'ast, 'src>,
    bindings: &'bindings [Binding],
    memo: BTreeMap<Key, Level>,
    seeds: BTreeMap<Key, Level>,
    active: BTreeSet<Key>,
    depth: usize,
    cycle: bool,
    /// Counts passes over a recursive group. A level holds for one pass.
    pass: usize,
}

impl<'bindings, 'a, 'p, 'ast, 'src> Analyzer<'bindings, 'a, 'p, 'ast, 'src> {
    pub(crate) const fn new(
        executable: &'a Executable<'p, 'ast, 'src>,
        bindings: &'bindings [Binding],
    ) -> Self {
        Self {
            executable,
            bindings,
            memo: BTreeMap::new(),
            seeds: BTreeMap::new(),
            active: BTreeSet::new(),
            depth: 0,
            cycle: false,
            pass: 0,
        }
    }

    fn fixpoint(&mut self, mut step: impl FnMut(&mut Self) -> Result<Level>) -> Result<Level> {
        // A recursive group starts at the least level and is reconsidered
        // until the reachable calls stabilize.
        self.pass += 1;
        let mut level = step(self)?;
        while self.cycle && self.memo != self.seeds {
            self.pass += 1;
            self.cycle = false;
            self.seeds = std::mem::take(&mut self.memo);
            level = step(self)?;
        }
        Ok(level)
    }

    pub(crate) fn measure(
        &mut self,
        owner: DeclarationId,
        expr: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        self.fixpoint(|checker| checker.expr(owner, expr, scope))
    }

    pub(crate) fn definition(&mut self, id: DeclarationId) -> Result<Level> {
        let arity = self.executable.program.declaration(id).arity;
        self.fixpoint(|checker| checker.global(id, vec![Input::Value(Level::Constant); arity]))
    }

    pub(crate) fn error(
        &self,
        owner: DeclarationId,
        span: Span,
        kind: Kind,
        message: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic {
            kind,
            location: Location::Source {
                module: self.executable.program.declaration(owner).module.into(),
                span,
            },
            message: message.into(),
        }
    }

    fn global(&mut self, id: DeclarationId, inputs: Vec<Input<'a, 'p>>) -> Result<Level> {
        let Binding::Source(target) = self.bindings[id.0] else {
            return Ok(Level::Constant);
        };
        let declaration = self.executable.program.declaration(target);
        if declaration.kind == DeclarationKind::Variable {
            return Ok(Level::State);
        }
        let Some(body) = self.executable.body(target) else {
            let base = inputs
                .iter()
                .filter_map(Input::value_level)
                .max()
                .unwrap_or_default();
            let mut level = base;
            for (index, input) in inputs.into_iter().enumerate() {
                if let Input::Operator(callable) = input {
                    let inputs = vec![Input::Value(base); formal_arity(declaration, index)];
                    level = level.max(self.apply(callable, inputs)?);
                }
            }
            return Ok(level);
        };
        let key = inputs
            .iter()
            .map(Input::value_level)
            .collect::<Option<Vec<_>>>()
            .map(|levels| (target, levels));
        if let Some(key) = &key {
            if let Some(level) = self.memo.get(key) {
                return Ok(*level);
            }
            if !self.active.insert(key.clone()) {
                self.cycle = true;
                return Ok(self.seeds.get(key).copied().unwrap_or_default());
            }
        }
        if self.depth >= 64 {
            return Err(Box::new(self.error(
                target,
                body.span,
                Kind::Unsupported("computational level depth"),
                "computational level analysis exceeded the operator call depth limit",
            )));
        }
        let scope = Scope {
            bindings: self
                .executable
                .signatures(target)
                .unwrap_or_default()
                .iter()
                .map(|formal| formal.name.text)
                .zip(inputs)
                .collect(),
        };
        self.depth += 1;
        let result = self.expr(target, body, &scope);
        self.depth -= 1;
        if let Some(key) = key {
            self.active.remove(&key);
            if let Ok(level) = result {
                self.memo.insert(key, level);
            }
        }
        result
    }

    fn named(
        &mut self,
        owner: DeclarationId,
        name: &str,
        args: &'a [Expr<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        let callable = match scope.bindings.get(name) {
            Some(Input::Value(level) | Input::Actual { level, .. }) => return Ok(*level),
            Some(Input::Operator(callable)) => callable.clone(),
            None => Callable::Global(
                self.executable
                    .reference(name)
                    .expect("checked global name"),
            ),
        };
        match callable {
            Callable::Global(id) => {
                let id = match self.bindings[id.0] {
                    Binding::Source(id) => id,
                    Binding::Literal(_) => return Ok(Level::Constant),
                };
                let declaration = self.executable.program.declaration(id);
                let inputs = args
                    .iter()
                    .enumerate()
                    .map(|(index, arg)| {
                        self.argument(owner, arg, formal_arity(declaration, index), scope)
                    })
                    .collect::<Result<_>>()?;
                self.global(id, inputs)
            }
            Callable::Local(operator) => {
                let inputs = args
                    .iter()
                    .zip(&operator.formals)
                    .map(|(arg, (_, arity))| self.argument(owner, arg, *arity, scope))
                    .collect::<Result<Vec<_>>>()?;
                self.apply(Callable::Local(operator), inputs)
            }
            Callable::RecursiveLocal(arities) => {
                let inputs = args
                    .iter()
                    .zip(&arities)
                    .map(|(arg, &arity)| self.argument(owner, arg, arity, scope))
                    .collect::<Result<Vec<_>>>()?;
                self.apply(Callable::RecursiveLocal(arities), inputs)
            }
        }
    }

    fn apply(&mut self, callable: Callable<'a, 'p>, inputs: Vec<Input<'a, 'p>>) -> Result<Level> {
        match callable {
            Callable::Global(id) => self.global(id, inputs),
            Callable::Local(operator) => {
                let key: Option<Vec<_>> = inputs.iter().map(Input::value_level).collect();
                if let Some(key) = &key
                    && let Some(&(pass, level)) = operator.memo.borrow().get(key)
                    && pass == self.pass
                {
                    return Ok(level);
                }
                let mut local = operator.scope.clone();
                local
                    .bindings
                    .extend(operator.formals.iter().map(|&(name, _)| name).zip(inputs));
                if self.depth >= 64 {
                    return Err(Box::new(self.error(
                        operator.owner,
                        operator.body.span,
                        Kind::Unsupported("computational level depth"),
                        "computational level analysis exceeded the operator call depth limit",
                    )));
                }
                self.depth += 1;
                let level = self.expr(operator.owner, operator.body, &local);
                self.depth -= 1;
                if let (Some(key), Ok(level)) = (key, &level) {
                    operator.memo.borrow_mut().insert(key, (self.pass, *level));
                }
                level
            }
            Callable::RecursiveLocal(_) => Ok(inputs
                .iter()
                .filter_map(Input::value_level)
                .fold(Level::Constant, Level::max)),
        }
    }

    fn argument(
        &mut self,
        owner: DeclarationId,
        expr: &'a Expr<'p>,
        arity: usize,
        scope: &Scope<'a, 'p>,
    ) -> Result<Input<'a, 'p>> {
        if arity == 0 {
            return Ok(Input::Value(self.expr(owner, expr, scope)?));
        }
        Ok(Input::Operator(match &expr.kind {
            E::Group(inner) => return self.argument(owner, inner, arity, scope),
            E::Identifier(name) | E::StateRead { name, .. } | E::GlobalRead { name, .. } => {
                if let Some(Input::Operator(callable)) = scope.bindings.get(name) {
                    callable.clone()
                } else {
                    Callable::Global(
                        self.executable
                            .reference(name)
                            .expect("checked operator actual"),
                    )
                }
            }
            E::Lambda { parameters, body } => Callable::Local(Rc::new(Local {
                owner,
                formals: parameters.iter().map(|name| (name.text, 0)).collect(),
                body,
                scope: scope.clone(),
                memo: RefCell::default(),
            })),
            _ => {
                return Err(Box::new(self.error(
                    owner,
                    expr.span,
                    Kind::Unsupported("operator actual level"),
                    "cannot infer the computational level of this operator argument",
                )));
            }
        }))
    }

    pub(crate) fn enter_call(
        &mut self,
        owner: DeclarationId,
        target: DeclarationId,
        args: &'a [Expr<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<Scope<'a, 'p>> {
        let formals = self
            .executable
            .signatures(target)
            .unwrap_or_else(|| self.executable.program.declaration(target).parameters)
            .iter()
            .map(|formal| (formal.name.text, formal.arity));
        self.capture_actuals(owner, formals, args, scope, Scope::default())
    }

    fn capture_actuals(
        &mut self,
        owner: DeclarationId,
        formals: impl Iterator<Item = (&'p str, usize)>,
        args: &'a [Expr<'p>],
        scope: &Scope<'a, 'p>,
        mut local: Scope<'a, 'p>,
    ) -> Result<Scope<'a, 'p>> {
        let caller = Rc::new(scope.clone());
        for ((name, arity), arg) in formals.zip(args) {
            let input = self.argument(owner, arg, arity, scope)?;
            local.bindings.insert(
                name,
                match input {
                    Input::Value(level) => Input::Actual {
                        level,
                        owner,
                        scope: Rc::clone(&caller),
                    },
                    input => input,
                },
            );
        }
        Ok(local)
    }

    /// The source owner and level scope for a call factored out by the compiler.
    pub(crate) fn expansion_scope(
        &mut self,
        owner: DeclarationId,
        name: &str,
        args: &'a [Expr<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<Option<(DeclarationId, Scope<'a, 'p>)>> {
        let callable = match scope.bindings.get(name) {
            Some(Input::Actual { owner, scope, .. }) => {
                return Ok(Some((*owner, (**scope).clone())));
            }
            Some(Input::Value(_)) => return Ok(None),
            Some(Input::Operator(callable)) => callable.clone(),
            None => {
                let Some(id) = self.executable.reference(name) else {
                    return Ok(None);
                };
                Callable::Global(id)
            }
        };
        match callable {
            Callable::Global(id) => {
                let Binding::Source(id) = self.bindings[id.0] else {
                    return Ok(None);
                };
                if self.executable.body(id).is_none() {
                    return Ok(None);
                }
                Ok(Some((id, self.enter_call(owner, id, args, scope)?)))
            }
            Callable::Local(local) => {
                let nested = self.capture_actuals(
                    owner,
                    local.formals.iter().copied(),
                    args,
                    scope,
                    local.scope.clone(),
                )?;
                Ok(Some((local.owner, nested)))
            }
            Callable::RecursiveLocal(_) => Ok(None),
        }
    }

    pub(crate) fn enter_bounds(
        &mut self,
        owner: DeclarationId,
        bounds: &'a [Bound<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<(Scope<'a, 'p>, Level)> {
        let mut level = Level::Constant;
        let mut local = scope.clone();
        for bound in bounds {
            level = level.max(self.expr(owner, &bound.domain, scope)?);
            for name in binder_names(&bound.binder) {
                local
                    .bindings
                    .insert(name.text, Input::Value(Level::Constant));
            }
        }
        Ok((local, level))
    }

    pub(crate) fn enter_let(
        &mut self,
        owner: DeclarationId,
        defs: &'a [LocalDefinition<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<Scope<'a, 'p>> {
        let mut local = scope.clone();
        for definition in defs {
            match &definition.kind {
                L::Operator {
                    name,
                    parameters,
                    body,
                    ..
                } => {
                    let name = operator_name(*name, parameters.len()).text;
                    let closure = Local {
                        owner,
                        formals: parameters
                            .iter()
                            .map(|param| (formal_name(param).text, param.arity))
                            .collect(),
                        body,
                        scope: local.clone(),
                        memo: RefCell::default(),
                    };
                    local
                        .bindings
                        .insert(name, Input::Operator(Callable::Local(Rc::new(closure))));
                }
                L::Function {
                    name, bounds, body, ..
                } => {
                    let (mut body_scope, domain) = self.enter_bounds(owner, bounds, &local)?;
                    body_scope
                        .bindings
                        .insert(name.text, Input::Value(Level::Constant));
                    let level = domain.max(self.expr(owner, body, &body_scope)?);
                    local.bindings.insert(name.text, Input::Value(level));
                }
                L::Recursive(formals) => {
                    for formal in formals {
                        let name = formal_name(formal).text;
                        local.bindings.insert(
                            name,
                            Input::Operator(Callable::RecursiveLocal(vec![0; formal.arity])),
                        );
                    }
                }
                L::Instance { .. } => {}
            }
        }
        Ok(local)
    }

    fn list(
        &mut self,
        owner: DeclarationId,
        mut items: impl Iterator<Item = &'a Expr<'p>>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        items.try_fold(Level::Constant, |level, item| {
            Ok(level.max(self.expr(owner, item, scope)?))
        })
    }

    pub(crate) fn require(
        &self,
        owner: DeclarationId,
        span: Span,
        actual: Level,
        maximum: Level,
        role: &str,
    ) -> Result<()> {
        if actual > maximum {
            return Err(Box::new(self.error(
                owner,
                span,
                Kind::InvalidLevel,
                format!("{role} requires level at most {maximum:?}, got {actual:?}"),
            )));
        }
        Ok(())
    }

    fn expr(
        &mut self,
        owner: DeclarationId,
        expr: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        Ok(match &expr.kind {
            E::Identifier(name) | E::StateRead { name, .. } | E::GlobalRead { name, .. } => {
                self.named(owner, name, &[], scope)?
            }
            E::Call { name, arguments }
            | E::GlobalCall {
                name, arguments, ..
            } => self.named(owner, name.text, arguments, scope)?,
            E::Boolean(_) | E::Int(_) | E::Integer(_) | E::String(_) | E::ConstSlot { .. } => {
                Level::Constant
            }
            E::Group(inner) | E::Field { target: inner, .. } => self.expr(owner, inner, scope)?,
            E::Tuple(items) | E::Set(items) | E::CartesianProduct { factors: items, .. } => {
                self.list(owner, items.iter(), scope)?
            }
            E::Record(fields) | E::RecordSet(fields) => {
                self.list(owner, fields.iter().map(|field| &field.value), scope)?
            }
            E::Index { target, arguments } => self.list(
                owner,
                std::iter::once(target.as_ref()).chain(arguments),
                scope,
            )?,
            E::If {
                condition,
                then_branch,
                else_branch,
            } => self.list(
                owner,
                [condition.as_ref(), then_branch, else_branch].into_iter(),
                scope,
            )?,
            E::Case { arms, other } => self.list(
                owner,
                arms.iter()
                    .flat_map(|arm| [&arm.condition, &arm.value])
                    .chain(other.as_deref()),
                scope,
            )?,
            E::FunctionSet { domain, range } => {
                self.list(owner, [domain.as_ref(), range].into_iter(), scope)?
            }
            E::Binary {
                left,
                operator,
                right,
            } => {
                let level = self.list(owner, [left.as_ref(), right].into_iter(), scope)?;
                match operator.kind {
                    O::LeadsTo | O::PlusArrow => Level::Temporal,
                    O::ActionComposition => {
                        self.require(owner, expr.span, level, Level::Action, "action composition")?;
                        Level::Action
                    }
                    _ => level,
                }
            }
            E::Prefix { operator, operand } | E::Postfix { operator, operand } => {
                self.unary_level(owner, *operator, operand, scope)?
            }
            E::Junction { items, .. } => {
                self.list(owner, items.iter().map(|item| &item.operand), scope)?
            }
            _ => return self.scoped_level(owner, expr, scope),
        })
    }

    fn unary_level(
        &mut self,
        owner: DeclarationId,
        operator: diodor_syntax::Operator<'p>,
        operand: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        let level = self.expr(owner, operand, scope)?;
        Ok(match operator.kind {
            O::Prime | O::Unchanged => {
                self.require(owner, operand.span, level, Level::State, operator.text)?;
                Level::Action
            }
            O::Enabled => {
                self.require(owner, operand.span, level, Level::Action, "ENABLED")?;
                Level::State
            }
            O::Always | O::Eventually => {
                // A level-two operand needs an explicit stuttering subscript.
                if level == Level::Action && !self.is_modal_action(operand, operator.kind, scope) {
                    return Err(Box::new(self.error(
                        owner,
                        operand.span,
                        Kind::InvalidLevel,
                        format!(
                            "{} on an action requires a subscripted action",
                            operator.text
                        ),
                    )));
                }
                Level::Temporal
            }
            _ => level,
        })
    }

    fn scoped_level(
        &mut self,
        owner: DeclarationId,
        expr: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        Ok(match &expr.kind {
            E::SetFilter { bound, predicate } => {
                let (local, domain) =
                    self.enter_bounds(owner, std::slice::from_ref(bound.as_ref()), scope)?;
                domain.max(self.expr(owner, predicate, &local)?)
            }
            E::Function { bounds, body }
            | E::SetMap {
                bounds,
                element: body,
            } => {
                let (local, domain) = self.enter_bounds(owner, bounds, scope)?;
                domain.max(self.expr(owner, body, &local)?)
            }
            E::Quantifier {
                kind,
                bindings,
                body,
            } => self.quantifier_level(owner, *kind, bindings, body, scope)?,
            E::Choose {
                binder,
                domain,
                predicate,
            } => {
                let level = self.list(owner, domain.as_deref().into_iter(), scope)?;
                let mut local = scope.clone();
                local.bindings.extend(
                    binder_names(binder)
                        .iter()
                        .map(|name| (name.text, Input::Value(Level::Constant))),
                );
                level.max(self.expr(owner, predicate, &local)?)
            }
            E::Let { definitions, body } => {
                let local = self.enter_let(owner, definitions, scope)?;
                self.expr(owner, body, &local)?
            }
            E::Except { target, updates } => self.except_level(owner, target, updates, scope)?,
            E::At => match scope.bindings.get("@") {
                Some(Input::Value(level)) => *level,
                _ => {
                    return Err(Box::new(self.error(
                        owner,
                        expr.span,
                        Kind::UnknownName,
                        "@ requires an EXCEPT replacement",
                    )));
                }
            },
            _ => return self.relation_level(owner, expr, scope),
        })
    }

    fn except_level(
        &mut self,
        owner: DeclarationId,
        target: &'a Expr<'p>,
        updates: &'a [diodor_syntax::ExceptUpdate<'p>],
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        let target_level = self.expr(owner, target, scope)?;
        let mut level = target_level;
        for update in updates {
            let mut selected = target_level;
            for selector in &update.selectors {
                if let ExceptSelector::Index { arguments, .. } = selector {
                    selected = selected.max(self.list(owner, arguments.iter(), scope)?);
                }
            }
            let mut local = scope.clone();
            local.bindings.insert("@", Input::Value(selected));
            level = level
                .max(selected)
                .max(self.expr(owner, &update.value, &local)?);
        }
        Ok(level)
    }

    fn quantifier_level(
        &mut self,
        owner: DeclarationId,
        kind: QuantifierKind,
        bindings: &'a QuantifierBindings<'p>,
        body: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        let (local, domain) = match bindings {
            QuantifierBindings::Bounded(bounds) => self.enter_bounds(owner, bounds, scope)?,
            QuantifierBindings::Unbounded(names) => {
                let mut local = scope.clone();
                local.bindings.extend(
                    names
                        .iter()
                        .map(|name| (name.text, Input::Value(Level::Constant))),
                );
                (local, Level::Constant)
            }
        };
        let level = domain.max(self.expr(owner, body, &local)?);
        Ok(
            if matches!(
                kind,
                QuantifierKind::TemporalForAll | QuantifierKind::TemporalExists
            ) {
                Level::Temporal
            } else {
                level
            },
        )
    }

    fn relation_level(
        &mut self,
        owner: DeclarationId,
        expr: &'a Expr<'p>,
        scope: &Scope<'a, 'p>,
    ) -> Result<Level> {
        Ok(match &expr.kind {
            E::Action {
                subscript, actions, ..
            } => {
                let subscript_level = self.expr(owner, subscript, scope)?;
                self.require(
                    owner,
                    subscript.span,
                    subscript_level,
                    Level::State,
                    "action subscript",
                )?;
                for action in actions {
                    let action_level = self.expr(owner, action, scope)?;
                    self.require(
                        owner,
                        action.span,
                        action_level,
                        Level::Action,
                        "subscripted action",
                    )?;
                }
                Level::Action
            }
            E::Fairness {
                subscript, action, ..
            } => {
                let subscript_level = self.expr(owner, subscript, scope)?;
                self.require(
                    owner,
                    subscript.span,
                    subscript_level,
                    Level::State,
                    "fairness subscript",
                )?;
                let action_level = self.expr(owner, action, scope)?;
                self.require(
                    owner,
                    action.span,
                    action_level,
                    Level::Action,
                    "fairness action",
                )?;
                Level::Temporal
            }
            _ => {
                return Err(Box::new(self.error(
                    owner,
                    expr.span,
                    Kind::Unsupported("computational level"),
                    "computational level is unsupported for this expression",
                )));
            }
        })
    }

    fn is_modal_action(&self, mut expr: &'a Expr<'p>, operator: O, scope: &Scope<'a, 'p>) -> bool {
        for _ in 0..=self.bindings.len() {
            match &expr.kind {
                E::Group(inner) => expr = inner,
                E::Identifier(name)
                | E::StateRead { name, .. }
                | E::GlobalRead { name, .. }
                | E::Call {
                    name: diodor_syntax::Name { text: name, .. },
                    ..
                }
                | E::GlobalCall {
                    name: diodor_syntax::Name { text: name, .. },
                    ..
                } => {
                    if let Some(Input::Operator(Callable::Local(local))) = scope.bindings.get(name)
                    {
                        expr = local.body;
                        continue;
                    }
                    let Some(id) = self.executable.reference(name) else {
                        return false;
                    };
                    let Binding::Source(id) = self.bindings[id.0] else {
                        return false;
                    };
                    let Some(body) = self.executable.body(id) else {
                        return false;
                    };
                    expr = body;
                }
                E::Action { kind, .. } => {
                    return matches!(
                        (operator, kind),
                        (O::Always, ActionKind::Square) | (O::Eventually, ActionKind::Angle)
                    );
                }
                _ => return false,
            }
        }
        false
    }
}
