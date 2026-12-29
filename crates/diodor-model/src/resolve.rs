use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use diodor_syntax::{
    Binder, Bound, ExceptSelector, Expr, ExprKind as E, FormalParameter, LocalDefinition,
    LocalDefinitionKind as L, Name, Operator, OperatorKind, OperatorName, QuantifierBindings, Span,
    module::Signature,
};
use diodor_values::{FastHashMap, Value};

use crate::{
    BindError, Declaration, DeclarationId, DeclarationKind, DiagnosticKind as Kind, Program,
    standard,
};

#[derive(Default)]
pub(crate) struct ConstPool {
    values: Vec<Value>,
    strings: FastHashMap<Arc<str>, usize>,
}

impl ConstPool {
    fn intern_string(&mut self, text: &Arc<str>) -> usize {
        if let Some(&slot) = self.strings.get(text) {
            return slot;
        }
        let slot = self.values.len();
        self.values.push(Value::string(text));
        self.strings.insert(Arc::clone(text), slot);
        slot
    }

    fn push(&mut self, value: Value) -> usize {
        let slot = self.values.len();
        self.values.push(value);
        slot
    }

    fn get(&self, slot: usize) -> Option<&Value> {
        self.values.get(slot)
    }

    pub(crate) fn into_slots(self) -> Vec<Value> {
        self.values
    }
}

#[derive(Clone)]
struct Local<'src> {
    key: &'src str,
    arity: usize,
    formals: Vec<usize>,
}

enum Reference<'src> {
    Global(&'src Declaration<'src, 'src>),
    Local(Local<'src>),
}

#[derive(Clone)]
struct LocalInstance<'p> {
    module: &'p str,
    substitutions: BTreeMap<&'p str, Expr<'p>>,
}

#[derive(Clone, Copy)]
struct LookupContext<'p> {
    module: &'p str,
    order: usize,
    instance: Option<usize>,
}

pub(crate) struct Resolver<'program, 'ast, 'src, 'errors> {
    program: &'program Program<'ast, 'src>,
    declaration: &'program Declaration<'ast, 'src>,
    context: LookupContext<'program>,
    state_names: &'errors [&'program str],
    const_pool: &'errors mut ConstPool,
    errors: &'errors mut BindError,
    pub(crate) references: BTreeMap<usize, (Span, DeclarationId)>,
    lexical: Vec<BTreeMap<&'program str, Local<'program>>>,
    prefix_frames: usize,
    local_instances: Vec<BTreeMap<&'program str, LocalInstance<'program>>>,
    active_local_substs: Vec<BTreeMap<&'program str, Expr<'program>>>,
    allow_self: bool,
    /// Keys that inlined substitutions may read, so binders must not reuse them.
    reserved: Vec<BTreeSet<&'program str>>,
    renamed: usize,
}

impl<'p, 'ast, 'src> Resolver<'p, 'ast, 'src, '_> {
    pub(crate) fn new<'errors>(
        program: &'p Program<'ast, 'src>,
        declaration: &'p Declaration<'ast, 'src>,
        state_names: &'errors [&'p str],
        const_pool: &'errors mut ConstPool,
        errors: &'errors mut BindError,
    ) -> Resolver<'p, 'ast, 'src, 'errors> {
        Resolver {
            program,
            declaration,
            context: LookupContext {
                module: declaration.module,
                order: declaration.order,
                instance: declaration.instance,
            },
            state_names,
            const_pool,
            errors,
            references: BTreeMap::new(),
            lexical: Vec::new(),
            prefix_frames: 0,
            local_instances: Vec::new(),
            active_local_substs: Vec::new(),
            allow_self: false,
            reserved: Vec::new(),
            renamed: 0,
        }
    }

    pub(crate) fn body_with_prefix(
        &mut self,
        expr: &mut Expr<'p>,
        prefix: &[Signature<'p>],
        parameters: &mut [Signature<'p>],
    ) {
        if !prefix.is_empty() {
            self.lexical.push(BTreeMap::new());
            for (index, parameter) in prefix.iter().enumerate() {
                self.prefix_formal(parameter.name, parameter.arity, index);
            }
            self.prefix_frames = 1;
        }
        self.lexical.push(BTreeMap::new());
        for parameter in parameters {
            self.formal(&mut parameter.name, parameter.arity);
        }
        self.resolve(expr, 0);
        self.lexical.pop();
        if self.prefix_frames > 0 {
            self.lexical.pop();
            self.prefix_frames = 0;
        }
    }

    pub(crate) fn function_body_with_prefix(
        &mut self,
        expr: &mut Expr<'p>,
        prefix: &[Signature<'p>],
    ) {
        if !prefix.is_empty() {
            self.lexical.push(BTreeMap::new());
            for (index, parameter) in prefix.iter().enumerate() {
                self.prefix_formal(parameter.name, parameter.arity, index);
            }
            self.prefix_frames = 1;
        }
        self.lexical.push(BTreeMap::new());
        if let E::Function { bounds, body } = &mut expr.kind {
            for bound in bounds.iter_mut() {
                self.resolve(&mut bound.domain, 0);
            }
            let prev = std::mem::replace(&mut self.allow_self, true);
            self.lexical.push(BTreeMap::new());
            for bound in bounds.iter_mut() {
                self.binder(&mut bound.binder);
            }
            self.resolve(body, 0);
            self.lexical.pop();
            self.allow_self = prev;
        }
        self.lexical.pop();
        if self.prefix_frames > 0 {
            self.lexical.pop();
            self.prefix_frames = 0;
        }
    }

    fn prefix_formal(&mut self, name: Name<'p>, arity: usize, index: usize) {
        let key = inst_param_key(index).unwrap_or(name.text);
        self.insert(
            name,
            Local {
                key,
                arity,
                formals: vec![0; arity],
            },
        );
    }

    fn in_inner_lexical(&self, name: &str) -> bool {
        let start = if self.context.instance.is_some() {
            self.prefix_frames
        } else {
            0
        };
        self.lexical[start..]
            .iter()
            .rev()
            .any(|frame| frame.contains_key(name))
    }

    fn error(&mut self, span: Span, kind: Kind, message: impl Into<String>) {
        self.errors
            .at_source(self.declaration.module, span, kind, message);
    }

    /// Bind `name` in the current frame and rewrite it to its key.
    fn formal(&mut self, name: &mut Name<'p>, arity: usize) {
        let key = self.binder_key(*name);
        self.bind_as(*name, key, arity);
        name.text = key;
    }

    fn bind_as(&mut self, name: Name<'p>, key: &'p str, arity: usize) {
        self.insert(
            name,
            Local {
                key,
                arity,
                formals: vec![0; arity],
            },
        );
    }

    /// A binder may share its name with a state variable or an outer binder that
    /// an `INSTANCE` substitution brings into its scope. References resolve by
    /// name, so such a binder gets a key no source name can have.
    fn binder_key(&mut self, name: Name<'p>) -> &'p str {
        if self.state_names.binary_search(&name.text).is_err()
            && !self.reserved.iter().any(|keys| keys.contains(name.text))
        {
            return name.text;
        }
        let Some(key) = RENAMED_BINDERS.get(self.renamed) else {
            self.error(
                name.span,
                Kind::Unsupported("binder names"),
                "too many bound names repeat a name that an INSTANCE substitution uses",
            );
            return name.text;
        };
        self.renamed += 1;
        key
    }

    fn insert(&mut self, name: Name<'p>, local: Local<'p>) {
        let replaced = self.frame().insert(name.text, local);
        if replaced.is_some() {
            self.error(
                name.span,
                Kind::DuplicateName,
                format!("duplicate bound name {:?}", name.text),
            );
        }
    }

    fn frame(&mut self) -> &mut BTreeMap<&'p str, Local<'p>> {
        self.lexical
            .last_mut()
            .expect("resolution entered a lexical frame")
    }

    fn lookup(&mut self, name: Name<'p>) -> Option<Reference<'p>> {
        let start = if self.context.instance.is_some() {
            self.prefix_frames
        } else {
            0
        };
        if let Some(local) = self.lexical[start..]
            .iter()
            .rev()
            .find_map(|frame| frame.get(name.text))
        {
            return Some(Reference::Local(local.clone()));
        }
        let scope = &self.program.scopes[self.context.module];
        if let Some(inst_id) = self.context.instance {
            return self.lookup_in_instance(name, inst_id, scope);
        }
        match scope.names.get(name.text) {
            Some(entry)
                if entry.since <= self.context.order
                    || (self.allow_self && entry.id == self.declaration.id) =>
            {
                self.references
                    .insert(name.span.start.offset, (name.span, entry.id));
                Some(Reference::Global(self.program.declaration(entry.id)))
            }
            Some(_) => {
                self.error(
                    name.span,
                    Kind::ForwardReference,
                    format!("{:?} is used before its declaration", name.text),
                );
                None
            }
            None => {
                self.error(
                    name.span,
                    Kind::UnknownName,
                    format!("unknown name {:?}", name.text),
                );
                None
            }
        }
    }

    fn lookup_in_instance(
        &mut self,
        name: Name<'p>,
        inst_id: usize,
        scope: &crate::program::Scope<'p>,
    ) -> Option<Reference<'p>> {
        let inst = &self.program.instances[inst_id];
        let Some(entry) = scope.names.get(name.text) else {
            self.error(
                name.span,
                Kind::UnknownName,
                format!("unknown name {:?}", name.text),
            );
            return None;
        };
        let decl = self.program.declaration(entry.id);
        if matches!(
            decl.kind,
            DeclarationKind::Constant | DeclarationKind::Variable
        ) {
            let saved_ctx = self.context;
            let saved_prefix = self.prefix_frames;
            let saved_tail = self.lexical.split_off(saved_prefix);
            self.prefix_frames = 0;
            self.context = LookupContext {
                module: inst.owner_module,
                order: inst.owner_order,
                instance: None,
            };
            let result = self.lookup(name);
            self.context = saved_ctx;
            self.prefix_frames = saved_prefix;
            self.lexical.extend(saved_tail);
            return result;
        }
        let target_id = inst.members.get(&entry.id).copied().unwrap_or(entry.id);
        self.references
            .insert(name.span.start.offset, (name.span, target_id));
        Some(Reference::Global(self.program.declaration(target_id)))
    }

    fn arity(&mut self, name: Name<'_>, expected: usize, actual: usize) {
        if expected != actual {
            self.error(
                name.span,
                Kind::Arity,
                format!("{:?} expects {expected} arguments, got {actual}", name.text),
            );
        }
    }

    fn named(
        &mut self,
        name: Name<'p>,
        arguments: &mut [Expr<'p>],
        at: usize,
    ) -> (&'p str, Option<usize>) {
        match self.lookup(name) {
            Some(Reference::Global(decl)) => {
                self.arity(name, decl.arity, arguments.len());
                for (index, arg) in arguments.iter_mut().enumerate() {
                    let arity = crate::configured::formal_arity(decl, index);
                    self.argument(arg, arity, at);
                }
                (&decl.key, Some(decl.id.0))
            }
            Some(Reference::Local(local)) => {
                self.arity(name, local.arity, arguments.len());
                for (index, arg) in arguments.iter_mut().enumerate() {
                    self.argument(arg, local.formals.get(index).copied().unwrap_or(0), at);
                }
                (local.key, None)
            }
            None => {
                for arg in arguments {
                    self.resolve(arg, at);
                }
                (name.text, None)
            }
        }
    }

    fn argument(&mut self, expr: &mut Expr<'p>, arity: usize, at: usize) {
        if arity == 0 {
            self.resolve(expr, at);
            return;
        }
        let name = match &mut expr.kind {
            E::Group(inner) => return self.argument(inner, arity, at),
            E::Lambda { parameters, body } => {
                self.arity(
                    Name {
                        text: "LAMBDA",
                        span: expr.span,
                    },
                    arity,
                    parameters.len(),
                );
                self.lexical.push(BTreeMap::new());
                for parameter in parameters.iter_mut() {
                    self.formal(parameter, 0);
                }
                self.resolve(body, at);
                self.lexical.pop();
                return;
            }
            E::Identifier(name) | E::StateRead { name, .. } | E::GlobalRead { name, .. } => Name {
                text: name,
                span: expr.span,
            },
            E::OperatorArgument(operator) => symbolic_name(*operator, arity),
            _ => {
                self.error(
                    expr.span,
                    Kind::Arity,
                    format!("expected an operator of arity {arity}"),
                );
                self.resolve(expr, at);
                return;
            }
        };
        match self.lookup(name) {
            Some(Reference::Global(decl)) => {
                self.arity(name, arity, decl.arity);
                if (0..decl.arity).any(|index| crate::configured::formal_arity(decl, index) != 0) {
                    self.error(
                        name.span,
                        Kind::Arity,
                        "operator argument itself requires an operator argument",
                    );
                } else {
                    expr.kind = E::Identifier(&decl.key);
                }
            }
            Some(Reference::Local(local)) => {
                self.arity(name, arity, local.arity);
                if local.formals.iter().any(|&arity| arity != 0) {
                    self.error(
                        name.span,
                        Kind::Arity,
                        "operator argument itself requires an operator argument",
                    );
                }
                expr.kind = E::Identifier(local.key);
            }
            None => {}
        }
    }

    fn symbol(
        &mut self,
        operator: Operator<'p>,
        arity: usize,
        local: impl FnOnce(&mut Self, &'p str) -> E<'p>,
    ) -> Option<E<'p>> {
        let name = symbolic_name(operator, arity);
        if let Some(binding) = self
            .lexical
            .iter()
            .rev()
            .find_map(|scope| scope.get(name.text))
            .cloned()
        {
            self.arity(name, binding.arity, arity);
            return Some(local(self, binding.key));
        }
        let scope = &self.program.scopes[self.declaration.module];
        if scope.names.contains_key(name.text) || standard::imported(operator.kind, arity).is_some()
        {
            if let Some(Reference::Global(decl)) = self.lookup(name) {
                self.arity(name, decl.arity, arity);
                return Some(local(self, &decl.key));
            }
        } else if matches!(
            operator.kind,
            OperatorKind::Other
                | OperatorKind::Dollar
                | OperatorKind::Divide
                | OperatorKind::PostfixPlus
                | OperatorKind::PostfixHash
                | OperatorKind::PostfixStar
        ) {
            self.error(
                operator.span,
                Kind::UnknownName,
                format!("unknown operator {:?}", name.text),
            );
        }
        None
    }

    fn resolve_identifier(&mut self, name: &'p str, span: Span, at: usize) -> E<'p> {
        let token = Name { text: name, span };
        if !self.in_inner_lexical(name)
            && let Some(kind) = self.resolve_instance_identifier(name, span, at)
        {
            return kind;
        }
        match self.lookup(token) {
            Some(Reference::Global(decl)) => {
                self.arity(token, decl.arity, 0);
                let name = decl.key.as_str();
                if decl.kind == DeclarationKind::Variable
                    && let Ok(slot) = self.state_names.binary_search(&name)
                {
                    E::StateRead { name, slot }
                } else {
                    E::GlobalRead {
                        name,
                        slot: decl.id.0,
                    }
                }
            }
            Some(Reference::Local(local)) => {
                self.arity(token, local.arity, 0);
                E::Identifier(local.key)
            }
            None => E::Identifier(token.text),
        }
    }

    fn resolve_instance_identifier(
        &mut self,
        name: &'p str,
        span: Span,
        at: usize,
    ) -> Option<E<'p>> {
        if let Some(subst) = self
            .active_local_substs
            .last()
            .and_then(|map| map.get(name))
            .cloned()
        {
            return Some(subst.kind);
        }
        let inst_id = self.context.instance?;
        let inst = &self.program.instances[inst_id];
        if let Some(sub) = inst.substitutions.iter().find(|s| s.target.text == name) {
            let mut cloned = sub.value.clone();
            let saved_ctx = self.context;
            let saved_prefix = self.prefix_frames;
            let saved_tail = self.lexical.split_off(saved_prefix);
            self.prefix_frames = 0;
            self.context = LookupContext {
                module: inst.owner_module,
                order: inst.owner_order,
                instance: None,
            };
            self.resolve(&mut cloned, at);
            self.context = saved_ctx;
            self.prefix_frames = saved_prefix;
            self.lexical.extend(saved_tail);
            return Some(cloned.kind);
        }
        if !inst.parameters.is_empty()
            && let Some(entry) = self.program.scopes[self.context.module].names.get(name)
            && let Some(&synth_id) = inst.members.get(&entry.id)
        {
            let synth = self.program.declaration(synth_id);
            let args = inst
                .parameters
                .iter()
                .enumerate()
                .map(|(index, p)| Expr {
                    kind: E::Identifier(inst_param_key(index).unwrap_or(p.name.text)),
                    span,
                })
                .collect();
            self.references.insert(span.start.offset, (span, synth_id));
            return Some(E::GlobalCall {
                name: Name {
                    text: &synth.key,
                    span,
                },
                slot: synth.id.0,
                arguments: args,
            });
        }
        None
    }

    fn resolve(&mut self, expr: &mut Expr<'p>, at: usize) {
        match &mut expr.kind {
            E::Identifier(name) | E::StateRead { name, .. } | E::GlobalRead { name, .. } => {
                expr.kind = self.resolve_identifier(name, expr.span, at);
            }
            E::Call { .. } | E::GlobalCall { .. } => self.resolve_call(expr, at),
            E::Qualified { .. } => self.resolve_qualified(expr, at),
            E::Decimal(_) => self.error(
                expr.span,
                Kind::Unsupported("decimal literal"),
                "decimal literals have no native value representation",
            ),
            E::At if at == 0 => self.error(
                expr.span,
                Kind::UnknownName,
                "@ requires an EXCEPT replacement",
            ),
            E::Integer(token) => {
                if let Ok(value) = diodor_values::parse_integer_literal(token) {
                    expr.kind = E::Int(value);
                }
            }
            E::Boolean(_) | E::Int(_) | E::ConstSlot { .. } | E::At => {}
            E::OperatorArgument(_) | E::Lambda { .. } => {
                self.error(expr.span, Kind::Arity, "operator used as a value");
            }
            E::Group(body) | E::Field { target: body, .. } => self.resolve(body, at),
            E::String(_) | E::Tuple(_) | E::Set(_) => self.resolve_literal_collection(expr, at),
            E::Junction { items, .. } => {
                for item in items {
                    self.resolve(&mut item.operand, at);
                }
            }
            E::Index { target, arguments } => {
                self.resolve(target, at);
                self.list(arguments, at);
            }
            E::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.resolve(condition, at);
                self.resolve(then_branch, at);
                self.resolve(else_branch, at);
            }
            E::Case { arms, other } => {
                for arm in arms {
                    self.resolve(&mut arm.condition, at);
                    self.resolve(&mut arm.value, at);
                }
                if let Some(other) = other {
                    self.resolve(other, at);
                }
            }
            E::FunctionSet { domain, range } => {
                self.resolve(domain, at);
                self.resolve(range, at);
            }
            E::Except { target, updates } => {
                self.resolve(target, at);
                for update in updates {
                    for selector in &mut update.selectors {
                        if let ExceptSelector::Index { arguments, .. } = selector {
                            self.list(arguments, at);
                        }
                    }
                    self.resolve(&mut update.value, at + 1);
                }
            }
            E::Action {
                actions, subscript, ..
            } => {
                self.list(actions, at);
                self.resolve(subscript, at);
            }
            E::Fairness {
                subscript, action, ..
            } => {
                self.resolve(subscript, at);
                self.resolve(action, at);
            }
            _ => self.resolve_nested(expr, at),
        }
    }

    fn resolve_nested(&mut self, expr: &mut Expr<'p>, at: usize) {
        match &mut expr.kind {
            E::CartesianProduct { factors, operators } => {
                for operator in operators {
                    self.symbol(*operator, 2, |resolver, _| {
                        resolver.error(
                            operator.span,
                            Kind::Unsupported("custom Cartesian product"),
                            "flattened Cartesian product cannot invoke a lexical operator",
                        );
                        E::Boolean(false)
                    });
                }
                self.list(factors, at);
            }
            E::Record(fields) | E::RecordSet(fields) => {
                let mut names = BTreeSet::new();
                for field in fields {
                    if !names.insert(field.name.text) {
                        self.error(
                            field.name.span,
                            Kind::DuplicateName,
                            format!("duplicate record field {:?}", field.name.text),
                        );
                    }
                    self.resolve(&mut field.value, at);
                }
            }
            E::Prefix { operator, operand } | E::Postfix { operator, operand } => {
                let replacement = self.symbol(*operator, 1, |resolver, key| {
                    resolver.resolve(operand, at);
                    call(key, operator.span, vec![take_expr(operand)])
                });
                if let Some(replacement) = replacement {
                    expr.kind = replacement;
                } else {
                    self.resolve(operand, at);
                }
            }
            E::Binary {
                left,
                operator,
                right,
            } => {
                let replacement = self.symbol(*operator, 2, |resolver, key| {
                    resolver.resolve(left, at);
                    resolver.resolve(right, at);
                    call(key, operator.span, vec![take_expr(left), take_expr(right)])
                });
                if let Some(replacement) = replacement {
                    expr.kind = replacement;
                } else {
                    self.resolve(left, at);
                    self.resolve(right, at);
                }
            }
            E::SetFilter { bound, predicate } => {
                self.bounded(std::slice::from_mut(bound.as_mut()), predicate, at);
            }
            E::SetMap { element, bounds }
            | E::Function {
                bounds,
                body: element,
            } => {
                self.bounded(bounds, element, at);
            }
            E::Choose {
                binder,
                domain,
                predicate,
            } => {
                if let Some(domain) = domain {
                    self.resolve(domain, at);
                }
                self.lexical.push(BTreeMap::new());
                self.binder(binder);
                self.resolve(predicate, at);
                self.lexical.pop();
            }
            E::Quantifier { bindings, body, .. } => match bindings {
                QuantifierBindings::Bounded(bounds) => self.bounded(bounds, body, at),
                QuantifierBindings::Unbounded(names) => {
                    self.lexical.push(BTreeMap::new());
                    for name in names.iter_mut() {
                        self.formal(name, 0);
                    }
                    self.resolve(body, at);
                    self.lexical.pop();
                }
            },
            E::Let { definitions, body } => self.let_expression(definitions, body, at),
            _ => self.error(
                expr.span,
                Kind::Unsupported("expression syntax"),
                "unsupported expression syntax",
            ),
        }
    }

    fn list(&mut self, items: &mut [Expr<'p>], at: usize) {
        for item in items {
            self.resolve(item, at);
        }
    }

    fn binder(&mut self, binder: &mut Binder<'p>) {
        let (Binder::Names(names) | Binder::Tuple { names, .. }) = binder;
        for name in names {
            self.formal(name, 0);
        }
    }

    fn bounded(&mut self, bounds: &mut [Bound<'p>], body: &mut Expr<'p>, at: usize) {
        for bound in bounds.iter_mut() {
            self.resolve(&mut bound.domain, at);
        }
        self.lexical.push(BTreeMap::new());
        for bound in bounds {
            self.binder(&mut bound.binder);
        }
        self.resolve(body, at);
        self.lexical.pop();
    }

    fn resolve_literal_collection(&mut self, expr: &mut Expr<'p>, at: usize) {
        match &mut expr.kind {
            E::String(text) => {
                let slot = self.const_pool.intern_string(text);
                expr.kind = E::ConstSlot { slot, cost: 1 };
            }
            E::Tuple(items) => {
                self.list(items, at);
                if let Some((values, cost)) = self.extract_const_list(items)
                    && let Ok(tuple) = Value::tuple(values)
                {
                    let slot = self.const_pool.push(tuple);
                    expr.kind = E::ConstSlot { slot, cost };
                }
            }
            E::Set(items) => {
                self.list(items, at);
                if items.len() >= 2
                    && let Some((values, cost)) = self.extract_const_list(items)
                    && let Some(first) = values.first()
                    && values.iter().all(|v| v.kind() == first.kind())
                {
                    let slot = self.const_pool.push(Value::set(values));
                    expr.kind = E::ConstSlot { slot, cost };
                }
            }
            _ => {}
        }
    }

    fn extract_const_value(&self, expr: &Expr<'p>) -> Option<(Value, u16)> {
        match &expr.kind {
            E::Boolean(value) => Some((Value::bool(*value), 1)),
            E::Int(value) => Some((Value::int(*value), 1)),
            E::ConstSlot { slot, cost } => Some((self.const_pool.get(*slot)?.clone(), *cost)),
            _ => None,
        }
    }

    fn extract_const_list(&self, items: &[Expr<'p>]) -> Option<(Vec<Value>, u16)> {
        let mut total_cost: u16 = 1;
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            let (value, cost) = self.extract_const_value(item)?;
            total_cost = total_cost.checked_add(cost)?;
            values.push(value);
        }
        Some((values, total_cost))
    }

    fn let_expression(
        &mut self,
        definitions: &mut Vec<LocalDefinition<'p>>,
        body: &mut Expr<'p>,
        at: usize,
    ) {
        self.lexical.push(BTreeMap::new());
        self.local_instances.push(BTreeMap::new());
        let mut forwards = BTreeMap::new();
        let mut kept = Vec::with_capacity(definitions.len());
        for mut definition in std::mem::take(definitions) {
            match &mut definition.kind {
                L::Recursive(parameters) => {
                    for parameter in parameters {
                        let mut name = formal_name(parameter);
                        forwards.insert(name.text, name.span);
                        self.formal(&mut name, parameter.arity);
                        parameter.name = OperatorName::Named(name);
                    }
                    kept.push(definition);
                }
                L::Operator {
                    name,
                    parameters,
                    body,
                    ..
                } => {
                    self.let_operator(name, parameters, body, &mut forwards, at);
                    kept.push(definition);
                }
                L::Function {
                    name, bounds, body, ..
                } => {
                    for bound in bounds.iter_mut() {
                        self.resolve(&mut bound.domain, at);
                    }
                    // A recursive function can refer to its own value in its body.
                    let key = self.binder_key(*name);
                    self.lexical.push(BTreeMap::new());
                    self.bind_as(*name, key, 0);
                    for bound in bounds {
                        self.binder(&mut bound.binder);
                    }
                    self.resolve(body, at);
                    self.lexical.pop();
                    self.bind_as(*name, key, 0);
                    name.text = key;
                    kept.push(definition);
                }
                L::Instance {
                    name,
                    module,
                    substitutions,
                    ..
                } => self.let_instance(*name, *module, substitutions, at),
            }
        }
        *definitions = kept;
        for (name, span) in forwards {
            self.error(
                span,
                Kind::MissingRecursiveDefinition,
                format!("no LET definition for RECURSIVE operator {name:?}"),
            );
        }
        self.resolve(body, at);
        self.local_instances.pop();
        self.lexical.pop();
    }

    fn let_operator(
        &mut self,
        name: &mut OperatorName<'p>,
        parameters: &mut [FormalParameter<'p>],
        body: &mut Expr<'p>,
        forwards: &mut BTreeMap<&'p str, Span>,
        at: usize,
    ) {
        let spelling = operator_name(*name, parameters.len());
        self.lexical.push(BTreeMap::new());
        for parameter in parameters.iter_mut() {
            let mut formal = formal_name(parameter);
            self.formal(&mut formal, parameter.arity);
            parameter.name = OperatorName::Named(formal);
        }
        self.resolve(body, at);
        self.lexical.pop();
        let arity = parameters.len();
        let declared = forwards
            .contains_key(spelling.text)
            .then(|| self.frame().get(spelling.text).map(|local| local.key))
            .flatten();
        let key = match declared {
            Some(key) => key,
            None => self.binder_key(spelling),
        };
        let operator = Local {
            key,
            arity,
            formals: parameters.iter().map(|parameter| parameter.arity).collect(),
        };
        if forwards.remove(spelling.text).is_some() {
            let expected = self
                .frame()
                .insert(spelling.text, operator)
                .expect("recursive signature was registered in the LET frame")
                .arity;
            self.arity(spelling, expected, arity);
        } else {
            self.insert(spelling, operator);
        }
        *name = OperatorName::Named(Name {
            text: key,
            span: spelling.span,
        });
    }

    fn let_instance(
        &mut self,
        name: Option<Name<'p>>,
        module: Name<'p>,
        substitutions: &mut [(Name<'p>, Expr<'p>)],
        at: usize,
    ) {
        let mut subst_map = BTreeMap::new();
        for (target, val) in substitutions.iter_mut() {
            self.resolve(val, at);
            subst_map.insert(target.text, val.clone());
        }
        if let Some(inst_name) = name
            && let Some(frame) = self.local_instances.last_mut()
        {
            frame.insert(
                inst_name.text,
                LocalInstance {
                    module: module.text,
                    substitutions: subst_map,
                },
            );
        }
    }

    fn resolve_call(&mut self, expr: &mut Expr<'p>, at: usize) {
        if self.resolve_instance_call(expr, at) {
            return;
        }
        let (E::Call { name, arguments }
        | E::GlobalCall {
            name, arguments, ..
        }) = &mut expr.kind
        else {
            return;
        };
        let (resolved, slot) = self.named(*name, arguments, at);
        name.text = resolved;
        if let Some(slot) = slot {
            let resolved_name = *name;
            let args = std::mem::take(arguments);
            expr.kind = E::GlobalCall {
                name: resolved_name,
                slot,
                arguments: args,
            };
        }
    }

    fn resolve_instance_call(&mut self, expr: &mut Expr<'p>, at: usize) -> bool {
        let Some(inst_id) = self.context.instance else {
            return false;
        };
        let (E::Call { name, .. } | E::GlobalCall { name, .. }) = &expr.kind else {
            return false;
        };
        let call_name = name.text;
        if self.in_inner_lexical(call_name) {
            return false;
        }
        let inst = &self.program.instances[inst_id];
        if let Some(sub) = inst
            .substitutions
            .iter()
            .find(|s| s.target.text == call_name)
            && let E::Identifier(target_op) = sub.value.kind
        {
            self.resolve_instance_subst_call(expr, inst_id, target_op, at);
            return true;
        }
        if !inst.parameters.is_empty()
            && let Some(entry) = self.program.scopes[self.context.module]
                .names
                .get(call_name)
            && let Some(&synth_id) = inst.members.get(&entry.id)
        {
            self.resolve_instance_member_call(expr, inst_id, synth_id, at);
            return true;
        }
        false
    }

    fn resolve_instance_subst_call(
        &mut self,
        expr: &mut Expr<'p>,
        inst_id: usize,
        target_op: &'p str,
        at: usize,
    ) {
        let (E::Call { name, arguments }
        | E::GlobalCall {
            name, arguments, ..
        }) = &mut expr.kind
        else {
            return;
        };
        for arg in arguments.iter_mut() {
            self.resolve(arg, at);
        }
        let inst = &self.program.instances[inst_id];
        let saved_ctx = self.context;
        let saved_prefix = self.prefix_frames;
        let saved_tail = self.lexical.split_off(saved_prefix);
        self.prefix_frames = 0;
        self.context = LookupContext {
            module: inst.owner_module,
            order: inst.owner_order,
            instance: None,
        };
        let target_name = Name {
            text: target_op,
            span: name.span,
        };
        let (resolved, slot) = match self.lookup(target_name) {
            Some(Reference::Global(decl)) => {
                self.arity(target_name, decl.arity, arguments.len());
                (decl.key.as_str(), Some(decl.id.0))
            }
            Some(Reference::Local(local)) => {
                self.arity(target_name, local.arity, arguments.len());
                (local.key, None)
            }
            None => (target_op, None),
        };
        self.context = saved_ctx;
        self.prefix_frames = saved_prefix;
        self.lexical.extend(saved_tail);
        name.text = resolved;
        if let Some(slot) = slot {
            let resolved_name = *name;
            let args = std::mem::take(arguments);
            expr.kind = E::GlobalCall {
                name: resolved_name,
                slot,
                arguments: args,
            };
        }
    }

    fn resolve_instance_member_call(
        &mut self,
        expr: &mut Expr<'p>,
        inst_id: usize,
        synth_id: DeclarationId,
        at: usize,
    ) {
        let (E::Call { name, arguments }
        | E::GlobalCall {
            name, arguments, ..
        }) = &mut expr.kind
        else {
            return;
        };
        let inst = &self.program.instances[inst_id];
        let synth = self.program.declaration(synth_id);
        let prefix_len = inst.parameters.len();
        self.references
            .insert(name.span.start.offset, (name.span, synth_id));
        self.arity(*name, synth.arity, prefix_len + arguments.len());
        for (index, arg) in arguments.iter_mut().enumerate() {
            let arity = crate::configured::formal_arity(synth, prefix_len + index);
            self.argument(arg, arity, at);
        }
        let mut prefixed: Vec<_> = inst
            .parameters
            .iter()
            .enumerate()
            .map(|(index, p)| Expr {
                kind: E::Identifier(inst_param_key(index).unwrap_or(p.name.text)),
                span: name.span,
            })
            .collect();
        prefixed.append(arguments);
        expr.kind = E::GlobalCall {
            name: Name {
                text: &synth.key,
                span: name.span,
            },
            slot: synth.id.0,
            arguments: prefixed,
        };
    }

    fn resolve_qualified(&mut self, expr: &mut Expr<'p>, at: usize) {
        let span = expr.span;
        let E::Qualified {
            qualifier,
            name,
            arguments,
        } = &mut expr.kind
        else {
            return;
        };
        let member = *name;
        let args = std::mem::take(arguments);
        let (qual_name, inst_args) = match &mut qualifier.kind {
            E::Identifier(m) => (*m, Vec::new()),
            E::Call {
                name: m,
                arguments: q_args,
            } => (m.text, std::mem::take(q_args)),
            _ => {
                self.error(
                    span,
                    Kind::Unsupported("qualified expression"),
                    "unsupported module qualifier",
                );
                return;
            }
        };
        if let Some(local_inst) = self
            .local_instances
            .iter()
            .rev()
            .find_map(|frame| frame.get(qual_name))
            .cloned()
        {
            self.resolve_local_instance_ref(expr, &local_inst, member, args, at);
            return;
        }
        if let Some(&named_inst) = self.program.scopes[self.context.module]
            .instances
            .get(qual_name)
        {
            self.resolve_named_instance_ref(
                expr,
                qual_name,
                named_inst,
                member,
                (inst_args, args),
                at,
            );
            return;
        }
        let direct_id = self
            .program
            .scopes
            .get(qual_name)
            .and_then(|s| s.names.get(member.text))
            .or_else(|| {
                self.program
                    .standard
                    .get(qual_name)
                    .and_then(|s| s.get(member.text))
            })
            .map(|entry| entry.id);
        let Some(target_id) = direct_id else {
            self.error(
                span,
                Kind::UnknownName,
                format!("unknown module or instance {qual_name:?}"),
            );
            return;
        };
        self.rewrite_global_target(expr, member, target_id, args, at);
    }

    fn resolve_named_instance_ref(
        &mut self,
        expr: &mut Expr<'p>,
        qual_name: &'p str,
        named_inst: crate::program::NamedInstance,
        member: Name<'p>,
        (mut inst_args, mut args): (Vec<Expr<'p>>, Vec<Expr<'p>>),
        at: usize,
    ) {
        if named_inst.since > self.context.order {
            self.error(
                expr.span,
                Kind::ForwardReference,
                format!("{qual_name:?} is used before its declaration"),
            );
            return;
        }
        let inst = &self.program.instances[named_inst.instance_id];
        let target_id = self
            .program
            .scopes
            .get(inst.target_module)
            .and_then(|s| {
                s.exports
                    .get(member.text)
                    .or_else(|| s.names.get(member.text))
            })
            .map(|entry| inst.members.get(&entry.id).copied().unwrap_or(entry.id))
            .or_else(|| {
                self.program
                    .standard
                    .get(inst.target_module)
                    .and_then(|s| s.get(member.text))
                    .map(|entry| entry.id)
            });
        let Some(target_id) = target_id else {
            self.error(
                member.span,
                Kind::UnknownName,
                format!("unknown member {:?} in instance {qual_name:?}", member.text),
            );
            return;
        };
        inst_args.append(&mut args);
        self.rewrite_global_target(expr, member, target_id, inst_args, at);
    }

    fn rewrite_global_target(
        &mut self,
        expr: &mut Expr<'p>,
        member: Name<'p>,
        target_id: DeclarationId,
        mut args: Vec<Expr<'p>>,
        at: usize,
    ) {
        let decl = self.program.declaration(target_id);
        self.references
            .insert(member.span.start.offset, (member.span, target_id));
        self.arity(member, decl.arity, args.len());
        for (index, arg) in args.iter_mut().enumerate() {
            let arity = crate::configured::formal_arity(decl, index);
            self.argument(arg, arity, at);
        }
        let key = decl.key.as_str();
        if args.is_empty() {
            expr.kind = if decl.kind == DeclarationKind::Variable
                && let Ok(slot) = self.state_names.binary_search(&key)
            {
                E::StateRead { name: key, slot }
            } else {
                E::GlobalRead {
                    name: key,
                    slot: target_id.0,
                }
            };
        } else {
            expr.kind = E::GlobalCall {
                name: Name {
                    text: key,
                    span: member.span,
                },
                slot: target_id.0,
                arguments: args,
            };
        }
    }

    fn resolve_local_instance_ref(
        &mut self,
        expr: &mut Expr<'p>,
        local_inst: &LocalInstance<'p>,
        member: Name<'p>,
        mut args: Vec<Expr<'p>>,
        at: usize,
    ) {
        for arg in &mut args {
            self.resolve(arg, at);
        }
        let Some(target_scope) = self.program.scopes.get(local_inst.module) else {
            self.error(
                member.span,
                Kind::MissingModule,
                format!("unknown module {:?}", local_inst.module),
            );
            return;
        };
        let Some(entry) = target_scope
            .exports
            .get(member.text)
            .or_else(|| target_scope.names.get(member.text))
        else {
            self.error(
                member.span,
                Kind::UnknownName,
                format!(
                    "unknown member {:?} in {:?}",
                    member.text, local_inst.module
                ),
            );
            return;
        };
        let decl = self.program.declaration(entry.id);
        self.arity(member, decl.arity, args.len());
        let Some(body_ast) = decl.body else {
            self.error(
                member.span,
                Kind::Unsupported("local instance member"),
                "member has no body",
            );
            return;
        };
        self.inline_local_instance_body(expr, decl, (body_ast, local_inst), (member, args), at);
    }

    fn inline_local_instance_body(
        &mut self,
        expr: &mut Expr<'p>,
        decl: &'p Declaration<'ast, 'src>,
        (body_ast, local_inst): (&'p Expr<'p>, &LocalInstance<'p>),
        (member, args): (Name<'p>, Vec<Expr<'p>>),
        at: usize,
    ) {
        let mut cloned = body_ast.clone();
        let saved_ctx = self.context;
        let saved_lexical = std::mem::take(&mut self.lexical);
        self.reserved.push(
            saved_lexical
                .iter()
                .flat_map(|frame| frame.values().map(|local| local.key))
                .collect(),
        );
        let saved_prefix = std::mem::replace(&mut self.prefix_frames, 0);
        self.context = LookupContext {
            module: decl.module,
            order: decl.order,
            instance: None,
        };
        self.active_local_substs
            .push(local_inst.substitutions.clone());
        if decl.parameters.is_empty() {
            self.resolve(&mut cloned, at);
            self.active_local_substs.pop();
            self.reserved.pop();
            self.context = saved_ctx;
            self.lexical = saved_lexical;
            self.prefix_frames = saved_prefix;
            expr.kind = cloned.kind;
            return;
        }
        let op_name = Name {
            text: "__inst_op",
            span: member.span,
        };
        self.lexical.push(BTreeMap::new());
        let formals: Vec<_> = decl
            .parameters
            .iter()
            .map(|p| {
                let mut name = p.name;
                self.formal(&mut name, p.arity);
                FormalParameter {
                    name: OperatorName::Named(name),
                    arity: p.arity,
                    span: p.span,
                }
            })
            .collect();
        self.resolve(&mut cloned, at);
        self.lexical.pop();
        self.active_local_substs.pop();
        self.reserved.pop();
        self.context = saved_ctx;
        self.lexical = saved_lexical;
        self.prefix_frames = saved_prefix;
        expr.kind = E::Let {
            definitions: vec![LocalDefinition {
                kind: L::Operator {
                    name: OperatorName::Named(op_name),
                    parameters: formals,
                    local: false,
                    body: cloned,
                },
                span: member.span,
            }],
            body: Box::new(Expr {
                kind: E::Call {
                    name: op_name,
                    arguments: args,
                },
                span: expr.span,
            }),
        };
    }
}

const RENAMED_BINDERS: [&str; 32] = [
    "!b0", "!b1", "!b2", "!b3", "!b4", "!b5", "!b6", "!b7", "!b8", "!b9", "!b10", "!b11", "!b12",
    "!b13", "!b14", "!b15", "!b16", "!b17", "!b18", "!b19", "!b20", "!b21", "!b22", "!b23", "!b24",
    "!b25", "!b26", "!b27", "!b28", "!b29", "!b30", "!b31",
];

pub(crate) const fn inst_param_key(index: usize) -> Option<&'static str> {
    const KEYS: [&str; 16] = [
        "__inst_p0",
        "__inst_p1",
        "__inst_p2",
        "__inst_p3",
        "__inst_p4",
        "__inst_p5",
        "__inst_p6",
        "__inst_p7",
        "__inst_p8",
        "__inst_p9",
        "__inst_p10",
        "__inst_p11",
        "__inst_p12",
        "__inst_p13",
        "__inst_p14",
        "__inst_p15",
    ];
    if index < KEYS.len() {
        Some(KEYS[index])
    } else {
        None
    }
}

pub(crate) fn binder_names<'names, 'src>(binder: &'names Binder<'src>) -> &'names [Name<'src>] {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => names,
    }
}

pub(crate) fn formal_name<'src>(parameter: &FormalParameter<'src>) -> Name<'src> {
    operator_name(parameter.name, parameter.arity)
}

pub(crate) fn operator_name(name: OperatorName<'_>, arity: usize) -> Name<'_> {
    match name {
        OperatorName::Named(name) => name,
        OperatorName::Symbolic(operator) => symbolic_name(operator, arity),
    }
}

fn symbolic_name(operator: Operator<'_>, arity: usize) -> Name<'_> {
    let text = match standard::imported(operator.kind, arity) {
        Some(text) => text,
        None => match operator.text {
            r"\oplus" => "(+)",
            r"\ominus" => "(-)",
            r"\odot" => "(.)",
            r"\oslash" => "(/)",
            r"\otimes" => r"(\X)",
            other => other,
        },
    };
    Name {
        text,
        span: operator.span,
    }
}

const fn call<'src>(key: &'src str, span: Span, arguments: Vec<Expr<'src>>) -> E<'src> {
    E::Call {
        name: Name { text: key, span },
        arguments,
    }
}

const fn take_expr<'src>(expr: &mut Expr<'src>) -> Expr<'src> {
    let span = expr.span;
    std::mem::replace(
        expr,
        Expr {
            kind: E::Boolean(false),
            span,
        },
    )
}
