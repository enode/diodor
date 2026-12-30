use std::collections::{BTreeMap, BTreeSet};

use diodor_eval::{Environment, Parameter, ValueFrame};
use diodor_syntax::{
    Bound, Expr, ExprKind, Name, Span,
    module::{self, FactKind, Module, STANDARD_MODULES, Signature, Visibility},
};

use crate::{BindError, DiagnosticKind as Kind, Location, resolve, standard};

/// Identity within one checked program, shared by imports of the same declaration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct DeclarationId(pub(crate) usize);

/// Role of a declaration in a checked program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeclarationKind {
    /// Configurable constant or constant operator.
    Constant,
    /// State variable.
    Variable,
    /// User-defined operator.
    Operator,
    /// Source assumption, checked before state generation.
    Assumption,
    /// Source theorem.
    Theorem,
    /// Predefined declaration or export from a standard module.
    Standard,
}

/// Source information for one checked declaration.
#[derive(Debug)]
pub struct Declaration<'ast, 'src> {
    info: DeclarationInfo<'ast, 'src>,
    pub(crate) key: String,
    pub(crate) order: usize,
    pub(crate) function_bounds: Option<&'ast [Bound<'src>]>,
    pub(crate) instance: Option<usize>,
    /// Parameters of the instance, which come before the operator's own.
    pub(crate) instance_parameters: &'ast [Signature<'src>],
    pub(crate) origin: Option<DeclarationId>,
}

/// Publicly exposed source information for one checked [`Declaration`].
#[derive(Debug)]
pub struct DeclarationInfo<'ast, 'src> {
    /// Identity within the checked program.
    pub id: DeclarationId,
    /// Defining module, or an empty name for predefined declarations.
    pub module: &'src str,
    /// Source name, if the declaration is named.
    pub name: Option<&'src str>,
    /// Source range, if the declaration comes from parsed source.
    pub span: Option<Span>,
    /// Role of the declaration.
    pub kind: DeclarationKind,
    /// Whether the declaration is local or exported.
    pub visibility: Visibility,
    /// Number of arguments accepted by the declaration.
    pub arity: usize,
    /// Formal signatures from the source definition.
    pub parameters: &'ast [Signature<'src>],
    /// Original expression body, if present.
    pub body: Option<&'ast Expr<'src>>,
}

impl<'src> Declaration<'_, 'src> {
    pub(crate) fn formal(&self, index: usize) -> Option<&Signature<'src>> {
        self.instance_parameters
            .iter()
            .chain(self.parameters)
            .nth(index)
    }

    /// A copy of `body`, with the bounds restored for a function definition.
    pub(crate) fn source_expr(&self, body: &Expr<'src>) -> Expr<'src> {
        match self.function_bounds {
            Some(bounds) => Expr {
                span: self.span.unwrap_or(body.span),
                kind: ExprKind::Function {
                    bounds: bounds.to_vec(),
                    body: Box::new(body.clone()),
                },
            },
            None => body.clone(),
        }
    }
}

impl<'ast, 'src> std::ops::Deref for Declaration<'ast, 'src> {
    type Target = DeclarationInfo<'ast, 'src>;

    fn deref(&self) -> &Self::Target {
        &self.info
    }
}

impl std::ops::DerefMut for Declaration<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.info
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Visible {
    pub(crate) id: DeclarationId,
    /// Zero for imports and predefinitions, declaration index + 1 otherwise.
    pub(crate) since: usize,
}

type Names<'src> = BTreeMap<&'src str, Visible>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct NamedInstance {
    pub(crate) instance_id: usize,
    pub(crate) since: usize,
}

#[derive(Debug)]
pub(crate) struct InstanceEntry<'ast, 'src> {
    pub(crate) owner_module: &'src str,
    pub(crate) owner_order: usize,
    pub(crate) target_module: &'src str,
    pub(crate) parameters: &'ast [Signature<'src>],
    pub(crate) substitutions: &'ast [module::Substitution<'src, Expr<'src>>],
    pub(crate) members: BTreeMap<DeclarationId, DeclarationId>,
}

#[derive(Debug, Default)]
pub(crate) struct Scope<'src> {
    pub(crate) names: Names<'src>,
    pub(crate) exports: Names<'src>,
    pub(crate) instances: BTreeMap<&'src str, NamedInstance>,
    exported_instances: BTreeMap<&'src str, NamedInstance>,
}

/// Configuration-independent declaration identities and visibility.
#[derive(Debug)]
pub struct Program<'ast, 'src> {
    declarations: Vec<Declaration<'ast, 'src>>,
    pub(crate) scopes: BTreeMap<&'src str, Scope<'src>>,
    root: &'src str,
    root_extends: BTreeSet<&'src str>,
    pub(crate) standard: BTreeMap<&'src str, Names<'src>>,
    pub(crate) instances: Vec<InstanceEntry<'ast, 'src>>,
}

#[derive(Clone, Copy)]
struct InstanceDecl<'ast, 'src> {
    name: Option<Name<'src>>,
    parameters: &'ast [Signature<'src>],
    target: Name<'src>,
    visibility: Visibility,
    substitutions: &'ast [module::Substitution<'src, Expr<'src>>],
}

struct Builder<'ast, 'src> {
    modules: BTreeMap<&'src str, &'ast Module<'src>>,
    program: Program<'ast, 'src>,
    active: BTreeSet<&'src str>,
    errors: BindError,
}

impl<'ast, 'src> Program<'ast, 'src> {
    /// Check the root and its transitive EXTENDS. Input modules can be in any
    /// order. Predefined standard modules must be unambiguous.
    ///
    /// # Errors
    ///
    /// Returns collected diagnostics for missing or cyclic imports, conflicting
    /// names, invalid recursive sections, and unsupported declarations.
    pub fn check(root: &str, modules: &'ast [Module<'src>]) -> Result<Self, BindError> {
        let mut errors = BindError::default();
        let mut by_name = BTreeMap::new();
        for module in modules {
            let name = module.name;
            if by_name.insert(name.text, module).is_some() {
                errors.at_source(
                    name.text,
                    name.span,
                    Kind::DuplicateName,
                    "duplicate module",
                );
            }
        }
        let Some(&module) = by_name.get(root) else {
            errors.push(
                Kind::MissingModule,
                Location::ModuleClosure,
                format!("missing root module {root:?}"),
            );
            return Err(errors);
        };
        let mut root_extends = BTreeSet::new();
        let mut queue = vec![module.name.text];
        while let Some(current) = queue.pop() {
            if !root_extends.insert(current) {
                continue;
            }
            if let Some(&m) = by_name.get(current) {
                for ext in &m.extends {
                    queue.push(ext.text);
                }
            }
        }
        let mut builder = Builder {
            modules: by_name,
            program: Self {
                declarations: Vec::new(),
                scopes: BTreeMap::new(),
                root: module.name.text,
                root_extends,
                standard: BTreeMap::new(),
                instances: Vec::new(),
            },
            active: BTreeSet::new(),
            errors,
        };
        builder.visit(module);
        for extra in modules {
            builder.visit(extra);
        }
        builder.errors.finish(builder.program)
    }

    pub(crate) fn in_root_extends(&self, module: &str) -> bool {
        self.root_extends.contains(module)
    }

    /// Name of the checked root module.
    #[must_use]
    pub const fn root(&self) -> &'src str {
        self.root
    }

    /// Declarations in ID order, with dependencies visited before their importers.
    #[must_use]
    pub fn declarations(&self) -> &[Declaration<'ast, 'src>] {
        &self.declarations
    }

    /// Access a declaration by its identity in this program.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn declaration(&self, id: DeclarationId) -> &Declaration<'ast, 'src> {
        &self.declarations[id.0]
    }

    /// Lookup within a module's completed scope (including its own LOCALs).
    #[must_use]
    pub fn lookup(&self, module: &str, name: &str) -> Option<DeclarationId> {
        let names = if let Some(scope) = self.scopes.get(module) {
            &scope.names
        } else {
            self.standard.get(module)?
        };
        names.get(name).map(|entry| entry.id)
    }

    pub(crate) fn has_module(&self, module: &str) -> bool {
        self.scopes.contains_key(module) || self.standard.contains_key(module)
    }

    /// Check expression references and adapt them to the evaluator's global
    /// registry. The source AST stays available for diagnostics and rendering.
    ///
    /// # Errors
    ///
    /// Returns diagnostics for invalid expression references, signatures, or
    /// unsupported expressions encountered while lowering bodies.
    pub fn lower(&self) -> Result<Executable<'_, 'ast, 'src>, BindError> {
        let mut errors = BindError::default();
        let mut keys = BTreeMap::new();
        let mut references = BTreeMap::new();
        let mut dependencies = Vec::new();
        let mut state_names: Vec<_> = self
            .declarations
            .iter()
            .filter(|decl| {
                decl.kind == DeclarationKind::Variable && self.in_root_extends(decl.module)
            })
            .map(|decl| decl.key.as_str())
            .collect();
        state_names.sort_unstable();
        state_names.dedup();
        let mut const_pool = resolve::ConstPool::default();
        let bodies = self
            .declarations
            .iter()
            .map(|declaration| {
                keys.insert(declaration.key.as_str(), declaration.id);
                let (body, uses) = self.lower_declaration(
                    declaration,
                    &state_names,
                    &mut const_pool,
                    &mut references,
                    &mut errors,
                );
                dependencies.push(uses);
                body
            })
            .collect();
        errors.finish(Executable {
            program: self,
            keys,
            references,
            dependencies,
            bodies,
            state_names,
            const_slots: const_pool.into_slots(),
        })
    }

    fn lower_declaration<'p>(
        &'p self,
        declaration: &'p Declaration<'ast, 'src>,
        state_names: &[&'p str],
        const_pool: &mut resolve::ConstPool,
        references: &mut BTreeMap<(&'src str, usize), Reference>,
        errors: &mut BindError,
    ) -> (Option<Body<'p>>, BTreeSet<DeclarationId>) {
        let mut uses = BTreeSet::new();
        let should_lower =
            self.in_root_extends(declaration.module) || declaration.instance.is_some();
        let body =
            declaration.body.filter(|_| should_lower).map(|source| {
                let mut expr = declaration.source_expr(source);
                let inst_params: &[Signature<'src>] = declaration
                    .instance
                    .map_or(&[], |inst_id| self.instances[inst_id].parameters);
                let mut resolver =
                    resolve::Resolver::new(self, declaration, state_names, const_pool, errors);
                let mut signatures = lower_signatures(inst_params, declaration.parameters);
                if declaration.function_bounds.is_some() {
                    resolver.function_body_with_prefix(&mut expr, inst_params);
                } else {
                    let own = &mut signatures[inst_params.len()..];
                    resolver.body_with_prefix(&mut expr, inst_params, own);
                }
                uses.extend(resolver.references.values().map(|&(_, id)| id));
                references.extend(resolver.references.into_iter().map(
                    |(offset, (span, target))| {
                        (
                            (declaration.module, offset),
                            Reference {
                                owner: declaration.id,
                                target,
                                span,
                            },
                        )
                    },
                ));
                Body {
                    expr,
                    parameters: lower_parameters(&signatures),
                    signatures,
                }
            });
        (body, uses)
    }
}

impl<'ast, 'src> Builder<'ast, 'src> {
    fn visit(&mut self, module: &'ast Module<'src>) {
        let name = module.name.text;
        if self.program.scopes.contains_key(name) {
            return;
        }
        self.active.insert(name);
        let mut scope = Scope {
            names: self.standard("").expect("predefined names"),
            ..Scope::default()
        };
        self.visit_imports(name, &module.extends, &mut scope);

        let mut forwards = BTreeMap::new();
        for (index, item) in module.declarations.iter().enumerate() {
            self.visit_declaration(name, item, index + 1, &mut scope, &mut forwards);
        }
        for (spelling, (signature, _)) in forwards {
            self.errors.at_source(
                name,
                signature.name.span,
                Kind::MissingRecursiveDefinition,
                format!("no definition for RECURSIVE operator {spelling:?}"),
            );
        }
        self.active.remove(name);
        self.program.scopes.insert(name, scope);
    }

    fn visit_declaration(
        &mut self,
        name: &'src str,
        item: &'ast module::Declaration<'src, Expr<'src>>,
        order: usize,
        scope: &mut Scope<'src>,
        forwards: &mut BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        self.check_recursive_section_order(name, item, forwards);
        match item {
            module::Declaration::Recursive { symbols, .. } => {
                self.add_recursive_forwards(name, symbols, order, scope, forwards);
            }
            module::Declaration::Constants { symbols, .. }
            | module::Declaration::Variables { symbols, .. } => {
                let kind = if matches!(item, module::Declaration::Constants { .. }) {
                    DeclarationKind::Constant
                } else {
                    DeclarationKind::Variable
                };
                self.add_symbols(name, symbols, kind, order, scope, forwards);
            }
            module::Declaration::Definition(definition) => {
                self.add_definition(name, definition, order, scope, forwards);
            }
            module::Declaration::Function {
                name: fn_name,
                visibility,
                span,
                bounds,
                body,
                ..
            } => {
                self.add_function(
                    name,
                    (*fn_name, *visibility, *span, bounds.as_slice(), body),
                    order,
                    scope,
                    forwards,
                );
            }
            module::Declaration::Instance {
                name: inst_name,
                parameters,
                module: target_mod,
                visibility,
                substitutions,
                ..
            } => {
                self.add_instance(
                    name,
                    InstanceDecl {
                        name: *inst_name,
                        parameters: parameters.as_slice(),
                        target: *target_mod,
                        visibility: *visibility,
                        substitutions: substitutions.as_slice(),
                    },
                    order,
                    scope,
                );
            }
            module::Declaration::Fact(fact) => {
                self.add_fact(name, fact, order, scope);
            }
        }
    }

    fn check_recursive_section_order(
        &mut self,
        name: &'src str,
        item: &'ast module::Declaration<'src, Expr<'src>>,
        forwards: &BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        if !forwards.is_empty()
            && matches!(
                item,
                module::Declaration::Constants { .. }
                    | module::Declaration::Variables { .. }
                    | module::Declaration::Fact(_)
            )
        {
            self.errors.at_source(
                name,
                item.span(),
                Kind::RecursiveSection,
                "declarations and facts must follow the definitions closing a RECURSIVE section",
            );
        }
    }

    fn add_recursive_forwards(
        &mut self,
        name: &'src str,
        symbols: &[Signature<'src>],
        order: usize,
        scope: &Scope<'src>,
        forwards: &mut BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        for &signature in symbols {
            let spelling = signature.name.text;
            if scope.names.contains_key(spelling) || forwards.contains_key(spelling) {
                self.duplicate(name, signature.name);
            } else {
                forwards.insert(spelling, (signature, order));
            }
        }
    }

    fn visit_imports(&mut self, name: &str, extends: &[Name<'src>], scope: &mut Scope<'src>) {
        let mut imports = BTreeSet::new();
        for import in extends {
            if !imports.insert(import.text) {
                self.errors.at_source(
                    name,
                    import.span,
                    Kind::DuplicateName,
                    format!("repeated EXTENDS entry {:?}", import.text),
                );
                continue;
            }
            let Some(exports) = self.import_exports(name, *import) else {
                continue;
            };
            for (spelling, entry) in exports {
                let id = entry.id;
                let visible = Visible { id, since: 0 };
                if let Some(previous) = scope.names.get(spelling) {
                    if previous.id != id {
                        self.errors.at_source(
                            name,
                            import.span,
                            Kind::DuplicateName,
                            format!(
                                "conflicting imports of {spelling:?} from {} and {}",
                                self.program.declaration(previous.id).module,
                                self.program.declaration(id).module
                            ),
                        );
                    }
                    continue;
                }
                scope.names.insert(spelling, visible);
                scope.exports.insert(spelling, visible);
            }
            if let Some(dep_scope) = self.program.scopes.get(import.text) {
                let imported_insts: Vec<_> = dep_scope
                    .exported_instances
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (inst_name, inst) in imported_insts {
                    let visible = NamedInstance {
                        instance_id: inst.instance_id,
                        since: 0,
                    };
                    scope.instances.entry(inst_name).or_insert(visible);
                    scope.exported_instances.entry(inst_name).or_insert(visible);
                }
            }
        }
    }

    fn add_instance(
        &mut self,
        owner: &'src str,
        decl: InstanceDecl<'ast, 'src>,
        order: usize,
        scope: &mut Scope<'src>,
    ) {
        let Some(exports) = self.import_exports(owner, decl.target) else {
            return;
        };
        let instance_id = self.program.instances.len();
        let members = self.synthesize_instance_members(
            decl.target.text,
            instance_id,
            decl.parameters,
            decl.visibility,
        );
        self.program.instances.push(InstanceEntry {
            owner_module: owner,
            owner_order: order,
            target_module: decl.target.text,
            parameters: decl.parameters,
            substitutions: decl.substitutions,
            members: members.clone(),
        });
        if let Some(name) = decl.name {
            let entry = NamedInstance {
                instance_id,
                since: order + 1,
            };
            scope.instances.insert(name.text, entry);
            if decl.visibility == Visibility::Exported {
                scope.exported_instances.insert(name.text, entry);
            }
        } else {
            for (spelling, entry) in exports {
                let kind = self.program.declaration(entry.id).kind;
                if matches!(kind, DeclarationKind::Constant | DeclarationKind::Variable) {
                    continue;
                }
                let mapped = members.get(&entry.id).copied().unwrap_or(entry.id);
                let visible = Visible {
                    id: mapped,
                    since: order + 1,
                };
                scope.names.entry(spelling).or_insert(visible);
                if decl.visibility == Visibility::Exported {
                    scope.exports.entry(spelling).or_insert(visible);
                }
            }
        }
    }

    fn synthesize_instance_members(
        &mut self,
        target_module: &'src str,
        instance_id: usize,
        parameters: &'ast [Signature<'src>],
        visibility: Visibility,
    ) -> BTreeMap<DeclarationId, DeclarationId> {
        let mut members = BTreeMap::new();
        let mut target_ops = BTreeSet::new();
        if let Some(target_scope) = self.program.scopes.get(target_module) {
            for entry in target_scope.names.values() {
                if matches!(
                    self.program.declaration(entry.id).kind,
                    DeclarationKind::Operator
                        | DeclarationKind::Assumption
                        | DeclarationKind::Theorem
                ) {
                    target_ops.insert(entry.id);
                }
            }
        }
        for decl in &self.program.declarations {
            if decl.module == target_module
                && matches!(
                    decl.kind,
                    DeclarationKind::Operator
                        | DeclarationKind::Assumption
                        | DeclarationKind::Theorem
                )
                && decl.name.is_some()
                && decl.instance.is_none()
            {
                target_ops.insert(decl.id);
            }
        }
        for inst in &self.program.instances {
            if inst.owner_module == target_module {
                target_ops.extend(inst.members.values().copied());
            }
        }
        for orig_id in target_ops {
            let orig = &self.program.declarations[orig_id.0];
            let root_origin = orig.origin.or(Some(orig_id));
            let mut synth = new_declaration(orig.module, orig.name, DeclarationKind::Operator);
            synth.span = orig.span;
            synth.order = orig.order;
            synth.visibility =
                if orig.visibility == Visibility::Exported && visibility == Visibility::Exported {
                    Visibility::Exported
                } else {
                    Visibility::Local
                };
            synth.arity = parameters.len() + orig.arity;
            synth.parameters = orig.parameters;
            synth.body = orig.body;
            synth.function_bounds = orig.function_bounds;
            synth.instance = Some(instance_id);
            synth.instance_parameters = parameters;
            synth.origin = root_origin;
            let synth_id = self.program.insert(synth);
            members.insert(orig_id, synth_id);
            if let Some(root_id) = root_origin {
                members.entry(root_id).or_insert(synth_id);
            }
        }
        members
    }

    fn import_exports(&mut self, name: &str, import: Name<'src>) -> Option<Names<'src>> {
        let embedded = self
            .modules
            .get(import.text)
            .is_some_and(|module| crate::bags::is_embedded(module));
        Some(if STANDARD_MODULES.contains(&import.text) && !embedded {
            if self.modules.contains_key(import.text) {
                self.errors.at_source(
                    name,
                    import.span,
                    Kind::DuplicateName,
                    format!("ambiguous standard and local module {:?}", import.text),
                );
                return None;
            }
            let Some(exports) = self.standard(import.text) else {
                self.errors.at_source(
                    name,
                    import.span,
                    Kind::Unsupported("standard module"),
                    format!(
                        "standard module {:?} is outside the supported export registry",
                        import.text
                    ),
                );
                return None;
            };
            exports
        } else if let Some(&dependency) = self.modules.get(import.text) {
            if self.active.contains(import.text) {
                self.errors.at_source(
                    name,
                    import.span,
                    Kind::ImportCycle,
                    format!("EXTENDS cycle through {:?}", import.text),
                );
                return None;
            }
            self.visit(dependency);
            let dependency = &self.program.scopes[import.text];
            dependency.exports.clone()
        } else {
            self.errors.at_source(
                name,
                import.span,
                Kind::MissingModule,
                format!("missing EXTENDS module {:?}", import.text),
            );
            return None;
        })
    }

    fn add_symbols(
        &mut self,
        module: &'src str,
        symbols: &[Signature<'src>],
        kind: DeclarationKind,
        order: usize,
        scope: &mut Scope<'src>,
        forwards: &BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        for signature in symbols {
            if forwards.contains_key(signature.name.text) {
                self.duplicate(module, signature.name);
            }
            let mut declaration = new_declaration(module, Some(signature.name.text), kind);
            declaration.span = Some(signature.name.span);
            declaration.order = order;
            declaration.arity = signature.arity;
            self.add(scope, Some(signature.name), declaration, order + 1);
        }
    }

    fn add_definition(
        &mut self,
        module: &'src str,
        definition: &'ast module::Definition<'src>,
        order: usize,
        scope: &mut Scope<'src>,
        forwards: &mut BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        let spelling = definition.name.text;
        let arity = definition.parameters.len();
        let since = if let Some((forward, since)) = forwards.remove(spelling) {
            if arity != forward.arity {
                self.errors.at_source(
                    module,
                    definition.name.span,
                    Kind::Arity,
                    format!(
                        "{spelling:?} has arity {arity}, RECURSIVE declares {}",
                        forward.arity
                    ),
                );
            }
            since + 1
        } else {
            order + 1
        };
        let mut declaration = new_declaration(module, Some(spelling), DeclarationKind::Operator);
        declaration.span = Some(definition.span);
        declaration.order = order;
        declaration.visibility = definition.visibility;
        declaration.arity = arity;
        declaration.parameters = &definition.parameters;
        declaration.body = Some(&definition.body);
        self.add(scope, Some(definition.name), declaration, since);
    }

    fn add_function(
        &mut self,
        module: &'src str,
        (fn_name, visibility, span, bounds, body): (
            Name<'src>,
            Visibility,
            Span,
            &'ast [Bound<'src>],
            &'ast Expr<'src>,
        ),
        order: usize,
        scope: &mut Scope<'src>,
        forwards: &mut BTreeMap<&'src str, (Signature<'src>, usize)>,
    ) {
        let spelling = fn_name.text;
        let since = if let Some((forward, since)) = forwards.remove(spelling) {
            if forward.arity != 0 {
                self.errors.at_source(
                    module,
                    fn_name.span,
                    Kind::Arity,
                    format!(
                        "{spelling:?} has arity 0, RECURSIVE declares {}",
                        forward.arity
                    ),
                );
            }
            since + 1
        } else {
            order + 1
        };
        let mut declaration = new_declaration(module, Some(spelling), DeclarationKind::Operator);
        declaration.span = Some(span);
        declaration.order = order;
        declaration.visibility = visibility;
        declaration.arity = 0;
        declaration.body = Some(body);
        declaration.function_bounds = Some(bounds);
        self.add(scope, Some(fn_name), declaration, since);
    }

    fn add_fact(
        &mut self,
        module: &'src str,
        fact: &'ast module::Fact<'src>,
        order: usize,
        scope: &mut Scope<'src>,
    ) {
        let kind = match fact.kind {
            FactKind::Assumption => DeclarationKind::Assumption,
            FactKind::Theorem => DeclarationKind::Theorem,
        };
        let mut declaration = new_declaration(module, fact.label.map(|label| label.text), kind);
        declaration.span = Some(fact.span);
        declaration.order = order;
        declaration.body = Some(&fact.body);
        self.add(scope, fact.label, declaration, order + 1);
    }

    fn add(
        &mut self,
        scope: &mut Scope<'src>,
        name: Option<Name<'src>>,
        declaration: Declaration<'ast, 'src>,
        since: usize,
    ) {
        if let Some(name) = name {
            if scope.names.contains_key(name.text) {
                self.duplicate(declaration.module, name);
                return;
            }
            let visibility = declaration.visibility;
            let id = self.program.insert(declaration);
            let entry = Visible { id, since };
            scope.names.insert(name.text, entry);
            if visibility == Visibility::Exported {
                scope.exports.insert(name.text, entry);
            }
        } else {
            self.program.insert(declaration);
        }
    }

    fn duplicate(&mut self, module: &str, name: Name<'_>) {
        self.errors.at_source(
            module,
            name.span,
            Kind::DuplicateName,
            format!("duplicate declaration of {:?}", name.text),
        );
    }

    fn standard(&mut self, module: &'src str) -> Option<Names<'src>> {
        if let Some(names) = self.program.standard.get(module) {
            return Some(names.clone());
        }
        let signatures = standard::exports(module)?;
        let mut names = if module == "Integers" {
            self.standard("Naturals")?
        } else {
            Names::new()
        };
        for &(name, arity) in signatures {
            let mut decl = new_declaration(module, Some(name), DeclarationKind::Standard);
            decl.arity = arity;
            let id = self.program.insert(decl);
            names.insert(name, Visible { id, since: 0 });
        }
        self.program.standard.insert(module, names.clone());
        Some(names)
    }
}

impl<'ast, 'src> Program<'ast, 'src> {
    fn insert(&mut self, mut declaration: Declaration<'ast, 'src>) -> DeclarationId {
        let id = DeclarationId(self.declarations.len());
        declaration.id = id;
        declaration.key =
            if let (DeclarationKind::Variable, Some(name)) = (declaration.kind, declaration.name) {
                name.to_owned()
            } else {
                // '!' cannot occur in an identifier parsed by diodor-syntax.
                format!("!{}", id.0)
            };
        self.declarations.push(declaration);
        id
    }
}

/// Formals as the lowered body names them: instance parameters, then the operator's own.
fn lower_signatures<'src>(
    inst_params: &[Signature<'src>],
    parameters: &[Signature<'src>],
) -> Vec<Signature<'src>> {
    let mut signatures = inst_params.to_vec();
    for (index, signature) in signatures.iter_mut().enumerate() {
        if let Some(key) = resolve::inst_param_key(index) {
            signature.name.text = key;
        }
    }
    signatures.extend_from_slice(parameters);
    signatures
}

fn lower_parameters<'src>(signatures: &[Signature<'src>]) -> Vec<Parameter<'src>> {
    signatures
        .iter()
        .map(|formal| match formal.arity {
            0 => Parameter::Value(formal.name.text),
            arity => Parameter::Operator {
                name: formal.name.text,
                arity,
            },
        })
        .collect()
}

const fn new_declaration<'ast, 'src>(
    module: &'src str,
    name: Option<&'src str>,
    kind: DeclarationKind,
) -> Declaration<'ast, 'src> {
    Declaration {
        info: DeclarationInfo {
            id: DeclarationId(0),
            module,
            name,
            span: None,
            kind,
            visibility: Visibility::Exported,
            arity: 0,
            parameters: &[],
            body: None,
        },
        key: String::new(),
        order: 0,
        function_bounds: None,
        instance: None,
        instance_parameters: &[],
        origin: None,
    }
}

#[derive(Debug)]
struct Body<'src> {
    expr: Expr<'src>,
    parameters: Vec<Parameter<'src>>,
    signatures: Vec<Signature<'src>>,
}

/// A checked global reference, with its original token location.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reference {
    /// Declaration whose body contains the reference.
    pub owner: DeclarationId,
    /// Declaration resolved at the occurrence.
    pub target: DeclarationId,
    /// Source range of the identifier or operator token.
    pub span: Span,
}

/// Checked expressions ready to borrow into an evaluator environment.
///
/// Operators and constants use private registry keys. State frame keys are
/// the original variable names. Use [`Self::reference_at`] for lookup at a
/// specific source occurrence, including in the presence of lexical shadowing.
#[derive(Debug)]
pub struct Executable<'program, 'ast, 'src> {
    pub(crate) program: &'program Program<'ast, 'src>,
    keys: BTreeMap<&'program str, DeclarationId>,
    references: BTreeMap<(&'src str, usize), Reference>,
    pub(crate) dependencies: Vec<BTreeSet<DeclarationId>>,
    bodies: Vec<Option<Body<'program>>>,
    pub(crate) state_names: Vec<&'program str>,
    pub(crate) const_slots: Vec<diodor_values::Value>,
}

impl<'program, 'ast, 'src> Executable<'program, 'ast, 'src> {
    /// Checked program that owns the declaration identities.
    #[must_use]
    pub const fn program(&self) -> &'program Program<'ast, 'src> {
        self.program
    }

    /// Recover the declaration for an evaluator registry key.
    /// For occurrence lookup on an AST with lexically bound names, use
    /// [`Self::reference_at`].
    #[must_use]
    pub fn reference(&self, evaluator_name: &str) -> Option<DeclarationId> {
        self.keys.get(evaluator_name).copied()
    }

    /// Global declaration at an identifier, call head, or symbolic operator
    /// token. Lexical names have no global identity.
    ///
    /// # Panics
    ///
    /// Panics if the owner ID is outside this program's declaration table.
    #[must_use]
    pub fn reference_at(&self, owner: DeclarationId, span: Span) -> Option<DeclarationId> {
        let module = self.program.declaration(owner).module;
        self.references
            .get(&(module, span.start.offset))
            .map(|reference| reference.target)
    }

    /// Global references ordered by module name and then source offset.
    pub fn references(&self) -> impl ExactSizeIterator<Item = Reference> + '_ {
        self.references.values().copied()
    }

    /// Evaluator registry key for this program's declaration.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn evaluator_name(&self, id: DeclarationId) -> &'program str {
        &self.program.declaration(id).key
    }

    /// Lowered expression body, if this declaration has one.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn body(&self, id: DeclarationId) -> Option<&Expr<'program>> {
        Some(&self.bodies[id.0].as_ref()?.expr)
    }

    /// Lowered formal parameters for a declaration with a source body.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn parameters(&self, id: DeclarationId) -> Option<&[Parameter<'program>]> {
        Some(&self.bodies[id.0].as_ref()?.parameters)
    }

    /// Formals under the names that the lowered body uses. These include instance
    /// parameters and can differ from the source spelling.
    #[must_use]
    pub fn signatures(&self, id: DeclarationId) -> Option<&[Signature<'program>]> {
        Some(&self.bodies[id.0].as_ref()?.signatures)
    }

    pub(crate) fn standard_environment(&self) -> Environment<'_, 'program> {
        let mut environment = Environment::new(ValueFrame::new());
        for declaration in self.program.declarations() {
            if declaration.kind == DeclarationKind::Standard
                && let Some(module) = standard::evaluator_module(declaration.module)
            {
                environment = environment.with_standard(module);
            }
        }
        environment
    }
}
