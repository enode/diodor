//! `INSTANCE` definitions inside `LET`, expanded at each reference.

use std::collections::{BTreeMap, BTreeSet};

use diodor_syntax::{
    Expr, ExprKind as E, FormalParameter, LocalDefinition, LocalDefinitionKind as L, Name,
    OperatorName, Span,
};

use super::{Kind, LookupContext, Resolver};
use crate::{Declaration, DeclarationId, DeclarationKind};

#[derive(Clone)]
pub(super) struct LocalInstance<'p> {
    pub(super) module: &'p str,
    pub(super) substitutions: BTreeMap<&'p str, Expr<'p>>,
}

impl<'p, 'ast, 'src> Resolver<'p, 'ast, 'src, '_> {
    fn member_arity(&self, module: &str, name: &str) -> usize {
        self.program
            .scopes
            .get(module)
            .and_then(|scope| scope.names.get(name))
            .map_or(0, |entry| self.program.declaration(entry.id).arity)
    }

    /// The resolved value that the instance being expanded gives to `name`.
    pub(super) fn local_substitution(&self, name: &str) -> Option<&Expr<'p>> {
        if self.in_inner_lexical(name) {
            return None;
        }
        self.active_local_substs.last()?.get(name)
    }

    pub(super) fn call_local_substitution(&mut self, expr: &mut Expr<'p>, at: usize) -> bool {
        let E::Call { name, arguments } = &mut expr.kind else {
            return false;
        };
        let Some(operator) = self.local_substitution(name.text).cloned() else {
            return false;
        };
        let mut arguments = std::mem::take(arguments);
        for argument in &mut arguments {
            self.resolve(argument, at);
        }
        expr.kind = match operator.kind {
            E::Identifier(text) => E::Call {
                name: Name {
                    text,
                    span: name.span,
                },
                arguments,
            },
            E::Lambda { parameters, body } => {
                let formals = parameters
                    .into_iter()
                    .map(|name| FormalParameter {
                        name: OperatorName::Named(name),
                        arity: 0,
                        span: name.span,
                    })
                    .collect();
                applied_operator(name.span, formals, *body, arguments, expr.span)
            }
            _ => {
                self.error(
                    name.span,
                    Kind::Unsupported("operator substitution"),
                    "this INSTANCE substitution cannot be applied to arguments",
                );
                return true;
            }
        };
        true
    }

    /// Expansion covers the referenced member only. Reject a helper that would
    /// miss the substitution, or that has no lowered body to call.
    pub(super) fn check_helper(&mut self, name: Name<'p>) {
        if self.active_local_substs.is_empty()
            || self.in_inner_lexical(name.text)
            || self.local_substitution(name.text).is_some()
        {
            return;
        }
        if let Some(entry) = self.program.scopes[self.context.module]
            .names
            .get(name.text)
        {
            self.check_helper_declaration(name, self.program.declaration(entry.id));
        }
    }

    pub(super) fn check_helper_declaration(
        &mut self,
        name: Name<'p>,
        decl: &'p Declaration<'ast, 'src>,
    ) {
        let Some(substitutions) = self.active_local_substs.last() else {
            return;
        };
        if decl.kind != DeclarationKind::Operator || decl.body.is_none() {
            return;
        }
        let lowered = self.program.in_root_extends(decl.module) || decl.instance.is_some();
        if lowered && !self.reads_substitution(decl, substitutions, &mut BTreeSet::new()) {
            return;
        }
        self.error(
            name.span,
            Kind::Unsupported("helper operator of an INSTANCE in LET"),
            format!(
                "{:?} is used through an INSTANCE in LET and needs its own substitution; \
                 define the instance at module level",
                name.text
            ),
        );
    }

    fn reads_substitution(
        &self,
        decl: &Declaration<'ast, 'src>,
        substitutions: &BTreeMap<&'p str, Expr<'p>>,
        visited: &mut BTreeSet<DeclarationId>,
    ) -> bool {
        if substitutions.is_empty() || !visited.insert(decl.id) {
            return false;
        }
        if let Some(id) = decl.instance {
            let instance = &self.program.instances[id];
            let explicit = |name: &str| {
                instance
                    .substitutions
                    .iter()
                    .any(|substitution| substitution.target.text == name)
            };
            let implicit = substitutions.keys().any(|name| {
                !explicit(name) && self.member_is_parameter(instance.target_module, name)
            });
            return implicit
                || instance.substitutions.iter().any(|substitution| {
                    self.expr_reads(
                        &substitution.value,
                        instance.owner_module,
                        substitutions,
                        visited,
                    )
                });
        }
        decl.body.is_some_and(|body| {
            self.expr_reads(&decl.source_expr(body), decl.module, substitutions, visited)
        })
    }

    fn member_is_parameter(&self, module: &str, name: &str) -> bool {
        self.program
            .scopes
            .get(module)
            .and_then(|scope| scope.names.get(name))
            .is_some_and(|entry| {
                matches!(
                    self.program.declaration(entry.id).kind,
                    DeclarationKind::Constant | DeclarationKind::Variable
                )
            })
    }

    /// Ignores binders, so a reused name can only make this `true` too often.
    fn expr_reads(
        &self,
        expr: &Expr<'src>,
        module: &str,
        substitutions: &BTreeMap<&'p str, Expr<'p>>,
        visited: &mut BTreeSet<DeclarationId>,
    ) -> bool {
        let name = match &expr.kind {
            E::Identifier(name) => Some(*name),
            E::Call { name, .. } => Some(name.text),
            E::Prefix { operator, .. } | E::Postfix { operator, .. } => {
                Some(super::symbolic_name(*operator, 1).text)
            }
            E::Binary { operator, .. } | E::OperatorArgument(operator) => {
                Some(super::symbolic_name(*operator, 2).text)
            }
            E::Qualified { .. } => return true,
            _ => None,
        };
        if let Some(name) = name {
            if substitutions.contains_key(name) {
                return true;
            }
            if let Some(entry) = self
                .program
                .scopes
                .get(module)
                .and_then(|scope| scope.names.get(name))
                && self.reads_substitution(
                    self.program.declaration(entry.id),
                    substitutions,
                    visited,
                )
            {
                return true;
            }
        }
        expr.any_child(&mut |child| self.expr_reads(child, module, substitutions, visited))
    }

    pub(super) fn let_instance(
        &mut self,
        (name, parameters): (Option<Name<'p>>, &[FormalParameter<'p>]),
        module: Name<'p>,
        substitutions: &mut [(Name<'p>, Expr<'p>)],
        at: usize,
    ) {
        if let Some(parameter) = parameters.first() {
            self.error(
                parameter.span,
                Kind::Unsupported("parameterized INSTANCE in LET"),
                "a LET definition of a parameterized INSTANCE is not supported",
            );
        }
        let mut subst_map = BTreeMap::new();
        for (target, val) in substitutions.iter_mut() {
            let arity = self.member_arity(module.text, target.text);
            self.argument(val, arity, at);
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

    pub(super) fn resolve_local_instance_ref(
        &mut self,
        expr: &mut Expr<'p>,
        local_inst: &LocalInstance<'p>,
        member: Name<'p>,
        mut args: Vec<Expr<'p>>,
        at: usize,
    ) {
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
        for (index, arg) in args.iter_mut().enumerate() {
            self.argument(arg, crate::configured::formal_arity(decl, index), at);
        }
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
        let mut cloned = decl.source_expr(body_ast);
        let saved_ctx = self.context;
        // Qualifiers in the body name instances of its own module.
        let saved_instances = std::mem::take(&mut self.local_instances);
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
            self.local_instances = saved_instances;
            self.prefix_frames = saved_prefix;
            expr.kind = cloned.kind;
            return;
        }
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
        self.local_instances = saved_instances;
        self.prefix_frames = saved_prefix;
        expr.kind = applied_operator(member.span, formals, cloned, args, expr.span);
    }
}

/// `LET !call(formals) == body IN !call(arguments)`.
fn applied_operator<'p>(
    definition: Span,
    parameters: Vec<FormalParameter<'p>>,
    body: Expr<'p>,
    arguments: Vec<Expr<'p>>,
    span: Span,
) -> E<'p> {
    let name = Name {
        text: "!call",
        span: definition,
    };
    E::Let {
        definitions: vec![LocalDefinition {
            kind: L::Operator {
                name: OperatorName::Named(name),
                parameters,
                local: false,
                body,
            },
            span: definition,
        }],
        body: Box::new(Expr {
            kind: E::Call { name, arguments },
            span,
        }),
    }
}
