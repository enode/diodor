use std::collections::BTreeSet;

use diodor_syntax::{
    ActionKind, Expr, ExprKind as E, OperatorKind as O, QuantifierBindings, QuantifierKind,
};

use crate::{
    DeclarationId, Diagnostic, DiagnosticKind as Kind, Executable, Location,
    configured::{
        ActionRelation, BehaviorSelection, Binding, Capture, Fairness, ModelBehavior, Predicate,
        Property, PropertyCheck, ResultDiagnostic, Selection, TemporalConjunct, Term,
    },
    level::{Analyzer, Level, Scope},
};

pub(crate) fn specification<'b, 'a, 'p, 'ast, 'src>(
    executable: &'a Executable<'p, 'ast, 'src>,
    analyzer: &mut Analyzer<'b, 'a, 'p, 'ast, 'src>,
    bindings: &'b [Binding],
    selection: Selection<'a, 'p>,
) -> ResultDiagnostic<ModelBehavior<'a, 'p>> {
    let fail = |message: &str| {
        Box::new(Diagnostic {
            kind: Kind::IncompleteSpecification,
            location: Location::Config(selection.configured_name.span),
            message: message.into(),
        })
    };
    let Predicate::Expression(root) = &selection.predicate else {
        return Err(fail(
            "SPECIFICATION requires initial predicates and a boxed next relation",
        ));
    };
    let mut reader = Reader {
        executable,
        analyzer,
        bindings,
        active: BTreeSet::new(),
    };
    let mut parts = Specification::default();
    reader.spec(root.clone(), &Scope::default(), &mut parts)?;
    let Some(next) = parts.next else {
        return Err(fail(
            "SPECIFICATION has no unconditional boxed next relation",
        ));
    };
    if parts.initial.is_empty() {
        return Err(fail("SPECIFICATION has no initial predicate"));
    }
    Ok(ModelBehavior {
        selected: BehaviorSelection::Specification(selection),
        initial: parts.initial,
        next,
        temporal: parts.temporal,
    })
}

pub(crate) fn property<'b, 'a, 'p, 'ast, 'src>(
    executable: &'a Executable<'p, 'ast, 'src>,
    analyzer: &mut Analyzer<'b, 'a, 'p, 'ast, 'src>,
    bindings: &'b [Binding],
    selection: Selection<'a, 'p>,
) -> ResultDiagnostic<Property<'a, 'p>> {
    let mut constituents = Vec::new();
    match &selection.predicate {
        Predicate::Literal(_) => {
            constituents.push(PropertyCheck::Constant(selection.predicate.clone()));
        }
        Predicate::Expression(root) => {
            let mut reader = Reader {
                executable,
                analyzer,
                bindings,
                active: BTreeSet::new(),
            };
            reader.property(root.clone(), &Scope::default(), &mut constituents)?;
        }
    }
    Ok(Property {
        selected: selection,
        constituents,
    })
}

#[derive(Default)]
struct Specification<'a, 'p> {
    initial: Vec<Predicate<'a, 'p>>,
    next: Option<ActionRelation<'a, 'p>>,
    temporal: Vec<TemporalConjunct<'a, 'p>>,
}

struct Reader<'r, 'b, 'a, 'p, 'ast, 'src> {
    executable: &'a Executable<'p, 'ast, 'src>,
    analyzer: &'r mut Analyzer<'b, 'a, 'p, 'ast, 'src>,
    bindings: &'b [Binding],
    active: BTreeSet<DeclarationId>,
}

impl<'a, 'p> Reader<'_, '_, 'a, 'p, '_, '_> {
    fn spec(
        &mut self,
        term: Term<'a, 'p>,
        scope: &Scope<'a, 'p>,
        parts: &mut Specification<'a, 'p>,
    ) -> ResultDiagnostic<()> {
        let term = ungroup(term);
        if let Some(items) = conjunction(term.expression) {
            for item in items {
                self.spec(child(&term, item), scope, parts)?;
            }
            return Ok(());
        }
        let level = self.level(&term, scope)?;
        match level {
            Level::Constant | Level::State => {
                if term.captures.is_empty() {
                    parts.initial.push(Predicate::Expression(term));
                    return Ok(());
                }
                return Err(Box::new(self.analyzer.error(
                    term.owner,
                    term.expression.span,
                    Kind::Unsupported("captured initialization"),
                    "a factored initial predicate requires captured lexical bindings",
                )));
            }
            Level::Action => {
                return Err(Box::new(self.analyzer.error(
                    term.owner,
                    term.expression.span,
                    Kind::InvalidLevel,
                    "an unboxed action cannot be a SPECIFICATION conjunct",
                )));
            }
            Level::Temporal => {}
        }
        if let Some((body, local)) = self.unfold(&term, scope)? {
            let owner = body.owner;
            self.spec(body, &local, parts)?;
            self.active.remove(&owner);
        } else if let Some(operand) = always(term.expression)
            && let Some(relation) = self.relation(child(&term, operand), scope)?
        {
            if parts.next.is_some() {
                return Err(Box::new(self.analyzer.error(
                    term.owner,
                    term.expression.span,
                    Kind::Unsupported("multiple boxed next relations"),
                    "SPECIFICATION has multiple unconditional boxed actions",
                )));
            }
            if let Predicate::Expression(action) = &relation.action
                && !action.captures.is_empty()
            {
                return Err(Box::new(self.analyzer.error(
                    action.owner,
                    action.expression.span,
                    Kind::Unsupported("captured next relation"),
                    "the next relation requires captured lexical bindings",
                )));
            }
            parts.next = Some(relation);
        } else {
            self.temporal(term, scope, &mut parts.temporal)?;
        }
        Ok(())
    }

    fn temporal(
        &mut self,
        term: Term<'a, 'p>,
        scope: &Scope<'a, 'p>,
        output: &mut Vec<TemporalConjunct<'a, 'p>>,
    ) -> ResultDiagnostic<()> {
        let term = ungroup(term);
        if let Some(items) = conjunction(term.expression) {
            for item in items {
                self.temporal(child(&term, item), scope, output)?;
            }
            return Ok(());
        }
        if let Some((body, local)) = self.unfold(&term, scope)? {
            let owner = body.owner;
            self.temporal(body, &local, output)?;
            self.active.remove(&owner);
            return Ok(());
        }
        match &term.expression.kind {
            E::Quantifier {
                kind: QuantifierKind::ForAll,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                let (local, level) = self.analyzer.enter_bounds(term.owner, bounds, scope)?;
                // A nonconstant domain can be retained verbatim for a later
                // temporal compiler that knows when to evaluate it.
                if level == Level::Constant {
                    let mut body = child(&term, body);
                    body.captures.push(Capture::ForAll {
                        owner: term.owner,
                        bounds,
                    });
                    return self.temporal(body, &local, output);
                }
            }
            E::Let { definitions, body } => {
                let local = self.analyzer.enter_let(term.owner, definitions, scope)?;
                let mut body = child(&term, body);
                body.captures.push(Capture::Let {
                    owner: term.owner,
                    definitions,
                });
                return self.temporal(body, &local, output);
            }
            E::Fairness {
                kind,
                subscript,
                action,
            } => {
                output.push(TemporalConjunct::Fairness(Fairness {
                    kind: *kind,
                    formula: term.clone(),
                    subscript: child(&term, subscript),
                    action: child(&term, action),
                }));
                return Ok(());
            }
            _ => {}
        }
        output.push(TemporalConjunct::Formula(term));
        Ok(())
    }

    fn property(
        &mut self,
        term: Term<'a, 'p>,
        scope: &Scope<'a, 'p>,
        output: &mut Vec<PropertyCheck<'a, 'p>>,
    ) -> ResultDiagnostic<()> {
        let level = self.level(&term, scope)?;
        let term = ungroup(term);
        if let Some(items) = conjunction(term.expression) {
            for item in items {
                self.property(child(&term, item), scope, output)?;
            }
            return Ok(());
        }
        let check = match level {
            Level::Constant => PropertyCheck::Constant(Predicate::Expression(term)),
            Level::State => PropertyCheck::Initial(Predicate::Expression(term)),
            Level::Action => {
                return Err(Box::new(self.analyzer.error(
                    term.owner,
                    term.expression.span,
                    Kind::InvalidLevel,
                    "an action PROPERTY must be boxed with a stuttering subscript",
                )));
            }
            Level::Temporal => {
                if let Some((body, local)) = self.unfold(&term, scope)? {
                    let owner = body.owner;
                    self.property(body, &local, output)?;
                    self.active.remove(&owner);
                    return Ok(());
                }
                if let E::Let { definitions, body } = &term.expression.kind {
                    let local = self.analyzer.enter_let(term.owner, definitions, scope)?;
                    let mut body = child(&term, body);
                    body.captures.push(Capture::Let {
                        owner: term.owner,
                        definitions,
                    });
                    return self.property(body, &local, output);
                }
                if let Some(operand) = always(term.expression) {
                    let operand = child(&term, operand);
                    if self.level(&operand, scope)? <= Level::State {
                        PropertyCheck::Invariant(operand)
                    } else if let Some(relation) = self.relation(operand, scope)? {
                        PropertyCheck::Action(relation)
                    } else {
                        PropertyCheck::Temporal(term)
                    }
                } else {
                    PropertyCheck::Temporal(term)
                }
            }
        };
        output.push(check);
        Ok(())
    }

    fn level(&mut self, term: &Term<'a, 'p>, scope: &Scope<'a, 'p>) -> ResultDiagnostic<Level> {
        self.analyzer.measure(term.owner, term.expression, scope)
    }

    fn unfold(
        &mut self,
        term: &Term<'a, 'p>,
        scope: &Scope<'a, 'p>,
    ) -> ResultDiagnostic<Option<(Term<'a, 'p>, Scope<'a, 'p>)>> {
        let (name, arguments) = match &term.expression.kind {
            E::Identifier(name) | E::StateRead { name, .. } | E::GlobalRead { name, .. } => {
                (*name, &[][..])
            }
            E::Call { name, arguments }
            | E::GlobalCall {
                name, arguments, ..
            } => (name.text, arguments.as_slice()),
            _ => return Ok(None),
        };
        let Some(id) = self.executable.reference(name) else {
            return Ok(None);
        };
        let Binding::Source(owner) = self.bindings[id.0] else {
            return Ok(None);
        };
        let Some(expression) = self.executable.body(owner) else {
            return Ok(None);
        };
        // A recursive reference is itself usable by a later temporal compiler.
        if !self.active.insert(owner) {
            return Ok(None);
        }
        let mut captures = term.captures.clone();
        if !arguments.is_empty() || !captures.is_empty() {
            captures.push(Capture::Call {
                caller: term.owner,
                callee: owner,
                arguments,
            });
        }
        let local = self
            .analyzer
            .enter_call(term.owner, owner, arguments, scope)?;
        Ok(Some((
            Term {
                owner,
                expression,
                captures,
            },
            local,
        )))
    }

    fn relation(
        &mut self,
        term: Term<'a, 'p>,
        scope: &Scope<'a, 'p>,
    ) -> ResultDiagnostic<Option<ActionRelation<'a, 'p>>> {
        let term = ungroup(term);
        if let E::Action {
            kind: ActionKind::Square,
            actions,
            subscript,
        } = &term.expression.kind
            && let [action] = actions.as_slice()
        {
            return Ok(Some(ActionRelation {
                action: Predicate::Expression(child(&term, action)),
                subscript: Some(child(&term, subscript)),
            }));
        }
        if let Some((body, local)) = self.unfold(&term, scope)? {
            let owner = body.owner;
            let result = self.relation(body, &local);
            self.active.remove(&owner);
            return result;
        }
        Ok(None)
    }
}

fn child<'a, 'p>(parent: &Term<'a, 'p>, expression: &'a Expr<'p>) -> Term<'a, 'p> {
    Term {
        owner: parent.owner,
        expression,
        captures: parent.captures.clone(),
    }
}

fn ungroup<'a, 'p>(mut term: Term<'a, 'p>) -> Term<'a, 'p> {
    while let E::Group(inner) = &term.expression.kind {
        term.expression = inner;
    }
    term
}

fn always<'a, 'p>(expr: &'a Expr<'p>) -> Option<&'a Expr<'p>> {
    match &expr.kind {
        E::Prefix { operator, operand } if operator.kind == O::Always => Some(operand),
        _ => None,
    }
}

fn conjunction<'a, 'p>(expr: &'a Expr<'p>) -> Option<Vec<&'a Expr<'p>>> {
    match &expr.kind {
        E::Junction {
            kind: O::And,
            items,
        } => Some(items.iter().map(|item| &item.operand).collect()),
        E::Binary {
            left,
            operator,
            right,
        } if operator.kind == O::And => Some(vec![left, right]),
        _ => None,
    }
}
