use diodor_config::ConstantValue;
use diodor_eval::{Context, Evaluator, LexicalScope, ScopedExpression, ValueFrame};
use diodor_syntax::{
    Bound, Expr, ExprKind as E, FairnessKind, OperatorKind as O, QuantifierBindings,
    QuantifierKind, Span,
};
use diodor_temporal::{ActionId, EdgeAtomId, Fairness, Formula, StateAtomId};
use diodor_values::Native;

use super::{
    CompiledProperty, CompiledTemporal, EdgeAtom, EdgeInput, FairnessInput, PropertyClass,
    SourceExpression, StateAtom, StateInput,
};
use crate::{
    Capture, DeclarationId, DeclarationKind, Diagnostic, DiagnosticKind as Kind, Level, Model,
    Predicate, Property, PropertyCheck, TemporalConjunct, Term,
    level::{Analyzer, Scope},
};

type Result<T> = std::result::Result<T, Box<Diagnostic>>;

const MAX_EXPANSIONS: usize = 100_000;
const MAX_DEPTH: usize = 128;

impl<'a, 'p> Model<'a, 'p, '_, '_> {
    /// Instantiate the configured temporal selections and `SPECIFICATION`
    /// assumptions. Pass the same [`Native`] ordering used to evaluate the model.
    /// This compilation includes only `PROPERTY` selections at temporal level.
    ///
    /// # Errors
    ///
    /// Returns the first diagnostic from compiling the residual specification
    /// conjuncts, then the temporal property selections in configuration order.
    /// Compilation can fail on unsupported expressions, domains that cannot be
    /// enumerated, or exhausted expansion limits.
    ///
    /// # Panics
    ///
    /// Manually edited terms must use IDs from this program, call captures with
    /// source bodies, and nonempty bounded quantifier bindings. Violating these
    /// requirements can panic during compilation.
    pub fn compile_temporal<'m, 'order>(
        &'m self,
        native: Native<'order>,
    ) -> Result<CompiledTemporal<'m, 'a, 'p, 'order>> {
        let mut compiler = Compiler {
            analyzer: Analyzer::new(self.executable(), &self.bindings),
            evaluator: Evaluator::new(native),
            model: self,
            output: CompiledTemporal {
                native,
                environment: self.environment(),
                properties: Vec::new(),
                assumptions: Vec::new(),
                fairness: Vec::new(),
                state_atoms: Vec::new(),
                compiled_state_atoms: Vec::new(),
                edge_atoms: Vec::new(),
                fairness_inputs: Vec::new(),
                compiled_fairness: Vec::new(),
                fairness_next_ordinals: Vec::new(),
            },
            empty: ValueFrame::new(),
            remaining: MAX_EXPANSIONS,
        };
        let scope = Scopes::default();
        for part in &self.behavior.temporal {
            let term = match part {
                TemporalConjunct::Formula(term) => term,
                TemporalConjunct::Fairness(fairness) => &fairness.formula,
            };
            compiler.assumption(term, &term.captures, &scope, 0)?;
        }
        for property in &self.properties {
            if property.selected.level == Level::Temporal {
                let Predicate::Expression(term) = &property.selected.predicate else {
                    return Err(Box::new(Diagnostic {
                        kind: Kind::InvalidLevel,
                        location: crate::Location::Config(property.selected.configured_name.span),
                        message: "literal selections have constant level".into(),
                    }));
                };
                let formula = compiler.formula(term.owner, term.expression, &scope, 0, false)?;
                compiler.output.properties.push(CompiledProperty {
                    selection: &property.selected,
                    class: property_class(property),
                    formula,
                });
            }
        }
        compiler.output.compiled_state_atoms = compile_state_atoms(
            &compiler.output.state_atoms,
            compiler.output.environment,
            native,
        );
        compiler.output.compiled_fairness = compile_fairness_actions(
            &compiler.output.fairness_inputs,
            compiler.output.environment,
            native,
        );
        compiler.output.fairness_next_ordinals =
            match_fairness_next_ordinals(self, &compiler.output.compiled_fairness, native);
        Ok(compiler.output)
    }
}

fn match_fairness_next_ordinals<'a, 'p>(
    model: &Model<'a, 'p, '_, '_>,
    compiled_fairness: &[Option<(diodor_eval::relation::CompiledNext<'a, 'p>, bool)>],
    native: Native<'_>,
) -> Vec<Option<(usize, Span)>> {
    if !model.constraints.is_empty()
        || !model.action_constraints.is_empty()
        || model.view.is_some()
        || model.symmetry.is_some()
        || compiled_fairness.is_empty()
    {
        return vec![None; compiled_fairness.len()];
    }
    let Predicate::Expression(next_term) = &model.behavior.next.action else {
        return vec![None; compiled_fairness.len()];
    };
    if !next_term.captures.is_empty() {
        return vec![None; compiled_fairness.len()];
    }
    let invocation = diodor_eval::relation::Invocation::Expression {
        name: "Next",
        expression: next_term.expression,
    };
    let Some(next_compiled) =
        diodor_eval::relation::CompiledNext::compile(invocation, model.environment(), native)
    else {
        return vec![None; compiled_fairness.len()];
    };
    compiled_fairness
        .iter()
        .map(|entry| {
            let (fair_compiled, all_vars) = entry.as_ref()?;
            if !*all_vars {
                return None;
            }
            next_compiled.find_matching_single_ordinal(fair_compiled, native)
        })
        .collect()
}

fn compile_state_atoms<'a, 'p>(
    atoms: &[StateAtom<'a, 'p>],
    environment: &diodor_eval::Environment<'a, 'p>,
    native: Native<'_>,
) -> Vec<Option<diodor_eval::vm::VmProgram>> {
    atoms
        .iter()
        .map(|atom| match &atom.input {
            StateInput::Predicate(input) => diodor_eval::vm::compile_predicate(
                input.term.expression,
                environment,
                &input.term.scope,
                native,
                false,
            ),
            StateInput::Enabled(_) => None,
        })
        .collect()
}

fn compile_fairness_actions<'a, 'p>(
    inputs: &[FairnessInput<'a, 'p>],
    environment: &diodor_eval::Environment<'a, 'p>,
    native: Native<'_>,
) -> Vec<Option<(diodor_eval::relation::CompiledNext<'a, 'p>, bool)>> {
    inputs
        .iter()
        .map(|input| {
            let fast_action = if input.action.term.scope.is_empty() {
                let invocation = diodor_eval::relation::Invocation::Expression {
                    name: "Action",
                    expression: input.action.term.expression,
                };
                diodor_eval::relation::CompiledNext::compile(invocation, environment, native)?
            } else {
                diodor_eval::relation::CompiledNext::compile_in_scope(
                    input.action.term.expression,
                    &input.action.term.scope,
                    environment,
                    native,
                )?
            };
            let all_vars = diodor_eval::relation::CompiledNext::subscript_covers_all_vars(
                input.subscript,
                environment,
            );
            if !fast_action.is_single_direct() && !all_vars {
                return None;
            }
            Some((fast_action, all_vars))
        })
        .collect()
}

fn property_class(property: &Property<'_, '_>) -> PropertyClass {
    if property
        .constituents
        .iter()
        .any(|part| matches!(part, PropertyCheck::Temporal(_)))
    {
        PropertyClass::ProperTemporal
    } else if property
        .constituents
        .iter()
        .all(|part| matches!(part, PropertyCheck::Action(_)))
    {
        PropertyClass::ActionSafety
    } else if property
        .constituents
        .iter()
        .any(|part| matches!(part, PropertyCheck::Action(_)))
    {
        PropertyClass::MixedSafety
    } else {
        PropertyClass::StateSafety
    }
}

#[derive(Clone, Default)]
struct Scopes<'a, 'p> {
    level: Scope<'a, 'p>,
    values: LexicalScope<'a, 'p>,
}

struct Compiler<'m, 'a, 'p, 'ast, 'src, 'order> {
    analyzer: Analyzer<'m, 'a, 'p, 'ast, 'src>,
    evaluator: Evaluator<'order>,
    model: &'m Model<'a, 'p, 'ast, 'src>,
    output: CompiledTemporal<'m, 'a, 'p, 'order>,
    empty: ValueFrame,
    remaining: usize,
}

impl<'a, 'p> Compiler<'_, 'a, 'p, '_, '_, '_> {
    fn assumption(
        &mut self,
        term: &Term<'a, 'p>,
        captures: &[Capture<'a, 'p>],
        scope: &Scopes<'a, 'p>,
        depth: usize,
    ) -> Result<()> {
        self.charge(term.owner, term.expression.span, depth)?;
        let Some((capture, rest)) = captures.split_first() else {
            let formula = self.formula(term.owner, term.expression, scope, depth + 1, true)?;
            if formula != Formula::True {
                self.output.assumptions.push(formula);
            }
            return Ok(());
        };
        match capture {
            Capture::ForAll { owner, bounds } => {
                let (level, instances) = self.bind(*owner, bounds, scope)?;
                for values in instances {
                    self.assumption(
                        term,
                        rest,
                        &Scopes {
                            level: level.clone(),
                            values,
                        },
                        depth + 1,
                    )?;
                }
            }
            Capture::Let { owner, definitions } => {
                let scope = Scopes {
                    level: self.analyzer.enter_let(*owner, definitions, &scope.level)?,
                    values: scope.values.with_definitions(definitions),
                };
                self.assumption(term, rest, &scope, depth + 1)?;
            }
            Capture::Call {
                caller,
                callee,
                arguments,
            } => {
                let executable = self.model.executable();
                let span = executable.body(*callee).expect("captured source body").span;
                let level = self
                    .analyzer
                    .enter_call(*caller, *callee, arguments, &scope.level)?;
                let closure = self
                    .model
                    .body_closure(*callee)
                    .expect("captured source closure");
                let context = Context::new(self.model.environment(), &self.empty);
                let values = self
                    .evaluator
                    .capture_application(&scope.values, &closure, arguments, context, span)
                    .map_err(|error| {
                        Box::new(self.analyzer.error(
                            *callee,
                            error.span,
                            Kind::Unsupported("temporal call"),
                            error.to_string(),
                        ))
                    })?;
                self.assumption(term, rest, &Scopes { level, values }, depth + 1)?;
            }
        }
        Ok(())
    }

    fn formula(
        &mut self,
        owner: DeclarationId,
        expression: &'a Expr<'p>,
        scope: &Scopes<'a, 'p>,
        depth: usize,
        spec_conjunct: bool,
    ) -> Result<Formula> {
        self.charge(owner, expression.span, depth)?;
        let next = depth + 1;
        if let E::Group(inner) = &expression.kind {
            return self.formula(owner, inner, scope, next, spec_conjunct);
        }
        match self.analyzer.measure(owner, expression, &scope.level)? {
            Level::Constant | Level::State => {
                if let E::Boolean(value) = expression.kind {
                    return Ok(if value { Formula::True } else { Formula::False });
                }
                return Ok(self.state_atom(StateInput::Predicate(source(owner, expression, scope))));
            }
            Level::Action => {
                return Ok(self.edge_atom(EdgeInput::Predicate(source(owner, expression, scope))));
            }
            Level::Temporal => {}
        }

        // Only positive, unconditional SPECIFICATION conjuncts can be
        // delegated to the kernel's separate fairness list.
        if spec_conjunct && let Some(selected) = self.configured_if_branch(owner, expression) {
            return self.formula(owner, selected, scope, next, true);
        }
        let mut child = |expr, conjunct| self.formula(owner, expr, scope, next, conjunct);
        Ok(match &expression.kind {
            E::Prefix { operator, operand } => {
                let wrap = match operator.kind {
                    O::Always => Formula::Always,
                    O::Eventually => Formula::Eventually,
                    O::Not => Formula::Not,
                    _ => return Err(self.unsupported(owner, expression.span).into()),
                };
                wrap(Box::new(child(operand.as_ref(), false)?))
            }
            E::Binary {
                operator,
                left,
                right,
            } => self.binary_formula(
                (owner, expression.span),
                (operator.kind, left, right),
                scope,
                next,
                spec_conjunct,
            )?,
            E::Junction { kind, items } if matches!(kind, O::And | O::Or) => {
                let conjunct = spec_conjunct && *kind == O::And;
                let operands = items
                    .iter()
                    .map(|item| child(&item.operand, conjunct))
                    .collect::<Result<_>>()?;
                if *kind == O::And {
                    Formula::And(operands)
                } else {
                    Formula::Or(operands)
                }
            }
            E::If {
                condition,
                then_branch,
                else_branch,
            } => self.if_formula(owner, (condition, then_branch, else_branch), scope, next)?,
            _ => return self.scoped_formula(owner, expression, scope, next, spec_conjunct),
        })
    }

    fn if_formula(
        &mut self,
        owner: DeclarationId,
        (condition, then_branch, else_branch): (&'a Expr<'p>, &'a Expr<'p>, &'a Expr<'p>),
        scope: &Scopes<'a, 'p>,
        next: usize,
    ) -> Result<Formula> {
        let mut child = |expr| self.formula(owner, expr, scope, next, false);
        Ok(Formula::And(vec![
            implies(child(condition)?, child(then_branch)?),
            implies(
                Formula::Not(Box::new(child(condition)?)),
                child(else_branch)?,
            ),
        ]))
    }

    fn configured_if_branch(
        &self,
        owner: DeclarationId,
        expression: &'a Expr<'p>,
    ) -> Option<&'a Expr<'p>> {
        let E::If {
            condition,
            then_branch,
            else_branch,
        } = &expression.kind
        else {
            return None;
        };
        let condition_holds = self.configured_string_equality(owner, condition)?;
        let (selected, inactive) = if condition_holds {
            (then_branch, else_branch)
        } else {
            (else_branch, then_branch)
        };
        // With a constant guard and a Boolean literal here, the selected
        // branch supplies the conditional's temporal level.
        matches!(inactive.kind, E::Boolean(_)).then_some(selected.as_ref())
    }

    fn binary_formula(
        &mut self,
        (owner, span): (DeclarationId, Span),
        (kind, left, right): (O, &'a Expr<'p>, &'a Expr<'p>),
        scope: &Scopes<'a, 'p>,
        next: usize,
        spec_conjunct: bool,
    ) -> Result<Formula> {
        let mut child = |expr, conjunct| self.formula(owner, expr, scope, next, conjunct);
        Ok(match kind {
            O::And => Formula::And(vec![
                child(left, spec_conjunct)?,
                child(right, spec_conjunct)?,
            ]),
            O::Or => Formula::Or(vec![child(left, false)?, child(right, false)?]),
            O::Implies => implies(child(left, false)?, child(right, false)?),
            O::LeadsTo => Formula::LeadsTo(
                Box::new(child(left, false)?),
                Box::new(child(right, false)?),
            ),
            O::Equivalent => Formula::And(vec![
                implies(child(left, false)?, child(right, false)?),
                implies(child(right, false)?, child(left, false)?),
            ]),
            _ => return Err(self.unsupported(owner, span).into()),
        })
    }

    fn configured_string_equality(
        &self,
        owner: DeclarationId,
        condition: &Expr<'_>,
    ) -> Option<bool> {
        let E::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if operator.kind != O::Equal {
            return None;
        }
        let executable = self.model.executable();
        let (identifier, name, other) = match (&left.kind, &right.kind) {
            (E::Identifier(name) | E::GlobalRead { name, .. }, _) => (left, *name, right),
            (_, E::Identifier(name) | E::GlobalRead { name, .. }) => (right, *name, left),
            _ => return None,
        };
        let text = match &other.kind {
            E::String(text) => text.as_ref(),
            E::ConstSlot { slot, .. } => executable.const_slots.get(*slot)?.as_str()?,
            _ => return None,
        };
        let id = executable.reference_at(owner, identifier.span)?;
        if executable.program().declaration(id).kind != DeclarationKind::Constant
            || executable.evaluator_name(id) != name
        {
            return None;
        }
        // Literal bindings can also be inherited through replacements. Require
        // an unambiguous direct assignment to the referenced declaration.
        let mut assignments = self
            .model
            .assignments()
            .iter()
            .filter(|assignment| assignment.declaration == Some(id));
        if !matches!(&assignments.next()?.entry.value, ConstantValue::Literal(_))
            || assignments.next().is_some()
        {
            return None;
        }
        // Native string equality compares contents with either text ordering.
        Some(self.model.literal(id)?.as_str()? == text)
    }

    fn scoped_formula(
        &mut self,
        owner: DeclarationId,
        expression: &'a Expr<'p>,
        scope: &Scopes<'a, 'p>,
        next: usize,
        spec_conjunct: bool,
    ) -> Result<Formula> {
        Ok(match &expression.kind {
            E::Quantifier {
                kind: kind @ (QuantifierKind::ForAll | QuantifierKind::Exists),
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                self.quantifier_formula(owner, (*kind, bounds, body), scope, next, spec_conjunct)?
            }
            E::Let { definitions, body } => {
                let scope = Scopes {
                    level: self.analyzer.enter_let(owner, definitions, &scope.level)?,
                    values: scope.values.with_definitions(definitions),
                };
                self.formula(owner, body, &scope, next, spec_conjunct)?
            }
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
            } => self.call_formula(owner, name, expression, scope, next, spec_conjunct)?,
            E::Fairness {
                kind,
                subscript,
                action,
            } => {
                let fairness =
                    self.fairness(owner, expression.span, *kind, action, subscript, scope);
                if spec_conjunct {
                    self.output.fairness.push(fairness);
                    Formula::True
                } else {
                    self.fairness_formula(fairness)
                }
            }
            _ => return Err(self.unsupported(owner, expression.span).into()),
        })
    }

    fn quantifier_formula(
        &mut self,
        owner: DeclarationId,
        (kind, bounds, body): (QuantifierKind, &'a [Bound<'p>], &'a Expr<'p>),
        scope: &Scopes<'a, 'p>,
        next: usize,
        spec_conjunct: bool,
    ) -> Result<Formula> {
        let (level, instances) = self.bind(owner, bounds, scope)?;
        let conjunct = spec_conjunct && kind == QuantifierKind::ForAll;
        let operands = instances
            .into_iter()
            .map(|values| {
                self.formula(
                    owner,
                    body,
                    &Scopes {
                        level: level.clone(),
                        values,
                    },
                    next,
                    conjunct,
                )
            })
            .collect::<Result<_>>()?;
        Ok(if kind == QuantifierKind::ForAll {
            Formula::And(operands)
        } else {
            Formula::Or(operands)
        })
    }

    fn call_formula(
        &mut self,
        owner: DeclarationId,
        name: &str,
        expression: &'a Expr<'p>,
        scope: &Scopes<'a, 'p>,
        depth: usize,
        spec_conjunct: bool,
    ) -> Result<Formula> {
        let arguments = match &expression.kind {
            E::Call { arguments, .. } | E::GlobalCall { arguments, .. } => arguments.as_slice(),
            _ => &[],
        };
        let Some((callee, level)) =
            self.analyzer
                .expansion_scope(owner, name, arguments, &scope.level)?
        else {
            return Err(self.unsupported(owner, expression.span).into());
        };
        let expanded = self.expand(owner, name, arguments, expression.span, scope)?;
        self.formula(
            callee,
            expanded.expression,
            &Scopes {
                level,
                values: expanded.scope,
            },
            depth,
            spec_conjunct,
        )
    }

    fn bind(
        &mut self,
        owner: DeclarationId,
        bounds: &'a [Bound<'p>],
        scope: &Scopes<'a, 'p>,
    ) -> Result<(Scope<'a, 'p>, Vec<LexicalScope<'a, 'p>>)> {
        for bound in bounds {
            let level = self.analyzer.measure(owner, &bound.domain, &scope.level)?;
            self.analyzer.require(
                owner,
                bound.domain.span,
                level,
                Level::Constant,
                "a temporal quantifier domain",
            )?;
        }
        let (level, _) = self.analyzer.enter_bounds(owner, bounds, &scope.level)?;
        let span = bounds[0].domain.span;
        let instances = self
            .evaluator
            .binding_instances(
                bounds,
                &scope.values,
                self.model.environment(),
                span,
                self.remaining,
            )
            .map_err(|error| {
                let location = bounds
                    .iter()
                    .find(|bound| {
                        bound.span.start.offset <= error.span.start.offset
                            && error.span.end.offset <= bound.span.end.offset
                    })
                    .map_or(span, |_| error.span);
                Box::new(self.analyzer.error(
                    owner,
                    location,
                    Kind::Unsupported("temporal quantifier domain"),
                    format!("cannot enumerate the finite temporal quantifier domain: {error}"),
                ))
            })?;
        Ok((level, instances))
    }

    fn expand(
        &mut self,
        owner: DeclarationId,
        name: &str,
        arguments: &'a [Expr<'p>],
        span: Span,
        scope: &Scopes<'a, 'p>,
    ) -> Result<ScopedExpression<'a, 'p>> {
        let context = Context::new(self.model.environment(), &self.empty);
        self.evaluator
            .expand_call(name, arguments, span, context, &scope.values)
            .map_err(|error| {
                Box::new(self.analyzer.error(
                    owner,
                    span,
                    Kind::Unsupported("temporal capture"),
                    format!("cannot capture temporal operator actuals: {error}"),
                ))
            })?
            .ok_or_else(|| self.unsupported(owner, span).into())
    }

    fn fairness(
        &mut self,
        owner: DeclarationId,
        span: Span,
        kind: FairnessKind,
        action: &'a Expr<'p>,
        subscript: &'a Expr<'p>,
        scope: &Scopes<'a, 'p>,
    ) -> Fairness {
        let id = ActionId(self.output.fairness_inputs.len() as u64);
        self.output.fairness_inputs.push(FairnessInput {
            id,
            kind,
            span,
            action: source(owner, action, scope),
            subscript,
        });
        match kind {
            FairnessKind::Weak => Fairness::Weak(id),
            FairnessKind::Strong => Fairness::Strong(id),
        }
    }

    fn fairness_formula(&mut self, fairness: Fairness) -> Formula {
        let id = match fairness {
            Fairness::Weak(id) | Fairness::Strong(id) => id,
        };
        let enabled = self.state_atom(StateInput::Enabled(id));
        let taken = self.edge_atom(EdgeInput::Taken(id));
        let infinitely_often =
            |formula| Formula::Always(Box::new(Formula::Eventually(Box::new(formula))));
        match fairness {
            // GF(!enabled) or GF(taken) is GF(!enabled or taken). Keep one
            // recurrence so the tableau can use either event at each position.
            Fairness::Weak(_) => {
                infinitely_often(Formula::Or(vec![Formula::Not(Box::new(enabled)), taken]))
            }
            Fairness::Strong(_) => implies(infinitely_often(enabled), infinitely_often(taken)),
        }
    }

    fn state_atom(&mut self, input: StateInput<'a, 'p>) -> Formula {
        let id = StateAtomId(self.output.state_atoms.len() as u64);
        self.output.state_atoms.push(StateAtom { id, input });
        Formula::State(id)
    }

    fn edge_atom(&mut self, input: EdgeInput<'a, 'p>) -> Formula {
        let id = EdgeAtomId(self.output.edge_atoms.len() as u64);
        self.output.edge_atoms.push(EdgeAtom { id, input });
        Formula::Edge(id)
    }

    fn unsupported(&self, owner: DeclarationId, span: Span) -> Diagnostic {
        self.analyzer.error(
            owner,
            span,
            Kind::Unsupported("temporal expression"),
            "the temporal expression cannot be lowered to a finite formula",
        )
    }

    fn charge(&mut self, owner: DeclarationId, span: Span, depth: usize) -> Result<()> {
        if depth >= MAX_DEPTH || self.remaining == 0 {
            return Err(Box::new(self.analyzer.error(
                owner,
                span,
                Kind::Unsupported("temporal expansion limit"),
                "temporal source expansion exceeded its depth or work limit",
            )));
        }
        self.remaining -= 1;
        Ok(())
    }
}

fn implies(premise: Formula, conclusion: Formula) -> Formula {
    Formula::Implies(Box::new(premise), Box::new(conclusion))
}

fn source<'a, 'p>(
    owner: DeclarationId,
    expression: &'a Expr<'p>,
    scope: &Scopes<'a, 'p>,
) -> SourceExpression<'a, 'p> {
    SourceExpression {
        owner,
        term: ScopedExpression {
            expression,
            scope: scope.values.clone(),
        },
    }
}
