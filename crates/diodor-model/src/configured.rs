use std::collections::{BTreeMap, BTreeSet};

use diodor_config::{Behavior, Config, Constant, ConstantValue, Directive, Keyword, Literal, Name};
use diodor_eval::{
    Context, Environment, ErrorKind, EvalError, Evaluator, LexicalFrame, OperatorClosure,
    ValueFrame,
};
use diodor_syntax::{Bound, Expr, ExprKind, FairnessKind, LocalDefinition};
use diodor_values::{Kind as ValueKind, Value, ValueError};

use crate::{
    BindError, Declaration, DeclarationId, DeclarationKind, DiagnosticKind as Kind, Executable,
    level::{Analyzer, Scope},
};

pub use crate::level::Level;

#[derive(Clone, Debug)]
pub(crate) enum Binding {
    /// A direct source or builtin identity, after resolving replacement chains.
    Source(DeclarationId),
    Literal(Value),
}

/// A checked program bound to one TLC configuration.
#[derive(Debug)]
pub struct Model<'a, 'program, 'ast, 'src> {
    executable: &'a Executable<'program, 'ast, 'src>,
    pub(crate) bindings: Vec<Binding>,
    environment: Environment<'a, 'program>,
    variables: Vec<DeclarationId>,
    constants: ValueFrame,
    assignments: Vec<ConfiguredAssignment<'a>>,
    selections: ModelSelections<'a, 'program>,
}

/// Publicly exposed configuration selections of a bound [`Model`].
#[derive(Debug)]
pub struct ModelSelections<'a, 'program> {
    /// Selected behavior and its factored initial, next, and temporal terms.
    pub behavior: ModelBehavior<'a, 'program>,
    /// Source assumptions in declaration order.
    pub assumptions: Vec<Term<'a, 'program>>,
    /// State constraints in configuration order.
    pub constraints: Vec<Selection<'a, 'program>>,
    /// Action constraints in configuration order.
    pub action_constraints: Vec<Selection<'a, 'program>>,
    /// Invariants in configuration order.
    pub invariants: Vec<Selection<'a, 'program>>,
    /// Properties in configuration order, with their factored checks.
    pub properties: Vec<Property<'a, 'program>>,
    /// Selected constant expression defining the symmetry permutations.
    pub symmetry: Option<Selection<'a, 'program>>,
    /// Selected state projection for visited identity and fingerprints.
    pub view: Option<Selection<'a, 'program>>,
    /// Selected trace-formatting alias operator (`ALIAS`).
    pub alias: Option<Selection<'a, 'program>>,
    /// Selected postcondition operator (`POSTCONDITION`).
    pub postcondition: Option<Selection<'a, 'program>>,
    /// TLC defaults to checking deadlock when the option is absent.
    pub check_deadlock: bool,
    /// Explicit deadlock setting and its source span, if configured.
    pub configured_deadlock: Option<diodor_config::Spanned<bool>>,
}

impl<'a, 'program> std::ops::Deref for Model<'a, 'program, '_, '_> {
    type Target = ModelSelections<'a, 'program>;

    fn deref(&self) -> &Self::Target {
        &self.selections
    }
}

impl std::ops::DerefMut for Model<'_, '_, '_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.selections
    }
}

/// One accounted-for config entry and its target identity.
#[derive(Clone, Copy, Debug)]
pub struct ConfiguredAssignment<'config> {
    /// Original entry with its spelling and location.
    pub entry: &'config Constant,
    /// A standalone config literal has no source target.
    pub declaration: Option<DeclarationId>,
}

/// Configured source of the behavior.
#[derive(Debug)]
pub enum BehaviorSelection<'a, 'src> {
    /// A separately configured initial predicate and next relation.
    InitNext {
        /// Selection named by `INIT`.
        init: Selection<'a, 'src>,
        /// Selection named by `NEXT`.
        next: Selection<'a, 'src>,
    },
    /// Selection named by `SPECIFICATION`.
    Specification(Selection<'a, 'src>),
    /// No `SPECIFICATION` or `INIT`/`NEXT` configured (`ASSUME`/`POSTCONDITION`-only).
    None,
}

/// The selected behavior and its parts used for state search and temporal checking.
#[derive(Debug)]
pub struct ModelBehavior<'a, 'src> {
    /// Original configuration selection.
    pub selected: BehaviorSelection<'a, 'src>,
    /// Initial predicates in factoring order.
    pub initial: Vec<Predicate<'a, 'src>>,
    /// Selected next-state relation.
    pub next: ActionRelation<'a, 'src>,
    /// Ordered temporal conjuncts of `SPECIFICATION`, apart from the selected
    /// next relation. A formula retains connectives we cannot decompose.
    pub temporal: Vec<TemporalConjunct<'a, 'src>>,
}

/// An action predicate and its optional stuttering subscript.
#[derive(Clone, Debug)]
pub struct ActionRelation<'a, 'src> {
    /// Predicate evaluated over the current and successor frames.
    pub action: Predicate<'a, 'src>,
    /// Expression that defines stuttering for a subscripted action.
    pub subscript: Option<Term<'a, 'src>>,
}

/// A checked expression and the lexical frames between the selected
/// declaration and this expression, in outermost-first order.
#[derive(Clone, Debug)]
pub struct Term<'a, 'src> {
    /// Declaration containing the expression.
    pub owner: DeclarationId,
    /// Lowered expression with its source span.
    pub expression: &'a Expr<'src>,
    /// Lexical frames to enter, outermost first.
    pub captures: Vec<Capture<'a, 'src>>,
}

/// A lexical frame retained when factoring a source expression.
#[derive(Clone, Debug)]
pub enum Capture<'a, 'src> {
    /// Bind the variables of a bounded universal quantifier.
    ForAll {
        /// Declaration containing the quantifier.
        owner: DeclarationId,
        /// Binding patterns and domains in source order.
        bounds: &'a [Bound<'src>],
    },
    /// Enter the local definitions of a `LET` expression.
    Let {
        /// Declaration containing the local definitions.
        owner: DeclarationId,
        /// Definitions in source order.
        definitions: &'a [LocalDefinition<'src>],
    },
    /// Actuals retain their caller's scope and are lazy, including under prime.
    Call {
        /// Declaration containing the call.
        caller: DeclarationId,
        /// Effective source declaration being called.
        callee: DeclarationId,
        /// Unevaluated actual arguments in call order.
        arguments: &'a [Expr<'src>],
    },
}

/// Configured predicate input.
#[derive(Clone, Debug)]
pub enum Predicate<'a, 'src> {
    /// A lowered source expression.
    Expression(Term<'a, 'src>),
    /// A value supplied by configuration.
    Literal(Value),
}

/// A configured name resolved to its declaration and effective predicate.
#[derive(Clone, Debug)]
pub struct Selection<'a, 'src> {
    /// The original configuration name and span, including when overridden.
    pub configured_name: &'a Name,
    /// The declaration named by the configuration.
    pub declaration: DeclarationId,
    /// Computed level after applying configuration bindings.
    pub level: Level,
    /// Effective input to evaluation after applying configuration bindings.
    pub predicate: Predicate<'a, 'src>,
}

/// A temporal conjunct left after factoring the behavior.
#[derive(Clone, Debug)]
pub enum TemporalConjunct<'a, 'src> {
    /// A recognized weak or strong fairness condition.
    Fairness(Fairness<'a, 'src>),
    /// A formula retained for temporal compilation.
    Formula(Term<'a, 'src>),
}

/// A factored source fairness condition.
#[derive(Clone, Debug)]
pub struct Fairness<'a, 'src> {
    /// Weak or strong fairness.
    pub kind: FairnessKind,
    /// The complete fairness expression and its lexical captures.
    pub formula: Term<'a, 'src>,
    /// Action used to determine enabledness and whether an edge takes it.
    pub action: Term<'a, 'src>,
    /// Expression whose change distinguishes action steps from stuttering.
    pub subscript: Term<'a, 'src>,
}

/// A configured property and the checks derived from it.
#[derive(Debug)]
pub struct Property<'a, 'src> {
    /// Original property selection.
    pub selected: Selection<'a, 'src>,
    /// Checks in factoring order.
    pub constituents: Vec<PropertyCheck<'a, 'src>>,
}

/// How to check one constituent of a configured property.
#[derive(Clone, Debug)]
pub enum PropertyCheck<'a, 'src> {
    /// Evaluate before state generation. False is a constant property violation.
    Constant(Predicate<'a, 'src>),
    /// An unboxed state predicate on initial states.
    Initial(Predicate<'a, 'src>),
    /// A boxed state predicate on every reached state.
    Invariant(Term<'a, 'src>),
    /// A boxed subscripted action on state pairs, including its stuttering rule.
    Action(ActionRelation<'a, 'src>),
    /// A formula requiring temporal compilation.
    Temporal(Term<'a, 'src>),
}

/// First violation or evaluation failure during constant checks.
#[derive(Debug)]
pub struct ConstantCheckError {
    /// Source assumption or configured property location.
    pub site: crate::Location,
    /// Cause of the failure.
    pub kind: ConstantCheckErrorKind,
}

/// Outcomes that prevent constant checks from succeeding.
#[derive(Debug)]
#[non_exhaustive]
pub enum ConstantCheckErrorKind {
    /// A source assumption evaluated to false.
    FalseAssumption,
    /// A constant property constituent evaluated to false.
    PropertyViolation {
        /// Name as written in the configuration.
        name: String,
    },
    /// Evaluation failed or returned a non-Boolean source value.
    Evaluation(Box<EvalError>),
    /// A configured literal used as a predicate was non-Boolean.
    NonBooleanLiteral,
    /// The constant check requires unavailable lexical bindings.
    CapturedExpression,
}

impl std::fmt::Display for ConstantCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            ConstantCheckErrorKind::FalseAssumption => f.write_str("ASSUME evaluated to FALSE"),
            ConstantCheckErrorKind::PropertyViolation { name } => {
                write!(f, "constant property {name:?} evaluated to FALSE")
            }
            ConstantCheckErrorKind::Evaluation(error) => error.fmt(f),
            ConstantCheckErrorKind::NonBooleanLiteral => f.write_str("expected a Boolean literal"),
            ConstantCheckErrorKind::CapturedExpression => {
                f.write_str("constant property requires captured lexical bindings")
            }
        }
    }
}

impl std::error::Error for ConstantCheckError {}

/// A failure during constant folding or configuration validation.
#[derive(Debug)]
#[non_exhaustive]
pub enum StartupError {
    /// Evaluating a definition could change native startup order.
    Unsupported {
        /// Module containing the startup definition.
        module: String,
        /// Name of the startup definition.
        name: String,
        /// Why native execution could not be established.
        reason: StartupOrderError,
    },
    /// TLC's `VIEW` lookup found a cached value instead of an operator.
    ConstantView {
        /// The name selected in the configuration.
        name: String,
        /// Module containing the selected declaration.
        module: String,
    },
    /// TLC's behavior lookup found a value instead of a definition.
    ConstantBehavior {
        /// Initial predicate or next-state action.
        keyword: Keyword,
        /// The name selected in the configuration.
        name: String,
    },
    /// The runtime could not assign a token to the first action's name.
    ActionName(ValueError),
}

/// Reason an observable startup definition could not be replayed.
#[derive(Debug)]
#[non_exhaustive]
pub enum StartupOrderError {
    /// A configured replacement can be evaluated before the usual definition pass.
    Replacement,
    /// Computational level analysis could not establish whether TLC evaluates it.
    Level(Box<crate::Diagnostic>),
    /// The expression computes a constant, but TLC can see state references
    /// in arguments or local definitions that are discarded by the evaluator.
    StateReference,
    /// Evaluation reached an unsupported operation or exhausted a resource.
    Evaluation(Box<EvalError>),
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ActionName(error) => write!(f, "first action token: {error}"),
            Self::ConstantView { name, module } => {
                write!(
                    f,
                    "startup definition {module}!{name}: VIEW became a constant"
                )
            }
            Self::ConstantBehavior { keyword, name } => {
                let role = if *keyword == Keyword::Init {
                    "initial predicate"
                } else {
                    "next state action"
                };
                write!(f, "The {role} {name} cannot be a constant.")
            }
            Self::Unsupported {
                module,
                name,
                reason,
            } => {
                write!(f, "startup definition {module}!{name}: ")?;
                match reason {
                    StartupOrderError::Replacement => f.write_str(
                        "configured replacement has unresolved evaluation order or effects",
                    ),
                    StartupOrderError::Level(error) => {
                        write!(f, "could not establish level: {error}")
                    }
                    StartupOrderError::StateReference => {
                        f.write_str("state reference makes native startup eligibility uncertain")
                    }
                    StartupOrderError::Evaluation(error) => error.fmt(f),
                }
            }
        }
    }
}

impl std::error::Error for StartupError {}

#[derive(Default)]
struct StartupRequirements {
    constructs: bool,
    effects: bool,
    state_reference: bool,
}

impl<'a, 'p, 'ast, 'src> Model<'a, 'p, 'ast, 'src> {
    /// The executable whose declarations and lowered bodies the model uses.
    #[must_use]
    pub const fn executable(&self) -> &'a Executable<'p, 'ast, 'src> {
        self.executable
    }

    /// Evaluator registry with configured constants, operators, and variables.
    #[must_use]
    pub const fn environment(&self) -> &Environment<'a, 'p> {
        &self.environment
    }

    /// Fold definitions with the loader's root constant declaration order.
    /// Returns whether output from the folds requires a single native worker.
    ///
    /// # Errors
    ///
    /// Returns an error if folding or replacement order cannot be reproduced,
    /// or the selected `INIT`, `NEXT`, or `VIEW` became a value.
    pub fn prepare_startup_in_order(
        &mut self,
        evaluator: &mut Evaluator<'_>,
        constant_order: &[&str],
    ) -> Result<bool, StartupError> {
        let mut serial_effects = false;
        let mut values = BTreeSet::new();
        let program = self.executable.program();
        let mut analyzer = Analyzer::new(self.executable, &self.bindings);
        for module in program.declarations().chunk_by(|a, b| a.module == b.module) {
            if let Some(first) = module.first()
                && !program.in_root_extends(first.module)
            {
                continue;
            }
            let constants = self.startup_constants(module, constant_order)?;
            let operators = module
                .iter()
                .filter(|decl| decl.kind != DeclarationKind::Constant);
            for declaration in constants.into_iter().chain(operators) {
                let effects_before = evaluator.effects().len();
                let Some((target, value)) =
                    self.fold_startup_definition(declaration, &mut analyzer, evaluator)?
                else {
                    continue;
                };
                // WorkerValue can re-evaluate effectful integer and string results
                // per worker. Keep those folds on the serial execution path.
                serial_effects |= matches!(value.kind(), ValueKind::Int | ValueKind::String)
                    && evaluator.effects().len() != effects_before;
                self.environment
                    .cache_value(program.declaration(target).key.clone(), value);
                // The evaluator sees the value through the target. Configuration
                // retains the alias definition, and the declared-constant pass
                // also leaves the target's configuration entry as a definition.
                if declaration.kind != DeclarationKind::Constant {
                    values.insert(target);
                }
            }
        }
        drop(analyzer);
        self.validate_startup_configuration(&values)?;
        self.cache_pure_constant_definitions(evaluator.native());
        Ok(serial_effects)
    }

    fn cache_pure_constant_definitions(&mut self, native: diodor_values::Native<'_>) {
        const PURE_FOLD_WORK_LIMIT: usize = 4096;

        let program = self.executable.program();
        let empty = ValueFrame::new();
        let mut analyzer = Analyzer::new(self.executable, &self.bindings);
        let mut cached = Vec::new();
        for declaration in program.declarations() {
            let id = declaration.id;
            if declaration.kind != DeclarationKind::Operator
                || declaration.arity != 0
                || self.effective_declaration(id) != Some(id)
                || self.cached_definition(id).is_some()
                || self.startup_selects(id)
            {
                continue;
            }
            let requirements = self.startup_requirements(id);
            if requirements.effects || requirements.constructs || requirements.state_reference {
                continue;
            }
            if analyzer.definition(id).ok() != Some(Level::Constant) {
                continue;
            }
            let Some(body) = self.executable.body(id) else {
                continue;
            };
            let mut folder = Evaluator::new(native).with_work_limit(PURE_FOLD_WORK_LIMIT);
            let context = Context::new(&self.environment, &empty);
            if let Ok(value) = folder.evaluate(body, context)
                && folder.effects().is_empty()
            {
                cached.push((declaration.key.clone(), value));
            }
        }
        drop(analyzer);
        for (key, value) in cached {
            self.environment.cache_value(key, value);
        }
    }

    fn startup_constants<'module>(
        &self,
        module: &'module [Declaration<'ast, 'src>],
        constant_order: &[&str],
    ) -> Result<Vec<&'module Declaration<'ast, 'src>>, StartupError> {
        // FastTool walks declared constants in SANY context order, then
        // walks operators in source order.
        let mut constants: Vec<_> = module
            .iter()
            .filter(|decl| {
                decl.kind == DeclarationKind::Constant
                    && self.effective_declaration(decl.id).is_some()
            })
            .collect();
        if constants.len() > 1 {
            let rank = |declaration: &Declaration<'_, '_>| {
                constant_order
                    .iter()
                    .position(|&name| declaration.name == Some(name))
            };
            if let Some(declaration) = constants.iter().find(|decl| rank(decl).is_none()) {
                return Err(StartupError::Unsupported {
                    module: declaration.module.into(),
                    name: declaration.name.unwrap_or_default().into(),
                    reason: StartupOrderError::Replacement,
                });
            }
            constants.sort_unstable_by_key(|decl| rank(decl));
        }
        Ok(constants)
    }

    fn startup_fold_target(&self, declaration: &Declaration<'ast, 'src>) -> Option<DeclarationId> {
        let id = declaration.id;
        if self
            .postcondition
            .as_ref()
            .is_some_and(|post| post.declaration == id)
        {
            return None;
        }
        if !matches!(
            declaration.kind,
            DeclarationKind::Operator | DeclarationKind::Constant | DeclarationKind::Standard
        ) || declaration.arity != 0
        {
            return None;
        }
        let target = self.effective_declaration(id)?;
        if target == id && self.cached_definition(id).is_some() {
            return None;
        }
        Some(target)
    }

    fn fold_startup_definition(
        &self,
        declaration: &Declaration<'ast, 'src>,
        analyzer: &mut Analyzer<'_, 'a, 'p, 'ast, 'src>,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<Option<(DeclarationId, Value)>, StartupError> {
        let id = declaration.id;
        let Some(target) = self.startup_fold_target(declaration) else {
            return Ok(None);
        };
        let requirements = self.startup_requirements(target);
        let observable = requirements.constructs || requirements.effects;
        let replacement = target != id && self.is_direct_startup_replacement(id, target);
        let body = self.executable.body(target);
        let selected = self.startup_selects(id)
            && body.is_some_and(|body| !startup_literal(body, &self.executable.const_slots));
        // Preserve ordinary lazy evaluation when neither token/effect order
        // nor the configured selector's lookup can observe the installation.
        let selected_target = replacement && self.startup_selects(target);
        if !(observable || selected || selected_target) {
            return Ok(None);
        }
        let unsupported = |reason| StartupError::Unsupported {
            module: declaration.module.into(),
            name: declaration.name.unwrap_or_default().into(),
            reason,
        };
        if analyzer
            .definition(id)
            .map_err(|error| unsupported(StartupOrderError::Level(error)))?
            != Level::Constant
        {
            return Ok(None);
        }
        if target != id && !replacement {
            return Err(unsupported(StartupOrderError::Replacement));
        }
        // TLC's startup level bound visits even unused LET definitions.
        if requirements.state_reference {
            return Err(unsupported(StartupOrderError::StateReference));
        }
        let Some(body) = body else {
            return Ok(None);
        };
        match self.evaluate_startup_body(evaluator, body, requirements.effects) {
            Ok(value) => Ok(Some((target, value))),
            // A failed ordinary operator fold leaves the definition available
            // for evaluation at its eventual use site.
            Err(error)
                if declaration.kind != DeclarationKind::Constant
                    && startup_evaluation_failed(&error) =>
            {
                Ok(None)
            }
            Err(error) => Err(unsupported(StartupOrderError::Evaluation(Box::new(error)))),
        }
    }

    fn evaluate_startup_body(
        &self,
        evaluator: &mut Evaluator<'_>,
        body: &'a Expr<'p>,
        effectful: bool,
    ) -> Result<Value, EvalError> {
        let empty = ValueFrame::new();
        let context = Context::new(&self.environment, &empty);
        let value = if effectful {
            evaluator.evaluate_startup(body, context)
        } else {
            evaluator.evaluate_startup_tokens(body, context)
        }?;
        evaluator.normalize_value(&value, body.span)
    }

    fn is_direct_startup_replacement(&self, id: DeclarationId, target: DeclarationId) -> bool {
        let program = self.executable.program();
        let target = program.declaration(target);
        target.kind == DeclarationKind::Operator
            && target.module == program.root()
            && target.module == program.declaration(id).module
            && self.assignments.iter().rev().any(|assignment| {
                assignment.declaration == Some(id)
                    && assignment.entry.module.is_none()
                    && matches!(&assignment.entry.value, ConstantValue::Replacement(name)
                        if Some(name.value.as_str()) == target.name)
            })
    }

    fn startup_selects(&self, id: DeclarationId) -> bool {
        self.view
            .as_ref()
            .is_some_and(|view| view.declaration == id)
            || matches!(&self.behavior.selected, BehaviorSelection::InitNext { init, next }
                if init.declaration == id || next.declaration == id)
    }

    fn validate_startup_configuration(
        &self,
        values: &BTreeSet<DeclarationId>,
    ) -> Result<(), StartupError> {
        let is_value = |id| self.literal(id).is_some() || values.contains(&id);
        if let BehaviorSelection::InitNext { init, next } = &self.behavior.selected {
            for (keyword, selection) in [(Keyword::Init, init), (Keyword::Next, next)] {
                if is_value(selection.declaration) {
                    return Err(StartupError::ConstantBehavior {
                        keyword,
                        name: selection.configured_name.value.clone(),
                    });
                }
            }
        }
        if let Some(view) = &self.view
            && is_value(view.declaration)
        {
            return Err(StartupError::ConstantView {
                name: view.configured_name.value.clone(),
                module: self
                    .executable
                    .program()
                    .declaration(view.declaration)
                    .module
                    .into(),
            });
        }
        Ok(())
    }

    /// Determine whether speculative Next evaluation could construct strings.
    #[must_use]
    pub fn uses_runtime_strings(&self) -> bool {
        self.executable.references().any(|reference| {
            self.effective_declaration(reference.target)
                .is_some_and(|id| constructs_string(self.executable.program().declaration(id)))
        })
    }

    fn startup_requirements(&self, id: DeclarationId) -> StartupRequirements {
        let mut pending = vec![id];
        let mut seen = BTreeSet::new();
        let mut requirements = StartupRequirements::default();
        while let Some(id) = pending.pop() {
            let Some(id) = self.effective_declaration(id) else {
                continue;
            };
            if seen.insert(id) {
                let declaration = self.executable.program().declaration(id);
                requirements.constructs |= constructs_string(declaration);
                requirements.state_reference |= declaration.kind == DeclarationKind::Variable;
                // Print and PrintT emit directly. Tool state, unsupported
                // conversions and higher-order overrides must fail if reached.
                requirements.effects |= declaration.kind == DeclarationKind::Standard
                    && declaration.module == "TLC"
                    && matches!(
                        declaration.name,
                        Some(
                            "Print"
                                | "PrintT"
                                | "Assert"
                                | "TLCSet"
                                | "JavaTime"
                                | "RandomElement"
                                | "ToString"
                                | "SortSeq"
                                | "Any"
                        )
                    );
                pending.extend(self.executable.dependencies[id.0].iter().copied());
            }
        }
        requirements
    }

    /// State vector in source declaration order, dependency modules first.
    pub fn variables(&self) -> impl ExactSizeIterator<Item = &Declaration<'ast, 'src>> {
        self.variables
            .iter()
            .map(|&id| self.executable.program.declaration(id))
    }

    /// Configured literal values visible in the root, keyed by source spelling.
    #[must_use]
    pub const fn constants(&self) -> &ValueFrame {
        &self.constants
    }

    /// Config assignments in file order, including standalone model values.
    #[must_use]
    pub fn assignments(&self) -> &[ConfiguredAssignment<'a>] {
        &self.assignments
    }

    /// Configured literal for a declaration in this model's program, if any.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn literal(&self, id: DeclarationId) -> Option<&Value> {
        match &self.bindings[id.0] {
            Binding::Literal(value) => Some(value),
            Binding::Source(_) => None,
        }
    }

    /// Effective declaration after substitutions, or `None` for a configured literal.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn effective_declaration(&self, id: DeclarationId) -> Option<DeclarationId> {
        match self.bindings[id.0] {
            Binding::Source(target) => Some(target),
            Binding::Literal(_) => None,
        }
    }

    /// Level of an expression evaluated directly in the configured environment.
    /// Factored terms with captures need their lexical frames reconstructed first.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic if the term has captures or level analysis fails.
    ///
    /// # Panics
    ///
    /// May panic if the term refers to a declaration ID outside this program.
    pub fn uncaptured_level(&self, term: &Term<'_, 'p>) -> Result<Level, Box<crate::Diagnostic>> {
        let mut analyzer = Analyzer::new(self.executable, &self.bindings);
        if !term.captures.is_empty() {
            return Err(Box::new(analyzer.error(
                term.owner,
                term.expression.span,
                Kind::Unsupported("captured expression level"),
                "the expression requires captured lexical bindings",
            )));
        }
        analyzer.measure(term.owner, term.expression, &Scope::default())
    }

    /// Configured evaluator closure for a declaration in this model's program.
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn operator(&self, id: DeclarationId) -> Option<&OperatorClosure<'a, 'p>> {
        self.environment
            .operator(self.executable.evaluator_name(id))
    }

    /// Standard references whose names bound successfully but lack a native
    /// evaluator closure. This also reports uses in unselected definitions.
    pub fn unavailable_standard_references(&self) -> impl Iterator<Item = crate::Reference> + '_ {
        self.executable.references().filter(|reference| {
            let Binding::Source(target) = self.bindings[reference.target.0] else {
                return false;
            };
            let declaration = self.executable.program.declaration(target);
            declaration.kind == DeclarationKind::Standard
                // Symbolic primitive dispatch does not use a closure.
                && declaration.name.is_some_and(|name| name.starts_with(char::is_alphabetic))
                && self.operator(reference.target).is_none()
        })
    }

    /// Evaluate a configured selection on a concrete state or action pair.
    ///
    /// # Errors
    ///
    /// Propagates evaluation failures from the selected expression.
    pub fn invoke(
        &self,
        selection: &Selection<'a, 'p>,
        evaluator: &mut Evaluator<'_>,
        current: &ValueFrame,
        next: Option<&ValueFrame>,
    ) -> Result<Value, EvalError> {
        let mut context = Context::new(&self.environment, current);
        if let Some(next) = next {
            context = context.with_next(next);
        }
        selection.evaluate(evaluator, context)
    }

    /// Evaluate a factored predicate with its configured and lexical scope.
    ///
    /// # Errors
    ///
    /// Returns evaluation errors, including non-Boolean results, missing
    /// captured operator bodies, and unsupported factored universal binders.
    ///
    /// # Panics
    ///
    /// Panics if a call capture refers to a callee ID outside this program.
    pub fn test_term(
        &self,
        term: &Term<'_, 'p>,
        evaluator: &mut Evaluator<'_>,
        current: &ValueFrame,
        next: Option<&ValueFrame>,
    ) -> Result<bool, EvalError> {
        if let Some(value) = self.startup_value(term) {
            return expect_boolean(value, term.expression);
        }
        let mut context = Context::new(&self.environment, current);
        if let Some(next) = next {
            context = context.with_next(next);
        }
        if term.captures.is_empty() {
            return evaluator.predicate(term.expression, context);
        }
        let mut frames = Vec::with_capacity(term.captures.len());
        for capture in &term.captures {
            frames.push(match capture {
                Capture::Let { definitions, .. } => LexicalFrame::Let(definitions),
                Capture::Call {
                    callee, arguments, ..
                } => LexicalFrame::Apply {
                    closure: self.body_closure(*callee).ok_or(EvalError {
                        span: term.expression.span,
                        kind: ErrorKind::ExpectedOperator,
                    })?,
                    arguments,
                },
                Capture::ForAll { .. } => {
                    return Err(EvalError {
                        span: term.expression.span,
                        kind: ErrorKind::Unsupported("factored universal binder"),
                    });
                }
            });
        }
        evaluator.predicate_scoped(term.expression, context, frames)
    }

    fn startup_value(&self, term: &Term<'_, 'p>) -> Option<&Value> {
        let body = self.executable.body(term.owner)?;
        (term.captures.is_empty() && std::ptr::eq(body, term.expression))
            .then(|| self.cached_definition(term.owner))
            .flatten()
    }

    fn cached_definition(&self, id: DeclarationId) -> Option<&Value> {
        self.environment
            .constant(self.executable.evaluator_name(id))
    }

    /// Closure for a raw source body. Runtime calls use [`Self::operator`].
    ///
    /// # Panics
    ///
    /// Panics if the ID is outside this program's declaration table.
    #[must_use]
    pub fn body_closure(&self, id: DeclarationId) -> Option<OperatorClosure<'a, 'p>> {
        Some(OperatorClosure::new(
            self.executable.parameters(id)?,
            self.executable.body(id)?,
        ))
    }

    /// Run assumptions and constant property constituents before state search.
    /// The caller supplies the evaluator and its model value ordering.
    ///
    /// # Errors
    ///
    /// Returns the first false or unevaluable assumption, then the first
    /// false or unevaluable constant property constituent if assumptions pass.
    pub fn check_constants(&self, evaluator: &mut Evaluator<'_>) -> Result<(), ConstantCheckError> {
        use ConstantCheckErrorKind::{Evaluation, FalseAssumption, NonBooleanLiteral};
        let empty = ValueFrame::new();
        let context = Context::new(&self.environment, &empty);
        for term in &self.assumptions {
            let site = crate::Location::Source {
                module: self
                    .executable
                    .program
                    .declaration(term.owner)
                    .module
                    .into(),
                span: term.expression.span,
            };
            let requirements = self.startup_requirements(term.owner);
            let result = if !matches!(self.behavior.selected, BehaviorSelection::None)
                && (requirements.constructs || requirements.effects)
            {
                let value = if requirements.effects {
                    evaluator.evaluate_startup(term.expression, context)
                } else {
                    evaluator.evaluate_startup_tokens(term.expression, context)
                };
                value.and_then(|value| expect_boolean(&value, term.expression))
            } else {
                evaluator.predicate(term.expression, context)
            };
            match result {
                Ok(true) => {}
                Ok(false) => {
                    return Err(ConstantCheckError {
                        site,
                        kind: FalseAssumption,
                    });
                }
                Err(error) => {
                    return Err(ConstantCheckError {
                        site,
                        kind: Evaluation(Box::new(error)),
                    });
                }
            }
        }
        for property in &self.properties {
            let name = property.selected.configured_name;
            if property.selected.level == Level::Constant
                && let Predicate::Expression(term) = &property.selected.predicate
                && let Some(value) = self.cached_definition(term.owner)
            {
                let result = expect_boolean(value, term.expression)
                    .map_err(|error| Evaluation(Box::new(error)));
                constant_property_result(name, result)?;
                continue;
            }
            for check in &property.constituents {
                let PropertyCheck::Constant(predicate) = check else {
                    continue;
                };
                let result = match predicate {
                    Predicate::Literal(value) => value.as_bool().ok_or(NonBooleanLiteral),
                    Predicate::Expression(term) => self
                        .test_term(term, evaluator, &empty, None)
                        .map_err(|error| Evaluation(Box::new(error))),
                };
                constant_property_result(name, result)?;
            }
        }
        Ok(())
    }
}

fn constant_property_result(
    name: &Name,
    result: Result<bool, ConstantCheckErrorKind>,
) -> Result<(), ConstantCheckError> {
    let kind = match result {
        Ok(true) => return Ok(()),
        Ok(false) => ConstantCheckErrorKind::PropertyViolation {
            name: name.value.clone(),
        },
        Err(kind) => kind,
    };
    Err(ConstantCheckError {
        site: crate::Location::Config(name.span),
        kind,
    })
}

fn expect_boolean(value: &Value, expression: &Expr<'_>) -> Result<bool, EvalError> {
    value.as_bool().ok_or_else(|| EvalError {
        span: expression.span,
        kind: ErrorKind::Type {
            expected: ValueKind::Bool,
            actual: value.kind(),
        },
    })
}

fn startup_literal(mut body: &Expr<'_>, const_slots: &[Value]) -> bool {
    while let ExprKind::Group(inner) = &body.kind {
        body = inner;
    }
    // TLC installs these literal nodes before startup visits operator bodies.
    match body.kind {
        ExprKind::Int(_) | ExprKind::Integer(_) | ExprKind::String(_) => true,
        ExprKind::ConstSlot { slot, .. } => const_slots
            .get(slot)
            .is_some_and(|value| value.kind() == diodor_values::Kind::String),
        _ => false,
    }
}

const fn startup_evaluation_failed(error: &EvalError) -> bool {
    matches!(
        error.kind,
        ErrorKind::AssertionFailed(_)
            | ErrorKind::Arithmetic(_)
            | ErrorKind::Type { .. }
            | ErrorKind::Value(
                ValueError::OutsideDomain { .. }
                    | ValueError::MissingField { .. }
                    | ValueError::NotAFunction { .. }
                    | ValueError::NotARecord { .. }
                    | ValueError::WrongIndexKind { .. }
                    | ValueError::Incompatible { .. }
                    | ValueError::BooleanIntegerOrdering { .. }
            )
            | ErrorKind::EmptyChoice
            | ErrorKind::NoCaseArm
    )
}

fn constructs_string(declaration: &Declaration<'_, '_>) -> bool {
    declaration.kind == DeclarationKind::Standard
        && declaration.module == "Sequences"
        && matches!(
            declaration.name,
            Some(r"\o" | "Append" | "Head" | "Tail" | "SubSeq")
        )
}

impl<'p, 'ast, 'src> Executable<'p, 'ast, 'src> {
    /// Compute the TLA+ level of every declaration in the program using identity
    /// bindings (constants have level [`Level::Constant`], variables [`Level::State`]).
    ///
    /// # Errors
    ///
    /// Returns a [`crate::Diagnostic`] if a declaration body has an invalid level.
    pub fn declaration_levels(&self) -> Result<Vec<Level>, Box<crate::Diagnostic>> {
        let bindings: Vec<Binding> = self
            .program
            .declarations()
            .iter()
            .map(|decl| Binding::Source(decl.id))
            .collect();
        let mut analyzer = Analyzer::new(self, &bindings);
        self.program
            .declarations()
            .iter()
            .map(|decl| match decl.kind {
                DeclarationKind::Constant | DeclarationKind::Standard => Ok(Level::Constant),
                DeclarationKind::Variable => Ok(Level::State),
                DeclarationKind::Operator
                | DeclarationKind::Assumption
                | DeclarationKind::Theorem => analyzer.definition(decl.id),
            })
            .collect()
    }

    /// Bind all configured selectors and substitutions to this checked root.
    ///
    /// # Errors
    ///
    /// Returns the collected diagnostics for invalid constant assignments,
    /// behavior selections, configured checks, or source assumptions.
    pub fn bind<'a>(&'a self, config: &'a Config) -> Result<Model<'a, 'p, 'ast, 'src>, BindError> {
        let mut errors = BindError::default();
        let (assignments, assignment_sources) = assignments(self, config, &mut errors);
        let mut analyzer = Analyzer::new(self, &assignments);
        for declaration in self.program.declarations() {
            let id = declaration.id;
            if declaration.kind == DeclarationKind::Constant
                && declaration.arity == 0
                && let Some(name) = declaration.name
                && let Binding::Source(target) = assignments[id.0]
                && target != id
            {
                let result = analyzer.definition(id);
                if let Some(level) = record(&mut errors, result)
                    && level > Level::Constant
                {
                    source_issue(
                        &mut errors,
                        declaration,
                        Kind::InvalidLevel,
                        format!("constant {name:?} requires a constant-level replacement"),
                    );
                }
            }
        }
        let behavior = bind_behavior(self, config, &assignments, &mut analyzer, &mut errors);
        let directives = bind_directives(self, config, &assignments, &mut analyzer, &mut errors);

        let variables = self
            .program
            .declarations()
            .iter()
            .filter(|decl| {
                decl.kind == DeclarationKind::Variable && self.program.in_root_extends(decl.module)
            })
            .map(|decl| decl.id)
            .collect::<Vec<_>>();
        let assumptions = bind_assumptions(self, &mut analyzer, &mut errors);
        let Some(behavior) = behavior else {
            return Err(errors);
        };
        errors.finish(())?;
        let (environment, constants) = environment(self, &assignments, &variables);
        Ok(Model {
            executable: self,
            bindings: assignments,
            environment,
            variables,
            constants,
            assignments: assignment_sources,
            selections: ModelSelections {
                behavior,
                assumptions,
                constraints: directives.constraints,
                action_constraints: directives.action_constraints,
                invariants: directives.invariants,
                properties: directives.properties,
                symmetry: directives.symmetry,
                view: directives.view,
                alias: directives.alias,
                postcondition: directives.postcondition,
                check_deadlock: directives
                    .configured_deadlock
                    .as_ref()
                    .is_none_or(|value| value.value),
                configured_deadlock: directives.configured_deadlock,
            },
        })
    }
}

fn bind_assumptions<'a, 'p>(
    executable: &'a Executable<'p, '_, '_>,
    analyzer: &mut Analyzer<'_, 'a, 'p, '_, '_>,
    errors: &mut BindError,
) -> Vec<Term<'a, 'p>> {
    let mut assumptions = Vec::new();
    for declaration in executable.program.declarations() {
        if declaration.kind == DeclarationKind::Assumption
            && executable.program.in_root_extends(declaration.module)
            && let Some(term) = term(executable, declaration.id)
        {
            let level = analyzer
                .measure(term.owner, term.expression, &Scope::default())
                .and_then(|level| {
                    analyzer.require(
                        term.owner,
                        term.expression.span,
                        level,
                        Level::Constant,
                        "ASSUME",
                    )
                });
            if record(errors, level).is_some() {
                assumptions.push(term);
            }
        }
    }
    assumptions
}

fn bind_behavior<'bindings, 'a, 'p, 'ast, 'src>(
    executable: &'a Executable<'p, 'ast, 'src>,
    config: &'a Config,
    assignments: &'bindings [Binding],
    analyzer: &mut Analyzer<'bindings, 'a, 'p, 'ast, 'src>,
    errors: &mut BindError,
) -> Option<ModelBehavior<'a, 'p>> {
    match config.behavior() {
        Ok(Behavior::InitNext { init, next }) => {
            let init = select(
                executable,
                analyzer,
                assignments,
                init,
                Level::State,
                "INIT",
            );
            let next = select(
                executable,
                analyzer,
                assignments,
                next,
                Level::Action,
                "NEXT",
            );
            record(errors, init)
                .zip(record(errors, next))
                .map(|(init, next)| ModelBehavior {
                    initial: vec![init.predicate.clone()],
                    next: ActionRelation {
                        action: next.predicate.clone(),
                        subscript: None,
                    },
                    selected: BehaviorSelection::InitNext { init, next },
                    temporal: Vec::new(),
                })
        }
        Ok(Behavior::Specification(name)) => {
            let spec = select(
                executable,
                analyzer,
                assignments,
                name,
                Level::Temporal,
                "SPECIFICATION",
            )
            .and_then(|selection| {
                crate::formula::specification(executable, analyzer, assignments, selection)
            });
            record(errors, spec)
        }
        Err(diagnostic) if diagnostic.kind == diodor_config::ErrorKind::MissingBehavior => {
            Some(ModelBehavior {
                selected: BehaviorSelection::None,
                initial: Vec::new(),
                next: ActionRelation {
                    action: Predicate::Literal(Value::bool(false)),
                    subscript: None,
                },
                temporal: Vec::new(),
            })
        }
        Err(diagnostic) => {
            errors.config(diagnostic.span, Kind::Configuration, diagnostic.to_string());
            None
        }
    }
}

#[derive(Default)]
struct BoundDirectives<'a, 'p> {
    constraints: Vec<Selection<'a, 'p>>,
    action_constraints: Vec<Selection<'a, 'p>>,
    invariants: Vec<Selection<'a, 'p>>,
    properties: Vec<Property<'a, 'p>>,
    symmetry: Option<Selection<'a, 'p>>,
    view: Option<Selection<'a, 'p>>,
    alias: Option<Selection<'a, 'p>>,
    postcondition: Option<Selection<'a, 'p>>,
    configured_deadlock: Option<diodor_config::Spanned<bool>>,
}

fn bind_directives<'bindings, 'a, 'p, 'ast, 'src>(
    executable: &'a Executable<'p, 'ast, 'src>,
    config: &'a Config,
    assignments: &'bindings [Binding],
    analyzer: &mut Analyzer<'bindings, 'a, 'p, 'ast, 'src>,
    errors: &mut BindError,
) -> BoundDirectives<'a, 'p> {
    let mut bound = BoundDirectives::default();
    for declaration in &config.directives {
        let keyword = declaration.keyword;
        let names = match &declaration.body {
            Directive::Names(names) => names.as_slice(),
            Directive::Name(name) => std::slice::from_ref(name),
            Directive::CheckDeadlock(value) => {
                bound.configured_deadlock = Some(value.clone());
                continue;
            }
            Directive::Constants(_) => continue,
        };
        for name in names {
            let mut read = |maximum, role| {
                record(
                    errors,
                    select(executable, analyzer, assignments, name, maximum, role),
                )
            };
            match keyword {
                Keyword::Constraint | Keyword::Constraints => {
                    bound.constraints.extend(read(Level::State, "CONSTRAINT"));
                }
                Keyword::ActionConstraint | Keyword::ActionConstraints => {
                    bound
                        .action_constraints
                        .extend(read(Level::Action, "ACTION_CONSTRAINT"));
                }
                Keyword::Invariant | Keyword::Invariants => {
                    bound.invariants.extend(read(Level::State, "INVARIANT"));
                }
                Keyword::Property | Keyword::Properties => {
                    if let Some(selection) = read(Level::Temporal, "PROPERTY") {
                        let result =
                            crate::formula::property(executable, analyzer, assignments, selection);
                        bound.properties.extend(record(errors, result));
                    }
                }
                Keyword::Symmetry => {
                    if let Some(selection) = read(Level::Constant, "SYMMETRY") {
                        bound.symmetry = Some(selection);
                    }
                }
                Keyword::View => {
                    if let Some(selection) = read(Level::State, "VIEW") {
                        bound.view = Some(selection);
                    }
                }
                Keyword::Alias => {
                    if let Some(selection) = read(Level::Action, "ALIAS") {
                        bound.alias = Some(selection);
                    }
                }
                Keyword::Postcondition => {
                    if let Some(selection) = read(Level::Constant, "POSTCONDITION") {
                        bound.postcondition = Some(selection);
                    }
                }
                Keyword::Type | Keyword::TypeConstraint => {
                    errors.config(
                        name.span,
                        Kind::Unsupported("TYPE/TYPE_CONSTRAINT"),
                        format!("{} requires a type-checking backend", keyword.as_str()),
                    );
                }
                Keyword::Init | Keyword::Next | Keyword::Specification => {}
                Keyword::Constant | Keyword::Constants | Keyword::CheckDeadlock => {
                    errors.config(
                        declaration.span,
                        Kind::Configuration,
                        format!(
                            "{} requires a different directive payload",
                            keyword.as_str()
                        ),
                    );
                    break;
                }
            }
        }
    }
    bound
}

pub(crate) type ResultDiagnostic<T> = Result<T, Box<crate::Diagnostic>>;

fn record<T>(errors: &mut BindError, result: ResultDiagnostic<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(diagnostic) => {
            errors.0.push(*diagnostic);
            None
        }
    }
}

pub(crate) fn term<'a, 'p>(
    executable: &'a Executable<'p, '_, '_>,
    id: DeclarationId,
) -> Option<Term<'a, 'p>> {
    Some(Term {
        owner: id,
        expression: executable.body(id)?,
        captures: Vec::new(),
    })
}

fn select<'a, 'p>(
    executable: &'a Executable<'p, '_, '_>,
    analyzer: &mut Analyzer<'_, 'a, 'p, '_, '_>,
    assignments: &[Binding],
    name: &'a Name,
    maximum: Level,
    role: &str,
) -> ResultDiagnostic<Selection<'a, 'p>> {
    let fail = |kind, message| {
        Box::new(crate::Diagnostic {
            kind,
            location: crate::Location::Config(name.span),
            message,
        })
    };
    let declaration = executable
        .program
        .lookup(executable.program.root(), &name.value)
        .ok_or_else(|| {
            fail(
                Kind::UnknownName,
                format!("{role} refers to unknown name {:?}", name.value),
            )
        })?;
    let definition = executable.program.declaration(declaration);
    if !matches!(
        definition.kind,
        DeclarationKind::Operator | DeclarationKind::Constant | DeclarationKind::Standard
    ) {
        return Err(fail(
            Kind::InvalidTarget,
            format!(
                "{role} must select an operator or constant, got {:?}",
                definition.kind
            ),
        ));
    }
    if definition.arity != 0 {
        return Err(fail(
            Kind::Arity,
            format!(
                "{role} operator {:?} takes {} arguments",
                name.value, definition.arity
            ),
        ));
    }
    let predicate = match &assignments[declaration.0] {
        Binding::Literal(value) => Predicate::Literal(value.clone()),
        Binding::Source(id) => Predicate::Expression(term(executable, *id).ok_or_else(|| {
            fail(
                Kind::InvalidTarget,
                format!(
                    "{role} refers to {:?}, which has no configured definition body",
                    name.value
                ),
            )
        })?),
    };
    if !matches!(role, "SYMMETRY" | "VIEW")
        && matches!(&predicate, Predicate::Literal(value) if value.as_bool().is_none())
    {
        return Err(fail(
            Kind::InvalidTarget,
            format!("{role} requires a Boolean predicate"),
        ));
    }
    let level = analyzer.definition(declaration)?;
    if level > maximum {
        return Err(fail(
            Kind::InvalidLevel,
            format!("{role} requires level at most {maximum:?}, got {level:?}"),
        ));
    }
    Ok(Selection {
        configured_name: name,
        declaration,
        level,
        predicate,
    })
}

fn assignments<'config>(
    executable: &Executable<'_, '_, '_>,
    config: &'config Config,
    errors: &mut BindError,
) -> (Vec<Binding>, Vec<ConfiguredAssignment<'config>>) {
    let program = executable.program;
    let mut bindings = program
        .declarations()
        .iter()
        .map(|decl| Binding::Source(decl.id))
        .collect::<Vec<_>>();
    let mut applied = Vec::new();
    let mut configured = BTreeSet::new();
    let mut replacements = Replacements::new();
    let entries = config.directives.iter().filter_map(|directive| {
        if let Directive::Constants(entries) = &directive.body {
            Some(entries)
        } else {
            None
        }
    });
    for entry in entries.flatten() {
        if entry.module.is_none()
            && entry.arguments.is_empty()
            && program
                .lookup(program.root(), &entry.target.value)
                .is_none()
            && !entry.target.value.contains('!')
            && matches!(&entry.value, ConstantValue::Literal(_))
        {
            applied.push(ConfiguredAssignment {
                entry,
                declaration: None,
            });
            continue;
        }
        let Some(id) = assignment_target(executable, entry, errors) else {
            continue;
        };
        let decl = program.declaration(id);
        if !check_assignment_arity(entry, decl.arity, errors) {
            continue;
        }
        match &entry.value {
            ConstantValue::Literal(value) => {
                bindings[id.0] = Binding::Literal(literal(&value.value));
            }
            ConstantValue::Replacement(name) => {
                let Some(replacement) = replacement_target(program, decl, entry, name, errors)
                else {
                    continue;
                };
                // Global and module-qualified overrides use distinct TLC tables.
                if let Some((_, _, module)) =
                    replacements.insert(id, (replacement, name, &entry.module))
                    && module.as_ref().map(|name| &name.value)
                        != entry.module.as_ref().map(|name| &name.value)
                {
                    errors.config(
                        entry.span,
                        Kind::Unsupported("overlapping substitution scopes"),
                        "overlapping global and module-qualified substitutions are unsupported",
                    );
                }
            }
        }
        configured.insert(id);
        applied.push(ConfiguredAssignment {
            entry,
            declaration: Some(id),
        });
    }
    apply_replacements(executable, &replacements, &mut bindings, errors);
    for declaration in program.declarations() {
        if let Some(origin) = declaration.origin
            && configured.contains(&origin)
            && !configured.contains(&declaration.id)
        {
            bindings[declaration.id.0] = bindings[origin.0].clone();
        }
    }
    for declaration in program.declarations() {
        if declaration.kind == DeclarationKind::Constant
            && program.in_root_extends(declaration.module)
            && !configured.contains(&declaration.id)
            && let Some(name) = declaration.name
        {
            source_issue(
                errors,
                declaration,
                Kind::MissingConstant,
                format!("no configured value or operator for {name:?}"),
            );
        }
    }
    (bindings, applied)
}

fn check_assignment_arity(entry: &Constant, arity: usize, errors: &mut BindError) -> bool {
    let arguments = entry.arguments.len();
    let name = &entry.target.value;
    if arguments != 0 {
        if arguments == arity {
            errors.config(
                entry.span,
                Kind::Unsupported("configuration operator table"),
                format!("operator table for {name:?} is unsupported"),
            );
        } else {
            errors.config(
                entry.target.span,
                Kind::Arity,
                format!("{name:?} expects {arity} arguments, got {arguments}"),
            );
        }
        return false;
    }
    if arity != 0 && matches!(entry.value, ConstantValue::Literal(_)) {
        errors.config(
            entry.operator_span,
            Kind::Arity,
            format!("{name:?} takes {arity} arguments and cannot be assigned a literal"),
        );
        return false;
    }
    true
}

type Replacements<'a> = BTreeMap<DeclarationId, (DeclarationId, &'a Name, &'a Option<Name>)>;

fn apply_replacements(
    executable: &Executable<'_, '_, '_>,
    replacements: &Replacements<'_>,
    bindings: &mut [Binding],
    errors: &mut BindError,
) {
    for (id, (replacement, name, _)) in replacements {
        if replacements.contains_key(replacement) {
            errors.config(
                name.span,
                Kind::OverrideCycle,
                format!("replacement {:?} is itself an override target", name.value),
            );
        } else {
            bindings[id.0] = bindings[replacement.0].clone();
        }
    }
    for (&id, &(replacement, name, _)) in replacements {
        if !replacements.contains_key(&replacement)
            && let Binding::Source(target) = bindings[id.0]
            && depends_on(executable, bindings, target, id)
        {
            errors.config(
                name.span,
                Kind::OverrideCycle,
                format!(
                    "replacement {:?} refers back to the operator it replaces",
                    name.value
                ),
            );
        }
    }
}

fn replacement_target(
    program: &crate::Program<'_, '_>,
    decl: &Declaration<'_, '_>,
    entry: &Constant,
    name: &Name,
    errors: &mut BindError,
) -> Option<DeclarationId> {
    let Some(replacement) = program.lookup(program.root(), &name.value) else {
        errors.config(
            name.span,
            Kind::UnknownName,
            format!("unknown replacement operator {:?}", name.value),
        );
        return None;
    };
    let target = program.declaration(replacement);
    if !assignable(target.kind) {
        errors.config(
            name.span,
            Kind::InvalidTarget,
            format!("{:?} is not an operator or constant", name.value),
        );
        return None;
    }
    if decl.arity != target.arity
        || (0..decl.arity).any(|i| formal_arity(decl, i) != formal_arity(target, i))
    {
        errors.config(
            name.span,
            Kind::Arity,
            format!(
                "{:?} and replacement {:?} have incompatible signatures",
                entry.target.value, name.value
            ),
        );
        return None;
    }
    Some(replacement)
}

fn depends_on(
    executable: &Executable<'_, '_, '_>,
    bindings: &[Binding],
    body: DeclarationId,
    source: DeclarationId,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut pending = executable.dependencies[body.0]
        .iter()
        .copied()
        .collect::<Vec<_>>();
    while let Some(id) = pending.pop() {
        if id == source {
            return true;
        }
        if let Binding::Source(target) = bindings[id.0]
            && seen.insert(target)
        {
            pending.extend(executable.dependencies[target.0].iter().copied());
        }
    }
    false
}

fn source_issue(errors: &mut BindError, decl: &Declaration<'_, '_>, kind: Kind, message: String) {
    if let Some(span) = decl.span {
        errors.at_source(decl.module, span, kind, message);
    } else {
        errors.push(kind, crate::Location::ModuleClosure, message);
    }
}

pub(crate) fn formal_arity(decl: &Declaration<'_, '_>, index: usize) -> usize {
    if decl.kind == DeclarationKind::Standard {
        crate::standard::formal_arity(decl.name, index)
    } else {
        decl.parameters.get(index).map_or(0, |formal| formal.arity)
    }
}

const fn assignable(kind: DeclarationKind) -> bool {
    matches!(
        kind,
        DeclarationKind::Operator | DeclarationKind::Constant | DeclarationKind::Standard
    )
}

fn assignment_target(
    executable: &Executable<'_, '_, '_>,
    entry: &Constant,
    errors: &mut BindError,
) -> Option<DeclarationId> {
    let program = executable.program;
    let name = entry.target.value.as_str();
    if name.contains('!') {
        errors.config(
            entry.target.span,
            Kind::Unsupported("instance-qualified override"),
            "an instance-qualified override requires an INSTANCE declaration",
        );
        return None;
    }
    let id = if let Some(module) = &entry.module {
        if !program.has_module(&module.value) {
            errors.config(
                module.span,
                Kind::MissingModule,
                format!("unknown substitution module {:?}", module.value),
            );
            return None;
        }
        program
            .lookup(&module.value, name)
            .filter(|id| !program.declaration(*id).module.is_empty())
    } else {
        program.lookup(program.root(), name)
    };
    let Some(id) = id else {
        errors.config(
            entry.target.span,
            Kind::UnknownName,
            format!("unknown assignment target {:?}", entry.target.value),
        );
        return None;
    };
    let declaration = program.declaration(id);
    if !assignable(declaration.kind)
        || declaration.module.is_empty()
        || (entry.module.is_some() && declaration.kind == DeclarationKind::Constant)
    {
        errors.config(
            entry.target.span,
            Kind::InvalidTarget,
            format!("{:?} is not assignable", entry.target.value),
        );
        return None;
    }
    if declaration.kind == DeclarationKind::Standard
        && !name.chars().next().is_some_and(char::is_alphabetic)
    {
        errors.config(
            entry.target.span,
            Kind::Unsupported("symbolic standard override"),
            "the native evaluator cannot override a primitive symbolic operator",
        );
        return None;
    }
    Some(id)
}

fn literal(literal: &Literal) -> Value {
    match literal {
        Literal::Integer(value) => Value::int(*value),
        Literal::Boolean(value) => Value::bool(*value),
        // ModelConfig uses the string payload verbatim, including escapes.
        Literal::String(value) => Value::string(value.as_str()),
        Literal::ModelValue(value) => Value::model(value.as_str()),
        Literal::Set(items) => Value::set(items.iter().map(|item| self::literal(&item.value))),
    }
}

fn environment<'a, 'p>(
    executable: &'a Executable<'p, '_, '_>,
    assignments: &[Binding],
    variables: &[DeclarationId],
) -> (Environment<'a, 'p>, ValueFrame) {
    let mut public = ValueFrame::new();
    let mut constants = ValueFrame::new();
    for decl in executable.program.declarations() {
        if let Binding::Literal(value) = &assignments[decl.id.0] {
            constants.insert(decl.key.clone(), value.clone());
            if let Some(name) = decl.name
                && executable.program.lookup(executable.program.root(), name) == Some(decl.id)
            {
                public.insert(name.to_owned(), value.clone());
            }
        }
    }
    let mut environment = Environment::new(constants)
        .with_variables(variables.iter().map(|&id| executable.evaluator_name(id)));
    let template = executable.standard_environment();
    for decl in executable.program.declarations() {
        let Binding::Source(target) = assignments[decl.id.0] else {
            continue;
        };
        let closure = if let (Some(parameters), Some(body)) =
            (executable.parameters(target), executable.body(target))
        {
            Some(OperatorClosure::new(parameters, body))
        } else {
            let target = executable.program.declaration(target);
            if target.kind == DeclarationKind::Standard {
                target
                    .name
                    .and_then(|name| template.operator(name).cloned())
            } else {
                None
            }
        };
        if let Some(closure) = closure {
            environment = environment.with_operator(&decl.key, closure);
        }
    }
    (
        environment
            .with_const_slots(executable.const_slots.clone())
            .with_resolved_state_names(executable.state_names.iter().copied())
            .with_resolved_global_slots(
                executable
                    .program
                    .declarations()
                    .iter()
                    .filter(|decl| decl.kind != DeclarationKind::Variable)
                    .map(|decl| (decl.id.0, decl.key.as_str())),
            ),
        public,
    )
}
