use std::sync::Arc;

use crate::{OperatorKind, Span};

/// An identifier spelling borrowed from the source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Name<'src> {
    /// The original identifier spelling.
    pub text: &'src str,
    /// The extent of the identifier.
    pub span: Span,
}

/// An occurrence of an operator, with the original spelling and location.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Operator<'src> {
    /// The operator identity shared by equivalent spellings.
    pub kind: OperatorKind,
    /// The original operator spelling, including any alias.
    pub text: &'src str,
    /// The extent of the operator token.
    pub span: Span,
}

/// A parsed expression with its original source extent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Expr<'src> {
    /// The parsed syntactic form.
    pub kind: ExprKind<'src>,
    /// The extent of the complete expression.
    pub span: Span,
}

/// One operand in an indentation-sensitive conjunction or disjunction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JunctionItem<'src> {
    /// The leading conjunction or disjunction token.
    pub marker: Operator<'src>,
    /// The expression governed by this marker.
    pub operand: Expr<'src>,
}

/// Names sharing a domain, or one tuple pattern destructuring an element.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Binder<'src> {
    /// Names bound independently over a shared domain.
    Names(Vec<Name<'src>>),
    /// A tuple pattern that binds the components of each domain element.
    Tuple {
        /// Component names in source order.
        names: Vec<Name<'src>>,
        /// The extent of the tuple pattern.
        span: Span,
    },
}

/// One binder and the set expression supplying its domain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Bound<'src> {
    /// The names or tuple pattern introduced by the bound.
    pub binder: Binder<'src>,
    /// The set expression following `\in`.
    pub domain: Expr<'src>,
    /// The extent of the binder and its domain.
    pub span: Span,
}

/// The variables introduced by a quantifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantifierBindings<'src> {
    /// Binders with explicit set domains.
    Bounded(Vec<Bound<'src>>),
    /// Names without explicit set domains.
    Unbounded(Vec<Name<'src>>),
}

/// The quantifier's form, including whether it is temporal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantifierKind {
    /// Universal quantification (`\A`).
    ForAll,
    /// Existential quantification (`\E`).
    Exists,
    /// Temporal universal quantification (`\AA`).
    TemporalForAll,
    /// Temporal existential quantification (`\EE`).
    TemporalExists,
}

/// A named field in a record or a set of records.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordField<'src> {
    /// The field name.
    pub name: Name<'src>,
    /// The field value in a record or the field domain in a set of records.
    pub value: Expr<'src>,
}

/// One step in the path to a value being replaced by `EXCEPT`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExceptSelector<'src> {
    /// Select a record field by name.
    Field {
        /// The selected field name.
        name: Name<'src>,
        /// The extent of the dot and field name.
        span: Span,
    },
    /// Select a function or tuple entry by index.
    Index {
        /// The index expressions inside the brackets.
        arguments: Vec<Expr<'src>>,
        /// The extent of the bracketed selector.
        span: Span,
    },
}

/// A path and its replacement expression in an `EXCEPT` form.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExceptUpdate<'src> {
    /// The path from the base value to the value being replaced.
    pub selectors: Vec<ExceptSelector<'src>>,
    /// The replacement expression, which may refer to the previous value.
    pub value: Expr<'src>,
    /// From the exclamation mark through the replacement expression.
    pub span: Span,
}

/// A guarded branch in a `CASE` expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CaseArm<'src> {
    /// The guard before `->`.
    pub condition: Expr<'src>,
    /// The result expression for this arm.
    pub value: Expr<'src>,
}

/// The delimiter form of a subscripted action.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ActionKind {
    /// Square action brackets, as in `[A]_v`.
    Square,
    /// Angle action brackets, as in `<<A>>_v`.
    Angle,
}

/// The kind of fairness constraint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FairnessKind {
    /// Weak fairness (`WF_`).
    Weak,
    /// Strong fairness (`SF_`).
    Strong,
}

/// An identifier or symbolic operator in a declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OperatorName<'src> {
    /// An identifier-headed operator.
    Named(Name<'src>),
    /// A prefix, infix, or postfix operator spelling.
    Symbolic(Operator<'src>),
}

/// A value or operator formal in a local definition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FormalParameter<'src> {
    /// The formal parameter's name or operator.
    pub name: OperatorName<'src>,
    /// Number of operator arguments, or zero for a value parameter.
    pub arity: usize,
    /// The extent of the formal, including any arity markers.
    pub span: Span,
}

/// A declaration or definition in a `LET` expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LocalDefinitionKind<'src> {
    /// Forward signatures introduced by `RECURSIVE`.
    Recursive(Vec<FormalParameter<'src>>),
    /// An operator definition.
    Operator {
        /// The operator being defined.
        name: OperatorName<'src>,
        /// The formal parameters in source order.
        parameters: Vec<FormalParameter<'src>>,
        /// Whether the head is marked `LOCAL`.
        local: bool,
        /// The defining expression.
        body: Expr<'src>,
    },
    /// A function definition with bounded arguments.
    Function {
        /// The function being defined.
        name: Name<'src>,
        /// The argument binders and their domains.
        bounds: Vec<Bound<'src>>,
        /// Whether the head is marked `LOCAL`.
        local: bool,
        /// The expression that supplies a value for each argument.
        body: Expr<'src>,
    },
    /// A local module instantiation (`[M[(p)] ==] INSTANCE Mod [WITH ...]`).
    Instance {
        /// Optional instance name (`Some(M)` for named, `None` for standalone).
        name: Option<Name<'src>>,
        /// Formal parameters when parameterized (`M(p) == INSTANCE ...`).
        parameters: Vec<FormalParameter<'src>>,
        /// The module being instantiated.
        module: Name<'src>,
        /// Explicit `WITH` substitutions (`target <- value`).
        substitutions: Vec<(Name<'src>, Expr<'src>)>,
    },
}

/// A local definition or forward declaration with its source extent.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalDefinition<'src> {
    /// The declaration or definition form.
    pub kind: LocalDefinitionKind<'src>,
    /// The extent of the declaration or definition.
    pub span: Span,
}

/// Syntactic forms. Each child has its own source span, including explicit groups.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExprKind<'src> {
    /// An identifier reference with its original spelling.
    Identifier(&'src str),
    /// A state variable reference with a slot hint from model lowering.
    ///
    /// Name lookup determines the binding when the hint cannot be used.
    StateRead {
        /// Name used for lexical and state lookup.
        name: &'src str,
        /// Zero-based index in the model's sorted state schema.
        slot: usize,
    },
    /// A global constant or operator reference with a slot hint from model lowering.
    ///
    /// Name lookup determines the binding when the hint cannot be used.
    GlobalRead {
        /// Name used for lexical and fallback global lookup.
        name: &'src str,
        /// Zero-based declaration index in the model's global table.
        slot: usize,
    },
    /// A `TRUE` or `FALSE` literal.
    Boolean(bool),
    /// A pre-parsed signed 32-bit integer literal from model lowering.
    Int(i32),
    /// The exact numeral spelling. Numeric bounds belong to later stages.
    Integer(&'src str),
    /// The exact decimal numeral spelling.
    Decimal(&'src str),
    /// The decoded string value.
    String(Arc<str>),
    /// A pre-evaluated constant literal stored in the environment's constant table.
    ConstSlot {
        /// Zero-based index in the environment's constant table.
        slot: usize,
        /// Work units equivalent to evaluating the original literal expression.
        cost: u16,
    },
    /// An explicitly parenthesized expression.
    Group(Box<Expr<'src>>),
    /// A tuple literal with elements in source order.
    Tuple(Vec<Expr<'src>>),
    /// A set enumeration with elements in source order.
    Set(Vec<Expr<'src>>),
    /// A subset specified by a bound and a predicate.
    SetFilter {
        /// The binder and its source set.
        bound: Box<Bound<'src>>,
        /// The condition an element must satisfy to be included.
        predicate: Box<Expr<'src>>,
    },
    /// A set consisting of the results of an expression over bounded variables.
    SetMap {
        /// The expression yielding each element.
        element: Box<Expr<'src>>,
        /// The binders in source order.
        bounds: Vec<Bound<'src>>,
    },
    /// A sequence of factors joined by Cartesian-product operators.
    CartesianProduct {
        /// The operand sets in source order.
        factors: Vec<Expr<'src>>,
        /// The separators between consecutive factors.
        operators: Vec<Operator<'src>>,
    },
    /// A record constructor with named field values.
    Record(Vec<RecordField<'src>>),
    /// A set of records specified by named field domains.
    RecordSet(Vec<RecordField<'src>>),
    /// A function constructor with bounded arguments.
    Function {
        /// The argument binders and their domains.
        bounds: Vec<Bound<'src>>,
        /// The expression defining the function's result.
        body: Box<Expr<'src>>,
    },
    /// A set of functions with a specified domain and range.
    FunctionSet {
        /// The set of allowed arguments.
        domain: Box<Expr<'src>>,
        /// The set of allowed result values.
        range: Box<Expr<'src>>,
    },
    /// A value with one or more replacements.
    Except {
        /// The base expression being updated.
        target: Box<Expr<'src>>,
        /// The replacement specifications in source order.
        updates: Vec<ExceptUpdate<'src>>,
    },
    /// The previous value in an EXCEPT replacement. Binding is checked later.
    At,
    /// An identifier-headed operator application.
    Call {
        /// The operator being called.
        name: Name<'src>,
        /// The operator arguments in source order.
        arguments: Vec<Expr<'src>>,
    },
    /// A global operator application with a declaration slot hint from model lowering.
    ///
    /// Lexical lookup still takes precedence when shadowed.
    GlobalCall {
        /// The operator being called.
        name: Name<'src>,
        /// Zero-based declaration index in the model's global table.
        slot: usize,
        /// The operator arguments in source order.
        arguments: Vec<Expr<'src>>,
    },
    /// Apply a function or index a tuple with bracket notation.
    Index {
        /// The expression being indexed.
        target: Box<Expr<'src>>,
        /// The index expressions inside the brackets.
        arguments: Vec<Expr<'src>>,
    },
    /// Select a record field with dot notation.
    Field {
        /// The expression whose field is selected.
        target: Box<Expr<'src>>,
        /// The selected field name.
        field: Name<'src>,
    },
    /// An operator preceding its operand.
    Prefix {
        /// The prefix operator occurrence.
        operator: Operator<'src>,
        /// The expression to the right of the operator.
        operand: Box<Expr<'src>>,
    },
    /// An infix operator with two operands.
    Binary {
        /// The left operand.
        left: Box<Expr<'src>>,
        /// The infix operator occurrence.
        operator: Operator<'src>,
        /// The right operand.
        right: Box<Expr<'src>>,
    },
    /// An operator following its operand.
    Postfix {
        /// The postfix operator occurrence.
        operator: Operator<'src>,
        /// The expression to the left of the operator.
        operand: Box<Expr<'src>>,
    },
    /// An `IF` expression with both branches.
    If {
        /// The test after `IF`.
        condition: Box<Expr<'src>>,
        /// The expression after `THEN`.
        then_branch: Box<Expr<'src>>,
        /// The expression after `ELSE`.
        else_branch: Box<Expr<'src>>,
    },
    /// A `CASE` expression with guarded branches and an optional fallback.
    Case {
        /// The guarded branches in source order.
        arms: Vec<CaseArm<'src>>,
        /// The `OTHER` branch, when supplied.
        other: Option<Box<Expr<'src>>>,
    },
    /// A universal or existential quantifier.
    Quantifier {
        /// The quantifier's identity.
        kind: QuantifierKind,
        /// The variables introduced by the quantifier.
        bindings: QuantifierBindings<'src>,
        /// The expression under the quantifier.
        body: Box<Expr<'src>>,
    },
    /// A `CHOOSE` expression with an optional domain.
    Choose {
        /// The names or tuple pattern bound by the choice.
        binder: Binder<'src>,
        /// The optional set from which to choose.
        domain: Option<Box<Expr<'src>>>,
        /// The condition the chosen value must satisfy.
        predicate: Box<Expr<'src>>,
    },
    /// Local declarations and definitions followed by a body.
    Let {
        /// The local declarations and definitions in source order.
        definitions: Vec<LocalDefinition<'src>>,
        /// The expression following `IN`.
        body: Box<Expr<'src>>,
    },
    /// An anonymous operator supplied as an argument.
    Lambda {
        /// The parameter names in source order.
        parameters: Vec<Name<'src>>,
        /// The anonymous operator's defining expression.
        body: Box<Expr<'src>>,
    },
    /// A symbolic operator reference with resolution and arity deferred.
    OperatorArgument(Operator<'src>),
    /// A subscripted square or angle action.
    Action {
        /// The action delimiter form.
        kind: ActionKind,
        /// Square actions have one operand. Angle syntax also admits a list.
        actions: Vec<Expr<'src>>,
        /// The expression after the closing action delimiter.
        subscript: Box<Expr<'src>>,
    },
    /// A weak or strong fairness constraint.
    Fairness {
        /// The fairness constraint kind.
        kind: FairnessKind,
        /// The expression after `WF_` or `SF_`.
        subscript: Box<Expr<'src>>,
        /// The action inside the fairness parentheses.
        action: Box<Expr<'src>>,
    },
    /// A conjunction or disjunction list, distinct from the binary operator.
    Junction {
        /// The conjunction or disjunction identity.
        kind: OperatorKind,
        /// The marked operands in source order.
        items: Vec<JunctionItem<'src>>,
    },
    /// A module- or instance-qualified reference (`M!Op`, `M!Op(a)`, `M(p)!Op`).
    Qualified {
        /// Qualifier expression (`M`, `M(p)`, or nested `A!B`).
        qualifier: Box<Expr<'src>>,
        /// Referenced symbol or operator name.
        name: Name<'src>,
        /// Optional call arguments following the referenced name.
        arguments: Vec<Expr<'src>>,
    },
}
