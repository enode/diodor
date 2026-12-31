use std::fmt;

use diodor_syntax::{OperatorKind, Span};
use diodor_values::{ArithmeticError, Kind, LiteralError, ValueError};

use crate::SymbolicSet;

pub(crate) type Result<T> = std::result::Result<T, EvalError>;

/// An evaluation failure attributed to a source span.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvalError {
    /// Typed cause of the failure.
    pub kind: ErrorKind,
    /// Location at which the evaluator detected the failure.
    pub span: Span,
}

/// Failure categories produced by scalar and constructive evaluation.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An expression form or builtin is outside the supported fragment.
    Unsupported(&'static str),
    /// No supported binding implements this operator.
    UnsupportedOperator(OperatorKind),
    /// A name could not be resolved in the lexical, module, or state bindings.
    UnknownName(String),
    /// The call requires an operator-valued argument.
    ExpectedOperator,
    /// The argument count differs from the operator's formal arity.
    WrongArity {
        /// Number of arguments the operator accepts.
        expected: usize,
        /// Number of arguments supplied by the caller.
        actual: usize,
    },
    /// An operand has the wrong value kind.
    Type {
        /// Kind required by the operation.
        expected: Kind,
        /// Kind of the operand.
        actual: Kind,
    },
    /// A primed read requires a next-state frame.
    MissingNextState,
    /// A state variable has no assignment in the selected frame.
    MissingStateValue {
        /// Name of the state variable.
        name: String,
        /// Whether the read selected the next state.
        primed: bool,
    },
    /// An expression was primed inside an already primed expression.
    NestedPrime,
    /// An integer literal could not be represented.
    Literal(LiteralError),
    /// A native integer operation failed.
    Arithmetic(ArithmeticError),
    /// A native value operation failed.
    Value(ValueError),
    /// An operation requested enumeration of an infinite domain.
    NonEnumerable(SymbolicSet),
    /// `IsFiniteSet` was asked about a set for which TLC has no answer.
    UnknownFiniteness,
    /// A symbolic domain was required to produce a concrete value.
    SymbolicValue(SymbolicSet),
    /// A membership test received an incompatible value kind.
    SymbolicMembership {
        /// Infinite domain used by the membership test.
        set: SymbolicSet,
        /// Kind of the proposed member.
        actual: Kind,
    },
    /// An assertion failed with the rendered message.
    AssertionFailed(String),
    /// Evaluation reached the recursion guard.
    DepthLimit,
    /// The invocation exhausted its work allowance.
    WorkLimit,
    /// Evaluation reached the caller's deadline.
    DeadlineExceeded,
    /// A bounded `CHOOSE` found no satisfying member.
    EmptyChoice,
    /// No `CASE` guard held and no `OTHER` arm was present.
    NoCaseArm,
}

impl EvalError {
    pub(crate) fn new(span: Span, kind: impl Into<ErrorKind>) -> Self {
        Self {
            kind: kind.into(),
            span,
        }
    }
}

impl From<LiteralError> for ErrorKind {
    fn from(error: LiteralError) -> Self {
        Self::Literal(error)
    }
}

impl From<ArithmeticError> for ErrorKind {
    fn from(error: ArithmeticError) -> Self {
        Self::Arithmetic(error)
    }
}

impl From<ValueError> for ErrorKind {
    fn from(error: ValueError) -> Self {
        match error {
            ValueError::BindingLimitExceeded { .. } => Self::WorkLimit,
            other => Self::Value(other),
        }
    }
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: ", self.span.start.line, self.span.start.column)?;
        match &self.kind {
            ErrorKind::Unsupported(form) => write!(f, "unsupported expression: {form}"),
            ErrorKind::UnsupportedOperator(op) => write!(f, "unsupported operator {op:?}"),
            ErrorKind::UnknownName(name) => write!(f, "unknown name {name}"),
            ErrorKind::ExpectedOperator => f.write_str("expected an operator argument"),
            ErrorKind::WrongArity { expected, actual } => {
                write!(f, "expected {expected} arguments, got {actual}")
            }
            ErrorKind::Type { expected, actual } => {
                write!(f, "expected {expected:?}, got {actual:?}")
            }
            ErrorKind::MissingNextState => f.write_str("a primed variable requires a next state"),
            ErrorKind::MissingStateValue { name, primed } => {
                let state = if *primed { "next" } else { "current" };
                write!(f, "{state} state has no value for {name}")
            }
            ErrorKind::NestedPrime => f.write_str("cannot prime an already primed expression"),
            ErrorKind::Literal(error) => error.fmt(f),
            ErrorKind::Arithmetic(error) => error.fmt(f),
            ErrorKind::Value(error) => error.fmt(f),
            ErrorKind::NonEnumerable(set) => write!(f, "cannot enumerate {set:?}"),
            ErrorKind::UnknownFiniteness => f.write_str("cannot tell whether the set is finite"),
            ErrorKind::SymbolicValue(set) => {
                write!(f, "{set:?} cannot be used as a concrete value")
            }
            ErrorKind::SymbolicMembership { set, actual } => {
                write!(f, "cannot test membership of {actual:?} in {set:?}")
            }
            ErrorKind::AssertionFailed(message) => write!(f, "assertion failed: {message}"),
            ErrorKind::DepthLimit => f.write_str("expression depth limit reached"),
            ErrorKind::WorkLimit => f.write_str("evaluation work limit reached"),
            ErrorKind::DeadlineExceeded => f.write_str("evaluation deadline exceeded"),
            ErrorKind::EmptyChoice => f.write_str("no member satisfies bounded CHOOSE"),
            ErrorKind::NoCaseArm => {
                f.write_str("no CASE guard is true and no OTHER arm was supplied")
            }
        }
    }
}

impl std::error::Error for EvalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            ErrorKind::Literal(error) => Some(error),
            ErrorKind::Arithmetic(error) => Some(error),
            ErrorKind::Value(error) => Some(error),
            _ => None,
        }
    }
}

pub(crate) trait At<T> {
    fn at(self, span: Span) -> Result<T>;
}

impl<T, E: Into<ErrorKind>> At<T> for std::result::Result<T, E> {
    fn at(self, span: Span) -> Result<T> {
        self.map_err(|error| EvalError::new(span, error))
    }
}
