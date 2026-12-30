use std::fmt;

use crate::{Kind, Members, ModelType};

/// The native comparison operation requested by the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Comparison {
    /// Test for equality.
    Equality,
    /// Compare for native ordering.
    Ordering,
}

/// Failures at the value-operation boundary. The evaluator can attach the
/// source location and the original operands.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ValueError {
    /// Native comparison is undefined for these operands.
    Incompatible {
        /// Comparison that was attempted.
        operation: Comparison,
        /// Receiver kind.
        left: Kind,
        /// Other operand kind.
        right: Kind,
    },
    /// Set normalization compared a Boolean against an integer.
    BooleanIntegerOrdering {
        /// Boolean receiver of the comparison.
        boolean: bool,
        /// Integer operand.
        integer: i32,
    },
    /// Equality reached two differently typed model values.
    ModelTypeMismatch {
        /// Receiver model type.
        left: ModelType,
        /// Other model type.
        right: ModelType,
    },
    /// Equality reached a typed model value and a concrete value.
    TypedModelWithConcrete {
        /// Type of the model value.
        model: ModelType,
        /// Kind of the concrete value.
        concrete: Kind,
    },
    /// An interval-domain comparison reached a noninteger key.
    IntervalKey {
        /// Comparison that was attempted.
        operation: Comparison,
        /// Kind of the offending key.
        actual: Kind,
    },
    /// A name needed for comparison has no supplied intern rank.
    MissingTextOrder,
    /// A parallel evaluator cannot assign the first token for a new string.
    UnorderedRuntimeString,
    /// A set operation received a non-set value.
    ExpectedSet {
        /// Kind of the supplied value.
        actual: Kind,
    },
    /// Native membership cannot test this value against the integer interval.
    IntervalMemberKind {
        /// Kind of the proposed member.
        actual: Kind,
    },
    /// An item cannot be compared with what a set holds.
    MemberKind {
        /// What the set holds.
        set: Members,
        /// Kind of the proposed member.
        actual: Kind,
    },
    /// A map operation received a value without a map representation.
    NotAFunction {
        /// Kind of the target.
        actual: Kind,
    },
    /// Dot selection received a value without supported field lookup.
    NotARecord {
        /// Kind of the target.
        actual: Kind,
    },
    /// The target requires a different kind of argument.
    WrongIndexKind {
        /// Kind reported for the indexed target.
        target: Kind,
        /// Required argument kind.
        expected: Kind,
        /// Supplied argument kind.
        actual: Kind,
    },
    /// A valid argument was absent from the domain.
    OutsideDomain {
        /// Kind of the target.
        target: Kind,
    },
    /// A named field was absent from a record.
    MissingField {
        /// Requested field name.
        field: String,
    },
    /// Construction or native normalization encountered equal domain keys.
    DuplicateDomainKey {
        /// Map kind reported by the failing operation.
        kind: Kind,
    },
    /// An interval function has a different number of values than keys.
    DomainLength {
        /// Number of domain elements.
        expected: usize,
        /// Number of supplied values.
        actual: usize,
    },
    /// A native size exceeds TLC's signed 32-bit limit.
    SizeOverflow {
        /// Size requested before conversion.
        len: u64,
    },
    /// String-to-tuple comparison reached a UTF-16 surrogate code unit.
    UnsupportedStringTupleUnit,
    /// Native function printing requires unavailable Java Unicode field-name classification.
    UnsupportedFunctionFieldName,
    /// Domain comparisons violate the order required by the native function normalizer.
    UnsupportedFunctionDomainOrder,
    /// Exact-size binding traversal would wrap at the largest integer.
    UnsupportedIntervalEnumeration,
    /// Binding traversal found another candidate after exhausting its limit.
    BindingLimitExceeded {
        /// Maximum number of candidates allowed.
        limit: u64,
    },
}

impl ValueError {
    const fn static_message(&self) -> Option<&'static str> {
        Some(match self {
            Self::MissingTextOrder => "a name is missing from the supplied TLC interning order",
            Self::UnorderedRuntimeString => {
                "runtime string construction requires ordered evaluation"
            }
            Self::UnsupportedStringTupleUnit => {
                "comparison reached a surrogate code unit in TLC's string-to-tuple conversion"
            }
            Self::UnsupportedFunctionFieldName => {
                "TLC's Unicode field-name classification is unsupported for this function"
            }
            Self::UnsupportedFunctionDomainOrder => {
                "function keys violate the ordering assumed by TLC's function normalizer"
            }
            Self::UnsupportedIntervalEnumeration => {
                "TLC's stored interval iterator wraps at the maximum integer"
            }
            _ => return None,
        })
    }
}

impl fmt::Display for ValueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(message) = self.static_message() {
            return f.write_str(message);
        }
        match self {
            Self::Incompatible {
                operation,
                left,
                right,
            } => write!(
                f,
                "{operation:?} is undefined between {left:?} and {right:?}"
            ),
            Self::BooleanIntegerOrdering { boolean, integer } => {
                let boolean = if *boolean { "TRUE" } else { "FALSE" };
                write!(
                    f,
                    "Attempted to compare boolean {boolean} with non-boolean:\n{integer}"
                )
            }
            Self::ModelTypeMismatch { left, right } => write!(
                f,
                "cannot test equality of model types {left:?} and {right:?}"
            ),
            Self::TypedModelWithConcrete { model, concrete } => write!(
                f,
                "cannot test equality of model type {model:?} and {concrete:?}"
            ),
            Self::IntervalKey { operation, actual } => write!(
                f,
                "{operation:?} of an interval-domain function requires integer keys, got {actual:?}"
            ),
            Self::ExpectedSet { actual } => write!(f, "expected a set, got {actual:?}"),
            Self::IntervalMemberKind { actual } => write!(
                f,
                "cannot test membership of {actual:?} in this integer interval"
            ),
            Self::MemberKind { set, actual } => {
                write!(f, "cannot test membership of {actual:?} in a set of {set}")
            }
            Self::NotAFunction { actual } => write!(f, "expected a function, got {actual:?}"),
            Self::NotARecord { actual } => {
                write!(f, "cannot select a record field from {actual:?}")
            }
            Self::WrongIndexKind {
                target,
                expected,
                actual,
            } => write!(
                f,
                "{target:?} requires a {expected:?} index, got {actual:?}"
            ),
            Self::OutsideDomain { target } => {
                write!(f, "argument is outside the {target:?} domain")
            }
            Self::MissingField { field } => write!(f, "record field {field:?} is absent"),
            Self::DuplicateDomainKey { kind } => write!(f, "duplicate {kind:?} domain key"),
            Self::DomainLength { expected, actual } => {
                write!(f, "domain requires {expected} entries, got {actual}")
            }
            Self::SizeOverflow { len } => write!(f, "size {len} exceeds TLC's signed 32-bit limit"),
            Self::BindingLimitExceeded { limit } => {
                write!(
                    f,
                    "binding traversal exceeded its limit of {limit} candidates"
                )
            }
            _ => Ok(()),
        }
    }
}

impl std::error::Error for ValueError {}
