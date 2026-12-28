//! Errors that TLC tolerates while it evaluates definitions at startup.

use diodor_eval::{ErrorKind, EvalError};
use diodor_values::ValueError;

/// Whether evaluation failed in a way TLC defers to the definition's first use.
pub(crate) const fn evaluation_failed(error: &EvalError) -> bool {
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
                    | ValueError::IntervalKey { .. }
                    | ValueError::ModelTypeMismatch { .. }
                    | ValueError::TypedModelWithConcrete { .. }
            )
            | ErrorKind::EmptyChoice
            | ErrorKind::NoCaseArm
    )
}
