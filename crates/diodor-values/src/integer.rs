use std::fmt;

/// A binary TLC integer operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArithmeticOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division rounded towards negative infinity.
    Div,
    /// Nonnegative remainder for a positive modulus.
    Mod,
    /// Integer exponentiation.
    Pow,
}

/// A TLC integer operation with an invalid operand or an unrepresentable result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ArithmeticError {
    /// The result falls outside the signed 32-bit range.
    Overflow {
        /// Operator that overflowed.
        op: ArithmeticOp,
    },
    /// Negating the smallest signed 32-bit integer overflows.
    NegationOverflow,
    /// The divisor is zero.
    DivisionByZero,
    /// The remainder operator requires a positive modulus.
    NonPositiveModulus {
        /// Supplied modulus.
        modulus: i32,
    },
    /// Integer exponentiation requires a nonnegative exponent.
    NegativeExponent {
        /// Supplied exponent.
        exponent: i32,
    },
    /// TLC leaves zero to the power of zero undefined.
    ZeroToZero,
}

impl fmt::Display for ArithmeticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow { op } => write!(f, "integer overflow in {op:?}"),
            Self::NegationOverflow => f.write_str("integer overflow in unary negation"),
            Self::DivisionByZero => f.write_str("division by zero"),
            Self::NonPositiveModulus { modulus } => {
                write!(f, "modulus must be positive, got {modulus}")
            }
            Self::NegativeExponent { exponent } => {
                write!(f, "exponent must be nonnegative, got {exponent}")
            }
            Self::ZeroToZero => f.write_str("zero to the power of zero is undefined"),
        }
    }
}

impl std::error::Error for ArithmeticError {}

/// Evaluates a pinned TLC integer operator. Division rounds towards negative
/// infinity and remainder requires a strictly positive modulus.
///
/// # Errors
///
/// Returns an error for overflow, division by zero, a nonpositive modulus,
/// a negative exponent, or zero raised to zero.
pub fn arithmetic(op: ArithmeticOp, left: i32, right: i32) -> Result<i32, ArithmeticError> {
    use ArithmeticOp::{Add, Div, Mod, Mul, Pow, Sub};
    let result = match op {
        Add => left.checked_add(right),
        Sub => left.checked_sub(right),
        Mul => left.checked_mul(right),
        Div if right == 0 => return Err(ArithmeticError::DivisionByZero),
        Div => left.checked_div(right).map(|quotient| {
            if (left < 0) != (right < 0) && left % right != 0 {
                quotient - 1
            } else {
                quotient
            }
        }),
        Mod if right <= 0 => return Err(ArithmeticError::NonPositiveModulus { modulus: right }),
        Mod => Some(left.rem_euclid(right)),
        Pow if left == 0 && right == 0 => return Err(ArithmeticError::ZeroToZero),
        Pow => {
            let exponent = u32::try_from(right)
                .map_err(|_| ArithmeticError::NegativeExponent { exponent: right })?;
            left.checked_pow(exponent)
        }
    };
    result.ok_or(ArithmeticError::Overflow { op })
}

/// Evaluates TLC integer negation.
///
/// # Errors
///
/// Returns [`ArithmeticError::NegationOverflow`] for `i32::MIN`.
pub fn negate(value: i32) -> Result<i32, ArithmeticError> {
    value.checked_neg().ok_or(ArithmeticError::NegationOverflow)
}

/// A numeral with invalid digits or a value outside the TLC integer range.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum LiteralError {
    /// The numeral has no digits or contains a digit outside the radix.
    InvalidDigits {
        /// Base selected by the numeral prefix, or ten for decimal.
        radix: u32,
    },
    /// The numeral exceeds the largest signed 32-bit integer.
    OutOfRange {
        /// Base selected by the numeral prefix, or ten for decimal.
        radix: u32,
    },
}

impl fmt::Display for LiteralError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDigits { radix } => write!(f, "invalid base-{radix} integer literal"),
            Self::OutOfRange { radix } => {
                write!(f, "base-{radix} integer literal exceeds i32::MAX")
            }
        }
    }
}

impl std::error::Error for LiteralError {}

/// Converts an unsigned TLA+ numeral token to a checked integer. Leading
/// signs are syntax outside the numeral and are evaluated separately.
///
/// # Errors
///
/// Returns an error for missing or invalid digits or a value above `i32::MAX`.
pub fn parse_integer_literal(token: &str) -> Result<i32, LiteralError> {
    let bytes = token.as_bytes();
    if !bytes.is_empty() && bytes.len() <= 9 && bytes.iter().all(u8::is_ascii_digit) {
        let mut value = 0_i32;
        for &byte in bytes {
            value = value * 10 + i32::from(byte - b'0');
        }
        return Ok(value);
    }
    let (radix, digits) = match token.split_at_checked(2) {
        Some((r"\b" | r"\B", digits)) => (2, digits),
        Some((r"\o" | r"\O", digits)) => (8, digits),
        Some((r"\h" | r"\H", digits)) => (16, digits),
        _ => (10, token),
    };
    if digits.is_empty() || !digits.chars().all(|digit| digit.is_digit(radix)) {
        return Err(LiteralError::InvalidDigits { radix });
    }
    i32::from_str_radix(digits, radix).map_err(|_| LiteralError::OutOfRange { radix })
}
