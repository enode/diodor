use std::fmt;

/// A UTF-8 byte offset and one-based line and UTF-16 column in the source.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Position {
    /// Zero-based byte offset from the start of the source.
    pub offset: usize,
    /// One-based line number.
    pub line: usize,
    /// One-based UTF-16 column, with tabs expanded to eight-column stops.
    pub column: usize,
}

impl Position {
    pub(crate) const START: Self = Self {
        offset: 0,
        line: 1,
        column: 1,
    };
}

/// A half-open source range, including its starting position.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Span {
    /// The inclusive start position.
    pub start: Position,
    /// The exclusive end position.
    pub end: Position,
}

impl Span {
    pub(crate) const fn point(position: Position) -> Self {
        Self {
            start: position,
            end: position,
        }
    }

    pub(crate) const fn through(self, last: Self) -> Self {
        Self {
            start: self.start,
            end: last.end,
        }
    }
}

/// The lexical or syntactic reason a parse could not proceed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DiagnosticKind {
    /// A character is invalid at this location.
    InvalidCharacter,
    /// The lexer did not recognize a backslash operator.
    UnknownOperator,
    /// A block comment reached end of input before its closing delimiter.
    UnterminatedComment,
    /// A block comment terminator has no matching opener.
    UnmatchedCommentEnd,
    /// A quoted string has no closing quote before the line or input ends.
    UnterminatedString,
    /// A string contains an unsupported or incomplete escape.
    InvalidEscape,
    /// An expected delimiter, keyword, or other token is missing.
    ExpectedToken,
    /// The grammar requires an expression at this position.
    ExpectedExpression,
    /// Two operators have ambiguous relative precedence.
    PrecedenceConflict,
    /// The expression exceeds the parser's nesting limit.
    ExpressionDepth,
    /// The input uses syntax outside the supported subset.
    UnsupportedSyntax,
    /// A complete expression is followed by an unexpected token.
    TrailingToken,
}

/// A lexical or syntactic error at a source location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    /// Machine-readable category for the failure.
    pub kind: DiagnosticKind,
    /// The primary source range, which may be empty at end of input.
    pub span: Span,
    /// A human-readable explanation.
    pub message: String,
    /// The earlier operator when two operators conflict.
    pub related_span: Option<Box<Span>>,
}

impl Diagnostic {
    pub(crate) fn new(kind: DiagnosticKind, span: Span, message: impl Into<String>) -> Self {
        Self {
            kind,
            span,
            message: message.into(),
            related_span: None,
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: {}",
            self.span.start.line, self.span.start.column, self.message
        )?;
        if let Some(span) = &self.related_span {
            write!(
                f,
                " (earlier operator at {}:{})",
                span.start.line, span.start.column
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for Diagnostic {}
