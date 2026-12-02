//! Syntax for TLC model configuration files.
//!
//! [`parse`] reads a complete configuration into ordered syntax with source spans.
//! [`Config::behavior`] selects the configured behavior names. Module resolution,
//! override binding, and model checking are separate from this API.

mod lexer;
mod parser;

use std::{error::Error, fmt, ops::Range};

/// A UTF-8 source position. Offsets are zero-based bytes, lines and columns are
/// one-based, and each Unicode scalar (including a tab) occupies one column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// Zero-based byte offset from the beginning of the source.
    pub offset: usize,
    /// One-based line number. CRLF counts as one line break.
    pub line: usize,
    /// One-based column in Unicode scalars. A tab counts as one column.
    pub column: usize,
}

/// A half-open source range. An empty range can locate the end of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// Inclusive beginning of the range.
    pub start: Position,
    /// Exclusive end of the range.
    pub end: Position,
}

impl Span {
    /// Return the half-open byte range in the original source.
    #[must_use]
    pub const fn bytes(self) -> Range<usize> {
        self.start.offset..self.end.offset
    }
}

/// A syntax node together with its location in the original source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spanned<T> {
    /// Parsed syntax or value.
    pub value: T,
    /// Range covered by the syntax in the original source.
    pub span: Span,
}

/// A name preserving the spelling of its words and their source range.
pub type Name = Spanned<String>;

/// All directive spellings recognized by TLC 1.7.4's `ModelConfig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Keyword {
    /// Introduces constant assignments and operator replacements.
    Constant,
    /// Plural spelling of [`Keyword::Constant`].
    Constants,
    /// Introduces state constraint names.
    Constraint,
    /// Plural spelling of [`Keyword::Constraint`].
    Constraints,
    /// Introduces action constraint names.
    ActionConstraint,
    /// Plural spelling of [`Keyword::ActionConstraint`].
    ActionConstraints,
    /// Introduces invariant names.
    Invariant,
    /// Plural spelling of [`Keyword::Invariant`].
    Invariants,
    /// Names the initial-state predicate.
    Init,
    /// Names the next-state relation.
    Next,
    /// Names the state projection.
    View,
    /// Names the symmetry operator.
    Symmetry,
    /// Names the temporal behavior specification.
    Specification,
    /// Introduces property names.
    Property,
    /// Plural spelling of [`Keyword::Property`].
    Properties,
    /// Names the operator in the legacy `TYPE` directive.
    Type,
    /// Names the operator in the legacy `TYPE_CONSTRAINT` directive.
    TypeConstraint,
    /// Sets the deadlock checking flag.
    CheckDeadlock,
    /// Names the trace-formatting alias operator (TLC 1.8+).
    Alias,
    /// Names the postcondition operator checked after model checking (TLC 1.8+).
    Postcondition,
}

impl Keyword {
    /// Recognized spellings in TLC's keyword table order.
    pub const ALL: [Self; 20] = [
        Self::Constant,
        Self::Constants,
        Self::Constraint,
        Self::Constraints,
        Self::ActionConstraint,
        Self::ActionConstraints,
        Self::Invariant,
        Self::Invariants,
        Self::Init,
        Self::Next,
        Self::View,
        Self::Symmetry,
        Self::Specification,
        Self::Property,
        Self::Properties,
        Self::Type,
        Self::TypeConstraint,
        Self::CheckDeadlock,
        Self::Alias,
        Self::Postcondition,
    ];

    /// Return the exact uppercase directive spelling, including any underscores.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "CONSTANT",
            Self::Constants => "CONSTANTS",
            Self::Constraint => "CONSTRAINT",
            Self::Constraints => "CONSTRAINTS",
            Self::ActionConstraint => "ACTION_CONSTRAINT",
            Self::ActionConstraints => "ACTION_CONSTRAINTS",
            Self::Invariant => "INVARIANT",
            Self::Invariants => "INVARIANTS",
            Self::Init => "INIT",
            Self::Next => "NEXT",
            Self::View => "VIEW",
            Self::Symmetry => "SYMMETRY",
            Self::Specification => "SPECIFICATION",
            Self::Property => "PROPERTY",
            Self::Properties => "PROPERTIES",
            Self::Type => "TYPE",
            Self::TypeConstraint => "TYPE_CONSTRAINT",
            Self::CheckDeadlock => "CHECK_DEADLOCK",
            Self::Alias => "ALIAS",
            Self::Postcondition => "POSTCONDITION",
        }
    }

    fn from_word(word: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|keyword| keyword.as_str() == word)
    }
}

/// A directive in source order, with its original singular or plural spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declaration {
    /// The directive keyword, preserving its singular or plural form.
    pub keyword: Keyword,
    /// Range of the keyword alone.
    pub keyword_span: Span,
    /// Payload parsed according to the keyword.
    pub body: Directive,
    /// Range from the keyword through the last token of this directive.
    pub span: Span,
}

/// The payload following a directive keyword.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Directive {
    /// Single name, such as the operator selected by `INIT` or `VIEW`.
    Name(Name),
    /// Names in source order. List sections can be empty and repeat names.
    Names(Vec<Name>),
    /// Assignments and replacements in source order, including repeated targets.
    Constants(Vec<Constant>),
    /// Explicit `TRUE` or `FALSE` and the span of that token.
    CheckDeadlock(Spanned<bool>),
}

/// One constant assignment, operator table entry, or operator replacement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constant {
    /// The assigned name, with any qualification joined by `!`.
    pub target: Name,
    /// Literal arguments in a table entry such as `F(a, b) = value`.
    pub arguments: Vec<Spanned<Literal>>,
    /// The optional module name inside brackets after the assignment operator.
    pub module: Option<Name>,
    /// Range of the `=` or `<-` token.
    pub operator_span: Span,
    /// Right-hand side of the assignment or replacement.
    pub value: ConstantValue,
    /// Range from the start of the target through the right-hand side.
    pub span: Span,
}

/// Right-hand side of a constant entry, distinguished by its operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConstantValue {
    /// Literal assigned with `=`.
    Literal(Spanned<Literal>),
    /// Operator name selected with `<-`.
    Replacement(Name),
}

/// Config literals preserve input order, repeated set members, and TLC's
/// spelling of string escapes. The span includes enclosing quotes or braces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Literal {
    /// Nonnegative decimal integer within the `i32` range.
    Integer(i32),
    /// The value of an uppercase `TRUE` or `FALSE` token.
    Boolean(bool),
    /// Contents between the quotes, including the backslashes of valid escapes.
    String(String),
    /// A bare word in a literal position, carried by name for model binding.
    ModelValue(String),
    /// Set members in source order, each with its own span.
    Set(Vec<Spanned<Self>>),
}

/// The result of parsing configuration syntax. An empty or partial configuration
/// can parse successfully. Use [`Config::behavior`] to require a behavior.
/// Equality includes the source spans, including the end-of-input span.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// All declarations in source order, including empty and repeated list sections.
    pub directives: Vec<Declaration>,
    /// Empty span at the end of the input, after any trailing whitespace or comments.
    pub eof: Span,
}

/// Unresolved behavior names borrowed from a parsed configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Behavior<'a> {
    /// Behavior given by a single `SPECIFICATION` name.
    Specification(&'a Name),
    /// Behavior given by an explicit initial predicate and next-state relation.
    InitNext {
        /// Name supplied by `INIT`.
        init: &'a Name,
        /// Name supplied by `NEXT`.
        next: &'a Name,
    },
}

impl Config {
    /// Select `SPECIFICATION` or the `INIT` and `NEXT` pair for later binding.
    ///
    /// # Errors
    ///
    /// Reports [`ErrorKind::MissingBehavior`] at the end of input when no behavior
    /// is declared, [`ErrorKind::IncompleteBehavior`] on the lone `INIT` or `NEXT`
    /// declaration, or [`ErrorKind::ConflictingBehavior`] on the first declaration
    /// that mixes the two forms.
    pub fn behavior(&self) -> Result<Behavior<'_>, Diagnostic> {
        let mut spec = None;
        let mut init = None;
        let mut next = None;
        for declaration in &self.directives {
            let Directive::Name(name) = &declaration.body else {
                continue;
            };
            match declaration.keyword {
                Keyword::Specification if init.is_none() && next.is_none() => spec = Some(name),
                Keyword::Init if spec.is_none() => init = Some((name, declaration.span)),
                Keyword::Next if spec.is_none() => next = Some((name, declaration.span)),
                Keyword::Specification | Keyword::Init | Keyword::Next => {
                    return Err(Diagnostic {
                        kind: ErrorKind::ConflictingBehavior,
                        span: declaration.span,
                    });
                }
                _ => {}
            }
        }
        match (spec, init, next) {
            (Some(name), _, _) => Ok(Behavior::Specification(name)),
            (None, Some((init, _)), Some((next, _))) => Ok(Behavior::InitNext { init, next }),
            (None, Some((_, span)), None) => Err(Diagnostic {
                kind: ErrorKind::IncompleteBehavior {
                    missing: Keyword::Next,
                },
                span,
            }),
            (None, None, Some((_, span))) => Err(Diagnostic {
                kind: ErrorKind::IncompleteBehavior {
                    missing: Keyword::Init,
                },
                span,
            }),
            (None, None, None) => Err(Diagnostic {
                kind: ErrorKind::MissingBehavior,
                span: self.eof,
            }),
        }
    }
}

/// A precise expectation at the site of a grammar error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expected {
    /// A word in a name position.
    Name,
    /// The uppercase token `TRUE` or `FALSE`.
    Boolean,
    /// An integer, boolean, string, model value, or set literal.
    Literal,
    /// The `=` or `<-` operator after a bare assignment target.
    AssignmentOperator,
    /// The `=` operator after a table entry's arguments.
    Equals,
    /// The `]` ending a module selector.
    CloseBracket,
    /// A comma or the `)` ending a table argument list.
    CommaOrCloseParen,
    /// A comma or the `}` ending a set.
    CommaOrCloseBrace,
}

impl fmt::Display for Expected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Name => "a name",
            Self::Boolean => "TRUE or FALSE",
            Self::Literal => "a literal",
            Self::AssignmentOperator => "'=' or '<-'",
            Self::Equals => "'='",
            Self::CloseBracket => "']'",
            Self::CommaOrCloseParen => "',' or ')'",
            Self::CommaOrCloseBrace => "',' or '}'",
        })
    }
}

/// A lexical, grammar, or behavior selection failure in a configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// A character outside the accepted token grammar.
    UnexpectedCharacter(char),
    /// End of input inside a block comment.
    UnterminatedComment,
    /// End of input or a line break before the closing quote.
    UnterminatedString,
    /// A character following a backslash that the string grammar cannot escape.
    InvalidEscape(char),
    /// A token in directive position that is not a recognized keyword.
    UnknownDirective,
    /// A grammar requirement that the current token or end of input did not meet.
    Expected(Expected),
    /// A decimal integer larger than `i32::MAX`.
    IntegerOutOfRange,
    /// An opening brace beyond the 128-level set nesting limit.
    NestingLimit,
    /// A repeated directive of a kind that can occur only once.
    DuplicateDirective {
        /// The keyword that appeared again.
        keyword: Keyword,
    },
    /// No `SPECIFICATION`, `INIT`, or `NEXT` declaration.
    MissingBehavior,
    /// An explicit behavior with only one of `INIT` and `NEXT`.
    IncompleteBehavior {
        /// The missing member of the pair.
        missing: Keyword,
    },
    /// A `SPECIFICATION` combined with `INIT` or `NEXT`.
    ConflictingBehavior,
}

/// A configuration failure displayed with the line and column of its start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// The check that failed.
    pub kind: ErrorKind,
    /// Range of the offending source, or an empty span at end of input.
    pub span: Span,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: ", self.span.start.line, self.span.start.column)?;
        match self.kind {
            ErrorKind::UnexpectedCharacter(ch) => write!(f, "unexpected character {ch:?}"),
            ErrorKind::UnterminatedComment => f.write_str("unterminated block comment"),
            ErrorKind::UnterminatedString => f.write_str("unterminated string literal"),
            ErrorKind::InvalidEscape(ch) => write!(f, "invalid string escape for {ch:?}"),
            ErrorKind::UnknownDirective => f.write_str("unknown configuration directive"),
            ErrorKind::Expected(expected) => write!(f, "expected {expected}"),
            ErrorKind::IntegerOutOfRange => f.write_str("integer literal is outside the i32 range"),
            ErrorKind::NestingLimit => f.write_str("set literal nesting limit exceeded"),
            ErrorKind::DuplicateDirective { keyword } => {
                write!(f, "duplicate {} directive", keyword.as_str())
            }
            ErrorKind::MissingBehavior => f.write_str("expected SPECIFICATION or INIT and NEXT"),
            ErrorKind::IncompleteBehavior { missing } => {
                write!(f, "explicit behavior requires {}", missing.as_str())
            }
            ErrorKind::ConflictingBehavior => {
                f.write_str("SPECIFICATION conflicts with explicit INIT or NEXT")
            }
        }
    }
}

impl Error for Diagnostic {}

/// Parse a complete UTF-8 configuration string without resolving model names.
///
/// The result preserves declaration order, repeated list entries, and source
/// spans. Behavior selection is available through [`Config::behavior`].
///
/// # Errors
///
/// Returns the first [`Diagnostic`] encountered for invalid tokens or syntax,
/// a duplicate single-use directive, an out-of-range integer, or set nesting
/// deeper than 128 levels.
pub fn parse(source: &str) -> Result<Config, Diagnostic> {
    parser::parse(source)
}
