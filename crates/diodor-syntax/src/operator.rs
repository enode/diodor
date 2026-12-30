/// Operator identities shared by their ASCII spellings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum OperatorKind {
    /// Conjunction (`/\`, `\land`).
    And,
    /// Disjunction (`\/`, `\lor`).
    Or,
    /// Negation (`~`, `\lnot`, `\neg`).
    Not,
    /// Implication (`=>`).
    Implies,
    /// Equivalence (`<=>`, `\equiv`).
    Equivalent,
    /// Equality (`=`).
    Equal,
    /// Inequality (`#`, `/=`).
    NotEqual,
    /// Strict less-than comparison (`<`).
    Less,
    /// Less-than-or-equal comparison (`<=`, `=<`, `\leq`).
    LessEqual,
    /// Strict greater-than comparison (`>`).
    Greater,
    /// Greater-than-or-equal comparison (`>=`, `\geq`).
    GreaterEqual,
    /// Set membership (`\in`).
    In,
    /// Negated membership (`\notin`).
    NotIn,
    /// Strict subset (`\subset`).
    Subset,
    /// Subset or equality (`\subseteq`).
    SubsetEqual,
    /// Strict superset (`\supset`).
    Superset,
    /// Superset or equality (`\supseteq`).
    SupersetEqual,
    /// Set intersection (`\cap`, `\intersect`).
    Intersect,
    /// Binary set union (`\cup`, `\union`).
    Union,
    /// Set difference (`\`).
    SetDifference,
    /// Inclusive range (`..`).
    Range,
    /// Addition (`+`).
    Plus,
    /// Subtraction or unary negation (`-`, `-.`).
    Minus,
    /// Multiplication (`*`).
    Times,
    /// Division (`/`).
    Divide,
    /// Integer division (`\div`).
    IntegerDivide,
    /// Remainder (`%`).
    Remainder,
    /// Exponentiation (`^`).
    Power,
    /// Sequence concatenation (`\o`, `\circ`).
    Concat,
    /// Function override (`@@`).
    Override,
    /// Singleton mapping (`:>`).
    SingletonMapping,
    /// The infix operator spelled `$`.
    Dollar,
    /// Function domain (`DOMAIN`).
    Domain,
    /// Power set (`SUBSET`).
    PowerSet,
    /// Union of a set of sets (`UNION`).
    BigUnion,
    /// Postfix prime (`'`).
    Prime,
    /// The postfix operator spelled `^+`.
    PostfixPlus,
    /// The postfix operator spelled `^*`.
    PostfixStar,
    /// The postfix operator spelled `^#`.
    PostfixHash,
    /// Temporal always (`[]`).
    Always,
    /// Temporal eventually (`<>`).
    Eventually,
    /// Action enabledness (`ENABLED`).
    Enabled,
    /// An unchanged expression (`UNCHANGED`).
    Unchanged,
    /// Temporal leads-to (`~>`).
    LeadsTo,
    /// The temporal operator spelled `-+->`.
    PlusArrow,
    /// Action composition (`\cdot`).
    ActionComposition,
    /// Cartesian product (`\X`, `\times`).
    CartesianProduct,
    /// A recognized operator spelling outside the expression subset.
    Other,
}

#[derive(Clone, Copy)]
pub(crate) struct Binding {
    pub(crate) low: u8,
    pub(crate) high: u8,
    pub(crate) left_associative: bool,
}

impl Binding {
    pub(crate) const fn point(precedence: u8) -> Self {
        Self::new(precedence, precedence, false)
    }

    const fn new(low: u8, high: u8, left_associative: bool) -> Self {
        Self {
            low,
            high,
            left_associative,
        }
    }
}

impl OperatorKind {
    pub(crate) const fn prefix(self) -> Option<Binding> {
        let (low, high) = match self {
            Self::Not => (4, 4),
            Self::BigUnion | Self::PowerSet => (8, 8),
            Self::Domain => (9, 9),
            Self::Minus => (12, 12),
            Self::Always | Self::Eventually | Self::Enabled | Self::Unchanged => (4, 15),
            _ => return None,
        };
        Some(Binding::new(low, high, false))
    }

    // Pinned SANY 1.7.4 operator intervals, in units of ten native points.
    pub(crate) const fn infix(self) -> Option<Binding> {
        let (low, high, left_associative) = match self {
            Self::Implies => (1, 1, false),
            Self::Equivalent | Self::LeadsTo | Self::PlusArrow => (2, 2, false),
            Self::And | Self::Or => (3, 3, true),
            Self::Equal
            | Self::NotEqual
            | Self::Less
            | Self::LessEqual
            | Self::Greater
            | Self::GreaterEqual
            | Self::In
            | Self::NotIn
            | Self::Subset
            | Self::SubsetEqual
            | Self::Superset
            | Self::SupersetEqual => (5, 5, false),
            Self::Override => (6, 6, true),
            Self::SingletonMapping => (7, 7, false),
            Self::SetDifference => (8, 8, false),
            Self::Union | Self::Intersect => (8, 8, true),
            Self::Range => (9, 9, false),
            Self::Dollar => (9, 13, true),
            Self::Plus => (10, 10, true),
            Self::Remainder => (10, 11, false),
            Self::Minus => (11, 11, true),
            Self::Divide | Self::IntegerDivide => (13, 13, false),
            Self::Times | Self::Concat => (13, 13, true),
            Self::Power => (14, 14, false),
            Self::ActionComposition => (5, 14, true),
            Self::CartesianProduct => (10, 13, true),
            _ => return None,
        };
        Some(Binding::new(low, high, left_associative))
    }

    pub(crate) const fn is_postfix(self) -> bool {
        matches!(
            self,
            Self::Prime | Self::PostfixPlus | Self::PostfixStar | Self::PostfixHash
        )
    }
}

/// Pinned SANY 1.7.4 precedence intervals for definable `OperatorKind::Other`
/// infix operators, in units of ten native points.
pub(crate) fn other_infix(text: &str) -> Option<Binding> {
    let (low, high, left_associative) = match text {
        "|-" | "|=" | "-|" | "=|" | ":=" | "::=" | r"\prec" | r"\preceq" | r"\succ"
        | r"\succeq" | r"\sqsubset" | r"\sqsubseteq" | r"\sqsupset" | r"\sqsupseteq" | r"\sim"
        | r"\simeq" | r"\approx" | r"\cong" | r"\doteq" | r"\asymp" | r"\propto" | r"\ll"
        | r"\gg" => (5, 5, false),
        "<:" => (7, 7, false),
        "..." => (9, 9, false),
        "!!" => (9, 13, false),
        "$$" | "??" | "##" | r"\sqcap" | r"\sqcup" | r"\uplus" => (9, 13, true),
        r"\wr" => (9, 14, false),
        "++" | "(+)" | r"\oplus" => (10, 10, true),
        "|" | "||" | "%%" => (10, 11, true),
        "--" | "(-)" | r"\ominus" => (11, 11, true),
        "//" | "(/)" | r"\oslash" => (13, 13, false),
        "&" | "&&" | "**" | "(.)" | r"\odot" | r"(\X)" | r"\otimes" | r"\star" | r"\bigcirc"
        | r"\bullet" => (13, 13, true),
        "^^" => (14, 14, false),
        _ => return None,
    };
    Some(Binding::new(low, high, left_associative))
}

/// Whether a module may define this infix symbol. The others, such as `=` and
/// `\in`, are predefined in every module.
pub(crate) fn is_definable_infix(kind: OperatorKind, text: &str) -> bool {
    use OperatorKind::{
        Concat, Divide, Dollar, Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus,
        Other, Override, Plus, Power, Range, Remainder, SingletonMapping, Subset, Superset,
        SupersetEqual, Times,
    };
    match kind {
        Other => other_infix(text).is_some(),
        Minus => text == "-",
        Concat | Divide | Dollar | Greater | GreaterEqual | IntegerDivide | Less | LessEqual
        | Override | Plus | Power | Range | Remainder | SingletonMapping | Subset | Superset
        | SupersetEqual | Times => true,
        _ => false,
    }
}

/// The one spelling that declares a symbol with several, such as `<=`, `=<`
/// and `\leq`.
pub(crate) fn canonical_definition(text: &str) -> &str {
    match text {
        "<=" | "=<" => r"\leq",
        ">=" => r"\geq",
        r"\circ" => r"\o",
        _ => canonical_other(text),
    }
}

/// Canonical ASCII spelling for parenthesized/LaTeX `Other` operator aliases.
pub(crate) fn canonical_other(text: &str) -> &str {
    match text {
        r"\oplus" => "(+)",
        r"\ominus" => "(-)",
        r"\odot" => "(.)",
        r"\oslash" => "(/)",
        r"\otimes" => r"(\X)",
        _ => text,
    }
}
