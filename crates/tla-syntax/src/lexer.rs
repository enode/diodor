use std::iter::FusedIterator;

use crate::{Diagnostic, DiagnosticKind, OperatorKind, Position, Span};

use OperatorKind as Op;

/// Reserved word categories emitted by the lexer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Keyword {
    /// The Boolean literal `TRUE`.
    True,
    /// The Boolean literal `FALSE`.
    False,
    /// Begins an `IF` expression.
    If,
    /// Introduces the `THEN` branch.
    Then,
    /// Introduces the `ELSE` branch.
    Else,
    /// Begins local definitions with `LET`.
    Let,
    /// Introduces the body of a `LET` expression with `IN`.
    In,
    /// Begins guarded alternatives with `CASE`.
    Case,
    /// Introduces the `OTHER` alternative.
    Other,
    /// Begins a `CHOOSE` expression.
    Choose,
    /// Introduces replacements with `EXCEPT`.
    Except,
    /// Begins an anonymous operator with `LAMBDA`.
    Lambda,
    /// The weak fairness prefix `WF_`.
    WeakFairness,
    /// The strong fairness prefix `SF_`.
    StrongFairness,
    /// The `MODULE` header keyword.
    Module,
    /// The `EXTENDS` import keyword.
    Extends,
    /// The singular `CONSTANT` keyword.
    Constant,
    /// The plural `CONSTANTS` keyword.
    Constants,
    /// The singular `VARIABLE` keyword.
    Variable,
    /// The plural `VARIABLES` keyword.
    Variables,
    /// The `RECURSIVE` forward declaration keyword.
    Recursive,
    /// The `LOCAL` visibility modifier.
    Local,
    /// The `INSTANCE` keyword.
    Instance,
    /// The `WITH` substitution keyword.
    With,
    /// A declaration or proof keyword.
    Reserved,
}

/// Lexical categories shared by the expression and module grammars.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TokenKind {
    /// An identifier.
    Identifier,
    /// An integer numeral, including base-prefixed forms.
    Integer,
    /// A decimal numeral with a fractional part.
    Decimal,
    /// A quoted string literal.
    String,
    /// A reserved word or fairness prefix.
    Keyword(Keyword),
    /// An operator or operator alias.
    Operator(OperatorKind),
    /// Opening parenthesis (`(`).
    LeftParen,
    /// Closing parenthesis (`)`).
    RightParen,
    /// Opening brace (`{`).
    LeftBrace,
    /// Closing brace (`}`).
    RightBrace,
    /// Opening square bracket (`[`).
    LeftBracket,
    /// Closing square bracket (`]`).
    RightBracket,
    /// Opening angle delimiter (`<<`).
    TupleOpen,
    /// Closing angle delimiter (`>>`).
    TupleClose,
    /// Closing square action delimiter (`]_`).
    ActionBracketClose,
    /// Closing angle action delimiter (`>>_`).
    ActionTupleClose,
    /// Comma (`,`).
    Comma,
    /// Dot (`.`).
    Dot,
    /// Colon (`:`).
    Colon,
    /// Exclamation mark (`!`).
    Bang,
    /// The previous-value marker in an `EXCEPT` replacement.
    At,
    /// Underscore (`_`).
    Underscore,
    /// Definition separator (`==`).
    Definition,
    /// A run of at least four dashes.
    ModuleDashes,
    /// A run of at least four equals signs.
    ModuleEnd,
    /// Maps-to separator (`|->`).
    MapsTo,
    /// Right arrow (`->`).
    Arrow,
    /// Left arrow (`<-`).
    LeftArrow,
    /// Universal quantifier (`\A`).
    ForAll,
    /// Existential quantifier (`\E`).
    Exists,
    /// Temporal universal quantifier (`\AA`).
    TemporalForAll,
    /// Temporal existential quantifier (`\EE`).
    TemporalExists,
    /// The zero-width end-of-input token.
    Eof,
}

/// A lexical token borrowing its spelling from the source.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Token<'src> {
    /// The lexical category.
    pub kind: TokenKind,
    /// The original source spelling, including delimiters for a string.
    pub text: &'src str,
    /// The exact source range of the spelling.
    pub span: Span,
    /// Whether this token is the first non-comment token on its line.
    pub first_on_line: bool,
}

/// Tokens over a UTF-8 source, followed by a zero-width EOF token.
///
/// Spaces and comments are skipped. Columns count UTF-16 code units with
/// eight-column tab stops. CRLF, LF and lone CR each count as one line break.
/// An error terminates iteration and takes the place of EOF.
#[derive(Debug)]
pub struct Lexer<'src> {
    source: &'src str,
    position: Position,
    last_token_line: usize,
    finished: bool,
}

impl<'src> Lexer<'src> {
    /// Start lexing at the beginning of the UTF-8 source.
    #[must_use]
    pub const fn new(source: &'src str) -> Self {
        Self::new_at(source, Position::START)
    }

    pub(crate) const fn new_at(source: &'src str, position: Position) -> Self {
        Self {
            source,
            position,
            last_token_line: 0,
            finished: false,
        }
    }

    const fn rest(&self) -> &'src str {
        // The offset starts at zero and advances by whole characters.
        self.source.split_at(self.position.offset).1
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.position.offset += ch.len_utf8();
        match ch {
            '\r' | '\n' => {
                if ch == '\r' && self.rest().starts_with('\n') {
                    self.position.offset += 1;
                }
                self.position.line += 1;
                self.position.column = 1;
            }
            '\t' => self.position.column += 8 - (self.position.column - 1) % 8,
            _ => self.position.column += ch.len_utf16(),
        }
        Some(ch)
    }

    fn advance_bytes(&mut self, length: usize) {
        let end = self.position.offset + length;
        while self.position.offset < end {
            self.advance();
        }
    }

    const fn span_from(&self, start: Position) -> Span {
        Span {
            start,
            end: self.position,
        }
    }

    fn skip_trivia(&mut self) -> Result<(), Diagnostic> {
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                self.advance();
            } else if self.rest().starts_with("\\*") {
                while self.peek().is_some_and(|ch| !matches!(ch, '\r' | '\n')) {
                    self.advance();
                }
            } else if self.rest().starts_with("(*") {
                self.skip_block_comment()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_block_comment(&mut self) -> Result<(), Diagnostic> {
        let start = self.position;
        self.advance_bytes(2);
        let mut depth = 1;
        while depth > 0 {
            if self.rest().starts_with("(*") {
                depth += 1;
                self.advance_bytes(2);
            } else if self.rest().starts_with("*)") {
                depth -= 1;
                self.advance_bytes(2);
            } else if self.advance().is_none() {
                return Err(Diagnostic::new(
                    DiagnosticKind::UnterminatedComment,
                    self.span_from(start),
                    "unterminated block comment",
                ));
            }
        }
        Ok(())
    }

    fn string(&mut self) -> Result<TokenKind, Diagnostic> {
        let start = self.position;
        self.advance();
        while let Some(ch) = self.peek() {
            match ch {
                '"' => {
                    self.advance();
                    return Ok(TokenKind::String);
                }
                '\\' => {
                    let escape = self.position;
                    self.advance();
                    if let Some(ch) = self.peek().filter(|ch| !matches!(ch, '\r' | '\n')) {
                        self.advance();
                        if decode_escape(ch).is_some() {
                            continue;
                        }
                        return Err(Diagnostic::new(
                            DiagnosticKind::InvalidEscape,
                            self.span_from(escape),
                            format!("invalid string escape with {ch:?} after the backslash"),
                        ));
                    }
                }
                '\r' | '\n' => break,
                ch if !is_string_character(ch) => {
                    let invalid = self.position;
                    self.advance();
                    return Err(Diagnostic::new(
                        DiagnosticKind::InvalidCharacter,
                        self.span_from(invalid),
                        format!("invalid character {ch:?} in string"),
                    ));
                }
                _ => {
                    self.advance();
                }
            }
        }
        Err(Diagnostic::new(
            DiagnosticKind::UnterminatedString,
            self.span_from(start),
            "unterminated string literal",
        ))
    }

    fn name_or_number(&mut self) -> TokenKind {
        let rest = self.rest();
        if rest.starts_with("WF_") || rest.starts_with("SF_") {
            self.advance_bytes(3);
            return TokenKind::Keyword(if rest.starts_with('W') {
                Keyword::WeakFairness
            } else {
                Keyword::StrongFairness
            });
        }
        let length = rest
            .bytes()
            .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == b'_')
            .count();
        let word = rest.split_at(length).0;
        if word.bytes().any(|ch| ch.is_ascii_alphabetic()) {
            self.advance_bytes(length);
            return word_kind(word);
        }
        if word.starts_with('_') {
            self.advance();
            return TokenKind::Underscore;
        }
        let digits = word.bytes().take_while(u8::is_ascii_digit).count();
        self.number(digits)
    }

    fn number(&mut self, digits: usize) -> TokenKind {
        let rest = self.rest().split_at(digits).1;
        if let [b'.', ch, ..] = rest.as_bytes()
            && ch.is_ascii_digit()
        {
            let decimals = rest
                .split_at(1)
                .1
                .bytes()
                .take_while(u8::is_ascii_digit)
                .count();
            self.advance_bytes(digits + 1 + decimals);
            TokenKind::Decimal
        } else {
            self.advance_bytes(digits);
            TokenKind::Integer
        }
    }

    fn symbol(&mut self) -> Result<TokenKind, Diagnostic> {
        let start = self.position;
        let rest = self.rest();
        if rest.starts_with("*)") {
            self.advance_bytes(2);
            return Err(Diagnostic::new(
                DiagnosticKind::UnmatchedCommentEnd,
                self.span_from(start),
                "block comment terminator without an opening comment",
            ));
        }
        if rest.starts_with("----") || rest.starts_with("====") {
            let first = rest.as_bytes()[0];
            self.advance_bytes(rest.bytes().take_while(|ch| *ch == first).count());
            return Ok(if first == b'-' {
                TokenKind::ModuleDashes
            } else {
                TokenKind::ModuleEnd
            });
        }
        if let [b'\\', base, ..] = rest.as_bytes()
            && let Some(radix) = match base.to_ascii_lowercase() {
                b'b' => Some(2),
                b'o' => Some(8),
                b'h' => Some(16),
                _ => None,
            }
        {
            let digits = rest
                .split_at(2)
                .1
                .chars()
                .take_while(|ch| ch.is_digit(radix))
                .count();
            if digits > 0 {
                self.advance_bytes(2 + digits);
                return Ok(TokenKind::Integer);
            }
        }
        let symbols = if matches!(rest.as_bytes(), [b'\\', ch, ..] if ch.is_ascii_alphabetic()) {
            WORD_SYMBOLS
        } else {
            PUNCTUATION
        };
        if let Some(&(spelling, kind)) = symbols
            .iter()
            .filter(|(spelling, _)| rest.starts_with(spelling))
            .max_by_key(|(spelling, _)| spelling.len())
        {
            self.advance_bytes(spelling.len());
            return Ok(kind);
        }
        let (kind, message) = if let Some(word) = rest.strip_prefix('\\') {
            let length = 1 + word.bytes().take_while(u8::is_ascii_alphabetic).count();
            self.advance_bytes(length);
            (
                DiagnosticKind::UnknownOperator,
                format!("unknown operator {:?}", rest.split_at(length).0),
            )
        } else {
            let ch = self.advance().expect("symbol starts at a character");
            (
                DiagnosticKind::InvalidCharacter,
                format!("invalid character {ch:?}"),
            )
        };
        Err(Diagnostic::new(kind, self.span_from(start), message))
    }

    fn next_token(&mut self) -> Result<Token<'src>, Diagnostic> {
        self.skip_trivia()?;
        let start = self.position;
        let rest = self.rest();
        let kind = match rest.as_bytes() {
            [] => TokenKind::Eof,
            [b'"', ..] => self.string()?,
            [ch, ..] if ch.is_ascii_alphanumeric() || *ch == b'_' => self.name_or_number(),
            [b'.', ch, ..] if ch.is_ascii_digit() => self.number(0),
            _ => self.symbol()?,
        };
        let first_on_line = start.line != self.last_token_line;
        self.last_token_line = start.line;
        Ok(Token {
            kind,
            text: rest.split_at(self.position.offset - start.offset).0,
            span: self.span_from(start),
            first_on_line,
        })
    }
}

impl<'src> Iterator for Lexer<'src> {
    type Item = Result<Token<'src>, Diagnostic>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let token = self.next_token();
        self.finished = !token
            .as_ref()
            .is_ok_and(|token| token.kind != TokenKind::Eof);
        Some(token)
    }
}

impl FusedIterator for Lexer<'_> {}

/// Tokenize an entire source, including EOF, or return its first lexical error.
///
/// # Errors
///
/// Returns a diagnostic for the first unrecognized token, invalid string, or
/// unmatched comment delimiter.
pub fn lex(source: &str) -> Result<Vec<Token<'_>>, Diagnostic> {
    Lexer::new(source).collect()
}

/// Lookahead and consumption over tokens borrowed from a source.
#[derive(Debug)]
pub struct Cursor<'tokens, 'src> {
    tokens: &'tokens [Token<'src>],
    index: usize,
}

impl<'tokens, 'src> Cursor<'tokens, 'src> {
    /// Start at the first token in a slice, with or without an explicit EOF token.
    #[must_use]
    pub const fn new(tokens: &'tokens [Token<'src>]) -> Self {
        Self { tokens, index: 0 }
    }

    /// Copy the current token without advancing, or return `None` at slice end.
    #[must_use]
    pub fn peek(&self) -> Option<Token<'src>> {
        self.peek_n(0)
    }

    /// Copy the token `ahead` positions from the current one, or return `None` beyond the slice.
    #[must_use]
    pub fn peek_n(&self, ahead: usize) -> Option<Token<'src>> {
        self.tokens.get(self.index.checked_add(ahead)?).copied()
    }

    /// Consume and return the current token, or return `None` at slice end.
    pub fn bump(&mut self) -> Option<Token<'src>> {
        let token = self.peek()?;
        self.index += 1;
        Some(token)
    }

    /// The number of tokens consumed.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    pub(crate) fn previous(&self) -> Option<Token<'src>> {
        self.tokens.get(self.index.checked_sub(1)?).copied()
    }

    pub(crate) fn end_position(&self) -> Position {
        self.tokens
            .last()
            .map_or(Position::START, |token| token.span.end)
    }
}

pub(crate) const fn decode_escape(ch: char) -> Option<char> {
    Some(match ch {
        '"' | '\\' => ch,
        't' => '\t',
        'n' => '\n',
        'f' => '\x0c',
        'r' => '\r',
        _ => return None,
    })
}

fn is_string_character(ch: char) -> bool {
    // The pin's generated lexer tests non-Latin-1 characters one UTF-16 unit
    // at a time. Each such unit needs bit 7 set, including surrogate pairs.
    ch != '`'
        && ch
            .encode_utf16(&mut [0; 2])
            .iter()
            .all(|&unit| unit < 0x100 || unit & 0x80 != 0)
}

fn word_kind(word: &str) -> TokenKind {
    TokenKind::Keyword(match word {
        "TRUE" => Keyword::True,
        "FALSE" => Keyword::False,
        "IF" => Keyword::If,
        "THEN" => Keyword::Then,
        "ELSE" => Keyword::Else,
        "LET" => Keyword::Let,
        "IN" => Keyword::In,
        "CASE" => Keyword::Case,
        "OTHER" => Keyword::Other,
        "CHOOSE" => Keyword::Choose,
        "EXCEPT" => Keyword::Except,
        "LAMBDA" => Keyword::Lambda,
        "MODULE" => Keyword::Module,
        "EXTENDS" => Keyword::Extends,
        "CONSTANT" => Keyword::Constant,
        "CONSTANTS" => Keyword::Constants,
        "VARIABLE" => Keyword::Variable,
        "VARIABLES" => Keyword::Variables,
        "RECURSIVE" => Keyword::Recursive,
        "LOCAL" => Keyword::Local,
        "INSTANCE" => Keyword::Instance,
        "WITH" => Keyword::With,
        "DOMAIN" => return Operator(Op::Domain),
        "SUBSET" => return Operator(Op::PowerSet),
        "UNION" => return Operator(Op::BigUnion),
        "ENABLED" => return Operator(Op::Enabled),
        "UNCHANGED" => return Operator(Op::Unchanged),
        "ACTION" | "ASSUME" | "ASSUMPTION" | "AXIOM" | "BY" | "COROLLARY" | "DEF" | "DEFINE"
        | "DEFS" | "HAVE" | "HIDE" | "LEMMA" | "NEW" | "OBVIOUS" | "OMITTED" | "ONLY" | "PICK"
        | "PROOF" | "PROPOSITION" | "PROVE" | "QED" | "STATE" | "SUFFICES" | "TAKE"
        | "TEMPORAL" | "THEOREM" | "USE" | "WITNESS" => Keyword::Reserved,
        _ => return TokenKind::Identifier,
    })
}

use TokenKind::Operator;

const PUNCTUATION: &[(&str, TokenKind)] = &[
    ("(", TokenKind::LeftParen),
    (")", TokenKind::RightParen),
    ("{", TokenKind::LeftBrace),
    ("}", TokenKind::RightBrace),
    ("[", TokenKind::LeftBracket),
    ("]", TokenKind::RightBracket),
    (",", TokenKind::Comma),
    (".", TokenKind::Dot),
    (":", TokenKind::Colon),
    ("!", TokenKind::Bang),
    ("@", TokenKind::At),
    ("==", TokenKind::Definition),
    ("<<", TokenKind::TupleOpen),
    (">>", TokenKind::TupleClose),
    ("]_", TokenKind::ActionBracketClose),
    (">>_", TokenKind::ActionTupleClose),
    ("|->", TokenKind::MapsTo),
    ("->", TokenKind::Arrow),
    ("<-", TokenKind::LeftArrow),
    (r"/\", Operator(Op::And)),
    (r"\/", Operator(Op::Or)),
    ("~", Operator(Op::Not)),
    ("=>", Operator(Op::Implies)),
    ("<=>", Operator(Op::Equivalent)),
    ("=", Operator(Op::Equal)),
    ("#", Operator(Op::NotEqual)),
    ("/=", Operator(Op::NotEqual)),
    ("<", Operator(Op::Less)),
    ("<=", Operator(Op::LessEqual)),
    ("=<", Operator(Op::LessEqual)),
    (">", Operator(Op::Greater)),
    (">=", Operator(Op::GreaterEqual)),
    (r"\", Operator(Op::SetDifference)),
    ("..", Operator(Op::Range)),
    ("+", Operator(Op::Plus)),
    ("-", Operator(Op::Minus)),
    ("*", Operator(Op::Times)),
    ("/", Operator(Op::Divide)),
    ("%", Operator(Op::Remainder)),
    ("^", Operator(Op::Power)),
    ("@@", Operator(Op::Override)),
    (":>", Operator(Op::SingletonMapping)),
    ("$", Operator(Op::Dollar)),
    ("'", Operator(Op::Prime)),
    ("^+", Operator(Op::PostfixPlus)),
    ("^*", Operator(Op::PostfixStar)),
    ("^#", Operator(Op::PostfixHash)),
    ("[]", Operator(Op::Always)),
    ("<>", Operator(Op::Eventually)),
    ("~>", Operator(Op::LeadsTo)),
    ("-.", Operator(Op::Minus)),
    ("...", Operator(Op::Other)),
    ("-+->", Operator(Op::PlusArrow)),
    ("++", Operator(Op::Other)),
    ("--", Operator(Op::Other)),
    ("**", Operator(Op::Other)),
    ("//", Operator(Op::Other)),
    ("^^", Operator(Op::Other)),
    ("%%", Operator(Op::Other)),
    ("$$", Operator(Op::Other)),
    ("##", Operator(Op::Other)),
    ("&&", Operator(Op::Other)),
    ("!!", Operator(Op::Other)),
    ("??", Operator(Op::Other)),
    ("||", Operator(Op::Other)),
    ("&", Operator(Op::Other)),
    ("|", Operator(Op::Other)),
    ("?", Operator(Op::Other)),
    ("<:", Operator(Op::Other)),
    (":=", Operator(Op::Other)),
    ("::=", Operator(Op::Other)),
    ("|-", Operator(Op::Other)),
    ("-|", Operator(Op::Other)),
    ("|=", Operator(Op::Other)),
    ("=|", Operator(Op::Other)),
    ("(+)", Operator(Op::Other)),
    ("(-)", Operator(Op::Other)),
    ("(.)", Operator(Op::Other)),
    ("(/)", Operator(Op::Other)),
    (r"(\X)", Operator(Op::Other)),
];

const WORD_SYMBOLS: &[(&str, TokenKind)] = &[
    (r"\A", TokenKind::ForAll),
    (r"\E", TokenKind::Exists),
    (r"\AA", TokenKind::TemporalForAll),
    (r"\EE", TokenKind::TemporalExists),
    (r"\land", Operator(Op::And)),
    (r"\lor", Operator(Op::Or)),
    (r"\lnot", Operator(Op::Not)),
    (r"\neg", Operator(Op::Not)),
    (r"\equiv", Operator(Op::Equivalent)),
    (r"\leq", Operator(Op::LessEqual)),
    (r"\geq", Operator(Op::GreaterEqual)),
    (r"\in", Operator(Op::In)),
    (r"\notin", Operator(Op::NotIn)),
    (r"\subset", Operator(Op::Subset)),
    (r"\subseteq", Operator(Op::SubsetEqual)),
    (r"\supset", Operator(Op::Superset)),
    (r"\supseteq", Operator(Op::SupersetEqual)),
    (r"\cap", Operator(Op::Intersect)),
    (r"\intersect", Operator(Op::Intersect)),
    (r"\cup", Operator(Op::Union)),
    (r"\union", Operator(Op::Union)),
    (r"\div", Operator(Op::IntegerDivide)),
    (r"\o", Operator(Op::Concat)),
    (r"\circ", Operator(Op::Concat)),
    (r"\cdot", Operator(Op::ActionComposition)),
    (r"\X", Operator(Op::CartesianProduct)),
    (r"\times", Operator(Op::CartesianProduct)),
    (r"\approx", Operator(Op::Other)),
    (r"\asymp", Operator(Op::Other)),
    (r"\bigcirc", Operator(Op::Other)),
    (r"\bullet", Operator(Op::Other)),
    (r"\cong", Operator(Op::Other)),
    (r"\doteq", Operator(Op::Other)),
    (r"\gg", Operator(Op::Other)),
    (r"\ll", Operator(Op::Other)),
    (r"\oplus", Operator(Op::Other)),
    (r"\ominus", Operator(Op::Other)),
    (r"\odot", Operator(Op::Other)),
    (r"\oslash", Operator(Op::Other)),
    (r"\otimes", Operator(Op::Other)),
    (r"\prec", Operator(Op::Other)),
    (r"\preceq", Operator(Op::Other)),
    (r"\propto", Operator(Op::Other)),
    (r"\sim", Operator(Op::Other)),
    (r"\simeq", Operator(Op::Other)),
    (r"\sqcap", Operator(Op::Other)),
    (r"\sqcup", Operator(Op::Other)),
    (r"\sqsubset", Operator(Op::Other)),
    (r"\sqsubseteq", Operator(Op::Other)),
    (r"\sqsupset", Operator(Op::Other)),
    (r"\sqsupseteq", Operator(Op::Other)),
    (r"\star", Operator(Op::Other)),
    (r"\succ", Operator(Op::Other)),
    (r"\succeq", Operator(Op::Other)),
    (r"\uplus", Operator(Op::Other)),
    (r"\wr", Operator(Op::Other)),
];

fn starts_module_header(bytes: &[u8]) -> bool {
    let dashes = bytes.iter().take_while(|&&b| b == b'-').count();
    if dashes < 4 {
        return false;
    }
    let rest = &bytes[dashes..];
    let spaces = rest
        .iter()
        .take_while(|&&b| matches!(b, b' ' | b'\t'))
        .count();
    let after_spaces = &rest[spaces..];
    if !after_spaces.starts_with(b"MODULE") {
        return false;
    }
    matches!(
        after_spaces.get(6),
        None | Some(b' ' | b'\t' | b'\r' | b'\n')
    )
}

fn advance_past_line(bytes: &[u8], pos: &mut Position) {
    while pos.offset < bytes.len() {
        match bytes[pos.offset] {
            b'\r' => {
                pos.offset += 1;
                if bytes.get(pos.offset) == Some(&b'\n') {
                    pos.offset += 1;
                }
                pos.line += 1;
                pos.column = 1;
                break;
            }
            b'\n' => {
                pos.offset += 1;
                pos.line += 1;
                pos.column = 1;
                break;
            }
            _ => pos.offset += 1,
        }
    }
}

fn find_module_start_from(source: &str, mut pos: Position) -> Option<Position> {
    let bytes = source.as_bytes();
    if pos.column > 1 {
        advance_past_line(bytes, &mut pos);
    }
    while pos.offset < bytes.len() {
        while pos.offset < bytes.len() {
            match bytes[pos.offset] {
                b' ' => {
                    pos.offset += 1;
                    pos.column += 1;
                }
                b'\t' => {
                    pos.offset += 1;
                    pos.column += 8 - (pos.column - 1) % 8;
                }
                _ => break,
            }
        }
        if starts_module_header(&bytes[pos.offset..]) {
            return Some(pos);
        }
        advance_past_line(bytes, &mut pos);
    }
    None
}

fn push_module_end<'src>(tokens: &mut Vec<Token<'src>>, token: Token<'src>) {
    let end_pos = token.span.end;
    tokens.push(token);
    tokens.push(Token {
        kind: TokenKind::Eof,
        text: "",
        span: Span::point(end_pos),
        first_on_line: false,
    });
}

/// Lex one TLA+ module starting at `start`, skipping any nested submodules
/// while preserving exact byte spans and line/column positions in `source`.
pub(crate) fn lex_module_at(source: &str, start: Position) -> Result<Vec<Token<'_>>, Diagnostic> {
    let mut tokens = Vec::new();
    let mut nested_depth = 0_usize;
    let mut pending_dashes: Option<Token<'_>> = None;
    for token in Lexer::new_at(source, start) {
        let token = token?;
        if let Some(dashes) = pending_dashes.take() {
            if token.kind == TokenKind::Keyword(Keyword::Module) {
                nested_depth += 1;
                continue;
            }
            if nested_depth == 0 {
                tokens.push(dashes);
            }
        }
        if token.kind == TokenKind::ModuleDashes && !(nested_depth == 0 && tokens.is_empty()) {
            pending_dashes = Some(token);
            continue;
        }
        if token.kind == TokenKind::ModuleEnd {
            if nested_depth > 0 {
                nested_depth -= 1;
                continue;
            }
            push_module_end(&mut tokens, token);
            break;
        }
        if nested_depth == 0 {
            tokens.push(token);
        }
    }
    if let Some(dashes) = pending_dashes
        && nested_depth == 0
    {
        tokens.push(dashes);
    }
    Ok(tokens)
}

/// Lex one TLA+ module, ignoring free-form prose before `---- MODULE` and
/// after the closing `====` while preserving exact byte spans and line/column
/// positions in `source`.
pub(crate) fn lex_module(source: &str) -> Result<Vec<Token<'_>>, Diagnostic> {
    let Some(start) = find_module_start_from(source, Position::START) else {
        return Err(Diagnostic::new(
            DiagnosticKind::ExpectedToken,
            Span::point(Position::START),
            "expected opening module dashes (---- MODULE ...)",
        ));
    };
    lex_module_at(source, start)
}

/// Lex all sibling and nested TLA+ modules in `source` in opening-header order,
/// ignoring free-form prose before/between/after top-level modules while
/// preserving exact byte spans and line/column positions.
pub(crate) fn lex_all_modules(source: &str) -> Result<Vec<(Position, Vec<Token<'_>>)>, Diagnostic> {
    let mut completed: Vec<(Position, Vec<Token<'_>>)> = Vec::new();
    let mut search_pos = Position::START;
    while let Some(start) = find_module_start_from(source, search_pos) {
        let root_idx = completed.len();
        completed.push((start, Vec::new()));
        let mut stack = vec![root_idx];
        let mut pending_dashes: Option<Token<'_>> = None;
        let mut next_search = None;
        for token in Lexer::new_at(source, start) {
            let token = token?;
            if let Some(dashes) = pending_dashes.take() {
                if token.kind == TokenKind::Keyword(Keyword::Module) {
                    let sub_idx = completed.len();
                    completed.push((dashes.span.start, vec![dashes, token]));
                    stack.push(sub_idx);
                    continue;
                }
                if let Some(&top) = stack.last() {
                    completed[top].1.push(dashes);
                }
            }
            if token.kind == TokenKind::ModuleDashes
                && !(stack.len() == 1 && completed[stack[0]].1.is_empty())
            {
                pending_dashes = Some(token);
                continue;
            }
            if token.kind == TokenKind::ModuleEnd {
                let end_pos = token.span.end;
                if let Some(top) = stack.pop() {
                    push_module_end(&mut completed[top].1, token);
                }
                if stack.is_empty() {
                    next_search = Some(end_pos);
                    break;
                }
                continue;
            }
            if let Some(&top) = stack.last() {
                completed[top].1.push(token);
            }
        }
        if let Some(dashes) = pending_dashes
            && let Some(&top) = stack.last()
        {
            completed[top].1.push(dashes);
        }
        match next_search {
            Some(end_pos) => search_pos = end_pos,
            None => break,
        }
    }
    if completed.is_empty() {
        return Err(Diagnostic::new(
            DiagnosticKind::ExpectedToken,
            Span::point(Position::START),
            "expected opening module dashes (---- MODULE ...)",
        ));
    }
    Ok(completed)
}
