use crate::lexer::decode_escape;
use crate::operator::Binding;
use crate::{
    CaseArm, Cursor, Diagnostic, DiagnosticKind, Expr, ExprKind, JunctionItem, Keyword, Name,
    Operator, OperatorKind, QuantifierKind, Span, Token, TokenKind, lex,
};

mod bindings;
mod constructors;
mod definitions;
mod temporal;

/// Parse exactly one expression, allowing leading and trailing trivia.
///
/// # Errors
///
/// Returns the first diagnostic from lexing the complete input, or a parse
/// diagnostic if the tokens do not form one supported expression.
pub fn parse_expression(source: &str) -> Result<Expr<'_>, Diagnostic> {
    let tokens = lex(source)?;
    let mut cursor = Cursor::new(&tokens);
    let expr = parse_expression_from(&mut cursor)?;
    if let Some(token) = cursor.peek().filter(|token| token.kind != TokenKind::Eof) {
        return Err(Diagnostic::new(
            DiagnosticKind::TrailingToken,
            token.span,
            format!("unexpected trailing token {:?}", token.text),
        ));
    }
    Ok(expr)
}

/// Parse an expression from the cursor, leaving the next enclosing-grammar token
/// unconsumed. The caller checks that the expression ends at a valid boundary.
/// Input tokens must be in source order. The cursor can advance on error.
/// End of the slice and an explicit EOF token both mark the end of input.
///
/// # Errors
///
/// Returns a diagnostic for missing, malformed, unsupported, or ambiguous
/// expression syntax. Tokens should come from the lexer.
pub fn parse_expression_from<'src>(
    cursor: &mut Cursor<'_, 'src>,
) -> Result<Expr<'src>, Diagnostic> {
    Parser { cursor, depth: 0 }.expression(None, None)
}

pub(crate) fn parse_bounds_from<'src>(
    cursor: &mut Cursor<'_, 'src>,
) -> Result<Vec<crate::Bound<'src>>, Diagnostic> {
    Parser { cursor, depth: 0 }.bounds(None)
}

struct Parser<'cursor, 'tokens, 'src> {
    cursor: &'cursor mut Cursor<'tokens, 'src>,
    depth: usize,
}

#[derive(Clone, Copy)]
struct Pending<'src> {
    operator: Operator<'src>,
    binding: Binding,
}

impl Pending<'_> {
    fn admits(self, next: Self) -> Result<bool, Diagnostic> {
        if self.binding.high < next.binding.low {
            return Ok(true);
        }
        let same_operator = if self.operator.kind == OperatorKind::Other {
            crate::operator::canonical_other(self.operator.text)
                == crate::operator::canonical_other(next.operator.text)
        } else {
            self.operator.kind == next.operator.kind
        };
        if next.binding.high < self.binding.low || (self.binding.left_associative && same_operator)
        {
            return Ok(false);
        }
        Err(self.conflict(next.operator))
    }

    fn conflict(self, next: Operator<'_>) -> Diagnostic {
        let mut diagnostic = Diagnostic::new(
            DiagnosticKind::PrecedenceConflict,
            next.span,
            format!(
                "precedence conflict between {:?} and {:?}. Use parentheses to disambiguate",
                self.operator.text, next.text
            ),
        );
        diagnostic.related_span = Some(Box::new(self.operator.span));
        diagnostic
    }
}

impl<'src> Parser<'_, '_, 'src> {
    fn expression(
        &mut self,
        column: Option<usize>,
        pending: Option<Pending<'src>>,
    ) -> Result<Expr<'src>, Diagnostic> {
        self.with_depth(|parser| parser.parse_operators(column, pending))
    }

    fn with_depth<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<T, Diagnostic> {
        // A parser frame can hold several partially built AST nodes in debug
        // builds. Bound recursion before entering another grammar production.
        const MAX_DEPTH: usize = 64;
        if self.depth == MAX_DEPTH {
            return Err(self.expected(
                DiagnosticKind::ExpressionDepth,
                "expression depth within 64 levels",
            ));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    fn parse_operators(
        &mut self,
        column: Option<usize>,
        pending: Option<Pending<'src>>,
    ) -> Result<Expr<'src>, Diagnostic> {
        // Bound iterative left-spine chains (a + b + ..., x.a.b..., x[1][2]...)
        // so untrusted flat chains cannot build a deeply nested Box<Expr> spine
        // that overflows the stack on recursive traversal or Drop.
        const MAX_SPINE_DEPTH: usize = 256;
        let mut left = self.atom(column, true, pending)?;
        let mut spine_depth = 0_usize;
        while let Some(token) = self.visible(column) {
            if spine_depth == MAX_SPINE_DEPTH {
                return Err(self.expected(
                    DiagnosticKind::ExpressionDepth,
                    "expression depth within 256 chained operators",
                ));
            }
            let start = left.span;
            let kind = match token.kind {
                TokenKind::Operator(kind) => {
                    match self.parse_operator_token(token, kind, left, column, pending)? {
                        Ok(expr_kind) => expr_kind,
                        Err(unchanged) => {
                            left = unchanged;
                            break;
                        }
                    }
                }
                TokenKind::LeftBracket => {
                    self.cursor.bump();
                    let arguments = self.index_arguments(column)?;
                    ExprKind::Index {
                        target: Box::new(left),
                        arguments,
                    }
                }
                TokenKind::Dot => {
                    self.cursor.bump();
                    let field = self.expect(column, "a field name", is_field_name)?;
                    ExprKind::Field {
                        target: Box::new(left),
                        field: name(field),
                    }
                }
                TokenKind::Bang => {
                    self.cursor.bump();
                    self.qualified_suffix(column, left)?
                }
                _ => break,
            };
            left = Expr {
                span: start.through(self.consumed()),
                kind,
            };
            spine_depth += 1;
        }
        Ok(left)
    }

    fn qualified_suffix(
        &mut self,
        column: Option<usize>,
        left: Expr<'src>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        let member = self.identifier_name(column)?;
        let arguments = if self.take(column, TokenKind::LeftParen).is_some() {
            self.list(
                column,
                TokenKind::RightParen,
                "')'",
                Self::operator_argument,
            )?
        } else {
            Vec::new()
        };
        Ok(ExprKind::Qualified {
            qualifier: Box::new(left),
            name: member,
            arguments,
        })
    }

    fn parse_operator_token(
        &mut self,
        token: Token<'src>,
        kind: OperatorKind,
        left: Expr<'src>,
        column: Option<usize>,
        pending: Option<Pending<'src>>,
    ) -> Result<Result<ExprKind<'src>, Expr<'src>>, Diagnostic> {
        let operator = operator(token, kind);
        if kind.is_postfix() {
            let next = Pending {
                operator,
                binding: Binding::point(15),
            };
            if let Some(outer) = pending
                && !outer.admits(next)?
            {
                return Ok(Err(left));
            }
            self.cursor.bump();
            Ok(Ok(ExprKind::Postfix {
                operator,
                operand: Box::new(left),
            }))
        } else if let Some(binding) = infix(operator) {
            let next = Pending { operator, binding };
            // After a tighter operator has reduced, the same incoming
            // operator must be compared with the next pending one.
            if let Some(outer) = pending
                && !outer.admits(next)?
            {
                return Ok(Err(left));
            }
            self.cursor.bump();
            let right = self.expression(column, Some(next))?;
            Ok(Ok(binary(left, operator, right)))
        } else if kind == OperatorKind::Other || token.text == "-." {
            Err(unsupported(token))
        } else {
            Ok(Err(left))
        }
    }

    fn atom(
        &mut self,
        column: Option<usize>,
        allow_call: bool,
        pending: Option<Pending<'src>>,
    ) -> Result<Expr<'src>, Diagnostic> {
        let Some(token) = self.visible(column) else {
            return Err(self.expected(DiagnosticKind::ExpectedExpression, "an expression"));
        };
        let kind = match token.kind {
            kind if is_identifier(kind) => self.identifier_or_call(column, token, allow_call)?,
            TokenKind::At => {
                self.cursor.bump();
                ExprKind::At
            }
            TokenKind::Integer => {
                self.cursor.bump();
                ExprKind::Integer(token.text)
            }
            TokenKind::Decimal => {
                self.cursor.bump();
                ExprKind::Decimal(token.text)
            }
            TokenKind::String => {
                self.cursor.bump();
                ExprKind::String(string_value(token)?.into())
            }
            TokenKind::LeftParen => {
                self.cursor.bump();
                let inner = self.expression(column, None)?;
                self.expect_kind(column, TokenKind::RightParen, "')'")?;
                ExprKind::Group(Box::new(inner))
            }
            TokenKind::TupleOpen => self.tuple_or_action(column)?,
            TokenKind::LeftBrace => self.set(column)?,
            TokenKind::LeftBracket => self.bracket(column, token)?,
            TokenKind::ForAll => self.quantifier(column, QuantifierKind::ForAll)?,
            TokenKind::Exists => self.quantifier(column, QuantifierKind::Exists)?,
            TokenKind::TemporalForAll => self.quantifier(column, QuantifierKind::TemporalForAll)?,
            TokenKind::TemporalExists => self.quantifier(column, QuantifierKind::TemporalExists)?,
            TokenKind::Keyword(Keyword::Choose) => self.choose(column)?,
            TokenKind::Keyword(Keyword::Case) => self.case(column)?,
            TokenKind::Keyword(Keyword::Let) => self.let_in(column)?,
            TokenKind::Keyword(Keyword::WeakFairness | Keyword::StrongFairness) => {
                self.fairness(column, token)?
            }
            TokenKind::Keyword(Keyword::If) => self.conditional(column)?,
            TokenKind::Operator(kind) if is_bullet(token) => self.junction(token, kind)?,
            TokenKind::Operator(kind)
                if token.text == "-."
                    || trailing_symbol(token).is_some() && kind != OperatorKind::Minus =>
            {
                self.cursor.bump();
                ExprKind::OperatorArgument(operator(token, kind))
            }
            TokenKind::Operator(kind) => self.prefix_operator(column, token, kind, pending)?,
            TokenKind::Keyword(Keyword::Lambda | Keyword::Instance) | TokenKind::Bang => {
                return Err(unsupported(token));
            }
            _ => return Err(self.expected(DiagnosticKind::ExpectedExpression, "an expression")),
        };
        Ok(Expr {
            span: token.span.through(self.consumed()),
            kind,
        })
    }

    fn identifier_or_call(
        &mut self,
        column: Option<usize>,
        token: Token<'src>,
        allow_call: bool,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        if allow_call && self.take(column, TokenKind::LeftParen).is_some() {
            let arguments = self.list(
                column,
                TokenKind::RightParen,
                "')'",
                Self::operator_argument,
            )?;
            Ok(ExprKind::Call {
                name: name(token),
                arguments,
            })
        } else {
            Ok(identifier(token))
        }
    }

    fn prefix_operator(
        &mut self,
        column: Option<usize>,
        token: Token<'src>,
        kind: OperatorKind,
        pending: Option<Pending<'src>>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        let Some(binding) = kind.prefix() else {
            return Err(unsupported(token));
        };
        let operator = operator(token, kind);
        // SANY treats a minus in operand position as a mixfix operator.
        // A strictly tighter operator on its left makes the use ambiguous.
        if kind == OperatorKind::Minus
            && let Some(outer) = pending
            && outer.binding.low > binding.high
        {
            return Err(outer.conflict(operator));
        }
        self.cursor.bump();
        let operand = self.expression(column, Some(Pending { operator, binding }))?;
        Ok(ExprKind::Prefix {
            operator,
            operand: Box::new(operand),
        })
    }

    fn conditional(&mut self, column: Option<usize>) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let condition = Box::new(self.expression(column, None)?);
        self.expect_kind(column, TokenKind::Keyword(Keyword::Then), "'THEN'")?;
        let then_branch = Box::new(self.expression(column, None)?);
        self.expect_kind(column, TokenKind::Keyword(Keyword::Else), "'ELSE'")?;
        let else_branch = Box::new(self.expression(column, None)?);
        Ok(ExprKind::If {
            condition,
            then_branch,
            else_branch,
        })
    }

    fn case(&mut self, column: Option<usize>) -> Result<ExprKind<'src>, Diagnostic> {
        const SEPARATOR: TokenKind = TokenKind::Operator(OperatorKind::Always);
        self.cursor.bump();
        let mut arms = vec![self.case_arm(column)?];
        let mut other = None;
        while self.take(column, SEPARATOR).is_some() {
            if self
                .take(column, TokenKind::Keyword(Keyword::Other))
                .is_some()
            {
                self.expect_kind(column, TokenKind::Arrow, "'->'")?;
                other = Some(Box::new(self.expression(column, None)?));
                break;
            }
            arms.push(self.case_arm(column)?);
        }
        Ok(ExprKind::Case { arms, other })
    }

    fn case_arm(&mut self, column: Option<usize>) -> Result<CaseArm<'src>, Diagnostic> {
        let condition = self.expression(column, None)?;
        self.expect_kind(column, TokenKind::Arrow, "'->'")?;
        let value = self.expression(column, None)?;
        Ok(CaseArm { condition, value })
    }

    fn junction(
        &mut self,
        marker: Token<'src>,
        kind: OperatorKind,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        let column = marker.span.start.column;
        let mut items = Vec::new();
        let mut current = Some(marker);
        while let Some(marker) = current {
            self.cursor.bump();
            items.push(JunctionItem {
                marker: operator(marker, kind),
                operand: self.expression(Some(column), None)?,
            });
            current = self.cursor.peek().filter(|token| {
                token.text == marker.text
                    && token.span.start.column == column
                    && token.first_on_line
            });
        }
        Ok(ExprKind::Junction { kind, items })
    }

    fn index_arguments(&mut self, column: Option<usize>) -> Result<Vec<Expr<'src>>, Diagnostic> {
        self.list(column, TokenKind::RightBracket, "']'", |parser, column| {
            parser.expression(column, None)
        })
    }

    fn list(
        &mut self,
        column: Option<usize>,
        close: TokenKind,
        spelling: &str,
        mut item: impl FnMut(&mut Self, Option<usize>) -> Result<Expr<'src>, Diagnostic>,
    ) -> Result<Vec<Expr<'src>>, Diagnostic> {
        let mut items = vec![item(self, column)?];
        while self.take(column, TokenKind::Comma).is_some() {
            items.push(item(self, column)?);
        }
        self.expect_kind(column, close, spelling)?;
        Ok(items)
    }

    fn visible(&self, column: Option<usize>) -> Option<Token<'src>> {
        self.visible_at(column, 0)
    }

    fn visible_at(&self, column: Option<usize>, ahead: usize) -> Option<Token<'src>> {
        // A junction bounds even an item that is inside parentheses or an IF.
        self.cursor.peek_n(ahead).filter(|token| {
            token.kind != TokenKind::Eof
                && column.is_none_or(|column| token.span.start.column > column)
        })
    }

    fn take(&mut self, column: Option<usize>, kind: TokenKind) -> Option<Token<'src>> {
        self.visible(column).filter(|token| token.kind == kind)?;
        self.cursor.bump()
    }

    fn expect_kind(
        &mut self,
        column: Option<usize>,
        kind: TokenKind,
        spelling: &str,
    ) -> Result<Token<'src>, Diagnostic> {
        self.expect(column, spelling, |token| token.kind == kind)
    }

    fn expect(
        &mut self,
        column: Option<usize>,
        expected: &str,
        matches: impl FnOnce(Token<'src>) -> bool,
    ) -> Result<Token<'src>, Diagnostic> {
        if let Some(token) = self.visible(column)
            && matches(token)
        {
            self.cursor.bump();
            return Ok(token);
        }
        Err(self.expected(DiagnosticKind::ExpectedToken, expected))
    }

    fn expected(&self, kind: DiagnosticKind, expected: &str) -> Diagnostic {
        match self
            .cursor
            .peek()
            .filter(|token| token.kind != TokenKind::Eof)
        {
            Some(token) => Diagnostic::new(
                kind,
                token.span,
                format!("expected {expected}, found {:?}", token.text),
            ),
            None => Diagnostic::new(
                kind,
                Span::point(self.cursor.end_position()),
                format!("expected {expected}, found end of input"),
            ),
        }
    }

    fn consumed(&self) -> Span {
        self.cursor
            .previous()
            .expect("the current expression consumed a token")
            .span
    }
}

const fn name(token: Token<'_>) -> Name<'_> {
    Name {
        text: token.text,
        span: token.span,
    }
}

const fn operator(token: Token<'_>, kind: OperatorKind) -> Operator<'_> {
    Operator {
        kind,
        text: token.text,
        span: token.span,
    }
}

const fn is_identifier(kind: TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Identifier | TokenKind::Keyword(Keyword::True | Keyword::False)
    )
}

const fn identifier(token: Token<'_>) -> ExprKind<'_> {
    match token.kind {
        TokenKind::Keyword(Keyword::True) => ExprKind::Boolean(true),
        TokenKind::Keyword(Keyword::False) => ExprKind::Boolean(false),
        _ => ExprKind::Identifier(token.text),
    }
}

fn is_field_name(token: Token<'_>) -> bool {
    is_identifier(token.kind)
        || token
            .text
            .bytes()
            .all(|ch| ch.is_ascii_alphabetic() || ch == b'_')
            && token.text.bytes().any(|ch| ch.is_ascii_alphabetic())
}

fn is_bullet(token: Token<'_>) -> bool {
    matches!(token.text, r"/\" | r"\/")
}

fn infix(operator: Operator<'_>) -> Option<Binding> {
    if operator.text == "-." {
        return None;
    }
    if operator.kind == OperatorKind::Other {
        return crate::operator::other_infix(operator.text);
    }
    operator.kind.infix()
}

fn trailing_symbol(token: Token<'_>) -> Option<Operator<'_>> {
    let TokenKind::Operator(kind) = token.kind else {
        return None;
    };
    let operator = operator(token, kind);
    (kind != OperatorKind::CartesianProduct && (kind.is_postfix() || infix(operator).is_some()))
        .then_some(operator)
}

fn binary<'src>(left: Expr<'src>, operator: Operator<'src>, right: Expr<'src>) -> ExprKind<'src> {
    if operator.kind == OperatorKind::CartesianProduct {
        let (mut factors, mut operators) = match left.kind {
            ExprKind::CartesianProduct { factors, operators } => (factors, operators),
            _ => (vec![left], Vec::new()),
        };
        factors.push(right);
        operators.push(operator);
        ExprKind::CartesianProduct { factors, operators }
    } else {
        ExprKind::Binary {
            left: Box::new(left),
            operator,
            right: Box::new(right),
        }
    }
}

fn unsupported(token: Token<'_>) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::UnsupportedSyntax,
        token.span,
        format!("unsupported expression syntax at {:?}", token.text),
    )
}

fn string_value(token: Token<'_>) -> Result<String, Diagnostic> {
    let contents = token
        .text
        .strip_prefix('"')
        .and_then(|text| text.strip_suffix('"'));
    let Some(contents) = contents else {
        return Err(Diagnostic::new(
            DiagnosticKind::UnterminatedString,
            token.span,
            "unterminated string literal",
        ));
    };
    let mut value = String::with_capacity(contents.len());
    let mut chars = contents.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let escaped = chars.next().and_then(decode_escape).ok_or_else(|| {
                Diagnostic::new(
                    DiagnosticKind::InvalidEscape,
                    token.span,
                    "invalid string escape",
                )
            })?;
            value.push(escaped);
        } else {
            value.push(ch);
        }
    }
    Ok(value)
}
