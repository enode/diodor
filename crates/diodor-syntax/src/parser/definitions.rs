use crate::operator::is_definable_infix;

use super::{Parser, infix, is_identifier, name, operator, trailing_symbol};
use crate::{
    Diagnostic, DiagnosticKind, Expr, ExprKind, FormalParameter, Keyword, LocalDefinition,
    LocalDefinitionKind, Name, Operator, OperatorKind, OperatorName, Token, TokenKind,
};

impl<'src> Parser<'_, '_, 'src> {
    pub(super) fn let_in(&mut self, column: Option<usize>) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let mut definitions = vec![self.local_definition(column)?];
        while self.take(column, TokenKind::Keyword(Keyword::In)).is_none() {
            definitions.push(self.local_definition(column)?);
        }
        let body = Box::new(self.expression(column, None)?);
        Ok(ExprKind::Let { definitions, body })
    }

    fn local_definition(
        &mut self,
        column: Option<usize>,
    ) -> Result<LocalDefinition<'src>, Diagnostic> {
        let Some(first) = self.visible(column) else {
            return Err(self.expected(DiagnosticKind::ExpectedToken, "a LET definition or 'IN'"));
        };
        let kind = if self
            .take(column, TokenKind::Keyword(Keyword::Recursive))
            .is_some()
        {
            LocalDefinitionKind::Recursive(self.formals(column)?)
        } else {
            let local = self
                .take(column, TokenKind::Keyword(Keyword::Local))
                .is_some();
            if self
                .take(column, TokenKind::Keyword(Keyword::Instance))
                .is_some()
            {
                self.local_instance(column, None, Vec::new())?
            } else if self
                .visible(column)
                .is_some_and(|token| is_identifier(token.kind))
                && self
                    .visible_at(column, 1)
                    .is_some_and(|token| token.kind == TokenKind::LeftBracket)
            {
                let name = self.identifier_name(column)?;
                self.cursor.bump();
                let bounds = self.bounds(column)?;
                self.expect_kind(column, TokenKind::RightBracket, "']'")?;
                let body = self.definition_body(column)?;
                LocalDefinitionKind::Function {
                    name,
                    bounds,
                    local,
                    body,
                }
            } else {
                let (name, parameters) = self.operator_head(column)?;
                self.expect_kind(column, TokenKind::Definition, "'=='")?;
                if self
                    .take(column, TokenKind::Keyword(Keyword::Instance))
                    .is_some()
                {
                    let OperatorName::Named(inst_name) = name else {
                        return Err(self.expected(
                            DiagnosticKind::ExpectedToken,
                            "an identifier before '== INSTANCE'",
                        ));
                    };
                    self.local_instance(column, Some(inst_name), parameters)?
                } else {
                    let body = self.expression(column, None)?;
                    LocalDefinitionKind::Operator {
                        name,
                        parameters,
                        local,
                        body,
                    }
                }
            }
        };
        Ok(LocalDefinition {
            kind,
            span: first.span.through(self.consumed()),
        })
    }

    fn definition_body(&mut self, column: Option<usize>) -> Result<Expr<'src>, Diagnostic> {
        self.expect_kind(column, TokenKind::Definition, "'=='")?;
        self.expression(column, None)
    }

    fn local_instance(
        &mut self,
        column: Option<usize>,
        name: Option<Name<'src>>,
        parameters: Vec<FormalParameter<'src>>,
    ) -> Result<LocalDefinitionKind<'src>, Diagnostic> {
        let module = self.identifier_name(column)?;
        let mut substitutions = Vec::new();
        if self
            .take(column, TokenKind::Keyword(Keyword::With))
            .is_some()
        {
            // bound: each iteration consumes a target, '<-', and an expression, stopping when no comma follows.
            loop {
                let target = self.identifier_name(column)?;
                self.expect_kind(column, TokenKind::LeftArrow, "'<-'")?;
                let value = self.expression(column, None)?;
                substitutions.push((target, value));
                if self.take(column, TokenKind::Comma).is_none() {
                    break;
                }
            }
        }
        Ok(LocalDefinitionKind::Instance {
            name,
            parameters,
            module,
            substitutions,
        })
    }

    fn operator_head(
        &mut self,
        column: Option<usize>,
    ) -> Result<(OperatorName<'src>, Vec<FormalParameter<'src>>), Diagnostic> {
        if let Some(operator) = self.visible(column).and_then(definable_prefix) {
            self.cursor.bump();
            let parameter = value_parameter(self.identifier_name(column)?);
            return Ok((OperatorName::Symbolic(operator), vec![parameter]));
        }
        let head = self.identifier_name(column)?;
        let parameters = if self.take(column, TokenKind::LeftParen).is_some() {
            let parameters = self.formals(column)?;
            self.expect_kind(column, TokenKind::RightParen, "')'")?;
            parameters
        } else if let Some(operator) = self.visible(column).and_then(definable_trailing) {
            self.cursor.bump();
            let mut parameters = vec![value_parameter(head)];
            if infix(operator).is_some() {
                parameters.push(value_parameter(self.identifier_name(column)?));
            }
            return Ok((OperatorName::Symbolic(operator), parameters));
        } else {
            Vec::new()
        };
        Ok((OperatorName::Named(head), parameters))
    }

    fn formals(&mut self, column: Option<usize>) -> Result<Vec<FormalParameter<'src>>, Diagnostic> {
        let mut params = vec![self.formal(column)?];
        while self.take(column, TokenKind::Comma).is_some() {
            params.push(self.formal(column)?);
        }
        Ok(params)
    }

    fn formal(&mut self, column: Option<usize>) -> Result<FormalParameter<'src>, Diagnostic> {
        let expected = "an operator or parameter declaration";
        let Some(first) = self.visible(column) else {
            return Err(self.expected(DiagnosticKind::ExpectedToken, expected));
        };
        let (name, arity) = if is_identifier(first.kind) {
            self.cursor.bump();
            let arity = if self.take(column, TokenKind::LeftParen).is_some() {
                self.expect_kind(column, TokenKind::Underscore, "'_'")?;
                let mut arity = 1;
                while self.take(column, TokenKind::Comma).is_some() {
                    self.expect_kind(column, TokenKind::Underscore, "'_'")?;
                    arity += 1;
                }
                self.expect_kind(column, TokenKind::RightParen, "')'")?;
                arity
            } else {
                0
            };
            (OperatorName::Named(name(first)), arity)
        } else if first.kind == TokenKind::Underscore {
            self.cursor.bump();
            let operator = self
                .visible(column)
                .and_then(definable_trailing)
                .ok_or_else(|| {
                    self.expected(
                        DiagnosticKind::ExpectedToken,
                        "an infix or postfix operator",
                    )
                })?;
            self.cursor.bump();
            let arity = if infix(operator).is_some() {
                self.expect_kind(column, TokenKind::Underscore, "'_'")?;
                2
            } else {
                1
            };
            (OperatorName::Symbolic(operator), arity)
        } else if let Some(operator) = definable_prefix(first) {
            self.cursor.bump();
            self.expect_kind(column, TokenKind::Underscore, "'_'")?;
            (OperatorName::Symbolic(operator), 1)
        } else {
            return Err(self.expected(DiagnosticKind::ExpectedToken, expected));
        };
        Ok(FormalParameter {
            name,
            arity,
            span: first.span.through(self.consumed()),
        })
    }

    pub(super) fn operator_argument(
        &mut self,
        column: Option<usize>,
    ) -> Result<Expr<'src>, Diagnostic> {
        if let Some(lambda) = self.take(column, TokenKind::Keyword(Keyword::Lambda)) {
            let parameters = self.names(column, false)?;
            self.expect_kind(column, TokenKind::Colon, "':'")?;
            let body = Box::new(self.expression(column, None)?);
            return Ok(Expr {
                span: lambda.span.through(body.span),
                kind: ExprKind::Lambda { parameters, body },
            });
        }
        if let Some(operator) = self
            .visible(column)
            .and_then(|token| prefix_symbol(token).or_else(|| trailing_symbol(token)))
            && self
                .visible_at(column, 1)
                .is_some_and(|next| matches!(next.kind, TokenKind::Comma | TokenKind::RightParen))
        {
            self.cursor.bump();
            return Ok(Expr {
                kind: ExprKind::OperatorArgument(operator),
                span: operator.span,
            });
        }
        self.expression(column, None)
    }
}

const fn value_parameter(name: Name<'_>) -> FormalParameter<'_> {
    FormalParameter {
        name: OperatorName::Named(name),
        arity: 0,
        span: name.span,
    }
}

/// A prefix symbol that a specification may define: only unary minus.
fn definable_prefix(token: Token<'_>) -> Option<Operator<'_>> {
    prefix_symbol(token).filter(|operator| operator.kind == OperatorKind::Minus)
}

/// An infix or postfix symbol that a specification may define. The others,
/// such as `=`, are predefined.
fn definable_trailing(token: Token<'_>) -> Option<Operator<'_>> {
    trailing_symbol(token).filter(|operator| {
        is_definable_infix(operator.kind, operator.text)
            || operator.kind.is_postfix() && operator.kind != OperatorKind::Prime
    })
}

fn prefix_symbol(token: Token<'_>) -> Option<Operator<'_>> {
    let TokenKind::Operator(kind) = token.kind else {
        return None;
    };
    (kind.prefix().is_some() && (kind != OperatorKind::Minus || token.text == "-."))
        .then(|| operator(token, kind))
}
