use super::{Parser, is_identifier};
use crate::{
    ActionKind, Diagnostic, DiagnosticKind, Expr, ExprKind, FairnessKind, Keyword, Token, TokenKind,
};

impl<'src> Parser<'_, '_, 'src> {
    pub(super) fn action(
        &mut self,
        column: Option<usize>,
        kind: ActionKind,
        actions: Vec<Expr<'src>>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        let subscript = Box::new(self.subscript(column, false)?);
        Ok(ExprKind::Action {
            kind,
            actions,
            subscript,
        })
    }

    pub(super) fn fairness(
        &mut self,
        column: Option<usize>,
        token: Token<'src>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let kind = if token.kind == TokenKind::Keyword(Keyword::WeakFairness) {
            FairnessKind::Weak
        } else {
            FairnessKind::Strong
        };
        // In WF_f(args)(A), the first parentheses form a call. In
        // WF_f(A), they delimit the action and f is the subscript.
        let call = self
            .visible(column)
            .is_some_and(|token| is_identifier(token.kind))
            && self.subscript_call(column);
        let subscript = Box::new(self.subscript(column, call)?);
        self.expect_kind(
            column,
            TokenKind::LeftParen,
            "'(' before the fairness action",
        )?;
        let action = Box::new(self.expression(column, None)?);
        self.expect_kind(column, TokenKind::RightParen, "')'")?;
        Ok(ExprKind::Fairness {
            kind,
            subscript,
            action,
        })
    }

    fn subscript(&mut self, column: Option<usize>, call: bool) -> Result<Expr<'src>, Diagnostic> {
        if self.visible(column).is_some_and(|token| {
            is_identifier(token.kind)
                || matches!(
                    token.kind,
                    TokenKind::At
                        | TokenKind::LeftParen
                        | TokenKind::LeftBrace
                        | TokenKind::LeftBracket
                        | TokenKind::TupleOpen
                )
        }) {
            return self.with_depth(|parser| parser.atom(column, call, None));
        }
        Err(self.expected(DiagnosticKind::ExpectedExpression, "an action subscript"))
    }

    fn subscript_call(&self, column: Option<usize>) -> bool {
        if !self
            .visible_at(column, 1)
            .is_some_and(|token| token.kind == TokenKind::LeftParen)
        {
            return false;
        }
        let mut open = 1;
        let mut ahead = 2;
        while let Some(token) = self.visible_at(column, ahead) {
            ahead += 1;
            match token.kind {
                TokenKind::LeftParen => open += 1,
                TokenKind::RightParen => {
                    open -= 1;
                    if open == 0 {
                        return self
                            .visible_at(column, ahead)
                            .is_some_and(|token| token.kind == TokenKind::LeftParen);
                    }
                }
                _ => {}
            }
        }
        false
    }
}
