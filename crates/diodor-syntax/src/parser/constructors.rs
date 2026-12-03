use super::{Parser, is_field_name, is_identifier, name, unsupported};
use crate::{
    ActionKind, Diagnostic, DiagnosticKind, ExceptSelector, ExceptUpdate, ExprKind, Keyword,
    OperatorKind, RecordField, Token, TokenKind,
};

impl<'src> Parser<'_, '_, 'src> {
    pub(super) fn set(&mut self, column: Option<usize>) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        if self.take(column, TokenKind::RightBrace).is_some() {
            return Ok(ExprKind::Set(Vec::new()));
        }
        if self.starts_bound(column, false)
            && self.constructor_delimiter(column, TokenKind::Colon, TokenKind::RightBrace)
        {
            let bound = Box::new(self.bound(column, false)?);
            self.expect_kind(column, TokenKind::Colon, "':'")?;
            let predicate = Box::new(self.expression(column, None)?);
            self.expect_kind(column, TokenKind::RightBrace, "'}'")?;
            return Ok(ExprKind::SetFilter { bound, predicate });
        }
        let first = self.expression(column, None)?;
        let kind = if self.take(column, TokenKind::Colon).is_some() {
            ExprKind::SetMap {
                element: Box::new(first),
                bounds: self.bounds(column)?,
            }
        } else {
            let mut items = vec![first];
            while self.take(column, TokenKind::Comma).is_some() {
                items.push(self.expression(column, None)?);
            }
            ExprKind::Set(items)
        };
        self.expect_kind(column, TokenKind::RightBrace, "'}'")?;
        Ok(kind)
    }

    pub(super) fn bracket(
        &mut self,
        column: Option<usize>,
        open: Token<'src>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        if let Some(next) = self.visible_at(column, 1) {
            let record =
                next.kind == TokenKind::MapsTo && self.visible(column).is_some_and(is_field_name);
            let record_set = next.kind == TokenKind::Colon
                && self
                    .visible(column)
                    .is_some_and(|token| is_identifier(token.kind));
            if record || record_set {
                return self.record(column, next.kind);
            }
        }
        // A single bounded head also starts an action such as [x \in S]_v
        // or a function set such as [x \in S -> T]. Decide by its delimiter.
        if self.starts_bound(column, true)
            && self.constructor_delimiter(column, TokenKind::MapsTo, TokenKind::RightBracket)
        {
            let bounds = self.bounds(column)?;
            self.expect_kind(column, TokenKind::MapsTo, "'|->'")?;
            let body = Box::new(self.expression(column, None)?);
            self.expect_kind(column, TokenKind::RightBracket, "']'")?;
            return Ok(ExprKind::Function { bounds, body });
        }
        let target = self.expression(column, None)?;
        let kind = if self.take(column, TokenKind::Arrow).is_some() {
            let range = Box::new(self.expression(column, None)?);
            ExprKind::FunctionSet {
                domain: Box::new(target),
                range,
            }
        } else if self
            .take(column, TokenKind::Keyword(Keyword::Except))
            .is_some()
        {
            let mut updates = vec![self.except_update(column)?];
            while self.take(column, TokenKind::Comma).is_some() {
                updates.push(self.except_update(column)?);
            }
            ExprKind::Except {
                target: Box::new(target),
                updates,
            }
        } else if self.take(column, TokenKind::ActionBracketClose).is_some() {
            return self.action(column, ActionKind::Square, vec![target]);
        } else if self
            .visible(column)
            .is_some_and(|token| token.kind == TokenKind::RightBracket)
        {
            return Err(unsupported(open));
        } else {
            return Err(self.expected(DiagnosticKind::ExpectedToken, "'->', 'EXCEPT', or ']_'"));
        };
        self.expect_kind(column, TokenKind::RightBracket, "']'")?;
        Ok(kind)
    }

    /// Distinguish constructors from membership expressions without parsing
    /// the domain twice. Only separators at this delimiter level count.
    fn constructor_delimiter(
        &self,
        column: Option<usize>,
        separator: TokenKind,
        close: TokenKind,
    ) -> bool {
        let mut nesting = 0;
        let mut binder_colons = 0_usize;
        let mut ahead = 0;
        while let Some(token) = self.visible_at(column, ahead) {
            ahead += 1;
            match token.kind {
                TokenKind::LeftParen
                | TokenKind::LeftBrace
                | TokenKind::LeftBracket
                | TokenKind::TupleOpen => nesting += 1,
                kind if nesting == 0 => {
                    if kind == TokenKind::Colon && binder_colons > 0 {
                        binder_colons -= 1;
                    } else if kind == separator {
                        return true;
                    } else if kind == close || matches!(kind, TokenKind::ActionBracketClose) {
                        return false;
                    } else if separator == TokenKind::Colon
                        && matches!(
                            kind,
                            TokenKind::ForAll
                                | TokenKind::Exists
                                | TokenKind::TemporalForAll
                                | TokenKind::TemporalExists
                                | TokenKind::Keyword(Keyword::Choose)
                        )
                    {
                        binder_colons += 1;
                    }
                }
                TokenKind::RightParen
                | TokenKind::RightBrace
                | TokenKind::RightBracket
                | TokenKind::ActionBracketClose
                | TokenKind::TupleClose
                | TokenKind::ActionTupleClose => nesting -= 1,
                _ => {}
            }
        }
        false
    }

    fn record(
        &mut self,
        column: Option<usize>,
        separator: TokenKind,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        let mut fields = vec![self.record_field(column, separator, true)?];
        while self.take(column, TokenKind::Comma).is_some() {
            fields.push(self.record_field(column, separator, false)?);
        }
        self.expect_kind(column, TokenKind::RightBracket, "']'")?;
        Ok(if separator == TokenKind::MapsTo {
            ExprKind::Record(fields)
        } else {
            ExprKind::RecordSet(fields)
        })
    }

    fn record_field(
        &mut self,
        column: Option<usize>,
        separator: TokenKind,
        first: bool,
    ) -> Result<RecordField<'src>, Diagnostic> {
        let field = self.expect(column, "a field name", |token| {
            is_identifier(token.kind)
                || (first && separator == TokenKind::MapsTo && is_field_name(token))
        })?;
        self.expect_kind(
            column,
            separator,
            if separator == TokenKind::MapsTo {
                "'|->'"
            } else {
                "':'"
            },
        )?;
        Ok(RecordField {
            name: name(field),
            value: self.expression(column, None)?,
        })
    }

    fn except_update(&mut self, column: Option<usize>) -> Result<ExceptUpdate<'src>, Diagnostic> {
        let start = self.expect_kind(column, TokenKind::Bang, "'!'")?.span;
        let mut selectors = Vec::new();
        while let Some(selector) = self.except_selector(column)? {
            selectors.push(selector);
        }
        if selectors.is_empty() {
            return Err(self.expected(DiagnosticKind::ExpectedToken, "an EXCEPT selector"));
        }
        self.expect_kind(column, TokenKind::Operator(OperatorKind::Equal), "'='")?;
        let value = self.expression(column, None)?;
        Ok(ExceptUpdate {
            span: start.through(value.span),
            selectors,
            value,
        })
    }

    fn except_selector(
        &mut self,
        column: Option<usize>,
    ) -> Result<Option<ExceptSelector<'src>>, Diagnostic> {
        if let Some(dot) = self.take(column, TokenKind::Dot) {
            let field = self.expect(column, "a field name", is_field_name)?;
            Ok(Some(ExceptSelector::Field {
                name: name(field),
                span: dot.span.through(field.span),
            }))
        } else if let Some(open) = self.take(column, TokenKind::LeftBracket) {
            let arguments = self.index_arguments(column)?;
            Ok(Some(ExceptSelector::Index {
                arguments,
                span: open.span.through(self.consumed()),
            }))
        } else {
            Ok(None)
        }
    }

    pub(super) fn tuple_or_action(
        &mut self,
        column: Option<usize>,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let mut items = Vec::new();
        if !self.visible(column).is_some_and(|token| {
            matches!(
                token.kind,
                TokenKind::TupleClose | TokenKind::ActionTupleClose
            )
        }) {
            items.push(self.expression(column, None)?);
            while self.take(column, TokenKind::Comma).is_some() {
                items.push(self.expression(column, None)?);
            }
        }
        if self.take(column, TokenKind::ActionTupleClose).is_some() {
            self.action(column, ActionKind::Angle, items)
        } else {
            self.expect_kind(column, TokenKind::TupleClose, "'>>'")?;
            Ok(ExprKind::Tuple(items))
        }
    }
}
