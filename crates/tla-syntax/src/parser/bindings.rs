use super::{Parser, is_identifier, name};
use crate::{
    Binder, Bound, Diagnostic, ExprKind, Name, OperatorKind, QuantifierBindings, QuantifierKind,
    Span, TokenKind,
};

pub(super) const MEMBERSHIP: TokenKind = TokenKind::Operator(OperatorKind::In);

impl<'src> Parser<'_, '_, 'src> {
    pub(super) fn quantifier(
        &mut self,
        column: Option<usize>,
        kind: QuantifierKind,
    ) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let temporal = matches!(
            kind,
            QuantifierKind::TemporalForAll | QuantifierKind::TemporalExists
        );
        let bindings = if !temporal && self.starts_bound(column, true) {
            QuantifierBindings::Bounded(self.bounds(column)?)
        } else {
            QuantifierBindings::Unbounded(self.names(column, false)?)
        };
        self.expect_kind(column, TokenKind::Colon, "':'")?;
        let body = Box::new(self.expression(column, None)?);
        Ok(ExprKind::Quantifier {
            kind,
            bindings,
            body,
        })
    }

    pub(super) fn choose(&mut self, column: Option<usize>) -> Result<ExprKind<'src>, Diagnostic> {
        self.cursor.bump();
        let (binder, _) = self.binder(column, false)?;
        let domain = self
            .take(column, MEMBERSHIP)
            .map(|_| self.expression(column, None).map(Box::new))
            .transpose()?;
        self.expect_kind(column, TokenKind::Colon, "':'")?;
        let predicate = Box::new(self.expression(column, None)?);
        Ok(ExprKind::Choose {
            binder,
            domain,
            predicate,
        })
    }

    pub(super) fn bounds(&mut self, column: Option<usize>) -> Result<Vec<Bound<'src>>, Diagnostic> {
        let mut bounds = vec![self.bound(column, true)?];
        while self.take(column, TokenKind::Comma).is_some() {
            bounds.push(self.bound(column, true)?);
        }
        Ok(bounds)
    }

    pub(super) fn bound(
        &mut self,
        column: Option<usize>,
        shared_names: bool,
    ) -> Result<Bound<'src>, Diagnostic> {
        let (binder, span) = self.binder(column, shared_names)?;
        self.expect_kind(column, MEMBERSHIP, r"'\in'")?;
        let domain = self.expression(column, None)?;
        Ok(Bound {
            span: span.through(domain.span),
            binder,
            domain,
        })
    }

    fn binder(
        &mut self,
        column: Option<usize>,
        shared_names: bool,
    ) -> Result<(Binder<'src>, Span), Diagnostic> {
        let first = self.expect(column, "a binding name or tuple", |token| {
            token.kind == TokenKind::TupleOpen || is_identifier(token.kind)
        })?;
        let binder = if first.kind == TokenKind::TupleOpen {
            let names = self.names(column, true)?;
            let close = self.expect_kind(column, TokenKind::TupleClose, "'>>'")?;
            Binder::Tuple {
                names,
                span: first.span.through(close.span),
            }
        } else {
            let mut names = vec![name(first)];
            if shared_names {
                while self.take(column, TokenKind::Comma).is_some() {
                    names.push(self.identifier_name(column)?);
                }
            }
            Binder::Names(names)
        };
        Ok((binder, first.span.through(self.consumed())))
    }

    pub(super) fn identifier_name(
        &mut self,
        column: Option<usize>,
    ) -> Result<Name<'src>, Diagnostic> {
        self.expect(column, "an identifier", |token| is_identifier(token.kind))
            .map(name)
    }

    pub(super) fn names(
        &mut self,
        column: Option<usize>,
        empty_tuple_allowed: bool,
    ) -> Result<Vec<Name<'src>>, Diagnostic> {
        if empty_tuple_allowed
            && self
                .visible(column)
                .is_some_and(|token| token.kind == TokenKind::TupleClose)
        {
            return Ok(Vec::new());
        }
        let mut names = vec![self.identifier_name(column)?];
        while self.take(column, TokenKind::Comma).is_some() {
            names.push(self.identifier_name(column)?);
        }
        Ok(names)
    }

    /// Look only through a binder head. Parsing speculative expressions here
    /// would confuse an ordinary membership test with a binder's domain.
    pub(super) fn starts_bound(&self, column: Option<usize>, shared_names: bool) -> bool {
        let kind_at = |ahead| self.visible_at(column, ahead).map(|token| token.kind);
        let tuple = kind_at(0) == Some(TokenKind::TupleOpen);
        let mut ahead = usize::from(tuple);
        if !tuple || kind_at(ahead) != Some(TokenKind::TupleClose) {
            if !kind_at(ahead).is_some_and(is_identifier) {
                return false;
            }
            ahead += 1;
            while (tuple || shared_names) && kind_at(ahead) == Some(TokenKind::Comma) {
                if !kind_at(ahead + 1).is_some_and(is_identifier) {
                    return false;
                }
                ahead += 2;
            }
        }
        if tuple {
            if kind_at(ahead) != Some(TokenKind::TupleClose) {
                return false;
            }
            ahead += 1;
        }
        kind_at(ahead) == Some(MEMBERSHIP)
    }
}
