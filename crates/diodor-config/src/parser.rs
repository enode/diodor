use std::collections::HashSet;

use crate::{
    Config, Constant, ConstantValue, Declaration, Diagnostic, Directive, ErrorKind, Expected,
    Keyword, Literal, Name, Position, Span, Spanned,
    lexer::{Lexer, Token, TokenKind},
};

const MAX_SET_DEPTH: usize = 128;

pub(super) fn parse(source: &str) -> Result<Config, Diagnostic> {
    let mut lexer = Lexer::new(source);
    let token = lexer.next();
    let mut parser = Parser {
        lexer,
        token,
        last_end: token.span.start,
    };
    let mut directives = Vec::new();
    let mut singletons = HashSet::new();
    while parser.token.kind != TokenKind::Eof {
        directives.push(parser.directive(&mut singletons)?);
    }
    Ok(Config {
        directives,
        eof: parser.token.span,
    })
}

struct Parser<'a> {
    lexer: Lexer<'a>,
    token: Token<'a>,
    last_end: Position,
}

impl<'a> Parser<'a> {
    fn directive(&mut self, singletons: &mut HashSet<Keyword>) -> Result<Declaration, Diagnostic> {
        let Some(keyword) = self.keyword() else {
            return Err(self.error(ErrorKind::UnknownDirective));
        };
        let keyword_span = self.bump().span;
        let body = match keyword {
            Keyword::Constant | Keyword::Constants => {
                Directive::Constants(self.section(Self::constant)?)
            }
            Keyword::Constraint
            | Keyword::Constraints
            | Keyword::ActionConstraint
            | Keyword::ActionConstraints
            | Keyword::Invariant
            | Keyword::Invariants
            | Keyword::Property
            | Keyword::Properties => Directive::Names(self.section(Self::name)?),
            _ => {
                if !singletons.insert(keyword) {
                    return Err(Diagnostic {
                        kind: ErrorKind::DuplicateDirective { keyword },
                        span: keyword_span,
                    });
                }
                if keyword == Keyword::CheckDeadlock {
                    Directive::CheckDeadlock(self.boolean()?)
                } else {
                    Directive::Name(self.name()?)
                }
            }
        };
        Ok(Declaration {
            keyword,
            keyword_span,
            body,
            span: self.span_from(keyword_span.start),
        })
    }

    fn section<T>(
        &mut self,
        parse_item: fn(&mut Self) -> Result<T, Diagnostic>,
    ) -> Result<Vec<T>, Diagnostic> {
        let mut items = Vec::new();
        while self.token.kind != TokenKind::Eof && self.keyword().is_none() {
            items.push(parse_item(self)?);
        }
        Ok(items)
    }

    fn constant(&mut self) -> Result<Constant, Diagnostic> {
        let mut target = self.name()?;
        while self.eat(TokenKind::Bang) {
            let part = self.name()?;
            target.value.push('!');
            target.value.push_str(&part.value);
            target.span.end = part.span.end;
        }
        let arguments = if self.eat(TokenKind::OpenParen) {
            self.literals(0, TokenKind::CloseParen, Expected::CommaOrCloseParen)?
        } else {
            Vec::new()
        };
        let operator = match self.token.kind {
            TokenKind::Equals => self.bump(),
            TokenKind::Arrow if arguments.is_empty() => self.bump(),
            _ if arguments.is_empty() => return Err(self.expected(Expected::AssignmentOperator)),
            _ => return Err(self.expected(Expected::Equals)),
        };
        let module = if self.eat(TokenKind::OpenBracket) {
            let name = self.name()?;
            self.require(TokenKind::CloseBracket, Expected::CloseBracket)?;
            Some(name)
        } else {
            None
        };
        let value = if operator.kind == TokenKind::Arrow {
            ConstantValue::Replacement(self.name()?)
        } else {
            ConstantValue::Literal(self.literal(0)?)
        };
        Ok(Constant {
            span: self.span_from(target.span.start),
            target,
            arguments,
            module,
            operator_span: operator.span,
            value,
        })
    }

    fn literal(&mut self, depth: usize) -> Result<Spanned<Literal>, Diagnostic> {
        let start = self.token.span.start;
        let value = match self.token.kind {
            TokenKind::Integer(raw) => {
                let number = raw
                    .parse()
                    .map_err(|_| self.error(ErrorKind::IntegerOutOfRange))?;
                self.bump();
                Literal::Integer(number)
            }
            TokenKind::String(raw) => {
                self.bump();
                Literal::String(raw.to_owned())
            }
            TokenKind::Word("TRUE" | "FALSE") => Literal::Boolean(self.boolean()?.value),
            TokenKind::Word(word) => {
                self.bump();
                Literal::ModelValue(word.to_owned())
            }
            TokenKind::OpenBrace => {
                if depth >= MAX_SET_DEPTH {
                    return Err(self.error(ErrorKind::NestingLimit));
                }
                self.bump();
                let items = if self.eat(TokenKind::CloseBrace) {
                    Vec::new()
                } else {
                    self.literals(
                        depth + 1,
                        TokenKind::CloseBrace,
                        Expected::CommaOrCloseBrace,
                    )?
                };
                Literal::Set(items)
            }
            _ => return Err(self.expected(Expected::Literal)),
        };
        Ok(Spanned {
            value,
            span: self.span_from(start),
        })
    }

    fn literals(
        &mut self,
        depth: usize,
        close: TokenKind<'_>,
        expected: Expected,
    ) -> Result<Vec<Spanned<Literal>>, Diagnostic> {
        let mut items = vec![self.literal(depth)?];
        while self.eat(TokenKind::Comma) {
            items.push(self.literal(depth)?);
        }
        self.require(close, expected)?;
        Ok(items)
    }

    fn name(&mut self) -> Result<Name, Diagnostic> {
        let TokenKind::Word(name) = self.token.kind else {
            return Err(self.expected(Expected::Name));
        };
        Ok(Spanned {
            value: name.to_owned(),
            span: self.bump().span,
        })
    }

    fn boolean(&mut self) -> Result<Spanned<bool>, Diagnostic> {
        let value = match self.token.kind {
            TokenKind::Word("TRUE") => true,
            TokenKind::Word("FALSE") => false,
            _ => return Err(self.expected(Expected::Boolean)),
        };
        Ok(Spanned {
            value,
            span: self.bump().span,
        })
    }

    fn keyword(&self) -> Option<Keyword> {
        match self.token.kind {
            TokenKind::Word(word) => Keyword::from_word(word),
            _ => None,
        }
    }

    fn bump(&mut self) -> Token<'a> {
        let token = self.token;
        self.token = self.lexer.next();
        self.last_end = token.span.end;
        token
    }

    fn eat(&mut self, kind: TokenKind<'_>) -> bool {
        if self.token.kind != kind {
            return false;
        }
        self.bump();
        true
    }

    fn require(&mut self, kind: TokenKind<'_>, expected: Expected) -> Result<(), Diagnostic> {
        if !self.eat(kind) {
            return Err(self.expected(expected));
        }
        Ok(())
    }

    const fn span_from(&self, start: Position) -> Span {
        Span {
            start,
            end: self.last_end,
        }
    }

    const fn expected(&self, expected: Expected) -> Diagnostic {
        self.error(ErrorKind::Expected(expected))
    }

    const fn error(&self, kind: ErrorKind) -> Diagnostic {
        let kind = if let TokenKind::Invalid(lexical) = self.token.kind {
            lexical
        } else {
            kind
        };
        Diagnostic {
            kind,
            span: self.token.span,
        }
    }
}
