use super::{
    Declaration, Definition, Fact, FactKind, Module, ModuleStructure, Signature, Substitution,
    Visibility,
};
use crate::lexer::{lex_all_modules, lex_module};
use crate::operator::{canonical_definition, is_definable_infix};
use crate::{
    Cursor, Diagnostic, DiagnosticKind, Keyword as K, Name, Position, Span, Token, TokenKind as T,
    parse_expression_from,
};

fn scan_tokens(tokens: Vec<Token<'_>>) -> Result<ModuleStructure<'_>, Diagnostic> {
    let module = Scanner {
        tokens: &tokens,
        index: 0,
    }
    .module()?;
    Ok(ModuleStructure { module, tokens })
}

pub(super) fn scan_module(source: &str) -> Result<ModuleStructure<'_>, Diagnostic> {
    scan_tokens(lex_module(source)?)
}

pub(super) fn scan_all_modules(
    source: &str,
) -> Result<Vec<(Position, ModuleStructure<'_>)>, Diagnostic> {
    lex_all_modules(source)?
        .into_iter()
        .map(|(start, tokens)| Ok((start, scan_tokens(tokens)?)))
        .collect()
}

struct Scanner<'tokens, 'src> {
    tokens: &'tokens [Token<'src>],
    index: usize,
}

impl<'src> Scanner<'_, 'src> {
    fn module(mut self) -> Result<Module<'src, ()>, Diagnostic> {
        let start = self.expect(T::ModuleDashes, "opening module dashes")?;
        self.expect(T::Keyword(K::Module), "MODULE")?;
        let name = self.name()?;
        let header_span = start
            .span
            .through(self.expect(T::ModuleDashes, "closing header dashes")?.span);
        let mut extends = Vec::new();
        if self.take(T::Keyword(K::Extends)).is_some() {
            extends.push(self.name()?);
            while self.take(T::Comma).is_some() {
                extends.push(self.name()?);
            }
        }

        let mut declarations = Vec::new();
        while !matches!(self.peek().kind, T::ModuleEnd | T::Eof) {
            let token = self.peek();
            match token.kind {
                T::ModuleDashes => {
                    self.bump();
                    if self.peek().kind == T::Keyword(K::Module) {
                        return Err(unsupported(self.peek(), "nested modules"));
                    }
                }
                T::Keyword(
                    K::Constant | K::Constants | K::Variable | K::Variables | K::Recursive,
                ) => {
                    declarations.push(self.declaration()?);
                }
                T::Identifier | T::Keyword(K::Local | K::Instance) => {
                    declarations.push(self.definition()?);
                }
                _ if fact_kind(token).is_some() => declarations.push(self.fact()?),
                _ => return Err(unsupported(token, "module declaration")),
            }
        }
        let end_span = self.expect(T::ModuleEnd, "module end (====)")?.span;
        self.expect(T::Eof, "end of source after module")?;
        Ok(Module {
            name,
            header_span,
            extends,
            declarations,
            end_span,
        })
    }

    fn declaration(&mut self) -> Result<Declaration<'src, ()>, Diagnostic> {
        let keyword = self.bump();
        let variable = matches!(keyword.kind, T::Keyword(K::Variable | K::Variables));
        let mut symbols = vec![self.signature(!variable)?];
        while self.take(T::Comma).is_some() {
            symbols.push(self.signature(!variable)?);
        }
        let span = keyword.span.through(self.previous().span);
        Ok(match keyword.kind {
            T::Keyword(K::Recursive) => Declaration::Recursive { span, symbols },
            _ if variable => Declaration::Variables { span, symbols },
            _ => Declaration::Constants { span, symbols },
        })
    }

    fn definition(&mut self) -> Result<Declaration<'src, ()>, Diagnostic> {
        let start = self.peek();
        let visibility = if self.take(T::Keyword(K::Local)).is_some() {
            Visibility::Local
        } else {
            Visibility::Exported
        };
        if self.peek().kind == T::Keyword(K::Instance) {
            return self.instance(start, None, Vec::new(), visibility);
        }
        let name = self.name()?;
        if let T::Operator(kind) = self.peek().kind {
            return self.symbolic_definition(start, visibility, name, kind);
        }
        if self.take(T::LeftBracket).is_some() {
            let bounds_start = self.peek().span;
            let mut cursor = Cursor::new(&self.tokens[self.index..]);
            crate::parser::parse_bounds_from(&mut cursor)?;
            self.index += cursor.index();
            let bounds_span = bounds_start.through(self.previous().span);
            self.expect(T::RightBracket, "']' after function bounds")?;
            if self.take(T::Definition).is_none() {
                return Err(expected(self.peek(), "'=='"));
            }
            let body_span = self.body()?;
            return Ok(Declaration::Function {
                name,
                visibility,
                span: start.span.through(body_span),
                bounds_span,
                bounds: Vec::new(),
                body_span,
                body: (),
            });
        }
        let mut parameters = Vec::new();
        if self.take(T::LeftParen).is_some() {
            parameters.push(self.signature(true)?);
            while self.take(T::Comma).is_some() {
                parameters.push(self.signature(true)?);
            }
            self.expect(T::RightParen, "')' after formals")?;
        }
        if self.take(T::Definition).is_none() {
            return Err(expected(self.peek(), "'=='"));
        }
        if self.peek().kind == T::Keyword(K::Instance) {
            return self.instance(start, Some(name), parameters, visibility);
        }
        let body_span = self.body()?;
        Ok(Declaration::Definition(Definition {
            name,
            parameters,
            visibility,
            span: start.span.through(body_span),
            body_span,
            body: (),
        }))
    }

    fn symbolic_definition(
        &mut self,
        start: Token<'src>,
        visibility: Visibility,
        first: Name<'src>,
        kind: crate::OperatorKind,
    ) -> Result<Declaration<'src, ()>, Diagnostic> {
        let op_tok = self.peek();
        let infix = is_definable_infix(kind, op_tok.text);
        let postfix = kind.is_postfix() && kind != crate::OperatorKind::Prime;
        if !infix && !postfix {
            return Err(expected(op_tok, "'=='"));
        }
        self.bump();
        let mut parameters = vec![Signature {
            name: first,
            arity: 0,
            span: first.span,
        }];
        if infix {
            let second = self.name()?;
            parameters.push(Signature {
                name: second,
                arity: 0,
                span: second.span,
            });
        }
        if self.take(T::Definition).is_none() {
            return Err(expected(self.peek(), "'=='"));
        }
        let body_span = self.body()?;
        Ok(Declaration::Definition(Definition {
            name: Name {
                text: canonical_definition(op_tok.text),
                span: op_tok.span,
            },
            parameters,
            visibility,
            span: start.span.through(body_span),
            body_span,
            body: (),
        }))
    }

    fn instance(
        &mut self,
        start: Token<'src>,
        name: Option<Name<'src>>,
        parameters: Vec<Signature<'src>>,
        visibility: Visibility,
    ) -> Result<Declaration<'src, ()>, Diagnostic> {
        self.expect(T::Keyword(K::Instance), "INSTANCE")?;
        let module = self.name()?;
        let mut substitutions = Vec::new();
        if self.take(T::Keyword(K::With)).is_some() {
            substitutions.push(self.substitution()?);
            while self.take(T::Comma).is_some() {
                substitutions.push(self.substitution()?);
            }
        }
        Ok(Declaration::Instance {
            name,
            parameters,
            module,
            visibility,
            span: start.span.through(self.previous().span),
            substitutions,
        })
    }

    fn substitution(&mut self) -> Result<Substitution<'src, ()>, Diagnostic> {
        let target = self.name()?;
        self.expect(T::LeftArrow, "'<-'")?;
        let mut cursor = Cursor::new(&self.tokens[self.index..]);
        let value = parse_expression_from(&mut cursor)?;
        self.index += cursor.index();
        Ok(Substitution {
            target,
            value_span: value.span,
            value: (),
        })
    }

    fn fact(&mut self) -> Result<Declaration<'src, ()>, Diagnostic> {
        let keyword = self.bump();
        let kind = fact_kind(keyword).expect("fact starts with a fact keyword");
        let label = if self.peek().kind == T::Identifier && self.ahead(1) == T::Definition {
            let name = self.name()?;
            self.bump();
            Some(name)
        } else {
            None
        };
        if self.peek().text == "ASSUME" {
            return Err(unsupported(self.peek(), "ASSUME/PROVE fact bodies"));
        }
        let body_span = self.body()?;
        Ok(Declaration::Fact(Fact {
            kind,
            label,
            span: keyword.span.through(body_span),
            body_span,
            body: (),
        }))
    }

    fn signature(&mut self, allow_operator: bool) -> Result<Signature<'src>, Diagnostic> {
        if allow_operator && self.peek().kind == T::Underscore {
            return self.symbolic_signature();
        }
        let name = self.name()?;
        let mut arity = 0;
        if allow_operator && self.take(T::LeftParen).is_some() {
            let mut more = true;
            while more {
                self.expect(T::Underscore, "'_' in operator signature")?;
                arity += 1;
                more = self.take(T::Comma).is_some();
            }
            self.expect(T::RightParen, "')' after operator signature")?;
        }
        Ok(Signature {
            name,
            arity,
            span: name.span.through(self.previous().span),
        })
    }

    /// An operator formal written as a symbol, such as `_ \prec _` or `_^+`.
    fn symbolic_signature(&mut self) -> Result<Signature<'src>, Diagnostic> {
        let start = self.bump();
        let symbol = self.peek();
        let T::Operator(kind) = symbol.kind else {
            return Err(expected(symbol, "an infix or postfix operator"));
        };
        let arity = if is_definable_infix(kind, symbol.text) {
            self.bump();
            if self.take(T::Underscore).is_none() {
                return Err(expected(self.peek(), "'_' in operator signature"));
            }
            2
        } else if kind.is_postfix() && kind != crate::OperatorKind::Prime {
            self.bump();
            1
        } else {
            return Err(expected(symbol, "a definable infix or postfix operator"));
        };
        Ok(Signature {
            name: Name {
                text: canonical_definition(symbol.text),
                span: symbol.span,
            },
            arity,
            span: start.span.through(self.previous().span),
        })
    }

    fn body(&mut self) -> Result<Span, Diagnostic> {
        let start = self.peek();
        let first = self.index;
        let mut delimiters = Vec::new();
        let mut lets = Vec::new();
        while !matches!(self.peek().kind, T::ModuleEnd | T::ModuleDashes | T::Eof) {
            let token = self.peek();
            // Field names can have keyword spellings.
            let qualified = self.index > first && matches!(self.previous().kind, T::Dot | T::Bang);
            // LET heads use the same syntax as module definitions. Only look
            // for module boundaries outside their binding lists and groups.
            if !qualified && lets.is_empty() && delimiters.is_empty() {
                if self.starts_declaration() {
                    break;
                }
                if token.kind == T::Definition {
                    return Err(unsupported(
                        token,
                        "non-identifier definition head or misplaced '=='",
                    ));
                }
            }
            match token.kind {
                T::LeftParen | T::LeftBracket | T::LeftBrace | T::TupleOpen => {
                    delimiters.push(token);
                }
                T::RightParen
                | T::RightBracket
                | T::RightBrace
                | T::TupleClose
                | T::ActionBracketClose
                | T::ActionTupleClose => {
                    if lets
                        .last()
                        .is_some_and(|&(_, depth)| depth == delimiters.len())
                    {
                        return Err(expected(token, "IN for LET"));
                    }
                    if !delimiters
                        .pop()
                        .is_some_and(|open| closes(open.kind, token.kind))
                    {
                        return Err(expected(token, "matching opening delimiter"));
                    }
                }
                T::Keyword(K::Let) if !qualified => lets.push((token, delimiters.len())),
                T::Keyword(K::In) if !qualified => {
                    if lets
                        .last()
                        .is_none_or(|&(_, depth)| depth != delimiters.len())
                    {
                        return Err(expected(token, "LET for IN"));
                    }
                    lets.pop();
                }
                _ => {}
            }
            self.bump();
        }
        self.finish_body(start, first, &lets, &delimiters)
    }

    fn finish_body(
        &self,
        start: Token<'src>,
        first: usize,
        lets: &[(Token<'src>, usize)],
        delimiters: &[Token<'src>],
    ) -> Result<Span, Diagnostic> {
        let end = self.peek();
        if self.index == first {
            return Err(expected(end, "an expression body"));
        }
        if let Some((open, _)) = lets.last() {
            return Err(Diagnostic::new(
                DiagnosticKind::ExpectedToken,
                open.span,
                "LET has no matching IN",
            ));
        }
        if let Some(open) = delimiters.last() {
            return Err(Diagnostic::new(
                DiagnosticKind::ExpectedToken,
                open.span,
                "unclosed expression delimiter",
            ));
        }
        Ok(start.span.through(self.previous().span))
    }

    fn starts_declaration(&self) -> bool {
        let token = self.peek();
        match token.kind {
            T::Keyword(
                K::Constant
                | K::Constants
                | K::Variable
                | K::Variables
                | K::Recursive
                | K::Local
                | K::Instance
                | K::Extends
                | K::Module,
            ) => true,
            T::Keyword(K::Reserved) => {
                fact_kind(token).is_some()
                    || matches!(token.text, "PROOF" | "BY" | "OBVIOUS" | "OMITTED")
            }
            T::Identifier => match self.ahead(1) {
                T::Definition => true,
                T::LeftParen => self.group_followed_by_definition(T::LeftParen, T::RightParen),
                T::LeftBracket => {
                    self.group_followed_by_definition(T::LeftBracket, T::RightBracket)
                }
                T::Operator(kind) => self.symbolic_definition_ahead(kind),
                _ => false,
            },
            _ => false,
        }
    }

    fn symbolic_definition_ahead(&self, kind: crate::OperatorKind) -> bool {
        let Some(&op_tok) = self.tokens.get(self.index + 1) else {
            return false;
        };
        if is_definable_infix(kind, op_tok.text) {
            self.ahead(2) == T::Identifier && self.ahead(3) == T::Definition
        } else if kind.is_postfix() && kind != crate::OperatorKind::Prime {
            self.ahead(2) == T::Definition
        } else {
            false
        }
    }

    fn group_followed_by_definition(&self, open: T, close: T) -> bool {
        let mut depth = 0;
        let group = self.tokens[self.index + 1..].iter();
        for (index, token) in group.enumerate() {
            if token.kind == open {
                depth += 1;
            } else if closes(open, token.kind) {
                depth -= 1;
                if depth == 0 {
                    return token.kind == close && self.ahead(index + 2) == T::Definition;
                }
            } else if matches!(token.kind, T::ModuleDashes | T::ModuleEnd | T::Eof) {
                break;
            }
        }
        false
    }

    fn name(&mut self) -> Result<Name<'src>, Diagnostic> {
        let token = self.expect(T::Identifier, "an identifier")?;
        Ok(Name {
            text: token.text,
            span: token.span,
        })
    }

    const fn peek(&self) -> Token<'src> {
        self.tokens[self.index]
    }

    fn ahead(&self, count: usize) -> T {
        self.tokens
            .get(self.index + count)
            .map_or(T::Eof, |token| token.kind)
    }

    const fn previous(&self) -> Token<'src> {
        self.tokens[self.index - 1]
    }

    const fn bump(&mut self) -> Token<'src> {
        let token = self.peek();
        self.index += 1;
        token
    }

    fn take(&mut self, kind: T) -> Option<Token<'src>> {
        (self.peek().kind == kind).then(|| self.bump())
    }

    fn expect(&mut self, kind: T, spelling: &str) -> Result<Token<'src>, Diagnostic> {
        self.take(kind)
            .ok_or_else(|| expected(self.peek(), spelling))
    }
}

const fn closes(open: T, close: T) -> bool {
    matches!(
        (open, close),
        (T::LeftParen, T::RightParen)
            | (T::LeftBracket, T::RightBracket | T::ActionBracketClose)
            | (T::LeftBrace, T::RightBrace)
            | (T::TupleOpen, T::TupleClose | T::ActionTupleClose)
    )
}

fn fact_kind(token: Token<'_>) -> Option<FactKind> {
    match token.text {
        "ASSUME" | "ASSUMPTION" | "AXIOM" => Some(FactKind::Assumption),
        "THEOREM" | "LEMMA" | "COROLLARY" | "PROPOSITION" => Some(FactKind::Theorem),
        _ => None,
    }
}

fn expected(token: Token<'_>, spelling: &str) -> Diagnostic {
    let found = if token.kind == T::Eof {
        "end of source".into()
    } else {
        format!("{:?}", token.text)
    };
    Diagnostic::new(
        DiagnosticKind::ExpectedToken,
        token.span,
        format!("expected {spelling}, found {found}"),
    )
}

fn unsupported(token: Token<'_>, syntax: &str) -> Diagnostic {
    Diagnostic::new(
        DiagnosticKind::UnsupportedSyntax,
        token.span,
        format!("unsupported {syntax} at {:?}", token.text),
    )
}
