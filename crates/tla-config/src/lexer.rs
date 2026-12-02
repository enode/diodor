use crate::{ErrorKind, Position, Span};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenKind<'a> {
    Word(&'a str),
    Integer(&'a str),
    String(&'a str),
    Equals,
    Arrow,
    OpenBracket,
    CloseBracket,
    OpenParen,
    CloseParen,
    OpenBrace,
    CloseBrace,
    Comma,
    Bang,
    Eof,
    Invalid(ErrorKind),
}

#[derive(Clone, Copy)]
pub(super) struct Token<'a> {
    pub(super) kind: TokenKind<'a>,
    pub(super) span: Span,
}

pub(super) struct Lexer<'a> {
    remaining: &'a str,
    position: Position,
    after_cr: bool,
}

impl<'a> Lexer<'a> {
    pub(super) const fn new(source: &'a str) -> Self {
        Self {
            remaining: source,
            position: Position {
                offset: 0,
                line: 1,
                column: 1,
            },
            after_cr: false,
        }
    }

    pub(super) fn next(&mut self) -> Token<'a> {
        // bound: Each retry consumes whitespace or a comment.
        loop {
            let start = self.position;
            let kind = match self.peek() {
                None => TokenKind::Eof,
                Some(ch) if ch.is_ascii_whitespace() => {
                    self.bump();
                    continue;
                }
                Some('\\') if self.remaining.starts_with("\\*") => {
                    while self.peek().is_some_and(|ch| !matches!(ch, '\r' | '\n')) {
                        self.bump();
                    }
                    continue;
                }
                Some('(') if self.remaining.starts_with("(*") => {
                    if self.block_comment() {
                        continue;
                    }
                    TokenKind::Invalid(ErrorKind::UnterminatedComment)
                }
                Some('"') => return self.string(),
                Some(ch) if is_word_char(ch) => self.word(),
                Some(ch) => self.punctuation(ch),
            };
            return self.token(start, kind);
        }
    }

    fn word(&mut self) -> TokenKind<'a> {
        let start = self.remaining;
        while self.peek().is_some_and(is_word_char) {
            self.bump();
        }
        let word = self.consumed_since(start);
        if word.bytes().all(|byte| byte.is_ascii_digit()) {
            TokenKind::Integer(word)
        } else {
            TokenKind::Word(word)
        }
    }

    fn punctuation(&mut self, ch: char) -> TokenKind<'a> {
        self.bump();
        match ch {
            '=' => TokenKind::Equals,
            '<' if self.peek() == Some('-') => {
                self.bump();
                TokenKind::Arrow
            }
            '[' => TokenKind::OpenBracket,
            ']' => TokenKind::CloseBracket,
            '(' => TokenKind::OpenParen,
            ')' => TokenKind::CloseParen,
            '{' => TokenKind::OpenBrace,
            '}' => TokenKind::CloseBrace,
            ',' => TokenKind::Comma,
            '!' => TokenKind::Bang,
            _ => TokenKind::Invalid(ErrorKind::UnexpectedCharacter(ch)),
        }
    }

    fn block_comment(&mut self) -> bool {
        self.bump();
        self.bump();
        let mut depth = 1;
        while let Some(ch) = self.bump() {
            match (ch, self.peek()) {
                ('(', Some('*')) => {
                    self.bump();
                    depth += 1;
                }
                ('*', Some(')')) => {
                    self.bump();
                    depth -= 1;
                    if depth == 0 {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn string(&mut self) -> Token<'a> {
        let start = self.position;
        self.bump();
        let content_start = self.remaining;
        // bound: Each iteration consumes input, returns a token, or stops at a line break or EOF.
        loop {
            let char_start = self.position;
            match self.peek() {
                Some('"') => {
                    let contents = self.consumed_since(content_start);
                    self.bump();
                    return self.token(start, TokenKind::String(contents));
                }
                Some('\\') => {
                    self.bump();
                    match self.peek() {
                        Some('"' | '\\' | 't' | 'n' | 'r' | 'f') => {
                            self.bump();
                        }
                        None | Some('\r' | '\n') => break,
                        Some(ch) => {
                            self.bump();
                            return self.token(
                                char_start,
                                TokenKind::Invalid(ErrorKind::InvalidEscape(ch)),
                            );
                        }
                    }
                }
                None | Some('\r' | '\n') => break,
                Some(_) => {
                    self.bump();
                }
            }
        }
        self.token(start, TokenKind::Invalid(ErrorKind::UnterminatedString))
    }

    const fn token(&self, start: Position, kind: TokenKind<'a>) -> Token<'a> {
        Token {
            kind,
            span: Span {
                start,
                end: self.position,
            },
        }
    }

    const fn consumed_since(&self, start: &'a str) -> &'a str {
        // Both slices are suffixes of the same source. Only bump advances the
        // cursor, so the length difference is a UTF-8 boundary in start.
        start.split_at(start.len() - self.remaining.len()).0
    }

    fn peek(&self) -> Option<char> {
        self.remaining.chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let mut chars = self.remaining.chars();
        let ch = chars.next()?;
        self.remaining = chars.as_str();
        self.position.offset += ch.len_utf8();
        match ch {
            '\r' => {
                self.position.line += 1;
                self.position.column = 1;
            }
            '\n' if !self.after_cr => {
                self.position.line += 1;
                self.position.column = 1;
            }
            '\n' => {}
            _ => self.position.column += 1,
        }
        self.after_cr = ch == '\r';
        Some(ch)
    }
}

const fn is_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}
