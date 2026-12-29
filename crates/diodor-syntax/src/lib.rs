//! A span-preserving lexer and parser for TLA+ expressions and modules.
//!
//! [`parse_expression`] requires the entire input to form one expression.
//! [`parse_expression_from`] leaves the next token for an enclosing grammar to
//! handle. Both return a typed [Expr] that borrows source spellings.
//!
//! Name resolution, arity, numeric bounds, and validation of `EXCEPT`'s
//! previous-value binding belong to later stages.

mod ast;
mod children;
mod lexer;
pub mod module;
mod operator;
mod parser;
mod source;

pub use ast::{
    ActionKind, Binder, Bound, CaseArm, ExceptSelector, ExceptUpdate, Expr, ExprKind, FairnessKind,
    FormalParameter, JunctionItem, LocalDefinition, LocalDefinitionKind, Name, Operator,
    OperatorName, QuantifierBindings, QuantifierKind, RecordField,
};
pub use lexer::{Cursor, Keyword, Lexer, Token, TokenKind, lex};
pub use operator::OperatorKind;
pub use parser::{parse_expression, parse_expression_from};
pub use source::{Diagnostic, DiagnosticKind, Position, Span};
