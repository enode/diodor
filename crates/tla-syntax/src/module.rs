//! TLA+ module declarations and directory-based source loading.
//!
//! [`scan_module`] reads declarations and locates their bodies. [`parse_module`]
//! additionally requires every body to be a complete expression supported by
//! the expression parser. Both expose metadata for later semantic checks.

mod scan;
mod sources;

pub use sources::{LoadError, LoadErrorKind, ModuleSource, STANDARD_MODULES, SourceSet};

use crate::{
    Bound, Cursor, Diagnostic, DiagnosticKind, Expr, Name, Span, Token, parse_expression_from,
};

/// A module in source order. `B` is [Expr] after parsing and `()` after scanning.
#[derive(Debug, PartialEq, Eq)]
pub struct Module<'src, B = Expr<'src>> {
    /// The module name as written in its header.
    pub name: Name<'src>,
    /// From the opening through the closing header dashes.
    pub header_span: Span,
    /// Direct imports in the order listed after `EXTENDS`.
    pub extends: Vec<Name<'src>>,
    /// Declarations and definitions in source order.
    pub declarations: Vec<Declaration<'src, B>>,
    /// The closing run of equals signs.
    pub end_span: Span,
}

impl<'src, B> Module<'src, B> {
    /// Own bindings in source order, including `LOCAL` names. Forward
    /// declarations and instances contribute no symbols. Duplicates are preserved.
    ///
    /// For body lookup, consider nested lexical scopes (including `LET` and
    /// formals), then visible own declarations, then inherited exports.
    /// The consumer checks for conflicting declarations as well as source-order
    /// visibility and `RECURSIVE` forward references.
    pub fn symbols(&self) -> impl Iterator<Item = Symbol<'src>> + '_ {
        self.declarations.iter().flat_map(Declaration::symbols)
    }

    /// Own bindings eligible for import through `EXTENDS`. A consumer can walk
    /// the ordered import graph to find transitive exports and detect conflicts.
    pub fn exports(&self) -> impl Iterator<Item = Symbol<'src>> + '_ {
        self.symbols()
            .filter(|symbol| symbol.visibility == Visibility::Exported)
    }
}

/// One top-level module item, with expressions represented by `B`.
#[derive(Debug, PartialEq, Eq)]
pub enum Declaration<'src, B = Expr<'src>> {
    /// Constant declarations, including operator-valued constants.
    Constants {
        /// The extent of the declaration.
        span: Span,
        /// The declared signatures in source order.
        symbols: Vec<Signature<'src>>,
    },
    /// Variable declarations.
    Variables {
        /// The extent of the declaration.
        span: Span,
        /// The declared signatures in source order.
        symbols: Vec<Signature<'src>>,
    },
    /// Forward signatures in their original position, independent of definitions.
    Recursive {
        /// The extent of the forward declaration.
        span: Span,
        /// The forward signatures in source order.
        symbols: Vec<Signature<'src>>,
    },
    /// An identifier-headed operator definition.
    Definition(Definition<'src, B>),
    /// A function definition with bounded arguments.
    Function {
        /// The function name.
        name: Name<'src>,
        /// Whether the function is exported.
        visibility: Visibility,
        /// From the start of the definition through the final body token.
        span: Span,
        /// The extent of the function bounds inside the square brackets.
        bounds_span: Span,
        /// The parsed argument bounds. This vector is empty in a structural scan.
        bounds: Vec<Bound<'src>>,
        /// The extent of the function body, excluding outer trivia.
        body_span: Span,
        /// The parsed expression, or `()` in a structural scan.
        body: B,
    },
    /// A module instantiation with optional naming and substitutions.
    Instance {
        /// The instance name, when supplied by a definition head.
        name: Option<Name<'src>>,
        /// Formal parameters when parameterized (`M(p) == INSTANCE ...`).
        parameters: Vec<Signature<'src>>,
        /// The module being instantiated.
        module: Name<'src>,
        /// Whether the instantiation is marked `LOCAL`.
        visibility: Visibility,
        /// The extent of the instantiation.
        span: Span,
        /// The supplied substitutions in source order.
        substitutions: Vec<Substitution<'src, B>>,
    },
    /// A module assumption or theorem.
    Fact(Fact<'src, B>),
}

impl<'src, B> Declaration<'src, B> {
    /// Return the extent of this declaration or definition.
    #[must_use]
    pub const fn span(&self) -> Span {
        match self {
            Self::Constants { span, .. }
            | Self::Variables { span, .. }
            | Self::Recursive { span, .. }
            | Self::Function { span, .. }
            | Self::Instance { span, .. } => *span,
            Self::Definition(definition) => definition.span,
            Self::Fact(fact) => fact.span,
        }
    }

    /// Return the body span of an operator, function, or fact.
    #[must_use]
    pub const fn body_span(&self) -> Option<Span> {
        match self {
            Self::Definition(definition) => Some(definition.body_span),
            Self::Function { body_span, .. } => Some(*body_span),
            Self::Fact(fact) => Some(fact.body_span),
            _ => None,
        }
    }

    fn symbols(&self) -> impl Iterator<Item = Symbol<'src>> + '_ {
        let (signatures, kind, single) = match self {
            Self::Constants { symbols, .. } => (symbols.as_slice(), SymbolKind::Constant, None),
            Self::Variables { symbols, .. } => (symbols.as_slice(), SymbolKind::Variable, None),
            Self::Recursive { .. } | Self::Instance { .. } => {
                (&[][..], SymbolKind::Definition, None)
            }
            Self::Definition(definition) => (
                &[][..],
                SymbolKind::Definition,
                Some(Symbol {
                    name: definition.name,
                    arity: definition.parameters.len(),
                    kind: SymbolKind::Definition,
                    visibility: definition.visibility,
                }),
            ),
            Self::Function {
                name, visibility, ..
            } => (
                &[][..],
                SymbolKind::Definition,
                Some(Symbol {
                    name: *name,
                    arity: 0,
                    kind: SymbolKind::Definition,
                    visibility: *visibility,
                }),
            ),
            Self::Fact(fact) => (
                &[][..],
                SymbolKind::Fact,
                fact.label.map(|name| Symbol {
                    name,
                    arity: 0,
                    kind: SymbolKind::Fact,
                    visibility: Visibility::Exported,
                }),
            ),
        };
        signatures
            .iter()
            .map(move |signature| Symbol {
                name: signature.name,
                arity: signature.arity,
                kind,
                visibility: Visibility::Exported,
            })
            .chain(single)
    }
}

/// A constant, variable, forward declaration or formal parameter signature.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Signature<'src> {
    /// The declared name.
    pub name: Name<'src>,
    /// Number of arguments, or zero for a value.
    pub arity: usize,
    /// The extent of the signature, including any arity markers.
    pub span: Span,
}

/// Whether a module binding is eligible for import through `EXTENDS`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Visibility {
    /// Eligible for import.
    Exported,
    /// Explicitly marked `LOCAL`.
    Local,
}

/// The declaration category of an own module binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymbolKind {
    /// A constant declaration.
    Constant,
    /// A variable declaration.
    Variable,
    /// An operator or function definition.
    Definition,
    /// A labeled assumption or theorem.
    Fact,
}

/// One own binding yielded by module symbol lookup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Symbol<'src> {
    /// The bound name as written in the source.
    pub name: Name<'src>,
    /// Number of operator arguments, or zero for a value.
    pub arity: usize,
    /// The category of declaration supplying this binding.
    pub kind: SymbolKind,
    /// Whether this binding may be imported.
    pub visibility: Visibility,
}

/// An identifier-headed operator definition.
#[derive(Debug, PartialEq, Eq)]
pub struct Definition<'src, B = Expr<'src>> {
    /// The name being defined.
    pub name: Name<'src>,
    /// The formal signatures in source order.
    pub parameters: Vec<Signature<'src>>,
    /// Whether the operator is exported.
    pub visibility: Visibility,
    /// From `LOCAL` (if present) or the name through the final body token.
    pub span: Span,
    /// From the first through the final body token, excluding outer trivia.
    pub body_span: Span,
    /// The parsed defining expression, or `()` in a structural scan.
    pub body: B,
}

/// A replacement supplied on an `INSTANCE ... WITH` clause.
#[derive(Debug, PartialEq, Eq)]
pub struct Substitution<'src, B> {
    /// The name being replaced in the instantiated module.
    pub target: Name<'src>,
    /// The extent of the replacement expression.
    pub value_span: Span,
    /// The parsed replacement expression, or `()` in a structural scan.
    pub value: B,
}

/// The category of a module fact.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FactKind {
    /// An `ASSUME`, `ASSUMPTION`, or `AXIOM` declaration.
    Assumption,
    /// A `THEOREM`, `LEMMA`, `COROLLARY`, or `PROPOSITION` declaration.
    Theorem,
}

/// An expression-valued assumption or theorem.
#[derive(Debug, PartialEq, Eq)]
pub struct Fact<'src, B = Expr<'src>> {
    /// The declaration's keyword category.
    pub kind: FactKind,
    /// The optional label before `==`.
    pub label: Option<Name<'src>>,
    /// From the fact keyword through the final body token.
    pub span: Span,
    /// The extent of the body, excluding outer trivia.
    pub body_span: Span,
    /// The parsed fact expression, or `()` in a structural scan.
    pub body: B,
}

/// A complete structural scan with original tokens retained for body parsing.
#[derive(Debug)]
pub struct ModuleStructure<'src> {
    module: Module<'src, ()>,
    tokens: Vec<Token<'src>>,
}

impl<'src> ModuleStructure<'src> {
    /// Borrow the scanned declarations and body spans.
    #[must_use]
    pub const fn module(&self) -> &Module<'src, ()> {
        &self.module
    }

    /// Parse operator, function, and fact bodies in declaration order with
    /// absolute spans. Iteration continues after an error in an earlier body.
    pub fn parse_bodies(
        &self,
    ) -> impl Iterator<Item = (Span, Result<Expr<'src>, Diagnostic>)> + '_ {
        self.module.declarations.iter().filter_map(|declaration| {
            let span = declaration.body_span()?;
            Some((span, parse_body(&self.tokens, span)))
        })
    }

    /// Turn this scan into a module with parsed bodies, returning the first error.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic if a body, function bound, or substitution fails
    /// expression parsing, or if a body or substitution has trailing tokens.
    pub fn parse(self) -> Result<Module<'src>, Diagnostic> {
        let Module {
            name,
            header_span,
            extends,
            declarations,
            end_span,
        } = self.module;
        let declarations = declarations
            .into_iter()
            .map(|declaration| parse_declaration(&self.tokens, declaration))
            .collect::<Result<_, Diagnostic>>()?;
        Ok(Module {
            name,
            header_span,
            extends,
            declarations,
            end_span,
        })
    }
}

fn parse_declaration<'src>(
    tokens: &[Token<'src>],
    declaration: Declaration<'src, ()>,
) -> Result<Declaration<'src>, Diagnostic> {
    Ok(match declaration {
        Declaration::Constants { span, symbols } => Declaration::Constants { span, symbols },
        Declaration::Variables { span, symbols } => Declaration::Variables { span, symbols },
        Declaration::Recursive { span, symbols } => Declaration::Recursive { span, symbols },
        Declaration::Definition(definition) => Declaration::Definition(Definition {
            name: definition.name,
            parameters: definition.parameters,
            visibility: definition.visibility,
            span: definition.span,
            body_span: definition.body_span,
            body: parse_body(tokens, definition.body_span)?,
        }),
        Declaration::Function {
            name,
            visibility,
            span,
            bounds_span,
            body_span,
            ..
        } => {
            let mut cursor = Cursor::new(tokens_in(tokens, bounds_span));
            let bounds = crate::parser::parse_bounds_from(&mut cursor)?;
            Declaration::Function {
                name,
                visibility,
                span,
                bounds_span,
                bounds,
                body_span,
                body: parse_body(tokens, body_span)?,
            }
        }
        Declaration::Instance {
            name,
            parameters,
            module,
            visibility,
            span,
            substitutions,
        } => Declaration::Instance {
            name,
            parameters,
            module,
            visibility,
            span,
            substitutions: substitutions
                .into_iter()
                .map(|substitution| {
                    Ok(Substitution {
                        target: substitution.target,
                        value_span: substitution.value_span,
                        value: parse_body(tokens, substitution.value_span)?,
                    })
                })
                .collect::<Result<_, Diagnostic>>()?,
        },
        Declaration::Fact(fact) => Declaration::Fact(Fact {
            kind: fact.kind,
            label: fact.label,
            span: fact.span,
            body_span: fact.body_span,
            body: parse_body(tokens, fact.body_span)?,
        }),
    })
}

/// Scan one complete module for declarations and body spans. Supports named
/// operators, functions, instances, declarations, and expression-valued facts.
/// Function bounds and instance substitutions are parsed to locate their ends.
///
/// # Errors
///
/// Returns the first lexical or structural diagnostic, including expression
/// errors in bounds or substitutions. Submodules, symbolic definition heads,
/// `ASSUME`/`PROVE`, and proof blocks are outside the supported grammar.
pub fn scan_module(source: &str) -> Result<ModuleStructure<'_>, Diagnostic> {
    scan::scan_module(source)
}

/// Parse one complete module and all its bodies using the expression parser.
///
/// # Errors
///
/// Returns the first diagnostic from the structural scan or subsequent body
/// parsing, including trailing tokens within a body.
pub fn parse_module(source: &str) -> Result<Module<'_>, Diagnostic> {
    scan_module(source)?.parse()
}

/// Parse all sibling and nested modules defined in a single `.tla` source in
/// opening-header order.
///
/// # Errors
///
/// Returns the first diagnostic from structural scanning or body parsing.
pub fn parse_modules(source: &str) -> Result<Vec<Module<'_>>, Diagnostic> {
    scan::scan_all_modules(source)?
        .into_iter()
        .map(|(_, structure)| structure.parse())
        .collect()
}

fn parse_body<'src>(tokens: &[Token<'src>], span: Span) -> Result<Expr<'src>, Diagnostic> {
    let mut cursor = Cursor::new(tokens_in(tokens, span));
    let body = parse_expression_from(&mut cursor)?;
    if let Some(token) = cursor.peek() {
        return Err(Diagnostic::new(
            DiagnosticKind::TrailingToken,
            token.span,
            format!("unexpected trailing token {:?} in module body", token.text),
        ));
    }
    Ok(body)
}

fn tokens_in<'a, 'src>(tokens: &'a [Token<'src>], span: Span) -> &'a [Token<'src>] {
    let start = tokens.partition_point(|token| token.span.start.offset < span.start.offset);
    let end = tokens.partition_point(|token| token.span.start.offset < span.end.offset);
    &tokens[start..end]
}
