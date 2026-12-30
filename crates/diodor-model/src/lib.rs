//! Bind a strict module closure and a parsed TLC configuration.
//!
//! Load source text with [`SourceSet`], then parse with [`parse_sources`]. A
//! [Program] checks declarations and assigns identities, and its lowered
//! [Executable] adapts checked references to the evaluator's name registry.
//! Bind any number of configurations against the same executable. The
//! resulting [Model] borrows its bodies and owns its configured environment.
//!
//! ```
//! use diodor_eval::{Evaluator, ValueFrame};
//! use diodor_model::{BehaviorSelection, Program};
//! use diodor_syntax::module::parse_module;
//! use diodor_values::{Native, Value};
//!
//! let modules = [parse_module(
//!     "---- MODULE Counter ----\nVARIABLE x\nStart == x = 0\nStay == x' = x\n====",
//! )?];
//! let program = Program::check("Counter", &modules)?;
//! let executable = program.lower()?;
//! let config = diodor_config::parse("INIT Start NEXT Stay")?;
//! let model = executable.bind(&config)?;
//! let BehaviorSelection::InitNext { next, .. } = &model.behavior.selected else {
//!     unreachable!()
//! };
//! let state = ValueFrame::from([("x".into(), Value::int(0))]);
//! let mut evaluator = Evaluator::new(Native::utf16());
//! assert_eq!(
//!     model.invoke(next, &mut evaluator, &state, Some(&state))?.as_bool(),
//!     Some(true),
//! );
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod bags;
mod configured;
mod formula;
mod level;
mod program;
mod reduction;
mod resolve;
mod standard;
mod startup;
pub mod temporal;

use std::{fmt, path::PathBuf};

pub use bags::add_embedded_modules;
pub use configured::*;
pub use diodor_syntax::module::SourceSet;
pub use program::{
    Declaration, DeclarationId, DeclarationInfo, DeclarationKind, Executable, Program, Reference,
};
pub use reduction::{ReducedState, ReductionError, StateKey, StateReduction};

use diodor_syntax::{Span, module::Module};

/// Strictly parse the dependency-first closure, preserving the file and parser
/// diagnostic if a body is incomplete or uses unsupported syntax.
///
/// # Errors
///
/// Returns the first parser diagnostic in dependency order with its file path.
pub fn parse_sources(sources: &SourceSet) -> Result<Vec<Module<'_>>, SourceError> {
    let mut modules = sources
        .modules()
        .iter()
        .map(|source| {
            source.parse().map_err(|diagnostic| SourceError {
                path: source.path().into(),
                diagnostic: Box::new(diagnostic),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    add_embedded_modules(&mut modules);
    Ok(modules)
}

/// A strict parser failure in one file of the source closure.
#[derive(Debug)]
pub struct SourceError {
    /// File whose source failed to parse.
    pub path: PathBuf,
    /// Parser error with its original source span.
    pub diagnostic: Box<diodor_syntax::Diagnostic>,
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.path.display(), self.diagnostic)
    }
}

impl std::error::Error for SourceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.diagnostic.as_ref())
    }
}

/// Category of a program, binding, or temporal compilation diagnostic.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum DiagnosticKind {
    /// The root, an imported module, or a substitution module is unavailable.
    MissingModule,
    /// A module transitively imports itself.
    ImportCycle,
    /// Module or declaration names conflict in a scope.
    DuplicateName,
    /// A reference or configuration name has no binding.
    UnknownName,
    /// A reference precedes a visible declaration without a recursive signature.
    ForwardReference,
    /// A recursive signature has no matching definition.
    MissingRecursiveDefinition,
    /// A recursive declaration or definition is invalid in its section.
    RecursiveSection,
    /// An argument count or operator parameter signature does not match.
    Arity,
    /// The resolved declaration cannot be used in the requested role.
    InvalidTarget,
    /// A declared constant lacks a configured value or replacement.
    MissingConstant,
    /// Assignments conflict under the supported configuration rules.
    DuplicateAssignment,
    /// An override targets another override or depends on its own target.
    OverrideCycle,
    /// The configuration does not select a complete, consistent behavior.
    Configuration,
    /// An expression exceeds the level permitted in its context.
    InvalidLevel,
    /// The selected specification lacks an initial predicate or next relation.
    IncompleteSpecification,
    /// A construct falls outside the supported subset, identified by its feature name.
    Unsupported(&'static str),
}

/// Origin of a checking or binding diagnostic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Location {
    /// A span in a source module.
    Source {
        /// Name of the containing module.
        module: String,
        /// Source token or expression range.
        span: Span,
    },
    /// A range in the TLC configuration.
    Config(diodor_config::Span),
    /// A closure-wide issue without a token location.
    ModuleClosure,
}

/// A diagnostic with its category, original location, and message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    /// Machine-readable category.
    pub kind: DiagnosticKind,
    /// Where checking found the issue.
    pub location: Location,
    /// Explanation of the particular failure.
    pub message: String,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.location, self.message)
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source { module, span } => {
                write!(f, "{module}:{}:{}: ", span.start.line, span.start.column)?;
            }
            Self::Config(span) => {
                write!(f, "config:{}:{}: ", span.start.line, span.start.column)?;
            }
            Self::ModuleClosure => {}
        }
        Ok(())
    }
}

/// Diagnostics accumulated by one checking, lowering, or binding pass.
#[derive(Debug, Default)]
pub struct BindError(Vec<Diagnostic>);

impl BindError {
    /// Diagnostics in the order the pass reported them.
    #[must_use]
    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.0
    }

    fn at_source(
        &mut self,
        module: &str,
        span: Span,
        kind: DiagnosticKind,
        message: impl Into<String>,
    ) {
        self.push(
            kind,
            Location::Source {
                module: module.into(),
                span,
            },
            message,
        );
    }

    fn config(
        &mut self,
        span: diodor_config::Span,
        kind: DiagnosticKind,
        message: impl Into<String>,
    ) {
        self.push(kind, Location::Config(span), message);
    }

    fn push(&mut self, kind: DiagnosticKind, location: Location, message: impl Into<String>) {
        let issue = Diagnostic {
            kind,
            location,
            message: message.into(),
        };
        self.0.push(issue);
    }

    fn finish<T>(self, value: T) -> Result<T, Self> {
        if self.0.is_empty() {
            Ok(value)
        } else {
            Err(self)
        }
    }
}

impl fmt::Display for BindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, diagnostic) in self.0.iter().enumerate() {
            if index != 0 {
                writeln!(f)?;
            }
            write!(f, "{diagnostic}")?;
        }
        Ok(())
    }
}

impl std::error::Error for BindError {}
