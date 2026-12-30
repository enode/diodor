mod aggregates;
mod bindings;
mod cursor;
mod derived_sets;
mod except;
pub(crate) mod filter_index;
mod functions;
mod membership;

use std::sync::{Arc, OnceLock};

use diodor_syntax::{Binder, Expr, Span};
use diodor_values::{Kind, Value};

use crate::environment::{Datum, Scope};
use crate::error::Result;
use crate::{ErrorKind, EvalError, MAX_DEPTH, Run};

use aggregates::Aggregate;
use bindings::Dimension;
pub(crate) use cursor::{ProductCursor, SetCursor, powerset_min_card};
use except::Patch;
pub(crate) use functions::Function;
pub(crate) use membership::not_a_function;

#[derive(Clone, Debug)]
pub(crate) enum Deferred<'ast, 'src> {
    Function(Function<'ast, 'src>),
    Aggregate(Aggregate<'ast, 'src>),
    Patched(Patch<'ast, 'src>),
    FunctionSet {
        domain: Datum<'ast, 'src>,
        range: Datum<'ast, 'src>,
    },
    RecordSet(Vec<(&'src str, Datum<'ast, 'src>)>),
    SequenceSet(Datum<'ast, 'src>),
    PowerSet(Datum<'ast, 'src>),
    /// `\cup` of sets that TLC does not list, in the order in which it tests them.
    Union(Vec<Datum<'ast, 'src>>),
    /// `UNION` of a set that holds these sets, which TLC sorts before it reads them.
    BigUnion(Vec<Datum<'ast, 'src>>),
    Intersection(Datum<'ast, 'src>, Datum<'ast, 'src>),
    Difference(Datum<'ast, 'src>, Datum<'ast, 'src>),
    Product(Vec<Datum<'ast, 'src>>),
    Map {
        dimensions: Vec<Dimension<'ast, 'src>>,
        element: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        primed: bool,
    },
    Filter {
        binder: &'ast Binder<'src>,
        domain: Datum<'ast, 'src>,
        predicate: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        primed: bool,
        materialized: OnceLock<Value>,
    },
}

impl Deferred<'_, '_> {
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Self::Function(_) => Kind::Function,
            Self::Aggregate(aggregate) => aggregate.slots.kind(),
            Self::Patched(patch) => patch.base.kind(),
            _ => Kind::Set,
        }
    }
}

impl<'ast, 'src> From<Deferred<'ast, 'src>> for Datum<'ast, 'src> {
    fn from(value: Deferred<'ast, 'src>) -> Self {
        Self::Deferred(Arc::new(value))
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    /// Materialize a deferred result only at an operation that needs its value.
    pub(crate) fn force(
        &mut self,
        value: Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let value = match value {
            Datum::Finite(value) => return Ok(value.stored()),
            Datum::Symbolic { .. } => return value.finite(span),
            Datum::Deferred(value) => value,
        };
        if depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        match value.as_ref() {
            Deferred::Function(function) => self.force_function(function, span, depth + 1),
            Deferred::Aggregate(aggregate) => self.force_aggregate(aggregate, span, depth + 1),
            Deferred::Patched(patch) => self.force_patch(patch, span, depth + 1),
            _ => self.force_set(&value, span, depth + 1),
        }
    }
}
