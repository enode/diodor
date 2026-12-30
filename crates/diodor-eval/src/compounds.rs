mod aggregates;
mod bindings;
mod cursor;
mod derived_sets;
mod except;
pub(crate) mod filter_index;
mod functions;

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
    Union(Vec<Datum<'ast, 'src>>),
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

    /// Whether enumerating this set lazily can yield one element twice.
    pub(crate) fn may_repeat(&self) -> bool {
        match self {
            Self::Map { .. } => true,
            Self::Filter { domain, .. } => {
                matches!(domain, Datum::Deferred(set) if set.may_repeat())
            }
            _ => false,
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
        let Datum::Deferred(value) = value else {
            return value.finite(span);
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
