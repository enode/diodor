use diodor_syntax::{Expr, Operator, OperatorKind, Span};
use diodor_values::{
    ArithmeticOp, Enumeration, Kind, Members, ModelType, SetElements, Value, ValueError, arithmetic,
};

use crate::compounds::{Deferred, not_a_function};
use crate::environment::Datum;
use crate::error::{At as _, Result};
use crate::{
    Argument, ErrorKind, EvalError, OperatorClosure, Parameter, Run, SymbolicSet, Target, View,
    arity,
};

/// The most work for something that TLC might not evaluate.
pub(crate) const AHEAD_WORK: usize = 1 << 16;
/// The same for all such work of an evaluation.
pub(crate) const AHEAD_TOTAL: usize = 16 * AHEAD_WORK;

/// An operation over one finite domain supplied by a caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bounded {
    /// Test whether any member satisfies the body.
    Exists,
    /// Test whether every member satisfies the body.
    ForAll,
    /// Return the first satisfying member in normalized order.
    Choose,
    /// Collect the members that satisfy the body.
    Filter,
    /// Collect the body values into a set.
    Map,
    /// Build a function from members to body values.
    Function,
}

pub(crate) fn interval_len(low: i32, high: i32) -> u64 {
    (i64::from(high) - i64::from(low) + 1)
        .max(0)
        .cast_unsigned()
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn bounded(
        &mut self,
        operation: Bounded,
        domain: &'ast Expr<'src>,
        body: &OperatorClosure<'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        arity(1, body.arity(), span)?;
        if let Target::Definition { parameters, .. } = body.target
            && matches!(parameters.iter().next(), Some(Parameter::Operator { .. }))
        {
            return Err(EvalError::new(span, ErrorKind::ExpectedOperator));
        }
        let set = self.eval(domain, View::default())?;
        let order = if operation == Bounded::Choose {
            Enumeration::Normalized
        } else {
            Enumeration::Bindings
        };
        let mut values = Vec::new();
        let mut entries = Vec::new();

        let result = self.each(&set, order, domain.span, 0, &mut |run, element| {
            let result = run.call(body, &[Argument::Value(element.clone())], span)?;
            match operation {
                Bounded::Exists | Bounded::ForAll | Bounded::Choose | Bounded::Filter => {
                    let passes = result.boolean(span)?;
                    match operation {
                        Bounded::Exists if passes => return Ok(Break(Value::bool(true))),
                        Bounded::ForAll if !passes => return Ok(Break(Value::bool(false))),
                        Bounded::Choose if passes => return Ok(Break(element)),
                        Bounded::Filter if passes => values.push(element),
                        _ => {}
                    }
                }
                Bounded::Map => values.push(run.force(result, span, 0)?),
                Bounded::Function => entries.push((element, run.force(result, span, 0)?)),
            }
            Ok(Continue(()))
        })?;
        if let Break(value) = result {
            return Ok(value);
        }
        match operation {
            Bounded::Exists => Ok(Value::bool(false)),
            Bounded::ForAll => Ok(Value::bool(true)),
            Bounded::Choose => Err(EvalError::new(span, ErrorKind::EmptyChoice)),
            Bounded::Filter | Bounded::Map => Ok(Value::set(values)),
            Bounded::Function => {
                if let Datum::Finite(set) = set
                    && let Some((low, high)) = set.interval_bounds()
                {
                    Value::interval_function(low, high, entries.into_iter().map(|(_, value)| value))
                        .at(span)
                } else {
                    Value::function(entries).at(span)
                }
            }
        }
    }
}

impl Datum<'_, '_> {
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Self::Finite(value) => value.kind(),
            Self::Deferred(value) => value.kind(),
            Self::Symbolic { .. } => Kind::Set,
        }
    }

    pub(crate) fn finite(self, span: Span) -> Result<Value> {
        match self {
            Self::Finite(value) => Ok(value.stored()),
            Self::Symbolic { domain, .. } => {
                Err(EvalError::new(span, ErrorKind::SymbolicValue(domain)))
            }
            Self::Deferred(_) => Err(EvalError::new(
                span,
                ErrorKind::Unsupported("deferred value requires materialization"),
            )),
        }
    }

    pub(crate) fn concrete(&self, span: Span) -> Result<&Value> {
        match self {
            Self::Finite(value) => Ok(value),
            Self::Symbolic { domain, .. } => {
                Err(EvalError::new(span, ErrorKind::SymbolicValue(*domain)))
            }
            Self::Deferred(_) => Err(EvalError::new(
                span,
                ErrorKind::Unsupported("deferred value requires materialization"),
            )),
        }
    }

    pub(crate) fn integer(&self, span: Span) -> Result<i32> {
        self.scalar(Kind::Int, Value::as_int, span)
    }

    pub(crate) fn boolean(&self, span: Span) -> Result<bool> {
        self.scalar(Kind::Bool, Value::as_bool, span)
    }

    fn scalar<T>(
        &self,
        expected: Kind,
        convert: impl FnOnce(&Value) -> Option<T>,
        span: Span,
    ) -> Result<T> {
        if let Self::Symbolic { domain, .. } = self {
            return Err(EvalError::new(span, ErrorKind::SymbolicValue(*domain)));
        }
        if let Self::Finite(value) = self
            && let Some(result) = convert(value)
        {
            return Ok(result);
        }
        Err(EvalError::new(
            span,
            ErrorKind::Type {
                expected,
                actual: self.kind(),
            },
        ))
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn check_binary(op: Operator<'_>) -> Result<()> {
        use OperatorKind::{
            Equal, Equivalent, In, Intersect, NotEqual, NotIn, SetDifference, Subset, SubsetEqual,
            Superset, SupersetEqual, Union,
        };
        match op.kind {
            Equivalent | Equal | NotEqual | In | NotIn | Subset | SubsetEqual | Superset
            | SupersetEqual | Intersect | Union | SetDifference => Ok(()),
            _ => Self::check_symbol(op),
        }
    }

    pub(crate) fn binary(
        &mut self,
        op: OperatorKind,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        use OperatorKind::{
            And, Concat, Equal, Equivalent, Greater, GreaterEqual, Implies, In, IntegerDivide,
            Intersect, Less, LessEqual, Minus, NotEqual, NotIn, Or, Override, Plus, Power, Range,
            Remainder, SetDifference, SingletonMapping, Subset, SubsetEqual, Superset,
            SupersetEqual, Times, Union,
        };
        let value = match op {
            Equal | NotEqual => Value::bool(self.equal(left, right, span, depth)? == (op == Equal)),
            And => Value::bool(left.boolean(span)? && right.boolean(span)?),
            Or => Value::bool(left.boolean(span)? || right.boolean(span)?),
            Implies => Value::bool(!left.boolean(span)? || right.boolean(span)?),
            Equivalent => Value::bool(left.boolean(span)? == right.boolean(span)?),
            Less => Value::bool(left.integer(span)? < right.integer(span)?),
            LessEqual => Value::bool(left.integer(span)? <= right.integer(span)?),
            Greater => Value::bool(left.integer(span)? > right.integer(span)?),
            GreaterEqual => Value::bool(left.integer(span)? >= right.integer(span)?),
            Range => Value::interval(left.integer(span)?, right.integer(span)?),
            In | NotIn => {
                Value::bool(self.contains_at(right, left.clone(), span, depth)? == (op == In))
            }
            SubsetEqual | Subset => {
                let included = self.subset(left, right, span, depth)?;
                Value::bool(
                    included && (op == SubsetEqual || !self.equal(left, right, span, depth)?),
                )
            }
            SupersetEqual | Superset => {
                let included = self.subset(right, left, span, depth)?;
                Value::bool(
                    included && (op == SupersetEqual || !self.equal(right, left, span, depth)?),
                )
            }
            Union | Intersect | SetDifference => {
                return self.combine_sets(op, left, right, span, depth);
            }
            Concat => {
                let left = self.force(left.clone(), span, depth)?;
                let right = self.force(right.clone(), span, depth)?;
                self.concat(&left, &right, span)?
            }
            SingletonMapping => Value::function([(
                self.force(left.clone(), span, depth)?,
                self.force(right.clone(), span, depth)?,
            )])
            .at(span)?,
            Override => {
                let left = self.force(left.clone(), span, depth)?;
                let right = self.force(right.clone(), span, depth)?;
                self.override_maps(&left, &right, span)?
            }
            Plus | Minus | Times | IntegerDivide | Remainder | Power => {
                let arithmetic_op = match op {
                    Plus => ArithmeticOp::Add,
                    Minus => ArithmeticOp::Sub,
                    Times => ArithmeticOp::Mul,
                    IntegerDivide => ArithmeticOp::Div,
                    Remainder => ArithmeticOp::Mod,
                    Power => ArithmeticOp::Pow,
                    _ => return Err(EvalError::new(span, ErrorKind::UnsupportedOperator(op))),
                };
                Value::int(
                    arithmetic(arithmetic_op, left.integer(span)?, right.integer(span)?)
                        .at(span)?,
                )
            }
            _ => return Err(EvalError::new(span, ErrorKind::UnsupportedOperator(op))),
        };
        Ok(value.into())
    }

    fn combine_sets(
        &mut self,
        op: OperatorKind,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if op == OperatorKind::Union {
            return self.cup(left, right, span, depth);
        }
        if op == OperatorKind::SetDifference
            && let Datum::Symbolic {
                domain: domain @ (SymbolicSet::Int | SymbolicSet::Nat),
                exclusions,
            } = left
            && let Datum::Finite(right) = right
            && right.kind() == Kind::Set
        {
            let mut exclusions = exclusions.clone();
            exclusions.push(right.clone());
            return Ok(Datum::Symbolic {
                domain: *domain,
                exclusions,
            });
        }
        self.cap_or_minus(op, left, right, span, depth)
    }

    /// The elements of a set that are in another one, or that are not in it.
    pub(crate) fn select_elements(
        &mut self,
        op: OperatorKind,
        source: &Datum<'ast, 'src>,
        other: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        let intersect = op == OperatorKind::Intersect;
        let order = if matches!(source, Datum::Finite(value) if value.interval_bounds().is_some()) {
            Enumeration::Bindings
        } else {
            Enumeration::Stored
        };
        let source = self.enumerable(source.clone(), span, depth)?;
        let mut output = Vec::new();
        let mut removed = false;
        for item in self.elements(&source, order, span)? {
            self.spend(1, span)?;
            if self.member_at(other, &item, span, depth)? == intersect {
                output.push(item);
            } else {
                removed = true;
            }
        }
        if !intersect
            && !removed
            && let Datum::Finite(value) = &source
            && value.interval_bounds().is_none()
        {
            return Ok(source);
        }
        Ok(Value::set(output).into())
    }

    pub(crate) fn equal(
        &mut self,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if let (Datum::Finite(left), Datum::Finite(right)) = (left, right) {
            return self.evaluator.native.eq(left, right).at(span);
        }
        match (left, right) {
            (
                Datum::Symbolic {
                    domain: a,
                    exclusions: left,
                },
                Datum::Symbolic {
                    domain: b,
                    exclusions: right,
                },
            ) if a == b && left.is_empty() && right.is_empty() => Ok(true),
            (Datum::Symbolic { .. }, _) | (_, Datum::Symbolic { .. }) => Err(EvalError::new(
                span,
                ErrorKind::Unsupported("equality of symbolic domains"),
            )),
            _ => {
                let left = self.force(left.clone(), span, depth)?;
                let right = self.force(right.clone(), span, depth)?;
                self.evaluator.native.eq(&left, &right).at(span)
            }
        }
    }

    pub(crate) fn enumerable(
        &mut self,
        set: Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if matches!(set, Datum::Deferred(_)) && set.kind() == Kind::Set {
            Ok(self.force(set, span, depth)?.into())
        } else {
            Ok(set)
        }
    }

    pub(crate) fn elements<'v>(
        &self,
        set: &'v Datum<'ast, 'src>,
        order: Enumeration,
        span: Span,
    ) -> Result<SetElements<'v>> {
        match set {
            Datum::Finite(value) => self.evaluator.native.enumerate(value, order).at(span),
            Datum::Symbolic { domain, .. } => {
                Err(EvalError::new(span, ErrorKind::NonEnumerable(*domain)))
            }
            Datum::Deferred(_) if set.kind() != Kind::Set => Err(EvalError::new(
                span,
                ValueError::ExpectedSet { actual: set.kind() },
            )),
            Datum::Deferred(_) => Err(EvalError::new(
                span,
                ErrorKind::Unsupported("deferred set requires enumeration"),
            )),
        }
    }

    pub(crate) fn contains_at(
        &mut self,
        set: &Datum<'ast, 'src>,
        item: Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if let (Datum::Deferred(set), Datum::Deferred(value)) = (set, &item)
            && let Deferred::FunctionSet { domain, range } = set.as_ref()
        {
            match value.as_ref() {
                Deferred::Function(function) => {
                    return self.function_set_member(domain, range, function, span, depth);
                }
                Deferred::Patched(_) | Deferred::Aggregate(_) => {
                    return self.deferred_map_member(domain, range, &item, span, depth);
                }
                _ => return Err(not_a_function(value.kind(), span)),
            }
        }
        let item = self.force(item, span, depth)?;
        self.member_at(set, &item, span, depth)
    }

    pub(crate) fn member_at(
        &mut self,
        set: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        let (domain, exclusions) = match set {
            Datum::Finite(value) => return self.evaluator.native.contains(value, item).at(span),
            Datum::Symbolic { domain, exclusions } => (*domain, exclusions),
            Datum::Deferred(set) => return self.deferred_member(set, item, span, depth),
        };
        let member = match domain {
            SymbolicSet::Int => item.as_int().map(|_| true),
            SymbolicSet::Nat => item.as_int().map(|n| n >= 0),
            SymbolicSet::String => item.as_str().map(|_| true),
        };
        match member {
            Some(true) => {}
            Some(false) => return Ok(false),
            None if item.model_type() == Some(ModelType::Untyped) => return Ok(false),
            None => {
                return Err(EvalError::new(
                    span,
                    ErrorKind::SymbolicMembership {
                        set: domain,
                        actual: item.kind(),
                    },
                ));
            }
        }
        for excluded in exclusions {
            if self.evaluator.native.contains(excluded, item).at(span)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn subset(
        &mut self,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<bool> {
        if let Datum::Finite(value) = left
            && let Some((low, high)) = value.interval_bounds()
        {
            if high < low {
                return Ok(true);
            }
            match right {
                Datum::Finite(rhs) => {
                    if let Some((start, end)) = rhs.interval_bounds() {
                        return Ok(start <= low && high <= end);
                    }
                }
                Datum::Symbolic {
                    domain: SymbolicSet::Int,
                    exclusions,
                } if exclusions.is_empty() => {
                    return Ok(true);
                }
                Datum::Symbolic {
                    domain: SymbolicSet::Nat,
                    exclusions,
                } if exclusions.is_empty() => {
                    return Ok(low >= 0);
                }
                _ => {}
            }
        }
        // TLC reads the sets of a union in turn and does not sort the elements.
        if let Datum::Deferred(union) = left
            && let Deferred::Union(sets) | Deferred::BigUnion(sets) = union.as_ref()
            && self.all_finite(sets.iter(), span, depth)?
        {
            let sorted = match union.as_ref() {
                Deferred::BigUnion(_) => self.sorted_sets(sets, span, depth)?,
                _ => sets.clone(),
            };
            for set in &sorted {
                if !self.subset(set, right, span, depth)? {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let left = self.enumerable(left.clone(), span, depth)?;
        for item in self.elements(&left, Enumeration::Bindings, span)? {
            self.spend(1, span)?;
            if !self.member_at(right, &item, span, depth)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(crate) fn ensure_set_datum(datum: &Datum<'ast, 'src>, span: Span) -> Result<()> {
        let kind = datum.kind();
        if kind != Kind::Set {
            return Err(EvalError::new(
                span,
                ValueError::ExpectedSet { actual: kind },
            ));
        }
        Ok(())
    }

    pub(crate) fn union_evaluated_items(
        &mut self,
        items: &[Datum<'ast, 'src>],
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let mut output = Vec::new();
        for item in items {
            self.spend(1, span)?;
            let inner = self.enumerable(item.clone(), span, depth)?;
            // Pay for the elements before they take memory.
            let elements = self.elements(&inner, Enumeration::Bindings, span)?;
            self.spend(elements.len(), span)?;
            output.extend(elements);
        }
        Ok(Value::set(output))
    }

    /// Whether `datum` is a non-finite set whose deferred representation holds
    /// no arbitrary user predicate/map body (so deferring union membership
    /// cannot suppress a runtime error or side effect).
    pub(crate) fn is_pure_deferred_set(datum: &Datum<'ast, 'src>) -> bool {
        match datum {
            Datum::Finite(_) => false,
            Datum::Symbolic { .. } => true,
            Datum::Deferred(def) => match def.as_ref() {
                Deferred::FunctionSet { domain, range } => {
                    Self::is_pure_set_factor(domain) && Self::is_pure_set_factor(range)
                }
                Deferred::RecordSet(fields) => {
                    fields.iter().all(|(_, d)| Self::is_pure_set_factor(d))
                }
                Deferred::PowerSet(d) | Deferred::SequenceSet(d) => Self::is_pure_set_factor(d),
                Deferred::Product(items) | Deferred::Union(items) | Deferred::BigUnion(items) => {
                    items.iter().all(Self::is_pure_set_factor)
                }
                Deferred::Intersection(left, right) | Deferred::Difference(left, right) => {
                    Self::is_pure_set_factor(left) && Self::is_pure_set_factor(right)
                }
                Deferred::Filter { .. }
                | Deferred::Map { .. }
                | Deferred::Function(_)
                | Deferred::Aggregate(_)
                | Deferred::Patched(_) => false,
            },
        }
    }

    fn is_pure_set_factor(datum: &Datum<'ast, 'src>) -> bool {
        matches!(datum, Datum::Finite(_)) || Self::is_pure_deferred_set(datum)
    }

    pub(crate) fn eval_big_union(
        &mut self,
        operand: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if self.evaluator.startup.is_none()
            && let diodor_syntax::ExprKind::Set(items) = &operand.kind
            && !items.is_empty()
        {
            let mut sets = Vec::with_capacity(items.len());
            for item in items {
                let set = self.eval(item, view)?;
                Self::ensure_set_datum(&set, span)?;
                sets.push(set);
            }
            return self.union_of(&sets, true, span, view.depth);
        }
        let set = self.eval(operand, view)?;
        self.big_union(&set, span, view.depth)
    }

    pub(crate) fn union(
        &mut self,
        left: &Datum<'ast, 'src>,
        right: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let left = self.enumerable(left.clone(), span, depth)?;
        let right = self.enumerable(right.clone(), span, depth)?;
        let mut elements = self.elements(&left, Enumeration::Stored, span)?;
        let Some(first) = elements.next() else {
            let value = right.concrete(span)?;
            if value.kind() != Kind::Set {
                return Err(EvalError::new(
                    span,
                    ValueError::ExpectedSet {
                        actual: value.kind(),
                    },
                ));
            }
            return Ok(value.clone());
        };
        self.spend(elements.len() + 1, span)?;
        let mut right_elements = self.elements(&right, Enumeration::Bindings, span)?;
        let Some(first_right) = right_elements.next() else {
            if let Datum::Finite(value) = &left
                && value.interval_bounds().is_none()
            {
                return Ok(value.clone());
            }
            let output: Vec<_> = std::iter::once(first).chain(elements).collect();
            return Ok(Value::set(output));
        };
        if right_elements.len() == 0 {
            self.spend(1, span)?;
            if self.lists(&left, &first_right, span)? {
                if let Datum::Finite(value) = &left
                    && value.interval_bounds().is_none()
                {
                    return Ok(value.clone());
                }
                let output: Vec<_> = std::iter::once(first).chain(elements).collect();
                return Ok(Value::set(output));
            }
            if let Datum::Finite(value) = &left
                && let Some(inserted) = value.set_insert(first_right.clone())
            {
                return Ok(inserted);
            }
            let mut output = Vec::with_capacity(elements.len() + 2);
            output.push(first);
            output.extend(elements);
            output.push(first_right);
            return Ok(Value::set(output));
        }
        let mut output: Vec<_> = std::iter::once(first).chain(elements).collect();
        for item in std::iter::once(first_right).chain(right_elements) {
            self.spend(1, span)?;
            if !self.lists(&left, &item, span)? {
                output.push(item);
            }
        }
        Ok(Value::set(output))
    }

    /// Whether an element is in an enumerated set. TLC compares the elements
    /// here and does not convert the item.
    fn lists(&self, set: &Datum<'ast, 'src>, item: &Value, span: Span) -> Result<bool> {
        self.evaluator
            .native
            .lists(set.concrete(span)?, item)
            .at(span)
    }

    fn diff_singleton_explicit(
        &mut self,
        source: &Datum<'ast, 'src>,
        value: &Value,
        item: &Value,
        order: Enumeration,
        span: Span,
    ) -> Result<Datum<'ast, 'src>> {
        let mut removed_idx = None;
        let mut removed_count = 0_usize;
        for (idx, candidate) in self.elements(source, order, span)?.enumerate() {
            self.spend(1, span)?;
            if self.evaluator.native.eq(item, &candidate).at(span)? {
                removed_idx = Some(idx);
                removed_count += 1;
            }
        }
        if removed_count == 0 {
            return Ok(source.clone());
        }
        if removed_count == 1
            && let Some(idx) = removed_idx
            && let Some(updated) = value.set_remove_raw(idx)
        {
            return Ok(updated.into());
        }
        let mut output = Vec::new();
        for candidate in self.elements(source, order, span)? {
            if !self.evaluator.native.eq(item, &candidate).at(span)? {
                output.push(candidate);
            }
        }
        Ok(Value::set(output).into())
    }

    pub(crate) fn diff_singleton(
        &mut self,
        left: &Datum<'ast, 'src>,
        item: &Value,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if let Datum::Symbolic {
            domain: domain @ (SymbolicSet::Int | SymbolicSet::Nat),
            exclusions,
        } = left
        {
            let mut exclusions = exclusions.clone();
            exclusions.push(Value::set([item.clone()]));
            return Ok(Datum::Symbolic {
                domain: *domain,
                exclusions,
            });
        }
        if !left.is_listed() {
            let right = Value::set([item.clone()]).into();
            return self.cap_or_minus(OperatorKind::SetDifference, left, &right, span, depth);
        }
        let order = if matches!(left, Datum::Finite(value) if value.interval_bounds().is_some()) {
            Enumeration::Bindings
        } else {
            Enumeration::Stored
        };
        let source = self.enumerable(left.clone(), span, depth)?;
        if let Datum::Finite(value) = &source
            && value.interval_bounds().is_none()
        {
            return self.diff_singleton_explicit(&source, value, item, order, span);
        }
        let mut output = Vec::new();
        for candidate in self.elements(&source, order, span)? {
            self.spend(1, span)?;
            if !self.evaluator.native.eq(item, &candidate).at(span)? {
                output.push(candidate);
            }
        }
        Ok(Value::set(output).into())
    }

    pub(crate) fn union_singleton(
        &mut self,
        left: &Datum<'ast, 'src>,
        item: Value,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        if !left.is_listed() {
            return self.cup(left, &Value::set([item]).into(), span, depth);
        }
        let left = self.enumerable(left.clone(), span, depth)?;
        let mut elements = self.elements(&left, Enumeration::Stored, span)?;
        let Some(first) = elements.next() else {
            return Ok(Value::set([item]).into());
        };
        self.spend(elements.len() + 2, span)?;
        if self.lists(&left, &item, span)? {
            if let Datum::Finite(value) = &left
                && value.interval_bounds().is_none()
            {
                return Ok(value.clone().into());
            }
            let output: Vec<_> = std::iter::once(first).chain(elements).collect();
            return Ok(Value::set(output).into());
        }
        if let Datum::Finite(value) = &left
            && let Some(inserted) = value.set_insert(item.clone())
        {
            return Ok(inserted.into());
        }
        let mut output = Vec::with_capacity(elements.len() + 2);
        output.push(first);
        output.extend(elements);
        output.push(item);
        Ok(Value::set(output).into())
    }

    pub(crate) fn big_union(
        &mut self,
        outer: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        let is_listed = outer.is_listed();
        let outer = self.enumerable(outer.clone(), span, depth)?;
        let mut sets = Vec::new();
        for set in self.elements(&outer, Enumeration::Bindings, span)? {
            self.spend(1, span)?;
            let set = Datum::Finite(set);
            Self::ensure_set_datum(&set, span)?;
            sets.push(set);
        }
        self.union_of(&sets, is_listed, span, depth)
    }

    pub(crate) fn power_set(
        &mut self,
        domain: &Datum<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let domain = self.enumerable(domain.clone(), span, depth)?;
        let elements = self.elements(&domain, Enumeration::Normalized, span)?;
        let len = elements.len();
        let size = u32::try_from(len)
            .ok()
            .and_then(|n| 1_usize.checked_shl(n))
            .ok_or_else(|| EvalError::new(span, ErrorKind::WorkLimit))?;
        let work = (size / 2)
            .checked_mul(len)
            .and_then(|members| size.checked_add(members))
            .ok_or_else(|| EvalError::new(span, ErrorKind::WorkLimit))?;
        self.spend(work, span)?;

        let elements: Vec<_> = elements.collect();
        let mut subsets = Vec::with_capacity(size);
        for mask in 0..size {
            let subset = (0..len)
                .filter(|&index| mask & (1 << index) != 0)
                .map(|index| elements[index].clone());
            subsets.push(Value::set(subset));
        }
        Ok(Value::set(subsets).with_origin(Members::Subsets.into()))
    }

    fn override_maps(&mut self, left: &Value, right: &Value, span: Span) -> Result<Value> {
        let left_entries = left.entries().at(span)?;
        let right_entries = right.entries().at(span)?;
        let left_len = left_entries.len();
        self.spend(left_len, span)?;
        let mut entries: Vec<_> = left_entries
            .map(|(key, value)| (key, value.clone()))
            .collect();
        for (key, value) in right_entries {
            self.spend(left_len + 1, span)?;
            // TLC's override is left-biased and uses value equality on keys.
            let mut present = false;
            for (existing, _) in &entries[..left_len] {
                if self.evaluator.native.eq(&key, existing).at(span)? {
                    present = true;
                    break;
                }
            }
            if !present {
                entries.push((key, value.clone()));
            }
        }
        Value::function(entries).at(span)
    }
}
use std::ops::ControlFlow::{Break, Continue};
