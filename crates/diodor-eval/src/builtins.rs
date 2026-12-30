use std::borrow::Cow;

use diodor_syntax::{OperatorKind, Span};
use diodor_values::{Enumeration, Kind, Native, Value, ValueError, negate};

use crate::compounds::Deferred;
use crate::environment::Datum;
use crate::error::{At as _, Result};
use crate::{Argument, ErrorKind, EvalError, OperatorClosure, Run, SymbolicSet, View};

/// Visible bindings provided by the supported portion of a standard module.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StandardModule {
    /// Natural numbers and their arithmetic and comparison operators.
    Naturals,
    /// Integer membership and negation, with the Naturals bindings.
    Integers,
    /// Finite sequence operations and the sequence-set constructor.
    Sequences,
    /// Cardinality and finiteness operations.
    FiniteSets,
    /// TLC helpers, including output and assertions.
    Tlc,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Builtin {
    Boolean,
    String,
    Nat,
    Int,
    Cardinality,
    IsFiniteSet,
    Len,
    Head,
    Tail,
    Append,
    SubSeq,
    Seq,
    SelectSeq,
    Permutations,
    TlcEval,
    TlcGet,
    Unsupported(&'static str, usize),
    Print,
    PrintT,
    Assert,
    Binary(OperatorKind),
    Unary(OperatorKind),
    Negate,
}

impl Builtin {
    pub(crate) const fn arity(self) -> usize {
        match self {
            Self::Boolean | Self::String | Self::Nat | Self::Int => 0,
            Self::Append | Self::Print | Self::Assert | Self::Binary(_) | Self::SelectSeq => 2,
            Self::SubSeq => 3,
            Self::Unsupported(_, arity) => arity,
            _ => 1,
        }
    }
}

pub(crate) const PREDEFINED: &[(&str, Builtin)] =
    &[("BOOLEAN", Builtin::Boolean), ("STRING", Builtin::String)];

const NATURALS: &[(&str, Builtin)] = &{
    use Builtin::{Binary, Nat};
    use OperatorKind::{
        Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus, Plus, Power, Range,
        Remainder, Times,
    };
    [
        ("Nat", Nat),
        ("+", Binary(Plus)),
        ("-", Binary(Minus)),
        ("*", Binary(Times)),
        ("^", Binary(Power)),
        (r"\div", Binary(IntegerDivide)),
        ("%", Binary(Remainder)),
        ("<", Binary(Less)),
        (r"\leq", Binary(LessEqual)),
        (">", Binary(Greater)),
        (r"\geq", Binary(GreaterEqual)),
        ("..", Binary(Range)),
    ]
};

impl StandardModule {
    pub(crate) const fn bindings(self) -> &'static [(&'static str, Builtin)] {
        use Builtin::{
            Append, Assert, Binary, Cardinality, Head, Int, IsFiniteSet, Len, Negate, Permutations,
            Print, PrintT, SelectSeq, Seq, SubSeq, Tail, TlcEval, TlcGet, Unsupported,
        };
        use OperatorKind::{Concat, Override, SingletonMapping};
        match self {
            Self::Naturals => NATURALS,
            Self::Integers => &[("Int", Int), ("-.", Negate)],
            Self::Sequences => &[
                ("Len", Len),
                ("Seq", Seq),
                ("SelectSeq", SelectSeq),
                ("Head", Head),
                ("Tail", Tail),
                ("Append", Append),
                ("SubSeq", SubSeq),
                (r"\o", Binary(Concat)),
            ],
            Self::FiniteSets => &[("Cardinality", Cardinality), ("IsFiniteSet", IsFiniteSet)],
            Self::Tlc => &[
                ("Print", Print),
                ("PrintT", PrintT),
                ("Assert", Assert),
                ("@@", Binary(Override)),
                (":>", Binary(SingletonMapping)),
                ("Permutations", Permutations),
                ("TLCEval", TlcEval),
                ("JavaTime", Unsupported("TLC!JavaTime", 0)),
                ("TLCGet", TlcGet),
                ("TLCSet", Unsupported("TLC!TLCSet", 2)),
                ("SortSeq", Unsupported("TLC!SortSeq", 2)),
                ("RandomElement", Unsupported("TLC!RandomElement", 1)),
                ("Any", Unsupported("TLC!Any", 0)),
                ("ToString", Unsupported("TLC!ToString", 1)),
            ],
        }
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn builtin(
        &mut self,
        builtin: Builtin,
        args: &[Datum<'ast, 'src>],
        span: Span,
        depth: usize,
    ) -> Result<Datum<'ast, 'src>> {
        use Builtin::{
            Append, Assert, Binary, Boolean, Cardinality, Head, Int, IsFiniteSet, Len, Nat, Negate,
            Permutations, Print, PrintT, SelectSeq, Seq, String, SubSeq, Tail, TlcEval, TlcGet,
            Unary, Unsupported,
        };
        let native = self.evaluator.native;
        let value = match builtin {
            Binary(op) => return self.binary(op, &args[0], &args[1], span, depth),
            Unary(op) => match op {
                OperatorKind::Not => Value::bool(!args[0].boolean(span)?),
                OperatorKind::Domain => return self.evaluated_domain(&args[0], span, depth),
                OperatorKind::PowerSet => return Ok(Deferred::PowerSet(args[0].clone()).into()),
                OperatorKind::BigUnion => return self.big_union(&args[0], span, depth),
                _ => return Err(EvalError::new(span, ErrorKind::UnsupportedOperator(op))),
            },
            Negate => Value::int(negate(args[0].integer(span)?).at(span)?),
            Boolean => Value::set([Value::bool(false), Value::bool(true)]),
            Int => return Ok(SymbolicSet::Int.into()),
            Nat => return Ok(SymbolicSet::Nat.into()),
            String => return Ok(SymbolicSet::String.into()),
            Cardinality => Value::int(self.cardinality(&args[0], span, depth)?),
            Seq => return Ok(Deferred::SequenceSet(args[0].clone()).into()),
            TlcEval => self.force(args[0].clone(), span, depth)?,
            TlcGet => self.tlc_get(&args[0], span, depth)?,
            Permutations => self.permutations(&args[0], span, depth)?,
            Unsupported(name, _) => return Err(EvalError::new(span, ErrorKind::Unsupported(name))),
            SelectSeq => return Err(EvalError::new(span, ErrorKind::ExpectedOperator)),
            IsFiniteSet => Value::bool(self.is_finite_set(&args[0], span, depth)?),
            Print | PrintT => {
                let first = native
                    .format(&self.force(args[0].clone(), span, depth)?)
                    .at(span)?;
                if matches!(builtin, Print) {
                    let result = self.force(args[1].clone(), span, depth)?;
                    let second = native.format(&result).at(span)?;
                    self.evaluator.effects.push(format!("{first}  {second}"));
                    result
                } else {
                    self.evaluator.effects.push(first);
                    Value::bool(true)
                }
            }
            Assert => {
                if matches!(&args[0], Datum::Finite(value) if value.as_bool() == Some(true)) {
                    Value::bool(true)
                } else {
                    let message = native
                        .format(&self.force(args[1].clone(), span, depth)?)
                        .at(span)?;
                    return Err(EvalError::new(span, ErrorKind::AssertionFailed(message)));
                }
            }
            Len | Head | Tail | Append | SubSeq => {
                let args = args
                    .iter()
                    .cloned()
                    .map(|arg| self.force(arg, span, depth).map(Datum::Finite))
                    .collect::<Result<Vec<_>>>()?;
                self.sequence_builtin(builtin, &args, span)?
            }
        };
        Ok(value.into())
    }

    pub(crate) fn select_sequence(
        &mut self,
        value: Datum<'ast, 'src>,
        predicate: &OperatorClosure<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        crate::arity(1, predicate.arity(), span)?;
        let value = self.force(value, span, view.depth)?;
        let items = tuple_items(&value, span)?;
        let mut selected = Vec::new();
        for item in items.iter() {
            self.spend(1, span)?;
            let result = self.call_in(predicate, &[Argument::Value(item.clone())], span, view)?;
            if result.boolean(span)? {
                selected.push(item.clone());
            }
        }
        Ok(Value::tuple(selected).at(span)?.into())
    }

    fn tlc_get(&mut self, key: &Datum<'ast, 'src>, span: Span, depth: usize) -> Result<Value> {
        let key = self.force(key.clone(), span, depth)?;
        let Some(name) = key.as_str() else {
            return Err(EvalError::new(span, ErrorKind::Unsupported("TLC!TLCGet")));
        };
        let Some(stats) = self.evaluator.tlc_stats else {
            return Err(EvalError::new(span, ErrorKind::Unsupported("TLC!TLCGet")));
        };
        match name {
            "generated" => Ok(Value::int(stats.generated)),
            "distinct" => Ok(Value::int(stats.distinct)),
            "level" => Ok(Value::int(stats.level)),
            "stats" => Value::record([
                ("diameter", Value::int(stats.level)),
                ("distinct", Value::int(stats.distinct)),
                ("generated", Value::int(stats.generated)),
                ("queue", Value::int(stats.queue)),
            ])
            .at(span),
            _ => Err(EvalError::new(span, ErrorKind::Unsupported("TLC!TLCGet"))),
        }
    }

    fn permutations(&mut self, set: &Datum<'ast, 'src>, span: Span, depth: usize) -> Result<Value> {
        let set = self.enumerable(set.clone(), span, depth)?;
        let items = self.elements(&set, Enumeration::Normalized, span)?;
        let len = items.len();
        let count = (1..=len)
            .try_fold(1_usize, usize::checked_mul)
            .ok_or_else(|| EvalError::new(span, ErrorKind::WorkLimit))?;
        self.spend(count.saturating_mul(len + 1), span)?;
        let keys: Vec<_> = items.collect();
        let mut indices: Vec<_> = (0..len).collect();
        let mut values = Vec::with_capacity(count);
        // bound: Each iteration visits a distinct lexicographic permutation.
        loop {
            values.push(
                Value::function(
                    keys.iter()
                        .cloned()
                        .zip(indices.iter().map(|&i| keys[i].clone())),
                )
                .at(span)?,
            );
            // Next lexicographic permutation of indices, in Native key order.
            let Some(pivot) = indices.windows(2).rposition(|pair| pair[0] < pair[1]) else {
                break;
            };
            let Some(successor) = indices.iter().rposition(|&n| n > indices[pivot]) else {
                break;
            };
            indices.swap(pivot, successor);
            indices[pivot + 1..].reverse();
        }
        Ok(Value::set(values))
    }

    fn sequence_builtin(
        &mut self,
        op: Builtin,
        args: &[Datum<'ast, 'src>],
        span: Span,
    ) -> Result<Value> {
        let value = args[0].concrete(span)?;
        let sequence = Sequence::new(value, span)?;
        let len = sequence.len();
        let native = self.evaluator.native;
        match op {
            Builtin::Len => {
                let n = i32::try_from(len)
                    .map_err(|_| ValueError::SizeOverflow { len: len as u64 })
                    .at(span)?;
                Ok(Value::int(n))
            }
            Builtin::Head if len != 0 => match &sequence {
                Sequence::Text(_) => sequence.slice(0, 1, native, span),
                Sequence::Tuple(items) => Ok(items[0].clone()),
            },
            Builtin::Tail if len != 0 => sequence.slice(1, len, native, span),
            Builtin::Append => {
                let value = args[1].concrete(span)?;
                match sequence {
                    Sequence::Text(text) => {
                        let suffix = expect_string(value, span)?;
                        self.spend(text.len().saturating_add(suffix.len()).max(1), span)?;
                        native.runtime_string(format!("{text}{suffix}")).at(span)
                    }
                    Sequence::Tuple(items) => {
                        self.spend(items.len() + 1, span)?;
                        Value::tuple(items.iter().cloned().chain(std::iter::once(value.clone())))
                            .at(span)
                    }
                }
            }
            Builtin::SubSeq => {
                let start = args[1].integer(span)?;
                let end = args[2].integer(span)?;
                if start > end {
                    return sequence.slice(0, 0, native, span);
                }
                if start >= 1
                    && let (Ok(start), Ok(end)) = (usize::try_from(start - 1), usize::try_from(end))
                    && end <= len
                {
                    self.spend(end - start, span)?;
                    return sequence.slice(start, end, native, span);
                }
                Err(EvalError::new(
                    span,
                    ValueError::OutsideDomain {
                        target: value.kind(),
                    },
                ))
            }
            _ => Err(EvalError::new(
                span,
                ValueError::OutsideDomain {
                    target: value.kind(),
                },
            )),
        }
    }

    pub(crate) fn concat(&mut self, left: &Value, right: &Value, span: Span) -> Result<Value> {
        match Sequence::new(left, span)? {
            Sequence::Text(text) => {
                let suffix = expect_string(right, span)?;
                self.spend(text.len().saturating_add(suffix.len()).max(1), span)?;
                self.evaluator
                    .native
                    .runtime_string(format!("{text}{suffix}"))
                    .at(span)
            }
            Sequence::Tuple(left) => {
                let right = tuple_items(right, span)?;
                self.spend(left.len().saturating_add(right.len()), span)?;
                Value::tuple(left.iter().chain(right.iter()).cloned()).at(span)
            }
        }
    }
}

enum Sequence<'v> {
    Text(&'v str),
    Tuple(Cow<'v, [Value]>),
}

impl<'v> Sequence<'v> {
    fn new(value: &'v Value, span: Span) -> Result<Self> {
        if let Some(text) = value.as_str() {
            return Ok(Self::Text(text));
        }
        Ok(Self::Tuple(tuple_items(value, span)?))
    }

    fn len(&self) -> usize {
        match self {
            Self::Text(text) => text.encode_utf16().count(),
            Self::Tuple(items) => items.len(),
        }
    }

    fn slice(&self, start: usize, end: usize, native: Native<'_>, span: Span) -> Result<Value> {
        match self {
            Self::Text(text) => {
                let units: Vec<_> = text.encode_utf16().skip(start).take(end - start).collect();
                let substring = String::from_utf16(&units)
                    .map_err(|_| ValueError::UnsupportedStringTupleUnit)
                    .at(span)?;
                native.runtime_string(substring).at(span)
            }
            Self::Tuple(items) => Value::tuple(items[start..end].iter().cloned()).at(span),
        }
    }
}

pub(crate) fn tuple_items(value: &Value, span: Span) -> Result<Cow<'_, [Value]>> {
    if let Some(items) = value.as_tuple() {
        return Ok(Cow::Borrowed(items));
    }
    let type_error = || {
        EvalError::new(
            span,
            ErrorKind::Type {
                expected: Kind::Tuple,
                actual: value.kind(),
            },
        )
    };
    if value.kind() != Kind::Function {
        return Err(type_error());
    }
    let entries = value.entries().at(span)?;
    let mut items = vec![None; entries.len()];
    for (key, element) in entries {
        let index = key
            .as_int()
            .and_then(|n| n.checked_sub(1))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(type_error)?;
        let slot = items.get_mut(index).ok_or_else(type_error)?;
        *slot = Some(element.clone());
    }
    items
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .map(Cow::Owned)
        .ok_or_else(type_error)
}

fn expect_string(value: &Value, span: Span) -> Result<&str> {
    value.as_str().ok_or_else(|| {
        EvalError::new(
            span,
            ErrorKind::Type {
                expected: Kind::String,
                actual: value.kind(),
            },
        )
    })
}
