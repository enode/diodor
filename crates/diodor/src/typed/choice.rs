//! Values that are of one kind in some states and of another kind in others,
//! such as `NULL` or a number.

use std::rc::Rc;

use diodor_values::{Kind, ModelType, Value};

use super::graph::{Node, Word};
use super::layout::Type;
use super::value::{Builder, Cases, Shape, Universe, Val};
use super::{Decline, Result};

/// Largest number of values of different kinds that are told apart by one
/// index.
pub(super) const MAX_MIXED: usize = 256;

/// One of several values of different shapes. The others mean nothing, and can
/// fail.
#[derive(Debug)]
pub(super) struct Choice {
    /// The position in `parts`.
    pub(super) which: Node,
    /// In the order of their shapes' ranks.
    pub(super) parts: Vec<Val>,
}

pub(super) const fn rank(shape: Shape) -> usize {
    match shape {
        Shape::Atom | Shape::Fail => 0,
        Shape::Truth => 1,
        Shape::Int => 2,
        Shape::Set => 3,
        Shape::Map => 4,
    }
}

pub(super) fn kind_rank(value: &Value) -> usize {
    rank(Val::Const(value.clone()).shape())
}

pub(super) const fn type_rank(of: &Type) -> usize {
    match of {
        Type::Atom(_) | Type::Either(_) => 0,
        Type::Truth => 1,
        Type::Int(..) => 2,
        Type::Set(_) => 3,
        Type::Map(..) | Type::Part(..) => 4,
    }
}

/// Which part of a type holds a value.
pub(super) fn part_of(parts: &[Type], value: &Value) -> Option<usize> {
    let rank = kind_rank(value);
    parts.iter().position(|part| type_rank(part) == rank)
}

impl Builder<'_> {
    /// Fails where an operand since `start` was of another kind than it had to.
    pub(super) fn wrong_kinds(&mut self, start: usize) -> Option<Node> {
        let wrong = self.wrong_kinds.split_off(start);
        let mut all = None;
        for node in wrong {
            all = self.either_failure(all, Some(node));
        }
        all
    }

    fn is_part(&mut self, which: Node, at: usize) -> Node {
        let at = self.graph.constant(Word::try_from(at).unwrap_or(Word::MAX));
        self.graph.eq(which, at)
    }

    /// The value by kind, each with the condition that it is of that kind.
    pub(super) fn pieces(&mut self, value: &Val) -> Result<Vec<(Node, Val)>> {
        match value {
            Val::Either(choice) => {
                let parts = choice.parts.iter().enumerate();
                let parts = parts.map(|(at, part)| (self.is_part(choice.which, at), part.clone()));
                Ok(parts.collect())
            }
            Val::Atom(universe, index) => self.atom_pieces(&Rc::clone(universe), *index),
            _ => Ok(vec![(self.graph.truth(true), value.clone())]),
        }
    }

    fn atom_pieces(&mut self, universe: &Universe, index: Node) -> Result<Vec<(Node, Val)>> {
        let mut pieces = Vec::new();
        for rank in 0..=4 {
            let own = |value: &Value| kind_rank(value) == rank;
            let Some(spare) = universe.values.iter().find(|value| own(value)) else {
                continue;
            };
            let here = universe.values.iter();
            let here = here.map(|value| Some(Word::from(own(value)))).collect();
            let values = universe.values.iter();
            let values = values.map(|value| Some(if own(value) { value } else { spare }.clone()));
            let values: Vec<_> = values.collect();
            let mut piece = self.lookup(&values, index)?;
            // Functions with other keys are one of a list of values.
            if rank == 4 && self::rank(piece.shape()) != rank {
                piece = Val::Part(self.partial(&piece)?);
            }
            if self::rank(piece.shape()) != rank {
                return Err(Decline("value of several kinds"));
            }
            pieces.push((self.graph.table(index, here), piece));
        }
        Ok(pieces)
    }

    /// The value whose condition holds. Exactly one does.
    pub(super) fn one_of(&mut self, pieces: &[(Node, Val)]) -> Result<Val> {
        let mut parts: Vec<(usize, Val)> = Vec::new();
        let mut which = Vec::new();
        let mut single = Vec::with_capacity(pieces.len());
        for (here, value) in pieces {
            for (own, piece) in self.pieces(value)? {
                single.push((self.graph.and(*here, own), piece));
            }
        }
        for (here, value) in &single {
            if self.graph.is_false(*here) {
                continue;
            }
            let rank = rank(value.shape());
            let at = parts.partition_point(|(other, _)| *other < rank);
            match parts.get_mut(at) {
                Some((other, before)) if *other == rank => {
                    let both = self.select(*here, value, &before.clone())?;
                    *before = both;
                }
                _ => parts.insert(at, (rank, value.clone())),
            }
            which.push((*here, rank));
        }
        if let [(_, only)] = &parts[..] {
            return Ok(only.clone());
        }
        let position = |rank: usize| {
            let at = parts.iter().position(|(other, _)| *other == rank);
            Word::try_from(at.unwrap_or(0)).unwrap_or(0)
        };
        let mut index = self.graph.constant(0);
        for (here, rank) in which {
            let own = self.graph.constant(position(rank));
            index = self.graph.select(here, own, index);
        }
        Ok(Val::Either(Rc::new(Choice {
            which: index,
            parts: parts.into_iter().map(|(_, part)| part).collect(),
        })))
    }

    /// `a` where `condition` holds and `b` elsewhere, which are of different
    /// kinds.
    pub(super) fn select_kinds(&mut self, condition: Node, a: &Val, b: &Val) -> Result<Val> {
        let otherwise = self.graph.not(condition);
        let mut pieces = Vec::new();
        for (side, value) in [(condition, a), (otherwise, b)] {
            for (here, piece) in self.pieces(value)? {
                pieces.push((self.graph.and(side, here), piece));
            }
        }
        self.one_of(&pieces)
    }

    /// The part with this shape, failing where the value is another one. `None`
    /// if it never has this shape.
    pub(super) fn with_shape(&mut self, value: &Val, shape: Shape) -> Result<Option<Val>> {
        let (Val::Either(_) | Val::Atom(..)) = value else {
            return Ok(None);
        };
        let pieces = self.pieces(value)?;
        let piece = pieces.iter().find(|(_, piece)| piece.shape() == shape);
        let Some((here, piece)) = piece else {
            return Ok(None);
        };
        // What the value is used for need not read it, as in `x < 9` where `x`
        // is at most 5, so the expression has to fail too.
        let (yes, no) = (self.graph.truth(true), self.graph.fail());
        let wrong = self.graph.select(*here, yes, no);
        if self.graph.can_fail(wrong) {
            self.wrong_kinds.push(wrong);
        }
        self.only_where(*here, piece).map(Some)
    }

    pub(super) fn choice_failure(&mut self, choice: &Choice) -> Option<Node> {
        let yes = self.graph.truth(true);
        let which = self.graph.after(choice.which, yes);
        let mut all = self.graph.can_fail(which).then_some(which);
        for (at, part) in choice.parts.iter().enumerate() {
            let Some(fails) = self.failure(part) else {
                continue;
            };
            let here = self.is_part(choice.which, at);
            let fails = self.graph.select(here, fails, yes);
            let fails = self.graph.can_fail(fails).then_some(fails);
            all = self.either_failure(all, fails);
        }
        all
    }

    pub(super) fn guarded_choice(&mut self, first: Node, choice: &Choice) -> Result<Val> {
        let parts = choice.parts.iter();
        let parts = parts.map(|part| self.guarded(Some(first), part.clone()));
        let parts = parts.collect::<Result<_>>()?;
        Ok(Val::Either(Rc::new(Choice {
            which: self.graph.after(first, choice.which),
            parts,
        })))
    }

    pub(super) fn choice_cases(&mut self, choice: &Choice, limit: usize) -> Option<Cases> {
        let (mut all, mut index) = (Vec::new(), self.graph.constant(0));
        for (at, part) in choice.parts.iter().enumerate() {
            let (values, own) = self.cases(part, limit)?;
            let own = self.graph.offset(own, i64::try_from(all.len()).ok()?);
            all.extend(values);
            if all.len() > limit {
                return None;
            }
            let here = self.is_part(choice.which, at);
            index = self.graph.select(here, own, index);
        }
        Some((all, index))
    }

    pub(super) fn equal_kinds(&mut self, a: &Val, b: &Val) -> Result<Node> {
        let (a, b) = (self.pieces(a)?, self.pieces(b)?);
        let mut parts = Vec::with_capacity(a.len() * b.len());
        for (one, x) in &a {
            for (other, y) in &b {
                let both = self.graph.and(*one, *other);
                if self.graph.is_false(both) {
                    continue;
                }
                let equal = if x.shape() == y.shape() {
                    self.equal(x, y)?
                } else {
                    self.unlike(x, y)
                };
                parts.push((both, equal));
            }
        }
        Ok(self.quantify(&parts, false))
    }

    /// Compare values of different kinds. Only a model value can be compared
    /// with any other one.
    pub(super) fn unlike(&mut self, a: &Val, b: &Val) -> Node {
        for side in [a, b] {
            let words = |values: &[Value]| {
                let is_untyped = |value: &Value| value.model_type() == Some(ModelType::Untyped);
                let equal = values.iter().map(|value| is_untyped(value).then_some(0));
                equal.collect::<Vec<_>>()
            };
            match side {
                Val::Atom(universe, index) => {
                    let words = words(&universe.values);
                    return self.graph.table(*index, words);
                }
                Val::Const(value) if value.kind() == Kind::Model => {
                    return match words(std::slice::from_ref(value))[..] {
                        [Some(_)] => self.graph.truth(false),
                        _ => self.graph.fail(),
                    };
                }
                _ => {}
            }
        }
        self.graph.fail()
    }

    /// The types of the kinds of values that a type has.
    pub(super) fn type_pieces(&mut self, of: &Type) -> Result<Vec<Type>> {
        let Type::Atom(universe) = of else {
            return Ok(match of {
                Type::Either(parts) => parts.clone(),
                _ => vec![of.clone()],
            });
        };
        let mut pieces = Vec::new();
        for rank in 0..=4 {
            let own = universe.values.iter();
            let own: Vec<Value> = own.filter(|one| kind_rank(one) == rank).cloned().collect();
            if own.is_empty() {
                continue;
            }
            if rank == 0 {
                pieces.push(Type::Atom(self.universe(own)?));
                continue;
            }
            if rank == 4 {
                let functions = Type::Atom(self.universe(own)?);
                let parts = self.type_parts(&functions)?;
                let (keys, parts, is_sequence) = parts.ok_or(Decline("function value"))?;
                pieces.push(Type::Part(keys, parts, is_sequence));
                continue;
            }
            let mut all: Option<Type> = None;
            for value in own {
                let next = self.type_of(&Val::Const(value))?;
                all = Some(match all {
                    Some(before) => self.join_types(&before, &next)?,
                    None => next,
                });
            }
            pieces.extend(all);
        }
        Ok(pieces)
    }

    /// The type of values of several kinds.
    pub(super) fn join_kinds(&mut self, a: &Type, b: &Type) -> Result<Type> {
        let mut pieces = self.type_pieces(a)?;
        for next in self.type_pieces(b)? {
            let rank = type_rank(&next);
            let at = pieces.partition_point(|piece| type_rank(piece) < rank);
            match pieces.get(at) {
                Some(before) if type_rank(before) == rank => {
                    pieces[at] = self.join_types(&before.clone(), &next)?;
                }
                _ => pieces.insert(at, next),
            }
        }
        match &pieces[..] {
            [only] => Ok(only.clone()),
            [] => Err(Decline("value without a type")),
            _ => Ok(Type::Either(pieces)),
        }
    }

    /// The leaves that change when a variable becomes this value. Parts of
    /// other kinds are blank, so that equal values have equal rows.
    pub(super) fn write_choice(
        &mut self,
        parts: &[Type],
        value: &Val,
        at: &mut u32,
        out: &mut Vec<(u32, Node)>,
    ) -> Result<()> {
        let pieces = self.pieces(value)?;
        let fits = |piece: &Val| {
            let own = rank(piece.shape());
            parts.iter().any(|part| type_rank(part) == own)
        };
        if !pieces.iter().all(|(_, piece)| fits(piece)) {
            return Err(Decline("value of another kind than its type"));
        }
        let mut which = self.graph.constant(0);
        let mut values = Vec::with_capacity(parts.len());
        for (position, part) in parts.iter().enumerate() {
            let blank = Self::blank(part)?;
            let own = pieces
                .iter()
                .find(|(_, piece)| rank(piece.shape()) == type_rank(part));
            values.push(match own {
                Some((here, piece)) => {
                    let position = Word::try_from(position).unwrap_or(0);
                    let position = self.graph.constant(position);
                    which = self.graph.select(*here, position, which);
                    self.select(*here, piece, &blank)?
                }
                None => blank,
            });
        }
        out.push((*at, which));
        *at += 1;
        for (part, value) in parts.iter().zip(&values) {
            self.write(part, value, at, out)?;
        }
        Ok(())
    }
}
