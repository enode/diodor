//! Symmetry reduction on packed rows.
//!
//! The rows of states that are equal up to a permutation of model values are
//! replaced by the smallest of them. TLC stores one state of each such class
//! too, and continues from the first that it finds. Here, the specification has
//! to treat the model values alike, so that it does not matter which one it is.

use std::collections::{BTreeMap, HashSet};

use diodor_values::{ModelPermutation, ModelType, Native, SymmetryGroup, Value};

use super::layout::{Leaf, Type, leaf_count};
use super::value::{Builder, Universe};
use super::{Decline, Result};

/// Largest group that every state is permuted by.
const MAX_ORDER: usize = 5040;
/// Bits of a row that one table moves, unless a single value needs more.
const PIECE: u32 = 8;
const MAX_PIECE: u32 = 12;
/// Bits that have to move together for a shift to be less work than a table.
const SHIFTED: u32 = 6;

/// A group of permutations, and a few that generate it.
pub(super) struct Group {
    permutations: SymmetryGroup,
    generators: Vec<ModelPermutation>,
    /// How to reach every other element: the one before it, and the generator
    /// that leads from there.
    path: Vec<(usize, usize)>,
}

impl Group {
    pub(super) fn new(permutations: SymmetryGroup) -> Result<Self> {
        if permutations.order() > MAX_ORDER {
            return Err(Decline("large symmetry group"));
        }
        let all: Vec<&ModelPermutation> = permutations.permutations().collect();
        let mut names: Vec<&str> = all
            .iter()
            .flat_map(|one| one.moved().map(|(name, _)| name))
            .collect();
        names.sort_unstable();
        names.dedup();
        let position = |name: &str| names.binary_search(&name).unwrap_or(0);
        let images: Vec<Vec<usize>> = all
            .iter()
            .map(|one| {
                let image = |name: &&str| position(one.image_name(name));
                names.iter().map(image).collect()
            })
            .collect();
        let mut generators = Vec::new();
        let (mut path, mut reached) = reach(&images, &generators);
        for (at, one) in images.iter().enumerate() {
            if !reached.contains(one) {
                generators.push(at);
                (path, reached) = reach(&images, &generators);
            }
        }
        if path.len() + 1 != images.len() {
            return Err(Decline("permutations that are not a group"));
        }
        let generators = generators.into_iter().map(|at| all[at].clone()).collect();
        Ok(Self {
            permutations,
            generators,
            path,
        })
    }

    pub(super) fn generators(&self) -> &[ModelPermutation] {
        &self.generators
    }

    /// Whether no permutation moves a model value in `value`.
    pub(super) fn fixes(&self, value: &Value) -> bool {
        self.permutations.is_value_fixed(value)
    }

    /// A value with its model values permuted.
    pub(super) fn image(
        &self,
        permutation: &ModelPermutation,
        native: Native<'_>,
        value: &Value,
    ) -> Result<Value> {
        if self.fixes(value) {
            return Ok(value.clone());
        }
        let image = permutation.apply(value, native);
        image.map_err(|_| Decline("value that cannot be permuted"))
    }

    /// Extend types to cover the permuted values too.
    pub(super) fn close(&self, build: &mut Builder<'_>, types: &mut [Type]) -> Result<()> {
        for of in types {
            let mut wider = self.join_moved(build, of)?;
            while !super::layout::same(&wider, of) {
                *of = wider;
                wider = self.join_moved(build, of)?;
            }
            if !Self::is_ordered(of) {
                return Err(Decline("symmetric values of several kinds"));
            }
            self.reserve_blank(build, of, false)?;
        }
        Ok(())
    }

    /// Whether TLC can order all values of the type. It orders the images of a
    /// state, and stops where that compares a string with a number. A model value
    /// without a type can be compared with everything.
    fn is_ordered(of: &Type) -> bool {
        match of {
            Type::Map(_, parts) => parts.iter().all(Self::is_ordered),
            Type::Part(keys, parts, _) => {
                !super::partial::mixes_keys(&keys.values) && parts.iter().all(Self::is_ordered)
            }
            Type::Either(parts) => match &parts[..] {
                [Type::Atom(names), other] => {
                    let mut names = names.values.iter();
                    names.all(|name| name.model_type() == Some(ModelType::Untyped))
                        && Self::is_ordered(other)
                }
                _ => false,
            },
            _ => true,
        }
    }

    /// Give values that can be missing a first value that no permutation moves,
    /// for the rows where they are.
    fn reserve_blank(&self, build: &Builder<'_>, of: &mut Type, can_miss: bool) -> Result<()> {
        match of {
            Type::Map(_, parts) => {
                for part in parts {
                    self.reserve_blank(build, part, can_miss)?;
                }
            }
            Type::Part(_, parts, _) | Type::Either(parts) => {
                for part in parts {
                    self.reserve_blank(build, part, true)?;
                }
            }
            Type::Atom(universe)
                if can_miss
                    && universe
                        .values
                        .first()
                        .is_some_and(|first| !self.fixes(first)) =>
            {
                let mut values = universe.values.clone();
                values.push(super::value::blank_value());
                *universe = build.universe(values)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn join_moved(&self, build: &mut Builder<'_>, of: &Type) -> Result<Type> {
        let mut wider = of.clone();
        for permutation in self.generators() {
            let moved = self.moved_type(build, permutation, &wider)?;
            wider = build.join_types(&wider, &moved)?;
        }
        Ok(wider)
    }

    fn moved_type(
        &self,
        build: &Builder<'_>,
        permutation: &ModelPermutation,
        of: &Type,
    ) -> Result<Type> {
        let universe = |universe: &Universe| {
            let values = universe.values.iter();
            let values = values.map(|value| self.image(permutation, build.native, value));
            build.universe_of(values.collect::<Result<_>>()?, universe.origin)
        };
        Ok(match of {
            Type::Truth | Type::Int(..) => of.clone(),
            Type::Atom(values) => Type::Atom(universe(values)?),
            Type::Set(values) => Type::Set(universe(values)?),
            Type::Map(keys, parts) => {
                let keys = keys.iter();
                let keys = keys.map(|key| self.image(permutation, build.native, key));
                let parts = parts.iter();
                let parts = parts.map(|part| self.moved_type(build, permutation, part));
                Type::Map(keys.collect::<Result<_>>()?, parts.collect::<Result<_>>()?)
            }
            Type::Either(parts) => {
                let parts = parts.iter();
                let parts = parts.map(|part| self.moved_type(build, permutation, part));
                Type::Either(parts.collect::<Result<_>>()?)
            }
            Type::Part(keys, parts, is_sequence) => {
                let moved = universe(keys)?;
                let mut ordered = vec![None; parts.len()];
                for (key, part) in keys.values.iter().zip(parts) {
                    let key = self.image(permutation, build.native, key)?;
                    let at = moved.position(&key).ok_or(Decline("function key"))?;
                    ordered[at] = Some(self.moved_type(build, permutation, part)?);
                }
                let parts: Option<Vec<Type>> = ordered.into_iter().collect();
                Type::Part(moved, parts.ok_or(Decline("function key"))?, *is_sequence)
            }
        })
    }

    /// Prepare to permute rows of this layout.
    pub(super) fn on_rows(
        &self,
        native: Native<'_>,
        types: &[Type],
        leaves: &[Leaf],
        words: usize,
    ) -> Result<RowGroup> {
        let moves = self.generators().iter().map(|permutation| {
            let mut tables = Vec::new();
            let mut start = 0;
            for of in types {
                let relation = Relation {
                    group: self,
                    permutation,
                    native,
                    leaves,
                    words,
                };
                relation.add((of, start), (of, start), &mut tables)?;
                start += leaf_count(of);
            }
            Moves::new(tables, words)
        });
        Ok(RowGroup {
            moves: moves.collect::<Result<_>>()?,
            path: self.path.clone(),
        })
    }
}

/// A breadth-first path from the identity to all that `generators` reach.
fn reach(
    images: &[Vec<usize>],
    generators: &[usize],
) -> (Vec<(usize, usize)>, HashSet<Vec<usize>>) {
    let identity: Vec<usize> = (0..images.first().map_or(0, Vec::len)).collect();
    let mut seen = HashSet::from([identity.clone()]);
    let mut found = vec![identity];
    let mut path = Vec::new();
    let mut from = 0;
    while from < found.len() {
        for (step, generator) in generators.iter().enumerate() {
            let next: Vec<usize> = found[from]
                .iter()
                .map(|image| images[*generator][*image])
                .collect();
            if seen.insert(next.clone()) {
                found.push(next);
                path.push((from, step));
            }
        }
        from += 1;
    }
    (path, seen)
}

/// A few neighbouring bits of a row, and the row each of their values gives.
struct Table {
    word: usize,
    shift: u32,
    width: u32,
    rows: Vec<Vec<u64>>,
}

/// How a permutation moves the leaves of one type to those of another.
struct Relation<'a> {
    group: &'a Group,
    permutation: &'a ModelPermutation,
    native: Native<'a>,
    leaves: &'a [Leaf],
    words: usize,
}

const OTHER: Decline = Decline("symmetric parts of different types");

impl Relation<'_> {
    fn add(
        &self,
        (from, at): (&Type, usize),
        (to, to_at): (&Type, usize),
        out: &mut Vec<Table>,
    ) -> Result<()> {
        let image = |value: &Value| self.group.image(self.permutation, self.native, value);
        match (from, to) {
            (Type::Map(keys, parts), Type::Map(others, theirs)) => {
                let mut at = at;
                for (key, part) in keys.iter().zip(parts) {
                    let key = image(key)?.key();
                    let position = others.iter().position(|other| other.key() == key);
                    let position = position.ok_or(OTHER)?;
                    let before: usize = theirs[..position].iter().map(leaf_count).sum();
                    self.add((part, at), (&theirs[position], to_at + before), out)?;
                    at += leaf_count(part);
                }
                return Ok(());
            }
            (Type::Either(parts), Type::Either(theirs)) if parts.len() == theirs.len() => {
                return self.add_kinds((parts, at), (theirs, to_at), out);
            }
            (Type::Part(keys, parts, _), Type::Part(others, theirs, _))
                if keys.len() == others.len() =>
            {
                return self.add_partial((keys, parts, at), (others, theirs, to_at), out);
            }
            (Type::Set(universe), Type::Set(other)) if universe.len() == other.len() => {
                for (bit, value) in universe.values.iter().enumerate() {
                    let to = other.position(&image(value)?).ok_or(OTHER)?;
                    self.move_bit((at, bit), (to_at, to), out);
                }
                return Ok(());
            }
            _ if leaf_count(from) != leaf_count(to) => return Err(OTHER),
            _ if leaf_count(from) == 0 => return Ok(()),
            (Type::Atom(universe), Type::Atom(other)) if universe.len() == other.len() => {
                let (leaf, to) = (self.leaves[at], self.leaves[to_at]);
                let mut rows = vec![vec![0; self.words]; 1 << leaf.width];
                for (row, value) in rows.iter_mut().zip(&universe.values) {
                    let position = other.position(&image(value)?).ok_or(OTHER)?;
                    let word = u64::try_from(position).map_err(|_| OTHER)?;
                    row[to.word] = word << to.shift;
                }
                out.push(Table {
                    word: leaf.word,
                    shift: leaf.shift,
                    width: leaf.width,
                    rows,
                });
                return Ok(());
            }
            (Type::Truth, Type::Truth) => {}
            (Type::Int(low, high), Type::Int(least, most)) if (low, high) == (least, most) => {}
            _ => return Err(OTHER),
        }
        let bits = usize::try_from(self.leaves[at].width).unwrap_or(0);
        for bit in 0..bits {
            self.move_bit((at, bit), (to_at, bit), out);
        }
        Ok(())
    }

    /// Values of several kinds, which keep their kind.
    fn add_kinds(
        &self,
        (parts, at): (&[Type], usize),
        (theirs, to_at): (&[Type], usize),
        out: &mut Vec<Table>,
    ) -> Result<()> {
        let bits = usize::try_from(self.leaves[at].width).unwrap_or(0);
        for bit in 0..bits {
            self.move_bit((at, bit), (to_at, bit), out);
        }
        let (mut from, mut to) = (at + 1, to_at + 1);
        for (part, other) in parts.iter().zip(theirs) {
            if !self.keeps_blank(part, other)? {
                return Err(Decline("symmetric values of several kinds"));
            }
            self.add((part, from), (other, to), out)?;
            from += leaf_count(part);
            to += leaf_count(other);
        }
        Ok(())
    }

    /// A function whose keys can be missing.
    fn add_partial(
        &self,
        (keys, parts, at): (&Universe, &[Type], usize),
        (others, theirs, to_at): (&Universe, &[Type], usize),
        out: &mut Vec<Table>,
    ) -> Result<()> {
        let mut from = at + usize::from(keys.len() > 0);
        for (bit, (key, part)) in keys.values.iter().zip(parts).enumerate() {
            let key = self.group.image(self.permutation, self.native, key)?;
            let to = others.position(&key).ok_or(OTHER)?;
            self.move_bit((at, bit), (to_at, to), out);
            if !self.keeps_blank(part, &theirs[to])? {
                return Err(Decline("symmetric values that can be missing"));
            }
            let before: usize = theirs[..to].iter().map(leaf_count).sum();
            self.add((part, from), (&theirs[to], to_at + 1 + before), out)?;
            from += leaf_count(part);
        }
        Ok(())
    }

    /// Whether the bits of a value that is missing, which are zero, stay zero.
    fn keeps_blank(&self, from: &Type, to: &Type) -> Result<bool> {
        Ok(match (from, to) {
            (Type::Atom(universe), Type::Atom(other)) => {
                match (universe.values.first(), other.values.first()) {
                    (Some(first), Some(blank)) => {
                        let first = self.group.image(self.permutation, self.native, first)?;
                        first.key() == blank.key()
                    }
                    _ => false,
                }
            }
            (Type::Either(parts), Type::Either(others))
            | (Type::Map(_, parts), Type::Map(_, others))
            | (Type::Part(_, parts, _), Type::Part(_, others, _)) => {
                let mut pairs = parts
                    .iter()
                    .flat_map(|one| others.iter().map(move |two| (one, two)));
                pairs.all(|(one, two)| {
                    std::mem::discriminant(one) != std::mem::discriminant(two)
                        || self.keeps_blank(one, two).unwrap_or(false)
                })
            }
            _ => true,
        })
    }

    fn move_bit(&self, from: (usize, usize), to: (usize, usize), out: &mut Vec<Table>) {
        let place = |(leaf, bit): (usize, usize)| {
            let leaf = self.leaves[leaf];
            let at = usize::try_from(leaf.shift).unwrap_or(0) + bit;
            (leaf.word + at / 64, u32::try_from(at % 64).unwrap_or(0))
        };
        let ((word, shift), (to_word, to_shift)) = (place(from), place(to));
        let mut set = vec![0; self.words];
        set[to_word] = 1 << to_shift;
        out.push(Table {
            word,
            shift,
            width: 1,
            rows: vec![vec![0; self.words], set],
        });
    }
}

/// What one permutation does to a row.
#[derive(Debug)]
struct Moves {
    /// The bits that stay as they are.
    kept: Vec<u64>,
    shifts: Vec<Shift>,
    pieces: Vec<Piece>,
}

/// Bits that all move by the same distance.
#[derive(Debug)]
struct Shift {
    word: usize,
    to: usize,
    mask: u64,
    left: u32,
}

/// Neighbouring bits that are looked up together, for one word of the image.
#[derive(Debug)]
struct Piece {
    word: usize,
    shift: u32,
    mask: u64,
    to: usize,
    table: Vec<u64>,
}

impl Table {
    /// Where its only bit goes, as a word and a position.
    fn bit(&self) -> Option<(usize, u32)> {
        let [zero, one] = self.rows.as_slice() else {
            return None;
        };
        let mut set = one.iter().enumerate().filter(|(_, bits)| **bits != 0);
        let (word, bits) = set.next()?;
        let only = set.next().is_none() && bits.is_power_of_two();
        (only && zero.iter().all(|bits| *bits == 0)).then(|| (word, bits.trailing_zeros()))
    }

    fn stays(&self) -> bool {
        self.rows.iter().enumerate().all(|(value, row)| {
            let own = u64::try_from(value).unwrap_or(u64::MAX) << self.shift;
            let here =
                |(word, bits): (usize, &u64)| *bits == if word == self.word { own } else { 0 };
            // Values past the universe are never used.
            row.iter().all(|word| *word == 0) || row.iter().enumerate().all(here)
        })
    }

    const fn end(&self) -> u32 {
        self.shift + self.width
    }
}

/// Take out the bits that move together with enough others.
fn take_shifts(tables: &mut Vec<Table>) -> Vec<Shift> {
    let mut groups: BTreeMap<(usize, usize, u32), u64> = BTreeMap::new();
    let group = |table: &Table| {
        let (to, position) = table.bit()?;
        Some((table.word, to, position.wrapping_sub(table.shift) % 64))
    };
    for table in &*tables {
        if let Some(key) = group(table) {
            *groups.entry(key).or_default() |= 1 << table.shift;
        }
    }
    groups.retain(|_, mask| mask.count_ones() >= SHIFTED);
    tables.retain(|table| group(table).is_none_or(|key| !groups.contains_key(&key)));
    let shift = |((word, to, left), mask)| Shift {
        word,
        to,
        mask,
        left,
    };
    groups.into_iter().map(shift).collect()
}

impl Moves {
    fn new(mut tables: Vec<Table>, words: usize) -> Result<Self> {
        let mut kept = vec![0; words];
        for table in tables.iter().filter(|table| table.stays()) {
            kept[table.word] |= (u64::MAX >> (64 - table.width)) << table.shift;
        }
        tables.retain(|table| !table.stays());
        let shifts = take_shifts(&mut tables);
        tables.sort_by_key(|table| (table.word, table.shift));
        let mut pieces = Vec::new();
        let mut rest = tables.as_slice();
        while let Some(first) = rest.first() {
            let near =
                |table: &&Table| table.word == first.word && table.end() - first.shift <= PIECE;
            let count = rest.iter().take_while(near).count().max(1);
            let (own, others) = rest.split_at(count);
            rest = others;
            let width = own.last().map_or(0, Table::end) - first.shift;
            if width > MAX_PIECE {
                return Err(Decline("symmetric value with many cases"));
            }
            for to in 0..words {
                let entry = |value: usize| {
                    own.iter().fold(0, |all, part| {
                        let index = (value >> (part.shift - first.shift)) & ((1 << part.width) - 1);
                        all | part.rows[index][to]
                    })
                };
                let table: Vec<u64> = (0..1_usize << width).map(entry).collect();
                if table.iter().any(|bits| *bits != 0) {
                    pieces.push(Piece {
                        word: first.word,
                        shift: first.shift,
                        mask: u64::MAX >> (64 - width),
                        to,
                        table,
                    });
                }
            }
        }
        Ok(Self {
            kept,
            shifts,
            pieces,
        })
    }

    fn apply<const L: usize>(&self, row: &[u64; L]) -> [u64; L] {
        let mut image = [0; L];
        for ((image, word), kept) in image.iter_mut().zip(row).zip(&self.kept) {
            *image = word & kept;
        }
        for shift in &self.shifts {
            image[shift.to] |= (row[shift.word] & shift.mask).rotate_left(shift.left);
        }
        for piece in &self.pieces {
            let value = (row[piece.word] >> piece.shift) & piece.mask;
            image[piece.to] |= piece.table[usize::try_from(value).unwrap_or(0)];
        }
        image
    }
}

/// A group of permutations of rows.
#[derive(Debug)]
pub(super) struct RowGroup {
    moves: Vec<Moves>,
    path: Vec<(usize, usize)>,
}

impl RowGroup {
    /// The smallest image of a row. `images` is scratch space.
    pub(super) fn smallest<const L: usize>(
        &self,
        row: &[u64; L],
        images: &mut Vec<[u64; L]>,
    ) -> [u64; L] {
        images.clear();
        images.push(*row);
        let mut smallest = *row;
        for (from, step) in &self.path {
            let image = self.moves[*step].apply(&images[*from]);
            smallest = smallest.min(image);
            images.push(image);
        }
        smallest
    }
}
