//! Homogeneous 64-element bitset [`Universe`] representation, classification,
//! and value-to-bit conversion for the Tier 2 register bytecode VM.

use diodor_values::{Enumeration, Kind, ModelType, Native, Value};

use super::super::compile::fits_mask;
use super::{AtomPool, MAX_UNIV_CANON_SPAN, RegFile, RegVal, ScalarReg};

/// Homogeneous element representation for a `<= 64`-element [`Universe`].
#[derive(Clone, Debug)]
pub enum UniverseKind {
    /// Contiguous integer interval `low .. low + len`.
    IntRange {
        /// Inclusive lower bound.
        low: i32,
        /// Number of elements (`1..=64`).
        len: u8,
    },
    /// Sorted non-contiguous integers.
    Ints(Box<[i32]>),
    /// Boolean elements in `Bindings` order.
    Bool,
    /// Homogeneous strings indexed via [`Universe::atom_ids`].
    Strings,
    /// Mutually compatible model values indexed via [`Universe::atom_ids`].
    Models,
    /// Contiguous 2D integer tuple grid `(lo0..lo0+len0) \X (lo1..lo1+len1)` in row-major order.
    IntPairGrid {
        /// Inclusive lower bound for first coordinate.
        lo0: i32,
        /// Number of values in first coordinate (`1..=64`).
        len0: u8,
        /// Inclusive lower bound for second coordinate.
        lo1: i32,
        /// Number of values in second coordinate (`1..=64`).
        len1: u8,
    },
    /// Closed small sets of homogeneous records or tuples matched by hash + exact repr.
    Values {
        /// Precomputed [`diodor_values::fast_hash_value`] parallel to [`Universe::elems`].
        hashes: Box<[u64]>,
    },
}

/// Finite `<= 64`-element homogeneous universe stored in exact `Enumeration::Bindings` order.
#[derive(Debug)]
pub struct Universe {
    /// Concrete elements in exact `Enumeration::Bindings` order.
    pub elems: Box<[Value]>,
    /// Element classification for fast lookup and unboxed iteration.
    pub kind: UniverseKind,
    /// Bitmask with the low `elems.len()` bits set.
    pub full_mask: u64,
    /// Parallel atom IDs for `Strings` and `Models` universes.
    pub atom_ids: Box<[u32]>,
    /// Dense `atom_id -> bit` table (`u8::MAX` = absent) for O(1) `ScalarReg::Atom` lookup.
    pub atom_bits: Box<[u8]>,
    /// Minimum process-global `canon_id` for dense bit lookup (`0` if unused).
    pub canon_base: u32,
    /// Dense `(canon_id - canon_base) -> bit` table (`u8::MAX` = absent).
    pub canon_bits: Box<[u8]>,
}

impl Universe {
    /// Attempt to construct a `<= 64`-element homogeneous universe from `set`.
    pub fn from_set(set: &Value, atoms: &mut AtomPool, native: Native<'_>) -> Option<Self> {
        Self::from_set_opts(set, atoms, native, false)
    }

    /// Attempt to construct a `<= 64`-element homogeneous universe from `set`,
    /// optionally permitting homogeneous tuple elements (`<<x, y>>`).
    pub fn from_set_with_tuples(
        set: &Value,
        atoms: &mut AtomPool,
        native: Native<'_>,
    ) -> Option<Self> {
        Self::from_set_opts(set, atoms, native, true)
    }

    fn from_set_opts(
        set: &Value,
        atoms: &mut AtomPool,
        native: Native<'_>,
        allow_tuples: bool,
    ) -> Option<Self> {
        if set.kind() != Kind::Set {
            return None;
        }
        if let Some((lo, hi)) = set.interval_bounds()
            && (hi == i32::MAX || (hi >= lo && i64::from(hi) - i64::from(lo) >= 64))
        {
            return None;
        }
        let elems: Vec<Value> = native
            .enumerate(set, Enumeration::Bindings)
            .ok()?
            .take(65)
            .collect();
        if elems.is_empty() || elems.len() > 64 {
            return None;
        }
        let kind = classify_universe_elems(&elems, native, allow_tuples)?;
        let atom_ids = match &kind {
            UniverseKind::Strings | UniverseKind::Models => elems
                .iter()
                .map(|v| atoms.intern_value(v))
                .collect::<Option<Vec<_>>>()?
                .into_boxed_slice(),
            _ => Box::default(),
        };
        let atom_bits = build_universe_atom_bits(&atom_ids);
        let (canon_base, canon_bits) = build_universe_canon_bits(&elems, &kind);
        let full_mask = if elems.len() == 64 {
            u64::MAX
        } else {
            (1_u64 << elems.len()) - 1
        };
        Some(Self {
            elems: elems.into_boxed_slice(),
            kind,
            full_mask,
            atom_ids,
            atom_bits,
            canon_base,
            canon_bits,
        })
    }

    /// Whether `self` and `other` have identical element sequences.
    #[must_use]
    pub fn matches_set(&self, elems: &[Value]) -> bool {
        self.elems.len() == elems.len()
            && self
                .elems
                .iter()
                .zip(elems.iter())
                .all(|(a, b)| a.same_representation(b))
    }

    /// Locate the bit index (`0..64`) of a concrete [`Value`] in this universe.
    #[inline]
    #[must_use]
    pub fn bit_of_value(&self, val: &Value, atoms: &AtomPool) -> Option<u8> {
        match &self.kind {
            UniverseKind::IntRange { low, len } => {
                let n = val.as_int()?;
                let off = i64::from(n).checked_sub(i64::from(*low))?;
                if off >= 0 && off < i64::from(*len) {
                    u8::try_from(off).ok()
                } else {
                    None
                }
            }
            UniverseKind::Ints(ints) => {
                let n = val.as_int()?;
                let pos = ints.iter().position(|&x| x == n)?;
                u8::try_from(pos).ok()
            }
            UniverseKind::Bool => {
                let b = val.as_bool()?;
                let pos = self.elems.iter().position(|v| v.as_bool() == Some(b))?;
                u8::try_from(pos).ok()
            }
            UniverseKind::Strings | UniverseKind::Models => {
                if !self.canon_bits.is_empty() {
                    let cid = val.canon_id()?;
                    let off = usize::try_from(cid.checked_sub(self.canon_base)?).ok()?;
                    let bit = *self.canon_bits.get(off)?;
                    return (bit != u8::MAX).then_some(bit);
                }
                let id = atoms.lookup_value(val)?;
                let pos = self.atom_ids.iter().position(|&a| a == id)?;
                u8::try_from(pos).ok()
            }
            UniverseKind::IntPairGrid {
                lo0,
                len0,
                lo1,
                len1,
            } => {
                let [a, b] = val.as_tuple()? else {
                    return None;
                };
                let x = i64::from(a.as_int()?).checked_sub(i64::from(*lo0))?;
                let y = i64::from(b.as_int()?).checked_sub(i64::from(*lo1))?;
                if x >= 0 && x < i64::from(*len0) && y >= 0 && y < i64::from(*len1) {
                    u8::try_from(x * i64::from(*len1) + y).ok()
                } else {
                    None
                }
            }
            UniverseKind::Values { hashes } => {
                let h = diodor_values::fast_hash_value(val);
                for (pos, &eh) in hashes.iter().enumerate() {
                    if eh == h
                        && (self.elems[pos].ptr_eq(val) || self.elems[pos].same_representation(val))
                    {
                        return u8::try_from(pos).ok();
                    }
                }
                None
            }
        }
    }

    /// Locate the bit index (`0..64`) of register `reg` in this universe.
    #[inline]
    #[must_use]
    pub(crate) fn bit_of_reg_slot(&self, regs: &RegFile, reg: u8, atoms: &AtomPool) -> Option<u8> {
        match (regs.get(reg), &self.kind) {
            (ScalarReg::Int(n), UniverseKind::IntRange { low, len }) => {
                let off = i64::from(n).checked_sub(i64::from(*low))?;
                (off >= 0 && off < i64::from(*len))
                    .then(|| u8::try_from(off).ok())
                    .flatten()
            }
            (ScalarReg::Int(n), UniverseKind::Ints(ints)) => ints
                .iter()
                .position(|&x| x == n)
                .and_then(|p| u8::try_from(p).ok()),
            (ScalarReg::Bool(b), UniverseKind::Bool) => self
                .elems
                .iter()
                .position(|v| v.as_bool() == Some(b))
                .and_then(|p| u8::try_from(p).ok()),
            (ScalarReg::Atom(id), UniverseKind::Strings | UniverseKind::Models) => {
                if !self.atom_bits.is_empty() {
                    let bit = *self.atom_bits.get(usize::try_from(id).ok()?)?;
                    return (bit != u8::MAX).then_some(bit);
                }
                self.atom_ids
                    .iter()
                    .position(|&a| a == id)
                    .and_then(|p| u8::try_from(p).ok())
            }
            (ScalarReg::Boxed, _) => self.bit_of_value(regs.get_boxed(reg)?, atoms),
            _ => None,
        }
    }

    /// Locate the bit index (`0..64`) of a [`RegVal`] in this universe.
    #[inline]
    #[must_use]
    pub fn bit_of_reg(&self, val: &RegVal, atoms: &AtomPool) -> Option<u8> {
        match (val, &self.kind) {
            (RegVal::Int(n), UniverseKind::IntRange { low, len }) => {
                let off = i64::from(*n).checked_sub(i64::from(*low))?;
                (off >= 0 && off < i64::from(*len))
                    .then(|| u8::try_from(off).ok())
                    .flatten()
            }
            (RegVal::Int(n), UniverseKind::Ints(ints)) => ints
                .iter()
                .position(|&x| x == *n)
                .and_then(|p| u8::try_from(p).ok()),
            (RegVal::Bool(b), UniverseKind::Bool) => self
                .elems
                .iter()
                .position(|v| v.as_bool() == Some(*b))
                .and_then(|p| u8::try_from(p).ok()),
            (RegVal::Atom(id), UniverseKind::Strings | UniverseKind::Models) => {
                if !self.atom_bits.is_empty() {
                    let bit = *self.atom_bits.get(usize::try_from(*id).ok()?)?;
                    return (bit != u8::MAX).then_some(bit);
                }
                self.atom_ids
                    .iter()
                    .position(|&a| a == *id)
                    .and_then(|p| u8::try_from(p).ok())
            }
            (RegVal::Boxed(v), _) => self.bit_of_value(v, atoms),
            _ => None,
        }
    }

    /// Convert a concrete runtime set [`Value`] into a bitmask over this universe.
    /// Returns `None` if `set` is not a set or contains any element outside `self`.
    #[inline]
    #[must_use]
    pub fn value_to_mask(&self, set: &Value, atoms: &AtomPool) -> Option<u64> {
        if let Some((lo, hi)) = set.interval_bounds() {
            return self.interval_to_mask(lo, hi);
        }
        let raw = set.explicit_set_raw()?;
        let mut mask = 0_u64;
        for elem in raw {
            let bit = self.bit_of_value(elem, atoms)?;
            mask |= 1_u64 << bit;
        }
        Some(mask)
    }

    /// The mask of a set that a program reads. The interpreter keeps a set whose
    /// origin a mask does not hold.
    #[inline]
    #[must_use]
    pub fn unboxed_mask(&self, set: &Value, atoms: &AtomPool) -> Option<u64> {
        fits_mask(set).then(|| self.value_to_mask(set, atoms))?
    }

    fn interval_to_mask(&self, lo: i32, hi: i32) -> Option<u64> {
        if hi < lo {
            return Some(0);
        }
        if hi == i32::MAX {
            return None;
        }
        let span = i64::from(hi) - i64::from(lo) + 1;
        if span > 64 {
            return None;
        }
        match &self.kind {
            UniverseKind::IntRange { low, len } => {
                let start = i64::from(lo) - i64::from(*low);
                let end = i64::from(hi) - i64::from(*low);
                if start < 0 || end >= i64::from(*len) {
                    return None;
                }
                let count = u32::try_from(span).ok()?;
                let shift = u32::try_from(start).ok()?;
                let bits = if count == 64 {
                    u64::MAX
                } else {
                    (1_u64 << count) - 1
                };
                Some(bits << shift)
            }
            UniverseKind::Ints(ints) => {
                let mut mask = 0_u64;
                let mut cur = lo;
                while cur <= hi {
                    let pos = ints.iter().position(|&x| x == cur)?;
                    mask |= 1_u64 << pos;
                    cur = cur.checked_add(1)?;
                }
                Some(mask)
            }
            _ => None,
        }
    }

    /// Return the unboxed [`ScalarReg`] for element `bit` without cloning heap memory.
    #[inline]
    #[must_use]
    pub(crate) fn elem_to_scalar(&self, bit: u8) -> Option<ScalarReg> {
        let idx = usize::from(bit);
        match &self.kind {
            UniverseKind::IntRange { low, len } => {
                (bit < *len).then(|| ScalarReg::Int(low.wrapping_add(i32::from(bit))))
            }
            UniverseKind::Ints(ints) => ints.get(idx).copied().map(ScalarReg::Int),
            UniverseKind::Bool => self.elems.get(idx)?.as_bool().map(ScalarReg::Bool),
            UniverseKind::Strings | UniverseKind::Models => {
                self.atom_ids.get(idx).copied().map(ScalarReg::Atom)
            }
            UniverseKind::IntPairGrid { .. } | UniverseKind::Values { .. } => None,
        }
    }

    /// Return the unboxed [`RegVal`] for element `bit` without cloning heap memory.
    #[inline]
    #[must_use]
    pub fn elem_to_reg(&self, bit: u8) -> Option<RegVal> {
        let idx = usize::from(bit);
        match &self.kind {
            UniverseKind::IntRange { low, len } => {
                (bit < *len).then(|| RegVal::Int(low.wrapping_add(i32::from(bit))))
            }
            UniverseKind::Ints(ints) => ints.get(idx).copied().map(RegVal::Int),
            UniverseKind::Bool => self.elems.get(idx)?.as_bool().map(RegVal::Bool),
            UniverseKind::Strings | UniverseKind::Models => {
                self.atom_ids.get(idx).copied().map(RegVal::Atom)
            }
            UniverseKind::IntPairGrid { .. } | UniverseKind::Values { .. } => {
                self.elems.get(idx).cloned().map(RegVal::Boxed)
            }
        }
    }

    /// Materialize a bitmask back into an explicit [`Value::set`] in exact `Bindings` order.
    #[must_use]
    pub fn mask_to_value(&self, mut bits: u64) -> Value {
        if bits == 0 {
            return Value::empty_set();
        }
        let count = usize::try_from(bits.count_ones()).unwrap_or(0);
        let mut out = Vec::with_capacity(count);
        while bits != 0 {
            let idx = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            if let Some(elem) = self.elems.get(idx) {
                out.push(elem.clone());
            }
        }
        Value::set(out)
    }
}

fn build_universe_atom_bits(atom_ids: &[u32]) -> Box<[u8]> {
    if atom_ids.is_empty() {
        return Box::default();
    }
    let Some(&max_id) = atom_ids.iter().max() else {
        return Box::default();
    };
    let Some(table_len) = usize::try_from(max_id).ok().and_then(|m| m.checked_add(1)) else {
        return Box::default();
    };
    if table_len > 256 {
        return Box::default();
    }
    let mut table = vec![u8::MAX; table_len];
    for (bit, &id) in atom_ids.iter().enumerate() {
        if let (Ok(idx), Ok(b)) = (usize::try_from(id), u8::try_from(bit)) {
            table[idx] = b;
        }
    }
    table.into_boxed_slice()
}

fn build_universe_canon_bits(elems: &[Value], kind: &UniverseKind) -> (u32, Box<[u8]>) {
    if !matches!(kind, UniverseKind::Strings | UniverseKind::Models) || elems.is_empty() {
        return (0, Box::default());
    }
    let mut min_cid = u32::MAX;
    let mut max_cid = 0_u32;
    for elem in elems {
        let Some(cid) = elem.canon_id() else {
            return (0, Box::default());
        };
        min_cid = min_cid.min(cid);
        max_cid = max_cid.max(cid);
    }
    let span = usize::try_from(max_cid - min_cid)
        .ok()
        .and_then(|d| d.checked_add(1));
    let Some(span) = span.filter(|&s| s <= MAX_UNIV_CANON_SPAN) else {
        return (0, Box::default());
    };
    let mut bits = vec![u8::MAX; span].into_boxed_slice();
    for (pos, elem) in elems.iter().enumerate() {
        let Some(cid) = elem.canon_id() else {
            return (0, Box::default());
        };
        let Ok(off) = usize::try_from(cid - min_cid) else {
            return (0, Box::default());
        };
        let Ok(bit) = u8::try_from(pos) else {
            return (0, Box::default());
        };
        bits[off] = bit;
    }
    (min_cid, bits)
}

fn classify_universe_elems(
    elems: &[Value],
    native: Native<'_>,
    allow_tuples: bool,
) -> Option<UniverseKind> {
    let first_kind = elems.first()?.kind();
    if !elems.iter().all(|v| v.kind() == first_kind) {
        return None;
    }
    match first_kind {
        Kind::Int => {
            let ints: Vec<i32> = elems.iter().map(Value::as_int).collect::<Option<_>>()?;
            let low = ints[0];
            let contiguous = ints.iter().enumerate().all(|(i, &v)| {
                i32::try_from(i).ok().and_then(|off| low.checked_add(off)) == Some(v)
            });
            if contiguous {
                Some(UniverseKind::IntRange {
                    low,
                    len: u8::try_from(ints.len()).ok()?,
                })
            } else {
                Some(UniverseKind::Ints(ints.into_boxed_slice()))
            }
        }
        Kind::Bool => Some(UniverseKind::Bool),
        Kind::String => Some(UniverseKind::Strings),
        Kind::Model => {
            let mut seen_typed: Option<char> = None;
            for elem in elems {
                if let Some(ModelType::Typed(ch)) = elem.model_type() {
                    if let Some(prev) = seen_typed {
                        if prev != ch {
                            return None;
                        }
                    } else {
                        seen_typed = Some(ch);
                    }
                }
            }
            for pair in elems.windows(2) {
                if native.eq(&pair[0], &pair[1]).is_err() {
                    return None;
                }
            }
            Some(UniverseKind::Models)
        }
        Kind::Record => classify_comparable_values_universe(elems, native, false),
        Kind::Tuple if allow_tuples => try_classify_int_pair_grid(elems)
            .or_else(|| classify_comparable_values_universe(elems, native, true)),
        _ => None,
    }
}

fn try_classify_int_pair_grid(elems: &[Value]) -> Option<UniverseKind> {
    let mut pairs = Vec::with_capacity(elems.len());
    for v in elems {
        let [a, b] = v.as_tuple()? else {
            return None;
        };
        pairs.push((a.as_int()?, b.as_int()?));
    }
    let (lo0, lo1) = *pairs.first()?;
    let mut len1 = 0_usize;
    for &(x, y) in &pairs {
        let expected_y = i64::from(lo1).checked_add(i64::try_from(len1).ok()?)?;
        if x == lo0 && i64::from(y) == expected_y {
            len1 += 1;
        } else {
            break;
        }
    }
    if len1 == 0 || !pairs.len().is_multiple_of(len1) {
        return None;
    }
    let len0 = pairs.len() / len1;
    for i in 0..len0 {
        let ex = i64::from(lo0).checked_add(i64::try_from(i).ok()?)?;
        for j in 0..len1 {
            let ey = i64::from(lo1).checked_add(i64::try_from(j).ok()?)?;
            let (px, py) = pairs[i * len1 + j];
            if i64::from(px) != ex || i64::from(py) != ey {
                return None;
            }
        }
    }
    Some(UniverseKind::IntPairGrid {
        lo0,
        len0: u8::try_from(len0).ok()?,
        lo1,
        len1: u8::try_from(len1).ok()?,
    })
}

fn classify_comparable_values_universe(
    elems: &[Value],
    native: Native<'_>,
    all_pairs: bool,
) -> Option<UniverseKind> {
    if all_pairs {
        for (i, a) in elems.iter().enumerate() {
            for b in &elems[i + 1..] {
                if native.eq(a, b).is_err() {
                    return None;
                }
            }
        }
    } else {
        for pair in elems.windows(2) {
            if native.eq(&pair[0], &pair[1]).is_err() {
                return None;
            }
        }
    }
    let hashes: Vec<u64> = elems.iter().map(diodor_values::fast_hash_value).collect();
    Some(UniverseKind::Values {
        hashes: hashes.into_boxed_slice(),
    })
}
