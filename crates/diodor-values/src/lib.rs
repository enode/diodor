//! Immutable finite TLA+ values. Use [`Value::key`] for visited states and
//! [`Native`] for the evaluator's fallible operations.

#![forbid(unsafe_code)]

mod error;
mod fast_hash;
mod fingerprint;
mod format;
mod integer;
mod key;
mod native;
mod symmetry;
mod worker_caches;

pub use error::{Comparison, ValueError};
pub use fast_hash::{FastBuildHasher, FastHashMap, FastHasher};
pub use fingerprint::{Fingerprint, FingerprintError};
pub use integer::{
    ArithmeticError, ArithmeticOp, LiteralError, arithmetic, negate, parse_integer_literal,
};
pub use key::{ValueKey, compare_value, equal_value, fast_hash_value, hash_value, repr_hash_value};
pub use native::{Enumeration, Native, SetBindingOrder, SetElements, TextOrder};
pub use symmetry::{
    ExactSymRep, FlatSlotSpec, ModelPermutation, PackedSlotIds, ParentOrbitSig, SymmetryError,
    SymmetryGroup, ViewState,
};
pub use worker_caches::clear_worker_caches;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

/// The retained value representation, observable in native operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kind {
    /// A Boolean.
    Bool,
    /// A signed 32-bit integer.
    Int,
    /// A string.
    String,
    /// A named TLC model value.
    Model,
    /// An explicit set or integer interval.
    Set,
    /// A tuple with consecutive keys starting at one.
    Tuple,
    /// A record with string field names.
    Record,
    /// A finite function with explicit keys or an interval domain.
    Function,
}

/// The optional type prefix of a TLC model value name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelType {
    /// The name has no recognized type prefix.
    Untyped,
    /// The name starts with this nonzero UTF-16 code unit, an underscore, and a suffix.
    Typed(char),
}

/// A concrete value. Clones share strings and compound values.
#[derive(Clone, Debug)]
pub struct Value(Repr);

#[derive(Clone, Debug)]
enum Repr {
    Bool(bool),
    Int(i32),
    String(Arc<TextData>),
    Model(Arc<TextData>),
    Set(Arc<SetData>),
    Interval(IntRange),
    Tuple(Arc<TupleData>),
    Record(Arc<MapData>),
    Function(Arc<MapData>),
    IntervalFunction(Arc<IntervalFunction>),
}

pub(crate) type Entry = (Value, Value);

pub(crate) const SYM_HAS_MODEL: u8 = 1 << 0;
pub(crate) const SYM_UNSAFE_SELF_CMP: u8 = 1 << 1;

#[inline]
pub(crate) fn slice_sym_flags(values: &[Value]) -> u8 {
    let mut flags = 0_u8;
    for v in values {
        flags |= v.sym_flags();
        if flags == (SYM_HAS_MODEL | SYM_UNSAFE_SELF_CMP) {
            break;
        }
    }
    flags
}

#[inline]
pub(crate) fn set_sym_flags(raw: &[Value]) -> u8 {
    let mut flags = slice_sym_flags(raw);
    if raw.len() > 1 {
        flags |= SYM_UNSAFE_SELF_CMP;
    }
    flags
}

const ATOM_POS_MAX_SPAN: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AtomPosKind {
    String,
    ModelUntyped,
    ModelTyped(char),
    ModelMixed,
}

#[derive(Clone, Debug)]
pub(crate) struct AtomPos {
    pub(crate) kind: AtomPosKind,
    base: u32,
    len: u8,
    slots: [u8; ATOM_POS_MAX_SPAN],
}

impl AtomPos {
    fn from_keys(keys: &[Value]) -> Option<Box<Self>> {
        let first = keys.first()?;
        let (kind, min_id, max_id) = match &first.0 {
            Repr::String(t) => {
                let (min_id, max_id) = string_canon_span(keys, t.canon_id)?;
                (AtomPosKind::String, min_id, max_id)
            }
            Repr::Model(t) => model_canon_span(keys, t.canon_id, t.model_type)?,
            _ => return None,
        };
        let span = usize::try_from(max_id.checked_sub(min_id)?.checked_add(1)?).ok()?;
        if span > ATOM_POS_MAX_SPAN {
            return None;
        }
        let len = u8::try_from(span).ok()?;
        let mut slots = [u8::MAX; ATOM_POS_MAX_SPAN];
        for (pos, key) in keys.iter().enumerate() {
            let id = match &key.0 {
                Repr::String(t) | Repr::Model(t) => t.canon_id,
                _ => return None,
            };
            let off = usize::try_from(id - min_id).ok()?;
            let pos_u8 = u8::try_from(pos).ok()?;
            if pos_u8 == u8::MAX {
                return None;
            }
            slots[off] = pos_u8;
        }
        Some(Box::new(Self {
            kind,
            base: min_id,
            len,
            slots,
        }))
    }

    #[inline]
    pub(crate) fn get_nonzero(&self, canon_id: u32) -> Option<usize> {
        if canon_id == 0 || canon_id < self.base {
            return None;
        }
        let off = usize::try_from(canon_id - self.base).ok()?;
        if off >= usize::from(self.len) {
            return None;
        }
        let pos = self.slots[off];
        (pos != u8::MAX).then(|| usize::from(pos))
    }
}

fn string_canon_span(keys: &[Value], first_id: u32) -> Option<(u32, u32)> {
    if first_id == 0 {
        return None;
    }
    let mut min_id = first_id;
    let mut max_id = first_id;
    for key in &keys[1..] {
        let Repr::String(t) = &key.0 else {
            return None;
        };
        if t.canon_id == 0 {
            return None;
        }
        min_id = min_id.min(t.canon_id);
        max_id = max_id.max(t.canon_id);
    }
    Some((min_id, max_id))
}

fn model_canon_span(
    keys: &[Value],
    first_id: u32,
    first_type: ModelType,
) -> Option<(AtomPosKind, u32, u32)> {
    if first_id == 0 {
        return None;
    }
    let mut kind = match first_type {
        ModelType::Untyped => AtomPosKind::ModelUntyped,
        ModelType::Typed(c) => AtomPosKind::ModelTyped(c),
    };
    let mut min_id = first_id;
    let mut max_id = first_id;
    for key in &keys[1..] {
        let Repr::Model(t) = &key.0 else {
            return None;
        };
        if t.canon_id == 0 {
            return None;
        }
        let next_kind = match t.model_type {
            ModelType::Untyped => AtomPosKind::ModelUntyped,
            ModelType::Typed(c) => AtomPosKind::ModelTyped(c),
        };
        if kind != next_kind {
            kind = AtomPosKind::ModelMixed;
        }
        min_id = min_id.min(t.canon_id);
        max_id = max_id.max(t.canon_id);
    }
    Some((kind, min_id, max_id))
}

#[derive(Debug)]
pub(crate) struct MapDomain {
    pub(crate) keys: Box<[Value]>,
    pub(crate) canonical: Option<Arc<[usize]>>,
    pub(crate) key_hashes: Box<[u64]>,
    pub(crate) repr_tag: u64,
    pub(crate) int_range: Option<IntRange>,
    pub(crate) atom_pos: Option<Box<AtomPos>>,
    pub(crate) sym_flags: u8,
}

impl MapDomain {
    fn from_keys(keys: Vec<Value>, kind: Kind) -> Result<Self, ValueError> {
        check_size(u64::try_from(keys.len()).unwrap_or(u64::MAX))?;
        let canonical = compute_canonical_indices(&keys, key::compare, false);
        let raw = keys.into_boxed_slice();
        if let Some(indices) = &canonical {
            for pair in indices.windows(2) {
                if key::compare(&raw[pair[0]], &raw[pair[1]]).is_eq() {
                    return Err(ValueError::DuplicateDomainKey { kind });
                }
            }
        }
        let int_range = if canonical.is_none() && !raw.is_empty() {
            raw.first()
                .and_then(Value::as_int)
                .zip(raw.last().and_then(Value::as_int))
                .and_then(|(low, high)| {
                    let range = IntRange { low, high };
                    (range.len() == raw.len() as u64).then_some(range)
                })
        } else {
            None
        };
        let atom_pos = if int_range.is_none() {
            AtomPos::from_keys(&raw)
        } else {
            None
        };
        let key_hashes: Box<[u64]> = raw.iter().map(fast_hash_value).collect();
        let repr_tag = canonical.as_ref().map_or(0, |canon| {
            use std::hash::{Hash as _, Hasher as _};
            let mut hasher = FastHasher::default();
            0x7e32_u64.hash(&mut hasher);
            for &idx in canon.iter() {
                idx.hash(&mut hasher);
            }
            hasher.finish()
        });
        let sym_flags = if kind == Kind::Record {
            0
        } else {
            slice_sym_flags(&raw)
        };
        Ok(Self {
            keys: raw,
            canonical,
            key_hashes,
            repr_tag,
            int_range,
            atom_pos,
            sym_flags,
        })
    }

    #[inline]
    pub(crate) const fn has_model_atom(&self) -> bool {
        (self.sym_flags & SYM_HAS_MODEL) != 0
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub(crate) fn canonical_idx(&self, index: usize) -> usize {
        self.canonical.as_ref().map_or(index, |order| order[index])
    }

    #[inline]
    pub(crate) fn same_representation(&self, other: &Self) -> bool {
        self.keys.len() == other.keys.len()
            && same_canonical(self.canonical.as_ref(), other.canonical.as_ref())
            && self.key_hashes == other.key_hashes
            && self
                .keys
                .iter()
                .zip(other.keys.iter())
                .all(|(a, b)| a.same_representation(b))
    }

    fn deep_clone_unique(&self) -> Self {
        Self {
            keys: self.keys.iter().map(Value::deep_clone_unique).collect(),
            canonical: self.canonical.as_ref().map(|c| Arc::from(c.as_ref())),
            key_hashes: self.key_hashes.clone(),
            repr_tag: self.repr_tag,
            int_range: self.int_range,
            atom_pos: self.atom_pos.clone(),
            sym_flags: self.sym_flags,
        }
    }
}

#[derive(Debug)]
pub(crate) struct MapData {
    pub(crate) domain: Arc<MapDomain>,
    pub(crate) values: Box<[Value]>,
    pub(crate) hash: u64,
    pub(crate) repr_hash: u64,
    pub(crate) sym_flags: u8,
}

impl MapData {
    #[inline]
    pub(crate) fn new(domain: Arc<MapDomain>, values: Box<[Value]>, hash: u64) -> Self {
        let sym_flags = if domain.sym_flags == (SYM_HAS_MODEL | SYM_UNSAFE_SELF_CMP) {
            domain.sym_flags
        } else {
            domain.sym_flags | slice_sym_flags(&values)
        };
        let repr_hash = key::compute_map_repr_hash(&domain, hash);
        Self {
            domain,
            values,
            hash,
            repr_hash,
            sym_flags,
        }
    }

    #[inline]
    pub(crate) fn with_flags(
        domain: Arc<MapDomain>,
        values: Box<[Value]>,
        hash: u64,
        sym_flags: u8,
    ) -> Self {
        let repr_hash = key::compute_map_repr_hash(&domain, hash);
        Self {
            domain,
            values,
            hash,
            repr_hash,
            sym_flags,
        }
    }

    #[inline]
    pub(crate) fn canonical_at(&self, index: usize) -> (&Value, &Value) {
        let raw_idx = self.domain.canonical_idx(index);
        (&self.domain.keys[raw_idx], &self.values[raw_idx])
    }
}

#[derive(Debug)]
pub(crate) struct TextData {
    text: Arc<str>,
    hash: u64,
    prefix64: u64,
    canon_id: u32,
    model_type: ModelType,
}

impl TextData {
    #[inline]
    pub(crate) const fn canon_id(&self) -> u32 {
        self.canon_id
    }

    #[inline]
    pub(crate) fn same_text(&self, other: &Self) -> bool {
        self.canon_id == other.canon_id
            && (self.canon_id != 0 || (self.hash == other.hash && self.text == other.text))
    }

    #[inline]
    pub(crate) fn cmp_lex(&self, other: &Self) -> Ordering {
        if self.same_text(other) {
            return Ordering::Equal;
        }
        match self.prefix64.cmp(&other.prefix64) {
            Ordering::Equal => self.text.cmp(&other.text),
            ord => ord,
        }
    }
}

#[inline]
fn text_prefix64(bytes: &[u8]) -> u64 {
    let mut buf = [0_u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

struct GlobalTextTable {
    strings: RwLock<FastHashMap<Arc<str>, u32>>,
    models: RwLock<FastHashMap<Arc<str>, u32>>,
    next_id: AtomicU32,
}

fn global_text_table() -> &'static GlobalTextTable {
    static TABLE: OnceLock<GlobalTextTable> = OnceLock::new();
    TABLE.get_or_init(|| GlobalTextTable {
        strings: RwLock::new(FastHashMap::default()),
        models: RwLock::new(FastHashMap::default()),
        next_id: AtomicU32::new(1),
    })
}

fn global_text_id(is_model: bool, value: &str) -> u32 {
    let table = global_text_table();
    let lock = if is_model {
        &table.models
    } else {
        &table.strings
    };
    if let Some(&id) = lock
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .get(value)
    {
        return id;
    }
    let mut map = lock.write().unwrap_or_else(PoisonError::into_inner);
    if let Some(&id) = map.get(value) {
        return id;
    }
    let id = table
        .next_id
        .try_update(AtomicOrdering::Relaxed, AtomicOrdering::Relaxed, |cur| {
            cur.checked_add(1)
        })
        .unwrap_or(0);
    if id != 0 {
        map.insert(Arc::from(value), id);
    }
    id
}

#[derive(Debug)]
pub(crate) struct TupleData {
    elements: Box<[Value]>,
    hash: u64,
    sym_flags: u8,
}

impl TupleData {
    #[inline]
    fn new(elements: Box<[Value]>, hash: u64) -> Self {
        let sym_flags = slice_sym_flags(&elements);
        Self {
            elements,
            hash,
            sym_flags,
        }
    }
}

const TEXT_INTERN_LIMIT: usize = 4096;
pub(crate) const MAP_INTERN_MASK: usize = 4095;
const MAP_INTERN_MAX_LEN: usize = 8;
const TUPLE_INTERN_MAX_LEN: usize = 4;

pub(crate) fn intern_tuple_small(
    elements: &mut [Option<Value>; TUPLE_INTERN_MAX_LEN],
    len: usize,
) -> Value {
    let mut sum = 0_u64;
    for (index, slot) in elements.iter().enumerate().take(len) {
        if let Some(v) = slot {
            sum = sum.wrapping_add(key::mix_map_entry(
                key::TUPLE_KEY_HASHES[index],
                fast_hash_value(v),
            ));
        }
    }
    let hash = key::finalize_map_hash(len, sum);
    let slot_idx = intern_slot(hash);
    let (arc, _evicted) = worker_caches::with(|caches| {
        let mut slots = caches.tuple_intern.borrow_mut();
        if let Some(existing) = slots[slot_idx].as_ref()
            && existing.hash == hash
            && existing.elements.len() == len
            && existing
                .elements
                .iter()
                .zip(elements.iter())
                .all(|(a, b)| b.as_ref().is_some_and(|bv| a.same_representation(bv)))
        {
            return (Arc::clone(existing), None);
        }
        let mut owned = Vec::with_capacity(len);
        for slot in elements.iter_mut().take(len) {
            if let Some(v) = slot.take() {
                owned.push(v);
            }
        }
        let arc = Arc::new(TupleData::new(owned.into_boxed_slice(), hash));
        let evicted = slots[slot_idx].replace(Arc::clone(&arc));
        (arc, evicted)
    });
    Value(Repr::Tuple(arc))
}

pub(crate) fn clone_slice_replaced(base: &[Value], pos: usize, replacement: Value) -> Box<[Value]> {
    let mut values = Vec::with_capacity(base.len());
    values.extend_from_slice(&base[..pos]);
    values.push(replacement);
    values.extend_from_slice(&base[pos + 1..]);
    values.into_boxed_slice()
}

pub(crate) fn clone_slice_pair_replaced(
    base: &[Value],
    (pos1, val1): (usize, Value),
    (pos2, val2): (usize, Value),
) -> Box<[Value]> {
    let ((first, first_val), (second, second_val)) = if pos1 < pos2 {
        ((pos1, val1), (pos2, val2))
    } else {
        ((pos2, val2), (pos1, val1))
    };
    let mut values = Vec::with_capacity(base.len());
    values.extend_from_slice(&base[..first]);
    values.push(first_val);
    values.extend_from_slice(&base[first + 1..second]);
    values.push(second_val);
    values.extend_from_slice(&base[second + 1..]);
    values.into_boxed_slice()
}

pub(crate) fn intern_tuple_replaced(
    old_hash: u64,
    base: &[Value],
    pos: usize,
    replacement: Value,
) -> Value {
    let hash = key::hash_tuple_replaced(old_hash, base, pos, &replacement);
    if base.len() <= TUPLE_INTERN_MAX_LEN {
        let slot_idx = intern_slot(hash);
        let (arc, _evicted) = worker_caches::with(|caches| {
            let mut slots = caches.tuple_intern.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && existing.elements.len() == base.len()
                && existing.elements.iter().enumerate().all(|(i, ev)| {
                    ev.same_representation(if i == pos { &replacement } else { &base[i] })
                })
            {
                return (Arc::clone(existing), None);
            }
            let arc = Arc::new(TupleData::new(
                clone_slice_replaced(base, pos, replacement),
                hash,
            ));
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return Value(Repr::Tuple(arc));
    }
    Value(Repr::Tuple(Arc::new(TupleData::new(
        clone_slice_replaced(base, pos, replacement),
        hash,
    ))))
}

pub(crate) fn intern_tuple_pair_replaced(
    old_hash: u64,
    base: &[Value],
    (pos1, val1): (usize, Value),
    (pos2, val2): (usize, Value),
) -> Value {
    let hash = key::hash_tuple_pair_replaced(old_hash, base, (pos1, &val1), (pos2, &val2));
    if base.len() <= TUPLE_INTERN_MAX_LEN {
        let slot_idx = intern_slot(hash);
        let (arc, _evicted) = worker_caches::with(|caches| {
            let mut slots = caches.tuple_intern.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && existing.elements.len() == base.len()
                && existing.elements.iter().enumerate().all(|(i, ev)| {
                    let expected = if i == pos1 {
                        &val1
                    } else if i == pos2 {
                        &val2
                    } else {
                        &base[i]
                    };
                    ev.same_representation(expected)
                })
            {
                return (Arc::clone(existing), None);
            }
            let arc = Arc::new(TupleData::new(
                clone_slice_pair_replaced(base, (pos1, val1), (pos2, val2)),
                hash,
            ));
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return Value(Repr::Tuple(arc));
    }
    Value(Repr::Tuple(Arc::new(TupleData::new(
        clone_slice_pair_replaced(base, (pos1, val1), (pos2, val2)),
        hash,
    ))))
}

#[inline]
fn intern_slot(hash: u64) -> usize {
    let mask_u64 = u64::try_from(MAP_INTERN_MASK).unwrap_or(0);
    usize::try_from(hash & mask_u64).unwrap_or(0)
}

fn same_canonical(left: Option<&Arc<[usize]>>, right: Option<&Arc<[usize]>>) -> bool {
    match (left, right) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
        (None, None) => true,
        _ => false,
    }
}

#[inline]
fn same_domain(left: &Arc<MapDomain>, right: &Arc<MapDomain>) -> bool {
    Arc::ptr_eq(left, right) || left.same_representation(right)
}

#[inline]
const fn wrap_map_repr(is_record: bool, arc: Arc<MapData>) -> Value {
    Value(if is_record {
        Repr::Record(arc)
    } else {
        Repr::Function(arc)
    })
}

pub(crate) fn intern_updated_map(
    is_record: bool,
    entries: &MapData,
    pos: usize,
    replacement: Value,
) -> Value {
    let hash = key::hash_map_replaced(entries, pos, &replacement);
    if entries.values.len() <= MAP_INTERN_MAX_LEN {
        let slot_idx = intern_slot(hash);
        let (arc, _evicted) = worker_caches::with(|caches| {
            let cell = if is_record {
                &caches.record_intern
            } else {
                &caches.function_intern
            };
            let mut slots = cell.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && same_domain(&existing.domain, &entries.domain)
                && existing.values.iter().enumerate().all(|(i, ev)| {
                    let expected_v = if i == pos {
                        &replacement
                    } else {
                        &entries.values[i]
                    };
                    ev.same_representation(expected_v)
                })
            {
                return (Arc::clone(existing), None);
            }
            let sym_flags = entries.sym_flags | replacement.sym_flags();
            let arc = Arc::new(MapData::with_flags(
                Arc::clone(&entries.domain),
                clone_slice_replaced(&entries.values, pos, replacement),
                hash,
                sym_flags,
            ));
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return wrap_map_repr(is_record, arc);
    }
    let sym_flags = entries.sym_flags | replacement.sym_flags();
    let arc = Arc::new(MapData::with_flags(
        Arc::clone(&entries.domain),
        clone_slice_replaced(&entries.values, pos, replacement),
        hash,
        sym_flags,
    ));
    wrap_map_repr(is_record, arc)
}

pub(crate) fn intern_updated_pair_map(
    is_record: bool,
    entries: &MapData,
    (pos1, val1): (usize, Value),
    (pos2, val2): (usize, Value),
) -> Value {
    let hash = key::hash_map_pair_replaced(entries, (pos1, &val1), (pos2, &val2));
    if entries.values.len() <= MAP_INTERN_MAX_LEN {
        let slot_idx = intern_slot(hash);
        let (arc, _evicted) = worker_caches::with(|caches| {
            let cell = if is_record {
                &caches.record_intern
            } else {
                &caches.function_intern
            };
            let mut slots = cell.borrow_mut();
            if let Some(existing) = slots[slot_idx].as_ref()
                && existing.hash == hash
                && same_domain(&existing.domain, &entries.domain)
                && existing.values.iter().enumerate().all(|(i, ev)| {
                    let expected_v = if i == pos1 {
                        &val1
                    } else if i == pos2 {
                        &val2
                    } else {
                        &entries.values[i]
                    };
                    ev.same_representation(expected_v)
                })
            {
                return (Arc::clone(existing), None);
            }
            let sym_flags = entries.sym_flags | val1.sym_flags() | val2.sym_flags();
            let arc = Arc::new(MapData::with_flags(
                Arc::clone(&entries.domain),
                clone_slice_pair_replaced(&entries.values, (pos1, val1), (pos2, val2)),
                hash,
                sym_flags,
            ));
            let evicted = slots[slot_idx].replace(Arc::clone(&arc));
            (arc, evicted)
        });
        return wrap_map_repr(is_record, arc);
    }
    let sym_flags = entries.sym_flags | val1.sym_flags() | val2.sym_flags();
    let arc = Arc::new(MapData::with_flags(
        Arc::clone(&entries.domain),
        clone_slice_pair_replaced(&entries.values, (pos1, val1), (pos2, val2)),
        hash,
        sym_flags,
    ));
    wrap_map_repr(is_record, arc)
}

fn intern_text(is_model: bool, value: &str) -> Arc<TextData> {
    worker_caches::with(|caches| {
        let cell = if is_model {
            &caches.model_intern
        } else {
            &caches.string_intern
        };
        let mut map = cell.borrow_mut();
        if let Some(existing) = map.get(value) {
            return Arc::clone(existing);
        }
        let tag = if is_model { 3_u8 } else { 2_u8 };
        let canon_id = global_text_id(is_model, value);
        let text: Arc<str> = Arc::from(value);
        let data = Arc::new(TextData {
            text: Arc::clone(&text),
            hash: key::hash_text(tag, value),
            prefix64: text_prefix64(value.as_bytes()),
            canon_id,
            model_type: if is_model {
                model_type(value)
            } else {
                ModelType::Untyped
            },
        });
        if map.len() < TEXT_INTERN_LIMIT {
            map.insert(text, Arc::clone(&data));
        }
        data
    })
}

#[derive(Debug)]
struct IntervalFunction {
    domain: IntRange,
    values: Box<[Value]>,
    hash: u64,
}

#[derive(Debug)]
pub(crate) struct SetData {
    pub(crate) elements: Indexed<Value>,
    // An explicit function's DOMAIN is already normalized in TLC order.
    pub(crate) normalized: bool,
    pub(crate) sym_flags: u8,
    pub(crate) key_range: Option<IntRange>,
    pub(crate) hash: u64,
}

impl SetData {
    const fn with_flags(
        elements: Indexed<Value>,
        normalized: bool,
        sym_flags: u8,
        key_range: Option<IntRange>,
        hash: u64,
    ) -> Self {
        Self {
            elements,
            normalized,
            sym_flags,
            key_range,
            hash,
        }
    }

    fn new(
        elements: Indexed<Value>,
        normalized: bool,
        key_range: Option<IntRange>,
        hash: u64,
    ) -> Self {
        let sym_flags = set_sym_flags(&elements.raw);
        Self::with_flags(elements, normalized, sym_flags, key_range, hash)
    }

    #[inline]
    pub(crate) const fn has_model_atom(&self) -> bool {
        (self.sym_flags & SYM_HAS_MODEL) != 0
    }
}

#[derive(Clone, Debug)]
pub(crate) enum CanonicalState {
    Identity,
    Sorted(Arc<[usize]>),
    LazyUnique,
}

/// The input values plus a canonical permutation (eager or deferred for
/// known-unique sets) for exact key operations.
#[derive(Clone, Debug)]
pub(crate) struct Indexed<T> {
    pub(crate) raw: Box<[T]>,
    unique_len: usize,
    canonical: CanonicalState,
}

/// Pre-validated, pre-sorted record field layout for fast repeated construction.
#[derive(Clone, Debug)]
pub struct RecordLayout {
    pub(crate) domain: Arc<MapDomain>,
}

impl RecordLayout {
    /// Build a reusable record layout from field names in source order.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::DuplicateDomainKey`] or [`ValueError::SizeOverflow`].
    pub fn new<S: AsRef<str>>(names: impl IntoIterator<Item = S>) -> Result<Self, ValueError> {
        let keys: Vec<Value> = names.into_iter().map(Value::string).collect();
        let domain = MapDomain::from_keys(keys, Kind::Record)?;
        Ok(Self {
            domain: Arc::new(domain),
        })
    }

    /// Whether this layout has the exact same field names in the same order.
    #[must_use]
    pub fn matches<'a>(&self, mut names: impl ExactSizeIterator<Item = &'a str>) -> bool {
        self.domain.keys.len() == names.len()
            && self
                .domain
                .keys
                .iter()
                .all(|key| names.next().is_some_and(|name| key.as_str() == Some(name)))
    }
}

/// Pre-validated, pre-sorted explicit function domain layout for fast repeated construction.
#[derive(Clone, Debug)]
pub struct FunctionLayout {
    domain: Arc<MapDomain>,
}

impl FunctionLayout {
    /// Build a reusable function layout from unique domain keys in binding order.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::DuplicateDomainKey`] or [`ValueError::SizeOverflow`].
    pub fn new(keys: Vec<Value>) -> Result<Self, ValueError> {
        let domain = MapDomain::from_keys(keys, Kind::Function)?;
        Ok(Self {
            domain: Arc::new(domain),
        })
    }

    /// Number of domain keys in this layout.
    #[must_use]
    pub fn len(&self) -> usize {
        self.domain.len()
    }

    /// Whether this layout has no domain keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.domain.keys.is_empty()
    }
}

fn compute_canonical_indices<T>(
    raw: &[T],
    compare: impl Fn(&T, &T) -> Ordering,
    dedup: bool,
) -> Option<Arc<[usize]>> {
    let len = raw.len();
    if len <= 1 {
        None
    } else if len == 2 {
        match compare(&raw[0], &raw[1]) {
            Ordering::Less => None,
            Ordering::Equal if dedup => Some(Arc::from([0_usize])),
            Ordering::Equal => Some(Arc::from([0_usize, 1])),
            Ordering::Greater => Some(Arc::from([1_usize, 0])),
        }
    } else {
        let split = sorted_prefix_len(raw, &compare);
        if split == len {
            None
        } else if len <= 16 {
            Some(insertion_sort_indices(raw, &compare, dedup, split))
        } else if len - split <= 16 || split * 2 >= len {
            Some(merge_sorted_prefix_with_tail(raw, &compare, dedup, split))
        } else {
            let mut indices: Vec<_> = (0..len).collect();
            indices.sort_unstable_by(|&a, &b| compare(&raw[a], &raw[b]).then(a.cmp(&b)));
            if dedup {
                indices.dedup_by(|a, b| compare(&raw[*a], &raw[*b]).is_eq());
            }
            Some(Arc::from(indices))
        }
    }
}

impl<T> Indexed<T> {
    pub(crate) fn eager(raw: Box<[T]>, canonical: Option<Arc<[usize]>>) -> Self {
        let (unique_len, state) = match canonical {
            None => (raw.len(), CanonicalState::Identity),
            Some(arc) => (arc.len(), CanonicalState::Sorted(arc)),
        };
        Self {
            raw,
            unique_len,
            canonical: state,
        }
    }

    pub(crate) const fn lazy_unique(raw: Box<[T]>) -> Self {
        let unique_len = raw.len();
        let state = if unique_len <= 1 {
            CanonicalState::Identity
        } else {
            CanonicalState::LazyUnique
        };
        Self {
            raw,
            unique_len,
            canonical: state,
        }
    }

    fn new(raw: Vec<T>, compare: impl Fn(&T, &T) -> Ordering, dedup: bool) -> Self {
        let canonical = compute_canonical_indices(&raw, compare, dedup);
        Self::eager(raw.into_boxed_slice(), canonical)
    }

    #[inline]
    pub(crate) const fn canonical_len(&self) -> usize {
        self.unique_len
    }

    #[inline]
    pub(crate) const fn has_no_dups(&self) -> bool {
        self.unique_len == self.raw.len()
    }

    #[inline]
    pub(crate) const fn is_canonical_ready(&self) -> bool {
        !matches!(self.canonical, CanonicalState::LazyUnique)
    }
}

impl Indexed<Value> {
    #[inline]
    pub(crate) fn canonical_order_cow(&self) -> Option<Cow<'_, [usize]>> {
        match &self.canonical {
            CanonicalState::Identity => None,
            CanonicalState::Sorted(arc) => Some(Cow::Borrowed(arc.as_ref())),
            CanonicalState::LazyUnique => compute_canonical_indices(&self.raw, key::compare, true)
                .map(|arc| Cow::Owned(arc.to_vec())),
        }
    }

    #[inline]
    pub(crate) fn canonical_arc_owned(&self) -> Option<Arc<[usize]>> {
        match &self.canonical {
            CanonicalState::Identity => None,
            CanonicalState::Sorted(arc) => Some(Arc::clone(arc)),
            CanonicalState::LazyUnique => compute_canonical_indices(&self.raw, key::compare, true),
        }
    }
}

#[inline]
fn set_canon_slot(data: &Arc<SetData>) -> usize {
    let addr = Arc::as_ptr(data).addr();
    let h = addr.wrapping_mul(0x9e37_79b9);
    (h ^ (h >> 16)) & worker_caches::SET_CANON_CACHE_MASK
}

/// Borrowed or worker-cached canonical index slice (zero `Arc` atomics on eager sets).
pub(crate) enum CanonSlice<'a> {
    Identity,
    Borrowed(&'a [usize]),
    Shared(Arc<[usize]>),
}

impl CanonSlice<'_> {
    #[inline]
    pub(crate) fn as_deref(&self) -> Option<&[usize]> {
        match self {
            Self::Identity => None,
            Self::Borrowed(s) => Some(s),
            Self::Shared(arc) => Some(arc.as_ref()),
        }
    }
}

/// Return the canonical index permutation for `data` without atomic refcount
/// traffic on eager sets, caching lazy sorts per worker thread.
#[inline]
pub(crate) fn canonical_slice_for(data: &Arc<SetData>) -> CanonSlice<'_> {
    match &data.elements.canonical {
        CanonicalState::Identity => CanonSlice::Identity,
        CanonicalState::Sorted(arc) => CanonSlice::Borrowed(arc.as_ref()),
        CanonicalState::LazyUnique => match canonical_arc_for(data) {
            None => CanonSlice::Identity,
            Some(arc) => CanonSlice::Shared(arc),
        },
    }
}

/// Return the canonical index permutation for `data`, caching lazy sorts per worker.
#[inline]
pub(crate) fn canonical_arc_for(data: &Arc<SetData>) -> Option<Arc<[usize]>> {
    match &data.elements.canonical {
        CanonicalState::Identity => None,
        CanonicalState::Sorted(arc) => Some(Arc::clone(arc)),
        CanonicalState::LazyUnique => {
            let slot_idx = set_canon_slot(data);
            worker_caches::with(|caches| {
                if let Some(hit) = caches.set_canon_cache.borrow()[slot_idx].as_ref()
                    && Arc::ptr_eq(&hit.set, data)
                {
                    return hit.order.clone();
                }
                // Sorting can compare nested sets, which use this cache too.
                let order = compute_canonical_indices(&data.elements.raw, key::compare, true);
                caches.set_canon_cache.borrow_mut()[slot_idx] =
                    Some(worker_caches::SetCanonCacheSlot {
                        set: Arc::clone(data),
                        order: order.clone(),
                    });
                order
            })
        }
    }
}

fn sorted_prefix_len<T>(raw: &[T], compare: &impl Fn(&T, &T) -> Ordering) -> usize {
    let mut i = 1;
    while i < raw.len() && compare(&raw[i - 1], &raw[i]).is_lt() {
        i += 1;
    }
    i
}

fn insertion_sort_indices<T>(
    raw: &[T],
    compare: &impl Fn(&T, &T) -> Ordering,
    dedup: bool,
    sorted_prefix: usize,
) -> Arc<[usize]> {
    let len = raw.len();
    let mut indices = [0_usize; 16];
    for (i, slot) in indices.iter_mut().enumerate().take(len) {
        *slot = i;
    }
    for i in sorted_prefix..len {
        let mut j = i;
        while j > 0 && compare(&raw[indices[j]], &raw[indices[j - 1]]).is_lt() {
            indices.swap(j, j - 1);
            j -= 1;
        }
    }
    let out_len = if dedup {
        let mut write = 1;
        for read in 1..len {
            if !compare(&raw[indices[write - 1]], &raw[indices[read]]).is_eq() {
                indices[write] = indices[read];
                write += 1;
            }
        }
        write
    } else {
        len
    };
    Arc::from(&indices[..out_len])
}

fn sort_tail_indices<T>(
    raw: &[T],
    compare: &impl Fn(&T, &T) -> Ordering,
    dedup: bool,
    split: usize,
) -> Vec<usize> {
    let tail_len = raw.len() - split;
    let mut tail: Vec<usize> = (split..raw.len()).collect();
    if sorted_prefix_len(&raw[split..], compare) == tail_len {
        return tail;
    }
    if tail_len <= 16 {
        for i in 1..tail_len {
            let mut j = i;
            while j > 0 && compare(&raw[tail[j]], &raw[tail[j - 1]]).is_lt() {
                tail.swap(j, j - 1);
                j -= 1;
            }
        }
    } else {
        tail.sort_unstable_by(|&a, &b| compare(&raw[a], &raw[b]).then(a.cmp(&b)));
    }
    if dedup {
        tail.dedup_by(|a, b| compare(&raw[*a], &raw[*b]).is_eq());
    }
    tail
}

fn merge_sorted_prefix_with_tail<T>(
    raw: &[T],
    compare: &impl Fn(&T, &T) -> Ordering,
    dedup: bool,
    split: usize,
) -> Arc<[usize]> {
    let tail = sort_tail_indices(raw, compare, dedup, split);
    let mut merged = Vec::with_capacity(split + tail.len());
    if tail.len() * 4 < split {
        let mut left = 0;
        for &r in &tail {
            match raw[left..split].binary_search_by(|item| compare(item, &raw[r])) {
                Ok(rel) => {
                    let hit = left + rel;
                    merged.extend(left..=hit);
                    if !dedup {
                        merged.push(r);
                    }
                    left = hit + 1;
                }
                Err(rel) => {
                    let ins = left + rel;
                    merged.extend(left..ins);
                    merged.push(r);
                    left = ins;
                }
            }
        }
        merged.extend(left..split);
    } else {
        let (mut l, mut ri) = (0, 0);
        while l < split && ri < tail.len() {
            let r = tail[ri];
            match compare(&raw[l], &raw[r]) {
                Ordering::Less => {
                    merged.push(l);
                    l += 1;
                }
                Ordering::Greater => {
                    merged.push(r);
                    ri += 1;
                }
                Ordering::Equal => {
                    merged.push(l);
                    l += 1;
                    if dedup {
                        ri += 1;
                    }
                }
            }
        }
        merged.extend(l..split);
        merged.extend_from_slice(&tail[ri..]);
    }
    Arc::from(merged)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct IntRange {
    low: i32,
    high: i32,
}

impl IntRange {
    const EMPTY: Self = Self { low: 1, high: 0 };

    const fn is_empty(self) -> bool {
        self.high < self.low
    }

    fn len(self) -> u64 {
        if self.is_empty() {
            0
        } else {
            u64::from(self.high.abs_diff(self.low)) + 1
        }
    }

    fn native_len(self) -> Result<usize, ValueError> {
        check_size(self.len())
    }

    fn at(self, index: usize) -> Value {
        let offset = u32::try_from(index).expect("index in a signed 32-bit interval");
        Value::int(self.low.wrapping_add_unsigned(offset))
    }

    fn index_of(self, value: i32) -> Option<usize> {
        if !(self.low..=self.high).contains(&value) {
            return None;
        }
        usize::try_from(value.abs_diff(self.low)).ok()
    }
}

fn check_size(len: u64) -> Result<usize, ValueError> {
    i32::try_from(len)
        .ok()
        .and_then(|size| usize::try_from(size).ok())
        .ok_or(ValueError::SizeOverflow { len })
}

const LAZY_CANON_MAX_LEN: usize = 64;

impl Value {
    /// Constructs a Boolean value.
    #[must_use]
    pub const fn bool(value: bool) -> Self {
        Self(Repr::Bool(value))
    }

    /// Constructs a signed 32-bit integer value.
    #[must_use]
    pub const fn int(value: i32) -> Self {
        Self(Repr::Int(value))
    }

    /// Constructs a string value.
    pub fn string(value: impl AsRef<str>) -> Self {
        Self(Repr::String(intern_text(false, value.as_ref())))
    }

    /// Constructs a TLC model value using its configuration name, including
    /// the type prefix when present.
    pub fn model(name: impl AsRef<str>) -> Self {
        Self(Repr::Model(intern_text(true, name.as_ref())))
    }

    /// Returns the shared empty explicit set without allocating.
    #[must_use]
    pub fn empty_set() -> Self {
        static EMPTY: OnceLock<Arc<SetData>> = OnceLock::new();
        let data = EMPTY.get_or_init(|| {
            let elements = Indexed::eager(Box::default(), None);
            let key_range = Some(IntRange::EMPTY);
            let hash = key::hash_set_data(&elements, key_range);
            Arc::new(SetData::with_flags(elements, false, 0, key_range, hash))
        });
        Self(Repr::Set(Arc::clone(data)))
    }

    /// Returns the shared empty tuple without allocating.
    #[must_use]
    pub fn empty_tuple() -> Self {
        static EMPTY: OnceLock<Arc<TupleData>> = OnceLock::new();
        let data = EMPTY.get_or_init(|| {
            let elements: Box<[Self]> = Box::default();
            let hash = key::hash_tuple(&elements);
            Arc::new(TupleData {
                elements,
                hash,
                sym_flags: 0,
            })
        });
        Self(Repr::Tuple(Arc::clone(data)))
    }

    /// Retains the supplied order and repetitions for native stored traversal.
    /// The extensional key ignores both.
    pub fn set(elements: impl IntoIterator<Item = Self>) -> Self {
        Self::set_with_order(elements.into_iter().collect(), false)
    }

    /// Fast O(1)-hash, lazy-canonical insertion of an element already verified
    /// by the caller to be extensionally absent from `self`.
    /// Returns `None` if `self` is not an explicit set.
    #[must_use]
    pub fn set_insert_unique(&self, item: Self) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        let raw = &data.elements.raw;
        if raw.is_empty() {
            return Some(Self::set([item]));
        }
        let bail_sym = ((data.sym_flags | item.sym_flags()) & SYM_HAS_MODEL) != 0
            && !matches!(raw[0].0, Repr::Record(_));
        if raw.len() >= LAZY_CANON_MAX_LEN || !data.elements.has_no_dups() || bail_sym {
            return self.set_insert(item);
        }
        let key_range = key::inserted_key_range(data.key_range, raw, &item);
        let hash = match (data.key_range, key_range) {
            (None, None) => key::hash_set_inserted(data.hash, raw.len(), &item),
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => {
                let mut sum = key::mix_set_elem(fast_hash_value(&item));
                for e in raw {
                    sum = sum.wrapping_add(key::mix_set_elem(fast_hash_value(e)));
                }
                key::finalize_set_hash(raw.len() + 1, sum)
            }
        };
        let sym_flags = data.sym_flags | item.sym_flags() | SYM_UNSAFE_SELF_CMP;
        let record_prov = raw.len() >= native::set_index::SET_APPEND_PROV_MIN_LEN
            && matches!(item.0, Repr::Record(_))
            && matches!(raw[0].0, Repr::Record(_));
        let mut new_raw = Vec::with_capacity(raw.len() + 1);
        new_raw.extend_from_slice(raw);
        new_raw.push(item);
        let elements = Indexed::lazy_unique(new_raw.into_boxed_slice());
        let child = Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        ));
        if record_prov {
            native::set_index::record_set_append_prov(&child, data, raw.len(), &[raw.len()]);
        }
        Some(Self(Repr::Set(child)))
    }

    /// Fast O(|added|)-hash, lazy-canonical union of an explicit set with a
    /// slice of elements already verified by the caller to be mutually unique
    /// and extensionally absent from `self`.
    /// Returns `None` if `self` is not an explicit set.
    #[must_use]
    pub fn set_union_slice_unique(&self, added: &[Self]) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        if added.is_empty() {
            return Some(self.clone());
        }
        if added.len() == 1 {
            return self.set_insert_unique(added[0].clone());
        }
        let base_raw = &data.elements.raw;
        if base_raw.is_empty() {
            let elements = Indexed::lazy_unique(added.to_vec().into_boxed_slice());
            let key_range = key::contiguous_range_unique_raw(&elements.raw);
            let hash = key::hash_set_data(&elements, key_range);
            return Some(Self(Repr::Set(Arc::new(SetData::new(
                elements, false, key_range, hash,
            )))));
        }
        if !data.elements.has_no_dups() {
            return self.set_union_slice(added);
        }
        if base_raw.len() + added.len() > LAZY_CANON_MAX_LEN {
            return Some(Self::set_union_slice_eager_unique(data, added));
        }
        let base_len = base_raw.len();
        let mut new_raw = Vec::with_capacity(base_len + added.len());
        new_raw.extend_from_slice(base_raw);
        new_raw.extend_from_slice(added);
        let key_range = key::contiguous_range_unique_raw(&new_raw);
        let hash = match (data.key_range, key_range) {
            (None, None) => key::hash_set_inserted_slice(data.hash, base_len, added),
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => {
                let mut sum = 0_u64;
                for e in &new_raw {
                    sum = sum.wrapping_add(key::mix_set_elem(fast_hash_value(e)));
                }
                key::finalize_set_hash(new_raw.len(), sum)
            }
        };
        let record_prov = base_len >= native::set_index::SET_APPEND_PROV_MIN_LEN
            && added.len() <= native::set_index::MAX_APPEND_PROV_ADDED
            && matches!(base_raw[0].0, Repr::Record(_))
            && matches!(added[0].0, Repr::Record(_));
        let sym_flags = data.sym_flags | slice_sym_flags(added) | SYM_UNSAFE_SELF_CMP;
        let elements = Indexed::lazy_unique(new_raw.into_boxed_slice());
        let child = Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        ));
        if record_prov {
            let mut added_raw = [0_usize; native::set_index::MAX_APPEND_PROV_ADDED];
            for (i, slot) in added_raw.iter_mut().enumerate().take(added.len()) {
                *slot = base_len + i;
            }
            native::set_index::record_set_append_prov(
                &child,
                data,
                base_len,
                &added_raw[..added.len()],
            );
        }
        Some(Self(Repr::Set(child)))
    }

    fn set_union_slice_eager_unique(data: &Arc<SetData>, added: &[Self]) -> Self {
        let base_raw = &data.elements.raw;
        let base_len = base_raw.len();
        let mut new_raw = Vec::with_capacity(base_len + added.len());
        new_raw.extend_from_slice(base_raw);
        new_raw.extend_from_slice(added);
        let tail = sort_tail_indices(&new_raw, &key::compare, false, base_len);
        let base_canon = canonical_slice_for(data);
        let merged =
            merge_canonical_with_sorted_tail(&new_raw, base_len, base_canon.as_deref(), &tail);
        let mut added_raw = [0_usize; native::set_index::MAX_APPEND_PROV_ADDED];
        let record_prov = base_len >= native::set_index::SET_APPEND_PROV_MIN_LEN
            && added.len() <= native::set_index::MAX_APPEND_PROV_ADDED
            && matches!(base_raw[0].0, Repr::Record(_))
            && matches!(added[0].0, Repr::Record(_));
        if record_prov {
            for (i, slot) in added_raw.iter_mut().enumerate().take(added.len()) {
                *slot = base_len + i;
            }
        }
        let canonical = (!is_identity_order(&merged, new_raw.len())).then(|| Arc::from(merged));
        let sym_flags = data.sym_flags | slice_sym_flags(added) | SYM_UNSAFE_SELF_CMP;
        let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
        let key_range = if data.key_range.is_some() || base_raw[0].as_int().is_some() {
            key::contiguous_range(&elements)
        } else {
            None
        };
        let hash = match (data.key_range, key_range) {
            (None, None) => key::hash_set_inserted_slice(data.hash, base_len, added),
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => key::hash_set_data(&elements, None),
        };
        let child = Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        ));
        if record_prov {
            native::set_index::record_set_append_prov(
                &child,
                data,
                base_len,
                &added_raw[..added.len()],
            );
        }
        Self(Repr::Set(child))
    }

    /// Fast O(1)-hash, lazy-canonical replacement of the unique element at
    /// `remove_idx` with an element already verified extensionally absent from
    /// `self`. Returns `None` if `self` is not a duplicate-free explicit set or
    /// `remove_idx` is out of bounds.
    #[must_use]
    pub fn set_replace_raw_unique(&self, remove_idx: usize, add: Self) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        let raw = &data.elements.raw;
        if remove_idx >= raw.len() || !data.elements.has_no_dups() {
            return None;
        }
        let mut new_raw = Vec::with_capacity(raw.len());
        new_raw.extend_from_slice(&raw[..remove_idx]);
        let removed = &raw[remove_idx];
        let new_item_sym = add.sym_flags();
        new_raw.push(add);
        new_raw.extend_from_slice(&raw[remove_idx + 1..]);
        let key_range = key::contiguous_range_unique_raw(&new_raw);
        let hash = match (data.key_range, key_range) {
            (None, None) => {
                key::hash_set_replaced(data.hash, raw.len(), removed, &new_raw[remove_idx])
            }
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => {
                let mut sum = 0_u64;
                for e in &new_raw {
                    sum = sum.wrapping_add(key::mix_set_elem(fast_hash_value(e)));
                }
                key::finalize_set_hash(new_raw.len(), sum)
            }
        };
        let sym_flags =
            if (data.sym_flags & SYM_HAS_MODEL) == 0 && (new_item_sym & SYM_HAS_MODEL) == 0 {
                data.sym_flags
            } else {
                set_sym_flags(&new_raw)
            };
        let elements = if new_raw.len() <= LAZY_CANON_MAX_LEN && (sym_flags & SYM_HAS_MODEL) == 0 {
            Indexed::lazy_unique(new_raw.into_boxed_slice())
        } else {
            Indexed::new(new_raw, key::compare, true)
        };
        Some(Self(Repr::Set(Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        )))))
    }

    /// Fast O(n) insertion of a known-absent element into an explicit set,
    /// preserving stored order and canonical indexing without re-sorting.
    /// Returns `None` if `self` is not an explicit set or `item` is already
    /// extensionally present.
    #[must_use]
    pub fn set_insert(&self, item: Self) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        let raw = &data.elements.raw;
        if raw.is_empty() {
            return Some(Self::set([item]));
        }
        let base_canon = canonical_slice_for(data);
        let pos = match base_canon.as_deref() {
            None => raw.binary_search_by(|e| key::compare(e, &item)).err()?,
            Some(canon) => canon
                .binary_search_by(|&idx| key::compare(&raw[idx], &item))
                .err()?,
        };
        let old_card = data.elements.canonical_len();
        let canonical = build_inserted_canonical(raw.len(), base_canon.as_deref(), pos);
        let sym_flags = data.sym_flags | item.sym_flags() | SYM_UNSAFE_SELF_CMP;
        let record_prov = raw.len() >= native::set_index::SET_APPEND_PROV_MIN_LEN
            && matches!(item.0, Repr::Record(_))
            && matches!(raw[0].0, Repr::Record(_));
        let mut new_raw = Vec::with_capacity(raw.len() + 1);
        new_raw.extend_from_slice(raw);
        new_raw.push(item);
        let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
        let key_range = key::contiguous_range(&elements);
        let hash = match (data.key_range, key_range) {
            (None, None) => key::hash_set_inserted(data.hash, old_card, &elements.raw[raw.len()]),
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => key::hash_set_data(&elements, None),
        };
        let child = Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        ));
        if record_prov {
            native::set_index::record_set_append_prov(&child, data, raw.len(), &[raw.len()]);
        }
        Some(Self(Repr::Set(child)))
    }

    fn set_union_one(data: &Arc<SetData>, item: &Self) -> Self {
        let raw = &data.elements.raw;
        let base_canon = canonical_slice_for(data);
        let search = match base_canon.as_deref() {
            None => raw.binary_search_by(|e| key::compare(e, item)),
            Some(canon) => canon.binary_search_by(|&idx| key::compare(&raw[idx], item)),
        };
        if let Err(pos) = search {
            let old_card = data.elements.canonical_len();
            let canonical = build_inserted_canonical(raw.len(), base_canon.as_deref(), pos);
            let sym_flags = data.sym_flags | item.sym_flags() | SYM_UNSAFE_SELF_CMP;
            let record_prov = raw.len() >= native::set_index::SET_APPEND_PROV_MIN_LEN
                && matches!(item.0, Repr::Record(_))
                && matches!(raw[0].0, Repr::Record(_));
            let mut new_raw = Vec::with_capacity(raw.len() + 1);
            new_raw.extend_from_slice(raw);
            new_raw.push(item.clone());
            let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
            let key_range = key::contiguous_range(&elements);
            let hash = match (data.key_range, key_range) {
                (None, None) => key::hash_set_inserted(data.hash, old_card, item),
                (_, Some(range)) => key::hash_int_range(range),
                (Some(_), None) => key::hash_set_data(&elements, None),
            };
            let child = Arc::new(SetData::with_flags(
                elements, false, sym_flags, key_range, hash,
            ));
            if record_prov {
                native::set_index::record_set_append_prov(&child, data, raw.len(), &[raw.len()]);
            }
            Self(Repr::Set(child))
        } else {
            let mut new_raw = Vec::with_capacity(raw.len() + 1);
            new_raw.extend_from_slice(raw);
            new_raw.push(item.clone());
            let canonical = match data.elements.canonical_arc_owned() {
                Some(canon) => Some(canon),
                None => Some(Arc::from((0..raw.len()).collect::<Vec<_>>())),
            };
            let sym_flags = data.sym_flags | item.sym_flags() | SYM_UNSAFE_SELF_CMP;
            let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
            Self(Repr::Set(Arc::new(SetData::with_flags(
                elements,
                false,
                sym_flags,
                data.key_range,
                data.hash,
            ))))
        }
    }

    /// Merge-based union of an explicit set with a slice of additional elements,
    /// sorting/deduplicating only `added` and merging against `self`'s existing
    /// canonical order instead of re-sorting `|self| + |added|` elements.
    /// Returns `None` if `self` is not an explicit set.
    #[must_use]
    pub fn set_union_slice(&self, added: &[Self]) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        if added.is_empty() {
            return Some(self.clone());
        }
        let base_raw = &data.elements.raw;
        if base_raw.is_empty() {
            return Some(Self::set(added.iter().cloned()));
        }
        if added.len() == 1 {
            return Some(Self::set_union_one(data, &added[0]));
        }
        let base_len = base_raw.len();
        let mut new_raw = Vec::with_capacity(base_len + added.len());
        new_raw.extend_from_slice(base_raw);
        new_raw.extend_from_slice(added);
        let tail = sort_tail_indices(&new_raw, &key::compare, true, base_len);
        let base_canon = canonical_slice_for(data);
        let merged =
            merge_canonical_with_sorted_tail(&new_raw, base_len, base_canon.as_deref(), &tail);
        let mut added_raw = [0_usize; native::set_index::MAX_APPEND_PROV_ADDED];
        let mut added_len = 0_usize;
        let record_prov = base_len >= native::set_index::SET_APPEND_PROV_MIN_LEN
            && added.len() <= native::set_index::MAX_APPEND_PROV_ADDED
            && matches!(base_raw[0].0, Repr::Record(_))
            && matches!(added[0].0, Repr::Record(_));
        if record_prov {
            for &idx in &merged {
                if idx >= base_len && added_len < added_raw.len() {
                    added_raw[added_len] = idx;
                    added_len += 1;
                }
            }
        }
        let canonical = (!is_identity_order(&merged, new_raw.len())).then(|| Arc::from(merged));
        let sym_flags = data.sym_flags | slice_sym_flags(added) | SYM_UNSAFE_SELF_CMP;
        let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
        let key_range = key::contiguous_range(&elements);
        let hash = key::hash_set_data(&elements, key_range);
        let child = Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        ));
        if record_prov {
            native::set_index::record_set_append_prov(
                &child,
                data,
                base_len,
                &added_raw[..added_len],
            );
        }
        Some(Self(Repr::Set(child)))
    }

    /// Merge-based union of two explicit sets in `O(|self| + |other|)` time,
    /// reusing both sets' pre-sorted canonical orders with zero re-sorting.
    /// Returns `None` if either operand is not an explicit set.
    #[must_use]
    pub fn set_union(&self, other: &Self) -> Option<Self> {
        let (Repr::Set(left), Repr::Set(right)) = (&self.0, &other.0) else {
            return None;
        };
        if left.elements.raw.is_empty() {
            return Some(other.clone());
        }
        if right.elements.raw.is_empty() || Arc::ptr_eq(left, right) {
            return Some(self.clone());
        }
        let base_len = left.elements.raw.len();
        let mut new_raw = Vec::with_capacity(base_len + right.elements.raw.len());
        new_raw.extend_from_slice(&left.elements.raw);
        new_raw.extend_from_slice(&right.elements.raw);
        let right_len = right.elements.canonical_len();
        let mut right_shifted = Vec::with_capacity(right_len);
        let right_canon = canonical_slice_for(right);
        match right_canon.as_deref() {
            None => right_shifted.extend(base_len..new_raw.len()),
            Some(canon) => right_shifted.extend(canon.iter().map(|&i| base_len + i)),
        }
        let left_canon = canonical_slice_for(left);
        let merged = merge_canonical_with_sorted_tail(
            &new_raw,
            base_len,
            left_canon.as_deref(),
            &right_shifted,
        );
        let canonical = (!is_identity_order(&merged, new_raw.len())).then(|| Arc::from(merged));
        let sym_flags = left.sym_flags | right.sym_flags | SYM_UNSAFE_SELF_CMP;
        let elements = Indexed::eager(new_raw.into_boxed_slice(), canonical);
        let key_range = key::contiguous_range(&elements);
        let hash = key::hash_set_data(&elements, key_range);
        Some(Self(Repr::Set(Arc::new(SetData::with_flags(
            elements, false, sym_flags, key_range, hash,
        )))))
    }

    /// Fast O(1)-hash, lazy-canonical removal of a single unique element at
    /// `remove_idx` from an explicit set, preserving stored order without
    /// re-sorting. Returns `None` if `self` is not a duplicate-free explicit
    /// set or `remove_idx` is out of bounds.
    #[must_use]
    pub fn set_remove_raw(&self, remove_idx: usize) -> Option<Self> {
        let Repr::Set(data) = &self.0 else {
            return None;
        };
        let raw = &data.elements.raw;
        if remove_idx >= raw.len() || !data.elements.has_no_dups() {
            return None;
        }
        if raw.len() == 1 {
            return Some(Self::empty_set());
        }
        let mut new_raw = Vec::with_capacity(raw.len() - 1);
        new_raw.extend_from_slice(&raw[..remove_idx]);
        new_raw.extend_from_slice(&raw[remove_idx + 1..]);
        let key_range = key::removed_key_range(data.key_range, &new_raw, &raw[remove_idx]);
        let hash = match (data.key_range, key_range) {
            (None, None) => key::hash_set_removed(data.hash, raw.len(), &raw[remove_idx]),
            (_, Some(range)) => key::hash_int_range(range),
            (Some(_), None) => {
                let mut sum = 0_u64;
                for e in &new_raw {
                    sum = sum.wrapping_add(key::mix_set_elem(fast_hash_value(e)));
                }
                key::finalize_set_hash(new_raw.len(), sum)
            }
        };
        let elements =
            if new_raw.len() <= LAZY_CANON_MAX_LEN && (data.sym_flags & SYM_HAS_MODEL) == 0 {
                Indexed::lazy_unique(new_raw.into_boxed_slice())
            } else {
                let base_canon = canonical_slice_for(data);
                let canonical = base_canon.as_deref().and_then(|canon| {
                    let mut next = Vec::with_capacity(canon.len() - 1);
                    let mut is_identity = true;
                    for &idx in canon {
                        if idx == remove_idx {
                            continue;
                        }
                        let mapped = if idx > remove_idx { idx - 1 } else { idx };
                        if mapped != next.len() {
                            is_identity = false;
                        }
                        next.push(mapped);
                    }
                    (!is_identity).then(|| Arc::from(next))
                });
                Indexed::eager(new_raw.into_boxed_slice(), canonical)
            };
        Some(Self(Repr::Set(Arc::new(SetData::new(
            elements, false, key_range, hash,
        )))))
    }

    fn set_with_order(elements: Vec<Self>, normalized: bool) -> Self {
        static EMPTY_NORMALIZED: OnceLock<Arc<SetData>> = OnceLock::new();
        if elements.is_empty() {
            if !normalized {
                return Self::empty_set();
            }
            let data = EMPTY_NORMALIZED.get_or_init(|| {
                let elements = Indexed::eager(Box::default(), None);
                let key_range = Some(IntRange::EMPTY);
                let hash = key::hash_set_data(&elements, key_range);
                Arc::new(SetData::new(elements, true, key_range, hash))
            });
            return Self(Repr::Set(Arc::clone(data)));
        }
        let elements = Indexed::new(elements, key::compare, true);
        let key_range = key::contiguous_range(&elements);
        let hash = key::hash_set_data(&elements, key_range);
        Self(Repr::Set(Arc::new(SetData::new(
            elements, normalized, key_range, hash,
        ))))
    }

    /// An inclusive integer set, empty when `high < low`.
    #[must_use]
    pub const fn interval(low: i32, high: i32) -> Self {
        Self(Repr::Interval(IntRange { low, high }))
    }

    /// A tuple or sequence, with domain `1..=n` for length `n`.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::SizeOverflow`] if the length exceeds TLC's limit.
    pub fn tuple(elements: impl IntoIterator<Item = Self>) -> Result<Self, ValueError> {
        let mut iter = elements.into_iter();
        let mut small: [Option<Self>; TUPLE_INTERN_MAX_LEN] =
            [const { None }; TUPLE_INTERN_MAX_LEN];
        let mut len = 0_usize;
        while len < TUPLE_INTERN_MAX_LEN {
            let Some(item) = iter.next() else {
                return if len == 0 {
                    Ok(Self::empty_tuple())
                } else {
                    Ok(intern_tuple_small(&mut small, len))
                };
            };
            small[len] = Some(item);
            len += 1;
        }
        let Some(fifth) = iter.next() else {
            return Ok(intern_tuple_small(&mut small, len));
        };
        let (low, _) = iter.size_hint();
        let mut vec = Vec::with_capacity(TUPLE_INTERN_MAX_LEN + 1 + low);
        for slot in &mut small {
            if let Some(v) = slot.take() {
                vec.push(v);
            }
        }
        vec.push(fifth);
        vec.extend(iter);
        check_size(vec.len() as u64)?;
        let hash = key::hash_tuple(&vec);
        Ok(Self(Repr::Tuple(Arc::new(TupleData::new(
            vec.into_boxed_slice(),
            hash,
        )))))
    }

    /// Appends one element to a tuple in O(1) hash time, hitting the small-tuple
    /// intern cache when the resulting length is small. Returns `Ok(None)` if
    /// `self` is not a tuple.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::SizeOverflow`] if the resulting length exceeds TLC's limit.
    pub fn tuple_append(&self, item: Self) -> Result<Option<Self>, ValueError> {
        let Repr::Tuple(data) = &self.0 else {
            return Ok(None);
        };
        let old_len = data.elements.len();
        let new_len = old_len + 1;
        check_size(u64::try_from(new_len).unwrap_or(u64::MAX))?;
        let hash = key::hash_tuple_appended(data.hash, old_len, &item);
        if new_len <= TUPLE_INTERN_MAX_LEN {
            let slot_idx = intern_slot(hash);
            let (arc, _evicted) = worker_caches::with(|caches| {
                let mut slots = caches.tuple_intern.borrow_mut();
                if let Some(existing) = slots[slot_idx].as_ref()
                    && existing.hash == hash
                    && existing.elements.len() == new_len
                    && existing.elements[old_len].same_representation(&item)
                    && existing.elements[..old_len]
                        .iter()
                        .zip(data.elements.iter())
                        .all(|(a, b)| a.same_representation(b))
                {
                    return (Arc::clone(existing), None);
                }
                let mut out = Vec::with_capacity(new_len);
                out.extend_from_slice(&data.elements);
                let sym_flags = data.sym_flags | item.sym_flags();
                out.push(item);
                let arc = Arc::new(TupleData {
                    elements: out.into_boxed_slice(),
                    hash,
                    sym_flags,
                });
                let evicted = slots[slot_idx].replace(Arc::clone(&arc));
                (arc, evicted)
            });
            return Ok(Some(Self(Repr::Tuple(arc))));
        }
        let mut out = Vec::with_capacity(new_len);
        out.extend_from_slice(&data.elements);
        let sym_flags = data.sym_flags | item.sym_flags();
        out.push(item);
        Ok(Some(Self(Repr::Tuple(Arc::new(TupleData {
            elements: out.into_boxed_slice(),
            hash,
            sym_flags,
        })))))
    }

    /// Builds a record with unique field names in the supplied storage order.
    ///
    /// # Errors
    ///
    /// Returns an error for repeated field names or too many fields for TLC.
    pub fn record<S: AsRef<str>>(
        fields: impl IntoIterator<Item = (S, Self)>,
    ) -> Result<Self, ValueError> {
        let fields = fields
            .into_iter()
            .map(|(name, value)| (Self::string(name), value));
        Self::explicit_map(fields, Kind::Record)
    }

    /// Builds a record from borrowed field values using a pre-validated
    /// [`RecordLayout`], hitting the thread-local intern cache with zero heap
    /// allocation or field clones on cache hit.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != layout.domain.len()`.
    #[must_use]
    pub fn record_with_layout_refs(layout: &RecordLayout, values: &[&Self]) -> Self {
        debug_assert_eq!(
            layout.domain.len(),
            values.len(),
            "record values length must match layout key count"
        );
        if values.len() <= MAP_INTERN_MAX_LEN {
            let hash = key::hash_domain_value_refs(&layout.domain, values);
            if let Some(existing) = lookup_interned_map_refs(true, &layout.domain, values, hash) {
                return Self(Repr::Record(existing));
            }
            let owned: Box<[Self]> = values.iter().map(|v| (*v).clone()).collect();
            let arc = Arc::new(MapData::new(Arc::clone(&layout.domain), owned, hash));
            store_interned_map(true, hash, &arc);
            return Self(Repr::Record(arc));
        }
        Self::record_with_layout(layout, values.iter().map(|v| (*v).clone()).collect())
    }

    /// Builds a record using a pre-validated [`RecordLayout`] and field values
    /// in the layout's source order, avoiding key interning and re-sorting.
    ///
    /// # Panics
    ///
    /// Panics if `values.len() != layout.domain.len()`.
    #[must_use]
    pub fn record_with_layout(layout: &RecordLayout, values: Vec<Self>) -> Self {
        debug_assert_eq!(
            layout.domain.len(),
            values.len(),
            "record values length must match layout key count"
        );
        let hash = key::hash_domain_values(&layout.domain, &values);
        if values.len() <= MAP_INTERN_MAX_LEN
            && let Some(existing) = lookup_interned_map(true, &layout.domain, &values, hash)
        {
            return Self(Repr::Record(existing));
        }
        let arc = Arc::new(MapData::new(
            Arc::clone(&layout.domain),
            values.into_boxed_slice(),
            hash,
        ));
        if arc.values.len() <= MAP_INTERN_MAX_LEN {
            store_interned_map(true, hash, &arc);
        }
        Self(Repr::Record(arc))
    }

    /// Builds a finite function with exact, unique domain keys.
    /// Retains the supplied entry order.
    ///
    /// # Errors
    ///
    /// Returns an error for duplicate extensional keys or too many entries for TLC.
    pub fn function(entries: impl IntoIterator<Item = (Self, Self)>) -> Result<Self, ValueError> {
        Self::explicit_map(entries, Kind::Function)
    }

    /// Builds a finite function using a pre-validated [`FunctionLayout`] and
    /// values in the layout's key order, hitting the thread-local intern cache
    /// for small functions.
    #[must_use]
    pub fn function_with_layout(layout: &FunctionLayout, values: Vec<Self>) -> Self {
        debug_assert_eq!(
            layout.domain.len(),
            values.len(),
            "function values length must match layout key count"
        );
        let hash = key::hash_domain_values(&layout.domain, &values);
        if values.len() <= MAP_INTERN_MAX_LEN
            && let Some(existing) = lookup_interned_map(false, &layout.domain, &values, hash)
        {
            return Self(Repr::Function(existing));
        }
        let arc = Arc::new(MapData::new(
            Arc::clone(&layout.domain),
            values.into_boxed_slice(),
            hash,
        ));
        if arc.values.len() <= MAP_INTERN_MAX_LEN {
            store_interned_map(false, hash, &arc);
        }
        Self(Repr::Function(arc))
    }

    fn explicit_map(
        entries: impl IntoIterator<Item = Entry>,
        kind: Kind,
    ) -> Result<Self, ValueError> {
        let iter = entries.into_iter();
        let (low, _) = iter.size_hint();
        let mut keys = Vec::with_capacity(low);
        let mut values = Vec::with_capacity(low);
        for (key, value) in iter {
            keys.push(key);
            values.push(value);
        }
        let domain = Arc::new(MapDomain::from_keys(keys, kind)?);
        let values = values.into_boxed_slice();
        let hash = key::hash_domain_values(&domain, &values);
        let data = Arc::new(MapData::new(domain, values, hash));
        Ok(Self(match kind {
            Kind::Record => Repr::Record(data),
            _ => Repr::Function(data),
        }))
    }

    /// Builds a finite function with an interval domain and one value per
    /// integer, in increasing domain order.
    ///
    /// # Errors
    ///
    /// Returns an error if the domain exceeds TLC's size limit or the value
    /// count differs from the domain size.
    pub fn interval_function(
        low: i32,
        high: i32,
        values: impl IntoIterator<Item = Self>,
    ) -> Result<Self, ValueError> {
        let domain = IntRange { low, high };
        let expected = domain.native_len()?;
        let values: Vec<_> = values.into_iter().collect();
        if values.len() != expected {
            return Err(ValueError::DomainLength {
                expected,
                actual: values.len(),
            });
        }
        let values = values.into_boxed_slice();
        let hash = key::hash_interval_function(domain, &values);
        Ok(Self(Repr::IntervalFunction(Arc::new(IntervalFunction {
            domain,
            values,
            hash,
        }))))
    }

    /// Whether this value is backed by a reference-counted heap allocation.
    #[inline]
    #[must_use]
    pub const fn is_arc_backed(&self) -> bool {
        !matches!(self.0, Repr::Bool(_) | Repr::Int(_) | Repr::Interval(_))
    }

    /// Whether this value is an `Arc`-backed compound container (set, tuple,
    /// record, or function) whose structural equality walk is non-trivial.
    #[inline]
    #[must_use]
    pub const fn is_compound_arc(&self) -> bool {
        matches!(
            self.0,
            Repr::Set(_)
                | Repr::Tuple(_)
                | Repr::Record(_)
                | Repr::Function(_)
                | Repr::IntervalFunction(_)
        )
    }

    /// Return the backing `Arc` pointer address for any heap-backed (`Arc`)
    /// value (strings, model values, sets, tuples, records, functions), or
    /// `None` for inline scalars.
    #[inline]
    #[must_use]
    pub fn arc_ptr_addr(&self) -> Option<usize> {
        match &self.0 {
            Repr::String(a) | Repr::Model(a) => Some(Arc::as_ptr(a).cast::<()>().addr()),
            Repr::Set(a) => Some(Arc::as_ptr(a).addr()),
            Repr::Tuple(a) => Some(Arc::as_ptr(a).addr()),
            Repr::Record(a) | Repr::Function(a) => Some(Arc::as_ptr(a).addr()),
            Repr::IntervalFunction(a) => Some(Arc::as_ptr(a).addr()),
            _ => None,
        }
    }

    /// Return the backing `Arc` pointer address only when this value is shared
    /// (`Arc::strong_count > 1`), skipping freshly allocated single-owner
    /// temporaries that cannot hit pointer-keyed caches.
    #[inline]
    #[must_use]
    pub fn shared_arc_ptr_addr(&self) -> Option<usize> {
        match &self.0 {
            Repr::String(a) | Repr::Model(a) => {
                (Arc::strong_count(a) > 1).then(|| Arc::as_ptr(a).cast::<()>().addr())
            }
            Repr::Set(a) => (Arc::strong_count(a) > 1).then(|| Arc::as_ptr(a).addr()),
            Repr::Tuple(a) => (Arc::strong_count(a) > 1).then(|| Arc::as_ptr(a).addr()),
            Repr::Record(a) | Repr::Function(a) => {
                (Arc::strong_count(a) > 1).then(|| Arc::as_ptr(a).addr())
            }
            Repr::IntervalFunction(a) => (Arc::strong_count(a) > 1).then(|| Arc::as_ptr(a).addr()),
            _ => None,
        }
    }

    /// Whether two heap-backed values share the exact same `Arc` allocation.
    #[inline]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::String(a), Repr::String(b)) | (Repr::Model(a), Repr::Model(b)) => {
                Arc::ptr_eq(a, b)
            }
            (Repr::Set(a), Repr::Set(b)) => Arc::ptr_eq(a, b),
            (Repr::Tuple(a), Repr::Tuple(b)) => Arc::ptr_eq(a, b),
            (Repr::Record(a), Repr::Record(b)) | (Repr::Function(a), Repr::Function(b)) => {
                Arc::ptr_eq(a, b)
            }
            (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// Return a representation-identical deep copy whose `Arc` control blocks
    /// are freshly allocated, allowing worker threads to clone cached values
    /// without cross-core atomic refcount contention.
    #[must_use]
    pub fn deep_clone_unique(&self) -> Self {
        match &self.0 {
            Repr::Bool(b) => Self(Repr::Bool(*b)),
            Repr::Int(n) => Self(Repr::Int(*n)),
            Repr::Interval(r) => Self(Repr::Interval(*r)),
            Repr::String(t) => Self(Repr::String(Arc::new(TextData {
                text: Arc::from(t.text.as_ref()),
                hash: t.hash,
                prefix64: t.prefix64,
                canon_id: t.canon_id,
                model_type: t.model_type,
            }))),
            Repr::Model(t) => Self(Repr::Model(Arc::new(TextData {
                text: Arc::from(t.text.as_ref()),
                hash: t.hash,
                prefix64: t.prefix64,
                canon_id: t.canon_id,
                model_type: t.model_type,
            }))),
            Repr::Set(s) => {
                let raw = s.elements.raw.iter().map(Self::deep_clone_unique).collect();
                let canonical = match &s.elements.canonical {
                    CanonicalState::Identity => CanonicalState::Identity,
                    CanonicalState::Sorted(c) => CanonicalState::Sorted(Arc::from(c.as_ref())),
                    CanonicalState::LazyUnique => CanonicalState::LazyUnique,
                };
                Self(Repr::Set(Arc::new(SetData::with_flags(
                    Indexed {
                        raw,
                        unique_len: s.elements.unique_len,
                        canonical,
                    },
                    s.normalized,
                    s.sym_flags,
                    s.key_range,
                    s.hash,
                ))))
            }
            Repr::Tuple(t) => Self(Repr::Tuple(Arc::new(TupleData {
                elements: t.elements.iter().map(Self::deep_clone_unique).collect(),
                hash: t.hash,
                sym_flags: t.sym_flags,
            }))),
            Repr::Record(entries) => Self(Repr::Record(Arc::new(MapData {
                domain: Arc::new(entries.domain.deep_clone_unique()),
                values: entries.values.iter().map(Self::deep_clone_unique).collect(),
                hash: entries.hash,
                repr_hash: entries.repr_hash,
                sym_flags: entries.sym_flags,
            }))),
            Repr::Function(entries) => Self(Repr::Function(Arc::new(MapData {
                domain: Arc::new(entries.domain.deep_clone_unique()),
                values: entries.values.iter().map(Self::deep_clone_unique).collect(),
                hash: entries.hash,
                repr_hash: entries.repr_hash,
                sym_flags: entries.sym_flags,
            }))),
            Repr::IntervalFunction(f) => Self(Repr::IntervalFunction(Arc::new(IntervalFunction {
                domain: f.domain,
                values: f.values.iter().map(Self::deep_clone_unique).collect(),
                hash: f.hash,
            }))),
        }
    }

    /// Conservative O(1) check for whether this value (or any nested
    /// subvalue/key) may contain a TLC model value. Returns `false` only when
    /// guaranteed zero model values (and zero interval functions) exist anywhere
    /// in the subtree.
    #[inline]
    #[must_use]
    pub fn has_model_atom(&self) -> bool {
        (self.sym_flags() & SYM_HAS_MODEL) != 0
    }

    #[inline]
    pub(crate) fn sym_flags(&self) -> u8 {
        match &self.0 {
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) => 0,
            Repr::Model(_) => SYM_HAS_MODEL,
            Repr::Interval(_) => SYM_UNSAFE_SELF_CMP,
            Repr::Set(s) => s.sym_flags,
            Repr::Tuple(t) => t.sym_flags,
            Repr::Record(m) | Repr::Function(m) => m.sym_flags,
            Repr::IntervalFunction(_) => SYM_HAS_MODEL | SYM_UNSAFE_SELF_CMP,
        }
    }

    #[inline]
    pub(crate) fn is_self_compare_safe(&self) -> bool {
        (self.sym_flags() & SYM_UNSAFE_SELF_CMP) == 0
    }

    /// Whether two values have the exact same internal representation (including
    /// stored element order and interval vs explicit set distinction).
    #[inline]
    #[must_use]
    pub fn same_representation(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Bool(a), Repr::Bool(b)) => a == b,
            (Repr::Int(a), Repr::Int(b)) => a == b,
            (Repr::String(a), Repr::String(b)) | (Repr::Model(a), Repr::Model(b)) => a.same_text(b),
            (Repr::Interval(a), Repr::Interval(b)) => a == b,
            (Repr::Set(a), Repr::Set(b)) => {
                Arc::ptr_eq(a, b) || (a.hash == b.hash && self.same_representation_deep(other))
            }
            (Repr::Tuple(a), Repr::Tuple(b)) => {
                Arc::ptr_eq(a, b) || (a.hash == b.hash && self.same_representation_deep(other))
            }
            (Repr::Record(a), Repr::Record(b)) | (Repr::Function(a), Repr::Function(b)) => {
                Arc::ptr_eq(a, b) || (a.hash == b.hash && self.same_representation_deep(other))
            }
            (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => {
                Arc::ptr_eq(a, b) || (a.hash == b.hash && self.same_representation_deep(other))
            }
            _ => false,
        }
    }

    #[inline(never)]
    fn same_representation_deep(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Repr::Set(a), Repr::Set(b)) => {
                a.normalized == b.normalized
                    && a.key_range == b.key_range
                    && indexed_same_representation(
                        &a.elements,
                        &b.elements,
                        Self::same_representation,
                    )
            }
            (Repr::Tuple(a), Repr::Tuple(b)) => {
                a.elements.len() == b.elements.len()
                    && a.elements
                        .iter()
                        .zip(b.elements.iter())
                        .all(|(x, y)| x.same_representation(y))
            }
            (Repr::Record(a), Repr::Record(b)) | (Repr::Function(a), Repr::Function(b)) => {
                a.values.len() == b.values.len()
                    && same_domain(&a.domain, &b.domain)
                    && a.values
                        .iter()
                        .zip(b.values.iter())
                        .all(|(x, y)| x.same_representation(y))
            }
            (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => {
                a.domain == b.domain
                    && a.values.len() == b.values.len()
                    && a.values
                        .iter()
                        .zip(b.values.iter())
                        .all(|(x, y)| x.same_representation(y))
            }
            _ => false,
        }
    }

    /// Returns the retained representation's kind.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        match self.0 {
            Repr::Bool(_) => Kind::Bool,
            Repr::Int(_) => Kind::Int,
            Repr::String(_) => Kind::String,
            Repr::Model(_) => Kind::Model,
            Repr::Set(_) | Repr::Interval(_) => Kind::Set,
            Repr::Tuple(_) => Kind::Tuple,
            Repr::Record(_) => Kind::Record,
            Repr::Function(_) | Repr::IntervalFunction(_) => Kind::Function,
        }
    }

    /// Extracts the Boolean, if present.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self.0 {
            Repr::Bool(value) => Some(value),
            _ => None,
        }
    }

    /// Extracts the integer, if present.
    #[must_use]
    pub const fn as_int(&self) -> Option<i32> {
        match self.0 {
            Repr::Int(value) => Some(value),
            _ => None,
        }
    }

    /// Borrows the text of a string value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match &self.0 {
            Repr::String(value) => Some(&value.text),
            _ => None,
        }
    }

    /// Borrows the full name of a model value, including any type prefix.
    #[must_use]
    pub fn model_name(&self) -> Option<&str> {
        match &self.0 {
            Repr::Model(name) => Some(&name.text),
            _ => None,
        }
    }

    /// Returns the recognized type of a model value, if this is a model value.
    #[inline]
    #[must_use]
    pub fn model_type(&self) -> Option<ModelType> {
        match &self.0 {
            Repr::Model(name) => Some(name.model_type),
            _ => None,
        }
    }

    /// Returns the process-global canonical ID for a string or model value,
    /// or `None` for non-text values (or if the global ID table overflowed).
    #[inline]
    #[must_use]
    pub fn canon_id(&self) -> Option<u32> {
        match &self.0 {
            Repr::String(t) | Repr::Model(t) if t.canon_id() != 0 => Some(t.canon_id()),
            _ => None,
        }
    }

    /// Borrows the elements of a retained tuple in sequence order.
    #[must_use]
    pub fn as_tuple(&self) -> Option<&[Self]> {
        match &self.0 {
            Repr::Tuple(values) => Some(&values.elements),
            _ => None,
        }
    }

    /// Borrows the contiguous elements of a tuple or 1-based interval-backed
    /// sequence (`[1..n -> T]`), or `None` otherwise.
    #[must_use]
    pub fn as_seq_slice(&self) -> Option<&[Self]> {
        match &self.0 {
            Repr::Tuple(values) => Some(&values.elements),
            Repr::IntervalFunction(f) if f.values.is_empty() || f.domain.low == 1 => {
                Some(&f.values)
            }
            _ => None,
        }
    }

    /// Borrows the raw stored elements of an explicit set, if this value is
    /// an explicit set rather than an interval or non-set.
    #[must_use]
    pub fn explicit_set_raw(&self) -> Option<&[Self]> {
        match &self.0 {
            Repr::Set(set) => Some(&set.elements.raw),
            _ => None,
        }
    }

    /// Returns the length of a sequence (tuple, 1-based interval function, or
    /// explicit function with domain `1..n`), or `None` for non-sequences.
    #[must_use]
    pub fn seq_len(&self) -> Option<usize> {
        match &self.0 {
            Repr::Tuple(values) => Some(values.elements.len()),
            Repr::IntervalFunction(f) => {
                (f.values.is_empty() || f.domain.low == 1).then_some(f.values.len())
            }
            Repr::Function(entries) => {
                if let Some(range) = entries.domain.int_range {
                    return (range.low == 1).then_some(entries.values.len());
                }
                let len = entries.values.len();
                let valid = (0..len).all(|i| {
                    let expected = i32::try_from(i + 1).ok();
                    entries.canonical_at(i).0.as_int() == expected
                });
                valid.then_some(len)
            }
            _ => None,
        }
    }

    /// Borrows the 1-based `index`-th element of a sequence (tuple, 1-based
    /// interval function, or explicit `1..n` function), or `None` if not a
    /// sequence or out of bounds.
    #[must_use]
    pub fn seq_get(&self, index_1based: i32) -> Option<&Self> {
        let idx = index_1based
            .checked_sub(1)
            .and_then(|n| usize::try_from(n).ok())?;
        match &self.0 {
            Repr::Tuple(values) => values.elements.get(idx),
            Repr::IntervalFunction(f) if f.domain.low == 1 => f.values.get(idx),
            Repr::Function(entries) if idx < entries.values.len() && self.seq_len().is_some() => {
                let entry = entries.canonical_at(idx);
                (entry.0.as_int() == Some(index_1based)).then_some(entry.1)
            }
            _ => None,
        }
    }

    /// Whether this value is an empty set (explicit empty set or empty interval).
    #[must_use]
    pub fn is_empty_set(&self) -> bool {
        match &self.0 {
            Repr::Set(set) => set.elements.raw.is_empty(),
            Repr::Interval(range) => range.is_empty(),
            _ => false,
        }
    }

    /// Returns the retained bounds of an integer interval set, even if empty.
    #[must_use]
    pub const fn interval_bounds(&self) -> Option<(i32, i32)> {
        match self.0 {
            Repr::Interval(range) => Some((range.low, range.high)),
            _ => None,
        }
    }

    /// Returns inclusive integer bounds when this value is an interval or an
    /// explicit set whose exact extensional members form a contiguous integer range.
    #[must_use]
    pub fn contiguous_int_bounds(&self) -> Option<(i32, i32)> {
        match &self.0 {
            Repr::Interval(range) => Some((range.low, range.high)),
            Repr::Set(set) => set.key_range.map(|range| (range.low, range.high)),
            _ => None,
        }
    }

    /// Iterates the stored map of a record, tuple, or function. Synthesized
    /// tuple and interval keys are returned by value.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::NotAFunction`] for values without a map representation.
    pub fn entries(&self) -> Result<MapEntries<'_>, ValueError> {
        let map = self.map()?;
        Ok(MapEntries {
            map,
            indices: 0..map.len(),
        })
    }

    /// Returns a key for exact, extensional equality, ordering, and hashing.
    #[must_use]
    pub fn key(&self) -> ValueKey {
        ValueKey(self.clone())
    }

    fn map(&self) -> Result<Map<'_>, ValueError> {
        match &self.0 {
            Repr::Record(entries) | Repr::Function(entries) => Ok(Map::Explicit(entries)),
            _ => self
                .range_map()
                .map(|(domain, values)| Map::Range(domain, values))
                .ok_or_else(|| ValueError::NotAFunction {
                    actual: self.kind(),
                }),
        }
    }

    fn range_map(&self) -> Option<(IntRange, &[Self])> {
        match &self.0 {
            Repr::Tuple(values) => Some((
                IntRange {
                    low: 1,
                    high: i32::try_from(values.elements.len())
                        .expect("tuple length checked at construction"),
                },
                &values.elements,
            )),
            Repr::IntervalFunction(function) => Some((function.domain, &function.values)),
            _ => None,
        }
    }
}

fn model_type(name: &str) -> ModelType {
    let mut chars = name.chars();
    match (chars.next(), chars.next(), chars.next()) {
        (Some(first), Some('_'), Some(_)) if first.len_utf16() == 1 && first != '\0' => {
            ModelType::Typed(first)
        }
        _ => ModelType::Untyped,
    }
}

#[derive(Clone, Copy, Debug)]
enum Map<'a> {
    Explicit(&'a MapData),
    Range(IntRange, &'a [Value]),
}

impl<'a> Map<'a> {
    fn len(self) -> usize {
        match self {
            Self::Explicit(entries) => entries.values.len(),
            Self::Range(_, values) => values.len(),
        }
    }

    fn at(self, index: usize, canonical: bool) -> (Cow<'a, Value>, &'a Value) {
        match self {
            Self::Explicit(entries) => {
                let (key, value) = if canonical {
                    entries.canonical_at(index)
                } else {
                    (&entries.domain.keys[index], &entries.values[index])
                };
                (Cow::Borrowed(key), value)
            }
            Self::Range(domain, values) => (Cow::Owned(domain.at(index)), &values[index]),
        }
    }
}

/// Stored map entries, with a borrowed range value and a cheap key handle.
#[derive(Debug)]
pub struct MapEntries<'a> {
    map: Map<'a>,
    indices: Range<usize>,
}

impl<'a> Iterator for MapEntries<'a> {
    type Item = (Value, &'a Value);

    fn next(&mut self) -> Option<Self::Item> {
        self.indices.next().map(|index| {
            let (key, value) = self.map.at(index, false);
            (key.into_owned(), value)
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl ExactSizeIterator for MapEntries<'_> {}

fn indexed_same_representation<T>(
    a: &Indexed<T>,
    b: &Indexed<T>,
    same: impl Fn(&T, &T) -> bool,
) -> bool {
    a.raw.len() == b.raw.len()
        && a.unique_len == b.unique_len
        && a.raw.iter().zip(b.raw.iter()).all(|(x, y)| same(x, y))
}

fn lookup_interned_map(
    is_record: bool,
    domain: &Arc<MapDomain>,
    values: &[Value],
    hash: u64,
) -> Option<Arc<MapData>> {
    let slot_idx = intern_slot(hash);
    worker_caches::with(|caches| {
        let cell = if is_record {
            &caches.record_intern
        } else {
            &caches.function_intern
        };
        let slots = cell.borrow();
        let existing = slots[slot_idx].as_ref()?;
        if existing.hash != hash || !same_domain(&existing.domain, domain) {
            return None;
        }
        let matches = existing
            .values
            .iter()
            .zip(values.iter())
            .all(|(ev, lv)| ev.same_representation(lv));
        matches.then(|| Arc::clone(existing))
    })
}

fn lookup_interned_map_refs(
    is_record: bool,
    domain: &Arc<MapDomain>,
    values: &[&Value],
    hash: u64,
) -> Option<Arc<MapData>> {
    let slot_idx = intern_slot(hash);
    worker_caches::with(|caches| {
        let cell = if is_record {
            &caches.record_intern
        } else {
            &caches.function_intern
        };
        let slots = cell.borrow();
        let existing = slots[slot_idx].as_ref()?;
        if existing.hash != hash || !same_domain(&existing.domain, domain) {
            return None;
        }
        let matches = existing
            .values
            .iter()
            .zip(values.iter())
            .all(|(ev, lv)| ev.same_representation(lv));
        matches.then(|| Arc::clone(existing))
    })
}

fn store_interned_map(is_record: bool, hash: u64, arc: &Arc<MapData>) {
    let slot_idx = intern_slot(hash);
    worker_caches::with(|caches| {
        let cell = if is_record {
            &caches.record_intern
        } else {
            &caches.function_intern
        };
        cell.borrow_mut()[slot_idx] = Some(Arc::clone(arc));
    });
}

fn is_identity_order(order: &[usize], raw_len: usize) -> bool {
    order.len() == raw_len && order.iter().copied().eq(0..raw_len)
}

fn merge_canonical_binary_search(
    raw: &[Value],
    left_len: usize,
    base_canonical: Option<&[usize]>,
    tail: &[usize],
) -> Vec<usize> {
    let mut merged = Vec::with_capacity(left_len + tail.len());
    let mut left = 0;
    for &r in tail {
        let res = match base_canonical {
            None => raw[left..left_len].binary_search_by(|item| key::compare(item, &raw[r])),
            Some(canon) => {
                canon[left..left_len].binary_search_by(|&idx| key::compare(&raw[idx], &raw[r]))
            }
        };
        match res {
            Ok(rel) => {
                let hit = left + rel;
                match base_canonical {
                    None => merged.extend(left..=hit),
                    Some(canon) => merged.extend_from_slice(&canon[left..=hit]),
                }
                left = hit + 1;
            }
            Err(rel) => {
                let ins = left + rel;
                match base_canonical {
                    None => merged.extend(left..ins),
                    Some(canon) => merged.extend_from_slice(&canon[left..ins]),
                }
                merged.push(r);
                left = ins;
            }
        }
    }
    match base_canonical {
        None => merged.extend(left..left_len),
        Some(canon) => merged.extend_from_slice(&canon[left..]),
    }
    merged
}

fn merge_canonical_with_sorted_tail(
    raw: &[Value],
    base_len: usize,
    base_canonical: Option<&[usize]>,
    tail: &[usize],
) -> Vec<usize> {
    let left_len = base_canonical.map_or(base_len, <[usize]>::len);
    if tail.len() * 4 < left_len {
        return merge_canonical_binary_search(raw, left_len, base_canonical, tail);
    }
    let mut merged = Vec::with_capacity(left_len + tail.len());
    let (mut li, mut ri) = (0, 0);
    while li < left_len && ri < tail.len() {
        let l = base_canonical.map_or(li, |c| c[li]);
        let r = tail[ri];
        match key::compare(&raw[l], &raw[r]) {
            Ordering::Less => {
                merged.push(l);
                li += 1;
            }
            Ordering::Greater => {
                merged.push(r);
                ri += 1;
            }
            Ordering::Equal => {
                merged.push(l);
                li += 1;
                ri += 1;
            }
        }
    }
    match base_canonical {
        None => merged.extend(li..left_len),
        Some(canon) => merged.extend_from_slice(&canon[li..]),
    }
    merged.extend_from_slice(&tail[ri..]);
    merged
}

fn build_inserted_canonical(
    raw_len: usize,
    canonical: Option<&[usize]>,
    pos: usize,
) -> Option<Arc<[usize]>> {
    match canonical {
        None => {
            if pos == raw_len {
                None
            } else {
                let mut canon = Vec::with_capacity(raw_len + 1);
                canon.extend(0..pos);
                canon.push(raw_len);
                canon.extend(pos..raw_len);
                Some(Arc::from(canon))
            }
        }
        Some(canon) => {
            let mut next = Vec::with_capacity(canon.len() + 1);
            next.extend_from_slice(&canon[..pos]);
            next.push(raw_len);
            next.extend_from_slice(&canon[pos..]);
            Some(Arc::from(next))
        }
    }
}

#[cfg(test)]
mod text_id_tests {
    use super::{Value, compare_value, equal_value};

    #[test]
    fn canon_id_survives_deep_clone_unique_and_cross_thread_interning() {
        let s1 = Value::string("canon_field_alpha");
        let s2 = s1.deep_clone_unique();
        assert!(!s1.ptr_eq(&s2));
        assert_eq!(s1.canon_id(), s2.canon_id());
        assert!(s1.canon_id().is_some());
        assert!(s1.same_representation(&s2));
        assert!(equal_value(&s1, &s2));

        let m1 = Value::model("canon_field_alpha");
        assert_ne!(s1.canon_id(), m1.canon_id());
        assert_eq!(Value::int(7).canon_id(), None);

        let s3 = std::thread::spawn(|| Value::string("canon_field_alpha"))
            .join()
            .expect("worker thread");
        assert_eq!(s1.canon_id(), s3.canon_id());
        assert!(!s1.ptr_eq(&s3));
        assert!(equal_value(&s1, &s3));
    }

    #[test]
    fn prefix64_lex_order_matches_str_cmp_including_nuls_and_long_prefixes() {
        let samples = [
            "",
            "\0",
            "a",
            "a\0",
            "a\0b",
            "ab",
            "abcdefgh",
            "abcdefgg",
            "abcdefgi",
            "abcdefgh1",
            "abcdefgh2",
            "abcdefgh\0",
        ];
        for &a in &samples {
            for &b in &samples {
                let va = Value::string(a).deep_clone_unique();
                let vb = Value::string(b);
                assert_eq!(
                    compare_value(&va, &vb),
                    a.cmp(b),
                    "comparing {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn small_tuple_intern_and_set_union_slice_fast_paths_preserve_representation() {
        let t2a = Value::tuple([Value::int(1), Value::string("a")]).expect("tuple2");
        let t2b = Value::tuple([Value::int(1), Value::string("a")]).expect("tuple2 hit");
        assert!(t2a.ptr_eq(&t2b));
        assert!(t2a.same_representation(&t2b));
        let t2c = Value::tuple([Value::int(1), Value::string("b")]).expect("tuple2 diff");
        assert!(!t2a.same_representation(&t2c));

        let t5 = Value::tuple([
            Value::int(1),
            Value::int(2),
            Value::int(3),
            Value::int(4),
            Value::int(5),
        ])
        .expect("tuple5");
        assert_eq!(t5.seq_len(), Some(5));

        let base = Value::set((0..20).map(Value::int));
        let dup_one = base.set_union_slice(&[Value::int(7)]).expect("dup one");
        let expected_dup = Value::set((0..20).chain([7]).map(Value::int));
        assert!(dup_one.same_representation(&expected_dup));

        let add_two = base
            .set_union_slice(&[Value::int(5), Value::int(25)])
            .expect("binary merge");
        let expected_two = Value::set((0..20).chain([5, 25]).map(Value::int));
        assert!(add_two.same_representation(&expected_two));
    }

    #[test]
    fn incremental_commutative_hashes_and_lazy_canonical_match_fresh_constructions() {
        use super::{Native, Repr, fast_hash_value, key, repr_hash_value};

        for seed in [0_u64, 1, 42, u64::MAX, 0xdead_beef_cafe_babe] {
            assert_eq!(key::unfinalize_mix(key::finalize_mix(seed)), seed);
        }

        // Lazy canonical set insert / union / remove / replace on non-int records.
        let r = |k: &str, v: i32| {
            Value::record([("k", Value::string(k)), ("v", Value::int(v))]).expect("rec")
        };
        let (r1, r2, r3, r4) = (r("c", 3), r("a", 1), r("d", 4), r("b", 2));
        let base = Value::set([r1.clone(), r2.clone()]);
        let ins = base.set_insert_unique(r3.clone()).expect("insert unique");
        let Repr::Set(ins_data) = &ins.0 else {
            panic!("expected explicit set");
        };
        assert!(
            !ins_data.elements.is_canonical_ready(),
            "set_insert_unique should defer canonical sort"
        );
        let fresh_ins = Value::set([r3.clone(), r1.clone(), r2.clone()]);
        assert_eq!(fast_hash_value(&ins), fast_hash_value(&fresh_ins));
        assert!(equal_value(&ins, &fresh_ins));
        assert_eq!(compare_value(&ins, &fresh_ins), std::cmp::Ordering::Equal);

        let unioned = base
            .set_union_slice_unique(&[r3.clone(), r4.clone()])
            .expect("union slice unique");
        let Repr::Set(u_data) = &unioned.0 else {
            panic!("expected explicit set");
        };
        assert!(!u_data.elements.is_canonical_ready());
        let fresh_u = Value::set([r4.clone(), r2.clone(), r3.clone(), r1.clone()]);
        assert_eq!(fast_hash_value(&unioned), fast_hash_value(&fresh_u));
        assert!(equal_value(&unioned, &fresh_u));

        let removed = unioned.set_remove_raw(1).expect("remove raw");
        let expected_removed = Value::set([r1.clone(), r3, r4.clone()]);
        assert_eq!(
            fast_hash_value(&removed),
            fast_hash_value(&expected_removed)
        );
        assert!(equal_value(&removed, &expected_removed));

        let replaced = base
            .set_replace_raw_unique(0, r4.clone())
            .expect("replace raw");
        let expected_replaced = Value::set([r4, r2.clone()]);
        assert_eq!(
            fast_hash_value(&replaced),
            fast_hash_value(&expected_replaced)
        );
        assert!(equal_value(&replaced, &expected_replaced));

        // Representation-sensitive hash distinguishes different stored orders without forcing canonical.
        let s_ab = Value::set([r1.clone()])
            .set_insert_unique(r2.clone())
            .expect("ab");
        let s_ba = Value::set([r2]).set_insert_unique(r1).expect("ba");
        assert_eq!(fast_hash_value(&s_ab), fast_hash_value(&s_ba));
        assert_ne!(repr_hash_value(&s_ab), repr_hash_value(&s_ba));

        // Contiguous int range transitions preserve Interval hash congruence.
        let int_set = Value::set([Value::int(1), Value::int(3)]);
        let bridged = int_set.set_insert_unique(Value::int(2)).expect("bridge");
        let interval = Value::interval(1, 3);
        assert_eq!(fast_hash_value(&bridged), fast_hash_value(&interval));
        assert!(equal_value(&bridged, &interval));
        let gapped = bridged.set_remove_raw(2).expect("remove 2");
        assert_eq!(fast_hash_value(&gapped), fast_hash_value(&int_set));

        // O(1) tuple append and map/tuple/interval-function EXCEPT hash parity.
        let t2 = Value::tuple([Value::int(10), Value::int(20)]).expect("t2");
        let t3 = t2
            .tuple_append(Value::int(30))
            .expect("append")
            .expect("tuple");
        let fresh_t3 = Value::tuple([Value::int(10), Value::int(20), Value::int(30)]).expect("t3");
        let fn_t3 =
            Value::interval_function(1, 3, [Value::int(10), Value::int(20), Value::int(30)])
                .expect("ifn");
        assert_eq!(fast_hash_value(&t3), fast_hash_value(&fresh_t3));
        assert_eq!(fast_hash_value(&t3), fast_hash_value(&fn_t3));

        let native = Native::utf16();
        let upd_t3 = native.update_entry_at(&t3, 1, Value::int(99));
        let fresh_upd_t3 =
            Value::tuple([Value::int(10), Value::int(99), Value::int(30)]).expect("upd t3");
        assert_eq!(fast_hash_value(&upd_t3), fast_hash_value(&fresh_upd_t3));
        let upd_ifn = native.update_entry_at(&fn_t3, 1, Value::int(99));
        assert_eq!(fast_hash_value(&upd_ifn), fast_hash_value(&fresh_upd_t3));

        let rec = Value::record([
            ("z", Value::int(1)),
            ("a", Value::int(2)),
            ("m", Value::int(3)),
        ])
        .expect("rec");
        let upd_rec = native.update_entry_at(&rec, 2, Value::int(42));
        let expected_record = Value::record([
            ("a", Value::int(2)),
            ("m", Value::int(42)),
            ("z", Value::int(1)),
        ])
        .expect("fresh rec");
        assert_eq!(fast_hash_value(&upd_rec), fast_hash_value(&expected_record));
        assert!(equal_value(&upd_rec, &expected_record));
    }

    #[test]
    fn model_record_lazy_unique_and_tuple_append_provenance() {
        use super::{Repr, fast_hash_value};

        // Model-containing records stay LazyUnique (no SYM_HAS_MODEL bailout).
        let m1 = Value::record([("src", Value::model("a1")), ("v", Value::int(1))]).expect("m1");
        let m2 = Value::record([("src", Value::model("a2")), ("v", Value::int(2))]).expect("m2");
        let m3 = Value::record([("src", Value::model("a3")), ("v", Value::int(3))]).expect("m3");
        let m_base = Value::set([m2.clone()]);
        let m_ins = m_base
            .set_insert_unique(m1.clone())
            .expect("model insert unique");
        let Repr::Set(m_ins_data) = &m_ins.0 else {
            panic!("expected explicit set");
        };
        assert!(
            !m_ins_data.elements.is_canonical_ready(),
            "model-containing set_insert_unique should defer canonical sort"
        );
        let m_fresh = Value::set([m1.clone(), m2.clone()]);
        assert_eq!(fast_hash_value(&m_ins), fast_hash_value(&m_fresh));
        assert!(equal_value(&m_ins, &m_fresh));
        assert_eq!(compare_value(&m_ins, &m_fresh), std::cmp::Ordering::Equal);
        let m_union = m_base
            .set_union_slice_unique(&[m1.clone(), m3.clone()])
            .expect("model union slice unique");
        let Repr::Set(m_union_data) = &m_union.0 else {
            panic!("expected explicit set");
        };
        assert!(!m_union_data.elements.is_canonical_ready());
        let m_union_fresh = Value::set([m3, m1, m2]);
        assert_eq!(fast_hash_value(&m_union), fast_hash_value(&m_union_fresh));
        assert!(equal_value(&m_union, &m_union_fresh));
    }
}
