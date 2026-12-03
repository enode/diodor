use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::{FastHasher, Indexed, IntRange, Kind, MapData, MapDomain, Repr, SetData, Value};

/// Exact, recursively extensional identity for Rust maps and sets.
///
/// Equality and order are independent of native comparison, interning order,
/// and the selected hasher. Persisting keys requires a separate encoding.
#[derive(Clone, Debug)]
pub struct ValueKey(pub(crate) Value);

impl PartialEq for ValueKey {
    fn eq(&self, other: &Self) -> bool {
        equal_value(&self.0, &other.0)
    }
}

impl Eq for ValueKey {}

impl PartialOrd for ValueKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ValueKey {
    fn cmp(&self, other: &Self) -> Ordering {
        compare(&self.0, &other.0)
    }
}

impl Hash for ValueKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_value(&self.0, state);
    }
}

pub(crate) const fn tag(value: &Value) -> u8 {
    match value.kind() {
        Kind::Bool => 0,
        Kind::Int => 1,
        Kind::String => 2,
        Kind::Model => 3,
        Kind::Set => 4,
        Kind::Tuple | Kind::Record | Kind::Function => 5,
    }
}

/// Compare two values in exact, representation-independent extensional key order.
#[must_use]
pub fn compare_value(left: &Value, right: &Value) -> Ordering {
    compare(left, right)
}

/// Test exact, representation-independent extensional key equality, using
/// pointer equality and cached structural hashes for fast rejection.
#[must_use]
pub fn equal_value(left: &Value, right: &Value) -> bool {
    match (&left.0, &right.0) {
        (Repr::Bool(a), Repr::Bool(b)) => a == b,
        (Repr::Int(a), Repr::Int(b)) => a == b,
        (Repr::String(a), Repr::String(b)) | (Repr::Model(a), Repr::Model(b)) => a.same_text(b),
        (Repr::Set(a), Repr::Set(b)) => Arc::ptr_eq(a, b) || (a.hash == b.hash && equal_sets(a, b)),
        (Repr::Interval(a), Repr::Interval(b)) => range_key(*a) == range_key(*b),
        (Repr::Tuple(a), Repr::Tuple(b)) => {
            Arc::ptr_eq(a, b)
                || (a.hash == b.hash
                    && a.elements.len() == b.elements.len()
                    && a.elements
                        .iter()
                        .zip(b.elements.iter())
                        .all(|(x, y)| equal_value(x, y)))
        }
        (Repr::Record(a), Repr::Record(b)) | (Repr::Function(a), Repr::Function(b)) => {
            Arc::ptr_eq(a, b) || (a.hash == b.hash && equal_map_data(a, b))
        }
        (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => {
            Arc::ptr_eq(a, b)
                || (a.hash == b.hash
                    && a.values.len() == b.values.len()
                    && (a.values.is_empty() || a.domain.low == b.domain.low)
                    && a.values
                        .iter()
                        .zip(b.values.iter())
                        .all(|(x, y)| equal_value(x, y)))
        }
        _ => {
            tag(left) == tag(right)
                && fast_hash(left) == fast_hash(right)
                && compare(left, right).is_eq()
        }
    }
}

/// Hash a value in exact, representation-independent extensional key order.
pub fn hash_value<H: Hasher>(value: &Value, state: &mut H) {
    state.write_u64(fast_hash(value));
}

/// Return the cached or inline 64-bit structural hash of `value`.
#[must_use]
#[inline]
pub fn fast_hash_value(value: &Value) -> u64 {
    fast_hash(value)
}

/// Return a representation-sensitive 64-bit hash of `value` consistent with
/// [`Value::same_representation`].
///
/// Equals [`fast_hash_value`] whenever `value` and its checked children are in
/// canonical stored order, while separating extensional aliases with different
/// stored orderings (such as unnormalized sets built in different insertion
/// orders) into distinct hash buckets.
#[must_use]
#[inline]
pub fn repr_hash_value(value: &Value) -> u64 {
    repr_hash_inner(value, 4)
}

const SET_REPR_SEED: u64 = 0x7e31_517c_c1b7_2722;

#[inline]
fn set_repr_len_seed(len: usize, normalized: bool) -> u64 {
    let norm_bit = if normalized { 0x1_0000_0001_u64 } else { 0 };
    SET_REPR_SEED
        ^ norm_bit
        ^ u64::try_from(len)
            .unwrap_or(u64::MAX)
            .wrapping_mul(LEN_MIX_MUL)
}

#[inline]
fn compute_set_repr_hash(raw: &[Value], normalized: bool, depth: u8) -> u64 {
    let mut sum = 0_u64;
    let next_depth = depth.saturating_sub(1);
    for (idx, elem) in raw.iter().enumerate() {
        sum = sum.wrapping_add(mix_map_entry(
            tuple_key_hash(idx),
            repr_hash_inner(elem, next_depth),
        ));
    }
    finalize_mix(sum.wrapping_add(set_repr_len_seed(raw.len(), normalized)))
}

#[inline]
pub(crate) const fn compute_map_repr_hash(domain: &MapDomain, hash: u64) -> u64 {
    if domain.canonical.is_none() {
        hash
    } else {
        finalize_mix(hash ^ domain.repr_tag)
    }
}

fn repr_hash_slice(base_hash: u64, items: &[Value], depth: u8) -> u64 {
    if depth <= 1 || items.len() > 16 {
        return base_hash;
    }
    let mut non_canon = false;
    for item in items {
        if repr_hash_inner(item, depth - 1) != fast_hash(item) {
            non_canon = true;
            break;
        }
    }
    if !non_canon {
        return base_hash;
    }
    let mut hasher = FastHasher::default();
    0x7e33_u64.hash(&mut hasher);
    base_hash.hash(&mut hasher);
    for item in items {
        hasher.write_u64(repr_hash_inner(item, depth - 1));
    }
    hasher.finish()
}

#[inline]
fn repr_hash_inner(value: &Value, depth: u8) -> u64 {
    if depth == 0 {
        return fast_hash(value);
    }
    match &value.0 {
        Repr::Set(set) => compute_set_repr_hash(&set.elements.raw, set.normalized, depth.min(3)),
        Repr::Record(entries) | Repr::Function(entries) => entries.repr_hash,
        Repr::Tuple(tuple) => repr_hash_slice(tuple.hash, &tuple.elements, depth),
        Repr::IntervalFunction(func) => repr_hash_slice(func.hash, &func.values, depth),
        _ => fast_hash(value),
    }
}

#[inline]
const fn hash_bool_scalar(value: bool) -> u64 {
    if value {
        0x9e37_79b9_7f4a_7c15
    } else {
        0x517c_c1b7_2722_0a95
    }
}

#[inline]
fn fast_hash(value: &Value) -> u64 {
    match &value.0 {
        Repr::Bool(b) => hash_bool_scalar(*b),
        Repr::Int(n) => hash_int_scalar(*n),
        Repr::String(text) | Repr::Model(text) => text.hash,
        Repr::Tuple(tuple) => tuple.hash,
        Repr::Set(set) => set.hash,
        Repr::Record(entries) | Repr::Function(entries) => entries.hash,
        Repr::IntervalFunction(function) => function.hash,
        Repr::Interval(range) => hash_int_range(*range),
    }
}

const SM_C1: u64 = 0xbf58_476d_1ce4_e5b9;
const SM_C1_INV: u64 = 0x96de_1b17_3f11_9089;
const SM_C2: u64 = 0x94d0_49bb_1331_11eb;
const LEN_MIX_MUL: u64 = 0x9e37_79b9_7f4a_7c15;
const SET_ELEM_SEED: u64 = 0x243f_6a88_85a3_08d3;
const SET_FINAL_SEED: u64 = 0x4444_4444_4444_4444;
const SET_RANGE_SEED: u64 = 0x4000_0000_0000_0000;
const MAP_ENTRY_SEED: u64 = 0x517c_c1b7_2722_0a95;
const MAP_FINAL_SEED: u64 = 0x5555_5555_5555_5555;

const _: () = assert!(
    SM_C1.wrapping_mul(SM_C1_INV) == 1,
    "SM_C1_INV must be the modular inverse of SM_C1 mod 2^64"
);

// SplitMix64 finalizer (Steele, Lea, Flood 2014 / Vigna; public domain).
#[inline]
pub(crate) const fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(SM_C1);
    x = (x ^ (x >> 27)).wrapping_mul(SM_C2);
    x ^ (x >> 31)
}

#[inline]
pub(crate) const fn finalize_mix(x: u64) -> u64 {
    (x ^ (x >> 32)).wrapping_mul(SM_C1)
}

#[inline]
pub(crate) const fn unfinalize_mix(x: u64) -> u64 {
    let y = x.wrapping_mul(SM_C1_INV);
    y ^ (y >> 32)
}

#[inline]
pub(crate) const fn mix_set_elem(elem_hash: u64) -> u64 {
    let x = (elem_hash ^ SET_ELEM_SEED).wrapping_mul(SM_C1);
    x ^ (x >> 29)
}

#[inline]
fn set_len_seed(card: usize) -> u64 {
    SET_FINAL_SEED
        ^ u64::try_from(card)
            .unwrap_or(u64::MAX)
            .wrapping_mul(LEN_MIX_MUL)
}

#[inline]
pub(crate) fn finalize_set_hash(card: usize, sum: u64) -> u64 {
    finalize_mix(sum.wrapping_add(set_len_seed(card)))
}

#[inline]
pub(crate) fn unfinalize_set_hash(card: usize, hash: u64) -> u64 {
    unfinalize_mix(hash).wrapping_sub(set_len_seed(card))
}

#[inline]
pub(crate) fn hash_int_range(range: IntRange) -> u64 {
    if range.is_empty() {
        return finalize_set_hash(0, 0);
    }
    let (len, low) = range_key(range);
    splitmix64(
        SET_RANGE_SEED
            ^ len.wrapping_mul(LEN_MIX_MUL)
            ^ u64::from(low.cast_unsigned()).wrapping_mul(SM_C1),
    )
}

#[inline]
pub(crate) const fn mix_map_entry(key_hash: u64, val_hash: u64) -> u64 {
    let x = (key_hash ^ val_hash.rotate_left(29) ^ MAP_ENTRY_SEED).wrapping_mul(SM_C1);
    x ^ (x >> 29)
}

#[inline]
fn map_len_seed(len: usize) -> u64 {
    MAP_FINAL_SEED
        ^ u64::try_from(len)
            .unwrap_or(u64::MAX)
            .wrapping_mul(LEN_MIX_MUL)
}

#[inline]
pub(crate) fn finalize_map_hash(len: usize, sum: u64) -> u64 {
    finalize_mix(sum.wrapping_add(map_len_seed(len)))
}

#[inline]
pub(crate) fn unfinalize_map_hash(len: usize, hash: u64) -> u64 {
    unfinalize_mix(hash).wrapping_sub(map_len_seed(len))
}

#[inline]
pub(crate) fn tuple_key_hash(index: usize) -> u64 {
    TUPLE_KEY_HASHES.get(index).copied().unwrap_or_else(|| {
        let key = i32::try_from(index + 1).expect("tuple index fits in i32");
        hash_int_scalar(key)
    })
}

pub(super) fn hash_text(tag: u8, text: &str) -> u64 {
    let mut hasher = FastHasher::default();
    tag.hash(&mut hasher);
    text.hash(&mut hasher);
    hasher.finish()
}

pub(super) fn hash_tuple(elements: &[Value]) -> u64 {
    let mut sum = 0_u64;
    for (index, item) in elements.iter().enumerate() {
        sum = sum.wrapping_add(mix_map_entry(tuple_key_hash(index), fast_hash(item)));
    }
    finalize_map_hash(elements.len(), sum)
}

#[inline]
pub(super) fn hash_tuple_appended(old_hash: u64, old_len: usize, item: &Value) -> u64 {
    let sum = unfinalize_map_hash(old_len, old_hash)
        .wrapping_add(mix_map_entry(tuple_key_hash(old_len), fast_hash(item)));
    finalize_map_hash(old_len + 1, sum)
}

#[inline]
pub(super) fn hash_tuple_replaced(
    old_hash: u64,
    base: &[Value],
    pos: usize,
    replacement: &Value,
) -> u64 {
    let kh = tuple_key_hash(pos);
    let sum = unfinalize_map_hash(base.len(), old_hash)
        .wrapping_sub(mix_map_entry(kh, fast_hash(&base[pos])))
        .wrapping_add(mix_map_entry(kh, fast_hash(replacement)));
    finalize_map_hash(base.len(), sum)
}

#[inline]
pub(super) fn hash_tuple_pair_replaced(
    old_hash: u64,
    base: &[Value],
    (pos1, val1): (usize, &Value),
    (pos2, val2): (usize, &Value),
) -> u64 {
    if pos1 == pos2 {
        return hash_tuple_replaced(old_hash, base, pos2, val2);
    }
    let kh1 = tuple_key_hash(pos1);
    let kh2 = tuple_key_hash(pos2);
    let sum = unfinalize_map_hash(base.len(), old_hash)
        .wrapping_sub(mix_map_entry(kh1, fast_hash(&base[pos1])))
        .wrapping_sub(mix_map_entry(kh2, fast_hash(&base[pos2])))
        .wrapping_add(mix_map_entry(kh1, fast_hash(val1)))
        .wrapping_add(mix_map_entry(kh2, fast_hash(val2)));
    finalize_map_hash(base.len(), sum)
}

pub(super) const TUPLE_KEY_HASHES: [u64; 8] = [
    hash_int_scalar(1),
    hash_int_scalar(2),
    hash_int_scalar(3),
    hash_int_scalar(4),
    hash_int_scalar(5),
    hash_int_scalar(6),
    hash_int_scalar(7),
    hash_int_scalar(8),
];

pub(super) fn hash_set_data(elements: &Indexed<Value>, key_range: Option<IntRange>) -> u64 {
    if let Some(range) = key_range {
        return hash_int_range(range);
    }
    let card = elements.canonical_len();
    let mut sum = 0_u64;
    if elements.has_no_dups() {
        for item in &elements.raw {
            sum = sum.wrapping_add(mix_set_elem(fast_hash(item)));
        }
    } else if let Some(canon) = elements.canonical_order_cow() {
        for &idx in canon.as_ref() {
            sum = sum.wrapping_add(mix_set_elem(fast_hash(&elements.raw[idx])));
        }
    }
    finalize_set_hash(card, sum)
}

#[inline]
pub(super) fn hash_set_inserted(old_hash: u64, old_card: usize, item: &Value) -> u64 {
    let sum = unfinalize_set_hash(old_card, old_hash).wrapping_add(mix_set_elem(fast_hash(item)));
    finalize_set_hash(old_card + 1, sum)
}

#[inline]
pub(super) fn hash_set_inserted_slice(old_hash: u64, old_card: usize, added: &[Value]) -> u64 {
    let mut sum = unfinalize_set_hash(old_card, old_hash);
    for item in added {
        sum = sum.wrapping_add(mix_set_elem(fast_hash(item)));
    }
    finalize_set_hash(old_card + added.len(), sum)
}

#[inline]
pub(super) fn hash_set_removed(old_hash: u64, old_card: usize, removed: &Value) -> u64 {
    let sum =
        unfinalize_set_hash(old_card, old_hash).wrapping_sub(mix_set_elem(fast_hash(removed)));
    finalize_set_hash(old_card - 1, sum)
}

#[inline]
pub(super) fn hash_set_replaced(old_hash: u64, card: usize, removed: &Value, added: &Value) -> u64 {
    let sum = unfinalize_set_hash(card, old_hash)
        .wrapping_sub(mix_set_elem(fast_hash(removed)))
        .wrapping_add(mix_set_elem(fast_hash(added)));
    finalize_set_hash(card, sum)
}

#[inline]
pub(super) fn hash_map_replaced(entries: &MapData, pos: usize, replacement: &Value) -> u64 {
    let len = entries.values.len();
    let kh = entries.domain.key_hashes[pos];
    let sum = unfinalize_map_hash(len, entries.hash)
        .wrapping_sub(mix_map_entry(kh, fast_hash(&entries.values[pos])))
        .wrapping_add(mix_map_entry(kh, fast_hash(replacement)));
    finalize_map_hash(len, sum)
}

#[inline]
pub(super) fn hash_map_pair_replaced(
    entries: &MapData,
    (pos1, val1): (usize, &Value),
    (pos2, val2): (usize, &Value),
) -> u64 {
    if pos1 == pos2 {
        return hash_map_replaced(entries, pos2, val2);
    }
    let len = entries.values.len();
    let kh1 = entries.domain.key_hashes[pos1];
    let kh2 = entries.domain.key_hashes[pos2];
    let sum = unfinalize_map_hash(len, entries.hash)
        .wrapping_sub(mix_map_entry(kh1, fast_hash(&entries.values[pos1])))
        .wrapping_sub(mix_map_entry(kh2, fast_hash(&entries.values[pos2])))
        .wrapping_add(mix_map_entry(kh1, fast_hash(val1)))
        .wrapping_add(mix_map_entry(kh2, fast_hash(val2)));
    finalize_map_hash(len, sum)
}

pub(super) fn hash_domain_value_refs(domain: &MapDomain, values: &[&Value]) -> u64 {
    let mut sum = 0_u64;
    for (&key_hash, val) in domain.key_hashes.iter().zip(values.iter()) {
        sum = sum.wrapping_add(mix_map_entry(key_hash, fast_hash(val)));
    }
    finalize_map_hash(domain.keys.len(), sum)
}

pub(crate) fn hash_domain_values(domain: &MapDomain, values: &[Value]) -> u64 {
    let mut sum = 0_u64;
    for (&key_hash, val) in domain.key_hashes.iter().zip(values.iter()) {
        sum = sum.wrapping_add(mix_map_entry(key_hash, fast_hash(val)));
    }
    finalize_map_hash(domain.keys.len(), sum)
}

impl crate::RecordLayout {
    /// Number of fields in this record layout.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.domain.keys.len()
    }

    /// Whether this layout has zero fields.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.domain.keys.is_empty()
    }

    /// Field key values in layout order.
    #[inline]
    #[must_use]
    pub fn keys(&self) -> &[Value] {
        &self.domain.keys
    }
}

#[inline]
fn interval_key_hash(domain: IntRange, pos: usize) -> u64 {
    let offset = u32::try_from(pos).expect("interval offset fits in u32");
    hash_int_scalar(domain.low.wrapping_add_unsigned(offset))
}

pub(super) fn hash_interval_function(domain: IntRange, values: &[Value]) -> u64 {
    let mut sum = 0_u64;
    for (index, item) in values.iter().enumerate() {
        sum = sum.wrapping_add(mix_map_entry(
            interval_key_hash(domain, index),
            fast_hash(item),
        ));
    }
    finalize_map_hash(values.len(), sum)
}

#[inline]
pub(super) fn hash_interval_function_replaced(
    old_hash: u64,
    domain: IntRange,
    base: &[Value],
    pos: usize,
    replacement: &Value,
) -> u64 {
    let kh = interval_key_hash(domain, pos);
    let sum = unfinalize_map_hash(base.len(), old_hash)
        .wrapping_sub(mix_map_entry(kh, fast_hash(&base[pos])))
        .wrapping_add(mix_map_entry(kh, fast_hash(replacement)));
    finalize_map_hash(base.len(), sum)
}

#[inline]
pub(super) fn hash_interval_function_pair_replaced(
    old_hash: u64,
    domain: IntRange,
    base: &[Value],
    (pos1, val1): (usize, &Value),
    (pos2, val2): (usize, &Value),
) -> u64 {
    if pos1 == pos2 {
        return hash_interval_function_replaced(old_hash, domain, base, pos2, val2);
    }
    let kh1 = interval_key_hash(domain, pos1);
    let kh2 = interval_key_hash(domain, pos2);
    let sum = unfinalize_map_hash(base.len(), old_hash)
        .wrapping_sub(mix_map_entry(kh1, fast_hash(&base[pos1])))
        .wrapping_sub(mix_map_entry(kh2, fast_hash(&base[pos2])))
        .wrapping_add(mix_map_entry(kh1, fast_hash(val1)))
        .wrapping_add(mix_map_entry(kh2, fast_hash(val2)));
    finalize_map_hash(base.len(), sum)
}

#[inline]
pub(crate) const fn hash_int_scalar(value: i32) -> u64 {
    let b = value.cast_unsigned().to_le_bytes();
    let mut x = u64::from_le_bytes([b[0], b[1], b[2], b[3], 0, 0, 0, 0])
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(super) fn compare(left: &Value, right: &Value) -> Ordering {
    match (&left.0, &right.0) {
        (Repr::Bool(a), Repr::Bool(b)) => a.cmp(b),
        (Repr::Int(a), Repr::Int(b)) => a.cmp(b),
        (Repr::String(a), Repr::String(b)) | (Repr::Model(a), Repr::Model(b)) => a.cmp_lex(b),
        (Repr::Set(a), Repr::Set(b)) => {
            if Arc::ptr_eq(a, b) {
                Ordering::Equal
            } else {
                compare_explicit_sets(a, b)
            }
        }
        (Repr::Interval(a), Repr::Interval(b)) => range_key(*a).cmp(&range_key(*b)),
        (Repr::Set(a), Repr::Interval(b)) => SetKey::explicit(a).compare(SetKey::Range(*b)),
        (Repr::Interval(a), Repr::Set(b)) => SetKey::Range(*a).compare(SetKey::explicit(b)),
        (Repr::Tuple(a), Repr::Tuple(b)) => {
            if Arc::ptr_eq(a, b) {
                Ordering::Equal
            } else {
                compare_slices(&a.elements, &b.elements)
            }
        }
        (Repr::Record(a), Repr::Record(b)) | (Repr::Function(a), Repr::Function(b)) => {
            if Arc::ptr_eq(a, b) {
                Ordering::Equal
            } else {
                compare_map_data(a, b)
            }
        }
        (Repr::IntervalFunction(a), Repr::IntervalFunction(b)) => {
            if Arc::ptr_eq(a, b) {
                return Ordering::Equal;
            }
            a.values
                .len()
                .cmp(&b.values.len())
                .then_with(|| {
                    if a.values.is_empty() {
                        Ordering::Equal
                    } else {
                        a.domain.low.cmp(&b.domain.low)
                    }
                })
                .then_with(|| compare_slices(&a.values, &b.values))
        }
        _ => {
            let tags = tag(left).cmp(&tag(right));
            if tags.is_eq() {
                compare_maps(left, right)
            } else {
                tags
            }
        }
    }
}

#[inline]
fn compare_slices(a: &[Value], b: &[Value]) -> Ordering {
    let len_ord = a.len().cmp(&b.len());
    if !len_ord.is_eq() {
        return len_ord;
    }
    if a.len() == 2 {
        let first = compare(&a[0], &b[0]);
        return if first.is_eq() {
            compare(&a[1], &b[1])
        } else {
            first
        };
    }
    for (av, bv) in a.iter().zip(b.iter()) {
        let cmp = compare(av, bv);
        if !cmp.is_eq() {
            return cmp;
        }
    }
    Ordering::Equal
}

fn compare_maps(left: &Value, right: &Value) -> Ordering {
    let a = left.map().expect("map tag");
    let b = right.map().expect("map tag");
    a.len().cmp(&b.len()).then_with(|| {
        for i in 0..a.len() {
            let (ak, av) = a.at(i, true);
            let (bk, bv) = b.at(i, true);
            let cmp = compare(&ak, &bk).then_with(|| compare(av, bv));
            if !cmp.is_eq() {
                return cmp;
            }
        }
        Ordering::Equal
    })
}

fn compare_explicit_sets(a: &Arc<SetData>, b: &Arc<SetData>) -> Ordering {
    match (a.key_range, b.key_range) {
        (Some(ra), Some(rb)) => range_key(ra).cmp(&range_key(rb)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => {
            let len = a.elements.canonical_len();
            len.cmp(&b.elements.canonical_len()).then_with(|| {
                let ord_a = crate::canonical_slice_for(a);
                let ord_b = crate::canonical_slice_for(b);
                (0..len)
                    .map(|i| {
                        let av = &a.elements.raw[ord_a.as_deref().map_or(i, |o| o[i])];
                        let bv = &b.elements.raw[ord_b.as_deref().map_or(i, |o| o[i])];
                        compare(av, bv)
                    })
                    .find(|cmp| !cmp.is_eq())
                    .unwrap_or(Ordering::Equal)
            })
        }
    }
}

fn equal_sets(a: &Arc<SetData>, b: &Arc<SetData>) -> bool {
    match (a.key_range, b.key_range) {
        (Some(ra), Some(rb)) => range_key(ra) == range_key(rb),
        (None, None) => {
            let len = a.elements.canonical_len();
            if len != b.elements.canonical_len() {
                return false;
            }
            if a.elements.has_no_dups() && b.elements.has_no_dups() {
                let ar = &a.elements.raw;
                let br = &b.elements.raw;
                let mut prefix = 0;
                while prefix < len && equal_value(&ar[prefix], &br[prefix]) {
                    prefix += 1;
                }
                if prefix == len {
                    return true;
                }
                let rem = len - prefix;
                if rem <= 12
                    || ((!a.elements.is_canonical_ready() || !b.elements.is_canonical_ready())
                        && rem <= 64)
                {
                    let a_tail = &ar[prefix..];
                    let b_tail = &br[prefix..];
                    return a_tail.iter().all(|av| {
                        let ah = fast_hash(av);
                        b_tail
                            .iter()
                            .any(|bv| fast_hash(bv) == ah && equal_value(av, bv))
                    });
                }
            }
            let ord_a = crate::canonical_slice_for(a);
            let ord_b = crate::canonical_slice_for(b);
            (0..len).all(|i| {
                let av = &a.elements.raw[ord_a.as_deref().map_or(i, |o| o[i])];
                let bv = &b.elements.raw[ord_b.as_deref().map_or(i, |o| o[i])];
                equal_value(av, bv)
            })
        }
        _ => SetKey::explicit(a).compare(SetKey::explicit(b)).is_eq(),
    }
}

fn equal_map_data(a: &MapData, b: &MapData) -> bool {
    if Arc::ptr_eq(&a.domain, &b.domain) {
        return a
            .values
            .iter()
            .zip(b.values.iter())
            .all(|(av, bv)| equal_value(av, bv));
    }
    let len = a.values.len();
    len == b.values.len()
        && (0..len).all(|i| {
            let (ak, av) = a.canonical_at(i);
            let (bk, bv) = b.canonical_at(i);
            equal_value(ak, bk) && equal_value(av, bv)
        })
}

fn compare_map_data(a: &MapData, b: &MapData) -> Ordering {
    if Arc::ptr_eq(&a.domain, &b.domain) {
        return match &a.domain.canonical {
            None => compare_slices(&a.values, &b.values),
            Some(order) => {
                for &raw_idx in order.iter() {
                    let val_cmp = compare(&a.values[raw_idx], &b.values[raw_idx]);
                    if !val_cmp.is_eq() {
                        return val_cmp;
                    }
                }
                Ordering::Equal
            }
        };
    }
    let len = a.values.len();
    len.cmp(&b.values.len()).then_with(|| {
        for i in 0..len {
            let (ak, av) = a.canonical_at(i);
            let (bk, bv) = b.canonical_at(i);
            let key_cmp = if ak.ptr_eq(bk) {
                Ordering::Equal
            } else {
                compare(ak, bk)
            };
            if !key_cmp.is_eq() {
                return key_cmp;
            }
            let val_cmp = compare(av, bv);
            if !val_cmp.is_eq() {
                return val_cmp;
            }
        }
        Ordering::Equal
    })
}

enum SetKey<'a> {
    Range(IntRange),
    Items(&'a Indexed<Value>),
}

impl<'a> SetKey<'a> {
    fn explicit(set: &'a SetData) -> Self {
        set.key_range
            .map_or(Self::Items(&set.elements), Self::Range)
    }

    fn compare(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Range(a), Self::Range(b)) => range_key(a).cmp(&range_key(b)),
            (Self::Range(_), Self::Items(_)) => Ordering::Less,
            (Self::Items(_), Self::Range(_)) => Ordering::Greater,
            (Self::Items(a), Self::Items(b)) => {
                a.canonical_len().cmp(&b.canonical_len()).then_with(|| {
                    let ord_a = a.canonical_order_cow();
                    let ord_b = b.canonical_order_cow();
                    (0..a.canonical_len())
                        .map(|i| {
                            let av = &a.raw[ord_a.as_deref().map_or(i, |o| o[i])];
                            let bv = &b.raw[ord_b.as_deref().map_or(i, |o| o[i])];
                            compare(av, bv)
                        })
                        .find(|cmp| !cmp.is_eq())
                        .unwrap_or(Ordering::Equal)
                })
            }
        }
    }
}

pub(crate) fn range_key(range: IntRange) -> (u64, i32) {
    (range.len(), if range.is_empty() { 0 } else { range.low })
}

pub(super) fn contiguous_range(elements: &Indexed<Value>) -> Option<IntRange> {
    let len = elements.canonical_len();
    if len == 0 {
        return Some(IntRange::EMPTY);
    }
    if !matches!(elements.raw[0].0, Repr::Int(_)) {
        return None;
    }
    let ord = elements.canonical_order_cow();
    let low = elements.raw[ord.as_deref().map_or(0, |o| o[0])].as_int()?;
    let high = elements.raw[ord.as_deref().map_or(len - 1, |o| o[len - 1])].as_int()?;
    // Integers occupy a contiguous part of the key order, and the input here
    // is already sorted and unique. The endpoints and length suffice.
    let range = IntRange { low, high };
    (range.len() == len as u64).then_some(range)
}

/// Check whether a known-unique raw slice forms a contiguous integer range,
/// returning `None` in O(1) for non-integer sets without forcing canonical sort.
#[inline]
pub(super) fn contiguous_range_unique_raw(raw: &[Value]) -> Option<IntRange> {
    let Some(first) = raw.first() else {
        return Some(IntRange::EMPTY);
    };
    let mut low = first.as_int()?;
    let mut high = low;
    for elem in &raw[1..] {
        let n = elem.as_int()?;
        low = low.min(n);
        high = high.max(n);
    }
    let range = IntRange { low, high };
    (range.len() == u64::try_from(raw.len()).unwrap_or(u64::MAX)).then_some(range)
}

/// O(1) for non-int sets and range-extension cases; falls back to O(N) min/max
/// scan only when inserting an int into a non-contiguous all-int set.
#[inline]
pub(super) fn inserted_key_range(
    old_range: Option<IntRange>,
    old_raw: &[Value],
    item: &Value,
) -> Option<IntRange> {
    let n = item.as_int()?;
    if let Some(range) = old_range {
        if range.is_empty() {
            return Some(IntRange { low: n, high: n });
        }
        if n.checked_add(1) == Some(range.low) {
            return Some(IntRange {
                low: n,
                high: range.high,
            });
        }
        if range.high.checked_add(1) == Some(n) {
            return Some(IntRange {
                low: range.low,
                high: n,
            });
        }
        return None;
    }
    if old_raw.is_empty() || !matches!(old_raw[0].0, Repr::Int(_)) {
        return None;
    }
    let mut low = n;
    let mut high = n;
    for elem in old_raw {
        let v = elem.as_int()?;
        low = low.min(v);
        high = high.max(v);
    }
    let range = IntRange { low, high };
    (range.len() == u64::try_from(old_raw.len() + 1).unwrap_or(u64::MAX)).then_some(range)
}

/// O(1) for non-int sets and endpoint removals.
#[inline]
pub(super) fn removed_key_range(
    old_range: Option<IntRange>,
    new_raw: &[Value],
    removed: &Value,
) -> Option<IntRange> {
    if new_raw.is_empty() {
        return Some(IntRange::EMPTY);
    }
    if let Some(range) = old_range {
        let n = removed.as_int()?;
        if n == range.low {
            return Some(IntRange {
                low: range.low + 1,
                high: range.high,
            });
        }
        if n == range.high {
            return Some(IntRange {
                low: range.low,
                high: range.high - 1,
            });
        }
        return None;
    }
    contiguous_range_unique_raw(new_raw)
}
