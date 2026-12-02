use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::{self, ThreadId};

use crate::{FastHashMap, IntRange, Map, SetData, Value, ValueError};

mod compare;
pub(crate) use compare::{RECORD_ORDER_CACHE_MASK, RecordOrderCacheSlot};
pub(crate) mod record;
pub(crate) mod set_index;

const FAST_RECORD_LIMIT: usize = 64;
static NEXT_TEXT_ORDER_ID: AtomicU64 = AtomicU64::new(1);

/// A model's TLC `UniqueString` order. Strings, record names, and model
/// value names all use the same table.
#[derive(Clone, Debug)]
pub struct TextOrder {
    pub(super) id: u64,
    pub(super) ranks: Arc<FastHashMap<Arc<str>, i32>>,
    runtime: Option<Arc<RuntimeStrings>>,
}

impl Default for TextOrder {
    fn default() -> Self {
        Self {
            id: NEXT_TEXT_ORDER_ID.fetch_add(1, AtomicOrdering::Relaxed),
            ranks: Arc::default(),
            runtime: None,
        }
    }
}

#[derive(Debug)]
struct RuntimeStrings {
    owner: ThreadId,
    ranks: RwLock<FastHashMap<Arc<str>, i32>>,
}

impl TextOrder {
    /// Registers names in order of first interning. Repetitions keep their
    /// original position.
    ///
    /// # Panics
    ///
    /// Panics if the iterator yields a name after all positive `i32` ranks
    /// have been allocated.
    pub fn from_interned<S: Into<Arc<str>>>(names: impl IntoIterator<Item = S>) -> Self {
        let mut order = Self::default();
        for name in names {
            order.intern(name);
        }
        order
    }

    /// Registers a name at the end of the order if it has no rank yet.
    ///
    /// # Panics
    ///
    /// Panics if called after [`TextOrder::start_runtime`] or after all
    /// positive `i32` ranks have been allocated.
    pub fn intern(&mut self, name: impl Into<Arc<str>>) {
        assert!(self.runtime.is_none(), "the startup token prefix is sealed");
        let allocated = i32::try_from(self.ranks.len()).unwrap_or(i32::MAX);
        assert!(allocated < i32::MAX, "TLC intern token overflow");
        let next = allocated + 1;
        let ranks = Arc::make_mut(&mut self.ranks);
        let before = ranks.len();
        ranks.entry(name.into()).or_insert(next);
        if ranks.len() != before {
            self.id = NEXT_TEXT_ORDER_ID.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    /// Seal the startup prefix and allow new strings from this thread's
    /// evaluator. Clones made after startup share the same append-only order.
    ///
    /// # Panics
    ///
    /// Panics if runtime registration has already started.
    pub fn start_runtime(&mut self) {
        assert!(self.runtime.is_none(), "runtime order already started");
        self.id = NEXT_TEXT_ORDER_ID.fetch_add(1, AtomicOrdering::Relaxed);
        self.runtime = Some(Arc::new(RuntimeStrings {
            owner: thread::current().id(),
            ranks: RwLock::default(),
        }));
    }

    /// Returns the startup or runtime token rank for a spelling, or `None` if
    /// the spelling is absent.
    #[must_use]
    pub fn token(&self, name: &str) -> Option<i32> {
        self.ranks.get(name).copied().or_else(|| {
            self.runtime
                .as_ref()?
                .ranks
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .get(name)
                .copied()
        })
    }

    #[inline]
    pub(super) fn token_cached(&self, data: &Arc<crate::TextData>) -> Option<i32> {
        let canon_id = data.canon_id();
        if canon_id == 0 {
            return self.token(&data.text);
        }
        let order_id = self.id;
        let mask_u64 = u64::try_from(crate::worker_caches::TEXT_TOKEN_CACHE_MASK).unwrap_or(0);
        let slot_idx = usize::try_from((u64::from(canon_id) ^ order_id) & mask_u64).unwrap_or(0);
        let hit = crate::worker_caches::with(|caches| {
            let slots = caches.text_token_cache.borrow();
            let entry = slots.get(slot_idx)?.as_ref()?;
            (entry.order_id == order_id && entry.canon_id == canon_id).then_some(entry.token)
        });
        if hit.is_some() {
            return hit;
        }
        let token = self.token(&data.text)?;
        let _evicted = crate::worker_caches::with(|caches| {
            let mut slots = caches.text_token_cache.borrow_mut();
            if slots.is_empty() {
                slots.resize_with(crate::worker_caches::TEXT_TOKEN_CACHE_MASK + 1, || None);
            }
            slots[slot_idx].replace(crate::worker_caches::TextTokenCacheSlot {
                order_id,
                canon_id,
                token,
            })
        });
        Some(token)
    }

    fn intern_runtime(&self, name: &Arc<str>) -> Result<(), ValueError> {
        let Some(runtime) = &self.runtime else {
            return Ok(());
        };
        if self.ranks.contains_key(name) {
            return Ok(());
        }
        // Speculative evaluation must never get to decide first allocation.
        if runtime.owner != thread::current().id() {
            return if runtime
                .ranks
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .contains_key(name)
            {
                Ok(())
            } else {
                Err(ValueError::UnorderedRuntimeString)
            };
        }
        // Each write appends a single checked rank, so a poisoned guard still
        // contains the established order.
        let mut ranks = runtime
            .ranks
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if !ranks.contains_key(name) {
            let token = next_token(self.ranks.len(), ranks.len())?;
            ranks.insert(Arc::clone(name), token);
        }
        Ok(())
    }
}

fn next_token(startup_len: usize, runtime_len: usize) -> Result<i32, ValueError> {
    let allocated = u64::try_from(startup_len)
        .unwrap_or(u64::MAX)
        .saturating_add(u64::try_from(runtime_len).unwrap_or(u64::MAX));
    let requested = allocated.saturating_add(1);
    i32::try_from(requested).map_err(|_| ValueError::SizeOverflow { len: requested })
}

/// Selects between the retained set representation and native enumeration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Enumeration {
    /// Inspect stored entries, including any repeats from construction.
    Stored,
    /// TLC's bounded `CHOOSE` order, including normalization of explicit sets.
    Normalized,
    /// TLC's binding order for the exact-size traversal. Use
    /// [`Native::enumerate_bindings`] for short-circuit binding evaluation.
    Bindings,
}

/// Fallible TLC value operations with an explicit text ordering policy.
#[derive(Clone, Copy, Debug)]
pub struct Native<'a> {
    text_order: Option<&'a TextOrder>,
    observed_sets: Option<&'a ObservedSets>,
}

// Hold a reference to every observed set so its storage ID remains unique
// even after a candidate image has lost the representative comparison.
pub(super) type ObservedSets = Mutex<BTreeMap<usize, Arc<SetData>>>;

impl Native<'static> {
    /// Deterministic lexical UTF-16 order for contexts without TLC tokens.
    /// Use [`Native::interned`] for the pinned TLC enumeration order.
    #[must_use]
    pub const fn utf16() -> Self {
        Self {
            text_order: None,
            observed_sets: None,
        }
    }
}

impl<'a> Native<'a> {
    /// Uses ranks from the supplied TLC text order.
    #[must_use]
    pub const fn interned(order: &'a TextOrder) -> Self {
        Self {
            text_order: Some(order),
            observed_sets: None,
        }
    }

    /// Returns the unique identity of the active [`TextOrder`], or `0` for UTF-16 order.
    #[must_use]
    pub fn text_order_id(self) -> u64 {
        self.text_order.map_or(0, |order| order.id)
    }

    /// Construct a string, registering its spelling at the point of evaluation
    /// when runtime ordering is active.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::UnorderedRuntimeString`] when speculative
    /// evaluation tries to allocate a spelling without a confirmed token, or
    /// [`ValueError::SizeOverflow`] when the next runtime token rank exceeds
    /// TLC's signed 32-bit limit.
    pub fn runtime_string(self, text: impl Into<Arc<str>>) -> Result<Value, ValueError> {
        let text = text.into();
        if let Some(order) = self.text_order {
            order.intern_runtime(&text)?;
        }
        Ok(Value::string(text))
    }

    pub(super) const fn observe_normalized_sets<'s>(self, sets: &'s ObservedSets) -> Native<'s>
    where
        'a: 's,
    {
        Native {
            text_order: self.text_order,
            observed_sets: Some(sets),
        }
    }
}

/// Zero-clone element ordering for a concrete finite set in exact
/// [`Enumeration::Bindings`] order.
#[derive(Debug)]
pub enum SetBindingOrder<'v> {
    /// Inclusive integer interval `low..=high` (empty when `high < low`).
    Interval {
        /// Inclusive lower bound.
        low: i32,
        /// Inclusive upper bound.
        high: i32,
    },
    /// Explicit set elements already stored in exact binding order.
    Identity(&'v [Value]),
    /// Explicit set elements indexed by an order permutation.
    Indexed {
        /// Underlying stored elements.
        raw: &'v [Value],
        /// Index permutation into `raw` in exact binding order.
        order: Cow<'v, [usize]>,
    },
}

impl<'v> SetBindingOrder<'v> {
    /// Number of elements yielded by this set ordering.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Interval { low, high } => {
                if high < low {
                    0
                } else {
                    usize::try_from(u64::from(high.abs_diff(*low)) + 1).unwrap_or(0)
                }
            }
            Self::Identity(raw) => raw.len(),
            Self::Indexed { order, .. } => order.len(),
        }
    }

    /// Whether this set ordering contains no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the `index`-th element when backed by an explicit set.
    #[must_use]
    pub fn get_ref(&self, index: usize) -> Option<&'v Value> {
        match self {
            Self::Interval { .. } => None,
            Self::Identity(raw) => raw.get(index),
            Self::Indexed { raw, order } => order.get(index).and_then(|&pos| raw.get(pos)),
        }
    }
}

#[derive(Debug)]
pub(super) enum IndexOrder<'a> {
    Borrowed(&'a [usize]),
    Shared(Arc<[usize]>),
    Owned(Vec<usize>),
}

impl<'a> IndexOrder<'a> {
    #[inline]
    pub(super) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Borrowed(s) => s,
            Self::Shared(s) => s,
            Self::Owned(v) => v,
        }
    }

    pub(super) fn into_cow(self) -> Cow<'a, [usize]> {
        match self {
            Self::Borrowed(s) => Cow::Borrowed(s),
            Self::Shared(s) => Cow::Owned(s.to_vec()),
            Self::Owned(v) => Cow::Owned(v),
        }
    }
}

#[derive(Debug)]
pub(super) struct Indices<'a> {
    len: usize,
    order: Option<IndexOrder<'a>>,
}

impl<'a> Indices<'a> {
    const fn identity(len: usize) -> Self {
        Self { len, order: None }
    }

    const fn owned(order: Vec<usize>) -> Self {
        Self {
            len: order.len(),
            order: Some(IndexOrder::Owned(order)),
        }
    }

    fn shared(order: Arc<[usize]>) -> Self {
        Self {
            len: order.len(),
            order: Some(IndexOrder::Shared(order)),
        }
    }

    fn canonical_set(set: &'a Arc<SetData>) -> Self {
        let order = match &set.elements.canonical {
            crate::CanonicalState::Identity => None,
            crate::CanonicalState::Sorted(arc) => Some(IndexOrder::Borrowed(arc.as_ref())),
            crate::CanonicalState::LazyUnique => {
                crate::canonical_arc_for(set).map(IndexOrder::Shared)
            }
        };
        Self {
            len: set.elements.canonical_len(),
            order,
        }
    }

    pub(super) fn from_canonical_slice(len: usize, canonical: Option<&'a [usize]>) -> Self {
        Self {
            len: canonical.map_or(len, <[usize]>::len),
            order: canonical.map(IndexOrder::Borrowed),
        }
    }

    fn at(&self, index: usize) -> usize {
        self.order
            .as_ref()
            .map_or(index, |order| order.as_slice()[index])
    }

    pub(super) fn positions(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        (0..self.len).map(|index| self.at(index))
    }

    pub(super) fn is_identity(&self, len: usize) -> bool {
        self.len == len
            && self
                .order
                .as_ref()
                .is_none_or(|order| order.as_slice().iter().copied().eq(0..len))
    }
}

#[derive(Debug)]
enum SetView<'a> {
    Explicit(&'a [Value], Indices<'a>),
    Range(IntRange, usize),
}

impl SetView<'_> {
    const fn len(&self) -> usize {
        match self {
            Self::Explicit(_, indices) => indices.len,
            Self::Range(_, len) => *len,
        }
    }

    fn at(&self, index: usize) -> Cow<'_, Value> {
        match self {
            Self::Explicit(values, indices) => Cow::Borrowed(&values[indices.at(index)]),
            Self::Range(range, _) => Cow::Owned(range.at(index)),
        }
    }
}

/// Exact-size traversal of a set in the requested native or stored order.
#[derive(Debug)]
pub struct SetElements<'a> {
    view: SetView<'a>,
    indices: Range<usize>,
}

impl Iterator for SetElements<'_> {
    type Item = Value;

    fn next(&mut self) -> Option<Value> {
        self.indices
            .next()
            .map(|index| self.view.at(index).into_owned())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}

impl ExactSizeIterator for SetElements<'_> {}

enum BindingSource<'a> {
    Interval { next: i32, high: i32 },
    Explicit(SetElements<'a>),
}

pub(super) struct MapView<'a> {
    map: Map<'a>,
    indices: Indices<'a>,
}

impl<'a> MapView<'a> {
    pub(super) const fn len(&self) -> usize {
        self.indices.len
    }

    pub(super) fn at(&self, index: usize) -> (Cow<'a, Value>, &'a Value) {
        self.map.at(self.indices.at(index), false)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tuple_fast_tests {
    use std::cmp::Ordering::{Equal, Greater, Less};

    use super::{Native, TextOrder, Value, ValueError};

    fn ok<T>(result: Result<T, ValueError>) -> T {
        match result {
            Ok(value) => value,
            Err(err) => panic!("unexpected value error: {err:?}"),
        }
    }

    #[test]
    fn duplicate_text_set_preserves_collapsed_len_across_norm_cache_hits() {
        let order = TextOrder::from_interned(["a", "b"]);
        let native = Native::interned(&order);
        let dup_strings = Value::set([Value::string("a"), Value::string("a"), Value::string("a")]);
        let dup_models = Value::set([Value::model("b"), Value::model("b"), Value::model("b")]);
        for set in [&dup_strings, &dup_models] {
            let first: Vec<_> = ok(native.enumerate(set, super::Enumeration::Normalized)).collect();
            let second: Vec<_> =
                ok(native.enumerate(set, super::Enumeration::Normalized)).collect();
            assert_eq!(first.len(), 1);
            assert_eq!(second.len(), 1);
        }
    }

    #[test]
    fn tuple_relate_matches_tlc_equality_and_ordering() {
        let order = TextOrder::from_interned(["b", "a"]);
        let native = Native::interned(&order);

        let t1 = ok(Value::tuple([
            Value::int(1),
            Value::string("b"),
            Value::bool(false),
        ]));
        let t2 = ok(Value::tuple([
            Value::int(1),
            Value::string("a"),
            Value::bool(false),
        ]));
        let short = ok(Value::tuple([Value::string("incomparable")]));

        assert!(ok(native.eq(&t1, &t1)));
        assert_eq!(ok(native.compare(&t1, &t1)), Equal);
        assert!(!ok(native.eq(&t1, &t2)));
        // Under interned order "b" (rank 1) < "a" (rank 2).
        assert_eq!(ok(native.compare(&t1, &t2)), Less);
        assert_eq!(ok(native.compare(&t2, &t1)), Greater);
        // Length mismatch decides immediately without comparing elements.
        assert!(!ok(native.eq(&t1, &short)));
        assert_eq!(ok(native.compare(&short, &t1)), Less);

        // Self-equality on a tuple containing an incomparable unnormalized set must still error.
        let bad_set = Value::set([Value::int(1), Value::string("x")]);
        let bad_tuple = ok(Value::tuple([bad_set]));
        assert!(matches!(
            native.eq(&bad_tuple, &bad_tuple),
            Err(ValueError::Incompatible { .. })
        ));
    }

    #[test]
    fn uniform_tuple_function_lookup_hits_misses_and_caches() {
        let native = Native::utf16();
        let k0 = ok(Value::tuple([
            Value::int(2),
            Value::string("g1"),
            Value::bool(true),
        ]));
        let k1 = ok(Value::tuple([
            Value::int(1),
            Value::string("g2"),
            Value::bool(false),
        ]));
        let k2 = ok(Value::tuple([
            Value::int(1),
            Value::string("g1"),
            Value::bool(true),
        ]));
        let k3 = ok(Value::tuple([
            Value::int(2),
            Value::string("g2"),
            Value::bool(false),
        ]));
        let k4 = ok(Value::tuple([
            Value::int(3),
            Value::string("g1"),
            Value::bool(true),
        ]));

        // Deliberately unsorted so `canonical` is `Some(...)`.
        let func = ok(Value::function([
            (k0.clone(), Value::int(10)),
            (k1, Value::int(20)),
            (k2.clone(), Value::int(30)),
            (k3, Value::int(40)),
            (k4.clone(), Value::int(50)),
        ]));

        // Run twice to exercise both cache-miss classification and cache-hit fast path.
        for _ in 0..2 {
            assert_eq!(
                ok(native.select(&func, &k0)).and_then(Value::as_int),
                Some(10)
            );
            assert_eq!(
                ok(native.find_entry(&func, &k2)).map(|(pos, v)| (pos, v.as_int())),
                Some((2, Some(30)))
            );
            assert_eq!(
                ok(native.find_entry(&func, &k4)).map(|(pos, v)| (pos, v.as_int())),
                Some((4, Some(50)))
            );
            let missing = ok(Value::tuple([
                Value::int(2),
                Value::string("g1"),
                Value::bool(false),
            ]));
            assert!(ok(native.select(&func, &missing)).is_none());
            assert!(ok(native.find_entry(&func, &missing)).is_none());

            // Different arity is a valid miss (no error).
            let diff_arity = ok(Value::tuple([Value::int(1), Value::string("g1")]));
            assert!(ok(native.select(&func, &diff_arity)).is_none());

            // Wrong element kind at position 1 must error just like linear scan.
            let wrong_kind = ok(Value::tuple([
                Value::int(1),
                Value::int(99),
                Value::bool(true),
            ]));
            assert!(matches!(
                native.select(&func, &wrong_kind),
                Err(ValueError::Incompatible { .. })
            ));
        }
    }

    #[test]
    fn non_uniform_tuple_domain_preserves_tlc_incomparable_errors() {
        let native = Native::utf16();
        // `<<1, "a">>` sits between `<<1, 1>>` and `<<2, 2>>` in key order and
        // precedes `<<1, 1>>` in raw storage order.
        let func = ok(Value::function([
            (
                ok(Value::tuple([Value::int(1), Value::string("a")])),
                Value::int(1),
            ),
            (
                ok(Value::tuple([Value::int(1), Value::int(1)])),
                Value::int(2),
            ),
            (
                ok(Value::tuple([Value::int(2), Value::int(1)])),
                Value::int(3),
            ),
            (
                ok(Value::tuple([Value::int(2), Value::int(2)])),
                Value::int(4),
            ),
        ]));

        let probe_miss = ok(Value::tuple([Value::int(1), Value::int(2)]));
        assert!(matches!(
            native.select(&func, &probe_miss),
            Err(ValueError::Incompatible { .. })
        ));

        let probe_hit_after_bad = ok(Value::tuple([Value::int(1), Value::int(1)]));
        assert!(matches!(
            native.select(&func, &probe_hit_after_bad),
            Err(ValueError::Incompatible { .. })
        ));

        // Untyped model value in a tuple element falls back to linear scan cleanly.
        let model_probe = ok(Value::tuple([Value::int(2), Value::model("m")]));
        assert!(ok(native.select(&func, &model_probe)).is_none());
    }

    #[test]
    fn uniform_untyped_model_tuple_lookup_hits_misses_and_caches() {
        let native = Native::utf16();
        let u0 = ok(Value::tuple([
            Value::model("j2"),
            Value::int(1),
            Value::string("k1"),
        ]));
        let u1 = ok(Value::tuple([
            Value::model("j1"),
            Value::int(2),
            Value::string("k2"),
        ]));
        let u2 = ok(Value::tuple([
            Value::model("j1"),
            Value::int(1),
            Value::string("k1"),
        ]));
        let u3 = ok(Value::tuple([
            Value::model("j2"),
            Value::int(2),
            Value::string("k2"),
        ]));
        let untyped_func = ok(Value::function([
            (u0.clone(), Value::int(10)),
            (u1, Value::int(20)),
            (u2.clone(), Value::int(30)),
            (u3, Value::int(40)),
        ]));
        for _ in 0..2 {
            assert_eq!(
                ok(native.select(&untyped_func, &u0)).and_then(Value::as_int),
                Some(10)
            );
            assert_eq!(
                ok(native.find_entry(&untyped_func, &u2)).map(|(pos, v)| (pos, v.as_int())),
                Some((2, Some(30)))
            );
            let miss = ok(Value::tuple([
                Value::model("j3"),
                Value::int(1),
                Value::string("k1"),
            ]));
            assert!(ok(native.select(&untyped_func, &miss)).is_none());
        }
    }

    #[test]
    fn uniform_typed_model_lookup_preserves_model_type_mismatch() {
        let native = Native::utf16();
        // Typed model tuples: same ModelType hits/misses via binary search; different ModelType errors.
        let typed_func = ok(Value::function([
            (
                ok(Value::tuple([Value::model("a_2"), Value::int(1)])),
                Value::int(1),
            ),
            (
                ok(Value::tuple([Value::model("a_1"), Value::int(1)])),
                Value::int(2),
            ),
            (
                ok(Value::tuple([Value::model("a_3"), Value::int(1)])),
                Value::int(3),
            ),
            (
                ok(Value::tuple([Value::model("a_4"), Value::int(1)])),
                Value::int(4),
            ),
        ]));
        assert_eq!(
            ok(native.select(
                &typed_func,
                &ok(Value::tuple([Value::model("a_3"), Value::int(1)])),
            ))
            .and_then(Value::as_int),
            Some(3)
        );
        assert!(
            ok(native.select(
                &typed_func,
                &ok(Value::tuple([Value::model("a_9"), Value::int(1)])),
            ))
            .is_none()
        );
        assert!(
            ok(native.select(
                &typed_func,
                &ok(Value::tuple([Value::model("plain"), Value::int(1)])),
            ))
            .is_none()
        );
        assert!(matches!(
            native.select(
                &typed_func,
                &ok(Value::tuple([Value::model("b_1"), Value::int(1)])),
            ),
            Err(ValueError::ModelTypeMismatch { .. })
        ));

        let atom_func = ok(Value::function([
            (Value::model("a_1"), Value::int(1)),
            (Value::model("a_2"), Value::int(2)),
            (Value::model("a_3"), Value::int(3)),
            (Value::model("a_4"), Value::int(4)),
        ]));
        assert_eq!(
            ok(native.select(&atom_func, &Value::model("a_2"))).and_then(Value::as_int),
            Some(2)
        );
        assert!(ok(native.select(&atom_func, &Value::model("plain"))).is_none());
        assert!(matches!(
            native.select(&atom_func, &Value::model("b_1")),
            Err(ValueError::ModelTypeMismatch { .. })
        ));
    }

    #[test]
    fn large_records_find_field_relate_and_rebuild_match_tlc() {
        let names: Vec<String> = (0..27).map(|i| format!("f{i:02}")).collect();
        let mut order = TextOrder::default();
        for name in names.iter().rev() {
            order.intern(name.as_str());
        }
        let native = Native::interned(&order);
        let rec1 = ok(Value::record(names.iter().enumerate().map(|(i, n)| {
            (n.as_str(), Value::int(i32::try_from(i).unwrap_or(0)))
        })));
        let rec2 = ok(Value::record(names.iter().enumerate().map(|(i, n)| {
            (n.as_str(), Value::int(i32::try_from(i).unwrap_or(0)))
        })));
        assert!(ok(native.eq(&rec1, &rec2)));
        assert_eq!(ok(native.compare(&rec1, &rec2)), Equal);
        for (i, n) in names.iter().enumerate() {
            let found = ok(native.find_field(&rec1, n));
            assert_eq!(
                found.map(|(pos, v)| (pos, v.as_int())),
                Some((i, Some(i32::try_from(i).unwrap_or(0))))
            );
            let entry = ok(native.find_entry(&rec1, &Value::string(n)));
            assert_eq!(
                entry.map(|(pos, v)| (pos, v.as_int())),
                Some((i, Some(i32::try_from(i).unwrap_or(0))))
            );
        }
        assert!(ok(native.find_field(&rec1, "missing")).is_none());

        // No-op update returns None.
        assert!(
            native
                .record_values_with_update(&rec1, 5, Value::int(5))
                .is_none()
        );
        // Real update + rebuild preserves equality/ordering semantics.
        let Some(vals) = native.record_values_with_update(&rec1, 5, Value::int(99)) else {
            panic!("expected updated values");
        };
        let rec3 = native.rebuild_record_with_values(&rec1, vals);
        assert!(!ok(native.eq(&rec1, &rec3)));
        assert_eq!(ok(native.compare(&rec1, &rec3)), Less);
        assert_eq!(ok(native.compare(&rec3, &rec1)), Greater);
        assert_eq!(ok(native.field(&rec3, "f05")).as_int(), Some(99));
    }

    #[test]
    fn record_order_cache_respects_text_order_ids_lengths_and_missing_tokens() {
        let mut o1 = TextOrder::default();
        for name in ["z", "a", "m", "x"] {
            o1.intern(name);
        }
        let mut o2 = TextOrder::default();
        for name in ["a", "z", "m", "x"] {
            o2.intern(name);
        }
        let n1 = Native::interned(&o1);
        let n2 = Native::interned(&o2);

        let r_az_1 = ok(Value::record([("a", Value::int(1)), ("z", Value::int(2))]));
        let r_az_2 = ok(Value::record([("a", Value::int(2)), ("z", Value::int(1))]));
        let r_am = ok(Value::record([("a", Value::int(1)), ("m", Value::int(2))]));
        let r_short = ok(Value::record([("x", Value::int(9))]));
        let r_unreg = ok(Value::record([("unregistered", Value::int(1))]));

        // Under o1 ("z" < "a"), r_az_1 (z=2) > r_az_2 (z=1); under o2 ("a" < "z"), r_az_1 (a=1) < r_az_2 (a=2).
        assert_eq!(ok(n1.compare(&r_az_1, &r_az_2)), Greater);
        assert_eq!(ok(n1.compare(&r_az_1, &r_az_2)), Greater); // cache hit
        assert_eq!(ok(n2.compare(&r_az_1, &r_az_2)), Less); // different TextOrder id!
        assert_eq!(ok(n1.compare(&r_az_1, &r_am)), Less); // z < m under o1
        assert_eq!(ok(n2.compare(&r_az_1, &r_am)), Less); // a == a, z < m under o2
        assert_eq!(ok(n1.compare(&r_short, &r_az_1)), Less); // len 1 < len 2
        assert_eq!(
            n1.compare(&r_short, &r_unreg),
            Err(ValueError::MissingTextOrder)
        );
        // Singleton shared-key records must not require a TextOrder token.
        let r_unreg_2 = ok(Value::record([("unregistered", Value::int(2))]));
        assert_eq!(ok(n1.compare(&r_unreg, &r_unreg_2)), Less);
        // Independent start_runtime() calls on cloned TextOrders get distinct cache ids.
        let base = TextOrder::default();
        let (mut rt1, mut rt2) = (base.clone(), base);
        rt1.start_runtime();
        rt2.start_runtime();
        ok(rt1.intern_runtime(&std::sync::Arc::from("a")));
        ok(rt1.intern_runtime(&std::sync::Arc::from("z")));
        ok(rt2.intern_runtime(&std::sync::Arc::from("z")));
        ok(rt2.intern_runtime(&std::sync::Arc::from("a")));
        assert_eq!(ok(Native::interned(&rt1).compare(&r_az_1, &r_az_2)), Less);
        assert_eq!(
            ok(Native::interned(&rt2).compare(&r_az_1, &r_az_2)),
            Greater
        );
        crate::clear_worker_caches();
        assert_eq!(ok(n1.compare(&r_az_1, &r_az_2)), Greater);
    }
}
