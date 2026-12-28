//! Finds states whose native symmetry reduction can fail.
//!
//! TLC picks a representative by comparing the images of a state with one
//! another, and that comparison fails when it reaches two values of different
//! types, such as `0` and `"a"`. The fast reductions never make those
//! comparisons, so they ask here first. The answer comes in two steps:
//!
//! 1. [`TypeSchemes`] merges the types of every value the worker has seen into
//!    one scheme per slot. While each position has a single type, no comparison
//!    can fail. This is the only step for most specifications.
//! 2. Once some position has seen two types, [`may_fail`] looks for two parts of
//!    the state itself that the native order could compare and reject.
//!
//! Both steps may report a state whose reduction would succeed. Neither misses
//! one that would fail, so a reported state is settled by the native loop.

use std::cmp::Ordering;

use crate::worker_caches::with;
use crate::{Map, MapData, ModelType, Native, Repr, SetData, Value};

use super::group::OrbitInfo;
use super::{NESTING_LIMIT, SymmetryError, SymmetryGroup, storage_id};

const SEEN_SLOTS: usize = 1024;
/// Set element pairs compared before giving up on a precise answer.
const PAIR_LIMIT: usize = 4096;
/// Positions of a sequence with their own scheme. Later ones share the last.
const SEQUENCE_SCHEMES: usize = 8;

const BOOL: u16 = 1 << 0;
const INT: u16 = 1 << 1;
const STRING: u16 = 1 << 2;
const SET: u16 = 1 << 3;
/// A tuple, or a function over integers, which TLC treats alike.
const SEQUENCE: u16 = 1 << 4;
const RECORD: u16 = 1 << 5;
const FUNCTION: u16 = 1 << 6;
const TYPED_MODEL: u16 = 1 << 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChildKey {
    Element,
    Position(usize),
    Field(u64),
    Key,
    Range,
}

#[derive(Default)]
struct Scheme {
    types: u16,
    model_type: Option<ModelType>,
    children: Vec<(ChildKey, usize)>,
}

/// Identity of a compound value: its storage address, and its hash because the
/// address can be reused once the value is dropped.
type Identity = (usize, u64);

/// Per-worker types seen in the slots of one symmetry group.
#[derive(Default)]
pub(crate) struct TypeSchemes {
    group_id: u64,
    text_order_id: u64,
    mixed: bool,
    schemes: Vec<Scheme>,
    /// Root scheme and last compound value of each slot.
    slots: Vec<(usize, Identity)>,
    seen: Vec<(Identity, usize)>,
    /// Compound values already compared with themselves, and the answer.
    self_checked: Vec<(Identity, bool)>,
}

fn identity(value: &Value) -> Option<Identity> {
    storage_id(value).map(|address| (address, crate::fast_hash_value(value)))
}

fn table_slot((address, hash): Identity, scheme: usize) -> usize {
    let mixed = hash ^ (hash >> 32) ^ u64::try_from((address >> 4) ^ scheme).unwrap_or(0);
    usize::try_from(mixed).unwrap_or(usize::MAX) & (SEEN_SLOTS - 1)
}

fn has_integer_keys(entries: &MapData) -> bool {
    let mut keys = entries.domain.keys.iter();
    keys.all(|key| matches!(key.0, Repr::Int(_)))
}

/// The type of a value, or `None` for an untyped model value, which compares
/// with a value of any type.
fn type_bit(value: &Value) -> Option<u16> {
    let bit = match &value.0 {
        Repr::Bool(_) => BOOL,
        Repr::Int(_) => INT,
        Repr::String(_) => STRING,
        Repr::Model(name) if name.model_type == ModelType::Untyped => return None,
        Repr::Model(_) => TYPED_MODEL,
        Repr::Set(_) | Repr::Interval(_) => SET,
        Repr::Tuple(_) | Repr::IntervalFunction(_) => SEQUENCE,
        Repr::Function(entries) if has_integer_keys(entries) => SEQUENCE,
        Repr::Record(_) => RECORD,
        Repr::Function(_) => FUNCTION,
    };
    Some(bit)
}

fn position(index: usize) -> ChildKey {
    ChildKey::Position(index.min(SEQUENCE_SCHEMES))
}

impl TypeSchemes {
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    fn start(&mut self, native: Native<'_>, orbit: &OrbitInfo, slots: usize) {
        self.clear();
        self.group_id = orbit.group_id;
        self.text_order_id = native.text_order_id();
        self.seen = vec![((0, 0), usize::MAX); SEEN_SLOTS];
        let mut groups: Vec<(u16, usize)> = Vec::new();
        for slot in 0..slots {
            let group = orbit.slot_group(slot);
            let known = groups.iter().find(|entry| Some(entry.0) == group);
            let root = known.map_or(self.schemes.len(), |entry| entry.1);
            if known.is_none() {
                self.schemes.push(Scheme::default());
                groups.extend(group.map(|group| (group, root)));
            }
            self.slots.push((root, (0, 0)));
        }
    }

    /// Adds a state and returns whether some position now has two types.
    fn observe(&mut self, native: Native<'_>, ordered: &[&Value], orbit: &OrbitInfo) -> bool {
        if self.group_id != orbit.group_id
            || self.text_order_id != native.text_order_id()
            || self.slots.len() != ordered.len()
        {
            self.start(native, orbit, ordered.len());
        }
        if self.mixed {
            return true;
        }
        for (slot, value) in ordered.iter().enumerate() {
            let id = identity(value);
            // An unmoved scalar is only compared with itself. A compound value
            // is too, but normalizing its sets can still fail.
            if id.is_none() && orbit.slot_group(slot).is_none() {
                continue;
            }
            let (root, last) = self.slots[slot];
            if id == Some(last) {
                continue;
            }
            self.add(root, value, id, NESTING_LIMIT);
            self.slots[slot].1 = id.unwrap_or((0, 0));
        }
        self.mixed
    }

    fn child(&mut self, parent: usize, key: ChildKey) -> usize {
        let known = self.schemes[parent].children.iter();
        if let Some(&(_, child)) = known.clone().find(|entry| entry.0 == key) {
            return child;
        }
        let child = self.schemes.len();
        self.schemes.push(Scheme::default());
        self.schemes[parent].children.push((key, child));
        child
    }

    fn add(&mut self, scheme: usize, value: &Value, id: Option<Identity>, depth: usize) {
        let Some(type_bit) = type_bit(value) else {
            return;
        };
        let known = &mut self.schemes[scheme];
        known.types |= type_bit;
        if let Some(model_type) = value.model_type()
            && *known.model_type.get_or_insert(model_type) != model_type
        {
            self.mixed = true;
        }
        if known.types != type_bit || depth == 0 {
            self.mixed = true;
        }
        if self.mixed {
            return;
        }
        if let Some(id) = id {
            let slot = table_slot(id, scheme);
            if self.seen[slot] == (id, scheme) {
                return;
            }
            self.seen[slot] = (id, scheme);
        }
        self.add_parts(scheme, value, depth - 1);
    }

    fn add_all<'v>(
        &mut self,
        parent: usize,
        key: ChildKey,
        values: impl IntoIterator<Item = &'v Value>,
        depth: usize,
    ) {
        let child = self.child(parent, key);
        for value in values {
            if self.mixed {
                return;
            }
            self.add(child, value, identity(value), depth);
        }
    }

    fn add_parts(&mut self, scheme: usize, value: &Value, depth: usize) {
        match &value.0 {
            Repr::Set(set) => {
                self.add_all(scheme, ChildKey::Element, &set.elements.raw, depth);
            }
            Repr::Interval(_) => {
                let child = self.child(scheme, ChildKey::Element);
                self.add(child, &Value::int(0), None, depth);
            }
            Repr::Tuple(tuple) => {
                for (index, item) in tuple.elements.iter().enumerate() {
                    self.add_all(scheme, position(index), [item], depth);
                }
            }
            Repr::IntervalFunction(function) => {
                let first = usize::try_from(function.domain.low).unwrap_or(0);
                for (offset, item) in function.values.iter().enumerate() {
                    self.add_all(
                        scheme,
                        position(first.saturating_add(offset).wrapping_sub(1)),
                        [item],
                        depth,
                    );
                }
            }
            Repr::Function(entries) if has_integer_keys(entries) => {
                for (key, item) in entries.domain.keys.iter().zip(&entries.values) {
                    let key = key.as_int().and_then(|key| usize::try_from(key).ok());
                    self.add_all(
                        scheme,
                        position(key.unwrap_or(0).wrapping_sub(1)),
                        [item],
                        depth,
                    );
                }
            }
            Repr::Record(entries) => {
                for (name, item) in entries.domain.key_hashes.iter().zip(&entries.values) {
                    self.add_all(scheme, ChildKey::Field(*name), [item], depth);
                }
            }
            Repr::Function(entries) => {
                self.add_all(scheme, ChildKey::Key, &entries.domain.keys, depth);
                self.add_all(scheme, ChildKey::Range, &entries.values, depth);
            }
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Model(_) => {}
        }
    }

    fn known_self_check(&self, id: Identity) -> Option<bool> {
        let entry = self.self_checked.get(table_slot(id, 0))?;
        (entry.0 == id).then_some(entry.1)
    }

    fn store_self_check(&mut self, id: Identity, fails: bool) {
        if self.self_checked.is_empty() {
            self.self_checked = vec![((0, 0), false); SEEN_SLOTS];
        }
        self.self_checked[table_slot(id, 0)] = (id, fails);
    }
}

/// Whether TLC's comparisons between the images of `ordered` could fail.
fn may_fail(native: Native<'_>, ordered: &[&Value], orbit: &OrbitInfo) -> bool {
    if !with(|caches| {
        let mut schemes = caches.type_schemes.borrow_mut();
        schemes.observe(native, ordered, orbit)
    }) {
        return false;
    }
    let images = Images { native, orbit };
    ordered.iter().enumerate().any(|(slot, value)| {
        if let Some(group) = orbit.slot_group(slot) {
            return (slot..ordered.len())
                .filter(|&other| orbit.slot_group(other) == Some(group))
                .any(|other| {
                    images.relate(value, ordered[other], NESTING_LIMIT) == Relation::Fails
                });
        }
        storage_id(value).is_some() && images.self_fails(value)
    })
}

impl SymmetryGroup {
    /// Fails where TLC fails to compare the images of a state. The signature
    /// reductions pick a representative without making those comparisons.
    pub(super) fn check_images_comparable(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
    ) -> Result<(), SymmetryError> {
        if may_fail(native, ordered_values, orbit) {
            self.compare_images(native, ordered_values)?;
        }
        Ok(())
    }

    /// TLC's loop over the images of a state, for the error it may end in. It
    /// keeps nothing, so it has no work budget.
    fn compare_images(&self, native: Native<'_>, ordered: &[&Value]) -> Result<(), SymmetryError> {
        let mut budget = usize::MAX;
        let mut minimum: Vec<Value> = ordered.iter().map(|&value| value.clone()).collect();
        'permutation: for (perm_idx, permutation) in self.permutations.iter().enumerate().skip(1) {
            let mut images = minimum.clone();
            let mut result = Ordering::Equal;
            for step in 0..ordered.len() {
                let slot = self
                    .compare_order
                    .as_ref()
                    .and_then(|order| order.get(step))
                    .copied()
                    .unwrap_or(step);
                let orbit = self.orbit_info.as_ref();
                let value = ordered[orbit.map_or(slot, |orbit| orbit.src_slot(perm_idx, slot))];
                let image = permutation
                    .apply_inner(value, native, &mut budget, NESTING_LIMIT)?
                    .unwrap_or_else(|| value.clone());
                if result.is_eq() {
                    result = native.compare(&image, &minimum[slot])?;
                    if result.is_gt() {
                        continue 'permutation;
                    }
                }
                images[slot] = image;
            }
            if result.is_lt() {
                minimum = images;
            }
        }
        Ok(())
    }
}

/// What a comparison between an image of one value and an image of another does.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Relation {
    /// It always finds a difference, and nothing after it is compared.
    Differs,
    /// It succeeds, and may find the images equal.
    MayEqual,
    /// It may fail.
    Fails,
}

struct Images<'a> {
    native: Native<'a>,
    orbit: &'a OrbitInfo,
}

impl Images<'_> {
    fn self_fails(&self, value: &Value) -> bool {
        let id = identity(value);
        let known = id.and_then(|id| with(|c| c.type_schemes.borrow().known_self_check(id)));
        known.unwrap_or_else(|| {
            let fails = self.relate(value, value, NESTING_LIMIT) == Relation::Fails;
            if let Some(id) = id {
                with(|c| c.type_schemes.borrow_mut().store_self_check(id, fails));
            }
            fails
        })
    }

    fn relate(&self, left: &Value, right: &Value, depth: usize) -> Relation {
        let Some(depth) = depth.checked_sub(1) else {
            return Relation::Fails;
        };
        if !left.has_model_atom() && !right.has_model_atom() {
            let forward = self.native.compare(left, right);
            return match (forward, self.native.compare(right, left)) {
                (Ok(order), Ok(_)) if order.is_eq() => Relation::MayEqual,
                (Ok(_), Ok(_)) => Relation::Differs,
                _ => Relation::Fails,
            };
        }
        match (&left.0, &right.0) {
            (Repr::Model(a), Repr::Model(b)) => {
                if let (ModelType::Typed(x), ModelType::Typed(y)) = (a.model_type, b.model_type)
                    && x != y
                {
                    return Relation::Fails;
                }
                match (self.orbit.lookup_model(a), self.orbit.lookup_model(b)) {
                    (Some(_), Some(_)) => Relation::MayEqual,
                    (None, None) if a.same_text(b) => Relation::MayEqual,
                    _ => Relation::Differs,
                }
            }
            (Repr::Model(name), _) | (_, Repr::Model(name)) => {
                if name.model_type == ModelType::Untyped {
                    Relation::Differs
                } else {
                    Relation::Fails
                }
            }
            (Repr::Set(a), Repr::Set(b)) => self.relate_sets(a, b, depth),
            (Repr::Tuple(a), Repr::Tuple(b)) => {
                self.relate_in_order(a.elements.iter(), b.elements.iter(), depth)
            }
            _ => match (left.map(), right.map()) {
                (Ok(a), Ok(b)) => self.relate_maps(a, b, depth),
                _ => Relation::Fails,
            },
        }
    }

    fn relate_in_order<'v>(
        &self,
        left: impl ExactSizeIterator<Item = &'v Value>,
        right: impl ExactSizeIterator<Item = &'v Value>,
        depth: usize,
    ) -> Relation {
        if left.len() != right.len() {
            return Relation::Differs;
        }
        left.zip(right)
            .map(|(a, b)| self.relate(a, b, depth))
            .find(|relation| *relation != Relation::MayEqual)
            .unwrap_or(Relation::MayEqual)
    }

    /// Images can line up any element of one side with any of the other.
    fn relate_any(&self, left: &[Value], right: &[Value], depth: usize) -> Relation {
        if left.len().saturating_mul(right.len()) > PAIR_LIMIT {
            return Relation::Fails;
        }
        let same = std::ptr::eq(left, right);
        let fails = left.iter().enumerate().any(|(index, a)| {
            right[if same { index } else { 0 }..]
                .iter()
                .any(|b| self.relate(a, b, depth) == Relation::Fails)
        });
        if fails {
            Relation::Fails
        } else {
            Relation::MayEqual
        }
    }

    fn relate_sets(&self, a: &SetData, b: &SetData, depth: usize) -> Relation {
        if a.elements.canonical_len() != b.elements.canonical_len() {
            return Relation::Differs;
        }
        self.relate_any(&a.elements.raw, &b.elements.raw, depth)
    }

    fn relate_maps(&self, a: Map<'_>, b: Map<'_>, depth: usize) -> Relation {
        if a.len() != b.len() {
            return Relation::Differs;
        }
        let moves =
            |map: Map<'_>| matches!(map, Map::Explicit(entries) if entries.domain.has_model_atom());
        if let (Map::Explicit(left), Map::Explicit(right)) = (a, b)
            && (moves(a) || moves(b))
        {
            if self.relate_any(&left.domain.keys, &right.domain.keys, depth) == Relation::Fails {
                return Relation::Fails;
            }
            return self.relate_any(&left.values, &right.values, depth);
        }
        if moves(a) || moves(b) {
            return Relation::Fails;
        }
        // The keys stay put, so both sides keep their native order.
        let (Ok(a), Ok(b)) = (self.native.map_view(a), self.native.map_view(b)) else {
            return Relation::Fails;
        };
        let keys = (0..a.len()).map(|i| self.relate(&a.at(i).0, &b.at(i).0, depth));
        let values = (0..a.len()).map(|i| self.relate(a.at(i).1, b.at(i).1, depth));
        keys.chain(values)
            .find(|relation| *relation != Relation::MayEqual)
            .unwrap_or(Relation::MayEqual)
    }
}
