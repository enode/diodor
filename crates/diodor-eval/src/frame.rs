use std::collections::{BTreeMap, btree_map};
use std::fmt;
use std::iter::Zip;
use std::ops::Index;
use std::slice;
use std::sync::Arc;

use diodor_values::{FastHashMap, Value};

/// A named value frame with map construction and iteration in name order.
/// Relation candidates share their declared names and clone their slots on write.
#[derive(Clone, Default)]
pub struct ValueFrame(Frame);

#[derive(Clone)]
enum Frame {
    Named(BTreeMap<String, Value>),
    Slots {
        schema: Arc<StateSchema>,
        values: Arc<[Option<Value>]>,
        /// Bitmask of slots written by `clone_with_updates`, or `u64::MAX` when unknown.
        dirty_mask: u64,
    },
}

impl Default for Frame {
    fn default() -> Self {
        Self::Named(BTreeMap::new())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct StateSchema {
    names: Vec<String>,
    indices: FastHashMap<String, usize>,
    empty_values: Arc<[Option<Value>]>,
}

impl Default for StateSchema {
    fn default() -> Self {
        Self {
            names: Vec::new(),
            indices: FastHashMap::default(),
            empty_values: Arc::from([]),
        }
    }
}

impl StateSchema {
    pub(crate) fn extend(&mut self, names: impl IntoIterator<Item = String>) {
        self.names.extend(names);
        self.names.sort_unstable();
        self.names.dedup();
        self.indices = self
            .names
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, name)| (name, index))
            .collect();
        self.empty_values = (0..self.names.len()).map(|_| None).collect();
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.indices.contains_key(name)
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) const fn len(&self) -> usize {
        self.names.len()
    }

    pub(crate) fn slot(&self, name: &str) -> Option<usize> {
        self.indices.get(name).copied()
    }

    pub(crate) fn first_missing<'a>(&'a self, frame: &ValueFrame) -> Option<&'a String> {
        if let Frame::Slots { schema, values, .. } = &frame.0
            && std::ptr::eq(self, schema.as_ref())
        {
            return values
                .iter()
                .position(Option::is_none)
                .map(|i| &self.names[i]);
        }
        self.names.iter().find(|name| !frame.contains_key(name))
    }
}

impl ValueFrame {
    /// Create an empty named frame.
    #[must_use]
    pub const fn new() -> Self {
        Self(Frame::Named(BTreeMap::new()))
    }

    /// Find an assigned value by its exact name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Value> {
        match &self.0 {
            Frame::Named(map) => map.get(name),
            Frame::Slots { schema, values, .. } => values[*schema.indices.get(name)?].as_ref(),
        }
    }

    pub(crate) fn has_schema(&self, expected: &StateSchema) -> bool {
        matches!(&self.0, Frame::Slots { schema, .. } if std::ptr::eq(schema.as_ref(), expected))
    }

    /// Whether this frame uses the environment's compact slot schema and has
    /// every declared state variable assigned.
    #[must_use]
    pub fn is_complete_for(&self, environment: &crate::Environment<'_, '_>) -> bool {
        matches!(
            &self.0,
            Frame::Slots { schema, values, .. }
                if Arc::ptr_eq(schema, &environment.variables)
                    && values.len() == environment.variables.len()
                    && values.iter().all(Option::is_some)
        )
    }

    /// Borrow the underlying compact slot slice when this frame uses compact storage.
    #[must_use]
    pub fn compact_slots(&self) -> Option<&[Option<Value>]> {
        match &self.0 {
            Frame::Slots { values, .. } => Some(values),
            Frame::Named(_) => None,
        }
    }

    /// Bitmask of slots written by [`Self::clone_with_updates`] relative to
    /// its parent frame, or `None` when unknown or when the frame has `>= 64` slots.
    #[must_use]
    pub const fn dirty_mask(&self) -> Option<u64> {
        match &self.0 {
            Frame::Slots { dirty_mask, .. } if *dirty_mask != u64::MAX => Some(*dirty_mask),
            _ => None,
        }
    }

    /// Construct a compact state frame sharing this frame's variable schema.
    #[must_use]
    pub fn with_compact_slots(&self, values: impl IntoIterator<Item = Option<Value>>) -> Self {
        match &self.0 {
            Frame::Slots { schema, .. } => Self(Frame::Slots {
                schema: Arc::clone(schema),
                values: values.into_iter().collect(),
                dirty_mask: u64::MAX,
            }),
            Frame::Named(_) => Self::new(),
        }
    }

    /// Construct a compact state frame in `environment`'s variable schema.
    #[must_use]
    pub fn from_env_slots(
        environment: &crate::Environment<'_, '_>,
        values: Vec<Option<Value>>,
    ) -> Self {
        debug_assert_eq!(
            values.len(),
            environment.variables.len(),
            "slot count must match environment variable schema"
        );
        Self(Frame::Slots {
            schema: Arc::clone(&environment.variables),
            values: values.into_boxed_slice().into(),
            dirty_mask: u64::MAX,
        })
    }

    /// Clone a compact state frame into a fresh uniquely-owned slot buffer so
    /// [`swap_slots`](Self::swap_slots) can mutate it in place without copying.
    #[must_use]
    pub fn clone_unique(&self) -> Self {
        match &self.0 {
            Frame::Slots { schema, values, .. } => Self(Frame::Slots {
                schema: Arc::clone(schema),
                values: values.iter().cloned().collect(),
                dirty_mask: u64::MAX,
            }),
            Frame::Named(_) => self.clone(),
        }
    }

    /// Mutably borrow the backing compact slot slice if uniquely owned,
    /// without cloning.
    pub fn compact_slots_mut_unique(&mut self) -> Option<&mut [Option<Value>]> {
        match &mut self.0 {
            Frame::Slots {
                values, dirty_mask, ..
            } => {
                *dirty_mask = u64::MAX;
                Arc::get_mut(values)
            }
            Frame::Named(_) => None,
        }
    }

    /// Swap the supplied `(slot, value)` pairs in place on a uniquely-owned
    /// compact frame and record `mask` as its `dirty_mask`.
    pub fn swap_slots_with_dirty(&mut self, updates: &mut [(usize, Value)], mask: u64) -> bool {
        let ok = self.swap_slots(updates);
        if ok && let Frame::Slots { dirty_mask, .. } = &mut self.0 {
            *dirty_mask = mask;
        }
        ok
    }

    /// Swap the supplied `(slot, value)` pairs in place on a uniquely-owned
    /// compact frame. Calling a second time with the same slice restores the
    /// original slot values without allocating.
    pub fn swap_slots(&mut self, updates: &mut [(usize, Value)]) -> bool {
        let Frame::Slots {
            values, dirty_mask, ..
        } = &mut self.0
        else {
            return false;
        };
        *dirty_mask = u64::MAX;
        let Some(slice) = Arc::get_mut(values) else {
            return false;
        };
        if !updates
            .iter()
            .all(|(slot, _)| slice.get(*slot).is_some_and(Option::is_some))
        {
            return false;
        }
        for (slot, val) in updates.iter_mut() {
            if let Some(existing) = slice.get_mut(*slot).and_then(Option::as_mut) {
                std::mem::swap(existing, val);
            }
        }
        true
    }

    /// Clone a compact state frame while overwriting the supplied `(slot, value)`
    /// pairs in a single `Arc<[Option<Value>]>` allocation.
    #[must_use]
    pub fn clone_with_updates(&self, updates: &[(usize, Value)]) -> Self {
        let dirty_mask = match &self.0 {
            Frame::Slots { values, .. } if values.len() < 64 => updates
                .iter()
                .fold(0_u64, |mask, (slot, _)| mask | (1_u64 << *slot)),
            _ => u64::MAX,
        };
        self.clone_with_updates_masked(updates, dirty_mask)
    }

    /// Like [`Self::clone_with_updates`], reusing a precomputed `dirty_mask`
    /// (`u64::MAX` when slot count `>= 64` or unknown).
    #[must_use]
    pub fn clone_with_updates_masked(&self, updates: &[(usize, Value)], dirty_mask: u64) -> Self {
        match &self.0 {
            Frame::Slots { schema, values, .. } => {
                debug_assert!(
                    dirty_mask == u64::MAX
                        || (values.len() < 64
                            && dirty_mask
                                == updates
                                    .iter()
                                    .fold(0_u64, |m, (slot, _)| m | (1_u64 << *slot))),
                    "clone_with_updates_masked dirty_mask must match updated slots"
                );
                let mut next: Arc<[Option<Value>]> = if dirty_mask == u64::MAX {
                    values.iter().cloned().collect()
                } else {
                    values
                        .iter()
                        .enumerate()
                        .map(|(i, val)| {
                            if (dirty_mask & (1_u64 << i)) != 0 {
                                None
                            } else {
                                val.clone()
                            }
                        })
                        .collect()
                };
                if let Some(slice) = Arc::get_mut(&mut next) {
                    for (slot, value) in updates {
                        slice[*slot] = Some(value.clone());
                    }
                }
                Self(Frame::Slots {
                    schema: Arc::clone(schema),
                    values: next,
                    dirty_mask,
                })
            }
            Frame::Named(_) => self.clone(),
        }
    }

    /// Whether two compact frames share the exact same backing slot allocation.
    #[must_use]
    pub fn shares_slots(&self, other: &Self) -> bool {
        matches!(
            (&self.0, &other.0),
            (Frame::Slots { values: a, .. }, Frame::Slots { values: b, .. })
                if Arc::ptr_eq(a, b)
        )
    }

    /// Whether two frames contain the exact same variables with identical internal
    /// value representations (preserving stored order and interval vs set form).
    #[must_use]
    pub fn same_representation(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (
                Frame::Slots {
                    schema: a_schema,
                    values: a_values,
                    ..
                },
                Frame::Slots {
                    schema: b_schema,
                    values: b_values,
                    ..
                },
            ) if Arc::ptr_eq(a_schema, b_schema) => {
                Arc::ptr_eq(a_values, b_values)
                    || (a_values.len() == b_values.len()
                        && a_values
                            .iter()
                            .zip(b_values.iter())
                            .all(|(a, b)| match (a, b) {
                                (Some(a), Some(b)) => a.same_representation(b),
                                (None, None) => true,
                                _ => false,
                            }))
            }
            _ => {
                self.len() == other.len()
                    && self
                        .iter()
                        .zip(other.iter())
                        .all(|((ak, av), (bk, bv))| ak == bk && av.same_representation(bv))
            }
        }
    }

    pub(crate) fn get_slot(&self, index: usize) -> Option<&Value> {
        match &self.0 {
            Frame::Slots { values, .. } => values.get(index)?.as_ref(),
            Frame::Named(_) => None,
        }
    }

    pub(crate) fn slot_at_mut(&mut self, index: usize) -> Option<&mut Option<Value>> {
        match &mut self.0 {
            Frame::Slots {
                values, dirty_mask, ..
            } => {
                *dirty_mask = u64::MAX;
                Arc::make_mut(values).get_mut(index)
            }
            Frame::Named(_) => None,
        }
    }

    pub(crate) fn compact_slots_mut(&mut self) -> Option<&mut [Option<Value>]> {
        match &mut self.0 {
            Frame::Slots {
                values, dirty_mask, ..
            } => {
                *dirty_mask = u64::MAX;
                Some(Arc::make_mut(values))
            }
            Frame::Named(_) => None,
        }
    }

    /// Whether the frame contains an assignment for this exact name.
    #[must_use]
    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Count the assigned names.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            Frame::Named(map) => map.len(),
            Frame::Slots { values, .. } => values.iter().filter(|value| value.is_some()).count(),
        }
    }

    /// Whether the frame has no assignments.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.iter().next().is_none()
    }

    /// Insert a named value, returning the previous assignment, if present.
    pub fn insert(&mut self, name: String, value: Value) -> Option<Value> {
        if let Some(slot) = self.slot_mut(&name) {
            return slot.replace(value);
        }
        self.insert_named(name, value)
    }

    /// Iterate over assigned entries in name order.
    #[must_use]
    pub fn iter(&self) -> FrameIter<'_> {
        let entries = match &self.0 {
            Frame::Named(map) => Entries::Named(map.iter()),
            Frame::Slots { schema, values, .. } => {
                Entries::Slots(schema.names.iter().zip(values.iter()))
            }
        };
        FrameIter(entries)
    }

    /// Iterate over assigned values in name order.
    pub fn values(&self) -> impl Iterator<Item = &Value> {
        self.iter().map(|(_, value)| value)
    }

    pub(crate) fn assign(&mut self, name: &str, value: Value) {
        if let Some(slot) = self.slot_mut(name) {
            *slot = Some(value);
        } else {
            self.insert_named(name.to_owned(), value);
        }
    }

    pub(crate) fn in_schema(&self, schema: &Arc<StateSchema>) -> Self {
        if let Frame::Slots {
            schema: existing, ..
        } = &self.0
            && Arc::ptr_eq(schema, existing)
        {
            return self.clone();
        }
        if self.is_empty() {
            return Self(Frame::Slots {
                schema: Arc::clone(schema),
                values: Arc::clone(&schema.empty_values),
                dirty_mask: u64::MAX,
            });
        }

        let mut values = Arc::clone(&schema.empty_values);
        let slots = Arc::make_mut(&mut values);
        for (name, value) in self {
            let Some(&index) = schema.indices.get(name) else {
                // Direct relation callers can supply undeclared assignments.
                return self.clone();
            };
            slots[index] = Some(value.clone());
        }
        Self(Frame::Slots {
            schema: Arc::clone(schema),
            values,
            dirty_mask: u64::MAX,
        })
    }

    fn slot_mut(&mut self, name: &str) -> Option<&mut Option<Value>> {
        if let Frame::Slots {
            schema,
            values,
            dirty_mask,
        } = &mut self.0
        {
            let index = *schema.indices.get(name)?;
            *dirty_mask = u64::MAX;
            return Some(&mut Arc::make_mut(values)[index]);
        }
        None
    }

    fn insert_named(&mut self, name: String, value: Value) -> Option<Value> {
        if let Frame::Named(map) = &mut self.0 {
            return map.insert(name, value);
        }
        let mut map: BTreeMap<_, _> = self
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        let previous = map.insert(name, value);
        self.0 = Frame::Named(map);
        previous
    }
}

impl fmt::Debug for ValueFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self).finish()
    }
}

impl Index<&str> for ValueFrame {
    type Output = Value;

    fn index(&self, name: &str) -> &Self::Output {
        match &self.0 {
            Frame::Named(map) => &map[name],
            Frame::Slots { schema, values, .. } => &values[schema.indices[name]].as_slice()[0],
        }
    }
}

impl From<BTreeMap<String, Value>> for ValueFrame {
    fn from(map: BTreeMap<String, Value>) -> Self {
        Self(Frame::Named(map))
    }
}

impl<const N: usize> From<[(String, Value); N]> for ValueFrame {
    fn from(entries: [(String, Value); N]) -> Self {
        BTreeMap::from(entries).into()
    }
}

impl FromIterator<(String, Value)> for ValueFrame {
    fn from_iter<T: IntoIterator<Item = (String, Value)>>(iter: T) -> Self {
        iter.into_iter().collect::<BTreeMap<_, _>>().into()
    }
}

impl Extend<(String, Value)> for ValueFrame {
    fn extend<T: IntoIterator<Item = (String, Value)>>(&mut self, iter: T) {
        for (name, value) in iter {
            self.insert(name, value);
        }
    }
}

impl IntoIterator for ValueFrame {
    type Item = (String, Value);
    type IntoIter = btree_map::IntoIter<String, Value>;

    fn into_iter(self) -> Self::IntoIter {
        match self.0 {
            Frame::Named(map) => map.into_iter(),
            Frame::Slots { .. } => self
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect::<BTreeMap<_, _>>()
                .into_iter(),
        }
    }
}

impl<'a> IntoIterator for &'a ValueFrame {
    type Item = (&'a String, &'a Value);
    type IntoIter = FrameIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug)]
enum Entries<'a> {
    Named(btree_map::Iter<'a, String, Value>),
    Slots(Zip<slice::Iter<'a, String>, slice::Iter<'a, Option<Value>>>),
}

/// Name-ordered assignments borrowed from a frame.
#[derive(Debug)]
pub struct FrameIter<'a>(Entries<'a>);

impl<'a> Iterator for FrameIter<'a> {
    type Item = (&'a String, &'a Value);

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.0 {
            Entries::Named(iter) => iter.next(),
            Entries::Slots(iter) => iter.find_map(|(name, value)| Some((name, value.as_ref()?))),
        }
    }
}
