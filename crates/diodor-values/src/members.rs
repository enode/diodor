//! How TLC holds a set.
//!
//! TLC lists the elements of `{..}`, of a map, and of a filter over a listed
//! set. It keeps `SUBSET S`, `[S -> T]`, `[a : S]`, `S \X T`, `Seq(S)`, a filter
//! over one of them and most sets made from them as they are written. To test
//! an item against `[S -> T]`, `[a : S]`, `S \X T` or `Seq(S)`, it converts the
//! item to a function, record or tuple and stops if it cannot, unless the item
//! is a model value, which is in no such set. An item that is tested against
//! `SUBSET S` must be a set. A set that is listed here remembers what it was in
//! TLC.

use std::fmt;
use std::sync::Arc;

use crate::shape::same_fields;
use crate::{
    Enumeration, Indexed, IntRange, Kind, ModelType, Native, Repr, SYM_HAS_MODEL, SetData, Value,
    ValueError, set_sym_flags,
};

/// What a set such as `[S -> T]` holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Members {
    /// `[S -> T]`
    Functions,
    /// `[a : S]`
    Records,
    /// `S \X T`
    Tuples,
    /// `Seq(S)`
    Sequences,
    /// `SUBSET S`
    Subsets,
}

impl fmt::Display for Members {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Functions => "functions",
            Self::Records => "records",
            Self::Tuples => "tuples",
            Self::Sequences => "sequences",
            Self::Subsets => "sets",
        })
    }
}

impl Members {
    /// Whether such a set can hold `item`.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::MemberKind`] if TLC cannot convert the item.
    #[inline]
    pub fn admit(self, item: &Value) -> Result<bool, ValueError> {
        match (self, item.kind()) {
            (Self::Functions, Kind::Function | Kind::Record | Kind::Tuple)
            | (Self::Records, Kind::Record)
            | (Self::Tuples | Self::Sequences, Kind::Tuple)
            | (Self::Subsets, Kind::Set) => Ok(true),
            _ => self.convert(item),
        }
    }

    /// The same for an item of another kind, which its keys decide.
    fn convert(self, item: &Value) -> Result<bool, ValueError> {
        if self != Self::Subsets && item.model_type() == Some(ModelType::Untyped) {
            return Ok(false);
        }
        let is_map = matches!(item.kind(), Kind::Function | Kind::Record | Kind::Tuple);
        let keys = |fits: &dyn Fn(&Value) -> bool| {
            is_map
                && item
                    .entries()
                    .is_ok_and(|mut entries| entries.all(|(key, _)| fits(&key)))
        };
        let len = item.entries().map_or(0, |entries| entries.len());
        let position = |key: &Value| {
            let key = key.as_int().and_then(|key| usize::try_from(key).ok());
            key.is_some_and(|key| (1..=len).contains(&key))
        };
        let fits = match self {
            Self::Functions | Self::Subsets => false,
            Self::Records => keys(&|key| key.as_str().is_some()),
            Self::Tuples | Self::Sequences => keys(&position),
        };
        if fits {
            return Ok(true);
        }
        if self == Self::Tuples && keys(&|key| key.as_int().is_some()) {
            return Ok(false);
        }
        Err(ValueError::MemberKind {
            set: self,
            actual: item.kind(),
        })
    }
}

/// How TLC holds a set, which decides what it can test and what it evaluates.
///
/// The default is a listed set or an interval.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Origin(u16);

impl Origin {
    /// A set that TLC lists.
    pub const LISTED: Self = Self(0);
    /// A set that TLC does not list, such as `SUBSET S`.
    pub const LAZY: Self = Self(1);
    const FILTERED: u16 = 1 << 6;
    /// Every element comes from one such set, not from a union.
    const WHOLE: u16 = 1 << 7;
    /// Some elements of a union were removed. TLC can still find them in one of
    /// its sets, and then does not test them against the others.
    const REMOVED: u16 = 1 << 8;
    /// The set converted items before it became part of another value.
    const CONVERTED: u16 = 1 << 9;
    const KINDS: [(u16, Members); 5] = [
        (1 << 1, Members::Functions),
        (1 << 2, Members::Records),
        (1 << 3, Members::Tuples),
        (1 << 4, Members::Sequences),
        (1 << 5, Members::Subsets),
    ];

    /// Whether TLC lists the elements.
    #[must_use]
    #[inline]
    pub const fn is_listed(self) -> bool {
        self.0 == 0
    }

    /// Whether TLC can fail to convert an item that it tests.
    #[must_use]
    #[inline]
    pub const fn converts(self) -> bool {
        self.kinds() != 0
    }

    /// Whether the same items are converted.
    #[must_use]
    pub const fn converts_as(self, other: Self) -> bool {
        self.kinds() == other.kinds()
    }

    /// Whether an item is converted to a tuple or not at all.
    #[must_use]
    #[inline]
    pub const fn is_list_or_product(self) -> bool {
        self.kinds() & !(1 << 3) == 0
    }

    /// Some of the elements of the set, without listing them.
    #[must_use]
    pub const fn part(self) -> Self {
        let made_of = (self.0 | Self::LAZY.0) & !Self::FILTERED;
        if self.0 & Self::WHOLE == 0 {
            Self(made_of | Self::REMOVED)
        } else {
            Self(made_of)
        }
    }

    /// The set with more elements, which TLC lists.
    #[must_use]
    pub const fn grown(self) -> Self {
        if self.is_listed() {
            Self::LISTED
        } else {
            self.with(Self::LISTED)
        }
    }

    /// Whether elements were removed from a union.
    #[must_use]
    pub const fn is_reduced(self) -> bool {
        self.0 & Self::REMOVED != 0
    }

    const fn kinds(self) -> u16 {
        self.0 & 0b11_1110
    }

    /// A set made of both without listing them.
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self((self.0 | other.0 | Self::LAZY.0) & !(Self::FILTERED | Self::WHOLE))
    }

    /// A filter over a set. TLC filters a listed set at once.
    #[must_use]
    pub const fn filtered(self) -> Self {
        if self.is_listed() {
            self
        } else {
            Self(self.0 | Self::FILTERED)
        }
    }

    /// The same set once it is part of another value or of a state. TLC then
    /// replaces a filter with a list of its elements, but still does not treat
    /// it as a listed set. The sets of a union are not kept here, so if some of
    /// its elements were removed, nothing tells which items TLC converts.
    #[must_use]
    pub const fn stored(self) -> Self {
        if self.0 & (Self::FILTERED | Self::REMOVED) == 0 {
            self
        } else if self.converts() {
            Self(Self::LAZY.0 | Self::CONVERTED)
        } else {
            Self::LAZY
        }
    }

    /// Check an item that is not in the set.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::MemberKind`] if TLC cannot convert the item.
    #[inline]
    pub fn admit(self, item: &Value) -> Result<(), ValueError> {
        if self.converts() {
            for (bit, members) in Self::KINDS {
                if self.0 & bit != 0 {
                    members.admit(item)?;
                }
            }
        }
        Ok(())
    }
}

impl From<Members> for Origin {
    fn from(members: Members) -> Self {
        let bit = match members {
            Members::Functions => 1 << 1,
            Members::Records => 1 << 2,
            Members::Tuples => 1 << 3,
            Members::Sequences => 1 << 4,
            Members::Subsets => 1 << 5,
        };
        Self(bit | Self::LAZY.0 | Self::WHOLE)
    }
}

impl Value {
    /// How TLC holds the set.
    #[must_use]
    #[inline]
    pub fn origin(&self) -> Origin {
        match &self.0 {
            Repr::Set(data) => data.origin,
            _ => Origin::LISTED,
        }
    }

    /// Whether the value is or holds a set for which TLC can fail to convert an
    /// item.
    #[must_use]
    pub fn holds_converting(&self) -> bool {
        let any = |values: &[Self]| values.iter().any(Self::holds_converting);
        match &self.0 {
            Repr::Set(set) => set.origin.converts() || any(&set.elements.raw),
            Repr::Tuple(tuple) => any(&tuple.elements),
            Repr::Record(map) => any(&map.values),
            Repr::Function(map) => map.domain.keys_convert || any(&map.values),
            Repr::IntervalFunction(function) => any(&function.values),
            _ => false,
        }
    }

    /// Whether an element of this set holds a set for which TLC can fail to
    /// convert an item.
    #[must_use]
    pub fn has_converting_element(&self) -> bool {
        let elements = self.explicit_set_raw().unwrap_or_default();
        elements.iter().any(Self::holds_converting)
    }

    /// Whether the value is or holds a set that TLC only stops converting items
    /// for once a state has it. Before that, it still converts them.
    #[must_use]
    pub fn holds_converted(&self) -> bool {
        let any = |values: &[Self]| values.iter().any(Self::holds_converted);
        match &self.0 {
            Repr::Set(set) => set.origin.0 & Origin::CONVERTED != 0 || any(&set.elements.raw),
            Repr::Tuple(tuple) => any(&tuple.elements),
            Repr::Record(map) => any(&map.values),
            Repr::Function(map) => any(&map.domain.keys) || any(&map.values),
            Repr::IntervalFunction(function) => any(&function.values),
            _ => false,
        }
    }

    /// Whether values of these two kinds can be compared. Their parts can still
    /// be impossible to compare.
    #[must_use]
    #[inline]
    pub fn kind_compares_with(&self, other: &Self) -> bool {
        let is_map = |kind| matches!(kind, Kind::Function | Kind::Record | Kind::Tuple);
        self.kind() == other.kind()
            || (is_map(self.kind()) && is_map(other.kind()))
            || [self, other]
                .map(Self::model_type)
                .contains(&Some(ModelType::Untyped))
    }

    /// How TLC holds some of the elements of this set.
    #[must_use]
    pub fn part_origin(&self) -> Origin {
        let (origin, part) = (self.origin(), self.origin().part());
        // An item that TLC cannot convert is none of those that it can, so it
        // was not removed.
        let elements = self.explicit_set_raw().unwrap_or_default();
        if part.is_reduced() && elements.iter().all(|item| origin.admit(item).is_ok()) {
            Origin(part.0 & !Origin::REMOVED)
        } else {
            part
        }
    }

    /// The same if only `item` was removed. If TLC can convert it, the other
    /// elements do not matter.
    #[must_use]
    pub fn origin_without(&self, item: &Self) -> Origin {
        let origin = self.origin();
        if origin.admit(item).is_ok() {
            Origin(origin.part().0 & !Origin::REMOVED)
        } else {
            self.part_origin()
        }
    }

    /// Remember how TLC holds a set.
    #[must_use]
    pub fn with_origin(mut self, origin: Origin) -> Self {
        if let Repr::Set(data) = &mut self.0
            && data.origin != origin
        {
            if let Some(data) = Arc::get_mut(data) {
                data.origin = origin;
            } else {
                *data = Arc::new(SetData {
                    elements: data.elements.clone(),
                    normalized: data.normalized,
                    sym_flags: data.sym_flags,
                    key_range: data.key_range,
                    hash: data.hash,
                    origin,
                });
            }
        }
        self
    }

    /// The value, which was made by adding listed elements to `set`. TLC still
    /// tests an item against the set as it was.
    #[must_use]
    #[inline]
    pub fn grown_from(self, set: &Self) -> Self {
        let origin = set.origin();
        if origin.is_listed() {
            self
        } else {
            self.with_origin(origin.grown())
        }
    }

    /// The value, which was made by removing elements from `set`.
    #[must_use]
    #[inline]
    pub fn shrunk_from(self, set: &Self) -> Self {
        let origin = set.origin();
        if origin.is_listed() {
            self
        } else {
            self.with_origin(set.part_origin().stored())
        }
    }

    /// The value as part of another one or of a state.
    #[must_use]
    #[inline]
    pub fn stored(self) -> Self {
        match &self.0 {
            Repr::Set(data) if data.origin.stored() != data.origin => {
                let origin = data.origin.stored();
                self.with_origin(origin)
            }
            _ => self,
        }
    }
}

impl Native<'_> {
    /// Native membership, which stops where TLC does for an item that the set
    /// cannot hold.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::MemberKind`] for such an item, and the errors of
    /// [`Native::lists`].
    #[inline]
    pub fn contains(self, set: &Value, element: &Value) -> Result<bool, ValueError> {
        let found = self.lists(set, element)?;
        if !found && set.origin().converts() {
            self.test_absent(set, element)?;
        }
        Ok(found)
    }

    /// Fail for an item that is not in a set such as `[a : S]` if that proves
    /// that TLC stops. The set keeps its elements but not the parts it was made
    /// of, so an error that depends on them is missed.
    ///
    /// # Errors
    ///
    /// Returns [`ValueError::MemberKind`] if TLC cannot convert the item, and
    /// the error of a comparison that TLC makes.
    #[inline(never)]
    pub fn test_absent(self, set: &Value, item: &Value) -> Result<(), ValueError> {
        let origin = set.origin();
        origin.admit(item)?;
        let elements = set.explicit_set_raw().unwrap_or_default();
        if let Some(Repr::Record(first)) = elements.first().map(|value| &value.0)
            && let Repr::Record(record) = &item.0
            && origin.0 & Origin::WHOLE != 0
            && !same_fields(&first.domain, &record.domain)
        {
            self.test_shared_fields(elements, item)?;
        }
        Ok(())
    }

    /// TLC goes through the names of the item and of the set side by side, and
    /// tests a field that both have before it finds one that differs.
    fn test_shared_fields(self, elements: &[Value], item: &Value) -> Result<(), ValueError> {
        let (own, expected) = (self.domain(item)?, self.domain(&elements[0])?);
        let own = self.enumerate(&own, Enumeration::Normalized)?;
        let expected = self.enumerate(&expected, Enumeration::Normalized)?;
        if own.len() != expected.len() {
            return Ok(());
        }
        for (name, other) in own.zip(expected) {
            if name.as_str() != other.as_str() {
                return Ok(());
            }
            let value = self.apply(item, &name)?;
            let mut present = false;
            for element in elements {
                present = present || self.eq(self.apply(element, &name)?, value)?;
            }
            if !present {
                return Ok(());
            }
        }
        Ok(())
    }
}

impl SetData {
    pub(crate) const fn with_flags(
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
            origin: Origin::LISTED,
        }
    }

    /// This set with more elements.
    pub(crate) fn grown(
        &self,
        elements: Indexed<Value>,
        sym_flags: u8,
        key_range: Option<IntRange>,
        hash: u64,
    ) -> Arc<Self> {
        let mut data = Self::with_flags(elements, false, sym_flags, key_range, hash);
        data.origin = self.origin.grown();
        Arc::new(data)
    }

    pub(crate) fn new(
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
