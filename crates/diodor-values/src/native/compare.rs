use std::cmp::Ordering::{self, Equal, Greater, Less};
use std::sync::Arc;

use crate::{Comparison, Kind, Map, MapData, ModelType, Repr, Value, ValueError};

use super::{Enumeration, FAST_RECORD_LIMIT, Native};

impl Native<'_> {
    /// Tests native equality with the left operand as the receiver.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible operands or model types, or if a
    /// conversion or normalization reached during comparison fails.
    pub fn eq(self, left: &Value, right: &Value) -> Result<bool, ValueError> {
        self.relate(left, right, Comparison::Equality)
            .map(Ordering::is_eq)
    }

    /// TLC's fallible value ordering used in normalization. TLA+ arithmetic
    /// relations such as `<` operate on integers, which callers can extract
    /// with [`Value::as_int`].
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible operands, missing text ranks, or a
    /// failed conversion or normalization reached during comparison.
    pub fn compare(self, left: &Value, right: &Value) -> Result<Ordering, ValueError> {
        self.relate(left, right, Comparison::Ordering)
    }

    #[inline]
    fn compare_text_data(
        self,
        left: &Arc<crate::TextData>,
        right: &Arc<crate::TextData>,
    ) -> Result<Ordering, ValueError> {
        if left.same_text(right) {
            return Ok(Equal);
        }
        match self.text_order {
            Some(order) => {
                let a = order
                    .token_cached(left)
                    .ok_or(ValueError::MissingTextOrder)?;
                let b = order
                    .token_cached(right)
                    .ok_or(ValueError::MissingTextOrder)?;
                Ok(a.cmp(&b))
            }
            None => Ok(left.text.encode_utf16().cmp(right.text.encode_utf16())),
        }
    }

    // In the equality path only Equal is observable. Subcomparisons still
    // run in native order, including conversion and early exits.
    fn relate(self, left: &Value, right: &Value, op: Comparison) -> Result<Ordering, ValueError> {
        if let Repr::Interval(range) = left.0
            && right.kind() != Kind::Set
        {
            // An interval receiver converts itself to an explicit set before
            // attempting cross-kind equality or ordering.
            range.native_len()?;
        }
        match (&left.0, &right.0) {
            (Repr::Model(a), Repr::Model(b)) => {
                if a.same_text(b) {
                    return Ok(Equal);
                }
                match op {
                    Comparison::Ordering => self.compare_text_data(a, b),
                    Comparison::Equality => {
                        let atype = a.model_type;
                        let btype = b.model_type;
                        if let (ModelType::Typed(x), ModelType::Typed(y)) = (atype, btype)
                            && x != y
                        {
                            return Err(ValueError::ModelTypeMismatch {
                                left: atype,
                                right: btype,
                            });
                        }
                        Ok(a.cmp_lex(b))
                    }
                }
            }
            (Repr::Model(name), _) => model_concrete(name.model_type, right, op, Less),
            (_, Repr::Model(name)) => model_concrete(name.model_type, left, op, Greater),
            (Repr::Bool(a), Repr::Bool(b)) => Ok(a.cmp(b)),
            (Repr::Int(a), Repr::Int(b)) => Ok(a.cmp(b)),
            (Repr::String(a), Repr::String(b)) => {
                if a.same_text(b) {
                    return Ok(Equal);
                }
                match op {
                    Comparison::Ordering => self.compare_text_data(a, b),
                    Comparison::Equality => Ok(a.cmp_lex(b)),
                }
            }
            (Repr::Set(_) | Repr::Interval(_), Repr::Set(_) | Repr::Interval(_)) => {
                self.relate_sets(left, right, op)
            }
            (Repr::Tuple(a), Repr::Tuple(b)) => self.relate_tuples(a, b, op),
            (Repr::Tuple(a), Repr::String(b)) => self.relate_tuple_string(&a.elements, &b.text, op),
            (
                Repr::Tuple(_) | Repr::Record(_) | Repr::Function(_) | Repr::IntervalFunction(_),
                _,
            ) => self.relate_maps(left, right, op),
            _ => Err(incompatible(left, right, op)),
        }
    }

    #[inline]
    fn relate_tuples(
        self,
        a: &Arc<crate::TupleData>,
        b: &Arc<crate::TupleData>,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        if Arc::ptr_eq(a, b) && a.elements.iter().all(Self::is_scalar) {
            return Ok(Equal);
        }
        let len = a.elements.len().cmp(&b.elements.len());
        if !len.is_eq() {
            return Ok(len);
        }
        if a.elements.len() == 2 {
            let first = self.relate(&a.elements[0], &b.elements[0], op)?;
            return if first.is_eq() {
                self.relate(&a.elements[1], &b.elements[1], op)
            } else {
                Ok(first)
            };
        }
        for (av, bv) in a.elements.iter().zip(b.elements.iter()) {
            let cmp = self.relate(av, bv, op)?;
            if !cmp.is_eq() {
                return Ok(cmp);
            }
        }
        Ok(Equal)
    }

    fn relate_tuple_string(
        self,
        left: &[Value],
        right: &str,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        let len = left.len().cmp(&right.encode_utf16().count());
        if !len.is_eq() {
            return Ok(len);
        }
        for (a, unit) in left.iter().zip(right.encode_utf16()) {
            let ch =
                char::from_u32(u32::from(unit)).ok_or(ValueError::UnsupportedStringTupleUnit)?;
            let mut bytes = [0; 4];
            let b = Value::string(&*ch.encode_utf8(&mut bytes));
            let cmp = self.relate(a, &b, op)?;
            if !cmp.is_eq() {
                return Ok(cmp);
            }
        }
        Ok(Equal)
    }

    fn relate_sets(
        self,
        left: &Value,
        right: &Value,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        if let (Repr::Interval(a), Repr::Interval(b)) = (&left.0, &right.0) {
            let left_len = a.native_len()?;
            if op == Comparison::Equality && left_len != 0 {
                return Ok((a.low, a.high).cmp(&(b.low, b.high)));
            }
            return Ok(left_len.cmp(&b.native_len()?).then_with(|| {
                if left_len == 0 {
                    Equal
                } else {
                    a.low.cmp(&b.low)
                }
            }));
        }
        // Interval-to-set conversion happens before the explicit set is normalized.
        if let Repr::Interval(range) = right.0 {
            range.native_len()?;
        }
        let a = self.set_view(left, Enumeration::Normalized)?;
        let b = self.set_view(right, Enumeration::Normalized)?;
        let len = a.len().cmp(&b.len());
        if !len.is_eq() {
            return Ok(len);
        }
        for i in 0..a.len() {
            let cmp = self.relate(&a.at(i), &b.at(i), op)?;
            if !cmp.is_eq() {
                return Ok(cmp);
            }
        }
        Ok(Equal)
    }

    #[inline]
    fn fast_equal_records(left: &MapData, right: &MapData) -> Option<bool> {
        if left.values.len() != right.values.len() {
            return None;
        }
        let same_dom = Arc::ptr_eq(&left.domain, &right.domain);
        if !same_dom {
            for (lk, rk) in left.domain.keys.iter().zip(right.domain.keys.iter()) {
                let (Repr::String(la), Repr::String(ra)) = (&lk.0, &rk.0) else {
                    return None;
                };
                if !la.same_text(ra) {
                    return None;
                }
            }
        }
        let mut all_eq = true;
        for (lv, rv) in left.values.iter().zip(right.values.iter()) {
            let eq = match (&lv.0, &rv.0) {
                (Repr::Bool(a), Repr::Bool(b)) => a == b,
                (Repr::Int(a), Repr::Int(b)) => a == b,
                (Repr::String(a), Repr::String(b)) => a.same_text(b),
                (Repr::Model(a), Repr::Model(b))
                    if a.model_type == ModelType::Untyped
                        || b.model_type == ModelType::Untyped
                        || a.model_type == b.model_type =>
                {
                    a.same_text(b)
                }
                (Repr::Model(m), _) | (_, Repr::Model(m)) if m.model_type == ModelType::Untyped => {
                    false
                }
                _ => return None,
            };
            all_eq &= eq;
        }
        Some(all_eq)
    }

    #[inline]
    fn same_record_keys(left: &MapData, right: &MapData) -> bool {
        Arc::ptr_eq(&left.domain, &right.domain)
            || (left.domain.keys.len() == right.domain.keys.len()
                && left
                    .domain
                    .keys
                    .iter()
                    .zip(right.domain.keys.iter())
                    .all(|(lk, rk)| {
                        matches!(
                            (&lk.0, &rk.0),
                            (Repr::String(la), Repr::String(ra)) if la.same_text(ra)
                        )
                    }))
    }

    #[inline]
    fn is_error_free_eq_pair(left: &Value, right: &Value) -> bool {
        match (&left.0, &right.0) {
            (Repr::Bool(_), Repr::Bool(_))
            | (Repr::Int(_), Repr::Int(_))
            | (Repr::String(_), Repr::String(_)) => true,
            (Repr::Model(a), Repr::Model(b)) => {
                a.model_type == ModelType::Untyped
                    || b.model_type == ModelType::Untyped
                    || a.model_type == b.model_type
            }
            (Repr::Model(m), _) | (_, Repr::Model(m)) => m.model_type == ModelType::Untyped,
            _ => false,
        }
    }

    fn try_equal_same_key_records(self, left: &MapData, right: &MapData) -> Option<Ordering> {
        for (idx, (av, bv)) in left.values.iter().zip(right.values.iter()).enumerate() {
            match self.relate(av, bv, Comparison::Equality) {
                Ok(Equal) => {}
                Ok(_) => {
                    let rest_safe = left.values[idx + 1..]
                        .iter()
                        .zip(&right.values[idx + 1..])
                        .all(|(lv, rv)| Self::is_error_free_eq_pair(lv, rv));
                    if rest_safe {
                        return Some(Less);
                    }
                    return None;
                }
                Err(_) => return None,
            }
        }
        Some(Equal)
    }
}

const CACHED_RECORD_MAX_FIELDS: usize = 8;
pub(crate) const RECORD_ORDER_CACHE_MASK: usize = 63;

type RecordOrderPair = (
    [u8; CACHED_RECORD_MAX_FIELDS],
    [i32; CACHED_RECORD_MAX_FIELDS],
);

/// Per-worker cached native `TextOrder` field order and per-field token ranks
/// for a small record `MapDomain` (up to 8 fields), keyed by `(Arc::ptr_eq, order_id)`.
pub(crate) struct RecordOrderCacheSlot {
    domain: Arc<crate::MapDomain>,
    order_id: u64,
    order: [u8; CACHED_RECORD_MAX_FIELDS],
    ranks: [i32; CACHED_RECORD_MAX_FIELDS],
}

impl Native<'_> {
    /// Returns whether all field keys of `record` can be ranked under the active
    /// [`crate::TextOrder`] (always `true` for UTF-16 order or 0/1-field records).
    #[must_use]
    pub fn record_keys_ordered(self, record: &Value) -> bool {
        let Repr::Record(entries) = &record.0 else {
            return false;
        };
        let Some(tokens) = self.text_order else {
            return true;
        };
        if entries.domain.keys.len() <= 1 {
            return true;
        }
        if let Some(res) = self.cached_record_order(entries) {
            return res.is_ok();
        }
        entries.domain.keys.iter().all(|k| match &k.0 {
            Repr::String(text) => tokens.token_cached(text).is_some(),
            _ => false,
        })
    }

    #[inline]
    fn cached_record_order(self, entries: &MapData) -> Option<Result<RecordOrderPair, ValueError>> {
        let tokens = self.text_order?;
        let keys = &entries.domain.keys;
        let len = keys.len();
        if len <= 1 || len > CACHED_RECORD_MAX_FIELDS {
            return None;
        }
        let addr = Arc::as_ptr(&entries.domain).addr();
        let slot_idx = ((addr >> 4) ^ (addr >> 10)) & RECORD_ORDER_CACHE_MASK;
        let hit = crate::worker_caches::with(|caches| {
            let table = caches.record_order_cache.borrow();
            let slot = table[slot_idx].as_ref()?;
            (slot.order_id == tokens.id && Arc::ptr_eq(&slot.domain, &entries.domain))
                .then_some((slot.order, slot.ranks))
        });
        if let Some(pair) = hit {
            return Some(Ok(pair));
        }
        let mut order = [0_u8; CACHED_RECORD_MAX_FIELDS];
        let mut ranks = [0_i32; CACHED_RECORD_MAX_FIELDS];
        for (slot, key) in keys.iter().enumerate() {
            let rank = match &key.0 {
                Repr::String(text) => match tokens.token_cached(text) {
                    Some(r) => r,
                    None => return Some(Err(ValueError::MissingTextOrder)),
                },
                _ => match tokens.token(key.as_str().unwrap_or("")) {
                    Some(r) => r,
                    None => return Some(Err(ValueError::MissingTextOrder)),
                },
            };
            ranks[slot] = rank;
            order[slot] = u8::try_from(slot).unwrap_or(0);
        }
        for i in 1..len {
            let idx = order[i];
            let rank = ranks[usize::from(idx)];
            let mut pos = i;
            while pos > 0 && ranks[usize::from(order[pos - 1])] > rank {
                order[pos] = order[pos - 1];
                pos -= 1;
            }
            order[pos] = idx;
        }
        let _evicted = crate::worker_caches::with(|caches| {
            let mut table = caches.record_order_cache.borrow_mut();
            table[slot_idx].replace(RecordOrderCacheSlot {
                domain: Arc::clone(&entries.domain),
                order_id: tokens.id,
                order,
                ranks,
            })
        });
        Some(Ok((order, ranks)))
    }

    #[inline]
    fn relate_records_cached(
        self,
        left: &MapData,
        right: &MapData,
        same_keys: bool,
        op: Comparison,
    ) -> Option<Result<Ordering, ValueError>> {
        if same_keys {
            if left.values.len() <= 1 {
                return Some(if left.values.is_empty() {
                    Ok(Equal)
                } else {
                    self.relate(&left.values[0], &right.values[0], op)
                });
            }
            let (order, _) = match self.cached_record_order(left)? {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            for &slot in &order[..left.values.len()] {
                let s = usize::from(slot);
                let value_cmp = match self.relate(&left.values[s], &right.values[s], op) {
                    Ok(c) => c,
                    Err(e) => return Some(Err(e)),
                };
                if !value_cmp.is_eq() {
                    return Some(Ok(value_cmp));
                }
            }
            return Some(Ok(Equal));
        }
        let (l_order, l_ranks) = match self.cached_record_order(left)? {
            Ok(c) => c,
            Err(e) => return Some(Err(e)),
        };
        let (r_order, r_ranks) = match self.cached_record_order(right)? {
            Ok(c) => c,
            Err(e) => return Some(Err(e)),
        };
        let len_cmp = left.values.len().cmp(&right.values.len());
        if !len_cmp.is_eq() {
            return Some(Ok(len_cmp));
        }
        for i in 0..left.values.len() {
            let l_idx = usize::from(l_order[i]);
            let r_idx = usize::from(r_order[i]);
            let key_cmp = match op {
                Comparison::Ordering => l_ranks[l_idx].cmp(&r_ranks[r_idx]),
                Comparison::Equality => match self.compare_record_key(
                    &left.domain.keys[l_idx],
                    &right.domain.keys[r_idx],
                    op,
                ) {
                    Ok(c) => c,
                    Err(e) => return Some(Err(e)),
                },
            };
            if !key_cmp.is_eq() {
                return Some(Ok(key_cmp));
            }
            let value_cmp = match self.relate(&left.values[l_idx], &right.values[r_idx], op) {
                Ok(c) => c,
                Err(e) => return Some(Err(e)),
            };
            if !value_cmp.is_eq() {
                return Some(Ok(value_cmp));
            }
        }
        Some(Ok(Equal))
    }

    fn relate_records(
        self,
        left: &MapData,
        right: &MapData,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        if op == Comparison::Equality
            && let Some(eq) = Self::fast_equal_records(left, right)
        {
            return Ok(if eq { Equal } else { Less });
        }
        if op == Comparison::Equality && left.values.len() != right.values.len() {
            return Ok(left.values.len().cmp(&right.values.len()));
        }
        let same_keys = Self::same_record_keys(left, right);
        if op == Comparison::Equality
            && same_keys
            && let Some(ord) = self.try_equal_same_key_records(left, right)
        {
            return Ok(ord);
        }
        if let Some(res) = self.relate_records_cached(left, right, same_keys, op) {
            return res;
        }
        let mut left_order = [0_usize; FAST_RECORD_LIMIT];
        let left_len = self.record_order(left, &mut left_order)?;
        if same_keys {
            for &slot in &left_order[..left_len] {
                let value_cmp = self.relate(&left.values[slot], &right.values[slot], op)?;
                if !value_cmp.is_eq() {
                    return Ok(value_cmp);
                }
            }
            return Ok(Equal);
        }
        let mut right_order = [0_usize; FAST_RECORD_LIMIT];
        let right_len = self.record_order(right, &mut right_order)?;
        let len = left_len.cmp(&right_len);
        if !len.is_eq() {
            return Ok(len);
        }
        for i in 0..left_len {
            let l_idx = left_order[i];
            let r_idx = right_order[i];
            let key_cmp =
                self.compare_record_key(&left.domain.keys[l_idx], &right.domain.keys[r_idx], op)?;
            if !key_cmp.is_eq() {
                return Ok(key_cmp);
            }
            let value_cmp = self.relate(&left.values[l_idx], &right.values[r_idx], op)?;
            if !value_cmp.is_eq() {
                return Ok(value_cmp);
            }
        }
        Ok(Equal)
    }

    fn compare_record_key(
        self,
        ak: &Value,
        bk: &Value,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        match (&ak.0, &bk.0) {
            (Repr::String(a), Repr::String(b)) => {
                if a.same_text(b) {
                    Ok(Equal)
                } else {
                    match op {
                        Comparison::Ordering => self.compare_text_data(a, b),
                        Comparison::Equality => Ok(a.cmp_lex(b)),
                    }
                }
            }
            _ => self.relate(ak, bk, op),
        }
    }

    fn record_order(
        self,
        entries: &MapData,
        order: &mut [usize; FAST_RECORD_LIMIT],
    ) -> Result<usize, ValueError> {
        let keys = &entries.domain.keys;
        let len = keys.len();
        for (slot, item) in order.iter_mut().enumerate().take(len) {
            *item = slot;
        }
        if len <= 1 {
            return Ok(len);
        }
        if let Some(tokens) = self.text_order {
            let mut ranks = [0_i32; FAST_RECORD_LIMIT];
            for (slot, key) in keys.iter().enumerate() {
                ranks[slot] = match &key.0 {
                    Repr::String(text) => tokens
                        .token_cached(text)
                        .ok_or(ValueError::MissingTextOrder)?,
                    _ => tokens
                        .token(key.as_str().unwrap_or(""))
                        .ok_or(ValueError::MissingTextOrder)?,
                };
            }
            if len <= 8 {
                for i in 1..len {
                    let idx = order[i];
                    let rank = ranks[idx];
                    let mut pos = i;
                    while pos > 0 && ranks[order[pos - 1]] > rank {
                        order[pos] = order[pos - 1];
                        pos -= 1;
                    }
                    order[pos] = idx;
                }
            } else {
                order[..len].sort_unstable_by_key(|&slot| ranks[slot]);
            }
        } else if len <= 8 {
            for i in 1..len {
                let idx = order[i];
                let name = keys[idx].as_str().unwrap_or("");
                let mut pos = i;
                while pos > 0 {
                    let prev = keys[order[pos - 1]].as_str().unwrap_or("");
                    if prev.encode_utf16().cmp(name.encode_utf16()).is_gt() {
                        order[pos] = order[pos - 1];
                        pos -= 1;
                    } else {
                        break;
                    }
                }
                order[pos] = idx;
            }
        } else {
            order[..len].sort_unstable_by(|&a, &b| {
                let left = keys[a].as_str().unwrap_or("");
                let right = keys[b].as_str().unwrap_or("");
                left.encode_utf16().cmp(right.encode_utf16())
            });
        }
        Ok(len)
    }

    const fn is_scalar(value: &Value) -> bool {
        matches!(
            value.kind(),
            Kind::Bool | Kind::Int | Kind::String | Kind::Model
        )
    }

    fn relate_maps(
        self,
        left: &Value,
        right: &Value,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        if let (Repr::Record(a), Repr::Record(b)) = (&left.0, &right.0) {
            if Arc::ptr_eq(a, b) && a.values.iter().all(Self::is_scalar) {
                return Ok(Equal);
            }
            if a.values.len() <= FAST_RECORD_LIMIT && b.values.len() <= FAST_RECORD_LIMIT {
                return self.relate_records(a, b, op);
            }
        }
        let right_map = right.map().map_err(|_| incompatible(left, right, op))?;
        let mut right_view = None;
        if left.kind() == Kind::Record {
            // Record equality asks the RHS for a record before inspecting length.
            // A literal empty tuple also supports that conversion.
            match &right.0 {
                Repr::Record(_) => {}
                Repr::Tuple(values) if values.elements.is_empty() => {}
                Repr::Function(entries) => {
                    right_view = Some(self.map_view(right_map)?);
                    if entries.domain.keys.iter().any(|key| key.as_str().is_none()) {
                        return Err(incompatible(left, right, op));
                    }
                }
                _ => return Err(incompatible(left, right, op)),
            }
        }
        if let (Repr::Tuple(values), Repr::Record(entries)) = (&left.0, &right.0)
            && entries.values.is_empty()
        {
            return Ok(values.elements.len().cmp(&0));
        }
        let left_map = left.map()?;
        let a = self.map_view(left_map)?;
        let b = match right_view {
            Some(view) => view,
            None => self.map_view(right_map)?,
        };
        let len = a.len().cmp(&b.len());
        if !len.is_eq() {
            return Ok(len);
        }
        self.relate_map_entries(left, left_map, right_map, &a, &b, op)
    }

    fn relate_map_entries(
        self,
        left: &Value,
        left_map: Map<'_>,
        right_map: Map<'_>,
        a: &super::MapView<'_>,
        b: &super::MapView<'_>,
        op: Comparison,
    ) -> Result<Ordering, ValueError> {
        let both_ranges = match (left_map, right_map) {
            (Map::Range(a, _), Map::Range(b, _)) => {
                let cmp = match op {
                    Comparison::Ordering => a.low.wrapping_sub(b.low).cmp(&0),
                    Comparison::Equality if a.is_empty() => Equal,
                    Comparison::Equality => a.low.cmp(&b.low),
                };
                if !cmp.is_eq() {
                    return Ok(cmp);
                }
                true
            }
            _ => false,
        };
        let one_range = left.kind() != Kind::Record
            && (matches!(left_map, Map::Range(..)) || matches!(right_map, Map::Range(..)));
        for i in 0..a.len() {
            let (ak, av) = a.at(i);
            let (bk, bv) = b.at(i);
            if !both_ranges {
                let key_cmp = if one_range {
                    interval_key_compare(&ak, &bk, op)?
                } else {
                    self.relate(&ak, &bk, op)?
                };
                if !key_cmp.is_eq() {
                    return Ok(key_cmp);
                }
            }
            let value_cmp = self.relate(av, bv, op)?;
            if !value_cmp.is_eq() {
                return Ok(value_cmp);
            }
        }
        Ok(Equal)
    }
}

const fn incompatible(left: &Value, right: &Value, operation: Comparison) -> ValueError {
    ValueError::Incompatible {
        operation,
        left: left.kind(),
        right: right.kind(),
    }
}

const fn model_concrete(
    model: ModelType,
    concrete: &Value,
    op: Comparison,
    order: Ordering,
) -> Result<Ordering, ValueError> {
    match (op, model) {
        (Comparison::Equality, ModelType::Typed(_)) => Err(ValueError::TypedModelWithConcrete {
            model,
            concrete: concrete.kind(),
        }),
        _ => Ok(order),
    }
}

fn interval_key_compare(
    left: &Value,
    right: &Value,
    operation: Comparison,
) -> Result<Ordering, ValueError> {
    let convert = |value: &Value| {
        value.as_int().ok_or_else(|| ValueError::IntervalKey {
            operation,
            actual: value.kind(),
        })
    };
    let a = convert(left)?;
    let b = convert(right)?;
    Ok(match operation {
        Comparison::Equality => a.cmp(&b),
        Comparison::Ordering => a.wrapping_sub(b).cmp(&0),
    })
}
