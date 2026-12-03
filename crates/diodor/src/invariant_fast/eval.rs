use diodor_values::{Enumeration, Kind, Native, Value};

use super::const_set::{
    elem_in_const_set, elem_in_const_set_spec, elem_in_const_set_spec_incremental,
    elem_in_func_set, elem_in_func_set_incremental, elem_in_record_set, elem_in_record_set_union,
    eval_slot_subset_const_set, eval_slot_subset_pred, eval_slot_subset_pred_incremental,
    explicit_set_appended_tail, fast_eq_checked, proved_not_in_normalized_set,
};
use super::{
    ConstSetFilterLeNeSpec, DagVertexTypeSpec, FastInvCheck, FlatNotExistsDistinctPairSpec,
    ForAllFuncInIntRangeSpec, ForAllFuncLenLeSpec, ForAllNestedFuncLenLeSpec,
    ForAllPairFuncSeqPrefixSpec, ForAllPairNotBothEqSpec, ForAllRoundLogContainsSpec,
    ForAllSetPairFieldSpec, NotExistsDistinctPairSpec, SlotsNotBothEqSpec,
};

#[inline]
fn slot_val(slots: &[Option<Value>], slot: usize) -> Option<&Value> {
    slots.get(slot).and_then(Option::as_ref)
}

impl FastInvCheck {
    /// Returns `true` for compound single-slot checks (or partial `\/` short-circuits)
    /// whose evaluation cost warrants worker-local `Value` memoization when packed
    /// rows widen past `u8`.
    #[must_use]
    pub(crate) const fn wants_value_cache(&self) -> bool {
        matches!(
            self,
            Self::SlotEqConst { .. }
                | Self::SlotInFuncSet { .. }
                | Self::SlotSubsetFuncSet { .. }
                | Self::SlotSubsetRecordSet { .. }
                | Self::SlotSubsetRecordSetUnion { .. }
                | Self::ForAllFuncLenLeConst(_)
                | Self::ForAllPairNotBothEqConst(_)
                | Self::SlotsNotBothEqConst(_)
                | Self::ForAllNestedFuncLenLeConst(_)
                | Self::ForAllSetPairFieldImpliesFieldEq(_)
                | Self::ForAllPairTupleInSlot { .. }
                | Self::NotExistsDistinctPairEqAndConst(_)
                | Self::FlatNotExistsDistinctPairEqAndConst(_)
                | Self::SlotSeqPrefixCompatible { .. }
                | Self::SlotSeqContainsConst { .. }
        )
    }

    /// Returns the 4 state slots read by set-filter invariant checks when all
    /// four fit in `u8`, enabling zero-contention thread-local `u8` verdict caching.
    #[must_use]
    pub(crate) fn set_filter_slots(&self) -> Option<[u8; 4]> {
        let [a, b, c, d] = match self {
            Self::SetFilterLeSubset {
                domain_slot,
                fn_slot,
                bound_slot,
                target_slot,
            } => [*domain_slot, *fn_slot, *bound_slot, *target_slot],
            Self::ConstSetFilterLeNeSubset(spec) => [
                spec.fn_le_slot,
                spec.bound_slot,
                spec.fn_ne_slot,
                spec.target_slot,
            ],
            _ => return None,
        };
        Some([
            u8::try_from(a).ok()?,
            u8::try_from(b).ok()?,
            u8::try_from(c).ok()?,
            u8::try_from(d).ok()?,
        ])
    }

    /// Returns `true` only when the predicate is guaranteed to hold with no
    /// TLC error; returns `false` on violation or any unexpected type/domain.
    #[inline]
    pub(crate) fn eval_proved(&self, slots: &[Option<Value>], native: Native<'_>) -> bool {
        self.eval_proved_by(|slot| slot_val(slots, slot), native)
    }

    /// Evaluates the predicate to `Some(true)` or `Some(false)` when guaranteed
    /// error-free, or `None` to fall back to general evaluation.
    #[inline]
    pub(crate) fn eval_bool(&self, slots: &[Option<Value>], native: Native<'_>) -> Option<bool> {
        self.eval_bool_by(|slot| slot_val(slots, slot), native)
    }

    /// Generalized [`Self::eval_bool`] reading state slots through `get`.
    #[inline]
    pub(crate) fn eval_bool_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> Option<bool> {
        match self {
            Self::SlotIntLeConst { slot, hi } => {
                get(*slot).and_then(Value::as_int).map(|n| n <= *hi)
            }
            Self::SlotSeqLenLeConst { slot, max_len } => get(*slot)
                .and_then(Value::seq_len)
                .map(|len| len <= *max_len),
            Self::ForAllFuncLeConst {
                slot,
                domain,
                bound,
            } => get(*slot).and_then(|func| eval_forall_func_le_opt(func, domain, *bound, native)),
            Self::ForAllFuncLenLeConst(spec) => {
                get(spec.slot).and_then(|func| eval_forall_func_len_le_opt(func, spec, native))
            }
            _ => self.eval_proved_by(get, native).then_some(true),
        }
    }

    /// Incremental [`Self::eval_bool`] when `parent_slots` is known to have
    /// satisfied this invariant with zero errors.
    #[inline]
    pub(crate) fn eval_bool_incremental(
        &self,
        parent_slots: &[Option<Value>],
        slots: &[Option<Value>],
        native: Native<'_>,
    ) -> Option<bool> {
        self.eval_bool_incremental_by(
            |slot| slot_val(parent_slots, slot),
            |slot| slot_val(slots, slot),
            native,
        )
    }

    /// Generalized [`Self::eval_bool_incremental`] reading parent and child
    /// slots through closures.
    #[inline]
    pub(crate) fn eval_bool_incremental_by<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value> + Copy,
        native: Native<'_>,
    ) -> Option<bool> {
        match self {
            Self::SlotIntLeConst { slot, hi } => {
                get(*slot).and_then(Value::as_int).map(|n| n <= *hi)
            }
            Self::SlotSeqLenLeConst { slot, max_len } => get(*slot)
                .and_then(Value::seq_len)
                .map(|len| len <= *max_len),
            Self::ForAllFuncLeConst { .. } | Self::ForAllFuncLenLeConst(_) => {
                if self.eval_proved_incremental(parent_get, get, native) {
                    Some(true)
                } else {
                    self.eval_bool_by(get, native)
                }
            }
            _ => self
                .eval_proved_incremental(parent_get, get, native)
                .then_some(true),
        }
    }

    /// Incremental [`Self::eval_proved_by`] when the parent state read via
    /// `parent_get` is known to have satisfied this invariant with zero errors.
    ///
    /// For grow-only explicit sets (`new_raw` has `old_raw` as an exact
    /// `same_representation` prefix), checks only the newly appended elements.
    /// For fixed-domain functions, skips unchanged branches and rechecks only
    /// changed branches, falling back to full evaluation on key misalignment.
    #[inline]
    pub(crate) fn eval_proved_incremental<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotInFuncSet { .. }
            | Self::SlotInConstSpec { .. }
            | Self::ForAllNestedFuncLenLeConst(_)
            | Self::ForAllFuncLeConst { .. }
            | Self::ForAllFuncLenLeConst(_)
            | Self::ForAllFuncInIntRange(_) => {
                self.eval_func_proved_incremental(parent_get, get, native)
            }
            Self::ForAllPairTupleInSlot {
                edge_slot,
                vertex_slot,
            } => matches!(
                (get(*edge_slot), get(*vertex_slot)),
                (Some(edges), Some(verts))
                    if eval_pair_tuples_in_slot_incremental(
                        (parent_get(*edge_slot), parent_get(*vertex_slot)),
                        (edges, verts),
                        native,
                    )
            ),
            Self::ForAllDagVertexTypedAndChildrenPrevRound(spec) => matches!(
                (get(spec.vertex_slot), get(spec.edge_slot)),
                (Some(vs), Some(es))
                    if eval_dag_vertex_type_check_incremental(
                        (parent_get(spec.vertex_slot), parent_get(spec.edge_slot)),
                        (vs, es),
                        spec,
                        native,
                    )
            ),
            Self::SlotSubsetConstSet { .. }
            | Self::SlotSubsetRecordSet { .. }
            | Self::SlotSubsetRecordSetUnion { .. }
            | Self::SlotSubsetFuncSet { .. }
            | Self::SlotSubsetConstSpec { .. } => {
                self.eval_subset_proved_incremental(parent_get, get, native)
            }
            Self::SlotEqConstOrExistsRecInSet(spec) => {
                eval_slot_eq_const_or_exists_rec_incremental(spec, parent_get, get, native)
            }
            Self::ForAllSetPairFieldImpliesFieldEq(_)
            | Self::ForAllPairFuncSeqPrefixCompatible(_)
            | Self::ForAllRoundLogContains(_) => {
                self.eval_forall_extra_incremental(parent_get, get, native)
            }
            _ => self.eval_proved_by(get, native),
        }
    }

    fn eval_forall_extra_incremental<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::ForAllSetPairFieldImpliesFieldEq(spec) => get(spec.slot).is_some_and(|set| {
                eval_set_pair_field_implies_eq_incremental(parent_get(spec.slot), set, spec, native)
            }),
            Self::ForAllPairFuncSeqPrefixCompatible(spec) => get(spec.slot).is_some_and(|func| {
                eval_forall_pair_func_seq_prefix_incremental(
                    parent_get(spec.slot),
                    func,
                    spec,
                    native,
                )
            }),
            Self::ForAllRoundLogContains(spec) => matches!(
                (get(spec.round_slot), get(spec.log_slot)),
                (Some(round_fn), Some(log_fn))
                    if eval_forall_round_log_contains_incremental(
                        (parent_get(spec.round_slot), parent_get(spec.log_slot)),
                        (round_fn, log_fn),
                        spec,
                        native,
                    )
            ),
            _ => false,
        }
    }

    fn eval_subset_proved_incremental<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotSubsetConstSet { slot, elems } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred_incremental(parent_get(*slot), set, native, |v| {
                    elem_in_const_set(v, elems, native)
                })
            }),
            Self::SlotSubsetRecordSet { slot, fields } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred_incremental(parent_get(*slot), set, native, |v| {
                    elem_in_record_set(v, fields, native)
                })
            }),
            Self::SlotSubsetRecordSetUnion { slot, variants } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred_incremental(parent_get(*slot), set, native, |v| {
                    elem_in_record_set_union(v, variants, native)
                })
            }),
            Self::SlotSubsetFuncSet {
                slot,
                domain,
                range,
            } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred_incremental(parent_get(*slot), set, native, |v| {
                    elem_in_func_set(v, domain, range, native)
                })
            }),
            Self::SlotSubsetConstSpec { slot, spec } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred_incremental(parent_get(*slot), set, native, |v| {
                    elem_in_const_set_spec(v, spec, native)
                })
            }),
            _ => false,
        }
    }

    fn eval_func_proved_incremental<'a>(
        &self,
        parent_get: impl Fn(usize) -> Option<&'a Value>,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotInFuncSet {
                slot,
                domain,
                range,
            } => get(*slot).is_some_and(|v| match parent_get(*slot) {
                Some(old) => elem_in_func_set_incremental(old, v, domain, range, native),
                None => elem_in_func_set(v, domain, range, native),
            }),
            Self::SlotInConstSpec { slot, spec } => {
                get(*slot).is_some_and(|v| match parent_get(*slot) {
                    Some(old) => elem_in_const_set_spec_incremental(old, v, spec, native),
                    None => elem_in_const_set_spec(v, spec, native),
                })
            }
            Self::ForAllNestedFuncLenLeConst(spec) => {
                get(spec.slot).is_some_and(|func| match parent_get(spec.slot) {
                    Some(old) => {
                        eval_forall_nested_func_len_le_incremental(old, func, spec, native)
                    }
                    None => eval_forall_nested_func_len_le(func, spec, native),
                })
            }
            Self::ForAllFuncLeConst {
                slot,
                domain,
                bound,
            } => get(*slot).is_some_and(|func| match parent_get(*slot) {
                Some(old) => eval_forall_func_le_incremental(old, func, domain, *bound, native),
                None => eval_forall_func_le(func, domain, *bound, native),
            }),
            Self::ForAllFuncLenLeConst(spec) => {
                get(spec.slot).is_some_and(|func| match parent_get(spec.slot) {
                    Some(old) => eval_forall_func_len_le_incremental(old, func, spec, native),
                    None => eval_forall_func_len_le(func, spec, native),
                })
            }
            Self::ForAllFuncInIntRange(spec) => {
                get(spec.slot).is_some_and(|func| match parent_get(spec.slot) {
                    Some(old) => eval_forall_func_in_int_range_incremental(old, func, spec, native),
                    None => eval_forall_func_in_int_range(func, spec, native),
                })
            }
            _ => self.eval_proved_by(get, native),
        }
    }

    /// Generalized [`Self::eval_proved`] reading state slots through `get`
    /// (allowing zero-clone evaluation directly on packed dictionary rows).
    #[inline]
    pub(crate) fn eval_proved_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotIntLeSlot { left, right } => matches!(
                (
                    get(*left).and_then(Value::as_int),
                    get(*right).and_then(Value::as_int),
                ),
                (Some(a), Some(b)) if a <= b
            ),
            Self::SlotIntLeConst { slot, hi } => {
                get(*slot).and_then(Value::as_int).is_some_and(|n| n <= *hi)
            }
            Self::SlotSeqLenLeConst { slot, max_len } => get(*slot)
                .and_then(Value::seq_len)
                .is_some_and(|len| len <= *max_len),
            Self::SlotEqSlot { left, right } => matches!(
                (get(*left), get(*right)),
                (Some(a), Some(b)) if native.eq(a, b).ok() == Some(true)
            ),
            Self::SlotEqConst { slot, value } => {
                get(*slot).is_some_and(|v| fast_eq_checked(v, value, native) == Some(true))
            }
            Self::SlotFieldEqConst { slot, field, value } => {
                get(*slot)
                    .and_then(|rec| native.field(rec, field).ok())
                    .and_then(|v| native.eq(v, value).ok())
                    == Some(true)
            }
            Self::SlotIsBool { slot } => get(*slot).and_then(Value::as_bool).is_some(),
            Self::ConstNotInSlot { slot, elem } => get(*slot)
                .is_some_and(|s| s.is_empty_set() || proved_not_in_normalized_set(s, elem, native)),
            Self::SlotInIntRange { slot, lo, hi } => get(*slot)
                .and_then(Value::as_int)
                .is_some_and(|n| n >= *lo && n <= *hi),
            Self::SlotInConstSet { slot, elems } => {
                get(*slot).is_some_and(|v| elem_in_const_set(v, elems, native))
            }
            Self::SlotSubsetConstSet { slot, elems } => {
                get(*slot).is_some_and(|set| eval_slot_subset_const_set(set, elems, native))
            }
            Self::SlotInRecordSet { slot, fields } => {
                get(*slot).is_some_and(|v| elem_in_record_set(v, fields, native))
            }
            Self::SlotSubsetRecordSet { slot, fields } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred(set, native, |v| elem_in_record_set(v, fields, native))
            }),
            Self::SlotInFuncSet {
                slot,
                domain,
                range,
            } => get(*slot).is_some_and(|v| elem_in_func_set(v, domain, range, native)),
            Self::SlotSubsetFuncSet {
                slot,
                domain,
                range,
            } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred(set, native, |v| elem_in_func_set(v, domain, range, native))
            }),
            _ => self.eval_extended_proved_by(get, native),
        }
    }

    fn eval_extended_proved_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SetFilterLeSubset {
                domain_slot,
                fn_slot,
                bound_slot,
                target_slot,
            } => eval_set_filter_le_subset(
                (
                    get(*domain_slot),
                    get(*fn_slot),
                    get(*bound_slot),
                    get(*target_slot),
                ),
                native,
            ),
            Self::ConstSetFilterLeNeSubset(spec) => eval_const_set_filter_le_ne_subset(
                (
                    get(spec.fn_le_slot),
                    get(spec.bound_slot),
                    get(spec.fn_ne_slot),
                    get(spec.target_slot),
                ),
                spec,
                native,
            ),
            Self::SlotInRecordSetUnion { slot, variants } => {
                get(*slot).is_some_and(|v| elem_in_record_set_union(v, variants, native))
            }
            Self::SlotSubsetRecordSetUnion { slot, variants } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred(set, native, |v| {
                    elem_in_record_set_union(v, variants, native)
                })
            }),
            Self::ForAllPairNotBothEqConst(spec) => {
                get(spec.slot).is_some_and(|func| eval_forall_pair_not_both_eq(func, spec, native))
            }
            Self::SlotsNotBothEqConst(spec) => eval_slots_not_both_eq(spec, get, native),
            Self::ForAllNestedFuncLenLeConst(spec) => get(spec.slot)
                .is_some_and(|func| eval_forall_nested_func_len_le(func, spec, native)),
            Self::SlotSetCardLeOne { slot } => {
                get(*slot).is_some_and(|set| eval_set_card_le_one(set, native))
            }
            _ => self.eval_forall_extended_proved_by(get, native),
        }
    }

    fn eval_forall_extended_proved_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotIntLeConst { slot, hi } => {
                get(*slot).and_then(Value::as_int).is_some_and(|n| n <= *hi)
            }
            Self::SlotSeqLenLeConst { slot, max_len } => get(*slot)
                .and_then(Value::seq_len)
                .is_some_and(|len| len <= *max_len),
            Self::ForAllFuncLeConst {
                slot,
                domain,
                bound,
            } => get(*slot).is_some_and(|func| eval_forall_func_le(func, domain, *bound, native)),
            Self::ForAllFuncLenLeConst(spec) => {
                get(spec.slot).is_some_and(|func| eval_forall_func_len_le(func, spec, native))
            }
            Self::ForAllFuncInIntRange(spec) => {
                get(spec.slot).is_some_and(|func| eval_forall_func_in_int_range(func, spec, native))
            }
            Self::ForAllSetPairFieldImpliesFieldEq(spec) => {
                get(spec.slot).is_some_and(|set| eval_set_pair_field_implies_eq(set, spec, native))
            }
            Self::ForAllPairTupleInSlot {
                edge_slot,
                vertex_slot,
            } => matches!(
                (get(*edge_slot), get(*vertex_slot)),
                (Some(edges), Some(verts)) if eval_pair_tuples_in_slot(edges, verts, native)
            ),
            Self::SlotInConstSpec { slot, spec } => {
                get(*slot).is_some_and(|v| elem_in_const_set_spec(v, spec, native))
            }
            Self::SlotSubsetConstSpec { slot, spec } => get(*slot).is_some_and(|set| {
                eval_slot_subset_pred(set, native, |v| elem_in_const_set_spec(v, spec, native))
            }),
            Self::NotExistsDistinctPairEqAndConst(spec) => matches!(
                (get(spec.eq_slot), get(spec.const_slot)),
                (Some(eq_fn), Some(const_fn))
                    if eval_not_exists_distinct_pair(eq_fn, const_fn, spec, native)
            ),
            Self::FlatNotExistsDistinctPairEqAndConst(spec) => {
                eval_flat_not_exists_distinct_pair(spec, get, native)
            }
            Self::SlotEqConstOrExistsRecInSet(spec) => {
                eval_slot_eq_const_or_exists_rec(spec, get, native)
            }
            _ => self.eval_dag_seq_proved_by(get, native),
        }
    }

    fn eval_dag_seq_proved_by<'a>(
        &self,
        get: impl Fn(usize) -> Option<&'a Value>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::ForAllPairFuncSeqPrefixCompatible(spec) => get(spec.slot)
                .is_some_and(|func| eval_forall_pair_func_seq_prefix(func, spec, native)),
            Self::SlotSeqPrefixCompatible { left, right } => matches!(
                (get(*left), get(*right)),
                (Some(a), Some(b)) if eval_slot_seq_prefix_compatible(a, b, native)
            ),
            Self::SlotSeqContainsConst { slot, target } => {
                get(*slot).is_some_and(|seq| eval_slot_seq_contains_const(seq, target, native))
            }
            Self::ForAllDagVertexTypedAndChildrenPrevRound(spec) => matches!(
                (get(spec.vertex_slot), get(spec.edge_slot)),
                (Some(vs), Some(es)) if eval_dag_vertex_type_check(vs, es, spec, native)
            ),
            Self::ForAllRoundLogContains(spec) => matches!(
                (get(spec.round_slot), get(spec.log_slot)),
                (Some(round_fn), Some(log_fn))
                    if eval_forall_round_log_contains(round_fn, log_fn, spec, native)
            ),
            _ => false,
        }
    }
}

fn check_exists_rec_elem(
    elem: &Value,
    target_val: &Value,
    spec: &super::SlotEqConstOrExistsRecSpec,
    native: Native<'_>,
) -> Option<bool> {
    if let Some((tf, tv)) = &spec.tag_filter {
        let field_val = native.field(elem, tf).ok()?;
        if !fast_eq_checked(field_val, tv, native)? {
            return Some(false);
        }
    }
    let vf = native.field(elem, &spec.val_field).ok()?;
    let inf = native.field(elem, &spec.in_field).ok()?;
    let val_eq = fast_eq_checked(vf, target_val, native)?;
    let in_ok = elem_in_const_set(inf, &spec.in_elems, native);
    Some(val_eq && in_ok)
}

fn eval_slot_eq_const_or_exists_rec<'a>(
    spec: &super::SlotEqConstOrExistsRecSpec,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> bool {
    let Some(val) = get(spec.slot) else {
        return false;
    };
    if fast_eq_checked(val, &spec.eq_val, native) == Some(true) {
        return true;
    }
    let Some(set) = get(spec.set_slot) else {
        return false;
    };
    let Some(raw) = set.explicit_set_raw() else {
        return false;
    };
    let mut found = false;
    for elem in raw {
        let Some(matched) = check_exists_rec_elem(elem, val, spec, native) else {
            return false;
        };
        found |= matched;
    }
    found
}

fn eval_slot_eq_const_or_exists_rec_incremental<'a>(
    spec: &super::SlotEqConstOrExistsRecSpec,
    parent_get: impl Fn(usize) -> Option<&'a Value>,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> bool {
    let Some(val) = get(spec.slot) else {
        return false;
    };
    if fast_eq_checked(val, &spec.eq_val, native) == Some(true) {
        return true;
    }
    if let Some(old_val) = parent_get(spec.slot)
        && old_val.same_representation(val)
        && let (Some(old_set), Some(new_set)) = (parent_get(spec.set_slot), get(spec.set_slot))
        && let (Some(old_raw), Some(new_raw)) =
            (old_set.explicit_set_raw(), new_set.explicit_set_raw())
        && new_raw.len() == old_raw.len() + 1
    {
        let mut i = 0_usize;
        let mut j = 0_usize;
        let mut added: Option<&Value> = None;
        let mut prefix_ok = true;
        while i < old_raw.len() {
            if old_raw[i].ptr_eq(&new_raw[j]) {
                i += 1;
                j += 1;
            } else if added.is_none() {
                added = Some(&new_raw[j]);
                j += 1;
            } else {
                prefix_ok = false;
                break;
            }
        }
        if prefix_ok {
            let new_elem = added.unwrap_or(&new_raw[old_raw.len()]);
            return check_exists_rec_elem(new_elem, val, spec, native).is_some();
        }
    }
    eval_slot_eq_const_or_exists_rec(spec, get, native)
}

fn eval_flat_not_exists_distinct_pair<'a>(
    spec: &FlatNotExistsDistinctPairSpec,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> bool {
    let mut matched = [0_usize; 16];
    let mut count = 0_usize;
    for (i, &cs) in spec.const_slots.iter().enumerate() {
        let Some(val) = get(cs) else {
            return false;
        };
        if fast_eq_checked(val, &spec.const_val, native) == Some(true) {
            if count >= matched.len() {
                return false;
            }
            matched[count] = i;
            count += 1;
        }
    }
    if count <= 1 {
        return true;
    }
    for a in 0..count {
        let Some(va) = get(spec.eq_slots[matched[a]]) else {
            return false;
        };
        for b in (a + 1)..count {
            let Some(vb) = get(spec.eq_slots[matched[b]]) else {
                return false;
            };
            if fast_eq_checked(va, vb, native) != Some(false) {
                return false;
            }
        }
    }
    true
}

pub(super) fn eval_forall_pair_not_both_eq(
    func: &Value,
    spec: &ForAllPairNotBothEqSpec,
    native: Native<'_>,
) -> bool {
    if func.kind() == Kind::Function
        && let Ok(entries) = func.entries()
        && entries.len() == spec.domain.len()
    {
        let (mut saw_a, mut saw_b) = (false, false);
        let mut keys_aligned = true;
        for ((key, val), dom) in entries.into_iter().zip(&spec.domain) {
            if !key.same_representation(dom) && native.eq(&key, dom).ok() != Some(true) {
                keys_aligned = false;
                break;
            }
            let Some(is_a) = fast_eq_checked(val, &spec.val_a, native) else {
                return false;
            };
            let Some(is_b) = fast_eq_checked(val, &spec.val_b, native) else {
                return false;
            };
            saw_a |= is_a;
            saw_b |= is_b;
            if saw_a && saw_b {
                return false;
            }
        }
        if keys_aligned {
            return true;
        }
    }
    let (mut saw_a, mut saw_b) = (false, false);
    for elem in &spec.domain {
        let Ok(val) = native.apply(func, elem) else {
            return false;
        };
        let Some(is_a) = fast_eq_checked(val, &spec.val_a, native) else {
            return false;
        };
        let Some(is_b) = fast_eq_checked(val, &spec.val_b, native) else {
            return false;
        };
        saw_a |= is_a;
        saw_b |= is_b;
        if saw_a && saw_b {
            return false;
        }
    }
    true
}

fn eval_forall_func_le_opt(
    func: &Value,
    domain: &[Value],
    bound: i32,
    native: Native<'_>,
) -> Option<bool> {
    if func.kind() == Kind::Function
        && let Ok(entries) = func.entries()
        && entries.len() == domain.len()
    {
        let mut aligned = true;
        for ((key, val), dom) in entries.into_iter().zip(domain) {
            if !key.same_representation(dom) && native.eq(&key, dom).ok() != Some(true) {
                aligned = false;
                break;
            }
            let n = val.as_int()?;
            if n > bound {
                return Some(false);
            }
        }
        if aligned {
            return Some(true);
        }
    }
    for elem in domain {
        let val = native.apply(func, elem).ok()?.as_int()?;
        if val > bound {
            return Some(false);
        }
    }
    Some(true)
}

fn eval_func_branches_incremental(
    old_func: &Value,
    new_func: &Value,
    mut check_changed: impl FnMut(&Value, &Value) -> bool,
) -> Option<bool> {
    if old_func.same_representation(new_func) {
        return Some(true);
    }
    if old_func.kind() != Kind::Function || new_func.kind() != Kind::Function {
        return None;
    }
    let old_entries = old_func.entries().ok()?;
    let new_entries = new_func.entries().ok()?;
    if old_entries.len() != new_entries.len() {
        return None;
    }
    for ((ok, ov), (nk, nv)) in old_entries.into_iter().zip(new_entries) {
        if !ok.same_representation(&nk) {
            return None;
        }
        if !ov.same_representation(nv) && !check_changed(ov, nv) {
            return Some(false);
        }
    }
    Some(true)
}

fn eval_forall_func_le_incremental(
    old_func: &Value,
    new_func: &Value,
    domain: &[Value],
    bound: i32,
    native: Native<'_>,
) -> bool {
    eval_func_branches_incremental(old_func, new_func, |_, nv| {
        nv.as_int().is_some_and(|n| n <= bound)
    })
    .unwrap_or_else(|| eval_forall_func_le(new_func, domain, bound, native))
}

fn eval_forall_func_len_le_incremental(
    old_func: &Value,
    new_func: &Value,
    spec: &ForAllFuncLenLeSpec,
    native: Native<'_>,
) -> bool {
    eval_func_branches_incremental(old_func, new_func, |_, nv| {
        nv.seq_len().is_some_and(|len| len <= spec.bound)
    })
    .unwrap_or_else(|| eval_forall_func_len_le(new_func, spec, native))
}

fn eval_forall_func_in_int_range_incremental(
    old_func: &Value,
    new_func: &Value,
    spec: &ForAllFuncInIntRangeSpec,
    native: Native<'_>,
) -> bool {
    eval_func_branches_incremental(old_func, new_func, |_, nv| {
        nv.as_int().is_some_and(|n| n >= spec.lo && n <= spec.hi)
    })
    .unwrap_or_else(|| eval_forall_func_in_int_range(new_func, spec, native))
}

fn eval_forall_nested_func_len_le_incremental(
    old_func: &Value,
    new_func: &Value,
    spec: &ForAllNestedFuncLenLeSpec,
    native: Native<'_>,
) -> bool {
    eval_func_branches_incremental(old_func, new_func, |old_inner, new_inner| {
        eval_func_branches_incremental(old_inner, new_inner, |_, new_seq| {
            new_seq
                .as_tuple()
                .is_some_and(|elems| elems.len() <= spec.bound)
        })
        .unwrap_or_else(|| {
            eval_nested_inner_len_le(new_inner, &spec.dom_inner, spec.bound, native) == Some(true)
        })
    })
    .unwrap_or_else(|| eval_forall_nested_func_len_le(new_func, spec, native))
}

fn eval_forall_func_le(func: &Value, domain: &[Value], bound: i32, native: Native<'_>) -> bool {
    eval_forall_func_le_opt(func, domain, bound, native) == Some(true)
}

fn eval_nested_inner_len_le(
    inner: &Value,
    dom_inner: &[Value],
    bound: usize,
    native: Native<'_>,
) -> Option<bool> {
    if inner.kind() != Kind::Function {
        return None;
    }
    let entries = inner.entries().ok()?;
    if entries.len() != dom_inner.len() {
        return None;
    }
    for ((key, seq), dom) in entries.into_iter().zip(dom_inner) {
        if !key.same_representation(dom) && native.eq(&key, dom).ok() != Some(true) {
            return None;
        }
        if seq.as_tuple().is_none_or(|elems| elems.len() > bound) {
            return Some(false);
        }
    }
    Some(true)
}

fn eval_forall_nested_func_len_le(
    func: &Value,
    spec: &ForAllNestedFuncLenLeSpec,
    native: Native<'_>,
) -> bool {
    if func.kind() == Kind::Function
        && let Ok(entries) = func.entries()
        && entries.len() == spec.dom_outer.len()
    {
        let mut aligned = true;
        for ((key, inner), dom) in entries.into_iter().zip(&spec.dom_outer) {
            if !key.same_representation(dom) && native.eq(&key, dom).ok() != Some(true) {
                aligned = false;
                break;
            }
            match eval_nested_inner_len_le(inner, &spec.dom_inner, spec.bound, native) {
                Some(true) => {}
                Some(false) => return false,
                None => {
                    aligned = false;
                    break;
                }
            }
        }
        if aligned {
            return true;
        }
    }
    for p in &spec.dom_outer {
        let Ok(inner) = native.apply(func, p) else {
            return false;
        };
        for q in &spec.dom_inner {
            let Ok(seq) = native.apply(inner, q) else {
                return false;
            };
            if seq.as_tuple().is_none_or(|elems| elems.len() > spec.bound) {
                return false;
            }
        }
    }
    true
}

pub(super) fn eval_set_card_le_one(set: &Value, native: Native<'_>) -> bool {
    if set.kind() != Kind::Set || set.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX) {
        return false;
    }
    if set.is_empty_set() {
        return true;
    }
    let Ok(mut items) = native.enumerate(set, Enumeration::Bindings) else {
        return false;
    };
    let Some(first) = items.next() else {
        return true;
    };
    items.next().is_none() && native.eq(&first, &first).ok() == Some(true)
}

fn eval_forall_func_len_le_opt(
    func: &Value,
    spec: &ForAllFuncLenLeSpec,
    native: Native<'_>,
) -> Option<bool> {
    if func.kind() == Kind::Function
        && let Ok(entries) = func.entries()
        && entries.len() == spec.domain.len()
    {
        let mut aligned = true;
        for ((key, val), dom) in entries.into_iter().zip(&spec.domain) {
            if !key.same_representation(dom) && native.eq(&key, dom).ok() != Some(true) {
                aligned = false;
                break;
            }
            let len = val.seq_len()?;
            if len > spec.bound {
                return Some(false);
            }
        }
        if aligned {
            return Some(true);
        }
    }
    for elem in &spec.domain {
        let seq = native.apply(func, elem).ok()?;
        let len = seq.seq_len()?;
        if len > spec.bound {
            return Some(false);
        }
    }
    Some(true)
}

fn eval_forall_func_len_le(func: &Value, spec: &ForAllFuncLenLeSpec, native: Native<'_>) -> bool {
    eval_forall_func_len_le_opt(func, spec, native) == Some(true)
}

fn eval_forall_func_in_int_range(
    func: &Value,
    spec: &ForAllFuncInIntRangeSpec,
    native: Native<'_>,
) -> bool {
    for elem in &spec.domain {
        let Some(val) = native.apply(func, elem).ok().and_then(Value::as_int) else {
            return false;
        };
        if val < spec.lo || val > spec.hi {
            return false;
        }
    }
    true
}

fn eval_set_pair_field_int_fast<'a>(
    items: impl Iterator<Item = &'a Value>,
    spec: &ForAllSetPairFieldSpec,
    native: Native<'_>,
) -> Option<bool> {
    let mut small_vals = [0_i32; 32];
    let mut small_present = 0_u32;
    let mut overflow: Option<std::collections::HashMap<i32, i32>> = None;
    for item in items {
        let k = native.field(item, &spec.key_field).ok()?.as_int()?;
        let v = native.field(item, &spec.val_field).ok()?.as_int()?;
        if let Ok(idx) = usize::try_from(k)
            && idx < small_vals.len()
        {
            let bit = 1_u32 << idx;
            if (small_present & bit) != 0 {
                if small_vals[idx] != v {
                    return Some(false);
                }
            } else {
                small_present |= bit;
                small_vals[idx] = v;
            }
        } else {
            let map = overflow.get_or_insert_with(std::collections::HashMap::new);
            if let Some(&prev) = map.get(&k) {
                if prev != v {
                    return Some(false);
                }
            } else {
                map.insert(k, v);
            }
        }
    }
    Some(true)
}

fn eval_set_pair_field_pairwise<'a>(
    items: impl Iterator<Item = &'a Value>,
    spec: &ForAllSetPairFieldSpec,
    native: Native<'_>,
) -> bool {
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    for item in items {
        let (Ok(k), Ok(v)) = (
            native.field(item, &spec.key_field),
            native.field(item, &spec.val_field),
        ) else {
            return false;
        };
        for (pk, pv) in &pairs {
            let Some(same_key) = fast_eq_checked(pk, k, native) else {
                return false;
            };
            if same_key && fast_eq_checked(pv, v, native) != Some(true) {
                return false;
            }
        }
        pairs.push((k.clone(), v.clone()));
    }
    true
}

fn eval_set_pair_field_implies_eq(
    set: &Value,
    spec: &ForAllSetPairFieldSpec,
    native: Native<'_>,
) -> bool {
    if set.kind() != Kind::Set || set.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX) {
        return false;
    }
    if set.is_empty_set() {
        return true;
    }
    if let Some(raw) = set.explicit_set_raw() {
        return eval_set_pair_field_int_fast(raw.iter(), spec, native)
            .unwrap_or_else(|| eval_set_pair_field_pairwise(raw.iter(), spec, native));
    }
    let Ok(items) = native.enumerate(set, Enumeration::Bindings) else {
        return false;
    };
    let vec: Vec<Value> = items.collect();
    eval_set_pair_field_int_fast(vec.iter(), spec, native)
        .unwrap_or_else(|| eval_set_pair_field_pairwise(vec.iter(), spec, native))
}

fn eval_set_pair_field_implies_eq_incremental(
    old_set: Option<&Value>,
    set: &Value,
    spec: &ForAllSetPairFieldSpec,
    native: Native<'_>,
) -> bool {
    if let Some(prev) = old_set
        && let Some(new_raw) = set.explicit_set_raw()
        && new_raw.len() >= 8
        && let Some(tail) = explicit_set_appended_tail(prev, set)
    {
        if tail.is_empty() {
            return true;
        }
        let old_len = new_raw.len() - tail.len();
        for (ti, new_item) in tail.iter().enumerate() {
            let (Ok(nk), Ok(nv)) = (
                native.field(new_item, &spec.key_field),
                native.field(new_item, &spec.val_field),
            ) else {
                return false;
            };
            let existing = &new_raw[..old_len + ti];
            if let (Some(nki), Some(nvi)) = (nk.as_int(), nv.as_int()) {
                for other in existing {
                    let (Some(oki), Some(ovi)) = (
                        native
                            .field(other, &spec.key_field)
                            .ok()
                            .and_then(Value::as_int),
                        native
                            .field(other, &spec.val_field)
                            .ok()
                            .and_then(Value::as_int),
                    ) else {
                        return eval_set_pair_field_implies_eq(set, spec, native);
                    };
                    if oki == nki && ovi != nvi {
                        return false;
                    }
                }
            } else {
                for other in existing {
                    let (Ok(ok), Ok(ov)) = (
                        native.field(other, &spec.key_field),
                        native.field(other, &spec.val_field),
                    ) else {
                        return false;
                    };
                    let Some(same_key) = fast_eq_checked(ok, nk, native) else {
                        return false;
                    };
                    if same_key && fast_eq_checked(ov, nv, native) != Some(true) {
                        return false;
                    }
                }
            }
        }
        return true;
    }
    eval_set_pair_field_implies_eq(set, spec, native)
}

#[inline]
fn pair_tuple_in_verts(edge: &Value, verts: &Value, native: Native<'_>) -> bool {
    if let Some(elems) = edge.as_tuple() {
        let [e1, e2] = elems else {
            return false;
        };
        return native.contains(verts, e1).ok() == Some(true)
            && native.contains(verts, e2).ok() == Some(true);
    }
    if edge.kind() != Kind::Tuple {
        return false;
    }
    let Ok(entries) = edge.entries() else {
        return false;
    };
    if entries.len() != 2 {
        return false;
    }
    let mut iter = entries.into_iter();
    let (Some((_, e1)), Some((_, e2))) = (iter.next(), iter.next()) else {
        return false;
    };
    native.contains(verts, e1).ok() == Some(true) && native.contains(verts, e2).ok() == Some(true)
}

fn eval_pair_tuples_in_slot(edges: &Value, verts: &Value, native: Native<'_>) -> bool {
    if edges.kind() != Kind::Set
        || verts.kind() != Kind::Set
        || edges
            .interval_bounds()
            .is_some_and(|(_, hi)| hi == i32::MAX)
    {
        return false;
    }
    if edges.is_empty_set() {
        return true;
    }
    if let Some(raw_edges) = edges.explicit_set_raw() {
        return raw_edges
            .iter()
            .all(|edge| pair_tuple_in_verts(edge, verts, native));
    }
    let Ok(items) = native.enumerate(edges, Enumeration::Bindings) else {
        return false;
    };
    items
        .into_iter()
        .all(|edge| pair_tuple_in_verts(&edge, verts, native))
}

fn eval_pair_tuples_in_slot_incremental(
    (old_edges, old_verts): (Option<&Value>, Option<&Value>),
    (edges, verts): (&Value, &Value),
    native: Native<'_>,
) -> bool {
    if let (Some(prev_e), Some(prev_v)) = (old_edges, old_verts)
        && let Some(edges_tail) = explicit_set_appended_tail(prev_e, edges)
        && (prev_v.same_representation(verts)
            || explicit_set_appended_tail(prev_v, verts).is_some())
    {
        return edges_tail
            .iter()
            .all(|edge| pair_tuple_in_verts(edge, verts, native));
    }
    eval_pair_tuples_in_slot(edges, verts, native)
}

fn eval_not_exists_distinct_pair(
    eq_fn: &Value,
    const_fn: &Value,
    spec: &NotExistsDistinctPairSpec,
    native: Native<'_>,
) -> bool {
    let mut seen: Vec<&Value> = Vec::new();
    for elem in &spec.domain {
        let Ok(cv) = native.apply(const_fn, elem) else {
            return false;
        };
        let Some(is_match) = fast_eq_checked(cv, &spec.const_val, native) else {
            return false;
        };
        if is_match {
            let Ok(ev) = native.apply(eq_fn, elem) else {
                return false;
            };
            for prev in &seen {
                let Some(eq) = fast_eq_checked(prev, ev, native) else {
                    return false;
                };
                if eq {
                    return false;
                }
            }
            seen.push(ev);
        }
    }
    true
}

fn eval_set_filter_le_subset(
    (dom, func, bound_val, target): (
        Option<&Value>,
        Option<&Value>,
        Option<&Value>,
        Option<&Value>,
    ),
    native: Native<'_>,
) -> bool {
    let (Some(dom), Some(func), Some(bound), Some(target)) =
        (dom, func, bound_val.and_then(Value::as_int), target)
    else {
        return false;
    };
    if target.kind() != Kind::Set || dom.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX) {
        return false;
    }
    if dom.is_empty_set() {
        return true;
    }
    let Ok(elems) = native.enumerate(dom, Enumeration::Bindings) else {
        return false;
    };
    let mut accepted_kind: Option<Kind> = None;
    for elem in elems {
        let Some(val) = native.apply(func, &elem).ok().and_then(Value::as_int) else {
            return false;
        };
        if val <= bound {
            let kind = elem.kind();
            if !matches!(kind, Kind::Int | Kind::String | Kind::Bool | Kind::Model)
                || accepted_kind.is_some_and(|prev| prev != kind)
            {
                return false;
            }
            accepted_kind = Some(kind);
            if native.contains(target, &elem).ok() != Some(true) {
                return false;
            }
        }
    }
    true
}

fn eval_slots_not_both_eq<'a>(
    spec: &SlotsNotBothEqSpec,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> bool {
    let mut has_a = false;
    let mut has_b = false;
    for &slot in &spec.slots {
        let Some(val) = get(slot) else {
            return false;
        };
        let Some(eq_a) = fast_eq_checked(val, &spec.val_a, native) else {
            return false;
        };
        let Some(eq_b) = fast_eq_checked(val, &spec.val_b, native) else {
            return false;
        };
        has_a |= eq_a;
        has_b |= eq_b;
    }
    !(has_a && has_b)
}

fn eval_const_set_filter_le_ne_subset(
    (time_fn, bound_val, state_fn, target): (
        Option<&Value>,
        Option<&Value>,
        Option<&Value>,
        Option<&Value>,
    ),
    spec: &ConstSetFilterLeNeSpec,
    native: Native<'_>,
) -> bool {
    let (Some(time_fn), Some(bound), Some(state_fn), Some(target)) =
        (time_fn, bound_val.and_then(Value::as_int), state_fn, target)
    else {
        return false;
    };
    if target.kind() != Kind::Set {
        return false;
    }
    for elem in &spec.domain {
        let Some(val) = native.apply(time_fn, elem).ok().and_then(Value::as_int) else {
            return false;
        };
        if val <= bound {
            let Ok(st) = native.apply(state_fn, elem) else {
                return false;
            };
            let Ok(is_eq) = native.eq(st, &spec.ne_val) else {
                return false;
            };
            if !is_eq && native.contains(target, elem).ok() != Some(true) {
                return false;
            }
        }
    }
    true
}

fn eval_slot_seq_prefix_compatible(a: &Value, b: &Value, native: Native<'_>) -> bool {
    if a.same_representation(b) {
        return a.kind() == Kind::Tuple && a.seq_len().is_some();
    }
    if let (Some(sa), Some(sb)) = (a.as_tuple(), b.as_tuple()) {
        return sa
            .iter()
            .zip(sb.iter())
            .all(|(x, y)| fast_eq_checked(x, y, native) == Some(true));
    }
    if a.kind() != Kind::Tuple || b.kind() != Kind::Tuple {
        return false;
    }
    let (Ok(ea), Ok(eb)) = (a.entries(), b.entries()) else {
        return false;
    };
    ea.zip(eb)
        .all(|((_, x), (_, y))| fast_eq_checked(x, y, native) == Some(true))
}

fn eval_slot_seq_contains_const(seq: &Value, target: &Value, native: Native<'_>) -> bool {
    if let Some(elems) = seq.as_tuple() {
        for elem in elems {
            match fast_eq_checked(elem, target, native) {
                Some(true) => return true,
                Some(false) => {}
                None => return false,
            }
        }
        return false;
    }
    if seq.kind() != Kind::Tuple {
        return false;
    }
    let Ok(entries) = seq.entries() else {
        return false;
    };
    for (_, elem) in entries {
        match fast_eq_checked(elem, target, native) {
            Some(true) => return true,
            Some(false) => {}
            None => return false,
        }
    }
    false
}

fn eval_forall_pair_func_seq_prefix(
    func: &Value,
    spec: &ForAllPairFuncSeqPrefixSpec,
    native: Native<'_>,
) -> bool {
    let mut borrowed: Vec<&[Value]> = Vec::with_capacity(spec.domain.len());
    let mut all_tuples = true;
    for d in &spec.domain {
        let Ok(seq) = native.apply(func, d) else {
            return false;
        };
        if let Some(elems) = seq.as_tuple() {
            borrowed.push(elems);
        } else {
            all_tuples = false;
            break;
        }
    }
    if all_tuples {
        let Some(&longest) = borrowed.iter().max_by_key(|s| s.len()) else {
            return true;
        };
        return borrowed.iter().all(|s| {
            s.iter()
                .zip(longest.iter())
                .all(|(x, y)| fast_eq_checked(x, y, native) == Some(true))
        });
    }
    let mut seqs: Vec<Vec<Value>> = Vec::with_capacity(spec.domain.len());
    for d in &spec.domain {
        let Ok(seq) = native.apply(func, d) else {
            return false;
        };
        if seq.kind() != Kind::Tuple {
            return false;
        }
        let Ok(entries) = seq.entries() else {
            return false;
        };
        seqs.push(entries.into_iter().map(|(_, v)| v.clone()).collect());
    }
    let Some(longest) = seqs.iter().max_by_key(|s| s.len()) else {
        return true;
    };
    seqs.iter().all(|s| {
        s.iter()
            .zip(longest.iter())
            .all(|(x, y)| fast_eq_checked(x, y, native) == Some(true))
    })
}

fn eval_forall_pair_func_seq_prefix_incremental(
    old_func: Option<&Value>,
    func: &Value,
    spec: &ForAllPairFuncSeqPrefixSpec,
    native: Native<'_>,
) -> bool {
    if let Some(prev) = old_func {
        if prev.same_representation(func) {
            return true;
        }
        if prev.kind() == Kind::Function
            && func.kind() == Kind::Function
            && let (Ok(old_e), Ok(new_e)) = (prev.entries(), func.entries())
            && old_e.len() == spec.domain.len()
            && new_e.len() == spec.domain.len()
        {
            let mut changed_vals: Vec<&[Value]> = Vec::new();
            let mut all_vals: Vec<&[Value]> = Vec::with_capacity(spec.domain.len());
            let mut aligned = true;
            for (((ok, ov), (nk, nv)), dom) in old_e.into_iter().zip(new_e).zip(&spec.domain) {
                if !ok.same_representation(&nk)
                    || (!ok.same_representation(dom) && native.eq(&ok, dom).ok() != Some(true))
                {
                    aligned = false;
                    break;
                }
                let Some(seq) = nv.as_tuple() else {
                    aligned = false;
                    break;
                };
                if !ov.same_representation(nv) {
                    changed_vals.push(seq);
                }
                all_vals.push(seq);
            }
            if aligned {
                return changed_vals.iter().all(|&chg| {
                    all_vals.iter().all(|&other| {
                        chg.iter()
                            .zip(other.iter())
                            .all(|(x, y)| fast_eq_checked(x, y, native) == Some(true))
                    })
                });
            }
        }
    }
    eval_forall_pair_func_seq_prefix(func, spec, native)
}

#[inline]
fn vertex_round(v: &Value) -> Option<i32> {
    if let Some(elems) = v.as_tuple() {
        return match elems {
            [] => Some(0),
            [_, r] => r.as_int(),
            _ => None,
        };
    }
    if v.kind() != Kind::Tuple {
        return None;
    }
    let mut it = v.entries().ok()?;
    match (it.next(), it.next(), it.next()) {
        (None, _, _) => Some(0),
        (Some(_), Some((_, r)), None) => r.as_int(),
        _ => None,
    }
}

#[inline]
fn dag_vertex_valid(v: &Value, nodes: &[Value], native: Native<'_>) -> bool {
    if let Some(elems) = v.as_tuple() {
        return match elems {
            [] => true,
            [node, round] => {
                elem_in_const_set(node, nodes, native) && round.as_int().is_some_and(|r| r >= 1)
            }
            _ => false,
        };
    }
    if v.kind() != Kind::Tuple {
        return false;
    }
    let Ok(entries) = v.entries() else {
        return false;
    };
    let mut it = entries.into_iter();
    match (it.next(), it.next(), it.next()) {
        (None, _, _) => true,
        (Some((_, node)), Some((_, round)), None) => {
            elem_in_const_set(node, nodes, native) && round.as_int().is_some_and(|r| r >= 1)
        }
        _ => false,
    }
}

#[inline]
fn dag_edge_valid(e: &Value, vs: &Value, nodes: &[Value], native: Native<'_>) -> bool {
    let (first, second) = if let Some(elems) = e.as_tuple() {
        let [a, b] = elems else {
            return false;
        };
        (a, b)
    } else {
        if e.kind() != Kind::Tuple {
            return false;
        }
        let Ok(entries) = e.entries() else {
            return false;
        };
        let mut it = entries.into_iter();
        let (Some((_, a)), Some((_, b)), None) = (it.next(), it.next(), it.next()) else {
            return false;
        };
        (a, b)
    };
    let Some(ra) = vertex_round(first) else {
        return false;
    };
    if ra == 0 {
        return true;
    }
    if vertex_round(second) == ra.checked_sub(1)
        && dag_vertex_valid(first, nodes, native)
        && dag_vertex_valid(second, nodes, native)
    {
        return true;
    }
    let (Ok(has_a), Ok(has_b)) = (native.contains(vs, first), native.contains(vs, second)) else {
        return false;
    };
    !(has_a && has_b && vertex_round(second) != ra.checked_sub(1))
}

fn eval_dag_edges(es: &Value, vs: &Value, nodes: &[Value], native: Native<'_>) -> bool {
    if let Some(raw_edges) = es.explicit_set_raw() {
        return raw_edges
            .iter()
            .all(|e| dag_edge_valid(e, vs, nodes, native));
    }
    let Ok(edges) = native.enumerate(es, Enumeration::Bindings) else {
        return false;
    };
    edges
        .into_iter()
        .all(|e| dag_edge_valid(&e, vs, nodes, native))
}

fn eval_dag_vertex_type_check(
    vs: &Value,
    es: &Value,
    spec: &DagVertexTypeSpec,
    native: Native<'_>,
) -> bool {
    if vs.kind() != Kind::Set
        || es.kind() != Kind::Set
        || vs.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX)
        || es.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX)
    {
        return false;
    }
    let verts_ok = if let Some(raw_vs) = vs.explicit_set_raw() {
        raw_vs
            .iter()
            .all(|v| dag_vertex_valid(v, &spec.nodes, native))
    } else {
        let Ok(verts) = native.enumerate(vs, Enumeration::Bindings) else {
            return false;
        };
        verts
            .into_iter()
            .all(|v| dag_vertex_valid(&v, &spec.nodes, native))
    };
    verts_ok && eval_dag_edges(es, vs, &spec.nodes, native)
}

fn eval_dag_vertex_type_check_incremental(
    (old_verts, old_edges): (Option<&Value>, Option<&Value>),
    (vs, es): (&Value, &Value),
    spec: &DagVertexTypeSpec,
    native: Native<'_>,
) -> bool {
    if vs.kind() != Kind::Set
        || es.kind() != Kind::Set
        || vs.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX)
        || es.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX)
    {
        return false;
    }
    let vs_unchanged = old_verts.is_some_and(|prev| prev.same_representation(vs));
    let mut vs_grew_only = vs_unchanged;
    if !vs_unchanged {
        let verts_ok = if let Some(prev_vs) = old_verts
            && let Some(vs_tail) = explicit_set_appended_tail(prev_vs, vs)
        {
            vs_grew_only = true;
            vs_tail
                .iter()
                .all(|v| dag_vertex_valid(v, &spec.nodes, native))
        } else if let Some(raw_vs) = vs.explicit_set_raw() {
            raw_vs
                .iter()
                .all(|v| dag_vertex_valid(v, &spec.nodes, native))
        } else {
            return eval_dag_vertex_type_check(vs, es, spec, native);
        };
        if !verts_ok {
            return false;
        }
    }
    if (vs_unchanged || (vs_grew_only && spec.edges_in_verts_invariant))
        && let Some(prev_es) = old_edges
        && let Some(es_tail) = explicit_set_appended_tail(prev_es, es)
    {
        return es_tail
            .iter()
            .all(|e| dag_edge_valid(e, vs, &spec.nodes, native));
    }
    eval_dag_edges(es, vs, &spec.nodes, native)
}

fn eval_forall_round_log_contains_incremental(
    (old_round, old_log): (Option<&Value>, Option<&Value>),
    (round_fn, log_fn): (&Value, &Value),
    spec: &ForAllRoundLogContainsSpec,
    native: Native<'_>,
) -> bool {
    let (Some(pr), Some(pl)) = (old_round, old_log) else {
        return eval_forall_round_log_contains(round_fn, log_fn, spec, native);
    };
    if pr.same_representation(round_fn) && pl.same_representation(log_fn) {
        return true;
    }
    for d in &spec.domain {
        let (Ok(old_r), Ok(new_r)) = (native.apply(pr, d), native.apply(round_fn, d)) else {
            return false;
        };
        let (Ok(old_l), Ok(new_l)) = (native.apply(pl, d), native.apply(log_fn, d)) else {
            return false;
        };
        if old_r.same_representation(new_r) && old_l.same_representation(new_l) {
            continue;
        }
        let Some(r) = new_r.as_int() else {
            return false;
        };
        let mut seq_entries: Option<Vec<Value>> = None;
        for (min_round, target) in &spec.checks {
            if r < *min_round {
                continue;
            }
            let elems = if let Some(elems) = &seq_entries {
                elems
            } else {
                if new_l.kind() != Kind::Tuple {
                    return false;
                }
                let Ok(entries) = new_l.entries() else {
                    return false;
                };
                seq_entries.insert(entries.into_iter().map(|(_, v)| v.clone()).collect())
            };
            if !elems
                .iter()
                .any(|e| fast_eq_checked(e, target, native) == Some(true))
            {
                return false;
            }
        }
    }
    true
}

fn eval_forall_round_log_contains(
    round_fn: &Value,
    log_fn: &Value,
    spec: &ForAllRoundLogContainsSpec,
    native: Native<'_>,
) -> bool {
    for d in &spec.domain {
        let Some(r) = native.apply(round_fn, d).ok().and_then(Value::as_int) else {
            return false;
        };
        let mut seq_entries: Option<Vec<Value>> = None;
        for (min_round, target) in &spec.checks {
            if r < *min_round {
                continue;
            }
            let elems = if let Some(elems) = &seq_entries {
                elems
            } else {
                let Ok(seq) = native.apply(log_fn, d) else {
                    return false;
                };
                if seq.kind() != Kind::Tuple {
                    return false;
                }
                let Ok(entries) = seq.entries() else {
                    return false;
                };
                seq_entries.insert(entries.into_iter().map(|(_, v)| v.clone()).collect())
            };
            if !elems
                .iter()
                .any(|e| fast_eq_checked(e, target, native) == Some(true))
            {
                return false;
            }
        }
    }
    true
}
