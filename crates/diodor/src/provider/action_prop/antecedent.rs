use std::sync::Arc;

use diodor_values::{Kind, ModelType, Native, Value};

pub(super) const SAFE_INT_LIMIT: i32 = 1_000_000;
pub(super) const MAX_DOMAIN_ELEMS: usize = 256;
pub(super) const MAX_EXPANSION_DEPTH: usize = 12;

#[derive(Debug)]
pub(in crate::provider) struct AntecedentPrefilter {
    pub(super) vacuously_true: bool,
    pub(super) checks: Vec<GuardedAntecedentCheck>,
}

#[derive(Clone, Copy)]
enum NextSlots<'a> {
    Owned(&'a [Option<Value>]),
    Borrowed(&'a [Option<&'a Value>]),
}

impl<'a> NextSlots<'a> {
    #[inline]
    fn get(self, slot: usize) -> Option<&'a Value> {
        match self {
            Self::Owned(s) => s.get(slot)?.as_ref(),
            Self::Borrowed(s) => s.get(slot).copied().flatten(),
        }
    }
}

impl AntecedentPrefilter {
    pub(super) fn unchanged_mask(&self) -> u64 {
        let mut mask = 0_u64;
        for guarded in &self.checks {
            match &guarded.check {
                AntecedentCheck::UnchangedSlots { mask: m, .. } => mask |= *m,
                AntecedentCheck::RangeBranchGuard {
                    else_unchanged_mask,
                    ..
                } => mask |= *else_unchanged_mask,
                _ => {}
            }
        }
        mask
    }

    #[inline]
    pub(super) fn proves_antecedent_false(
        &self,
        from_slots: &[Option<Value>],
        next_slots: &[Option<Value>],
        changed_mask: Option<u64>,
        native: Native<'_>,
    ) -> bool {
        self.proves_antecedent_false_view(
            from_slots,
            NextSlots::Owned(next_slots),
            changed_mask,
            native,
        )
    }

    #[inline]
    pub(super) fn proves_antecedent_false_borrowed(
        &self,
        from_slots: &[Option<Value>],
        next_slots: &[Option<&Value>],
        changed_mask: Option<u64>,
        native: Native<'_>,
    ) -> bool {
        self.proves_antecedent_false_view(
            from_slots,
            NextSlots::Borrowed(next_slots),
            changed_mask,
            native,
        )
    }

    #[inline]
    fn proves_antecedent_false_view(
        &self,
        from_slots: &[Option<Value>],
        next_slots: NextSlots<'_>,
        changed_mask: Option<u64>,
        native: Native<'_>,
    ) -> bool {
        if self.vacuously_true {
            return true;
        }
        for guarded in &self.checks {
            if guarded
                .check
                .is_definitely_false(from_slots, next_slots, changed_mask, native)
                && guarded
                    .preconds
                    .iter()
                    .all(|p| p.holds(from_slots, next_slots, native))
            {
                return true;
            }
        }
        false
    }
}

#[derive(Debug)]
pub(super) struct GuardedAntecedentCheck {
    pub(super) preconds: Vec<SlotPrecond>,
    pub(super) check: AntecedentCheck,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SlotPrecond {
    Bool {
        slot: usize,
        primed: bool,
    },
    SafeInt {
        slot: usize,
        primed: bool,
    },
    NonNegSafeInt {
        slot: usize,
        primed: bool,
    },
    SelfEqSafe {
        slot: usize,
        primed: bool,
    },
    ModelArrayRecord {
        slot: usize,
        primed: bool,
        field: Arc<str>,
        min_len: usize,
    },
}

impl SlotPrecond {
    #[inline]
    fn holds(
        &self,
        from_slots: &[Option<Value>],
        next_slots: NextSlots<'_>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::Bool { slot, primed } => slot_val(from_slots, next_slots, *slot, *primed)
                .is_some_and(|v| v.as_bool().is_some()),
            Self::SafeInt { slot, primed } => slot_val(from_slots, next_slots, *slot, *primed)
                .and_then(Value::as_int)
                .is_some_and(|n| n.abs() <= SAFE_INT_LIMIT),
            Self::NonNegSafeInt { slot, primed } => {
                slot_val(from_slots, next_slots, *slot, *primed)
                    .and_then(Value::as_int)
                    .is_some_and(|n| (0..=SAFE_INT_LIMIT).contains(&n))
            }
            Self::SelfEqSafe { slot, primed } => {
                slot_val(from_slots, next_slots, *slot, *primed).is_some_and(is_self_eq_safe)
            }
            Self::ModelArrayRecord {
                slot,
                primed,
                field,
                min_len,
            } => slot_val(from_slots, next_slots, *slot, *primed)
                .is_some_and(|v| is_model_array_record(v, field, *min_len, native)),
        }
    }
}

#[inline]
fn slot_val<'a>(
    from_slots: &'a [Option<Value>],
    next_slots: NextSlots<'a>,
    slot: usize,
    primed: bool,
) -> Option<&'a Value> {
    if primed {
        next_slots.get(slot)
    } else {
        from_slots.get(slot).and_then(Option::as_ref)
    }
}

#[inline]
fn is_model_array_record(val: &Value, field: &str, min_len: usize, native: Native<'_>) -> bool {
    if val.kind() != Kind::Record {
        return false;
    }
    let Ok(field_val) = native.field(val, field) else {
        return false;
    };
    let max_len = usize::try_from(SAFE_INT_LIMIT).unwrap_or(usize::MAX);
    if let Some(elems) = field_val.as_seq_slice() {
        return elems.len() >= min_len
            && elems.len() <= max_len
            && elems
                .iter()
                .all(|e| e.model_type() == Some(ModelType::Untyped));
    }
    if field_val.kind() != Kind::Function {
        return false;
    }
    let Ok(entries) = field_val.entries() else {
        return false;
    };
    let len = entries.len();
    if len < min_len || len > max_len {
        return false;
    }
    for (expected_idx, (k, v)) in (1_i32..).zip(entries) {
        if k.as_int() != Some(expected_idx) || v.model_type() != Some(ModelType::Untyped) {
            return false;
        }
    }
    true
}

#[inline]
fn is_self_eq_safe(val: &Value) -> bool {
    match val.kind() {
        Kind::Bool | Kind::Int | Kind::String | Kind::Model => true,
        Kind::Tuple => val
            .as_seq_slice()
            .is_some_and(|es| es.len() <= 8 && es.iter().all(is_self_eq_safe)),
        Kind::Function => val.as_seq_slice().map_or_else(
            || {
                val.entries().is_ok_and(|entries| {
                    entries.len() <= 8
                        && entries
                            .into_iter()
                            .all(|(k, v)| is_self_eq_safe(&k) && is_self_eq_safe(v))
                })
            },
            |es| es.len() <= 8 && es.iter().all(is_self_eq_safe),
        ),
        Kind::Record => val.entries().is_ok_and(|entries| {
            entries.len() <= 8 && entries.into_iter().all(|(_, v)| is_self_eq_safe(v))
        }),
        Kind::Set => false,
    }
}

#[inline]
fn unchanged_definitely_false(
    mask: u64,
    slots: &[usize],
    from_slots: &[Option<Value>],
    next_slots: NextSlots<'_>,
    changed_mask: Option<u64>,
    native: Native<'_>,
) -> bool {
    if let Some(cm) = changed_mask
        && (cm & mask) == 0
    {
        return false;
    }
    for &slot in slots {
        let (Some(prev), Some(next)) = (
            from_slots.get(slot).and_then(Option::as_ref),
            next_slots.get(slot),
        ) else {
            return false;
        };
        let changed = changed_mask.map_or_else(
            || !prev.same_representation(next),
            |cm| (cm & (1_u64 << slot)) != 0,
        );
        if changed {
            return native.eq(next, prev).ok() == Some(false);
        }
        if !is_self_eq_safe(prev) {
            return false;
        }
    }
    false
}

#[derive(Debug)]
pub(super) enum AntecedentCheck {
    SlotBool {
        slot: usize,
        primed: bool,
        expected: bool,
    },
    PrimedEqSlotPlusConst {
        slot: usize,
        delta: i32,
    },
    PrimedEqSlot {
        lhs: usize,
        rhs: usize,
    },
    SlotIntCmp {
        lhs_slot: usize,
        lhs_offset: i32,
        rhs_slot: Option<usize>,
        rhs_const: i32,
        strict: bool,
    },
    UnchangedSlots {
        mask: u64,
        slots: Vec<usize>,
    },
    RangeBranchGuard {
        val_slot: usize,
        val_primed: bool,
        lo_slot: usize,
        span_const: i32,
        then_bool: (usize, bool),
        else_unchanged_mask: u64,
        else_unchanged_slots: Vec<usize>,
    },
}

impl AntecedentCheck {
    pub(super) const fn priority(&self) -> u8 {
        match self {
            Self::UnchangedSlots { .. } => 0,
            Self::SlotBool { .. } => 1,
            Self::PrimedEqSlotPlusConst { .. } | Self::PrimedEqSlot { .. } => 2,
            Self::RangeBranchGuard { .. } => 3,
            Self::SlotIntCmp { .. } => 4,
        }
    }

    #[inline]
    fn is_definitely_false(
        &self,
        from_slots: &[Option<Value>],
        next_slots: NextSlots<'_>,
        changed_mask: Option<u64>,
        native: Native<'_>,
    ) -> bool {
        match self {
            Self::SlotBool {
                slot,
                primed,
                expected,
            } => slot_val(from_slots, next_slots, *slot, *primed)
                .and_then(Value::as_bool)
                .is_some_and(|b| b != *expected),
            Self::PrimedEqSlotPlusConst { slot, delta } => {
                slot_val(from_slots, next_slots, *slot, false)
                    .and_then(Value::as_int)
                    .zip(slot_val(from_slots, next_slots, *slot, true).and_then(Value::as_int))
                    .is_some_and(|(a, b)| a.checked_add(*delta).is_some_and(|exp| b != exp))
            }
            Self::PrimedEqSlot { lhs, rhs } => slot_val(from_slots, next_slots, *lhs, true)
                .zip(slot_val(from_slots, next_slots, *rhs, false))
                .is_some_and(|(a, b)| native.eq(a, b).ok() == Some(false)),
            Self::SlotIntCmp {
                lhs_slot,
                lhs_offset,
                rhs_slot,
                rhs_const,
                strict,
            } => eval_slot_int_cmp_false(
                from_slots,
                *lhs_slot,
                *lhs_offset,
                *rhs_slot,
                *rhs_const,
                *strict,
            ),
            Self::UnchangedSlots { mask, slots } => unchanged_definitely_false(
                *mask,
                slots,
                from_slots,
                next_slots,
                changed_mask,
                native,
            ),
            Self::RangeBranchGuard {
                val_slot,
                val_primed,
                lo_slot,
                span_const,
                then_bool,
                else_unchanged_mask,
                else_unchanged_slots,
            } => eval_range_branch_false(
                (*val_slot, *val_primed, *lo_slot, *span_const),
                (*then_bool, *else_unchanged_mask, else_unchanged_slots),
                from_slots,
                next_slots,
                changed_mask,
                native,
            ),
        }
    }
}

#[inline]
fn eval_slot_int_cmp_false(
    from_slots: &[Option<Value>],
    lhs_slot: usize,
    lhs_offset: i32,
    rhs_slot: Option<usize>,
    rhs_const: i32,
    strict: bool,
) -> bool {
    let Some(a) = from_slots
        .get(lhs_slot)
        .and_then(Option::as_ref)
        .and_then(Value::as_int)
    else {
        return false;
    };
    let Some(lhs) = a.checked_add(lhs_offset) else {
        return false;
    };
    let rhs = match rhs_slot {
        Some(rs) => {
            let Some(b) = from_slots
                .get(rs)
                .and_then(Option::as_ref)
                .and_then(Value::as_int)
            else {
                return false;
            };
            let Some(sum) = b.checked_add(rhs_const) else {
                return false;
            };
            sum
        }
        None => rhs_const,
    };
    if strict { lhs >= rhs } else { lhs > rhs }
}

#[inline]
fn eval_range_branch_false(
    (val_slot, val_primed, lo_slot, span_const): (usize, bool, usize, i32),
    (then_bool, else_unchanged_mask, else_unchanged_slots): ((usize, bool), u64, &[usize]),
    from_slots: &[Option<Value>],
    next_slots: NextSlots<'_>,
    changed_mask: Option<u64>,
    native: Native<'_>,
) -> bool {
    let (Some(v), Some(lo)) = (
        slot_val(from_slots, next_slots, val_slot, val_primed).and_then(Value::as_int),
        slot_val(from_slots, next_slots, lo_slot, false).and_then(Value::as_int),
    ) else {
        return false;
    };
    let Some(hi) = lo.checked_add(span_const) else {
        return false;
    };
    if v < lo || v >= hi {
        slot_val(from_slots, next_slots, then_bool.0, false)
            .and_then(Value::as_bool)
            .is_some_and(|b| b != then_bool.1)
    } else {
        unchanged_definitely_false(
            else_unchanged_mask,
            else_unchanged_slots,
            from_slots,
            next_slots,
            changed_mask,
            native,
        )
    }
}
