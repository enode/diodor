use diodor_search::StateId;
use diodor_values::Value;

use super::FramePacker;
use super::dict::{SlotDict, value_hash};

/// Row storage inside a per-worker hybrid `--fingerprint` frontier chunk.
pub(crate) enum HybridChunkRows {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl HybridChunkRows {
    pub(super) const fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    #[inline]
    pub(super) fn get(&self, idx: usize) -> u32 {
        debug_assert!(idx < self.len(), "hybrid chunk row index out of bounds");
        match self {
            Self::U8(v) => u32::from(v[idx]),
            Self::U16(v) => u32::from(v[idx]),
        }
    }

    #[inline]
    pub(super) fn copy_row_into(&self, start: usize, width: usize, out: &mut Vec<u32>) {
        debug_assert!(
            start
                .checked_add(width)
                .is_some_and(|end| end <= self.len()),
            "hybrid copy_row_into range [{start}..{start}+{width}) exceeds len {}",
            self.len()
        );
        out.clear();
        match self {
            Self::U8(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
            Self::U16(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
        }
        debug_assert_eq!(
            out.len(),
            width,
            "hybrid copy_row_into output width mismatch"
        );
    }

    #[inline]
    pub(super) fn copy_row_into_slice(&self, start: usize, out: &mut [u32]) {
        let width = out.len();
        debug_assert!(
            start
                .checked_add(width)
                .is_some_and(|end| end <= self.len()),
            "hybrid copy_row_into_slice range [{start}..{start}+{width}) exceeds len {}",
            self.len()
        );
        match self {
            Self::U8(v) => {
                for (dst, &src) in out.iter_mut().zip(&v[start..start + width]) {
                    *dst = u32::from(src);
                }
            }
            Self::U16(v) => {
                for (dst, &src) in out.iter_mut().zip(&v[start..start + width]) {
                    *dst = u32::from(src);
                }
            }
        }
    }

    pub(super) fn clear(&mut self) {
        match self {
            Self::U8(v) => v.clear(),
            Self::U16(v) => v.clear(),
        }
    }

    pub(super) fn extend_u8(&mut self, row: &[u8]) {
        let prev_len = self.len();
        match self {
            Self::U8(v) => v.extend_from_slice(row),
            Self::U16(v) => v.extend(row.iter().map(|&x| u16::from(x))),
        }
        debug_assert_eq!(
            self.len(),
            prev_len + row.len(),
            "hybrid row extend length mismatch"
        );
    }

    pub(super) fn extend_u32_as_u16(&mut self, row: &[u32]) {
        debug_assert!(
            row.iter().all(|&x| u16::try_from(x).is_ok()),
            "extend_u32_as_u16 requires all slot IDs to fit in u16"
        );
        let prev_len = self.len();
        if let Self::U8(v) = self {
            let widened: Vec<u16> = v.iter().map(|&x| u16::from(x)).collect();
            *self = Self::U16(widened);
        }
        if let Self::U16(v) = self {
            v.extend(row.iter().map(|&x| u16::try_from(x).unwrap_or(0)));
        }
        debug_assert_eq!(
            self.len(),
            prev_len + row.len(),
            "hybrid row extend length mismatch"
        );
    }
}

/// Read-only worker-produced frontier chunk kept uncoalesced across `--fp`
/// layers to eliminate serial barrier copies.
pub(super) struct FrontierChunk {
    pub(super) rows: HybridChunkRows,
    pub(super) raw_values: Vec<Value>,
    pub(super) raw_hashes: Vec<u64>,
}

/// Compact parent-relative patch for a distinct `--fingerprint` successor that
/// missed a frozen slot dictionary while invariants/constraints were already
/// proved on the overlay. Materialized at the layer barrier before the frozen
/// parent frontier is released.
pub(crate) struct SparseFrontierPatch {
    pub(crate) parent_row: u32,
    pub(crate) edits_start: u32,
    pub(crate) edits_len: u16,
    pub(crate) edit_mask: u64,
}

/// One modified slot entry inside a [`SparseFrontierPatch`].
pub(crate) struct SparseSlotEdit {
    pub(crate) slot: u16,
    pub(crate) has_hash: bool,
    pub(crate) raw_hash: u64,
    pub(crate) value: Value,
}

/// Per-worker chunk of hybrid `--fingerprint` frontier rows (`u8`/`u16` packed
/// slots plus row-major raw `Value`s and their cached unmixed hashes), plus
/// compact sparse patches for dict-miss winners.
pub(crate) struct HybridFrontierChunk {
    pub(crate) rows: HybridChunkRows,
    pub(crate) raw_values: Vec<Value>,
    pub(crate) raw_hashes: Vec<u64>,
    pub(crate) sparse_patches: Vec<SparseFrontierPatch>,
    pub(crate) sparse_edits: Vec<SparseSlotEdit>,
}

impl HybridFrontierChunk {
    pub(super) const fn new_u8() -> Self {
        Self {
            rows: HybridChunkRows::U8(Vec::new()),
            raw_values: Vec::new(),
            raw_hashes: Vec::new(),
            sparse_patches: Vec::new(),
            sparse_edits: Vec::new(),
        }
    }

    pub(super) const fn new_u16() -> Self {
        Self {
            rows: HybridChunkRows::U16(Vec::new()),
            raw_values: Vec::new(),
            raw_hashes: Vec::new(),
            sparse_patches: Vec::new(),
            sparse_edits: Vec::new(),
        }
    }

    /// Append one compact parent-relative sparse patch for a dict-miss winner
    /// without cloning unchanged parent slots or allocating a full `State`.
    pub(crate) fn push_sparse_patch(
        slot: &mut Option<Box<dyn std::any::Any + Send>>,
        parent_id: StateId,
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        last_raw: (usize, u64),
    ) {
        let Ok(parent_row) = u32::try_from(parent_id.index()) else {
            return;
        };
        let Some(chunk) = slot
            .get_or_insert_with(|| Box::new(Self::new_u8()))
            .downcast_mut::<Self>()
        else {
            return;
        };
        let Ok(edits_start) = u32::try_from(chunk.sparse_edits.len()) else {
            return;
        };
        let mut edit_mask = 0_u64;
        let mut edits_len = 0_u16;
        for (slot_idx, val) in updates {
            let slot_idx = *slot_idx;
            let bit = (slot_idx < 64).then(|| 1_u64 << slot_idx);
            let unseen_slot = bit.is_some_and(|b| (edit_mask & b) == 0);
            if unseen_slot
                && val.is_arc_backed()
                && parent_slots
                    .get(slot_idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|p| p.ptr_eq(val))
            {
                continue;
            }
            let Ok(slot_u16) = u16::try_from(slot_idx) else {
                continue;
            };
            edit_mask = bit.map_or(u64::MAX, |b| edit_mask | b);
            let has_hash = slot_idx == last_raw.0;
            chunk.sparse_edits.push(SparseSlotEdit {
                slot: slot_u16,
                has_hash,
                raw_hash: if has_hash { last_raw.1 } else { 0 },
                value: val.clone(),
            });
            edits_len = edits_len.saturating_add(1);
        }
        chunk.sparse_patches.push(SparseFrontierPatch {
            parent_row,
            edits_start,
            edits_len,
            edit_mask,
        });
    }

    pub(super) fn push_raw_values(
        &mut self,
        packer: &FramePacker,
        (parent_id, parent_view): (StateId, Option<FrontierParentRow<'_>>),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        changed_mask: u64,
        mut hash_raw: impl FnMut(usize, &Value) -> u64,
    ) {
        for &raw_slot in packer.raw_slot_indices() {
            let is_changed = raw_slot >= 64 || (changed_mask & (1_u64 << raw_slot)) != 0;
            if is_changed && let Some((_, val)) = updates.iter().rev().find(|(s, _)| *s == raw_slot)
            {
                self.raw_values.push(val.clone());
                self.raw_hashes.push(hash_raw(raw_slot, val));
            } else if let Some(val) = parent_slots.get(raw_slot).and_then(Option::as_ref) {
                self.raw_values.push(val.clone());
                let h = parent_view
                    .and_then(|v| packer.raw_hash_from_view(v, raw_slot))
                    .or_else(|| packer.raw_hash(raw_slot, parent_id))
                    .unwrap_or_else(|| hash_raw(raw_slot, val));
                self.raw_hashes.push(h);
            }
        }
    }

    /// Append one `u8` hybrid frontier row into the worker's opaque chunk slot.
    pub(crate) fn push_from_delta_u8(
        slot: &mut Option<Box<dyn std::any::Any + Send>>,
        (packer, parent_id, parent_view): (&FramePacker, StateId, Option<FrontierParentRow<'_>>),
        row_u8: &[u8],
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        changed_mask: u64,
        hash_raw: impl FnMut(usize, &Value) -> u64,
    ) {
        let Some(chunk) = slot
            .get_or_insert_with(|| Box::new(Self::new_u8()))
            .downcast_mut::<Self>()
        else {
            return;
        };
        chunk.rows.extend_u8(row_u8);
        chunk.push_raw_values(
            packer,
            (parent_id, parent_view),
            parent_slots,
            updates,
            changed_mask,
            hash_raw,
        );
    }

    /// Append one `u16` hybrid (or pure-`u16`) frontier row into the worker's
    /// opaque chunk slot.
    pub(crate) fn push_from_delta_u32(
        slot: &mut Option<Box<dyn std::any::Any + Send>>,
        (packer, parent_id, parent_view): (&FramePacker, StateId, Option<FrontierParentRow<'_>>),
        row_u32: &[u32],
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        changed_mask: u64,
        hash_raw: impl FnMut(usize, &Value) -> u64,
    ) {
        let Some(chunk) = slot
            .get_or_insert_with(|| Box::new(Self::new_u16()))
            .downcast_mut::<Self>()
        else {
            return;
        };
        chunk.rows.extend_u32_as_u16(row_u32);
        chunk.push_raw_values(
            packer,
            (parent_id, parent_view),
            parent_slots,
            updates,
            changed_mask,
            hash_raw,
        );
    }
}

#[derive(Clone, Copy)]
pub(super) enum SlotLookup {
    Unchanged,
    Hit(u32),
    Miss,
}

pub(super) type TwoSlotMiss<'a> = (usize, &'a Value, &'a SlotDict, SlotLookup);
pub(crate) enum FusedPackOutcome {
    /// Every updated slot was found in the frozen dictionary and materialized.
    Packed {
        hash: u64,
        changed_mask: u64,
        row_len: usize,
    },
    /// At least one updated slot was absent from the frozen dictionary;
    /// `hash` and `dirty_mask` are already computed for direct prior probing
    /// without re-hashing or re-probing `SlotDict`.
    MissingDict { hash: u64, dirty_mask: u64 },
    /// Preconditions not met (e.g. duplicate slot in `updates` or `>= 64` slots).
    NotApplicable,
}

#[inline]
pub(super) fn finish_missing_dict_hash(
    mut hash: u64,
    mut seen: u64,
    parent_slot_hashes: &[u64],
    parent_slots: &[Option<Value>],
    remaining: &[(usize, Value)],
    num_slots: usize,
) -> FusedPackOutcome {
    for (idx, (slot, val)) in remaining.iter().enumerate() {
        let slot = *slot;
        if slot >= num_slots {
            return FusedPackOutcome::NotApplicable;
        }
        let bit = 1_u64 << slot;
        if idx > 0 {
            if (seen & bit) != 0 {
                return FusedPackOutcome::NotApplicable;
            }
            seen |= bit;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
        }
        let new_raw = value_hash(val);
        hash = hash
            .wrapping_sub(parent_slot_hashes[slot])
            .wrapping_add(crate::provider::mix_slot_hash(slot, new_raw));
    }
    FusedPackOutcome::MissingDict {
        hash,
        dirty_mask: seen,
    }
}

#[derive(Clone, Copy)]
pub(super) enum ParentRowRef<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
}

impl ParentRowRef<'_> {
    #[inline]
    pub(super) fn get(self, slot: usize) -> u32 {
        match self {
            Self::U8(s) => u32::from(s[slot]),
            Self::U16(s) => u32::from(s[slot]),
            Self::U32(s) => s[slot],
        }
    }

    #[inline]
    pub(super) fn copy_into_u32(self, out: &mut [u32]) {
        match self {
            Self::U8(s) => {
                for (dst, &src) in out.iter_mut().zip(s) {
                    *dst = u32::from(src);
                }
            }
            Self::U16(s) => {
                for (dst, &src) in out.iter_mut().zip(s) {
                    *dst = u32::from(src);
                }
            }
            Self::U32(s) => out.copy_from_slice(s),
        }
    }

    #[inline]
    pub(super) fn copy_into_vec_u32(self, out: &mut Vec<u32>) {
        out.clear();
        match self {
            Self::U8(s) => out.extend(s.iter().map(|&x| u32::from(x))),
            Self::U16(s) => out.extend(s.iter().map(|&x| u32::from(x))),
            Self::U32(s) => out.extend_from_slice(s),
        }
    }
}

/// Borrowed view of one frontier parent row (typed ID slice + optional
/// chunk-local raw value/hash slices), resolved once per parent to avoid
/// repeated chunk lookups across slots and children.
#[derive(Clone, Copy)]
pub(crate) struct FrontierParentRow<'a> {
    pub(super) row: ParentRowRef<'a>,
    pub(super) raw_values: Option<&'a [Value]>,
    pub(super) raw_hashes: Option<&'a [u64]>,
    pub(super) row_idx: usize,
}
