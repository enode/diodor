use diodor_search::StateId;
use diodor_values::Value;

use super::FramePacker;
use super::dict::{
    PackPtrEntry, SlotDict, lookup_slot_u32_with_table, lookup_slot_u32_with_table_or_hash,
    value_hash,
};
use super::hybrid::{
    FrontierParentRow, FusedPackOutcome, ParentRowRef, SlotLookup, TwoSlotMiss,
    finish_missing_dict_hash,
};

impl FramePacker {
    /// Pack only the `u8` non-raw slots for a delta whose 128-bit fingerprint
    /// was already computed (e.g. symmetry `--fingerprint` overlay), returning
    /// `(changed_mask, row_len)` when every updated packed slot hits its dict.
    pub(crate) fn try_pack_hybrid_row_only(
        &self,
        parent_id: StateId,
        parent_view: Option<FrontierParentRow<'_>>,
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        out_row: &mut [u8; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> Option<(u64, usize)> {
        if self.num_slots >= 64 || parent_slots.len() != self.num_slots {
            return None;
        }
        let parent_row = match parent_view {
            Some(FrontierParentRow {
                row: ParentRowRef::U8(buf),
                ..
            }) => buf,
            Some(_) => return None,
            None => self.parent_row_u8(parent_id)?,
        };
        out_row[..self.num_slots].copy_from_slice(parent_row);
        let mut changed = 0_u64;
        for (slot, val) in updates {
            let slot = *slot;
            if slot >= self.num_slots {
                return None;
            }
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let bit = 1_u64 << slot;
            if self.has_raw_slot && self.raw_slot[slot] {
                changed |= bit;
                continue;
            }
            let id =
                lookup_slot_u32_with_table(self.id, slot, &self.dicts[slot], val, None, table)?;
            let id_u8 = u8::try_from(id).ok()?;
            if id_u8 != out_row[slot] {
                out_row[slot] = id_u8;
                changed |= bit;
            }
        }
        Some((changed, self.num_slots))
    }

    #[inline]
    pub(super) fn apply_hybrid_u32_slot(
        &self,
        parent_slots: &[Option<Value>],
        (slot, val): (usize, &Value),
        hash_opt: Option<u64>,
        out_row: &mut [u32; 64],
        changed: &mut u64,
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> bool {
        if slot >= self.num_slots {
            return false;
        }
        if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
            return true;
        }
        let bit = 1_u64 << slot;
        if self.has_raw_slot && self.raw_slot[slot] {
            *changed |= bit;
            return true;
        }
        let Some(id) =
            lookup_slot_u32_with_table(self.id, slot, &self.dicts[slot], val, hash_opt, table)
        else {
            return false;
        };
        if u16::try_from(id).is_err() {
            return false;
        }
        if id != out_row[slot] {
            out_row[slot] = id;
            *changed |= bit;
        }
        true
    }

    /// Pack non-raw slots into `out_row: &mut [u32; 64]` for `u16` (or `u8`)
    /// frontiers when every updated packed slot fits in `u16` and hits its dict.
    pub(crate) fn try_pack_hybrid_row_u32(
        &self,
        (parent_id, parent_view): (StateId, Option<FrontierParentRow<'_>>),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        last_raw: (usize, u64),
        out_row: &mut [u32; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> Option<(u64, usize)> {
        if self.num_slots >= 64 || parent_slots.len() != self.num_slots {
            return None;
        }
        let parent_row = match parent_view {
            Some(view) => view.row,
            None => self.resolve_parent_row(parent_id)?,
        };
        if !matches!(parent_row, ParentRowRef::U8(_) | ParentRowRef::U16(_)) {
            return None;
        }
        parent_row.copy_into_u32(&mut out_row[..self.num_slots]);
        let mut changed = 0_u64;
        for (slot, val) in updates {
            let hash_opt = (*slot == last_raw.0).then_some(last_raw.1);
            if !self.apply_hybrid_u32_slot(
                parent_slots,
                (*slot, val),
                hash_opt,
                out_row,
                &mut changed,
                table,
            ) {
                return None;
            }
        }
        Some((changed, self.num_slots))
    }

    /// Fuse delta hashing and `u8` row materialization into a single pass over
    /// `updates`, avoiding value hashing on `Bool`/`Int(0..64)`, parent `ptr_eq`,
    /// and `PACK_PTR_CACHE` hits. Copies `parent_row` into `out_row` lazily on
    /// the first changed slot (skipping the copy on stutters). On a dictionary
    /// miss, finishes computing `(hash, dirty_mask)` so callers skip duplicate
    /// hashing and dictionary probes.
    pub(crate) fn try_hash_and_pack_row_u8(
        &self,
        parent_id: StateId,
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        out_row: &mut [u8; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        if self.num_slots >= 64
            || parent_slot_hashes.len() != self.num_slots
            || parent_slots.len() != self.num_slots
        {
            return FusedPackOutcome::NotApplicable;
        }
        let Some(parent_row) = self.parent_row_u8(parent_id) else {
            return FusedPackOutcome::NotApplicable;
        };
        if let [(slot, val)] = updates {
            return self.try_hash_and_pack_u8_one(
                parent_row,
                (parent_hash, parent_slot_hashes),
                parent_slots,
                (*slot, val),
                out_row,
                table,
            );
        }
        self.try_hash_and_pack_u8_many(
            parent_row,
            (parent_hash, parent_slot_hashes),
            parent_slots,
            updates,
            out_row,
            table,
        )
    }

    pub(super) fn try_hash_and_pack_u8_many(
        &self,
        parent_row: &[u8],
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        out_row: &mut [u8; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        let mut seen = 0_u64;
        let mut changed = 0_u64;
        let mut hash = parent_hash;
        for (i, (slot, val)) in updates.iter().enumerate() {
            let slot = *slot;
            let Some(dict) = self.dicts.get(slot) else {
                return FusedPackOutcome::NotApplicable;
            };
            let bit = 1_u64 << slot;
            if (seen & bit) != 0 {
                return FusedPackOutcome::NotApplicable;
            }
            seen |= bit;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let current = parent_row[slot];
            let Some(id_u8) = lookup_slot_u32_with_table(self.id, slot, dict, val, None, table)
                .and_then(|id| u8::try_from(id).ok())
            else {
                return finish_missing_dict_hash(
                    hash,
                    seen,
                    parent_slot_hashes,
                    parent_slots,
                    &updates[i..],
                    self.num_slots,
                );
            };
            if id_u8 != current {
                if changed == 0 {
                    out_row[..self.num_slots].copy_from_slice(parent_row);
                }
                out_row[slot] = id_u8;
                hash = hash
                    .wrapping_sub(parent_slot_hashes[slot])
                    .wrapping_add(dict.get_hash(u32::from(id_u8)));
                changed |= bit;
            }
        }
        FusedPackOutcome::Packed {
            hash,
            changed_mask: changed,
            row_len: self.num_slots,
        }
    }

    #[inline]
    pub(super) fn try_hash_and_pack_u8_one(
        &self,
        parent_row: &[u8],
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        (slot, val): (usize, &Value),
        out_row: &mut [u8; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        let Some(dict) = self.dicts.get(slot) else {
            return FusedPackOutcome::NotApplicable;
        };
        if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
            return FusedPackOutcome::Packed {
                hash: parent_hash,
                changed_mask: 0,
                row_len: self.num_slots,
            };
        }
        let id_u8 = match lookup_slot_u32_with_table_or_hash(self.id, slot, dict, val, None, table)
        {
            Ok(id) => {
                if let Ok(narrow) = u8::try_from(id) {
                    narrow
                } else {
                    let hash = parent_hash
                        .wrapping_sub(parent_slot_hashes[slot])
                        .wrapping_add(dict.get_hash(id));
                    return FusedPackOutcome::MissingDict {
                        hash,
                        dirty_mask: 1_u64 << slot,
                    };
                }
            }
            Err(ext_hash) => {
                let new_raw = ext_hash.unwrap_or_else(|| value_hash(val));
                let hash = parent_hash
                    .wrapping_sub(parent_slot_hashes[slot])
                    .wrapping_add(crate::provider::mix_slot_hash(slot, new_raw));
                return FusedPackOutcome::MissingDict {
                    hash,
                    dirty_mask: 1_u64 << slot,
                };
            }
        };
        if id_u8 == parent_row[slot] {
            return FusedPackOutcome::Packed {
                hash: parent_hash,
                changed_mask: 0,
                row_len: self.num_slots,
            };
        }
        out_row[..self.num_slots].copy_from_slice(parent_row);
        out_row[slot] = id_u8;
        let hash = parent_hash
            .wrapping_sub(parent_slot_hashes[slot])
            .wrapping_add(dict.get_hash(u32::from(id_u8)));
        FusedPackOutcome::Packed {
            hash,
            changed_mask: 1_u64 << slot,
            row_len: self.num_slots,
        }
    }

    /// Fuse delta hashing and `u32` row materialization for widened
    /// `PackedRows::U16` / `PackedRows::U32` stores into a single pass over
    /// `updates`, avoiding value hashing on `Bool`/`Int(0..64)`, parent `ptr_eq`,
    /// and `PACK_PTR_CACHE` hits. Copies `parent_row` into `out_row` lazily on
    /// the first changed slot (skipping the copy on stutters).
    pub(crate) fn try_hash_and_pack_row_u32(
        &self,
        parent_id: StateId,
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        out_row: &mut [u32; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        if self.num_slots >= 64
            || parent_slot_hashes.len() != self.num_slots
            || parent_slots.len() != self.num_slots
        {
            return FusedPackOutcome::NotApplicable;
        }
        let Some(parent_row) = self.resolve_parent_row(parent_id) else {
            return FusedPackOutcome::NotApplicable;
        };
        if let [(slot, val)] = updates {
            return self.try_hash_and_pack_u32_one(
                parent_row,
                (parent_hash, parent_slot_hashes),
                parent_slots,
                (*slot, val),
                out_row,
                table,
            );
        }
        if let [(s0, v0), (s1, v1)] = updates
            && *s0 != *s1
        {
            return self.try_hash_and_pack_u32_two(
                parent_row,
                (parent_hash, parent_slot_hashes),
                parent_slots,
                ((*s0, v0), (*s1, v1)),
                out_row,
                table,
            );
        }
        self.try_hash_and_pack_u32_many(
            parent_row,
            (parent_hash, parent_slot_hashes),
            parent_slots,
            updates,
            out_row,
            table,
        )
    }

    pub(super) fn try_hash_and_pack_u32_many(
        &self,
        parent_row: ParentRowRef<'_>,
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        updates: &[(usize, Value)],
        out_row: &mut [u32; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        let mut seen = 0_u64;
        let mut changed = 0_u64;
        let mut hash = parent_hash;
        for (i, (slot, val)) in updates.iter().enumerate() {
            let slot = *slot;
            let Some(dict) = self.dicts.get(slot) else {
                return FusedPackOutcome::NotApplicable;
            };
            let bit = 1_u64 << slot;
            if (seen & bit) != 0 {
                return FusedPackOutcome::NotApplicable;
            }
            seen |= bit;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let current = parent_row.get(slot);
            let Some(id) = lookup_slot_u32_with_table(self.id, slot, dict, val, None, table) else {
                return finish_missing_dict_hash(
                    hash,
                    seen,
                    parent_slot_hashes,
                    parent_slots,
                    &updates[i..],
                    self.num_slots,
                );
            };
            if id != current {
                if changed == 0 {
                    parent_row.copy_into_u32(&mut out_row[..self.num_slots]);
                }
                out_row[slot] = id;
                hash = hash
                    .wrapping_sub(parent_slot_hashes[slot])
                    .wrapping_add(dict.get_hash(id));
                changed |= bit;
            }
        }
        FusedPackOutcome::Packed {
            hash,
            changed_mask: changed,
            row_len: self.num_slots,
        }
    }

    #[inline]
    pub(super) fn try_hash_and_pack_u32_one(
        &self,
        parent_row: ParentRowRef<'_>,
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        (slot, val): (usize, &Value),
        out_row: &mut [u32; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        let Some(dict) = self.dicts.get(slot) else {
            return FusedPackOutcome::NotApplicable;
        };
        if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
            return FusedPackOutcome::Packed {
                hash: parent_hash,
                changed_mask: 0,
                row_len: self.num_slots,
            };
        }
        let id = match lookup_slot_u32_with_table_or_hash(self.id, slot, dict, val, None, table) {
            Ok(id) => id,
            Err(ext_hash) => {
                let new_raw = ext_hash.unwrap_or_else(|| value_hash(val));
                let hash = parent_hash
                    .wrapping_sub(parent_slot_hashes[slot])
                    .wrapping_add(crate::provider::mix_slot_hash(slot, new_raw));
                return FusedPackOutcome::MissingDict {
                    hash,
                    dirty_mask: 1_u64 << slot,
                };
            }
        };
        if id == parent_row.get(slot) {
            return FusedPackOutcome::Packed {
                hash: parent_hash,
                changed_mask: 0,
                row_len: self.num_slots,
            };
        }
        parent_row.copy_into_u32(&mut out_row[..self.num_slots]);
        out_row[slot] = id;
        let hash = parent_hash
            .wrapping_sub(parent_slot_hashes[slot])
            .wrapping_add(dict.get_hash(id));
        FusedPackOutcome::Packed {
            hash,
            changed_mask: 1_u64 << slot,
            row_len: self.num_slots,
        }
    }

    #[inline]
    pub(super) fn finish_missing_dict_two(
        parent_hash: u64,
        parent_slot_hashes: &[u64],
        (a, b): (TwoSlotMiss<'_>, TwoSlotMiss<'_>),
    ) -> FusedPackOutcome {
        let mut h = parent_hash;
        for (slot, val, dict, lookup) in [a, b] {
            match lookup {
                SlotLookup::Unchanged => {}
                SlotLookup::Hit(id) => {
                    h = h
                        .wrapping_sub(parent_slot_hashes[slot])
                        .wrapping_add(dict.get_hash(id));
                }
                SlotLookup::Miss => {
                    h = h
                        .wrapping_sub(parent_slot_hashes[slot])
                        .wrapping_add(crate::provider::mix_slot_hash(slot, value_hash(val)));
                }
            }
        }
        FusedPackOutcome::MissingDict {
            hash: h,
            dirty_mask: (1_u64 << a.0) | (1_u64 << b.0),
        }
    }

    #[inline]
    pub(super) fn lookup_two_slots_u32(
        &self,
        (s0, v0, d0, eq0): (usize, &Value, &SlotDict, bool),
        (s1, v1, d1, eq1): (usize, &Value, &SlotDict, bool),
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> (SlotLookup, SlotLookup) {
        let l0 = if eq0 {
            SlotLookup::Unchanged
        } else {
            lookup_slot_u32_with_table(self.id, s0, d0, v0, None, table)
                .map_or(SlotLookup::Miss, SlotLookup::Hit)
        };
        if matches!(l0, SlotLookup::Miss) {
            return (
                SlotLookup::Miss,
                if eq1 {
                    SlotLookup::Unchanged
                } else {
                    SlotLookup::Miss
                },
            );
        }
        let l1 = if eq1 {
            SlotLookup::Unchanged
        } else {
            lookup_slot_u32_with_table(self.id, s1, d1, v1, None, table)
                .map_or(SlotLookup::Miss, SlotLookup::Hit)
        };
        (l0, l1)
    }

    #[inline]
    pub(super) fn try_hash_and_pack_u32_two(
        &self,
        parent_row: ParentRowRef<'_>,
        (parent_hash, parent_slot_hashes): (u64, &[u64]),
        parent_slots: &[Option<Value>],
        ((s0, v0), (s1, v1)): ((usize, &Value), (usize, &Value)),
        out_row: &mut [u32; 64],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> FusedPackOutcome {
        let (Some(d0), Some(d1)) = (self.dicts.get(s0), self.dicts.get(s1)) else {
            return FusedPackOutcome::NotApplicable;
        };
        let eq0 = v0.is_arc_backed() && parent_slots[s0].as_ref().is_some_and(|p| p.ptr_eq(v0));
        let eq1 = v1.is_arc_backed() && parent_slots[s1].as_ref().is_some_and(|p| p.ptr_eq(v1));
        let (l0, l1) = self.lookup_two_slots_u32((s0, v0, d0, eq0), (s1, v1, d1, eq1), table);
        if matches!(l0, SlotLookup::Miss) || matches!(l1, SlotLookup::Miss) {
            return Self::finish_missing_dict_two(
                parent_hash,
                parent_slot_hashes,
                ((s0, v0, d0, l0), (s1, v1, d1, l1)),
            );
        }
        let mut hash = parent_hash;
        let mut changed = if let SlotLookup::Hit(id0) = l0
            && id0 != parent_row.get(s0)
        {
            parent_row.copy_into_u32(&mut out_row[..self.num_slots]);
            out_row[s0] = id0;
            hash = hash
                .wrapping_sub(parent_slot_hashes[s0])
                .wrapping_add(d0.get_hash(id0));
            1_u64 << s0
        } else {
            0_u64
        };
        if let SlotLookup::Hit(id1) = l1
            && id1 != parent_row.get(s1)
        {
            if changed == 0 {
                parent_row.copy_into_u32(&mut out_row[..self.num_slots]);
            }
            out_row[s1] = id1;
            hash = hash
                .wrapping_sub(parent_slot_hashes[s1])
                .wrapping_add(d1.get_hash(id1));
            changed |= 1_u64 << s1;
        }
        FusedPackOutcome::Packed {
            hash,
            changed_mask: changed,
            row_len: self.num_slots,
        }
    }

    /// Encode `parent_id` patched with `(slot, value)` updates directly into a
    /// `u8` buffer when rows and updated IDs fit in `u8`, returning the exact
    /// bitmask of slots whose dictionary ID actually changed from `parent_id`.
    pub(crate) fn try_pack_updates_u8(
        &self,
        parent_id: StateId,
        updates: &[(usize, Value)],
        dirty_hashes: &[u64],
        out_row: &mut Vec<u8>,
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> Option<u64> {
        let parent_row = self.parent_row_u8(parent_id)?;
        let mut copied = false;
        let mut changed = 0_u64;
        for (i, (slot, val)) in updates.iter().enumerate() {
            let dict = self.dicts.get(*slot)?;
            let current = if copied {
                out_row[*slot]
            } else {
                parent_row[*slot]
            };
            if val.is_arc_backed() && dict.get(u32::from(current)).ptr_eq(val) {
                continue;
            }
            let id = lookup_slot_u32_with_table(
                self.id,
                *slot,
                dict,
                val,
                dirty_hashes.get(i).copied(),
                table,
            )?;
            let id_u8 = u8::try_from(id).ok()?;
            if current != id_u8 {
                if !copied {
                    out_row.clear();
                    out_row.extend_from_slice(parent_row);
                    copied = true;
                }
                out_row[*slot] = id_u8;
                if *slot < 64 {
                    changed |= 1_u64 << *slot;
                } else {
                    changed = u64::MAX;
                }
            }
        }
        Some(changed)
    }

    /// Encode `parent_id` patched with `(slot, value)` updates directly into
    /// `out_row` without materializing or swapping a scratch `State`.
    /// Pack `(parent_id, updates)` into a fixed-size stack `u32` slice without
    /// allocating when all slots fit in `out_row`, no raw hybrid slots exist,
    /// and every updated value is already present in its slot dictionary.
    pub(crate) fn try_pack_updates_u32_stack(
        &self,
        parent_id: StateId,
        updates: &[(usize, Value)],
        out_row: &mut [u32],
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> Option<usize> {
        if self.has_raw_slot || self.num_slots > out_row.len() {
            return None;
        }
        let parent_row = self.resolve_parent_row(parent_id)?;
        let dst = &mut out_row[..self.num_slots];
        parent_row.copy_into_u32(dst);
        for (slot, val) in updates {
            let dict = self.dicts.get(*slot)?;
            if val.is_arc_backed() && dict.get(dst[*slot]).ptr_eq(val) {
                continue;
            }
            dst[*slot] = lookup_slot_u32_with_table(self.id, *slot, dict, val, None, table)?;
        }
        Some(self.num_slots)
    }

    pub(crate) fn try_pack_updates(
        &self,
        parent_id: StateId,
        updates: &[(usize, Value)],
        dirty_hashes: &[u64],
        out_row: &mut Vec<u32>,
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> bool {
        let Some(parent_row) = self.resolve_parent_row(parent_id) else {
            return false;
        };
        parent_row.copy_into_vec_u32(out_row);
        for (i, (slot, val)) in updates.iter().enumerate() {
            let Some(dict) = self.dicts.get(*slot) else {
                return false;
            };
            if val.is_arc_backed() && dict.get(out_row[*slot]).ptr_eq(val) {
                continue;
            }
            let Some(id) = lookup_slot_u32_with_table(
                self.id,
                *slot,
                dict,
                val,
                dirty_hashes.get(i).copied(),
                table,
            ) else {
                return false;
            };
            out_row[*slot] = id;
        }
        true
    }
}
