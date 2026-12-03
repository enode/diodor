use diodor_search::StateId;
use diodor_values::Value;

use crate::provider::State;

use super::FramePacker;
use super::dict::{PackPtrEntry, SlotDict, lookup_slot_u32_with_table, value_hash};
use super::hybrid::{FrontierChunk, FrontierParentRow, HybridChunkRows, ParentRowRef};
use super::rows::PackedRows;

impl FramePacker {
    #[inline]
    pub(super) fn locate_frontier_chunk(&self, row_idx: usize) -> Option<(&FrontierChunk, usize)> {
        let ends = &self.frontier_chunk_ends;
        debug_assert_eq!(
            ends.len(),
            self.frontier_chunks.len(),
            "frontier_chunk_ends must match frontier_chunks"
        );
        if ends.is_empty() {
            return None;
        }
        if ends.len() <= 8 {
            let mut base = 0;
            for (ci, &end) in ends.iter().enumerate() {
                debug_assert!(end >= base, "frontier_chunk_ends must be non-decreasing");
                if row_idx < end {
                    return Some((&self.frontier_chunks[ci], row_idx - base));
                }
                base = end;
            }
            return None;
        }
        let idx = ends.partition_point(|&end| end <= row_idx);
        (idx < ends.len()).then(|| {
            let base = if idx == 0 { 0 } else { ends[idx - 1] };
            debug_assert!(
                row_idx >= base && row_idx < ends[idx],
                "row_idx must fall within located frontier chunk bounds"
            );
            (&self.frontier_chunks[idx], row_idx - base)
        })
    }

    #[inline]
    pub(super) fn parent_row_u8(&self, parent_id: StateId) -> Option<&[u8]> {
        if self.frontier_chunks.is_empty() {
            let PackedRows::U8(buf) = &self.rows else {
                return None;
            };
            let start = parent_id.index().checked_mul(self.num_slots)?;
            buf.get(start..start + self.num_slots)
        } else {
            let (chunk, local_row) = self.locate_frontier_chunk(parent_id.index())?;
            let HybridChunkRows::U8(buf) = &chunk.rows else {
                return None;
            };
            let start = local_row.checked_mul(self.num_slots)?;
            buf.get(start..start + self.num_slots)
        }
    }

    #[inline]
    pub(super) fn resolve_parent_row(&self, parent_id: StateId) -> Option<ParentRowRef<'_>> {
        if self.frontier_chunks.is_empty() {
            let start = parent_id.index().checked_mul(self.num_slots)?;
            let end = start.checked_add(self.num_slots)?;
            match &self.rows {
                PackedRows::U8(buf) => buf.get(start..end).map(ParentRowRef::U8),
                PackedRows::U16(buf) => buf.get(start..end).map(ParentRowRef::U16),
                PackedRows::U32(buf) => buf.get(start..end).map(ParentRowRef::U32),
            }
        } else {
            let (chunk, local_row) = self.locate_frontier_chunk(parent_id.index())?;
            let start = local_row.checked_mul(self.num_slots)?;
            let end = start.checked_add(self.num_slots)?;
            match &chunk.rows {
                HybridChunkRows::U8(buf) => buf.get(start..end).map(ParentRowRef::U8),
                HybridChunkRows::U16(buf) => buf.get(start..end).map(ParentRowRef::U16),
            }
        }
    }

    /// Resolve a borrowed view of frontier parent `parent_id` (typed ID slice
    /// plus chunk-local raw value/hash slices) once per parent.
    #[inline]
    pub(crate) fn frontier_parent_row(&self, parent_id: StateId) -> Option<FrontierParentRow<'_>> {
        let row_idx = parent_id.index();
        if self.frontier_chunks.is_empty() {
            let row = self.resolve_parent_row(parent_id)?;
            return Some(FrontierParentRow {
                row,
                raw_values: None,
                raw_hashes: None,
                row_idx,
            });
        }
        let (chunk, local_row) = self.locate_frontier_chunk(row_idx)?;
        let start = local_row.checked_mul(self.num_slots)?;
        let end = start.checked_add(self.num_slots)?;
        let row = match &chunk.rows {
            HybridChunkRows::U8(buf) => ParentRowRef::U8(buf.get(start..end)?),
            HybridChunkRows::U16(buf) => ParentRowRef::U16(buf.get(start..end)?),
        };
        let num_raw = self.raw_slot_indices.len();
        let (raw_values, raw_hashes) = if self.has_raw_slot && num_raw > 0 {
            let r_start = local_row * num_raw;
            let r_end = r_start + num_raw;
            (
                chunk.raw_values.get(r_start..r_end),
                chunk.raw_hashes.get(r_start..r_end),
            )
        } else {
            (None, None)
        };
        Some(FrontierParentRow {
            row,
            raw_values,
            raw_hashes,
            row_idx,
        })
    }

    #[inline]
    pub(super) fn raw_val_hash_from_view<'a>(
        &'a self,
        view: FrontierParentRow<'a>,
        slot: usize,
    ) -> (&'a Value, Option<u64>) {
        if let (Some(vals), Some(hashes), Some(&pos_u16)) = (
            view.raw_values,
            view.raw_hashes,
            self.raw_slot_pos.get(slot),
        ) {
            let pos = usize::from(pos_u16);
            if let (Some(v), Some(&h)) = (vals.get(pos), hashes.get(pos)) {
                return (v, Some(h));
            }
        }
        (
            &self.raw_cols[slot][view.row_idx],
            self.raw_hashes[slot].get(view.row_idx).copied(),
        )
    }

    #[inline]
    pub(super) fn raw_hash_from_view(
        &self,
        view: FrontierParentRow<'_>,
        slot: usize,
    ) -> Option<u64> {
        if let (Some(hashes), Some(&pos_u16)) = (view.raw_hashes, self.raw_slot_pos.get(slot))
            && let Some(&h) = hashes.get(usize::from(pos_u16))
        {
            return Some(h);
        }
        self.raw_hashes.get(slot)?.get(view.row_idx).copied()
    }

    #[inline]
    pub(super) fn chunk_raw_val_hash<'a>(
        &self,
        chunk: &'a FrontierChunk,
        local_row: usize,
        slot: usize,
    ) -> Option<(&'a Value, u64)> {
        let pos = usize::from(*self.raw_slot_pos.get(slot)?);
        let num_raw = self.raw_slot_indices.len();
        let idx = local_row * num_raw + pos;
        Some((chunk.raw_values.get(idx)?, *chunk.raw_hashes.get(idx)?))
    }

    #[inline]
    pub(super) fn frontier_raw_val_hash(
        &self,
        row_idx: usize,
        slot: usize,
    ) -> (&Value, Option<u64>) {
        if let Some((chunk, local_row)) = self.locate_frontier_chunk(row_idx)
            && let Some((v, h)) = self.chunk_raw_val_hash(chunk, local_row, slot)
        {
            return (v, Some(h));
        }
        (
            &self.raw_cols[slot][row_idx],
            self.raw_hashes[slot].get(row_idx).copied(),
        )
    }

    pub(super) fn decode_isolated(&self, id: StateId) -> State {
        let Some(template) = &self.template else {
            return State::new();
        };
        let view = self.frontier_parent_row(id);
        let row_idx = id.index();
        let start = row_idx * self.num_slots;
        crate::worker_caches::with(|caches| {
            let mut cache = caches.worker_dict_cache.borrow_mut();
            cache.prepare(self.id, self.num_slots);
            template.with_compact_slots(self.dicts.iter().enumerate().map(|(i, dict)| {
                if self.has_raw_slot && self.raw_slot[i] {
                    let (v, _) = match view {
                        Some(v) => self.raw_val_hash_from_view(v, i),
                        None => self.frontier_raw_val_hash(row_idx, i),
                    };
                    return Some(v.clone());
                }
                let val_id = match view {
                    Some(v) => v.row.get(i),
                    None => self.rows.get(start + i),
                };
                Some(cache.clone_value(i, val_id, dict))
            }))
        })
    }

    /// Unique identifier for this packer instance (monotonic per process).
    #[inline]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Borrow the interned value for `slot` at `u8` dictionary `id`.
    #[inline]
    pub(crate) fn slot_value_u8(&self, slot: usize, id: u8) -> Option<&Value> {
        self.dicts.get(slot).map(|dict| dict.get(u32::from(id)))
    }

    /// Borrow the interned value for `slot` at `u32` dictionary `id`.
    #[inline]
    pub(crate) fn slot_value(&self, slot: usize, id: u32) -> Option<&Value> {
        self.dicts.get(slot).map(|dict| dict.get(id))
    }

    /// Borrow the packed `u8` row slice for `id` when rows are `u8` with no raw slots.
    #[inline]
    pub(crate) fn row_u8_slice(&self, id: StateId) -> Option<&[u8]> {
        if self.has_raw_slot {
            return None;
        }
        if !self.frontier_chunks.is_empty() {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            let HybridChunkRows::U8(rows) = &chunk.rows else {
                return None;
            };
            let start = local_row.checked_mul(self.num_slots)?;
            return rows.get(start..start + self.num_slots);
        }
        let PackedRows::U8(rows) = &self.rows else {
            return None;
        };
        let start = id.index().checked_mul(self.num_slots)?;
        rows.get(start..start + self.num_slots)
    }

    /// Borrow the packed `u16` row slice for `id` when rows are `u16` with no raw slots.
    #[inline]
    pub(crate) fn row_u16_slice(&self, id: StateId) -> Option<&[u16]> {
        if self.has_raw_slot {
            return None;
        }
        if !self.frontier_chunks.is_empty() {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            let HybridChunkRows::U16(rows) = &chunk.rows else {
                return None;
            };
            let start = local_row.checked_mul(self.num_slots)?;
            return rows.get(start..start + self.num_slots);
        }
        let PackedRows::U16(rows) = &self.rows else {
            return None;
        };
        let start = id.index().checked_mul(self.num_slots)?;
        rows.get(start..start + self.num_slots)
    }

    /// Return the precomputed mixed 64-bit hash for `(slot, id)`.
    #[inline]
    pub(crate) fn slot_hash(&self, slot: usize, id: u32) -> u64 {
        self.dicts[slot].get_hash(id)
    }

    /// Return the precomputed mixed `(lo, hi)` 128-bit hashes for `(slot, id)`.
    #[inline]
    pub(crate) fn slot_hash_128(&self, slot: usize, id: u32) -> (u64, u64) {
        let dict = &self.dicts[slot];
        (dict.get_hash(id), dict.get_hash_hi(id))
    }

    /// Sum the mixed 64-bit slot hashes of a `u8` packed row.
    #[inline]
    pub(crate) fn row_hash_u8(&self, row: &[u8]) -> u64 {
        let mut acc = 0_u64;
        for (dict, &id) in self.dicts.iter().zip(row.iter()) {
            acc = acc.wrapping_add(dict.get_hash(u32::from(id)));
        }
        acc
    }

    /// Sum the mixed 64-bit slot hashes of a `u16` packed row.
    #[inline]
    pub(crate) fn row_hash_u16(&self, row: &[u16]) -> u64 {
        let mut acc = 0_u64;
        for (dict, &id) in self.dicts.iter().zip(row.iter()) {
            acc = acc.wrapping_add(dict.get_hash(u32::from(id)));
        }
        acc
    }

    /// Sum the mixed 128-bit `(lo, hi)` slot hashes of a `u8` packed row.
    #[inline]
    pub(crate) fn row_hash_128_u8(&self, row: &[u8]) -> (u64, u64) {
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        for (dict, &id) in self.dicts.iter().zip(row.iter()) {
            let id32 = u32::from(id);
            lo = lo.wrapping_add(dict.get_hash(id32));
            hi = hi.wrapping_add(dict.get_hash_hi(id32));
        }
        (lo, hi)
    }

    /// Sum the mixed 128-bit `(lo, hi)` slot hashes of a `u16` packed row.
    #[inline]
    pub(crate) fn row_hash_128_u16(&self, row: &[u16]) -> (u64, u64) {
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        for (dict, &id) in self.dicts.iter().zip(row.iter()) {
            let id32 = u32::from(id);
            lo = lo.wrapping_add(dict.get_hash(id32));
            hi = hi.wrapping_add(dict.get_hash_hi(id32));
        }
        (lo, hi)
    }

    /// Check extensional equality of stored state `id` against `parent_id`
    /// patched with `(slots[i], out_ids[i])` when `has_extensional_alias()`.
    pub(super) fn equals_packed_delta_ids_extensional(
        &self,
        id_start: usize,
        parent_start: usize,
        dirty_mask: u64,
        slots: &[u8],
        out_ids: &[u16],
    ) -> bool {
        for (&s, &new_id) in slots.iter().zip(out_ids.iter()) {
            let slot = usize::from(s);
            let a = self.rows.get(id_start + slot);
            let b = u32::from(new_id);
            if a != b
                && !diodor_values::equal_value(self.dicts[slot].get(a), self.dicts[slot].get(b))
            {
                return false;
            }
        }
        for i in 0..self.num_slots {
            if (dirty_mask & (1_u64 << i)) != 0 {
                continue;
            }
            let a = self.rows.get(id_start + i);
            let b = self.rows.get(parent_start + i);
            if a != b && !diodor_values::equal_value(self.dicts[i].get(a), self.dicts[i].get(b)) {
                return false;
            }
        }
        true
    }

    /// Look up `val` in the frozen slot dictionary for `slot`, returning its
    /// `u16` dictionary ID if already interned (up to extensional equality when
    /// the slot dictionary is keyed by extensional hash) and representable in `u16`.
    #[inline]
    pub(crate) fn lookup_slot_u16(
        &self,
        slot: usize,
        val: &Value,
        table: &mut Vec<Option<PackPtrEntry>>,
    ) -> Option<u16> {
        let dict = self.dicts.get(slot)?;
        if let Some(id) = dict.lookup_small(val) {
            return u16::try_from(id).ok();
        }
        if !dict.uses_repr_hash {
            let ext_hash = value_hash(val);
            let id = dict.lookup_id_extensional(val, ext_hash)?;
            return u16::try_from(id).ok();
        }
        let id = lookup_slot_u32_with_table(self.id, slot, dict, val, None, table)?;
        u16::try_from(id).ok()
    }

    /// Copy the monotonic packed dictionary IDs of row `id` into `out`,
    /// writing [`u32::MAX`] for any raw-spilled slot, and return this packer's
    /// monotonic ID.
    #[inline]
    pub(crate) fn copy_row_ids(&self, id: StateId, out: &mut [u32]) -> Option<u64> {
        if self.num_slots > out.len() {
            return None;
        }
        if self.frontier_chunks.is_empty() {
            let start = id.index().checked_mul(self.num_slots)?;
            if start.checked_add(self.num_slots)? > self.rows.len() {
                return None;
            }
            self.rows
                .copy_row_into_slice(start, &mut out[..self.num_slots]);
        } else {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            let start = local_row.checked_mul(self.num_slots)?;
            if start.checked_add(self.num_slots)? > chunk.rows.len() {
                return None;
            }
            chunk
                .rows
                .copy_row_into_slice(start, &mut out[..self.num_slots]);
        }
        if self.has_raw_slot {
            for &raw_slot in &self.raw_slot_indices {
                if raw_slot < self.num_slots {
                    out[raw_slot] = u32::MAX;
                }
            }
        }
        Some(self.id)
    }

    /// Whether the underlying row buffer currently uses 1-byte `u8` storage
    /// with no raw-spilled columns.
    #[inline]
    pub(crate) const fn is_u8(&self) -> bool {
        if !self.frontier_chunks.is_empty() {
            return !self.has_raw_slot && self.frontier_row_width <= 1;
        }
        !self.has_raw_slot && matches!(self.rows, PackedRows::U8(_))
    }

    /// Whether the underlying row buffer uses 1-byte `u8` or 2-byte `u16` storage
    /// for all non-raw slots (including hybrid frontiers with raw-spilled columns).
    #[inline]
    pub(crate) const fn is_u8_or_hybrid(&self) -> bool {
        !self.frontier_chunks.is_empty()
            || matches!(self.rows, PackedRows::U8(_) | PackedRows::U16(_))
    }

    /// Whether the underlying row buffer currently uses 2-byte `u16` storage.
    #[inline]
    pub(crate) const fn is_u16_rows(&self) -> bool {
        if !self.frontier_chunks.is_empty() {
            return self.frontier_row_width == 2;
        }
        matches!(self.rows, PackedRows::U16(_))
    }

    /// Whether any slot has spilled to a rolling raw column.
    #[inline]
    pub(crate) const fn has_raw_slot(&self) -> bool {
        self.has_raw_slot
    }

    /// Bitmask of slots currently stored in rolling raw columns (`u64::MAX` if
    /// any slot `>= 64` is raw).
    #[inline]
    pub(crate) const fn raw_slot_mask(&self) -> u64 {
        self.raw_slot_mask
    }

    /// Sorted indices of slots currently stored in rolling raw columns.
    #[inline]
    pub(crate) fn raw_slot_indices(&self) -> &[usize] {
        &self.raw_slot_indices
    }

    /// Cached unmixed `fast_hash_value` for raw slot `slot` at frontier row `id`.
    #[inline]
    pub(crate) fn raw_hash(&self, slot: usize, id: StateId) -> Option<u64> {
        if !self.frontier_chunks.is_empty() {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            return self
                .chunk_raw_val_hash(chunk, local_row, slot)
                .map(|(_, h)| h);
        }
        self.raw_hashes.get(slot)?.get(id.index()).copied()
    }

    #[inline]
    pub(super) fn update_decoded_slice<T: Copy + Into<u32>>(
        &self,
        row: &[T],
        prev_row: &mut [u32],
        slots: &mut [Option<Value>],
        isolate_arcs: bool,
        mut on_change: impl FnMut(usize, &SlotDict, u32),
    ) {
        if isolate_arcs && self.has_small_arc_dict {
            crate::worker_caches::with(|caches| {
                let mut cache = caches.worker_dict_cache.borrow_mut();
                cache.prepare(self.id, self.num_slots);
                for (i, (prev_id, &raw_id)) in prev_row.iter_mut().zip(row.iter()).enumerate() {
                    let val_id: u32 = raw_id.into();
                    if val_id != *prev_id {
                        let dict = &self.dicts[i];
                        let raw = dict.get(val_id);
                        slots[i] = Some(if raw.is_arc_backed() {
                            cache.clone_value(i, val_id, dict)
                        } else {
                            raw.clone()
                        });
                        *prev_id = val_id;
                        on_change(i, dict, val_id);
                    }
                }
            });
        } else {
            for (i, (prev_id, &raw_id)) in prev_row.iter_mut().zip(row.iter()).enumerate() {
                let val_id: u32 = raw_id.into();
                if val_id != *prev_id {
                    let dict = &self.dicts[i];
                    slots[i] = Some(dict.get(val_id).clone());
                    *prev_id = val_id;
                    on_change(i, dict, val_id);
                }
            }
        }
    }

    #[inline]
    pub(super) fn update_decoded_row(
        &self,
        row_idx: usize,
        prev_row: &mut [u32],
        slots: &mut [Option<Value>],
        isolate_arcs: bool,
        on_change: impl FnMut(usize, &SlotDict, u32),
    ) {
        if let Some((chunk, local_row)) = self.locate_frontier_chunk(row_idx) {
            let start = local_row * self.num_slots;
            let end = start + self.num_slots;
            match &chunk.rows {
                HybridChunkRows::U8(rows) => {
                    self.update_decoded_slice(
                        &rows[start..end],
                        prev_row,
                        slots,
                        isolate_arcs,
                        on_change,
                    );
                }
                HybridChunkRows::U16(rows) => {
                    self.update_decoded_slice(
                        &rows[start..end],
                        prev_row,
                        slots,
                        isolate_arcs,
                        on_change,
                    );
                }
            }
            return;
        }
        let start = row_idx * self.num_slots;
        let end = start + self.num_slots;
        match &self.rows {
            PackedRows::U8(rows) => {
                self.update_decoded_slice(
                    &rows[start..end],
                    prev_row,
                    slots,
                    isolate_arcs,
                    on_change,
                );
            }
            PackedRows::U16(rows) => {
                self.update_decoded_slice(
                    &rows[start..end],
                    prev_row,
                    slots,
                    isolate_arcs,
                    on_change,
                );
            }
            PackedRows::U32(rows) => {
                self.update_decoded_slice(
                    &rows[start..end],
                    prev_row,
                    slots,
                    isolate_arcs,
                    on_change,
                );
            }
        }
    }

    #[inline]
    pub(super) fn copy_frontier_row_into(&self, row_idx: usize, out: &mut Vec<u32>) {
        if let Some((chunk, local_row)) = self.locate_frontier_chunk(row_idx) {
            chunk
                .rows
                .copy_row_into(local_row * self.num_slots, self.num_slots, out);
        } else {
            self.rows
                .copy_row_into(row_idx * self.num_slots, self.num_slots, out);
        }
    }
}
