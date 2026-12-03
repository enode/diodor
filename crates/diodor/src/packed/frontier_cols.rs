use diodor_search::StateId;
use diodor_values::Value;
use rayon::prelude::*;

use crate::provider::State;

use super::dict::{SlotDict, value_hash};
use super::hybrid::{FrontierChunk, SparseFrontierPatch, SparseSlotEdit};
use super::rows::PackedRows;

#[derive(Default)]
pub(super) struct SparseBatch {
    pub(super) patches: Vec<SparseFrontierPatch>,
    pub(super) edits: Vec<SparseSlotEdit>,
}

impl SparseBatch {
    pub(super) fn extend_from(
        &mut self,
        patches: Vec<SparseFrontierPatch>,
        edits: Vec<SparseSlotEdit>,
    ) {
        if patches.is_empty() {
            return;
        }
        if self.patches.is_empty() {
            self.patches = patches;
            self.edits = edits;
            return;
        }
        let base = u32::try_from(self.edits.len()).unwrap_or(u32::MAX);
        self.patches.reserve(patches.len());
        for mut p in patches {
            p.edits_start = p.edits_start.saturating_add(base);
            self.patches.push(p);
        }
        self.edits.extend(edits);
    }
}

#[inline]
pub(super) const fn update_slot_hash128(
    i: usize,
    (new_lo, new_hi): (u64, u64),
    (slot_lo, total_lo, slot_hi, total_hi): (&mut [u64], &mut u64, &mut [u64], &mut u64),
) {
    *total_lo = total_lo.wrapping_sub(slot_lo[i]).wrapping_add(new_lo);
    *total_hi = total_hi.wrapping_sub(slot_hi[i]).wrapping_add(new_hi);
    slot_lo[i] = new_lo;
    slot_hi[i] = new_hi;
}

/// Maximum per-slot dictionary cardinality retained in rolling `--fingerprint`
/// frontier packing before spilling that individual slot to a raw column.
/// Fits in `u16` (`<= 65,536`) so `SingleSlotU16Bitmap` and `PackedVerdictCache`
/// stay active on medium-cardinality slots while keeping dictionary RSS bounded.
pub(super) const FRONTIER_DICT_MAX_SLOT_CARDINALITY: usize = 20_480;
/// Early-spill threshold for high-churn slots whose values are mostly unique
/// on a single frontier layer (e.g. `network`, `messages`, `log`, `es`).
pub(super) const FRONTIER_DICT_EARLY_SPILL_CARDINALITY: usize = 1024;

pub(super) enum FrontierCol {
    PackedU8(Vec<u8>),
    PackedU16(Vec<u16>),
    Raw {
        values: Vec<Value>,
        hashes: Vec<u64>,
        already_raw: bool,
    },
}

#[inline]
pub(super) fn find_sparse_edit<'a>(
    patch: &SparseFrontierPatch,
    edits: &'a [SparseSlotEdit],
    slot_idx: usize,
) -> Option<&'a SparseSlotEdit> {
    if slot_idx < 64 && (patch.edit_mask & (1_u64 << slot_idx)) == 0 {
        return None;
    }
    let start = usize::try_from(patch.edits_start).unwrap_or(0);
    let end = start + usize::from(patch.edits_len);
    let slot_u16 = u16::try_from(slot_idx).ok()?;
    edits[start..end].iter().rev().find(|e| e.slot == slot_u16)
}

pub(super) struct OldFrontier<'a> {
    pub(super) num_slots: usize,
    pub(super) rows: &'a PackedRows,
    pub(super) raw_cols: &'a [Vec<Value>],
    pub(super) raw_hashes: &'a [Vec<u64>],
    pub(super) chunks: &'a [FrontierChunk],
    pub(super) chunk_ends: &'a [usize],
    pub(super) raw_slot_pos: &'a [u16],
    pub(super) num_raw: usize,
}

impl<'a> OldFrontier<'a> {
    #[inline]
    pub(super) fn row_count(&self) -> usize {
        if let Some(&last) = self.chunk_ends.last() {
            last
        } else {
            self.rows.len().checked_div(self.num_slots).unwrap_or(0)
        }
    }

    #[inline]
    pub(super) fn locate_chunk(&self, row_idx: usize) -> Option<(&'a FrontierChunk, usize)> {
        let mut base = 0;
        for (ci, &end) in self.chunk_ends.iter().enumerate() {
            if row_idx < end {
                return Some((&self.chunks[ci], row_idx - base));
            }
            base = end;
        }
        None
    }

    #[inline]
    pub(super) fn get_id(&self, row_idx: usize, slot_idx: usize) -> u32 {
        if let Some((chunk, local_row)) = self.locate_chunk(row_idx) {
            return chunk.rows.get(local_row * self.num_slots + slot_idx);
        }
        self.rows.get(row_idx * self.num_slots + slot_idx)
    }

    #[inline]
    pub(super) fn get_raw(&self, row_idx: usize, slot_idx: usize) -> (&'a Value, u64) {
        if let Some((chunk, local_row)) = self.locate_chunk(row_idx)
            && let Some(&pos_u16) = self.raw_slot_pos.get(slot_idx)
        {
            let idx = local_row * self.num_raw + usize::from(pos_u16);
            return (&chunk.raw_values[idx], chunk.raw_hashes[idx]);
        }
        (
            &self.raw_cols[slot_idx][row_idx],
            self.raw_hashes[slot_idx][row_idx],
        )
    }
}

pub(super) fn collect_raw_col_tail_par(
    old: &OldFrontier<'_>,
    sparse: &SparseBatch,
    states: &[(Option<StateId>, State)],
    slot_idx: usize,
) -> (Vec<Value>, Vec<u64>) {
    let (mut col, mut hashes): (Vec<Value>, Vec<u64>) = sparse
        .patches
        .par_iter()
        .map(|patch| {
            if let Some(edit) = find_sparse_edit(patch, &sparse.edits, slot_idx) {
                let h = if edit.has_hash {
                    edit.raw_hash
                } else {
                    value_hash(&edit.value)
                };
                (edit.value.clone(), h)
            } else {
                let p_row = usize::try_from(patch.parent_row).unwrap_or(0);
                let (v, h) = old.get_raw(p_row, slot_idx);
                (v.clone(), h)
            }
        })
        .unzip();
    if !states.is_empty() {
        let (s_col, s_hashes): (Vec<Value>, Vec<u64>) = states
            .par_iter()
            .filter_map(|(_, state)| {
                let val = state
                    .compact_slots()
                    .and_then(|slots| slots.get(slot_idx))
                    .and_then(Option::as_ref)?;
                Some((val.clone(), value_hash(val)))
            })
            .unzip();
        col.extend(s_col);
        hashes.extend(s_hashes);
    }
    (col, hashes)
}

pub(super) fn collect_raw_col_tail(
    old: &OldFrontier<'_>,
    sparse: &SparseBatch,
    states: &[(Option<StateId>, State)],
    slot_idx: usize,
    use_par: bool,
) -> (Vec<Value>, Vec<u64>) {
    let total = sparse.patches.len() + states.len();
    if use_par && total >= 4096 {
        return collect_raw_col_tail_par(old, sparse, states, slot_idx);
    }
    let mut col = Vec::with_capacity(total);
    let mut hashes = Vec::with_capacity(total);
    for patch in &sparse.patches {
        if let Some(edit) = find_sparse_edit(patch, &sparse.edits, slot_idx) {
            hashes.push(if edit.has_hash {
                edit.raw_hash
            } else {
                value_hash(&edit.value)
            });
            col.push(edit.value.clone());
        } else {
            let p_row = usize::try_from(patch.parent_row).unwrap_or(0);
            let (v, h) = old.get_raw(p_row, slot_idx);
            col.push(v.clone());
            hashes.push(h);
        }
    }
    for (_, state) in states {
        if let Some(val) = state
            .compact_slots()
            .and_then(|slots| slots.get(slot_idx))
            .and_then(Option::as_ref)
        {
            hashes.push(value_hash(val));
            col.push(val.clone());
        }
    }
    (col, hashes)
}

pub(super) fn collect_raw_col_with_prefix_and_sparse(
    (old, prefix_chunks): (&OldFrontier<'_>, &[FrontierChunk]),
    num_slots: usize,
    dict: &SlotDict,
    sparse: &SparseBatch,
    states: &[(Option<StateId>, State)],
    slot_idx: usize,
) -> (Vec<Value>, Vec<u64>) {
    let prefix_count: usize = prefix_chunks
        .iter()
        .map(|c| c.rows.len().checked_div(num_slots).unwrap_or(0))
        .sum();
    let mut col = Vec::with_capacity(prefix_count + sparse.patches.len() + states.len());
    let mut hashes = Vec::with_capacity(prefix_count + sparse.patches.len() + states.len());
    let dict_raw_hashes: Vec<u64> = dict.values.iter().map(value_hash).collect();
    for chunk in prefix_chunks {
        let chunk_rows = chunk.rows.len().checked_div(num_slots).unwrap_or(0);
        for row_idx in 0..chunk_rows {
            let id = chunk.rows.get(row_idx * num_slots + slot_idx);
            let id_usize = usize::try_from(id).unwrap_or(0);
            col.push(dict.get(id).clone());
            hashes.push(dict_raw_hashes.get(id_usize).copied().unwrap_or(0));
        }
    }
    for patch in &sparse.patches {
        if let Some(edit) = find_sparse_edit(patch, &sparse.edits, slot_idx) {
            hashes.push(if edit.has_hash {
                edit.raw_hash
            } else {
                value_hash(&edit.value)
            });
            col.push(edit.value.clone());
        } else {
            let p_row = usize::try_from(patch.parent_row).unwrap_or(0);
            let id = old.get_id(p_row, slot_idx);
            let id_usize = usize::try_from(id).unwrap_or(0);
            col.push(dict.get(id).clone());
            hashes.push(dict_raw_hashes.get(id_usize).copied().unwrap_or(0));
        }
    }
    for (_, state) in states {
        if let Some(val) = state
            .compact_slots()
            .and_then(|slots| slots.get(slot_idx))
            .and_then(Option::as_ref)
        {
            hashes.push(value_hash(val));
            col.push(val.clone());
        }
    }
    (col, hashes)
}

#[inline]
pub(super) const fn should_spill_frontier_dict(
    dict_len: usize,
    dict_start_len: usize,
    row_i: usize,
) -> bool {
    let high_churn = row_i >= 1024
        && dict_len > FRONTIER_DICT_EARLY_SPILL_CARDINALITY
        && (dict_len - dict_start_len) * 2 > row_i;
    dict_len > FRONTIER_DICT_MAX_SLOT_CARDINALITY || high_churn
}

pub(super) fn spill_frontier_col(
    (slot_idx, num_slots): (usize, usize),
    dict: &mut SlotDict,
    is_raw: &mut bool,
    rows: (&OldFrontier<'_>, &[FrontierChunk]),
    sparse: &SparseBatch,
    states: &[(Option<StateId>, State)],
) -> FrontierCol {
    let (values, hashes) =
        collect_raw_col_with_prefix_and_sparse(rows, num_slots, dict, sparse, states, slot_idx);
    *is_raw = true;
    *dict = SlotDict::default();
    FrontierCol::Raw {
        values,
        hashes,
        already_raw: false,
    }
}

pub(super) type FrontierStateTail<'a> = (&'a [Option<usize>], &'a [(Option<StateId>, State)]);

#[inline]
pub(super) fn pack_frontier_slot_value(
    dict: &mut SlotDict,
    old: &OldFrontier<'_>,
    parent_row: Option<usize>,
    slot_idx: usize,
    value: Option<&Value>,
    ext_hash_opt: Option<u64>,
) -> u32 {
    let Some(value) = value else {
        return 0;
    };
    if let Some(p_row) = parent_row {
        let p_id = old.get_id(p_row, slot_idx);
        if dict.get(p_id).same_representation(value) {
            return p_id;
        }
    }
    dict.intern_hashed(slot_idx, value, ext_hash_opt)
}

pub(super) fn pack_sparse_col_entries(
    slot_idx: usize,
    dict: &mut SlotDict,
    old: &OldFrontier<'_>,
    sparse: &SparseBatch,
    dict_start_len: usize,
    (col, max_id): (&mut Vec<u16>, &mut u32),
) -> bool {
    for (row_i, patch) in sparse.patches.iter().enumerate() {
        let p_row = usize::try_from(patch.parent_row).unwrap_or(0);
        let id = if let Some(edit) = find_sparse_edit(patch, &sparse.edits, slot_idx) {
            pack_frontier_slot_value(
                dict,
                old,
                Some(p_row),
                slot_idx,
                Some(&edit.value),
                edit.has_hash.then_some(edit.raw_hash),
            )
        } else {
            old.get_id(p_row, slot_idx)
        };
        if should_spill_frontier_dict(dict.values.len(), dict_start_len, row_i) {
            return false;
        }
        *max_id = (*max_id).max(id);
        col.push(u16::try_from(id).unwrap_or(0));
    }
    true
}

pub(super) fn pack_state_col_entries(
    slot_idx: usize,
    dict: &mut SlotDict,
    old: &OldFrontier<'_>,
    (parent_rows, states): FrontierStateTail<'_>,
    (row_offset, dict_start_len): (usize, usize),
    (col, max_id): (&mut Vec<u16>, &mut u32),
) -> bool {
    let slot_bit = (slot_idx < 64).then(|| 1_u64 << slot_idx);
    for (s_i, ((_, state), &parent_row)) in states.iter().zip(parent_rows.iter()).enumerate() {
        let id = if let (Some(p_row), Some(bit), Some(mask)) =
            (parent_row, slot_bit, state.dirty_mask())
            && (mask & bit) == 0
        {
            old.get_id(p_row, slot_idx)
        } else {
            let value = state
                .compact_slots()
                .and_then(|slots| slots.get(slot_idx))
                .and_then(Option::as_ref);
            pack_frontier_slot_value(dict, old, parent_row, slot_idx, value, None)
        };
        if should_spill_frontier_dict(dict.values.len(), dict_start_len, row_offset + s_i) {
            return false;
        }
        *max_id = (*max_id).max(id);
        col.push(u16::try_from(id).unwrap_or(0));
    }
    true
}

pub(super) fn pack_frontier_col(
    (slot_idx, num_slots): (usize, usize),
    dict: &mut SlotDict,
    is_raw: &mut bool,
    (old, prefix_chunks): (&OldFrontier<'_>, &[FrontierChunk]),
    sparse: &SparseBatch,
    (parent_rows, states): FrontierStateTail<'_>,
    use_par: bool,
) -> FrontierCol {
    if *is_raw {
        let (values, hashes) = collect_raw_col_tail(old, sparse, states, slot_idx, use_par);
        return FrontierCol::Raw {
            values,
            hashes,
            already_raw: true,
        };
    }
    let mut col = Vec::with_capacity(sparse.patches.len() + states.len());
    let mut max_id = 0_u32;
    let dict_start_len = dict.values.len();
    let ok = pack_sparse_col_entries(
        slot_idx,
        dict,
        old,
        sparse,
        dict_start_len,
        (&mut col, &mut max_id),
    ) && pack_state_col_entries(
        slot_idx,
        dict,
        old,
        (parent_rows, states),
        (sparse.patches.len(), dict_start_len),
        (&mut col, &mut max_id),
    );
    if !ok {
        return spill_frontier_col(
            (slot_idx, num_slots),
            dict,
            is_raw,
            (old, prefix_chunks),
            sparse,
            states,
        );
    }
    if u8::try_from(max_id).is_ok() {
        FrontierCol::PackedU8(
            col.into_iter()
                .map(|x| u8::try_from(x).unwrap_or(0))
                .collect(),
        )
    } else {
        FrontierCol::PackedU16(col)
    }
}

pub(super) fn scatter_frontier_u8_slice(
    tail: &mut [u8],
    num_slots: usize,
    cols: &[FrontierCol],
    use_par: bool,
) {
    let write_row = |row_idx: usize, dst: &mut [u8]| {
        for (slot_idx, cell) in dst.iter_mut().enumerate() {
            if let FrontierCol::PackedU8(col) = &cols[slot_idx] {
                *cell = col[row_idx];
            }
        }
    };
    if use_par {
        tail.par_chunks_mut(num_slots * 1024)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base_row = chunk_idx * 1024;
                for (offset, dst) in chunk.chunks_exact_mut(num_slots).enumerate() {
                    write_row(base_row + offset, dst);
                }
            });
    } else {
        for (row_idx, dst) in tail.chunks_exact_mut(num_slots).enumerate() {
            write_row(row_idx, dst);
        }
    }
}

pub(super) fn scatter_frontier_u16_slice(
    tail: &mut [u16],
    num_slots: usize,
    cols: &[FrontierCol],
    use_par: bool,
) {
    let write_row = |row_idx: usize, dst: &mut [u16]| {
        for (slot_idx, cell) in dst.iter_mut().enumerate() {
            match &cols[slot_idx] {
                FrontierCol::PackedU8(col) => *cell = u16::from(col[row_idx]),
                FrontierCol::PackedU16(col) => *cell = col[row_idx],
                FrontierCol::Raw { .. } => {}
            }
        }
    };
    if use_par {
        tail.par_chunks_mut(num_slots * 1024)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base_row = chunk_idx * 1024;
                for (offset, dst) in chunk.chunks_exact_mut(num_slots).enumerate() {
                    write_row(base_row + offset, dst);
                }
            });
    } else {
        for (row_idx, dst) in tail.chunks_exact_mut(num_slots).enumerate() {
            write_row(row_idx, dst);
        }
    }
}

pub(super) fn scatter_frontier_rows_into(
    rows: &mut PackedRows,
    count: usize,
    num_slots: usize,
    cols: &[FrontierCol],
    use_par: bool,
) {
    if cols.iter().any(|c| matches!(c, FrontierCol::PackedU16(_))) {
        rows.widen_to_u16();
    }
    match rows {
        PackedRows::U8(buf) => {
            let old_len = buf.len();
            buf.resize(old_len + count * num_slots, 0);
            scatter_frontier_u8_slice(&mut buf[old_len..], num_slots, cols, use_par);
        }
        PackedRows::U16(buf) => {
            let old_len = buf.len();
            buf.resize(old_len + count * num_slots, 0);
            scatter_frontier_u16_slice(&mut buf[old_len..], num_slots, cols, use_par);
        }
        PackedRows::U32(_) => {}
    }
}

pub(super) fn scatter_columns(
    rows: &mut PackedRows,
    old_rows_len: usize,
    num_slots: usize,
    cols: &[Vec<u32>],
) {
    let added = cols.first().map_or(0, Vec::len);
    match rows {
        PackedRows::U8(buf) => {
            buf.resize(old_rows_len + added * num_slots, 0);
            buf[old_rows_len..]
                .par_chunks_mut(num_slots * 1024)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base_row = chunk_idx * 1024;
                    for (offset, dst) in chunk.chunks_exact_mut(num_slots).enumerate() {
                        let row_idx = base_row + offset;
                        for (slot_idx, cell) in dst.iter_mut().enumerate() {
                            *cell = u8::try_from(cols[slot_idx][row_idx]).unwrap_or(0);
                        }
                    }
                });
        }
        PackedRows::U16(buf) => {
            buf.resize(old_rows_len + added * num_slots, 0);
            buf[old_rows_len..]
                .par_chunks_mut(num_slots * 1024)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base_row = chunk_idx * 1024;
                    for (offset, dst) in chunk.chunks_exact_mut(num_slots).enumerate() {
                        let row_idx = base_row + offset;
                        for (slot_idx, cell) in dst.iter_mut().enumerate() {
                            *cell = u16::try_from(cols[slot_idx][row_idx]).unwrap_or(0);
                        }
                    }
                });
        }
        PackedRows::U32(buf) => {
            buf.resize(old_rows_len + added * num_slots, 0);
            buf[old_rows_len..]
                .par_chunks_mut(num_slots * 1024)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base_row = chunk_idx * 1024;
                    for (offset, dst) in chunk.chunks_exact_mut(num_slots).enumerate() {
                        let row_idx = base_row + offset;
                        for (slot_idx, cell) in dst.iter_mut().enumerate() {
                            *cell = cols[slot_idx][row_idx];
                        }
                    }
                });
        }
    }
}

#[inline]
pub(super) fn pack_slot_value_hashed(
    dict: &mut SlotDict,
    old_rows: &PackedRows,
    parent_start: Option<usize>,
    slot_idx: usize,
    value: Option<&Value>,
    ext_hash_opt: Option<u64>,
) -> u32 {
    let Some(value) = value else {
        return 0;
    };
    if let Some(p_start) = parent_start {
        let p_id = old_rows.get(p_start + slot_idx);
        if dict.get(p_id).same_representation(value) {
            return p_id;
        }
    }
    dict.intern_hashed(slot_idx, value, ext_hash_opt)
}

#[inline]
pub(super) fn pack_slot_value(
    dict: &mut SlotDict,
    old_rows: &PackedRows,
    parent_start: Option<usize>,
    slot_idx: usize,
    value: Option<&Value>,
    unchanged_from_parent: bool,
) -> u32 {
    if unchanged_from_parent && let Some(p_start) = parent_start {
        return old_rows.get(p_start + slot_idx);
    }
    pack_slot_value_hashed(dict, old_rows, parent_start, slot_idx, value, None)
}
