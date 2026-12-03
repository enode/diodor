use diodor_search::StateId;
use diodor_values::Value;
use rayon::prelude::*;

use crate::provider::State;

use super::FramePacker;
use super::dict::{SlotDict, value_hash};
use super::frontier_cols::{
    FrontierCol, OldFrontier, SparseBatch, pack_frontier_col, scatter_frontier_rows_into,
    update_slot_hash128,
};
use super::hybrid::{FrontierChunk, HybridChunkRows, HybridFrontierChunk};
use super::rows::PackedRows;

impl FramePacker {
    pub(super) fn pack_frontier_cols(
        &mut self,
        prefix_chunks: &[FrontierChunk],
        sparse: &SparseBatch,
        states: &[(Option<StateId>, State)],
        use_par: bool,
    ) -> Vec<FrontierCol> {
        let num_slots = self.num_slots;
        let old = OldFrontier {
            num_slots,
            rows: &self.rows,
            raw_cols: &self.raw_cols,
            raw_hashes: &self.raw_hashes,
            chunks: &self.frontier_chunks,
            chunk_ends: &self.frontier_chunk_ends,
            raw_slot_pos: &self.raw_slot_pos,
            num_raw: self.raw_slot_indices.len(),
        };
        let old_row_count = old.row_count();
        let parent_rows: Vec<Option<usize>> = states
            .iter()
            .map(|(parent_id, _)| parent_id.map(StateId::index).filter(|&r| r < old_row_count))
            .collect();
        if use_par && num_slots > 1 {
            self.dicts
                .par_iter_mut()
                .zip(self.raw_slot.par_iter_mut())
                .enumerate()
                .map(|(slot_idx, (dict, is_raw))| {
                    pack_frontier_col(
                        (slot_idx, num_slots),
                        dict,
                        is_raw,
                        (&old, prefix_chunks),
                        sparse,
                        (&parent_rows, states),
                        use_par,
                    )
                })
                .collect()
        } else {
            self.dicts
                .iter_mut()
                .zip(self.raw_slot.iter_mut())
                .enumerate()
                .map(|(slot_idx, (dict, is_raw))| {
                    pack_frontier_col(
                        (slot_idx, num_slots),
                        dict,
                        is_raw,
                        (&old, prefix_chunks),
                        sparse,
                        (&parent_rows, states),
                        use_par,
                    )
                })
                .collect()
        }
    }

    pub(super) fn update_hybrid_row_hashes128(
        &self,
        row_idx: usize,
        prev_row: &mut [u32],
        slots: &mut [Option<Value>],
        hashes: (&mut [u64], &mut u64, &mut [u64], &mut u64),
        isolate_arcs: bool,
    ) {
        let (slot_lo, total_lo, slot_hi, total_hi) = hashes;
        let view = self.frontier_parent_row(StateId::from_index(row_idx));
        let start = row_idx * self.num_slots;
        let mut step = |i: usize, clone_dict: &mut dyn FnMut(usize, u32, &SlotDict) -> Value| {
            if self.raw_slot[i] {
                let (v, h_opt) = match view {
                    Some(v) => self.raw_val_hash_from_view(v, i),
                    None => self.frontier_raw_val_hash(row_idx, i),
                };
                if v.is_arc_backed() && slots[i].as_ref().is_some_and(|prev| prev.ptr_eq(v)) {
                    return;
                }
                slots[i] = Some(v.clone());
                let raw = h_opt.unwrap_or_else(|| value_hash(v));
                let new_lo = crate::provider::mix_slot_hash(i, raw);
                let new_hi =
                    crate::provider::mix_slot_hash_hi(i, crate::provider::mix_raw_hash_hi(raw));
                update_slot_hash128(i, (new_lo, new_hi), (slot_lo, total_lo, slot_hi, total_hi));
                return;
            }
            let val_id = match view {
                Some(v) => v.row.get(i),
                None => self.rows.get(start + i),
            };
            if val_id != prev_row[i] {
                let dict = &self.dicts[i];
                slots[i] = Some(clone_dict(i, val_id, dict));
                prev_row[i] = val_id;
                let pair = (dict.get_hash(val_id), dict.get_hash_hi(val_id));
                update_slot_hash128(i, pair, (slot_lo, total_lo, slot_hi, total_hi));
            }
        };
        if isolate_arcs && self.has_small_arc_dict {
            crate::worker_caches::with(|caches| {
                let mut cache = caches.worker_dict_cache.borrow_mut();
                cache.prepare(self.id, self.num_slots);
                for i in 0..self.num_slots {
                    step(i, &mut |slot, id, dict| cache.clone_value(slot, id, dict));
                }
            });
        } else {
            for i in 0..self.num_slots {
                step(i, &mut |_, id, dict| dict.get(id).clone());
            }
        }
    }

    pub(super) fn fill_hashes128(
        &self,
        row_idx: usize,
        prev_row: &[u32],
        (slot_lo, total_lo, slot_hi, total_hi): (&mut Vec<u64>, &mut u64, &mut Vec<u64>, &mut u64),
    ) {
        slot_lo.clear();
        slot_hi.clear();
        let view = self
            .has_raw_slot
            .then(|| self.frontier_parent_row(StateId::from_index(row_idx)))
            .flatten();
        let mut acc_lo = 0_u64;
        let mut acc_hi = 0_u64;
        for (i, (dict, &val_id)) in self.dicts.iter().zip(prev_row.iter()).enumerate() {
            let (h_lo, h_hi) = if self.has_raw_slot && self.raw_slot[i] {
                let (v, h_opt) = match view {
                    Some(v) => self.raw_val_hash_from_view(v, i),
                    None => self.frontier_raw_val_hash(row_idx, i),
                };
                let raw = h_opt.unwrap_or_else(|| value_hash(v));
                (
                    crate::provider::mix_slot_hash(i, raw),
                    crate::provider::mix_slot_hash_hi(i, crate::provider::mix_raw_hash_hi(raw)),
                )
            } else {
                (dict.get_hash(val_id), dict.get_hash_hi(val_id))
            };
            slot_lo.push(h_lo);
            slot_hi.push(h_hi);
            acc_lo = acc_lo.wrapping_add(h_lo);
            acc_hi = acc_hi.wrapping_add(h_hi);
        }
        *total_lo = acc_lo;
        *total_hi = acc_hi;
    }

    pub(super) fn update_hybrid_row(
        &self,
        row_idx: usize,
        prev_row: &mut [u32],
        slots: &mut [Option<Value>],
        isolate_arcs: bool,
    ) {
        let view = self.frontier_parent_row(StateId::from_index(row_idx));
        let start = row_idx * self.num_slots;
        if isolate_arcs && self.has_small_arc_dict {
            crate::worker_caches::with(|caches| {
                let mut cache = caches.worker_dict_cache.borrow_mut();
                cache.prepare(self.id, self.num_slots);
                for i in 0..self.num_slots {
                    if self.raw_slot[i] {
                        let (v, _) = match view {
                            Some(v) => self.raw_val_hash_from_view(v, i),
                            None => self.frontier_raw_val_hash(row_idx, i),
                        };
                        slots[i] = Some(v.clone());
                        continue;
                    }
                    let val_id = match view {
                        Some(v) => v.row.get(i),
                        None => self.rows.get(start + i),
                    };
                    if val_id != prev_row[i] {
                        slots[i] = Some(cache.clone_value(i, val_id, &self.dicts[i]));
                        prev_row[i] = val_id;
                    }
                }
            });
        } else {
            for i in 0..self.num_slots {
                if self.raw_slot[i] {
                    let (v, _) = match view {
                        Some(v) => self.raw_val_hash_from_view(v, i),
                        None => self.frontier_raw_val_hash(row_idx, i),
                    };
                    slots[i] = Some(v.clone());
                    continue;
                }
                let val_id = match view {
                    Some(v) => v.row.get(i),
                    None => self.rows.get(start + i),
                };
                if val_id != prev_row[i] {
                    slots[i] = Some(self.dicts[i].get(val_id).clone());
                    prev_row[i] = val_id;
                }
            }
        }
    }
    pub(super) fn finish_replace_frontier_with_tail(
        &mut self,
        (prefix_chunks, prefix_ends, prefix_count, prefix_any_u16): (
            Vec<FrontierChunk>,
            Vec<usize>,
            usize,
            bool,
        ),
        sparse: SparseBatch,
        states: Vec<(Option<StateId>, State)>,
    ) -> Result<usize, Vec<(Option<StateId>, State)>> {
        if !states.iter().all(|(_, s)| {
            s.compact_slots()
                .is_some_and(|slots| slots.len() == self.num_slots)
        }) {
            return Err(states);
        }
        if self.template.is_none()
            && let Some((_, first)) = states.first()
        {
            self.template = Some(first.clone());
        }
        if self.raw_slot.is_empty() {
            self.raw_slot.resize(self.num_slots, false);
            self.raw_cols.resize_with(self.num_slots, Vec::new);
            self.raw_hashes.resize_with(self.num_slots, Vec::new);
        }
        let tail_count = sparse.patches.len() + states.len();
        let total_rows = prefix_count + tail_count;
        let old_rows = self.frontier_chunk_ends.last().copied().unwrap_or(0);
        let use_par =
            (tail_count >= 4096 || old_rows >= 4096) && rayon::current_thread_index().is_some();
        let cols = self.pack_frontier_cols(&prefix_chunks, &sparse, &states, use_par);
        let any_newly_spilled = cols.iter().any(|c| {
            matches!(
                c,
                FrontierCol::Raw {
                    already_raw: false,
                    ..
                }
            )
        });
        if !prefix_chunks.is_empty() && !any_newly_spilled {
            self.install_chunked_tail_frontier(
                (prefix_chunks, prefix_ends, prefix_any_u16),
                (tail_count, total_rows, use_par),
                cols,
                sparse,
                states,
            );
            return Ok(total_rows);
        }
        self.install_flattened_tail_frontier(
            (prefix_chunks, prefix_count, prefix_any_u16),
            (tail_count, use_par),
            cols,
            sparse,
            states,
        );
        Ok(total_rows)
    }

    pub(super) fn install_flattened_tail_frontier(
        &mut self,
        (prefix_chunks, prefix_count, prefix_any_u16): (Vec<FrontierChunk>, usize, bool),
        (tail_count, use_par): (usize, bool),
        cols: Vec<FrontierCol>,
        sparse: SparseBatch,
        states: Vec<(Option<StateId>, State)>,
    ) {
        let (mut prefix_rows, mut prefix_raw_cols, mut prefix_raw_hashes) = flatten_frontier_chunks(
            prefix_chunks,
            self.num_slots,
            prefix_count,
            prefix_any_u16,
            &self.raw_slot_indices,
        );
        scatter_frontier_rows_into(&mut prefix_rows, tail_count, self.num_slots, &cols, use_par);
        for (slot_idx, col) in cols.into_iter().enumerate() {
            match col {
                FrontierCol::Raw {
                    values,
                    hashes,
                    already_raw: true,
                } => {
                    prefix_raw_cols[slot_idx].extend(values);
                    prefix_raw_hashes[slot_idx].extend(hashes);
                }
                FrontierCol::Raw {
                    values,
                    hashes,
                    already_raw: false,
                } => {
                    prefix_raw_cols[slot_idx] = values;
                    prefix_raw_hashes[slot_idx] = hashes;
                }
                FrontierCol::PackedU8(_) | FrontierCol::PackedU16(_) => {}
            }
        }
        let old_chunks = std::mem::take(&mut self.frontier_chunks);
        self.frontier_chunk_ends.clear();
        self.frontier_row_width = 1;
        std::mem::swap(&mut self.raw_cols, &mut prefix_raw_cols);
        std::mem::swap(&mut self.raw_hashes, &mut prefix_raw_hashes);
        self.replace_rows_recycling(prefix_rows);
        self.refresh_raw_metadata();
        self.recycle_frontier_chunks(old_chunks, use_par);
        if use_par {
            states.into_par_iter().for_each(drop);
            sparse.edits.into_par_iter().for_each(drop);
            prefix_raw_cols.into_par_iter().for_each(drop);
        }
    }

    pub(super) fn install_chunked_tail_frontier(
        &mut self,
        (mut prefix_chunks, mut prefix_ends, prefix_any_u16): (
            Vec<FrontierChunk>,
            Vec<usize>,
            bool,
        ),
        (tail_count, total_rows, use_par): (usize, usize, bool),
        cols: Vec<FrontierCol>,
        sparse: SparseBatch,
        states: Vec<(Option<StateId>, State)>,
    ) {
        let (tail_chunk, tail_any_u16) = build_tail_frontier_chunk(
            self.num_slots,
            tail_count,
            &self.raw_slot_indices,
            cols,
            use_par,
        );
        prefix_chunks.push(tail_chunk);
        prefix_ends.push(total_rows);
        let old_chunks = std::mem::replace(&mut self.frontier_chunks, prefix_chunks);
        self.frontier_chunk_ends = prefix_ends;
        self.frontier_row_width = if prefix_any_u16 || tail_any_u16 { 2 } else { 1 };
        self.replace_rows_recycling(PackedRows::new());
        let old_raw_cols = std::mem::replace(
            &mut self.raw_cols,
            (0..self.num_slots).map(|_| Vec::new()).collect(),
        );
        let old_raw_hashes = std::mem::replace(
            &mut self.raw_hashes,
            (0..self.num_slots).map(|_| Vec::new()).collect(),
        );
        self.refresh_raw_metadata();
        self.recycle_frontier_chunks(old_chunks, use_par);
        if use_par {
            states.into_par_iter().for_each(drop);
            sparse.edits.into_par_iter().for_each(drop);
            old_raw_cols.into_par_iter().for_each(drop);
            drop(old_raw_hashes);
        }
    }

    pub(super) fn collect_zero_copy_chunks(
        &self,
        packed_u8_chunks: Vec<Vec<u8>>,
        packed_u16_chunks: Vec<Vec<u16>>,
        unpacked_hybrid: Vec<HybridFrontierChunk>,
        hybrid_any_u16: bool,
    ) -> Option<(Vec<FrontierChunk>, Vec<usize>, usize, bool)> {
        let cap = packed_u8_chunks.len() + packed_u16_chunks.len() + unpacked_hybrid.len();
        let mut new_chunks = Vec::with_capacity(cap);
        let mut new_ends = Vec::with_capacity(cap);
        let mut total_rows = 0_usize;
        let mut any_u16 = hybrid_any_u16;
        for buf in packed_u8_chunks {
            if buf.is_empty() {
                continue;
            }
            if self.has_raw_slot || !buf.len().is_multiple_of(self.num_slots) {
                return None;
            }
            total_rows += buf.len() / self.num_slots;
            new_ends.push(total_rows);
            new_chunks.push(FrontierChunk {
                rows: HybridChunkRows::U8(buf),
                raw_values: Vec::new(),
                raw_hashes: Vec::new(),
            });
        }
        for buf in packed_u16_chunks {
            if buf.is_empty() {
                continue;
            }
            if self.has_raw_slot || !buf.len().is_multiple_of(self.num_slots) {
                return None;
            }
            any_u16 = true;
            total_rows += buf.len() / self.num_slots;
            new_ends.push(total_rows);
            new_chunks.push(FrontierChunk {
                rows: HybridChunkRows::U16(buf),
                raw_values: Vec::new(),
                raw_hashes: Vec::new(),
            });
        }
        for chunk in unpacked_hybrid {
            if chunk.rows.len() == 0 {
                continue;
            }
            total_rows += chunk.rows.len() / self.num_slots;
            new_ends.push(total_rows);
            new_chunks.push(FrontierChunk {
                rows: chunk.rows,
                raw_values: chunk.raw_values,
                raw_hashes: chunk.raw_hashes,
            });
        }
        Some((new_chunks, new_ends, total_rows, any_u16))
    }

    pub(super) fn recycle_frontier_chunks(
        &mut self,
        mut old_chunks: Vec<FrontierChunk>,
        use_par: bool,
    ) {
        if old_chunks.is_empty() {
            return;
        }
        if use_par && old_chunks.iter().any(|c| !c.raw_values.is_empty()) {
            old_chunks.par_iter_mut().for_each(|c| c.raw_values.clear());
        }
        for mut chunk in old_chunks {
            if chunk.raw_values.capacity() > 0 || chunk.raw_hashes.capacity() > 0 {
                chunk.rows.clear();
                chunk.raw_values.clear();
                chunk.raw_hashes.clear();
                if self.spare_hybrid_chunks.len() < 16 {
                    self.spare_hybrid_chunks.push(HybridFrontierChunk {
                        rows: chunk.rows,
                        raw_values: chunk.raw_values,
                        raw_hashes: chunk.raw_hashes,
                        sparse_patches: Vec::new(),
                        sparse_edits: Vec::new(),
                    });
                }
            } else {
                match chunk.rows {
                    HybridChunkRows::U8(mut v) if v.capacity() > 0 => {
                        v.clear();
                        if self.spare_u8_chunks.len() < 16 {
                            self.spare_u8_chunks.push(v);
                        }
                    }
                    HybridChunkRows::U16(mut v) if v.capacity() > 0 => {
                        v.clear();
                        if self.spare_u16_chunks.len() < 16 {
                            self.spare_u16_chunks.push(v);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    pub(super) fn install_zero_copy_frontier_chunks(
        &mut self,
        packed_u8_chunks: Vec<Vec<u8>>,
        packed_u16_chunks: Vec<Vec<u16>>,
        unpacked_hybrid: Vec<HybridFrontierChunk>,
        hybrid_any_u16: bool,
    ) -> Option<usize> {
        let (mut new_chunks, new_ends, total_rows, any_u16) = self.collect_zero_copy_chunks(
            packed_u8_chunks,
            packed_u16_chunks,
            unpacked_hybrid,
            hybrid_any_u16,
        )?;
        let old_rows = self.frontier_chunk_ends.last().copied().unwrap_or(0);
        let use_par =
            (total_rows >= 4096 || old_rows >= 4096) && rayon::current_thread_index().is_some();
        if new_chunks.len() == 1
            && !self.has_raw_slot
            && let Some(single) = new_chunks.pop()
        {
            let old_chunks = std::mem::take(&mut self.frontier_chunks);
            self.frontier_chunk_ends.clear();
            self.frontier_row_width = 1;
            let next_rows = match single.rows {
                HybridChunkRows::U8(v) => PackedRows::U8(v),
                HybridChunkRows::U16(v) => PackedRows::U16(v),
            };
            self.replace_rows_recycling(next_rows);
            self.refresh_raw_metadata();
            self.recycle_frontier_chunks(old_chunks, use_par);
            return Some(total_rows);
        }
        let old_chunks = std::mem::replace(&mut self.frontier_chunks, new_chunks);
        self.frontier_chunk_ends = new_ends;
        self.frontier_row_width = if any_u16 { 2 } else { 1 };
        self.replace_rows_recycling(PackedRows::new());
        let old_raw_cols = std::mem::replace(
            &mut self.raw_cols,
            (0..self.num_slots).map(|_| Vec::new()).collect(),
        );
        let old_raw_hashes = std::mem::replace(
            &mut self.raw_hashes,
            (0..self.num_slots).map(|_| Vec::new()).collect(),
        );
        self.refresh_raw_metadata();
        self.recycle_frontier_chunks(old_chunks, use_par);
        if use_par {
            old_raw_cols.into_par_iter().for_each(drop);
            drop(old_raw_hashes);
        }
        Some(total_rows)
    }

    pub(super) fn clear_frontier(&mut self) {
        self.rows.clear();
        self.frontier_chunks.clear();
        self.frontier_chunk_ends.clear();
        self.frontier_row_width = 1;
        for col in &mut self.raw_cols {
            col.clear();
        }
        for col in &mut self.raw_hashes {
            col.clear();
        }
    }
}

pub(super) fn build_tail_frontier_chunk(
    num_slots: usize,
    tail_count: usize,
    raw_slot_indices: &[usize],
    cols: Vec<FrontierCol>,
    use_par: bool,
) -> (FrontierChunk, bool) {
    let tail_any_u16 = cols.iter().any(|c| matches!(c, FrontierCol::PackedU16(_)));
    let mut tail_rows = if tail_any_u16 {
        PackedRows::U16(Vec::with_capacity(tail_count * num_slots))
    } else {
        PackedRows::U8(Vec::with_capacity(tail_count * num_slots))
    };
    scatter_frontier_rows_into(&mut tail_rows, tail_count, num_slots, &cols, use_par);
    let rows = match tail_rows {
        PackedRows::U8(v) => HybridChunkRows::U8(v),
        PackedRows::U16(v) => HybridChunkRows::U16(v),
        PackedRows::U32(_) => HybridChunkRows::U8(Vec::new()),
    };
    let num_raw = raw_slot_indices.len();
    let (raw_values, raw_hashes) = if num_raw == 0 {
        (Vec::new(), Vec::new())
    } else if num_raw == 1 {
        let r = raw_slot_indices[0];
        match cols.into_iter().nth(r) {
            Some(FrontierCol::Raw { values, hashes, .. }) => (values, hashes),
            _ => (Vec::new(), Vec::new()),
        }
    } else {
        let mut raw_cols: Vec<std::vec::IntoIter<Value>> = Vec::with_capacity(num_raw);
        let mut raw_hash_cols: Vec<std::vec::IntoIter<u64>> = Vec::with_capacity(num_raw);
        for col in cols {
            if let FrontierCol::Raw { values, hashes, .. } = col {
                raw_cols.push(values.into_iter());
                raw_hash_cols.push(hashes.into_iter());
            }
        }
        let mut raw_values = Vec::with_capacity(tail_count * num_raw);
        let mut raw_hashes = Vec::with_capacity(tail_count * num_raw);
        for _ in 0..tail_count {
            for (v_it, h_it) in raw_cols.iter_mut().zip(raw_hash_cols.iter_mut()) {
                if let (Some(v), Some(h)) = (v_it.next(), h_it.next()) {
                    raw_values.push(v);
                    raw_hashes.push(h);
                }
            }
        }
        (raw_values, raw_hashes)
    };
    (
        FrontierChunk {
            rows,
            raw_values,
            raw_hashes,
        },
        tail_any_u16,
    )
}

pub(super) fn flatten_frontier_chunks(
    chunks: Vec<FrontierChunk>,
    num_slots: usize,
    total_rows: usize,
    any_u16: bool,
    raw_slot_indices: &[usize],
) -> (PackedRows, Vec<Vec<Value>>, Vec<Vec<u64>>) {
    let mut out_rows = if any_u16 {
        PackedRows::U16(Vec::with_capacity(total_rows * num_slots))
    } else {
        PackedRows::U8(Vec::with_capacity(total_rows * num_slots))
    };
    let mut out_raw_cols: Vec<Vec<Value>> = (0..num_slots).map(|_| Vec::new()).collect();
    let mut out_raw_hashes: Vec<Vec<u64>> = (0..num_slots).map(|_| Vec::new()).collect();
    for &r in raw_slot_indices {
        out_raw_cols[r].reserve(total_rows);
        out_raw_hashes[r].reserve(total_rows);
    }
    for chunk in chunks {
        let chunk_rows = chunk.rows.len() / num_slots;
        match (&mut out_rows, chunk.rows) {
            (PackedRows::U8(dst), HybridChunkRows::U8(src)) => dst.extend_from_slice(&src),
            (PackedRows::U16(dst), HybridChunkRows::U16(src)) => dst.extend_from_slice(&src),
            (PackedRows::U16(dst), HybridChunkRows::U8(src)) => {
                dst.extend(src.into_iter().map(u16::from));
            }
            _ => {}
        }
        if !raw_slot_indices.is_empty() {
            append_chunk_raw(
                chunk_rows,
                raw_slot_indices,
                chunk.raw_values,
                chunk.raw_hashes,
                (&mut out_raw_cols, &mut out_raw_hashes),
            );
        }
    }
    (out_rows, out_raw_cols, out_raw_hashes)
}

pub(super) fn append_chunk_raw(
    chunk_rows: usize,
    raw_slot_indices: &[usize],
    raw_values: Vec<Value>,
    raw_hashes: Vec<u64>,
    (out_raw_cols, out_raw_hashes): (&mut [Vec<Value>], &mut [Vec<u64>]),
) {
    if raw_slot_indices.len() == 1 {
        let r = raw_slot_indices[0];
        out_raw_cols[r].extend(raw_values);
        out_raw_hashes[r].extend(raw_hashes);
        return;
    }
    let mut vals = raw_values.into_iter();
    let mut hashes = raw_hashes.into_iter();
    for _ in 0..chunk_rows {
        for &r in raw_slot_indices {
            if let (Some(v), Some(h)) = (vals.next(), hashes.next()) {
                out_raw_cols[r].push(v);
                out_raw_hashes[r].push(h);
            }
        }
    }
}

pub(super) fn unpack_hybrid_chunks(
    hybrid_chunks: Vec<Box<dyn std::any::Any + Send>>,
    num_slots: usize,
    num_raw: usize,
) -> Option<(Vec<HybridFrontierChunk>, usize, bool)> {
    let mut chunks = Vec::with_capacity(hybrid_chunks.len());
    let mut total_rows = 0_usize;
    let mut any_u16 = false;
    for raw_box in hybrid_chunks {
        let chunk = raw_box.downcast::<HybridFrontierChunk>().ok()?;
        let len = chunk.rows.len();
        if !len.is_multiple_of(num_slots) {
            return None;
        }
        let rows = len / num_slots;
        if chunk.raw_values.len() != rows * num_raw || chunk.raw_hashes.len() != rows * num_raw {
            return None;
        }
        any_u16 |= matches!(chunk.rows, HybridChunkRows::U16(_));
        total_rows += rows;
        chunks.push(*chunk);
    }
    Some((chunks, total_rows, any_u16))
}
