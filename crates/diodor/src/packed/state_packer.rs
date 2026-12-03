use std::sync::Arc;

use diodor_search::{Node, StateId, StatePacker, TraceStep, Witness};
use rayon::prelude::*;

use crate::provider::{Action, State};

use super::FramePacker;
use super::frontier::unpack_hybrid_chunks;
use super::frontier_cols::SparseBatch;
use super::hybrid::{HybridChunkRows, HybridFrontierChunk};
use super::rows::{PackedRows, append_packed_rows_batch};

impl StatePacker<State, Action> for FramePacker {
    fn len(&self) -> usize {
        self.pred_from.len()
    }

    fn reserve(&mut self, additional: usize) {
        self.rows.reserve(additional * self.num_slots);
        self.pred_from.reserve(additional);
        self.pred_actions.reserve(additional);
    }

    fn append_nodes(&mut self, mut nodes: Vec<Node<State, Action>>) {
        if nodes.is_empty() {
            return;
        }
        if self.template.is_none() {
            self.template = Some((*nodes[0].state).clone());
        }
        let old_rows_len = self.rows.len();
        let count = nodes.len();
        self.pred_from.reserve(count);
        self.pred_actions.reserve(count);
        if count >= 4096 && self.num_slots > 1 {
            self.append_rows_parallel(&nodes, old_rows_len);
        } else {
            self.append_rows_serial(&nodes, old_rows_len);
        }
        self.has_alias = self.dicts.iter().any(|d| d.has_extensional_alias);
        for node in &mut nodes {
            let (from, act) = self.pack_predecessor(node.predecessor.take());
            self.push_meta(from, act, node.depth);
        }
        if count >= 4096 {
            nodes.into_par_iter().for_each(drop);
        }
    }

    fn append_node(&mut self, mut node: Node<State, Action>) {
        if self.template.is_none() {
            self.template = Some((*node.state).clone());
        }
        let old_rows_len = self.rows.len();
        self.append_rows_serial(std::slice::from_ref(&node), old_rows_len);
        self.has_alias = self.dicts.iter().any(|d| d.has_extensional_alias);
        let (from, act) = self.pack_predecessor(node.predecessor.take());
        self.push_meta(from, act, node.depth);
    }

    fn append_packed_u8_batch(
        &mut self,
        count: usize,
        depth: usize,
        fill_row: &diodor_search::FillPackedU8Row<'_>,
    ) -> bool {
        if count == 0 || self.num_slots == 0 {
            return true;
        }
        if !self
            .compiled_action_ids
            .iter()
            .flatten()
            .all(|&id| u8::try_from(id).is_ok())
        {
            return false;
        }
        let PackedRows::U8(act_buf) = &mut self.pred_actions else {
            return false;
        };
        let old_states = self.pred_from.len();
        let num_slots = self.num_slots;
        let state_idx = u32::try_from(old_states).unwrap_or(u32::MAX);
        let d = u32::try_from(depth).unwrap_or(u32::MAX);
        if self.depth_runs.last().is_none_or(|&(_, prev)| prev != d) {
            self.depth_runs.push((state_idx, d));
        }
        self.pred_from.resize(old_states + count, 0);
        act_buf.resize(old_states + count, 0);
        let from_slice = &mut self.pred_from[old_states..];
        let act_slice = &mut act_buf[old_states..];
        let compiled_ids = &self.compiled_action_ids;
        append_packed_rows_batch(
            &mut self.rows,
            from_slice,
            act_slice,
            count,
            num_slots,
            compiled_ids,
            fill_row,
        );
        true
    }

    fn append_packed_row_u8_ordinal(
        &mut self,
        row: &[u8],
        from: StateId,
        action_ordinal: u32,
        depth: usize,
    ) {
        debug_assert_eq!(row.len(), self.num_slots, "packed u8 row width mismatch");
        let old_states = self.pred_from.len();
        self.rows.extend_from_u8_slice(row);
        let from_u32 = u32::try_from(from.index()).unwrap_or(u32::MAX);
        let act_u32 = self
            .compiled_action_ids
            .get(usize::try_from(action_ordinal).unwrap_or(usize::MAX))
            .and_then(|&id| id)
            .unwrap_or(0);
        self.push_meta(from_u32, act_u32, depth);
        debug_assert_eq!(
            self.pred_from.len(),
            old_states + 1,
            "append_packed_row must append exactly one predecessor entry"
        );
        debug_assert_eq!(
            self.rows.len(),
            self.pred_from.len() * self.num_slots,
            "packed rows length must equal state_count * num_slots"
        );
    }

    fn append_packed_row_ordinal(
        &mut self,
        row: &[u32],
        from: StateId,
        action_ordinal: u32,
        depth: usize,
    ) {
        debug_assert_eq!(row.len(), self.num_slots, "packed u32 row width mismatch");
        let old_states = self.pred_from.len();
        self.rows.extend_from_u32_slice(row);
        let from_u32 = u32::try_from(from.index()).unwrap_or(u32::MAX);
        let act_u32 = self
            .compiled_action_ids
            .get(usize::try_from(action_ordinal).unwrap_or(usize::MAX))
            .and_then(|&id| id)
            .unwrap_or(0);
        self.push_meta(from_u32, act_u32, depth);
        debug_assert_eq!(
            self.pred_from.len(),
            old_states + 1,
            "append_packed_row must append exactly one predecessor entry"
        );
        debug_assert_eq!(
            self.rows.len(),
            self.pred_from.len() * self.num_slots,
            "packed rows length must equal state_count * num_slots"
        );
    }

    fn decode_row(&self, row: &[u32]) -> Option<State> {
        debug_assert_eq!(row.len(), self.num_slots, "decode_row width mismatch");
        let template = self.template.as_ref()?;
        Some(
            template.with_compact_slots(
                self.dicts
                    .iter()
                    .zip(row.iter())
                    .map(|(dict, &val_id)| Some(dict.get(val_id).clone())),
            ),
        )
    }

    fn decode(&self, id: StateId) -> State {
        let Some(template) = &self.template else {
            return State::new();
        };
        let view = self.frontier_parent_row(id);
        let row_idx = id.index();
        let start = row_idx * self.num_slots;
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
            Some(dict.get(val_id).clone())
        }))
    }

    fn decode_into<'b>(
        &self,
        id: StateId,
        prev_row: &mut Vec<u32>,
        buf: &'b mut Option<State>,
    ) -> &'b State {
        let row_idx = id.index();
        let updated = if prev_row.len() == self.num_slots
            && let Some(state) = buf.as_mut()
            && let Some(slots) = state.compact_slots_mut_unique()
            && slots.len() == self.num_slots
        {
            self.update_decoded_row(row_idx, prev_row, slots, false, |_, _, _| {});
            true
        } else {
            false
        };
        if !updated {
            self.copy_frontier_row_into(row_idx, prev_row);
            *buf = Some(self.decode(id));
        }
        buf.get_or_insert_with(State::new)
    }

    fn decode_into_with_hashes<'b>(
        &self,
        id: StateId,
        prev_row: &mut Vec<u32>,
        slot_hashes: &mut Vec<u64>,
        total_hash: &mut u64,
        buf: &'b mut Option<State>,
        isolate_arcs: bool,
    ) -> (&'b State, bool) {
        let row_idx = id.index();
        if self.has_raw_slot {
            if prev_row.len() == self.num_slots
                && let Some(state) = buf.as_mut()
                && let Some(slots) = state.compact_slots_mut_unique()
                && slots.len() == self.num_slots
            {
                self.update_hybrid_row(row_idx, prev_row, slots, isolate_arcs);
                return (buf.get_or_insert_with(State::new), false);
            }
            self.copy_frontier_row_into(row_idx, prev_row);
            *buf = Some(if isolate_arcs && self.has_small_arc_dict {
                self.decode_isolated(id)
            } else {
                self.decode(id)
            });
            return (buf.get_or_insert_with(State::new), false);
        }
        if prev_row.len() == self.num_slots
            && slot_hashes.len() == self.num_slots
            && let Some(state) = buf.as_mut()
            && let Some(slots) = state.compact_slots_mut_unique()
            && slots.len() == self.num_slots
        {
            debug_assert!(
                self.dicts
                    .iter()
                    .zip(prev_row.iter().zip(slot_hashes.iter()))
                    .all(|(d, (&v, &h))| d.get_hash(v) == h)
                    && slot_hashes.iter().copied().fold(0_u64, u64::wrapping_add) == *total_hash,
                "decode_into_with_hashes called with slot_hashes out of sync with prev_row",
            );
            self.update_decoded_row(row_idx, prev_row, slots, isolate_arcs, |i, dict, val_id| {
                let new_h = dict.get_hash(val_id);
                *total_hash = total_hash.wrapping_sub(slot_hashes[i]).wrapping_add(new_h);
                slot_hashes[i] = new_h;
            });
            return (buf.get_or_insert_with(State::new), true);
        }
        self.copy_frontier_row_into(row_idx, prev_row);
        *buf = Some(if isolate_arcs && self.has_small_arc_dict {
            self.decode_isolated(id)
        } else {
            self.decode(id)
        });
        slot_hashes.clear();
        let mut acc = 0_u64;
        for (dict, &val_id) in self.dicts.iter().zip(prev_row.iter()) {
            let h = dict.get_hash(val_id);
            slot_hashes.push(h);
            acc = acc.wrapping_add(h);
        }
        *total_hash = acc;
        (buf.get_or_insert_with(State::new), true)
    }

    fn decode_into_with_hashes128<'b>(
        &self,
        id: StateId,
        prev_row: &mut Vec<u32>,
        hashes: (&mut Vec<u64>, &mut u64, &mut Vec<u64>, &mut u64),
        buf: &'b mut Option<State>,
        isolate_arcs: bool,
    ) -> (&'b State, bool) {
        let (slot_lo, total_lo, slot_hi, total_hi) = hashes;
        let row_idx = id.index();
        let can_reuse = prev_row.len() == self.num_slots
            && slot_lo.len() == self.num_slots
            && slot_hi.len() == self.num_slots;
        if can_reuse
            && let Some(state) = buf.as_mut()
            && let Some(slots) = state.compact_slots_mut_unique()
            && slots.len() == self.num_slots
        {
            if self.has_raw_slot {
                self.update_hybrid_row_hashes128(
                    row_idx,
                    prev_row,
                    slots,
                    (slot_lo, total_lo, slot_hi, total_hi),
                    isolate_arcs,
                );
            } else {
                debug_assert!(
                    self.dicts
                        .iter()
                        .zip(prev_row.iter().zip(slot_lo.iter().zip(slot_hi.iter())))
                        .all(|(d, (&v, (&lo, &hi)))| d.get_hash(v) == lo && d.get_hash_hi(v) == hi)
                        && slot_lo.iter().copied().fold(0_u64, u64::wrapping_add) == *total_lo
                        && slot_hi.iter().copied().fold(0_u64, u64::wrapping_add) == *total_hi,
                    "decode_into_with_hashes128 called with slot hashes out of sync with prev_row",
                );
                self.update_decoded_row(
                    row_idx,
                    prev_row,
                    slots,
                    isolate_arcs,
                    |i, dict, val_id| {
                        let new_lo = dict.get_hash(val_id);
                        let new_hi = dict.get_hash_hi(val_id);
                        *total_lo = total_lo.wrapping_sub(slot_lo[i]).wrapping_add(new_lo);
                        *total_hi = total_hi.wrapping_sub(slot_hi[i]).wrapping_add(new_hi);
                        slot_lo[i] = new_lo;
                        slot_hi[i] = new_hi;
                    },
                );
            }
            return (buf.get_or_insert_with(State::new), true);
        }
        self.copy_frontier_row_into(row_idx, prev_row);
        *buf = Some(if isolate_arcs && self.has_small_arc_dict {
            self.decode_isolated(id)
        } else {
            self.decode(id)
        });
        self.fill_hashes128(row_idx, prev_row, (slot_lo, total_lo, slot_hi, total_hi));
        (buf.get_or_insert_with(State::new), true)
    }

    fn depth(&self, id: StateId) -> usize {
        let idx = u32::try_from(id.index()).unwrap_or(u32::MAX);
        let pos = self.depth_runs.partition_point(|&(start, _)| start <= idx);
        pos.checked_sub(1)
            .and_then(|i| self.depth_runs.get(i))
            .map_or(0, |&(_, d)| usize::try_from(d).unwrap_or(0))
    }

    fn has_extensional_alias(&self) -> bool {
        self.has_alias
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn is_u8_rows(&self) -> bool {
        !self.has_raw_slot && matches!(self.rows, PackedRows::U8(_))
    }

    fn equals_packed_row_u8(&self, id: StateId, row: &[u8]) -> bool {
        if row.len() != self.num_slots {
            return false;
        }
        let start = id.index() * self.num_slots;
        let exact = match &self.rows {
            PackedRows::U8(v) => v[start..start + self.num_slots] == *row,
            PackedRows::U16(v) => v[start..start + self.num_slots]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u16::from(b)),
            PackedRows::U32(v) => v[start..start + self.num_slots]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| a == u32::from(b)),
        };
        if exact {
            return true;
        }
        if !self.has_extensional_alias() {
            return false;
        }
        for (i, (dict, &b)) in self.dicts.iter().zip(row.iter()).enumerate() {
            let a = self.rows.get(start + i);
            let b32 = u32::from(b);
            if a != b32 && !diodor_values::equal_value(dict.get(a), dict.get(b32)) {
                return false;
            }
        }
        true
    }

    fn equals_packed_row(&self, id: StateId, row: &[u32]) -> bool {
        if row.len() != self.num_slots {
            return false;
        }
        let start = id.index() * self.num_slots;
        if self.rows.row_equals(start, row) {
            return true;
        }
        if !self.has_extensional_alias() {
            return false;
        }
        for (i, (dict, &b)) in self.dicts.iter().zip(row.iter()).enumerate() {
            let a = self.rows.get(start + i);
            if a != b && !diodor_values::equal_value(dict.get(a), dict.get(b)) {
                return false;
            }
        }
        true
    }

    fn equals_packed_delta_ids(
        &self,
        id: StateId,
        parent_id: StateId,
        dirty_mask: u64,
        slots: &[u8],
        out_ids: &[u16],
    ) -> bool {
        if self.has_raw_slot || self.num_slots > 64 || slots.len() != out_ids.len() {
            return false;
        }
        let id_start = id.index() * self.num_slots;
        let parent_start = parent_id.index() * self.num_slots;
        let exact = match &self.rows {
            PackedRows::U8(v) => {
                slots
                    .iter()
                    .zip(out_ids.iter())
                    .all(|(&s, &new_id)| u16::from(v[id_start + usize::from(s)]) == new_id)
                    && (0..self.num_slots).all(|i| {
                        (dirty_mask & (1_u64 << i)) != 0 || v[id_start + i] == v[parent_start + i]
                    })
            }
            PackedRows::U16(v) => {
                slots
                    .iter()
                    .zip(out_ids.iter())
                    .all(|(&s, &new_id)| v[id_start + usize::from(s)] == new_id)
                    && (0..self.num_slots).all(|i| {
                        (dirty_mask & (1_u64 << i)) != 0 || v[id_start + i] == v[parent_start + i]
                    })
            }
            PackedRows::U32(v) => {
                slots
                    .iter()
                    .zip(out_ids.iter())
                    .all(|(&s, &new_id)| v[id_start + usize::from(s)] == u32::from(new_id))
                    && (0..self.num_slots).all(|i| {
                        (dirty_mask & (1_u64 << i)) != 0 || v[id_start + i] == v[parent_start + i]
                    })
            }
        };
        exact
            || (self.has_extensional_alias()
                && self.equals_packed_delta_ids_extensional(
                    id_start,
                    parent_start,
                    dirty_mask,
                    slots,
                    out_ids,
                ))
    }

    fn copy_row_u8(&self, id: StateId, out: &mut [u8]) -> Option<(u64, usize)> {
        let width = if self.has_raw_slot {
            self.first_raw_slot
        } else {
            self.num_slots
        };
        if width == 0 || out.len() < width {
            return None;
        }
        if !self.frontier_chunks.is_empty() {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            let start = local_row * self.num_slots;
            let end = start + width;
            match &chunk.rows {
                HybridChunkRows::U8(rows) => {
                    let slice = rows.get(start..end)?;
                    out[..width].copy_from_slice(slice);
                }
                HybridChunkRows::U16(rows) => {
                    let slice = rows.get(start..end)?;
                    for (dst, &src) in out[..width].iter_mut().zip(slice) {
                        *dst = u8::try_from(src).ok()?;
                    }
                }
            }
            return Some((self.id, width));
        }
        let start = id.index() * self.num_slots;
        let end = start + width;
        match &self.rows {
            PackedRows::U8(rows) => {
                let slice = rows.get(start..end)?;
                out[..width].copy_from_slice(slice);
            }
            PackedRows::U16(rows) => {
                let slice = rows.get(start..end)?;
                for (dst, &src) in out[..width].iter_mut().zip(slice) {
                    *dst = u8::try_from(src).ok()?;
                }
            }
            PackedRows::U32(rows) => {
                let slice = rows.get(start..end)?;
                for (dst, &src) in out[..width].iter_mut().zip(slice) {
                    *dst = u8::try_from(src).ok()?;
                }
            }
        }
        Some((self.id, width))
    }

    fn copy_row_u16(&self, id: StateId, out: &mut [u16]) -> Option<(u64, usize)> {
        let width = if self.has_raw_slot {
            self.first_raw_slot
        } else {
            self.num_slots
        };
        if width == 0 || out.len() < width {
            return None;
        }
        if !self.frontier_chunks.is_empty() {
            let (chunk, local_row) = self.locate_frontier_chunk(id.index())?;
            let start = local_row * self.num_slots;
            let end = start + width;
            match &chunk.rows {
                HybridChunkRows::U8(rows) => {
                    let slice = rows.get(start..end)?;
                    for (dst, &src) in out[..width].iter_mut().zip(slice) {
                        *dst = u16::from(src);
                    }
                }
                HybridChunkRows::U16(rows) => {
                    let slice = rows.get(start..end)?;
                    out[..width].copy_from_slice(slice);
                }
            }
            return Some((self.id, width));
        }
        let start = id.index() * self.num_slots;
        let end = start + width;
        match &self.rows {
            PackedRows::U8(rows) => {
                let slice = rows.get(start..end)?;
                for (dst, &src) in out[..width].iter_mut().zip(slice) {
                    *dst = u16::from(src);
                }
            }
            PackedRows::U16(rows) => {
                let slice = rows.get(start..end)?;
                out[..width].copy_from_slice(slice);
            }
            PackedRows::U32(rows) => {
                let slice = rows.get(start..end)?;
                for (dst, &src) in out[..width].iter_mut().zip(slice) {
                    *dst = u16::try_from(src).ok()?;
                }
            }
        }
        Some((self.id, width))
    }

    fn equals_packed(&self, id: StateId, state: &State) -> bool {
        let Some(slots) = state.compact_slots() else {
            return false;
        };
        if slots.len() != self.num_slots {
            return false;
        }
        let start = id.index() * self.num_slots;
        for (i, (dict, slot)) in self.dicts.iter().zip(slots.iter()).enumerate() {
            let Some(value) = slot else {
                return false;
            };
            if !diodor_values::equal_value(value, dict.get(self.rows.get(start + i))) {
                return false;
            }
        }
        true
    }

    fn supports_packed_delta(&self) -> bool {
        true
    }

    fn equals_packed_delta(
        &self,
        id: StateId,
        parent_id: StateId,
        dirty_mask: u64,
        dirty_state: &State,
    ) -> bool {
        if self.num_slots >= 64 || dirty_mask == u64::MAX {
            return self.equals_packed(id, dirty_state);
        }
        let Some(slots) = dirty_state.compact_slots() else {
            return false;
        };
        if slots.len() != self.num_slots {
            return false;
        }
        let start = id.index() * self.num_slots;
        let p_start = parent_id.index() * self.num_slots;
        if p_start + self.num_slots > self.rows.len() {
            return self.equals_packed(id, dirty_state);
        }
        for (i, dict) in self.dicts.iter().enumerate() {
            if (dirty_mask & (1_u64 << i)) == 0 {
                let val_id = self.rows.get(start + i);
                let p_id = self.rows.get(p_start + i);
                if val_id != p_id
                    && (!self.has_alias
                        || !diodor_values::equal_value(dict.get(p_id), dict.get(val_id)))
                {
                    return false;
                }
            }
        }
        for (i, dict) in self.dicts.iter().enumerate() {
            if (dirty_mask & (1_u64 << i)) != 0 {
                let Some(value) = &slots[i] else {
                    return false;
                };
                if !diodor_values::equal_value(value, dict.get(self.rows.get(start + i))) {
                    return false;
                }
            }
        }
        true
    }

    fn replace_frontier(
        &mut self,
        states: Vec<(Option<StateId>, State)>,
    ) -> Result<usize, Vec<(Option<StateId>, State)>> {
        self.replace_frontier_mixed(Vec::new(), states)
    }

    fn replace_frontier_mixed(
        &mut self,
        packed_u8_rows: Vec<u8>,
        states: Vec<(Option<StateId>, State)>,
    ) -> Result<usize, Vec<(Option<StateId>, State)>> {
        self.replace_frontier_hybrid(packed_u8_rows, Vec::new(), states)
    }

    fn take_spare_packed_u8_buf(&mut self) -> Vec<u8> {
        self.spare_u8_chunks
            .pop()
            .unwrap_or_else(|| std::mem::take(&mut self.spare_u8_rows))
    }

    fn take_spare_packed_u16_buf(&mut self) -> Vec<u16> {
        self.spare_u16_chunks
            .pop()
            .unwrap_or_else(|| std::mem::take(&mut self.spare_u16_rows))
    }

    fn take_spare_hybrid_chunk(&mut self) -> diodor_search::HybridChunkSlot {
        if let Some(chunk) = self.spare_hybrid_chunks.pop() {
            return Some(Box::new(chunk));
        }
        if !matches!(self.rows, PackedRows::U16(_)) || self.spare_u16_rows.capacity() == 0 {
            return None;
        }
        Some(Box::new(HybridFrontierChunk {
            rows: HybridChunkRows::U16(std::mem::take(&mut self.spare_u16_rows)),
            raw_values: Vec::new(),
            raw_hashes: Vec::new(),
            sparse_patches: Vec::new(),
            sparse_edits: Vec::new(),
        }))
    }

    fn replace_frontier_chunked(
        &mut self,
        packed_u8_chunks: Vec<Vec<u8>>,
        packed_u16_chunks: Vec<Vec<u16>>,
        hybrid_chunks: Vec<Box<dyn std::any::Any + Send>>,
        states: Vec<(Option<StateId>, State)>,
    ) -> Result<usize, Vec<(Option<StateId>, State)>> {
        let all_empty = states.is_empty()
            && packed_u8_chunks.iter().all(Vec::is_empty)
            && packed_u16_chunks.iter().all(Vec::is_empty)
            && hybrid_chunks.is_empty();
        if all_empty {
            self.clear_frontier();
            return Ok(0);
        }
        if self.num_slots == 0 {
            return Err(states);
        }
        let num_raw = self.raw_slot_indices.len();
        let Some((mut unpacked_hybrid, _, hybrid_any_u16)) =
            unpack_hybrid_chunks(hybrid_chunks, self.num_slots, num_raw)
        else {
            return Err(states);
        };
        let mut sparse = SparseBatch::default();
        for chunk in &mut unpacked_hybrid {
            sparse.extend_from(
                std::mem::take(&mut chunk.sparse_patches),
                std::mem::take(&mut chunk.sparse_edits),
            );
        }
        if states.is_empty() && sparse.patches.is_empty() {
            return self
                .install_zero_copy_frontier_chunks(
                    packed_u8_chunks,
                    packed_u16_chunks,
                    unpacked_hybrid,
                    hybrid_any_u16,
                )
                .ok_or(states);
        }
        let Some(prefix) = self.collect_zero_copy_chunks(
            packed_u8_chunks,
            packed_u16_chunks,
            unpacked_hybrid,
            hybrid_any_u16,
        ) else {
            return Err(states);
        };
        self.finish_replace_frontier_with_tail(prefix, sparse, states)
    }

    fn replace_frontier_hybrid(
        &mut self,
        packed_u8_rows: Vec<u8>,
        hybrid_chunks: Vec<Box<dyn std::any::Any + Send>>,
        states: Vec<(Option<StateId>, State)>,
    ) -> Result<usize, Vec<(Option<StateId>, State)>> {
        let u8_chunks = if packed_u8_rows.is_empty() {
            Vec::new()
        } else {
            vec![packed_u8_rows]
        };
        self.replace_frontier_chunked(u8_chunks, Vec::new(), hybrid_chunks, states)
    }

    fn trace(&self, mut state_id: StateId) -> Witness<State, Action> {
        let mut steps = Vec::new();
        // bound: each predecessor has a lower discovery index, ending at an initial state.
        for _ in 0..=self.pred_from.len() {
            let idx = state_id.index();
            let from = self.pred_from[idx];
            let act_idx = self.pred_actions.get(idx);
            let decoded = Arc::new(self.decode(state_id));
            if from == u32::MAX {
                steps.reverse();
                return Witness {
                    initial: decoded,
                    steps,
                };
            }
            let action = Arc::clone(&self.actions[usize::try_from(act_idx).unwrap_or(0)]);
            steps.push(TraceStep {
                action,
                target: decoded,
                target_id: Some(state_id),
            });
            state_id = StateId::from_index(usize::try_from(from).unwrap_or(0));
        }
        steps.reverse();
        Witness {
            initial: Arc::new(self.decode(state_id)),
            steps,
        }
    }
}
