//! Compact per-slot dictionary state storage for safety-only parallel BFS.
//!
//! When neither temporal edge retention nor `--dump` is requested, retaining
//! millions of full `Arc<ValueFrame>` + `Arc<[Option<Value>]>` allocations
//! dominates RSS. `FramePacker` stores each admitted state as a flat row of
//! `u32` per-slot dictionary indices plus an 8-byte `(parent_id, action_idx)`
//! predecessor record, preserving exact first-admitted representations for
//! witness reconstruction and exact extensional equality for visited probes.

mod access;
mod dict;
mod fast_pack;
mod frontier;
mod frontier_cols;
mod hybrid;
mod rows;
mod state_packer;

#[cfg(test)]
mod tests;

use std::sync::Arc;

use diodor_search::Node;
use diodor_values::{FastHashMap, Value};
use rayon::prelude::*;

use crate::provider::{Action, State};

pub(crate) use dict::{PackPtrEntry, WorkerDictCache};
pub(crate) use hybrid::{FrontierParentRow, FusedPackOutcome, HybridFrontierChunk};

use dict::{SlotDict, WORKER_DICT_MAX_SLOT_CARDINALITY};
use frontier_cols::{pack_slot_value, scatter_columns};
use hybrid::FrontierChunk;
use rows::PackedRows;

static NEXT_PACKER_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Packed state store for compact complete [`State`] frames.
pub(crate) struct FramePacker {
    id: u64,
    template: Option<State>,
    num_slots: usize,
    dicts: Vec<SlotDict>,
    rows: PackedRows,
    spare_u8_rows: Vec<u8>,
    spare_u16_rows: Vec<u16>,
    spare_u8_chunks: Vec<Vec<u8>>,
    spare_u16_chunks: Vec<Vec<u16>>,
    spare_hybrid_chunks: Vec<HybridFrontierChunk>,
    frontier_chunks: Vec<FrontierChunk>,
    frontier_chunk_ends: Vec<usize>,
    frontier_row_width: u8,
    raw_slot: Vec<bool>,
    raw_cols: Vec<Vec<Value>>,
    raw_hashes: Vec<Vec<u64>>,
    raw_slot_indices: Vec<usize>,
    raw_slot_pos: Vec<u16>,
    raw_slot_mask: u64,
    first_raw_slot: usize,
    has_raw_slot: bool,
    has_small_arc_dict: bool,
    has_alias: bool,
    pred_from: Vec<u32>,
    pred_actions: PackedRows,
    depth_runs: Vec<(u32, u32)>,
    actions: Vec<Arc<Action>>,
    action_index: FastHashMap<usize, u32>,
    compiled_action_ids: Vec<Option<u32>>,
}

impl FramePacker {
    /// Create a new packer for models with `num_slots` compact state variables
    /// and pre-interned compiled actions indexed by ordinal.
    #[must_use]
    pub(crate) fn new(num_slots: usize, compiled_actions: Vec<Option<Arc<Action>>>) -> Self {
        let mut packer = Self {
            id: NEXT_PACKER_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            template: None,
            num_slots,
            dicts: (0..num_slots).map(|_| SlotDict::default()).collect(),
            rows: PackedRows::new(),
            spare_u8_rows: Vec::new(),
            spare_u16_rows: Vec::new(),
            spare_u8_chunks: Vec::new(),
            spare_u16_chunks: Vec::new(),
            spare_hybrid_chunks: Vec::new(),
            frontier_chunks: Vec::new(),
            frontier_chunk_ends: Vec::new(),
            frontier_row_width: 1,
            raw_slot: Vec::new(),
            raw_cols: Vec::new(),
            raw_hashes: Vec::new(),
            raw_slot_indices: Vec::new(),
            raw_slot_pos: Vec::new(),
            raw_slot_mask: 0,
            first_raw_slot: num_slots,
            has_raw_slot: false,
            has_small_arc_dict: true,
            has_alias: false,
            pred_from: Vec::new(),
            pred_actions: PackedRows::new(),
            depth_runs: Vec::new(),
            actions: Vec::new(),
            action_index: FastHashMap::default(),
            compiled_action_ids: Vec::with_capacity(compiled_actions.len()),
        };
        for act in compiled_actions {
            let id = act.map(|a| packer.intern_action(a));
            packer.compiled_action_ids.push(id);
        }
        packer
    }

    #[inline]
    fn pack_predecessor(&mut self, pred: Option<diodor_search::Predecessor<Action>>) -> (u32, u32) {
        match pred {
            Some(parent) => {
                if let Ok(limit) = usize::try_from(u32::MAX) {
                    assert!(
                        parent.from.index() < limit,
                        "predecessor id exceeds 32-bit packed table capacity"
                    );
                }
                let from = u32::try_from(parent.from.index()).unwrap_or(u32::MAX - 1);
                let act = self.intern_action(parent.action);
                (from, act)
            }
            None => (u32::MAX, 0),
        }
    }

    #[inline]
    fn push_meta(&mut self, from: u32, act: u32, depth: usize) {
        let state_idx = u32::try_from(self.pred_from.len()).unwrap_or(u32::MAX);
        self.pred_from.push(from);
        self.pred_actions.push(act);
        let d = u32::try_from(depth).unwrap_or(u32::MAX);
        if self.depth_runs.last().is_none_or(|&(_, prev)| prev != d) {
            self.depth_runs.push((state_idx, d));
        }
    }

    fn intern_action(&mut self, action: Arc<Action>) -> u32 {
        let addr = Arc::as_ptr(&action).addr();
        if let Some(&id) = self.action_index.get(&addr) {
            return id;
        }
        let id = u32::try_from(self.actions.len()).unwrap_or(u32::MAX);
        self.actions.push(action);
        self.action_index.insert(addr, id);
        id
    }

    fn append_rows_serial(&mut self, nodes: &[Node<State, Action>], old_rows_len: usize) {
        let num_slots = self.num_slots;
        self.rows.reserve(nodes.len() * num_slots);
        for node in nodes {
            let parent_start = node
                .predecessor
                .as_ref()
                .map(|prev| prev.from.index() * num_slots)
                .filter(|&start| start + num_slots <= old_rows_len);
            let dirty_mask = node.state.dirty_mask();
            if let Some(slots) = node.state.compact_slots() {
                for (i, (dict, slot)) in self.dicts.iter_mut().zip(slots.iter()).enumerate() {
                    let unchanged =
                        dirty_mask.is_some_and(|mask| i < 64 && (mask & (1_u64 << i)) == 0);
                    let id = pack_slot_value(
                        dict,
                        &self.rows,
                        parent_start,
                        i,
                        slot.as_ref(),
                        unchanged,
                    );
                    self.rows.push(id);
                }
            }
        }
    }

    fn append_rows_parallel(&mut self, nodes: &[Node<State, Action>], old_rows_len: usize) {
        let num_slots = self.num_slots;
        let old_rows = &self.rows;
        let parent_starts: Vec<Option<usize>> = nodes
            .iter()
            .map(|node| {
                node.predecessor
                    .as_ref()
                    .map(|prev| prev.from.index() * num_slots)
                    .filter(|&start| start + num_slots <= old_rows_len)
            })
            .collect();
        let cols: Vec<Vec<u32>> = self
            .dicts
            .par_iter_mut()
            .enumerate()
            .map(|(slot_idx, dict)| {
                let slot_bit = (slot_idx < 64).then(|| 1_u64 << slot_idx);
                let mut col = Vec::with_capacity(nodes.len());
                for (node, &parent_start) in nodes.iter().zip(parent_starts.iter()) {
                    if let (Some(p_start), Some(bit), Some(mask)) =
                        (parent_start, slot_bit, node.state.dirty_mask())
                        && (mask & bit) == 0
                    {
                        col.push(old_rows.get(p_start + slot_idx));
                        continue;
                    }
                    let value = node
                        .state
                        .compact_slots()
                        .and_then(|slots| slots.get(slot_idx))
                        .and_then(Option::as_ref);
                    col.push(pack_slot_value(
                        dict,
                        old_rows,
                        parent_start,
                        slot_idx,
                        value,
                        false,
                    ));
                }
                col
            })
            .collect();
        let max_dict = self.dicts.iter().map(|d| d.values.len()).max().unwrap_or(0);
        if max_dict > usize::from(u16::MAX) + 1 {
            self.rows.widen_to_u32();
        } else if max_dict > usize::from(u8::MAX) + 1 {
            self.rows.widen_to_u16();
        }
        scatter_columns(&mut self.rows, old_rows_len, num_slots, &cols);
    }

    #[inline]
    fn replace_rows_recycling(&mut self, next_rows: PackedRows) {
        let old_rows = std::mem::replace(&mut self.rows, next_rows);
        match old_rows {
            PackedRows::U8(mut old_u8) if old_u8.capacity() > self.spare_u8_rows.capacity() => {
                old_u8.clear();
                self.spare_u8_rows = old_u8;
            }
            PackedRows::U16(mut old_u16) if old_u16.capacity() > self.spare_u16_rows.capacity() => {
                old_u16.clear();
                self.spare_u16_rows = old_u16;
            }
            _ => {}
        }
    }

    fn refresh_raw_metadata(&mut self) {
        self.raw_slot_indices.clear();
        self.raw_slot_pos.clear();
        self.raw_slot_pos.resize(self.num_slots, u16::MAX);
        let mut mask = 0_u64;
        let mut first_raw = self.num_slots;
        for (i, &is_raw) in self.raw_slot.iter().enumerate() {
            if is_raw {
                if first_raw == self.num_slots {
                    first_raw = i;
                }
                if let (Some(dst), Ok(pos_u16)) = (
                    self.raw_slot_pos.get_mut(i),
                    u16::try_from(self.raw_slot_indices.len()),
                ) {
                    *dst = pos_u16;
                }
                self.raw_slot_indices.push(i);
                if i < 64 {
                    mask |= 1_u64 << i;
                } else {
                    mask = u64::MAX;
                }
            }
        }
        self.raw_slot_mask = mask;
        self.first_raw_slot = first_raw;
        self.has_raw_slot = !self.raw_slot_indices.is_empty();
        self.has_small_arc_dict = self.dicts.iter().enumerate().any(|(i, dict)| {
            !(self.has_raw_slot && self.raw_slot.get(i).copied().unwrap_or(false))
                && dict.values.len() <= WORKER_DICT_MAX_SLOT_CARDINALITY
                && dict.values.iter().any(Value::is_arc_backed)
        });
    }
}
