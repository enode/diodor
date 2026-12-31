//! Thread-local cache tables and scratch buffers for [`super::PackedDirectPlan`].

use diodor_values::Value;

use crate::packed::PackPtrEntry;

use super::super::super::State;
use super::{EMPTY_LEN, MAX_WRITE_SLOTS, PROJ_BLOCK_ARENA_CAP, PROJ_BLOCK_SETS, SLOT_MASK_WORDS};

#[derive(Clone, Copy, Default)]
pub(super) struct SlotMaskEntry {
    pub(super) active: u64,
    pub(super) recheck: u64,
    pub(super) populated: bool,
}

#[derive(Clone, Copy, Default)]
pub(super) struct SlotMaskWideEntry {
    pub(super) active: [u64; SLOT_MASK_WORDS],
    pub(super) recheck: [u64; SLOT_MASK_WORDS],
    pub(super) populated: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MultiGuardEntry {
    pub(super) key: u128,
    pub(super) verdict: u8, // 0 = empty, 1 = false, 2 = true
}

impl MultiGuardEntry {
    pub(super) const EMPTY: Self = Self { key: 0, verdict: 0 };
}

pub(super) enum GuardCache {
    Empty,
    Const(u8),
    Single(Vec<u8>),
    Multi(Vec<[MultiGuardEntry; 2]>),
}

#[derive(Clone, Copy)]
pub(super) struct MultiWriteEntry {
    pub(super) key: u128,
    pub(super) out_id: u16,
    pub(super) valid: bool,
}

impl MultiWriteEntry {
    pub(super) const EMPTY: Self = Self {
        key: 0,
        out_id: 0,
        valid: false,
    };
}

pub(super) enum WriteCache {
    Empty,
    Const(Option<u16>),
    Single(Vec<u16>), // u16::MAX = unknown
    Multi(Vec<[MultiWriteEntry; 2]>),
}

#[derive(Clone, Copy)]
pub(super) struct PackedTransEntry {
    pub(super) key: u128,
    pub(super) out_ids: [u16; MAX_WRITE_SLOTS],
    pub(super) slots: [u8; MAX_WRITE_SLOTS],
    pub(super) len: u8,
}

impl PackedTransEntry {
    pub(super) const EMPTY: Self = Self {
        key: 0,
        out_ids: [0; MAX_WRITE_SLOTS],
        slots: [0; MAX_WRITE_SLOTS],
        len: EMPTY_LEN,
    };
}

#[derive(Clone, Copy)]
pub(super) struct EmittedPacked {
    pub(super) action_ordinal: u32,
    pub(super) out_ids: [u16; MAX_WRITE_SLOTS],
    pub(super) slots: [u8; MAX_WRITE_SLOTS],
    pub(super) len: u8,
    pub(super) raw_start: u16,
    pub(super) raw_len: u8,
    pub(super) constraint_rejected: bool,
}

#[derive(Clone, Copy)]
struct ProjBlockEntry {
    key: u128,
    start: u32,
    len: u16,
    valid: bool,
}

impl ProjBlockEntry {
    const EMPTY: Self = Self {
        key: 0,
        start: 0,
        len: 0,
        valid: false,
    };
}

enum ProjBlockTable {
    Empty,
    Single(Vec<(u32, u16)>),
    Multi(Vec<[ProjBlockEntry; 2]>),
}

pub(super) struct ProjBlockCache {
    table: ProjBlockTable,
    arena: Vec<EmittedPacked>,
}

impl ProjBlockCache {
    const fn new() -> Self {
        Self {
            table: ProjBlockTable::Empty,
            arena: Vec::new(),
        }
    }

    pub(super) fn probe(
        &mut self,
        single_id: Option<usize>,
        (key, set_idx): (u128, usize),
    ) -> Option<&[EmittedPacked]> {
        if let Some(id) = single_id {
            if let ProjBlockTable::Single(vec) = &self.table
                && id < vec.len()
                && vec[id].1 != u16::MAX
            {
                let start = usize::try_from(vec[id].0).unwrap_or(0);
                let len = usize::from(vec[id].1);
                return Some(&self.arena[start..start + len]);
            }
        } else if let ProjBlockTable::Multi(sets) = &mut self.table {
            let set = &mut sets[set_idx];
            if set[0].valid && set[0].key == key {
                let start = usize::try_from(set[0].start).unwrap_or(0);
                let len = usize::from(set[0].len);
                return Some(&self.arena[start..start + len]);
            }
            if set[1].valid && set[1].key == key {
                set.swap(0, 1);
                let start = usize::try_from(set[0].start).unwrap_or(0);
                let len = usize::from(set[0].len);
                return Some(&self.arena[start..start + len]);
            }
        }
        None
    }

    pub(super) fn store(
        &mut self,
        single_id: Option<usize>,
        (key, set_idx): (u128, usize),
        slice: &[EmittedPacked],
    ) {
        let Ok(len_u16) = u16::try_from(slice.len()) else {
            return;
        };
        if len_u16 == u16::MAX {
            return;
        }
        if self.arena.len() + slice.len() > PROJ_BLOCK_ARENA_CAP {
            self.reset();
        }
        let Ok(start_u32) = u32::try_from(self.arena.len()) else {
            return;
        };
        self.arena.extend_from_slice(slice);
        if let Some(id) = single_id {
            if !matches!(self.table, ProjBlockTable::Single(_)) {
                self.table = ProjBlockTable::Single(Vec::new());
            }
            if let ProjBlockTable::Single(vec) = &mut self.table {
                if id >= vec.len() {
                    vec.resize(id + 1, (0, u16::MAX));
                }
                vec[id] = (start_u32, len_u16);
            }
        } else {
            if !matches!(self.table, ProjBlockTable::Multi(_)) {
                self.table =
                    ProjBlockTable::Multi(vec![[ProjBlockEntry::EMPTY; 2]; PROJ_BLOCK_SETS]);
            }
            if let ProjBlockTable::Multi(sets) = &mut self.table {
                let set = &mut sets[set_idx];
                set[1] = set[0];
                set[0] = ProjBlockEntry {
                    key,
                    start: start_u32,
                    len: len_u16,
                    valid: true,
                };
            }
        }
    }

    fn reset(&mut self) {
        self.table = ProjBlockTable::Empty;
        self.arena.clear();
    }
}

pub(crate) struct PackedDirectTls {
    pub(super) plan_id: u64,
    pub(super) packer_id: u64,
    /// Whether the ordinary search does better with this plan's actions.
    pub(super) gave_up: bool,
    pub(super) guards: Vec<GuardCache>,
    pub(super) slot_masks: Vec<Vec<SlotMaskEntry>>,
    pub(super) slot_masks_wide: Vec<Vec<SlotMaskWideEntry>>,
    pub(super) proj_blocks: Vec<ProjBlockCache>,
    pub(super) writes: Vec<WriteCache>,
    pub(super) compiled: Vec<Vec<[PackedTransEntry; 2]>>,
    pub(super) constraints: Vec<Vec<u8>>,
    pub(super) emitted: Vec<EmittedPacked>,
    pub(super) raw_writes: Vec<(u8, Value)>,
    pub(super) row_u8: Vec<u8>,
    pub(super) row_u16: Vec<u16>,
    pub(super) pack_ptr_cache: Vec<Option<PackPtrEntry>>,
    pub(super) vm_slots: Vec<Option<Value>>,
    pub(super) scratch_row: Vec<u32>,
    pub(super) scratch_parent: Option<State>,
}

impl PackedDirectTls {
    pub(crate) const fn new() -> Self {
        Self {
            plan_id: 0,
            packer_id: 0,
            gave_up: false,
            guards: Vec::new(),
            slot_masks: Vec::new(),
            slot_masks_wide: Vec::new(),
            proj_blocks: Vec::new(),
            writes: Vec::new(),
            compiled: Vec::new(),
            constraints: Vec::new(),
            emitted: Vec::new(),
            raw_writes: Vec::new(),
            row_u8: Vec::new(),
            row_u16: Vec::new(),
            pack_ptr_cache: Vec::new(),
            vm_slots: Vec::new(),
            scratch_row: Vec::new(),
            scratch_parent: None,
        }
    }

    pub(super) fn reset_if_needed(
        &mut self,
        plan_id: u64,
        packer_id: u64,
        num_vars: usize,
        counts: (usize, usize, usize, usize, usize, usize),
    ) {
        if self.plan_id == plan_id && self.packer_id == packer_id {
            return;
        }
        let (
            guard_count,
            slot_mask_count,
            proj_block_count,
            write_count,
            compiled_count,
            constraint_count,
        ) = counts;
        self.plan_id = plan_id;
        self.packer_id = packer_id;
        self.gave_up = false;
        self.guards.clear();
        self.guards.resize_with(guard_count, || GuardCache::Empty);
        self.slot_masks.clear();
        self.slot_masks.resize_with(slot_mask_count, Vec::new);
        self.slot_masks_wide.clear();
        self.slot_masks_wide.resize_with(slot_mask_count, Vec::new);
        self.proj_blocks.clear();
        self.proj_blocks
            .resize_with(proj_block_count, ProjBlockCache::new);
        self.writes.clear();
        self.writes.resize_with(write_count, || WriteCache::Empty);
        self.compiled.clear();
        self.compiled.resize_with(compiled_count, Vec::new);
        self.constraints.clear();
        self.constraints.resize_with(constraint_count, Vec::new);
        self.pack_ptr_cache.clear();
        self.vm_slots.clear();
        self.vm_slots.resize(num_vars, None);
        self.scratch_row.clear();
        self.scratch_parent = None;
    }
}
