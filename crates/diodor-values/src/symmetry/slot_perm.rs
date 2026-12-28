use std::sync::atomic::Ordering;

use crate::{FastHashMap, Repr, Value};

use super::SymmetryGroup;
use super::cache::NEXT_SYMMETRY_GROUP_ID;
use super::group::OrbitInfo;
use super::signature::mix_u64;

const MAX_SLOT_PERM_TABLE_BYTES: usize = 1_048_576;

/// Symmetry behavior of one physical slot in a flattened state schema.
#[derive(Clone, Debug)]
pub enum FlatSlotSpec {
    /// Slot does not permute with other slots under the symmetry group.
    Fixed,
    /// 1D orbit-permuted sub-slot belonging to logical array group `var_group`.
    Orbit1D {
        /// Identifier shared by all sub-slots of the same logical array slice.
        var_group: u32,
        /// Domain key for this sub-slot (model value).
        key: Value,
    },
    /// 2D orbit-permuted sub-slot belonging to logical array group `var_group`.
    Orbit2D {
        /// Identifier shared by all sub-slots of the same logical 2D array.
        var_group: u32,
        /// Outer domain key for this sub-slot (model value).
        key1: Value,
        /// Inner domain key for this sub-slot (model value).
        key2: Value,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SlotKeyInfo {
    Fixed,
    Orbit1D {
        var_tag: u64,
        key_id: u8,
    },
    Orbit2D {
        var_tag: u64,
        key1_id: u8,
        key2_id: u8,
    },
}

/// Precomputed physical-slot permutation tables for flattened orbit arrays.
///
/// Under permutation `g` (`perm_idx`), destination slot `dst` receives the
/// value `g(state[src])` where `src = src_slot(perm_idx, dst)` corresponds to
/// domain key `g^{-1}(key(dst))`.
#[derive(Clone, Debug)]
pub(super) struct FlatSlotPerm {
    pub(super) num_slots: usize,
    pub(super) slot_keys: Vec<SlotKeyInfo>,
    pub(super) slot_src_tables: Vec<u8>,
    pub(super) slot_dst_tables: Vec<u8>,
    pub(super) group_slots: Vec<Vec<u8>>,
    pub(super) slot_group_idx: Vec<u16>,
}

impl FlatSlotPerm {
    #[inline]
    pub(super) fn src_slot(&self, perm_idx: usize, dst_slot: usize) -> usize {
        debug_assert!(dst_slot < self.num_slots, "dst_slot out of bounds");
        let table_idx = perm_idx * self.num_slots + dst_slot;
        debug_assert!(
            table_idx < self.slot_src_tables.len(),
            "perm_idx out of bounds"
        );
        let src = usize::from(self.slot_src_tables[table_idx]);
        debug_assert!(src < self.num_slots, "src_slot out of bounds");
        src
    }

    #[inline]
    pub(super) fn dst_slot(&self, perm_idx: usize, src_slot: usize) -> usize {
        debug_assert!(src_slot < self.num_slots, "src_slot out of bounds");
        let table_idx = perm_idx * self.num_slots + src_slot;
        debug_assert!(
            table_idx < self.slot_dst_tables.len(),
            "perm_idx out of bounds"
        );
        let dst = usize::from(self.slot_dst_tables[table_idx]);
        debug_assert!(dst < self.num_slots, "dst_slot out of bounds");
        dst
    }

    #[inline]
    pub(super) fn is_permuted_slot(&self, dst_slot: usize) -> bool {
        self.slot_group_idx
            .get(dst_slot)
            .is_some_and(|&g| g != u16::MAX)
    }

    #[inline]
    fn debug_assert_slot_bounds(&self, slot: usize) {
        debug_assert!(slot < self.num_slots, "slot index out of bounds");
        debug_assert_eq!(
            self.slot_group_idx.len(),
            self.num_slots,
            "slot_group_idx length must equal num_slots"
        );
        debug_assert_eq!(
            self.slot_keys.len(),
            self.num_slots,
            "slot_keys length must equal num_slots"
        );
    }

    #[inline]
    fn debug_assert_valid(&self, num_perms: usize) {
        debug_assert_eq!(
            self.slot_keys.len(),
            self.num_slots,
            "FlatSlotPerm slot_keys length mismatch"
        );
        debug_assert_eq!(
            self.slot_group_idx.len(),
            self.num_slots,
            "FlatSlotPerm slot_group_idx length mismatch"
        );
        debug_assert_eq!(
            self.slot_src_tables.len(),
            num_perms * self.num_slots,
            "FlatSlotPerm slot_src_tables length mismatch"
        );
        debug_assert_eq!(
            self.slot_dst_tables.len(),
            num_perms * self.num_slots,
            "FlatSlotPerm slot_dst_tables length mismatch"
        );
        #[cfg(debug_assertions)]
        for perm_idx in 0..num_perms {
            for slot in 0..self.num_slots {
                debug_assert_eq!(
                    self.dst_slot(perm_idx, self.src_slot(perm_idx, slot)),
                    slot,
                    "FlatSlotPerm dst_slot(src_slot(slot)) must be identity"
                );
                debug_assert_eq!(
                    self.src_slot(perm_idx, self.dst_slot(perm_idx, slot)),
                    slot,
                    "FlatSlotPerm src_slot(dst_slot(slot)) must be identity"
                );
            }
        }
    }

    /// Returns the source slot mapped into `dst_slot` by transposition `(first second)`.
    #[inline]
    pub(super) fn swap_slot(&self, dst_slot: usize, first: u8, second: u8) -> usize {
        self.debug_assert_slot_bounds(dst_slot);
        let group_idx = self.slot_group_idx[dst_slot];
        if group_idx == u16::MAX {
            return dst_slot;
        }
        let swap_id = |id: u8| {
            if id == first {
                second
            } else if id == second {
                first
            } else {
                id
            }
        };
        match self.slot_keys[dst_slot] {
            SlotKeyInfo::Fixed => dst_slot,
            SlotKeyInfo::Orbit1D { key_id, .. } => {
                let target = swap_id(key_id);
                if target == key_id {
                    return dst_slot;
                }
                for &member in &self.group_slots[usize::from(group_idx)] {
                    let slot_idx = usize::from(member);
                    if matches!(
                        self.slot_keys[slot_idx],
                        SlotKeyInfo::Orbit1D { key_id: cand, .. } if cand == target
                    ) {
                        return slot_idx;
                    }
                }
                dst_slot
            }
            SlotKeyInfo::Orbit2D {
                key1_id, key2_id, ..
            } => {
                let t1 = swap_id(key1_id);
                let t2 = swap_id(key2_id);
                if t1 == key1_id && t2 == key2_id {
                    return dst_slot;
                }
                for &member in &self.group_slots[usize::from(group_idx)] {
                    let slot_idx = usize::from(member);
                    if matches!(
                        self.slot_keys[slot_idx],
                        SlotKeyInfo::Orbit2D {
                            key1_id: cand1,
                            key2_id: cand2,
                            ..
                        } if cand1 == t1 && cand2 == t2
                    ) {
                        return slot_idx;
                    }
                }
                dst_slot
            }
        }
    }
}

#[derive(Hash, PartialEq, Eq)]
enum GroupKey {
    Dim1(u32),
    Dim2(u32),
    Dim2FixedOuter(u32, u64),
    Dim2FixedInner(u32, u64),
}

fn classify_spec(
    spec: &FlatSlotSpec,
    orbit: &OrbitInfo,
) -> Option<(Option<GroupKey>, SlotKeyInfo)> {
    match spec {
        FlatSlotSpec::Fixed => Some((None, SlotKeyInfo::Fixed)),
        FlatSlotSpec::Orbit1D { var_group, key } => {
            let Repr::Model(name) = &key.0 else {
                return None;
            };
            let Some(key_id) = orbit.lookup_model(name) else {
                return Some((None, SlotKeyInfo::Fixed));
            };
            let var_tag = mix_u64(0x51a7_0002_u64, u64::from(*var_group));
            Some((
                Some(GroupKey::Dim1(*var_group)),
                SlotKeyInfo::Orbit1D { var_tag, key_id },
            ))
        }
        FlatSlotSpec::Orbit2D {
            var_group,
            key1,
            key2,
        } => {
            let (Repr::Model(n1), Repr::Model(n2)) = (&key1.0, &key2.0) else {
                return None;
            };
            let base = mix_u64(0x51a7_0003_u64, u64::from(*var_group));
            match (orbit.lookup_model(n1), orbit.lookup_model(n2)) {
                (Some(k1), Some(k2)) => Some((
                    Some(GroupKey::Dim2(*var_group)),
                    SlotKeyInfo::Orbit2D {
                        var_tag: base,
                        key1_id: k1,
                        key2_id: k2,
                    },
                )),
                (Some(k1), None) => Some((
                    Some(GroupKey::Dim2FixedInner(*var_group, n2.hash)),
                    SlotKeyInfo::Orbit1D {
                        var_tag: mix_u64(base, n2.hash),
                        key_id: k1,
                    },
                )),
                (None, Some(k2)) => Some((
                    Some(GroupKey::Dim2FixedOuter(*var_group, n1.hash)),
                    SlotKeyInfo::Orbit1D {
                        var_tag: mix_u64(base, n1.hash),
                        key_id: k2,
                    },
                )),
                (None, None) => Some((None, SlotKeyInfo::Fixed)),
            }
        }
    }
}

fn find_group_slot_1d(
    group_members: &[u8],
    slot_keys: &[SlotKeyInfo],
    target_key: u8,
) -> Option<u8> {
    let mut found = None;
    for &member in group_members {
        if matches!(
            slot_keys[usize::from(member)],
            SlotKeyInfo::Orbit1D { key_id, .. } if key_id == target_key
        ) {
            if found.is_some() {
                return None;
            }
            found = Some(member);
        }
    }
    found
}

fn find_group_slot_2d(
    group_members: &[u8],
    slot_keys: &[SlotKeyInfo],
    t1: u8,
    t2: u8,
) -> Option<u8> {
    let mut found = None;
    for &member in group_members {
        if matches!(
            slot_keys[usize::from(member)],
            SlotKeyInfo::Orbit2D { key1_id, key2_id, .. } if key1_id == t1 && key2_id == t2
        ) {
            if found.is_some() {
                return None;
            }
            found = Some(member);
        }
    }
    found
}

pub(super) enum BuiltSlotPerm {
    Identity,
    Permuted(FlatSlotPerm),
}

/// Validates and builds [`FlatSlotPerm`] for `specs` under `orbit`.
///
/// Returns `None` if `specs` is invalid, not closed under `orbit`, or exceeds
/// table limits.
pub(super) fn build_flat_slot_perm(
    specs: &[FlatSlotSpec],
    orbit: &OrbitInfo,
) -> Option<BuiltSlotPerm> {
    let num_slots = specs.len();
    if num_slots == 0 || num_slots > 64 {
        return None;
    }
    let table_len = orbit.num_perms.checked_mul(num_slots)?;
    if table_len > MAX_SLOT_PERM_TABLE_BYTES {
        return None;
    }
    let mut slot_keys = Vec::with_capacity(num_slots);
    let mut group_map: FastHashMap<GroupKey, u16> = FastHashMap::default();
    let mut group_slots: Vec<Vec<u8>> = Vec::new();
    let mut slot_group_idx = vec![u16::MAX; num_slots];
    for (slot, spec) in specs.iter().enumerate() {
        let (group_key, key_info) = classify_spec(spec, orbit)?;
        slot_keys.push(key_info);
        if let Some(gk) = group_key {
            let slot_u8 = u8::try_from(slot).ok()?;
            let gidx = if let Some(idx) = group_map.get(&gk).copied() {
                idx
            } else {
                let idx = u16::try_from(group_slots.len()).ok()?;
                if idx == u16::MAX {
                    return None;
                }
                group_map.insert(gk, idx);
                group_slots.push(Vec::new());
                idx
            };
            group_slots[usize::from(gidx)].push(slot_u8);
            slot_group_idx[slot] = gidx;
        }
    }
    if group_slots.is_empty() {
        return Some(BuiltSlotPerm::Identity);
    }
    let slot_src_tables = build_src_tables(orbit, &slot_keys, &group_slots, &slot_group_idx)?;
    let mut slot_dst_tables = vec![0_u8; orbit.num_perms * num_slots];
    for perm_idx in 0..orbit.num_perms {
        let base = perm_idx * num_slots;
        for dst in 0..num_slots {
            let src = usize::from(slot_src_tables[base + dst]);
            slot_dst_tables[base + src] = u8::try_from(dst).ok()?;
        }
    }
    let perm = FlatSlotPerm {
        num_slots,
        slot_keys,
        slot_src_tables,
        slot_dst_tables,
        group_slots,
        slot_group_idx,
    };
    perm.debug_assert_valid(orbit.num_perms);
    Some(BuiltSlotPerm::Permuted(perm))
}

fn build_src_tables(
    orbit: &OrbitInfo,
    slot_keys: &[SlotKeyInfo],
    group_slots: &[Vec<u8>],
    slot_group_idx: &[u16],
) -> Option<Vec<u8>> {
    let num_slots = slot_keys.len();
    let mut tables = Vec::with_capacity(orbit.num_perms * num_slots);
    for perm_idx in 0..orbit.num_perms {
        let inv = orbit.inv_perm_table(perm_idx);
        for dst in 0..num_slots {
            let gidx = slot_group_idx[dst];
            let src = match slot_keys[dst] {
                SlotKeyInfo::Fixed => u8::try_from(dst).ok()?,
                SlotKeyInfo::Orbit1D { key_id, .. } => {
                    let src_key = inv[usize::from(key_id)];
                    find_group_slot_1d(&group_slots[usize::from(gidx)], slot_keys, src_key)?
                }
                SlotKeyInfo::Orbit2D {
                    key1_id, key2_id, ..
                } => {
                    let sk1 = inv[usize::from(key1_id)];
                    let sk2 = inv[usize::from(key2_id)];
                    find_group_slot_2d(&group_slots[usize::from(gidx)], slot_keys, sk1, sk2)?
                }
            };
            tables.push(src);
        }
    }
    Some(tables)
}

impl SymmetryGroup {
    /// Derives a new [`SymmetryGroup`] with a fresh cache ID and precomputed
    /// physical-slot permutation tables for flattened orbit-domain arrays.
    ///
    /// Returns `None` if `specs` is not closed under this group or exceeds
    /// table limits.
    #[must_use]
    pub fn with_flat_slots(&self, specs: &[FlatSlotSpec]) -> Option<Self> {
        let group_id = NEXT_SYMMETRY_GROUP_ID.fetch_add(1, Ordering::Relaxed);
        if self.permutations.len() <= 1 {
            let mut orbit_info = self.orbit_info.clone();
            if let Some(orbit) = &mut orbit_info {
                orbit.group_id = group_id;
                orbit.slot_perm = None;
            }
            return Some(Self {
                id: group_id,
                permutations: self.permutations.clone(),
                orbit_info,
                generators: self.generators,
                compare_order: None,
                perm_masks: self.perm_masks.clone(),
            });
        }
        let orbit = self.orbit_info.as_ref()?;
        let slot_perm = match build_flat_slot_perm(specs, orbit)? {
            BuiltSlotPerm::Identity => None,
            BuiltSlotPerm::Permuted(perm) => Some(perm),
        };
        let mut new_orbit = orbit.clone();
        new_orbit.group_id = group_id;
        new_orbit.slot_perm = slot_perm;
        Some(Self {
            id: group_id,
            permutations: self.permutations.clone(),
            orbit_info: Some(new_orbit),
            generators: self.generators,
            compare_order: None,
            perm_masks: self.perm_masks.clone(),
        })
    }

    /// Sets the order in which TLC compares the slots, when it differs from the
    /// slot order. It decides which comparison between two images comes first,
    /// and so whether one fails. Representatives do not depend on it.
    ///
    /// Returns `None` unless `order` lists each slot up to its length once.
    #[must_use]
    pub fn with_compare_order(mut self, order: Vec<usize>) -> Option<Self> {
        let mut listed = vec![false; order.len()];
        for &slot in &order {
            if std::mem::replace(listed.get_mut(slot)?, true) {
                return None;
            }
        }
        self.compare_order = Some(order);
        Some(self)
    }
}
