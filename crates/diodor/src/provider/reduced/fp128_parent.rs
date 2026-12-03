use super::super::caches::{mix_raw_hash_hi, mix_slot_hash, mix_slot_hash_hi};
use super::super::{Action, State};

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum ParentSigState {
    Uninit,
    Invalid,
    Valid,
    ValidWithRaw,
}

impl ParentSigState {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        matches!(self, Self::Valid | Self::ValidWithRaw)
    }
}

const PROVED_ACTION_TARGET_CAP: usize = 64;

struct ProvedActionTarget {
    target_hash: u64,
    updated_mask: u64,
    updates: Vec<(usize, diodor_values::Value)>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum LastDeltaState {
    None,
    Unconfirmed,
    ConfirmedOk,
}

pub(crate) struct SymmetryFp128Parent {
    lo: u64,
    hi: u64,
    slot_lo: [u64; 64],
    slot_hi: [u64; 64],
    lo_ready: bool,
    hi_ready: bool,
    pub(super) sig_state: ParentSigState,
    packed_ready: bool,
    packer_id: u64,
    env_to_loader: [u8; 64],
    parent_packed_env: [u32; 64],
    parent_packed_loader: [u32; 64],
    pub(super) parent_sig: diodor_values::ParentOrbitSig,
    proved_targets: Vec<ProvedActionTarget>,
    proved_targets_len: usize,
    pub(super) last_delta_updates: Vec<(usize, diodor_values::Value)>,
    pub(super) last_delta_state: LastDeltaState,
    pub(super) stabilizer_perms: Vec<usize>,
}

impl SymmetryFp128Parent {
    pub(super) const fn new() -> Self {
        Self {
            lo: 0,
            hi: 0,
            slot_lo: [0; 64],
            slot_hi: [0; 64],
            lo_ready: false,
            hi_ready: false,
            sig_state: ParentSigState::Uninit,
            packed_ready: false,
            packer_id: 0,
            env_to_loader: [0; 64],
            parent_packed_env: [u32::MAX; 64],
            parent_packed_loader: [u32::MAX; 64],
            parent_sig: diodor_values::ParentOrbitSig::empty(),
            proved_targets: Vec::new(),
            proved_targets_len: 0,
            last_delta_updates: Vec::new(),
            last_delta_state: LastDeltaState::None,
            stabilizer_perms: Vec::new(),
        }
    }

    #[inline]
    pub(super) const fn reset(&mut self) {
        self.lo_ready = false;
        self.hi_ready = false;
        self.sig_state = ParentSigState::Uninit;
        self.packed_ready = false;
        self.packer_id = 0;
        self.proved_targets_len = 0;
        self.last_delta_state = LastDeltaState::None;
    }

    #[inline]
    pub(super) fn matches_last_delta(&self, updates: &[(usize, diodor_values::Value)]) -> bool {
        self.last_delta_state != LastDeltaState::None
            && self.last_delta_updates.len() == updates.len()
            && self
                .last_delta_updates
                .iter()
                .zip(updates.iter())
                .all(|((s1, v1), (s2, v2))| {
                    s1 == s2 && (v1.ptr_eq(v2) || v1.same_representation(v2))
                })
    }

    #[inline]
    pub(super) fn record_last_delta(
        &mut self,
        updates: &[(usize, diodor_values::Value)],
        confirmed_ok: bool,
    ) {
        self.last_delta_updates.clear();
        self.last_delta_updates.extend_from_slice(updates);
        self.last_delta_state = if confirmed_ok {
            LastDeltaState::ConfirmedOk
        } else {
            LastDeltaState::Unconfirmed
        };
    }

    #[inline]
    pub(super) const fn clear_last_delta(&mut self) {
        self.last_delta_state = LastDeltaState::None;
    }

    #[inline]
    pub(super) fn has_proved_action_target(
        &self,
        target_hash: u64,
        updated_mask: u64,
        updates: &[(usize, diodor_values::Value)],
    ) -> bool {
        self.proved_targets[..self.proved_targets_len]
            .iter()
            .any(|e| {
                e.target_hash == target_hash
                    && e.updated_mask == updated_mask
                    && e.updates.len() == updates.len()
                    && e.updates
                        .iter()
                        .zip(updates.iter())
                        .all(|((s1, v1), (s2, v2))| s1 == s2 && v1.same_representation(v2))
            })
    }

    pub(super) fn record_proved_action_target(
        &mut self,
        target_hash: u64,
        updated_mask: u64,
        updates: &[(usize, diodor_values::Value)],
    ) {
        if self.proved_targets_len >= PROVED_ACTION_TARGET_CAP {
            return;
        }
        if self.proved_targets.len() <= self.proved_targets_len {
            self.proved_targets.push(ProvedActionTarget {
                target_hash,
                updated_mask,
                updates: updates.to_vec(),
            });
        } else {
            let entry = &mut self.proved_targets[self.proved_targets_len];
            entry.target_hash = target_hash;
            entry.updated_mask = updated_mask;
            entry.updates.clear();
            entry.updates.extend_from_slice(updates);
        }
        self.proved_targets_len += 1;
    }

    pub(super) fn ensure_packed_parent(
        &mut self,
        sink: &dyn diodor_search::FastNextSink<State, Action, String>,
    ) {
        if self.packed_ready {
            return;
        }
        self.packed_ready = true;
        let pair = sink
            .packed_parent_hashes128()
            .map(|(p, id, _)| (p, id))
            .or_else(|| sink.packed_parent_hashes().map(|(p, id, _, _)| (p, id)));
        if let Some((packer_any, parent_id)) = pair
            && let Some(packer) = packer_any.downcast_ref::<crate::packed::FramePacker>()
            && let Some(packer_id) = packer.copy_row_ids(parent_id, &mut self.parent_packed_env)
        {
            self.packer_id = packer_id;
        }
    }

    pub(super) fn fill_child_packed_loader<'a>(
        &self,
        env_slots_len: usize,
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        out: &'a mut [u32; 64],
    ) -> Option<diodor_values::PackedSlotIds<'a>> {
        if self.packer_id == 0 || env_slots_len > 64 {
            return None;
        }
        out[..env_slots_len].copy_from_slice(&self.parent_packed_loader[..env_slots_len]);
        for (env_slot, val) in updates {
            let slot = *env_slot;
            if slot < 64
                && !(val.is_arc_backed()
                    && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)))
            {
                let loader_slot = usize::from(self.env_to_loader[slot]);
                if loader_slot < env_slots_len {
                    out[loader_slot] = u32::MAX;
                }
            }
        }
        Some(diodor_values::PackedSlotIds {
            packer_id: self.packer_id,
            ids: &out[..env_slots_len],
        })
    }

    pub(super) fn ensure(
        &mut self,
        parent_slots: &[Option<diodor_values::Value>],
        cached_128: Option<(u64, &[u64], u64, &[u64])>,
    ) {
        if self.lo_ready && self.hi_ready {
            return;
        }
        if let Some((lo, slot_lo, hi, slot_hi)) = cached_128
            && slot_lo.len() == parent_slots.len()
            && slot_hi.len() == parent_slots.len()
            && slot_lo.len() <= 64
        {
            self.slot_lo[..slot_lo.len()].copy_from_slice(slot_lo);
            self.slot_hi[..slot_hi.len()].copy_from_slice(slot_hi);
            self.lo = lo;
            self.hi = hi;
            self.lo_ready = true;
            self.hi_ready = true;
            return;
        }
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        for (slot, val) in parent_slots.iter().enumerate() {
            if let Some(v) = val {
                let raw = diodor_values::fast_hash_value(v);
                let mlo = mix_slot_hash(slot, raw);
                let mhi = mix_slot_hash_hi(slot, mix_raw_hash_hi(raw));
                if slot < 64 {
                    self.slot_lo[slot] = mlo;
                    self.slot_hi[slot] = mhi;
                }
                lo = lo.wrapping_add(mlo);
                hi = hi.wrapping_add(mhi);
            }
        }
        self.lo = lo;
        self.hi = hi;
        self.lo_ready = true;
        self.hi_ready = true;
    }

    pub(super) fn ensure_orbit_sig(
        &mut self,
        group: &diodor_values::SymmetryGroup,
        env_slots: &[usize],
        parent_slots: &[Option<diodor_values::Value>],
    ) {
        if self.sig_state != ParentSigState::Uninit {
            return;
        }
        self.sig_state = ParentSigState::Invalid;
        if env_slots.is_empty() || env_slots.len() > 64 {
            return;
        }
        let Some(first) = parent_slots.get(env_slots[0]).and_then(Option::as_ref) else {
            return;
        };
        let mut ordered = [first; 64];
        for (loader_slot, &env_slot) in env_slots.iter().enumerate() {
            let Some(val) = parent_slots.get(env_slot).and_then(Option::as_ref) else {
                return;
            };
            ordered[loader_slot] = val;
            if env_slot < 64
                && let Ok(slot_u8) = u8::try_from(loader_slot)
            {
                self.env_to_loader[env_slot] = slot_u8;
                self.parent_packed_loader[loader_slot] = self.parent_packed_env[env_slot];
            }
        }
        let packed = (self.packer_id != 0).then_some(diodor_values::PackedSlotIds {
            packer_id: self.packer_id,
            ids: &self.parent_packed_loader[..env_slots.len()],
        });
        if group.fill_parent_orbit_sig_packed(
            &ordered[..env_slots.len()],
            packed,
            &mut self.parent_sig,
        ) {
            self.sig_state = ParentSigState::Valid;
        }
    }

    pub(super) fn delta_orbit_sig(
        &mut self,
        group: &diodor_values::SymmetryGroup,
        env_slots: &[usize],
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        packed: Option<diodor_values::PackedSlotIds<'_>>,
        out_sig: &mut [u64; 64],
    ) -> Option<u64> {
        self.ensure_orbit_sig(group, env_slots, parent_slots);
        if !self.sig_state.is_valid() {
            return None;
        }
        self.sync_parent_sig_raw_hashes(env_slots, parent_slots);
        let parent_sig = &self.parent_sig;
        if updates.is_empty() {
            return group
                .delta_orbit_sig_packed(parent_sig, &[], packed, out_sig)
                .then_some(0);
        }
        let mut dirty_loader_mask = 0_u64;
        if updates.len() <= 16 {
            let mut changed = [(0_usize, &updates[0].1); 16];
            let mut old_vals: [Option<&diodor_values::Value>; 16] = [None; 16];
            let mut count = 0_usize;
            for (env_slot, val) in updates {
                let slot = *env_slot;
                if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val))
                {
                    continue;
                }
                let loader_slot = usize::from(self.env_to_loader[slot]);
                dirty_loader_mask |= 1_u64 << loader_slot;
                changed[count] = (loader_slot, val);
                old_vals[count] = parent_slots[slot].as_ref();
                count += 1;
            }
            return group
                .delta_orbit_sig_packed_with_old(
                    parent_sig,
                    &changed[..count],
                    &old_vals[..count],
                    packed,
                    out_sig,
                )
                .then_some(dirty_loader_mask);
        }
        let mut changed = Vec::with_capacity(updates.len());
        let mut old_vals = Vec::with_capacity(updates.len());
        for (env_slot, val) in updates {
            let slot = *env_slot;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let loader_slot = usize::from(self.env_to_loader[slot]);
            dirty_loader_mask |= 1_u64 << loader_slot;
            changed.push((loader_slot, val));
            old_vals.push(parent_slots[slot].as_ref());
        }
        group
            .delta_orbit_sig_packed_with_old(parent_sig, &changed, &old_vals, packed, out_sig)
            .then_some(dirty_loader_mask)
    }

    pub(super) fn delta_raw_hash_lo(
        &mut self,
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        cached_lo: Option<(u64, &[u64])>,
    ) -> u64 {
        if !self.lo_ready {
            if let Some((lo, slot_lo)) = cached_lo
                && slot_lo.len() == parent_slots.len()
                && slot_lo.len() <= 64
            {
                self.slot_lo[..slot_lo.len()].copy_from_slice(slot_lo);
                self.lo = lo;
            } else {
                let mut lo = 0_u64;
                for (slot, val) in parent_slots.iter().enumerate() {
                    if let Some(v) = val {
                        let mlo = mix_slot_hash(slot, diodor_values::fast_hash_value(v));
                        if slot < 64 {
                            self.slot_lo[slot] = mlo;
                        }
                        lo = lo.wrapping_add(mlo);
                    }
                }
                self.lo = lo;
            }
            self.lo_ready = true;
        }
        let mut lo = self.lo;
        for (slot, val) in updates {
            let slot = *slot;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let raw = diodor_values::fast_hash_value(val);
            lo = lo
                .wrapping_sub(self.slot_lo[slot])
                .wrapping_add(mix_slot_hash(slot, raw));
        }
        lo
    }

    pub(super) fn ensure_from_packed(
        &mut self,
        parent_slots: &[Option<diodor_values::Value>],
        sink: &dyn diodor_search::FastNextSink<State, Action, String>,
    ) {
        if self.lo_ready && self.hi_ready {
            return;
        }
        if let Some(cached_128) = sink.parent_slot_hashes128() {
            self.ensure(parent_slots, Some(cached_128));
            return;
        }
        if parent_slots.len() <= 64
            && let Some((packer_any, _, _, _)) = sink.packed_parent_hashes()
            && let Some(packer) = packer_any.downcast_ref::<crate::packed::FramePacker>()
        {
            self.ensure_packed_parent(sink);
            if self.packer_id != 0 {
                let mut lo = 0_u64;
                let mut hi = 0_u64;
                for (slot, val) in parent_slots.iter().enumerate() {
                    if let Some(v) = val {
                        let pid = self.parent_packed_env[slot];
                        let (mlo, mhi) = if pid == u32::MAX {
                            let raw = diodor_values::fast_hash_value(v);
                            (
                                mix_slot_hash(slot, raw),
                                mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)),
                            )
                        } else {
                            packer.slot_hash_128(slot, pid)
                        };
                        self.slot_lo[slot] = mlo;
                        self.slot_hi[slot] = mhi;
                        lo = lo.wrapping_add(mlo);
                        hi = hi.wrapping_add(mhi);
                    }
                }
                self.lo = lo;
                self.hi = hi;
                self.lo_ready = true;
                self.hi_ready = true;
                return;
            }
        }
        self.ensure(parent_slots, None);
    }

    pub(super) fn delta_raw_fp_with_sink(
        &mut self,
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        sink: &dyn diodor_search::FastNextSink<State, Action, String>,
    ) -> u128 {
        self.ensure_from_packed(parent_slots, sink);
        let mut lo = self.lo;
        let mut hi = self.hi;
        for (slot, val) in updates {
            let slot = *slot;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let raw = diodor_values::fast_hash_value(val);
            lo = lo
                .wrapping_sub(self.slot_lo[slot])
                .wrapping_add(mix_slot_hash(slot, raw));
            hi = hi
                .wrapping_sub(self.slot_hi[slot])
                .wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
        }
        (u128::from(hi) << 64) | u128::from(lo)
    }

    pub(super) fn delta_raw_fp(
        &mut self,
        parent_slots: &[Option<diodor_values::Value>],
        updates: &[(usize, diodor_values::Value)],
        cached_128: Option<(u64, &[u64], u64, &[u64])>,
    ) -> u128 {
        self.ensure(parent_slots, cached_128);
        let mut lo = self.lo;
        let mut hi = self.hi;
        for (slot, val) in updates {
            let slot = *slot;
            if val.is_arc_backed() && parent_slots[slot].as_ref().is_some_and(|p| p.ptr_eq(val)) {
                continue;
            }
            let raw = diodor_values::fast_hash_value(val);
            lo = lo
                .wrapping_sub(self.slot_lo[slot])
                .wrapping_add(mix_slot_hash(slot, raw));
            hi = hi
                .wrapping_sub(self.slot_hi[slot])
                .wrapping_add(mix_slot_hash_hi(slot, mix_raw_hash_hi(raw)));
        }
        (u128::from(hi) << 64) | u128::from(lo)
    }

    #[inline]
    pub(super) fn sync_parent_sig_raw_hashes(
        &mut self,
        env_slots: &[usize],
        parent_slots: &[Option<diodor_values::Value>],
    ) {
        if self.sig_state == ParentSigState::Valid && self.lo_ready {
            self.parent_sig
                .set_parent_fixed_raw_hashes(env_slots, parent_slots, &self.slot_lo);
            self.sig_state = ParentSigState::ValidWithRaw;
        }
    }
}
