use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use crate::{Enumeration, FastHashMap, Native, Repr, Value};

use super::apply::{ApplyCaches, apply_fast_cached, apply_fast_cached_in};
use super::cache::{
    NEXT_SYMMETRY_GROUP_ID, SymScratch, lookup_perm_hash_cache_in, lookup_sig_fixed_hash_in,
    lookup_slot_perm_hash_id_in, pack_slot_and_perm, store_slot_perm_hash_id_in,
};
use super::comparable::may_fail;
use super::hash::{
    HashCaches, PermRef, eq_permuted, hash_ordered_slot_refs_128, hash_ordered_slot_values_128,
    hash_permuted_value_with_old, mix_raw_hash_hi, mix_slot_hash, mix_slot_hash_hi,
    scan_moved_mask,
};
use super::prune::{
    SlotCompare, candidate_differs_from_best, collect_touched_orbits, fill_slot_order,
    fill_slot_order_with_perm, materialize_best_slots, prune_permuted_slot_key_zero_alloc,
    prune_slot_key_zero_alloc, record_winning_candidate,
};
use super::signature::{
    PARENT_WINNER_CACHE_CAP, ParentFixedRawView, ParentOrbitSig, ParentWinnerHashEntry,
    apply_delta_orbit_sig, apply_delta_orbit_sig_with_old, build_parent_orbit_sig,
    compute_orbit_signatures_cached, fill_parent_orbit_sig, filter_all_by_signatures, mix_u64,
};
use super::slot_perm::{FlatSlotPerm, FlatSlotSpec, build_flat_slot_perm};
use super::{
    ModelPermutation, NESTING_LIMIT, PackedSlotIds, SymmetryError, SymmetryGroup, WORK_LIMIT,
    is_scalar, spend,
};

const SIG_PREPRUNE_MIN_ORDER: usize = 2;
const DENSE_CANON_MAX_SPAN: usize = 128;

#[derive(Clone, Debug)]
pub(super) struct DirectProductLookup {
    pub(super) orbit_members: Vec<Vec<u8>>,
    pub(super) orbit_radices: Vec<usize>,
    pub(super) rank_to_perm: Vec<u16>,
}

#[derive(Clone, Debug)]
pub(super) struct OrbitInfo {
    pub(super) group_id: u64,
    pub(super) orbit_masks: Vec<u64>,
    pub(super) orbit_action_counts: Vec<usize>,
    pub(super) perm_orbit_actions: Vec<u16>,
    pub(super) perm_tables: Vec<u8>,
    pub(super) inv_perm_tables: Vec<u8>,
    pub(super) init_colors: [u64; 64],
    pub(super) moved_hashes: [u64; 64],
    pub(super) canon_id_base: u32,
    pub(super) canon_id_span: u32,
    pub(super) dense_canon_to_id: [u8; DENSE_CANON_MAX_SPAN],
    pub(super) moved_names: Vec<Arc<str>>,
    pub(super) name_to_id: FastHashMap<Arc<str>, u8>,
    pub(super) canon_id_to_id: FastHashMap<u32, u8>,
    pub(super) id_to_value: Vec<Value>,
    pub(super) num_moved: usize,
    pub(super) num_perms: usize,
    pub(super) direct_product: Option<DirectProductLookup>,
    pub(super) slot_perm: Option<FlatSlotPerm>,
}

impl OrbitInfo {
    #[inline]
    pub(super) fn src_slot(&self, perm_idx: usize, dst_slot: usize) -> usize {
        self.slot_perm
            .as_ref()
            .map_or(dst_slot, |sp| sp.src_slot(perm_idx, dst_slot))
    }

    #[inline]
    pub(super) fn dst_slot(&self, perm_idx: usize, src_slot: usize) -> usize {
        self.slot_perm
            .as_ref()
            .map_or(src_slot, |sp| sp.dst_slot(perm_idx, src_slot))
    }

    /// Slots that share a group exchange their values under the symmetry.
    #[inline]
    pub(super) fn slot_group(&self, slot: usize) -> Option<u16> {
        let group = *self.slot_perm.as_ref()?.slot_group_idx.get(slot)?;
        (group != u16::MAX).then_some(group)
    }

    #[inline]
    pub(super) fn lookup_model(&self, data: &crate::TextData) -> Option<u8> {
        let canon_id = data.canon_id();
        if canon_id != 0 {
            let span = self.canon_id_span;
            if span != 0 {
                let off = canon_id.wrapping_sub(self.canon_id_base);
                if off < span {
                    let id = self.dense_canon_to_id[usize::try_from(off).unwrap_or(0)];
                    return (id != u8::MAX).then_some(id);
                }
                return None;
            }
            return self.canon_id_to_id.get(&canon_id).copied();
        }
        self.name_to_id.get(data.text.as_ref()).copied()
    }

    #[inline]
    pub(super) const fn num_orbits(&self) -> usize {
        self.orbit_masks.len()
    }

    #[inline]
    pub(super) fn perm_table(&self, perm_idx: usize) -> &[u8] {
        let start = perm_idx * self.num_moved;
        &self.perm_tables[start..start + self.num_moved]
    }

    #[inline]
    pub(super) fn inv_perm_table(&self, perm_idx: usize) -> &[u8] {
        let start = perm_idx * self.num_moved;
        &self.inv_perm_tables[start..start + self.num_moved]
    }

    #[inline]
    pub(super) fn action(&self, perm_idx: usize, orbit_idx: usize) -> usize {
        usize::from(self.perm_orbit_actions[perm_idx * self.num_orbits() + orbit_idx])
    }

    pub(super) fn restriction_key(
        &self,
        perm_idx: usize,
        touched_orbits: &[usize],
    ) -> RestrictionKey {
        if touched_orbits.len() <= 4 {
            let mut packed = 0_u64;
            for (shift_idx, &orbit_idx) in touched_orbits.iter().enumerate() {
                let act =
                    u64::from(self.perm_orbit_actions[perm_idx * self.num_orbits() + orbit_idx]);
                packed |= act << (shift_idx * 16);
            }
            RestrictionKey::Inline(packed)
        } else {
            let actions = touched_orbits
                .iter()
                .map(|&orbit_idx| self.perm_orbit_actions[perm_idx * self.num_orbits() + orbit_idx])
                .collect::<Vec<_>>()
                .into_boxed_slice();
            RestrictionKey::Many(actions)
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) enum RestrictionKey {
    Inline(u64),
    Many(Box<[u16]>),
}

#[derive(Clone, Copy)]
pub(super) struct FastPermCtx<'a> {
    pub(super) group_id: u64,
    pub(super) perm_idx: usize,
    pub(super) orbit: &'a OrbitInfo,
    pub(super) perm_table: &'a [u8],
    pub(super) perm_mask: u64,
}

impl SymmetryGroup {
    /// Closes the evaluated finite set under composition. Distinct input
    /// functions can induce the same substitution, including the identity.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid permutations, failed native normalization,
    /// or exhaustion of the closure's work budget.
    pub fn from_value(value: &Value, native: Native<'_>) -> Result<Self, SymmetryError> {
        let Repr::Set(set) = &value.0 else {
            return Err(SymmetryError::ExpectedSetOfFunctions);
        };
        let mut budget = WORK_LIMIT;
        // Check shapes and budget before asking native ordering to compare
        // the functions. Valid maps have only atomic model keys and images.
        let mut functions = Vec::new();
        for function in &set.elements.raw {
            spend(&mut budget, 1)?;
            functions.push(ModelPermutation::from_function(function, &mut budget)?);
        }
        let identity = ModelPermutation(BTreeMap::new());
        let mut permutations = vec![identity.clone()];
        let mut known = BTreeSet::from([identity]);
        let order = native.explicit_set_order(set, Enumeration::Normalized)?;
        for position in order.positions() {
            // Normalization selects distinct positions in the validated input.
            let permutation = ModelPermutation(std::mem::take(&mut functions[position].0));
            if known.insert(permutation.clone()) {
                permutations.push(permutation);
            }
        }

        let generators = permutations.len();
        super::closure::close(&mut permutations, &mut budget)?;
        let group_id = NEXT_SYMMETRY_GROUP_ID.fetch_add(1, AtomicOrdering::Relaxed);
        let (orbit_info, perm_masks) = build_orbit_info(group_id, &permutations);
        Ok(Self {
            id: group_id,
            permutations,
            generators,
            orbit_info,
            perm_masks,
        })
    }

    /// Returns the number of permutations in the group, including the identity.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.permutations.len()
    }

    /// Iterates in native generator and closure order, starting with the identity.
    pub fn permutations(&self) -> impl ExactSizeIterator<Item = &ModelPermutation> {
        self.permutations.iter()
    }

    /// Returns `true` if `value` contains no model atoms moved by this group.
    #[must_use]
    pub fn is_value_fixed(&self, value: &Value) -> bool {
        if self.permutations.len() <= 1 || !value.has_model_atom() {
            return true;
        }
        self.orbit_info
            .as_ref()
            .is_some_and(|orbit| scan_moved_mask(value, orbit) == 0)
    }

    /// Returns `true` if `value` is invariant under every permutation in this
    /// group (`pi(value) == value` for all `pi in G`), including symmetric sets
    /// such as `Server = {s1, s2, s3, s4}` or `Quorums`.
    #[must_use]
    pub fn is_value_invariant(&self, value: &Value) -> bool {
        if self.permutations.len() <= 1 || !value.has_model_atom() {
            return true;
        }
        let Some(orbit) = &self.orbit_info else {
            return false;
        };
        if scan_moved_mask(value, orbit) == 0 {
            return true;
        }
        // Invariance under the generators implies it under their products.
        (1..self.generators.min(orbit.num_perms))
            .all(|idx| eq_permuted(value, PermRef::from_orbit(orbit, idx), value, orbit))
    }

    /// Computes all non-identity permutations in the stabilizer
    /// `Stab(s) = { pi in G : pi(s) == s }` of the state `ordered_values`
    /// (in loader slot order), writing their permutation indices into `out`.
    ///
    /// When `precomputed_sig` is supplied (from [`ParentOrbitSig::parent_sig_slice`]),
    /// permutations that do not preserve the parent's orbit signature are rejected
    /// in `O(num_moved)` before any value comparison.
    ///
    /// Returns `false` if this group lacks orbit tables or `ordered_values`
    /// exceeds 64 slots.
    pub fn stabilizer_with_sig(
        &self,
        ordered_values: &[&Value],
        precomputed_sig: Option<&[u64; 64]>,
        out: &mut Vec<usize>,
    ) -> bool {
        out.clear();
        if self.permutations.len() <= 1 {
            return true;
        }
        let Some(orbit) = &self.orbit_info else {
            return false;
        };
        if ordered_values.len() > 64 {
            return false;
        }
        let tied_atom_mask = precomputed_sig.map_or(u64::MAX, |sig| {
            Self::compute_tied_atom_mask(&orbit.orbit_masks, sig)
        });
        if tied_atom_mask == 0 {
            return true;
        }
        let slot_order = Self::build_stabilizer_slot_order(ordered_values);
        let ordered_slots = &slot_order[..ordered_values.len()];
        let num_moved = orbit.num_moved;
        'perm: for perm_idx in 1..orbit.num_perms {
            if let Some(sig) = precomputed_sig {
                let pm = self.perm_masks.get(perm_idx).copied().unwrap_or(u64::MAX);
                if (pm & !tied_atom_mask) != 0 {
                    continue 'perm;
                }
                let pt = orbit.perm_table(perm_idx);
                if pt
                    .iter()
                    .enumerate()
                    .take(num_moved)
                    .any(|(id, &img)| sig[usize::from(img)] != sig[id])
                {
                    continue 'perm;
                }
            }
            if Self::perm_stabilizes_slots(orbit, perm_idx, ordered_values, ordered_slots) {
                out.push(perm_idx);
            }
        }
        true
    }

    fn compute_tied_atom_mask(orbit_masks: &[u64], sig: &[u64; 64]) -> u64 {
        let mut tied_atom_mask = 0_u64;
        for &omask in orbit_masks {
            let mut m = omask;
            let mut ids = [0_u8; 16];
            let mut sigs = [0_u64; 16];
            let mut k = 0_usize;
            while m != 0 {
                let id = u8::try_from(m.trailing_zeros()).unwrap_or(0);
                m &= m - 1;
                if k < 16 {
                    ids[k] = id;
                    sigs[k] = sig[usize::from(id)];
                    k += 1;
                } else {
                    tied_atom_mask |= omask;
                    break;
                }
            }
            for i in 0..k {
                for j in (i + 1)..k {
                    if sigs[i] == sigs[j] {
                        tied_atom_mask |= (1_u64 << ids[i]) | (1_u64 << ids[j]);
                    }
                }
            }
        }
        tied_atom_mask
    }

    fn build_stabilizer_slot_order(ordered_values: &[&Value]) -> [u8; 64] {
        let mut slot_order = [0_u8; 64];
        let mut order_len = 0_usize;
        for (slot, &val) in ordered_values.iter().enumerate() {
            if !val.has_model_atom() && is_scalar(val) {
                slot_order[order_len] = u8::try_from(slot).unwrap_or(0);
                order_len += 1;
            }
        }
        for (slot, &val) in ordered_values.iter().enumerate() {
            if val.has_model_atom() && is_scalar(val) {
                slot_order[order_len] = u8::try_from(slot).unwrap_or(0);
                order_len += 1;
            }
        }
        for (slot, &val) in ordered_values.iter().enumerate() {
            if !is_scalar(val) {
                slot_order[order_len] = u8::try_from(slot).unwrap_or(0);
                order_len += 1;
            }
        }
        debug_assert_eq!(
            order_len,
            ordered_values.len(),
            "every slot must appear in slot_order"
        );
        slot_order
    }

    fn perm_stabilizes_slots(
        orbit: &OrbitInfo,
        perm_idx: usize,
        ordered_values: &[&Value],
        ordered_slots: &[u8],
    ) -> bool {
        let perm = PermRef::from_orbit(orbit, perm_idx);
        for &dst_u8 in ordered_slots {
            let dst_slot = usize::from(dst_u8);
            let src_slot = orbit.src_slot(perm_idx, dst_slot);
            let src_val = ordered_values[src_slot];
            let dst_val = ordered_values[dst_slot];
            if !src_val.has_model_atom() && !dst_val.has_model_atom() {
                if src_slot != dst_slot
                    && !src_val.ptr_eq(dst_val)
                    && !crate::equal_value(src_val, dst_val)
                {
                    return false;
                }
            } else if !eq_permuted(src_val, perm, dst_val, orbit) {
                return false;
            }
        }
        true
    }

    /// Precomputes the group action table on a finite list of binding tuples
    /// `bindings` (length `M`).
    ///
    /// Returns `Some(table)` of length `order() * M` where
    /// `table[perm_idx * M + d] = d'` iff `perm_idx(bindings[d]) == bindings[d']`,
    /// provided the binding set is closed under the group and at least one
    /// permutation acts non-trivially on it. Returns `None` otherwise.
    #[must_use]
    pub fn build_binding_perm_table(&self, bindings: &[Vec<Value>]) -> Option<Vec<u16>> {
        let m = bindings.len();
        if self.permutations.len() <= 1 || m < 2 || u16::try_from(m).is_err() {
            return None;
        }
        let orbit = self.orbit_info.as_ref()?;
        let arity = bindings[0].len();
        if arity == 0 || bindings.iter().any(|b| b.len() != arity) {
            return None;
        }
        let mut table = vec![0_u16; orbit.num_perms * m];
        for (d, slot) in table.iter_mut().enumerate().take(m) {
            *slot = u16::try_from(d).ok()?;
        }
        let mut has_nontrivial = false;
        for perm_idx in 1..orbit.num_perms {
            let perm = PermRef::from_orbit(orbit, perm_idx);
            let base = perm_idx * m;
            for (d, src_tuple) in bindings.iter().enumerate() {
                let mut found: Option<usize> = None;
                for (cand_idx, cand_tuple) in bindings.iter().enumerate() {
                    if src_tuple
                        .iter()
                        .zip(cand_tuple.iter())
                        .all(|(s, c)| eq_permuted(s, perm, c, orbit))
                    {
                        found = Some(cand_idx);
                        break;
                    }
                }
                let img = found?;
                if img != d {
                    has_nontrivial = true;
                }
                table[base + d] = u16::try_from(img).ok()?;
            }
        }
        has_nontrivial.then_some(table)
    }

    /// Returns `true` if every key in `keys` is a distinct `Model` value and
    /// the set of moved model atoms among `keys` is a union of complete orbits.
    #[must_use]
    pub fn is_orbit_closed_model_domain(&self, keys: &[Value]) -> bool {
        if self.permutations.len() <= 1 {
            return true;
        }
        let Some(orbit) = &self.orbit_info else {
            return false;
        };
        let mut key_moved_mask = 0_u64;
        for key in keys {
            let Repr::Model(name) = &key.0 else {
                return false;
            };
            if let Some(id) = orbit.lookup_model(name) {
                let bit = 1_u64 << id;
                if (key_moved_mask & bit) != 0 {
                    return false;
                }
                key_moved_mask |= bit;
            }
        }
        orbit.orbit_masks.iter().all(|&om| {
            let inter = key_moved_mask & om;
            inter == 0 || inter == om
        })
    }

    /// Derives a new [`SymmetryGroup`] with a fresh cache ID and precomputed
    /// physical-slot permutation tables for flattened orbit-domain arrays.
    ///
    /// Returns `None` if `specs` is not closed under this group or exceeds
    /// table limits.
    #[must_use]
    pub fn with_flat_slots(&self, specs: &[FlatSlotSpec]) -> Option<Self> {
        let group_id = NEXT_SYMMETRY_GROUP_ID.fetch_add(1, AtomicOrdering::Relaxed);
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
                perm_masks: self.perm_masks.clone(),
            });
        }
        let orbit = self.orbit_info.as_ref()?;
        let slot_perm = match build_flat_slot_perm(specs, orbit)? {
            super::slot_perm::BuiltSlotPerm::Identity => None,
            super::slot_perm::BuiltSlotPerm::Permuted(perm) => Some(perm),
        };
        let mut new_orbit = orbit.clone();
        new_orbit.group_id = group_id;
        new_orbit.slot_perm = slot_perm;
        Some(Self {
            id: group_id,
            permutations: self.permutations.clone(),
            orbit_info: Some(new_orbit),
            generators: self.generators,
            perm_masks: self.perm_masks.clone(),
        })
    }

    #[inline]
    fn src_slot(&self, perm_idx: usize, dst_slot: usize) -> usize {
        self.orbit_info
            .as_ref()
            .map_or(dst_slot, |orbit| orbit.src_slot(perm_idx, dst_slot))
    }

    /// Selects a complete lexicographic minimum in loader slot order.
    /// `None` means the supplied concrete vector won, including exact ties.
    ///
    /// # Errors
    ///
    /// Returns an error for failed permutations or native comparisons,
    /// extensionally distinct minima that compare equal, or exhaustion of a
    /// work or nesting budget.
    pub fn representative(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        self.representative_inner(native, ordered_values, false)
    }

    /// Precomputes additive per-slot orbit signatures for a parent state in
    /// loader slot order, enabling O(1 changed slot) incremental signature
    /// updates on delta successors when the group uses signature pre-pruning.
    #[must_use]
    pub fn parent_orbit_sig(&self, ordered_values: &[&Value]) -> Option<ParentOrbitSig> {
        self.parent_orbit_sig_packed(ordered_values, None)
    }

    /// Like [`Self::parent_orbit_sig`], consulting worker-local ID-space
    /// signature caches for slots carrying monotonic packed dictionary IDs.
    #[must_use]
    pub fn parent_orbit_sig_packed(
        &self,
        ordered_values: &[&Value],
        packed: Option<PackedSlotIds<'_>>,
    ) -> Option<ParentOrbitSig> {
        let orbit = self.orbit_info.as_ref()?;
        if orbit.num_perms < SIG_PREPRUNE_MIN_ORDER {
            return None;
        }
        build_parent_orbit_sig(ordered_values, packed, orbit)
    }

    /// Populates a caller-owned [`ParentOrbitSig`] in place to avoid copying
    /// the inline per-slot signature buffer on every parent state.
    #[must_use]
    pub fn fill_parent_orbit_sig_packed(
        &self,
        ordered_values: &[&Value],
        packed: Option<PackedSlotIds<'_>>,
        out: &mut ParentOrbitSig,
    ) -> bool {
        let Some(orbit) = self.orbit_info.as_ref() else {
            return false;
        };
        if orbit.num_perms < SIG_PREPRUNE_MIN_ORDER {
            return false;
        }
        fill_parent_orbit_sig(ordered_values, packed, orbit, out)
    }

    /// Computes a child state's additive orbit signature from its parent's
    /// [`ParentOrbitSig`] by subtracting the old contributions of changed
    /// loader slots and adding the new ones.
    #[must_use]
    pub fn delta_orbit_sig(
        &self,
        parent: &ParentOrbitSig,
        changed_loader_slots: &[(usize, &Value)],
        out_sig: &mut [u64; 64],
    ) -> bool {
        self.delta_orbit_sig_packed(parent, changed_loader_slots, None, out_sig)
    }

    /// Like [`Self::delta_orbit_sig`], consulting worker-local ID-space
    /// signature caches for changed slots carrying monotonic packed IDs.
    #[must_use]
    pub fn delta_orbit_sig_packed(
        &self,
        parent: &ParentOrbitSig,
        changed_loader_slots: &[(usize, &Value)],
        packed: Option<PackedSlotIds<'_>>,
        out_sig: &mut [u64; 64],
    ) -> bool {
        let Some(orbit) = &self.orbit_info else {
            return false;
        };
        apply_delta_orbit_sig(parent, orbit, changed_loader_slots, packed, out_sig)
    }

    /// Like [`Self::delta_orbit_sig_packed`], accepting parent slot values for
    /// changed slots so single-element set insertions update the signature in
    /// O(1 new element) without re-walking unchanged elements.
    #[must_use]
    pub fn delta_orbit_sig_packed_with_old(
        &self,
        parent: &ParentOrbitSig,
        changed_loader_slots: &[(usize, &Value)],
        old_values: &[Option<&Value>],
        packed: Option<PackedSlotIds<'_>>,
        out_sig: &mut [u64; 64],
    ) -> bool {
        let Some(orbit) = &self.orbit_info else {
            return false;
        };
        apply_delta_orbit_sig_with_old(
            parent,
            orbit,
            changed_loader_slots,
            Some(old_values),
            packed,
            out_sig,
        )
    }

    /// Computes the exact same 128-bit slot fingerprint as applying
    /// permutation `perm_idx` to `ordered_values` and hashing by `env_slots`,
    /// streaming directly over `(ordered_values, perm_idx)` with zero
    /// `Value`/`Arc` allocations when orbit tables are available.
    ///
    /// # Errors
    ///
    /// Returns an error if `perm_idx` is invalid, a value contains an
    /// interval-backed function under a non-identity permutation, or work or
    /// nesting limits are exceeded.
    pub fn hash_permuted_128(
        &self,
        native: Native<'_>,
        env_slots: &[usize],
        ordered_values: &[&Value],
        perm_idx: usize,
    ) -> Result<u128, SymmetryError> {
        if perm_idx >= self.permutations.len() || env_slots.len() != ordered_values.len() {
            return Err(SymmetryError::WorkLimit);
        }
        if perm_idx == 0 {
            return Ok(hash_ordered_slot_refs_128(env_slots, ordered_values));
        }
        if let Some(orbit) = &self.orbit_info {
            return self.hash_permuted_128_with_orbit(
                env_slots,
                ordered_values,
                perm_idx,
                orbit,
                None,
            );
        }
        let perm = &self.permutations[perm_idx];
        let mut applied = Vec::with_capacity(ordered_values.len());
        for dst_slot in 0..ordered_values.len() {
            let src_slot = self.src_slot(perm_idx, dst_slot);
            applied.push(perm.apply(ordered_values[src_slot], native)?);
        }
        Ok(hash_ordered_slot_values_128(env_slots, &applied))
    }
}

/// Zero-clone view of a canonical symmetry representative for exact visited-key
/// probing. Stream-hashes permuted slots first and checks extensional equality
/// against stored bucket entries without materializing permuted `Value` trees
/// on prior hits; materializes only on unseen states.
pub struct ExactSymRep<'a> {
    group: &'a SymmetryGroup,
    native: Native<'a>,
    winner: usize,
    orbit: Option<&'a OrbitInfo>,
    ordered: &'a [&'a Value],
    canon_hash: u64,
}

impl std::fmt::Debug for ExactSymRep<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactSymRep")
            .field("winner", &self.winner)
            .field("canon_hash", &self.canon_hash)
            .finish_non_exhaustive()
    }
}

impl ExactSymRep<'_> {
    /// Canonical 64-bit additive slot hash matching `hash_ordered_slots_lo`.
    #[must_use]
    #[inline]
    pub const fn canon_hash(&self) -> u64 {
        self.canon_hash
    }

    /// Exact extensional equality against `stored_slots` (indexed by `env_slots`)
    /// without materializing permuted compound `Value` trees.
    #[must_use]
    pub fn matches_stored(&self, env_slots: &[usize], stored_slots: &[Option<Value>]) -> bool {
        if stored_slots.len() != env_slots.len() || self.ordered.len() != env_slots.len() {
            return false;
        }
        if self.winner == 0 {
            return env_slots.iter().zip(self.ordered.iter()).all(|(&es, &v)| {
                stored_slots[es]
                    .as_ref()
                    .is_some_and(|st| v.ptr_eq(st) || crate::equal_value(v, st))
            });
        }
        let Some(orbit) = self.orbit else {
            return false;
        };
        let perm = PermRef::from_orbit(orbit, self.winner);
        for (dst_loader, &dst_env_slot) in env_slots.iter().enumerate() {
            let Some(st) = stored_slots[dst_env_slot].as_ref() else {
                return false;
            };
            let src_loader = orbit.src_slot(self.winner, dst_loader);
            let val = self.ordered[src_loader];
            if !eq_permuted(val, perm, st, orbit) {
                return false;
            }
        }
        true
    }

    /// Materialize the canonical slot vector (only needed for unseen states).
    #[must_use]
    pub fn materialize_values(&self) -> Option<Vec<Value>> {
        if self.winner == 0 {
            return None;
        }
        let orbit = self.orbit?;
        let mut budget = WORK_LIMIT;
        self.group
            .apply_single_winner(self.winner, self.ordered, self.native, &mut budget, orbit)
            .ok()
            .flatten()
    }
}

/// Parent-relative context for reusing per-winner transformed hash sums and
/// O(1) incremental set/tuple permuted hashes across children of the same
/// parent state: `(parent_sig, parent_env_slots, dirty_loader_mask)`.
type ParentHashReuse<'a> = (&'a mut ParentOrbitSig, &'a [Option<Value>], u64);
type ParentOldSlots<'a> = (&'a [Option<Value>], u64);

impl SymmetryGroup {
    /// Returns `true` when this group supports zero-allocation 128-bit
    /// canonical fingerprint + permutation-index exact mode.
    #[must_use]
    pub fn supports_exact_fp128(&self) -> bool {
        self.orbit_info.as_ref().is_some_and(|o| {
            o.num_perms >= SIG_PREPRUNE_MIN_ORDER && u16::try_from(o.num_perms).is_ok()
        })
    }

    /// Computes `(canon_fp128, winner_perm_idx)` without materializing permuted
    /// compound `Value` trees, returning `None` if this fast path does not apply.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    #[must_use]
    pub fn representative_fp128_and_winner(
        &self,
        native: Native<'_>,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (raw_fp, precomputed_sig): (u128, Option<&[u64; 64]>),
        packed: Option<PackedSlotIds<'_>>,
        parent_reuse: Option<(&mut ParentOrbitSig, &[Option<Value>], u64)>,
    ) -> Option<Result<(u128, u16), SymmetryError>> {
        let orbit = self.orbit_info.as_ref()?;
        if orbit.num_perms < SIG_PREPRUNE_MIN_ORDER
            || u16::try_from(orbit.num_perms).is_err()
            || env_slots.len() != ordered_values.len()
            || ordered_values.len() > 64
        {
            return None;
        }
        if let Err(error) = self.check_images_comparable(native, ordered_values, orbit) {
            return Some(Err(error));
        }
        crate::worker_caches::with(|caches| {
            let winner = {
                let mut scratch = caches.sym_scratch.borrow_mut();
                if let Some(s) = precomputed_sig {
                    filter_all_by_signatures(ordered_values, s, orbit, &mut scratch.survivors);
                } else {
                    let mut sig = [0_u64; 64];
                    if !compute_orbit_signatures_cached(
                        ordered_values,
                        orbit,
                        &mut scratch.slot_sig_cache,
                        &mut sig,
                    ) {
                        return None;
                    }
                    filter_all_by_signatures(ordered_values, &sig, orbit, &mut scratch.survivors);
                }
                finish_winner_key_zero_alloc(ordered_values, orbit, &mut scratch)
            };
            let winner_u16 = u16::try_from(winner).ok()?;
            if winner == 0 {
                return Some(Ok((raw_fp, 0)));
            }
            Some(
                self.hash_permuted_128_with_parent_in_caches(
                    caches,
                    (env_slots, ordered_values),
                    (winner, orbit),
                    (packed, parent_reuse),
                )
                .map(|fp128| (fp128, winner_u16)),
            )
        })
    }

    /// Verifies exact extensional canonical equality
    /// `pi_cand(candidate) == pi_stored(stored)`, i.e.
    /// `(pi_stored^{-1} o pi_cand)(candidate) == stored`, reading stored slot
    /// values on demand via `stored_slot(env_slot)` without allocating permuted
    /// compound `Value` trees or decoding a `ValueFrame`.
    #[must_use]
    pub fn exact_canon_eq_by<'v>(
        &self,
        env_slots: &[usize],
        ordered_candidate: &[&Value],
        cand_winner: u16,
        stored_winner: u16,
        mut stored_slot: impl FnMut(usize) -> Option<&'v Value>,
    ) -> bool {
        if ordered_candidate.len() != env_slots.len() {
            return false;
        }
        if cand_winner == stored_winner {
            return env_slots
                .iter()
                .zip(ordered_candidate.iter())
                .all(|(&es, &v)| {
                    stored_slot(es).is_some_and(|st| v.ptr_eq(st) || crate::equal_value(v, st))
                });
        }
        let Some(orbit) = self.orbit_info.as_ref() else {
            return false;
        };
        let cw = usize::from(cand_winner);
        let sw = usize::from(stored_winner);
        if cw >= orbit.num_perms || sw >= orbit.num_perms {
            return false;
        }
        let num_moved = orbit.num_moved;
        let mut sigma = [0_u8; 64];
        let mut sigma_inv = [0_u8; 64];
        let c_tbl = orbit.perm_table(cw);
        let c_inv = orbit.inv_perm_table(cw);
        let s_tbl = orbit.perm_table(sw);
        let s_inv = orbit.inv_perm_table(sw);
        let mut is_identity = true;
        for a in 0..num_moved {
            let img = s_inv[usize::from(c_tbl[a])];
            sigma[a] = img;
            sigma_inv[a] = c_inv[usize::from(s_tbl[a])];
            if usize::from(img) != a {
                is_identity = false;
            }
        }
        let perm = PermRef {
            perm_idx: if is_identity { 0 } else { usize::MAX },
            table: &sigma[..num_moved],
            inv_table: &sigma_inv[..num_moved],
        };
        for dst_loader in 0..env_slots.len() {
            let cand_src = orbit.src_slot(cw, dst_loader);
            let stored_src = orbit.src_slot(sw, dst_loader);
            let Some(st_val) = stored_slot(env_slots[stored_src]) else {
                return false;
            };
            let cand_val = ordered_candidate[cand_src];
            if !eq_permuted(cand_val, perm, st_val, orbit) {
                return false;
            }
        }
        true
    }

    /// Zero-clone canonical representative probe for `exact` symmetry mode when
    /// signature pre-pruning is active (up to 64 slots).
    ///
    /// Computes the winning permutation, stream-hashes all permuted slots into
    /// `canon_hash` without materializing compound `Value` trees, and invokes
    /// `probe`. Compound values are only materialized if the caller calls
    /// [`ExactSymRep::materialize_values`] on an unseen state.
    ///
    /// Returns `None` if this fast path does not apply.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn with_representative_exact<R>(
        &self,
        native: Native<'_>,
        env_slots: &[usize],
        ordered_values: &[&Value],
        raw_hash: u64,
        precomputed_sig: Option<&[u64; 64]>,
        probe: impl FnOnce(&ExactSymRep<'_>) -> R,
    ) -> Option<Result<R, SymmetryError>> {
        self.with_representative_exact_with_parent(
            native,
            (env_slots, ordered_values),
            (raw_hash, precomputed_sig),
            None,
            None,
            probe,
        )
    }

    /// Like [`Self::with_representative_exact`], consulting packed slot ID
    /// hash caches and per-parent winner hash reuse when available.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn with_representative_exact_with_parent<R>(
        &self,
        native: Native<'_>,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (raw_hash, precomputed_sig): (u64, Option<&[u64; 64]>),
        packed: Option<PackedSlotIds<'_>>,
        parent_reuse: Option<(&mut ParentOrbitSig, &[Option<Value>], u64)>,
        probe: impl FnOnce(&ExactSymRep<'_>) -> R,
    ) -> Option<Result<R, SymmetryError>> {
        if self.permutations.len() <= 1 {
            let rep = ExactSymRep {
                group: self,
                native,
                winner: 0,
                orbit: None,
                ordered: ordered_values,
                canon_hash: raw_hash,
            };
            return Some(Ok(probe(&rep)));
        }
        let orbit = self.orbit_info.as_ref()?;
        if orbit.num_perms < SIG_PREPRUNE_MIN_ORDER
            || env_slots.len() != ordered_values.len()
            || ordered_values.len() > 64
        {
            return None;
        }
        if let Err(error) = self.check_images_comparable(native, ordered_values, orbit) {
            return Some(Err(error));
        }
        crate::worker_caches::with(|caches| {
            let winner = {
                let mut scratch = caches.sym_scratch.borrow_mut();
                if let Some(s) = precomputed_sig {
                    filter_all_by_signatures(ordered_values, s, orbit, &mut scratch.survivors);
                } else {
                    let mut sig = [0_u64; 64];
                    if !compute_orbit_signatures_cached(
                        ordered_values,
                        orbit,
                        &mut scratch.slot_sig_cache,
                        &mut sig,
                    ) {
                        return None;
                    }
                    filter_all_by_signatures(ordered_values, &sig, orbit, &mut scratch.survivors);
                }
                finish_winner_key_zero_alloc(ordered_values, orbit, &mut scratch)
            };
            if winner == 0 {
                let rep = ExactSymRep {
                    group: self,
                    native,
                    winner: 0,
                    orbit: Some(orbit),
                    ordered: ordered_values,
                    canon_hash: raw_hash,
                };
                return Some(Ok(probe(&rep)));
            }
            Some(self.probe_winner_exact_in_caches(
                caches,
                native,
                (winner, orbit),
                (env_slots, ordered_values),
                (packed, parent_reuse),
                probe,
            ))
        })
    }

    fn probe_winner_exact_in_caches<R>(
        &self,
        caches: &crate::worker_caches::WorkerCaches,
        native: Native<'_>,
        (winner, orbit): (usize, &OrbitInfo),
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (packed, parent_reuse): (Option<PackedSlotIds<'_>>, Option<ParentHashReuse<'_>>),
        probe: impl FnOnce(&ExactSymRep<'_>) -> R,
    ) -> Result<R, SymmetryError> {
        let fp128 = self.hash_permuted_128_with_parent_in_caches(
            caches,
            (env_slots, ordered_values),
            (winner, orbit),
            (packed, parent_reuse),
        )?;
        let canon_hash = u64::try_from(fp128 & u128::from(u64::MAX)).unwrap_or(0);
        let rep = ExactSymRep {
            group: self,
            native,
            winner,
            orbit: Some(orbit),
            ordered: ordered_values,
            canon_hash,
        };
        Ok(probe(&rep))
    }
}

impl SymmetryGroup {
    /// Selects the canonical symmetry representative's 128-bit slot
    /// fingerprint directly without allocating permuted `Value` trees when
    /// signature pre-pruning is active, falling back to
    /// [`Self::representative`] for small groups or edge cases.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn representative_fp128_overlay(
        &self,
        native: Native<'_>,
        env_slots: &[usize],
        ordered_values: &[&Value],
        raw_fp: u128,
        precomputed_sig: Option<&[u64; 64]>,
    ) -> Result<u128, SymmetryError> {
        self.representative_fp128_overlay_with_parent(
            native,
            (env_slots, ordered_values),
            (raw_fp, precomputed_sig),
            None,
            None,
        )
    }

    /// Like [`Self::representative_fp128_overlay`], consulting worker-local
    /// ID-space permuted slot hash caches for slots with monotonic packed IDs.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn representative_fp128_overlay_packed(
        &self,
        native: Native<'_>,
        env_slots: &[usize],
        ordered_values: &[&Value],
        raw_fp: u128,
        precomputed_sig: Option<&[u64; 64]>,
        packed: Option<PackedSlotIds<'_>>,
    ) -> Result<u128, SymmetryError> {
        self.representative_fp128_overlay_with_parent(
            native,
            (env_slots, ordered_values),
            (raw_fp, precomputed_sig),
            packed,
            None,
        )
    }

    /// Like [`Self::representative_fp128_overlay_packed`], also reusing
    /// fixed-slot hashes and per-winner transformed parent sums across
    /// children of the same parent state.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn representative_fp128_overlay_with_parent(
        &self,
        native: Native<'_>,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (raw_fp, precomputed_sig): (u128, Option<&[u64; 64]>),
        packed: Option<PackedSlotIds<'_>>,
        parent_reuse: Option<(&mut ParentOrbitSig, &[Option<Value>], u64)>,
    ) -> Result<u128, SymmetryError> {
        if self.permutations.len() <= 1 {
            return Ok(raw_fp);
        }
        if let Some(orbit) = &self.orbit_info
            && orbit.num_perms >= SIG_PREPRUNE_MIN_ORDER
            && env_slots.len() == ordered_values.len()
        {
            self.check_images_comparable(native, ordered_values, orbit)?;
            if let Some(res) = self.representative_fp128_in_caches(
                (env_slots, ordered_values),
                (raw_fp, precomputed_sig),
                (packed, parent_reuse),
                orbit,
            ) {
                return res;
            }
        }
        match self.representative(native, ordered_values)? {
            Some(values) => Ok(hash_ordered_slot_values_128(env_slots, &values)),
            None => Ok(raw_fp),
        }
    }

    fn hash_permuted_slot_raw(
        val: &Value,
        old_val: Option<&Value>,
        budget: &mut usize,
        ctx: FastPermCtx<'_>,
        sig_fixed_cache: &[Option<super::cache::SigFixedCacheEntry>],
        hash_caches: &mut HashCaches<'_>,
    ) -> Result<u64, SymmetryError> {
        match &val.0 {
            Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => {
                Ok(crate::fast_hash_value(val))
            }
            Repr::Model(name) => Ok(ctx.orbit.lookup_model(name).map_or(name.hash, |id| {
                ctx.orbit.moved_hashes[usize::from(ctx.perm_table[usize::from(id)])]
            })),
            _ if !matches!(val.0, Repr::IntervalFunction(_)) && !val.has_model_atom() => {
                Ok(crate::fast_hash_value(val))
            }
            _ => {
                if let Some(addr) = super::storage_id(val)
                    && let Some((cached_hash, summary)) = lookup_perm_hash_cache_in(
                        hash_caches.perm_hash,
                        ctx.group_id,
                        ctx.perm_idx,
                        addr,
                        val,
                        NESTING_LIMIT,
                    )
                {
                    spend(
                        budget,
                        usize::try_from(summary.work_cost).unwrap_or(usize::MAX),
                    )?;
                    return Ok(cached_hash);
                }
                if let Some(fixed_raw) =
                    lookup_sig_fixed_hash_in(sig_fixed_cache, ctx.group_id, val)
                {
                    return Ok(fixed_raw);
                }
                Ok(hash_permuted_value_with_old(
                    val,
                    old_val,
                    budget,
                    NESTING_LIMIT,
                    ctx,
                    hash_caches,
                )?
                .0)
            }
        }
    }

    #[inline]
    fn hash_permuted_slot_with_id_cache(
        (loader_idx, slot, val, old_val): (usize, usize, &Value, Option<&Value>),
        packed: Option<PackedSlotIds<'_>>,
        budget: &mut usize,
        ctx: FastPermCtx<'_>,
        sig_fixed_cache: &[Option<super::cache::SigFixedCacheEntry>],
        hash_caches: &mut HashCaches<'_>,
        slot_id_cache: &mut Vec<super::cache::SlotPermHashIdEntry>,
    ) -> Result<(u64, u64), SymmetryError> {
        let packed_key = if val.has_model_atom() && super::storage_id(val).is_some() {
            packed.and_then(|p| {
                let pid = *p.ids.get(loader_idx)?;
                (pid != u32::MAX)
                    .then(|| {
                        pack_slot_and_perm(slot, ctx.perm_idx).map(|sp| (p.packer_id, sp, pid))
                    })
                    .flatten()
            })
        } else {
            None
        };
        if let Some((packer_id, slot_and_perm, packed_id)) = packed_key
            && let Some((mlo, mhi, cost)) = lookup_slot_perm_hash_id_in(
                slot_id_cache,
                ctx.group_id,
                packer_id,
                slot_and_perm,
                packed_id,
            )
        {
            spend(budget, usize::try_from(cost).unwrap_or(usize::MAX))?;
            return Ok((mlo, mhi));
        }
        let budget_before = *budget;
        let raw =
            Self::hash_permuted_slot_raw(val, old_val, budget, ctx, sig_fixed_cache, hash_caches)?;
        let mlo = mix_slot_hash(slot, raw);
        let mhi = mix_slot_hash_hi(slot, mix_raw_hash_hi(raw));
        if let Some((packer_id, slot_and_perm, packed_id)) = packed_key {
            let cost = u32::try_from(budget_before.saturating_sub(*budget)).unwrap_or(u32::MAX);
            if cost < u32::MAX {
                store_slot_perm_hash_id_in(
                    slot_id_cache,
                    (ctx.group_id, packer_id, slot_and_perm, packed_id),
                    (mlo, mhi, cost),
                );
            }
        }
        Ok((mlo, mhi))
    }

    fn representative_fp128_in_caches(
        &self,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (raw_fp, precomputed_sig): (u128, Option<&[u64; 64]>),
        (packed, parent_reuse): (Option<PackedSlotIds<'_>>, Option<ParentHashReuse<'_>>),
        orbit: &OrbitInfo,
    ) -> Option<Result<u128, SymmetryError>> {
        crate::worker_caches::with(|caches| {
            let winner = {
                let mut scratch = caches.sym_scratch.borrow_mut();
                if let Some(s) = precomputed_sig {
                    filter_all_by_signatures(ordered_values, s, orbit, &mut scratch.survivors);
                } else {
                    let mut sig = [0_u64; 64];
                    if !compute_orbit_signatures_cached(
                        ordered_values,
                        orbit,
                        &mut scratch.slot_sig_cache,
                        &mut sig,
                    ) {
                        return None;
                    }
                    filter_all_by_signatures(ordered_values, &sig, orbit, &mut scratch.survivors);
                }
                finish_winner_key_zero_alloc(ordered_values, orbit, &mut scratch)
            };
            if winner == 0 {
                return Some(Ok(raw_fp));
            }
            Some(self.hash_permuted_128_with_parent_in_caches(
                caches,
                (env_slots, ordered_values),
                (winner, orbit),
                (packed, parent_reuse),
            ))
        })
    }

    fn hash_permuted_128_with_parent_in_caches(
        &self,
        caches: &crate::worker_caches::WorkerCaches,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (perm_idx, orbit): (usize, &OrbitInfo),
        (packed, parent_reuse): (Option<PackedSlotIds<'_>>, Option<ParentHashReuse<'_>>),
    ) -> Result<u128, SymmetryError> {
        let ctx = self.fast_ctx(perm_idx, orbit);
        if let Some((parent_sig, parent_env_slots, dirty_mask)) = parent_reuse
            && parent_sig.group_id == orbit.group_id
            && parent_sig.num_slots == env_slots.len()
            && env_slots.len() >= 8
            && env_slots.len() <= 64
        {
            if let Some(entry) = parent_sig.lookup_winner_hash(perm_idx) {
                return Self::patch_parent_winner_hash(
                    caches,
                    entry,
                    (env_slots, ordered_values),
                    (parent_env_slots, dirty_mask, packed),
                    ctx,
                );
            }
            if parent_sig.winner_cache_len < PARENT_WINNER_CACHE_CAP
                && parent_sig.note_winner_seen(perm_idx)
            {
                return Self::compute_and_cache_parent_winner_hash(
                    caches,
                    parent_sig,
                    (env_slots, ordered_values),
                    (parent_env_slots, dirty_mask, packed),
                    ctx,
                );
            }
            let fixed_raw = parent_sig.fixed_raw_view();
            return self.hash_permuted_128_with_old_in_caches(
                caches,
                (env_slots, ordered_values),
                (perm_idx, orbit),
                (
                    packed,
                    Some((parent_env_slots, dirty_mask)),
                    Some(fixed_raw),
                ),
            );
        }
        self.hash_permuted_128_with_old_in_caches(
            caches,
            (env_slots, ordered_values),
            (perm_idx, orbit),
            (packed, None, None),
        )
    }

    fn patch_parent_winner_hash(
        caches: &crate::worker_caches::WorkerCaches,
        entry: &ParentWinnerHashEntry,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (parent_env_slots, dirty_mask, packed): (&[Option<Value>], u64, Option<PackedSlotIds<'_>>),
        ctx: FastPermCtx<'_>,
    ) -> Result<u128, SymmetryError> {
        let mut lo = entry.parent_lo;
        let mut hi = entry.parent_hi;
        let mut base_cost = entry.parent_cost;
        let mut dirty_compound_mask = 0_u64;
        let mut bits = dirty_mask;
        while bits != 0 {
            let src_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            lo = lo.wrapping_sub(entry.slot_lo[src_loader]);
            hi = hi.wrapping_sub(entry.slot_hi[src_loader]);
            base_cost =
                base_cost.saturating_sub(usize::try_from(entry.slot_cost[src_loader]).unwrap_or(0));
            let dst_loader = ctx.orbit.dst_slot(ctx.perm_idx, src_loader);
            let dst_env_slot = env_slots[dst_loader];
            let val = ordered_values[src_loader];
            if let Some(raw) = hash_inline_slot_raw(val, ctx) {
                lo = lo.wrapping_add(mix_slot_hash(dst_env_slot, raw));
                hi = hi.wrapping_add(mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw)));
            } else {
                dirty_compound_mask |= 1_u64 << dst_loader;
            }
        }
        let mut budget = WORK_LIMIT;
        spend(&mut budget, base_cost)?;
        if dirty_compound_mask == 0 {
            return Ok((u128::from(hi) << 64) | u128::from(lo));
        }
        Self::hash_permuted_masked_slots(
            caches,
            dirty_compound_mask,
            (env_slots, ordered_values),
            (Some((parent_env_slots, dirty_mask)), packed),
            &mut budget,
            ctx,
            (lo, hi),
        )
    }

    fn compute_and_cache_parent_winner_hash(
        caches: &crate::worker_caches::WorkerCaches,
        parent_sig: &mut ParentOrbitSig,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (parent_env_slots, dirty_mask, packed): (&[Option<Value>], u64, Option<PackedSlotIds<'_>>),
        ctx: FastPermCtx<'_>,
    ) -> Result<u128, SymmetryError> {
        let Some((entry, fixed_raw)) = parent_sig.alloc_winner_hash_slot_with_raw() else {
            return Err(SymmetryError::WorkLimit);
        };
        let fixed_unchanged = fixed_raw.parent_fixed_mask & !dirty_mask;
        let mut budget = WORK_LIMIT;
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        let mut compound_mask = 0_u64;
        for (dst_loader, &dst_env_slot) in env_slots.iter().enumerate() {
            let src_loader = ctx.orbit.src_slot(ctx.perm_idx, dst_loader);
            let raw = if (fixed_unchanged & (1_u64 << src_loader)) != 0 {
                fixed_raw.parent_raw[src_loader]
            } else if let Some(raw) = hash_inline_slot_raw(ordered_values[src_loader], ctx) {
                raw
            } else {
                compound_mask |= 1_u64 << dst_loader;
                continue;
            };
            let mlo = mix_slot_hash(dst_env_slot, raw);
            let mhi = mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw));
            entry.slot_lo[src_loader] = mlo;
            entry.slot_hi[src_loader] = mhi;
            entry.slot_cost[src_loader] = 0;
            lo = lo.wrapping_add(mlo);
            hi = hi.wrapping_add(mhi);
        }
        if compound_mask != 0 {
            (lo, hi) = Self::hash_permuted_masked_slots_recording(
                caches,
                compound_mask,
                (env_slots, ordered_values),
                (Some((parent_env_slots, dirty_mask)), packed),
                (&mut budget, ctx),
                (lo, hi),
                entry,
            )?;
        }
        let child_cost = WORK_LIMIT.saturating_sub(budget);
        let cache_ok = Self::convert_child_entry_to_parent(
            caches,
            entry,
            (env_slots, parent_env_slots, dirty_mask, fixed_raw),
            (lo, hi, child_cost),
            ctx,
        );
        if cache_ok {
            entry.perm_idx = ctx.perm_idx;
            parent_sig.commit_winner_hash_slot();
        }
        Ok((u128::from(hi) << 64) | u128::from(lo))
    }

    fn convert_child_entry_to_parent(
        caches: &crate::worker_caches::WorkerCaches,
        entry: &mut ParentWinnerHashEntry,
        (env_slots, parent_env_slots, dirty_mask, fixed_raw): (
            &[usize],
            &[Option<Value>],
            u64,
            ParentFixedRawView<'_>,
        ),
        mut totals: (u64, u64, usize),
        ctx: FastPermCtx<'_>,
    ) -> bool {
        let mut dirty_compound = 0_u64;
        let mut bits = dirty_mask;
        while bits != 0 {
            let src_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            let Some(old_val) = parent_env_slots
                .get(env_slots[src_loader])
                .and_then(Option::as_ref)
            else {
                return false;
            };
            if let Some(raw) = fixed_raw
                .lookup_parent(src_loader)
                .or_else(|| hash_inline_slot_raw(old_val, ctx))
            {
                let dst_env_slot = env_slots[ctx.orbit.dst_slot(ctx.perm_idx, src_loader)];
                Self::replace_parent_entry_slot(
                    entry,
                    src_loader,
                    (
                        mix_slot_hash(dst_env_slot, raw),
                        mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw)),
                        0,
                    ),
                    &mut totals,
                );
            } else {
                dirty_compound |= 1_u64 << src_loader;
            }
        }
        if dirty_compound != 0
            && !Self::convert_dirty_compound_parent_slots(
                caches,
                entry,
                (env_slots, parent_env_slots, dirty_compound),
                &mut totals,
                ctx,
            )
        {
            return false;
        }
        (entry.parent_lo, entry.parent_hi, entry.parent_cost) = totals;
        true
    }

    #[inline]
    fn replace_parent_entry_slot(
        entry: &mut ParentWinnerHashEntry,
        src_loader: usize,
        (mlo, mhi, cost): (u64, u64, usize),
        (parent_lo, parent_hi, parent_cost): &mut (u64, u64, usize),
    ) {
        *parent_lo = parent_lo
            .wrapping_sub(entry.slot_lo[src_loader])
            .wrapping_add(mlo);
        *parent_hi = parent_hi
            .wrapping_sub(entry.slot_hi[src_loader])
            .wrapping_add(mhi);
        *parent_cost = parent_cost
            .saturating_sub(usize::try_from(entry.slot_cost[src_loader]).unwrap_or(0))
            .saturating_add(cost);
        entry.slot_lo[src_loader] = mlo;
        entry.slot_hi[src_loader] = mhi;
        entry.slot_cost[src_loader] = u32::try_from(cost).unwrap_or(u32::MAX);
    }

    fn convert_dirty_compound_parent_slots(
        caches: &crate::worker_caches::WorkerCaches,
        entry: &mut ParentWinnerHashEntry,
        (env_slots, parent_env_slots, mut cbits): (&[usize], &[Option<Value>], u64),
        totals: &mut (u64, u64, usize),
        ctx: FastPermCtx<'_>,
    ) -> bool {
        let perm_hash_cache = caches.perm_hash_cache.borrow();
        let sig_fixed_cache = caches.sig_fixed_cache.borrow();
        while cbits != 0 {
            let src_loader = usize::try_from(cbits.trailing_zeros()).unwrap_or(0);
            cbits &= cbits - 1;
            let Some(old_val) = parent_env_slots
                .get(env_slots[src_loader])
                .and_then(Option::as_ref)
            else {
                return false;
            };
            let (raw, old_cost) = if let Some(addr) = super::storage_id(old_val)
                && let Some((cached_hash, summary)) = lookup_perm_hash_cache_in(
                    &perm_hash_cache,
                    ctx.group_id,
                    ctx.perm_idx,
                    addr,
                    old_val,
                    NESTING_LIMIT,
                ) {
                (
                    cached_hash,
                    usize::try_from(summary.work_cost).unwrap_or(usize::MAX),
                )
            } else if let Some(fixed_raw) =
                lookup_sig_fixed_hash_in(&sig_fixed_cache, ctx.group_id, old_val)
            {
                (fixed_raw, 0)
            } else {
                return false;
            };
            let dst_env_slot = env_slots[ctx.orbit.dst_slot(ctx.perm_idx, src_loader)];
            Self::replace_parent_entry_slot(
                entry,
                src_loader,
                (
                    mix_slot_hash(dst_env_slot, raw),
                    mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw)),
                    old_cost,
                ),
                totals,
            );
        }
        true
    }

    fn probe_packed_slot_hash_mask_recording(
        caches: &crate::worker_caches::WorkerCaches,
        compound_mask: u64,
        env_slots: &[usize],
        packed: PackedSlotIds<'_>,
        (budget, ctx): (&mut usize, FastPermCtx<'_>),
        (mut lo, mut hi): (u64, u64),
        entry: &mut ParentWinnerHashEntry,
    ) -> Result<(u64, u64, u64), SymmetryError> {
        let mut missed_mask = compound_mask;
        let slot_id_cache = caches.slot_perm_hash_id_cache.borrow();
        let mut bits = compound_mask;
        while bits != 0 {
            let dst_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            let src_loader = ctx.orbit.src_slot(ctx.perm_idx, dst_loader);
            let dst_env_slot = env_slots[dst_loader];
            if let Some(&pid) = packed.ids.get(src_loader)
                && pid != u32::MAX
                && let Some(sp) = pack_slot_and_perm(dst_env_slot, ctx.perm_idx)
                && let Some((mlo, mhi, cost)) = lookup_slot_perm_hash_id_in(
                    &slot_id_cache,
                    ctx.group_id,
                    packed.packer_id,
                    sp,
                    pid,
                )
            {
                spend(budget, usize::try_from(cost).unwrap_or(usize::MAX))?;
                entry.slot_lo[src_loader] = mlo;
                entry.slot_hi[src_loader] = mhi;
                entry.slot_cost[src_loader] = cost;
                lo = lo.wrapping_add(mlo);
                hi = hi.wrapping_add(mhi);
                missed_mask &= !(1_u64 << dst_loader);
            }
        }
        Ok((missed_mask, lo, hi))
    }

    fn hash_permuted_masked_slots_recording(
        caches: &crate::worker_caches::WorkerCaches,
        compound_mask: u64,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (parent_old, packed): (Option<ParentOldSlots<'_>>, Option<PackedSlotIds<'_>>),
        (budget, ctx): (&mut usize, FastPermCtx<'_>),
        (lo, hi): (u64, u64),
        entry: &mut ParentWinnerHashEntry,
    ) -> Result<(u64, u64), SymmetryError> {
        let (missed_mask, mut lo, mut hi) = if let Some(p) = packed {
            Self::probe_packed_slot_hash_mask_recording(
                caches,
                compound_mask,
                env_slots,
                p,
                (budget, ctx),
                (lo, hi),
                entry,
            )?
        } else {
            (compound_mask, lo, hi)
        };
        if missed_mask == 0 {
            return Ok((lo, hi));
        }
        let mut summary_cache = caches.subvalue_summary_cache.borrow_mut();
        let mut perm_hash_cache = caches.perm_hash_cache.borrow_mut();
        let mut rank_domain_cache = caches.rank_domain_cache.borrow_mut();
        let mut slot_id_cache = caches.slot_perm_hash_id_cache.borrow_mut();
        let sig_fixed_cache = caches.sig_fixed_cache.borrow();
        let mut hash_caches = HashCaches {
            summary: &mut summary_cache,
            perm_hash: &mut perm_hash_cache,
            rank_domain: &mut rank_domain_cache,
        };
        let mut bits = missed_mask;
        while bits != 0 {
            let dst_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            let src_loader = ctx.orbit.src_slot(ctx.perm_idx, dst_loader);
            let dst_env_slot = env_slots[dst_loader];
            let val = ordered_values[src_loader];
            let old_val = parent_old.and_then(|(ps, dirty)| {
                ((dirty & (1_u64 << src_loader)) != 0)
                    .then(|| ps.get(env_slots[src_loader]).and_then(Option::as_ref))
                    .flatten()
            });
            let budget_before = *budget;
            let (mlo, mhi) = Self::hash_permuted_slot_with_id_cache(
                (src_loader, dst_env_slot, val, old_val),
                packed,
                budget,
                ctx,
                &sig_fixed_cache,
                &mut hash_caches,
                &mut slot_id_cache,
            )?;
            let cost = u32::try_from(budget_before.saturating_sub(*budget)).unwrap_or(u32::MAX);
            entry.slot_lo[src_loader] = mlo;
            entry.slot_hi[src_loader] = mhi;
            entry.slot_cost[src_loader] = cost;
            lo = lo.wrapping_add(mlo);
            hi = hi.wrapping_add(mhi);
        }
        Ok((lo, hi))
    }

    fn hash_permuted_128_with_old_in_caches(
        &self,
        caches: &crate::worker_caches::WorkerCaches,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (perm_idx, orbit): (usize, &OrbitInfo),
        (packed, parent_old, fixed_raw): (
            Option<PackedSlotIds<'_>>,
            Option<ParentOldSlots<'_>>,
            Option<ParentFixedRawView<'_>>,
        ),
    ) -> Result<u128, SymmetryError> {
        let mut budget = WORK_LIMIT;
        let ctx = self.fast_ctx(perm_idx, orbit);
        let dirty_mask = parent_old.map_or(u64::MAX, |(_, d)| d);
        let fixed_unchanged = fixed_raw.map_or(0, |v| v.parent_fixed_mask & !dirty_mask);
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        let mut compound_mask = 0_u64;
        for (dst_loader, &dst_env_slot) in env_slots.iter().enumerate() {
            let src_loader = orbit.src_slot(perm_idx, dst_loader);
            let raw = if let Some(v) = fixed_raw
                && src_loader < 64
                && (fixed_unchanged & (1_u64 << src_loader)) != 0
            {
                v.parent_raw[src_loader]
            } else if let Some(raw) = hash_inline_slot_raw(ordered_values[src_loader], ctx) {
                raw
            } else if dst_loader < 64 {
                compound_mask |= 1_u64 << dst_loader;
                continue;
            } else {
                return self.hash_permuted_128_full_in_caches(
                    caches,
                    env_slots,
                    ordered_values,
                    perm_idx,
                    orbit,
                    packed,
                );
            };
            lo = lo.wrapping_add(mix_slot_hash(dst_env_slot, raw));
            hi = hi.wrapping_add(mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw)));
        }
        if compound_mask == 0 {
            return Ok((u128::from(hi) << 64) | u128::from(lo));
        }
        Self::hash_permuted_masked_slots(
            caches,
            compound_mask,
            (env_slots, ordered_values),
            (parent_old, packed),
            &mut budget,
            ctx,
            (lo, hi),
        )
    }

    fn hash_permuted_128_with_orbit(
        &self,
        env_slots: &[usize],
        ordered_values: &[&Value],
        perm_idx: usize,
        orbit: &OrbitInfo,
        packed: Option<PackedSlotIds<'_>>,
    ) -> Result<u128, SymmetryError> {
        crate::worker_caches::with(|caches| {
            self.hash_permuted_128_in_caches(
                caches,
                env_slots,
                ordered_values,
                perm_idx,
                orbit,
                packed,
            )
        })
    }

    fn hash_permuted_128_in_caches(
        &self,
        caches: &crate::worker_caches::WorkerCaches,
        env_slots: &[usize],
        ordered_values: &[&Value],
        perm_idx: usize,
        orbit: &OrbitInfo,
        packed: Option<PackedSlotIds<'_>>,
    ) -> Result<u128, SymmetryError> {
        let mut budget = WORK_LIMIT;
        let ctx = self.fast_ctx(perm_idx, orbit);
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        let mut compound_mask = 0_u64;
        for (dst_loader, &dst_env_slot) in env_slots.iter().enumerate() {
            let src_loader = orbit.src_slot(perm_idx, dst_loader);
            let val = ordered_values[src_loader];
            let raw = match &val.0 {
                Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => {
                    crate::fast_hash_value(val)
                }
                Repr::Model(name) => orbit.lookup_model(name).map_or(name.hash, |id| {
                    orbit.moved_hashes[usize::from(ctx.perm_table[usize::from(id)])]
                }),
                _ if !matches!(val.0, Repr::IntervalFunction(_)) && !val.has_model_atom() => {
                    crate::fast_hash_value(val)
                }
                _ => {
                    if dst_loader < 64 {
                        compound_mask |= 1_u64 << dst_loader;
                        continue;
                    }
                    return self.hash_permuted_128_full_in_caches(
                        caches,
                        env_slots,
                        ordered_values,
                        perm_idx,
                        orbit,
                        packed,
                    );
                }
            };
            lo = lo.wrapping_add(mix_slot_hash(dst_env_slot, raw));
            hi = hi.wrapping_add(mix_slot_hash_hi(dst_env_slot, mix_raw_hash_hi(raw)));
        }
        if compound_mask == 0 {
            return Ok((u128::from(hi) << 64) | u128::from(lo));
        }
        Self::hash_permuted_masked_slots(
            caches,
            compound_mask,
            (env_slots, ordered_values),
            (None, packed),
            &mut budget,
            ctx,
            (lo, hi),
        )
    }

    fn probe_packed_slot_hash_mask(
        caches: &crate::worker_caches::WorkerCaches,
        compound_mask: u64,
        env_slots: &[usize],
        packed: PackedSlotIds<'_>,
        budget: &mut usize,
        ctx: FastPermCtx<'_>,
        (mut lo, mut hi): (u64, u64),
    ) -> Result<(u64, u64, u64), SymmetryError> {
        let mut missed_mask = compound_mask;
        let slot_id_cache = caches.slot_perm_hash_id_cache.borrow();
        let mut bits = compound_mask;
        while bits != 0 {
            let dst_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            let src_loader = ctx.orbit.src_slot(ctx.perm_idx, dst_loader);
            let dst_env_slot = env_slots[dst_loader];
            if let Some(&pid) = packed.ids.get(src_loader)
                && pid != u32::MAX
                && let Some(sp) = pack_slot_and_perm(dst_env_slot, ctx.perm_idx)
                && let Some((mlo, mhi, cost)) = lookup_slot_perm_hash_id_in(
                    &slot_id_cache,
                    ctx.group_id,
                    packed.packer_id,
                    sp,
                    pid,
                )
            {
                spend(budget, usize::try_from(cost).unwrap_or(usize::MAX))?;
                lo = lo.wrapping_add(mlo);
                hi = hi.wrapping_add(mhi);
                missed_mask &= !(1_u64 << dst_loader);
            }
        }
        Ok((missed_mask, lo, hi))
    }

    fn hash_permuted_masked_slots(
        caches: &crate::worker_caches::WorkerCaches,
        compound_mask: u64,
        (env_slots, ordered_values): (&[usize], &[&Value]),
        (parent_old, packed): (Option<ParentOldSlots<'_>>, Option<PackedSlotIds<'_>>),
        budget: &mut usize,
        ctx: FastPermCtx<'_>,
        (lo, hi): (u64, u64),
    ) -> Result<u128, SymmetryError> {
        let (missed_mask, mut lo, mut hi) = if let Some(p) = packed {
            Self::probe_packed_slot_hash_mask(
                caches,
                compound_mask,
                env_slots,
                p,
                budget,
                ctx,
                (lo, hi),
            )?
        } else {
            (compound_mask, lo, hi)
        };
        if missed_mask == 0 {
            return Ok((u128::from(hi) << 64) | u128::from(lo));
        }
        let mut summary_cache = caches.subvalue_summary_cache.borrow_mut();
        let mut perm_hash_cache = caches.perm_hash_cache.borrow_mut();
        let mut rank_domain_cache = caches.rank_domain_cache.borrow_mut();
        let mut slot_id_cache = caches.slot_perm_hash_id_cache.borrow_mut();
        let sig_fixed_cache = caches.sig_fixed_cache.borrow();
        let mut hash_caches = HashCaches {
            summary: &mut summary_cache,
            perm_hash: &mut perm_hash_cache,
            rank_domain: &mut rank_domain_cache,
        };
        let mut bits = missed_mask;
        while bits != 0 {
            let dst_loader = usize::try_from(bits.trailing_zeros()).unwrap_or(0);
            bits &= bits - 1;
            let src_loader = ctx.orbit.src_slot(ctx.perm_idx, dst_loader);
            let dst_env_slot = env_slots[dst_loader];
            let val = ordered_values[src_loader];
            let old_val = parent_old.and_then(|(ps, dirty)| {
                ((dirty & (1_u64 << src_loader)) != 0)
                    .then(|| ps.get(env_slots[src_loader]).and_then(Option::as_ref))
                    .flatten()
            });
            let (mlo, mhi) = Self::hash_permuted_slot_with_id_cache(
                (src_loader, dst_env_slot, val, old_val),
                packed,
                budget,
                ctx,
                &sig_fixed_cache,
                &mut hash_caches,
                &mut slot_id_cache,
            )?;
            lo = lo.wrapping_add(mlo);
            hi = hi.wrapping_add(mhi);
        }
        Ok((u128::from(hi) << 64) | u128::from(lo))
    }

    fn hash_permuted_128_full_in_caches(
        &self,
        caches: &crate::worker_caches::WorkerCaches,
        env_slots: &[usize],
        ordered_values: &[&Value],
        perm_idx: usize,
        orbit: &OrbitInfo,
        packed: Option<PackedSlotIds<'_>>,
    ) -> Result<u128, SymmetryError> {
        let mut budget = WORK_LIMIT;
        let ctx = self.fast_ctx(perm_idx, orbit);
        let mut summary_cache = caches.subvalue_summary_cache.borrow_mut();
        let mut perm_hash_cache = caches.perm_hash_cache.borrow_mut();
        let mut rank_domain_cache = caches.rank_domain_cache.borrow_mut();
        let mut slot_id_cache = caches.slot_perm_hash_id_cache.borrow_mut();
        let sig_fixed_cache = caches.sig_fixed_cache.borrow();
        let mut hash_caches = HashCaches {
            summary: &mut summary_cache,
            perm_hash: &mut perm_hash_cache,
            rank_domain: &mut rank_domain_cache,
        };
        let mut lo = 0_u64;
        let mut hi = 0_u64;
        for (dst_loader, &dst_env_slot) in env_slots.iter().enumerate() {
            let src_loader = orbit.src_slot(perm_idx, dst_loader);
            let val = ordered_values[src_loader];
            let (mlo, mhi) = Self::hash_permuted_slot_with_id_cache(
                (src_loader, dst_env_slot, val, None),
                packed,
                &mut budget,
                ctx,
                &sig_fixed_cache,
                &mut hash_caches,
                &mut slot_id_cache,
            )?;
            lo = lo.wrapping_add(mlo);
            hi = hi.wrapping_add(mhi);
        }
        Ok((u128::from(hi) << 64) | u128::from(lo))
    }
}

impl SymmetryGroup {
    /// Like [`Self::representative`], reusing an optional precomputed additive
    /// orbit signature and monotonic packed slot IDs when available.
    ///
    /// # Errors
    ///
    /// Returns the same [`SymmetryError`] variants as [`Self::representative`].
    pub fn representative_with_sig(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        precomputed_sig: Option<&[u64; 64]>,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        if self.permutations.len() <= 1 {
            return Ok(None);
        }
        if let Some(orbit) = &self.orbit_info {
            return self.representative_fast(native, ordered_values, orbit, precomputed_sig);
        }
        self.representative_sequential(native, ordered_values, WORK_LIMIT)
    }

    pub(super) fn representative_inner(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        observe_sets: bool,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        if self.permutations.len() <= 1 {
            return Ok(None);
        }
        if !observe_sets && let Some(orbit) = &self.orbit_info {
            return self.representative_fast(native, ordered_values, orbit, None);
        }
        self.representative_sequential(native, ordered_values, WORK_LIMIT)
    }

    /// Fails where TLC fails to compare the images of a state. The signature
    /// reductions pick a representative without making those comparisons.
    fn check_images_comparable(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
    ) -> Result<(), SymmetryError> {
        if !may_fail(native, ordered_values, orbit) {
            return Ok(());
        }
        // Nothing is kept from this pass, so it has no work budget.
        match self.representative_sequential(native, ordered_values, usize::MAX) {
            Ok(_) | Err(SymmetryError::AmbiguousRepresentative) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn representative_sequential(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        mut budget: usize,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        let mut best: Option<Vec<Value>> = None;
        let mut ambiguous = false;
        let mut candidate: Vec<Option<Value>> = Vec::with_capacity(ordered_values.len());
        'permutation: for (perm_idx, permutation) in self.permutations.iter().enumerate().skip(1) {
            candidate.clear();
            let mut order = Ordering::Equal;
            for (slot, &orig_at_slot) in ordered_values.iter().enumerate() {
                let src_slot = self.src_slot(perm_idx, slot);
                let value = ordered_values[src_slot];
                let applied = permutation.apply_inner(value, native, &mut budget, NESTING_LIMIT)?;
                if order.is_eq() {
                    let image_ref = applied.as_ref().unwrap_or(value);
                    let minimum = best.as_ref().map_or(orig_at_slot, |best| &best[slot]);
                    let skip_compare =
                        image_ref.same_representation(minimum) && is_scalar(image_ref);
                    if !skip_compare {
                        order = native.compare(image_ref, minimum)?;
                        if order.is_gt() {
                            continue 'permutation;
                        }
                    }
                }
                let stored = if applied.is_some() || src_slot == slot {
                    applied
                } else {
                    Some(value.clone())
                };
                candidate.push(stored);
            }
            if order.is_lt() {
                record_winning_candidate(&mut best, &mut candidate, ordered_values);
                ambiguous = false;
            } else if !ambiguous {
                ambiguous =
                    candidate_differs_from_best(best.as_deref(), &candidate, ordered_values);
            }
        }
        if ambiguous {
            return Err(SymmetryError::AmbiguousRepresentative);
        }
        Ok(best)
    }

    pub(super) fn fast_ctx<'a>(&'a self, perm_idx: usize, orbit: &'a OrbitInfo) -> FastPermCtx<'a> {
        FastPermCtx {
            group_id: self.id,
            perm_idx,
            orbit,
            perm_table: orbit.perm_table(perm_idx),
            perm_mask: self.perm_masks.get(perm_idx).copied().unwrap_or(u64::MAX),
        }
    }

    fn representative_fast(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
        precomputed_sig: Option<&[u64; 64]>,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        let use_key_compare = orbit.num_perms >= SIG_PREPRUNE_MIN_ORDER;
        if use_key_compare {
            self.check_images_comparable(native, ordered_values, orbit)?;
        } else if may_fail(native, ordered_values, orbit) {
            return self.representative_sequential(native, ordered_values, WORK_LIMIT);
        }
        crate::worker_caches::with(|caches| {
            let mut scratch = caches.sym_scratch.borrow_mut();
            self.representative_fast_with_scratch(
                native,
                ordered_values,
                orbit,
                use_key_compare,
                precomputed_sig,
                &mut scratch,
            )
        })
    }

    fn init_survivors(
        &self,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
        use_key_compare: bool,
        precomputed_sig: Option<&[u64; 64]>,
        scratch: &mut SymScratch,
    ) -> bool {
        if use_key_compare {
            if let Some(s) = precomputed_sig {
                filter_all_by_signatures(ordered_values, s, orbit, &mut scratch.survivors);
                return true;
            }
            let mut sig = [0_u64; 64];
            if compute_orbit_signatures_cached(
                ordered_values,
                orbit,
                &mut scratch.slot_sig_cache,
                &mut sig,
            ) {
                filter_all_by_signatures(ordered_values, &sig, orbit, &mut scratch.survivors);
                return true;
            }
        }
        scratch.survivors.clear();
        scratch.survivors.extend(0..self.permutations.len());
        false
    }

    fn apply_single_winner(
        &self,
        winner: usize,
        ordered_values: &[&Value],
        native: Native<'_>,
        budget: &mut usize,
        orbit: &OrbitInfo,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        if winner == 0 {
            return Ok(None);
        }
        let ctx = self.fast_ctx(winner, orbit);
        let mut result = Vec::with_capacity(ordered_values.len());
        let mut compound_mask = 0_u64;
        let mut compound_extra = Vec::new();
        for dst_slot in 0..ordered_values.len() {
            let src_slot = orbit.src_slot(winner, dst_slot);
            let val = ordered_values[src_slot];
            let mapped = match &val.0 {
                Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => {
                    spend(budget, 1)?;
                    val.clone()
                }
                Repr::Model(name) => {
                    spend(budget, 1)?;
                    match orbit.lookup_model(name) {
                        Some(id) if ctx.perm_table[usize::from(id)] != id => {
                            orbit.id_to_value[usize::from(ctx.perm_table[usize::from(id)])].clone()
                        }
                        _ => val.clone(),
                    }
                }
                _ if !matches!(val.0, Repr::IntervalFunction(_)) && !val.has_model_atom() => {
                    spend(budget, 1)?;
                    val.clone()
                }
                _ => {
                    if dst_slot < 64 {
                        compound_mask |= 1_u64 << dst_slot;
                    } else {
                        compound_extra.push(dst_slot);
                    }
                    Value::bool(false)
                }
            };
            result.push(mapped);
        }
        if compound_mask != 0 || !compound_extra.is_empty() {
            apply_compound_winner_slots(
                (compound_mask, &compound_extra),
                ordered_values,
                &mut result,
                native,
                budget,
                ctx,
            )?;
        }
        Ok(Some(result))
    }

    fn representative_fast_with_scratch(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
        use_key_compare: bool,
        precomputed_sig: Option<&[u64; 64]>,
        scratch: &mut SymScratch,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        let mut budget = WORK_LIMIT;
        if self.init_survivors(
            ordered_values,
            orbit,
            use_key_compare,
            precomputed_sig,
            scratch,
        ) {
            let winner = finish_winner_key_zero_alloc(ordered_values, orbit, scratch);
            return self.apply_single_winner(winner, ordered_values, native, &mut budget, orbit);
        }
        if orbit.slot_perm.is_some() {
            return self.representative_sequential(native, ordered_values, WORK_LIMIT);
        }
        if scratch.survivors.len() == 1 {
            return self.apply_single_winner(
                scratch.survivors[0],
                ordered_values,
                native,
                &mut budget,
                orbit,
            );
        }
        self.prune_and_finish_representative(
            native,
            ordered_values,
            orbit,
            use_key_compare,
            &mut budget,
            scratch,
        )
    }

    fn prune_and_finish_representative(
        &self,
        native: Native<'_>,
        ordered_values: &[&Value],
        orbit: &OrbitInfo,
        use_key_compare: bool,
        budget: &mut usize,
        scratch: &mut SymScratch,
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        let n_slots = ordered_values.len();
        fill_slot_order(ordered_values, &mut scratch.slot_order);
        scratch.reset_slots(n_slots);
        let cmp_mode = if use_key_compare {
            SlotCompare::Key
        } else {
            SlotCompare::Native(native)
        };
        for step in 0..n_slots {
            if scratch.survivors.len() == 1 {
                return self.finish_unique_survivor(
                    scratch.survivors[0],
                    &scratch.slot_order[step..],
                    ordered_values,
                    (&mut scratch.best_slots, &scratch.slot_locked),
                    (native, budget, orbit),
                );
            }
            let slot = scratch.slot_order[step];
            let outcome = self.prune_slot(
                ordered_values[slot],
                &mut scratch.survivors,
                &mut scratch.next_survivors,
                &mut scratch.prune_images,
                (native, cmp_mode, budget, orbit),
            )?;
            scratch.slot_masks[slot] = outcome.moved_mask;
            scratch.best_slots[slot] = outcome.best_value;
            scratch.slot_locked[slot] = outcome.locked;
        }
        let slot_state = (
            scratch.best_slots.as_mut_slice(),
            scratch.slot_locked.as_slice(),
            scratch.slot_masks.as_slice(),
        );
        self.finish_surviving_ties(
            &scratch.survivors,
            ordered_values,
            slot_state,
            (native, use_key_compare, budget, orbit),
        )
    }

    fn finish_unique_survivor(
        &self,
        winner: usize,
        remaining_slots: &[usize],
        ordered_values: &[&Value],
        (best_slots, slot_locked): (&mut [Option<Value>], &[bool]),
        (native, budget, orbit): (Native<'_>, &mut usize, &OrbitInfo),
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        if winner == 0 {
            return Ok(None);
        }
        let ctx = self.fast_ctx(winner, orbit);
        for &slot in remaining_slots {
            let (applied, _) =
                apply_fast_cached(ordered_values[slot], native, budget, NESTING_LIMIT, ctx)?;
            best_slots[slot] = applied;
        }
        for (slot, locked) in slot_locked.iter().enumerate() {
            if !locked && !remaining_slots.contains(&slot) {
                let (applied, _) =
                    apply_fast_cached(ordered_values[slot], native, budget, NESTING_LIMIT, ctx)?;
                best_slots[slot] = applied;
            }
        }
        Ok(Some(materialize_best_slots(best_slots, ordered_values)))
    }

    fn finish_surviving_ties(
        &self,
        survivors: &[usize],
        ordered_values: &[&Value],
        (best_slots, slot_locked, slot_masks): (&mut [Option<Value>], &[bool], &[u64]),
        (native, use_key_compare, budget, orbit): (Native<'_>, bool, &mut usize, &OrbitInfo),
    ) -> Result<Option<Vec<Value>>, SymmetryError> {
        let Some(&winner) = survivors.first() else {
            return Ok(None);
        };
        if winner != 0 {
            let ctx = self.fast_ctx(winner, orbit);
            for (slot, locked) in slot_locked.iter().enumerate() {
                if !locked {
                    let (applied, _) = apply_fast_cached(
                        ordered_values[slot],
                        native,
                        budget,
                        NESTING_LIMIT,
                        ctx,
                    )?;
                    best_slots[slot] = applied;
                }
            }
        }
        if survivors.len() > 1 && !use_key_compare {
            self.check_tie_ambiguity(
                winner,
                &survivors[1..],
                ordered_values,
                (best_slots, slot_masks),
                (native, budget, orbit),
            )?;
        }
        if winner == 0 {
            return Ok(None);
        }
        Ok(Some(materialize_best_slots(best_slots, ordered_values)))
    }

    fn check_tie_ambiguity(
        &self,
        winner: usize,
        others: &[usize],
        ordered_values: &[&Value],
        (best_slots, slot_masks): (&[Option<Value>], &[u64]),
        (native, budget, orbit): (Native<'_>, &mut usize, &OrbitInfo),
    ) -> Result<(), SymmetryError> {
        for (slot, &mask) in slot_masks.iter().enumerate() {
            if mask == 0 {
                continue;
            }
            let original = ordered_values[slot];
            let minimum = if winner == 0 {
                original
            } else {
                best_slots[slot].as_ref().unwrap_or(original)
            };
            let touched = collect_touched_orbits(mask, orbit);
            let winner_key = orbit.restriction_key(winner, &touched);
            for &perm_idx in others {
                if orbit.restriction_key(perm_idx, &touched) == winner_key {
                    continue;
                }
                let applied = if perm_idx == 0 {
                    None
                } else {
                    let ctx = self.fast_ctx(perm_idx, orbit);
                    apply_fast_cached(original, native, budget, NESTING_LIMIT, ctx)?.0
                };
                let image = applied.as_ref().unwrap_or(original);
                if !image.same_representation(minimum) && !crate::equal_value(image, minimum) {
                    return Err(SymmetryError::AmbiguousRepresentative);
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn hash_inline_slot_raw(val: &Value, ctx: FastPermCtx<'_>) -> Option<u64> {
    match &val.0 {
        Repr::Bool(_) | Repr::Int(_) | Repr::String(_) | Repr::Interval(_) => {
            Some(crate::fast_hash_value(val))
        }
        Repr::Model(name) => Some(ctx.orbit.lookup_model(name).map_or(name.hash, |id| {
            ctx.orbit.moved_hashes[usize::from(ctx.perm_table[usize::from(id)])]
        })),
        _ if !matches!(val.0, Repr::IntervalFunction(_)) && !val.has_model_atom() => {
            Some(crate::fast_hash_value(val))
        }
        _ => None,
    }
}

fn apply_compound_winner_slots(
    (mut mask, extra): (u64, &[usize]),
    ordered_values: &[&Value],
    result: &mut [Value],
    native: Native<'_>,
    budget: &mut usize,
    ctx: FastPermCtx<'_>,
) -> Result<(), SymmetryError> {
    crate::worker_caches::with(|caches| {
        let mut summary = caches.subvalue_summary_cache.borrow_mut();
        let mut perm_elem = caches.perm_elem_cache.borrow_mut();
        let mut rank_domain = caches.rank_domain_cache.borrow_mut();
        let mut apply_caches = ApplyCaches {
            summary: &mut summary,
            perm_elem: &mut perm_elem,
            rank_domain: &mut rank_domain,
        };
        while mask != 0 {
            let dst_slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
            mask &= mask - 1;
            let src_slot = ctx.orbit.src_slot(ctx.perm_idx, dst_slot);
            let val = ordered_values[src_slot];
            result[dst_slot] =
                apply_fast_cached_in(val, native, budget, NESTING_LIMIT, ctx, &mut apply_caches)?
                    .0
                    .unwrap_or_else(|| val.clone());
        }
        for &dst_slot in extra {
            let src_slot = ctx.orbit.src_slot(ctx.perm_idx, dst_slot);
            let val = ordered_values[src_slot];
            result[dst_slot] =
                apply_fast_cached_in(val, native, budget, NESTING_LIMIT, ctx, &mut apply_caches)?
                    .0
                    .unwrap_or_else(|| val.clone());
        }
        Ok(())
    })
}

fn finish_winner_key_zero_alloc(
    ordered_values: &[&Value],
    orbit: &OrbitInfo,
    scratch: &mut SymScratch,
) -> usize {
    if scratch.survivors.len() > 1 {
        fill_slot_order_with_perm(
            ordered_values,
            orbit.slot_perm.as_ref(),
            &mut scratch.slot_order,
        );
        for &slot in &scratch.slot_order {
            if scratch.survivors.len() <= 1 {
                break;
            }
            if let Some(sp) = &orbit.slot_perm
                && sp.is_permuted_slot(slot)
            {
                prune_permuted_slot_key_zero_alloc(
                    slot,
                    ordered_values,
                    &mut scratch.survivors,
                    &mut scratch.next_survivors,
                    orbit,
                    sp,
                );
            } else {
                prune_slot_key_zero_alloc(
                    ordered_values[slot],
                    &mut scratch.survivors,
                    &mut scratch.next_survivors,
                    orbit,
                );
            }
        }
    }
    scratch.survivors.first().copied().unwrap_or(0)
}

fn build_perm_tables(
    permutations: &[ModelPermutation],
    names: &[Arc<str>],
    name_to_id: &FastHashMap<Arc<str>, u8>,
) -> Option<(Vec<u8>, Vec<u8>, Vec<u64>)> {
    let num_moved = names.len();
    let num_perms = permutations.len();
    let mut perm_tables = Vec::with_capacity(num_perms * num_moved);
    let mut inv_perm_tables = vec![0_u8; num_perms * num_moved];
    let mut perm_masks = Vec::with_capacity(num_perms);
    for (perm_idx, perm) in permutations.iter().enumerate() {
        let mut mask = 0_u64;
        let base = perm_idx * num_moved;
        for (index, name) in names.iter().enumerate() {
            let id = u8::try_from(index).ok()?;
            let img_id = perm
                .0
                .get(name)
                .and_then(|img| name_to_id.get(img).copied())
                .unwrap_or(id);
            if img_id != id {
                mask |= 1_u64 << id;
            }
            perm_tables.push(img_id);
            inv_perm_tables[base + usize::from(img_id)] = id;
        }
        perm_masks.push(mask);
    }
    Some((perm_tables, inv_perm_tables, perm_masks))
}

fn build_dense_canon_table(
    moved_canon_ids: &[u32],
    num_moved: usize,
) -> (u32, u32, [u8; DENSE_CANON_MAX_SPAN]) {
    let mut table = [u8::MAX; DENSE_CANON_MAX_SPAN];
    let mut min_id = u32::MAX;
    let mut max_id = 0_u32;
    for &cid in &moved_canon_ids[..num_moved] {
        if cid == 0 {
            return (0, 0, table);
        }
        min_id = min_id.min(cid);
        max_id = max_id.max(cid);
    }
    let Some(span) = max_id.checked_sub(min_id).and_then(|d| d.checked_add(1)) else {
        return (0, 0, table);
    };
    let Ok(span_usize) = usize::try_from(span) else {
        return (0, 0, table);
    };
    if span_usize > DENSE_CANON_MAX_SPAN {
        return (0, 0, table);
    }
    for (idx, &cid) in moved_canon_ids[..num_moved].iter().enumerate() {
        let off = usize::try_from(cid - min_id).unwrap_or(0);
        table[off] = u8::try_from(idx).unwrap_or(u8::MAX);
    }
    (min_id, span, table)
}

struct MovedModelTables {
    name_to_id: FastHashMap<Arc<str>, u8>,
    canon_id_to_id: FastHashMap<u32, u8>,
    id_to_value: Vec<Value>,
    moved_hashes: [u64; 64],
    canon_id_base: u32,
    canon_id_span: u32,
    dense_canon_to_id: [u8; DENSE_CANON_MAX_SPAN],
}

fn build_moved_model_tables(names: &[Arc<str>]) -> Option<MovedModelTables> {
    let mut name_to_id = FastHashMap::default();
    let mut canon_id_to_id = FastHashMap::default();
    let mut id_to_value = Vec::with_capacity(names.len());
    let mut moved_hashes = [0_u64; 64];
    let mut moved_canon_ids = [0_u32; 64];
    for (index, name) in names.iter().enumerate() {
        let id = u8::try_from(index).ok()?;
        name_to_id.insert(Arc::clone(name), id);
        let val = Value::model(name);
        moved_hashes[index] = crate::fast_hash_value(&val);
        if let Some(cid) = val.canon_id() {
            moved_canon_ids[index] = cid;
            canon_id_to_id.insert(cid, id);
        }
        id_to_value.push(val);
    }
    let (canon_id_base, canon_id_span, dense_canon_to_id) =
        build_dense_canon_table(&moved_canon_ids, names.len());
    Some(MovedModelTables {
        name_to_id,
        canon_id_to_id,
        id_to_value,
        moved_hashes,
        canon_id_base,
        canon_id_span,
        dense_canon_to_id,
    })
}

fn build_orbit_info(
    group_id: u64,
    permutations: &[ModelPermutation],
) -> (Option<OrbitInfo>, Vec<u64>) {
    let mut moved_names = BTreeSet::new();
    for permutation in &permutations[1..] {
        for key in permutation.0.keys() {
            moved_names.insert(Arc::clone(key));
        }
    }
    let num_moved = moved_names.len();
    if num_moved == 0 || num_moved > 64 {
        return (None, Vec::new());
    }
    let names: Vec<Arc<str>> = moved_names.into_iter().collect();
    let Some(models) = build_moved_model_tables(&names) else {
        return (None, Vec::new());
    };
    let num_perms = permutations.len();
    let Some((perm_tables, inv_perm_tables, perm_masks)) =
        build_perm_tables(permutations, &names, &models.name_to_id)
    else {
        return (None, Vec::new());
    };
    let Some((orbit_masks, orbit_action_counts, perm_orbit_actions)) =
        decompose_orbits(num_perms, num_moved, &perm_tables)
    else {
        return (None, Vec::new());
    };
    let Some(init_colors) = build_init_colors(&orbit_masks, num_moved) else {
        return (None, Vec::new());
    };
    let direct_product =
        build_direct_product_lookup(&orbit_masks, num_perms, num_moved, &inv_perm_tables);
    let info = OrbitInfo {
        group_id,
        orbit_masks,
        orbit_action_counts,
        perm_orbit_actions,
        perm_tables,
        inv_perm_tables,
        init_colors,
        moved_hashes: models.moved_hashes,
        canon_id_base: models.canon_id_base,
        canon_id_span: models.canon_id_span,
        dense_canon_to_id: models.dense_canon_to_id,
        moved_names: names,
        name_to_id: models.name_to_id,
        canon_id_to_id: models.canon_id_to_id,
        id_to_value: models.id_to_value,
        num_moved,
        num_perms,
        direct_product,
        slot_perm: None,
    };
    (Some(info), perm_masks)
}

#[inline]
pub(super) fn lehmer_rank(seq: &[u8]) -> usize {
    let mut rank = 0_usize;
    let k = seq.len();
    for i in 0..k {
        let mut smaller = 0_usize;
        for j in (i + 1)..k {
            if seq[j] < seq[i] {
                smaller += 1;
            }
        }
        rank = rank * (k - i) + smaller;
    }
    rank
}

fn build_direct_product_lookup(
    orbit_masks: &[u64],
    num_perms: usize,
    num_moved: usize,
    inv_perm_tables: &[u8],
) -> Option<DirectProductLookup> {
    if num_perms > 4096 || u16::try_from(num_perms).is_err() {
        return None;
    }
    let mut orbit_members = Vec::with_capacity(orbit_masks.len());
    let mut orbit_radices = Vec::with_capacity(orbit_masks.len());
    let mut total_product = 1_usize;
    for &mask in orbit_masks {
        let members: Vec<u8> = (0..num_moved)
            .filter(|&id| (mask & (1_u64 << id)) != 0)
            .filter_map(|id| u8::try_from(id).ok())
            .collect();
        let k = members.len();
        if !(2..=7).contains(&k) {
            return None;
        }
        let fact: usize = (1..=k).product();
        total_product = total_product.checked_mul(fact)?;
        orbit_members.push(members);
        orbit_radices.push(fact);
    }
    if total_product != num_perms {
        return None;
    }
    let mut rank_to_perm = vec![u16::MAX; num_perms];
    let mut seq = [0_u8; 8];
    for perm_idx in 0..num_perms {
        let inv = &inv_perm_tables[perm_idx * num_moved..(perm_idx + 1) * num_moved];
        let mut combined = 0_usize;
        for (members, &radix) in orbit_members.iter().zip(orbit_radices.iter()) {
            for (i, &m) in members.iter().enumerate() {
                seq[i] = inv[usize::from(m)];
            }
            combined = combined * radix + lehmer_rank(&seq[..members.len()]);
        }
        if rank_to_perm[combined] != u16::MAX {
            return None;
        }
        rank_to_perm[combined] = u16::try_from(perm_idx).ok()?;
    }
    Some(DirectProductLookup {
        orbit_members,
        orbit_radices,
        rank_to_perm,
    })
}

fn build_init_colors(orbit_masks: &[u64], num_moved: usize) -> Option<[u64; 64]> {
    let mut init_colors = [0_u64; 64];
    for (orbit_idx, &mask) in orbit_masks.iter().enumerate() {
        let orb_u8 = u8::try_from(orbit_idx).ok()?;
        let color = mix_u64(0x1005_u64, u64::from(orb_u8));
        for (id, slot) in init_colors.iter_mut().enumerate().take(num_moved) {
            if (mask & (1_u64 << id)) != 0 {
                *slot = color;
            }
        }
    }
    Some(init_colors)
}

fn decompose_orbits(
    num_perms: usize,
    num_moved: usize,
    perm_tables: &[u8],
) -> Option<(Vec<u64>, Vec<usize>, Vec<u16>)> {
    let mut visited = 0_u64;
    let mut orbit_masks = Vec::new();
    let mut orbit_members: Vec<Vec<usize>> = Vec::new();
    for start in 0..num_moved {
        if (visited & (1_u64 << start)) != 0 {
            continue;
        }
        let mut mask = 0_u64;
        for perm_idx in 0..num_perms {
            let img = perm_tables[perm_idx * num_moved + start];
            mask |= 1_u64 << img;
        }
        visited |= mask;
        let members: Vec<usize> = (0..num_moved)
            .filter(|&id| (mask & (1_u64 << id)) != 0)
            .collect();
        orbit_masks.push(mask);
        orbit_members.push(members);
    }
    let num_orbits = orbit_masks.len();
    let mut orbit_action_counts = Vec::with_capacity(num_orbits);
    let mut perm_orbit_actions = vec![0_u16; num_perms * num_orbits];
    for (orbit_idx, members) in orbit_members.iter().enumerate() {
        let mut action_ids: FastHashMap<Vec<u8>, u16> = FastHashMap::default();
        for perm_idx in 0..num_perms {
            let base = perm_idx * num_moved;
            let key: Vec<u8> = members.iter().map(|&id| perm_tables[base + id]).collect();
            let next_id = u16::try_from(action_ids.len()).ok()?;
            if next_id == u16::MAX {
                return None;
            }
            let act_id = *action_ids.entry(key).or_insert(next_id);
            perm_orbit_actions[perm_idx * num_orbits + orbit_idx] = act_id;
        }
        orbit_action_counts.push(action_ids.len());
    }
    Some((orbit_masks, orbit_action_counts, perm_orbit_actions))
}

#[cfg(test)]
mod r43_tests {
    use super::*;
    use crate::Native;

    fn make_s4_group(native: Native<'_>) -> SymmetryGroup {
        let models = ["s1", "s2", "s3", "s4"].map(Value::model);
        let gen1 = Value::function([
            (models[0].clone(), models[1].clone()),
            (models[1].clone(), models[0].clone()),
            (models[2].clone(), models[2].clone()),
            (models[3].clone(), models[3].clone()),
        ])
        .expect("swap");
        let gen2 = Value::function([
            (models[0].clone(), models[1].clone()),
            (models[1].clone(), models[2].clone()),
            (models[2].clone(), models[3].clone()),
            (models[3].clone(), models[0].clone()),
        ])
        .expect("cycle");
        SymmetryGroup::from_value(&Value::set([gen1, gen2]), native).expect("S4")
    }

    #[test]
    fn append_tuple_delta_sig_and_hash_match_fresh_on_s4() {
        let native = Native::utf16();
        let group = make_s4_group(native);
        let s = ["s1", "s2", "s3", "s4"].map(Value::model);
        let c1 = Value::set([s[0].clone(), s[2].clone()]);
        let c2 = Value::set([s[0].clone(), s[2].clone(), s[3].clone()]);
        let old_configs = Value::tuple([c1.clone()]).expect("tuple");
        let new_configs = Value::tuple([c1, c2]).expect("tuple");
        let extra = Value::int(7);

        let parent_refs = [&old_configs, &extra];
        let mut parent_sig = ParentOrbitSig::empty();
        assert!(group.fill_parent_orbit_sig_packed(&parent_refs, None, &mut parent_sig));

        let child_refs = [&new_configs, &extra];
        let mut delta_sig = [0_u64; 64];
        assert!(group.delta_orbit_sig_packed_with_old(
            &parent_sig,
            &[(0, &new_configs)],
            &[Some(&old_configs)],
            None,
            &mut delta_sig,
        ));
        let fresh_sig = group.parent_orbit_sig(&child_refs).expect("fresh");
        assert_eq!(
            &delta_sig[..fresh_sig.num_moved],
            &fresh_sig.parent_sig[..fresh_sig.num_moved]
        );

        let env_slots = [0, 1];
        let parent_slots = vec![Some(old_configs), Some(extra.clone())];
        let raw_fp = hash_ordered_slot_refs_128(&env_slots, &child_refs);
        let fp_with_parent = group
            .representative_fp128_overlay_with_parent(
                native,
                (&env_slots, &child_refs),
                (raw_fp, Some(&delta_sig)),
                None,
                Some((&mut parent_sig, &parent_slots, 1_u64)),
            )
            .expect("fp with parent");
        let fp_fresh = group
            .representative_fp128_overlay(native, &env_slots, &child_refs, raw_fp, None)
            .expect("fp fresh");
        assert_eq!(fp_with_parent, fp_fresh);
    }

    #[test]
    fn exact_hash_first_probe_and_sparse_set_cmp_match_reference() {
        let native = Native::utf16();
        let group = make_s4_group(native);
        let s = ["s1", "s2", "s3", "s4"].map(Value::model);
        let mk_msg = |ballot: i32, acc: &Value| {
            Value::record([
                ("acceptor", acc.clone()),
                ("ballot", Value::int(ballot)),
                ("type", Value::string("P2b")),
            ])
            .expect("rec")
        };
        let base_msgs = Value::set([
            mk_msg(1, &s[1]),
            mk_msg(1, &s[2]),
            mk_msg(2, &s[1]),
            mk_msg(2, &s[3]),
        ]);
        let next_msgs = base_msgs
            .set_union(&Value::set([mk_msg(3, &s[2])]))
            .expect("union");
        let flag = Value::bool(true);
        let env_slots = [0, 1];
        let parent_slots = vec![Some(base_msgs.clone()), Some(flag.clone())];
        let mut parent_sig = ParentOrbitSig::empty();
        assert!(group.fill_parent_orbit_sig_packed(&[&base_msgs, &flag], None, &mut parent_sig,));
        let child_refs = [&next_msgs, &flag];
        let mut delta_sig = [0_u64; 64];
        assert!(group.delta_orbit_sig_packed_with_old(
            &parent_sig,
            &[(0, &next_msgs)],
            &[Some(&base_msgs)],
            None,
            &mut delta_sig,
        ));
        let expected = group
            .representative(native, &child_refs)
            .expect("rep")
            .unwrap_or_else(|| vec![next_msgs.clone(), flag.clone()]);
        let expected_stored: Vec<Option<Value>> = expected.iter().cloned().map(Some).collect();
        let raw_hash = u64::try_from(
            hash_ordered_slot_refs_128(&env_slots, &child_refs) & u128::from(u64::MAX),
        )
        .unwrap_or(0);
        let expected_hash = u64::try_from(
            hash_ordered_slot_values_128(&env_slots, &expected) & u128::from(u64::MAX),
        )
        .unwrap_or(0);

        let (got_hash, matched, materialized) = group
            .with_representative_exact_with_parent(
                native,
                (&env_slots, &child_refs),
                (raw_hash, Some(&delta_sig)),
                None,
                Some((&mut parent_sig, &parent_slots, 1_u64)),
                |rep| {
                    (
                        rep.canon_hash(),
                        rep.matches_stored(&env_slots, &expected_stored),
                        rep.materialize_values(),
                    )
                },
            )
            .expect("fast path active")
            .expect("exact probe");
        assert_eq!(got_hash, expected_hash);
        assert!(matched);
        let mat = materialized.unwrap_or_else(|| vec![next_msgs.clone(), flag.clone()]);
        assert!(
            mat.iter()
                .zip(expected.iter())
                .all(|(a, b)| crate::equal_value(a, b))
        );

        let orbit = group.orbit_info.as_ref().expect("orbit");
        if let Repr::Set(set) = &next_msgs.0 {
            for p1 in 0..group.order().min(8) {
                for p2 in 0..group.order().min(8) {
                    let pl = PermRef::from_orbit(orbit, p1);
                    let pr = PermRef::from_orbit(orbit, p2);
                    let sparse = super::super::hash::cmp_same_set_two_perms(set, pl, pr, orbit);
                    let direct =
                        super::super::hash::cmp_permuted(&next_msgs, pl, &next_msgs, pr, orbit);
                    assert_eq!(sparse, direct);
                }
            }
        }
    }

    fn verify_parent_winner_siblings(
        group: &SymmetryGroup,
        native: Native<'_>,
        env_slots: &[usize],
        parent_ordered: &[Value; 12],
        parent_env: &[Option<Value>],
        siblings: &[(u64, [Value; 12])],
    ) {
        let parent_refs: Vec<&Value> = parent_ordered.iter().collect();
        let mut parent_sig = ParentOrbitSig::empty();
        assert!(group.fill_parent_orbit_sig_packed(&parent_refs, None, &mut parent_sig));
        for (dirty_mask, child_vals) in siblings {
            let child_refs: Vec<&Value> = child_vals.iter().collect();
            let mut changed = Vec::new();
            let mut olds = Vec::new();
            for slot in 0..12 {
                if (dirty_mask & (1_u64 << slot)) != 0 {
                    changed.push((slot, &child_vals[slot]));
                    olds.push(Some(&parent_ordered[slot]));
                }
            }
            let mut delta_sig = [0_u64; 64];
            assert!(group.delta_orbit_sig_packed_with_old(
                &parent_sig,
                &changed,
                &olds,
                None,
                &mut delta_sig,
            ));
            let raw_fp = hash_ordered_slot_refs_128(env_slots, &child_refs);
            let fp_cached = group
                .representative_fp128_overlay_with_parent(
                    native,
                    (env_slots, &child_refs),
                    (raw_fp, Some(&delta_sig)),
                    None,
                    Some((&mut parent_sig, parent_env, *dirty_mask)),
                )
                .expect("fp cached");
            let fp_fresh = group
                .representative_fp128_overlay(native, env_slots, &child_refs, raw_fp, None)
                .expect("fp fresh");
            assert_eq!(fp_cached, fp_fresh);

            let expected = group
                .representative(native, &child_refs)
                .expect("rep")
                .unwrap_or_else(|| child_vals.to_vec());
            let mut expected_env = vec![None; 12];
            for (loader, &es) in env_slots.iter().enumerate() {
                expected_env[es] = Some(expected[loader].clone());
            }
            let raw_lo = u64::try_from(raw_fp & u128::from(u64::MAX)).unwrap_or(0);
            let (got_hash, matched) = group
                .with_representative_exact_with_parent(
                    native,
                    (env_slots, &child_refs),
                    (raw_lo, Some(&delta_sig)),
                    None,
                    Some((&mut parent_sig, parent_env, *dirty_mask)),
                    |rep| {
                        (
                            rep.canon_hash(),
                            rep.matches_stored(env_slots, &expected_env),
                        )
                    },
                )
                .expect("exact fast path")
                .expect("exact ok");
            assert_eq!(
                got_hash,
                u64::try_from(fp_fresh & u128::from(u64::MAX)).unwrap_or(0)
            );
            assert!(matched);
        }
        assert!(parent_sig.winner_cache_len > 0);
    }

    #[test]
    fn recurring_parent_winner_hash_reuse_matches_fresh_flat_and_raw() {
        let native = Native::utf16();
        let base_group = make_s4_group(native);
        let s = ["s1", "s2", "s3", "s4"].map(Value::model);
        let specs = [
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[0].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[1].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[2].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[3].clone(),
            },
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
            FlatSlotSpec::Fixed,
        ];
        let flat_group = base_group.with_flat_slots(&specs).expect("flat group");
        let env_slots = [4, 2, 0, 3, 1, 5, 6, 7, 8, 9, 10, 11];
        let mk_msg = |t: i32, who: &Value| {
            Value::record([("term", Value::int(t)), ("who", who.clone())]).expect("rec")
        };
        let p_msgs = Value::set([mk_msg(1, &s[0]), mk_msg(2, &s[1])]);
        let parent_ordered: [Value; 12] = [
            Value::int(10),
            Value::int(5),
            Value::int(1),
            Value::int(2),
            p_msgs.clone(),
            Value::bool(true),
            Value::int(42),
            Value::string("a"),
            Value::int(7),
            Value::int(8),
            Value::int(9),
            Value::int(10),
        ];
        let mut parent_env = vec![None; 12];
        for (loader, &es) in env_slots.iter().enumerate() {
            parent_env[es] = Some(parent_ordered[loader].clone());
        }
        let mk_sib = |slot: usize, val: Value| {
            let mut arr = parent_ordered.clone();
            arr[slot] = val;
            (1_u64 << slot, arr)
        };
        let c1_msgs = p_msgs
            .set_union(&Value::set([mk_msg(3, &s[0])]))
            .expect("u1");
        let c2_msgs = p_msgs
            .set_union(&Value::set([mk_msg(4, &s[0])]))
            .expect("u2");
        let mut sib3 = parent_ordered.clone();
        sib3[0] = Value::int(11);
        sib3[3] = Value::int(3);
        let siblings = [
            mk_sib(4, c1_msgs),
            mk_sib(4, c2_msgs),
            ((1_u64 << 0) | (1_u64 << 3), sib3),
            mk_sib(1, Value::int(6)),
        ];
        for group in [&base_group, &flat_group] {
            verify_parent_winner_siblings(
                group,
                native,
                &env_slots,
                &parent_ordered,
                &parent_env,
                &siblings,
            );
        }
    }

    #[test]
    fn exact_canon_eq_by_matches_materialized_representative_across_winners_and_slot_perm() {
        let native = Native::utf16();
        let base_group = make_s4_group(native);
        let s: [Value; 4] = ["s1", "s2", "s3", "s4"].map(Value::model);
        let specs = [
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[0].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[1].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[2].clone(),
            },
            FlatSlotSpec::Orbit1D {
                var_group: 1,
                key: s[3].clone(),
            },
            FlatSlotSpec::Fixed,
        ];
        let flat_group = base_group.with_flat_slots(&specs).expect("flat group");
        let env_slots = [2, 0, 3, 1, 4];
        let mk = |a: i32, b: i32, c: i32, d: i32, p: usize, q: usize| {
            let m = |t: i32, who: &Value| {
                Value::record([("term", Value::int(t)), ("who", who.clone())]).expect("rec")
            };
            [
                Value::int(a),
                Value::int(b),
                Value::int(c),
                Value::int(d),
                Value::set([m(1, &s[p]), m(2, &s[q])]),
            ]
        };
        let states = [
            mk(3, 1, 2, 1, 0, 2),
            mk(1, 3, 1, 2, 1, 3),
            mk(2, 1, 3, 1, 2, 0),
            mk(3, 1, 2, 1, 0, 1),
            mk(3, 2, 1, 1, 0, 2),
        ];
        for group in [&base_group, &flat_group] {
            let mut rows = Vec::with_capacity(states.len());
            for st in &states {
                let slot_refs: [&Value; 5] = std::array::from_fn(|i| &st[i]);
                let raw_fp = hash_ordered_slot_values_128(&env_slots, st);
                let (fp, w) = group
                    .representative_fp128_and_winner(
                        native,
                        (&env_slots, &slot_refs),
                        (raw_fp, None),
                        None,
                        None,
                    )
                    .expect("fp128 path")
                    .expect("valid state");
                let rep = group
                    .representative(native, &slot_refs)
                    .expect("rep")
                    .unwrap_or_else(|| st.to_vec());
                let mut env_arr = vec![None; 5];
                for (loader, &es) in env_slots.iter().enumerate() {
                    env_arr[es] = Some(st[loader].clone());
                }
                rows.push((fp, w, rep, env_arr));
            }
            for (i, st_i) in states.iter().enumerate() {
                let slot_refs_i: [&Value; 5] = std::array::from_fn(|k| &st_i[k]);
                for (j, &(fp_j, w_j, ref rep_j, ref env_j)) in rows.iter().enumerate() {
                    let expected = rows[i]
                        .2
                        .iter()
                        .zip(rep_j.iter())
                        .all(|(a, b)| crate::equal_value(a, b));
                    let actual =
                        group.exact_canon_eq_by(&env_slots, &slot_refs_i, rows[i].1, w_j, |es| {
                            env_j[es].as_ref()
                        });
                    assert_eq!(actual, expected, "mismatch for pair ({i}, {j})");
                    if expected {
                        assert_eq!(
                            rows[i].0, fp_j,
                            "orbit mates ({i}, {j}) must share canon_fp"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unmix_slot_hash_round_trips() {
        let samples = [
            0_u64,
            1,
            u64::MAX,
            0x0123_4567_89ab_cdef,
            0x9e37_79b9_7f4a_7c15,
            0xfedc_ba98_7654_3210,
        ];
        for slot in [0, 1, 7, 13, 31, 63] {
            for &raw in &samples {
                let mixed = mix_slot_hash(slot, raw);
                assert_eq!(
                    super::super::hash::unmix_slot_hash(slot, mixed),
                    raw,
                    "round-trip failed for slot={slot} raw={raw:#x}"
                );
            }
        }
    }
}
