use std::cmp::Ordering;

use crate::{MapData, Repr, SetData, Value};

use super::cache::{
    SLOT_SIG_CACHE_MAX_MOVED, SLOT_SIG_ID_MAX_MOVED, SigFixedCacheEntry, SlotSigCache,
    SlotSigIdEntry, lookup_sig_fixed_in, lookup_slot_sig_id_in, store_sig_fixed_in,
    store_slot_sig_id_in,
};
use super::group::OrbitInfo;
use super::hash::is_swap_automorphism;
use super::slot_perm::SlotKeyInfo;
use super::{NESTING_LIMIT, PackedSlotIds, is_scalar};

const FIXED_SUBVALUE_TAG: u64 = 0x2009_u64;
const INLINE_ENTRY_CAP: usize = 16;
const INLINE_PARENT_SIG_WORDS: usize = 128;
pub(super) const PARENT_WINNER_CACHE_CAP: usize = 6;

/// Cached per-slot 128-bit permuted hash contributions for one parent state
/// under a recurring winning permutation (`perm_idx != 0`), indexed by
/// `src_loader` so sibling children patch only dirty source slots.
#[derive(Debug)]
pub(super) struct ParentWinnerHashEntry {
    pub(super) perm_idx: usize,
    pub(super) parent_lo: u64,
    pub(super) parent_hi: u64,
    pub(super) parent_cost: usize,
    pub(super) slot_lo: [u64; 64],
    pub(super) slot_hi: [u64; 64],
    pub(super) slot_cost: [u32; 64],
}

impl ParentWinnerHashEntry {
    const fn empty() -> Self {
        Self {
            perm_idx: 0,
            parent_lo: 0,
            parent_hi: 0,
            parent_cost: 0,
            slot_lo: [0; 64],
            slot_hi: [0; 64],
            slot_cost: [0; 64],
        }
    }
}

/// Borrowed view of cached raw 64-bit hashes for atom-free slots in a parent
/// state, avoiding `fast_hash_value` re-traversal on unchanged fixed slots
/// during permuted 128-bit hashing.
#[derive(Clone, Copy)]
pub(super) struct ParentFixedRawView<'a> {
    pub(super) parent_raw: &'a [u64; 64],
    pub(super) parent_fixed_mask: u64,
}

impl ParentFixedRawView<'_> {
    #[inline]
    pub(super) fn lookup_parent(&self, src_loader: usize) -> Option<u64> {
        let bit = 1_u64 << src_loader;
        ((self.parent_fixed_mask & bit) != 0).then(|| self.parent_raw[src_loader])
    }
}

/// Precomputed additive orbit signatures for a parent state's slots,
/// enabling O(1 changed slot) signature updates for delta successors.
#[derive(Debug)]
pub struct ParentOrbitSig {
    pub(super) group_id: u64,
    pub(super) num_moved: usize,
    pub(super) num_slots: usize,
    pub(super) parent_sig: [u64; 64],
    inline_slots: [u64; INLINE_PARENT_SIG_WORDS],
    heap_slots: Vec<u64>,
    pub(super) winner_cache: Vec<ParentWinnerHashEntry>,
    pub(super) winner_cache_len: usize,
    seen_winners: [u16; 8],
    seen_winners_len: u8,
    parent_raw_hashes: [u64; 64],
    parent_fixed_mask: u64,
}

impl ParentOrbitSig {
    /// Creates an empty reusable [`ParentOrbitSig`] buffer for
    /// [`crate::SymmetryGroup::fill_parent_orbit_sig_packed`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            group_id: 0,
            num_moved: 0,
            num_slots: 0,
            parent_sig: [0; 64],
            inline_slots: [0; INLINE_PARENT_SIG_WORDS],
            heap_slots: Vec::new(),
            winner_cache: Vec::new(),
            winner_cache_len: 0,
            seen_winners: [0; 8],
            seen_winners_len: 0,
            parent_raw_hashes: [0; 64],
            parent_fixed_mask: 0,
        }
    }

    /// Populates cached raw 64-bit hashes for atom-free parent slots by
    /// inverting the precomputed mixed `slot_lo` hashes.
    pub fn set_parent_fixed_raw_hashes(
        &mut self,
        env_slots: &[usize],
        parent_slots: &[Option<Value>],
        slot_lo: &[u64; 64],
    ) {
        let mut mask = 0_u64;
        for (loader_slot, &env_slot) in env_slots.iter().enumerate().take(64) {
            if env_slot < 64
                && let Some(val) = parent_slots.get(env_slot).and_then(Option::as_ref)
                && !matches!(val.0, Repr::IntervalFunction(_))
                && !val.has_model_atom()
            {
                self.parent_raw_hashes[loader_slot] =
                    super::hash::unmix_slot_hash(env_slot, slot_lo[env_slot]);
                mask |= 1_u64 << loader_slot;
            }
        }
        self.parent_fixed_mask = mask;
    }

    #[inline]
    pub(super) const fn fixed_raw_view(&self) -> ParentFixedRawView<'_> {
        ParentFixedRawView {
            parent_raw: &self.parent_raw_hashes,
            parent_fixed_mask: self.parent_fixed_mask,
        }
    }

    /// Returns the precomputed per-moved-atom additive orbit signature for the
    /// parent state (valid for indices `0..num_moved`).
    #[must_use]
    #[inline]
    pub const fn parent_sig_slice(&self) -> &[u64; 64] {
        &self.parent_sig
    }

    #[inline]
    pub(super) fn note_winner_seen(&mut self, perm_idx: usize) -> bool {
        let Ok(p16) = u16::try_from(perm_idx) else {
            return false;
        };
        let len = usize::from(self.seen_winners_len);
        if self.seen_winners[..len].contains(&p16) {
            return true;
        }
        if len < self.seen_winners.len() {
            self.seen_winners[len] = p16;
            self.seen_winners_len += 1;
        }
        false
    }

    #[inline]
    pub(super) fn lookup_winner_hash(&self, perm_idx: usize) -> Option<&ParentWinnerHashEntry> {
        self.winner_cache[..self.winner_cache_len]
            .iter()
            .find(|e| e.perm_idx == perm_idx)
    }

    #[inline]
    pub(super) fn alloc_winner_hash_slot_with_raw(
        &mut self,
    ) -> Option<(&mut ParentWinnerHashEntry, ParentFixedRawView<'_>)> {
        if self.winner_cache_len >= PARENT_WINNER_CACHE_CAP {
            return None;
        }
        if self.winner_cache.len() <= self.winner_cache_len {
            self.winner_cache.push(ParentWinnerHashEntry::empty());
        }
        let view = ParentFixedRawView {
            parent_raw: &self.parent_raw_hashes,
            parent_fixed_mask: self.parent_fixed_mask,
        };
        Some((&mut self.winner_cache[self.winner_cache_len], view))
    }

    #[inline]
    pub(super) const fn commit_winner_hash_slot(&mut self) {
        self.winner_cache_len += 1;
    }

    #[inline]
    fn slot_slice(&self, slot: usize) -> &[u64] {
        let start = slot * self.num_moved;
        let buf = if self.heap_slots.is_empty() {
            &self.inline_slots[..]
        } else {
            &self.heap_slots[..]
        };
        &buf[start..start + self.num_moved]
    }
}

#[inline]
pub(super) const fn mix_u64(a: u64, b: u64) -> u64 {
    let mut z = a.wrapping_add(b.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn fixed_subvalue_hash(value: &Value) -> u64 {
    mix_u64(FIXED_SUBVALUE_TAG, crate::fast_hash_value(value))
}

struct SigWalkCtx<'a> {
    orbit: &'a OrbitInfo,
    colors: &'a [u64; 64],
    fixed_cache: &'a mut Vec<Option<SigFixedCacheEntry>>,
}

fn accum_orbit_1d_sig(
    var_tag: u64,
    key_id: u8,
    val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    sig: &mut [u64; 64],
) -> bool {
    let Some((vh, v_moved)) = inv_hash_and_moved(val, ctx, NESTING_LIMIT) else {
        return false;
    };
    let k_idx = usize::from(key_id);
    sig[k_idx] = sig[k_idx].wrapping_add(mix_u64(
        mix_u64(var_tag, mix_u64(0x3002_u64, vh)),
        0x1004_u64,
    ));
    if v_moved {
        if let Repr::Model(name) = &val.0
            && ctx.orbit.lookup_model(name) == Some(key_id)
        {
            sig[k_idx] = sig[k_idx].wrapping_add(mix_u64(var_tag, 0x3005_u64));
        }
        let val_ctx = mix_u64(var_tag, mix_u64(0x3003_u64, ctx.colors[k_idx]));
        if sig_walk(val, ctx, val_ctx, NESTING_LIMIT, sig).is_none() {
            return false;
        }
    }
    true
}

fn accum_orbit_2d_sig(
    var_tag: u64,
    (key1_id, key2_id): (u8, u8),
    val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    sig: &mut [u64; 64],
) -> bool {
    let Some((vh, v_moved)) = inv_hash_and_moved(val, ctx, NESTING_LIMIT) else {
        return false;
    };
    let k1 = usize::from(key1_id);
    let k2 = usize::from(key2_id);
    let kh1 = ctx.colors[k1];
    let kh2 = ctx.colors[k2];
    sig[k1] = sig[k1].wrapping_add(mix_u64(var_tag, mix_u64(0x3011_u64, mix_u64(kh2, vh))));
    sig[k2] = sig[k2].wrapping_add(mix_u64(var_tag, mix_u64(0x3012_u64, mix_u64(kh1, vh))));
    if key1_id == key2_id {
        sig[k1] = sig[k1].wrapping_add(mix_u64(var_tag, mix_u64(0x3013_u64, vh)));
    }
    if v_moved {
        let val_ctx = mix_u64(var_tag, mix_u64(0x3014_u64, mix_u64(kh1, kh2)));
        if sig_walk(val, ctx, val_ctx, NESTING_LIMIT, sig).is_none() {
            return false;
        }
    }
    true
}

#[inline]
fn sig_walk_top_fixed(
    val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    sig: &mut [u64; 64],
) -> bool {
    match &val.0 {
        Repr::Tuple(t) => {
            if !val.has_model_atom() {
                return true;
            }
            for (idx, elem) in t.elements.iter().enumerate() {
                if !elem.has_model_atom() && !matches!(elem.0, Repr::IntervalFunction(_)) {
                    continue;
                }
                let Ok(key_int) = i32::try_from(idx + 1) else {
                    return false;
                };
                let kh = mix_u64(0x1002_u64, u64::from(key_int.cast_unsigned()));
                let elem_ctx = mix_u64(ctx_hash, mix_u64(0x3003_u64, kh));
                if sig_walk(elem, ctx, elem_ctx, NESTING_LIMIT - 1, sig).is_none() {
                    return false;
                }
            }
            true
        }
        Repr::Record(entries) => {
            if !val.has_model_atom() {
                return true;
            }
            for (&kh_raw, v) in entries.domain.key_hashes.iter().zip(entries.values.iter()) {
                if !v.has_model_atom() && !matches!(v.0, Repr::IntervalFunction(_)) {
                    continue;
                }
                let kh = mix_u64(0x1003_u64, kh_raw);
                let val_ctx = mix_u64(ctx_hash, mix_u64(0x3003_u64, kh));
                if sig_walk(v, ctx, val_ctx, NESTING_LIMIT - 1, sig).is_none() {
                    return false;
                }
            }
            true
        }
        Repr::Function(entries) if !entries.domain.has_model_atom() => {
            if !val.has_model_atom() {
                return true;
            }
            for (k, v) in entries.domain.keys.iter().zip(entries.values.iter()) {
                if !v.has_model_atom() && !matches!(v.0, Repr::IntervalFunction(_)) {
                    continue;
                }
                let Some((kh, _)) = inv_hash_and_moved(k, ctx, NESTING_LIMIT - 1) else {
                    return false;
                };
                let val_ctx = mix_u64(ctx_hash, mix_u64(0x3003_u64, kh));
                if sig_walk(v, ctx, val_ctx, NESTING_LIMIT - 1, sig).is_none() {
                    return false;
                }
            }
            true
        }
        _ => sig_walk(val, ctx, ctx_hash, NESTING_LIMIT, sig).is_some(),
    }
}

#[inline]
fn accum_slot_orbit_signature(
    slot: usize,
    val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    sig: &mut [u64; 64],
) -> bool {
    if let Some(sp) = &ctx.orbit.slot_perm
        && let Some(&key_info) = sp.slot_keys.get(slot)
    {
        match key_info {
            SlotKeyInfo::Fixed => {}
            SlotKeyInfo::Orbit1D { var_tag, key_id } => {
                return accum_orbit_1d_sig(var_tag, key_id, val, ctx, sig);
            }
            SlotKeyInfo::Orbit2D {
                var_tag,
                key1_id,
                key2_id,
            } => {
                return accum_orbit_2d_sig(var_tag, (key1_id, key2_id), val, ctx, sig);
            }
        }
    }
    let slot_u64 = u64::try_from(slot).unwrap_or(0);
    let ctx_hash = mix_u64(0x51a7_0001_u64, slot_u64);
    sig_walk_top_fixed(val, ctx, ctx_hash, sig)
}

#[inline]
fn compute_slot_orbit_signature(
    slot: usize,
    val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    slot_sig: &mut [u64; 64],
) -> bool {
    slot_sig[..ctx.orbit.num_moved].fill(0);
    accum_slot_orbit_signature(slot, val, ctx, slot_sig)
}

#[inline]
fn compute_slot_sig_packed_cached(
    slot: usize,
    val: &Value,
    packed_slot: Option<(u64, u32)>,
    ctx: &mut SigWalkCtx<'_>,
    id_cache: &mut Vec<SlotSigIdEntry>,
    slot_sig: &mut [u64; 64],
) -> bool {
    let num_moved = ctx.orbit.num_moved;
    if let Some((packer_id, packed_id)) = packed_slot
        && packed_id != u32::MAX
        && num_moved <= SLOT_SIG_ID_MAX_MOVED
        && val.has_model_atom()
        && !is_scalar(val)
        && !matches!(val.0, Repr::Interval(_))
        && let Ok(slot_u16) = u16::try_from(slot)
    {
        let group_id = ctx.orbit.group_id;
        if let Some(cached) =
            lookup_slot_sig_id_in(id_cache, group_id, packer_id, slot_u16, packed_id)
        {
            slot_sig[..num_moved].copy_from_slice(&cached[..num_moved]);
            return true;
        }
        if !compute_slot_orbit_signature(slot, val, ctx, slot_sig) {
            return false;
        }
        store_slot_sig_id_in(
            id_cache,
            (group_id, packer_id, slot_u16, packed_id),
            slot_sig,
            num_moved,
        );
        return true;
    }
    compute_slot_orbit_signature(slot, val, ctx, slot_sig)
}

pub(super) fn fill_parent_orbit_sig(
    ordered_values: &[&Value],
    packed: Option<PackedSlotIds<'_>>,
    orbit: &OrbitInfo,
    out: &mut ParentOrbitSig,
) -> bool {
    out.winner_cache_len = 0;
    out.seen_winners_len = 0;
    out.parent_fixed_mask = 0;
    let num_moved = orbit.num_moved;
    let num_slots = ordered_values.len();
    let Some(total_words) = num_slots.checked_mul(num_moved) else {
        return false;
    };
    if total_words > INLINE_PARENT_SIG_WORDS {
        out.heap_slots.resize(total_words, 0);
    } else {
        out.heap_slots.clear();
    }
    out.parent_sig[..num_moved].fill(0);
    let mut slot_sig = [0_u64; 64];
    let ok = crate::worker_caches::with(|caches| {
        let mut fixed_cache = caches.sig_fixed_cache.borrow_mut();
        let mut id_cache = caches.slot_sig_id_cache.borrow_mut();
        let mut ctx = SigWalkCtx {
            orbit,
            colors: &orbit.init_colors,
            fixed_cache: &mut fixed_cache,
        };
        for (slot, &val) in ordered_values.iter().enumerate() {
            let packed_slot =
                packed.and_then(|p| p.ids.get(slot).copied().map(|id| (p.packer_id, id)));
            if !compute_slot_sig_packed_cached(
                slot,
                val,
                packed_slot,
                &mut ctx,
                &mut id_cache,
                &mut slot_sig,
            ) {
                return false;
            }
            let start = slot * num_moved;
            let dst = if out.heap_slots.is_empty() {
                &mut out.inline_slots[start..start + num_moved]
            } else {
                &mut out.heap_slots[start..start + num_moved]
            };
            dst.copy_from_slice(&slot_sig[..num_moved]);
            for id in 0..num_moved {
                out.parent_sig[id] = out.parent_sig[id].wrapping_add(slot_sig[id]);
            }
        }
        true
    });
    if ok {
        out.group_id = orbit.group_id;
        out.num_moved = num_moved;
        out.num_slots = num_slots;
    }
    ok
}

pub(super) fn build_parent_orbit_sig(
    ordered_values: &[&Value],
    packed: Option<PackedSlotIds<'_>>,
    orbit: &OrbitInfo,
) -> Option<ParentOrbitSig> {
    let mut out = ParentOrbitSig::empty();
    fill_parent_orbit_sig(ordered_values, packed, orbit, &mut out).then_some(out)
}

#[inline]
fn try_apply_scalar_or_fixed_delta_sig(
    parent: &ParentOrbitSig,
    orbit: &OrbitInfo,
    slot: usize,
    val: &Value,
    out_sig: &mut [u64; 64],
) -> bool {
    let is_model = matches!(val.0, Repr::Model(_));
    if !is_model && (val.has_model_atom() || matches!(val.0, Repr::IntervalFunction(_))) {
        return false;
    }
    let num_moved = orbit.num_moved;
    let old = parent.slot_slice(slot);
    for id in 0..num_moved {
        out_sig[id] = out_sig[id].wrapping_sub(old[id]);
    }
    let key_info = orbit
        .slot_perm
        .as_ref()
        .and_then(|sp| sp.slot_keys.get(slot).copied())
        .unwrap_or(SlotKeyInfo::Fixed);
    if let Repr::Model(name) = &val.0 {
        let model_id = orbit.lookup_model(name);
        apply_model_slot_delta_sig(orbit, slot, key_info, name.hash, model_id, out_sig);
        return true;
    }
    if matches!(key_info, SlotKeyInfo::Fixed) {
        return true;
    }
    let vh = match &val.0 {
        Repr::Bool(b) => mix_u64(0x1001_u64, u64::from(*b)),
        Repr::Int(n) => mix_u64(0x1002_u64, u64::from(n.cast_unsigned())),
        Repr::String(s) => mix_u64(0x1003_u64, s.hash),
        _ => fixed_subvalue_hash(val),
    };
    apply_fixed_vh_slot_delta_sig(orbit, key_info, vh, out_sig);
    true
}

#[inline]
fn apply_fixed_vh_slot_delta_sig(
    orbit: &OrbitInfo,
    key_info: SlotKeyInfo,
    vh: u64,
    out_sig: &mut [u64; 64],
) {
    match key_info {
        SlotKeyInfo::Fixed => {}
        SlotKeyInfo::Orbit1D { var_tag, key_id } => {
            let k_idx = usize::from(key_id);
            out_sig[k_idx] = out_sig[k_idx].wrapping_add(mix_u64(
                mix_u64(var_tag, mix_u64(0x3002_u64, vh)),
                0x1004_u64,
            ));
        }
        SlotKeyInfo::Orbit2D {
            var_tag,
            key1_id,
            key2_id,
        } => {
            let k1 = usize::from(key1_id);
            let k2 = usize::from(key2_id);
            let kh1 = orbit.init_colors[k1];
            let kh2 = orbit.init_colors[k2];
            out_sig[k1] =
                out_sig[k1].wrapping_add(mix_u64(var_tag, mix_u64(0x3011_u64, mix_u64(kh2, vh))));
            out_sig[k2] =
                out_sig[k2].wrapping_add(mix_u64(var_tag, mix_u64(0x3012_u64, mix_u64(kh1, vh))));
            if key1_id == key2_id {
                out_sig[k1] = out_sig[k1].wrapping_add(mix_u64(var_tag, mix_u64(0x3013_u64, vh)));
            }
        }
    }
}

#[inline]
fn apply_model_slot_delta_sig(
    orbit: &OrbitInfo,
    slot: usize,
    key_info: SlotKeyInfo,
    name_hash: u64,
    model_id: Option<u8>,
    out_sig: &mut [u64; 64],
) {
    let vh = match model_id {
        Some(id) => orbit.init_colors[usize::from(id)],
        None => mix_u64(0x1006_u64, name_hash),
    };
    match key_info {
        SlotKeyInfo::Fixed => {
            if let Some(id) = model_id {
                let ctx_hash = mix_u64(0x51a7_0001_u64, u64::try_from(slot).unwrap_or(0));
                let idx = usize::from(id);
                out_sig[idx] = out_sig[idx].wrapping_add(mix_u64(ctx_hash, 0x1004_u64));
            }
        }
        SlotKeyInfo::Orbit1D { var_tag, key_id } => {
            apply_fixed_vh_slot_delta_sig(orbit, key_info, vh, out_sig);
            if let Some(id) = model_id {
                let k_idx = usize::from(key_id);
                if id == key_id {
                    out_sig[k_idx] = out_sig[k_idx].wrapping_add(mix_u64(var_tag, 0x3005_u64));
                }
                let val_ctx = mix_u64(var_tag, mix_u64(0x3003_u64, orbit.init_colors[k_idx]));
                let v_idx = usize::from(id);
                out_sig[v_idx] = out_sig[v_idx].wrapping_add(mix_u64(val_ctx, 0x1004_u64));
            }
        }
        SlotKeyInfo::Orbit2D {
            var_tag,
            key1_id,
            key2_id,
        } => {
            apply_fixed_vh_slot_delta_sig(orbit, key_info, vh, out_sig);
            if let Some(id) = model_id {
                let kh1 = orbit.init_colors[usize::from(key1_id)];
                let kh2 = orbit.init_colors[usize::from(key2_id)];
                let val_ctx = mix_u64(var_tag, mix_u64(0x3014_u64, mix_u64(kh1, kh2)));
                let v_idx = usize::from(id);
                out_sig[v_idx] = out_sig[v_idx].wrapping_add(mix_u64(val_ctx, 0x1004_u64));
            }
        }
    }
}

pub(super) fn find_single_inserted_elem<'a>(
    old_raw: &[Value],
    new_raw: &'a [Value],
) -> Option<&'a Value> {
    if new_raw.len() != old_raw.len() + 1 {
        return None;
    }
    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut added: Option<&'a Value> = None;
    while i < old_raw.len() {
        if old_raw[i].ptr_eq(&new_raw[j]) {
            i += 1;
            j += 1;
        } else if added.is_none() {
            added = Some(&new_raw[j]);
            j += 1;
        } else {
            return None;
        }
    }
    Some(added.unwrap_or(&new_raw[old_raw.len()]))
}

fn try_apply_grow_set_delta_sig(
    slot: usize,
    old_val: &Value,
    new_val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    out_sig: &mut [u64; 64],
) -> bool {
    let is_fixed = ctx
        .orbit
        .slot_perm
        .as_ref()
        .and_then(|sp| sp.slot_keys.get(slot))
        .is_none_or(|k| matches!(k, SlotKeyInfo::Fixed));
    if !is_fixed {
        return false;
    }
    let (Repr::Set(old_set), Repr::Set(new_set)) = (&old_val.0, &new_val.0) else {
        return false;
    };
    if old_set.elements.canonical_len() != old_set.elements.raw.len()
        || new_set.elements.canonical_len() != new_set.elements.raw.len()
        || old_set.key_range.is_some()
        || new_set.key_range.is_some()
    {
        return false;
    }
    let Some(added) = find_single_inserted_elem(&old_set.elements.raw, &new_set.elements.raw)
    else {
        return false;
    };
    let slot_u64 = u64::try_from(slot).unwrap_or(0);
    let ctx_hash = mix_u64(0x51a7_0001_u64, slot_u64);
    let elem_ctx = mix_u64(ctx_hash, 0x3004_u64);
    let model_delta = mix_u64(elem_ctx, 0x1004_u64);
    sig_walk_set_elem(
        added,
        ctx,
        elem_ctx,
        model_delta,
        NESTING_LIMIT - 1,
        out_sig,
    )
    .is_some()
}

fn try_apply_append_tuple_delta_sig(
    slot: usize,
    old_val: &Value,
    new_val: &Value,
    ctx: &mut SigWalkCtx<'_>,
    out_sig: &mut [u64; 64],
) -> bool {
    let is_fixed = ctx
        .orbit
        .slot_perm
        .as_ref()
        .and_then(|sp| sp.slot_keys.get(slot))
        .is_none_or(|k| matches!(k, SlotKeyInfo::Fixed));
    if !is_fixed {
        return false;
    }
    let (Repr::Tuple(old_tup), Repr::Tuple(new_tup)) = (&old_val.0, &new_val.0) else {
        return false;
    };
    let old_len = old_tup.elements.len();
    if new_tup.elements.len() != old_len + 1 {
        return false;
    }
    if !old_tup
        .elements
        .iter()
        .zip(new_tup.elements.iter())
        .all(|(a, b)| a.ptr_eq(b) || (!a.is_arc_backed() && a.same_representation(b)))
    {
        return false;
    }
    let added = &new_tup.elements[old_len];
    if !added.has_model_atom() && !matches!(added.0, Repr::IntervalFunction(_)) {
        return true;
    }
    let Ok(key_int) = i32::try_from(old_len + 1) else {
        return false;
    };
    let slot_u64 = u64::try_from(slot).unwrap_or(0);
    let ctx_hash = mix_u64(0x51a7_0001_u64, slot_u64);
    let kh = mix_u64(0x1002_u64, u64::from(key_int.cast_unsigned()));
    let elem_ctx = mix_u64(ctx_hash, mix_u64(0x3003_u64, kh));
    sig_walk(added, ctx, elem_ctx, NESTING_LIMIT - 1, out_sig).is_some()
}

pub(super) fn apply_delta_orbit_sig(
    parent: &ParentOrbitSig,
    orbit: &OrbitInfo,
    changed_loader_slots: &[(usize, &Value)],
    packed: Option<PackedSlotIds<'_>>,
    out_sig: &mut [u64; 64],
) -> bool {
    apply_delta_orbit_sig_with_old(parent, orbit, changed_loader_slots, None, packed, out_sig)
}

fn apply_slow_delta_orbit_sig(
    parent: &ParentOrbitSig,
    orbit: &OrbitInfo,
    changed_loader_slots: &[(usize, &Value)],
    old_values: Option<&[Option<&Value>]>,
    packed: Option<PackedSlotIds<'_>>,
    out_sig: &mut [u64; 64],
) -> bool {
    let num_moved = orbit.num_moved;
    let mut delta_sig = [0_u64; 64];
    crate::worker_caches::with(|caches| {
        let mut fixed_cache = caches.sig_fixed_cache.borrow_mut();
        let mut id_cache = caches.slot_sig_id_cache.borrow_mut();
        let mut ctx = SigWalkCtx {
            orbit,
            colors: &orbit.init_colors,
            fixed_cache: &mut fixed_cache,
        };
        for (idx, &(slot, val)) in changed_loader_slots.iter().enumerate() {
            if matches!(val.0, Repr::Model(_))
                || (!val.has_model_atom() && !matches!(val.0, Repr::IntervalFunction(_)))
            {
                continue;
            }
            if let Some(old_val) = old_values.and_then(|olds| olds.get(idx).copied().flatten())
                && (try_apply_grow_set_delta_sig(slot, old_val, val, &mut ctx, out_sig)
                    || try_apply_append_tuple_delta_sig(slot, old_val, val, &mut ctx, out_sig))
            {
                continue;
            }
            let packed_slot =
                packed.and_then(|p| p.ids.get(slot).copied().map(|id| (p.packer_id, id)));
            if !compute_slot_sig_packed_cached(
                slot,
                val,
                packed_slot,
                &mut ctx,
                &mut id_cache,
                &mut delta_sig,
            ) {
                return false;
            }
            let old = parent.slot_slice(slot);
            for id in 0..num_moved {
                out_sig[id] = out_sig[id]
                    .wrapping_sub(old[id])
                    .wrapping_add(delta_sig[id]);
            }
        }
        true
    })
}

pub(super) fn apply_delta_orbit_sig_with_old(
    parent: &ParentOrbitSig,
    orbit: &OrbitInfo,
    changed_loader_slots: &[(usize, &Value)],
    old_values: Option<&[Option<&Value>]>,
    packed: Option<PackedSlotIds<'_>>,
    out_sig: &mut [u64; 64],
) -> bool {
    let num_moved = orbit.num_moved;
    if parent.group_id != orbit.group_id || parent.num_moved != num_moved {
        return false;
    }
    out_sig[..num_moved].copy_from_slice(&parent.parent_sig[..num_moved]);
    if changed_loader_slots.is_empty() {
        return true;
    }
    let mut need_slow = false;
    for &(slot, val) in changed_loader_slots {
        if slot >= parent.num_slots {
            return false;
        }
        if !try_apply_scalar_or_fixed_delta_sig(parent, orbit, slot, val, out_sig) {
            need_slow = true;
        }
    }
    if !need_slow {
        return true;
    }
    apply_slow_delta_orbit_sig(
        parent,
        orbit,
        changed_loader_slots,
        old_values,
        packed,
        out_sig,
    )
}

pub(super) fn compute_orbit_signatures_cached(
    ordered_values: &[&Value],
    orbit: &OrbitInfo,
    cache: &mut SlotSigCache,
    sig: &mut [u64; 64],
) -> bool {
    let num_moved = orbit.num_moved;
    crate::worker_caches::with(|caches| {
        let mut fixed_cache = caches.sig_fixed_cache.borrow_mut();
        let mut ctx = SigWalkCtx {
            orbit,
            colors: &orbit.init_colors,
            fixed_cache: &mut fixed_cache,
        };
        if num_moved > SLOT_SIG_CACHE_MAX_MOVED {
            sig[..num_moved].fill(0);
            return compute_orbit_signatures(ordered_values, &mut ctx, sig);
        }
        cache.prepare(orbit.group_id, ordered_values.len());
        sig[..num_moved].fill(0);
        let mut slot_sig = [0_u64; 64];
        for (slot, &val) in ordered_values.iter().enumerate() {
            if let Some(cached) = cache.lookup(slot, val) {
                for id in 0..num_moved {
                    sig[id] = sig[id].wrapping_add(cached[id]);
                }
                continue;
            }
            if !compute_slot_orbit_signature(slot, val, &mut ctx, &mut slot_sig) {
                return false;
            }
            cache.store(slot, val, &slot_sig, num_moved);
            for id in 0..num_moved {
                sig[id] = sig[id].wrapping_add(slot_sig[id]);
            }
        }
        true
    })
}

fn compute_orbit_signatures(
    ordered_values: &[&Value],
    ctx: &mut SigWalkCtx<'_>,
    sig: &mut [u64; 64],
) -> bool {
    for (slot, &val) in ordered_values.iter().enumerate() {
        if !accum_slot_orbit_signature(slot, val, ctx, sig) {
            return false;
        }
    }
    true
}

fn sig_walk(
    value: &Value,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    let inner_depth = depth.checked_sub(1)?;
    match &value.0 {
        Repr::Bool(b) => Some((mix_u64(0x1001_u64, u64::from(*b)), false)),
        Repr::Int(n) => Some((mix_u64(0x1002_u64, u64::from(n.cast_unsigned())), false)),
        Repr::String(s) => Some((mix_u64(0x1003_u64, s.hash), false)),
        Repr::Model(name) => {
            if let Some(id) = ctx.orbit.lookup_model(name) {
                let idx = usize::from(id);
                sig[idx] = sig[idx].wrapping_add(mix_u64(ctx_hash, 0x1004_u64));
                Some((ctx.colors[idx], true))
            } else {
                Some((mix_u64(0x1006_u64, name.hash), false))
            }
        }
        Repr::Interval(_) => Some((fixed_subvalue_hash(value), false)),
        Repr::IntervalFunction(_) => None,
        _ => sig_walk_compound(value, ctx, ctx_hash, inner_depth, sig),
    }
}

fn sig_walk_compound(
    value: &Value,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    inner_depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    if !value.has_model_atom()
        || (!ctx.fixed_cache.is_empty()
            && lookup_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value))
    {
        return Some((fixed_subvalue_hash(value), false));
    }
    match &value.0 {
        Repr::Tuple(t) => sig_walk_tuple(value, &t.elements, ctx, ctx_hash, inner_depth, sig),
        Repr::Record(entries) => sig_walk_record(value, entries, ctx, ctx_hash, inner_depth, sig),
        Repr::Function(entries) => {
            sig_walk_function(value, entries, ctx, ctx_hash, inner_depth, sig)
        }
        Repr::Set(set) => sig_walk_set(value, set, ctx, ctx_hash, inner_depth, sig),
        _ => None,
    }
}

fn inv_hash_compound(
    value: &Value,
    ctx: &mut SigWalkCtx<'_>,
    inner_depth: usize,
) -> Option<(u64, bool)> {
    if !value.has_model_atom()
        || (!ctx.fixed_cache.is_empty()
            && lookup_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value))
    {
        return Some((fixed_subvalue_hash(value), false));
    }
    let (h, has_moved) = match &value.0 {
        Repr::Tuple(t) => {
            let mut sum = 0_u64;
            let mut moved = false;
            for (idx, elem) in t.elements.iter().enumerate() {
                let key_int = i32::try_from(idx + 1).ok()?;
                let kh = mix_u64(0x1002_u64, u64::from(key_int.cast_unsigned()));
                let (vh, em) = inv_hash_and_moved(elem, ctx, inner_depth)?;
                moved |= em;
                sum = sum.wrapping_add(mix_u64(kh, vh));
            }
            (mix_u64(0x2003_u64, sum), moved)
        }
        Repr::Record(entries) => {
            let mut sum = 0_u64;
            let mut moved = false;
            for (&kh_raw, v) in entries.domain.key_hashes.iter().zip(entries.values.iter()) {
                let kh = mix_u64(0x1003_u64, kh_raw);
                let (vh, vm) = inv_hash_and_moved(v, ctx, inner_depth)?;
                moved |= vm;
                sum = sum.wrapping_add(mix_u64(kh, vh));
            }
            (mix_u64(0x2003_u64, sum), moved)
        }
        Repr::Function(entries) => {
            let mut sum = 0_u64;
            let mut moved = false;
            for (k, v) in entries.domain.keys.iter().zip(entries.values.iter()) {
                let (kh, km) = inv_hash_and_moved(k, ctx, inner_depth)?;
                let (vh, vm) = inv_hash_and_moved(v, ctx, inner_depth)?;
                moved |= km | vm;
                sum = sum.wrapping_add(mix_u64(kh, vh));
            }
            (mix_u64(0x2003_u64, sum), moved)
        }
        Repr::Set(set) => inv_hash_set(set, ctx, inner_depth)?,
        _ => return None,
    };
    if !has_moved {
        store_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value);
        return Some((fixed_subvalue_hash(value), false));
    }
    Some((h, true))
}

fn inv_hash_set(
    set: &SetData,
    ctx: &mut SigWalkCtx<'_>,
    inner_depth: usize,
) -> Option<(u64, bool)> {
    let mut sum = 0_u64;
    let mut moved = false;
    if set.elements.has_no_dups() {
        for elem in &set.elements.raw {
            let (eh, em) = inv_hash_and_moved(elem, ctx, inner_depth)?;
            moved |= em;
            sum = sum.wrapping_add(eh);
        }
    } else if let Some(canon) = set.elements.canonical_order_cow() {
        for &idx in canon.as_ref() {
            let (eh, em) = inv_hash_and_moved(&set.elements.raw[idx], ctx, inner_depth)?;
            moved |= em;
            sum = sum.wrapping_add(eh);
        }
    }
    Some((mix_u64(0x2004_u64, sum), moved))
}

fn inv_hash_and_moved(
    value: &Value,
    ctx: &mut SigWalkCtx<'_>,
    depth: usize,
) -> Option<(u64, bool)> {
    let inner_depth = depth.checked_sub(1)?;
    match &value.0 {
        Repr::Bool(b) => Some((mix_u64(0x1001_u64, u64::from(*b)), false)),
        Repr::Int(n) => Some((mix_u64(0x1002_u64, u64::from(n.cast_unsigned())), false)),
        Repr::String(s) => Some((mix_u64(0x1003_u64, s.hash), false)),
        Repr::Model(name) => {
            if let Some(id) = ctx.orbit.lookup_model(name) {
                Some((ctx.colors[usize::from(id)], true))
            } else {
                Some((mix_u64(0x1006_u64, name.hash), false))
            }
        }
        Repr::Interval(_) => Some((fixed_subvalue_hash(value), false)),
        Repr::IntervalFunction(_) => None,
        _ => inv_hash_compound(value, ctx, inner_depth),
    }
}

fn sig_walk_tuple(
    value: &Value,
    elements: &[Value],
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    let mut sum = 0_u64;
    let mut any_moved = false;
    let mut elem_moved = [false; INLINE_ENTRY_CAP];
    for (idx, elem) in elements.iter().enumerate() {
        let key_int = i32::try_from(idx + 1).ok()?;
        let kh = mix_u64(0x1002_u64, u64::from(key_int.cast_unsigned()));
        let (vh, em) = inv_hash_and_moved(elem, ctx, depth)?;
        any_moved |= em;
        if idx < INLINE_ENTRY_CAP {
            elem_moved[idx] = em;
        }
        sum = sum.wrapping_add(mix_u64(kh, vh));
    }
    if !any_moved {
        store_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value);
        return Some((fixed_subvalue_hash(value), false));
    }
    let map_inv = mix_u64(0x2003_u64, sum);
    let map_ctx = mix_u64(ctx_hash, map_inv);
    for (idx, elem) in elements.iter().enumerate() {
        if idx < INLINE_ENTRY_CAP && !elem_moved[idx] {
            continue;
        }
        let key_int = i32::try_from(idx + 1).ok()?;
        let kh = mix_u64(0x1002_u64, u64::from(key_int.cast_unsigned()));
        let elem_ctx = mix_u64(map_ctx, mix_u64(0x3003_u64, kh));
        sig_walk(elem, ctx, elem_ctx, depth, sig)?;
    }
    Some((map_inv, true))
}

fn sig_walk_record_compound_fields(
    entries: &MapData,
    non_fixed_mask: u64,
    ctx: &mut SigWalkCtx<'_>,
    map_ctx: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<()> {
    for (idx, (&kh_raw, v)) in entries
        .domain
        .key_hashes
        .iter()
        .zip(entries.values.iter())
        .enumerate()
    {
        if idx < 64 && (non_fixed_mask & (1_u64 << idx)) == 0 {
            continue;
        }
        let kh = mix_u64(0x1003_u64, kh_raw);
        let val_ctx = mix_u64(map_ctx, mix_u64(0x3003_u64, kh));
        sig_walk(v, ctx, val_ctx, depth, sig)?;
    }
    Some(())
}

fn sig_walk_record(
    value: &Value,
    entries: &MapData,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    let mut direct_leaves = [(0_u64, 0_u8); 8];
    let mut n_direct = 0_usize;
    let mut has_compound = false;
    let mut non_fixed_mask = 0_u64;
    let mut sum = 0_u64;
    for (idx, (&kh_raw, v)) in entries
        .domain
        .key_hashes
        .iter()
        .zip(entries.values.iter())
        .enumerate()
    {
        let kh = mix_u64(0x1003_u64, kh_raw);
        let (vh, leaf) = sig_scalar_or_inv(v, ctx, depth)?;
        match leaf {
            ScalarLeaf::Moved(id) => {
                if idx < 64 {
                    non_fixed_mask |= 1_u64 << idx;
                }
                if n_direct < direct_leaves.len() {
                    direct_leaves[n_direct] = (kh, id);
                    n_direct += 1;
                } else {
                    has_compound = true;
                }
            }
            ScalarLeaf::Fixed => {}
            ScalarLeaf::Compound => {
                if idx < 64 {
                    non_fixed_mask |= 1_u64 << idx;
                }
                has_compound = true;
            }
        }
        sum = sum.wrapping_add(mix_u64(kh, vh));
    }
    if !has_compound && n_direct == 0 {
        store_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value);
        return Some((fixed_subvalue_hash(value), false));
    }
    let map_inv = mix_u64(0x2003_u64, sum);
    let map_ctx = mix_u64(ctx_hash, map_inv);
    if has_compound {
        sig_walk_record_compound_fields(entries, non_fixed_mask, ctx, map_ctx, depth, sig)?;
    } else {
        for &(kh, id) in &direct_leaves[..n_direct] {
            let idx = usize::from(id);
            let val_ctx = mix_u64(map_ctx, mix_u64(0x3003_u64, kh));
            sig[idx] = sig[idx].wrapping_add(mix_u64(val_ctx, 0x1004_u64));
        }
    }
    Some((map_inv, true))
}

fn sig_walk_function_entries(
    entries: &MapData,
    saved: Option<&[(u64, u64, bool, bool)]>,
    ctx: &mut SigWalkCtx<'_>,
    map_ctx: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<()> {
    for (idx, (k, v)) in entries
        .domain
        .keys
        .iter()
        .zip(entries.values.iter())
        .enumerate()
    {
        let (kh, vh, k_moved, v_moved) = if let Some(buf) = saved {
            buf[idx]
        } else {
            let (kh, km) = inv_hash_and_moved(k, ctx, depth)?;
            let (vh, vm) = inv_hash_and_moved(v, ctx, depth)?;
            (kh, vh, km, vm)
        };
        if k_moved {
            sig_walk(
                k,
                ctx,
                mix_u64(map_ctx, mix_u64(0x3002_u64, vh)),
                depth,
                sig,
            )?;
        }
        if v_moved {
            sig_walk(
                v,
                ctx,
                mix_u64(map_ctx, mix_u64(0x3003_u64, kh)),
                depth,
                sig,
            )?;
        }
    }
    Some(())
}

fn apply_direct_function_sigs(
    direct_keys: &[(u64, u8)],
    direct_vals: &[(u64, u8)],
    map_ctx: u64,
    sig: &mut [u64; 64],
) {
    for &(vh, id) in direct_keys {
        let idx = usize::from(id);
        sig[idx] = sig[idx].wrapping_add(mix_u64(
            mix_u64(map_ctx, mix_u64(0x3002_u64, vh)),
            0x1004_u64,
        ));
    }
    for &(kh, id) in direct_vals {
        let idx = usize::from(id);
        sig[idx] = sig[idx].wrapping_add(mix_u64(
            mix_u64(map_ctx, mix_u64(0x3003_u64, kh)),
            0x1004_u64,
        ));
    }
}

fn sig_walk_function(
    value: &Value,
    entries: &MapData,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    let mut direct_keys = [(0_u64, 0_u8); 8];
    let mut direct_vals = [(0_u64, 0_u8); 8];
    let mut saved = [(0_u64, 0_u64, false, false); INLINE_ENTRY_CAP];
    let mut key_count = 0_usize;
    let mut val_count = 0_usize;
    let mut need_second_pass = false;
    let mut sum = 0_u64;
    for (idx, (k, v)) in entries
        .domain
        .keys
        .iter()
        .zip(entries.values.iter())
        .enumerate()
    {
        let (kh, k_leaf) = sig_scalar_or_inv(k, ctx, depth)?;
        let (vh, v_leaf) = sig_scalar_or_inv(v, ctx, depth)?;
        sum = sum.wrapping_add(mix_u64(kh, vh));
        if idx < INLINE_ENTRY_CAP {
            saved[idx] = (
                kh,
                vh,
                !matches!(k_leaf, ScalarLeaf::Fixed),
                !matches!(v_leaf, ScalarLeaf::Fixed),
            );
        }
        match k_leaf {
            ScalarLeaf::Moved(id) if key_count < direct_keys.len() => {
                direct_keys[key_count] = (vh, id);
                key_count += 1;
            }
            ScalarLeaf::Fixed => {}
            _ => need_second_pass = true,
        }
        match v_leaf {
            ScalarLeaf::Moved(id) if val_count < direct_vals.len() => {
                direct_vals[val_count] = (kh, id);
                val_count += 1;
            }
            ScalarLeaf::Fixed => {}
            _ => need_second_pass = true,
        }
    }
    if !need_second_pass && key_count == 0 && val_count == 0 {
        store_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value);
        return Some((fixed_subvalue_hash(value), false));
    }
    let map_inv = mix_u64(0x2003_u64, sum);
    let map_ctx = mix_u64(ctx_hash, map_inv);
    if need_second_pass {
        let slice =
            (entries.values.len() <= INLINE_ENTRY_CAP).then_some(&saved[..entries.values.len()]);
        sig_walk_function_entries(entries, slice, ctx, map_ctx, depth, sig)?;
    } else {
        apply_direct_function_sigs(
            &direct_keys[..key_count],
            &direct_vals[..val_count],
            map_ctx,
            sig,
        );
    }
    Some((map_inv, true))
}

enum ScalarLeaf {
    Moved(u8),
    Fixed,
    Compound,
}

#[inline]
fn sig_scalar_or_inv(
    value: &Value,
    ctx: &mut SigWalkCtx<'_>,
    depth: usize,
) -> Option<(u64, ScalarLeaf)> {
    match &value.0 {
        Repr::Bool(b) => Some((mix_u64(0x1001_u64, u64::from(*b)), ScalarLeaf::Fixed)),
        Repr::Int(n) => Some((
            mix_u64(0x1002_u64, u64::from(n.cast_unsigned())),
            ScalarLeaf::Fixed,
        )),
        Repr::String(s) => Some((mix_u64(0x1003_u64, s.hash), ScalarLeaf::Fixed)),
        Repr::Model(name) => {
            if let Some(id) = ctx.orbit.lookup_model(name) {
                Some((ctx.colors[usize::from(id)], ScalarLeaf::Moved(id)))
            } else {
                Some((mix_u64(0x1006_u64, name.hash), ScalarLeaf::Fixed))
            }
        }
        Repr::Interval(_) => Some((fixed_subvalue_hash(value), ScalarLeaf::Fixed)),
        _ => {
            let (h, has_moved) = inv_hash_and_moved(value, ctx, depth)?;
            let leaf = if has_moved {
                ScalarLeaf::Compound
            } else {
                ScalarLeaf::Fixed
            };
            Some((h, leaf))
        }
    }
}

#[inline]
fn sig_walk_set_elem(
    elem: &Value,
    ctx: &mut SigWalkCtx<'_>,
    elem_ctx: u64,
    model_delta: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    if let Repr::Model(name) = &elem.0 {
        depth.checked_sub(1)?;
        return Some(if let Some(id) = ctx.orbit.lookup_model(name) {
            let idx = usize::from(id);
            sig[idx] = sig[idx].wrapping_add(model_delta);
            (ctx.colors[idx], true)
        } else {
            (mix_u64(0x1006_u64, name.hash), false)
        });
    }
    sig_walk(elem, ctx, elem_ctx, depth, sig)
}

fn sig_walk_set(
    value: &Value,
    set: &SetData,
    ctx: &mut SigWalkCtx<'_>,
    ctx_hash: u64,
    depth: usize,
    sig: &mut [u64; 64],
) -> Option<(u64, bool)> {
    let elem_ctx = mix_u64(ctx_hash, 0x3004_u64);
    let model_delta = mix_u64(elem_ctx, 0x1004_u64);
    let mut sum = 0_u64;
    let mut any_moved = false;
    if set.elements.has_no_dups() {
        for elem in &set.elements.raw {
            let (eh, em) = sig_walk_set_elem(elem, ctx, elem_ctx, model_delta, depth, sig)?;
            any_moved |= em;
            sum = sum.wrapping_add(eh);
        }
    } else if let Some(canon) = set.elements.canonical_order_cow() {
        for &idx in canon.as_ref() {
            let (eh, em) = sig_walk_set_elem(
                &set.elements.raw[idx],
                ctx,
                elem_ctx,
                model_delta,
                depth,
                sig,
            )?;
            any_moved |= em;
            sum = sum.wrapping_add(eh);
        }
    }
    if !any_moved {
        store_sig_fixed_in(ctx.fixed_cache, ctx.orbit.group_id, value);
        return Some((fixed_subvalue_hash(value), false));
    }
    Some((mix_u64(0x2004_u64, sum), true))
}

#[inline]
fn compare_perm_sig_vs_best(
    sig: &[u64; 64],
    best_sig: &[u64; 64],
    cand_inv: &[u8],
    num_moved: usize,
) -> Ordering {
    for b in 0..num_moved {
        let c = sig[usize::from(cand_inv[b])];
        let m = best_sig[b];
        if c != m {
            return c.cmp(&m);
        }
    }
    Ordering::Equal
}

#[inline]
fn next_lex_perm(slice: &mut [u8]) -> bool {
    let n = slice.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 2;
    while slice[i] >= slice[i + 1] {
        if i == 0 {
            slice.reverse();
            return false;
        }
        i -= 1;
    }
    let mut j = n - 1;
    while slice[j] <= slice[i] {
        j -= 1;
    }
    slice.swap(i, j);
    slice[i + 1..].reverse();
    true
}

fn find_tie_runs(sig: &[u64; 64], sorted: &[u8], out: &mut [(usize, usize); 4]) -> usize {
    let k = sorted.len();
    let mut n_runs = 0_usize;
    let mut i = 0_usize;
    while i < k {
        let s = sig[usize::from(sorted[i])];
        let mut end = i + 1;
        while end < k && sig[usize::from(sorted[end])] == s {
            end += 1;
        }
        if end - i >= 2 {
            out[n_runs] = (i, end);
            n_runs += 1;
        }
        i = end;
    }
    n_runs
}

fn prune_tie_runs_by_stabilizer(
    ordered_values: &[&Value],
    orbit: &OrbitInfo,
    sorted: &[u8],
    runs: &mut [(usize, usize); 4],
    n_runs: &mut usize,
    member_class: &mut [u8; 64],
) -> bool {
    let mut out_runs = 0_usize;
    let mut has_partial = false;
    let mut next_class = 0_u8;
    for r_idx in 0..*n_runs {
        let (lo, hi) = runs[r_idx];
        let run = &sorted[lo..hi];
        let mut reps = [0_u8; 8];
        let mut rep_classes = [0_u8; 8];
        let mut num_classes = 0_usize;
        for &m in run {
            let mut found = None;
            for c in 0..num_classes {
                if is_swap_automorphism(ordered_values, reps[c], m, orbit) {
                    found = Some(rep_classes[c]);
                    break;
                }
            }
            if let Some(cls) = found {
                member_class[usize::from(m)] = cls;
            } else {
                let cls = next_class;
                next_class = next_class.wrapping_add(1);
                reps[num_classes] = m;
                rep_classes[num_classes] = cls;
                member_class[usize::from(m)] = cls;
                num_classes += 1;
            }
        }
        if num_classes <= 1 {
            continue;
        }
        if num_classes < run.len() {
            has_partial = true;
        }
        runs[out_runs] = (lo, hi);
        out_runs += 1;
    }
    *n_runs = out_runs;
    has_partial
}

#[inline]
fn is_canonical_coset_rep(sorted: &[u8], runs: &[(usize, usize)], member_class: &[u8; 64]) -> bool {
    for &(lo, hi) in runs {
        let mut last = [0_u8; 64];
        for &m in &sorted[lo..hi] {
            let c = usize::from(member_class[usize::from(m)]);
            if m < last[c] {
                return false;
            }
            last[c] = m;
        }
    }
    true
}

fn expand_survivors_with_tie_runs(
    sorted: &mut [u8],
    runs: &[(usize, usize)],
    member_class: Option<&[u8; 64]>,
    radix: usize,
    survivors: &mut Vec<usize>,
) {
    let prev_len = survivors.len();
    if member_class.is_none() && runs.len() == 1 && runs[0] == (0, sorted.len()) {
        survivors.reserve(prev_len * (radix - 1));
        for c in &mut survivors[..prev_len] {
            *c *= radix;
        }
        for rank in 1..radix {
            for idx in 0..prev_len {
                let base = survivors[idx];
                survivors.push(base + rank);
            }
        }
        return;
    }
    let mut first = true;
    for _ in 0..radix {
        let accept = member_class.is_none_or(|cls| is_canonical_coset_rep(sorted, runs, cls));
        if accept {
            let rank = super::group::lehmer_rank(sorted);
            if first {
                for c in &mut survivors[..prev_len] {
                    *c = *c * radix + rank;
                }
                first = false;
            } else {
                for idx in 0..prev_len {
                    let base = (survivors[idx] / radix) * radix;
                    survivors.push(base + rank);
                }
            }
        }
        let mut advanced = false;
        for &(lo, hi) in runs.iter().rev() {
            if next_lex_perm(&mut sorted[lo..hi]) {
                advanced = true;
                break;
            }
        }
        if !advanced {
            break;
        }
    }
}

#[inline]
fn sort_orbit_members_by_sig(sig: &[u64; 64], members: &[u8], sorted: &mut [u8]) {
    let k = members.len();
    sorted[..k].copy_from_slice(members);
    for i in 1..k {
        let mut j = i;
        while j > 0 && sig[usize::from(sorted[j])] < sig[usize::from(sorted[j - 1])] {
            sorted.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn try_filter_direct_product(
    ordered_values: &[&Value],
    sig: &[u64; 64],
    dp: &super::group::DirectProductLookup,
    orbit: &OrbitInfo,
    survivors: &mut Vec<usize>,
) -> bool {
    let mut single_combined = 0_usize;
    let mut multi = false;
    let mut sorted = [0_u8; 8];
    let mut runs = [(0_usize, 0_usize); 4];
    let mut member_class = [0_u8; 64];
    for (members, &radix) in dp.orbit_members.iter().zip(dp.orbit_radices.iter()) {
        let k = members.len();
        sort_orbit_members_by_sig(sig, members, &mut sorted);
        let mut n_runs = find_tie_runs(sig, &sorted[..k], &mut runs);
        let worth_stabilizer = n_runs > 1 || multi || (n_runs == 1 && runs[0].1 - runs[0].0 >= 3);
        let has_partial = n_runs > 0
            && worth_stabilizer
            && prune_tie_runs_by_stabilizer(
                ordered_values,
                orbit,
                &sorted[..k],
                &mut runs,
                &mut n_runs,
                &mut member_class,
            );
        if n_runs == 0 {
            let rank = super::group::lehmer_rank(&sorted[..k]);
            if multi {
                for c in survivors.iter_mut() {
                    *c = *c * radix + rank;
                }
            } else {
                single_combined = single_combined * radix + rank;
            }
        } else {
            if !multi {
                survivors.clear();
                survivors.push(single_combined);
                multi = true;
            }
            expand_survivors_with_tie_runs(
                &mut sorted[..k],
                &runs[..n_runs],
                has_partial.then_some(&member_class),
                radix,
                survivors,
            );
        }
    }
    if multi {
        for c in survivors.iter_mut() {
            *c = usize::from(dp.rank_to_perm[*c]);
        }
    } else {
        survivors.clear();
        survivors.push(usize::from(dp.rank_to_perm[single_combined]));
    }
    true
}

pub(super) fn filter_all_by_signatures(
    ordered_values: &[&Value],
    sig: &[u64; 64],
    orbit: &OrbitInfo,
    survivors: &mut Vec<usize>,
) {
    if let Some(dp) = &orbit.direct_product
        && try_filter_direct_product(ordered_values, sig, dp, orbit, survivors)
    {
        return;
    }
    let num_moved = orbit.num_moved;
    let mut best_sig = [0_u64; 64];
    let inv0 = orbit.inv_perm_table(0);
    for b in 0..num_moved {
        best_sig[b] = sig[usize::from(inv0[b])];
    }
    survivors.clear();
    survivors.push(0);
    for perm_idx in 1..orbit.num_perms {
        let cand_inv = orbit.inv_perm_table(perm_idx);
        match compare_perm_sig_vs_best(sig, &best_sig, cand_inv, num_moved) {
            Ordering::Less => {
                for b in 0..num_moved {
                    best_sig[b] = sig[usize::from(cand_inv[b])];
                }
                survivors.clear();
                survivors.push(perm_idx);
            }
            Ordering::Equal => survivors.push(perm_idx),
            Ordering::Greater => {}
        }
    }
}
