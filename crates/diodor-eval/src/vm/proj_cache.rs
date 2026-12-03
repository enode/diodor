//! Worker-local state-projection memoization, value interning, and compact
//! projection-keyed verdict cache for action properties.
//!
//! Pure state-level projection operators (such as `INSTANCE ... WITH`
//! refinement mappings like `LogicalFileContent`) are evaluated at most once
//! per distinct concrete input slice, interned to compact `u64` IDs, and used
//! alongside direct slot IDs and `UNCHANGED`-only equality bits to memoize
//! action-property verdicts without caching errors or side effects.

use diodor_values::{Kind, Native, Value};

use super::exec::SlotView;
use super::ir::VmProgram;
use super::value::VmScratch;
use super::verdict_cache::{MAX_VERDICT_SLOTS, collect_projected_slots_view};
use super::{VmMode, eval_value_view_in};

/// Maximum number of `u64` projection words in a compact verdict key.
pub const MAX_PROJ_KEY_WORDS: usize = 12;

const INTERNER_CAP: usize = 16384;
const INTERNER_SLOTS: usize = 32768;
const INTERNER_MASK: usize = INTERNER_SLOTS - 1;

const PROJ_MEMO_SETS: usize = 4096;
const PROJ_MEMO_MASK: usize = PROJ_MEMO_SETS - 1;

const PROJ_VERDICT_SETS: usize = 16384;
const PROJ_VERDICT_MASK: usize = PROJ_VERDICT_SETS - 1;

const ADAPT_SIZE: usize = 64;
const ADAPT_MASK: usize = ADAPT_SIZE - 1;
const ADAPT_SAMPLE_PROBES: u32 = 512;
const PARENT_FAST_SLOTS: usize = 8;

const INLINE_INT_TAG: u64 = 1_u64 << 62;
const INLINE_BOOL_TAG: u64 = 2_u64 << 62;

/// Compiled state-projection descriptor for a single action property.
#[derive(Debug)]
pub struct ActionPropProjection {
    /// Stable property identity `(plan_id, prop_idx)` mixed into a single key.
    pub prop_key: u64,
    /// Pure unprimed state-level projection operators `(op_key, prog)` read on `from`.
    pub computed_unprimed: Box<[(u64, VmProgram)]>,
    /// Pure unprimed state-level projection operators `(op_key, prog)` read on `next`.
    pub computed_primed: Box<[(u64, VmProgram)]>,
    /// Bitmask of concrete `from` slots read directly outside `UNCHANGED`.
    pub direct_unprimed_mask: u64,
    /// Bitmask of concrete `next` slots read directly outside `UNCHANGED`.
    pub direct_primed_mask: u64,
    /// Bitmask of concrete slots read only via `UNCHANGED` (1 bit each).
    pub unchanged_only_mask: u64,
    /// Optional pure concrete subscript mask for `[A]_v` when `v` is concrete.
    pub subscript_read_mask: Option<u64>,
}

/// Compact `Copy` key token returned on a projection verdict cache miss.
#[derive(Clone, Copy, Debug)]
pub struct ProjVerdictToken {
    epoch: u64,
    prop_key: u64,
    unchanged_bits: u64,
    subscript_unchanged: bool,
    len: u8,
    words: [u64; MAX_PROJ_KEY_WORDS],
    hash: u64,
}

/// Outcome of probing the projection verdict cache for an edge.
#[derive(Clone, Copy, Debug)]
pub enum ProjProbe {
    /// Cached verdict hit (guaranteed error-free and effect-free).
    Hit(bool),
    /// Cache miss with a ready-to-store key token.
    Miss(ProjVerdictToken),
    /// Projection evaluation deopted or encountered non-cacheable state.
    Bypass,
}

struct ValueInterner {
    epoch: u64,
    slots: Vec<Option<(u64, u32)>>,
    values: Vec<Value>,
}

impl ValueInterner {
    const fn new() -> Self {
        Self {
            epoch: 1,
            slots: Vec::new(),
            values: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.slots.clear();
        self.values.clear();
    }

    #[inline]
    fn intern(&mut self, val: &Value) -> u64 {
        if let Some(n) = val.as_int() {
            return INLINE_INT_TAG | u64::from(n.cast_unsigned());
        }
        if let Some(b) = val.as_bool() {
            return INLINE_BOOL_TAG | u64::from(b);
        }
        if self.slots.is_empty() {
            self.slots.resize(INTERNER_SLOTS, None);
        }
        let h = diodor_values::fast_hash_value(val);
        let mut idx = usize::try_from(h).unwrap_or(0) & INTERNER_MASK;
        while let Some((sh, id)) = self.slots[idx] {
            if sh == h {
                let cached = &self.values[usize::try_from(id).unwrap_or(0)];
                if cached.ptr_eq(val) || cached.same_representation(val) {
                    return u64::from(id) + 1;
                }
            }
            idx = (idx + 1) & INTERNER_MASK;
        }
        if self.values.len() >= INTERNER_CAP {
            self.epoch = self.epoch.wrapping_add(1).max(1);
            self.values.clear();
            self.slots.fill(None);
            idx = usize::try_from(h).unwrap_or(0) & INTERNER_MASK;
        }
        let id = u32::try_from(self.values.len()).unwrap_or(0);
        self.values.push(val.clone());
        self.slots[idx] = Some((h, id));
        u64::from(id) + 1
    }
}

struct ProjMemoEntry {
    epoch: u64,
    op_key: u64,
    hash: u64,
    result_id: u64,
    inputs: Vec<Value>,
}

struct ProjVerdictEntry {
    epoch: u64,
    prop_key: u64,
    unchanged_bits: u64,
    subscript_unchanged: bool,
    len: u8,
    words: [u64; MAX_PROJ_KEY_WORDS],
    hash: u64,
    verdict: bool,
}

/// Consolidated worker-local projection interner, state-projection memo, and
/// projection-keyed action-property verdict cache.
pub(crate) struct ActionProjCache {
    interner: ValueInterner,
    parent_epoch: u64,
    parent_interner_epoch: u64,
    parent_ops: [(u64, u64); PARENT_FAST_SLOTS],
    parent_ops_len: usize,
    parent_slot_mask: u64,
    parent_slot_ids: [u64; 64],
    target_epoch: u64,
    target_interner_epoch: u64,
    target_ops: [(u64, u64); PARENT_FAST_SLOTS],
    target_ops_len: usize,
    target_slot_mask: u64,
    target_slot_ids: [u64; 64],
    unchanged_epoch: u64,
    unchanged_checked_mask: u64,
    unchanged_valid_mask: u64,
    unchanged_bits_cache: u64,
    proj_memo: Vec<[Option<ProjMemoEntry>; 2]>,
    verdicts: Vec<[Option<ProjVerdictEntry>; 2]>,
    adapt: [(u64, u32, u32); ADAPT_SIZE],
}

impl ActionProjCache {
    pub(crate) const fn new() -> Self {
        Self {
            interner: ValueInterner::new(),
            parent_epoch: 0,
            parent_interner_epoch: 0,
            parent_ops: [(0, 0); PARENT_FAST_SLOTS],
            parent_ops_len: 0,
            parent_slot_mask: 0,
            parent_slot_ids: [0; 64],
            target_epoch: 0,
            target_interner_epoch: 0,
            target_ops: [(0, 0); PARENT_FAST_SLOTS],
            target_ops_len: 0,
            target_slot_mask: 0,
            target_slot_ids: [0; 64],
            unchanged_epoch: 0,
            unchanged_checked_mask: 0,
            unchanged_valid_mask: 0,
            unchanged_bits_cache: 0,
            proj_memo: Vec::new(),
            verdicts: Vec::new(),
            adapt: [(0, 0, 0); ADAPT_SIZE],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.interner.clear();
        self.parent_epoch = 0;
        self.parent_interner_epoch = 0;
        self.parent_ops_len = 0;
        self.parent_slot_mask = 0;
        self.target_epoch = 0;
        self.target_interner_epoch = 0;
        self.target_ops_len = 0;
        self.target_slot_mask = 0;
        self.unchanged_epoch = 0;
        self.unchanged_checked_mask = 0;
        self.unchanged_valid_mask = 0;
        self.unchanged_bits_cache = 0;
        self.proj_memo.clear();
        self.verdicts.clear();
        self.adapt.fill((0, 0, 0));
    }

    #[inline]
    fn is_disabled(&self, prop_key: u64) -> bool {
        let (id, probes, hits) = self.adapt[adapt_slot(prop_key)];
        id == prop_key && probes >= ADAPT_SAMPLE_PROBES && hits.saturating_mul(16) < probes
    }

    #[inline]
    fn record_probe(&mut self, prop_key: u64, hit: bool) {
        let entry = &mut self.adapt[adapt_slot(prop_key)];
        if entry.0 != prop_key {
            *entry = (prop_key, 1, u32::from(hit));
        } else if entry.1 < ADAPT_SAMPLE_PROBES {
            entry.1 += 1;
            entry.2 += u32::from(hit);
        }
    }

    fn lookup_proj_memo(&self, op_key: u64, hash: u64, key: &[Option<&Value>]) -> Option<u64> {
        if self.proj_memo.is_empty() {
            return None;
        }
        let epoch = self.interner.epoch;
        let set_idx = usize::try_from(hash).unwrap_or(0) & PROJ_MEMO_MASK;
        for entry in self.proj_memo[set_idx].iter().flatten() {
            if entry.epoch == epoch
                && entry.op_key == op_key
                && entry.hash == hash
                && entry.inputs.len() == key.len()
                && entry.inputs.iter().zip(key.iter()).all(|(cached, cur)| {
                    cur.is_some_and(|v| cached.ptr_eq(v) || cached.same_representation(v))
                })
            {
                return Some(entry.result_id);
            }
        }
        None
    }

    fn store_proj_memo(&mut self, op_key: u64, hash: u64, key: &[Option<&Value>], result_id: u64) {
        if self.proj_memo.is_empty() {
            self.proj_memo.resize_with(PROJ_MEMO_SETS, || [None, None]);
        }
        let epoch = self.interner.epoch;
        let set_idx = usize::try_from(hash).unwrap_or(0) & PROJ_MEMO_MASK;
        let pair = &mut self.proj_memo[set_idx];
        let mut reused = pair[1].take();
        pair[1] = pair[0].take();
        if let Some(entry) = &mut reused {
            entry.epoch = epoch;
            entry.op_key = op_key;
            entry.hash = hash;
            entry.result_id = result_id;
            entry.inputs.clear();
            for v in key.iter().flatten() {
                entry.inputs.push((*v).clone());
            }
            pair[0] = reused;
        } else {
            let mut inputs = Vec::with_capacity(key.len());
            for v in key.iter().flatten() {
                inputs.push((*v).clone());
            }
            pair[0] = Some(ProjMemoEntry {
                epoch,
                op_key,
                hash,
                result_id,
                inputs,
            });
        }
    }

    fn eval_proj_op(
        &mut self,
        op_key: u64,
        prog: &VmProgram,
        slots: SlotView<'_>,
        native: Native<'_>,
        mode: VmMode,
        scratch: &mut VmScratch,
    ) -> Option<u64> {
        let mut key_buf: [Option<&Value>; MAX_VERDICT_SLOTS] = [None; MAX_VERDICT_SLOTS];
        let (len, hash) =
            collect_projected_slots_view(op_key, prog.read_mask, 0, slots, slots, &mut key_buf)?;
        let key = &key_buf[..len];
        if let Some(id) = self.lookup_proj_memo(op_key, hash, key) {
            return Some(id);
        }
        let val = eval_value_view_in(prog, slots, None, native, mode, scratch)?;
        let id = self.interner.intern(&val);
        self.store_proj_memo(op_key, hash, key, id);
        Some(id)
    }

    fn lookup_verdict(&self, tok: &ProjVerdictToken) -> Option<bool> {
        if self.verdicts.is_empty() {
            return None;
        }
        let set_idx = usize::try_from(tok.hash).unwrap_or(0) & PROJ_VERDICT_MASK;
        let len = usize::from(tok.len);
        for entry in self.verdicts[set_idx].iter().flatten() {
            if entry.epoch == tok.epoch
                && entry.prop_key == tok.prop_key
                && entry.hash == tok.hash
                && entry.unchanged_bits == tok.unchanged_bits
                && entry.subscript_unchanged == tok.subscript_unchanged
                && entry.len == tok.len
                && entry.words[..len] == tok.words[..len]
            {
                return Some(entry.verdict);
            }
        }
        None
    }

    pub(super) fn store_verdict(&mut self, tok: ProjVerdictToken, verdict: bool) {
        if tok.epoch != self.interner.epoch {
            return;
        }
        if self.verdicts.is_empty() {
            self.verdicts
                .resize_with(PROJ_VERDICT_SETS, || [None, None]);
        }
        let set_idx = usize::try_from(tok.hash).unwrap_or(0) & PROJ_VERDICT_MASK;
        let pair = &mut self.verdicts[set_idx];
        pair[1] = pair[0].take();
        pair[0] = Some(ProjVerdictEntry {
            epoch: tok.epoch,
            prop_key: tok.prop_key,
            unchanged_bits: tok.unchanged_bits,
            subscript_unchanged: tok.subscript_unchanged,
            len: tok.len,
            words: tok.words,
            hash: tok.hash,
            verdict,
        });
    }

    fn eval_epoch_proj_op(
        &mut self,
        (is_target, state_epoch, op_key): (bool, u64, u64),
        prog: &VmProgram,
        slots: SlotView<'_>,
        (native, mode): (Native<'_>, VmMode),
        scratch: &mut VmScratch,
    ) -> Option<u64> {
        let cur_ie = self.interner.epoch;
        if state_epoch != 0 {
            let (cached_ep, cached_ie, ops, len) = if is_target {
                (
                    self.target_epoch,
                    self.target_interner_epoch,
                    &self.target_ops,
                    self.target_ops_len,
                )
            } else {
                (
                    self.parent_epoch,
                    self.parent_interner_epoch,
                    &self.parent_ops,
                    self.parent_ops_len,
                )
            };
            if cached_ep == state_epoch && cached_ie == cur_ie {
                for &(k, id) in &ops[..len] {
                    if k == op_key {
                        return Some(id);
                    }
                }
            }
        }
        let id = self.eval_proj_op(op_key, prog, slots, native, mode, scratch)?;
        if state_epoch != 0 {
            self.sync_epoch_slot_cache(is_target, state_epoch);
            let (ops, len) = if is_target {
                (&mut self.target_ops, &mut self.target_ops_len)
            } else {
                (&mut self.parent_ops, &mut self.parent_ops_len)
            };
            if *len < PARENT_FAST_SLOTS {
                ops[*len] = (op_key, id);
                *len += 1;
            }
        }
        Some(id)
    }

    pub(super) fn probe(
        &mut self,
        proj: &ActionPropProjection,
        (from_slots, next_slots): (SlotView<'_>, SlotView<'_>),
        stutter_info: Option<(bool, u64)>,
        (native, mode): (Native<'_>, VmMode),
        scratch: &mut VmScratch,
    ) -> ProjProbe {
        if mode == VmMode::On && self.is_disabled(proj.prop_key) {
            return ProjProbe::Bypass;
        }
        let Some(tok) = self.build_probe_token(
            proj,
            (from_slots, next_slots),
            stutter_info,
            (native, mode),
            scratch,
        ) else {
            return ProjProbe::Bypass;
        };
        if let Some(verdict) = self.lookup_verdict(&tok) {
            if mode == VmMode::On {
                self.record_probe(proj.prop_key, true);
            }
            return ProjProbe::Hit(verdict);
        }
        if mode == VmMode::On {
            self.record_probe(proj.prop_key, false);
        }
        ProjProbe::Miss(tok)
    }

    fn build_probe_token(
        &mut self,
        proj: &ActionPropProjection,
        (from_slots, next_slots): (SlotView<'_>, SlotView<'_>),
        stutter_info: Option<(bool, u64)>,
        (native, mode): (Native<'_>, VmMode),
        scratch: &mut VmScratch,
    ) -> Option<ProjVerdictToken> {
        let parent_epoch = scratch.parent_memo.current_epoch();
        let target_epoch = scratch.target_memo.current_epoch();
        let combined_unchanged_mask =
            proj.unchanged_only_mask | proj.subscript_read_mask.unwrap_or(0);
        let unchanged_all = self.compute_unchanged_bits_cached(
            target_epoch,
            combined_unchanged_mask,
            from_slots,
            next_slots,
            stutter_info,
            native,
        )?;
        let unchanged_bits = unchanged_all & proj.unchanged_only_mask;
        let subscript_unchanged = proj
            .subscript_read_mask
            .is_some_and(|mask| (unchanged_all & mask) == mask);
        let start_epoch = self.interner.epoch;
        let mut words = [0_u64; MAX_PROJ_KEY_WORDS];
        let mut len = 0_usize;
        if !self.fill_computed_words(
            (false, parent_epoch),
            &proj.computed_unprimed,
            from_slots,
            (native, mode, scratch),
            (&mut words, &mut len),
        ) || !self.fill_computed_words(
            (true, target_epoch),
            &proj.computed_primed,
            next_slots,
            (native, mode, scratch),
            (&mut words, &mut len),
        ) {
            return None;
        }
        if !self.intern_mask_slots_cached(
            false,
            parent_epoch,
            proj.direct_unprimed_mask,
            from_slots,
            &mut words,
            &mut len,
        ) || !self.intern_mask_slots_cached(
            true,
            target_epoch,
            proj.direct_primed_mask,
            next_slots,
            &mut words,
            &mut len,
        ) || self.interner.epoch != start_epoch
        {
            return None;
        }
        Some(finalize_probe_token(
            start_epoch,
            proj.prop_key,
            unchanged_bits,
            subscript_unchanged,
            words,
            len,
        ))
    }

    fn fill_computed_words(
        &mut self,
        (is_target, state_epoch): (bool, u64),
        ops: &[(u64, VmProgram)],
        slots: SlotView<'_>,
        (native, mode, scratch): (Native<'_>, VmMode, &mut VmScratch),
        (words, len): (&mut [u64; MAX_PROJ_KEY_WORDS], &mut usize),
    ) -> bool {
        for (op_key, prog) in ops {
            let Some(id) = self.eval_epoch_proj_op(
                (is_target, state_epoch, *op_key),
                prog,
                slots,
                (native, mode),
                scratch,
            ) else {
                return false;
            };
            words[*len] = id;
            *len += 1;
        }
        true
    }

    const fn sync_epoch_slot_cache(&mut self, is_target: bool, state_epoch: u64) {
        if state_epoch == 0 {
            return;
        }
        let cur_ie = self.interner.epoch;
        let (ep, ie, ops_len, slot_mask) = if is_target {
            (
                &mut self.target_epoch,
                &mut self.target_interner_epoch,
                &mut self.target_ops_len,
                &mut self.target_slot_mask,
            )
        } else {
            (
                &mut self.parent_epoch,
                &mut self.parent_interner_epoch,
                &mut self.parent_ops_len,
                &mut self.parent_slot_mask,
            )
        };
        if *ep != state_epoch || *ie != cur_ie {
            *ep = state_epoch;
            *ie = cur_ie;
            *ops_len = 0;
            *slot_mask = 0;
        }
    }

    fn intern_slot_cached(
        &mut self,
        is_target: bool,
        state_epoch: u64,
        slot: usize,
        slots: SlotView<'_>,
    ) -> Option<u64> {
        let bit = 1_u64 << slot;
        if state_epoch != 0 && slot < 64 {
            let cached_mask = if is_target {
                self.target_slot_mask
            } else {
                self.parent_slot_mask
            };
            if (cached_mask & bit) != 0 {
                return Some(if is_target {
                    self.target_slot_ids[slot]
                } else {
                    self.parent_slot_ids[slot]
                });
            }
        }
        let val = slots.get(slot)?;
        let id = self.interner.intern(val);
        if state_epoch != 0 && slot < 64 {
            let ie = if is_target {
                self.target_interner_epoch
            } else {
                self.parent_interner_epoch
            };
            if ie == self.interner.epoch {
                if is_target {
                    self.target_slot_ids[slot] = id;
                    self.target_slot_mask |= bit;
                } else {
                    self.parent_slot_ids[slot] = id;
                    self.parent_slot_mask |= bit;
                }
            }
        }
        Some(id)
    }

    fn compute_unchanged_bits_cached(
        &mut self,
        target_epoch: u64,
        mask: u64,
        from_slots: SlotView<'_>,
        next_slots: SlotView<'_>,
        stutter_info: Option<(bool, u64)>,
        native: Native<'_>,
    ) -> Option<u64> {
        if mask == 0 {
            return Some(0);
        }
        if target_epoch == 0 {
            return compute_unchanged_bits(mask, from_slots, next_slots, stutter_info, native);
        }
        if self.unchanged_epoch != target_epoch {
            self.unchanged_epoch = target_epoch;
            self.unchanged_checked_mask = 0;
            self.unchanged_valid_mask = 0;
            self.unchanged_bits_cache = 0;
        }
        let missing = mask & !self.unchanged_checked_mask;
        if missing != 0 {
            let mut m = missing;
            while m != 0 {
                let slot = usize::try_from(m.trailing_zeros()).ok()?;
                let bit = 1_u64 << slot;
                m &= m - 1;
                self.unchanged_checked_mask |= bit;
                if let Some(bits) =
                    compute_unchanged_bits(bit, from_slots, next_slots, stutter_info, native)
                {
                    self.unchanged_valid_mask |= bit;
                    self.unchanged_bits_cache |= bits;
                }
            }
        }
        if (self.unchanged_valid_mask & mask) != mask {
            return None;
        }
        Some(self.unchanged_bits_cache & mask)
    }

    fn intern_mask_slots_cached(
        &mut self,
        is_target: bool,
        state_epoch: u64,
        mut mask: u64,
        slots: SlotView<'_>,
        words: &mut [u64; MAX_PROJ_KEY_WORDS],
        len: &mut usize,
    ) -> bool {
        if mask == 0 {
            return true;
        }
        self.sync_epoch_slot_cache(is_target, state_epoch);
        while mask != 0 {
            let slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
            mask &= mask - 1;
            if *len >= MAX_PROJ_KEY_WORDS {
                return false;
            }
            let Some(id) = self.intern_slot_cached(is_target, state_epoch, slot, slots) else {
                return false;
            };
            words[*len] = id;
            *len += 1;
        }
        true
    }
}

fn finalize_probe_token(
    epoch: u64,
    prop_key: u64,
    unchanged_bits: u64,
    subscript_unchanged: bool,
    words: [u64; MAX_PROJ_KEY_WORDS],
    len: usize,
) -> ProjVerdictToken {
    let mut hash = mix_word(0x243f_6a88_85a3_08d3, prop_key);
    hash = mix_word(hash, unchanged_bits);
    hash = mix_word(hash, u64::from(subscript_unchanged));
    for &w in &words[..len] {
        hash = mix_word(hash, w);
    }
    ProjVerdictToken {
        epoch,
        prop_key,
        unchanged_bits,
        subscript_unchanged,
        len: u8::try_from(len).unwrap_or(0),
        words,
        hash,
    }
}

#[inline]
fn adapt_slot(key: u64) -> usize {
    let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
    usize::try_from(mixed).unwrap_or(0) & ADAPT_MASK
}

#[inline]
const fn mix_word(acc: u64, word: u64) -> u64 {
    let mut x = acc ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

#[inline]
fn is_self_eq_safe(val: &Value) -> bool {
    match val.kind() {
        Kind::Bool | Kind::Int | Kind::String | Kind::Model => true,
        Kind::Tuple => val
            .as_seq_slice()
            .is_some_and(|es| es.len() <= 8 && es.iter().all(is_self_eq_safe)),
        Kind::Function => val.as_seq_slice().map_or_else(
            || {
                val.entries().is_ok_and(|entries| {
                    entries.len() <= 8
                        && entries
                            .into_iter()
                            .all(|(k, v)| is_self_eq_safe(&k) && is_self_eq_safe(v))
                })
            },
            |es| es.len() <= 8 && es.iter().all(is_self_eq_safe),
        ),
        Kind::Record => val.entries().is_ok_and(|entries| {
            entries.len() <= 8 && entries.into_iter().all(|(_, v)| is_self_eq_safe(v))
        }),
        Kind::Set => false,
    }
}

fn compute_unchanged_bits(
    mut mask: u64,
    from_slots: SlotView<'_>,
    next_slots: SlotView<'_>,
    stutter_info: Option<(bool, u64)>,
    native: Native<'_>,
) -> Option<u64> {
    let mut bits = 0_u64;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).ok()?;
        let bit = 1_u64 << slot;
        mask &= mask - 1;
        let from_v = from_slots.get(slot)?;
        let next_v = next_slots.get(slot)?;
        let changed = stutter_info.map_or_else(
            || !from_v.same_representation(next_v),
            |(exact, cm)| !exact && (cm & bit) != 0,
        );
        if !changed {
            if !is_self_eq_safe(from_v) {
                return None;
            }
            bits |= bit;
        } else if native.eq(next_v, from_v).ok()? {
            bits |= bit;
        }
    }
    Some(bits)
}
