//! Bounded worker-local verdict cache for pure compiled action predicates,
//! keyed by projected `(cur_slots, next_slots)` with exact `same_representation`
//! verification.

use diodor_values::Value;

const VERDICT_CACHE_SETS: usize = 8192;
const VERDICT_CACHE_MASK: usize = VERDICT_CACHE_SETS - 1;
const ADAPT_VERDICT_SIZE: usize = 64;
const ADAPT_VERDICT_MASK: usize = ADAPT_VERDICT_SIZE - 1;
const ADAPT_SAMPLE_PROBES: u32 = 64;
pub(super) const MAX_VERDICT_SLOTS: usize = 32;

struct VerdictEntry {
    prog_id: u64,
    hash: u64,
    verdict: bool,
    slots: Vec<Value>,
}

/// Bounded 2-way set-associative per-worker verdict cache for compiled action
/// predicates, with per-program adaptive hit-rate gating.
pub(crate) struct ActionVerdictCache {
    sets: Vec<[Option<VerdictEntry>; 2]>,
    adapt: [(u64, u32, u32); ADAPT_VERDICT_SIZE],
}

impl ActionVerdictCache {
    pub(crate) const fn new() -> Self {
        Self {
            sets: Vec::new(),
            adapt: [(0, 0, 0); ADAPT_VERDICT_SIZE],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.sets.clear();
        self.adapt.fill((0, 0, 0));
    }

    #[inline]
    pub(super) fn is_disabled(&self, prog_id: u64) -> bool {
        let slot = adapt_slot(prog_id);
        let (id, probes, hits) = self.adapt[slot];
        id == prog_id && probes >= ADAPT_SAMPLE_PROBES && hits.saturating_mul(4) < probes
    }

    #[inline]
    pub(super) fn record_probe(&mut self, prog_id: u64, hit: bool) {
        let slot = adapt_slot(prog_id);
        let entry = &mut self.adapt[slot];
        if entry.0 != prog_id {
            *entry = (prog_id, 1, u32::from(hit));
        } else if entry.1 < ADAPT_SAMPLE_PROBES {
            entry.1 += 1;
            entry.2 += u32::from(hit);
        }
    }

    #[inline]
    pub(super) fn lookup(&self, prog_id: u64, hash: u64, key: &[Option<&Value>]) -> Option<bool> {
        if self.sets.is_empty() {
            return None;
        }
        let set_idx = verdict_set_idx(hash);
        for entry in self.sets[set_idx].iter().flatten() {
            if entry.prog_id == prog_id
                && entry.hash == hash
                && entry.slots.len() == key.len()
                && entry.slots.iter().zip(key.iter()).all(|(cached, cur)| {
                    cur.is_some_and(|v| cached.ptr_eq(v) || cached.same_representation(v))
                })
            {
                return Some(entry.verdict);
            }
        }
        None
    }

    #[inline]
    pub(super) fn store(&mut self, prog_id: u64, hash: u64, key: &[Option<&Value>], verdict: bool) {
        if self.sets.is_empty() {
            self.sets.resize_with(VERDICT_CACHE_SETS, || [None, None]);
        }
        let set_idx = verdict_set_idx(hash);
        let pair = &mut self.sets[set_idx];
        let mut reused = pair[1].take();
        pair[1] = pair[0].take();
        if let Some(entry) = &mut reused {
            entry.prog_id = prog_id;
            entry.hash = hash;
            entry.verdict = verdict;
            entry.slots.clear();
            for v in key.iter().flatten() {
                entry.slots.push((*v).clone());
            }
            pair[0] = reused;
        } else {
            let mut slots = Vec::with_capacity(key.len());
            for v in key.iter().flatten() {
                slots.push((*v).clone());
            }
            pair[0] = Some(VerdictEntry {
                prog_id,
                hash,
                verdict,
                slots,
            });
        }
    }
}

#[inline]
fn adapt_slot(prog_id: u64) -> usize {
    let mixed = prog_id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
    usize::try_from(mixed).unwrap_or(0) & ADAPT_VERDICT_MASK
}

#[inline]
fn verdict_set_idx(hash: u64) -> usize {
    let mask = u64::try_from(VERDICT_CACHE_MASK).unwrap_or(0);
    usize::try_from(hash & mask).unwrap_or(0)
}

#[inline]
const fn mix_word(acc: u64, word: u64) -> u64 {
    let mut x = acc ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 27)
}

/// Collect projected `(cur_slots, next_slots)` from borrowed [`super::exec::SlotView`]s
/// into `out` and compute a fast hash seeded by `prog_id`.
#[inline]
pub(super) fn collect_projected_slots_view<'a>(
    prog_id: u64,
    read_mask: u64,
    primed_read_mask: u64,
    cur_slots: super::exec::SlotView<'a>,
    next_slots: super::exec::SlotView<'a>,
    out: &mut [Option<&'a Value>; MAX_VERDICT_SLOTS],
) -> Option<(usize, u64)> {
    let mut len = 0_usize;
    let mut hash = mix_word(0x243f_6a88_85a3_08d3, prog_id);
    let mut mask = read_mask;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).ok()?;
        mask &= mask - 1;
        let val = cur_slots.get(slot)?;
        *out.get_mut(len)? = Some(val);
        len += 1;
        hash = mix_word(hash, diodor_values::fast_hash_value(val));
    }
    let mut pmask = primed_read_mask;
    while pmask != 0 {
        let slot = usize::try_from(pmask.trailing_zeros()).ok()?;
        pmask &= pmask - 1;
        let val = next_slots.get(slot)?;
        *out.get_mut(len)? = Some(val);
        len += 1;
        hash = mix_word(hash, diodor_values::fast_hash_value(val));
    }
    Some((len, hash))
}
