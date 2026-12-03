use std::sync::atomic::AtomicU64;

pub(super) const FP_SHARDS: usize = 256;
pub(super) const FP_SHARD_MASK: u128 = 255;
const FP128_L1_SETS: usize = 4096;
const FP128_L1_MASK: usize = FP128_L1_SETS - 1;

pub(super) static NEXT_FP128_SEARCH_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Fp128L1Set([u128; 4]);

#[inline]
fn l1_index(fp: u128) -> usize {
    let lo = u64::try_from(fp & u128::from(u64::MAX)).unwrap_or(0);
    let hi = u64::try_from(fp >> 64).unwrap_or(0);
    let mask_u64 = u64::try_from(FP128_L1_MASK).unwrap_or(0);
    usize::try_from((lo ^ (hi >> 6)) & mask_u64).unwrap_or(0)
}

/// Lock-free per-worker 2-way L1 cache (`4096 x 2` = 128 KiB) of already-seen
/// normalized 128-bit fingerprints, scoped to a single search ID.
pub(crate) struct WorkerFp128Cache {
    search_id: u64,
    sets: Vec<Fp128L1Set>,
}

impl WorkerFp128Cache {
    pub(crate) const fn new() -> Self {
        Self {
            search_id: 0,
            sets: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.search_id = 0;
        self.sets.clear();
    }

    pub(super) fn prepare(&mut self, search_id: u64) {
        if self.sets.is_empty() {
            self.sets.resize(FP128_L1_SETS, Fp128L1Set::default());
            self.search_id = search_id;
        } else if self.search_id != search_id {
            self.sets.fill(Fp128L1Set::default());
            self.search_id = search_id;
        }
    }

    #[inline]
    pub(super) fn probe_or_insert(&mut self, fp: u128, insert: impl FnOnce(u128) -> bool) -> bool {
        debug_assert_eq!(
            self.sets.len(),
            FP128_L1_SETS,
            "L1 cache must be prepared before probing"
        );
        debug_assert_ne!(fp, 0, "normalized fp128 must be non-zero");
        let idx = l1_index(fp);
        let set = &mut self.sets[idx].0;
        if set[0] == fp || set[1] == fp || set[2] == fp || set[3] == fp {
            return false;
        }
        let is_new = insert(fp);
        set[3] = set[2];
        set[2] = set[1];
        set[1] = set[0];
        set[0] = fp;
        is_new
    }

    #[cfg(test)]
    pub(super) fn contains(&self, fp: u128) -> bool {
        let set = &self.sets[l1_index(fp)].0;
        set[0] == fp || set[1] == fp || set[2] == fp || set[3] == fp
    }

    #[cfg(test)]
    pub(super) fn record(&mut self, fp: u128) {
        let set = &mut self.sets[l1_index(fp)].0;
        set[3] = set[2];
        set[2] = set[1];
        set[1] = set[0];
        set[0] = fp;
    }
}

const FP_SWAR_ONES: u64 = 0x0101_0101_0101_0101;
const FP_SWAR_HIGHS: u64 = 0x8080_8080_8080_8080;

#[inline]
fn fp_ctrl_byte(fp: u128) -> u8 {
    u8::try_from((fp >> 72) & 0x7f).unwrap_or(0) | 0x80
}

#[inline]
fn fp_ctrl_match(ctrl: u64, needle: u8) -> u64 {
    let eq = ctrl ^ (u64::from(needle) * FP_SWAR_ONES);
    eq.wrapping_sub(FP_SWAR_ONES) & !eq & FP_SWAR_HIGHS
}

#[inline]
const fn fp_ctrl_empty(ctrl: u64) -> u64 {
    !ctrl & FP_SWAR_HIGHS
}

#[inline]
fn set_fp_ctrl(ctrls: &mut [[u64; 2]], g: usize, lane: usize, byte: u8) {
    debug_assert!(g < ctrls.len(), "fp128 ctrl group index out of bounds");
    debug_assert!(lane < 16, "fp128 ctrl lane must be < 16");
    debug_assert_ne!(byte & 0x80, 0, "occupied fp128 ctrl byte must set high bit");
    let word = lane >> 3;
    let shift = (lane & 7) << 3;
    let slot = &mut ctrls[g][word];
    *slot = (*slot & !(0xff_u64 << shift)) | (u64::from(byte) << shift);
}

#[inline]
fn first_empty_lane(c0: u64, c1: u64) -> Option<usize> {
    let e0 = fp_ctrl_empty(c0);
    if e0 != 0 {
        let lane = usize::try_from(e0.trailing_zeros() >> 3).unwrap_or(0);
        debug_assert!(lane < 8, "first_empty_lane lower word lane must be < 8");
        return Some(lane);
    }
    let e1 = fp_ctrl_empty(c1);
    if e1 != 0 {
        let lane = usize::try_from(e1.trailing_zeros() >> 3).unwrap_or(0) + 8;
        debug_assert!(lane < 16, "first_empty_lane upper word lane must be < 16");
        return Some(lane);
    }
    None
}

#[inline]
fn group_contains_fp(slots: &[u128], base: usize, ctrl: [u64; 2], needle: u8, fp: u128) -> bool {
    let mut h0 = fp_ctrl_match(ctrl[0], needle);
    while h0 != 0 {
        let lane = usize::try_from(h0.trailing_zeros() >> 3).unwrap_or(0);
        h0 &= h0 - 1;
        if slots[base + lane] == fp {
            return true;
        }
    }
    let mut h1 = fp_ctrl_match(ctrl[1], needle);
    while h1 != 0 {
        let lane = usize::try_from(h1.trailing_zeros() >> 3).unwrap_or(0) + 8;
        h1 &= h1 - 1;
        if slots[base + lane] == fp {
            return true;
        }
    }
    false
}

#[derive(Default)]
pub(super) struct Fp128Shard {
    ctrls: Vec<[u64; 2]>,
    slots: Vec<u128>,
    pub(super) len: usize,
    group_mask: usize,
}

impl Fp128Shard {
    #[inline]
    pub(super) const fn normalize(fp: u128) -> u128 {
        let mut norm = fp;
        if norm.trailing_zeros() >= 64 {
            norm |= 1;
        }
        if (norm >> 64) == 0 {
            norm |= 1_u128 << 64;
        }
        norm
    }

    #[inline]
    fn group_index(fp: u128, group_mask: usize) -> usize {
        let lo = u64::try_from(fp & u128::from(u64::MAX)).unwrap_or(0);
        let mask_u64 = u64::try_from(group_mask).unwrap_or(u64::MAX);
        usize::try_from(lo & mask_u64).unwrap_or(0)
    }

    #[inline]
    pub(super) fn contains_normalized(&self, fp: u128) -> bool {
        if self.ctrls.is_empty() {
            return false;
        }
        debug_assert!(
            self.ctrls.len().is_power_of_two(),
            "fp128 shard ctrl groups must be a power of two"
        );
        debug_assert_eq!(
            self.group_mask,
            self.ctrls.len() - 1,
            "fp128 shard group_mask must equal ctrls.len() - 1"
        );
        debug_assert_eq!(
            self.slots.len(),
            self.ctrls.len() << 4,
            "fp128 shard slots length must equal 16 * ctrls.len()"
        );
        let needle = fp_ctrl_byte(fp);
        let mut g = Self::group_index(fp, self.group_mask);
        for _ in 0..self.ctrls.len() {
            let ctrl = self.ctrls[g];
            if group_contains_fp(&self.slots, g << 4, ctrl, needle, fp) {
                return true;
            }
            if (fp_ctrl_empty(ctrl[0]) | fp_ctrl_empty(ctrl[1])) != 0 {
                return false;
            }
            g = (g + 1) & self.group_mask;
        }
        false
    }

    pub(super) fn grow_to(&mut self, new_cap: usize) {
        debug_assert!(
            new_cap.is_power_of_two(),
            "fp128 shard cap must be a power of two"
        );
        let prev_len = self.len;
        let groups = (new_cap >> 4).max(4);
        let cap = groups << 4;
        let old_ctrls = std::mem::replace(&mut self.ctrls, vec![[0, 0]; groups]);
        let old_slots = std::mem::replace(&mut self.slots, vec![0_u128; cap]);
        self.group_mask = groups - 1;
        self.len = 0;
        for (og, &[c0, c1]) in old_ctrls.iter().enumerate() {
            let base = og << 4;
            let mut occ0 = c0 & FP_SWAR_HIGHS;
            while occ0 != 0 {
                let lane = usize::try_from(occ0.trailing_zeros() >> 3).unwrap_or(0);
                occ0 &= occ0 - 1;
                self.insert_unique_normalized(old_slots[base + lane]);
            }
            let mut occ1 = c1 & FP_SWAR_HIGHS;
            while occ1 != 0 {
                let lane = usize::try_from(occ1.trailing_zeros() >> 3).unwrap_or(0) + 8;
                occ1 &= occ1 - 1;
                self.insert_unique_normalized(old_slots[base + lane]);
            }
        }
        debug_assert_eq!(
            self.len, prev_len,
            "grow_to must preserve all shard entries"
        );
        debug_assert_eq!(
            self.slots.len(),
            self.ctrls.len() << 4,
            "fp128 shard slots length must equal 16 * ctrls.len() after grow"
        );
    }

    pub(super) fn reserve_for(&mut self, additional: usize) {
        let needed = self.len + additional;
        if !self.slots.is_empty() && needed * 8 <= self.slots.len() * 7 {
            return;
        }
        let mut new_cap = self.slots.len().max(64);
        // bound: power-of-two capacity doubles at most 64 times.
        while needed * 8 > new_cap * 7 {
            new_cap *= 2;
        }
        self.grow_to(new_cap);
    }

    #[inline]
    pub(super) fn insert_unique_normalized(&mut self, fp: u128) {
        debug_assert!(
            !self.ctrls.is_empty() && self.len < self.slots.len(),
            "insert_unique_normalized requires allocated shard with free capacity"
        );
        let needle = fp_ctrl_byte(fp);
        let mut g = Self::group_index(fp, self.group_mask);
        for _ in 0..self.ctrls.len() {
            let [c0, c1] = self.ctrls[g];
            if let Some(lane) = first_empty_lane(c0, c1) {
                self.slots[(g << 4) + lane] = fp;
                set_fp_ctrl(&mut self.ctrls, g, lane, needle);
                self.len += 1;
                return;
            }
            g = (g + 1) & self.group_mask;
        }
        debug_assert!(false, "insert_unique_normalized found no empty slot");
    }

    #[inline]
    pub(super) fn insert_unique_resizing(&mut self, fp: u128) {
        if self.ctrls.is_empty() || (self.len + 1) * 8 > self.slots.len() * 7 {
            self.grow_to((self.slots.len() * 2).max(64));
        }
        self.insert_unique_normalized(fp);
    }

    pub(super) fn merge_disjoint_from(&mut self, other: &mut Self) {
        if other.len == 0 {
            return;
        }
        let expected_len = self.len + other.len;
        self.reserve_for(other.len);
        for (og, &[c0, c1]) in other.ctrls.iter().enumerate() {
            let base = og << 4;
            let mut occ0 = c0 & FP_SWAR_HIGHS;
            while occ0 != 0 {
                let lane = usize::try_from(occ0.trailing_zeros() >> 3).unwrap_or(0);
                occ0 &= occ0 - 1;
                self.insert_unique_normalized(other.slots[base + lane]);
            }
            let mut occ1 = c1 & FP_SWAR_HIGHS;
            while occ1 != 0 {
                let lane = usize::try_from(occ1.trailing_zeros() >> 3).unwrap_or(0) + 8;
                occ1 &= occ1 - 1;
                self.insert_unique_normalized(other.slots[base + lane]);
            }
        }
        if other.slots.len() > 1024 && other.len * 8 < other.slots.len() {
            other.ctrls = Vec::new();
            other.slots = Vec::new();
            other.group_mask = 0;
        } else {
            other.ctrls.fill([0, 0]);
        }
        other.len = 0;
        debug_assert_eq!(self.len, expected_len, "merge_disjoint_from count mismatch");
    }

    #[inline]
    pub(super) fn insert_normalized(&mut self, fp: u128) -> bool {
        if self.ctrls.is_empty() || (self.len + 1) * 8 > self.slots.len() * 7 {
            self.grow_to((self.slots.len() * 2).max(64));
        }
        let needle = fp_ctrl_byte(fp);
        let mut g = Self::group_index(fp, self.group_mask);
        for _ in 0..self.ctrls.len() {
            let ctrl = self.ctrls[g];
            let base = g << 4;
            if group_contains_fp(&self.slots, base, ctrl, needle, fp) {
                return false;
            }
            if let Some(lane) = first_empty_lane(ctrl[0], ctrl[1]) {
                self.slots[base + lane] = fp;
                set_fp_ctrl(&mut self.ctrls, g, lane, needle);
                self.len += 1;
                return true;
            }
            g = (g + 1) & self.group_mask;
        }
        false
    }
}
