use diodor_values::{Value, fast_hash_value, repr_hash_value};

pub(super) const PACK_PTR_CACHE_MIN_SIZE: usize = 4096;
pub(super) const PACK_PTR_CACHE_MAX_SIZE: usize = 16384;

pub(crate) struct PackPtrEntry {
    pub(super) packer_id: u64,
    pub(super) slot: u16,
    pub(super) id: u32,
    pub(super) value: Value,
}

#[inline]
pub(super) fn pack_ptr_cache_idx(addr: usize, slot_u16: u16, mask: usize) -> usize {
    let ptr_u64 = u64::try_from(addr).unwrap_or(0);
    let mix = (ptr_u64 >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(slot_u16);
    let mask_u64 = u64::try_from(mask).unwrap_or(0);
    usize::try_from((mix ^ (mix >> 32)) & mask_u64).unwrap_or(0)
}

#[cold]
pub(super) fn grow_pack_ptr_cache(table: &mut Vec<Option<PackPtrEntry>>) {
    debug_assert!(
        table.len().is_power_of_two(),
        "pack_ptr_cache length must be a power of two"
    );
    let new_len = (table.len() * 4).min(PACK_PTR_CACHE_MAX_SIZE);
    debug_assert!(
        new_len.is_power_of_two() && new_len >= table.len(),
        "grown pack_ptr_cache length must be a power of two >= old length"
    );
    let mask = new_len - 1;
    let mut next = Vec::new();
    next.resize_with(new_len, || None);
    for entry in table.drain(..).flatten() {
        if let Some(addr) = entry.value.arc_ptr_addr() {
            let idx = pack_ptr_cache_idx(addr, entry.slot, mask);
            next[idx] = Some(entry);
        }
    }
    *table = next;
}

#[inline]
pub(super) fn lookup_slot_u32_with_table_or_hash(
    packer_id: u64,
    slot: usize,
    dict: &SlotDict,
    val: &Value,
    hash_opt: Option<u64>,
    table: &mut Vec<Option<PackPtrEntry>>,
) -> Result<u32, Option<u64>> {
    if let Some(id) = dict.lookup_small(val) {
        return Ok(id);
    }
    if let Some(addr) = val.arc_ptr_addr()
        && let Ok(slot_u16) = u16::try_from(slot)
    {
        return lookup_slot_u32_arc(packer_id, slot_u16, addr, dict, val, hash_opt, table);
    }
    let ext_hash = hash_opt.unwrap_or_else(|| value_hash(val));
    let table_hash = if dict.uses_repr_hash {
        repr_hash_value(val)
    } else {
        ext_hash
    };
    dict.lookup_id_hashed(val, table_hash).ok_or(Some(ext_hash))
}

#[inline]
pub(super) fn lookup_slot_u32_arc(
    packer_id: u64,
    slot_u16: u16,
    addr: usize,
    dict: &SlotDict,
    val: &Value,
    hash_opt: Option<u64>,
    table: &mut Vec<Option<PackPtrEntry>>,
) -> Result<u32, Option<u64>> {
    if !table.is_empty() {
        let idx = pack_ptr_cache_idx(addr, slot_u16, table.len() - 1);
        if let Some(Some(entry)) = table.get(idx)
            && entry.packer_id == packer_id
            && entry.slot == slot_u16
            && entry.value.ptr_eq(val)
        {
            return Ok(entry.id);
        }
    }
    let ext_hash = hash_opt.unwrap_or_else(|| value_hash(val));
    let table_hash = if dict.uses_repr_hash {
        repr_hash_value(val)
    } else {
        ext_hash
    };
    let Some(id) = dict.lookup_id_hashed(val, table_hash) else {
        return Err(Some(ext_hash));
    };
    if val.shared_arc_ptr_addr().is_some() {
        if table.is_empty() {
            table.resize_with(PACK_PTR_CACHE_MIN_SIZE, || None);
            crate::worker_caches::with(|c| c.pack_ptr_cache_stores.set(1));
        } else if table.len() < PACK_PTR_CACHE_MAX_SIZE {
            let stores = crate::worker_caches::with(|c| {
                let next = c.pack_ptr_cache_stores.get().saturating_add(1);
                c.pack_ptr_cache_stores.set(next);
                next
            });
            if stores >= table.len() / 2 {
                grow_pack_ptr_cache(table);
            }
        }
        let idx = pack_ptr_cache_idx(addr, slot_u16, table.len() - 1);
        table[idx] = Some(PackPtrEntry {
            packer_id,
            slot: slot_u16,
            id,
            value: val.clone(),
        });
    }
    Ok(id)
}

#[inline]
pub(super) fn lookup_slot_u32_with_table(
    packer_id: u64,
    slot: usize,
    dict: &SlotDict,
    val: &Value,
    hash_opt: Option<u64>,
    table: &mut Vec<Option<PackPtrEntry>>,
) -> Option<u32> {
    lookup_slot_u32_with_table_or_hash(packer_id, slot, dict, val, hash_opt, table).ok()
}

#[derive(Clone, Copy, Default)]
pub(super) struct DictSlot {
    pub(super) hash: u64,
    /// `0` means empty; `id + 1` means `values[id]`.
    pub(super) id_plus_one: u32,
}

pub(super) struct SlotDict {
    pub(super) values: Vec<Value>,
    pub(super) hashes: Vec<u64>,
    pub(super) hashes_hi: Vec<u64>,
    pub(super) table: Vec<DictSlot>,
    pub(super) mask: usize,
    /// Direct O(1) lookup for `Value::Bool(b)` (`0` = absent, `id + 1` = present).
    pub(super) bools: [u32; 2],
    /// Direct O(1) lookup for `Value::Int(0..64)` (`0` = absent, `id + 1` = present).
    pub(super) small_ints: [u32; 64],
    pub(super) has_extensional_alias: bool,
    /// When `true`, `table` is keyed by `repr_hash_value` instead of
    /// `fast_hash_value` so extensional aliases with different stored orders
    /// spread across distinct buckets instead of colliding in one probe chain.
    pub(super) uses_repr_hash: bool,
}

impl Default for SlotDict {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            hashes: Vec::new(),
            hashes_hi: Vec::new(),
            table: vec![DictSlot::default(); 16],
            mask: 15,
            bools: [0; 2],
            small_ints: [0; 64],
            has_extensional_alias: false,
            uses_repr_hash: false,
        }
    }
}

impl SlotDict {
    pub(super) fn rehash_with_repr_hash(&mut self) {
        let cap = self.table.len();
        self.table.fill(DictSlot::default());
        let mask_u64 = u64::try_from(self.mask).unwrap_or(u64::MAX);
        for (i, val) in self.values.iter().enumerate() {
            let hash = repr_hash_value(val);
            let id_plus_one = u32::try_from(i).unwrap_or(u32::MAX - 2) + 1;
            let mut idx = usize::try_from(hash & mask_u64).unwrap_or(0);
            for _ in 0..cap {
                if self.table[idx].id_plus_one == 0 {
                    self.table[idx] = DictSlot { hash, id_plus_one };
                    break;
                }
                idx = (idx + 1) & self.mask;
            }
        }
    }
    #[inline]
    pub(super) fn lookup_small(&self, value: &Value) -> Option<u32> {
        if let Some(b) = value.as_bool() {
            let entry = self.bools[usize::from(b)];
            return (entry != 0).then(|| entry - 1);
        }
        if let Some(n) = value.as_int()
            && let Ok(idx) = usize::try_from(n)
            && let Some(&entry) = self.small_ints.get(idx)
        {
            return (entry != 0).then(|| entry - 1);
        }
        None
    }

    #[inline]
    pub(super) fn record_small(&mut self, value: &Value, id_plus_one: u32) {
        if let Some(b) = value.as_bool() {
            self.bools[usize::from(b)] = id_plus_one;
        } else if let Some(n) = value.as_int()
            && let Ok(idx) = usize::try_from(n)
            && let Some(slot) = self.small_ints.get_mut(idx)
        {
            *slot = id_plus_one;
        }
    }

    #[cfg(test)]
    pub(super) fn intern(&mut self, slot_idx: usize, value: &Value) -> u32 {
        self.intern_hashed(slot_idx, value, None)
    }

    pub(super) fn intern_hashed(
        &mut self,
        slot_idx: usize,
        value: &Value,
        ext_hash_opt: Option<u64>,
    ) -> u32 {
        if let Some(id) = self.lookup_small(value) {
            return id;
        }
        let ext_hash = ext_hash_opt.unwrap_or_else(|| value_hash(value));
        let table_hash = if self.uses_repr_hash {
            repr_hash_value(value)
        } else {
            ext_hash
        };
        let mask_u64 = u64::try_from(self.mask).unwrap_or(u64::MAX);
        let mut idx = usize::try_from(table_hash & mask_u64).unwrap_or(0);
        for _ in 0..self.table.len() {
            let slot = self.table[idx];
            if slot.id_plus_one == 0 {
                return self.insert_new_at(slot_idx, idx, value, ext_hash, table_hash);
            }
            if slot.hash == table_hash {
                let id = slot.id_plus_one - 1;
                let existing = &self.values[usize::try_from(id).unwrap_or(0)];
                if existing.same_representation(value) {
                    return id;
                }
                if !self.uses_repr_hash && diodor_values::equal_value(existing, value) {
                    self.has_extensional_alias = true;
                    self.uses_repr_hash = true;
                    self.rehash_with_repr_hash();
                    return self.intern_hashed(slot_idx, value, Some(ext_hash));
                }
                if !self.has_extensional_alias && diodor_values::equal_value(existing, value) {
                    self.has_extensional_alias = true;
                }
            }
            idx = (idx + 1) & self.mask;
        }
        0
    }

    pub(super) fn insert_new_at(
        &mut self,
        slot_idx: usize,
        idx: usize,
        value: &Value,
        ext_hash: u64,
        table_hash: u64,
    ) -> u32 {
        debug_assert!(idx < self.table.len(), "insert_new_at index out of bounds");
        debug_assert_eq!(
            self.table[idx].id_plus_one, 0,
            "insert_new_at target must be empty"
        );
        debug_assert_eq!(
            self.values.len(),
            self.hashes.len(),
            "slot dict values and hashes lengths must match"
        );
        debug_assert_eq!(
            self.values.len(),
            self.hashes_hi.len(),
            "slot dict values and hashes_hi lengths must match"
        );
        let id_limit = usize::try_from(u32::MAX - 1).unwrap_or(usize::MAX);
        assert!(
            self.values.len() < id_limit,
            "slot dictionary capacity exceeded"
        );
        let id = u32::try_from(self.values.len()).unwrap_or(u32::MAX - 2);
        let id_plus_one = id + 1;
        self.values.push(value.clone());
        self.hashes
            .push(crate::provider::mix_slot_hash(slot_idx, ext_hash));
        self.hashes_hi.push(crate::provider::mix_slot_hash_hi(
            slot_idx,
            crate::provider::mix_raw_hash_hi(ext_hash),
        ));
        if self.uses_repr_hash && table_hash != ext_hash {
            self.has_extensional_alias = true;
        }
        self.record_small(value, id_plus_one);
        self.table[idx] = DictSlot {
            hash: table_hash,
            id_plus_one,
        };
        if self.values.len() * 3 >= self.table.len() {
            self.grow();
        }
        debug_assert_eq!(
            self.values.len(),
            self.hashes.len(),
            "slot dict values and hashes lengths must match after insert"
        );
        debug_assert_eq!(
            self.values.len(),
            self.hashes_hi.len(),
            "slot dict values and hashes_hi lengths must match after insert"
        );
        id
    }

    pub(super) fn grow(&mut self) {
        let old_cap = self.table.len();
        debug_assert!(
            old_cap.is_power_of_two() && self.mask == old_cap - 1,
            "slot dict table capacity must be power of two matching mask"
        );
        let new_cap = old_cap * 2;
        let old = std::mem::replace(&mut self.table, vec![DictSlot::default(); new_cap]);
        self.mask = new_cap - 1;
        let mask_u64 = u64::try_from(self.mask).unwrap_or(u64::MAX);
        for entry in old {
            if entry.id_plus_one == 0 {
                continue;
            }
            let mut idx = usize::try_from(entry.hash & mask_u64).unwrap_or(0);
            for _ in 0..self.table.len() {
                if self.table[idx].id_plus_one == 0 {
                    self.table[idx] = entry;
                    break;
                }
                idx = (idx + 1) & self.mask;
            }
        }
        debug_assert_eq!(
            self.table.len(),
            new_cap,
            "grown slot dict table length mismatch"
        );
        debug_assert_eq!(self.mask, new_cap - 1, "grown slot dict mask mismatch");
    }

    #[inline]
    pub(super) fn get(&self, id: u32) -> &Value {
        let idx = usize::try_from(id).unwrap_or(0);
        debug_assert!(
            idx < self.values.len(),
            "slot dict value id {id} out of bounds"
        );
        &self.values[idx]
    }

    #[inline]
    pub(super) fn get_hash(&self, id: u32) -> u64 {
        let idx = usize::try_from(id).unwrap_or(0);
        debug_assert!(
            idx < self.hashes.len(),
            "slot dict hash id {id} out of bounds"
        );
        self.hashes[idx]
    }

    #[inline]
    pub(super) fn get_hash_hi(&self, id: u32) -> u64 {
        let idx = usize::try_from(id).unwrap_or(0);
        debug_assert!(
            idx < self.hashes_hi.len(),
            "slot dict hash_hi id {id} out of bounds"
        );
        self.hashes_hi[idx]
    }

    #[inline]
    pub(super) fn lookup_id_hashed(&self, value: &Value, hash: u64) -> Option<u32> {
        let mask_u64 = u64::try_from(self.mask).unwrap_or(u64::MAX);
        let mut idx = usize::try_from(hash & mask_u64).unwrap_or(0);
        for _ in 0..self.table.len() {
            let slot = self.table[idx];
            if slot.id_plus_one == 0 {
                return None;
            }
            if slot.hash == hash {
                let id = slot.id_plus_one - 1;
                if self.values[usize::try_from(id).unwrap_or(0)].same_representation(value) {
                    return Some(id);
                }
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    #[inline]
    pub(super) fn lookup_id_extensional(&self, value: &Value, ext_hash: u64) -> Option<u32> {
        let mask_u64 = u64::try_from(self.mask).unwrap_or(u64::MAX);
        let mut idx = usize::try_from(ext_hash & mask_u64).unwrap_or(0);
        for _ in 0..self.table.len() {
            let slot = self.table[idx];
            if slot.id_plus_one == 0 {
                return None;
            }
            if slot.hash == ext_hash {
                let id = slot.id_plus_one - 1;
                let existing = &self.values[usize::try_from(id).unwrap_or(0)];
                if existing.same_representation(value)
                    || diodor_values::equal_value(existing, value)
                {
                    return Some(id);
                }
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }
}

#[inline]
pub(super) fn value_hash(value: &Value) -> u64 {
    fast_hash_value(value)
}

/// Maximum per-slot dictionary cardinality eligible for per-worker `Arc`
/// isolation. Low-cardinality slots (`<= 256` distinct values) have very high
/// cross-worker reuse, so isolating their `Arc`s removes atomic refcount
/// contention even when another slot widens `PackedRows` to `U16`/`U32`.
/// High-cardinality slots (e.g., whole-state records or large powerset
/// variables) have low per-ID reuse and depend on structural sharing across
/// `EXCEPT` updates; calling `deep_clone_unique()` on them breaks structural
/// sharing across every successor state and causes severe CPU/RSS blowups.
pub(super) const WORKER_DICT_MAX_SLOT_CARDINALITY: usize = 256;

pub(crate) struct WorkerDictCache {
    pub(super) packer_id: u64,
    pub(super) slots: Vec<Vec<Option<Value>>>,
}

impl WorkerDictCache {
    pub(crate) const fn new() -> Self {
        Self {
            packer_id: 0,
            slots: Vec::new(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.packer_id = 0;
        self.slots.clear();
    }

    #[inline]
    pub(super) fn prepare(&mut self, packer_id: u64, num_slots: usize) {
        if self.packer_id != packer_id || self.slots.len() != num_slots {
            self.packer_id = packer_id;
            self.slots.clear();
            self.slots.resize_with(num_slots, Vec::new);
        }
    }

    #[inline]
    pub(super) fn clone_value(&mut self, slot: usize, id: u32, dict: &SlotDict) -> Value {
        let raw = dict.get(id);
        if !raw.is_arc_backed() {
            return raw.clone();
        }
        if dict.values.len() > WORKER_DICT_MAX_SLOT_CARDINALITY {
            let entries = &mut self.slots[slot];
            if !entries.is_empty() {
                entries.clear();
                entries.shrink_to_fit();
            }
            return raw.clone();
        }
        let idx = usize::try_from(id).unwrap_or(usize::MAX);
        if idx >= WORKER_DICT_MAX_SLOT_CARDINALITY {
            return raw.clone();
        }
        let entries = &mut self.slots[slot];
        if idx >= entries.len() {
            entries.resize(idx + 1, None);
        }
        entries[idx]
            .get_or_insert_with(|| raw.deep_clone_unique())
            .clone()
    }
}
