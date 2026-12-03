//! Per-worker update, build, and structural index caches ([`VmUpdateCache`])
//! for the Tier 2 register bytecode VM.

use std::sync::Arc;

use diodor_values::Value;

use super::{
    BUILD_CACHE_MASK, BUILD_CACHE_SIZE, DAG_MASK_CACHE_MASK, INT_NESTED_CACHE_MASK,
    INT_NESTED_CACHE_SIZE, MAX_BUILD_CACHE_ARITY, OP_CACHE_MASK, OP_CACHE_SIZE, REC_MEMO_MASK,
    SET1_CACHE_MASK, TUPLE2_CACHE_MASK, UPDATE_CACHE_MASK, UPDATE_CACHE_SIZE, UnivId,
};

#[derive(Debug)]
pub(super) struct MapUpdateEntry {
    base: Value,
    key_tag: u64,
    key: Value,
    val_tag: u64,
    val: Value,
    result: Value,
}

#[derive(Debug)]
pub(super) struct IntNestedUpdateEntry {
    base: Value,
    k1: i32,
    k2: i32,
    val: i32,
    result: Value,
}

#[derive(Debug)]
pub(super) struct OpCacheEntry {
    op_kind: u8,
    base: Value,
    arg_tag: u64,
    arg: Value,
    result: Value,
}

#[derive(Debug)]
pub(super) struct BuildCacheEntry {
    shared_id: u64,
    layout_key: u32,
    len: u8,
    tags: [u64; MAX_BUILD_CACHE_ARITY],
    vals: [Value; MAX_BUILD_CACHE_ARITY],
    result: Value,
}

#[derive(Debug)]
pub(super) struct Tuple2CacheEntry {
    pub(super) tag_a: u64,
    pub(super) tag_b: u64,
    pub(super) a: Value,
    pub(super) b: Value,
    pub(super) result: Value,
}

#[derive(Debug)]
pub(super) struct Set1CacheEntry {
    pub(super) tag: u64,
    pub(super) elem: Value,
    pub(super) result: Value,
}

#[derive(Debug)]
pub(super) struct DagMaskCacheEntry {
    pub(super) verts: Value,
    pub(super) mask: u64,
    pub(super) result: Value,
}

#[derive(Debug)]
pub(super) struct RecMemoEntry {
    pub(super) op_id: u64,
    pub(super) shape: u8,
    pub(super) tags: [u64; 4],
    pub(super) vals: [Value; 4],
    pub(super) result: Value,
}

#[derive(Debug)]
pub(super) struct SetOrderEntry {
    pub(super) shared_id: u64,
    pub(super) set: Value,
    pub(super) ordered: Arc<[Value]>,
}

#[derive(Clone, Debug)]
pub(crate) enum CachedSetIdxOrder {
    Identity,
    Indexed(Arc<[usize]>),
}

impl CachedSetIdxOrder {
    #[inline]
    pub(crate) fn into_option(self) -> Option<Arc<[usize]>> {
        match self {
            Self::Identity => None,
            Self::Indexed(order) => Some(order),
        }
    }
}

#[derive(Debug)]
pub(super) struct SetIdxOrderEntry {
    pub(super) shared_id: u64,
    pub(super) set: Value,
    pub(super) order: CachedSetIdxOrder,
}

#[derive(Debug)]
pub(crate) struct PairEdgeIndexEntry {
    pub(crate) set: Value,
    pub(crate) shape: u8,
    pub(crate) mask: usize,
    pub(crate) slots: Box<[u32]>,
}

#[derive(Debug)]
pub(crate) struct RecordSetSchema {
    pub(crate) dom_sig: u64,
    pub(crate) kind_sig: u64,
    pub(crate) sample_idx: usize,
    pub(crate) sample_domain_addr: usize,
    pub(crate) field_kinds: [u8; 8],
    pub(crate) perm_domains: Vec<(diodor_values::RecordLayout, [u8; 8])>,
    pub(crate) same_order_domains: Vec<diodor_values::RecordLayout>,
}

#[derive(Debug)]
pub(crate) struct RecordSetIndexEntry {
    pub(crate) set: Value,
    pub(crate) mask: usize,
    pub(crate) slots: Box<[u32]>,
    pub(crate) schemas: Box<[RecordSetSchema]>,
    pub(crate) len_mask: u64,
}

#[derive(Debug)]
pub(crate) struct PairSrcRangeEntry {
    pub(crate) set: Value,
    pub(crate) shape: u8,
    pub(crate) mask: usize,
    pub(crate) slots: Box<[(u16, u16)]>,
}

#[derive(Debug)]
pub(crate) struct PairSrcUnorderedEntry {
    pub(crate) set: Value,
    pub(crate) shape: u8,
    pub(crate) mask: usize,
    pub(crate) slots: Box<[(u16, u16)]>,
    pub(crate) next: Box<[(u16, u16)]>,
}

/// Cached `<= 64`-vertex DAG adjacency and transitive reachability rows keyed by `(verts, edges)`,
/// with bit positions `0..n` ordered in exact `Enumeration::Normalized` order.
#[derive(Debug)]
pub(crate) struct DagReachEntry {
    pub(crate) verts: Value,
    pub(crate) edges: Value,
    pub(crate) shape: u8,
    pub(crate) mask: usize,
    pub(crate) norm_to_raw: Box<[u8]>,
    pub(crate) vert_slots: Box<[u8]>,
    pub(crate) reach: Box<[u64]>,
}

/// Outcome of probing a vertex in [`DagReachEntry`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VertLookup {
    Found(usize),
    Missing,
    Deopt,
}

impl DagReachEntry {
    #[inline]
    pub(crate) fn lookup_vert(
        &self,
        verts_raw: &[Value],
        target: &Value,
        hash: u64,
        val_eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> VertLookup {
        let mut probe = usize::try_from(hash).unwrap_or(0) & self.mask;
        let mut steps = 0_usize;
        while steps <= self.mask {
            let slot = self.vert_slots[probe];
            if slot == 0 {
                return VertLookup::Missing;
            }
            let norm_idx = usize::from(slot - 1);
            let Some(&raw_u8) = self.norm_to_raw.get(norm_idx) else {
                return VertLookup::Deopt;
            };
            let Some(cand) = verts_raw.get(usize::from(raw_u8)) else {
                return VertLookup::Deopt;
            };
            if cand.ptr_eq(target) {
                return VertLookup::Found(norm_idx);
            }
            match val_eq(cand, target) {
                Some(true) => return VertLookup::Found(norm_idx),
                Some(false) => {}
                None => return VertLookup::Deopt,
            }
            probe = (probe + 1) & self.mask;
            steps += 1;
        }
        VertLookup::Missing
    }
}

/// Reusable scratch state for bitset-native fused DAG `Linearize` execution.
#[derive(Debug)]
pub(crate) struct DagLinState {
    pub(crate) verts: Value,
    pub(crate) edges: Value,
    pub(crate) norm_to_raw: [u8; 64],
    pub(crate) reach: [u64; 64],
    pub(crate) keys: [i32; 64],
    pub(crate) leader_mask: u64,
    pub(crate) cur_mask: u64,
    pub(crate) sub_iter_mask: u64,
    pub(crate) base_bit: u8,
    pub(crate) init_l_bit: u8,
    pub(crate) cur_iter_bit: u8,
    pub(crate) len: u8,
}

impl Default for DagLinState {
    fn default() -> Self {
        Self {
            verts: Value::bool(false),
            edges: Value::bool(false),
            norm_to_raw: [0; 64],
            reach: [0; 64],
            keys: [0; 64],
            leader_mask: 0,
            cur_mask: 0,
            sub_iter_mask: 0,
            base_bit: u8::MAX,
            init_l_bit: u8::MAX,
            cur_iter_bit: u8::MAX,
            len: 0,
        }
    }
}

#[derive(Debug)]
pub(super) struct DagLinCacheEntry {
    pub(super) verts: Value,
    pub(super) edges: Value,
    pub(super) leader_mask: u64,
    pub(super) keys_hash: u64,
    pub(super) leader_keys: Box<[i32]>,
    pub(super) l_key: i32,
    pub(super) base_bit: u8,
    pub(super) init_l_bit: u8,
    pub(super) exact_max: bool,
    pub(super) result: Value,
}

pub(super) const DAG_LIN_CACHE_SIZE: usize = 256;
pub(super) const DAG_LIN_CACHE_MASK: usize = DAG_LIN_CACHE_SIZE - 1;

/// Worker-local direct-mapped caches for small map `EXCEPT` updates, sequence/set
/// single-element operations, small record/function layout builds, and pure
/// 2-argument linear-recursive operators, returning canonical `Arc`-backed `Value`s.
#[derive(Debug, Default)]
pub(crate) struct VmUpdateCache {
    pub(super) text_order_id: u64,
    pub(super) map_updates: Vec<Option<MapUpdateEntry>>,
    pub(super) int_nested_updates: Vec<Option<IntNestedUpdateEntry>>,
    pub(super) op_entries: Vec<Option<OpCacheEntry>>,
    pub(super) build_entries: Vec<Option<BuildCacheEntry>>,
    pub(super) tuple2_entries: Vec<Option<Tuple2CacheEntry>>,
    pub(super) set1_entries: Vec<Option<Set1CacheEntry>>,
    pub(super) dag_mask_entries: Vec<Option<DagMaskCacheEntry>>,
    pub(super) dag_lin_entries: Vec<Option<DagLinCacheEntry>>,
    pub(super) rec_memo: Vec<Option<RecMemoEntry>>,
    pub(super) set_order: Vec<Option<SetOrderEntry>>,
    pub(super) set_idx_order: Vec<Option<SetIdxOrderEntry>>,
    pub(super) pair_edge_index: Vec<Option<PairEdgeIndexEntry>>,
    pub(super) elem_set_index: Vec<Option<PairEdgeIndexEntry>>,
    pub(super) record_set_index: Vec<Option<RecordSetIndexEntry>>,
    pub(super) pair_edge_miss: (usize, u8),
    pub(super) pair_src_index: Vec<Option<PairSrcRangeEntry>>,
    pub(super) pair_src_unordered: Vec<Option<PairSrcUnorderedEntry>>,
    pub(super) dag_reach: Vec<Option<DagReachEntry>>,
    pub(super) family_cov_index: Vec<Option<FamilyCovIndexEntry>>,
    pub(super) bitset_family: Vec<Option<BitsetFamilyEntry>>,
    pub(super) union_probes: u32,
    pub(super) union_hits: u32,
    pub(super) union_skip_rem: u32,
}

pub(super) const BITSET_FAMILY_CACHE_SIZE: usize = 16;
pub(super) const BITSET_FAMILY_CACHE_MASK: usize = BITSET_FAMILY_CACHE_SIZE - 1;
pub(crate) const BITSET_FAMILY_INLINE_MEMBERS: usize = 16;

/// Compact zero-allocation bitset representation for a set-of-subsets `F`
/// (`|F| <= 16`) whose elements all belong to a `<= 64`-element `Universe`.
#[derive(Debug)]
pub(crate) struct BitsetFamilyEntry {
    pub(crate) family: Value,
    pub(crate) shared_id: u64,
    pub(crate) univ_id: UnivId,
    pub(crate) union_mask: u64,
    pub(crate) pairwise_disjoint: bool,
    pub(crate) member_len: u8,
    pub(crate) member_masks: [u64; BITSET_FAMILY_INLINE_MEMBERS],
}

/// Coverage bitmask index for a set-of-sets `F` with `<= 64` distinct elements
/// across `UNION F` and homogeneous element kind, enabling O(|m|) disjointness
/// checks for `m \cap UNION (F \ {f}) = {}` via `multiple | (covered & !mask(f))`.
#[derive(Debug)]
pub(crate) struct FamilyCovIndexEntry {
    pub(crate) family: Value,
    pub(crate) kind_tag: Option<u8>,
    pub(crate) covered: u64,
    pub(crate) multiple: u64,
    pub(crate) unique_members: bool,
    pub(crate) atoms: Box<[(u64, Value)]>,
    pub(crate) atom_slots: Box<[u8]>,
    pub(crate) atom_owners: Box<[u64]>,
    pub(crate) member_masks: Box<[u64]>,
}

#[inline]
pub(crate) fn fast_val_tag(val: &Value) -> Option<u64> {
    if let Some(n) = val.as_int() {
        return Some((1_u64 << 62) | u64::from(n.cast_unsigned()));
    }
    if let Some(b) = val.as_bool() {
        return Some((2_u64 << 62) | u64::from(b));
    }
    if let Some(addr) = val.arc_ptr_addr() {
        let a = u64::try_from(addr).ok()?;
        return Some((3_u64 << 62) | (a & ((1_u64 << 62) - 1)));
    }
    if val.as_tuple().is_some_and(<[Value]>::is_empty) {
        return Some((2_u64 << 62) | 2);
    }
    if val.explicit_set_raw().is_some_and(<[_]>::is_empty) {
        return Some((2_u64 << 62) | 3);
    }
    None
}

#[inline]
pub(super) fn fast_val_same(a: &Value, b: &Value) -> bool {
    if let (Some(x), Some(y)) = (a.as_int(), b.as_int()) {
        return x == y;
    }
    if let (Some(x), Some(y)) = (a.as_bool(), b.as_bool()) {
        return x == y;
    }
    if a.ptr_eq(b) {
        return true;
    }
    if a.as_tuple().is_some_and(<[Value]>::is_empty)
        && b.as_tuple().is_some_and(<[Value]>::is_empty)
    {
        return true;
    }
    a.explicit_set_raw().is_some_and(<[_]>::is_empty)
        && b.explicit_set_raw().is_some_and(<[_]>::is_empty)
}

#[inline]
pub(super) fn unpack_rec_memo_arg(val: &Value) -> Option<(u8, u64, u64, &Value, Option<&Value>)> {
    if let Some([x, y]) = val.as_tuple() {
        return Some((1, fast_val_tag(x)?, fast_val_tag(y)?, x, Some(y)));
    }
    Some((0, fast_val_tag(val)?, 0, val, None))
}

#[inline]
pub(super) fn rec_memo_slot(op_id: u64, shape: u8, tags: &[u64; 4]) -> usize {
    let mut h = op_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(u64::from(shape).wrapping_mul(0x517c_c1b7_2722_0a95));
    for &t in tags {
        h = h.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ t;
    }
    let mask = u64::try_from(REC_MEMO_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
fn map_update_slot(base_addr: usize, key_tag: u64, val_tag: u64) -> usize {
    let b = u64::try_from(base_addr).unwrap_or(0);
    let h = b
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(key_tag.wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ val_tag.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mask = u64::try_from(UPDATE_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
fn int_nested_slot(base_addr: usize, k1: i32, k2: i32, val: i32) -> usize {
    let b = u64::try_from(base_addr).unwrap_or(0);
    let k = (u64::from(k1.cast_unsigned()) << 32) | u64::from(k2.cast_unsigned());
    let h = b
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(k.wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ u64::from(val.cast_unsigned()).wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mask = u64::try_from(INT_NESTED_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
fn op_cache_slot(op_kind: u8, base_addr: usize, arg_tag: u64) -> usize {
    let b = u64::try_from(base_addr).unwrap_or(0);
    let h = b
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(arg_tag.wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ u64::from(op_kind).wrapping_mul(0x94d0_49bb_1331_11eb);
    let mask = u64::try_from(OP_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
fn build_cache_slot(shared_id: u64, layout_key: u32, tags: &[u64; MAX_BUILD_CACHE_ARITY]) -> usize {
    let mut h = shared_id
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(u64::from(layout_key).wrapping_mul(0x517c_c1b7_2722_0a95));
    for &t in tags {
        h = h.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ t;
    }
    let mask = u64::try_from(BUILD_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
pub(super) fn tuple2_cache_slot(tag_a: u64, tag_b: u64) -> usize {
    let h = tag_a
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(tag_b.wrapping_mul(0x517c_c1b7_2722_0a95));
    let mask = u64::try_from(TUPLE2_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
pub(super) fn set1_cache_slot(tag: u64) -> usize {
    let h = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mask = u64::try_from(SET1_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

#[inline]
pub(super) fn dag_mask_cache_slot(verts_addr: usize, mask_bits: u64) -> usize {
    let v = u64::try_from(verts_addr).unwrap_or(0);
    let h = v
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(mask_bits.wrapping_mul(0x517c_c1b7_2722_0a95));
    let mask = u64::try_from(DAG_MASK_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

impl VmUpdateCache {
    #[inline]
    pub(crate) fn lookup_map_update(
        &self,
        base: &Value,
        key: &Value,
        val: &Value,
    ) -> Option<(usize, u64, u64, Option<Value>)> {
        let base_addr = base.arc_ptr_addr()?;
        let key_tag = fast_val_tag(key)?;
        let val_tag = fast_val_tag(val)?;
        let idx = map_update_slot(base_addr, key_tag, val_tag);
        let hit = self
            .map_updates
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.key_tag == key_tag
                    && e.val_tag == val_tag
                    && e.base.ptr_eq(base)
                    && fast_val_same(&e.key, key)
                    && fast_val_same(&e.val, val))
                .then(|| e.result.clone())
            });
        Some((idx, key_tag, val_tag, hit))
    }

    #[inline]
    pub(crate) fn store_map_update(
        &mut self,
        idx: usize,
        (key_tag, val_tag): (u64, u64),
        base: &Value,
        key: &Value,
        val: &Value,
        result: &Value,
    ) {
        if self.map_updates.is_empty() {
            self.map_updates.resize_with(UPDATE_CACHE_SIZE, || None);
        }
        self.map_updates[idx] = Some(MapUpdateEntry {
            base: base.clone(),
            key_tag,
            key: key.clone(),
            val_tag,
            val: val.clone(),
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_int_nested_update(
        &self,
        base: &Value,
        k1: i32,
        k2: i32,
        val: i32,
    ) -> Option<(usize, Option<Value>)> {
        let idx = int_nested_slot(base.arc_ptr_addr()?, k1, k2, val);
        let hit = self
            .int_nested_updates
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.k1 == k1 && e.k2 == k2 && e.val == val && e.base.ptr_eq(base))
                    .then(|| e.result.clone())
            });
        Some((idx, hit))
    }

    #[inline]
    pub(crate) fn store_int_nested_update(
        &mut self,
        idx: usize,
        base: &Value,
        (k1, k2, val): (i32, i32, i32),
        result: &Value,
    ) {
        if self.int_nested_updates.is_empty() {
            self.int_nested_updates
                .resize_with(INT_NESTED_CACHE_SIZE, || None);
        }
        self.int_nested_updates[idx] = Some(IntNestedUpdateEntry {
            base: base.clone(),
            k1,
            k2,
            val,
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_op(
        &self,
        op_kind: u8,
        base: &Value,
        arg: &Value,
    ) -> Option<(usize, u64, Option<Value>)> {
        let base_addr = base.arc_ptr_addr()?;
        let arg_tag = fast_val_tag(arg)?;
        let idx = op_cache_slot(op_kind, base_addr, arg_tag);
        let hit = self
            .op_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.op_kind == op_kind
                    && e.arg_tag == arg_tag
                    && e.base.ptr_eq(base)
                    && fast_val_same(&e.arg, arg))
                .then(|| e.result.clone())
            });
        Some((idx, arg_tag, hit))
    }

    #[inline]
    pub(crate) fn store_op(
        &mut self,
        idx: usize,
        op_kind: u8,
        arg_tag: u64,
        base: &Value,
        arg: &Value,
        result: &Value,
    ) {
        if self.op_entries.is_empty() {
            self.op_entries.resize_with(OP_CACHE_SIZE, || None);
        }
        self.op_entries[idx] = Some(OpCacheEntry {
            op_kind,
            base: base.clone(),
            arg_tag,
            arg: arg.clone(),
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_build_refs(
        &self,
        shared_id: u64,
        layout_key: u32,
        vals: &[&Value],
    ) -> Option<(usize, [u64; MAX_BUILD_CACHE_ARITY], Option<Value>)> {
        if vals.is_empty() || vals.len() > MAX_BUILD_CACHE_ARITY {
            return None;
        }
        let mut tags = [0_u64; MAX_BUILD_CACHE_ARITY];
        for (slot, &val) in tags.iter_mut().zip(vals.iter()) {
            *slot = fast_val_tag(val)?;
        }
        let idx = build_cache_slot(shared_id, layout_key, &tags);
        let hit = self
            .build_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.shared_id == shared_id
                    && e.layout_key == layout_key
                    && usize::from(e.len) == vals.len()
                    && e.tags == tags
                    && vals
                        .iter()
                        .zip(e.vals.iter())
                        .all(|(&a, b)| fast_val_same(a, b)))
                .then(|| e.result.clone())
            });
        Some((idx, tags, hit))
    }

    #[inline]
    pub(crate) fn lookup_build(
        &self,
        shared_id: u64,
        layout_key: u32,
        vals: &[Value],
    ) -> Option<(usize, [u64; MAX_BUILD_CACHE_ARITY], Option<Value>)> {
        if vals.is_empty() || vals.len() > MAX_BUILD_CACHE_ARITY {
            return None;
        }
        let mut tags = [0_u64; MAX_BUILD_CACHE_ARITY];
        for (slot, val) in tags.iter_mut().zip(vals.iter()) {
            *slot = fast_val_tag(val)?;
        }
        let idx = build_cache_slot(shared_id, layout_key, &tags);
        let hit = self
            .build_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.shared_id == shared_id
                    && e.layout_key == layout_key
                    && usize::from(e.len) == vals.len()
                    && e.tags == tags
                    && vals
                        .iter()
                        .zip(e.vals.iter())
                        .all(|(a, b)| fast_val_same(a, b)))
                .then(|| e.result.clone())
            });
        Some((idx, tags, hit))
    }

    #[inline]
    pub(crate) fn store_build_drain(
        &mut self,
        idx: usize,
        shared_id: u64,
        layout_key: u32,
        tags: [u64; MAX_BUILD_CACHE_ARITY],
        vals: &mut Vec<Value>,
        result: &Value,
    ) {
        let Ok(len) = u8::try_from(vals.len()) else {
            vals.clear();
            return;
        };
        if self.build_entries.is_empty() {
            self.build_entries.resize_with(BUILD_CACHE_SIZE, || None);
        }
        let mut iter = vals.drain(..);
        let stored_vals =
            std::array::from_fn(|_| iter.next().unwrap_or_else(|| Value::bool(false)));
        self.build_entries[idx] = Some(BuildCacheEntry {
            shared_id,
            layout_key,
            len,
            tags,
            vals: stored_vals,
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn store_build(
        &mut self,
        idx: usize,
        shared_id: u64,
        layout_key: u32,
        tags: [u64; MAX_BUILD_CACHE_ARITY],
        vals: &[Value],
        result: &Value,
    ) {
        let Ok(len) = u8::try_from(vals.len()) else {
            return;
        };
        if self.build_entries.is_empty() {
            self.build_entries.resize_with(BUILD_CACHE_SIZE, || None);
        }
        let stored_vals =
            std::array::from_fn(|i| vals.get(i).cloned().unwrap_or_else(|| Value::bool(false)));
        self.build_entries[idx] = Some(BuildCacheEntry {
            shared_id,
            layout_key,
            len,
            tags,
            vals: stored_vals,
            result: result.clone(),
        });
    }
}
