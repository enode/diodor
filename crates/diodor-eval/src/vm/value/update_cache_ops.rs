//! Recursive-memo, set-order, pair/edge index, tuple/set constructor, DAG,
//! and bitset-family lookup/store methods on [`VmUpdateCache`].

use std::sync::Arc;

use diodor_values::Value;

use super::index_builders::{
    build_bitset_family_entry, build_dag_reach_entry, build_elem_set_index_entry,
    build_family_cov_index_entry, build_pair_edge_index_entry, build_pair_src_range_entry,
    build_pair_src_unordered_entry, build_record_set_index_entry, compute_record_field_perm,
    fast_scalar_eq_same_kind, record_scalar_kind_u8, set_order_slot,
};
use super::update_cache::{
    BITSET_FAMILY_CACHE_MASK, BITSET_FAMILY_CACHE_SIZE, BITSET_FAMILY_INLINE_MEMBERS,
    BitsetFamilyEntry, CachedSetIdxOrder, DAG_LIN_CACHE_MASK, DAG_LIN_CACHE_SIZE, DagLinCacheEntry,
    DagLinState, DagMaskCacheEntry, DagReachEntry, FamilyCovIndexEntry, PairEdgeIndexEntry,
    PairSrcRangeEntry, PairSrcUnorderedEntry, RecMemoEntry, Set1CacheEntry, SetIdxOrderEntry,
    SetOrderEntry, Tuple2CacheEntry, VmUpdateCache, dag_mask_cache_slot, fast_val_same,
    fast_val_tag, rec_memo_slot, set1_cache_slot, tuple2_cache_slot, unpack_rec_memo_arg,
};
use super::{
    AtomPool, DAG_MASK_CACHE_SIZE, DAG_REACH_CACHE_MASK, DAG_REACH_CACHE_SIZE,
    PAIR_EDGE_CACHE_MASK, PAIR_EDGE_CACHE_SIZE, REC_MEMO_SIZE, SET_ORDER_CACHE_SIZE,
    SET1_CACHE_SIZE, TUPLE2_CACHE_SIZE, UnivId, Universe,
};

impl VmUpdateCache {
    #[inline]
    pub(crate) fn lookup_rec_memo(&self, op_id: u64, arg0: &Value, arg1: &Value) -> Option<Value> {
        let (s0, t0, t1, v0, v1) = unpack_rec_memo_arg(arg0)?;
        let (s1, t2, t3, v2, v3) = unpack_rec_memo_arg(arg1)?;
        let shape = s0 | (s1 << 1);
        let tags = [t0, t1, t2, t3];
        let idx = rec_memo_slot(op_id, shape, &tags);
        let e = self.rec_memo.get(idx)?.as_ref()?;
        let ok = e.op_id == op_id
            && e.shape == shape
            && e.tags == tags
            && fast_val_same(&e.vals[0], v0)
            && v1.is_none_or(|v| fast_val_same(&e.vals[1], v))
            && fast_val_same(&e.vals[2], v2)
            && v3.is_none_or(|v| fast_val_same(&e.vals[3], v));
        ok.then(|| e.result.clone())
    }

    #[inline]
    pub(crate) fn store_rec_memo(
        &mut self,
        op_id: u64,
        arg0: &Value,
        arg1: &Value,
        result: &Value,
    ) {
        let Some((s0, t0, t1, v0, v1)) = unpack_rec_memo_arg(arg0) else {
            return;
        };
        let Some((s1, t2, t3, v2, v3)) = unpack_rec_memo_arg(arg1) else {
            return;
        };
        let shape = s0 | (s1 << 1);
        let tags = [t0, t1, t2, t3];
        let idx = rec_memo_slot(op_id, shape, &tags);
        if self.rec_memo.is_empty() {
            self.rec_memo.resize_with(REC_MEMO_SIZE, || None);
        }
        self.rec_memo[idx] = Some(RecMemoEntry {
            op_id,
            shape,
            tags,
            vals: [
                v0.clone(),
                v1.cloned().unwrap_or_else(|| Value::bool(false)),
                v2.clone(),
                v3.cloned().unwrap_or_else(|| Value::bool(false)),
            ],
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_set_order(&self, shared_id: u64, set: &Value) -> Option<Arc<[Value]>> {
        let addr = set.arc_ptr_addr()?;
        let idx = set_order_slot(shared_id, addr);
        let e = self.set_order.get(idx)?.as_ref()?;
        (e.shared_id == shared_id && e.set.ptr_eq(set)).then(|| Arc::clone(&e.ordered))
    }

    #[inline]
    pub(crate) fn store_set_order(&mut self, shared_id: u64, set: &Value, ordered: &Arc<[Value]>) {
        let Some(addr) = set.arc_ptr_addr() else {
            return;
        };
        let idx = set_order_slot(shared_id, addr);
        if self.set_order.is_empty() {
            self.set_order.resize_with(SET_ORDER_CACHE_SIZE, || None);
        }
        self.set_order[idx] = Some(SetOrderEntry {
            shared_id,
            set: set.clone(),
            ordered: Arc::clone(ordered),
        });
    }

    #[inline]
    pub(crate) fn has_set_idx_order(&self, shared_id: u64, set: &Value) -> bool {
        let Some(addr) = set.arc_ptr_addr() else {
            return false;
        };
        let idx = set_order_slot(shared_id, addr);
        self.set_idx_order
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.shared_id == shared_id && e.set.ptr_eq(set))
    }

    #[inline]
    pub(crate) fn lookup_set_idx_order(
        &self,
        shared_id: u64,
        set: &Value,
    ) -> Option<CachedSetIdxOrder> {
        let addr = set.arc_ptr_addr()?;
        let idx = set_order_slot(shared_id, addr);
        let e = self.set_idx_order.get(idx)?.as_ref()?;
        (e.shared_id == shared_id && e.set.ptr_eq(set)).then(|| e.order.clone())
    }

    #[inline]
    pub(crate) fn store_set_idx_order(
        &mut self,
        shared_id: u64,
        set: &Value,
        order: &CachedSetIdxOrder,
    ) {
        let Some(addr) = set.arc_ptr_addr() else {
            return;
        };
        let idx = set_order_slot(shared_id, addr);
        if self.set_idx_order.is_empty() {
            self.set_idx_order
                .resize_with(SET_ORDER_CACHE_SIZE, || None);
        }
        self.set_idx_order[idx] = Some(SetIdxOrderEntry {
            shared_id,
            set: set.clone(),
            order: order.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_pair_edge_index(&self, set: &Value) -> Option<&PairEdgeIndexEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        let entry = self.pair_edge_index.get(idx)?.as_ref()?;
        entry.set.ptr_eq(set).then_some(entry)
    }

    #[inline]
    pub(crate) fn get_or_build_pair_edge_index(
        &mut self,
        set: &Value,
        raw: &[Value],
        pair_hash: impl Fn(&Value, &Value) -> Option<(u8, u64)>,
    ) -> Option<&PairEdgeIndexEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.pair_edge_index.is_empty() {
            self.pair_edge_index
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.pair_edge_index[idx]
            .as_ref()
            .is_some_and(|e| e.set.ptr_eq(set));
        if !hit {
            if raw.len() < 48 {
                if self.pair_edge_miss.0 == addr {
                    if self.pair_edge_miss.1 < 3 {
                        self.pair_edge_miss.1 += 1;
                        return None;
                    }
                } else {
                    self.pair_edge_miss = (addr, 1);
                    return None;
                }
            }
            let entry = build_pair_edge_index_entry(set, raw, pair_hash)?;
            self.pair_edge_index[idx] = Some(entry);
        }
        self.pair_edge_index[idx].as_ref()
    }

    #[inline]
    pub(crate) fn has_elem_set_index(&self, set: &Value) -> bool {
        let Some(addr) = set.arc_ptr_addr() else {
            return false;
        };
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        self.elem_set_index
            .get(idx)
            .and_then(Option::as_ref)
            .is_some_and(|e| e.set.ptr_eq(set))
    }

    #[inline]
    pub(crate) fn get_or_build_elem_set_index(
        &mut self,
        set: &Value,
        raw: &[Value],
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
    ) -> Option<&PairEdgeIndexEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.elem_set_index.is_empty() {
            self.elem_set_index
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.elem_set_index[idx]
            .as_ref()
            .is_some_and(|e| e.set.ptr_eq(set));
        if !hit {
            let entry = build_elem_set_index_entry(set, raw, elem_hash)?;
            self.elem_set_index[idx] = Some(entry);
        }
        self.elem_set_index[idx].as_ref()
    }

    #[inline]
    pub(crate) fn elem_set_contains_cached(
        &mut self,
        set: &Value,
        raw: &[Value],
        elem: &Value,
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
        eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> Option<bool> {
        let (shape, h) = elem_hash(elem)?;
        let index = self.get_or_build_elem_set_index(set, raw, elem_hash)?;
        if index.shape != shape {
            return None;
        }
        let mask = index.mask;
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        for _ in 0..=mask {
            let entry = index.slots[probe];
            if entry == 0 {
                return Some(false);
            }
            let cand = &raw[usize::try_from(entry - 1).ok()?];
            if eq(cand, elem)? {
                return Some(true);
            }
            probe = (probe + 1) & mask;
        }
        Some(false)
    }

    #[inline]
    pub(crate) fn record_set_contains_cached(
        &mut self,
        set: &Value,
        raw: &[Value],
        elem: &Value,
        native: diodor_values::Native<'_>,
    ) -> Option<bool> {
        self.sync_text_order(native.text_order_id());
        let (_, elem_vals, _) = elem.as_record_parts()?;
        let elem_dom_addr = elem.record_domain_addr()?;
        let index = self.get_or_build_record_set_index_mut(set, raw)?;
        let elem_len = elem_vals.len();
        if elem_len <= 8 {
            for s in &index.schemas {
                if schema_matches_same_order(s, elem_dom_addr) {
                    let ok = elem_vals
                        .iter()
                        .zip(s.field_kinds.iter())
                        .all(|(v, &k)| record_scalar_kind_u8(v) == k);
                    if !ok {
                        return None;
                    }
                    return probe_record_slots_fast(
                        raw,
                        &index.slots,
                        index.mask,
                        elem,
                        elem_vals,
                        s.field_kinds,
                        None,
                    );
                }
                if let Some(perm) = schema_perm_map(s, elem_dom_addr) {
                    let ok = (0..elem_len).all(|i| {
                        record_scalar_kind_u8(&elem_vals[usize::from(perm[i])]) == s.field_kinds[i]
                    });
                    if !ok {
                        return None;
                    }
                    return probe_record_slots_fast(
                        raw,
                        &index.slots,
                        index.mask,
                        elem,
                        elem_vals,
                        s.field_kinds,
                        Some(perm),
                    );
                }
            }
        }
        record_set_contains_slow(index, raw, elem, elem_vals, native)
    }

    #[inline]
    pub(crate) fn get_or_build_record_set_index(
        &mut self,
        set: &Value,
        raw: &[Value],
    ) -> Option<&super::update_cache::RecordSetIndexEntry> {
        self.get_or_build_record_set_index_mut(set, raw)
            .map(|e| &*e)
    }

    #[inline]
    pub(crate) fn get_or_build_record_set_index_mut(
        &mut self,
        set: &Value,
        raw: &[Value],
    ) -> Option<&mut super::update_cache::RecordSetIndexEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.record_set_index.is_empty() {
            self.record_set_index
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.record_set_index[idx]
            .as_ref()
            .is_some_and(|e| e.set.ptr_eq(set));
        if !hit {
            let entry = build_record_set_index_entry(set, raw)?;
            self.record_set_index[idx] = Some(entry);
        }
        self.record_set_index[idx].as_mut()
    }

    #[inline]
    pub(crate) fn get_or_build_pair_src_index(
        &mut self,
        set: &Value,
        raw: &[Value],
        order: Option<&[usize]>,
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
        val_eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> Option<&PairSrcRangeEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.pair_src_index.is_empty() {
            self.pair_src_index
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.pair_src_index[idx]
            .as_ref()
            .is_some_and(|e| e.set.ptr_eq(set));
        if !hit {
            let entry = build_pair_src_range_entry(set, raw, order, elem_hash, val_eq)?;
            self.pair_src_index[idx] = Some(entry);
        }
        self.pair_src_index[idx].as_ref()
    }

    #[inline]
    pub(crate) fn get_or_build_pair_src_unordered(
        &mut self,
        set: &Value,
        raw: &[Value],
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
        val_eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> Option<&PairSrcUnorderedEntry> {
        let addr = set.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.pair_src_unordered.is_empty() {
            self.pair_src_unordered
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.pair_src_unordered[idx]
            .as_ref()
            .is_some_and(|e| e.set.ptr_eq(set));
        if !hit {
            let entry = build_pair_src_unordered_entry(set, raw, elem_hash, val_eq)?;
            self.pair_src_unordered[idx] = Some(entry);
        }
        self.pair_src_unordered[idx].as_ref()
    }

    #[inline]
    pub(crate) fn get_or_build_dag_reach(
        &mut self,
        (verts, verts_raw): (&Value, &[Value]),
        (edges, edges_raw): (&Value, &[Value]),
        norm_order: impl FnOnce() -> Option<Box<[u8]>>,
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
        val_eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> Option<&DagReachEntry> {
        let v_addr = verts.arc_ptr_addr()?;
        let e_addr = edges.arc_ptr_addr()?;
        let idx = ((v_addr >> 4) ^ (v_addr >> 11) ^ (e_addr.wrapping_mul(0x9e37_79b9) >> 4))
            & DAG_REACH_CACHE_MASK;
        if self.dag_reach.is_empty() {
            self.dag_reach.resize_with(DAG_REACH_CACHE_SIZE, || None);
        }
        let hit = self.dag_reach[idx]
            .as_ref()
            .is_some_and(|e| e.verts.ptr_eq(verts) && e.edges.ptr_eq(edges));
        if !hit {
            let norm_to_raw = norm_order()?;
            let entry = build_dag_reach_entry(
                (verts, verts_raw, norm_to_raw),
                (edges, edges_raw),
                elem_hash,
                val_eq,
            )?;
            self.dag_reach[idx] = Some(entry);
        }
        self.dag_reach[idx].as_ref()
    }

    #[inline]
    pub(crate) fn lookup_tuple2(
        &self,
        a: &Value,
        b: &Value,
    ) -> Option<(usize, u64, u64, Option<Value>)> {
        let tag_a = fast_val_tag(a)?;
        let tag_b = fast_val_tag(b)?;
        let idx = tuple2_cache_slot(tag_a, tag_b);
        let hit = self
            .tuple2_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                (e.tag_a == tag_a
                    && e.tag_b == tag_b
                    && fast_val_same(&e.a, a)
                    && fast_val_same(&e.b, b))
                .then(|| e.result.clone())
            });
        Some((idx, tag_a, tag_b, hit))
    }

    #[inline(never)]
    pub(crate) fn store_tuple2(
        &mut self,
        idx: usize,
        (tag_a, tag_b): (u64, u64),
        a: &Value,
        b: &Value,
        result: &Value,
    ) {
        if self.tuple2_entries.is_empty() {
            self.tuple2_entries.resize_with(TUPLE2_CACHE_SIZE, || None);
        }
        self.tuple2_entries[idx] = Some(Tuple2CacheEntry {
            tag_a,
            tag_b,
            a: a.clone(),
            b: b.clone(),
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_set1(&self, elem: &Value) -> Option<(usize, u64, Option<Value>)> {
        let tag = fast_val_tag(elem)?;
        let idx = set1_cache_slot(tag);
        let hit = self
            .set1_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| (e.tag == tag && fast_val_same(&e.elem, elem)).then(|| e.result.clone()));
        Some((idx, tag, hit))
    }

    #[inline(never)]
    pub(crate) fn store_set1(&mut self, idx: usize, tag: u64, elem: &Value, result: &Value) {
        if self.set1_entries.is_empty() {
            self.set1_entries.resize_with(SET1_CACHE_SIZE, || None);
        }
        self.set1_entries[idx] = Some(Set1CacheEntry {
            tag,
            elem: elem.clone(),
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_dag_mask(
        &self,
        verts: &Value,
        mask: u64,
    ) -> Option<(usize, Option<Value>)> {
        let addr = verts.arc_ptr_addr()?;
        let idx = dag_mask_cache_slot(addr, mask);
        let hit = self
            .dag_mask_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| (e.mask == mask && e.verts.ptr_eq(verts)).then(|| e.result.clone()));
        Some((idx, hit))
    }

    #[inline(never)]
    pub(crate) fn store_dag_mask(&mut self, idx: usize, verts: &Value, mask: u64, result: &Value) {
        if self.dag_mask_entries.is_empty() {
            self.dag_mask_entries
                .resize_with(DAG_MASK_CACHE_SIZE, || None);
        }
        self.dag_mask_entries[idx] = Some(DagMaskCacheEntry {
            verts: verts.clone(),
            mask,
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn lookup_dag_lin(
        &self,
        st: &DagLinState,
        l_key: i32,
        exact_max: bool,
    ) -> Option<(usize, u64, Option<Value>)> {
        let v_hash = diodor_values::fast_hash_value(&st.verts);
        let e_hash = diodor_values::fast_hash_value(&st.edges);
        let mut keys_hash = u64::from(l_key.cast_unsigned()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut m = st.leader_mask;
        while m != 0 {
            let b = usize::try_from(m.trailing_zeros()).ok()?;
            m &= m - 1;
            keys_hash = keys_hash
                .rotate_left(7)
                .wrapping_add(u64::from(st.keys[b].cast_unsigned()))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        let meta =
            (u64::from(st.base_bit) << 9) | (u64::from(st.init_l_bit) << 1) | u64::from(exact_max);
        let h = v_hash
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(e_hash.wrapping_mul(0x517c_c1b7_2722_0a95))
            .wrapping_add(st.leader_mask.wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add(keys_hash)
            .wrapping_add(meta.wrapping_mul(0x94d0_49bb_1331_11eb));
        let mask = u64::try_from(DAG_LIN_CACHE_MASK).unwrap_or(0);
        let idx = usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0);
        let hit = self
            .dag_lin_entries
            .get(idx)
            .and_then(Option::as_ref)
            .and_then(|e| {
                if e.leader_mask != st.leader_mask
                    || e.keys_hash != keys_hash
                    || e.l_key != l_key
                    || e.base_bit != st.base_bit
                    || e.init_l_bit != st.init_l_bit
                    || e.exact_max != exact_max
                    || !e.verts.same_representation(&st.verts)
                    || !e.edges.same_representation(&st.edges)
                {
                    return None;
                }
                let mut m2 = st.leader_mask;
                let mut ki = 0_usize;
                while m2 != 0 {
                    let b = usize::try_from(m2.trailing_zeros()).ok()?;
                    m2 &= m2 - 1;
                    if *e.leader_keys.get(ki)? != st.keys[b] {
                        return None;
                    }
                    ki += 1;
                }
                Some(e.result.clone())
            });
        Some((idx, keys_hash, hit))
    }

    #[inline(never)]
    pub(crate) fn store_dag_lin(
        &mut self,
        idx: usize,
        keys_hash: u64,
        st: &DagLinState,
        l_key: i32,
        exact_max: bool,
        result: &Value,
    ) {
        if self.dag_lin_entries.is_empty() {
            self.dag_lin_entries
                .resize_with(DAG_LIN_CACHE_SIZE, || None);
        }
        let mut leader_keys =
            Vec::with_capacity(usize::try_from(st.leader_mask.count_ones()).unwrap_or(0));
        let mut m = st.leader_mask;
        while m != 0 {
            let Ok(b) = usize::try_from(m.trailing_zeros()) else {
                break;
            };
            m &= m - 1;
            leader_keys.push(st.keys[b]);
        }
        self.dag_lin_entries[idx] = Some(DagLinCacheEntry {
            verts: st.verts.clone(),
            edges: st.edges.clone(),
            leader_mask: st.leader_mask,
            keys_hash,
            leader_keys: leader_keys.into_boxed_slice(),
            l_key,
            base_bit: st.base_bit,
            init_l_bit: st.init_l_bit,
            exact_max,
            result: result.clone(),
        });
    }

    #[inline]
    pub(crate) fn get_or_build_family_cov_index(
        &mut self,
        family: &Value,
        raw: &[Value],
        elem_hash: impl Fn(&Value) -> Option<(u8, u64)>,
        val_eq: impl Fn(&Value, &Value) -> Option<bool>,
    ) -> Option<&FamilyCovIndexEntry> {
        let addr = family.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & PAIR_EDGE_CACHE_MASK;
        if self.family_cov_index.is_empty() {
            self.family_cov_index
                .resize_with(PAIR_EDGE_CACHE_SIZE, || None);
        }
        let hit = self.family_cov_index[idx]
            .as_ref()
            .is_some_and(|e| e.family.ptr_eq(family));
        if !hit {
            let entry = build_family_cov_index_entry(family, raw, elem_hash, val_eq)?;
            self.family_cov_index[idx] = Some(entry);
        }
        self.family_cov_index[idx].as_ref()
    }

    #[inline]
    pub(crate) fn get_or_build_bitset_family(
        &mut self,
        family: &Value,
        raw: &[Value],
        shared_id: u64,
        univ_id: UnivId,
        univ: &Universe,
        atoms: &AtomPool,
    ) -> Option<&BitsetFamilyEntry> {
        if raw.len() > BITSET_FAMILY_INLINE_MEMBERS {
            return None;
        }
        let addr = family.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & BITSET_FAMILY_CACHE_MASK;
        if self.bitset_family.is_empty() {
            self.bitset_family
                .resize_with(BITSET_FAMILY_CACHE_SIZE, || None);
        }
        let hit = self.bitset_family[idx].as_ref().is_some_and(|e| {
            e.shared_id == shared_id && e.univ_id == univ_id && e.family.ptr_eq(family)
        });
        if !hit {
            let entry = build_bitset_family_entry(family, raw, shared_id, univ_id, univ, atoms)?;
            self.bitset_family[idx] = Some(entry);
        }
        self.bitset_family[idx].as_ref()
    }

    #[inline]
    pub(crate) fn lookup_bitset_family_any_univ(
        &self,
        family: &Value,
        shared_id: u64,
    ) -> Option<&BitsetFamilyEntry> {
        if self.bitset_family.is_empty() {
            return None;
        }
        let addr = family.arc_ptr_addr()?;
        let idx = ((addr >> 4) ^ (addr >> 11)) & BITSET_FAMILY_CACHE_MASK;
        let entry = self.bitset_family[idx].as_ref()?;
        (entry.shared_id == shared_id && entry.family.ptr_eq(family)).then_some(entry)
    }

    #[inline]
    pub(crate) fn sync_text_order(&mut self, order_id: u64) {
        if self.text_order_id != order_id {
            self.clear();
            self.text_order_id = order_id;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.map_updates.clear();
        self.int_nested_updates.clear();
        self.op_entries.clear();
        self.build_entries.clear();
        self.tuple2_entries.clear();
        self.set1_entries.clear();
        self.dag_mask_entries.clear();
        self.dag_lin_entries.clear();
        self.rec_memo.clear();
        self.set_order.clear();
        self.set_idx_order.clear();
        self.pair_edge_index.clear();
        self.elem_set_index.clear();
        self.record_set_index.clear();
        self.pair_src_index.clear();
        self.pair_src_unordered.clear();
        self.dag_reach.clear();
        self.family_cov_index.clear();
        self.bitset_family.clear();
        self.union_probes = 0;
        self.union_hits = 0;
        self.union_skip_rem = 0;
    }

    #[inline]
    pub(crate) const fn should_use_union_cache(&mut self) -> bool {
        if self.union_skip_rem > 0 {
            self.union_skip_rem -= 1;
            if self.union_skip_rem == 0 {
                self.union_probes = 0;
                self.union_hits = 0;
            }
            return false;
        }
        if self.union_probes >= 256 && self.union_hits.saturating_mul(8) < self.union_probes {
            self.union_skip_rem = 16_383;
            return false;
        }
        true
    }

    #[inline]
    pub(crate) const fn record_union_cache(&mut self, hit: bool) {
        if self.union_probes >= 1024 {
            self.union_probes >>= 1;
            self.union_hits >>= 1;
        }
        self.union_probes += 1;
        if hit {
            self.union_hits += 1;
        }
    }
}

#[inline]
fn probe_record_slots_fast(
    raw: &[Value],
    slots: &[u32],
    mask: usize,
    elem: &Value,
    elem_vals: &[Value],
    field_kinds: [u8; 8],
    perm_map: Option<[u8; 8]>,
) -> Option<bool> {
    let h = diodor_values::fast_hash_value(elem);
    let mut probe = usize::try_from(h).unwrap_or(0) & mask;
    let len = elem_vals.len();
    for _ in 0..=mask {
        let entry = slots[probe];
        if entry == 0 {
            return Some(false);
        }
        let cand = &raw[usize::try_from(entry - 1).ok()?];
        if cand.ptr_eq(elem) {
            return Some(true);
        }
        if let Some((_, cv, _)) = cand.as_record_parts()
            && cv.len() == len
        {
            let matched = match perm_map {
                None => (0..len)
                    .all(|i| fast_scalar_eq_same_kind(&cv[i], &elem_vals[i], field_kinds[i])),
                Some(perm) => (0..len).all(|i| {
                    fast_scalar_eq_same_kind(
                        &cv[i],
                        &elem_vals[usize::from(perm[i])],
                        field_kinds[i],
                    )
                }),
            };
            if matched {
                return Some(true);
            }
        }
        probe = (probe + 1) & mask;
    }
    Some(false)
}

#[inline]
fn schema_matches_same_order(
    schema: &super::update_cache::RecordSetSchema,
    elem_dom_addr: usize,
) -> bool {
    schema.sample_domain_addr == elem_dom_addr
        || schema
            .same_order_domains
            .iter()
            .any(|d| d.domain_addr() == elem_dom_addr)
}

#[inline]
fn schema_perm_map(
    schema: &super::update_cache::RecordSetSchema,
    elem_dom_addr: usize,
) -> Option<[u8; 8]> {
    schema
        .perm_domains
        .iter()
        .find_map(|(d, perm)| (d.domain_addr() == elem_dom_addr).then_some(*perm))
}

fn cache_perm_domain(
    schema: &mut super::update_cache::RecordSetSchema,
    elem: &Value,
    perm: [u8; 8],
) {
    if schema.perm_domains.len() < 16
        && let Some(ly) = elem.record_layout()
        && !schema
            .perm_domains
            .iter()
            .any(|(d, _)| d.domain_addr() == ly.domain_addr())
    {
        schema.perm_domains.push((ly, perm));
    }
}

fn cache_same_order_domain(schema: &mut super::update_cache::RecordSetSchema, elem: &Value) {
    if schema.same_order_domains.len() < 16
        && let Some(ly) = elem.record_layout()
        && !schema
            .same_order_domains
            .iter()
            .any(|d| d.domain_addr() == ly.domain_addr())
    {
        schema.same_order_domains.push(ly);
    }
}

fn record_set_contains_slow(
    index: &mut super::update_cache::RecordSetIndexEntry,
    raw: &[Value],
    elem: &Value,
    elem_vals: &[Value],
    native: diodor_values::Native<'_>,
) -> Option<bool> {
    let (dom_sig, kind_sig) = super::record_schema_sig(elem)?;
    let Some(schema) = index.schemas.iter_mut().find(|s| s.dom_sig == dom_sig) else {
        let bit = 1_u64.checked_shl(u32::try_from(elem_vals.len()).ok()?)?;
        return ((index.len_mask & bit) == 0).then_some(false);
    };
    if schema.kind_sig != kind_sig {
        return None;
    }
    let sample_idx = schema.sample_idx;
    match super::record_match_domain_and_kinds(&raw[sample_idx], elem) {
        super::RecordSchemaMatch::SameOrder => {
            if elem_vals.len() <= 8 {
                cache_same_order_domain(schema, elem);
                let kinds = schema.field_kinds;
                return probe_record_slots_fast(
                    raw,
                    &index.slots,
                    index.mask,
                    elem,
                    elem_vals,
                    kinds,
                    None,
                );
            }
        }
        super::RecordSchemaMatch::Permuted => {
            if !native.record_keys_ordered(elem) {
                return None;
            }
            if elem_vals.len() <= 8
                && let Some(perm) = compute_record_field_perm(&raw[sample_idx], elem)
            {
                cache_perm_domain(schema, elem, perm);
                let kinds = schema.field_kinds;
                return probe_record_slots_fast(
                    raw,
                    &index.slots,
                    index.mask,
                    elem,
                    elem_vals,
                    kinds,
                    Some(perm),
                );
            }
        }
        super::RecordSchemaMatch::Mismatch => return None,
    }
    probe_record_slots_native(raw, &index.slots, index.mask, elem, native)
}

fn probe_record_slots_native(
    raw: &[Value],
    slots: &[u32],
    mask: usize,
    elem: &Value,
    native: diodor_values::Native<'_>,
) -> Option<bool> {
    let h = diodor_values::fast_hash_value(elem);
    let mut probe = usize::try_from(h).unwrap_or(0) & mask;
    for _ in 0..=mask {
        let entry = slots[probe];
        if entry == 0 {
            return Some(false);
        }
        let cand = &raw[usize::try_from(entry - 1).ok()?];
        if cand.ptr_eq(elem) || native.eq(cand, elem).ok()? {
            return Some(true);
        }
        probe = (probe + 1) & mask;
    }
    Some(false)
}
