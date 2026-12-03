//! DAG descendants, DAG linearization, and tuple/edge filter instruction
//! handlers and evaluation helpers for the Tier 2 register VM executor.

use diodor_values::{Native, SetBindingOrder, Value};

use super::super::super::value::{ScalarReg, VmUpdateCache};
use super::super::{ExecCtx, borrow_or_mat};
use super::OP_FILTER_TUPLE_BASE;
use super::set_eval::{eval_filter_edges_multi, eval_filter_tuple_field_eq};

impl ExecCtx<'_, '_, '_, '_> {
    pub(super) fn step_filter_edges_multi(
        &mut self,
        dst: u8,
        verts: u8,
        edges: u8,
        sources: u8,
    ) -> Option<()> {
        let (mut v_tmp, mut e_tmp, mut s_tmp) = (None, None, None);
        let out = {
            let v = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                verts,
                &mut v_tmp,
            )?;
            let e = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                edges,
                &mut e_tmp,
            )?;
            let s = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                sources,
                &mut s_tmp,
            )?;
            eval_filter_edges_multi(&mut self.scratch.update_cache, v, e, s, self.native)?
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    pub(super) fn step_dag_descendants(
        &mut self,
        dst: u8,
        verts: u8,
        edges: u8,
        sources: u8,
        include_sources: bool,
    ) -> Option<()> {
        let (mut v_tmp, mut e_tmp, mut s_tmp) = (None, None, None);
        let out = {
            let v = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                verts,
                &mut v_tmp,
            )?;
            let e = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                edges,
                &mut e_tmp,
            )?;
            let s = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                sources,
                &mut s_tmp,
            )?;
            eval_dag_descendants(
                &mut self.scratch.update_cache,
                v,
                e,
                s,
                include_sources,
                self.native,
            )?
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    pub(super) fn step_dag_lin_init(
        &mut self,
        dag: u8,
        leader: u8,
        base_v: u8,
        base_hit: u16,
    ) -> Option<()> {
        let (mut d_tmp, mut l_tmp, mut b_tmp) = (None, None, None);
        let d = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            dag,
            &mut d_tmp,
        )?;
        let [verts, edges] = d.as_tuple()? else {
            return None;
        };
        let verts_raw = verts.explicit_set_raw()?;
        let edges_raw = edges.explicit_set_raw()?;
        let base_val = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            base_v,
            &mut b_tmp,
        )?;
        if verts_raw.len() == 1
            && super::super::scalar::fast_val_eq_inline(&verts_raw[0], base_val, self.native)
                == Some(true)
        {
            self.pc = usize::from(base_hit);
            return Some(());
        }
        let leader_val = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            leader,
            &mut l_tmp,
        )?;
        let hit_base = init_dag_lin_state(
            &mut self.scratch.update_cache,
            &mut self.scratch.dag_lin,
            (verts, verts_raw),
            (edges, edges_raw),
            (leader_val, base_val),
            self.native,
        )?;
        if hit_base {
            self.pc = usize::from(base_hit);
        }
        Some(())
    }

    pub(super) fn step_dag_lin_iter_next(&mut self, dst: u8, done: u16) -> Option<()> {
        let st = &mut self.scratch.dag_lin;
        if st.sub_iter_mask == 0 {
            self.pc = usize::from(done);
            return Some(());
        }
        let b = usize::try_from(st.sub_iter_mask.trailing_zeros()).ok()?;
        st.sub_iter_mask &= st.sub_iter_mask - 1;
        st.cur_iter_bit = u8::try_from(b).ok()?;
        let raw_idx = usize::from(st.norm_to_raw[b]);
        let v = st.verts.explicit_set_raw()?.get(raw_idx)?.clone();
        self.scratch.regs.set_boxed(dst, v);
        Some(())
    }

    pub(super) fn step_dag_lin_mark_leader(&mut self, key: u8) -> Option<()> {
        let ScalarReg::Int(k) = self.scratch.regs.get(key) else {
            return None;
        };
        let st = &mut self.scratch.dag_lin;
        let b = usize::from(st.cur_iter_bit);
        if b >= usize::from(st.len) {
            return None;
        }
        st.leader_mask |= 1_u64 << b;
        st.keys[b] = k;
        Some(())
    }

    pub(super) fn step_dag_lin_run(
        &mut self,
        dst: u8,
        init_key: u8,
        exact_max: bool,
    ) -> Option<()> {
        let ScalarReg::Int(l_key) = self.scratch.regs.get(init_key) else {
            return None;
        };
        let cache_slot =
            self.scratch
                .update_cache
                .lookup_dag_lin(&self.scratch.dag_lin, l_key, exact_max);
        if let Some((_, _, Some(hit))) = cache_slot {
            self.scratch.regs.set_boxed(dst, hit);
            return Some(());
        }
        let out = run_dag_linearize_masks(&self.scratch.dag_lin, l_key, exact_max)?;
        if let Some((slot_idx, keys_hash, _)) = cache_slot {
            self.scratch.update_cache.store_dag_lin(
                slot_idx,
                keys_hash,
                &self.scratch.dag_lin,
                l_key,
                exact_max,
                &out,
            );
        }
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    pub(super) fn step_ref_filter_tuple_field_eq(
        &mut self,
        dst: u8,
        set: u8,
        target: u8,
        idx: u8,
        empty_zero: bool,
    ) -> Option<()> {
        let s = self.refs[usize::from(set)]?;
        let raw = s.explicit_set_raw()?;
        if raw.is_empty() {
            self.scratch.regs.set_boxed(dst, Value::empty_set());
            return Some(());
        }
        let mut t_tmp = None;
        let out = {
            let t = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            )?;
            let op_kind =
                (idx <= 16).then(|| OP_FILTER_TUPLE_BASE + idx * 2 + u8::from(empty_zero));
            let cache_slot = op_kind.and_then(|ok| {
                self.scratch
                    .update_cache
                    .lookup_op(ok, s, t)
                    .map(|r| (ok, r))
            });
            if let Some((_, (_, _, Some(hit)))) = cache_slot {
                hit
            } else {
                let res = eval_filter_tuple_field_eq(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    (s, raw),
                    t,
                    (usize::from(idx - 1), empty_zero),
                    self.native,
                )?;
                if let Some((ok, (slot_idx, tag, _))) = cache_slot {
                    self.scratch
                        .update_cache
                        .store_op(slot_idx, ok, tag, s, t, &res);
                }
                res
            }
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }
}

fn init_dag_lin_state(
    cache: &mut VmUpdateCache,
    st: &mut super::super::super::value::DagLinState,
    (verts, verts_raw): (&Value, &[Value]),
    (edges, edges_raw): (&Value, &[Value]),
    (leader_val, base_val): (&Value, &Value),
    native: Native<'_>,
) -> Option<bool> {
    let val_eq = |x: &Value, y: &Value| super::super::scalar::fast_val_eq_inline(x, y, native);
    let entry = cache.get_or_build_dag_reach(
        (verts, verts_raw),
        (edges, edges_raw),
        || dag_norm_order(verts, native),
        super::super::scalar::fast_elem_hash,
        val_eq,
    )?;
    let n = entry.norm_to_raw.len();
    let (bs, bh) = super::super::scalar::fast_elem_hash(base_val)?;
    if bs != entry.shape {
        return None;
    }
    let base_bit = match entry.lookup_vert(verts_raw, base_val, bh, val_eq) {
        super::super::super::value::VertLookup::Found(b) => {
            if n == 1 && b == 0 {
                return Some(true);
            }
            u8::try_from(b).ok()?
        }
        super::super::super::value::VertLookup::Missing => u8::MAX,
        super::super::super::value::VertLookup::Deopt => return None,
    };
    let (ls, lh) = super::super::scalar::fast_elem_hash(leader_val)?;
    if ls != entry.shape {
        return None;
    }
    let super::super::super::value::VertLookup::Found(lb) =
        entry.lookup_vert(verts_raw, leader_val, lh, val_eq)
    else {
        return None;
    };
    st.verts = verts.clone();
    st.edges = edges.clone();
    st.norm_to_raw[..n].copy_from_slice(&entry.norm_to_raw);
    st.reach[..n].copy_from_slice(&entry.reach);
    st.leader_mask = 0;
    st.cur_mask = if n == 64 { u64::MAX } else { (1_u64 << n) - 1 };
    st.sub_iter_mask = entry.reach[lb] | (1_u64 << lb);
    st.base_bit = base_bit;
    st.init_l_bit = u8::try_from(lb).ok()?;
    st.cur_iter_bit = u8::MAX;
    st.len = u8::try_from(n).ok()?;
    Some(false)
}

fn dag_norm_order(verts: &Value, native: Native<'_>) -> Option<Box<[u8]>> {
    match native.set_binding_order(verts).ok()? {
        SetBindingOrder::Identity(raw) => {
            if raw.is_empty() || raw.len() > 64 {
                return None;
            }
            (0..raw.len()).map(|i| u8::try_from(i).ok()).collect()
        }
        SetBindingOrder::Indexed { order, .. } => {
            if order.is_empty() || order.len() > 64 {
                return None;
            }
            order.iter().map(|&i| u8::try_from(i).ok()).collect()
        }
        SetBindingOrder::Interval { .. } => None,
    }
}

fn pick_prev_leader_bit(
    leaders: u64,
    keys: &[i32; 64],
    l_key: i32,
    exact_max: bool,
) -> Option<usize> {
    let mut max_lt: Option<i32> = None;
    let mut m = leaders;
    while m != 0 {
        let b = usize::try_from(m.trailing_zeros()).ok()?;
        m &= m - 1;
        let k = keys[b];
        if k < l_key {
            max_lt = Some(max_lt.map_or(k, |cur| cur.max(k)));
        }
    }
    let mut cand = leaders;
    if exact_max {
        let target = max_lt?;
        while cand != 0 {
            let b = usize::try_from(cand.trailing_zeros()).ok()?;
            cand &= cand - 1;
            if keys[b] == target {
                return Some(b);
            }
        }
    } else {
        while cand != 0 {
            let b = usize::try_from(cand.trailing_zeros()).ok()?;
            cand &= cand - 1;
            if max_lt.is_none_or(|t| keys[b] >= t) {
                return Some(b);
            }
        }
    }
    None
}

fn run_dag_linearize_masks(
    st: &super::super::super::value::DagLinState,
    mut l_key: i32,
    exact_max: bool,
) -> Option<Value> {
    let n = usize::from(st.len);
    let verts_raw = st.verts.explicit_set_raw()?;
    let base_mask = if usize::from(st.base_bit) < n {
        1_u64 << st.base_bit
    } else {
        0
    };
    let mut cur_mask = st.cur_mask;
    let mut l_bit = usize::from(st.init_l_bit);
    let mut chunks = [(0_u64, 0_u8); 64];
    let mut depth = 0_usize;
    while cur_mask != base_mask {
        if depth >= 64 || l_bit >= n {
            return None;
        }
        let l_mask = 1_u64 << l_bit;
        if (cur_mask & l_mask) == 0 {
            return None;
        }
        let dag_l = (st.reach[l_bit] | l_mask) & cur_mask;
        let prev_bit = pick_prev_leader_bit(dag_l & st.leader_mask, &st.keys, l_key, exact_max)?;
        let prev_mask = 1_u64 << prev_bit;
        let dag_prev = (st.reach[prev_bit] | prev_mask) & cur_mask;
        if dag_prev == cur_mask && prev_bit == l_bit {
            return None;
        }
        let rem_minus_l = (dag_l & !dag_prev) & !l_mask;
        chunks[depth] = (rem_minus_l, u8::try_from(l_bit).ok()?);
        depth += 1;
        cur_mask = dag_prev;
        l_bit = prev_bit;
        l_key = st.keys[prev_bit];
    }
    let total_len = chunks[..depth]
        .iter()
        .map(|&(rm, _)| 1 + usize::try_from(rm.count_ones()).unwrap_or(0))
        .sum();
    let mut out = Vec::with_capacity(total_len);
    for &(rm, lb) in chunks[..depth].iter().rev() {
        let mut bits = rm;
        while bits != 0 {
            let b = 63 - usize::try_from(bits.leading_zeros()).ok()?;
            bits &= !(1_u64 << b);
            out.push(verts_raw.get(usize::from(st.norm_to_raw[b]))?.clone());
        }
        out.push(
            verts_raw
                .get(usize::from(st.norm_to_raw[usize::from(lb)]))?
                .clone(),
        );
    }
    Value::tuple(out).ok()
}

fn eval_dag_descendants(
    cache: &mut VmUpdateCache,
    verts: &Value,
    edges: &Value,
    sources: &Value,
    include_sources: bool,
    native: Native<'_>,
) -> Option<Value> {
    let verts_raw = verts.explicit_set_raw()?;
    let edges_raw = edges.explicit_set_raw()?;
    let sources_raw = sources.explicit_set_raw()?;
    if sources_raw.is_empty() {
        return Some(Value::empty_set());
    }
    if edges_raw.is_empty() || verts_raw.is_empty() {
        return Some(if include_sources {
            sources.clone()
        } else {
            Value::empty_set()
        });
    }
    let val_eq = |x: &Value, y: &Value| super::super::scalar::fast_val_eq_inline(x, y, native);
    let entry = cache.get_or_build_dag_reach(
        (verts, verts_raw),
        (edges, edges_raw),
        || dag_norm_order(verts, native),
        super::super::scalar::fast_elem_hash,
        val_eq,
    )?;
    let mut reach_mask = 0_u64;
    for src in sources_raw {
        let (sh, h) = super::super::scalar::fast_elem_hash(src)?;
        if sh != entry.shape {
            return None;
        }
        match entry.lookup_vert(verts_raw, src, h, val_eq) {
            super::super::super::value::VertLookup::Found(u) => {
                reach_mask |= entry.reach[u];
                if include_sources {
                    reach_mask |= 1_u64 << u;
                }
            }
            super::super::super::value::VertLookup::Missing => {
                if include_sources {
                    return None;
                }
            }
            super::super::super::value::VertLookup::Deopt => return None,
        }
    }
    let n = entry.norm_to_raw.len();
    let mut norm_buf = [0_u8; 64];
    norm_buf[..n].copy_from_slice(&entry.norm_to_raw);
    materialize_dag_mask(cache, verts, verts_raw, &norm_buf[..n], reach_mask)
}

fn materialize_dag_mask(
    cache: &mut VmUpdateCache,
    verts: &Value,
    verts_raw: &[Value],
    norm_to_raw: &[u8],
    reach_mask: u64,
) -> Option<Value> {
    if reach_mask == 0 {
        return Some(Value::empty_set());
    }
    let n = norm_to_raw.len();
    let full_mask = if n == 64 { u64::MAX } else { (1_u64 << n) - 1 };
    if reach_mask == full_mask {
        return Some(verts.clone());
    }
    let cache_slot = cache.lookup_dag_mask(verts, reach_mask);
    if let Some((_, Some(hit))) = cache_slot {
        return Some(hit);
    }
    let mut out = Vec::with_capacity(usize::try_from(reach_mask.count_ones()).unwrap_or(0));
    let mut m = reach_mask;
    while m != 0 {
        let idx = usize::try_from(m.trailing_zeros()).ok()?;
        m &= m - 1;
        out.push(verts_raw.get(usize::from(norm_to_raw[idx]))?.clone());
    }
    let res = Value::set(out);
    if let Some((slot_idx, _)) = cache_slot {
        cache.store_dag_mask(slot_idx, verts, reach_mask, &res);
    }
    Some(res)
}
