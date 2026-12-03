//! Indexed set-field, two-field, and pair-edge borrowed iterators for the
//! Tier 2 register VM executor.

use diodor_values::{Native, SetBindingOrder, Value};

use super::scalar;
use super::{ExecCtx, SetIter, all_same_comparable_shape, borrow_or_mat};

impl<'a> ExecCtx<'a, '_, '_, '_> {
    pub(super) fn cached_set_idx_order(
        &mut self,
        set: &Value,
    ) -> Option<super::super::value::CachedSetIdxOrder> {
        use super::super::value::CachedSetIdxOrder;
        if set.explicit_set_raw().is_some_and(|raw| raw.len() <= 1) {
            return Some(CachedSetIdxOrder::Identity);
        }
        let tid = self.native.text_order_id();
        if let Some(cached) = self.scratch.update_cache.lookup_set_idx_order(tid, set) {
            return Some(cached);
        }
        let ord = match self.native.set_binding_order(set).ok()? {
            SetBindingOrder::Identity(_) => CachedSetIdxOrder::Identity,
            SetBindingOrder::Indexed { order, .. } => {
                CachedSetIdxOrder::Indexed(std::sync::Arc::from(order))
            }
            SetBindingOrder::Interval { .. } => return None,
        };
        if set.explicit_set_raw().is_some() {
            self.scratch
                .update_cache
                .store_set_idx_order(tid, set, &ord);
        }
        Some(ord)
    }

    pub(super) fn init_set_field_iter(
        &mut self,
        set: u8,
        field: u16,
        key: u8,
        unordered: bool,
    ) -> Option<SetIter<'a>> {
        let set_val = self.refs[usize::from(set)]?;
        let raw = set_val.explicit_set_raw()?;
        if raw.is_empty() {
            return Some(SetIter::All {
                raw,
                order: None,
                pos: 0,
            });
        }
        let field_val = self.prog.shared.field_vals.get(usize::from(field))?;
        let indexed = {
            let mut k_tmp = None;
            let key_val = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                key,
                &mut k_tmp,
            )?;
            if unordered {
                self.native
                    .set_record_field_bucket_unordered(set_val, field_val, key_val)
                    .ok()?
            } else {
                self.native
                    .set_record_field_bucket(set_val, field_val, key_val)
                    .ok()?
            }
        };
        if let Some(bucket) = indexed {
            return Some(SetIter::All {
                raw,
                order: Some(bucket),
                pos: 0,
            });
        }
        self.scan_set_field_iter(set_val, raw, field_val, key, unordered)
    }

    fn scan_set_field_iter(
        &mut self,
        set_val: &'a Value,
        raw: &'a [Value],
        field_val: &Value,
        key: u8,
        unordered: bool,
    ) -> Option<SetIter<'a>> {
        let order = if raw.len() <= 1 || (unordered && all_same_comparable_shape(raw)) {
            None
        } else {
            self.cached_set_idx_order(set_val)?.into_option()
        };
        let len = order.as_deref().map_or(raw.len(), <[usize]>::len);
        let hint_slot = self.field_hint_slot();
        if len <= 16 && u16::try_from(raw.len()).is_ok() {
            let mut k_tmp = None;
            let key_val = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                key,
                &mut k_tmp,
            )?;
            let mut indices = [0_u16; 16];
            let mut count = 0_usize;
            for i in 0..len {
                let raw_idx = order.as_deref().map_or(i, |o| o[i]);
                let val = self
                    .native
                    .field_at_hint(
                        &raw[raw_idx],
                        field_val,
                        &mut self.scratch.field_hints[hint_slot],
                    )
                    .ok()?;
                if scalar::fast_val_eq_inline(val, key_val, self.native)? {
                    indices[count] = u16::try_from(raw_idx).ok()?;
                    count += 1;
                }
            }
            return Some(SetIter::BucketInline {
                raw,
                indices,
                len: u8::try_from(count).ok()?,
                pos: 0,
            });
        }
        let key_val = self.mat(key)?;
        let mut matched = Vec::with_capacity(len);
        for i in 0..len {
            let raw_idx = order.as_deref().map_or(i, |o| o[i]);
            let val = self
                .native
                .field_at_hint(
                    &raw[raw_idx],
                    field_val,
                    &mut self.scratch.field_hints[hint_slot],
                )
                .ok()?;
            if scalar::fast_val_eq_inline(val, &key_val, self.native)? {
                matched.push(raw_idx);
            }
        }
        Some(SetIter::All {
            raw,
            order: Some(std::sync::Arc::from(matched)),
            pos: 0,
        })
    }

    pub(super) fn init_set_field2_iter(
        &mut self,
        set: u8,
        pair: u8,
        (key1, key2): (u8, u8),
        unordered: bool,
    ) -> Option<SetIter<'a>> {
        let set_val = self.refs[usize::from(set)]?;
        let raw = set_val.explicit_set_raw()?;
        if raw.is_empty() {
            return Some(SetIter::All {
                raw,
                order: None,
                pos: 0,
            });
        }
        let &(f1, f2) = self.prog.field_pairs.get(usize::from(pair))?;
        let f1_val = self.prog.shared.field_vals.get(usize::from(f1))?;
        let f2_val = self.prog.shared.field_vals.get(usize::from(f2))?;
        let indexed = {
            let (mut k1_tmp, mut k2_tmp) = (None, None);
            let k1_val = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                key1,
                &mut k1_tmp,
            )?;
            let k2_val = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                key2,
                &mut k2_tmp,
            )?;
            self.native
                .set_record_two_field_bucket(set_val, (f1_val, f2_val), (k1_val, k2_val), unordered)
                .ok()?
        };
        if let Some(bucket) = indexed {
            return Some(SetIter::All {
                raw,
                order: Some(bucket),
                pos: 0,
            });
        }
        self.scan_set_two_field_iter(set_val, raw, (f1_val, f2_val), (key1, key2), unordered)
    }

    fn scan_set_two_field_iter(
        &mut self,
        set_val: &'a Value,
        raw: &'a [Value],
        (f1_val, f2_val): (&Value, &Value),
        (key1, key2): (u8, u8),
        unordered: bool,
    ) -> Option<SetIter<'a>> {
        let order = if raw.len() <= 1 || (unordered && all_same_comparable_shape(raw)) {
            None
        } else {
            self.cached_set_idx_order(set_val)?.into_option()
        };
        let len = order.as_deref().map_or(raw.len(), <[usize]>::len);
        if len <= 16 && u16::try_from(raw.len()).is_ok() {
            return self.scan_set_two_field_inline(
                raw,
                order.as_deref(),
                (f1_val, f2_val),
                (key1, key2),
            );
        }
        let hint_slot = self.field_hint_slot();
        let mut hint2 = 0_u8;
        let k1_val = self.mat(key1)?;
        let k2_val = self.mat(key2)?;
        let mut matched = Vec::with_capacity(len);
        for i in 0..len {
            let raw_idx = order.as_deref().map_or(i, |o| o[i]);
            let v1 = self
                .native
                .field_at_hint(
                    &raw[raw_idx],
                    f1_val,
                    &mut self.scratch.field_hints[hint_slot],
                )
                .ok()?;
            if !scalar::fast_val_eq_inline(v1, &k1_val, self.native)? {
                continue;
            }
            let v2 = self
                .native
                .field_at_hint(&raw[raw_idx], f2_val, &mut hint2)
                .ok()?;
            if scalar::fast_val_eq_inline(v2, &k2_val, self.native)? {
                matched.push(raw_idx);
            }
        }
        Some(SetIter::All {
            raw,
            order: Some(std::sync::Arc::from(matched)),
            pos: 0,
        })
    }

    fn scan_set_two_field_inline(
        &mut self,
        raw: &'a [Value],
        order: Option<&[usize]>,
        (f1_val, f2_val): (&Value, &Value),
        (key1, key2): (u8, u8),
    ) -> Option<SetIter<'a>> {
        let len = order.map_or(raw.len(), <[usize]>::len);
        let hint_slot = self.field_hint_slot();
        let mut hint2 = 0_u8;
        let (mut k1_tmp, mut k2_tmp) = (None, None);
        let k1_val = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            key1,
            &mut k1_tmp,
        )?;
        let k2_val = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            key2,
            &mut k2_tmp,
        )?;
        let mut indices = [0_u16; 16];
        let mut count = 0_usize;
        for i in 0..len {
            let raw_idx = order.map_or(i, |o| o[i]);
            let v1 = self
                .native
                .field_at_hint(
                    &raw[raw_idx],
                    f1_val,
                    &mut self.scratch.field_hints[hint_slot],
                )
                .ok()?;
            if !scalar::fast_val_eq_inline(v1, k1_val, self.native)? {
                continue;
            }
            let v2 = self
                .native
                .field_at_hint(&raw[raw_idx], f2_val, &mut hint2)
                .ok()?;
            if scalar::fast_val_eq_inline(v2, k2_val, self.native)? {
                indices[count] = u16::try_from(raw_idx).ok()?;
                count += 1;
            }
        }
        Some(SetIter::BucketInline {
            raw,
            indices,
            len: u8::try_from(count).ok()?,
            pos: 0,
        })
    }

    pub(super) fn init_pair_edges_iter_unordered(
        &mut self,
        edges: u8,
        verts: u8,
        key: u8,
    ) -> Option<SetIter<'a>> {
        let edges_val = self.refs[usize::from(edges)]?;
        let verts_val = self.refs[usize::from(verts)]?;
        let key_val = self.refs[usize::from(key)]?;
        let raw = edges_val.explicit_set_raw()?;
        let verts_raw = verts_val.explicit_set_raw()?;
        if !self.scratch.update_cache.has_elem_set_index(verts_val)
            && !all_same_comparable_shape(verts_raw)
        {
            return None;
        }
        if raw.is_empty() {
            return Some(SetIter::PairEdgesInline {
                raw,
                indices: [0; 16],
                len: 0,
                pos: 0,
                verts: verts_val,
            });
        }
        let (kshape, kh) = scalar::fast_elem_hash(key_val)?;
        let native = self.native;
        let entry = self.scratch.update_cache.get_or_build_pair_src_unordered(
            edges_val,
            raw,
            scalar::fast_elem_hash,
            |x, y| scalar::fast_val_eq_inline(x, y, native),
        )?;
        let (indices, len) =
            collect_unordered_pair_edges(entry, raw, (kshape, kh, key_val), native)?;
        Some(SetIter::PairEdgesInline {
            raw,
            indices,
            len,
            pos: 0,
            verts: verts_val,
        })
    }

    pub(super) fn init_pair_edges_iter(
        &mut self,
        edges: u8,
        verts: u8,
        key: u8,
    ) -> Option<SetIter<'a>> {
        let edges_val = self.refs[usize::from(edges)]?;
        let verts_val = self.refs[usize::from(verts)]?;
        let key_val = self.refs[usize::from(key)]?;
        let raw = edges_val.explicit_set_raw()?;
        let tid = self.native.text_order_id();
        if verts_val.explicit_set_raw().is_none_or(|r| r.len() > 1)
            && !self.scratch.update_cache.has_set_idx_order(tid, verts_val)
        {
            let _: super::super::value::CachedSetIdxOrder = self.cached_set_idx_order(verts_val)?;
        }
        let order = self.cached_set_idx_order(edges_val)?.into_option();
        if let Some((start, end)) =
            self.lookup_pair_src_range(edges_val, raw, order.as_deref(), key_val)
        {
            return Some(SetIter::PairEdges {
                raw,
                order,
                pos: start,
                end,
                verts: verts_val,
            });
        }
        let (start, end) = self.search_pair_src_range(raw, order.as_deref(), key_val)?;
        Some(SetIter::PairEdges {
            raw,
            order,
            pos: start,
            end,
            verts: verts_val,
        })
    }

    fn lookup_pair_src_range(
        &mut self,
        edges_val: &Value,
        raw: &[Value],
        order: Option<&[usize]>,
        key_val: &Value,
    ) -> Option<(usize, usize)> {
        if raw.len() < 8 {
            return None;
        }
        let (kshape, kh) = scalar::fast_elem_hash(key_val)?;
        let native = self.native;
        let entry = self.scratch.update_cache.get_or_build_pair_src_index(
            edges_val,
            raw,
            order,
            scalar::fast_elem_hash,
            |x, y| scalar::fast_val_eq_inline(x, y, native),
        )?;
        if entry.shape != kshape {
            return None;
        }
        let mask = entry.mask;
        let mut probe = usize::try_from(kh).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps <= mask {
            let (s1, end) = entry.slots[probe];
            if s1 == 0 {
                return Some((0, 0));
            }
            let start = usize::from(s1 - 1);
            let elem = raw.get(order.map_or(start, |o| o[start]))?;
            let items = elem.as_tuple()?;
            if items[0].ptr_eq(key_val) || scalar::fast_val_eq_inline(&items[0], key_val, native)? {
                return Some((start, usize::from(end)));
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
        Some((0, 0))
    }

    fn search_pair_src_range(
        &self,
        raw: &[Value],
        order: Option<&[usize]>,
        key_val: &Value,
    ) -> Option<(usize, usize)> {
        let len = order.map_or(raw.len(), <[usize]>::len);
        let at = |i: usize| -> Option<&Value> { raw.get(order.map_or(i, |o| o[i])) };
        let (mut lo, mut hi) = (0_usize, len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let items = at(mid)?.as_tuple()?;
            if items.len() != 2 {
                return None;
            }
            let ord = if items[0].ptr_eq(key_val) {
                std::cmp::Ordering::Equal
            } else {
                self.native.compare(&items[0], key_val).ok()?
            };
            if ord == std::cmp::Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = lo;
        if start > 0 && at(start - 1)?.as_tuple()?.len() != 2 {
            return None;
        }
        let mut end = start;
        while end < len {
            let items = at(end)?.as_tuple()?;
            if items.len() != 2 {
                return None;
            }
            if items[0].ptr_eq(key_val)
                || scalar::fast_val_eq_inline(&items[0], key_val, self.native)?
            {
                end += 1;
            } else {
                break;
            }
        }
        Some((start, end))
    }

    #[inline]
    pub(super) fn step_iter_set_next_ref(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        match self.set_iters[usize::from(iter)].as_mut()? {
            SetIter::All { raw, order, pos } => {
                let len = order.as_deref().map_or(raw.len(), <[usize]>::len);
                if *pos < len {
                    let idx = order.as_deref().map_or(*pos, |o| o[*pos]);
                    *pos += 1;
                    self.refs[usize::from(dst)] = raw.get(idx);
                } else {
                    *pc = usize::from(done);
                }
                Some(())
            }
            SetIter::BucketInline {
                raw,
                indices,
                len,
                pos,
            } => {
                if *pos < *len {
                    let idx = usize::from(indices[usize::from(*pos)]);
                    *pos += 1;
                    self.refs[usize::from(dst)] = raw.get(idx);
                } else {
                    *pc = usize::from(done);
                }
                Some(())
            }
            SetIter::PairEdges { .. } | SetIter::PairEdgesInline { .. } => {
                self.step_iter_pair_edges_next(pc, iter, dst, done)
            }
        }
    }

    #[inline(never)]
    pub(super) fn step_iter_pair_edges_next(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        let cache = &mut self.scratch.update_cache;
        let native = self.native;
        match self.set_iters[usize::from(iter)].as_mut()? {
            SetIter::PairEdges {
                raw,
                order,
                pos,
                end,
                verts,
            } => {
                while *pos < *end {
                    let idx = order.as_deref().map_or(*pos, |o| o[*pos]);
                    *pos += 1;
                    if let Some(nb) =
                        next_pair_edge_neighbor(cache, raw, idx, verts, native).ok()?
                    {
                        self.refs[usize::from(dst)] = Some(nb);
                        return Some(());
                    }
                }
                *pc = usize::from(done);
                Some(())
            }
            SetIter::PairEdgesInline {
                raw,
                indices,
                len,
                pos,
                verts,
            } => {
                while *pos < *len {
                    let idx = usize::from(indices[usize::from(*pos)]);
                    *pos += 1;
                    if let Some(nb) =
                        next_pair_edge_neighbor(cache, raw, idx, verts, native).ok()?
                    {
                        self.refs[usize::from(dst)] = Some(nb);
                        return Some(());
                    }
                }
                *pc = usize::from(done);
                Some(())
            }
            _ => None,
        }
    }
}

#[inline]
fn next_pair_edge_neighbor<'a>(
    cache: &mut super::super::value::VmUpdateCache,
    raw: &'a [Value],
    idx: usize,
    verts: &'a Value,
    native: Native<'_>,
) -> Result<Option<&'a Value>, ()> {
    let elem = raw.get(idx).ok_or(())?;
    let items = elem.as_tuple().ok_or(())?;
    if items.len() != 2 {
        return Err(());
    }
    let nb = &items[1];
    if scalar::fast_explicit_set_contains_cached(cache, verts, nb, native).ok_or(())? {
        Ok(Some(nb))
    } else {
        Ok(None)
    }
}

fn collect_unordered_pair_edges(
    entry: &super::super::value::PairSrcUnorderedEntry,
    raw: &[Value],
    (kshape, kh, key_val): (u8, u64, &Value),
    native: Native<'_>,
) -> Option<([u16; 16], u8)> {
    if entry.shape != kshape {
        return None;
    }
    let mask = entry.mask;
    let mut probe = usize::try_from(kh).unwrap_or(0) & mask;
    let mut steps = 0_usize;
    let mut head = 0_u16;
    while steps <= mask {
        let (rep, h) = entry.slots[probe];
        if rep == 0 {
            break;
        }
        let rep_src = &raw[usize::from(rep - 1)].as_tuple()?[0];
        if rep_src.ptr_eq(key_val) || scalar::fast_val_eq_inline(rep_src, key_val, native)? {
            head = h;
            break;
        }
        probe = (probe + 1) & mask;
        steps += 1;
    }
    let mut indices = [0_u16; 16];
    let mut len = 0_usize;
    let mut cur = head;
    while cur != 0 {
        if len >= indices.len() {
            return None;
        }
        let (raw_idx, nxt) = entry.next[usize::from(cur - 1)];
        indices[len] = raw_idx;
        len += 1;
        cur = nxt;
    }
    Some((indices, u8::try_from(len).ok()?))
}
