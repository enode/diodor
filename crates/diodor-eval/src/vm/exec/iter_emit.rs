//! Integer, constant-domain, and boxed/borrowed set iterator steps plus
//! action-delta emission handlers for the Tier 2 register VM executor.

use diodor_values::{Enumeration, Value};

use super::super::ir::Instr;
use super::super::value::{IterState, ScalarReg};
use super::compound::cached_union_singleton;
use super::{ExecCtx, SetIter, all_same_comparable_shape, borrow_or_mat};

impl<'a> ExecCtx<'a, '_, '_, '_> {
    #[inline]
    pub(super) fn step_iter_emit(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::IterBitsetInit { iter, set } => {
                let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(set) else {
                    return None;
                };
                self.scratch.iters[usize::from(iter)] = IterState::Bitset {
                    univ,
                    remaining: bits,
                };
            }
            Instr::IterBitsetNext { iter, dst, done } => {
                let mut pc = self.pc;
                let ok = self.op_iter_bitset(&mut pc, iter, dst, done);
                self.pc = pc;
                if !ok {
                    return None;
                }
            }
            Instr::IterIntInit { iter, lo, hi } => {
                let (ScalarReg::Int(l), ScalarReg::Int(h)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                if l <= h && h == i32::MAX {
                    return None;
                }
                self.scratch.iters[usize::from(iter)] = IterState::IntRange {
                    cur: l,
                    high: h,
                    done: h < l,
                };
            }
            Instr::IterIntNext { iter, dst, done } => {
                let mut pc = self.pc;
                let res = self.step_iter_int_next(&mut pc, iter, dst, done);
                self.pc = pc;
                return res;
            }
            Instr::IterConstInit { iter, dom } => {
                self.scratch.iters[usize::from(iter)] = IterState::ConstDom { dom, idx: 0 };
            }
            Instr::IterConstTableInit { iter, table, idx } => {
                let ScalarReg::Int(n) = self.scratch.regs.get(idx) else {
                    return None;
                };
                let t = self.prog.const_domain_tables.get(usize::from(table))?;
                let off = i64::from(n).checked_sub(i64::from(t.low))?;
                if off < 0 || off >= i64::from(t.len) {
                    return None;
                }
                let dom = t.base_dom.checked_add(u16::try_from(off).ok()?)?;
                self.scratch.iters[usize::from(iter)] = IterState::ConstDom { dom, idx: 0 };
            }
            Instr::IterConstNextRef { iter, dst, done } => {
                let mut pc = self.pc;
                let res = self.step_iter_const_next_ref(&mut pc, iter, dst, done);
                self.pc = pc;
                return res;
            }
            _ => return self.step_set_iter_and_emit(instr),
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_iter_int_next(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        let IterState::IntRange {
            cur,
            high,
            done: is_done,
        } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return None;
        };
        if *is_done {
            *pc = usize::from(done);
        } else {
            let val = *cur;
            if val >= *high {
                *is_done = true;
            } else {
                *cur = val + 1;
            }
            self.scratch.regs.set_int(dst, val);
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_iter_const_next_ref(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        let IterState::ConstDom { dom, idx } = &mut self.scratch.iters[usize::from(iter)] else {
            return None;
        };
        let slice = self.prog.const_domains.get(usize::from(*dom))?;
        if *idx >= slice.len() {
            *pc = usize::from(done);
        } else {
            self.refs[usize::from(dst)] = Some(&slice[*idx]);
            *idx += 1;
        }
        Some(())
    }

    #[inline]
    fn init_boxed_set_iter(&mut self, src: u8, unordered: bool) -> Option<IterState> {
        if let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(src) {
            return Some(IterState::Bitset {
                univ,
                remaining: bits,
            });
        }
        let v = self.mat(src)?;
        if let Some((lo, hi)) = v.interval_bounds() {
            if lo <= hi && hi == i32::MAX {
                return None;
            }
            return Some(IterState::IntRange {
                cur: lo,
                high: hi,
                done: hi < lo,
            });
        }
        if let Some(raw) = v.explicit_set_raw() {
            if raw.is_empty() {
                return Some(IterState::IntRange {
                    cur: 1,
                    high: 0,
                    done: true,
                });
            }
            let order = if raw.len() == 1 || (unordered && all_same_comparable_shape(raw)) {
                None
            } else {
                self.cached_set_idx_order(&v)?.into_option()
            };
            return Some(IterState::OwnedSet {
                set: v,
                order,
                idx: 0,
            });
        }
        let vals: std::sync::Arc<[Value]> = self
            .native
            .enumerate(&v, Enumeration::Bindings)
            .ok()?
            .collect();
        Some(IterState::OwnedVec { vals, idx: 0 })
    }

    pub(super) fn step_iter_set_next_box(
        &mut self,
        pc: &mut usize,
        iter: u8,
        dst: u8,
        done: u16,
    ) -> Option<()> {
        let scratch = &mut *self.scratch;
        match &mut scratch.iters[usize::from(iter)] {
            IterState::Bitset { univ, remaining } => {
                if *remaining == 0 {
                    *pc = usize::from(done);
                } else {
                    let bit = u8::try_from(remaining.trailing_zeros()).ok()?;
                    *remaining &= *remaining - 1;
                    let u = self.prog.shared.universes.get(usize::from(*univ))?;
                    if let Some(val) = u.elem_to_scalar(bit) {
                        scratch.regs.set_scalar(dst, val);
                    } else {
                        let val = u.elems.get(usize::from(bit))?;
                        scratch.regs.set_boxed(dst, val.clone());
                    }
                }
            }
            IterState::IntRange {
                cur,
                high,
                done: is_done,
            } => {
                if *is_done {
                    *pc = usize::from(done);
                } else {
                    let v = *cur;
                    if v >= *high {
                        *is_done = true;
                    } else {
                        *cur = v + 1;
                    }
                    scratch.regs.set_int(dst, v);
                }
            }
            IterState::OwnedSet { set, order, idx } => {
                let raw = set.explicit_set_raw()?;
                let len = order.as_deref().map_or(raw.len(), <[usize]>::len);
                if *idx >= len {
                    *pc = usize::from(done);
                } else {
                    let raw_idx = order.as_deref().map_or(*idx, |o| o[*idx]);
                    *idx += 1;
                    scratch
                        .regs
                        .store_unboxed(dst, &raw[raw_idx], &self.prog.shared);
                }
            }
            IterState::OwnedVec { vals, idx } => {
                if *idx >= vals.len() {
                    *pc = usize::from(done);
                } else {
                    let pos = *idx;
                    *idx += 1;
                    scratch
                        .regs
                        .store_unboxed(dst, &vals[pos], &self.prog.shared);
                }
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    fn init_set_iter(&mut self, src: u8, unordered: bool) -> Option<SetIter<'a>> {
        let val = self.refs[usize::from(src)]?;
        let raw = val.explicit_set_raw()?;
        let order = if raw.len() <= 1 || (unordered && all_same_comparable_shape(raw)) {
            None
        } else {
            self.cached_set_idx_order(val)?.into_option()
        };
        Some(SetIter::All { raw, order, pos: 0 })
    }

    pub(super) fn step_set_iter_and_emit(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::IterSetInit {
                iter,
                src,
                unordered,
            } => self.set_iters[usize::from(iter)] = Some(self.init_set_iter(src, unordered)?),
            Instr::IterPairEdgesRefInit {
                iter,
                edges,
                verts,
                key,
                unordered,
            } => {
                let it = if unordered
                    && let Some(fast) = self.init_pair_edges_iter_unordered(edges, verts, key)
                {
                    fast
                } else {
                    self.init_pair_edges_iter(edges, verts, key)?
                };
                self.set_iters[usize::from(iter)] = Some(it);
            }
            Instr::IterSetFieldInit {
                iter,
                set,
                field,
                key,
                unordered,
            } => {
                self.set_iters[usize::from(iter)] =
                    Some(self.init_set_field_iter(set, field, key, unordered)?);
            }
            Instr::IterSetField2Init {
                iter,
                set,
                pair,
                key1,
                key2,
                unordered,
            } => {
                self.set_iters[usize::from(iter)] =
                    Some(self.init_set_field2_iter(set, pair, (key1, key2), unordered)?);
            }
            Instr::IterSetInitBox {
                iter,
                src,
                unordered,
            } => {
                self.scratch.iters[usize::from(iter)] = self.init_boxed_set_iter(src, unordered)?;
            }
            Instr::EmitSlot { .. }
            | Instr::EmitSlotUnionSingleton { .. }
            | Instr::SetRepeat { .. }
            | Instr::YieldDelta
            | Instr::ResetDelta => return self.step_emit_delta(instr),
            Instr::RecMemoLookup { .. }
            | Instr::RecMemoStore { .. }
            | Instr::MemoLoad { .. }
            | Instr::MemoStore { .. }
            | Instr::UnivIdx { .. }
            | Instr::IterConstIdx { .. }
            | Instr::ParentMemoLoad { .. }
            | Instr::ParentMemoStore { .. }
            | Instr::ValueMemoLoad { .. }
            | Instr::ValueMemoStore { .. } => return self.step_rec_memo(instr),
            _ => return self.step_powerset_iter(instr),
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_emit_delta(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::EmitSlot { slot, val } => {
                let v = self.mat(val)?;
                self.updates.as_deref_mut()?.push((usize::from(slot), v));
            }
            Instr::EmitSlotUnionSingleton { slot, elem } => {
                let s = usize::from(slot);
                let set = self.cur.get(s)?;
                let mut e_tmp = None;
                let next = {
                    let item = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_union_singleton(&mut self.scratch.update_cache, set, item, self.native)?
                };
                self.updates.as_deref_mut()?.push((s, next));
            }
            Instr::SetRepeat { count } => {
                let ScalarReg::Int(n) = self.scratch.regs.get(count) else {
                    return None;
                };
                let k = u32::try_from(n).ok()?;
                if k == 0 {
                    return None;
                }
                self.repeat = self.repeat.checked_mul(k)?;
            }
            Instr::YieldDelta => {
                let end = self.updates.as_deref()?.len();
                let ranges = self.multi_ranges.as_deref_mut()?;
                for _ in 0..self.repeat {
                    ranges.push((self.yield_mark, end));
                }
                self.repeat = 1;
                self.yield_mark = end;
            }
            Instr::ResetDelta => {
                self.updates.as_deref_mut()?.truncate(self.yield_mark);
                self.repeat = 1;
            }
            _ => return None,
        }
        Some(())
    }
}
