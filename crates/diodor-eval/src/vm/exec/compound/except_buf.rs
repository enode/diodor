//! `EXCEPT` update and vector-buffer / compound-constructor instruction
//! handlers for the Tier 2 register VM executor.

use diodor_values::Value;

use super::super::super::ir::Instr;
use super::super::super::value::ScalarReg;
use super::super::{ExecCtx, borrow_or_mat};
use super::cache_builders::{
    cached_update_entry, cached_update_nested, finish_cached_func, finish_cached_interval_func,
    finish_cached_record, finish_cached_set, finish_cached_tuple, fold_concat_buf,
    update_pair_disjoint,
};
use super::set_eval::fast_union_batch;

impl ExecCtx<'_, '_, '_, '_> {
    #[inline]
    pub(super) fn step_except(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::Except1 {
                dst,
                base,
                key,
                val,
            } => {
                let (mut b_tmp, mut k_tmp, mut v_tmp) = (None, None, None);
                let updated = {
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        base,
                        &mut b_tmp,
                    )?;
                    let k = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        key,
                        &mut k_tmp,
                    )?;
                    let v = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        val,
                        &mut v_tmp,
                    )?;
                    cached_update_entry(&mut self.scratch.update_cache, b, k, v, self.native)?
                };
                self.scratch.regs.set_boxed(dst, updated);
            }
            Instr::ExceptField {
                dst,
                base,
                field,
                val,
            } => {
                let slot = self.field_hint_slot();
                let v = self.mat(val)?;
                let mut b_tmp = None;
                let updated = {
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        base,
                        &mut b_tmp,
                    )?;
                    let fname = self.prog.shared.field_vals.get(usize::from(field))?;
                    self.native
                        .except_field_at_hint(b, fname, v, &mut self.scratch.field_hints[slot])
                        .ok()??
                };
                self.scratch.regs.set_boxed(dst, updated);
            }
            _ => return self.step_except_nested(instr),
        }
        Some(())
    }

    #[inline]
    fn step_except_nested(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::Except2 {
                dst,
                base,
                k1,
                k2,
                val,
            } => {
                let (mut b_tmp, mut k1_tmp, mut k2_tmp, mut v_tmp) = (None, None, None, None);
                let updated = {
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        base,
                        &mut b_tmp,
                    )?;
                    let key1 = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        k1,
                        &mut k1_tmp,
                    )?;
                    let key2 = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        k2,
                        &mut k2_tmp,
                    )?;
                    let v = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        val,
                        &mut v_tmp,
                    )?;
                    cached_update_nested(
                        &mut self.scratch.update_cache,
                        b,
                        key1,
                        key2,
                        v,
                        self.native,
                    )?
                };
                self.scratch.regs.set_boxed(dst, updated);
            }
            Instr::ExceptFieldIndex {
                dst,
                base,
                field,
                idx,
                val,
            } => return self.step_except_field_index(dst, base, field, idx, val),
            _ => return self.step_ref_except(instr),
        }
        Some(())
    }

    fn step_except_field_index(
        &mut self,
        dst: u8,
        base: u8,
        field: u16,
        idx: u8,
        val: u8,
    ) -> Option<()> {
        let slot = self.field_hint_slot();
        let (mut b_tmp, mut k2_tmp, mut v_tmp) = (None, None, None);
        let updated = {
            let b = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                base,
                &mut b_tmp,
            )?;
            let fname = self.prog.shared.field_vals.get(usize::from(field))?;
            let (pos1, mid) = self
                .native
                .find_field_at_hint(b, fname, &mut self.scratch.field_hints[slot])
                .ok()??;
            let key2 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                idx,
                &mut k2_tmp,
            )?;
            let v = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                val,
                &mut v_tmp,
            )?;
            let mid_updated =
                cached_update_entry(&mut self.scratch.update_cache, mid, key2, v, self.native)?;
            self.native.update_entry_at(b, pos1, mid_updated)
        };
        self.scratch.regs.set_boxed(dst, updated);
        Some(())
    }

    #[inline]
    fn step_ref_except(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefExcept1 {
                dst,
                base,
                key,
                val,
            } => {
                let b = self.refs[usize::from(base)]?;
                let (mut k_tmp, mut v_tmp) = (None, None);
                let updated = {
                    let k = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        key,
                        &mut k_tmp,
                    )?;
                    let v = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        val,
                        &mut v_tmp,
                    )?;
                    cached_update_entry(&mut self.scratch.update_cache, b, k, v, self.native)?
                };
                self.scratch.regs.set_boxed(dst, updated);
            }
            Instr::RefExceptField {
                dst,
                base,
                field,
                val,
            } => {
                let slot = self.field_hint_slot();
                let v = self.mat(val)?;
                let b = self.refs[usize::from(base)]?;
                let fname = self.prog.shared.field_vals.get(usize::from(field))?;
                let updated = self
                    .native
                    .except_field_at_hint(b, fname, v, &mut self.scratch.field_hints[slot])
                    .ok()??;
                self.scratch.regs.set_boxed(dst, updated);
            }
            _ => return self.step_ref_except_nested(instr),
        }
        Some(())
    }

    #[inline]
    fn step_ref_except_nested(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefExcept2 {
                dst,
                base,
                k1,
                k2,
                val,
            } => {
                let b = self.refs[usize::from(base)]?;
                let (mut k1_tmp, mut k2_tmp, mut v_tmp) = (None, None, None);
                let updated = {
                    let key1 = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        k1,
                        &mut k1_tmp,
                    )?;
                    let key2 = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        k2,
                        &mut k2_tmp,
                    )?;
                    let v = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        val,
                        &mut v_tmp,
                    )?;
                    cached_update_nested(
                        &mut self.scratch.update_cache,
                        b,
                        key1,
                        key2,
                        v,
                        self.native,
                    )?
                };
                self.scratch.regs.set_boxed(dst, updated);
            }
            Instr::RefExceptPair {
                dst,
                base,
                k1,
                v1,
                k2,
                v2,
            } => return self.step_ref_except_pair(dst, base, (k1, v1), (k2, v2)),
            Instr::RefExceptFieldIndex {
                dst,
                base,
                field,
                idx,
                val,
            } => return self.step_ref_except_field_index(dst, base, field, idx, val),
            _ => return None,
        }
        Some(())
    }

    #[inline]
    fn step_ref_except_field_index(
        &mut self,
        dst: u8,
        base: u8,
        field: u16,
        idx: u8,
        val: u8,
    ) -> Option<()> {
        let slot = self.field_hint_slot();
        let b = self.refs[usize::from(base)]?;
        let fname = self.prog.shared.field_vals.get(usize::from(field))?;
        let (pos1, mid) = self
            .native
            .find_field_at_hint(b, fname, &mut self.scratch.field_hints[slot])
            .ok()??;
        let (mut k2_tmp, mut v_tmp) = (None, None);
        let updated = {
            let key2 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                idx,
                &mut k2_tmp,
            )?;
            let v = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                val,
                &mut v_tmp,
            )?;
            let mid_updated =
                cached_update_entry(&mut self.scratch.update_cache, mid, key2, v, self.native)?;
            self.native.update_entry_at(b, pos1, mid_updated)
        };
        self.scratch.regs.set_boxed(dst, updated);
        Some(())
    }

    #[inline]
    fn step_ref_except_pair(
        &mut self,
        dst: u8,
        base: u8,
        (k1, v1): (u8, u8),
        (k2, v2): (u8, u8),
    ) -> Option<()> {
        let b = self.refs[usize::from(base)]?;
        let (mut k1_tmp, mut v1_tmp, mut k2_tmp, mut v2_tmp) = (None, None, None, None);
        let updated = {
            let key1 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                k1,
                &mut k1_tmp,
            )?;
            let val1 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                v1,
                &mut v1_tmp,
            )?;
            let key2 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                k2,
                &mut k2_tmp,
            )?;
            let val2 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                v2,
                &mut v2_tmp,
            )?;
            update_pair_disjoint(b, (key1, val1), (key2, val2), self.native)?
        };
        self.scratch.regs.set_boxed(dst, updated);
        Some(())
    }

    #[inline]
    pub(super) fn step_vec_buf(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::VecBufInit { buf } => self.scratch.vec_bufs[usize::from(buf)].clear(),
            Instr::VecBufPush { buf, val } => {
                let v = self.mat(val)?;
                self.scratch.vec_bufs[usize::from(buf)].push(v);
            }
            Instr::VecBufPushTake { buf, val } => {
                let v = self.take_mat(val)?;
                self.scratch.vec_bufs[usize::from(buf)].push(v);
            }
            Instr::VecBufPushRef { buf, src } => {
                let v = self.refs[usize::from(src)]?.clone();
                self.scratch.vec_bufs[usize::from(buf)].push(v);
            }
            Instr::VecBufFinishTuple { dst, buf } => {
                let out = finish_cached_tuple(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    &mut self.scratch.vec_bufs[usize::from(buf)],
                )?;
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::VecBufFinishRecord { dst, buf, layout } => {
                let ly = self.prog.shared.record_layouts.get(usize::from(layout))?;
                let out = finish_cached_record(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    layout,
                    ly,
                    &mut self.scratch.vec_bufs[usize::from(buf)],
                );
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::VecBufFinishFunc { dst, buf, layout } => {
                let ly = self.prog.shared.func_layouts.get(usize::from(layout))?;
                let out = finish_cached_func(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    layout,
                    ly,
                    &mut self.scratch.vec_bufs[usize::from(buf)],
                );
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::VecBufFinishIntFunc { dst, buf, lo } => {
                let ScalarReg::Int(low) = self.scratch.regs.get(lo) else {
                    return None;
                };
                let out = finish_cached_interval_func(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    low,
                    &mut self.scratch.vec_bufs[usize::from(buf)],
                )?;
                self.scratch.regs.set_boxed(dst, out);
            }
            _ => return self.step_vec_buf_fold(instr),
        }
        Some(())
    }

    #[inline]
    pub(in super::super) fn step_make_tuple2(&mut self, dst: u8, a: u8, b: u8) -> Option<()> {
        let (mut a_tmp, mut b_tmp) = (None, None);
        let out = {
            let va = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                a,
                &mut a_tmp,
            )?;
            let vb = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                b,
                &mut b_tmp,
            )?;
            if let Some((idx, ta, tb, hit)) = self.scratch.update_cache.lookup_tuple2(va, vb) {
                if let Some(tup) = hit {
                    tup
                } else {
                    let tup = Value::tuple([va.clone(), vb.clone()]).ok()?;
                    self.scratch
                        .update_cache
                        .store_tuple2(idx, (ta, tb), va, vb, &tup);
                    tup
                }
            } else {
                Value::tuple([va.clone(), vb.clone()]).ok()?
            }
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    #[inline]
    pub(in super::super) fn step_make_set1(&mut self, dst: u8, elem: u8) -> Option<()> {
        let mut e_tmp = None;
        let out = {
            let ve = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                elem,
                &mut e_tmp,
            )?;
            if let Some((idx, tag, hit)) = self.scratch.update_cache.lookup_set1(ve) {
                if let Some(set) = hit {
                    set
                } else {
                    let set = Value::set([ve.clone()]);
                    self.scratch.update_cache.store_set1(idx, tag, ve, &set);
                    set
                }
            } else {
                Value::set([ve.clone()])
            }
        };
        self.scratch.regs.set_boxed(dst, out);
        Some(())
    }

    #[inline]
    fn step_vec_buf_fold(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::MakeTuple2 { dst, a, b } => return self.step_make_tuple2(dst, a, b),
            Instr::MakeSet1 { dst, elem } => return self.step_make_set1(dst, elem),
            Instr::VecBufFinishSet { dst, buf } => {
                let out = finish_cached_set(
                    &mut self.scratch.update_cache,
                    self.prog.shared.id,
                    &mut self.scratch.vec_bufs[usize::from(buf)],
                );
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::VecBufFinishSetUnion { dst, base, buf } => {
                let mut b_tmp = None;
                let out = {
                    let base_val = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        base,
                        &mut b_tmp,
                    )?;
                    fast_union_batch(
                        &mut self.scratch.update_cache,
                        base_val,
                        &mut self.scratch.vec_bufs[usize::from(buf)],
                        self.native,
                    )?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::VecBufFoldConcat { dst, base, buf } => {
                let mut b_tmp = None;
                let out = {
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        base,
                        &mut b_tmp,
                    )?;
                    fold_concat_buf(b, &mut self.scratch.vec_bufs[usize::from(buf)])?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            _ => return None,
        }
        Some(())
    }
}
