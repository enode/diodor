//! Compound sequence, set, `EXCEPT`, and vector-buffer instruction handlers for
//! the Tier 2 register VM executor.

mod cache_builders;
mod dag;
mod except_buf;
mod family_disjoint;
mod quorum_cover;
mod set_eval;
mod set_ops;

use super::super::ir::Instr;
use super::super::value::ScalarReg;
use super::{ExecCtx, borrow_or_mat, unbox_value};

use cache_builders::{
    cached_append_seq, cached_concat_sequences, cached_slice_sequence, cached_tail_seq,
};

pub(super) use cache_builders::cached_union_singleton;
pub(super) use set_eval::{holds_other_pair, settled};

const OP_SEQ_TAIL: u8 = 1;
const OP_SEQ_APPEND: u8 = 2;
const OP_SET_UNION: u8 = 3;
const OP_SET_REMOVE: u8 = 4;
const OP_SET_TO_REV_SEQ: u8 = 5;
const OP_SEQ_CONCAT: u8 = 6;
const OP_SEQ_SLICE: u8 = 7;
const OP_SET_SUBSET_TRUE: u8 = 8;
const OP_FILTER_TUPLE_BASE: u8 = 16;
const MAX_CACHED_MAP_LEN: usize = 32;
const MAX_CACHED_SEQ_LEN: usize = 16;
const MAX_CACHED_SET_LEN: usize = 32;

impl ExecCtx<'_, '_, '_, '_> {
    #[inline]
    pub(super) fn exec_compound(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BoxIndex { .. }
            | Instr::BoxIndexField { .. }
            | Instr::BoxField { .. }
            | Instr::BoxLen { .. }
            | Instr::BoxHead { .. }
            | Instr::SeqTail { .. }
            | Instr::RefSeqTail { .. }
            | Instr::SeqAppend { .. }
            | Instr::RefSeqAppend { .. }
            | Instr::SeqSubSeq { .. }
            | Instr::RefSeqSubSeq { .. }
            | Instr::SeqConcat { .. } => self.step_seq_access(instr),
            Instr::SetCard { .. }
            | Instr::RefSetCard { .. }
            | Instr::SetContains { .. }
            | Instr::SetSubset { .. }
            | Instr::SetUnionSingleton { .. }
            | Instr::RefSetUnionSingleton { .. }
            | Instr::SetRemoveElem { .. }
            | Instr::RefSetRemoveElem { .. }
            | Instr::SetReplaceElem { .. }
            | Instr::RefSetReplaceElem { .. }
            | Instr::SetBin { .. }
            | Instr::BigUnion { .. }
            | Instr::RefBigUnion { .. }
            | Instr::BigUnionToBitset { .. }
            | Instr::RefBigUnionToBitset { .. }
            | Instr::SetToRevSeq { .. }
            | Instr::FilterEdgesMulti { .. }
            | Instr::DagDescendants { .. }
            | Instr::DagLinInit { .. }
            | Instr::DagLinIterNext { .. }
            | Instr::DagLinMarkLeader { .. }
            | Instr::DagLinRun { .. }
            | Instr::RefFilterTupleFieldEq { .. }
            | Instr::SetDisjoint { .. }
            | Instr::SetDisjointBigUnion { .. }
            | Instr::SetDisjointBigUnionExcept { .. }
            | Instr::RefSetDisjointBigUnionExcept { .. }
            | Instr::IntRange { .. } => self.step_set_ops(instr),
            Instr::ChooseUniqueOwner { .. } | Instr::RefChooseUniqueOwner { .. } => {
                self.step_big_union_or_choose(instr)
            }
            Instr::Except1 { .. }
            | Instr::RefExcept1 { .. }
            | Instr::ExceptField { .. }
            | Instr::RefExceptField { .. }
            | Instr::Except2 { .. }
            | Instr::RefExcept2 { .. }
            | Instr::RefExceptPair { .. }
            | Instr::ExceptFieldIndex { .. }
            | Instr::RefExceptFieldIndex { .. } => self.step_except(instr),
            _ => self.step_vec_buf(instr),
        }
    }

    #[inline]
    fn step_seq_access(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BoxIndex { dst, target, key } => {
                return self.step_box_index(dst, target, key);
            }
            Instr::BoxIndexField {
                dst,
                target,
                key,
                field,
            } => {
                return self.step_box_index_field(self.pc, dst, target, key, field);
            }
            Instr::BoxField { dst, target, field } => {
                return self.step_box_field(self.pc, dst, target, field);
            }
            Instr::BoxLen { dst, target } => {
                let mut t_tmp = None;
                let len = {
                    let t = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        target,
                        &mut t_tmp,
                    )?;
                    i32::try_from(t.seq_len()?).ok()?
                };
                self.scratch.regs.set_int(dst, len);
            }
            Instr::BoxHead { dst, target } => {
                let mut t_tmp = None;
                let res = {
                    let t = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        target,
                        &mut t_tmp,
                    )?;
                    unbox_value(t.seq_get(1)?, &self.prog.shared)
                };
                self.scratch.regs.set_reg_val(dst, res);
            }
            _ => return self.step_seq_mut(instr),
        }
        Some(())
    }

    #[inline]
    fn step_box_index(&mut self, dst: u8, target: u8, key: u8) -> Option<()> {
        let (mut t_tmp, mut k_tmp) = (None, None);
        let res = {
            let t = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            )?;
            let elem = if let ScalarReg::Int(idx) = self.scratch.regs.get(key)
                && let Some(item) = t.seq_get(idx)
            {
                item
            } else {
                let k = borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    key,
                    &mut k_tmp,
                )?;
                self.native.apply(t, k).ok()?
            };
            unbox_value(elem, &self.prog.shared)
        };
        self.scratch.regs.set_reg_val(dst, res);
        Some(())
    }

    #[inline]
    pub(super) fn step_box_index_field(
        &mut self,
        pc: usize,
        dst: u8,
        target: u8,
        key: u8,
        field: u16,
    ) -> Option<()> {
        let slot = self.field_hint_slot_at(pc);
        let (mut t_tmp, mut k_tmp) = (None, None);
        let res = {
            let t = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            )?;
            let elem = if let ScalarReg::Int(idx) = self.scratch.regs.get(key)
                && let Some(item) = t.seq_get(idx)
            {
                item
            } else {
                let k = borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    key,
                    &mut k_tmp,
                )?;
                self.native.apply(t, k).ok()?
            };
            let fname = self.prog.shared.field_vals.get(usize::from(field))?;
            let val = self
                .native
                .field_at_hint(elem, fname, &mut self.scratch.field_hints[slot])
                .ok()?;
            unbox_value(val, &self.prog.shared)
        };
        self.scratch.regs.set_reg_val(dst, res);
        Some(())
    }

    #[inline]
    pub(super) fn step_box_field(
        &mut self,
        pc: usize,
        dst: u8,
        target: u8,
        field: u16,
    ) -> Option<()> {
        let slot = self.field_hint_slot_at(pc);
        let mut t_tmp = None;
        let res = {
            let t = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            )?;
            let fname = self.prog.shared.field_vals.get(usize::from(field))?;
            let val = self
                .native
                .field_at_hint(t, fname, &mut self.scratch.field_hints[slot])
                .ok()?;
            unbox_value(val, &self.prog.shared)
        };
        self.scratch.regs.set_reg_val(dst, res);
        Some(())
    }

    #[inline]
    fn step_seq_mut(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SeqTail { dst, src } => {
                let mut s_tmp = None;
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        src,
                        &mut s_tmp,
                    )?;
                    cached_tail_seq(&mut self.scratch.update_cache, s)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::RefSeqTail { dst, src } => {
                let s = self.refs[usize::from(src)]?;
                let out = cached_tail_seq(&mut self.scratch.update_cache, s)?;
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::SeqAppend { dst, seq, elem } => {
                let (mut s_tmp, mut e_tmp) = (None, None);
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        seq,
                        &mut s_tmp,
                    )?;
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_append_seq(&mut self.scratch.update_cache, s, e)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::RefSeqAppend { dst, seq, elem } => {
                let s = self.refs[usize::from(seq)]?;
                let mut e_tmp = None;
                let out = {
                    let e = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        elem,
                        &mut e_tmp,
                    )?;
                    cached_append_seq(&mut self.scratch.update_cache, s, e)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            _ => return self.step_seq_sub_concat(instr),
        }
        Some(())
    }

    fn step_seq_sub_concat(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SeqSubSeq { dst, seq, lo, hi } => {
                let (ScalarReg::Int(l), ScalarReg::Int(h)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                let mut s_tmp = None;
                let out = {
                    let s = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        seq,
                        &mut s_tmp,
                    )?;
                    cached_slice_sequence(&mut self.scratch.update_cache, s, l, h, false)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::RefSeqSubSeq { dst, seq, lo, hi } => {
                let s = self.refs[usize::from(seq)]?;
                let (ScalarReg::Int(l), ScalarReg::Int(h)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                let out = cached_slice_sequence(&mut self.scratch.update_cache, s, l, h, false)?;
                self.scratch.regs.set_boxed(dst, out);
            }
            Instr::SeqConcat { dst, lhs, rhs } => {
                let (mut a_tmp, mut b_tmp) = (None, None);
                let out = {
                    let a = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        lhs,
                        &mut a_tmp,
                    )?;
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        rhs,
                        &mut b_tmp,
                    )?;
                    cached_concat_sequences(&mut self.scratch.update_cache, a, b)?
                };
                self.scratch.regs.set_boxed(dst, out);
            }
            _ => return None,
        }
        Some(())
    }
}
