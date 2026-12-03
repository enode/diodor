//! Recursive-operator, parent-epoch, value-keyed, and indexed-table memoization
//! instruction handlers for the Tier 2 register VM executor.

use super::super::ir::Instr;
use super::super::value::{IterState, ScalarReg};
use super::{ExecCtx, borrow_or_mat};

impl ExecCtx<'_, '_, '_, '_> {
    pub(super) fn step_rec_memo(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RecMemoLookup {
                dst,
                arg0,
                arg1,
                site,
                miss,
            } => self.step_rec_memo_lookup(dst, arg0, arg1, site, miss),
            Instr::RecMemoStore {
                val,
                arg0,
                arg1,
                site,
            } => self.step_rec_memo_store(val, arg0, arg1, site),
            Instr::MemoLoad {
                dst,
                idx,
                table,
                miss,
            } => {
                let mut pc = self.pc;
                let res = self.step_memo_load(&mut pc, dst, idx, table, miss);
                self.pc = pc;
                res
            }
            Instr::MemoStore { val, idx, table } => self.step_memo_store(val, idx, table),
            Instr::UnivIdx { dst, src, univ } => self.step_univ_idx(dst, src, univ),
            Instr::IterConstIdx { dst, iter } => self.step_iter_const_idx(dst, iter),
            Instr::ParentMemoLoad {
                dst,
                key,
                site,
                miss,
            } => {
                let mut pc = self.pc;
                let res = self.step_parent_memo_load(&mut pc, dst, key, site, miss);
                self.pc = pc;
                res
            }
            Instr::ParentMemoStore { val, key, site } => {
                self.step_parent_memo_store(val, key, site)
            }
            Instr::ValueMemoLoad {
                dst,
                key,
                site,
                miss,
            } => {
                let mut pc = self.pc;
                let res = self.step_value_memo_load(&mut pc, dst, key, site, miss);
                self.pc = pc;
                res
            }
            Instr::ValueMemoStore { val, key, site } => self.step_value_memo_store(val, key, site),
            _ => None,
        }
    }

    #[inline]
    fn write_memo_val(
        &mut self,
        dst: u8,
        ret_univ: u16,
        cached: super::super::value::ParentMemoVal,
    ) -> Option<()> {
        match cached {
            super::super::value::ParentMemoVal::Int(i) => self.scratch.regs.set_int(dst, i),
            super::super::value::ParentMemoVal::Bool(b) => self.scratch.regs.set_bool(dst, b),
            super::super::value::ParentMemoVal::Bitset(bits) => {
                if ret_univ == u16::MAX {
                    return None;
                }
                self.scratch.regs.set_bitset(dst, ret_univ, bits);
            }
            super::super::value::ParentMemoVal::Boxed(v) => self.scratch.regs.set_boxed(dst, v),
        }
        Some(())
    }

    #[inline]
    fn read_memo_val(
        &mut self,
        val: u8,
        ret_univ: u16,
    ) -> Result<super::super::value::ParentMemoVal, bool> {
        let entry = match self.scratch.regs.get(val) {
            ScalarReg::Int(i) => super::super::value::ParentMemoVal::Int(i),
            ScalarReg::Bool(b) => super::super::value::ParentMemoVal::Bool(b),
            ScalarReg::Bitset64 { univ, bits } if univ == ret_univ && ret_univ != u16::MAX => {
                super::super::value::ParentMemoVal::Bitset(bits)
            }
            ScalarReg::Boxed if ret_univ == u16::MAX => {
                let v = self.scratch.regs.get_boxed(val).ok_or(false)?.clone();
                super::super::value::ParentMemoVal::Boxed(v)
            }
            _ => {
                if ret_univ != u16::MAX {
                    return Err(true);
                }
                super::super::value::ParentMemoVal::Boxed(self.mat(val).ok_or(false)?)
            }
        };
        Ok(entry)
    }

    #[inline]
    fn step_parent_memo_load(
        &mut self,
        pc: &mut usize,
        dst: u8,
        key: u8,
        site: u8,
        miss: u16,
    ) -> Option<()> {
        let &(site_id, ret_univ, is_target) = self.prog.parent_memo_sites.get(usize::from(site))?;
        let ScalarReg::Int(n) = self.scratch.regs.get(key) else {
            return None;
        };
        let arg_idx = u16::try_from(n).ok()?;
        let Some(cached) = self.scratch.lookup_parent_memo(site_id, arg_idx, is_target) else {
            *pc = usize::from(miss);
            return Some(());
        };
        self.write_memo_val(dst, ret_univ, cached)
    }

    #[inline]
    fn step_parent_memo_store(&mut self, val: u8, key: u8, site: u8) -> Option<()> {
        let &(site_id, ret_univ, is_target) = self.prog.parent_memo_sites.get(usize::from(site))?;
        let ScalarReg::Int(n) = self.scratch.regs.get(key) else {
            return None;
        };
        let arg_idx = u16::try_from(n).ok()?;
        let entry = match self.read_memo_val(val, ret_univ) {
            Ok(e) => e,
            Err(true) => return Some(()),
            Err(false) => return None,
        };
        self.scratch
            .store_parent_memo(site_id, arg_idx, is_target, entry);
        Some(())
    }

    #[inline]
    fn step_value_memo_load(
        &mut self,
        pc: &mut usize,
        dst: u8,
        key: u8,
        site: u8,
        miss: u16,
    ) -> Option<()> {
        let &(site_id, ret_univ, _) = self.prog.parent_memo_sites.get(usize::from(site))?;
        let key_val = self.refs[usize::from(key)]?;
        let Some(cached) = self.scratch.value_memo.lookup(site_id, key_val) else {
            *pc = usize::from(miss);
            return Some(());
        };
        self.write_memo_val(dst, ret_univ, cached)
    }

    #[inline]
    fn step_value_memo_store(&mut self, val: u8, key: u8, site: u8) -> Option<()> {
        let &(site_id, ret_univ, _) = self.prog.parent_memo_sites.get(usize::from(site))?;
        let key_val = self.refs[usize::from(key)]?;
        let entry = match self.read_memo_val(val, ret_univ) {
            Ok(e) => e,
            Err(true) => return Some(()),
            Err(false) => return None,
        };
        self.scratch
            .value_memo
            .store(site_id, key_val.clone(), entry);
        Some(())
    }

    #[inline]
    fn step_memo_load(
        &mut self,
        pc: &mut usize,
        dst: u8,
        idx: u8,
        table: u8,
        miss: u16,
    ) -> Option<()> {
        let ScalarReg::Int(n) = self.scratch.regs.get(idx) else {
            return None;
        };
        let slot = usize::try_from(n).ok()?;
        if slot >= 64 {
            return None;
        }
        let t = usize::from(table);
        if (self.scratch.memo_valid[t] & (1_u64 << slot)) != 0 {
            let val = self.scratch.memo_vals[t][slot].clone();
            self.scratch.regs.set_reg_val(dst, val);
        } else {
            *pc = usize::from(miss);
        }
        Some(())
    }

    #[inline]
    fn step_memo_store(&mut self, val: u8, idx: u8, table: u8) -> Option<()> {
        let ScalarReg::Int(n) = self.scratch.regs.get(idx) else {
            return None;
        };
        let slot = usize::try_from(n).ok()?;
        if slot >= 64 {
            return None;
        }
        let t = usize::from(table);
        self.scratch.memo_vals[t][slot] = self.scratch.regs.get_reg_val(val);
        self.scratch.memo_valid[t] |= 1_u64 << slot;
        Some(())
    }

    #[inline]
    pub(super) fn step_univ_idx(&mut self, dst: u8, src: u8, univ: u16) -> Option<()> {
        let u = self.prog.shared.universes.get(usize::from(univ))?;
        let bit = u.bit_of_reg_slot(&self.scratch.regs, src, &self.prog.shared.atoms)?;
        self.scratch.regs.set_int(dst, i32::from(bit));
        Some(())
    }

    #[inline]
    fn step_iter_const_idx(&mut self, dst: u8, iter: u8) -> Option<()> {
        let IterState::ConstDom { idx, .. } = self.scratch.iters[usize::from(iter)] else {
            return None;
        };
        let pos = idx.checked_sub(1)?;
        self.scratch.regs.set_int(dst, i32::try_from(pos).ok()?);
        Some(())
    }

    fn step_rec_memo_lookup(
        &mut self,
        dst: u8,
        arg0: u8,
        arg1: u8,
        site: u8,
        miss: u16,
    ) -> Option<()> {
        let op_id = *self.prog.rec_op_ids.get(usize::from(site))?;
        let (mut t0, mut t1) = (None, None);
        let hit = {
            let a0 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                arg0,
                &mut t0,
            )?;
            let a1 = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                arg1,
                &mut t1,
            )?;
            self.scratch.update_cache.lookup_rec_memo(op_id, a0, a1)
        };
        if let Some(val) = hit {
            self.scratch.regs.set_boxed(dst, val);
        } else {
            self.pc = usize::from(miss);
        }
        Some(())
    }

    fn step_rec_memo_store(&mut self, val: u8, arg0: u8, arg1: u8, site: u8) -> Option<()> {
        let op_id = *self.prog.rec_op_ids.get(usize::from(site))?;
        let (mut t0, mut t1, mut tv) = (None, None, None);
        let a0 = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            arg0,
            &mut t0,
        )?;
        let a1 = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            arg1,
            &mut t1,
        )?;
        let v = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            val,
            &mut tv,
        )?;
        self.scratch.update_cache.store_rec_memo(op_id, a0, a1, v);
        Some(())
    }
}
