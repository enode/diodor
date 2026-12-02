//! Scalar, load/borrow, ALU, equality, and bitset instruction handlers for the
//! Tier 2 register VM executor.

use tla_values::{ArithmeticOp, Kind, ModelType, SetBindingOrder, Value, arithmetic, negate};

use super::super::ir::{BitsetBinOp, CmpOp, Instr, IntBinOp, ShapeCheck, SymSetKind};
use super::super::value::{AtomKind, RegFile, ScalarReg, VmShared};
use super::{ExecCtx, borrow_or_mat};

impl<'a> ExecCtx<'a, '_, '_, '_> {
    #[inline]
    pub(super) fn op_load_bitset(&mut self, dst: u8, univ: u16, id: u16) -> bool {
        let Some(&bits) = self.prog.bitsets.get(usize::from(id)) else {
            return false;
        };
        self.scratch.regs.set_bitset(dst, univ, bits);
        true
    }

    #[inline]
    pub(super) fn op_load_const_box(&mut self, dst: u8, id: u16) -> bool {
        let Some(v) = self.prog.consts.get(usize::from(id)) else {
            return false;
        };
        self.scratch.regs.set_boxed(dst, v.clone());
        true
    }

    #[inline]
    pub(super) fn op_load_slot_scalar(&mut self, dst: u8, slot: u16, primed: bool) -> bool {
        self.load_slot_unboxed(dst, usize::from(slot), primed)
    }

    #[inline]
    pub(super) fn op_load_slot_bitset(&mut self, instr: Instr) -> bool {
        let Instr::LoadSlotBitset {
            dst,
            slot,
            univ,
            primed,
        } = instr
        else {
            return false;
        };
        let Some(val) = self.read_slot_val(usize::from(slot), primed) else {
            return false;
        };
        let Some(u) = self.prog.shared.universes.get(usize::from(univ)) else {
            return false;
        };
        let Some(bits) = u.value_to_mask(val, &self.prog.shared.atoms) else {
            return false;
        };
        self.scratch.regs.set_bitset(dst, univ, bits);
        true
    }

    #[inline]
    pub(super) fn op_slot_eq_primed(&mut self, dst: u8, slot: u16) -> bool {
        let s = usize::from(slot);
        let (Some(a), Some(b)) = (self.cur.get(s), self.next.and_then(|n| n.get(s))) else {
            return false;
        };
        let eq = if a.ptr_eq(b) {
            true
        } else {
            let Ok(eq) = self.native.eq(a, b) else {
                return false;
            };
            eq
        };
        self.scratch.regs.set_bool(dst, eq);
        true
    }

    #[inline]
    pub(super) fn op_borrow_slot(&mut self, dst: u8, slot: u16, primed: bool) -> bool {
        let Some(v) = self.borrow_slot_val(usize::from(slot), primed) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(v);
        true
    }

    #[inline]
    pub(super) fn op_borrow_const(&mut self, dst: u8, id: u16) -> bool {
        let Some(v) = self.prog.consts.get(usize::from(id)) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(v);
        true
    }

    #[inline]
    pub(super) fn op_borrow_index(&mut self, dst: u8, base: u8, key: u8) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(found) = self.borrow_index_val(b, key) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(found);
        true
    }

    #[inline]
    pub(super) fn op_borrow_tuple_at(&mut self, dst: u8, base: u8, idx: u8) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(el) = self.borrow_index_val(b, idx) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(el);
        true
    }

    #[inline]
    pub(super) fn op_borrow_field(&mut self, dst: u8, base: u8, field: u16, pc: usize) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(found) = self.borrow_field_val(b, field, pc) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(found);
        true
    }

    #[inline]
    fn borrow_field_val(&mut self, b: &'a Value, field: u16, pc: usize) -> Option<&'a Value> {
        let fname = self.prog.shared.field_vals.get(usize::from(field))?;
        let slot = self.field_hint_slot_at(pc);
        self.native
            .field_at_hint(b, fname, &mut self.scratch.field_hints[slot])
            .ok()
    }

    #[inline]
    fn borrow_index_val(&mut self, b: &'a Value, key: u8) -> Option<&'a Value> {
        match self.scratch.regs.get(key) {
            ScalarReg::Int(n) => {
                if let Some(found) = b.seq_get(n) {
                    return Some(found);
                }
            }
            ScalarReg::Atom(id) => {
                let k = self.prog.shared.atoms.value(id)?;
                return self.native.select(b, k).ok().flatten();
            }
            _ => {}
        }
        self.borrow_index_val_slow(b, key)
    }

    #[inline(never)]
    fn borrow_index_val_slow(&mut self, b: &'a Value, key: u8) -> Option<&'a Value> {
        match self.scratch.regs.get(key) {
            ScalarReg::Atom(id) => {
                let k = self.prog.shared.atoms.value(id)?;
                self.native.select(b, k).ok().flatten()
            }
            ScalarReg::Boxed => {
                let k = self.scratch.regs.get_boxed(key)?;
                self.native.select(b, k).ok().flatten()
            }
            _ => {
                let mut k_tmp = None;
                let k = borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    key,
                    &mut k_tmp,
                )?;
                self.native.select(b, k).ok().flatten()
            }
        }
    }

    #[inline]
    pub(super) fn op_borrow_slot_index(
        &mut self,
        dst: u8,
        slot: u16,
        key: u8,
        primed: bool,
    ) -> bool {
        let Some(b) = self.borrow_slot_val(usize::from(slot), primed) else {
            return false;
        };
        let Some(found) = self.borrow_index_val(b, key) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(found);
        true
    }

    #[inline]
    pub(super) fn op_borrow_slot_index_unbox(
        &mut self,
        dst: u8,
        slot: u16,
        key: u8,
        primed: bool,
    ) -> bool {
        let Some(b) = self.borrow_slot_val(usize::from(slot), primed) else {
            return false;
        };
        let Some(found) = self.borrow_index_val(b, key) else {
            return false;
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_borrow_slot_index_field_unbox(
        &mut self,
        dst: u8,
        slot: u16,
        key: u8,
        field: u16,
        primed: bool,
        pc: usize,
    ) -> bool {
        let Some(b) = self.borrow_slot_val(usize::from(slot), primed) else {
            return false;
        };
        let Some(elem) = self.borrow_index_val(b, key) else {
            return false;
        };
        let Some(found) = self.borrow_field_val(elem, field, pc) else {
            return false;
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_borrow_index_unbox(&mut self, dst: u8, base: u8, key: u8) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(found) = self.borrow_index_val(b, key) else {
            return false;
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_borrow_field_unbox(
        &mut self,
        dst: u8,
        base: u8,
        field: u16,
        pc: usize,
    ) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(found) = self.borrow_field_val(b, field, pc) else {
            return false;
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_borrow_index_field_unbox(
        &mut self,
        dst: u8,
        base: u8,
        key: u8,
        field: u16,
        pc: usize,
    ) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(elem) = self.borrow_index_val(b, key) else {
            return false;
        };
        let Some(found) = self.borrow_field_val(elem, field, pc) else {
            return false;
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_ref_field_eq_int_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefFieldEqIntJumpIfFalse {
            dst,
            base,
            field,
            imm,
            target,
        } = instr
        else {
            return false;
        };
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(fv) = self.borrow_field_val(b, field, *pc) else {
            return false;
        };
        let target_i32 = i32::from(imm);
        let eq = if let Some(a) = fv.as_int() {
            a == target_i32
        } else {
            let rhs_v = Value::int(target_i32);
            let Ok(eq) = self.native.eq(fv, &rhs_v) else {
                return false;
            };
            eq
        };
        self.scratch.regs.set_bool(dst, eq);
        if !eq {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_ref_field_eq_val_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefFieldEqValJumpIfFalse {
            dst,
            base,
            field,
            rhs,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let Some(fv) = self.borrow_field_val(b, u16::from(field), *pc) else {
            return false;
        };
        let Some(eq) = self.ref_eq_val_core(fv, rhs) else {
            return false;
        };
        let res = eq ^ negate;
        self.scratch.regs.set_bool(dst, res);
        if !res {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_ref_eq_val_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefEqValJumpIfFalse {
            dst,
            lhs,
            rhs,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(lv) = self.refs[usize::from(lhs)] else {
            return false;
        };
        let Some(eq) = self.ref_eq_val_core(lv, rhs) else {
            return false;
        };
        let res = eq ^ negate;
        self.scratch.regs.set_bool(dst, res);
        if !res {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    fn ref_eq_val_core(&mut self, lv: &Value, rhs: u8) -> Option<bool> {
        match self.scratch.regs.get(rhs) {
            ScalarReg::Int(b) => match lv.as_int() {
                Some(a) => Some(a == b),
                None => self.eval_ref_eq_val_slow(lv, rhs),
            },
            ScalarReg::Bool(b) => match lv.as_bool() {
                Some(a) => Some(a == b),
                None => self.eval_ref_eq_val_slow(lv, rhs),
            },
            ScalarReg::Atom(id) => {
                if let Some(entry) = self.prog.shared.atoms.get(id) {
                    if entry.canon_id != 0
                        && let Some(lv_cid) = lv.canon_id()
                    {
                        if lv_cid == entry.canon_id {
                            return Some(true);
                        }
                        if can_fast_atom_neq(lv, entry.kind) {
                            return Some(false);
                        }
                    } else if lv.ptr_eq(&entry.value) {
                        return Some(true);
                    }
                }
                self.eval_ref_eq_val_slow(lv, rhs)
            }
            _ => self.eval_ref_eq_val_slow(lv, rhs),
        }
    }

    #[inline]
    pub(super) fn op_int_cmp_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::IntCmpJumpIfFalse {
            dst,
            op,
            lhs,
            rhs,
            target,
        } = instr
        else {
            return false;
        };
        let (ScalarReg::Int(a), ScalarReg::Int(b)) =
            (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
        else {
            return false;
        };
        let res = match op {
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        };
        self.scratch.regs.set_bool(dst, res);
        if !res {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_bitset_test_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::BitsetTestJumpIfFalse {
            set,
            elem,
            univ,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some((bits, bit)) = self.bitset_elem_bit(set, elem, univ) else {
            return false;
        };
        let has = (bits & (1_u64 << bit)) != 0;
        if !(has ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_ref_unbox_scalar(&mut self, dst: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        self.scratch.regs.store_unboxed(dst, v, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn op_ref_to_box(&mut self, dst: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        self.scratch.regs.set_boxed(dst, v.clone());
        true
    }

    #[inline]
    pub(super) fn op_ref_len(&mut self, dst: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        let Some(n) = v.seq_len() else {
            return false;
        };
        let Ok(len) = i32::try_from(n) else {
            return false;
        };
        self.scratch.regs.set_int(dst, len);
        true
    }

    #[inline]
    pub(super) fn op_ref_seq_len_or_neg(&mut self, dst: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        let len = match v.seq_len() {
            Some(n) => {
                let Ok(len) = i32::try_from(n) else {
                    return false;
                };
                len
            }
            None => -1,
        };
        self.scratch.regs.set_int(dst, len);
        true
    }

    #[inline]
    pub(super) fn op_ref_head(&mut self, dst: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        let Some(elem) = v.seq_get(1) else {
            return false;
        };
        self.refs[usize::from(dst)] = Some(elem);
        true
    }

    #[inline]
    pub(super) fn op_int_bin(&mut self, dst: u8, op: IntBinOp, lhs: u8, rhs: u8) -> bool {
        let (ScalarReg::Int(a), ScalarReg::Int(b)) =
            (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
        else {
            return false;
        };
        let Some(res) = (match op {
            IntBinOp::Add => a.checked_add(b),
            IntBinOp::Sub => a.checked_sub(b),
            IntBinOp::Mul => a.checked_mul(b),
            IntBinOp::Div => arithmetic(ArithmeticOp::Div, a, b).ok(),
            IntBinOp::Mod => arithmetic(ArithmeticOp::Mod, a, b).ok(),
            IntBinOp::Min => Some(a.min(b)),
            IntBinOp::Max => Some(a.max(b)),
        }) else {
            return false;
        };
        self.scratch.regs.set_int(dst, res);
        true
    }

    #[inline]
    pub(super) fn op_int_cmp(&mut self, dst: u8, op: CmpOp, lhs: u8, rhs: u8) -> bool {
        let (ScalarReg::Int(a), ScalarReg::Int(b)) =
            (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
        else {
            return false;
        };
        let res = match op {
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        };
        self.scratch.regs.set_bool(dst, res);
        true
    }

    #[inline]
    pub(super) fn op_int_in_range(&mut self, instr: Instr) -> bool {
        let Instr::IntInRange { dst, val, lo, hi } = instr else {
            return false;
        };
        let (ScalarReg::Int(lo_v), ScalarReg::Int(hi_v)) =
            (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
        else {
            return false;
        };
        let res = match self.scratch.regs.get(val) {
            ScalarReg::Int(n) => lo_v <= n && n <= hi_v,
            _ if hi_v < lo_v => false,
            ScalarReg::Atom(id)
                if self
                    .prog
                    .shared
                    .atoms
                    .get(id)
                    .is_some_and(|e| e.kind == AtomKind::UntypedModel) =>
            {
                false
            }
            _ => return false,
        };
        self.scratch.regs.set_bool(dst, res);
        true
    }

    #[inline]
    pub(super) fn op_bool_not(&mut self, dst: u8, src: u8) -> bool {
        let ScalarReg::Bool(b) = self.scratch.regs.get(src) else {
            return false;
        };
        self.scratch.regs.set_bool(dst, !b);
        true
    }

    #[inline]
    fn val_eq_core(&mut self, lhs: u8, rhs: u8) -> Option<bool> {
        match (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs)) {
            (ScalarReg::Int(a), ScalarReg::Int(b)) => Some(a == b),
            (ScalarReg::Bool(a), ScalarReg::Bool(b)) => Some(a == b),
            (ScalarReg::Atom(a), ScalarReg::Atom(b)) => {
                if a == b {
                    return Some(true);
                }
                if let (Some(ea), Some(eb)) =
                    (self.prog.shared.atoms.get(a), self.prog.shared.atoms.get(b))
                    && ea.kind == eb.kind
                    && matches!(ea.kind, AtomKind::String | AtomKind::UntypedModel)
                {
                    return Some(false);
                }
                self.eval_reg_eq_slow(lhs, rhs)
            }
            (
                ScalarReg::Bitset64 { univ: u1, bits: b1 },
                ScalarReg::Bitset64 { univ: u2, bits: b2 },
            ) if u1 == u2 => Some(b1 == b2),
            _ => self.eval_reg_eq_slow(lhs, rhs),
        }
    }

    #[inline]
    pub(super) fn op_val_eq(&mut self, instr: Instr) -> bool {
        let Instr::ValEq {
            dst,
            lhs,
            rhs,
            negate,
        } = instr
        else {
            return false;
        };
        let Some(eq) = self.val_eq_core(lhs, rhs) else {
            return false;
        };
        self.scratch.regs.set_bool(dst, eq ^ negate);
        true
    }

    #[inline]
    pub(super) fn op_val_eq_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::ValEqJumpIfFalse {
            dst,
            lhs,
            rhs,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(eq) = self.val_eq_core(lhs, rhs) else {
            return false;
        };
        let res = eq ^ negate;
        self.scratch.regs.set_bool(dst, res);
        if !res {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline(never)]
    fn eval_reg_eq_slow(&mut self, lhs: u8, rhs: u8) -> Option<bool> {
        self.eval_reg_eq(lhs, rhs)
    }

    #[inline]
    pub(super) fn op_ref_eq_val(&mut self, instr: Instr) -> bool {
        let Instr::RefEqVal {
            dst,
            lhs,
            rhs,
            negate,
        } = instr
        else {
            return false;
        };
        let Some(lv) = self.refs[usize::from(lhs)] else {
            return false;
        };
        let Some(eq) = self.ref_eq_val_core(lv, rhs) else {
            return false;
        };
        self.scratch.regs.set_bool(dst, eq ^ negate);
        true
    }

    #[inline(never)]
    fn eval_ref_eq_val_slow(&mut self, lv: &Value, rhs: u8) -> Option<bool> {
        self.eval_ref_eq_val(lv, rhs)
    }

    #[inline]
    pub(super) fn op_ref_eq_ref(&mut self, instr: Instr) -> bool {
        let Instr::RefEqRef {
            dst,
            lhs,
            rhs,
            negate,
        } = instr
        else {
            return false;
        };
        let (Some(lv), Some(rv)) = (self.refs[usize::from(lhs)], self.refs[usize::from(rhs)])
        else {
            return false;
        };
        let eq = if lv.ptr_eq(rv) {
            true
        } else {
            let Some(eq) = self.eval_ref_eq_ref_slow(lv, rv) else {
                return false;
            };
            eq
        };
        self.scratch.regs.set_bool(dst, eq ^ negate);
        true
    }

    #[inline]
    pub(super) fn op_int_bin_imm(&mut self, dst: u8, op: IntBinOp, lhs: u8, imm: i16) -> bool {
        let ScalarReg::Int(a) = self.scratch.regs.get(lhs) else {
            return false;
        };
        let b = i32::from(imm);
        let Some(res) = (match op {
            IntBinOp::Add => a.checked_add(b),
            IntBinOp::Sub => a.checked_sub(b),
            IntBinOp::Mul => a.checked_mul(b),
            IntBinOp::Div => arithmetic(ArithmeticOp::Div, a, b).ok(),
            IntBinOp::Mod => arithmetic(ArithmeticOp::Mod, a, b).ok(),
            IntBinOp::Min => Some(a.min(b)),
            IntBinOp::Max => Some(a.max(b)),
        }) else {
            return false;
        };
        self.scratch.regs.set_int(dst, res);
        true
    }

    #[inline]
    pub(super) fn op_int_cmp_imm_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::IntCmpImmJumpIfFalse {
            op,
            lhs,
            imm,
            target,
        } = instr
        else {
            return false;
        };
        let ScalarReg::Int(a) = self.scratch.regs.get(lhs) else {
            return false;
        };
        let b = i32::from(imm);
        let res = match op {
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
        };
        if !res {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_val_eq_int_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::ValEqIntJumpIfFalse {
            lhs,
            imm,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let target_i32 = i32::from(imm);
        let eq = if let ScalarReg::Int(a) = self.scratch.regs.get(lhs) {
            a == target_i32
        } else {
            let mut l_tmp = None;
            let Some(lv) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                lhs,
                &mut l_tmp,
            ) else {
                return false;
            };
            let rv = Value::int(target_i32);
            let Ok(eq) = self.native.eq(lv, &rv) else {
                return false;
            };
            eq
        };
        if !(eq ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_val_eq_const_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::ValEqConstJumpIfFalse {
            lhs,
            id,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(cv) = self.prog.consts.get(usize::from(id)) else {
            return false;
        };
        let Some(eq) = self.ref_eq_val_core(cv, lhs) else {
            return false;
        };
        if !(eq ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_ref_eq_const_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefEqConstJumpIfFalse {
            lhs,
            id,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(lv) = self.refs[usize::from(lhs)] else {
            return false;
        };
        let Some(cv) = self.prog.consts.get(usize::from(id)) else {
            return false;
        };
        let eq = if lv.ptr_eq(cv) {
            true
        } else {
            let Some(eq) = self.eval_ref_eq_ref_slow(lv, cv) else {
                return false;
            };
            eq
        };
        if !(eq ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_borrow_index_imm_unbox(&mut self, dst: u8, base: u8, imm: i16) -> bool {
        let Some(b) = self.refs[usize::from(base)] else {
            return false;
        };
        let idx = i32::from(imm);
        let found = if let Some(item) = b.seq_get(idx) {
            item
        } else {
            let k = Value::int(idx);
            let Some(item) = self.native.select(b, &k).ok().flatten() else {
                return false;
            };
            item
        };
        self.scratch
            .regs
            .store_unboxed(dst, found, &self.prog.shared);
        true
    }

    #[inline(never)]
    pub(super) fn op_box_index_imm(&mut self, dst: u8, base: u8, imm: i16) -> bool {
        let idx = i32::from(imm);
        let mut t_tmp = None;
        let Some(res) = ({
            let Some(t) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                base,
                &mut t_tmp,
            ) else {
                return false;
            };
            let elem = if let Some(item) = t.seq_get(idx) {
                item
            } else {
                let k = Value::int(idx);
                let Ok(item) = self.native.apply(t, &k) else {
                    return false;
                };
                item
            };
            Some(super::unbox_value(elem, &self.prog.shared))
        }) else {
            return false;
        };
        self.scratch.regs.set_reg_val(dst, res);
        true
    }

    #[inline(never)]
    pub(super) fn op_ref_set_contains_ref_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefSetContainsRefJumpIfFalse {
            set,
            elem,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let (Some(s), Some(e)) = (self.refs[usize::from(set)], self.refs[usize::from(elem)]) else {
            return false;
        };
        let Some(has) =
            fast_explicit_set_contains_cached(&mut self.scratch.update_cache, s, e, self.native)
        else {
            return false;
        };
        if !(has ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline(never)]
    pub(super) fn op_ref_in_const_set_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefInConstSetJumpIfFalse {
            set,
            elem,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(s) = self.prog.consts.get(usize::from(set)) else {
            return false;
        };
        let Some(e) = self.refs[usize::from(elem)] else {
            return false;
        };
        let Some(has) =
            fast_explicit_set_contains_cached(&mut self.scratch.update_cache, s, e, self.native)
        else {
            return false;
        };
        if !(has ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline(never)]
    pub(super) fn op_ref_set_contains_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        let Instr::RefSetContainsJumpIfFalse {
            set,
            elem,
            negate,
            target,
        } = instr
        else {
            return false;
        };
        let Some(s) = self.refs[usize::from(set)] else {
            return false;
        };
        let mut e_tmp = None;
        let Some(e) = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            elem,
            &mut e_tmp,
        ) else {
            return false;
        };
        let Some(has) =
            fast_explicit_set_contains_cached(&mut self.scratch.update_cache, s, e, self.native)
        else {
            return false;
        };
        if !(has ^ negate) {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    pub(super) fn op_box_len(&mut self, dst: u8, target: u8) -> bool {
        let len = if matches!(self.scratch.regs.get(target), ScalarReg::Boxed) {
            let Some(t) = self.scratch.regs.get_boxed(target) else {
                return false;
            };
            let Some(n) = t.seq_len() else {
                return false;
            };
            let Ok(len) = i32::try_from(n) else {
                return false;
            };
            len
        } else {
            let mut t_tmp = None;
            let Some(t) = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            ) else {
                return false;
            };
            let Some(n) = t.seq_len() else {
                return false;
            };
            let Ok(len) = i32::try_from(n) else {
                return false;
            };
            len
        };
        self.scratch.regs.set_int(dst, len);
        true
    }

    #[inline]
    pub(super) fn op_slot_len(&mut self, dst: u8, slot: u16, primed: bool) -> bool {
        let Some(v) = self.borrow_slot_val(usize::from(slot), primed) else {
            return false;
        };
        let Some(n) = v.seq_len() else {
            return false;
        };
        let Ok(len) = i32::try_from(n) else {
            return false;
        };
        self.scratch.regs.set_int(dst, len);
        true
    }

    #[inline(never)]
    fn eval_ref_eq_ref_slow(&self, lv: &Value, rv: &Value) -> Option<bool> {
        fast_val_eq_inline(lv, rv, self.native)
    }

    #[inline]
    pub(super) fn op_bitset_bin(&mut self, dst: u8, op: BitsetBinOp, lhs: u8, rhs: u8) -> bool {
        let Some((univ, a, b)) = self.bitset_pair(lhs, rhs) else {
            return false;
        };
        let bits = match op {
            BitsetBinOp::Union => a | b,
            BitsetBinOp::Inter => a & b,
            BitsetBinOp::Diff => a & !b,
        };
        self.scratch.regs.set_bitset(dst, univ, bits);
        true
    }

    #[inline]
    pub(super) fn op_bitset_test(&mut self, instr: Instr) -> bool {
        let Instr::BitsetTestBit {
            dst,
            set,
            elem,
            univ,
            negate,
        } = instr
        else {
            return false;
        };
        let Some((bits, bit)) = self.bitset_elem_bit(set, elem, univ) else {
            return false;
        };
        let has = (bits & (1_u64 << bit)) != 0;
        self.scratch.regs.set_bool(dst, has ^ negate);
        true
    }

    #[inline]
    pub(super) fn op_bitset_set(&mut self, instr: Instr) -> bool {
        let Instr::BitsetSetBit {
            dst,
            set,
            elem,
            univ,
            clear,
        } = instr
        else {
            return false;
        };
        let Some((bits, bit)) = self.bitset_elem_bit(set, elem, univ) else {
            return false;
        };
        let next = if clear {
            bits & !(1_u64 << bit)
        } else {
            bits | (1_u64 << bit)
        };
        self.scratch.regs.set_bitset(dst, univ, next);
        true
    }

    #[inline]
    pub(super) fn op_bitset_subset(&mut self, instr: Instr) -> bool {
        let Instr::BitsetSubset {
            dst,
            lhs,
            rhs,
            strict,
        } = instr
        else {
            return false;
        };
        let Some((_, a, b)) = self.bitset_pair(lhs, rhs) else {
            return false;
        };
        let ok = (a & !b) == 0 && (!strict || a != b);
        self.scratch.regs.set_bool(dst, ok);
        true
    }

    #[inline]
    pub(super) fn op_bitset_disjoint(&mut self, instr: Instr) -> bool {
        let Instr::BitsetDisjoint {
            dst,
            lhs,
            rhs,
            negate,
        } = instr
        else {
            return false;
        };
        let Some((_, a, b)) = self.bitset_pair(lhs, rhs) else {
            return false;
        };
        self.scratch.regs.set_bool(dst, ((a & b) == 0) ^ negate);
        true
    }

    #[inline]
    pub(super) fn op_bitset_card(&mut self, dst: u8, src: u8) -> bool {
        let ScalarReg::Bitset64 { bits, .. } = self.scratch.regs.get(src) else {
            return false;
        };
        let Ok(n) = i32::try_from(bits.count_ones()) else {
            return false;
        };
        self.scratch.regs.set_int(dst, n);
        true
    }

    #[inline]
    pub(super) fn op_bitset_to_box(&mut self, dst: u8, src: u8) -> bool {
        let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(src) else {
            return false;
        };
        let Some(v) = self
            .scratch
            .bitset_cache
            .get_or_box(&self.prog.shared, univ, bits)
        else {
            return false;
        };
        self.scratch.regs.set_boxed(dst, v);
        true
    }

    #[inline]
    pub(super) fn step_ref_ops(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefUnboxScalar { dst, src } => {
                let v = self.refs[usize::from(src)]?;
                self.scratch.regs.store_unboxed(dst, v, &self.prog.shared);
            }
            Instr::RefUnboxBitset { dst, src, univ } => {
                let v = self.refs[usize::from(src)]?;
                let u = self.prog.shared.universes.get(usize::from(univ))?;
                let bits = u.value_to_mask(v, &self.prog.shared.atoms)?;
                self.scratch.regs.set_bitset(dst, univ, bits);
            }
            Instr::RefToBox { dst, src } => {
                let v = self.refs[usize::from(src)]?.clone();
                self.scratch.regs.set_boxed(dst, v);
            }
            Instr::RefLen { dst, src } => {
                let v = self.refs[usize::from(src)]?;
                let len = i32::try_from(v.seq_len()?).ok()?;
                self.scratch.regs.set_int(dst, len);
            }
            Instr::RefSeqLenOrNeg { dst, src } => {
                let v = self.refs[usize::from(src)]?;
                let len = match v.seq_len() {
                    Some(n) => i32::try_from(n).ok()?,
                    None => -1,
                };
                self.scratch.regs.set_int(dst, len);
            }
            Instr::RefCheckFuncDom { dst, src, dom } => {
                let ok = self.check_ref_func_dom(src, dom)?;
                self.scratch.regs.set_bool(dst, ok);
            }
            Instr::RefCheckMapLen { .. }
            | Instr::RefIsTupleLen { .. }
            | Instr::RefHasField { .. }
            | Instr::RefHead { .. } => return self.step_ref_meta_ops(instr),
            _ => return self.step_ref_contains_or_shape(instr),
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_ref_meta_ops(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefCheckMapLen { dst, src, len } => {
                let val = self.refs[usize::from(src)]?;
                let ok = matches!(val.kind(), Kind::Record | Kind::Function)
                    && val.entries().ok()?.len() == usize::from(len);
                self.scratch.regs.set_bool(dst, ok);
            }
            Instr::RefIsTupleLen {
                dst,
                src,
                len,
                negate,
            } => {
                let val = self.refs[usize::from(src)]?;
                let items = val.as_tuple()?;
                let want = usize::from(len);
                if items.len() < want {
                    return None;
                }
                self.scratch
                    .regs
                    .set_bool(dst, (items.len() == want) ^ negate);
            }
            Instr::RefHasField { dst, src, field } => {
                let ok = self.check_ref_has_field(src, field)?;
                self.scratch.regs.set_bool(dst, ok);
            }
            Instr::RefHead { dst, src } => {
                let v = self.refs[usize::from(src)]?;
                let elem = v.seq_get(1)?;
                self.refs[usize::from(dst)] = Some(elem);
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    pub(super) fn step_ref_contains_or_shape(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefSetContains {
                dst,
                set,
                elem,
                negate,
            } => {
                let s = self.refs[usize::from(set)]?;
                let mut e_tmp = None;
                let e = borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    elem,
                    &mut e_tmp,
                )?;
                let has = fast_explicit_set_contains_cached(
                    &mut self.scratch.update_cache,
                    s,
                    e,
                    self.native,
                )?;
                self.scratch.regs.set_bool(dst, has ^ negate);
            }
            Instr::RefSetContainsRef {
                dst,
                set,
                elem,
                negate,
            } => {
                let s = self.refs[usize::from(set)]?;
                let e = self.refs[usize::from(elem)]?;
                let has = fast_explicit_set_contains_cached(
                    &mut self.scratch.update_cache,
                    s,
                    e,
                    self.native,
                )?;
                self.scratch.regs.set_bool(dst, has ^ negate);
            }
            Instr::RefSetContainsPairRef { .. }
            | Instr::RefSetContainsPair { .. }
            | Instr::SetContainsPair { .. } => {
                return self.step_ref_contains_pair(instr);
            }
            _ => return self.step_shape_checks(instr),
        }
        Some(())
    }

    #[inline]
    fn step_ref_contains_pair(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefSetContainsPairRef {
                dst,
                set,
                first,
                second,
                negate,
            } => {
                let s = self.refs[usize::from(set)]?;
                let a = self.refs[usize::from(first)]?;
                let b = self.refs[usize::from(second)]?;
                let has = ref_set_contains_pair_cached(
                    &mut self.scratch.update_cache,
                    s,
                    a,
                    b,
                    self.native,
                )?;
                self.scratch.regs.set_bool(dst, has ^ negate);
            }
            Instr::RefSetContainsPair {
                dst,
                set,
                first,
                second,
                negate,
            } => return self.step_ref_contains_pair_regs(dst, set, first, second, negate),
            Instr::SetContainsPair {
                dst,
                set,
                first,
                second,
                negate,
            } => return self.step_set_contains_pair(dst, set, first, second, negate),
            _ => return None,
        }
        Some(())
    }

    #[inline]
    fn step_ref_contains_pair_regs(
        &mut self,
        dst: u8,
        set: u8,
        first: u8,
        second: u8,
        negate: bool,
    ) -> Option<()> {
        let s = self.refs[usize::from(set)]?;
        let (mut a_tmp, mut b_tmp) = (None, None);
        let has = {
            let a = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                first,
                &mut a_tmp,
            )?;
            let b = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                second,
                &mut b_tmp,
            )?;
            ref_set_contains_pair_cached(&mut self.scratch.update_cache, s, a, b, self.native)?
        };
        self.scratch.regs.set_bool(dst, has ^ negate);
        Some(())
    }

    #[inline]
    fn step_set_contains_pair(
        &mut self,
        dst: u8,
        set: u8,
        first: u8,
        second: u8,
        negate: bool,
    ) -> Option<()> {
        let (mut s_tmp, mut a_tmp, mut b_tmp) = (None, None, None);
        let has = {
            let s = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                set,
                &mut s_tmp,
            )?;
            let a = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                first,
                &mut a_tmp,
            )?;
            let b = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                second,
                &mut b_tmp,
            )?;
            ref_set_contains_pair_cached(&mut self.scratch.update_cache, s, a, b, self.native)?
        };
        self.scratch.regs.set_bool(dst, has ^ negate);
        Some(())
    }

    #[inline]
    fn step_shape_checks(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::CheckRefShape { src, shape, field } => {
                let val = self.refs[usize::from(src)]?;
                check_value_shape(val, shape, field, &self.prog.shared, self.native)?;
            }
            Instr::CheckRegShape { src, shape, field } => {
                let mut tmp = None;
                let val = borrow_or_mat(
                    &self.scratch.regs,
                    &self.prog.shared,
                    &mut self.scratch.bitset_cache,
                    src,
                    &mut tmp,
                )?;
                check_value_shape(val, shape, field, &self.prog.shared, self.native)?;
            }
            Instr::CheckSubSeqBounds { seq, lo, hi } => {
                let s = self.refs[usize::from(seq)]?;
                let len = s.seq_len()?;
                let (ScalarReg::Int(l), ScalarReg::Int(h)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                if !subseq_bounds_ok(len, l, h) {
                    return None;
                }
            }
            Instr::CheckSubSeqLenBounds { len, lo, hi } => {
                let (ScalarReg::Int(n), ScalarReg::Int(l), ScalarReg::Int(h)) = (
                    self.scratch.regs.get(len),
                    self.scratch.regs.get(lo),
                    self.scratch.regs.get(hi),
                ) else {
                    return None;
                };
                let seq_len = usize::try_from(n).ok()?;
                if !subseq_bounds_ok(seq_len, l, h) {
                    return None;
                }
            }
            Instr::RefSeqSliceEq { .. }
            | Instr::SeqSliceEqRef { .. }
            | Instr::SeqSliceEqReg { .. }
            | Instr::SeqOverlayOuterEq { .. }
            | Instr::RefSeqEqRegAt { .. } => return self.step_seq_slice_eq(instr),
            _ => return None,
        }
        Some(())
    }

    #[inline]
    fn step_seq_slice_eq(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefSeqSliceEq {
                dst,
                lhs,
                rhs,
                off,
                len,
            } => {
                let (ScalarReg::Int(off_v), ScalarReg::Int(len_v)) =
                    (self.scratch.regs.get(off), self.scratch.regs.get(len))
                else {
                    return None;
                };
                let a = self.refs[usize::from(lhs)]?;
                let b = self.refs[usize::from(rhs)]?;
                let eq = seq_slice_eq(a, b, off_v, len_v, self.native)?;
                self.scratch.regs.set_bool(dst, eq);
            }
            Instr::SeqSliceEqRef { .. } | Instr::SeqSliceEqReg { .. } => {
                return self.step_reg_seq_slice_eq(instr);
            }
            Instr::SeqOverlayOuterEq {
                dst,
                target,
                file,
                off,
                dlen,
                fill,
            } => return self.step_seq_overlay_outer_eq(dst, target, file, off, dlen, fill),
            Instr::RefSeqEqRegAt { dst, lhs, rhs, off } => {
                let ScalarReg::Int(off_v) = self.scratch.regs.get(off) else {
                    return None;
                };
                let a = self.refs[usize::from(lhs)]?;
                let mut r_tmp = None;
                let eq = {
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        rhs,
                        &mut r_tmp,
                    )?;
                    let len_v = i32::try_from(b.seq_len()?).ok()?;
                    seq_slice_eq(a, b, off_v, len_v, self.native)?
                };
                self.scratch.regs.set_bool(dst, eq);
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    fn step_reg_seq_slice_eq(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::SeqSliceEqRef {
                dst,
                lhs,
                rhs,
                off,
                len,
            } => {
                let (ScalarReg::Int(off_v), ScalarReg::Int(len_v)) =
                    (self.scratch.regs.get(off), self.scratch.regs.get(len))
                else {
                    return None;
                };
                let b = self.refs[usize::from(rhs)]?;
                let mut l_tmp = None;
                let eq = {
                    let a = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        lhs,
                        &mut l_tmp,
                    )?;
                    seq_slice_eq(a, b, off_v, len_v, self.native)?
                };
                self.scratch.regs.set_bool(dst, eq);
            }
            Instr::SeqSliceEqReg {
                dst,
                lhs,
                rhs,
                off,
                len,
            } => {
                let (ScalarReg::Int(off_v), ScalarReg::Int(len_v)) =
                    (self.scratch.regs.get(off), self.scratch.regs.get(len))
                else {
                    return None;
                };
                let (mut l_tmp, mut r_tmp) = (None, None);
                let eq = {
                    let a = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        lhs,
                        &mut l_tmp,
                    )?;
                    let b = borrow_or_mat(
                        &self.scratch.regs,
                        &self.prog.shared,
                        &mut self.scratch.bitset_cache,
                        rhs,
                        &mut r_tmp,
                    )?;
                    seq_slice_eq(a, b, off_v, len_v, self.native)?
                };
                self.scratch.regs.set_bool(dst, eq);
            }
            _ => return None,
        }
        Some(())
    }

    fn step_seq_overlay_outer_eq(
        &mut self,
        dst: u8,
        target: u8,
        file: u8,
        off: u8,
        dlen: u8,
        pad: u8,
    ) -> Option<()> {
        let (ScalarReg::Int(off_v), ScalarReg::Int(dlen_v)) =
            (self.scratch.regs.get(off), self.scratch.regs.get(dlen))
        else {
            return None;
        };
        let (mut t_tmp, mut f_tmp, mut pad_tmp) = (None, None, None);
        let eq = {
            let t = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                target,
                &mut t_tmp,
            )?;
            let f = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                file,
                &mut f_tmp,
            )?;
            let fv = borrow_or_mat(
                &self.scratch.regs,
                &self.prog.shared,
                &mut self.scratch.bitset_cache,
                pad,
                &mut pad_tmp,
            )?;
            seq_overlay_outer_eq(t, f, off_v, dlen_v, fv, self.native)?
        };
        self.scratch.regs.set_bool(dst, eq);
        Some(())
    }

    fn check_ref_func_dom(&self, src: u8, dom: u16) -> Option<bool> {
        let val = self.refs[usize::from(src)]?;
        let expected = self.prog.consts.get(usize::from(dom))?;
        if !matches!(val.kind(), Kind::Function | Kind::Record | Kind::Tuple) {
            return Some(false);
        }
        if let Some((1, hi)) = expected.interval_bounds()
            && hi >= 0
        {
            let expected_len = usize::try_from(hi).ok()?;
            if let Some(items) = val.as_tuple() {
                return Some(items.len() == expected_len);
            }
            if let Ok(entries) = val.entries()
                && entries.len() == expected_len
                && entries
                    .enumerate()
                    .all(|(i, (k, _))| i32::try_from(i + 1).ok() == k.as_int())
            {
                return Some(true);
            }
        }
        let actual = self.native.domain(val).ok()?;
        if !self.native.eq(&actual, expected).ok()? {
            return Some(false);
        }
        let expected_elems = self
            .native
            .enumerate(expected, tla_values::Enumeration::Bindings)
            .ok()?;
        let entries = val.entries().ok()?;
        let mut count = 0_usize;
        for ((k, _), ek) in entries.zip(expected_elems) {
            if !k.same_representation(&ek) && !self.native.eq(&k, &ek).ok()? {
                return None;
            }
            count += 1;
        }
        (count == val.entries().ok()?.len()).then_some(true)
    }

    fn check_ref_has_field(&mut self, src: u8, field: u16) -> Option<bool> {
        let val = self.refs[usize::from(src)]?;
        let fname = self.prog.shared.field_vals.get(usize::from(field))?;
        let slot = self.field_hint_slot();
        self.native
            .has_field_at_hint(val, fname, &mut self.scratch.field_hints[slot])
            .ok()
    }

    #[inline]
    pub(super) fn step_alu(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::IntBin { dst, op, lhs, rhs } => {
                let (ScalarReg::Int(a), ScalarReg::Int(b)) =
                    (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
                else {
                    return None;
                };
                let res = match op {
                    IntBinOp::Add => a.checked_add(b)?,
                    IntBinOp::Sub => a.checked_sub(b)?,
                    IntBinOp::Mul => a.checked_mul(b)?,
                    IntBinOp::Div => arithmetic(ArithmeticOp::Div, a, b).ok()?,
                    IntBinOp::Mod => arithmetic(ArithmeticOp::Mod, a, b).ok()?,
                    IntBinOp::Min => a.min(b),
                    IntBinOp::Max => a.max(b),
                };
                self.scratch.regs.set_int(dst, res);
            }
            Instr::IntNeg { dst, src } => {
                let ScalarReg::Int(a) = self.scratch.regs.get(src) else {
                    return None;
                };
                self.scratch.regs.set_int(dst, negate(a).ok()?);
            }
            Instr::IntCmp { dst, op, lhs, rhs } => {
                let (ScalarReg::Int(a), ScalarReg::Int(b)) =
                    (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
                else {
                    return None;
                };
                let res = match op {
                    CmpOp::Lt => a < b,
                    CmpOp::Le => a <= b,
                    CmpOp::Gt => a > b,
                    CmpOp::Ge => a >= b,
                };
                self.scratch.regs.set_bool(dst, res);
            }
            Instr::IntInRange { dst, val, lo, hi } => {
                let (ScalarReg::Int(lo_v), ScalarReg::Int(hi_v)) =
                    (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
                else {
                    return None;
                };
                let res = match self.scratch.regs.get(val) {
                    ScalarReg::Int(n) => lo_v <= n && n <= hi_v,
                    _ if hi_v < lo_v => false,
                    ScalarReg::Atom(id)
                        if self.prog.shared.atoms.get(id)?.kind == AtomKind::UntypedModel =>
                    {
                        false
                    }
                    _ => return None,
                };
                self.scratch.regs.set_bool(dst, res);
            }
            _ => return self.step_eq_bool(instr),
        }
        Some(())
    }

    #[inline]
    fn step_eq_bool(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BoolNot { dst, src } => {
                let ScalarReg::Bool(b) = self.scratch.regs.get(src) else {
                    return None;
                };
                self.scratch.regs.set_bool(dst, !b);
            }
            Instr::CheckSymSet {
                dst,
                val,
                kind,
                negate,
            } => {
                let ok = check_sym_set(&self.scratch.regs, val, kind, &self.prog.shared)?;
                self.scratch.regs.set_bool(dst, ok ^ negate);
            }
            Instr::ValEq {
                dst,
                lhs,
                rhs,
                negate,
            } => {
                let eq = self.eval_reg_eq(lhs, rhs)?;
                self.scratch.regs.set_bool(dst, eq ^ negate);
            }
            Instr::RefEqVal {
                dst,
                lhs,
                rhs,
                negate,
            } => {
                let lv = self.refs[usize::from(lhs)]?;
                let eq = self.eval_ref_eq_val(lv, rhs)?;
                self.scratch.regs.set_bool(dst, eq ^ negate);
            }
            Instr::RefEqRef {
                dst,
                lhs,
                rhs,
                negate,
            } => {
                let lv = self.refs[usize::from(lhs)]?;
                let rv = self.refs[usize::from(rhs)]?;
                let eq = fast_val_eq_inline(lv, rv, self.native)?;
                self.scratch.regs.set_bool(dst, eq ^ negate);
            }
            _ => return None,
        }
        Some(())
    }

    #[inline]
    pub(super) fn eval_ref_eq_val(&mut self, lv: &Value, rhs: u8) -> Option<bool> {
        match self.scratch.regs.get(rhs) {
            ScalarReg::Int(b) => {
                if let Some(a) = lv.as_int() {
                    return Some(a == b);
                }
            }
            ScalarReg::Bool(b) => {
                if let Some(a) = lv.as_bool() {
                    return Some(a == b);
                }
            }
            ScalarReg::Atom(id) => {
                let entry = self.prog.shared.atoms.get(id)?;
                if lv.ptr_eq(&entry.value) {
                    return Some(true);
                }
                match entry.kind {
                    AtomKind::String => {
                        if let (Some(a), Some(b)) = (lv.as_str(), entry.value.as_str()) {
                            return Some(a == b);
                        }
                    }
                    AtomKind::UntypedModel => {
                        if let (Some(a), Some(b)) = (lv.model_name(), entry.value.model_name()) {
                            return Some(a == b);
                        }
                    }
                    AtomKind::TypedModel(tc) => {
                        if let (Some(a), Some(b)) = (lv.model_name(), entry.value.model_name()) {
                            if a == b {
                                return Some(true);
                            }
                            if match lv.model_type() {
                                Some(ModelType::Untyped) => true,
                                Some(ModelType::Typed(lc)) => lc == tc,
                                None => false,
                            } {
                                return Some(false);
                            }
                        }
                    }
                }
                return self.native.eq(lv, &entry.value).ok();
            }
            ScalarReg::Boxed => {
                let rv = self.scratch.regs.get_boxed(rhs)?;
                return fast_val_eq_inline(lv, rv, self.native);
            }
            ScalarReg::Bitset64 { .. } | ScalarReg::Empty => {}
        }
        let mut r_tmp = None;
        let rv = borrow_or_mat(
            &self.scratch.regs,
            &self.prog.shared,
            &mut self.scratch.bitset_cache,
            rhs,
            &mut r_tmp,
        )?;
        Some(lv.ptr_eq(rv) || self.native.eq(lv, rv).ok()?)
    }

    #[inline]
    pub(super) fn eval_reg_eq(&mut self, lhs: u8, rhs: u8) -> Option<bool> {
        match (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs)) {
            (ScalarReg::Int(a), ScalarReg::Int(b)) => Some(a == b),
            (ScalarReg::Bool(a), ScalarReg::Bool(b)) => Some(a == b),
            (ScalarReg::Atom(a), ScalarReg::Atom(b)) => {
                if a == b {
                    Some(true)
                } else if self.prog.shared.atoms.can_compare_eq_fast(a, b) {
                    Some(false)
                } else {
                    None
                }
            }
            (
                ScalarReg::Bitset64 { univ: u1, bits: b1 },
                ScalarReg::Bitset64 { univ: u2, bits: b2 },
            ) if u1 == u2 => Some(b1 == b2),
            (ScalarReg::Bitset64 { univ, bits }, ScalarReg::Boxed) => {
                self.eval_bitset_eq_boxed(univ, bits, lhs, rhs, rhs)
            }
            (ScalarReg::Boxed, ScalarReg::Bitset64 { univ, bits }) => {
                self.eval_bitset_eq_boxed(univ, bits, lhs, rhs, lhs)
            }
            (ScalarReg::Boxed, ScalarReg::Boxed) => {
                let a = self.scratch.regs.get_boxed(lhs)?;
                let b = self.scratch.regs.get_boxed(rhs)?;
                fast_val_eq_inline(a, b, self.native)
            }
            _ => {
                let a = self.mat(lhs)?;
                let b = self.mat(rhs)?;
                self.native.eq(&a, &b).ok()
            }
        }
    }

    #[inline]
    fn eval_bitset_eq_boxed(
        &mut self,
        univ: u16,
        bits: u64,
        lhs: u8,
        rhs: u8,
        box_reg: u8,
    ) -> Option<bool> {
        let b = self.scratch.regs.get_boxed(box_reg)?;
        if b.kind() == Kind::Set
            && let Some(bm) = self
                .prog
                .shared
                .universes
                .get(usize::from(univ))
                .and_then(|u| u.value_to_mask(b, &self.prog.shared.atoms))
        {
            return Some(bm == bits);
        }
        let a = self.mat(lhs)?;
        let bv = self.mat(rhs)?;
        self.native.eq(&a, &bv).ok()
    }

    #[inline]
    fn bitset_elem_bit(&self, set: u8, elem: u8, univ: u16) -> Option<(u64, u8)> {
        let ScalarReg::Bitset64 { univ: su, bits } = self.scratch.regs.get(set) else {
            return None;
        };
        if su != univ {
            return None;
        }
        let u = self.prog.shared.universes.get(usize::from(univ))?;
        let bit = u.bit_of_reg_slot(&self.scratch.regs, elem, &self.prog.shared.atoms)?;
        Some((bits, bit))
    }

    #[inline]
    fn bitset_pair(&self, lhs: u8, rhs: u8) -> Option<(u16, u64, u64)> {
        let (ScalarReg::Bitset64 { univ: u1, bits: a }, ScalarReg::Bitset64 { univ: u2, bits: b }) =
            (self.scratch.regs.get(lhs), self.scratch.regs.get(rhs))
        else {
            return None;
        };
        (u1 == u2).then_some((u1, a, b))
    }

    #[inline]
    pub(super) fn step_bitset_conv(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::BitsetCard { dst, src } => {
                let ScalarReg::Bitset64 { bits, .. } = self.scratch.regs.get(src) else {
                    return None;
                };
                let n = i32::try_from(bits.count_ones()).ok()?;
                self.scratch.regs.set_int(dst, n);
            }
            Instr::BitsetToBox { dst, src } => {
                let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(src) else {
                    return None;
                };
                let v = self
                    .scratch
                    .bitset_cache
                    .get_or_box(&self.prog.shared, univ, bits)?;
                self.scratch.regs.set_boxed(dst, v);
            }
            Instr::BoxToBitset { dst, src, univ } => {
                let bits = match self.scratch.regs.get(src) {
                    ScalarReg::Bitset64 { univ: su, bits } if su == univ => bits,
                    ScalarReg::Boxed => {
                        let v = self.scratch.regs.get_boxed(src)?;
                        self.scratch
                            .bitset_cache
                            .unbox_mask(&self.prog.shared, univ, v)?
                    }
                    _ => return None,
                };
                self.scratch.regs.set_bitset(dst, univ, bits);
            }
            Instr::BitsetInTable {
                dst,
                set,
                univ,
                id,
                negate,
            } => {
                let ScalarReg::Bitset64 { univ: su, bits } = self.scratch.regs.get(set) else {
                    return None;
                };
                if su != univ || bits >= 64 {
                    return None;
                }
                let table = *self.prog.bitsets.get(usize::from(id))?;
                let has = ((table >> bits) & 1) != 0;
                self.scratch.regs.set_bool(dst, has ^ negate);
            }
            _ => return None,
        }
        Some(())
    }
}

#[inline]
fn check_sym_set(regs: &RegFile, reg: u8, kind: SymSetKind, shared: &VmShared) -> Option<bool> {
    match kind {
        SymSetKind::Int => match regs.get(reg) {
            ScalarReg::Int(_) => Some(true),
            ScalarReg::Atom(id) if shared.atoms.get(id)?.kind == AtomKind::UntypedModel => {
                Some(false)
            }
            ScalarReg::Boxed if regs.get_boxed(reg)?.model_type() == Some(ModelType::Untyped) => {
                Some(false)
            }
            _ => None,
        },
        SymSetKind::Nat => match regs.get(reg) {
            ScalarReg::Int(n) => Some(n >= 0),
            ScalarReg::Atom(id) if shared.atoms.get(id)?.kind == AtomKind::UntypedModel => {
                Some(false)
            }
            ScalarReg::Boxed if regs.get_boxed(reg)?.model_type() == Some(ModelType::Untyped) => {
                Some(false)
            }
            _ => None,
        },
        SymSetKind::String => match regs.get(reg) {
            ScalarReg::Atom(id) => match shared.atoms.get(id)?.kind {
                AtomKind::String => Some(true),
                AtomKind::UntypedModel => Some(false),
                AtomKind::TypedModel(_) => None,
            },
            ScalarReg::Boxed => {
                let v = regs.get_boxed(reg)?;
                if v.as_str().is_some() {
                    Some(true)
                } else if v.model_type() == Some(ModelType::Untyped) {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        },
    }
}

#[inline]
fn compare_pair_to_elem(
    a: &Value,
    b: &Value,
    elem: &Value,
    native: tla_values::Native<'_>,
) -> Option<std::cmp::Ordering> {
    let items = elem.as_tuple()?;
    if items.len() != 2 {
        return None;
    }
    let ord0 = if a.ptr_eq(&items[0]) {
        std::cmp::Ordering::Equal
    } else {
        native.compare(a, &items[0]).ok()?
    };
    if ord0 != std::cmp::Ordering::Equal {
        return Some(ord0);
    }
    if b.ptr_eq(&items[1]) {
        return Some(std::cmp::Ordering::Equal);
    }
    native.compare(b, &items[1]).ok()
}

#[inline]
fn fast_scalar_eq(x: &Value, y: &Value, native: tla_values::Native<'_>) -> Option<bool> {
    if let (Some(xi), Some(yi)) = (x.as_int(), y.as_int()) {
        return Some(xi == yi);
    }
    if let (Some(xb), Some(yb)) = (x.as_bool(), y.as_bool()) {
        return Some(xb == yb);
    }
    if x.model_type() == Some(ModelType::Untyped) && y.model_type() == Some(ModelType::Untyped) {
        if x.ptr_eq(y) {
            return Some(true);
        }
        if let (Some(cx), Some(cy)) = (x.canon_id(), y.canon_id()) {
            return Some(cx == cy);
        }
        return Some(x.model_name() == y.model_name());
    }
    if let (Some(xs), Some(ys)) = (x.as_str(), y.as_str()) {
        return Some(x.ptr_eq(y) || xs == ys);
    }
    native.eq(x, y).ok()
}

#[inline]
pub(super) fn fast_val_eq_inline(
    x: &Value,
    y: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if x.ptr_eq(y) {
        return Some(true);
    }
    if let (Some(xt), Some(yt)) = (x.as_tuple(), y.as_tuple()) {
        if xt.len() != yt.len() {
            return Some(false);
        }
        if xt.len() == 2 {
            if let (Some(x1), Some(y1)) = (xt[1].as_int(), yt[1].as_int()) {
                if xt[0].model_type() == Some(ModelType::Untyped)
                    && yt[0].model_type() == Some(ModelType::Untyped)
                {
                    if x1 != y1 {
                        return Some(false);
                    }
                    return Some(
                        xt[0].ptr_eq(&yt[0])
                            || match (xt[0].canon_id(), yt[0].canon_id()) {
                                (Some(cx), Some(cy)) => cx == cy,
                                _ => xt[0].model_name() == yt[0].model_name(),
                            },
                    );
                }
                if let (Some(x0), Some(y0)) = (xt[0].as_int(), yt[0].as_int()) {
                    return Some(x1 == y1 && x0 == y0);
                }
            }
            return Some(
                fast_val_eq_leaf(&xt[0], &yt[0], native)?
                    && fast_val_eq_leaf(&xt[1], &yt[1], native)?,
            );
        }
        if xt.is_empty() {
            return Some(true);
        }
    }
    if x.kind() == Kind::Set
        && y.kind() == Kind::Set
        && let Some(eq) = fast_small_set_eq(x, y, native)
    {
        return Some(eq);
    }
    fast_scalar_eq(x, y, native)
}

#[inline]
fn fast_small_set_eq(x: &Value, y: &Value, native: tla_values::Native<'_>) -> Option<bool> {
    let (xr, yr) = (x.explicit_set_raw()?, y.explicit_set_raw()?);
    if xr.is_empty() {
        return Some(yr.is_empty());
    }
    if yr.is_empty() {
        return Some(false);
    }
    if xr.len() > 8 || yr.len() > 8 {
        return None;
    }
    for a in xr {
        let mut found = false;
        for b in yr {
            if fast_val_eq_leaf(a, b, native)? {
                found = true;
                break;
            }
        }
        if !found {
            return Some(false);
        }
    }
    for b in yr {
        let mut found = false;
        for a in xr {
            if fast_val_eq_leaf(a, b, native)? {
                found = true;
                break;
            }
        }
        if !found {
            return Some(false);
        }
    }
    Some(true)
}

#[inline]
fn fast_model_hash(val: &Value) -> Option<u64> {
    if val.model_type() != Some(ModelType::Untyped) {
        return None;
    }
    if let Some(cid) = val.canon_id() {
        return Some(
            0x3333_0000_0000_0000_u64 ^ u64::from(cid).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        );
    }
    let bytes = val.model_name()?.as_bytes();
    let hash = match bytes {
        [] => 0x3333_0000_0000_0000_u64,
        [b0] => 0x3333_0000_0000_0000_u64 ^ u64::from(*b0).wrapping_mul(0x9e37_79b9_7f4a_7c15),
        [b0, b1] => {
            0x3333_0000_0000_0000_u64
                ^ u64::from(u16::from_le_bytes([*b0, *b1])).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        }
        [b0, b1, b2] => {
            let word = u32::from_le_bytes([*b0, *b1, *b2, 3]);
            0x3333_0000_0000_0000_u64 ^ u64::from(word).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        }
        [b0, b1, b2, b3] => {
            let word = u32::from_le_bytes([*b0, *b1, *b2, *b3]);
            0x3333_0000_0000_0000_u64 ^ u64::from(word).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        }
        _ => {
            let mut acc = 0x3333_0000_0000_0000_u64;
            for &byte in bytes {
                acc = acc.wrapping_mul(0x100_0000_01b3) ^ u64::from(byte);
            }
            acc
        }
    };
    Some(hash)
}

#[inline]
fn fast_model_int_pair_hash(t: &[Value]) -> Option<u64> {
    if t.is_empty() {
        return Some(0x4444_0000_0000_0000_u64);
    }
    if t.len() != 2 {
        return None;
    }
    let n1 = t[1].as_int()?;
    let h0 = fast_model_hash(&t[0])?;
    let h1 = 0x1111_0000_0000_0000_u64 ^ u64::from(n1.cast_unsigned());
    Some(h0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ h1)
}

#[inline]
fn fast_pair_tuple_hash(t: &[Value]) -> Option<(u8, u64)> {
    if let Some(n1) = t[1].as_int() {
        let h1 = 0x1111_0000_0000_0000_u64 ^ u64::from(n1.cast_unsigned());
        if let Some(h0) = fast_model_hash(&t[0]) {
            return Some((4, h0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ h1));
        }
        if let Some(n0) = t[0].as_int() {
            let h0 = 0x1111_0000_0000_0000_u64 ^ u64::from(n0.cast_unsigned());
            return Some((5, h0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ h1));
        }
        return None;
    }
    let (t0, t1) = (t[0].as_tuple()?, t[1].as_tuple()?);
    let h0 = fast_model_int_pair_hash(t0)?;
    let h1 = fast_model_int_pair_hash(t1)?;
    Some((6, h0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ h1))
}

#[inline]
pub(super) fn fast_elem_hash(v: &Value) -> Option<(u8, u64)> {
    match v.kind() {
        Kind::Int => {
            let n = v.as_int()?;
            Some((1, 0x1111_0000_0000_0000_u64 ^ u64::from(n.cast_unsigned())))
        }
        Kind::Bool => {
            let b = v.as_bool()?;
            Some((2, 0x2222_0000_0000_0000_u64 ^ u64::from(b)))
        }
        Kind::Model => fast_model_hash(v).map(|h| (3, h)),
        Kind::Tuple => {
            let t = v.as_tuple()?;
            if t.len() == 2 {
                fast_pair_tuple_hash(t)
            } else if t.is_empty() {
                Some((4, 0x4444_0000_0000_0000_u64))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
pub(super) fn fast_pair_hash(a: &Value, b: &Value) -> Option<(u8, u64)> {
    let (sa, ha) = fast_elem_hash(a)?;
    let (sb, hb) = fast_elem_hash(b)?;
    Some((
        (sa << 3) | sb,
        ha.wrapping_mul(0x517c_c1b7_2722_0a95) ^ hb.rotate_left(17),
    ))
}

#[inline]
fn ref_set_contains_pair_cached(
    cache: &mut super::super::value::VmUpdateCache,
    set: &Value,
    a: &Value,
    b: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if let Some(raw) = set.explicit_set_raw()
        && raw.len() >= 8
        && let Some((shape, h)) = fast_pair_hash(a, b)
        && let Some(index) = cache.get_or_build_pair_edge_index(set, raw, fast_pair_hash)
        && index.shape == shape
    {
        let mask = index.mask;
        let mut probe = usize::try_from(h).unwrap_or(0) & mask;
        let mut steps = 0_usize;
        while steps <= mask {
            let entry = index.slots[probe];
            if entry == 0 {
                return Some(false);
            }
            let elem = &raw[usize::try_from(entry - 1).ok()?];
            let items = elem.as_tuple()?;
            if items.len() != 2 {
                return None;
            }
            if fast_val_eq_inline(a, &items[0], native)?
                && fast_val_eq_inline(b, &items[1], native)?
            {
                return Some(true);
            }
            probe = (probe + 1) & mask;
            steps += 1;
        }
        return Some(false);
    }
    ref_set_contains_pair(set, a, b, native)
}

#[inline]
pub(super) fn fast_explicit_set_contains_cached(
    cache: &mut super::super::value::VmUpdateCache,
    set: &Value,
    elem: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if let Some(raw) = set.explicit_set_raw()
        && raw.len() >= 8
        && !set.is_normalized_explicit_set()
    {
        if elem.kind() == Kind::Record
            && let Some(found) = cache.record_set_contains_cached(set, raw, elem, native)
        {
            return Some(found);
        }
        if let Some(found) =
            cache.elem_set_contains_cached(set, raw, elem, fast_elem_hash, |c, e| {
                fast_val_eq_inline(c, e, native)
            })
        {
            return Some(found);
        }
    }
    fast_explicit_set_contains(set, elem, native)
}

#[inline]
fn fast_val_eq_leaf(x: &Value, y: &Value, native: tla_values::Native<'_>) -> Option<bool> {
    if x.ptr_eq(y) {
        return Some(true);
    }
    if let (Some(xt), Some(yt)) = (x.as_tuple(), y.as_tuple()) {
        if xt.len() != yt.len() {
            return Some(false);
        }
        if xt.len() == 2 {
            if let (Some(x1), Some(y1)) = (xt[1].as_int(), yt[1].as_int())
                && x1 != y1
                && (xt[0].model_type() == Some(ModelType::Untyped)
                    && yt[0].model_type() == Some(ModelType::Untyped)
                    || xt[0].as_int().is_some() && yt[0].as_int().is_some())
            {
                return Some(false);
            }
            return Some(
                fast_scalar_eq(&xt[0], &yt[0], native)? && fast_scalar_eq(&xt[1], &yt[1], native)?,
            );
        }
        if xt.is_empty() {
            return Some(true);
        }
    }
    fast_scalar_eq(x, y, native)
}

#[inline]
pub(super) fn fast_explicit_set_contains(
    set: &Value,
    elem: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if let Some(raw) = set.explicit_set_raw()
        && raw.len() <= 48
        && !set.is_normalized_explicit_set()
    {
        for cand in raw {
            if fast_val_eq_inline(cand, elem, native)? {
                return Some(true);
            }
        }
        return Some(false);
    }
    native.contains(set, elem).ok()
}

#[inline]
fn ref_set_contains_pair(
    set: &Value,
    a: &Value,
    b: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if let Some(raw) = set.explicit_set_raw() {
        for elem in raw {
            let items = elem.as_tuple()?;
            if items.len() != 2 {
                return None;
            }
            if fast_val_eq_inline(a, &items[0], native)?
                && fast_val_eq_inline(b, &items[1], native)?
            {
                return Some(true);
            }
        }
        return Some(false);
    }
    let order = native.set_binding_order(set).ok()?;
    let len = match &order {
        SetBindingOrder::Identity(raw) => raw.len(),
        SetBindingOrder::Indexed { order: idxs, .. } => idxs.len(),
        SetBindingOrder::Interval { low, high } => return (high < low).then_some(false),
    };
    let (mut lo, mut hi) = (0_usize, len);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match compare_pair_to_elem(a, b, order.get_ref(mid)?, native)? {
            std::cmp::Ordering::Less => hi = mid,
            std::cmp::Ordering::Equal => return Some(true),
            std::cmp::Ordering::Greater => lo = mid + 1,
        }
    }
    Some(false)
}

#[inline]
fn seq_elem_at<'v>(val: &'v Value, pos: i32, native: tla_values::Native<'_>) -> Option<&'v Value> {
    if let Some(items) = val.as_tuple() {
        return items.get(usize::try_from(pos.checked_sub(1)?).ok()?);
    }
    native.apply(val, &Value::int(pos)).ok()
}

fn check_value_shape(
    val: &Value,
    shape: ShapeCheck,
    field: u16,
    shared: &VmShared,
    native: tla_values::Native<'_>,
) -> Option<()> {
    match shape {
        ShapeCheck::ScalarInt
        | ShapeCheck::ScalarBool
        | ShapeCheck::ScalarString
        | ShapeCheck::ScalarUntypedModel => value_matches_scalar_shape(val, shape).then_some(()),
        ShapeCheck::SeqInt
        | ShapeCheck::SeqBool
        | ShapeCheck::SeqString
        | ShapeCheck::SeqUntypedModel => seq_matches_shape(val, shape, native),
        ShapeCheck::RecSeqInt
        | ShapeCheck::RecSeqBool
        | ShapeCheck::RecSeqString
        | ShapeCheck::RecSeqUntypedModel => {
            if !matches!(val.kind(), Kind::Record | Kind::Function)
                || val.entries().ok()?.len() != 1
            {
                return None;
            }
            let fname = shared.fields.get(usize::from(field))?;
            let inner = native.field(val, fname).ok()?;
            seq_matches_shape(inner, shape, native)
        }
    }
}

fn subseq_bounds_ok(len: usize, lo: i32, hi: i32) -> bool {
    if lo > hi {
        return true;
    }
    lo >= 1 && usize::try_from(hi).is_ok_and(|h| h <= len)
}

fn seq_slice_eq(
    a: &Value,
    b: &Value,
    off: i32,
    len: i32,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if len <= 0 {
        return Some(true);
    }
    if off < 0 {
        return None;
    }
    let a_len = a.seq_len()?;
    let b_len = b.seq_len()?;
    let end = off.checked_add(len)?;
    if usize::try_from(end).ok()? > a_len || usize::try_from(len).ok()? > b_len {
        return None;
    }
    for i in 1..=len {
        let x = seq_elem_at(a, off + i, native)?;
        let y = seq_elem_at(b, i, native)?;
        if !x.ptr_eq(y) && !native.eq(x, y).ok()? {
            return Some(false);
        }
    }
    Some(true)
}

fn seq_overlay_outer_eq(
    target: &Value,
    file: &Value,
    off: i32,
    dlen: i32,
    pad: &Value,
    native: tla_values::Native<'_>,
) -> Option<bool> {
    if off < 0 || dlen < 0 {
        return None;
    }
    let tlen = i32::try_from(target.seq_len()?).ok()?;
    let flen = i32::try_from(file.seq_len()?).ok()?;
    let end = off.checked_add(dlen)?;
    if tlen != flen.max(end) {
        return Some(false);
    }
    for i in 0..off {
        let x = seq_elem_at(target, i + 1, native)?;
        let y = if i < flen {
            seq_elem_at(file, i + 1, native)?
        } else {
            pad
        };
        if !x.ptr_eq(y) && !native.eq(x, y).ok()? {
            return Some(false);
        }
    }
    for i in end..flen {
        let x = seq_elem_at(target, i + 1, native)?;
        let y = seq_elem_at(file, i + 1, native)?;
        if !x.ptr_eq(y) && !native.eq(x, y).ok()? {
            return Some(false);
        }
    }
    Some(true)
}

#[inline]
fn can_fast_atom_neq(lv: &Value, rhs_kind: AtomKind) -> bool {
    match rhs_kind {
        AtomKind::String => lv.as_str().is_some(),
        AtomKind::UntypedModel => lv.model_name().is_some(),
        AtomKind::TypedModel(ch) => match lv.model_type() {
            Some(ModelType::Untyped) => true,
            Some(ModelType::Typed(other)) => other == ch,
            None => false,
        },
    }
}

fn value_matches_scalar_shape(val: &Value, shape: ShapeCheck) -> bool {
    match shape {
        ShapeCheck::ScalarInt | ShapeCheck::SeqInt | ShapeCheck::RecSeqInt => {
            val.as_int().is_some()
        }
        ShapeCheck::ScalarBool | ShapeCheck::SeqBool | ShapeCheck::RecSeqBool => {
            val.as_bool().is_some()
        }
        ShapeCheck::ScalarString | ShapeCheck::SeqString | ShapeCheck::RecSeqString => {
            val.as_str().is_some()
        }
        ShapeCheck::ScalarUntypedModel
        | ShapeCheck::SeqUntypedModel
        | ShapeCheck::RecSeqUntypedModel => val.model_type() == Some(ModelType::Untyped),
    }
}

fn seq_matches_shape(val: &Value, shape: ShapeCheck, native: tla_values::Native<'_>) -> Option<()> {
    if let Some(items) = val.as_tuple() {
        return items
            .iter()
            .all(|v| value_matches_scalar_shape(v, shape))
            .then_some(());
    }
    let len = val.seq_len()?;
    let len_i32 = i32::try_from(len).ok()?;
    for i in 1..=len_i32 {
        let el = seq_elem_at(val, i, native)?;
        if !value_matches_scalar_shape(el, shape) {
            return None;
        }
    }
    Some(())
}
