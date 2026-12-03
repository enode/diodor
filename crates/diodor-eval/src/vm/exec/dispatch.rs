//! Main fetch-decode-execute loop, hot-path inline dispatchers, branch helpers,
//! and slot/register accessors for the Tier 2 register VM executor.

use diodor_values::Value;

use super::super::ir::Instr;
use super::super::value::{FIELD_HINT_CACHE_MASK, IterState, RegVal, ScalarReg};
use super::{ExecCtx, StepOutcome};

impl<'a> ExecCtx<'a, '_, '_, '_> {
    pub(super) fn run_loop(&mut self) -> StepOutcome {
        let code = &self.prog.code;
        let mut pc = self.pc;
        while let Some(&instr) = code.get(pc) {
            pc += 1;
            let ok = match instr {
                Instr::Return { src } => return StepOutcome::Return(src),
                Instr::ReturnActionOk => return StepOutcome::ActionOk,
                Instr::ReturnActionFalse => return StepOutcome::ActionFalse,
                Instr::Deopt => return StepOutcome::Deopt,
                Instr::Jump { target } => self.jump_to(&mut pc, target),
                Instr::JumpIfFalse { cond, target } => self.jump_if(&mut pc, cond, target, false),
                Instr::JumpIfTrue { cond, target } => self.jump_if(&mut pc, cond, target, true),
                Instr::JumpIfLazyDone { bit, target } => self.jump_if_lazy(&mut pc, bit, target),
                Instr::CallSub { target } => self.exec_call_sub(&mut pc, target),
                Instr::RetSub => self.exec_ret_sub(&mut pc),
                Instr::IterIntNext { .. }
                | Instr::IterConstNextRef { .. }
                | Instr::IterSetNextRef { .. }
                | Instr::IterBitsetNext { .. }
                | Instr::IterPowerSetNext { .. }
                | Instr::IterSetNextBox { .. } => self.dispatch_iter_next(&mut pc, instr),
                Instr::IntCmpJumpIfFalse { .. }
                | Instr::IntCmpImmJumpIfFalse { .. }
                | Instr::ValEqJumpIfFalse { .. }
                | Instr::ValEqIntJumpIfFalse { .. }
                | Instr::ValEqConstJumpIfFalse { .. }
                | Instr::RefEqValJumpIfFalse { .. }
                | Instr::RefEqConstJumpIfFalse { .. }
                | Instr::RefFieldEqIntJumpIfFalse { .. }
                | Instr::RefFieldEqValJumpIfFalse { .. }
                | Instr::BitsetTestJumpIfFalse { .. }
                | Instr::RefInConstSetJumpIfFalse { .. }
                | Instr::RefSetContainsJumpIfFalse { .. }
                | Instr::RefSetContainsRefJumpIfFalse { .. } => self.dispatch_jif(&mut pc, instr),
                Instr::BorrowSlot { .. }
                | Instr::BorrowConst { .. }
                | Instr::BorrowIndex { .. }
                | Instr::BorrowField { .. }
                | Instr::BorrowTupleAt { .. }
                | Instr::BorrowIndexImmUnbox { .. }
                | Instr::BorrowSlotIndex { .. }
                | Instr::BorrowSlotIndexUnbox { .. }
                | Instr::BorrowSlotIndexFieldUnbox { .. }
                | Instr::BorrowIndexUnbox { .. }
                | Instr::BorrowFieldUnbox { .. }
                | Instr::BorrowIndexFieldUnbox { .. } => self.dispatch_borrow(pc, instr),
                Instr::BitsetBin { .. }
                | Instr::BitsetTestBit { .. }
                | Instr::BitsetSetBit { .. }
                | Instr::BitsetSubset { .. }
                | Instr::BitsetDisjoint { .. }
                | Instr::BitsetCard { .. }
                | Instr::BitsetToBox { .. } => self.dispatch_bitset(instr),
                _ => self.dispatch_fallback(&mut pc, instr),
            };
            if !ok {
                return StepOutcome::Deopt;
            }
        }
        StepOutcome::Deopt
    }

    #[inline]
    fn dispatch_fallback(&mut self, pc: &mut usize, instr: Instr) -> bool {
        if let Some(res) = self.dispatch_scalar_hot(*pc, instr) {
            return res;
        }
        self.pc = *pc;
        let res = self.dispatch_other(instr).is_some();
        *pc = self.pc;
        res
    }

    #[inline]
    fn dispatch_iter_next(&mut self, pc: &mut usize, instr: Instr) -> bool {
        match instr {
            Instr::IterIntNext { iter, dst, done } => self.op_iter_int(pc, iter, dst, done),
            Instr::IterConstNextRef { iter, dst, done } => self.op_iter_const(pc, iter, dst, done),
            Instr::IterSetNextRef { iter, dst, done } => self.op_iter_set_ref(pc, iter, dst, done),
            Instr::IterBitsetNext { iter, dst, done } => self.op_iter_bitset(pc, iter, dst, done),
            Instr::IterPowerSetNext { iter, dst, done } => {
                self.step_powerset_next(pc, iter, dst, done).is_some()
            }
            Instr::IterSetNextBox { iter, dst, done } => self.op_iter_set_box(pc, iter, dst, done),
            _ => false,
        }
    }

    #[inline]
    fn dispatch_jif(&mut self, pc: &mut usize, instr: Instr) -> bool {
        match instr {
            Instr::IntCmpJumpIfFalse { .. } => self.op_int_cmp_jif(pc, instr),
            Instr::IntCmpImmJumpIfFalse { .. } => self.op_int_cmp_imm_jif(pc, instr),
            Instr::ValEqJumpIfFalse { .. } => self.op_val_eq_jif(pc, instr),
            Instr::ValEqIntJumpIfFalse { .. } => self.op_val_eq_int_jif(pc, instr),
            Instr::ValEqConstJumpIfFalse { .. } => self.op_val_eq_const_jif(pc, instr),
            Instr::RefEqValJumpIfFalse { .. } => self.op_ref_eq_val_jif(pc, instr),
            Instr::RefEqConstJumpIfFalse { .. } => self.op_ref_eq_const_jif(pc, instr),
            Instr::RefFieldEqIntJumpIfFalse { .. } => self.op_ref_field_eq_int_jif(pc, instr),
            Instr::RefFieldEqValJumpIfFalse { .. } => self.op_ref_field_eq_val_jif(pc, instr),
            Instr::BitsetTestJumpIfFalse { .. } => self.op_bitset_test_jif(pc, instr),
            Instr::RefInConstSetJumpIfFalse { .. } => self.op_ref_in_const_set_jif(pc, instr),
            Instr::RefSetContainsJumpIfFalse { .. } => self.op_ref_set_contains_jif(pc, instr),
            Instr::RefSetContainsRefJumpIfFalse { .. } => {
                self.op_ref_set_contains_ref_jif(pc, instr)
            }
            _ => false,
        }
    }

    #[inline]
    fn dispatch_borrow(&mut self, pc: usize, instr: Instr) -> bool {
        match instr {
            Instr::BorrowSlot { dst, slot, primed } => self.op_borrow_slot(dst, slot, primed),
            Instr::BorrowConst { dst, id } => self.op_borrow_const(dst, id),
            Instr::BorrowIndex { dst, base, key } => self.op_borrow_index(dst, base, key),
            Instr::BorrowField { dst, base, field } => self.op_borrow_field(dst, base, field, pc),
            Instr::BorrowTupleAt { dst, base, idx } => self.op_borrow_tuple_at(dst, base, idx),
            Instr::BorrowIndexImmUnbox { dst, base, imm } => {
                self.op_borrow_index_imm_unbox(dst, base, imm)
            }
            Instr::BorrowSlotIndex {
                dst,
                slot,
                key,
                primed,
            } => self.op_borrow_slot_index(dst, slot, key, primed),
            Instr::BorrowSlotIndexUnbox {
                dst,
                slot,
                key,
                primed,
            } => self.op_borrow_slot_index_unbox(dst, slot, key, primed),
            Instr::BorrowSlotIndexFieldUnbox {
                dst,
                slot,
                key,
                field,
                primed,
            } => self.op_borrow_slot_index_field_unbox(dst, slot, key, field, primed, pc),
            Instr::BorrowIndexUnbox { dst, base, key } => {
                self.op_borrow_index_unbox(dst, base, key)
            }
            Instr::BorrowFieldUnbox { dst, base, field } => {
                self.op_borrow_field_unbox(dst, base, field, pc)
            }
            Instr::BorrowIndexFieldUnbox {
                dst,
                base,
                key,
                field,
            } => self.op_borrow_index_field_unbox(dst, base, key, field, pc),
            _ => false,
        }
    }

    #[inline]
    fn dispatch_bitset(&mut self, instr: Instr) -> bool {
        match instr {
            Instr::BitsetBin { dst, op, lhs, rhs } => self.op_bitset_bin(dst, op, lhs, rhs),
            Instr::BitsetTestBit { .. } => self.op_bitset_test(instr),
            Instr::BitsetSetBit { .. } => self.op_bitset_set(instr),
            Instr::BitsetSubset { .. } => self.op_bitset_subset(instr),
            Instr::BitsetDisjoint { .. } => self.op_bitset_disjoint(instr),
            Instr::BitsetCard { dst, src } => self.op_bitset_card(dst, src),
            Instr::BitsetToBox { dst, src } => self.op_bitset_to_box(dst, src),
            _ => false,
        }
    }

    #[inline]
    fn dispatch_scalar_hot(&mut self, pc: usize, instr: Instr) -> Option<bool> {
        let ok = match instr {
            Instr::LoadInt { dst, imm } => {
                self.scratch.regs.set_scalar(dst, ScalarReg::Int(imm));
                true
            }
            Instr::LoadBool { dst, val } => {
                self.scratch.regs.set_scalar(dst, ScalarReg::Bool(val));
                true
            }
            Instr::LoadAtom { dst, atom } => {
                self.scratch.regs.set_scalar(dst, ScalarReg::Atom(atom));
                true
            }
            Instr::Move { dst, src } => {
                self.scratch.regs.copy_reg(dst, src);
                true
            }
            Instr::MarkLazyDone { bit } => {
                self.lazy_mask |= 1_u64 << bit;
                true
            }
            Instr::ClearLazyDone { bit } => {
                self.lazy_mask &= !(1_u64 << bit);
                true
            }
            Instr::IterConstInit { iter, dom } => {
                self.scratch.iters[usize::from(iter)] = IterState::ConstDom { dom, idx: 0 };
                true
            }
            Instr::VecBufInit { buf } => {
                self.scratch.vec_bufs[usize::from(buf)].clear();
                true
            }
            Instr::LoadSlotScalar { dst, slot, primed } => {
                self.op_load_slot_scalar(dst, slot, primed)
            }
            Instr::LoadBitset { dst, univ, id } => self.op_load_bitset(dst, univ, id),
            Instr::LoadConstBox { dst, id } => self.op_load_const_box(dst, id),
            Instr::LoadSlotBitset { .. } => self.op_load_slot_bitset(instr),
            Instr::SlotEqPrimed { dst, slot } => self.op_slot_eq_primed(dst, slot),
            Instr::SlotLen { dst, slot, primed } => self.op_slot_len(dst, slot, primed),
            Instr::RefUnboxScalar { dst, src } => self.op_ref_unbox_scalar(dst, src),
            Instr::RefLen { dst, src } => self.op_ref_len(dst, src),
            Instr::RefToBox { dst, src } => self.op_ref_to_box(dst, src),
            Instr::RefSeqLenOrNeg { dst, src } => self.op_ref_seq_len_or_neg(dst, src),
            Instr::RefHead { dst, src } => self.op_ref_head(dst, src),
            _ => return self.dispatch_scalar_hot_tail(pc, instr),
        };
        Some(ok)
    }

    #[inline]
    fn dispatch_scalar_hot_tail(&mut self, pc: usize, instr: Instr) -> Option<bool> {
        let ok = match instr {
            Instr::IntBin { dst, op, lhs, rhs } => self.op_int_bin(dst, op, lhs, rhs),
            Instr::IntBinImm { dst, op, lhs, imm } => self.op_int_bin_imm(dst, op, lhs, imm),
            Instr::IntCmp { dst, op, lhs, rhs } => self.op_int_cmp(dst, op, lhs, rhs),
            Instr::IntInRange { .. } => self.op_int_in_range(instr),
            Instr::BoolNot { dst, src } => self.op_bool_not(dst, src),
            Instr::ValEq { .. } => self.op_val_eq(instr),
            Instr::RefEqVal { .. } => self.op_ref_eq_val(instr),
            Instr::RefEqRef { .. } => self.op_ref_eq_ref(instr),
            Instr::EmitSlot { slot, val } => self.op_emit_slot(slot, val),
            Instr::YieldDelta => self.op_yield_delta(),
            Instr::ResetDelta => self.op_reset_delta(),
            Instr::IterBitsetInit { iter, set } => self.op_iter_bitset_init(iter, set),
            Instr::IterIntInit { iter, lo, hi } => self.op_iter_int_init(iter, lo, hi),
            Instr::VecBufPush { buf, val } => self.op_vec_buf_push(buf, val),
            Instr::VecBufPushTake { buf, val } => self.op_vec_buf_push_take(buf, val),
            Instr::VecBufPushRef { buf, src } => self.op_vec_buf_push_ref(buf, src),
            Instr::BoxIndexImm { dst, base, imm } => self.op_box_index_imm(dst, base, imm),
            Instr::BoxLen { dst, target } => self.op_box_len(dst, target),
            Instr::BoxField { dst, target, field } => {
                self.step_box_field(pc, dst, target, field).is_some()
            }
            Instr::BoxIndexField {
                dst,
                target,
                key,
                field,
            } => self
                .step_box_index_field(pc, dst, target, key, field)
                .is_some(),
            Instr::UnivIdx { dst, src, univ } => self.step_univ_idx(dst, src, univ).is_some(),
            _ => return None,
        };
        Some(ok)
    }

    #[inline]
    pub(super) fn jump_to(&mut self, pc: &mut usize, target: u16) -> bool {
        let next_pc = usize::from(target);
        if next_pc < *pc {
            if self.budget == 0 {
                return false;
            }
            self.budget -= 1;
        }
        *pc = next_pc;
        true
    }

    #[inline]
    fn jump_if(&mut self, pc: &mut usize, cond: u8, target: u16, want: bool) -> bool {
        match self.scratch.regs.get(cond) {
            ScalarReg::Bool(b) => {
                if b == want {
                    return self.jump_to(pc, target);
                }
                true
            }
            _ => false,
        }
    }

    #[inline]
    fn jump_if_lazy(&mut self, pc: &mut usize, bit: u8, target: u16) -> bool {
        if (self.lazy_mask & (1_u64 << bit)) != 0 {
            return self.jump_to(pc, target);
        }
        true
    }

    #[inline]
    fn op_iter_int(&mut self, pc: &mut usize, iter: u8, dst: u8, done: u16) -> bool {
        self.step_iter_int_next(pc, iter, dst, done).is_some()
    }

    #[inline]
    fn op_iter_const(&mut self, pc: &mut usize, iter: u8, dst: u8, done: u16) -> bool {
        self.step_iter_const_next_ref(pc, iter, dst, done).is_some()
    }

    #[inline]
    fn op_iter_set_ref(&mut self, pc: &mut usize, iter: u8, dst: u8, done: u16) -> bool {
        self.step_iter_set_next_ref(pc, iter, dst, done).is_some()
    }

    #[inline]
    fn op_iter_set_box(&mut self, pc: &mut usize, iter: u8, dst: u8, done: u16) -> bool {
        self.step_iter_set_next_box(pc, iter, dst, done).is_some()
    }

    #[inline]
    pub(super) fn op_iter_bitset(&mut self, pc: &mut usize, iter: u8, dst: u8, done: u16) -> bool {
        let IterState::Bitset { univ, remaining } = &mut self.scratch.iters[usize::from(iter)]
        else {
            return false;
        };
        if *remaining == 0 {
            *pc = usize::from(done);
        } else {
            let Ok(bit) = u8::try_from(remaining.trailing_zeros()) else {
                return false;
            };
            *remaining &= *remaining - 1;
            let Some(u) = self.prog.shared.universes.get(usize::from(*univ)) else {
                return false;
            };
            if let Some(val) = u.elem_to_scalar(bit) {
                self.scratch.regs.set_scalar(dst, val);
            } else {
                let Some(val) = u.elems.get(usize::from(bit)) else {
                    return false;
                };
                self.scratch.regs.set_boxed(dst, val.clone());
            }
        }
        true
    }

    #[inline]
    fn op_emit_slot(&mut self, slot: u16, val: u8) -> bool {
        let Some(v) = self.mat(val) else {
            return false;
        };
        let Some(updates) = self.updates.as_deref_mut() else {
            return false;
        };
        updates.push((usize::from(slot), v));
        true
    }

    #[inline]
    fn op_iter_bitset_init(&mut self, iter: u8, set: u8) -> bool {
        let ScalarReg::Bitset64 { univ, bits } = self.scratch.regs.get(set) else {
            return false;
        };
        self.scratch.iters[usize::from(iter)] = IterState::Bitset {
            univ,
            remaining: bits,
        };
        true
    }

    #[inline]
    fn op_iter_int_init(&mut self, iter: u8, lo: u8, hi: u8) -> bool {
        let (ScalarReg::Int(l), ScalarReg::Int(h)) =
            (self.scratch.regs.get(lo), self.scratch.regs.get(hi))
        else {
            return false;
        };
        if l <= h && h == i32::MAX {
            return false;
        }
        self.scratch.iters[usize::from(iter)] = IterState::IntRange {
            cur: l,
            high: h,
            done: h < l,
        };
        true
    }

    #[inline]
    fn op_yield_delta(&mut self) -> bool {
        let Some(end) = self.updates.as_deref().map(Vec::len) else {
            return false;
        };
        let Some(ranges) = self.multi_ranges.as_deref_mut() else {
            return false;
        };
        for _ in 0..self.repeat {
            ranges.push((self.yield_mark, end));
        }
        self.repeat = 1;
        self.yield_mark = end;
        true
    }

    #[inline]
    fn op_reset_delta(&mut self) -> bool {
        let Some(updates) = self.updates.as_deref_mut() else {
            return false;
        };
        updates.truncate(self.yield_mark);
        self.repeat = 1;
        true
    }

    #[inline]
    fn op_vec_buf_push(&mut self, buf: u8, val: u8) -> bool {
        let Some(v) = self.mat(val) else {
            return false;
        };
        self.scratch.vec_bufs[usize::from(buf)].push(v);
        true
    }

    #[inline]
    fn op_vec_buf_push_take(&mut self, buf: u8, val: u8) -> bool {
        let Some(v) = self.take_mat(val) else {
            return false;
        };
        self.scratch.vec_bufs[usize::from(buf)].push(v);
        true
    }

    #[inline]
    fn op_vec_buf_push_ref(&mut self, buf: u8, src: u8) -> bool {
        let Some(v) = self.refs[usize::from(src)] else {
            return false;
        };
        self.scratch.vec_bufs[usize::from(buf)].push(v.clone());
        true
    }

    #[inline(never)]
    fn dispatch_other(&mut self, instr: Instr) -> Option<()> {
        match instr {
            Instr::RefUnboxBitset { .. } | Instr::RefCheckFuncDom { .. } => {
                self.step_ref_ops(instr)
            }
            Instr::RefCheckMapLen { .. }
            | Instr::RefIsTupleLen { .. }
            | Instr::RefHasField { .. } => self.step_ref_meta_ops(instr),
            Instr::RefQuorumRecordCover {
                dst,
                set,
                spec,
                count_mode,
            } => self.op_ref_quorum_record_cover(dst, set, spec, count_mode),
            Instr::CheckRefShape { .. }
            | Instr::CheckRegShape { .. }
            | Instr::CheckSubSeqBounds { .. }
            | Instr::CheckSubSeqLenBounds { .. }
            | Instr::RefSeqSliceEq { .. }
            | Instr::SeqSliceEqRef { .. }
            | Instr::SeqSliceEqReg { .. }
            | Instr::SeqOverlayOuterEq { .. }
            | Instr::RefSeqEqRegAt { .. }
            | Instr::RefSetContains { .. }
            | Instr::RefSetContainsRef { .. }
            | Instr::RefSetContainsPairRef { .. }
            | Instr::RefSetContainsPair { .. }
            | Instr::SetContainsPair { .. } => self.step_ref_contains_or_shape(instr),
            Instr::IntNeg { .. } | Instr::CheckSymSet { .. } => self.step_alu(instr),
            Instr::BoxToBitset { .. } | Instr::BitsetInTable { .. } => self.step_bitset_conv(instr),
            Instr::IterBitsetInit { .. }
            | Instr::IterIntInit { .. }
            | Instr::IterConstInit { .. }
            | Instr::IterConstTableInit { .. }
            | Instr::IterSetInit { .. }
            | Instr::IterPairEdgesRefInit { .. }
            | Instr::IterSetFieldInit { .. }
            | Instr::IterSetField2Init { .. }
            | Instr::IterSetInitBox { .. }
            | Instr::IterPowerSetInit { .. }
            | Instr::IterPowerSetFilter { .. }
            | Instr::IterPowerSetDynGuard { .. }
            | Instr::IterPowerSetProjGuard { .. }
            | Instr::IterPowerSetBitsetFilter { .. }
            | Instr::IterPowerSetBitsetExcludeSet { .. }
            | Instr::IterPowerSetBitsetMinCard { .. }
            | Instr::IterPowerSetBitsetHamming1 { .. }
            | Instr::IterPowerSetNext { .. }
            | Instr::EmitSlotUnionSingleton { .. }
            | Instr::SetRepeat { .. }
            | Instr::YieldDelta
            | Instr::ResetDelta
            | Instr::RecMemoLookup { .. }
            | Instr::RecMemoStore { .. }
            | Instr::MemoLoad { .. }
            | Instr::MemoStore { .. }
            | Instr::UnivIdx { .. }
            | Instr::IterConstIdx { .. }
            | Instr::ParentMemoLoad { .. }
            | Instr::ParentMemoStore { .. }
            | Instr::ValueMemoLoad { .. }
            | Instr::ValueMemoStore { .. } => self.step_iter_emit(instr),
            _ => self.exec_compound(instr),
        }
    }

    #[inline]
    pub(super) fn field_hint_slot(&self) -> usize {
        self.field_hint_slot_at(self.pc)
    }

    #[inline]
    pub(super) fn field_hint_slot_at(&self, pc: usize) -> usize {
        ((std::ptr::from_ref(self.prog).addr() >> 4) ^ pc) & FIELD_HINT_CACHE_MASK
    }

    #[inline]
    pub(super) fn mat(&mut self, reg: u8) -> Option<Value> {
        match self.scratch.regs.get(reg) {
            ScalarReg::Empty => None,
            ScalarReg::Int(n) => Some(Value::int(n)),
            ScalarReg::Bool(b) => Some(Value::bool(b)),
            ScalarReg::Atom(id) => self.prog.shared.atoms.value(id).cloned(),
            ScalarReg::Bitset64 { univ, bits } => {
                self.scratch
                    .bitset_cache
                    .get_or_box(&self.prog.shared, univ, bits)
            }
            ScalarReg::Boxed => self.scratch.regs.get_boxed(reg).cloned(),
        }
    }

    #[inline]
    pub(super) fn take_mat(&mut self, reg: u8) -> Option<Value> {
        match self.scratch.regs.take_reg_val(reg) {
            RegVal::Empty => None,
            RegVal::Int(n) => Some(Value::int(n)),
            RegVal::Bool(b) => Some(Value::bool(b)),
            RegVal::Atom(id) => self.prog.shared.atoms.value(id).cloned(),
            RegVal::Bitset64 { univ, bits } => {
                self.scratch
                    .bitset_cache
                    .get_or_box(&self.prog.shared, univ, bits)
            }
            RegVal::Boxed(v) => Some(v),
        }
    }

    #[inline]
    pub(super) fn load_slot_unboxed(&mut self, dst: u8, slot: usize, primed: bool) -> bool {
        if !primed {
            let Some(val) = self.cur.get(slot) else {
                return false;
            };
            self.scratch.regs.store_unboxed(dst, val, &self.prog.shared);
            return true;
        }
        self.load_slot_primed_unboxed(dst, slot)
    }

    #[inline(never)]
    fn load_slot_primed_unboxed(&mut self, dst: u8, slot: usize) -> bool {
        let val = if let Some(nxt) = self.next {
            let Some(v) = nxt.get(slot) else {
                return false;
            };
            v
        } else {
            let Some(updates) = self.updates.as_deref() else {
                return false;
            };
            let Some(v) = updates
                .get(self.yield_mark..)
                .and_then(|s| s.iter().rev().find(|(k, _)| *k == slot).map(|(_, v)| v))
            else {
                return false;
            };
            v
        };
        self.scratch.regs.store_unboxed(dst, val, &self.prog.shared);
        true
    }

    #[inline]
    pub(super) fn borrow_slot_val(&self, slot: usize, primed: bool) -> Option<&'a Value> {
        if primed {
            self.next?.get(slot)
        } else {
            self.cur.get(slot)
        }
    }

    #[inline]
    pub(super) fn read_slot_val(&self, slot: usize, primed: bool) -> Option<&Value> {
        if !primed {
            return self.cur.get(slot);
        }
        if let Some(nxt) = self.next {
            return nxt.get(slot);
        }
        let updates = self.updates.as_deref()?;
        updates
            .get(self.yield_mark..)?
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, v)| v)
    }

    #[inline]
    fn exec_call_sub(&mut self, pc: &mut usize, target: u16) -> bool {
        if self.budget == 0 {
            return false;
        }
        self.budget -= 1;
        let sp = usize::from(self.ret_sp);
        let Ok(ret) = u16::try_from(*pc) else {
            return false;
        };
        if sp >= self.ret_stack.len() {
            return false;
        }
        self.ret_stack[sp] = ret;
        self.ret_sp += 1;
        *pc = usize::from(target);
        true
    }

    #[inline]
    fn exec_ret_sub(&mut self, pc: &mut usize) -> bool {
        if self.ret_sp == 0 {
            return false;
        }
        self.ret_sp -= 1;
        *pc = usize::from(self.ret_stack[usize::from(self.ret_sp)]);
        true
    }
}
