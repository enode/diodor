//! Backward CFG liveness analysis over VM registers and borrowed `RefSlot`s.
//!
//! Soundness invariants:
//! - Every `Instr` variant is matched exhaustively for uses and defs.
//! - Conditional-def instructions (`Iter*Next`, `*MemoLoad`, `RecMemoLookup`)
//!   only kill `dst` on the fallthrough edge, never on the `done`/`miss` edge.
//! - `CallSub` / `RetSub` conservatively propagate liveness across all call
//!   return points so no caller-live register or ref is ever clobbered.

use super::super::ir::Instr;
use super::super::value::MAX_REFS;
use super::instr_target;

/// Compact bitset of live registers (`0..256`) and borrowed `RefSlot`s (`0..48`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct LiveSet {
    regs: [u64; 4],
    refs: u64,
}

impl LiveSet {
    #[inline]
    pub(super) fn set_reg(&mut self, r: u8) {
        self.regs[usize::from(r >> 6)] |= 1_u64 << (r & 63);
    }

    #[inline]
    pub(super) fn has_reg(self, r: u8) -> bool {
        (self.regs[usize::from(r >> 6)] & (1_u64 << (r & 63))) != 0
    }

    #[inline]
    pub(super) fn set_ref(&mut self, r: u8) {
        if usize::from(r) < MAX_REFS {
            self.refs |= 1_u64 << r;
        }
    }

    #[inline]
    pub(super) fn has_ref(self, r: u8) -> bool {
        usize::from(r) < MAX_REFS && (self.refs & (1_u64 << r)) != 0
    }

    #[inline]
    pub(super) const fn union(self, other: Self) -> Self {
        Self {
            regs: [
                self.regs[0] | other.regs[0],
                self.regs[1] | other.regs[1],
                self.regs[2] | other.regs[2],
                self.regs[3] | other.regs[3],
            ],
            refs: self.refs | other.refs,
        }
    }

    #[inline]
    pub(super) const fn diff(self, kill: Self) -> Self {
        Self {
            regs: [
                self.regs[0] & !kill.regs[0],
                self.regs[1] & !kill.regs[1],
                self.regs[2] & !kill.regs[2],
                self.regs[3] & !kill.regs[3],
            ],
            refs: self.refs & !kill.refs,
        }
    }
}

/// Per-instruction liveness result (`live_out[pc]` holds values live immediately after `pc`).
pub(super) struct Liveness {
    pub(super) live_out: Vec<LiveSet>,
}

/// Compute exact backward CFG liveness for `code`.
pub(super) fn compute_liveness(
    code: &[Instr],
    quorum_covers: &[super::super::ir::QuorumRecordCoverSpec],
) -> Liveness {
    let len = code.len();
    let uses: Vec<LiveSet> = code
        .iter()
        .copied()
        .map(|i| instr_uses_with_covers(i, quorum_covers))
        .collect();
    let defs: Vec<LiveSet> = code.iter().copied().map(instr_defs).collect();
    let call_rets: Vec<usize> = code
        .iter()
        .enumerate()
        .filter_map(|(pc, instr)| {
            matches!(instr, Instr::CallSub { .. })
                .then_some(pc + 1)
                .filter(|&ret_pc| ret_pc < len)
        })
        .collect();
    let mut live_in = vec![LiveSet::default(); len];
    let mut live_out = vec![LiveSet::default(); len];
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..len).rev() {
            let (out, new_in) = transfer_pc(code[pc], pc, uses[pc], defs[pc], &live_in, &call_rets);
            live_out[pc] = out;
            if new_in != live_in[pc] {
                live_in[pc] = new_in;
                changed = true;
            }
        }
    }
    Liveness { live_out }
}

fn transfer_pc(
    instr: Instr,
    pc: usize,
    uses: LiveSet,
    defs: LiveSet,
    live_in: &[LiveSet],
    call_rets: &[usize],
) -> (LiveSet, LiveSet) {
    let fall = live_in.get(pc + 1).copied().unwrap_or_default();
    match instr {
        Instr::Jump { target } => {
            let out = live_in
                .get(usize::from(target))
                .copied()
                .unwrap_or_default();
            (out, uses.union(out.diff(defs)))
        }
        Instr::Return { .. } | Instr::ReturnActionOk | Instr::ReturnActionFalse | Instr::Deopt => {
            (LiveSet::default(), uses)
        }
        Instr::RetSub => {
            let mut out = LiveSet::default();
            for &ret_pc in call_rets {
                out = out.union(live_in[ret_pc]);
            }
            (out, uses.union(out))
        }
        Instr::CallSub { target } => {
            let callee = live_in
                .get(usize::from(target))
                .copied()
                .unwrap_or_default();
            let out = callee.union(fall);
            (out, uses.union(out))
        }
        _ if is_cond_def_branch(instr) => {
            let branch = instr_target(instr)
                .and_then(|t| live_in.get(usize::from(t)).copied())
                .unwrap_or_default();
            let out = fall.union(branch);
            let new_in = uses.union(fall.diff(defs)).union(branch);
            (out, new_in)
        }
        _ => {
            let out = if let Some(t) = instr_target(instr) {
                fall.union(live_in.get(usize::from(t)).copied().unwrap_or_default())
            } else {
                fall
            };
            (out, uses.union(out.diff(defs)))
        }
    }
}

const fn is_cond_def_branch(instr: Instr) -> bool {
    matches!(
        instr,
        Instr::IterBitsetNext { .. }
            | Instr::IterIntNext { .. }
            | Instr::IterConstNextRef { .. }
            | Instr::IterSetNextRef { .. }
            | Instr::IterSetNextBox { .. }
            | Instr::IterPowerSetNext { .. }
            | Instr::RecMemoLookup { .. }
            | Instr::MemoLoad { .. }
            | Instr::ParentMemoLoad { .. }
            | Instr::ValueMemoLoad { .. }
            | Instr::DagLinIterNext { .. }
            | Instr::ChooseUniqueOwner { .. }
            | Instr::RefChooseUniqueOwner { .. }
    )
}

/// Return the set of registers and `RefSlot`s written by `instr`.
pub(super) fn instr_defs(instr: Instr) -> LiveSet {
    let mut d = LiveSet::default();
    if let Some(r) = def_ref(instr) {
        d.set_ref(r);
    } else if let Some(r) = def_reg(instr) {
        d.set_reg(r);
    }
    d
}

const fn def_ref(instr: Instr) -> Option<u8> {
    match instr {
        Instr::BorrowSlot { dst, .. }
        | Instr::BorrowConst { dst, .. }
        | Instr::BorrowIndex { dst, .. }
        | Instr::BorrowField { dst, .. }
        | Instr::BorrowTupleAt { dst, .. }
        | Instr::RefHead { dst, .. }
        | Instr::IterConstNextRef { dst, .. }
        | Instr::IterSetNextRef { dst, .. }
        | Instr::BorrowSlotIndex { dst, .. } => Some(dst),
        _ => None,
    }
}

const fn def_reg(instr: Instr) -> Option<u8> {
    match instr {
        Instr::LoadInt { dst, .. }
        | Instr::LoadBool { dst, .. }
        | Instr::LoadAtom { dst, .. }
        | Instr::LoadBitset { dst, .. }
        | Instr::LoadConstBox { dst, .. }
        | Instr::LoadSlotScalar { dst, .. }
        | Instr::LoadSlotBitset { dst, .. }
        | Instr::SlotEqPrimed { dst, .. }
        | Instr::Move { dst, .. }
        | Instr::RefUnboxScalar { dst, .. }
        | Instr::RefUnboxBitset { dst, .. }
        | Instr::RefToBox { dst, .. }
        | Instr::RefLen { dst, .. }
        | Instr::RefSeqLenOrNeg { dst, .. }
        | Instr::RefCheckFuncDom { dst, .. }
        | Instr::RefCheckMapLen { dst, .. }
        | Instr::RefIsTupleLen { dst, .. }
        | Instr::RefHasField { dst, .. }
        | Instr::RefSeqSliceEq { dst, .. }
        | Instr::SeqSliceEqRef { dst, .. }
        | Instr::SeqSliceEqReg { dst, .. }
        | Instr::SeqOverlayOuterEq { dst, .. }
        | Instr::RefSeqEqRegAt { dst, .. }
        | Instr::RefSetContains { dst, .. }
        | Instr::RefQuorumRecordCover { dst, .. }
        | Instr::RefSetContainsRef { dst, .. }
        | Instr::RefSetContainsPairRef { dst, .. }
        | Instr::RefSetContainsPair { dst, .. }
        | Instr::SetContainsPair { dst, .. }
        | Instr::IntBin { dst, .. }
        | Instr::IntNeg { dst, .. }
        | Instr::IntCmp { dst, .. }
        | Instr::IntInRange { dst, .. }
        | Instr::CheckSymSet { dst, .. }
        | Instr::BoolNot { dst, .. }
        | Instr::ValEq { dst, .. }
        | Instr::RefEqVal { dst, .. }
        | Instr::RefEqRef { dst, .. }
        | Instr::BitsetBin { dst, .. }
        | Instr::BitsetTestBit { dst, .. }
        | Instr::BitsetSetBit { dst, .. }
        | Instr::BitsetSubset { dst, .. }
        | Instr::BitsetDisjoint { dst, .. }
        | Instr::BitsetCard { dst, .. }
        | Instr::BitsetToBox { dst, .. }
        | Instr::BoxToBitset { dst, .. }
        | Instr::BitsetInTable { dst, .. } => Some(dst),
        _ => def_reg_ext(instr),
    }
}

const fn def_reg_ext(instr: Instr) -> Option<u8> {
    match instr {
        Instr::BoxIndex { dst, .. }
        | Instr::BoxField { dst, .. }
        | Instr::BoxLen { dst, .. }
        | Instr::BoxHead { dst, .. }
        | Instr::SeqTail { dst, .. }
        | Instr::RefSeqTail { dst, .. }
        | Instr::SeqAppend { dst, .. }
        | Instr::RefSeqAppend { dst, .. }
        | Instr::SeqSubSeq { dst, .. }
        | Instr::RefSeqSubSeq { dst, .. }
        | Instr::SeqConcat { dst, .. }
        | Instr::SetCard { dst, .. }
        | Instr::RefSetCard { dst, .. }
        | Instr::SetContains { dst, .. }
        | Instr::SetSubset { dst, .. }
        | Instr::SetUnionSingleton { dst, .. }
        | Instr::RefSetUnionSingleton { dst, .. }
        | Instr::SetRemoveElem { dst, .. }
        | Instr::RefSetRemoveElem { dst, .. }
        | Instr::SetReplaceElem { dst, .. }
        | Instr::RefSetReplaceElem { dst, .. }
        | Instr::SetBin { dst, .. }
        | Instr::BigUnion { dst, .. }
        | Instr::RefBigUnion { dst, .. }
        | Instr::BigUnionToBitset { dst, .. }
        | Instr::RefBigUnionToBitset { dst, .. }
        | Instr::SetDisjoint { dst, .. }
        | Instr::SetDisjointBigUnion { dst, .. }
        | Instr::SetDisjointBigUnionExcept { dst, .. }
        | Instr::RefSetDisjointBigUnionExcept { dst, .. }
        | Instr::Except1 { dst, .. }
        | Instr::RefExcept1 { dst, .. }
        | Instr::ExceptField { dst, .. }
        | Instr::RefExceptField { dst, .. }
        | Instr::Except2 { dst, .. }
        | Instr::RefExcept2 { dst, .. }
        | Instr::RefExceptPair { dst, .. }
        | Instr::ExceptFieldIndex { dst, .. }
        | Instr::RefExceptFieldIndex { dst, .. }
        | Instr::VecBufFinishTuple { dst, .. }
        | Instr::MakeTuple2 { dst, .. }
        | Instr::MakeSet1 { dst, .. }
        | Instr::VecBufFinishRecord { dst, .. }
        | Instr::VecBufFinishFunc { dst, .. }
        | Instr::VecBufFinishIntFunc { dst, .. }
        | Instr::VecBufFinishSet { dst, .. }
        | Instr::VecBufFinishSetUnion { dst, .. }
        | Instr::VecBufFoldConcat { dst, .. }
        | Instr::SetToRevSeq { dst, .. }
        | Instr::FilterEdgesMulti { dst, .. }
        | Instr::DagDescendants { dst, .. }
        | Instr::DagLinIterNext { dst, .. }
        | Instr::DagLinRun { dst, .. }
        | Instr::RefFilterTupleFieldEq { dst, .. }
        | Instr::IntRange { dst, .. } => Some(dst),
        other => def_reg_iter_memo(other),
    }
}

const fn def_reg_iter_memo(instr: Instr) -> Option<u8> {
    match instr {
        Instr::IterBitsetNext { dst, .. }
        | Instr::IterIntNext { dst, .. }
        | Instr::IterSetNextBox { dst, .. }
        | Instr::IterPowerSetNext { dst, .. }
        | Instr::RecMemoLookup { dst, .. }
        | Instr::MemoLoad { dst, .. }
        | Instr::UnivIdx { dst, .. }
        | Instr::IterConstIdx { dst, .. }
        | Instr::ParentMemoLoad { dst, .. }
        | Instr::ValueMemoLoad { dst, .. }
        | Instr::ChooseUniqueOwner { dst, .. }
        | Instr::RefChooseUniqueOwner { dst, .. }
        | Instr::BorrowSlotIndexUnbox { dst, .. }
        | Instr::BorrowSlotIndexFieldUnbox { dst, .. }
        | Instr::BorrowIndexUnbox { dst, .. }
        | Instr::BorrowFieldUnbox { dst, .. }
        | Instr::BorrowIndexFieldUnbox { dst, .. }
        | Instr::BoxIndexField { dst, .. }
        | Instr::RefFieldEqIntJumpIfFalse { dst, .. }
        | Instr::RefFieldEqValJumpIfFalse { dst, .. }
        | Instr::RefEqValJumpIfFalse { dst, .. }
        | Instr::ValEqJumpIfFalse { dst, .. }
        | Instr::IntCmpJumpIfFalse { dst, .. }
        | Instr::IntBinImm { dst, .. }
        | Instr::BorrowIndexImmUnbox { dst, .. }
        | Instr::BoxIndexImm { dst, .. }
        | Instr::SlotLen { dst, .. } => Some(dst),
        _ => None,
    }
}

/// Return the set of registers and `RefSlot`s read by `instr`, including dynamic
/// register arguments inside `quorum_covers` for `RefQuorumRecordCover`.
pub(super) fn instr_uses_with_covers(
    instr: Instr,
    quorum_covers: &[super::super::ir::QuorumRecordCoverSpec],
) -> LiveSet {
    let mut u = instr_uses(instr);
    if let Instr::RefQuorumRecordCover { spec, .. } = instr
        && let Some(cover) = quorum_covers.get(usize::from(spec))
    {
        for arg in &cover.args[..usize::from(cover.len)] {
            if let super::super::ir::QuorumFieldArg::Reg(r) = *arg {
                u.set_reg(r);
            }
        }
    }
    u
}

/// Return the set of registers and `RefSlot`s read by `instr`.
pub(super) fn instr_uses(instr: Instr) -> LiveSet {
    let mut u = LiveSet::default();
    if let Instr::RefQuorumRecordCover { set, .. } = instr {
        u.set_ref(set);
        return u;
    }
    add_single_reg_uses(instr, &mut u);
    u
}

fn add_single_reg_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::Move { src, .. }
        | Instr::IntNeg { src, .. }
        | Instr::CheckSymSet { val: src, .. }
        | Instr::BoolNot { src, .. }
        | Instr::BitsetCard { src, .. }
        | Instr::BitsetToBox { src, .. }
        | Instr::BoxToBitset { src, .. }
        | Instr::BitsetInTable { set: src, .. }
        | Instr::BoxField { target: src, .. }
        | Instr::BoxLen { target: src, .. }
        | Instr::BoxHead { target: src, .. }
        | Instr::SeqTail { src, .. }
        | Instr::SetCard { src, .. }
        | Instr::BigUnion { src, .. }
        | Instr::BigUnionToBitset { src, .. }
        | Instr::SetToRevSeq { src, .. }
        | Instr::DagLinMarkLeader { key: src }
        | Instr::DagLinRun { init_key: src, .. }
        | Instr::MakeSet1 { elem: src, .. }
        | Instr::VecBufPush { val: src, .. }
        | Instr::VecBufPushTake { val: src, .. }
        | Instr::VecBufFinishIntFunc { lo: src, .. }
        | Instr::VecBufFinishSetUnion { base: src, .. }
        | Instr::VecBufFoldConcat { base: src, .. }
        | Instr::JumpIfFalse { cond: src, .. }
        | Instr::JumpIfTrue { cond: src, .. }
        | Instr::IterBitsetInit { set: src, .. }
        | Instr::IterConstTableInit { idx: src, .. }
        | Instr::IterSetInitBox { src, .. }
        | Instr::IterPowerSetInit { src, .. }
        | Instr::IterPowerSetBitsetExcludeSet { orig: src, .. }
        | Instr::IterPowerSetBitsetMinCard { src, .. }
        | Instr::IterPowerSetBitsetHamming1 { center: src, .. }
        | Instr::EmitSlot { val: src, .. }
        | Instr::EmitSlotUnionSingleton { elem: src, .. }
        | Instr::SetRepeat { count: src }
        | Instr::Return { src }
        | Instr::CheckRegShape { src, .. }
        | Instr::MemoLoad { idx: src, .. }
        | Instr::UnivIdx { src, .. }
        | Instr::ParentMemoLoad { key: src, .. }
        | Instr::BorrowSlotIndex { key: src, .. }
        | Instr::BorrowSlotIndexUnbox { key: src, .. }
        | Instr::BorrowSlotIndexFieldUnbox { key: src, .. }
        | Instr::IntBinImm { lhs: src, .. }
        | Instr::IntCmpImmJumpIfFalse { lhs: src, .. }
        | Instr::ValEqIntJumpIfFalse { lhs: src, .. }
        | Instr::ValEqConstJumpIfFalse { lhs: src, .. }
        | Instr::BoxIndexImm { base: src, .. }
        | Instr::IterPowerSetProjGuard { src, .. } => u.set_reg(src),
        Instr::IterPowerSetBitsetFilter { elem, has_req, .. } if has_req => u.set_reg(elem),
        Instr::IterPowerSetDynGuard { kind, src, .. }
            if kind != super::super::ir::DynPowersetGuard::ExcludeFull =>
        {
            u.set_reg(src);
        }
        _ => add_single_ref_uses(instr, u),
    }
}

fn add_single_ref_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::BorrowField { base: src, .. }
        | Instr::RefUnboxScalar { src, .. }
        | Instr::RefUnboxBitset { src, .. }
        | Instr::RefToBox { src, .. }
        | Instr::RefLen { src, .. }
        | Instr::RefSeqLenOrNeg { src, .. }
        | Instr::RefCheckFuncDom { src, .. }
        | Instr::RefCheckMapLen { src, .. }
        | Instr::RefIsTupleLen { src, .. }
        | Instr::RefHasField { src, .. }
        | Instr::CheckRefShape { src, .. }
        | Instr::RefHead { src, .. }
        | Instr::RefSeqTail { src, .. }
        | Instr::RefSetCard { src, .. }
        | Instr::RefBigUnion { src, .. }
        | Instr::RefBigUnionToBitset { src, .. }
        | Instr::VecBufPushRef { src, .. }
        | Instr::IterSetInit { src, .. }
        | Instr::BorrowFieldUnbox { base: src, .. }
        | Instr::RefFieldEqIntJumpIfFalse { base: src, .. }
        | Instr::ValueMemoLoad { key: src, .. }
        | Instr::RefEqConstJumpIfFalse { lhs: src, .. }
        | Instr::BorrowIndexImmUnbox { base: src, .. }
        | Instr::RefInConstSetJumpIfFalse { elem: src, .. } => u.set_ref(src),
        _ => add_pair_uses(instr, u),
    }
}

fn add_pair_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::BorrowIndex { base, key, .. }
        | Instr::BorrowTupleAt { base, idx: key, .. }
        | Instr::RefSetContains {
            set: base,
            elem: key,
            ..
        }
        | Instr::RefEqVal {
            lhs: base,
            rhs: key,
            ..
        }
        | Instr::RefSeqAppend {
            seq: base,
            elem: key,
            ..
        }
        | Instr::RefSetUnionSingleton {
            set: base,
            elem: key,
            ..
        }
        | Instr::RefSetRemoveElem {
            set: base,
            elem: key,
            ..
        }
        | Instr::RefExceptField { base, val: key, .. }
        | Instr::ValueMemoStore {
            key: base,
            val: key,
            ..
        }
        | Instr::RefFilterTupleFieldEq {
            set: base,
            target: key,
            ..
        }
        | Instr::IterSetFieldInit { set: base, key, .. }
        | Instr::BorrowIndexUnbox { base, key, .. }
        | Instr::BorrowIndexFieldUnbox { base, key, .. }
        | Instr::RefEqValJumpIfFalse {
            lhs: base,
            rhs: key,
            ..
        }
        | Instr::RefFieldEqValJumpIfFalse { base, rhs: key, .. }
        | Instr::RefSetContainsJumpIfFalse {
            set: base,
            elem: key,
            ..
        } => {
            u.set_ref(base);
            u.set_reg(key);
        }
        Instr::IterSetField2Init {
            set, key1, key2, ..
        } => {
            u.set_ref(set);
            u.set_reg(key1);
            u.set_reg(key2);
        }
        _ => add_ref_pair_or_reg2_uses(instr, u),
    }
}

fn add_ref_pair_or_reg2_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::RefChooseUniqueOwner { family, elem, .. } => {
            u.set_ref(family);
            u.set_reg(elem);
        }
        Instr::RefSetContainsRef {
            set: a, elem: b, ..
        }
        | Instr::RefSetContainsRefJumpIfFalse {
            set: a, elem: b, ..
        }
        | Instr::RefEqRef { lhs: a, rhs: b, .. } => {
            u.set_ref(a);
            u.set_ref(b);
        }
        _ => add_reg2_uses(instr, u),
    }
}

fn add_reg2_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::IntBin { lhs, rhs, .. }
        | Instr::IntCmp { lhs, rhs, .. }
        | Instr::ValEq { lhs, rhs, .. }
        | Instr::ValEqJumpIfFalse { lhs, rhs, .. }
        | Instr::BitsetBin { lhs, rhs, .. }
        | Instr::BitsetTestBit {
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::BitsetSetBit {
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::BitsetSubset { lhs, rhs, .. }
        | Instr::BitsetDisjoint { lhs, rhs, .. }
        | Instr::BoxIndex {
            target: lhs,
            key: rhs,
            ..
        }
        | Instr::BoxIndexField {
            target: lhs,
            key: rhs,
            ..
        }
        | Instr::SeqAppend {
            seq: lhs,
            elem: rhs,
            ..
        }
        | Instr::ChooseUniqueOwner {
            family: lhs,
            elem: rhs,
            ..
        }
        | Instr::SeqConcat { lhs, rhs, .. }
        | Instr::SetContains {
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::SetSubset { lhs, rhs, .. } => {
            u.set_reg(lhs);
            u.set_reg(rhs);
        }
        _ => add_reg2_uses_ext(instr, u),
    }
}

fn add_reg2_uses_ext(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::SetUnionSingleton {
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::SetRemoveElem {
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::SetBin { lhs, rhs, .. }
        | Instr::SetDisjoint { lhs, rhs, .. }
        | Instr::SetDisjointBigUnion {
            set: lhs,
            family: rhs,
            ..
        }
        | Instr::ExceptField {
            base: lhs,
            val: rhs,
            ..
        }
        | Instr::IntRange {
            lo: lhs, hi: rhs, ..
        }
        | Instr::MakeTuple2 { a: lhs, b: rhs, .. }
        | Instr::IterIntInit {
            lo: lhs, hi: rhs, ..
        }
        | Instr::RecMemoLookup {
            arg0: lhs,
            arg1: rhs,
            ..
        }
        | Instr::MemoStore {
            val: lhs, idx: rhs, ..
        }
        | Instr::ParentMemoStore {
            val: lhs, key: rhs, ..
        }
        | Instr::IntCmpJumpIfFalse { lhs, rhs, .. }
        | Instr::BitsetTestJumpIfFalse {
            set: lhs,
            elem: rhs,
            ..
        } => {
            u.set_reg(lhs);
            u.set_reg(rhs);
        }
        _ => add_triple_ref_uses(instr, u),
    }
}

fn add_triple_ref_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::CheckSubSeqBounds { seq, lo, hi }
        | Instr::RefSeqSubSeq { seq, lo, hi, .. }
        | Instr::RefSeqEqRegAt {
            lhs: seq,
            rhs: lo,
            off: hi,
            ..
        }
        | Instr::RefSetContainsPair {
            set: seq,
            first: lo,
            second: hi,
            ..
        }
        | Instr::RefSetReplaceElem {
            set: seq,
            remove: lo,
            add: hi,
            ..
        }
        | Instr::RefSetDisjointBigUnionExcept {
            family: seq,
            set: lo,
            skip: hi,
            ..
        }
        | Instr::RefExcept1 {
            base: seq,
            key: lo,
            val: hi,
            ..
        }
        | Instr::RefExceptFieldIndex {
            base: seq,
            idx: lo,
            val: hi,
            ..
        } => {
            u.set_ref(seq);
            u.set_reg(lo);
            u.set_reg(hi);
        }
        Instr::RefSetContainsPairRef {
            set, first, second, ..
        }
        | Instr::IterPairEdgesRefInit {
            edges: set,
            verts: first,
            key: second,
            ..
        } => {
            u.set_ref(set);
            u.set_ref(first);
            u.set_ref(second);
        }
        _ => add_triple_reg_uses(instr, u),
    }
}

fn add_triple_reg_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::IntInRange { val, lo, hi, .. }
        | Instr::CheckSubSeqLenBounds { len: val, lo, hi }
        | Instr::SetContainsPair {
            set: val,
            first: lo,
            second: hi,
            ..
        }
        | Instr::SetReplaceElem {
            set: val,
            remove: lo,
            add: hi,
            ..
        }
        | Instr::SetDisjointBigUnionExcept {
            set: val,
            family: lo,
            skip: hi,
            ..
        }
        | Instr::SeqSubSeq {
            seq: val, lo, hi, ..
        }
        | Instr::Except1 {
            base: val,
            key: lo,
            val: hi,
            ..
        }
        | Instr::ExceptFieldIndex {
            base: val,
            idx: lo,
            val: hi,
            ..
        }
        | Instr::FilterEdgesMulti {
            verts: val,
            edges: lo,
            sources: hi,
            ..
        }
        | Instr::DagDescendants {
            verts: val,
            edges: lo,
            sources: hi,
            ..
        }
        | Instr::DagLinInit {
            dag: val,
            leader: lo,
            base_v: hi,
            ..
        }
        | Instr::RecMemoStore {
            val,
            arg0: lo,
            arg1: hi,
            ..
        } => {
            u.set_reg(val);
            u.set_reg(lo);
            u.set_reg(hi);
        }
        _ => add_quad_uses(instr, u),
    }
}

fn add_quad_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::RefSeqSliceEq {
            lhs, rhs, off, len, ..
        } => {
            u.set_ref(lhs);
            u.set_ref(rhs);
            u.set_reg(off);
            u.set_reg(len);
        }
        Instr::SeqSliceEqRef {
            lhs, rhs, off, len, ..
        } => {
            u.set_reg(lhs);
            u.set_ref(rhs);
            u.set_reg(off);
            u.set_reg(len);
        }
        Instr::SeqSliceEqReg {
            lhs, rhs, off, len, ..
        }
        | Instr::Except2 {
            base: lhs,
            k1: rhs,
            k2: off,
            val: len,
            ..
        } => {
            u.set_reg(lhs);
            u.set_reg(rhs);
            u.set_reg(off);
            u.set_reg(len);
        }
        _ => add_wide_uses(instr, u),
    }
}

fn add_wide_uses(instr: Instr, u: &mut LiveSet) {
    match instr {
        Instr::RefExcept2 {
            base, k1, k2, val, ..
        } => {
            u.set_ref(base);
            u.set_reg(k1);
            u.set_reg(k2);
            u.set_reg(val);
        }
        Instr::RefExceptPair {
            base,
            k1,
            v1,
            k2,
            v2,
            ..
        } => {
            u.set_ref(base);
            u.set_reg(k1);
            u.set_reg(v1);
            u.set_reg(k2);
            u.set_reg(v2);
        }
        Instr::SeqOverlayOuterEq {
            target,
            file,
            off,
            dlen,
            fill,
            ..
        } => {
            u.set_reg(target);
            u.set_reg(file);
            u.set_reg(off);
            u.set_reg(dlen);
            u.set_reg(fill);
        }
        _ => {}
    }
}
