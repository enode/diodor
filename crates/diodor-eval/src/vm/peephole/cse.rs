//! Intra-basic-block common subexpression elimination (CSE) for pure borrows.
//!
//! Eliminates repeated `BorrowSlot`, `BorrowConst`, `BorrowSlotIndex`,
//! `BorrowIndex`, `BorrowTupleAt`, and `BorrowField` instructions within the
//! same basic block when neither the base `RefSlot` nor key `Reg` has been
//! redefined in between, rewriting subsequent intra-block uses to the earlier
//! `RefSlot` when `dst` is not live out of the block.

use super::super::ir::Instr;
use super::liveness::{Liveness, compute_liveness, instr_defs, instr_uses};
use super::{collect_jump_targets, instr_target, remap_target};

#[derive(Clone, Copy, Eq, PartialEq)]
enum BorrowKey {
    Slot { slot: u16, primed: bool },
    Const(u16),
    SlotIndex { slot: u16, key: u8, primed: bool },
    Index { base: u8, key: u8 },
    TupleAt { base: u8, idx: u8 },
    Field { base: u8, field: u16 },
}

impl BorrowKey {
    const fn from_instr(instr: Instr) -> Option<(Self, u8)> {
        match instr {
            Instr::BorrowSlot { dst, slot, primed } => Some((Self::Slot { slot, primed }, dst)),
            Instr::BorrowConst { dst, id } => Some((Self::Const(id), dst)),
            Instr::BorrowSlotIndex {
                dst,
                slot,
                key,
                primed,
            } => Some((Self::SlotIndex { slot, key, primed }, dst)),
            Instr::BorrowIndex { dst, base, key } => Some((Self::Index { base, key }, dst)),
            Instr::BorrowTupleAt { dst, base, idx } => Some((Self::TupleAt { base, idx }, dst)),
            Instr::BorrowField { dst, base, field } => Some((Self::Field { base, field }, dst)),
            _ => None,
        }
    }

    const fn uses_ref(self, r: u8) -> bool {
        match self {
            Self::Index { base, .. } | Self::TupleAt { base, .. } | Self::Field { base, .. } => {
                base == r
            }
            Self::Slot { .. } | Self::Const(_) | Self::SlotIndex { .. } => false,
        }
    }

    fn invalidated_by(self, defs: super::liveness::LiveSet) -> bool {
        match self {
            Self::Slot { .. } | Self::Const(_) => false,
            Self::SlotIndex { key, .. } => defs.has_reg(key),
            Self::Index { base, key } | Self::TupleAt { base, idx: key } => {
                defs.has_ref(base) || defs.has_reg(key)
            }
            Self::Field { base, .. } => defs.has_ref(base),
        }
    }
}

/// Eliminate redundant pure borrows within each basic block and remap targets.
pub(super) fn run_borrow_cse(
    code: &mut Vec<Instr>,
    post_guard_pc: &mut u16,
    quorum_covers: &[super::super::ir::QuorumRecordCoverSpec],
) -> bool {
    let len = code.len();
    if len < 2 {
        return false;
    }
    let targets = collect_jump_targets(code, *post_guard_pc);
    let liveness = compute_liveness(code, quorum_covers);
    let mut deleted = vec![false; len];
    let mut changed = false;
    let mut bb_start = 0;
    while bb_start < len {
        let bb_end = find_block_end(code, &targets, bb_start);
        if optimize_block(code, &liveness, &mut deleted, bb_start, bb_end) {
            changed = true;
        }
        bb_start = bb_end;
    }
    if !changed {
        return false;
    }
    compact_code(code, post_guard_pc, &deleted);
    true
}

const fn find_block_end(code: &[Instr], targets: &[bool], start: usize) -> usize {
    let mut pc = start;
    while pc < code.len() {
        if pc > start && targets[pc] {
            return pc;
        }
        let ends_block = instr_target(code[pc]).is_some()
            || matches!(
                code[pc],
                Instr::RetSub
                    | Instr::Return { .. }
                    | Instr::ReturnActionOk
                    | Instr::ReturnActionFalse
                    | Instr::Deopt
            );
        pc += 1;
        if ends_block {
            return pc;
        }
    }
    pc
}

fn optimize_block(
    code: &mut [Instr],
    liveness: &Liveness,
    deleted: &mut [bool],
    bb_start: usize,
    bb_end: usize,
) -> bool {
    let mut avail: Vec<(BorrowKey, u8)> = Vec::new();
    let mut changed = false;
    for pc in bb_start..bb_end {
        if deleted[pc] {
            continue;
        }
        if let Some((key, dst)) = BorrowKey::from_instr(code[pc])
            && let Some(&(_, existing)) = avail.iter().find(|&&(k, _)| k == key)
            && try_eliminate_borrow(code, liveness, deleted, (pc, bb_end), (dst, existing))
        {
            changed = true;
            continue;
        }
        let defs = instr_defs(code[pc]);
        avail.retain(|&(k, r)| !defs.has_ref(r) && !k.invalidated_by(defs));
        if let Some((key, dst)) = BorrowKey::from_instr(code[pc])
            && !key.uses_ref(dst)
        {
            avail.push((key, dst));
        }
    }
    changed
}

fn try_eliminate_borrow(
    code: &mut [Instr],
    liveness: &Liveness,
    deleted: &mut [bool],
    (pc, bb_end): (usize, usize),
    (dst, existing): (u8, u8),
) -> bool {
    if dst == existing {
        deleted[pc] = true;
        return true;
    }
    let mut end_idx = bb_end;
    let mut last_use = None;
    for j in (pc + 1)..bb_end {
        if deleted[j] {
            continue;
        }
        if instr_uses(code[j]).has_ref(dst) {
            last_use = Some(j);
        }
        if instr_defs(code[j]).has_ref(dst) {
            end_idx = j;
            break;
        }
    }
    if end_idx == bb_end && liveness.live_out[bb_end - 1].has_ref(dst) {
        return false;
    }
    if let Some(lu) = last_use {
        let clobbered =
            ((pc + 1)..lu).any(|j| !deleted[j] && instr_defs(code[j]).has_ref(existing));
        if clobbered {
            return false;
        }
        for j in (pc + 1)..=lu {
            if !deleted[j] {
                rewrite_ref_uses(&mut code[j], dst, existing);
            }
        }
    }
    deleted[pc] = true;
    true
}

fn compact_code(code: &mut Vec<Instr>, post_guard_pc: &mut u16, deleted: &[bool]) {
    let len = code.len();
    let mut out = Vec::with_capacity(len);
    let mut old_to_new = vec![0_u16; len + 1];
    for (i, &instr) in code.iter().enumerate() {
        let Ok(new_pc) = u16::try_from(out.len()) else {
            return;
        };
        old_to_new[i] = new_pc;
        if !deleted[i] {
            out.push(instr);
        }
    }
    let Ok(end_pc) = u16::try_from(out.len()) else {
        return;
    };
    old_to_new[len] = end_pc;
    for instr in &mut out {
        remap_target(instr, &old_to_new);
    }
    if *post_guard_pc > 0 {
        *post_guard_pc = old_to_new[usize::from(*post_guard_pc)];
    }
    *code = out;
}

#[inline]
const fn swap_ref(slot: &mut u8, old: u8, new: u8) {
    if *slot == old {
        *slot = new;
    }
}

const fn rewrite_ref_uses(instr: &mut Instr, old: u8, new: u8) {
    match instr {
        Instr::BorrowField { base: r, .. }
        | Instr::RefUnboxScalar { src: r, .. }
        | Instr::RefUnboxBitset { src: r, .. }
        | Instr::RefToBox { src: r, .. }
        | Instr::RefLen { src: r, .. }
        | Instr::RefSeqLenOrNeg { src: r, .. }
        | Instr::RefCheckFuncDom { src: r, .. }
        | Instr::RefCheckMapLen { src: r, .. }
        | Instr::RefIsTupleLen { src: r, .. }
        | Instr::RefHasField { src: r, .. }
        | Instr::CheckRefShape { src: r, .. }
        | Instr::RefHead { src: r, .. }
        | Instr::RefSeqTail { src: r, .. }
        | Instr::RefSetCard { src: r, .. }
        | Instr::RefBigUnion { src: r, .. }
        | Instr::RefBigUnionToBitset { src: r, .. }
        | Instr::VecBufPushRef { src: r, .. }
        | Instr::IterSetInit { src: r, .. }
        | Instr::BorrowFieldUnbox { base: r, .. }
        | Instr::RefFieldEqIntJumpIfFalse { base: r, .. }
        | Instr::RefFieldEqValJumpIfFalse { base: r, .. }
        | Instr::ValueMemoLoad { key: r, .. }
        | Instr::RefEqConstJumpIfFalse { lhs: r, .. }
        | Instr::BorrowIndexImmUnbox { base: r, .. }
        | Instr::RefInConstSetJumpIfFalse { elem: r, .. } => swap_ref(r, old, new),
        _ => rewrite_ref_uses_ext(instr, old, new),
    }
}

const fn rewrite_ref_uses_ext(instr: &mut Instr, old: u8, new: u8) {
    match instr {
        Instr::BorrowIndex { base: r, .. }
        | Instr::BorrowTupleAt { base: r, .. }
        | Instr::RefSetContains { set: r, .. }
        | Instr::RefQuorumRecordCover { set: r, .. }
        | Instr::RefEqVal { lhs: r, .. }
        | Instr::RefSeqAppend { seq: r, .. }
        | Instr::RefSetUnionSingleton { set: r, .. }
        | Instr::RefSetRemoveElem { set: r, .. }
        | Instr::RefSetReplaceElem { set: r, .. }
        | Instr::RefSetDisjointBigUnionExcept { family: r, .. }
        | Instr::RefExceptField { base: r, .. }
        | Instr::RefFilterTupleFieldEq { set: r, .. }
        | Instr::IterSetFieldInit { set: r, .. }
        | Instr::IterSetField2Init { set: r, .. }
        | Instr::BorrowIndexUnbox { base: r, .. }
        | Instr::BorrowIndexFieldUnbox { base: r, .. }
        | Instr::RefEqValJumpIfFalse { lhs: r, .. }
        | Instr::CheckSubSeqBounds { seq: r, .. }
        | Instr::RefSeqSubSeq { seq: r, .. }
        | Instr::RefSeqEqRegAt { lhs: r, .. }
        | Instr::RefSetContainsPair { set: r, .. }
        | Instr::RefExcept1 { base: r, .. }
        | Instr::RefExceptFieldIndex { base: r, .. }
        | Instr::SeqSliceEqRef { rhs: r, .. }
        | Instr::RefExcept2 { base: r, .. }
        | Instr::RefExceptPair { base: r, .. }
        | Instr::ValueMemoStore { key: r, .. }
        | Instr::RefSetContainsJumpIfFalse { set: r, .. }
        | Instr::RefChooseUniqueOwner { family: r, .. } => swap_ref(r, old, new),
        Instr::RefSetContainsRef {
            set: a, elem: b, ..
        }
        | Instr::RefSetContainsRefJumpIfFalse {
            set: a, elem: b, ..
        }
        | Instr::RefEqRef { lhs: a, rhs: b, .. }
        | Instr::RefSeqSliceEq { lhs: a, rhs: b, .. } => {
            swap_ref(a, old, new);
            swap_ref(b, old, new);
        }
        Instr::RefSetContainsPairRef {
            set: a,
            first: b,
            second: c,
            ..
        }
        | Instr::IterPairEdgesRefInit {
            edges: a,
            verts: b,
            key: c,
            ..
        } => {
            swap_ref(a, old, new);
            swap_ref(b, old, new);
            swap_ref(c, old, new);
        }
        _ => {}
    }
}
