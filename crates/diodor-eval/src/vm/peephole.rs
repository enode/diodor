//! Jump-target-safe peephole optimizer, liveness-based superinstruction fusion,
//! and intra-basic-block pure borrow CSE for VM bytecode.
//!
//! Runs once per compiled [`super::ir::VmProgram`] before bytecode validation.
//! Every transformation strictly preserves:
//! - Jump targets (including `post_guard_pc`): never fuses across a jump target,
//!   and remaps all jump/branch/call/iterator/memo targets atomically.
//! - Register and `RefSlot` liveness: uses exact backward CFG liveness analysis
//!   (handling branches, loops, `CallSub`/`RetSub`, and `post_guard_pc`) so
//!   intermediate temporaries are dropped only when provably dead after their
//!   consumer.
//! - Exact deopt and error parity with the unfused instruction stream.

mod cse;
mod liveness;

use super::ir::{Instr, QuorumRecordCoverSpec};
use liveness::{Liveness, compute_liveness};

/// Run peephole optimization, superinstruction fusion, and pure borrow CSE in
/// place, remapping all branch targets and `post_guard_pc`.
#[cfg(test)]
pub(super) fn optimize_code(code: &mut Vec<Instr>, post_guard_pc: &mut u16) {
    optimize_code_with_covers(code, post_guard_pc, &[]);
}

/// Run peephole optimization, superinstruction fusion, and pure borrow CSE in
/// place, tracking register uses inside `quorum_covers`.
pub(super) fn optimize_code_with_covers(
    code: &mut Vec<Instr>,
    post_guard_pc: &mut u16,
    quorum_covers: &[QuorumRecordCoverSpec],
) {
    if code.len() < 2 {
        return;
    }
    // Pass 1: Eliminate redundant `op { dst: tmp } + Move { dst, src: tmp }`.
    run_pass(code, post_guard_pc, quorum_covers, try_elim_move);
    // Pass 2: Fuse hot 2-, 3-, and 4-instruction borrow, ALU, and branch sequences.
    run_pass(code, post_guard_pc, quorum_covers, try_fuse_super);
    // Pass 3: Intra-basic-block CSE of pure repeated borrows.
    let _cse_changed = cse::run_borrow_cse(code, post_guard_pc, quorum_covers);
    // Pass 4: Second fusion pass for chained pairs (e.g. BorrowSlotIndex + RefUnboxScalar / BorrowFieldUnbox).
    run_pass(code, post_guard_pc, quorum_covers, try_fuse_super_post_cse);
    // Pass 5: Convert dead-source EmitSlot / VecBufPush into zero-clone moves.
    mark_dead_takes(code, quorum_covers);
}

fn mark_dead_takes(code: &mut [Instr], quorum_covers: &[QuorumRecordCoverSpec]) {
    let liveness = compute_liveness(code, quorum_covers);
    for (i, instr) in code.iter_mut().enumerate() {
        if let Instr::VecBufPush { buf, val } = *instr
            && !liveness.live_out[i].has_reg(val)
        {
            *instr = Instr::VecBufPushTake { buf, val };
        }
    }
}

#[derive(Clone, Copy)]
enum StepAction {
    Emit1(Instr, usize),
    Emit2(Instr, Instr, usize),
}

fn run_pass(
    code: &mut Vec<Instr>,
    post_guard_pc: &mut u16,
    quorum_covers: &[QuorumRecordCoverSpec],
    step: fn(&[Instr], usize, &[bool], &Liveness) -> Option<StepAction>,
) {
    let len = code.len();
    let targets = collect_jump_targets(code, *post_guard_pc);
    let liveness = compute_liveness(code, quorum_covers);
    let mut out = Vec::with_capacity(len);
    let mut old_to_new = vec![0_u16; len + 1];
    let mut i = 0;
    let mut changed = false;
    while i < len {
        let Ok(new_pc) = u16::try_from(out.len()) else {
            return;
        };
        old_to_new[i] = new_pc;
        if let Some(action) = step(code, i, &targets, &liveness) {
            changed = true;
            let consumed = emit_action(&mut out, action);
            old_to_new[(i + 1)..(i + consumed)].fill(new_pc);
            i += consumed;
        } else {
            out.push(code[i]);
            i += 1;
        }
    }
    if !changed {
        return;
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

fn emit_action(out: &mut Vec<Instr>, action: StepAction) -> usize {
    match action {
        StepAction::Emit1(instr, consumed) => {
            out.push(instr);
            consumed
        }
        StepAction::Emit2(first, second, consumed) => {
            out.push(first);
            out.push(second);
            consumed
        }
    }
}

fn try_elim_move(
    code: &[Instr],
    i: usize,
    targets: &[bool],
    liveness: &Liveness,
) -> Option<StepAction> {
    if i + 1 >= code.len() || targets[i + 1] {
        return None;
    }
    let Instr::Move { dst, src } = code[i + 1] else {
        return None;
    };
    if dst != src && liveness.live_out[i + 1].has_reg(src) {
        return None;
    }
    Some(StepAction::Emit1(rewrite_reg_dst(code[i], src, dst)?, 2))
}

const fn rewrite_reg_dst(mut instr: Instr, old: u8, new: u8) -> Option<Instr> {
    let Some(dst_ref) = reg_dst_mut(&mut instr) else {
        return None;
    };
    if *dst_ref != old {
        return None;
    }
    *dst_ref = new;
    Some(instr)
}

const fn reg_dst_mut(instr: &mut Instr) -> Option<&mut u8> {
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
        | Instr::SetContains { dst, .. }
        | Instr::SetSubset { dst, .. }
        | Instr::SetDisjoint { dst, .. }
        | Instr::MakeTuple2 { dst, .. }
        | Instr::MakeSet1 { dst, .. }
        | Instr::IntBinImm { dst, .. }
        | Instr::BorrowIndexImmUnbox { dst, .. }
        | Instr::BoxIndexImm { dst, .. }
        | Instr::SlotLen { dst, .. } => Some(dst),
        _ => None,
    }
}

fn try_fuse_super(
    code: &[Instr],
    i: usize,
    targets: &[bool],
    liveness: &Liveness,
) -> Option<StepAction> {
    if let Some(act) = try_fuse_multi(code, i, targets, liveness) {
        return Some(act);
    }
    if i + 1 >= code.len() || targets[i + 1] {
        return None;
    }
    let live_after = liveness.live_out[i + 1];
    try_fuse_borrow_pair(code[i], code[i + 1], live_after, false)
        .or_else(|| try_fuse_imm_or_const_pair(code[i], code[i + 1], live_after))
        .or_else(|| try_fuse_jump_pair(code[i], code[i + 1], live_after))
}

fn try_fuse_super_post_cse(
    code: &[Instr],
    i: usize,
    targets: &[bool],
    liveness: &Liveness,
) -> Option<StepAction> {
    if let Some(act) = try_fuse_multi(code, i, targets, liveness) {
        return Some(act);
    }
    if i + 1 >= code.len() || targets[i + 1] {
        return None;
    }
    let live_after = liveness.live_out[i + 1];
    try_fuse_borrow_pair(code[i], code[i + 1], live_after, true)
        .or_else(|| try_fuse_imm_or_const_pair(code[i], code[i + 1], live_after))
        .or_else(|| try_fuse_jump_pair(code[i], code[i + 1], live_after))
}

fn try_fuse_multi(
    code: &[Instr],
    i: usize,
    targets: &[bool],
    liveness: &Liveness,
) -> Option<StepAction> {
    if i + 2 >= code.len() || targets[i + 1] || targets[i + 2] {
        return None;
    }
    try_fuse_slot_load_index(code[i], code[i + 1], code[i + 2], liveness.live_out[i + 2])
        .or_else(|| try_fuse_field_eq_int_jif(code, i, targets, liveness))
        .or_else(|| {
            try_fuse_ref_eq_const_jif(code[i], code[i + 1], code[i + 2], liveness.live_out[i + 2])
        })
        .or_else(|| {
            try_fuse_const_field_contains_jif(
                code[i],
                code[i + 1],
                code[i + 2],
                liveness.live_out[i + 2],
            )
        })
}

fn try_fuse_ref_eq_const_jif(
    first: Instr,
    second: Instr,
    third: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let (
        Instr::BorrowConst { dst: cref, id },
        Instr::RefEqRef {
            dst,
            lhs,
            rhs,
            negate,
        },
        jump,
    ) = (first, second, third)
    else {
        return None;
    };
    let (cond, target, flip) = match jump {
        Instr::JumpIfFalse { cond, target } => (cond, target, false),
        Instr::JumpIfTrue { cond, target } => (cond, target, true),
        _ => return None,
    };
    if dst != cond || lhs == rhs || live_after.has_ref(cref) || live_after.has_reg(dst) {
        return None;
    }
    let other = if rhs == cref {
        lhs
    } else if lhs == cref {
        rhs
    } else {
        return None;
    };
    Some(StepAction::Emit1(
        Instr::RefEqConstJumpIfFalse {
            lhs: other,
            id,
            negate: negate ^ flip,
            target,
        },
        3,
    ))
}

fn try_fuse_const_field_contains_jif(
    first: Instr,
    second: Instr,
    third: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let (
        Instr::BorrowConst { dst: sref, id },
        Instr::BorrowField {
            dst: fref,
            base,
            field,
        },
        Instr::RefSetContainsRefJumpIfFalse {
            set,
            elem,
            negate,
            target,
        },
    ) = (first, second, third)
    else {
        return None;
    };
    if set != sref || elem != fref || base == sref || fref == sref || live_after.has_ref(sref) {
        return None;
    }
    Some(StepAction::Emit2(
        Instr::BorrowField {
            dst: fref,
            base,
            field,
        },
        Instr::RefInConstSetJumpIfFalse {
            set: id,
            elem: fref,
            negate,
            target,
        },
        3,
    ))
}

fn try_fuse_slot_load_index(
    first: Instr,
    second: Instr,
    third: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let Instr::BorrowSlot {
        dst: base,
        slot,
        primed,
    } = first
    else {
        return None;
    };
    if !matches!(
        second,
        Instr::LoadInt { .. } | Instr::LoadAtom { .. } | Instr::LoadBool { .. }
    ) {
        return None;
    }
    let (Instr::BorrowIndex { dst, base: b2, key }
    | Instr::BorrowTupleAt {
        dst,
        base: b2,
        idx: key,
    }) = third
    else {
        return None;
    };
    if base != b2 || (dst != base && live_after.has_ref(base)) {
        return None;
    }
    Some(StepAction::Emit2(
        second,
        Instr::BorrowSlotIndex {
            dst,
            slot,
            key,
            primed,
        },
        3,
    ))
}

fn try_fuse_field_eq_int_jif(
    code: &[Instr],
    i: usize,
    targets: &[bool],
    liveness: &Liveness,
) -> Option<StepAction> {
    if i + 3 >= code.len() || targets[i + 3] {
        return None;
    }
    let (
        Instr::BorrowField {
            dst: fref,
            base,
            field,
        },
        Instr::LoadInt { dst: kreg, imm },
        Instr::RefEqVal {
            dst,
            lhs,
            rhs,
            negate: false,
        },
        Instr::JumpIfFalse { cond, target },
    ) = (code[i], code[i + 1], code[i + 2], code[i + 3])
    else {
        return None;
    };
    let live_after_cmp = liveness.live_out[i + 2];
    if fref != lhs
        || kreg != rhs
        || cond != dst
        || live_after_cmp.has_ref(fref)
        || (kreg != dst && live_after_cmp.has_reg(kreg))
    {
        return None;
    }
    let imm8 = i8::try_from(imm).ok()?;
    Some(StepAction::Emit1(
        Instr::RefFieldEqIntJumpIfFalse {
            dst,
            base,
            field,
            imm: imm8,
            target,
        },
        4,
    ))
}

fn try_fuse_borrow_pair(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
    post_cse: bool,
) -> Option<StepAction> {
    match (first, second) {
        (
            Instr::BorrowSlot {
                dst: base,
                slot,
                primed,
            },
            Instr::BorrowIndex { dst, base: b2, key }
            | Instr::BorrowTupleAt {
                dst,
                base: b2,
                idx: key,
            },
        ) if base == b2 && (dst == base || !live_after.has_ref(base)) => Some(StepAction::Emit1(
            Instr::BorrowSlotIndex {
                dst,
                slot,
                key,
                primed,
            },
            2,
        )),
        (
            Instr::BorrowSlotIndex {
                dst: tmp,
                slot,
                key,
                primed,
            },
            Instr::BorrowFieldUnbox {
                dst,
                base: b2,
                field,
            },
        ) if post_cse && tmp == b2 && !live_after.has_ref(tmp) => Some(StepAction::Emit1(
            Instr::BorrowSlotIndexFieldUnbox {
                dst,
                slot,
                key,
                field,
                primed,
            },
            2,
        )),
        (
            Instr::BorrowSlotIndex {
                dst: tmp,
                slot,
                key,
                primed,
            },
            Instr::RefUnboxScalar { dst, src },
        ) if tmp == src && !live_after.has_ref(tmp) => Some(StepAction::Emit1(
            Instr::BorrowSlotIndexUnbox {
                dst,
                slot,
                key,
                primed,
            },
            2,
        )),
        _ => try_fuse_borrow_field_eq_val_jif(first, second, live_after),
    }
}

fn try_fuse_borrow_field_eq_val_jif(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    if let (
        Instr::BorrowField {
            dst: fref,
            base,
            field,
        },
        Instr::RefEqValJumpIfFalse {
            dst,
            lhs,
            rhs,
            negate,
            target,
        },
    ) = (first, second)
        && fref == lhs
        && !live_after.has_ref(fref)
        && let Ok(field8) = u8::try_from(field)
    {
        return Some(StepAction::Emit1(
            Instr::RefFieldEqValJumpIfFalse {
                dst,
                base,
                field: field8,
                rhs,
                negate,
                target,
            },
            2,
        ));
    }
    try_fuse_unbox_pair(first, second, live_after)
}

fn try_fuse_imm_or_const_pair(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    try_fuse_int_bin_imm(first, second, live_after)
        .or_else(|| try_fuse_int_cmp_imm_jif(first, second, live_after))
        .or_else(|| try_fuse_eq_imm_or_const_jif(first, second, live_after))
        .or_else(|| try_fuse_index_or_const_set_imm(first, second, live_after))
}

fn try_fuse_int_bin_imm(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let (Instr::LoadInt { dst: k, imm }, Instr::IntBin { dst, op, lhs, rhs }) = (first, second)
    else {
        return None;
    };
    if dst != k && live_after.has_reg(k) {
        return None;
    }
    let imm16 = i16::try_from(imm).ok()?;
    if rhs == k && lhs != k {
        Some(StepAction::Emit1(
            Instr::IntBinImm {
                dst,
                op,
                lhs,
                imm: imm16,
            },
            2,
        ))
    } else if lhs == k
        && rhs != k
        && matches!(
            op,
            super::ir::IntBinOp::Add
                | super::ir::IntBinOp::Mul
                | super::ir::IntBinOp::Min
                | super::ir::IntBinOp::Max
        )
    {
        Some(StepAction::Emit1(
            Instr::IntBinImm {
                dst,
                op,
                lhs: rhs,
                imm: imm16,
            },
            2,
        ))
    } else {
        None
    }
}

fn try_fuse_int_cmp_imm_jif(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let (
        Instr::LoadInt { dst: k, imm },
        Instr::IntCmpJumpIfFalse {
            dst,
            op,
            lhs,
            rhs,
            target,
        },
    ) = (first, second)
    else {
        return None;
    };
    if live_after.has_reg(k) || live_after.has_reg(dst) {
        return None;
    }
    let imm16 = i16::try_from(imm).ok()?;
    if rhs == k && lhs != k {
        Some(StepAction::Emit1(
            Instr::IntCmpImmJumpIfFalse {
                op,
                lhs,
                imm: imm16,
                target,
            },
            2,
        ))
    } else if lhs == k && rhs != k {
        let flipped = match op {
            super::ir::CmpOp::Lt => super::ir::CmpOp::Gt,
            super::ir::CmpOp::Le => super::ir::CmpOp::Ge,
            super::ir::CmpOp::Gt => super::ir::CmpOp::Lt,
            super::ir::CmpOp::Ge => super::ir::CmpOp::Le,
        };
        Some(StepAction::Emit1(
            Instr::IntCmpImmJumpIfFalse {
                op: flipped,
                lhs: rhs,
                imm: imm16,
                target,
            },
            2,
        ))
    } else {
        None
    }
}

fn try_fuse_eq_imm_or_const_jif(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    match (first, second) {
        (
            Instr::LoadInt { dst: k, imm },
            Instr::ValEqJumpIfFalse {
                dst,
                lhs,
                rhs,
                negate,
                target,
            },
        ) if !live_after.has_reg(k) && !live_after.has_reg(dst) && lhs != rhs => {
            let imm16 = i16::try_from(imm).ok()?;
            let other = if rhs == k {
                lhs
            } else if lhs == k {
                rhs
            } else {
                return None;
            };
            Some(StepAction::Emit1(
                Instr::ValEqIntJumpIfFalse {
                    lhs: other,
                    imm: imm16,
                    negate,
                    target,
                },
                2,
            ))
        }
        (
            Instr::BorrowConst { dst: cref, id },
            Instr::RefEqValJumpIfFalse {
                dst,
                lhs,
                rhs,
                negate,
                target,
            },
        ) if lhs == cref && !live_after.has_ref(cref) && !live_after.has_reg(dst) => {
            Some(StepAction::Emit1(
                Instr::ValEqConstJumpIfFalse {
                    lhs: rhs,
                    id,
                    negate,
                    target,
                },
                2,
            ))
        }
        _ => None,
    }
}

fn try_fuse_index_or_const_set_imm(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    match (first, second) {
        (
            Instr::BorrowSlot {
                dst: tmp,
                slot,
                primed,
            },
            Instr::RefLen { dst, src },
        ) if tmp == src && !live_after.has_ref(tmp) => {
            Some(StepAction::Emit1(Instr::SlotLen { dst, slot, primed }, 2))
        }
        (Instr::LoadInt { dst: k, imm }, Instr::BorrowIndexUnbox { dst, base, key })
            if key == k && (dst == k || !live_after.has_reg(k)) =>
        {
            let imm16 = i16::try_from(imm).ok()?;
            Some(StepAction::Emit1(
                Instr::BorrowIndexImmUnbox {
                    dst,
                    base,
                    imm: imm16,
                },
                2,
            ))
        }
        (
            Instr::LoadInt { dst: k, imm },
            Instr::BoxIndex {
                dst,
                target: base,
                key,
            },
        ) if key == k && base != k && (dst == k || !live_after.has_reg(k)) => {
            let imm16 = i16::try_from(imm).ok()?;
            Some(StepAction::Emit1(
                Instr::BoxIndexImm {
                    dst,
                    base,
                    imm: imm16,
                },
                2,
            ))
        }
        (
            Instr::BorrowConst { dst: sref, id },
            Instr::RefSetContainsRefJumpIfFalse {
                set,
                elem,
                negate,
                target,
            },
        ) if set == sref && elem != sref && !live_after.has_ref(sref) => Some(StepAction::Emit1(
            Instr::RefInConstSetJumpIfFalse {
                set: id,
                elem,
                negate,
                target,
            },
            2,
        )),
        _ => None,
    }
}

fn try_fuse_unbox_pair(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    if let Some(act) = try_fuse_index_field_pair(first, second, live_after) {
        return Some(act);
    }
    match (first, second) {
        (
            Instr::BorrowIndex {
                dst: tmp,
                base,
                key,
            }
            | Instr::BorrowTupleAt {
                dst: tmp,
                base,
                idx: key,
            },
            Instr::RefUnboxScalar { dst, src },
        ) if tmp == src && !live_after.has_ref(tmp) => Some(StepAction::Emit1(
            Instr::BorrowIndexUnbox { dst, base, key },
            2,
        )),
        (
            Instr::BorrowField {
                dst: tmp,
                base,
                field,
            },
            Instr::RefUnboxScalar { dst, src },
        ) if tmp == src && !live_after.has_ref(tmp) => Some(StepAction::Emit1(
            Instr::BorrowFieldUnbox { dst, base, field },
            2,
        )),
        (
            Instr::DagDescendants {
                dst: tmp,
                verts,
                edges,
                sources,
                include_sources: false,
            },
            Instr::SetBin {
                dst,
                op: (super::ir::BitsetBinOp::Union, _),
                lhs,
                rhs,
            },
        ) if ((lhs == tmp && rhs == sources) || (rhs == tmp && lhs == sources))
            && (dst == tmp || !live_after.has_reg(tmp)) =>
        {
            Some(StepAction::Emit1(
                Instr::DagDescendants {
                    dst,
                    verts,
                    edges,
                    sources,
                    include_sources: true,
                },
                2,
            ))
        }
        _ => None,
    }
}

fn try_fuse_index_field_pair(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    match (first, second) {
        (
            Instr::BorrowIndex {
                dst: tmp,
                base,
                key,
            }
            | Instr::BorrowTupleAt {
                dst: tmp,
                base,
                idx: key,
            },
            Instr::BorrowFieldUnbox {
                dst,
                base: b2,
                field,
            },
        ) if tmp == b2 && !live_after.has_ref(tmp) => Some(StepAction::Emit1(
            Instr::BorrowIndexFieldUnbox {
                dst,
                base,
                key,
                field,
            },
            2,
        )),
        (
            Instr::BoxIndex {
                dst: tmp,
                target,
                key,
            },
            Instr::BoxField {
                dst,
                target: t2,
                field,
            },
        ) if tmp == t2 && (dst == tmp || !live_after.has_reg(tmp)) => Some(StepAction::Emit1(
            Instr::BoxIndexField {
                dst,
                target,
                key,
                field,
            },
            2,
        )),
        _ => None,
    }
}

fn try_fuse_jump_pair(
    first: Instr,
    second: Instr,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    let (cond, target, flip) = match second {
        Instr::JumpIfFalse { cond, target } => (cond, target, false),
        Instr::JumpIfTrue { cond, target } => (cond, target, true),
        _ => return None,
    };
    try_fuse_cmp_jump(first, cond, target, flip, live_after)
        .or_else(|| try_fuse_set_jump(first, cond, target, flip, live_after))
}

fn try_fuse_cmp_jump(
    first: Instr,
    cond: u8,
    target: u16,
    flip: bool,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    match first {
        Instr::RefEqVal {
            dst,
            lhs,
            rhs,
            negate,
        } if dst == cond && (!flip || !live_after.has_reg(dst)) => Some(StepAction::Emit1(
            Instr::RefEqValJumpIfFalse {
                dst,
                lhs,
                rhs,
                negate: negate ^ flip,
                target,
            },
            2,
        )),
        Instr::ValEq {
            dst,
            lhs,
            rhs,
            negate,
        } if dst == cond && (!flip || !live_after.has_reg(dst)) => Some(StepAction::Emit1(
            Instr::ValEqJumpIfFalse {
                dst,
                lhs,
                rhs,
                negate: negate ^ flip,
                target,
            },
            2,
        )),
        Instr::IntCmp { dst, op, lhs, rhs }
            if dst == cond && (!flip || !live_after.has_reg(dst)) =>
        {
            let eff_op = if flip {
                match op {
                    super::ir::CmpOp::Lt => super::ir::CmpOp::Ge,
                    super::ir::CmpOp::Le => super::ir::CmpOp::Gt,
                    super::ir::CmpOp::Gt => super::ir::CmpOp::Le,
                    super::ir::CmpOp::Ge => super::ir::CmpOp::Lt,
                }
            } else {
                op
            };
            Some(StepAction::Emit1(
                Instr::IntCmpJumpIfFalse {
                    dst,
                    op: eff_op,
                    lhs,
                    rhs,
                    target,
                },
                2,
            ))
        }
        _ => None,
    }
}

fn try_fuse_set_jump(
    first: Instr,
    cond: u8,
    target: u16,
    flip: bool,
    live_after: liveness::LiveSet,
) -> Option<StepAction> {
    match first {
        Instr::BitsetTestBit {
            dst,
            set,
            elem,
            univ,
            negate,
        } if dst == cond && !live_after.has_reg(dst) => Some(StepAction::Emit1(
            Instr::BitsetTestJumpIfFalse {
                set,
                elem,
                univ,
                negate: negate ^ flip,
                target,
            },
            2,
        )),
        Instr::RefSetContainsRef {
            dst,
            set,
            elem,
            negate,
        } if dst == cond && !live_after.has_reg(dst) => Some(StepAction::Emit1(
            Instr::RefSetContainsRefJumpIfFalse {
                set,
                elem,
                negate: negate ^ flip,
                target,
            },
            2,
        )),
        Instr::RefSetContains {
            dst,
            set,
            elem,
            negate,
        } if dst == cond && !live_after.has_reg(dst) => Some(StepAction::Emit1(
            Instr::RefSetContainsJumpIfFalse {
                set,
                elem,
                negate: negate ^ flip,
                target,
            },
            2,
        )),
        _ => None,
    }
}

pub(super) fn collect_jump_targets(code: &[Instr], post_guard_pc: u16) -> Vec<bool> {
    let mut targets = vec![false; code.len()];
    if !targets.is_empty() {
        targets[0] = true;
    }
    if post_guard_pc > 0 && usize::from(post_guard_pc) < targets.len() {
        targets[usize::from(post_guard_pc)] = true;
    }
    for &instr in code {
        if let Some(t) = instr_target(instr)
            && usize::from(t) < targets.len()
        {
            targets[usize::from(t)] = true;
        }
    }
    targets
}

pub(super) const fn instr_target(instr: Instr) -> Option<u16> {
    match instr {
        Instr::Jump { target }
        | Instr::CallSub { target }
        | Instr::JumpIfFalse { target, .. }
        | Instr::JumpIfTrue { target, .. }
        | Instr::JumpIfLazyDone { target, .. }
        | Instr::IterBitsetNext { done: target, .. }
        | Instr::IterIntNext { done: target, .. }
        | Instr::IterConstNextRef { done: target, .. }
        | Instr::IterSetNextRef { done: target, .. }
        | Instr::IterSetNextBox { done: target, .. }
        | Instr::IterPowerSetNext { done: target, .. }
        | Instr::RecMemoLookup { miss: target, .. }
        | Instr::MemoLoad { miss: target, .. }
        | Instr::ParentMemoLoad { miss: target, .. }
        | Instr::ValueMemoLoad { miss: target, .. }
        | Instr::DagLinInit {
            base_hit: target, ..
        }
        | Instr::DagLinIterNext { done: target, .. }
        | Instr::ChooseUniqueOwner { miss: target, .. }
        | Instr::RefChooseUniqueOwner { miss: target, .. }
        | Instr::RefFieldEqIntJumpIfFalse { target, .. }
        | Instr::RefFieldEqValJumpIfFalse { target, .. }
        | Instr::RefEqValJumpIfFalse { target, .. }
        | Instr::ValEqJumpIfFalse { target, .. }
        | Instr::IntCmpJumpIfFalse { target, .. }
        | Instr::BitsetTestJumpIfFalse { target, .. }
        | Instr::IntCmpImmJumpIfFalse { target, .. }
        | Instr::ValEqIntJumpIfFalse { target, .. }
        | Instr::ValEqConstJumpIfFalse { target, .. }
        | Instr::RefEqConstJumpIfFalse { target, .. }
        | Instr::RefSetContainsRefJumpIfFalse { target, .. }
        | Instr::RefInConstSetJumpIfFalse { target, .. }
        | Instr::RefSetContainsJumpIfFalse { target, .. } => Some(target),
        _ => None,
    }
}

pub(super) fn remap_target(instr: &mut Instr, map: &[u16]) {
    if let Some(target) = target_mut(instr) {
        *target = map[usize::from(*target)];
    }
}

const fn target_mut(instr: &mut Instr) -> Option<&mut u16> {
    match instr {
        Instr::Jump { target }
        | Instr::CallSub { target }
        | Instr::JumpIfFalse { target, .. }
        | Instr::JumpIfTrue { target, .. }
        | Instr::JumpIfLazyDone { target, .. }
        | Instr::IterBitsetNext { done: target, .. }
        | Instr::IterIntNext { done: target, .. }
        | Instr::IterConstNextRef { done: target, .. }
        | Instr::IterSetNextRef { done: target, .. }
        | Instr::IterSetNextBox { done: target, .. }
        | Instr::IterPowerSetNext { done: target, .. }
        | Instr::RecMemoLookup { miss: target, .. }
        | Instr::MemoLoad { miss: target, .. }
        | Instr::ParentMemoLoad { miss: target, .. }
        | Instr::ValueMemoLoad { miss: target, .. }
        | Instr::DagLinInit {
            base_hit: target, ..
        }
        | Instr::DagLinIterNext { done: target, .. }
        | Instr::ChooseUniqueOwner { miss: target, .. }
        | Instr::RefChooseUniqueOwner { miss: target, .. }
        | Instr::RefFieldEqIntJumpIfFalse { target, .. }
        | Instr::RefFieldEqValJumpIfFalse { target, .. }
        | Instr::RefEqValJumpIfFalse { target, .. }
        | Instr::ValEqJumpIfFalse { target, .. }
        | Instr::IntCmpJumpIfFalse { target, .. }
        | Instr::BitsetTestJumpIfFalse { target, .. }
        | Instr::IntCmpImmJumpIfFalse { target, .. }
        | Instr::ValEqIntJumpIfFalse { target, .. }
        | Instr::ValEqConstJumpIfFalse { target, .. }
        | Instr::RefEqConstJumpIfFalse { target, .. }
        | Instr::RefSetContainsRefJumpIfFalse { target, .. }
        | Instr::RefInConstSetJumpIfFalse { target, .. }
        | Instr::RefSetContainsJumpIfFalse { target, .. } => Some(target),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peephole_never_fuses_across_jump_target_and_remaps_post_guard_pc() {
        let mut code = vec![
            Instr::BorrowSlot {
                dst: 0,
                slot: 1,
                primed: false,
            },
            Instr::BorrowIndex {
                dst: 1,
                base: 0,
                key: 0,
            },
            Instr::RefEqVal {
                dst: 2,
                lhs: 1,
                rhs: 0,
                negate: false,
            },
            Instr::JumpIfFalse { cond: 2, target: 5 },
            Instr::Jump { target: 3 },
            Instr::Return { src: 2 },
        ];
        let mut post_guard_pc = 2_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert_eq!(post_guard_pc, 1);
        assert!(matches!(code[0], Instr::BorrowSlotIndex { .. }));
        assert!(matches!(code[1], Instr::RefEqVal { .. }));
        assert!(matches!(code[2], Instr::JumpIfFalse { target: 4, .. }));
        assert!(matches!(code[3], Instr::Jump { target: 2 }));
    }

    #[test]
    fn peephole_eliminates_move_and_fuses_four_op_field_eq_int_jif() {
        let mut code = vec![
            Instr::BorrowField {
                dst: 1,
                base: 0,
                field: 3,
            },
            Instr::LoadInt { dst: 1, imm: 2 },
            Instr::RefEqVal {
                dst: 2,
                lhs: 1,
                rhs: 1,
                negate: false,
            },
            Instr::Move { dst: 0, src: 2 },
            Instr::JumpIfFalse { cond: 0, target: 6 },
            Instr::LoadBool { dst: 0, val: true },
            Instr::Return { src: 0 },
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert_eq!(code.len(), 3);
        assert!(matches!(
            code[0],
            Instr::RefFieldEqIntJumpIfFalse {
                dst: 0,
                base: 0,
                field: 3,
                imm: 2,
                target: 2
            }
        ));
    }

    #[test]
    fn liveness_fuses_reused_temp_across_blocks_but_preserves_live_branch_ref() {
        // Ref 0 is reused in two disjoint blocks (whole-program read count = 2),
        // so liveness MUST fuse both pairs.
        let mut code = vec![
            Instr::BorrowSlot {
                dst: 0,
                slot: 1,
                primed: false,
            },
            Instr::BorrowIndex {
                dst: 1,
                base: 0,
                key: 0,
            },
            Instr::RefUnboxScalar { dst: 2, src: 1 },
            Instr::JumpIfFalse { cond: 2, target: 6 },
            Instr::BorrowSlot {
                dst: 0,
                slot: 2,
                primed: false,
            },
            Instr::BorrowIndex {
                dst: 1,
                base: 0,
                key: 0,
            },
            Instr::RefUnboxScalar { dst: 2, src: 1 },
            Instr::Return { src: 2 },
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        let fused_count = code
            .iter()
            .filter(|i| matches!(i, Instr::BorrowSlotIndex { .. }))
            .count();
        assert_eq!(fused_count, 2);

        // Now keep ref 0 live across the branch into the target block: MUST NOT fuse first pair!
        let mut live_code = vec![
            Instr::BorrowSlot {
                dst: 0,
                slot: 1,
                primed: false,
            },
            Instr::BorrowIndex {
                dst: 1,
                base: 0,
                key: 0,
            },
            Instr::RefUnboxScalar { dst: 2, src: 1 },
            Instr::JumpIfFalse { cond: 2, target: 5 },
            Instr::Return { src: 2 },
            Instr::RefLen { dst: 2, src: 0 },
            Instr::Return { src: 2 },
        ];
        let mut pg = 0_u16;
        optimize_code(&mut live_code, &mut pg);
        assert!(matches!(live_code[0], Instr::BorrowSlot { dst: 0, .. }));
        assert!(matches!(live_code[1], Instr::BorrowIndexUnbox { .. }));
    }

    #[test]
    fn liveness_preserves_ref_live_at_post_guard_pc_and_loop_backedge() {
        // Ref 0 written before post_guard_pc and read at post_guard_pc: must not drop BorrowSlot.
        let mut code = vec![
            Instr::BorrowSlot {
                dst: 0,
                slot: 1,
                primed: false,
            },
            Instr::BorrowIndex {
                dst: 1,
                base: 0,
                key: 0,
            },
            Instr::RefUnboxScalar { dst: 2, src: 1 },
            Instr::JumpIfFalse { cond: 2, target: 6 },
            Instr::RefLen { dst: 2, src: 0 },
            Instr::Return { src: 2 },
            Instr::ReturnActionFalse,
        ];
        let mut post_guard_pc = 4_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert!(matches!(code[0], Instr::BorrowSlot { dst: 0, .. }));
        assert_eq!(post_guard_pc, 3);
        assert!(matches!(
            code[usize::from(post_guard_pc)],
            Instr::RefLen { src: 0, .. }
        ));
    }

    #[test]
    fn borrow_cse_dedups_repeated_slot_index_and_invalidates_on_key_redef() {
        let mut code = vec![
            Instr::BorrowSlotIndex {
                dst: 1,
                slot: 3,
                key: 0,
                primed: false,
            },
            Instr::RefLen { dst: 2, src: 1 },
            // Redundant borrow of same (slot 3, key 0) into ref 2: should be eliminated & rewritten to ref 1.
            Instr::BorrowSlotIndex {
                dst: 2,
                slot: 3,
                key: 0,
                primed: false,
            },
            Instr::BorrowFieldUnbox {
                dst: 3,
                base: 2,
                field: 1,
            },
            // Redefine key reg 0: must invalidate CSE entry!
            Instr::LoadInt { dst: 0, imm: 5 },
            Instr::BorrowSlotIndex {
                dst: 4,
                slot: 3,
                key: 0,
                primed: false,
            },
            Instr::RefLen { dst: 5, src: 4 },
            Instr::Return { src: 5 },
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert_eq!(code.len(), 7);
        assert!(matches!(code[0], Instr::BorrowSlotIndex { dst: 1, .. }));
        assert!(matches!(
            code[2],
            Instr::BorrowFieldUnbox {
                dst: 3,
                base: 1,
                field: 1
            }
        ));
        assert!(matches!(code[4], Instr::BorrowSlotIndex { dst: 4, .. }));
    }

    #[test]
    fn liveness_preserves_reg_across_loop_backedge_and_iter_done_edge() {
        // Reg 2 is written by LoadInt, copied to reg 3, and read at loop exit (pc 5)
        // when IterIntNext jumps to done=5 without writing reg 2.
        let mut code = vec![
            Instr::LoadInt { dst: 2, imm: 7 },
            Instr::Move { dst: 3, src: 2 },
            Instr::IterIntNext {
                iter: 0,
                dst: 2,
                done: 5,
            },
            Instr::Jump { target: 2 },
            Instr::Return { src: 3 },
            Instr::Return { src: 2 },
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        // Move MUST NOT be eliminated because reg 2 is live on IterIntNext's done edge!
        assert!(matches!(code[0], Instr::LoadInt { dst: 2, imm: 7 }));
        assert!(matches!(code[1], Instr::Move { dst: 3, src: 2 }));
    }

    #[test]
    fn peephole_fuses_imm_const_contains_and_slot_len_superinstructions() {
        let mut code = vec![
            Instr::BorrowSlot {
                dst: 0,
                slot: 2,
                primed: false,
            },
            Instr::RefLen { dst: 1, src: 0 },
            Instr::LoadInt { dst: 2, imm: 1 },
            Instr::IntBin {
                dst: 1,
                op: super::super::ir::IntBinOp::Add,
                lhs: 1,
                rhs: 2,
            },
            Instr::LoadInt { dst: 3, imm: 5 },
            Instr::IntCmp {
                dst: 4,
                op: super::super::ir::CmpOp::Lt,
                lhs: 1,
                rhs: 3,
            },
            Instr::JumpIfFalse {
                cond: 4,
                target: 11,
            },
            Instr::BorrowConst { dst: 1, id: 7 },
            Instr::RefEqVal {
                dst: 5,
                lhs: 1,
                rhs: 1,
                negate: false,
            },
            Instr::JumpIfTrue {
                cond: 5,
                target: 11,
            },
            Instr::Return { src: 1 },
            Instr::ReturnActionFalse,
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert!(matches!(
            code[0],
            Instr::SlotLen {
                dst: 1,
                slot: 2,
                primed: false
            }
        ));
        assert!(matches!(
            code[1],
            Instr::IntBinImm {
                dst: 1,
                op: super::super::ir::IntBinOp::Add,
                lhs: 1,
                imm: 1
            }
        ));
        assert!(matches!(
            code[2],
            Instr::IntCmpImmJumpIfFalse {
                op: super::super::ir::CmpOp::Lt,
                lhs: 1,
                imm: 5,
                ..
            }
        ));
        assert!(matches!(
            code[3],
            Instr::ValEqConstJumpIfFalse {
                lhs: 1,
                id: 7,
                negate: true,
                ..
            }
        ));
    }

    #[test]
    fn peephole_fuses_borrow_field_eq_val_jif() {
        let mut code = vec![
            Instr::BorrowField {
                dst: 1,
                base: 0,
                field: 4,
            },
            Instr::RefEqVal {
                dst: 2,
                lhs: 1,
                rhs: 3,
                negate: true,
            },
            Instr::JumpIfFalse { cond: 2, target: 4 },
            Instr::LoadBool { dst: 0, val: true },
            Instr::Return { src: 0 },
        ];
        let mut post_guard_pc = 0_u16;
        optimize_code(&mut code, &mut post_guard_pc);
        assert_eq!(code.len(), 3);
        assert!(matches!(
            code[0],
            Instr::RefFieldEqValJumpIfFalse {
                dst: 2,
                base: 0,
                field: 4,
                rhs: 3,
                negate: true,
                target: 2
            }
        ));
    }
}
