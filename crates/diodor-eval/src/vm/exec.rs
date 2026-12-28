//! Flat bytecode executor for the Tier 2 register VM (`#![forbid(unsafe_code)]`).
//!
//! Uses a stack-scoped 16-slot borrowed reference array `[Option<&'a Value>; 16]`
//! and 4 stack-scoped borrowed set-order iterators for zero-`Arc::clone` path
//! reads and set traversals.

use diodor_values::{Native, SetBindingOrder, Value};

use super::ir::VmProgram;
use super::value::{
    BitsetBoxCache, DEFAULT_VM_BUDGET, MAX_REFS, MAX_SET_ITERS, RegFile, RegVal, ScalarReg,
    VmScratch, VmShared,
};

mod compound;
mod dispatch;
mod iter_emit;
mod memo;
mod powerset;
mod powerset_mask;
mod scalar;
mod set_iter;
mod small_set;

/// Zero-copy state slot accessor supporting `ValueFrame` slices, lazy
/// `PackedRows::U8` stack views, and O(1) indexed borrowed delta overlays.
#[derive(Clone, Copy)]
pub(super) enum SlotView<'a> {
    Owned(&'a [Option<Value>]),
    Borrowed(&'a [Option<&'a Value>]),
}

impl<'a> SlotView<'a> {
    #[inline]
    pub(super) fn get(self, slot: usize) -> Option<&'a Value> {
        match self {
            Self::Owned(s) => s.get(slot)?.as_ref(),
            Self::Borrowed(s) => s.get(slot).copied().flatten(),
        }
    }

    /// Build an O(1) indexed borrowed slot view from `parent` overlaid with
    /// `updates` (last update wins) on the stack for `<= 64` slots with zero
    /// `Value::clone` and zero heap allocation.
    #[inline]
    pub(super) fn with_overlay<R>(
        parent: &[Option<Value>],
        updates: &[(usize, Value)],
        run: impl FnOnce(SlotView<'_>) -> R,
    ) -> R {
        if parent.len() <= 64 {
            let mut buf: [Option<&Value>; 64] = [None; 64];
            for (dst, src) in buf.iter_mut().zip(parent.iter()) {
                *dst = src.as_ref();
            }
            for (slot, val) in updates {
                if let Some(dst) = buf.get_mut(*slot) {
                    *dst = Some(val);
                }
            }
            return run(SlotView::Borrowed(&buf[..parent.len()]));
        }
        Self::with_overlay_large(parent, updates, run)
    }

    #[cold]
    fn with_overlay_large<R>(
        parent: &[Option<Value>],
        updates: &[(usize, Value)],
        run: impl FnOnce(SlotView<'_>) -> R,
    ) -> R {
        let mut buf: Vec<Option<&Value>> = parent.iter().map(Option::as_ref).collect();
        for (slot, val) in updates {
            if let Some(dst) = buf.get_mut(*slot) {
                *dst = Some(val);
            }
        }
        run(SlotView::Borrowed(&buf))
    }
}

enum SetIter<'a> {
    All {
        raw: &'a [Value],
        order: Option<std::sync::Arc<[usize]>>,
        pos: usize,
    },
    PairEdges {
        raw: &'a [Value],
        order: Option<std::sync::Arc<[usize]>>,
        pos: usize,
        end: usize,
        verts: &'a Value,
    },
    PairEdgesInline {
        raw: &'a [Value],
        indices: [u16; 16],
        len: u8,
        pos: u8,
        verts: &'a Value,
    },
    BucketInline {
        raw: &'a [Value],
        indices: [u16; 16],
        len: u8,
        pos: u8,
    },
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum StepOutcome {
    Return(u8),
    ActionOk,
    ActionFalse,
    Deopt,
}

struct ExecCtx<'a, 's, 'o, 'b> {
    prog: &'a VmProgram,
    scratch: &'s mut VmScratch,
    cur: SlotView<'a>,
    next: Option<SlotView<'a>>,
    refs: &'b mut [Option<&'a Value>],
    set_iters: &'b mut [Option<SetIter<'a>>],
    lazy_mask: u64,
    pc: usize,
    budget: u32,
    ret_stack: [u16; 8],
    ret_sp: u8,
    native: Native<'o>,
    updates: Option<&'s mut Vec<(usize, Value)>>,
    multi_ranges: Option<&'s mut Vec<(usize, usize)>>,
    yield_mark: usize,
    repeat: u32,
}

#[inline]
fn run_with_storage<'a, R>(
    prog: &'a VmProgram,
    bound_vals: &[&'a Value],
    run: impl FnOnce(&mut [Option<&'a Value>], &mut [Option<SetIter<'a>>]) -> R,
) -> R {
    let n_refs = usize::from(prog.num_refs).max(bound_vals.len());
    if n_refs <= 8 && prog.num_set_iters == 0 {
        let mut refs = [None; 8];
        for (slot, &val) in refs.iter_mut().zip(bound_vals.iter()) {
            *slot = Some(val);
        }
        return run(&mut refs, &mut []);
    }
    if n_refs <= 16 && prog.num_set_iters == 0 {
        let mut refs = [None; 16];
        for (slot, &val) in refs.iter_mut().zip(bound_vals.iter()) {
            *slot = Some(val);
        }
        return run(&mut refs, &mut []);
    }
    let mut refs = [None; MAX_REFS];
    for (slot, &val) in refs.iter_mut().zip(bound_vals.iter()) {
        *slot = Some(val);
    }
    let mut set_iters = [const { None }; MAX_SET_ITERS];
    run(&mut refs, &mut set_iters)
}

/// Execute a compiled expression/predicate program, returning `None` on deopt.
pub(super) fn run_program<'a>(
    prog: &'a VmProgram,
    scratch: &mut VmScratch,
    cur: SlotView<'a>,
    next: Option<SlotView<'a>>,
    native: Native<'_>,
) -> Option<RegVal> {
    run_program_with_params(prog, scratch, cur, next, &[], native)
}

/// Execute a compiled expression/predicate program with bound `RefSlot` parameters.
pub(super) fn run_program_with_params<'a>(
    prog: &'a VmProgram,
    scratch: &mut VmScratch,
    cur: SlotView<'a>,
    next: Option<SlotView<'a>>,
    bound_vals: &[&'a Value],
    native: Native<'_>,
) -> Option<RegVal> {
    scratch.update_cache.sync_text_order(native.text_order_id());
    scratch.prepare_iters(prog.num_iters);
    scratch.prepare_memo_tables(prog.num_memo_tables);
    run_with_storage(prog, bound_vals, |refs, set_iters| {
        let mut ctx = ExecCtx {
            prog,
            scratch,
            cur,
            next,
            refs,
            set_iters,
            lazy_mask: 0,
            pc: 0,
            budget: DEFAULT_VM_BUDGET,
            ret_stack: [0; 8],
            ret_sp: 0,
            native,
            updates: None,
            multi_ranges: None,
            yield_mark: 0,
            repeat: 1,
        };
        match ctx.run_loop() {
            StepOutcome::Return(src) => Some(ctx.scratch.regs.take_reg_val(src)),
            _ => None,
        }
    })
}

/// Execute a compiled direct or `ExistsDirect` action program starting at `start_pc`.
/// Returns `Some(0)` if disabled, `Some(k)` (`k >= 1`) for multiplicity `k`, or `None` on deopt.
pub(super) fn run_action_at<'a>(
    prog: &'a VmProgram,
    start_pc: usize,
    scratch: &mut VmScratch,
    cur: SlotView<'a>,
    bound_vals: &[&'a Value],
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
) -> Option<u32> {
    scratch.update_cache.sync_text_order(native.text_order_id());
    scratch.prepare_iters(prog.num_iters);
    scratch.prepare_memo_tables(prog.num_memo_tables);
    run_with_storage(prog, bound_vals, |refs, set_iters| {
        let mut ctx = ExecCtx {
            prog,
            scratch,
            cur,
            next: None,
            refs,
            set_iters,
            lazy_mask: 0,
            pc: start_pc,
            budget: DEFAULT_VM_BUDGET,
            ret_stack: [0; 8],
            ret_sp: 0,
            native,
            updates: Some(updates),
            multi_ranges: None,
            yield_mark: 0,
            repeat: 1,
        };
        match ctx.run_loop() {
            StepOutcome::ActionOk => Some(ctx.repeat),
            StepOutcome::ActionFalse => Some(0),
            _ => None,
        }
    })
}

/// Execute a compiled multi-candidate action program, populating `updates` and `ranges`.
/// Returns `Some(())` on exact completion (zero or more candidates), or `None` on deopt.
pub(super) fn run_multi_action<'a>(
    prog: &'a VmProgram,
    scratch: &mut VmScratch,
    cur: SlotView<'a>,
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
    ranges: &mut Vec<(usize, usize)>,
) -> Option<()> {
    scratch.update_cache.sync_text_order(native.text_order_id());
    scratch.prepare_iters(prog.num_iters);
    scratch.prepare_memo_tables(prog.num_memo_tables);
    run_with_storage(prog, &[], |refs, set_iters| {
        let mut ctx = ExecCtx {
            prog,
            scratch,
            cur,
            next: None,
            refs,
            set_iters,
            lazy_mask: 0,
            pc: 0,
            budget: DEFAULT_VM_BUDGET,
            ret_stack: [0; 8],
            ret_sp: 0,
            native,
            updates: Some(updates),
            multi_ranges: Some(ranges),
            yield_mark: 0,
            repeat: 1,
        };
        match ctx.run_loop() {
            StepOutcome::ActionOk | StepOutcome::ActionFalse => Some(()),
            _ => None,
        }
    })
}

/// Convert any [`RegVal`] into a concrete [`Value`].
#[inline]
pub(super) fn materialize_reg(
    reg: &RegVal,
    shared: &VmShared,
    cache: &mut BitsetBoxCache,
) -> Option<Value> {
    match reg {
        RegVal::Empty => None,
        RegVal::Int(n) => Some(Value::int(*n)),
        RegVal::Bool(b) => Some(Value::bool(*b)),
        RegVal::Atom(id) => shared.atoms.value(*id).cloned(),
        RegVal::Bitset64 { univ, bits } => cache.get_or_box(shared, *univ, *bits),
        RegVal::Boxed(v) => Some(v.clone()),
    }
}

/// Borrow `&Value` directly from `regs` (zero `Arc::clone` for `Boxed`/`Atom`),
/// or materialize into `tmp` for `Int`/`Bool`/`Bitset64`.
#[inline]
fn borrow_or_mat<'b>(
    regs: &'b RegFile,
    shared: &'b VmShared,
    cache: &mut BitsetBoxCache,
    reg: u8,
    tmp: &'b mut Option<Value>,
) -> Option<&'b Value> {
    match regs.get(reg) {
        ScalarReg::Boxed => regs.get_boxed(reg),
        ScalarReg::Atom(id) => shared.atoms.value(id),
        ScalarReg::Int(n) => Some(tmp.insert(Value::int(n))),
        ScalarReg::Bool(b) => Some(tmp.insert(Value::bool(b))),
        ScalarReg::Bitset64 { univ, bits } => {
            let v = cache.get_or_box(shared, univ, bits)?;
            Some(tmp.insert(v))
        }
        ScalarReg::Empty => None,
    }
}

#[inline]
fn fast_set_card(set: &Value, native: Native<'_>) -> Option<i32> {
    match native.set_binding_order(set).ok()? {
        SetBindingOrder::Identity(raw) => i32::try_from(raw.len()).ok(),
        SetBindingOrder::Indexed { order, .. } => i32::try_from(order.len()).ok(),
        SetBindingOrder::Interval { low, high } => {
            if high < low {
                Some(0)
            } else {
                i32::try_from(i64::from(high) - i64::from(low) + 1).ok()
            }
        }
    }
}

#[inline]
fn elem_comparable_shape(elem: &Value) -> Option<u8> {
    if let Some((s, _)) = scalar::fast_elem_hash(elem) {
        return Some(s);
    }
    if let Some(iraw) = elem.explicit_set_raw() {
        return small_set_comparable_shape(iraw).map(|s| 0x40 | s);
    }
    if let Some(t) = elem.as_tuple()
        && t.len() == 2
        && let (Some(r0), Some(r1)) = (t[0].explicit_set_raw(), t[1].explicit_set_raw())
        && let (Some(s0), Some(s1)) = (
            small_set_comparable_shape(r0),
            small_set_comparable_shape(r1),
        )
        && s0 == s1
    {
        return Some(0x80 | s0);
    }
    None
}

#[inline]
fn small_set_comparable_shape(raw: &[Value]) -> Option<u8> {
    if raw.len() > 8 {
        return None;
    }
    let mut shape = 0_u8;
    for elem in raw {
        let (s, _) = scalar::fast_elem_hash(elem)?;
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return None;
        }
    }
    // Note: empty sets (`shape == 0`) are comparable to any set of any shape,
    // so only tag nonempty sets with their element shape.
    (shape != 0).then_some(shape)
}

#[inline]
fn all_same_comparable_shape(raw: &[Value]) -> bool {
    let mut shape = 0_u8;
    for elem in raw {
        let Some(s) = elem_comparable_shape(elem) else {
            return false;
        };
        if shape == 0 {
            shape = s;
        } else if shape != s {
            return false;
        }
    }
    true
}

#[inline]
pub(super) fn unbox_value(val: &Value, shared: &VmShared) -> RegVal {
    if let Some(n) = val.as_int() {
        return RegVal::Int(n);
    }
    if let Some(b) = val.as_bool() {
        return RegVal::Bool(b);
    }
    if let Some(atom) = shared.atoms.lookup_value(val) {
        return RegVal::Atom(atom);
    }
    RegVal::Boxed(val.clone())
}
