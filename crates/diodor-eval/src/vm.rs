//! Safe-Rust typed register bytecode VM (`#![forbid(unsafe_code)]`) for pure
//! TLA+ guards, invariants, action properties, and direct next-state actions.
//!
//! Every VM execution returns `Option<T>` (`Some(v)` on exact completion,
//! `None` on deopt). The VM never formats diagnostics or emits effects; any
//! deopt replays the original AST in [`crate::Evaluator`] verbatim for 100%
//! TLC `v1.8.0` parity.

mod compile;
mod compile_compound;
mod exec;
pub(crate) mod ir;
mod peephole;
mod proj_cache;
pub(crate) mod value;
mod verdict_cache;

#[cfg(test)]
mod tests;

use std::sync::OnceLock;

use diodor_syntax::Expr;
use diodor_values::{Native, Value};

use crate::environment::{Environment, Scope};
use crate::relation::compiled::DirectOp;

pub use ir::{VmAction, VmExistsAction, VmMultiAction, VmProgram};
pub(crate) use proj_cache::ActionProjCache;
pub use proj_cache::{ActionPropProjection, MAX_PROJ_KEY_WORDS, ProjProbe, ProjVerdictToken};
pub use value::{RegVal, VmShared};
pub(crate) use verdict_cache::ActionVerdictCache;

use exec::{SlotView, run_action_at, run_multi_action, run_program, run_program_with_params};

/// Runtime mode controlled by the `DIODOR_VM` environment variable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VmMode {
    /// Normal VM execution with adaptive deopt circuit breaking.
    On,
    /// Disable VM compilation and execution completely (`DIODOR_VM=off`).
    Off,
    /// Differential check mode (`DIODOR_VM=check`): compare VM results against
    /// [`crate::Evaluator`] on every call.
    Check,
}

/// Return the cached VM execution mode from `DIODOR_VM` (`on` | `off` | `check`).
#[inline]
#[must_use]
pub fn vm_mode() -> VmMode {
    static MODE: OnceLock<VmMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DIODOR_VM").ok().as_deref() {
        Some("off" | "0" | "false") => VmMode::Off,
        Some("check") => VmMode::Check,
        _ => VmMode::On,
    })
}

/// Whether the VM is enabled (`VmMode::On` or `VmMode::Check`).
#[inline]
#[must_use]
pub fn vm_enabled() -> bool {
    vm_mode() != VmMode::Off
}

const MAX_MULTI_CACHE_SLOTS: usize = 4;
const MULTI_ADAPT_MIN_PROBES: u16 = 128;
const MULTI_ADAPT_WINDOW: u16 = 4096;
const MULTI_ADAPT_REPROBE_COOLDOWN: u32 = 65_536;

/// Per-`prog_id` sampled hit-rate gate state for `multi_action_cache`.
#[derive(Clone, Copy)]
pub(crate) struct MultiAdaptEntry {
    prog_id: u64,
    probes: u16,
    hits: u16,
    cooldown: u32,
}

impl MultiAdaptEntry {
    pub(crate) const EMPTY: Self = Self {
        prog_id: 0,
        probes: 0,
        hits: 0,
        cooldown: 0,
    };
}

pub(crate) type MultiCachedResult = (std::rc::Rc<[(usize, Value)]>, std::rc::Rc<[(usize, usize)]>);

pub(crate) struct MultiCacheEntry {
    prog_id: u64,
    key_hash: u64,
    arity: u8,
    slot_vals: [Value; MAX_MULTI_CACHE_SLOTS],
    result: Option<MultiCachedResult>,
}

/// Outcome of [`eval_multi_action_in`]: either a zero-clone cached replay slice
/// or fresh candidate deltas written into the caller's scratch buffers.
pub(crate) enum MultiEvalOutcome {
    Cached(Option<MultiCachedResult>),
    Fresh,
}

/// Compile a pure Boolean predicate into register bytecode.
#[must_use]
pub fn compile_predicate<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    allow_primed: bool,
) -> Option<VmProgram> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_expr_program(expr, environment, scope, native, allow_primed, true)
}

/// Compile a pure unprimed Boolean predicate parameterized by `param_names`
/// (bound to `RefSlot`s `0..param_names.len()` at execution time).
#[must_use]
pub fn compile_predicate_with_params<'ast, 'src>(
    expr: &'ast Expr<'src>,
    param_names: &[&'src str],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_predicate_with_params_program(expr, param_names, environment, scope, native)
}

/// Compile a pure value-returning expression into register bytecode.
#[must_use]
pub fn compile_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    allow_primed: bool,
) -> Option<VmProgram> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_expr_program(expr, environment, scope, native, allow_primed, false)
}

/// Compile a conjunction of pure unprimed Boolean expressions (with optional outer `LET` blocks)
/// into register bytecode.
pub(crate) fn compile_conjunction<'ast, 'src>(
    lets: &[&'ast [diodor_syntax::LocalDefinition<'src>]],
    exprs: &[&'ast Expr<'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    if !vm_enabled() || exprs.is_empty() {
        return None;
    }
    compile::compile_conjunction_program(lets, exprs, environment, scope, native)
}

/// Compile a deterministic straight-line `DirectOp` sequence into a [`VmAction`].
pub(crate) fn compile_direct_action<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmAction> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_direct_action_program(ops, environment, scope, native)
}

/// Compile an `ExistsDirect` body parameterized by `bound_names` into a [`VmExistsAction`].
pub(crate) fn compile_exists_action<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    bound_names: &[&'src str],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmExistsAction> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_exists_action_program(ops, bound_names, environment, scope, native)
}

/// Source of existential bounds for a [`VmMultiAction`].
#[derive(Clone, Copy)]
pub(crate) enum MultiBounds<'a, 'ast, 'src> {
    /// Pre-materialized static single-variable domain in exact binding order.
    Static {
        var: &'src str,
        values: &'a std::sync::Arc<[Value]>,
        body_global: bool,
    },
    /// Dynamic single-variable domain expression.
    Dynamic {
        var: &'src str,
        domain: &'ast Expr<'src>,
        body_global: bool,
    },
    /// One or more AST bounds evaluated in order.
    Ast(&'ast [diodor_syntax::Bound<'src>]),
}

/// Compile an existential or `LET`-prefixed multi-candidate action into a [`VmMultiAction`].
pub(crate) fn compile_multi_action<'ast, 'src>(
    lets: &[&'ast [diodor_syntax::LocalDefinition<'src>]],
    prefix_ops: &[DirectOp<'ast, 'src>],
    bounds: MultiBounds<'_, 'ast, 'src>,
    body_ops: &[DirectOp<'ast, 'src>],
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmMultiAction> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_multi_action_program(
        lets,
        prefix_ops,
        bounds,
        body_ops,
        None,
        (environment, scope, native),
    )
}

/// Structured multi-candidate action plan supporting `LET`, guards, `IF`,
/// and nested `\E` loops compiled into a single [`VmMultiAction`].
pub(crate) enum MultiPlan<'ast, 'src> {
    /// Deterministic straight-line body yielding one delta per pass.
    Direct(Vec<DirectOp<'ast, 'src>>),
    /// Straight-line body ending in primed membership `slot' \in domain`.
    DirectMember(Vec<DirectOp<'ast, 'src>>, (usize, &'ast Expr<'src>)),
    /// Deterministic prefix ops, a primed membership loop `slot' \in domain`,
    /// and deterministic suffix ops (which may read `slot'`), yielding one delta per element.
    MemberLoop {
        prefix_ops: Vec<DirectOp<'ast, 'src>>,
        slot: usize,
        domain: &'ast Expr<'src>,
        suffix_ops: Vec<DirectOp<'ast, 'src>>,
    },
    /// Optional `LET`s and prefix guards followed by bounded `\E` loops around `body`.
    Exists {
        lets: Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
        prefix_ops: Vec<DirectOp<'ast, 'src>>,
        bounds: &'ast [diodor_syntax::Bound<'src>],
        body: Box<Self>,
    },
    /// Optional `LET`s and prefix guards followed by `IF cond THEN then_plan ELSE else_plan`.
    If {
        lets: Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
        prefix_ops: Vec<DirectOp<'ast, 'src>>,
        cond: &'ast Expr<'src>,
        then_plan: Box<Self>,
        else_plan: Box<Self>,
    },
    /// Optional `LET`s and pure prefix guards followed by disjunction `b1 \/ b2 \/ ...`.
    Or {
        lets: Vec<&'ast [diodor_syntax::LocalDefinition<'src>]>,
        prefix_ops: Vec<DirectOp<'ast, 'src>>,
        branches: Vec<Self>,
    },
    /// Call-parameter alias binding `(param, arg)` into a global operator body.
    CallAlias {
        aliases: Vec<(&'src str, &'src str)>,
        body: Box<Self>,
    },
    /// Concrete value bindings `(param, value)` into a global operator body.
    BindValues {
        bindings: Vec<(&'src str, Value)>,
        body: Box<Self>,
    },
}

/// Compile a structured [`MultiPlan`] (supporting `IF` and nested `\E`) into a [`VmMultiAction`].
pub(crate) fn compile_multi_plan<'ast, 'src>(
    plan: &MultiPlan<'ast, 'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmMultiAction> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_multi_plan_program(plan, environment, scope, native)
}

/// Compile `ENABLED action` into a standalone Boolean [`VmProgram`].
pub(crate) fn compile_enabled_action<'ast, 'src>(
    action: &'ast Expr<'src>,
    environment: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    if !vm_enabled() {
        return None;
    }
    compile::compile_enabled_program(action, environment, scope, native)
}

#[inline]
fn with_vm_scratch<R>(
    caches: &crate::worker_caches::WorkerCaches,
    f: impl FnOnce(&mut value::VmScratch) -> R,
) -> R {
    if let Ok(mut scratch) = caches.vm_scratch.try_borrow_mut() {
        f(&mut scratch)
    } else {
        let mut scratch = caches.aux_vm_scratch.borrow_mut();
        f(&mut scratch)
    }
}

/// Execute `f` with an active per-parent memo epoch (reusable across edges of the
/// same parent state via `parent_epoch`) and a fresh per-target memo epoch for
/// cross-property action-property evaluation. Both epochs are deactivated on return
/// or unwind so standalone VM calls can never observe stale entries.
pub fn with_action_prop_memo_epochs<R>(parent_epoch: Option<u64>, f: impl FnOnce() -> R) -> R {
    struct EpochGuard;
    impl Drop for EpochGuard {
        fn drop(&mut self) {
            crate::worker_caches::with(|caches| {
                with_vm_scratch(caches, |scratch| {
                    scratch.parent_memo.end_epoch();
                    scratch.target_memo.end_epoch();
                });
            });
        }
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            if let Some(ep) = parent_epoch {
                scratch.parent_memo.resume_external_epoch(ep);
            } else {
                scratch.parent_memo.begin_epoch();
            }
            scratch.target_memo.begin_epoch();
        });
    });
    let _guard = EpochGuard;
    f()
}

/// Execute a compiled Boolean predicate against compact current (and optional
/// primed) state slots using a caller-borrowed [`value::VmScratch`].
#[inline]
#[must_use]
pub(crate) fn eval_bool_in(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: Option<&[Option<Value>]>,
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
) -> Option<bool> {
    eval_bool_view_in(
        prog,
        SlotView::Owned(cur_slots),
        next_slots.map(SlotView::Owned),
        native,
        mode,
        scratch,
    )
}

#[inline]
#[must_use]
fn eval_bool_view_in(
    prog: &VmProgram,
    cur: SlotView<'_>,
    next: Option<SlotView<'_>>,
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
) -> Option<bool> {
    if mode == VmMode::Off || (mode == VmMode::On && prog.breaker.is_disabled()) {
        return None;
    }
    let out = run_program(prog, scratch, cur, next, native).and_then(|val| match val {
        RegVal::Bool(b) => Some(b),
        RegVal::Boxed(v) => v.as_bool(),
        _ => None,
    });
    if mode == VmMode::On {
        prog.breaker.record(out.is_none());
    }
    out
}

/// Execute a compiled Boolean predicate against compact current (and optional
/// primed) state slots. Returns `None` on deopt.
#[inline]
#[must_use]
pub fn eval_bool(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: Option<&[Option<Value>]>,
    native: Native<'_>,
) -> Option<bool> {
    let mode = vm_mode();
    if mode == VmMode::Off || (mode == VmMode::On && prog.breaker.is_disabled()) {
        return None;
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            eval_bool_in(prog, cur_slots, next_slots, native, mode, scratch)
        })
    })
}

/// Execute a pure compiled action predicate against `(cur_slots, next_slots)`,
/// consulting a bounded worker-local verdict cache keyed by projected
/// `(cur_slots[read_mask], next_slots[primed_read_mask])`.
/// Never caches deopts/errors (`None`).
#[inline]
#[must_use]
pub fn eval_bool_action_prop(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: &[Option<Value>],
    native: Native<'_>,
) -> Option<bool> {
    eval_bool_action_prop_view(
        prog,
        SlotView::Owned(cur_slots),
        SlotView::Owned(next_slots),
        native,
    )
}

/// Execute a pure compiled action predicate directly against a borrowed
/// successor delta `(cur_slots, updates)` without cloning the target state
/// frame, reusing the same worker-local projected verdict cache.
/// Never caches deopts/errors (`None`).
#[inline]
#[must_use]
pub fn eval_bool_action_prop_overlay(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    updates: &[(usize, Value)],
    native: Native<'_>,
) -> Option<bool> {
    SlotView::with_overlay(cur_slots, updates, |next_view| {
        eval_bool_action_prop_view(prog, SlotView::Owned(cur_slots), next_view, native)
    })
}

/// Execute a pure compiled action predicate against a pre-indexed borrowed
/// successor slot slice `&[Option<&Value>]`, reusing the worker-local
/// projected verdict cache with zero `Value::clone`.
/// Never caches deopts/errors (`None`).
#[inline]
#[must_use]
pub fn eval_bool_action_prop_borrowed(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: &[Option<&Value>],
    native: Native<'_>,
) -> Option<bool> {
    eval_bool_action_prop_view(
        prog,
        SlotView::Owned(cur_slots),
        SlotView::Borrowed(next_slots),
        native,
    )
}

#[inline]
#[must_use]
fn eval_bool_action_prop_view(
    prog: &VmProgram,
    cur_slots: SlotView<'_>,
    next_slots: SlotView<'_>,
    native: Native<'_>,
) -> Option<bool> {
    let mode = vm_mode();
    if mode == VmMode::Off || (mode == VmMode::On && prog.breaker.is_disabled()) {
        return None;
    }
    let total = prog.read_mask.count_ones() + prog.primed_read_mask.count_ones();
    let has_loop = prog.num_iters > 0 || prog.num_set_iters > 0;
    let eligible = has_loop
        && prog.read_mask != u64::MAX
        && prog.primed_read_mask != u64::MAX
        && total > 0
        && usize::try_from(total).is_ok_and(|n| n <= verdict_cache::MAX_VERDICT_SLOTS);
    crate::worker_caches::with(|caches| {
        if eligible {
            return eval_bool_action_prop_cached_view(
                caches, prog, cur_slots, next_slots, native, mode,
            );
        }
        with_vm_scratch(caches, |scratch| {
            eval_bool_view_in(prog, cur_slots, Some(next_slots), native, mode, scratch)
        })
    })
}

fn eval_bool_action_prop_cached_view(
    caches: &crate::worker_caches::WorkerCaches,
    prog: &VmProgram,
    cur_slots: SlotView<'_>,
    next_slots: SlotView<'_>,
    native: Native<'_>,
    mode: VmMode,
) -> Option<bool> {
    let disabled = caches
        .action_verdict_cache
        .try_borrow()
        .is_ok_and(|c| c.is_disabled(prog.shared.id));
    if disabled {
        return with_vm_scratch(caches, |scratch| {
            eval_bool_view_in(prog, cur_slots, Some(next_slots), native, mode, scratch)
        });
    }
    let mut key_buf: [Option<&Value>; verdict_cache::MAX_VERDICT_SLOTS] =
        [None; verdict_cache::MAX_VERDICT_SLOTS];
    let Some((len, hash)) = verdict_cache::collect_projected_slots_view(
        prog.shared.id,
        prog.read_mask,
        prog.primed_read_mask,
        cur_slots,
        next_slots,
        &mut key_buf,
    ) else {
        return with_vm_scratch(caches, |scratch| {
            eval_bool_view_in(prog, cur_slots, Some(next_slots), native, mode, scratch)
        });
    };
    let key = &key_buf[..len];
    if let Ok(mut cache) = caches.action_verdict_cache.try_borrow_mut() {
        if let Some(verdict) = cache.lookup(prog.shared.id, hash, key) {
            cache.record_probe(prog.shared.id, true);
            return Some(verdict);
        }
        cache.record_probe(prog.shared.id, false);
    }
    let out = with_vm_scratch(caches, |scratch| {
        eval_bool_view_in(prog, cur_slots, Some(next_slots), native, mode, scratch)
    });
    if let Some(verdict) = out
        && let Ok(mut cache) = caches.action_verdict_cache.try_borrow_mut()
    {
        cache.store(prog.shared.id, hash, key, verdict);
    }
    out
}

/// Execute a compiled unprimed Boolean predicate parameterized by 1–2 bound
/// values against a lazy slot accessor.
#[inline]
#[must_use]
pub fn eval_bool_with_params_by<'a>(
    prog: &VmProgram,
    bound_vals: &[&Value],
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> Option<bool> {
    let mode = vm_mode();
    if mode != VmMode::On
        || prog.reads_primed
        || prog.read_mask == u64::MAX
        || prog.breaker.is_disabled()
    {
        return None;
    }
    let mut view: [Option<&Value>; 64] = [None; 64];
    let mut mask = prog.read_mask;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
        mask &= mask - 1;
        view[slot] = get(slot);
    }
    let out = crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            run_program_with_params(
                prog,
                scratch,
                SlotView::Borrowed(&view),
                None,
                bound_vals,
                native,
            )
            .and_then(|val| match val {
                RegVal::Bool(b) => Some(b),
                RegVal::Boxed(v) => v.as_bool(),
                _ => None,
            })
        })
    });
    prog.breaker.record(out.is_none());
    out
}

/// Execute a compiled unprimed Boolean predicate against a lazy slot accessor
/// (e.g., `PackedRows::U8` dictionary lookup or delta overlay), populating only
/// the slots set in `prog.read_mask` on the stack with zero `Value::clone()`.
#[inline]
#[must_use]
pub fn eval_bool_by<'a>(
    prog: &VmProgram,
    get: impl Fn(usize) -> Option<&'a Value>,
    native: Native<'_>,
) -> Option<bool> {
    let mode = vm_mode();
    if mode == VmMode::Off
        || prog.reads_primed
        || prog.read_mask == u64::MAX
        || (mode == VmMode::On && prog.breaker.is_disabled())
    {
        return None;
    }
    let mut view: [Option<&'a Value>; 64] = [None; 64];
    let mut mask = prog.read_mask;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
        mask &= mask - 1;
        view[slot] = get(slot);
    }
    let out = crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            run_program(prog, scratch, SlotView::Borrowed(&view), None, native).and_then(|val| {
                match val {
                    RegVal::Bool(b) => Some(b),
                    RegVal::Boxed(v) => v.as_bool(),
                    _ => None,
                }
            })
        })
    });
    if mode == VmMode::On {
        prog.breaker.record(out.is_none());
    }
    out
}

/// Execute a compiled value expression against compact state slots using a
/// caller-borrowed [`value::VmScratch`]. Returns `None` on deopt.
#[inline]
#[must_use]
pub(crate) fn eval_value_in(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: Option<&[Option<Value>]>,
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
) -> Option<Value> {
    eval_value_view_in(
        prog,
        SlotView::Owned(cur_slots),
        next_slots.map(SlotView::Owned),
        native,
        mode,
        scratch,
    )
}

#[must_use]
fn eval_value_view_in(
    prog: &VmProgram,
    cur: SlotView<'_>,
    next: Option<SlotView<'_>>,
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
) -> Option<Value> {
    if mode == VmMode::Off || (mode == VmMode::On && prog.breaker.is_disabled()) {
        return None;
    }
    let out = run_program(prog, scratch, cur, next, native)
        .and_then(|reg| exec::materialize_reg(&reg, &prog.shared, &mut scratch.bitset_cache));
    if mode == VmMode::On {
        prog.breaker.record(out.is_none());
    }
    out
}

/// Probe the worker-local state-projection memo & verdict cache for an action
/// property edge `(from_slots, next_slots)`.
#[inline]
#[must_use]
pub fn probe_action_prop_projection(
    proj: &ActionPropProjection,
    from_slots: &[Option<Value>],
    next_slots: &[Option<Value>],
    stutter_info: Option<(bool, u64)>,
    native: Native<'_>,
) -> ProjProbe {
    probe_action_prop_projection_view(
        proj,
        SlotView::Owned(from_slots),
        SlotView::Owned(next_slots),
        stutter_info,
        native,
    )
}

/// Probe the worker-local state-projection memo & verdict cache directly on a
/// borrowed successor delta `(from_slots, updates)` without cloning the target
/// state frame.
#[inline]
#[must_use]
pub fn probe_action_prop_projection_overlay(
    proj: &ActionPropProjection,
    from_slots: &[Option<Value>],
    updates: &[(usize, Value)],
    stutter_info: Option<(bool, u64)>,
    native: Native<'_>,
) -> ProjProbe {
    SlotView::with_overlay(from_slots, updates, |next_view| {
        probe_action_prop_projection_view(
            proj,
            SlotView::Owned(from_slots),
            next_view,
            stutter_info,
            native,
        )
    })
}

/// Probe the worker-local state-projection memo & verdict cache against a
/// pre-indexed borrowed successor slot slice `&[Option<&Value>]`.
#[inline]
#[must_use]
pub fn probe_action_prop_projection_borrowed(
    proj: &ActionPropProjection,
    from_slots: &[Option<Value>],
    next_slots: &[Option<&Value>],
    stutter_info: Option<(bool, u64)>,
    native: Native<'_>,
) -> ProjProbe {
    probe_action_prop_projection_view(
        proj,
        SlotView::Owned(from_slots),
        SlotView::Borrowed(next_slots),
        stutter_info,
        native,
    )
}

#[inline]
fn probe_action_prop_projection_view(
    proj: &ActionPropProjection,
    from_slots: SlotView<'_>,
    next_slots: SlotView<'_>,
    stutter_info: Option<(bool, u64)>,
    native: Native<'_>,
) -> ProjProbe {
    let mode = vm_mode();
    if mode == VmMode::Off {
        return ProjProbe::Bypass;
    }
    crate::worker_caches::with(|caches| {
        let Ok(mut proj_cache) = caches.action_proj_cache.try_borrow_mut() else {
            return ProjProbe::Bypass;
        };
        with_vm_scratch(caches, |scratch| {
            proj_cache.probe(
                proj,
                (from_slots, next_slots),
                stutter_info,
                (native, mode),
                scratch,
            )
        })
    })
}

/// Store an error-free, effect-free action-property verdict into the
/// worker-local projection verdict cache.
#[inline]
pub fn store_action_prop_projection(token: ProjVerdictToken, verdict: bool) {
    crate::worker_caches::with(|caches| {
        if let Ok(mut proj_cache) = caches.action_proj_cache.try_borrow_mut() {
            proj_cache.store_verdict(token, verdict);
        }
    });
}

/// Execute a compiled value expression against compact state slots.
/// Returns `None` on deopt.
#[inline]
#[must_use]
pub fn eval_value(
    prog: &VmProgram,
    cur_slots: &[Option<Value>],
    next_slots: Option<&[Option<Value>]>,
    native: Native<'_>,
) -> Option<Value> {
    let mode = vm_mode();
    if mode == VmMode::Off || (mode == VmMode::On && prog.breaker.is_disabled()) {
        return None;
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            eval_value_in(prog, cur_slots, next_slots, native, mode, scratch)
        })
    })
}

/// Execute a compiled straight-line [`VmAction`], populating `updates` on `Some(k)` (`k >= 1`).
/// Returns `Some(0)` if disabled, `Some(k)` for witness multiplicity `k`, or `None` on deopt
/// (clearing `updates` whenever not enabled).
#[inline]
#[must_use]
pub fn eval_direct_action(
    action: &VmAction,
    cur_slots: &[Option<Value>],
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
) -> Option<u32> {
    eval_direct_action_at(action, cur_slots, false, native, updates)
}

/// Execute a compiled straight-line [`VmAction`] using a caller-borrowed [`value::VmScratch`].
#[inline]
#[must_use]
pub(crate) fn eval_direct_action_in(
    action: &VmAction,
    cur_slots: &[Option<Value>],
    skip_first_guard: bool,
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
    updates: &mut Vec<(usize, Value)>,
) -> Option<u32> {
    if mode == VmMode::Off || (mode == VmMode::On && action.program.breaker.is_disabled()) {
        return None;
    }
    let start_pc = if skip_first_guard && mode == VmMode::On {
        usize::from(action.post_guard_pc)
    } else {
        0
    };
    updates.clear();
    let out = run_action_at(
        &action.program,
        start_pc,
        scratch,
        SlotView::Owned(cur_slots),
        &[],
        native,
        updates,
    );
    if !matches!(out, Some(k) if k > 0) {
        updates.clear();
    }
    if mode == VmMode::On {
        action.program.breaker.record(out.is_none());
    }
    out
}

/// Execute a compiled straight-line [`VmAction`], optionally skipping the leading
/// `fast_first_guard` bytecode when the caller already proved it `true` in `VmMode::On`.
#[inline]
#[must_use]
pub(crate) fn eval_direct_action_at(
    action: &VmAction,
    cur_slots: &[Option<Value>],
    skip_first_guard: bool,
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
) -> Option<u32> {
    let mode = vm_mode();
    if mode == VmMode::Off || (mode == VmMode::On && action.program.breaker.is_disabled()) {
        return None;
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            eval_direct_action_in(
                action,
                cur_slots,
                skip_first_guard,
                native,
                mode,
                scratch,
                updates,
            )
        })
    })
}

/// Execute a compiled [`VmExistsAction`] using a caller-borrowed [`value::VmScratch`].
#[inline]
#[must_use]
pub(crate) fn eval_exists_action_in(
    action: &VmExistsAction,
    cur_slots: &[Option<Value>],
    bound_vals: &[&Value],
    native: Native<'_>,
    mode: VmMode,
    scratch: &mut value::VmScratch,
    updates: &mut Vec<(usize, Value)>,
) -> Option<bool> {
    if mode == VmMode::Off
        || bound_vals.len() != usize::from(action.arity)
        || (mode == VmMode::On && action.program.breaker.is_disabled())
    {
        return None;
    }
    updates.clear();
    let out = run_action_at(
        &action.program,
        0,
        scratch,
        SlotView::Owned(cur_slots),
        bound_vals,
        native,
        updates,
    );
    if !matches!(out, Some(k) if k > 0) {
        updates.clear();
    }
    if mode == VmMode::On {
        action.program.breaker.record(out.is_none());
    }
    out.map(|k| k > 0)
}

/// Execute a compiled [`VmExistsAction`] with borrowed bound parameter values.
/// On `None` (deopt), `updates` is cleared so callers fall back cleanly.
#[inline]
#[must_use]
pub fn eval_exists_action(
    action: &VmExistsAction,
    cur_slots: &[Option<Value>],
    bound_vals: &[&Value],
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
) -> Option<bool> {
    let mode = vm_mode();
    if mode == VmMode::Off
        || bound_vals.len() != usize::from(action.arity)
        || (mode == VmMode::On && action.program.breaker.is_disabled())
    {
        return None;
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            eval_exists_action_in(
                action, cur_slots, bound_vals, native, mode, scratch, updates,
            )
        })
    })
}

pub(crate) type MultiOutMut<'a> = (&'a mut Vec<(usize, Value)>, &'a mut Vec<(usize, usize)>);

struct MultiCacheKey<'a> {
    prog_id: u64,
    key_hash: u64,
    arity: u8,
    vals: [Option<&'a Value>; MAX_MULTI_CACHE_SLOTS],
}

#[inline]
fn build_multi_cache_key<'a>(
    action: &VmMultiAction,
    cur_slots: &'a [Option<Value>],
    mode: VmMode,
    caches: &crate::worker_caches::WorkerCaches,
) -> Option<MultiCacheKey<'a>> {
    if mode != VmMode::On || action.program.reads_primed {
        return None;
    }
    let mut mask = action.program.read_mask;
    if mask == 0 || mask == u64::MAX {
        return None;
    }
    let count = usize::try_from(mask.count_ones()).ok()?;
    if count > MAX_MULTI_CACHE_SLOTS {
        return None;
    }
    let prog_id = action.program.shared.id;
    if !should_use_multi_cache_in(caches, prog_id) {
        return None;
    }
    let mut h = prog_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut vals = [None; MAX_MULTI_CACHE_SLOTS];
    let mut i = 0_usize;
    while mask != 0 {
        let slot = usize::try_from(mask.trailing_zeros()).ok()?;
        mask &= mask - 1;
        let val = cur_slots.get(slot)?.as_ref()?;
        h = (h.rotate_left(5) ^ diodor_values::fast_hash_value(val))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
        vals[i] = Some(val);
        i += 1;
    }
    Some(MultiCacheKey {
        prog_id,
        key_hash: h ^ (h >> 32),
        arity: u8::try_from(count).ok()?,
        vals,
    })
}

#[inline]
fn should_use_multi_cache_in(caches: &crate::worker_caches::WorkerCaches, prog_id: u64) -> bool {
    let idx =
        usize::try_from(prog_id).unwrap_or(0) & (crate::relation::direct_cache::ADAPT_SIZE - 1);
    let entry = caches.adapt_multi.borrow()[idx];
    if entry.prog_id != prog_id || entry.cooldown == 0 {
        return true;
    }
    caches.adapt_multi.borrow_mut()[idx].cooldown -= 1;
    false
}

/// Record a `multi_action_cache` probe outcome and return whether stores remain enabled.
#[inline]
fn record_multi_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    prog_id: u64,
    arity: u8,
    hit: bool,
) -> bool {
    let idx =
        usize::try_from(prog_id).unwrap_or(0) & (crate::relation::direct_cache::ADAPT_SIZE - 1);
    let mut table = caches.adapt_multi.borrow_mut();
    let entry = &mut table[idx];
    if entry.prog_id != prog_id {
        *entry = MultiAdaptEntry {
            prog_id,
            probes: 1,
            hits: u16::from(hit),
            cooldown: 0,
        };
        return true;
    }
    entry.probes += 1;
    entry.hits += u16::from(hit);
    let ratio_mul = if arity >= 2 { 3_u16 } else { 4_u16 };
    if entry.probes >= MULTI_ADAPT_MIN_PROBES && entry.hits.saturating_mul(ratio_mul) < entry.probes
    {
        entry.probes = 0;
        entry.hits = 0;
        entry.cooldown = MULTI_ADAPT_REPROBE_COOLDOWN;
        return false;
    }
    if entry.probes >= MULTI_ADAPT_WINDOW {
        entry.probes >>= 1;
        entry.hits >>= 1;
    }
    true
}

/// Execute a compiled [`VmMultiAction`] using caller-borrowed caches and scratch.
#[inline]
#[must_use]
pub(crate) fn eval_multi_action_in(
    action: &VmMultiAction,
    cur_slots: &[Option<Value>],
    native: Native<'_>,
    mode: VmMode,
    caches: &crate::worker_caches::WorkerCaches,
    scratch: &mut value::VmScratch,
    (updates, ranges): MultiOutMut<'_>,
) -> Option<MultiEvalOutcome> {
    if mode == VmMode::Off || (mode == VmMode::On && action.program.breaker.is_disabled()) {
        return None;
    }
    let cache_key = build_multi_cache_key(action, cur_slots, mode, caches);
    let store_enabled = if let Some(key) = &cache_key {
        if let Some(hit) = lookup_multi_cache_in(caches, key) {
            record_multi_cache_in(caches, key.prog_id, key.arity, true);
            return Some(hit);
        }
        record_multi_cache_in(caches, key.prog_id, key.arity, false)
    } else {
        false
    };
    updates.clear();
    ranges.clear();
    let out = run_multi_action(
        &action.program,
        scratch,
        SlotView::Owned(cur_slots),
        native,
        updates,
        ranges,
    );
    if out.is_none() {
        updates.clear();
        ranges.clear();
    } else if store_enabled && let Some(key) = &cache_key {
        store_multi_cache_in(caches, key, updates, ranges);
    }
    if mode == VmMode::On {
        action.program.breaker.record(out.is_none());
    }
    out.map(|()| MultiEvalOutcome::Fresh)
}

/// Execute a compiled [`VmMultiAction`], populating `updates` and `ranges` with zero or more
/// candidate delta slices in exact binding order. On `None` (deopt), both buffers are cleared.
#[inline]
#[must_use]
pub fn eval_multi_action(
    action: &VmMultiAction,
    cur_slots: &[Option<Value>],
    native: Native<'_>,
    updates: &mut Vec<(usize, Value)>,
    ranges: &mut Vec<(usize, usize)>,
) -> Option<()> {
    let mode = vm_mode();
    if mode == VmMode::Off || (mode == VmMode::On && action.program.breaker.is_disabled()) {
        return None;
    }
    crate::worker_caches::with(|caches| {
        with_vm_scratch(caches, |scratch| {
            let outcome = eval_multi_action_in(
                action,
                cur_slots,
                native,
                mode,
                caches,
                scratch,
                (updates, ranges),
            )?;
            if let MultiEvalOutcome::Cached(cached) = outcome {
                updates.clear();
                ranges.clear();
                if let Some((u, r)) = cached {
                    updates.extend(u.iter().cloned());
                    ranges.extend_from_slice(&r);
                }
            }
            Some(())
        })
    })
}

fn lookup_multi_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    key: &MultiCacheKey<'_>,
) -> Option<MultiEvalOutcome> {
    let table = caches.multi_action_cache.borrow();
    let entry = table.get(key.key_hash)?;
    if entry.prog_id != key.prog_id || entry.key_hash != key.key_hash || entry.arity != key.arity {
        return None;
    }
    for i in 0..usize::from(key.arity) {
        let cur = key.vals[i]?;
        let stored = &entry.slot_vals[i];
        if !stored.ptr_eq(cur) && !stored.same_representation(cur) {
            return None;
        }
    }
    Some(MultiEvalOutcome::Cached(entry.result.as_ref().map(
        |(u, r)| (std::rc::Rc::clone(u), std::rc::Rc::clone(r)),
    )))
}

fn store_multi_cache_in(
    caches: &crate::worker_caches::WorkerCaches,
    key: &MultiCacheKey<'_>,
    updates: &[(usize, Value)],
    ranges: &[(usize, usize)],
) {
    let result = if ranges.is_empty() {
        None
    } else {
        Some((std::rc::Rc::from(updates), std::rc::Rc::from(ranges)))
    };
    let mut slot_vals = std::array::from_fn(|_| Value::bool(false));
    for i in 0..usize::from(key.arity) {
        if let Some(v) = key.vals[i] {
            slot_vals[i] = v.clone();
        }
    }
    let entry = MultiCacheEntry {
        prog_id: key.prog_id,
        key_hash: key.key_hash,
        arity: key.arity,
        slot_vals,
        result,
    };
    caches
        .multi_action_cache
        .borrow_mut()
        .insert(key.key_hash, entry, |e| e.key_hash);
}

/// Assert differential check parity for Boolean VM outcomes in `DIODOR_VM=check` mode.
///
/// # Panics
///
/// Panics if `vm != reference`.
#[inline]
pub fn check_parity_bool(label: &str, vm: bool, reference: bool) {
    assert_eq!(vm, reference, "DIODOR_VM=check Boolean mismatch in {label}");
}

/// Assert that a solver-prefix rejection produced zero candidates in `DIODOR_VM=check` mode.
///
/// # Panics
///
/// Panics if `count != 0`.
#[inline]
pub fn check_parity_zero_candidates(label: &str, count: usize) {
    assert_eq!(
        count, 0,
        "DIODOR_VM=check solver prefix rejected an action that emitted {count} candidate(s) in {label}"
    );
}

/// Assert differential check parity for multi-candidate VM actions (or repeated
/// `ExistsCount` actions) against reference states in `DIODOR_VM=check` mode.
///
/// # Panics
///
/// Panics if candidate count or any slot value differs.
pub fn check_parity_multi_states(
    label: &str,
    vm_states: &[Vec<Option<Value>>],
    ref_states: &[Vec<Option<Value>>],
) {
    assert_eq!(
        vm_states.len(),
        ref_states.len(),
        "DIODOR_VM=check candidate count mismatch in {label}: vm={} ref={}",
        vm_states.len(),
        ref_states.len(),
    );
    for (idx, (vs, rs)) in vm_states.iter().zip(ref_states.iter()).enumerate() {
        assert_eq!(
            vs.len(),
            rs.len(),
            "DIODOR_VM=check slot len mismatch at #{idx} in {label}"
        );
        for (slot, (v, r)) in vs.iter().zip(rs.iter()).enumerate() {
            assert_eq!(
                v.is_some(),
                r.is_some(),
                "DIODOR_VM=check presence mismatch at #{idx} slot {slot} in {label}"
            );
            if let (Some(a), Some(b)) = (v, r) {
                assert!(
                    diodor_values::equal_value(a, b),
                    "DIODOR_VM=check value mismatch at #{idx} slot {slot} in {label}: vm={a:?} ref={b:?}"
                );
            }
        }
    }
}

/// Assert differential check parity for direct action outcomes and updates
/// in `DIODOR_VM=check` mode.
///
/// # Panics
///
/// Panics if `vm_passed != ref_passed` or any emitted `(slot, value)` update differs.
pub fn check_parity_updates(
    label: &str,
    vm_passed: bool,
    vm_updates: &[(usize, Value)],
    ref_passed: bool,
    ref_updates: &[(usize, Value)],
) {
    assert_eq!(
        vm_passed, ref_passed,
        "DIODOR_VM=check action outcome mismatch in {label}"
    );
    if vm_passed {
        assert_eq!(
            vm_updates.len(),
            ref_updates.len(),
            "DIODOR_VM=check update count mismatch in {label}"
        );
        for ((s1, v1), (s2, v2)) in vm_updates.iter().zip(ref_updates.iter()) {
            assert_eq!(s1, s2, "DIODOR_VM=check update slot mismatch in {label}");
            assert!(
                diodor_values::equal_value(v1, v2),
                "DIODOR_VM=check update value mismatch in {label}: vm={v1:?} ref={v2:?}"
            );
        }
    }
}
