//! Unboxed packed-ID direct action kernel for flattened `Direct` specs.
//!
//! When every action in `FlattenedProvider`'s unrolled `flat_next` is a single
//! deterministic action, this kernel executes transitions directly on frozen
//! `u8`/`u16` packed dictionary IDs without decoding parent `Value` frames:
//!
//! - **Decomposed mode** (conjunction of pure guards, `v' = rhs`, and `UNCHANGED`
//!   covering every state variable):
//!   Each guard and each assignment RHS is memoized independently over ONLY the
//!   state slots it reads. 0-slot items are constants; 1-slot items use direct
//!   flat tables indexed by `row[slot]` (zero hashing, 100% hit rate once the
//!   slot dictionary stabilizes); 2..=8-slot items use compact direct-mapped
//!   tables. If an assignment produces a brand-new `Value` not yet present in
//!   the frozen `SlotDict` (early BFS layers), that single write is attached as
//!   a raw write without aborting the parent.
//! - **Compiled mode** (e.g. actions with top-level `LET` bindings that compile
//!   to `CompiledNext::is_single_direct()`):
//!   Leading pure guards before the `LET` use direct 1-slot tables, and the
//!   whole action transition is memoized over its `read_slots` (`<= 8`),
//!   calling `action.single` lazily on cache misses.

mod ast;
mod build;
mod caches;
mod collect;
mod decompose;
mod emit;
mod eval;

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;

use diodor_eval::Parameter;
use diodor_eval::relation::CompiledNext;
use diodor_search::{FastNextSink, StateId};
use diodor_syntax::Expr;

use crate::packed::FramePacker;

use super::super::{Action, Result, State};
use super::FlattenedProvider;

pub(crate) use caches::PackedDirectTls;
use emit::{emit_exact_phase, emit_fp128_phase};
use eval::{ParentRow, RunEnv};

const MAX_PACKED_DIRECT_ACTIONS: usize = 256;
const MAX_READ_SLOTS: usize = 8;
const MAX_WRITE_SLOTS: usize = 6;
const MULTI_GUARD_SIZE: usize = 256;
const MULTI_GUARD_MASK: u64 = 255;
const MULTI_WRITE_SIZE: usize = 256;
const MULTI_WRITE_MASK: u64 = 255;
const TRANS_SET_COUNT: usize = 2048;
const TRANS_SET_MASK: u64 = 2047;
const PROJ_BLOCK_SETS: usize = 512;
const PROJ_BLOCK_MASK: u64 = 511;
const PROJ_BLOCK_ARENA_CAP: usize = 16_384;
const PROJ_BLOCK_SINGLE_MAX_ID: usize = 1024;
const DISABLED_LEN: u8 = u8::MAX - 1;
const EMPTY_LEN: u8 = u8::MAX;
const MAX_AST_DEPTH: usize = 16;

static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);

type GlobalOpEntry<'a> = (usize, &'a str, Vec<Parameter<'a>>, Expr<'a>);
type GlobalOpMap<'r, 'a> = HashMap<&'a str, (&'r [Parameter<'a>], &'r Expr<'a>)>;

pub(super) struct PackedDirectPlan<'r, 'a> {
    plan_id: u64,
    num_vars: usize,
    actions: Vec<PackedDirectAction<'r, 'a>>,
    guard_count: usize,
    guard_vms: Vec<Option<diodor_eval::vm::VmProgram>>,
    guard_index: Option<BitmaskGuardIndex>,
    proj_blocks: Option<ProjBlockPlan>,
    write_count: usize,
    write_vms: Vec<Option<diodor_eval::vm::VmProgram>>,
    compiled_count: usize,
    /// Single-slot pure state constraints: `(check_idx, slot)`.
    constraints: Vec<(usize, u8)>,
    /// Bitmask of slots that have at least one single-slot state constraint.
    constraint_slot_mask: u64,
}

#[derive(Clone, Eq, PartialEq)]
enum PlanExpr<'r, 'a> {
    Borrowed(&'r Expr<'a>),
    Owned(Box<Expr<'a>>),
}

impl<'a> PlanExpr<'_, 'a> {
    #[inline]
    fn as_expr(&self) -> &Expr<'a> {
        match self {
            Self::Borrowed(e) => e,
            Self::Owned(e) => e,
        }
    }
}

const SLOT_MASK_WORDS: usize = 4;
const MAX_WIDE_SLOT_MASK_ID: usize = 256;

struct IndexedSlotActions {
    slot: u8,
    /// `(action_idx, indices into action.guards)` in original guard order.
    actions: Vec<(u8, Vec<usize>)>,
}

enum BitmaskGuardIndex {
    Narrow {
        all_actions_mask: u64,
        slots: Vec<IndexedSlotActions>,
    },
    Wide {
        word_count: usize,
        all_actions_mask: [u64; SLOT_MASK_WORDS],
        slots: Vec<IndexedSlotActions>,
    },
}

impl BitmaskGuardIndex {
    #[inline]
    const fn slot_count(&self) -> usize {
        match self {
            Self::Narrow { slots, .. } | Self::Wide { slots, .. } => slots.len(),
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
enum GuardSpec {
    Const,
    Single(u8),
    Multi(Vec<u8>),
}

impl GuardSpec {
    /// The slots that are read.
    fn slots(&self) -> &[u8] {
        match self {
            Self::Const => &[],
            Self::Single(slot) => std::slice::from_ref(slot),
            Self::Multi(slots) => slots,
        }
    }
}

struct GuardItem<'r, 'a> {
    cache_idx: usize,
    spec: GuardSpec,
    expr: PlanExpr<'r, 'a>,
    /// TLC makes a successor for each witness. The expression is an action that
    /// leaves the variables unchanged, to count them.
    is_counted: bool,
}

enum WriteSpec {
    Const,
    Single(u8),
    Multi(Vec<u8>),
}

impl WriteSpec {
    /// The slots that are read.
    fn slots(&self) -> &[u8] {
        match self {
            Self::Const => &[],
            Self::Single(slot) => std::slice::from_ref(slot),
            Self::Multi(slots) => slots,
        }
    }
}

struct WriteItem<'r, 'a> {
    cache_idx: usize,
    target_slot: u8,
    spec: WriteSpec,
    expr: PlanExpr<'r, 'a>,
}

enum ActionBody<'r, 'a> {
    Decomposed {
        writes: Vec<WriteItem<'r, 'a>>,
    },
    Compiled {
        cache_idx: usize,
        read_slots: Vec<u8>,
        single: Box<CompiledNext<'r, 'a>>,
    },
    Fallback {
        compiled: Box<CompiledNext<'r, 'a>>,
    },
}

struct PackedDirectAction<'r, 'a> {
    ordinal: u32,
    guards: Vec<GuardItem<'r, 'a>>,
    /// Guard indices not covered by `BitmaskGuardIndex` (Const / Multi / post-Multi).
    remaining_guards: Vec<usize>,
    body: ActionBody<'r, 'a>,
}

struct ProjBlock {
    read_slots: Vec<u8>,
    read_mask: u64,
    action_indices: Vec<usize>,
}

struct ProjBlockPlan {
    blocks: Vec<ProjBlock>,
    uncached_narrow: u64,
    uncached_wide: [u64; SLOT_MASK_WORDS],
    has_uncached: bool,
}

impl<'r, 'a> PackedDirectPlan<'r, 'a> {
    pub(super) fn run<'m, 'p>(
        &self,
        provider: &FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>,
        packer_any: &dyn std::any::Any,
        parent_id: StateId,
        sink: &mut dyn FastNextSink<State, Action, String>,
    ) -> Option<Result<()>>
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        if diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::Check {
            return None;
        }
        let packer = packer_any.downcast_ref::<FramePacker>()?;
        let slot_mask_count = self
            .guard_index
            .as_ref()
            .map_or(0, BitmaskGuardIndex::slot_count);
        let proj_block_count = self.proj_blocks.as_ref().map_or(0, |p| p.blocks.len());
        crate::worker_caches::with(|caches| {
            let mut tls = caches.packed_direct_tls.borrow_mut();
            tls.reset_if_needed(
                self.plan_id,
                packer.id(),
                self.num_vars,
                (
                    self.guard_count,
                    slot_mask_count,
                    proj_block_count,
                    self.write_count,
                    self.compiled_count,
                    self.constraints.len(),
                ),
            );
            self.run_with_tls(provider, packer_any, packer, parent_id, &mut tls, sink)
        })
    }

    pub(super) fn run_slice<'m, 'p>(
        &self,
        provider: &FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>,
        packer_any: &dyn std::any::Any,
        range: std::ops::Range<usize>,
        on_parent: &mut diodor_search::PackedDirectSliceCallback<
            '_,
            State,
            Action,
            String,
            crate::provider::Diagnostic,
        >,
    ) -> bool
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        if diodor_eval::vm::vm_mode() == diodor_eval::vm::VmMode::Check {
            return false;
        }
        let Some(packer) = packer_any.downcast_ref::<FramePacker>() else {
            return false;
        };
        let slot_mask_count = self
            .guard_index
            .as_ref()
            .map_or(0, BitmaskGuardIndex::slot_count);
        let proj_block_count = self.proj_blocks.as_ref().map_or(0, |p| p.blocks.len());
        crate::worker_caches::with(|caches| {
            let mut tls = caches.packed_direct_tls.borrow_mut();
            tls.reset_if_needed(
                self.plan_id,
                packer.id(),
                self.num_vars,
                (
                    self.guard_count,
                    slot_mask_count,
                    proj_block_count,
                    self.write_count,
                    self.compiled_count,
                    self.constraints.len(),
                ),
            );
            for idx in range {
                let parent_id = StateId::from_index(idx);
                let mut runner = |sink: &mut dyn FastNextSink<State, Action, String>| {
                    self.run_with_tls(provider, packer_any, packer, parent_id, &mut tls, sink)
                };
                if !on_parent(parent_id, &mut runner) {
                    break;
                }
            }
        });
        true
    }

    #[inline]
    fn run_with_tls<'m, 'p>(
        &self,
        provider: &FlattenedProvider<'r, 'a, 'm, '_, 'p, '_, '_>,
        packer_any: &dyn std::any::Any,
        packer: &FramePacker,
        parent_id: StateId,
        tls: &mut PackedDirectTls,
        sink: &mut dyn FastNextSink<State, Action, String>,
    ) -> Option<Result<()>>
    where
        'm: 'a,
        'p: 'a,
        'a: 'r,
    {
        if tls.gave_up {
            return None;
        }
        let parent_row = if let Some(r) = packer.row_u8_slice(parent_id) {
            ParentRow::U8(r)
        } else {
            let r = packer.row_u16_slice(parent_id)?;
            ParentRow::U16(r)
        };
        if parent_row.len() != self.num_vars {
            return None;
        }
        let mut env = RunEnv {
            provider,
            packer_any,
            packer,
            parent_id,
            parent_row,
            decoded_parent: false,
        };
        if !self.collect_phase(&mut env, tls) {
            return None;
        }
        if sink.is_fingerprint_mode() {
            emit_fp128_phase(&mut env, tls, sink);
        } else {
            emit_exact_phase(&mut env, tls, sink);
        }
        Some(Ok(()))
    }
}
