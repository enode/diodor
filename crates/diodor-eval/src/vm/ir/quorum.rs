//! Quorum-record-cover descriptor types, validation, and the per-program deopt circuit breaker.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::super::value::{Reg, UnivId};
use super::Bounds;

/// Per-program circuit breaker disabling pathological programs with high deopt rates.
#[derive(Debug, Default)]
pub struct DeoptCircuitBreaker {
    runs: AtomicU32,
    deopts: AtomicU32,
    disabled: AtomicBool,
}

impl DeoptCircuitBreaker {
    /// Whether this program has been disabled due to frequent deopts.
    #[inline]
    #[must_use]
    pub fn is_disabled(&self) -> bool {
        self.disabled.load(Ordering::Relaxed)
    }

    /// Record one execution outcome, disabling the program if deopts exceed 1/16 after 1024 runs.
    #[inline]
    pub fn record(&self, deopted: bool) {
        if !deopted {
            if self.runs.load(Ordering::Relaxed) >= 2048 {
                return;
            }
            self.runs.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let runs = self.runs.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let deopts = self.deopts.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if (runs >= 1024 && deopts.saturating_mul(16) > runs) || deopts >= 256 {
            self.disabled.store(true, Ordering::Relaxed);
        }
    }
}

/// One field binding in a [`QuorumRecordCoverSpec`] record template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuorumFieldArg {
    /// Interned constant atom in `VmShared::atoms`.
    Atom(u32),
    /// Compile-time integer constant.
    Int(i32),
    /// Compile-time Boolean constant.
    Bool(bool),
    /// Dynamic register value.
    Reg(Reg),
    /// Bound to the inner `\A ac \in MS` member variable.
    Member,
    /// Bound to the optional outer `\E b \in B` variable.
    Outer,
}

/// Descriptor for `\E [b \in B,] MS \in F : \A ac \in MS : [f1 |-> a1, ...] \in set`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuorumRecordCoverSpec {
    /// Record layout index in `VmShared::record_layouts`.
    pub layout: u16,
    /// Number of record fields (`1..=8`).
    pub len: u8,
    /// Field slot bound to `Member` (`ac \in MS`).
    pub member_field: u8,
    /// Universe of `Member` elements.
    pub member_univ: UnivId,
    /// Common scalar kind tag (`1..=4`) of every element appearing in `quorums`.
    pub member_kind: u8,
    /// Optional outer `\E b \in B`: `(field_idx, univ, valid_mask, elem_kind)`.
    pub outer: Option<(u8, UnivId, u64, u8)>,
    /// Non-empty quorum bitmasks over `member_univ`.
    pub quorums: Box<[u64]>,
    /// Per-field arguments in layout order (`args[..len]`).
    pub args: [QuorumFieldArg; 8],
    /// `Native::text_order_id()` active when `quorums` and `outer` were folded.
    pub compile_text_order_id: u64,
}

pub(super) fn validate_quorum_cover_spec(spec: &QuorumRecordCoverSpec, b: &Bounds<'_>) -> bool {
    let len = usize::from(spec.len);
    if !(1..=8).contains(&len)
        || usize::from(spec.member_field) >= len
        || !b.u(spec.member_univ)
        || !(1..=4).contains(&spec.member_kind)
        || spec.quorums.is_empty()
        || spec.quorums.contains(&0)
        || b.prog
            .shared
            .record_layouts
            .get(usize::from(spec.layout))
            .is_none_or(|ly| ly.len() != len)
    {
        return false;
    }
    if let Some((of, ou, mask, ok)) = spec.outer
        && (usize::from(of) >= len
            || of == spec.member_field
            || !b.u(ou)
            || mask == 0
            || !(1..=4).contains(&ok))
    {
        return false;
    }
    spec.args[..len]
        .iter()
        .enumerate()
        .all(|(i, arg)| match *arg {
            QuorumFieldArg::Atom(a) => b.prog.shared.atoms.get(a).is_some(),
            QuorumFieldArg::Int(_) | QuorumFieldArg::Bool(_) => true,
            QuorumFieldArg::Reg(r) => b.r(r),
            QuorumFieldArg::Member => i == usize::from(spec.member_field),
            QuorumFieldArg::Outer => spec.outer.is_some_and(|(of, ..)| i == usize::from(of)),
        })
}
