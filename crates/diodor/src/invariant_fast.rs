//! Fast compiled invariant predicates for pure state-slot checks.
//!
//! Each compiled check returns `true` ONLY when it proves the invariant holds
//! with exact TLC semantics and no side effects. Any `false` result (whether
//! a genuine violation or a runtime type/domain mismatch) falls back to the
//! general `Evaluator` so error reporting and counterexamples keep 100% TLC
//! parity.

mod compile;
mod const_set;
mod dag;
mod eval;
mod incremental;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use diodor_values::{Kind, Value};

pub(crate) use compile::{compile_fast_inv_check, compile_fast_inv_check_in_env};
pub(crate) use incremental::IncrementalVmCheck;

/// Constant domain specification for fast function-set membership checks.
#[derive(Debug)]
pub(crate) enum ConstFuncDomain {
    Bool,
    IntRange { lo: i32, hi: i32 },
    Finite(Vec<Value>),
}

/// Constant set specification for fast record-set and function-set checks.
#[derive(Debug)]
pub(crate) enum ConstSetSpec {
    Bool,
    IntRange {
        lo: i32,
        hi: i32,
    },
    Finite(Vec<Value>),
    ScalarUnion {
        kind: Kind,
        left: Box<Self>,
        right: Box<Self>,
    },
    RecordSet(Vec<(Arc<str>, Self)>),
    RecordSetUnion(Vec<Vec<(Arc<str>, Self)>>),
    FuncSet {
        domain: ConstFuncDomain,
        range: Box<Self>,
    },
    Subset(Box<Self>),
    Seq(Box<Self>),
    CartesianProduct(Vec<Self>),
    GeneralUnion {
        left: Box<Self>,
        right: Box<Self>,
    },
}

/// Precompiled fast-path invariant check.
#[derive(Debug)]
pub(crate) enum FastInvCheck {
    /// `slots[left] <= slots[right]` (integers).
    SlotIntLeSlot { left: usize, right: usize },
    /// `slots[slot] <= hi` (integers).
    SlotIntLeConst { slot: usize, hi: i32 },
    /// `Len(slots[slot]) <= max_len` (tuples/sequences).
    SlotSeqLenLeConst { slot: usize, max_len: usize },
    /// `slots[left] = slots[right]`.
    SlotEqSlot { left: usize, right: usize },
    /// `slots[slot] = value` (also sound as a sufficient short-circuit for `slots[slot] = value \/ ...`).
    SlotEqConst { slot: usize, value: Value },
    /// `slots[slot].field = value`.
    SlotFieldEqConst {
        slot: usize,
        field: Arc<str>,
        value: Value,
    },
    /// `slots[slot] \in BOOLEAN`.
    SlotIsBool { slot: usize },
    /// `elem \notin slots[slot]`.
    ConstNotInSlot { slot: usize, elem: Value },
    /// `slots[slot] \in lo..hi`.
    SlotInIntRange { slot: usize, lo: i32, hi: i32 },
    /// `slots[slot] \in elems` (small finite constant set).
    SlotInConstSet { slot: usize, elems: Vec<Value> },
    /// `slots[slot] \subseteq elems` (small finite constant set).
    SlotSubsetConstSet { slot: usize, elems: Vec<Value> },
    /// `slots[slot] \in [f1 : S1, ...]` (constant record set).
    SlotInRecordSet {
        slot: usize,
        fields: Vec<(Arc<str>, ConstSetSpec)>,
    },
    /// `slots[slot] \subseteq [f1 : S1, ...]` (constant record set).
    SlotSubsetRecordSet {
        slot: usize,
        fields: Vec<(Arc<str>, ConstSetSpec)>,
    },
    /// `slots[slot] \in [f1 : S1, ...] \cup [g1 : T1, ...]`.
    SlotInRecordSetUnion {
        slot: usize,
        variants: Vec<Vec<(Arc<str>, ConstSetSpec)>>,
    },
    /// `slots[slot] \subseteq [f1 : S1, ...] \cup [g1 : T1, ...]`.
    SlotSubsetRecordSetUnion {
        slot: usize,
        variants: Vec<Vec<(Arc<str>, ConstSetSpec)>>,
    },
    /// `slots[slot] \in spec` (e.g. `CartesianProduct` or `GeneralUnion`).
    SlotInConstSpec { slot: usize, spec: ConstSetSpec },
    /// `slots[slot] \subseteq spec` (e.g. `CartesianProduct` or `GeneralUnion`).
    SlotSubsetConstSpec { slot: usize, spec: ConstSetSpec },
    /// `slots[slot] \in [D -> R]` (constant function set).
    SlotInFuncSet {
        slot: usize,
        domain: ConstFuncDomain,
        range: ConstSetSpec,
    },
    /// `slots[slot] \subseteq [D -> R]` (constant function set).
    SlotSubsetFuncSet {
        slot: usize,
        domain: ConstFuncDomain,
        range: ConstSetSpec,
    },
    /// `{e \in slots[domain_slot] : slots[fn_slot][e] <= slots[bound_slot]} \subseteq slots[target_slot]`.
    SetFilterLeSubset {
        domain_slot: usize,
        fn_slot: usize,
        bound_slot: usize,
        target_slot: usize,
    },
    /// `{e \in domain : slots[fn_le_slot][e] <= slots[bound_slot] /\ slots[fn_ne_slot][e] # ne_val} \subseteq slots[target_slot]`.
    ConstSetFilterLeNeSubset(Box<ConstSetFilterLeNeSpec>),
    /// `\A x \in domain : slots[slot][x] <= bound` (integer bound over a constant finite domain).
    ForAllFuncLeConst {
        slot: usize,
        domain: Vec<Value>,
        bound: i32,
    },
    /// `\A x \in domain : Len(slots[slot][x]) <= bound`.
    ForAllFuncLenLeConst(Box<ForAllFuncLenLeSpec>),
    /// `\A x \in domain : slots[slot][x] \in lo..hi` (or `Nat` as `0..=i32::MAX`).
    ForAllFuncInIntRange(Box<ForAllFuncInIntRangeSpec>),
    /// `\A a, b \in domain : ~(slots[slot][a] = val_a /\ slots[slot][b] = val_b)`.
    ForAllPairNotBothEqConst(Box<ForAllPairNotBothEqSpec>),
    /// Flattened equivalent of [`Self::ForAllPairNotBothEqConst`]: no two
    /// sub-slots in `slots` simultaneously equal `val_a` and `val_b`.
    SlotsNotBothEqConst(Box<SlotsNotBothEqSpec>),
    /// `\A p, q \in domain : Len(slots[slot][p][q]) <= bound`.
    ForAllNestedFuncLenLeConst(Box<ForAllNestedFuncLenLeSpec>),
    /// `\A p, q \in slots[slot] : p = q` (set cardinality <= 1).
    SlotSetCardLeOne { slot: usize },
    /// `\A x, y \in slots[slot] : (x.key_field = y.key_field) => (x.val_field = y.val_field)`.
    ForAllSetPairFieldImpliesFieldEq(Box<ForAllSetPairFieldSpec>),
    /// `\A e \in slots[edge_slot] : e = <<e[1], e[2]>> /\ {e[1], e[2]} \subseteq slots[vertex_slot]`.
    ForAllPairTupleInSlot {
        edge_slot: usize,
        vertex_slot: usize,
    },
    /// `~(\E i, j \in domain : i # j /\ eq_slot[i] = eq_slot[j] /\ const_slot[i] = const_val /\ const_slot[j] = const_val)`.
    NotExistsDistinctPairEqAndConst(Box<NotExistsDistinctPairSpec>),
    /// Flattened equivalent of [`Self::NotExistsDistinctPairEqAndConst`]: no two
    /// distinct indices `i != j` have `const_slots[i] = const_slots[j] = const_val`
    /// and `eq_slots[i] = eq_slots[j]`.
    FlatNotExistsDistinctPairEqAndConst(Box<FlatNotExistsDistinctPairSpec>),
    /// `slots[slot] = eq_val \/ \E m \in S : m.val_field = slots[slot] /\ m.in_field \in in_elems`
    /// where `S` is `slots[set_slot]` optionally filtered by `x.tag_field = tag_val`.
    SlotEqConstOrExistsRecInSet(Box<SlotEqConstOrExistsRecSpec>),
    /// `\A a, b \in domain : Compatible(slots[slot][a], slots[slot][b])` (prefix-compatible sequences).
    ForAllPairFuncSeqPrefixCompatible(Box<ForAllPairFuncSeqPrefixSpec>),
    /// `Compatible(slots[left], slots[right])` (flattened prefix-compatible sequences).
    SlotSeqPrefixCompatible { left: usize, right: usize },
    /// `\E i \in DOMAIN slots[slot] : slots[slot][i] = target` (flattened log-contains check).
    SlotSeqContainsConst { slot: usize, target: Value },
    /// `\A v \in vs \ {<<>>} : Node(v) \in N /\ Round(v) \in Nat \ {0} /\ \A c \in Children(<<vs, es>>, v) : Round(c) = Round(v) - 1`.
    ForAllDagVertexTypedAndChildrenPrevRound(Box<DagVertexTypeSpec>),
    /// `\A r \in R : P(r) => \A n \in domain : round[n] >= thresh(r) => \E i \in DOMAIN log[n] : log[n][i] = target(r)`.
    ForAllRoundLogContains(Box<ForAllRoundLogContainsSpec>),
}

#[derive(Debug)]
pub(crate) struct ForAllPairFuncSeqPrefixSpec {
    pub(super) slot: usize,
    pub(super) domain: Vec<Value>,
}

#[derive(Debug)]
pub(crate) struct DagVertexTypeSpec {
    pub(crate) vertex_slot: usize,
    pub(crate) edge_slot: usize,
    pub(super) nodes: Vec<Value>,
    /// True when the enclosing `InvariantPlan` also checks
    /// `ForAllPairTupleInSlot { edge_slot, vertex_slot }`, guaranteeing every
    /// parent edge already had both endpoints in `parent_vs` (no dangling edges).
    pub(crate) edges_in_verts_invariant: bool,
}

#[derive(Debug)]
pub(crate) struct ForAllRoundLogContainsSpec {
    pub(super) domain: Vec<Value>,
    pub(super) round_slot: usize,
    pub(super) log_slot: usize,
    pub(super) checks: Vec<(i32, Value)>,
}

#[derive(Debug)]
pub(crate) struct ForAllFuncLenLeSpec {
    pub(super) slot: usize,
    pub(super) domain: Vec<Value>,
    pub(super) bound: usize,
}

#[derive(Debug)]
pub(crate) struct ForAllFuncInIntRangeSpec {
    pub(super) slot: usize,
    pub(super) domain: Vec<Value>,
    pub(super) lo: i32,
    pub(super) hi: i32,
}

#[derive(Debug)]
pub(crate) struct ForAllSetPairFieldSpec {
    pub(super) slot: usize,
    pub(super) key_field: Arc<str>,
    pub(super) val_field: Arc<str>,
}

#[derive(Debug)]
pub(crate) struct NotExistsDistinctPairSpec {
    pub(super) domain: Vec<Value>,
    pub(super) eq_slot: usize,
    pub(super) const_slot: usize,
    pub(super) const_val: Value,
}

#[derive(Debug)]
pub(crate) struct FlatNotExistsDistinctPairSpec {
    pub(super) eq_slots: Box<[usize]>,
    pub(super) const_slots: Box<[usize]>,
    pub(super) const_val: Value,
}

#[derive(Debug)]
pub(crate) struct SlotEqConstOrExistsRecSpec {
    pub(super) slot: usize,
    pub(super) eq_val: Value,
    pub(super) set_slot: usize,
    pub(super) tag_filter: Option<(Arc<str>, Value)>,
    pub(super) val_field: Arc<str>,
    pub(super) in_field: Arc<str>,
    pub(super) in_elems: Vec<Value>,
}

#[derive(Debug)]
pub(crate) struct ForAllPairNotBothEqSpec {
    pub(super) slot: usize,
    pub(super) domain: Vec<Value>,
    pub(super) val_a: Value,
    pub(super) val_b: Value,
}

#[derive(Debug)]
pub(crate) struct SlotsNotBothEqSpec {
    pub(super) slots: Box<[usize]>,
    pub(super) val_a: Value,
    pub(super) val_b: Value,
}

#[derive(Debug)]
pub(crate) struct ForAllNestedFuncLenLeSpec {
    pub(super) slot: usize,
    pub(super) dom_outer: Vec<Value>,
    pub(super) dom_inner: Vec<Value>,
    pub(super) bound: usize,
}

#[derive(Debug)]
pub(crate) struct ConstSetFilterLeNeSpec {
    pub(super) domain: Vec<Value>,
    pub(super) fn_le_slot: usize,
    pub(super) bound_slot: usize,
    pub(super) fn_ne_slot: usize,
    pub(super) ne_val: Value,
    pub(super) target_slot: usize,
}
