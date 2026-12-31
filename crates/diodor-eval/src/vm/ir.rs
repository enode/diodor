//! Compact 8-byte register bytecode ISA and compile-time bytecode validator.

use std::sync::Arc;

use diodor_values::Value;

mod quorum;
use quorum::validate_quorum_cover_spec;
pub(crate) use quorum::{DeoptCircuitBreaker, QuorumFieldArg, QuorumRecordCoverSpec};

use super::value::{
    ConstId, FieldId, LayoutId, MAX_CODE_LEN, MAX_REFS, MAX_VEC_BUFS, RefSlot, Reg, SetUse, UnivId,
    VmShared,
};

/// Checked signed 32-bit binary integer operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntBinOp {
    /// Checked addition (`+`).
    Add,
    /// Checked subtraction (`-`).
    Sub,
    /// Checked multiplication (`*`).
    Mul,
    /// TLC floor integer division (`\div`).
    Div,
    /// TLC positive-modulus remainder (`%`).
    Mod,
    /// Minimum of two integers.
    Min,
    /// Maximum of two integers.
    Max,
}

/// Signed 32-bit integer ordering comparison.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CmpOp {
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

/// Binary set algebra operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BitsetBinOp {
    /// Set union (`\cup`).
    Union,
    /// Set intersection (`\cap`).
    Inter,
    /// Set difference (`\`).
    Diff,
}

/// Symbolic infinite set domain for membership checking (`Int`, `Nat`, `STRING`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymSetKind {
    /// All TLC 32-bit integers (`Int`).
    Int,
    /// Non-negative TLC integers (`Nat`, `>= 0`).
    Nat,
    /// All TLC strings (`STRING`).
    String,
}

/// Zero-allocation runtime shape check used by hoisted-guard totality witnesses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeCheck {
    /// Value is a 32-bit integer.
    ScalarInt,
    /// Value is a Boolean.
    ScalarBool,
    /// Value is a string.
    ScalarString,
    /// Value is an untyped model value.
    ScalarUntypedModel,
    /// Value is a sequence of integers.
    SeqInt,
    /// Value is a sequence of Booleans.
    SeqBool,
    /// Value is a sequence of strings.
    SeqString,
    /// Value is a sequence of untyped model values.
    SeqUntypedModel,
    /// Value is a 1-field record (`field`) whose value is a sequence of integers.
    RecSeqInt,
    /// Value is a 1-field record (`field`) whose value is a sequence of Booleans.
    RecSeqBool,
    /// Value is a 1-field record (`field`) whose value is a sequence of strings.
    RecSeqString,
    /// Value is a 1-field record (`field`) whose value is a sequence of untyped model values.
    RecSeqUntypedModel,
}

impl ShapeCheck {
    /// Whether this check validates a 1-field record using the instruction's `field` operand.
    #[must_use]
    pub const fn uses_field(self) -> bool {
        matches!(
            self,
            Self::RecSeqInt | Self::RecSeqBool | Self::RecSeqString | Self::RecSeqUntypedModel
        )
    }
}

/// Contiguous slice table in `VmProgram::const_domains` indexed by `idx - low`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConstDomainTable {
    /// Inclusive lower bound of the outer integer index.
    pub low: i32,
    /// Starting index in `VmProgram::const_domains`.
    pub base_dom: u16,
    /// Number of contiguous constant domains (`>= 1`).
    pub len: u16,
}

/// Dynamic powerset iterator guard kind applied before subset materialization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DynPowersetGuard {
    /// Require element `regs[src]` to belong to every yielded subset (`elem \in s`).
    ReqElem,
    /// Forbid element `regs[src]` from every yielded subset (`elem \notin s`).
    ForbidElem,
    /// Restrict yielded subsets to subsets of `regs[src]` (`s \subseteq T`).
    SubsetOf,
    /// Require every element of `regs[src]` to belong to yielded subsets (`A \subseteq s`).
    SupersetOf,
    /// Enforce `Cardinality(s) >= regs[src]`.
    MinCard,
    /// Enforce `Cardinality(s) <= regs[src]`.
    MaxCard,
    /// Enforce `Cardinality(s) = regs[src]`.
    ExactCard,
    /// Exclude the full base set (`(SUBSET S) \ {S}`).
    ExcludeFull,
    /// Symmetric difference cardinality `<= 1` against `regs[src]` (`|A \ s| + |s \ A| <= 1`).
    MaxSymDiff1,
    /// Symmetric difference cardinality `<= 1` against `regs[src]` and `s # A`.
    MaxSymDiff1Excl,
}

/// One compact bytecode instruction (`size_of::<Instr>() <= 8`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Instr {
    // --- 1. Load & zero-clone borrow ---
    /// Load a 32-bit integer immediate into `dst`.
    LoadInt { dst: Reg, imm: i32 },
    /// Load a Boolean immediate into `dst`.
    LoadBool { dst: Reg, val: bool },
    /// Load an interned string or model atom ID into `dst`.
    LoadAtom { dst: Reg, atom: u32 },
    /// Load a precomputed 64-bit bitset constant from `bitsets[id]`.
    LoadBitset { dst: Reg, univ: UnivId, id: u16 },
    /// Clone a boxed constant from `consts[id]` into `dst`.
    LoadConstBox { dst: Reg, id: ConstId },
    /// Read a scalar or boxed value from state slot `slot` (current or primed).
    LoadSlotScalar { dst: Reg, slot: u16, primed: bool },
    /// Read a set from state slot `slot` and encode it as `Bitset64` over `univ`.
    LoadSlotBitset {
        dst: Reg,
        slot: u16,
        univ: UnivId,
        primed: bool,
    },
    /// Test `cur[slot] = next[slot]` (`UNCHANGED` variable check).
    SlotEqPrimed { dst: Reg, slot: u16 },
    /// Copy register `src` to `dst`.
    Move { dst: Reg, src: Reg },
    /// Borrow `&Value` from state slot `slot` into `refs[dst]` (zero `Arc::clone`).
    BorrowSlot {
        dst: RefSlot,
        slot: u16,
        primed: bool,
    },
    /// Borrow `&consts[id]` into `refs[dst]` (zero `Arc::clone`).
    BorrowConst { dst: RefSlot, id: ConstId },
    /// Borrow `refs[base][regs[key]]` into `refs[dst]` (zero `Arc::clone`).
    BorrowIndex {
        dst: RefSlot,
        base: RefSlot,
        key: Reg,
    },
    /// Borrow `refs[base].fields[field]` into `refs[dst]` (zero `Arc::clone`).
    BorrowField {
        dst: RefSlot,
        base: RefSlot,
        field: FieldId,
    },
    /// Borrow 1-based sequence element `refs[base][regs[idx]]` into `refs[dst]`.
    BorrowTupleAt {
        dst: RefSlot,
        base: RefSlot,
        idx: Reg,
    },
    /// Unbox `refs[src]` as `Int`/`Bool`/`Atom`, or clone as `Boxed`.
    RefUnboxScalar { dst: Reg, src: RefSlot },
    /// Encode `refs[src]` set as `Bitset64` over `univ`.
    RefUnboxBitset {
        dst: Reg,
        src: RefSlot,
        univ: UnivId,
    },
    /// Clone `refs[src]` into `RegVal::Boxed`.
    RefToBox { dst: Reg, src: RefSlot },
    /// Compute sequence length `Len(refs[src])` into `RegVal::Int`.
    RefLen { dst: Reg, src: RefSlot },
    /// Compute `Len(refs[src])` into `RegVal::Int`, or `-1` if `refs[src]` is not a sequence.
    RefSeqLenOrNeg { dst: Reg, src: RefSlot },
    /// Check whether `refs[src]` is a function/tuple/record with exact domain `consts[dom]`
    /// (and entries in domain order when explicit).
    RefCheckFuncDom {
        dst: Reg,
        src: RefSlot,
        dom: ConstId,
    },
    /// Check whether `refs[src]` is a record or explicit function with exact entry count `len`.
    RefCheckMapLen { dst: Reg, src: RefSlot, len: u16 },
    /// Check whether `refs[src]` is a tuple of exact length `len` (`e = <<e[1], ..., e[len]>>`),
    /// deopting if `refs[src]` is not a tuple or has fewer than `len` elements.
    RefIsTupleLen {
        dst: Reg,
        src: RefSlot,
        len: u8,
        negate: bool,
    },
    /// Check whether `refs[src]` (record or string-keyed function) contains field `field`.
    RefHasField {
        dst: Reg,
        src: RefSlot,
        field: FieldId,
    },
    /// Verify `refs[src]` matches runtime `shape` (using `field` for 1-field record checks),
    /// deopting immediately on mismatch.
    CheckRefShape {
        src: RefSlot,
        shape: ShapeCheck,
        field: FieldId,
    },
    /// Verify `regs[src]` matches runtime `shape` (using `field` for 1-field record checks),
    /// deopting immediately on mismatch.
    CheckRegShape {
        src: Reg,
        shape: ShapeCheck,
        field: FieldId,
    },
    /// Verify `SubSeq(refs[seq], regs[lo], regs[hi])` is in-bounds and total, deopting otherwise.
    CheckSubSeqBounds { seq: RefSlot, lo: Reg, hi: Reg },
    /// Verify `SubSeq` bounds `regs[lo]..regs[hi]` against integer length `regs[len]`, deopting otherwise.
    CheckSubSeqLenBounds { len: Reg, lo: Reg, hi: Reg },
    /// Compare `refs[lhs][regs[off]+1 ..= regs[off]+regs[len]]` against `refs[rhs][1 ..= regs[len]]`.
    RefSeqSliceEq {
        dst: Reg,
        lhs: RefSlot,
        rhs: RefSlot,
        off: Reg,
        len: Reg,
    },
    /// Compare `regs[lhs][regs[off]+1 ..= regs[off]+regs[len]]` against `refs[rhs][1 ..= regs[len]]`.
    SeqSliceEqRef {
        dst: Reg,
        lhs: Reg,
        rhs: RefSlot,
        off: Reg,
        len: Reg,
    },
    /// Compare `regs[lhs][regs[off]+1 ..= regs[off]+regs[len]]` against `regs[rhs][1 ..= regs[len]]`.
    SeqSliceEqReg {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        off: Reg,
        len: Reg,
    },
    /// Compare `target` sequence length, prefix `[0..off)` (padded with `fill` beyond `Len(file)`),
    /// and suffix `[off+dlen..Len(file))` against `file` sequence.
    SeqOverlayOuterEq {
        dst: Reg,
        target: Reg,
        file: Reg,
        off: Reg,
        dlen: Reg,
        fill: Reg,
    },
    /// Compare `refs[lhs][regs[off]+1 ..= regs[off]+Len(regs[rhs])]` against `regs[rhs]`.
    RefSeqEqRegAt {
        dst: Reg,
        lhs: RefSlot,
        rhs: Reg,
        off: Reg,
    },
    /// Borrow `Head(refs[src])` into `refs[dst]` (zero `Arc::clone`).
    RefHead { dst: RefSlot, src: RefSlot },
    /// Test `regs[elem] \in refs[set]` (or `\notin` when `negate`).
    RefSetContains {
        dst: Reg,
        set: RefSlot,
        elem: Reg,
        negate: bool,
    },
    /// Test `refs[elem] \in refs[set]` (or `\notin` when `negate`).
    RefSetContainsRef {
        dst: Reg,
        set: RefSlot,
        elem: RefSlot,
        negate: bool,
    },
    /// Test `<<refs[first], refs[second]>> \in refs[set]` (or `\notin` when `negate`) without allocating a tuple.
    RefSetContainsPairRef {
        dst: Reg,
        set: RefSlot,
        first: RefSlot,
        second: RefSlot,
        negate: bool,
    },
    /// Test `<<regs[first], regs[second]>> \in refs[set]` (or `\notin` when `negate`) without allocating a tuple.
    RefSetContainsPair {
        dst: Reg,
        set: RefSlot,
        first: Reg,
        second: Reg,
        negate: bool,
    },
    /// Evaluate `\E [b \in B,] MS \in F : \A ac \in MS : [fields] \in refs[set]`
    /// (Boolean when `!count_mode`, integer witness count when `count_mode`).
    RefQuorumRecordCover {
        dst: Reg,
        set: RefSlot,
        spec: u16,
        count_mode: bool,
    },
    /// Test `<<regs[first], regs[second]>> \in regs[set]` (or `\notin` when `negate`) without allocating a tuple.
    SetContainsPair {
        dst: Reg,
        set: Reg,
        first: Reg,
        second: Reg,
        negate: bool,
    },

    // --- 2. ALU & Equality ---
    /// Checked binary integer operation.
    IntBin {
        dst: Reg,
        op: IntBinOp,
        lhs: Reg,
        rhs: Reg,
    },
    /// Checked unary integer negation.
    IntNeg { dst: Reg, src: Reg },
    /// Integer ordering comparison (`<`, `<=`, `>`, `>=`).
    IntCmp {
        dst: Reg,
        op: CmpOp,
        lhs: Reg,
        rhs: Reg,
    },
    /// Interval membership `regs[val] \in regs[lo]..regs[hi]`.
    IntInRange {
        dst: Reg,
        val: Reg,
        lo: Reg,
        hi: Reg,
    },
    /// Symbolic set membership `regs[val] \in Int | Nat | STRING` (or `\notin` when `negate`).
    CheckSymSet {
        dst: Reg,
        val: Reg,
        kind: SymSetKind,
        negate: bool,
    },
    /// Boolean negation (`~`).
    BoolNot { dst: Reg, src: Reg },
    /// Value equality (`=`) or inequality (`#` when `negate`).
    ValEq {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        negate: bool,
    },
    /// Zero-clone equality between `refs[lhs]` and `regs[rhs]`.
    RefEqVal {
        dst: Reg,
        lhs: RefSlot,
        rhs: Reg,
        negate: bool,
    },
    /// Zero-clone equality between `refs[lhs]` and `refs[rhs]`.
    RefEqRef {
        dst: Reg,
        lhs: RefSlot,
        rhs: RefSlot,
        negate: bool,
    },

    // --- 3. Bitset64 ---
    /// Bitwise union, intersection, or difference of same-universe bitsets.
    BitsetBin {
        dst: Reg,
        op: BitsetBinOp,
        lhs: Reg,
        rhs: Reg,
    },
    /// Test bit membership `regs[elem] \in regs[set]` over `univ`.
    BitsetTestBit {
        dst: Reg,
        set: Reg,
        elem: Reg,
        univ: UnivId,
        negate: bool,
    },
    /// Set or clear a single element's bit in `regs[set]`.
    BitsetSetBit {
        dst: Reg,
        set: Reg,
        elem: Reg,
        univ: UnivId,
        clear: bool,
    },
    /// Test subset (`(a & !b) == 0`) or strict subset on same-universe bitsets.
    BitsetSubset {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        strict: bool,
    },
    /// Test disjointness (`(a & b) == 0`) or non-disjointness on same-universe bitsets.
    BitsetDisjoint {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        negate: bool,
    },
    /// Population count of a `Bitset64`.
    BitsetCard { dst: Reg, src: Reg },
    /// Materialize a `Bitset64` into `RegVal::Boxed` via the worker cache.
    BitsetToBox { dst: Reg, src: Reg },
    /// Convert a `RegVal` set into `Bitset64` over `univ`.
    BoxToBitset { dst: Reg, src: Reg, univ: UnivId },
    /// Test whether `Bitset64` `regs[set]` over `<= 6`-element `univ` is in the truth table `bitsets[id]`.
    BitsetInTable {
        dst: Reg,
        set: Reg,
        univ: UnivId,
        id: u16,
        negate: bool,
    },

    // --- 4. Compound, Sequence, Set, EXCEPT ---
    /// Apply a boxed map `regs[target][regs[key]]`.
    BoxIndex { dst: Reg, target: Reg, key: Reg },
    /// Read a field `regs[target].fields[field]`.
    BoxField {
        dst: Reg,
        target: Reg,
        field: FieldId,
    },
    /// Sequence length `Len(regs[target])`.
    BoxLen { dst: Reg, target: Reg },
    /// Sequence `Head(regs[target])`.
    BoxHead { dst: Reg, target: Reg },
    /// Sequence `Tail(regs[src])`.
    SeqTail { dst: Reg, src: Reg },
    /// Sequence `Tail(refs[src])`.
    RefSeqTail { dst: Reg, src: RefSlot },
    /// Sequence `Append(regs[seq], regs[elem])`.
    SeqAppend { dst: Reg, seq: Reg, elem: Reg },
    /// Sequence `Append(refs[seq], regs[elem])`.
    RefSeqAppend { dst: Reg, seq: RefSlot, elem: Reg },
    /// Sequence `SubSeq(regs[seq], regs[lo], regs[hi])`.
    SeqSubSeq {
        dst: Reg,
        seq: Reg,
        lo: Reg,
        hi: Reg,
    },
    /// Sequence `SubSeq(refs[seq], regs[lo], regs[hi])`.
    RefSeqSubSeq {
        dst: Reg,
        seq: RefSlot,
        lo: Reg,
        hi: Reg,
    },
    /// Sequence concatenation `regs[lhs] \o regs[rhs]`.
    SeqConcat { dst: Reg, lhs: Reg, rhs: Reg },
    /// Set `Cardinality(regs[src])`.
    SetCard { dst: Reg, src: Reg },
    /// Set `Cardinality(refs[src])`.
    RefSetCard { dst: Reg, src: RefSlot },
    /// General set membership `regs[elem] \in regs[set]`.
    SetContains {
        dst: Reg,
        set: Reg,
        elem: Reg,
        negate: bool,
    },
    /// General set subset `regs[lhs] \subseteq regs[rhs]`.
    SetSubset {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        strict: bool,
    },
    /// Fast singleton union `regs[set] \cup {regs[elem]}`.
    SetUnionSingleton { dst: Reg, set: Reg, elem: Reg },
    /// Fast singleton union `refs[set] \cup {regs[elem]}` (zero-clone base).
    RefSetUnionSingleton { dst: Reg, set: RefSlot, elem: Reg },
    /// Fast singleton removal `regs[set] \ {regs[elem]}`.
    SetRemoveElem { dst: Reg, set: Reg, elem: Reg },
    /// Fast singleton removal `refs[set] \ {regs[elem]}` (zero-clone base).
    RefSetRemoveElem { dst: Reg, set: RefSlot, elem: Reg },
    /// Fused `(regs[set] \ {regs[remove]}) \cup {regs[add]}` without intermediate set allocation.
    SetReplaceElem {
        dst: Reg,
        set: Reg,
        remove: Reg,
        add: Reg,
    },
    /// Fused `(refs[set] \ {regs[remove]}) \cup {regs[add]}` (zero-clone base).
    RefSetReplaceElem {
        dst: Reg,
        set: RefSlot,
        remove: Reg,
        add: Reg,
    },
    /// General set union, intersection, or difference.
    SetBin {
        dst: Reg,
        op: (BitsetBinOp, SetUse),
        lhs: Reg,
        rhs: Reg,
    },
    /// Generalized union `UNION regs[src]`.
    BigUnion { dst: Reg, src: Reg },
    /// Zero-clone generalized union `UNION refs[src]`.
    RefBigUnion { dst: Reg, src: RefSlot },
    /// Generalized union `UNION regs[src]` lowered directly to a `Bitset64` over `univ`.
    BigUnionToBitset { dst: Reg, src: Reg, univ: UnivId },
    /// Zero-clone generalized union `UNION refs[src]` lowered directly to a `Bitset64` over `univ`.
    RefBigUnionToBitset {
        dst: Reg,
        src: RefSlot,
        univ: UnivId,
    },
    /// Zero-allocation disjointness test `(regs[lhs] \cap regs[rhs]) = {}` (or `# {}`).
    SetDisjoint {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        negate: bool,
    },
    /// Zero-allocation test `(regs[set] \cap UNION regs[family]) = {}` (or `# {}`).
    SetDisjointBigUnion {
        dst: Reg,
        set: Reg,
        family: Reg,
        negate: bool,
    },
    /// Zero-allocation test `(regs[set] \cap UNION (regs[family] \ {regs[skip]})) = {}`.
    SetDisjointBigUnionExcept {
        dst: Reg,
        set: Reg,
        family: Reg,
        skip: Reg,
        negate: bool,
    },
    /// Zero-allocation test `(regs[set] \cap UNION (refs[family] \ {regs[skip]})) = {}`.
    RefSetDisjointBigUnionExcept {
        dst: Reg,
        set: Reg,
        family: RefSlot,
        skip: Reg,
        negate: bool,
    },
    /// O(1) lookup for `CHOOSE x \in regs[family] : regs[elem] \in x` via
    /// `FamilyCovIndexEntry::atom_owners`; jumps to `miss` unless uniquely owned.
    ChooseUniqueOwner {
        dst: Reg,
        family: Reg,
        elem: Reg,
        miss: u16,
    },
    /// Ref-operand form of `ChooseUniqueOwner` with zero `Arc::clone` on `family`.
    RefChooseUniqueOwner {
        dst: Reg,
        family: RefSlot,
        elem: Reg,
        miss: u16,
    },
    /// Single-level `[base EXCEPT ![key] = val]`.
    Except1 {
        dst: Reg,
        base: Reg,
        key: Reg,
        val: Reg,
    },
    /// Zero-clone single-level `[refs[base] EXCEPT ![key] = val]`.
    RefExcept1 {
        dst: Reg,
        base: RefSlot,
        key: Reg,
        val: Reg,
    },
    /// Single-level `[base EXCEPT !.field = val]`.
    ExceptField {
        dst: Reg,
        base: Reg,
        field: FieldId,
        val: Reg,
    },
    /// Zero-clone single-level `[refs[base] EXCEPT !.field = val]`.
    RefExceptField {
        dst: Reg,
        base: RefSlot,
        field: FieldId,
        val: Reg,
    },
    /// Two-level `[base EXCEPT ![k1][k2] = val]`.
    Except2 {
        dst: Reg,
        base: Reg,
        k1: Reg,
        k2: Reg,
        val: Reg,
    },
    /// Zero-clone two-level `[refs[base] EXCEPT ![k1][k2] = val]`.
    RefExcept2 {
        dst: Reg,
        base: RefSlot,
        k1: Reg,
        k2: Reg,
        val: Reg,
    },
    /// Zero-clone fused two-key update `[refs[base] EXCEPT ![k1] = v1, ![k2] = v2]`
    /// with distinct keys `k1 # k2`.
    RefExceptPair {
        dst: Reg,
        base: RefSlot,
        k1: Reg,
        v1: Reg,
        k2: Reg,
        v2: Reg,
    },
    /// Two-level `[base EXCEPT !.field[idx] = val]`.
    ExceptFieldIndex {
        dst: Reg,
        base: Reg,
        field: FieldId,
        idx: Reg,
        val: Reg,
    },
    /// Zero-clone two-level `[refs[base] EXCEPT !.field[idx] = val]`.
    RefExceptFieldIndex {
        dst: Reg,
        base: RefSlot,
        field: FieldId,
        idx: Reg,
        val: Reg,
    },
    /// Clear scratch builder buffer `buf` (`0..16`).
    VecBufInit { buf: u8 },
    /// Materialize `regs[val]` and push it onto `vec_bufs[buf]`.
    VecBufPush { buf: u8, val: Reg },
    /// Move `regs[val]` (when provably dead) onto `vec_bufs[buf]` without cloning.
    VecBufPushTake { buf: u8, val: Reg },
    /// Push `refs[src]` onto `vec_bufs[buf]` without a temporary register.
    VecBufPushRef { buf: u8, src: RefSlot },
    /// Finish `vec_bufs[buf]` as a tuple into `dst`.
    VecBufFinishTuple { dst: Reg, buf: u8 },
    /// Build a cached 2-tuple `<<regs[a], regs[b]>>` directly into `dst` without `vec_bufs`.
    MakeTuple2 { dst: Reg, a: Reg, b: Reg },
    /// Build a cached singleton set `{regs[elem]}` directly into `dst` without `vec_bufs`.
    MakeSet1 { dst: Reg, elem: Reg },
    /// Finish `vec_bufs[buf]` as a record using `record_layouts[layout]`.
    VecBufFinishRecord { dst: Reg, buf: u8, layout: LayoutId },
    /// Finish `vec_bufs[buf]` as a function using `func_layouts[layout]`.
    VecBufFinishFunc { dst: Reg, buf: u8, layout: LayoutId },
    /// Finish `vec_bufs[buf]` as an explicit function with contiguous `lo..` integer keys.
    VecBufFinishIntFunc { dst: Reg, buf: u8, lo: Reg },
    /// Finish `vec_bufs[buf]` as an explicit set.
    VecBufFinishSet { dst: Reg, buf: u8 },
    /// Finish `regs[base] \cup vec_bufs[buf]` as an explicit set.
    VecBufFinishSetUnion { dst: Reg, base: Reg, buf: u8 },
    /// Concatenate `regs[base] \o buf[len-1] \o ... \o buf[0]` into a single tuple.
    VecBufFoldConcat { dst: Reg, base: Reg, buf: u8 },
    /// Convert a finite set into a sequence in reverse `Enumeration::Normalized` order (`OrderSet`).
    SetToRevSeq { dst: Reg, src: Reg },
    /// Compute `{c \in regs[verts] : \E v \in regs[sources] : <<v, c>> \in regs[edges]}` in one pass over `edges`.
    FilterEdgesMulti {
        dst: Reg,
        verts: Reg,
        edges: Reg,
        sources: Reg,
    },
    /// Compute transitive descendants of `regs[sources]` in DAG `(regs[verts], regs[edges])`
    /// using cached `u64` reachability bitsets (deopts on `|verts| > 64`, cycles, or malformed edges).
    DagDescendants {
        dst: Reg,
        verts: Reg,
        edges: Reg,
        sources: Reg,
        include_sources: bool,
    },
    /// Initialize bitset-native DAG `Linearize` scratch from `regs[dag]`, `regs[leader]`,
    /// and base vertex `regs[base_v]`. Jumps to `base_hit` when `Vertices(dag) = {base_v}`
    /// (deopts on `|verts| > 64`, cycles, malformed edges, or missing leader).
    DagLinInit {
        dag: Reg,
        leader: Reg,
        base_v: Reg,
        base_hit: u16,
    },
    /// Yield the next vertex in the active `DagLin` root subgraph in ascending
    /// `Enumeration::Normalized` order into `regs[dst]`, or jump to `done`.
    DagLinIterNext { dst: Reg, done: u16 },
    /// Mark the current `DagLinIterNext` vertex as a leader with integer key `regs[key]`.
    DagLinMarkLeader { key: Reg },
    /// Execute bitset-native DAG `Linearize` recursion from `init_key` and materialize
    /// the final sequence ONCE into `regs[dst]`.
    DagLinRun {
        dst: Reg,
        init_key: Reg,
        exact_max: bool,
    },
    /// Compute `{v \in refs[set] : (if empty_zero && v = <<>> { 0 } else { v[idx] }) = regs[target]}`
    /// with worker-local caching.
    RefFilterTupleFieldEq {
        dst: Reg,
        set: RefSlot,
        target: Reg,
        idx: u8,
        empty_zero: bool,
    },
    /// Materialize integer interval `regs[lo]..regs[hi]` as a boxed `Value::interval`.
    IntRange { dst: Reg, lo: Reg, hi: Reg },

    // --- 5. Control, Lazy-Once, Iterators, Action Emit ---
    /// Unconditional jump to `target`.
    Jump { target: u16 },
    /// Call a parameterless shared pure-op subroutine at `target` (depth `<= 8`).
    CallSub { target: u16 },
    /// Return from the innermost `CallSub`.
    RetSub,
    /// Jump to `target` when `regs[cond]` is `Bool(false)` (deopt if non-Bool).
    JumpIfFalse { cond: Reg, target: u16 },
    /// Jump to `target` when `regs[cond]` is `Bool(true)` (deopt if non-Bool).
    JumpIfTrue { cond: Reg, target: u16 },
    /// Jump to `target` if lazy-once bit `bit` (`0..64`) is already set.
    JumpIfLazyDone { bit: u8, target: u16 },
    /// Mark lazy-once bit `bit` (`0..64`) as initialized.
    MarkLazyDone { bit: u8 },
    /// Clear lazy-once bit `bit` (`0..64`) on loop-nested `LET` entry.
    ClearLazyDone { bit: u8 },
    /// Initialize bitset iterator `iter` from `regs[set]`.
    IterBitsetInit { iter: u8, set: Reg },
    /// Advance bitset iterator `iter` into unboxed `regs[dst]`, jumping to `done` if exhausted.
    IterBitsetNext { iter: u8, dst: Reg, done: u16 },
    /// Initialize integer interval iterator `iter` over `regs[lo]..regs[hi]`.
    IterIntInit { iter: u8, lo: Reg, hi: Reg },
    /// Advance integer interval iterator `iter` into `regs[dst]`, jumping to `done` if exhausted.
    IterIntNext { iter: u8, dst: Reg, done: u16 },
    /// Initialize constant-domain iterator `iter` over `const_domains[dom]`.
    IterConstInit { iter: u8, dom: u16 },
    /// Initialize constant-domain iterator `iter` over `const_domain_tables[table][regs[idx] - low]`.
    IterConstTableInit { iter: u8, table: u16, idx: Reg },
    /// Advance constant-domain iterator `iter` into borrowed `refs[dst]`, jumping to `done` if exhausted.
    IterConstNextRef { iter: u8, dst: RefSlot, done: u16 },
    /// Initialize borrowed set-order iterator `iter` (`0..4`) over `refs[src]`.
    IterSetInit {
        iter: u8,
        src: RefSlot,
        unordered: bool,
    },
    /// Initialize borrowed edge-neighbor iterator `iter` over `{c \in refs[verts] : <<refs[key], c>> \in refs[edges]}`.
    IterPairEdgesRefInit {
        iter: u8,
        edges: RefSlot,
        verts: RefSlot,
        key: RefSlot,
        unordered: bool,
    },
    /// Initialize borrowed set iterator `iter` over `{m \in refs[set] : m.fields[field] = regs[key]}`
    /// using the worker-local lazy `SetFieldIndex` cache.
    IterSetFieldInit {
        iter: u8,
        set: RefSlot,
        field: FieldId,
        key: Reg,
        unordered: bool,
    },
    /// Initialize borrowed set iterator `iter` over
    /// `{m \in refs[set] : m.f1 = regs[key1] /\ m.f2 = regs[key2]}` where `(f1, f2)` is
    /// `field_pairs[pair]`, using the worker-local lazy 2-field composite `SetFieldIndex`.
    IterSetField2Init {
        iter: u8,
        set: RefSlot,
        pair: u8,
        key1: Reg,
        key2: Reg,
        unordered: bool,
    },
    /// Initialize boxed set-order iterator `iter` over `regs[src]`.
    /// When `unordered` is true, explicit sets with homogeneous comparable elements skip sorting.
    IterSetInitBox { iter: u8, src: Reg, unordered: bool },
    /// Advance borrowed set-order iterator `iter` into `refs[dst]`, jumping to `done` if exhausted.
    IterSetNextRef { iter: u8, dst: RefSlot, done: u16 },
    /// Advance boxed set-order iterator `iter` into `regs[dst]`, jumping to `done` if exhausted.
    IterSetNextBox { iter: u8, dst: Reg, done: u16 },
    /// Initialize powerset iterator `iter` over `SUBSET regs[src]` in exact `PowerSetCursor` order.
    IterPowerSetInit { iter: u8, src: Reg },
    /// Attach a subset-family truth-table prefilter to `PowerSet` iterator `iter` using
    /// per-element mapped values in `vec_bufs[buf]` over `univ` and `bitsets[table]`.
    IterPowerSetFilter {
        iter: u8,
        buf: u8,
        univ: UnivId,
        table: u16,
    },
    /// Attach a dynamic bitmask guard (`ReqElem`, `ForbidElem`, `SubsetOf`, `SupersetOf`,
    /// `MinCard`, `MaxCard`, `ExcludeFull`) to a `PowerSet` iterator before materializing subsets.
    IterPowerSetDynGuard {
        iter: u8,
        kind: DynPowersetGuard,
        src: Reg,
    },
    /// Attach a projected-attribute cardinality guard (`MinCard`, `MaxCard`, `ExactCard`)
    /// using per-element projected values in `vec_bufs[buf]` and integer bound `regs[src]`.
    IterPowerSetProjGuard {
        iter: u8,
        buf: u8,
        kind: DynPowersetGuard,
        src: Reg,
    },
    /// Narrow a `BitsetPowerSet` iterator `iter`: exclude full set when `exclude_full` and/or
    /// require element `regs[elem]` when `has_req`.
    IterPowerSetBitsetFilter {
        iter: u8,
        elem: Reg,
        has_req: bool,
        exclude_full: bool,
    },
    /// Exclude `regs[orig]` from a narrowed `BitsetPowerSet` iterator `iter` if its current base equals `orig`.
    IterPowerSetBitsetExcludeSet { iter: u8, orig: Reg },
    /// Enforce a minimum subset cardinality on `BitsetPowerSet` iterator `iter` (`|S| >= |regs[src]|/2 + 1`
    /// when `half_plus_one`, else `|S| >= regs[src]`).
    IterPowerSetBitsetMinCard {
        iter: u8,
        src: Reg,
        half_plus_one: bool,
    },
    /// Restrict `BitsetPowerSet` iterator `iter` to subsets within Hamming distance 1 of `regs[center]`.
    IterPowerSetBitsetHamming1 {
        iter: u8,
        center: Reg,
        exclude_center: bool,
    },
    /// Advance powerset iterator `iter` into `regs[dst]`, jumping to `done` if exhausted.
    IterPowerSetNext { iter: u8, dst: Reg, done: u16 },
    /// Emit `(slot, regs[val])` into the action delta buffer.
    EmitSlot { slot: u16, val: Reg },
    /// Emit `(slot, cur[slot] \cup {regs[elem]})` into the action delta buffer.
    EmitSlotUnionSingleton { slot: u16, elem: Reg },
    /// Multiply the action emission multiplicity by `regs[count]` (must be `>= 1`).
    SetRepeat { count: Reg },
    /// Commit the current delta slice in a multi-candidate action and start a fresh slice.
    YieldDelta,
    /// Discard uncommitted slot emissions from the current failed iteration.
    ResetDelta,
    /// Return `regs[src]` as the program result.
    Return { src: Reg },
    /// Finish a direct action successfully (delta buffer populated).
    ReturnActionOk,
    /// Look up `(rec_op_ids[site], regs[arg0], regs[arg1])` in the pure-recursion memo cache;
    /// on hit store result in `regs[dst]` and fall through, on miss jump to `miss`.
    RecMemoLookup {
        dst: Reg,
        arg0: Reg,
        arg1: Reg,
        site: u8,
        miss: u16,
    },
    /// Store `(rec_op_ids[site], regs[arg0], regs[arg1]) -> regs[val]` in the pure-recursion memo cache.
    RecMemoStore {
        val: Reg,
        arg0: Reg,
        arg1: Reg,
        site: u8,
    },
    /// Look up `memo_vals[table][regs[idx]]` (`idx in 0..64`); on hit store into `regs[dst]`,
    /// on miss jump to `miss`.
    MemoLoad {
        dst: Reg,
        idx: Reg,
        table: u8,
        miss: u16,
    },
    /// Store `regs[val]` into `memo_vals[table][regs[idx]]` and set valid bit `idx`.
    MemoStore { val: Reg, idx: Reg, table: u8 },
    /// Compute universe bit index (`0..64`) of `regs[src]` over `univ` into `RegVal::Int(dst)`.
    UnivIdx { dst: Reg, src: Reg, univ: UnivId },
    /// Read current 0-based element index of `IterConst` iterator `iter` into `RegVal::Int(dst)`.
    IterConstIdx { dst: Reg, iter: u8 },
    /// Look up `(parent_memo_sites[site], regs[key])` in the per-parent epoch memo table;
    /// on hit store into `regs[dst]`, on miss jump to `miss`.
    ParentMemoLoad {
        dst: Reg,
        key: Reg,
        site: u8,
        miss: u16,
    },
    /// Store `(parent_memo_sites[site], regs[key]) -> regs[val]` in the per-parent epoch memo table.
    ParentMemoStore { val: Reg, key: Reg, site: u8 },
    /// Look up `(parent_memo_sites[site], refs[key])` in the cross-parent value-keyed memo table;
    /// on hit store into `regs[dst]`, on miss jump to `miss`.
    ValueMemoLoad {
        dst: Reg,
        key: RefSlot,
        site: u8,
        miss: u16,
    },
    /// Store `(parent_memo_sites[site], refs[key]) -> regs[val]` in the cross-parent value-keyed memo table.
    ValueMemoStore { val: Reg, key: RefSlot, site: u8 },

    // --- 6. Peephole-fused superinstructions ---
    /// Fused `BorrowSlot` + `BorrowIndex`/`BorrowTupleAt`.
    BorrowSlotIndex {
        dst: RefSlot,
        slot: u16,
        key: Reg,
        primed: bool,
    },
    /// Fused `BorrowSlotIndex` + `RefUnboxScalar`.
    BorrowSlotIndexUnbox {
        dst: Reg,
        slot: u16,
        key: Reg,
        primed: bool,
    },
    /// Fused `BorrowSlotIndex` + `BorrowFieldUnbox` (`slot[k].field` without cloning).
    BorrowSlotIndexFieldUnbox {
        dst: Reg,
        slot: u16,
        key: Reg,
        field: FieldId,
        primed: bool,
    },
    /// Fused `BorrowIndex`/`BorrowTupleAt` + `RefUnboxScalar`.
    BorrowIndexUnbox { dst: Reg, base: RefSlot, key: Reg },
    /// Fused `BorrowField` + `RefUnboxScalar`.
    BorrowFieldUnbox {
        dst: Reg,
        base: RefSlot,
        field: FieldId,
    },
    /// Fused `BorrowIndex`/`BorrowTupleAt` + `BorrowFieldUnbox` (`r[k].field` without cloning).
    BorrowIndexFieldUnbox {
        dst: Reg,
        base: RefSlot,
        key: Reg,
        field: FieldId,
    },
    /// Fused `BoxIndex` + `BoxField` (`r[k].field` on a boxed register without cloning the element).
    BoxIndexField {
        dst: Reg,
        target: Reg,
        key: Reg,
        field: FieldId,
    },
    /// Fused `BorrowField` + `LoadInt(i8)` + `RefEqVal(negate=false)` + `JumpIfFalse`.
    RefFieldEqIntJumpIfFalse {
        dst: Reg,
        base: RefSlot,
        field: FieldId,
        imm: i8,
        target: u16,
    },
    /// Fused `BorrowField` (field `< 256`) + `RefEqVal` + `JumpIfFalse`.
    RefFieldEqValJumpIfFalse {
        dst: Reg,
        base: RefSlot,
        field: u8,
        rhs: Reg,
        negate: bool,
        target: u16,
    },
    /// Fused `RefEqVal` + `JumpIfFalse` (writes `regs[dst]` and jumps when false).
    RefEqValJumpIfFalse {
        dst: Reg,
        lhs: RefSlot,
        rhs: Reg,
        negate: bool,
        target: u16,
    },
    /// Fused `ValEq` + `JumpIfFalse` (writes `regs[dst]` and jumps when false).
    ValEqJumpIfFalse {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
        negate: bool,
        target: u16,
    },
    /// Fused `IntCmp` + `JumpIfFalse` (writes `regs[dst]` and jumps when false).
    IntCmpJumpIfFalse {
        dst: Reg,
        op: CmpOp,
        lhs: Reg,
        rhs: Reg,
        target: u16,
    },
    /// Fused `BitsetTestBit` + `JumpIfFalse` when the boolean result is dead after the jump.
    BitsetTestJumpIfFalse {
        set: Reg,
        elem: Reg,
        univ: UnivId,
        negate: bool,
        target: u16,
    },
    /// Fused `LoadInt(i16)` + `IntBin` (`regs[lhs] op imm`).
    IntBinImm {
        dst: Reg,
        op: IntBinOp,
        lhs: Reg,
        imm: i16,
    },
    /// Fused `LoadInt(i16)` + `IntCmp` + `JumpIfFalse` when result is dead (`regs[lhs] op imm`).
    IntCmpImmJumpIfFalse {
        op: CmpOp,
        lhs: Reg,
        imm: i16,
        target: u16,
    },
    /// Fused `LoadInt(i16)` + `ValEq` + `JumpIfFalse` when result is dead.
    ValEqIntJumpIfFalse {
        lhs: Reg,
        imm: i16,
        negate: bool,
        target: u16,
    },
    /// Fused `BorrowConst(id)` + `RefEqVal` + `JumpIfFalse` when result and ref are dead.
    ValEqConstJumpIfFalse {
        lhs: Reg,
        id: ConstId,
        negate: bool,
        target: u16,
    },
    /// Fused `BorrowConst(id)` + `RefEqRef` + `JumpIfFalse` when result and ref are dead.
    RefEqConstJumpIfFalse {
        lhs: RefSlot,
        id: ConstId,
        negate: bool,
        target: u16,
    },
    /// Fused `LoadInt(i16)` + `BorrowIndexUnbox`.
    BorrowIndexImmUnbox { dst: Reg, base: RefSlot, imm: i16 },
    /// Fused `LoadInt(i16)` + `BoxIndex`.
    BoxIndexImm { dst: Reg, base: Reg, imm: i16 },
    /// Fused `RefSetContainsRef` + `JumpIfFalse` when result is dead.
    RefSetContainsRefJumpIfFalse {
        set: RefSlot,
        elem: RefSlot,
        negate: bool,
        target: u16,
    },
    /// Fused `BorrowConst(set)` + `RefSetContainsRef` + `JumpIfFalse` when result and ref are dead.
    RefInConstSetJumpIfFalse {
        set: ConstId,
        elem: RefSlot,
        negate: bool,
        target: u16,
    },
    /// Fused `RefSetContains` + `JumpIfFalse` when result is dead.
    RefSetContainsJumpIfFalse {
        set: RefSlot,
        elem: Reg,
        negate: bool,
        target: u16,
    },
    /// Fused `BorrowSlot` + `RefLen` when borrowed ref is dead.
    SlotLen { dst: Reg, slot: u16, primed: bool },

    /// Finish a direct action as disabled (guard failed).
    ReturnActionFalse,
    /// Immediately deopt to the AST evaluator.
    Deopt,
}

const _: () = assert!(size_of::<Instr>() <= 8, "VM Instr must fit in <= 8 bytes");

/// Compiled flat register bytecode program.
#[derive(Debug)]
pub struct VmProgram {
    /// Shared atom, universe, field, and layout pools.
    pub shared: Arc<VmShared>,
    /// Flat validated instruction stream (`len <= MAX_CODE_LEN`).
    pub code: Box<[Instr]>,
    /// Constant 64-bit bitmasks referenced by `LoadBitset`.
    pub bitsets: Box<[u64]>,
    /// Constant boxed values referenced by `LoadConstBox` / `BorrowConst`.
    pub consts: Box<[Value]>,
    /// Pre-materialized constant domains in exact `Bindings` order.
    pub const_domains: Box<[Arc<[Value]>]>,
    /// Parameterized constant-domain tables indexed by an outer integer loop variable.
    pub const_domain_tables: Box<[ConstDomainTable]>,
    /// Stable pure-recursive operator identities referenced by `RecMemoLookup` / `RecMemoStore`.
    pub rec_op_ids: Box<[u64]>,
    /// Stable per-parent/per-target pure call site descriptors `(site_id, return_univ_or_u16_max, is_target)`.
    pub parent_memo_sites: Box<[(u64, u16, bool)]>,
    /// Composite 2-field pairs `(field1, field2)` referenced by `IterSetField2Init`.
    pub field_pairs: Box<[(FieldId, FieldId)]>,
    /// Quorum-record-cover descriptors referenced by `RefQuorumRecordCover`.
    pub quorum_covers: Box<[QuorumRecordCoverSpec]>,
    /// Bitmask of current-state variable slots `0..64` read (`u64::MAX` if `>= 64`).
    pub read_mask: u64,
    /// Bitmask of primed-state variable slots `0..64` read (`u64::MAX` if `>= 64`).
    pub primed_read_mask: u64,
    /// Number of virtual registers used.
    pub num_regs: u8,
    /// Number of borrowed reference slots used (`<= MAX_REFS`).
    pub num_refs: u8,
    /// Number of non-borrowed loop iterators used.
    pub num_iters: u8,
    /// Number of borrowed set-order iterators used (`<= MAX_SET_ITERS`).
    pub num_set_iters: u8,
    /// Number of per-invocation universe-indexed memo tables used (`<= MAX_MEMO_TABLES`).
    pub num_memo_tables: u8,
    /// Whether this program reads primed state variables.
    pub reads_primed: bool,
    /// Adaptive deopt circuit breaker.
    pub breaker: DeoptCircuitBreaker,
}

/// Compiled straight-line `Direct` action program.
#[derive(Debug)]
pub struct VmAction {
    /// Underlying bytecode program emitting updates via `EmitSlot*`.
    pub program: VmProgram,
    /// Entry PC immediately after the leading `fast_first_guard` check (`0` if none).
    pub post_guard_pc: u16,
}

/// Compiled `ExistsDirect` body program parameterized by bound value(s).
#[derive(Debug)]
pub struct VmExistsAction {
    /// Underlying bytecode program receiving bound values in `refs[0..arity]`.
    pub program: VmProgram,
    /// Number of bound value parameters expected.
    pub arity: u8,
}

/// Compiled multi-candidate action program emitting zero or more deltas via `YieldDelta`.
#[derive(Debug)]
pub struct VmMultiAction {
    /// Underlying bytecode program executing outer guards, loops, and `YieldDelta`.
    pub program: VmProgram,
}

struct Bounds<'a> {
    prog: &'a VmProgram,
    code_len: usize,
    regs: usize,
    refs: usize,
    iters: usize,
    set_iters: usize,
}

impl Bounds<'_> {
    fn r(&self, r: Reg) -> bool {
        usize::from(r) < self.regs
    }
    fn rf(&self, s: RefSlot) -> bool {
        usize::from(s) < self.refs
    }
    fn pc(&self, t: u16) -> bool {
        usize::from(t) < self.code_len
    }
    fn u(&self, u: UnivId) -> bool {
        usize::from(u) < self.prog.shared.universes.len()
    }
    fn f(&self, f: FieldId) -> bool {
        usize::from(f) < self.prog.shared.fields.len()
    }
    fn c(&self, c: ConstId) -> bool {
        usize::from(c) < self.prog.consts.len()
    }
    fn b(b: u8) -> bool {
        usize::from(b) < MAX_VEC_BUFS
    }
    fn i(&self, i: u8) -> bool {
        usize::from(i) < self.iters
    }
    fn si(&self, i: u8) -> bool {
        usize::from(i) < self.set_iters
    }
}

/// Validate all jump targets, register bounds, and constant pool indices once at compile time.
#[must_use]
pub(crate) fn validate_program(prog: &VmProgram) -> bool {
    let code_len = prog.code.len();
    if code_len == 0
        || code_len > MAX_CODE_LEN
        || usize::from(prog.num_refs) > MAX_REFS
        || usize::from(prog.num_set_iters) > super::value::MAX_SET_ITERS
    {
        return false;
    }
    if !prog.const_domain_tables.iter().all(|t| {
        t.len > 0
            && usize::from(t.base_dom)
                .checked_add(usize::from(t.len))
                .is_some_and(|end| end <= prog.const_domains.len())
    }) {
        return false;
    }
    let bounds = Bounds {
        prog,
        code_len,
        regs: usize::from(prog.num_regs),
        refs: usize::from(prog.num_refs),
        iters: usize::from(prog.num_iters),
        set_iters: usize::from(prog.num_set_iters),
    };
    if !prog
        .quorum_covers
        .iter()
        .all(|spec| validate_quorum_cover_spec(spec, &bounds))
    {
        return false;
    }
    prog.code
        .iter()
        .all(|&instr| validate_instr(instr, &bounds))
}

fn validate_instr(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::LoadInt { dst, .. }
        | Instr::LoadBool { dst, .. }
        | Instr::LoadSlotScalar { dst, .. }
        | Instr::SlotEqPrimed { dst, .. } => b.r(dst),
        Instr::LoadAtom { dst, atom } => b.r(dst) && b.prog.shared.atoms.get(atom).is_some(),
        Instr::LoadBitset { dst, univ, id } => {
            b.r(dst) && b.u(univ) && usize::from(id) < b.prog.bitsets.len()
        }
        Instr::LoadConstBox { dst, id } => b.r(dst) && b.c(id),
        Instr::LoadSlotBitset { dst, univ, .. } => b.r(dst) && b.u(univ),
        Instr::Move { dst, src }
        | Instr::IntNeg { dst, src }
        | Instr::CheckSymSet { dst, val: src, .. }
        | Instr::BoolNot { dst, src }
        | Instr::BitsetCard { dst, src }
        | Instr::BitsetToBox { dst, src }
        | Instr::BoxLen { dst, target: src }
        | Instr::BoxHead { dst, target: src }
        | Instr::SeqTail { dst, src }
        | Instr::SetCard { dst, src }
        | Instr::SetToRevSeq { dst, src }
        | Instr::MakeSet1 { dst, elem: src }
        | Instr::BigUnion { dst, src } => b.r(dst) && b.r(src),
        Instr::BorrowSlot { dst, .. } => b.rf(dst),
        Instr::BorrowConst { dst, id } => b.rf(dst) && b.c(id),
        Instr::BorrowIndex { dst, base, key }
        | Instr::BorrowTupleAt {
            dst,
            base,
            idx: key,
        } => b.rf(dst) && b.rf(base) && b.r(key),
        Instr::BorrowField { dst, base, field } => b.rf(dst) && b.rf(base) && b.f(field),
        Instr::RefUnboxScalar { dst, src }
        | Instr::RefToBox { dst, src }
        | Instr::RefLen { dst, src }
        | Instr::RefSeqLenOrNeg { dst, src }
        | Instr::RefSeqTail { dst, src }
        | Instr::RefSetCard { dst, src }
        | Instr::RefBigUnion { dst, src }
        | Instr::RefCheckMapLen { dst, src, .. }
        | Instr::RefIsTupleLen { dst, src, .. } => b.r(dst) && b.rf(src),
        Instr::RefCheckFuncDom { dst, src, dom } => b.r(dst) && b.rf(src) && b.c(dom),
        Instr::RefHasField { dst, src, field } => b.r(dst) && b.rf(src) && b.f(field),
        Instr::RefUnboxBitset { dst, src, univ }
        | Instr::RefBigUnionToBitset { dst, src, univ } => b.r(dst) && b.rf(src) && b.u(univ),
        Instr::BigUnionToBitset { dst, src, univ } => b.r(dst) && b.r(src) && b.u(univ),
        Instr::RefHead { dst, src } => b.rf(dst) && b.rf(src),
        Instr::RefQuorumRecordCover { dst, set, spec, .. } => {
            b.r(dst) && b.rf(set) && usize::from(spec) < b.prog.quorum_covers.len()
        }
        Instr::RefSetContains { dst, set, elem, .. }
        | Instr::RefEqVal {
            dst,
            lhs: set,
            rhs: elem,
            ..
        }
        | Instr::RefSeqAppend {
            dst,
            seq: set,
            elem,
        }
        | Instr::RefSetUnionSingleton { dst, set, elem }
        | Instr::RefSetRemoveElem { dst, set, elem } => b.r(dst) && b.rf(set) && b.r(elem),
        _ => validate_alu_compound(instr, b),
    }
}

fn validate_alu_compound(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::RefSetContainsRef { dst, set, elem, .. }
        | Instr::RefEqRef {
            dst,
            lhs: set,
            rhs: elem,
            ..
        } => b.r(dst) && b.rf(set) && b.rf(elem),
        Instr::RefSetContainsPairRef {
            dst,
            set,
            first,
            second,
            ..
        } => b.r(dst) && b.rf(set) && b.rf(first) && b.rf(second),
        Instr::RefSetContainsPair { .. }
        | Instr::RefSetReplaceElem { .. }
        | Instr::RefSetDisjointBigUnionExcept { .. }
        | Instr::SetContainsPair { .. }
        | Instr::SetReplaceElem { .. }
        | Instr::SetDisjointBigUnionExcept { .. } => validate_set_quad_alu(instr, b),
        Instr::FilterEdgesMulti {
            dst,
            verts,
            edges,
            sources,
        }
        | Instr::DagDescendants {
            dst,
            verts,
            edges,
            sources,
            ..
        } => b.r(dst) && b.r(verts) && b.r(edges) && b.r(sources),
        Instr::DagLinInit {
            dag,
            leader,
            base_v,
            base_hit,
        } => b.r(dag) && b.r(leader) && b.r(base_v) && b.pc(base_hit),
        Instr::DagLinIterNext { dst, done } => b.r(dst) && b.pc(done),
        Instr::DagLinMarkLeader { key } => b.r(key),
        Instr::DagLinRun { dst, init_key, .. } => b.r(dst) && b.r(init_key),
        Instr::ChooseUniqueOwner {
            dst,
            family,
            elem,
            miss,
        } => b.r(dst) && b.r(family) && b.r(elem) && b.pc(miss),
        Instr::RefChooseUniqueOwner {
            dst,
            family,
            elem,
            miss,
        } => b.r(dst) && b.rf(family) && b.r(elem) && b.pc(miss),
        _ => validate_reg3_alu(instr, b),
    }
}

fn validate_set_quad_alu(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::RefSetContainsPair {
            dst,
            set,
            first,
            second,
            ..
        }
        | Instr::RefSetReplaceElem {
            dst,
            set,
            remove: first,
            add: second,
        }
        | Instr::RefSetDisjointBigUnionExcept {
            dst,
            family: set,
            set: first,
            skip: second,
            ..
        } => b.r(dst) && b.rf(set) && b.r(first) && b.r(second),
        Instr::SetContainsPair {
            dst,
            set,
            first,
            second,
            ..
        }
        | Instr::SetReplaceElem {
            dst,
            set,
            remove: first,
            add: second,
        }
        | Instr::SetDisjointBigUnionExcept {
            dst,
            set,
            family: first,
            skip: second,
            ..
        } => b.r(dst) && b.r(set) && b.r(first) && b.r(second),
        _ => false,
    }
}

fn validate_reg3_alu(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::IntBin { dst, lhs, rhs, .. }
        | Instr::IntCmp { dst, lhs, rhs, .. }
        | Instr::ValEq { dst, lhs, rhs, .. }
        | Instr::BitsetBin { dst, lhs, rhs, .. }
        | Instr::BitsetSubset { dst, lhs, rhs, .. }
        | Instr::BitsetDisjoint { dst, lhs, rhs, .. }
        | Instr::BoxIndex {
            dst,
            target: lhs,
            key: rhs,
        }
        | Instr::SeqAppend {
            dst,
            seq: lhs,
            elem: rhs,
        }
        | Instr::SeqConcat { dst, lhs, rhs }
        | Instr::SetContains {
            dst,
            set: lhs,
            elem: rhs,
            ..
        }
        | Instr::SetSubset { dst, lhs, rhs, .. }
        | Instr::SetUnionSingleton {
            dst,
            set: lhs,
            elem: rhs,
        }
        | Instr::SetRemoveElem {
            dst,
            set: lhs,
            elem: rhs,
        }
        | Instr::SetBin { dst, lhs, rhs, .. }
        | Instr::SetDisjoint { dst, lhs, rhs, .. }
        | Instr::SetDisjointBigUnion {
            dst,
            set: lhs,
            family: rhs,
            ..
        }
        | Instr::IntRange {
            dst,
            lo: lhs,
            hi: rhs,
        }
        | Instr::MakeTuple2 {
            dst,
            a: lhs,
            b: rhs,
        } => b.r(dst) && b.r(lhs) && b.r(rhs),
        _ => validate_shape_slice(instr, b),
    }
}

fn validate_shape_slice(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::IntInRange { dst, val, lo, hi }
        | Instr::SeqSubSeq {
            dst,
            seq: val,
            lo,
            hi,
        }
        | Instr::Except1 {
            dst,
            base: val,
            key: lo,
            val: hi,
        } => b.r(dst) && b.r(val) && b.r(lo) && b.r(hi),
        Instr::RefSeqSubSeq { dst, seq, lo, hi } => b.r(dst) && b.rf(seq) && b.r(lo) && b.r(hi),
        Instr::CheckRefShape { src, shape, field } => {
            b.rf(src) && (!shape.uses_field() || b.f(field))
        }
        Instr::CheckRegShape { src, shape, field } => {
            b.r(src) && (!shape.uses_field() || b.f(field))
        }
        Instr::CheckSubSeqBounds { seq, lo, hi } => b.rf(seq) && b.r(lo) && b.r(hi),
        Instr::CheckSubSeqLenBounds { len, lo, hi } => b.r(len) && b.r(lo) && b.r(hi),
        Instr::RefSeqSliceEq {
            dst,
            lhs,
            rhs,
            off,
            len,
        } => b.r(dst) && b.rf(lhs) && b.rf(rhs) && b.r(off) && b.r(len),
        Instr::SeqSliceEqRef {
            dst,
            lhs,
            rhs,
            off,
            len,
        } => b.r(dst) && b.r(lhs) && b.rf(rhs) && b.r(off) && b.r(len),
        Instr::SeqSliceEqReg {
            dst,
            lhs,
            rhs,
            off,
            len,
        } => b.r(dst) && b.r(lhs) && b.r(rhs) && b.r(off) && b.r(len),
        Instr::SeqOverlayOuterEq {
            dst,
            target,
            file,
            off,
            dlen,
            fill,
        } => b.r(dst) && b.r(target) && b.r(file) && b.r(off) && b.r(dlen) && b.r(fill),
        Instr::RefSeqEqRegAt { dst, lhs, rhs, off } => {
            b.r(dst) && b.rf(lhs) && b.r(rhs) && b.r(off)
        }
        _ => validate_bitset_except(instr, b),
    }
}

fn validate_bitset_except(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::BitsetTestBit {
            dst,
            set,
            elem,
            univ,
            ..
        }
        | Instr::BitsetSetBit {
            dst,
            set,
            elem,
            univ,
            ..
        } => b.r(dst) && b.r(set) && b.r(elem) && b.u(univ),
        Instr::BoxToBitset { dst, src, univ } => b.r(dst) && b.r(src) && b.u(univ),
        Instr::BitsetInTable {
            dst, set, univ, id, ..
        } => b.r(dst) && b.r(set) && b.u(univ) && usize::from(id) < b.prog.bitsets.len(),
        Instr::BoxField { dst, target, field } => b.r(dst) && b.r(target) && b.f(field),
        Instr::ExceptField {
            dst,
            base,
            field,
            val,
        } => b.r(dst) && b.r(base) && b.f(field) && b.r(val),
        Instr::Except2 {
            dst,
            base,
            k1,
            k2,
            val,
        } => b.r(dst) && b.r(base) && b.r(k1) && b.r(k2) && b.r(val),
        Instr::ExceptFieldIndex {
            dst,
            base,
            field,
            idx,
            val,
        } => b.r(dst) && b.r(base) && b.f(field) && b.r(idx) && b.r(val),
        _ => validate_ref_except(instr, b),
    }
}

fn validate_ref_except(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::RefExcept1 {
            dst,
            base,
            key,
            val,
        } => b.r(dst) && b.rf(base) && b.r(key) && b.r(val),
        Instr::RefExceptField {
            dst,
            base,
            field,
            val,
        } => b.r(dst) && b.rf(base) && b.f(field) && b.r(val),
        Instr::RefExcept2 {
            dst,
            base,
            k1,
            k2,
            val,
        } => b.r(dst) && b.rf(base) && b.r(k1) && b.r(k2) && b.r(val),
        Instr::RefExceptPair {
            dst,
            base,
            k1,
            v1,
            k2,
            v2,
        } => b.r(dst) && b.rf(base) && b.r(k1) && b.r(v1) && b.r(k2) && b.r(v2),
        Instr::RefExceptFieldIndex {
            dst,
            base,
            field,
            idx,
            val,
        } => b.r(dst) && b.rf(base) && b.f(field) && b.r(idx) && b.r(val),
        _ => validate_ctrl_buf(instr, b),
    }
}

fn validate_ctrl_buf(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::VecBufInit { buf } => Bounds::b(buf),
        Instr::VecBufPush { buf, val }
        | Instr::VecBufPushTake { buf, val }
        | Instr::VecBufFinishTuple { dst: val, buf }
        | Instr::VecBufFinishSet { dst: val, buf } => Bounds::b(buf) && b.r(val),
        Instr::VecBufPushRef { buf, src } => Bounds::b(buf) && b.rf(src),
        Instr::VecBufFinishRecord { dst, buf, layout } => {
            b.r(dst) && Bounds::b(buf) && usize::from(layout) < b.prog.shared.record_layouts.len()
        }
        Instr::VecBufFinishFunc { dst, buf, layout } => {
            b.r(dst) && Bounds::b(buf) && usize::from(layout) < b.prog.shared.func_layouts.len()
        }
        Instr::VecBufFinishIntFunc { dst, buf, lo }
        | Instr::VecBufFinishSetUnion { dst, base: lo, buf }
        | Instr::VecBufFoldConcat { dst, base: lo, buf } => b.r(dst) && Bounds::b(buf) && b.r(lo),
        Instr::RefFilterTupleFieldEq {
            dst,
            set,
            target,
            idx,
            ..
        } => b.r(dst) && b.rf(set) && b.r(target) && idx >= 1,
        Instr::IterPowerSetBitsetFilter {
            iter,
            elem,
            has_req,
            ..
        } => b.i(iter) && (!has_req || b.r(elem)),
        Instr::IterPowerSetBitsetExcludeSet { iter, orig: src }
        | Instr::IterPowerSetBitsetMinCard { iter, src, .. }
        | Instr::IterPowerSetBitsetHamming1 {
            iter, center: src, ..
        } => b.i(iter) && b.r(src),
        Instr::IterPowerSetDynGuard { iter, kind, src } => {
            b.i(iter) && (kind == DynPowersetGuard::ExcludeFull || b.r(src))
        }
        Instr::IterPowerSetProjGuard { iter, buf, src, .. } => {
            b.i(iter) && Bounds::b(buf) && b.r(src)
        }
        Instr::Jump { target } | Instr::CallSub { target } => b.pc(target),
        Instr::JumpIfFalse { cond, target } | Instr::JumpIfTrue { cond, target } => {
            b.r(cond) && b.pc(target)
        }
        Instr::JumpIfLazyDone { bit, target } => bit < 64 && b.pc(target),
        Instr::MarkLazyDone { bit } | Instr::ClearLazyDone { bit } => bit < 64,
        _ => validate_iter_emit(instr, b),
    }
}

fn validate_iter_emit(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::IterBitsetInit { iter, set }
        | Instr::IterSetInitBox { iter, src: set, .. }
        | Instr::IterPowerSetInit { iter, src: set } => b.i(iter) && b.r(set),
        Instr::IterPowerSetFilter {
            iter,
            buf,
            univ,
            table,
        } => b.i(iter) && Bounds::b(buf) && b.u(univ) && usize::from(table) < b.prog.bitsets.len(),
        Instr::IterBitsetNext { iter, dst, done }
        | Instr::IterIntNext { iter, dst, done }
        | Instr::IterSetNextBox { iter, dst, done }
        | Instr::IterPowerSetNext { iter, dst, done } => b.i(iter) && b.r(dst) && b.pc(done),
        Instr::IterIntInit { iter, lo, hi } => b.i(iter) && b.r(lo) && b.r(hi),
        Instr::IterConstInit { iter, dom } => {
            b.i(iter) && usize::from(dom) < b.prog.const_domains.len()
        }
        Instr::IterConstTableInit { iter, table, idx } => {
            b.i(iter) && usize::from(table) < b.prog.const_domain_tables.len() && b.r(idx)
        }
        Instr::IterConstNextRef { iter, dst, done } => b.i(iter) && b.rf(dst) && b.pc(done),
        Instr::IterSetInit { iter, src, .. } => b.si(iter) && b.rf(src),
        Instr::IterPairEdgesRefInit {
            iter,
            edges,
            verts,
            key,
            ..
        } => b.si(iter) && b.rf(edges) && b.rf(verts) && b.rf(key),
        Instr::IterSetFieldInit {
            iter,
            set,
            field,
            key,
            ..
        } => b.si(iter) && b.rf(set) && b.f(field) && b.r(key),
        Instr::IterSetField2Init {
            iter,
            set,
            pair,
            key1,
            key2,
            ..
        } => {
            b.si(iter)
                && b.rf(set)
                && b.r(key1)
                && b.r(key2)
                && b.prog
                    .field_pairs
                    .get(usize::from(pair))
                    .is_some_and(|&(f1, f2)| b.f(f1) && b.f(f2))
        }
        Instr::IterSetNextRef { iter, dst, done } => b.si(iter) && b.rf(dst) && b.pc(done),
        Instr::EmitSlot { val, .. }
        | Instr::EmitSlotUnionSingleton { elem: val, .. }
        | Instr::SetRepeat { count: val }
        | Instr::Return { src: val } => b.r(val),
        Instr::RetSub
        | Instr::YieldDelta
        | Instr::ResetDelta
        | Instr::ReturnActionOk
        | Instr::ReturnActionFalse
        | Instr::Deopt => true,
        _ => validate_memo_instr(instr, b),
    }
}

fn validate_memo_instr(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::RecMemoLookup {
            dst,
            arg0,
            arg1,
            site,
            miss,
        } => {
            b.r(dst)
                && b.r(arg0)
                && b.r(arg1)
                && usize::from(site) < b.prog.rec_op_ids.len()
                && b.pc(miss)
        }
        Instr::RecMemoStore {
            val,
            arg0,
            arg1,
            site,
        } => b.r(val) && b.r(arg0) && b.r(arg1) && usize::from(site) < b.prog.rec_op_ids.len(),
        Instr::MemoLoad {
            dst,
            idx,
            table,
            miss,
        } => b.r(dst) && b.r(idx) && table < b.prog.num_memo_tables && b.pc(miss),
        Instr::MemoStore { val, idx, table } => {
            b.r(val) && b.r(idx) && table < b.prog.num_memo_tables
        }
        Instr::UnivIdx { dst, src, univ } => b.r(dst) && b.r(src) && b.u(univ),
        Instr::IterConstIdx { dst, iter } => b.r(dst) && b.i(iter),
        Instr::ParentMemoLoad {
            dst,
            key,
            site,
            miss,
        } => {
            b.r(dst) && b.r(key) && usize::from(site) < b.prog.parent_memo_sites.len() && b.pc(miss)
        }
        Instr::ParentMemoStore { val, key, site } => {
            b.r(val) && b.r(key) && usize::from(site) < b.prog.parent_memo_sites.len()
        }
        Instr::ValueMemoLoad {
            dst,
            key,
            site,
            miss,
        } => {
            b.r(dst)
                && b.rf(key)
                && usize::from(site) < b.prog.parent_memo_sites.len()
                && b.pc(miss)
        }
        Instr::ValueMemoStore { val, key, site } => {
            b.r(val) && b.rf(key) && usize::from(site) < b.prog.parent_memo_sites.len()
        }
        _ => validate_superinstr(instr, b),
    }
}

fn validate_superinstr(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::BorrowSlotIndex { dst, key, .. } => b.rf(dst) && b.r(key),
        Instr::BorrowSlotIndexUnbox { dst, key, .. } => b.r(dst) && b.r(key),
        Instr::BorrowSlotIndexFieldUnbox {
            dst, key, field, ..
        } => b.r(dst) && b.r(key) && b.f(field),
        Instr::BorrowIndexUnbox { dst, base, key } => b.r(dst) && b.rf(base) && b.r(key),
        Instr::BorrowFieldUnbox { dst, base, field } => b.r(dst) && b.rf(base) && b.f(field),
        Instr::BorrowIndexFieldUnbox {
            dst,
            base,
            key,
            field,
        } => b.r(dst) && b.rf(base) && b.r(key) && b.f(field),
        Instr::BoxIndexField {
            dst,
            target,
            key,
            field,
        } => b.r(dst) && b.r(target) && b.r(key) && b.f(field),
        Instr::RefFieldEqIntJumpIfFalse {
            dst,
            base,
            field,
            target,
            ..
        } => b.r(dst) && b.rf(base) && b.f(field) && b.pc(target),
        Instr::RefFieldEqValJumpIfFalse {
            dst,
            base,
            field,
            rhs,
            target,
            ..
        } => b.r(dst) && b.rf(base) && b.f(u16::from(field)) && b.r(rhs) && b.pc(target),
        Instr::RefEqValJumpIfFalse {
            dst,
            lhs,
            rhs,
            target,
            ..
        } => b.r(dst) && b.rf(lhs) && b.r(rhs) && b.pc(target),
        Instr::ValEqJumpIfFalse {
            dst,
            lhs,
            rhs,
            target,
            ..
        }
        | Instr::IntCmpJumpIfFalse {
            dst,
            lhs,
            rhs,
            target,
            ..
        } => b.r(dst) && b.r(lhs) && b.r(rhs) && b.pc(target),
        Instr::BitsetTestJumpIfFalse {
            set,
            elem,
            univ,
            target,
            ..
        } => b.r(set) && b.r(elem) && b.u(univ) && b.pc(target),
        other => validate_imm_superinstr(other, b),
    }
}

fn validate_imm_superinstr(instr: Instr, b: &Bounds<'_>) -> bool {
    match instr {
        Instr::IntBinImm { dst, lhs, .. } | Instr::BoxIndexImm { dst, base: lhs, .. } => {
            b.r(dst) && b.r(lhs)
        }
        Instr::IntCmpImmJumpIfFalse { lhs, target, .. }
        | Instr::ValEqIntJumpIfFalse { lhs, target, .. } => b.r(lhs) && b.pc(target),
        Instr::ValEqConstJumpIfFalse {
            lhs, id, target, ..
        } => b.r(lhs) && b.c(id) && b.pc(target),
        Instr::RefEqConstJumpIfFalse {
            lhs, id, target, ..
        } => b.rf(lhs) && b.c(id) && b.pc(target),
        Instr::BorrowIndexImmUnbox { dst, base, .. } => b.r(dst) && b.rf(base),
        Instr::RefSetContainsRefJumpIfFalse {
            set, elem, target, ..
        } => b.rf(set) && b.rf(elem) && b.pc(target),
        Instr::RefInConstSetJumpIfFalse {
            set, elem, target, ..
        } => b.c(set) && b.rf(elem) && b.pc(target),
        Instr::RefSetContainsJumpIfFalse {
            set, elem, target, ..
        } => b.rf(set) && b.r(elem) && b.pc(target),
        Instr::SlotLen { dst, .. } => b.r(dst),
        _ => false,
    }
}
