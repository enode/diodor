//! Typed register values, atom pools, 64-element universes, and thread-local
//! scratch buffers for the Tier 2 register bytecode VM.

mod index_builders;
pub(crate) use index_builders::{
    RecordSchemaMatch, fast_scalar_eq_same_kind, record_match_domain_and_kinds,
    record_scalar_kind_u8, record_schema_sig,
};
mod runtime;
mod universe;
mod update_cache;
mod update_cache_ops;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use diodor_values::{FastHashMap, FunctionLayout, ModelType, RecordLayout, Value};

/// What the result of a set operation is for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetUse {
    /// Any use.
    Value,
    /// Only to test an item.
    Test,
    /// A definition in `LET`, which can be used to test an item.
    Named,
    /// Only to read its elements.
    Elements,
    /// `lhs` is a filter over `rhs`, and the result is `lhs`, held as TLC holds
    /// it.
    Filter,
}

pub(crate) use runtime::{
    BitsetBoxCache, DynamicPowersetFilter, IterState, ParentMemoVal, ProjectedPowersetFilter,
    VmScratch,
};
pub(crate) use universe::Universe;
pub(crate) use update_cache::{
    BITSET_FAMILY_INLINE_MEMBERS, CachedSetIdxOrder, DagLinState, FamilyCovIndexEntry,
    PairEdgeIndexEntry, PairSrcUnorderedEntry, RecordSetIndexEntry, VertLookup, VmUpdateCache,
    fast_val_tag,
};

/// Register index (`0..256`).
pub(crate) type Reg = u8;
/// Borrowed compound reference slot index (`0..16`).
pub(crate) type RefSlot = u8;
/// Constant value table index.
pub(crate) type ConstId = u16;
/// Bitset universe table index.
pub(crate) type UnivId = u16;
/// Record field name table index.
pub(crate) type FieldId = u16;
/// Record or function layout table index.
pub(crate) type LayoutId = u16;

/// Maximum number of virtual registers per VM program.
pub(crate) const MAX_REGS: usize = 256;
/// Maximum number of stack-borrowed compound reference slots.
pub(crate) const MAX_REFS: usize = 48;
/// Maximum number of simultaneous borrowed set-order iterators on the stack.
pub(crate) const MAX_SET_ITERS: usize = 4;
/// Maximum number of reusable compound builder buffers per worker.
pub(crate) const MAX_VEC_BUFS: usize = 16;
/// Maximum number of per-invocation universe-indexed memo tables per VM program.
pub(crate) const MAX_MEMO_TABLES: usize = 16;
const PARENT_MEMO_SIZE: usize = 512;
const PARENT_MEMO_MASK: usize = PARENT_MEMO_SIZE - 1;
/// Maximum number of bytecode instructions per VM program.
pub(crate) const MAX_CODE_LEN: usize = 4096;
/// Default back-edge and subroutine-call budget before deopting to the AST evaluator.
pub(crate) const DEFAULT_VM_BUDGET: u32 = 100_000;

const BITSET_CACHE_SIZE: usize = 512;
const BITSET_CACHE_MASK: usize = BITSET_CACHE_SIZE - 1;
const UPDATE_CACHE_SIZE: usize = 4096;
const UPDATE_CACHE_MASK: usize = UPDATE_CACHE_SIZE - 1;
const INT_NESTED_CACHE_SIZE: usize = 2048;
const INT_NESTED_CACHE_MASK: usize = INT_NESTED_CACHE_SIZE - 1;
const OP_CACHE_SIZE: usize = 2048;
const OP_CACHE_MASK: usize = OP_CACHE_SIZE - 1;
const BUILD_CACHE_SIZE: usize = 2048;
const BUILD_CACHE_MASK: usize = BUILD_CACHE_SIZE - 1;
const TUPLE2_CACHE_SIZE: usize = 2048;
const TUPLE2_CACHE_MASK: usize = TUPLE2_CACHE_SIZE - 1;
const SET1_CACHE_SIZE: usize = 1024;
const SET1_CACHE_MASK: usize = SET1_CACHE_SIZE - 1;
const DAG_MASK_CACHE_SIZE: usize = 512;
const DAG_MASK_CACHE_MASK: usize = DAG_MASK_CACHE_SIZE - 1;
const REC_MEMO_SIZE: usize = 4096;
const REC_MEMO_MASK: usize = REC_MEMO_SIZE - 1;
const SET_ORDER_CACHE_SIZE: usize = 256;
const SET_ORDER_CACHE_MASK: usize = SET_ORDER_CACHE_SIZE - 1;
const PAIR_EDGE_CACHE_SIZE: usize = 64;
const PAIR_EDGE_CACHE_MASK: usize = PAIR_EDGE_CACHE_SIZE - 1;
const DAG_REACH_CACHE_SIZE: usize = 64;
const DAG_REACH_CACHE_MASK: usize = DAG_REACH_CACHE_SIZE - 1;
pub(crate) const FIELD_HINT_CACHE_SIZE: usize = 1024;
pub(crate) const FIELD_HINT_CACHE_MASK: usize = FIELD_HINT_CACHE_SIZE - 1;
pub(crate) const MAX_BUILD_CACHE_ARITY: usize = 6;

static NEXT_SHARED_ID: AtomicU64 = AtomicU64::new(1);

/// Unboxed or boxed runtime value stored in a VM virtual register.
#[derive(Clone, Debug)]
pub enum RegVal {
    /// Uninitialized register slot.
    Empty,
    /// Signed 32-bit TLC integer.
    Int(i32),
    /// TLC Boolean.
    Bool(bool),
    /// Interned string or model value atom ID in [`VmShared::atoms`].
    Atom(u32),
    /// Compact 64-bit subset bitmask over universe `univ` in [`VmShared::universes`].
    Bitset64 {
        /// Universe index in [`VmShared::universes`].
        univ: UnivId,
        /// Bitmask in exact `Enumeration::Bindings` element order.
        bits: u64,
    },
    /// General heap-backed TLC [`Value`].
    Boxed(Value),
}

/// Pure `Copy`, zero-`Drop`-glue scalar/bitset register value.
///
/// Heap-backed [`Value`]s live in a separate side bank inside [`RegFile`] so
/// writing `Int`/`Bool`/`Atom`/`Bitset64` never runs conditional `Arc::drop`
/// glue.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ScalarReg {
    /// Uninitialized register slot.
    Empty,
    /// Signed 32-bit TLC integer.
    Int(i32),
    /// TLC Boolean.
    Bool(bool),
    /// Interned string or model value atom ID in [`VmShared::atoms`].
    Atom(u32),
    /// Compact 64-bit subset bitmask over universe `univ` in [`VmShared::universes`].
    Bitset64 {
        /// Universe index in [`VmShared::universes`].
        univ: UnivId,
        /// Bitmask in exact `Enumeration::Bindings` element order.
        bits: u64,
    },
    /// Concrete [`Value`] stored at the matching index in [`RegFile::boxed`].
    Boxed,
}

/// Split virtual register file: L1-hot `Copy` scalar/bitset bank plus a
/// dirty-bitmask-tracked side bank for `Boxed(Value)` slots.
#[derive(Debug)]
pub(crate) struct RegFile {
    scalars: Box<[ScalarReg; MAX_REGS]>,
    boxed: Box<[Option<Value>; MAX_REGS]>,
    boxed_dirty: [u64; 4],
}

impl Default for RegFile {
    fn default() -> Self {
        Self {
            scalars: Box::new([ScalarReg::Empty; MAX_REGS]),
            boxed: Box::new(std::array::from_fn(|_| None)),
            boxed_dirty: [0; 4],
        }
    }
}

impl RegFile {
    /// Read the `Copy` scalar/bitset tag & payload for register `reg`.
    #[inline]
    #[must_use]
    pub(crate) fn get(&self, reg: u8) -> ScalarReg {
        self.scalars[usize::from(reg)]
    }

    /// Borrow the boxed [`Value`] stored at register `reg` (valid when `get(reg)` is `Boxed`).
    #[inline]
    #[must_use]
    pub(crate) fn get_boxed(&self, reg: u8) -> Option<&Value> {
        self.boxed[usize::from(reg)].as_ref()
    }

    /// Write a `Copy` scalar/bitset value without touching `boxed` or running `Drop` glue.
    #[inline]
    pub(crate) fn set_scalar(&mut self, dst: u8, val: ScalarReg) {
        self.scalars[usize::from(dst)] = val;
    }

    /// Write an `Int` register without running `Drop` glue.
    #[inline]
    pub(crate) fn set_int(&mut self, dst: u8, val: i32) {
        self.scalars[usize::from(dst)] = ScalarReg::Int(val);
    }

    /// Write a `Bool` register without running `Drop` glue.
    #[inline]
    pub(crate) fn set_bool(&mut self, dst: u8, val: bool) {
        self.scalars[usize::from(dst)] = ScalarReg::Bool(val);
    }

    /// Write an `Atom` register without running `Drop` glue.
    #[inline]
    pub(crate) fn set_atom(&mut self, dst: u8, val: u32) {
        self.scalars[usize::from(dst)] = ScalarReg::Atom(val);
    }

    /// Write a `Bitset64` register without running `Drop` glue.
    #[inline]
    pub(crate) fn set_bitset(&mut self, dst: u8, univ: UnivId, bits: u64) {
        self.scalars[usize::from(dst)] = ScalarReg::Bitset64 { univ, bits };
    }

    /// Write a `Boxed(Value)` register and mark its dirty bit in `boxed_dirty`.
    #[inline]
    pub(crate) fn set_boxed(&mut self, dst: u8, val: Value) {
        let idx = usize::from(dst);
        self.scalars[idx] = ScalarReg::Boxed;
        self.boxed[idx] = Some(val);
        self.boxed_dirty[idx >> 6] |= 1_u64 << (idx & 63);
    }

    /// Write an arbitrary [`RegVal`] into register `dst`.
    #[inline]
    pub(crate) fn set_reg_val(&mut self, dst: u8, val: RegVal) {
        match val {
            RegVal::Empty => self.set_scalar(dst, ScalarReg::Empty),
            RegVal::Int(n) => self.set_int(dst, n),
            RegVal::Bool(b) => self.set_bool(dst, b),
            RegVal::Atom(id) => self.set_atom(dst, id),
            RegVal::Bitset64 { univ, bits } => self.set_bitset(dst, univ, bits),
            RegVal::Boxed(v) => self.set_boxed(dst, v),
        }
    }

    /// Copy register `src` to `dst` with zero `Drop`/`Arc` overhead on the scalar fast path.
    #[inline]
    pub(crate) fn copy_reg(&mut self, dst: u8, src: u8) {
        let s = self.scalars[usize::from(src)];
        self.scalars[usize::from(dst)] = s;
        if matches!(s, ScalarReg::Boxed) {
            self.copy_boxed_slow(dst, src);
        }
    }

    #[inline(never)]
    fn copy_boxed_slow(&mut self, dst: u8, src: u8) {
        if let Some(v) = self.boxed[usize::from(src)].clone() {
            let d = usize::from(dst);
            self.boxed[d] = Some(v);
            self.boxed_dirty[d >> 6] |= 1_u64 << (d & 63);
        }
    }

    /// Unbox `val` directly into `dst` without constructing an intermediate `RegVal`.
    #[inline]
    pub(crate) fn store_unboxed(&mut self, dst: u8, val: &Value, shared: &VmShared) {
        if let Some(n) = val.as_int() {
            self.set_int(dst, n);
            return;
        }
        if let Some(b) = val.as_bool() {
            self.set_bool(dst, b);
            return;
        }
        self.store_unboxed_slow(dst, val, shared);
    }

    #[inline(never)]
    fn store_unboxed_slow(&mut self, dst: u8, val: &Value, shared: &VmShared) {
        if let Some(atom) = shared.atoms.lookup_value(val) {
            self.set_atom(dst, atom);
            return;
        }
        self.set_boxed(dst, val.clone());
    }

    /// Clone register `reg` out as a [`RegVal`].
    #[inline]
    #[must_use]
    pub(crate) fn get_reg_val(&self, reg: u8) -> RegVal {
        match self.scalars[usize::from(reg)] {
            ScalarReg::Empty => RegVal::Empty,
            ScalarReg::Int(n) => RegVal::Int(n),
            ScalarReg::Bool(b) => RegVal::Bool(b),
            ScalarReg::Atom(id) => RegVal::Atom(id),
            ScalarReg::Bitset64 { univ, bits } => RegVal::Bitset64 { univ, bits },
            ScalarReg::Boxed => self.boxed[usize::from(reg)]
                .clone()
                .map_or(RegVal::Empty, RegVal::Boxed),
        }
    }

    /// Take register `reg` out as a [`RegVal`], leaving `Empty`.
    #[inline]
    pub(crate) fn take_reg_val(&mut self, reg: u8) -> RegVal {
        let idx = usize::from(reg);
        let s = self.scalars[idx];
        self.scalars[idx] = ScalarReg::Empty;
        match s {
            ScalarReg::Empty => RegVal::Empty,
            ScalarReg::Int(n) => RegVal::Int(n),
            ScalarReg::Bool(b) => RegVal::Bool(b),
            ScalarReg::Atom(id) => RegVal::Atom(id),
            ScalarReg::Bitset64 { univ, bits } => RegVal::Bitset64 { univ, bits },
            ScalarReg::Boxed => {
                self.boxed_dirty[idx >> 6] &= !(1_u64 << (idx & 63));
                self.boxed[idx].take().map_or(RegVal::Empty, RegVal::Boxed)
            }
        }
    }

    /// Clear all scalar registers and only the dirty `boxed` slots.
    pub(crate) fn clear(&mut self) {
        self.scalars.fill(ScalarReg::Empty);
        for (word_idx, word) in self.boxed_dirty.iter_mut().enumerate() {
            let mut mask = *word;
            if mask == 0 {
                continue;
            }
            *word = 0;
            let base = word_idx << 6;
            while mask != 0 {
                let bit = usize::try_from(mask.trailing_zeros()).unwrap_or(0);
                mask &= mask - 1;
                self.boxed[base + bit] = None;
            }
        }
    }
}

/// Kind tag for an interned scalar atom so heterogeneous or mismatched-type
/// equality deopts cleanly for exact TLC `ModelTypeMismatch` parity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AtomKind {
    /// A TLC string value.
    String,
    /// An untyped TLC model value.
    UntypedModel,
    /// A typed TLC model value with its single-char type prefix.
    TypedModel(char),
}

/// One interned string or model value entry in [`AtomPool`].
#[derive(Clone, Debug)]
pub struct AtomEntry {
    /// Concrete boxed value representation.
    pub value: Value,
    /// Scalar atom kind for fast equality validation.
    pub kind: AtomKind,
    /// Process-global canonical text ID (`0` if unindexed).
    pub canon_id: u32,
}

const MAX_ATOM_CANON_SPAN: usize = 4096;
const MAX_UNIV_CANON_SPAN: usize = 512;

/// Deduplicated table of string and model value atoms used by a VM program.
#[derive(Debug, Default)]
pub struct AtomPool {
    entries: Vec<AtomEntry>,
    strings: FastHashMap<Arc<str>, u32>,
    models: FastHashMap<Arc<str>, u32>,
    canon_base: u32,
    canon_dense: Vec<u32>,
    canon_overflow: FastHashMap<u32, u32>,
    has_unindexed: bool,
}

impl AtomPool {
    /// Intern a concrete string or model [`Value`], returning its atom ID.
    pub fn intern_value(&mut self, value: &Value) -> Option<u32> {
        if let Some(s) = value.as_str() {
            return Some(self.intern_str(s));
        }
        if let Some(name) = value.model_name() {
            return Some(self.intern_model(name, value));
        }
        None
    }

    /// Intern a string spelling, returning its atom ID.
    pub fn intern_str(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.strings.get(s) {
            return id;
        }
        let id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let key: Arc<str> = Arc::from(s);
        let value = Value::string(s);
        let canon_id = value.canon_id().unwrap_or(0);
        self.record_canon_id(canon_id, id);
        self.entries.push(AtomEntry {
            value,
            kind: AtomKind::String,
            canon_id,
        });
        self.strings.insert(key, id);
        id
    }

    fn intern_model(&mut self, name: &str, value: &Value) -> u32 {
        if let Some(&id) = self.models.get(name) {
            return id;
        }
        let id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let kind = match value.model_type() {
            Some(ModelType::Typed(ch)) => AtomKind::TypedModel(ch),
            _ => AtomKind::UntypedModel,
        };
        let key: Arc<str> = Arc::from(name);
        let canon_id = value.canon_id().unwrap_or(0);
        self.record_canon_id(canon_id, id);
        self.entries.push(AtomEntry {
            value: value.clone(),
            kind,
            canon_id,
        });
        self.models.insert(key, id);
        id
    }

    fn record_canon_id(&mut self, cid: u32, id: u32) {
        if cid == 0 {
            self.has_unindexed = true;
            return;
        }
        let Some(encoded) = id.checked_add(1) else {
            self.canon_overflow.insert(cid, id);
            return;
        };
        if self.canon_dense.is_empty() {
            self.canon_base = cid;
            self.canon_dense.push(encoded);
            return;
        }
        if cid >= self.canon_base {
            let off = usize::try_from(cid - self.canon_base).unwrap_or(usize::MAX);
            if off < MAX_ATOM_CANON_SPAN {
                if off >= self.canon_dense.len() {
                    self.canon_dense.resize(off + 1, 0);
                }
                self.canon_dense[off] = encoded;
                return;
            }
        } else {
            let shift = usize::try_from(self.canon_base - cid).unwrap_or(usize::MAX);
            if shift.saturating_add(self.canon_dense.len()) <= MAX_ATOM_CANON_SPAN {
                let mut grown = vec![0_u32; shift + self.canon_dense.len()];
                grown[shift..].copy_from_slice(&self.canon_dense);
                grown[0] = encoded;
                self.canon_base = cid;
                self.canon_dense = grown;
                return;
            }
        }
        self.canon_overflow.insert(cid, id);
    }

    /// Look up the atom ID of a concrete string or model [`Value`] without allocating.
    #[inline]
    #[must_use]
    pub fn lookup_value(&self, value: &Value) -> Option<u32> {
        if let Some(cid) = value.canon_id() {
            if let Some(off) = cid.checked_sub(self.canon_base)
                && let Some(&slot) = usize::try_from(off)
                    .ok()
                    .and_then(|idx| self.canon_dense.get(idx))
                && slot != 0
            {
                return Some(slot - 1);
            }
            if !self.canon_overflow.is_empty()
                && let Some(&id) = self.canon_overflow.get(&cid)
            {
                return Some(id);
            }
            if !self.has_unindexed {
                return None;
            }
        }
        if let Some(s) = value.as_str() {
            return self.strings.get(s).copied();
        }
        if let Some(name) = value.model_name() {
            return self.models.get(name).copied();
        }
        None
    }

    /// Borrow an interned [`AtomEntry`] by ID.
    #[inline]
    #[must_use]
    pub fn get(&self, id: u32) -> Option<&AtomEntry> {
        usize::try_from(id)
            .ok()
            .and_then(|idx| self.entries.get(idx))
    }

    /// Borrow the boxed [`Value`] for an atom ID.
    #[inline]
    #[must_use]
    pub fn value(&self, id: u32) -> Option<&Value> {
        self.get(id).map(|entry| &entry.value)
    }

    /// Whether two distinct atom IDs can be declared unequal (`false`) in TLC
    /// without raising `Incompatible` or `ModelTypeMismatch`.
    #[inline]
    #[must_use]
    pub fn can_compare_eq_fast(&self, a: u32, b: u32) -> bool {
        if a == b {
            return true;
        }
        let (Some(ea), Some(eb)) = (self.get(a), self.get(b)) else {
            return false;
        };
        match (ea.kind, eb.kind) {
            (AtomKind::String, AtomKind::String)
            | (AtomKind::UntypedModel, AtomKind::UntypedModel | AtomKind::TypedModel(_))
            | (AtomKind::TypedModel(_), AtomKind::UntypedModel) => true,
            (AtomKind::TypedModel(x), AtomKind::TypedModel(y)) => x == y,
            _ => false,
        }
    }
}

/// Shared immutable pools referenced by one or more compiled VM programs.
#[derive(Debug)]
pub struct VmShared {
    /// Unique identifier for worker-local cache keying.
    pub id: u64,
    /// Interned string and model value atoms.
    pub atoms: AtomPool,
    /// Homogeneous `<= 64`-element universes.
    pub universes: Box<[Universe]>,
    /// Record field names referenced by bytecode.
    pub fields: Box<[Arc<str>]>,
    /// Pre-interned string [`Value`]s parallel to [`Self::fields`] for pointer-fast field lookup.
    pub field_vals: Box<[Value]>,
    /// Pre-validated record construction layouts.
    pub record_layouts: Box<[RecordLayout]>,
    /// Pre-validated constant-domain function construction layouts.
    pub func_layouts: Box<[FunctionLayout]>,
}

impl VmShared {
    /// Allocate a fresh unique shared pool ID.
    #[must_use]
    pub fn next_id() -> u64 {
        NEXT_SHARED_ID.fetch_add(1, Ordering::Relaxed)
    }
}
