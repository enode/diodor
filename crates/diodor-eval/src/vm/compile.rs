//! Pure AST-to-register-bytecode compiler for the Tier 2 VM.

pub(super) mod analysis;
mod calls;
mod direct;
mod emit;
mod expr;
mod ops;

use std::rc::Rc;
use std::sync::Arc;

use diodor_syntax::{Expr, LocalDefinition};
use diodor_values::{Enumeration, FunctionLayout, Kind, Native, RecordLayout, Value};

use crate::builtins::Builtin;
use crate::environment::{Environment, OperatorClosure, Parameter, Scope, Target};
use crate::relation::compiled::DirectOp;

use super::ir::{
    ConstDomainTable, DeoptCircuitBreaker, Instr, VmAction, VmExistsAction, VmMultiAction,
    VmProgram, validate_program,
};
use super::value::{
    AtomPool, FieldId, MAX_REFS, MAX_REGS, RefSlot, Reg, UnivId, Universe, VmShared,
};

use analysis::{scan_code_slot_masks, union_slot_masks};
pub(super) use analysis::{should_unroll_quantifier_body, strip_group};
pub(super) use emit::fits_mask;

pub(in crate::vm) const MAX_INLINE_DEPTH: usize = 24;
const MAX_CONST_DOMAIN_ELEMS: usize = 128;
const MAX_PURE_SUBS: usize = 10;

#[derive(Clone)]
pub(super) enum PureSubArg {
    Const(Value),
    Slot(usize),
    SlotIndex { slot: usize, key: Value },
}

impl PureSubArg {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => a.same_representation(b),
            (Self::Slot(a), Self::Slot(b)) => a == b,
            (Self::SlotIndex { slot: s1, key: k1 }, Self::SlotIndex { slot: s2, key: k2 }) => {
                s1 == s2 && k1.same_representation(k2)
            }
            _ => false,
        }
    }
}

pub(super) enum PureSubKind<'ast, 'src> {
    ZeroArg {
        slot: usize,
        op: OperatorClosure<'ast, 'src>,
    },
    Call1 {
        op_key: usize,
        op: OperatorClosure<'ast, 'src>,
        arg: PureSubArg,
    },
}

pub(super) struct PureOpStub<'ast, 'src> {
    kind: PureSubKind<'ast, 'src>,
    primed: bool,
    bit: u8,
    reg: Reg,
    sub_pc: Option<u16>,
    pub(super) call_pcs: Vec<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ElemScalarClass {
    Int,
    Bool,
    String,
    UntypedModel,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SeqLenSpec {
    Const(i32),
    Reg(Reg),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ElemShape {
    Scalar(ElemScalarClass),
    RecordSingleSeq {
        field: FieldId,
        len: SeqLenSpec,
        elem: ElemScalarClass,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum RegTy {
    Int,
    Bool,
    Atom,
    Bitset(UnivId),
    Boxed,
    Any,
}

#[derive(Clone)]
pub(super) enum LocalVal<'ast, 'src> {
    Reg(Reg, RegTy),
    Ref(RefSlot),
    Const(Value),
    Lazy {
        bit: u8,
        reg: Reg,
        expr: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        snap: Rc<[(&'src str, Self)]>,
        stack: Rc<[usize]>,
        primed: bool,
    },
    Memo {
        table: u8,
        deps: Rc<[super::compile_compound::memo::FiniteLoopInfo<'src>]>,
        expr: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        snap: Rc<[(&'src str, Self)]>,
        stack: Rc<[usize]>,
    },
    Ast {
        expr: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        snap: Rc<[(&'src str, Self)]>,
        stack: Rc<[usize]>,
        primed: bool,
    },
    Op {
        closure: OperatorClosure<'ast, 'src>,
        snap: Rc<[(&'src str, Self)]>,
    },
}

pub(super) struct ExprCseEntry<'ast, 'src> {
    pub(super) expr: &'ast Expr<'src>,
    pub(super) primed: bool,
    pub(super) locals_len: usize,
    pub(super) inline_depth: usize,
    pub(super) reg: Reg,
    pub(super) ty: RegTy,
}

/// What a program does with the constants that are compiled now.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ConstUse {
    /// They can become part of a state.
    Kept,
    /// An item is tested against them.
    Tested,
}

pub(super) struct VmCompiler<'env, 'order, 'ast, 'src> {
    pub(super) env: &'env Environment<'ast, 'src>,
    pub(super) native: Native<'order>,
    pub(super) allow_primed: bool,
    pub(super) in_action: bool,
    pub(super) code: Vec<Instr>,
    pub(super) atoms: AtomPool,
    pub(super) universes: Vec<Universe>,
    pub(super) fields: Vec<Arc<str>>,
    pub(super) record_layouts: Vec<RecordLayout>,
    pub(super) func_layouts: Vec<FunctionLayout>,
    pub(super) bitsets: Vec<u64>,
    pub(super) consts: Vec<Value>,
    pub(super) const_domains: Vec<Arc<[Value]>>,
    pub(super) const_domain_tables: Vec<ConstDomainTable>,
    pub(super) rec_op_ids: Vec<u64>,
    pub(super) parent_memo_sites: Vec<(u64, u16, bool)>,
    pub(super) field_pairs: Vec<(FieldId, FieldId)>,
    pub(super) quorum_covers: Vec<super::ir::QuorumRecordCoverSpec>,
    pub(super) int_loop_bounds: Vec<(&'src str, Reg, i32, i32)>,
    pub(super) ref_shapes: Vec<(RefSlot, ElemShape)>,
    pub(super) ref_subset_univs: Vec<(RefSlot, UnivId)>,
    pub(super) read_mask: u64,
    pub(super) primed_read_mask: u64,
    pub(super) reads_primed: bool,
    pub(super) next_reg: u8,
    pub(super) max_reg: u8,
    pub(super) next_pinned: u8,
    pub(super) next_ref: u8,
    pub(super) max_ref: u8,
    pub(super) next_iter: u8,
    pub(super) next_set_iter: u8,
    pub(super) max_set_iter: u8,
    pub(super) next_vec_buf: u8,
    pub(super) max_vec_buf: u8,
    pub(super) next_lazy_bit: u8,
    pub(super) next_pure_lazy_bit: u8,
    pub(super) next_memo_table: u8,
    pub(super) loop_depth: u8,
    pub(super) sub_depth: u8,
    pub(super) loop_vars: Vec<super::compile_compound::memo::LoopVarEntry<'src>>,
    pub(super) pure_ops: Vec<PureOpStub<'ast, 'src>>,
    pub(super) locals: Vec<(&'src str, LocalVal<'ast, 'src>)>,
    pub(super) at_val: Option<(Reg, RegTy)>,
    pub(super) at_ref: Option<RefSlot>,
    pub(super) fail_target: Option<u16>,
    pub(super) iter_emits: u16,
    pub(super) outer_loop_var: Option<&'src str>,
    pub(super) outer_loop_univ: Option<UnivId>,
    pub(super) call_stack: Vec<usize>,
    pub(super) inline_depth: usize,
    pub(super) unordered_set_iter: UnorderedIterState,
    /// The order of constant domains. `CHOOSE` takes elements in normalized
    /// order.
    pub(super) domain_order: Enumeration,
    pub(super) const_use: ConstUse,
    pub(super) enabled_primed: Option<Vec<(usize, Reg)>>,
    pub(super) expr_cse: Vec<ExprCseEntry<'ast, 'src>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum UnorderedIterState {
    Disabled,
    Allowed,
    Used,
}

pub(super) fn compile_expr_program<'ast, 'src>(
    expr: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
    allow_primed: bool,
    _expect_bool: bool,
) -> Option<VmProgram> {
    let mut c = VmCompiler::new(env, native, allow_primed, false);
    c.seed_universes();
    let (res, _) = c.compile_expr(expr, scope, false)?;
    c.emit(Instr::Return { src: res })?;
    c.finish()
}

pub(super) fn compile_predicate_with_params_program<'ast, 'src>(
    expr: &'ast Expr<'src>,
    param_names: &[&'src str],
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    if param_names.is_empty() || param_names.len() >= MAX_REFS / 2 {
        return None;
    }
    let mut c = VmCompiler::new(env, native, false, false);
    c.seed_universes();
    for &name in param_names {
        let slot = c.alloc_ref()?;
        c.locals.push((name, LocalVal::Ref(slot)));
    }
    let (res, _) = c.compile_expr(expr, scope, false)?;
    c.emit(Instr::Return { src: res })?;
    c.finish()
}

pub(super) fn compile_enabled_program<'ast, 'src>(
    action: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    let mut c = VmCompiler::new(env, native, false, false);
    c.seed_universes();
    let (res, _) = c.compile_enabled(action, scope)?;
    c.emit(Instr::Return { src: res })?;
    c.finish()
}

pub(super) fn compile_conjunction_program<'ast, 'src>(
    lets: &[&'ast [LocalDefinition<'src>]],
    exprs: &[&'ast Expr<'src>],
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmProgram> {
    let mut c = VmCompiler::new(env, native, false, false);
    c.seed_universes();
    let mut cur_scope = scope.clone();
    for defs in lets {
        c.bind_let_defs(defs, &cur_scope, false)?;
        cur_scope = cur_scope.with_definitions(defs);
    }
    let dst = c.alloc_reg()?;
    let mark = c.next_reg;
    let mut jumps = Vec::with_capacity(exprs.len());
    for (i, &expr) in exprs.iter().enumerate() {
        let (r, _) = c.compile_expr(expr, &cur_scope, false)?;
        c.emit(Instr::Move { dst, src: r })?;
        c.reclaim_temps(mark);
        if i + 1 < exprs.len() {
            jumps.push(c.emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            })?);
        }
    }
    let end = c.cur_pc()?;
    for j in jumps {
        c.patch_jump(j, end)?;
    }
    c.emit(Instr::Return { src: dst })?;
    c.finish()
}

pub(super) fn compile_direct_action_program<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmAction> {
    let mut c = VmCompiler::new(env, native, true, true);
    c.seed_universes();
    let mut post_guard_pc = 0_u16;
    c.compile_direct_ops_entry(ops, scope, &mut post_guard_pc)?;
    c.emit(Instr::ReturnActionOk)?;
    let program = c.finish_with_entry(&mut post_guard_pc)?;
    if usize::from(post_guard_pc) >= program.code.len() {
        return None;
    }
    Some(VmAction {
        program,
        post_guard_pc,
    })
}

pub(super) fn compile_exists_action_program<'ast, 'src>(
    ops: &[DirectOp<'ast, 'src>],
    bound_names: &[&'src str],
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmExistsAction> {
    let arity = u8::try_from(bound_names.len()).ok()?;
    if usize::from(arity) >= MAX_REFS / 2 {
        return None;
    }
    let mut c = VmCompiler::new(env, native, true, true);
    c.seed_universes();
    for &name in bound_names {
        let slot = c.alloc_ref()?;
        c.locals.push((name, LocalVal::Ref(slot)));
    }
    c.compile_direct_ops(ops, scope)?;
    c.emit(Instr::ReturnActionOk)?;
    Some(VmExistsAction {
        program: c.finish()?,
        arity,
    })
}

pub(super) fn compile_multi_action_program<'ast, 'src>(
    lets: &[&'ast [LocalDefinition<'src>]],
    prefix_ops: &[DirectOp<'ast, 'src>],
    bounds: super::MultiBounds<'_, 'ast, 'src>,
    body_ops: &[DirectOp<'ast, 'src>],
    member_assign: Option<(usize, &'ast Expr<'src>)>,
    (env, scope, native): (&Environment<'ast, 'src>, &Scope<'ast, 'src>, Native<'_>),
) -> Option<VmMultiAction> {
    let mut c = VmCompiler::new(env, native, true, true);
    c.seed_universes();
    let mut cur_scope = scope.clone();
    for defs in lets {
        c.bind_let_defs(defs, &cur_scope, false)?;
        cur_scope = cur_scope.with_definitions(defs);
    }
    c.compile_direct_ops(prefix_ops, &cur_scope)?;
    c.compile_multi_bounds(bounds, body_ops, member_assign, &cur_scope)?;
    c.emit(Instr::ReturnActionOk)?;
    Some(VmMultiAction {
        program: c.finish()?,
    })
}

pub(super) fn compile_multi_plan_program<'ast, 'src>(
    plan: &super::MultiPlan<'ast, 'src>,
    env: &Environment<'ast, 'src>,
    scope: &Scope<'ast, 'src>,
    native: Native<'_>,
) -> Option<VmMultiAction> {
    let mut c = VmCompiler::new(env, native, true, true);
    c.seed_universes();
    c.compile_multi_plan(plan, scope)?;
    c.emit(Instr::ReturnActionOk)?;
    Some(VmMultiAction {
        program: c.finish()?,
    })
}

impl<'env, 'order, 'ast, 'src> VmCompiler<'env, 'order, 'ast, 'src> {
    fn new(
        env: &'env Environment<'ast, 'src>,
        native: Native<'order>,
        allow_primed: bool,
        in_action: bool,
    ) -> Self {
        Self {
            env,
            native,
            allow_primed,
            in_action,
            code: Vec::with_capacity(64),
            atoms: AtomPool::default(),
            universes: Vec::new(),
            fields: Vec::new(),
            record_layouts: Vec::new(),
            func_layouts: Vec::new(),
            bitsets: Vec::new(),
            consts: Vec::new(),
            const_domains: Vec::new(),
            const_domain_tables: Vec::new(),
            rec_op_ids: Vec::new(),
            parent_memo_sites: Vec::new(),
            field_pairs: Vec::new(),
            quorum_covers: Vec::new(),
            int_loop_bounds: Vec::new(),
            ref_shapes: Vec::new(),
            ref_subset_univs: Vec::new(),
            read_mask: 0,
            primed_read_mask: 0,
            reads_primed: false,
            next_reg: 0,
            max_reg: 0,
            next_pinned: u8::try_from(MAX_REGS - 2).unwrap_or(254),
            next_ref: 0,
            max_ref: 0,
            next_iter: 0,
            next_set_iter: 0,
            max_set_iter: 0,
            next_vec_buf: 0,
            max_vec_buf: 0,
            next_lazy_bit: 0,
            next_pure_lazy_bit: 64,
            next_memo_table: 0,
            loop_depth: 0,
            sub_depth: 0,
            loop_vars: Vec::new(),
            pure_ops: Vec::new(),
            locals: Vec::new(),
            at_val: None,
            at_ref: None,
            fail_target: None,
            iter_emits: 0,
            outer_loop_var: None,
            outer_loop_univ: None,
            call_stack: Vec::new(),
            inline_depth: 0,
            unordered_set_iter: UnorderedIterState::Disabled,
            domain_order: Enumeration::Bindings,
            const_use: ConstUse::Kept,
            enabled_primed: None,
            expr_cse: Vec::new(),
        }
    }

    pub(super) fn lookup_expr_cse(
        &self,
        expr: &'ast Expr<'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.expr_cse.is_empty() {
            return None;
        }
        let target = strip_group(expr);
        for entry in self.expr_cse.iter().rev() {
            if entry.primed == primed
                && entry.inline_depth == self.inline_depth
                && self.locals.len() >= entry.locals_len
                && super::compile_compound::exprs_structurally_eq(target, entry.expr)
                && self.locals[entry.locals_len..].iter().all(|(name, _)| {
                    crate::relation::compiled::expr_avoids_names(entry.expr, &[*name])
                })
            {
                return Some((entry.reg, entry.ty));
            }
        }
        None
    }

    pub(super) fn intern_field_pair(&mut self, f1: FieldId, f2: FieldId) -> Option<u8> {
        if let Some(pos) = self.field_pairs.iter().position(|&p| p == (f1, f2)) {
            return u8::try_from(pos).ok();
        }
        let id = u8::try_from(self.field_pairs.len()).ok()?;
        self.field_pairs.push((f1, f2));
        Some(id)
    }

    pub(super) fn intern_quorum_cover(
        &mut self,
        spec: super::ir::QuorumRecordCoverSpec,
    ) -> Option<u16> {
        if let Some(pos) = self.quorum_covers.iter().position(|p| p == &spec) {
            return u16::try_from(pos).ok();
        }
        let id = u16::try_from(self.quorum_covers.len()).ok()?;
        self.quorum_covers.push(spec);
        Some(id)
    }

    pub(super) fn take_unordered_set_iter(&mut self) -> bool {
        if self.unordered_set_iter != UnorderedIterState::Allowed {
            return false;
        }
        self.unordered_set_iter = UnorderedIterState::Used;
        true
    }

    fn seed_universes(&mut self) {
        // Scan resolved global slots (deterministic Vec order, avoids iterating HashMap).
        for entry in self.env.global_slots.iter().flatten() {
            if let Some(val) = &entry.1.constant
                && val.kind() == Kind::Set
            {
                let _: Option<(UnivId, u64)> = self.intern_universe(val);
            } else if entry.1.pure_state_independent
                && let Some(op) = &entry.1.operator
                && let Target::Definition { parameters, body } = op.target
                && parameters.len() == 0
                && let Some(val) = self.try_eval_const(body, &op.scope)
                && val.kind() == Kind::Set
                && val.interval_bounds().is_none()
            {
                let _: Option<(UnivId, u64)> = self.intern_universe(&val);
            }
        }
    }

    fn emit_pure_op_subroutines(&mut self) -> Option<()> {
        let mut idx = 0;
        self.sub_depth += 1;
        while idx < self.pure_ops.len() {
            // Each subroutine gets its own disjoint register/ref/buf slice so nested
            // `CallSub` calls can never clobber an active caller's live values.
            self.next_reg = self.max_reg;
            self.next_ref = self.max_ref;
            self.next_set_iter = self.max_set_iter;
            self.next_vec_buf = self.max_vec_buf;
            let sub_pc = self.cur_pc()?;
            let (primed, bit, reg, call_pcs) = {
                let stub = &mut self.pure_ops[idx];
                stub.sub_pc = Some(sub_pc);
                (
                    stub.primed,
                    stub.bit,
                    stub.reg,
                    std::mem::take(&mut stub.call_pcs),
                )
            };
            for cpc in call_pcs {
                self.patch_jump(cpc, sub_pc)?;
            }
            let saved = std::mem::take(&mut self.locals);
            let saved_loops = std::mem::take(&mut self.loop_vars);
            let saved_depth = self.loop_depth;
            self.loop_depth = 0;
            let compiled = self.compile_pure_stub_body(idx, primed);
            self.loop_depth = saved_depth;
            self.loop_vars = saved_loops;
            self.locals = saved;
            let (val_reg, _) = compiled?;
            if val_reg != reg {
                self.emit(Instr::Move {
                    dst: reg,
                    src: val_reg,
                })?;
            }
            self.emit(Instr::MarkLazyDone { bit })?;
            self.emit(Instr::RetSub)?;
            idx += 1;
        }
        self.sub_depth -= 1;
        Some(())
    }

    fn compile_pure_stub_body(&mut self, idx: usize, primed: bool) -> Option<(Reg, RegTy)> {
        match &self.pure_ops[idx].kind {
            PureSubKind::ZeroArg { slot, op } => {
                let slot = *slot;
                let op = op.clone();
                if let Some(res) = self.try_compile_parent_memo_zero_arg(slot, &op, primed) {
                    return Some(res);
                }
                self.inline_closure(&op, &[], &Scope::default(), primed)
            }
            PureSubKind::Call1 { op_key, op, arg } => {
                let op_key = *op_key;
                let op = op.clone();
                let arg = arg.clone();
                if let Some(res) = self.try_compile_parent_memo_call1(op_key, &op, &arg, primed) {
                    return Some(res);
                }
                self.compile_pure_call1_body(&op, &arg, primed)
            }
        }
    }

    pub(super) fn compile_pure_call1_body(
        &mut self,
        op: &OperatorClosure<'ast, 'src>,
        arg: &PureSubArg,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if matches!(op.target, Target::Builtin(Builtin::Len)) {
            let r = match arg {
                PureSubArg::SlotIndex { slot, key } => {
                    self.emit_borrow_slot_const_index(*slot, key, primed)?
                }
                PureSubArg::Slot(slot) => self.emit_borrow_state_slot(*slot, primed)?,
                PureSubArg::Const(_) => return None,
            };
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefLen { dst, src: r })?;
            return Some((dst, RegTy::Int));
        }
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        let Some(Parameter::Value(pname)) = parameters.iter().next() else {
            return None;
        };
        let local = match arg {
            PureSubArg::Const(val) => LocalVal::Const(val.clone()),
            PureSubArg::Slot(slot) => LocalVal::Ref(self.emit_borrow_state_slot(*slot, primed)?),
            PureSubArg::SlotIndex { slot, key } => {
                LocalVal::Ref(self.emit_borrow_slot_const_index(*slot, key, primed)?)
            }
        };
        self.locals = vec![(pname, local)];
        self.compile_expr(body, &op.scope, primed)
    }

    pub(in crate::vm) fn emit_borrow_slot_const_index(
        &mut self,
        slot: usize,
        key: &Value,
        primed: bool,
    ) -> Option<RefSlot> {
        let base = self.alloc_ref()?;
        let slot_u16 = u16::try_from(slot).ok()?;
        self.mark_read_slot(slot, primed);
        self.emit(Instr::BorrowSlot {
            dst: base,
            slot: slot_u16,
            primed,
        })?;
        let (kreg, kty) = self.emit_const_value(key)?;
        let dst = self.alloc_ref()?;
        if kty == RegTy::Int {
            self.emit(Instr::BorrowTupleAt {
                dst,
                base,
                idx: kreg,
            })?;
        } else {
            self.emit(Instr::BorrowIndex {
                dst,
                base,
                key: kreg,
            })?;
        }
        Some(dst)
    }

    fn finish(self) -> Option<VmProgram> {
        let mut post_guard_pc = 0_u16;
        self.finish_with_entry(&mut post_guard_pc)
    }

    fn finish_with_entry(mut self, post_guard_pc: &mut u16) -> Option<VmProgram> {
        self.emit_pure_op_subroutines()?;
        super::peephole::optimize_code_with_covers(
            &mut self.code,
            post_guard_pc,
            &self.quorum_covers,
        );
        let pinned_start = u8::try_from(MAX_REGS - 2).unwrap_or(254);
        let num_regs = if self.next_pinned < pinned_start {
            u8::try_from(MAX_REGS - 1).unwrap_or(255)
        } else {
            self.max_reg
        };
        let field_vals: Box<[Value]> = self
            .fields
            .iter()
            .map(|name| Value::string(name.as_ref()))
            .collect();
        let shared = Arc::new(VmShared {
            id: VmShared::next_id(),
            atoms: self.atoms,
            universes: self.universes.into_boxed_slice(),
            fields: self.fields.into_boxed_slice(),
            field_vals,
            record_layouts: self.record_layouts.into_boxed_slice(),
            func_layouts: self.func_layouts.into_boxed_slice(),
        });
        let (code_cur_mask, code_primed_mask) = scan_code_slot_masks(&self.code);
        let read_mask = union_slot_masks(self.read_mask, code_cur_mask);
        let primed_read_mask = union_slot_masks(self.primed_read_mask, code_primed_mask);
        let reads_primed = self.reads_primed || primed_read_mask != 0;
        let prog = VmProgram {
            shared,
            code: self.code.into_boxed_slice(),
            bitsets: self.bitsets.into_boxed_slice(),
            consts: self.consts.into_boxed_slice(),
            const_domains: self.const_domains.into_boxed_slice(),
            const_domain_tables: self.const_domain_tables.into_boxed_slice(),
            rec_op_ids: self.rec_op_ids.into_boxed_slice(),
            parent_memo_sites: self.parent_memo_sites.into_boxed_slice(),
            field_pairs: self.field_pairs.into_boxed_slice(),
            quorum_covers: self.quorum_covers.into_boxed_slice(),
            read_mask,
            primed_read_mask,
            num_regs,
            num_refs: self.max_ref,
            num_iters: self.next_iter,
            num_set_iters: self.max_set_iter,
            num_memo_tables: self.next_memo_table,
            reads_primed,
            breaker: DeoptCircuitBreaker::default(),
        };
        validate_program(&prog).then_some(prog)
    }
}
