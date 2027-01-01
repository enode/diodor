//! Zero-clone membership lowering for `FunctionSet` (`[D -> R]`), `RecordSet`
//! (`[f: S, ...]`), and `Seq(S)` in the Tier 2 register bytecode VM.

use std::rc::Rc;

use diodor_syntax::{Expr, ExprKind, OperatorKind, RecordField};
use diodor_values::{Enumeration, Value};

use crate::builtins::Builtin;
use crate::environment::{OperatorClosure, Parameter, Parameters, Scope, Target};

use super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::{CmpOp, Instr};
use super::super::value::{RefSlot, Reg};

const MAX_TYPE_SET_DEPTH: usize = 8;
const MAX_UNROLL_FUNC_DOM: usize = 4;

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn try_compile_type_set_membership(
        &mut self,
        elem_expr: &'ast Expr<'src>,
        set_expr: &'ast Expr<'src>,
        negate: bool,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if !self.expr_is_type_set(set_expr, scope, 0) {
            return None;
        }
        let saved_code = self.code.len();
        let saved_reg = self.next_reg;
        let ref_mark = self.next_ref;
        let saved_iter = self.next_iter;
        let compiled = (|| {
            let elem_ref = self.try_compile_ref(elem_expr, scope, primed)?;
            let ok = self.compile_ref_in_type_set(elem_ref, set_expr, scope, primed, 0)?;
            self.maybe_negate(ok, negate)
        })();
        self.next_ref = ref_mark;
        if compiled.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_reg;
            self.next_iter = saved_iter;
        }
        compiled
    }

    fn expr_is_type_set(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth >= MAX_TYPE_SET_DEPTH {
            return false;
        }
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::FunctionSet { .. } | ExprKind::RecordSet(_) => true,
            ExprKind::Call { name, arguments } => {
                self.call_is_type_set(name.text, None, arguments, scope, depth)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.call_is_type_set(name.text, Some(*slot), arguments, scope, depth),
            ExprKind::Identifier(name) => self.call_is_type_set(name, None, &[], scope, depth),
            ExprKind::GlobalRead { name, slot } => {
                self.call_is_type_set(name, Some(*slot), &[], scope, depth)
            }
            _ => false,
        }
    }

    fn call_is_type_set(
        &self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return false;
        }
        let Some(op) = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))
        else {
            return false;
        };
        match op.target {
            Target::Builtin(Builtin::Seq) => args.len() == 1,
            Target::Definition { parameters, body } => {
                parameters.len() == args.len() && self.expr_is_type_set(body, &op.scope, depth + 1)
            }
            _ => false,
        }
    }

    fn compile_ref_in_type_set(
        &mut self,
        elem_ref: RefSlot,
        set_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        if depth >= MAX_TYPE_SET_DEPTH {
            return None;
        }
        let expr = strip_group(set_expr);
        match &expr.kind {
            ExprKind::FunctionSet { domain, range } => {
                self.compile_ref_in_func_set(elem_ref, domain, range, scope, primed, depth)
            }
            ExprKind::RecordSet(fields) => {
                self.compile_ref_in_record_set(elem_ref, fields, scope, primed, depth)
            }
            ExprKind::Call { name, arguments } => self.compile_ref_in_type_set_call(
                elem_ref,
                (name.text, None, arguments),
                scope,
                primed,
                depth,
            ),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.compile_ref_in_type_set_call(
                elem_ref,
                (name.text, Some(*slot), arguments),
                scope,
                primed,
                depth,
            ),
            ExprKind::Identifier(name) => {
                self.compile_ref_in_type_set_call(elem_ref, (name, None, &[]), scope, primed, depth)
            }
            ExprKind::GlobalRead { name, slot } => self.compile_ref_in_type_set_call(
                elem_ref,
                (name, Some(*slot), &[]),
                scope,
                primed,
                depth,
            ),
            _ => None,
        }
    }

    fn compile_ref_in_type_set_call(
        &mut self,
        elem_ref: RefSlot,
        (name, slot, args): (&'src str, Option<usize>, &'ast [Expr<'src>]),
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?
            .clone();
        match op.target {
            Target::Builtin(Builtin::Seq) if args.len() == 1 => {
                self.compile_ref_in_seq_set(elem_ref, &args[0], scope, primed, depth)
            }
            Target::Definition { parameters, body } if parameters.len() == args.len() => self
                .inline_ref_in_type_set(
                    (elem_ref, primed, depth),
                    &op,
                    (parameters, body),
                    args,
                    scope,
                ),
            _ => None,
        }
    }

    fn inline_ref_in_type_set(
        &mut self,
        (elem_ref, primed, depth): (RefSlot, bool, usize),
        op: &OperatorClosure<'ast, 'src>,
        (parameters, body): (Parameters<'ast, 'src>, &'ast Expr<'src>),
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
    ) -> Option<Reg> {
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        let snap = self.snapshot_locals();
        let stack = self.snapshot_stack();
        let mut bound = Vec::with_capacity(args.len());
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            let local = if let Some(val) = self.try_eval_const(arg, caller_scope) {
                LocalVal::Const(val)
            } else {
                LocalVal::Ast {
                    expr: arg,
                    scope: caller_scope.clone(),
                    snap: Rc::clone(&snap),
                    stack: Rc::clone(&stack),
                    primed,
                }
            };
            bound.push((pname, local));
        }
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.compile_ref_in_type_set(elem_ref, body, &op.scope, primed, depth + 1);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    fn compile_ref_in_func_set(
        &mut self,
        elem_ref: RefSlot,
        domain: &'ast Expr<'src>,
        range: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        let dom_val = self.try_eval_const(domain, scope)?;
        let keys = self.try_materialize_const_domain(domain, scope)?;
        let dom_id = self.intern_const(dom_val)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::RefCheckFuncDom {
            dst,
            src: elem_ref,
            dom: dom_id,
        })?;
        if keys.is_empty() {
            // Confirm `range` is pure/total so an invalid range cannot be masked.
            self.try_eval_const(range, scope)?;
            return Some(dst);
        }
        let mut fail_jumps = vec![self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?];
        if keys.len() <= MAX_UNROLL_FUNC_DOM {
            self.compile_func_range_unrolled(
                (elem_ref, dst),
                &keys,
                range,
                (scope, primed, depth),
                &mut fail_jumps,
            )?;
        } else {
            self.compile_func_range_loop(
                (elem_ref, dst),
                keys,
                range,
                (scope, primed, depth),
                &mut fail_jumps,
            )?;
        }
        let end_pc = self.cur_pc()?;
        for j in fail_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some(dst)
    }

    fn compile_func_range_unrolled(
        &mut self,
        (elem_ref, dst): (RefSlot, Reg),
        keys: &[Value],
        range: &'ast Expr<'src>,
        (scope, primed, depth): (&Scope<'ast, 'src>, bool, usize),
        fail_jumps: &mut Vec<u16>,
    ) -> Option<()> {
        let mark = self.next_reg;
        for (i, key) in keys.iter().enumerate() {
            let ref_mark = self.next_ref;
            let (kreg, kty) = self.emit_const_value(key)?;
            let val_ref = self.alloc_ref()?;
            self.emit_borrow_elem(val_ref, elem_ref, kreg, kty)?;
            let ok = self.compile_ref_in_any_set(val_ref, range, scope, primed, depth + 1)?;
            self.emit(Instr::Move { dst, src: ok })?;
            self.next_ref = ref_mark;
            self.reclaim_temps(mark);
            if i + 1 < keys.len() {
                fail_jumps.push(self.emit(Instr::JumpIfFalse {
                    cond: dst,
                    target: 0,
                })?);
            }
        }
        Some(())
    }

    fn compile_func_range_loop(
        &mut self,
        (elem_ref, dst): (RefSlot, Reg),
        keys: Vec<Value>,
        range: &'ast Expr<'src>,
        (scope, primed, depth): (&Scope<'ast, 'src>, bool, usize),
        fail_jumps: &mut Vec<u16>,
    ) -> Option<()> {
        let mark = self.next_reg;
        let ref_mark = self.next_ref;
        let dom_id = self.intern_const_domain(keys)?;
        let iter = self.alloc_iter()?;
        let kslot = self.alloc_ref()?;
        let val_ref = self.alloc_ref()?;
        self.emit(Instr::IterConstInit { iter, dom: dom_id })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterConstNextRef {
            iter,
            dst: kslot,
            done: 0,
        })?;
        self.loop_depth += 1;
        let kreg = self.alloc_reg()?;
        self.emit(Instr::RefUnboxScalar {
            dst: kreg,
            src: kslot,
        })?;
        self.emit(Instr::BorrowIndex {
            dst: val_ref,
            base: elem_ref,
            key: kreg,
        })?;
        let ok = self.compile_ref_in_any_set(val_ref, range, scope, primed, depth + 1);
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        let ok = ok?;
        self.emit(Instr::Move { dst, src: ok })?;
        self.reclaim_temps(mark);
        fail_jumps.push(self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?);
        self.emit(Instr::Jump { target: head_pc })?;
        let done_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, done_pc)?;
        Some(())
    }

    fn compile_ref_in_record_set(
        &mut self,
        elem_ref: RefSlot,
        fields: &'ast [RecordField<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        if fields.is_empty() || has_duplicate_fields(fields) {
            return None;
        }
        let len_u16 = u16::try_from(fields.len()).ok()?;
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::RefCheckMapLen {
            dst,
            src: elem_ref,
            len: len_u16,
        })?;
        let mut fail_jumps = vec![self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?];
        for (i, f) in self.fields_in_order(fields)?.into_iter().enumerate() {
            let ref_mark = self.next_ref;
            let fid = self.intern_field(f.name.text)?;
            self.emit(Instr::RefHasField {
                dst,
                src: elem_ref,
                field: fid,
            })?;
            fail_jumps.push(self.emit(Instr::JumpIfFalse {
                cond: dst,
                target: 0,
            })?);
            let fref = self.alloc_ref()?;
            self.emit(Instr::BorrowField {
                dst: fref,
                base: elem_ref,
                field: fid,
            })?;
            let ok = self.compile_ref_in_any_set(fref, &f.value, scope, primed, depth + 1)?;
            self.emit(Instr::Move { dst, src: ok })?;
            self.next_ref = ref_mark;
            self.reclaim_temps(mark);
            if i + 1 < fields.len() {
                fail_jumps.push(self.emit(Instr::JumpIfFalse {
                    cond: dst,
                    target: 0,
                })?);
            }
        }
        let end_pc = self.cur_pc()?;
        for j in fail_jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some(dst)
    }

    /// Fields in the order in which TLC compares them, which decides whether it
    /// meets an error before a field that does not fit.
    fn fields_in_order(
        &self,
        fields: &'ast [RecordField<'src>],
    ) -> Option<Vec<&'ast RecordField<'src>>> {
        let names = Value::set(fields.iter().map(|field| Value::string(field.name.text)));
        let ordered = self
            .native
            .enumerate(&names, Enumeration::Normalized)
            .ok()?;
        ordered
            .map(|name| {
                fields
                    .iter()
                    .find(|field| Some(field.name.text) == name.as_str())
            })
            .collect()
    }

    fn compile_ref_in_seq_set(
        &mut self,
        elem_ref: RefSlot,
        elem_dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        let (dst, len_reg, not_seq) = self.emit_seq_len_check(elem_ref)?;
        let one_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: one_reg,
            imm: 1,
        })?;
        let iter = self.alloc_iter()?;
        let idx_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::IterIntInit {
            iter,
            lo: one_reg,
            hi: len_reg,
        })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterIntNext {
            iter,
            dst: idx_reg,
            done: 0,
        })?;
        let mark = self.next_reg;
        let ref_mark = self.next_ref;
        self.loop_depth += 1;
        let item_ref = self.alloc_ref()?;
        self.emit(Instr::BorrowTupleAt {
            dst: item_ref,
            base: elem_ref,
            idx: idx_reg,
        })?;
        let ok = self.compile_ref_in_any_set(item_ref, elem_dom, scope, primed, depth + 1);
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        let ok = ok?;
        self.emit(Instr::Move { dst, src: ok })?;
        self.reclaim_temps(mark);
        let fail_jmp = self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?;
        self.emit(Instr::Jump { target: head_pc })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(not_seq, end_pc)?;
        self.patch_jump(done_jmp, end_pc)?;
        self.patch_jump(fail_jmp, end_pc)?;
        Some(dst)
    }

    fn emit_seq_len_check(&mut self, elem_ref: RefSlot) -> Option<(Reg, Reg, u16)> {
        let dst = self.alloc_reg()?;
        let len_reg = self.alloc_reg()?;
        let zero_reg = self.alloc_reg()?;
        // The interpreter knows which items without a length are an error.
        self.emit(Instr::RefLen {
            dst: len_reg,
            src: elem_ref,
        })?;
        self.emit(Instr::LoadInt {
            dst: zero_reg,
            imm: 0,
        })?;
        self.emit(Instr::IntCmp {
            dst,
            op: CmpOp::Ge,
            lhs: len_reg,
            rhs: zero_reg,
        })?;
        let not_seq = self.emit(Instr::JumpIfFalse {
            cond: dst,
            target: 0,
        })?;
        Some((dst, len_reg, not_seq))
    }

    fn compile_ref_in_any_set(
        &mut self,
        elem_ref: RefSlot,
        set_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<Reg> {
        let set_stripped = strip_group(set_expr);
        if let Some(r) = self.compile_ref_in_type_set(elem_ref, set_stripped, scope, primed, depth)
        {
            return Some(r);
        }
        if let ExprKind::Prefix { operator, operand } = &set_stripped.kind
            && operator.kind == OperatorKind::PowerSet
        {
            self.try_eval_const(operand, scope)?;
            let unboxed = self.alloc_reg()?;
            self.emit(Instr::RefUnboxScalar {
                dst: unboxed,
                src: elem_ref,
            })?;
            return self.compile_powerset_member((unboxed, RegTy::Any), operand, scope, primed);
        }
        if let Some(res) = {
            let unboxed = self.alloc_reg()?;
            let saved_code = self.code.len();
            let saved_reg = self.next_reg;
            self.emit(Instr::RefUnboxScalar {
                dst: unboxed,
                src: elem_ref,
            })?;
            let sym =
                self.try_compile_reg_in_symbolic_set(unboxed, set_stripped, false, scope, primed);
            if sym.is_none() {
                self.code.truncate(saved_code);
                self.next_reg = saved_reg;
            }
            sym
        } {
            return Some(res.0);
        }
        self.try_compile_ref_in_const_set(elem_ref, set_stripped, scope)
    }

    fn try_compile_ref_in_const_set(
        &mut self,
        elem_ref: RefSlot,
        set_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Reg> {
        let val = self.try_eval_const(set_expr, scope)?;
        if let Some((lo_v, hi_v)) = val.interval_bounds() {
            let elem = self.alloc_reg()?;
            self.emit(Instr::RefUnboxScalar {
                dst: elem,
                src: elem_ref,
            })?;
            let lo = self.alloc_reg()?;
            let hi = self.alloc_reg()?;
            self.emit(Instr::LoadInt { dst: lo, imm: lo_v })?;
            self.emit(Instr::LoadInt { dst: hi, imm: hi_v })?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::IntInRange {
                dst,
                val: elem,
                lo,
                hi,
            })?;
            return Some(dst);
        }
        let saved_ref = self.next_ref;
        let set_ref = self.emit_borrow_const(&val)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::RefSetContainsRef {
            dst,
            set: set_ref,
            elem: elem_ref,
            negate: false,
        })?;
        self.next_ref = saved_ref;
        Some(dst)
    }

    fn emit_borrow_elem(
        &mut self,
        dst: RefSlot,
        base: RefSlot,
        key: Reg,
        kty: RegTy,
    ) -> Option<()> {
        if kty == RegTy::Int {
            self.emit(Instr::BorrowTupleAt {
                dst,
                base,
                idx: key,
            })?;
        } else {
            self.emit(Instr::BorrowIndex { dst, base, key })?;
        }
        Some(())
    }
}

fn has_duplicate_fields(fields: &[RecordField<'_>]) -> bool {
    fields
        .iter()
        .enumerate()
        .any(|(i, f)| fields[..i].iter().any(|prev| prev.name.text == f.name.text))
}
