//! Compound, quantifier, set-fusion, sequence, function, and `EXCEPT` lowering
//! for the Tier 2 register bytecode VM.

use std::rc::Rc;

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::Value;

use crate::builtins::Builtin;
use crate::environment::{Binding, OperatorClosure, Parameter, Scope, Target};
use crate::operators::Lookup;

use super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::ir::Instr;
use super::value::{RefSlot, Reg, UnivId};

mod builtins;
mod dag_linearize;
mod enabled;
mod except;
mod hoist;
mod loops;
pub(super) use loops::exprs_structurally_eq;
pub(super) mod memo;
mod overlay;
mod prefix_batch;
mod quantifiers;
mod quorum_cover;
mod recursion;
mod sets;
mod type_sets;
mod witness;

const MAX_UNROLL_OUTER_QUANT: usize = 4;
const MAX_UNROLL_CONST_FUNC: usize = 8;
const MAX_UNROLL_CODE_GROWTH: usize = 384;

/// Match either a syntactic `ExprKind::Binary` or a 2-argument `Call`/`GlobalCall`
/// lowered to `Target::Builtin(Builtin::Binary(kind))` (e.g. `EXTENDS Integers` `+`, `<`, `<=`).
pub(super) fn match_binary_builtin<'ast, 'src>(
    expr: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &crate::Environment<'ast, 'src>,
) -> Option<(OperatorKind, &'ast Expr<'src>, &'ast Expr<'src>)> {
    match &strip_group(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } => Some((operator.kind, left.as_ref(), right.as_ref())),
        ExprKind::Call { name, arguments } if arguments.len() == 2 => {
            let op = resolve_builtin_bin_op(name.text, None, scope, env)?;
            Some((op, &arguments[0], &arguments[1]))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 2 => {
            let op = resolve_builtin_bin_op(name.text, Some(*slot), scope, env)?;
            Some((op, &arguments[0], &arguments[1]))
        }
        _ => None,
    }
}

fn resolve_builtin_bin_op(
    name: &str,
    slot: Option<usize>,
    scope: &Scope<'_, '_>,
    env: &crate::Environment<'_, '_>,
) -> Option<OperatorKind> {
    let target = if let Some(Lookup::Operator(op)) = scope.lookup(name) {
        op.target
    } else if scope.lookup(name).is_some() {
        return None;
    } else {
        slot.and_then(|s| env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| env.operator(name))?
            .target
    };
    match target {
        Target::Builtin(Builtin::Binary(kind)) => Some(kind),
        _ => None,
    }
}

/// Resolved syntactic filter `{var \in domain : pred}` (possibly through a `LET`/operator).
struct ResolvedFilter<'ast, 'src> {
    var: &'src str,
    domain: &'ast Expr<'src>,
    pred: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    snap: Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    primed: bool,
}

/// Unwrapped AST expression with its captured scope, locals snapshot, and primed state.
pub(super) type UnwrappedAst<'ast, 'src> = (
    &'ast Expr<'src>,
    Scope<'ast, 'src>,
    Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    bool,
);

type UnwrappedTuple<'ast, 'src> = (
    &'ast [Expr<'src>],
    Scope<'ast, 'src>,
    Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    bool,
);

/// Active loop binding emitted by [`VmCompiler::emit_loop_open`].
enum LoopHandle {
    Bitset {
        reg: Reg,
        univ: UnivId,
    },
    BitsetPowerSet {
        reg: Reg,
        univ: UnivId,
    },
    Int {
        reg: Reg,
        const_range: Option<(i32, u8)>,
    },
    ConstRef {
        slot: RefSlot,
        iter: u8,
        len: u8,
    },
    SetRef {
        slot: RefSlot,
    },
    Boxed {
        reg: Reg,
    },
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn compile_compound_expr(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match &expr.kind {
            ExprKind::Index { target, arguments } => {
                self.compile_index(target, arguments, scope, primed)
            }
            ExprKind::Field { target, field } => {
                self.compile_field(target, field.text, scope, primed)
            }
            ExprKind::Tuple(items) => self.compile_tuple(items, scope, primed),
            ExprKind::Record(fields) => self.compile_record(fields, scope, primed),
            ExprKind::Set(items) => self.compile_set_literal(items, scope, primed),
            ExprKind::Function { bounds, body } => {
                self.compile_function(bounds, body, scope, primed)
            }
            ExprKind::SetMap { element, bounds } => {
                self.compile_set_map(bounds, element, None, scope, primed)
            }
            ExprKind::SetFilter { bound, predicate } => {
                let filter = self.compile_set_filter_value(bound, predicate, scope, primed)?;
                self.compile_filter_of(filter, &bound.domain, scope, primed)
            }
            ExprKind::Quantifier {
                kind: kind @ (QuantifierKind::ForAll | QuantifierKind::Exists),
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.compile_quantifier(
                *kind == QuantifierKind::ForAll,
                bounds,
                body,
                scope,
                primed,
            ),
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => self.compile_choose(binder, domain, predicate, scope, primed),
            ExprKind::Except { target, updates } => {
                self.compile_except(target, updates, scope, primed)
            }
            _ => None,
        }
    }

    /// Attempt to borrow `&'a Value` directly into a `RefSlot` with zero `Arc::clone`.
    /// Automatically rolls back partial bytecode on failure.
    pub(super) fn try_compile_ref(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        let saved_code = self.code.len();
        let saved_ref = self.next_ref;
        let saved_regs = self.next_reg;
        let res = self.try_compile_ref_inner(expr, scope, primed);
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_ref = saved_ref;
            self.next_reg = saved_regs;
        }
        res
    }

    fn try_compile_ref_inner(
        &mut self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::At => self.at_ref,
            ExprKind::StateRead { name, slot } => {
                if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
                    return self.try_compile_ref_ident(name, scope, primed);
                }
                if primed && self.in_action {
                    return None;
                }
                self.emit_borrow_state_slot(*slot, primed)
            }
            ExprKind::Identifier(name) => self.try_compile_ref_ident(name, scope, primed),
            ExprKind::GlobalRead { name, slot } => {
                if self.lookup_local(name).is_some() || scope.lookup(name).is_some() {
                    return self.try_compile_ref_ident(name, scope, primed);
                }
                let binding = self.env.global_slot(name, *slot)?;
                if let Some(val) = &binding.constant {
                    return self.emit_borrow_const(val);
                }
                let op = binding.operator.as_ref()?;
                self.try_compile_ref_closure(op, &[], scope, primed)
            }
            ExprKind::ConstSlot { slot, .. } => {
                let val = self.env.const_slot(*slot)?;
                self.emit_borrow_const(val)
            }
            ExprKind::Record(fields) => {
                let val = self.try_eval_const_record(fields, scope)?;
                self.emit_borrow_const(&val)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let b = self.try_eval_const(condition, scope)?.as_bool()?;
                let branch = if b { then_branch } else { else_branch };
                self.try_compile_ref_inner(branch, scope, primed)
            }
            ExprKind::Postfix { operator, operand }
                if operator.kind == OperatorKind::Prime && !primed && self.allow_primed =>
            {
                self.try_compile_ref(operand, scope, true)
            }
            ExprKind::Field { target, field } => {
                self.try_compile_ref_field(target, field.text, scope, primed)
            }
            ExprKind::Index { target, arguments } if arguments.len() == 1 => {
                self.try_compile_ref_index(target, &arguments[0], scope, primed)
            }
            ExprKind::Call { name, arguments } => {
                self.try_compile_ref_call(name.text, None, arguments, scope, primed)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.try_compile_ref_call(name.text, Some(*slot), arguments, scope, primed),
            _ => None,
        }
    }

    fn try_compile_ref_call(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        if let Some(LocalVal::Op { closure, snap }) = self.lookup_local(name) {
            return self.try_compile_ref_local_op(&closure, &snap, args, scope, primed);
        }
        if self.lookup_local(name).is_some() {
            return None;
        }
        if let Some(Lookup::Operator(op)) = scope.lookup(name) {
            return self.try_compile_ref_closure(&op, args, scope, primed);
        }
        if scope.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        if matches!(op.target, Target::Builtin(Builtin::Head)) && args.len() == 1 {
            let base = self.try_compile_ref(&args[0], scope, primed)?;
            let dst = self.alloc_ref()?;
            self.emit(Instr::RefHead { dst, src: base })?;
            return Some(dst);
        }
        self.try_compile_ref_closure(op, args, scope, primed)
    }

    fn try_compile_ref_local_op(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if self.inline_depth >= 12 || parameters.len() != args.len() {
            return None;
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        let caller_snap = self.snapshot_locals();
        let stack = self.snapshot_stack();
        let mut next_locals = snap.to_vec();
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let Parameter::Value(pname) = param else {
                return None;
            };
            next_locals.push((
                pname,
                self.bind_ref_arg(arg, scope, &caller_snap, &stack, primed),
            ));
        }
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let saved = std::mem::replace(&mut self.locals, next_locals);
        let res = self.try_compile_ref_inner(body, &closure.scope, primed);
        self.locals = saved;
        self.inline_depth -= 1;
        self.call_stack.pop();
        res
    }

    fn try_compile_ref_closure(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if self.inline_depth >= 12 || parameters.len() != args.len() {
            return None;
        }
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
            bound.push((
                pname,
                self.bind_ref_arg(arg, caller_scope, &snap, &stack, primed),
            ));
        }
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let saved = std::mem::replace(&mut self.locals, bound);
        let res = self.try_compile_ref_inner(body, &closure.scope, primed);
        self.locals = saved;
        self.inline_depth -= 1;
        self.call_stack.pop();
        res
    }

    fn bind_ref_arg(
        &self,
        arg: &'ast Expr<'src>,
        caller_scope: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        stack: &Rc<[usize]>,
        primed: bool,
    ) -> LocalVal<'ast, 'src> {
        let stripped = strip_group(arg);
        if let ExprKind::Identifier(name) = stripped.kind
            && let Some(loc) = self.lookup_local(name)
            && !matches!(loc, LocalVal::Op { .. })
        {
            return loc;
        }
        if let Some(val) = self.try_eval_const(arg, caller_scope) {
            return LocalVal::Const(val);
        }
        LocalVal::Ast {
            expr: arg,
            scope: caller_scope.clone(),
            snap: Rc::clone(snap),
            stack: Rc::clone(stack),
            primed,
        }
    }

    fn try_compile_ref_field(
        &mut self,
        target: &'ast Expr<'src>,
        field: &'src str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        let base = self.try_compile_ref(target, scope, primed)?;
        let fid = self.intern_field(field)?;
        let dst = self.alloc_ref()?;
        self.emit(Instr::BorrowField {
            dst,
            base,
            field: fid,
        })?;
        Some(dst)
    }

    fn try_compile_ref_index(
        &mut self,
        target: &'ast Expr<'src>,
        index: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        if let Some((elem_e, elem_scope, elem_snap, elem_primed)) =
            self.try_project_tuple_elem(target, index, scope, primed)
        {
            let saved = std::mem::replace(&mut self.locals, elem_snap.to_vec());
            let res = self.try_compile_ref(elem_e, &elem_scope, elem_primed);
            self.locals = saved;
            return res;
        }
        let base = self.try_compile_ref(target, scope, primed)?;
        let (key, kty) = self.compile_expr(index, scope, primed)?;
        let dst = self.alloc_ref()?;
        if kty == RegTy::Int {
            self.emit(Instr::BorrowTupleAt {
                dst,
                base,
                idx: key,
            })?;
        } else {
            self.emit(Instr::BorrowIndex { dst, base, key })?;
        }
        Some(dst)
    }

    /// Project `(<<e1, ..., ek>>)[const_i]` directly to `e_i` when all sibling
    /// elements are pure and guaranteed error-free (e.g. `Vertices(dag)` where `dag == <<vs, es>>`).
    pub(super) fn try_project_tuple_elem(
        &self,
        target: &'ast Expr<'src>,
        index: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<UnwrappedAst<'ast, 'src>> {
        let idx_i32 = self.try_eval_const(index, scope)?.as_int()?;
        let idx = usize::try_from(idx_i32.checked_sub(1)?).ok()?;
        let (items, t_scope, t_snap, t_primed) =
            self.unwrap_tuple_expr(target, scope, primed, 0)?;
        if idx >= items.len() {
            return None;
        }
        let siblings_safe = items
            .iter()
            .enumerate()
            .all(|(i, item)| i == idx || self.expr_is_error_free_leaf(item, &t_scope, &t_snap));
        siblings_safe.then_some((&items[idx], t_scope, t_snap, t_primed))
    }

    fn unwrap_tuple_expr(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        depth: usize,
    ) -> Option<UnwrappedTuple<'ast, 'src>> {
        if depth > 6 {
            return None;
        }
        let (target, s, snap, p) = self.unwrap_ast_expr(expr, scope, primed);
        let stripped = strip_group(target);
        if let ExprKind::Tuple(items) = &stripped.kind {
            return Some((items.as_slice(), s, snap, p));
        }
        let (name, slot) = match &stripped.kind {
            ExprKind::GlobalRead { name, slot } => (*name, Some(*slot)),
            ExprKind::Identifier(name) => (*name, None),
            _ => return None,
        };
        if snap.iter().any(|(k, _)| *k == name) || s.lookup(name).is_some() {
            return None;
        }
        let op = slot
            .and_then(|sl| self.env.global_slot(name, sl)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        let Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != 0 {
            return None;
        }
        let ExprKind::Tuple(items) = &strip_group(body).kind else {
            return None;
        };
        Some((items.as_slice(), op.scope.clone(), Rc::from([]), p))
    }

    fn expr_is_error_free_leaf(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        snap: &[(&'src str, LocalVal<'ast, 'src>)],
    ) -> bool {
        match &strip_group(expr).kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::StateRead { .. } => true,
            ExprKind::Identifier(name) => {
                if let Some((_, loc)) = snap.iter().rev().find(|(k, _)| k == name) {
                    return matches!(
                        loc,
                        LocalVal::Reg(..) | LocalVal::Ref(_) | LocalVal::Const(_)
                    );
                }
                if let Some(lk) = scope.lookup(name) {
                    return matches!(lk, Lookup::Binding(Binding::Value(_)) | Lookup::Constant(_));
                }
                self.env.variables.slot(name).is_some() || self.env.constant(name).is_some()
            }
            ExprKind::GlobalRead { name, slot } => {
                !snap.iter().any(|(k, _)| k == name)
                    && scope.lookup(name).is_none()
                    && self
                        .env
                        .global_slot(name, *slot)
                        .is_some_and(|b| b.constant.is_some())
            }
            _ => false,
        }
    }

    fn try_compile_ref_ident(
        &mut self,
        name: &'src str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<RefSlot> {
        if let Some(loc) = self.lookup_local(name) {
            return match loc {
                LocalVal::Ref(slot) => Some(slot),
                LocalVal::Const(val) if val.is_compound_arc() => self.emit_borrow_const(&val),
                LocalVal::Ast {
                    expr,
                    scope: s,
                    snap,
                    stack,
                    primed: p,
                } => {
                    let saved = std::mem::replace(&mut self.locals, snap.to_vec());
                    let saved_stack = std::mem::replace(&mut self.call_stack, stack.to_vec());
                    let res = self.try_compile_ref(expr, &s, primed || p);
                    self.call_stack = saved_stack;
                    self.locals = saved;
                    res
                }
                _ => None,
            };
        }
        if let Some(Lookup::Binding(Binding::Value(val)) | Lookup::Constant(val)) =
            scope.lookup(name)
        {
            return val.is_compound_arc().then(|| self.emit_borrow_const(val))?;
        }
        if scope.lookup(name).is_some() {
            return None;
        }
        if let Some(slot) = self.env.variables.slot(name) {
            if primed && self.in_action {
                return None;
            }
            return self.emit_borrow_state_slot(slot, primed);
        }
        if let Some(val) = self.env.constant(name)
            && val.is_compound_arc()
        {
            return self.emit_borrow_const(val);
        }
        if let Some(op) = self.env.operator(name) {
            return self.try_compile_ref_closure(op, &[], scope, primed);
        }
        None
    }

    fn try_compile_ref_bitset(
        &mut self,
        expr: &'ast Expr<'src>,
        univ: UnivId,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        if let Some(reg) = self.try_compile_parent_memo_bitset(expr, univ, scope, primed) {
            return Some(reg);
        }
        let saved_ref = self.next_ref;
        if self.loop_depth == 1
            && self.locals.len() == 1
            && !primed
            && let Some(ov) = self.outer_loop_var
            && crate::relation::compiled::expr_avoids_names(expr, &[ov])
            && let (Some(bit), Some(pinned)) = (self.alloc_lazy_bit(), self.alloc_pinned_reg())
        {
            let saved_code = self.code.len();
            let saved_next_reg = self.next_reg;
            let skip = self.emit(Instr::JumpIfLazyDone { bit, target: 0 })?;
            if let Some(slot) = self.try_compile_ref(expr, scope, primed) {
                let ok = self
                    .emit(Instr::RefUnboxBitset {
                        dst: pinned,
                        src: slot,
                        univ,
                    })
                    .and_then(|_| self.emit(Instr::MarkLazyDone { bit }))
                    .and_then(|_| self.cur_pc())
                    .and_then(|ready| self.patch_jump(skip, ready));
                self.next_ref = saved_ref;
                ok?;
                return Some(pinned);
            }
            self.code.truncate(saved_code);
            self.next_reg = saved_next_reg;
            self.next_ref = saved_ref;
            return None;
        }
        let slot = self.try_compile_ref(expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        let ok = self.emit(Instr::RefUnboxBitset {
            dst,
            src: slot,
            univ,
        });
        self.next_ref = saved_ref;
        ok?;
        Some(dst)
    }

    pub(super) fn emit_borrow_state_slot(&mut self, slot: usize, primed: bool) -> Option<RefSlot> {
        if primed && self.enabled_primed.is_some() {
            return None;
        }
        let slot_u16 = u16::try_from(slot).ok()?;
        self.mark_read_slot(slot, primed);
        let dst = self.alloc_ref()?;
        self.emit(Instr::BorrowSlot {
            dst,
            slot: slot_u16,
            primed,
        })?;
        Some(dst)
    }

    fn emit_borrow_const(&mut self, val: &Value) -> Option<RefSlot> {
        let id = self.intern_const(val.clone())?;
        let dst = self.alloc_ref()?;
        self.emit(Instr::BorrowConst { dst, id })?;
        Some(dst)
    }
}
