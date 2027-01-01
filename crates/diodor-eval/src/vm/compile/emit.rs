//! Bytecode emission, register/slot allocation, constant/universe interning,
//! and compile-time constant-purity analysis for the Tier 2 VM compiler.

use std::rc::Rc;
use std::sync::Arc;

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings};
use diodor_values::{Enumeration, FunctionLayout, Kind, Origin, RecordLayout, Value};

use crate::environment::{Binding, Datum, Parameter, Scope, Target};
use crate::operators::Lookup;
use crate::{Context, Evaluator, ValueFrame};

use super::super::ir::{BitsetBinOp, ConstDomainTable, Instr};
use super::super::value::SetUse;
use super::super::value::{
    ConstId, FieldId, LayoutId, MAX_CODE_LEN, MAX_REFS, MAX_SET_ITERS, MAX_VEC_BUFS, RefSlot, Reg,
    UnivId, Universe,
};
use super::analysis::{is_pure_vm_builtin, strip_group};
use super::{ElemShape, LocalVal, MAX_CONST_DOMAIN_ELEMS, RegTy, VmCompiler};

/// Whether a set can become a bit mask, which does not hold what TLC converts
/// an item to. `S \X T`, such as the positions of a grid, always can.
#[inline]
pub(in crate::vm) fn fits_mask(set: &Value) -> bool {
    set.origin().is_list_or_product()
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn emit(&mut self, instr: Instr) -> Option<u16> {
        if self.code.len() >= MAX_CODE_LEN {
            return None;
        }
        let pc = u16::try_from(self.code.len()).ok()?;
        self.code.push(instr);
        Some(pc)
    }

    pub(in crate::vm) fn cur_pc(&self) -> Option<u16> {
        u16::try_from(self.code.len()).ok()
    }

    pub(in crate::vm) fn patch_jump(&mut self, pc: u16, target: u16) -> Option<()> {
        let slot = self.code.get_mut(usize::from(pc))?;
        match slot {
            Instr::Jump { target: t }
            | Instr::CallSub { target: t }
            | Instr::JumpIfFalse { target: t, .. }
            | Instr::JumpIfTrue { target: t, .. }
            | Instr::JumpIfLazyDone { target: t, .. }
            | Instr::IterBitsetNext { done: t, .. }
            | Instr::IterIntNext { done: t, .. }
            | Instr::IterConstNextRef { done: t, .. }
            | Instr::IterSetNextRef { done: t, .. }
            | Instr::IterSetNextBox { done: t, .. }
            | Instr::IterPowerSetNext { done: t, .. }
            | Instr::RecMemoLookup { miss: t, .. }
            | Instr::MemoLoad { miss: t, .. }
            | Instr::ParentMemoLoad { miss: t, .. }
            | Instr::ValueMemoLoad { miss: t, .. }
            | Instr::DagLinInit { base_hit: t, .. }
            | Instr::DagLinIterNext { done: t, .. }
            | Instr::ChooseUniqueOwner { miss: t, .. }
            | Instr::RefChooseUniqueOwner { miss: t, .. } => {
                *t = target;
                Some(())
            }
            _ => None,
        }
    }

    pub(in crate::vm) fn intern_rec_op_id(&mut self, op_id: u64) -> Option<u8> {
        if let Some(pos) = self.rec_op_ids.iter().position(|&id| id == op_id) {
            return u8::try_from(pos).ok();
        }
        let id = u8::try_from(self.rec_op_ids.len()).ok()?;
        self.rec_op_ids.push(op_id);
        Some(id)
    }

    pub(in crate::vm) fn intern_parent_memo_site(
        &mut self,
        site_id: u64,
        ret_univ: u16,
        is_target: bool,
    ) -> Option<u8> {
        let key = (site_id, ret_univ, is_target);
        if let Some(pos) = self.parent_memo_sites.iter().position(|&s| s == key) {
            return u8::try_from(pos).ok();
        }
        let id = u8::try_from(self.parent_memo_sites.len()).ok()?;
        self.parent_memo_sites.push(key);
        Some(id)
    }

    pub(in crate::vm) fn alloc_reg(&mut self) -> Option<Reg> {
        if self.next_reg >= self.next_pinned {
            return None;
        }
        let r = self.next_reg;
        self.next_reg = r.checked_add(1)?;
        if self.next_reg > self.max_reg {
            self.max_reg = self.next_reg;
        }
        Some(r)
    }

    pub(in crate::vm) fn alloc_pinned_reg(&mut self) -> Option<Reg> {
        if self.next_pinned <= self.max_reg {
            return None;
        }
        let r = self.next_pinned;
        self.next_pinned = r.checked_sub(1)?;
        Some(r)
    }

    pub(in crate::vm) const fn reclaim_temps(&mut self, mark: u8) {
        if mark < self.next_reg {
            self.next_reg = mark;
        }
    }

    pub(in crate::vm) fn alloc_ref(&mut self) -> Option<RefSlot> {
        if usize::from(self.next_ref) >= MAX_REFS {
            return None;
        }
        let s = self.next_ref;
        self.next_ref = s.checked_add(1)?;
        if self.next_ref > self.max_ref {
            self.max_ref = self.next_ref;
        }
        if !self.ref_subset_univs.is_empty() {
            self.ref_subset_univs.retain(|(slot, _)| *slot != s);
        }
        Some(s)
    }

    pub(in crate::vm) fn alloc_iter(&mut self) -> Option<u8> {
        let id = self.next_iter;
        self.next_iter = id.checked_add(1)?;
        Some(id)
    }

    pub(in crate::vm) fn alloc_set_iter(&mut self) -> Option<u8> {
        if usize::from(self.next_set_iter) >= MAX_SET_ITERS {
            return None;
        }
        let id = self.next_set_iter;
        self.next_set_iter = id.checked_add(1)?;
        if self.next_set_iter > self.max_set_iter {
            self.max_set_iter = self.next_set_iter;
        }
        Some(id)
    }

    pub(in crate::vm) fn alloc_vec_buf(&mut self) -> Option<u8> {
        if usize::from(self.next_vec_buf) >= MAX_VEC_BUFS {
            return None;
        }
        let id = self.next_vec_buf;
        self.next_vec_buf = id.checked_add(1)?;
        if self.next_vec_buf > self.max_vec_buf {
            self.max_vec_buf = self.next_vec_buf;
        }
        Some(id)
    }

    pub(in crate::vm) const fn alloc_lazy_bit(&mut self) -> Option<u8> {
        if self.next_lazy_bit >= self.next_pure_lazy_bit {
            return None;
        }
        let b = self.next_lazy_bit;
        self.next_lazy_bit = b + 1;
        Some(b)
    }

    pub(in crate::vm) const fn alloc_pure_lazy_bit(&mut self) -> Option<u8> {
        if self.next_pure_lazy_bit <= self.next_lazy_bit {
            return None;
        }
        self.next_pure_lazy_bit -= 1;
        Some(self.next_pure_lazy_bit)
    }

    pub(in crate::vm) const fn mark_read_slot(&mut self, slot: usize, primed: bool) {
        if primed {
            self.reads_primed = true;
            if self.primed_read_mask != u64::MAX {
                if slot < 64 {
                    self.primed_read_mask |= 1_u64 << slot;
                } else {
                    self.primed_read_mask = u64::MAX;
                }
            }
            return;
        }
        if self.read_mask != u64::MAX {
            if slot < 64 {
                self.read_mask |= 1_u64 << slot;
            } else {
                self.read_mask = u64::MAX;
            }
        }
    }

    pub(in crate::vm) fn intern_field(&mut self, name: &str) -> Option<FieldId> {
        if let Some(pos) = self.fields.iter().position(|f| f.as_ref() == name) {
            return FieldId::try_from(pos).ok();
        }
        let id = FieldId::try_from(self.fields.len()).ok()?;
        self.fields.push(Arc::from(name));
        Some(id)
    }

    pub(in crate::vm) fn intern_const(&mut self, val: Value) -> Option<ConstId> {
        // A filter becomes a plain set where it is stored, which the interpreter
        // does.
        if self.set_use != SetUse::Test && val.origin().stored() != val.origin() {
            return None;
        }
        if let Some(pos) = self.consts.iter().position(|c| c.same_representation(&val)) {
            return ConstId::try_from(pos).ok();
        }
        let id = ConstId::try_from(self.consts.len()).ok()?;
        self.consts.push(val);
        Some(id)
    }

    pub(in crate::vm) fn intern_bitset(&mut self, bits: u64) -> Option<u16> {
        if let Some(pos) = self.bitsets.iter().position(|&b| b == bits) {
            return u16::try_from(pos).ok();
        }
        let id = u16::try_from(self.bitsets.len()).ok()?;
        self.bitsets.push(bits);
        Some(id)
    }

    pub(in crate::vm) fn intern_record_layout(&mut self, names: &[&str]) -> Option<LayoutId> {
        if let Some(pos) = self
            .record_layouts
            .iter()
            .position(|l| l.matches(names.iter().copied()))
        {
            return LayoutId::try_from(pos).ok();
        }
        let layout = RecordLayout::new(names.iter().copied()).ok()?;
        let id = LayoutId::try_from(self.record_layouts.len()).ok()?;
        self.record_layouts.push(layout);
        Some(id)
    }

    pub(in crate::vm) fn intern_func_layout(&mut self, keys: Vec<Value>) -> Option<LayoutId> {
        let layout = FunctionLayout::new(keys).ok()?;
        let id = LayoutId::try_from(self.func_layouts.len()).ok()?;
        self.func_layouts.push(layout);
        Some(id)
    }

    pub(in crate::vm) fn intern_const_domain(&mut self, vals: Vec<Value>) -> Option<u16> {
        let id = u16::try_from(self.const_domains.len()).ok()?;
        self.const_domains.push(Arc::from(vals));
        Some(id)
    }

    pub(in crate::vm) fn intern_const_domain_table(
        &mut self,
        low: i32,
        slices: Vec<Vec<Value>>,
    ) -> Option<u16> {
        let len = u16::try_from(slices.len()).ok()?;
        if len == 0 {
            return None;
        }
        let base_dom = u16::try_from(self.const_domains.len()).ok()?;
        base_dom.checked_add(len)?;
        for slice in slices {
            self.const_domains.push(Arc::from(slice));
        }
        let id = u16::try_from(self.const_domain_tables.len()).ok()?;
        self.const_domain_tables
            .push(ConstDomainTable { low, base_dom, len });
        Some(id)
    }

    pub(in crate::vm) fn lookup_ref_shape(&self, slot: RefSlot) -> Option<ElemShape> {
        self.ref_shapes
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, shape)| *shape)
    }

    pub(in crate::vm) fn lookup_ref_subset_univ(&self, slot: RefSlot) -> Option<UnivId> {
        self.ref_subset_univs
            .iter()
            .rev()
            .find(|(s, _)| *s == slot)
            .map(|(_, univ)| *univ)
    }

    pub(in crate::vm) fn intern_universe(&mut self, set: &Value) -> Option<(UnivId, u64)> {
        self.intern_universe_opts(set, false)
    }

    pub(in crate::vm) fn intern_universe_with_tuples(
        &mut self,
        set: &Value,
    ) -> Option<(UnivId, u64)> {
        self.intern_universe_opts(set, true)
    }

    fn intern_universe_opts(&mut self, set: &Value, allow_tuples: bool) -> Option<(UnivId, u64)> {
        for (idx, u) in self.universes.iter().enumerate() {
            if let Some(mask) = u.value_to_mask(set, &self.atoms) {
                return UnivId::try_from(idx).ok().map(|id| (id, mask));
            }
        }
        let univ = if allow_tuples {
            Universe::from_set_with_tuples(set, &mut self.atoms, self.native)?
        } else {
            Universe::from_set(set, &mut self.atoms, self.native)?
        };
        let mask = univ.full_mask;
        let id = UnivId::try_from(self.universes.len()).ok()?;
        self.universes.push(univ);
        Some((id, mask))
    }

    pub(in crate::vm) fn find_universe_for_set(&self, set: &Value) -> Option<(UnivId, u64)> {
        if !fits_mask(set)
            || set.explicit_set_raw().is_some_and(<[_]>::is_empty)
            || set.interval_bounds().is_some_and(|(lo, hi)| hi < lo)
        {
            return None;
        }
        for (idx, u) in self.universes.iter().enumerate() {
            if let Some(mask) = u.value_to_mask(set, &self.atoms) {
                return UnivId::try_from(idx).ok().map(|id| (id, mask));
            }
        }
        None
    }

    pub(in crate::vm) fn emit_const_value(&mut self, val: &Value) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        if let Some(b) = val.as_bool() {
            self.emit(Instr::LoadBool { dst, val: b })?;
            return Some((dst, RegTy::Bool));
        }
        if let Some(n) = val.as_int() {
            self.emit(Instr::LoadInt { dst, imm: n })?;
            return Some((dst, RegTy::Int));
        }
        if let Some(atom) = self.atoms.intern_value(val) {
            self.emit(Instr::LoadAtom { dst, atom })?;
            return Some((dst, RegTy::Atom));
        }
        if val.kind() == Kind::Set
            && val.interval_bounds().is_none()
            && let Some((univ, bits)) = self.find_universe_for_set(val)
        {
            let id = self.intern_bitset(bits)?;
            self.emit(Instr::LoadBitset { dst, univ, id })?;
            return Some((dst, RegTy::Bitset(univ)));
        }
        let id = self.intern_const(val.clone())?;
        self.emit(Instr::LoadConstBox { dst, id })?;
        Some((dst, RegTy::Boxed))
    }

    /// A set operation for what is compiled now.
    pub(in crate::vm) fn emit_set_bin(
        &mut self,
        dst: Reg,
        op: BitsetBinOp,
        lhs: Reg,
        rhs: Reg,
    ) -> Option<()> {
        let op = (op, self.set_use);
        self.emit(Instr::SetBin { dst, op, lhs, rhs }).map(drop)
    }

    /// Remember that a set is a filter over one that TLC may not list.
    pub(in crate::vm) fn compile_filter_of(
        &mut self,
        (filter, ty): (Reg, RegTy),
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if ty != RegTy::Boxed || self.set_use == SetUse::Elements {
            return Some((filter, ty));
        }
        let domain = strip_group(domain);
        let (of, _) = match &domain.kind {
            ExprKind::FunctionSet { .. }
            | ExprKind::RecordSet(_)
            | ExprKind::CartesianProduct { .. } => self.emit_unlisted()?,
            ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::PowerSet => {
                self.emit_unlisted()?
            }
            ExprKind::StateRead { .. } => self.compile_expr(domain, scope, primed)?,
            ExprKind::ConstSlot { slot, .. }
                if !self.env.const_slot(*slot)?.origin().is_listed() =>
            {
                self.emit_unlisted()?
            }
            _ => return Some((filter, ty)),
        };
        let dst = self.alloc_reg()?;
        self.emit(Instr::SetBin {
            dst,
            op: (BitsetBinOp::Inter, SetUse::Filter),
            lhs: filter,
            rhs: of,
        })?;
        Some((dst, RegTy::Boxed))
    }

    fn emit_unlisted(&mut self) -> Option<(Reg, RegTy)> {
        let set = Value::empty_set().with_origin(Origin::LAZY);
        let id = self.intern_const(set)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadConstBox { dst, id })?;
        Some((dst, RegTy::Boxed))
    }

    pub(in crate::vm) fn lookup_local(&self, name: &str) -> Option<LocalVal<'ast, 'src>> {
        self.locals
            .iter()
            .rev()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    }

    pub(in crate::vm) fn snapshot_locals(&self) -> Rc<[(&'src str, LocalVal<'ast, 'src>)]> {
        Rc::from(self.locals.as_slice())
    }

    pub(in crate::vm) fn snapshot_stack(&self) -> Rc<[usize]> {
        Rc::from(self.call_stack.as_slice())
    }

    pub(in crate::vm) fn try_eval_const(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Value> {
        if self.at_val.is_some() || self.at_ref.is_some() {
            return None;
        }
        let eval_scope = self.build_const_scope(scope);
        if !self.expr_is_pure_const(expr, &eval_scope, 0) {
            return None;
        }
        let empty = ValueFrame::new();
        let ctx = Context::new(self.env, &empty);
        let mut evaluator = Evaluator::new(self.native).with_work_limit(4096);
        let mut run = evaluator.run(ctx);
        let view = crate::View::default().in_scope(&eval_scope);
        // The interpreter tests an item against the sets that `S \cap T` is made
        // of.
        if matches!(self.set_use, SetUse::Test | SetUse::Named)
            && is_part_of_set(expr)
            && let made @ Datum::Deferred(_) = run.eval(expr, view).ok()?
            && made.origin().converts()
        {
            return None;
        }
        let val = run.finite(expr, view).ok()?;
        evaluator.take_effects().is_empty().then_some(val)
    }

    pub(in crate::vm) fn try_materialize_const_domain(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Vec<Value>> {
        if self.at_val.is_some() || self.at_ref.is_some() {
            return None;
        }
        let eval_scope = self.build_const_scope(scope);
        if !self.expr_is_pure_const(expr, &eval_scope, 0) {
            return None;
        }
        let empty = ValueFrame::new();
        let ctx = Context::new(self.env, &empty);
        let mut evaluator = Evaluator::new(self.native).with_work_limit(8192);
        let mut run = evaluator.run(ctx);
        let dom = run
            .eval(expr, crate::View::default().in_scope(&eval_scope))
            .ok()?;
        let order = self.domain_order;
        let mut cursor = crate::compounds::SetCursor::new(&run, &dom, order, expr.span, 0).ok()?;
        if self.in_action && order == Enumeration::Bindings {
            cursor = cursor.with_record_binding_order();
        }
        let mut vals = Vec::new();
        while let Some(v) = cursor.next(&mut run).ok()? {
            if vals.len() >= MAX_CONST_DOMAIN_ELEMS {
                return None;
            }
            vals.push(v);
        }
        evaluator.take_effects().is_empty().then_some(vals)
    }

    fn build_const_scope(&self, base: &Scope<'ast, 'src>) -> Scope<'ast, 'src> {
        if self.locals.is_empty() {
            return base.clone();
        }
        let mut s = base.clone();
        for (name, val) in &self.locals {
            if let LocalVal::Const(v) = val {
                s = s.extend_one(name, Binding::Value(v.clone()));
            }
        }
        s
    }

    pub(super) fn expr_is_pure_const(
        &self,
        expr: &Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        let expr = strip_group(expr);
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. } => true,
            ExprKind::Identifier(name) => self.ident_is_pure_const(name, None, scope, depth),
            ExprKind::GlobalRead { name, slot } => {
                self.ident_is_pure_const(name, Some(*slot), scope, depth)
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => items
                .iter()
                .all(|e| self.expr_is_pure_const(e, scope, depth)),
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.expr_is_pure_const(&f.value, scope, depth)),
            ExprKind::Binary {
                left,
                operator,
                right,
            } => {
                self.binary_op_is_builtin(operator.kind)
                    && self.expr_is_pure_const(left, scope, depth)
                    && self.expr_is_pure_const(right, scope, depth)
            }
            ExprKind::Prefix { operator, operand } => {
                matches!(
                    operator.kind,
                    OperatorKind::Not
                        | OperatorKind::Minus
                        | OperatorKind::PowerSet
                        | OperatorKind::BigUnion
                        | OperatorKind::Domain
                ) && self.expr_is_pure_const(operand, scope, depth)
            }
            ExprKind::Call { name, arguments } => {
                self.call_is_pure_const(name.text, None, arguments, scope, depth)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.call_is_pure_const(name.text, Some(*slot), arguments, scope, depth),
            _ => self.compound_is_pure_const(expr, scope, depth),
        }
    }

    fn compound_is_pure_const(
        &self,
        expr: &Expr<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        match &expr.kind {
            ExprKind::FunctionSet { domain, range } => {
                self.expr_is_pure_const(domain, scope, depth)
                    && self.expr_is_pure_const(range, scope, depth)
            }
            ExprKind::CartesianProduct { factors, .. } => factors
                .iter()
                .all(|f| self.expr_is_pure_const(f, scope, depth)),
            ExprKind::SetFilter { bound, predicate } => {
                self.expr_is_pure_const(&bound.domain, scope, depth)
                    && self.body_const_with_binder(predicate, &bound.binder, scope, depth + 1)
            }
            ExprKind::SetMap { element, bounds } => {
                bounds
                    .iter()
                    .all(|b| self.expr_is_pure_const(&b.domain, scope, depth))
                    && self.body_const_with_bounds(element, bounds, scope, depth + 1)
            }
            ExprKind::Quantifier {
                bindings: QuantifierBindings::Bounded(bounds),
                body,
                ..
            } => {
                bounds
                    .iter()
                    .all(|b| self.expr_is_pure_const(&b.domain, scope, depth))
                    && self.body_const_with_bounds(body, bounds, scope, depth + 1)
            }
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => {
                self.expr_is_pure_const(domain, scope, depth)
                    && self.body_const_with_binder(predicate, binder, scope, depth + 1)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_is_pure_const(condition, scope, depth + 1)
                    && self.expr_is_pure_const(then_branch, scope, depth + 1)
                    && self.expr_is_pure_const(else_branch, scope, depth + 1)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|it| self.expr_is_pure_const(&it.operand, scope, depth + 1)),
            ExprKind::Index { target, arguments } => {
                self.expr_is_pure_const(target, scope, depth + 1)
                    && arguments
                        .iter()
                        .all(|a| self.expr_is_pure_const(a, scope, depth + 1))
            }
            ExprKind::Field { target, .. } => self.expr_is_pure_const(target, scope, depth + 1),
            _ => false,
        }
    }

    fn ident_is_pure_const(
        &self,
        name: &str,
        slot: Option<usize>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if let Some(loc) = self.lookup_local(name) {
            return matches!(loc, LocalVal::Const(_));
        }
        if let Some(lk) = scope.lookup(name) {
            return matches!(lk, Lookup::Binding(Binding::Value(_)) | Lookup::Constant(_));
        }
        if self.env.variables.slot(name).is_some() {
            return false;
        }
        if let Some(s) = slot
            && let Some(b) = self.env.global_slot(name, s)
        {
            if b.constant.is_some() {
                return true;
            }
            return b.pure_state_independent
                && b.operator.as_ref().is_some_and(|op| {
                    matches!(op.target, Target::Definition { parameters, .. } if parameters.len() == 0)
                });
        }
        if self.env.constant(name).is_some() {
            return true;
        }
        if let Some(op) = self.env.operator(name)
            && let Target::Definition { parameters, body } = op.target
            && parameters.len() == 0
        {
            return self.expr_is_pure_const(body, &op.scope, depth + 1);
        }
        false
    }

    fn call_is_pure_const(
        &self,
        name: &str,
        slot: Option<usize>,
        args: &[Expr<'src>],
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        if self.lookup_local(name).is_some() {
            return false;
        }
        if !args
            .iter()
            .all(|a| self.expr_is_pure_const(a, scope, depth + 1))
        {
            return false;
        }
        let scoped_op = match scope.lookup(name) {
            Some(Lookup::Operator(op)) => Some(op.into_owned()),
            Some(_) => return false,
            None => None,
        };
        let binding = if scoped_op.is_none() {
            slot.and_then(|s| self.env.global_slot(name, s))
        } else {
            None
        };
        let op = scoped_op
            .as_ref()
            .or_else(|| binding.and_then(|b| b.operator.as_ref()))
            .or_else(|| self.env.operator(name));
        let Some(op) = op else { return false };
        match op.target {
            Target::Builtin(b) => is_pure_vm_builtin(b),
            Target::Definition { parameters, body } => {
                parameters.len() == args.len()
                    && parameters.iter().all(|p| matches!(p, Parameter::Value(_)))
                    && (binding.is_some_and(|b| b.pure_state_independent)
                        || self.body_const_with_params(body, &op.scope, parameters, depth + 1))
            }
            Target::Function { .. } => false,
        }
    }

    fn body_const_with_params(
        &self,
        body: &Expr<'src>,
        op_scope: &Scope<'ast, 'src>,
        parameters: crate::environment::Parameters<'ast, 'src>,
        depth: usize,
    ) -> bool {
        let mut s = op_scope.clone();
        for p in parameters.iter() {
            s = s.extend_one(p.name(), Binding::Value(Value::bool(false)));
        }
        self.expr_is_pure_const(body, &s, depth)
    }

    fn body_const_with_binder(
        &self,
        body: &Expr<'src>,
        binder: &diodor_syntax::Binder<'src>,
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        let mut s = scope.clone();
        match binder {
            diodor_syntax::Binder::Names(names) | diodor_syntax::Binder::Tuple { names, .. } => {
                for n in names {
                    s = s.extend_one(n.text, Binding::Value(Value::bool(false)));
                }
            }
        }
        self.expr_is_pure_const(body, &s, depth)
    }

    fn body_const_with_bounds(
        &self,
        body: &Expr<'src>,
        bounds: &[diodor_syntax::Bound<'src>],
        scope: &Scope<'ast, 'src>,
        depth: usize,
    ) -> bool {
        let mut s = scope.clone();
        for bound in bounds {
            match &bound.binder {
                diodor_syntax::Binder::Names(names)
                | diodor_syntax::Binder::Tuple { names, .. } => {
                    for n in names {
                        s = s.extend_one(n.text, Binding::Value(Value::bool(false)));
                    }
                }
            }
        }
        self.expr_is_pure_const(body, &s, depth)
    }

    pub(in crate::vm) const fn binary_op_is_builtin(&self, kind: OperatorKind) -> bool {
        use OperatorKind::{
            And, Concat, Equal, Equivalent, Greater, GreaterEqual, Implies, In, IntegerDivide,
            Intersect, Less, LessEqual, Minus, NotEqual, NotIn, Or, Plus, Range, Remainder,
            SetDifference, Subset, SubsetEqual, Superset, SupersetEqual, Times, Union,
        };
        match kind {
            And | Or | Implies | Equivalent | Equal | NotEqual | In | NotIn | Subset
            | SubsetEqual | Superset | SupersetEqual | Intersect | Union | SetDifference => true,
            Plus | Minus | Times | IntegerDivide | Remainder | Less | LessEqual | Greater
            | GreaterEqual | Range | Concat => self.env.fast_binary(kind).is_some(),
            _ => false,
        }
    }
}

fn is_part_of_set(expr: &Expr<'_>) -> bool {
    matches!(&strip_group(expr).kind, ExprKind::Binary { operator, .. }
        if matches!(operator.kind, OperatorKind::Intersect | OperatorKind::SetDifference))
}
