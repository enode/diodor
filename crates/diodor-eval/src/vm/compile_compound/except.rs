//! `EXCEPT` and `UNCHANGED` lowering for the Tier 2 register bytecode VM.

use diodor_syntax::{
    ExceptSelector, ExceptUpdate, Expr, ExprKind, LocalDefinitionKind, QuantifierBindings,
};

use diodor_values::Value;

use crate::environment::{Scope, Target};

use super::super::compile::{RegTy, VmCompiler, strip_group};
use super::super::ir::Instr;
use super::super::value::{RefSlot, Reg};

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn compile_except(
        &mut self,
        target: &'ast Expr<'src>,
        updates: &'ast [ExceptUpdate<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some((first, rest)) = updates.split_first() {
            let saved_code = self.code.len();
            let saved_regs = self.next_reg;
            let saved_ref = self.next_ref;
            if let Some(base_ref) = self.try_compile_ref(target, scope, primed) {
                if let [u1, u2] = updates
                    && let Some(dst) =
                        self.try_compile_ref_except_pair(base_ref, (u1, u2), scope, primed)
                {
                    self.next_ref = saved_ref;
                    return Some((dst, RegTy::Boxed));
                }
                if let Some(mut cur) =
                    self.compile_one_ref_except_update(base_ref, first, scope, primed)
                {
                    let mut written_keys: Option<Vec<Value>> =
                        self.outer_const_index_key(first, scope).map(|k| vec![k]);
                    for update in rest {
                        let borrow_base = self.can_borrow_except_at(
                            base_ref,
                            update,
                            written_keys.as_deref(),
                            scope,
                        );
                        if let Some(keys) = &mut written_keys {
                            if let Some(k) = self.outer_const_index_key(update, scope) {
                                keys.push(k);
                            } else {
                                written_keys = None;
                            }
                        }
                        cur = self.compile_one_except_update(
                            cur,
                            borrow_base,
                            update,
                            scope,
                            primed,
                        )?;
                    }
                    self.next_ref = saved_ref;
                    return Some((cur, RegTy::Boxed));
                }
            }
            self.code.truncate(saved_code);
            self.next_reg = saved_regs;
            self.next_ref = saved_ref;
        }
        let (mut cur, _) = self.compile_expr(target, scope, primed)?;
        for update in updates {
            cur = self.compile_one_except_update(cur, None, update, scope, primed)?;
        }
        Some((cur, RegTy::Boxed))
    }

    fn outer_const_index_key(
        &self,
        update: &'ast ExceptUpdate<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<Value> {
        let ExceptSelector::Index { arguments, .. } = update.selectors.first()? else {
            return None;
        };
        let [arg] = arguments.as_slice() else {
            return None;
        };
        self.try_eval_const(arg, scope)
    }

    fn can_borrow_except_at(
        &self,
        base_ref: RefSlot,
        update: &'ast ExceptUpdate<'src>,
        written: Option<&[Value]>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<RefSlot> {
        let prev = written?;
        let key = self.outer_const_index_key(update, scope)?;
        let disjoint = prev
            .iter()
            .all(|p| !key.same_representation(p) && self.native.eq(&key, p) == Ok(false));
        disjoint.then_some(base_ref)
    }

    fn try_compile_ref_except_pair(
        &mut self,
        base: RefSlot,
        (u1, u2): (&'ast ExceptUpdate<'src>, &'ast ExceptUpdate<'src>),
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let k1_val = self.outer_const_index_key(u1, scope)?;
        let k2_val = self.outer_const_index_key(u2, scope)?;
        if k1_val.same_representation(&k2_val) || self.native.eq(&k1_val, &k2_val) != Ok(false) {
            return None;
        }
        let saved_code = self.code.len();
        let saved_regs = self.next_reg;
        let saved_ref = self.next_ref;
        let res = (|| {
            let (k1, v1) = self.compile_pair_side(base, u1, scope, primed)?;
            let (k2, v2) = self.compile_pair_side(base, u2, scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefExceptPair {
                dst,
                base,
                k1,
                v1,
                k2,
                v2,
            })?;
            Some(dst)
        })();
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_regs;
            self.next_ref = saved_ref;
        }
        res
    }

    fn compile_pair_side(
        &mut self,
        base: RefSlot,
        update: &'ast ExceptUpdate<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, Reg)> {
        let saved_at_val = self.at_val.take();
        let saved_at_ref = self.at_ref.take();
        let saved_ref = self.next_ref;
        let need_at = expr_uses_at(&update.value);
        let out = match update.selectors.as_slice() {
            [ExceptSelector::Index { arguments, .. }] if arguments.len() == 1 => {
                let (k, kty) = self.compile_expr(&arguments[0], scope, primed)?;
                if need_at {
                    let at_slot = self.alloc_ref()?;
                    self.emit_borrow_key(at_slot, base, k, kty)?;
                    self.at_ref = Some(at_slot);
                }
                let (v, _) = self.compile_expr(&update.value, scope, primed)?;
                Some((k, v))
            }
            [
                ExceptSelector::Index { arguments: a1, .. },
                ExceptSelector::Index { arguments: a2, .. },
            ] if a1.len() == 1 && a2.len() == 1 => {
                let (k1, k1_ty) = self.compile_expr(&a1[0], scope, primed)?;
                let (k2, k2_ty) = self.compile_expr(&a2[0], scope, primed)?;
                let mid = self.alloc_ref()?;
                self.emit_borrow_key(mid, base, k1, k1_ty)?;
                if need_at {
                    let at_slot = self.alloc_ref()?;
                    self.emit_borrow_key(at_slot, mid, k2, k2_ty)?;
                    self.at_ref = Some(at_slot);
                }
                let (inner_v, _) = self.compile_expr(&update.value, scope, primed)?;
                let row_dst = self.alloc_reg()?;
                self.emit(Instr::RefExcept1 {
                    dst: row_dst,
                    base: mid,
                    key: k2,
                    val: inner_v,
                })?;
                Some((k1, row_dst))
            }
            _ => None,
        };
        self.next_ref = saved_ref;
        self.at_val = saved_at_val;
        self.at_ref = saved_at_ref;
        out
    }

    fn compile_one_ref_except_update(
        &mut self,
        base: RefSlot,
        update: &'ast ExceptUpdate<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let saved_at_val = self.at_val.take();
        let saved_at_ref = self.at_ref.take();
        let dst = self.alloc_reg()?;
        let res = match update.selectors.as_slice() {
            [sel] => self.compile_ref_except_level1(dst, base, sel, &update.value, scope, primed),
            [s1, s2] => {
                self.compile_ref_except_level2(dst, base, (s1, s2), &update.value, scope, primed)
            }
            _ => None,
        };
        self.at_val = saved_at_val;
        self.at_ref = saved_at_ref;
        res
    }

    fn compile_ref_except_level1(
        &mut self,
        dst: Reg,
        base: RefSlot,
        sel: &'ast ExceptSelector<'src>,
        val_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let need_at = expr_uses_at(val_expr);
        match sel {
            ExceptSelector::Index { arguments, .. } if arguments.len() == 1 => {
                let (key, kty) = self.compile_expr(&arguments[0], scope, primed)?;
                if need_at {
                    let at_slot = self.alloc_ref()?;
                    if kty == RegTy::Int {
                        self.emit(Instr::BorrowTupleAt {
                            dst: at_slot,
                            base,
                            idx: key,
                        })?;
                    } else {
                        self.emit(Instr::BorrowIndex {
                            dst: at_slot,
                            base,
                            key,
                        })?;
                    }
                    self.at_ref = Some(at_slot);
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::RefExcept1 {
                    dst,
                    base,
                    key,
                    val,
                })?;
                Some(dst)
            }
            ExceptSelector::Field { name, .. } => {
                let fid = self.intern_field(name.text)?;
                if need_at {
                    let at_slot = self.alloc_ref()?;
                    self.emit(Instr::BorrowField {
                        dst: at_slot,
                        base,
                        field: fid,
                    })?;
                    self.at_ref = Some(at_slot);
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::RefExceptField {
                    dst,
                    base,
                    field: fid,
                    val,
                })?;
                Some(dst)
            }
            ExceptSelector::Index { .. } => None,
        }
    }

    fn compile_ref_except_level2(
        &mut self,
        dst: Reg,
        base: RefSlot,
        (s1, s2): (&'ast ExceptSelector<'src>, &'ast ExceptSelector<'src>),
        val_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let need_at = expr_uses_at(val_expr);
        match (s1, s2) {
            (
                ExceptSelector::Index { arguments: a1, .. },
                ExceptSelector::Index { arguments: a2, .. },
            ) if a1.len() == 1 && a2.len() == 1 => {
                let (k1, k1_ty) = self.compile_expr(&a1[0], scope, primed)?;
                let (k2, k2_ty) = self.compile_expr(&a2[0], scope, primed)?;
                if need_at {
                    let mid = self.alloc_ref()?;
                    let at_slot = self.alloc_ref()?;
                    self.emit_borrow_key(mid, base, k1, k1_ty)?;
                    self.emit_borrow_key(at_slot, mid, k2, k2_ty)?;
                    self.at_ref = Some(at_slot);
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::RefExcept2 {
                    dst,
                    base,
                    k1,
                    k2,
                    val,
                })?;
                Some(dst)
            }
            (ExceptSelector::Field { name, .. }, ExceptSelector::Index { arguments, .. })
                if arguments.len() == 1 =>
            {
                let fid = self.intern_field(name.text)?;
                let (idx, idx_ty) = self.compile_expr(&arguments[0], scope, primed)?;
                if need_at {
                    let mid = self.alloc_ref()?;
                    let at_slot = self.alloc_ref()?;
                    self.emit(Instr::BorrowField {
                        dst: mid,
                        base,
                        field: fid,
                    })?;
                    self.emit_borrow_key(at_slot, mid, idx, idx_ty)?;
                    self.at_ref = Some(at_slot);
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::RefExceptFieldIndex {
                    dst,
                    base,
                    field: fid,
                    idx,
                    val,
                })?;
                Some(dst)
            }
            _ => None,
        }
    }

    fn emit_borrow_key(&mut self, dst: RefSlot, base: RefSlot, key: Reg, ty: RegTy) -> Option<()> {
        if ty == RegTy::Int {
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

    fn compile_one_except_update(
        &mut self,
        base: Reg,
        borrow_base: Option<RefSlot>,
        update: &'ast ExceptUpdate<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let saved_at_val = self.at_val.take();
        let saved_at_ref = self.at_ref.take();
        let saved_ref = self.next_ref;
        let dst = self.alloc_reg()?;
        let res = match update.selectors.as_slice() {
            [sel] => self.compile_except_level1(
                (dst, base, borrow_base),
                sel,
                &update.value,
                scope,
                primed,
            ),
            [s1, s2] => self.compile_except_level2(
                (dst, base, borrow_base),
                (s1, s2),
                &update.value,
                scope,
                primed,
            ),
            _ => None,
        };
        self.next_ref = saved_ref;
        self.at_val = saved_at_val;
        self.at_ref = saved_at_ref;
        res
    }

    fn compile_except_level1(
        &mut self,
        (dst, base, borrow_base): (Reg, Reg, Option<RefSlot>),
        sel: &'ast ExceptSelector<'src>,
        val_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let need_at = expr_uses_at(val_expr);
        match sel {
            ExceptSelector::Index { arguments, .. } if arguments.len() == 1 => {
                let (key, kty) = self.compile_expr(&arguments[0], scope, primed)?;
                if need_at {
                    if let Some(bref) = borrow_base {
                        let at_slot = self.alloc_ref()?;
                        self.emit_borrow_key(at_slot, bref, key, kty)?;
                        self.at_ref = Some(at_slot);
                    } else {
                        let at_reg = self.alloc_reg()?;
                        self.emit(Instr::BoxIndex {
                            dst: at_reg,
                            target: base,
                            key,
                        })?;
                        self.at_val = Some((at_reg, RegTy::Any));
                    }
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::Except1 {
                    dst,
                    base,
                    key,
                    val,
                })?;
                Some(dst)
            }
            ExceptSelector::Field { name, .. } => {
                let fid = self.intern_field(name.text)?;
                if need_at {
                    let at_reg = self.alloc_reg()?;
                    self.emit(Instr::BoxField {
                        dst: at_reg,
                        target: base,
                        field: fid,
                    })?;
                    self.at_val = Some((at_reg, RegTy::Any));
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::ExceptField {
                    dst,
                    base,
                    field: fid,
                    val,
                })?;
                Some(dst)
            }
            ExceptSelector::Index { .. } => None,
        }
    }

    fn compile_except_field_index(
        &mut self,
        (dst, base): (Reg, Reg),
        field_name: &'src str,
        arg: &'ast Expr<'src>,
        val_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        let fid = self.intern_field(field_name)?;
        let (idx, _) = self.compile_expr(arg, scope, primed)?;
        if expr_uses_at(val_expr) {
            let mid = self.alloc_reg()?;
            let at_reg = self.alloc_reg()?;
            self.emit(Instr::BoxField {
                dst: mid,
                target: base,
                field: fid,
            })?;
            self.emit(Instr::BoxIndex {
                dst: at_reg,
                target: mid,
                key: idx,
            })?;
            self.at_val = Some((at_reg, RegTy::Any));
        }
        let (val, _) = self.compile_expr(val_expr, scope, primed)?;
        self.emit(Instr::ExceptFieldIndex {
            dst,
            base,
            field: fid,
            idx,
            val,
        })?;
        Some(dst)
    }

    fn compile_except_level2(
        &mut self,
        (dst, base, borrow_base): (Reg, Reg, Option<RefSlot>),
        (s1, s2): (&'ast ExceptSelector<'src>, &'ast ExceptSelector<'src>),
        val_expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<Reg> {
        match (s1, s2) {
            (
                ExceptSelector::Index { arguments: a1, .. },
                ExceptSelector::Index { arguments: a2, .. },
            ) if a1.len() == 1 && a2.len() == 1 => {
                let (k1, k1_ty) = self.compile_expr(&a1[0], scope, primed)?;
                let (k2, k2_ty) = self.compile_expr(&a2[0], scope, primed)?;
                if expr_uses_at(val_expr) {
                    if let Some(bref) = borrow_base {
                        let mid = self.alloc_ref()?;
                        let at_slot = self.alloc_ref()?;
                        self.emit_borrow_key(mid, bref, k1, k1_ty)?;
                        self.emit_borrow_key(at_slot, mid, k2, k2_ty)?;
                        self.at_ref = Some(at_slot);
                    } else {
                        let mid = self.alloc_reg()?;
                        let at_reg = self.alloc_reg()?;
                        self.emit(Instr::BoxIndex {
                            dst: mid,
                            target: base,
                            key: k1,
                        })?;
                        self.emit(Instr::BoxIndex {
                            dst: at_reg,
                            target: mid,
                            key: k2,
                        })?;
                        self.at_val = Some((at_reg, RegTy::Any));
                    }
                }
                let (val, _) = self.compile_expr(val_expr, scope, primed)?;
                self.emit(Instr::Except2 {
                    dst,
                    base,
                    k1,
                    k2,
                    val,
                })?;
                Some(dst)
            }
            (ExceptSelector::Field { name, .. }, ExceptSelector::Index { arguments, .. })
                if arguments.len() == 1 =>
            {
                self.compile_except_field_index(
                    (dst, base),
                    name.text,
                    &arguments[0],
                    val_expr,
                    scope,
                    primed,
                )
            }
            _ => None,
        }
    }

    pub(in crate::vm) fn compile_unchanged(
        &mut self,
        operand: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        let mut slots = Vec::new();
        if self.collect_unchanged_slots(operand, scope, &mut slots, 0) && !slots.is_empty() {
            let dst = self.alloc_reg()?;
            let mut jumps = Vec::with_capacity(slots.len());
            for (i, slot) in slots.iter().enumerate() {
                let slot_u16 = u16::try_from(*slot).ok()?;
                self.mark_read_slot(*slot, false);
                self.mark_read_slot(*slot, true);
                self.emit(Instr::SlotEqPrimed {
                    dst,
                    slot: slot_u16,
                })?;
                if i + 1 < slots.len() {
                    jumps.push(self.emit(Instr::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    })?);
                }
            }
            let end_pc = self.cur_pc()?;
            for j in jumps {
                self.patch_jump(j, end_pc)?;
            }
            return Some((dst, RegTy::Bool));
        }
        let target = match &strip_group(operand).kind {
            ExprKind::Tuple(items) if items.len() == 1 => &items[0],
            _ => operand,
        };
        let (cur_r, _) = self.compile_expr(target, scope, false)?;
        let (nxt_r, _) = self.compile_expr(target, scope, true)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::ValEq {
            dst,
            lhs: cur_r,
            rhs: nxt_r,
            negate: false,
        })?;
        Some((dst, RegTy::Bool))
    }

    fn collect_unchanged_slots(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        out: &mut Vec<usize>,
        depth: usize,
    ) -> bool {
        if depth > 6 {
            return false;
        }
        match &strip_group(expr).kind {
            ExprKind::Tuple(items) => items
                .iter()
                .all(|i| self.collect_unchanged_slots(i, scope, out, depth)),
            ExprKind::StateRead { name, slot }
                if self.lookup_local(name).is_none()
                    && scope.lookup(name).is_none()
                    && self.env.variables.slot(name) == Some(*slot) =>
            {
                out.push(*slot);
                true
            }
            ExprKind::Identifier(name)
                if self.lookup_local(name).is_none() && scope.lookup(name).is_none() =>
            {
                if let Some(slot) = self.env.variables.slot(name) {
                    out.push(slot);
                    return true;
                }
                self.env.operator(name).is_some_and(|op| {
                    op.scope.is_empty()
                        && matches!(op.target, Target::Definition { parameters, body }
                            if parameters.len() == 0
                            && self.collect_unchanged_slots(body, &Scope::default(), out, depth + 1))
                })
            }
            ExprKind::GlobalRead { name, slot }
                if self.lookup_local(name).is_none() && scope.lookup(name).is_none() =>
            {
                self.env
                    .global_slot(name, *slot)
                    .and_then(|b| b.operator.as_ref())
                    .is_some_and(|op| {
                        op.scope.is_empty()
                            && matches!(op.target, Target::Definition { parameters, body }
                                if parameters.len() == 0
                                && self.collect_unchanged_slots(body, &Scope::default(), out, depth + 1))
                    })
            }
            _ => false,
        }
    }
}

fn expr_uses_at(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::At => true,
        ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::OperatorArgument(_) => false,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::Lambda { body: inner, .. } => expr_uses_at(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => expr_uses_at(left) || expr_uses_at(right),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => expr_uses_at(condition) || expr_uses_at(then_branch) || expr_uses_at(else_branch),
        ExprKind::Tuple(xs)
        | ExprKind::Set(xs)
        | ExprKind::CartesianProduct { factors: xs, .. }
        | ExprKind::Call { arguments: xs, .. }
        | ExprKind::GlobalCall { arguments: xs, .. } => xs.iter().any(expr_uses_at),
        ExprKind::Index { target, arguments } => {
            expr_uses_at(target) || arguments.iter().any(expr_uses_at)
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
            fields.iter().any(|f| expr_uses_at(&f.value))
        }
        ExprKind::Junction { items, .. } => items.iter().any(|i| expr_uses_at(&i.operand)),
        ExprKind::Case { arms, other } => {
            arms.iter()
                .any(|a| expr_uses_at(&a.condition) || expr_uses_at(&a.value))
                || other.as_deref().is_some_and(expr_uses_at)
        }
        ExprKind::SetFilter { bound, predicate } => {
            expr_uses_at(&bound.domain) || expr_uses_at(predicate)
        }
        ExprKind::SetMap { element, bounds }
        | ExprKind::Function {
            bounds,
            body: element,
        } => expr_uses_at(element) || bounds.iter().any(|b| expr_uses_at(&b.domain)),
        _ => expr_uses_at_complex(expr),
    }
}

fn expr_uses_at_complex(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::Quantifier { bindings, body, .. } => {
            expr_uses_at(body)
                || match bindings {
                    QuantifierBindings::Bounded(bs) => bs.iter().any(|b| expr_uses_at(&b.domain)),
                    QuantifierBindings::Unbounded(_) => false,
                }
        }
        ExprKind::Choose {
            domain, predicate, ..
        } => domain.as_deref().is_some_and(expr_uses_at) || expr_uses_at(predicate),
        ExprKind::Let { definitions, body } => {
            expr_uses_at(body)
                || definitions.iter().any(|d| match &d.kind {
                    LocalDefinitionKind::Operator { body, .. } => expr_uses_at(body),
                    LocalDefinitionKind::Function { bounds, body, .. } => {
                        expr_uses_at(body) || bounds.iter().any(|b| expr_uses_at(&b.domain))
                    }
                    LocalDefinitionKind::Recursive(_) => false,
                    LocalDefinitionKind::Instance { .. } => true,
                })
        }
        ExprKind::Except { target, updates } => {
            expr_uses_at(target)
                || updates.iter().any(|u| {
                    u.selectors.iter().any(|s| match s {
                        ExceptSelector::Index { arguments, .. } => {
                            arguments.iter().any(expr_uses_at)
                        }
                        ExceptSelector::Field { .. } => false,
                    }) || expr_uses_at(&u.value)
                })
        }
        _ => true,
    }
}
