use std::sync::Arc;

use diodor_syntax::{Expr, ExprKind, OperatorKind};

use super::antecedent::{AntecedentCheck, MAX_EXPANSION_DEPTH, SAFE_INT_LIMIT, SlotPrecond};
use super::antecedent_analyze::AntecedentAnalyzer;
use super::antecedent_classify::{
    BoundDomainShape, Inv2Window, as_binary, is_std_sequences_op, resolve_user_operator,
    same_param_ident,
};

impl<'m, 'p> AntecedentAnalyzer<'m, 'p, '_> {
    pub(super) fn analyze_binary(
        &mut self,
        left: &'m Expr<'p>,
        op: OperatorKind,
        right: &'m Expr<'p>,
    ) {
        match op {
            OperatorKind::Equal => self.analyze_equality(left, right),
            OperatorKind::Less
            | OperatorKind::LessEqual
            | OperatorKind::Greater
            | OperatorKind::GreaterEqual => self.analyze_int_cmp(left, op, right),
            _ => self.prefix_total = false,
        }
    }

    fn analyze_equality(&mut self, left: &'m Expr<'p>, right: &'m Expr<'p>) {
        if let Some((slot, primed)) = self.state_slot(left)
            && let ExprKind::Boolean(expected) = self.resolve_ident(right).kind
        {
            self.push_check(AntecedentCheck::SlotBool {
                slot,
                primed,
                expected,
            });
            self.push_precond(SlotPrecond::Bool { slot, primed });
            return;
        }
        if let Some((lhs, true)) = self.state_slot(left) {
            if let Some((rhs, false)) = self.state_slot(right) {
                self.push_check(AntecedentCheck::PrimedEqSlot { lhs, rhs });
                self.push_precond(SlotPrecond::SafeInt {
                    slot: lhs,
                    primed: true,
                });
                self.push_precond(SlotPrecond::SafeInt {
                    slot: rhs,
                    primed: false,
                });
                return;
            }
            if let Some((rhs, delta)) = self.match_slot_plus_const(right)
                && rhs == lhs
            {
                self.push_check(AntecedentCheck::PrimedEqSlotPlusConst { slot: lhs, delta });
                self.push_precond(SlotPrecond::SafeInt {
                    slot: lhs,
                    primed: false,
                });
                self.push_precond(SlotPrecond::SafeInt {
                    slot: lhs,
                    primed: true,
                });
                return;
            }
            if let ExprKind::Identifier(bound) = self.resolve_ident(right).kind
                && matches!(
                    self.bound_shapes.get(bound),
                    Some(BoundDomainShape::SafeInts)
                )
            {
                self.push_precond(SlotPrecond::SafeInt {
                    slot: lhs,
                    primed: true,
                });
                self.bound_eq_primed.insert(bound, lhs);
                return;
            }
        }
        let saved = self.preconds.len();
        if self.prove_int_expr_total(left) && self.prove_int_expr_total(right) {
            return;
        }
        self.preconds.truncate(saved);
        if self.prove_model_or_array_eq_total(left, right) {
            return;
        }
        self.preconds.truncate(saved);
        self.prefix_total = false;
    }

    fn push_slot_int_cmp(
        &mut self,
        lhs_slot: usize,
        lhs_offset: i32,
        rhs_slot: Option<usize>,
        rhs_const: i32,
        strict: bool,
    ) {
        self.push_check(AntecedentCheck::SlotIntCmp {
            lhs_slot,
            lhs_offset,
            rhs_slot,
            rhs_const,
            strict,
        });
        self.push_precond(SlotPrecond::SafeInt {
            slot: lhs_slot,
            primed: false,
        });
        if let Some(rs) = rhs_slot {
            self.push_precond(SlotPrecond::SafeInt {
                slot: rs,
                primed: false,
            });
        }
    }

    fn analyze_int_cmp(&mut self, left: &'m Expr<'p>, op: OperatorKind, right: &'m Expr<'p>) {
        let (lhs, rhs, strict) = match op {
            OperatorKind::Less => (left, right, true),
            OperatorKind::LessEqual => (left, right, false),
            OperatorKind::Greater => (right, left, true),
            OperatorKind::GreaterEqual => (right, left, false),
            _ => {
                self.prefix_total = false;
                return;
            }
        };
        if let Some((lhs_slot, false)) = self.state_slot(lhs) {
            if let Some((rhs_slot, false)) = self.state_slot(rhs) {
                self.push_slot_int_cmp(lhs_slot, 0, Some(rhs_slot), 0, strict);
                if !strict {
                    self.record_lo_le_curr(lhs_slot, rhs_slot);
                }
                return;
            }
            if let Some((rhs_slot, span_const)) = self.match_slot_plus_const(rhs) {
                self.push_slot_int_cmp(lhs_slot, 0, Some(rhs_slot), span_const, strict);
                if strict && span_const > 0 {
                    self.record_curr_lt_lo_plus(lhs_slot, rhs_slot, span_const);
                }
                return;
            }
        }
        if let Some((lhs_slot, lhs_offset)) = self.match_slot_plus_const(lhs)
            && let Some(rhs_const) = self.const_int(rhs)
        {
            self.push_slot_int_cmp(lhs_slot, lhs_offset, None, rhs_const, strict);
            return;
        }
        if self.prove_int_expr_total(lhs) && self.prove_int_expr_total(rhs) {
            return;
        }
        self.prefix_total = false;
    }

    const fn record_lo_le_curr(&mut self, lo_slot: usize, curr_slot: usize) {
        if self.inv2.is_none() {
            self.inv2 = Some(Inv2Window {
                lo_slot,
                curr_slot,
                span_const: 0,
            });
        }
    }

    const fn record_curr_lt_lo_plus(&mut self, curr_slot: usize, lo_slot: usize, span_const: i32) {
        if let Some(w) = &mut self.inv2
            && w.lo_slot == lo_slot
            && w.curr_slot == curr_slot
        {
            w.span_const = span_const;
        }
    }

    pub(super) fn match_slot_plus_const(&self, expr: &'m Expr<'p>) -> Option<(usize, i32)> {
        let (left, OperatorKind::Plus, right) =
            as_binary(self.resolve_ident(expr), self.model.environment())?
        else {
            return None;
        };
        let (slot, false) = self.state_slot(left)? else {
            return None;
        };
        let offset = self.const_int(right)?;
        Some((slot, offset))
    }

    pub(super) fn prove_int_expr_total(&mut self, expr: &'m Expr<'p>) -> bool {
        self.prove_int_expr_bound(expr).is_some()
    }

    pub(super) fn prove_int_expr_bound(&mut self, expr: &'m Expr<'p>) -> Option<i64> {
        let expr = self.resolve_ident(expr);
        if let Some(n) = self.const_int(expr) {
            let abs = i64::from(n).abs();
            return (abs <= i64::from(i32::MAX)).then_some(abs);
        }
        if let Some((slot, primed)) = self.state_slot(expr) {
            self.push_precond(SlotPrecond::SafeInt { slot, primed });
            return Some(i64::from(SAFE_INT_LIMIT));
        }
        if let Some((left, op, right)) = as_binary(expr, self.model.environment())
            && matches!(
                op,
                OperatorKind::Plus | OperatorKind::Minus | OperatorKind::Times
            )
        {
            let a = self.prove_int_expr_bound(left)?;
            let b = self.prove_int_expr_bound(right)?;
            let bound = match op {
                OperatorKind::Times => a.checked_mul(b)?,
                _ => a.checked_add(b)?,
            };
            return (bound <= i64::from(i32::MAX)).then_some(bound);
        }
        match &expr.kind {
            ExprKind::Identifier(name) => matches!(
                self.bound_shapes.get(name),
                Some(BoundDomainShape::SafeInts)
            )
            .then_some(i64::from(SAFE_INT_LIMIT)),
            ExprKind::GlobalCall {
                slot, arguments, ..
            } => self.prove_int_call_bound(*slot, arguments),
            _ => None,
        }
    }

    fn prove_int_call_bound(&mut self, slot: usize, arguments: &'m [Expr<'p>]) -> Option<i64> {
        if arguments.len() == 1 && is_std_sequences_op(slot, "Len", self.model) {
            return self
                .prove_model_seq_total(&arguments[0])
                .then_some(i64::from(SAFE_INT_LIMIT));
        }
        if self.eval_depth >= MAX_EXPANSION_DEPTH {
            return None;
        }
        let (_, params, body) = resolve_user_operator(self.model, slot, arguments.len())?;
        self.eval_depth += 1;
        let saved = self.param_exprs.clone();
        for (formal, arg) in params.iter().zip(arguments.iter()) {
            self.param_exprs
                .insert(formal.name.text, self.resolve_ident(arg));
        }
        let bound = match &self.resolve_ident(body).kind {
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                if self.prove_int_cmp_cond_total(condition) {
                    Some(
                        self.prove_int_expr_bound(then_branch)?
                            .max(self.prove_int_expr_bound(else_branch)?),
                    )
                } else {
                    None
                }
            }
            _ => self.prove_int_expr_bound(body),
        };
        self.param_exprs = saved;
        self.eval_depth -= 1;
        bound
    }

    pub(super) fn prove_int_cmp_cond_total(&mut self, expr: &'m Expr<'p>) -> bool {
        let Some((left, op, right)) = as_binary(self.resolve_ident(expr), self.model.environment())
        else {
            return false;
        };
        matches!(
            op,
            OperatorKind::Less
                | OperatorKind::LessEqual
                | OperatorKind::Greater
                | OperatorKind::GreaterEqual
                | OperatorKind::Equal
        ) && self.prove_int_expr_total(left)
            && self.prove_int_expr_total(right)
    }

    pub(super) fn prove_model_or_array_eq_total(
        &mut self,
        left: &'m Expr<'p>,
        right: &'m Expr<'p>,
    ) -> bool {
        let saved = self.preconds.len();
        if self.is_untyped_model_expr(left) && self.prove_untyped_model_expr_total(right) {
            return true;
        }
        self.preconds.truncate(saved);
        if let Some(lf) = self.prove_model_array_total(left)
            && let Some(rf) = self.prove_model_array_total(right)
            && lf == rf
        {
            return true;
        }
        self.preconds.truncate(saved);
        false
    }

    fn is_untyped_model_expr(&self, expr: &'m Expr<'p>) -> bool {
        matches!(
            self.resolve_ident(expr).kind,
            ExprKind::Identifier(name)
                if matches!(self.bound_shapes.get(name), Some(BoundDomainShape::UntypedModels))
        )
    }

    pub(super) fn prove_untyped_model_expr_total(&mut self, expr: &'m Expr<'p>) -> bool {
        let expr = self.resolve_ident(expr);
        if self.is_untyped_model_expr(expr) {
            return true;
        }
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &expr.kind
        else {
            return false;
        };
        let Some((eff_id, params, body)) =
            resolve_user_operator(self.model, *slot, arguments.len())
        else {
            return false;
        };
        if !self.visiting.insert(eff_id) {
            return false;
        }
        let saved = self.param_exprs.clone();
        for (formal, arg) in params.iter().zip(arguments.iter()) {
            self.param_exprs
                .insert(formal.name.text, self.resolve_ident(arg));
        }
        let ok = self.prove_indexed_model_elem(body);
        self.param_exprs = saved;
        self.visiting.remove(&eff_id);
        ok
    }

    fn prove_indexed_model_elem(&mut self, expr: &'m Expr<'p>) -> bool {
        let ExprKind::Index { target, arguments } = &self.resolve_ident(expr).kind else {
            return false;
        };
        if arguments.len() != 1 {
            return false;
        }
        let Some(window) = self.inv2.filter(|w| w.span_const > 0) else {
            return false;
        };
        let Ok(min_len) = usize::try_from(window.span_const) else {
            return false;
        };
        self.match_window_plus_one(&arguments[0], window)
            && self.prove_model_seq_min_len(target, min_len)
    }

    fn match_window_plus_one(&self, expr: &'m Expr<'p>, w: Inv2Window) -> bool {
        let env = self.model.environment();
        let Some((left, OperatorKind::Plus, right)) = as_binary(self.resolve_ident(expr), env)
        else {
            return false;
        };
        if self.const_int(right) != Some(1) {
            return false;
        }
        let Some((c, OperatorKind::Minus, l)) = as_binary(self.resolve_ident(left), env) else {
            return false;
        };
        self.state_slot(c) == Some((w.curr_slot, false))
            && self.state_slot(l) == Some((w.lo_slot, false))
    }

    pub(super) fn prove_model_seq_total(&mut self, expr: &'m Expr<'p>) -> bool {
        self.prove_model_seq_min_len(expr, 0)
    }

    fn prove_model_seq_min_len(&mut self, expr: &'m Expr<'p>, min_len: usize) -> bool {
        let expr = self.resolve_ident(expr);
        if min_len == 0
            && let Some((left, OperatorKind::Concat, right)) =
                as_binary(expr, self.model.environment())
        {
            return self.prove_model_seq_total(left) && self.prove_model_seq_total(right);
        }
        match &expr.kind {
            ExprKind::Field { target, field } => {
                let target = self.resolve_ident(target);
                if let ExprKind::Identifier(name) = target.kind
                    && let Some(BoundDomainShape::ModelArrayRecords(f)) =
                        self.bound_shapes.get(name)
                {
                    return min_len == 0 && f.as_ref() == field.text;
                }
                if let Some((slot, primed)) = self.state_slot(target) {
                    self.push_precond(SlotPrecond::ModelArrayRecord {
                        slot,
                        primed,
                        field: Arc::from(field.text),
                        min_len,
                    });
                    return true;
                }
                if min_len == 0
                    && let Some(arr_field) = self.prove_model_array_total(target)
                    && arr_field.as_ref() == field.text
                {
                    return true;
                }
                false
            }
            ExprKind::GlobalCall {
                slot, arguments, ..
            } if arguments.len() == 3
                && min_len == 0
                && is_std_sequences_op(*slot, "SubSeq", self.model) =>
            {
                self.prove_subseq_total(&arguments[0], &arguments[1], &arguments[2])
            }
            _ => false,
        }
    }

    fn match_window_plus_k(&self, expr: &'m Expr<'p>, w: Inv2Window) -> Option<i32> {
        let env = self.model.environment();
        let expr = self.resolve_ident(expr);
        if let Some((c, OperatorKind::Minus, l)) = as_binary(expr, env)
            && self.state_slot(c) == Some((w.curr_slot, false))
            && self.state_slot(l) == Some((w.lo_slot, false))
        {
            return Some(0);
        }
        let (left, OperatorKind::Plus, right) = as_binary(expr, env)? else {
            return None;
        };
        let offset = self.const_int(right)?;
        let (c, OperatorKind::Minus, l) = as_binary(self.resolve_ident(left), env)? else {
            return None;
        };
        (self.state_slot(c) == Some((w.curr_slot, false))
            && self.state_slot(l) == Some((w.lo_slot, false)))
        .then_some(offset)
    }

    fn same_seq_field(&self, a: &'m Expr<'p>, b: &'m Expr<'p>) -> bool {
        let (
            ExprKind::Field {
                target: ta,
                field: fa,
            },
            ExprKind::Field {
                target: tb,
                field: fb,
            },
        ) = (&self.resolve_ident(a).kind, &self.resolve_ident(b).kind)
        else {
            return false;
        };
        if fa.text != fb.text {
            return false;
        }
        let (ta, tb) = (self.resolve_ident(ta), self.resolve_ident(tb));
        if let (ExprKind::Identifier(na), ExprKind::Identifier(nb)) = (&ta.kind, &tb.kind) {
            return na == nb;
        }
        self.state_slot(ta).is_some() && self.state_slot(ta) == self.state_slot(tb)
    }

    fn is_non_negative_int(&mut self, expr: &'m Expr<'p>, w: Inv2Window, depth: usize) -> bool {
        if depth >= 4 {
            return false;
        }
        let expr = self.resolve_ident(expr);
        if self.const_int(expr).is_some_and(|v| v >= 0)
            || self.match_window_plus_k(expr, w).is_some_and(|k| k >= 0)
        {
            return true;
        }
        if let Some((l, op, r)) = as_binary(expr, self.model.environment()) {
            return match op {
                OperatorKind::Plus => {
                    self.is_non_negative_int(l, w, depth + 1)
                        && self.is_non_negative_int(r, w, depth + 1)
                }
                OperatorKind::Minus => {
                    (self.const_int(l).is_some_and(|v| v >= w.span_const)
                        && self.match_window_plus_k(r, w) == Some(0))
                        || (self.match_slot_plus_const(l) == Some((w.lo_slot, w.span_const))
                            && self.state_slot(r) == Some((w.curr_slot, false)))
                }
                _ => false,
            };
        }
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &expr.kind
        else {
            return false;
        };
        if arguments.len() == 1 && is_std_sequences_op(*slot, "Len", self.model) {
            return true;
        }
        let Some((_, params, body)) = resolve_user_operator(self.model, *slot, arguments.len())
        else {
            return false;
        };
        let saved = self.param_exprs.clone();
        for (formal, arg) in params.iter().zip(arguments.iter()) {
            self.param_exprs
                .insert(formal.name.text, self.resolve_ident(arg));
        }
        let ok = match &self.resolve_ident(body).kind {
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.is_non_negative_int(then_branch, w, depth + 1)
                    && self.is_non_negative_int(else_branch, w, depth + 1)
            }
            _ => self.is_non_negative_int(body, w, depth + 1),
        };
        self.param_exprs = saved;
        ok
    }

    fn expr_is_ge_one(&mut self, expr: &'m Expr<'p>, w: Inv2Window) -> bool {
        let expr = self.resolve_ident(expr);
        if self.const_int(expr).is_some_and(|v| v >= 1)
            || self.match_window_plus_k(expr, w).is_some_and(|k| k >= 1)
        {
            return true;
        }
        if let Some((l, OperatorKind::Plus, r)) = as_binary(expr, self.model.environment()) {
            return self.is_non_negative_int(l, w, 0) && self.const_int(r).is_some_and(|v| v >= 1);
        }
        false
    }

    fn expr_is_le_seq_len(
        &mut self,
        seq: &'m Expr<'p>,
        expr: &'m Expr<'p>,
        w: Inv2Window,
        is_bound_field: bool,
        depth: usize,
    ) -> bool {
        if depth >= 4 {
            return false;
        }
        let expr = self.resolve_ident(expr);
        if !is_bound_field
            && (self.const_int(expr).is_some_and(|v| v <= w.span_const)
                || self.match_window_plus_k(expr, w).is_some_and(|k| k <= 1))
        {
            return true;
        }
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &expr.kind
        else {
            return false;
        };
        if arguments.len() == 1 && is_std_sequences_op(*slot, "Len", self.model) {
            return self.same_seq_field(seq, &arguments[0]);
        }
        let Some((_, params, body)) = resolve_user_operator(self.model, *slot, arguments.len())
        else {
            return false;
        };
        let saved = self.param_exprs.clone();
        for (formal, arg) in params.iter().zip(arguments.iter()) {
            self.param_exprs
                .insert(formal.name.text, self.resolve_ident(arg));
        }
        let ok = match &self.resolve_ident(body).kind {
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let is_min = as_binary(self.resolve_ident(condition), self.model.environment())
                    .is_some_and(|(lhs, op, rhs)| match op {
                        OperatorKind::Less | OperatorKind::LessEqual => {
                            same_param_ident(lhs, then_branch) && same_param_ident(rhs, else_branch)
                        }
                        OperatorKind::Greater | OperatorKind::GreaterEqual => {
                            same_param_ident(lhs, else_branch) && same_param_ident(rhs, then_branch)
                        }
                        _ => false,
                    });
                if is_min {
                    self.expr_is_le_seq_len(seq, then_branch, w, is_bound_field, depth + 1)
                        || self.expr_is_le_seq_len(seq, else_branch, w, is_bound_field, depth + 1)
                } else {
                    self.expr_is_le_seq_len(seq, then_branch, w, is_bound_field, depth + 1)
                        && self.expr_is_le_seq_len(seq, else_branch, w, is_bound_field, depth + 1)
                }
            }
            _ => self.expr_is_le_seq_len(seq, body, w, is_bound_field, depth + 1),
        };
        self.param_exprs = saved;
        ok
    }

    fn prove_subseq_total(&mut self, seq: &'m Expr<'p>, m: &'m Expr<'p>, n: &'m Expr<'p>) -> bool {
        let Some(window) = self.inv2.filter(|w| w.span_const > 0) else {
            return false;
        };
        let Ok(min_len) = usize::try_from(window.span_const) else {
            return false;
        };
        let is_bound_field = matches!(
            &self.resolve_ident(seq).kind,
            ExprKind::Field { target, .. }
                if matches!(self.resolve_ident(target).kind, ExprKind::Identifier(_))
        );
        let seq_ok = if is_bound_field {
            self.prove_model_seq_total(seq)
        } else {
            self.prove_model_seq_min_len(seq, min_len)
        };
        if !seq_ok || !self.prove_int_expr_total(m) || !self.prove_int_expr_total(n) {
            return false;
        }
        if let (Some(mv), Some(nv)) = (self.const_int(m), self.const_int(n))
            && mv > nv
        {
            return true;
        }
        self.expr_is_ge_one(m, window) && self.expr_is_le_seq_len(seq, n, window, is_bound_field, 0)
    }

    pub(super) fn prove_model_array_total(&mut self, expr: &'m Expr<'p>) -> Option<Arc<str>> {
        let expr = self.resolve_ident(expr);
        if let ExprKind::Identifier(name) = expr.kind
            && let Some(BoundDomainShape::ModelArrayRecords(field)) = self.bound_shapes.get(name)
        {
            return Some(Arc::clone(field));
        }
        if let Some((slot, primed)) = self.state_slot(expr) {
            let field = Arc::<str>::from("elems");
            self.push_precond(SlotPrecond::ModelArrayRecord {
                slot,
                primed,
                field: Arc::clone(&field),
                min_len: 0,
            });
            return Some(field);
        }
        match &expr.kind {
            ExprKind::Record(fields) if fields.len() == 1 => self
                .prove_model_seq_total(&fields[0].value)
                .then(|| Arc::from(fields[0].name.text)),
            ExprKind::Except { target, updates } if updates.len() == 1 => {
                self.prove_array_except_total(target, &updates[0])
            }
            ExprKind::GlobalCall {
                slot, arguments, ..
            } => {
                if self.eval_depth >= MAX_EXPANSION_DEPTH {
                    return None;
                }
                let (_, params, body) = resolve_user_operator(self.model, *slot, arguments.len())?;
                self.eval_depth += 1;
                let saved = self.param_exprs.clone();
                for (formal, arg) in params.iter().zip(arguments.iter()) {
                    self.param_exprs
                        .insert(formal.name.text, self.resolve_ident(arg));
                }
                let res = self.prove_model_array_total(body);
                self.param_exprs = saved;
                self.eval_depth -= 1;
                res
            }
            _ => None,
        }
    }

    fn prove_array_except_total(
        &mut self,
        target: &'m Expr<'p>,
        update: &'m diodor_syntax::ExceptUpdate<'p>,
    ) -> Option<Arc<str>> {
        let window = self.inv2.filter(|w| w.span_const > 0)?;
        let min_len = usize::try_from(window.span_const).ok()?;
        let [
            diodor_syntax::ExceptSelector::Field { name: field, .. },
            diodor_syntax::ExceptSelector::Index { arguments, .. },
        ] = update.selectors.as_slice()
        else {
            return None;
        };
        if arguments.len() != 1
            || !self.match_window_plus_one(&arguments[0], window)
            || !self.prove_untyped_model_expr_total(&update.value)
        {
            return None;
        }
        let (slot, primed) = self.state_slot(target)?;
        let field_arc = Arc::<str>::from(field.text);
        self.push_precond(SlotPrecond::ModelArrayRecord {
            slot,
            primed,
            field: Arc::clone(&field_arc),
            min_len,
        });
        Some(field_arc)
    }
}
