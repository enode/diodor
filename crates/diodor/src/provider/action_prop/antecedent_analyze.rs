use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use diodor_model::{DeclarationId, Model};
use diodor_syntax::{Expr, ExprKind, LocalDefinitionKind, OperatorKind};
use diodor_values::Native;

use super::antecedent::{
    AntecedentCheck, GuardedAntecedentCheck, MAX_EXPANSION_DEPTH, SAFE_INT_LIMIT, SlotPrecond,
};
use super::antecedent_classify::{
    BoundDomainShape, Inv2Window, as_binary, eval_const_expr, is_std_sequences_op,
    resolve_user_operator, same_param_ident, strip_group,
};

pub(super) struct AntecedentAnalyzer<'m, 'p, 'a> {
    pub(super) model: &'m Model<'m, 'p, 'm, 'm>,
    pub(super) num_vars: usize,
    pub(super) bound_shapes: HashMap<&'p str, BoundDomainShape>,
    pub(super) param_exprs: HashMap<&'p str, &'m Expr<'p>>,
    pub(super) local_defs: HashMap<&'p str, &'m Expr<'p>>,
    pub(super) native: Native<'a>,
    pub(super) preconds: Vec<SlotPrecond>,
    pub(super) inv2: Option<Inv2Window>,
    pub(super) bound_eq_primed: HashMap<&'p str, usize>,
    pub(super) pending_range_guard: Option<usize>,
    pub(super) checks: Vec<GuardedAntecedentCheck>,
    pub(super) prefix_total: bool,
    pub(super) eval_depth: usize,
    pub(super) visiting: HashSet<DeclarationId>,
}

impl<'m, 'p, 'a> AntecedentAnalyzer<'m, 'p, 'a> {
    pub(super) fn new(
        model: &'m Model<'m, 'p, 'm, 'm>,
        num_vars: usize,
        bound_shapes: HashMap<&'p str, BoundDomainShape>,
        native: Native<'a>,
    ) -> Self {
        Self {
            model,
            num_vars,
            bound_shapes,
            param_exprs: HashMap::new(),
            local_defs: HashMap::new(),
            native,
            preconds: Vec::new(),
            inv2: None,
            bound_eq_primed: HashMap::new(),
            pending_range_guard: None,
            checks: Vec::new(),
            prefix_total: true,
            eval_depth: 0,
            visiting: HashSet::new(),
        }
    }

    pub(super) fn push_precond(&mut self, precond: SlotPrecond) {
        if !self.preconds.contains(&precond) {
            self.preconds.push(precond);
        }
    }

    pub(super) fn push_check(&mut self, check: AntecedentCheck) {
        self.checks.push(GuardedAntecedentCheck {
            preconds: self.preconds.clone(),
            check,
        });
    }

    pub(super) fn resolve_ident<'b>(&'b self, expr: &'m Expr<'p>) -> &'m Expr<'p> {
        let mut cur = strip_group(expr);
        for _ in 0..MAX_EXPANSION_DEPTH {
            if let ExprKind::Identifier(name) = cur.kind {
                if let Some(&mapped) = self.param_exprs.get(name) {
                    cur = strip_group(mapped);
                    continue;
                }
                if let Some(&mapped) = self.local_defs.get(name) {
                    cur = strip_group(mapped);
                    continue;
                }
            }
            break;
        }
        cur
    }

    pub(super) fn state_slot(&self, expr: &'m Expr<'p>) -> Option<(usize, bool)> {
        let expr = self.resolve_ident(expr);
        match &expr.kind {
            ExprKind::StateRead { slot, .. } if *slot < self.num_vars => Some((*slot, false)),
            ExprKind::Postfix { operator, operand } if operator.kind == OperatorKind::Prime => {
                if let ExprKind::StateRead { slot, .. } = self.resolve_ident(operand).kind
                    && slot < self.num_vars
                {
                    Some((slot, true))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn const_int(&self, expr: &'m Expr<'p>) -> Option<i32> {
        let expr = self.resolve_ident(expr);
        match &expr.kind {
            ExprKind::Int(n) => (*n).abs().le(&SAFE_INT_LIMIT).then_some(*n),
            _ => eval_const_expr(self.model, expr, self.native)?
                .as_int()
                .filter(|n| n.abs() <= SAFE_INT_LIMIT),
        }
    }

    pub(super) fn analyze_conjunct(&mut self, expr: &'m Expr<'p>, depth: usize) {
        if depth > MAX_EXPANSION_DEPTH {
            self.prefix_total = false;
            self.pending_range_guard = None;
            return;
        }
        if !self.prefix_total {
            self.try_attach_range_else_unchanged(expr);
            return;
        }
        let expr = self.resolve_ident(expr);
        match &expr.kind {
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                for item in items {
                    self.analyze_conjunct(&item.operand, depth + 1);
                    if !self.prefix_total && self.pending_range_guard.is_none() {
                        return;
                    }
                }
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.analyze_conjunct(left, depth + 1);
                if self.prefix_total || self.pending_range_guard.is_some() {
                    self.analyze_conjunct(right, depth + 1);
                }
            }
            ExprKind::Let { definitions, body } => {
                self.analyze_let(definitions, body, depth + 1);
            }
            ExprKind::GlobalRead { slot, .. } => {
                if let Some((eff_id, _, body)) = resolve_user_operator(self.model, *slot, 0)
                    && self.visiting.insert(eff_id)
                {
                    self.analyze_conjunct(body, depth + 1);
                    self.visiting.remove(&eff_id);
                } else {
                    self.prefix_total = false;
                }
            }
            ExprKind::GlobalCall {
                slot, arguments, ..
            } => {
                self.analyze_global_call(*slot, arguments, depth + 1);
            }
            _ => self.analyze_atomic(expr),
        }
    }

    fn analyze_let(
        &mut self,
        definitions: &'m [diodor_syntax::LocalDefinition<'p>],
        body: &'m Expr<'p>,
        depth: usize,
    ) {
        let saved = self.local_defs.clone();
        for def in definitions {
            let LocalDefinitionKind::Operator {
                name: diodor_syntax::OperatorName::Named(name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                self.prefix_total = false;
                return;
            };
            if !parameters.is_empty() {
                self.prefix_total = false;
                return;
            }
            if self.name_is_live(name.text) {
                self.prefix_total = false;
                return;
            }
            self.local_defs.insert(name.text, def_body);
        }
        self.analyze_conjunct(body, depth);
        self.local_defs = saved;
    }

    fn analyze_global_call(&mut self, slot: usize, arguments: &'m [Expr<'p>], depth: usize) {
        let Some((eff_id, params, body)) = resolve_user_operator(self.model, slot, arguments.len())
        else {
            self.prefix_total = false;
            return;
        };
        if !self.visiting.insert(eff_id) {
            self.prefix_total = false;
            return;
        }
        let saved = self.param_exprs.clone();
        if !self.bind_params(params, arguments) {
            self.visiting.remove(&eff_id);
            self.prefix_total = false;
            return;
        }
        self.analyze_conjunct(body, depth);
        self.param_exprs = saved;
        self.visiting.remove(&eff_id);
    }

    fn analyze_atomic(&mut self, expr: &'m Expr<'p>) {
        if let Some((slot, primed)) = self.state_slot(expr) {
            self.push_check(AntecedentCheck::SlotBool {
                slot,
                primed,
                expected: true,
            });
            self.push_precond(SlotPrecond::Bool { slot, primed });
            return;
        }
        if let ExprKind::Prefix { operator, operand } = &expr.kind {
            if operator.kind == OperatorKind::Not
                && let Some((slot, primed)) = self.state_slot(operand)
            {
                self.push_check(AntecedentCheck::SlotBool {
                    slot,
                    primed,
                    expected: false,
                });
                self.push_precond(SlotPrecond::Bool { slot, primed });
                return;
            }
            if operator.kind == OperatorKind::Unchanged
                && let Some((mask, slots)) = self.extract_unchanged_slots(operand)
            {
                self.push_check(AntecedentCheck::UnchangedSlots { mask, slots });
                return;
            }
        }
        if let ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } = &expr.kind
        {
            self.analyze_if(condition, then_branch, else_branch);
            return;
        }
        if let Some((left, op, right)) = as_binary(expr, self.model.environment()) {
            self.analyze_binary(left, op, right);
            return;
        }
        self.prefix_total = false;
    }

    fn analyze_if(
        &mut self,
        condition: &'m Expr<'p>,
        then_branch: &'m Expr<'p>,
        else_branch: &'m Expr<'p>,
    ) {
        if let Some((val_slot, val_primed, lo_slot, span_const)) =
            self.match_out_of_window_cond(condition)
            && let Some(then_bool) = self.first_bool_guard(then_branch)
            && let Some((else_mask, else_slots)) = self.match_unchanged_branch(else_branch)
        {
            self.push_check(AntecedentCheck::RangeBranchGuard {
                val_slot,
                val_primed,
                lo_slot,
                span_const,
                then_bool,
                else_unchanged_mask: else_mask,
                else_unchanged_slots: else_slots,
            });
            self.pending_range_guard = Some(self.checks.len() - 1);
            self.prefix_total = false;
            return;
        }
        if self.prove_total_if_action(condition, then_branch, else_branch) {
            return;
        }
        self.prefix_total = false;
    }

    fn prove_total_if_action(
        &mut self,
        condition: &'m Expr<'p>,
        then_branch: &'m Expr<'p>,
        else_branch: &'m Expr<'p>,
    ) -> bool {
        let saved_preconds = self.preconds.len();
        let ok = self.prove_int_cmp_cond_total(condition)
            && self.prove_action_branch_total(then_branch, condition, 0)
            && self.prove_action_branch_total(else_branch, condition, 0);
        if !ok {
            self.preconds.truncate(saved_preconds);
        }
        ok
    }

    fn prove_action_branch_total(
        &mut self,
        expr: &'m Expr<'p>,
        cond: &'m Expr<'p>,
        depth: usize,
    ) -> bool {
        if depth > MAX_EXPANSION_DEPTH {
            return false;
        }
        let expr = self.resolve_ident(expr);
        match &expr.kind {
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => items
                .iter()
                .all(|i| self.prove_action_branch_total(&i.operand, cond, depth + 1)),
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.prove_action_branch_total(left, cond, depth + 1)
                    && self.prove_action_branch_total(right, cond, depth + 1)
            }
            ExprKind::Let { definitions, body } => {
                self.prove_let_branch_total(definitions, body, cond, depth)
            }
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Unchanged => {
                let Some((_, slots)) = self.extract_unchanged_slots(operand) else {
                    return false;
                };
                for slot in slots {
                    self.push_precond(SlotPrecond::SelfEqSafe {
                        slot,
                        primed: false,
                    });
                    self.push_precond(SlotPrecond::SelfEqSafe { slot, primed: true });
                }
                true
            }
            _ => self.prove_eq_branch_total(expr, cond),
        }
    }

    fn prove_let_branch_total(
        &mut self,
        definitions: &'m [diodor_syntax::LocalDefinition<'p>],
        body: &'m Expr<'p>,
        cond: &'m Expr<'p>,
        depth: usize,
    ) -> bool {
        let saved = self.local_defs.clone();
        for def in definitions {
            let LocalDefinitionKind::Operator {
                name: diodor_syntax::OperatorName::Named(name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                self.local_defs = saved;
                return false;
            };
            if !parameters.is_empty() {
                self.local_defs = saved;
                return false;
            }
            if self.name_is_live(name.text) {
                self.local_defs = saved;
                return false;
            }
            self.local_defs.insert(name.text, def_body);
        }
        let ok = self.prove_action_branch_total(body, cond, depth + 1);
        self.local_defs = saved;
        ok
    }

    fn prove_eq_branch_total(&mut self, expr: &'m Expr<'p>, cond: &'m Expr<'p>) -> bool {
        let Some((left, OperatorKind::Equal, right)) = as_binary(expr, self.model.environment())
        else {
            return false;
        };
        let saved = self.preconds.len();
        if self.prove_int_expr_total(left) && self.prove_int_expr_total(right) {
            return true;
        }
        self.preconds.truncate(saved);
        let ok = matches!(
            (
                self.prove_model_array_total(left),
                self.prove_write_to_file_array_total(right, cond),
            ),
            (Some(lf), Some(rf)) if lf == rf
        );
        if !ok {
            self.preconds.truncate(saved);
        }
        ok
    }

    fn prove_write_to_file_array_total(
        &mut self,
        expr: &'m Expr<'p>,
        cond: &'m Expr<'p>,
    ) -> Option<Arc<str>> {
        if let Some(f) = self.prove_model_array_total(expr) {
            return Some(f);
        }
        let expr = self.resolve_ident(expr);
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &expr.kind
        else {
            return None;
        };
        let [file_arg, off_arg, data_arg] = arguments.as_slice() else {
            return None;
        };
        let (_, params, body) = resolve_user_operator(self.model, *slot, 3)?;
        if params.len() != 3 || !self.body_is_safe_overlay_array(body) {
            return None;
        }
        let file_field = self.prove_model_array_total(file_arg)?;
        let (off_slot, off_primed) = self.state_slot(off_arg)?;
        self.push_precond(SlotPrecond::NonNegSafeInt {
            slot: off_slot,
            primed: off_primed,
        });
        let data_field = self.prove_positive_slice_array_total(data_arg, cond)?;
        (file_field == data_field).then_some(file_field)
    }

    fn body_is_safe_overlay_array(&self, body: &'m Expr<'p>) -> bool {
        let mut cur = strip_group(body);
        if let ExprKind::Let { body: inner, .. } = &cur.kind {
            cur = strip_group(inner);
        }
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &cur.kind
        else {
            return false;
        };
        if arguments.len() != 2 {
            return false;
        }
        let Some((_, _, mk_body)) = resolve_user_operator(self.model, *slot, 2) else {
            return false;
        };
        let ExprKind::Record(fields) = &strip_group(mk_body).kind else {
            return false;
        };
        fields.len() == 1 && matches!(strip_group(&arguments[1]).kind, ExprKind::Function { .. })
    }

    fn prove_positive_slice_array_total(
        &mut self,
        expr: &'m Expr<'p>,
        cond: &'m Expr<'p>,
    ) -> Option<Arc<str>> {
        let expr = self.resolve_ident(expr);
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &expr.kind
        else {
            return None;
        };
        let [arr_arg, start_arg, end_arg] = arguments.as_slice() else {
            return None;
        };
        if self.const_int(start_arg) != Some(0) {
            return None;
        }
        let (_, _, body) = resolve_user_operator(self.model, *slot, 3)?;
        let ExprKind::Record(fields) = &strip_group(body).kind else {
            return None;
        };
        if fields.len() != 1 {
            return None;
        }
        let ExprKind::GlobalCall {
            slot: sub_slot,
            arguments: sub_args,
            ..
        } = &strip_group(&fields[0].value).kind
        else {
            return None;
        };
        if sub_args.len() != 3 || !is_std_sequences_op(*sub_slot, "SubSeq", self.model) {
            return None;
        }
        let (cond_l, OperatorKind::Greater, cond_r) =
            as_binary(strip_group(cond), self.model.environment())?
        else {
            return None;
        };
        if !same_param_ident(cond_l, end_arg) || self.const_int(cond_r) != Some(0) {
            return None;
        }
        let max_len = self.extract_min_const_bound(end_arg)?;
        let min_len = usize::try_from(max_len).ok()?;
        let (arr_slot, arr_primed) = self.state_slot(arr_arg)?;
        let field = Arc::<str>::from(fields[0].name.text);
        self.push_precond(SlotPrecond::ModelArrayRecord {
            slot: arr_slot,
            primed: arr_primed,
            field: Arc::clone(&field),
            min_len,
        });
        Some(field)
    }

    fn extract_min_const_bound(&self, expr: &'m Expr<'p>) -> Option<i32> {
        let resolved = self.resolve_ident(expr);
        if let Some(c) = self.const_int(resolved) {
            return (c > 0).then_some(c);
        }
        let ExprKind::GlobalCall {
            slot, arguments, ..
        } = &resolved.kind
        else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }
        let (_, _, body) = resolve_user_operator(self.model, *slot, 2)?;
        let ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } = &strip_group(body).kind
        else {
            return None;
        };
        let is_min = as_binary(strip_group(condition), self.model.environment()).is_some_and(
            |(lhs, op, rhs)| match op {
                OperatorKind::Less | OperatorKind::LessEqual => {
                    same_param_ident(lhs, then_branch) && same_param_ident(rhs, else_branch)
                }
                OperatorKind::Greater | OperatorKind::GreaterEqual => {
                    same_param_ident(lhs, else_branch) && same_param_ident(rhs, then_branch)
                }
                _ => false,
            },
        );
        if !is_min {
            return None;
        }
        self.const_int(&arguments[0])
            .filter(|&c| c > 0)
            .or_else(|| self.const_int(&arguments[1]).filter(|&c| c > 0))
    }

    fn try_attach_range_else_unchanged(&mut self, expr: &'m Expr<'p>) {
        let Some(idx) = self.pending_range_guard.take() else {
            return;
        };
        if let Some((mask, slots)) = self.match_unchanged_branch(expr)
            && let AntecedentCheck::RangeBranchGuard {
                else_unchanged_mask,
                else_unchanged_slots,
                ..
            } = &mut self.checks[idx].check
        {
            *else_unchanged_mask |= mask;
            else_unchanged_slots.extend(slots);
        }
    }

    fn match_out_of_window_cond(&self, expr: &'m Expr<'p>) -> Option<(usize, bool, usize, i32)> {
        let env = self.model.environment();
        let (left, OperatorKind::Or, right) = as_binary(self.resolve_ident(expr), env)? else {
            return None;
        };
        let (l1, OperatorKind::Less, r1) = as_binary(self.resolve_ident(left), env)? else {
            return None;
        };
        let (l2, OperatorKind::GreaterEqual, r2) = as_binary(self.resolve_ident(right), env)?
        else {
            return None;
        };
        let (v_slot, v_primed) = self.resolve_val_slot(l1)?;
        if self.resolve_val_slot(l2)? != (v_slot, v_primed) {
            return None;
        }
        let (lo_slot, false) = self.state_slot(r1)? else {
            return None;
        };
        let (r2_lo, span_const) = self.match_slot_plus_const(r2)?;
        (r2_lo == lo_slot).then_some((v_slot, v_primed, lo_slot, span_const))
    }

    pub(super) fn resolve_val_slot(&self, expr: &'m Expr<'p>) -> Option<(usize, bool)> {
        if let Some(slot) = self.state_slot(expr) {
            return Some(slot);
        }
        if let ExprKind::Identifier(name) = self.resolve_ident(expr).kind
            && let Some(&primed_slot) = self.bound_eq_primed.get(name)
        {
            return Some((primed_slot, true));
        }
        None
    }

    fn first_bool_guard(&self, expr: &'m Expr<'p>) -> Option<(usize, bool)> {
        let mut cur = self.resolve_ident(expr);
        for _ in 0..MAX_EXPANSION_DEPTH {
            match &cur.kind {
                ExprKind::Junction {
                    kind: OperatorKind::And,
                    items,
                } => cur = self.resolve_ident(&items.first()?.operand),
                ExprKind::Binary { left, operator, .. } if operator.kind == OperatorKind::And => {
                    cur = self.resolve_ident(left);
                }
                _ => break,
            }
        }
        if let Some((slot, false)) = self.state_slot(cur) {
            return Some((slot, true));
        }
        if let ExprKind::Prefix { operator, operand } = &cur.kind
            && operator.kind == OperatorKind::Not
            && let Some((slot, false)) = self.state_slot(operand)
        {
            return Some((slot, false));
        }
        None
    }

    fn match_unchanged_branch(&self, expr: &'m Expr<'p>) -> Option<(u64, Vec<usize>)> {
        let ExprKind::Prefix { operator, operand } = &self.resolve_ident(expr).kind else {
            return None;
        };
        (operator.kind == OperatorKind::Unchanged)
            .then(|| self.extract_unchanged_slots(operand))
            .flatten()
    }

    pub(super) fn extract_unchanged_slots(&self, expr: &'m Expr<'p>) -> Option<(u64, Vec<usize>)> {
        let mut mask = 0_u64;
        let mut slots = Vec::new();
        self.collect_unchanged_slots(expr, &mut mask, &mut slots)?;
        (!slots.is_empty()).then_some((mask, slots))
    }

    fn collect_unchanged_slots(
        &self,
        expr: &'m Expr<'p>,
        mask: &mut u64,
        slots: &mut Vec<usize>,
    ) -> Option<()> {
        let expr = self.resolve_ident(expr);
        match &expr.kind {
            ExprKind::StateRead { slot, .. } if *slot < self.num_vars => {
                *mask |= 1_u64 << *slot;
                slots.push(*slot);
                Some(())
            }
            ExprKind::Tuple(items) => {
                for item in items {
                    self.collect_unchanged_slots(item, mask, slots)?;
                }
                Some(())
            }
            _ => None,
        }
    }
}
