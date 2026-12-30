use std::collections::{HashMap, HashSet};

use diodor_model::{ActionRelation, DeclarationId, DeclarationKind, Model, Predicate};
use diodor_syntax::{
    Binder, Expr, ExprKind, LocalDefinitionKind, OperatorKind, QuantifierBindings,
};
use diodor_values::Native;

use super::antecedent::MAX_EXPANSION_DEPTH;
use super::antecedent_classify::{expr_reads_state, resolve_user_operator, strip_group};
use super::plan::resolve_nullary_operator;

pub(super) fn build_projection_plan<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    (plan_id, prop_idx): (u64, usize),
    relation: &'m ActionRelation<'m, 'p>,
    subscript_read_mask: Option<u64>,
    num_vars: usize,
    native: Native<'_>,
) -> Option<diodor_eval::vm::ActionPropProjection> {
    if num_vars == 0 || num_vars > 64 {
        return None;
    }
    let Predicate::Expression(action_term) = &relation.action else {
        return None;
    };
    if !action_term.captures.is_empty() {
        return None;
    }
    let mut ext = ProjectionExtractor {
        model,
        plan_id,
        num_vars,
        native,
        computed_unprimed: Vec::new(),
        computed_primed: Vec::new(),
        direct_unprimed_mask: 0,
        direct_primed_mask: 0,
        unchanged_mask: 0,
        visiting: HashSet::new(),
        expr_bindings: HashMap::new(),
        bound_names: HashSet::new(),
    };
    if !ext.walk(action_term.expression, false, 0) {
        return None;
    }
    if subscript_read_mask.is_none()
        && let Some(sub) = &relation.subscript
        && (!sub.captures.is_empty()
            || !ext.walk(sub.expression, false, 0)
            || !ext.walk(sub.expression, true, 0))
    {
        return None;
    }
    ext.finish(plan_id, prop_idx, subscript_read_mask)
}

/// Whether `slot` is a standard operator with an effect or a result that
/// depends on more than its arguments.
fn is_impure_tlc_op(model: &Model<'_, '_, '_, '_>, slot: usize) -> bool {
    let Some(declaration) = model.executable().program().declarations().get(slot) else {
        return true;
    };
    declaration.kind == DeclarationKind::Standard
        && matches!(
            declaration.name,
            Some(
                "Print" | "PrintT" | "Assert" | "RandomElement" | "TLCGet" | "TLCSet" | "JavaTime"
            )
        )
}

fn decl_op_key(plan_id: u64, id: DeclarationId) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    plan_id.hash(&mut h);
    id.hash(&mut h);
    h.finish()
}

fn expr_has_action_op<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    expr: &'m Expr<'p>,
    visiting: &mut HashSet<DeclarationId>,
) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::Identifier(_)
        | ExprKind::StateRead { .. }
        | ExprKind::At
        | ExprKind::OperatorArgument(_) => false,
        ExprKind::Group(inner) => expr_has_action_op(model, inner, visiting),
        ExprKind::Prefix { operator, operand } => {
            matches!(
                operator.kind,
                OperatorKind::Unchanged | OperatorKind::Enabled
            ) || expr_has_action_op(model, operand, visiting)
        }
        ExprKind::Postfix { operator, operand } => {
            operator.kind == OperatorKind::Prime || expr_has_action_op(model, operand, visiting)
        }
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => {
            expr_has_action_op(model, left, visiting) || expr_has_action_op(model, right, visiting)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .any(|i| expr_has_action_op(model, &i.operand, visiting)),
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            items.iter().any(|e| expr_has_action_op(model, e, visiting))
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .any(|f| expr_has_action_op(model, &f.value, visiting)),
        ExprKind::Field { target, .. } => expr_has_action_op(model, target, visiting),
        ExprKind::Index { target, arguments } => {
            expr_has_action_op(model, target, visiting)
                || arguments
                    .iter()
                    .any(|a| expr_has_action_op(model, a, visiting))
        }
        _ => expr_has_action_op_ext(model, expr, visiting),
    }
}

fn expr_has_action_op_ext<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    expr: &'m Expr<'p>,
    visiting: &mut HashSet<DeclarationId>,
) -> bool {
    match &expr.kind {
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_has_action_op(model, condition, visiting)
                || expr_has_action_op(model, then_branch, visiting)
                || expr_has_action_op(model, else_branch, visiting)
        }
        ExprKind::Case { arms, other } => {
            arms.iter().any(|arm| {
                expr_has_action_op(model, &arm.condition, visiting)
                    || expr_has_action_op(model, &arm.value, visiting)
            }) || other
                .as_deref()
                .is_some_and(|e| expr_has_action_op(model, e, visiting))
        }
        ExprKind::Let { definitions, body } => {
            definitions.iter().any(|def| match &def.kind {
                LocalDefinitionKind::Operator { body: b, .. } => {
                    expr_has_action_op(model, b, visiting)
                }
                _ => true,
            }) || expr_has_action_op(model, body, visiting)
        }
        ExprKind::Function { bounds, body }
        | ExprKind::SetMap {
            bounds,
            element: body,
        } => {
            bounds
                .iter()
                .any(|b| expr_has_action_op(model, &b.domain, visiting))
                || expr_has_action_op(model, body, visiting)
        }
        ExprKind::SetFilter { bound, predicate } => {
            expr_has_action_op(model, &bound.domain, visiting)
                || expr_has_action_op(model, predicate, visiting)
        }
        ExprKind::GlobalRead { slot, .. } => global_op_has_action_op(model, *slot, 0, visiting),
        ExprKind::GlobalCall {
            slot, arguments, ..
        } => {
            arguments
                .iter()
                .any(|a| expr_has_action_op(model, a, visiting))
                || global_op_has_action_op(model, *slot, arguments.len(), visiting)
        }
        ExprKind::Call { arguments, .. } => arguments
            .iter()
            .any(|a| expr_has_action_op(model, a, visiting)),
        _ => true,
    }
}

fn global_op_has_action_op(
    model: &Model<'_, '_, '_, '_>,
    slot: usize,
    arity: usize,
    visiting: &mut HashSet<DeclarationId>,
) -> bool {
    let Some((eff_id, _, body)) = resolve_user_operator(model, slot, arity) else {
        return false;
    };
    if !visiting.insert(eff_id) {
        return true;
    }
    let has = expr_has_action_op(model, body, visiting);
    visiting.remove(&eff_id);
    has
}

struct ProjectionExtractor<'m, 'p, 'a> {
    model: &'m Model<'m, 'p, 'm, 'm>,
    plan_id: u64,
    num_vars: usize,
    native: Native<'a>,
    computed_unprimed: Vec<(u64, diodor_eval::vm::VmProgram)>,
    computed_primed: Vec<(u64, diodor_eval::vm::VmProgram)>,
    direct_unprimed_mask: u64,
    direct_primed_mask: u64,
    unchanged_mask: u64,
    visiting: HashSet<DeclarationId>,
    expr_bindings: HashMap<&'p str, (&'m Expr<'p>, u8)>,
    bound_names: HashSet<&'p str>,
}

impl<'m, 'p> ProjectionExtractor<'m, 'p, '_> {
    fn finish(
        mut self,
        plan_id: u64,
        prop_idx: usize,
        subscript_read_mask: Option<u64>,
    ) -> Option<diodor_eval::vm::ActionPropProjection> {
        self.computed_unprimed
            .retain(|(_, prog)| (prog.read_mask & !self.direct_unprimed_mask) != 0);
        self.computed_primed
            .retain(|(_, prog)| (prog.read_mask & !self.direct_primed_mask) != 0);
        let unchanged_only_mask = self.unchanged_mask;
        let total_words = self.computed_unprimed.len()
            + self.computed_primed.len()
            + usize::try_from(self.direct_unprimed_mask.count_ones()).unwrap_or(0)
            + usize::try_from(self.direct_primed_mask.count_ones()).unwrap_or(0);
        let has_computed = !self.computed_unprimed.is_empty() || !self.computed_primed.is_empty();
        let has_unchanged_compression =
            (unchanged_only_mask & !(self.direct_unprimed_mask | self.direct_primed_mask)) != 0;
        if total_words == 0
            || total_words > diodor_eval::vm::MAX_PROJ_KEY_WORDS
            || (!has_computed && !has_unchanged_compression)
        {
            return None;
        }
        let prop_key = plan_id
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::try_from(prop_idx).unwrap_or(0).wrapping_add(1));
        Some(diodor_eval::vm::ActionPropProjection {
            prop_key,
            computed_unprimed: self.computed_unprimed.into_boxed_slice(),
            computed_primed: self.computed_primed.into_boxed_slice(),
            direct_unprimed_mask: self.direct_unprimed_mask,
            direct_primed_mask: self.direct_primed_mask,
            unchanged_only_mask,
            subscript_read_mask,
        })
    }

    fn walk(&mut self, expr: &'m Expr<'p>, primed: bool, depth: usize) -> bool {
        if depth > 48 {
            return false;
        }
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::At => true,
            ExprKind::Identifier(name) => self.walk_ident(name, primed, depth),
            ExprKind::StateRead { slot, .. } => self.record_state_slot(*slot, primed),
            ExprKind::Group(inner) => self.walk(inner, primed, depth + 1),
            ExprKind::Prefix { operator, operand } => {
                self.walk_prefix(operator.kind, operand, primed, depth)
            }
            ExprKind::Postfix { operator, operand } => match operator.kind {
                OperatorKind::Prime => !primed && self.walk(operand, true, depth + 1),
                _ => self.walk(operand, primed, depth + 1),
            },
            ExprKind::Binary { left, right, .. }
            | ExprKind::FunctionSet {
                domain: left,
                range: right,
            } => self.walk(left, primed, depth + 1) && self.walk(right, primed, depth + 1),
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|i| self.walk(&i.operand, primed, depth + 1)),
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                items.iter().all(|e| self.walk(e, primed, depth + 1))
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.walk(&f.value, primed, depth + 1)),
            ExprKind::Field { target, .. } => self.walk(target, primed, depth + 1),
            ExprKind::Index { target, arguments } => {
                self.walk(target, primed, depth + 1)
                    && arguments.iter().all(|a| self.walk(a, primed, depth + 1))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.walk(condition, primed, depth + 1)
                    && self.walk(then_branch, primed, depth + 1)
                    && self.walk(else_branch, primed, depth + 1)
            }
            ExprKind::Case { arms, other } => {
                arms.iter().all(|arm| {
                    self.walk(&arm.condition, primed, depth + 1)
                        && self.walk(&arm.value, primed, depth + 1)
                }) && other
                    .as_deref()
                    .is_none_or(|e| self.walk(e, primed, depth + 1))
            }
            ExprKind::Let { definitions, body } => self.walk_let(definitions, body, primed, depth),
            _ => self.walk_ext(expr, primed, depth),
        }
    }

    fn walk_ext(&mut self, expr: &'m Expr<'p>, primed: bool, depth: usize) -> bool {
        match &expr.kind {
            ExprKind::Quantifier { bindings, body, .. } => {
                let QuantifierBindings::Bounded(bounds) = bindings else {
                    return false;
                };
                self.walk_bounded(bounds, body, primed, depth)
            }
            ExprKind::Function { bounds, body }
            | ExprKind::SetMap {
                bounds,
                element: body,
            } => self.walk_bounded(bounds, body, primed, depth),
            ExprKind::SetFilter { bound, predicate } => self.walk_bounded(
                std::slice::from_ref(bound.as_ref()),
                predicate,
                primed,
                depth,
            ),
            ExprKind::Except { target, updates } => {
                self.walk(target, primed, depth + 1)
                    && updates.iter().all(|u| {
                        u.selectors.iter().all(|sel| match sel {
                            diodor_syntax::ExceptSelector::Field { .. } => true,
                            diodor_syntax::ExceptSelector::Index { arguments, .. } => {
                                arguments.iter().all(|a| self.walk(a, primed, depth + 1))
                            }
                        }) && self.walk(&u.value, primed, depth + 1)
                    })
            }
            ExprKind::GlobalRead { slot, .. } => {
                !is_impure_tlc_op(self.model, *slot) && self.walk_global_read(*slot, primed, depth)
            }
            ExprKind::GlobalCall {
                slot, arguments, ..
            } => {
                !is_impure_tlc_op(self.model, *slot)
                    && self.walk_global_call(*slot, arguments, primed, depth)
            }
            ExprKind::Call { name, arguments } => {
                self.model
                    .environment()
                    .builtin_binary_op(name.text)
                    .is_some()
                    && arguments.iter().all(|a| self.walk(a, primed, depth + 1))
            }
            _ => false,
        }
    }

    fn walk_ident(&mut self, name: &'p str, primed: bool, depth: usize) -> bool {
        if self.bound_names.contains(name) {
            return true;
        }
        let Some((bound_expr, walked_mask)) = self.expr_bindings.get(name).copied() else {
            return false;
        };
        let bit = 1_u8 << u8::from(primed);
        if (walked_mask & bit) != 0 {
            return true;
        }
        self.expr_bindings.remove(name);
        let ok = self.walk(bound_expr, primed, depth + 1);
        self.expr_bindings
            .insert(name, (bound_expr, walked_mask | if ok { bit } else { 0 }));
        ok
    }

    fn walk_bounded(
        &mut self,
        bounds: &'m [diodor_syntax::Bound<'p>],
        body: &'m Expr<'p>,
        primed: bool,
        depth: usize,
    ) -> bool {
        if !bounds
            .iter()
            .all(|b| self.walk(&b.domain, primed, depth + 1))
        {
            return false;
        }
        let saved_bound = self.bound_names.clone();
        let saved_exprs = self.expr_bindings.clone();
        for bound in bounds {
            match &bound.binder {
                Binder::Names(names) | Binder::Tuple { names, .. } => {
                    for name in names {
                        self.bound_names.insert(name.text);
                        self.expr_bindings.remove(name.text);
                    }
                }
            }
        }
        let ok = self.walk(body, primed, depth + 1);
        self.bound_names = saved_bound;
        self.expr_bindings = saved_exprs;
        ok
    }

    fn resolve_bound_expr(&self, expr: &'m Expr<'p>) -> &'m Expr<'p> {
        let mut cur = strip_group(expr);
        for _ in 0..MAX_EXPANSION_DEPTH {
            if let ExprKind::Identifier(name) = cur.kind
                && let Some(&(mapped, _)) = self.expr_bindings.get(name)
            {
                cur = strip_group(mapped);
                continue;
            }
            break;
        }
        cur
    }

    const fn record_state_slot(&mut self, slot: usize, primed: bool) -> bool {
        if slot >= self.num_vars {
            return false;
        }
        let bit = 1_u64 << slot;
        if primed {
            self.direct_primed_mask |= bit;
        } else {
            self.direct_unprimed_mask |= bit;
        }
        true
    }

    fn walk_prefix(
        &mut self,
        op: OperatorKind,
        operand: &'m Expr<'p>,
        primed: bool,
        depth: usize,
    ) -> bool {
        match op {
            OperatorKind::Enabled => false,
            OperatorKind::Unchanged => {
                if primed {
                    return false;
                }
                if let Some(mask) = self.collect_pure_unchanged_mask(operand) {
                    self.unchanged_mask |= mask;
                    return true;
                }
                self.walk(operand, false, depth + 1) && self.walk(operand, true, depth + 1)
            }
            _ => self.walk(operand, primed, depth + 1),
        }
    }

    fn collect_pure_unchanged_mask(&self, expr: &'m Expr<'p>) -> Option<u64> {
        match &self.resolve_bound_expr(expr).kind {
            ExprKind::StateRead { slot, .. } if *slot < self.num_vars => Some(1_u64 << *slot),
            ExprKind::Tuple(items) => {
                let mut mask = 0_u64;
                for item in items {
                    mask |= self.collect_pure_unchanged_mask(item)?;
                }
                Some(mask)
            }
            _ => None,
        }
    }

    fn walk_let(
        &mut self,
        definitions: &'m [diodor_syntax::LocalDefinition<'p>],
        body: &'m Expr<'p>,
        primed: bool,
        depth: usize,
    ) -> bool {
        let saved_exprs = self.expr_bindings.clone();
        let saved_bound = self.bound_names.clone();
        for def in definitions {
            let LocalDefinitionKind::Operator {
                name: diodor_syntax::OperatorName::Named(name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                self.expr_bindings = saved_exprs;
                self.bound_names = saved_bound;
                return false;
            };
            if !parameters.is_empty() {
                self.expr_bindings = saved_exprs;
                self.bound_names = saved_bound;
                return false;
            }
            let resolved = self.resolve_bound_expr(def_body);
            self.bound_names.remove(name.text);
            self.expr_bindings.insert(name.text, (resolved, 0));
        }
        let ok = self.walk(body, primed, depth + 1);
        self.expr_bindings = saved_exprs;
        self.bound_names = saved_bound;
        ok
    }

    fn walk_global_read(&mut self, slot: usize, primed: bool, depth: usize) -> bool {
        let Some((eff_id, body)) = resolve_nullary_operator(self.model, slot) else {
            return true;
        };
        let stripped = strip_group(body);
        if let ExprKind::StateRead { slot: var_slot, .. } = stripped.kind {
            return self.record_state_slot(var_slot, primed);
        }
        if let ExprKind::GlobalRead {
            slot: inner_slot, ..
        } = stripped.kind
        {
            if !self.visiting.insert(eff_id) {
                return false;
            }
            let ok = !is_impure_tlc_op(self.model, inner_slot)
                && self.walk_global_read(inner_slot, primed, depth + 1);
            self.visiting.remove(&eff_id);
            return ok;
        }
        if !expr_reads_state(self.model, stripped, &mut HashSet::new()) {
            return true;
        }
        if !expr_has_action_op(self.model, stripped, &mut HashSet::new()) {
            if let ExprKind::Tuple(items) = &stripped.kind {
                return items.iter().all(|e| self.walk(e, primed, depth + 1));
            }
            if self.try_register_computed_op(eff_id, stripped, primed) {
                return true;
            }
        }
        if !self.visiting.insert(eff_id) {
            return false;
        }
        let ok = self.walk(stripped, primed, depth + 1);
        self.visiting.remove(&eff_id);
        ok
    }

    fn try_register_computed_op(
        &mut self,
        eff_id: DeclarationId,
        body: &'m Expr<'p>,
        primed: bool,
    ) -> bool {
        let op_key = decl_op_key(self.plan_id, eff_id);
        let list = if primed {
            &mut self.computed_primed
        } else {
            &mut self.computed_unprimed
        };
        if list.iter().any(|(k, _)| *k == op_key) {
            return true;
        }
        let Some(prog) = diodor_eval::vm::compile_expr(
            body,
            self.model.environment(),
            &diodor_eval::LexicalScope::default(),
            self.native,
            false,
        ) else {
            return false;
        };
        if prog.read_mask == 0 || prog.read_mask == u64::MAX || prog.primed_read_mask != 0 {
            return false;
        }
        if prog.read_mask.count_ones() < 2 {
            return false;
        }
        list.push((op_key, prog));
        true
    }

    fn walk_global_call(
        &mut self,
        slot: usize,
        arguments: &'m [Expr<'p>],
        primed: bool,
        depth: usize,
    ) -> bool {
        if !arguments.iter().all(|a| self.walk(a, primed, depth + 1)) {
            return false;
        }
        let Some((eff_id, params, body)) = resolve_user_operator(self.model, slot, arguments.len())
        else {
            return true;
        };
        if params.iter().any(|p| p.arity != 0) || !self.visiting.insert(eff_id) {
            return false;
        }
        let resolved_args: Vec<&'m Expr<'p>> = arguments
            .iter()
            .map(|arg| self.resolve_bound_expr(arg))
            .collect();
        let saved_exprs = self.expr_bindings.clone();
        let saved_bound = self.bound_names.clone();
        let walked_bit = 1_u8 << u8::from(primed);
        for (formal, arg) in params.iter().zip(resolved_args) {
            if let ExprKind::Identifier(n) = arg.kind
                && saved_bound.contains(n)
            {
                self.expr_bindings.remove(formal.name.text);
                self.bound_names.insert(formal.name.text);
            } else {
                self.bound_names.remove(formal.name.text);
                self.expr_bindings
                    .insert(formal.name.text, (arg, walked_bit));
            }
        }
        let ok = self.walk(body, primed, depth + 1);
        self.expr_bindings = saved_exprs;
        self.bound_names = saved_bound;
        self.visiting.remove(&eff_id);
        ok
    }
}
