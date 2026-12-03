use std::collections::HashSet;
use std::sync::atomic::Ordering;

use diodor_model::{
    ActionRelation, DeclarationId, DeclarationKind, Model, Predicate, PropertyCheck, Term,
};
use diodor_syntax::{Expr, ExprKind, Operator, OperatorKind};
use diodor_values::{Kind, Native};

use super::NEXT_ACTION_PROP_PLAN_ID;
use super::antecedent::AntecedentPrefilter;
use super::antecedent_classify::compile_antecedent_prefilter;
use super::projection::build_projection_plan;

#[derive(Debug)]
pub(in crate::provider) struct PlannedActionProperty<'m, 'p> {
    pub(in crate::provider) plan_id: u64,
    pub(in crate::provider) name: &'m str,
    pub(in crate::provider) relation: &'m ActionRelation<'m, 'p>,
    pub(in crate::provider) unchanged_expr: Option<Expr<'p>>,
    pub(in crate::provider) pure_stutter_mask: Option<u64>,
    pub(in crate::provider) subscript_read_mask: Option<u64>,
    pub(in crate::provider) fast_action: Option<crate::invariant_fast::FastInvCheck>,
    pub(in crate::provider) vm_action: Option<diodor_eval::vm::VmProgram>,
    pub(in crate::provider) vm_unchanged: Option<diodor_eval::vm::VmProgram>,
    pub(in crate::provider) antecedent_prefilter: Option<AntecedentPrefilter>,
    pub(in crate::provider) projection_plan: Option<diodor_eval::vm::ActionPropProjection>,
}

fn compile_vm_action_property(
    model: &Model<'_, '_, '_, '_>,
    action: &Predicate<'_, '_>,
    allow_vm: bool,
    native: Native<'_>,
) -> Option<diodor_eval::vm::VmProgram> {
    if !allow_vm {
        return None;
    }
    let Predicate::Expression(term) = action else {
        return None;
    };
    if !term.captures.is_empty() {
        return None;
    }
    diodor_eval::vm::compile_predicate(
        term.expression,
        model.environment(),
        &diodor_eval::LexicalScope::default(),
        native,
        true,
    )
}

pub(in crate::provider) fn action_properties_subscript_mask(
    plan: &[PlannedActionProperty<'_, '_>],
) -> Option<u64> {
    if plan.is_empty() {
        return None;
    }
    let mut mask = 0_u64;
    for planned in plan {
        mask |= planned.subscript_read_mask?;
        if let Some(pre) = &planned.antecedent_prefilter {
            mask |= pre.unchanged_mask();
        }
        if let Some(proj) = &planned.projection_plan {
            mask |= proj.unchanged_only_mask;
        }
    }
    Some(mask)
}

pub(in crate::provider) fn build_action_property_plan<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    native: Native<'_>,
) -> Vec<PlannedActionProperty<'m, 'p>> {
    let num_vars = model.variables().count();
    let has_symbolic_override = model
        .executable()
        .program()
        .declarations()
        .iter()
        .any(|decl| {
            decl.kind == DeclarationKind::Operator
                && decl.name.is_some_and(|name| {
                    name.chars()
                        .next()
                        .is_some_and(|ch| !ch.is_ascii_alphabetic() && ch != '_')
                })
        });
    let plan_id = NEXT_ACTION_PROP_PLAN_ID.fetch_add(1, Ordering::Relaxed);
    let mut plan = Vec::new();
    for property in &model.properties {
        let name = property.selected.configured_name.value.as_str();
        for check in &property.constituents {
            if let PropertyCheck::Action(relation) = check {
                let prop_idx = plan.len();
                plan.push(plan_action_property(
                    model,
                    (plan_id, prop_idx),
                    name,
                    relation,
                    (num_vars, has_symbolic_override),
                    native,
                ));
            }
        }
    }
    plan
}

fn plan_action_property<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    (plan_id, prop_idx): (u64, usize),
    name: &'m str,
    relation: &'m ActionRelation<'m, 'p>,
    (num_vars, has_symbolic_override): (usize, bool),
    native: Native<'_>,
) -> PlannedActionProperty<'m, 'p> {
    let unchanged_expr = make_unchanged_expr(relation.subscript.as_ref());
    let subscript_read_mask = relation
        .subscript
        .as_ref()
        .filter(|subscript| subscript.captures.is_empty() && num_vars <= 64)
        .and_then(|subscript| {
            pure_total_subscript_mask(model, subscript.expression, num_vars, &mut HashSet::new())
        });
    let fast_action =
        compile_fast_action_check(model, &relation.action, !has_symbolic_override, native);
    let vm_action = compile_vm_action_property(
        model,
        &relation.action,
        !has_symbolic_override && fast_action.is_none(),
        native,
    );
    let vm_unchanged = compile_vm_action_unchanged(
        model,
        relation.subscript.as_ref(),
        unchanged_expr.as_ref(),
        subscript_read_mask.is_none() && !has_symbolic_override,
        native,
    );
    let action_pure_total =
        predicate_is_pure_total_bool(model, &relation.action, has_symbolic_override)
            || is_model_slot_eq_const(fast_action.as_ref());
    let pure_stutter_mask = action_pure_total.then_some(subscript_read_mask).flatten();
    let antecedent_prefilter = compile_antecedent_prefilter(
        model,
        &relation.action,
        num_vars,
        !has_symbolic_override,
        native,
    );
    let projection_plan = (!has_symbolic_override && fast_action.is_none())
        .then(|| {
            build_projection_plan(
                model,
                (plan_id, prop_idx),
                relation,
                subscript_read_mask,
                num_vars,
                native,
            )
        })
        .flatten();
    PlannedActionProperty {
        plan_id,
        name,
        relation,
        unchanged_expr,
        pure_stutter_mask,
        subscript_read_mask,
        fast_action,
        vm_action,
        vm_unchanged,
        antecedent_prefilter,
        projection_plan,
    }
}

fn is_model_slot_eq_const(fast: Option<&crate::invariant_fast::FastInvCheck>) -> bool {
    matches!(
        fast,
        Some(crate::invariant_fast::FastInvCheck::SlotEqConst { value, .. })
            if value.kind() == Kind::Model
    )
}

fn make_unchanged_expr<'p>(subscript: Option<&Term<'_, 'p>>) -> Option<Expr<'p>> {
    subscript.map(|sub| Expr {
        span: sub.expression.span,
        kind: ExprKind::Prefix {
            operator: Operator {
                kind: OperatorKind::Unchanged,
                text: "UNCHANGED",
                span: sub.expression.span,
            },
            operand: Box::new(sub.expression.clone()),
        },
    })
}

fn compile_vm_action_unchanged(
    model: &Model<'_, '_, '_, '_>,
    subscript: Option<&Term<'_, '_>>,
    unchanged_expr: Option<&Expr<'_>>,
    allow_vm: bool,
    native: Native<'_>,
) -> Option<diodor_eval::vm::VmProgram> {
    if !allow_vm || !subscript.is_some_and(|s| s.captures.is_empty()) {
        return None;
    }
    diodor_eval::vm::compile_predicate(
        unchanged_expr?,
        model.environment(),
        &diodor_eval::LexicalScope::default(),
        native,
        true,
    )
}

fn compile_fast_action_check(
    model: &Model<'_, '_, '_, '_>,
    action: &Predicate<'_, '_>,
    no_symbolic_override: bool,
    native: Native<'_>,
) -> Option<crate::invariant_fast::FastInvCheck> {
    if !no_symbolic_override {
        return None;
    }
    match action {
        Predicate::Expression(term) if term.captures.is_empty() => {
            crate::invariant_fast::compile_fast_inv_check(term.expression, model, native)
        }
        _ => None,
    }
}

pub(super) fn resolve_nullary_operator<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    slot: usize,
) -> Option<(DeclarationId, &'m Expr<'p>)> {
    let executable = model.executable();
    let program = executable.program();
    let decl = program.declarations().get(slot)?;
    if decl.kind != DeclarationKind::Operator {
        return None;
    }
    let eff_id = model.effective_declaration(decl.id)?;
    let eff_decl = program.declaration(eff_id);
    if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != 0 {
        return None;
    }
    if model
        .environment()
        .constant(executable.evaluator_name(eff_id))
        .is_some()
    {
        return None;
    }
    Some((eff_id, executable.body(eff_id)?))
}

fn pure_total_subscript_mask<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    expr: &'m Expr<'p>,
    num_vars: usize,
    visiting: &mut HashSet<DeclarationId>,
) -> Option<u64> {
    match &expr.kind {
        ExprKind::Group(inner) => pure_total_subscript_mask(model, inner, num_vars, visiting),
        ExprKind::StateRead { slot, .. } => {
            (*slot < num_vars && *slot < 64).then_some(1_u64 << *slot)
        }
        ExprKind::Boolean(_) | ExprKind::Int(_) | ExprKind::String(_) => Some(0),
        ExprKind::Tuple(items) => {
            let mut mask = 0_u64;
            for item in items {
                mask |= pure_total_subscript_mask(model, item, num_vars, visiting)?;
            }
            Some(mask)
        }
        ExprKind::GlobalRead { slot, .. } => {
            let (eff_id, body) = resolve_nullary_operator(model, *slot)?;
            if !visiting.insert(eff_id) {
                return None;
            }
            let mask = pure_total_subscript_mask(model, body, num_vars, visiting);
            visiting.remove(&eff_id);
            mask
        }
        _ => None,
    }
}

fn predicate_is_pure_total_bool<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    predicate: &Predicate<'m, 'p>,
    has_symbolic_override: bool,
) -> bool {
    match predicate {
        Predicate::Literal(value) => value.as_bool().is_some(),
        Predicate::Expression(term) => {
            term.captures.is_empty()
                && expr_is_pure_total_bool(
                    model,
                    term.expression,
                    has_symbolic_override,
                    &mut HashSet::new(),
                )
        }
    }
}

fn expr_is_pure_total_bool<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    expr: &'m Expr<'p>,
    has_symbolic_override: bool,
    visiting: &mut HashSet<DeclarationId>,
) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_) => true,
        ExprKind::Group(inner) => {
            expr_is_pure_total_bool(model, inner, has_symbolic_override, visiting)
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Not => {
            expr_is_pure_total_bool(model, operand, has_symbolic_override, visiting)
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } if !has_symbolic_override
            && matches!(
                operator.kind,
                OperatorKind::And
                    | OperatorKind::Or
                    | OperatorKind::Implies
                    | OperatorKind::Equivalent
            ) =>
        {
            expr_is_pure_total_bool(model, left, has_symbolic_override, visiting)
                && expr_is_pure_total_bool(model, right, has_symbolic_override, visiting)
        }
        ExprKind::Junction {
            kind: OperatorKind::And | OperatorKind::Or,
            items,
        } => items.iter().all(|item| {
            expr_is_pure_total_bool(model, &item.operand, has_symbolic_override, visiting)
        }),
        ExprKind::GlobalRead { slot, .. } => {
            let Some((eff_id, body)) = resolve_nullary_operator(model, *slot) else {
                return false;
            };
            if !visiting.insert(eff_id) {
                return false;
            }
            let result = expr_is_pure_total_bool(model, body, has_symbolic_override, visiting);
            visiting.remove(&eff_id);
            result
        }
        _ => false,
    }
}
