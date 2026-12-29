use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use diodor_eval::{Context, Evaluator};
use diodor_model::{DeclarationId, DeclarationKind, Model, Predicate};
use diodor_syntax::{Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::{Enumeration, Kind, ModelType, Native, Value};

use super::super::State;
use super::antecedent::{
    AntecedentPrefilter, MAX_DOMAIN_ELEMS, MAX_EXPANSION_DEPTH, SAFE_INT_LIMIT,
};
use super::antecedent_analyze::AntecedentAnalyzer;

#[derive(Clone, Debug)]
pub(super) enum BoundDomainShape {
    Empty,
    SafeInts,
    UntypedModels,
    ModelArrayRecords(Arc<str>),
    Other,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Inv2Window {
    pub(super) lo_slot: usize,
    pub(super) curr_slot: usize,
    pub(super) span_const: i32,
}

pub(super) fn strip_group<'a, 'p>(mut expr: &'a Expr<'p>) -> &'a Expr<'p> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

pub(super) fn same_param_ident<'p>(a: &Expr<'p>, b: &Expr<'p>) -> bool {
    matches!(
        (&strip_group(a).kind, &strip_group(b).kind),
        (ExprKind::Identifier(na), ExprKind::Identifier(nb)) if na == nb
    )
}

pub(super) fn as_binary<'a, 'p>(
    expr: &'a Expr<'p>,
    env: &diodor_eval::Environment<'_, '_>,
) -> Option<(&'a Expr<'p>, OperatorKind, &'a Expr<'p>)> {
    match &expr.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } => Some((left, operator.kind, right)),
        ExprKind::Call { name, arguments } if arguments.len() == 2 => Some((
            &arguments[0],
            env.builtin_binary_op(name.text)?,
            &arguments[1],
        )),
        _ => None,
    }
}

pub(super) fn is_std_sequences_op(
    slot: usize,
    op_name: &str,
    model: &Model<'_, '_, '_, '_>,
) -> bool {
    model
        .executable()
        .program()
        .declarations()
        .get(slot)
        .is_some_and(|decl| {
            decl.kind == DeclarationKind::Standard
                && decl.module == "Sequences"
                && decl.name == Some(op_name)
        })
}

pub(super) fn resolve_user_operator<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    slot: usize,
    expected_arity: usize,
) -> Option<(
    DeclarationId,
    &'m [diodor_syntax::module::Signature<'p>],
    &'m Expr<'p>,
)> {
    let executable = model.executable();
    let program = executable.program();
    let decl = program.declarations().get(slot)?;
    if decl.kind != DeclarationKind::Operator {
        return None;
    }
    let eff_id = model.effective_declaration(decl.id)?;
    let eff_decl = program.declaration(eff_id);
    if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != expected_arity {
        return None;
    }
    if expected_arity == 0
        && model
            .environment()
            .constant(executable.evaluator_name(eff_id))
            .is_some()
    {
        return None;
    }
    Some((
        eff_id,
        executable.signatures(eff_id)?,
        executable.body(eff_id)?,
    ))
}

pub(super) fn eval_const_expr(
    model: &Model<'_, '_, '_, '_>,
    expr: &Expr<'_>,
    native: Native<'_>,
) -> Option<Value> {
    if expr_reads_state(model, expr, &mut HashSet::new()) {
        return None;
    }
    let empty = State::default();
    let mut eval = Evaluator::new(native);
    let val = eval
        .evaluate(expr, Context::new(model.environment(), &empty))
        .ok()?;
    eval.effects().is_empty().then_some(val)
}

pub(super) fn expr_reads_state(
    model: &Model<'_, '_, '_, '_>,
    expr: &Expr<'_>,
    visiting: &mut HashSet<DeclarationId>,
) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::Identifier(_)
        | ExprKind::At
        | ExprKind::OperatorArgument(_) => false,
        ExprKind::Group(inner) => expr_reads_state(model, inner, visiting),
        ExprKind::Prefix { operator, operand } => {
            matches!(
                operator.kind,
                OperatorKind::Unchanged | OperatorKind::Enabled
            ) || expr_reads_state(model, operand, visiting)
        }
        ExprKind::Postfix { operator, operand } => {
            operator.kind == OperatorKind::Prime || expr_reads_state(model, operand, visiting)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_reads_state(model, left, visiting) || expr_reads_state(model, right, visiting)
        }
        ExprKind::Call { name, arguments }
            if arguments.len() == 2
                && model.environment().builtin_binary_op(name.text).is_some() =>
        {
            expr_reads_state(model, &arguments[0], visiting)
                || expr_reads_state(model, &arguments[1], visiting)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .any(|item| expr_reads_state(model, &item.operand, visiting)),
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .any(|item| expr_reads_state(model, item, visiting)),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .any(|f| expr_reads_state(model, &f.value, visiting)),
        ExprKind::FunctionSet { domain, range } => {
            expr_reads_state(model, domain, visiting) || expr_reads_state(model, range, visiting)
        }
        ExprKind::GlobalRead { slot, .. } => user_op_reads_state(model, *slot, 0, visiting),
        ExprKind::GlobalCall {
            slot, arguments, ..
        } => {
            arguments
                .iter()
                .any(|arg| expr_reads_state(model, arg, visiting))
                || user_op_reads_state(model, *slot, arguments.len(), visiting)
        }
        _ => true,
    }
}

pub(super) fn user_op_reads_state(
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
    let reads = expr_reads_state(model, body, visiting);
    visiting.remove(&eff_id);
    reads
}

pub(super) fn classify_const_set_shape(
    set: &Value,
    native: Native<'_>,
) -> Option<BoundDomainShape> {
    if set.kind() != Kind::Set {
        return None;
    }
    if let Some((lo, hi)) = set.contiguous_int_bounds() {
        if hi < lo {
            return Some(BoundDomainShape::Empty);
        }
        return Some(
            if lo.abs() <= SAFE_INT_LIMIT && hi.abs() <= SAFE_INT_LIMIT {
                BoundDomainShape::SafeInts
            } else {
                BoundDomainShape::Other
            },
        );
    }
    let elems = native.enumerate(set, Enumeration::Stored).ok()?;
    if elems.len() > MAX_DOMAIN_ELEMS {
        return None;
    }
    let elems: Vec<Value> = elems.collect();
    if elems.is_empty() {
        return Some(BoundDomainShape::Empty);
    }
    if elems
        .iter()
        .all(|v| v.as_int().is_some_and(|n| n.abs() <= SAFE_INT_LIMIT))
    {
        return Some(BoundDomainShape::SafeInts);
    }
    if elems
        .iter()
        .all(|v| v.model_type() == Some(ModelType::Untyped))
    {
        return Some(BoundDomainShape::UntypedModels);
    }
    Some(BoundDomainShape::Other)
}

pub(super) fn extract_array_op_params<'p>(
    model: &Model<'_, 'p, '_, '_>,
    body: &'p Expr<'p>,
    native: Native<'_>,
) -> Option<(Arc<str>, &'p str, &'p str)> {
    let ExprKind::RecordSet(fields) = &strip_group(body).kind else {
        return None;
    };
    if fields.len() != 1 {
        return None;
    }
    let ExprKind::FunctionSet {
        domain: fn_dom,
        range: fn_rng,
    } = &strip_group(&fields[0].value).kind
    else {
        return None;
    };
    let (lo, op, hi) = as_binary(strip_group(fn_dom), model.environment())?;
    if op != OperatorKind::Range
        || eval_const_expr(model, lo, native).and_then(|v| v.as_int()) != Some(1)
    {
        return None;
    }
    let ExprKind::Identifier(hi_param) = strip_group(hi).kind else {
        return None;
    };
    let ExprKind::Identifier(rng_param) = strip_group(fn_rng).kind else {
        return None;
    };
    Some((Arc::from(fields[0].name.text), hi_param, rng_param))
}

pub(super) fn classify_dependent_domain(
    model: &Model<'_, '_, '_, '_>,
    domain: &Expr<'_>,
    bound_shapes: &HashMap<&str, BoundDomainShape>,
    native: Native<'_>,
) -> Option<BoundDomainShape> {
    let ExprKind::GlobalCall {
        slot, arguments, ..
    } = &strip_group(domain).kind
    else {
        return None;
    };
    let (_, params, body) = resolve_user_operator(model, *slot, arguments.len())?;
    if params.len() != 2 {
        return None;
    }
    let (field_name, hi_param, rng_param) = extract_array_op_params(model, body, native)?;
    let (hi_arg, rng_arg) = if hi_param == params[1].name.text && rng_param == params[0].name.text {
        (&arguments[1], &arguments[0])
    } else if hi_param == params[0].name.text && rng_param == params[1].name.text {
        (&arguments[0], &arguments[1])
    } else {
        return None;
    };
    let hi_is_safe_int = matches!(
        strip_group(hi_arg).kind,
        ExprKind::Identifier(n) if matches!(bound_shapes.get(n), Some(BoundDomainShape::SafeInts))
    );
    if !hi_is_safe_int {
        return None;
    }
    let rng_val = eval_const_expr(model, rng_arg, native)?;
    match classify_const_set_shape(&rng_val, native)? {
        BoundDomainShape::UntypedModels => Some(BoundDomainShape::ModelArrayRecords(field_name)),
        _ => None,
    }
}

pub(super) fn peel_forall_implication<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    mut expr: &'m Expr<'p>,
    native: Native<'_>,
) -> Option<(Option<&'m Expr<'p>>, HashMap<&'p str, BoundDomainShape>)> {
    let mut bound_shapes: HashMap<&'p str, BoundDomainShape> = HashMap::new();
    let mut visiting = HashSet::new();
    for _ in 0..MAX_EXPANSION_DEPTH {
        if let ExprKind::GlobalRead { slot, .. } = &expr.kind
            && let Some((eff_id, _, body)) = resolve_user_operator(model, *slot, 0)
            && visiting.insert(eff_id)
        {
            expr = strip_group(body);
            continue;
        }
        let ExprKind::Quantifier {
            kind: QuantifierKind::ForAll,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } = &expr.kind
        else {
            break;
        };
        for bound in bounds {
            let Binder::Names(names) = &bound.binder else {
                return None;
            };
            let shape = if let Some(val) = eval_const_expr(model, &bound.domain, native) {
                match classify_const_set_shape(&val, native)? {
                    BoundDomainShape::Empty => return Some((None, bound_shapes)),
                    shape => shape,
                }
            } else {
                classify_dependent_domain(model, &bound.domain, &bound_shapes, native)?
            };
            for name in names {
                bound_shapes.insert(name.text, shape.clone());
            }
        }
        expr = strip_group(body);
    }
    let ExprKind::Binary {
        left: antecedent,
        operator,
        ..
    } = &expr.kind
    else {
        return None;
    };
    (operator.kind == OperatorKind::Implies).then_some((Some(antecedent), bound_shapes))
}

pub(super) fn compile_antecedent_prefilter<'m, 'p>(
    model: &'m Model<'_, 'p, '_, '_>,
    action: &Predicate<'m, 'p>,
    num_vars: usize,
    no_symbolic_override: bool,
    native: Native<'_>,
) -> Option<AntecedentPrefilter> {
    if !no_symbolic_override || num_vars > 64 {
        return None;
    }
    let Predicate::Expression(term) = action else {
        return None;
    };
    if !term.captures.is_empty() {
        return None;
    }
    let (antecedent, bound_shapes) =
        peel_forall_implication(model, strip_group(term.expression), native)?;
    let Some(antecedent) = antecedent else {
        return Some(AntecedentPrefilter {
            vacuously_true: true,
            checks: Vec::new(),
        });
    };
    let mut analyzer = AntecedentAnalyzer::new(model, num_vars, bound_shapes, native);
    analyzer.analyze_conjunct(antecedent, 0);
    if analyzer.checks.is_empty() {
        return None;
    }
    analyzer.checks.sort_by_key(|g| g.check.priority());
    Some(AntecedentPrefilter {
        vacuously_true: false,
        checks: analyzer.checks,
    })
}
