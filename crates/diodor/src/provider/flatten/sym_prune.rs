//! Startup symmetry-invariance proofs and stabilizer-pruned action plans.
//!
//! When `SYMMETRY` is active and all configured invariants, state constraints,
//! and action properties are proven `G`-invariant at startup, any top-level
//! unrolled `\E` action family whose binding domain is `G`-closed and whose
//! body is `G`-equivariant can be pruned per parent state `s` using `s`'s
//! stabilizer `Stab(s) = { pi in G : pi(s) == s }`.
//!
//! Only the orbit-minimal disjuncts (in TLC enumeration order) are evaluated;
//! each non-minimal disjunct `b = pi(r)` (`r < b`) is skipped completely and
//! emits `KnownPriorCountBatch(k)` where `k` is the exact raw successor count
//! produced by `r` (or nothing if `k == 0`).

use std::collections::HashSet;

use diodor_eval::relation::CompiledNext;
use diodor_eval::{Environment, Evaluator, Parameter};
use diodor_model::{Model, Predicate, PropertyCheck};
use diodor_syntax::{
    Binder, Bound, ExceptSelector, Expr, ExprKind, LocalDefinitionKind, OperatorKind, OperatorName,
    QuantifierBindings, QuantifierKind,
};
use diodor_values::{SymmetryGroup, Value};

use super::super::{Action, ConfiguredProvider};

const MAX_SYM_WALK_DEPTH: usize = 24;

pub(super) enum SymmetryProbe {
    None,
    Group(Box<SymmetryGroup>),
    Fallback,
}

/// Silently evaluate `SYMMETRY` if configured.
pub(super) fn probe_symmetry_group(
    provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
) -> SymmetryProbe {
    if provider.model.symmetry.is_none() {
        return SymmetryProbe::None;
    }
    let Ok(slots) = provider.loader_slots() else {
        return SymmetryProbe::Fallback;
    };
    let mut evaluator = Evaluator::new(provider.native);
    let Ok(reduction) = provider.model.state_reduction(&mut evaluator, &slots) else {
        return SymmetryProbe::Fallback;
    };
    if !evaluator.take_effects().is_empty() {
        return SymmetryProbe::Fallback;
    }
    let Some(group) = reduction.symmetry() else {
        return SymmetryProbe::Fallback;
    };
    let dummy_specs = vec![diodor_values::FlatSlotSpec::Fixed; 1];
    match group.with_flat_slots(&dummy_specs) {
        Some(cloned) => SymmetryProbe::Group(Box::new(cloned)),
        None => SymmetryProbe::Fallback,
    }
}

/// Top-level rewritten disjunct group produced by `rewrite_next` when symmetry
/// is active.
pub(super) enum SymDisjunctGroup<'a> {
    Single(Expr<'a>),
    Family {
        members: Vec<Expr<'a>>,
        bindings: Vec<Vec<Value>>,
    },
}

/// Compiled action group ready for stabilizer-pruned evaluation in
/// `next_fast_reduced_pruned`.
pub(crate) enum SymActionGroup<'r, 'a> {
    Single {
        compiled: CompiledNext<'r, 'a>,
        actions: Vec<Option<Action>>,
    },
    Family {
        members: Vec<(CompiledNext<'r, 'a>, Vec<Option<Action>>)>,
        perm_table: Vec<u16>,
        num_members: usize,
    },
}

/// Precompiled stabilizer-pruning plan for a flattened symmetry model.
pub(crate) struct SymActionPlan<'r, 'a> {
    pub(crate) groups: Vec<SymActionGroup<'r, 'a>>,
}

/// Returns `true` if every configured invariant, state constraint, and action
/// property of `model` is proven `G`-invariant under `group`.
pub(super) fn model_checks_are_sym_invariant(
    model: &Model<'_, '_, '_, '_>,
    group: &SymmetryGroup,
) -> bool {
    if group.order() <= 1 || model.view.is_some() || !model.action_constraints.is_empty() {
        return false;
    }
    let env = model.environment();
    for inv in &model.invariants {
        if !predicate_is_sym_invariant(&inv.predicate, env, group) {
            return false;
        }
    }
    for con in &model.constraints {
        if !predicate_is_sym_invariant(&con.predicate, env, group) {
            return false;
        }
    }
    for prop in &model.properties {
        for constituent in &prop.constituents {
            match constituent {
                PropertyCheck::Action(rel) => {
                    if !predicate_is_sym_invariant(&rel.action, env, group)
                        || !rel.subscript.as_ref().is_none_or(|t| {
                            t.captures.is_empty()
                                && expr_is_sym_equivariant(t.expression, env, group, &[])
                        })
                    {
                        return false;
                    }
                }
                PropertyCheck::Constant(p) | PropertyCheck::Initial(p) => {
                    if !predicate_is_sym_invariant(p, env, group) {
                        return false;
                    }
                }
                PropertyCheck::Invariant(term) | PropertyCheck::Temporal(term) => {
                    if !term.captures.is_empty()
                        || !expr_is_sym_equivariant(term.expression, env, group, &[])
                    {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn predicate_is_sym_invariant(
    predicate: &Predicate<'_, '_>,
    env: &Environment<'_, '_>,
    group: &SymmetryGroup,
) -> bool {
    match predicate {
        Predicate::Literal(_) => true,
        Predicate::Expression(term) => {
            term.captures.is_empty() && expr_is_sym_equivariant(term.expression, env, group, &[])
        }
    }
}

/// Returns `true` if `expr` (in the original unflattened `env`) is proven
/// `G`-equivariant given that `initial_bound` are equivariantly bound lexical
/// variables (e.g., the `\E` binders of an unrolled action family).
pub(super) fn expr_is_sym_equivariant(
    expr: &Expr<'_>,
    env: &Environment<'_, '_>,
    group: &SymmetryGroup,
    initial_bound: &[&str],
) -> bool {
    let mut bound: HashSet<&str> = initial_bound.iter().copied().collect();
    let mut active_ops: HashSet<&str> = HashSet::new();
    walk_equivariant(expr, env, group, &mut bound, &mut active_ops, 0)
}

fn push_binder<'a>(binder: &Binder<'a>, bound: &mut HashSet<&'a str>, added: &mut Vec<&'a str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for n in names {
                if bound.insert(n.text) {
                    added.push(n.text);
                }
            }
        }
    }
}

fn pop_bound<'a>(bound: &mut HashSet<&'a str>, added: Vec<&'a str>) {
    for n in added {
        bound.remove(n);
    }
}

fn strip_groups<'e, 'src>(mut expr: &'e Expr<'src>) -> &'e Expr<'src> {
    const MAX_GROUP_DEPTH: usize = 4_096;
    let mut depth = 0_usize;
    while let ExprKind::Group(inner) = &expr.kind {
        debug_assert!(
            depth < MAX_GROUP_DEPTH,
            "nested Group depth exceeded {MAX_GROUP_DEPTH}"
        );
        if depth >= MAX_GROUP_DEPTH {
            break;
        }
        depth += 1;
        expr = inner;
    }
    expr
}

fn same_expr_slice(ax: &[Expr<'_>], ay: &[Expr<'_>], depth: usize) -> bool {
    ax.len() == ay.len()
        && ax
            .iter()
            .zip(ay)
            .all(|(x, y)| same_expr_ignoring_span(x, y, depth + 1))
}

fn same_call_or_index_expr(a: &ExprKind<'_>, b: &ExprKind<'_>, depth: usize) -> bool {
    match (a, b) {
        (
            ExprKind::Field {
                target: tx,
                field: fx,
            },
            ExprKind::Field {
                target: ty,
                field: fy,
            },
        ) => fx.text == fy.text && same_expr_ignoring_span(tx, ty, depth + 1),
        (
            ExprKind::Index {
                target: tx,
                arguments: ax,
            },
            ExprKind::Index {
                target: ty,
                arguments: ay,
            },
        ) => same_expr_ignoring_span(tx, ty, depth + 1) && same_expr_slice(ax, ay, depth),
        (
            ExprKind::Call {
                name: nx,
                arguments: ax,
            },
            ExprKind::Call {
                name: ny,
                arguments: ay,
            },
        ) => nx.text == ny.text && same_expr_slice(ax, ay, depth),
        (
            ExprKind::GlobalCall {
                name: nx,
                slot: sx,
                arguments: ax,
            },
            ExprKind::GlobalCall {
                name: ny,
                slot: sy,
                arguments: ay,
            },
        ) => nx.text == ny.text && sx == sy && same_expr_slice(ax, ay, depth),
        _ => false,
    }
}

fn same_compound_expr(a: &ExprKind<'_>, b: &ExprKind<'_>, depth: usize) -> bool {
    match (a, b) {
        (
            ExprKind::Prefix {
                operator: ox,
                operand: ex,
            },
            ExprKind::Prefix {
                operator: oy,
                operand: ey,
            },
        )
        | (
            ExprKind::Postfix {
                operator: ox,
                operand: ex,
            },
            ExprKind::Postfix {
                operator: oy,
                operand: ey,
            },
        ) => ox.kind == oy.kind && same_expr_ignoring_span(ex, ey, depth + 1),
        (
            ExprKind::Binary {
                left: lx,
                operator: ox,
                right: rx,
            },
            ExprKind::Binary {
                left: ly,
                operator: oy,
                right: ry,
            },
        ) => {
            ox.kind == oy.kind
                && same_expr_ignoring_span(lx, ly, depth + 1)
                && same_expr_ignoring_span(rx, ry, depth + 1)
        }
        (ExprKind::Tuple(ax), ExprKind::Tuple(ay)) | (ExprKind::Set(ax), ExprKind::Set(ay)) => {
            same_expr_slice(ax, ay, depth)
        }
        _ => same_call_or_index_expr(a, b, depth),
    }
}

fn same_expr_ignoring_span(a: &Expr<'_>, b: &Expr<'_>, depth: usize) -> bool {
    if depth > MAX_SYM_WALK_DEPTH {
        return false;
    }
    let a = strip_groups(a);
    let b = strip_groups(b);
    match (&a.kind, &b.kind) {
        (ExprKind::Boolean(x), ExprKind::Boolean(y)) => x == y,
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::Integer(x), ExprKind::Integer(y))
        | (ExprKind::Decimal(x), ExprKind::Decimal(y))
        | (ExprKind::Identifier(x), ExprKind::Identifier(y)) => x == y,
        (ExprKind::String(x), ExprKind::String(y)) => x == y,
        (ExprKind::StateRead { slot: x, .. }, ExprKind::StateRead { slot: y, .. })
        | (ExprKind::ConstSlot { slot: x, .. }, ExprKind::ConstSlot { slot: y, .. }) => x == y,
        (
            ExprKind::GlobalRead { name: nx, slot: sx },
            ExprKind::GlobalRead { name: ny, slot: sy },
        ) => nx == ny && sx == sy,
        (ak, bk) => same_compound_expr(ak, bk, depth),
    }
}

/// Recognizes unique integer min/max `CHOOSE x \in S : \A y \in S : x <= y`
/// (or `>=`), returning the inner quantifier domain when the predicate matches
/// the shape. The caller must verify that both domains are `G`-equivariant and
/// structurally equal.
fn unique_int_minmax_choose_inner_domain<'e, 'src>(
    binder: &Binder<'_>,
    predicate: &'e Expr<'src>,
) -> Option<&'e Expr<'src>> {
    let Binder::Names(names) = binder else {
        return None;
    };
    let [x_name] = names.as_slice() else {
        return None;
    };
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_groups(predicate).kind
    else {
        return None;
    };
    let [b] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(y_names) = &b.binder else {
        return None;
    };
    let [y_name] = y_names.as_slice() else {
        return None;
    };
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(body).kind
    else {
        return None;
    };
    if !matches!(
        operator.kind,
        OperatorKind::LessEqual | OperatorKind::GreaterEqual
    ) {
        return None;
    }
    let is_ident = |e: &Expr<'_>, target: &str| matches!(strip_groups(e).kind, ExprKind::Identifier(n) if n == target);
    let matches_vars = (is_ident(left, x_name.text) && is_ident(right, y_name.text))
        || (is_ident(left, y_name.text) && is_ident(right, x_name.text));
    matches_vars.then_some(&b.domain)
}

fn walk_ident<'src>(
    name: &'src str,
    slot: Option<usize>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    if bound.contains(name) || env.variable_slot(name).is_some() || env.is_pure_builtin(name) {
        return true;
    }
    if let Some(val) = env.constant(name) {
        return group.is_value_invariant(val);
    }
    if let Some((params, body)) = env.resolved_definition(name, slot)
        && params.is_empty()
    {
        if !active_ops.insert(name) {
            return true;
        }
        let mut inner_bound = HashSet::new();
        let ok = walk_equivariant(body, env, group, &mut inner_bound, active_ops, depth + 1);
        active_ops.remove(name);
        return ok;
    }
    false
}

fn walk_call<'src>(
    (name, slot): (&'src str, Option<usize>),
    arguments: &[Expr<'src>],
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    if !arguments
        .iter()
        .all(|a| walk_equivariant(a, env, group, bound, active_ops, depth + 1))
    {
        return false;
    }
    if bound.contains(name) || env.is_pure_builtin(name) {
        return true;
    }
    let Some((params, body)) = env.resolved_definition(name, slot) else {
        return false;
    };
    if params.len() != arguments.len() {
        return false;
    }
    if !active_ops.insert(name) {
        return true;
    }
    let mut inner_bound = HashSet::new();
    for p in params {
        match p {
            Parameter::Value(pn) | Parameter::Operator { name: pn, .. } => {
                inner_bound.insert(*pn);
            }
        }
    }
    let ok = walk_equivariant(body, env, group, &mut inner_bound, active_ops, depth + 1);
    active_ops.remove(name);
    ok
}

fn walk_bounds<'src>(
    bounds: &[Bound<'src>],
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> Option<Vec<&'src str>> {
    for b in bounds {
        if !walk_equivariant(&b.domain, env, group, bound, active_ops, depth + 1) {
            return None;
        }
    }
    let mut added = Vec::new();
    for b in bounds {
        push_binder(&b.binder, bound, &mut added);
    }
    Some(added)
}

fn walk_let<'src>(
    definitions: &[diodor_syntax::LocalDefinition<'src>],
    body: &Expr<'src>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    let mut added = Vec::new();
    for def in definitions {
        match &def.kind {
            LocalDefinitionKind::Operator {
                name: OperatorName::Named(op_name),
                parameters,
                body: def_body,
                ..
            } => {
                let mut param_added = Vec::new();
                for p in parameters {
                    if let OperatorName::Named(n) = &p.name
                        && bound.insert(n.text)
                    {
                        param_added.push(n.text);
                    }
                }
                let ok = walk_equivariant(def_body, env, group, bound, active_ops, depth + 1);
                pop_bound(bound, param_added);
                if !ok {
                    pop_bound(bound, added);
                    return false;
                }
                if bound.insert(op_name.text) {
                    added.push(op_name.text);
                }
            }
            LocalDefinitionKind::Function {
                name,
                bounds,
                body: def_body,
                ..
            } => {
                let Some(b_added) = walk_bounds(bounds, env, group, bound, active_ops, depth)
                else {
                    pop_bound(bound, added);
                    return false;
                };
                let ok = walk_equivariant(def_body, env, group, bound, active_ops, depth + 1);
                pop_bound(bound, b_added);
                if !ok {
                    pop_bound(bound, added);
                    return false;
                }
                if bound.insert(name.text) {
                    added.push(name.text);
                }
            }
            _ => {
                pop_bound(bound, added);
                return false;
            }
        }
    }
    let ok = walk_equivariant(body, env, group, bound, active_ops, depth + 1);
    pop_bound(bound, added);
    ok
}

fn walk_scoped<'src>(
    bounds: &[Bound<'src>],
    body: &Expr<'src>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    let Some(added) = walk_bounds(bounds, env, group, bound, active_ops, depth) else {
        return false;
    };
    let ok = walk_equivariant(body, env, group, bound, active_ops, depth + 1);
    pop_bound(bound, added);
    ok
}

fn walk_compound<'src>(
    expr: &Expr<'src>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::SetFilter {
            bound: b,
            predicate,
        } => walk_scoped(
            std::slice::from_ref(b),
            predicate,
            env,
            group,
            bound,
            active_ops,
            depth,
        ),
        ExprKind::SetMap { element, bounds }
        | ExprKind::Function {
            bounds,
            body: element,
        } => walk_scoped(bounds, element, env, group, bound, active_ops, depth),
        ExprKind::Except { target, updates } => {
            walk_equivariant(target, env, group, bound, active_ops, depth + 1)
                && updates.iter().all(|u| {
                    u.selectors.iter().all(|s| match s {
                        ExceptSelector::Index { arguments, .. } => arguments
                            .iter()
                            .all(|a| walk_equivariant(a, env, group, bound, active_ops, depth + 1)),
                        ExceptSelector::Field { .. } => true,
                    }) && walk_equivariant(&u.value, env, group, bound, active_ops, depth + 1)
                })
        }
        ExprKind::Case { arms, other } => {
            arms.iter().all(|a| {
                walk_equivariant(&a.condition, env, group, bound, active_ops, depth + 1)
                    && walk_equivariant(&a.value, env, group, bound, active_ops, depth + 1)
            }) && other
                .as_deref()
                .is_none_or(|o| walk_equivariant(o, env, group, bound, active_ops, depth + 1))
        }
        ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body,
            ..
        } => walk_scoped(bounds, body, env, group, bound, active_ops, depth),
        ExprKind::Choose {
            binder,
            domain: Some(dom),
            predicate,
        } => unique_int_minmax_choose_inner_domain(binder, predicate).is_some_and(|inner_dom| {
            same_expr_ignoring_span(dom, inner_dom, 0)
                && walk_equivariant(dom, env, group, bound, active_ops, depth + 1)
                && walk_equivariant(inner_dom, env, group, bound, active_ops, depth + 1)
        }),
        ExprKind::Let { definitions, body } => {
            walk_let(definitions, body, env, group, bound, active_ops, depth)
        }
        _ => false,
    }
}

fn walk_ops<'src>(
    expr: &Expr<'src>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    match &expr.kind {
        ExprKind::Call { name, arguments } => walk_call(
            (name.text, None),
            arguments,
            env,
            group,
            bound,
            active_ops,
            depth,
        ),
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => walk_call(
            (name.text, Some(*slot)),
            arguments,
            env,
            group,
            bound,
            active_ops,
            depth,
        ),
        ExprKind::Index { target, arguments } => {
            walk_equivariant(target, env, group, bound, active_ops, depth + 1)
                && arguments
                    .iter()
                    .all(|a| walk_equivariant(a, env, group, bound, active_ops, depth + 1))
        }
        ExprKind::Field { target, .. }
        | ExprKind::Prefix {
            operand: target, ..
        }
        | ExprKind::Postfix {
            operand: target, ..
        } => walk_equivariant(target, env, group, bound, active_ops, depth + 1),
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => {
            walk_equivariant(left, env, group, bound, active_ops, depth + 1)
                && walk_equivariant(right, env, group, bound, active_ops, depth + 1)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|i| walk_equivariant(&i.operand, env, group, bound, active_ops, depth + 1)),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            walk_equivariant(condition, env, group, bound, active_ops, depth + 1)
                && walk_equivariant(then_branch, env, group, bound, active_ops, depth + 1)
                && walk_equivariant(else_branch, env, group, bound, active_ops, depth + 1)
        }
        _ => walk_compound(expr, env, group, bound, active_ops, depth),
    }
}

fn walk_equivariant<'src>(
    expr: &Expr<'src>,
    env: &Environment<'_, 'src>,
    group: &SymmetryGroup,
    bound: &mut HashSet<&'src str>,
    active_ops: &mut HashSet<&'src str>,
    depth: usize,
) -> bool {
    if depth > MAX_SYM_WALK_DEPTH {
        return false;
    }
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::StateRead { .. }
        | ExprKind::At => true,
        ExprKind::ConstSlot { slot, .. } => env
            .const_slots()
            .get(*slot)
            .is_some_and(|val| group.is_value_invariant(val)),
        ExprKind::Identifier(name) => walk_ident(name, None, env, group, bound, active_ops, depth),
        ExprKind::GlobalRead { name, slot } => {
            walk_ident(name, Some(*slot), env, group, bound, active_ops, depth)
        }
        ExprKind::Group(inner) => walk_equivariant(inner, env, group, bound, active_ops, depth),
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .all(|e| walk_equivariant(e, env, group, bound, active_ops, depth + 1)),
        ExprKind::CartesianProduct { factors, .. } => factors
            .iter()
            .all(|e| walk_equivariant(e, env, group, bound, active_ops, depth + 1)),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .all(|f| walk_equivariant(&f.value, env, group, bound, active_ops, depth + 1)),
        _ => walk_ops(expr, env, group, bound, active_ops, depth),
    }
}
