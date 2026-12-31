//! Action leaf decomposition into per-slot guards, writes, and pure `LET` closures.

use std::collections::HashSet;

use diodor_syntax::{
    Binder, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, Operator, OperatorKind,
    QuantifierBindings, QuantifierKind,
};

use super::super::rewrite::make_unchanged;
use super::ast::{
    ReadWalkCtx, WalkOut, collect_and_conjuncts, collect_unchanged_slots, op_name_str,
    primed_state_var_slot, strip_groups, walk_expr,
};
use super::{
    GuardItem, GuardSpec, MAX_AST_DEPTH, MAX_READ_SLOTS, MAX_WRITE_SLOTS, PlanExpr, WriteItem,
    WriteSpec,
};

pub(super) fn mask_to_slots(mut mask: u64) -> Option<Vec<u8>> {
    let count = usize::try_from(mask.count_ones()).ok()?;
    if count > MAX_READ_SLOTS {
        return None;
    }
    let mut slots = Vec::with_capacity(count);
    while mask != 0 {
        let s = u8::try_from(mask.trailing_zeros()).ok()?;
        mask &= mask - 1;
        slots.push(s);
    }
    debug_assert_eq!(
        slots.len(),
        count,
        "mask_to_slots must emit one slot index per set bit"
    );
    Some(slots)
}

pub(super) fn make_guard_spec(read_mask: u64) -> Option<GuardSpec> {
    let slots = mask_to_slots(read_mask)?;
    Some(match slots.len() {
        0 => GuardSpec::Const,
        1 => GuardSpec::Single(slots[0]),
        _ => GuardSpec::Multi(slots),
    })
}

fn make_write_spec(read_mask: u64) -> Option<WriteSpec> {
    let slots = mask_to_slots(read_mask)?;
    Some(match slots.len() {
        0 => WriteSpec::Const,
        1 => WriteSpec::Single(slots[0]),
        _ => WriteSpec::Multi(slots),
    })
}

pub(super) fn intern_guard<'r, 'a>(
    spec: GuardSpec,
    expr: PlanExpr<'r, 'a>,
    interned: &mut Vec<(GuardSpec, PlanExpr<'r, 'a>)>,
) -> GuardItem<'r, 'a> {
    if let Some(pos) = interned.iter().position(|(s, e)| *s == spec && *e == expr) {
        return GuardItem {
            cache_idx: pos,
            spec,
            expr,
            is_counted: false,
        };
    }
    let cache_idx = interned.len();
    interned.push((spec.clone(), expr.clone()));
    GuardItem {
        cache_idx,
        spec,
        expr,
        is_counted: false,
    }
}

/// `condition /\ UNCHANGED vars`, which has a successor for each way in which
/// the condition holds.
fn counted<'a>(condition: Expr<'a>, ctx: &ReadWalkCtx<'_, '_, 'a>) -> Expr<'a> {
    let span = condition.span;
    let names = ctx.var_index.keys().map(|name| Expr {
        kind: ExprKind::Identifier(name),
        span,
    });
    let variables = Expr {
        kind: ExprKind::Tuple(names.collect()),
        span,
    };
    Expr {
        kind: ExprKind::Binary {
            left: Box::new(condition),
            operator: Operator {
                kind: OperatorKind::And,
                text: "/\\",
                span,
            },
            right: Box::new(make_unchanged(variables, span)),
        },
        span,
    }
}

/// The set of witnesses of a counted guard, if each is one element for which
/// the body holds in one way.
pub(super) fn witnesses<'a>(guard: &Expr<'a>) -> Option<Expr<'a>> {
    match &guard.kind {
        ExprKind::Binary { left, right, .. } if is_unchanged(right) => witness_set(left),
        _ => None,
    }
}

fn is_unchanged(expr: &Expr<'_>) -> bool {
    matches!(&expr.kind, ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::Unchanged)
}

fn witness_set<'a>(condition: &Expr<'a>) -> Option<Expr<'a>> {
    let condition = strip_groups(condition);
    let kind = match &condition.kind {
        ExprKind::Let { definitions, body } => ExprKind::Let {
            definitions: definitions.clone(),
            body: Box::new(witness_set(body)?),
        },
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } if let [bound] = bounds.as_slice()
            && matches!(&bound.binder, Binder::Names(names) if names.len() == 1)
            && is_comparison(body) =>
        {
            ExprKind::SetFilter {
                bound: Box::new(bound.clone()),
                predicate: body.clone(),
            }
        }
        _ => return None,
    };
    let span = condition.span;
    Some(Expr { kind, span })
}

/// Whether an expression is a comparison, or several joined by `/\`.
fn is_comparison(expr: &Expr<'_>) -> bool {
    use OperatorKind::{
        And, Equal, Greater, GreaterEqual, In, Less, LessEqual, NotEqual, NotIn, SubsetEqual,
    };
    match &strip_groups(expr).kind {
        ExprKind::Junction { kind: And, items } => {
            items.iter().all(|item| is_comparison(&item.operand))
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator.kind {
            And => is_comparison(left) && is_comparison(right),
            Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual | In | NotIn
            | SubsetEqual => true,
            _ => false,
        },
        _ => false,
    }
}

struct PureLetScope<'r, 'a> {
    defs: &'r [LocalDefinition<'a>],
    names: Vec<&'a str>,
    read_masks: Vec<u64>,
    deps: Vec<u32>,
}

impl<'r, 'a> PureLetScope<'r, 'a> {
    fn build(defs: &'r [LocalDefinition<'a>], pure_ctx: &ReadWalkCtx<'_, 'r, 'a>) -> Option<Self> {
        if defs.is_empty() || defs.len() > 32 {
            return None;
        }
        let mut names = Vec::with_capacity(defs.len());
        let mut read_masks = Vec::with_capacity(defs.len());
        let mut local_deps = Vec::with_capacity(defs.len());
        for def in defs {
            let LocalDefinitionKind::Operator {
                name,
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                return None;
            };
            if !parameters.is_empty() {
                return None;
            }
            let op_str = op_name_str(name)?;
            if pure_ctx.var_index.contains_key(op_str) || names.contains(&op_str) {
                return None;
            }
            let def_ctx = ReadWalkCtx {
                let_names: &names,
                ..*pure_ctx
            };
            let mut out = WalkOut::default();
            let mut bound = HashSet::new();
            if !walk_expr(def_body, &def_ctx, &mut bound, &mut out, 0) {
                return None;
            }
            let mut full_mask = out.read_mask;
            let mut full_deps = out.used_locals;
            for (j, (&rm, &jd)) in read_masks.iter().zip(local_deps.iter()).enumerate() {
                if (out.used_locals & (1_u32 << j)) != 0 {
                    full_mask |= rm;
                    full_deps |= jd;
                }
            }
            names.push(op_str);
            read_masks.push(full_mask);
            local_deps.push(full_deps);
        }
        Some(Self {
            defs,
            names,
            read_masks,
            deps: local_deps,
        })
    }

    fn close_and_wrap(&self, expr: &'r Expr<'a>, out: &WalkOut) -> (u64, PlanExpr<'r, 'a>) {
        if out.used_locals == 0 {
            return (out.read_mask, PlanExpr::Borrowed(expr));
        }
        let mut needed = out.used_locals;
        for (j, &jd) in self.deps.iter().enumerate().rev() {
            if (needed & (1_u32 << j)) != 0 {
                needed |= jd;
            }
        }
        let mut read_mask = out.read_mask;
        let mut used_defs = Vec::new();
        for (j, def) in self.defs.iter().enumerate() {
            if (needed & (1_u32 << j)) != 0 {
                read_mask |= self.read_masks[j];
                used_defs.push(def.clone());
            }
        }
        let wrapped = Expr {
            kind: ExprKind::Let {
                definitions: used_defs,
                body: Box::new(expr.clone()),
            },
            span: expr.span,
        };
        (read_mask, PlanExpr::Owned(Box::new(wrapped)))
    }
}

/// Whether evaluating an expression certainly gives a value.
fn cannot_fail(expr: &Expr<'_>, ctx: &ReadWalkCtx<'_, '_, '_>) -> bool {
    match &strip_groups(expr).kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. } => true,
        ExprKind::Identifier(name) => ctx.var_index.contains_key(name),
        ExprKind::GlobalRead { name, .. } => ctx.env.constant(name).is_some(),
        ExprKind::Set(items) | ExprKind::Tuple(items) => {
            items.iter().all(|item| cannot_fail(item, ctx))
        }
        ExprKind::Record(fields) => fields.iter().all(|field| cannot_fail(&field.value, ctx)),
        _ => false,
    }
}

struct DecomposeAcc<'r, 'a> {
    num_vars: usize,
    guards: Vec<GuardItem<'r, 'a>>,
    writes: Vec<WriteItem<'r, 'a>>,
    written_mask: u64,
    unchanged_mask: u64,
    /// Whether evaluating an assignment so far could fail.
    writes_can_fail: bool,
}

/// The ways in which a condition can hold.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Ways {
    One,
    /// One for each witness of `\E`. Many conditions have at most one.
    Witnesses,
    /// Those of `\/` or `[A]_v`.
    Disjuncts,
}

fn ways(expr: &Expr<'_>, ctx: &ReadWalkCtx<'_, '_, '_>, depth: usize) -> Ways {
    if depth > MAX_AST_DEPTH {
        return Ways::Disjuncts;
    }
    let of = |expr: &Expr<'_>| ways(expr, ctx, depth + 1);
    let of_operator = |name: &str| match ctx.global_ops.get(name) {
        Some((_, body)) => of(body),
        None => Ways::One,
    };
    let most = |ways: &mut dyn Iterator<Item = Ways>| ways.max().unwrap_or(Ways::One);
    match &strip_groups(expr).kind {
        ExprKind::Action { .. }
        | ExprKind::Junction {
            kind: OperatorKind::Or,
            ..
        } => Ways::Disjuncts,
        ExprKind::Junction { items, .. } => most(&mut items.iter().map(|item| of(&item.operand))),
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            body,
            ..
        } => of(body).max(Ways::Witnesses),
        ExprKind::Binary {
            left,
            operator,
            right,
        } => match operator.kind {
            OperatorKind::Or => Ways::Disjuncts,
            OperatorKind::And => of(left).max(of(right)),
            OperatorKind::Implies => of(right),
            _ => Ways::One,
        },
        ExprKind::If {
            then_branch,
            else_branch,
            ..
        } => of(then_branch).max(of(else_branch)),
        ExprKind::Case { arms, other } => {
            let values = arms.iter().map(|arm| &arm.value).chain(other.as_deref());
            most(&mut values.map(of))
        }
        ExprKind::Let { body, .. } => of(body),
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => of_operator(name),
        ExprKind::Call { name, .. } | ExprKind::GlobalCall { name, .. } => of_operator(name.text),
        _ => Ways::One,
    }
}

impl<'r, 'a> DecomposeAcc<'r, 'a> {
    const fn is_complete(&self) -> bool {
        let all = if self.num_vars == 64 {
            u64::MAX
        } else {
            (1_u64 << self.num_vars) - 1
        };
        self.written_mask | self.unchanged_mask == all
    }

    fn add_assignment(
        &mut self,
        slot: usize,
        right: &'r Expr<'a>,
        pure_ctx: &ReadWalkCtx<'_, 'r, 'a>,
        let_scope: Option<&PureLetScope<'r, 'a>>,
        write_count: &mut usize,
    ) -> bool {
        if slot >= self.num_vars || self.writes.len() >= MAX_WRITE_SLOTS {
            return false;
        }
        let bit = 1_u64 << slot;
        if (self.written_mask & bit) != 0 {
            return false;
        }
        self.written_mask |= bit;
        self.writes_can_fail |= !cannot_fail(right, pure_ctx);
        let ctx = match let_scope {
            Some(ls) => ReadWalkCtx {
                let_names: &ls.names,
                ..*pure_ctx
            },
            None => *pure_ctx,
        };
        let mut out = WalkOut::default();
        let mut bound = HashSet::new();
        if !walk_expr(right, &ctx, &mut bound, &mut out, 0) {
            return false;
        }
        let (r_mask, expr) = match let_scope {
            Some(ls) => ls.close_and_wrap(right, &out),
            None => (out.read_mask, PlanExpr::Borrowed(right)),
        };
        let Some(spec) = make_write_spec(r_mask) else {
            return false;
        };
        let Ok(target_slot) = u8::try_from(slot) else {
            return false;
        };
        let cache_idx = *write_count;
        *write_count += 1;
        self.writes.push(WriteItem {
            cache_idx,
            target_slot,
            spec,
            expr,
        });
        true
    }

    fn add_guard(
        &mut self,
        c: &'r Expr<'a>,
        pure_ctx: &ReadWalkCtx<'_, 'r, 'a>,
        let_scope: Option<&PureLetScope<'r, 'a>>,
        interned_guards: &mut Vec<(GuardSpec, PlanExpr<'r, 'a>)>,
    ) -> bool {
        // Guards are evaluated first, and a guard that does not hold would hide
        // the error of an assignment before it.
        if self.writes_can_fail {
            return false;
        }
        // TLC makes a successor for each way in which a condition holds, unless
        // every variable already has its value.
        let ways = if self.is_complete() {
            Ways::One
        } else {
            ways(c, pure_ctx, 0)
        };
        if ways == Ways::Disjuncts {
            return false;
        }
        let ctx = match let_scope {
            Some(ls) => ReadWalkCtx {
                let_names: &ls.names,
                ..*pure_ctx
            },
            None => *pure_ctx,
        };
        let mut out = WalkOut::default();
        let mut bound = HashSet::new();
        if !walk_expr(c, &ctx, &mut bound, &mut out, 0) {
            return false;
        }
        let (g_mask, expr) = match let_scope {
            Some(ls) => ls.close_and_wrap(c, &out),
            None => (out.read_mask, PlanExpr::Borrowed(c)),
        };
        let Some(spec) = make_guard_spec(g_mask) else {
            return false;
        };
        let is_counted = ways == Ways::Witnesses;
        let expr = if is_counted {
            PlanExpr::Owned(Box::new(counted(expr.as_expr().clone(), pure_ctx)))
        } else {
            expr
        };
        self.guards.push(GuardItem {
            is_counted,
            ..intern_guard(spec, expr, interned_guards)
        });
        true
    }

    fn process_conjuncts(
        &mut self,
        conjuncts: &[&'r Expr<'a>],
        pure_ctx: &ReadWalkCtx<'_, 'r, 'a>,
        let_scope: Option<&PureLetScope<'r, 'a>>,
        interned_guards: &mut Vec<(GuardSpec, PlanExpr<'r, 'a>)>,
        write_count: &mut usize,
    ) -> bool {
        for &c in conjuncts {
            let c = strip_groups(c);
            if let_scope.is_none()
                && let ExprKind::Let { definitions, body } = &c.kind
                && let Some(scope) = PureLetScope::build(definitions, pure_ctx)
            {
                let mut inner = Vec::new();
                collect_and_conjuncts(body, pure_ctx.global_ops, &mut inner, 0);
                if !self.process_conjuncts(
                    &inner,
                    pure_ctx,
                    Some(&scope),
                    interned_guards,
                    write_count,
                ) {
                    return false;
                }
                continue;
            }
            if let ExprKind::Prefix { operator, operand } = &c.kind
                && operator.kind == OperatorKind::Unchanged
            {
                if !collect_unchanged_slots(operand, pure_ctx, &mut self.unchanged_mask, 0) {
                    return false;
                }
                continue;
            }
            if let ExprKind::Binary {
                left,
                operator,
                right,
            } = &c.kind
                && operator.kind == OperatorKind::Equal
                && let Some(slot) = primed_state_var_slot(left, pure_ctx.var_index)
            {
                if !self.add_assignment(slot, right, pure_ctx, let_scope, write_count) {
                    return false;
                }
                continue;
            }
            if !self.add_guard(c, pure_ctx, let_scope, interned_guards) {
                return false;
            }
        }
        true
    }
}

pub(super) fn try_decompose_leaf<'r, 'a>(
    conjuncts: &[&'r Expr<'a>],
    pure_ctx: &ReadWalkCtx<'_, 'r, 'a>,
    num_vars: usize,
    interned_guards: &mut Vec<(GuardSpec, PlanExpr<'r, 'a>)>,
    write_count: &mut usize,
) -> Option<(Vec<GuardItem<'r, 'a>>, Vec<WriteItem<'r, 'a>>)> {
    let mut acc = DecomposeAcc {
        num_vars,
        guards: Vec::new(),
        writes: Vec::new(),
        written_mask: 0,
        unchanged_mask: 0,
        writes_can_fail: false,
    };
    if !acc.process_conjuncts(conjuncts, pure_ctx, None, interned_guards, write_count) {
        return None;
    }
    if (acc.written_mask & acc.unchanged_mask) != 0 || !acc.is_complete() {
        return None;
    }
    Some((acc.guards, acc.writes))
}
