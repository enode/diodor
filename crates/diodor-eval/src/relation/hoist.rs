//! Staged existential (`\E`) guard and `LET` hoisting for `Solver`.
//!
//! When a multi-variable `\E x_0 \in S_0, ..., x_{n-1} \in S_{n-1} : body`
//! contains pure unprimed conjuncts (or pure nullary `LET` bindings and their
//! conjuncts) that only depend on a prefix `x_0..=x_k` (`k < n - 1`), we
//! evaluate them as soon as `x_k` is bound rather than iterating the full
//! Cartesian product `S_0 × ... × S_{n-1}`.

use diodor_syntax::{
    Binder, Bound, ExceptSelector, Expr, ExprKind, LocalDefinition, LocalDefinitionKind,
    OperatorKind, OperatorName, QuantifierBindings,
};

use crate::compounds::SetCursor;
use crate::environment::{Binding, Datum, Environment, Scope, Target};
use crate::error::Result as EvalResult;
use crate::{Run, View};

use super::solve::Site;

/// One hoisted action executed at a specific binder level `k < n - 1`.
pub(super) enum StagedStep<'ast, 'src> {
    /// Evaluate a pure `LET` binding and bind `name` in the level's scope.
    Bind {
        name: &'src str,
        expr: &'ast Expr<'src>,
        swallow_err: bool,
    },
    /// Evaluate a pure unprimed Boolean guard; `false` prunes levels `k+1..n`.
    Guard {
        expr: &'ast Expr<'src>,
        swallow_err: bool,
    },
}

/// Execution plan for a staged multi-variable `\E` with hoisted guards/`LET`s.
pub(super) struct StagedExistsPlan<'ast, 'src> {
    pub(super) bound_names: Vec<&'src str>,
    pub(super) levels: Vec<Vec<StagedStep<'ast, 'src>>>,
    pub(super) remaining: Vec<&'ast Expr<'src>>,
    pub(super) original_body: &'ast Expr<'src>,
}

/// Resumable DFS cursor over staged `\E` levels yielding only passing scopes.
pub(super) struct StagedExistsState<'ast, 'src> {
    pub(super) plan: StagedExistsPlan<'ast, 'src>,
    cursors: Vec<SetCursor<'ast, 'src>>,
    active: Vec<SetCursor<'ast, 'src>>,
    scopes: Vec<Scope<'ast, 'src>>,
    fallback_at: Vec<bool>,
    level: usize,
    pub(super) site: Site<'ast, 'src>,
}

impl<'ast, 'src> StagedExistsState<'ast, 'src> {
    pub(super) fn new(
        plan: StagedExistsPlan<'ast, 'src>,
        cursors: Vec<SetCursor<'ast, 'src>>,
        site: Site<'ast, 'src>,
    ) -> Self {
        let n = cursors.len();
        let active = cursors.clone();
        let scopes = vec![Scope::default(); n];
        let fallback_at = vec![false; n];
        Self {
            plan,
            cursors,
            active,
            scopes,
            fallback_at,
            level: 0,
            site,
        }
    }

    /// Advance the staged DFS and return the next `(scope, use_full_body)`.
    pub(super) fn next(
        &mut self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
    ) -> EvalResult<Option<(Scope<'ast, 'src>, bool)>> {
        let n = self.cursors.len();
        // bound: DFS over finite staged quantifier domains, bounded by run.remaining work limit.
        loop {
            let k = self.level;
            let Some(val) = self.active[k].next(run)? else {
                if k == 0 {
                    return Ok(None);
                }
                self.level = k - 1;
                continue;
            };
            let parent_scope = if k == 0 {
                &self.site.scope
            } else {
                &self.scopes[k - 1]
            };
            let mut scope = parent_scope.extend_one(self.plan.bound_names[k], Binding::Value(val));
            let mut fallback = k > 0 && self.fallback_at[k - 1];
            if k + 1 == n {
                return Ok(Some((scope, fallback)));
            }
            if !fallback {
                match self.run_level_steps(run, k, &mut scope)? {
                    LevelOutcome::Pruned => continue,
                    LevelOutcome::Passed => {}
                    LevelOutcome::Fallback => fallback = true,
                }
            }
            self.scopes[k] = scope;
            self.fallback_at[k] = fallback;
            self.active[k + 1] = self.cursors[k + 1].clone();
            self.level = k + 1;
        }
    }

    fn run_level_steps(
        &self,
        run: &mut Run<'_, '_, '_, 'ast, 'src>,
        level: usize,
        scope: &mut Scope<'ast, 'src>,
    ) -> EvalResult<LevelOutcome> {
        let depth = self.site.depth + 1;
        for step in &self.plan.levels[level] {
            let view = View {
                scope: Some(scope),
                inline: None,
                primed: false,
                depth,
            };
            match step {
                StagedStep::Bind {
                    name,
                    expr,
                    swallow_err,
                } => match run.eval(expr, view) {
                    Ok(datum) => *scope = scope.extend_one(name, bind_datum(datum)),
                    Err(_) if *swallow_err => return Ok(LevelOutcome::Fallback),
                    Err(err) => return Err(err),
                },
                StagedStep::Guard { expr, swallow_err } => match run.boolean(expr, view) {
                    Ok(true) => {}
                    Ok(false) => return Ok(LevelOutcome::Pruned),
                    Err(_) if *swallow_err => return Ok(LevelOutcome::Fallback),
                    Err(err) => return Err(err),
                },
            }
        }
        Ok(LevelOutcome::Passed)
    }
}

enum LevelOutcome {
    Passed,
    Pruned,
    Fallback,
}

fn bind_datum<'ast, 'src>(datum: Datum<'ast, 'src>) -> Binding<'ast, 'src> {
    match datum {
        Datum::Finite(val) => Binding::Value(val),
        other => Binding::Data(other),
    }
}

/// Analyze a multi-variable `\E` body and build a [`StagedExistsPlan`] if at
/// least one pure unprimed guard or `LET` binding can be hoisted above the last
/// binder level.
pub(super) fn plan_staged_exists<'ast, 'src>(
    bound_names: Vec<&'src str>,
    body: &'ast Expr<'src>,
    env: &Environment<'ast, 'src>,
    outer_scope: &Scope<'ast, 'src>,
) -> Option<StagedExistsPlan<'ast, 'src>> {
    let n = bound_names.len();
    if n < 2 || !outer_scope.is_empty() {
        return None;
    }
    let mut conjuncts = Vec::new();
    flatten_conjuncts(body, &mut conjuncts);
    let mut levels: Vec<Vec<StagedStep<'ast, 'src>>> = (0..n - 1).map(|_| Vec::new()).collect();
    let mut remaining = Vec::new();
    let mut strict_prefix = true;
    let mut hoisted_any = false;
    for conjunct in conjuncts {
        if let ExprKind::Let {
            definitions,
            body: let_body,
        } = &conjunct.kind
            && try_hoist_let(
                definitions,
                let_body,
                &bound_names,
                env,
                &mut levels,
                &mut remaining,
            )
        {
            hoisted_any = true;
            strict_prefix = false;
            continue;
        }
        if let Some((max_level, _)) = analyze_pure_expr(
            conjunct,
            &AnalyzeCtx::new(env, &bound_names, &[]),
            &mut Vec::new(),
            0,
        ) && max_level < n - 1
        {
            levels[max_level].push(StagedStep::Guard {
                expr: conjunct,
                swallow_err: !strict_prefix,
            });
            hoisted_any = true;
        } else {
            strict_prefix = false;
            remaining.push(conjunct);
        }
    }
    if !hoisted_any {
        return None;
    }
    Some(StagedExistsPlan {
        bound_names,
        levels,
        remaining,
        original_body: body,
    })
}

struct LetDefInfo<'ast, 'src> {
    name: &'src str,
    expr: &'ast Expr<'src>,
    level: usize,
    dep_mask: u64,
    emitted: bool,
}

#[derive(Clone, Copy)]
struct AnalyzeCtx<'a, 'ast, 'src> {
    env: &'a Environment<'ast, 'src>,
    bound_names: &'a [&'src str],
    let_defs: &'a [LetDefInfo<'ast, 'src>],
}

impl<'a, 'ast, 'src> AnalyzeCtx<'a, 'ast, 'src> {
    const fn new(
        env: &'a Environment<'ast, 'src>,
        bound_names: &'a [&'src str],
        let_defs: &'a [LetDefInfo<'ast, 'src>],
    ) -> Self {
        Self {
            env,
            bound_names,
            let_defs,
        }
    }
}

fn try_hoist_let<'ast, 'src>(
    definitions: &'ast [LocalDefinition<'src>],
    let_body: &'ast Expr<'src>,
    bound_names: &[&'src str],
    env: &Environment<'ast, 'src>,
    levels: &mut [Vec<StagedStep<'ast, 'src>>],
    remaining: &mut Vec<&'ast Expr<'src>>,
) -> bool {
    let n = bound_names.len();
    if definitions.is_empty() || definitions.len() > 16 {
        return false;
    }
    let mut defs: Vec<LetDefInfo<'ast, 'src>> = Vec::with_capacity(definitions.len());
    for def in definitions {
        let LocalDefinitionKind::Operator {
            name: OperatorName::Named(name),
            parameters,
            body: def_body,
            ..
        } = &def.kind
        else {
            return false;
        };
        if !parameters.is_empty() || bound_names.contains(&name.text) {
            return false;
        }
        let ctx = AnalyzeCtx::new(env, bound_names, &defs);
        let Some((level, dep_mask)) = analyze_pure_expr(def_body, &ctx, &mut Vec::new(), 0) else {
            return false;
        };
        if level >= n - 1 {
            return false;
        }
        defs.push(LetDefInfo {
            name: name.text,
            expr: def_body,
            level,
            dep_mask,
            emitted: false,
        });
    }
    let mut let_conjuncts = Vec::new();
    flatten_conjuncts(let_body, &mut let_conjuncts);
    for lc in let_conjuncts {
        let ctx = AnalyzeCtx::new(env, bound_names, &defs);
        if let Some((lc_level, dep_mask)) = analyze_pure_expr(lc, &ctx, &mut Vec::new(), 0)
            && lc_level < n - 1
        {
            emit_let_deps(dep_mask, lc_level, &mut defs, levels);
            levels[lc_level].push(StagedStep::Guard {
                expr: lc,
                swallow_err: true,
            });
        } else {
            remaining.push(lc);
        }
    }
    for i in 0..defs.len() {
        if !defs[i].emitted {
            let lvl = defs[i].level;
            emit_let_def(i, lvl, &mut defs, levels);
        }
    }
    true
}

fn emit_let_deps<'ast, 'src>(
    dep_mask: u64,
    target_level: usize,
    defs: &mut [LetDefInfo<'ast, 'src>],
    levels: &mut [Vec<StagedStep<'ast, 'src>>],
) {
    for i in 0..defs.len() {
        if (dep_mask & (1_u64 << i)) != 0 && !defs[i].emitted {
            let emit_level = if defs[i].level < target_level {
                defs[i].level
            } else {
                target_level
            };
            emit_let_def(i, emit_level, defs, levels);
        }
    }
}

fn emit_let_def<'ast, 'src>(
    idx: usize,
    emit_level: usize,
    defs: &mut [LetDefInfo<'ast, 'src>],
    levels: &mut [Vec<StagedStep<'ast, 'src>>],
) {
    if defs[idx].emitted {
        return;
    }
    let dep_mask = defs[idx].dep_mask;
    emit_let_deps(dep_mask, emit_level, defs, levels);
    defs[idx].emitted = true;
    levels[emit_level].push(StagedStep::Bind {
        name: defs[idx].name,
        expr: defs[idx].expr,
        swallow_err: true,
    });
}

fn flatten_conjuncts<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    match &expr.kind {
        ExprKind::Group(inner) => flatten_conjuncts(inner, out),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            flatten_conjuncts(left, out);
            flatten_conjuncts(right, out);
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => {
            for item in items {
                flatten_conjuncts(&item.operand, out);
            }
        }
        _ => out.push(expr),
    }
}

/// Returns `Some((max_bound_level, let_def_dep_mask))` if `expr` is a pure
/// unprimed expression; `None` if it may read primed variables, have side
/// effects, or use unsupported forms.
fn analyze_pure_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    if depth > 6 {
        return None;
    }
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::At => Some((0, 0)),
        ExprKind::Identifier(name) => analyze_ident(name, ctx, shadowed),
        ExprKind::GlobalRead { name, slot } => {
            analyze_global_read(name, *slot, ctx, shadowed, depth)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => analyze_call(name.text, Some(*slot), arguments, ctx, shadowed, depth),
        ExprKind::Call { name, arguments } => {
            analyze_call(name.text, None, arguments, ctx, shadowed, depth)
        }
        ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
            analyze_pure_expr(inner, ctx, shadowed, depth)
        }
        ExprKind::Prefix { operator, operand } => {
            if matches!(
                operator.kind,
                OperatorKind::Unchanged
                    | OperatorKind::Enabled
                    | OperatorKind::Always
                    | OperatorKind::Eventually
            ) {
                return None;
            }
            analyze_pure_expr(operand, ctx, shadowed, depth)
        }
        ExprKind::Postfix { operator, .. } if operator.kind == OperatorKind::Prime => None,
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind != OperatorKind::LeadsTo => {
            let a = analyze_pure_expr(left, ctx, shadowed, depth)?;
            let b = analyze_pure_expr(right, ctx, shadowed, depth)?;
            Some((a.0.max(b.0), a.1 | b.1))
        }
        _ => analyze_compound_expr(expr, ctx, shadowed, depth),
    }
}

fn analyze_ident<'src>(
    name: &'src str,
    ctx: &AnalyzeCtx<'_, '_, 'src>,
    shadowed: &[&'src str],
) -> Option<(usize, u64)> {
    if shadowed.contains(&name) {
        return Some((0, 0));
    }
    if let Some((idx, def)) = ctx
        .let_defs
        .iter()
        .enumerate()
        .rev()
        .find(|(_, d)| d.name == name)
    {
        return Some((def.level, (1_u64 << idx) | def.dep_mask));
    }
    if let Some(pos) = ctx.bound_names.iter().rposition(|&b| b == name) {
        return Some((pos, 0));
    }
    if ctx.env.constant(name).is_some() || ctx.env.variables.contains(name) {
        return Some((0, 0));
    }
    let closure = ctx.env.operator(name)?;
    closure_is_pure_unprimed(closure, ctx.env, 1).then_some((0, 0))
}

fn analyze_global_read<'src>(
    name: &'src str,
    slot: usize,
    ctx: &AnalyzeCtx<'_, '_, 'src>,
    shadowed: &[&'src str],
    depth: usize,
) -> Option<(usize, u64)> {
    if shadowed.contains(&name)
        || ctx.let_defs.iter().any(|d| d.name == name)
        || ctx.bound_names.contains(&name)
    {
        return analyze_ident(name, ctx, shadowed);
    }
    if let Some(binding) = ctx.env.global_slot(name, slot) {
        if binding.constant.is_some() || binding.pure_state_op {
            return Some((0, 0));
        }
        let closure = binding.operator.as_ref()?;
        return closure_is_pure_unprimed(closure, ctx.env, depth + 1).then_some((0, 0));
    }
    analyze_ident(name, ctx, shadowed)
}

fn analyze_call<'ast, 'src>(
    name: &'src str,
    slot: Option<usize>,
    arguments: &'ast [Expr<'src>],
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    if shadowed.contains(&name) || ctx.bound_names.contains(&name) {
        return None;
    }
    let closure = slot
        .and_then(|s| ctx.env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| ctx.env.operator(name))?;
    if !closure_is_pure_unprimed(closure, ctx.env, depth + 1) {
        return None;
    }
    analyze_expr_slice(arguments, ctx, shadowed, depth)
}

fn closure_is_pure_unprimed<'ast, 'src>(
    closure: &crate::OperatorClosure<'ast, 'src>,
    env: &Environment<'ast, 'src>,
    depth: usize,
) -> bool {
    if depth > 6 || !closure.scope.is_empty() {
        return false;
    }
    match closure.target {
        Target::Builtin(builtin) => !matches!(
            builtin,
            crate::Builtin::Print
                | crate::Builtin::PrintT
                | crate::Builtin::Assert
                | crate::Builtin::TlcGet
                | crate::Builtin::Unsupported(..)
        ),
        Target::Definition { parameters, body } => {
            let mut shadowed = Vec::with_capacity(parameters.len());
            for param in parameters.iter() {
                if let crate::Parameter::Value(name) = param {
                    shadowed.push(name);
                } else {
                    return false;
                }
            }
            let ctx = AnalyzeCtx::new(env, &[], &[]);
            analyze_pure_expr(body, &ctx, &mut shadowed, depth).is_some()
        }
        Target::Function { .. } => false,
    }
}

fn analyze_except_expr<'ast, 'src>(
    target: &'ast Expr<'src>,
    updates: &'ast [diodor_syntax::ExceptUpdate<'src>],
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    let mut acc = analyze_pure_expr(target, ctx, shadowed, depth)?;
    for u in updates {
        for sel in &u.selectors {
            if let ExceptSelector::Index { arguments, .. } = sel {
                let r = analyze_expr_slice(arguments, ctx, shadowed, depth)?;
                acc = (acc.0.max(r.0), acc.1 | r.1);
            }
        }
        let r = analyze_pure_expr(&u.value, ctx, shadowed, depth)?;
        acc = (acc.0.max(r.0), acc.1 | r.1);
    }
    Some(acc)
}

fn analyze_choose_expr<'ast, 'src>(
    binder: &'ast Binder<'src>,
    domain: &'ast Expr<'src>,
    predicate: &'ast Expr<'src>,
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    let a = analyze_pure_expr(domain, ctx, shadowed, depth)?;
    let saved = shadowed.len();
    push_binder_names(binder, shadowed);
    let b = analyze_pure_expr(predicate, ctx, shadowed, depth);
    shadowed.truncate(saved);
    let b = b?;
    Some((a.0.max(b.0), a.1 | b.1))
}

fn analyze_compound_expr<'ast, 'src>(
    expr: &'ast Expr<'src>,
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    match &expr.kind {
        ExprKind::Index { target, arguments } => {
            let a = analyze_pure_expr(target, ctx, shadowed, depth)?;
            let b = analyze_expr_slice(arguments, ctx, shadowed, depth)?;
            Some((a.0.max(b.0), a.1 | b.1))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            analyze_expr_slice(items, ctx, shadowed, depth)
        }
        ExprKind::Junction { items, .. } => {
            let mut acc = (0_usize, 0_u64);
            for item in items {
                let r = analyze_pure_expr(&item.operand, ctx, shadowed, depth)?;
                acc = (acc.0.max(r.0), acc.1 | r.1);
            }
            Some(acc)
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            let a = analyze_pure_expr(condition, ctx, shadowed, depth)?;
            let b = analyze_pure_expr(then_branch, ctx, shadowed, depth)?;
            let c = analyze_pure_expr(else_branch, ctx, shadowed, depth)?;
            Some((a.0.max(b.0).max(c.0), a.1 | b.1 | c.1))
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
            let mut acc = (0_usize, 0_u64);
            for f in fields {
                let r = analyze_pure_expr(&f.value, ctx, shadowed, depth)?;
                acc = (acc.0.max(r.0), acc.1 | r.1);
            }
            Some(acc)
        }
        ExprKind::Except { target, updates } => {
            analyze_except_expr(target, updates, ctx, shadowed, depth)
        }
        ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body,
            ..
        }
        | ExprKind::Function { bounds, body }
        | ExprKind::SetMap {
            element: body,
            bounds,
        } => analyze_bounded(bounds, body, ctx, shadowed, depth),
        ExprKind::SetFilter {
            bound, predicate, ..
        } => analyze_bounded(std::slice::from_ref(bound), predicate, ctx, shadowed, depth),
        ExprKind::Choose {
            binder,
            domain: Some(domain),
            predicate,
        } => analyze_choose_expr(binder, domain, predicate, ctx, shadowed, depth),
        _ => None,
    }
}

fn analyze_expr_slice<'ast, 'src>(
    items: &'ast [Expr<'src>],
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    let mut acc = (0_usize, 0_u64);
    for item in items {
        let r = analyze_pure_expr(item, ctx, shadowed, depth)?;
        acc = (acc.0.max(r.0), acc.1 | r.1);
    }
    Some(acc)
}

fn analyze_bounded<'ast, 'src>(
    bounds: &'ast [Bound<'src>],
    body: &'ast Expr<'src>,
    ctx: &AnalyzeCtx<'_, 'ast, 'src>,
    shadowed: &mut Vec<&'src str>,
    depth: usize,
) -> Option<(usize, u64)> {
    let mut acc = (0_usize, 0_u64);
    let saved = shadowed.len();
    for bound in bounds {
        let r = analyze_pure_expr(&bound.domain, ctx, shadowed, depth)?;
        acc = (acc.0.max(r.0), acc.1 | r.1);
    }
    for bound in bounds {
        push_binder_names(&bound.binder, shadowed);
    }
    let b = analyze_pure_expr(body, ctx, shadowed, depth);
    shadowed.truncate(saved);
    let b = b?;
    Some((acc.0.max(b.0), acc.1 | b.1))
}

fn push_binder_names<'src>(binder: &Binder<'src>, shadowed: &mut Vec<&'src str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for n in names {
                shadowed.push(n.text);
            }
        }
    }
}
