//! Fail-closed AST rewriter and specializer for sub-slot state flattening.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use diodor_eval::{Context, Environment, Evaluator, Parameter, ValueFrame};
use diodor_model::{DeclarationId, Predicate};
use diodor_syntax::{
    Binder, Bound, Expr, ExprKind, JunctionItem, LocalDefinition, LocalDefinitionKind, Name,
    Operator, OperatorKind, OperatorName, Span,
};
use diodor_values::{Enumeration, Native, SymmetryGroup, Value};

use super::super::ConfiguredProvider;
use super::plan::{FlattenPlan, MAX_SPEC_OPS};
use super::sym_prune::SymDisjunctGroup;

pub(super) const MAX_FORALL_UNROLL: usize = 16;
pub(super) const MAX_INLINE_DEPTH: usize = 12;
const CONST_EVAL_WORK_LIMIT: usize = 20_000;

/// Failure mode during a fail-closed rewrite attempt.
#[derive(Debug)]
pub(super) enum RewriteError {
    /// Logical variable `orig_slot` encountered an unsupported read or write;
    /// downgrade (2D -> 1D) or remove it and retry.
    DisqualifyVar(usize),
    /// Global budget/structural abort; fall back to unflattened search.
    Abort,
}

pub(super) type RewriteResult<T> = Result<T, RewriteError>;

/// Lexical binding tracked during rewriting.
#[derive(Clone)]
pub(super) enum LexicalEntry {
    Const(Value),
    Dynamic,
}

/// Owned rewritten ASTs and metadata borrowing synthetic names from [`FlattenPlan`].
pub(super) struct RewrittenModel<'a> {
    pub(super) next: Expr<'a>,
    pub(super) sym_groups: Option<Vec<SymDisjunctGroup<'a>>>,
    pub(super) invariants: Vec<(Cow<'a, str>, DeclarationId, Expr<'a>)>,
    pub(super) constraints: Vec<(Cow<'a, str>, DeclarationId, Expr<'a>)>,
    pub(super) global_ops: Vec<(usize, &'a str, Vec<Parameter<'a>>, Expr<'a>)>,
    pub(super) const_slots: Vec<Value>,
    pub(super) action_names: diodor_values::FastHashMap<&'a str, Arc<str>>,
    pub(super) action_modules: diodor_values::FastHashMap<&'a str, Arc<str>>,
}

/// Stateful fail-closed AST rewriter for one candidate [`FlattenPlan`].
pub(super) struct Rewriter<'a, 'm, 'p> {
    pub(super) orig_env: &'m Environment<'m, 'p>,
    pub(super) native: Native<'m>,
    pub(super) plan: &'a FlattenPlan,
    pub(super) sym_group: Option<&'a SymmetryGroup>,
    pub(super) next_span: Span,
    pub(super) orig_action_names: &'a diodor_values::FastHashMap<&'m str, Arc<str>>,
    pub(super) orig_action_modules: &'a diodor_values::FastHashMap<&'m str, Arc<str>>,
    pub(super) num_orig_decls: usize,
    pub(super) locals: Vec<(&'p str, LexicalEntry)>,
    pub(super) const_slots: Vec<Value>,
    pub(super) global_ops: Vec<(usize, &'a str, Vec<Parameter<'a>>, Expr<'a>)>,
    pub(super) queued_globals: HashSet<usize>,
    pub(super) global_worklist: VecDeque<(usize, &'p str)>,
    pub(super) spec_count: usize,
    pub(super) temp_key_depth: usize,
    pub(super) inline_depth: usize,
    pub(super) action_names: diodor_values::FastHashMap<&'a str, Arc<str>>,
    pub(super) action_modules: diodor_values::FastHashMap<&'a str, Arc<str>>,
    pub(super) const_slot_cache: HashMap<usize, usize>,
}

/// Attempt a fail-closed rewrite of `Next`, `INVARIANTS`, `CONSTRAINT`, and all
/// reachable global operators against `plan`.
pub(super) fn rewrite_model<'a, 'm, 'c, 'p, 'ast, 'src>(
    provider: &'a ConfiguredProvider<'m, 'c, 'p, 'ast, 'src>,
    plan: &'a FlattenPlan,
    sym_group: Option<&'a SymmetryGroup>,
) -> RewriteResult<RewrittenModel<'a>>
where
    'm: 'a,
    'p: 'a,
{
    let model = provider.model;
    let orig_env = model.environment();
    let num_orig_decls = model.executable().program().declarations().len();
    let mut rw = Rewriter {
        orig_env,
        native: provider.native,
        plan,
        sym_group,
        next_span: provider.next.span,
        orig_action_names: &provider.action_names,
        orig_action_modules: &provider.action_modules,
        num_orig_decls,
        locals: Vec::new(),
        const_slots: orig_env.const_slots().to_vec(),
        global_ops: Vec::new(),
        queued_globals: HashSet::new(),
        global_worklist: VecDeque::new(),
        spec_count: 0,
        temp_key_depth: 0,
        inline_depth: 0,
        action_names: provider
            .action_names
            .iter()
            .map(|(&k, v)| (k, Arc::clone(v)))
            .collect(),
        action_modules: provider
            .action_modules
            .iter()
            .map(|(&k, v)| (k, Arc::clone(v)))
            .collect(),
        const_slot_cache: HashMap::new(),
    };
    let (next, sym_groups) = if sym_group.is_some() {
        let (n, groups) = rw.rewrite_next_top_sym(provider.next.as_ref())?;
        (n, groups)
    } else {
        (rw.rewrite_next_top(provider.next.as_ref())?, None)
    };
    let invariants = rw.rewrite_predicates(&model.invariants)?;
    let constraints = rw.rewrite_predicates(&model.constraints)?;
    rw.drain_global_worklist()?;
    verify_rewritten_model(&next, &invariants, &constraints, &rw.global_ops, plan)?;
    Ok(RewrittenModel {
        next,
        sym_groups,
        invariants,
        constraints,
        global_ops: rw.global_ops,
        const_slots: rw.const_slots,
        action_names: rw.action_names,
        action_modules: rw.action_modules,
    })
}

impl<'a, 'm, 'p> Rewriter<'a, 'm, 'p>
where
    'm: 'a,
    'p: 'a,
{
    fn rewrite_predicates(
        &mut self,
        selections: &'m [diodor_model::Selection<'m, 'p>],
    ) -> RewriteResult<Vec<(Cow<'a, str>, DeclarationId, Expr<'a>)>> {
        let mut out = Vec::with_capacity(selections.len());
        for sel in selections {
            let name = Cow::Borrowed(sel.configured_name.value.as_str());
            match &sel.predicate {
                Predicate::Expression(term) => {
                    if !term.captures.is_empty() {
                        return Err(RewriteError::Abort);
                    }
                    let rewritten = self.rewrite_predicate_top(term.expression)?;
                    out.push((name, term.owner, rewritten));
                }
                Predicate::Literal(val) => {
                    let Some(b) = val.as_bool() else {
                        return Err(RewriteError::Abort);
                    };
                    let expr = Expr {
                        kind: ExprKind::Boolean(b),
                        span: self.next_span,
                    };
                    out.push((name, sel.declaration, expr));
                }
            }
        }
        Ok(out)
    }

    fn rewrite_predicate_top(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        let stripped = strip_groups(expr);
        if let ExprKind::GlobalRead { name, slot } = &stripped.kind
            && self.lookup_local(name).is_none()
            && let Some((params, body)) = self.orig_env.resolved_definition(name, Some(*slot))
            && params.is_empty()
        {
            return self.rewrite_expr(body);
        }
        self.rewrite_expr(expr)
    }

    fn drain_global_worklist(&mut self) -> RewriteResult<()> {
        const MAX_GLOBAL_WORKLIST_STEPS: usize = 65_536;
        let mut steps = 0_usize;
        while let Some((slot, name)) = self.global_worklist.pop_front() {
            if steps >= MAX_GLOBAL_WORKLIST_STEPS {
                return Err(RewriteError::Abort);
            }
            steps += 1;
            let Some((params, body)) = self.orig_env.resolved_definition(name, Some(slot)) else {
                if self.orig_env.is_constant_or_builtin(name, Some(slot)) {
                    continue;
                }
                return Err(RewriteError::Abort);
            };
            let mark = self.locals.len();
            let mut param_vec = Vec::with_capacity(params.len());
            for &param in params {
                let pname = match param {
                    Parameter::Value(n) | Parameter::Operator { name: n, .. } => n,
                };
                self.locals.push((pname, LexicalEntry::Dynamic));
                param_vec.push(param);
            }
            let rewritten_body = self.rewrite_expr(body);
            self.locals.truncate(mark);
            let rewritten_body = rewritten_body?;
            self.global_ops
                .push((slot, name, param_vec, rewritten_body));
        }
        debug_assert!(
            self.global_worklist.is_empty(),
            "drain_global_worklist must empty global_worklist"
        );
        Ok(())
    }

    pub(super) fn queue_global(&mut self, slot: usize, name: &'p str) {
        if self.queued_globals.insert(slot) {
            self.global_worklist.push_back((slot, name));
        }
    }

    pub(super) fn lookup_local(&self, name: &str) -> Option<&LexicalEntry> {
        self.locals
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|(_, entry)| entry)
    }

    pub(super) fn resolve_orig_var(&self, name: &str, hint: Option<usize>) -> Option<usize> {
        if self.lookup_local(name).is_some() {
            return None;
        }
        if let Some(slot) = hint
            && self.plan.orig_var_names.get(slot).map(String::as_str) == Some(name)
        {
            return Some(slot);
        }
        self.plan.orig_slot_by_name(name)
    }

    pub(super) fn phys_state_read(&self, phys_slot: usize, span: Span) -> Expr<'a> {
        Expr {
            kind: ExprKind::StateRead {
                name: self.plan.phys_name(phys_slot),
                slot: phys_slot,
            },
            span,
        }
    }

    pub(super) fn push_const_slot(&mut self, val: Value) -> usize {
        if let Some(addr) = val.arc_ptr_addr()
            && let Some(&slot) = self.const_slot_cache.get(&addr)
            && self.const_slots[slot].same_representation(&val)
        {
            return slot;
        }
        for (idx, existing) in self.const_slots.iter().enumerate() {
            if existing.same_representation(&val) {
                if let Some(addr) = val.arc_ptr_addr() {
                    self.const_slot_cache.insert(addr, idx);
                }
                return idx;
            }
        }
        let slot = self.const_slots.len();
        if let Some(addr) = val.arc_ptr_addr() {
            self.const_slot_cache.insert(addr, slot);
        }
        self.const_slots.push(val);
        slot
    }

    pub(super) fn expr_from_value(&mut self, val: &Value, span: Span) -> Expr<'a> {
        if let Some(b) = val.as_bool() {
            return Expr {
                kind: ExprKind::Boolean(b),
                span,
            };
        }
        if let Some(n) = val.as_int() {
            return Expr {
                kind: ExprKind::Int(n),
                span,
            };
        }
        if let Some(s) = val.as_str() {
            return Expr {
                kind: ExprKind::String(Arc::from(s)),
                span,
            };
        }
        let slot = self.push_const_slot(val.clone());
        Expr {
            kind: ExprKind::ConstSlot { slot, cost: 0 },
            span,
        }
    }

    pub(super) fn alloc_spec_op(
        &mut self,
        orig_name: &str,
        body: Expr<'a>,
    ) -> RewriteResult<(usize, &'a str)> {
        if self.spec_count >= MAX_SPEC_OPS {
            return Err(RewriteError::Abort);
        }
        let idx = self.spec_count;
        self.spec_count += 1;
        let spec_name = self.plan.spec_names[idx].as_str();
        let slot = self.num_orig_decls + idx;
        if let Some(act_name) = self.orig_action_names.get(orig_name) {
            self.action_names.insert(spec_name, Arc::clone(act_name));
        } else {
            self.action_names.insert(spec_name, Arc::from(orig_name));
        }
        if let Some(act_mod) = self.orig_action_modules.get(orig_name) {
            self.action_modules.insert(spec_name, Arc::clone(act_mod));
        }
        self.global_ops.push((slot, spec_name, Vec::new(), body));
        Ok((slot, spec_name))
    }

    /// Evaluate an original expression statically using only active `Const`
    /// local bindings and `orig_env` (zero state reads, zero effects).
    pub(super) fn eval_const_orig(&self, expr: &'m Expr<'p>) -> Option<Value> {
        if !self.expr_avoids_dynamic_and_state(expr) {
            return None;
        }
        let const_bindings = self.active_const_bindings();
        let empty = ValueFrame::new();
        let ctx = Context::new(self.orig_env, &empty);
        let mut evaluator = Evaluator::new(self.native).with_work_limit(CONST_EVAL_WORK_LIMIT);
        let val = evaluator
            .evaluate_with_bindings(expr, ctx, &const_bindings)
            .ok()?;
        if !evaluator.take_effects().is_empty() {
            return None;
        }
        Some(val)
    }

    /// Evaluate a static constant set expression into its binding-order elements.
    pub(super) fn eval_const_domain(
        &self,
        expr: &'m Expr<'p>,
        max_len: usize,
    ) -> Option<Vec<Value>> {
        let set_val = self.eval_const_orig(expr)?;
        let elems = self
            .native
            .enumerate(&set_val, Enumeration::Bindings)
            .ok()?;
        let mut out = Vec::new();
        for elem in elems {
            if out.len() >= max_len {
                return None;
            }
            out.push(elem);
        }
        Some(out)
    }

    fn active_const_bindings(&self) -> Vec<(&'p str, Value)> {
        let mut seen = HashSet::new();
        let mut bindings = Vec::new();
        for (name, entry) in self.locals.iter().rev() {
            if seen.insert(*name)
                && let LexicalEntry::Const(val) = entry
            {
                bindings.push((*name, val.clone()));
            }
        }
        bindings.reverse();
        bindings
    }

    fn expr_avoids_dynamic_and_state(&self, expr: &Expr<'_>) -> bool {
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. } => true,
            ExprKind::StateRead { name, .. } => {
                matches!(self.lookup_local(name), Some(LexicalEntry::Const(_)))
            }
            ExprKind::Identifier(name) => match self.lookup_local(name) {
                Some(LexicalEntry::Const(_)) => true,
                Some(LexicalEntry::Dynamic) => false,
                None => self.plan.orig_slot_by_name(name).is_none(),
            },
            ExprKind::GlobalRead { name, .. } => {
                !matches!(self.lookup_local(name), Some(LexicalEntry::Dynamic))
            }
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => {
                !matches!(self.lookup_local(name.text), Some(LexicalEntry::Dynamic))
                    && arguments
                        .iter()
                        .all(|a| self.expr_avoids_dynamic_and_state(a))
            }
            ExprKind::Group(inner) | ExprKind::Field { target: inner, .. } => {
                self.expr_avoids_dynamic_and_state(inner)
            }
            _ => self.expr_avoids_dynamic_compound(expr),
        }
    }

    fn expr_avoids_dynamic_compound(&self, expr: &Expr<'_>) -> bool {
        match &expr.kind {
            ExprKind::Prefix { operator, operand } => {
                !matches!(
                    operator.kind,
                    OperatorKind::Unchanged
                        | OperatorKind::Enabled
                        | OperatorKind::Always
                        | OperatorKind::Eventually
                ) && self.expr_avoids_dynamic_and_state(operand)
            }
            ExprKind::Postfix { operator, operand } => {
                operator.kind != OperatorKind::Prime && self.expr_avoids_dynamic_and_state(operand)
            }
            ExprKind::Binary { left, right, .. } => {
                self.expr_avoids_dynamic_and_state(left)
                    && self.expr_avoids_dynamic_and_state(right)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => {
                items.iter().all(|e| self.expr_avoids_dynamic_and_state(e))
            }
            ExprKind::Index { target, arguments } => {
                self.expr_avoids_dynamic_and_state(target)
                    && arguments
                        .iter()
                        .all(|a| self.expr_avoids_dynamic_and_state(a))
            }
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .all(|f| self.expr_avoids_dynamic_and_state(&f.value)),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_avoids_dynamic_and_state(condition)
                    && self.expr_avoids_dynamic_and_state(then_branch)
                    && self.expr_avoids_dynamic_and_state(else_branch)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .all(|i| self.expr_avoids_dynamic_and_state(&i.operand)),
            _ => false,
        }
    }

    pub(super) fn push_binder_dynamic(&mut self, binder: &Binder<'p>) {
        match binder {
            Binder::Names(names) | Binder::Tuple { names, .. } => {
                for n in names {
                    self.locals.push((n.text, LexicalEntry::Dynamic));
                }
            }
        }
    }

    pub(super) fn expr_mentions_flattened(&self, expr: &Expr<'p>, depth: usize) -> bool {
        if depth > 10 {
            return true;
        }
        match &expr.kind {
            ExprKind::StateRead { name, slot } => self
                .resolve_orig_var(name, Some(*slot))
                .is_some_and(|s| self.plan.orig_to_phys[s].is_flattened()),
            ExprKind::Identifier(name) => self
                .resolve_orig_var(name, None)
                .is_some_and(|s| self.plan.orig_to_phys[s].is_flattened()),
            ExprKind::GlobalRead { name, slot } => {
                self.lookup_local(name).is_none()
                    && self
                        .orig_env
                        .resolved_definition(name, Some(*slot))
                        .is_some_and(|(_, body)| self.expr_mentions_flattened(body, depth + 1))
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                arguments
                    .iter()
                    .any(|a| self.expr_mentions_flattened(a, depth + 1))
                    || (self.lookup_local(name.text).is_none()
                        && self
                            .orig_env
                            .resolved_definition(name.text, Some(*slot))
                            .is_some_and(|(_, body)| self.expr_mentions_flattened(body, depth + 1)))
            }
            ExprKind::Call { arguments, .. } => arguments
                .iter()
                .any(|a| self.expr_mentions_flattened(a, depth + 1)),
            ExprKind::Group(inner)
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. }
            | ExprKind::Field { target: inner, .. } => {
                self.expr_mentions_flattened(inner, depth + 1)
            }
            _ => self.expr_mentions_flattened_compound(expr, depth),
        }
    }

    fn expr_mentions_flattened_compound(&self, expr: &Expr<'p>, depth: usize) -> bool {
        match &expr.kind {
            ExprKind::Binary { left, right, .. } => {
                self.expr_mentions_flattened(left, depth + 1)
                    || self.expr_mentions_flattened(right, depth + 1)
            }
            ExprKind::Junction { items, .. } => items
                .iter()
                .any(|i| self.expr_mentions_flattened(&i.operand, depth + 1)),
            ExprKind::Index { target, arguments } => {
                self.expr_mentions_flattened(target, depth + 1)
                    || arguments
                        .iter()
                        .any(|a| self.expr_mentions_flattened(a, depth + 1))
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.expr_mentions_flattened(condition, depth + 1)
                    || self.expr_mentions_flattened(then_branch, depth + 1)
                    || self.expr_mentions_flattened(else_branch, depth + 1)
            }
            ExprKind::Tuple(items)
            | ExprKind::Set(items)
            | ExprKind::CartesianProduct { factors: items, .. } => items
                .iter()
                .any(|e| self.expr_mentions_flattened(e, depth + 1)),
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
                .iter()
                .any(|f| self.expr_mentions_flattened(&f.value, depth + 1)),
            ExprKind::Quantifier { body, .. } | ExprKind::Function { body, .. } => {
                self.expr_mentions_flattened(body, depth + 1)
            }
            ExprKind::Let { definitions, body } => {
                definitions.iter().any(|d| match &d.kind {
                    LocalDefinitionKind::Operator { body: b, .. }
                    | LocalDefinitionKind::Function { body: b, .. } => {
                        self.expr_mentions_flattened(b, depth + 1)
                    }
                    _ => false,
                }) || self.expr_mentions_flattened(body, depth + 1)
            }
            _ => false,
        }
    }
}

pub(super) fn strip_groups<'a, 'src>(mut expr: &'a Expr<'src>) -> &'a Expr<'src> {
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

pub(super) fn make_and_junction(items: Vec<Expr<'_>>, span: Span) -> Expr<'_> {
    let mut filtered = Vec::with_capacity(items.len());
    for item in items {
        match item.kind {
            ExprKind::Boolean(true) => {}
            ExprKind::Boolean(false) if filtered.is_empty() => {
                return Expr {
                    kind: ExprKind::Boolean(false),
                    span,
                };
            }
            _ => filtered.push(item),
        }
    }
    match filtered.len() {
        0 => Expr {
            kind: ExprKind::Boolean(true),
            span,
        },
        1 => filtered.pop().unwrap_or(Expr {
            kind: ExprKind::Boolean(true),
            span,
        }),
        _ => Expr {
            kind: ExprKind::Junction {
                kind: OperatorKind::And,
                items: filtered
                    .into_iter()
                    .map(|operand| JunctionItem {
                        marker: Operator {
                            kind: OperatorKind::And,
                            text: "/\\",
                            span: operand.span,
                        },
                        operand,
                    })
                    .collect(),
            },
            span,
        },
    }
}

pub(super) fn make_or_junction(items: Vec<Expr<'_>>, span: Span) -> Expr<'_> {
    let mut filtered = Vec::with_capacity(items.len());
    for item in items {
        if matches!(item.kind, ExprKind::Boolean(false)) {
            continue;
        }
        filtered.push(item);
    }
    match filtered.len() {
        0 => Expr {
            kind: ExprKind::Boolean(false),
            span,
        },
        1 => filtered.pop().unwrap_or(Expr {
            kind: ExprKind::Boolean(false),
            span,
        }),
        _ => Expr {
            kind: ExprKind::Junction {
                kind: OperatorKind::Or,
                items: filtered
                    .into_iter()
                    .map(|operand| JunctionItem {
                        marker: Operator {
                            kind: OperatorKind::Or,
                            text: "\\/",
                            span: operand.span,
                        },
                        operand,
                    })
                    .collect(),
            },
            span,
        },
    }
}

pub(super) fn make_eq<'a>(left: Expr<'a>, right: Expr<'a>, span: Span) -> Expr<'a> {
    Expr {
        kind: ExprKind::Binary {
            left: Box::new(left),
            operator: Operator {
                kind: OperatorKind::Equal,
                text: "=",
                span,
            },
            right: Box::new(right),
        },
        span,
    }
}

pub(super) fn make_prime(operand: Expr<'_>, span: Span) -> Expr<'_> {
    Expr {
        kind: ExprKind::Postfix {
            operator: Operator {
                kind: OperatorKind::Prime,
                text: "'",
                span,
            },
            operand: Box::new(operand),
        },
        span,
    }
}

pub(super) fn make_unchanged(operand: Expr<'_>, span: Span) -> Expr<'_> {
    Expr {
        kind: ExprKind::Prefix {
            operator: Operator {
                kind: OperatorKind::Unchanged,
                text: "UNCHANGED",
                span,
            },
            operand: Box::new(operand),
        },
        span,
    }
}

pub(super) fn make_let_single<'a>(
    name: &'a str,
    rhs: Expr<'a>,
    body: Expr<'a>,
    span: Span,
) -> Expr<'a> {
    let def = LocalDefinition {
        kind: LocalDefinitionKind::Operator {
            name: OperatorName::Named(Name { text: name, span }),
            parameters: Vec::new(),
            local: false,
            body: rhs,
        },
        span,
    };
    Expr {
        kind: ExprKind::Let {
            definitions: vec![def],
            body: Box::new(body),
        },
        span,
    }
}

pub(super) fn is_pure_no_effects(
    expr: &Expr<'_>,
    orig_env: &Environment<'_, '_>,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    let sub = |e| is_pure_no_effects(e, orig_env, depth + 1);
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::Identifier(_) => true,
        ExprKind::GlobalRead { name, slot } => {
            orig_env.constant(name).is_some()
                || orig_env.is_pure_builtin(name)
                || orig_env
                    .resolved_definition(name, Some(*slot))
                    .is_some_and(|(params, body)| params.is_empty() && sub(body))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => {
            arguments.iter().all(sub)
                && (orig_env.is_pure_builtin(name.text)
                    || orig_env
                        .resolved_definition(name.text, Some(*slot))
                        .is_some_and(|(_, body)| sub(body)))
        }
        ExprKind::Call { name, arguments } => {
            orig_env.is_pure_builtin(name.text) && arguments.iter().all(sub)
        }
        ExprKind::Group(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::Prefix { operand: inner, .. } => sub(inner),
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => sub(left) && sub(right),
        ExprKind::Tuple(items)
        | ExprKind::Set(items)
        | ExprKind::CartesianProduct { factors: items, .. } => items.iter().all(sub),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
            fields.iter().all(|f| sub(&f.value))
        }
        _ => false,
    }
}

/// Final belt-and-suspenders verification: no rewritten expression may retain
/// any `StateRead` whose slot or name does not belong to `plan.phys_names`.
fn verify_rewritten_model(
    next: &Expr<'_>,
    invariants: &[(Cow<'_, str>, DeclarationId, Expr<'_>)],
    constraints: &[(Cow<'_, str>, DeclarationId, Expr<'_>)],
    global_ops: &[(usize, &str, Vec<Parameter<'_>>, Expr<'_>)],
    plan: &FlattenPlan,
) -> RewriteResult<()> {
    let mut flattened_names = HashSet::new();
    for (orig_slot, mapping) in plan.orig_to_phys.iter().enumerate() {
        if mapping.is_flattened() {
            flattened_names.insert(plan.orig_var_names[orig_slot].as_str());
        }
    }
    let check = |e: &Expr<'_>| {
        if verify_expr_slots(e, plan, &flattened_names) {
            Ok(())
        } else {
            Err(RewriteError::Abort)
        }
    };
    check(next)?;
    for (_, _, expr) in invariants {
        check(expr)?;
    }
    for (_, _, expr) in constraints {
        check(expr)?;
    }
    for (_, _, _, body) in global_ops {
        check(body)?;
    }
    Ok(())
}

fn verify_expr_slots(expr: &Expr<'_>, plan: &FlattenPlan, flattened_names: &HashSet<&str>) -> bool {
    match &expr.kind {
        ExprKind::StateRead { name, slot } => {
            !flattened_names.contains(name)
                && plan.phys_names.get(*slot).map(String::as_str) == Some(*name)
        }
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. }
        | ExprKind::Lambda { body: inner, .. } => verify_expr_slots(inner, plan, flattened_names),
        ExprKind::Binary { left, right, .. }
        | ExprKind::FunctionSet {
            domain: left,
            range: right,
        } => {
            verify_expr_slots(left, plan, flattened_names)
                && verify_expr_slots(right, plan, flattened_names)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|i| verify_expr_slots(&i.operand, plan, flattened_names)),
        ExprKind::Tuple(items)
        | ExprKind::Set(items)
        | ExprKind::CartesianProduct { factors: items, .. }
        | ExprKind::Call {
            arguments: items, ..
        }
        | ExprKind::GlobalCall {
            arguments: items, ..
        } => items
            .iter()
            .all(|e| verify_expr_slots(e, plan, flattened_names)),
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => fields
            .iter()
            .all(|f| verify_expr_slots(&f.value, plan, flattened_names)),
        ExprKind::Index { target, arguments } => {
            verify_expr_slots(target, plan, flattened_names)
                && arguments
                    .iter()
                    .all(|a| verify_expr_slots(a, plan, flattened_names))
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            verify_expr_slots(condition, plan, flattened_names)
                && verify_expr_slots(then_branch, plan, flattened_names)
                && verify_expr_slots(else_branch, plan, flattened_names)
        }
        _ => verify_expr_slots_scoped(expr, plan, flattened_names),
    }
}

fn verify_expr_slots_scoped(
    expr: &Expr<'_>,
    plan: &FlattenPlan,
    flattened_names: &HashSet<&str>,
) -> bool {
    let ok = |e| verify_expr_slots(e, plan, flattened_names);
    let b_ok = |bs| verify_bounds(bs, plan, flattened_names);
    match &expr.kind {
        ExprKind::Case { arms, other } => {
            arms.iter().all(|a| ok(&a.condition) && ok(&a.value)) && other.as_deref().is_none_or(ok)
        }
        ExprKind::Except { target, updates } => {
            ok(target)
                && updates.iter().all(|u| {
                    u.selectors.iter().all(|s| match s {
                        diodor_syntax::ExceptSelector::Field { .. } => true,
                        diodor_syntax::ExceptSelector::Index { arguments, .. } => {
                            arguments.iter().all(ok)
                        }
                    }) && ok(&u.value)
                })
        }
        ExprKind::Quantifier { bindings, body, .. } => {
            let bounds_ok = match bindings {
                diodor_syntax::QuantifierBindings::Bounded(bounds) => b_ok(bounds),
                diodor_syntax::QuantifierBindings::Unbounded(_) => true,
            };
            bounds_ok && ok(body)
        }
        ExprKind::Function { bounds, body }
        | ExprKind::SetMap {
            bounds,
            element: body,
        } => b_ok(bounds) && ok(body),
        ExprKind::SetFilter { bound, predicate } => ok(&bound.domain) && ok(predicate),
        ExprKind::Choose {
            domain, predicate, ..
        } => domain.as_deref().is_none_or(ok) && ok(predicate),
        ExprKind::Let { definitions, body } => {
            definitions.iter().all(|d| match &d.kind {
                LocalDefinitionKind::Operator { body: b, .. } => ok(b),
                LocalDefinitionKind::Function {
                    bounds, body: b, ..
                } => b_ok(bounds) && ok(b),
                _ => true,
            }) && ok(body)
        }
        _ => true,
    }
}

fn verify_bounds(
    bounds: &[Bound<'_>],
    plan: &FlattenPlan,
    flattened_names: &HashSet<&str>,
) -> bool {
    bounds
        .iter()
        .all(|b| verify_expr_slots(&b.domain, plan, flattened_names))
}
