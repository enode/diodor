//! Next-state relation rewriting, constant-parameter action specialization,
//! and point-update / comprehension flattening for `v' = ...` and `UNCHANGED`.

use std::collections::HashSet;

use diodor_syntax::{
    Binder, Bound, CaseArm, ExceptSelector, ExceptUpdate, Expr, ExprKind, OperatorKind,
    QuantifierBindings, QuantifierKind, Span,
};
use diodor_values::Value;

use super::plan::{DomainSpec, OrigVarMapping};
use super::rewrite::{
    LexicalEntry, MAX_INLINE_DEPTH, RewriteError, RewriteResult, Rewriter, make_and_junction,
    make_eq, make_let_single, make_or_junction, make_prime, make_unchanged, strip_groups,
};
use super::sym_prune::{SymDisjunctGroup, expr_is_sym_equivariant};

const MAX_NEXT_EXISTS_UNROLL: usize = 64;

fn prepend_unchanged<'a>(prefix_unchanged: &[Expr<'a>], expr: Expr<'a>, span: Span) -> Expr<'a> {
    if prefix_unchanged.is_empty() {
        return expr;
    }
    let mut parts = prefix_unchanged.to_vec();
    parts.push(expr);
    make_and_junction(parts, span)
}

/// Tracks flattened variable assignments & `UNCHANGED` within a single conjunction branch
/// so conflicts (`UNCHANGED v /\ v' = ...` or double writes to `v'`) fail closed.
#[derive(Clone, Default)]
struct BranchWrites {
    assigned_flat: HashSet<usize>,
    unchanged_flat: HashSet<usize>,
}

impl BranchWrites {
    fn mark_assigned(&mut self, orig_slot: usize) -> RewriteResult<()> {
        if self.unchanged_flat.contains(&orig_slot) || !self.assigned_flat.insert(orig_slot) {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        }
        Ok(())
    }

    fn mark_unchanged(&mut self, orig_slot: usize) -> RewriteResult<()> {
        if self.assigned_flat.contains(&orig_slot) {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        }
        self.unchanged_flat.insert(orig_slot);
        Ok(())
    }
}

#[derive(Clone)]
enum SlotExpr<'a> {
    Unchanged,
    Assigned(Expr<'a>),
}

impl<'a, 'm, 'p> Rewriter<'a, 'm, 'p>
where
    'm: 'a,
    'p: 'a,
{
    pub(super) fn rewrite_next_top(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        let mut branch = BranchWrites::default();
        self.rewrite_next_node(expr, &mut branch, true)
    }

    pub(super) fn rewrite_next_top_sym(
        &mut self,
        expr: &'m Expr<'p>,
    ) -> RewriteResult<(Expr<'a>, Option<Vec<SymDisjunctGroup<'a>>>)> {
        let mut groups = Vec::new();
        self.collect_sym_top_disjuncts(expr, None, &mut groups)?;
        let mut all_disjuncts = Vec::new();
        let mut has_family = false;
        for g in &groups {
            match g {
                SymDisjunctGroup::Single(e) => all_disjuncts.push(e.clone()),
                SymDisjunctGroup::Family { members, .. } => {
                    has_family = true;
                    all_disjuncts.extend(members.iter().cloned());
                }
            }
        }
        let next = make_or_junction(all_disjuncts, expr.span);
        Ok((next, has_family.then_some(groups)))
    }

    fn wrap_spec_if_named(
        &mut self,
        op_name: Option<&'p str>,
        expr: Expr<'a>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let Some(name) = op_name else {
            return Ok(expr);
        };
        if matches!(
            expr.kind,
            ExprKind::Boolean(false) | ExprKind::GlobalRead { .. }
        ) {
            return Ok(expr);
        }
        let (spec_slot, spec_name) = self.alloc_spec_op(name, expr)?;
        Ok(Expr {
            kind: ExprKind::GlobalRead {
                name: spec_name,
                slot: spec_slot,
            },
            span,
        })
    }

    fn collect_sym_named_op(
        &mut self,
        expr: &'m Expr<'p>,
        (name, slot): (&'p str, Option<usize>),
        op_name: Option<&'p str>,
        out: &mut Vec<SymDisjunctGroup<'a>>,
    ) -> RewriteResult<()> {
        if let Some((params, body)) = self.orig_env.resolved_definition(name, slot)
            && params.is_empty()
        {
            self.inline_depth += 1;
            let res = self.collect_sym_top_disjuncts(body, Some(op_name.unwrap_or(name)), out);
            self.inline_depth -= 1;
            return res;
        }
        let rw = self.rewrite_next_node(expr, &mut BranchWrites::default(), true)?;
        out.push(SymDisjunctGroup::Single(
            self.wrap_spec_if_named(op_name, rw, expr.span)?,
        ));
        Ok(())
    }

    fn collect_sym_top_disjuncts(
        &mut self,
        expr: &'m Expr<'p>,
        op_name: Option<&'p str>,
        out: &mut Vec<SymDisjunctGroup<'a>>,
    ) -> RewriteResult<()> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Group(inner) => self.collect_sym_top_disjuncts(inner, op_name, out),
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Or => {
                self.collect_sym_top_disjuncts(left, op_name, out)?;
                self.collect_sym_top_disjuncts(right, op_name, out)
            }
            ExprKind::Junction {
                kind: OperatorKind::Or,
                items,
            } => {
                for item in items {
                    self.collect_sym_top_disjuncts(&item.operand, op_name, out)?;
                }
                Ok(())
            }
            ExprKind::GlobalRead { name, slot }
                if self.lookup_local(name).is_none() && self.inline_depth < MAX_INLINE_DEPTH =>
            {
                self.collect_sym_named_op(expr, (name, Some(*slot)), op_name, out)
            }
            ExprKind::Identifier(name)
                if self.lookup_local(name).is_none() && self.inline_depth < MAX_INLINE_DEPTH =>
            {
                self.collect_sym_named_op(expr, (name, None), op_name, out)
            }
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.collect_sym_exists_disjunct(
                (bounds, body),
                &[],
                &BranchWrites::default(),
                op_name,
                span,
                out,
            ),
            ExprKind::Binary { operator, .. } if operator.kind == OperatorKind::And => {
                self.collect_sym_and_disjunct(expr, op_name, out)
            }
            ExprKind::Junction {
                kind: OperatorKind::And,
                ..
            } => self.collect_sym_and_disjunct(expr, op_name, out),
            _ => {
                let rw = self.rewrite_next_node(expr, &mut BranchWrites::default(), true)?;
                out.push(SymDisjunctGroup::Single(
                    self.wrap_spec_if_named(op_name, rw, span)?,
                ));
                Ok(())
            }
        }
    }

    fn flatten_orig_and(&self, expr: &'m Expr<'p>, out: &mut Vec<&'m Expr<'p>>, depth: usize) {
        if depth > 8 {
            out.push(expr);
            return;
        }
        match &strip_groups(expr).kind {
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                self.flatten_orig_and(left, out, depth + 1);
                self.flatten_orig_and(right, out, depth + 1);
            }
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                for item in items {
                    self.flatten_orig_and(&item.operand, out, depth + 1);
                }
            }
            ExprKind::GlobalRead { name, slot } if self.lookup_local(name).is_none() => {
                if let Some((params, body)) = self.orig_env.resolved_definition(name, Some(*slot))
                    && params.is_empty()
                {
                    self.flatten_orig_and(body, out, depth + 1);
                    return;
                }
                out.push(expr);
            }
            ExprKind::Identifier(name) if self.lookup_local(name).is_none() => {
                if let Some((params, body)) = self.orig_env.resolved_definition(name, None)
                    && params.is_empty()
                {
                    self.flatten_orig_and(body, out, depth + 1);
                    return;
                }
                out.push(expr);
            }
            _ => out.push(expr),
        }
    }

    fn collect_sym_and_disjunct(
        &mut self,
        expr: &'m Expr<'p>,
        op_name: Option<&'p str>,
        out: &mut Vec<SymDisjunctGroup<'a>>,
    ) -> RewriteResult<()> {
        let mut items = Vec::new();
        self.flatten_orig_and(expr, &mut items, 0);
        let mut exists_idx: Option<usize> = None;
        for (i, item) in items.iter().enumerate() {
            match &strip_groups(item).kind {
                ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::Unchanged => {}
                ExprKind::Quantifier {
                    kind: QuantifierKind::Exists,
                    bindings: QuantifierBindings::Bounded(_),
                    ..
                } if exists_idx.is_none() => {
                    exists_idx = Some(i);
                }
                _ => {
                    let rw = self.rewrite_next_node(expr, &mut BranchWrites::default(), false)?;
                    out.push(SymDisjunctGroup::Single(
                        self.wrap_spec_if_named(op_name, rw, expr.span)?,
                    ));
                    return Ok(());
                }
            }
        }
        let Some(e_idx) = exists_idx else {
            let rw = self.rewrite_next_node(expr, &mut BranchWrites::default(), false)?;
            out.push(SymDisjunctGroup::Single(
                self.wrap_spec_if_named(op_name, rw, expr.span)?,
            ));
            return Ok(());
        };
        let mut base_branch = BranchWrites::default();
        let mut unchanged_rw = Vec::with_capacity(items.len().saturating_sub(1));
        for (i, item) in items.iter().enumerate() {
            if i == e_idx {
                continue;
            }
            unchanged_rw.push(self.rewrite_next_node(item, &mut base_branch, false)?);
        }
        if let ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } = &strip_groups(items[e_idx]).kind
        {
            return self.collect_sym_exists_disjunct(
                (bounds, body),
                &unchanged_rw,
                &base_branch,
                op_name,
                expr.span,
                out,
            );
        }
        let rw = self.rewrite_next_node(expr, &mut BranchWrites::default(), false)?;
        out.push(SymDisjunctGroup::Single(
            self.wrap_spec_if_named(op_name, rw, expr.span)?,
        ));
        Ok(())
    }

    fn exists_family_is_equivariant(
        &self,
        static_prefix: &'m [Bound<'p>],
        remaining: &'m [Bound<'p>],
        body: &'m Expr<'p>,
    ) -> bool {
        let Some(group) = self.sym_group else {
            return false;
        };
        let mut bound_names: Vec<&str> = Vec::new();
        for b in static_prefix {
            match &b.binder {
                Binder::Names(ns) | Binder::Tuple { names: ns, .. } => {
                    bound_names.extend(ns.iter().map(|n| n.text));
                }
            }
        }
        if !remaining
            .iter()
            .all(|b| expr_is_sym_equivariant(&b.domain, self.orig_env, group, &bound_names))
        {
            return false;
        }
        for b in remaining {
            match &b.binder {
                Binder::Names(ns) | Binder::Tuple { names: ns, .. } => {
                    bound_names.extend(ns.iter().map(|n| n.text));
                }
            }
        }
        expr_is_sym_equivariant(body, self.orig_env, group, &bound_names)
    }

    fn collect_sym_exists_disjunct(
        &mut self,
        (bounds, body): (&'m [Bound<'p>], &'m Expr<'p>),
        prefix_unchanged: &[Expr<'a>],
        base_branch: &BranchWrites,
        op_name: Option<&'p str>,
        span: Span,
        out: &mut Vec<SymDisjunctGroup<'a>>,
    ) -> RewriteResult<()> {
        let (static_prefix, remaining) = split_static_bound_prefix(self, bounds);
        let Some(instances) = (!static_prefix.is_empty())
            .then(|| self.enumerate_static_bounds(static_prefix, MAX_NEXT_EXISTS_UNROLL))
            .flatten()
        else {
            let mut branch = base_branch.clone();
            let ex = self.rewrite_dynamic_next_exists(
                bounds,
                body,
                &mut branch,
                prefix_unchanged.is_empty(),
                span,
            )?;
            let combined = prepend_unchanged(prefix_unchanged, ex, span);
            out.push(SymDisjunctGroup::Single(
                self.wrap_spec_if_named(op_name, combined, span)?,
            ));
            return Ok(());
        };
        let equivariant = self.exists_family_is_equivariant(static_prefix, remaining, body);
        let mut members = Vec::with_capacity(instances.len());
        let mut bindings = Vec::with_capacity(instances.len());
        for inst in instances {
            let mark = self.locals.len();
            let mut vals = Vec::with_capacity(inst.len());
            for (name, val) in inst {
                vals.push(val.clone());
                self.locals.push((name, LexicalEntry::Const(val)));
            }
            let mut sub_b = base_branch.clone();
            let item = if remaining.is_empty() {
                self.rewrite_next_node(body, &mut sub_b, prefix_unchanged.is_empty())
            } else {
                self.rewrite_next_exists(remaining, body, &mut sub_b, false, span)
            };
            self.locals.truncate(mark);
            let combined = prepend_unchanged(prefix_unchanged, item?, span);
            members.push(self.wrap_spec_if_named(op_name, combined, span)?);
            bindings.push(vals);
        }
        if equivariant && members.len() >= 2 {
            out.push(SymDisjunctGroup::Family { members, bindings });
        } else {
            out.push(SymDisjunctGroup::Single(make_or_junction(members, span)));
        }
        Ok(())
    }

    fn rewrite_next_node(
        &mut self,
        expr: &'m Expr<'p>,
        branch: &mut BranchWrites,
        allow_spec_call: bool,
    ) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Group(inner) => self.rewrite_next_node(inner, branch, allow_spec_call),
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Or => {
                let l = self.rewrite_next_node(left, &mut branch.clone(), allow_spec_call)?;
                let r = self.rewrite_next_node(right, &mut branch.clone(), allow_spec_call)?;
                Ok(make_or_junction(vec![l, r], span))
            }
            ExprKind::Junction {
                kind: OperatorKind::Or,
                items,
            } => {
                let out = items
                    .iter()
                    .map(|i| {
                        self.rewrite_next_node(&i.operand, &mut branch.clone(), allow_spec_call)
                    })
                    .collect::<RewriteResult<Vec<_>>>()?;
                Ok(make_or_junction(out, span))
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => {
                let l = self.rewrite_next_node(left, branch, false)?;
                let r = self.rewrite_next_node(right, branch, false)?;
                Ok(make_and_distribute_unchanged(vec![l, r], span))
            }
            ExprKind::Junction {
                kind: OperatorKind::And,
                items,
            } => {
                let out = items
                    .iter()
                    .map(|i| self.rewrite_next_node(&i.operand, branch, false))
                    .collect::<RewriteResult<Vec<_>>>()?;
                Ok(make_and_distribute_unchanged(out, span))
            }
            _ => self.rewrite_next_dispatch(expr, branch, allow_spec_call),
        }
    }

    fn rewrite_next_dispatch(
        &mut self,
        expr: &'m Expr<'p>,
        branch: &mut BranchWrites,
        allow_spec_call: bool,
    ) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.rewrite_next_exists(bounds, body, branch, allow_spec_call, span),
            ExprKind::GlobalRead { name, slot } => {
                self.rewrite_next_call(name, Some(*slot), &[], branch, allow_spec_call, span)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.rewrite_next_call(
                name.text,
                Some(*slot),
                arguments,
                branch,
                allow_spec_call,
                span,
            ),
            ExprKind::Identifier(name)
                if self.lookup_local(name).is_none()
                    && self.orig_env.resolved_definition(name, None).is_some() =>
            {
                self.rewrite_next_call(name, None, &[], branch, allow_spec_call, span)
            }
            ExprKind::Call { name, arguments }
                if self.lookup_local(name.text).is_none()
                    && self.orig_env.resolved_definition(name.text, None).is_some() =>
            {
                self.rewrite_next_call(name.text, None, arguments, branch, allow_spec_call, span)
            }
            _ => self.rewrite_next_atom(expr, branch),
        }
    }

    fn rewrite_next_exists(
        &mut self,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        branch: &mut BranchWrites,
        allow_spec_call: bool,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let (static_prefix, remaining) = split_static_bound_prefix(self, bounds);
        if !static_prefix.is_empty()
            && let Some(instances) =
                self.enumerate_static_bounds(static_prefix, MAX_NEXT_EXISTS_UNROLL)
        {
            return self.rewrite_unrolled_next_exists(
                instances,
                remaining,
                body,
                branch,
                allow_spec_call,
                span,
            );
        }
        self.rewrite_dynamic_next_exists(bounds, body, branch, allow_spec_call, span)
    }

    fn rewrite_unrolled_next_exists(
        &mut self,
        instances: Vec<Vec<(&'p str, Value)>>,
        remaining: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        branch: &BranchWrites,
        allow_spec_call: bool,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut disjuncts = Vec::with_capacity(instances.len());
        for inst in instances {
            let mark = self.locals.len();
            for (name, val) in inst {
                self.locals.push((name, LexicalEntry::Const(val)));
            }
            let mut sub_b = branch.clone();
            let item = if remaining.is_empty() {
                self.rewrite_next_node(body, &mut sub_b, allow_spec_call)
            } else {
                self.rewrite_next_exists(remaining, body, &mut sub_b, false, span)
            };
            self.locals.truncate(mark);
            disjuncts.push(item?);
        }
        Ok(make_or_junction(disjuncts, span))
    }

    fn rewrite_dynamic_next_exists(
        &mut self,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        branch: &mut BranchWrites,
        allow_spec_call: bool,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let action_hint = allow_spec_call.then(|| call_target_name(body)).flatten();
        let mut bounds_rw = Vec::with_capacity(bounds.len());
        for b in bounds {
            bounds_rw.push(Bound {
                binder: b.binder.clone(),
                domain: self.rewrite_expr(&b.domain)?,
                span: b.span,
            });
        }
        let mark = self.locals.len();
        for b in bounds {
            self.push_binder_dynamic(&b.binder);
        }
        let mut inner_branch = if action_hint.is_some() {
            BranchWrites::default()
        } else {
            branch.clone()
        };
        let body_rw = self.rewrite_next_node(body, &mut inner_branch, false)?;
        self.locals.truncate(mark);
        if action_hint.is_none() {
            *branch = inner_branch;
        }
        let exists_expr = Expr {
            kind: ExprKind::Quantifier {
                kind: QuantifierKind::Exists,
                bindings: QuantifierBindings::Bounded(bounds_rw),
                body: Box::new(body_rw),
            },
            span,
        };
        if let Some(orig_name) = action_hint {
            let (spec_slot, spec_name) = self.alloc_spec_op(orig_name, exists_expr)?;
            return Ok(Expr {
                kind: ExprKind::GlobalRead {
                    name: spec_name,
                    slot: spec_slot,
                },
                span,
            });
        }
        Ok(exists_expr)
    }

    fn rewrite_next_call(
        &mut self,
        name: &'p str,
        slot: Option<usize>,
        arguments: &'m [Expr<'p>],
        branch: &mut BranchWrites,
        allow_spec_call: bool,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let Some((params, body)) = self.orig_env.resolved_definition(name, slot) else {
            return match slot {
                Some(s) if arguments.is_empty() => {
                    if self.orig_env.constant(name).is_none() {
                        self.queue_global(s, name);
                    }
                    Ok(Expr {
                        kind: ExprKind::GlobalRead { name, slot: s },
                        span,
                    })
                }
                _ => Err(RewriteError::Abort),
            };
        };
        if self.inline_depth >= MAX_INLINE_DEPTH
            || params.len() != arguments.len()
            || !params
                .iter()
                .all(|p| matches!(p, diodor_eval::Parameter::Value(_)))
        {
            return Err(RewriteError::Abort);
        }
        if let Some(const_args) = self.try_eval_const_args(arguments) {
            return self.inline_next_const_call(
                (name, params, body),
                const_args,
                branch,
                allow_spec_call,
                span,
            );
        }
        if let Some(s) = slot
            && !self.expr_mentions_flattened(body, 0)
        {
            self.queue_global(s, name);
            let args_rw = arguments
                .iter()
                .map(|a| self.rewrite_expr(a))
                .collect::<RewriteResult<Vec<_>>>()?;
            return Ok(Expr {
                kind: ExprKind::GlobalCall {
                    name: diodor_syntax::Name { text: name, span },
                    slot: s,
                    arguments: args_rw,
                },
                span,
            });
        }
        self.inline_next_mixed_call(params, body, arguments, branch, span)
    }

    fn inline_next_const_call(
        &mut self,
        (name, params, body): (&'p str, &'m [diodor_eval::Parameter<'p>], &'m Expr<'p>),
        const_args: Vec<Value>,
        branch: &mut BranchWrites,
        allow_spec_call: bool,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mark = self.locals.len();
        for (param, val) in params.iter().zip(const_args) {
            if let diodor_eval::Parameter::Value(pname) = *param {
                self.locals.push((pname, LexicalEntry::Const(val)));
            }
        }
        self.inline_depth += 1;
        let rewritten_body = if allow_spec_call {
            self.rewrite_next_node(body, &mut BranchWrites::default(), true)
        } else {
            self.rewrite_next_node(body, branch, false)
        };
        self.inline_depth -= 1;
        self.locals.truncate(mark);
        let rewritten_body = rewritten_body?;
        if allow_spec_call {
            if matches!(rewritten_body.kind, ExprKind::Boolean(false)) {
                return Ok(rewritten_body);
            }
            let (spec_slot, spec_name) = self.alloc_spec_op(name, rewritten_body)?;
            Ok(Expr {
                kind: ExprKind::GlobalRead {
                    name: spec_name,
                    slot: spec_slot,
                },
                span,
            })
        } else {
            Ok(rewritten_body)
        }
    }

    fn inline_next_mixed_call(
        &mut self,
        params: &'m [diodor_eval::Parameter<'p>],
        body: &'m Expr<'p>,
        arguments: &'m [Expr<'p>],
        branch: &mut BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mark = self.locals.len();
        let mut let_bindings: Vec<(&'p str, Expr<'a>)> = Vec::new();
        for (param, arg) in params.iter().zip(arguments.iter()) {
            let diodor_eval::Parameter::Value(pname) = *param else {
                self.locals.truncate(mark);
                return Err(RewriteError::Abort);
            };
            if let Some(val) = self.eval_const_orig(arg) {
                self.locals.push((pname, LexicalEntry::Const(val)));
            } else if matches!(strip_groups(arg).kind, ExprKind::Identifier(aname) if aname == pname)
                && matches!(self.lookup_local(pname), Some(LexicalEntry::Dynamic))
            {
                self.locals.push((pname, LexicalEntry::Dynamic));
            } else {
                let arg_rw = match self.rewrite_expr(arg) {
                    Ok(rw) => rw,
                    Err(e) => {
                        self.locals.truncate(mark);
                        return Err(e);
                    }
                };
                let_bindings.push((pname, arg_rw));
                self.locals.push((pname, LexicalEntry::Dynamic));
            }
        }
        self.inline_depth += 1;
        let rewritten = self.rewrite_next_node(body, branch, false);
        self.inline_depth -= 1;
        self.locals.truncate(mark);
        let mut out = rewritten?;
        for (pname, arg_expr) in let_bindings.into_iter().rev() {
            out = make_let_single(pname, arg_expr, out, span);
        }
        Ok(out)
    }

    fn rewrite_next_atom(
        &mut self,
        expr: &'m Expr<'p>,
        branch: &mut BranchWrites,
    ) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Unchanged => {
                self.rewrite_unchanged(operand, branch, span)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Equal
                && let Some(orig_slot) = self.peel_primed_orig_var(left) =>
            {
                self.rewrite_primed_assign(orig_slot, right, branch, span)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::In
                && let Some(orig_slot) = self.peel_primed_orig_var(left) =>
            {
                self.rewrite_primed_membership(orig_slot, left.span, *operator, right, span)
            }
            ExprKind::Let { definitions, body } => {
                self.rewrite_next_let(definitions, body, branch, span)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.rewrite_next_if(condition, then_branch, else_branch, branch, span),
            ExprKind::Case { arms, other } => {
                self.rewrite_next_case(arms, other.as_deref(), branch, span)
            }
            _ => self.rewrite_expr(expr),
        }
    }

    fn rewrite_primed_membership(
        &mut self,
        orig_slot: usize,
        left_span: Span,
        operator: diodor_syntax::Operator<'p>,
        right: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        match &self.plan.orig_to_phys[orig_slot] {
            OrigVarMapping::Direct { phys_slot } => {
                let lhs = make_prime(self.phys_state_read(*phys_slot, left_span), left_span);
                let rhs = self.rewrite_expr(right)?;
                Ok(Expr {
                    kind: ExprKind::Binary {
                        left: Box::new(lhs),
                        operator,
                        right: Box::new(rhs),
                    },
                    span,
                })
            }
            OrigVarMapping::Flat1D { .. } | OrigVarMapping::Flat2D { .. } => {
                Err(RewriteError::DisqualifyVar(orig_slot))
            }
        }
    }

    fn rewrite_next_let(
        &mut self,
        definitions: &'m [diodor_syntax::LocalDefinition<'p>],
        body: &'m Expr<'p>,
        branch: &mut BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mark = self.locals.len();
        let defs_rw = self.rewrite_let_defs(definitions);
        let body_rw = match defs_rw {
            Ok(defs) => self
                .rewrite_next_node(body, branch, false)
                .map(|b| (defs, b)),
            Err(e) => Err(e),
        };
        self.locals.truncate(mark);
        let (defs, body_expr) = body_rw?;
        Ok(Expr {
            kind: ExprKind::Let {
                definitions: defs,
                body: Box::new(body_expr),
            },
            span,
        })
    }

    fn rewrite_next_if(
        &mut self,
        condition: &'m Expr<'p>,
        then_branch: &'m Expr<'p>,
        else_branch: &'m Expr<'p>,
        branch: &mut BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if let Some(val) = self.eval_const_orig(condition)
            && let Some(b) = val.as_bool()
        {
            return self.rewrite_next_node(
                if b { then_branch } else { else_branch },
                branch,
                false,
            );
        }
        let cond_rw = self.rewrite_expr(condition)?;
        let then_rw = self.rewrite_next_node(then_branch, &mut branch.clone(), false)?;
        let else_rw = self.rewrite_next_node(else_branch, &mut branch.clone(), false)?;
        Ok(Expr {
            kind: ExprKind::If {
                condition: Box::new(cond_rw),
                then_branch: Box::new(then_rw),
                else_branch: Box::new(else_rw),
            },
            span,
        })
    }

    fn rewrite_next_case(
        &mut self,
        arms: &'m [CaseArm<'p>],
        other: Option<&'m Expr<'p>>,
        branch: &BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut arms_rw = Vec::with_capacity(arms.len());
        for arm in arms {
            let cond_rw = self.rewrite_expr(&arm.condition)?;
            let val_rw = self.rewrite_next_node(&arm.value, &mut branch.clone(), false)?;
            arms_rw.push(CaseArm {
                condition: cond_rw,
                value: val_rw,
            });
        }
        let other_rw = other
            .map(|o| self.rewrite_next_node(o, &mut branch.clone(), false))
            .transpose()?
            .map(Box::new);
        Ok(Expr {
            kind: ExprKind::Case {
                arms: arms_rw,
                other: other_rw,
            },
            span,
        })
    }

    fn peel_primed_orig_var(&self, expr: &'m Expr<'p>) -> Option<usize> {
        let ExprKind::Postfix { operator, operand } = &strip_groups(expr).kind else {
            return None;
        };
        if operator.kind != OperatorKind::Prime {
            return None;
        }
        self.match_var_expr(operand)
    }

    fn rewrite_unchanged(
        &mut self,
        operand: &'m Expr<'p>,
        branch: &mut BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut phys_items = Vec::new();
        self.collect_unchanged_phys(operand, branch, &mut phys_items, 0)?;
        let target = if phys_items.len() == 1
            && let Some(single) = phys_items.pop()
        {
            single
        } else {
            Expr {
                kind: ExprKind::Tuple(phys_items),
                span,
            }
        };
        Ok(make_unchanged(target, span))
    }

    fn collect_unchanged_phys(
        &mut self,
        expr: &'m Expr<'p>,
        branch: &mut BranchWrites,
        out: &mut Vec<Expr<'a>>,
        depth: usize,
    ) -> RewriteResult<()> {
        if depth > 8 {
            return Err(RewriteError::Abort);
        }
        let stripped = strip_groups(expr);
        match &stripped.kind {
            ExprKind::Tuple(items) => {
                for item in items {
                    self.collect_unchanged_phys(item, branch, out, depth + 1)?;
                }
                Ok(())
            }
            ExprKind::StateRead { name, slot } => {
                let Some(orig_slot) = self.resolve_orig_var(name, Some(*slot)) else {
                    return Err(RewriteError::Abort);
                };
                self.push_unchanged_orig(orig_slot, branch, out, stripped.span)
            }
            ExprKind::Identifier(name) if self.lookup_local(name).is_none() => {
                if let Some(orig_slot) = self.resolve_orig_var(name, None) {
                    return self.push_unchanged_orig(orig_slot, branch, out, stripped.span);
                }
                if let Some((params, body)) = self.orig_env.resolved_definition(name, None)
                    && params.is_empty()
                {
                    return self.collect_unchanged_phys(body, branch, out, depth + 1);
                }
                Err(RewriteError::Abort)
            }
            ExprKind::GlobalRead { name, slot } if self.lookup_local(name).is_none() => {
                if let Some((params, body)) = self.orig_env.resolved_definition(name, Some(*slot))
                    && params.is_empty()
                {
                    return self.collect_unchanged_phys(body, branch, out, depth + 1);
                }
                Err(RewriteError::Abort)
            }
            _ => Err(RewriteError::Abort),
        }
    }

    fn push_unchanged_orig(
        &self,
        orig_slot: usize,
        branch: &mut BranchWrites,
        out: &mut Vec<Expr<'a>>,
        span: Span,
    ) -> RewriteResult<()> {
        if self.plan.orig_to_phys[orig_slot].is_flattened() {
            branch.mark_unchanged(orig_slot)?;
        }
        for ps in self.plan.orig_to_phys[orig_slot].all_phys_slots() {
            out.push(self.phys_state_read(ps, span));
        }
        Ok(())
    }

    fn rewrite_primed_assign(
        &mut self,
        orig_slot: usize,
        rhs: &'m Expr<'p>,
        branch: &mut BranchWrites,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        match self.plan.orig_to_phys[orig_slot].clone() {
            OrigVarMapping::Direct { phys_slot } => {
                let lhs = make_prime(self.phys_state_read(phys_slot, span), span);
                let rhs_rw = self.rewrite_expr(rhs)?;
                Ok(make_eq(lhs, rhs_rw, span))
            }
            OrigVarMapping::Flat1D { dom1, phys_slots } => {
                branch.mark_assigned(orig_slot)?;
                self.rewrite_flat_1d_assign(orig_slot, &dom1, &phys_slots, rhs, span)
            }
            OrigVarMapping::Flat2D {
                dom1,
                dom2,
                phys_slots,
            } => {
                branch.mark_assigned(orig_slot)?;
                self.rewrite_flat_2d_assign(orig_slot, &dom1, &dom2, &phys_slots, rhs, span)
            }
        }
    }

    fn rewrite_flat_1d_assign(
        &mut self,
        orig_slot: usize,
        dom1: &DomainSpec,
        phys_slots: &[usize],
        rhs: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let stripped = strip_groups(rhs);
        if self.match_var_expr(stripped) == Some(orig_slot) {
            return Ok(emit_slot_updates(
                self,
                phys_slots,
                &vec![SlotExpr::Unchanged; phys_slots.len()],
                span,
            ));
        }
        if let ExprKind::Except { target, updates } = &stripped.kind
            && self.match_var_expr(target) == Some(orig_slot)
        {
            return self.rewrite_1d_except(orig_slot, dom1, phys_slots, updates, span);
        }
        if let Some((var_name, dom_expr, body)) = Self::peel_single_func_comprehension(stripped)
            && self.const_domain_matches(dom_expr, dom1)
        {
            return self.rewrite_1d_comprehension(dom1, phys_slots, var_name, body, span);
        }
        Err(RewriteError::DisqualifyVar(orig_slot))
    }

    fn rewrite_1d_except(
        &mut self,
        orig_slot: usize,
        dom1: &DomainSpec,
        phys_slots: &[usize],
        updates: &'m [ExceptUpdate<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut states = vec![SlotExpr::Unchanged; phys_slots.len()];
        let mut temp_bindings: Vec<(&'a str, Expr<'a>)> = Vec::new();
        for update in updates {
            let Some((first_sel, rest_sels)) = update.selectors.split_first() else {
                return Err(RewriteError::DisqualifyVar(orig_slot));
            };
            let ExceptSelector::Index { arguments, .. } = first_sel else {
                return Err(RewriteError::DisqualifyVar(orig_slot));
            };
            let [key_expr] = arguments.as_slice() else {
                return Err(RewriteError::DisqualifyVar(orig_slot));
            };
            if let Some(key_val) = self.eval_const_orig(key_expr) {
                if let Some(idx) = dom1.lookup_key(&key_val, self.native) {
                    let cur = current_slot_expr(self, phys_slots[idx], &states[idx], span);
                    let new_val =
                        self.apply_except_rhs(cur, rest_sels, &update.value, update.span)?;
                    states[idx] = simplify_slot_assign(phys_slots[idx], new_val);
                }
                continue;
            }
            let key_ref = self.materialize_key_ref(key_expr, None, &mut temp_bindings)?;
            for (idx, k_val) in dom1.keys.iter().enumerate() {
                let cur = current_slot_expr(self, phys_slots[idx], &states[idx], span);
                let next_val =
                    self.apply_except_rhs(cur.clone(), rest_sels, &update.value, update.span)?;
                let cond = make_eq(key_ref.clone(), self.expr_from_value(k_val, span), span);
                let ite = Expr {
                    kind: ExprKind::If {
                        condition: Box::new(cond),
                        then_branch: Box::new(next_val),
                        else_branch: Box::new(cur),
                    },
                    span,
                };
                states[idx] = SlotExpr::Assigned(ite);
            }
        }
        let mut body = emit_slot_updates(self, phys_slots, &states, span);
        let release = temp_bindings.len();
        for (tname, rhs_expr) in temp_bindings.into_iter().rev() {
            body = make_let_single(tname, rhs_expr, body, span);
        }
        self.temp_key_depth -= release;
        Ok(body)
    }

    fn rewrite_1d_comprehension(
        &mut self,
        dom1: &DomainSpec,
        phys_slots: &[usize],
        var_name: &'p str,
        body: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut states = Vec::with_capacity(phys_slots.len());
        for (idx, k_val) in dom1.keys.iter().enumerate() {
            let mark = self.locals.len();
            self.locals
                .push((var_name, LexicalEntry::Const(k_val.clone())));
            let rw = self.rewrite_expr(body);
            self.locals.truncate(mark);
            states.push(simplify_slot_assign(phys_slots[idx], rw?));
        }
        Ok(emit_slot_updates(self, phys_slots, &states, span))
    }

    fn rewrite_flat_2d_assign(
        &mut self,
        orig_slot: usize,
        dom1: &DomainSpec,
        dom2: &DomainSpec,
        phys_slots: &[usize],
        rhs: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let stripped = strip_groups(rhs);
        if self.match_var_expr(stripped) == Some(orig_slot) {
            return Ok(emit_slot_updates(
                self,
                phys_slots,
                &vec![SlotExpr::Unchanged; phys_slots.len()],
                span,
            ));
        }
        if let ExprKind::Except { target, updates } = &stripped.kind
            && self.match_var_expr(target) == Some(orig_slot)
        {
            return self.rewrite_2d_except(orig_slot, dom1, dom2, phys_slots, updates, span);
        }
        if let Some((v1, d1_expr, inner_body)) = Self::peel_single_func_comprehension(stripped)
            && self.const_domain_matches(d1_expr, dom1)
            && let Some((v2, d2_expr, leaf_body)) = Self::peel_single_func_comprehension(inner_body)
            && self.const_domain_matches(d2_expr, dom2)
        {
            return self.rewrite_2d_comprehension(
                dom1,
                dom2,
                phys_slots,
                (v1, v2),
                leaf_body,
                span,
            );
        }
        Err(RewriteError::DisqualifyVar(orig_slot))
    }

    fn rewrite_2d_except(
        &mut self,
        orig_slot: usize,
        dom1: &DomainSpec,
        dom2: &DomainSpec,
        phys_slots: &[usize],
        updates: &'m [ExceptUpdate<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let n = dom2.keys.len();
        let mut states = vec![SlotExpr::Unchanged; phys_slots.len()];
        let mut temp_bindings: Vec<(&'a str, Expr<'a>)> = Vec::new();
        for update in updates {
            match update.selectors.as_slice() {
                [ExceptSelector::Index { arguments: a1, .. }] => {
                    let [k1_expr] = a1.as_slice() else {
                        return Err(RewriteError::DisqualifyVar(orig_slot));
                    };
                    self.apply_2d_row_except(
                        orig_slot,
                        (dom1, dom2, phys_slots),
                        (k1_expr, &update.value),
                        &mut states,
                        &mut temp_bindings,
                        span,
                    )?;
                }
                [
                    ExceptSelector::Index { arguments: a1, .. },
                    ExceptSelector::Index { arguments: a2, .. },
                    rest @ ..,
                ] => {
                    let ([k1_expr], [k2_expr]) = (a1.as_slice(), a2.as_slice()) else {
                        return Err(RewriteError::DisqualifyVar(orig_slot));
                    };
                    self.apply_2d_cell_except(
                        (dom1, dom2, phys_slots, n),
                        (k1_expr, k2_expr, rest, &update.value, update.span),
                        &mut states,
                        &mut temp_bindings,
                        span,
                    )?;
                }
                _ => return Err(RewriteError::DisqualifyVar(orig_slot)),
            }
        }
        let mut body = emit_slot_updates(self, phys_slots, &states, span);
        let release = temp_bindings.len();
        for (tname, rhs_expr) in temp_bindings.into_iter().rev() {
            body = make_let_single(tname, rhs_expr, body, span);
        }
        self.temp_key_depth -= release;
        Ok(body)
    }

    fn apply_2d_row_except(
        &mut self,
        orig_slot: usize,
        (dom1, dom2, phys_slots): (&DomainSpec, &DomainSpec, &[usize]),
        (k1_expr, rhs_expr): (&'m Expr<'p>, &'m Expr<'p>),
        states: &mut [SlotExpr<'a>],
        temp_bindings: &mut Vec<(&'a str, Expr<'a>)>,
        span: Span,
    ) -> RewriteResult<()> {
        let Some(row_vals) = self.expand_row_comprehension(orig_slot, dom2, rhs_expr)? else {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        };
        let n = dom2.keys.len();
        if let Some(v1) = self.eval_const_orig(k1_expr) {
            if let Some(i) = dom1.lookup_key(&v1, self.native) {
                for (j, new_val) in row_vals.into_iter().enumerate() {
                    let cell = i * n + j;
                    states[cell] = simplify_slot_assign(phys_slots[cell], new_val);
                }
            }
            return Ok(());
        }
        let k1_rw = self.rewrite_expr(k1_expr)?;
        let k1_ref = if matches!(
            k1_rw.kind,
            ExprKind::Identifier(_) | ExprKind::StateRead { .. }
        ) {
            k1_rw
        } else {
            let tname = self.alloc_temp_key()?;
            temp_bindings.push((tname, k1_rw));
            Expr {
                kind: ExprKind::Identifier(tname),
                span: k1_expr.span,
            }
        };
        for (i, v1) in dom1.keys.iter().enumerate() {
            let cond = make_eq(k1_ref.clone(), self.expr_from_value(v1, span), span);
            for (j, new_val) in row_vals.iter().enumerate() {
                let cell = i * n + j;
                let cur = current_slot_expr(self, phys_slots[cell], &states[cell], span);
                let ite = Expr {
                    kind: ExprKind::If {
                        condition: Box::new(cond.clone()),
                        then_branch: Box::new(new_val.clone()),
                        else_branch: Box::new(cur),
                    },
                    span,
                };
                states[cell] = SlotExpr::Assigned(ite);
            }
        }
        Ok(())
    }

    fn expand_row_comprehension(
        &mut self,
        orig_slot: usize,
        dom2: &DomainSpec,
        rhs_expr: &'m Expr<'p>,
    ) -> RewriteResult<Option<Vec<Expr<'a>>>> {
        let stripped = strip_groups(rhs_expr);
        if let Some((v2, d2_expr, body)) = Self::peel_single_func_comprehension(stripped)
            && self.const_domain_matches(d2_expr, dom2)
        {
            if expr_uses_at_shallow(body) {
                return Err(RewriteError::DisqualifyVar(orig_slot));
            }
            return self.eval_row_body(dom2, v2, body).map(Some);
        }
        // Expand operator calls returning a 1D comprehension (e.g., Broadcast(p, m) in LamportMutex).
        if let ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } = &stripped.kind
            && self.lookup_local(name.text).is_none()
            && self.inline_depth < MAX_INLINE_DEPTH
            && let Some((params, op_body)) =
                self.orig_env.resolved_definition(name.text, Some(*slot))
            && params.len() == arguments.len()
            && params
                .iter()
                .all(|p| matches!(p, diodor_eval::Parameter::Value(_)))
        {
            return self.expand_row_call(orig_slot, dom2, params, arguments, op_body);
        }
        Ok(None)
    }

    fn expand_row_call(
        &mut self,
        orig_slot: usize,
        dom2: &DomainSpec,
        params: &'m [diodor_eval::Parameter<'p>],
        arguments: &'m [Expr<'p>],
        op_body: &'m Expr<'p>,
    ) -> RewriteResult<Option<Vec<Expr<'a>>>> {
        let Some((v2, d2_expr, body)) = Self::peel_single_func_comprehension(strip_groups(op_body))
        else {
            return Ok(None);
        };
        if expr_uses_at_shallow(body) {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        }
        let mark = self.locals.len();
        let mut let_args: Vec<(&'p str, Expr<'a>)> = Vec::new();
        for (param, arg) in params.iter().zip(arguments.iter()) {
            let diodor_eval::Parameter::Value(pname) = *param else {
                self.locals.truncate(mark);
                return Ok(None);
            };
            if let Some(val) = self.eval_const_orig(arg) {
                self.locals.push((pname, LexicalEntry::Const(val)));
            } else {
                if expr_uses_at_shallow(arg) {
                    self.locals.truncate(mark);
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                }
                let arg_rw = self.rewrite_expr(arg);
                match arg_rw {
                    Ok(rw) => {
                        let_args.push((pname, rw));
                        self.locals.push((pname, LexicalEntry::Dynamic));
                    }
                    Err(e) => {
                        self.locals.truncate(mark);
                        return Err(e);
                    }
                }
            }
        }
        if !self.const_domain_matches(d2_expr, dom2) {
            self.locals.truncate(mark);
            return Ok(None);
        }
        self.inline_depth += 1;
        let row_res = self.eval_row_body(dom2, v2, body);
        self.inline_depth -= 1;
        self.locals.truncate(mark);
        let mut row = row_res?;
        if !let_args.is_empty() {
            for cell in &mut row {
                let mut wrapped = cell.clone();
                for (pname, arg_expr) in let_args.iter().rev() {
                    if expr_mentions_ident(&wrapped, pname) {
                        let wspan = wrapped.span;
                        wrapped = make_let_single(pname, arg_expr.clone(), wrapped, wspan);
                    }
                }
                *cell = wrapped;
            }
        }
        Ok(Some(row))
    }

    fn eval_row_body(
        &mut self,
        dom2: &DomainSpec,
        v2: &'p str,
        body: &'m Expr<'p>,
    ) -> RewriteResult<Vec<Expr<'a>>> {
        let mut out = Vec::with_capacity(dom2.keys.len());
        for k2_val in &dom2.keys {
            let mark = self.locals.len();
            self.locals.push((v2, LexicalEntry::Const(k2_val.clone())));
            let rw = self.rewrite_expr(body);
            self.locals.truncate(mark);
            out.push(rw?);
        }
        Ok(out)
    }

    fn apply_2d_cell_except(
        &mut self,
        (dom1, dom2, phys_slots, n): (&DomainSpec, &DomainSpec, &[usize], usize),
        (k1_expr, k2_expr, rest_sels, val_expr, upd_span): (
            &'m Expr<'p>,
            &'m Expr<'p>,
            &'m [ExceptSelector<'p>],
            &'m Expr<'p>,
            Span,
        ),
        states: &mut [SlotExpr<'a>],
        temp_bindings: &mut Vec<(&'a str, Expr<'a>)>,
        span: Span,
    ) -> RewriteResult<()> {
        let k1_const = self.eval_const_orig(k1_expr);
        let k2_const = self.eval_const_orig(k2_expr);
        if let (Some(v1), Some(v2)) = (k1_const.as_ref(), k2_const.as_ref()) {
            if let (Some(i), Some(j)) = (
                dom1.lookup_key(v1, self.native),
                dom2.lookup_key(v2, self.native),
            ) {
                let cell = i * n + j;
                let cur = current_slot_expr(self, phys_slots[cell], &states[cell], span);
                let new_val = self.apply_except_rhs(cur, rest_sels, val_expr, upd_span)?;
                states[cell] = simplify_slot_assign(phys_slots[cell], new_val);
            }
            return Ok(());
        }
        let k1_ref = self.materialize_key_ref(k1_expr, k1_const.as_ref(), temp_bindings)?;
        let k2_ref = self.materialize_key_ref(k2_expr, k2_const.as_ref(), temp_bindings)?;
        self.apply_2d_dynamic_cell_except(
            (dom1, dom2, phys_slots, n),
            (&k1_const, &k2_const, &k1_ref, &k2_ref),
            (rest_sels, val_expr, upd_span, span),
            states,
        )
    }

    fn apply_2d_dynamic_cell_except(
        &mut self,
        (dom1, dom2, phys_slots, n): (&DomainSpec, &DomainSpec, &[usize], usize),
        (k1_const, k2_const, k1_ref, k2_ref): (
            &Option<Value>,
            &Option<Value>,
            &Expr<'a>,
            &Expr<'a>,
        ),
        (rest_sels, val_expr, upd_span, span): (&'m [ExceptSelector<'p>], &'m Expr<'p>, Span, Span),
        states: &mut [SlotExpr<'a>],
    ) -> RewriteResult<()> {
        for (i, v1) in dom1.keys.iter().enumerate() {
            if k1_const
                .as_ref()
                .is_some_and(|c1| dom1.lookup_key(c1, self.native) != Some(i))
            {
                continue;
            }
            for (j, v2) in dom2.keys.iter().enumerate() {
                if k2_const
                    .as_ref()
                    .is_some_and(|c2| dom2.lookup_key(c2, self.native) != Some(j))
                {
                    continue;
                }
                let cell = i * n + j;
                let cur = current_slot_expr(self, phys_slots[cell], &states[cell], span);
                let next_val = self.apply_except_rhs(cur.clone(), rest_sels, val_expr, upd_span)?;
                let mut conds = Vec::new();
                if k1_const.is_none() {
                    conds.push(make_eq(
                        k1_ref.clone(),
                        self.expr_from_value(v1, span),
                        span,
                    ));
                }
                if k2_const.is_none() {
                    conds.push(make_eq(
                        k2_ref.clone(),
                        self.expr_from_value(v2, span),
                        span,
                    ));
                }
                states[cell] = SlotExpr::Assigned(Expr {
                    kind: ExprKind::If {
                        condition: Box::new(make_and_junction(conds, span)),
                        then_branch: Box::new(next_val),
                        else_branch: Box::new(cur),
                    },
                    span,
                });
            }
        }
        Ok(())
    }

    fn materialize_key_ref(
        &mut self,
        key_expr: &'m Expr<'p>,
        const_val: Option<&Value>,
        temp_bindings: &mut Vec<(&'a str, Expr<'a>)>,
    ) -> RewriteResult<Expr<'a>> {
        if let Some(v) = const_val {
            return Ok(self.expr_from_value(v, key_expr.span));
        }
        let rw = self.rewrite_expr(key_expr)?;
        if matches!(
            rw.kind,
            ExprKind::Identifier(_) | ExprKind::StateRead { .. }
        ) {
            return Ok(rw);
        }
        let tname = self.alloc_temp_key()?;
        temp_bindings.push((tname, rw));
        Ok(Expr {
            kind: ExprKind::Identifier(tname),
            span: key_expr.span,
        })
    }

    fn rewrite_2d_comprehension(
        &mut self,
        dom1: &DomainSpec,
        dom2: &DomainSpec,
        phys_slots: &[usize],
        (v1, v2): (&'p str, &'p str),
        leaf_body: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let n = dom2.keys.len();
        let mut states = Vec::with_capacity(phys_slots.len());
        for (i, k1_val) in dom1.keys.iter().enumerate() {
            let m1 = self.locals.len();
            self.locals.push((v1, LexicalEntry::Const(k1_val.clone())));
            for (j, k2_val) in dom2.keys.iter().enumerate() {
                let m2 = self.locals.len();
                self.locals.push((v2, LexicalEntry::Const(k2_val.clone())));
                let rw = self.rewrite_expr(leaf_body);
                self.locals.truncate(m2);
                let rw = match rw {
                    Ok(expr) => expr,
                    Err(e) => {
                        self.locals.truncate(m1);
                        return Err(e);
                    }
                };
                states.push(simplify_slot_assign(phys_slots[i * n + j], rw));
            }
            self.locals.truncate(m1);
        }
        Ok(emit_slot_updates(self, phys_slots, &states, span))
    }

    fn apply_except_rhs(
        &mut self,
        cur_expr: Expr<'a>,
        rest_sels: &'m [ExceptSelector<'p>],
        val_expr: &'m Expr<'p>,
        upd_span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let val_rw = self.rewrite_expr(val_expr)?;
        if rest_sels.is_empty() {
            Ok(substitute_at(val_rw, &cur_expr))
        } else {
            let rest_rw = self.rewrite_selectors(rest_sels)?;
            Ok(Expr {
                kind: ExprKind::Except {
                    target: Box::new(cur_expr),
                    updates: vec![ExceptUpdate {
                        selectors: rest_rw,
                        value: val_rw,
                        span: upd_span,
                    }],
                },
                span: upd_span,
            })
        }
    }

    fn peel_single_func_comprehension(
        expr: &'m Expr<'p>,
    ) -> Option<(&'p str, &'m Expr<'p>, &'m Expr<'p>)> {
        let ExprKind::Function { bounds, body } = &strip_groups(expr).kind else {
            return None;
        };
        let [bound] = bounds.as_slice() else {
            return None;
        };
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        Some((var.text, &bound.domain, body))
    }

    fn const_domain_matches(&self, dom_expr: &'m Expr<'p>, dom: &DomainSpec) -> bool {
        self.eval_const_orig(dom_expr)
            .is_some_and(|val| self.native.eq(&val, &dom.domain_val).ok() == Some(true))
    }
}

fn is_pure_unchanged(expr: &Expr<'_>) -> bool {
    match &strip_groups(expr).kind {
        ExprKind::Prefix { operator, .. } => operator.kind == OperatorKind::Unchanged,
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            is_pure_unchanged(left) && is_pure_unchanged(right)
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => items.iter().all(|i| is_pure_unchanged(&i.operand)),
        _ => false,
    }
}

/// Distributes leading/trailing `UNCHANGED` conjuncts over a single `Or`
/// conjunct so `CompiledNext` can split every disjunct into a top-level
/// `Direct` / `ExistsDirect` action instead of falling back to generic `Candidate`.
fn make_and_distribute_unchanged<'a>(mut items: Vec<Expr<'a>>, span: Span) -> Expr<'a> {
    let or_pos = items.iter().position(|e| {
        matches!(
            e.kind,
            ExprKind::Junction {
                kind: OperatorKind::Or,
                ..
            } | ExprKind::Binary {
                operator: diodor_syntax::Operator {
                    kind: OperatorKind::Or,
                    ..
                },
                ..
            }
        )
    });
    let Some(pos) = or_pos else {
        return make_and_junction(items, span);
    };
    let all_others_unchanged = items
        .iter()
        .enumerate()
        .all(|(i, e)| i == pos || is_pure_unchanged(e));
    if !all_others_unchanged {
        return make_and_junction(items, span);
    }
    let or_expr = items.remove(pos);
    let disjuncts: Vec<Expr<'a>> = match or_expr.kind {
        ExprKind::Junction {
            kind: OperatorKind::Or,
            items: jitems,
        } => jitems.into_iter().map(|ji| ji.operand).collect(),
        ExprKind::Binary { left, right, .. } => vec![*left, *right],
        _ => return make_and_junction(items, span),
    };
    let mut out = Vec::with_capacity(disjuncts.len());
    for d in disjuncts {
        let mut branch = Vec::with_capacity(items.len() + 1);
        for u in &items {
            branch.push(u.clone());
        }
        branch.push(d);
        out.push(make_and_junction(branch, span));
    }
    make_or_junction(out, span)
}

fn call_target_name<'p>(expr: &Expr<'p>) -> Option<&'p str> {
    match &strip_groups(expr).kind {
        ExprKind::GlobalRead { name, .. } | ExprKind::Identifier(name) => Some(name),
        ExprKind::GlobalCall { name, .. } | ExprKind::Call { name, .. } => Some(name.text),
        _ => None,
    }
}

fn split_static_bound_prefix<'a, 'm, 'p>(
    rw: &Rewriter<'a, 'm, 'p>,
    bounds: &'m [Bound<'p>],
) -> (&'m [Bound<'p>], &'m [Bound<'p>])
where
    'm: 'a,
    'p: 'a,
{
    let mut split = 0;
    for b in bounds {
        if matches!(b.binder, Binder::Names(_))
            && let Some(elems) = rw.eval_const_domain(&b.domain, MAX_NEXT_EXISTS_UNROLL)
            && rw.plan.domain_contains_any_flat_key(&elems, rw.native)
        {
            split += 1;
        } else {
            break;
        }
    }
    bounds.split_at(split)
}

fn current_slot_expr<'a, 'm, 'p>(
    rw: &Rewriter<'a, 'm, 'p>,
    phys_slot: usize,
    state: &SlotExpr<'a>,
    span: Span,
) -> Expr<'a>
where
    'm: 'a,
    'p: 'a,
{
    match state {
        SlotExpr::Unchanged => rw.phys_state_read(phys_slot, span),
        SlotExpr::Assigned(expr) => expr.clone(),
    }
}

fn simplify_slot_assign(phys_slot: usize, expr: Expr<'_>) -> SlotExpr<'_> {
    if let ExprKind::StateRead { slot, .. } = &strip_groups(&expr).kind
        && *slot == phys_slot
    {
        return SlotExpr::Unchanged;
    }
    SlotExpr::Assigned(expr)
}

fn emit_slot_updates<'a, 'm, 'p>(
    rw: &Rewriter<'a, 'm, 'p>,
    phys_slots: &[usize],
    states: &[SlotExpr<'a>],
    span: Span,
) -> Expr<'a>
where
    'm: 'a,
    'p: 'a,
{
    let mut conjuncts = Vec::new();
    let mut unchanged = Vec::new();
    for (&ps, st) in phys_slots.iter().zip(states.iter()) {
        match st {
            SlotExpr::Unchanged => unchanged.push(rw.phys_state_read(ps, span)),
            SlotExpr::Assigned(rhs) => {
                let lhs = make_prime(rw.phys_state_read(ps, span), span);
                conjuncts.push(make_eq(lhs, rhs.clone(), span));
            }
        }
    }
    if !unchanged.is_empty() {
        let target = if unchanged.len() == 1
            && let Some(single) = unchanged.pop()
        {
            single
        } else {
            Expr {
                kind: ExprKind::Tuple(unchanged),
                span,
            }
        };
        conjuncts.push(make_unchanged(target, span));
    }
    make_and_junction(conjuncts, span)
}

/// Replace `ExprKind::At` (`@`) with `replacement`, stopping before nested
/// `EXCEPT` update values where `@` binds to the inner target.
fn substitute_at<'a>(expr: Expr<'a>, replacement: &Expr<'a>) -> Expr<'a> {
    let span = expr.span;
    let sub = |e| substitute_at(e, replacement);
    let sub_vec = |items: Vec<Expr<'a>>| {
        items
            .into_iter()
            .map(|e| substitute_at(e, replacement))
            .collect()
    };
    let kind = match expr.kind {
        ExprKind::At => return replacement.clone(),
        ExprKind::Group(inner) => ExprKind::Group(Box::new(sub(*inner))),
        ExprKind::Prefix { operator, operand } => ExprKind::Prefix {
            operator,
            operand: Box::new(sub(*operand)),
        },
        ExprKind::Postfix { operator, operand } => ExprKind::Postfix {
            operator,
            operand: Box::new(sub(*operand)),
        },
        ExprKind::Binary {
            left,
            operator,
            right,
        } => ExprKind::Binary {
            left: Box::new(sub(*left)),
            operator,
            right: Box::new(sub(*right)),
        },
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => ExprKind::If {
            condition: Box::new(sub(*condition)),
            then_branch: Box::new(sub(*then_branch)),
            else_branch: Box::new(sub(*else_branch)),
        },
        ExprKind::Tuple(items) => ExprKind::Tuple(sub_vec(items)),
        ExprKind::Set(items) => ExprKind::Set(sub_vec(items)),
        ExprKind::Call { name, arguments } => ExprKind::Call {
            name,
            arguments: sub_vec(arguments),
        },
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => ExprKind::GlobalCall {
            name,
            slot,
            arguments: sub_vec(arguments),
        },
        other => substitute_at_collections(other, replacement),
    };
    Expr { kind, span }
}

fn substitute_at_collections<'a>(kind: ExprKind<'a>, replacement: &Expr<'a>) -> ExprKind<'a> {
    let sub = |e| substitute_at(e, replacement);
    match kind {
        ExprKind::Index { target, arguments } => ExprKind::Index {
            target: Box::new(sub(*target)),
            arguments: arguments.into_iter().map(sub).collect(),
        },
        ExprKind::Field { target, field } => ExprKind::Field {
            target: Box::new(sub(*target)),
            field,
        },
        ExprKind::Record(fields) => ExprKind::Record(
            fields
                .into_iter()
                .map(|mut f| {
                    f.value = sub(f.value);
                    f
                })
                .collect(),
        ),
        ExprKind::Except { target, updates } => substitute_at_except(*target, updates, replacement),
        ExprKind::Junction { kind, items } => ExprKind::Junction {
            kind,
            items: items
                .into_iter()
                .map(|mut i| {
                    i.operand = sub(i.operand);
                    i
                })
                .collect(),
        },
        ExprKind::Case { arms, other } => ExprKind::Case {
            arms: arms
                .into_iter()
                .map(|mut a| {
                    a.condition = sub(a.condition);
                    a.value = sub(a.value);
                    a
                })
                .collect(),
            other: other.map(|o| Box::new(sub(*o))),
        },
        other => substitute_at_scoped(other, replacement),
    }
}

fn substitute_at_except<'a>(
    target: Expr<'a>,
    updates: Vec<ExceptUpdate<'a>>,
    replacement: &Expr<'a>,
) -> ExprKind<'a> {
    // Do NOT substitute `@` inside nested `update.value`; only target & selector indices.
    let updates = updates
        .into_iter()
        .map(|mut u| {
            u.selectors = u
                .selectors
                .into_iter()
                .map(|s| match s {
                    ExceptSelector::Index { arguments, span } => ExceptSelector::Index {
                        arguments: arguments
                            .into_iter()
                            .map(|a| substitute_at(a, replacement))
                            .collect(),
                        span,
                    },
                    other @ ExceptSelector::Field { .. } => other,
                })
                .collect();
            u
        })
        .collect();
    ExprKind::Except {
        target: Box::new(substitute_at(target, replacement)),
        updates,
    }
}

fn substitute_at_bounds<'a>(bounds: Vec<Bound<'a>>, replacement: &Expr<'a>) -> Vec<Bound<'a>> {
    bounds
        .into_iter()
        .map(|mut b| {
            b.domain = substitute_at(b.domain, replacement);
            b
        })
        .collect()
}

fn substitute_at_scoped<'a>(kind: ExprKind<'a>, replacement: &Expr<'a>) -> ExprKind<'a> {
    match kind {
        ExprKind::Let { definitions, body } => substitute_at_let(definitions, *body, replacement),
        ExprKind::Quantifier {
            kind,
            bindings,
            body,
        } => ExprKind::Quantifier {
            kind,
            bindings: match bindings {
                QuantifierBindings::Bounded(bounds) => {
                    QuantifierBindings::Bounded(substitute_at_bounds(bounds, replacement))
                }
                other @ QuantifierBindings::Unbounded(_) => other,
            },
            body: Box::new(substitute_at(*body, replacement)),
        },
        ExprKind::SetFilter {
            mut bound,
            predicate,
        } => {
            bound.domain = substitute_at(bound.domain, replacement);
            ExprKind::SetFilter {
                bound,
                predicate: Box::new(substitute_at(*predicate, replacement)),
            }
        }
        ExprKind::SetMap { element, bounds } => ExprKind::SetMap {
            element: Box::new(substitute_at(*element, replacement)),
            bounds: substitute_at_bounds(bounds, replacement),
        },
        ExprKind::Function { bounds, body } => ExprKind::Function {
            bounds: substitute_at_bounds(bounds, replacement),
            body: Box::new(substitute_at(*body, replacement)),
        },
        ExprKind::Choose {
            binder,
            domain,
            predicate,
        } => ExprKind::Choose {
            binder,
            domain: domain.map(|d| Box::new(substitute_at(*d, replacement))),
            predicate: Box::new(substitute_at(*predicate, replacement)),
        },
        other => other,
    }
}

fn substitute_at_let<'a>(
    definitions: Vec<diodor_syntax::LocalDefinition<'a>>,
    body: Expr<'a>,
    replacement: &Expr<'a>,
) -> ExprKind<'a> {
    let definitions = definitions
        .into_iter()
        .map(|mut d| {
            match &mut d.kind {
                diodor_syntax::LocalDefinitionKind::Operator { body: b, .. } => {
                    *b = substitute_at(b.clone(), replacement);
                }
                diodor_syntax::LocalDefinitionKind::Function {
                    bounds, body: b, ..
                } => {
                    for bound in bounds {
                        bound.domain = substitute_at(bound.domain.clone(), replacement);
                    }
                    *b = substitute_at(b.clone(), replacement);
                }
                _ => {}
            }
            d
        })
        .collect();
    ExprKind::Let {
        definitions,
        body: Box::new(substitute_at(body, replacement)),
    }
}

fn expr_uses_at_shallow(expr: &Expr<'_>) -> bool {
    match &expr.kind {
        ExprKind::At => true,
        ExprKind::Except { target, .. } => expr_uses_at_shallow(target),
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_uses_at_shallow(inner),
        ExprKind::Binary { left, right, .. } => {
            expr_uses_at_shallow(left) || expr_uses_at_shallow(right)
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_uses_at_shallow(condition)
                || expr_uses_at_shallow(then_branch)
                || expr_uses_at_shallow(else_branch)
        }
        ExprKind::Call { arguments, .. }
        | ExprKind::GlobalCall { arguments, .. }
        | ExprKind::Tuple(arguments)
        | ExprKind::Set(arguments) => arguments.iter().any(expr_uses_at_shallow),
        ExprKind::Index { target, arguments } => {
            expr_uses_at_shallow(target) || arguments.iter().any(expr_uses_at_shallow)
        }
        ExprKind::Record(fields) => fields.iter().any(|f| expr_uses_at_shallow(&f.value)),
        ExprKind::Junction { items, .. } => items.iter().any(|i| expr_uses_at_shallow(&i.operand)),
        _ => false,
    }
}

fn expr_mentions_ident(expr: &Expr<'_>, needle: &str) -> bool {
    match &expr.kind {
        ExprKind::Identifier(n) => *n == needle,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_mentions_ident(inner, needle),
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_ident(left, needle) || expr_mentions_ident(right, needle)
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_mentions_ident(condition, needle)
                || expr_mentions_ident(then_branch, needle)
                || expr_mentions_ident(else_branch, needle)
        }
        ExprKind::Call { arguments, .. }
        | ExprKind::GlobalCall { arguments, .. }
        | ExprKind::Tuple(arguments)
        | ExprKind::Set(arguments) => arguments.iter().any(|a| expr_mentions_ident(a, needle)),
        ExprKind::Index { target, arguments } => {
            expr_mentions_ident(target, needle)
                || arguments.iter().any(|a| expr_mentions_ident(a, needle))
        }
        ExprKind::Record(fields) => fields.iter().any(|f| expr_mentions_ident(&f.value, needle)),
        ExprKind::Junction { items, .. } => items
            .iter()
            .any(|i| expr_mentions_ident(&i.operand, needle)),
        ExprKind::Let { definitions, body } => {
            definitions.iter().any(|d| match &d.kind {
                diodor_syntax::LocalDefinitionKind::Operator { body: b, .. } => {
                    expr_mentions_ident(b, needle)
                }
                _ => false,
            }) || expr_mentions_ident(body, needle)
        }
        _ => false,
    }
}
