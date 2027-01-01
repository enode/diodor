//! Expression-level rewriting for flattened 1D and 2D function state variables.

use diodor_syntax::{
    Binder, Bound, CaseArm, ExceptSelector, ExceptUpdate, Expr, ExprKind, JunctionItem,
    LocalDefinition, LocalDefinitionKind, Operator, OperatorKind, OperatorName, QuantifierBindings,
    QuantifierKind, RecordField, Span,
};
use diodor_values::Value;

use super::plan::{DomainSpec, MAX_TEMP_KEYS, OrigVarMapping};
use super::rewrite::{
    LexicalEntry, MAX_FORALL_UNROLL, MAX_INLINE_DEPTH, RewriteError, RewriteResult, Rewriter,
    is_pure_no_effects, make_and_junction, make_eq, make_let_single, make_or_junction,
    strip_groups,
};

fn clone_leaf_expr<'a, 'p: 'a>(expr: &Expr<'p>) -> Option<Expr<'a>> {
    let kind = match &expr.kind {
        ExprKind::Boolean(b) => ExprKind::Boolean(*b),
        ExprKind::Int(n) => ExprKind::Int(*n),
        ExprKind::Integer(s) => ExprKind::Integer(s),
        ExprKind::Decimal(s) => ExprKind::Decimal(s),
        ExprKind::String(s) => ExprKind::String(std::sync::Arc::clone(s)),
        ExprKind::ConstSlot { slot, cost } => ExprKind::ConstSlot {
            slot: *slot,
            cost: *cost,
        },
        ExprKind::At => ExprKind::At,
        ExprKind::OperatorArgument(op) => ExprKind::OperatorArgument(*op),
        _ => return None,
    };
    Some(Expr {
        kind,
        span: expr.span,
    })
}

impl<'a, 'm, 'p> Rewriter<'a, 'm, 'p>
where
    'm: 'a,
    'p: 'a,
{
    pub(super) fn rewrite_expr(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        if let Some(leaf) = clone_leaf_expr(expr) {
            return Ok(leaf);
        }
        let span = expr.span;
        match &expr.kind {
            ExprKind::StateRead { name, slot } => self.rewrite_var_read(name, Some(*slot), span),
            ExprKind::Identifier(name) => self.rewrite_var_read(name, None, span),
            ExprKind::GlobalRead { name, slot } => self.rewrite_global_read(name, *slot, span),
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.rewrite_global_call(*name, *slot, arguments, span),
            ExprKind::Call { name, arguments } => self.rewrite_plain_call(*name, arguments, span),
            ExprKind::Index { target, arguments } => self.rewrite_index(target, arguments, span),
            ExprKind::Prefix { operator, operand } => self.rewrite_prefix(*operator, operand, span),
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.rewrite_binary(left, *operator, right, span),
            ExprKind::Postfix { operator, operand } => {
                self.rewrite_postfix(*operator, operand, span)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.rewrite_if(condition, then_branch, else_branch, span),
            ExprKind::Quantifier {
                kind,
                bindings,
                body,
            } => self.rewrite_quantifier(*kind, bindings, body, span),
            _ => self.rewrite_compound(expr),
        }
    }

    fn rewrite_var_read(
        &mut self,
        name: &'p str,
        hint: Option<usize>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if let Some(entry) = self.lookup_local(name).cloned() {
            return Ok(match entry {
                LexicalEntry::Const(val) => self.expr_from_value(&val, span),
                LexicalEntry::Dynamic => Expr {
                    kind: ExprKind::Identifier(name),
                    span,
                },
            });
        }
        if let Some(orig_slot) = self.resolve_orig_var(name, hint) {
            return match &self.plan.orig_to_phys[orig_slot] {
                OrigVarMapping::Direct { phys_slot } => Ok(self.phys_state_read(*phys_slot, span)),
                OrigVarMapping::Flat1D { .. } | OrigVarMapping::Flat2D { .. } => {
                    Err(RewriteError::DisqualifyVar(orig_slot))
                }
            };
        }
        Ok(Expr {
            kind: ExprKind::Identifier(name),
            span,
        })
    }

    fn rewrite_global_read(
        &mut self,
        name: &'p str,
        slot: usize,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if let Some(entry) = self.lookup_local(name).cloned() {
            return Ok(match entry {
                LexicalEntry::Const(val) => self.expr_from_value(&val, span),
                LexicalEntry::Dynamic => Expr {
                    kind: ExprKind::Identifier(name),
                    span,
                },
            });
        }
        if self.orig_env.constant(name).is_none() {
            if self.inline_depth < MAX_INLINE_DEPTH
                && let Some((params, body)) = self.orig_env.resolved_definition(name, Some(slot))
                && params.is_empty()
                && self.expr_mentions_flattened(body, 0)
            {
                self.inline_depth += 1;
                let res = self.rewrite_expr(body);
                self.inline_depth -= 1;
                return res;
            }
            self.queue_global(slot, name);
        }
        Ok(Expr {
            kind: ExprKind::GlobalRead { name, slot },
            span,
        })
    }

    fn rewrite_global_call(
        &mut self,
        name: diodor_syntax::Name<'p>,
        slot: usize,
        arguments: &'m [Expr<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if self.lookup_local(name.text).is_none()
            && self.inline_depth < MAX_INLINE_DEPTH
            && let Some((params, body)) = self.orig_env.resolved_definition(name.text, Some(slot))
            && params.len() == arguments.len()
            && params
                .iter()
                .all(|p| matches!(p, diodor_eval::Parameter::Value(_)))
            && self.expr_mentions_flattened(body, 0)
            && !arguments.iter().any(|argument| self.branches(argument))
            && let Some(const_args) = self.try_eval_const_args(arguments)
        {
            return self.inline_const_call(params, body, const_args);
        }
        if self.lookup_local(name.text).is_none() {
            self.queue_global(slot, name.text);
        }
        let rewritten_args = arguments
            .iter()
            .map(|a| self.rewrite_expr(a))
            .collect::<RewriteResult<Vec<_>>>()?;
        Ok(Expr {
            kind: ExprKind::GlobalCall {
                name,
                slot,
                arguments: rewritten_args,
            },
            span,
        })
    }

    fn rewrite_plain_call(
        &mut self,
        name: diodor_syntax::Name<'p>,
        arguments: &'m [Expr<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let rewritten_args = arguments
            .iter()
            .map(|a| self.rewrite_expr(a))
            .collect::<RewriteResult<Vec<_>>>()?;
        Ok(Expr {
            kind: ExprKind::Call {
                name,
                arguments: rewritten_args,
            },
            span,
        })
    }

    pub(super) fn try_eval_const_args(&self, arguments: &'m [Expr<'p>]) -> Option<Vec<Value>> {
        arguments
            .iter()
            .map(|a| self.eval_const_orig(a))
            .collect::<Option<Vec<_>>>()
    }

    fn inline_const_call(
        &mut self,
        params: &'m [diodor_eval::Parameter<'p>],
        body: &'m Expr<'p>,
        const_args: Vec<Value>,
    ) -> RewriteResult<Expr<'a>> {
        let mark = self.locals.len();
        for (param, val) in params.iter().zip(const_args) {
            let diodor_eval::Parameter::Value(pname) = *param else {
                self.locals.truncate(mark);
                return Err(RewriteError::Abort);
            };
            self.locals.push((pname, LexicalEntry::Const(val)));
        }
        self.inline_depth += 1;
        let res = self.rewrite_expr(body);
        self.inline_depth -= 1;
        self.locals.truncate(mark);
        res
    }

    fn rewrite_index(
        &mut self,
        target: &'m Expr<'p>,
        arguments: &'m [Expr<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let stripped = strip_groups(target);
        // Check 2D index: v[k1][k2]
        if let [k2] = arguments
            && let ExprKind::Index {
                target: inner_target,
                arguments: inner_args,
            } = &stripped.kind
            && let [k1] = inner_args.as_slice()
            && let Some(orig_slot) = self.match_var_expr(inner_target)
            && matches!(
                self.plan.orig_to_phys[orig_slot],
                OrigVarMapping::Flat2D { .. }
            )
        {
            return self.rewrite_2d_read(orig_slot, k1, k2, span);
        }
        // Check 1D index: v[k]
        if let [k1] = arguments
            && let Some(orig_slot) = self.match_var_expr(stripped)
        {
            match &self.plan.orig_to_phys[orig_slot] {
                OrigVarMapping::Flat1D { .. } => return self.rewrite_1d_read(orig_slot, k1, span),
                OrigVarMapping::Flat2D { .. } => {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                }
                OrigVarMapping::Direct { .. } => {}
            }
        }
        let target_rw = self.rewrite_expr(target)?;
        let args_rw = arguments
            .iter()
            .map(|a| self.rewrite_expr(a))
            .collect::<RewriteResult<Vec<_>>>()?;
        Ok(Expr {
            kind: ExprKind::Index {
                target: Box::new(target_rw),
                arguments: args_rw,
            },
            span,
        })
    }

    pub(super) fn match_var_expr(&self, expr: &'m Expr<'p>) -> Option<usize> {
        match &strip_groups(expr).kind {
            ExprKind::StateRead { name, slot } => self.resolve_orig_var(name, Some(*slot)),
            ExprKind::Identifier(name) => self.resolve_orig_var(name, None),
            _ => None,
        }
    }

    fn rewrite_1d_read(
        &mut self,
        orig_slot: usize,
        key_expr: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let OrigVarMapping::Flat1D { dom1, phys_slots } = self.plan.orig_to_phys[orig_slot].clone()
        else {
            return Err(RewriteError::Abort);
        };
        if let Some(key_val) = self.eval_const_orig(key_expr) {
            if let Some(idx) = dom1.lookup_key(&key_val, self.native) {
                return Ok(self.phys_state_read(phys_slots[idx], span));
            }
            let key_rw = self.expr_from_value(&key_val, key_expr.span);
            return Ok(self.make_domain_error_index(&dom1, key_rw, span));
        }
        let key_rw = self.rewrite_expr(key_expr)?;
        self.build_dynamic_1d_read(&dom1, &phys_slots, key_rw, span)
    }

    fn build_dynamic_1d_read(
        &mut self,
        dom: &DomainSpec,
        phys_slots: &[usize],
        key_rw: Expr<'a>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let simple = matches!(
            key_rw.kind,
            ExprKind::Identifier(_) | ExprKind::StateRead { .. } | ExprKind::ConstSlot { .. }
        );
        if simple {
            let chain = self.build_if_chain_slots(dom, phys_slots, &key_rw, span);
            return Ok(chain);
        }
        let temp_name = self.alloc_temp_key()?;
        let key_ref = Expr {
            kind: ExprKind::Identifier(temp_name),
            span: key_rw.span,
        };
        let chain = self.build_if_chain_slots(dom, phys_slots, &key_ref, span);
        self.temp_key_depth -= 1;
        Ok(make_let_single(temp_name, key_rw, chain, span))
    }

    fn build_if_chain_slots(
        &mut self,
        dom: &DomainSpec,
        phys_slots: &[usize],
        key_ref: &Expr<'a>,
        span: Span,
    ) -> Expr<'a> {
        let mut acc = self.make_domain_error_index(dom, key_ref.clone(), span);
        for (idx, key_val) in dom.keys.iter().enumerate().rev() {
            let cond = make_eq(key_ref.clone(), self.expr_from_value(key_val, span), span);
            let then_branch = self.phys_state_read(phys_slots[idx], span);
            acc = Expr {
                kind: ExprKind::If {
                    condition: Box::new(cond),
                    then_branch: Box::new(then_branch),
                    else_branch: Box::new(acc),
                },
                span,
            };
        }
        acc
    }

    fn rewrite_2d_read(
        &mut self,
        orig_slot: usize,
        k1_expr: &'m Expr<'p>,
        k2_expr: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let OrigVarMapping::Flat2D {
            dom1,
            dom2,
            phys_slots,
        } = self.plan.orig_to_phys[orig_slot].clone()
        else {
            return Err(RewriteError::Abort);
        };
        let n = dom2.keys.len();
        match (self.eval_const_orig(k1_expr), self.eval_const_orig(k2_expr)) {
            (Some(v1), Some(v2)) => {
                let Some(i) = dom1.lookup_key(&v1, self.native) else {
                    let k1_rw = self.expr_from_value(&v1, k1_expr.span);
                    return Ok(self.make_domain_error_index(&dom1, k1_rw, span));
                };
                let Some(j) = dom2.lookup_key(&v2, self.native) else {
                    let k2_rw = self.expr_from_value(&v2, k2_expr.span);
                    return Ok(self.make_domain_error_index(&dom2, k2_rw, span));
                };
                Ok(self.phys_state_read(phys_slots[i * n + j], span))
            }
            (Some(v1), None) => {
                let Some(i) = dom1.lookup_key(&v1, self.native) else {
                    let k1_rw = self.expr_from_value(&v1, k1_expr.span);
                    return Ok(self.make_domain_error_index(&dom1, k1_rw, span));
                };
                let k2_rw = self.rewrite_expr(k2_expr)?;
                self.build_dynamic_1d_read(&dom2, &phys_slots[i * n..(i + 1) * n], k2_rw, span)
            }
            (None, Some(v2)) => {
                let k1_rw = self.rewrite_expr(k1_expr)?;
                let Some(j) = dom2.lookup_key(&v2, self.native) else {
                    let k2_rw = self.expr_from_value(&v2, k2_expr.span);
                    let err2 = self.make_domain_error_index(&dom2, k2_rw, span);
                    return self.build_dynamic_k1_dispatch(&dom1, k1_rw, |_| err2.clone(), span);
                };
                let col_slots: Vec<usize> = (0..dom1.keys.len())
                    .map(|i| phys_slots[i * n + j])
                    .collect();
                self.build_dynamic_1d_read(&dom1, &col_slots, k1_rw, span)
            }
            (None, None) => {
                let k1_rw = self.rewrite_expr(k1_expr)?;
                let k2_rw = self.rewrite_expr(k2_expr)?;
                self.build_dynamic_2d_read(&dom1, &dom2, &phys_slots, (k1_rw, k2_rw), span)
            }
        }
    }

    fn build_dynamic_2d_read(
        &mut self,
        dom1: &DomainSpec,
        dom2: &DomainSpec,
        phys_slots: &[usize],
        (k1_rw, k2_rw): (Expr<'a>, Expr<'a>),
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let n = dom2.keys.len();
        let t2 = self.alloc_temp_key()?;
        let k2_ref = Expr {
            kind: ExprKind::Identifier(t2),
            span: k2_rw.span,
        };
        let t1 = self.alloc_temp_key()?;
        let k1_ref = Expr {
            kind: ExprKind::Identifier(t1),
            span: k1_rw.span,
        };
        let mut outer = self.make_domain_error_index(dom1, k1_ref.clone(), span);
        for (i, v1) in dom1.keys.iter().enumerate().rev() {
            let inner =
                self.build_if_chain_slots(dom2, &phys_slots[i * n..(i + 1) * n], &k2_ref, span);
            let cond = make_eq(k1_ref.clone(), self.expr_from_value(v1, span), span);
            outer = Expr {
                kind: ExprKind::If {
                    condition: Box::new(cond),
                    then_branch: Box::new(inner),
                    else_branch: Box::new(outer),
                },
                span,
            };
        }
        self.temp_key_depth -= 2;
        let with_k2 = make_let_single(t2, k2_rw, outer, span);
        Ok(make_let_single(t1, k1_rw, with_k2, span))
    }

    fn build_dynamic_k1_dispatch(
        &mut self,
        dom1: &DomainSpec,
        k1_rw: Expr<'a>,
        mut branch: impl FnMut(usize) -> Expr<'a>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let t1 = self.alloc_temp_key()?;
        let k1_ref = Expr {
            kind: ExprKind::Identifier(t1),
            span: k1_rw.span,
        };
        let mut acc = self.make_domain_error_index(dom1, k1_ref.clone(), span);
        for (i, v1) in dom1.keys.iter().enumerate().rev() {
            let cond = make_eq(k1_ref.clone(), self.expr_from_value(v1, span), span);
            acc = Expr {
                kind: ExprKind::If {
                    condition: Box::new(cond),
                    then_branch: Box::new(branch(i)),
                    else_branch: Box::new(acc),
                },
                span,
            };
        }
        self.temp_key_depth -= 1;
        Ok(make_let_single(t1, k1_rw, acc, span))
    }

    pub(super) fn alloc_temp_key(&mut self) -> RewriteResult<&'a str> {
        if self.temp_key_depth >= MAX_TEMP_KEYS {
            return Err(RewriteError::Abort);
        }
        let name = self.plan.temp_key_names[self.temp_key_depth].as_str();
        self.temp_key_depth += 1;
        Ok(name)
    }

    fn make_domain_error_index(
        &mut self,
        dom: &DomainSpec,
        key_rw: Expr<'a>,
        span: Span,
    ) -> Expr<'a> {
        let dummy = self.expr_from_value(&dom.dummy_fn, span);
        Expr {
            kind: ExprKind::Index {
                target: Box::new(dummy),
                arguments: vec![key_rw],
            },
            span,
        }
    }

    fn rewrite_prefix(
        &mut self,
        operator: Operator<'p>,
        operand: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if operator.kind == OperatorKind::Domain {
            if let Some(orig_slot) = self.match_var_expr(operand) {
                match &self.plan.orig_to_phys[orig_slot] {
                    OrigVarMapping::Flat1D { dom1, .. } | OrigVarMapping::Flat2D { dom1, .. } => {
                        let dom_val = dom1.domain_val.clone();
                        return Ok(self.expr_from_value(&dom_val, span));
                    }
                    OrigVarMapping::Direct { .. } => {}
                }
            }
            if let ExprKind::Index { target, arguments } = &strip_groups(operand).kind
                && let [k1] = arguments.as_slice()
                && let Some(orig_slot) = self.match_var_expr(target)
                && let OrigVarMapping::Flat2D { dom1, dom2, .. } =
                    self.plan.orig_to_phys[orig_slot].clone()
            {
                if let Some(v1) = self.eval_const_orig(k1) {
                    if dom1.lookup_key(&v1, self.native).is_some() {
                        return Ok(self.expr_from_value(&dom2.domain_val, span));
                    }
                    let k1_rw = self.expr_from_value(&v1, k1.span);
                    return Ok(self.make_domain_error_index(&dom1, k1_rw, span));
                }
                let k1_rw = self.rewrite_expr(k1)?;
                let dom2_expr = self.expr_from_value(&dom2.domain_val, span);
                return self.build_dynamic_k1_dispatch(&dom1, k1_rw, |_| dom2_expr.clone(), span);
            }
        }
        if matches!(
            operator.kind,
            OperatorKind::Enabled | OperatorKind::Always | OperatorKind::Eventually
        ) && self.expr_mentions_flattened(operand, 0)
        {
            return Err(RewriteError::Abort);
        }
        let op_rw = self.rewrite_expr(operand)?;
        Ok(Expr {
            kind: ExprKind::Prefix {
                operator,
                operand: Box::new(op_rw),
            },
            span,
        })
    }

    fn rewrite_binary(
        &mut self,
        left: &'m Expr<'p>,
        operator: Operator<'p>,
        right: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if operator.kind == OperatorKind::In
            && let Some(orig_slot) = self.match_var_expr(left)
            && self.plan.orig_to_phys[orig_slot].is_flattened()
        {
            return self.rewrite_func_set_membership(orig_slot, right, span);
        }
        if let Some(folded) = self.try_fold_const_binary(left, operator.kind, right) {
            return Ok(Expr {
                kind: ExprKind::Boolean(folded),
                span,
            });
        }
        let left_rw = self.rewrite_expr(left)?;
        let right_rw = self.rewrite_expr(right)?;
        if operator.kind == OperatorKind::NotEqual
            && matches!(
                (&left_rw.kind, &right_rw.kind),
                (ExprKind::StateRead { slot: a, .. }, ExprKind::StateRead { slot: b, .. }) if a == b
            )
        {
            return Ok(Expr {
                kind: ExprKind::Boolean(false),
                span,
            });
        }
        Ok(Expr {
            kind: ExprKind::Binary {
                left: Box::new(left_rw),
                operator,
                right: Box::new(right_rw),
            },
            span,
        })
    }

    fn try_fold_const_binary(
        &self,
        left: &'m Expr<'p>,
        op: OperatorKind,
        right: &'m Expr<'p>,
    ) -> Option<bool> {
        if !matches!(
            op,
            OperatorKind::Equal
                | OperatorKind::NotEqual
                | OperatorKind::In
                | OperatorKind::NotIn
                | OperatorKind::Less
                | OperatorKind::LessEqual
                | OperatorKind::Greater
                | OperatorKind::GreaterEqual
        ) {
            return None;
        }
        let lv = self.eval_const_orig(left)?;
        let rv = self.eval_const_orig(right)?;
        match op {
            OperatorKind::Equal => self.native.eq(&lv, &rv).ok(),
            OperatorKind::NotEqual => self.native.eq(&lv, &rv).ok().map(|b| !b),
            OperatorKind::In => self.native.contains(&rv, &lv).ok(),
            OperatorKind::NotIn => self.native.contains(&rv, &lv).ok().map(|b| !b),
            OperatorKind::Less => Some(lv.as_int()? < rv.as_int()?),
            OperatorKind::LessEqual => Some(lv.as_int()? <= rv.as_int()?),
            OperatorKind::Greater => Some(lv.as_int()? > rv.as_int()?),
            OperatorKind::GreaterEqual => Some(lv.as_int()? >= rv.as_int()?),
            _ => None,
        }
    }

    fn rewrite_func_set_membership(
        &mut self,
        orig_slot: usize,
        rhs: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let Some((dom1_expr, range1_expr)) = self.peel_func_set(rhs) else {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        };
        let Some(dom1_val) = self.eval_const_orig(dom1_expr) else {
            return Err(RewriteError::DisqualifyVar(orig_slot));
        };
        match self.plan.orig_to_phys[orig_slot].clone() {
            OrigVarMapping::Flat1D { dom1, phys_slots } => {
                if self.native.eq(&dom1_val, &dom1.domain_val).ok() != Some(true)
                    || !is_pure_no_effects(range1_expr, self.orig_env, 0)
                {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                }
                let range_rw = self.rewrite_expr(range1_expr)?;
                let conjuncts = phys_slots
                    .into_iter()
                    .map(|ps| make_in(self.phys_state_read(ps, span), range_rw.clone(), span))
                    .collect();
                Ok(make_and_junction(conjuncts, span))
            }
            OrigVarMapping::Flat2D {
                dom1,
                dom2,
                phys_slots,
            } => {
                if self.native.eq(&dom1_val, &dom1.domain_val).ok() != Some(true) {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                }
                let Some((dom2_expr, range2_expr)) = self.peel_func_set(range1_expr) else {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                };
                let Some(dom2_val) = self.eval_const_orig(dom2_expr) else {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                };
                if self.native.eq(&dom2_val, &dom2.domain_val).ok() != Some(true)
                    || !is_pure_no_effects(range2_expr, self.orig_env, 0)
                {
                    return Err(RewriteError::DisqualifyVar(orig_slot));
                }
                let range_rw = self.rewrite_expr(range2_expr)?;
                let conjuncts = phys_slots
                    .into_iter()
                    .map(|ps| make_in(self.phys_state_read(ps, span), range_rw.clone(), span))
                    .collect();
                Ok(make_and_junction(conjuncts, span))
            }
            OrigVarMapping::Direct { .. } => Err(RewriteError::Abort),
        }
    }

    fn peel_func_set(&self, expr: &'m Expr<'p>) -> Option<(&'m Expr<'p>, &'m Expr<'p>)> {
        let stripped = strip_groups(expr);
        if let ExprKind::FunctionSet { domain, range } = &stripped.kind {
            return Some((domain, range));
        }
        if let ExprKind::GlobalRead { name, slot } = &stripped.kind
            && self.lookup_local(name).is_none()
            && let Some((params, body)) = self.orig_env.resolved_definition(name, Some(*slot))
            && params.is_empty()
        {
            return self.peel_func_set(body);
        }
        None
    }

    fn rewrite_postfix(
        &mut self,
        operator: Operator<'p>,
        operand: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if operator.kind == OperatorKind::Prime
            && let Some(orig_slot) = self.match_var_expr(operand)
            && self.plan.orig_to_phys[orig_slot].is_flattened()
        {
            // Primed reads of flattened variables outside LHS assignment are disqualified.
            return Err(RewriteError::DisqualifyVar(orig_slot));
        }
        let op_rw = self.rewrite_expr(operand)?;
        Ok(Expr {
            kind: ExprKind::Postfix {
                operator,
                operand: Box::new(op_rw),
            },
            span,
        })
    }

    fn rewrite_if(
        &mut self,
        condition: &'m Expr<'p>,
        then_branch: &'m Expr<'p>,
        else_branch: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if let Some(val) = self.eval_const_orig(condition)
            && let Some(b) = val.as_bool()
        {
            return self.rewrite_expr(if b { then_branch } else { else_branch });
        }
        let cond_rw = self.rewrite_expr(condition)?;
        let then_rw = self.rewrite_expr(then_branch)?;
        let else_rw = self.rewrite_expr(else_branch)?;
        Ok(Expr {
            kind: ExprKind::If {
                condition: Box::new(cond_rw),
                then_branch: Box::new(then_rw),
                else_branch: Box::new(else_rw),
            },
            span,
        })
    }

    fn rewrite_quantifier(
        &mut self,
        kind: QuantifierKind,
        bindings: &'m QuantifierBindings<'p>,
        body: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        if matches!(kind, QuantifierKind::ForAll | QuantifierKind::Exists)
            && let QuantifierBindings::Bounded(bounds) = bindings
            && self.expr_mentions_flattened(body, 0)
            && let Some(unrolled) = self.try_unroll_quantifier(kind, bounds, body, span)?
        {
            return Ok(unrolled);
        }
        let mark = self.locals.len();
        let bindings_rw = match bindings {
            QuantifierBindings::Bounded(bounds) => {
                let mut out = Vec::with_capacity(bounds.len());
                for b in bounds {
                    let dom_rw = self.rewrite_expr(&b.domain)?;
                    out.push(Bound {
                        binder: b.binder.clone(),
                        domain: dom_rw,
                        span: b.span,
                    });
                }
                for b in bounds {
                    self.push_binder_dynamic(&b.binder);
                }
                QuantifierBindings::Bounded(out)
            }
            QuantifierBindings::Unbounded(names) => {
                for n in names {
                    self.locals.push((n.text, LexicalEntry::Dynamic));
                }
                QuantifierBindings::Unbounded(names.clone())
            }
        };
        let body_rw = self.rewrite_expr(body);
        self.locals.truncate(mark);
        Ok(Expr {
            kind: ExprKind::Quantifier {
                kind,
                bindings: bindings_rw,
                body: Box::new(body_rw?),
            },
            span,
        })
    }

    fn try_unroll_quantifier(
        &mut self,
        kind: QuantifierKind,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Option<Expr<'a>>> {
        let Some(instances) = self.enumerate_static_bounds(bounds, MAX_FORALL_UNROLL) else {
            return Ok(None);
        };
        let mut items = Vec::with_capacity(instances.len());
        for inst in instances {
            let mark = self.locals.len();
            for (name, val) in inst {
                self.locals.push((name, LexicalEntry::Const(val)));
            }
            let item = self.rewrite_expr(body);
            self.locals.truncate(mark);
            items.push(item?);
        }
        let joined = match kind {
            QuantifierKind::ForAll => make_and_junction(items, span),
            QuantifierKind::Exists => make_or_junction(items, span),
            QuantifierKind::TemporalForAll | QuantifierKind::TemporalExists => return Ok(None),
        };
        Ok(Some(joined))
    }

    pub(super) fn enumerate_static_bounds(
        &self,
        bounds: &'m [Bound<'p>],
        max_total: usize,
    ) -> Option<Vec<Vec<(&'p str, Value)>>> {
        let mut acc: Vec<Vec<(&'p str, Value)>> = vec![Vec::new()];
        for bound in bounds {
            let Binder::Names(names) = &bound.binder else {
                return None;
            };
            let elems = self.eval_const_domain(&bound.domain, max_total)?;
            for name in names {
                let next_len = acc.len().checked_mul(elems.len())?;
                if next_len > max_total {
                    return None;
                }
                let mut next = Vec::with_capacity(next_len);
                for prefix in &acc {
                    for elem in &elems {
                        let mut row = prefix.clone();
                        row.push((name.text, elem.clone()));
                        next.push(row);
                    }
                }
                acc = next;
            }
        }
        Some(acc)
    }

    fn rewrite_compound(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Group(inner) => Ok(Expr {
                kind: ExprKind::Group(Box::new(self.rewrite_expr(inner)?)),
                span,
            }),
            ExprKind::Tuple(items) => Ok(Expr {
                kind: ExprKind::Tuple(self.rewrite_expr_list(items)?),
                span,
            }),
            ExprKind::Set(items) => Ok(Expr {
                kind: ExprKind::Set(self.rewrite_expr_list(items)?),
                span,
            }),
            ExprKind::CartesianProduct { factors, operators } => Ok(Expr {
                kind: ExprKind::CartesianProduct {
                    factors: self.rewrite_expr_list(factors)?,
                    operators: operators.clone(),
                },
                span,
            }),
            ExprKind::Record(fields) => Ok(Expr {
                kind: ExprKind::Record(self.rewrite_fields(fields)?),
                span,
            }),
            ExprKind::RecordSet(fields) => Ok(Expr {
                kind: ExprKind::RecordSet(self.rewrite_fields(fields)?),
                span,
            }),
            ExprKind::FunctionSet { domain, range } => Ok(Expr {
                kind: ExprKind::FunctionSet {
                    domain: Box::new(self.rewrite_expr(domain)?),
                    range: Box::new(self.rewrite_expr(range)?),
                },
                span,
            }),
            ExprKind::Field { target, field } => Ok(Expr {
                kind: ExprKind::Field {
                    target: Box::new(self.rewrite_expr(target)?),
                    field: *field,
                },
                span,
            }),
            ExprKind::Junction { kind, items } => self.rewrite_junction(*kind, items, span),
            _ => self.rewrite_scoped_compound(expr),
        }
    }

    fn rewrite_junction(
        &mut self,
        kind: OperatorKind,
        items: &'m [JunctionItem<'p>],
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mut operands = Vec::with_capacity(items.len());
        for item in items {
            operands.push(self.rewrite_expr(&item.operand)?);
        }
        match kind {
            OperatorKind::And => Ok(make_and_junction(operands, span)),
            OperatorKind::Or => Ok(make_or_junction(operands, span)),
            _ => Ok(Expr {
                kind: ExprKind::Junction {
                    kind,
                    items: items
                        .iter()
                        .zip(operands)
                        .map(|(item, operand)| JunctionItem {
                            marker: item.marker,
                            operand,
                        })
                        .collect(),
                },
                span,
            }),
        }
    }

    fn rewrite_scoped_compound(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::SetFilter { bound, predicate } => {
                self.rewrite_set_filter(bound, predicate, span)
            }
            ExprKind::SetMap { element, bounds } => {
                let (bounds, element) = self.rewrite_bounds_and_body(bounds, element)?;
                Ok(Expr {
                    kind: ExprKind::SetMap {
                        element: Box::new(element),
                        bounds,
                    },
                    span,
                })
            }
            ExprKind::Function { bounds, body } => {
                let (bounds, body) = self.rewrite_bounds_and_body(bounds, body)?;
                Ok(Expr {
                    kind: ExprKind::Function {
                        bounds,
                        body: Box::new(body),
                    },
                    span,
                })
            }
            ExprKind::Choose {
                binder,
                domain,
                predicate,
            } => {
                let dom_rw = domain
                    .as_deref()
                    .map(|d| self.rewrite_expr(d))
                    .transpose()?
                    .map(Box::new);
                let mark = self.locals.len();
                self.push_binder_dynamic(binder);
                let pred_rw = self.rewrite_expr(predicate);
                self.locals.truncate(mark);
                Ok(Expr {
                    kind: ExprKind::Choose {
                        binder: binder.clone(),
                        domain: dom_rw,
                        predicate: Box::new(pred_rw?),
                    },
                    span,
                })
            }
            _ => self.rewrite_control_compound(expr),
        }
    }

    fn rewrite_set_filter(
        &mut self,
        bound: &'m Bound<'p>,
        predicate: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let domain = self.rewrite_expr(&bound.domain)?;
        let mark = self.locals.len();
        self.push_binder_dynamic(&bound.binder);
        let pred_rw = self.rewrite_expr(predicate);
        self.locals.truncate(mark);
        Ok(Expr {
            kind: ExprKind::SetFilter {
                bound: Box::new(Bound {
                    binder: bound.binder.clone(),
                    domain,
                    span: bound.span,
                }),
                predicate: Box::new(pred_rw?),
            },
            span,
        })
    }

    fn rewrite_control_compound(&mut self, expr: &'m Expr<'p>) -> RewriteResult<Expr<'a>> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::Case { arms, other } => {
                let mut arms_rw = Vec::with_capacity(arms.len());
                for arm in arms {
                    arms_rw.push(CaseArm {
                        condition: self.rewrite_expr(&arm.condition)?,
                        value: self.rewrite_expr(&arm.value)?,
                    });
                }
                let other_rw = other
                    .as_deref()
                    .map(|o| self.rewrite_expr(o))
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
            ExprKind::Except { target, updates } => Ok(Expr {
                kind: ExprKind::Except {
                    target: Box::new(self.rewrite_expr(target)?),
                    updates: self.rewrite_except_updates(updates)?,
                },
                span,
            }),
            ExprKind::Let { definitions, body } => self.rewrite_let(definitions, body, span),
            ExprKind::Lambda { parameters, body } => {
                let mark = self.locals.len();
                for p in parameters {
                    self.locals.push((p.text, LexicalEntry::Dynamic));
                }
                let body_rw = self.rewrite_expr(body);
                self.locals.truncate(mark);
                Ok(Expr {
                    kind: ExprKind::Lambda {
                        parameters: parameters.clone(),
                        body: Box::new(body_rw?),
                    },
                    span,
                })
            }
            _ => Err(RewriteError::Abort),
        }
    }

    pub(super) fn rewrite_let_defs(
        &mut self,
        definitions: &'m [LocalDefinition<'p>],
    ) -> RewriteResult<Vec<LocalDefinition<'a>>> {
        definitions
            .iter()
            .map(|def| self.rewrite_single_let_def(def))
            .collect()
    }

    fn rewrite_single_let_def(
        &mut self,
        def: &'m LocalDefinition<'p>,
    ) -> RewriteResult<LocalDefinition<'a>> {
        match &def.kind {
            LocalDefinitionKind::Recursive(sigs) => {
                for sig in sigs {
                    if let OperatorName::Named(n) = sig.name {
                        self.locals.push((n.text, LexicalEntry::Dynamic));
                    }
                }
                Ok(def.clone())
            }
            LocalDefinitionKind::Operator {
                name,
                parameters,
                local,
                body,
            } => {
                let inner_mark = self.locals.len();
                for p in parameters {
                    if let OperatorName::Named(n) = p.name {
                        self.locals.push((n.text, LexicalEntry::Dynamic));
                    }
                }
                let body_rw = self.rewrite_expr(body);
                self.locals.truncate(inner_mark);
                let body_rw = body_rw?;
                if let OperatorName::Named(n) = *name {
                    self.locals.push((n.text, LexicalEntry::Dynamic));
                }
                Ok(LocalDefinition {
                    kind: LocalDefinitionKind::Operator {
                        name: *name,
                        parameters: parameters.clone(),
                        local: *local,
                        body: body_rw,
                    },
                    span: def.span,
                })
            }
            LocalDefinitionKind::Function {
                name,
                bounds,
                local,
                body,
            } => {
                self.locals.push((name.text, LexicalEntry::Dynamic));
                let (bounds_rw, body_rw) = self.rewrite_bounds_and_body(bounds, body)?;
                Ok(LocalDefinition {
                    kind: LocalDefinitionKind::Function {
                        name: *name,
                        bounds: bounds_rw,
                        local: *local,
                        body: body_rw,
                    },
                    span: def.span,
                })
            }
            LocalDefinitionKind::Instance { .. } => Err(RewriteError::Abort),
        }
    }

    fn rewrite_let(
        &mut self,
        definitions: &'m [LocalDefinition<'p>],
        body: &'m Expr<'p>,
        span: Span,
    ) -> RewriteResult<Expr<'a>> {
        let mark = self.locals.len();
        let defs_rw = self.rewrite_let_defs(definitions);
        let body_rw = match defs_rw {
            Ok(defs) => self.rewrite_expr(body).map(|b| (defs, b)),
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

    fn rewrite_bounds_and_body(
        &mut self,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
    ) -> RewriteResult<(Vec<Bound<'a>>, Expr<'a>)> {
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
        let body_rw = self.rewrite_expr(body);
        self.locals.truncate(mark);
        Ok((bounds_rw, body_rw?))
    }

    fn rewrite_expr_list(&mut self, items: &'m [Expr<'p>]) -> RewriteResult<Vec<Expr<'a>>> {
        items.iter().map(|e| self.rewrite_expr(e)).collect()
    }

    fn rewrite_fields(
        &mut self,
        fields: &'m [RecordField<'p>],
    ) -> RewriteResult<Vec<RecordField<'a>>> {
        fields
            .iter()
            .map(|f| {
                Ok(RecordField {
                    name: f.name,
                    value: self.rewrite_expr(&f.value)?,
                })
            })
            .collect()
    }

    pub(super) fn rewrite_except_updates(
        &mut self,
        updates: &'m [ExceptUpdate<'p>],
    ) -> RewriteResult<Vec<ExceptUpdate<'a>>> {
        let mut out = Vec::with_capacity(updates.len());
        for u in updates {
            let selectors = self.rewrite_selectors(&u.selectors)?;
            let value = self.rewrite_expr(&u.value)?;
            out.push(ExceptUpdate {
                selectors,
                value,
                span: u.span,
            });
        }
        Ok(out)
    }

    pub(super) fn rewrite_selectors(
        &mut self,
        selectors: &'m [ExceptSelector<'p>],
    ) -> RewriteResult<Vec<ExceptSelector<'a>>> {
        selectors
            .iter()
            .map(|sel| match sel {
                ExceptSelector::Field { name, span } => Ok(ExceptSelector::Field {
                    name: *name,
                    span: *span,
                }),
                ExceptSelector::Index { arguments, span } => Ok(ExceptSelector::Index {
                    arguments: self.rewrite_expr_list(arguments)?,
                    span: *span,
                }),
            })
            .collect()
    }
}

fn make_in<'a>(left: Expr<'a>, right: Expr<'a>, span: Span) -> Expr<'a> {
    Expr {
        kind: ExprKind::Binary {
            left: Box::new(left),
            operator: Operator {
                kind: OperatorKind::In,
                text: "\\in",
                span,
            },
            right: Box::new(right),
        },
        span,
    }
}
