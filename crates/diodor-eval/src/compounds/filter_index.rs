use diodor_syntax::{
    Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, Span,
};
use diodor_values::{Enumeration, Kind, Native, Value, fast_hash_value};

use crate::environment::{Datum, Environment, Scope, Target};
use crate::error::Result;
use crate::{Parameter, Run, View};

const ADJ_CACHE_SIZE: usize = 64;
const ADJ_CACHE_MASK: usize = ADJ_CACHE_SIZE - 1;
const KEY_CACHE_SIZE: usize = 64;
const KEY_CACHE_MASK: usize = KEY_CACHE_SIZE - 1;

pub(crate) struct AdjIndexEntry {
    vertices: Value,
    edges: Value,
    target_first: bool,
    sample_key: Option<Value>,
    groups: Vec<(u64, Value, Value)>,
}

pub(crate) struct KeyFilterEntry {
    domain: Value,
    op_body_addr: usize,
    sample_key: Option<Value>,
    groups: Vec<(u64, Value, Value)>,
}

#[derive(Clone, Copy)]
enum EdgeFilterPattern<'ast, 'src> {
    Single {
        target_expr: &'ast Expr<'src>,
        edges_expr: &'ast Expr<'src>,
        target_first: bool,
    },
    Multi {
        sources_expr: &'ast Expr<'src>,
        edges_expr: &'ast Expr<'src>,
        target_first: bool,
    },
}

#[derive(Clone, Copy)]
struct KeyFilterPattern<'ast, 'src> {
    op_name: &'src str,
    op_slot: usize,
    target_expr: &'ast Expr<'src>,
}

fn strip_groups<'a, 'src>(mut expr: &'a Expr<'src>) -> &'a Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

fn is_ident(expr: &Expr<'_>, name: &str) -> bool {
    matches!(&strip_groups(expr).kind, ExprKind::Identifier(n) if *n == name)
}

fn expr_mentions_var(expr: &Expr<'_>, var: &str, depth: usize) -> bool {
    if depth > 8 {
        return true;
    }
    match &expr.kind {
        ExprKind::Identifier(n) => *n == var,
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. }
        | ExprKind::StateRead { .. }
        | ExprKind::GlobalRead { .. }
        | ExprKind::At => false,
        ExprKind::Group(inner)
        | ExprKind::Field { target: inner, .. }
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. } => expr_mentions_var(inner, var, depth + 1),
        ExprKind::Binary { left, right, .. } => {
            expr_mentions_var(left, var, depth + 1) || expr_mentions_var(right, var, depth + 1)
        }
        ExprKind::Index { target, arguments } => {
            expr_mentions_var(target, var, depth + 1)
                || arguments
                    .iter()
                    .any(|a| expr_mentions_var(a, var, depth + 1))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .any(|item| expr_mentions_var(item, var, depth + 1)),
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => arguments
            .iter()
            .any(|a| expr_mentions_var(a, var, depth + 1)),
        _ => true,
    }
}

fn match_edge_filter_single<'ast, 'src>(
    left: &'ast Expr<'src>,
    right: &'ast Expr<'src>,
    var: &str,
) -> Option<EdgeFilterPattern<'ast, 'src>> {
    let ExprKind::Tuple(items) = &strip_groups(left).kind else {
        return None;
    };
    let [first, second] = items.as_slice() else {
        return None;
    };
    if expr_mentions_var(right, var, 0) {
        return None;
    }
    if is_ident(second, var) && !expr_mentions_var(first, var, 0) {
        return Some(EdgeFilterPattern::Single {
            target_expr: first,
            edges_expr: right,
            target_first: true,
        });
    }
    if is_ident(first, var) && !expr_mentions_var(second, var, 0) {
        return Some(EdgeFilterPattern::Single {
            target_expr: second,
            edges_expr: right,
            target_first: false,
        });
    }
    None
}

fn match_edge_filter<'ast, 'src>(
    predicate: &'ast Expr<'src>,
    var: &str,
) -> Option<EdgeFilterPattern<'ast, 'src>> {
    match &strip_groups(predicate).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::In => match_edge_filter_single(left, right, var),
        ExprKind::Quantifier {
            kind: QuantifierKind::Exists,
            bindings: QuantifierBindings::Bounded(bounds),
            body,
        } => {
            let [bound] = bounds.as_slice() else {
                return None;
            };
            let Binder::Names(names) = &bound.binder else {
                return None;
            };
            let [src_var] = names.as_slice() else {
                return None;
            };
            if src_var.text == var || expr_mentions_var(&bound.domain, var, 0) {
                return None;
            }
            let ExprKind::Binary {
                left,
                operator,
                right,
            } = &strip_groups(body).kind
            else {
                return None;
            };
            if operator.kind != OperatorKind::In
                || expr_mentions_var(right, var, 0)
                || expr_mentions_var(right, src_var.text, 0)
            {
                return None;
            }
            let ExprKind::Tuple(items) = &strip_groups(left).kind else {
                return None;
            };
            let [first, second] = items.as_slice() else {
                return None;
            };
            if is_ident(first, src_var.text) && is_ident(second, var) {
                return Some(EdgeFilterPattern::Multi {
                    sources_expr: &bound.domain,
                    edges_expr: right,
                    target_first: true,
                });
            }
            if is_ident(first, var) && is_ident(second, src_var.text) {
                return Some(EdgeFilterPattern::Multi {
                    sources_expr: &bound.domain,
                    edges_expr: right,
                    target_first: false,
                });
            }
            None
        }
        _ => None,
    }
}

fn match_key_filter<'ast, 'src>(
    predicate: &'ast Expr<'src>,
    var: &str,
    env: &Environment<'ast, 'src>,
    view: View<'_, 'ast, 'src>,
) -> Option<KeyFilterPattern<'ast, 'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_groups(predicate).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let check_op = |e: &'ast Expr<'src>| {
        let ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } = &strip_groups(e).kind
        else {
            return None;
        };
        let [arg] = arguments.as_slice() else {
            return None;
        };
        if !is_ident(arg, var) || view.has_local(name.text) {
            return None;
        }
        let binding = env.global_slot(name.text, *slot)?;
        if binding.constant.is_some() || !binding.is_pure || !binding.pure_state_independent {
            return None;
        }
        let op = binding.operator.as_ref()?;
        let Target::Definition { parameters, .. } = op.target else {
            return None;
        };
        (parameters.len() == 1 && matches!(parameters.iter().next(), Some(Parameter::Value(_))))
            .then_some((name.text, *slot))
    };
    if let Some((op_name, op_slot)) = check_op(left)
        && !expr_mentions_var(right, var, 0)
    {
        return Some(KeyFilterPattern {
            op_name,
            op_slot,
            target_expr: right,
        });
    }
    if let Some((op_name, op_slot)) = check_op(right)
        && !expr_mentions_var(left, var, 0)
    {
        return Some(KeyFilterPattern {
            op_name,
            op_slot,
            target_expr: left,
        });
    }
    None
}

fn adj_cache_idx(vertices: &Value, edges: &Value, target_first: bool) -> usize {
    let h = fast_hash_value(vertices)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(fast_hash_value(edges).wrapping_mul(0x517c_c1b7_2722_0a95))
        ^ u64::from(target_first);
    let mask = u64::try_from(ADJ_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

fn build_adj_index(
    vertices: &Value,
    edges: &Value,
    target_first: bool,
    span: Span,
    native: Native<'_>,
) -> Option<AdjIndexEntry> {
    if vertices.kind() != Kind::Set
        || edges.kind() != Kind::Set
        || vertices.interval_bounds().is_some()
        || edges.interval_bounds().is_some()
    {
        return None;
    }
    let mut raw_groups: Vec<(u64, Value, Vec<Value>)> = Vec::new();
    let mut sample_key: Option<Value> = None;
    let mut first_edge_kind: Option<Kind> = None;
    for edge in native.enumerate(edges, Enumeration::Stored).ok()? {
        if edge.kind() != Kind::Tuple {
            return None;
        }
        let items = crate::builtins::tuple_items(&edge, span).ok()?;
        let [a, b] = items.as_ref() else {
            return None;
        };
        let (key, neighbor) = if target_first { (a, b) } else { (b, a) };
        if let Some(expected) = first_edge_kind {
            if key.kind() != expected {
                return None;
            }
        } else {
            first_edge_kind = Some(key.kind());
            sample_key = Some(key.clone());
        }
        if !native.contains(vertices, neighbor).ok()? {
            continue;
        }
        let kh = fast_hash_value(key);
        if let Some((_, _, bucket)) = raw_groups
            .iter_mut()
            .find(|(h, k, _)| *h == kh && native.eq(k, key).unwrap_or(false))
        {
            if !bucket
                .iter()
                .any(|u| native.eq(u, neighbor).unwrap_or(false))
            {
                bucket.push(neighbor.clone());
            }
        } else {
            raw_groups.push((kh, key.clone(), vec![neighbor.clone()]));
        }
    }
    let groups = raw_groups
        .into_iter()
        .map(|(h, k, vals)| (h, k, Value::set(vals)))
        .collect();
    Some(AdjIndexEntry {
        vertices: vertices.clone(),
        edges: edges.clone(),
        target_first,
        sample_key,
        groups,
    })
}

fn probe_adj_entry(entry: &AdjIndexEntry, target: &Value, native: Native<'_>) -> Option<Value> {
    if let Some(sample) = &entry.sample_key
        && native.eq(sample, target).is_err()
    {
        return None;
    }
    let th = fast_hash_value(target);
    for (h, k, set) in &entry.groups {
        if *h == th && native.eq(k, target).ok()? {
            return Some(set.clone());
        }
    }
    Some(Value::empty_set())
}

fn probe_adj_multi(entry: &AdjIndexEntry, sources: &Value, native: Native<'_>) -> Option<Value> {
    if sources.kind() != Kind::Set || sources.interval_bounds().is_some() {
        return None;
    }
    if sources.is_empty_set() {
        return Some(Value::empty_set());
    }
    let mut combined: Vec<Value> = Vec::new();
    for src in native.enumerate(sources, Enumeration::Stored).ok()? {
        if let Some(sample) = &entry.sample_key
            && native.eq(sample, &src).is_err()
        {
            return None;
        }
        let sh = fast_hash_value(&src);
        for (h, k, set) in &entry.groups {
            if *h == sh && native.eq(k, &src).ok()? {
                for elem in native.enumerate(set, Enumeration::Stored).ok()? {
                    if !combined
                        .iter()
                        .any(|u| native.eq(u, &elem).unwrap_or(false))
                    {
                        combined.push(elem);
                    }
                }
                break;
            }
        }
    }
    Some(Value::set(combined))
}

fn key_cache_idx(domain: &Value, op_body_addr: usize) -> usize {
    let h = fast_hash_value(domain)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(
            u64::try_from(op_body_addr)
                .unwrap_or(0)
                .wrapping_mul(0x517c_c1b7_2722_0a95),
        );
    let mask = u64::try_from(KEY_CACHE_MASK).unwrap_or(0);
    usize::try_from((h ^ (h >> 32)) & mask).unwrap_or(0)
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(super) fn try_eval_indexed_filter(
        &mut self,
        var_name: &'src str,
        domain: &Value,
        predicate: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        if self.evaluator.startup.is_some() || domain.interval_bounds().is_some() {
            return Ok(None);
        }
        if let Some(pattern) = match_edge_filter(predicate, var_name) {
            return self.eval_edge_indexed_filter(domain, pattern, span, view);
        }
        if let Some(pattern) = match_key_filter(predicate, var_name, self.context.environment, view)
        {
            return self.eval_key_indexed_filter(domain, pattern, span, view);
        }
        Ok(None)
    }

    fn eval_edge_indexed_filter(
        &mut self,
        vertices: &Value,
        pattern: EdgeFilterPattern<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        let (target_or_sources_expr, edges_expr, target_first, is_multi) = match pattern {
            EdgeFilterPattern::Single {
                target_expr,
                edges_expr,
                target_first,
            } => (target_expr, edges_expr, target_first, false),
            EdgeFilterPattern::Multi {
                sources_expr,
                edges_expr,
                target_first,
            } => (sources_expr, edges_expr, target_first, true),
        };
        let Some((edges, probe_val)) =
            self.eval_pure_finite_pair(edges_expr, target_or_sources_expr, view)
        else {
            return Ok(None);
        };
        let native = self.evaluator.native;
        let idx = adj_cache_idx(vertices, &edges, target_first);
        let hit = lookup_adj_cache(
            idx,
            vertices,
            &edges,
            (&probe_val, target_first, is_multi),
            native,
        );
        if let Some(result) = hit {
            self.spend(1, span)?;
            return Ok(Some(result));
        }
        let Some(entry) = build_adj_index(vertices, &edges, target_first, span, native) else {
            return Ok(None);
        };
        let result = if is_multi {
            probe_adj_multi(&entry, &probe_val, native)
        } else {
            probe_adj_entry(&entry, &probe_val, native)
        };
        crate::worker_caches::with(|caches| {
            let mut table = caches.adj_filter_cache.borrow_mut();
            if table.is_empty() {
                table.resize_with(ADJ_CACHE_SIZE, || None);
            }
            table[idx] = Some(entry);
        });
        if let Some(res) = result {
            self.spend(1, span)?;
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn eval_pure_finite_pair(
        &mut self,
        first: &'ast Expr<'src>,
        second: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Option<(Value, Value)> {
        let effect_start = self.evaluator.effects.len();
        let saved_remaining = self.remaining;
        let Ok(Datum::Finite(a)) = self.eval(first, view) else {
            if self.evaluator.effects.len() == effect_start {
                self.remaining = saved_remaining;
            }
            return None;
        };
        let Ok(Datum::Finite(b)) = self.eval(second, view) else {
            if self.evaluator.effects.len() == effect_start {
                self.remaining = saved_remaining;
            }
            return None;
        };
        (self.evaluator.effects.len() == effect_start).then_some((a, b))
    }
}

fn lookup_adj_cache(
    idx: usize,
    vertices: &Value,
    edges: &Value,
    (probe_val, target_first, is_multi): (&Value, bool, bool),
    native: Native<'_>,
) -> Option<Value> {
    crate::worker_caches::with(|caches| {
        let table = caches.adj_filter_cache.borrow();
        let entry = table.get(idx)?.as_ref()?;
        if entry.target_first == target_first
            && entry.vertices.ptr_eq(vertices)
            && entry.edges.ptr_eq(edges)
        {
            if is_multi {
                probe_adj_multi(entry, probe_val, native)
            } else {
                probe_adj_entry(entry, probe_val, native)
            }
        } else {
            None
        }
    })
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    fn eval_key_indexed_filter(
        &mut self,
        domain: &Value,
        pattern: KeyFilterPattern<'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        let Some(binding) = self
            .context
            .environment
            .global_slot(pattern.op_name, pattern.op_slot)
        else {
            return Ok(None);
        };
        let Some(closure) = binding.operator.as_ref() else {
            return Ok(None);
        };
        let Target::Definition { parameters, body } = closure.target else {
            return Ok(None);
        };
        let Some(Parameter::Value(param_name)) = parameters.iter().next() else {
            return Ok(None);
        };
        let effect_start = self.evaluator.effects.len();
        let saved_remaining = self.remaining;
        let Ok(Datum::Finite(target)) = self.eval(pattern.target_expr, view) else {
            if self.evaluator.effects.len() == effect_start {
                self.remaining = saved_remaining;
            }
            return Ok(None);
        };
        if self.evaluator.effects.len() != effect_start {
            return Ok(None);
        }
        let op_body_addr = std::ptr::from_ref(body).addr();
        let idx = key_cache_idx(domain, op_body_addr);
        let native = self.evaluator.native;
        let hit = crate::worker_caches::with(|caches| {
            let table = caches.key_filter_cache.borrow();
            let entry = table.get(idx)?.as_ref()?;
            if entry.op_body_addr == op_body_addr && entry.domain.ptr_eq(domain) {
                probe_key_entry(entry, &target, native)
            } else {
                None
            }
        });
        if let Some(result) = hit {
            self.spend(1, span)?;
            return Ok(Some(result));
        }
        let Some(entry) = self.build_key_index(domain, (&closure.scope, param_name, body), view)
        else {
            return Ok(None);
        };
        let result = probe_key_entry(&entry, &target, native);
        crate::worker_caches::with(|caches| {
            let mut table = caches.key_filter_cache.borrow_mut();
            if table.is_empty() {
                table.resize_with(KEY_CACHE_SIZE, || None);
            }
            table[idx] = Some(entry);
        });
        if let Some(res) = result {
            self.spend(1, span)?;
            return Ok(Some(res));
        }
        Ok(None)
    }

    fn build_key_index(
        &mut self,
        domain: &Value,
        (op_scope, param_name, body): (&Scope<'ast, 'src>, &'src str, &'ast Expr<'src>),
        view: View<'_, 'ast, 'src>,
    ) -> Option<KeyFilterEntry> {
        let native = self.evaluator.native;
        let elems: Vec<Value> = native
            .enumerate(domain, Enumeration::Bindings)
            .ok()?
            .collect();
        let mut raw_groups: Vec<(u64, Value, Vec<Value>)> = Vec::new();
        let mut sample_key: Option<Value> = None;
        let mut first_kind: Option<Kind> = None;
        let effect_start = self.evaluator.effects.len();
        let saved_remaining = self.remaining;
        for elem in elems {
            let node = crate::InlineBinding::value(param_name, &elem, None);
            let key_view = View {
                scope: Some(op_scope),
                inline: Some(&node),
                primed: false,
                depth: view.depth + 1,
            };
            let Ok(Datum::Finite(key)) = self.eval(body, key_view) else {
                if self.evaluator.effects.len() == effect_start {
                    self.remaining = saved_remaining;
                }
                return None;
            };
            if self.evaluator.effects.len() != effect_start {
                return None;
            }
            if let Some(expected) = first_kind {
                if key.kind() != expected {
                    return None;
                }
            } else {
                first_kind = Some(key.kind());
                sample_key = Some(key.clone());
            }
            let kh = fast_hash_value(&key);
            if let Some((_, _, bucket)) = raw_groups
                .iter_mut()
                .find(|(h, k, _)| *h == kh && native.eq(k, &key).unwrap_or(false))
            {
                bucket.push(elem);
            } else {
                raw_groups.push((kh, key, vec![elem]));
            }
        }
        let groups = raw_groups
            .into_iter()
            .map(|(h, k, vals)| (h, k, Value::set(vals)))
            .collect();
        Some(KeyFilterEntry {
            domain: domain.clone(),
            op_body_addr: std::ptr::from_ref(body).addr(),
            sample_key,
            groups,
        })
    }
}

fn probe_key_entry(entry: &KeyFilterEntry, target: &Value, native: Native<'_>) -> Option<Value> {
    if let Some(sample) = &entry.sample_key
        && native.eq(sample, target).is_err()
    {
        return None;
    }
    let th = fast_hash_value(target);
    for (h, k, set) in &entry.groups {
        if *h == th && native.eq(k, target).ok()? {
            return Some(set.clone());
        }
    }
    Some(Value::empty_set())
}

#[cfg(test)]
mod tests {
    use crate::{
        Context, Environment, Evaluator, OperatorClosure, Parameter, StandardModule, ValueFrame,
    };
    use diodor_syntax::{Expr, ExprKind, parse_expression};
    use diodor_values::{Native, Value};

    fn globalize_call<'src>(expr: &mut Expr<'src>, target_name: &'src str, slot: usize) {
        match &mut expr.kind {
            ExprKind::Call { name, arguments } => {
                for arg in arguments.iter_mut() {
                    globalize_call(arg, target_name, slot);
                }
                if name.text == target_name {
                    let args = std::mem::take(arguments);
                    expr.kind = ExprKind::GlobalCall {
                        name: *name,
                        slot,
                        arguments: args,
                    };
                }
            }
            ExprKind::SetFilter { bound, predicate } => {
                globalize_call(&mut bound.domain, target_name, slot);
                globalize_call(predicate, target_name, slot);
            }
            ExprKind::Binary { left, right, .. } => {
                globalize_call(left, target_name, slot);
                globalize_call(right, target_name, slot);
            }
            ExprKind::Tuple(items) => {
                for item in items {
                    globalize_call(item, target_name, slot);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn edge_adjacency_and_key_filter_indexes_preserve_exact_semantics() {
        let round_body = parse_expression("IF v = <<>> THEN 0 ELSE v[2]").expect("parse Round");
        let round_params = [Parameter::Value("v")];
        let env = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["vs", "es"])
            .with_operator("Round", OperatorClosure::new(&round_params, &round_body))
            .with_resolved_global_slots([(0, "Round")]);

        let v0 = Value::tuple([]).expect("v0");
        let v1 = Value::tuple([Value::string("n1"), Value::int(1)]).expect("v1");
        let v2 = Value::tuple([Value::string("n2"), Value::int(1)]).expect("v2");
        let v3 = Value::tuple([Value::string("n1"), Value::int(2)]).expect("v3");
        let e1 = Value::tuple([v1.clone(), v0.clone()]).expect("e1");
        let e2 = Value::tuple([v3.clone(), v1.clone()]).expect("e2");
        let e3 = Value::tuple([v3.clone(), v2.clone()]).expect("e3");
        let state = ValueFrame::from([
            (
                "vs".into(),
                Value::set([v0.clone(), v1.clone(), v2.clone(), v3.clone()]),
            ),
            ("es".into(), Value::set([e1, e2, e3])),
        ]);
        let mut eval = Evaluator::new(Native::utf16());
        let ctx = Context::new(&env, &state);

        // Single-source Children and Parents + multi-source Descendants step.
        let expr = parse_expression(
            "<<{c \\in vs : << <<\"n1\", 2>>, c >> \\in es}, \
               {p \\in vs : << p, <<>> >> \\in es}, \
               {c \\in vs : \\E src \\in {<<\"n1\", 2>>, <<\"n1\", 1>>} : <<src, c>> \\in es}>>",
        )
        .expect("parse adj");
        let actual = eval.evaluate(&expr, ctx).expect("eval adj");
        let expected = Value::tuple([
            Value::set([v1.clone(), v2.clone()]),
            Value::set([v1.clone()]),
            Value::set([v0, v1.clone(), v2.clone()]),
        ])
        .expect("expected");
        assert!(Native::utf16().eq(&actual, &expected).expect("eq"));

        // Key-filter index for {v \in vs : Round(v) = 1} and Round(v) = 2.
        let mut key_expr =
            parse_expression("<<{v \\in vs : Round(v) = 1}, {v \\in vs : Round(v) = 2}>>")
                .expect("parse key filter");
        globalize_call(&mut key_expr, "Round", 0);
        let actual_key = eval.evaluate(&key_expr, ctx).expect("eval key filter");
        let expected_key = Value::tuple([Value::set([v1, v2]), Value::set([v3])]).expect("exp");
        assert!(Native::utf16().eq(&actual_key, &expected_key).expect("eq"));
    }
}
