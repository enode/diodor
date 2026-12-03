//! General quorum-record-cover compilation for
//! `\E [b \in B,] MS \in F : \A ac \in MS : [f1 |-> e1, ...] \in S`.
//!
//! Compiles both Boolean existentials (`quantifiers.rs`) and witness-counting
//! existentials (`loops/multi_bounds.rs`) into a single `Instr::RefQuorumRecordCover`
//! that scans `S` once per evaluation and tests all constant quorum bitmasks in O(1).

use diodor_syntax::{
    Binder, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind, RecordField,
};
use diodor_values::{Enumeration, Value};

use crate::environment::Scope;

use super::super::compile::{RegTy, VmCompiler, strip_group};
use super::super::ir::{Instr, IntBinOp, QuorumFieldArg, QuorumRecordCoverSpec};
use super::super::value::{Reg, UnivId, record_scalar_kind_u8};

/// Conservative (fail-closed) free-variable check: returns `true` for any
/// unsupported AST form so an expression mentioning a bound variable is never
/// hoisted out of its quantifier scope.
fn expr_may_mention(expr: &Expr<'_>, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::Integer(_)
        | ExprKind::Decimal(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => false,
        ExprKind::Identifier(n)
        | ExprKind::StateRead { name: n, .. }
        | ExprKind::GlobalRead { name: n, .. } => *n == name,
        ExprKind::Group(inner)
        | ExprKind::Prefix { operand: inner, .. }
        | ExprKind::Postfix { operand: inner, .. }
        | ExprKind::Field { target: inner, .. } => expr_may_mention(inner, name),
        ExprKind::Binary { left, right, .. } => {
            expr_may_mention(left, name) || expr_may_mention(right, name)
        }
        ExprKind::Junction { items, .. } => {
            items.iter().any(|it| expr_may_mention(&it.operand, name))
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => {
            items.iter().any(|e| expr_may_mention(e, name))
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_may_mention(condition, name)
                || expr_may_mention(then_branch, name)
                || expr_may_mention(else_branch, name)
        }
        ExprKind::Call { arguments, .. } | ExprKind::GlobalCall { arguments, .. } => {
            arguments.iter().any(|a| expr_may_mention(a, name))
        }
        ExprKind::FunctionSet { domain, range } => {
            expr_may_mention(domain, name) || expr_may_mention(range, name)
        }
        ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
            fields.iter().any(|f| expr_may_mention(&f.value, name))
        }
        ExprKind::Index { target, arguments } => {
            expr_may_mention(target, name) || arguments.iter().any(|a| expr_may_mention(a, name))
        }
        ExprKind::SetFilter { bound, predicate } => {
            expr_may_mention(&bound.domain, name) || expr_may_mention(predicate, name)
        }
        _ => true,
    }
}

struct MatchedQuorumRecord<'ast, 'src> {
    ms_var: &'src str,
    ms_dom: &'ast Expr<'src>,
    outer: Option<(&'src str, &'ast Expr<'src>)>,
    ac_var: &'src str,
    fields: &'ast [RecordField<'src>],
    set_expr: &'ast Expr<'src>,
}

fn extract_inner_forall_in<'ast, 'src>(
    body: &'ast Expr<'src>,
) -> Option<(
    &'src str,
    &'src str,
    &'ast [RecordField<'src>],
    &'ast Expr<'src>,
)> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(inner_bounds),
        body: inner_body,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let [inner_bound] = inner_bounds.as_slice() else {
        return None;
    };
    let Binder::Names(inner_names) = &inner_bound.binder else {
        return None;
    };
    let [ac_ident] = inner_names.as_slice() else {
        return None;
    };
    let ExprKind::Identifier(ms_var) = strip_group(&inner_bound.domain).kind else {
        return None;
    };
    let ExprKind::Binary {
        operator,
        left,
        right,
    } = &strip_group(inner_body).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::In {
        return None;
    }
    let ExprKind::Record(fields) = &strip_group(left).kind else {
        return None;
    };
    if fields.is_empty() || fields.len() > 8 {
        return None;
    }
    Some((ac_ident.text, ms_var, fields, strip_group(right)))
}

fn match_quorum_record_pattern<'ast, 'src>(
    flat: &[(&'src str, &'ast Expr<'src>)],
    body: &'ast Expr<'src>,
) -> Option<MatchedQuorumRecord<'ast, 'src>> {
    if !(1..=2).contains(&flat.len()) {
        return None;
    }
    let (ac_var, ms_var, fields, set_expr) = extract_inner_forall_in(body)?;
    let (ms_dom, outer) = match flat {
        [(v0, d0)] if *v0 == ms_var => (*d0, None),
        [(v0, d0), (v1, d1)] if *v1 == ms_var && *v0 != ms_var && !expr_may_mention(d1, v0) => {
            (*d1, Some((*v0, *d0)))
        }
        [(v0, d0), (v1, d1)] if *v0 == ms_var && *v1 != ms_var && !expr_may_mention(d1, v0) => {
            (*d0, Some((*v1, *d1)))
        }
        _ => return None,
    };
    if ac_var == ms_var
        || outer.is_some_and(|(ov, _)| ov == ac_var)
        || expr_may_mention(set_expr, ms_var)
        || expr_may_mention(set_expr, ac_var)
        || outer.is_some_and(|(ov, _)| expr_may_mention(set_expr, ov))
    {
        return None;
    }
    Some(MatchedQuorumRecord {
        ms_var,
        ms_dom,
        outer,
        ac_var,
        fields,
        set_expr,
    })
}

/// Pure structural pre-check of record fields before emitting any bytecode.
fn precheck_quorum_fields(m: &MatchedQuorumRecord<'_, '_>) -> Option<(u8, Option<u8>)> {
    let mut member_field: Option<u8> = None;
    let mut outer_field: Option<u8> = None;
    let outer_var = m.outer.map(|(v, _)| v);
    for (idx, field) in m.fields.iter().enumerate() {
        let f_idx = u8::try_from(idx).ok()?;
        let val_expr = strip_group(&field.value);
        if matches!(val_expr.kind, ExprKind::Identifier(id) if id == m.ac_var) {
            if member_field.is_some() {
                return None;
            }
            member_field = Some(f_idx);
            continue;
        }
        if let Some(ov) = outer_var
            && matches!(val_expr.kind, ExprKind::Identifier(id) if id == ov)
        {
            if outer_field.is_some() {
                return None;
            }
            outer_field = Some(f_idx);
            continue;
        }
        if expr_may_mention(val_expr, m.ms_var)
            || expr_may_mention(val_expr, m.ac_var)
            || outer_var.is_some_and(|ov| expr_may_mention(val_expr, ov))
        {
            return None;
        }
    }
    if m.outer.is_some() != outer_field.is_some() {
        return None;
    }
    Some((member_field?, outer_field))
}

fn uniform_scalar_kind(vals: &[Value]) -> Option<u8> {
    let first = vals.first()?;
    let k = record_scalar_kind_u8(first);
    if k == 0 {
        return None;
    }
    vals.iter()
        .all(|v| record_scalar_kind_u8(v) == k)
        .then_some(k)
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn try_compile_quorum_record_cover(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let matched = match_quorum_record_pattern(flat, body)?;
        let dst = self.emit_quorum_record_cover(&matched, scope, primed, false)?;
        Some((dst, RegTy::Bool))
    }

    pub(super) fn try_emit_exists_count_quorum_cover(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        count_reg: Reg,
    ) -> Option<()> {
        let matched = match_quorum_record_pattern(flat, body)?;
        let mark = self.next_reg;
        let delta = self.emit_quorum_record_cover(&matched, scope, false, true)?;
        self.emit(Instr::IntBin {
            dst: count_reg,
            op: IntBinOp::Add,
            lhs: count_reg,
            rhs: delta,
        })?;
        self.reclaim_temps(mark);
        Some(())
    }

    fn resolve_quorum_family(
        &mut self,
        ms_dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(UnivId, u8, Box<[u64]>)> {
        let subsets = self.try_materialize_const_domain(ms_dom, scope)?;
        if subsets.is_empty() || subsets.len() > 256 {
            return None;
        }
        let mut union_elems: Vec<Value> = Vec::new();
        for sub in &subsets {
            let iter = self.native.enumerate(sub, Enumeration::Bindings).ok()?;
            if iter.size_hint().0 > 64 {
                return None;
            }
            let mut count = 0_usize;
            for e in iter {
                count += 1;
                if count > 64 {
                    return None;
                }
                if !union_elems.iter().any(|u| u.same_representation(&e)) {
                    if union_elems.len() >= 64 {
                        return None;
                    }
                    union_elems.push(e);
                }
            }
            if count == 0 {
                return None;
            }
        }
        if union_elems.is_empty() {
            return None;
        }
        let member_kind = uniform_scalar_kind(&union_elems)?;
        let union_set = Value::set(union_elems);
        let (member_univ, _) = self.intern_universe(&union_set)?;
        let mut quorums = Vec::with_capacity(subsets.len());
        let u = &self.universes[usize::from(member_univ)];
        for sub in &subsets {
            let mask = u.value_to_mask(sub, &self.atoms)?;
            if mask == 0 {
                return None;
            }
            quorums.push(mask);
        }
        Some((member_univ, member_kind, quorums.into_boxed_slice()))
    }

    fn resolve_outer_bound(
        &mut self,
        outer_dom: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(UnivId, u64, u8)> {
        let vals = self.try_materialize_const_domain(outer_dom, scope)?;
        if vals.is_empty() || vals.len() > 64 {
            return None;
        }
        let elem_kind = uniform_scalar_kind(&vals)?;
        let set_val = Value::set(vals);
        let (univ, mask) = self.intern_universe(&set_val)?;
        (mask != 0).then_some((univ, mask, elem_kind))
    }

    fn emit_quorum_record_cover(
        &mut self,
        m: &MatchedQuorumRecord<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        count_mode: bool,
    ) -> Option<Reg> {
        let (member_field, outer_field) = precheck_quorum_fields(m)?;
        let cp = self.save_checkpoint();
        let saved_slot_ref = self.next_ref;
        let res = (|| {
            let (member_univ, member_kind, quorums) =
                self.resolve_quorum_family(m.ms_dom, scope)?;
            let outer_resolved = match m.outer {
                Some((_, odom)) => Some(self.resolve_outer_bound(odom, scope)?),
                None => None,
            };
            let names: Vec<&str> = m.fields.iter().map(|f| f.name.text).collect();
            let layout = self.intern_record_layout(&names)?;
            let dst = self.alloc_reg()?;
            let temp_mark = self.next_reg;
            let args = self.compile_quorum_fields(m, member_field, outer_field, scope, primed)?;
            let set_ref = self.try_compile_ref(m.set_expr, scope, primed)?;
            let outer = match (outer_resolved, outer_field) {
                (Some((ou, om, ok)), Some(of)) => Some((of, ou, om, ok)),
                (None, None) => None,
                _ => return None,
            };
            let spec = self.intern_quorum_cover(QuorumRecordCoverSpec {
                layout,
                len: u8::try_from(m.fields.len()).ok()?,
                member_field,
                member_univ,
                member_kind,
                outer,
                quorums,
                args,
                compile_text_order_id: self.native.text_order_id(),
            })?;
            self.emit(Instr::RefQuorumRecordCover {
                dst,
                set: set_ref,
                spec,
                count_mode,
            })?;
            self.reclaim_temps(temp_mark);
            self.next_ref = saved_slot_ref;
            Some(dst)
        })();
        if res.is_none() {
            self.restore_checkpoint(cp);
        }
        res
    }

    fn compile_quorum_fields(
        &mut self,
        m: &MatchedQuorumRecord<'ast, 'src>,
        member_field: u8,
        outer_field: Option<u8>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<[QuorumFieldArg; 8]> {
        let mut args = [QuorumFieldArg::Bool(false); 8];
        for (idx, field) in m.fields.iter().enumerate() {
            let f_idx = u8::try_from(idx).ok()?;
            if f_idx == member_field {
                args[idx] = QuorumFieldArg::Member;
                continue;
            }
            if outer_field == Some(f_idx) {
                args[idx] = QuorumFieldArg::Outer;
                continue;
            }
            let val_expr = strip_group(&field.value);
            if let Some(val) = self.try_eval_const(val_expr, scope) {
                if let Some(n) = val.as_int() {
                    args[idx] = QuorumFieldArg::Int(n);
                    continue;
                }
                if let Some(b) = val.as_bool() {
                    args[idx] = QuorumFieldArg::Bool(b);
                    continue;
                }
                if record_scalar_kind_u8(&val) != 0
                    && let Some(atom) = self.atoms.intern_value(&val)
                {
                    args[idx] = QuorumFieldArg::Atom(atom);
                    continue;
                }
            }
            let (r, _) = self.compile_expr(val_expr, scope, primed)?;
            args[idx] = QuorumFieldArg::Reg(r);
        }
        Some(args)
    }
}
