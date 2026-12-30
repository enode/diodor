//! Quantifier, `CHOOSE`, function construction, set map, and set filter
//! lowering for the Tier 2 register bytecode VM.

use super::super::compile::{
    LocalVal, RegTy, VmCompiler, should_unroll_quantifier_body, strip_group,
};
use super::super::ir::Instr;
use super::super::value::{LayoutId, Reg};
use super::{
    LoopHandle, MAX_UNROLL_CODE_GROWTH, MAX_UNROLL_CONST_FUNC, MAX_UNROLL_OUTER_QUANT,
    ResolvedFilter,
};
use crate::environment::Scope;
use diodor_syntax::{Binder, Bound, Expr, ExprKind, Name};
use diodor_syntax::{OperatorKind, QuantifierBindings, QuantifierKind};
use diodor_values::{Kind, Value, parse_integer_literal};

struct UniqueOwnerElem<'ast, 'src> {
    expr: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    snap: Option<std::rc::Rc<[(&'src str, LocalVal<'ast, 'src>)]>>,
    primed: bool,
}

fn matches_unique_owner_forall<'ast, 'src>(
    expr: &'ast Expr<'src>,
    (var, domain, elem, op_name): (
        &'src str,
        &'ast Expr<'src>,
        &'ast Expr<'src>,
        Option<&'src str>,
    ),
) -> bool {
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    let [b] = bounds.as_slice() else {
        return false;
    };
    let Binder::Names(names) = &b.binder else {
        return false;
    };
    let [y_ident] = names.as_slice() else {
        return false;
    };
    let y = y_ident.text;
    if y == var || !super::loops::exprs_structurally_eq(&b.domain, domain) {
        return false;
    }
    let ExprKind::Binary {
        left: lhs,
        operator,
        right: rhs,
    } = &strip_group(body).kind
    else {
        return false;
    };
    operator.kind == OperatorKind::Implies
        && matches_unique_owner_eq(rhs, y, var)
        && matches_unique_owner_lhs(lhs, y, elem, op_name)
}

fn matches_unique_owner_eq(rhs: &Expr<'_>, y: &str, var: &str) -> bool {
    let ExprKind::Binary {
        left: eq_l,
        operator: eq_op,
        right: eq_r,
    } = &strip_group(rhs).kind
    else {
        return false;
    };
    if eq_op.kind != OperatorKind::Equal {
        return false;
    }
    match (&strip_group(eq_l).kind, &strip_group(eq_r).kind) {
        (ExprKind::Identifier(a), ExprKind::Identifier(b)) => {
            (*a == y && *b == var) || (*a == var && *b == y)
        }
        _ => false,
    }
}

fn matches_unique_owner_lhs(
    lhs: &Expr<'_>,
    y: &str,
    elem: &Expr<'_>,
    op_name: Option<&str>,
) -> bool {
    match op_name {
        Some(expected_op) => match &strip_group(lhs).kind {
            ExprKind::Call { name, arguments }
            | ExprKind::GlobalCall {
                name, arguments, ..
            } if name.text == expected_op && arguments.len() == 1 => {
                matches!(strip_group(&arguments[0]).kind, ExprKind::Identifier(n) if n == y)
            }
            _ => false,
        },
        None => matches!(
            &strip_group(lhs).kind,
            ExprKind::Binary {
                left: el2,
                operator: in_op,
                right: r2,
            } if in_op.kind == OperatorKind::In
                && matches!(strip_group(r2).kind, ExprKind::Identifier(n) if n == y)
                && super::loops::exprs_structurally_eq(elem, el2)
        ),
    }
}

fn match_int_lit(expr: &Expr<'_>) -> Option<i32> {
    match &strip_group(expr).kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Integer(lit) => parse_integer_literal(lit).ok(),
        _ => None,
    }
}

fn is_empty_tuple_const(expr: &Expr<'_>, env: &crate::Environment<'_, '_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Tuple(xs) => xs.is_empty(),
        ExprKind::ConstSlot { slot, .. } => env
            .const_slot(*slot)
            .and_then(Value::as_tuple)
            .is_some_and(<[Value]>::is_empty),
        _ => false,
    }
}

fn flatten_and_conjuncts<'ast, 'src>(expr: &'ast Expr<'src>, out: &mut Vec<&'ast Expr<'src>>) {
    let stripped = strip_group(expr);
    match &stripped.kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => {
            flatten_and_conjuncts(left, out);
            flatten_and_conjuncts(right, out);
        }
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } => {
            for item in items {
                flatten_and_conjuncts(&item.operand, out);
            }
        }
        _ => out.push(stripped),
    }
}

pub(super) fn match_record_field_eq<'ast, 'src>(
    pred: &'ast Expr<'src>,
    var: &str,
) -> Option<(&'src str, &'ast Expr<'src>)> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(pred).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    if let Some(f) = match_direct_field_access(left, var)
        && crate::relation::compiled::expr_avoids_names(right, &[var])
    {
        return Some((f, right));
    }
    if let Some(f) = match_direct_field_access(right, var)
        && crate::relation::compiled::expr_avoids_names(left, &[var])
    {
        return Some((f, left));
    }
    None
}

fn match_direct_field_access<'src>(expr: &Expr<'src>, var: &str) -> Option<&'src str> {
    let ExprKind::Field { target, field } = &strip_group(expr).kind else {
        return None;
    };
    matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == var).then_some(field.text)
}

fn match_direct_tuple_index(expr: &Expr<'_>, var: &str) -> Option<u8> {
    let ExprKind::Index { target, arguments } = &strip_group(expr).kind else {
        return None;
    };
    let [arg] = arguments.as_slice() else {
        return None;
    };
    if !matches!(&strip_group(target).kind, ExprKind::Identifier(n) if *n == var) {
        return None;
    }
    let n = match_int_lit(arg)?;
    (n >= 1 && n <= i32::from(u8::MAX))
        .then(|| u8::try_from(n).ok())
        .flatten()
}

fn match_empty_zero_tuple_index(
    expr: &Expr<'_>,
    var: &str,
    env: &crate::Environment<'_, '_>,
) -> Option<(u8, bool)> {
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(condition).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let is_empty_eq = (matches!(&strip_group(left).kind, ExprKind::Identifier(n) if *n == var)
        && is_empty_tuple_const(right, env))
        || (matches!(&strip_group(right).kind, ExprKind::Identifier(n) if *n == var)
            && is_empty_tuple_const(left, env));
    if !is_empty_eq {
        return None;
    }
    if match_int_lit(then_branch) != Some(0) {
        return None;
    }
    let idx = match_direct_tuple_index(else_branch, var)?;
    Some((idx, true))
}

fn match_filter_edges_multi<'ast, 'src>(
    bound: &'ast Bound<'src>,
    predicate: &'ast Expr<'src>,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    let Binder::Names(c_names) = &bound.binder else {
        return None;
    };
    let [c_var] = c_names.as_slice() else {
        return None;
    };
    let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(s_bounds),
        body,
    } = &strip_group(predicate).kind
    else {
        return None;
    };
    let [sb] = s_bounds.as_slice() else {
        return None;
    };
    let Binder::Names(v_names) = &sb.binder else {
        return None;
    };
    let [v_var] = v_names.as_slice() else {
        return None;
    };
    if v_var.text == c_var.text {
        return None;
    }
    let ExprKind::Binary {
        left,
        operator,
        right: edges_expr,
    } = &strip_group(body).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::In {
        return None;
    }
    let ExprKind::Tuple(items) = &strip_group(left).kind else {
        return None;
    };
    let [first, second] = items.as_slice() else {
        return None;
    };
    let first_ok = matches!(&strip_group(first).kind, ExprKind::Identifier(n) if *n == v_var.text);
    let second_ok =
        matches!(&strip_group(second).kind, ExprKind::Identifier(n) if *n == c_var.text);
    if !first_ok
        || !second_ok
        || !crate::relation::compiled::expr_avoids_names(&sb.domain, &[c_var.text])
        || !crate::relation::compiled::expr_avoids_names(edges_expr, &[c_var.text, v_var.text])
    {
        return None;
    }
    Some((&sb.domain, edges_expr))
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(super) fn compile_quantifier(
        &mut self,
        is_forall: bool,
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        // Flatten multi-name / multi-bound quantifiers into nested single-var quantifiers.
        let mut flat: Vec<(&'src str, &'ast Expr<'src>)> = Vec::new();
        for b in bounds {
            let Binder::Names(names) = &b.binder else {
                return None;
            };
            for n in names {
                flat.push((n.text, &b.domain));
            }
        }
        if flat.is_empty() {
            return None;
        }
        self.compile_quant_nested(is_forall, &flat, body, scope, primed)
    }

    fn try_compile_unrolled_quant_nested(
        &mut self,
        is_forall: bool,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let vals = self.try_materialize_const_domain(domain, scope)?;
        if vals.len() > MAX_UNROLL_OUTER_QUANT {
            return None;
        }
        if should_unroll_quantifier_body(body, var, 0) {
            return self.compile_unrolled_quant(is_forall, var, &vals, body, scope, primed);
        }
        if self.code.len() >= 1024 || self.inline_depth > 4 {
            return None;
        }
        let cp = self.save_checkpoint();
        let saved_code = self.code.len();
        if let Some(res) = self.compile_unrolled_quant(is_forall, var, &vals, body, scope, primed)
            && self.code.len() - saved_code <= MAX_UNROLL_CODE_GROWTH
        {
            return Some(res);
        }
        self.restore_checkpoint(cp);
        None
    }

    fn compile_quant_nested(
        &mut self,
        is_forall: bool,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let [(var, domain), rest @ ..] = flat else {
            return self.compile_expr(body, scope, primed);
        };
        if !is_forall
            && let Some(res) = self.try_compile_quorum_record_cover(flat, body, scope, primed)
        {
            return Some(res);
        }
        if let [(var2, dom2)] = rest
            && let Some(res) = self.try_compile_hoisted_quant2(
                is_forall,
                (var, domain),
                (var2, dom2),
                body,
                scope,
                primed,
            )
        {
            return Some(res);
        }
        if rest.is_empty()
            && let Some(res) =
                self.try_compile_quant_fast_paths(is_forall, var, domain, body, scope, primed)
        {
            return Some(res);
        }
        let param_int_bounds = if rest.is_empty() {
            self.match_param_table_outer_range(var, domain, body, scope, primed)
        } else {
            None
        };
        if rest.is_empty()
            && param_int_bounds.is_none()
            && let Some(res) =
                self.try_compile_unrolled_quant_nested(is_forall, var, domain, body, scope, primed)
        {
            return Some(res);
        }
        // Fused quantifier over `{y \in D : P(y)}`!
        if let Some(filter) = self.resolve_set_filter(domain, scope, primed) {
            return self.compile_fused_filter_quant(
                (is_forall, var),
                &filter,
                rest,
                body,
                scope,
                primed,
            );
        }
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool {
            dst,
            val: is_forall,
        })?;
        self.compile_quant_loop_body(
            (is_forall, dst, mark),
            (var, domain, param_int_bounds),
            (rest, body),
            (scope, primed),
        )
    }

    fn try_compile_quant_fast_paths(
        &mut self,
        is_forall: bool,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(res) =
            self.try_compile_hoisted_quant(is_forall, var, domain, body, scope, primed)
        {
            return Some(res);
        }
        if is_forall {
            if let Some(res) = self.try_compile_coverage_quant(var, domain, body, scope, primed) {
                return Some(res);
            }
            return self.try_compile_memo_bitset_forall(var, domain, body, scope, primed);
        }
        None
    }

    /// Lower `\A a \in Target : \E m \in M : m.field = a` into a single pass over
    /// `M` accumulating seen bits in a `Bitset64` over `Target`'s universe, early-
    /// exiting `TRUE` as soon as `Target \subseteq seen`.
    fn try_compile_coverage_quant(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (inner_dom, field_name) = match_exists_field_eq_var(body, var)?;
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
            self.next_iter,
            self.next_set_iter,
        );
        let res = self.emit_coverage_quant(domain, inner_dom, field_name, scope, primed);
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_pinned = saved.2;
            self.next_ref = saved.3;
            self.next_iter = saved.4;
            self.next_set_iter = saved.5;
        }
        res
    }

    fn emit_coverage_quant(
        &mut self,
        domain: &'ast Expr<'src>,
        inner_dom: &'ast Expr<'src>,
        field_name: &'src str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (target_bs, univ) = self.compile_target_set_as_bitset(domain, scope)?;
        let target_pinned = self.alloc_pinned_reg()?;
        self.emit(Instr::Move {
            dst: target_pinned,
            src: target_bs,
        })?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let zero_id = self.intern_bitset(0)?;
        let seen = self.alloc_pinned_reg()?;
        self.emit(Instr::LoadBitset {
            dst: seen,
            univ,
            id: zero_id,
        })?;
        let is_empty = self.alloc_reg()?;
        self.emit(Instr::BitsetSubset {
            dst: is_empty,
            lhs: target_pinned,
            rhs: seen,
            strict: false,
        })?;
        let empty_jmp = self.emit(Instr::JumpIfTrue {
            cond: is_empty,
            target: 0,
        })?;
        self.emit_coverage_scan_loop(
            (dst, seen, target_pinned, univ),
            (inner_dom, field_name),
            (scope, primed),
            empty_jmp,
        )
    }

    pub(super) fn emit_loop_field_unbox(
        &mut self,
        handle: &LoopHandle,
        field_name: &str,
    ) -> Option<Reg> {
        let fid = self.intern_field(field_name)?;
        let f_reg = self.alloc_reg()?;
        match *handle {
            LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => {
                self.emit(Instr::BorrowFieldUnbox {
                    dst: f_reg,
                    base: slot,
                    field: fid,
                })?;
            }
            LoopHandle::Bitset { reg, .. }
            | LoopHandle::BitsetPowerSet { reg, .. }
            | LoopHandle::Int { reg, .. }
            | LoopHandle::Boxed { reg } => {
                self.emit(Instr::BoxField {
                    dst: f_reg,
                    target: reg,
                    field: fid,
                })?;
            }
        }
        Some(f_reg)
    }

    fn emit_coverage_scan_loop(
        &mut self,
        (dst, seen, target_pinned, univ): (Reg, Reg, Reg, super::super::value::UnivId),
        (inner_dom, field_name): (&'ast Expr<'src>, &'src str),
        (scope, primed): (&Scope<'ast, 'src>, bool),
        empty_jmp: u16,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = super::super::compile::UnorderedIterState::Disabled;
        let opened = self.open_action_loop(inner_dom, scope, primed);
        self.unordered_set_iter = prev_unordered;
        let (handle, head_pc, done_jmp) = opened?;
        let mark = self.next_reg;
        let f_reg = self.emit_loop_field_unbox(&handle, field_name)?;
        self.emit(Instr::BitsetSetBit {
            dst: seen,
            set: seen,
            elem: f_reg,
            univ,
            clear: false,
        })?;
        let covered = self.alloc_reg()?;
        self.emit(Instr::BitsetSubset {
            dst: covered,
            lhs: target_pinned,
            rhs: seen,
            strict: false,
        })?;
        self.emit(Instr::JumpIfFalse {
            cond: covered,
            target: head_pc,
        })?;
        let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
        self.reclaim_temps(mark);
        let miss_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, miss_pc)?;
        self.emit(Instr::LoadBool { dst, val: false })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(empty_jmp, end_pc)?;
        self.patch_jump(hit_jmp, end_pc)?;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        Some((dst, RegTy::Bool))
    }

    fn compile_target_set_as_bitset(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(Reg, super::super::value::UnivId)> {
        if let Some(val) = self.try_eval_const(domain, scope)
            && val.kind() == Kind::Set
            && let Some((univ, mask)) = self.intern_universe(&val)
        {
            let id = self.intern_bitset(mask)?;
            let r = self.alloc_reg()?;
            self.emit(Instr::LoadBitset { dst: r, univ, id })?;
            return Some((r, univ));
        }
        if let ExprKind::Identifier(name) = &strip_group(domain).kind {
            match self.lookup_local(name) {
                Some(LocalVal::Reg(r, RegTy::Bitset(u))) => return Some((r, u)),
                Some(LocalVal::Ref(slot)) => {
                    let u = self.lookup_ref_subset_univ(slot)?;
                    let tmp = self.alloc_reg()?;
                    self.emit(Instr::RefUnboxScalar {
                        dst: tmp,
                        src: slot,
                    })?;
                    let bs = self.alloc_reg()?;
                    self.emit(Instr::BoxToBitset {
                        dst: bs,
                        src: tmp,
                        univ: u,
                    })?;
                    return Some((bs, u));
                }
                _ => {}
            }
        }
        None
    }

    fn compile_quant_loop_body(
        &mut self,
        (is_forall, dst, mark): (bool, Reg, u8),
        (var, domain, param_int_bounds): (&'src str, &'ast Expr<'src>, Option<(i32, i32)>),
        (rest, body): (&[(&'src str, &'ast Expr<'src>)], &'ast Expr<'src>),
        (scope, primed): (&Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let saved_shapes = self.ref_shapes.len();
        let saved_set_iter = self.next_set_iter;
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = if is_forall {
            super::super::compile::UnorderedIterState::Allowed
        } else {
            super::super::compile::UnorderedIterState::Disabled
        };
        let opened = self.emit_loop_open(domain, scope, primed);
        let used_unordered =
            self.unordered_set_iter == super::super::compile::UnorderedIterState::Used;
        self.unordered_set_iter = prev_unordered;
        let (handle, head_pc, done_jmp) = opened?;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var, &handle);
        let pushed_int_bound =
            if let (Some((lo, hi)), LoopHandle::Int { reg, .. }) = (param_int_bounds, &handle) {
                self.int_loop_bounds.push((var, *reg, lo, hi));
                true
            } else {
                false
            };
        let body_res = self.compile_quant_nested(is_forall, rest, body, scope, primed);
        if pushed_int_bound {
            self.int_loop_bounds.pop();
        }
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.ref_shapes.truncate(saved_shapes);
        self.next_set_iter = saved_set_iter;
        let (br, _) = body_res?;
        self.finish_quant_loop(
            (is_forall, used_unordered),
            dst,
            br,
            mark,
            head_pc,
            done_jmp,
        )
    }

    fn try_compile_hoisted_quant2(
        &mut self,
        is_forall: bool,
        (var1, dom1): (&'src str, &'ast Expr<'src>),
        (var2, dom2): (&'src str, &'ast Expr<'src>),
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if var1 == var2 {
            return None;
        }
        let inner_nonempty = self
            .try_materialize_const_domain(dom2, scope)
            .is_some_and(|v| !v.is_empty());
        if !inner_nonempty {
            return None;
        }
        let (outer_guard, inner_expr, negate_inner) =
            split_hoistable_quant_body(is_forall, body, var2)?;
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool {
            dst,
            val: is_forall,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (h1, head1, done1) = self.emit_loop_open(dom1, scope, primed)?;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var1, &h1);
        let compiled = self.compile_hoisted_quant2_inner(
            (is_forall, negate_inner, dst, mark, head1),
            (outer_guard, inner_expr),
            (var2, dom2),
            scope,
            primed,
        );
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        compiled?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done1, end_pc)?;
        Some((dst, RegTy::Bool))
    }

    fn compile_hoisted_quant2_inner(
        &mut self,
        (is_forall, negate_inner, dst, mark, head1): (bool, bool, Reg, u8, u16),
        (outer_guard, inner_expr): (&'ast Expr<'src>, &'ast Expr<'src>),
        (var2, dom2): (&'src str, &'ast Expr<'src>),
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<()> {
        let (gr, _) = self.compile_expr(outer_guard, scope, primed)?;
        let _: u16 = self.emit(Instr::JumpIfFalse {
            cond: gr,
            target: head1,
        })?;
        self.reclaim_temps(mark);
        let saved_ref2 = self.next_ref;
        let saved_set_iter2 = self.next_set_iter;
        let (h2, head2, done2) = self.emit_loop_open(dom2, scope, primed)?;
        self.loop_depth += 1;
        let local_len2 = self.locals.len();
        self.bind_loop_var(var2, &h2);
        let inner_res = self.compile_expr(inner_expr, scope, primed);
        self.locals.truncate(local_len2);
        self.loop_depth -= 1;
        self.next_ref = saved_ref2;
        self.next_set_iter = saved_set_iter2;
        let (mut br, _) = inner_res?;
        if negate_inner {
            let nb = self.alloc_reg()?;
            self.emit(Instr::BoolNot { dst: nb, src: br })?;
            br = nb;
        }
        let short_jmp = if is_forall {
            self.emit(Instr::JumpIfFalse {
                cond: br,
                target: 0,
            })?
        } else {
            self.emit(Instr::JumpIfTrue {
                cond: br,
                target: 0,
            })?
        };
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head2 })?;
        let done2_pc = self.cur_pc()?;
        self.patch_jump(done2, done2_pc)?;
        self.emit(Instr::Jump { target: head1 })?;
        let short_pc = self.cur_pc()?;
        self.patch_jump(short_jmp, short_pc)?;
        self.emit(Instr::LoadBool {
            dst,
            val: !is_forall,
        })?;
        Some(())
    }

    fn finish_quant_loop(
        &mut self,
        (is_forall, unordered_forall): (bool, bool),
        dst: Reg,
        br: Reg,
        mark: u8,
        head_pc: u16,
        done_jmp: u16,
    ) -> Option<(Reg, RegTy)> {
        if unordered_forall && is_forall {
            self.emit(Instr::JumpIfTrue {
                cond: br,
                target: head_pc,
            })?;
            self.emit(Instr::LoadBool { dst, val: false })?;
            self.reclaim_temps(mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, end_pc)?;
            return Some((dst, RegTy::Bool));
        }
        let short_jmp = if is_forall {
            self.emit(Instr::JumpIfFalse {
                cond: br,
                target: 0,
            })?
        } else {
            self.emit(Instr::JumpIfTrue {
                cond: br,
                target: 0,
            })?
        };
        self.reclaim_temps(mark);
        self.emit(Instr::Jump { target: head_pc })?;
        let short_pc = self.cur_pc()?;
        self.patch_jump(short_jmp, short_pc)?;
        self.emit(Instr::LoadBool {
            dst,
            val: !is_forall,
        })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some((dst, RegTy::Bool))
    }

    fn compile_unrolled_quant(
        &mut self,
        is_forall: bool,
        var: &'src str,
        vals: &[Value],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        if vals.is_empty() {
            self.emit(Instr::LoadBool {
                dst,
                val: is_forall,
            })?;
            return Some((dst, RegTy::Bool));
        }
        let mut jumps = Vec::with_capacity(vals.len());
        for (i, val) in vals.iter().enumerate() {
            let local_len = self.locals.len();
            self.locals.push((var, LocalVal::Const(val.clone())));
            let br = self.compile_expr(body, scope, primed);
            self.locals.truncate(local_len);
            let (r, _) = br?;
            self.emit(Instr::Move { dst, src: r })?;
            self.reclaim_temps(mark);
            if i + 1 < vals.len() {
                let j = if is_forall {
                    self.emit(Instr::JumpIfFalse {
                        cond: dst,
                        target: 0,
                    })?
                } else {
                    self.emit(Instr::JumpIfTrue {
                        cond: dst,
                        target: 0,
                    })?
                };
                jumps.push(j);
            }
        }
        let end_pc = self.cur_pc()?;
        for j in jumps {
            self.patch_jump(j, end_pc)?;
        }
        Some((dst, RegTy::Bool))
    }

    pub(super) fn open_fused_filter_chain(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
        depth: usize,
    ) -> Option<(LoopHandle, u16, u16)> {
        let saved = std::mem::replace(&mut self.locals, filter.snap.to_vec());
        if let Some(pair_edges) = self.try_open_pair_edge_filter(filter) {
            self.locals = saved;
            return Some(pair_edges);
        }
        if let Some(rec_two) = self.try_open_record_two_field_filter(filter) {
            self.locals = saved;
            return Some(rec_two);
        }
        if let Some(rec_field) = self.try_open_record_field_filter(filter) {
            self.locals = saved;
            return Some(rec_field);
        }
        let open = if depth < 4
            && let Some(inner) =
                self.resolve_set_filter(filter.domain, &filter.scope, filter.primed)
        {
            self.open_fused_filter_chain(&inner, depth + 1)
        } else {
            self.emit_loop_open(filter.domain, &filter.scope, filter.primed)
        };
        let Some((handle, head_pc, done_jmp)) = open else {
            self.locals = saved;
            return None;
        };
        let mark = self.next_reg;
        self.loop_depth += 1;
        let f_len = self.locals.len();
        self.bind_loop_var(filter.var, &handle);
        let pred_res = self.compile_expr(filter.pred, &filter.scope, filter.primed);
        self.locals.truncate(f_len);
        self.loop_depth -= 1;
        self.locals = saved;
        let (pr, _) = pred_res?;
        let _: u16 = self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: head_pc,
        })?;
        self.reclaim_temps(mark);
        Some((handle, head_pc, done_jmp))
    }

    fn try_open_pair_edge_filter(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(filter.pred).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::In {
            return None;
        }
        let ExprKind::Tuple(items) = &strip_group(left).kind else {
            return None;
        };
        let [key_expr, var_expr] = items.as_slice() else {
            return None;
        };
        if !matches!(&strip_group(var_expr).kind, ExprKind::Identifier(n) if *n == filter.var)
            || !crate::relation::compiled::expr_avoids_names(key_expr, &[filter.var])
            || !crate::relation::compiled::expr_avoids_names(right, &[filter.var])
        {
            return None;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
        );
        let res = (|| {
            let elem_slot = self.alloc_ref()?;
            let temp_ref_mark = self.next_ref;
            let verts = self.try_compile_ref(filter.domain, &filter.scope, filter.primed)?;
            let edges = self.try_compile_ref(right, &filter.scope, filter.primed)?;
            let key = self.try_compile_ref(key_expr, &filter.scope, filter.primed)?;
            let set_iter = self.alloc_set_iter()?;
            let unordered = self.take_unordered_set_iter();
            self.emit(Instr::IterPairEdgesRefInit {
                iter: set_iter,
                edges,
                verts,
                key,
                unordered,
            })?;
            self.next_ref = temp_ref_mark;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterSetNextRef {
                iter: set_iter,
                dst: elem_slot,
                done: 0,
            })?;
            Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp))
        })();
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.next_set_iter = saved.3;
        }
        res
    }

    pub(super) fn try_open_record_field_filter(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let (field_name, target_expr) = match_record_field_eq(filter.pred, filter.var)?;
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
        );
        let res = (|| {
            let elem_slot = self.alloc_ref()?;
            let temp_ref_mark = self.next_ref;
            let set_ref = self.try_compile_ref(filter.domain, &filter.scope, filter.primed)?;
            let mark = self.next_reg;
            let (key_reg, _) = self.compile_expr(target_expr, &filter.scope, filter.primed)?;
            let field = self.intern_field(field_name)?;
            let set_iter = self.alloc_set_iter()?;
            let unordered = self.take_unordered_set_iter();
            self.emit(Instr::IterSetFieldInit {
                iter: set_iter,
                set: set_ref,
                field,
                key: key_reg,
                unordered,
            })?;
            self.reclaim_temps(mark);
            self.next_ref = temp_ref_mark;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterSetNextRef {
                iter: set_iter,
                dst: elem_slot,
                done: 0,
            })?;
            Some((LoopHandle::SetRef { slot: elem_slot }, head_pc, done_jmp))
        })();
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.next_set_iter = saved.3;
        }
        res
    }

    pub(super) fn try_open_record_two_field_filter(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16)> {
        let mut conjuncts = Vec::new();
        flatten_and_conjuncts(filter.pred, &mut conjuncts);
        let first = *conjuncts.first()?;
        let (f2_name, e2_expr) = match_record_field_eq(first, filter.var)?;
        if let Some(inner) = self.resolve_set_filter(filter.domain, &filter.scope, filter.primed)
            && let Some((f1_name, e1_expr)) = match_record_field_eq(inner.pred, inner.var)
            && f1_name != f2_name
        {
            return self.emit_record_two_field_loop(
                (&inner, f1_name, e1_expr),
                (filter, f2_name, e2_expr),
                &conjuncts[1..],
            );
        }
        if conjuncts.len() >= 2
            && let Some((f2b_name, e2b_expr)) = match_record_field_eq(conjuncts[1], filter.var)
            && f2_name != f2b_name
        {
            return self.emit_record_two_field_loop(
                (filter, f2_name, e2_expr),
                (filter, f2b_name, e2b_expr),
                &conjuncts[2..],
            );
        }
        None
    }

    pub(super) fn compile_two_field_base(
        &mut self,
        base_filter: &ResolvedFilter<'ast, 'src>,
        e1_expr: &'ast Expr<'src>,
    ) -> Option<(u8, Reg)> {
        let saved_locals = std::mem::replace(&mut self.locals, base_filter.snap.to_vec());
        let res = (|| {
            let set_ref =
                self.try_compile_ref(base_filter.domain, &base_filter.scope, base_filter.primed)?;
            let (key1_reg, _) =
                self.compile_expr(e1_expr, &base_filter.scope, base_filter.primed)?;
            Some((set_ref, key1_reg))
        })();
        self.locals = saved_locals;
        res
    }

    fn emit_record_two_field_loop(
        &mut self,
        (base_filter, f1_name, e1_expr): (&ResolvedFilter<'ast, 'src>, &'src str, &'ast Expr<'src>),
        (outer_filter, f2_name, e2_expr): (
            &ResolvedFilter<'ast, 'src>,
            &'src str,
            &'ast Expr<'src>,
        ),
        residual: &[&'ast Expr<'src>],
    ) -> Option<(LoopHandle, u16, u16)> {
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
            self.unordered_set_iter,
        );
        let res = (|| {
            let elem_slot = self.alloc_ref()?;
            let temp_ref_mark = self.next_ref;
            let mark = self.next_reg;
            let (set_ref, key1_reg) = self.compile_two_field_base(base_filter, e1_expr)?;
            let (key2_reg, _) =
                self.compile_expr(e2_expr, &outer_filter.scope, outer_filter.primed)?;
            let f1 = self.intern_field(f1_name)?;
            let f2 = self.intern_field(f2_name)?;
            let pair = self.intern_field_pair(f1, f2)?;
            let set_iter = self.alloc_set_iter()?;
            let unordered = self.take_unordered_set_iter();
            self.emit(Instr::IterSetField2Init {
                iter: set_iter,
                set: set_ref,
                pair,
                key1: key1_reg,
                key2: key2_reg,
                unordered,
            })?;
            self.reclaim_temps(mark);
            self.next_ref = temp_ref_mark;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterSetNextRef {
                iter: set_iter,
                dst: elem_slot,
                done: 0,
            })?;
            let handle = LoopHandle::SetRef { slot: elem_slot };
            self.emit_residual_filter_checks(outer_filter, &handle, head_pc, residual)?;
            Some((handle, head_pc, done_jmp))
        })();
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.next_set_iter = saved.3;
            self.unordered_set_iter = saved.4;
        }
        res
    }

    fn emit_residual_filter_checks(
        &mut self,
        filter: &ResolvedFilter<'ast, 'src>,
        handle: &LoopHandle,
        head_pc: u16,
        residual: &[&'ast Expr<'src>],
    ) -> Option<()> {
        if residual.is_empty() {
            return Some(());
        }
        let mark = self.next_reg;
        self.loop_depth += 1;
        let f_len = self.locals.len();
        self.bind_loop_var(filter.var, handle);
        let mut ok = Some(());
        for &conj in residual {
            if let Some((pr, _)) = self.compile_expr(conj, &filter.scope, filter.primed) {
                if self
                    .emit(Instr::JumpIfFalse {
                        cond: pr,
                        target: head_pc,
                    })
                    .is_none()
                {
                    ok = None;
                    break;
                }
                self.reclaim_temps(mark);
            } else {
                ok = None;
                break;
            }
        }
        self.locals.truncate(f_len);
        self.loop_depth -= 1;
        ok
    }

    fn compile_fused_filter_quant(
        &mut self,
        (is_forall, var): (bool, &'src str),
        filter: &ResolvedFilter<'ast, 'src>,
        rest: &[(&'src str, &'ast Expr<'src>)],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if is_forall
            && rest.is_empty()
            && let Some(res) = self.try_compile_two_field_forall(var, filter, body, scope, primed)
        {
            return Some(res);
        }
        let dst = self.alloc_reg()?;
        let mark = self.next_reg;
        self.emit(Instr::LoadBool {
            dst,
            val: is_forall,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = if is_forall {
            super::super::compile::UnorderedIterState::Allowed
        } else {
            super::super::compile::UnorderedIterState::Disabled
        };
        let opened = self.open_fused_filter_chain(filter, 0);
        let used_unordered =
            self.unordered_set_iter == super::super::compile::UnorderedIterState::Used;
        self.unordered_set_iter = prev_unordered;
        let Some((handle, head_pc, done_jmp)) = opened else {
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            return None;
        };
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var, &handle);
        let body_res = self.compile_quant_nested(is_forall, rest, body, scope, primed);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        let (br, _) = body_res?;
        self.finish_quant_loop(
            (is_forall, used_unordered),
            dst,
            br,
            mark,
            head_pc,
            done_jmp,
        )
    }

    fn try_compile_two_field_forall(
        &mut self,
        var: &'src str,
        filter: &ResolvedFilter<'ast, 'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (f1_name, e1_expr) = match_record_field_eq(filter.pred, filter.var)?;
        let (f2_name, e2_expr, rest_neg_pred) = match_forall_second_field_guard(body, var)?;
        if f1_name == f2_name {
            return None;
        }
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
        );
        let res = self.emit_two_field_forall(
            (var, filter, f1_name, e1_expr),
            (f2_name, e2_expr, rest_neg_pred),
            (scope, primed),
        );
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
            self.next_set_iter = saved.3;
        }
        res
    }

    fn emit_two_field_forall(
        &mut self,
        (var, filter, f1_name, e1_expr): (
            &'src str,
            &ResolvedFilter<'ast, 'src>,
            &'src str,
            &'ast Expr<'src>,
        ),
        (f2_name, e2_expr, rest_neg_pred): (&'src str, &'ast Expr<'src>, Option<&'ast Expr<'src>>),
        (scope, primed): (&Scope<'ast, 'src>, bool),
    ) -> Option<(Reg, RegTy)> {
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let mark = self.next_reg;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let elem_slot = self.alloc_ref()?;
        let temp_ref_mark = self.next_ref;
        let (set_ref, key1_reg) = self.compile_two_field_base(filter, e1_expr)?;
        let (key2_reg, _) = self.compile_expr(e2_expr, scope, primed)?;
        let f1 = self.intern_field(f1_name)?;
        let f2 = self.intern_field(f2_name)?;
        let pair = self.intern_field_pair(f1, f2)?;
        let set_iter = self.alloc_set_iter()?;
        self.emit(Instr::IterSetField2Init {
            iter: set_iter,
            set: set_ref,
            pair,
            key1: key1_reg,
            key2: key2_reg,
            unordered: true,
        })?;
        self.reclaim_temps(mark);
        self.next_ref = temp_ref_mark;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterSetNextRef {
            iter: set_iter,
            dst: elem_slot,
            done: 0,
        })?;
        if let Some(neg_pred) = rest_neg_pred {
            self.loop_depth += 1;
            let local_len = self.locals.len();
            self.locals.push((var, LocalVal::Ref(elem_slot)));
            let pr = self.compile_expr(neg_pred, scope, primed);
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            let (cond, _) = pr?;
            self.emit(Instr::JumpIfFalse {
                cond,
                target: head_pc,
            })?;
            self.emit(Instr::LoadBool { dst, val: false })?;
            self.reclaim_temps(mark);
            self.emit(Instr::Jump { target: head_pc })?;
        } else {
            self.emit(Instr::LoadBool { dst, val: false })?;
        }
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        Some((dst, RegTy::Bool))
    }

    pub(super) fn compile_choose(
        &mut self,
        binder: &'ast Binder<'src>,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let Binder::Names(names) = binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        if let Some(res) =
            self.try_compile_choose_min_max_pair(var.text, domain, predicate, scope, primed)
        {
            return Some(res);
        }
        let dst = self.alloc_reg()?;
        let fast_hit_jmp =
            self.try_emit_choose_unique_owner_fast(dst, var.text, domain, predicate, scope, primed);
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = super::super::compile::UnorderedIterState::Disabled;
        let opened = self.open_choose_domain(domain, scope, primed, (saved_ref, saved_set_iter));
        self.unordered_set_iter = prev_unordered;
        let (handle, head_pc, done_jmp) = opened?;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.bind_loop_var(var.text, &handle);
        let pred_res = self.compile_expr(predicate, scope, primed);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        let Some((pr, _)) = pred_res else {
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            return None;
        };
        let _: u16 = self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: head_pc,
        })?;
        self.emit_choose_handle_move(dst, &handle)?;
        let found_jmp = self.emit(Instr::Jump { target: 0 })?;
        let empty_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, empty_pc)?;
        self.emit(Instr::Deopt)?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(found_jmp, end_pc)?;
        if let Some(hit_jmp) = fast_hit_jmp {
            self.patch_jump(hit_jmp, end_pc)?;
        }
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        Some((dst, RegTy::Any))
    }

    fn emit_choose_handle_move(&mut self, dst: Reg, handle: &LoopHandle) -> Option<()> {
        match *handle {
            LoopHandle::Bitset { reg, .. }
            | LoopHandle::BitsetPowerSet { reg, .. }
            | LoopHandle::Int { reg, .. }
            | LoopHandle::Boxed { reg, .. } => {
                self.emit(Instr::Move { dst, src: reg })?;
            }
            LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot, .. } => {
                self.emit(Instr::RefUnboxScalar { dst, src: slot })?;
            }
        }
        Some(())
    }

    fn try_emit_choose_unique_owner_fast(
        &mut self,
        dst: Reg,
        var: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<u16> {
        let matched =
            self.match_choose_unique_member_elem(var, domain, predicate, scope, primed)?;
        let saved = (self.code.len(), self.next_reg, self.next_ref);
        let res = (|| {
            let fam_ref = self.try_compile_ref(domain, scope, primed);
            let family_val_reg = if fam_ref.is_none() {
                Some(self.compile_expr(domain, scope, primed)?.0)
            } else {
                None
            };
            let elem_reg = if let Some(snap) = matched.snap {
                let prev = std::mem::replace(&mut self.locals, snap.to_vec());
                let compiled = self.compile_expr(matched.expr, &matched.scope, matched.primed);
                self.locals = prev;
                compiled?.0
            } else {
                self.compile_expr(matched.expr, &matched.scope, matched.primed)?
                    .0
            };
            let fast_pc = if let Some(family) = fam_ref {
                self.emit(Instr::RefChooseUniqueOwner {
                    dst,
                    family,
                    elem: elem_reg,
                    miss: 0,
                })?
            } else {
                self.emit(Instr::ChooseUniqueOwner {
                    dst,
                    family: family_val_reg?,
                    elem: elem_reg,
                    miss: 0,
                })?
            };
            let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
            self.reclaim_temps(saved.1);
            self.next_ref = saved.2;
            let miss_pc = self.cur_pc()?;
            self.patch_jump(fast_pc, miss_pc)?;
            Some(hit_jmp)
        })();
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
            self.next_ref = saved.2;
        }
        res
    }

    fn match_choose_unique_member_elem(
        &self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<UniqueOwnerElem<'ast, 'src>> {
        let mut conjuncts = Vec::new();
        flatten_and_conjuncts(predicate, &mut conjuncts);
        match conjuncts.as_slice() {
            [p0] => {
                let (elem, _) = self.match_elem_in_var_or_op(p0, var, scope, primed)?;
                Some(elem)
            }
            [p0, p1] => {
                let (elem, op_name) = self.match_elem_in_var_or_op(p0, var, scope, primed)?;
                if !matches_unique_owner_forall(p1, (var, domain, elem.expr, op_name)) {
                    return None;
                }
                Some(elem)
            }
            _ => None,
        }
    }

    fn match_elem_in_var_or_op(
        &self,
        expr: &'ast Expr<'src>,
        var: &'src str,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(UniqueOwnerElem<'ast, 'src>, Option<&'src str>)> {
        let stripped = strip_group(expr);
        if let ExprKind::Binary {
            left,
            operator,
            right,
        } = &stripped.kind
            && operator.kind == OperatorKind::In
            && matches!(strip_group(right).kind, ExprKind::Identifier(n) if n == var)
            && crate::relation::compiled::expr_avoids_names(left, &[var])
        {
            return Some((
                UniqueOwnerElem {
                    expr: left,
                    scope: scope.clone(),
                    snap: None,
                    primed,
                },
                None,
            ));
        }
        let (op_name, arg) = match &stripped.kind {
            ExprKind::Call { name, arguments }
            | ExprKind::GlobalCall {
                name, arguments, ..
            } if arguments.len() == 1 => (name.text, &arguments[0]),
            _ => return None,
        };
        if !matches!(strip_group(arg).kind, ExprKind::Identifier(n) if n == var) {
            return None;
        }
        self.match_elem_in_local_op(op_name, primed)
    }

    fn match_elem_in_local_op(
        &self,
        op_name: &'src str,
        primed: bool,
    ) -> Option<(UniqueOwnerElem<'ast, 'src>, Option<&'src str>)> {
        let LocalVal::Op { closure, snap } = self.lookup_local(op_name)? else {
            return None;
        };
        let crate::environment::Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        let params: Vec<_> = parameters.iter().collect();
        let [crate::environment::Parameter::Value(param)] = params.as_slice() else {
            return None;
        };
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(body).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::In
            || !matches!(strip_group(right).kind, ExprKind::Identifier(n) if n == *param)
            || !crate::relation::compiled::expr_avoids_names(left, &[*param])
        {
            return None;
        }
        Some((
            UniqueOwnerElem {
                expr: left,
                scope: closure.scope,
                snap: Some(snap),
                primed,
            },
            Some(op_name),
        ))
    }

    fn open_choose_domain(
        &mut self,
        domain: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
        (saved_ref, saved_set_iter): (u8, u8),
    ) -> Option<(LoopHandle, u16, u16)> {
        if let Some(filter) = self.resolve_set_filter(domain, scope, primed) {
            let saved_code = self.code.len();
            let saved_regs = self.next_reg;
            let saved_iter = self.next_iter;
            if let Some(fused) = self.open_ordered_filter_chain(&filter) {
                return Some(fused);
            }
            self.code.truncate(saved_code);
            self.next_reg = saved_regs;
            self.next_ref = saved_ref;
            self.next_set_iter = saved_set_iter;
            self.next_iter = saved_iter;
        }
        self.emit_ordered_loop_open(domain, scope, primed)
    }

    fn try_compile_choose_min_max_pair(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let is_max = match_choose_extrema_pred(var, domain, predicate, scope, self.env)?;
        let (target, d_scope, d_snap, d_primed) =
            self.unwrap_ast_or_lazy_expr(domain, scope, primed);
        let ExprKind::Set(items) = &strip_group(target).kind else {
            return None;
        };
        let [e0, e1] = items.as_slice() else {
            return None;
        };
        let saved = std::mem::replace(&mut self.locals, d_snap.to_vec());
        let pair = (|| {
            let (r0, _) = self.compile_expr(e0, &d_scope, d_primed)?;
            let (r1, _) = self.compile_expr(e1, &d_scope, d_primed)?;
            Some((r0, r1))
        })();
        self.locals = saved;
        let (r0, r1) = pair?;
        let dst = self.alloc_reg()?;
        if is_max {
            self.emit(Instr::IntBin {
                dst,
                op: super::super::ir::IntBinOp::Max,
                lhs: r0,
                rhs: r1,
            })?;
        } else {
            let cmp = self.alloc_reg()?;
            self.emit(Instr::IntCmp {
                dst: cmp,
                op: super::super::ir::CmpOp::Le,
                lhs: r0,
                rhs: r1,
            })?;
            self.emit(Instr::Move { dst, src: r0 })?;
            let keep_jmp = self.emit(Instr::JumpIfTrue {
                cond: cmp,
                target: 0,
            })?;
            self.emit(Instr::Move { dst, src: r1 })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(keep_jmp, end_pc)?;
        }
        Some((dst, RegTy::Int))
    }

    fn unwrap_ast_or_lazy_expr(
        &self,
        expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> super::UnwrappedAst<'ast, 'src> {
        let (cur_expr, cur_scope, cur_snap, cur_primed) = self.unwrap_ast_expr(expr, scope, primed);
        if let ExprKind::Identifier(name) = cur_expr.kind
            && let Some((
                _,
                LocalVal::Lazy {
                    expr: inner,
                    scope: s,
                    snap,
                    primed: p,
                    ..
                },
            )) = cur_snap.iter().rev().find(|(k, _)| *k == name)
        {
            return (
                strip_group(inner),
                s.clone(),
                std::rc::Rc::clone(snap),
                cur_primed || *p,
            );
        }
        (cur_expr, cur_scope, cur_snap, cur_primed)
    }

    pub(in crate::vm) fn compile_function(
        &mut self,
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let [bound] = bounds else { return None };
        let dom = strip_group(&bound.domain);
        match &bound.binder {
            Binder::Names(names) => {
                let [var] = names.as_slice() else {
                    return None;
                };
                // Case 1: Constant finite domain (`[i \in Server |-> ...]`, `[r \in Proc |-> ...]`)
                if let Some(keys) = self.try_materialize_const_domain(dom, scope) {
                    return self.compile_const_domain_func(
                        &bound.binder,
                        keys,
                        body,
                        scope,
                        primed,
                    );
                }
                // Case 2: Dynamic integer range `[i \in lo..hi |-> ...]`
                if let Some((lo_e, hi_e, rs, rp)) = self.match_range_expr(dom, scope, primed) {
                    return self.compile_int_range_func(
                        var.text,
                        (lo_e, hi_e, &rs, rp),
                        body,
                        scope,
                        primed,
                    );
                }
                None
            }
            Binder::Tuple { names, .. } if !names.is_empty() => {
                let keys = self.try_materialize_const_domain(dom, scope)?;
                self.compile_const_domain_func(&bound.binder, keys, body, scope, primed)
            }
            Binder::Tuple { .. } => None,
        }
    }

    fn compile_const_domain_func(
        &mut self,
        binder: &'ast Binder<'src>,
        keys: Vec<Value>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let layout = self.intern_func_layout(keys.clone())?;
        if let Binder::Names(names) = binder
            && let [var] = names.as_slice()
            && keys.len() <= MAX_UNROLL_CONST_FUNC
            && self.code.len() < 2048
            && let Some(unrolled) =
                self.try_compile_unrolled_const_func(var.text, &keys, layout, body, scope, primed)
        {
            return Some(unrolled);
        }
        let dom_id = self.intern_const_domain(keys)?;
        let buf = self.alloc_vec_buf()?;
        let iter = self.alloc_iter()?;
        let saved_ref = self.next_ref;
        let res = (|| {
            let rslot = self.alloc_ref()?;
            self.emit(Instr::VecBufInit { buf })?;
            self.emit(Instr::IterConstInit { iter, dom: dom_id })?;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterConstNextRef {
                iter,
                dst: rslot,
                done: 0,
            })?;
            let body_mark = self.next_reg;
            let body_ref_mark = self.next_ref;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let handle = LoopHandle::ConstRef {
                slot: rslot,
                iter,
                len: 0,
            };
            let bound_ok = self.bind_loop_binder(binder, &handle);
            let val_res = bound_ok.and_then(|()| self.compile_expr(body, scope, primed));
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = body_ref_mark;
            let (vr, _) = val_res?;
            self.emit(Instr::VecBufPush { buf, val: vr })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishFunc { dst, buf, layout })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        self.next_ref = saved_ref;
        res
    }

    fn try_compile_unrolled_const_func(
        &mut self,
        var: &'src str,
        keys: &[Value],
        layout: LayoutId,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_code = self.code.len();
        let saved_regs = self.next_reg;
        let saved_ref = self.next_ref;
        let buf = self.alloc_vec_buf()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            for key in keys {
                let local_len = self.locals.len();
                let mark = self.next_reg;
                let ref_mark = self.next_ref;
                self.locals.push((var, LocalVal::Const(key.clone())));
                let pushed = if let Some(rslot) = self.try_compile_ref(body, scope, primed) {
                    self.emit(Instr::VecBufPushRef { buf, src: rslot })
                } else {
                    self.compile_expr(body, scope, primed)
                        .and_then(|(vr, _)| self.emit(Instr::VecBufPush { buf, val: vr }))
                };
                self.locals.truncate(local_len);
                self.next_ref = ref_mark;
                self.reclaim_temps(mark);
                pushed?;
                if self.code.len() - saved_code > MAX_UNROLL_CODE_GROWTH {
                    return None;
                }
            }
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishFunc { dst, buf, layout })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        if res.is_none() {
            self.code.truncate(saved_code);
            self.next_reg = saved_regs;
            self.next_ref = saved_ref;
        }
        res
    }

    fn compile_int_range_func(
        &mut self,
        var: &'src str,
        (lo_e, hi_e, rs, rp): (&'ast Expr<'src>, &'ast Expr<'src>, &Scope<'ast, 'src>, bool),
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(res) =
            self.try_compile_int_range_subseq(var, (lo_e, hi_e, rs, rp), body, scope, primed)
        {
            return Some(res);
        }
        let (lo, _) = self.compile_expr(lo_e, rs, rp)?;
        let (hi, _) = self.compile_expr(hi_e, rs, rp)?;
        let buf = self.alloc_vec_buf()?;
        let iter = self.alloc_iter()?;
        let idx_reg = self.alloc_pinned_reg()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            self.emit(Instr::IterIntInit { iter, lo, hi })?;
            let head_pc = self.cur_pc()?;
            let done_jmp = self.emit(Instr::IterIntNext {
                iter,
                dst: idx_reg,
                done: 0,
            })?;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            self.locals.push((var, LocalVal::Reg(idx_reg, RegTy::Int)));
            let val_res = self.compile_expr(body, scope, primed);
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            let (vr, _) = val_res?;
            self.emit(Instr::VecBufPush { buf, val: vr })?;
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishIntFunc { dst, buf, lo })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        res
    }

    /// Lower `[k \in 1..hi |-> seq[k]]` directly to `RefSeqSubSeq(seq, 1, hi)`.
    fn try_compile_int_range_subseq(
        &mut self,
        var: &'src str,
        (lo_e, hi_e, rs, rp): (&'ast Expr<'src>, &'ast Expr<'src>, &Scope<'ast, 'src>, bool),
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if match_int_lit(lo_e) != Some(1) {
            return None;
        }
        let ExprKind::Index { target, arguments } = &strip_group(body).kind else {
            return None;
        };
        let [arg] = arguments.as_slice() else {
            return None;
        };
        if !matches!(&strip_group(arg).kind, ExprKind::Identifier(n) if *n == var)
            || !crate::relation::compiled::expr_avoids_names(target, &[var])
        {
            return None;
        }
        let saved = (self.code.len(), self.next_reg, self.next_ref);
        let res = (|| {
            let seq = self.try_compile_ref(target, scope, primed)?;
            let lo = self.alloc_reg()?;
            self.emit(Instr::LoadInt { dst: lo, imm: 1 })?;
            let (hi, _) = self.compile_expr(hi_e, rs, rp)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::RefSeqSubSeq { dst, seq, lo, hi })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_ref = saved.2;
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
        }
        res
    }

    pub(super) fn compile_set_map(
        &mut self,
        bounds: &'ast [Bound<'src>],
        element: &'ast Expr<'src>,
        union_base: Option<Reg>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let [bound] = bounds else { return None };
        let buf = self.alloc_vec_buf()?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            let prev_unordered = self.unordered_set_iter;
            self.unordered_set_iter = super::super::compile::UnorderedIterState::Allowed;
            let opened = self.emit_loop_open(&bound.domain, scope, primed);
            self.unordered_set_iter = prev_unordered;
            let (handle, head_pc, done_jmp) = opened?;
            let body_mark = self.next_reg;
            let body_ref_mark = self.next_ref;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let elem_res = self
                .bind_loop_binder(&bound.binder, &handle)
                .and_then(|()| self.compile_expr(element, scope, primed));
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = body_ref_mark;
            let (er, _) = elem_res?;
            self.emit(Instr::VecBufPush { buf, val: er })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            let dst = self.alloc_reg()?;
            if let Some(base) = union_base {
                self.emit(Instr::VecBufFinishSetUnion { dst, base, buf })?;
            } else {
                self.emit(Instr::VecBufFinishSet { dst, buf })?;
            }
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn try_compile_memo_bitset_forall(
        &mut self,
        var: &'src str,
        domain: &'ast Expr<'src>,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.loop_depth != 1 || self.locals.len() != 1 || primed {
            return None;
        }
        let outer_var = self.outer_loop_var?;
        if var == outer_var
            || !crate::relation::compiled::expr_avoids_names(body, &[outer_var])
            || !matches!(&strip_group(domain).kind, ExprKind::Identifier(n) if *n == outer_var)
        {
            return None;
        }
        let Some(LocalVal::Reg(bs_reg, RegTy::Bitset(univ))) = self.lookup_local(outer_var) else {
            return None;
        };
        let (tested, passed) = self.emit_memo_bitset_init(univ)?;
        let iter = self.alloc_iter()?;
        let elem_reg = self.alloc_pinned_reg()?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::LoadBool { dst, val: true })?;
        let (fast_true_jmp, fast_false_jmp) =
            self.emit_memo_bitset_fast_paths(bs_reg, tested, passed)?;
        self.emit(Instr::IterBitsetInit { iter, set: bs_reg })?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::IterBitsetNext {
            iter,
            dst: elem_reg,
            done: 0,
        })?;
        self.emit_memo_bitset_forall_body(
            (var, body, scope),
            (univ, elem_reg, tested, passed, dst),
            (head_pc, done_jmp, fast_true_jmp, fast_false_jmp),
        )
    }

    fn emit_memo_bitset_init(&mut self, univ: super::super::value::UnivId) -> Option<(Reg, Reg)> {
        let init_bit = self.alloc_lazy_bit()?;
        let tested = self.alloc_pinned_reg()?;
        let passed = self.alloc_pinned_reg()?;
        let zero_id = self.intern_bitset(0)?;
        let skip_init = self.emit(Instr::JumpIfLazyDone {
            bit: init_bit,
            target: 0,
        })?;
        self.emit(Instr::LoadBitset {
            dst: tested,
            univ,
            id: zero_id,
        })?;
        self.emit(Instr::LoadBitset {
            dst: passed,
            univ,
            id: zero_id,
        })?;
        self.emit(Instr::MarkLazyDone { bit: init_bit })?;
        let init_done = self.cur_pc()?;
        self.patch_jump(skip_init, init_done)?;
        Some((tested, passed))
    }

    fn emit_memo_bitset_fast_paths(
        &mut self,
        bs_reg: Reg,
        tested: Reg,
        passed: Reg,
    ) -> Option<(u16, u16)> {
        let fast_mark = self.next_reg;
        let all_passed = self.alloc_reg()?;
        self.emit(Instr::BitsetSubset {
            dst: all_passed,
            lhs: bs_reg,
            rhs: passed,
            strict: false,
        })?;
        let fast_true_jmp = self.emit(Instr::JumpIfTrue {
            cond: all_passed,
            target: 0,
        })?;
        let all_tested = self.alloc_reg()?;
        self.emit(Instr::BitsetSubset {
            dst: all_tested,
            lhs: bs_reg,
            rhs: tested,
            strict: false,
        })?;
        let fast_false_jmp = self.emit(Instr::JumpIfTrue {
            cond: all_tested,
            target: 0,
        })?;
        self.reclaim_temps(fast_mark);
        Some((fast_true_jmp, fast_false_jmp))
    }

    fn emit_memo_bitset_forall_body(
        &mut self,
        (var, body, scope): (&'src str, &'ast Expr<'src>, &Scope<'ast, 'src>),
        (univ, elem_reg, tested, passed, dst): (super::super::value::UnivId, Reg, Reg, Reg, Reg),
        (head_pc, done_jmp, fast_true_jmp, fast_false_jmp): (u16, u16, u16, u16),
    ) -> Option<(Reg, RegTy)> {
        let mark = self.next_reg;
        let cached_fail = self.emit_memo_bitset_probe(univ, elem_reg, tested, passed, head_pc)?;
        self.reclaim_temps(mark);
        let (pr, _) = self.compile_memo_forall_pred(var, elem_reg, body, scope)?;
        self.emit(Instr::BitsetSetBit {
            dst: tested,
            set: tested,
            elem: elem_reg,
            univ,
            clear: false,
        })?;
        let fail_eval = self.emit(Instr::JumpIfFalse {
            cond: pr,
            target: 0,
        })?;
        self.emit(Instr::BitsetSetBit {
            dst: passed,
            set: passed,
            elem: elem_reg,
            univ,
            clear: false,
        })?;
        self.emit(Instr::Jump { target: head_pc })?;
        let fail_pc = self.cur_pc()?;
        self.patch_jump(cached_fail, fail_pc)?;
        self.patch_jump(fail_eval, fail_pc)?;
        self.patch_jump(fast_false_jmp, fail_pc)?;
        self.emit(Instr::LoadBool { dst, val: false })?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        self.patch_jump(fast_true_jmp, end_pc)?;
        self.reclaim_temps(mark);
        Some((dst, RegTy::Bool))
    }

    fn emit_memo_bitset_probe(
        &mut self,
        univ: super::super::value::UnivId,
        elem_reg: Reg,
        tested: Reg,
        passed: Reg,
        head_pc: u16,
    ) -> Option<u16> {
        let was_tested = self.alloc_reg()?;
        self.emit(Instr::BitsetTestBit {
            dst: was_tested,
            set: tested,
            elem: elem_reg,
            univ,
            negate: false,
        })?;
        let eval_jmp = self.emit(Instr::JumpIfFalse {
            cond: was_tested,
            target: 0,
        })?;
        let was_passed = self.alloc_reg()?;
        self.emit(Instr::BitsetTestBit {
            dst: was_passed,
            set: passed,
            elem: elem_reg,
            univ,
            negate: false,
        })?;
        let cached_fail = self.emit(Instr::JumpIfFalse {
            cond: was_passed,
            target: 0,
        })?;
        self.emit(Instr::Jump { target: head_pc })?;
        let eval_pc = self.cur_pc()?;
        self.patch_jump(eval_jmp, eval_pc)?;
        Some(cached_fail)
    }

    fn compile_memo_forall_pred(
        &mut self,
        var: &'src str,
        elem_reg: Reg,
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(Reg, RegTy)> {
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        self.locals.push((var, LocalVal::Reg(elem_reg, RegTy::Any)));
        let pred_res = self.compile_expr(body, scope, false);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        pred_res
    }

    fn try_compile_filter_edges_multi(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (sources_expr, edges_expr) = match_filter_edges_multi(bound, predicate)?;
        let (verts, _) = self.compile_expr(&bound.domain, scope, primed)?;
        let (sources, _) = self.compile_expr(sources_expr, scope, primed)?;
        let (edges, _) = self.compile_expr(edges_expr, scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::FilterEdgesMulti {
            dst,
            verts,
            edges,
            sources,
        })?;
        Some((dst, RegTy::Boxed))
    }

    fn try_compile_filter_tuple_field_eq(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &strip_group(predicate).kind
        else {
            return None;
        };
        if operator.kind != OperatorKind::Equal {
            return None;
        }
        let ((idx, empty_zero), target_expr) = if let Some(m) =
            self.match_tuple_field_expr(left, var.text, scope)
            && crate::relation::compiled::expr_avoids_names(right, &[var.text])
        {
            (m, right)
        } else if let Some(m) = self.match_tuple_field_expr(right, var.text, scope)
            && crate::relation::compiled::expr_avoids_names(left, &[var.text])
        {
            (m, left)
        } else {
            return None;
        };
        let saved_ref = self.next_ref;
        let Some(set_ref) = self.try_compile_ref(&bound.domain, scope, primed) else {
            self.next_ref = saved_ref;
            return None;
        };
        let target_res = self.compile_expr(target_expr, scope, primed);
        let Some((target, _)) = target_res else {
            self.next_ref = saved_ref;
            return None;
        };
        let dst = self.alloc_reg()?;
        let ok = self.emit(Instr::RefFilterTupleFieldEq {
            dst,
            set: set_ref,
            target,
            idx,
            empty_zero,
        });
        self.next_ref = saved_ref;
        ok?;
        Some((dst, RegTy::Boxed))
    }

    fn match_tuple_field_expr(
        &self,
        expr: &'ast Expr<'src>,
        var: &str,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(u8, bool)> {
        let stripped = strip_group(expr);
        if let Some(idx) = match_direct_tuple_index(stripped, var) {
            return Some((idx, false));
        }
        let (op_name, slot, args) = match &stripped.kind {
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => (name.text, Some(*slot), arguments.as_slice()),
            ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
            _ => return None,
        };
        let [arg] = args else {
            return None;
        };
        if !matches!(&strip_group(arg).kind, ExprKind::Identifier(n) if *n == var)
            || self.lookup_local(op_name).is_some()
        {
            return None;
        }
        let op = match scope.lookup(op_name) {
            Some(crate::operators::Lookup::Operator(op)) => op,
            Some(_) => return None,
            None => std::borrow::Cow::Borrowed(
                slot.and_then(|sl| self.env.global_slot(op_name, sl)?.operator.as_ref())
                    .or_else(|| self.env.operator(op_name))?,
            ),
        };
        let crate::environment::Target::Definition { parameters, body } = op.target else {
            return None;
        };
        if parameters.len() != 1 {
            return None;
        }
        let Some(crate::environment::Parameter::Value(pname)) = parameters.iter().next() else {
            return None;
        };
        let b = strip_group(body);
        if let Some(idx) = match_direct_tuple_index(b, pname) {
            return Some((idx, false));
        }
        match_empty_zero_tuple_index(b, pname, self.env)
    }

    pub(super) fn compile_set_filter_value(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(res) = self.try_compile_filter_edges_multi(bound, predicate, scope, primed) {
            return Some(res);
        }
        if let Some(res) = self.try_compile_filter_tuple_field_eq(bound, predicate, scope, primed) {
            return Some(res);
        }
        if let Some(res) = self.try_compile_filter_two_field_rec(bound, predicate, scope, primed) {
            return Some(res);
        }
        let buf = self.alloc_vec_buf()?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            let prev_unordered = self.unordered_set_iter;
            self.unordered_set_iter = super::super::compile::UnorderedIterState::Allowed;
            let opened = self.emit_loop_open(&bound.domain, scope, primed);
            self.unordered_set_iter = prev_unordered;
            let (handle, head_pc, done_jmp) = opened?;
            let body_mark = self.next_reg;
            let body_ref_mark = self.next_ref;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let pred_res = self
                .bind_loop_binder(&bound.binder, &handle)
                .and_then(|()| self.compile_expr(predicate, scope, primed));
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = body_ref_mark;
            let (pr, _) = pred_res?;
            let _: u16 = self.emit(Instr::JumpIfFalse {
                cond: pr,
                target: head_pc,
            })?;
            let elem_reg = match handle {
                LoopHandle::Bitset { reg, .. }
                | LoopHandle::BitsetPowerSet { reg, .. }
                | LoopHandle::Int { reg, .. }
                | LoopHandle::Boxed { reg, .. } => reg,
                LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot, .. } => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::RefToBox { dst: r, src: slot })?;
                    r
                }
            };
            self.emit(Instr::VecBufPush { buf, val: elem_reg })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishSet { dst, buf })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }

    fn try_compile_filter_two_field_rec(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let Binder::Names(names) = &bound.binder else {
            return None;
        };
        let [var] = names.as_slice() else {
            return None;
        };
        let filter = ResolvedFilter {
            var: var.text,
            domain: &bound.domain,
            pred: predicate,
            scope: scope.clone(),
            snap: std::rc::Rc::from(self.locals.as_slice()),
            primed,
        };
        let buf = self.alloc_vec_buf()?;
        let saved = (
            self.code.len(),
            self.next_reg,
            self.next_ref,
            self.next_set_iter,
        );
        let prev_unordered = self.unordered_set_iter;
        self.unordered_set_iter = super::super::compile::UnorderedIterState::Allowed;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            let (handle, head_pc, done_jmp) = self.try_open_record_two_field_filter(&filter)?;
            let body_mark = self.next_reg;
            let LoopHandle::SetRef { slot } = handle else {
                return None;
            };
            let r = self.alloc_reg()?;
            self.emit(Instr::RefToBox { dst: r, src: slot })?;
            self.emit(Instr::VecBufPush { buf, val: r })?;
            self.reclaim_temps(body_mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFinishSet { dst, buf })?;
            Some((dst, RegTy::Boxed))
        })();
        self.unordered_set_iter = prev_unordered;
        self.next_vec_buf = buf;
        self.next_ref = saved.2;
        self.next_set_iter = saved.3;
        if res.is_none() {
            self.code.truncate(saved.0);
            self.next_reg = saved.1;
        }
        res
    }

    pub(super) fn bind_loop_binder(
        &mut self,
        binder: &'ast Binder<'src>,
        handle: &LoopHandle,
    ) -> Option<()> {
        match binder {
            Binder::Names(names) => {
                let [var] = names.as_slice() else {
                    return None;
                };
                self.bind_loop_var(var.text, handle);
                Some(())
            }
            Binder::Tuple { names, .. } if !names.is_empty() => {
                self.bind_tuple_loop_var(names, handle)
            }
            Binder::Tuple { .. } => None,
        }
    }

    fn emit_assert_seq_len(&mut self, len_r: Reg, arity: i32) -> Option<()> {
        let exp_r = self.alloc_reg()?;
        let ok_r = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: exp_r,
            imm: arity,
        })?;
        self.emit(Instr::ValEq {
            dst: ok_r,
            lhs: len_r,
            rhs: exp_r,
            negate: false,
        })?;
        let ok_jmp = self.emit(Instr::JumpIfTrue {
            cond: ok_r,
            target: 0,
        })?;
        self.emit(Instr::Deopt)?;
        let ok_pc = self.cur_pc()?;
        self.patch_jump(ok_jmp, ok_pc)?;
        Some(())
    }

    fn bind_tuple_loop_var(
        &mut self,
        names: &'ast [Name<'src>],
        handle: &LoopHandle,
    ) -> Option<()> {
        let arity = i32::try_from(names.len()).ok()?;
        let len_r = self.alloc_reg()?;
        match *handle {
            LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => {
                self.emit(Instr::RefSeqLenOrNeg {
                    dst: len_r,
                    src: slot,
                })?;
                self.emit_assert_seq_len(len_r, arity)?;
                for (i, name) in names.iter().enumerate() {
                    let idx_r = self.alloc_reg()?;
                    self.emit(Instr::LoadInt {
                        dst: idx_r,
                        imm: i32::try_from(i + 1).ok()?,
                    })?;
                    let elem_slot = self.alloc_ref()?;
                    self.emit(Instr::BorrowTupleAt {
                        dst: elem_slot,
                        base: slot,
                        idx: idx_r,
                    })?;
                    self.locals.push((name.text, LocalVal::Ref(elem_slot)));
                }
                Some(())
            }
            LoopHandle::Boxed { reg } => {
                self.emit(Instr::BoxLen {
                    dst: len_r,
                    target: reg,
                })?;
                self.emit_assert_seq_len(len_r, arity)?;
                for (i, name) in names.iter().enumerate() {
                    let idx_r = self.alloc_reg()?;
                    self.emit(Instr::LoadInt {
                        dst: idx_r,
                        imm: i32::try_from(i + 1).ok()?,
                    })?;
                    let elem_r = self.alloc_reg()?;
                    self.emit(Instr::BoxIndex {
                        dst: elem_r,
                        target: reg,
                        key: idx_r,
                    })?;
                    self.locals
                        .push((name.text, LocalVal::Reg(elem_r, RegTy::Any)));
                }
                Some(())
            }
            LoopHandle::Int { .. }
            | LoopHandle::Bitset { .. }
            | LoopHandle::BitsetPowerSet { .. } => None,
        }
    }

    fn emit_set_sum_step(
        &mut self,
        f_reg: Reg,
        key_reg: Reg,
        (acc_reg, abs_reg, zero_reg): (Reg, Reg, Reg),
    ) -> Option<()> {
        let val_r = self.alloc_reg()?;
        self.emit(Instr::BoxIndex {
            dst: val_r,
            target: f_reg,
            key: key_reg,
        })?;
        let is_neg = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: is_neg,
            op: super::super::ir::CmpOp::Lt,
            lhs: val_r,
            rhs: zero_reg,
        })?;
        let abs_v = self.alloc_reg()?;
        self.emit(Instr::Move {
            dst: abs_v,
            src: val_r,
        })?;
        let nonneg_jmp = self.emit(Instr::JumpIfFalse {
            cond: is_neg,
            target: 0,
        })?;
        self.emit(Instr::IntNeg {
            dst: abs_v,
            src: val_r,
        })?;
        let add_pc = self.cur_pc()?;
        self.patch_jump(nonneg_jmp, add_pc)?;
        self.emit(Instr::IntBin {
            dst: abs_reg,
            op: super::super::ir::IntBinOp::Add,
            lhs: abs_reg,
            rhs: abs_v,
        })?;
        self.emit(Instr::IntBin {
            dst: acc_reg,
            op: super::super::ir::IntBinOp::Add,
            lhs: acc_reg,
            rhs: val_r,
        })?;
        Some(())
    }

    /// Lower a recursive set-sum call `Sum(f, S)` to an in-place loop over `S`
    /// with overflow-order soundness (`sum |f[x]| <= i32::MAX`, else deopt).
    pub(in crate::vm) fn compile_set_sum_call(
        &mut self,
        pat: crate::operators::SetSumPattern,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let (f_reg, _) = self.compile_expr(&args[pat.func_arg_idx], scope, primed)?;
        let acc_reg = self.alloc_reg()?;
        let abs_reg = self.alloc_reg()?;
        let zero_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: acc_reg,
            imm: 0,
        })?;
        self.emit(Instr::LoadInt {
            dst: abs_reg,
            imm: 0,
        })?;
        self.emit(Instr::LoadInt {
            dst: zero_reg,
            imm: 0,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            let (handle, head_pc, done_jmp) =
                self.emit_loop_open(&args[pat.set_arg_idx], scope, primed)?;
            let mark = self.next_reg;
            let key_reg = match handle {
                LoopHandle::Bitset { reg, .. }
                | LoopHandle::BitsetPowerSet { reg, .. }
                | LoopHandle::Int { reg, .. }
                | LoopHandle::Boxed { reg } => reg,
                LoopHandle::ConstRef { slot, .. } | LoopHandle::SetRef { slot } => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::RefUnboxScalar { dst: r, src: slot })?;
                    r
                }
            };
            self.emit_set_sum_step(f_reg, key_reg, (acc_reg, abs_reg, zero_reg))?;
            self.reclaim_temps(mark);
            self.emit(Instr::Jump { target: head_pc })?;
            let after_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, after_pc)?;
            Some((acc_reg, RegTy::Int))
        })();
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        res
    }
}

fn split_hoistable_quant_body<'ast, 'src>(
    is_forall: bool,
    body: &'ast Expr<'src>,
    inner_var: &str,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>, bool)> {
    let b = strip_group(body);
    let avoids = |e: &Expr<'_>| crate::relation::compiled::expr_avoids_names(e, &[inner_var]);
    if is_forall {
        if let ExprKind::Binary {
            left,
            operator,
            right,
        } = &b.kind
            && operator.kind == OperatorKind::Implies
            && avoids(left)
        {
            return Some((left, right, false));
        }
        if let ExprKind::Prefix { operator, operand } = &b.kind
            && operator.kind == OperatorKind::Not
            && let Some((l, r)) = split_two_and(strip_group(operand))
            && avoids(l)
        {
            return Some((l, r, true));
        }
    } else if let Some((l, r)) = split_two_and(b)
        && avoids(l)
    {
        return Some((l, r, false));
    }
    None
}

fn split_two_and<'ast, 'src>(
    expr: &'ast Expr<'src>,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    match &strip_group(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::And => Some((left, right)),
        ExprKind::Junction {
            kind: OperatorKind::And,
            items,
        } if items.len() == 2 => Some((&items[0].operand, &items[1].operand)),
        _ => None,
    }
}

/// Match `\A y \in dom : (x <= y | y >= x)` (`Some(false)` = Min) or
/// `\A y \in dom : (y <= x | x >= y)` (`Some(true)` = Max) when `dom` is the
/// same identifier as the enclosing `CHOOSE x \in dom`.
pub(super) fn match_exists_field_eq_var<'ast, 'src>(
    expr: &'ast Expr<'src>,
    outer_var: &str,
) -> Option<(&'ast Expr<'src>, &'src str)> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::Exists,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(expr).kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [m_var] = names.as_slice() else {
        return None;
    };
    if m_var.text == outer_var
        || !crate::relation::compiled::expr_avoids_names(&bound.domain, &[outer_var])
    {
        return None;
    }
    let (field_name, rhs) = match_record_field_eq(body, m_var.text)?;
    matches!(&strip_group(rhs).kind, ExprKind::Identifier(n) if *n == outer_var)
        .then_some((&bound.domain, field_name))
}

fn match_forall_second_field_guard<'ast, 'src>(
    body: &'ast Expr<'src>,
    var: &str,
) -> Option<(&'src str, &'ast Expr<'src>, Option<&'ast Expr<'src>>)> {
    let stripped = strip_group(body);
    if let ExprKind::Binary {
        left,
        operator,
        right,
    } = &stripped.kind
        && operator.kind == OperatorKind::NotEqual
    {
        if let Some(f) = match_direct_field_access(left, var)
            && crate::relation::compiled::expr_avoids_names(right, &[var])
        {
            return Some((f, right, None));
        }
        if let Some(f) = match_direct_field_access(right, var)
            && crate::relation::compiled::expr_avoids_names(left, &[var])
        {
            return Some((f, left, None));
        }
    }
    if let ExprKind::Prefix { operator, operand } = &stripped.kind
        && operator.kind == OperatorKind::Not
        && let Some((lhs, rhs)) = split_two_and(operand)
        && let Some((f, key)) = match_record_field_eq(lhs, var)
    {
        return Some((f, key, Some(rhs)));
    }
    None
}

fn match_choose_extrema_pred<'ast, 'src>(
    var: &'src str,
    domain: &Expr<'src>,
    predicate: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &crate::Environment<'ast, 'src>,
) -> Option<bool> {
    let ExprKind::Identifier(dom_name) = &strip_group(domain).kind else {
        return None;
    };
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(predicate).kind
    else {
        return None;
    };
    let [bound] = bounds.as_slice() else {
        return None;
    };
    let ExprKind::Identifier(inner_dom) = &strip_group(&bound.domain).kind else {
        return None;
    };
    if inner_dom != dom_name {
        return None;
    }
    let Binder::Names(names) = &bound.binder else {
        return None;
    };
    let [y_ident] = names.as_slice() else {
        return None;
    };
    let y = y_ident.text;
    if y == var {
        return None;
    }
    let (op_kind, left, right) = super::match_binary_builtin(body, scope, env)?;
    let (ExprKind::Identifier(l), ExprKind::Identifier(r)) =
        (&strip_group(left).kind, &strip_group(right).kind)
    else {
        return None;
    };
    match op_kind {
        OperatorKind::LessEqual if *l == var && *r == y => Some(false),
        OperatorKind::GreaterEqual if *l == y && *r == var => Some(false),
        OperatorKind::LessEqual if *l == y && *r == var => Some(true),
        OperatorKind::GreaterEqual if *l == var && *r == y => Some(true),
        _ => None,
    }
}
