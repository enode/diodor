//! Bitset-native `SubDag` / `Linearize` DAG fusion for the Tier 2 register bytecode VM.
//!
//! Recognizes recursive DAG linearization of the form:
//! ```tla
//! Linearize(dag, l) == IF Vertices(dag) = {base} THEN <<>> ELSE
//!     LET dL == SubDag(dag, {l})
//!         prevL == PreviousLeader(dL, Round(l))
//!         dP == SubDag(dag, {prevL})
//!         rem == Vertices(dL) \ Vertices(dP)
//!     IN Linearize(dP, prevL) \o OrderSet(rem \ {l}) \o <<l>>
//! ```
//! and lowers the entire recursion to a single `DagReachEntry` lookup, a single
//! precomputation pass over the root subgraph's `<= 64` vertices, a bitmask-only
//! recursion loop (`DagLinRun`), and ONE final sequence materialization.

use diodor_syntax::{
    Binder, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
    QuantifierBindings, QuantifierKind,
};
use diodor_values::Value;

use crate::environment::{Environment, OperatorClosure, Parameter, Parameters, Scope, Target};
use crate::operators::Lookup;

use super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::Instr;
use super::super::value::Reg;
use super::match_binary_builtin;
use super::recursion::{
    LinearCombine, closure_is_pure_state_free, is_empty_tuple_expr, is_ident_expr,
    match_dag_descendants, match_linear_combine, match_order_set_body, rec_op_identity,
};

enum BaseVert<'ast, 'src> {
    Expr(&'ast Expr<'src>),
    Const(Value),
}

struct DagLinPlan<'ast, 'src> {
    dag_idx: usize,
    dag_param: &'src str,
    leader_param: &'src str,
    base_v: BaseVert<'ast, 'src>,
    init_key_expr: &'ast Expr<'src>,
    prev_scope: Scope<'ast, 'src>,
    choose_var: &'src str,
    is_leader_expr: &'ast Expr<'src>,
    key_expr: &'ast Expr<'src>,
    exact_max: bool,
}

type OpKey = (usize, usize);

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Attempt to fuse a `SubDag`/`Linearize` recursive call into bitset-native
    /// DAG execution (with `RecMemoLookup` / `RecMemoStore` when pure and state-free).
    pub(super) fn try_compile_dag_linearize(
        &mut self,
        (parameters, body, op_scope): (
            Parameters<'ast, 'src>,
            &'ast Expr<'src>,
            &Scope<'ast, 'src>,
        ),
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let plan = match_dag_linearize(parameters, body, op_scope, self.env)?;
        let body_addr = std::ptr::from_ref(body).addr();
        let params = [plan.dag_param, plan.leader_param];
        let pure_memo_id =
            closure_is_pure_state_free(body, op_scope, self.env, &params).then(|| {
                rec_op_identity(
                    body_addr,
                    op_scope.identity_addr(),
                    std::ptr::from_ref(self.env).addr(),
                )
            });
        let mark = (
            self.code.len(),
            self.next_reg,
            self.next_pinned,
            self.next_ref,
        );
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let res =
            self.emit_dag_linearize(&plan, op_scope, args, caller_scope, primed, pure_memo_id);
        self.inline_depth -= 1;
        self.call_stack.pop();
        if res.is_none() {
            self.code.truncate(mark.0);
            self.next_reg = mark.1;
            self.next_pinned = mark.2;
            self.next_ref = mark.3;
        }
        res
    }

    fn emit_dag_linearize(
        &mut self,
        plan: &DagLinPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
        pure_memo_id: Option<u64>,
    ) -> Option<(Reg, RegTy)> {
        let (a0, _) = self.compile_expr(&args[0], caller_scope, primed)?;
        let (a1, _) = self.compile_expr(&args[1], caller_scope, primed)?;
        let key0 = self.alloc_pinned_reg()?;
        let key1 = self.alloc_pinned_reg()?;
        let out_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move { dst: key0, src: a0 })?;
        self.emit(Instr::Move { dst: key1, src: a1 })?;
        let (dag_r, leader_r) = if plan.dag_idx == 0 {
            (key0, key1)
        } else {
            (key1, key0)
        };
        let memo_jumps = if let Some(op_id) = pure_memo_id {
            let site = self.intern_rec_op_id(op_id)?;
            let miss_jmp = self.emit(Instr::RecMemoLookup {
                dst: out_reg,
                arg0: key0,
                arg1: key1,
                site,
                miss: 0,
            })?;
            let hit_jmp = self.emit(Instr::Jump { target: 0 })?;
            let miss_pc = self.cur_pc()?;
            self.patch_jump(miss_jmp, miss_pc)?;
            Some((site, hit_jmp))
        } else {
            None
        };
        self.emit_dag_linearize_core(plan, op_scope, (dag_r, leader_r, out_reg), primed)?;
        if let Some((site, hit_jmp)) = memo_jumps {
            self.emit(Instr::RecMemoStore {
                val: out_reg,
                arg0: key0,
                arg1: key1,
                site,
            })?;
            let done_pc = self.cur_pc()?;
            self.patch_jump(hit_jmp, done_pc)?;
        }
        Some((out_reg, RegTy::Boxed))
    }

    fn emit_dag_linearize_core(
        &mut self,
        plan: &DagLinPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        (dag_r, leader_r, out_reg): (Reg, Reg, Reg),
        primed: bool,
    ) -> Option<()> {
        let saved_locals = std::mem::take(&mut self.locals);
        let res = (|| {
            let mark = self.next_reg;
            let (base_r, _) = match &plan.base_v {
                BaseVert::Expr(e) => self.compile_expr(e, op_scope, primed)?,
                BaseVert::Const(v) => self.emit_const_value(v)?,
            };
            let base_jmp = self.emit(Instr::DagLinInit {
                dag: dag_r,
                leader: leader_r,
                base_v: base_r,
                base_hit: 0,
            })?;
            self.reclaim_temps(mark);
            self.emit_dag_lin_precompute_loop(plan, primed)?;
            self.locals
                .push((plan.leader_param, LocalVal::Reg(leader_r, RegTy::Any)));
            let init_key = self.compile_expr(plan.init_key_expr, op_scope, primed);
            self.locals.clear();
            let (init_key_r, _) = init_key?;
            self.emit(Instr::DagLinRun {
                dst: out_reg,
                init_key: init_key_r,
                exact_max: plan.exact_max,
            })?;
            let done_jmp = self.emit(Instr::Jump { target: 0 })?;
            let base_pc = self.cur_pc()?;
            self.patch_jump(base_jmp, base_pc)?;
            let (empty, _) = self.emit_const_value(&Value::empty_tuple())?;
            self.emit(Instr::Move {
                dst: out_reg,
                src: empty,
            })?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(done_jmp, end_pc)?;
            Some(())
        })();
        self.locals = saved_locals;
        res
    }

    fn emit_dag_lin_precompute_loop(
        &mut self,
        plan: &DagLinPlan<'ast, 'src>,
        primed: bool,
    ) -> Option<()> {
        let vert_reg = self.alloc_pinned_reg()?;
        let head_pc = self.cur_pc()?;
        let done_jmp = self.emit(Instr::DagLinIterNext {
            dst: vert_reg,
            done: 0,
        })?;
        let mark = self.next_reg;
        let ref_mark = self.next_ref;
        self.loop_depth += 1;
        self.locals
            .push((plan.choose_var, LocalVal::Reg(vert_reg, RegTy::Any)));
        let body_res = (|| {
            let (is_ldr, _) = self.compile_expr(plan.is_leader_expr, &plan.prev_scope, primed)?;
            self.emit(Instr::JumpIfFalse {
                cond: is_ldr,
                target: head_pc,
            })?;
            let (key_r, _) = self.compile_expr(plan.key_expr, &plan.prev_scope, primed)?;
            self.emit(Instr::DagLinMarkLeader { key: key_r })?;
            Some(())
        })();
        self.locals.clear();
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        self.reclaim_temps(mark);
        body_res?;
        self.emit(Instr::Jump { target: head_pc })?;
        let done_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, done_pc)?;
        Some(())
    }
}

fn match_dag_linearize<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<DagLinPlan<'ast, 'src>> {
    let mut it = parameters.iter();
    let (Some(Parameter::Value(p0)), Some(Parameter::Value(p1)), None) =
        (it.next(), it.next(), it.next())
    else {
        return None;
    };
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_group(body).kind
    else {
        return None;
    };
    if !is_empty_tuple_expr(then_branch, env) {
        return None;
    }
    let (dag_idx, leader_idx, dag_param, leader_param, base_v) =
        if let Some(bv) = match_vertices_eq_singleton(condition, p0, scope, env) {
            (0, 1, p0, p1, bv)
        } else {
            let bv = match_vertices_eq_singleton(condition, p1, scope, env)?;
            (1, 0, p1, p0, bv)
        };
    if let BaseVert::Expr(e) = &base_v
        && !crate::relation::compiled::expr_avoids_names(e, &[p0, p1])
    {
        return None;
    }
    let prev = match_dag_linearize_step(
        else_branch,
        body,
        (dag_idx, leader_idx, dag_param, leader_param),
        scope,
        env,
    )?;
    Some(DagLinPlan {
        dag_idx,
        dag_param,
        leader_param,
        base_v,
        init_key_expr: prev.init_key_expr,
        prev_scope: prev.scope,
        choose_var: prev.choose_var,
        is_leader_expr: prev.is_leader_expr,
        key_expr: prev.key_expr,
        exact_max: prev.exact_max,
    })
}

fn match_dag_linearize_step<'ast, 'src>(
    else_branch: &'ast Expr<'src>,
    body: &'ast Expr<'src>,
    (dag_idx, leader_idx, dag_param, leader_param): (usize, usize, &'src str, &'src str),
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<PrevLeaderMatch<'ast, 'src>> {
    let (defs, inner) = collect_four_nullary_lets(else_branch)?;
    let (dl_name, dl_body) = defs[0];
    let (prev_name, prev_body) = defs[1];
    let (prev_dag_name, prev_dag_body) = defs[2];
    let (rem_name, rem_body) = defs[3];
    if !match_subdag_call(dl_body, dag_param, leader_param, scope, env)
        || !(match_subdag_call(prev_dag_body, dag_param, prev_name, scope, env)
            || match_subdag_call(prev_dag_body, dl_name, prev_name, scope, env))
        || !match_vertices_diff(rem_body, dl_name, prev_dag_name, scope, env)
    {
        return None;
    }
    let prev = match_prev_leader_call(prev_body, dl_name, leader_param, scope, env)?;
    let LinearCombine::Concat {
        suffixes,
        next_args,
    } = match_linear_combine(strip_group(inner), body, 2, scope, env)?
    else {
        return None;
    };
    let [suf0, suf1] = suffixes.as_slice() else {
        return None;
    };
    if !is_ident_expr(&next_args[dag_idx], prev_dag_name)
        || !is_ident_expr(&next_args[leader_idx], prev_name)
        || !match_order_set_minus_singleton(suf0, rem_name, leader_param, scope, env)
        || !is_singleton_tuple(suf1, leader_param)
    {
        return None;
    }
    Some(prev)
}

struct PrevLeaderMatch<'ast, 'src> {
    init_key_expr: &'ast Expr<'src>,
    scope: Scope<'ast, 'src>,
    choose_var: &'src str,
    is_leader_expr: &'ast Expr<'src>,
    key_expr: &'ast Expr<'src>,
    exact_max: bool,
}

fn collect_four_nullary_lets<'ast, 'src>(
    expr: &'ast Expr<'src>,
) -> Option<([(&'src str, &'ast Expr<'src>); 4], &'ast Expr<'src>)> {
    let mut defs = Vec::with_capacity(4);
    let mut cur = strip_group(expr);
    while let ExprKind::Let { definitions, body } = &cur.kind {
        for def in definitions {
            let LocalDefinition {
                kind:
                    LocalDefinitionKind::Operator {
                        name: OperatorName::Named(n),
                        parameters,
                        body: dbody,
                        ..
                    },
                ..
            } = def
            else {
                return None;
            };
            if !parameters.is_empty() {
                return None;
            }
            defs.push((n.text, dbody));
        }
        cur = strip_group(body);
    }
    let [d0, d1, d2, d3] = defs.as_slice() else {
        return None;
    };
    Some(([*d0, *d1, *d2, *d3], cur))
}

fn resolve_call_closure<'ast, 'src>(
    expr: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<(OperatorClosure<'ast, 'src>, &'ast [Expr<'src>])> {
    let (name, slot, args) = match &strip_group(expr).kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        _ => return None,
    };
    if let Some(Lookup::Operator(op)) = scope.lookup(name) {
        return Some((op.into_owned(), args));
    }
    if scope.lookup(name).is_some() {
        return None;
    }
    let op = slot
        .and_then(|s| env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| env.operator(name))?
        .clone();
    Some((op, args))
}

fn is_tuple_proj_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    arg_name: &str,
    idx: i32,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> bool {
    if is_tuple_idx(expr, arg_name, idx) {
        return true;
    }
    let Some((op, args)) = resolve_call_closure(expr, scope, env) else {
        return false;
    };
    let [arg] = args else { return false };
    if !is_ident_expr(arg, arg_name) {
        return false;
    }
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    let mut it = parameters.iter();
    let (Some(Parameter::Value(p)), None) = (it.next(), it.next()) else {
        return false;
    };
    is_tuple_idx(body, p, idx)
}

fn is_tuple_idx(expr: &Expr<'_>, var: &str, expected: i32) -> bool {
    let ExprKind::Index { target, arguments } = &strip_group(expr).kind else {
        return false;
    };
    let [idx_expr] = arguments.as_slice() else {
        return false;
    };
    is_ident_expr(target, var)
        && match &strip_group(idx_expr).kind {
            ExprKind::Int(n) => *n == expected,
            ExprKind::Integer(lit) => {
                diodor_values::parse_integer_literal(lit).ok() == Some(expected)
            }
            _ => false,
        }
}

fn is_singleton_set(expr: &Expr<'_>, name: &str) -> bool {
    matches!(&strip_group(expr).kind, ExprKind::Set(items) if matches!(items.as_slice(), [x] if is_ident_expr(x, name)))
}

fn is_singleton_tuple(expr: &Expr<'_>, name: &str) -> bool {
    matches!(&strip_group(expr).kind, ExprKind::Tuple(items) if matches!(items.as_slice(), [x] if is_ident_expr(x, name)))
}

fn match_vertices_eq_singleton<'ast, 'src>(
    cond: &'ast Expr<'src>,
    dag_param: &str,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<BaseVert<'ast, 'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(cond).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let singleton = if is_tuple_proj_call(left, dag_param, 1, scope, env) {
        right
    } else if is_tuple_proj_call(right, dag_param, 1, scope, env) {
        left
    } else {
        return None;
    };
    match &strip_group(singleton).kind {
        ExprKind::Set(items) => {
            let [base_v] = items.as_slice() else {
                return None;
            };
            Some(BaseVert::Expr(base_v))
        }
        ExprKind::ConstSlot { slot, .. } => {
            let raw = env.const_slot(*slot)?.explicit_set_raw()?;
            let [only] = raw else {
                return None;
            };
            Some(BaseVert::Const(only.clone()))
        }
        _ => None,
    }
}

fn match_vertices_diff(
    expr: &Expr<'_>,
    lhs_dag: &str,
    rhs_dag: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    matches!(
        &strip_group(expr).kind,
        ExprKind::Binary { left, operator, right }
            if operator.kind == OperatorKind::SetDifference
                && is_tuple_proj_call(left, lhs_dag, 1, scope, env)
                && is_tuple_proj_call(right, rhs_dag, 1, scope, env)
    )
}

fn match_subdag_call(
    expr: &Expr<'_>,
    dag_var: &str,
    root_var: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let Some((op, args)) = resolve_call_closure(expr, scope, env) else {
        return false;
    };
    let [a0, a1] = args else { return false };
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    let mut it = parameters.iter();
    let (Some(Parameter::Value(p0)), Some(Parameter::Value(p1)), None) =
        (it.next(), it.next(), it.next())
    else {
        return false;
    };
    let (d_param, r_param) = if is_ident_expr(a0, dag_var) && is_singleton_set(a1, root_var) {
        (p0, p1)
    } else if is_ident_expr(a1, dag_var) && is_singleton_set(a0, root_var) {
        (p1, p0)
    } else {
        return false;
    };
    match_subdag_body(body, d_param, r_param, &op.scope, env)
}

fn match_subdag_body(
    body: &Expr<'_>,
    d_param: &str,
    r_param: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_group(body).kind
    else {
        return false;
    };
    let [def0, def1] = definitions.as_slice() else {
        return false;
    };
    let (
        LocalDefinitionKind::Operator {
            name: OperatorName::Named(vs2),
            parameters: p0,
            body: b0,
            ..
        },
        LocalDefinitionKind::Operator {
            name: OperatorName::Named(es2),
            parameters: p1,
            body: b1,
            ..
        },
    ) = (&def0.kind, &def1.kind)
    else {
        return false;
    };
    if !p0.is_empty() || !p1.is_empty() {
        return false;
    }
    let ExprKind::Tuple(pair) = &strip_group(let_body).kind else {
        return false;
    };
    let [t0, t1] = pair.as_slice() else {
        return false;
    };
    is_ident_expr(t0, vs2.text)
        && is_ident_expr(t1, es2.text)
        && match_desc_union_roots(b0, d_param, r_param, scope, env)
        && match_edge_src_in_verts(b1, d_param, vs2.text, scope, env)
}

fn match_desc_union_roots(
    expr: &Expr<'_>,
    d_param: &str,
    r_param: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    if operator.kind != OperatorKind::Union {
        return false;
    }
    let desc_call = if is_ident_expr(right, r_param) {
        left
    } else if is_ident_expr(left, r_param) {
        right
    } else {
        return false;
    };
    let Some((op, args)) = resolve_call_closure(desc_call, scope, env) else {
        return false;
    };
    if args.len() != 2 {
        return false;
    }
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    let Some(plan) = match_dag_descendants(parameters, body, &op.scope, env) else {
        return false;
    };
    let arg_ok = is_ident_expr(&args[plan.graph_idx], d_param)
        && is_ident_expr(&args[plan.src_idx], r_param);
    arg_ok
        && is_tuple_proj_call(plan.verts_expr, plan.graph_param, 1, &op.scope, env)
        && is_tuple_proj_call(plan.edges_expr, plan.graph_param, 2, &op.scope, env)
}

fn match_edge_src_in_verts(
    expr: &Expr<'_>,
    d_param: &str,
    vs2_name: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::SetFilter { bound, predicate } = &strip_group(expr).kind else {
        return false;
    };
    let Binder::Names(names) = &bound.binder else {
        return false;
    };
    let [e_var] = names.as_slice() else {
        return false;
    };
    is_tuple_proj_call(&bound.domain, d_param, 2, scope, env)
        && matches!(
            &strip_group(predicate).kind,
            ExprKind::Binary { left, operator, right }
                if operator.kind == OperatorKind::In
                    && is_tuple_idx(left, e_var.text, 1)
                    && is_ident_expr(right, vs2_name)
        )
}

fn match_order_set_minus_singleton(
    expr: &Expr<'_>,
    rem_name: &str,
    leader_param: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let Some((op, args)) = resolve_call_closure(expr, scope, env) else {
        return false;
    };
    let [arg] = args else { return false };
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    if !match_order_set_body(parameters, body, &op.scope, env) {
        return false;
    }
    matches!(
        &strip_group(arg).kind,
        ExprKind::Binary { left, operator, right }
            if operator.kind == OperatorKind::SetDifference
                && is_ident_expr(left, rem_name)
                && is_singleton_set(right, leader_param)
    )
}

fn resolve_unary_op_key(
    expr: &Expr<'_>,
    arg_name: &str,
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> Option<OpKey> {
    let (op, args) = resolve_call_closure(expr, scope, env)?;
    let [arg] = args else { return None };
    if !is_ident_expr(arg, arg_name) {
        return None;
    }
    let Target::Definition { parameters, body } = op.target else {
        return None;
    };
    let mut it = parameters.iter();
    let (Some(Parameter::Value(_)), None) = (it.next(), it.next()) else {
        return None;
    };
    Some((std::ptr::from_ref(body).addr(), op.scope.identity_addr()))
}

fn split_two_conjuncts<'ast, 'src>(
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

fn match_prev_leader_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    dl_name: &str,
    leader_param: &str,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<PrevLeaderMatch<'ast, 'src>> {
    let (op, args) = resolve_call_closure(expr, scope, env)?;
    let [a0, a1] = args else { return None };
    if !is_ident_expr(a0, dl_name) {
        return None;
    }
    let init_key = resolve_unary_op_key(a1, leader_param, scope, env)?;
    let Target::Definition { parameters, body } = op.target else {
        return None;
    };
    let mut it = parameters.iter();
    let (Some(Parameter::Value(d_param)), Some(Parameter::Value(r_param)), None) =
        (it.next(), it.next(), it.next())
    else {
        return None;
    };
    let ExprKind::Choose {
        binder: Binder::Names(names),
        domain: Some(dom),
        predicate,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let [c_var] = names.as_slice() else {
        return None;
    };
    if !is_tuple_proj_call(dom, d_param, 1, &op.scope, env) {
        return None;
    }
    let (c0, c1) = split_two_conjuncts(predicate)?;
    let is_ldr_key = resolve_unary_op_key(c0, c_var.text, &op.scope, env)?;
    let (key_expr, exact_max) = match_prev_leader_max_cond(
        c1,
        (d_param, r_param, c_var.text),
        (is_ldr_key, init_key),
        &op.scope,
        env,
    )?;
    Some(PrevLeaderMatch {
        init_key_expr: a1,
        scope: op.scope,
        choose_var: c_var.text,
        is_leader_expr: c0,
        key_expr,
        exact_max,
    })
}

fn match_prev_leader_max_cond<'ast, 'src>(
    cond: &'ast Expr<'src>,
    (d_param, r_param, c_var): (&str, &str, &str),
    (ldr_key, key_op): (OpKey, OpKey),
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<(&'ast Expr<'src>, bool)> {
    if let Some(ke) = match_prev_leader_eq_max(
        cond,
        (d_param, r_param, c_var),
        (ldr_key, key_op),
        scope,
        env,
    ) {
        return Some((ke, true));
    }
    let ke = match_prev_leader_forall_le(
        cond,
        (d_param, r_param, c_var),
        (ldr_key, key_op),
        scope,
        env,
    )?;
    Some((ke, false))
}

fn match_prev_leader_eq_max<'ast, 'src>(
    cond: &'ast Expr<'src>,
    (d_param, r_param, c_var): (&str, &str, &str),
    (ldr_key, key_op): (OpKey, OpKey),
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(cond).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::Equal {
        return None;
    }
    let (key_expr, max_call) = if resolve_unary_op_key(left, c_var, scope, env) == Some(key_op) {
        (left.as_ref(), right.as_ref())
    } else if resolve_unary_op_key(right, c_var, scope, env) == Some(key_op) {
        (right.as_ref(), left.as_ref())
    } else {
        return None;
    };
    let (max_op, max_args) = resolve_call_closure(max_call, scope, env)?;
    let [set_map] = max_args else { return None };
    if !is_max_op_def(&max_op, env) {
        return None;
    }
    match_max_filter_map(set_map, (d_param, r_param), (ldr_key, key_op), scope, env)
        .then_some(key_expr)
}

fn match_max_filter_map(
    set_map: &Expr<'_>,
    (d_param, r_param): (&str, &str),
    (ldr_key, key_op): (OpKey, OpKey),
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let ExprKind::SetMap { element, bounds } = &strip_group(set_map).kind else {
        return false;
    };
    let [mb] = bounds.as_slice() else {
        return false;
    };
    let Binder::Names(m_names) = &mb.binder else {
        return false;
    };
    let [m_var] = m_names.as_slice() else {
        return false;
    };
    if resolve_unary_op_key(element, m_var.text, scope, env) != Some(key_op) {
        return false;
    }
    let ExprKind::SetFilter { bound, predicate } = &strip_group(&mb.domain).kind else {
        return false;
    };
    let Binder::Names(f_names) = &bound.binder else {
        return false;
    };
    let [f_var] = f_names.as_slice() else {
        return false;
    };
    is_tuple_proj_call(&bound.domain, d_param, 1, scope, env)
        && match_leader_and_lt_r(
            predicate,
            f_var.text,
            r_param,
            (ldr_key, key_op),
            scope,
            env,
        )
}

fn match_prev_leader_forall_le<'ast, 'src>(
    cond: &'ast Expr<'src>,
    (d_param, r_param, c_var): (&str, &str, &str),
    (ldr_key, key_op): (OpKey, OpKey),
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<&'ast Expr<'src>> {
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body,
    } = &strip_group(cond).kind
    else {
        return None;
    };
    let [b] = bounds.as_slice() else { return None };
    let Binder::Names(names) = &b.binder else {
        return None;
    };
    let [y_var] = names.as_slice() else {
        return None;
    };
    if !is_tuple_proj_call(&b.domain, d_param, 1, scope, env) {
        return None;
    }
    let ExprKind::Binary {
        left: ant,
        operator: imp,
        right: rhs_expr,
    } = &strip_group(body).kind
    else {
        return None;
    };
    if imp.kind != OperatorKind::Implies
        || !match_leader_and_lt_r(ant, y_var.text, r_param, (ldr_key, key_op), scope, env)
    {
        return None;
    }
    let (op_kind, left, right) = match_binary_builtin(rhs_expr, scope, env)?;
    match op_kind {
        OperatorKind::LessEqual
            if resolve_unary_op_key(left, y_var.text, scope, env) == Some(key_op)
                && resolve_unary_op_key(right, c_var, scope, env) == Some(key_op) =>
        {
            Some(right)
        }
        OperatorKind::GreaterEqual
            if resolve_unary_op_key(right, y_var.text, scope, env) == Some(key_op)
                && resolve_unary_op_key(left, c_var, scope, env) == Some(key_op) =>
        {
            Some(left)
        }
        _ => None,
    }
}

fn match_leader_and_lt_r(
    pred: &Expr<'_>,
    var: &str,
    r_param: &str,
    (ldr_key, key_op): (OpKey, OpKey),
    scope: &Scope<'_, '_>,
    env: &Environment<'_, '_>,
) -> bool {
    let Some((a, b)) = split_two_conjuncts(pred) else {
        return false;
    };
    let is_lt_r = |e: &Expr<'_>| match match_binary_builtin(e, scope, env) {
        Some((OperatorKind::Less, left, right)) => {
            resolve_unary_op_key(left, var, scope, env) == Some(key_op)
                && is_ident_expr(right, r_param)
        }
        Some((OperatorKind::Greater, left, right)) => {
            resolve_unary_op_key(right, var, scope, env) == Some(key_op)
                && is_ident_expr(left, r_param)
        }
        _ => false,
    };
    (resolve_unary_op_key(a, var, scope, env) == Some(ldr_key) && is_lt_r(b))
        || (resolve_unary_op_key(b, var, scope, env) == Some(ldr_key) && is_lt_r(a))
}

fn is_max_op_def(op: &OperatorClosure<'_, '_>, env: &Environment<'_, '_>) -> bool {
    let Target::Definition { parameters, body } = op.target else {
        return false;
    };
    let mut it = parameters.iter();
    let (Some(Parameter::Value(s_param)), None) = (it.next(), it.next()) else {
        return false;
    };
    let ExprKind::Choose {
        binder: Binder::Names(x_names),
        domain: Some(x_dom),
        predicate,
    } = &strip_group(body).kind
    else {
        return false;
    };
    let [x_var] = x_names.as_slice() else {
        return false;
    };
    if !is_ident_expr(x_dom, s_param) {
        return false;
    }
    let ExprKind::Quantifier {
        kind: QuantifierKind::ForAll,
        bindings: QuantifierBindings::Bounded(bounds),
        body: qbody,
    } = &strip_group(predicate).kind
    else {
        return false;
    };
    let [yb] = bounds.as_slice() else {
        return false;
    };
    let Binder::Names(y_names) = &yb.binder else {
        return false;
    };
    let [y_var] = y_names.as_slice() else {
        return false;
    };
    if !is_ident_expr(&yb.domain, s_param) {
        return false;
    }
    matches!(
        match_binary_builtin(qbody, &op.scope, env),
        Some((OperatorKind::LessEqual, left, right))
            if is_ident_expr(left, y_var.text) && is_ident_expr(right, x_var.text)
    ) || matches!(
        match_binary_builtin(qbody, &op.scope, env),
        Some((OperatorKind::GreaterEqual, left, right))
            if is_ident_expr(left, x_var.text) && is_ident_expr(right, y_var.text)
    )
}
