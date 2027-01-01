//! Iterative loop lowering for pure structural self-recursive operators
//! (`OrderSet`, `Descendants`, `Linearize`, and general linear `Union`/`Concat`
//! self-recursions) in the Tier 2 register bytecode VM.

use diodor_syntax::{
    Binder, Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorKind, OperatorName,
    QuantifierBindings, QuantifierKind,
};
use diodor_values::Value;

use crate::builtins::Builtin;
use crate::environment::{Environment, OperatorClosure, Parameter, Parameters, Scope, Target};
use crate::operators::Lookup;

use super::super::compile::{LocalVal, RegTy, VmCompiler, strip_group};
use super::super::ir::{BitsetBinOp, Instr};
use super::super::value::Reg;
use super::super::value::SetUse;

pub(super) enum LinearCombine<'ast, 'src> {
    Union {
        step: &'ast Expr<'src>,
        next_args: &'ast [Expr<'src>],
    },
    Concat {
        suffixes: Vec<&'ast Expr<'src>>,
        next_args: &'ast [Expr<'src>],
    },
}

struct LinearRecPlan<'ast, 'src> {
    params: Vec<&'src str>,
    base_cond: &'ast Expr<'src>,
    base_expr: &'ast Expr<'src>,
    lets: Vec<&'ast [LocalDefinition<'src>]>,
    combine: LinearCombine<'ast, 'src>,
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Attempt to compile a self-recursive operator call into a bounded VM loop.
    pub(in crate::vm) fn try_compile_recursive_call(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if parameters.len() != args.len() {
            return None;
        }
        if args.len() == 1 && match_order_set_body(parameters, body, &closure.scope, self.env) {
            let (src, _) = self.compile_expr(&args[0], caller_scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::SetToRevSeq { dst, src })?;
            return Some((dst, RegTy::Boxed));
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        if args.len() == 2
            && let Some(compiled) = self.try_compile_dag_recursion(
                (parameters, body, &closure.scope),
                args,
                caller_scope,
                primed,
            )
        {
            return Some(compiled);
        }
        let plan = match_linear_recursion(parameters, body, &closure.scope, self.env)?;
        let pure_memo_id = (args.len() == 2
            && closure_is_pure_state_free(body, &closure.scope, self.env, &plan.params))
        .then(|| {
            rec_op_identity(
                body_addr,
                closure.scope.identity_addr(),
                std::ptr::from_ref(self.env).addr(),
            )
        });
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let res = self.compile_linear_rec(
            &plan,
            &closure.scope,
            args,
            caller_scope,
            primed,
            pure_memo_id,
        );
        self.inline_depth -= 1;
        self.call_stack.pop();
        res
    }

    fn try_compile_dag_recursion(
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
        if let Some(dag_plan) = match_dag_descendants(parameters, body, op_scope, self.env)
            && let Some(compiled) =
                self.try_compile_dag_descendants(&dag_plan, op_scope, args, caller_scope, primed)
        {
            return Some(compiled);
        }
        self.try_compile_dag_linearize((parameters, body, op_scope), args, caller_scope, primed)
    }

    fn compile_linear_rec(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
        pure_memo_id: Option<u64>,
    ) -> Option<(Reg, RegTy)> {
        let mut param_locals = Vec::with_capacity(plan.params.len());
        let mut mut_slots: Vec<(usize, Reg)> = Vec::new();
        let next_args = match &plan.combine {
            LinearCombine::Union { next_args, .. } | LinearCombine::Concat { next_args, .. } => {
                *next_args
            }
        };
        let snap = self.snapshot_locals();
        for (i, (&pname, arg)) in plan.params.iter().zip(args.iter()).enumerate() {
            let invariant = is_ident_expr(&next_args[i], pname);
            if invariant {
                let loc = self.prepare_call_arg(arg, caller_scope, &snap, primed)?;
                param_locals.push((pname, loc));
            } else {
                let (init_r, _) = self.compile_expr(arg, caller_scope, primed)?;
                let pinned = self.alloc_pinned_reg()?;
                self.emit(Instr::Move {
                    dst: pinned,
                    src: init_r,
                })?;
                mut_slots.push((i, pinned));
                param_locals.push((pname, LocalVal::Reg(pinned, RegTy::Any)));
            }
        }
        if mut_slots.is_empty() {
            return None;
        }
        if let Some(op_id) = pure_memo_id
            && args.len() == 2
            && let Some((r0, r1)) =
                self.try_linear_rec_memo_regs(&param_locals, &mut_slots, args, caller_scope, primed)
        {
            return self.compile_memoized_linear_rec(
                plan,
                op_scope,
                param_locals,
                &mut_slots,
                (op_id, r0, r1),
                primed,
            );
        }
        let saved = std::mem::replace(&mut self.locals, param_locals);
        let res = self.emit_linear_rec_body(plan, op_scope, &mut_slots, primed);
        self.locals = saved;
        res
    }

    fn try_linear_rec_memo_regs(
        &mut self,
        param_locals: &[(&'src str, LocalVal<'ast, 'src>)],
        mut_slots: &[(usize, Reg)],
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, Reg)> {
        match mut_slots {
            [(_, r0), (_, r1)] => Some((*r0, *r1)),
            [(mut_idx, rm)] => {
                let inv_idx = 1 - *mut_idx;
                let inv_r = if let LocalVal::Reg(r, _) = param_locals[inv_idx].1 {
                    r
                } else {
                    let saved = (self.code.len(), self.next_reg, self.next_ref);
                    let Some((r, _)) = self.compile_expr(&args[inv_idx], caller_scope, primed)
                    else {
                        self.code.truncate(saved.0);
                        self.next_reg = saved.1;
                        self.next_ref = saved.2;
                        return None;
                    };
                    r
                };
                Some(if inv_idx == 0 {
                    (inv_r, *rm)
                } else {
                    (*rm, inv_r)
                })
            }
            _ => None,
        }
    }

    fn compile_memoized_linear_rec(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        param_locals: Vec<(&'src str, LocalVal<'ast, 'src>)>,
        mut_slots: &[(usize, Reg)],
        (op_id, r0, r1): (u64, Reg, Reg),
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let site = self.intern_rec_op_id(op_id)?;
        let key0 = self.alloc_pinned_reg()?;
        let key1 = self.alloc_pinned_reg()?;
        let out_reg = self.alloc_pinned_reg()?;
        self.emit(Instr::Move { dst: key0, src: r0 })?;
        self.emit(Instr::Move { dst: key1, src: r1 })?;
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
        let saved = std::mem::replace(&mut self.locals, param_locals);
        let body_res = self.emit_linear_rec_body(plan, op_scope, mut_slots, primed);
        self.locals = saved;
        let (res_r, res_ty) = body_res?;
        self.emit(Instr::Move {
            dst: out_reg,
            src: res_r,
        })?;
        self.emit(Instr::RecMemoStore {
            val: out_reg,
            arg0: key0,
            arg1: key1,
            site,
        })?;
        let done_pc = self.cur_pc()?;
        self.patch_jump(hit_jmp, done_pc)?;
        Some((out_reg, res_ty))
    }

    fn emit_linear_rec_body(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        mut_slots: &[(usize, Reg)],
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match &plan.combine {
            LinearCombine::Union { step, next_args } => {
                self.emit_linear_union_loop(plan, op_scope, mut_slots, step, next_args, primed)
            }
            LinearCombine::Concat {
                suffixes,
                next_args,
            } => {
                self.emit_linear_concat_loop(plan, op_scope, mut_slots, suffixes, next_args, primed)
            }
        }
    }

    fn emit_linear_union_loop(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        mut_slots: &[(usize, Reg)],
        step: &'ast Expr<'src>,
        next_args: &'ast [Expr<'src>],
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let acc = self.alloc_pinned_reg()?;
        let (empty, _) = self.emit_const_value(&Value::empty_set())?;
        self.emit(Instr::Move {
            dst: acc,
            src: empty,
        })?;
        let head_pc = self.cur_pc()?;
        let loop_mark = self.next_reg;
        let ref_mark = self.next_ref;
        let (cond, _) = self.compile_expr(plan.base_cond, op_scope, primed)?;
        let base_jmp = self.emit(Instr::JumpIfTrue { cond, target: 0 })?;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let body_ok =
            self.emit_union_step(plan, op_scope, mut_slots, (acc, step, next_args), primed);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = ref_mark;
        self.reclaim_temps(loop_mark);
        body_ok?;
        self.emit(Instr::Jump { target: head_pc })?;
        let base_pc = self.cur_pc()?;
        self.patch_jump(base_jmp, base_pc)?;
        let (base_r, _) = self.compile_expr(plan.base_expr, op_scope, primed)?;
        let dst = self.alloc_reg()?;
        self.emit(Instr::SetBin {
            dst,
            op: (BitsetBinOp::Union, SetUse::Value),
            lhs: acc,
            rhs: base_r,
        })?;
        Some((dst, RegTy::Boxed))
    }

    fn emit_union_step(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        mut_slots: &[(usize, Reg)],
        (acc, step, next_args): (Reg, &'ast Expr<'src>, &'ast [Expr<'src>]),
        primed: bool,
    ) -> Option<()> {
        let mut scope = op_scope.clone();
        for defs in &plan.lets {
            self.bind_eager_let_defs(defs, &scope, primed, true)?;
            scope = scope.with_definitions(defs);
        }
        let (step_r, _) = self.compile_expr(step, &scope, primed)?;
        let mut next_regs = Vec::with_capacity(mut_slots.len());
        for &(idx, _) in mut_slots {
            let (nr, _) = self.compile_expr(&next_args[idx], &scope, primed)?;
            next_regs.push(nr);
        }
        self.emit(Instr::SetBin {
            dst: acc,
            op: (BitsetBinOp::Union, SetUse::Value),
            lhs: acc,
            rhs: step_r,
        })?;
        for (&(_, pinned), nr) in mut_slots.iter().zip(next_regs) {
            self.emit(Instr::Move {
                dst: pinned,
                src: nr,
            })?;
        }
        Some(())
    }

    fn emit_linear_concat_loop(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        mut_slots: &[(usize, Reg)],
        suffixes: &[&'ast Expr<'src>],
        next_args: &'ast [Expr<'src>],
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let buf = self.alloc_vec_buf()?;
        let res = (|| {
            self.emit(Instr::VecBufInit { buf })?;
            let head_pc = self.cur_pc()?;
            let loop_mark = self.next_reg;
            let ref_mark = self.next_ref;
            let (cond, _) = self.compile_expr(plan.base_cond, op_scope, primed)?;
            let base_jmp = self.emit(Instr::JumpIfTrue { cond, target: 0 })?;
            self.loop_depth += 1;
            let local_len = self.locals.len();
            let step_ok = self.emit_concat_step(
                plan,
                op_scope,
                mut_slots,
                (buf, suffixes, next_args),
                primed,
            );
            self.locals.truncate(local_len);
            self.loop_depth -= 1;
            self.next_ref = ref_mark;
            self.reclaim_temps(loop_mark);
            step_ok?;
            self.emit(Instr::Jump { target: head_pc })?;
            let base_pc = self.cur_pc()?;
            self.patch_jump(base_jmp, base_pc)?;
            let (base_r, _) = self.compile_expr(plan.base_expr, op_scope, primed)?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::VecBufFoldConcat {
                dst,
                base: base_r,
                buf,
            })?;
            Some((dst, RegTy::Boxed))
        })();
        self.next_vec_buf = buf;
        res
    }

    fn emit_concat_step(
        &mut self,
        plan: &LinearRecPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        mut_slots: &[(usize, Reg)],
        (buf, suffixes, next_args): (u8, &[&'ast Expr<'src>], &'ast [Expr<'src>]),
        primed: bool,
    ) -> Option<()> {
        let mut scope = op_scope.clone();
        for defs in &plan.lets {
            self.bind_eager_let_defs(defs, &scope, primed, true)?;
            scope = scope.with_definitions(defs);
        }
        let mut next_regs = Vec::with_capacity(mut_slots.len());
        for &(idx, _) in mut_slots {
            let (nr, _) = self.compile_expr(&next_args[idx], &scope, primed)?;
            next_regs.push(nr);
        }
        // Push suffixes in reverse order so `VecBufFoldConcat` pops them left-to-right.
        for &suf in suffixes.iter().rev() {
            let (sr, _) = self.compile_expr(suf, &scope, primed)?;
            self.emit(Instr::VecBufPush { buf, val: sr })?;
        }
        for (&(_, pinned), nr) in mut_slots.iter().zip(next_regs) {
            self.emit(Instr::Move {
                dst: pinned,
                src: nr,
            })?;
        }
        Some(())
    }

    fn try_compile_dag_descendants(
        &mut self,
        plan: &DagDescPlan<'ast, 'src>,
        op_scope: &Scope<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let mark = (self.code.len(), self.next_reg, self.next_ref);
        let snap = self.snapshot_locals();
        let res = (|| {
            let (sources, _) = self.compile_expr(&args[plan.src_idx], caller_scope, primed)?;
            let graph_loc =
                self.prepare_call_arg(&args[plan.graph_idx], caller_scope, &snap, primed)?;
            let saved = std::mem::replace(&mut self.locals, vec![(plan.graph_param, graph_loc)]);
            let ve = (|| {
                let (verts, _) = self.compile_expr(plan.verts_expr, op_scope, primed)?;
                let (edges, _) = self.compile_expr(plan.edges_expr, op_scope, primed)?;
                Some((verts, edges))
            })();
            self.locals = saved;
            let (verts, edges) = ve?;
            let dst = self.alloc_reg()?;
            self.emit(Instr::DagDescendants {
                dst,
                verts,
                edges,
                sources,
                include_sources: false,
            })?;
            Some((dst, RegTy::Boxed))
        })();
        if res.is_none() {
            self.code.truncate(mark.0);
            self.next_reg = mark.1;
            self.next_ref = mark.2;
        }
        res
    }
}

pub(super) struct DagDescPlan<'ast, 'src> {
    pub(super) graph_idx: usize,
    pub(super) src_idx: usize,
    pub(super) graph_param: &'src str,
    pub(super) verts_expr: &'ast Expr<'src>,
    pub(super) edges_expr: &'ast Expr<'src>,
}

/// Match `Descendants(dag, vs) == IF vs = {} THEN {} ELSE
/// LET children == {c \in Vertices(dag) : \E v \in vs : <<v, c>> \in Edges(dag)}
/// IN children \cup Descendants(dag, children)`.
pub(super) fn match_dag_descendants<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<DagDescPlan<'ast, 'src>> {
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
    if !is_empty_set_expr(then_branch, env) {
        return None;
    }
    let (graph_idx, src_idx, graph_param, src_param) = if is_eq_empty_set(condition, p1, env) {
        (0, 1, p0, p1)
    } else if is_eq_empty_set(condition, p0, env) {
        (1, 0, p1, p0)
    } else {
        return None;
    };
    let (ch_name, verts_expr, edges_expr, let_body) =
        match_dag_let_children(else_branch, src_param)?;
    let LinearCombine::Union { step, next_args } =
        match_linear_combine(strip_group(let_body), body, 2, scope, env)?
    else {
        return None;
    };
    if !is_ident_expr(step, ch_name)
        || !is_ident_expr(&next_args[graph_idx], graph_param)
        || !is_ident_expr(&next_args[src_idx], ch_name)
    {
        return None;
    }
    Some(DagDescPlan {
        graph_idx,
        src_idx,
        graph_param,
        verts_expr,
        edges_expr,
    })
}

fn match_dag_let_children<'ast, 'src>(
    else_branch: &'ast Expr<'src>,
    src_param: &str,
) -> Option<(
    &'src str,
    &'ast Expr<'src>,
    &'ast Expr<'src>,
    &'ast Expr<'src>,
)> {
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_group(else_branch).kind
    else {
        return None;
    };
    let [def] = definitions.as_slice() else {
        return None;
    };
    let LocalDefinitionKind::Operator {
        name: OperatorName::Named(ch_name),
        parameters: def_params,
        body: def_body,
        ..
    } = &def.kind
    else {
        return None;
    };
    if !def_params.is_empty() {
        return None;
    }
    let (verts_expr, edges_expr) = match_children_filter(def_body, src_param)?;
    Some((ch_name.text, verts_expr, edges_expr, let_body.as_ref()))
}

fn match_children_filter<'ast, 'src>(
    expr: &'ast Expr<'src>,
    src_param: &str,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    let ExprKind::SetFilter { bound, predicate } = &strip_group(expr).kind else {
        return None;
    };
    let Binder::Names(c_names) = &bound.binder else {
        return None;
    };
    let [c_name] = c_names.as_slice() else {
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
    let [q_bound] = s_bounds.as_slice() else {
        return None;
    };
    let Binder::Names(v_names) = &q_bound.binder else {
        return None;
    };
    let [v_name] = v_names.as_slice() else {
        return None;
    };
    if !is_ident_expr(&q_bound.domain, src_param) {
        return None;
    }
    let ExprKind::Binary {
        left,
        operator,
        right,
    } = &strip_group(body).kind
    else {
        return None;
    };
    if operator.kind != OperatorKind::In {
        return None;
    }
    let ExprKind::Tuple(pair) = &strip_group(left).kind else {
        return None;
    };
    let [e0, e1] = pair.as_slice() else {
        return None;
    };
    (is_ident_expr(e0, v_name.text) && is_ident_expr(e1, c_name.text))
        .then(|| (&bound.domain, right.as_ref()))
}

pub(super) fn is_ident_expr(expr: &Expr<'_>, name: &str) -> bool {
    matches!(&strip_group(expr).kind, ExprKind::Identifier(n) if *n == name)
}

fn is_empty_set_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Set(items) => items.is_empty(),
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).is_some_and(Value::is_empty_set),
        _ => false,
    }
}

pub(super) fn is_empty_tuple_expr(expr: &Expr<'_>, env: &Environment<'_, '_>) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Tuple(items) => items.is_empty(),
        ExprKind::ConstSlot { slot, .. } => env
            .const_slot(*slot)
            .and_then(Value::as_tuple)
            .is_some_and(<[Value]>::is_empty),
        _ => false,
    }
}

fn resolve_call_target<'ast, 'src>(
    name: &str,
    slot: Option<usize>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<Target<'ast, 'src>> {
    if let Some(Lookup::Operator(op)) = scope.lookup(name) {
        return Some(op.target);
    }
    if scope.lookup(name).is_some() {
        return None;
    }
    let op = slot
        .and_then(|s| env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| env.operator(name))?;
    Some(op.target)
}

fn match_self_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    self_body: &'ast Expr<'src>,
    arity: usize,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<&'ast [Expr<'src>]> {
    let (name, slot, args) = match &strip_group(expr).kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        _ => return None,
    };
    if args.len() != arity {
        return None;
    }
    let Target::Definition { body, .. } = resolve_call_target(name, slot, scope, env)? else {
        return None;
    };
    std::ptr::eq(body, self_body).then_some(args)
}

fn is_append_call<'ast, 'src>(
    expr: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    let (name, slot, args) = match &strip_group(expr).kind {
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => (name.text, Some(*slot), arguments.as_slice()),
        ExprKind::Call { name, arguments } => (name.text, None, arguments.as_slice()),
        _ => return None,
    };
    if args.len() != 2 {
        return None;
    }
    let target = resolve_call_target(name, slot, scope, env)?;
    matches!(target, Target::Builtin(Builtin::Append)).then_some((&args[0], &args[1]))
}

/// Match `OrderSet(S) == IF S = {} THEN <<>> ELSE LET e == CHOOSE x \in S : TRUE IN Append(OrderSet(S \ {e}), e)`.
pub(super) fn match_order_set_body<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> bool {
    let mut it = parameters.iter();
    let (Some(Parameter::Value(p)), None) = (it.next(), it.next()) else {
        return false;
    };
    let ExprKind::If {
        condition,
        then_branch,
        else_branch,
    } = &strip_group(body).kind
    else {
        return false;
    };
    if !is_empty_tuple_expr(then_branch, env) || !is_eq_empty_set(condition, p, env) {
        return false;
    }
    let ExprKind::Let {
        definitions,
        body: let_body,
    } = &strip_group(else_branch).kind
    else {
        return false;
    };
    let [def] = definitions.as_slice() else {
        return false;
    };
    let LocalDefinitionKind::Operator {
        name: OperatorName::Named(e_name),
        parameters: def_params,
        body: def_body,
        ..
    } = &def.kind
    else {
        return false;
    };
    if !def_params.is_empty() || !is_choose_true_in(def_body, p) {
        return false;
    }
    let Some((seq_arg, elem_arg)) = is_append_call(let_body, scope, env) else {
        return false;
    };
    is_ident_expr(elem_arg, e_name.text)
        && match_self_call(seq_arg, body, 1, scope, env).is_some_and(|args| {
            matches!(
                &strip_group(&args[0]).kind,
                ExprKind::Binary { left, operator, right }
                    if operator.kind == OperatorKind::SetDifference
                        && is_ident_expr(left, p)
                        && matches!(
                            &strip_group(right).kind,
                            ExprKind::Set(items) if matches!(items.as_slice(), [x] if is_ident_expr(x, e_name.text))
                        )
            )
        })
}

fn is_eq_empty_set(expr: &Expr<'_>, param: &str, env: &Environment<'_, '_>) -> bool {
    matches!(
        &strip_group(expr).kind,
        ExprKind::Binary { left, operator, right }
            if operator.kind == OperatorKind::Equal
                && ((is_ident_expr(left, param) && is_empty_set_expr(right, env))
                    || (is_empty_set_expr(left, env) && is_ident_expr(right, param)))
    )
}

fn is_choose_true_in(expr: &Expr<'_>, set_param: &str) -> bool {
    let ExprKind::Choose {
        binder: Binder::Names(names),
        domain: Some(domain),
        predicate,
    } = &strip_group(expr).kind
    else {
        return false;
    };
    names.len() == 1
        && is_ident_expr(domain, set_param)
        && matches!(strip_group(predicate).kind, ExprKind::Boolean(true))
}

fn match_linear_recursion<'ast, 'src>(
    parameters: Parameters<'ast, 'src>,
    body: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<LinearRecPlan<'ast, 'src>> {
    let mut params = Vec::with_capacity(parameters.len());
    for p in parameters.iter() {
        let Parameter::Value(name) = p else {
            return None;
        };
        params.push(name);
    }
    if params.is_empty() || params.len() > 4 {
        return None;
    }
    let ExprKind::If {
        condition: base_cond,
        then_branch: base_expr,
        else_branch,
    } = &strip_group(body).kind
    else {
        return None;
    };
    let mut lets = Vec::new();
    let mut cur = strip_group(else_branch);
    while let ExprKind::Let {
        definitions,
        body: inner,
    } = &cur.kind
    {
        lets.push(definitions.as_slice());
        cur = strip_group(inner);
    }
    let combine = match_linear_combine(cur, body, params.len(), scope, env)?;
    Some(LinearRecPlan {
        params,
        base_cond,
        base_expr,
        lets,
        combine,
    })
}

pub(super) fn match_linear_combine<'ast, 'src>(
    expr: &'ast Expr<'src>,
    self_body: &'ast Expr<'src>,
    arity: usize,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<LinearCombine<'ast, 'src>> {
    if let ExprKind::Binary {
        left,
        operator,
        right,
    } = &expr.kind
        && operator.kind == OperatorKind::Union
    {
        if let Some(next_args) = match_self_call(right, self_body, arity, scope, env) {
            return Some(LinearCombine::Union {
                step: left,
                next_args,
            });
        }
        if let Some(next_args) = match_self_call(left, self_body, arity, scope, env) {
            return Some(LinearCombine::Union {
                step: right,
                next_args,
            });
        }
    }
    let mut suffixes = Vec::new();
    let mut cur = expr;
    while let Some((left, right)) = match_concat_binary(cur, scope, env) {
        suffixes.push(right);
        cur = left;
    }
    if !suffixes.is_empty()
        && let Some(next_args) = match_self_call(cur, self_body, arity, scope, env)
    {
        suffixes.reverse();
        return Some(LinearCombine::Concat {
            suffixes,
            next_args,
        });
    }
    None
}

fn match_concat_binary<'ast, 'src>(
    expr: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
) -> Option<(&'ast Expr<'src>, &'ast Expr<'src>)> {
    match &strip_group(expr).kind {
        ExprKind::Binary {
            left,
            operator,
            right,
        } if operator.kind == OperatorKind::Concat
            && env.fast_binary(OperatorKind::Concat).is_some() =>
        {
            Some((left.as_ref(), right.as_ref()))
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } if arguments.len() == 2 => {
            let target = resolve_call_target(name.text, Some(*slot), scope, env)?;
            matches!(
                target,
                Target::Builtin(Builtin::Binary(OperatorKind::Concat))
            )
            .then_some((&arguments[0], &arguments[1]))
        }
        ExprKind::Call { name, arguments } if arguments.len() == 2 => {
            let target = resolve_call_target(name.text, None, scope, env)?;
            matches!(
                target,
                Target::Builtin(Builtin::Binary(OperatorKind::Concat))
            )
            .then_some((&arguments[0], &arguments[1]))
        }
        _ => None,
    }
}

pub(super) fn rec_op_identity(body_addr: usize, scope_addr: usize, env_addr: usize) -> u64 {
    let b = u64::try_from(body_addr).unwrap_or(0);
    let s = u64::try_from(scope_addr).unwrap_or(0);
    let e = u64::try_from(env_addr).unwrap_or(0);
    b.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ s.wrapping_mul(0x517c_c1b7_2722_0a95)
        ^ e.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

type PureEnv<'a, 'ast, 'src> = (&'a Scope<'ast, 'src>, &'a Environment<'ast, 'src>);
type PureState<'a, 'src> = (&'a mut Vec<&'src str>, &'a mut Vec<usize>);

pub(super) fn closure_is_pure_state_free<'ast, 'src>(
    body: &'ast Expr<'src>,
    scope: &Scope<'ast, 'src>,
    env: &Environment<'ast, 'src>,
    params: &[&'src str],
) -> bool {
    let mut bound = params.to_vec();
    let mut seen = vec![std::ptr::from_ref(body).addr()];
    expr_is_pure_state_free(body, (scope, env), (&mut bound, &mut seen), 0)
}

fn expr_is_pure_state_free<'ast, 'src>(
    expr: &'ast Expr<'src>,
    pe: PureEnv<'_, 'ast, 'src>,
    ps: PureState<'_, 'src>,
    depth: usize,
) -> bool {
    if depth > 24 {
        return false;
    }
    match &strip_group(expr).kind {
        ExprKind::Boolean(_)
        | ExprKind::Int(_)
        | ExprKind::String(_)
        | ExprKind::ConstSlot { .. } => true,
        ExprKind::Identifier(name) => ident_is_pure_state_free(name, None, pe, ps, depth),
        ExprKind::GlobalRead { name, slot } => {
            ident_is_pure_state_free(name, Some(*slot), pe, ps, depth)
        }
        ExprKind::Prefix { operator, operand } => {
            !matches!(
                operator.kind,
                OperatorKind::Unchanged | OperatorKind::Enabled
            ) && expr_is_pure_state_free(operand, pe, ps, depth + 1)
        }
        ExprKind::Postfix { operator, operand } => {
            operator.kind != OperatorKind::Prime
                && expr_is_pure_state_free(operand, pe, ps, depth + 1)
        }
        ExprKind::Binary { left, right, .. } => {
            expr_is_pure_state_free(left, pe, (ps.0, ps.1), depth + 1)
                && expr_is_pure_state_free(right, pe, ps, depth + 1)
        }
        ExprKind::Junction { items, .. } => items
            .iter()
            .all(|it| expr_is_pure_state_free(&it.operand, pe, (ps.0, ps.1), depth + 1)),
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            expr_is_pure_state_free(condition, pe, (ps.0, ps.1), depth + 1)
                && expr_is_pure_state_free(then_branch, pe, (ps.0, ps.1), depth + 1)
                && expr_is_pure_state_free(else_branch, pe, ps, depth + 1)
        }
        ExprKind::Tuple(items) | ExprKind::Set(items) => items
            .iter()
            .all(|e| expr_is_pure_state_free(e, pe, (ps.0, ps.1), depth + 1)),
        ExprKind::Index { target, arguments } => {
            expr_is_pure_state_free(target, pe, (ps.0, ps.1), depth + 1)
                && arguments
                    .iter()
                    .all(|a| expr_is_pure_state_free(a, pe, (ps.0, ps.1), depth + 1))
        }
        ExprKind::Field { target, .. } => expr_is_pure_state_free(target, pe, ps, depth + 1),
        _ => compound_is_pure_state_free(expr, pe, ps, depth),
    }
}

fn compound_is_pure_state_free<'ast, 'src>(
    expr: &'ast Expr<'src>,
    pe: PureEnv<'_, 'ast, 'src>,
    ps: PureState<'_, 'src>,
    depth: usize,
) -> bool {
    match &strip_group(expr).kind {
        ExprKind::Call { name, arguments } => {
            call_is_pure_state_free((name.text, None), arguments, pe, ps, depth)
        }
        ExprKind::GlobalCall {
            name,
            slot,
            arguments,
        } => call_is_pure_state_free((name.text, Some(*slot)), arguments, pe, ps, depth),
        ExprKind::Let { definitions, body } => {
            let_is_pure_state_free(definitions, body, pe, ps, depth)
        }
        ExprKind::SetFilter {
            bound: b,
            predicate,
        } => bounds_body_pure(std::slice::from_ref(b), predicate, pe, ps, depth),
        ExprKind::SetMap { element, bounds } => bounds_body_pure(bounds, element, pe, ps, depth),
        ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body,
            ..
        } => bounds_body_pure(bounds, body, pe, ps, depth),
        ExprKind::Choose {
            binder,
            domain: Some(dom),
            predicate,
        } => {
            if !expr_is_pure_state_free(dom, pe, (ps.0, ps.1), depth + 1) {
                return false;
            }
            let saved = ps.0.len();
            push_binder_names(binder, ps.0);
            let ok = expr_is_pure_state_free(predicate, pe, (ps.0, ps.1), depth + 1);
            ps.0.truncate(saved);
            ok
        }
        ExprKind::Case { arms, other } => {
            arms.iter().all(|a| {
                expr_is_pure_state_free(&a.condition, pe, (ps.0, ps.1), depth + 1)
                    && expr_is_pure_state_free(&a.value, pe, (ps.0, ps.1), depth + 1)
            }) && other
                .as_deref()
                .is_none_or(|o| expr_is_pure_state_free(o, pe, ps, depth + 1))
        }
        _ => false,
    }
}

fn let_is_pure_state_free<'ast, 'src>(
    definitions: &'ast [LocalDefinition<'src>],
    body: &'ast Expr<'src>,
    pe: PureEnv<'_, 'ast, 'src>,
    (bound, seen): PureState<'_, 'src>,
    depth: usize,
) -> bool {
    let saved = bound.len();
    let mut ok = true;
    for def in definitions {
        match &def.kind {
            LocalDefinitionKind::Operator {
                name: OperatorName::Named(n),
                parameters,
                body: dbody,
                ..
            } if parameters.is_empty() => {
                ok = expr_is_pure_state_free(dbody, pe, (bound, seen), depth + 1);
                bound.push(n.text);
            }
            _ => ok = false,
        }
        if !ok {
            break;
        }
    }
    if ok {
        ok = expr_is_pure_state_free(body, pe, (bound, seen), depth + 1);
    }
    bound.truncate(saved);
    ok
}

fn bounds_body_pure<'ast, 'src>(
    bounds: &'ast [diodor_syntax::Bound<'src>],
    body: &'ast Expr<'src>,
    pe: PureEnv<'_, 'ast, 'src>,
    (bound, seen): PureState<'_, 'src>,
    depth: usize,
) -> bool {
    if !bounds
        .iter()
        .all(|b| expr_is_pure_state_free(&b.domain, pe, (bound, seen), depth + 1))
    {
        return false;
    }
    let saved = bound.len();
    for b in bounds {
        push_binder_names(&b.binder, bound);
    }
    let ok = expr_is_pure_state_free(body, pe, (bound, seen), depth + 1);
    bound.truncate(saved);
    ok
}

fn push_binder_names<'src>(binder: &Binder<'src>, bound: &mut Vec<&'src str>) {
    match binder {
        Binder::Names(names) | Binder::Tuple { names, .. } => {
            for n in names {
                bound.push(n.text);
            }
        }
    }
}

fn ident_is_pure_state_free<'src>(
    name: &'src str,
    slot: Option<usize>,
    (scope, env): PureEnv<'_, '_, 'src>,
    (bound, seen): PureState<'_, 'src>,
    depth: usize,
) -> bool {
    if bound.contains(&name) {
        return true;
    }
    match scope.lookup(name) {
        Some(Lookup::Binding(_) | Lookup::Constant(_)) => return true,
        Some(Lookup::Operator(op)) => return op_is_pure_state_free(&op, env, seen, depth + 1),
        Some(_) => return false,
        None => {}
    }
    if env.variables.slot(name).is_some() {
        return false;
    }
    if env.constant(name).is_some() {
        return true;
    }
    let Some(op) = slot
        .and_then(|s| env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| env.operator(name))
    else {
        return false;
    };
    op_is_pure_state_free(op, env, seen, depth + 1)
}

fn call_is_pure_state_free<'ast, 'src>(
    (name, slot): (&'src str, Option<usize>),
    args: &'ast [Expr<'src>],
    (scope, env): PureEnv<'_, 'ast, 'src>,
    (bound, seen): PureState<'_, 'src>,
    depth: usize,
) -> bool {
    if !args
        .iter()
        .all(|a| expr_is_pure_state_free(a, (scope, env), (bound, seen), depth + 1))
    {
        return false;
    }
    match scope.lookup(name) {
        Some(Lookup::Operator(op)) => return op_is_pure_state_free(&op, env, seen, depth + 1),
        Some(_) => return false,
        None => {}
    }
    let Some(op) = slot
        .and_then(|s| env.global_slot(name, s)?.operator.as_ref())
        .or_else(|| env.operator(name))
    else {
        return false;
    };
    op_is_pure_state_free(op, env, seen, depth + 1)
}

fn op_is_pure_state_free<'ast, 'src>(
    op: &OperatorClosure<'ast, 'src>,
    env: &Environment<'ast, 'src>,
    seen: &mut Vec<usize>,
    depth: usize,
) -> bool {
    match op.target {
        Target::Builtin(b) => !matches!(
            b,
            Builtin::Print
                | Builtin::PrintT
                | Builtin::Assert
                | Builtin::TlcGet
                | Builtin::TlcEval
                | Builtin::Unsupported(_, _)
        ),
        Target::Definition { parameters, body } => {
            let addr = std::ptr::from_ref(body).addr();
            if seen.contains(&addr) {
                return true;
            }
            let mut next_bound = Vec::with_capacity(parameters.len());
            for p in parameters.iter() {
                let Parameter::Value(n) = p else {
                    return false;
                };
                next_bound.push(n);
            }
            seen.push(addr);
            let ok =
                expr_is_pure_state_free(body, (&op.scope, env), (&mut next_bound, seen), depth);
            seen.pop();
            ok
        }
        Target::Function { .. } => false,
    }
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    /// Lower a recursive integer set-maximum call `Maximum(S)` to an in-place loop.
    /// Streams single-bound `SetMap` inputs (`{e : x \in D}`) with zero set allocation.
    pub(in crate::vm) fn compile_set_max_call(
        &mut self,
        pat: crate::operators::SetMaxPattern,
        set_arg: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let acc_reg = self.alloc_reg()?;
        self.emit(Instr::LoadInt {
            dst: acc_reg,
            imm: pat.empty_default,
        })?;
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let res = (|| {
            let stripped = strip_group(set_arg);
            if let ExprKind::SetMap { element, bounds } = &stripped.kind
                && let [bound] = bounds.as_slice()
                && let Binder::Names(names) = &bound.binder
                && let [var] = names.as_slice()
            {
                let (handle, head_pc, done_jmp) =
                    self.emit_loop_open(&bound.domain, scope, primed)?;
                let mark = self.next_reg;
                let local_len = self.locals.len();
                self.loop_depth += 1;
                self.bind_loop_var(var.text, &handle);
                let val_res = self.compile_expr(element, scope, primed);
                self.locals.truncate(local_len);
                self.loop_depth -= 1;
                let (elem_reg, _) = val_res?;
                self.emit_set_max_step(elem_reg, acc_reg)?;
                self.reclaim_temps(mark);
                self.emit(Instr::Jump { target: head_pc })?;
                let after_pc = self.cur_pc()?;
                self.patch_jump(done_jmp, after_pc)?;
                return Some((acc_reg, RegTy::Int));
            }
            let (handle, head_pc, done_jmp) = self.emit_loop_open(set_arg, scope, primed)?;
            let mark = self.next_reg;
            let elem_reg = match handle {
                super::LoopHandle::Bitset { reg, .. }
                | super::LoopHandle::BitsetPowerSet { reg, .. }
                | super::LoopHandle::Int { reg, .. }
                | super::LoopHandle::Boxed { reg } => reg,
                super::LoopHandle::ConstRef { slot, .. } | super::LoopHandle::SetRef { slot } => {
                    let r = self.alloc_reg()?;
                    self.emit(Instr::RefUnboxScalar { dst: r, src: slot })?;
                    r
                }
            };
            self.emit_set_max_step(elem_reg, acc_reg)?;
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

    fn emit_set_max_step(&mut self, elem_reg: Reg, acc_reg: Reg) -> Option<()> {
        let gt_reg = self.alloc_reg()?;
        self.emit(Instr::IntCmp {
            dst: gt_reg,
            op: super::super::ir::CmpOp::Gt,
            lhs: elem_reg,
            rhs: acc_reg,
        })?;
        let skip = self.emit(Instr::JumpIfFalse {
            cond: gt_reg,
            target: 0,
        })?;
        self.emit(Instr::Move {
            dst: acc_reg,
            src: elem_reg,
        })?;
        let after = self.cur_pc()?;
        self.patch_jump(skip, after)?;
        Some(())
    }
}
