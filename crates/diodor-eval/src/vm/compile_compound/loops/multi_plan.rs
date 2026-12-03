//! Multi-plan lowering for branching, existential, and nested loop action plans.

use diodor_syntax::{Binder, Bound, Expr};

use crate::environment::Scope;

use super::super::super::compile::VmCompiler;
use super::super::super::ir::Instr;
use super::super::LoopHandle;

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn compile_multi_plan(
        &mut self,
        plan: &super::super::super::MultiPlan<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        match plan {
            super::super::super::MultiPlan::Direct(ops) => {
                self.compile_direct_ops(ops, scope)?;
                self.emit(Instr::YieldDelta)?;
                Some(())
            }
            super::super::super::MultiPlan::DirectMember(ops, (slot, dom)) => {
                self.compile_direct_ops(ops, scope)?;
                self.compile_member_assign_yield(*slot, dom, scope)
            }
            super::super::super::MultiPlan::MemberLoop {
                prefix_ops,
                slot,
                domain,
                suffix_ops,
            } => self.compile_member_loop_plan(prefix_ops, (*slot, domain), suffix_ops, scope),
            super::super::super::MultiPlan::Exists {
                lets,
                prefix_ops,
                bounds,
                body,
            } => self.compile_multi_plan_exists(lets, prefix_ops, bounds, body, scope),
            super::super::super::MultiPlan::If {
                lets,
                prefix_ops,
                cond,
                then_plan,
                else_plan,
            } => self.compile_multi_plan_if(lets, prefix_ops, cond, (then_plan, else_plan), scope),
            super::super::super::MultiPlan::Or {
                lets,
                prefix_ops,
                branches,
            } => self.compile_multi_plan_or(lets, prefix_ops, branches, scope),
            super::super::super::MultiPlan::CallAlias { aliases, body } => {
                let mut call_locals = Vec::with_capacity(aliases.len());
                for &(param, arg) in aliases {
                    let local = self.lookup_local(arg)?;
                    call_locals.push((param, local));
                }
                let saved_locals = std::mem::replace(&mut self.locals, call_locals);
                let res = self.compile_multi_plan(body, &Scope::default());
                self.locals = saved_locals;
                res
            }
            super::super::super::MultiPlan::BindValues { bindings, body } => {
                let call_scope = Scope::default().extend(
                    bindings
                        .iter()
                        .map(|(k, v)| (*k, crate::environment::Binding::Value(v.clone()))),
                );
                let saved_locals = std::mem::take(&mut self.locals);
                let res = self.compile_multi_plan(body, &call_scope);
                self.locals = saved_locals;
                res
            }
        }
    }

    fn compile_multi_plan_if(
        &mut self,
        lets: &[&'ast [diodor_syntax::LocalDefinition<'src>]],
        prefix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        cond: &'ast Expr<'src>,
        (then_plan, else_plan): (
            &super::super::super::MultiPlan<'ast, 'src>,
            &super::super::super::MultiPlan<'ast, 'src>,
        ),
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let saved_len = self.locals.len();
        let res = (|| {
            let mut cur_scope = scope.clone();
            for defs in lets {
                self.bind_let_defs(defs, &cur_scope, false)?;
                cur_scope = cur_scope.with_definitions(defs);
            }
            self.compile_direct_ops(prefix_ops, &cur_scope)?;
            if let Some(b) = self
                .try_eval_const(cond, &cur_scope)
                .and_then(|v| v.as_bool())
            {
                return self.compile_multi_plan(if b { then_plan } else { else_plan }, &cur_scope);
            }
            let mark = self.next_reg;
            let (cr, _) = self.compile_expr(cond, &cur_scope, false)?;
            let jmp_else = self.emit(Instr::JumpIfFalse {
                cond: cr,
                target: 0,
            })?;
            self.reclaim_temps(mark);
            self.compile_multi_plan(then_plan, &cur_scope)?;
            let jmp_end = self.emit(Instr::Jump { target: 0 })?;
            let else_pc = self.cur_pc()?;
            self.patch_jump(jmp_else, else_pc)?;
            self.compile_multi_plan(else_plan, &cur_scope)?;
            let end_pc = self.cur_pc()?;
            self.patch_jump(jmp_end, end_pc)?;
            Some(())
        })();
        self.locals.truncate(saved_len);
        res
    }

    fn compile_multi_plan_or(
        &mut self,
        lets: &[&'ast [diodor_syntax::LocalDefinition<'src>]],
        prefix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        branches: &[super::super::super::MultiPlan<'ast, 'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        if branches.is_empty() || self.iter_emits > 0 {
            return None;
        }
        let saved_len = self.locals.len();
        let res = (|| {
            let mut cur_scope = scope.clone();
            for defs in lets {
                self.bind_let_defs(defs, &cur_scope, false)?;
                cur_scope = cur_scope.with_definitions(defs);
            }
            self.compile_direct_ops(prefix_ops, &cur_scope)?;
            if self.iter_emits > 0 {
                return None;
            }
            for branch in branches {
                let jmp_body = self.emit(Instr::Jump { target: 0 })?;
                let fail_pc = self.cur_pc()?;
                self.emit(Instr::ResetDelta)?;
                let jmp_next = self.emit(Instr::Jump { target: 0 })?;
                let body_pc = self.cur_pc()?;
                self.patch_jump(jmp_body, body_pc)?;
                let saved_fail = self.fail_target.replace(fail_pc);
                let saved_emits = std::mem::replace(&mut self.iter_emits, 0);
                let branch_res = self.compile_multi_plan(branch, &cur_scope);
                self.fail_target = saved_fail;
                self.iter_emits = saved_emits;
                branch_res?;
                let next_pc = self.cur_pc()?;
                self.patch_jump(jmp_next, next_pc)?;
            }
            Some(())
        })();
        self.locals.truncate(saved_len);
        res
    }

    fn compile_multi_plan_exists(
        &mut self,
        lets: &[&'ast [diodor_syntax::LocalDefinition<'src>]],
        prefix_ops: &[crate::relation::compiled::DirectOp<'ast, 'src>],
        bounds: &'ast [Bound<'src>],
        body: &super::super::super::MultiPlan<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let saved_len = self.locals.len();
        let res = (|| {
            let mut cur_scope = scope.clone();
            for defs in lets {
                self.bind_let_defs(defs, &cur_scope, false)?;
                cur_scope = cur_scope.with_definitions(defs);
            }
            self.compile_direct_ops(prefix_ops, &cur_scope)?;
            let flat = self.flatten_multi_ast_bounds(bounds, &cur_scope)?;
            self.compile_multi_plan_loops(&flat, body, &cur_scope)
        })();
        self.locals.truncate(saved_len);
        res
    }

    fn flatten_multi_ast_bounds(
        &self,
        ast_bounds: &'ast [Bound<'src>],
        scope: &Scope<'ast, 'src>,
    ) -> Option<Vec<(&'src str, &'ast Expr<'src>)>> {
        let mut flat: Vec<(&'src str, &'ast Expr<'src>)> = Vec::new();
        for b in ast_bounds {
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
        if flat.len() > 1 {
            let mut dynamic_count = 0_usize;
            for &(_, d) in &flat {
                match self.try_materialize_const_domain(d, scope) {
                    Some(v) if v.is_empty() => return None,
                    Some(_) => {}
                    None => dynamic_count += 1,
                }
            }
            if dynamic_count > 1 {
                return None;
            }
            flat.reverse();
        }
        Some(flat)
    }

    fn compile_multi_plan_loops(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body: &super::super::super::MultiPlan<'ast, 'src>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        self.compile_multi_plan_loops_at(flat, body, 0, scope)
    }

    fn open_multi_plan_loop(
        &mut self,
        (var, domain): (&'src str, &'ast Expr<'src>),
        rest: &[(&'src str, &'ast Expr<'src>)],
        rem_ops: Option<&[crate::relation::compiled::DirectOp<'ast, 'src>]>,
        scope: &Scope<'ast, 'src>,
    ) -> Option<(LoopHandle, u16, u16, usize)> {
        if rest.is_empty() {
            rem_ops
                .and_then(|ops| {
                    self.try_open_filtered_bitset_powerset(var, domain, ops, scope, scope)
                })
                .or_else(|| {
                    rem_ops.and_then(|ops| {
                        self.try_open_filtered_dyn_powerset(var, domain, ops, scope, scope)
                    })
                })
                .or_else(|| {
                    rem_ops.and_then(|ops| {
                        self.try_open_record_field_bucket_loop(var, domain, ops, rest, scope, scope)
                    })
                })
                .or_else(|| {
                    let (h, hp, dj) = self.open_action_loop(domain, scope, false)?;
                    Some((h, hp, dj, 0))
                })
        } else {
            rem_ops
                .and_then(|ops| {
                    self.try_open_record_field_bucket_loop(var, domain, ops, rest, scope, scope)
                })
                .or_else(|| {
                    let (h, hp, dj) = self.open_action_loop(domain, scope, false)?;
                    Some((h, hp, dj, 0))
                })
        }
    }

    fn compile_multi_plan_loops_at(
        &mut self,
        flat: &[(&'src str, &'ast Expr<'src>)],
        body: &super::super::super::MultiPlan<'ast, 'src>,
        skip_in: usize,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        let [(var, domain), rest @ ..] = flat else {
            return None;
        };
        let leading_ops = multi_plan_leading_ops(body).and_then(|ops| ops.get(skip_in..));
        let hoisted = if let Some(ops) = leading_ops {
            self.hoist_pre_loop_guards(flat, ops, scope, scope)?
        } else {
            0
        };
        let rem_ops = leading_ops.and_then(|ops| ops.get(hoisted..));
        let saved_ref = self.next_ref;
        let saved_set_iter = self.next_set_iter;
        let (handle, head_pc, done_jmp, open_skip) =
            self.open_multi_plan_loop((var, domain), rest, rem_ops, scope)?;
        let total_skip = skip_in + hoisted + open_skip;
        self.loop_depth += 1;
        let local_len = self.locals.len();
        let loop_var_len = self.loop_vars.len();
        self.bind_loop_var(var, &handle);
        self.push_loop_var(var, &handle);
        let saved_fail = self.fail_target.replace(head_pc);
        let saved_emitted = std::mem::replace(&mut self.iter_emits, 0);
        let inner = if rest.is_empty() {
            if total_skip > 0 {
                self.compile_multi_plan_skip_ops(body, total_skip, scope)
            } else {
                self.compile_multi_plan(body, scope)
            }
        } else {
            self.compile_multi_plan_loops_at(rest, body, total_skip, scope)
        }
        .and_then(|()| self.emit(Instr::Jump { target: head_pc }));
        self.fail_target = saved_fail;
        self.iter_emits = saved_emitted;
        self.loop_vars.truncate(loop_var_len);
        self.locals.truncate(local_len);
        self.loop_depth -= 1;
        self.next_ref = saved_ref;
        self.next_set_iter = saved_set_iter;
        inner?;
        let end_pc = self.cur_pc()?;
        self.patch_jump(done_jmp, end_pc)?;
        Some(())
    }

    fn compile_multi_plan_skip_ops(
        &mut self,
        plan: &super::super::super::MultiPlan<'ast, 'src>,
        skip: usize,
        scope: &Scope<'ast, 'src>,
    ) -> Option<()> {
        match plan {
            super::super::super::MultiPlan::Direct(ops) if ops.len() >= skip => {
                self.compile_direct_ops(&ops[skip..], scope)?;
                self.emit(Instr::YieldDelta)?;
                Some(())
            }
            super::super::super::MultiPlan::DirectMember(ops, (slot, dom)) if ops.len() >= skip => {
                self.compile_direct_ops(&ops[skip..], scope)?;
                self.compile_member_assign_yield(*slot, dom, scope)
            }
            super::super::super::MultiPlan::If {
                lets,
                prefix_ops,
                cond,
                then_plan,
                else_plan,
            } if lets.is_empty() && prefix_ops.len() >= skip => self.compile_multi_plan_if(
                lets,
                &prefix_ops[skip..],
                cond,
                (then_plan, else_plan),
                scope,
            ),
            super::super::super::MultiPlan::Exists {
                lets,
                prefix_ops,
                bounds,
                body,
            } if lets.is_empty() && prefix_ops.len() >= skip => {
                self.compile_multi_plan_exists(lets, &prefix_ops[skip..], bounds, body, scope)
            }
            super::super::super::MultiPlan::Or {
                lets,
                prefix_ops,
                branches,
            } if lets.is_empty() && prefix_ops.len() >= skip => {
                self.compile_multi_plan_or(lets, &prefix_ops[skip..], branches, scope)
            }
            _ => None,
        }
    }
}

const fn multi_plan_leading_ops<'a, 'ast, 'src>(
    body: &'a super::super::super::MultiPlan<'ast, 'src>,
) -> Option<&'a [crate::relation::compiled::DirectOp<'ast, 'src>]> {
    match body {
        super::super::super::MultiPlan::Direct(ops)
        | super::super::super::MultiPlan::DirectMember(ops, _) => Some(ops.as_slice()),
        super::super::super::MultiPlan::If {
            lets, prefix_ops, ..
        }
        | super::super::super::MultiPlan::Exists {
            lets, prefix_ops, ..
        }
        | super::super::super::MultiPlan::Or {
            lets, prefix_ops, ..
        } if lets.is_empty() => Some(prefix_ops.as_slice()),
        _ => None,
    }
}
