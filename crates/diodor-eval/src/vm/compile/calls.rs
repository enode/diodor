//! Operator inlining, call argument preparation, and `LET` binding lowering
//! for the Tier 2 VM compiler.

use std::rc::Rc;

use diodor_syntax::{Expr, ExprKind, LocalDefinition, LocalDefinitionKind, OperatorName};

use crate::environment::{OperatorClosure, Parameter, Scope, Target};
use crate::operators::Lookup;

use super::super::ir::Instr;
use super::super::value::{Reg, SetUse};
use super::analysis::{
    count_scalar_uses_expr, defs_use_name, expr_mentions, is_fusable_or_borrow_expr,
    param_evaluated_first, strip_group,
};
use super::{LocalVal, MAX_INLINE_DEPTH, RegTy, VmCompiler};

enum SetFoldMatch {
    Compiled(Reg, RegTy),
    Aborted,
    NotMatched,
}

impl<'ast, 'src> VmCompiler<'_, '_, 'ast, 'src> {
    pub(in crate::vm) fn inline_closure(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        match closure.target {
            Target::Builtin(builtin) => {
                self.compile_builtin_call(builtin, args, caller_scope, primed)
            }
            Target::Definition { parameters, body } => {
                self.inline_definition(closure, parameters, body, args, caller_scope, primed)
            }
            Target::Function { bounds, body } if args.is_empty() => {
                self.compile_function(bounds, body, &closure.scope, primed)
            }
            Target::Function { .. } => None,
        }
    }

    fn inline_definition(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        parameters: crate::environment::Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if self.inline_depth >= MAX_INLINE_DEPTH || parameters.len() != args.len() {
            return None;
        }
        match self.try_compile_set_fold_call(closure, parameters, body, args, caller_scope, primed)
        {
            SetFoldMatch::Compiled(reg, ty) => return Some((reg, ty)),
            SetFoldMatch::Aborted => return None,
            SetFoldMatch::NotMatched => {}
        }
        if let Some(rec) = self.try_compile_recursive_call(closure, args, caller_scope, primed) {
            return Some(rec);
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) {
            return None;
        }
        let mut bound_args = Vec::with_capacity(args.len());
        let snap = self.snapshot_locals();
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let (pname, val) = match param {
                Parameter::Value(pname) => {
                    let loc = self.prepare_call_arg_for_body(
                        pname,
                        body,
                        arg,
                        caller_scope,
                        &snap,
                        primed,
                    )?;
                    (pname, loc)
                }
                Parameter::Operator { name: pname, arity } => {
                    (pname, self.prepare_op_arg(arg, arity, caller_scope, &snap)?)
                }
            };
            bound_args.push((pname, val));
        }
        self.call_stack.push(body_addr);
        self.inline_depth += 1;
        let saved = std::mem::replace(&mut self.locals, bound_args);
        let res = self.compile_expr(body, &closure.scope, primed);
        self.locals = saved;
        self.inline_depth -= 1;
        self.call_stack.pop();
        res
    }

    fn try_compile_set_fold_call(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        parameters: crate::environment::Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        args: &'ast [Expr<'src>],
        caller_scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> SetFoldMatch {
        if !closure.scope.is_empty() {
            return SetFoldMatch::NotMatched;
        }
        if let Some(pat) = crate::operators::match_set_sum_body(parameters, body, self.env) {
            return match self.compile_set_sum_call(pat, args, caller_scope, primed) {
                Some((r, t)) => SetFoldMatch::Compiled(r, t),
                None => SetFoldMatch::Aborted,
            };
        }
        if let Some(pat) = crate::operators::match_set_max_body(parameters, body, self.env) {
            return match self.compile_set_max_call(pat, &args[0], caller_scope, primed) {
                Some((r, t)) => SetFoldMatch::Compiled(r, t),
                None => SetFoldMatch::Aborted,
            };
        }
        SetFoldMatch::NotMatched
    }

    fn prepare_op_arg(
        &self,
        arg: &'ast Expr<'src>,
        expected_arity: usize,
        caller_scope: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
    ) -> Option<LocalVal<'ast, 'src>> {
        let stripped = strip_group(arg);
        match &stripped.kind {
            ExprKind::Lambda { parameters, body } if parameters.len() == expected_arity => {
                Some(LocalVal::Op {
                    closure: OperatorClosure {
                        target: Target::Definition {
                            parameters: crate::environment::Parameters::Lambda(parameters),
                            body,
                        },
                        scope: caller_scope.clone(),
                        local: None,
                    },
                    snap: Rc::clone(snap),
                })
            }
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                if let Some(LocalVal::Op { closure, snap }) = self.lookup_local(name) {
                    return (closure.arity() == expected_arity)
                        .then_some(LocalVal::Op { closure, snap });
                }
                if self.lookup_local(name).is_some() {
                    return None;
                }
                if let Some(Lookup::Operator(op)) = caller_scope.lookup(name) {
                    return (op.arity() == expected_arity).then(|| LocalVal::Op {
                        closure: op.into_owned(),
                        snap: Rc::from([]),
                    });
                }
                if caller_scope.lookup(name).is_some() {
                    return None;
                }
                let op = self.env.operator(name)?;
                (op.arity() == expected_arity).then(|| LocalVal::Op {
                    closure: op.clone(),
                    snap: Rc::from([]),
                })
            }
            _ => None,
        }
    }

    fn peel_const_if(
        &self,
        mut expr: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
    ) -> &'ast Expr<'src> {
        let mut hops = 0_usize;
        while hops < 16 {
            let stripped = strip_group(expr);
            let ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } = &stripped.kind
            else {
                return stripped;
            };
            let Some(b) = self
                .try_eval_const(condition, scope)
                .and_then(|v| v.as_bool())
            else {
                return stripped;
            };
            expr = if b { then_branch } else { else_branch };
            hops += 1;
        }
        strip_group(expr)
    }

    fn prepare_call_arg_for_body(
        &mut self,
        pname: &'src str,
        body: &'ast Expr<'src>,
        arg: &'ast Expr<'src>,
        caller_scope: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        primed: bool,
    ) -> Option<LocalVal<'ast, 'src>> {
        let stripped = self.peel_const_if(arg, caller_scope);
        if let ExprKind::Identifier(name) = stripped.kind
            && let Some(loc) = self.lookup_local(name)
            && !matches!(loc, LocalVal::Op { .. })
        {
            return Some(loc);
        }
        if !matches!(
            stripped.kind,
            ExprKind::SetFilter { .. } | ExprKind::Function { .. }
        ) && let Some(val) = self.try_eval_const(stripped, caller_scope)
        {
            return Some(LocalVal::Const(val));
        }
        if is_fusable_or_borrow_expr(stripped, self.env) {
            return Some(LocalVal::Ast {
                expr: stripped,
                scope: caller_scope.clone(),
                snap: Rc::clone(snap),
                stack: self.snapshot_stack(),
                primed,
            });
        }
        if param_evaluated_first(body, pname, 0) {
            let mark = self.next_reg;
            let (r, ty) = self.compile_expr(stripped, caller_scope, primed)?;
            let pinned = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: pinned,
                src: r,
            })?;
            self.reclaim_temps(mark);
            return Some(LocalVal::Reg(pinned, ty));
        }
        self.prepare_call_arg(stripped, caller_scope, snap, primed)
    }

    pub(in crate::vm) fn prepare_call_arg(
        &mut self,
        arg: &'ast Expr<'src>,
        caller_scope: &Scope<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        primed: bool,
    ) -> Option<LocalVal<'ast, 'src>> {
        let stripped = self.peel_const_if(arg, caller_scope);
        if let ExprKind::Identifier(name) = stripped.kind
            && let Some(loc) = self.lookup_local(name)
            && !matches!(loc, LocalVal::Op { .. })
        {
            return Some(loc);
        }
        let stack = self.snapshot_stack();
        if !matches!(
            stripped.kind,
            ExprKind::SetFilter { .. } | ExprKind::Function { .. }
        ) && let Some(val) = self.try_eval_const(stripped, caller_scope)
        {
            return Some(LocalVal::Const(val));
        }
        if is_fusable_or_borrow_expr(stripped, self.env) {
            return Some(LocalVal::Ast {
                expr: stripped,
                scope: caller_scope.clone(),
                snap: Rc::clone(snap),
                stack,
                primed,
            });
        }
        if let Some(bit) = self.alloc_lazy_bit() {
            let reg = self.alloc_pinned_reg()?;
            if self.loop_depth > 0 {
                self.emit(Instr::ClearLazyDone { bit })?;
            }
            return Some(LocalVal::Lazy {
                bit,
                reg,
                expr: stripped,
                scope: caller_scope.clone(),
                snap: Rc::clone(snap),
                stack,
                primed,
            });
        }
        Some(LocalVal::Ast {
            expr: stripped,
            scope: caller_scope.clone(),
            snap: Rc::clone(snap),
            stack,
            primed,
        })
    }

    pub(super) fn compile_call(
        &mut self,
        name: &'src str,
        slot: Option<usize>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Some(LocalVal::Op { closure, snap }) = self.lookup_local(name) {
            return self.compile_local_op_call(&closure, &snap, args, scope, primed);
        }
        if self.lookup_local(name).is_some() {
            return None;
        }
        if let Some(Lookup::Operator(op)) = scope.lookup(name) {
            return self.inline_closure(&op, args, scope, primed);
        }
        if scope.lookup(name).is_some() {
            return None;
        }
        if let [arg] = args
            && let Some(res) = self.try_compile_pure_call1(name, slot, arg, scope, primed)
        {
            return Some(res);
        }
        if let Some(res) = self.try_compile_parent_memo_loop_call(name, slot, args, scope, primed) {
            return Some(res);
        }
        if let Some(res) = self.try_compile_memo_global_call(name, slot, args, scope, primed) {
            return Some(res);
        }
        let op = slot
            .and_then(|s| self.env.global_slot(name, s)?.operator.as_ref())
            .or_else(|| self.env.operator(name))?;
        self.inline_closure(op, args, scope, primed)
    }

    fn compile_local_op_call(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        snap: &Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        args: &'ast [Expr<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        if let Target::Builtin(builtin) = closure.target {
            return self.compile_builtin_call(builtin, args, scope, primed);
        }
        let caller_snap = self.snapshot_locals();
        let Target::Definition { parameters, body } = closure.target else {
            return None;
        };
        if parameters.len() != args.len() {
            return None;
        }
        let mut next_locals = snap.to_vec();
        for (param, arg) in parameters.iter().zip(args.iter()) {
            let (pname, v) = match param {
                Parameter::Value(pname) => (
                    pname,
                    self.prepare_call_arg(arg, scope, &caller_snap, primed)?,
                ),
                Parameter::Operator { name: pname, arity } => {
                    (pname, self.prepare_op_arg(arg, arity, scope, &caller_snap)?)
                }
            };
            next_locals.push((pname, v));
        }
        let body_addr = std::ptr::from_ref(body).addr();
        if self.call_stack.contains(&body_addr) || self.call_stack.len() >= MAX_INLINE_DEPTH {
            return None;
        }
        self.call_stack.push(body_addr);
        let saved = std::mem::replace(&mut self.locals, next_locals);
        let res = self.compile_expr(body, &closure.scope, primed);
        self.locals = saved;
        self.call_stack.pop();
        res
    }

    pub(in crate::vm) fn bind_let_defs(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<()> {
        self.bind_let_defs_with_cache(definitions, scope, primed, |_| false)
    }

    pub(in crate::vm) fn bind_stream_let_defs(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<()> {
        for (idx, def) in definitions.iter().enumerate() {
            let streamable = matches!(
                &def.kind,
                LocalDefinitionKind::Operator {
                    parameters,
                    body,
                    ..
                } if parameters.is_empty() && self.expr_is_streamable(body, scope, 0)
            );
            self.bind_single_let_def(
                def,
                &definitions[idx + 1..],
                scope,
                primed,
                streamable,
                &mut |_| false,
            )?;
        }
        Some(())
    }

    pub(super) fn bind_let_defs_with_cache(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        mut cache_field_binding: impl FnMut(&'src str) -> bool,
    ) -> Option<()> {
        for (idx, def) in definitions.iter().enumerate() {
            self.bind_single_let_def(
                def,
                &definitions[idx + 1..],
                scope,
                primed,
                false,
                &mut cache_field_binding,
            )?;
        }
        Some(())
    }

    fn bind_single_let_def(
        &mut self,
        def: &'ast LocalDefinition<'src>,
        rest: &'ast [LocalDefinition<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        force_ast: bool,
        cache_field_binding: &mut impl FnMut(&'src str) -> bool,
    ) -> Option<()> {
        let LocalDefinitionKind::Operator {
            name: OperatorName::Named(op_name),
            parameters,
            body: def_body,
            ..
        } = &def.kind
        else {
            return None;
        };
        let snap = self.snapshot_locals();
        if !parameters.is_empty() {
            let closure = OperatorClosure {
                target: Target::Definition {
                    parameters: crate::environment::Parameters::Local(parameters),
                    body: def_body,
                },
                scope: scope.clone(),
                local: None,
            };
            self.locals
                .push((op_name.text, LocalVal::Op { closure, snap }));
            return Some(());
        }
        let before = std::mem::replace(&mut self.set_use, SetUse::Named);
        let local_val = self.make_nullary_let_val(
            (op_name.text, def_body, rest),
            scope,
            snap,
            (primed, force_ast),
            cache_field_binding,
        );
        self.set_use = before;
        let local_val = local_val?;
        self.locals.push((op_name.text, local_val));
        Some(())
    }

    fn make_nullary_let_val(
        &mut self,
        (name, def_body, rest): (&'src str, &'ast Expr<'src>, &'ast [LocalDefinition<'src>]),
        scope: &Scope<'ast, 'src>,
        snap: Rc<[(&'src str, LocalVal<'ast, 'src>)]>,
        (primed, force_ast): (bool, bool),
        cache_field_binding: &mut impl FnMut(&'src str) -> bool,
    ) -> Option<LocalVal<'ast, 'src>> {
        if !primed
            && !force_ast
            && let Some(val) = self.try_eval_const(def_body, scope)
        {
            return Some(LocalVal::Const(val));
        }
        let stack = self.snapshot_stack();
        let stripped = strip_group(def_body);
        if !primed
            && !force_ast
            && !is_fusable_or_borrow_expr(stripped, self.env)
            && super::super::compile_compound::memo::expr_worth_loop_memo(def_body)
            && let Some(deps) = self.resolve_memo_deps(&[def_body])
            && let Some(table) = self.alloc_memo_table()
        {
            return Some(LocalVal::Memo {
                table,
                deps: Rc::from(deps),
                expr: def_body,
                scope: scope.clone(),
                snap,
                stack,
            });
        }
        let prefer_lazy = !force_ast
            && (!is_fusable_or_borrow_expr(stripped, self.env)
                || (matches!(stripped.kind, ExprKind::Field { .. })
                    && !defs_use_name(rest, name)
                    && cache_field_binding(name)));
        if prefer_lazy && let Some(bit) = self.alloc_lazy_bit() {
            let reg = self.alloc_pinned_reg()?;
            if self.loop_depth > 0 {
                self.emit(Instr::ClearLazyDone { bit })?;
            }
            return Some(LocalVal::Lazy {
                bit,
                reg,
                expr: def_body,
                scope: scope.clone(),
                snap,
                stack,
                primed,
            });
        }
        Some(LocalVal::Ast {
            expr: def_body,
            scope: scope.clone(),
            snap,
            stack,
            primed,
        })
    }

    pub(in crate::vm) fn bind_eager_let_defs(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        scope: &Scope<'ast, 'src>,
        primed: bool,
        eager_fusable: bool,
    ) -> Option<()> {
        for (idx, def) in definitions.iter().enumerate() {
            let LocalDefinitionKind::Operator {
                name: OperatorName::Named(op_name),
                parameters,
                body: def_body,
                ..
            } = &def.kind
            else {
                return None;
            };
            if !parameters.is_empty()
                || (!eager_fusable && is_fusable_or_borrow_expr(strip_group(def_body), self.env))
            {
                self.bind_single_let_def(
                    def,
                    &definitions[idx + 1..],
                    scope,
                    primed,
                    false,
                    &mut |_| false,
                )?;
                continue;
            }
            let mark = self.next_reg;
            let ref_mark = self.next_ref;
            let (val_r, ty) = self.compile_expr(def_body, scope, primed)?;
            let pinned = self.alloc_pinned_reg()?;
            self.emit(Instr::Move {
                dst: pinned,
                src: val_r,
            })?;
            self.next_ref = ref_mark;
            self.reclaim_temps(mark);
            self.locals.push((op_name.text, LocalVal::Reg(pinned, ty)));
        }
        Some(())
    }

    pub(super) fn compile_let(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        body: &'ast Expr<'src>,
        scope: &Scope<'ast, 'src>,
        primed: bool,
    ) -> Option<(Reg, RegTy)> {
        let saved_len = self.locals.len();
        let env = self.env;
        let eager_ok = matches!(
            strip_group(body).kind,
            ExprKind::Tuple(_) | ExprKind::Record(_) | ExprKind::Set(_)
        ) && definitions.iter().enumerate().all(|(i, d)| match &d.kind {
            LocalDefinitionKind::Operator {
                name: OperatorName::Named(n),
                parameters,
                ..
            } => {
                parameters.is_empty()
                    && (defs_use_name(&definitions[i + 1..], n.text) || expr_mentions(body, n.text))
            }
            _ => false,
        });
        let ok = if eager_ok {
            self.bind_eager_let_defs(definitions, scope, primed, false)
        } else {
            self.bind_let_defs_with_cache(definitions, scope, primed, |name| {
                count_scalar_uses_expr(body, name, env).is_some_and(|n| n >= 2)
            })
        };
        if ok.is_none() {
            self.locals.truncate(saved_len);
            return None;
        }
        let res = self.compile_expr(body, scope, primed);
        self.locals.truncate(saved_len);
        res
    }
}
