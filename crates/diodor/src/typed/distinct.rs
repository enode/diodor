//! Whether TLC meets each element of a set once in `x' \in S`.
//!
//! TLC keeps `UNION S` and some `S \cup T` unevaluated and walks their parts,
//! so `x' \in UNION {0..1, 1..2}` generates the successor with 1 twice. It
//! merges the elements first in quantifiers.

use diodor_syntax::{Expr, ExprKind, OperatorKind};

use super::Result;
use super::compile::{Compiler, Place};
use super::scope::{Binding, Callee, define, find, ungroup};

/// How TLC represents a set.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum Form {
    /// It can have repeated elements, or is not known.
    Repeats,
    /// Its elements are distinct.
    Distinct,
    /// Also merges with other sets of this form.
    Listed,
}

impl<'m, 'p> Compiler<'m, 'p, '_> {
    pub(super) fn form(&mut self, set: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Form> {
        self.enter()?;
        let form = self.form_here(set, at)?;
        self.leave();
        Ok(form)
    }

    fn form_here(&mut self, set: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Form> {
        Ok(match &set.kind {
            ExprKind::Group(inner) => self.form(inner, at)?,
            ExprKind::Set(_) | ExprKind::SetMap { .. } | ExprKind::ConstSlot { .. } => Form::Listed,
            ExprKind::StateRead { .. } | ExprKind::Index { .. } | ExprKind::Field { .. }
                if reads_variable(set) =>
            {
                Form::Distinct
            }
            ExprKind::SetFilter { bound, .. } => self.form(&bound.domain, at)?,
            ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::PowerSet => {
                Form::Distinct
            }
            ExprKind::FunctionSet { domain, range } => {
                self.product_form([&**domain, &**range], at)?
            }
            ExprKind::RecordSet(fields) => {
                self.product_form(fields.iter().map(|field| &field.value), at)?
            }
            ExprKind::CartesianProduct { factors, .. } => self.product_form(factors, at)?,
            ExprKind::Binary {
                left,
                operator,
                right,
            } => {
                let (a, b) = (self.form(left, at)?, self.form(right, at)?);
                match operator.kind {
                    OperatorKind::Union if a.min(b) == Form::Listed => Form::Listed,
                    OperatorKind::Intersect => a.min(b),
                    OperatorKind::SetDifference => a,
                    _ => Form::Repeats,
                }
            }
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => self.form(then_branch, at)?.min(self.form(else_branch, at)?),
            ExprKind::Let { definitions, body } => {
                let scope = define(definitions, &at.scope)?;
                self.form(body, &at.within(scope))?
            }
            ExprKind::Identifier(name) => {
                match find(&at.scope, name).map(|frame| frame.binding.clone()) {
                    Some(Binding::Lazy(lazy)) => self.form(lazy.expr, &at.within(lazy.scope))?,
                    _ => Form::Repeats,
                }
            }
            ExprKind::GlobalRead { name, .. } => self.called_form(name, &[], at)?,
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => self.called_form(name.text, arguments, at)?,
            _ => Form::Repeats,
        })
    }

    fn product_form(
        &mut self,
        factors: impl IntoIterator<Item = &'m Expr<'p>>,
        at: &Place<'m, 'p>,
    ) -> Result<Form> {
        let mut form = Form::Distinct;
        for factor in factors {
            form = form.min(self.form(factor, at)?);
        }
        Ok(form)
    }

    fn called_form(
        &mut self,
        name: &str,
        arguments: &'m [Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Form> {
        let configured = self.model.executable().reference(name);
        if configured.is_some_and(|id| self.model.literal(id).is_some()) {
            return Ok(Form::Listed);
        }
        match self.callee(name, &at.scope)? {
            Callee::Body {
                parameters,
                body,
                scope,
            } => {
                let scope = self.pass(&parameters, arguments, &scope, &at.scope)?;
                self.form(body, &at.within(scope))
            }
            Callee::Standard(".." | "BOOLEAN") => Ok(Form::Listed),
            Callee::Standard(_) => Ok(Form::Repeats),
        }
    }
}

/// Whether a value is part of a variable's. TLC has merged its elements, but
/// can still keep it as a `UNION`, which does not merge with other sets.
fn reads_variable(expr: &Expr<'_>) -> bool {
    match &ungroup(expr).kind {
        ExprKind::StateRead { .. } => true,
        ExprKind::Index { target, .. } | ExprKind::Field { target, .. } => reads_variable(target),
        _ => false,
    }
}
