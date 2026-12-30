//! Compile the next-state relation to a tree of guards and assignments.
//!
//! The tree branches where TLC's does, so it generates the same successors:
//! once for each disjunct and element that holds, even without an assignment.

use std::rc::Rc;

use diodor_syntax::{CaseArm, Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};

use super::compile::{Compiler, Place, Successor};
use super::distinct::Form;
use super::expr::{Row, Rows};
use super::graph::Node;
use super::scope::{Binding, Callee, Flags, declaration, define, find, ungroup};
use super::value::Val;
use super::{Decline, Result};

/// Steps of the next-state relation for one state.
#[derive(Debug)]
pub(super) enum Step<L> {
    All(Vec<Self>),
    /// Continue where the node holds.
    When(Node, Box<Self>),
    /// Generate everything as many times as the node says.
    Times(Node, Box<Self>),
    /// Generate a successor.
    Emit(L),
}

impl<L> Step<L> {
    pub(super) const fn none() -> Self {
        Self::All(Vec::new())
    }

    const fn is_none(&self) -> bool {
        matches!(self, Self::All(steps) if steps.is_empty())
    }

    fn all(steps: Vec<Self>) -> Self {
        let mut flat = Vec::with_capacity(steps.len());
        for step in steps {
            match step {
                Self::All(inner) => flat.extend(inner),
                step => flat.push(step),
            }
        }
        match flat.pop() {
            Some(only) if flat.is_empty() => only,
            Some(last) => {
                flat.push(last);
                Self::All(flat)
            }
            None => Self::none(),
        }
    }
}

/// What follows once the parts so far hold, given the variables assigned.
type Then<'t, 'm, 'p, 'n, L> =
    &'t mut dyn FnMut(&mut Compiler<'m, 'p, 'n>, &Successor) -> Result<Step<L>>;

impl<'m, 'p, 'n> Compiler<'m, 'p, 'n> {
    /// Compile `expr` at `place` and everything that `then` adds after it.
    pub(super) fn action<L>(
        &mut self,
        expr: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        self.enter()?;
        let step = self.action_here(expr, place, then)?;
        self.leave();
        Ok(step)
    }

    fn action_here<L>(
        &mut self,
        expr: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        // Once every variable has a value, TLC only tests what remains.
        if place.successor.iter().all(Option::is_some) {
            return self.guard(expr, place, then);
        }
        match &expr.kind {
            ExprKind::Group(inner) => self.action(inner, place, then),
            ExprKind::Let { definitions, body } => {
                let scope = define(definitions, &place.scope)?;
                self.action(body, &place.within(scope), then)
            }
            ExprKind::Junction { kind, items } => {
                let operands: Vec<_> = items.iter().map(|item| &item.operand).collect();
                if *kind == OperatorKind::And {
                    self.in_turn(&operands, place, then)
                } else {
                    self.any_of(&operands, place, then)
                }
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.binary_action(expr, (left, operator.kind, right), place, then),
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Unchanged => {
                self.unchanged(operand, place, then)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let condition = self.condition(condition, place)?;
                self.either(
                    condition,
                    |this, then| this.action(then_branch, place, then),
                    |this, then| this.action(else_branch, place, then),
                    then,
                )
            }
            ExprKind::Case { arms, other } => self.arms(arms, other.as_deref(), place, then),
            ExprKind::Quantifier {
                kind,
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                let tests = *kind == QuantifierKind::ForAll
                    && !self.deep_flags(expr, &place.scope).has(Flags::PRIMED);
                if tests && self.branches(body, place).unwrap_or(true) {
                    let times = self.times(expr, place)?;
                    let step = then(self, &place.successor)?;
                    return Ok(Step::Times(times.node, Box::new(step)));
                }
                let rows = self.rows(bounds, place)?;
                self.elements(*kind, rows, body, place, then)
            }
            _ => self.named(expr, place, then),
        }
    }

    fn binary_action<L>(
        &mut self,
        expr: &'m Expr<'p>,
        (left, operator, right): (&'m Expr<'p>, OperatorKind, &'m Expr<'p>),
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        match operator {
            OperatorKind::And => self.in_turn(&[left, right], place, then),
            OperatorKind::Or => self.any_of(&[left, right], place, then),
            OperatorKind::Implies => {
                let condition = self.condition(left, place)?;
                self.either(
                    condition,
                    |this, then| this.action(right, place, then),
                    |this, then| then(this, &place.successor),
                    then,
                )
            }
            OperatorKind::Equal | OperatorKind::In => match unassigned(left, &place.successor) {
                Some(slot) if operator == OperatorKind::Equal => {
                    let value = self.expression(right, place)?;
                    self.assign(slot, value, place, then)
                }
                Some(slot) => self.assign_each(slot, right, place, then),
                None => self.guard(expr, place, then),
            },
            _ => self.guard(expr, place, then),
        }
    }

    /// An operator that is called is compiled in place. A constant is not.
    fn named<L>(
        &mut self,
        expr: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let none = [].as_slice();
        let (name, arguments) = match &expr.kind {
            ExprKind::GlobalRead { name, .. } => {
                let id = declaration(self.model, name);
                let flags = id.and_then(|id| self.declared.get(&id));
                if flags.is_none_or(|flags| !flags.has(Flags::STATE)) {
                    return self.guard(expr, place, then);
                }
                (*name, none)
            }
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => (name.text, arguments.as_slice()),
            ExprKind::Identifier(name)
                if matches!(
                    find(&place.scope, name).map(|frame| frame.binding.clone()),
                    Some(Binding::Lazy(_))
                ) =>
            {
                (*name, none)
            }
            _ => return self.guard(expr, place, then),
        };
        match self.callee(name, &place.scope)? {
            Callee::Body {
                parameters,
                body,
                scope,
            } => {
                let scope = self.pass(&parameters, arguments, &scope, &place.scope)?;
                self.action(body, &place.within(scope), then)
            }
            Callee::Standard(_) => self.guard(expr, place, then),
        }
    }

    fn guard<L>(
        &mut self,
        expr: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let condition = self.condition(expr, place)?;
        self.when(condition, |this| then(this, &place.successor))
    }

    fn when<L>(
        &mut self,
        condition: Node,
        part: impl FnOnce(&mut Self) -> Result<Step<L>>,
    ) -> Result<Step<L>> {
        if self.build.graph.is_false(condition) {
            return Ok(Step::none());
        }
        if self.build.graph.is_true(condition) {
            return part(self);
        }
        let step = self.assuming(condition, true, part)?;
        // A guard that can fail is evaluated even if nothing follows it.
        if step.is_none() && !self.build.graph.can_fail(condition) {
            return Ok(step);
        }
        Ok(Step::When(condition, Box::new(step)))
    }

    fn either<L>(
        &mut self,
        condition: Node,
        yes: impl FnOnce(&mut Self, Then<'_, 'm, 'p, 'n, L>) -> Result<Step<L>>,
        no: impl FnOnce(&mut Self, Then<'_, 'm, 'p, 'n, L>) -> Result<Step<L>>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let a = self.when(condition, |this| yes(this, then))?;
        let otherwise = self.build.graph.not(condition);
        let b = self.when(otherwise, |this| no(this, then))?;
        Ok(Step::all(vec![a, b]))
    }

    fn arms<L>(
        &mut self,
        arms: &'m [CaseArm<'p>],
        other: Option<&'m Expr<'p>>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let Some((arm, rest)) = arms.split_first() else {
            let Some(other) = other else {
                let fail = self.build.graph.fail();
                return Ok(Step::When(fail, Box::new(Step::none())));
            };
            return self.action(other, place, then);
        };
        let condition = self.condition(&arm.condition, place)?;
        self.either(
            condition,
            |this, then| this.action(&arm.value, place, then),
            |this, then| this.arms(rest, other, place, then),
            then,
        )
    }

    fn in_turn<L>(
        &mut self,
        operands: &[&'m Expr<'p>],
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let Some((first, rest)) = operands.split_first() else {
            return then(self, &place.successor);
        };
        self.action(first, place, &mut |this, successor| {
            let place = Place {
                scope: place.scope.clone(),
                successor: Rc::clone(successor),
                primed: false,
            };
            this.in_turn(rest, &place, then)
        })
    }

    fn any_of<L>(
        &mut self,
        operands: &[&'m Expr<'p>],
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let mut steps = Vec::with_capacity(operands.len());
        for operand in operands {
            steps.push(self.action(operand, place, then)?);
        }
        Ok(Step::all(steps))
    }

    fn elements<L>(
        &mut self,
        kind: QuantifierKind,
        Rows { rows, failure }: Rows<'m, 'p>,
        body: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let step = match kind {
            QuantifierKind::Exists => {
                let mut steps = Vec::with_capacity(rows.len());
                for row in rows {
                    let place = place.within(row.scope);
                    let step = self.when(row.present, |this| this.action(body, &place, then))?;
                    steps.push(step);
                }
                Step::all(steps)
            }
            QuantifierKind::ForAll if self.any_branches(&rows, body, place)? => {
                self.every(&rows, body, place, then)?
            }
            QuantifierKind::ForAll => {
                let mut parts = Vec::with_capacity(rows.len());
                for row in rows {
                    let place = place.within(row.scope);
                    let holds =
                        self.assuming(row.present, true, |this| this.condition(body, &place))?;
                    parts.push((row.present, holds));
                }
                let every = self.build.quantify(&parts, true);
                self.when(every, |this| then(this, &place.successor))?
            }
            _ => return Err(Decline("temporal quantifier")),
        };
        Ok(match failure {
            Some(failure) => Step::When(failure, Box::new(step)),
            None => step,
        })
    }

    fn any_branches(
        &mut self,
        rows: &[Row<'m, 'p>],
        body: &'m Expr<'p>,
        place: &Place<'m, 'p>,
    ) -> Result<bool> {
        rows.first().map_or(Ok(false), |row| {
            self.branches(body, &place.within(row.scope.clone()))
        })
    }

    /// Whether an action can assign variables or generate several successors,
    /// rather than only test the state.
    fn branches(&mut self, expr: &'m Expr<'p>, place: &Place<'m, 'p>) -> Result<bool> {
        self.enter()?;
        let any = |this: &mut Self, items: &[&'m Expr<'p>], place: &Place<'m, 'p>| {
            for item in items {
                if this.branches(item, place)? {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        let branches = match &expr.kind {
            ExprKind::Group(inner) => self.branches(inner, place)?,
            ExprKind::Junction { kind, items } if *kind == OperatorKind::And => {
                let items: Vec<_> = items.iter().map(|item| &item.operand).collect();
                any(self, &items, place)?
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::And => any(self, &[left, right], place)?,
            ExprKind::Binary {
                operator, right, ..
            } if operator.kind == OperatorKind::Implies => {
                self.deep_flags(expr, &place.scope).has(Flags::PRIMED)
                    || self.branches(right, place)?
            }
            ExprKind::Binary { operator, .. } if operator.kind != OperatorKind::Or => {
                self.deep_flags(expr, &place.scope).has(Flags::PRIMED)
            }
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => match self.callee(name.text, &place.scope)? {
                Callee::Body {
                    parameters,
                    body,
                    scope,
                } => {
                    let scope = self.pass(&parameters, arguments, &scope, &place.scope)?;
                    self.branches(body, &place.within(scope))?
                }
                Callee::Standard(_) => false,
            },
            ExprKind::Prefix { operator, .. } if operator.kind == OperatorKind::Not => {
                self.deep_flags(expr, &place.scope).has(Flags::PRIMED)
            }
            ExprKind::Boolean(_) | ExprKind::Index { .. } | ExprKind::Field { .. } => {
                self.deep_flags(expr, &place.scope).has(Flags::PRIMED)
            }
            _ => true,
        };
        self.leave();
        Ok(branches)
    }

    /// TLC treats a universal quantifier in an action as a conjunction with a
    /// part for each element.
    fn every<L>(
        &mut self,
        rows: &[Row<'m, 'p>],
        body: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let Some((first, rest)) = rows.split_first() else {
            return then(self, &place.successor);
        };
        let inner = place.within(first.scope.clone());
        let present = |this: &mut Self, then: Then<'_, 'm, 'p, 'n, L>| {
            this.action(body, &inner, &mut |this, successor| {
                let place = Place {
                    scope: place.scope.clone(),
                    successor: Rc::clone(successor),
                    primed: false,
                };
                this.every(rest, body, &place, then)
            })
        };
        let absent =
            |this: &mut Self, then: Then<'_, 'm, 'p, 'n, L>| this.every(rest, body, place, then);
        self.either(first.present, present, absent, then)
    }

    fn assign<L>(
        &mut self,
        slot: usize,
        value: Val,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        if let Some(assigned) = place.successor.get(slot).and_then(Option::as_ref) {
            let same = self.build.equal(assigned, &value)?;
            return self.when(same, |this| then(this, &place.successor));
        }
        // The value is evaluated here, before the parts that follow.
        let failure = self.build.failure(&value);
        if value.is_fail() {
            let fail = self.build.graph.fail();
            return Ok(Step::When(fail, Box::new(Step::none())));
        }
        let mut successor = place.successor.as_ref().clone();
        *successor.get_mut(slot).ok_or(Decline("variable"))? = Some(value);
        let step = then(self, &Rc::new(successor))?;
        Ok(match failure {
            Some(failure) => Step::When(failure, Box::new(step)),
            None => step,
        })
    }

    fn assign_each<L>(
        &mut self,
        slot: usize,
        set: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        if self.form(set, place)? == Form::Repeats {
            return Err(Decline("assignment from a set that can repeat elements"));
        }
        let set = self.expression(set, place)?;
        if set.is_fail() {
            let fail = self.build.graph.fail();
            return Ok(Step::When(fail, Box::new(Step::none())));
        }
        let mut steps = Vec::new();
        for (present, element) in self.build.each(&set)? {
            let value = Val::Const(element);
            steps.push(self.when(present, |this| this.assign(slot, value, place, then))?);
        }
        let step = Step::all(steps);
        Ok(match self.build.failure(&set) {
            Some(failure) => Step::When(failure, Box::new(step)),
            None => step,
        })
    }

    fn unchanged<L>(
        &mut self,
        expr: &'m Expr<'p>,
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        match &ungroup(expr).kind {
            ExprKind::StateRead { slot, .. } => {
                let value = self.variables.get(*slot).cloned();
                self.assign(*slot, value.ok_or(Decline("variable"))?, place, then)
            }
            ExprKind::Tuple(items) => {
                let items: Vec<_> = items.iter().collect();
                self.all_unchanged(&items, place, then)
            }
            ExprKind::GlobalRead { name, .. } => match self.callee(name, &None)? {
                Callee::Body { body, scope, .. } => {
                    self.unchanged(body, &place.within(scope), then)
                }
                Callee::Standard(_) => Err(Decline("unsupported UNCHANGED")),
            },
            _ => Err(Decline("unsupported UNCHANGED")),
        }
    }

    fn all_unchanged<L>(
        &mut self,
        items: &[&'m Expr<'p>],
        place: &Place<'m, 'p>,
        then: Then<'_, 'm, 'p, 'n, L>,
    ) -> Result<Step<L>> {
        let Some((first, rest)) = items.split_first() else {
            return then(self, &place.successor);
        };
        self.unchanged(first, place, &mut |this, successor| {
            let place = Place {
                scope: place.scope.clone(),
                successor: Rc::clone(successor),
                primed: false,
            };
            this.all_unchanged(rest, &place, then)
        })
    }
}

/// The variable in `x'`, unless the successor already has a value for it.
fn unassigned(expr: &Expr<'_>, successor: &Successor) -> Option<usize> {
    let ExprKind::Postfix { operator, operand } = &ungroup(expr).kind else {
        return None;
    };
    let ExprKind::StateRead { slot, .. } = &ungroup(operand).kind else {
        return None;
    };
    let free = operator.kind == OperatorKind::Prime && successor.get(*slot)?.is_none();
    free.then_some(*slot)
}
