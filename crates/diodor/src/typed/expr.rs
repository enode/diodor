//! Specialize expressions to the variables' shapes.

use diodor_syntax::{
    Binder, Bound, CaseArm, ExceptSelector, ExceptUpdate, Expr, ExprKind, JunctionItem, Operator,
    OperatorKind, QuantifierBindings, QuantifierKind,
};
use diodor_values::{Origin, Value};

use super::compile::{Compiler, Place};
use super::graph::{Node, Op};
use super::partial::{Partial, numbered, same_blank};
use super::scope::{
    Binding, Callee, Flags, Frame, Scope, bind, bind_element, declaration, define, find, ungroup,
};
use super::value::{Builder, Val};
use super::{Decline, Result};

/// Largest number of combinations of elements a binder is unrolled to.
const MAX_ROWS: usize = 20_000;
/// Largest number of keys of a function built from parts.
const MAX_KEYS: usize = 256;

/// One choice of elements for a list of bounds.
pub(super) struct Row<'m, 'p> {
    /// Whether every element is present.
    pub(super) present: Node,
    pub(super) scope: Scope<'m, 'p>,
    pub(super) values: Vec<Value>,
}

pub(super) struct Joined<'m, 'p> {
    pub(super) rows: Vec<Row<'m, 'p>>,
    /// Fails where evaluating a domain fails.
    pub(super) failure: Option<Node>,
    /// How TLC holds the domains.
    origin: Origin,
}

/// The images of a mapped set, each with the condition for its presence.
struct Images {
    parts: Vec<(Node, Val)>,
    failure: Option<Node>,
}

impl<'m, 'p> Compiler<'m, 'p, '_> {
    pub(super) fn expression(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Val> {
        self.enter()?;
        let start = self.build.wrong_kinds.len();
        let value = match self.closed(expr, at)? {
            Some(value) => value,
            None => self.open(expr, at)?,
        };
        self.leave();
        let wrong = self.build.wrong_kinds(start);
        self.build.guarded(wrong, value)
    }

    pub(super) fn condition(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Node> {
        let value = self.expression(expr, at)?;
        self.build.truth(&value)
    }

    fn open(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Val> {
        match &expr.kind {
            ExprKind::Group(inner) => self.expression(inner, at),
            ExprKind::Let { definitions, body } => {
                let scope = define(definitions, &at.scope)?;
                self.expression(body, &at.within(scope))
            }
            ExprKind::StateRead { slot, .. } => self.variable(*slot, at),
            ExprKind::Identifier(name) => self.local(name, at),
            ExprKind::At => self.local("@", at),
            ExprKind::GlobalRead { name, .. } => self.global(name, at),
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => self.call(name.text, arguments, at),
            ExprKind::Index { target, arguments } => self.apply(target, arguments, at),
            ExprKind::Field { target, field } => {
                let target = self.expression(target, at)?;
                self.select_key(&target, &Val::Const(Value::string(field.text)))
            }
            ExprKind::Except { target, updates } => self.except(target, updates, at),
            ExprKind::Prefix { operator, operand } => self.prefix(*operator, operand, at),
            ExprKind::Postfix { operator, operand } if operator.kind == OperatorKind::Prime => {
                if at.primed {
                    return Err(Decline("nested prime"));
                }
                let mut place = at.clone();
                place.primed = true;
                self.expression(operand, &place)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => self.binary(left, *operator, right, at),
            ExprKind::Junction { kind, items } => self.junction(*kind, items, at),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.branch(condition, then_branch, else_branch, at),
            ExprKind::Case { arms, other } => self.case(arms, other.as_deref(), at),
            _ => self.collection(expr, at),
        }
    }

    fn collection(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Val> {
        match &expr.kind {
            ExprKind::Tuple(items) => {
                let values = self.expressions(items, at)?;
                let keys = (1..).map(Value::int).take(values.len()).collect();
                self.build.map(keys, values)
            }
            ExprKind::Record(fields) => {
                let mut values = Vec::with_capacity(fields.len());
                for field in fields {
                    values.push(self.expression(&field.value, at)?);
                }
                let names = fields.iter().map(|field| Value::string(field.name.text));
                self.build.map(names.collect(), values)
            }
            ExprKind::Set(items) => {
                let present = self.build.graph.truth(true);
                let values = self.expressions(items, at)?;
                let parts: Vec<_> = values.into_iter().map(|value| (present, value)).collect();
                self.build.collect(&parts)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.filter(std::slice::from_ref(bound.as_ref()), predicate, at)
            }
            ExprKind::SetMap { element, bounds } => self.image(element, bounds, at),
            ExprKind::Function { bounds, body } => self.function(bounds, body, at),
            ExprKind::Quantifier {
                kind: kind @ (QuantifierKind::ForAll | QuantifierKind::Exists),
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => self.quantifier(*kind == QuantifierKind::ForAll, bounds, body, at),
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => self.choose(binder, domain, predicate, at),
            _ => Err(Decline("unsupported expression")),
        }
    }

    pub(super) fn expressions(
        &mut self,
        items: &'m [Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Vec<Val>> {
        items.iter().map(|item| self.expression(item, at)).collect()
    }

    fn variable(&self, slot: usize, at: &Place<'m, 'p>) -> Result<Val> {
        let value = if at.primed {
            at.successor.get(slot).and_then(Option::as_ref)
        } else {
            self.variables.get(slot)
        };
        value
            .cloned()
            .ok_or(Decline("variable read before it is assigned"))
    }

    fn local(&mut self, name: &str, at: &Place<'m, 'p>) -> Result<Val> {
        let frame = find(&at.scope, name).ok_or(Decline("unresolved name"))?;
        match &frame.binding {
            Binding::Value(value) => Ok(value.clone()),
            Binding::Lazy(lazy) => self.force(lazy, at),
            Binding::Function(bounds, body) => {
                let place = at.within(Some(std::rc::Rc::clone(&frame)));
                self.function(bounds, body, &place)
            }
            Binding::Operator(..) | Binding::Alias(..) => Err(Decline("operator as a value")),
        }
    }

    fn global(&mut self, name: &str, at: &Place<'m, 'p>) -> Result<Val> {
        let id = declaration(self.model, name).ok_or(Decline("unresolved name"))?;
        let primed = at.primed
            || self
                .declared
                .get(&id)
                .is_none_or(|flags| flags.has(Flags::PRIMED));
        if !primed && let Some(value) = self.cached_global(id) {
            return Ok(value);
        }
        let Callee::Body {
            body, parameters, ..
        } = self.callee(name, &None)?
        else {
            return Err(Decline("standard set as a value"));
        };
        if !parameters.is_empty() {
            return Err(Decline("operator as a value"));
        }
        let place = at.within(None);
        if primed {
            return self.expression(body, &place);
        }
        let (value, memo) = self.recorded(body, &place)?;
        self.cache_global(id, memo);
        Ok(value)
    }

    fn call(&mut self, name: &str, arguments: &'m [Expr<'p>], at: &Place<'m, 'p>) -> Result<Val> {
        match self.callee(name, &at.scope)? {
            Callee::Body {
                parameters,
                body,
                scope,
            } => {
                let scope = self.pass(&parameters, arguments, &scope, &at.scope)?;
                let value = self.unrolled(body, &at.within(scope))?;
                Ok(value.unwrap_or(Val::Fail))
            }
            Callee::Standard("SelectSeq") => match arguments {
                [sequence, test] => self.select_sequence(sequence, test, at),
                _ => Err(Decline("unsupported standard operator")),
            },
            Callee::Standard(name) => {
                let values = self.expressions(arguments, at)?;
                self.standard(name, &values)
            }
        }
    }

    fn select_sequence(
        &mut self,
        sequence: &'m Expr<'p>,
        test: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let sequence = self.expression(sequence, at)?;
        let Callee::Body {
            parameters,
            body,
            scope,
        } = self.aliased(test, &at.scope)?
        else {
            return Err(Decline("standard operator as an argument"));
        };
        let &[parameter] = parameters.as_ref() else {
            return Err(Decline("call with another number of arguments"));
        };
        if sequence.is_fail() {
            return Ok(Val::Fail);
        }
        let failure = self.build.failure(&sequence);
        let own = self.build.partial(&sequence)?;
        if !own.is_sequence {
            return Err(Decline("sequence operation on another function"));
        }
        let mut result = Val::Const(Value::tuple(Vec::new()).map_err(|_| Decline("tuple"))?);
        for (position, value) in own.values.iter().enumerate() {
            let present = self.build.present(&own, position);
            let scope = bind(&scope, parameter, Binding::Value(value.clone()));
            let holds = self.assuming(present, true, |this| {
                this.condition(body, &at.within(scope))
            })?;
            let kept = self.build.graph.and(present, holds);
            let longer = self.build.append(&result, value)?;
            result = self.build.select(kept, &longer, &result)?;
        }
        self.build.guarded(failure, result)
    }

    /// Apply a function. A local definition is applied without building it.
    fn apply(
        &mut self,
        target: &'m Expr<'p>,
        arguments: &'m [Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let mut values = self.expressions(arguments, at)?;
        let argument = if values.len() == 1 {
            values.remove(0)
        } else {
            let keys = (1..).map(Value::int).take(values.len()).collect();
            self.build.map(keys, values)?
        };
        if let ExprKind::Identifier(name) = &ungroup(target).kind
            && let Some(frame) = find(&at.scope, name)
            && let Binding::Function(bounds, body) = &frame.binding
        {
            return self.apply_definition(&frame, (bounds, body), &argument, at);
        }
        let target = self.expression(target, at)?;
        self.select_key(&target, &argument)
    }

    fn apply_definition(
        &mut self,
        frame: &std::rc::Rc<Frame<'m, 'p>>,
        (bounds, body): (&'m [Bound<'p>], &'m Expr<'p>),
        argument: &Val,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let ([bound], Some(1)) = (bounds, bounds.first().map(width)) else {
            return Err(Decline("application of a function of several arguments"));
        };
        let place = at.within(Some(std::rc::Rc::clone(frame)));
        let inside = self.member_of(argument, &bound.domain, &place)?;
        let fields = Builder::fields(argument);
        let scope = bind_element(&place.scope, &bound.binder, 0, argument, fields.as_deref())?;
        let Some(value) = self.unrolled(body, &place.within(scope))? else {
            return Ok(Val::Fail);
        };
        self.build.only_where(inside, &value)
    }

    /// The part of a function, tuple or record under `key`.
    fn select_key(&mut self, target: &Val, key: &Val) -> Result<Val> {
        if target.is_fail() || key.is_fail() {
            return Ok(Val::Fail);
        }
        let failure = self.build.failure(key);
        let value = if let Some(fields) = Builder::fields(target) {
            if let Val::Const(key) = key {
                self.build.meet(fields.keys.iter().chain([key]))?;
                fields.get(key).cloned().unwrap_or(Val::Fail)
            } else {
                self.select_field(&fields, key)?
            }
        } else if let (Val::Atom(universe, node), Val::Const(key)) = (target, key) {
            let (universe, node) = (std::rc::Rc::clone(universe), *node);
            let native = self.build.native;
            let entries: Vec<_> = universe
                .values
                .iter()
                .map(|value| native.apply(value, key).ok().cloned())
                .collect();
            self.build.lookup(&entries, node)?
        } else {
            let target = self.build.partial(target)?;
            self.build.partial_value(&target, key)?
        };
        self.build.guarded(failure, value)
    }

    fn select_field(&mut self, fields: &super::value::Fields, key: &Val) -> Result<Val> {
        // Without this, the last key would stand for every other value.
        let inside = self
            .build
            .cases(key, MAX_ROWS)
            .is_some_and(|(values, _)| values.iter().all(|value| fields.get(value).is_some()));
        let mut result: Option<Val> = (!inside).then_some(Val::Fail);
        for (other, value) in fields.keys.iter().zip(&fields.values).rev() {
            let matches = self.build.equal(key, &Val::Const(other.clone()))?;
            if self.build.graph.is_false(matches) {
                continue;
            }
            result = Some(match result {
                None => value.clone(),
                Some(rest) => self.build.select(matches, value, &rest)?,
            });
        }
        Ok(result.unwrap_or(Val::Fail))
    }

    fn except(
        &mut self,
        target: &'m Expr<'p>,
        updates: &'m [ExceptUpdate<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let mut value = self.expression(target, at)?;
        for update in updates {
            // TLC evaluates also what an update replaces.
            let failure = self.build.failure(&value);
            let next = self.update(&value, &update.selectors, &update.value, at)?;
            value = self.build.guarded(failure, next)?;
        }
        Ok(value)
    }

    fn update(
        &mut self,
        old: &Val,
        selectors: &'m [ExceptSelector<'p>],
        new: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Some((selector, rest)) = selectors.split_first() else {
            let scope = bind(&at.scope, "@", Binding::Value(old.clone()));
            return self.expression(new, &at.within(scope));
        };
        if old.is_fail() {
            return Ok(Val::Fail);
        }
        let key = match selector {
            ExceptSelector::Field { name, .. } => Val::Const(Value::string(name.text)),
            ExceptSelector::Index { arguments, .. } => {
                let mut values = self.expressions(arguments, at)?;
                if values.len() == 1 {
                    values.remove(0)
                } else {
                    let keys = (1..).map(Value::int).take(values.len()).collect();
                    self.build.map(keys, values)?
                }
            }
        };
        let Some(fields) = Builder::fields(old) else {
            return self.update_partial(old, &key, (rest, new), at);
        };
        let mut values = Vec::with_capacity(fields.keys.len());
        let mut hit = self.build.graph.truth(false);
        for (other, value) in fields.keys.iter().zip(&fields.values) {
            let matches = self.build.equal(&key, &Val::Const(other.clone()))?;
            hit = self.build.graph.or(hit, matches);
            values.push(if self.build.graph.is_false(matches) {
                value.clone()
            } else {
                let value_there = self.update(value, rest, new, at)?;
                self.build.select(matches, &value_there, value)?
            });
        }
        let value = self.build.map(fields.keys.to_vec(), values)?;
        // TLC warns about a key outside the domain. Leave that to the evaluator.
        self.build.only_where(hit, &value)
    }

    fn update_partial(
        &mut self,
        old: &Val,
        key: &Val,
        (rest, new): (&'m [ExceptSelector<'p>], &'m Expr<'p>),
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let old = self.build.partial(old)?;
        let mut values = Vec::with_capacity(old.values.len());
        let mut hit = self.build.graph.truth(false);
        for (position, (other, value)) in old.keys.values.iter().zip(&old.values).enumerate() {
            let matches = self.build.equal(key, &Val::Const(other.clone()))?;
            let present = self.build.present(&old, position);
            let matches = self.build.graph.and(matches, present);
            hit = self.build.graph.or(hit, matches);
            values.push(if self.build.graph.is_false(matches) {
                value.clone()
            } else {
                let value_there = self.update(value, rest, new, at)?;
                self.build.select(matches, &value_there, value)?
            });
        }
        let is_blank = old.is_blank
            && old
                .values
                .iter()
                .zip(&values)
                .all(|(a, b)| same_blank(a, b));
        let value = self.build.build_partial(Partial {
            keys: std::rc::Rc::clone(&old.keys),
            present: old.present,
            values,
            is_sequence: old.is_sequence,
            is_blank,
        })?;
        self.build.only_where(hit, &value)
    }

    fn prefix(
        &mut self,
        operator: Operator<'p>,
        operand: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        match operator.kind {
            OperatorKind::Not => {
                let node = self.condition(operand, at)?;
                Ok(Val::Truth(self.build.graph.not(node)))
            }
            OperatorKind::Domain => {
                let value = self.expression(operand, at)?;
                if value.is_fail() {
                    return Ok(value);
                }
                let failure = self.build.failure(&value);
                let Some(fields) = Builder::fields(&value) else {
                    let domain = self.build.domain(&value)?;
                    return self.build.guarded(failure, domain);
                };
                let keys = Value::set(fields.keys.iter().cloned());
                self.build.guarded(failure, Val::Const(keys))
            }
            OperatorKind::BigUnion => self.union_of(operand, at),
            OperatorKind::Unchanged => {
                let mut next = at.clone();
                next.primed = true;
                let (now, next) = (
                    self.expression(operand, at)?,
                    self.expression(operand, &next)?,
                );
                let same = self.build.equal(&now, &next)?;
                Ok(Val::Truth(self.build.warned(same)))
            }
            _ => Err(Decline("unsupported prefix operator")),
        }
    }

    fn union_of(&mut self, operand: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Val> {
        let Images { parts, failure } = match &ungroup(operand).kind {
            ExprKind::Set(items) => {
                let present = self.build.graph.truth(true);
                let values = self.expressions(items, at)?;
                let parts = values.into_iter().map(|value| (present, value)).collect();
                Images {
                    parts,
                    failure: None,
                }
            }
            ExprKind::SetMap { element, bounds } => self.images(element, bounds, at)?,
            _ => {
                let sets = self.expression(operand, at)?;
                if sets.is_fail() {
                    return Ok(Val::Fail);
                }
                let failure = self.build.failure(&sets);
                let each = self.build.each(&sets)?.into_iter();
                let parts = each.map(|(present, set)| (present, Val::Const(set)));
                let parts = parts.collect();
                Images { parts, failure }
            }
        };
        let union = self.build.union(&parts)?;
        self.build.guarded(failure, union)
    }

    fn junction(
        &mut self,
        kind: OperatorKind,
        items: &'m [JunctionItem<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let operands: Vec<&'m Expr<'p>> = items.iter().map(|item| &item.operand).collect();
        self.sequence(kind == OperatorKind::And, &operands, at)
    }

    /// Conditions evaluated in order until one decides the result.
    fn sequence(
        &mut self,
        every: bool,
        operands: &[&'m Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Some((first, rest)) = operands.split_first() else {
            return Ok(Val::Truth(self.build.graph.truth(every)));
        };
        let first = self.condition(first, at)?;
        if self.build.graph.known(first) == Some(u128::from(!every)) {
            return Ok(Val::Truth(first));
        }
        let rest = self.assuming(first, every, |this| {
            let rest = this.sequence(every, rest, at)?;
            this.build.truth(&rest)
        })?;
        Ok(Val::Truth(if every {
            self.build.graph.and(first, rest)
        } else {
            self.build.graph.or(first, rest)
        }))
    }

    fn branch(
        &mut self,
        condition: &'m Expr<'p>,
        then_branch: &'m Expr<'p>,
        else_branch: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let condition = self.condition(condition, at)?;
        match self.build.graph.known(condition) {
            Some(0) => return self.expression(else_branch, at),
            Some(_) => return self.expression(then_branch, at),
            None if matches!(self.build.graph.op(condition), Op::Fail) => return Ok(Val::Fail),
            None => {}
        }
        let a = self.assuming(condition, true, |this| this.expression(then_branch, at))?;
        let b = self.assuming(condition, false, |this| this.expression(else_branch, at))?;
        self.build.select(condition, &a, &b)
    }

    fn case(
        &mut self,
        arms: &'m [CaseArm<'p>],
        other: Option<&'m Expr<'p>>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Some((arm, rest)) = arms.split_first() else {
            return other.map_or(Ok(Val::Fail), |other| self.expression(other, at));
        };
        let condition = self.condition(&arm.condition, at)?;
        match self.build.graph.known(condition) {
            Some(0) => return self.case(rest, other, at),
            Some(_) => return self.expression(&arm.value, at),
            None => {}
        }
        let a = self.assuming(condition, true, |this| this.expression(&arm.value, at))?;
        let b = self.assuming(condition, false, |this| this.case(rest, other, at))?;
        self.build.select(condition, &a, &b)
    }

    fn binary(
        &mut self,
        left: &'m Expr<'p>,
        operator: Operator<'p>,
        right: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        use OperatorKind::{
            And, Equal, Equivalent, Implies, In, Intersect, NotEqual, NotIn, Or, SetDifference,
            SubsetEqual, Union,
        };
        let node = match operator.kind {
            And => return self.sequence(true, &[left, right], at),
            Or => return self.sequence(false, &[left, right], at),
            Implies => self.implication(left, right, at)?,
            Equivalent => {
                let (a, b) = (self.condition(left, at)?, self.condition(right, at)?);
                self.build.graph.eq(a, b)
            }
            Equal | NotEqual => {
                let (a, b) = (self.expression(left, at)?, self.expression(right, at)?);
                self.build.equal(&a, &b)?
            }
            In | NotIn => {
                let item = self.expression(left, at)?;
                self.member_of(&item, right, at)?
            }
            SubsetEqual => {
                let set = self.expression(left, at)?;
                self.subset_of(&set, right, at)?
            }
            Union | Intersect | SetDifference => {
                let (a, b) = (self.expression(left, at)?, self.expression(right, at)?);
                return self.combine(operator.kind, &a, &b);
            }
            _ => return Err(Decline("unsupported binary operator")),
        };
        Ok(Val::Truth(match operator.kind {
            NotEqual | NotIn => self.build.graph.not(node),
            _ => node,
        }))
    }

    fn implication(
        &mut self,
        left: &'m Expr<'p>,
        right: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Node> {
        let left = self.condition(left, at)?;
        let absent = self.build.graph.not(left);
        if self.build.graph.is_true(absent) {
            return Ok(absent);
        }
        let right = self.assuming(left, true, |this| this.condition(right, at))?;
        Ok(self.build.graph.or(absent, right))
    }

    fn combine(&mut self, operator: OperatorKind, a: &Val, b: &Val) -> Result<Val> {
        if a.is_fail() || b.is_fail() {
            return Ok(Val::Fail);
        }
        let (fails_a, fails_b) = (self.build.failure(a), self.build.failure(b));
        let failure = self.build.either_failure(fails_a, fails_b);
        if operator == OperatorKind::Union {
            self.build.note_empty(a)?;
            self.build.note_empty(b)?;
        } else {
            self.build.note_tests(a, b)?;
        }
        let (universe, a, b) = self.build.aligned(a, b)?;
        let node = match operator {
            OperatorKind::Union => self.build.graph.join(a, b),
            OperatorKind::Intersect => self.build.graph.meet(a, b),
            _ => self.build.graph.without(a, b),
        };
        self.build.guarded(failure, Val::Set(universe, node))
    }

    /// Every combination of elements of `bounds`. Domains are independent.
    pub(super) fn rows(
        &mut self,
        bounds: &'m [Bound<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Joined<'m, 'p>> {
        let mut failure = None;
        let mut origin = Origin::LISTED;
        let mut rows = vec![Row {
            present: self.build.graph.truth(true),
            scope: at.scope.clone(),
            values: Vec::new(),
        }];
        for bound in bounds {
            let domain = self.binder_domain(&bound.domain, at)?;
            if domain.is_fail() {
                return Ok(Joined {
                    rows: Vec::new(),
                    failure: Some(self.build.graph.fail()),
                    origin,
                });
            }
            origin = origin.with(domain.origin());
            let fails = self.build.failure(&domain);
            failure = self.build.either_failure(failure, fails);
            let elements = self.build.each(&domain)?;
            for position in 0..width(bound) {
                self.spend(rows.len().saturating_mul(elements.len()));
                if rows.len().saturating_mul(elements.len()) > MAX_ROWS {
                    return Err(Decline("binder over too many elements"));
                }
                rows = self.extend_rows(&rows, &elements, (&bound.binder, position))?;
            }
        }
        Ok(Joined {
            rows,
            failure,
            origin,
        })
    }

    /// The elements that a binder ranges over. Only there can `SUBSET S` be
    /// built for a set that depends on the state, as nothing else can see that
    /// TLC does not list it.
    fn binder_domain(&mut self, domain: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Val> {
        let inner = match &ungroup(domain).kind {
            ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::PowerSet => {
                operand
            }
            _ => return self.expression(domain, at),
        };
        if let Some(value) = self.closed(domain, at)? {
            return Ok(value);
        }
        let set = self.expression(inner, at)?;
        if set.is_fail() {
            return Ok(Val::Fail);
        }
        let failure = self.build.failure(&set);
        let subsets = self.build.subsets_of(&set)?;
        self.build.guarded(failure, subsets)
    }

    fn extend_rows(
        &mut self,
        rows: &[Row<'m, 'p>],
        elements: &[(Node, Value)],
        (binder, position): (&'m Binder<'p>, usize),
    ) -> Result<Vec<Row<'m, 'p>>> {
        let mut extended = Vec::with_capacity(rows.len() * elements.len());
        for row in rows {
            for (present, element) in elements {
                let present = self.build.graph.and(row.present, *present);
                if self.build.graph.is_false(present) {
                    continue;
                }
                let value = Val::Const(element.clone());
                let fields = Builder::fields(&value);
                let scope = bind_element(&row.scope, binder, position, &value, fields.as_deref())?;
                let mut values = row.values.clone();
                values.push(element.clone());
                extended.push(Row {
                    present,
                    scope,
                    values,
                });
            }
        }
        Ok(extended)
    }

    fn quantifier(
        &mut self,
        every: bool,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Joined { rows, failure, .. } = self.rows(bounds, at)?;
        let mut parts = Vec::with_capacity(rows.len());
        for row in rows {
            let holds = self.assuming(row.present, true, |this| {
                this.condition(body, &at.within(row.scope))
            })?;
            parts.push((row.present, holds));
        }
        let node = self.build.quantify(&parts, every);
        Ok(Val::Truth(self.build.guarded_node(failure, node)))
    }

    fn filter(
        &mut self,
        bounds: &'m [Bound<'p>],
        predicate: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Joined {
            rows,
            failure,
            origin,
        } = self.rows(bounds, at)?;
        let mut parts = Vec::with_capacity(rows.len());
        for mut row in rows {
            let holds = self.assuming(row.present, true, |this| {
                this.condition(predicate, &at.within(row.scope))
            })?;
            let present = self.build.graph.and(row.present, holds);
            let element = row.values.pop().ok_or(Decline("binder"))?;
            parts.push((present, Val::Const(element)));
        }
        let set = if origin.converts() {
            self.build.converts = true;
            self.build.part_of(&parts, origin)?
        } else {
            self.build.collect(&parts)?
        };
        self.build.guarded(failure, set)
    }

    fn image(
        &mut self,
        element: &'m Expr<'p>,
        bounds: &'m [Bound<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Images { parts, failure } = self.images(element, bounds, at)?;
        let set = self.build.collect(&parts)?;
        self.build.guarded(failure, set)
    }

    fn images(
        &mut self,
        element: &'m Expr<'p>,
        bounds: &'m [Bound<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Images> {
        let Joined { rows, failure, .. } = self.rows(bounds, at)?;
        let mut parts = Vec::with_capacity(rows.len());
        for row in rows {
            let value = self.assuming(row.present, true, |this| {
                this.expression(element, &at.within(row.scope))
            })?;
            parts.push((row.present, value));
        }
        Ok(Images { parts, failure })
    }

    fn function(
        &mut self,
        bounds: &'m [Bound<'p>],
        body: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        let Joined { rows, failure, .. } = self.rows(bounds, at)?;
        if rows.len() > MAX_KEYS {
            return Err(Decline("function with a large domain"));
        }
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        let mut presence = Vec::with_capacity(rows.len());
        for mut row in rows {
            presence.push(row.present);
            values.push(self.assuming(row.present, true, |this| {
                this.expression(body, &at.within(row.scope))
            })?);
            keys.push(match (row.values.len(), row.values.pop()) {
                (1, Some(key)) => key,
                (_, Some(last)) => {
                    row.values.push(last);
                    Value::tuple(row.values).map_err(|_| Decline("function key"))?
                }
                (_, None) => return Err(Decline("binder")),
            });
        }
        let graph = &self.build.graph;
        if failure.is_none() && presence.iter().all(|present| graph.is_true(*present)) {
            return self.build.map(keys, values);
        }
        let counts = self.counts_from_one(bounds, at)?;
        self.partial_function(&keys, (presence, values), (failure, counts))
    }

    /// Whether the bounds are `1..n` or the domain of a sequence, which makes a
    /// function over them a sequence.
    fn counts_from_one(&mut self, bounds: &'m [Bound<'p>], at: &Place<'m, 'p>) -> Result<bool> {
        let [bound] = bounds else {
            return Ok(false);
        };
        if let ExprKind::Prefix { operator, operand } = &ungroup(&bound.domain).kind
            && operator.kind == OperatorKind::Domain
        {
            let of = self.expression(operand, at)?;
            return Ok(matches!(of, Val::Part(partial) if partial.is_sequence));
        }
        Ok(match self.interval_start(&bound.domain, at)? {
            Some(Val::Const(low)) => low.as_int() == Some(1),
            _ => false,
        })
    }

    /// A function whose domain depends on the state.
    fn partial_function(
        &mut self,
        keys: &[Value],
        (presence, values): (Vec<Node>, Vec<Val>),
        (failure, counts): (Option<Node>, bool),
    ) -> Result<Val> {
        let universe = self.build.universe(keys.to_vec())?;
        super::value::full_mask(universe.len())?;
        let mut ordered: Vec<Option<Val>> = vec![None; universe.len()];
        let none = self.build.graph.constant(0);
        let mut present = none;
        for ((key, there), value) in keys.iter().zip(presence).zip(values) {
            let at = universe.position(key).ok_or(Decline("function key"))?;
            if ordered[at].replace(value).is_some() {
                return Err(Decline("function with repeated keys"));
            }
            let own = self.build.graph.constant(1 << at);
            let own = self.build.graph.select(there, own, none);
            present = self.build.graph.join(present, own);
        }
        let values = ordered.into_iter().collect::<Option<_>>();
        let is_numbered = numbered(&universe.values);
        let value = self.build.build_partial(Partial {
            keys: universe,
            present,
            values: values.ok_or(Decline("function key"))?,
            is_sequence: counts && is_numbered,
            is_blank: false,
        })?;
        self.build.guarded(failure, value)
    }

    fn choose(
        &mut self,
        binder: &'m Binder<'p>,
        domain: &'m Expr<'p>,
        predicate: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Val> {
        if !self.ordered(domain, &at.scope)? {
            return Err(Decline("choice from a set with its own order"));
        }
        let set = self.expression(domain, at)?;
        if set.is_fail() {
            return Ok(Val::Fail);
        }
        let mut failure = self.build.failure(&set);
        let mut found = Vec::new();
        // Whether an element was found before, and whether one that moves was.
        let mut before = [self.build.graph.truth(false); 2];
        for (present, element) in self.build.each(&set)? {
            if self.build.graph.is_false(present) {
                continue;
            }
            let moves = self.group.is_some_and(|group| !group.fixes(&element));
            let value = Val::Const(element);
            let fields = Builder::fields(&value);
            let scope = bind_element(&at.scope, binder, 0, &value, fields.as_deref())?;
            let holds = self.condition(predicate, &at.within(scope))?;
            let chosen = self.build.graph.and(present, holds);
            let fails = self.build.failure(&Val::Truth(chosen));
            failure = self.build.either_failure(failure, fails);
            if self.group.is_some() {
                // The order of the model values decides, so leave it to TLC's.
                let graph = &mut self.build.graph;
                let other = before[usize::from(!moves)];
                let several = graph.and(chosen, other);
                let (fail, fine) = (graph.fail(), graph.truth(true));
                let uneven = graph.select(several, fail, fine);
                before[0] = graph.or(before[0], chosen);
                if moves {
                    before[1] = graph.or(before[1], chosen);
                }
                let uneven = graph.can_fail(uneven).then_some(uneven);
                failure = self.build.either_failure(failure, uneven);
            }
            found.push((chosen, value));
        }
        let mut result = Val::Fail;
        for (chosen, value) in found.iter().rev() {
            result = self.build.select(*chosen, value, &result)?;
        }
        self.build.guarded(failure, result)
    }
}

/// Values a bound takes from its domain: one for each name, or one tuple.
const fn width(bound: &Bound<'_>) -> usize {
    match &bound.binder {
        Binder::Names(names) => names.len(),
        Binder::Tuple { .. } => 1,
    }
}
