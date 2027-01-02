//! Compiler state, and evaluation of parts that do not depend on the state.

use std::collections::HashMap;
use std::rc::Rc;

use diodor_eval::{Context, ErrorKind, Evaluator, ValueFrame};
use diodor_model::{DeclarationId, Model};
use diodor_syntax::Expr;
use diodor_values::{Kind, ModelPermutation, Native, Value, ValueKey};

use super::graph::{Graph, Node, Op, to_int};
use super::scope::{Binding, Flags, Info, Lazy, Scope, declaration, declared_flags, find};
use super::symmetry::Group;
use super::value::{Bounds, Builder, Fact, Memo, Shape, Val};
use super::{Decline, Result};

/// Compilation steps before a specification is left to the ordinary engine, for
/// one choice of types and for all that are tried.
const STEP_LIMIT: usize = 400_000;
const TOTAL_LIMIT: usize = 3 * STEP_LIMIT;
const NODE_LIMIT: usize = 100_000;
const DEPTH_LIMIT: usize = 400;
/// Calls of an operator inside itself where the state decides whether it ends.
/// States that need more fail, which leaves the search to the ordinary engine.
const MAX_UNROLLED: usize = 32;
const GRAPH_DEPTH: usize = 50_000;
/// Evaluations of one constant expression, one for each case of its names.
const CASE_LIMIT: usize = 512;
const EVALUATION_WORK: usize = 200_000;

/// The successor's variables, where assigned.
pub(super) type Successor = Rc<Vec<Option<Val>>>;

/// Where an expression is evaluated.
#[derive(Clone)]
pub(super) struct Place<'m, 'p> {
    pub(super) scope: Scope<'m, 'p>,
    pub(super) successor: Successor,
    /// Whether variables are read from the successor.
    pub(super) primed: bool,
    /// Whether TLC is still splitting the relation into actions here.
    pub(super) splits: bool,
}

impl<'m, 'p> Place<'m, 'p> {
    pub(super) fn within(&self, scope: Scope<'m, 'p>) -> Self {
        Self {
            scope,
            successor: Rc::clone(&self.successor),
            primed: self.primed,
            splits: self.splits,
        }
    }

    /// The same place inside one action.
    pub(super) fn in_action(&self) -> Self {
        Self {
            splits: false,
            ..self.clone()
        }
    }
}

/// The result of an expression that reads no variables.
enum Evaluated {
    Value(Value),
    /// An error that TLC reports.
    Failed,
    /// A set such as `Nat`, or an operator, that has no concrete value.
    Symbolic,
}

/// An expression and the values of its names.
type Case<'p> = (*const Expr<'p>, Vec<ValueKey>);

pub(super) struct Compiler<'m, 'p, 'n> {
    pub(super) model: &'m Model<'m, 'p, 'm, 'm>,
    pub(super) build: Builder<'n>,
    pub(super) variables: Vec<Val>,
    pub(super) declared: HashMap<DeclarationId, Flags>,
    pub(super) group: Option<&'m Group>,
    /// Whether a part treats symmetric model values differently.
    pub(super) uneven: bool,
    /// Results of expressions for permuted values.
    permuted: HashMap<Case<'p>, Option<ValueKey>>,
    pub(super) infos: HashMap<*const Expr<'p>, Rc<Info<'p>>>,
    evaluator: Evaluator<'n>,
    empty: ValueFrame,
    globals: HashMap<DeclarationId, Memo>,
    last_fact: u32,
    steps: usize,
    /// Steps of the rounds before this one.
    spent: usize,
    depth: usize,
    /// Conditions around the current part that depend on the state.
    undecided: usize,
    /// Bodies being compiled, and the conditions undecided where they began.
    calls: Vec<(*const Expr<'p>, usize)>,
}

impl<'m, 'p, 'n> Compiler<'m, 'p, 'n> {
    pub(super) fn new(
        model: &'m Model<'m, 'p, 'm, 'm>,
        native: Native<'n>,
        group: Option<&'m Group>,
    ) -> Self {
        let declarations = model.executable().program().declarations();
        let declared = declarations
            .iter()
            .map(|declaration| declaration.id)
            .zip(declared_flags(model))
            .collect();
        Self {
            model,
            build: Builder {
                graph: Graph::default(),
                native,
                facts: Vec::new(),
                converts: false,
                mixes: false,
                symmetric: group.is_some(),
                consulted: Vec::new(),
                recording: 0,
                bounds: Bounds {
                    longest: super::partial::MAX_LENGTH,
                    bits: None,
                    guessed: false,
                },
                wrong_kinds: Vec::new(),
            },
            variables: Vec::new(),
            declared,
            group,
            uneven: false,
            permuted: HashMap::new(),
            infos: HashMap::new(),
            evaluator: Evaluator::new(native).with_work_limit(EVALUATION_WORK),
            empty: ValueFrame::new(),
            globals: HashMap::new(),
            last_fact: 0,
            steps: 0,
            spent: 0,
            depth: 0,
            undecided: 0,
            calls: Vec::new(),
        }
    }

    /// Start over with other variables, keeping what does not depend on them.
    pub(super) fn restart(&mut self) {
        self.build.graph = Graph::default();
        self.build.facts.clear();
        // A set that is empty so far can get elements in a later round.
        self.build.mixes = false;
        self.build.bounds.guessed = false;
        self.build.wrong_kinds.clear();
        self.uneven = false;
        self.globals.clear();
        self.variables.clear();
        self.depth = 0;
        self.spent += self.steps;
        self.steps = 0;
    }

    /// Whether evaluating constants printed anything.
    pub(super) fn printed(&mut self) -> bool {
        !self.evaluator.take_effects().is_empty()
    }

    pub(super) const fn enter(&mut self) -> Result<()> {
        self.steps += 1;
        self.depth += 1;
        if self.depth > DEPTH_LIMIT {
            return Err(Decline("deep recursion"));
        }
        self.within_limits()
    }

    /// Keep compilation short, and evaluation within its stack.
    pub(super) const fn within_limits(&self) -> Result<()> {
        let graph = &self.build.graph;
        let long = self.steps > STEP_LIMIT || self.spent + self.steps > TOTAL_LIMIT;
        if long || graph.len() > NODE_LIMIT || graph.deepest() > GRAPH_DEPTH {
            return Err(Decline("specification too large to specialize"));
        }
        Ok(())
    }

    pub(super) const fn leave(&mut self) {
        self.depth -= 1;
    }

    pub(super) const fn spend(&mut self, steps: usize) {
        self.steps = self.steps.saturating_add(steps);
    }

    /// Compile the body of an operator or function. `None` where it has called
    /// itself so often that the states that get there have to fail.
    pub(super) fn unrolled(
        &mut self,
        body: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Option<Val>> {
        let key = std::ptr::from_ref(body);
        // Count the calls that the state decides. Each is under more conditions
        // than the one before it.
        let calls = self.calls.iter().filter(|(called, _)| *called == key);
        let mut calls: Vec<usize> = calls.map(|(_, undecided)| *undecided).collect();
        calls.push(self.undecided);
        calls.dedup();
        if calls.len() > MAX_UNROLLED + 1 {
            return Ok(None);
        }
        self.calls.push((key, self.undecided));
        let value = self.expression(body, at)?;
        self.calls.pop();
        Ok(Some(value))
    }

    /// Compile a part that is reached only where all of `conditions` hold.
    pub(super) fn assuming_all<T>(
        &mut self,
        conditions: &[Node],
        part: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let count = self.build.facts.len();
        for condition in conditions {
            self.learn(*condition, true);
        }
        let result = part(self);
        self.build.facts.truncate(count);
        result
    }

    /// Compile a part that is reached only where `condition` is `holds`.
    pub(super) fn assuming<T>(
        &mut self,
        condition: Node,
        holds: bool,
        part: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let count = self.build.facts.len();
        self.learn(condition, holds);
        let undecided = usize::from(self.build.graph.known(condition).is_none());
        self.undecided += undecided;
        let result = part(self);
        self.undecided -= undecided;
        self.build.facts.truncate(count);
        result
    }

    fn learn(&mut self, condition: Node, holds: bool) {
        let graph = &self.build.graph;
        self.last_fact += 1;
        let id = self.last_fact;
        let fact = |node, low, high| Fact {
            id,
            node,
            low,
            high,
        };
        let found = match *graph.op(condition) {
            Op::Not(inner) => return self.learn(inner, !holds),
            Op::After(_, inner) => return self.learn(inner, holds),
            Op::And(a, b) if holds => {
                self.learn(a, true);
                return self.learn(b, true);
            }
            Op::Or(a, b) if !holds => {
                self.learn(a, false);
                return self.learn(b, false);
            }
            Op::Less(a, b) => match (graph.known(a), graph.known(b), holds) {
                (None, Some(limit), true) => fact(a, i64::MIN, to_int(limit) - 1),
                (None, Some(limit), false) => fact(a, to_int(limit), i64::MAX),
                (Some(limit), None, true) => fact(b, to_int(limit) + 1, i64::MAX),
                (Some(limit), None, false) => fact(b, i64::MIN, to_int(limit)),
                _ => return,
            },
            Op::Eq(a, b) if holds => match graph.known(b).and_then(|word| u64::try_from(word).ok())
            {
                Some(word) => fact(a, word.cast_signed(), word.cast_signed()),
                None => return,
            },
            _ => return,
        };
        let shifted = match *graph.op(found.node) {
            Op::Offset(base, by) => Fact {
                id,
                node: base,
                low: found.low.saturating_sub(by),
                high: found.high.saturating_sub(by),
            },
            _ => found,
        };
        self.build.facts.push(shifted);
    }

    pub(super) fn cached_global(&mut self, id: DeclarationId) -> Option<Val> {
        self.build.recall(self.globals.get(&id)?)
    }

    pub(super) fn cache_global(&mut self, id: DeclarationId, memo: Memo) {
        self.globals.insert(id, memo);
    }

    /// Compile an expression whose value can be reused.
    pub(super) fn recorded(
        &mut self,
        expr: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<(Val, Memo)> {
        let start = self.build.consulted.len();
        self.build.recording += 1;
        let value = self.expression(expr, at)?;
        let memo = self.build.recorded(&value, start);
        Ok((value, memo))
    }

    /// The value of a definition or argument, computed when first read.
    pub(super) fn force(&mut self, lazy: &Lazy<'m, 'p>, at: &Place<'m, 'p>) -> Result<Val> {
        let place = at.within(lazy.scope.clone());
        if at.primed || self.lazy_flags(lazy).has(Flags::PRIMED) {
            return self.expression(lazy.expr, &place);
        }
        if let Some(memo) = lazy.memo.borrow().as_ref()
            && let Some(value) = self.build.recall(memo)
        {
            return Ok(value);
        }
        let (value, memo) = self.recorded(lazy.expr, &place)?;
        *lazy.memo.borrow_mut() = Some(memo);
        Ok(value)
    }

    /// Evaluate a part that reads no variables with the ordinary evaluator,
    /// once for each combination of values that its names can have.
    pub(super) fn closed(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Option<Val>> {
        let info = self.info(expr);
        if info.flags.has(Flags::STATE) {
            return Ok(None);
        }
        let (mut names, mut parts, mut count) = (Vec::new(), Vec::new(), 1_usize);
        for name in &info.names {
            let Some(frame) = find(&at.scope, name) else {
                continue;
            };
            let value = match &frame.binding {
                Binding::Value(value) => value.clone(),
                Binding::Lazy(lazy) => {
                    let value = self.force(lazy, at)?;
                    // Choosing from a set such as `SUBSET S` follows its own order,
                    // which the evaluated set no longer has.
                    if info.flags.has(Flags::CHOOSE)
                        && !matches!(value.shape(), Shape::Truth | Shape::Int)
                        && self.lazy_flags(lazy).has(Flags::UNORDERED)
                        && !self.ordered(lazy.expr, &lazy.scope)?
                    {
                        return Ok(None);
                    }
                    value
                }
                _ => return Ok(None),
            };
            // The elements that are left do not tell what TLC converts an item to.
            if value.holds_computed_converting() {
                return Ok(None);
            }
            let Some(cases) = self.build.cases(&value, CASE_LIMIT) else {
                return Ok(None);
            };
            count = count.saturating_mul(cases.0.len());
            if count > CASE_LIMIT {
                return Ok(None);
            }
            names.push(*name);
            parts.push(cases);
        }
        let Some((rows, index)) = self.build.product(&parts, CASE_LIMIT) else {
            return Ok(None);
        };
        let mut results = Vec::with_capacity(rows.len());
        for row in &rows {
            match self.evaluate(expr, &names, row)? {
                Evaluated::Value(value) => results.push(Some(value)),
                Evaluated::Failed => results.push(None),
                Evaluated::Symbolic => return Ok(None),
            }
        }
        self.check_results(expr, &names, (&rows, &results))?;
        self.build.meet(results.iter().flatten())?;
        self.build.lookup(&results, index).map(Some)
    }

    /// Decline results that do not tell all that TLC goes by, and note where a
    /// symmetric specification is uneven.
    fn check_results(
        &mut self,
        expr: &'m Expr<'p>,
        names: &[&'p str],
        (rows, results): (&[Vec<Value>], &[Option<Value>]),
    ) -> Result<()> {
        // TLC converts an item that it tests against some sets. Two that are
        // equal can differ in that, and a value only tells what it equals. So
        // such a set is used whole, and not chosen from several.
        let is_plain = |value: &Value| {
            let is_whole = value.kind() == Kind::Set && !value.has_converting_element();
            !value.holds_converting() || (results.len() == 1 && is_whole)
        };
        if !results.iter().flatten().all(is_plain) {
            return Err(Decline("value with a set that TLC does not list"));
        }
        if let Some(group) = self.group
            && !self.uneven
        {
            for (row, result) in rows.iter().zip(results) {
                for permutation in group.generators() {
                    self.uneven |=
                        !self.respects((expr, names), row, result.as_ref(), permutation)?;
                }
            }
        }
        Ok(())
    }

    /// Whether permuting the values of the names permutes the result, which can
    /// be an error. TLC goes through model values in an order of its own, so an
    /// expression that makes a choice or stops early can tell them apart.
    fn respects(
        &mut self,
        (expr, names): (&'m Expr<'p>, &[&'p str]),
        row: &[Value],
        result: Option<&Value>,
        permutation: &ModelPermutation,
    ) -> Result<bool> {
        let Some(group) = self.group else {
            return Ok(true);
        };
        if row.iter().chain(result).all(|value| group.fixes(value)) {
            return Ok(true);
        }
        let native = self.build.native;
        let image = |value: &Value| group.image(permutation, native, value);
        let row = row.iter().map(image).collect::<Result<Vec<_>>>()?;
        let expected = result.map(image).transpose()?.map(|value| value.key());
        let keys = row.iter().map(Value::key).collect();
        let key = (std::ptr::from_ref(expr), keys);
        if let Some(known) = self.permuted.get(&key) {
            return Ok(*known == expected);
        }
        let result = match self.evaluate(expr, names, &row)? {
            // Another way to hold the set would look the same here.
            Evaluated::Value(value) if value.holds_converting() && !names.is_empty() => {
                return Ok(false);
            }
            Evaluated::Value(value) => Some(value.key()),
            Evaluated::Failed => None,
            Evaluated::Symbolic => return Ok(false),
        };
        let same = result == expected;
        self.permuted.insert(key, result);
        Ok(same)
    }

    fn evaluate(
        &mut self,
        expr: &'m Expr<'p>,
        names: &[&'p str],
        values: &[Value],
    ) -> Result<Evaluated> {
        self.spend(20);
        let bindings: Vec<_> = names.iter().copied().zip(values.iter().cloned()).collect();
        let context = Context::new(self.model.environment(), &self.empty);
        match self
            .evaluator
            .evaluate_with_bindings(expr, context, &bindings)
        {
            Ok(value) if value.holds_converted() => Err(Decline(
                "value with a filter over a set that TLC does not list",
            )),
            Ok(value) => Ok(Evaluated::Value(value)),
            Err(error) => match error.kind {
                ErrorKind::NonEnumerable(_)
                | ErrorKind::SymbolicValue(_)
                | ErrorKind::ExpectedOperator
                | ErrorKind::UnknownName(_) => Ok(Evaluated::Symbolic),
                ErrorKind::Unsupported(_)
                | ErrorKind::UnsupportedOperator(_)
                | ErrorKind::DepthLimit
                | ErrorKind::WorkLimit
                | ErrorKind::DeadlineExceeded => Err(Decline("constant the evaluator rejects")),
                _ => Ok(Evaluated::Failed),
            },
        }
    }

    /// The name of a standard operator or set.
    pub(super) fn standard_name(&self, name: &str) -> Option<&'m str> {
        let id = declaration(self.model, name)?;
        let executable = self.model.executable();
        if executable.body(id).is_some() {
            return None;
        }
        executable.program().declaration(id).name
    }
}
