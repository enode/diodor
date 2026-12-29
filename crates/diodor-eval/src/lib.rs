//! Evaluates parsed TLA+ expressions against immutable value frames.
//!
//! Supply a [Context] with the current state and, for action predicates,
//! [`Context::with_next`]. Module and configuration readers provide constant
//! values, operator closures and standard-module imports in an [Environment].
//! The evaluator checks predicates on concrete states or pairs.
//!
//! Pass `Native::interned` with the model's TLC text ranks for comparisons,
//! enumeration, and formatting that depend on those ranks. `Native::utf16`
//! explicitly selects lexical text order.
//!
//! ```
//! use diodor_eval::{Context, Environment, Evaluator, StandardModule, ValueFrame};
//! use diodor_syntax::parse_expression;
//! use diodor_values::{Native, Value};
//!
//! let next_predicate = parse_expression("x' = x + 1")?;
//! let environment = Environment::default()
//!     .with_standard(StandardModule::Integers)
//!     .with_variables(["x"]);
//! let current = ValueFrame::from([("x".into(), Value::int(7))]);
//! let next = ValueFrame::from([("x".into(), Value::int(8))]);
//! let pair = Context::new(&environment, &current).with_next(&next);
//! assert!(Evaluator::new(Native::utf16()).predicate(&next_predicate, pair)?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod builtins;
mod compounds;
mod environment;
mod error;
mod frame;
mod operators;
pub mod relation;
mod scope;
mod sets;
pub mod vm;
mod worker_caches;

use std::sync::OnceLock;
use std::time::Instant;

use diodor_syntax::{
    ActionKind, Bound, Expr, ExprKind, LocalDefinition, Name, Operator, OperatorKind,
    QuantifierBindings, QuantifierKind, RecordField, Span,
};
use diodor_values::{FastHashMap, Kind, Native, Value, ValueError, parse_integer_literal};

pub use builtins::StandardModule;
pub use environment::Scope as LexicalScope;
pub use environment::{Argument, Context, Environment, OperatorClosure, Parameter, SymbolicSet};
pub use error::{ErrorKind, EvalError};
pub use frame::{FrameIter, ValueFrame};
pub use relation::AngleWitness;
pub use scope::ScopedExpression;
pub use sets::Bounded;
pub use worker_caches::clear_worker_caches;

use builtins::Builtin;
use compounds::Deferred;
use environment::{Binding, BindingId, Datum, Scope, Target};
use error::{At as _, Result};
use operators::{CallArgs, EvalLookup, Lookup};

// Keep this low enough for unoptimized frames on 2 MiB worker stacks in debug
// builds while allowing deep recursive LET/operator chains (e.g. Sailfish) in release.
#[cfg(debug_assertions)]
const MAX_DEPTH: usize = 96;
#[cfg(not(debug_assertions))]
const MAX_DEPTH: usize = 256;
#[cfg(debug_assertions)]
const DEFAULT_WORK: usize = 1_000_000;
#[cfg(not(debug_assertions))]
const DEFAULT_WORK: usize = 10_000_000;
const WORK_CHECK_INTERVAL: usize = 256;

/// Frames retained when a model binder extracts a predicate from an operator.
#[derive(Debug)]
pub enum LexicalFrame<'ast, 'src> {
    /// Enter the definitions of an enclosing `LET`.
    Let(&'ast [LocalDefinition<'src>]),
    /// Enter an operator application with lazy arguments.
    Apply {
        /// Operator resolved at the call site.
        closure: OperatorClosure<'ast, 'src>,
        /// Unevaluated arguments in formal parameter order.
        arguments: &'ast [Expr<'src>],
    },
}

/// Runtime TLC statistics exposed to `TLCGet(...)` (e.g. in `POSTCONDITION`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TlcStats {
    /// Total generated states.
    pub generated: i32,
    /// Distinct states found.
    pub distinct: i32,
    /// Search depth / diameter (`TLCGet("level")`).
    pub level: i32,
    /// Remaining states on the queue.
    pub queue: i32,
}

/// Interpreter settings and the ordered output effects of completed work.
/// Output already produced by an expression remains available if it fails.
#[derive(Debug)]
pub struct Evaluator<'order> {
    native: Native<'order>,
    work_limit: usize,
    deadline: Option<Instant>,
    effects: Vec<String>,
    startup: Option<Startup>,
    tlc_stats: Option<TlcStats>,
    state_op_cache: StateOpCache,
    primed_state_op_cache: StateOpCache,
    /// Global function slots whose full value is being computed for the cache.
    materializing: Vec<usize>,
    state_call_cache: StateCallCache,
    in_pure_call: bool,
}

const INLINE_STATE_OP_CAP: usize = 8;

/// Lightweight per-state cache for pure 0-arity state-level global operators.
/// Stores up to 8 entries inline on the stack (zero heap allocs, zero hashing)
/// and spills to a `Vec` only if a state evaluates more than 8 distinct pure
/// 0-arity state operators.
#[derive(Debug)]
struct StateOpCache {
    slots: [usize; INLINE_STATE_OP_CAP],
    vals: [Option<(Value, usize)>; INLINE_STATE_OP_CAP],
    len: usize,
    overflow: Vec<(usize, Value, usize)>,
}

impl StateOpCache {
    const fn new() -> Self {
        Self {
            slots: [0; INLINE_STATE_OP_CAP],
            vals: [const { None }; INLINE_STATE_OP_CAP],
            len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn get(&self, slot: usize) -> Option<(&Value, usize)> {
        for i in 0..self.len {
            if self.slots[i] == slot {
                return self.vals[i].as_ref().map(|(v, c)| (v, *c));
            }
        }
        self.overflow
            .iter()
            .find(|(s, _, _)| *s == slot)
            .map(|(_, v, c)| (v, *c))
    }

    #[inline]
    fn insert(&mut self, slot: usize, value: Value, cost: usize) {
        for i in 0..self.len {
            if self.slots[i] == slot {
                self.vals[i] = Some((value, cost));
                return;
            }
        }
        if self.len < INLINE_STATE_OP_CAP {
            let idx = self.len;
            self.slots[idx] = slot;
            self.vals[idx] = Some((value, cost));
            self.len = idx + 1;
        } else if let Some(entry) = self.overflow.iter_mut().find(|(s, _, _)| *s == slot) {
            entry.1 = value;
            entry.2 = cost;
        } else {
            self.overflow.push((slot, value, cost));
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        for cell in &mut self.vals[..self.len] {
            *cell = None;
        }
        self.len = 0;
        self.overflow.clear();
    }
}

const MAX_STATE_CALL_ENTRIES: usize = 64;

#[derive(Debug)]
struct StateCallEntry {
    slot: usize,
    key_hash: u64,
    arity: u8,
    args: [Value; 3],
    value: Value,
    cost: usize,
}

/// Bounded per-state cache for pure 1..=3 value-arg state-dependent global operators.
#[derive(Debug)]
struct StateCallCache(Vec<StateCallEntry>);

impl StateCallCache {
    const fn new() -> Self {
        Self(Vec::new())
    }

    #[inline]
    fn get(&self, slot: usize, key_hash: u64, args: &[Value]) -> Option<(&Value, usize)> {
        let Ok(arity) = u8::try_from(args.len()) else {
            return None;
        };
        for entry in &self.0 {
            if entry.slot == slot
                && entry.key_hash == key_hash
                && entry.arity == arity
                && relation::direct_cache::pure_call_args_match(&entry.args[..args.len()], args)
            {
                return Some((&entry.value, entry.cost));
            }
        }
        None
    }

    fn insert(&mut self, slot: usize, key_hash: u64, args: &[Value], value: Value, cost: usize) {
        let Ok(arity) = u8::try_from(args.len()) else {
            return;
        };
        for entry in &mut self.0 {
            if entry.slot == slot
                && entry.key_hash == key_hash
                && entry.arity == arity
                && relation::direct_cache::pure_call_args_match(&entry.args[..args.len()], args)
            {
                entry.value = value;
                entry.cost = cost;
                return;
            }
        }
        let mut stored = [Value::bool(false), Value::bool(false), Value::bool(false)];
        for (dst, src) in stored.iter_mut().zip(args.iter()) {
            *dst = src.clone();
        }
        let entry = StateCallEntry {
            slot,
            key_hash,
            arity,
            args: stored,
            value,
            cost,
        };
        if self.0.len() < MAX_STATE_CALL_ENTRIES {
            self.0.push(entry);
        } else {
            let cap = u64::try_from(MAX_STATE_CALL_ENTRIES).unwrap_or(1);
            let idx = usize::try_from(key_hash % cap).unwrap_or(0);
            self.0[idx] = entry;
        }
    }

    #[inline]
    fn clear(&mut self) {
        if !self.0.is_empty() {
            self.0.clear();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Startup {
    Effects,
    Tokens,
}

impl<'order> Evaluator<'order> {
    /// Create an evaluator with the supplied native ordering and default work limit.
    #[must_use]
    pub const fn new(native: Native<'order>) -> Self {
        Self {
            native,
            work_limit: DEFAULT_WORK,
            deadline: None,
            effects: Vec::new(),
            startup: None,
            tlc_stats: None,
            state_op_cache: StateOpCache::new(),
            primed_state_op_cache: StateOpCache::new(),
            materializing: Vec::new(),
            state_call_cache: StateCallCache::new(),
            in_pure_call: false,
        }
    }

    /// Supply runtime TLC search statistics for `TLCGet(...)`.
    #[must_use]
    pub const fn with_tlc_stats(mut self, stats: TlcStats) -> Self {
        self.tlc_stats = Some(stats);
        self
    }

    /// The comparison and enumeration order used by this evaluator.
    #[must_use]
    pub const fn native(&self) -> Native<'order> {
        self.native
    }

    /// Sets the work allowance per evaluation or call. The stack guard is
    /// independent of this limit.
    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: usize) -> Self {
        self.work_limit = work_limit;
        self
    }

    /// Borrow the output emitted so far in evaluation order.
    #[must_use]
    pub fn effects(&self) -> &[String] {
        &self.effects
    }

    /// Drain the output emitted so far in evaluation order.
    pub fn take_effects(&mut self) -> Vec<String> {
        std::mem::take(&mut self.effects)
    }

    /// Evaluate an expression and realize its result as a concrete value.
    ///
    /// # Errors
    ///
    /// Returns the failing span and error kind for unresolved names, invalid
    /// operations, unsupported or non-concrete results, or exhausted limits.
    pub fn evaluate<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<Value> {
        self.run(context).finite(expression, View::default())
    }

    /// Evaluate a finite expression with additional lexical value bindings.
    ///
    /// # Errors
    ///
    /// Returns the failing span and error kind if evaluation fails or exceeds
    /// limits.
    pub fn evaluate_with_bindings<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
        bindings: &[(&'src str, Value)],
    ) -> Result<Value> {
        if bindings.is_empty() {
            return self.run(context).finite(expression, View::default());
        }
        let scope = Scope::default().extend(
            bindings
                .iter()
                .map(|(name, value)| (*name, Binding::Value(value.clone()))),
        );
        self.run(context)
            .finite(expression, View::default().in_scope(&scope))
    }

    /// Deeply normalize a finite result at the point TLC installs or observes it.
    ///
    /// # Errors
    ///
    /// Returns native value errors and reports unsupported normalization or
    /// normalization limits at the supplied expression span.
    pub fn normalize_value(&self, value: &Value, span: Span) -> Result<Value> {
        use diodor_values::SymmetryError;
        self.native.deep_normalize(value).map_err(|error| {
            let kind = match error {
                SymmetryError::Value(error) => ErrorKind::Value(error),
                SymmetryError::NestingLimit => ErrorKind::DepthLimit,
                SymmetryError::WorkLimit => ErrorKind::WorkLimit,
                _ => ErrorKind::Unsupported("native deep normalization"),
            };
            EvalError::new(span, kind)
        })
    }

    /// Evaluate a startup definition whose effects or token allocations are
    /// observable. Only eagerly evaluated scalar results can be retained here.
    ///
    /// # Errors
    ///
    /// Returns an evaluation error or rejects a result whose native forcing
    /// order has not been established.
    pub fn evaluate_startup<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<Value> {
        let value = self.evaluate_in_startup(Startup::Effects, expression, context)?;
        if matches!(
            value.kind(),
            Kind::Bool | Kind::Int | Kind::String | Kind::Model
        ) {
            Ok(value)
        } else {
            Err(EvalError::new(
                expression.span,
                ErrorKind::Unsupported(
                    "compound startup value may require worker-local normalization",
                ),
            ))
        }
    }

    /// Evaluate a pure startup expression that may intern new strings.
    ///
    /// # Errors
    ///
    /// Returns an evaluation error or rejects a computation whose native
    /// forcing order has not been established.
    pub fn evaluate_startup_tokens<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<Value> {
        self.evaluate_in_startup(Startup::Tokens, expression, context)
    }

    fn evaluate_in_startup<'ast, 'src>(
        &mut self,
        mode: Startup,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<Value> {
        self.startup = Some(mode);
        let result = self.evaluate(expression, context);
        self.startup = None;
        result
    }

    /// Evaluate an expression as a Boolean on the supplied state or state pair.
    ///
    /// # Errors
    ///
    /// Returns an evaluation error if the expression fails, does not produce a
    /// Boolean, or exceeds an evaluation limit.
    pub fn predicate<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<bool> {
        let mut run = self.run(context);
        run.cache_policy = CachePolicy::LocalsAndActuals;
        run.boolean(expression, View::default())
    }

    /// Test a factored predicate with its original LET and lazy call frames.
    ///
    /// # Errors
    ///
    /// Returns an error if a saved application cannot bind its arguments, or if
    /// the resulting predicate fails to evaluate to a Boolean within the limits.
    pub fn predicate_scoped<'ast, 'src>(
        &mut self,
        expression: &'ast Expr<'src>,
        context: Context<'_, 'ast, 'src>,
        frames: impl IntoIterator<Item = LexicalFrame<'ast, 'src>>,
    ) -> Result<bool> {
        let mut run = self.run(context);
        run.cache_policy = CachePolicy::LocalsAndActuals;
        let mut scope = Scope::default();
        for frame in frames {
            scope = match frame {
                LexicalFrame::Let(definitions) => scope.with_definitions(definitions),
                LexicalFrame::Apply { closure, arguments } => {
                    run.capture_application(&scope, &closure, arguments, expression.span)?
                }
            };
        }
        run.boolean(expression, View::default().in_scope(&scope))
    }

    /// Invokes a resolved definition using concrete values or operator
    /// closures supplied by the caller. AST calls additionally support lazy
    /// value arguments and in-language references to named operators.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid arguments, evaluation failure, or a result
    /// that cannot be realized within the evaluation limits.
    pub fn call<'ast, 'src>(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        arguments: &[Argument<'ast, 'src>],
        context: Context<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        let mut run = self.run(context);
        let value = run.call(closure, arguments, span)?;
        run.force(value, span, 0)
    }

    /// Evaluates a single finite binder supplied by a relation compiler.
    /// `body` accepts one value argument bound to each visited element.
    /// CHOOSE uses normalized enumeration, and the other operations use
    /// binding order.
    ///
    /// # Errors
    ///
    /// Returns an error if the domain cannot be traversed, the body fails, no
    /// member satisfies a choice, or evaluation exceeds its limits.
    pub fn bounded<'ast, 'src>(
        &mut self,
        operation: Bounded,
        domain: &'ast Expr<'src>,
        body: &OperatorClosure<'ast, 'src>,
        context: Context<'_, 'ast, 'src>,
        span: Span,
    ) -> Result<Value> {
        self.run(context).bounded(operation, domain, body, span)
    }

    fn run<'frame, 'ast, 'src>(
        &mut self,
        context: Context<'frame, 'ast, 'src>,
    ) -> Run<'_, 'order, 'frame, 'ast, 'src> {
        self.state_op_cache.clear();
        self.primed_state_op_cache.clear();
        self.state_call_cache.clear();
        self.in_pure_call = false;
        let remaining = self.work_limit;
        Run {
            evaluator: self,
            context,
            remaining,
            relation_context: false,
            cache_policy: if context.next.is_some() {
                CachePolicy::LocalsAndActuals
            } else {
                CachePolicy::Locals
            },
            values: BindingCacheSlot::Owned(None),
        }
    }

    fn check_deadline(&self, span: Span) -> Result<()> {
        if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return Err(EvalError::new(span, ErrorKind::DeadlineExceeded));
        }
        Ok(())
    }

    fn charge(&self, remaining: &mut usize, amount: usize, span: Span) -> Result<()> {
        let next = remaining
            .checked_sub(amount)
            .ok_or_else(|| EvalError::new(span, ErrorKind::WorkLimit))?;
        // Share the countdown between constructive and scalar evaluation.
        // Check once per block of work, including charges that skip blocks.
        if self.deadline.is_some() && next / WORK_CHECK_INTERVAL != *remaining / WORK_CHECK_INTERVAL
        {
            self.check_deadline(span)?;
        }
        *remaining = next;
        Ok(())
    }
}

struct Run<'eval, 'order, 'frame, 'ast, 'src> {
    evaluator: &'eval mut Evaluator<'order>,
    context: Context<'frame, 'ast, 'src>,
    remaining: usize,
    relation_context: bool,
    cache_policy: CachePolicy,
    values: BindingCacheSlot<'eval, 'ast, 'src>,
}

enum BindingCacheSlot<'cache, 'ast, 'src> {
    Owned(Option<Box<BindingCache<'ast, 'src>>>),
    Borrowed(&'cache mut BindingCache<'ast, 'src>),
}

impl<'ast, 'src> BindingCacheSlot<'_, 'ast, 'src> {
    #[inline]
    fn as_mut(&mut self) -> &mut BindingCache<'ast, 'src> {
        match self {
            Self::Owned(cache) => cache.get_or_insert_with(Box::default),
            Self::Borrowed(cache) => cache,
        }
    }

    #[inline]
    fn get(&self, id: &BindingId) -> Option<&Datum<'ast, 'src>> {
        match self {
            Self::Owned(cache) => cache.as_deref().and_then(|c| c.get(id)),
            Self::Borrowed(cache) => cache.get(id),
        }
    }

    #[inline]
    fn insert(&mut self, id: BindingId, value: Datum<'ast, 'src>) {
        self.as_mut().insert(id, value);
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Owned(Some(cache)) => cache.clear(),
            Self::Owned(None) => {}
            Self::Borrowed(cache) => cache.clear(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CachePolicy {
    Disabled,
    Locals,
    LocalsAndActuals,
}

enum PureCallArgs<'ast, 'src> {
    All([Value; 3]),
    Partial {
        evaluated: [Value; 3],
        len: usize,
        current: Option<Datum<'ast, 'src>>,
    },
}

const INLINE_BINDING_CAP: usize = 12;

/// Small-buffer cache for lazy `LET` and actual-parameter bindings within one
/// evaluation. Keeps up to 12 bindings inline on the stack (contiguous `u64`
/// key scan, zero heap allocations) and spills to a hash map only above that.
struct BindingCache<'ast, 'src> {
    ids: [BindingId; INLINE_BINDING_CAP],
    vals: [Option<Datum<'ast, 'src>>; INLINE_BINDING_CAP],
    len: usize,
    overflow: Option<Box<FastHashMap<BindingId, Datum<'ast, 'src>>>>,
}

impl Default for BindingCache<'_, '_> {
    fn default() -> Self {
        Self {
            ids: [BindingId(0, 0); INLINE_BINDING_CAP],
            vals: std::array::from_fn(|_| None),
            len: 0,
            overflow: None,
        }
    }
}

impl<'ast, 'src> BindingCache<'ast, 'src> {
    #[inline]
    fn get(&self, id: &BindingId) -> Option<&Datum<'ast, 'src>> {
        let target = *id;
        for (i, &existing) in self.ids[..self.len].iter().enumerate() {
            if existing == target {
                return self.vals[i].as_ref();
            }
        }
        self.overflow.as_deref().and_then(|map| map.get(id))
    }

    #[inline]
    fn insert(&mut self, id: BindingId, value: Datum<'ast, 'src>) {
        for (i, &existing) in self.ids[..self.len].iter().enumerate() {
            if existing == id {
                self.vals[i] = Some(value);
                return;
            }
        }
        if self.len < INLINE_BINDING_CAP {
            let idx = self.len;
            self.ids[idx] = id;
            self.vals[idx] = Some(value);
            self.len = idx + 1;
        } else {
            self.overflow
                .get_or_insert_with(|| Box::new(FastHashMap::default()))
                .insert(id, value);
        }
    }

    #[inline]
    fn clear(&mut self) {
        for slot in &mut self.vals[..self.len] {
            *slot = None;
        }
        self.len = 0;
        if let Some(map) = &mut self.overflow {
            map.clear();
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct InlineBinding<'scope, 'ast, 'src> {
    pub(crate) name: &'src str,
    pub(crate) value: &'scope Value,
    pub(crate) let_expr: Option<&'ast Expr<'src>>,
    pub(crate) prev: Option<&'scope Self>,
}

impl<'scope, 'src> InlineBinding<'scope, '_, 'src> {
    pub(crate) const fn value(
        name: &'src str,
        value: &'scope Value,
        prev: Option<&'scope Self>,
    ) -> Self {
        Self {
            name,
            value,
            let_expr: None,
            prev,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct View<'scope, 'ast, 'src> {
    scope: Option<&'scope Scope<'ast, 'src>>,
    inline: Option<&'scope InlineBinding<'scope, 'ast, 'src>>,
    primed: bool,
    depth: usize,
}

impl<'scope, 'ast, 'src> View<'scope, 'ast, 'src> {
    const fn in_scope<'s>(self, scope: &'s Scope<'ast, 'src>) -> View<'s, 'ast, 'src> {
        View {
            scope: Some(scope),
            inline: None,
            primed: self.primed,
            depth: self.depth,
        }
    }

    const fn with_inline_node<'s>(
        self,
        scope: &'s Scope<'ast, 'src>,
        node: &'s InlineBinding<'s, 'ast, 'src>,
    ) -> View<'s, 'ast, 'src> {
        View {
            scope: Some(scope),
            inline: Some(node),
            primed: self.primed,
            depth: self.depth,
        }
    }

    const fn push_inline<'s>(self, node: &'s InlineBinding<'s, 'ast, 'src>) -> View<'s, 'ast, 'src>
    where
        'scope: 's,
    {
        View {
            scope: self.scope,
            inline: Some(node),
            primed: self.primed,
            depth: self.depth,
        }
    }

    #[inline]
    fn lookup_inline(self, name: &str) -> Option<&'scope Value> {
        let mut cur = self.inline;
        while let Some(node) = cur {
            if node.name == name {
                return (!self.primed || node.let_expr.is_none()).then_some(node.value);
            }
            cur = node.prev;
        }
        None
    }

    #[inline]
    fn lookup_primed_let(
        self,
        name: &str,
    ) -> Option<(
        &'ast Expr<'src>,
        Option<&'scope InlineBinding<'scope, 'ast, 'src>>,
    )> {
        if !self.primed {
            return None;
        }
        let mut cur = self.inline;
        while let Some(node) = cur {
            if node.name == name {
                return node.let_expr.map(|expr| (expr, node.prev));
            }
            cur = node.prev;
        }
        None
    }

    #[inline]
    fn has_local(self, name: &str) -> bool {
        let mut cur = self.inline;
        while let Some(node) = cur {
            if node.name == name {
                return true;
            }
            cur = node.prev;
        }
        self.scope.and_then(|scope| scope.lookup(name)).is_some()
    }

    fn materialize_scope(self) -> Scope<'ast, 'src> {
        let base = self.scope.cloned().unwrap_or_default();
        let Some(head) = self.inline else {
            return base;
        };
        if head.prev.is_none() {
            return base.extend_one(head.name, Binding::Value(head.value.clone()));
        }
        let mut chain = Vec::new();
        let mut cur = Some(head);
        while let Some(node) = cur {
            chain.push((node.name, node.value));
            cur = node.prev;
        }
        let mut scope = base;
        for (name, val) in chain.into_iter().rev() {
            scope = scope.extend_one(name, Binding::Value(val.clone()));
        }
        scope
    }
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    fn spend(&mut self, amount: usize, span: Span) -> Result<()> {
        self.evaluator.charge(&mut self.remaining, amount, span)
    }

    fn eval(
        &mut self,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let value = self.eval_node(expr, view)?;
        if self.evaluator.startup.is_some() && matches!(value, Datum::Deferred(_)) {
            return Err(Self::deferred_startup(expr.span));
        }
        Ok(value)
    }

    fn deferred_startup(span: Span) -> EvalError {
        EvalError::new(
            span,
            ErrorKind::Unsupported("deferred startup computation may change effect or token order"),
        )
    }

    fn enter_expression(&mut self, span: Span, view: &mut View<'_, 'ast, 'src>) -> Result<()> {
        if view.depth >= MAX_DEPTH {
            return Err(EvalError::new(span, ErrorKind::DepthLimit));
        }
        view.depth += 1;
        self.spend(1, span)
    }

    fn eval_node(
        &mut self,
        expr: &'ast Expr<'src>,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        self.enter_expression(expr.span, &mut view)?;

        let value = match &expr.kind {
            ExprKind::StateRead { name, slot } => {
                return self.state_read(name, *slot, expr.span, view);
            }
            ExprKind::GlobalRead { name, slot } => {
                return self.global_call(name, *slot, CallArgs::Slice(&[]), expr.span, view);
            }
            ExprKind::Identifier(name) => {
                return self.name(name, CallArgs::Slice(&[]), expr.span, view);
            }
            ExprKind::Call { name, arguments } => {
                return self.eval_named_call(name.text, arguments, expr.span, view);
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => {
                return self.global_call(
                    name.text,
                    *slot,
                    CallArgs::Slice(arguments),
                    expr.span,
                    view,
                );
            }
            ExprKind::Boolean(value) => Value::bool(*value),
            ExprKind::Int(value) => Value::int(*value),
            ExprKind::Integer(token) => Value::int(parse_integer_literal(token).at(expr.span)?),
            ExprKind::Decimal(_) => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("decimal literal"),
                ));
            }
            ExprKind::String(value) => Value::string(value),
            ExprKind::ConstSlot { slot, cost } => {
                return self.eval_const_slot(*slot, *cost, expr.span);
            }
            ExprKind::Group(inner) => return self.eval(inner, view),
            ExprKind::Prefix { operator, operand } => {
                return self.eval_prefix(*operator, operand, view);
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } => {
                return self.eval_binary(*operator, left, right, view);
            }
            ExprKind::Postfix { operator, operand } => {
                return self.eval_postfix(*operator, operand, view);
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                let branch = if self.boolean(condition, view)? {
                    then_branch
                } else {
                    else_branch
                };
                return self.eval(branch, view);
            }
            ExprKind::Junction { kind, items } => {
                let identity = match kind {
                    OperatorKind::And => true,
                    OperatorKind::Or => false,
                    other => {
                        return Err(EvalError::new(
                            expr.span,
                            ErrorKind::UnsupportedOperator(*other),
                        ));
                    }
                };
                for item in items {
                    if self.boolean(&item.operand, view)? != identity {
                        return Ok(Value::bool(!identity).into());
                    }
                }
                Value::bool(identity)
            }
            ExprKind::At => return self.name("@", CallArgs::Slice(&[]), expr.span, view),
            ExprKind::Let { definitions, body } => {
                return self.eval_let(definitions, body, view);
            }
            _ => return self.eval_control(expr, view),
        };
        Ok(value.into())
    }

    fn eval_let(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if self.evaluator.startup.is_none()
            && !view.primed
            && !definitions.is_empty()
            && definitions.len() <= 2
            && let Some(result) = self.try_eval_inline_let(definitions, body, view)?
        {
            return Ok(result);
        }
        let scope = view.materialize_scope().with_definitions(definitions);
        self.eval(body, view.in_scope(&scope))
    }

    fn try_eval_inline_let(
        &mut self,
        definitions: &'ast [LocalDefinition<'src>],
        body: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Datum<'ast, 'src>>> {
        use diodor_syntax::{LocalDefinitionKind, OperatorName};
        let extract = |def: &'ast LocalDefinition<'src>| match &def.kind {
            LocalDefinitionKind::Operator {
                name: OperatorName::Named(name),
                parameters,
                body,
                ..
            } if parameters.is_empty() => Some((name.text, body)),
            _ => None,
        };
        let Some((name0, expr0)) = extract(&definitions[0]) else {
            return Ok(None);
        };
        if self.arg_may_emit_effects(expr0, view, 0) {
            return Ok(None);
        }
        let saved0 = self.remaining;
        let eff0 = self.evaluator.effects.len();
        let Ok(Datum::Finite(val0)) = self.eval(expr0, view) else {
            self.remaining = saved0;
            return Ok(None);
        };
        if self.evaluator.effects.len() != eff0 || saved0.saturating_sub(self.remaining) > 64 {
            return Ok(None);
        }
        let node0 = InlineBinding {
            name: name0,
            value: &val0,
            let_expr: Some(expr0),
            prev: view.inline,
        };
        let view0 = view.push_inline(&node0);
        if definitions.len() == 1 {
            return self.eval(body, view0).map(Some);
        }
        let Some((name1, expr1)) = extract(&definitions[1]) else {
            self.remaining = saved0;
            return Ok(None);
        };
        if self.arg_may_emit_effects(expr1, view0, 0) {
            self.remaining = saved0;
            return Ok(None);
        }
        let saved1 = self.remaining;
        let Ok(Datum::Finite(val1)) = self.eval(expr1, view0) else {
            self.remaining = saved0;
            return Ok(None);
        };
        if self.evaluator.effects.len() != eff0 || saved1.saturating_sub(self.remaining) > 64 {
            self.remaining = saved0;
            return Ok(None);
        }
        let node1 = InlineBinding {
            name: name1,
            value: &val1,
            let_expr: Some(expr1),
            prev: Some(&node0),
        };
        self.eval(body, view.push_inline(&node1)).map(Some)
    }

    fn eval_const_slot(&mut self, slot: usize, cost: u16, span: Span) -> Result<Datum<'ast, 'src>> {
        let extra = usize::from(cost).saturating_sub(1);
        if extra > 0 {
            self.spend(extra, span)?;
        }
        Ok(self
            .context
            .environment
            .const_slot(slot)
            .ok_or_else(|| EvalError::new(span, ErrorKind::Unsupported("unresolved constant")))?
            .clone()
            .into())
    }

    fn eval_control(
        &mut self,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let value = match &expr.kind {
            ExprKind::Case { arms, other } => {
                for arm in arms {
                    if self.boolean(&arm.condition, view)? {
                        return self.eval(&arm.value, view);
                    }
                }
                if let Some(other) = other {
                    return self.eval(other, view);
                }
                return Err(EvalError::new(expr.span, ErrorKind::NoCaseArm));
            }
            ExprKind::Quantifier {
                kind: kind @ (QuantifierKind::ForAll | QuantifierKind::Exists),
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                let operation = if *kind == QuantifierKind::ForAll {
                    Bounded::ForAll
                } else {
                    Bounded::Exists
                };
                if self.relation_context && operation == Bounded::Exists {
                    Value::bool(self.bound_exists(bounds, body, view)?)
                } else {
                    self.comprehend(operation, bounds, body, view, expr.span)?
                }
            }
            ExprKind::Quantifier {
                kind: QuantifierKind::TemporalForAll | QuantifierKind::TemporalExists,
                ..
            } => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("temporal quantifier"),
                ));
            }
            ExprKind::Quantifier { .. } => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("unbounded quantifier"),
                ));
            }
            ExprKind::Lambda { .. } | ExprKind::OperatorArgument(_) => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("operator used as a value"),
                ));
            }
            ExprKind::Action {
                kind,
                actions,
                subscript,
            } => {
                let [action] = actions.as_slice() else {
                    return Err(EvalError::new(
                        expr.span,
                        ErrorKind::Unsupported("action brackets require a single predicate"),
                    ));
                };
                Value::bool(self.subscripted_action(*kind, action, subscript, view)?)
            }
            ExprKind::Fairness { .. } => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("temporal fairness"),
                ));
            }
            _ => return self.eval_collection(expr, view),
        };
        Ok(value.into())
    }

    fn eval_collection(
        &mut self,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let value = match &expr.kind {
            ExprKind::Tuple(items) => return self.tuple(items, expr.span, view),
            ExprKind::Set(items) => {
                if items.is_empty() {
                    Value::empty_set()
                } else {
                    Value::set(self.finite_list(items, view)?)
                }
            }
            ExprKind::Index { target, arguments } => {
                return self.eval_index(target, arguments, expr.span, view);
            }
            ExprKind::Field { target, field } => {
                return self.eval_field(target, *field, view);
            }
            ExprKind::Choose {
                binder,
                domain: Some(domain),
                predicate,
            } => self.choose(binder, domain, predicate, view, expr.span)?,
            ExprKind::Choose { domain: None, .. } => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("unbounded CHOOSE"),
                ));
            }
            ExprKind::SetMap { element, bounds } => return self.map_set(bounds, element, view),
            ExprKind::SetFilter { bound, predicate } => {
                return self.eval_filter(bound, predicate, expr.span, view);
            }
            ExprKind::Function { bounds, body } => return self.function(bounds, body, view),
            ExprKind::FunctionSet { domain, range } => {
                return Ok(Deferred::FunctionSet {
                    domain: self.eval(domain, view)?,
                    range: self.eval(range, view)?,
                }
                .into());
            }
            ExprKind::CartesianProduct { factors, .. } => {
                return Ok(Deferred::Product(
                    factors
                        .iter()
                        .map(|factor| self.eval(factor, view))
                        .collect::<Result<Vec<_>>>()?,
                )
                .into());
            }
            ExprKind::Record(fields) => return self.record(fields, expr.span, view),
            ExprKind::RecordSet(fields) => {
                return Ok(Deferred::RecordSet(
                    fields
                        .iter()
                        .map(|field| Ok((field.name.text, self.eval(&field.value, view)?)))
                        .collect::<Result<Vec<_>>>()?,
                )
                .into());
            }
            ExprKind::Except { target, updates } => return self.except(target, updates, view),
            _ => {
                return Err(EvalError::new(
                    expr.span,
                    ErrorKind::Unsupported("AST form"),
                ));
            }
        };
        Ok(value.into())
    }

    fn eval_prefix(
        &mut self,
        operator: Operator<'src>,
        operand: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let span = operator.span;
        let value = match operator.kind {
            OperatorKind::Not => Value::bool(!self.boolean(operand, view)?),
            OperatorKind::Minus => return self.arithmetic_prefix(operator, operand, view),
            OperatorKind::Domain => {
                let target = self.eval(operand, view)?;
                return self.domain(&target, span);
            }
            OperatorKind::Unchanged => Value::bool(self.unchanged(operand, view)?),
            OperatorKind::Enabled => Value::bool(self.enabled_action(operand, view)?),
            OperatorKind::BigUnion => return self.eval_big_union(operand, span, view),
            OperatorKind::PowerSet => {
                let set = self.eval(operand, view)?;
                return Ok(Deferred::PowerSet(set).into());
            }
            other => {
                if let Some(closure) = self.symbolic_operator(operator, view) {
                    return self.apply(&closure, &[operand], span, view);
                }
                return Err(EvalError::new(span, ErrorKind::UnsupportedOperator(other)));
            }
        };
        Ok(value.into())
    }

    fn eval_binary(
        &mut self,
        operator: Operator<'src>,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let op = operator.kind;
        if matches!(
            op,
            OperatorKind::And | OperatorKind::Or | OperatorKind::Implies
        ) {
            return self.logical(op, left, right, view);
        }
        if let Some(builtin) = self.context.environment.fast_binary(op)
            && view
                .scope
                .and_then(|scope| scope.lookup(operators::symbol(operator)))
                .is_none()
        {
            if let Some(fast) = self.try_fast_int_binary(op, left, right, operator.span, view)? {
                return Ok(fast.into());
            }
            let a = self.eval(left, view)?;
            let b = self.eval(right, view)?;
            return self.builtin(builtin, &[a, b], operator.span, view.depth);
        }
        if let Some(closure) = self.symbolic_operator(operator, view) {
            return self.apply(&closure, &[left, right], operator.span, view);
        }
        Self::check_binary(operator)?;
        if matches!(op, OperatorKind::Equal | OperatorKind::NotEqual)
            && let Some(equal) = self.try_fast_equal(left, right, operator.span, view)?
        {
            return Ok(Value::bool(equal == (op == OperatorKind::Equal)).into());
        }
        if matches!(op, OperatorKind::In | OperatorKind::NotIn)
            && let Some(member) = self.try_fast_member(left, right, operator.span, view)?
        {
            return Ok(Value::bool(member == (op == OperatorKind::In)).into());
        }
        if op == OperatorKind::SubsetEqual
            && self.evaluator.startup.is_none()
            && let Some((lv, c1)) = self.try_borrow_value(left, view)
            && lv.is_empty_set()
            && let Some((rv, c2)) = self.try_borrow_value(right, view)
            && rv.kind() == Kind::Set
        {
            self.spend(c1 + c2 + 1, operator.span)?;
            return Ok(Value::bool(true).into());
        }
        let left = self.eval(left, view)?;
        if matches!(op, OperatorKind::In | OperatorKind::NotIn)
            && let Datum::Finite(item) = &left
        {
            if let ExprKind::Set(items) = &right.kind
                && items.len() <= 8
                && self.evaluator.startup.is_none()
            {
                let member =
                    self.eval_small_set_member(items, right.span, item, operator.span, view)?;
                return Ok(Value::bool(member == (op == OperatorKind::In)).into());
            }
            if item.kind() == Kind::Record
                && let ExprKind::RecordSet(fields) = &right.kind
                && self.evaluator.startup.is_none()
                && let Some(member) =
                    self.eval_pure_record_set_member(fields, right.span, item, operator.span, view)?
            {
                return Ok(Value::bool(member == (op == OperatorKind::In)).into());
            }
            if item.kind() == Kind::Record
                && let Some(member) = self.eval_union_member(right, item, operator.span, view)?
            {
                return Ok(Value::bool(member == (op == OperatorKind::In)).into());
            }
        }
        if matches!(op, OperatorKind::Union | OperatorKind::SetDifference)
            && (op != OperatorKind::Union || matches!(left, Datum::Finite(_)))
            && let ExprKind::Set(items) = &right.kind
            && let [single] = items.as_slice()
            && self.evaluator.startup.is_none()
        {
            let mut rhs_view = view;
            self.enter_expression(right.span, &mut rhs_view)?;
            let item = self.finite(single, rhs_view)?;
            return if op == OperatorKind::Union {
                self.union_singleton(&left, item, operator.span, view.depth)
                    .map(Datum::Finite)
            } else {
                self.diff_singleton(&left, &item, operator.span, view.depth)
            };
        }
        let right = self.eval(right, view)?;
        self.binary(op, &left, &right, operator.span, view.depth)
    }

    fn eval_small_set_member(
        &mut self,
        items: &'ast [Expr<'src>],
        set_span: Span,
        item: &Value,
        op_span: Span,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        self.enter_expression(set_span, &mut view)?;
        let mut values: [Option<Value>; 8] = Default::default();
        for (slot, expr) in values.iter_mut().zip(items.iter()) {
            *slot = Some(self.finite(expr, view)?);
        }
        for value in values.iter().flatten() {
            self.spend(1, op_span)?;
            if self.evaluator.native.eq(value, item).at(op_span)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_pure_record_domain(&self, expr: &Expr<'_>, view: View<'_, 'ast, 'src>) -> bool {
        match &expr.kind {
            ExprKind::Set(items) => {
                items.len() <= 8
                    && items
                        .iter()
                        .all(|it| matches!(it.kind, ExprKind::String(_) | ExprKind::Boolean(_)))
            }
            ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                view.lookup_inline(name).is_none()
                    && matches!(
                        self.context.environment.lookup(view.scope, name),
                        Some(Lookup::Constant(value)) if value.kind() == Kind::Set
                    )
            }
            ExprKind::ConstSlot { slot, .. } => self
                .context
                .environment
                .const_slot(*slot)
                .is_some_and(|value| value.kind() == Kind::Set),
            _ => false,
        }
    }

    fn eval_pure_record_set_member(
        &mut self,
        fields: &'ast [RecordField<'src>],
        set_span: Span,
        item: &Value,
        op_span: Span,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<Option<bool>> {
        if !fields
            .iter()
            .all(|field| self.is_pure_record_domain(&field.value, view))
        {
            return Ok(None);
        }
        self.enter_expression(set_span, &mut view)?;
        if item.entries().at(op_span)?.len() != fields.len() {
            return Ok(Some(false));
        }
        for field in fields {
            let Ok(value) = self.evaluator.native.field(item, field.name.text) else {
                return Ok(Some(false));
            };
            let matches = match &field.value.kind {
                ExprKind::Set(items) => {
                    self.eval_small_set_member(items, field.value.span, value, op_span, view)?
                }
                ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
                    if view.lookup_inline(name).is_some() {
                        return Ok(None);
                    }
                    let Some(Lookup::Constant(set)) =
                        self.context.environment.lookup(view.scope, name)
                    else {
                        return Ok(None);
                    };
                    self.spend(1, field.value.span)?;
                    self.evaluator.native.contains(set, value).at(op_span)?
                }
                ExprKind::ConstSlot { slot, cost } => {
                    let Some(set) = self.context.environment.const_slot(*slot) else {
                        return Ok(None);
                    };
                    self.spend(usize::from(*cost), field.value.span)?;
                    self.evaluator.native.contains(set, value).at(op_span)?
                }
                _ => return Ok(None),
            };
            if !matches {
                return Ok(Some(false));
            }
        }
        Ok(Some(true))
    }

    fn eval_union_member(
        &mut self,
        mut set: &'ast Expr<'src>,
        item: &Value,
        span: Span,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<Option<bool>> {
        // Look through grouping without changing the ordinary evaluation path on a miss.
        let mut union = set;
        let mut depth = view.depth;
        while let ExprKind::Group(inner) = &union.kind
            && depth < MAX_DEPTH
        {
            union = inner;
            depth += 1;
        }
        let ExprKind::Binary {
            left,
            operator,
            right,
        } = &union.kind
        else {
            return Ok(None);
        };
        if depth >= MAX_DEPTH
            || operator.kind != OperatorKind::Union
            || self.symbolic_operator(*operator, view).is_some()
        {
            return Ok(None);
        }
        let small_literal =
            |expr: &Expr<'_>| matches!(&expr.kind, ExprKind::Set(items) if items.len() <= 1);
        let explicit_left = small_literal(left);
        if !explicit_left && !small_literal(right) {
            return Ok(None);
        }

        // Charge the same nodes as eval, then evaluate both operands in source order.
        while let ExprKind::Group(inner) = &set.kind {
            self.spend(1, set.span)?;
            set = inner;
        }
        self.spend(1, union.span)?;
        let member_depth = view.depth;
        view.depth = depth + 1;
        self.eval_union_member_operands(
            (left, *operator, right),
            explicit_left,
            item,
            span,
            member_depth,
            view,
        )
        .map(Some)
    }

    fn eval_union_member_operands(
        &mut self,
        (left, operator, right): (&'ast Expr<'src>, Operator<'src>, &'ast Expr<'src>),
        explicit_left: bool,
        item: &Value,
        span: Span,
        member_depth: usize,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        let records = if explicit_left { right } else { left };
        if self.evaluator.startup.is_some()
            && let ExprKind::RecordSet(fields) = &records.kind
            && fields
                .iter()
                .any(|field| matches!(field.value.kind, ExprKind::CartesianProduct { .. }))
        {
            // Only this membership consumer can keep the eagerly built products
            // lazy. Evaluate both operands once, in source order.
            let (explicit, fields) = if explicit_left {
                (
                    self.eval(left, view)?,
                    self.eval_startup_union_fields(fields, records.span, view)?,
                )
            } else {
                let fields = self.eval_startup_union_fields(fields, records.span, view)?;
                (self.eval(right, view)?, fields)
            };
            return self.record_union_member(&explicit, &fields, item, span, member_depth);
        }
        let left = self.eval(left, view)?;
        let right = self.eval(right, view)?;
        let (explicit, records) = if explicit_left {
            (&left, &right)
        } else {
            (&right, &left)
        };
        if let Some(member) =
            self.finite_record_union_member(explicit, records, item, span, member_depth)?
        {
            return Ok(member);
        }

        let set = self.binary(
            OperatorKind::Union,
            &left,
            &right,
            operator.span,
            view.depth,
        )?;
        self.member_at(&set, item, span, member_depth)
    }

    fn eval_startup_union_fields(
        &mut self,
        fields: &'ast [RecordField<'src>],
        span: Span,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<Vec<(&'src str, Datum<'ast, 'src>)>> {
        self.enter_expression(span, &mut view)?;
        let mut domains = Vec::with_capacity(fields.len());
        for field in fields {
            let expr = &field.value;
            let domain = if matches!(expr.kind, ExprKind::CartesianProduct { .. }) {
                // The constructor charges and evaluates each factor through the
                // startup guard. Membership needs no enumeration of their product.
                let product = self.eval_node(expr, view)?;
                if let Datum::Deferred(set) = &product
                    && let Deferred::Product(factors) = set.as_ref()
                    && factors.iter().all(
                        |factor| matches!(factor, Datum::Finite(value) if value.kind() == Kind::Set),
                    )
                {
                    product
                } else {
                    return Err(Self::deferred_startup(expr.span));
                }
            } else {
                self.eval(expr, view)?
            };
            domains.push((field.name.text, domain));
        }
        if domains.iter().enumerate().any(|(index, (name, domain))| {
            domain.kind() != Kind::Set
                || matches!(domain, Datum::Symbolic { .. })
                || domains[..index].iter().any(|(earlier, _)| earlier == name)
        }) {
            return Err(Self::deferred_startup(span));
        }
        Ok(domains)
    }

    fn eval_postfix(
        &mut self,
        operator: Operator<'src>,
        operand: &'ast Expr<'src>,
        mut view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if operator.kind == OperatorKind::Prime {
            if view.primed {
                return Err(EvalError::new(operator.span, ErrorKind::NestedPrime));
            }
            view.primed = true;
            return self.eval(operand, view);
        }
        if let Some(closure) = self.symbolic_operator(operator, view) {
            return self.apply(&closure, &[operand], operator.span, view);
        }
        Err(EvalError::new(
            operator.span,
            ErrorKind::UnsupportedOperator(operator.kind),
        ))
    }

    fn eval_index(
        &mut self,
        target: &'ast Expr<'src>,
        arguments: &'ast [Expr<'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if let [arg] = arguments
            && let Some((map, c1)) = self.try_borrow_value(target, view)
            && let Some((key, c2)) = self.try_borrow_value(arg, view)
            && let Ok(value) = self.evaluator.native.apply(map, key)
        {
            let value = value.clone();
            self.spend(c1 + c2, span)?;
            return Ok(value.into());
        }
        let target = self.eval(target, view)?;
        if !matches!(target.kind(), Kind::Tuple | Kind::Record | Kind::Function) {
            return Err(EvalError::new(
                span,
                ValueError::NotAFunction {
                    actual: target.kind(),
                },
            ));
        }
        let key = self.index_key(arguments, view, span)?;
        self.index(target, &key, view, span)
    }

    fn eval_field(
        &mut self,
        target: &'ast Expr<'src>,
        field: Name<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if let Some((record, cost)) = self.try_borrow_value(target, view)
            && let Ok(value) = self.evaluator.native.field(record, field.text)
        {
            let value = value.clone();
            self.spend(cost, field.span)?;
            return Ok(value.into());
        }
        let value = self.eval(target, view)?;
        match &value {
            Datum::Finite(target) => self
                .evaluator
                .native
                .field(target, field.text)
                .at(field.span)
                .cloned()
                .map(Datum::Finite),
            _ if matches!(value.kind(), Kind::Record | Kind::Function) => {
                self.index(value, &Value::string(field.text), view, field.span)
            }
            _ if value.kind() == Kind::Tuple => Err(EvalError::new(
                field.span,
                ValueError::WrongIndexKind {
                    target: Kind::Function,
                    expected: Kind::Int,
                    actual: Kind::String,
                },
            )),
            _ => Err(EvalError::new(
                field.span,
                ValueError::NotARecord {
                    actual: value.kind(),
                },
            )),
        }
    }

    fn eval_filter(
        &mut self,
        bound: &'ast Bound<'src>,
        predicate: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let domain = self.eval(&bound.domain, view)?;
        // TLC reduces concrete filters when it evaluates their set
        // expression. Keep intervals that cannot be traversed within
        // the allowance available for point membership and bindings.
        let reducible = matches!(&domain, Datum::Finite(value)
            if value.kind() == Kind::Set && value.interval_bounds().is_none_or(|(low, high)|
                high != i32::MAX && sets::interval_len(low, high) <= self.remaining as u64));
        if reducible && let Datum::Finite(value) = domain {
            return self
                .eval_filter_finite(&bound.binder, &value, predicate, span, view)
                .map(Datum::Finite);
        }
        let filter = std::sync::Arc::new(Deferred::Filter {
            binder: &bound.binder,
            domain,
            predicate,
            scope: view.materialize_scope(),
            primed: view.primed,
            materialized: OnceLock::new(),
        });
        Ok(Datum::Deferred(filter))
    }

    pub(crate) fn try_borrow_state_read<'a>(
        &'a self,
        name: &str,
        slot: usize,
        view: View<'a, 'ast, 'src>,
    ) -> Option<(&'a Value, usize)> {
        if view.has_local(name) || !self.context.environment.matches_state_read(name, slot) {
            return None;
        }
        let state = if view.primed {
            self.context.next?
        } else {
            self.context.current()
        };
        state
            .has_schema(&self.context.environment.variables)
            .then(|| state.get_slot(slot))
            .flatten()
            .map(|v| (v, 1))
    }

    fn try_borrow_value<'a>(
        &'a self,
        expr: &'ast Expr<'src>,
        view: View<'a, 'ast, 'src>,
    ) -> Option<(&'a Value, usize)> {
        if view.depth + 3 >= MAX_DEPTH {
            return None;
        }
        match &expr.kind {
            ExprKind::StateRead { name, slot } => self.try_borrow_state_read(name, *slot, view),
            ExprKind::GlobalRead { name, slot } => {
                if view.has_local(name) {
                    return None;
                }
                let binding = self.context.environment.global_slot(name, *slot)?;
                if let Some(constant) = binding.constant.as_ref() {
                    return Some((constant, 1));
                }
                let use_cache = !view.primed
                    && self.cache_policy != CachePolicy::Disabled
                    && self.evaluator.startup.is_none()
                    && binding.pure_state_op;
                use_cache
                    .then(|| self.evaluator.state_op_cache.get(*slot))
                    .flatten()
            }
            ExprKind::ConstSlot { slot, cost } => Some((
                self.context.environment.const_slot(*slot)?,
                usize::from(*cost),
            )),
            ExprKind::Identifier(name) => {
                if let Some(value) = view.lookup_inline(name) {
                    return Some((value, 1));
                }
                match view.scope?.lookup(name)? {
                    Lookup::Binding(Binding::Value(value)) => Some((value, 1)),
                    _ => None,
                }
            }
            ExprKind::Field { target, field } => {
                let (record, cost) = self.try_borrow_value(target, view)?;
                let value = self.evaluator.native.field(record, field.text).ok()?;
                Some((value, cost + 1))
            }
            ExprKind::Index { target, arguments } => {
                let [arg] = arguments.as_slice() else {
                    return None;
                };
                let (map, c1) = self.try_borrow_value(target, view)?;
                let (key, c2) = self.try_borrow_value(arg, view)?;
                let value = self.evaluator.native.apply(map, key).ok()?;
                Some((value, c1 + c2 + 1))
            }
            _ => None,
        }
    }

    fn try_eval_int(
        &self,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Option<(i32, usize)> {
        if view.depth + 3 >= MAX_DEPTH {
            return None;
        }
        if let ExprKind::Int(value) = &expr.kind {
            Some((*value, 1))
        } else {
            let (value, cost) = self.try_borrow_value(expr, view)?;
            Some((value.as_int()?, cost))
        }
    }

    fn try_fast_int_binary(
        &mut self,
        op: OperatorKind,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<Value>> {
        use OperatorKind::{Greater, GreaterEqual, Less, LessEqual, Minus, Plus};
        if !matches!(op, Less | LessEqual | Greater | GreaterEqual | Plus | Minus) {
            return Ok(None);
        }
        let (Some((a, c1)), Some((b, c2))) = (
            self.try_eval_int(left, view),
            self.try_eval_int(right, view),
        ) else {
            return Ok(None);
        };
        let value = match op {
            Less => Value::bool(a < b),
            LessEqual => Value::bool(a <= b),
            Greater => Value::bool(a > b),
            GreaterEqual => Value::bool(a >= b),
            Plus => {
                let Some(sum) = a.checked_add(b) else {
                    return Ok(None);
                };
                Value::int(sum)
            }
            Minus => {
                let Some(diff) = a.checked_sub(b) else {
                    return Ok(None);
                };
                Value::int(diff)
            }
            _ => return Ok(None),
        };
        self.spend(c1 + c2, span)?;
        Ok(Some(value))
    }

    fn try_fast_equal(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<bool>> {
        let Some((lv, c1)) = self.try_borrow_value(left, view) else {
            return Ok(None);
        };
        match &right.kind {
            ExprKind::String(text) if lv.kind() == Kind::String => {
                let eq = lv.as_str() == Some(text.as_ref());
                self.spend(c1 + 1, span)?;
                return Ok(Some(eq));
            }
            ExprKind::Int(n) if lv.kind() == Kind::Int => {
                let eq = lv.as_int() == Some(*n);
                self.spend(c1 + 1, span)?;
                return Ok(Some(eq));
            }
            ExprKind::Boolean(b) if lv.kind() == Kind::Bool => {
                let eq = lv.as_bool() == Some(*b);
                self.spend(c1 + 1, span)?;
                return Ok(Some(eq));
            }
            _ => {}
        }
        if let Some((rv, c2)) = self.try_borrow_value(right, view) {
            let eq = self.evaluator.native.eq(lv, rv).at(span)?;
            self.spend(c1 + c2, span)?;
            return Ok(Some(eq));
        }
        Ok(None)
    }

    fn try_fast_member(
        &mut self,
        left: &'ast Expr<'src>,
        right: &'ast Expr<'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Option<bool>> {
        if self.evaluator.startup.is_some() {
            return Ok(None);
        }
        let Some((lv, c1)) = self.try_borrow_value(left, view) else {
            return Ok(None);
        };
        if let Some((rv, c2)) = self.try_borrow_value(right, view)
            && rv.kind() == Kind::Set
        {
            let member = self.evaluator.native.contains(rv, lv).at(span)?;
            self.spend(c1 + c2 + 1, span)?;
            return Ok(Some(member));
        }
        if let ExprKind::GlobalRead { name, slot } = &right.kind
            && !view.has_local(name)
            && let Some(binding) = self.context.environment.global_slot(name, *slot)
            && binding.constant.is_none()
            && let Some(closure) = &binding.operator
        {
            match closure.target {
                Target::Builtin(Builtin::Boolean) if lv.kind() == Kind::Bool => {
                    self.spend(c1 + 2, span)?;
                    return Ok(Some(true));
                }
                Target::Builtin(Builtin::String) if lv.kind() == Kind::String => {
                    self.spend(c1 + 2, span)?;
                    return Ok(Some(true));
                }
                _ => {}
            }
        }
        Ok(None)
    }

    fn boolean(
        &mut self,
        expression: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        if view.depth + 3 < MAX_DEPTH {
            match &expression.kind {
                ExprKind::Boolean(value) => {
                    self.spend(1, expression.span)?;
                    return Ok(*value);
                }
                ExprKind::Prefix { operator, operand }
                    if operator.kind == OperatorKind::Not
                        && let Some((value, cost)) = self.try_borrow_value(operand, view)
                        && let Some(boolean) = value.as_bool() =>
                {
                    self.spend(cost + 1, expression.span)?;
                    return Ok(!boolean);
                }
                _ => {
                    if let Some((value, cost)) = self.try_borrow_value(expression, view)
                        && let Some(boolean) = value.as_bool()
                    {
                        self.spend(cost, expression.span)?;
                        return Ok(boolean);
                    }
                }
            }
        }
        self.eval(expression, view)?.boolean(expression.span)
    }

    fn finite(
        &mut self,
        expression: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Value> {
        if let ExprKind::SetMap { element, bounds } = &expression.kind {
            return self.eval_finite_map(bounds, element, expression.span, view);
        }
        let value = self.eval(expression, view)?;
        self.force(value, expression.span, view.depth)
    }

    fn finite_list(
        &mut self,
        expressions: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Vec<Value>> {
        expressions
            .iter()
            .map(|item| self.finite(item, view))
            .collect()
    }

    fn state_read(
        &mut self,
        name: &str,
        slot: usize,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let context = self.context;
        let environment = context.environment;
        if !view.has_local(name) && environment.matches_state_read(name, slot) {
            let state = if view.primed {
                context
                    .next
                    .ok_or_else(|| EvalError::new(span, ErrorKind::MissingNextState))?
            } else {
                context.current()
            };
            if state.has_schema(&environment.variables) {
                let value = state.get_slot(slot).ok_or_else(|| {
                    EvalError::new(
                        span,
                        ErrorKind::MissingStateValue {
                            name: name.into(),
                            primed: view.primed,
                        },
                    )
                })?;
                return Ok(value.clone().into());
            }
        }
        self.name(name, CallArgs::Slice(&[]), span, view)
    }

    fn eval_named_call(
        &mut self,
        name: &str,
        arguments: &'ast [Expr<'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if !view.has_local(name)
            && let Some((slot, _)) = self.context.environment.global_slot_by_name_entry(name)
        {
            return self.global_call(name, slot, CallArgs::Slice(arguments), span, view);
        }
        self.name(name, CallArgs::Slice(arguments), span, view)
    }

    fn global_call(
        &mut self,
        name: &str,
        slot: usize,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let environment = self.context.environment;
        if !view.has_local(name)
            && let Some(binding) = environment.global_slot(name, slot)
        {
            if arguments.len() == 0
                && let Some(value) = &binding.constant
            {
                return Ok(value.clone().into());
            }
            if arguments.len() == 0
                && (!view.primed || self.context.next.is_some())
                && self.cache_policy != CachePolicy::Disabled
                && self.evaluator.startup.is_none()
                && binding.pure_state_op
            {
                return self.eval_cached_pure_global(slot, binding, arguments, span, view);
            }
            if let Some(spec) = binding.pure_call
                && usize::from(spec.arity) == arguments.len()
                && self.evaluator.startup.is_none()
                && (spec.state_independent
                    || (!view.primed && self.cache_policy != CachePolicy::Disabled))
            {
                return self.eval_cached_pure_call(slot, spec, binding, arguments, span, view);
            }
            if let Some(closure) = &binding.operator {
                return self.apply_args(closure, arguments, span, view);
            }
        }
        self.name(name, arguments, span, view)
    }

    fn insert_state_op_cache(&mut self, primed: bool, slot: usize, val: Value, cost: usize) {
        if primed {
            self.evaluator.primed_state_op_cache.insert(slot, val, cost);
        } else {
            self.evaluator.state_op_cache.insert(slot, val, cost);
        }
    }

    fn eval_cached_pure_global(
        &mut self,
        slot: usize,
        binding: &environment::GlobalBinding<'ast, 'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let local_cache = if view.primed {
            &self.evaluator.primed_state_op_cache
        } else {
            &self.evaluator.state_op_cache
        };
        if let Some((val, cost)) = local_cache.get(slot) {
            let val = val.clone();
            self.evaluator.charge(&mut self.remaining, cost, span)?;
            return Ok(val.into());
        }
        let target_state = if view.primed {
            self.context.next
        } else {
            Some(self.context.current())
        };
        let compact_slots = target_state.and_then(|s| s.compact_slots());
        let packed_row = (!view.primed).then(|| self.context.packed_row()).flatten();
        if let (Some(cache), Some(slots)) = (&binding.pure_cache, compact_slots)
            && let Some((val, cost)) =
                relation::direct_cache::lookup_global_op(cache, slots, packed_row)
        {
            self.insert_state_op_cache(view.primed, slot, val.clone(), cost);
            self.evaluator.charge(&mut self.remaining, cost, span)?;
            return Ok(val.into());
        }
        let Some(closure) = &binding.operator else {
            return Err(EvalError::new(
                span,
                ErrorKind::Unsupported("unresolved pure global operator"),
            ));
        };
        let effect_start = self.evaluator.effects.len();
        let before = self.remaining;
        let datum = self.apply_args(closure, arguments, span, view)?;
        let datum = self.maybe_materialize_cached_fn(slot, datum, effect_start, span, view.depth);
        if self.evaluator.effects.len() == effect_start
            && let Datum::Finite(val) = &datum
        {
            let cost = before.saturating_sub(self.remaining).max(1);
            self.insert_state_op_cache(view.primed, slot, val.clone(), cost);
            if let (Some(cache), Some(slots)) = (&binding.pure_cache, compact_slots) {
                relation::direct_cache::store_global_op(
                    cache,
                    slots,
                    packed_row,
                    val.clone(),
                    cost,
                );
            }
        }
        Ok(datum)
    }

    fn maybe_materialize_cached_fn(
        &mut self,
        slot: usize,
        datum: Datum<'ast, 'src>,
        effect_start: usize,
        span: Span,
        depth: usize,
    ) -> Datum<'ast, 'src> {
        if self.evaluator.effects.len() == effect_start
            && let Datum::Deferred(deferred) = &datum
            && let Deferred::Function(function) = deferred.as_ref()
            && function.small_finite_domain_len(64).is_some()
            // A recursive function reaches itself here; restarting would never finish.
            && !self.evaluator.materializing.contains(&slot)
        {
            let saved_remaining = self.remaining;
            self.evaluator.materializing.push(slot);
            let forced = self.force_function(function, span, depth);
            self.evaluator.materializing.pop();
            if let Ok(val) = forced
                && self.evaluator.effects.len() == effect_start
            {
                return Datum::Finite(val);
            }
            self.remaining = saved_remaining;
        }
        datum
    }

    fn eval_cached_pure_call(
        &mut self,
        slot: usize,
        spec: relation::direct_cache::PureCallSpec,
        binding: &environment::GlobalBinding<'ast, 'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let Some(closure) = &binding.operator else {
            return Err(EvalError::new(
                span,
                ErrorKind::Unsupported("unresolved pure global operator"),
            ));
        };
        let Target::Definition { parameters, body } = closure.target else {
            return self.apply_args(closure, arguments, span, view);
        };
        let n = arguments.len();
        if !self.evaluator.in_pure_call
            && (0..n).any(|i| self.arg_may_emit_effects(arguments.get(i), view, 0))
        {
            return self.apply_args(closure, arguments, span, view);
        }
        let arg_vals = match self.eval_pure_call_args(arguments, view)? {
            PureCallArgs::All(vals) => vals,
            PureCallArgs::Partial {
                evaluated,
                len,
                current,
            } => {
                return self.eval_partial_pure_call(
                    (closure, parameters, body),
                    (&evaluated[..len], current),
                    arguments,
                    view,
                );
            }
        };
        let args_slice = &arg_vals[..n];
        let key_hash = relation::direct_cache::hash_pure_call_args(spec.op_id, args_slice);
        if let Some((val, cost)) = self.lookup_cached_pure_call(slot, spec, key_hash, args_slice) {
            self.evaluator.charge(&mut self.remaining, cost, span)?;
            return Ok(val.into());
        }
        let effect_start = self.evaluator.effects.len();
        let before = self.remaining;
        let prev_pure = self.evaluator.in_pure_call;
        self.evaluator.in_pure_call = true;
        let result = self.eval_with_value_args(closure, parameters, body, args_slice, view);
        self.evaluator.in_pure_call = prev_pure;
        let datum = result?;
        if self.evaluator.effects.len() == effect_start
            && let Datum::Finite(val) = &datum
        {
            let cost = before.saturating_sub(self.remaining).max(1);
            self.store_cached_pure_call(slot, spec, key_hash, args_slice, val.clone(), cost);
        }
        Ok(datum)
    }

    fn eval_pure_call_args(
        &mut self,
        arguments: CallArgs<'_, 'ast, 'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<PureCallArgs<'ast, 'src>> {
        let n = arguments.len();
        let mut arg_vals = [Value::bool(false), Value::bool(false), Value::bool(false)];
        for (i, dst) in arg_vals.iter_mut().enumerate().take(n) {
            let effect_start = self.evaluator.effects.len();
            let saved_remaining = self.remaining;
            match self.eval(arguments.get(i), view) {
                Ok(Datum::Finite(val)) if self.evaluator.effects.len() == effect_start => {
                    *dst = val;
                }
                Ok(datum) => {
                    return Ok(PureCallArgs::Partial {
                        evaluated: arg_vals,
                        len: i,
                        current: Some(datum),
                    });
                }
                Err(_) if self.evaluator.effects.len() == effect_start => {
                    self.remaining = saved_remaining;
                    return Ok(PureCallArgs::Partial {
                        evaluated: arg_vals,
                        len: i,
                        current: None,
                    });
                }
                Err(err) => return Err(err),
            }
        }
        Ok(PureCallArgs::All(arg_vals))
    }

    fn store_cached_pure_call(
        &mut self,
        slot: usize,
        spec: relation::direct_cache::PureCallSpec,
        key_hash: u64,
        args: &[Value],
        val: Value,
        cost: usize,
    ) {
        if spec.state_independent {
            relation::direct_cache::store_pure_call(spec.op_id, key_hash, args, val, cost);
        } else {
            self.evaluator
                .state_call_cache
                .insert(slot, key_hash, args, val, cost);
        }
    }

    fn lookup_cached_pure_call(
        &self,
        slot: usize,
        spec: relation::direct_cache::PureCallSpec,
        key_hash: u64,
        args: &[Value],
    ) -> Option<(Value, usize)> {
        if spec.state_independent {
            relation::direct_cache::lookup_pure_call(spec.op_id, key_hash, args)
        } else {
            self.evaluator
                .state_call_cache
                .get(slot, key_hash, args)
                .map(|(v, cost)| (v.clone(), cost))
        }
    }

    fn eval_with_value_args(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        parameters: environment::Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
        args: &[Value],
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        if let [val] = args
            && let Some(Parameter::Value(param_name)) = parameters.iter().next()
        {
            let node = InlineBinding::value(param_name, val, None);
            return self.eval(body, view.with_inline_node(&closure.scope, &node));
        }
        if args.len() == 2
            && closure.scope.is_empty()
            && self.evaluator.startup.is_none()
            && let Some(pat) =
                operators::match_set_sum_body(parameters, body, self.context.environment)
            && let Some(sum) = self.try_eval_finite_set_sum(
                &args[pat.func_arg_idx],
                &args[pat.set_arg_idx],
                body.span,
            )?
        {
            return Ok(sum.into());
        }
        let scope = closure.scope.extend(
            parameters
                .iter()
                .zip(args.iter())
                .map(|(p, v)| (p.name(), Binding::Value(v.clone()))),
        );
        self.eval(body, view.in_scope(&scope))
    }

    fn eval_partial_pure_call(
        &mut self,
        (closure, parameters, body): (
            &OperatorClosure<'ast, 'src>,
            environment::Parameters<'ast, 'src>,
            &'ast Expr<'src>,
        ),
        (evaluated, mut current): (&[Value], Option<Datum<'ast, 'src>>),
        arguments: CallArgs<'_, 'ast, 'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let mut bindings = Vec::with_capacity(arguments.len());
        for (idx, param) in parameters.iter().enumerate() {
            let binding = if let Some(val) = evaluated.get(idx) {
                Binding::Value(val.clone())
            } else if idx == evaluated.len()
                && let Some(datum) = current.take()
            {
                Binding::Data(datum)
            } else {
                Binding::Expression {
                    expr: arguments.get(idx),
                    scope: view.materialize_scope(),
                    id: BindingId::fresh(),
                }
            };
            bindings.push((param.name(), binding));
        }
        let scope = closure.scope.extend(bindings);
        self.eval(body, view.in_scope(&scope))
    }

    fn call_may_emit_effects(
        &self,
        name: &str,
        arguments: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
        depth: usize,
    ) -> bool {
        if view.has_local(name) {
            return true;
        }
        let callee_pure = self
            .context
            .environment
            .global_slot_by_name_entry(name)
            .is_some_and(|(_, b)| b.is_pure);
        !callee_pure || self.args_may_emit_effects(arguments, view, depth + 1)
    }

    fn args_may_emit_effects(
        &self,
        arguments: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
        depth: usize,
    ) -> bool {
        arguments
            .iter()
            .any(|a| self.arg_may_emit_effects(a, view, depth))
    }

    fn arg_may_emit_effects(
        &self,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
        depth: usize,
    ) -> bool {
        if depth > 12 {
            return true;
        }
        let env = self.context.environment;
        match &expr.kind {
            ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::StateRead { .. }
            | ExprKind::At => false,
            ExprKind::GlobalRead { name, slot } => {
                view.has_local(name)
                    || env
                        .global_slot(name, *slot)
                        .is_none_or(|b| b.constant.is_none() && !b.is_pure)
            }
            ExprKind::Identifier(name) => self.ident_may_emit_effects(name, view, depth),
            ExprKind::Group(inner)
            | ExprKind::Field { target: inner, .. }
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. } => {
                self.arg_may_emit_effects(inner, view, depth + 1)
            }
            ExprKind::Binary { left, right, .. } => {
                self.arg_may_emit_effects(left, view, depth + 1)
                    || self.arg_may_emit_effects(right, view, depth + 1)
            }
            ExprKind::Index { target, arguments } => {
                self.arg_may_emit_effects(target, view, depth + 1)
                    || self.args_may_emit_effects(arguments, view, depth + 1)
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => {
                self.args_may_emit_effects(items, view, depth + 1)
            }
            ExprKind::Record(fields) => fields
                .iter()
                .any(|f| self.arg_may_emit_effects(&f.value, view, depth + 1)),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                self.arg_may_emit_effects(condition, view, depth + 1)
                    || self.arg_may_emit_effects(then_branch, view, depth + 1)
                    || self.arg_may_emit_effects(else_branch, view, depth + 1)
            }
            ExprKind::SetFilter { bound, predicate } => {
                self.arg_may_emit_effects(&bound.domain, view, depth + 1)
                    || self.arg_may_emit_effects(predicate, view, depth + 1)
            }
            ExprKind::GlobalCall {
                name,
                slot,
                arguments,
            } => self.global_call_may_emit_effects(name.text, *slot, arguments, view, depth),
            ExprKind::Call { name, arguments } => {
                self.call_may_emit_effects(name.text, arguments, view, depth)
            }
            _ => true,
        }
    }

    fn global_call_may_emit_effects(
        &self,
        name: &str,
        slot: usize,
        arguments: &'ast [Expr<'src>],
        view: View<'_, 'ast, 'src>,
        depth: usize,
    ) -> bool {
        if view.has_local(name) {
            return true;
        }
        let env = self.context.environment;
        let callee_pure = env.global_slot(name, slot).is_some_and(|b| b.is_pure);
        !callee_pure
            || arguments
                .iter()
                .any(|a| self.arg_may_emit_effects(a, view, depth + 1))
    }

    fn ident_may_emit_effects(&self, name: &str, view: View<'_, 'ast, 'src>, depth: usize) -> bool {
        if view.lookup_inline(name).is_some() {
            return false;
        }
        if let Some(local) = view.scope.and_then(|s| s.lookup_eval(name)) {
            return match local {
                EvalLookup::Binding(Binding::Value(_) | Binding::Data(_)) => false,
                EvalLookup::LocalNullary { body, .. } => {
                    self.arg_may_emit_effects(body, view, depth + 1)
                }
                _ => true,
            };
        }
        let env = self.context.environment;
        env.constant(name).is_none() && env.variables.slot(name).is_none()
    }

    fn eval_local_lookup(
        &mut self,
        local: EvalLookup<'_, 'ast, 'src>,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        match local {
            EvalLookup::Binding(Binding::Value(value)) => {
                arity(0, arguments.len(), span)?;
                Ok(value.clone().into())
            }
            EvalLookup::Binding(Binding::Data(value)) => {
                arity(0, arguments.len(), span)?;
                Ok(value.clone())
            }
            EvalLookup::Binding(Binding::Expression { expr, scope, id }) => {
                arity(0, arguments.len(), span)?;
                let view = view.in_scope(scope);
                if self.cache_policy == CachePolicy::LocalsAndActuals {
                    self.eval_binding(*id, expr, view)
                } else {
                    self.eval(expr, view)
                }
            }
            EvalLookup::Binding(Binding::Operator(closure)) => {
                self.apply_args(closure, arguments, span, view)
            }
            EvalLookup::LocalNullary {
                id,
                body,
                locals,
                outer,
                visible,
            } => {
                arity(0, arguments.len(), span)?;
                if self.cache_policy != CachePolicy::Disabled
                    && !view.primed
                    && let Some(value) = self.values.get(&id)
                {
                    return Ok(value.clone());
                }
                let scope = locals.scope_at(outer, visible);
                self.eval_binding(id, body, view.in_scope(&scope))
            }
            EvalLookup::Operator(closure) => self.apply_args(&closure, arguments, span, view),
            EvalLookup::UnsupportedLocal => Err(EvalError::new(
                span,
                ErrorKind::Unsupported("unresolved local RECURSIVE declaration"),
            )),
        }
    }

    fn name(
        &mut self,
        name: &str,
        arguments: CallArgs<'_, 'ast, 'src>,
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let context = self.context;
        let environment = context.environment;
        if let Some(value) = view.lookup_inline(name) {
            arity(0, arguments.len(), span)?;
            return Ok(value.clone().into());
        }
        if let Some((expr, prev)) = view.lookup_primed_let(name) {
            arity(0, arguments.len(), span)?;
            return self.eval(
                expr,
                View {
                    inline: prev,
                    ..view
                },
            );
        }
        if let Some(local) = view.scope.and_then(|scope| scope.lookup_eval(name)) {
            return self.eval_local_lookup(local, arguments, span, view);
        }
        match environment.lookup(None, name) {
            Some(Lookup::Constant(value)) => {
                arity(0, arguments.len(), span)?;
                return Ok(value.clone().into());
            }
            Some(Lookup::Operator(closure)) => {
                return self.apply_args(&closure, arguments, span, view);
            }
            _ => {}
        }

        let target_state = if view.primed {
            context.next
        } else {
            Some(context.current())
        };
        if let Some(value) = target_state.and_then(|state| state.get(name)) {
            arity(0, arguments.len(), span)?;
            return Ok(value.clone().into());
        }
        let in_current = context.current().contains_key(name);
        let in_next = context.next.is_some_and(|next| next.contains_key(name));
        if in_current || in_next || environment.variables.contains(name) {
            arity(0, arguments.len(), span)?;
            if view.primed && context.next.is_none() {
                return Err(EvalError::new(span, ErrorKind::MissingNextState));
            }
            return Err(EvalError::new(
                span,
                ErrorKind::MissingStateValue {
                    name: name.into(),
                    primed: view.primed,
                },
            ));
        }
        Err(EvalError::new(span, ErrorKind::UnknownName(name.into())))
    }

    fn eval_binding(
        &mut self,
        id: BindingId,
        expr: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        // Constructive Init and reads under prime re-evaluate lazy values.
        if self.cache_policy == CachePolicy::Disabled || view.primed {
            return self.eval(expr, view);
        }
        if let Some(value) = self.values.get(&id) {
            return Ok(value.clone());
        }
        let value = self.eval(expr, view)?;
        self.values.insert(id, value.clone());
        Ok(value)
    }

    fn subscripted_action(
        &mut self,
        kind: ActionKind,
        action: &'ast Expr<'src>,
        subscript: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        let square = kind == ActionKind::Square;
        let passes = self.boolean(action, view)?;
        if passes == square {
            Ok(square)
        } else {
            Ok(self.unchanged(subscript, view)? == square)
        }
    }

    pub(crate) fn unchanged(
        &mut self,
        expression: &'ast Expr<'src>,
        view: View<'_, 'ast, 'src>,
    ) -> Result<bool> {
        let span = expression.span;
        if view.primed {
            return Err(EvalError::new(span, ErrorKind::NestedPrime));
        }
        let next_state = self
            .context
            .next
            .ok_or_else(|| EvalError::new(span, ErrorKind::MissingNextState))?;
        if let ExprKind::StateRead { name, slot } = &expression.kind
            && !view.has_local(name)
            && self.context.environment.matches_state_read(name, *slot)
            && self
                .context
                .current()
                .has_schema(&self.context.environment.variables)
            && next_state.has_schema(&self.context.environment.variables)
            && let (Some(current), Some(next)) = (
                self.context.current().get_slot(*slot),
                next_state.get_slot(*slot),
            )
        {
            self.spend(2, span)?;
            return self.evaluator.native.eq(current, next).at(span);
        }
        let current = self.eval(expression, view)?;
        let next = self.eval(
            expression,
            View {
                primed: true,
                ..view
            },
        )?;
        self.equal(&current, &next, span, view.depth)
    }

    fn call(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        arguments: &[Argument<'ast, 'src>],
        span: Span,
    ) -> Result<Datum<'ast, 'src>> {
        self.call_in(closure, arguments, span, View::default())
    }

    fn call_in(
        &mut self,
        closure: &OperatorClosure<'ast, 'src>,
        arguments: &[Argument<'ast, 'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        arity(closure.arity(), arguments.len(), span)?;
        match closure.target {
            Target::Builtin(Builtin::SelectSeq) => match arguments {
                [Argument::Value(value), Argument::Operator(operator)] => {
                    self.select_sequence(value.clone().into(), operator, span, view)
                }
                _ => Err(EvalError::new(span, ErrorKind::ExpectedOperator)),
            },
            Target::Function { bounds, body } => {
                self.function(bounds, body, view.in_scope(&closure.scope))
            }
            Target::Definition { parameters, body } => {
                let scope = closure.value_scope(parameters, arguments, span)?;
                self.eval(body, view.in_scope(&scope))
            }
            Target::Builtin(builtin) => {
                let mut values = Vec::with_capacity(arguments.len());
                for argument in arguments {
                    match argument {
                        Argument::Value(value) => values.push(value.clone().into()),
                        Argument::Operator(_) => {
                            return Err(EvalError::new(
                                span,
                                ErrorKind::Unsupported("operator used as a value"),
                            ));
                        }
                    }
                }
                self.builtin(builtin, &values, span, view.depth)
            }
        }
    }
}

fn arity(expected: usize, actual: usize, span: Span) -> Result<()> {
    if expected != actual {
        return Err(EvalError::new(
            span,
            ErrorKind::WrongArity { expected, actual },
        ));
    }
    Ok(())
}

#[cfg(test)]
mod pure_call_and_filter_tests {
    use super::*;
    use diodor_syntax::{Expr, ExprKind, parse_expression};

    fn globalize_calls<'src>(expr: &mut Expr<'src>, slots: &[(&'src str, usize)]) {
        match &mut expr.kind {
            ExprKind::Call { name, arguments } => {
                for arg in arguments.iter_mut() {
                    globalize_calls(arg, slots);
                }
                if let Some(&(_, slot)) = slots.iter().find(|(n, _)| *n == name.text) {
                    let args = std::mem::take(arguments);
                    expr.kind = ExprKind::GlobalCall {
                        name: *name,
                        slot,
                        arguments: args,
                    };
                }
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => {
                globalize_calls(condition, slots);
                globalize_calls(then_branch, slots);
                globalize_calls(else_branch, slots);
            }
            ExprKind::Binary { left, right, .. } => {
                globalize_calls(left, slots);
                globalize_calls(right, slots);
            }
            ExprKind::Tuple(items) | ExprKind::Set(items) => {
                for item in items {
                    globalize_calls(item, slots);
                }
            }
            ExprKind::SetFilter { bound, predicate } => {
                globalize_calls(&mut bound.domain, slots);
                globalize_calls(predicate, slots);
            }
            ExprKind::Postfix { operand, .. }
            | ExprKind::Prefix { operand, .. }
            | ExprKind::Group(operand) => globalize_calls(operand, slots),
            _ => {}
        }
    }

    #[test]
    fn recursive_pure_call_memoizes_and_preserves_lazy_and_state_soundness() {
        let mut fib_body =
            parse_expression("IF n <= 1 THEN n ELSE Fib(n - 1) + Fib(n - 2)").expect("parse fib");
        globalize_calls(&mut fib_body, &[("Fib", 0)]);
        let fib_params = [Parameter::Value("n")];

        let mut lazy_body =
            parse_expression("IF x = 0 THEN {k \\in 1..2 : k = 1} ELSE y").expect("parse lazy");
        globalize_calls(&mut lazy_body, &[("LazyOp", 1)]);
        let lazy_params = [Parameter::Value("x"), Parameter::Value("y")];

        let state_body = parse_expression("{k \\in 1..3 : k = x + a}").expect("parse state op");
        let state_params = [Parameter::Value("a")];

        let env = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc)
            .with_variables(["x"])
            .with_operator("Fib", OperatorClosure::new(&fib_params, &fib_body))
            .with_operator("LazyOp", OperatorClosure::new(&lazy_params, &lazy_body))
            .with_operator("StateOp", OperatorClosure::new(&state_params, &state_body))
            .with_resolved_global_slots([(0, "Fib"), (1, "LazyOp"), (2, "StateOp")]);

        // Recursive Fib(15) should evaluate cleanly and memoize subcalls.
        let mut call_fib = parse_expression("Fib(15)").expect("parse call");
        globalize_calls(&mut call_fib, &[("Fib", 0)]);
        let state1 = ValueFrame::from([("x".into(), Value::int(1))]);
        let mut eval = Evaluator::new(Native::utf16());
        let val = eval
            .evaluate(&call_fib, Context::new(&env, &state1))
            .expect("fib 15");
        assert!(Native::utf16().eq(&val, &Value::int(610)).expect("eq"));

        // Unused lazy error & Print args must not error or emit effects.
        let mut call_lazy_err = parse_expression("LazyOp(0, 1 \\div 0)").expect("parse lazy err");
        globalize_calls(&mut call_lazy_err, &[("LazyOp", 1)]);
        let val = eval
            .evaluate(&call_lazy_err, Context::new(&env, &state1))
            .expect("lazy err ignored");
        assert!(
            Native::utf16()
                .eq(&val, &Value::set([Value::int(1)]))
                .expect("eq")
        );

        let mut call_lazy_print =
            parse_expression("LazyOp(0, Print(\"boom\", 9))").expect("parse lazy print");
        globalize_calls(&mut call_lazy_print, &[("LazyOp", 1)]);
        let _val = eval
            .evaluate(&call_lazy_print, Context::new(&env, &state1))
            .expect("lazy print ignored");
        assert_eq!(eval.effects(), Vec::<String>::new());

        // State-dependent pure call must not leak across states or under Prime.
        let mut call_state =
            parse_expression("<<StateOp(1), StateOp(1), StateOp(1)'>>").expect("parse state call");
        globalize_calls(&mut call_state, &[("StateOp", 2)]);
        let state2 = ValueFrame::from([("x".into(), Value::int(2))]);
        let val = eval
            .evaluate(&call_state, Context::new(&env, &state1).with_next(&state2))
            .expect("state op with prime");
        let expected = Value::tuple([
            Value::set([Value::int(2)]),
            Value::set([Value::int(2)]),
            Value::set([Value::int(3)]),
        ])
        .expect("tuple");
        assert!(Native::utf16().eq(&val, &expected).expect("eq"));
    }

    #[test]
    fn eager_finite_filter_handles_intervals_sets_empty_tuples_and_nested_inline() {
        let env = Environment::default().with_standard(StandardModule::Integers);
        let frame = ValueFrame::new();
        let ctx = Context::new(&env, &frame);
        let mut eval = Evaluator::new(Native::utf16());

        let cases = [
            (
                "{x \\in 1..5 : x > 3}",
                Value::set([Value::int(4), Value::int(5)]),
            ),
            (
                "{x \\in {1, 2, 3, 4} : x % 2 = 0}",
                Value::set([Value::int(2), Value::int(4)]),
            ),
            ("{x \\in {} : 1 \\div 0 = 0}", Value::empty_set()),
            (
                "{<<a, b>> \\in {<<1, 2>>, <<3, 1>>} : a < b}",
                Value::set([Value::tuple([Value::int(1), Value::int(2)]).expect("tuple")]),
            ),
            (
                "{x \\in 1..3 : {y \\in 1..3 : y > x} # {}}",
                Value::set([Value::int(1), Value::int(2)]),
            ),
        ];
        for (src, expected) in cases {
            let expr = parse_expression(src).expect("parse filter");
            let actual = eval.evaluate(&expr, ctx).expect("eval filter");
            assert!(
                Native::utf16().eq(&actual, &expected).expect("eq"),
                "case: {src}"
            );
        }
    }

    #[test]
    fn state_op_cache_materializes_small_finite_function_soundly() {
        fn globalize_reads(expr: &mut Expr<'_>, table: &[(&'static str, usize)]) {
            match &mut expr.kind {
                ExprKind::Identifier(name) => {
                    if let Some(&(_, slot)) = table.iter().find(|(n, _)| n == name) {
                        expr.kind = ExprKind::GlobalRead { name, slot };
                    }
                }
                ExprKind::Tuple(items) => {
                    for it in items {
                        globalize_reads(it, table);
                    }
                }
                ExprKind::Index { target, arguments } => {
                    globalize_reads(target, table);
                    for a in arguments {
                        globalize_reads(a, table);
                    }
                }
                ExprKind::Postfix { operand, .. } => globalize_reads(operand, table),
                _ => {}
            }
        }

        let ok_fn = parse_expression("[<<a, b>> \\in (0..1) \\X (0..1) |-> a + b + x]")
            .expect("parse ok fn");
        let ExprKind::Function {
            bounds: ok_bounds,
            body: ok_body,
        } = ok_fn.kind
        else {
            panic!("expected function");
        };
        let err_fn =
            parse_expression("[k \\in 0..2 |-> IF k = 0 THEN x ELSE 1 \\div 0]").expect("parse");
        let ExprKind::Function {
            bounds: err_bounds,
            body: err_body,
        } = err_fn.kind
        else {
            panic!("expected function");
        };
        let ok_closure = OperatorClosure {
            target: Target::Function {
                bounds: &ok_bounds,
                body: &ok_body,
            },
            scope: Scope::default(),
            local: None,
        };
        let err_closure = OperatorClosure {
            target: Target::Function {
                bounds: &err_bounds,
                body: &err_body,
            },
            scope: Scope::default(),
            local: None,
        };
        let env = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_variables(["x"])
            .with_operator("OkFn", ok_closure)
            .with_operator("ErrFn", err_closure)
            .with_resolved_global_slots([(0, "OkFn"), (1, "ErrFn")]);

        assert!(
            env.global_slot("OkFn", 0)
                .is_some_and(|b| b.pure_state_op && b.is_pure),
            "0-arg Target::Function should be analyzed as pure_state_op"
        );
        let state1 = ValueFrame::from([("x".into(), Value::int(10))]).in_schema(&env.variables);
        let state2 = ValueFrame::from([("x".into(), Value::int(20))]).in_schema(&env.variables);
        let mut eval = Evaluator::new(Native::utf16());

        let mut read_ok = parse_expression("<<OkFn[<<0, 1>>], OkFn[<<1, 1>>], OkFn'[<<1, 1>>]>>")
            .expect("parse read ok");
        globalize_reads(&mut read_ok, &[("OkFn", 0), ("ErrFn", 1)]);
        let val = eval
            .evaluate(&read_ok, Context::new(&env, &state1).with_next(&state2))
            .expect("eval OkFn");
        let expected = Value::tuple([Value::int(11), Value::int(12), Value::int(22)]).expect("t");
        assert!(Native::utf16().eq(&val, &expected).expect("eq"));

        // If an unaccessed domain element errors during eager materialization,
        // evaluation must fall back lazily without failing on accessed valid keys.
        let mut read_err = parse_expression("ErrFn[0]").expect("parse read err");
        globalize_reads(&mut read_err, &[("OkFn", 0), ("ErrFn", 1)]);
        let val = eval
            .evaluate(&read_err, Context::new(&env, &state1))
            .expect("unaccessed error key must remain lazy");
        assert!(Native::utf16().eq(&val, &Value::int(10)).expect("eq"));
    }
}
