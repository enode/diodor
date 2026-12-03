use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use diodor_syntax::{Bound, Expr, FormalParameter, Name, OperatorKind, OperatorName};
use diodor_values::{FastHashMap, Value};

use crate::builtins::{Builtin, PREDEFINED, StandardModule};
use crate::compounds::Deferred;
use crate::frame::{StateSchema, ValueFrame};
use crate::operators::{Locals, canonical_symbol};

/// A formal parameter of a resolved operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Parameter<'src> {
    /// A value parameter identified by name.
    Value(&'src str),
    /// An operator parameter with a fixed arity.
    Operator {
        /// Name used to refer to the argument in the body.
        name: &'src str,
        /// Number of arguments the supplied operator must accept.
        arity: usize,
    },
}

impl<'src> Parameter<'src> {
    pub(crate) const fn name(self) -> &'src str {
        match self {
            Self::Value(name) | Self::Operator { name, .. } => name,
        }
    }
}

/// An argument supplied by the caller or captured in a lexical frame.
#[derive(Clone, Debug)]
pub enum Argument<'ast, 'src> {
    /// Supply an already evaluated value.
    Value(Value),
    /// Supply a callable definition with its captured scope.
    Operator(OperatorClosure<'ast, 'src>),
}

impl From<Value> for Argument<'_, '_> {
    fn from(value: Value) -> Self {
        Self::Value(value)
    }
}

/// A definition and its lexical bindings. State variables are read from the
/// invocation's state pair. Use a closure to bind an operator-valued constant
/// or pass an operator as a formal argument.
#[derive(Clone, Debug)]
pub struct OperatorClosure<'ast, 'src> {
    pub(crate) target: Target<'ast, 'src>,
    pub(crate) scope: Scope<'ast, 'src>,
    pub(crate) local: Option<BindingId>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Target<'ast, 'src> {
    Definition {
        parameters: Parameters<'ast, 'src>,
        body: &'ast Expr<'src>,
    },
    Function {
        bounds: &'ast [Bound<'src>],
        body: &'ast Expr<'src>,
    },
    Builtin(Builtin),
}

impl<'ast, 'src> OperatorClosure<'ast, 'src> {
    pub(crate) fn builtin(builtin: Builtin) -> Self {
        Self {
            target: Target::Builtin(builtin),
            scope: Scope::default(),
            local: None,
        }
    }

    /// Capture a definition with ordered formals and an initially empty scope.
    #[must_use]
    pub fn new(parameters: &'ast [Parameter<'src>], body: &'ast Expr<'src>) -> Self {
        Self {
            target: Target::Definition {
                parameters: Parameters::Resolved(parameters),
                body,
            },
            scope: Scope::default(),
            local: None,
        }
    }

    /// Add lexical bindings visible when this definition is invoked.
    #[must_use]
    pub fn with_bindings(
        mut self,
        bindings: impl IntoIterator<Item = (&'src str, Argument<'ast, 'src>)>,
    ) -> Self {
        self.scope = self.scope.extend(
            bindings
                .into_iter()
                .map(|(name, argument)| (name, argument.into())),
        );
        self
    }

    /// Return the number of arguments accepted by this closure.
    #[must_use]
    pub const fn arity(&self) -> usize {
        match self.target {
            Target::Definition { parameters, .. } => parameters.len(),
            Target::Function { .. } => 0,
            Target::Builtin(builtin) => builtin.arity(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Parameters<'ast, 'src> {
    Resolved(&'ast [Parameter<'src>]),
    Local(&'ast [FormalParameter<'src>]),
    Lambda(&'ast [Name<'src>]),
}

impl<'src> Parameters<'_, 'src> {
    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Resolved(items) => items.len(),
            Self::Local(items) => items.len(),
            Self::Lambda(items) => items.len(),
        }
    }

    pub(crate) fn iter(self) -> impl Iterator<Item = Parameter<'src>> {
        (0..self.len()).map(move |index| match self {
            Self::Resolved(items) => items[index],
            Self::Lambda(items) => Parameter::Value(items[index].text),
            Self::Local(items) => {
                let param = items[index];
                let name = match param.name {
                    OperatorName::Named(name) => name.text,
                    OperatorName::Symbolic(operator) => crate::operators::symbol(operator),
                };
                match param.arity {
                    0 => Parameter::Value(name),
                    arity => Parameter::Operator { name, arity },
                }
            }
        })
    }
}

/// Constant values and operator definitions for a resolved module. Build this
/// once and borrow it across evaluations of different state pairs.
#[derive(Debug)]
pub struct Environment<'ast, 'src> {
    pub(crate) env_id: u64,
    pub(crate) globals: FastHashMap<String, GlobalBinding<'ast, 'src>>,
    pub(crate) global_slots: Vec<Option<(&'src str, GlobalBinding<'ast, 'src>)>>,
    global_slot_by_name: FastHashMap<String, usize>,
    pub(crate) const_slots: Vec<Value>,
    pub(crate) variables: Arc<StateSchema>,
    resolved_names: Vec<Option<&'src str>>,
    fast_binary: [Option<Builtin>; 14],
}

const fn fast_binary_slot(kind: OperatorKind) -> Option<usize> {
    use OperatorKind::{
        Concat, Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus, Override, Plus,
        Power, Range, Remainder, SingletonMapping, Times,
    };
    match kind {
        Plus => Some(0),
        Minus => Some(1),
        Times => Some(2),
        Power => Some(3),
        IntegerDivide => Some(4),
        Remainder => Some(5),
        Less => Some(6),
        LessEqual => Some(7),
        Greater => Some(8),
        GreaterEqual => Some(9),
        Range => Some(10),
        Concat => Some(11),
        Override => Some(12),
        SingletonMapping => Some(13),
        _ => None,
    }
}

fn fast_binary_slot_for_name(name: &str) -> Option<usize> {
    use OperatorKind::{
        Concat, Greater, GreaterEqual, IntegerDivide, Less, LessEqual, Minus, Override, Plus,
        Power, Range, Remainder, SingletonMapping, Times,
    };
    let kind = match canonical_symbol(name) {
        "+" => Plus,
        "-" => Minus,
        "*" => Times,
        "^" => Power,
        r"\div" => IntegerDivide,
        "%" => Remainder,
        "<" => Less,
        r"\leq" => LessEqual,
        ">" => Greater,
        r"\geq" => GreaterEqual,
        ".." => Range,
        r"\o" => Concat,
        "@@" => Override,
        ":>" => SingletonMapping,
        _ => return None,
    };
    fast_binary_slot(kind)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct GlobalBinding<'ast, 'src> {
    pub(crate) constant: Option<Value>,
    pub(crate) operator: Option<OperatorClosure<'ast, 'src>>,
    pub(crate) is_pure: bool,
    pub(crate) pure_state_independent: bool,
    pub(crate) pure_state_op: bool,
    pub(crate) pure_cache: Option<crate::relation::direct_cache::PureOpCacheSpec>,
    pub(crate) pure_call: Option<crate::relation::direct_cache::PureCallSpec>,
}

impl Default for Environment<'_, '_> {
    fn default() -> Self {
        Self::new(ValueFrame::new())
    }
}

fn next_env_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ENV_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ENV_ID.fetch_add(1, Ordering::Relaxed)
}

impl<'ast, 'src> Environment<'ast, 'src> {
    /// Install the supplied constants and the predefined bindings.
    #[must_use]
    pub fn new(constants: ValueFrame) -> Self {
        let mut globals: FastHashMap<_, _> = constants
            .into_iter()
            .map(|(name, constant)| {
                (
                    name,
                    GlobalBinding {
                        constant: Some(constant),
                        operator: None,
                        is_pure: true,
                        pure_state_independent: true,
                        pure_state_op: false,
                        pure_cache: None,
                        pure_call: None,
                    },
                )
            })
            .collect();
        for &(name, builtin) in PREDEFINED {
            globals.entry(name.to_owned()).or_default().operator =
                Some(OperatorClosure::builtin(builtin));
        }
        Self {
            env_id: next_env_id(),
            globals,
            global_slots: Vec::new(),
            global_slot_by_name: FastHashMap::default(),
            const_slots: Vec::new(),
            variables: Arc::default(),
            resolved_names: Vec::new(),
            fast_binary: [None; 14],
        }
    }

    /// Returns a resolved operator, including an installed standard binding.
    #[must_use]
    pub fn operator(&self, name: &str) -> Option<&OperatorClosure<'ast, 'src>> {
        self.globals.get(canonical_symbol(name))?.operator.as_ref()
    }

    /// Install the computed value of a nullary global definition.
    pub fn cache_value(&mut self, name: String, value: Value) {
        if let Some(&slot) = self.global_slot_by_name.get(&name)
            && let Some(Some((_, binding))) = self.global_slots.get_mut(slot)
        {
            binding.constant = Some(value.clone());
        }
        self.globals.entry(name).or_default().constant = Some(value);
    }

    /// The finite value installed for a global binding.
    #[must_use]
    pub fn constant(&self, name: &str) -> Option<&Value> {
        self.globals.get(name)?.constant.as_ref()
    }

    /// Install or replace a named operator definition.
    #[must_use]
    pub fn with_operator(
        mut self,
        name: impl Into<String>,
        closure: OperatorClosure<'ast, 'src>,
    ) -> Self {
        self.resolved_names.clear();
        let name = name.into();
        let canonical = canonical_symbol(&name);
        let key = if canonical == name {
            name
        } else {
            canonical.to_owned()
        };
        if let Some(slot) = fast_binary_slot_for_name(&key) {
            self.fast_binary[slot] = match closure.target {
                Target::Builtin(builtin) => Some(builtin),
                _ => None,
            };
        }
        self.globals.entry(key).or_default().operator = Some(closure);
        self
    }

    /// Declares state names so a compiler can distinguish unassigned
    /// variables from unknown names when it supplies partial frames.
    #[must_use]
    pub fn with_variables<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.resolved_names.clear();
        Arc::make_mut(&mut self.variables).extend(names.into_iter().map(Into::into));
        self
    }

    /// Installs the supported bindings of a standard module. An existing
    /// lexical or module binding still resolves to its own definition.
    #[must_use]
    pub fn with_standard(mut self, module: StandardModule) -> Self {
        self.resolved_names.clear();
        if module == StandardModule::Integers {
            self = self.with_standard(StandardModule::Naturals);
        }
        for &(name, builtin) in module.bindings() {
            let entry = self.globals.entry(name.to_owned()).or_default();
            if entry.operator.is_none() {
                entry.operator = Some(OperatorClosure::builtin(builtin));
                if let Some(slot) = fast_binary_slot_for_name(name) {
                    self.fast_binary[slot] = Some(builtin);
                }
            }
        }
        self
    }

    pub(crate) const fn fast_binary(&self, kind: OperatorKind) -> Option<Builtin> {
        match fast_binary_slot(kind) {
            Some(slot) => self.fast_binary[slot],
            None => None,
        }
    }

    /// Returns the built-in binary `OperatorKind` if `name` resolves directly
    /// to a standard `Builtin::Binary` operator in the global environment.
    #[must_use]
    pub fn builtin_binary_op(&self, name: &str) -> Option<OperatorKind> {
        let entry = self.globals.get(name)?;
        match entry.operator.as_ref()?.target {
            Target::Builtin(Builtin::Binary(kind)) => Some(kind),
            _ => None,
        }
    }

    /// Whether `name` resolves directly to a pure (side-effect-free) built-in
    /// operator in the global environment.
    #[must_use]
    pub fn is_pure_builtin(&self, name: &str) -> bool {
        let Some(op) = self.globals.get(name).and_then(|e| e.operator.as_ref()) else {
            return false;
        };
        matches!(
            op.target,
            Target::Builtin(
                Builtin::Boolean
                    | Builtin::String
                    | Builtin::Nat
                    | Builtin::Int
                    | Builtin::Cardinality
                    | Builtin::IsFiniteSet
                    | Builtin::Len
                    | Builtin::Head
                    | Builtin::Tail
                    | Builtin::Append
                    | Builtin::SubSeq
                    | Builtin::Seq
                    | Builtin::Permutations
                    | Builtin::TlcEval
                    | Builtin::Binary(_)
                    | Builtin::Unary(_)
                    | Builtin::Negate
            )
        )
    }

    /// Register borrowed state declaration names for indexed `UNCHANGED` reads.
    ///
    /// Register after installing variables and globals. Each name is matched
    /// against the current schema and must have no global binding. An expression
    /// can use its slot hint when it borrows the same name and evaluation uses
    /// the matching compact frames with no lexical shadow.
    #[must_use]
    pub fn with_resolved_state_names(mut self, names: impl IntoIterator<Item = &'src str>) -> Self {
        self.resolved_names.clear();
        for name in names {
            if self.lookup(None, name).is_none()
                && let Some(slot) = self.variables.slot(name)
            {
                if self.resolved_names.len() <= slot {
                    self.resolved_names.resize(slot + 1, None);
                }
                self.resolved_names[slot] = Some(name);
            }
        }
        self
    }

    pub(crate) fn matches_state_read(&self, name: &str, slot: usize) -> bool {
        self.resolved_names
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|&registered| std::ptr::eq(registered, name))
    }

    /// Register borrowed global declaration names by declaration slot for
    /// direct indexed global lookups without hashing.
    #[must_use]
    pub fn with_resolved_global_slots(
        mut self,
        slots: impl IntoIterator<Item = (usize, &'src str)>,
    ) -> Self {
        self.global_slots.clear();
        self.global_slot_by_name.clear();
        let mut populated = Vec::new();
        for (slot, name) in slots {
            let Some(binding) = self.globals.get(name).cloned() else {
                continue;
            };
            if self.global_slots.len() <= slot {
                self.global_slots.resize_with(slot + 1, || None);
            }
            self.global_slots[slot] = Some((name, binding));
            self.global_slot_by_name.insert(name.to_owned(), slot);
            populated.push(slot);
        }
        for slot in populated {
            let analysis = self
                .global_slots
                .get(slot)
                .and_then(Option::as_ref)
                .and_then(|(_, b)| {
                    b.constant.is_none().then_some(())?;
                    let closure = b.operator.as_ref()?;
                    let (pure_state_op, pure_cache) =
                        crate::relation::direct_cache::analyze_pure_state_op(closure, &self);
                    let (is_pure, pure_state_independent, pure_call) =
                        crate::relation::direct_cache::analyze_pure_call_op(closure, &self);
                    Some((
                        is_pure,
                        pure_state_independent,
                        pure_state_op,
                        pure_cache,
                        pure_call,
                    ))
                });
            if let Some((is_pure, pure_state_independent, pure_state_op, pure_cache, pure_call)) =
                analysis
                && let Some(Some((_, binding))) = self.global_slots.get_mut(slot)
            {
                binding.is_pure = is_pure;
                binding.pure_state_independent = pure_state_independent;
                binding.pure_state_op = pure_state_op;
                binding.pure_cache = pure_cache;
                binding.pure_call = pure_call;
            }
        }
        self
    }

    pub(crate) fn global_slot(
        &self,
        name: &str,
        slot: usize,
    ) -> Option<&GlobalBinding<'ast, 'src>> {
        let (registered, binding) = self.global_slots.get(slot)?.as_ref()?;
        (std::ptr::eq(*registered, name) || *registered == name).then_some(binding)
    }

    pub(crate) fn global_slot_by_name_entry(
        &self,
        name: &str,
    ) -> Option<(usize, &GlobalBinding<'ast, 'src>)> {
        let &slot = self.global_slot_by_name.get(name)?;
        let (_, binding) = self.global_slots.get(slot)?.as_ref()?;
        Some((slot, binding))
    }

    /// Install pre-evaluated constant literals indexed by `ExprKind::ConstSlot`.
    #[must_use]
    pub fn with_const_slots(mut self, slots: Vec<Value>) -> Self {
        self.const_slots = slots;
        self
    }

    /// Return the pre-evaluated constant literal at `slot`, if present.
    #[must_use]
    pub fn const_slot(&self, slot: usize) -> Option<&Value> {
        self.const_slots.get(slot)
    }

    /// Return all pre-evaluated constant literals in slot order.
    #[must_use]
    pub fn const_slots(&self) -> &[Value] {
        &self.const_slots
    }

    /// Return the sorted declared state variable names in slot order.
    #[must_use]
    pub fn variable_names(&self) -> &[String] {
        self.variables.names()
    }

    /// Return the compact slot index for state variable `name`, if declared.
    #[must_use]
    pub fn variable_slot(&self, name: &str) -> Option<usize> {
        self.variables.slot(name)
    }

    /// Return the resolved global operator definition at `slot` (or by `name`)
    /// when it is a scope-free user definition with resolved formal parameters.
    #[must_use]
    pub fn resolved_definition(
        &self,
        name: &str,
        slot: Option<usize>,
    ) -> Option<(&'ast [Parameter<'src>], &'ast Expr<'src>)> {
        let binding = slot
            .and_then(|s| self.global_slot(name, s))
            .or_else(|| self.globals.get(canonical_symbol(name)))?;
        if binding.constant.is_some() {
            return None;
        }
        let op = binding.operator.as_ref()?;
        if !op.scope.is_empty() {
            return None;
        }
        match op.target {
            Target::Definition {
                parameters: Parameters::Resolved(params),
                body,
            } => Some((params, body)),
            _ => None,
        }
    }

    /// Whether `name` (or `slot`) resolves to a constant or built-in operator
    /// that is already carried over by `clone_constants_and_builtins`.
    #[must_use]
    pub fn is_constant_or_builtin(&self, name: &str, slot: Option<usize>) -> bool {
        let Some(binding) = slot
            .and_then(|s| self.global_slot(name, s))
            .or_else(|| self.globals.get(canonical_symbol(name)))
        else {
            return false;
        };
        binding.constant.is_some()
            || binding
                .operator
                .as_ref()
                .is_some_and(|op| matches!(op.target, Target::Builtin(_)))
    }

    /// Clone all cached constant values, built-in operators, and constant slots
    /// into a fresh environment for a rewritten AST lifetime.
    #[must_use]
    pub fn clone_constants_and_builtins<'new_ast, 'new_src>(
        &self,
    ) -> Environment<'new_ast, 'new_src> {
        let globals: FastHashMap<String, GlobalBinding<'new_ast, 'new_src>> = self
            .globals
            .iter()
            .filter_map(|(name, binding)| {
                let builtin_op = binding.operator.as_ref().and_then(|op| match op.target {
                    Target::Builtin(builtin) => Some(OperatorClosure::builtin(builtin)),
                    _ => None,
                });
                (binding.constant.is_some() || builtin_op.is_some()).then(|| {
                    (
                        name.clone(),
                        GlobalBinding {
                            constant: binding.constant.clone(),
                            operator: builtin_op,
                            is_pure: binding.is_pure,
                            pure_state_independent: binding.pure_state_independent,
                            pure_state_op: false,
                            pure_cache: None,
                            pure_call: None,
                        },
                    )
                })
            })
            .collect();
        Environment {
            env_id: next_env_id(),
            globals,
            global_slots: Vec::new(),
            global_slot_by_name: FastHashMap::default(),
            const_slots: self.const_slots.clone(),
            variables: Arc::default(),
            resolved_names: Vec::new(),
            fast_binary: self.fast_binary,
        }
    }
}

/// Attached packed dictionary-ID row slice matching `Context::current()`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PackedRow<'frame> {
    /// 8-bit dictionary IDs per state slot.
    U8(&'frame [u8]),
    /// 16-bit dictionary IDs per state slot.
    U16(&'frame [u16]),
}

impl PackedRow<'_> {
    /// Return the dictionary ID at `slot` as `usize`, if in bounds.
    #[inline]
    pub(crate) fn get_id(self, slot: usize) -> Option<usize> {
        match self {
            Self::U8(row) => row.get(slot).map(|&id| usize::from(id)),
            Self::U16(row) => row.get(slot).map(|&id| usize::from(id)),
        }
    }
}

/// The resolved bindings and state frames for one invocation.
#[derive(Clone, Copy, Debug)]
pub struct Context<'frame, 'ast, 'src> {
    pub(crate) environment: &'frame Environment<'ast, 'src>,
    current: &'frame ValueFrame,
    pub(crate) next: Option<&'frame ValueFrame>,
    packed_row: Option<(u64, PackedRow<'frame>)>,
}

impl<'frame, 'ast, 'src> Context<'frame, 'ast, 'src> {
    /// Bind a current state or partial frame for an initial-state expression.
    #[must_use]
    pub const fn new(
        environment: &'frame Environment<'ast, 'src>,
        current: &'frame ValueFrame,
    ) -> Self {
        Self {
            environment,
            current,
            next: None,
            packed_row: None,
        }
    }

    /// Active current-state frame.
    #[inline]
    pub(crate) const fn current(&self) -> &'frame ValueFrame {
        self.current
    }

    /// Attached packed dictionary-ID row matching `current()`, if any.
    #[inline]
    pub(crate) const fn packed_row(&self) -> Option<(u64, PackedRow<'frame>)> {
        self.packed_row
    }

    /// Supply the next-state frame for primed reads.
    #[must_use]
    pub const fn with_next(mut self, next: &'frame ValueFrame) -> Self {
        self.next = Some(next);
        self
    }

    /// Attach the current state's packed `u8` dictionary-ID row `(packer_id, row)`
    /// so pure transition and operator caches can key directly on packed bytes.
    #[must_use]
    pub const fn with_packed_row(mut self, packer_id: u64, row: &'frame [u8]) -> Self {
        self.packed_row = Some((packer_id, PackedRow::U8(row)));
        self
    }

    /// Attach the current state's packed `u16` dictionary-ID row `(packer_id, row)`
    /// so pure transition and operator caches can key directly on 16-bit IDs.
    #[must_use]
    pub const fn with_packed_row_u16(mut self, packer_id: u64, row: &'frame [u16]) -> Self {
        self.packed_row = Some((packer_id, PackedRow::U16(row)));
        self
    }

    /// Drop any bound next-state frame while preserving `current` and `packed_row`.
    #[must_use]
    pub(crate) const fn without_next(mut self) -> Self {
        self.next = None;
        self
    }

    /// Replace `current` and drop any attached `packed_row` so packed cache keys
    /// cannot drift from the active state frame.
    #[must_use]
    pub(crate) const fn with_current(mut self, current: &'frame ValueFrame) -> Self {
        self.current = current;
        self.packed_row = None;
        self
    }
}

#[derive(Clone, Debug, Default)]
/// Captures lexical bindings independently of the current and next state.
pub struct Scope<'ast, 'src>(pub(crate) Option<Arc<ScopeFrame<'ast, 'src>>>);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct BindingId(pub(crate) u64, pub(crate) usize);

const BINDING_ID_BLOCK: u64 = 65_536;
static NEXT_BINDING_BLOCK: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_binding_instance() -> u64 {
    crate::worker_caches::with(|caches| {
        let cell = &caches.local_binding_id;
        let (mut next, mut limit) = cell.get();
        if next >= limit {
            let base = NEXT_BINDING_BLOCK.fetch_add(BINDING_ID_BLOCK, Ordering::Relaxed);
            next = base;
            limit = base.wrapping_add(BINDING_ID_BLOCK);
        }
        cell.set((next.wrapping_add(1), limit));
        next
    })
}

impl BindingId {
    pub(crate) fn fresh() -> Self {
        Self(next_binding_instance(), 0)
    }
}

#[derive(Debug)]
pub(crate) enum ScopeBindings<'ast, 'src> {
    Empty,
    One(&'src str, Binding<'ast, 'src>),
    Many(Box<[(&'src str, Binding<'ast, 'src>)]>),
}

#[inline]
pub(crate) fn name_mask_bit(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let len = bytes.len();
    let first = bytes.first().copied().map_or(0, usize::from);
    let last = bytes.last().copied().map_or(0, usize::from);
    let hash = (len.wrapping_mul(31) ^ first.wrapping_mul(17) ^ last) & 63;
    1_u64 << hash
}

#[derive(Debug)]
pub(crate) struct ScopeFrame<'ast, 'src> {
    pub(crate) parent: Scope<'ast, 'src>,
    pub(crate) bindings: ScopeBindings<'ast, 'src>,
    pub(crate) locals: Option<Locals<'ast, 'src>>,
    pub(crate) names_mask: u64,
}

#[derive(Debug)]
pub(crate) enum Binding<'ast, 'src> {
    Value(Value),
    Data(Datum<'ast, 'src>),
    Operator(OperatorClosure<'ast, 'src>),
    Expression {
        expr: &'ast Expr<'src>,
        scope: Scope<'ast, 'src>,
        id: BindingId,
    },
}

impl<'ast, 'src> From<Argument<'ast, 'src>> for Binding<'ast, 'src> {
    fn from(argument: Argument<'ast, 'src>) -> Self {
        match argument {
            Argument::Value(value) => Self::Value(value),
            Argument::Operator(closure) => Self::Operator(closure),
        }
    }
}

impl<'ast, 'src> Scope<'ast, 'src> {
    /// Whether this lexical scope has no captured frames or bindings.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    pub(crate) fn is_single_value_binding(&self, name: &str) -> bool {
        let Some(frame) = &self.0 else {
            return false;
        };
        frame.parent.0.is_none()
            && frame.locals.is_none()
            && matches!(
                &frame.bindings,
                ScopeBindings::One(bound, Binding::Value(_)) if *bound == name
            )
    }

    pub(crate) fn names_mask(&self) -> u64 {
        self.0.as_ref().map_or(0, |frame| frame.names_mask)
    }

    pub(crate) fn extend_one(&self, name: &'src str, binding: Binding<'ast, 'src>) -> Self {
        let names_mask = self.names_mask() | name_mask_bit(name);
        Self(Some(Arc::new(ScopeFrame {
            parent: self.clone(),
            bindings: ScopeBindings::One(name, binding),
            locals: None,
            names_mask,
        })))
    }

    /// Replace the value of a uniquely-owned top single-binding frame in place,
    /// falling back to allocating a fresh frame if the current one is shared.
    #[inline]
    pub(crate) fn set_one_value(&mut self, name: &'src str, value: Value) {
        if let Some(arc) = self.0.as_mut()
            && let Some(frame) = Arc::get_mut(arc)
            && let ScopeBindings::One(bound, Binding::Value(slot)) = &mut frame.bindings
            && *bound == name
        {
            *slot = value;
            return;
        }
        let parent = self.0.as_ref().map_or_default(|frame| frame.parent.clone());
        *self = parent.extend_one(name, Binding::Value(value));
    }

    pub(crate) fn identity_addr(&self) -> usize {
        self.0.as_ref().map_or(0, |frame| Arc::as_ptr(frame).addr())
    }

    /// Whether `self` and `other` contain only pure `Binding::Value` entries
    /// (no local `LET` definitions, operator closures, or deferred expressions)
    /// and bind the exact same set of names to equal values.
    pub(crate) fn same_value_bindings(
        &self,
        other: &Self,
        native: diodor_values::Native<'_>,
    ) -> bool {
        if self.is_empty() && other.is_empty() {
            return true;
        }
        if self.names_mask() != other.names_mask() {
            return false;
        }
        let Some(lhs) = self.collect_value_bindings() else {
            return false;
        };
        let Some(rhs) = other.collect_value_bindings() else {
            return false;
        };
        if lhs.len() != rhs.len() {
            return false;
        }
        lhs.iter().all(|(name, v1)| {
            rhs.iter()
                .find(|(n2, _)| n2 == name)
                .is_some_and(|(_, v2)| {
                    v1.same_representation(v2) || native.eq(v1, v2).unwrap_or(false)
                })
        })
    }

    fn collect_value_bindings(&self) -> Option<Vec<(&'src str, &Value)>> {
        let mut out: Vec<(&'src str, &Value)> = Vec::new();
        let mut cur = self.0.as_ref();
        while let Some(frame) = cur {
            if frame.locals.is_some() {
                return None;
            }
            match &frame.bindings {
                ScopeBindings::Empty => {}
                ScopeBindings::One(name, Binding::Value(val)) => {
                    if !out.iter().any(|(existing, _)| existing == name) {
                        out.push((*name, val));
                    }
                }
                ScopeBindings::One(..) => return None,
                ScopeBindings::Many(entries) => {
                    for (name, binding) in entries {
                        let Binding::Value(val) = binding else {
                            return None;
                        };
                        if !out.iter().any(|(existing, _)| existing == name) {
                            out.push((*name, val));
                        }
                    }
                }
            }
            cur = frame.parent.0.as_ref();
        }
        Some(out)
    }

    /// Visit every lexical binding from innermost to outermost (`Some(binding)` for
    /// value/operator bindings, `None` for local `LET` definition names).
    /// Returning `false` aborts the walk.
    pub(crate) fn visit_bindings(
        &self,
        mut visit: impl FnMut(&'src str, Option<&Binding<'ast, 'src>>) -> bool,
    ) -> bool {
        let mut cur = self.0.as_ref();
        while let Some(frame) = cur {
            if let Some(defs) = &frame.locals {
                for def in defs.visible_defs() {
                    let diodor_syntax::LocalDefinitionKind::Operator {
                        name: OperatorName::Named(n),
                        ..
                    } = &def.kind
                    else {
                        return false;
                    };
                    if !visit(n.text, None) {
                        return false;
                    }
                }
            }
            let ok = match &frame.bindings {
                ScopeBindings::Empty => true,
                ScopeBindings::One(name, binding) => visit(name, Some(binding)),
                ScopeBindings::Many(entries) => entries.iter().all(|(n, b)| visit(n, Some(b))),
            };
            if !ok {
                return false;
            }
            cur = frame.parent.0.as_ref();
        }
        true
    }

    pub(crate) fn all_names_in(&self, allowed: &[&str]) -> bool {
        let mut cur = self.0.as_ref();
        while let Some(frame) = cur {
            if frame.locals.is_some() {
                return false;
            }
            let ok = match &frame.bindings {
                ScopeBindings::Empty => true,
                ScopeBindings::One(name, _) => allowed.contains(name),
                ScopeBindings::Many(items) => items.iter().all(|(n, _)| allowed.contains(n)),
            };
            if !ok {
                return false;
            }
            cur = frame.parent.0.as_ref();
        }
        true
    }

    pub(crate) fn extend(
        &self,
        bindings: impl IntoIterator<Item = (&'src str, Binding<'ast, 'src>)>,
    ) -> Self {
        let mut iter = bindings.into_iter();
        let Some(first) = iter.next() else {
            return self.clone();
        };
        let Some(second) = iter.next() else {
            return self.extend_one(first.0, first.1);
        };
        let mut all = Vec::with_capacity(iter.size_hint().0.saturating_add(2));
        let mut names_mask = self.names_mask() | name_mask_bit(first.0) | name_mask_bit(second.0);
        all.push(first);
        all.push(second);
        for (name, binding) in iter {
            names_mask |= name_mask_bit(name);
            all.push((name, binding));
        }
        Self(Some(Arc::new(ScopeFrame {
            parent: self.clone(),
            bindings: ScopeBindings::Many(all.into_boxed_slice()),
            locals: None,
            names_mask,
        })))
    }
}

/// A built-in infinite domain that supports membership without enumeration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SymbolicSet {
    /// The integer domain `Int`.
    Int,
    /// The nonnegative integer domain `Nat`.
    Nat,
    /// The string domain `STRING`.
    String,
}

#[derive(Clone, Debug)]
pub(crate) enum Datum<'ast, 'src> {
    Finite(Value),
    Symbolic {
        domain: SymbolicSet,
        // Keep nested differences in order so membership uses each set's native comparisons.
        exclusions: Vec<Value>,
    },
    Deferred(Arc<Deferred<'ast, 'src>>),
}

impl From<SymbolicSet> for Datum<'_, '_> {
    fn from(domain: SymbolicSet) -> Self {
        Self::Symbolic {
            domain,
            exclusions: Vec::new(),
        }
    }
}

impl From<Value> for Datum<'_, '_> {
    fn from(value: Value) -> Self {
        Self::Finite(value)
    }
}
