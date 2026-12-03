//! Compile the temporal part of a bound model and label concrete frames for
//! either of the finite temporal kernel's entry points.

mod compile;

use diodor_eval::{
    AngleWitness, Context, Environment, EvalError, Evaluator, ScopedExpression, ValueFrame,
};
use diodor_syntax::{Expr, FairnessKind, Span};
use diodor_temporal::{
    ActionId, Edge, EdgeAtomId, EdgeId, EdgeKind, Fairness, Formula, State, StateAtomId, StateId,
};
use diodor_values::Native;

use crate::{DeclarationId, Selection};

/// Classification by the binder's selected property constituents.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PropertyClass {
    /// Safety checks on constants, initial states, or reached states.
    StateSafety,
    /// Only action checks.
    ActionSafety,
    /// Both action checks and constant or state checks.
    MixedSafety,
    /// At least one constituent requires temporal checking.
    ProperTemporal,
}

/// A configured property prepared for the temporal kernel.
#[derive(Debug)]
pub struct CompiledProperty<'m, 'a, 'p> {
    /// The original selection, including the configured name.
    pub selection: &'m Selection<'a, 'p>,
    /// Classification of the bound constituents.
    pub class: PropertyClass,
    /// The full selected expression before applying `SPECIFICATION` assumptions.
    pub formula: Formula,
}

/// A lowered expression with its source identity and instantiated scope.
#[derive(Clone, Debug)]
pub struct SourceExpression<'a, 'p> {
    /// Declaration containing the expression.
    pub owner: DeclarationId,
    /// Expression and its evaluator scope.
    pub term: ScopedExpression<'a, 'p>,
}

/// One Boolean column in the graph's state labels.
#[derive(Debug)]
pub struct StateAtom<'a, 'p> {
    /// Column ID in this compilation.
    pub id: StateAtomId,
    /// Input used to compute the column.
    pub input: StateInput<'a, 'p>,
}

/// How to evaluate a state atom on a concrete frame.
#[derive(Debug)]
pub enum StateInput<'a, 'p> {
    /// Evaluate a scoped state predicate.
    Predicate(SourceExpression<'a, 'p>),
    /// Test whether the fairness action has an enabled nonstuttering step.
    Enabled(ActionId),
}

/// One Boolean column in the graph's edge labels.
#[derive(Debug)]
pub struct EdgeAtom<'a, 'p> {
    /// Column ID in this compilation.
    pub id: EdgeAtomId,
    /// Input used to compute the column.
    pub input: EdgeInput<'a, 'p>,
}

/// How to evaluate an edge atom on a concrete frame pair.
#[derive(Debug)]
pub enum EdgeInput<'a, 'p> {
    /// Evaluate a scoped action predicate.
    Predicate(SourceExpression<'a, 'p>),
    /// Test whether the pair takes the fairness action and changes its subscript.
    Taken(ActionId),
}

/// Scoped action and subscript used to compute fairness labels.
#[derive(Debug)]
pub struct FairnessInput<'a, 'p> {
    /// Fairness action ID in this compilation.
    pub id: ActionId,
    /// Weak or strong fairness applied to the action.
    pub kind: FairnessKind,
    /// Range of the source fairness expression.
    pub span: Span,
    /// Scoped action expression.
    pub action: SourceExpression<'a, 'p>,
    /// Shares the action's lexical scope and source owner.
    pub subscript: &'a Expr<'p>,
}

/// A configuration-local set of formulas and graph columns. Atom and action
/// IDs are stable within this compilation, in slice order.
#[derive(Debug)]
pub struct CompiledTemporal<'m, 'a, 'p, 'order> {
    native: Native<'order>,
    environment: &'m Environment<'a, 'p>,
    properties: Vec<CompiledProperty<'m, 'a, 'p>>,
    assumptions: Vec<Formula>,
    fairness: Vec<Fairness>,
    state_atoms: Vec<StateAtom<'a, 'p>>,
    compiled_state_atoms: Vec<Option<diodor_eval::vm::VmProgram>>,
    edge_atoms: Vec<EdgeAtom<'a, 'p>>,
    fairness_inputs: Vec<FairnessInput<'a, 'p>>,
    compiled_fairness: Vec<Option<(diodor_eval::relation::CompiledNext<'a, 'p>, bool)>>,
    fairness_next_ordinals: Vec<Option<(usize, Span)>>,
}

impl<'m, 'a, 'p, 'n> CompiledTemporal<'m, 'a, 'p, 'n> {
    /// Compiled properties in configuration order.
    #[must_use]
    pub fn properties(&self) -> &[CompiledProperty<'m, 'a, 'p>] {
        &self.properties
    }

    /// Residual `SPECIFICATION` conjuncts. The graph provider handles the
    /// initial predicate and selected boxed next relation.
    #[must_use]
    pub fn assumptions(&self) -> &[Formula] {
        &self.assumptions
    }

    /// Unconditional `SPECIFICATION` fairness. Pass this slice alongside
    /// [`Self::goal`] to the kernel. Fairness inside formulas uses their atoms.
    #[must_use]
    pub fn fairness(&self) -> &[Fairness] {
        &self.fairness
    }

    /// State label inputs in column order.
    #[must_use]
    pub fn state_atoms(&self) -> &[StateAtom<'a, 'p>] {
        &self.state_atoms
    }

    /// Edge label inputs in column order.
    #[must_use]
    pub fn edge_atoms(&self) -> &[EdgeAtom<'a, 'p>] {
        &self.edge_atoms
    }

    /// Inputs for enabledness and action-taken labels in action ID order.
    #[must_use]
    pub fn fairness_inputs(&self) -> &[FairnessInput<'a, 'p>] {
        &self.fairness_inputs
    }

    /// For each fairness input whose action matches a unique `CompiledNext`
    /// action `(ordinal, span)` with an all-variable subscript and no state/
    /// action constraints or reductions, returns `Some((ordinal, span))`.
    #[must_use]
    pub fn fairness_next_ordinals(&self) -> &[Option<(usize, Span)>] {
        &self.fairness_next_ordinals
    }

    /// Wrap this compilation's property in the residual `SPECIFICATION`
    /// antecedent. Use the raw formula for property truth without assumptions.
    #[must_use]
    pub fn goal(&self, property: &CompiledProperty<'m, 'a, 'p>) -> Formula {
        if self.assumptions.is_empty() {
            property.formula.clone()
        } else {
            Formula::Implies(
                Box::new(Formula::And(self.assumptions.clone())),
                Box::new(property.formula.clone()),
            )
        }
    }

    /// Compare a concrete next-state frame against a deterministic witness target
    /// using this compilation's native equality.
    ///
    /// # Errors
    ///
    /// Returns a native value comparison error if any slot values are incomparable.
    pub fn matches_unique_target(
        &self,
        next: &ValueFrame,
        target: &ValueFrame,
    ) -> Result<bool, diodor_values::ValueError> {
        frames_native_eq(self.native, next, target)
    }

    /// Label a concrete state with predicate and constructive enabledness
    /// values. The supplied IDs and frames can come from any graph provider.
    ///
    /// # Errors
    ///
    /// Propagates the first enabledness evaluation error, then the first
    /// state predicate error if enabledness evaluation succeeds.
    pub fn evaluate_state(&self, id: StateId, current: &ValueFrame) -> Result<State, EvalError> {
        let mut evaluator = Evaluator::new(self.native);
        let context = Context::new(self.environment, current);
        let enabled = self
            .fairness_inputs
            .iter()
            .map(|input| {
                evaluator.scoped_angle_enabled(&input.action.term, input.subscript, context)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let atoms = self
            .state_atoms
            .iter()
            .map(|atom| match &atom.input {
                StateInput::Predicate(input) => evaluator.scoped_predicate(&input.term, context),
                StateInput::Enabled(id) => Ok(enabled[action_index(*id)]),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(State { id, atoms, enabled })
    }

    /// Label a concrete state and retain per-action deterministic witnesses so
    /// outgoing edge labeling can match unique targets directly.
    ///
    /// # Errors
    ///
    /// Propagates the first enabledness evaluation error, then the first
    /// state predicate error if enabledness evaluation succeeds.
    pub fn evaluate_state_with_witnesses(
        &self,
        id: StateId,
        current: &ValueFrame,
    ) -> Result<(State, Vec<AngleWitness>), EvalError> {
        let mut evaluator = None;
        let context = Context::new(self.environment, current);
        let mut witnesses = Vec::with_capacity(self.fairness_inputs.len());
        for (idx, input) in self.fairness_inputs.iter().enumerate() {
            let witness = if let Some(Some((compiled, all_vars))) = self.compiled_fairness.get(idx)
            {
                diodor_eval::relation::Relation::new(self.native).speculate_direct_witness(
                    compiled,
                    input.subscript,
                    *all_vars,
                    context,
                )?
            } else {
                let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                eval.scoped_angle_enabled_witness(&input.action.term, input.subscript, context)?
            };
            witnesses.push(witness);
        }
        let enabled: Vec<bool> = witnesses.iter().map(AngleWitness::is_enabled).collect();
        let atoms = self.evaluate_state_atoms_fast(current, &enabled, &mut evaluator)?;
        Ok((State { id, atoms, enabled }, witnesses))
    }

    /// Label a concrete state, reusing any precomputed [`HashedWitness`]es
    /// (for example harvested from concrete BFS edges) and evaluating only the
    /// remaining fairness actions.
    ///
    /// # Errors
    ///
    /// Propagates the first enabledness evaluation error, then the first
    /// state predicate error if enabledness evaluation succeeds.
    pub fn evaluate_state_with_prefilled_hashed_witnesses(
        &self,
        id: StateId,
        current: &ValueFrame,
        prefilled: &[Option<HashedWitness>],
    ) -> Result<(State, Vec<HashedWitness>), EvalError> {
        let mut evaluator = None;
        let context = Context::new(self.environment, current);
        let mut witnesses = Vec::with_capacity(self.fairness_inputs.len());
        for (idx, input) in self.fairness_inputs.iter().enumerate() {
            if let Some(Some(cached)) = prefilled.get(idx) {
                witnesses.push(cached.clone());
                continue;
            }
            let witness = if let Some(Some((compiled, all_vars))) = self.compiled_fairness.get(idx)
            {
                diodor_eval::relation::Relation::new(self.native).speculate_direct_witness(
                    compiled,
                    input.subscript,
                    *all_vars,
                    context,
                )?
            } else {
                let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                eval.scoped_angle_enabled_witness(&input.action.term, input.subscript, context)?
            };
            witnesses.push(HashedWitness::from_angle(witness));
        }
        let enabled: Vec<bool> = witnesses.iter().map(HashedWitness::is_enabled).collect();
        let atoms = self.evaluate_state_atoms_fast(current, &enabled, &mut evaluator)?;
        Ok((State { id, atoms, enabled }, witnesses))
    }

    fn evaluate_state_atoms_fast(
        &self,
        current: &ValueFrame,
        enabled: &[bool],
        evaluator: &mut Option<Evaluator<'n>>,
    ) -> Result<Vec<bool>, EvalError> {
        let context = Context::new(self.environment, current);
        let current_slots = current.compact_slots();
        let vm_mode = diodor_eval::vm::vm_mode();
        let mut atoms = Vec::with_capacity(self.state_atoms.len());
        for (idx, atom) in self.state_atoms.iter().enumerate() {
            let value = match &atom.input {
                StateInput::Predicate(input) => {
                    if input.term.scope.is_empty()
                        && let diodor_syntax::ExprKind::StateRead { slot, .. } =
                            input.term.expression.kind
                        && let Some(b) = current_slots
                            .and_then(|slots| slots.get(slot))
                            .and_then(Option::as_ref)
                            .and_then(diodor_values::Value::as_bool)
                    {
                        b
                    } else if let (Some(slots), Some(Some(prog))) =
                        (current_slots, self.compiled_state_atoms.get(idx))
                    {
                        match vm_mode {
                            diodor_eval::vm::VmMode::On => {
                                if let Some(b) =
                                    diodor_eval::vm::eval_bool(prog, slots, None, self.native)
                                {
                                    b
                                } else {
                                    let eval = evaluator
                                        .get_or_insert_with(|| Evaluator::new(self.native));
                                    eval.scoped_predicate(&input.term, context)?
                                }
                            }
                            diodor_eval::vm::VmMode::Check => {
                                let vm_res =
                                    diodor_eval::vm::eval_bool(prog, slots, None, self.native);
                                let eval =
                                    evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                                let ast_res = eval.scoped_predicate(&input.term, context)?;
                                if let Some(vm_b) = vm_res {
                                    diodor_eval::vm::check_parity_bool(
                                        "temporal_state_atom",
                                        vm_b,
                                        ast_res,
                                    );
                                }
                                ast_res
                            }
                            diodor_eval::vm::VmMode::Off => {
                                let eval =
                                    evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                                eval.scoped_predicate(&input.term, context)?
                            }
                        }
                    } else {
                        let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                        eval.scoped_predicate(&input.term, context)?
                    }
                }
                StateInput::Enabled(id) => enabled[action_index(*id)],
            };
            atoms.push(value);
        }
        Ok(atoms)
    }

    /// Evaluate a single fairness action's enabledness witness on `current`.
    ///
    /// # Errors
    ///
    /// Propagates any evaluation error from the fairness action or subscript.
    pub fn evaluate_fairness_witness(
        &self,
        act_idx: usize,
        current: &ValueFrame,
    ) -> Result<AngleWitness, EvalError> {
        let context = Context::new(self.environment, current);
        let input = &self.fairness_inputs[act_idx];
        if let Some(Some((compiled, all_vars))) = self.compiled_fairness.get(act_idx) {
            diodor_eval::relation::Relation::new(self.native).speculate_direct_witness(
                compiled,
                input.subscript,
                *all_vars,
                context,
            )
        } else {
            let mut evaluator = Evaluator::new(self.native);
            evaluator.scoped_angle_enabled_witness(&input.action.term, input.subscript, context)
        }
    }

    /// Evaluate a single state-predicate atom on `current`, returning `None`
    /// if the atom is an `ENABLED` atom rather than a pure state predicate.
    #[must_use]
    pub fn evaluate_state_predicate_atom(
        &self,
        atom_idx: usize,
        current: &ValueFrame,
    ) -> Option<Result<bool, EvalError>> {
        let atom = self.state_atoms.get(atom_idx)?;
        let StateInput::Predicate(input) = &atom.input else {
            return None;
        };
        if input.term.scope.is_empty()
            && let diodor_syntax::ExprKind::StateRead { slot, .. } = input.term.expression.kind
            && let Some(b) = current
                .compact_slots()
                .and_then(|slots| slots.get(slot))
                .and_then(Option::as_ref)
                .and_then(diodor_values::Value::as_bool)
        {
            return Some(Ok(b));
        }
        let mut evaluator = Evaluator::new(self.native);
        let context = Context::new(self.environment, current);
        Some(evaluator.scoped_predicate(&input.term, context))
    }

    /// If `atom_idx` is an uncaptured `StateRead { slot }` or its boolean
    /// negation `~StateRead { slot }`, returns `Some((slot, negated))`.
    #[must_use]
    pub fn state_atom_bool_slot(&self, atom_idx: usize) -> Option<(usize, bool)> {
        let atom = self.state_atoms.get(atom_idx)?;
        let StateInput::Predicate(input) = &atom.input else {
            return None;
        };
        if !input.term.scope.is_empty() {
            return None;
        }
        let mut expr = input.term.expression;
        let mut negated = false;
        // bound: expression nesting depth is finite.
        loop {
            match &expr.kind {
                diodor_syntax::ExprKind::Group(inner) => expr = inner,
                diodor_syntax::ExprKind::Prefix { operator, operand }
                    if operator.kind == diodor_syntax::OperatorKind::Not =>
                {
                    negated = !negated;
                    expr = operand;
                }
                diodor_syntax::ExprKind::StateRead { slot, .. } => return Some((*slot, negated)),
                _ => return None,
            }
        }
    }

    /// If fairness action `act_idx` compiled to a single uncaptured
    /// deterministic `Direct` action whose subscript covers all variables,
    /// returns that action's unique AST identity token.
    #[must_use]
    pub fn fairness_direct_all_vars_identity(&self, act_idx: usize) -> Option<usize> {
        let (compiled, all_vars) = self.compiled_fairness.get(act_idx)?.as_ref()?;
        if !*all_vars {
            return None;
        }
        compiled.single_direct_identity()
    }

    /// Label the actual pair for an admitted edge. The edge kind is metadata.
    /// A self-loop can satisfy an action and still leave its subscript unchanged.
    ///
    /// # Errors
    ///
    /// Propagates the first action-taken evaluation error, then the first
    /// edge predicate error if fairness evaluation succeeds.
    pub fn evaluate_edge(
        &self,
        id: EdgeId,
        from: StateId,
        to: StateId,
        kind: EdgeKind,
        current: &ValueFrame,
        next: &ValueFrame,
    ) -> Result<Edge, EvalError> {
        let mut evaluator = Evaluator::new(self.native);
        let context = Context::new(self.environment, current).with_next(next);
        let taken = self
            .fairness_inputs
            .iter()
            .map(|input| evaluator.scoped_angle_taken(&input.action.term, input.subscript, context))
            .collect::<Result<Vec<_>, _>>()?;
        let atoms = self
            .edge_atoms
            .iter()
            .map(|atom| match &atom.input {
                EdgeInput::Predicate(input) => evaluator.scoped_predicate(&input.term, context),
                EdgeInput::Taken(id) => Ok(taken[action_index(*id)]),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Edge {
            id,
            from,
            to,
            kind,
            atoms,
            taken,
        })
    }

    /// Label an admitted edge using precomputed deterministic witnesses from
    /// [`Self::evaluate_state_with_witnesses`] when available.
    ///
    /// # Errors
    ///
    /// Propagates the first action-taken evaluation error, then the first
    /// edge predicate error if fairness evaluation succeeds.
    pub fn evaluate_edge_with_witnesses(
        &self,
        id: EdgeId,
        from: StateId,
        to: StateId,
        kind: EdgeKind,
        frames: (&ValueFrame, &ValueFrame),
        from_witnesses: &[AngleWitness],
    ) -> Result<Edge, EvalError> {
        let (current, next) = frames;
        let mut evaluator: Option<Evaluator<'_>> = None;
        let context = Context::new(self.environment, current).with_next(next);
        let mut taken = Vec::with_capacity(self.fairness_inputs.len());
        for (index, input) in self.fairness_inputs.iter().enumerate() {
            let is_taken = match from_witnesses.get(index) {
                Some(AngleWitness::Disabled) => false,
                Some(AngleWitness::Unique(target)) => {
                    if kind == EdgeKind::Stutter || from == to {
                        false
                    } else if let Ok(equal) = frames_native_eq(self.native, next, target) {
                        equal
                    } else {
                        let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                        eval.scoped_angle_taken(&input.action.term, input.subscript, context)?
                    }
                }
                Some(AngleWitness::Small(targets)) => {
                    if kind == EdgeKind::Stutter || from == to {
                        false
                    } else {
                        let mut matched = Some(false);
                        for target in targets {
                            match frames_native_eq(self.native, next, target) {
                                Ok(true) => {
                                    matched = Some(true);
                                    break;
                                }
                                Ok(false) => {}
                                Err(_) => {
                                    matched = None;
                                    break;
                                }
                            }
                        }
                        if let Some(equal) = matched {
                            equal
                        } else {
                            let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                            eval.scoped_angle_taken(&input.action.term, input.subscript, context)?
                        }
                    }
                }
                _ => {
                    let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                    eval.scoped_angle_taken(&input.action.term, input.subscript, context)?
                }
            };
            taken.push(is_taken);
        }
        let atoms = self.evaluate_edge_atoms(context, &taken, &mut evaluator)?;
        Ok(Edge {
            id,
            from,
            to,
            kind,
            atoms,
            taken,
        })
    }

    /// Label an admitted edge using pre-hashed deterministic witnesses and a
    /// precomputed target-state hash, rejecting mismatched unique targets in a
    /// single `u64` comparison before falling back to `frames_native_eq`.
    ///
    /// # Errors
    ///
    /// Propagates the first action-taken evaluation error, then the first
    /// edge predicate error if fairness evaluation succeeds.
    pub fn evaluate_edge_with_hashed_witnesses(
        &self,
        id: EdgeId,
        endpoints: (StateId, StateId, EdgeKind),
        frames: (&ValueFrame, &ValueFrame),
        next_hash: Option<u64>,
        from_witnesses: &[HashedWitness],
    ) -> Result<Edge, EvalError> {
        let (from, to, kind) = endpoints;
        let (current, next) = frames;
        let is_stutter = kind == EdgeKind::Stutter || from == to;
        let mut evaluator: Option<Evaluator<'_>> = None;
        let context = Context::new(self.environment, current).with_next(next);
        let mut taken = Vec::with_capacity(self.fairness_inputs.len());
        for (index, input) in self.fairness_inputs.iter().enumerate() {
            let is_taken = if let Some(matched) = from_witnesses
                .get(index)
                .and_then(|w| self.match_hashed_witness(w, is_stutter, next, next_hash))
            {
                matched
            } else {
                let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                eval.scoped_angle_taken(&input.action.term, input.subscript, context)?
            };
            taken.push(is_taken);
        }
        let atoms = self.evaluate_edge_atoms(context, &taken, &mut evaluator)?;
        Ok(Edge {
            id,
            from,
            to,
            kind,
            atoms,
            taken,
        })
    }

    fn match_hashed_witness(
        &self,
        witness: &HashedWitness,
        is_stutter: bool,
        next: &ValueFrame,
        next_hash: Option<u64>,
    ) -> Option<bool> {
        match witness {
            HashedWitness::Disabled => Some(false),
            HashedWitness::Unique { target, hash } => {
                if is_stutter || matches!((next_hash, *hash), (Some(nh), Some(th)) if nh != th) {
                    Some(false)
                } else {
                    frames_native_eq(self.native, next, target).ok()
                }
            }
            HashedWitness::Small(targets) => {
                if is_stutter {
                    return Some(false);
                }
                for (target, hash) in targets {
                    if matches!((next_hash, *hash), (Some(nh), Some(th)) if nh != th) {
                        continue;
                    }
                    match frames_native_eq(self.native, next, target) {
                        Ok(true) => return Some(true),
                        Ok(false) => {}
                        Err(_) => return None,
                    }
                }
                Some(false)
            }
            HashedWitness::Enabled => None,
        }
    }

    fn evaluate_edge_atoms(
        &self,
        context: Context<'_, 'a, 'p>,
        taken: &[bool],
        evaluator: &mut Option<Evaluator<'n>>,
    ) -> Result<Vec<bool>, EvalError> {
        if self.edge_atoms.is_empty() {
            return Ok(Vec::new());
        }
        self.edge_atoms
            .iter()
            .map(|atom| match &atom.input {
                EdgeInput::Predicate(input) => {
                    let eval = evaluator.get_or_insert_with(|| Evaluator::new(self.native));
                    eval.scoped_predicate(&input.term, context)
                }
                EdgeInput::Taken(id) => Ok(taken[action_index(*id)]),
            })
            .collect()
    }
}

/// Pre-hashed deterministic witness for fast outgoing-edge fairness matching.
#[derive(Clone, Debug)]
pub enum HashedWitness {
    /// The fairness action is disabled in the source state.
    Disabled,
    /// The fairness action is enabled with non-unique or fallback targets.
    Enabled,
    /// The fairness action has a unique target state with an optional extensional hash.
    Unique {
        /// The unique target state frame.
        target: ValueFrame,
        /// Extensional hash of `target`'s compact slots, if complete.
        hash: Option<u64>,
    },
    /// The fairness action has a small complete set of target states with optional hashes.
    Small(Vec<(ValueFrame, Option<u64>)>),
}

impl HashedWitness {
    /// Convert a raw [`AngleWitness`] into a [`HashedWitness`], hashing any unique target once.
    #[must_use]
    pub fn from_angle(witness: AngleWitness) -> Self {
        match witness {
            AngleWitness::Disabled => Self::Disabled,
            AngleWitness::Enabled => Self::Enabled,
            AngleWitness::Unique(target) => {
                let hash = hash_frame(&target);
                Self::Unique { target, hash }
            }
            AngleWitness::Small(targets) => Self::Small(
                targets
                    .into_iter()
                    .map(|target| {
                        let hash = hash_frame(&target);
                        (target, hash)
                    })
                    .collect(),
            ),
        }
    }

    /// Returns whether the fairness action is enabled in the source state.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }
}

/// Compute an extensional `u64` hash over a complete compact [`ValueFrame`].
#[must_use]
pub fn hash_frame(frame: &ValueFrame) -> Option<u64> {
    let slots = frame.compact_slots()?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for slot in slots {
        let val = slot.as_ref()?;
        hash ^= diodor_values::fast_hash_value(val);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    Some(hash)
}

fn frames_native_eq(
    native: Native<'_>,
    left: &ValueFrame,
    right: &ValueFrame,
) -> Result<bool, diodor_values::ValueError> {
    if let (Some(a), Some(b)) = (left.compact_slots(), right.compact_slots())
        && a.len() == b.len()
    {
        for (av, bv) in a.iter().zip(b.iter()) {
            match (av, bv) {
                (Some(x), Some(y)) => {
                    if !native.eq(x, y)? {
                        return Ok(false);
                    }
                }
                (None, None) => {}
                _ => return Ok(false),
            }
        }
        return Ok(true);
    }
    if left.len() != right.len() {
        return Ok(false);
    }
    for ((ak, av), (bk, bv)) in left.iter().zip(right.iter()) {
        if ak != bk || !native.eq(av, bv)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn action_index(id: ActionId) -> usize {
    usize::try_from(id.0).expect("compiled action IDs originate as vector indices")
}
