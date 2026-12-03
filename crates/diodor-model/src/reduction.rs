use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;

use diodor_eval::{Context, Environment, EvalError, Evaluator, ValueFrame};
use diodor_values::{Fingerprint, FingerprintError, SymmetryError, SymmetryGroup, Value, ValueKey};

use crate::{Model, PropertyCheck, Selection, TemporalConjunct};

/// Prepared safety identity for one configured model and loader slot order.
#[derive(Debug)]
pub struct StateReduction<'model, 'ast, 'src> {
    slots: Vec<&'src str>,
    env_slots: Vec<usize>,
    symmetry: Option<SymmetryGroup>,
    view: Option<&'model Selection<'ast, 'src>>,
    environment: &'model Environment<'ast, 'src>,
}

/// A search-local identity. Full states use the reducer's fixed slot schema.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum StateKey {
    /// Representative state values in loader slot order.
    State(Vec<ValueKey>),
    /// Value of the configured state projection.
    View(ValueKey),
}

/// One calculation serves both exact visited identity and native observation.
#[derive(Debug)]
pub struct ReducedState<'a> {
    slots: &'a [&'a str],
    representative: Cow<'a, ValueFrame>,
    view: Option<Value>,
}

/// Failure while preparing or applying a state reduction.
#[derive(Debug)]
#[non_exhaustive]
pub enum ReductionError {
    /// Loader slots omit, repeat, or name variables outside the model.
    SlotsDoNotMatchModel,
    /// The submitted state lacks the expected set of bindings.
    StateDoesNotMatchSlots,
    /// Active reduction is incompatible with concrete temporal traversal.
    TemporalReduction,
    /// The configured symmetry operator failed to evaluate.
    SymmetryEvaluation(Box<EvalError>),
    /// The symmetry value or its application to the state failed validation.
    Symmetry(SymmetryError),
    /// The configured view failed to evaluate on its prepared bindings.
    ViewEvaluation(Box<EvalError>),
}

impl fmt::Display for ReductionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlotsDoNotMatchModel => f.write_str("loader slot order must contain every model variable exactly once"),
            Self::StateDoesNotMatchSlots => f.write_str("state bindings do not match the complete loader slot schema"),
            Self::TemporalReduction => f.write_str("temporal checking requires a full concrete traversal with SYMMETRY and VIEW reductions disabled"),
            Self::SymmetryEvaluation(error) => write!(f, "evaluating SYMMETRY failed: {error}"),
            Self::Symmetry(error) => error.fmt(f),
            Self::ViewEvaluation(error) => write!(f, "evaluating VIEW failed: {error}"),
        }
    }
}

impl std::error::Error for ReductionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Symmetry(error) => Some(error),
            Self::SymmetryEvaluation(error) | Self::ViewEvaluation(error) => Some(error),
            _ => None,
        }
    }
}

impl<'ast, 'src> Selection<'ast, 'src> {
    pub(crate) fn evaluate(
        &self,
        evaluator: &mut Evaluator<'_>,
        context: Context<'_, 'ast, 'src>,
    ) -> Result<Value, EvalError> {
        match &self.predicate {
            crate::Predicate::Literal(value) => Ok(value.clone()),
            crate::Predicate::Expression(term) => evaluator.evaluate(term.expression, context),
        }
    }
}

impl<'ast, 'src> Model<'ast, 'src, '_, '_> {
    /// Evaluate the configured expression in constant context. Useful for
    /// startup diagnostics without preparing a traversal.
    ///
    /// # Errors
    ///
    /// Returns an error if evaluating `SYMMETRY` fails or its value cannot
    /// describe a supported symmetry group.
    pub fn symmetry_group(
        &self,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<Option<SymmetryGroup>, ReductionError> {
        self.symmetry
            .as_ref()
            .map(|selection| {
                let value = self
                    .invoke(selection, evaluator, &ValueFrame::new(), None)
                    .map_err(|error| ReductionError::SymmetryEvaluation(Box::new(error)))?;
                SymmetryGroup::from_value(&value, evaluator.native())
                    .map_err(ReductionError::Symmetry)
            })
            .transpose()
    }

    /// Prepare safety identity using the actual loader slots, in order.
    /// Use the same native text order for constant evaluation, state
    /// evaluation and fingerprints. A fingerprint observer supplies it via
    /// [`Fingerprint::native`].
    ///
    /// # Errors
    ///
    /// Returns slot or symmetry errors from [`Self::observation_reduction`].
    /// Also rejects active reductions when the bound model has temporal
    /// property constituents or residual specification formulas.
    pub fn state_reduction<'model>(
        &'model self,
        evaluator: &mut Evaluator<'_>,
        loader_slots: &[&str],
    ) -> Result<StateReduction<'model, 'ast, 'src>, ReductionError> {
        let reduction = self.observation_reduction(evaluator, loader_slots)?;
        if self
            .properties
            .iter()
            .flat_map(|property| &property.constituents)
            .any(|check| matches!(check, PropertyCheck::Temporal(_)))
            || self
                .behavior
                .temporal
                .iter()
                .any(|term| matches!(term, TemporalConjunct::Formula(_)))
        {
            reduction.require_concrete_for_temporal()?;
        }
        Ok(reduction)
    }

    /// Prepare representative and `VIEW` calculations for observation of
    /// independently enumerated concrete states.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid loader slots or a failed symmetry setup.
    pub fn observation_reduction<'model>(
        &'model self,
        evaluator: &mut Evaluator<'_>,
        loader_slots: &[&str],
    ) -> Result<StateReduction<'model, 'ast, 'src>, ReductionError> {
        let mut sorted: Vec<&'src str> = self
            .variables()
            .map(|declaration| self.executable().evaluator_name(declaration.id))
            .collect();
        sorted.sort_unstable();
        sorted.dedup();
        let mut names: BTreeSet<_> = sorted.iter().copied().collect();
        let slots = loader_slots
            .iter()
            .map(|slot| {
                names
                    .take(*slot)
                    .ok_or(ReductionError::SlotsDoNotMatchModel)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !names.is_empty() {
            return Err(ReductionError::SlotsDoNotMatchModel);
        }
        let env_slots = slots
            .iter()
            .map(|slot| {
                sorted
                    .binary_search(slot)
                    .map_err(|_| ReductionError::SlotsDoNotMatchModel)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(StateReduction {
            slots,
            env_slots,
            symmetry: self.symmetry_group(evaluator)?,
            view: self.view.as_ref(),
            environment: self.environment(),
        })
    }
}

impl StateReduction<'_, '_, '_> {
    /// Prepared symmetry group, including a configured identity-only group.
    #[must_use]
    pub const fn symmetry(&self) -> Option<&SymmetryGroup> {
        self.symmetry.as_ref()
    }

    /// Configured symmetry with only identity has native disabled status.
    #[must_use]
    pub fn symmetry_diagnostic(&self) -> Option<&'static str> {
        self.symmetry
            .as_ref()
            .filter(|group| group.order() == 1)
            .map(|_| "SYMMETRY is disabled because the evaluated group contains only the identity")
    }

    /// Check this before any explicitly requested temporal traversal.
    ///
    /// # Errors
    ///
    /// Rejects a configured `VIEW` or a symmetry group with nonidentity elements.
    pub fn require_concrete_for_temporal(&self) -> Result<(), ReductionError> {
        if self.view.is_some()
            || self
                .symmetry
                .as_ref()
                .is_some_and(|group| group.order() > 1)
        {
            return Err(ReductionError::TemporalReduction);
        }
        Ok(())
    }

    /// Calculate the representative and optional `VIEW` projection of a concrete
    /// state. The evaluator supplies the native ordering for both calculations.
    /// The projection uses the native prepared view bindings and supplies the
    /// exact key and fingerprint when present.
    ///
    /// # Errors
    ///
    /// Returns an error if the state has the wrong bindings, symmetry application
    /// fails, or `VIEW` evaluation fails on its prepared bindings.
    pub fn reduce<'a>(
        &'a self,
        state: &'a ValueFrame,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<ReducedState<'a>, ReductionError> {
        let ordered = self.ordered_values(state)?;
        let native = evaluator.native();
        let (representative, view) = if let Some(selection) = self.view {
            let prepared = native
                .representative_for_view(self.symmetry.as_ref(), &ordered)
                .map_err(ReductionError::Symmetry)?;
            let projected = self.frame_like(state, prepared.view_bindings);
            let view = self.evaluate_view(selection, &projected, evaluator)?;
            (prepared.representative, Some(view))
        } else {
            let representative = self
                .symmetry
                .as_ref()
                .map(|group| group.representative(native, &ordered))
                .transpose()
                .map_err(ReductionError::Symmetry)?
                .flatten();
            (representative, None)
        };
        let representative = representative.map_or(Cow::Borrowed(state), |values| {
            Cow::Owned(self.frame_like(state, values))
        });
        Ok(ReducedState {
            slots: &self.slots,
            representative,
            view,
        })
    }

    /// Evaluate the configured `VIEW` projection on a concrete state without
    /// constructing a representative frame. Returns `Ok(None)` when no `VIEW`
    /// is configured.
    ///
    /// # Errors
    ///
    /// Returns an error if the state has the wrong bindings, symmetry application
    /// fails, or `VIEW` evaluation fails on its prepared bindings.
    pub fn reduce_view(
        &self,
        state: &ValueFrame,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<Option<Value>, ReductionError> {
        let Some(selection) = self.view else {
            return Ok(None);
        };
        let ordered = self.ordered_values(state)?;
        let prepared = evaluator
            .native()
            .representative_for_view(self.symmetry.as_ref(), &ordered)
            .map_err(ReductionError::Symmetry)?;
        let projected = self.frame_like(state, prepared.view_bindings);
        self.evaluate_view(selection, &projected, evaluator)
            .map(Some)
    }

    /// Calculate the exact visited key for a concrete state without
    /// constructing an unused representative frame.
    ///
    /// # Errors
    ///
    /// Returns an error if the state has the wrong bindings, symmetry application
    /// fails, or `VIEW` evaluation fails on its prepared bindings.
    pub fn reduce_key(
        &self,
        state: &ValueFrame,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<StateKey, ReductionError> {
        if let Some(view) = self.reduce_view(state, evaluator)? {
            return Ok(StateKey::View(view.key()));
        }
        let ordered = self.ordered_values(state)?;
        let representative = self
            .symmetry
            .as_ref()
            .map(|group| group.representative(evaluator.native(), &ordered))
            .transpose()
            .map_err(ReductionError::Symmetry)?
            .flatten();
        let keys = match representative {
            Some(values) => values.iter().map(Value::key).collect(),
            None => ordered.into_iter().map(Value::key).collect(),
        };
        Ok(StateKey::State(keys))
    }

    fn ordered_values<'a>(&self, state: &'a ValueFrame) -> Result<Vec<&'a Value>, ReductionError> {
        if state.is_complete_for(self.environment)
            && let Some(compact) = state.compact_slots()
            && compact.len() == self.slots.len()
        {
            return self
                .env_slots
                .iter()
                .map(|&env_slot| {
                    compact[env_slot]
                        .as_ref()
                        .ok_or(ReductionError::StateDoesNotMatchSlots)
                })
                .collect();
        }
        if state.len() != self.slots.len() {
            return Err(ReductionError::StateDoesNotMatchSlots);
        }
        self.slots
            .iter()
            .map(|&name| {
                state
                    .get(name)
                    .ok_or(ReductionError::StateDoesNotMatchSlots)
            })
            .collect()
    }

    fn evaluate_view(
        &self,
        selection: &Selection<'_, '_>,
        projected: &ValueFrame,
        evaluator: &mut Evaluator<'_>,
    ) -> Result<Value, ReductionError> {
        selection
            .evaluate(evaluator, Context::new(self.environment, projected))
            .and_then(|value| match &selection.predicate {
                crate::Predicate::Expression(term) => {
                    evaluator.normalize_value(&value, term.expression.span)
                }
                crate::Predicate::Literal(_) => Ok(value),
            })
            .map_err(|error| ReductionError::ViewEvaluation(Box::new(error)))
    }

    fn frame_like(&self, template: &ValueFrame, values: Vec<Value>) -> ValueFrame {
        if template.is_complete_for(self.environment) {
            let mut by_env = vec![None; self.slots.len()];
            for (&env_slot, value) in self.env_slots.iter().zip(values) {
                by_env[env_slot] = Some(value);
            }
            return template.with_compact_slots(by_env);
        }
        self.slots
            .iter()
            .map(|&name| name.to_owned())
            .zip(values)
            .collect()
    }
}

impl ReducedState<'_> {
    /// Full representative frame, or the submitted state if it was retained.
    #[must_use]
    pub fn representative(&self) -> &ValueFrame {
        &self.representative
    }

    /// Projected value if `VIEW` was configured.
    #[must_use]
    pub const fn view(&self) -> Option<&Value> {
        self.view.as_ref()
    }

    /// Exact key for the projection or the representative's ordered slot values.
    #[must_use]
    pub fn exact_key(&self) -> StateKey {
        match &self.view {
            Some(view) => StateKey::View(view.key()),
            None => StateKey::State(
                self.slots
                    .iter()
                    .map(|&name| self.representative[name].key())
                    .collect(),
            ),
        }
    }

    /// Fingerprint the projection or the representative in loader slot order.
    ///
    /// # Errors
    ///
    /// Propagates fingerprint errors for values the observer cannot encode.
    pub fn fingerprint(&self, observer: &Fingerprint) -> Result<u64, FingerprintError> {
        match &self.view {
            Some(view) => observer.fingerprint_value(view),
            None => self
                .slots
                .iter()
                .try_fold(observer.polynomial(), |fp, &name| {
                    observer.extend_value(fp, &self.representative[name])
                }),
        }
    }
}
