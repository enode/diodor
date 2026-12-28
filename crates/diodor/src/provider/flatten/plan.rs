//! Startup shape inference, physical slot allocation, and state flatten/unflatten
//! reconstruction for sub-slot state flattening.

use std::collections::HashSet;
use std::ops::ControlFlow;

use diodor_eval::relation::{Event, Invocation, Relation};
use diodor_eval::{Context, Environment, ValueFrame};
use diodor_model::Model;
use diodor_syntax::Expr;
use diodor_values::{Enumeration, FlatSlotSpec, Kind, Native, SymmetryGroup, Value};

use super::super::ConfiguredProvider;

pub(super) const MAX_INIT_PROBE_STATES: usize = 64;
const INIT_PROBE_WORK_LIMIT: usize = 500_000;
const MIN_DOMAIN_CARD: usize = 2;
const MAX_DOMAIN_CARD: usize = 16;
const MAX_2D_SLOTS: usize = 25;
pub(super) const MAX_TOTAL_PHYS_SLOTS: usize = 63;
pub(super) const MAX_SPEC_OPS: usize = 512;
pub(super) const MAX_TEMP_KEYS: usize = 32;

/// Constant finite domain captured from initial states for one flattened dimension.
#[derive(Clone, Debug)]
pub(super) struct DomainSpec {
    pub(super) domain_val: Value,
    pub(super) interval: Option<(i32, i32)>,
    pub(super) keys: Vec<Value>,
    pub(super) dummy_fn: Value,
}

impl DomainSpec {
    /// Positions of the keys in native order.
    fn native_positions(&self, native: Native<'_>) -> Option<impl Iterator<Item = usize>> {
        let mut positions = Vec::with_capacity(self.keys.len());
        let domain = Value::set(self.keys.iter().cloned());
        for key in native.enumerate(&domain, Enumeration::Normalized).ok()? {
            let found = self
                .keys
                .iter()
                .position(|k| diodor_values::equal_value(k, &key));
            positions.push(found?);
        }
        Some(positions.into_iter())
    }

    fn from_function(val: &Value, native: Native<'_>) -> Option<(Self, Vec<Value>)> {
        if val.kind() != Kind::Function {
            return None;
        }
        let domain_val = native.domain(val).ok()?;
        let entries = val.entries().ok()?;
        let len = entries.len();
        if !(MIN_DOMAIN_CARD..=MAX_DOMAIN_CARD).contains(&len) {
            return None;
        }
        let mut keys = Vec::with_capacity(len);
        let mut vals = Vec::with_capacity(len);
        for (k, v) in entries {
            keys.push(k);
            vals.push(v.clone());
        }
        let interval = domain_val.interval_bounds();
        let dummy_vals = vec![Value::bool(false); len];
        let dummy_fn = build_function(interval, &keys, dummy_vals)?;
        Some((
            Self {
                domain_val,
                interval,
                keys,
                dummy_fn,
            },
            vals,
        ))
    }

    pub(super) fn matches_function(&self, val: &Value, native: Native<'_>) -> bool {
        if val.kind() != Kind::Function {
            return false;
        }
        let Ok(dom) = native.domain(val) else {
            return false;
        };
        if !dom.same_representation(&self.domain_val) {
            return false;
        }
        let Ok(entries) = val.entries() else {
            return false;
        };
        entries.len() == self.keys.len()
            && entries
                .zip(self.keys.iter())
                .all(|((k, _), expected)| k.same_representation(expected))
    }

    pub(super) fn lookup_key(&self, key: &Value, native: Native<'_>) -> Option<usize> {
        for (idx, candidate) in self.keys.iter().enumerate() {
            if candidate.same_representation(key) || native.eq(candidate, key).ok() == Some(true) {
                return Some(idx);
            }
        }
        None
    }

    pub(super) fn reconstruct(&self, vals: Vec<Value>) -> Option<Value> {
        build_function(self.interval, &self.keys, vals)
    }
}

fn build_function(interval: Option<(i32, i32)>, keys: &[Value], vals: Vec<Value>) -> Option<Value> {
    if vals.len() != keys.len() {
        return None;
    }
    match interval {
        Some((lo, hi)) => Value::interval_function(lo, hi, vals).ok(),
        None => Value::function(keys.iter().cloned().zip(vals)).ok(),
    }
}

/// Inferred constant-domain shape of one candidate logical state variable.
#[derive(Clone, Debug)]
pub(super) enum FlatVarShape {
    Dim1 { dom1: DomainSpec },
    Dim2 { dom1: DomainSpec, dom2: DomainSpec },
}

impl FlatVarShape {
    pub(super) const fn slot_count(&self) -> usize {
        match self {
            Self::Dim1 { dom1 } => dom1.keys.len(),
            Self::Dim2 { dom1, dom2 } => dom1.keys.len() * dom2.keys.len(),
        }
    }

    pub(super) fn downgrade(&self) -> Option<Self> {
        match self {
            Self::Dim2 { dom1, .. } => Some(Self::Dim1 { dom1: dom1.clone() }),
            Self::Dim1 { .. } => None,
        }
    }
}

/// Candidate logical state variable with its inferred initial-state shape.
#[derive(Clone, Debug)]
pub(super) struct CandidateVar {
    pub(super) orig_slot: usize,
    pub(super) shape: FlatVarShape,
}

/// Mapping of one logical state variable to physical slot(s) in the flattened schema.
#[derive(Clone, Debug)]
pub(super) enum OrigVarMapping {
    Direct {
        phys_slot: usize,
    },
    Flat1D {
        dom1: DomainSpec,
        phys_slots: Vec<usize>,
    },
    Flat2D {
        dom1: DomainSpec,
        dom2: DomainSpec,
        phys_slots: Vec<usize>,
    },
}

impl OrigVarMapping {
    pub(super) const fn is_flattened(&self) -> bool {
        !matches!(self, Self::Direct { .. })
    }

    pub(super) fn all_phys_slots(&self) -> Vec<usize> {
        match self {
            Self::Direct { phys_slot } => vec![*phys_slot],
            Self::Flat1D { phys_slots, .. } | Self::Flat2D { phys_slots, .. } => phys_slots.clone(),
        }
    }
}

/// Concrete physical-slot plan mapping logical variables to flattened physical variables.
#[derive(Clone, Debug)]
pub(super) struct FlattenPlan {
    pub(super) orig_var_names: Vec<String>,
    pub(super) phys_names: Vec<String>,
    pub(super) spec_names: Vec<String>,
    pub(super) temp_key_names: Vec<String>,
    pub(super) orig_to_phys: Vec<OrigVarMapping>,
    pub(super) phys_to_orig_display: Vec<String>,
    orig_name_to_slot: diodor_values::FastHashMap<String, usize>,
}

/// Probe `Init` silently (bounded) to collect all initial states for shape inference.
/// Returns `None` if `Init` errors, emits effects, produces 0 or `> MAX_INIT_PROBE_STATES`
/// states, or emits any incomplete state.
pub(super) fn probe_init_states<'m, 'p>(
    initial: &'m Expr<'p>,
    env: &'m Environment<'m, 'p>,
    native: Native<'_>,
) -> Option<Vec<ValueFrame>> {
    let empty = ValueFrame::new();
    let relation = Relation::new(native).with_work_limit(INIT_PROBE_WORK_LIMIT);
    let mut states = Vec::new();
    let mut aborted = false;
    let res = relation.init(
        Invocation::Expression {
            name: "Init",
            expression: initial,
        },
        Context::new(env, &empty),
        |event| match event {
            Event::Candidate(cand) => {
                if !cand.complete || states.len() >= MAX_INIT_PROBE_STATES {
                    aborted = true;
                    return ControlFlow::Break(());
                }
                states.push(cand.state.clone());
                ControlFlow::Continue(())
            }
            Event::Effect(_) => {
                aborted = true;
                ControlFlow::Break(())
            }
        },
    );
    if aborted || res.is_err() || states.is_empty() {
        return None;
    }
    Some(states)
}

/// Infer initial candidate variables whose value in every initial state is a
/// constant-domain 1D or 2D finite function.
pub(super) fn infer_candidates(
    init_states: &[ValueFrame],
    env: &Environment<'_, '_>,
    native: Native<'_>,
) -> Vec<CandidateVar> {
    let var_names = env.variable_names();
    let mut candidates = Vec::new();
    for (orig_slot, orig_name) in var_names.iter().enumerate() {
        let Some(first_val) = init_states[0].get(orig_name) else {
            continue;
        };
        let Some(shape) = infer_var_shape(first_val, init_states, orig_name, native) else {
            continue;
        };
        candidates.push(CandidateVar { orig_slot, shape });
    }
    candidates
}

fn infer_var_shape(
    first_val: &Value,
    init_states: &[ValueFrame],
    var_name: &str,
    native: Native<'_>,
) -> Option<FlatVarShape> {
    let (dom1, first_inner) = DomainSpec::from_function(first_val, native)?;
    for state in &init_states[1..] {
        let val = state.get(var_name)?;
        if !dom1.matches_function(val, native) {
            return None;
        }
    }
    if let Some(dom2) = infer_inner_dom2(&first_inner, init_states, var_name, &dom1, native) {
        return Some(FlatVarShape::Dim2 { dom1, dom2 });
    }
    Some(FlatVarShape::Dim1 { dom1 })
}

fn infer_inner_dom2(
    first_inner: &[Value],
    init_states: &[ValueFrame],
    var_name: &str,
    dom1: &DomainSpec,
    native: Native<'_>,
) -> Option<DomainSpec> {
    let first_elem = first_inner.first()?;
    let (dom2, _) = DomainSpec::from_function(first_elem, native)?;
    if dom1.keys.len().checked_mul(dom2.keys.len())? > MAX_2D_SLOTS {
        return None;
    }
    if !first_inner[1..]
        .iter()
        .all(|v| dom2.matches_function(v, native))
    {
        return None;
    }
    for state in &init_states[1..] {
        let outer = state.get(var_name)?;
        let entries = outer.entries().ok()?;
        for (_, inner) in entries {
            if !dom2.matches_function(inner, native) {
                return None;
            }
        }
    }
    Some(dom2)
}

/// Select a subset of `candidates` fitting within `MAX_TOTAL_PHYS_SLOTS` and
/// construct a concrete [`FlattenPlan`].
pub(super) fn build_plan(
    model: &Model<'_, '_, '_, '_>,
    candidates: &[CandidateVar],
) -> Option<FlattenPlan> {
    let env = model.environment();
    let orig_var_names = env.variable_names().to_vec();
    let num_orig = orig_var_names.len();
    if num_orig == 0 || num_orig > MAX_TOTAL_PHYS_SLOTS || candidates.is_empty() {
        return None;
    }
    let selected = select_within_budget(num_orig, candidates);
    if selected.is_empty() {
        return None;
    }
    let existing = collect_existing_names(model);
    let prefix = choose_unique_prefix(&existing, "__tla_fl_");
    let spec_prefix = choose_unique_prefix(&existing, "__tla_fsp_");
    let temp_prefix = choose_unique_prefix(&existing, "__tla_fk_");
    let (phys_names, per_orig_names) = assign_physical_names(&orig_var_names, &selected, &prefix);
    debug_assert!(
        phys_names.len() <= MAX_TOTAL_PHYS_SLOTS,
        "physical slot count exceeds dirty_mask budget"
    );
    let phys_index: diodor_values::FastHashMap<&str, usize> = phys_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let (orig_to_phys, phys_to_orig_display) = build_slot_mappings(
        model,
        &orig_var_names,
        &selected,
        &per_orig_names,
        &phys_index,
        phys_names.len(),
    );
    let orig_name_to_slot = orig_var_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.clone(), i))
        .collect();
    let spec_names = (0..MAX_SPEC_OPS)
        .map(|i| format!("{spec_prefix}{i}"))
        .collect();
    let temp_key_names = (0..MAX_TEMP_KEYS)
        .map(|i| format!("{temp_prefix}{i}"))
        .collect();
    Some(FlattenPlan {
        orig_var_names,
        phys_names,
        spec_names,
        temp_key_names,
        orig_to_phys,
        phys_to_orig_display,
        orig_name_to_slot,
    })
}

fn select_within_budget(
    num_orig: usize,
    candidates: &[CandidateVar],
) -> diodor_values::FastHashMap<usize, FlatVarShape> {
    // Prefer 2D variables first (highest boxing savings), then deterministic slot order.
    let mut ordered: Vec<&CandidateVar> = candidates.iter().collect();
    ordered.sort_by_key(|c| {
        (
            usize::from(!matches!(c.shape, FlatVarShape::Dim2 { .. })),
            c.orig_slot,
        )
    });
    let mut total = num_orig;
    let mut selected = diodor_values::FastHashMap::default();
    for cand in ordered {
        let extra = cand.shape.slot_count().saturating_sub(1);
        if total + extra <= MAX_TOTAL_PHYS_SLOTS {
            total += extra;
            selected.insert(cand.orig_slot, cand.shape.clone());
        }
    }
    selected
}

fn collect_existing_names(model: &Model<'_, '_, '_, '_>) -> HashSet<String> {
    let mut names = HashSet::new();
    let executable = model.executable();
    for decl in executable.program().declarations() {
        names.insert(executable.evaluator_name(decl.id).to_owned());
        if let Some(name) = decl.name {
            names.insert(name.to_owned());
        }
    }
    for name in model.environment().variable_names() {
        names.insert(name.clone());
    }
    names
}

fn choose_unique_prefix(existing: &HashSet<String>, base: &str) -> String {
    let mut prefix = base.to_owned();
    let max_steps = existing.iter().map(String::len).max().unwrap_or(0) + 2;
    let mut steps = 0_usize;
    while existing.iter().any(|n| n.starts_with(&prefix)) {
        debug_assert!(
            steps < max_steps,
            "choose_unique_prefix exceeded bound {max_steps}"
        );
        if steps >= max_steps {
            break;
        }
        steps += 1;
        prefix.push('_');
    }
    debug_assert!(
        !existing.iter().any(|n| n.starts_with(&prefix)),
        "chosen prefix must not collide with existing identifiers"
    );
    prefix
}

fn assign_physical_names(
    orig_var_names: &[String],
    selected: &diodor_values::FastHashMap<usize, FlatVarShape>,
    prefix: &str,
) -> (Vec<String>, Vec<Vec<String>>) {
    let mut phys_names = Vec::new();
    let mut per_orig_names = Vec::with_capacity(orig_var_names.len());
    for (orig_slot, orig_name) in orig_var_names.iter().enumerate() {
        if let Some(shape) = selected.get(&orig_slot) {
            let count = shape.slot_count();
            let mut sub = Vec::with_capacity(count);
            for k in 0..count {
                let name = format!("{prefix}v{orig_slot}_{k}");
                phys_names.push(name.clone());
                sub.push(name);
            }
            per_orig_names.push(sub);
        } else {
            phys_names.push(orig_name.clone());
            per_orig_names.push(vec![orig_name.clone()]);
        }
    }
    phys_names.sort_unstable();
    (phys_names, per_orig_names)
}

fn build_slot_mappings(
    model: &Model<'_, '_, '_, '_>,
    orig_var_names: &[String],
    selected: &diodor_values::FastHashMap<usize, FlatVarShape>,
    per_orig_names: &[Vec<String>],
    phys_index: &diodor_values::FastHashMap<&str, usize>,
    phys_len: usize,
) -> (Vec<OrigVarMapping>, Vec<String>) {
    let display_by_eval: diodor_values::FastHashMap<&str, &str> = model
        .variables()
        .map(|decl| {
            let eval_name = model.executable().evaluator_name(decl.id);
            let display = decl.name.unwrap_or(eval_name);
            (eval_name, display)
        })
        .collect();
    let mut orig_to_phys = Vec::with_capacity(orig_var_names.len());
    let mut phys_to_orig_display = vec![String::new(); phys_len];
    for (orig_slot, orig_name) in orig_var_names.iter().enumerate() {
        let display = display_by_eval
            .get(orig_name.as_str())
            .copied()
            .unwrap_or(orig_name.as_str());
        let sub_slots: Vec<usize> = per_orig_names[orig_slot]
            .iter()
            .map(|n| phys_index[n.as_str()])
            .collect();
        for &ps in &sub_slots {
            display.clone_into(&mut phys_to_orig_display[ps]);
        }
        let mapping = match selected.get(&orig_slot) {
            None => OrigVarMapping::Direct {
                phys_slot: sub_slots[0],
            },
            Some(FlatVarShape::Dim1 { dom1 }) => OrigVarMapping::Flat1D {
                dom1: dom1.clone(),
                phys_slots: sub_slots,
            },
            Some(FlatVarShape::Dim2 { dom1, dom2 }) => OrigVarMapping::Flat2D {
                dom1: dom1.clone(),
                dom2: dom2.clone(),
                phys_slots: sub_slots,
            },
        };
        orig_to_phys.push(mapping);
    }
    (orig_to_phys, phys_to_orig_display)
}

impl FlattenPlan {
    pub(super) fn orig_slot_by_name(&self, name: &str) -> Option<usize> {
        self.orig_name_to_slot.get(name).copied()
    }

    pub(super) fn phys_name(&self, phys_slot: usize) -> &str {
        &self.phys_names[phys_slot]
    }

    pub(super) fn domain_contains_any_flat_key(&self, elems: &[Value], native: Native<'_>) -> bool {
        self.orig_to_phys.iter().any(|m| match m {
            OrigVarMapping::Direct { .. } => false,
            OrigVarMapping::Flat1D { dom1, .. } => {
                elems.iter().any(|e| dom1.lookup_key(e, native).is_some())
            }
            OrigVarMapping::Flat2D { dom1, dom2, .. } => elems.iter().any(|e| {
                dom1.lookup_key(e, native).is_some() || dom2.lookup_key(e, native).is_some()
            }),
        })
    }

    /// Flatten a logical `ValueFrame` (e.g. from `Init`) into the physical schema.
    /// Returns `None` if any flattened variable does not match its inferred domain.
    pub(super) fn flatten_state(
        &self,
        logical: &ValueFrame,
        flat_env: &Environment<'_, '_>,
        native: Native<'_>,
    ) -> Option<ValueFrame> {
        let mut phys_vals = vec![None; self.phys_names.len()];
        for (orig_slot, mapping) in self.orig_to_phys.iter().enumerate() {
            let Some(val) = logical.get(&self.orig_var_names[orig_slot]) else {
                continue;
            };
            match mapping {
                OrigVarMapping::Direct { phys_slot } => {
                    phys_vals[*phys_slot] = Some(val.clone());
                }
                OrigVarMapping::Flat1D { dom1, phys_slots } => {
                    if !dom1.matches_function(val, native) {
                        return None;
                    }
                    for ((_, elem), &ps) in val.entries().ok()?.zip(phys_slots.iter()) {
                        phys_vals[ps] = Some(elem.clone());
                    }
                }
                OrigVarMapping::Flat2D {
                    dom1,
                    dom2,
                    phys_slots,
                } => {
                    flatten_2d_val(val, dom1, dom2, phys_slots, &mut phys_vals, native)?;
                }
            }
        }
        Some(ValueFrame::from_env_slots(flat_env, phys_vals))
    }

    /// Reconstruct an exact logical `ValueFrame` (with `Repr::Function` /
    /// `Repr::IntervalFunction`) from a flattened physical state.
    pub(super) fn unflatten_state(
        &self,
        flat: &ValueFrame,
        orig_env: &Environment<'_, '_>,
    ) -> ValueFrame {
        let flat_slots = flat.compact_slots();
        let get_phys = |ps: usize| -> Option<&Value> {
            flat_slots
                .and_then(|s| s.get(ps).and_then(Option::as_ref))
                .or_else(|| flat.get(&self.phys_names[ps]))
        };
        let mut orig_vals = Vec::with_capacity(self.orig_to_phys.len());
        for mapping in &self.orig_to_phys {
            let val = match mapping {
                OrigVarMapping::Direct { phys_slot } => get_phys(*phys_slot).cloned(),
                OrigVarMapping::Flat1D { dom1, phys_slots } => {
                    let elems: Option<Vec<Value>> =
                        phys_slots.iter().map(|&ps| get_phys(ps).cloned()).collect();
                    elems.and_then(|v| dom1.reconstruct(v))
                }
                OrigVarMapping::Flat2D {
                    dom1,
                    dom2,
                    phys_slots,
                } => reconstruct_2d(dom1, dom2, phys_slots, get_phys),
            };
            orig_vals.push(val);
        }
        ValueFrame::from_env_slots(orig_env, orig_vals)
    }

    /// Return deduplicated logical display names for any unassigned physical slots.
    pub(super) fn missing_logical_names(&self, flat: &ValueFrame) -> Vec<String> {
        let mut missing = Vec::new();
        for (ps, phys_name) in self.phys_names.iter().enumerate() {
            if !flat.contains_key(phys_name) {
                let display = &self.phys_to_orig_display[ps];
                if !missing.contains(display) {
                    missing.push(display.clone());
                }
            }
        }
        missing
    }

    /// Derive a symmetry group equipped with [`FlatSlotSpec`] slot-permutation
    /// tables matching this flattened physical layout.
    pub(super) fn build_flat_symmetry(
        &self,
        base_group: &SymmetryGroup,
        provider: &ConfiguredProvider<'_, '_, '_, '_, '_>,
    ) -> Option<SymmetryGroup> {
        let mut specs = vec![FlatSlotSpec::Fixed; self.phys_names.len()];
        for (orig_slot, mapping) in self.orig_to_phys.iter().enumerate() {
            let var_group = u32::try_from(orig_slot).ok()?;
            match mapping {
                OrigVarMapping::Direct { .. } => {}
                OrigVarMapping::Flat1D { dom1, phys_slots } => {
                    if !domain_all_fixed(dom1, base_group) {
                        for (key, &ps) in dom1.keys.iter().zip(phys_slots.iter()) {
                            specs[ps] = FlatSlotSpec::Orbit1D {
                                var_group,
                                key: key.clone(),
                            };
                        }
                    }
                }
                OrigVarMapping::Flat2D {
                    dom1,
                    dom2,
                    phys_slots,
                } => {
                    assign_2d_slot_specs(
                        var_group, dom1, dom2, phys_slots, base_group, &mut specs,
                    )?;
                }
            }
        }
        let order = self.compare_order(&provider.loader_slots().ok()?, provider.native)?;
        Some(
            base_group
                .with_flat_slots(&specs)?
                .with_compare_order(order),
        )
    }

    /// Physical slots in the order TLC compares the original variables: by
    /// loader slot, and by native key order within a function.
    fn compare_order(&self, loader_slots: &[&str], native: Native<'_>) -> Option<Vec<usize>> {
        let mut order = Vec::with_capacity(self.phys_names.len());
        for name in loader_slots {
            let orig_slot = self.orig_var_names.iter().position(|orig| orig == name)?;
            match &self.orig_to_phys[orig_slot] {
                OrigVarMapping::Direct { phys_slot } => order.push(*phys_slot),
                OrigVarMapping::Flat1D { dom1, phys_slots } => {
                    order.extend(dom1.native_positions(native)?.map(|i| phys_slots[i]));
                }
                OrigVarMapping::Flat2D {
                    dom1,
                    dom2,
                    phys_slots,
                } => {
                    let inner: Vec<_> = dom2.native_positions(native)?.collect();
                    for i in dom1.native_positions(native)? {
                        order.extend(inner.iter().map(|j| phys_slots[i * dom2.keys.len() + j]));
                    }
                }
            }
        }
        (order.len() == self.phys_names.len()).then_some(order)
    }
}

fn domain_all_fixed(dom: &DomainSpec, group: &SymmetryGroup) -> bool {
    dom.keys.iter().all(|k| group.is_value_fixed(k))
}

fn domain_sym_compatible(dom: &DomainSpec, group: &SymmetryGroup) -> bool {
    dom.interval.is_none()
        && (domain_all_fixed(dom, group) || group.is_orbit_closed_model_domain(&dom.keys))
}

/// Filter/downgrade flattening candidates to those whose domains are compatible
/// with `group` (non-interval, and either symmetry-invariant or orbit-closed).
pub(super) fn filter_candidates_for_symmetry(
    candidates: &mut Vec<CandidateVar>,
    group: &SymmetryGroup,
) {
    let mut kept = Vec::with_capacity(candidates.len());
    for cand in candidates.drain(..) {
        match cand.shape {
            FlatVarShape::Dim1 { dom1 } => {
                if domain_sym_compatible(&dom1, group) {
                    kept.push(CandidateVar {
                        orig_slot: cand.orig_slot,
                        shape: FlatVarShape::Dim1 { dom1 },
                    });
                }
            }
            FlatVarShape::Dim2 { dom1, dom2 } => {
                if domain_sym_compatible(&dom1, group) && domain_sym_compatible(&dom2, group) {
                    kept.push(CandidateVar {
                        orig_slot: cand.orig_slot,
                        shape: FlatVarShape::Dim2 { dom1, dom2 },
                    });
                } else if domain_sym_compatible(&dom1, group) {
                    kept.push(CandidateVar {
                        orig_slot: cand.orig_slot,
                        shape: FlatVarShape::Dim1 { dom1 },
                    });
                }
            }
        }
    }
    *candidates = kept;
}

fn assign_2d_slot_specs(
    var_group: u32,
    dom1: &DomainSpec,
    dom2: &DomainSpec,
    phys_slots: &[usize],
    group: &SymmetryGroup,
    specs: &mut [FlatSlotSpec],
) -> Option<()> {
    let d1_fixed = domain_all_fixed(dom1, group);
    let d2_fixed = domain_all_fixed(dom2, group);
    if d1_fixed && d2_fixed {
        return Some(());
    }
    let n = dom2.keys.len();
    for (i, k1) in dom1.keys.iter().enumerate() {
        for (j, k2) in dom2.keys.iter().enumerate() {
            let ps = phys_slots[i * n + j];
            specs[ps] = if d1_fixed {
                let slice_group = var_group
                    .checked_mul(1024)?
                    .checked_add(u32::try_from(i).ok()?)?;
                FlatSlotSpec::Orbit1D {
                    var_group: slice_group,
                    key: k2.clone(),
                }
            } else if d2_fixed {
                let slice_group = var_group
                    .checked_mul(1024)?
                    .checked_add(u32::try_from(j).ok()?)?;
                FlatSlotSpec::Orbit1D {
                    var_group: slice_group,
                    key: k1.clone(),
                }
            } else {
                FlatSlotSpec::Orbit2D {
                    var_group,
                    key1: k1.clone(),
                    key2: k2.clone(),
                }
            };
        }
    }
    Some(())
}

fn flatten_2d_val(
    val: &Value,
    dom1: &DomainSpec,
    dom2: &DomainSpec,
    phys_slots: &[usize],
    phys_vals: &mut [Option<Value>],
    native: Native<'_>,
) -> Option<()> {
    if !dom1.matches_function(val, native) {
        return None;
    }
    let n = dom2.keys.len();
    for (i, (_, inner)) in val.entries().ok()?.enumerate() {
        if !dom2.matches_function(inner, native) {
            return None;
        }
        for (j, (_, elem)) in inner.entries().ok()?.enumerate() {
            phys_vals[phys_slots[i * n + j]] = Some(elem.clone());
        }
    }
    Some(())
}

fn reconstruct_2d<'a>(
    dom1: &DomainSpec,
    dom2: &DomainSpec,
    phys_slots: &[usize],
    get_phys: impl Fn(usize) -> Option<&'a Value>,
) -> Option<Value> {
    let m = dom1.keys.len();
    let n = dom2.keys.len();
    let mut outer_vals = Vec::with_capacity(m);
    for i in 0..m {
        let mut inner_vals = Vec::with_capacity(n);
        for j in 0..n {
            inner_vals.push(get_phys(phys_slots[i * n + j])?.clone());
        }
        outer_vals.push(dom2.reconstruct(inner_vals)?);
    }
    dom1.reconstruct(outer_vals)
}
