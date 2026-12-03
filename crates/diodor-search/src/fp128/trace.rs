use std::collections::HashSet;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::{
    Counters, Generation, Observer, Outcome, SearchOutcome, TraceStep, Transition,
    TransitionProvider, Violation, Witness,
};

use super::driver::finish_report;
use super::sink::SharedControl;
use super::table::Fp128Shard;
use super::{FingerprintOutcome, Fp128Violation, fp_lo32, state_fp128};

const TRACE_LOG_MAX_STATES: usize = 4_000_000;
const TRACE_REPLAY_DFS_BUDGET: usize = 64;

#[derive(Clone, Copy)]
pub(super) struct TraceParent {
    pub(super) parent_idx: u32,
    pub(super) fp_lo32: u32,
}

pub(super) struct TraceLog {
    init_fps: Vec<u32>,
    layers: Vec<Vec<TraceParent>>,
    total_logged: usize,
}

impl TraceLog {
    pub(super) fn new(init_fps: Vec<u32>) -> Option<Self> {
        let total_logged = init_fps.len();
        (total_logged <= TRACE_LOG_MAX_STATES).then_some(Self {
            init_fps,
            layers: Vec::new(),
            total_logged,
        })
    }

    pub(super) fn push_layer(&mut self, layer: Vec<TraceParent>, expected_len: usize) -> bool {
        if layer.len() != expected_len || self.total_logged + layer.len() > TRACE_LOG_MAX_STATES {
            return false;
        }
        let prev_total = self.total_logged;
        self.total_logged += layer.len();
        self.layers.push(layer);
        debug_assert_eq!(
            self.total_logged,
            prev_total + expected_len,
            "trace log total_logged accounting mismatch"
        );
        debug_assert!(
            self.total_logged <= TRACE_LOG_MAX_STATES,
            "trace log exceeded TRACE_LOG_MAX_STATES"
        );
        true
    }
}

fn replay_initial_state<P: TransitionProvider>(
    provider: &P,
    init_idx: usize,
    expected_fp_lo32: u32,
) -> Option<Arc<P::State>> {
    let mut seen = HashSet::new();
    let mut admitted_count = 0_usize;
    let mut found = None;
    let res = provider.init(&mut |ev| {
        let Generation::Candidate(state) = ev else {
            return ControlFlow::Continue(());
        };
        let mut ignore = |_| {};
        if provider.validate_state(&state, &mut ignore).is_err() {
            return ControlFlow::Break(());
        }
        let Ok(true) = provider.state_constraint(&state, &mut ignore) else {
            return ControlFlow::Continue(());
        };
        let Ok(fp) = state_fp128(provider, &state, &mut ignore) else {
            return ControlFlow::Break(());
        };
        let norm = Fp128Shard::normalize(fp);
        if !seen.insert(norm) {
            return ControlFlow::Continue(());
        }
        if admitted_count == init_idx {
            if fp_lo32(norm) == expected_fp_lo32 {
                found = Some(Arc::new(state));
            }
            return ControlFlow::Break(());
        }
        admitted_count += 1;
        ControlFlow::Continue(())
    });
    if res.is_err() {
        return None;
    }
    found
}

fn replay_steps_dfs<P: TransitionProvider>(
    provider: &P,
    current: &Arc<P::State>,
    path_fps: &[u32],
    steps: &mut Vec<TraceStep<P::State, P::Action>>,
    budget: &mut usize,
) -> Option<Arc<P::State>> {
    if path_fps.is_empty() {
        return Some(Arc::clone(current));
    }
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let target_fp_lo32 = path_fps[0];
    let mut matches = Vec::new();
    let res = provider.next(current.as_ref(), &mut |ev| {
        let Generation::Candidate(edge) = ev else {
            return ControlFlow::Continue(());
        };
        let mut ignore = |_| {};
        if provider.validate_state(&edge.target, &mut ignore).is_err() {
            return ControlFlow::Continue(());
        }
        let Ok(true) = provider.state_constraint(&edge.target, &mut ignore) else {
            return ControlFlow::Continue(());
        };
        let Ok(true) = provider.action_constraint(current.as_ref(), &edge, &mut ignore) else {
            return ControlFlow::Continue(());
        };
        let Ok(fp) = state_fp128(provider, &edge.target, &mut ignore) else {
            return ControlFlow::Continue(());
        };
        if fp_lo32(Fp128Shard::normalize(fp)) == target_fp_lo32 {
            matches.push((Arc::new(edge.action), Arc::new(edge.target)));
        }
        ControlFlow::Continue(())
    });
    if res.is_err() {
        return None;
    }
    for (action, next_state) in matches {
        steps.push(TraceStep {
            action,
            target: Arc::clone(&next_state),
            target_id: None,
        });
        if let Some(final_parent) =
            replay_steps_dfs(provider, &next_state, &path_fps[1..], steps, budget)
        {
            return Some(final_parent);
        }
        steps.pop();
    }
    None
}

type ReplayViolation<P> = (
    Transition<<P as TransitionProvider>::State, <P as TransitionProvider>::Action>,
    Violation<<P as TransitionProvider>::Property>,
);

fn replay_final_transition<P: TransitionProvider>(
    provider: &P,
    parent_state: &P::State,
    target: &P::State,
    check_action_prop: bool,
) -> Option<ReplayViolation<P>> {
    let mut ignore = |_| {};
    let expected_fp = state_fp128(provider, target, &mut ignore).ok()?;
    let mut found = None;
    let res = provider.next(parent_state, &mut |ev| {
        let Generation::Candidate(edge) = ev else {
            return ControlFlow::Continue(());
        };
        let mut ig = |_| {};
        if provider.validate_state(&edge.target, &mut ig).is_err()
            || state_fp128(provider, &edge.target, &mut ig).ok() != Some(expected_fp)
        {
            return ControlFlow::Continue(());
        }
        let kind = if check_action_prop {
            provider
                .action_property(parent_state, &edge, &mut ig)
                .ok()
                .flatten()
                .map(Violation::ActionProperty)
        } else {
            provider
                .invariant_from_parent(parent_state, &edge.target, &mut ig)
                .ok()
                .flatten()
                .map(Violation::Invariant)
        };
        if let Some(kind) = kind {
            found = Some((edge, kind));
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    res.ok()?;
    found
}

fn reconstruct_deadlock_outcome<P: TransitionProvider>(
    provider: &P,
    initial: Arc<P::State>,
    parent_state: &P::State,
    steps: Vec<TraceStep<P::State, P::Action>>,
) -> Option<(SearchOutcome<P>, usize, bool)> {
    let mut has_candidate = false;
    let res = provider.next(parent_state, &mut |ev| {
        if matches!(ev, Generation::Candidate(_)) {
            has_candidate = true;
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    if res.is_err() || has_candidate {
        return None;
    }
    let witness_depth = steps.len() + 1;
    Some((
        Outcome::Violation {
            kind: Violation::Deadlock,
            witness: Some(Witness { initial, steps }),
        },
        witness_depth,
        false,
    ))
}

fn reconstruct_transition_violation<P: TransitionProvider>(
    provider: &P,
    initial: Arc<P::State>,
    (parent_state, target): (&P::State, &P::State),
    mut steps: Vec<TraceStep<P::State, P::Action>>,
    (check_action_prop, admitted_target): (bool, bool),
) -> Option<(SearchOutcome<P>, usize, bool)> {
    let (edge, kind) = replay_final_transition(provider, parent_state, target, check_action_prop)?;
    steps.push(TraceStep {
        action: Arc::new(edge.action),
        target: Arc::new(edge.target),
        target_id: None,
    });
    let witness_depth = steps.len() + 1;
    Some((
        Outcome::Violation {
            kind,
            witness: Some(Witness { initial, steps }),
        },
        witness_depth,
        admitted_target,
    ))
}

fn reconstruct_violation_outcome<P: TransitionProvider>(
    provider: &P,
    trace_log: &TraceLog,
    violation: Fp128Violation<P::State>,
) -> Option<(SearchOutcome<P>, usize, bool)> {
    let mut cur_idx = violation.parent_idx();
    let mut path_fps = Vec::with_capacity(trace_log.layers.len());
    for layer in trace_log.layers.iter().rev() {
        let entry = *layer.get(usize::try_from(cur_idx).ok()?)?;
        path_fps.push(entry.fp_lo32);
        cur_idx = entry.parent_idx;
    }
    path_fps.reverse();
    let init_idx = usize::try_from(cur_idx).ok()?;
    let expected_init_fp = *trace_log.init_fps.get(init_idx)?;
    let initial = replay_initial_state(provider, init_idx, expected_init_fp)?;
    let mut steps = Vec::with_capacity(path_fps.len() + 1);
    let mut budget = path_fps.len().saturating_add(TRACE_REPLAY_DFS_BUDGET);
    let parent_state = replay_steps_dfs(provider, &initial, &path_fps, &mut steps, &mut budget)?;
    match violation {
        Fp128Violation::Deadlock { .. } => {
            reconstruct_deadlock_outcome(provider, initial, parent_state.as_ref(), steps)
        }
        Fp128Violation::Invariant {
            target,
            admitted_target,
            ..
        } => reconstruct_transition_violation(
            provider,
            initial,
            (parent_state.as_ref(), &target),
            steps,
            (false, admitted_target),
        ),
        Fp128Violation::ActionProperty { target, .. } => reconstruct_transition_violation(
            provider,
            initial,
            (parent_state.as_ref(), &target),
            steps,
            (true, false),
        ),
    }
}

pub(super) fn finish_layer_violation<P: TransitionProvider, O: Observer<P>>(
    provider: &P,
    observer: &mut O,
    ctrl: &SharedControl<'_>,
    trace_log: Option<&TraceLog>,
    viol: Fp128Violation<P::State>,
    (generated, layer_distinct, frontier_len): (usize, usize, usize),
) -> FingerprintOutcome<P> {
    let viol_parent_idx = usize::try_from(viol.parent_idx()).unwrap_or(0);
    if let Some(log) = trace_log
        && let Some((outcome, witness_depth, admitted_target)) =
            reconstruct_violation_outcome(provider, log, viol)
    {
        let total_distinct =
            ctrl.distinct.load(Ordering::Relaxed) + layer_distinct + usize::from(admitted_target);
        let remaining_in_layer = frontier_len.saturating_sub(viol_parent_idx + 1);
        let counters = Counters {
            generated,
            distinct: total_distinct,
            queued: remaining_in_layer + layer_distinct,
        };
        return finish_report(observer, outcome, counters, witness_depth);
    }
    FingerprintOutcome::NeedsExactReplay
}
