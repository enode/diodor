use std::ops::ControlFlow;
use std::sync::Arc;

use crate::{Node, Observer, StateId, TraceStep, TransitionProvider, Witness};

use super::{Search, SearchResult};

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
> Search<'_, P, O, F, S>
{
    pub(super) fn trace_to(&self, mut state_id: StateId) -> Witness<P::State, P::Action> {
        let packed_len = self.packed.as_ref().map_or(0, |p| p.len());
        let mut steps = Vec::new();
        // bound: each predecessor has a lower discovery index, ending at an initial state.
        loop {
            if let Some(packer) = &self.packed
                && state_id.index() < packed_len
            {
                let mut witness = packer.trace(state_id);
                steps.reverse();
                witness.steps.extend(steps);
                return witness;
            }
            let node = &self.graph.states[state_id.index() - packed_len];
            let Some(previous) = &node.predecessor else {
                steps.reverse();
                return Witness {
                    initial: Arc::clone(&node.state),
                    steps,
                };
            };
            steps.push(TraceStep {
                action: Arc::clone(&previous.action),
                target: Arc::clone(&node.state),
                target_id: Some(state_id),
            });
            state_id = previous.from;
        }
    }

    pub(super) fn trace_through(
        &self,
        parent: StateId,
        target: Arc<P::State>,
        action: Arc<P::Action>,
        target_id: Option<StateId>,
    ) -> Witness<P::State, P::Action> {
        let mut witness = self.trace_to(parent);
        witness.steps.push(TraceStep {
            action,
            target,
            target_id,
        });
        witness
    }
}

pub(super) fn first_predecessor(
    new: bool,
    parent: StateId,
    depth_of: impl FnOnce(StateId) -> usize,
) -> Option<(StateId, usize)> {
    new.then(|| (parent, depth_of(parent) + 1))
}

pub(super) fn commit_callback<P: TransitionProvider>(
    result: &mut SearchResult<P>,
    commit: impl FnOnce() -> SearchResult<P>,
) -> ControlFlow<()> {
    if result.is_ok() {
        *result = commit();
    }
    if result.is_ok() {
        ControlFlow::Continue(())
    } else {
        ControlFlow::Break(())
    }
}

pub(super) fn trace_in<S, A>(states: &[Node<S, A>], mut state_id: StateId) -> Witness<S, A> {
    let mut steps = Vec::new();
    // bound: each predecessor has a lower discovery index, ending at an initial state.
    loop {
        let node = &states[state_id.index()];
        let Some(previous) = &node.predecessor else {
            steps.reverse();
            return Witness {
                initial: Arc::clone(&node.state),
                steps,
            };
        };
        steps.push(TraceStep {
            action: Arc::clone(&previous.action),
            target: Arc::clone(&node.state),
            target_id: Some(state_id),
        });
        state_id = previous.from;
    }
}
