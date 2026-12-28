//! Serial commits that skip the general candidate pipeline because the provider
//! has already keyed and checked the successor.

use std::sync::Arc;

use crate::{Observer, Phase, StateId, StatePacker, TransitionProvider, Violation};

use super::serial::{PackedRowSlice, packed_row_slice};
use super::{NextEdge, Search, SearchResult};

pub(super) fn commit_serial_packed_row_slice<P: TransitionProvider, O, F, S>(
    search: &mut Search<'_, P, O, F, S>,
    parent: StateId,
    (hash, ord, vacant): (u64, u32, Option<(usize, usize)>),
    row: PackedRowSlice<'_>,
) -> bool {
    let Some(packer) = search.packed.as_deref_mut() else {
        return false;
    };
    let depth = packer.depth(parent) + 1;
    let next_id = StateId(packer.len());
    search
        .direct_visited
        .insert_unique_at_vacant(hash, next_id, vacant);
    match row {
        PackedRowSlice::U8(r) => packer.append_packed_row_u8_ordinal(r, parent, ord, depth),
        PackedRowSlice::U16(r) => packer.append_packed_row_u16_ordinal(r, parent, ord, depth),
        PackedRowSlice::U32(r) => packer.append_packed_row_ordinal(r, parent, ord, depth),
    }
    search.max_depth = search.max_depth.max(depth);
    search.ready = packer.len();
    search.generated += 1;
    true
}

pub(super) fn commit_serial_packed_row<P: TransitionProvider, O, F, S>(
    search: &mut Search<'_, P, O, F, S>,
    parent: StateId,
    (hash, ord, packed_u8, vacant): (u64, u32, bool, Option<(usize, usize)>),
    (row_buf_u8, row_buf): (&[u8], &[u32]),
) -> bool {
    let row = packed_row_slice(packed_u8, row_buf_u8, row_buf);
    commit_serial_packed_row_slice(search, parent, (hash, ord, vacant), row)
}

impl<
    P: TransitionProvider,
    O: Observer<P>,
    F: FnMut(P::Action) -> Arc<P::Action>,
    S: FnMut(&P::State, &P::State) -> bool,
> Search<'_, P, O, F, S>
{
    /// Whether visited states are keyed by canonical fingerprint and nothing
    /// needs to see each raw successor.
    pub(super) fn serial_sym_fp_active(&self) -> bool {
        self.graph.edges.is_none()
            && !self.observer.observes_raw_successors()
            && !self.sym_fp_visited.is_empty()
    }

    pub(super) fn probe_sym_fp(
        &self,
        canon_fp: u128,
        (scratch_row, scratch_buf): (&mut Vec<u32>, &mut Option<P::State>),
        matches_packed: &mut dyn FnMut(&dyn std::any::Any, StateId, u16) -> Option<bool>,
        matches_state: &mut dyn FnMut(&P::State, u16) -> bool,
    ) -> Option<bool> {
        if !self.serial_sym_fp_active() {
            return None;
        }
        let packed = self.packed.as_deref();
        let packed_len = packed.map_or(0, StatePacker::len);
        let states = &self.graph.states;
        let found = self.sym_fp_visited.get(canon_fp, |id, stored_perm| {
            let Some(store) = packed.filter(|_| id.index() < packed_len) else {
                return matches_state(&states[id.index() - packed_len].state, stored_perm);
            };
            if let Some(packer_any) = store.as_any()
                && let Some(equal) = matches_packed(packer_any, id, stored_perm)
            {
                return equal;
            }
            matches_state(store.decode_into(id, scratch_row, scratch_buf), stored_perm)
        });
        Some(found.is_some())
    }

    /// Admit a successor that [`Self::probe_sym_fp`] just reported as unseen.
    /// The provider has already validated it and checked its constraints and
    /// action properties, so only an unproved invariant is left to evaluate.
    pub(super) fn commit_unseen_sym_fp(
        &mut self,
        (parent, parent_state): (StateId, &P::State),
        edge: NextEdge<P>,
        (canon_fp, perm): (u128, u16),
        prove_inv: &mut dyn FnMut() -> bool,
    ) -> SearchResult<P> {
        self.generated += 1;
        let next_id = StateId(self.total_states());
        self.sym_fp_visited
            .get_or_insert(canon_fp, perm, |_, _| false, next_id);
        let checked = if prove_inv() {
            Ok(None)
        } else {
            self.evaluate(Phase::Invariant, |p, emit| {
                p.invariant_from_parent(parent_state, &edge.target, emit)
            })
            .map(|property| property.map(Violation::Invariant))
        };
        self.record_successor(parent, edge, (Some(next_id), true), checked)
    }
}
