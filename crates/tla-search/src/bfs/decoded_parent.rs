use crate::{StateId, StatePacker};

/// Decoded parent-state cache that keeps `slot_hashes` and `hash` consistent
/// with `row` across plain and hash-tracked decodes.
pub(super) struct DecodedParent<S> {
    row: Vec<u32>,
    slot_hashes: Vec<u64>,
    hash: u64,
    buf: Option<S>,
}

impl<S> Default for DecodedParent<S> {
    fn default() -> Self {
        Self {
            row: Vec::new(),
            slot_hashes: Vec::new(),
            hash: 0,
            buf: None,
        }
    }
}

impl<S> DecodedParent<S> {
    pub(super) fn decode_plain<A>(&mut self, packer: &dyn StatePacker<S, A>, id: StateId) -> &S {
        self.slot_hashes.clear();
        packer.decode_into(id, &mut self.row, &mut self.buf)
    }

    pub(super) fn decode_with_hashes<A>(
        &mut self,
        packer: &dyn StatePacker<S, A>,
        id: StateId,
    ) -> (&S, Option<(u64, &[u64])>) {
        let (state, valid) = packer.decode_into_with_hashes(
            id,
            &mut self.row,
            &mut self.slot_hashes,
            &mut self.hash,
            &mut self.buf,
            false,
        );
        let hashes = valid.then_some((self.hash, self.slot_hashes.as_slice()));
        (state, hashes)
    }

    pub(super) const fn state(&self) -> Option<&S> {
        self.buf.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::DecodedParent;
    use crate::{Node, StateId, StatePacker, Witness};

    struct HashCheckingPacker(Vec<[u32; 2]>);

    impl HashCheckingPacker {
        fn slot_hash(slot: usize, val: u32) -> u64 {
            u64::from(val).wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ (slot as u64 + 1))
        }
    }

    impl StatePacker<[u32; 2], ()> for HashCheckingPacker {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn append_nodes(&mut self, _nodes: Vec<Node<[u32; 2], ()>>) {}
        fn decode(&self, id: StateId) -> [u32; 2] {
            self.0[id.index()]
        }
        fn decode_into<'b>(
            &self,
            id: StateId,
            prev_row: &mut Vec<u32>,
            buf: &'b mut Option<[u32; 2]>,
        ) -> &'b [u32; 2] {
            let row = self.0[id.index()];
            prev_row.clear();
            prev_row.extend_from_slice(&row);
            *buf = Some(row);
            buf.as_ref().expect("just set")
        }
        fn decode_into_with_hashes<'b>(
            &self,
            id: StateId,
            prev_row: &mut Vec<u32>,
            slot_hashes: &mut Vec<u64>,
            total_hash: &mut u64,
            buf: &'b mut Option<[u32; 2]>,
            _isolate_arcs: bool,
        ) -> (&'b [u32; 2], bool) {
            let row = self.0[id.index()];
            if prev_row.len() == 2 && slot_hashes.len() == 2 {
                for (i, (&old, &new)) in prev_row.iter().zip(row.iter()).enumerate() {
                    if old != new {
                        let new_h = Self::slot_hash(i, new);
                        *total_hash = total_hash.wrapping_sub(slot_hashes[i]).wrapping_add(new_h);
                        slot_hashes[i] = new_h;
                    }
                }
                prev_row.copy_from_slice(&row);
            } else {
                prev_row.clear();
                prev_row.extend_from_slice(&row);
                slot_hashes.clear();
                let mut acc = 0_u64;
                for (i, &val) in row.iter().enumerate() {
                    let h = Self::slot_hash(i, val);
                    slot_hashes.push(h);
                    acc = acc.wrapping_add(h);
                }
                *total_hash = acc;
            }
            *buf = Some(row);
            (buf.as_ref().expect("just set"), true)
        }
        fn depth(&self, _id: StateId) -> usize {
            0
        }
        fn trace(&self, id: StateId) -> Witness<[u32; 2], ()> {
            Witness {
                initial: std::sync::Arc::new(self.0[id.index()]),
                steps: Vec::new(),
            }
        }
        fn equals_packed(&self, id: StateId, state: &[u32; 2]) -> bool {
            self.0[id.index()] == *state
        }
    }

    #[test]
    fn decoded_parent_invalidates_hashes_on_plain_decode() {
        let packer = HashCheckingPacker(vec![[1, 2], [3, 4], [3, 5]]);
        let mut cache = DecodedParent::default();

        let (s0, h0) = cache.decode_with_hashes(&packer, StateId(0));
        assert_eq!(*s0, [1, 2]);
        assert!(h0.is_some());

        // Plain decode mutates the cached row without updating slot hashes.
        let s1 = cache.decode_plain(&packer, StateId(1));
        assert_eq!(*s1, [3, 4]);

        // Subsequent hash-tracked decode must match a fresh decode's hash.
        let (s2, h2) = cache.decode_with_hashes(&packer, StateId(2));
        assert_eq!(*s2, [3, 5]);
        let mut fresh = DecodedParent::default();
        let (_, expected) = fresh.decode_with_hashes(&packer, StateId(2));
        assert_eq!(h2, expected);
    }
}
