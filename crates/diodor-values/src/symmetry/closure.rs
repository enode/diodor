//! Closes a set of symmetry generators under composition.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use crate::fast_hash::FastBuildHasher;

use super::{ModelPermutation, SymmetryError, spend};

/// Images held at once. A group this large exceeds the reduction budget anyway.
const MAX_IMAGES: usize = 1 << 22;

fn at(index: u32) -> usize {
    usize::try_from(index).unwrap_or(usize::MAX)
}

/// A permutation as image indices over the sorted moved names. Sorting keeps
/// index equality and name equality the same relation.
struct Dense {
    images: Box<[u32]>,
    moved: usize,
}

impl Dense {
    fn new(images: Box<[u32]>) -> Self {
        let moved = images
            .iter()
            .enumerate()
            .filter(|&(index, &image)| index != at(image))
            .count();
        Self { images, moved }
    }
}

/// Extends `permutations`, whose first element is the identity and whose others
/// are distinct generators, to the group they generate.
///
/// In a finite permutation monoid, positive powers also give each inverse, so
/// the original generators are composed with each new batch. New elements keep
/// their discovery order because it decides between equal representatives.
///
/// # Errors
///
/// Returns an error once the compositions exhaust `budget`.
pub(super) fn close(
    permutations: &mut Vec<ModelPermutation>,
    budget: &mut usize,
) -> Result<(), SymmetryError> {
    let moved: BTreeSet<&Arc<str>> = permutations.iter().flat_map(|p| p.0.keys()).collect();
    let names: Vec<Arc<str>> = moved.into_iter().cloned().collect();
    let index_of = |name: &Arc<str>| {
        names
            .binary_search(name)
            .ok()
            .and_then(|index| u32::try_from(index).ok())
            .ok_or(SymmetryError::WorkLimit)
    };
    let check_size = |count: usize| {
        if names.len().saturating_mul(count) > MAX_IMAGES {
            return Err(SymmetryError::WorkLimit);
        }
        Ok(())
    };
    check_size(permutations.len())?;
    let mut group = Vec::with_capacity(permutations.len());
    for permutation in &*permutations {
        let images = names
            .iter()
            .map(|name| index_of(permutation.0.get(name).unwrap_or(name)))
            .collect::<Result<Box<[u32]>, _>>()?;
        group.push(Dense::new(images));
    }
    let mut known: HashSet<Box<[u32]>, FastBuildHasher> =
        group.iter().map(|p| p.images.clone()).collect();
    let generators = group.len();
    let mut composed = vec![0_u32; names.len()];
    let mut start = 1;
    while start < group.len() {
        let end = group.len();
        for left in 1..generators {
            for right in start..end {
                let (first, second) = (&group[left], &group[right]);
                spend(budget, 1 + first.moved + second.moved)?;
                for (slot, &mid) in composed.iter_mut().zip(&first.images) {
                    *slot = second.images[at(mid)];
                }
                if !known.contains(composed.as_slice()) {
                    check_size(group.len() + 1)?;
                    let images: Box<[u32]> = composed.as_slice().into();
                    known.insert(images.clone());
                    group.push(Dense::new(images));
                }
            }
        }
        start = end;
    }
    permutations.extend(group[generators..].iter().map(|permutation| {
        let renamed: BTreeMap<_, _> = permutation
            .images
            .iter()
            .enumerate()
            .filter(|&(index, &image)| index != at(image))
            .map(|(index, &image)| (Arc::clone(&names[index]), Arc::clone(&names[at(image)])))
            .collect();
        ModelPermutation(renamed)
    }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permutation(pairs: &[(&str, &str)]) -> ModelPermutation {
        ModelPermutation(
            pairs
                .iter()
                .map(|&(from, to)| (Arc::from(from), Arc::from(to)))
                .collect(),
        )
    }

    /// Apply left and then right. Their domains may overlap.
    fn then(
        left: &ModelPermutation,
        right: &ModelPermutation,
        budget: &mut usize,
    ) -> Result<ModelPermutation, SymmetryError> {
        spend(budget, 1 + left.0.len() + right.0.len())?;
        let mut result = BTreeMap::new();
        for (source, mid) in &left.0 {
            let target = right.0.get(mid).unwrap_or(mid);
            if source != target {
                result.insert(Arc::clone(source), Arc::clone(target));
            }
        }
        for (source, target) in &right.0 {
            if !left.0.contains_key(source) {
                result.insert(Arc::clone(source), Arc::clone(target));
            }
        }
        debug_assert!(
            result.iter().all(|(k, v)| k != v),
            "composed ModelPermutation must not store fixed points"
        );
        Ok(ModelPermutation(result))
    }

    /// The map-based closure this module replaces, kept as the oracle.
    fn reference(
        permutations: &mut Vec<ModelPermutation>,
        budget: &mut usize,
    ) -> Result<(), SymmetryError> {
        let mut known: BTreeSet<_> = permutations.iter().cloned().collect();
        let generators = permutations.len();
        let mut start = 1;
        while start < permutations.len() {
            let end = permutations.len();
            for generator in 1..generators {
                for right in start..end {
                    let next = then(&permutations[generator], &permutations[right], budget)?;
                    if known.insert(next.clone()) {
                        permutations.push(next);
                    }
                }
            }
            start = end;
        }
        Ok(())
    }

    #[test]
    fn closure_matches_map_composition_in_order_and_budget() {
        let identity = permutation(&[]);
        let cases = [
            vec![identity.clone()],
            vec![identity.clone(), permutation(&[("a", "b"), ("b", "a")])],
            vec![
                identity.clone(),
                permutation(&[("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]),
                permutation(&[("a", "b"), ("b", "a")]),
                permutation(&[("x", "y"), ("y", "x")]),
            ],
            vec![
                identity,
                permutation(&[("b", "c"), ("c", "b")]),
                permutation(&[("a", "e"), ("e", "a"), ("c", "d"), ("d", "c")]),
            ],
        ];
        for generators in cases {
            for limit in [0, 7, 100, 1_000_000] {
                let (mut actual, mut expected) = (generators.clone(), generators.clone());
                let (mut actual_budget, mut expected_budget) = (limit, limit);
                let result = close(&mut actual, &mut actual_budget);
                assert_eq!(result, reference(&mut expected, &mut expected_budget));
                if result.is_ok() {
                    assert_eq!(actual, expected);
                }
                assert_eq!(actual_budget, expected_budget);
            }
        }
    }
}
