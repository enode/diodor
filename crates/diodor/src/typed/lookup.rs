//! Table lookups for a whole block of states.

use super::graph::{Word, high, low};
use super::machine::{BLOCK, Column};

/// A table whose index is masked, so that it needs no check for each state.
#[derive(Debug)]
pub(super) struct Lookup {
    low: Box<[u64]>,
    /// Words above 64 bits, if an entry has any.
    high: Option<Box<[u64]>>,
    /// Entries that fail, if any do.
    fails: Option<Box<[u64]>>,
    /// The largest index, which a state that matters never exceeds.
    last: u64,
}

impl Lookup {
    pub(super) fn new(entries: &[Option<Word>]) -> Self {
        let size = entries.len().next_power_of_two();
        let at = |index: usize| entries.get(index).copied().flatten();
        let column = |part: fn(Word) -> u64| -> Box<[u64]> {
            (0..size).map(|index| at(index).map_or(0, part)).collect()
        };
        let is_wide = entries.iter().flatten().any(|word| high(*word) != 0);
        let fails = entries.iter().any(Option::is_none);
        Self {
            low: column(low),
            high: is_wide.then(|| column(high)),
            fails: fails.then(|| {
                let fails = (0..size).map(|index| u64::from(at(index).is_none()));
                fails.collect()
            }),
            last: u64::try_from(entries.len().saturating_sub(1)).unwrap_or(0),
        }
    }

    /// Fill the columns and return the states that fail.
    pub(super) fn run(&self, index: &Column, out: &mut Column, top: Option<&mut Column>) -> u64 {
        pick(&self.low, index, out);
        if let Some(top) = top {
            match &self.high {
                Some(high) => pick(high, index, top),
                None => top.fill(0),
            }
        }
        // The top bit is set where the index is past the end.
        let past = index
            .iter()
            .fold(0, |all, index| all | self.last.wrapping_sub(*index));
        let mut fails = 0;
        if past >> 63 != 0 {
            for (at, index) in index.iter().enumerate() {
                fails |= u64::from(*index > self.last) << at;
            }
        }
        if let Some(table) = &self.fails {
            let mut column = [0; BLOCK];
            pick(table, index, &mut column);
            for (at, fail) in column.iter().enumerate() {
                fails |= fail << at;
            }
        }
        fails
    }
}

/// The length of `table` is a power of two.
fn pick(table: &[u64], index: &Column, out: &mut Column) {
    for (out, index) in out.iter_mut().zip(index) {
        let at = usize::try_from(*index).unwrap_or(usize::MAX);
        *out = table[at & (table.len() - 1)];
    }
}

/// `a` in the states of `mask` and `b` in the others.
pub(super) fn blend(mask: u64, a: &Column, b: &Column, out: &mut Column) {
    if cfg!(all(target_arch = "x86_64", not(target_feature = "avx2"))) {
        // Shifts that differ between the states are slow here.
        let (out, _) = out.as_chunks_mut::<4>();
        let ((a, _), (b, _)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
        for (at, ((out, a), b)) in out.iter_mut().zip(a).zip(b).enumerate() {
            let lanes = &LANES[usize::try_from((mask >> (4 * at)) & 15).unwrap_or(0)];
            for (((out, a), b), lane) in out.iter_mut().zip(a).zip(b).zip(lanes) {
                *out = b ^ ((a ^ b) & lane);
            }
        }
        return;
    }
    for (at, ((out, a), b)) in out.iter_mut().zip(a).zip(b).enumerate() {
        let all = 0_u64.wrapping_sub((mask >> at) & 1);
        *out = (a & all) | (b & !all);
    }
}

/// A whole word for each bit of the index.
static LANES: [[u64; 4]; 16] = {
    let mut lanes = [[0; 4]; 16];
    let mut index = 0;
    while index < 16 {
        let mut at = 0;
        while at < 4 {
            if (index >> at) & 1 == 1 {
                lanes[index][at] = u64::MAX;
            }
            at += 1;
        }
        index += 1;
    }
    lanes
};

#[cfg(test)]
mod tests {
    use super::{BLOCK, Column, LANES, Lookup, blend};

    fn column(of: impl Fn(u64) -> u64) -> Column {
        let mut column = [0; BLOCK];
        for (out, at) in column.iter_mut().zip(0..) {
            *out = of(at);
        }
        column
    }

    #[test]
    fn a_lookup_fails_where_there_is_no_entry() {
        let table = Lookup::new(&[Some(7), None, Some(1 << 70 | 3)]);
        let (mut out, mut top) = ([0; BLOCK], [0; BLOCK]);
        let fails = table.run(&column(|at| at % 5), &mut out, Some(&mut top));
        for at in 0..BLOCK {
            let expected = match at % 5 {
                0 => Some((7, 0)),
                2 => Some((3, 64)),
                _ => None,
            };
            let found = ((fails >> at) & 1 == 0).then(|| (out[at], top[at]));
            assert_eq!(found, expected, "state {at}");
        }
        let all = Lookup::new(&[Some(4), Some(5), Some(6)]);
        assert_eq!(all.run(&column(|at| at % 3), &mut out, None), 0);
        assert_eq!(out, column(|at| 4 + at % 3));
        assert_eq!(
            all.run(&column(|at| u64::from(at == 9) << 63), &mut out, None),
            1 << 9
        );
    }

    #[test]
    fn a_blend_takes_each_state_from_one_side() {
        let (a, b) = (column(|at| at * 3), column(|at| !at));
        for mask in [0, u64::MAX, 0x1234_5678_9abc_def0, 1, 1 << 63] {
            let mut out = [0; BLOCK];
            blend(mask, &a, &b, &mut out);
            for at in 0..BLOCK {
                let side = if (mask >> at) & 1 == 1 { a[at] } else { b[at] };
                assert_eq!(out[at], side, "state {at} of {mask:x}");
            }
        }
        assert_eq!(LANES[5], [u64::MAX, 0, u64::MAX, 0]);
    }
}
