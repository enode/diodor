use std::{
    alloc::Layout,
    borrow::Borrow,
    cell::Cell,
    collections::HashMap,
    hash::Hash,
    ops::{Deref, DerefMut, RangeFull},
    time::Instant,
    vec::Drain,
};

use crate::{Error, Limits, Resource};

const MEMORY: Error = Error::LimitExceeded(Resource::Memory);

pub(super) struct Budget {
    available: Cell<usize>,
    remaining_work: Cell<usize>,
    deadline: Option<Instant>,
    next_clock_check: Cell<usize>,
}

impl Budget {
    pub(super) fn new(limits: Limits) -> Result<Self, Error> {
        let budget = Self {
            available: Cell::new(limits.max_allocated_bytes),
            remaining_work: Cell::new(limits.max_work),
            deadline: limits.deadline,
            next_clock_check: Cell::new(limits.max_work.saturating_sub(1024)),
        };
        budget.check_deadline()?;
        Ok(budget)
    }

    pub(super) fn charge(&self, amount: usize) -> Result<(), Error> {
        let remaining = self
            .remaining_work
            .get()
            .checked_sub(amount)
            .ok_or(Error::LimitExceeded(Resource::Work))?;
        self.remaining_work.set(remaining);
        if self.deadline.is_some() && remaining <= self.next_clock_check.get() {
            self.next_clock_check.set(remaining.saturating_sub(1024));
            self.check_deadline()?;
        }
        Ok(())
    }

    pub(super) fn check_deadline(&self) -> Result<(), Error> {
        if self.deadline.is_some_and(|end| Instant::now() >= end) {
            return Err(Error::LimitExceeded(Resource::Deadline));
        }
        Ok(())
    }

    fn allocate(&self, bytes: usize) -> Result<Allocation<'_>, Error> {
        self.check_deadline()?;
        self.available
            .set(self.available.get().checked_sub(bytes).ok_or(MEMORY)?);
        Ok(Allocation {
            budget: self,
            bytes,
        })
    }
}

// A replacement buffer is charged while the old one is still live. Dropping
// scratch buffers makes their budget available to later phases and branches.
struct Allocation<'a> {
    budget: &'a Budget,
    bytes: usize,
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        self.budget
            .available
            .set(self.budget.available.get() + self.bytes);
    }
}

pub(super) struct Buffer<'a, T> {
    values: Vec<T>,
    allocation: Allocation<'a>,
}

impl<'a, T> Buffer<'a, T> {
    pub(super) const fn new(budget: &'a Budget) -> Self {
        Self {
            values: Vec::new(),
            allocation: Allocation { budget, bytes: 0 },
        }
    }

    pub(super) fn with_capacity(n: usize, budget: &'a Budget) -> Result<Self, Error> {
        let mut buffer = Self::new(budget);
        buffer.reserve_to(n)?;
        Ok(buffer)
    }

    pub(super) fn filled(n: usize, value: T, budget: &'a Budget) -> Result<Self, Error>
    where
        T: Copy,
    {
        let mut buffer = Self::with_capacity(n, budget)?;
        buffer.values.resize(n, value);
        Ok(buffer)
    }

    pub(super) fn from_slice(values: &[T], budget: &'a Budget) -> Result<Self, Error>
    where
        T: Copy,
    {
        let mut buffer = Self::with_capacity(values.len(), budget)?;
        buffer.values.extend_from_slice(values);
        Ok(buffer)
    }

    #[cold]
    fn reserve_to(&mut self, n: usize) -> Result<(), Error> {
        if n > self.values.capacity() {
            let bytes = Layout::array::<T>(n).map_err(|_| MEMORY)?.size();
            let replacement = self.allocation.budget.allocate(bytes)?;
            self.values
                .try_reserve_exact(n - self.values.len())
                .map_err(|_| Error::AllocationFailed)?;
            self.allocation = replacement;
        }
        Ok(())
    }

    pub(super) fn push(&mut self, value: T) -> Result<(), Error> {
        if self.values.len() == self.values.capacity() {
            self.reserve(1)?;
        }
        self.values.push(value);
        Ok(())
    }

    pub(super) fn extend(&mut self, values: impl ExactSizeIterator<Item = T>) -> Result<(), Error> {
        self.reserve(values.len())?;
        self.values.extend(values);
        Ok(())
    }

    fn reserve(&mut self, additional: usize) -> Result<(), Error> {
        let len = self.values.len().checked_add(additional).ok_or(MEMORY)?;
        let capacity = self.values.capacity();
        if len > capacity {
            // Large buffers grow by half so overlapping allocations consume
            // less of the budget during a reallocation.
            let growth = if capacity.saturating_mul(size_of::<T>()) >= 1 << 20 {
                capacity / 2
            } else {
                capacity
            };
            self.reserve_to(len.max(capacity.saturating_add(growth)).max(4))?;
        }
        Ok(())
    }

    pub(super) fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }

    pub(super) fn clear(&mut self) {
        self.values.clear();
    }

    pub(super) const fn capacity(&self) -> usize {
        self.values.capacity()
    }

    pub(super) fn dedup(&mut self)
    where
        T: PartialEq,
    {
        self.values.dedup();
    }

    pub(super) fn drain(&mut self, range: RangeFull) -> Drain<'_, T> {
        self.values.drain(range)
    }

    /// Transfer the allocation to the caller at the end of a budgeted call.
    pub(super) fn finish(self) -> Vec<T> {
        self.values
    }
}

impl<T> Deref for Buffer<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.values
    }
}

impl<T> DerefMut for Buffer<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.values
    }
}

impl<T: PartialEq> PartialEq for Buffer<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<T: Eq> Eq for Buffer<'_, T> {}

impl<T: Hash> Hash for Buffer<'_, T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.values.hash(state);
    }
}

impl<T> Borrow<[T]> for Buffer<'_, T> {
    fn borrow(&self) -> &[T] {
        self
    }
}

pub(super) struct Table<'a, K, V> {
    entries: HashMap<K, V>,
    allocation: Allocation<'a>,
}

impl<'a, K: Eq + Hash, V> Table<'a, K, V> {
    pub(super) fn new(budget: &'a Budget) -> Self {
        Self {
            entries: HashMap::new(),
            allocation: Allocation { budget, bytes: 0 },
        }
    }

    pub(super) fn with_capacity(n: usize, budget: &'a Budget) -> Result<Self, Error> {
        let mut table = Self::new(budget);
        table.reserve(n)?;
        Ok(table)
    }

    #[cold]
    fn reserve(&mut self, n: usize) -> Result<(), Error> {
        if n > self.entries.capacity() {
            // Estimate std's hash buckets at up to 7/8 load, with a control
            // byte per bucket and room for alignment and SIMD group padding.
            let buckets = n
                .checked_add(n.div_ceil(7))
                .and_then(usize::checked_next_power_of_two)
                .ok_or(MEMORY)?
                .max(4);
            let bytes = buckets
                .checked_mul(size_of::<(K, V)>() + 1)
                .and_then(|bytes| bytes.checked_add(align_of::<(K, V)>().max(32) + 32))
                .ok_or(MEMORY)?;
            let replacement = self.allocation.budget.allocate(bytes)?;
            self.entries
                .try_reserve(n - self.entries.len())
                .map_err(|_| Error::AllocationFailed)?;
            self.allocation = replacement;
        }
        Ok(())
    }

    pub(super) fn insert(&mut self, key: K, value: V) -> Result<Option<V>, Error> {
        if self.entries.len() == self.entries.capacity() {
            self.reserve(self.entries.len().checked_add(1).ok_or(MEMORY)?)?;
        }
        Ok(self.entries.insert(key, value))
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn finish(self) -> HashMap<K, V> {
        self.entries
    }
}

impl<K, V> Deref for Table<'_, K, V> {
    type Target = HashMap<K, V>;

    fn deref(&self) -> &HashMap<K, V> {
        &self.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_overflow_is_an_error() {
        let budget = Budget::new(Limits {
            max_allocated_bytes: usize::MAX,
            ..Limits::default()
        })
        .unwrap();
        assert!(matches!(
            Buffer::<u64>::with_capacity(usize::MAX, &budget),
            Err(MEMORY)
        ));
        assert!(matches!(
            Table::<u64, usize>::with_capacity(usize::MAX, &budget),
            Err(MEMORY)
        ));
    }

    #[test]
    fn buffers_charge_growth_overlap_and_release_on_drop() {
        let budget = Budget::new(Limits {
            max_allocated_bytes: 8,
            ..Limits::default()
        })
        .unwrap();
        {
            let mut values = Buffer::<u8>::filled(4, 0, &budget).unwrap();
            assert_eq!(values.push(0), Err(MEMORY));
            assert_eq!(values.len(), 4);
            drop(Buffer::<u8>::with_capacity(4, &budget).unwrap());
        }
        drop(Buffer::<u8>::with_capacity(8, &budget).unwrap());
    }

    #[test]
    fn work_charges_poll_the_deadline_during_a_call() {
        let mut budget = Budget::new(Limits::default()).unwrap();
        budget.deadline = Some(Instant::now());
        assert_eq!(
            budget.charge(1024),
            Err(Error::LimitExceeded(Resource::Deadline))
        );
    }
}
