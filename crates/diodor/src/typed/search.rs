//! Breadth-first search over packed rows.
//!
//! Workers expand blocks of one layer and add successors to a visited set
//! split into shards. The counts do not depend on the order, so they are the
//! same for any number of workers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use rayon::ThreadPool;

use super::machine::{BLOCK, Column, Machine};
use super::plan::Plan;
use super::{Decline, Result};

type Row<const L: usize> = [u64; L];
/// Rows on their way to a shard, each with its hash.
type Batch<const L: usize> = Vec<(u64, Row<L>)>;

/// The top bit of a stored row's last word. The layout never uses it.
const PRESENT: u64 = 1 << 63;
const FIRST_CAPACITY: usize = 1 << 10;
/// Blocks a worker takes at a time.
const TAKE: usize = 8;
/// Rows a worker collects for a shard before it locks the shard.
const BATCH: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Counts {
    pub(super) generated: usize,
    pub(super) distinct: usize,
    pub(super) depth: usize,
}

/// Mix every word of a row into 64 bits.
fn hash<const L: usize>(row: &Row<L>) -> u64 {
    const FACTOR: u64 = 0xA076_1D64_78BD_642F;
    let mut hash = 0x9E37_79B9_7F4A_7C15_u64;
    for word in row {
        let product = u128::from(hash ^ word) * u128::from(FACTOR ^ word.rotate_left(32));
        hash = super::graph::low(product) ^ super::graph::high(product);
    }
    let product = u128::from(hash) * u128::from(FACTOR);
    super::graph::low(product) ^ super::graph::high(product)
}

/// Part of the visited set: an open-addressing table of whole rows.
#[derive(Debug)]
struct Shard<const L: usize> {
    table: Vec<Row<L>>,
    len: usize,
    /// Rows added during this layer.
    fresh: Vec<Row<L>>,
}

impl<const L: usize> Shard<L> {
    fn new() -> Self {
        Self {
            table: vec![[0; L]; FIRST_CAPACITY],
            len: 0,
            fresh: Vec::new(),
        }
    }

    fn slot(hash: u64, capacity: usize) -> usize {
        usize::try_from(hash).unwrap_or(0) & (capacity - 1)
    }

    /// Where `row` is, or the free place it belongs.
    fn find(table: &[Row<L>], row: &Row<L>, hash: u64) -> usize {
        let mut at = Self::slot(hash, table.len());
        while table[at][L - 1] & PRESENT != 0 && table[at] != *row {
            at = (at + 1) & (table.len() - 1);
        }
        at
    }

    fn reserve(&mut self, additional: usize) {
        if (self.len + additional) * 2 <= self.table.len() {
            return;
        }
        let capacity = ((self.len + additional) * 2).next_power_of_two();
        let mut table = vec![[0; L]; capacity];
        for row in self.table.iter().filter(|row| row[L - 1] & PRESENT != 0) {
            let at = Self::find(&table, row, hash(row));
            table[at] = *row;
        }
        self.table = table;
    }

    fn insert_all(&mut self, rows: &mut Batch<L>) {
        self.reserve(rows.len());
        for (hash, row) in rows.drain(..) {
            let at = Self::find(&self.table, &row, hash);
            if self.table[at][L - 1] & PRESENT == 0 {
                self.table[at] = row;
                self.fresh.push(row);
                self.len += 1;
            }
        }
    }
}

/// One worker's evaluator, counts and rows on their way to the shards.
#[derive(Debug)]
struct Worker<'c, const L: usize> {
    machine: Machine<'c>,
    outgoing: Vec<Batch<L>>,
    images: Vec<Row<L>>,
    generated: usize,
    distinct: usize,
}

struct Search<'c, const L: usize> {
    plan: &'c Plan,
    check_deadlock: bool,
    shards: Vec<Mutex<Shard<L>>>,
    /// The rows of the current layer, a part for each shard.
    layer: Vec<Vec<Row<L>>>,
    /// Set when the ordinary engine has to take over.
    stopped: AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<const L: usize> Search<'_, L> {
    fn send(&self, outgoing: &mut [Batch<L>], shard: usize) {
        lock(&self.shards[shard]).insert_all(&mut outgoing[shard]);
    }

    /// Check and expand up to 64 states.
    fn expand(&self, worker: &mut Worker<'_, L>, states: &[Row<L>]) {
        let Some(first) = states.first() else {
            return;
        };
        let machine = &mut worker.machine;
        for (word, column) in machine.rows.iter_mut().enumerate() {
            // Unused places repeat the first state, and are masked off.
            column.fill(first[word]);
            for (out, state) in column.iter_mut().zip(states) {
                *out = state[word];
            }
        }
        let all = u64::MAX >> (BLOCK - states.len());
        machine.start();
        let mut inside = all;
        for constraint in &self.plan.roots.constraints {
            inside = machine.holds(*constraint, inside);
        }
        for invariant in &self.plan.roots.invariants {
            // TLC also checks states that a constraint excludes.
            machine.failed |= machine.holds(*invariant, all) != all;
        }
        let mut moved = 0;
        let (outgoing, generated) = (&mut worker.outgoing, &mut worker.generated);
        let images = &mut worker.images;
        let step = &self.plan.roots.step;
        machine.step(
            step,
            (inside, None),
            &mut |rows: &[Column; L], live, times| {
                moved |= live;
                *generated += times.map_or_else(|| to_count(live), |times| sum(times, live));
                self.collect((outgoing, images), rows, live);
            },
        );
        let stuck = self.check_deadlock && moved != inside;
        if machine.failed || stuck {
            self.stopped.store(true, Ordering::Relaxed);
        }
        worker.distinct += to_count(inside);
    }

    fn collect(
        &self,
        (outgoing, images): (&mut [Batch<L>], &mut Vec<Row<L>>),
        rows: &[Column; L],
        live: u64,
    ) {
        let mut rest = live;
        while rest != 0 {
            let at = usize::try_from(rest.trailing_zeros()).unwrap_or(0);
            rest &= rest - 1;
            let mut row = [0; L];
            for (out, column) in row.iter_mut().zip(rows) {
                *out = column[at];
            }
            if let Some(group) = &self.plan.symmetry {
                // Parts that did not change still have the parent's bit.
                row[L - 1] &= !PRESENT;
                row = group.smallest(&row, images);
            }
            row[L - 1] |= PRESENT;
            let hash = hash(&row);
            // The table uses the low bits.
            let shard = usize::try_from(hash >> 48).unwrap_or(0) & (self.shards.len() - 1);
            outgoing[shard].push((hash, row));
            if outgoing[shard].len() >= BATCH {
                self.send(outgoing, shard);
            }
        }
    }

    /// Take blocks of the layer until none is left.
    fn work(&self, worker: &mut Worker<'_, L>, next: &AtomicUsize) {
        let mut take = next.fetch_add(1, Ordering::Relaxed);
        while !self.stopped.load(Ordering::Relaxed)
            && let Some(states) = self.piece(take)
        {
            for block in states.chunks(BLOCK) {
                self.expand(worker, block);
            }
            take = next.fetch_add(1, Ordering::Relaxed);
        }
        for shard in 0..self.shards.len() {
            self.send(&mut worker.outgoing, shard);
        }
    }

    /// The states of one piece of work, counted across the layer's parts.
    fn piece(&self, mut index: usize) -> Option<&[Row<L>]> {
        const SIZE: usize = TAKE * BLOCK;
        for part in &self.layer {
            let pieces = part.len().div_ceil(SIZE);
            if index < pieces {
                let start = index * SIZE;
                return part.get(start..part.len().min(start + SIZE));
            }
            index -= pieces;
        }
        None
    }

    /// Make the rows added so far the next layer. Returns how many there are.
    fn advance(&mut self) -> usize {
        for (shard, part) in self.shards.iter_mut().zip(&mut self.layer) {
            let shard = shard.get_mut().unwrap_or_else(PoisonError::into_inner);
            part.clear();
            std::mem::swap(&mut shard.fresh, part);
        }
        self.layer.iter().map(Vec::len).sum()
    }
}

fn sum(times: &Column, live: u64) -> usize {
    let counted = times
        .iter()
        .enumerate()
        .filter(|(at, _)| (live >> at) & 1 == 1);
    let total = counted.fold(0_u64, |total, (_, times)| total.saturating_add(*times));
    usize::try_from(total).unwrap_or(usize::MAX)
}

fn to_count(mask: u64) -> usize {
    usize::try_from(mask.count_ones()).unwrap_or(0)
}

fn search<const L: usize>(
    plan: &Plan,
    check_deadlock: bool,
    pool: Option<&ThreadPool>,
) -> Result<Counts> {
    let workers = pool.map_or(1, ThreadPool::current_num_threads);
    let shards = if workers == 1 { 1 } else { 64 };
    let mut search: Search<'_, L> = Search {
        plan,
        check_deadlock,
        shards: (0..shards).map(|_| Mutex::new(Shard::new())).collect(),
        layer: vec![Vec::new(); shards],
        stopped: AtomicBool::new(false),
    };
    let mut team: Vec<Mutex<Worker<'_, L>>> = (0..workers)
        .map(|_| {
            Mutex::new(Worker {
                machine: Machine::new(plan),
                outgoing: vec![Vec::new(); shards],
                images: Vec::new(),
                generated: 0,
                distinct: 0,
            })
        })
        .collect();
    let mut counts = Counts {
        generated: 0,
        distinct: 0,
        depth: 1,
    };
    add_initial(&search, plan, &mut counts);
    let (mut depth, mut waiting) = (0, search.advance());
    while waiting > 0 {
        depth += 1;
        let next = AtomicUsize::new(0);
        match pool {
            Some(pool) if waiting > TAKE * BLOCK => {
                pool.broadcast(|context| {
                    search.work(&mut lock(&team[context.index()]), &next);
                });
            }
            _ => search.work(&mut lock(&team[0]), &next),
        }
        if search.stopped.load(Ordering::Relaxed) {
            return Err(Decline("violation, deadlock or evaluation error"));
        }
        let before = counts.distinct;
        counts.distinct = total(&mut team, |worker| worker.distinct);
        if counts.distinct > before {
            counts.depth = depth;
        }
        waiting = search.advance();
    }
    counts.generated += total(&mut team, |worker| worker.generated);
    Ok(counts)
}

fn total<const L: usize>(
    team: &mut [Mutex<Worker<'_, L>>],
    count: impl Fn(&Worker<'_, L>) -> usize,
) -> usize {
    team.iter_mut()
        .map(|worker| count(worker.get_mut().unwrap_or_else(PoisonError::into_inner)))
        .sum()
}

fn add_initial<const L: usize>(search: &Search<'_, L>, plan: &Plan, counts: &mut Counts) {
    let mut outgoing = vec![Vec::new(); search.shards.len()];
    for words in plan.initial.chunks_exact(plan.words) {
        let mut row = [0; L];
        for (out, word) in row.iter_mut().zip(words) {
            *out = *word;
        }
        counts.generated += 1;
        let columns = row.map(|word| [word; BLOCK]);
        search.collect((&mut outgoing, &mut Vec::new()), &columns, 1);
    }
    for shard in 0..search.shards.len() {
        search.send(&mut outgoing, shard);
    }
}

/// Explore every state. Fails if there is anything to report but the counts.
pub(super) fn run(plan: &Plan, check_deadlock: bool, pool: Option<&ThreadPool>) -> Result<Counts> {
    match plan.words {
        1 => search::<1>(plan, check_deadlock, pool),
        2 => search::<2>(plan, check_deadlock, pool),
        3 => search::<3>(plan, check_deadlock, pool),
        4 => search::<4>(plan, check_deadlock, pool),
        5 | 6 => search::<6>(plan, check_deadlock, pool),
        7 | 8 => search::<8>(plan, check_deadlock, pool),
        9..=12 => search::<12>(plan, check_deadlock, pool),
        13..=16 => search::<16>(plan, check_deadlock, pool),
        _ => Err(Decline("large state")),
    }
}
