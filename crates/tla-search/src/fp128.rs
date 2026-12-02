//! Opt-in 128-bit fingerprint visited set for safety-only BFS.
//!
//! Stores only 16-byte `u128` fingerprints across 64 sharded open-addressed
//! tables plus the active BFS frontier (`current_layer` + `next_layer`),
//! dropping completed layers immediately. If a safety violation or evaluation
//! error is encountered, returns [`FingerprintOutcome::NeedsExactReplay`] so
//! the caller can reconstruct the exact counterexample trace via exact BFS.

mod atomic;
mod driver;
mod expand;
mod frontier;
mod sink;
mod table;
mod trace;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::available_parallelism;

use crate::{ProviderError, Report, TransitionProvider, Workers};

pub use driver::{search_fingerprint, search_fingerprint_packed};
pub(crate) use table::WorkerFp128Cache;

const PARALLEL_LAYER_THRESHOLD: usize = 16;

#[inline]
fn fp_lo32(norm_fp: u128) -> u32 {
    u32::try_from(norm_fp & u128::from(u32::MAX)).unwrap_or(0)
}

enum Fp128Violation<S> {
    Deadlock {
        parent_idx: u32,
    },
    Invariant {
        parent_idx: u32,
        target: S,
        admitted_target: bool,
    },
    ActionProperty {
        parent_idx: u32,
        target: S,
    },
}

impl<S> Fp128Violation<S> {
    const fn parent_idx(&self) -> u32 {
        match self {
            Self::Deadlock { parent_idx }
            | Self::Invariant { parent_idx, .. }
            | Self::ActionProperty { parent_idx, .. } => *parent_idx,
        }
    }
}

#[inline]
fn claim_guided_range(cursor: &AtomicUsize, len: usize, workers: usize) -> Option<Range<usize>> {
    let denom = (workers * 4).max(4);
    let mut start = cursor.load(Ordering::Relaxed);
    while start < len {
        let remaining = len - start;
        let chunk = (remaining / denom).clamp(4, 2048).min(remaining);
        let end = start + chunk;
        match cursor.compare_exchange_weak(start, end, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(start..end),
            Err(observed) => start = observed,
        }
    }
    None
}

/// Result of a safety-only 128-bit fingerprint BFS.
pub enum FingerprintOutcome<P: TransitionProvider> {
    /// Search finished cleanly (exhausted state space, hit `--max-states`, or
    /// failed during preprocessing/observer I/O) without needing exact replay.
    Complete(Box<Report<P>>),
    /// Search encountered a safety violation (invariant, property, deadlock)
    /// or evaluation error; caller should replay exact BFS to reconstruct the
    /// exact counterexample trace.
    NeedsExactReplay,
}

impl<P: TransitionProvider> std::fmt::Debug for FingerprintOutcome<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Complete(_) => f.write_str("FingerprintOutcome::Complete(..)"),
            Self::NeedsExactReplay => f.write_str("FingerprintOutcome::NeedsExactReplay"),
        }
    }
}

fn resolve_worker_count(workers: Workers) -> usize {
    match workers {
        Workers::Serial => 1,
        Workers::Count(n) => n.get(),
        Workers::Auto => available_parallelism().map_or(1, std::num::NonZeroUsize::get),
    }
}

fn state_fp128<P: TransitionProvider>(
    provider: &P,
    state: &P::State,
    emit: &mut dyn FnMut(P::Effect),
) -> Result<u128, ProviderError<P::Error>> {
    if let Some(fp) = provider.direct_fingerprint128(state) {
        return Ok(fp);
    }
    let key = provider.visited_key(state, emit)?;
    Ok(provider.key_fingerprint128(&key))
}
