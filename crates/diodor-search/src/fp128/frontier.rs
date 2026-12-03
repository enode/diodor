use std::sync::atomic::AtomicUsize;

use rayon::prelude::*;

use crate::{StateId, StatePacker, TransitionProvider};

use super::PARALLEL_LAYER_THRESHOLD;
use super::atomic::{Fp128Visited, LayeredFp128Table};
use super::expand::{
    PackedScratch, expand_chunk, expand_dense_cursor, expand_packed_cursor, expand_packed_range,
};
use super::sink::{ChunkOutput, SharedControl};

pub(super) enum Frontier<S, A> {
    Packed {
        packer: Box<dyn StatePacker<S, A>>,
        len: usize,
    },
    Dense(Vec<S>),
}

impl<S: Send, A> Frontier<S, A> {
    pub(super) fn from_initial(
        packer: Option<Box<dyn StatePacker<S, A>>>,
        states: Vec<S>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Self {
        let Some(packer) = packer else {
            return Self::Dense(states);
        };
        let mut frontier = Self::Packed { packer, len: 0 };
        let initial: Vec<(Option<StateId>, S)> = states.into_iter().map(|s| (None, s)).collect();
        let initial_len = initial.len();
        frontier.advance(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            initial,
            initial_len,
            pool,
        );
        frontier
    }

    pub(super) const fn len(&self) -> usize {
        match self {
            Self::Packed { len, .. } => *len,
            Self::Dense(states) => states.len(),
        }
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(super) fn advance(
        &mut self,
        packed_u8_chunks: Vec<Vec<u8>>,
        packed_u16_chunks: Vec<Vec<u16>>,
        hybrid_chunks: Vec<Box<dyn std::any::Any + Send>>,
        next: Vec<(Option<StateId>, S)>,
        total_rows: usize,
        pool: Option<&rayon::ThreadPool>,
    ) {
        match self {
            Self::Packed { packer, len } => {
                let use_par =
                    pool.is_some() && (*len >= 4096 || total_rows >= 4096 || next.len() >= 4096);
                let res = if let Some(tp) = pool
                    && use_par
                {
                    tp.install(|| {
                        packer.replace_frontier_chunked(
                            packed_u8_chunks,
                            packed_u16_chunks,
                            hybrid_chunks,
                            next,
                        )
                    })
                } else {
                    packer.replace_frontier_chunked(
                        packed_u8_chunks,
                        packed_u16_chunks,
                        hybrid_chunks,
                        next,
                    )
                };
                match res {
                    Ok(new_len) => *len = new_len,
                    Err(unpacked) => {
                        *self = Self::Dense(unpacked.into_iter().map(|(_, s)| s).collect());
                    }
                }
            }
            Self::Dense(states) => {
                *states = next.into_iter().map(|(_, s)| s).collect();
            }
        }
    }
}

pub(super) struct BfsLayersDone<S, A> {
    pub(super) generated: usize,
    pub(super) depth: usize,
    pub(super) frontier: Frontier<S, A>,
}

fn expand_packed_parallel<P: TransitionProvider>(
    provider: &P,
    packer: &mut dyn StatePacker<P::State, P::Action>,
    len: usize,
    visited: &LayeredFp128Table,
    ctrl: &SharedControl<'_>,
    tp: &rayon::ThreadPool,
) -> Vec<ChunkOutput<P::State, P::Effect>> {
    let num_tasks = tp.current_num_threads().max(1).min(len.div_ceil(4));
    let spares: Vec<(Vec<u8>, Vec<u16>, crate::HybridChunkSlot)> = (0..num_tasks)
        .map(|_| {
            (
                packer.take_spare_packed_u8_buf(),
                packer.take_spare_packed_u16_buf(),
                packer.take_spare_hybrid_chunk(),
            )
        })
        .collect();
    let packer_ref: &dyn StatePacker<P::State, P::Action> = &*packer;
    let cursor = AtomicUsize::new(0);
    tp.install(|| {
        spares
            .into_par_iter()
            .map(|spare| {
                expand_packed_cursor(
                    provider,
                    packer_ref,
                    (len, num_tasks),
                    &cursor,
                    visited,
                    ctrl,
                    spare,
                )
            })
            .collect()
    })
}

fn expand_dense_parallel<P: TransitionProvider>(
    provider: &P,
    current_layer: &[P::State],
    visited: &LayeredFp128Table,
    ctrl: &SharedControl<'_>,
    tp: &rayon::ThreadPool,
) -> Vec<ChunkOutput<P::State, P::Effect>> {
    let num_tasks = tp
        .current_num_threads()
        .max(1)
        .min(current_layer.len().div_ceil(4));
    let cursor = AtomicUsize::new(0);
    tp.install(|| {
        (0..num_tasks)
            .into_par_iter()
            .map(|_| {
                expand_dense_cursor(provider, current_layer, num_tasks, &cursor, visited, ctrl)
            })
            .collect()
    })
}

pub(super) struct LayerExpansion<S, F> {
    pub(super) chunks: Vec<ChunkOutput<S, F>>,
    pub(super) used_parallel: bool,
}

fn expand_packed_layer<P: TransitionProvider>(
    provider: &P,
    packer: &mut dyn StatePacker<P::State, P::Action>,
    len: usize,
    visited: &mut Fp128Visited,
    ctrl: &SharedControl<'_>,
    pool: Option<&rayon::ThreadPool>,
    serial_scratch: &mut PackedScratch<P::State>,
) -> LayerExpansion<P::State, P::Effect> {
    if let (Some(tp), Fp128Visited::Layered(table)) = (pool, &*visited)
        && len >= PARALLEL_LAYER_THRESHOLD
    {
        return LayerExpansion {
            chunks: expand_packed_parallel(provider, packer, len, table, ctrl, tp),
            used_parallel: true,
        };
    }
    let spare = (
        packer.take_spare_packed_u8_buf(),
        packer.take_spare_packed_u16_buf(),
        packer.take_spare_hybrid_chunk(),
    );
    let out = match visited {
        Fp128Visited::Flat(shard) => {
            expand_packed_range(provider, packer, 0..len, shard, serial_scratch, ctrl, spare)
        }
        Fp128Visited::Layered(table) => {
            expand_packed_range(provider, packer, 0..len, table, serial_scratch, ctrl, spare)
        }
    };
    LayerExpansion {
        chunks: vec![out],
        used_parallel: false,
    }
}

pub(super) fn expand_frontier_layer<P: TransitionProvider>(
    provider: &P,
    frontier: &mut Frontier<P::State, P::Action>,
    visited: &mut Fp128Visited,
    ctrl: &SharedControl<'_>,
    pool: Option<&rayon::ThreadPool>,
    serial_scratch: &mut PackedScratch<P::State>,
) -> LayerExpansion<P::State, P::Effect> {
    match frontier {
        Frontier::Packed { packer, len } => expand_packed_layer(
            provider,
            packer.as_mut(),
            *len,
            visited,
            ctrl,
            pool,
            serial_scratch,
        ),
        Frontier::Dense(current_layer) => {
            if let (Some(tp), Fp128Visited::Layered(table)) = (pool, &*visited)
                && current_layer.len() >= PARALLEL_LAYER_THRESHOLD
            {
                return LayerExpansion {
                    chunks: expand_dense_parallel(provider, current_layer, table, ctrl, tp),
                    used_parallel: true,
                };
            }
            let out = match visited {
                Fp128Visited::Flat(shard) => expand_chunk(provider, current_layer, shard, ctrl),
                Fp128Visited::Layered(table) => expand_chunk(provider, current_layer, table, ctrl),
            };
            LayerExpansion {
                chunks: vec![out],
                used_parallel: false,
            }
        }
    }
}
