use diodor_search::StateId;
use rayon::prelude::*;

/// Adaptive packed row storage: 1 byte per slot while all dictionary IDs fit
/// in `u8`, 2 bytes while they fit in `u16`, widening losslessly to `u32` if
/// any slot ever exceeds `u16::MAX`.
pub(super) enum PackedRows {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl PackedRows {
    pub(super) const fn new() -> Self {
        Self::U8(Vec::new())
    }

    pub(super) fn clear(&mut self) {
        match self {
            Self::U8(v) => v.clear(),
            Self::U16(v) => v.clear(),
            Self::U32(v) => v.clear(),
        }
    }

    #[inline]
    pub(super) const fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    pub(super) fn get(&self, idx: usize) -> u32 {
        debug_assert!(idx < self.len(), "packed row index out of bounds");
        match self {
            Self::U8(v) => u32::from(v[idx]),
            Self::U16(v) => u32::from(v[idx]),
            Self::U32(v) => v[idx],
        }
    }

    pub(super) fn reserve(&mut self, additional: usize) {
        match self {
            Self::U8(v) => v.reserve(additional),
            Self::U16(v) => v.reserve(additional),
            Self::U32(v) => v.reserve(additional),
        }
    }

    pub(super) fn widen_to_u16(&mut self) {
        let prev_len = self.len();
        if let Self::U8(v) = self {
            let widened: Vec<u16> = v.iter().map(|&x| u16::from(x)).collect();
            *self = Self::U16(widened);
        }
        debug_assert_eq!(self.len(), prev_len, "widen_to_u16 must preserve row count");
        debug_assert!(
            matches!(self, Self::U16(_) | Self::U32(_)),
            "widen_to_u16 must leave storage at least u16 wide"
        );
    }

    pub(super) fn widen_to_u32(&mut self) {
        let prev_len = self.len();
        match self {
            Self::U8(v) => {
                let widened: Vec<u32> = v.iter().map(|&x| u32::from(x)).collect();
                *self = Self::U32(widened);
            }
            Self::U16(v) => {
                let widened: Vec<u32> = v.iter().map(|&x| u32::from(x)).collect();
                *self = Self::U32(widened);
            }
            Self::U32(_) => {}
        }
        debug_assert_eq!(self.len(), prev_len, "widen_to_u32 must preserve row count");
        debug_assert!(
            matches!(self, Self::U32(_)),
            "widen_to_u32 must leave storage u32 wide"
        );
    }

    #[inline]
    pub(super) fn push(&mut self, id: u32) {
        match self {
            Self::U8(v) => {
                if let Ok(narrow) = u8::try_from(id) {
                    v.push(narrow);
                    return;
                }
                if let Ok(mid) = u16::try_from(id) {
                    self.widen_to_u16();
                    if let Self::U16(v16) = self {
                        v16.push(mid);
                    }
                } else {
                    self.widen_to_u32();
                    if let Self::U32(v32) = self {
                        v32.push(id);
                    }
                }
            }
            Self::U16(v) => {
                if let Ok(narrow) = u16::try_from(id) {
                    v.push(narrow);
                } else {
                    self.widen_to_u32();
                    if let Self::U32(v32) = self {
                        v32.push(id);
                    }
                }
            }
            Self::U32(v) => v.push(id),
        }
    }

    #[inline]
    pub(super) fn extend_from_u8_slice(&mut self, row: &[u8]) {
        match self {
            Self::U8(v) => v.extend_from_slice(row),
            Self::U16(v) => v.extend(row.iter().map(|&x| u16::from(x))),
            Self::U32(v) => v.extend(row.iter().map(|&x| u32::from(x))),
        }
    }

    #[inline]
    pub(super) fn extend_from_u32_slice(&mut self, row: &[u32]) {
        match self {
            Self::U8(v) => {
                let start = v.len();
                v.reserve(row.len());
                for &x in row {
                    if let Ok(b) = u8::try_from(x) {
                        v.push(b);
                    } else {
                        v.truncate(start);
                        if row.iter().all(|&y| u16::try_from(y).is_ok()) {
                            self.widen_to_u16();
                            if let Self::U16(v16) = self {
                                v16.extend(row.iter().map(|&y| u16::try_from(y).unwrap_or(0)));
                            }
                        } else {
                            self.widen_to_u32();
                            if let Self::U32(v32) = self {
                                v32.extend_from_slice(row);
                            }
                        }
                        return;
                    }
                }
            }
            Self::U16(v) => {
                let start = v.len();
                v.reserve(row.len());
                for &x in row {
                    if let Ok(s) = u16::try_from(x) {
                        v.push(s);
                    } else {
                        v.truncate(start);
                        self.widen_to_u32();
                        if let Self::U32(v32) = self {
                            v32.extend_from_slice(row);
                        }
                        return;
                    }
                }
            }
            Self::U32(v) => v.extend_from_slice(row),
        }
    }

    #[inline]
    pub(super) fn copy_row_into(&self, start: usize, width: usize, out: &mut Vec<u32>) {
        debug_assert!(
            start
                .checked_add(width)
                .is_some_and(|end| end <= self.len()),
            "copy_row_into range [{start}..{start}+{width}) exceeds packed rows len {}",
            self.len()
        );
        out.clear();
        match self {
            Self::U8(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
            Self::U16(v) => out.extend(v[start..start + width].iter().map(|&x| u32::from(x))),
            Self::U32(v) => out.extend_from_slice(&v[start..start + width]),
        }
        debug_assert_eq!(out.len(), width, "copy_row_into must populate exact width");
    }

    #[inline]
    pub(super) fn copy_row_into_slice(&self, start: usize, out: &mut [u32]) {
        let width = out.len();
        debug_assert!(
            start
                .checked_add(width)
                .is_some_and(|end| end <= self.len()),
            "copy_row_into_slice range [{start}..{start}+{width}) exceeds packed rows len {}",
            self.len()
        );
        match self {
            Self::U8(v) => {
                for (dst, &src) in out.iter_mut().zip(&v[start..start + width]) {
                    *dst = u32::from(src);
                }
            }
            Self::U16(v) => {
                for (dst, &src) in out.iter_mut().zip(&v[start..start + width]) {
                    *dst = u32::from(src);
                }
            }
            Self::U32(v) => out.copy_from_slice(&v[start..start + width]),
        }
    }

    #[inline]
    pub(super) fn row_equals(&self, start: usize, row: &[u32]) -> bool {
        let width = row.len();
        debug_assert!(
            start
                .checked_add(width)
                .is_some_and(|end| end <= self.len()),
            "row_equals range [{start}..{start}+{width}) exceeds packed rows len {}",
            self.len()
        );
        match self {
            Self::U8(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| u32::from(a) == b),
            Self::U16(v) => v[start..start + width]
                .iter()
                .zip(row.iter())
                .all(|(&a, &b)| u32::from(a) == b),
            Self::U32(v) => v[start..start + width] == *row,
        }
    }
}

pub(super) fn append_packed_rows_batch(
    rows: &mut PackedRows,
    from_slice: &mut [u32],
    act_slice: &mut [u8],
    count: usize,
    num_slots: usize,
    compiled_ids: &[Option<u32>],
    fill_row: &diodor_search::FillPackedU8Row<'_>,
) {
    debug_assert_eq!(
        from_slice.len(),
        count,
        "from_slice length must equal count"
    );
    debug_assert_eq!(act_slice.len(), count, "act_slice length must equal count");
    debug_assert!(
        count == 0 || num_slots > 0,
        "non-empty packed row batch requires num_slots > 0"
    );
    let old_total = rows.len();
    match rows {
        PackedRows::U8(rows_buf) => {
            let old_rows = rows_buf.len();
            rows_buf.resize(old_rows + count * num_slots, 0);
            fill_packed_batch_u8_acts(
                &mut rows_buf[old_rows..],
                from_slice,
                act_slice,
                num_slots,
                compiled_ids,
                &|idx, dst| fill_row(idx, dst),
            );
        }
        PackedRows::U16(rows_buf) => {
            let old_rows = rows_buf.len();
            rows_buf.resize(old_rows + count * num_slots, 0);
            fill_packed_batch_u8_acts(
                &mut rows_buf[old_rows..],
                from_slice,
                act_slice,
                num_slots,
                compiled_ids,
                &|idx, dst| fill_u16_row_from_bytes(idx, dst, fill_row),
            );
        }
        PackedRows::U32(rows_buf) => {
            let old_rows = rows_buf.len();
            rows_buf.resize(old_rows + count * num_slots, 0);
            fill_packed_batch_u8_acts(
                &mut rows_buf[old_rows..],
                from_slice,
                act_slice,
                num_slots,
                compiled_ids,
                &|idx, dst| fill_u32_row_from_bytes(idx, dst, fill_row),
            );
        }
    }
    debug_assert_eq!(
        rows.len(),
        old_total + count * num_slots,
        "append_packed_rows_batch postcondition row count mismatch"
    );
}

pub(super) fn fill_packed_batch_u8_acts<R, F>(
    rows_slice: &mut [R],
    from_slice: &mut [u32],
    act_slice: &mut [u8],
    num_slots: usize,
    compiled_ids: &[Option<u32>],
    fill_one: &F,
) where
    R: Send,
    F: Fn(usize, &mut [R]) -> (StateId, u32) + Sync,
{
    debug_assert_eq!(
        from_slice.len(),
        act_slice.len(),
        "from_slice and act_slice lengths must match"
    );
    debug_assert_eq!(
        rows_slice.len(),
        from_slice.len() * num_slots,
        "rows_slice length must equal batch_len * num_slots"
    );
    let chunk_rows = (from_slice.len() / 16).clamp(256, 1024);
    rows_slice
        .par_chunks_mut(chunk_rows * num_slots)
        .zip(from_slice.par_chunks_mut(chunk_rows))
        .zip(act_slice.par_chunks_mut(chunk_rows))
        .enumerate()
        .for_each(|(chunk_idx, ((row_chunk, from_chunk), act_chunk))| {
            let base = chunk_idx * chunk_rows;
            for (offset, ((dst, from_dst), act_dst)) in row_chunk
                .chunks_exact_mut(num_slots)
                .zip(from_chunk.iter_mut())
                .zip(act_chunk.iter_mut())
                .enumerate()
            {
                let (from, ord) = fill_one(base + offset, dst);
                *from_dst = u32::try_from(from.index()).unwrap_or(u32::MAX);
                let act_u32 = compiled_ids
                    .get(usize::try_from(ord).unwrap_or(usize::MAX))
                    .and_then(|&id| id)
                    .unwrap_or(0);
                *act_dst = u8::try_from(act_u32).unwrap_or(0);
            }
        });
}

#[inline]
pub(super) fn fill_u16_row_from_bytes(
    idx: usize,
    dst: &mut [u16],
    fill_row: &diodor_search::FillPackedU8Row<'_>,
) -> (StateId, u32) {
    let byte_len = dst.len() * 2;
    let mut stack_buf = [0_u8; 256];
    let mut heap_buf = Vec::new();
    let bytes = if byte_len <= stack_buf.len() {
        &mut stack_buf[..byte_len]
    } else {
        heap_buf.resize(byte_len, 0);
        heap_buf.as_mut_slice()
    };
    let meta = fill_row(idx, bytes);
    for (cell, &pair) in dst.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
        *cell = u16::from_le_bytes(pair);
    }
    meta
}

#[inline]
pub(super) fn fill_u32_row_from_bytes(
    idx: usize,
    dst: &mut [u32],
    fill_row: &diodor_search::FillPackedU8Row<'_>,
) -> (StateId, u32) {
    let byte_len = dst.len() * 4;
    let mut stack_buf = [0_u8; 256];
    let mut heap_buf = Vec::new();
    let bytes = if byte_len <= stack_buf.len() {
        &mut stack_buf[..byte_len]
    } else {
        heap_buf.resize(byte_len, 0);
        heap_buf.as_mut_slice()
    };
    let meta = fill_row(idx, bytes);
    for (cell, &quad) in dst.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
        *cell = u32::from_le_bytes(quad);
    }
    meta
}
