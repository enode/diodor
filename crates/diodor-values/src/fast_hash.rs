//! Fast, deterministic non-cryptographic hasher for internal model-checker tables.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

// FxHash seed (rustc-hash / Firefox FxHash rotate-xor-multiply construction).
const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Deterministic non-cryptographic hasher optimized for internal checker tables.
#[derive(Clone, Copy, Debug, Default)]
pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    const fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.mix(u64::from_ne_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0_u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_ne_bytes(tail));
        }
        self.mix(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.mix(u64::try_from(value).unwrap_or(u64::MAX));
    }

    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.mix(u64::from(value.cast_unsigned()));
    }

    #[inline]
    fn write_i64(&mut self, value: i64) {
        self.mix(value.cast_unsigned());
    }
}

/// Build-hasher using [`FastHasher`].
pub type FastBuildHasher = BuildHasherDefault<FastHasher>;

/// Hash map keyed by internal model-checker data using [`FastHasher`].
pub type FastHashMap<K, V> = HashMap<K, V, FastBuildHasher>;
