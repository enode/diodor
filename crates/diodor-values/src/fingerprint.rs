use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::{Enumeration, Native, Repr, TextOrder, Value, ValueError};

// Native normalization can recurse through compound keys or set elements.
// Check the retained input before invoking it, including entries it may discard.
const MAX_NESTING: usize = 128;

/// A TLC 1.7.4 fingerprint observer for one polynomial and native token table.
///
/// These 64-bit observations can collide. Use [`Value::key`] for exact identity.
#[derive(Debug)]
pub struct Fingerprint {
    polynomial: u64,
    table: [u64; 256],
    text_order: TextOrder,
}

/// A failure to reproduce the native fingerprint for the supplied input.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum FingerprintError {
    /// The index is outside the TLC polynomial catalog.
    InvalidPolynomialIndex {
        /// Requested zero-based index.
        index: usize,
    },
    /// The supplied coefficient differs from the TLC catalog entry.
    PolynomialMismatch {
        /// Selected zero-based index.
        index: usize,
        /// Catalog coefficient.
        native: u64,
        /// Caller-supplied coefficient.
        supplied: u64,
    },
    /// The supplied TLC token ID is invalid.
    InvalidToken {
        /// Interned name.
        name: String,
        /// Supplied token ID.
        token: i32,
    },
    /// The token table lists a name more than once.
    DuplicateTokenName {
        /// Repeated name.
        name: String,
    },
    /// The token table reuses a numeric ID.
    DuplicateTokenId {
        /// Repeated token ID.
        token: i32,
    },
    /// A model value has no token in the supplied table.
    MissingModelToken {
        /// Model value name.
        name: String,
    },
    /// The slot count differs from the number of bindings.
    SlotCount {
        /// Number of slot names.
        slots: usize,
        /// Number of supplied bindings.
        bindings: usize,
    },
    /// The state binds the same name more than once.
    DuplicateBinding {
        /// Repeated binding name.
        name: String,
    },
    /// The slot order references an unknown or repeated name.
    InvalidSlot {
        /// Offending slot name.
        name: String,
    },
    /// The retained value exceeds the supported nesting depth.
    NestingLimit {
        /// Maximum nesting depth in nodes.
        limit: usize,
    },
    /// A native value operation failed during fingerprinting.
    Value(ValueError),
}

impl fmt::Display for FingerprintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolynomialIndex { index } => {
                write!(f, "no TLC 1.7.4 fingerprint polynomial at index {index}")
            }
            Self::PolynomialMismatch {
                index,
                native,
                supplied,
            } => write!(
                f,
                "TLC polynomial {index} is {native:016x}, got {supplied:016x}"
            ),
            Self::InvalidToken { name, token } => {
                write!(f, "TLC token for {name:?} must be positive, got {token}")
            }
            Self::DuplicateTokenName { name } => write!(f, "duplicate TLC token name {name:?}"),
            Self::DuplicateTokenId { token } => write!(f, "duplicate TLC token ID {token}"),
            Self::MissingModelToken { name } => {
                write!(f, "missing TLC token for model value {name:?}")
            }
            Self::SlotCount { slots, bindings } => {
                write!(
                    f,
                    "TLC slot order has {slots} entries for {bindings} state bindings"
                )
            }
            Self::DuplicateBinding { name } => write!(f, "duplicate state binding {name:?}"),
            Self::InvalidSlot { name } => write!(f, "unknown or repeated TLC state slot {name:?}"),
            Self::NestingLimit { limit } => write!(f, "fingerprint input exceeds depth {limit}"),
            Self::Value(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for FingerprintError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Value(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ValueError> for FingerprintError {
    fn from(error: ValueError) -> Self {
        Self::Value(error)
    }
}

impl Fingerprint {
    /// Builds an observer for the zero-based TLC polynomial index. Pass a
    /// recorded coefficient as `expected_polynomial` to check it against the catalog.
    ///
    /// Supply positive `UniqueString` IDs from the same native load as the
    /// values. IDs can be sparse. Their numerical order controls normalization
    /// and their exact values are encoded for model values. Include IDs for
    /// model values and text names that native normalization compares.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown index, a mismatched coefficient, or
    /// nonpositive or duplicate token IDs or duplicate names.
    pub fn new<'a>(
        index: usize,
        expected_polynomial: Option<u64>,
        tokens: impl IntoIterator<Item = (&'a str, i32)>,
    ) -> Result<Self, FingerprintError> {
        let mut observer = Self::with_text_order(index, TextOrder::default())?;
        let polynomial = observer.polynomial;
        if let Some(supplied) = expected_polynomial
            && supplied != polynomial
        {
            return Err(FingerprintError::PolynomialMismatch {
                index,
                native: polynomial,
                supplied,
            });
        }

        let mut ranks = crate::FastHashMap::default();
        let mut ids = BTreeSet::new();
        for (name, token) in tokens {
            if token <= 0 {
                return Err(FingerprintError::InvalidToken {
                    name: name.into(),
                    token,
                });
            }
            if ranks.insert(name.into(), token).is_some() {
                return Err(FingerprintError::DuplicateTokenName { name: name.into() });
            }
            if !ids.insert(token) {
                return Err(FingerprintError::DuplicateTokenId { token });
            }
        }

        observer.text_order.ranks = ranks.into();
        Ok(observer)
    }

    /// Use the model's live token order for native normalization.
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::InvalidPolynomialIndex`] when `index` is
    /// outside the TLC polynomial catalog.
    pub fn with_text_order(index: usize, text_order: TextOrder) -> Result<Self, FingerprintError> {
        let polynomial = *POLYNOMIALS
            .get(index)
            .ok_or(FingerprintError::InvalidPolynomialIndex { index })?;
        Ok(Self {
            polynomial,
            table: byte_table(polynomial),
            text_order,
        })
    }

    /// Native value operations using this load's intern order.
    #[must_use]
    pub const fn native(&self) -> Native<'_> {
        Native::interned(&self.text_order)
    }

    /// The selected coefficient and initial accumulator.
    #[must_use]
    pub const fn polynomial(&self) -> u64 {
        self.polynomial
    }

    /// Extends an accumulator with raw bytes using this observer's polynomial.
    #[must_use]
    pub fn extend_bytes(&self, mut fp: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            let index = fp.to_le_bytes()[0] ^ byte;
            fp = (fp >> 8) ^ self.table[usize::from(index)];
        }
        fp
    }

    /// Fingerprints a single concrete value, including an evaluated `VIEW`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Fingerprint::extend_value`].
    pub fn fingerprint_value(&self, value: &Value) -> Result<u64, FingerprintError> {
        self.extend_value(self.polynomial, value)
    }

    /// Extends an accumulator from this same polynomial with one value.
    ///
    /// # Errors
    ///
    /// Returns an error for nesting beyond 128 nodes, a missing model token,
    /// or failed native sizing or normalization.
    pub fn extend_value(&self, mut fp: u64, value: &Value) -> Result<u64, FingerprintError> {
        check_depth(value, MAX_NESTING)?;
        self.fold_value(&mut fp, value)?;
        Ok(fp)
    }

    /// Fingerprints every binding in native slot order. The slot names must
    /// form a permutation of the binding names. Only the values contribute bytes.
    ///
    /// Symmetry representatives and `VIEW` results are selected by the caller.
    ///
    /// # Errors
    ///
    /// Returns an error for mismatched counts, duplicate bindings, or unknown
    /// or repeated slots. Propagates errors from [`Fingerprint::extend_value`].
    pub fn fingerprint_state(
        &self,
        slot_order: &[&str],
        bindings: &[(&str, &Value)],
    ) -> Result<u64, FingerprintError> {
        if slot_order.len() != bindings.len() {
            return Err(FingerprintError::SlotCount {
                slots: slot_order.len(),
                bindings: bindings.len(),
            });
        }
        let mut by_name = BTreeMap::new();
        for &(name, value) in bindings {
            if by_name.insert(name, value).is_some() {
                return Err(FingerprintError::DuplicateBinding { name: name.into() });
            }
        }

        let mut fp = self.polynomial;
        for &name in slot_order {
            let value = by_name
                .remove(name)
                .ok_or_else(|| FingerprintError::InvalidSlot { name: name.into() })?;
            fp = self.extend_value(fp, value)?;
        }
        Ok(fp)
    }

    fn fold_value(&self, fp: &mut u64, value: &Value) -> Result<(), FingerprintError> {
        match &value.0 {
            Repr::Bool(b) => *fp = self.extend_bytes(*fp, &[0, if *b { b't' } else { b'f' }]),
            Repr::Int(n) => {
                *fp = self.extend_bytes(*fp, &[1]);
                *fp = self.extend_bytes(*fp, &n.to_le_bytes());
            }
            Repr::String(s) => {
                self.fold_header(fp, 3, s.text.encode_utf16().count())?;
                for unit in s.text.encode_utf16() {
                    // TLC extends by the low byte of each UTF-16 code unit.
                    *fp = self.extend_bytes(*fp, &[unit.to_le_bytes()[0]]);
                }
            }
            Repr::Model(name) => {
                let token = self.text_order.token(&name.text).ok_or_else(|| {
                    FingerprintError::MissingModelToken {
                        name: name.text.to_string(),
                    }
                })?;
                *fp = self.extend_bytes(*fp, &[21]);
                *fp = self.extend_bytes(*fp, &token.to_le_bytes());
            }
            Repr::Set(_) | Repr::Interval(_) => {
                let native = Native::interned(&self.text_order);
                let items = native.enumerate(value, Enumeration::Normalized)?;
                self.fold_header(fp, 5, items.len())?;
                for item in items {
                    self.fold_value(fp, &item)?;
                }
            }
            Repr::Tuple(_) | Repr::Record(_) | Repr::Function(_) | Repr::IntervalFunction(_) => {
                let native = Native::interned(&self.text_order);
                let entries = native.map_view(value.map()?)?;
                self.fold_header(fp, 9, entries.len())?;
                for index in 0..entries.len() {
                    let (key, value) = entries.at(index);
                    self.fold_value(fp, &key)?;
                    self.fold_value(fp, value)?;
                }
            }
        }
        Ok(())
    }

    fn fold_header(&self, fp: &mut u64, tag: u8, len: usize) -> Result<(), ValueError> {
        let len = i32::try_from(len).map_err(|_| ValueError::SizeOverflow { len: len as u64 })?;
        *fp = self.extend_bytes(*fp, &[tag]);
        *fp = self.extend_bytes(*fp, &len.to_le_bytes());
        Ok(())
    }
}

pub(super) fn check_depth(value: &Value, remaining: usize) -> Result<(), FingerprintError> {
    let remaining = remaining
        .checked_sub(1)
        .ok_or(FingerprintError::NestingLimit { limit: MAX_NESTING })?;
    let children = match &value.0 {
        Repr::Set(set) => &*set.elements.raw,
        Repr::Tuple(values) => &*values.elements,
        Repr::IntervalFunction(function) => &function.values,
        Repr::Record(entries) | Repr::Function(entries) => {
            for key in &entries.domain.keys {
                check_depth(key, remaining)?;
            }
            for value in &entries.values {
                check_depth(value, remaining)?;
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    for child in children {
        check_depth(child, remaining)?;
    }
    Ok(())
}

fn byte_table(polynomial: u64) -> [u64; 256] {
    let mut basis = [0; 72];
    basis[0] = 1 << 63;
    for i in 1..basis.len() {
        let old = basis[i - 1];
        let reduction = if old & 1 == 0 { 0 } else { polynomial };
        basis[i] = (old >> 1) ^ reduction;
    }
    std::array::from_fn(|byte| {
        let mut effect = 0;
        for bit in 0..8 {
            if byte & (1 << bit) != 0 {
                effect ^= basis[71 - bit];
            }
        }
        effect
    })
}

// Public TLC 1.7.4 FP64 polynomial coefficients, measured via FP64.Init and
// FP64.New in baseline/fp64-polynomials.json (indices 0 through 130).
const POLYNOMIALS: [u64; 131] = [
    0x9114_98ae_0e66_bad6,
    0xda8a_0ba6_6dae_0181,
    0xc02f_176b_8f26_8d9f,
    0xd617_bb12_20fc_7812,
    0xc6fd_951a_d34f_9f74,
    0xdd18_97bd_9917_04d4,
    0xf539_4c54_1cbf_d343,
    0xb1dd_ed37_b5c7_b8f7,
    0xb713_ff61_039d_c632,
    0xdfb3_40cb_2fb0_3d43,
    0xbc3e_7e4c_5ecb_76a3,
    0xdbb4_b134_9cd7_058a,
    0xf53e_9dcb_9e91_5cdf,
    0xca5f_58e9_0dd0_1848,
    0x80e7_ff44_0689_1aa1,
    0xab54_1bf8_81fa_8571,
    0xbf27_4e07_ac54_99d5,
    0x939b_1ea9_3304_0a4e,
    0xb791_a595_448d_75b1,
    0x8bf8_8d6e_f855_63a2,
    0xecb3_3ec3_3951_3a53,
    0xfa2d_3e72_2db5_208a,
    0xb4e2_058a_ac47_9d24,
    0xafbd_6474_e721_3b82,
    0x98c1_694d_14ff_aeef,
    0xe188_fb5c_0a12_5e24,
    0xfa71_cc38_6548_7d80,
    0x8911_35f7_c1c9_4569,
    0xcf77_cdd1_6d22_e3e6,
    0xeb5e_3a1d_2e2b_b4b5,
    0x92f7_f5b6_9cd0_0c55,
    0xa9fb_be40_ca3b_9ae9,
    0x84a7_b33d_8529_5bde,
    0xebd4_680d_bb6f_dee2,
    0xa31f_c46a_0583_b4d0,
    0xa792_c94f_15de_3e49,
    0xd9d6_0a9f_eff4_521a,
    0x9227_ba31_dfdd_a04b,
    0xfb4c_89c6_07ce_162d,
    0xa89b_3b2e_0147_9cc0,
    0xb35a_0c2a_28b8_9f7d,
    0x91d0_b700_b99d_9ec2,
    0xf064_6bbd_a050_20b0,
    0xcb5d_5f63_ce04_3056,
    0xd276_b6a0_4f42_a1b8,
    0xbc1a_7a7d_bfeb_47a3,
    0xe138_acff_7a96_3036,
    0xed86_0223_c155_7ee7,
    0x9b24_91e9_8015_0ab6,
    0xe7e0_3dd8_a5b4_e59e,
    0xaaa3_f5ea_c516_783c,
    0xfe78_cc26_7a72_4180,
    0xc225_19a2_1edf_ac64,
    0xcdb2_9419_33fe_c60f,
    0xc5f4_8555_1ef3_8aa1,
    0xa192_93d2_50bd_3335,
    0xa4d4_c215_a50b_7afe,
    0xc115_5176_406a_5070,
    0xecad_aa82_00e1_23ec,
    0xbacf_e629_d58b_2f08,
    0xded9_9108_2148_cb42,
    0x9a0c_cbe5_deaa_88db,
    0x9a83_246f_3420_61bb,
    0xb714_8284_2297_ab05,
    0xf240_7eeb_9975_92bd,
    0xb7b4_3d4b_5c4c_4bcc,
    0xb339_a256_8221_ffe7,
    0xdb4b_6b37_9446_ef9e,
    0xe43c_205b_b5c0_b2b6,
    0xe8e1_d141_f19d_6db0,
    0xd19e_8710_a4ea_1c86,
    0x9704_cecf_a8d6_d07b,
    0xb0a3_5716_162c_3f26,
    0xa2a6_8c0c_f563_90ac,
    0xe4a7_4bc6_01c9_5b46,
    0xe668_fff6_7559_5e56,
    0xe0ea_77eb_e06f_abbb,
    0xa8bb_94f5_8527_9523,
    0xbeb6_67b4_2b68_4f21,
    0xd7b6_5410_189e_28af,
    0x8572_2037_beff_c5b9,
    0xe7e7_c5f7_7342_6204,
    0xa5fd_0cc8_e060_c6f4,
    0xb8f9_1ee9_065d_cf95,
    0xb404_7008_040f_8b50,
    0xecb9_ab62_91c8_cfcc,
    0xe08b_b9b7_0caa_d6df,
    0xd6e0_86a3_01d9_5d56,
    0xf6a8_08f5_f3fb_9da3,
    0xfa74_b8a8_ef86_fbc5,
    0xa0b6_b33b_a9e6_381c,
    0x8c78_7034_2787_3dbb,
    0xc551_6ea4_2301_1021,
    0xb075_cce8_528a_e7e2,
    0x92e4_a379_79e2_b13b,
    0xafc9_ab00_0ed8_1026,
    0xf187_3f2a_861a_518a,
    0xf885_d6b3_5770_192c,
    0xd2a8_2f27_f71f_5f7e,
    0xd5e7_a4dd_8beb_2d9f,
    0xbab9_e7e6_5dc2_3e0f,
    0xd5fc_877c_0bdf_5b85,
    0xab42_8169_b9f3_1c02,
    0xb7b1_351f_9266_d3ea,
    0xfad5_6491_4328_f635,
    0x9623_ecb1_000d_b9bd,
    0x88d3_71ec_6644_c892,
    0xd0a7_1270_573e_271c,
    0xbd20_0d76_3f9d_81b4,
    0x8484_fd96_374b_f2ea,
    0xe0d0_8107_4943_2294,
    0x8ebe_9dad_c886_58ba,
    0xf626_8c58_993a_e542,
    0xd6cc_88fe_d0d3_59c9,
    0xbcad_db8d_40a1_6690,
    0x9281_7c6d_b421_cbf6,
    0xac63_7211_20a3_71b5,
    0xd6cc_137f_dced_0820,
    0xf1c5_fbae_bb61_7bd7,
    0xac35_d78c_7652_37a5,
    0xbd0a_471f_a9a2_3116,
    0x943a_7031_b946_a5ae,
    0xe4e8_3520_cb1a_aebb,
    0xe92a_4b73_246d_d124,
    0xafc1_e070_787c_4c86,
    0xdfe8_4d42_cf06_286b,
    0x8b29_ec96_2e4b_964b,
    0x807e_b5de_812e_de0f,
    0xa3cd_7129_9c8b_3bfd,
    0x845b_8031_ef88_6f35,
    0x91f5_a5fa_9c55_15a5,
];
