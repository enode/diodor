//! TLC fingerprint vectors and validation contracts.

#![cfg(test)]

use std::collections::HashSet;

use diodor_values::{Fingerprint, FingerprintError, Value, ValueError};

fn hex(bytes: &str) -> Vec<u8> {
    assert_eq!(bytes.len() % 2, 0, "hex fixtures contain pairs of digits");
    (0..bytes.len())
        .step_by(2)
        .map(|i| {
            let pair = bytes.get(i..i + 2).expect("ASCII hex digit pair");
            u8::from_str_radix(pair, 16).unwrap()
        })
        .collect()
}

fn word(number: &str) -> u64 {
    u64::from_str_radix(number, 16).unwrap()
}

fn fixture_value(name: &str) -> Value {
    let int = Value::int;
    let yes = Value::bool(true);
    let no = Value::bool(false);
    if let Some(n) = name.strip_prefix("int:") {
        return int(n.parse().unwrap());
    }
    if let Some(s) = name.strip_prefix("string:") {
        return Value::string(String::from_utf8(hex(s)).unwrap());
    }
    if let Some(m) = name.strip_prefix("model:") {
        return Value::model(m);
    }
    match name {
        "false" => no,
        "true" => yes,
        "integer-function" => Value::function([(int(2), int(-7)), (int(1), yes)]).unwrap(),
        "interval-function" => Value::interval_function(1, 2, [yes, int(-7)]).unwrap(),
        "model-set" => Value::set([Value::model("mvBeta"), Value::model("mvAlpha")]),
        "nested-set" => Value::set([
            Value::set([int(2), int(1), int(1)]),
            Value::set([int(3), int(-1)]),
        ]),
        "record" => Value::record([("a", no), ("z", int(2))]).unwrap(),
        "string-function" => {
            Value::function([(Value::string("a"), no), (Value::string("z"), int(2))]).unwrap()
        }
        "tuple" => Value::tuple([yes, int(-7)]).unwrap(),
        _ => panic!("unknown fixture value {name:?}"),
    }
}

#[test]
fn measured_value_vectors_and_nonempty_accumulator() {
    for (index, polynomial, tokens, expected) in [
        (17, 0x939b_1ea9_3304_0a4e, [6, 7, 9, 8], FP17),
        (17, 0x939b_1ea9_3304_0a4e, [6, 7, 9, 8], FP17),
        (0, 0x9114_98ae_0e66_bad6, [6, 7, 9, 8], FP0),
        (17, 0x939b_1ea9_3304_0a4e, [23, 24, 26, 25], NOISE),
        (17, 0x939b_1ea9_3304_0a4e, [7, 6, 8, 9], REVERSED),
    ] {
        let fp = Fingerprint::new(
            index,
            Some(polynomial),
            ["mvAlpha", "mvBeta", "a", "z"].into_iter().zip(tokens),
        )
        .unwrap();
        let prefix = fp.extend_bytes(polynomial, &[0xa5]);
        assert_ne!(prefix, polynomial);
        for &(name, base_stream, base_fp, base_after_a5) in FP17 {
            let (_, stream, direct, after_a5) = expected
                .iter()
                .find(|row| row.0 == name)
                .copied()
                .unwrap_or((name, base_stream, base_fp, base_after_a5));
            let bytes = hex(stream);
            let value = fixture_value(name);
            assert_eq!(fp.extend_bytes(polynomial, &bytes), word(direct), "{name}");
            assert_eq!(fp.fingerprint_value(&value), Ok(word(direct)), "{name}");
            assert_eq!(fp.extend_bytes(prefix, &bytes), word(after_a5), "{name}");
            assert_eq!(
                fp.extend_value(prefix, &value),
                Ok(word(after_a5)),
                "{name}"
            );
        }
    }
}

#[test]
fn measured_state_rows_use_supplied_slots_and_model_tokens() {
    for trial in STATE_TRIALS {
        let fp = Fingerprint::new(
            17,
            Some(0x939b_1ea9_3304_0a4e),
            ["modelA", "modelB"].into_iter().zip(trial.model_tokens),
        )
        .unwrap();
        for (i, &(stream, full, owner, observed)) in trial.rows.iter().enumerate() {
            let model = Value::model(["modelA", "modelB"][i / 2]);
            let fixed = Value::int(-16_909_060);
            let flag = Value::bool(i % 2 != 0);
            let bindings = [("z", &model), (trial.fixed, &fixed), (trial.flag, &flag)];
            assert_eq!(fp.extend_bytes(fp.polynomial(), &hex(stream)), word(full));
            assert_eq!(
                fp.fingerprint_state(&trial.slots, &bindings),
                Ok(word(full))
            );
            assert_eq!(fp.fingerprint_value(&model), Ok(word(owner)));

            // The caller supplies the VIEW result or the symmetry representative.
            let selected = match trial.observation {
                Observation::Full => fp.fingerprint_state(&trial.slots, &bindings),
                Observation::View => fp.fingerprint_value(&model),
                Observation::Symmetry | Observation::ViewAndSymmetry => {
                    let representative = Value::model("modelA");
                    if matches!(trial.observation, Observation::Symmetry) {
                        let reduced = [
                            ("z", &representative),
                            (trial.fixed, &fixed),
                            (trial.flag, &flag),
                        ];
                        fp.fingerprint_state(&trial.slots, &reduced)
                    } else {
                        fp.fingerprint_value(&representative)
                    }
                }
            };
            assert_eq!(selected, Ok(word(observed)));
        }
    }
}

#[test]
fn empty_collections_intervals_and_nested_maps() {
    let fp = Fingerprint::new(17, None, [("f", 19), ("A", 5), ("Ł", 3)]).unwrap();
    let collisions = Value::set([Value::string("A"), Value::string("Ł")]);
    let nested =
        Value::record([("f", Value::function([(Value::int(1), collisions)]).unwrap())]).unwrap();
    for (value, bytes, expected) in [
        (Value::set([]), "0500000000", 0x51e1_e92b_d8ee_f413),
        (Value::interval(7, 6), "0500000000", 0x51e1_e92b_d8ee_f413),
        (
            Value::tuple([]).unwrap(),
            "0900000000",
            0x744a_e0e1_dbfd_77c1,
        ),
        (
            Value::record::<&str>([]).unwrap(),
            "0900000000",
            0x744a_e0e1_dbfd_77c1,
        ),
        (
            Value::function([]).unwrap(),
            "0900000000",
            0x744a_e0e1_dbfd_77c1,
        ),
        (
            Value::interval_function(7, 6, []).unwrap(),
            "0900000000",
            0x744a_e0e1_dbfd_77c1,
        ),
        (
            Value::interval(i32::MAX, i32::MAX),
            "050100000001ffffff7f",
            0x7b9a_28aa_f5de_38a9,
        ),
        (
            Value::interval(-1, 0),
            "050200000001ffffffff0100000000",
            0x0eeb_da3c_c29e_6914,
        ),
        (
            nested,
            "0901000000030100000066090100000001010000000502000000030100000041030100000041",
            0x8464_5002_b156_dc2e,
        ),
    ] {
        assert_eq!(fp.extend_bytes(fp.polynomial(), &hex(bytes)), expected);
        assert_eq!(fp.fingerprint_value(&value), Ok(expected), "{value:?}");
    }
    assert_eq!(fp.fingerprint_state(&[], &[]), Ok(fp.polynomial()));
}

#[test]
fn native_collisions_preserve_exact_set_and_value_identity() {
    const COLLISION: u64 = 0x09a9_46e4_6298_bfad;
    let fp = Fingerprint::new(17, None, [("A", 2), ("Ł", 1)]).unwrap();
    let a = Value::string("A");
    let l = Value::string("Ł");
    assert_eq!(fp.fingerprint_value(&a), Ok(COLLISION));
    assert_eq!(fp.fingerprint_value(&l), Ok(COLLISION));
    assert_eq!(HashSet::from([a.key(), l.key()]).len(), 2);

    let set = Value::set([a.clone(), l, a.clone()]);
    let singleton = Value::set([a]);
    assert_eq!(HashSet::from([set.key(), singleton.key()]).len(), 2);
    assert_eq!(fp.fingerprint_value(&singleton), Ok(0xef33_b226_7237_21d8));
    assert_eq!(fp.fingerprint_value(&set), Ok(0xb684_02ad_bf1b_2580));
}

#[test]
fn malformed_inputs_fail_explicitly() {
    assert!(matches!(
        Fingerprint::new(17, None, [("x", 0)]),
        Err(FingerprintError::InvalidToken { .. })
    ));
    assert!(matches!(
        Fingerprint::new(17, None, [("x", -1)]),
        Err(FingerprintError::InvalidToken { .. })
    ));
    assert!(matches!(
        Fingerprint::new(17, None, [("x", 1), ("x", 2)]),
        Err(FingerprintError::DuplicateTokenName { .. })
    ));
    assert!(matches!(
        Fingerprint::new(17, None, [("x", 1), ("y", 1)]),
        Err(FingerprintError::DuplicateTokenId { .. })
    ));

    let fp = Fingerprint::new(17, None, [("known", 1), ("last", i32::MAX)]).unwrap();
    assert_eq!(
        fp.fingerprint_value(&Value::model("last")),
        Ok(0x1c4d_df41_e2a0_e320)
    );
    assert!(matches!(
        fp.fingerprint_value(&Value::model("unknown")),
        Err(FingerprintError::MissingModelToken { .. })
    ));
    assert_eq!(
        fp.fingerprint_value(&Value::set([
            Value::string("known"),
            Value::string("unknown")
        ])),
        Err(FingerprintError::Value(ValueError::MissingTextOrder))
    );
    assert_eq!(
        fp.fingerprint_value(&Value::interval(i32::MIN, i32::MAX)),
        Err(FingerprintError::Value(ValueError::SizeOverflow {
            len: 1 << 32
        }))
    );
    assert!(matches!(
        fp.fingerprint_value(&Value::set([Value::int(3), Value::bool(true)])),
        Err(FingerprintError::Value(ValueError::Incompatible { .. }))
    ));
    let map = Value::function([
        (Value::int(3), Value::bool(false)),
        (Value::bool(true), Value::bool(false)),
    ])
    .unwrap();
    assert!(matches!(
        fp.fingerprint_value(&map),
        Err(FingerprintError::Value(ValueError::Incompatible { .. }))
    ));
    let sequence = Value::tuple([Value::string("x"), Value::string("y")]).unwrap();
    let mixed = Value::set([Value::string("😀"), sequence]);
    assert_eq!(
        fp.fingerprint_value(&mixed),
        Err(FingerprintError::Value(
            ValueError::UnsupportedStringTupleUnit
        ))
    );

    let x = Value::int(1);
    let y = Value::int(2);
    let bindings = [("x", &x), ("y", &y)];
    assert_eq!(
        fp.fingerprint_state(&[], &bindings),
        Err(FingerprintError::SlotCount {
            slots: 0,
            bindings: 2
        })
    );
    assert_eq!(
        fp.fingerprint_state(&["x"], &bindings),
        Err(FingerprintError::SlotCount {
            slots: 1,
            bindings: 2
        })
    );
    for invalid in ["x", "z"] {
        assert_eq!(
            fp.fingerprint_state(&["x", invalid], &bindings),
            Err(FingerprintError::InvalidSlot {
                name: invalid.into()
            })
        );
    }
    assert_eq!(
        fp.fingerprint_state(&["x", "y"], &[("x", &x), ("x", &y)]),
        Err(FingerprintError::DuplicateBinding { name: "x".into() })
    );
}

#[test]
fn polynomial_catalog_matches_tlc_and_rejects_inconsistency() {
    let catalog = include_str!("../../../baseline/fp64-polynomials.json");
    let coefficients = catalog
        .split_once("\"polynomial_hex_by_index\": [")
        .unwrap()
        .1
        .split_once(']')
        .unwrap()
        .0;
    for (index, hex) in coefficients.split(',').enumerate() {
        let polynomial = word(hex.trim().trim_matches('"'));
        let fp = Fingerprint::new(index, Some(polynomial), []).unwrap();
        assert_eq!(fp.fingerprint_state(&[], &[]), Ok(polynomial));
    }
    assert_eq!(coefficients.split(',').count(), 131);
    for (index, polynomial) in [
        (0, 0x9114_98ae_0e66_bad6),
        (17, 0x939b_1ea9_3304_0a4e),
        (128, 0xa3cd_7129_9c8b_3bfd),
        (130, 0x91f5_a5fa_9c55_15a5),
    ] {
        assert_eq!(
            Fingerprint::new(index, None, []).unwrap().polynomial(),
            polynomial
        );
    }
    assert!(matches!(
        Fingerprint::new(131, None, []),
        Err(FingerprintError::InvalidPolynomialIndex { index: 131 })
    ));
    assert!(matches!(
        Fingerprint::new(17, Some(0x9114_98ae_0e66_bad6), []),
        Err(FingerprintError::PolynomialMismatch { .. })
    ));
}

#[test]
fn deep_values_are_checked_before_native_normalization() {
    let fp = Fingerprint::new(17, None, []).unwrap();
    let wrap = |mut value, depth| {
        for _ in 0..depth {
            value = Value::tuple([value]).unwrap();
        }
        value
    };
    let _fingerprint = fp
        .fingerprint_value(&wrap(Value::bool(true), 127))
        .expect("the maximum supported nesting depth is accepted");
    assert_eq!(
        fp.fingerprint_value(&wrap(Value::bool(true), 128)),
        Err(FingerprintError::NestingLimit { limit: 128 })
    );
    let left = wrap(Value::int(1), 512);
    let right = wrap(Value::int(2), 512);
    let outer = Value::set([left, right]);
    assert!(matches!(
        fp.fingerprint_value(&outer),
        Err(FingerprintError::NestingLimit { .. })
    ));
}

type ValueRow = (&'static str, &'static str, &'static str, &'static str);
type StateRow = (&'static str, &'static str, &'static str, &'static str);

enum Observation {
    Full,
    View,
    Symmetry,
    ViewAndSymmetry,
}

struct StateTrial {
    model_tokens: [i32; 2],
    flag: &'static str,
    fixed: &'static str,
    slots: [&'static str; 3],
    rows: &'static [StateRow; 4],
    observation: Observation,
}

// Numeric projection of baseline/native-fingerprint-vectors.json. Repeated
// observations reuse the rows below so the tests need no JSON dependency.
// Value rows are (name, bytes, fingerprint, fingerprint after byte a5).
#[rustfmt::skip]
const FP17: &[ValueRow] = &[
    ("false", "0066", "efac2eeaa7c9f3ba", "e42a279e7797101f"),
    ("int:-1", "01ffffffff", "e12bdbb6d4906d18", "0aa84555b055433a"),
    ("int:-16909060", "01fcfcfdfe", "856fb0c470ccd347", "6eec2e271409fd65"),
    ("int:-2147483648", "0100000080", "dee3f0c4eae47f13", "35606e278e215131"),
    ("int:0", "0100000000", "4d78ee6dd9e0755d", "a6fb708ebd255b7f"),
    ("int:16909060", "0104030201", "5c18d607e5645781", "b79b48e481a179a3"),
    ("int:2147483647", "01ffffff7f", "72b0c51fe7946756", "99335bfc83514974"),
    ("integer-function", "090200000001010000000074010200000001f9ffffff", "995eab4d71c1c340", "21880b13870bd526"),
    ("interval-function", "090200000001010000000074010200000001f9ffffff", "995eab4d71c1c340", "21880b13870bd526"),
    ("model-set", "050200000015060000001507000000", "f1fe3363ca312f93", "a9e686643b072aef"),
    ("model:mvAlpha", "1506000000", "8562c414359451fb", "6ee15af751517fd9"),
    ("model:mvBeta", "1507000000", "56a1a72b440c6da8", "bd2239c820c9438a"),
    ("nested-set", "0502000000050200000001ffffffff0103000000050200000001010000000102000000", "c1be82ce9112a9ad", "bc113b3f44923544"),
    ("record", "090200000003010000007a01020000000301000000610066", "b8e9aa7396bad560", "9cda689be2f1c346"),
    ("string-function", "090200000003010000007a01020000000301000000610066", "b8e9aa7396bad560", "9cda689be2f1c346"),
    ("string:", "0300000000", "43346dced96735fa", "a8b7f32dbda21bd8"),
    ("string:41", "030100000041", "09a946e46298bfad", "a73ba23cefa5a39a"),
    ("string:41c3a9c581f09f9880", "030500000041e9413d00", "4f20c2c13d81278a", "79ae2664fa1cb39a"),
    ("string:c581", "030100000041", "09a946e46298bfad", "a73ba23cefa5a39a"),
    ("string:f09f9880", "03020000003d00", "bf90886f604df35f", "e7e9ac4df1885210"),
    ("true", "0074", "3e8d62873ab3ac5e", "350b6bf3eaed4ffb"),
    ("tuple", "090200000001010000000074010200000001f9ffffff", "995eab4d71c1c340", "21880b13870bd526"),
];

#[rustfmt::skip]
const FP0: &[ValueRow] = &[
    ("false", "0066", "d912ae59071cef72", "3cb850e7c995a5e5"),
    ("int:-1", "01ffffffff", "2ce34a8160fe01f7", "5f9a3912d9e23e71"),
    ("int:-16909060", "01fcfcfdfe", "b769607fd0ce814f", "c41013ec69d2bec9"),
    ("int:-2147483648", "0100000080", "41aea62603ab6355", "32d7d5b5bab75cd3"),
    ("int:0", "0100000000", "d0ba3e880dcdd983", "a3c34d1bb4d1e605"),
    ("int:16909060", "0104030201", "bb7d56a0ef320aab", "c8042533562e352d"),
    ("int:2147483647", "01ffffff7f", "bdf7d22f6e98bb21", "ce8ea1bcd78484a7"),
    ("integer-function", "090200000001010000000074010200000001f9ffffff", "6c065d7e6a7da8dc", "4674de0095f47b9c"),
    ("interval-function", "090200000001010000000074010200000001f9ffffff", "6c065d7e6a7da8dc", "4674de0095f47b9c"),
    ("model-set", "050200000015060000001507000000", "c047a1551fcc2b97", "cebfd220b98c5ea3"),
    ("model:mvAlpha", "1506000000", "dd5c258199d98539", "ae25561220c5babf"),
    ("model:mvBeta", "1507000000", "fb9e88c632409809", "88e7fb558b5ca78f"),
    ("nested-set", "0502000000050200000001ffffffff0103000000050200000001010000000102000000", "89f9c914d0c82b41", "549a317e360edf2b"),
    ("record", "090200000003010000007a01020000000301000000610066", "3236bc35b09f392a", "294dc69445cc4909"),
    ("string-function", "090200000003010000007a01020000000301000000610066", "3236bc35b09f392a", "294dc69445cc4909"),
    ("string:", "0300000000", "2d2c49000856a2b1", "5e553a93b14a9d37"),
    ("string:41", "030100000041", "d9953a1d4ef62802", "d63bfc43f5e3f0ad"),
    ("string:41c3a9c581f09f9880", "030500000041e9413d00", "946ae18719929c71", "428d327571ef9727"),
    ("string:c581", "030100000041", "d9953a1d4ef62802", "d63bfc43f5e3f0ad"),
    ("string:f09f9880", "03020000003d00", "59bdb0ac178071b1", "2d28d5da089e7cde"),
    ("true", "0074", "67160b34d23c0a57", "82bcf58a1cb540c0"),
    ("tuple", "090200000001010000000074010200000001f9ffffff", "6c065d7e6a7da8dc", "4674de0095f47b9c"),
];

#[rustfmt::skip]
const NOISE: &[ValueRow] = &[
    ("model-set", "050200000015170000001518000000", "9f01b47c3311562f", "c719017bc2275353"),
    ("model:mvAlpha", "1517000000", "cffe8b06f5ef5e04", "247d15e5912a7026"),
    ("model:mvBeta", "1518000000", "f6754e08b5c65b51", "1df6d0ebd1037573"),
];

#[rustfmt::skip]
const REVERSED: &[ValueRow] = &[
    ("model:mvAlpha", "1507000000", "56a1a72b440c6da8", "bd2239c820c9438a"),
    ("model:mvBeta", "1506000000", "8562c414359451fb", "6ee15af751517fd9"),
    ("record", "0902000000030100000061006603010000007a0102000000", "cb9b9348172ae3fa", "efa851a06361f5dc"),
    ("string-function", "0902000000030100000061006603010000007a0102000000", "cb9b9348172ae3fa", "efa851a06361f5dc"),
];

// State rows are (full bytes, full fingerprint, owner fingerprint, observed fingerprint).
#[rustfmt::skip]
const UNREDUCED: [StateRow; 4] = [
    ("006601fcfcfdfe1501000000", "d68a2bd424e7ef46", "f046970cad4ccd78", "d68a2bd424e7ef46"),
    ("007401fcfcfdfe1501000000", "cd694da9273ac486", "f046970cad4ccd78", "cd694da9273ac486"),
    ("006601fcfcfdfe1502000000", "85f9b3c7d047bf2e", "a3350f1f59ec9d10", "85f9b3c7d047bf2e"),
    ("007401fcfcfdfe1502000000", "9e1ad5bad39a94ee", "a3350f1f59ec9d10", "9e1ad5bad39a94ee"),
];

#[rustfmt::skip]
const UNREDUCED_NOISE: [StateRow; 4] = [
    ("006601fcfcfdfe1512000000", "1ca69fea61a48c82", "3a6a2332e80faebc", "1ca69fea61a48c82"),
    ("007401fcfcfdfe1512000000", "0745f9976279a742", "3a6a2332e80faebc", "0745f9976279a742"),
    ("006601fcfcfdfe1513000000", "cf65fcd5103cb0d1", "e9a9400d999792ef", "cf65fcd5103cb0d1"),
    ("007401fcfcfdfe1513000000", "d4869aa813e19b11", "e9a9400d999792ef", "d4869aa813e19b11"),
];

#[rustfmt::skip]
const REORDERED_CONFIG_BINDINGS: [StateRow; 4] = [
    ("006601fcfcfdfe1502000000", "85f9b3c7d047bf2e", "a3350f1f59ec9d10", "85f9b3c7d047bf2e"),
    ("007401fcfcfdfe1502000000", "9e1ad5bad39a94ee", "a3350f1f59ec9d10", "9e1ad5bad39a94ee"),
    ("006601fcfcfdfe1501000000", "d68a2bd424e7ef46", "f046970cad4ccd78", "d68a2bd424e7ef46"),
    ("007401fcfcfdfe1501000000", "cd694da9273ac486", "f046970cad4ccd78", "cd694da9273ac486"),
];

#[rustfmt::skip]
const SECOND_COLLIDING_DECLARATION_ORDER: [StateRow; 4] = [
    ("01fcfcfdfe00661501000000", "76a39d2fc66c35c5", "f046970cad4ccd78", "76a39d2fc66c35c5"),
    ("01fcfcfdfe00741501000000", "6efc3dc93e925150", "f046970cad4ccd78", "6efc3dc93e925150"),
    ("01fcfcfdfe00661502000000", "25d0053c32cc65ad", "a3350f1f59ec9d10", "25d0053c32cc65ad"),
    ("01fcfcfdfe00741502000000", "3d8fa5daca320138", "a3350f1f59ec9d10", "3d8fa5daca320138"),
];

#[rustfmt::skip]
const VIEW: [StateRow; 4] = [
    ("006601fcfcfdfe1501000000", "d68a2bd424e7ef46", "f046970cad4ccd78", "f046970cad4ccd78"),
    ("007401fcfcfdfe1501000000", "cd694da9273ac486", "f046970cad4ccd78", "f046970cad4ccd78"),
    ("006601fcfcfdfe1502000000", "85f9b3c7d047bf2e", "a3350f1f59ec9d10", "a3350f1f59ec9d10"),
    ("007401fcfcfdfe1502000000", "9e1ad5bad39a94ee", "a3350f1f59ec9d10", "a3350f1f59ec9d10"),
];

#[rustfmt::skip]
const SYMMETRY: [StateRow; 4] = [
    ("006601fcfcfdfe1501000000", "d68a2bd424e7ef46", "f046970cad4ccd78", "d68a2bd424e7ef46"),
    ("007401fcfcfdfe1501000000", "cd694da9273ac486", "f046970cad4ccd78", "cd694da9273ac486"),
    ("006601fcfcfdfe1502000000", "85f9b3c7d047bf2e", "a3350f1f59ec9d10", "d68a2bd424e7ef46"),
    ("007401fcfcfdfe1502000000", "9e1ad5bad39a94ee", "a3350f1f59ec9d10", "cd694da9273ac486"),
];

#[rustfmt::skip]
const VIEW_AND_SYMMETRY: [StateRow; 4] = [
    ("006601fcfcfdfe1501000000", "d68a2bd424e7ef46", "f046970cad4ccd78", "f046970cad4ccd78"),
    ("007401fcfcfdfe1501000000", "cd694da9273ac486", "f046970cad4ccd78", "f046970cad4ccd78"),
    ("006601fcfcfdfe1502000000", "85f9b3c7d047bf2e", "a3350f1f59ec9d10", "f046970cad4ccd78"),
    ("007401fcfcfdfe1502000000", "9e1ad5bad39a94ee", "a3350f1f59ec9d10", "f046970cad4ccd78"),
];

const STATE_TRIALS: &[StateTrial] = &[
    // unreduced
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &UNREDUCED,
        observation: Observation::Full,
    },
    // unreduced-repeat
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &UNREDUCED,
        observation: Observation::Full,
    },
    // unreduced-noise
    StateTrial {
        model_tokens: [18, 19],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &UNREDUCED_NOISE,
        observation: Observation::Full,
    },
    // reordered-declarations
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &UNREDUCED,
        observation: Observation::Full,
    },
    // reordered-config-bindings
    StateTrial {
        model_tokens: [2, 1],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &REORDERED_CONFIG_BINDINGS,
        observation: Observation::Full,
    },
    // first-colliding-declaration-order
    StateTrial {
        model_tokens: [1, 2],
        flag: "Aa",
        fixed: "BB",
        slots: ["Aa", "BB", "z"],
        rows: &UNREDUCED,
        observation: Observation::Full,
    },
    // second-colliding-declaration-order
    StateTrial {
        model_tokens: [1, 2],
        flag: "Aa",
        fixed: "BB",
        slots: ["BB", "Aa", "z"],
        rows: &SECOND_COLLIDING_DECLARATION_ORDER,
        observation: Observation::Full,
    },
    // view
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &VIEW,
        observation: Observation::View,
    },
    // symmetry
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &SYMMETRY,
        observation: Observation::Symmetry,
    },
    // view-and-symmetry
    StateTrial {
        model_tokens: [1, 2],
        flag: "a",
        fixed: "m",
        slots: ["a", "m", "z"],
        rows: &VIEW_AND_SYMMETRY,
        observation: Observation::ViewAndSymmetry,
    },
];
