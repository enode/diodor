//! Deterministic mutation/fuzz smoke test for `diodor_config::parse`.
//!
//! Runs a fast fixed seed in PR CI (<0.2 s) and scales with `FUZZ_CASES`
//! locally to assert panic-freedom on arbitrary and mutated `.cfg` inputs.

#![cfg(test)]

use diodor_config::parse;

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let Ok(upper_u64) = u64::try_from(upper) else {
            return 0;
        };
        usize::try_from(self.next_u64() % upper_u64).unwrap_or(0)
    }
}

const TOKENS: &[&str] = &[
    "SPECIFICATION",
    "INIT",
    "NEXT",
    "INVARIANT",
    "INVARIANTS",
    "PROPERTY",
    "PROPERTIES",
    "CONSTANT",
    "CONSTANTS",
    "CONSTRAINT",
    "ACTION_CONSTRAINT",
    "SYMMETRY",
    "VIEW",
    "CHECK_DEADLOCK",
    "TRUE",
    "FALSE",
    "=",
    "<-",
    "{",
    "}",
    ",",
    "\"a\"",
    "0",
    "-1",
    "Foo",
    "Bar",
    "\\* comment\n",
    "(* c *)",
    "\n",
    " ",
];

fn fuzz_cases() -> usize {
    std::env::var("FUZZ_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1_000)
}

#[test]
fn config_parser_never_panics_on_random_inputs() {
    let cases = fuzz_cases();
    let mut rng = SplitMix64::new(0xc0ff_ee20_2611_2501);

    for case in 0..cases {
        let input = if case % 2 == 0 {
            let len = rng.gen_range(32);
            let mut s = String::new();
            for _ in 0..len {
                s.push_str(TOKENS[rng.gen_range(TOKENS.len())]);
                s.push(' ');
            }
            s
        } else {
            let len = rng.gen_range(96);
            let mut s = String::with_capacity(len);
            for _ in 0..len {
                let b = u8::try_from(rng.gen_range(95) + 32).unwrap_or(b' ');
                s.push(char::from(b));
            }
            s
        };
        let _result = parse(&input);
    }
}
