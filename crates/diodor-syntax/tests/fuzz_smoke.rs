//! Deterministic mutation/fuzz smoke test for `diodor_syntax::parse_module`.
//!
//! Runs a fast fixed seed in PR CI (<0.5 s) and scales with `FUZZ_CASES`
//! locally to assert panic-freedom on arbitrary and mutated TLA+ inputs.

#![cfg(test)]

use diodor_syntax::module::parse_module;
use diodor_syntax::parse_expression;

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

const SEEDS: &[&str] = &[
    "---- MODULE M ----\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\n====",
    "---- MODULE M ----\nEXTENDS Naturals, Sequences\nInit == x \\in {1..3}\nNext == [x EXCEPT ![1] = @ + 1]\n====",
    "---- MODULE M ----\nOp(a, b) == LET y == CHOOSE z \\in {a, b} : TRUE IN IF y = a THEN <<a>> ELSE [f |-> b]\n====",
    "---- MODULE M ----\nCASE x = 1 -> 2 [] x = 2 -> 3 [] OTHER -> 0\n====",
    "---- MODULE M ----\nSpec == Init /\\ [][Next]_<<x, y>> /\\ WF_x(Next) /\\ SF_y(Next)\n====",
];

const TOKENS: &[&str] = &[
    "----",
    "MODULE",
    "====",
    "EXTENDS",
    "VARIABLE",
    "CONSTANTS",
    "==",
    "/\\",
    "\\/",
    "=>",
    "<=>",
    "~",
    "=",
    "#",
    "<",
    "<=",
    ">",
    ">=",
    "\\in",
    "\\notin",
    "\\cup",
    "\\cap",
    "\\subseteq",
    "\\\\",
    "\\E",
    "\\A",
    "CHOOSE",
    "LET",
    "IN",
    "IF",
    "THEN",
    "ELSE",
    "CASE",
    "[]",
    "->",
    "OTHER",
    "EXCEPT",
    "!",
    "@",
    "|->",
    ":",
    "<<",
    ">>",
    "{",
    "}",
    "[",
    "]",
    "(",
    ")",
    ",",
    ".",
    "'",
    "0",
    "1",
    "TRUE",
    "FALSE",
    "\"s\"",
    "x",
    "y",
    "UNCHANGED",
    "ENABLED",
    "WF_x",
    "SF_x",
    "<>",
    "(* c *)",
    "\\* c\n",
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
fn parser_never_panics_on_random_token_soups_and_mutated_modules() {
    let cases = fuzz_cases();
    let mut rng = SplitMix64::new(0xface_b00c_2026_1125);

    for case in 0..cases {
        let input = match case % 3 {
            0 => {
                // Random token soup wrapped in module header/footer.
                let len = rng.gen_range(40);
                let mut s = String::from("---- MODULE Fuzz ----\n");
                for _ in 0..len {
                    s.push_str(TOKENS[rng.gen_range(TOKENS.len())]);
                    s.push(' ');
                }
                s.push_str("\n====");
                s
            }
            1 => {
                // Mutate a valid seed by deleting/inserting/swapping byte slices on char boundaries.
                let seed = SEEDS[rng.gen_range(SEEDS.len())];
                let mut chars: Vec<char> = seed.chars().collect();
                let mutations = 1 + rng.gen_range(6);
                for _ in 0..mutations {
                    if chars.is_empty() {
                        break;
                    }
                    let pos = rng.gen_range(chars.len());
                    match rng.gen_range(3) {
                        0 => {
                            chars.remove(pos);
                        }
                        1 => {
                            let tok = TOKENS[rng.gen_range(TOKENS.len())];
                            for (offset, ch) in tok.chars().enumerate() {
                                chars.insert(pos + offset, ch);
                            }
                        }
                        _ => {
                            let other = rng.gen_range(chars.len());
                            chars.swap(pos, other);
                        }
                    }
                }
                chars.into_iter().collect()
            }
            _ => {
                // Pure random ASCII / UTF-8 noise.
                let len = rng.gen_range(128);
                let mut s = String::with_capacity(len);
                for _ in 0..len {
                    let b = u8::try_from(rng.gen_range(95) + 32).unwrap_or(b' ');
                    s.push(char::from(b));
                }
                s
            }
        };
        let _mod_result = parse_module(&input);
        let _expr_result = parse_expression(&input);
    }
}
