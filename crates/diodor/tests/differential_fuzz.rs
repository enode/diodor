//! Grammar-aware differential fuzzer: composes random valid TLA+ specs
//! combining records, functions, sequences, `LET`, `CHOOSE`, `EXCEPT`, `CASE`,
//! `CONSTRAINT`, `ACTION_CONSTRAINT`, `VIEW`, `SYMMETRY`, shadowed operator
//! names (`Range`/`Min`), and liveness (`<>` / `[]<>`), then asserts exact
//! parity across `Optimized (1w)`, `Optimized (4w)`, `Optimized (fp128, 4w)`,
//! and `Reference (1w)`.
//!
//! Default CI run tests 25 deterministic seeds (~10s debug, <1s release).
//! Override with:
//! `DIODOR_FUZZ_SEEDS=2000 DIODOR_FUZZ_SEED_BASE=10000 cargo test --release -p diodor --test differential_fuzz`

#![cfg(test)]

use std::fs;
use std::num::NonZeroUsize;

use diodor::{CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile};
use tempfile::TempDir;

const F_RECORD: u16 = 1 << 0;
const F_SEQ: u16 = 1 << 1;
const F_SYM: u16 = 1 << 2;
const F_SHADOW: u16 = 1 << 3;
const F_CONSTRAINT: u16 = 1 << 4;
const F_ACTION_CONSTRAINT: u16 = 1 << 5;
const F_VIEW: u16 = 1 << 6;
const F_LIVENESS: u16 = 1 << 7;
const F_LAZY_UNION: u16 = 1 << 8;
const F_INV_FAIL: u16 = 1 << 9;
const F_CHOOSE_Y: u16 = 1 << 10;

struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    const fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, low: usize, high_exclusive: usize) -> usize {
        let span = u64::try_from(high_exclusive - low).expect("range fits u64");
        let offset = usize::try_from(self.next_u64() % span).expect("offset fits usize");
        low + offset
    }

    const fn coin(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn chance(&mut self, pct: usize) -> bool {
        self.range(0, 100) < pct
    }
}

struct FuzzConfig {
    max_x: usize,
    max_y: usize,
    flags: u16,
}

impl FuzzConfig {
    const fn has(&self, bit: u16) -> bool {
        (self.flags & bit) != 0
    }
}

struct FuzzSpec {
    seed: u64,
    tla: String,
    cfg: String,
}

fn push_line(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}

fn parse_distinct(output: &str) -> Option<usize> {
    let mut last = None;
    for line in output.lines() {
        if let Some((prefix, _)) = line.split_once(" distinct states found")
            && let Some(num_str) = prefix.split_whitespace().last()
            && let Ok(n) = num_str.parse::<usize>()
        {
            last = Some(n);
        }
    }
    last
}

fn sample_config(rng: &mut Rng) -> FuzzConfig {
    let mut flags = 0_u16;
    let mut set = |cond: bool, bit: u16| {
        if cond {
            flags |= bit;
        }
    };
    let use_sym = rng.chance(30);
    let use_constraint = rng.chance(45);
    let use_view = !use_sym && rng.chance(25);
    set(rng.chance(70), F_RECORD);
    set(rng.chance(50), F_SEQ);
    set(use_sym, F_SYM);
    set(rng.chance(35), F_SHADOW);
    set(use_constraint, F_CONSTRAINT);
    set(rng.chance(35), F_ACTION_CONSTRAINT);
    set(use_view, F_VIEW);
    set(
        !use_sym && !use_view && !use_constraint && rng.chance(25),
        F_LIVENESS,
    );
    set(rng.chance(40), F_LAZY_UNION);
    set(rng.chance(25), F_INV_FAIL);
    set(rng.coin(), F_CHOOSE_Y);
    FuzzConfig {
        max_x: rng.range(2, 4),
        max_y: rng.range(2, 4),
        flags,
    }
}

fn append_actions(tla: &mut String, f: &FuzzConfig) {
    let x_guard = if f.has(F_CONSTRAINT) {
        format!("x <= {}", f.max_x)
    } else {
        format!("x < {}", f.max_x)
    };
    push_line(tla, "StepX ==");
    push_line(tla, &format!("    /\\ {x_guard}"));
    if f.has(F_SHADOW) {
        push_line(tla, "    /\\ LET r == Range(x) IN r >= 0");
    }
    push_line(tla, "    /\\ x' = x + 1");
    push_line(tla, "    /\\ y' = y");
    if f.has(F_RECORD) {
        let val_expr = if f.has(F_SHADOW) {
            "Min(x + 1, 3)"
        } else {
            "x + 1"
        };
        push_line(
            tla,
            &format!(
                "    /\\ rec' = [rec EXCEPT ![x % 2] = [v |-> {val_expr}, tag |-> IF (x % 2) = 0 THEN \"b\" ELSE \"a\"]]"
            ),
        );
    }
    if f.has(F_SEQ) {
        push_line(
            tla,
            "    /\\ seq' = IF Len(seq) < 3 THEN Append(seq, x + 1) ELSE Tail(seq)",
        );
    }
    if f.has(F_SYM) {
        push_line(tla, "    /\\ owner' = owner");
    }

    let y_guard = if f.has(F_CONSTRAINT) {
        format!("y <= {}", f.max_y)
    } else {
        format!("y < {}", f.max_y)
    };
    push_line(tla, "StepY ==");
    push_line(tla, &format!("    /\\ {y_guard}"));
    if f.has(F_CHOOSE_Y) {
        push_line(
            tla,
            "    /\\ LET d == CHOOSE v \\in {1, 2} : v = 1 IN y' = y + d",
        );
    } else {
        push_line(tla, "    /\\ y' = CASE y = 0 -> 1 [] OTHER -> y + 1");
    }
    push_line(tla, "    /\\ x' = x");
    if f.has(F_RECORD) {
        push_line(
            tla,
            "    /\\ rec' = [k \\in 0..1 |-> [v |-> (y + k) % 4, tag |-> \"a\"]]",
        );
    }
    if f.has(F_SEQ) {
        push_line(tla, "    /\\ UNCHANGED seq");
    }
    if f.has(F_SYM) {
        push_line(tla, "    /\\ \\E p \\in Procs : owner' = p");
    }

    push_line(tla, "Swap ==");
    push_line(tla, "    /\\ x + y > 0");
    push_line(tla, "    /\\ \\E d \\in {0, 1} :");
    push_line(tla, &format!("        /\\ x' = (y + d) % {}", f.max_x));
    push_line(tla, &format!("        /\\ y' = x % {}", f.max_y));
    let mut unchanged = Vec::new();
    if f.has(F_RECORD) {
        unchanged.push("rec");
    }
    if f.has(F_SEQ) {
        unchanged.push("seq");
    }
    if f.has(F_SYM) {
        unchanged.push("owner");
    }
    if !unchanged.is_empty() {
        push_line(
            tla,
            &format!("        /\\ UNCHANGED <<{}>>", unchanged.join(", ")),
        );
    }
}

fn build_cfg(f: &FuzzConfig) -> String {
    let mut cfg = String::new();
    if f.has(F_SYM) && f.has(F_LAZY_UNION) {
        push_line(&mut cfg, "CONSTANTS m1 = m1 m2 = m2 NULL = NULL");
    } else if f.has(F_SYM) {
        push_line(&mut cfg, "CONSTANTS m1 = m1 m2 = m2");
    } else if f.has(F_LAZY_UNION) {
        push_line(&mut cfg, "CONSTANT NULL = NULL");
    }
    if f.has(F_LIVENESS) {
        push_line(&mut cfg, "SPECIFICATION Spec");
        push_line(&mut cfg, "PROPERTY Live");
    } else {
        push_line(&mut cfg, "INIT Init");
        push_line(&mut cfg, "NEXT Next");
    }
    if f.has(F_SYM) {
        push_line(&mut cfg, "SYMMETRY Sym");
    }
    if f.has(F_CONSTRAINT) {
        push_line(&mut cfg, "CONSTRAINT StateBound");
    }
    if f.has(F_ACTION_CONSTRAINT) {
        push_line(&mut cfg, "ACTION_CONSTRAINT ActBound");
    }
    if f.has(F_VIEW) {
        push_line(&mut cfg, "VIEW StateView");
    }
    push_line(&mut cfg, "INVARIANT Inv");
    cfg
}

fn generate_spec(seed: u64) -> FuzzSpec {
    let mut rng = Rng::new(seed);
    let f = sample_config(&mut rng);

    let mut vars = vec!["x", "y"];
    if f.has(F_RECORD) {
        vars.push("rec");
    }
    if f.has(F_SEQ) {
        vars.push("seq");
    }
    if f.has(F_SYM) {
        vars.push("owner");
    }
    let vars_csv = vars.join(", ");

    let mut tla = String::new();
    push_line(&mut tla, "---- MODULE Spec ----");
    push_line(&mut tla, "EXTENDS Integers, Sequences, FiniteSets, TLC");
    if f.has(F_SYM) && f.has(F_LAZY_UNION) {
        push_line(&mut tla, "CONSTANTS m1, m2, NULL");
    } else if f.has(F_SYM) {
        push_line(&mut tla, "CONSTANTS m1, m2");
    } else if f.has(F_LAZY_UNION) {
        push_line(&mut tla, "CONSTANT NULL");
    }
    push_line(&mut tla, &format!("VARIABLES {vars_csv}"));
    push_line(&mut tla, &format!("vars == <<{vars_csv}>>"));

    if f.has(F_SYM) {
        push_line(&mut tla, "Procs == {m1, m2}");
        push_line(&mut tla, "Sym == Permutations(Procs)");
    }
    if f.has(F_SHADOW) {
        push_line(&mut tla, "Range(k) == y + k");
        push_line(&mut tla, "Min(a, b) == IF a + y <= b THEN a ELSE b");
    }

    push_line(&mut tla, "Init ==");
    push_line(&mut tla, "    /\\ x = 0");
    push_line(&mut tla, "    /\\ y = 0");
    if f.has(F_RECORD) {
        push_line(
            &mut tla,
            "    /\\ rec = [k \\in 0..1 |-> [v |-> 0, tag |-> \"a\"]]",
        );
    }
    if f.has(F_SEQ) {
        push_line(&mut tla, "    /\\ seq = <<0>>");
    }
    if f.has(F_SYM) {
        push_line(&mut tla, "    /\\ owner \\in Procs");
    }

    append_actions(&mut tla, &f);

    push_line(&mut tla, "Stutter == UNCHANGED vars");
    push_line(&mut tla, "Next == StepX \\/ StepY \\/ Swap \\/ Stutter");

    if f.has(F_CONSTRAINT) {
        push_line(
            &mut tla,
            &format!("StateBound == x <= {} /\\ y <= {}", f.max_x, f.max_y),
        );
    }
    if f.has(F_ACTION_CONSTRAINT) {
        // Strictly tighter than `x <= max_x /\ y <= max_y` so `ACTION_CONSTRAINT`
        // actively prunes transitions that `StateBound` alone would admit.
        push_line(
            &mut tla,
            &format!("ActBound == x' + y' < {}", f.max_x + f.max_y),
        );
    }
    if f.has(F_VIEW) {
        push_line(&mut tla, "StateView == <<x, y>>");
    }
    let inv_limit = if f.has(F_INV_FAIL) {
        f.max_x - 1
    } else {
        f.max_x + f.max_y + 2
    };
    push_line(&mut tla, "Inv ==");
    push_line(&mut tla, &format!("    /\\ x <= {inv_limit}"));
    if f.has(F_LAZY_UNION) {
        push_line(&mut tla, "    /\\ x \\in (Int \\union {NULL})");
        push_line(&mut tla, "    /\\ y \\in UNION {0..9, {NULL}}");
    }
    if f.has(F_LIVENESS) {
        push_line(
            &mut tla,
            "Spec == Init /\\ [][Next]_vars /\\ WF_vars(StepX)",
        );
        push_line(&mut tla, "Live == <>(x >= 1)");
    }
    push_line(&mut tla, "====");

    FuzzSpec {
        seed,
        tla,
        cfg: build_cfg(&f),
    }
}

fn assert_fuzz_parity(spec: &FuzzSpec) {
    let dir = TempDir::new().expect("tempdir");
    let tla_path = dir.path().join("Spec.tla");
    let cfg_path = dir.path().join("Spec.cfg");
    fs::write(&tla_path, &spec.tla).expect("write tla");
    fs::write(&cfg_path, &spec.cfg).expect("write cfg");

    let mut ref_options = CheckOptions::new();
    ref_options.workers = NonZeroUsize::new(1).map(Workers::Count);
    let ref_req = CheckRequest {
        root: tla_path.clone(),
        config: Some(cfg_path.clone()),
        options: ref_options,
    };
    let mut ref_buf = Vec::new();
    let ref_code = check_with_profile(
        &ref_req,
        dir.path(),
        ExecutionProfile::Reference,
        &mut ref_buf,
    )
    .expect("reference run");
    let ref_out = String::from_utf8_lossy(&ref_buf);
    assert!(
        matches!(ref_code, 0 | 11 | 12 | 13),
        "FUZZ generated invalid spec seed={} (ref_code={ref_code}):\n--- TLA ---\n{}\n--- CFG ---\n{}\n--- REF ---\n{ref_out}",
        spec.seed,
        spec.tla,
        spec.cfg
    );
    let ref_dist = (ref_code == 0).then(|| {
        parse_distinct(&ref_out).unwrap_or_else(|| {
            panic!(
                "FUZZ missing reference distinct count seed={}:\n{ref_out}",
                spec.seed
            )
        })
    });

    for (workers, fingerprint) in [(1_usize, false), (4_usize, false), (4_usize, true)] {
        let mut opt_options = CheckOptions::new();
        opt_options.workers = NonZeroUsize::new(workers).map(Workers::Count);
        opt_options.fingerprint = fingerprint;
        let opt_req = CheckRequest {
            root: tla_path.clone(),
            config: Some(cfg_path.clone()),
            options: opt_options,
        };
        let mut opt_buf = Vec::new();
        let opt_code = check_with_profile(
            &opt_req,
            dir.path(),
            ExecutionProfile::Optimized,
            &mut opt_buf,
        )
        .expect("optimized run");
        let opt_out = String::from_utf8_lossy(&opt_buf);

        assert_eq!(
            opt_code, ref_code,
            "FUZZ EXIT MISMATCH seed={} (workers={workers}, fp128={fingerprint}):\n--- TLA ---\n{}\n--- CFG ---\n{}\n--- OPT ({opt_code}) ---\n{opt_out}\n--- REF ({ref_code}) ---\n{ref_out}",
            spec.seed, spec.tla, spec.cfg
        );
        if let Some(expected_dist) = ref_dist {
            let opt_dist = parse_distinct(&opt_out);
            assert_eq!(
                opt_dist,
                Some(expected_dist),
                "FUZZ DISTINCT MISMATCH seed={} (workers={workers}, fp128={fingerprint}):\n--- TLA ---\n{}\n--- CFG ---\n{}\n--- OPT ---\n{opt_out}\n--- REF ---\n{ref_out}",
                spec.seed,
                spec.tla,
                spec.cfg
            );
        }
    }
}

#[test]
fn grammar_aware_differential_fuzz_smoke() {
    let count: usize = std::env::var("DIODOR_FUZZ_SEEDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(25);
    let base: u64 = std::env::var("DIODOR_FUZZ_SEED_BASE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0x2026_1201_0000_0001);

    for i in 0..count {
        let seed = base.wrapping_add(u64::try_from(i).expect("index fits u64"));
        let spec = generate_spec(seed);
        assert_fuzz_parity(&spec);
    }
}
