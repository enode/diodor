//! Integration tests verifying sequential and concurrent in-process check
//! isolation (zero cross-run TLS or L2 cache leakage) and `ExactKey::Frame`
//! equality soundness.

#![cfg(test)]

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash as _, Hasher as _};
use std::num::NonZeroUsize;
use std::sync::{Arc, Barrier};

use diodor::provider::ExactKey;
use diodor::{
    CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile, clear_worker_caches,
};
use diodor_eval::ValueFrame;
use diodor_values::Value;
use tempfile::TempDir;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CheckSummary {
    code: u8,
    generated: Option<usize>,
    distinct: Option<usize>,
}

fn parse_counts(output: &str) -> (Option<usize>, Option<usize>) {
    let mut generated = None;
    let mut distinct = None;
    for line in output.lines() {
        if let Some((before_dist, _)) = line.split_once(" distinct states found") {
            if let Some(d_str) = before_dist.split_whitespace().last()
                && let Ok(d) = d_str.parse::<usize>()
            {
                distinct = Some(d);
            }
            if let Some((before_gen, _)) = before_dist.split_once(" states generated,")
                && let Some(g_str) = before_gen.split_whitespace().last()
                && let Ok(g) = g_str.parse::<usize>()
            {
                generated = Some(g);
            }
        }
    }
    (generated, distinct)
}

fn run_spec(
    tla: &str,
    cfg: &str,
    profile: ExecutionProfile,
    workers: usize,
    fingerprint: bool,
) -> (CheckSummary, String) {
    let dir = TempDir::new().expect("tempdir");
    let tla_path = dir.path().join("Spec.tla");
    let cfg_path = dir.path().join("Spec.cfg");
    fs::write(&tla_path, tla).expect("write tla");
    fs::write(&cfg_path, cfg).expect("write cfg");

    let mut options = CheckOptions::new();
    options.workers = NonZeroUsize::new(workers).map(Workers::Count);
    options.fingerprint = fingerprint;
    let req = CheckRequest {
        root: tla_path,
        config: Some(cfg_path),
        options,
    };
    let mut buf = Vec::new();
    let code = check_with_profile(&req, dir.path(), profile, &mut buf).expect("check");
    let output = String::from_utf8_lossy(&buf).into_owned();
    let (generated, distinct) = parse_counts(&output);
    (
        CheckSummary {
            code,
            generated,
            distinct,
        },
        output,
    )
}

const SYM_SPEC: &str = r#"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANTS Procs
VARIABLES state, owner

Sym == Permutations(Procs)

Init ==
    /\ state = [p \in Procs |-> "idle"]
    /\ owner = "none"

Try(p) ==
    /\ state[p] = "idle"
    /\ state' = [state EXCEPT ![p] = "wait"]
    /\ UNCHANGED owner

Enter(p) ==
    /\ state[p] = "wait"
    /\ owner = "none"
    /\ state' = [state EXCEPT ![p] = "crit"]
    /\ owner' = p

Exit(p) ==
    /\ state[p] = "crit"
    /\ state' = [state EXCEPT ![p] = "idle"]
    /\ owner' = "none"

Next == \E p \in Procs : Try(p) \/ Enter(p) \/ Exit(p)

Mutex == \A p, q \in Procs : (state[p] = "crit" /\ state[q] = "crit") => p = q
====
"#;

const SYM_CFG: &str = r"
INIT Init
NEXT Next
CONSTANTS
    Procs = {p1, p2, p3}
SYMMETRY Sym
INVARIANT Mutex
";

const NON_SYM_CFG: &str = r"
INIT Init
NEXT Next
CONSTANTS
    Procs = {p1, p2, p3}
INVARIANT Mutex
";

const ACTION_PROP_SPEC: &str = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, y

Init == x = 0 /\ y = 0

StepX == x < 4 /\ x' = x + 1 /\ y' = y
StepY == y < 4 /\ y' = y + 1 /\ x' = x
Reset == x = 4 /\ y = 4 /\ x' = 0 /\ y' = 0

Next == StepX \/ StepY \/ Reset
Spec == Init /\ [][Next]_<<x, y>>

Bounded == x \in 0..4 /\ y \in 0..4
MonotoneOrReset == [][((x' >= x /\ y' >= y) \/ (x' = 0 /\ y' = 0))]_<<x, y>>
====
";

const ACTION_PROP_CFG: &str = r"
SPECIFICATION Spec
INVARIANT Bounded
PROPERTY MonotoneOrReset
";

const FAILING_INV_SPEC: &str = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x

Init == x = 0
Next == x < 5 /\ x' = x + 1
Inv == x < 4
====
";

const FAILING_INV_CFG: &str = r"
INIT Init
NEXT Next
INVARIANT Inv
";

#[test]
fn sequential_multi_check_isolation() {
    let cases = [
        ("sym", SYM_SPEC, SYM_CFG, 0_u8),
        ("non_sym", SYM_SPEC, NON_SYM_CFG, 0_u8),
        ("action_prop", ACTION_PROP_SPEC, ACTION_PROP_CFG, 0_u8),
        ("failing_inv", FAILING_INV_SPEC, FAILING_INV_CFG, 12_u8),
    ];

    let baselines: Vec<CheckSummary> = cases
        .iter()
        .map(|(name, tla, cfg, expected_code)| {
            clear_worker_caches();
            let (summary, out) = run_spec(tla, cfg, ExecutionProfile::Reference, 1, false);
            assert_eq!(summary.code, *expected_code, "{name} baseline:\n{out}");
            summary
        })
        .collect();

    for round in 0..3 {
        for (idx, (name, tla, cfg, expected_code)) in cases.iter().enumerate() {
            for (workers, fp) in [(1, false), (2, false), (2, true)] {
                let (summary, out) = run_spec(tla, cfg, ExecutionProfile::Optimized, workers, fp);
                assert_eq!(
                    summary.code, *expected_code,
                    "round={round} {name} w={workers} fp={fp}:\n{out}"
                );
                if *expected_code == 0 {
                    assert_eq!(
                        summary, baselines[idx],
                        "round={round} {name} w={workers} fp={fp} drifted from baseline:\n{out}"
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BaselineCase {
    name: &'static str,
    tla: &'static str,
    cfg: &'static str,
    expected_code: u8,
    baseline: CheckSummary,
}

#[test]
fn concurrent_multi_check_isolation() {
    let cases: Arc<Vec<BaselineCase>> = Arc::new(
        [
            ("sym", SYM_SPEC, SYM_CFG, 0_u8),
            ("non_sym", SYM_SPEC, NON_SYM_CFG, 0_u8),
            ("action_prop", ACTION_PROP_SPEC, ACTION_PROP_CFG, 0_u8),
            ("failing_inv", FAILING_INV_SPEC, FAILING_INV_CFG, 12_u8),
        ]
        .into_iter()
        .map(|(name, tla, cfg, expected_code)| {
            clear_worker_caches();
            let (baseline, out) = run_spec(tla, cfg, ExecutionProfile::Reference, 1, false);
            assert_eq!(baseline.code, expected_code, "{name} baseline:\n{out}");
            BaselineCase {
                name,
                tla,
                cfg,
                expected_code,
                baseline,
            }
        })
        .collect(),
    );

    let thread_count = 8;
    let barrier = Arc::new(Barrier::new(thread_count));
    let mut handles = Vec::with_capacity(thread_count);

    for tid in 0..thread_count {
        let cases = Arc::clone(&cases);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for iter in 0..3 {
                let case = cases[(tid + iter) % cases.len()];
                let workers = if tid % 2 == 0 { 2 } else { 1 };
                let fp = iter % 2 == 1 && case.expected_code == 0;
                let (summary, out) =
                    run_spec(case.tla, case.cfg, ExecutionProfile::Optimized, workers, fp);
                assert_eq!(
                    summary.code, case.expected_code,
                    "tid={tid} iter={iter} {} w={workers} fp={fp}:\n{out}",
                    case.name
                );
                if case.expected_code == 0 {
                    assert_eq!(
                        summary, case.baseline,
                        "tid={tid} iter={iter} {} w={workers} fp={fp} drifted:\n{out}",
                        case.name
                    );
                }
            }
        }));
    }

    for handle in handles {
        handle.join().expect("worker thread panicked");
    }
}

#[test]
fn exact_key_frame_equality_is_reflexive_for_named_frames() {
    let empty = ExactKey::Frame {
        frame: ValueFrame::new(),
        hash: 0,
    };
    assert_eq!(empty, empty, "empty Named ValueFrame must equal itself");

    let mut f1 = ValueFrame::new();
    f1.insert("x".to_owned(), Value::int(1));
    f1.insert("y".to_owned(), Value::string("ok"));

    let mut f2 = ValueFrame::new();
    f2.insert("y".to_owned(), Value::string("ok"));
    f2.insert("x".to_owned(), Value::int(1));

    let mut f3 = ValueFrame::new();
    f3.insert("x".to_owned(), Value::int(2));
    f3.insert("y".to_owned(), Value::string("ok"));

    let k1 = ExactKey::Frame {
        frame: f1,
        hash: 123,
    };
    let k2 = ExactKey::Frame {
        frame: f2,
        hash: 123,
    };
    let k3 = ExactKey::Frame {
        frame: f3,
        hash: 123,
    };

    assert_eq!(k1, k1, "populated Named ValueFrame must equal itself");
    assert_eq!(k1, k2, "equal Named ValueFrames must compare equal");
    assert_ne!(k1, k3, "distinct Named ValueFrames must not compare equal");

    let hash_of = |key: &ExactKey| {
        let mut h = DefaultHasher::new();
        key.hash(&mut h);
        h.finish()
    };
    assert_eq!(hash_of(&k1), hash_of(&k2));
}
