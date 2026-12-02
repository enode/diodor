//! Integration tests for stabilizer-based symmetric action disjunct pruning
//! and native `u16` packed-row / 256-action `SlotMask` execution paths.

#![cfg(test)]

use std::fs;
use std::num::NonZeroUsize;

use diodor::{CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile};
use tempfile::TempDir;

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

fn run_case(
    tla: &str,
    cfg: &str,
    profile: ExecutionProfile,
    workers: usize,
    fp: bool,
) -> (u8, String) {
    let dir = TempDir::new().expect("tempdir");
    let tla_path = dir.path().join("Spec.tla");
    let cfg_path = dir.path().join("Spec.cfg");
    fs::write(&tla_path, tla).expect("write tla");
    fs::write(&cfg_path, cfg).expect("write cfg");

    let mut options = CheckOptions::new();
    options.workers = NonZeroUsize::new(workers).map(Workers::Count);
    options.fingerprint = fp;
    let req = CheckRequest {
        root: tla_path,
        config: Some(cfg_path),
        options,
    };
    let mut buf = Vec::new();
    let code = check_with_profile(&req, dir.path(), profile, &mut buf).expect("check");
    (code, String::from_utf8_lossy(&buf).into_owned())
}

fn assert_exact_and_fp_parity(name: &str, tla: &str, cfg: &str, expected_code: u8) {
    let (ref_code, ref_out) = run_case(tla, cfg, ExecutionProfile::Reference, 1, false);
    assert_eq!(ref_code, expected_code, "{name}: ref exit code\n{ref_out}");
    let (ref_gen, ref_dist) = parse_counts(&ref_out);

    for (workers, fp) in [(1, false), (4, false), (4, true)] {
        let (opt_code, opt_out) = run_case(tla, cfg, ExecutionProfile::Optimized, workers, fp);
        assert_eq!(
            opt_code, ref_code,
            "{name} (w={workers}, fp={fp}): exit code mismatch\nOPT:\n{opt_out}\nREF:\n{ref_out}"
        );
        let (opt_gen, opt_dist) = parse_counts(&opt_out);
        if expected_code == 0 || !fp {
            assert_eq!(
                opt_dist, ref_dist,
                "{name} (w={workers}, fp={fp}): distinct mismatch\nOPT:\n{opt_out}\nREF:\n{ref_out}"
            );
        }
        if expected_code == 0 {
            assert_eq!(
                opt_gen, ref_gen,
                "{name} (w={workers}, fp={fp}): generated mismatch\nOPT:\n{opt_out}\nREF:\n{ref_out}"
            );
        }
    }
}

#[test]
fn symmetric_actions_preserve_exact_generated_and_distinct_counts() {
    let tla = r#"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANT Server
VARIABLES pc, val

Sym == Permutations(Server)

Init ==
    /\ pc = [s \in Server |-> "idle"]
    /\ val = [s \in Server |-> 0]

Step(i) ==
    /\ val[i] < 2
    /\ val' = [val EXCEPT ![i] = @ + 1]
    /\ pc' = [pc EXCEPT ![i] = IF val[i] = 0 THEN "busy" ELSE "done"]

Transfer(i, j) ==
    /\ i # j
    /\ val[i] > 0
    /\ val[j] < 2
    /\ val' = [val EXCEPT ![i] = @ - 1, ![j] = @ + 1]
    /\ UNCHANGED pc

Next ==
    \/ \E i \in Server : Step(i)
    \/ \E i, j \in Server : Transfer(i, j)

SymInv == \A s \in Server : val[s] <= 2
SymConstraint == \A s \in Server : val[s] <= 2
====
"#;
    let cfg = r"
INIT Init
NEXT Next
CONSTANT Server = {s1, s2, s3, s4}
SYMMETRY Sym
INVARIANT SymInv
CONSTRAINT SymConstraint
CHECK_DEADLOCK FALSE
";
    assert_exact_and_fp_parity("symmetric_actions", tla, cfg, 0);

    let cfg_deadlock = r"
INIT Init
NEXT Next
CONSTANT Server = {s1, s2, s3, s4}
SYMMETRY Sym
INVARIANT SymInv
CONSTRAINT SymConstraint
";
    assert_exact_and_fp_parity("symmetric_actions_deadlock", tla, cfg_deadlock, 11);
}

#[test]
fn non_symmetric_invariant_disables_stabilizer_pruning() {
    // At Init, all servers are identical (Stab(Init) = S_3).
    // Step(s1) reaches val[s1]=1 (satisfies NonSymInv: val[s3] = 0),
    // whereas Step(s3) reaches val[s3]=1 (VIOLATES NonSymInv!).
    // If stabilizer pruning were mistakenly enabled, Step(s3) would be skipped
    // and the violation would be missed!
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANT Server, s3
VARIABLES val

Sym == Permutations(Server)

Init == val = [s \in Server |-> 0]

Step(i) ==
    /\ val[i] < 1
    /\ val' = [val EXCEPT ![i] = 1]

Next == \E i \in Server : Step(i)

NonSymInv == val[s3] = 0
====
";
    let cfg = r"
INIT Init
NEXT Next
CONSTANT
    s1 = s1
    s2 = s2
    s3 = s3
    Server = {s1, s2, s3}
SYMMETRY Sym
INVARIANT NonSymInv
";
    assert_exact_and_fp_parity("non_sym_inv", tla, cfg, 12);
}

#[test]
fn non_symmetric_constraint_disables_stabilizer_pruning() {
    // Non-symmetric constraint allows val[s1] up to 2, but restricts val[s3] <= 0.
    // Stabilizer pruning must be disabled so exact distinct/generated counts match Reference.
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANT Server, s3
VARIABLES val

Sym == Permutations(Server)

Init == val = [s \in Server |-> 0]

Step(i) ==
    /\ val[i] < 2
    /\ val' = [val EXCEPT ![i] = @ + 1]

Next == \E i \in Server : Step(i)

NonSymConstraint == val[s3] = 0
====
";
    let cfg = r"
INIT Init
NEXT Next
CONSTANT
    s1 = s1
    s2 = s2
    s3 = s3
    Server = {s1, s2, s3}
SYMMETRY Sym
CONSTRAINT NonSymConstraint
";
    assert_exact_and_fp_parity("non_sym_constraint", tla, cfg, 0);
}

#[test]
fn non_equivariant_action_body_disables_stabilizer_pruning() {
    // Action body explicitly checks `i = s3`, breaking G-equivariance.
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANT Server, s3
VARIABLES val, flag

Sym == Permutations(Server)

Init ==
    /\ val = [s \in Server |-> 0]
    /\ flag = FALSE

Step(i) ==
    /\ val[i] = 0
    /\ val' = [val EXCEPT ![i] = 1]
    /\ flag' = (flag \/ i = s3)

Next == \E i \in Server : Step(i)

FlagInv == ~flag
====
";
    let cfg = r"
INIT Init
NEXT Next
CONSTANT
    s1 = s1
    s2 = s2
    s3 = s3
    Server = {s1, s2, s3}
SYMMETRY Sym
INVARIANT FlagInv
";
    assert_exact_and_fp_parity("non_equivariant_action", tla, cfg, 12);
}

#[test]
fn packed_u16_rows_and_wide_slot_mask_parity() {
    // Flattened 1D array with >256 distinct values in slot `counter` (widening
    // FramePacker to U16 rows) and 70 top-level actions (exercising the 256-action
    // `[u64; 4]` BitmaskGuardIndex).
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES arr, counter

Init ==
    /\ arr = [i \in 1..2 |-> 0]
    /\ counter = 0

IncCounter(k) ==
    /\ counter = k
    /\ counter' = counter + 1
    /\ UNCHANGED arr

BumpArr(i) ==
    /\ counter = 300
    /\ arr[i] < 2
    /\ arr' = [arr EXCEPT ![i] = @ + 1]
    /\ UNCHANGED counter

Next ==
    \/ \E k \in 0..69 : IncCounter(k)
    \/ (counter >= 70 /\ counter < 300 /\ counter' = counter + 1 /\ UNCHANGED arr)
    \/ \E i \in 1..2 : BumpArr(i)

TypeOK == counter <= 300 /\ arr[1] <= 2 /\ arr[2] <= 2
====
";
    let cfg = r"
INIT Init
NEXT Next
INVARIANT TypeOK
CHECK_DEADLOCK FALSE
";
    assert_exact_and_fp_parity("packed_u16_wide_slot_mask", tla, cfg, 0);
}
