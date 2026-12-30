use std::fs;
use std::num::NonZeroUsize;

use tempfile::TempDir;

use super::plan::{OrigVarMapping, build_plan, infer_candidates, probe_init_states};
use super::rewrite::{RewriteError, rewrite_model};
use super::{downgrade_or_remove_candidate, is_flatten_eligible};
use crate::provider::ConfiguredProvider;
use crate::{CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile};

fn parse_counts(output: &str) -> (Option<usize>, Option<usize>) {
    let mut generated = None;
    let mut dist = None;
    for line in output.lines() {
        if let Some((prefix, rest)) = line.split_once(" states generated, ") {
            generated = prefix
                .split_whitespace()
                .last()
                .and_then(|s| s.parse().ok());
            if let Some((dprefix, _)) = rest.split_once(" distinct states found") {
                dist = dprefix
                    .split_whitespace()
                    .last()
                    .and_then(|s| s.parse().ok());
            }
        }
    }
    (generated, dist)
}

fn run_spec(
    dir: &TempDir,
    tla: &str,
    cfg: &str,
    profile: ExecutionProfile,
    workers: usize,
    fingerprint: bool,
) -> (u8, String) {
    let tla_path = dir.path().join("Spec.tla");
    let cfg_path = dir.path().join("Spec.cfg");
    fs::write(&tla_path, tla).expect("write tla");
    fs::write(&cfg_path, cfg).expect("write cfg");
    let req = CheckRequest {
        root: tla_path,
        config: Some(cfg_path),
        options: CheckOptions {
            workers: NonZeroUsize::new(workers).map(Workers::Count),
            fingerprint,
            ..CheckOptions::default()
        },
    };
    let mut buf = Vec::new();
    let code = check_with_profile(&req, dir.path(), profile, &mut buf).expect("check run");
    (code, String::from_utf8_lossy(&buf).into_owned())
}

fn assert_all_modes_parity(tla: &str, cfg: &str) -> (u8, String) {
    let dir = TempDir::new().expect("tempdir");
    let (ref_code, ref_out) = run_spec(&dir, tla, cfg, ExecutionProfile::Reference, 1, false);
    let (ref_gen, ref_dist) = parse_counts(&ref_out);
    for (workers, fp, label) in [
        (1, false, "serial-exact"),
        (4, false, "parallel-exact"),
        (1, true, "serial-fp"),
        (4, true, "parallel-fp"),
    ] {
        let (opt_code, opt_out) =
            run_spec(&dir, tla, cfg, ExecutionProfile::Optimized, workers, fp);
        let (opt_gen, opt_dist) = parse_counts(&opt_out);
        assert_eq!(
            opt_code, ref_code,
            "{label} exit code mismatch\nOPT:\n{opt_out}\nREF:\n{ref_out}"
        );
        if ref_code == 0 {
            assert_eq!(
                (opt_gen, opt_dist),
                (ref_gen, ref_dist),
                "{label} state count mismatch\nOPT:\n{opt_out}\nREF:\n{ref_out}"
            );
        }
    }
    (ref_code, ref_out)
}

fn inspect_plan_mappings(tla: &str, cfg: &str) -> Vec<(String, String)> {
    let module = diodor_syntax::module::parse_module(tla).expect("parse tla");
    let modules = vec![module];
    let program = diodor_model::Program::check("Spec", &modules).expect("check program");
    let executable = program.lower().expect("lower program");
    let parsed_cfg = diodor_config::parse(cfg).expect("parse cfg");
    let model = executable.bind(&parsed_cfg).expect("bind model");
    let native = diodor_values::Native::utf16();
    let provider = ConfiguredProvider::new(&model, native);
    assert!(is_flatten_eligible(&provider, false, false));
    let init_states = probe_init_states(
        provider.initial.as_ref(),
        provider.model.environment(),
        provider.native,
    )
    .expect("probe init");
    let mut candidates = infer_candidates(&init_states, provider.model.environment(), native);
    while !candidates.is_empty() {
        let Some(plan) = build_plan(provider.model, &candidates) else {
            return Vec::new();
        };
        match rewrite_model(&provider, &plan, None) {
            Ok(_) => {
                let names = provider.model.environment().variable_names();
                return names
                    .iter()
                    .enumerate()
                    .map(|(slot, name)| {
                        let tag = match &plan.orig_to_phys[slot] {
                            OrigVarMapping::Direct { .. } => "direct",
                            OrigVarMapping::Flat1D { .. } => "1d",
                            OrigVarMapping::Flat2D { .. } => "2d",
                        };
                        (name.clone(), tag.to_owned())
                    })
                    .collect();
            }
            Err(RewriteError::DisqualifyVar(slot)) => {
                downgrade_or_remove_candidate(&mut candidates, slot);
            }
            Err(RewriteError::Abort) => return Vec::new(),
        }
    }
    Vec::new()
}

#[test]
fn flatten_1d_parity_and_activation() {
    let tla = r#"
---- MODULE Spec ----
CONSTANT Nodes
VARIABLES st, done

Init ==
  /\ st = [n \in Nodes |-> "idle"]
  /\ done = FALSE

Step(n) ==
  /\ st[n] = "idle"
  /\ st' = [st EXCEPT ![n] = "busy"]
  /\ UNCHANGED done

Finish ==
  /\ \A n \in DOMAIN st : st[n] = "busy"
  /\ st' = [n \in Nodes |-> "done"]
  /\ done' = TRUE

Next == (\E n \in Nodes : Step(n)) \/ Finish

TypeOK ==
  /\ st \in [Nodes -> {"idle", "busy", "done"}]
  /\ done \in BOOLEAN

Consistent ==
  \A a, b \in Nodes : ~(st[a] = "idle" /\ st[b] = "done")
====
"#;
    let cfg = "CONSTANT Nodes = {n1, n2, n3}\nINIT Init\nNEXT Next\nINVARIANTS TypeOK Consistent\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("st".to_owned(), "1d".to_owned())),
        "expected st to flatten 1D, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_1d_interval_function_witness_trace() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES arr

Init == arr = [i \in 1..3 |-> 0]

Inc(i) ==
  /\ arr[i] < 2
  /\ arr' = [arr EXCEPT ![i] = @ + 1]

Next == \E i \in 1..3 : Inc(i)

Safe == arr[1] + arr[2] < 3
====
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("arr".to_owned(), "1d".to_owned())),
        "expected arr to flatten 1D, got {mappings:?}"
    );
    let dir = TempDir::new().expect("tempdir");
    let (ref_code, ref_out) = run_spec(&dir, tla, cfg, ExecutionProfile::Reference, 1, false);
    let (opt_code, opt_out) = run_spec(&dir, tla, cfg, ExecutionProfile::Optimized, 1, false);
    let (fp_code, fp_out) = run_spec(&dir, tla, cfg, ExecutionProfile::Optimized, 4, true);
    assert_ne!(ref_code, 0);
    assert_eq!(opt_code, ref_code);
    assert_eq!(fp_code, ref_code);
    assert!(
        opt_out.contains("arr = <<0, 0, 0>>"),
        "expected IntervalFunction sequence printing in opt witness:\n{opt_out}"
    );
    assert!(
        fp_out.contains("arr = <<0, 0, 0>>"),
        "expected IntervalFunction sequence printing in fp replay witness:\n{fp_out}"
    );
    assert!(
        opt_out.contains("Invariant Safe is violated")
            && ref_out.contains("Invariant Safe is violated"),
        "expected Safe violation\nOPT:\n{opt_out}\nREF:\n{ref_out}"
    );
}

#[test]
fn flatten_2d_with_row_except_and_broadcast() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES mat, step

Init ==
  /\ mat = [p \in Procs |-> [q \in Procs |-> 0]]
  /\ step = 0

Broadcast(p, v) == [q \in Procs |-> IF q = p THEN mat[p][q] ELSE v]

SendAll(p) ==
  /\ step < 2
  /\ mat' = [mat EXCEPT ![p] = Broadcast(p, step + 1)]
  /\ step' = step + 1

Bump(p, q) ==
  /\ mat[p][q] < 2
  /\ mat' = [mat EXCEPT ![p][q] = @ + 1]
  /\ UNCHANGED step

Next == (\E p \in Procs : SendAll(p)) \/ (\E p, q \in Procs : Bump(p, q))

TypeOK ==
  /\ mat \in [Procs -> [Procs -> 0..2]]
  /\ step \in 0..2
====
";
    let cfg =
        "CONSTANT Procs = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("mat".to_owned(), "2d".to_owned())),
        "expected mat to flatten 2D, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_dynamic_read_out_of_domain_error() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES arr, idx

Init ==
  /\ arr = [i \in 1..2 |-> 0]
  /\ idx = 1

Step ==
  /\ idx <= 3
  /\ idx' = idx + 1
  /\ IF arr[idx] = 0 THEN arr' = [arr EXCEPT ![1] = 1] ELSE UNCHANGED arr

Next == Step
====
";
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("arr".to_owned(), "1d".to_owned())),
        "expected arr to flatten 1D, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_ne!(
        code, 0,
        "out-of-domain dynamic read must fail with TLC error"
    );
}

#[test]
fn flatten_dynamic_except_out_of_domain_noop() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES arr, idx

Init ==
  /\ arr = [i \in 1..2 |-> 0]
  /\ idx = 1

Step ==
  /\ idx <= 4
  /\ arr' = [arr EXCEPT ![idx] = 1]
  /\ idx' = idx + 1

Next == Step
TypeOK == arr \in [1..2 -> 0..1]
====
";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("arr".to_owned(), "1d".to_owned())),
        "expected arr to flatten 1D, got {mappings:?}"
    );
    let (code, out) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0, "out-of-domain EXCEPT must be a no-op:\n{out}");
}

#[test]
fn flatten_nested_except_at_and_multi_update() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES arr, recs

Init ==
  /\ arr = [i \in 1..2 |-> 0]
  /\ recs = [i \in 1..2 |-> [a |-> 0, b |-> 0]]

MultiSame ==
  /\ arr[1] < 2
  /\ arr' = [arr EXCEPT ![1] = @ + 1, ![1] = @ + 1]
  /\ UNCHANGED recs

NestedAt(k) ==
  /\ recs[k].a < 2
  /\ recs' = [recs EXCEPT ![k] = [@ EXCEPT !.a = @ + 1, !.b = @ + 2]]
  /\ UNCHANGED arr

Next == MultiSame \/ (\E k \in 1..2 : NestedAt(k))
====
";
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("arr".to_owned(), "1d".to_owned()))
            && mappings.contains(&("recs".to_owned(), "1d".to_owned())),
        "expected both arr and recs to flatten 1D, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_2d_downgrades_to_1d_on_row_read() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES mat

Init == mat = [p \in Procs |-> [q \in Procs |-> 0]]

CopyRow(p, q) ==
  /\ mat[p][q] < 1
  /\ mat' = [mat EXCEPT ![q] = mat[p]]

Bump(p, q) ==
  /\ mat[p][q] < 1
  /\ mat' = [mat EXCEPT ![p][q] = 1]

Next == \E p, q \in Procs : CopyRow(p, q) \/ Bump(p, q)
====
";
    let cfg = "CONSTANT Procs = {p1, p2}\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("mat".to_owned(), "1d".to_owned())),
        "expected mat to downgrade 2D -> 1D on whole-row read, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_disqualifies_whole_var_read_and_unchanged_conflict() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES a, b

Init ==
  /\ a = [i \in 1..2 |-> 0]
  /\ b = [i \in 1..2 |-> 0]

Step ==
  /\ a = b
  /\ a' = [a EXCEPT ![1] = 1]
  /\ b' = [b EXCEPT ![1] = 1]

Next == Step
====
";
    let cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.is_empty(),
        "expected whole-var equality to disqualify both vars, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_state_constraint_parity() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
VARIABLES cnt

Init == cnt = [i \in 1..3 |-> 0]

Inc(i) ==
  /\ cnt[i] < 3
  /\ cnt' = [cnt EXCEPT ![i] = @ + 1]

Next == \E i \in 1..3 : Inc(i)
Bound == cnt[1] + cnt[2] + cnt[3] <= 3
====
";
    let cfg = "INIT Init\nNEXT Next\nCONSTRAINT Bound\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert!(
        mappings.contains(&("cnt".to_owned(), "1d".to_owned())),
        "expected cnt to flatten 1D with state constraint, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

fn inspect_plan_mappings_with_symmetry(tla: &str, cfg: &str) -> Vec<(String, String)> {
    let module = diodor_syntax::module::parse_module(tla).expect("parse tla");
    let modules = vec![module];
    let program = diodor_model::Program::check("Spec", &modules).expect("check program");
    let executable = program.lower().expect("lower program");
    let parsed_cfg = diodor_config::parse(cfg).expect("parse cfg");
    let model = executable.bind(&parsed_cfg).expect("bind model");
    let order = diodor_order::FreshOrder::compute(
        diodor_order::Release::default(),
        &parsed_cfg,
        "Spec",
        |name| (name == "Spec").then_some(tla),
    )
    .expect("order");
    let provider = ConfiguredProvider::from_order(&model, &order);
    let native = provider.native;
    assert!(is_flatten_eligible(&provider, false, false));
    let base_sym = match super::sym_prune::probe_symmetry_group(&provider) {
        super::sym_prune::SymmetryProbe::None => None,
        super::sym_prune::SymmetryProbe::Group(group) => Some(*group),
        super::sym_prune::SymmetryProbe::Fallback => panic!("probe sym fallback"),
    };
    let init_states = probe_init_states(
        provider.initial.as_ref(),
        provider.model.environment(),
        native,
    )
    .expect("probe init");
    let mut candidates = infer_candidates(&init_states, provider.model.environment(), native);
    if let Some(group) = &base_sym {
        super::plan::filter_candidates_for_symmetry(&mut candidates, group);
    }
    super::filter_candidates_for_action_props(&mut candidates, &provider);
    while !candidates.is_empty() {
        let Some(plan) = build_plan(provider.model, &candidates) else {
            return Vec::new();
        };
        if let Some(group) = &base_sym
            && plan.build_flat_symmetry(group, &provider).is_none()
        {
            return Vec::new();
        }
        match rewrite_model(&provider, &plan, None) {
            Ok(_) => {
                let names = provider.model.environment().variable_names();
                return names
                    .iter()
                    .enumerate()
                    .map(|(slot, name)| {
                        let tag = match &plan.orig_to_phys[slot] {
                            OrigVarMapping::Direct { .. } => "direct",
                            OrigVarMapping::Flat1D { .. } => "1d",
                            OrigVarMapping::Flat2D { .. } => "2d",
                        };
                        (name.clone(), tag.to_owned())
                    })
                    .collect();
            }
            Err(RewriteError::DisqualifyVar(slot)) => {
                downgrade_or_remove_candidate(&mut candidates, slot);
            }
            Err(RewriteError::Abort) => return Vec::new(),
        }
    }
    Vec::new()
}

#[test]
fn flatten_1d_symmetry_s4_parity_and_fast_invariants() {
    let tla = r#"
---- MODULE Spec ----
EXTENDS Naturals, Sequences, TLC
CONSTANT Server
VARIABLES term, role, log

Sym == Permutations(Server)

Init ==
  /\ term = [s \in Server |-> 0]
  /\ role = [s \in Server |-> "F"]
  /\ log = [s \in Server |-> <<1>>]

Elect(i) ==
  /\ term' = [s \in Server |-> IF s = i THEN term[i] + 1 ELSE term[s]]
  /\ role' = [s \in Server |-> IF s = i THEN "L" ELSE "F"]
  /\ UNCHANGED log

AppendLog(i) ==
  /\ role[i] = "L"
  /\ log' = [log EXCEPT ![i] = Append(log[i], term[i])]
  /\ UNCHANGED <<term, role>>

Rollback(i) ==
  /\ Len(log[i]) > 1
  /\ LET trimmed == [k \in 1..(Len(log[i]) - 1) |-> log[i][k]]
     IN log' = [log EXCEPT ![i] = trimmed]
  /\ UNCHANGED <<term, role>>

Next == \E i \in Server : Elect(i) \/ AppendLog(i) \/ Rollback(i)

TwoLeaders ==
  \E i, j \in Server :
    /\ i # j
    /\ term[i] = term[j]
    /\ role[i] = "L"
    /\ role[j] = "L"

NoTwoLeaders == ~TwoLeaders
Bound == (\A s \in Server : term[s] <= 2) /\ (\A s \in Server : Len(log[s]) <= 2)
====
"#;
    let cfg = "CONSTANT Server = {s1, s2, s3}\nINIT Init\nNEXT Next\nINVARIANT NoTwoLeaders\nCONSTRAINT Bound\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings_with_symmetry(tla, cfg);
    assert!(
        mappings.contains(&("term".to_owned(), "1d".to_owned()))
            && mappings.contains(&("role".to_owned(), "1d".to_owned()))
            && mappings.contains(&("log".to_owned(), "1d".to_owned())),
        "expected orbit-domain vars to flatten 1D under symmetry, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_symmetry_with_action_property_and_exists_rec_invariant() {
    let tla = r#"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANTS Replicas, Values, none
VARIABLES msgs, decision, maxBal, maxVal

Sym == Permutations(Replicas) \union Permutations(Values)
p2bMsgs == {m \in msgs : m.type = "P2b"}

Init ==
  /\ msgs = {}
  /\ decision = none
  /\ maxBal = [r \in Replicas |-> 0]
  /\ maxVal = [r \in Replicas |-> none]

Vote(r, v) ==
  /\ maxBal[r] < 2
  /\ maxBal' = [maxBal EXCEPT ![r] = @ + 1]
  /\ maxVal' = [maxVal EXCEPT ![r] = v]
  /\ msgs' = msgs \union {[type |-> "P2b", acceptor |-> r, ballot |-> maxBal[r] + 1, value |-> v]}
  /\ UNCHANGED decision

Decide ==
  /\ \E m \in p2bMsgs :
       /\ decision = none \/ decision = m.value
       /\ decision' = m.value
  /\ UNCHANGED <<msgs, maxBal, maxVal>>

Next == (\E r \in Replicas, v \in Values : Vote(r, v)) \/ Decide
Spec == Init /\ [][Next]_<<msgs, decision, maxBal, maxVal>>
Consistency == [][decision = none \/ decision' = decision]_decision
Nontrivial == decision = none \/ \E m \in p2bMsgs : m.value = decision /\ m.ballot \in {1, 2}
====
"#;
    let cfg = "CONSTANTS\n  none = none\n  Replicas = {r1, r2, r3}\n  Values = {v1, v2}\nSPECIFICATION Spec\nINVARIANT Nontrivial\nPROPERTY Consistency\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings_with_symmetry(tla, cfg);
    assert!(
        mappings.contains(&("maxBal".to_owned(), "1d".to_owned()))
            && mappings.contains(&("maxVal".to_owned(), "1d".to_owned()))
            && mappings.contains(&("decision".to_owned(), "direct".to_owned())),
        "expected orbit vars 1D and action-prop var direct, got {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);
}

#[test]
fn flatten_symmetry_excludes_partial_orbit_and_interval_domains_fail_closed() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANTS Nodes, n1, n2
VARIABLES orbitFn, partialFn

Sym == Permutations(Nodes)

Init ==
  /\ orbitFn = [n \in Nodes |-> 0]
  /\ partialFn = [n \in {n1, n2} |-> 0]

Bump(n) ==
  /\ orbitFn[n] < 1
  /\ orbitFn' = [orbitFn EXCEPT ![n] = 1]
  /\ UNCHANGED partialFn

Next == \E n \in Nodes : Bump(n)
====
";
    let cfg = "CONSTANTS\n  n1 = n1\n  n2 = n2\n  Nodes = {n1, n2, n3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings_with_symmetry(tla, cfg);
    assert!(
        mappings.contains(&("orbitFn".to_owned(), "1d".to_owned()))
            && mappings.contains(&("partialFn".to_owned(), "direct".to_owned())),
        "partial-orbit functions must not flatten under symmetry: {mappings:?}"
    );
    let (code, _) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0);

    // IntervalFunction candidates must also be excluded under non-trivial symmetry.
    let native = diodor_values::Native::utf16();
    let (a, b) = (
        diodor_values::Value::model("a"),
        diodor_values::Value::model("b"),
    );
    let swap = diodor_values::Value::function([(a.clone(), b.clone()), (b, a)]).unwrap();
    let group =
        diodor_values::SymmetryGroup::from_value(&diodor_values::Value::set([swap]), native)
            .unwrap();
    let env = diodor_eval::Environment::new(diodor_eval::ValueFrame::new()).with_variables(["arr"]);
    let iv = diodor_values::Value::interval_function(
        1,
        2,
        [diodor_values::Value::int(0), diodor_values::Value::int(0)],
    )
    .unwrap();
    let mut frame = diodor_eval::ValueFrame::new();
    frame.insert("arr".to_owned(), iv);
    let mut cands = infer_candidates(&[frame], &env, native);
    assert_eq!(cands.len(), 1);
    super::plan::filter_candidates_for_symmetry(&mut cands, &group);
    assert!(
        cands.is_empty(),
        "IntervalFunction must be excluded under symmetry"
    );
}

#[test]
fn flatten_symmetry_catches_flat_pair_violation_witness() {
    let tla = r#"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANT Nodes
VARIABLES term, role

Sym == Permutations(Nodes)

Init ==
  /\ term = [n \in Nodes |-> 1]
  /\ role = [n \in Nodes |-> "F"]

Promote(n) ==
  /\ role[n] = "F"
  /\ role' = [role EXCEPT ![n] = "L"]
  /\ UNCHANGED term

Next == \E n \in Nodes : Promote(n)
NoTwoLeaders == ~(\E a, b \in Nodes : a # b /\ term[a] = term[b] /\ role[a] = "L" /\ role[b] = "L")
====
"#;
    let cfg = "CONSTANT Nodes = {n1, n2, n3}\nINIT Init\nNEXT Next\nINVARIANT NoTwoLeaders\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings_with_symmetry(tla, cfg);
    assert!(
        mappings.contains(&("term".to_owned(), "1d".to_owned()))
            && mappings.contains(&("role".to_owned(), "1d".to_owned())),
        "expected orbit vars to flatten 1D: {mappings:?}"
    );
    let (code, out) = assert_all_modes_parity(tla, cfg);
    assert_ne!(code, 0, "expected NoTwoLeaders violation");
    assert!(
        out.contains("Invariant NoTwoLeaders is violated"),
        "got:\n{out}"
    );
}

#[test]
fn packed_direct_constraint_bound_does_not_false_deadlock() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES clock
Init == clock = [p \in Procs |-> 0]
Step(p) == clock' = [clock EXCEPT ![p] = @ + 1]
Next == \E p \in Procs : Step(p)
Bound == \A p \in Procs : clock[p] <= 2
TypeOK == \A p \in Procs : clock[p] \in 0..3
====
";
    let cfg = "CONSTANT Procs = {1, 2}\nINIT Init\nNEXT Next\nCONSTRAINT Bound\nINVARIANT TypeOK\nCHECK_DEADLOCK TRUE\n";
    let (code, out) = assert_all_modes_parity(tla, cfg);
    assert_eq!(
        code, 0,
        "expected no false deadlock at constraint bound:\n{out}"
    );
}

#[test]
fn packed_direct_mixed_decomposed_and_fallback_actions_parity() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES pc, val, msgs

Init ==
  /\ pc = [p \in Procs |-> 0]
  /\ val = [p \in Procs |-> 0]
  /\ msgs = {}

Send(p) ==
  /\ pc[p] = 0
  /\ pc' = [pc EXCEPT ![p] = 1]
  /\ msgs' = msgs \union {p}
  /\ UNCHANGED val

Recv(p) ==
  /\ pc[p] = 1
  /\ \E m \in msgs :
       /\ val' = [val EXCEPT ![p] = m]
       /\ pc' = [pc EXCEPT ![p] = 2]
  /\ UNCHANGED msgs

Next ==
  \/ (\E p \in Procs : Send(p))
  \/ (\E p \in Procs : Recv(p))

TypeOK ==
  /\ \A p \in Procs : pc[p] \in 0..2
  /\ \A p \in Procs : val[p] \in 0..2
====
";
    let cfg =
        "CONSTANT Procs = {1, 2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    let (code, out) = assert_all_modes_parity(tla, cfg);
    assert_eq!(code, 0, "mixed packed-direct parity failed:\n{out}");
}

#[test]
fn flattened_alias_error_trace_matches_reference() {
    let tla = r"
---- MODULE Spec ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES clock

Init == clock = [p \in Procs |-> 0]
Step(p) == clock[p] < 2 /\ clock' = [clock EXCEPT ![p] = @ + 1]
Next == \E p \in Procs : Step(p)
Inv == clock[1] + clock[2] < 3
TraceAlias == [sum |-> clock[1] + clock[2], c1 |-> clock[1], c2 |-> clock[2]]
====
";
    let cfg = "CONSTANT Procs = {1, 2}\nINIT Init\nNEXT Next\nINVARIANT Inv\nALIAS TraceAlias\nCHECK_DEADLOCK FALSE\n";
    let mappings = inspect_plan_mappings(tla, cfg);
    assert_eq!(mappings, vec![("clock".to_owned(), "1d".to_owned())]);

    let dir = TempDir::new().expect("tempdir");
    let (ref_code, ref_out) = run_spec(&dir, tla, cfg, ExecutionProfile::Reference, 1, false);
    assert_eq!(ref_code, 12, "expected invariant violation:\n{ref_out}");
    assert!(ref_out.contains("sum = 3"), "missing ALIAS sum:\n{ref_out}");
    for (workers, fp, label) in [
        (1, false, "serial-exact"),
        (4, false, "parallel-exact"),
        (1, true, "serial-fp"),
        (4, true, "parallel-fp"),
    ] {
        let (opt_code, opt_out) =
            run_spec(&dir, tla, cfg, ExecutionProfile::Optimized, workers, fp);
        assert_eq!(opt_code, 12, "{label} exit mismatch:\n{opt_out}");
        assert!(
            opt_out.contains("sum = 3")
                && (opt_out.contains("c1 = 2") || opt_out.contains("c2 = 2")),
            "{label} missing expected ALIAS trace fields:\n{opt_out}"
        );
    }
}

#[test]
fn sym_prune_rejects_non_equivariant_min_operator_and_choose_inner_domain() {
    // 1. User-defined Min operator that breaks symmetry via a distinguished atom `s1`.
    let tla_min = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANTS Nodes, s1
VARIABLES x

Sym == Permutations(Nodes)
Min(n) == IF n = s1 THEN 2 ELSE 1

Init == x = [n \in Nodes |-> 0]
Step(n) == x[n] = 0 /\ x' = [x EXCEPT ![n] = Min(n)]
Next == \E n \in Nodes : Step(n)
NoTwo == \A n \in Nodes : x[n] < 2
====
";
    let cfg = "CONSTANTS\n  s1 = s1\n  Nodes = {s1, s2, s3}\nINIT Init\nNEXT Next\nINVARIANT NoTwo\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    let (code_min, out_min) = assert_all_modes_parity(tla_min, cfg);
    assert_ne!(
        code_min, 0,
        "non-equivariant user Min must not be pruned:\n{out_min}"
    );
    assert!(
        out_min.contains("Invariant NoTwo is violated"),
        "expected NoTwo violation:\n{out_min}"
    );

    // 2. CHOOSE with equivariant outer domain `{1, 2}` but non-equivariant inner `\A` domain.
    let tla_choose = r"
---- MODULE Spec ----
EXTENDS Naturals, TLC
CONSTANTS Nodes, s1
VARIABLES x

Sym == Permutations(Nodes)
Hidden(n) == IF n = s1 THEN {1, 2} ELSE {1}

Init == x = [n \in Nodes |-> 0]
Step(n) ==
  /\ x[n] = 0
  /\ x' = [x EXCEPT ![n] = CHOOSE v \in {1, 2} : \A y \in Hidden(n) : v >= y]
Next == \E n \in Nodes : Step(n)
NoTwo == \A n \in Nodes : x[n] < 2
====
";
    let (code_ch, out_ch) = assert_all_modes_parity(tla_choose, cfg);
    assert_ne!(
        code_ch, 0,
        "CHOOSE with non-equivariant inner domain must not be pruned:\n{out_ch}"
    );
    assert!(
        out_ch.contains("Invariant NoTwo is violated"),
        "expected NoTwo violation:\n{out_ch}"
    );
}

const CALL_ARGS_CFG: &str = "INIT Init\nNEXT Next\nINVARIANT Sound\nCHECK_DEADLOCK FALSE\n";

fn call_args_guard_spec(operators: &str, guard: &str, sound: &str) -> String {
    format!(
        r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLES up, path, hit
Node == {{1, 2}}
{operators}
Init ==
  /\ up \in [Node -> BOOLEAN]
  /\ path \in [Node -> [Node -> BOOLEAN]]
  /\ hit = FALSE
One == IF up[1] THEN 1 ELSE 1
Two == IF up[1] THEN 2 ELSE 2
Next ==
  /\ {guard}
  /\ hit' = TRUE
  /\ UNCHANGED <<up, path>>
Sound == hit => {sound}
===="
    )
}

/// Arguments bind simultaneously: a call may pass its caller's parameters on
/// under the same names in another order.
#[test]
fn flatten_binds_call_arguments_simultaneously() {
    let cases = [
        (
            "Sees(a, b) == up[a] /\\ path[a][b]\nBoth(a, b) == Sees(a, b) /\\ Sees(b, a)",
            "Both(One, Two)",
            "path[1][2] /\\ path[2][1]",
        ),
        (
            "Sees(a, b, c) == up[c] /\\ path[a][b]\nTurn(a, b, c) == Sees(b, c, a)",
            "Turn(One, One, Two)",
            "up[1] /\\ path[1][2]",
        ),
        (
            "Sees(a, b) == up[a] /\\ path[a][b]\nFirst(a) == Sees(1, a)",
            "First(Two)",
            "path[1][2]",
        ),
        (
            "Sees(a, b) == up[a] /\\ path[a][b]\nBoth(a, b) == Sees(b, IF up[1] THEN a ELSE a)",
            "Both(One, Two)",
            "path[2][1]",
        ),
    ];
    for (operators, guard, sound) in cases {
        let tla = call_args_guard_spec(operators, guard, sound);
        assert!(
            inspect_plan_mappings(&tla, CALL_ARGS_CFG)
                .iter()
                .any(|(name, tag)| name == "path" && tag == "2d"),
            "{operators}: path must stay flattened"
        );
        let (code, out) = assert_all_modes_parity(&tla, CALL_ARGS_CFG);
        assert_eq!(code, 0, "{operators}\n{out}");
    }
}

#[test]
fn flatten_binds_row_operator_arguments_simultaneously() {
    for (operators, call) in [
        (
            "Row(x, y) == [j \\in Node |-> IF j = 1 THEN x ELSE y]\nSwap(x, y) == Row(y, x)",
            "Row(y, x)",
        ),
        (
            "Row(x, y) == [j \\in Node |-> IF j = 1 THEN x ELSE y]",
            "Row(0, x)",
        ),
        (
            "Row(x, y) == [j \\in Node |-> IF \\E q \\in Node : q = x + j THEN y ELSE 0]",
            "Row(y, x)",
        ),
    ] {
        let tla = format!(
            r"---- MODULE Spec ----
EXTENDS Naturals
VARIABLES m, n
Node == {{1, 2}}
{operators}
Init == m = [i \in Node |-> [j \in Node |-> 0]] /\ n = 0
Set(i, x, y) == m' = [m EXCEPT ![i] = {call}] /\ n' = (n + 1) % 3
Next == \E i \in Node : Set(i, n, (n + 1) % 3)
Sound == TRUE
===="
        );
        assert!(
            inspect_plan_mappings(&tla, CALL_ARGS_CFG)
                .iter()
                .any(|(name, tag)| name == "m" && tag == "2d"),
            "{call}: m must stay flattened"
        );
        let (code, out) = assert_all_modes_parity(&tla, CALL_ARGS_CFG);
        assert_eq!(code, 0, "{call}\n{out}");
    }
}
