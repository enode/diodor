//! Self-differential parity harness: runs deterministic seeded TLA+ specs
//! through both `ExecutionProfile::Optimized` (parallel, compiled next, packed
//! rows, invariant/view plans, pure action-property short-circuits, edgeless &
//! periodic liveness) and `ExecutionProfile::Reference` (serial, unoptimized
//! reference interpreter) and asserts identical exit codes and distinct state
//! counts.

#![cfg(test)]

use std::fs;
use std::num::NonZeroUsize;

use diodor::{CheckOptions, CheckRequest, ExecutionProfile, Workers, check_with_profile};
use tempfile::TempDir;

/// Minimal deterministic xorshift64 PRNG so the suite is 100% reproducible.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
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
}

struct GeneratedSpec {
    name: String,
    tla: String,
    cfg: String,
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

fn assert_parity(spec: &GeneratedSpec) {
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
    let ref_dist = (ref_code == 0).then(|| parse_distinct(&ref_out));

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
            "EXIT CODE MISMATCH in {} (workers={workers}, fp128={fingerprint}):\n--- TLA ---\n{}\n--- CFG ---\n{}\n--- OPT (code={opt_code}) ---\n{opt_out}\n--- REF (code={ref_code}) ---\n{ref_out}",
            spec.name, spec.tla, spec.cfg
        );

        if let Some(expected_dist) = ref_dist {
            let opt_dist = parse_distinct(&opt_out);
            assert_eq!(
                opt_dist, expected_dist,
                "DISTINCT STATE COUNT MISMATCH in {} (workers={workers}, fp128={fingerprint}):\n--- TLA ---\n{}\n--- CFG ---\n{}\n--- OPT ---\n{opt_out}\n--- REF ---\n{ref_out}",
                spec.name, spec.tla, spec.cfg
            );
            assert!(
                opt_dist.is_some(),
                "missing distinct count in {} (workers={workers}, fp128={fingerprint}):\n{opt_out}",
                spec.name
            );
        }
    }
}

fn gen_record_except_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let bound = rng.range(2, 5);
    let violate = rng.coin();
    let inv_bound = if violate { bound - 1 } else { bound + 2 };
    let large_record = rng.coin();
    let tla = if large_record {
        // Exercises >8-field records + EXCEPT with `@` + nested function update.
        format!(
            r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES r, f
Keys == 1..2
Init ==
  /\ r = [f0 |-> 0, f1 |-> 1, f2 |-> 0, f3 |-> 1, f4 |-> 0, f5 |-> 1, f6 |-> 0, f7 |-> 1, f8 |-> 0, f9 |-> 0]
  /\ f = [k \in Keys |-> 0]
StepA ==
  /\ r.f0 < {bound}
  /\ r' = [r EXCEPT !.f0 = @ + 1, !.f9 = @ + 1]
  /\ f' = [f EXCEPT ![1] = (@ + 1) % {bound}]
StepB ==
  /\ r.f9 > 0
  /\ r' = [r EXCEPT !.f9 = @ - 1, !.f2 = (@ + 1) % 2]
  /\ UNCHANGED f
Next == StepA \/ StepB \/ (UNCHANGED <<r, f>>)
Inv == /\ r.f0 <= {inv_bound}
       /\ r.f9 \in 0..{bound}
       /\ f \in [Keys -> 0..{bound}]
====
"
        )
    } else {
        format!(
            r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES r, m
Init ==
  /\ r = [a |-> 0, b |-> [x |-> 0, y |-> 1]]
  /\ m = [k \in {{1, 2}} |-> [v |-> 0]]
IncA ==
  /\ r.a < {bound}
  /\ r' = [r EXCEPT !.a = @ + 1, !.b.x = (@ + 1) % {bound}]
  /\ m' = [m EXCEPT ![1].v = @ + 1]
Reset ==
  /\ r.a > 0
  /\ r' = [r EXCEPT !.a = 0]
  /\ UNCHANGED m
Next == IncA \/ Reset \/ UNCHANGED <<r, m>>
Inv == r.a <= {inv_bound} /\ m[1].v <= {bound}
====
"
        )
    };
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("record_except_{id}"),
        tla,
        cfg,
    }
}

fn gen_choose_subset_exists_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let n = rng.range(2, 5);
    let use_bijection = rng.coin();
    let tla = if use_bijection {
        format!(
            r"---- MODULE Spec ----
EXTENDS Integers, FiniteSets, Sequences
VARIABLES s, q
Dom == 1..{n}
OrderOf(S) ==
  IF S = {{}} THEN <<>>
  ELSE CHOOSE seq \in [1..Cardinality(S) -> S] :
         Len(seq) = Cardinality(S) /\ {{seq[i] : i \in 1..Len(seq)}} = S
MaxOf(S) == CHOOSE m \in S : \A x \in S : x <= m
Init == /\ s = {{1}} /\ q = <<1>>
Add ==
  \E sub \in SUBSET Dom :
    /\ Cardinality(s) < {n}
    /\ sub /= {{}}
    /\ s' = s \cup sub
    /\ q' = OrderOf(s')
Drop ==
  /\ Cardinality(s) > 1
  /\ LET m == MaxOf(s) IN /\ s' = s \ {{m}} /\ q' = OrderOf(s')
Next == Add \/ Drop \/ UNCHANGED <<s, q>>
Inv == /\ s \subseteq Dom
       /\ Len(q) = Cardinality(s)
       /\ (s /= {{}} => MaxOf(s) \in Dom)
====
"
        )
    } else {
        format!(
            r"---- MODULE Spec ----
EXTENDS Integers, FiniteSets
VARIABLES bag, best
Dom == 1..{n}
MaxVal(S) == CHOOSE m \in S : \A x \in S : m >= x
Init == /\ bag = {{[at |-> 1, tag |-> 0]}} /\ best = 1
Step ==
  \E sub \in SUBSET Dom, tag \in {{0, 1}} :
    /\ sub /= {{}}
    /\ LET recs == {{[at |-> d, tag |-> tag] : d \in sub}}
       IN /\ bag' = recs
          /\ best' = MaxVal({{e.at : e \in recs}})
Next == Step \/ UNCHANGED <<bag, best>>
Inv == best \in Dom /\ best = MaxVal({{e.at : e \in bag}})
====
"
        )
    };
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("choose_subset_exists_{id}"),
        tla,
        cfg,
    }
}

fn gen_if_case_let_fnhead_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let lim = rng.range(3, 6);
    let violate = rng.coin();
    let inv_lim = if violate { lim - 1 } else { lim };
    let tla = format!(
        r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, y
Fact[n \in 0..4] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
PairScore[a, b \in 0..{lim}] == CASE a = b -> 0 [] a < b -> b - a [] OTHER -> a - b
StateFn[k \in 1..2] == x + k
Init == /\ x = 0 /\ y = 0
Next ==
  LET d == PairScore[x, y]
  IN CASE x < {lim} -> /\ x' = x + 1 /\ y' = (y + d + 1) % {lim}
       [] y < {lim} -> /\ x' = x /\ y' = y + 1
       [] OTHER -> UNCHANGED <<x, y>>
Inv == /\ x <= {inv_lim}
       /\ Fact[4] = 24
       /\ StateFn[1] = x + 1
====
"
    );
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("if_case_let_fnhead_{id}"),
        tla,
        cfg,
    }
}

fn gen_symmetry_view_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let use_sym = rng.coin();
    let use_view = rng.coin() || !use_sym;
    let bound = rng.range(2, 4);
    let tla = format!(
        r"---- MODULE Spec ----
EXTENDS Integers, FiniteSets, TLC
CONSTANT Nodes
VARIABLES owner, epoch, log
Sym == Permutations(Nodes)
ViewExpr == <<owner, epoch>>
Init ==
  /\ owner \in Nodes
  /\ epoch = 0
  /\ log = [n \in Nodes |-> 0]
Switch ==
  \E n \in Nodes :
    /\ epoch < {bound}
    /\ owner' = n
    /\ epoch' = epoch + 1
    /\ log' = [log EXCEPT ![n] = @ + 1]
Next == Switch \/ UNCHANGED <<owner, epoch, log>>
Inv == epoch <= {bound} /\ owner \in Nodes
====
"
    );
    let mut cfg =
        String::from("CONSTANT Nodes = {n1, n2, n3}\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if use_sym {
        cfg.push_str("SYMMETRY Sym\n");
    }
    if use_view {
        cfg.push_str("VIEW ViewExpr\n");
    }
    GeneratedSpec {
        name: format!("symmetry_view_{id}"),
        tla,
        cfg,
    }
}

fn gen_action_property_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let violate = rng.coin();
    let bound = rng.range(2, 5);
    let mono_rhs = if violate { "x' > x" } else { "x' >= x" };
    let tla = format!(
        r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 0
IncX == /\ x < {bound} /\ x' = x + 1 /\ UNCHANGED y
FlipY == /\ y' = 1 - y /\ UNCHANGED x
ResetX == /\ x = {bound} /\ x' = 0 /\ UNCHANGED y
Next == IncX \/ FlipY \/ {} \/ UNCHANGED <<x, y>>
Spec == Init /\ [][Next]_<<x, y>>
Mono == [][{mono_rhs}]_x
====
",
        if violate {
            "ResetX"
        } else {
            "UNCHANGED <<x, y>>"
        }
    );
    let cfg = "SPECIFICATION Spec\nPROPERTY Mono\n".to_owned();
    GeneratedSpec {
        name: format!("action_property_{id}"),
        tla,
        cfg,
    }
}

fn gen_liveness_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let strong = rng.coin();
    let violate = rng.coin();
    let bound = rng.range(2, 5);
    let fair = if violate {
        String::new()
    } else if strong {
        "/\\ SF_<<x, y>>(Step)".to_owned()
    } else {
        "/\\ WF_<<x, y>>(Step)".to_owned()
    };
    let tla = format!(
        r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 0
Step == /\ x < {bound} /\ x' = x + 1 /\ y' = (y + 1) % 2
Loop == /\ x = {bound} /\ x' = 0 /\ UNCHANGED y
Stutter == UNCHANGED <<x, y>>
Next == Step \/ Loop \/ Stutter
Spec == Init /\ [][Next]_<<x, y>> {fair}
ReachesTop == (x = 0) ~> (x = {bound})
AlwaysVisits == []<>(x = {bound})
Prop == ReachesTop /\ AlwaysVisits
====
"
    );
    let cfg = "SPECIFICATION Spec\nPROPERTY Prop\n".to_owned();
    GeneratedSpec {
        name: format!("liveness_{id}"),
        tla,
        cfg,
    }
}

fn gen_u8_to_u16_widening_spec(id: usize) -> GeneratedSpec {
    // 280 distinct values for `x` forces PackedRows::U8 -> PackedRows::U16 widening
    // and exercises WorkerDictCache cardinality cap (> 256).
    let tla = r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, tag
Init == x = 0 /\ tag = [a |-> 0, b |-> 1]
Next ==
  /\ x < 280
  /\ x' = x + 1
  /\ tag' = [tag EXCEPT !.a = (x + 1) % 3, !.b = (x + 2) % 3]
Inv == x <= 280 /\ tag.a \in 0..2 /\ tag.b \in 0..2
====
"
    .to_owned();
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("u8_u16_widening_{id}"),
        tla,
        cfg,
    }
}

fn gen_error_guard_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let div_zero = rng.coin();
    let tla = if div_zero {
        r"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 2
Next == /\ x > 0 /\ x' = x - 1
Inv == (10 \div x) >= 0
====
"
        .to_owned()
    } else {
        r"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
F == [i \in 1..2 |-> i]
Init == x = 1
Next == /\ x < 3 /\ x' = x + 1
Inv == F[x] > 0
====
"
        .to_owned()
    };
    let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("error_guard_{id}"),
        tla,
        cfg,
    }
}

fn gen_constraint_fallback_spec(rng: &mut Rng, id: usize) -> GeneratedSpec {
    let limit = rng.range(2, 4);
    let inv_fail = rng.coin();
    let inv_limit = if inv_fail { limit - 1 } else { limit + 2 };
    let tla = format!(
        r#"---- MODULE Spec ----
EXTENDS Integers, Sequences
VARIABLES x, y, rec

Init == x = 0 /\ y = 0 /\ rec = [k \in 0..1 |-> [v |-> 0, tag |-> "a"]]

StepX ==
    /\ x <= {limit}
    /\ x' = x + 1
    /\ y' = y
    /\ rec' = [rec EXCEPT ![x % 2] = [v |-> x + 1, tag |-> "b"]]

StepY ==
    /\ y <= {limit}
    /\ x' = x
    /\ y' = y + 1
    /\ rec' = [k \in 0..1 |-> [v |-> y + k, tag |-> IF k = 0 THEN "a" ELSE "b"]]

Swap ==
    /\ x + y > 0
    /\ \E d \in {{0, 1}} :
        /\ x' = (y + d) % {limit}
        /\ y' = x
        /\ UNCHANGED rec

Next == StepX \/ StepY \/ Swap
Bound == x <= {limit} /\ y <= {limit}
Inv == x <= {inv_limit} /\ y <= {limit}
====
"#
    );
    let cfg = "INIT Init\nNEXT Next\nCONSTRAINT Bound\nINVARIANT Inv\n".to_owned();
    GeneratedSpec {
        name: format!("constraint_fallback_{id}"),
        tla,
        cfg,
    }
}

#[test]
fn fast_path_matches_reference_interpreter_across_seeded_corpus() {
    let mut rng = Rng::new(0x5EED_CAFE_2026_1126);
    let mut specs = Vec::with_capacity(190);

    for i in 0..35 {
        specs.push(gen_record_except_spec(&mut rng, i));
    }
    for i in 0..30 {
        specs.push(gen_choose_subset_exists_spec(&mut rng, i));
    }
    for i in 0..30 {
        specs.push(gen_if_case_let_fnhead_spec(&mut rng, i));
    }
    for i in 0..25 {
        specs.push(gen_symmetry_view_spec(&mut rng, i));
    }
    for i in 0..25 {
        specs.push(gen_action_property_spec(&mut rng, i));
    }
    for i in 0..25 {
        specs.push(gen_liveness_spec(&mut rng, i));
    }
    for i in 0..6 {
        specs.push(gen_error_guard_spec(&mut rng, i));
    }
    for i in 0..4 {
        specs.push(gen_u8_to_u16_widening_spec(i));
    }
    for i in 0..10 {
        specs.push(gen_constraint_fallback_spec(&mut rng, i));
    }

    assert_eq!(specs.len(), 190);
    for spec in &specs {
        assert_parity(spec);
    }
}

#[test]
fn serial_packed_direct_fallback_preserves_parent_hash_parity() {
    // Alternates between packed-direct states (plain parent decode for invariant
    // checking) and fallback states (hashed parent decode via `next_fast`),
    // catching any desync between `parent_row` and `parent_slot_hashes`.
    let spec = GeneratedSpec {
        name: "serial_packed_direct_parent_hash_desync".to_owned(),
        tla: r#"---- MODULE Spec ----
EXTENDS Integers, Sequences
CONSTANT NULL
VARIABLES a, b, c, buf

Init ==
    /\ a = 0
    /\ b = 0
    /\ c = 0
    /\ buf = [i \in 0..1 |-> [slot |-> 0, tag |-> "init"]]

StepA ==
    /\ a < 2
    /\ a' = a + 1
    /\ b' = b
    /\ c' = c
    /\ buf' = [buf EXCEPT ![a % 2] = [slot |-> a + 1, tag |-> "a"]]

StepB ==
    /\ b < 2
    /\ a' = a
    /\ b' = b + 1
    /\ c' = c
    /\ buf' = [buf EXCEPT ![b % 2] = [slot |-> b + 1, tag |-> "b"]]

ResetC ==
    /\ a + b > 0
    /\ c < 2
    /\ \E k \in {0, 1} :
        /\ a' = k
        /\ b' = 1 - k
        /\ c' = c + 1
        /\ buf' = [i \in 0..1 |-> [slot |-> c + i, tag |-> IF i = k THEN "a" ELSE "b"]]

Next == StepA \/ StepB \/ ResetC

StateConstraint == a <= 2 /\ b <= 2 /\ c <= 2

TypeOk ==
    /\ a \in (Int \union {NULL})
    /\ b \in UNION {0..9, {NULL}}
    /\ c \in 0..2
    /\ buf \in [0..1 -> [slot : 0..4, tag : {"init", "a", "b"}]]
====
"#
        .to_owned(),
        cfg: "CONSTANTS NULL = NULL\nINIT Init\nNEXT Next\nCONSTRAINT StateConstraint\nINVARIANT TypeOk\n".to_owned(),
    };
    assert_parity(&spec);
}

#[test]
fn user_defined_builtin_named_op_reads_state_var_parity() {
    // User-defined operators named `Range`/`Min` that read state variable `y`
    // must contribute `y` to `read_mask` so packed-direct caches do not ignore `y`.
    let spec = GeneratedSpec {
        name: "user_defined_range_min_reads_state_var".to_owned(),
        tla: r"---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, y, z

Range(k) == y + k
Min(a, b) == IF a + y < b THEN a ELSE b

Init == x = 0 /\ y = 0 /\ z = 0

StepY ==
    /\ y < 3
    /\ y' = y + 1
    /\ UNCHANGED <<x, z>>

StepX ==
    /\ x < 2
    /\ Range(x) >= 2
    /\ x' = x + 1
    /\ z' = Min(x, 3)
    /\ UNCHANGED y

Next == StepY \/ StepX \/ (x = 2 /\ y = 3 /\ UNCHANGED <<x, y, z>>)
Inv == z <= 2
====
"
        .to_owned(),
        cfg: "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned(),
    };
    assert_parity(&spec);
}

#[test]
fn flattened_global_worklist_aborts_on_recursive_function_parity() {
    // A flattenable record variable alongside a global recursive function
    // (`Target::Function`) must fail closed out of flattening rather than
    // silently dropping the global from the rewritten environment.
    let spec = GeneratedSpec {
        name: "flatten_recursive_function_global".to_owned(),
        tla: r"---- MODULE Spec ----
EXTENDS Integers
VARIABLE r

Fib[n \in 0..4] == IF n <= 1 THEN n ELSE Fib[n - 1] + Fib[n - 2]

Init == r = [a |-> 0, b |-> 0]

Next ==
    /\ r.a < 4
    /\ r' = [r EXCEPT !.a = r.a + 1, !.b = Fib[r.a + 1]]

Inv == r.b <= 3
====
"
        .to_owned(),
        cfg: "INIT Init\nNEXT Next\nINVARIANT Inv\n".to_owned(),
    };
    assert_parity(&spec);
}

#[test]
fn user_defined_range_breaks_symmetry_parity() {
    // User-defined `Range(p)` distinguishes model value `m1` from `m2`, so
    // `sym_prune` must not treat `Range` as an equivariant built-in by name.
    let spec = GeneratedSpec {
        name: "user_defined_range_breaks_symmetry".to_owned(),
        tla: r"---- MODULE Spec ----
EXTENDS Integers, TLC
CONSTANTS m1, m2
VARIABLES chosen, score

Procs == {m1, m2}
Sym == Permutations(Procs)
Range(p) == IF p = m1 THEN 1 ELSE 0

Init == chosen = m2 /\ score = 0

Pick ==
    /\ \E p \in Procs :
        /\ chosen' = p
        /\ score' = Range(p)

Next == Pick
Inv == score <= 1
====
"
        .to_owned(),
        cfg: "CONSTANTS m1 = m1 m2 = m2\nSYMMETRY Sym\nINIT Init\nNEXT Next\nINVARIANT Inv\n"
            .to_owned(),
    };
    assert_parity(&spec);
}

/// A grow-only set of vote records under a symmetry group of order 12, large
/// enough for the canonical-fingerprint visited table on one worker as well as
/// on several, with a separately compiled action per validator and block.
fn symmetric_vote_spec(name: &str, invariant: &str, extra_cfg: &str) -> GeneratedSpec {
    GeneratedSpec {
        name: name.to_owned(),
        tla: format!(
            r#"---- MODULE Spec ----
EXTENDS Naturals, FiniteSets, TLC
CONSTANTS Voters, Blocks
VARIABLES msgs, voted
Votes(k, b) == {{m.from : m \in {{x \in msgs : x.kind = k /\ x.block = b}}}}
Init == msgs = {{}} /\ voted = [v \in Voters |-> "none"]
Vote(v, b) == /\ voted[v] = "none"
              /\ voted' = [voted EXCEPT ![v] = "first"]
              /\ msgs' = msgs \cup {{[kind |-> "first", from |-> v, block |-> b]}}
Confirm(v, b) == /\ voted[v] = "first"
                 /\ Cardinality(Votes("first", b)) >= 2
                 /\ voted' = [voted EXCEPT ![v] = "second"]
                 /\ msgs' = msgs \cup {{[kind |-> "second", from |-> v, block |-> b]}}
Next == \E v \in Voters, b \in Blocks : Vote(v, b) \/ Confirm(v, b)
Symmetry == Permutations(Voters) \cup Permutations(Blocks)
Small == Cardinality(msgs) < 4
Inv == {invariant}
====
"#
        ),
        cfg: format!(
            "INIT Init\nNEXT Next\nINVARIANT Inv\nSYMMETRY Symmetry\nCONSTANTS\nVoters = {{v1, v2, v3}}\nBlocks = {{b1, b2}}\n{extra_cfg}\n"
        ),
    }
}

#[test]
fn symmetric_vote_sets_match_reference_on_one_and_many_workers() {
    let holds = "Cardinality(msgs) <= 6";
    let no_deadlock = "CHECK_DEADLOCK FALSE";
    for (name, invariant, extra) in [
        ("votes_hold", holds, no_deadlock),
        ("votes_deadlock", holds, ""),
        (
            "votes_constrained",
            holds,
            "CONSTRAINT Small\nCHECK_DEADLOCK FALSE",
        ),
        (
            "votes_violated",
            r#"\A b \in Blocks : Cardinality(Votes("second", b)) < 2"#,
            no_deadlock,
        ),
        (
            "votes_eval_error",
            r#"Cardinality(Votes("second", CHOOSE b \in Blocks : TRUE)) < 2 \/ msgs = 1"#,
            no_deadlock,
        ),
    ] {
        assert_parity(&symmetric_vote_spec(name, invariant, extra));
    }
}

/// Every place that consults the native-symbol check, with the definition of
/// one symbol filled in: invariants, an action property and a view.
fn user_symbol_spec(name: &str, extends: &str, definition: &str, use_it: &str) -> GeneratedSpec {
    GeneratedSpec {
        name: name.to_owned(),
        tla: format!(
            r"---- MODULE Spec ----
EXTENDS {extends}
VARIABLES x, y, seen
vars == <<x, y, seen>>
{definition}
Vals == {{0, 1, 2, 3}}
Succ(n) == CHOOSE m \in Vals : <<n, m>> \in {{<<0, 1>>, <<1, 2>>, <<2, 3>>, <<3, 0>>}}
Init == x = 0 /\ y = 0 /\ seen = {{0}}
StepX == x' = Succ(x) /\ seen' = seen \cup {{x'}} /\ UNCHANGED y
StepY == y' = Succ(y) /\ UNCHANGED <<x, seen>>
Next == StepX \/ StepY
Spec == Init /\ [][Next]_vars
Inv == {use_it}
Grows == [][(seen \subseteq seen') /\ (x' # x => {use_it})]_vars
View == <<x, y, seen, {use_it}>>
====
"
        ),
        cfg: "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Grows\nVIEW View\n".to_owned(),
    }
}

#[test]
fn user_defined_symbols_match_reference() {
    for (name, extends, definition, use_it) in [
        (
            "own_symbol_holds",
            "FiniteSets",
            r"a \preceq b == a = b \/ a # b",
            r"\A i \in seen : i \preceq y",
        ),
        (
            "own_symbol_violated",
            "FiniteSets",
            r"a \preceq b == a = b \/ a = 0 \/ b # 2",
            r"\A i \in seen : i \preceq y",
        ),
        (
            "own_symbol_reads_state",
            "FiniteSets",
            r"a \preceq b == a = b \/ a \in seen \/ y # 2",
            r"3 \preceq x",
        ),
        (
            "own_plus",
            "FiniteSets",
            r"a + b == IF a = 3 THEN b ELSE a",
            r"\A i \in seen : (i + y) \in Vals",
        ),
        (
            "own_plus_violated",
            "FiniteSets",
            r"a + b == IF a = 3 THEN 9 ELSE a",
            r"\A i \in seen : (i + y) \in Vals",
        ),
        (
            "own_less_reads_state",
            "FiniteSets",
            r"a < b == a = b \/ x # 3 \/ y # 1",
            r"\A i \in seen : i < 3",
        ),
        (
            "own_range",
            "FiniteSets",
            r"a .. b == {a, b, x}",
            r"x \in (0 .. y)",
        ),
        (
            "own_symbol_beside_integers",
            "Integers, FiniteSets",
            r"a (+) b == (a + b) % 4",
            r"\A i \in seen : (i (+) y) \in 0 .. 3",
        ),
    ] {
        assert_parity(&user_symbol_spec(name, extends, definition, use_it));
    }
}

#[test]
fn user_defined_symbols_apply_to_flattened_function_elements() {
    for symbol in [r"\preceq", "<", "++"] {
        assert_parity(&GeneratedSpec {
            name: format!("flattened_element_{symbol}"),
            tla: format!(
                r"---- MODULE Spec ----
VARIABLES f, r
a {symbol} b == a = b \/ r.n = 2
Init == f = [i \in {{0, 1}} |-> 0] /\ r = [n |-> 0]
Flip == \E i \in {{0, 1}} : f[i] {symbol} 0 /\ f' = [f EXCEPT ![i] = 1] /\ UNCHANGED r
Bump == r' = [r EXCEPT !.n = IF f[0] {symbol} 0 THEN 1 ELSE 2] /\ UNCHANGED f
Next == Flip \/ Bump
Inv == f[0] {symbol} 0 \/ r.n {symbol} 1 \/ f[1] # 1
====
"
            ),
            cfg: "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n".to_owned(),
        });
    }
}
