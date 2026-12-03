# Bounded first-predecessor proof

The harness checks the production decision that supplies a newly discovered node's parent ID and one-based depth. One initial state and four independent edges (`0→1`, `0→2`, `1→2`, `1→0`) give 16 three-state graphs with state 2 as the goal. The independent calculation lists the only simple paths to the goal. It expects depth 2 for the direct edge, depth 3 for the two-edge path, and no predecessor for an unreachable goal. The two-edge path cannot replace the direct predecessor when both edges to the goal are committed, and a return to Init supplies no predecessor.

Serial and parallel parent expansion both call `next_event`, which routes candidates to `successor`. After `visit` classifies a candidate, `successor` uses `first_predecessor` to decide whether to append a node and what parent ID and depth to store. The harness supplies the ordered callbacks and their first-visit decisions. Its theorem ends at the metadata decision, before node storage and witness reconstruction. The existing TLA+ checks independently cover scheduler order and minimal witnesses on the fixed coordinator fixture. [Production call site](../../crates/diodor-search/src/bfs.rs#L485) · [Harness](../../crates/diodor-search/src/bfs/kani_proofs.rs) · [Coordinator verification](README.md)

## Reproduce

The runs used Kani 0.68.0, CBMC 6.11.0, CaDiCaL 3.0.0, and Kani's `nightly-2026-08-21-x86_64-unknown-linux-gnu` toolchain (`rustc 1.100.0-nightly (8925ea358 2026-08-20)`). The harness uses unwind bound 3 and keeps the default checks enabled, with value-validity checks explicitly enabled. Run from the repository root.

```sh
export CARGO_TARGET_DIR="$(mktemp -d /dev/shm/diodor-kani.XXXXXXXX)"
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true
timeout --kill-after=5s 240s /usr/bin/time -p cargo kani -p diodor-search --lib \
  --exact --harness bfs::kani_proofs::first_predecessor_matches_bounded_paths \
  --solver cadical -Z valid-value-checks --output-format regular \
  -Z concrete-playback --concrete-playback print
```

For the negative control, temporarily delete the `else if start_to_middle && middle_to_goal` branch from `expected` and rerun the command. The named distance assertion must fail on a graph with only the two-edge route to the goal. Restore that branch before running the proof.

## Reference run results

On the reference run, the control exited 1 in 29.59 seconds. The proof exited 0 in 52.13 seconds. Kani covered the two-edge discovery, competing goal callbacks and the reachable cycle with an unreachable goal. The control counterexample and the passing two-edge cover both used edge bits `(1, 0, 1, 0)` in the order above, giving `0→1→2`.

A direct `search` harness attempt hit `kani-compiler/src/intrinsics.rs:243:17` with `assertion failed: matches!(output.kind(), TyKind :: RigidTy(RigidTy::Int(IntTy::I32)))`. A serial prototype that isolated the worker pool reached `Starting Bounded Model Checking` and timed out at 100 seconds while unwinding search and standard-library calls. A proof attempt including actual `Vec` insertion and `Arc` cloning reached `Checking harness` and timed out at 80 seconds. The retained harness verifies the production metadata decision with the ordinary serial and parallel call sites intact.

<details>
<summary>Verifier output excerpts</summary>

Negative control

```text
SUMMARY:
 ** 1 of 142 failed (2 unreachable)

 ** 2 of 3 cover properties satisfied

Failed Checks: "goal records the shortest discovery"
 File: "crates/tla-search/src/bfs/kani_proofs.rs", line 45, in bfs::kani_proofs::first_predecessor_matches_bounded_paths

VERIFICATION:- FAILED
Verification Time: 7.6436987s
```

Restored proof

```text
Solving with CaDiCaL 3.0.0
53236 variables, 43742 clauses
SAT checker: instance is UNSATISFIABLE
Runtime Solver: 0.0513822s
Runtime decision procedure: 0.0521294s
```

```text
SUMMARY:
 ** 0 of 142 failed (2 unreachable)

 ** 3 of 3 cover properties satisfied


VERIFICATION:- SUCCESSFUL
Verification Time: 9.67284s
```

</details>
