# Architecture & Compatibility Design

`diodor` is a standalone, explicit-state TLA+ model checker and module inspector written in safe Rust (`#![forbid(unsafe_code)]`). It parses TLA+ modules and TLC configuration files directly, checks finite models with zero runtime dependency on Java, and produces concrete counterexamples when a configured property fails.

## Design goals

1. **TLC v1.8.0 semantic parity:** Match TLC's parsing, SANY level checking, value semantics, checked 32-bit arithmetic, evaluation order, constraint/invariant/action-property pipeline, exit codes, and counterexample traces. Verified continuously against pinned official `tla2tools.jar` (`v1.8.0`) via `scripts/tlc_1_8_differential.py`.
2. **Exact state identity by default:** Store canonical state keys and verify full structural equality on visited-state lookup (0% hash-collision risk), with an explicit opt-in `--fingerprint` (`u128`) mode for very large safety state spaces.
3. **Deterministic parallel BFS:** Produce repeatable results across worker counts by committing parallel worker output in deterministic discovery and logical callback order.
4. **Safe, layered Rust workspace:** Enforce `#![forbid(unsafe_code)]`, strict Clippy/rustdoc gates, and an acyclic crate dependency DAG.

## Workspace architecture

| Crate | Role | Internal dependencies |
| --- | --- | --- |
| `diodor-syntax` | Handwritten, span-preserving TLA+ lexer, precedence-interval expression parser, and multi-module file reader (`---- MODULE ... ====`). | — |
| `diodor-config` | Standard-library-only parser for TLC `.cfg` files (`SPECIFICATION`, `INIT`/`NEXT`, `INVARIANTS`, `PROPERTIES`, `CONSTANTS`, `SYMMETRY`, `VIEW`, `ALIAS`, `POSTCONDITION`, etc.). | — |
| `diodor-values` | Immutable concrete TLA+ values, extensional exact keys, checked `i32` arithmetic, TLC-compatible value equality/ordering/formatting, and symmetry permutations. | — |
| `diodor-order` | Reconstructs TLC's fresh `FastTool` interning order and native FP64 observer metadata without Java. | `diodor-config`, `diodor-syntax`, `diodor-values` |
| `diodor-eval` | AST evaluator, constructive `Init`/`Next` relation solver, standard modules, and Tier 2 bytecode VM for hot guards, invariants, action properties, and action-body RHS evaluation. | `diodor-syntax`, `diodor-values` |
| `diodor-temporal` | Temporal property compilation, generalized Büchi / direct tableau-free liveness solver, SCC fairness pruning (`WF`/`SF`), and concrete lasso replay. | — |
| `diodor-search` | Serial and Rayon-backed parallel BFS engine, exact and `u128` fingerprint visited sets, packed-row storage, and deterministic witness reconstruction. | — |
| `diodor-model` | Module resolution, `EXTENDS` / `INSTANCE` / `M!Op` substitution, SANY level checking, config binding, and symmetry/`VIEW` reduction setup. | `diodor-config`, `diodor-eval`, `diodor-syntax`, `diodor-temporal`, `diodor-values` |
| `diodor` | Public Rust library facade and TLC-compatible CLI (`check`, `inspect`). | All workspace crates |

## Front end and values

1. **Parsing & multi-module framing:** `diodor-syntax` uses a handwritten lexer and precedence-interval parser preserving operator spellings, source spans, and junction-list indentation columns. It supports standard prose framing outside `---- MODULE ... ====`, inline sibling/nested sub-modules, and TLC v1.8.0 `@` identifier rejection across all six SANY positions.
2. **Resolution & level checking:** `diodor-model` resolves definitions to declaration identities across module, `LET`, parameter, `INSTANCE`, and binder scopes. It enforces arity, recursive declarations, higher-order operator parameters, `LOCAL` visibility, and SANY levels (constant `0`, state `1`, action `2`, temporal `3`). Every configured obligation is accounted for before reporting success.
3. **Immutable values & extensional keys:** `diodor-values` represents booleans, signed 32-bit integers, strings, model values, sets, integer intervals, tuples, records, and finite functions. Exact visited-state keys canonicalize sets (unordered, duplicate-free) and unify extensionally equal maps (records with string-domain functions, tuples with `1..n`-domain functions, and all empty maps). Expression equality and ordering remain fallible to match TLC (e.g., `TRUE = 1` raises an evaluator error).
4. **Checked arithmetic & standard modules:** Integer arithmetic uses checked signed 32-bit semantics matching TLC (`(-7) \div 2 = -4`, negative modulus rejected, overflow raises exit `75`). Standard modules include `Naturals`, `Integers`, `Sequences`, `FiniteSets`, `Bags`, and part of `TLC` (see [cli-and-compatibility.md](cli-and-compatibility.md)). `Bags` is an embedded TLA+ module, so its operators resolve and compile like the specification's own.

See the pinned native control fixtures in [baseline/design-controls.json](../baseline/design-controls.json), [baseline/finite-value-controls.json](../baseline/finite-value-controls.json), and [baseline/compound-expression-controls.json](../baseline/compound-expression-controls.json).

## State generation, VM, and parallel search

1. **Constructive relation solver & Tier 2 VM:** `Init` binds partial initial-state slots and `Next` binds successor slots from a concrete parent state, branching on membership and checking already-bound slots and `UNCHANGED` constraints. Hot guards, invariants, action properties, and action-body RHS expressions lower to a register-based Tier 2 bytecode VM and packed-ID direct action kernels. Fast paths are differential-tested in CI against the AST reference evaluator (`crates/diodor/tests/fast_path_parity.rs`, run both in default mode—exercising incremental invariant proofs—and with `DIODOR_VM=check` for VM/reference parity).
2. **Native successor pipeline:** Raw generated states are counted before admission. A raw successor prevents deadlock even when state or action constraints filter it out. On each candidate, the checker evaluates state constraints, action constraints (when the state constraint passed), invariants (on newly admitted or excluded states), and action properties (including transitions to already-visited or excluded targets), matching TLC's effect ordering ([baseline/action-evaluation-order.json](../baseline/action-evaluation-order.json), [baseline/action-generation.json](../baseline/action-generation.json)).
3. **Parallel BFS & deterministic commit:** At each BFS layer, Rayon workers process chunks of parent states using private scratch state and stream ordered events to the committer. The committer assigns discovery IDs, records predecessors and observable effects, and selects the earliest failure at its logical position while discarding speculative work beyond that point.
4. **State identity (`exact` vs `--fingerprint`):**
   - **Exact (default):** Interns canonical values, packs state rows (`u8`/`u16`/`u32` slot dictionaries and shape-inferred sub-slot flattening), and verifies full structural equality inside hash buckets—eliminating hash-collision risk.
   - **`--fingerprint`:** Opt-in 128-bit (`u128`) fingerprint visited table with lock-free current-layer deduplication and chunked hybrid frontiers for lower RAM and faster safety BFS on large state spaces.
5. **Symmetry & `VIEW` reduction:** Startup closes the configured `SYMMETRY` permutation set under composition and applies orbit-canonical reduction (with stabilizer pruning and incremental signatures) before evaluating `VIEW` on the canonical representative ([baseline/symmetry-algebra.json](../baseline/symmetry-algebra.json), [baseline/view-symmetry-control.json](../baseline/view-symmetry-control.json)).

## Temporal properties and fair witnesses

1. **Property classification:** Expanded `PROPERTIES` are split into state-level invariants, boxed action properties (`[][A]_v`), and proper temporal formulas. Safety constituents run during BFS; temporal obligations run against the complete admitted behavior graph (`-lncheck final`).
2. **Fairness & SCC pruning:** Weak fairness (`WF`) and strong fairness (`SF`) enabledness is evaluated on concrete states independently of search constraints, while taking an action requires an admitted transition edge. The liveness solver finds reachable cyclic strongly connected components satisfying all generalized Büchi obligations, pruning vertices where an `SF` action is enabled without an internal taking edge, and constructs a concrete prefix-plus-loop lasso witness.
3. **Independent witness replay:** Every candidate safety trace and temporal lasso is replayed against concrete `Init`, `Next`, fairness conditions, and the configured property before reporting a violation.

## Verification & quality gates

- **Live TLC v1.8.0 differential suite:** `scripts/tlc_1_8_differential.py` compares `diodor` side by side against `tla2tools.jar` (`v1.8.0`, verified against the live GitHub release SHA-256 digest in CI or `TLC_1_8_0_SHA256` locally) across 196 specs covering exit codes, verdicts, generated and distinct state counts, and violated property names.
- **VM & fast-path parity:** `crates/diodor/tests/fast_path_parity.rs` runs in CI both in default mode (covering packed-row and incremental-invariant fast paths) and under `DIODOR_VM=check` (verifying compiled VM programs against the AST interpreter).
- **Formal & property proofs:** Coordinator protocols are model-checked in TLA+ ([verification/search/README.md](../verification/search/README.md)), predecessor links are verified with Kani ([verification/search/kani.md](../verification/search/kani.md)), and temporal solvers are checked against exhaustive small-graph sweeps ([verification/temporal/README.md](../verification/temporal/README.md)).
- **Rust quality gates:** See [docs/rust-quality.md](rust-quality.md) for formatting, Clippy, rustdoc, structural file/function caps, suppression lock, global cache budget, crate DAG, and `cargo-deny` policies.
