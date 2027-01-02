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

1. **Constructive relation solver & Tier 2 VM:** `Init` binds partial initial-state slots and `Next` binds successor slots from a concrete parent state, branching on membership and checking already-bound slots and `UNCHANGED` constraints. Hot guards, invariants, action properties, and action-body RHS expressions lower to a register-based Tier 2 bytecode VM and packed-ID direct action kernels. Fast paths are differential-tested in CI against the AST reference evaluator (`crates/diodor/tests/fast_path_parity.rs`, run in default mode, with `DIODOR_TYPED=off`—exercising incremental invariant proofs—and with `DIODOR_VM=check` for VM/reference parity).
2. **Native successor pipeline:** Raw generated states are counted before admission. A raw successor prevents deadlock even when state or action constraints filter it out. On each candidate, the checker evaluates state constraints, action constraints (when the state constraint passed), invariants (on newly admitted or excluded states), and action properties (including transitions to already-visited or excluded targets), matching TLC's effect ordering ([baseline/action-evaluation-order.json](../baseline/action-evaluation-order.json), [baseline/action-generation.json](../baseline/action-generation.json)).
3. **Parallel BFS & deterministic commit:** At each BFS layer, Rayon workers process chunks of parent states using private scratch state and stream ordered events to the committer. The committer assigns discovery IDs, records predecessors and observable effects, and selects the earliest failure at its logical position while discarding speculative work beyond that point.
4. **State identity (`exact` vs `--fingerprint`):**
   - **Exact (default):** Interns canonical values, packs state rows (`u8`/`u16`/`u32` slot dictionaries and shape-inferred sub-slot flattening), and verifies full structural equality inside hash buckets—eliminating hash-collision risk.
   - **`--fingerprint`:** Opt-in 128-bit (`u128`) fingerprint visited table with lock-free current-layer deduplication and chunked hybrid frontiers for lower RAM and faster safety BFS on large state spaces.
5. **Symmetry & `VIEW` reduction:** Startup closes the configured `SYMMETRY` permutation set under composition and applies orbit-canonical reduction (with stabilizer pruning and incremental signatures) before evaluating `VIEW` on the canonical representative ([baseline/symmetry-algebra.json](../baseline/symmetry-algebra.json), [baseline/view-symmetry-control.json](../baseline/view-symmetry-control.json)).

## Typed engine for safety checks

`crates/diodor/src/typed.rs` checks many safety specifications without the evaluator. It only ever reports success. A specification it doesn't support, and a search that meets a violation, a deadlock or a possible evaluation error, starts again in the ordinary engine, which produces every message and trace.

1. **Types:** `plan.rs` starts from the types of the initial states' values and compiles `Next` until the types of the successors stop growing. An integer that keeps growing is widened to the constants it is compared with, then to 32 bits. A variable becomes a fixed number of bits in a row of at most 16 words: an integer range, an index into a list of values, or one bit for each possible element of a set. A function whose domain changes and a sequence whose length changes (`partial.rs`) have one bit for each possible key and room for every value; a missing value is stored as zero bits. A value that is a number in one state and a string or a tuple in another (`choice.rs`) has room for each kind and the number of the current one. If only the search itself bounds an integer or a sequence, the engine first guesses a small bound. A state outside it fails, and the search starts again with a larger guess.
2. **Compilation:** Binders over known sets are unrolled and `IF`, `LET` and operator calls are followed in place. An operator whose recursion the state decides is unrolled 32 times, and a state that needs more fails. A part that reads no variable is evaluated once for each case of its names. What remains is a graph of word operations without duplicates (`graph.rs`) and a tree of guards and assignments (`action.rs`) that branches where TLC does, so the generated count is TLC's. What a condition tests is known in the parts that depend on it, so `Len(q) < 3 /\ q' = Append(q, x)` needs room for three elements. Steps, nodes, depth and cases have fixed limits, and the search runs on stacks that fit the deepest graph.
3. **Evaluation:** `machine.rs` evaluates each node for 64 states at a time, with one bit for each state for truth values. `search.rs` explores a layer at a time and keeps whole rows in a sharded table, so the result is exact, including with `--fingerprint`, and the same for any number of workers.
4. **Errors:** A node fails in the states where TLC could report an error: no value under a key, no arm of a `CASE`, nothing to choose, a comparison of different types, or an integer overflow. A value carries the failures of its parts, and a quantifier or membership those of all its elements, even if TLC would stop before the failing one. A failure in any state that is reached ends the search. This falls back more often than needed, but never hides an error.

5. **Symmetry:** With `SYMMETRY`, `symmetry.rs` replaces each row by the smallest of its images under the group, which tables make from the row's bits. This counts the same states as TLC only if the specification treats the permuted model values alike, so the compiler checks that: a part that reads no variable must give the permuted result, or also fail, for permuted values, and a `CHOOSE` in another part fails where it has to pick between them. TLC orders the images, so a value that can be a string or a number is declined.

It declines `PROPERTY`, `VIEW`, `ACTION_CONSTRAINT`, `ALIAS`, `POSTCONDITION`, state retention, state limits, output such as `Print`, strings built at run time, symmetry groups with more than 5,040 permutations, sequences longer than 32 elements, sets with more than 128 possible elements, `x' \in S` where TLC can meet an element of `S` twice, as in `UNION {0..1, 1..2}`, an assignment inside `\A`, enumerating a set that holds 2147483647, comparing functions of integers with functions of model values, and `UNCHANGED` of a variable that was changed, which TLC warns about.

`DIODOR_TYPED=off` turns the engine off, as do `DIODOR_VM=off` and `DIODOR_VM=check`. `DIODOR_TYPED=only` reports the reason for declining as an error, for tests.

## Temporal properties and fair witnesses

1. **Property classification:** Expanded `PROPERTIES` are split into state-level invariants, boxed action properties (`[][A]_v`), and proper temporal formulas. Safety constituents run during BFS; temporal obligations run against the complete admitted behavior graph (`-lncheck final`).
2. **Fairness & SCC pruning:** Weak fairness (`WF`) and strong fairness (`SF`) enabledness is evaluated on concrete states independently of search constraints, while taking an action requires an admitted transition edge. The liveness solver finds reachable cyclic strongly connected components satisfying all generalized Büchi obligations, pruning vertices where an `SF` action is enabled without an internal taking edge, and constructs a concrete prefix-plus-loop lasso witness.
3. **Independent witness replay:** Every candidate safety trace and temporal lasso is replayed against concrete `Init`, `Next`, fairness conditions, and the configured property before reporting a violation.

## Verification & quality gates

- **Live TLC v1.8.0 differential suite:** `scripts/tlc_1_8_differential.py` compares `diodor` side by side against `tla2tools.jar` (`v1.8.0`, verified against the live GitHub release SHA-256 digest in CI or `TLC_1_8_0_SHA256` locally) across 347 specs covering exit codes, verdicts, generated and distinct state counts, and violated property names.
- **VM & fast-path parity:** `crates/diodor/tests/fast_path_parity.rs` runs in CI in default mode (covering the typed engine), with `DIODOR_TYPED=off` (covering packed-row and incremental-invariant fast paths) and under `DIODOR_VM=check` (verifying compiled VM programs against the AST interpreter). `crates/diodor/tests/typed_engine.rs` checks what the typed engine reports, and that it declines every specification with an error to report.
- **Formal & property proofs:** Coordinator protocols are model-checked in TLA+ ([verification/search/README.md](../verification/search/README.md)), predecessor links are verified with Kani ([verification/search/kani.md](../verification/search/kani.md)), and temporal solvers are checked against exhaustive small-graph sweeps ([verification/temporal/README.md](../verification/temporal/README.md)).
- **Rust quality gates:** See [docs/rust-quality.md](rust-quality.md) for formatting, Clippy, rustdoc, structural file/function caps, suppression lock, global cache budget, crate DAG, and `cargo-deny` policies.
