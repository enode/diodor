# Changelog

All notable changes to `diodor` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and `diodor` adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- The engine for safety checks supports sequences that change length, with `Append`, `Head`, `Tail`, `\o`, `SubSeq` and `SelectSeq`; functions whose domain changes, with `@@` and `:>`; variables that hold a number in one state and a string, a tuple or a record of another shape in another; integers that only a state constraint bounds; `SUBSET S` in a quantifier where `S` depends on the state; and division by a value that is tested first. These specifications used the ordinary engine.

### Changed
- The engine for safety checks tests for errors separately from the values, looks values up in denser tables and moves rows under symmetry with shifts, which takes less work for each state.

### Fixed
- With one worker, a state was counted twice if its predecessor led to it with two equal functions whose keys were added in another order, as in `(a :> 0) @@ (b :> 0)` and `(b :> 0) @@ (a :> 0)`.

## [0.3.1] - 2027-01-02

### Added
- The engine for safety checks supports `SYMMETRY`, recursion that the state decides (up to 32 calls deep), and specifications with fairness that no property uses. `QuorumVotes` checks in 0.7 seconds on one worker instead of 15. A specification that treats symmetric model values differently, for example because it names one of them, still uses the ordinary engine.

### Changed
- The release binaries are built with a profile of 16 specifications from `tlaplus/Examples`. None of them is in the README benchmarks. `scripts/pgo-build.sh` makes the same build.
- A specification with 64 or more initial states is compiled once if all of them fit the types of the first 64, and compiling takes less work. `GameOfLife` checks in a fifth of the instructions.
- The README benchmarks are measured again, with `sTLA+` 1.60.0, and show which version of `diodor` they measure.

### Fixed
- **A hidden error since 0.3.0.** TLC converts an item that it tests against `[a : {}]` to a record, and does not for `{}`, although the two are equal. Where the state chose between such sets, as in `1 \notin (IF x = 1 THEN {} ELSE [a : {}])`, the engine for safety checks could pass a specification that TLC stops on. The same happened where a variable held such a set inside a tuple, record, function or set.
- The engine for safety checks supports operators that read a variable and are passed as an argument, as in `Apply(Op, 0)`. It left these specifications to the ordinary engine.

## [0.3.0] - 2027-01-01

### Added
- A second engine for safety checks. It infers the variables' types, packs each state into a few machine words and evaluates 64 states at a time. Specifications with only `INIT`/`NEXT` or `SPECIFICATION` without fairness, invariants and state constraints use it when it supports their operators; `KVSSmall` checks about 40 times as fast on one worker. Everything else, and every error and trace, still comes from the ordinary engine. `DIODOR_TYPED=off` turns it off.

### Changed
- The default allocator is `mimalloc` 3.7.3, which is now published by Microsoft. It is 2% faster and uses 5% less memory on the README benchmarks.
- The README benchmarks are measured again, with `sTLA+` 1.55.0, `tla-ts` 0.0.37 and the TLC `v1.8.0` build of 2026-12-31.

### Fixed
- `CHOOSE` over strings takes the same element as TLC v1.8.0, which puts names that it uses itself, such as `"d"`, `"level"` and `"state"`, before other strings. `-noGenerateSpecTE` changes that order as it does in TLC.
- Testing an item against `[S -> T]`, `[a : S]`, `S \X T`, `Seq(S)` or `SUBSET S` stops with an error, as in TLC, if the item cannot be converted to a function, record, tuple, sequence or set. It was `FALSE`, so a specification that TLC rejects could pass. A model value is still in no set of functions, records, tuples or sequences. A variable that holds such a set behaves the same, unless the set is a filter such as `{r \in [a : S] : P}`, which TLC lists when it stores the state.
- `UNION`, `\cup`, `\cap` and `\` list their result where TLC does, and otherwise test each set in turn. `UNION {{x}, {"a"}}` stops because its elements cannot be compared, `UNION {Nat, {5}}` stops when it is read, and `{} \subseteq ((SUBSET S) \cap STRING)` no longer stops. `UNION {Int, Nat}` works, and `x \in Nat \cup {"a"}` tests the listed set first. A set that TLC does not list takes little work and memory until something reads it, so `1 \in UNION {1..1000000000, {5}}` no longer runs out of work. `S \cup T \subseteq U` reads `S` and then `T`, and `UNION` its sets in turn, so it no longer stops if the elements of `S` and `T` cannot be compared with each other. `IsFiniteSet` stops where TLC does for a `UNION` inside another set and for a filter over an infinite set, and is `TRUE` for a product with an empty part, such as `{} \X Nat`. A size that does not fit in 32 bits stops, as in `{} \in UNION {{1}, SUBSET (1..31)}`.
- `DOMAIN f` stops if the function, or one inside a record, tuple or `EXCEPT`, fails for an element of its domain. As in TLC, a function that applies itself or whose domain is not listed, such as `SUBSET S`, is not evaluated.
- `{y \in S : P}` tests an item against `S` first if TLC does not list `S`, as in `3 \in {i \in UNION {1..2} : 1 \div (i - 2) = 0}`, which stopped.
- `\E` as a condition of an action makes a successor for each witness, as in TLC, and evaluates them all. An error in one of them could be hidden, and the number of generated states was too low. This and `\/` also count in a `LET` definition and in an argument, as in `LET P == \E i \in S : Q(i) IN P`.
- `CHOOSE` from a filtered `SUBSET S` takes the smallest set first. It could take another one, which could report a violation that TLC does not find.
- A condition after the last assignment of an action or `Init` is only tested, as in TLC, so `x' = 0 /\ (x = 0 \/ f[x] > 1)` no longer stops because `f[0]` fails. `[A]_v` is tested in the same way. This also makes the number of generated states TLC's in these cases, and for `x \in UNION {0..1, 1..2}` in `Init`.
- A condition that does not hold no longer hides an error before it in an action, as in `r' = f[x] /\ x = 9` where `f[x]` fails, in `1 \div y = 1 /\ x = 2` where `y` is `0`, and in a later part of a disjunction such as `(y = 0 \/ 1 \div y = 1) /\ x = 2`.
- An `UNCHANGED y` at the end of an action no longer hides an error in a disjunct before it that gives `y` another value, and no longer stops a disjunct that TLC drops because of a later condition. This includes an operator that primes its parameter, such as `Set(v, w) == v' = w`.
- `LET` definitions that use earlier ones several times are analyzed once each. A chain of 35 did not finish.
- The new engine generates as many states as TLC where the ordinary engine counts fewer or more: conditions such as `\A p \in S : \E m \in msgs : ...` in an action, and conditions after the last assignment. The number of distinct states was already the same.

## [0.2.2] - 2026-12-30

### Changed
- The README benchmarks add [`sTLA+`](https://github.com/vjeux/stlaplus) and use `tla-ts` 0.0.35. `scripts/bench.py` has a `--stla` option, and shows an error instead of a speed-up when a checker's result differs.
- Invariants, action properties and views keep their fast checks when the specification defines its own symbol, such as `\preceq`. `LeastCircularSubstring` checks with a quarter of the instructions.

### Fixed
- **Wrong results when a set maps two elements to one value**, as in `{F(x) : x \in S}`. A function with such a set as its domain was reported as outside `[D -> R]`, or stopped with a "duplicate Function domain key" error. Actions and `Init` could generate a state more than once from such a set, which raised the generated count but not the distinct count. v0.1.0 to v0.2.1 are affected.
- The standard `Bags` module works. Its operators stopped with an "unknown name" error, although the documentation listed them as supported.
- The documentation no longer lists `SortSeq`, `Randomization` and community modules as built in.
- A module can define a symbol that has a standard meaning when it doesn't import that meaning, such as `a + b == ...` without `EXTENDS Naturals`. `diodor` rejected the definition.
- A symbol that the specification defines, such as `\preceq`, can be applied to an element of a function or a field of a record in a variable, such as `f[1] \preceq 0`, and used inside a module with a parameterized `INSTANCE`. Both stopped with a false error.
- `\subset`, `\supset` and `\supseteq` are errors unless the specification defines them, and `LET` can't redefine predefined symbols such as `=` and `\in`. TLC rejects both.

## [0.2.1] - 2026-12-29

### Fixed
- **Wrong results when names meet in one scope.** Each of these could give a parameter or variable another one's value, so `diodor` could report a false violation, miss a real one, or explore wrong or missing states. v0.1.0 and v0.2.0 are affected.
  - An operator that passes its parameters on under reused names, as in `Both(a, b) == Sees(a, b) /\ Sees(b, a)` or `First(a) == Sees(1, a)`.
  - `INSTANCE Inner WITH u <- i` where `Inner` also binds the name `i`, in a quantifier, `LET`, `CHOOSE`, function, set or parameter.
  - An action property whose operators pass parameters on under swapped names.
  - An operator passed as an argument inside an instance that substitutes it, and a named instance inside a module that is itself instantiated in a `LET`.
  - A nested function whose inner domain depends on the outer binder, called from an operator with a parameter of that name.
- A primed function or set definition, such as `(F[2])'`, could keep its value from another candidate successor, which could hide reachable states. The same could happen after `ENABLED`.
- An operator that takes an operator argument can be used through a parameterized `INSTANCE`.
- `@` inside a `CASE`, `LET` or quantifier that is passed to an operator in an `EXCEPT` update, or inside a record or function set, stopped with an "unknown name" error.
- Using a recursive function such as `F[i \in 1..9] == IF i = 9 THEN x ELSE F[i + 1]` more than once in one state could exhaust the evaluation work limit.

### Changed
- `LET M == INSTANCE Inner WITH ...` is rejected (exit `3`) when a member calls another operator of `Inner` that needs the substitution. It used to ignore the substitution or fail during evaluation.
- The TLC differential suite also compares the number of generated states.
- `serde_json` 1.0.157 is the minimum, which fixes RUSTSEC-2026-0659.

## [0.2.0] - 2026-12-28

GitHub release only. Do not use it: see the fix in 0.2.1.

### Changed
- **Breaking:** the internal workspace crates are renamed from `tla-*` to `diodor-*` (`diodor-config`, `diodor-syntax`, `diodor-values`, `diodor-eval`, `diodor-search`, `diodor-temporal`, `diodor-model`, `diodor-order`). `diodor::conformance::Limits::temporal` is now `diodor_temporal::Limits`.
- **Breaking:** `Counterexample` and `TraceStep` are `#[non_exhaustive]`, so later releases can add fields. Match them with `..`.
- All nine crates are prepared for crates.io and released in lockstep with `diodor`. Depend on `diodor`; the component crates may change their API in any 0.x minor release.
- MSRV raised from `1.100.0` to `1.100.1`.
- Every crate archive includes `LICENSE` and `THIRD_PARTY_LICENSES.md`, which carry the notices for the TLC-derived tables. Archives leave out the integration tests under each crate's `tests/`, which need fixtures from the repository root; run them from a repository checkout.
- The release workflow resolves annotated tags to their commit before building.
- The README benchmarks cover 24 specs and compare with current `everystate`, `tla-ts` and TLC.
- Exact-state checking with `SYMMETRY` on one worker uses the canonical-fingerprint visited table that parallel runs already used, with full equality checks on every match. Groups of order 2 to 4 use the same fast path as larger ones.
- `SYMMETRY` groups close under composition on index arrays instead of name maps, which shortens startup for large groups.
- Membership in a large explicit set of integer-domain functions uses binary search.
- Leading-guard caches are no longer rebuilt when symmetry pruning alternates between action variants.

### Fixed
- `SYMMETRY` over states that mix types, such as a function holding both `0` and `"a"`, stops with an evaluation error (exit `75`) where TLC cannot compare the symmetric images. It used to pass, or to exit `3` for some small groups. v0.1.0 is affected too.
- Records, tuples and functions compare as in current TLC v1.8.0: a record compares with a tuple or function as a function, all field names and domain elements are compared before any value, strings never compare with tuples, and typed model values compare only with their own type. This also changes the order in which `CHOOSE` and set enumeration visit records with different fields.
- `SUBSET`, `UNION` and `DOMAIN` have the precedence that TLC v1.8.0 gives them. `SUBSET S \ T` now needs parentheses, and `SUBSET 1..n` means the subsets of `1..n`.
- Two panics under `SYMMETRY`: a function with more than 16 entries that hold compound values, and nested sets sorted on demand.
- Comparing small sets reports elements of different types, which TLC rejects when it sorts the sets.

### Added
- Code of Conduct.
- Twelve public benchmarks in `scripts/bench.py`, including the bundled synthetic `QuorumVotes`, with TLC distinct-state counts that fail the run on a mismatch. `--reps` reports the fastest of several runs.
- 42 more cases in the live TLC v1.8.0 differential suite, most of them symmetric specs with values of mixed types.
- `docs/cli-and-compatibility.md` lists `TLAPS` proof modules (`EXTENDS TLAPS`) as unsupported.

## [0.1.0] - 2026-12-02

Initial open-source release of `diodor`.

### Highlights
- **Safe Rust TLA+ model checker & inspector (`#![forbid(unsafe_code)]`, Rust 2024, MSRV `1.100.0`):** Standalone CLI (`diodor check`, `diodor inspect`) and embeddable Rust library (`diodor`).
- **TLC v1.8.0 parity:** Supports modules, parameterized and named `INSTANCE` substitutions, standard modules (`Naturals`, `Integers`, `Reals`, `Sequences`, `FiniteSets`, `Bags`, `TLC`, `TLCExt`, `Randomization`), `SYMMETRY`, `VIEW`, `CONSTRAINT`, `ACTION_CONSTRAINT`, invariants, action properties, and temporal liveness (`WF`/`SF`), verified by a 50-case live differential suite against TLC `v1.8.0`.
- **Exact state identity & 128-bit fingerprint mode:** Canonical structural state identity by default (0% hash-collision risk) plus optional `--fingerprint` (`u128`) mode for lower memory usage and faster exploration on large safety specs.
- **High-performance execution engine:** Register-based Tier 2 bytecode VM, packed-row parallel BFS, lazy symbolic set unions, fused quorum record-cover evaluation, and incremental record-set / two-field indexes.
- **Zero-edit CI drop-in `java` shim:** Routes `tlc2.TLC` invocations to `diodor` via `scripts/drop-in/java` with optional `DIODOR_FALLBACK_TLC=1` fallback.
- **Verification & release integrity:** TLA+ models of coordinator protocols, bounded Kani proof on predecessor links, seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, `cargo-deny` auditing, SHA-256 release checksums, and `THIRD_PARTY_LICENSES.md` bundled in release tarballs.
