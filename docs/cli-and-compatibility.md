# CLI Reference & TLC Compatibility

`diodor` provides a high-performance command-line interface designed both as a native tool (`check`, `inspect`) and as a drop-in, zero-edit replacement for TLC in existing CI/CD environments.

## Native CLI & Invocations

`diodor` accepts native subcommands (`check`, `inspect`) as well as direct TLC-style arguments (defaulting to model checking when no subcommand is given):

```bash
# Model-check a specification (exact state identity by default)
diodor check -workers auto -config Model.cfg Model.tla
diodor -workers 4 -deadlock -metadir /tmp/meta -config Model.cfg Model.tla

# Lower-RAM / faster safety BFS using 128-bit fingerprint visited set
diodor check --fingerprint -workers auto -config Model.cfg Model.tla

# Bounded exploration, extra module search paths, and Graphviz DOT export
diodor check --max-states 10000 -I ./lib -I ./vendor -dump dot,actionlabels graph.dot Model.tla

# Parse and statically inspect a module (variables, constants, definitions, SANY levels)
diodor inspect --json -I ./lib Model.tla
```

### CLI options reference

| Flag | Description |
| --- | --- |
| `-c`, `-config`, `--config PATH` | Config file (defaults to `<root>.cfg`; last value wins) |
| `-w`, `-workers`, `--workers N\|auto` | Worker threads (`1..` or `auto`) |
| `--fingerprint` | Use 128-bit (`u128`) fingerprint visited set in safety mode for lower RAM and faster BFS |
| `--max-states N` | Stop BFS once at least `N` distinct states have been discovered (may slightly overshoot in parallel mode; exits `4` if states remain queued, `0` if full search completes) |
| `-I`, `--library DIR` | Additional module search directory (repeatable) |
| `-deadlock`, `--no-deadlock` | Disable deadlock detection even if enabled in config |
| `-dump [dot[,actionlabels]] PATH` | Plain state dump (`.dump`) or Graphviz DOT graph (`.dot`) |
| `-metadir`, `-seed`, `-fp`, `-lncheck final` | TLC-compatible metadata, deterministic replay, and final liveness flags |

`-noGenerateSpecTE` gives strings the order they have in TLC with that flag, which can change what `CHOOSE` takes. Benign TLC flags (`-cleanup`, `-nowarning`, `-gzip`, `-checkpoint`, `-fpmem`, `-fpbits`) are accepted and ignored for seamless compatibility with existing scripts.

## Zero-edit `java` shim for CI

Existing automation invoking `java ... -cp "$TLA_TOOLS_JAR" tlc2.TLC ...` or `java ... -jar "$TLA_TOOLS_JAR" ...` can switch to `diodor` without modifying any `verify.sh` scripts:

```bash
export PATH="/path/to/diodor/scripts/drop-in:$PATH"
# Optional: fall back to TLC on exit 2 (unknown flag), 3 (unsupported), or 4 (limit)
export DIODOR_FALLBACK_TLC=1
```

Non-TLC `java` invocations pass straight through to the next `java` binary found on `PATH`.

## State identity modes: Exact vs `--fingerprint`

`diodor` provides two visited-state identity modes:

- **Exact (default — full structural comparison):** Stores canonical state representations and verifies full structural equality on every visited-state lookup, avoiding fingerprint collisions. Required for temporal liveness checking.
- **`--fingerprint` (128-bit probabilistic safety mode):** Stores 128-bit (`u128`) state fingerprints instead of full state keys, reducing memory footprint and accelerating BFS on very large safety state spaces. Safety-only; temporal liveness properties require exact mode.

## TLC v1.8.0 compatibility & differential testing

`diodor` targets **TLC v1.8.0** semantics and is differential-tested against the live TLC `v1.8.0` release digest ([scripts/tlc_1_8_differential.py](../scripts/tlc_1_8_differential.py), 347 cases in CI — 283 hand-written edge cases + 64 seeded generated specs; set `TLC_1_8_0_SHA256` locally to pin a specific snapshot).

### Core language and checker coverage

- **Modules & instances:** `EXTENDS`, parameterized & named `INSTANCE` / `M!Op` substitution, `LOCAL` definitions, and multiple/nested sub-modules in a single `.tla` file (`---- MODULE ... ====`) with prose framing.
- **Config & properties:** `SPECIFICATION`, `INIT`/`NEXT`, `INVARIANTS`, `PROPERTIES` (action properties & temporal liveness with `WF`/`SF` fairness), `CONSTRAINT`, `ACTION_CONSTRAINT`, `SYMMETRY`, `VIEW`, `ALIAS`, and `POSTCONDITION`.
- **Standard modules & operators:** `Naturals`, `Integers`, `Sequences`, `FiniteSets`, `Bags`, and `TLC` (`Assert`, `Print`, `PrintT`, `Permutations`, `TLCEval`, `@@`, `:>`, and `TLCGet` in a `POSTCONDITION`). Other `TLC` operators such as `SortSeq`, `ToString`, `TLCSet` and `RandomElement`, and the `Randomization`, `Reals` and `RealTime` modules, are rejected as unsupported. `IsABag` stops with an error, where TLC returns `FALSE`, for a value that isn't a function to integers. Community modules such as `SequencesExt` work from your own copy, found beside the specification or with `-I`.
- **TLC v1.8.0 grammar & SANY parity:** `@` identifier rejection in all 6 SANY positions (`CONSTANT`, operator, formal parameter, function name, bound variable, record field) and `SUBSET` / `UNION` / `DOMAIN` operator precedence.

See [CHANGELOG.md](../CHANGELOG.md) for version-by-version release history.

### Compatibility matrix

| Feature | Status | Notes |
| --- | --- | --- |
| Explicit-state BFS safety checking (serial & parallel) | Supported | Full structural state identity by default; `--fingerprint` (`u128`) opt-in |
| Invariants, deadlocks, assumptions, `CONSTRAINT` / `ACTION_CONSTRAINT` | Supported | Matches TLC exit codes (`0`, `10`, `11`, `12`, `14`, `75`, `150`, `151`) |
| `SYMMETRY`, `VIEW`, `ALIAS`, `POSTCONDITION` | Supported | Orbit-canonical symmetry reduction + witness aliasing |
| Temporal liveness (`PROPERTIES`, `WF`/`SF`, action properties) | Supported | Final scheduling (`-lncheck final`); requires exact state identity |
| `INSTANCE`, `M!Op`, multi-module `.tla` files, `-I`/`--library` | Supported | Sibling and nested inline sub-modules supported |
| `diodor inspect [--json]` | Supported | Reports root metadata, variables, constants, and SANY levels (`0..3`) |
| `-dump dot[,actionlabels]` / plain `.dump` | Supported | Graphviz DOT graph and plain state dumps |
| `-continue` (continue after violation) | Unsupported | Exits `3` (triggers `DIODOR_FALLBACK_TLC=1` if enabled) |
| `-coverage` (source-location coverage profiling) | Unsupported | Exits `3` |
| Simulation mode (`-simulate`) & `-lncheck` during-search | Unsupported | Explicit BFS + final liveness check only |
| Distributed TLC / checkpoint resume | Unsupported | Single-node multicore execution |
| `TLAPS` proof modules (`EXTENDS TLAPS`) | Unsupported | External proof libraries (such as `Bakery-Boulangerie/MCBakery` and `ewd840/EWD840` in `tlaplus/Examples`) are not bundled in `tla2tools.jar` or `diodor` |

### Known differences from TLC

- TLC stops with an evaluation error when a reachable state holds a set it cannot sort, such as `{1, TRUE}`. `diodor` accepts the state unless something compares the elements.
- TLC cannot compare a function over an integer interval such as `1..2` with a function of the same size that has a non-integer domain element. `diodor` finds them unequal when that element is a model value.
- TLC compares the sets of a `UNION` that have the same size when it reads an element, as in `[a |-> 1] \in UNION {[a : {1}], [a : {"q"}]}`, and stops if it cannot. `diodor` does the same, but gives up after about 65,000 equal elements and tests the sets as they are written.
- TLC keeps sets such as `[S -> T]`, `[a : S]` and `S \X T`, and unions, intersections and differences of them, as they are written, also in a variable. `diodor` has only the elements of such a set in a variable. It stops if the item that it tests cannot be converted, or if the elements show that TLC stops, and otherwise the item is not in the set. If elements of another kind were removed from a union, `diodor` does not stop, because the item can be one of them. With `x = {"a"} \X {}`, TLC stops at `<<1, 2>> \in x` and `diodor` does not.
- `diodor` may test an item against `{y \in S : P}`, or the elements of `T` in `T \subseteq {y \in S : P}`, without evaluating `P` for the other elements of `S`. TLC evaluates `P` for all of them if it lists `S`, and stops if one fails.
- TLC evaluates a constant such as `C == {p \in S \X T : P}` once, and lists it when a variable takes it as its value. `diodor` treats the constant as listed from the start if a definition that the configuration uses does more with it than test items and read elements. Testing an item that cannot be converted, as in `[a |-> 1] \in C`, then gives `FALSE`, also where TLC stops because it has not listed `C`.
- TLC stops if it has to list a set with more than 1,000,000 elements, for example to sort the sets in `UNION {(1..3000) \X (1..3000), (1..4000) \X (1..4000)}`. `diodor` compares their sizes and continues.
- `diodor` compares the elements of `S \cup T` with each other when it uses the union in another set, as in `((S \cup T) \cap U) \subseteq V`, and stops if it cannot. TLC may find the answer from the elements of `S`.
- `DOMAIN f` evaluates `f` for each element of a listed domain, as TLC does. If the domain has more elements than the work limit allows, `diodor` stops with exit code `4`, unless the value of `f` is the same for each element or is the element. It does the same for functions inside functions that are more than about 250 deep.
- If a quantifier ranges over a set that holds two equal sets, such as `[a : {0}]` and `{[a |-> 0]}`, TLC keeps the first. The engine for safety checks may keep the other, and then does not stop where TLC cannot convert an item.
- An infinite set cannot be stored in another value. `UNION {s \in {Nat, Int} : TRUE}` stops with an error, and TLC evaluates it.
- `diodor` tests `\A i \in S : P` as one condition in `Init` and in an action. TLC follows each disjunct of `P` until every variable has a value, so it can generate more states, or stop at an error in a disjunct that does not decide `P`. An assignment inside `\A` can stop with an error in `diodor`.
- When a symmetric state has several successors that differ only by a renaming, `diodor` may check one of them. If only another one makes TLC compare values of different types, TLC stops and `diodor` continues.
- TLC walks the sets of `UNION {0..1, 1..2}` one after another and generates a state for `1` twice. `diodor` does the same in `Init`, unless the union is a constant or an operator with parameters, and generates it once in an action, as in `x' \in UNION {0..1, 1..2}`. Only the "states generated" figure can differ.
- An action condition with a disjunct that is always true, such as `up[n] \/ 1 = 1`, may count one successor where TLC counts one per true disjunct. Only the "states generated" figure can differ.
- An `INSTANCE` inside `LET` cannot take parameters, and its members cannot call another operator of the same module that needs the substitution. `diodor` rejects both with an error; define the instance at module level instead.

## Related Documentation

- [Architecture & Design](design.md)
- [Rust Quality Standards](rust-quality.md)
- [Main README](../README.md)
