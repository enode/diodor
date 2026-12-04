# diodor-search

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

`search(&provider, options, &mut observer) -> Report<P>` runs finite safety BFS to exhaustion or to the first violation or error. `()` is an observer that ignores callbacks. `Workers::Serial` and `Workers::Count(1)` use the FIFO reference path.

## Evaluator handoff

1. Implement `TransitionProvider` on the resolved model and configuration. In `preprocess`, validate the configuration and resolve constant checks. Return `Preprocess::ConstantInvariant(property)` for a constant invariant violation and `ProviderError::Native` for a recognized configuration failure such as a constant Init or a literal false constraint. The evaluator owns this classification and accounts for every configured obligation.
2. Drive the relation solver through `init` and `next`. Send each raw callback as `Generation::Candidate`, including duplicates and partial assignments. A Next candidate carries the concrete target and action data such as the branch, source span and bindings. Send ordered output such as Print as `Generation::Effect`. Propagate callback `ControlFlow::Break` through the solver's enumeration and backtracking.
3. Implement fallible checks on the committing thread. The core counts and observes the callback, validates the state, checks the state constraint, then checks the action constraint for a successor if the state constraint passed. It looks up the key for admitted states before invariants and checks invariants for new and excluded states. The `initial_property` hook checks state-level PROPERTY obligations after initial invariants pass. Action properties run for every successor that reaches that phase, including those with known or excluded targets. The provider evaluates multiple expressions within each check in configured order.
4. Return a complete `Eq + Hash` key from `visited_key`. The state table keeps the concrete state of the first discovery. A witness keeps the concrete action and target of the failing callback. An excluded final target has no admitted ID. A known final target can have the same ID as an earlier state with a different concrete representation.
5. Map worker and deadlock options in the caller. Omitted `CHECK_DEADLOCK` enables detection. The CLI `-deadlock` switch suppresses it even with explicit `TRUE`. Only a completed Next call with zero raw successors is a deadlock.

Return `ProviderError::Native` with the recognized kind and diagnostic data. For an incomplete candidate, return `IncompleteState` from `validate_state`. For a recognized Assert, return `Assertion` from Init, a check on an initial state, or Next generation. Search supplies the exit status, terminal field presence, and a concrete `ErrorTrace`, where applicable. The provider supplies details such as the Assert argument, unassigned variables and evaluator call stack. `on_evaluation_error` can emit evaluator-specific diagnostic replay effects. Use `Evaluation` if the classification is unknown, and `Unsupported` or `Resource` for execution failures. These errors have absent native fields.

I/O observers return write errors through `try_raw_initial`, `try_raw_successor`, or `try_effect`, and flush through `finish`. A write failure stops callback commitment. A flush failure becomes an observer error before the caller receives the report. In-memory observers can use the original callbacks.

## Configured state identity

The configured provider hook is `Model::state_reduction(&mut evaluator, loader_slots)`. Prepare it once with the actual loader slot sequence and intern order. For a native first-step observer, `Fingerprint::native()` uses the same tokens as the numeric observer. Startup evaluates the configured constant SYMMETRY operator and closes its finite bijections under composition. Emit `symmetry_diagnostic()` at startup if present. An identity-only group behaves as disabled symmetry. Call `require_concrete_for_temporal()` before explicitly requested temporal traversal. The setup also checks for configured temporal obligations.

In `visited_key`, call `reduction.reduce(state, &mut evaluator)` and return its `exact_key()`. Forward evaluator effects in callback order, including effects produced before an error. For admitted first-step fingerprint observations call `fingerprint(&observer)` on the same result. This shares representative selection and VIEW evaluation. Preserve the original callback state and multiplicity for concrete comparisons, checks, actions, traces, and raw observations. The reducer returns an error if the requested reduction or native ordering is underived.

TLC compares symmetry images in native variable slot order and skips the remaining slots of a losing prefix. VIEW evaluates against the winning full image. Its observer uses native set normalization on private copies, including sets shared with the concrete state or normalized during the comparison. The Rust visited table uses structural equality. The strings `A` and `Ł` still collide in TLC's numeric fingerprints and remain two distinct visited identities with or without a VIEW.

The symmetry regression tests verify exact orbits by size, canonical representatives, `VIEW` results, and numeric fingerprints against the pinned native controls ([symmetry-algebra.json](https://github.com/enode/diodor/blob/main/baseline/symmetry-algebra.json), [view-symmetry-control.json](https://github.com/enode/diodor/blob/main/baseline/view-symmetry-control.json)). The four-arm synthetic traversal matches full, `VIEW`, symmetry, and combined distinct counts of 4, 2, 2, and 1, with 20, 12, 12, and 8 raw callbacks.

The direct interval-backed function record throws `NullPointerException` in TLC if a non-identity permutation reaches the value; the Rust reducer reports that condition explicitly. TLA+ function comprehensions materialize explicit keys, including comprehensions over an interval.

## Ordering and storage

State IDs index `Report::graph.states` in discovery order. Generated counts include raw duplicates and rejected values. Distinct counts include a new admitted state whose check then fails. Queued counts reflect the committed FIFO at the point of failure. Initial states enter the FIFO before their invariant and property checks. Successors enter it after their checks pass.

Empty graph searches report depth one. Configuration errors, initial invariant or implied-initial property violations, and incomplete Init states omit both counters and depth. Init and Next assertions report committed counters and omit depth. A Next assertion carries the shortest trace to its parent. An incomplete successor includes the partial raw target in the trace and reports both counters and depth.

Search allocates Rayon workers when a layer has at least two eligible parents. A pool is sized to the window that needs it, bounded by the requested width and available parallelism, and can be reused in later windows. If spawning fails, search retries at smaller widths down to serial execution. Each parent streams through a channel with 32 buffered events. The caller commits in parent discovery order and callback order. On failure it drops the receivers, so later effects, callbacks and errors are discarded and the producers can unwind. Parallel Next evaluation must keep scratch state private and express observable output as events. Evaluations that read mutable state shared across committed steps require the serial path or an evaluator-specific solution.

Set `Options::retain_edges` to keep every committed admitted edge, including alternate actions and repeated edges to the same ID. Safety-only runs keep one predecessor per discovered state. A retained graph is complete on safety success. Liveness needs its own enabledness evaluation and a sound treatment of reductions before using the graph to decide temporal properties.

Rayon supplies the work-stealing pool with default features disabled. Cargo.lock records the resolved pool and queue dependencies.

## Measured controls

The integration tests drive `search` over finite providers translated from the pinned native control receipts. The effect-order cases reproduce the complete `Next` and `NoDup` effect lists and their generated/distinct/queued counts of 6/2/0 and 5/2/0. The constraint cases reproduce 2/1/0 for passing and failing excluded successor cases, the excluded initial witness with absent counters, and the duplicate `Print` on `Init` evaluation error. See [action-evaluation-order.json](https://github.com/enode/diodor/blob/main/baseline/action-evaluation-order.json) and [design-controls.json](https://github.com/enode/diodor/blob/main/baseline/design-controls.json).
