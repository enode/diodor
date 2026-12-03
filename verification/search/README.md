# How Rust chooses the first counterexample

A model supplies initial states (`Init`) and possible steps (`Next`). An invariant describes a condition that must hold in every reachable state. The safety checker explores one transition distance at a time. When an invariant fails, the predecessor saved at first discovery gives a shortest path back to an initial state.

![The search reaches failure 6 in two steps. Failure 7 requires three.](levels.svg)

In this fixture, state 0 discovers states 1 and 2. Expanding 1 discovers 3. The coordinator must still check 2 before expanding 3. Its next step finds failure 6, so the trace is **0 → 2 → 6**. A faulty scheduler that immediately expands the newest child reports **0 → 1 → 3 → 7**. Both paths reach a failure. Only the first is shortest.

## What runs in parallel

Workers enumerate each parent’s possible steps into its own FIFO channel. One coordinator reads the channels in parent order. It can process a step while its worker is still producing. A momentarily empty channel can still receive more steps. Only a closed and drained channel lets the coordinator finish that parent. The search succeeds once all admitted states have been expanded and all required safety checks have run.

Each callback counts as generated, including duplicates and steps rejected by a constraint. A new admitted state gets a predecessor before its checks run. It becomes eligible for expansion after they pass. The checker can report a violation on a rejected state, or an action violation on a step that returns to a known state. These cases affect counters and the last state of a trace. [Production coordinator](../../crates/diodor-search/src/bfs.rs)

## What TLC verified

The native TLC 1.7.4 checker explored every reachable schedule in a finite fixture with eight admitted vertices, one rejected vertex, and up to four callbacks per parent. A separate reference enumerates simple paths, orders them by length and callback position, and computes which event serial BFS would accept next. It reads the fixture graph independently of the coordinator's queue, predecessor and channel variables.

| Formula | Meaning |
| --- | --- |
| `ExactCommittedPrefix` | Every callback the coordinator has accepted so far appears in exactly the reference order. |
| `NoEarlySuccess` | A successful search expanded every reachable parent and consumed every raw callback. |
| `MinimalWitness` | A reported violation follows the reference path and no other failure is closer. |
| `StopAtFirstBad` and `ReadyAndDepth` | The first violation stops commitment. Discovery, readiness and predecessor depth stay consistent. |
| `EventuallySettles` | On this finite graph, the scheduler eventually reports success or a violation under weak fairness of `Next`. |

Weak fairness here rules out waiting forever while an actual scheduler step remains continuously enabled. It is an assumption about progress in the model. It gives no bound on how long an operating-system thread may wait. [Model and formulas](SearchCoordinator.tla) · [Native TLC results and individual counterexamples](search-coordinator.json)

TLC passed five scenarios at each of one and eight modeled producers. For the clean scenario it visited 103 separate coordinator states at width one and 280 at width eight. These count possible scheduler configurations. Both configurations describe the same eight admitted application states.

| Deliberate fault | First invariant violated | Shortest TLC trace |
| --- | --- | ---: |
| Consume a younger parent's channel first | `ExactCommittedPrefix` | 17 coordinator states |
| Declare success while an empty channel remains open | `NoEarlySuccess` | 22 coordinator states |
| Expand a new child before finishing the level | `MinimalWitness` | 29 coordinator states |

## How the Rust implementation compares

The production scheduler ran the same fixture at one and eight requested workers. Both reproduced the ordered raw callbacks and effects, concrete witness, predecessor and edge lists, exit code, counts and depth. A further synchronized Rust run made the second parent send first, and made the first parent wait for its own callback to be committed before closing. The shortest trace stayed `0 → 1 → 5` in the tied-failure scenario. [Rust conformance tests](../../crates/diodor-search/tests/coordinator.rs) · [Independent fixture expectations](golden.json)

| Scenario | Generated / distinct / queued | Rust exit | Trace |
| --- | ---: | ---: | --- |
| Clean | 13 / 8 / 0 | 0 | Search completed |
| Tied shortest failures | 7 / 5 / 2 | 12 | 0 → 1 → 5 |
| Short and long failures | 10 / 7 / 3 | 12 | 0 → 2 → 6 |
| Rejected target violates invariant | 5 / 3 / 2 | 12 | 0 → 8 |
| Step to known state violates action property | 11 / 7 / 4 | 13 | 0 → 2 → 1 |

The model corresponds to the production coordinator in `crates/diodor-search/src/bfs.rs`. Its longest stream of four fits inside the Rust channel capacity of 32, and at most four parents in this graph can run together. The concrete tests observe events on the public Rust API. Channel occupancy and the coordinator’s private queue positions are internal. The model assumes total, terminating producer evaluations and abstracts away operating-system scheduling, memory limits, provider errors, reductions, the TLA+ evaluator and the checker’s algorithm for temporal properties.

A second model checks what happens when the younger parent's channel fills. Four TLC runs at capacities one and two verified bounded occupancy, ordered commitment and settlement under weak fairness. At the Rust capacity of 32, a passing test drained all 40 callbacks from the younger parent. In the failing case, Rust reported the earlier parent’s invariant violation, accepted 32 speculative sends and committed none of them. Callback 33 received the stop signal. The handshake establishes send and commit order. Operating-system thread parking remains unobserved. [Mailbox model](Mailboxes.tla) · [TLC and Rust measurements](mailbox-results.json) · [Production capacity test](../../crates/diodor-search/tests/mailbox.rs)

The checker adopts a passing reference config plus deliberate mutants that must produce a named violation.

## Bounded Rust proof

Using Kani 0.68.0 in a three-state proof, both a direct edge and a route through a middle state can reach the goal. Once the direct route discovers it, a later callback must preserve its first parent. Kani checked the production metadata helper on all 16 combinations of four edges, with callback order and first-visit decisions supplied by the harness. Changing the helper to accept a duplicate allowed the longer route to overwrite the direct one. [Proof and command](kani.md) · [Production and modified helper results](kani-results.json)

## Exhaustive Rust safety check

The Rust integration test calls `diodor_search::search` on all 512 directed graphs on vertices 0, 1, and 2, including self-edges, crossed with all eight state invariant masks. Init yields 0, identities are exact, Next yields targets in ascending order, and deadlock checks are disabled. Each requested width, one and eight, runs all 4,096 systems.

The reference filters the five possible simple paths from 0 by edge membership. Their endpoints give the reachable set. The first violation is the minimum path to a bad endpoint, ordered by edge count and then lexicographically by vertex sequence, which matches ascending callback order at each branch. The test compares pass or violation, exact reachable states and completed expansions on passes, and the violation kind, concrete edges, distance, and tie-break on failures. At each width there are 1,024 passes and 3,072 violations, with 2,048 at distance zero, 896 at distance one, and 128 at distance two. [Finite sweep](../../crates/diodor-search/tests/finite_state_sweep.rs)

There are 128 width-eight cases eligible for a two-parent parallel window. Each has both edges from 0 to the other vertices and an empty violation mask. The synchronized coordinator fixture checks concurrent production during a tied failure and contains the diamond `0 → {1, 2} → 5`, which requires four vertices. The crate's existing tests cover duplicate events and deadlock options. The exhaustive result applies to the stated finite family and options.

The negative control changes `trace_through` in a separate source copy to prepend the final step with `witness.steps.insert(0, TraceStep { … })`. Use separate Cargo target directories for the control and clean builds. The width-one test rejects the resulting witness on graph mask `0x022` and violation mask `0x4`. The only path to the violation is `0 → 1 → 2`, and the mutated witness starts with the nonexistent edge `0 → 2`.

With the locked Cargo dependencies cached, run the sweep and synchronized fixture directly from the repository root. This command needs only the Rust toolchain.

```sh
cargo test --offline --locked -j 1 -p diodor-search --test finite_state_sweep --test coordinator -- --test-threads=1
```

## When two states have the same VIEW

Suppose `Next` emits `x=1` and then `x=2` from `x=0`. With `View == IF x = 0 THEN 0 ELSE 1`, both successors have the same visited key. TLC expands the first, `x=1`. The invariant `x # 2` passes. Reverse the two choices and TLC finds the invariant violation at `x=2`. With the original order, an action property that forbids stepping to 2 still fails. It sees the concrete transition `0 → 2`, even though the key was already visited.

The Rust test exhausts four ways to give the three states fewer than three distinct keys. Across 512 directed graphs, eight invariant masks and two requested worker counts, it compares the search with an independent reference in 32,768 cases. It checks which state represents each visited key, which concrete transition was recorded, and the finite outcome and witness. A deliberate change that stored the representative instead of the concrete destination failed at both worker counts. These small projected graphs have at most one expandable parent per level. The mailbox and diamond tests above exercise competing parents. [Rust sweep](../../crates/diodor-search/tests/finite_state_sweep.rs)

A second example makes every state safe. At zero, the checker can reach either 1 or 2. The VIEW gives them the same key. State 1 leads to 3, while state 2 leads to 4 or 5. The first state admitted for a key determines which of those successors the checker sees.

| First successor | With VIEW, generated / distinct | Without VIEW, generated / distinct |
| --- | ---: | ---: |
| 1 | 5 / 3 | 7 / 6 |
| 2 | 6 / 4 | 7 / 6 |

TLC 1.7.4 and Rust agreed on all four one-worker runs, including every emitted edge and concrete state in the dump. A duplicate edge from 0 to 1 contributes to the generated count. Both projected runs emptied their queues at depth three.

## Checking a path

Take a model with `Init == x = 0`, `Next == x < 2 /\ x' = x + 1` and `Safe == x < 2`. Starting at zero, breadth-first search records the first parent of each new state. It reports `0 → 1 → 2` when `Safe` fails. The path checker starts again from the supplied values. It checks that zero is a permitted initial state, both steps are permitted by `Next`, the admission rules apply, and the last state violates `Safe`. Skipping straight from zero to two changes an edge, so the two checks can disagree even when the final value violates the invariant. [Rust example](../../crates/diodor/src/conformance/tests.rs) · [Path checker](../../crates/diodor/src/conformance.rs)

## Reproduce

From the repository root, set `JAVA` to the Java executable path and `TLA_TOOLS_JAR` to the TLC 1.7.4 release jar. The script verifies the jar checksum, tests the expected positive and negative outcomes and prints the directory containing native logs.

```sh
python3 -B verification/search/verify.py --java "$JAVA" --jar "$TLA_TOOLS_JAR"
python3 -B verification/search/verify_mailboxes.py --java "$JAVA" --jar "$TLA_TOOLS_JAR" --out "$fresh_dir"
cargo test --locked -p diodor-search --test coordinator --test mailbox
```

The captured TLC runs used Temurin 25.0.5.1, one TLC worker and a Linux CPU mask of 8–11. The Rust conformance test uses concurrent producers on machines with at least two available CPUs. The native JSON records exact configs, hashes, arguments and projected traces. To regenerate it, pass the capture directory to `verification/search/evidence.py` with `--out`. [Model inputs and sample config](SearchCoordinator.cfg)
