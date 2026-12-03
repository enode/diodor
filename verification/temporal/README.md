# When a state machine can wait forever

Consider a machine with one bit `x`. It starts at `0`. Its only action flips the bit. A safety check can establish that `x` always stays in `{0, 1}`. The property `[]<>(x = 1)` asks a different question. From every point on an infinite behavior, does the machine eventually visit `1` again?

| Behavior | Visits `1` infinitely often | Satisfies weak fairness for the flip |
| --- | --- | --- |
| `0 → 1 → 0 → 1 → …` | Yes | Yes |
| `0 → 0 → 0 → …` | No | No |

TLC allows the second behavior to stutter in its initial state. Its printed counterexample takes two lines of states because repeating the last state describes the entire infinite suffix. Requiring `WF_x(Next)` rules out waiting forever while the flip stays enabled. Weak fairness for an action that is always disabled still permits the wait. Independent runs with TLC 1.7.4 check these cases for `INIT`/`NEXT` and the bracketed specification `Init /\ [][Next]_x`. [Eight native controls, sources and results](stutter.json)

## How the Rust search uses fairness

The checker labels each reachable state with whether a fair action is enabled. It labels an edge when that action is taken with a change to its subscript. The temporal search tracks both the model state and the outstanding parts of the property. It looks for a reachable cycle whose repeated traversal satisfies the specification and violates the property. Two searches can visit the same model states and do very different amounts of temporal work. [Temporal compiler](../../crates/diodor-model/src/temporal/compile.rs) · [Temporal graph search](../../crates/diodor-temporal/src/lib.rs)

Weak fairness allows an infinite behavior if the action is disabled infinitely often or taken infinitely often. In either case there are infinitely many positions where at least one of those events happens. Conversely, if each event happened only finitely often, their union would be finite. This equivalence holds starting at any point on the behavior. Rust can therefore track one recurrence for an embedded weak-fairness formula. Strong fairness keeps its separate rule for an action that is enabled intermittently.

## How several delivery obligations change the search

A ring has 32 positions. At each step it can stay put or advance one position. Weak fairness for advancing rules out waiting at one position forever. In the passing model, an event is inserted at its numbered position and delivered at the next one. The model allows four events. A property can ask about each event separately or about all of them in one formula. [Ring specification](EventRing.tla)

Every run generated 65 states and found the same 32 distinct positions. The extra temporal work comes from remembering which part of a delivery property still needs checking. Each row below shows completed Rust products on the passing fixture. TLC 1.7.4 also passed both formulations and reported one temporal branch per event in each.

| Events checked | One formula, nodes / arcs | Largest separate product, nodes / arcs | Sum across separate products, nodes / arcs |
| ---: | ---: | ---: | ---: |
| 1 | 69 / 318 | 69 / 318 | 69 / 318 |
| 2 | 137 / 630 | 69 / 318 | 138 / 630 |
| 4 | 273 / 1,254 | 69 / 318 | 276 / 1,254 |

When events 1 and 2 could never be delivered, both checkers reported a temporal violation with exit 13 in both formulations. Rust verified its reported loop in each case. With separate goals it finished event 0, then stopped at the violation for event 1. The four-event combined product had 393 nodes and 1,812 arcs on this faulty input. The largest separate product had 129 nodes and 591 arcs. These counts describe the temporal graph. The experiment did not measure peak allocated bytes.

## Why fairness changes the answer

Consider a request that starts in state 0. It can move up to state 1, return to 0, or be served by moving from 1 to 2. The specification also allows it to wait in place. The property asks whether every allowed infinite execution eventually reaches 2.

| Fairness assumptions | Must it reach 2? | A behavior that explains the result |
| --- | --- | --- |
| Strong fairness for serving | No | It can wait at 0 forever, where serving is always disabled. |
| Strong fairness for moving up and serving | Yes | It must leave 0. If it returns to 1 infinitely often, serving is enabled infinitely often and must occur. Waiting forever at 1 also enables serving continuously. |
| Weak fairness for moving between 0 and 1 and for serving | No | It can alternate 0, 1, 0, 1 forever. Serving is enabled at 1 and disabled at 0. |

TLC and the compiled Rust kernel agreed on all three answers. Each native run generated five states and found the same three distinct states. [Native model and measurements](../../baseline/design-controls.json) · [Corresponding Rust controls](../../crates/diodor-temporal/tests/kernel.rs)

The same Rust test suite compared 179,712 decisions on deterministic three-state graphs with direct evaluation of each graph’s single infinite behavior. A separate check compared 4,096 decisions on branching two-state graphs with an independent enumeration of their recurring walks. These checks cover the formulas, label assignments and fairness settings recorded for those graphs. [Case counts and test names](bounded-kernel-checks.json)

## Checking a configured fairness guard

Suppose a configuration turns on fairness for serving a request. On a repeating path, serving alternates between enabled and disabled, and never happens. Weak fairness permits this path because serving keeps becoming disabled. Strong fairness rules it out because an infinitely recurring opportunity to serve must eventually be taken. If the configuration selects the other branch of the guard, its Boolean value determines whether the path is allowed.

A TLA+ model compares two ways to decide whether a path satisfies the selected branch and a recurring property. One checks a complete lap starting at each position. The other asks whether the action is ever taken, whether it is ever enabled and whether it stays enabled throughout the cycle. The input gives the enabled, taken and property labels on each position. This check covers cycles of length one to three. Computing those labels from a concrete action and finding the cycle in Rust need their own checks. [GuardedFairness.tla](GuardedFairness.tla)

TLC 1.7.4 checked all 2,064 combinations under each of the two guard settings. For the enabled setting, separate runs counted 1,174 accepted and 890 rejected. Replacing weak fairness with strong fairness or reversing the guard each produced a counterexample to `AcceptanceAgrees`. To repeat a passing run from this directory, use `java -cp "$TLA_TOOLS_JAR" tlc2.TLC -deadlock -workers 1 -seed 29437611 -fp 17 -config GuardedFairness.cfg GuardedFairness.tla`. [Six native results and reproduction inputs](guarded-fairness.json)

The ordinary Rust CLI also checked the same four model configurations. For either guard setting, it matched TLC’s 4,128 generated states, 2,064 distinct states, empty queue and depth 1. Both faulty variants produced the named initial invariant failure with exit 12. In the weak-as-strong counterexample, the action alternates between enabled and disabled but is never taken. The two acceptance calculations then give different answers. [Four Rust executions matched to the native runs](guarded-fairness-rust.json)

## Checking loops returned by search

A temporal counterexample has a finite prefix followed by a cycle that can repeat forever. The path checker preserves whether each edge came from `Next` or from the specification’s permission to stutter, replaying the concrete prefix, loop-closing edge, fairness obligations, and configured temporal property.
