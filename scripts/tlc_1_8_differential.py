#!/usr/bin/env python3
"""Live differential test runner: compares diodor against TLC v1.8.0.

Covers curated TLC v1.8.0 edge cases (SANY @ rejection, SUBSET/UNION/DOMAIN
precedence, SYMMETRY+VIEW, EXCEPT/@, CHOOSE, top-level function heads, prose
framing, safety/deadlock/assumption/liveness verdicts) plus deterministic seeded
generated TLA+ specs. Asserts 0 verdict mismatches and 0 distinct-state
mismatches.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass


@dataclass
class SpecCase:
    name: str
    tla: str
    cfg: str
    expect_reject: bool = False
    # Whether only the typed engine generates as many states as TLC.
    typed_count: bool = False


class Rng:
    def __init__(self, seed: int) -> None:
        self.state = seed & ((1 << 64) - 1)

    def next_u64(self) -> int:
        x = self.state
        x ^= (x << 13) & ((1 << 64) - 1)
        x ^= x >> 7
        x ^= (x << 17) & ((1 << 64) - 1)
        self.state = x
        return x

    def randint(self, lo: int, hi: int) -> int:
        return lo + (self.next_u64() % (hi - lo + 1))

    def coin(self) -> bool:
        return bool(self.next_u64() & 1)


def mixed_symmetry_spec(update: str) -> str:
    return f"""---- MODULE Spec ----
EXTENDS Integers, TLC
CONSTANTS P, NULL
VARIABLE f
Sym == Permutations(P)
Init == f = [p \\in P |-> 0]
Next == \\E p \\in P : f' = [f EXCEPT ![p] = {update}]
====
"""


def compare_order_spec(function: str, node: str) -> str:
    first, second = sorted((function, node))
    return f"""---- MODULE Spec ----
EXTENDS Integers, TLC
CONSTANT P
VARIABLES {first}, {second}
Sym == Permutations(P)
Init == {node} \\in P /\\ {function} = [p \\in P |-> IF p = {node} THEN 0 ELSE "x"]
Next == UNCHANGED <<{function}, {node}>>
====
"""


def mixed_symmetry_config(size: int) -> str:
    names = ", ".join(f"p{i}" for i in range(1, size + 1))
    return f"CONSTANTS\nP = {{{names}}}\nNULL = NULL\nINIT Init\nNEXT Next\nSYMMETRY Sym\n"


# Values that TLC can compare with only some of the others.
MIXED_VALUES = (
    "0", "1", '"a"', "p", "NULL", "{p}", '{"a"}', "<<0>>", '<<p, "a">>', "<<p, 0>>",
    "[k |-> 0]", '[k |-> "a"]', "[k |-> p]",
)


def mixed_symmetry_cases(count: int = 32) -> list[SpecCase]:
    """Symmetric specs that store two random values in a function and a set."""
    rng = Rng(0x5EED_F071_BE50)
    out: list[SpecCase] = []
    for i in range(count):
        updates = []
        for _ in range(2):
            value = MIXED_VALUES[rng.randint(0, len(MIXED_VALUES) - 1)]
            element = f"[who |-> p, val |-> {value}]" if rng.coin() else f"<<p, {value}>>"
            updates.append(
                f"f' = [f EXCEPT ![p] = {value}] /\\ UNCHANGED s"
                if rng.coin()
                else f"s' = s \\cup {{{element}}} /\\ UNCHANGED f"
            )
        tla = f"""---- MODULE Spec ----
EXTENDS Integers, FiniteSets, TLC
CONSTANTS P, NULL
VARIABLES f, s
Sym == Permutations(P)
Init == f = [p \\in P |-> 0] /\\ s = {{}}
Next == \\E p \\in P : ({updates[0]}) \\/ ({updates[1]})
Small == Cardinality(s) <= 2
====
"""
        cfg = mixed_symmetry_config(rng.randint(2, 4)) + "CONSTRAINT Small\nCHECK_DEADLOCK FALSE\n"
        out.append(SpecCase(f"gen_mixed_{i:02d}", tla, cfg))
    return out


def curated_cases() -> list[SpecCase]:
    cases: list[SpecCase] = [
        # --- TLC v1.8.0 SANY `@` rejection in all 6 positions ---
        SpecCase(
            "v180_at_constant",
            "---- MODULE Spec ----\nCONSTANT @\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_at_operator",
            "---- MODULE Spec ----\nVARIABLE x\n@ == 1\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_at_formal_param",
            "---- MODULE Spec ----\nVARIABLE x\nF(@) == 1\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_at_fn_name",
            "---- MODULE Spec ----\nVARIABLE x\n@[i \\in {1}] == i\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_at_bound_var",
            "---- MODULE Spec ----\nVARIABLE x\nInit == x = {@ : @ \\in {1}}\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_at_record_field",
            "---- MODULE Spec ----\nVARIABLE x\nInit == x = [a |-> 1].@\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        # --- TLC v1.8.0 SUBSET / UNION / DOMAIN precedence (417491ec) ---
        SpecCase(
            "v180_precedence_subset_union_domain",
            """---- MODULE Spec ----
EXTENDS Integers, FiniteSets
VARIABLE x
F == [i \\in {1, 2} |-> i]
Init == x = 0
Next == UNCHANGED x
Inv == /\\ SUBSET {1} = {{}, {1}}
       /\\ UNION {{1}, {2}} = {1, 2}
       /\\ DOMAIN F = {1, 2}
       /\\ SUBSET {1} \\in SUBSET SUBSET {1, 2}
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
        # --- Prose framing before ---- MODULE and after ==== ---
        SpecCase(
            "prose_framing",
            """This is free-form prose before the module with "quotes" and --- dashes.
(* even a comment *)
---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 4
====
Trailing modification history and extra ==== lines.
""",
            "INIT Init\nNEXT Next\n",
        ),
        # --- Top-level function heads (multi-param, tuple, state, recursive) ---
        SpecCase(
            "top_level_fn_heads",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Fact[n \\in 0..5] == IF n = 0 THEN 1 ELSE n * Fact[n - 1]
Pair[a, b \\in 0..3] == a + b
Tup[<<a, b>> \\in (0..2) \\X (0..2)] == a * b
St[i \\in 1..2] == x + i
Init == x = 0
Next == x' = (x + 1) % 3
Inv == Fact[5] = 120 /\\ Pair[2, 3] = 5 /\\ Tup[<<2, 2>>] = 4 /\\ St[2] = x + 2
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
        # --- SYMMETRY + VIEW ---
        SpecCase(
            "symmetry_and_view",
            """---- MODULE Spec ----
EXTENDS Integers, TLC
CONSTANT Nodes
VARIABLES cur, step, trace
Sym == Permutations(Nodes)
V == <<cur, step>>
Init == cur \\in Nodes /\\ step = 0 /\\ trace = [n \\in Nodes |-> 0]
Next == \\E n \\in Nodes :
  IF step < 3
  THEN cur' = n /\\ step' = step + 1 /\\ trace' = [trace EXCEPT ![n] = @ + 1]
  ELSE UNCHANGED <<cur, step, trace>>
Inv == step <= 3
====
""",
            "CONSTANT Nodes = {a, b, c}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\nINVARIANT Inv\n",
        ),
        SpecCase(
            "v180_precedence_subset_set_difference",
            "---- MODULE Spec ----\nVARIABLE x\nInit == x = {}\nNext == x' \\in SUBSET {1, 2} \\ {{}}\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        ),
        SpecCase(
            "v180_precedence_subset_plus",
            "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = {}\nNext == x' \\in SUBSET 1..1 + 1\n====\n",
            "INIT Init\nNEXT Next\n",
        ),
        # --- Values of different types under SYMMETRY (75 where TLC compares them) ---
        SpecCase(
            "symmetry_mixed_types_order_2",
            mixed_symmetry_spec('IF f[p] = 0 THEN 1 ELSE "a"'),
            mixed_symmetry_config(2),
        ),
        SpecCase(
            "symmetry_mixed_types_order_24",
            mixed_symmetry_spec('IF f[p] = 0 THEN 1 ELSE "a"'),
            mixed_symmetry_config(4),
        ),
        SpecCase(
            "symmetry_untyped_model_value_with_integers",
            mixed_symmetry_spec("NULL"),
            mixed_symmetry_config(4),
        ),
        SpecCase(
            "symmetry_mixed_variable_compared_first",
            compare_order_spec("F", "G"),
            "CONSTANT P = {a, b}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        ),
        SpecCase(
            "symmetry_mixed_variable_compared_last",
            compare_order_spec("g", "f"),
            "CONSTANT P = {a, b}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        ),
        SpecCase(
            "symmetry_differently_typed_model_values",
            """---- MODULE Spec ----
EXTENDS TLC
CONSTANTS P, A_one, B_two
VARIABLE f
Sym == Permutations(P)
Init == f = [p \\in P |-> A_one]
Next == \\E p \\in P : f' = [f EXCEPT ![p] = B_two]
====
""",
            "CONSTANTS\nP = {p, q}\nA_one = A_one\nB_two = B_two\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        ),
        # --- A record compares with a tuple as a function, domains before values ---
        SpecCase(
            "record_tuple_comparison",
            """---- MODULE Spec ----
EXTENDS Integers, FiniteSets
VARIABLE x
Init == x = 0
Next == x = 0 /\\ x' = Cardinality({[k |-> 0], <<1, 2>>}) + (IF [k |-> 0] = <<1, 2>> THEN 1 ELSE 2)
Inv == x # 4
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
        SpecCase(
            "record_order_compares_fields_first",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Records == {[a |-> 2, c |-> 0], [a |-> 1, d |-> 0], [a |-> "x", e |-> 0]}
Init == x = 0
Next == x = 0 /\\ x' = IF "c" \\in DOMAIN (CHOOSE r \\in Records : TRUE) THEN 1 ELSE 2
Inv == x # 1
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
        # --- Verdicts: assumption (10), deadlock (11), safety (12), liveness (13) ---
        SpecCase(
            "verdict_assumption_violation",
            "---- MODULE Spec ----\nASSUME FALSE\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
        ),
        SpecCase(
            "verdict_deadlock",
            "---- MODULE Spec ----\nVARIABLE x\nInit == x = 0\nNext == x = 1 /\\ x' = 2\n====\n",
            "INIT Init\nNEXT Next\n",
        ),
        SpecCase(
            "verdict_safety_violation",
            "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\nInv == x < 3\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
        SpecCase(
            "verdict_liveness_violation",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 3 \\/ UNCHANGED x
Spec == Init /\\ [][Next]_x
Live == (x = 0) ~> (x = 2)
====
""",
            "SPECIFICATION Spec\nPROPERTY Live\n",
        ),
        SpecCase(
            "verdict_liveness_pass_wf",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Step == x' = (x + 1) % 4
Next == Step \\/ UNCHANGED x
Spec == Init /\\ [][Next]_x /\\ WF_x(Step)
Live == (x = 0) ~> (x = 3)
====
""",
            "SPECIFICATION Spec\nPROPERTY Live\n",
        ),
        SpecCase(
            "verdict_action_property_pass",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == (x < 3 /\\ x' = x + 1 /\\ UNCHANGED y) \\/ (y' = 1 - y /\\ UNCHANGED x)
Spec == Init /\\ [][Next]_<<x, y>>
Mono == [][x' >= x]_x
====
""",
            "SPECIFICATION Spec\nPROPERTY Mono\n",
        ),
        SpecCase(
            "verdict_action_property_violation",
            """---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == (x < 2 /\\ x' = x + 1) \\/ (x = 2 /\\ x' = 0)
Spec == Init /\\ [][Next]_x
Mono == [][x' >= x]_x
====
""",
            "SPECIFICATION Spec\nPROPERTY Mono\n",
        ),
        SpecCase(
            "call_swaps_parameter_names",
            """---- MODULE Spec ----
EXTENDS Naturals
VARIABLES up, path, hit
Node == {1, 2}
Sees(a, b) == up[a] /\\ path[a][b]
Both(a, b) == Sees(a, b) /\\ Sees(b, a)
One == IF up[1] THEN 1 ELSE 1
Two == IF up[1] THEN 2 ELSE 2
Init == up \\in [Node -> BOOLEAN] /\\ path \\in [Node -> [Node -> BOOLEAN]] /\\ hit = FALSE
Next == Both(One, Two) /\\ hit' = TRUE /\\ UNCHANGED <<up, path>>
Sound == hit => path[1][2] /\\ path[2][1]
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Sound\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "call_constant_before_same_name",
            """---- MODULE Spec ----
EXTENDS Naturals
VARIABLES up, path, hit
Node == {1, 2}
Sees(a, b) == up[a] /\\ path[a][b]
First(a) == Sees(1, a)
One == IF up[1] THEN 1 ELSE 1
Two == IF up[1] THEN 2 ELSE 2
Init == up \\in [Node -> BOOLEAN] /\\ path \\in [Node -> [Node -> BOOLEAN]] /\\ hit = FALSE
Next == First(Two) /\\ hit' = TRUE /\\ UNCHANGED <<up, path>>
Sound == hit => path[1][2]
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Sound\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "call_swaps_row_operator_names",
            """---- MODULE Spec ----
EXTENDS Naturals
VARIABLES m, n
Node == {1, 2}
Row(x, y) == [j \\in Node |-> IF j = 1 THEN x ELSE y]
Set(i, x, y) == m' = [m EXCEPT ![i] = Row(y, x)] /\\ n' = (n + 1) % 3
Init == m = [i \\in Node |-> [j \\in Node |-> 0]] /\\ n = 0
Next == \\E i \\in Node : Set(i, n, (n + 1) % 3)
====
""",
            "INIT Init\nNEXT Next\n",
        ),
        SpecCase(
            "choose_extremum_and_bijection",
            """---- MODULE Spec ----
EXTENDS Integers, FiniteSets, Sequences
VARIABLES s, q
Max(S) == CHOOSE m \\in S : \\A x \\in S : x <= m
SeqOf(S) == CHOOSE f \\in [1..Cardinality(S) -> S] :
              Len(f) = Cardinality(S) /\\ {f[i] : i \\in 1..Len(f)} = S
Init == s = {1, 2} /\\ q = SeqOf({1, 2})
Next == \\E v \\in 1..3 :
  s' = s \\cup {v} /\\ q' = SeqOf(s')
Inv == Max(s) <= 3 /\\ Len(q) = Cardinality(s)
====
""",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        ),
    ]
    return cases


def generated_cases(count: int = 32) -> list[SpecCase]:
    rng = Rng(0x1800_D1FF_2026_1126)
    out: list[SpecCase] = []
    for i in range(count):
        kind = i % 4
        if kind == 0:
            bound = rng.randint(2, 4)
            violate = rng.coin()
            inv_lim = bound - 1 if violate else bound + 1
            tla = f"""---- MODULE Spec ----
EXTENDS Integers
VARIABLES r, c
Init == r = [a |-> 0, b |-> 1] /\\ c = 0
Next ==
  \\/ (r.a < {bound} /\\ r' = [r EXCEPT !.a = @ + 1, !.b = (@ + 1) % 3] /\\ c' = (c + 1) % 3)
  \\/ (r.a > 0 /\\ r' = [r EXCEPT !.a = @ - 1] /\\ UNCHANGED c)
  \\/ UNCHANGED <<r, c>>
Inv == r.a <= {inv_lim}
====
"""
            cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n"
        elif kind == 1:
            n = rng.randint(2, 3)
            tla = f"""---- MODULE Spec ----
EXTENDS Integers, FiniteSets
VARIABLE s
Init == s = {{}}
Next == \\E sub \\in SUBSET (1..{n}) :
  IF Cardinality(s) < {n} THEN s' = s \\cup sub ELSE s' = sub
Inv == s \\subseteq (1..{n})
====
"""
            cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n"
        elif kind == 2:
            bound = rng.randint(2, 4)
            fair = "/\\ WF_x(Inc)" if rng.coin() else ""
            tla = f"""---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Inc == x < {bound} /\\ x' = x + 1
Wrap == x = {bound} /\\ x' = 0
Next == Inc \\/ Wrap \\/ UNCHANGED x
Spec == Init /\\ [][Next]_x {fair}
Prop == (x = 0) ~> (x = {bound})
====
"""
            cfg = "SPECIFICATION Spec\nPROPERTY Prop\n"
        else:
            bound = rng.randint(2, 3)
            tla = f"""---- MODULE Spec ----
EXTENDS Integers, TLC
CONSTANT P
VARIABLES p, k
Sym == Permutations(P)
Init == p \\in P /\\ k = 0
Next == \\E q \\in P :
  IF k < {bound} THEN p' = q /\\ k' = k + 1 ELSE UNCHANGED <<p, k>>
Inv == k <= {bound}
====
"""
            cfg = "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nINVARIANT Inv\n"
        out.append(SpecCase(f"gen_{i:02d}", tla, cfg))
    return out


def name_capture_cases() -> list[SpecCase]:
    """`Inner` reuses names that INSTANCE substitutes for its variable."""
    inners = [
        r"""Accept == \E i \in {1, 2} : i # u""",
        r"""Accept == \E i \in {1, 2}, j \in {u} : i # j""",
        r"""Accept == \A i \in {1, 2} : i = u""",
        r"""Accept == LET i == 2 IN i = u""",
        r"""P(i) == i = u
Accept == P(2)""",
        r"""Accept == [i \in {1, 2} |-> u][2] = 2""",
        r"""Accept == {i \in 1..3 : i = u} = {1}""",
        r"""Accept == {i + u : i \in 1..2} = {2, 3}""",
        r"""Accept == (CHOOSE i \in 1..3 : i > u) = 2""",
        r"""Accept == \A <<i, k>> \in {<<5, 6>>} : i = 5 /\ u = 1""",
        r"""RECURSIVE Q(_)
Q(i) == IF i = 2 THEN i # u ELSE Q(i + 1)
Accept == Q(1)""",
        r"""F[i \in 1..3] == IF i = 3 THEN u ELSE F[i + 1]
Accept == F[1] = 1""",
        r"""Accept == LET i[j \in 1..2] == IF j = 1 THEN u ELSE i[j - 1] IN i[2] = 1""",
        r"""Accept == LET RECURSIVE i(_) i(j) == IF j = 1 THEN u ELSE i(j - 1) IN i(2) = 1""",
    ]
    template = r"""---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
VARIABLE u
@INNER@
====
VARIABLES f, i, h
M == INSTANCE Inner WITH u <- i
Init == f = [k \in {1, 2} |-> 0] /\ i = 1 /\ h = 0
Next == M!Accept /\ h = 0 /\ h' = 1 /\ UNCHANGED <<f, i>>
====
"""
    cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n"
    cases = [
        SpecCase(f"instance_reuses_name_{n:02d}", template.replace("@INNER@", inner), cfg)
        for n, inner in enumerate(inners)
    ]
    cases.append(
        SpecCase(
            "relayed_parameter",
            r"""---- MODULE Spec ----
---- MODULE Inner ----
VARIABLES g, u
Read(k) == g[k] = u
Relay(x) == Read(x)
====
VARIABLES f, x, h
M == INSTANCE Inner WITH g <- f, u <- x
Init == f = [i \in {1, 2} |-> 2] /\ x = 1 /\ h = 0
Next == M!Relay(f[1]) /\ h' = 1 /\ UNCHANGED <<f, x>>
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "nested_domain_reuses_name",
            r"""---- MODULE Spec ----
VARIABLE m
D == {1, 2}
Init == m = [i \in D |-> [j \in D |-> 0]]
Reset == m' = [i \in D |-> [j \in (IF i = 1 THEN D ELSE {1}) |-> 0]]
Step(i) == i = 1 /\ Reset
Next == Step(1) /\ 2 \in DOMAIN m[2]
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "row_argument_reads_at",
            r"""---- MODULE Spec ----
VARIABLE m
D == {1, 2}
Init == m = [i \in D |-> [j \in D |-> 0]]
Row(v) == [j \in D |-> v]
Next == m' = [m EXCEPT ![1] = Row(CASE TRUE -> @[1] [] OTHER -> 0)]
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "recursive_function_used_twice",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, h
F[i \in 1..9] == IF i = 9 THEN x ELSE F[i + 1]
Init == x = 1 /\ h = 0
Next == F[1] = 1 /\ F[2] = 1 /\ h = 0 /\ h' = 1 /\ UNCHANGED x
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "property_arguments_swap_names",
            r"""---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
Second(b, a) == a
Relay(a, b) == Second(b, a)
====
VARIABLES a, b
M == INSTANCE Inner
Init == a = TRUE /\ b = FALSE
Next == a' = FALSE /\ UNCHANGED b
P == [][M!Relay(a, b) => a' = a]_a
====
""",
            cfg + "PROPERTY P\n",
        )
    )
    cases.append(
        SpecCase(
            "primed_function_after_backtracking",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
F[i \in {1, 2}] == IF i = 1 THEN x ELSE F[1]
Init == x = 0
Next == x' \in {0, 1} /\ (F[2])' = x'
Safe == x = 0
====
""",
            cfg + "INVARIANT Safe\n",
        )
    )
    cases.append(
        SpecCase(
            "function_after_backtracking_in_init",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
F[i \in {1, 2}] == IF i = 1 THEN x ELSE F[1]
Init == x \in {0, 1, 2} /\ F[2] = x
Next == UNCHANGED x
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "sets_after_backtracking",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLE x
G(k) == {i \in 0..3 : i < x + k}
A == {i \in 0..3 : i < x}
Init == \E y \in 0..2 : x = y /\ A = 0..(x - 1) /\ G(1) = 0..x
Next == x' \in 0..2 /\ A' = 0..(x' - 1) /\ (G(1))' = 0..x'
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "instance_parameter_key",
            r"""---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
OK == \E __inst_p0 \in {2} : u = __inst_p0
====
VARIABLE x
M(p) == INSTANCE Inner WITH u <- p
Init == x = 0
Next == M(1)!OK /\ x' = 1
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "substituted_operator_as_argument",
            r"""---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT C(_)
Apply(F(_)) == F(0)
OK == Apply(C)
====
VARIABLE x
C(n) == TRUE
Reject(n) == FALSE
M == INSTANCE Inner WITH C <- Reject
Init == x = 0
Next == M!OK /\ x' = 1
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "instance_parameter_before_operator",
            r"""---- MODULE Spec ----
EXTENDS Naturals
---- MODULE Inner ----
EXTENDS Naturals
CONSTANT u
Apply(F(_)) == F(u)
====
VARIABLE x
M(k) == INSTANCE Inner WITH u <- k
Init == x = 0
Next == M(1)!Apply(LAMBDA t: t = 1) /\ x' = 1
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "at_in_a_record_set",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLE f
Init == f = [i \in {1, 2} |-> TRUE]
Next == f' = [f EXCEPT ![1] =
                  [a |-> TRUE] \in [a : {@}]]
====
""",
            cfg,
        )
    )
    cases.append(
        SpecCase(
            "enabled_keeps_primed_values_apart",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, y
P == x + 0
Init == x = 0 /\ y = 0
Next == \E k \in {1} :
          /\ x' = k
          /\ ENABLED (x' = 5 /\ P' = 5)
          /\ y' = P'
Inv == y # 5
====
""",
            cfg + "INVARIANT Inv\n",
        )
    )
    cases.append(
        SpecCase(
            "exhausted_choice_leaves_no_primed_value",
            r"""---- MODULE Spec ----
EXTENDS Naturals
VARIABLES x, y
P == x + 0
Init == x = 0 /\ y = 0
Next == /\ x' \in {1, 2}
        /\ y' = P'
        /\ \E s \in {t \in SUBSET {2} : t = {P'}} : TRUE
Inv == x = y
====
""",
            cfg + "INVARIANT Inv\n",
        )
    )
    return cases


def user_symbol_cases() -> list[SpecCase]:
    """Specs that define a symbol, with and without a native meaning."""
    template = r"""---- MODULE Spec ----
EXTENDS @EXTENDS@
VARIABLES x, y, seen
vars == <<x, y, seen>>
@DEFINITION@
Vals == {0, 1, 2, 3}
Succ(n) == CHOOSE m \in Vals : <<n, m>> \in {<<0, 1>>, <<1, 2>>, <<2, 3>>, <<3, 0>>}
Init == x = 0 /\ y = 0 /\ seen = {0}
StepX == x' = Succ(x) /\ seen' = seen \cup {x'} /\ UNCHANGED y
StepY == y' = Succ(y) /\ UNCHANGED <<x, seen>>
Next == StepX \/ StepY
Spec == Init /\ [][Next]_vars
Inv == @USE@
Grows == [][(seen \subseteq seen') /\ (x' # x => @USE@)]_vars
====
"""
    forall = r"\A i \in seen : i @ y"
    cases = [
        ("holds", "FiniteSets", r"a \preceq b == a = b \/ a # b", forall.replace("@", r"\preceq")),
        ("violated", "FiniteSets", r"a \preceq b == a = b \/ a = 0 \/ b # 2", forall.replace("@", r"\preceq")),
        ("reads_state", "FiniteSets", r"a \sqcup b == a = b \/ a \in seen \/ y # 2", r"3 \sqcup x"),
        ("in_let", "FiniteSets", "", r"LET a \prec b == a = b \/ b # x IN \A i \in seen : i \prec i"),
        ("plus_in_let", "FiniteSets", "", r"LET a + b == IF a = 3 THEN x ELSE a IN \A i \in seen : (i + y) \in Vals"),
        ("plus", "FiniteSets", r"a + b == IF a = 3 THEN b ELSE a", r"\A i \in seen : (i + y) \in Vals"),
        ("plus_beside_tlc", "TLC", "a + b == a", r"(1 + 2) = 1 /\ x \in Vals"),
        ("plus_violated", "FiniteSets", r"a + b == IF a = 3 THEN 9 ELSE a", r"\A i \in seen : (i + y) \in Vals"),
        ("less_reads_state", "FiniteSets", r"a < b == a = b \/ x # 3 \/ y # 1", r"\A i \in seen : i < 3"),
        ("range", "FiniteSets", "a .. b == {a, b, x}", r"x \in (0 .. y)"),
        ("leq_aliases", "FiniteSets", r"a <= b == a = b \/ x # 3", r"\A i \in seen : i =< y \/ i \leq 3"),
        ("concat_aliases", "FiniteSets", r"a \circ b == {a, b}", r"x \in (x \o y)"),
        ("postfix", "FiniteSets", "a^+ == {a}", r"\A i \in seen : i^+ \subseteq seen"),
        ("superset", "FiniteSets", r"a \supseteq b == b \subseteq a", r"seen \supseteq {x}"),
        ("beside_integers", "Integers, FiniteSets", "a (+) b == (a + b) % 4", r"\A i \in seen : (i (+) y) \in 0 .. 3"),
    ]
    return [
        SpecCase(
            f"user_symbol_{name}",
            template.replace("@EXTENDS@", extends)
            .replace("@DEFINITION@", definition)
            .replace("@USE@", use),
            "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Grows\n",
        )
        for name, extends, definition, use in cases
    ] + [
        SpecCase(
            f"user_symbol_{name}",
            f"---- MODULE Spec ----\n{body}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        for name, body in [
            (
                "on_function_element",
                "VARIABLE f\na \\preceq b == a = b\nInit == f = [i \\in {0, 1} |-> 0]\n"
                "Next == \\E i \\in {0, 1} : f' = [f EXCEPT ![i] = 1]\nInv == f[0] \\preceq 0",
            ),
            (
                "less_in_guard",
                "VARIABLE f\na < b == a = b\nInit == f = [i \\in {0, 1} |-> 0]\n"
                "Next == \\E i \\in {0, 1} : f[i] < 0 /\\ f' = [f EXCEPT ![i] = 1]\nInv == TRUE",
            ),
            (
                "plus_in_except",
                "VARIABLE f\na + b == IF a = 0 THEN 2 ELSE 0\nInit == f = [i \\in {0, 1} |-> 0]\n"
                "Next == \\E i \\in {0, 1} : f' = [f EXCEPT ![i] = @ + 1]\nInv == f[0] # 1",
            ),
            (
                "concat_in_action",
                "VARIABLE s\ns1 \\o t == IF s1 = t THEN <<1>> ELSE t\nInit == s = <<>>\n"
                "Next == \\E i \\in {1, 2} : s' = s \\o <<i>>\nInv == TRUE",
            ),
            (
                "in_parameterized_instance",
                "---- MODULE Inner ----\nCONSTANT n\na + b == n\nSum == 1 + 2\n====\n"
                "VARIABLE x\nM(v) == INSTANCE Inner WITH n <- v\nInit == x = 0\n"
                "Next == x' \\in {0, 1, 2}\nInv == M(x)!Sum = x",
            ),
            (
                "in_instance_beside_naturals",
                "EXTENDS Naturals\n---- MODULE Inner ----\nx1 \\preceq b == x1\n"
                "Pick(a, b) == a \\preceq b\n====\nVARIABLE x\nM == INSTANCE Inner\nInit == x = 0\n"
                "Next == x' \\in {0, 1, 2}\nInv == M!Pick(x, 1) = x /\\ x + 1 > x",
            ),
        ]
    ] + [
        SpecCase(
            f"user_symbol_reject_{name}",
            f"---- MODULE Spec ----\nEXTENDS {extends}\nVARIABLE x\na {symbol} b == a\n"
            "Init == x = 0\nNext == UNCHANGED x\n====\n",
            "INIT Init\nNEXT Next\n",
            expect_reject=True,
        )
        for name, extends, symbol in [
            ("imported_plus", "Integers", "+"),
            ("imported_leq", "Naturals", "=<"),
            ("imported_concat", "Sequences", r"\circ"),
            ("predefined_union", "FiniteSets", r"\cup"),
            ("predefined_equal", "FiniteSets", "="),
        ]
    ] + [
        SpecCase(
            f"user_symbol_reject_{name}",
            f"---- MODULE Spec ----\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nInv == {body}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            expect_reject=True,
        )
        for name, body in [
            ("undefined_subset", r"{1} \subset {1, 2}"),
            ("undefined_superset", r"{1, 2} \supset {1}"),
            ("undefined_supseteq", r"{1, 2} \supseteq {1}"),
            ("let_equal", "LET a = b == TRUE IN x = 0"),
            ("let_in", r"LET a \in b == TRUE IN TRUE"),
            ("let_not", "LET ~ a == TRUE IN TRUE"),
        ]
    ]


def bag_cases() -> list[SpecCase]:
    """Every operator of the standard Bags module, on bags that change."""
    header = """EXTENDS Integers, FiniteSets, Bags
VARIABLES b, c
Init == b = EmptyBag /\\ c = SetToBag({1, 2})
Next == \\/ /\\ BagCardinality(b) < 3
           /\\ \\E i \\in 1 .. 3 : b' = b (+) SetToBag({i})
           /\\ UNCHANGED c
        \\/ /\\ c' = c (-) b
           /\\ UNCHANGED b
"""
    sampled = [
        ("typed", r"IsABag(b) /\ IsABag(c) /\ ~IsABag([i \in {1} |-> 0])"),
        ("in", r"\A i \in 1 .. 3 : BagIn(i, b) <=> CopiesIn(i, b) > 0"),
        ("to_set", r"BagToSet(b) \subseteq 1 .. 3 /\ BagToSet(EmptyBag) = {}"),
        ("union", r"BagCardinality(BagUnion({b, c})) \leq 5 /\ BagUnion({}) = EmptyBag /\ BagUnion({b, b}) = b"),
        ("subset", r"(c (-) b) \sqsubseteq c /\ (b \sqsubseteq b (+) c)"),
        ("subset_violated", r"c \sqsubseteq b (+) SetToBag({1})"),
        ("sub_bag", r"\A s \in SubBag(b) : s \sqsubseteq b"),
        ("sub_bag_size", r"BagCardinality(b) = 3 /\ BagToSet(b) = {1} => SubBag(b) = {EmptyBag, SetToBag({1}), [i \in {1} |-> 2], b}"),
        ("sub_bag_exact", r"LET B == [i \in {1, 2} |-> IF i = 1 THEN 2 ELSE 1] IN SubBag(B) = {EmptyBag, SetToBag({1}), SetToBag({2}), SetToBag({1, 2}), [i \in {1} |-> 2], B}"),
        ("sub_bag_count", r"Cardinality(SubBag([i \in 1 .. 4 |-> IF i = 1 THEN 2 ELSE 1])) = 24"),
        ("of_all", r"LET Half(i) == i \div 2 IN BagCardinality(BagOfAll(Half, b)) = BagCardinality(b) /\ CopiesIn(1, BagOfAll(Half, b)) = CopiesIn(2, b) + CopiesIn(3, b)"),
        ("aliases", r"b \oplus c = b (+) c /\ (c \ominus b) = (c (-) b)"),
        ("violated", "BagCardinality(b) < 3"),
        ("function_value", r"b (+) c = [i \in BagToSet(b) \cup BagToSet(c) |-> CopiesIn(i, b) + CopiesIn(i, c)]"),
        ("cardinality_error", r"BagCardinality([i \in {1} |-> 0]) = 0"),
        ("plus_error", r"b (+) [i \in {1} |-> 0] = b"),
        ("many_unions", r"LET Up(k) == [i \in 1 .. k |-> k] IN BagCardinality(BagUnion({Up(k) : k \in 1 .. 6})) = 91"),
        ("large", r"LET Up(k) == SetToBag(1 .. k) IN BagCardinality(b) = 3 => BagCardinality(Up(90) (+) b) = 93 /\ BagCardinality(BagUnion({SetToBag({k}) : k \in 1 .. 80} \cup {b})) >= 80"),
        ("repeated_images", r"BagCardinality(SetToBag({i % 2 : i \in 1 .. 4})) = 2 /\ Cardinality({k \in {i % 2 : i \in 1 .. 4} : k \geq 0}) = 2"),
        ("identifier_order", r"""(CHOOSE s \in {"zz", "SubBag"} : TRUE) = "SubBag" /\ (CHOOSE s \in {"RSB", "elt"} : TRUE) = "elt" /\ TRUE"""),
        ("zero_subset", r"[i \in {9} |-> 0] \sqsubseteq b"),
    ]
    cases = [
        SpecCase(
            f"bags_{name}",
            f"---- MODULE Spec ----\n{header}Inv == {invariant}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        for name, invariant in sampled
    ]
    messages = r"""---- MODULE Spec ----
EXTENDS Naturals, FiniteSets, TLC
CONSTANT Nodes
VARIABLES net, seen
B == INSTANCE Bags
LOCAL INSTANCE Bags
Msg == [from : Nodes, n : 0 .. 1]
Init == net = EmptyBag /\ seen = {}
Send(p) == BagCardinality(net) < 2 /\ \E n \in 0 .. 1 : net' = net (+) SetToBag({[from |-> p, n |-> n]}) /\ UNCHANGED seen
Receive(m) == BagIn(m, net) /\ net' = net (-) SetToBag({m}) /\ seen' = seen \cup {m.from}
Next == (\E p \in Nodes : Send(p)) \/ (\E m \in BagToSet(net) : Receive(m))
Inv == B!BagCardinality(net) \leq 2 /\ BagToSet(net) \subseteq Msg
Sym == Permutations(Nodes)
====
"""
    cases.append(
        SpecCase(
            "bags_messages_with_symmetry",
            messages,
            "CONSTANT Nodes = {n1, n2}\nINIT Init\nNEXT Next\nINVARIANT Inv\nSYMMETRY Sym\n",
        )
    )
    return cases


def member_kind_cases() -> list[SpecCase]:
    """Items that TLC cannot convert to what a set holds."""
    tests = [
        ("integer_function", "7", r"[1 .. 2 -> 0 .. 1]"),
        ("integer_record", "7", "[a : 0 .. 1]"),
        ("tuple_record", "<<0>>", "[a : 0 .. 1]"),
        ("record_tuple", "[a |-> 0]", r"(0 .. 1) \X (0 .. 1)"),
        ("shifted_tuple", r"[i \in 2 .. 3 |-> 0]", r"(0 .. 1) \X (0 .. 1)"),
        ("empty_record", "<<>>", "[a : 0 .. 1]"),
        ("listed_record", "<<0>>", "Listed"),
        ("listed_union", "<<0>>", r"Listed \cup {[b |-> 1]}"),
        ("later_field", '[a |-> "q", c |-> 0]', "[b : 0 .. 1, a : 0 .. 1]"),
        ("subset", "<<0>>", r"UNION {[a : 0 .. 1], [b : 0 .. 1]}"),
        ("intersection", "<<1>>", r"([{1} -> {1}] \cap [a : {1}])"),
        ("intersection_first", "<<2>>", r"([{1} -> {1}] \cap [a : {1}])"),
        ("filter", "<<0, 0>>", "Filtered"),
        ("integer_subset", "7", "SUBSET {1}"),
    ]
    return [
        SpecCase(
            f"member_kind_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers, Sequences\nVARIABLE x\nListed == [a : 0 .. 1]\nFiltered == {{r \\in [a : 0 .. 1] : r.a = 0}}\nInit == x = {item}\nNext == (x \\in {members} \\/ TRUE) /\\ x' = x\n====\n",
            "INIT Init\nNEXT Next\n",
        )
        for name, item, members in tests
    ]


def stored_set_cases() -> list[SpecCase]:
    """Whether TLC still converts an item once a variable holds the set."""
    tests = [
        ("records", "[a : 0 .. 1]", "<<0, 0>>"),
        ("record_union", r"[a : 0 .. 1] \cup [b : 0 .. 1]", "<<0, 0>>"),
        ("record_difference", r"[a : 0 .. 1] \ {[a |-> 0]}", "<<0, 0>>"),
        ("filter", r"{r \in [a : 0 .. 1] : r.a = 0}", "<<0, 0>>"),
        ("listed", "{[a |-> 0]}", "<<0, 0>>"),
        ("empty_records", "[a : {}]", "7"),
        ("empty", "{}", "7"),
    ]
    cases = []
    for name, members, item in tests:
        for form, init, following in [
            ("initial", f"[s |-> {members}]", "x"),
            ("next", "[s |-> {}]", f"[s |-> {members}]"),
        ]:
            cases.append(
                SpecCase(
                    f"stored_set_{name}_{form}",
                    f"---- MODULE Spec ----\nEXTENDS Integers, Sequences\nVARIABLES x, n\nInit == x = {init} /\\ n = 0\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = {following}\n        \\/ n = 1 /\\ {item} \\notin x.s /\\ UNCHANGED <<x, n>>\n====\n",
                    "INIT Init\nNEXT Next\n",
                )
            )
    return cases


def stored_part_cases() -> list[SpecCase]:
    """Items tested against the parts of a set in a variable."""
    tests = [
        ("tuples", r'({1} \X {"a"}) \cup ({2} \X {1})', r"<<2, 2>> \in x"),
        ("records", r"[a : {1}, b : {1}] \cup [c : {1}]", r'[a |-> 2, b |-> "s"] \in x'),
        ("key_order", '[{"a", "b"} -> {1}]', r'("b" :> "bad" @@ "a" :> 2) \in x'),
        ("model_power_set", "SUBSET {1}", r"m \in x"),
        ("difference", "[a : {0, 1}]", r"<<0>> \in (x \ x)"),
        ("empty_difference", r"[a : {0}] \ [a : {0}]", r"<<0>> \in x"),
        ("union_unread", "[a : {1}]", r'{} \subseteq UNION {x, {[a |-> "q"]}}'),
        ("union_same_size", "{}", r'[a |-> 1] \in UNION {[a : {1}], [a : {"q"}]}'),
        ("union_large", "{}", r"1 \in UNION ({1 .. 1000000000})"),
        ("filter_unlisted", "{}", r"3 \in {i \in UNION {1 .. 2} : 1 \div (i - n - 1) = 0}"),
        ("filter_first", "Filtered", r"<<0, 0>> \in UNION {Filtered, {[a |-> 0]}}"),
        ("filter_second", "Filtered", r"<<0, 0>> \in UNION {{[a |-> 1]}, Filtered}"),
        ("subset_union", "{}", r'([a : {1}] \cup [a : {"q"}]) \subseteq x'),
        ("finite_union", "[a : {1}]", r'IsFiniteSet(SUBSET UNION {x, {[a |-> "q"]}})'),
        ("finite_empty", "{}", r"IsFiniteSet({} \X Int)"),
        ("finite_large", "{}", r"~IsFiniteSet((SUBSET (1 .. 65)) \X Int)"),
        ("empty_domain", "{}", r"Cardinality([({} \X {1}) -> {}]) = 1"),
        ("finite_filter", "{}", r"IsFiniteSet({i \in Int : i < 3})"),
        ("constant_filter", "Filtered", r"<<0, 0>> \in Filtered"),
        ("union_equal", "UNION {{}, [a : {}]}", r"1 \in x"),
        ("union_reduced", r"({1} \cup [a : {1}]) \ {1}", r"1 \in x"),
        ("listed_and_empty", r"{1} \cup [a : {}]", r"2 \in x"),
        ("product_and_empty", r"((1 .. 8) \X (1 .. 6)) \cup [a : {}]", r"<<1, 9>> \in x"),
        ("equal_listed_first", "[a : {0}]", r"[i \in 0 .. 1 |-> 0] \in UNION {{[a |-> 0]}, x}"),
        ("equal_listed_last", "[a : {0}]", r"[i \in 0 .. 1 |-> 0] \in UNION {x, {[a |-> 0]}}"),
    ]
    return [
        SpecCase(
            f"stored_part_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers, FiniteSets, TLC\nCONSTANT m\nVARIABLES n, x\nFiltered == {{r \\in [a : 0 .. 1] : r.a = 0}}\nInit == n = 0 /\\ x = {{}}\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = {value}\n        \\/ n = 1 /\\ ~({test}) /\\ UNCHANGED <<n, x>>\n====\n",
            "CONSTANT m = m\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        for name, value, test in tests
    ] + [
        SpecCase(
            "stored_part_range",
            "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1\nNext == x' = 2 /\\ (x = 1 \\/ x \\notin UNION {{1}, [a : {}]})\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "stored_part_view",
            "---- MODULE Spec ----\nVARIABLE x\nInit == x = [a : {}]\nNext == x' = x\nV == IF 1 \\in x THEN 1 ELSE 0\n====\n",
            "INIT Init\nNEXT Next\nVIEW V\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "stored_part_nested_filter",
            "---- MODULE Spec ----\nVARIABLES x, y\nInit == x = [a : {1}] /\\ y = <<>>\nNext == x' = x /\\ y' = <<{r \\in x : FALSE}>>\nInv == y = <<>> \\/ 1 \\notin y[1]\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
    ]


def action_order_cases() -> list[SpecCase]:
    """Conditions after the last assignment, and errors before a false one."""
    way = r"(x = 0 \/ g[x] > 1)"
    actions = [
        ("tested", rf"x' = 0 /\ UNCHANGED <<y, f>> /\ {way}"),
        ("tested_exists", r"x' = 0 /\ UNCHANGED <<y, f>> /\ \E i \in 0 .. 1 : i = 0 \/ g[i + 5] = 1"),
        ("tested_unchanged", rf"UNCHANGED <<x, y, f>> /\ {way}"),
        ("tested_split", rf"f' = [f EXCEPT ![x] = 0] /\ UNCHANGED <<x, y>> /\ {way}"),
        ("followed", rf"{way} /\ x' = 0 /\ UNCHANGED <<y, f>>"),
        ("followed_unchanged", rf"x' = 0 /\ {way} /\ UNCHANGED <<y, f>>"),
        ("followed_exists", rf"(\E v \in 0 .. 1 : x' = 0 /\ {way}) /\ UNCHANGED <<y, f>>"),
        ("counted", r"x' = 0 /\ (x = 0 \/ x < 5) /\ UNCHANGED <<y, f>>"),
        ("not_counted", r"x' = 0 /\ UNCHANGED <<y, f>> /\ (x = 0 \/ x < 5)"),
        ("error_first", r"x' = 0 /\ y' = f[x + 3] /\ x = 9 /\ UNCHANGED f"),
        ("error_later", r"x = 9 /\ x' = 0 /\ y' = f[x + 3] /\ UNCHANGED f"),
        ("tested_box", r"x' = 0 /\ UNCHANGED <<y, f>> /\ [x = 0]_(1 \div 0)"),
        ("counted_box", r"x' = 0 /\ [x' = 0]_x /\ UNCHANGED <<y, f>>"),
        ("not_counted_box", r"x' = 0 /\ UNCHANGED <<y, f>> /\ [x' = 0]_x"),
        ("member_before_false", r"y \in 3 /\ x = 2 /\ x' = 0 /\ UNCHANGED <<y, f>>"),
        ("type_before_false", r'''x' = 0 /\ y = "a" /\ x > 1 /\ UNCHANGED <<y, f>>'''),
        ("exists_counted", r"(\E i \in 0 .. 2 : i > 0) /\ x' = 0 /\ UNCHANGED <<y, f>>"),
        ("exists_error", r"(\E i \in 0 .. 1 : i = 0 \/ i \in 3) /\ x' = 0 /\ UNCHANGED <<y, f>>"),
        ("let_counted", r"(LET P == \E i \in 0 .. 1 : i >= 0 IN P) /\ x' = 1 /\ y' = 0 /\ f' = [f EXCEPT ![1] = 1]"),
        ("argument_counted", r"Same(\E i \in 0 .. 1 : i >= 0) /\ x' = 1 /\ y' = 0 /\ f' = [f EXCEPT ![1] = 1]"),
        ("argument_error", r"Same(x = 0 \/ g[x] > 1) /\ y = 9 /\ x' = 0 /\ UNCHANGED <<y, f>>"),
        ("leading_error", r"((f[1] >= 0 \/ g[x] > 1) /\ f[2] = 1 /\ x' = 0 /\ UNCHANGED <<y, f>>) \/ (f[1] = 0 /\ x' = 0 /\ y' = 0 /\ f' = [f EXCEPT ![1] = 1])"),
        ("guard_error_first", r"f[x + 3] = 0 /\ x = 9 /\ x' = 0 /\ UNCHANGED <<y, f>>"),
    ]
    return [
        SpecCase(
            f"action_order_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y, f\ng == [i \\in 1 .. 2 |-> i]\nSame(k) == k\nInit == x = 0 /\\ y = 0 /\\ f = [i \\in 0 .. 2 |-> 0]\nNext == {action}\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        for name, action in actions
    ] + [
        SpecCase(
            "action_order_operator_assigns",
            '---- MODULE Spec ----\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nSet(v, w) == v = w\nNext == (y = 0 \\/ y = "a") /\\ x = 2 /\\ Set(x\', 0) /\\ UNCHANGED y\n====\n',
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "action_order_parameter_unchanged",
            '---- MODULE Spec ----\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nSet(v, w) == v\' = w\nNext == ((x\' = 1 /\\ x = 0) \\/ (Set(y, "a") /\\ x\' = 2 /\\ FALSE)) /\\ UNCHANGED y\n====\n',
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        ),
        SpecCase(
            "action_order_later_unchanged",
            '---- MODULE Spec ----\nVARIABLES x, y\nInit == x = 0 /\\ y = 0\nNext == ((x\' = 1 /\\ y\' = 1 /\\ "a" = 1) \\/ (x\' = 2 /\\ y\' = 0)) /\\ UNCHANGED y\n====\n',
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
    ]


def evaluated_part_cases() -> list[SpecCase]:
    """Parts that TLC evaluates although the result does not depend on them."""
    conditions = [
        ("union_kinds", r'{} \subseteq UNION {{x}, {"a"}}'),
        ("union_infinite", r"x \in UNION {Nat, {5}}"),
        ("union_model", r"m \in UNION {{m}, 0 .. 3}"),
        ("cup_listed_first", r'x \in Nat \cup {"a"}'),
        ("cup_model", r"x \in Nat \cup {m}"),
        ("domain", r"DOMAIN [i \in 1 .. 3 |-> 1 \div x] = 1 .. 3"),
        ("union_int", r"x \in UNION {Int, Nat}"),
        ("union_infinite_unread", r"{} \subseteq UNION {Nat, {5}}"),
        ("union_interval", r'x \in UNION {1 .. 5000, {"a"}}'),
        ("union_nested", r'{1} \in UNION {{{1}}, {{"a"}}}'),
        ("cap_unlisted", r"{} \subseteq ((SUBSET {x}) \cap STRING)"),
        ("domain_powerset", r"{} \subseteq DOMAIN [t \in SUBSET {1} |-> 1 \div x]"),
        ("domain_union", r"{} \subseteq DOMAIN [i \in UNION {1 .. 1, 2 .. 2} |-> 1 \div x]"),
        ("domain_mixed", r"{} \subseteq DOMAIN [i \in 1 .. 2, t \in SUBSET {1} |-> 1 \div x]"),
        ("domain_filter", r"{} \subseteq DOMAIN [i \in {j \in 1 .. 2 : j > 0} |-> 1 \div x]"),
        ("domain_large", r"<<1, 1>> \in DOMAIN [p \in (1 .. 50000) \X (1 .. 50000) |-> 0]"),
        ("choose_filtered", r"(CHOOSE t \in {u \in SUBSET {1, 2, 3} : x = 0} : t = {1, 2} \/ t = {3}) = {3}"),
        ("choose_constant", r"(CHOOSE t \in {u \in SUBSET {1, 2, 3} : u = {1, 2} \/ u = {3}} : x = x) = {3}"),
        ("domain_record", r'DOMAIN [a |-> [i \in {1} |-> 1 \div x]] = {"a"}'),
        ("domain_except", r"DOMAIN [[i \in 1 .. 2 |-> 1 \div (x + i - 2)] EXCEPT ![1] = 5] = 1 .. 2"),
        ("domain_same_value", r"1 \in DOMAIN [i \in 1 .. 20000000 |-> 1 \div (x + 1)]"),
        ("union_overflow", r"{} \in UNION {{x}, SUBSET (1 .. 31)}"),
        ("union_too_large", r"1 \notin UNION {{x}, [1 .. 100 -> 0 .. 1]}"),
        ("union_nested_early", r"LET w == {1} \cup {p \in UNION {1 .. 60} : (LET u == {p} \cup {q \in UNION {1 .. 30000} : q # x} IN p \in u) /\ x < 1} IN 1 \in w"),
        ("union_repeated", r"\A i \in 1 .. 200 : <<1, 1>> \in ({<<1, 1>>} \cup {p \in (1 .. 1000) \X (1 .. 1000) : TRUE})"),
        ("union_filter", r'<<"q", x>> \notin ({p \in {0} \X {0} : FALSE} \cup {<<0>>})'),
        ("domain_pattern", r"DOMAIN [<<a, b>> \in 1 .. 70000 |-> a] # {}"),
        ("domain_recursive", r"LET f[i \in 1 .. 3] == IF i = 1 THEN 1 ELSE f[1] + 1 \div x IN DOMAIN f = 1 .. 3"),
    ]
    return [
        SpecCase(
            f"evaluated_part_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLE x\nInit == x = 0\nNext == (({condition}) \\/ x = 0) /\\ x' = 1\n====\n",
            "CONSTANT m = m\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        for name, condition in conditions
    ]


def typed_kind_cases() -> list[SpecCase]:
    """Items that TLC cannot convert, in specifications for the typed engine."""
    tests = [
        ("wide", 5000, r"UNION {{0}, [a : {}]}"),
        ("filter", 2, r"{y \in {0} \cup [a : {}] : y = 0}"),
    ]
    return [
        SpecCase(
            f"typed_kind_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < {most} /\\ (x = 0 \\/ x \\notin {items}) /\\ x' = x + 1\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        for name, most, items in tests
    ]


def initial_count_cases() -> list[SpecCase]:
    """How often TLC generates an initial state."""
    inits = [
        ("complete", r"x = 0 /\ (TRUE \/ TRUE)"),
        ("incomplete", r"(TRUE \/ TRUE) /\ x = 0"),
        ("complete_exists", r"x \in 0 .. 1 /\ (\E i \in 0 .. 3 : i < 2)"),
        ("union_intervals", r"x \in UNION {0 .. 1, 1 .. 2}"),
        ("union_listed", r"x \in UNION {{0, 1}, {1, 2}}"),
        ("union_named", r"LET n == 0 u == UNION {n .. 1, 1 .. 2} IN x \in u"),
        ("union_long", r"x \in UNION (1 .. 100000000)"),
    ]
    return [
        SpecCase(
            f"initial_count_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == {init}\nNext == x' = x\n====\n",
            "INIT Init\nNEXT Next\n",
        )
        for name, init in inits
    ]


def string_order_cases() -> list[SpecCase]:
    """TLC interns the names of its trace module before the specification's."""
    sets = [
        ("trace_module", '"c", "d"'),
        ("parameter", '"q", "p"'),
        ("state", '"ready", "state", "level"'),
        ("own_first", '"y1", "x1", "z1"'),
        ("quoted", '"mine", "console", "Assertion failed"'),
    ]
    return [
        SpecCase(
            f"string_order_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, left\nInit == x = \"none\" /\\ left = {{{elements}}}\nNext == left # {{}} /\\ x' = (CHOOSE s \\in left : TRUE) /\\ left' = left \\ {{x'}}\nInv == x \\notin {{{elements.split(', ')[-1]}}} \\/ left = {{}}\n====\n",
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        for name, elements in sets
    ]


def reached_error_cases() -> list[SpecCase]:
    """Errors in a part that does not decide the result, reached at x = 2."""
    failing = "<<1, 1>>[x + 1]"
    conditions = [
        ("except_field", f"[[a |-> {failing}] EXCEPT !.a = 1].a = 1"),
        ("except_item", f"[<<{failing}>> EXCEPT ![1] = 2] = <<2>>"),
        ("except_twice", f"[[a |-> 0] EXCEPT !.a = {failing}, !.a = 1].a = 1"),
        ("record_set_interval", r'~([b |-> x] \in [a : 1 .. "a"])'),
        ("subset_interval", r'{} \subseteq 1 .. "a"'),
        ("subset_intersection", r'({x} \cap {}) \subseteq (Nat \cap {"a"})'),
        ("subset_union", r'({x} \cap {}) \subseteq ((0 .. 1) \cup {"a"})'),
        ("record_element", f"[a |-> 1, b |-> {failing}].a = 1"),
        ("set_element", f"2 \\in {{2, {failing}}}"),
        ("function_element", f"[i \\in 1 .. 2 |-> {failing}] # <<>>"),
    ]
    return [
        SpecCase(
            f"reached_error_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x < 3 /\\ ({condition}) /\\ x' = x + 1\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
        )
        for name, condition in conditions
    ]


def branching_cases() -> list[SpecCase]:
    """How often TLC generates a successor when a condition holds in many ways.

    Every disjunct and element counts until all variables have a value. What
    follows the last assignment is only tested.
    """
    actions = [
        ("exists", r"x < 2 /\ (\E w \in 0 .. 1 : TRUE) /\ x' = x + 1"),
        ("implies", r"x < 2 /\ (x < 1 => \E w \in 0 .. 1 : TRUE) /\ x' = x + 1"),
        ("implies_left", r"x < 2 /\ ((x < 1 \/ x < 2) => (x < 5 \/ x < 6)) /\ x' = x + 1"),
        ("equivalent", r"x < 2 /\ (x < 1 <=> \E w \in 0 .. 1 : x < 1) /\ x' = x + 1"),
        ("negated", r"x < 2 /\ ~(x < 1 /\ \E w \in 0 .. 1 : x = 1) /\ x' = x + 1"),
        ("case", r"CASE x < 2 -> (x < 5 \/ x < 6) /\ x' = x + 1 [] OTHER -> x' = 0"),
        ("operator", r"x < 2 /\ (LET P(a) == \E w \in 0 .. a : TRUE IN P(x)) /\ x' = x + 1"),
        ("applied", r"x < 2 /\ [i \in 0 .. 2 |-> \E w \in 0 .. 1 : TRUE][x] /\ x' = x + 1"),
        ("two_bounds", r"x < 2 /\ (\E v, w \in 0 .. 1 : v <= w) /\ x' = x + 1"),
        ("forall", r"x < 2 /\ (\A v \in 0 .. 1 : \E w \in 0 .. 1 : TRUE) /\ x' = x + 1"),
        ("forall_implies", r"x < 2 /\ (\A v \in 0 .. 1 : v = x => \E w \in 0 .. 2 : w > x) /\ x' = x + 1"),
        ("after_last", r"x' = 1 /\ x = 0 /\ (\E w \in 0 .. 3 : x = 0) /\ (x' = 1 \/ x' = 1)"),
        ("after_last_in_binder", r"\E v \in 0 .. 1 : x' = v /\ (\E w \in 0 .. 3 : w > v)"),
        ("repeated_union", r"x < 2 /\ (\E w \in UNION {0 .. 1, x .. 2} : x' = w)"),
        ("merged_union", r"x < 2 /\ x' \in {y \in (0 .. 1) \cup (x .. 2) : TRUE}"),
    ]
    return [
        SpecCase(
            f"branching_{name}",
            f"---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == {action}\n====\n",
            "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n",
            typed_count=name.startswith(("forall", "after_last")),
        )
        for name, action in actions
    ]


def repeated_element_cases() -> list[SpecCase]:
    """Sets such as {F(x) : x \\in S} where two elements of S have one image.

    TLC visits each distinct element once, whether it binds the element or
    builds a function, tuple or record from it.
    """
    halves = r"{Half(d) : d \in s}"
    sets = {
        "map": halves,
        "filter": rf"{{e \in {halves} : e >= 0}}",
        "pairs": rf"{{<<Half(x), Half(y)>> : x \in s, y \in s}}",
        "product": rf"{halves} \X {halves}",
        "records": f"[a : {halves}, b : {halves}]",
        "functions": f"[{halves} -> {halves}]",
        "subsets": f"SUBSET {halves}",
    }
    header = r"""EXTENDS Integers, FiniteSets
VARIABLES s, f
Half(i) == i \div 2
"""
    behaviors = {
        "init": ("s = {0, 1, 2, 3} /\\ f \\in @", "UNCHANGED <<s, f>>", "TRUE"),
        "next": (
            "s = {0, 1, 2, 3} /\\ f = {}",
            "\\/ s # {} /\\ s' = {} /\\ f' \\in @\n        \\/ s # {} /\\ s' = {} /\\ \\E e \\in @ : f' = {e}",
            "TRUE",
        ),
        "function": (
            "s = {} /\\ f = <<>>",
            "\\E k \\in 0 .. 3 \\ s : s' = s \\cup {k} /\\ f' = [e \\in @ |-> <<e>>]",
            "/\\ \\A e \\in DOMAIN f : f[e] = <<e>>\n       /\\ [e \\in @ |-> 1] \\in [@ -> {1}]"
            "\n       /\\ Cardinality({[e \\in @ |-> 1], [e \\in @ |-> 1]}) = 1",
        ),
    }
    return [
        SpecCase(
            f"repeated_{set_name}_{name}",
            (
                f"---- MODULE Spec ----\n{header}Init == {init}\nNext == {next_state}\n"
                f"Inv == {invariant}\n====\n"
            ).replace("@", f"({elements})"),
            "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
        )
        for set_name, elements in sets.items()
        for name, (init, next_state, invariant) in behaviors.items()
    ]


def generated_states(output: str) -> int | None:
    counts = re.findall(r"(\d+) states generated, \d+ distinct states found", output)
    return int(counts[-1]) if counts else None


def classify(returncode: int, output: str) -> tuple[str, int | None]:
    distinct = None
    m = re.findall(r"(\d+) states generated, (\d+) distinct states found", output)
    if m:
        distinct = int(m[-1][1])
    if returncode == 0:
        return ("pass", distinct)
    if returncode == 10:
        return ("assumption", distinct)
    if returncode == 11:
        return ("deadlock", distinct)
    if returncode == 12:
        return ("safety", distinct)
    if returncode == 13:
        return ("liveness", distinct)
    return (f"error({returncode})", distinct)


def run_one(case: SpecCase, java: str, jar: str, diodor: str) -> tuple[str, bool, str]:
    with tempfile.TemporaryDirectory(prefix="tla180_") as tmp:
        tla_path = os.path.join(tmp, "Spec.tla")
        cfg_path = os.path.join(tmp, "Spec.cfg")
        with open(tla_path, "w", encoding="utf-8") as f:
            f.write(case.tla)
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(case.cfg)

        tlc_meta = os.path.join(tmp, "tlc_meta")
        tlc_proc = subprocess.run(
            [
                java,
                "-XX:+UseParallelGC",
                "-cp",
                jar,
                "tlc2.TLC",
                "-workers",
                "2",
                "-cleanup",
                "-metadir",
                tlc_meta,
                "-config",
                cfg_path,
                tla_path,
            ],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=30,
        )
        results = []
        for typed in ("", "off"):
            rs_proc = subprocess.run(
                [diodor, "-workers", "2", "-config", cfg_path, tla_path],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=30,
                env={**os.environ, "DIODOR_TYPED": typed},
            )
            results.append(compare(case, tlc_proc, rs_proc, bool(typed)))
        return next((result for result in results if not result[1]), results[0])


def compare(
    case: SpecCase,
    tlc_proc: subprocess.CompletedProcess[str],
    rs_proc: subprocess.CompletedProcess[str],
    ordinary: bool,
) -> tuple[str, bool, str]:
    tlc_out = tlc_proc.stdout + "\n" + tlc_proc.stderr
    rs_out = rs_proc.stdout + "\n" + rs_proc.stderr
    tlc_v, tlc_d = classify(tlc_proc.returncode, tlc_out)
    rs_v, rs_d = classify(rs_proc.returncode, rs_out)

    if case.expect_reject:
        ok = tlc_proc.returncode != 0 and rs_proc.returncode != 0
        detail = f"TLC={tlc_v} diodor={rs_v}"
        return (case.name, ok, detail)

    if tlc_proc.returncode == 150:
        return (case.name, False, f"SPEC REJECTED BY TLC:\n{tlc_out[:800]}")

    if tlc_v != rs_v:
        return (
            case.name,
            False,
            f"VERDICT MISMATCH: TLC={tlc_v} (d={tlc_d}) vs diodor={rs_v} (d={rs_d})\nTLC:\n{tlc_out[:400]}\ndiodor:\n{rs_out[:400]}",
        )
    if tlc_v == "pass" and tlc_d != rs_d:
        return (
            case.name,
            False,
            f"DISTINCT MISMATCH: TLC={tlc_d} vs diodor={rs_d}",
        )
    tlc_g, rs_g = generated_states(tlc_out), generated_states(rs_out)
    if tlc_v == "pass" and tlc_g != rs_g and not (ordinary and case.typed_count):
        return (
            case.name,
            False,
            f"GENERATED MISMATCH: TLC={tlc_g} vs diodor={rs_g}",
        )
    return (case.name, True, f"{rs_v} (distinct={rs_d})")


def sha256_arg(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a 64-character hex SHA-256 digest")
    return value.lower()


def verify_sha256(jar: str, expected: str) -> None:
    h = hashlib.sha256()
    with open(jar, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise SystemExit(
            f"SHA-256 mismatch for {jar}: expected {expected}, got {actual}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Differential test diodor vs TLC v1.8.0")
    parser.add_argument("--java", default="/usr/bin/java", help="Path to real java binary")
    parser.add_argument("--jar", required=True, help="Path to tla2tools.jar (v1.8.0)")
    parser.add_argument("--diodor", required=True, help="Path to diodor binary")
    parser.add_argument(
        "--expected-sha256",
        type=sha256_arg,
        default=None,
        help="Verify tla2tools.jar against an expected 64-hex SHA-256 digest",
    )
    parser.add_argument("--jobs", type=int, default=4, help="Parallel spec workers")
    args = parser.parse_args()
    args.jar = os.path.abspath(args.jar)
    if os.path.sep in args.diodor or (os.path.altsep and os.path.altsep in args.diodor):
        args.diodor = os.path.abspath(args.diodor)
    if os.path.sep in args.java or (os.path.altsep and os.path.altsep in args.java):
        args.java = os.path.abspath(args.java)

    if args.expected_sha256 is not None:
        verify_sha256(args.jar, args.expected_sha256)

    cases = (
        curated_cases()
        + name_capture_cases()
        + user_symbol_cases()
        + bag_cases()
        + branching_cases()
        + reached_error_cases()
        + string_order_cases()
        + member_kind_cases()
        + stored_set_cases()
        + evaluated_part_cases()
        + typed_kind_cases()
        + stored_part_cases()
        + action_order_cases()
        + initial_count_cases()
        + repeated_element_cases()
        + generated_cases(32)
        + mixed_symmetry_cases(32)
    )
    t0 = time.monotonic()
    failures: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futs = [pool.submit(run_one, c, args.java, args.jar, args.diodor) for c in cases]
        for fut in concurrent.futures.as_completed(futs):
            name, ok, detail = fut.result()
            if not ok:
                failures.append((name, detail))
                print(f"FAIL {name}: {detail}")

    dt = time.monotonic() - t0
    passed = len(cases) - len(failures)
    print(
        f"TLC v1.8.0 differential: {passed}/{len(cases)} passed, {len(failures)} failed in {dt:.1f}s"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
