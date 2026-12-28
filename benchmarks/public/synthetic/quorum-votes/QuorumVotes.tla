----------------------------- MODULE QuorumVotes -----------------------------
(* A synthetic two-phase quorum vote used as a benchmark. Correct validators *)
(* notarize at most one block per slot, or time out, then finalize a block    *)
(* once it is notarized. Faulty validators send any well-formed vote. The     *)
(* message pool is a grow-only set of records, so set-of-record membership,   *)
(* filters, cardinality and symmetry reduction dominate the run.              *)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS Correct, Faulty, Blocks, MaxSlot, None

VARIABLES msgs, voted, finalized

vars == <<msgs, voted, finalized>>

Validators == Correct \cup Faulty
Slots == 1..MaxSlot
Kinds == {"notar", "final", "skip"}
Message == [kind : Kinds, from : Validators, slot : Slots, block : Blocks \cup {None}]

Voters(k, s, b) ==
  {m.from : m \in {x \in msgs : x.kind = k /\ x.slot = s /\ x.block = b}}

Quorum(voters) == 3 * Cardinality(voters) > 2 * Cardinality(Validators)

Notarized(s, b) == Quorum(Voters("notar", s, b))
Skipped(s) == Quorum(Voters("skip", s, None))
Ready(s) == s = 1 \/ Skipped(s - 1) \/ \E b \in Blocks : Notarized(s - 1, b)

Send(k, v, s, b) == msgs' = msgs \cup {[kind |-> k, from |-> v, slot |-> s, block |-> b]}

Init ==
  /\ msgs = {}
  /\ voted = [v \in Correct |-> [s \in Slots |-> "none"]]
  /\ finalized = [s \in Slots |-> {}]

Notarize(v, s, b) ==
  /\ voted[v][s] = "none"
  /\ Ready(s)
  /\ voted' = [voted EXCEPT ![v][s] = "notar"]
  /\ Send("notar", v, s, b)
  /\ UNCHANGED finalized

Timeout(v, s) ==
  /\ voted[v][s] = "none"
  /\ Ready(s)
  /\ voted' = [voted EXCEPT ![v][s] = "skip"]
  /\ Send("skip", v, s, None)
  /\ UNCHANGED finalized

Finalize(v, s, b) ==
  /\ voted[v][s] = "notar"
  /\ [kind |-> "notar", from |-> v, slot |-> s, block |-> b] \in msgs
  /\ Notarized(s, b)
  /\ voted' = [voted EXCEPT ![v][s] = "final"]
  /\ Send("final", v, s, b)
  /\ UNCHANGED finalized

Certify(s, b) ==
  /\ b \notin finalized[s]
  /\ Quorum(Voters("final", s, b))
  /\ finalized' = [finalized EXCEPT ![s] = @ \cup {b}]
  /\ UNCHANGED <<msgs, voted>>

Byzantine(v, k, s, b) ==
  /\ (k = "skip") <=> (b = None)
  /\ [kind |-> k, from |-> v, slot |-> s, block |-> b] \notin msgs
  /\ Send(k, v, s, b)
  /\ UNCHANGED <<voted, finalized>>

Next ==
  \/ \E v \in Correct, s \in Slots :
       \/ Timeout(v, s)
       \/ \E b \in Blocks : Notarize(v, s, b) \/ Finalize(v, s, b)
  \/ \E s \in Slots, b \in Blocks : Certify(s, b)
  \/ \E v \in Faulty, k \in Kinds, s \in Slots, b \in Blocks \cup {None} : Byzantine(v, k, s, b)

Spec == Init /\ [][Next]_vars

TypeOK ==
  /\ msgs \subseteq Message
  /\ voted \in [Correct -> [Slots -> {"none", "notar", "skip", "final"}]]
  /\ finalized \in [Slots -> SUBSET Blocks]

OneVotePerSlot ==
  \A x, y \in msgs :
    (/\ x.from \in Correct
     /\ x.from = y.from
     /\ x.slot = y.slot
     /\ x.kind = "notar"
     /\ y.kind \in {"notar", "skip"}) => x = y

Agreement == \A s \in Slots : Cardinality(finalized[s]) <= 1

NoSkipAfterFinal ==
  \A s \in Slots : finalized[s] # {} => ~Skipped(s)

Symmetry == Permutations(Correct) \cup Permutations(Faulty) \cup Permutations(Blocks)
=============================================================================
