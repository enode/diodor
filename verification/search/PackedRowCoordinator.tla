---- MODULE PackedRowCoordinator ----
(* Formal model of diodor's packed parallel BFS coordinator:
   - Bounded ChunkRing with turn-gated slot reuse and shutdown signaling
   - Sharded PackedRowDedup (smallest (parent, seq) wins; larger duplicates drop)
   - Worker panic / early-stop shutdown without coordinator deadlock *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Workers,       \* e.g. {"w1", "w2"}
    NumParents,    \* e.g. 3 (parents 1..NumParents)
    NumStates,     \* e.g. 2 (candidate target states 1..NumStates)
    RingSlots      \* e.g. 1 or 2 (smaller than NumParents to force slot reuse!)

ASSUME NumParents \in Nat /\ NumParents >= 1
ASSUME NumStates \in Nat /\ NumStates >= 1
ASSUME RingSlots \in Nat /\ RingSlots >= 1

Parents == 1..NumParents
States == 1..NumStates
Slots == 0..(RingSlots - 1)
Turns == 0..(NumParents + RingSlots)

VARIABLES
    nextClaim,     \* Next parent index to claim (1..NumParents+1)
    coordHead,     \* Next parent index the coordinator expects to drain
    slotTurn,      \* [Slots -> Turns]: current active turn for each ring slot
    slotPhase,     \* [Slots -> {"Running", "Done", "Closed"}]
    slotEmitted,   \* [Slots -> SUBSET States]: winners emitted into slot
    shutdown,      \* BOOLEAN: ring closed by worker panic or coordinator abort
    workerState,   \* [Workers -> {"Idle", "Working", "Panicked", "Exited"}]
    workerParent,  \* [Workers -> 0..NumParents]: parent currently owned by worker
    dedupMin,      \* [States -> 0..NumParents]: 0 = unseen, else min winning parent
    committed      \* SUBSET States: states committed by coordinator

vars == <<nextClaim, coordHead, slotTurn, slotPhase, slotEmitted, shutdown,
          workerState, workerParent, dedupMin, committed>>

SlotOf(p) == (p - 1) % RingSlots
TurnOf(p) == p - 1

Init ==
    /\ nextClaim = 1
    /\ coordHead = 1
    /\ slotTurn = [s \in Slots |-> s]
    /\ slotPhase = [s \in Slots |-> "Running"]
    /\ slotEmitted = [s \in Slots |-> {}]
    /\ shutdown = FALSE
    /\ workerState = [w \in Workers |-> "Idle"]
    /\ workerParent = [w \in Workers |-> 0]
    /\ dedupMin = [st \in States |-> 0]
    /\ committed = {}

\* A worker claims the next parent if its ring slot is at the matching turn.
WorkerClaim(w) ==
    /\ workerState[w] = "Idle"
    /\ ~shutdown
    /\ nextClaim <= NumParents
    /\ LET p == nextClaim
           s == SlotOf(p)
       IN /\ slotTurn[s] = TurnOf(p)
          /\ slotPhase[s] = "Running"
          /\ nextClaim' = nextClaim + 1
          /\ workerState' = [workerState EXCEPT ![w] = "Working"]
          /\ workerParent' = [workerParent EXCEPT ![w] = p]
          /\ UNCHANGED <<coordHead, slotTurn, slotPhase, slotEmitted, shutdown,
                         dedupMin, committed>>

\* A working worker probes sharded PackedRowDedup for a target state.
\* Only if p <= dedupMin[st] (or unseen) does it emit a winner into its slot.
WorkerEmit(w, st) ==
    /\ workerState[w] = "Working"
    /\ ~shutdown
    /\ LET p == workerParent[w]
           s == SlotOf(p)
       IN /\ st \notin slotEmitted[s]
          /\ IF dedupMin[st] = 0 \/ p < dedupMin[st]
               THEN /\ dedupMin' = [dedupMin EXCEPT ![st] = p]
                    /\ slotEmitted' = [slotEmitted EXCEPT ![s] = @ \cup {st}]
               ELSE /\ UNCHANGED <<dedupMin, slotEmitted>>
          /\ UNCHANGED <<nextClaim, coordHead, slotTurn, slotPhase, shutdown,
                         workerState, workerParent, committed>>

\* A working worker finishes its parent and marks the slot Done (PACKED_PARENT_END_BIT).
WorkerFinish(w) ==
    /\ workerState[w] = "Working"
    /\ LET p == workerParent[w]
           s == SlotOf(p)
       IN /\ slotPhase' = [slotPhase EXCEPT ![s] = IF shutdown THEN "Closed" ELSE "Done"]
          /\ workerState' = [workerState EXCEPT ![w] = "Idle"]
          /\ workerParent' = [workerParent EXCEPT ![w] = 0]
          /\ UNCHANGED <<nextClaim, coordHead, slotTurn, slotEmitted, shutdown,
                         dedupMin, committed>>

\* A worker panics before or during publishing: closes all slots and sets shutdown.
WorkerPanic(w) ==
    /\ workerState[w] \in {"Idle", "Working"}
    /\ ~shutdown
    /\ shutdown' = TRUE
    /\ slotPhase' = [s \in Slots |-> "Closed"]
    /\ workerState' = [workerState EXCEPT ![w] = "Panicked"]
    /\ workerParent' = [workerParent EXCEPT ![w] = 0]
    /\ UNCHANGED <<nextClaim, coordHead, slotTurn, slotEmitted, dedupMin, committed>>

\* Workers exit cleanly once idle with no work left, or immediately on shutdown.
WorkerExit(w) ==
    /\ \/ (workerState[w] = "Idle" /\ nextClaim > NumParents)
       \/ (workerState[w] \in {"Idle", "Working"} /\ shutdown)
    /\ workerState' = [workerState EXCEPT ![w] = "Exited"]
    /\ workerParent' = [workerParent EXCEPT ![w] = 0]
    /\ UNCHANGED <<nextClaim, coordHead, slotTurn, slotPhase, slotEmitted, shutdown,
                   dedupMin, committed>>

\* Coordinator drains the current head slot once Done or shutdown/Closed,
\* commits winners, and advances the slot's turn (preserving Closed if shutdown!).
CoordDrain ==
    /\ coordHead <= NumParents
    /\ LET p == coordHead
           s == SlotOf(p)
       IN /\ slotTurn[s] = TurnOf(p)
          /\ (slotPhase[s] # "Running" \/ shutdown)
          /\ committed' = committed \cup slotEmitted[s]
          /\ slotEmitted' = [slotEmitted EXCEPT ![s] = {}]
          /\ slotTurn' = [slotTurn EXCEPT ![s] = @ + RingSlots]
          /\ slotPhase' = [slotPhase EXCEPT ![s] = IF shutdown THEN "Closed" ELSE "Running"]
          /\ coordHead' = coordHead + 1
          /\ UNCHANGED <<nextClaim, shutdown, workerState, workerParent, dedupMin>>

Terminated ==
    /\ coordHead > NumParents
    /\ \A w \in Workers : workerState[w] \in {"Exited", "Panicked"}

Next ==
    \/ \E w \in Workers :
         \/ WorkerClaim(w)
         \/ \E st \in States : WorkerEmit(w, st)
         \/ WorkerFinish(w)
         \/ WorkerPanic(w)
         \/ WorkerExit(w)
    \/ CoordDrain
    \/ (Terminated /\ UNCHANGED vars)

Spec == Init /\ [][Next]_vars

\* INVARIANTS
\* 1. Coordinator never deadlocks: if all workers are done/panicked and coordHead <= NumParents,
\*    CoordDrain MUST be enabled (guards against advance_turn resetting Closed->Running).
NoCoordinatorStall ==
    (\A w \in Workers : workerState[w] \in {"Exited", "Panicked"}) /\ coordHead <= NumParents
      => LET s == SlotOf(coordHead) IN (slotPhase[s] # "Running" \/ shutdown)

\* 2. Every state discovered in dedupMin is committed once the coordinator finishes without shutdown.
NoLostWinners ==
    (coordHead > NumParents /\ ~shutdown)
      => \A st \in States : (dedupMin[st] # 0) => (st \in committed)

\* 3. Coordinator never commits a state that was not discovered in dedupMin.
OnlyDiscoveredCommitted ==
    \A st \in committed : dedupMin[st] # 0

====
