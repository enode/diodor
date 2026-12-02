------------------------- MODULE SearchCoordinator -------------------------
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS Workers, Scenario, Fault
VARIABLE s

Vertices == 0..8
None == 9
Start == 0

\* Each sequence position is a raw provider callback. 0 emits duplicate 1
\* and rejected 8. Parent 2 later emits another 1, which is already known.
Streams == << <<1, 2, 1, 8>>, <<3, 5>>, <<4, 5, 6, 1>>, <<7>>,
              <<2>>, <<>>, <<>>, <<>>, <<>> >>
Raw(p) == Streams[p + 1]
Admit(t) == t # 8
Bad(p,t) ==
    CASE Scenario = "ties" -> t \in {5, 6, 7}
      [] Scenario = "short" -> t \in {6, 7}
      [] Scenario = "rejected" -> t = 8
      [] Scenario = "duplicate" -> p = 2 /\ t = 1
      [] OTHER -> FALSE

\* Independent reference. Enumerate bounded simple admitted paths by
\* level. Digits encode callback position and break ties lexicographically.
\* The reachable fixture has eight admitted vertices, so six extensions
\* already stabilize (checked by RefClosed).
StartPath == [nodes |-> <<Start>>, code |-> 0]
RECURSIVE Paths(_)
Paths(n) ==
    IF n = 0 THEN {StartPath}
    ELSE LET previous == Paths(n-1)
             shell == {p \in previous : Len(p.nodes) = n}
         IN previous \cup UNION {
            LET last == p.nodes[n]
            IN {[nodes |-> Append(p.nodes, Raw(last)[i]), code |-> p.code*10+i] :
                i \in {j \in 1..Len(Raw(last)) :
                    Admit(Raw(last)[j]) /\ Raw(last)[j] \notin {p.nodes[k] : k \in 1..n}}}
            : p \in shell}
RefPaths == Paths(6)
Target(p) == p.nodes[Len(p.nodes)]
Reachable == {Target(p) : p \in RefPaths}
RefOrder(a,b) == Len(a.nodes) < Len(b.nodes) \/ (Len(a.nodes) = Len(b.nodes) /\ a.code < b.code)
RefPath(v) ==
    LET choices == {p \in RefPaths : Target(p) = v}
    IN CHOOSE p \in choices : \A q \in choices : ~RefOrder(q,p)
RefDist(v) == Len(RefPath(v).nodes)-1
RefClosed == Paths(7) = RefPaths /\
    \A p \in Reachable : \A i \in 1..Len(Raw(p)) : Admit(Raw(p)[i]) => Raw(p)[i] \in Reachable

CallbackIds == UNION {{<<p,i>> : i \in 1..Len(Raw(p))} : p \in Reachable}
CBefore(a,b) == IF a[1] = b[1] THEN a[2] < b[2]
                ELSE RefOrder(RefPath(a[1]),RefPath(b[1]))
RefRank(e) == 1+Cardinality({a \in CallbackIds : CBefore(a,e)})
BadEdges == {e \in CallbackIds : Bad(e[1],Raw(e[1])[e[2]])}

\* discovered is ordered, ready fences pending witness-only insertions.
\* A window contains eligible unexpanded parents at one frozen level.
\* sent counts published callbacks, with Len+1 representing producer EOF.
\* cursor starts at 0 when the consumer dequeues a parent.
Init == s = [discovered |-> <<Start>>, ready |-> 1,
             depth |-> [p \in Vertices |-> 0], pred |-> [p \in Vertices |-> None],
             expanded |-> {}, window |-> {}, active |-> None,
             sent |-> [p \in Vertices |-> 0], cursor |-> 0,
             committed |-> <<>>, witness |-> <<>>, status |-> "running"]

Queued == {s.discovered[i] : i \in 1..s.ready} \ s.expanded
QueuePos(p) == CHOOSE i \in 1..s.ready : s.discovered[i] = p
First(ps) == CHOOSE p \in ps : \A q \in ps : QueuePos(p) <= QueuePos(q)
Last(ps) == CHOOSE p \in ps : \A q \in ps : QueuePos(p) >= QueuePos(q)
Open ==
    /\ s.window = {} /\ Queued # {}
    /\ LET first == First(Queued)
           layer == {p \in Queued : s.depth[p] = s.depth[first]}
           take == {p \in layer : Cardinality({q \in layer : QueuePos(q) <= QueuePos(p)}) <= Workers}
       IN s' = [s EXCEPT !.window = IF Fault = "lifo" THEN {IF Len(s.discovered) > 3 THEN Last(Queued) ELSE first} ELSE take]

Produce(p) ==
    /\ p \in s.window /\ s.sent[p] <= Len(Raw(p))
    /\ s' = [s EXCEPT !.sent[p] = @+1]
Dequeue(p) ==
    /\ s.active = None /\ p \in s.window
    /\ p = First(s.window) \/ (Fault = "out-of-order" /\ s.sent[p] > 0)
    /\ s' = [s EXCEPT !.active = p, !.cursor = 0]
RECURSIVE StoredPath(_, _)
StoredPath(pred,p) ==
    IF p = Start THEN <<Start>> ELSE Append(StoredPath(pred,pred[p]),p)
Commit ==
    /\ s.active # None
    /\ LET p == s.active
           i == s.cursor+1
       IN /\ i <= Len(Raw(p)) /\ i <= s.sent[p]
          /\ LET t == Raw(p)[i]
                 new == Admit(t) /\ t \notin {s.discovered[j] : j \in 1..Len(s.discovered)}
                 bad == Bad(p,t)
             IN s' = [s EXCEPT
                  !.cursor = i, !.committed = Append(@, <<p,i>>),
                  !.discovered = IF new THEN Append(@,t) ELSE @,
                  !.depth[t] = IF new THEN s.depth[p]+1 ELSE @,
                  !.pred[t] = IF new THEN p ELSE @,
                  !.witness = IF bad THEN Append(StoredPath(s.pred,p),t) ELSE @,
                  !.status = IF bad THEN "violation" ELSE @,
                  !.ready = IF new /\ ~bad THEN @+1 ELSE @]
FinishParent ==
    /\ s.active # None
    /\ LET p == s.active IN
       /\ s.cursor = Len(Raw(p)) /\ s.sent[p] = Len(Raw(p))+1
       /\ s' = [s EXCEPT !.expanded = @ \cup {p}, !.window = @ \ {p},
                          !.active = None, !.cursor = 0]
FinishSearch ==
    /\ (s.window = {} /\ Queued = {})
       \/ (Fault = "early" /\ s.active = None /\ s.window # {}
                            /\ s.sent[First(s.window)] = 0 /\ 1 \in s.expanded)
    /\ s' = [s EXCEPT !.status = "success"]
Next ==
    IF s.status # "running" THEN UNCHANGED s
    ELSE Open \/ (\E p \in s.window : Produce(p) \/ Dequeue(p))
         \/ Commit \/ FinishParent \/ FinishSearch

Spec == Init /\ [][Next]_s /\ WF_s(Next)
EventuallySettles == <> (s.status # "running")

ExactCommittedPrefix ==
    \A i \in 1..Len(s.committed) : RefRank(s.committed[i]) = i
NoEarlySuccess ==
    s.status = "success" => s.expanded = Reachable /\ Len(s.committed) = Cardinality(CallbackIds)
MinimalWitness ==
    s.status = "violation" =>
        LET e == s.committed[Len(s.committed)]
            p == e[1]
        IN /\ e \in BadEdges
           /\ s.witness = Append(RefPath(p).nodes,Raw(p)[e[2]])
           /\ \A b \in BadEdges : Len(s.witness)-1 <= RefDist(b[1])+1
StopAtFirstBad ==
    LET badCommitted == {i \in 1..Len(s.committed) : s.committed[i] \in BadEdges}
    IN IF s.status = "violation" THEN badCommitted = {Len(s.committed)}
       ELSE badCommitted = {}
ReadyAndDepth ==
    /\ Len(s.discovered) - s.ready \in 0..1
    /\ Len(s.discovered) > s.ready => s.status = "violation"
    /\ \A i \in 1..Len(s.discovered) :
         LET p == s.discovered[i] IN p \in Reachable /\ s.depth[p] = RefDist(p)
RawPrefixContainsAllKinds ==
    s.status = "success" =>
        <<0,4>> \in {s.committed[i] : i \in 1..Len(s.committed)}
        /\ <<0,3>> \in {s.committed[i] : i \in 1..Len(s.committed)}
=============================================================================
