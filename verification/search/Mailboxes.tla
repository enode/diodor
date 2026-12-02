----------------------------- MODULE Mailboxes -----------------------------
EXTENDS Naturals, Sequences
CONSTANTS Capacity, FailFirst
VARIABLE s
LenYounger == 3
Init == s = [sent |-> 0, received |-> 0, producing |-> TRUE,
             first |-> FALSE, committed |-> <<>>, status |-> "running"]

Publish ==
    /\ s.producing /\ s.sent < LenYounger
    /\ s.sent - s.received < Capacity
    /\ s' = [s EXCEPT !.sent = @ + 1]

FinishProducer ==
    /\ s.producing /\ s.sent = LenYounger
    /\ s' = [s EXCEPT !.producing = FALSE]

CommitFirst ==
    /\ ~s.first
    \* Fixture handshake: let the younger mailbox reach capacity first.
    /\ s.sent = Capacity
    /\ s' = [s EXCEPT !.first = TRUE, !.committed = Append(@, 0),
                       !.status = IF FailFirst THEN "violation" ELSE @,
                       !.producing = IF FailFirst THEN FALSE ELSE @]

CommitYounger ==
    /\ s.first /\ s.received < s.sent
    /\ s' = [s EXCEPT !.received = @ + 1, !.committed = Append(@, s.received+1)]

FinishSearch ==
    /\ s.first /\ ~s.producing /\ s.received = LenYounger
    /\ s' = [s EXCEPT !.status = "success"]

Next == IF s.status = "running"
        THEN Publish \/ FinishProducer \/ CommitFirst \/ CommitYounger \/ FinishSearch
        ELSE UNCHANGED s
Spec == Init /\ [][Next]_s /\ WF_s(Next)
EventuallySettles == <> (s.status # "running")

CapacityRespected == s.sent - s.received \in 0..Capacity
Prefix == s.committed = SubSeq(<<0,1,2,3>>,1,Len(s.committed))
Terminal ==
    /\ (s.status = "success" => (~FailFirst /\ ~s.producing
                                /\ s.received = LenYounger /\ s.committed = <<0,1,2,3>>))
    /\ (s.status = "violation" => (FailFirst /\ ~s.producing /\ s.sent = Capacity
                                  /\ s.received = 0 /\ s.committed = <<0>>))
=============================================================================
