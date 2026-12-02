---- MODULE EventRing ----
EXTENDS Integers
CONSTANTS Size, Count, Broken
VARIABLE x

Init == x = 0
Advance == x' = (x + 1) % Size
Idle == UNCHANGED x
Next == Advance \/ Idle
Spec == Init /\ [][Next]_x /\ WF_x(Advance)

Quiet(e) == x + e < 2 * Size
Inserted(e) == x = e
Published(e) == e \notin Broken /\ x = (e + 1) % Size
Delivery(e) == (<>[]Quiet(e)) => (Inserted(e) ~> Published(e))
Whole == \A e \in 0..(Count-1) : Delivery(e)
Event0 == Delivery(0)
Event1 == Delivery(1)
Event2 == Delivery(2)
Event3 == Delivery(3)
====
