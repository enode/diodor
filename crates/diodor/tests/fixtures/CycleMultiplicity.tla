---- MODULE CycleMultiplicity ----
EXTENDS Integers
VARIABLES kind, cycle, x, lostCount
Init == /\ kind \in 0..2
        /\ cycle = TRUE
        /\ x = 0
        /\ lostCount = 0
ShapeCycle ==
  /\ cycle
  /\ \E fail \in BOOLEAN :
       LET want == LET k == kind IN /\ k # 0 /\ CASE k = 0 -> FALSE [] OTHER -> (k > 0 \/ k = 2)
           lockFree == kind = 2
           landed == want /\ ~fail /\ lockFree
           after == IF landed THEN 1 ELSE x
           lost == want /\ ~landed /\ after = x
       IN /\ fail => want
          /\ lostCount + (IF lost THEN 1 ELSE 0) <= 1
          /\ x' = after
          /\ lostCount' = lostCount + (IF lost THEN 1 ELSE 0)
  /\ cycle' = FALSE
  /\ UNCHANGED kind
Next == ShapeCycle
Keep == x = 0
Safe == (kind \in 0..2) /\ (lostCount \in 0..1) /\ (x \in 0..1)
====
