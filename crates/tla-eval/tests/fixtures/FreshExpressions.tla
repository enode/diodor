---- MODULE FreshExpressions ----
EXTENDS Integers, TLC
CONSTANT Offset
VARIABLE x
RECURSIVE Count(_), Loop
Bomb == 1 \div 0 = 0
Shift(a) == a + Offset
Read == x + Offset
ViaFormal(a) == a'
Apply(F(_), n) == F(n)
Count(n) == IF n = 0 THEN 0 ELSE 1 + Count(n - 1)
Loop == Loop
Lazy == <<IF PrintT("test") THEN Print("chosen", 41) ELSE Bomb,
          FALSE => Bomb, FALSE /\ Bomb, TRUE \/ Bomb,
          IF FALSE THEN PrintT("skipped") ELSE TRUE>>
Junction ==
    /\ PrintT("first")
    /\ FALSE
    /\ Bomb
Init == x = Shift(2)
Next == IF x = Shift(2)
        THEN x' = Shift(x) /\ Read' = x' + Offset /\ ViaFormal(x) = x'
        ELSE FALSE
Closure == Apply(Shift, 6)
====
