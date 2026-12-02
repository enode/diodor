---- MODULE RecordUnionEdgeCheck ----
EXTENDS Integers, TLC
VARIABLE x
Init == x = 0
Next == x' = x

\* 1. Incomparable field domains (shallow vs deep SetOfRcdsValue.normalize)
IncompHit   == [a |-> 1] \in ({} \cup [a : {1, "a"}])                     \* expect TRUE if shallow
IncompSkip  == [a |-> 99, b |-> 1] \in ({} \cup [a : 1..2, b : {1, "a"}]) \* expect FALSE if shallow
IncompErr   == [a |-> 2] \in ({} \cup [a : {1, "a"}])                     \* expect runtime error

\* 2. Equal-length different field names & normalized field ordering
DiffNamesErr == [a |-> "bad", c |-> 1] \in ({} \cup [a : 1..2, b : 1..2]) \* error (1-loop) vs FALSE (2-loop)
RevDeclOrder == [a |-> "bad", c |-> 1] \in ([b : 1..2, a : 1..2] \cup {}) \* same as DiffNamesErr ("a" interned before "b")
NameFirstMis == [b |-> "bad", c |-> 1] \in ({} \cup [a : 1..2, b : 1..2]) \* expect FALSE ("a" /= "b" at i=0)

\* 3. Reverse-orientation incompatible singleton & late-fallback single-evaluation effects
RevIncompSing == [a |-> 1] \in ([a : 1..2] \cup {1})                      \* expect runtime error (singleton probed first)
FallbackOnce  == [a |-> 1, b |-> <<1, 2>>] \in
                   ([a : Print("d", 1..1), b : {1} \X {2}]
                    \cup {Print("s", [a |-> 0, b |-> <<1, 2>>])})         \* expect TRUE; prints "d" then "s" once each
====
