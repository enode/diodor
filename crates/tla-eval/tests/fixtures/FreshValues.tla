---- MODULE FreshValues ----
EXTENDS Integers, TLC, Sequences, FiniteSets
Select == ((1 :> <<9, 7>>) @@ (1 :> <<0, 0>>))[1][2]
Sets == <<Cardinality(SUBSET {2, 1}), UNION {{2, 4}, {1, 2}},
          {2, 4} \cap {1, 2}, {2, 4} \ {2}, (4..8) \subseteq Int>>
SequenceProbe == <<Len(<<7, 9>>), Head("ab"), Tail(<<0, 8>>),
                   Append(<<1>>, 4), SubSeq(<<1, 3, 5>>, 2, 3)>>
====
