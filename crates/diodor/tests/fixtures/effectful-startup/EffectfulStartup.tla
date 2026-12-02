---- MODULE EffectfulStartup ----
EXTENDS Sequences, TLC
VARIABLE x
Before == PrintT("unused before")
ConstantString == Print("startup", "q" \o "Q")
After == PrintT("unused after")
Init == x = "0"
Next == IF x = "0"
        THEN x' = CHOOSE t \in {"v" \o x, ConstantString} : TRUE
        ELSE UNCHANGED x
FirstTransition == x = "0" \/ x = ConstantString
====
