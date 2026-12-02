------------------------- MODULE GuardedFairness -------------------------
EXTENDS Naturals, Sequences

CONSTANTS Mode, Fault
VARIABLES cycle, kind, fairInThen, inactive

\* Each state describes one lasso by the labels on its repeating positions.
\* Enabled labels apply at a position and taken labels to its outgoing edge.
\* We enumerate cycles of length 1, 2 or 3 with taken implying enabled.
\* The independent fact bit supplies a positive []<> fact conjunct. Setting
\* it everywhere to TRUE also covers having no extra conjunct.
\* Mode is fixed by the CFG. The passing CFGs exercise both guard outcomes.
\* Any suffix, including one starting in a finite prefix, eventually sees
\* every cycle position infinitely often. The prefix cannot affect recurrence.
\*
\* This checks bounded acceptance on supplied labels. Source resolution,
\* action enabledness and the rest of TLA+ liveness are outside the model.

Labels == {label \in [enabled : BOOLEAN, taken : BOOLEAN, fact : BOOLEAN] :
               label.taken => label.enabled}
Cycles == UNION {[1..n -> Labels] : n \in 1..3}
Kinds == {"WF", "SF"}

Init ==
    /\ cycle \in Cycles
    /\ kind \in Kinds
    /\ fairInThen \in BOOLEAN
    /\ inactive \in BOOLEAN

\* Hold the lasso description fixed while checking its acceptance.
Next == UNCHANGED <<cycle, kind, fairInThen, inactive>>

\* []<> p asks for a visit in every suffix. One lap starting at each
\* cycle position represents all the recurring suffixes.
EverySuffix(bits) ==
    \A start \in 1..Len(bits) :
        \E offset \in 0..(Len(bits) - 1) :
            bits[1 + ((start - 1 + offset) % Len(bits))]

DirectFairness(c, k) ==
    LET recurringTaken == EverySuffix([i \in DOMAIN c |-> c[i].taken])
    IN IF k = "WF"
       THEN (EverySuffix([i \in DOMAIN c |-> ~c[i].enabled]) \/ recurringTaken)
       ELSE (EverySuffix([i \in DOMAIN c |-> c[i].enabled]) => recurringTaken)

DirectFact(c) == EverySuffix([i \in DOMAIN c |-> c[i].fact])

DirectAcceptance(c, k, inThen, literal) ==
    LET fair == DirectFairness(c, k)
    IN /\ DirectFact(c)
       /\ IF inThen
          THEN IF literal
               THEN (IF Mode = "on" THEN fair ELSE TRUE)
               ELSE (IF Mode = "on" THEN fair ELSE FALSE)
          ELSE IF literal
               THEN (IF Mode = "on" THEN TRUE ELSE fair)
               ELSE (IF Mode = "on" THEN FALSE ELSE fair)

CycleFairness(c, k) ==
    LET someTaken == \E i \in DOMAIN c : c[i].taken
        allEnabled == \A i \in DOMAIN c : c[i].enabled
        someEnabled == \E i \in DOMAIN c : c[i].enabled
    IN someTaken \/ (IF k = "WF" /\ Fault # "weak-as-strong"
                     THEN ~allEnabled
                     ELSE ~someEnabled)

\* A selected fairness arm contributes its cycle condition. A selected
\* literal contributes its Boolean value alone.
ExtractedAcceptance(c, k, inThen, literal) ==
    LET fairSelected == (Mode = "on") = inThen
        useFairness == IF Fault = "flipped-guard" THEN ~fairSelected ELSE fairSelected
    IN /\ \E i \in DOMAIN c : c[i].fact
       /\ IF useFairness THEN CycleFairness(c, k) ELSE literal

AcceptanceAgrees ==
    DirectAcceptance(cycle, kind, fairInThen, inactive) =
        ExtractedAcceptance(cycle, kind, fairInThen, inactive)

\* For each active fairness kind, exercise acceptance and rejection while
\* the independent property holds, so the fairness check is observable.
ExercisesBothOutcomes ==
    \A k \in Kinds :
        LET accepts(c) == DirectAcceptance(c, k, Mode = "on", FALSE)
        IN /\ \E c \in Cycles : accepts(c)
           /\ \E c \in Cycles : DirectFact(c) /\ ~accepts(c)

\* Expected weak-as-strong counterexample (Mode = "on"). The loop repeats
\* enabled, disabled and never takes the action. WF accepts and SF rejects.
WeakAsStrongInit ==
    /\ cycle = <<[enabled |-> TRUE,  taken |-> FALSE, fact |-> TRUE],
                 [enabled |-> FALSE, taken |-> FALSE, fact |-> FALSE]>>
    /\ kind = "WF"
    /\ fairInThen = TRUE
    /\ inactive = TRUE

\* Expected flipped-guard counterexample (Mode = "off"). The guard selects
\* FALSE. Reversing its polarity selects SF, which accepts the disabled loop.
FlippedGuardInit ==
    /\ cycle = <<[enabled |-> FALSE, taken |-> FALSE, fact |-> TRUE]>>
    /\ kind = "SF"
    /\ fairInThen = TRUE
    /\ inactive = FALSE

=============================================================================
