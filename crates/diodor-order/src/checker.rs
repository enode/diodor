//! Names that the model checker of TLC v1.8.0 interns, where they differ from
//! v1.7.4. The crate README says how they were collected.
//!
//! Two spaces or a line break separate the names in a table.

use crate::context::SymbolKind;

/// A module that comes with TLC but that no specification needs to name.
pub(crate) struct Module {
    pub(crate) instances: &'static [&'static str],
    pub(crate) syntax: &'static str,
    /// Text of its string literals, which the semantic phase interns.
    pub(crate) strings: &'static [&'static str],
    /// What it exports.
    pub(crate) symbols: &'static [(&'static str, SymbolKind)],
    /// Names of its Java overrides.
    pub(crate) overrides: &'static str,
}

pub(crate) fn names(table: &'static str) -> impl Iterator<Item = &'static str> {
    table.lines().flat_map(|line| line.split("  "))
}

pub(crate) fn module(name: &str) -> Option<&'static Module> {
    match name {
        TRACE_MODULE => Some(&TRACE),
        "TLCExt" => Some(&TLC_EXT),
        _ => None,
    }
}

/// The module that TLC adds last to what the root module extends, so that it
/// can write a trace.
pub(crate) const TRACE_MODULE: &str = "_TLCTrace";

/// Syntax classes of v1.7.4 that are gone.
pub(crate) const REMOVED_CLASSES: &[&str] = &["N_SetExcept", "N_SExceptSpec", "N_SFcnDecl"];

pub(crate) const GENERATOR_BOOTSTRAP: &str =
    "LAMBDA  $$InAssume  nullODN  nullOpArg  nullLabelNode";

pub(crate) const SEQUENCES_OVERRIDES: &[&str] = &["Insert", "Cons", "SelectInSeq"];

const TLC_EXT: Module = Module {
    instances: &["TLC", "Integers"],
    syntax: r#"------------------------------- MODULE  TLCExt  -------------------------------  LOCAL
INSTANCE  TLC  Integers
-----------------------------------------------------------------------------  AssertEq  (
a  ,  b  )  ==  IF  #  /=.  THEN  /\  PrintT  "Assertion failed"  =  =.  ELSE  AssertError
err  exp  LET  FailsEval  e  CHOOSE  \in  BOOLEAN  :  TRUE  TLCError  s  STRING  IN
Assert  TLCGetOrDefault  key  defaultVal  n  TLCGetAndSet  Op  _  val  oldVal  v  {  }
TLCSet  CounterExample  ToTrace  CE  TLCModelValue  str  ToString  TLCDefer  expression
TLCNoOp  PickSuccessor  bool  TLCCache  closure  TLCFP  var  i  Int  TLCEvalDefinition
definitionName
============================================================================"#,
    strings: &["Assertion failed"],
    symbols: &[],
    overrides: "getTrace  assertError  pickSuccessor  lassoOrdinal  tlcDefer  tlcNoOp  tlcModelValue  tlcEval2  tlcFingerprint  tlcDefByName  tlcGetOrDefault",
};

const TRACE: Module = Module {
    instances: &["TLC", "TLCExt", "Sequences", "Naturals"],
    syntax: r#"---------------------------- MODULE  _TLCTrace  ----------------------------  LOCAL
INSTANCE  TLC  TLCExt  Sequences  Naturals  _TLCTraceDeserialize  (  absoluteFilename  )
==  TRUE  _TLCTraceSerialize  val  ,
----------------------------------------------------------------------------  CONSTANT
_TLCTraceFile  _TLCTrace0  verbose  IF  CounterExample  state  .  =  {  }  \/  =.
"console"  \in  DOMAIN  /\  \in.  [  ]  \land.  FALSE  \lor.  THEN  ELSE  LET  trace
ToTrace  vars  UNION  i  :  IN  counterexample  |->  PrintT  "CounterExample written: "
\o  \o.  _TLCTraceSilent  _TLCTraceInputFile  _TLCTraceFileDeserialized  _TLCState
_TLCTraceLassoTarget  actions  "counterexample"  "action"  \E  e  3  1  <=  \leq.  CHOOSE
0  _TLCTraceConstraint  level  TLCGet  "level"  dump  "state"  "vars"  \A  pair  =>  v
\cap  \intersect.  2  =>.  _TLCTraceView  lassoTarget  <<  >>
============================================================================="#,
    strings: &[
        "console",
        "CounterExample written: ",
        "counterexample",
        "action",
        "level",
        "state",
        "vars",
    ],
    symbols: &[
        ("_TLCTraceFile", SymbolKind::Constant),
        ("_TLCTrace", SymbolKind::Operator),
        ("_TLCTraceInputFile", SymbolKind::Constant),
    ],
    overrides: "error  ioSerialize  ioDeserialize  tlcState",
};

/// What `TLCGet` accepts. The first action's name comes before these.
pub(crate) const STATISTICS: &str = r"exit  pause  config  spec  coverage  install  id  behavior  all  all:named  mode  deadlock
seed  fingerprint  worker  traces  depth  aril  sched  revision  timestamp  date  count
tag  calver  impliedinits  impliedactions  invariants  impliedtemporals  temporals  inits
variables  actionconstraints  constraints  stats  duration  generated  diameter  distinct
initial  queue  retries  distinctvalues  levelmean  levelvariance  bfs";

pub(crate) const BOOTSTRAP: &str = r"STRING  FALSE  TRUE  BOOLEAN  =  /=  .  '  \lnot  \neg  \land  \lor  \equiv  =>  SUBSET
UNION  DOMAIN  \subseteq  \in  \notin  \  \intersect  \union  \times  ~>  []  <>  ENABLED
UNCHANGED  \cdot  -+->  $AngleAct  $BoundedChoose  $BoundedExists  $BoundedForall
$CartesianProd  $Case  $ConjList  $DisjList  $Except  $FcnApply  $FcnConstructor
$IfThenElse  $NonRecursiveFcnSpec  $Pair  $RcdConstructor  $RcdSelect  $RecursiveFcnSpec
$Seq  $SetEnumerate  $SetOfAll  $SetOfFcns  $SetOfRcds  $SF  $SquareAct  $SubsetOf
$TemporalExists  $TemporalForall  $TemporalWhile  $Tuple  $UnboundedChoose
$UnboundedExists  $UnboundedForall  $WF  $Nop  $Qed  $Pfcase  $Have  $Take  $Pick
$Witness  $Suffices  ***I do not exist***  --TLA+ BUILTINS--  Formal_0  Formal_1  Formal_2
[  ^  /  *  -  -.  +  ^+  ^*  ^#  <  \leq  >  \geq  ...  ..  |  ||  &&  &  $$  $  ??  %%
%  ##  ++  --  **  //  ^^  @@  !!  |-  |=  -|  =|  <:  :>  :=  ::=  \oplus  \ominus  \odot
\oslash  \otimes  \uplus  \sqcap  \sqcup  \div  \wr  \star  \o  \bigcirc  \bullet  \prec
\succ  \preceq  \succeq  \sim  \simeq  \ll  \gg  \asymp  \subset  \supset  \supseteq
\approx  \cong  \sqsubset  \sqsubseteq  \sqsupset  \sqsupseteq  \doteq  \propto  ~  ¬  □
◇  /\  ∧  \/  ∨  <=>  ≡  ⇔  #  ≠  <=  =<  ≤  >=  ≥  \X  ×  \cap  ∩  \cup  ∪  \circ  ∘  (+)
⊕  (-)  ⊖  (.)  ⊙  (/)  ⊘  (\X)  ⊗  ≈  ≔  ≍  ◯  ⩴  ●  ⋅  ≅  ÷  ≐  ‥  …  ‼  ≫  ⇒  ∈  ⫤  ↝
≪  ⊣  ∉  ⇸  ≺  ⪯  ∝  ⁇  ⊨  ⊢  ∼  ≃  ⊓  ⊔  ⊏  ⊑  ⊐  ⊒  ⋆  ⊂  ⊆  ≻  ⪰  ⊃  ⊇  ⊎  ‖  ≀  ⁺  @";
