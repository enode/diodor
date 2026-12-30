//! The standard `Bags` module, written in TLA+ so that its operators resolve,
//! evaluate and compile like the specification's own.

use diodor_syntax::module::{Declaration, Module, parse_module};

/// Where TLC rejects an argument that is not a bag, `NoBag` has no value.
static SOURCE: &str = r"---- MODULE Bags ----
LOCAL INSTANCE Naturals

IsABag(B) == B \in [DOMAIN B -> Nat \ {0}]

BagToSet(B) == DOMAIN B
SetToBag(S) == [e \in S |-> 1]
EmptyBag == SetToBag({})
BagIn(e, B) == e \in DOMAIN B
CopiesIn(e, B) == IF e \in DOMAIN B THEN B[e] ELSE 0

RECURSIVE Sum(_, _)
LOCAL Sum(f, S) ==
  IF S = {} THEN 0
  ELSE LET x == CHOOSE x \in S : TRUE IN f[x] + Sum(f, S \ {x})

LOCAL NoBag == CHOOSE bag \in {} : TRUE
BagCardinality(B) == IF IsABag(B) THEN Sum(B, DOMAIN B) ELSE NoBag

B1 (+) B2 ==
  IF IsABag(B1) /\ IsABag(B2)
  THEN [e \in DOMAIN B1 \cup DOMAIN B2 |-> CopiesIn(e, B1) + CopiesIn(e, B2)]
  ELSE NoBag
B1 (-) B2 ==
  [e \in {d \in DOMAIN B1 : B1[d] - CopiesIn(d, B2) > 0} |-> B1[e] - CopiesIn(e, B2)]
B1 \sqsubseteq B2 == \A e \in DOMAIN B1 : B1[e] \leq CopiesIn(e, B2)

RECURSIVE Copies(_, _)
LOCAL Copies(e, S) ==
  IF S = {} THEN 0
  ELSE LET B == CHOOSE B \in S : TRUE IN CopiesIn(e, B) + Copies(e, S \ {B})
BagUnion(S) == [e \in UNION {DOMAIN B : B \in S} |-> Copies(e, S)]

BagOfAll(F(_), B) ==
  [e \in {F(d) : d \in DOMAIN B} |-> Sum(B, {d \in DOMAIN B : F(d) = e})]

RECURSIVE SubBags(_, _)
LOCAL SubBags(B, S) ==
  IF S = {} THEN {EmptyBag}
  ELSE LET x == CHOOSE x \in S : TRUE
           rest == SubBags(B, S \ {x})
       IN rest \cup {[y \in DOMAIN bag \cup {x} |-> IF y = x THEN n ELSE bag[y]] :
                       bag \in rest, n \in 1 .. B[x]}
SubBag(B) == SubBags(B, DOMAIN B)
====
";

/// Supply the standard modules that are written in TLA+ to a parsed closure
/// that imports them. The closure keeps its own module of the same name, which
/// [`Program::check`](crate::Program::check) reports as ambiguous.
pub fn add_embedded_modules(modules: &mut Vec<Module<'_>>) {
    let imported = modules.iter().any(|module| {
        module.extends.iter().any(|name| name.text == "Bags")
            || module.declarations.iter().any(|declaration| {
                matches!(declaration, Declaration::Instance { module, .. } if module.text == "Bags")
            })
    });
    if imported
        && !modules.iter().any(|module| module.name.text == "Bags")
        && let Ok(bags) = parse_module(SOURCE)
    {
        modules.push(bags);
    }
}

/// Whether `module` is the embedded one rather than a file with the same name.
pub(crate) fn is_embedded(module: &Module<'_>) -> bool {
    SOURCE
        .as_bytes()
        .as_ptr_range()
        .contains(&module.name.text.as_ptr())
}

#[cfg(test)]
mod tests {
    #[test]
    fn embedded_source_parses() {
        let module = diodor_syntax::module::parse_module(super::SOURCE).unwrap();
        assert!(super::is_embedded(&module));
    }
}
