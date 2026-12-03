use diodor_eval::StandardModule;
use diodor_syntax::OperatorKind;

/// Public operator signatures in the standard modules this frontend supports.
/// LOCAL standard INSTANCE declarations do not contribute to these lists.
pub(crate) fn exports(module: &str) -> Option<&'static [(&'static str, usize)]> {
    Some(match module {
        "" => &[("BOOLEAN", 0), ("STRING", 0)],
        "Naturals" => &[
            ("Nat", 0),
            ("+", 2),
            ("-", 2),
            ("*", 2),
            ("^", 2),
            ("<", 2),
            (">", 2),
            ("\\leq", 2),
            ("\\geq", 2),
            ("%", 2),
            ("\\div", 2),
            ("..", 2),
        ],
        "Integers" => &[("Int", 0), ("-.", 1)],
        "Sequences" => &[
            ("Seq", 1),
            ("Len", 1),
            ("\\o", 2),
            ("Append", 2),
            ("Head", 1),
            ("Tail", 1),
            ("SubSeq", 3),
            ("SelectSeq", 2),
        ],
        "FiniteSets" => &[("IsFiniteSet", 1), ("Cardinality", 1)],
        "Bags" => &[
            ("IsABag", 1),
            ("BagToSet", 1),
            ("SetToBag", 1),
            ("BagIn", 2),
            ("EmptyBag", 0),
            ("(+)", 2),
            ("(-)", 2),
            ("BagUnion", 1),
            ("\\sqsubseteq", 2),
            ("SubBag", 1),
            ("BagOfAll", 2),
            ("BagCardinality", 1),
            ("CopiesIn", 2),
        ],
        "TLC" => &[
            ("Print", 2),
            ("PrintT", 1),
            ("Assert", 2),
            ("JavaTime", 0),
            ("TLCGet", 1),
            ("TLCSet", 2),
            (":>", 2),
            ("@@", 2),
            ("Permutations", 1),
            ("SortSeq", 2),
            ("RandomElement", 1),
            ("Any", 0),
            ("ToString", 1),
            ("TLCEval", 1),
        ],
        _ => return None,
    })
}

pub(crate) fn evaluator_module(module: &str) -> Option<StandardModule> {
    Some(match module {
        "Naturals" => StandardModule::Naturals,
        "Integers" => StandardModule::Integers,
        "Sequences" => StandardModule::Sequences,
        "FiniteSets" => StandardModule::FiniteSets,
        "TLC" => StandardModule::Tlc,
        _ => return None,
    })
}

/// Canonical identities for syntax that requires a module export. The core
/// logical and set constructors have identities without any EXTENDS.
pub(crate) const fn imported(kind: OperatorKind, arity: usize) -> Option<&'static str> {
    Some(match kind {
        OperatorKind::Plus => "+",
        OperatorKind::Minus if arity == 1 => "-.",
        OperatorKind::Minus => "-",
        OperatorKind::Times => "*",
        OperatorKind::Power => "^",
        OperatorKind::Less => "<",
        OperatorKind::Greater => ">",
        OperatorKind::LessEqual => "\\leq",
        OperatorKind::GreaterEqual => "\\geq",
        OperatorKind::Remainder => "%",
        OperatorKind::IntegerDivide => "\\div",
        OperatorKind::Range => "..",
        OperatorKind::Concat => "\\o",
        OperatorKind::SingletonMapping => ":>",
        OperatorKind::Override => "@@",
        _ => return None,
    })
}

pub(crate) fn formal_arity(name: Option<&str>, index: usize) -> usize {
    match (name, index) {
        (Some("SelectSeq"), 1) | (Some("BagOfAll"), 0) => 1,
        (Some("SortSeq"), 1) => 2,
        _ => 0,
    }
}
