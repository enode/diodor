//! User definitions of symbols that also have a native meaning.

use diodor_model::{DeclarationKind, Model};
use diodor_syntax::{OperatorKind, TokenKind};

/// Whether the specification defines a symbol the fast paths evaluate natively,
/// such as its own `+` or `..`.
///
/// Symbols without a native meaning, such as `\preceq`, resolve to calls like
/// any named operator, so defining one does not affect the fast paths.
pub(crate) fn redefines_native_symbol(model: &Model<'_, '_, '_, '_>) -> bool {
    model
        .executable()
        .program()
        .declarations()
        .iter()
        .any(|decl| {
            decl.kind == DeclarationKind::Operator && decl.name.is_some_and(is_native_symbol)
        })
}

fn is_native_symbol(name: &str) -> bool {
    let is_symbol = name
        .chars()
        .next()
        .is_some_and(|ch| !ch.is_ascii_alphabetic() && ch != '_');
    is_symbol && !is_user_only_symbol(name)
}

/// Unrecognized text counts as native, which keeps the slower general path.
fn is_user_only_symbol(name: &str) -> bool {
    diodor_syntax::lex(name).is_ok_and(|tokens| {
        matches!(
            tokens.as_slice(),
            [symbol, end]
                if symbol.kind == TokenKind::Operator(OperatorKind::Other)
                    && end.kind == TokenKind::Eof
        )
    })
}

#[cfg(test)]
mod tests {
    use super::is_native_symbol;

    #[test]
    fn only_symbols_with_a_native_meaning_are_native() {
        for name in [
            "+",
            "-",
            "-.",
            "*",
            "/",
            "^",
            "%",
            "<",
            ">",
            r"\leq",
            r"\geq",
            r"\div",
            "..",
            r"\o",
            ":>",
            "@@",
            "$",
            "^+",
            "^*",
            "^#",
            r"\supseteq",
        ] {
            assert!(is_native_symbol(name), "{name}");
        }
        for name in [
            r"\preceq", r"\prec", r"\sqcup", "(+)", r"(\X)", "++", "**", "??", "|-", "&", "Add",
            "_x",
        ] {
            assert!(!is_native_symbol(name), "{name}");
        }
    }
}
