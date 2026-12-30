//! Module scanning, body parsing, and source loading integration tests.

#![cfg(test)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use diodor_syntax::module::{
    Declaration, FactKind, LoadErrorKind, ModuleSource, SourceSet, Visibility, parse_module,
    scan_module,
};
use diodor_syntax::{DiagnosticKind, Span};

fn slice(source: &str, span: Span) -> &str {
    source
        .get(span.start.offset..span.end.offset)
        .expect("the span must be on UTF-8 boundaries")
}

#[test]
fn reads_declarations_in_source_order_with_absolute_spans() {
    let source = r#"\* MODULE Fake
---- MODULE Example ----
EXTENDS Naturals,
    Sequences
CONSTANT C, (* VARIABLE fake *) Op(_, _)
CONSTANTS D,
    Unary(_)
VARIABLE x
VARIABLES y,
    z
RECURSIVE Loop(_)
LOCAL Helper(F(_), n) == F(n)
Loop(n) ==
    IF n = 0 THEN "LOCAL Fake == END" ELSE Helper(Unary, n - 1)
ASSUMPTION Given == C = D
AXIOM D = D
THEOREM Claim == TRUE
====
"#;
    let module = parse_module(source).unwrap();
    assert_eq!(module.name.text, "Example");
    assert_eq!(
        slice(source, module.header_span),
        "---- MODULE Example ----"
    );
    assert_eq!(slice(source, module.end_span), "====");
    assert_eq!(
        module
            .extends
            .iter()
            .map(|name| name.text)
            .collect::<Vec<_>>(),
        ["Naturals", "Sequences"]
    );
    assert_eq!(
        module
            .symbols()
            .map(|symbol| (symbol.name.text, symbol.arity))
            .collect::<Vec<_>>(),
        [
            ("C", 0),
            ("Op", 2),
            ("D", 0),
            ("Unary", 1),
            ("x", 0),
            ("y", 0),
            ("z", 0),
            ("Helper", 2),
            ("Loop", 1),
            ("Given", 0),
            ("Claim", 0)
        ]
    );
    assert!(module.exports().all(|symbol| symbol.name.text != "Helper"));
    let Declaration::Recursive { symbols, .. } = &module.declarations[4] else {
        panic!("expected recursive declaration");
    };
    assert_eq!(symbols[0].arity, 1);
    let Declaration::Definition(helper) = &module.declarations[5] else {
        panic!("expected definition");
    };
    assert_eq!(helper.visibility, Visibility::Local);
    assert_eq!(helper.parameters[0].arity, 1);
    assert_eq!(helper.parameters[1].arity, 0);
    assert_eq!(slice(source, helper.span), "LOCAL Helper(F(_), n) == F(n)");
    assert_eq!(slice(source, helper.body_span), "F(n)");
    assert_eq!(helper.body.span, helper.body_span);
    let Declaration::Fact(fact) = &module.declarations[7] else {
        panic!("expected fact");
    };
    assert_eq!(fact.kind, FactKind::Assumption);
    assert_eq!(fact.label.unwrap().text, "Given");
    assert_eq!(slice(source, fact.body_span), "C = D");
}

#[test]
fn nested_let_and_signature_like_literals_stay_in_the_body() {
    let source = r#"---- MODULE Nested ----
Outer ==
LET First(x) == LET
  Inner(y) == y
  Other == "MODULE Foo ==== ASSUME X == x"
IN Inner(x)
    LOCAL Second == First(3)
IN Second
Next(a) == a
Field == r.ASSUME
ASSUME Next("VARIABLES w") = "RECURSIVE"
====
"#;
    let structure = scan_module(source).unwrap();
    assert_eq!(structure.module().declarations.len(), 4);
    let Declaration::Definition(outer) = &structure.module().declarations[0] else {
        panic!("expected definition");
    };
    assert!(slice(source, outer.body_span).ends_with("IN Second"));
    let bodies: Vec<_> = structure.parse_bodies().collect();
    assert_eq!(bodies.len(), 4);
    let first_error = bodies.iter().find_map(|(_, result)| result.as_ref().err());
    match first_error {
        Some(error) => assert_eq!(parse_module(source).unwrap_err(), *error),
        None => {
            parse_module(source).expect("the complete module should parse with no body errors");
        }
    }
}

#[test]
fn keeps_inline_and_multiline_definitions_separate() {
    let source = "---- MODULE Adjacent ----\r\nFirst == (* é *) 1 Second(\r\n x, F(_, _)\r\n) ==\r\n\t/\\ F(x, x)\r\n\t/\\ TRUE\r\n====";
    let module = parse_module(source).unwrap();
    assert_eq!(module.declarations.len(), 2);
    assert_eq!(
        slice(source, module.declarations[0].span()),
        "First == (* é *) 1"
    );
    let Declaration::Definition(second) = &module.declarations[1] else {
        panic!("expected definition");
    };
    assert_eq!(second.parameters[1].arity, 2);
    assert_eq!(
        (second.body.span.start.line, second.body.span.start.column),
        (5, 9)
    );
    assert_eq!(slice(source, second.body_span), "/\\ F(x, x)\r\n\t/\\ TRUE");
}

#[test]
fn semantic_parse_requires_complete_consumption() {
    let source = "---- MODULE Strict ----\r\nGood == 1\r\nBad == 2 leftover\r\n====";
    let structure = scan_module(source).unwrap();
    let mut bodies = structure.parse_bodies();
    bodies
        .next()
        .unwrap()
        .1
        .expect("the first body should parse");
    let (_, error) = bodies.next().unwrap();
    let error = error.unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::TrailingToken);
    assert_eq!(slice(source, error.span), "leftover");
    assert_eq!((error.span.start.line, error.span.start.column), (3, 10));
    assert_eq!(parse_module(source).unwrap_err(), error);
    scan_module("---- MODULE Strict ----\nBad ==\n====").expect_err("the body is missing");
    scan_module("---- MODULE Strict ----\nGood == 1")
        .expect_err("the module terminator is missing");
}

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "diodor-syntax-modules-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, body: &str) {
        fs::write(self.0.join(format!("{name}.tla")), body).unwrap();
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.0));
    }
}

#[test]
fn loads_owned_sources_in_dependency_order_and_keeps_local_exports_private() {
    let dir = Directory::new();
    dir.write(
        "Root",
        "---- MODULE Root ----\nEXTENDS Left, Right\nTop == Public\n====",
    );
    dir.write(
        "Left",
        "---- MODULE Left ----\nEXTENDS Shared, Naturals\n====",
    );
    dir.write("Right", "---- MODULE Right ----\nEXTENDS Shared\n====");
    dir.write(
        "Shared",
        "---- MODULE Shared ----\nLOCAL Hidden == 1\nPublic == Hidden\n====",
    );
    let sources = SourceSet::load(&dir.0, "Root").unwrap();
    assert_eq!(
        sources
            .modules()
            .iter()
            .map(ModuleSource::name)
            .collect::<Vec<_>>(),
        ["Shared", "Left", "Right", "Root"]
    );
    assert_eq!(sources.standard_modules(), ["Naturals"]);
    drop(dir);
    let shared = sources.get("Shared").unwrap().parse().unwrap();
    assert!(shared.symbols().any(|symbol| symbol.name.text == "Hidden"));
    assert_eq!(
        shared
            .exports()
            .map(|symbol| symbol.name.text)
            .collect::<Vec<_>>(),
        ["Public"]
    );
}

#[test]
fn reports_missing_cycles_name_mismatches_and_ambiguous_imports() {
    let dir = Directory::new();
    assert!(matches!(
        SourceSet::load(&dir.0, "../Root").unwrap_err().kind,
        LoadErrorKind::InvalidName { .. }
    ));
    dir.write("Root", "---- MODULE Root ----\nEXTENDS Dep\n====");
    let missing = SourceSet::load(&dir.0, "Root").unwrap_err();
    assert!(matches!(missing.kind, LoadErrorKind::MissingModule { .. }));
    assert_eq!(missing.span.unwrap().start.column, 9);
    dir.write("Dep", "---- MODULE Dep ----\nEXTENDS Root\n====");
    assert!(matches!(
        SourceSet::load(&dir.0, "Root").unwrap_err().kind,
        LoadErrorKind::Cycle { .. }
    ));
    dir.write("Dep", "---- MODULE Other ----\n====");
    assert!(matches!(
        SourceSet::load(&dir.0, "Root").unwrap_err().kind,
        LoadErrorKind::NameMismatch { .. }
    ));
    dir.write("Dep", "---- MODULE Dep ----\nEXTENDS Naturals\n====");
    dir.write("Naturals", "---- MODULE Naturals ----\n====");
    assert!(matches!(
        SourceSet::load(&dir.0, "Root").unwrap_err().kind,
        LoadErrorKind::AmbiguousModule { .. }
    ));
}

#[test]
fn ignores_prose_before_header_and_after_footer_with_exact_spans() {
    let source = concat!(
        "Free-form prose with \"unclosed quote, (* unclosed comment, $invalid, --- 3 dashes\n",
        "\\* ---- MODULE CommentedOut ----\n",
        "not a header: ---- MODULE Inline ----\n",
        "---- MODULES NotKeyword ----\n",
        "\t---- MODULE Framed ----\r\n",
        "VARIABLE x\r\n",
        "Init == x = 1\r\n",
        "====\r\n",
        "Checked with TLC: | 3 | 1.3m | $invalid \"unclosed\n",
        "ImpliedAction == [Next]_vars\n",
        "========================================\n",
    );
    let module = parse_module(source).unwrap();
    assert_eq!(module.name.text, "Framed");
    assert_eq!(slice(source, module.header_span), "---- MODULE Framed ----");
    assert_eq!(
        (
            module.header_span.start.line,
            module.header_span.start.column
        ),
        (5, 9)
    );
    assert_eq!(slice(source, module.end_span), "====");
    assert_eq!(module.end_span.start.line, 8);
    assert_eq!(module.declarations.len(), 2);
    let Declaration::Definition(init) = &module.declarations[1] else {
        panic!("expected definition");
    };
    assert_eq!(init.name.text, "Init");
    assert_eq!((init.span.start.line, init.span.start.column), (7, 1));
    assert_eq!(slice(source, init.body_span), "x = 1");
}

#[test]
fn missing_module_header_returns_parse_error() {
    for source in [
        "",
        "Just prose without any header\n--- MODULE TooFewDashes ---\n====",
        "---- MODULES WrongKeyword ----\n====",
    ] {
        let error = parse_module(source).unwrap_err();
        assert_eq!(error.kind, DiagnosticKind::ExpectedToken);
        assert_eq!((error.span.start.line, error.span.start.column), (1, 1));
    }
}

#[test]
fn loads_sibling_and_nested_submodules_from_single_file_with_exact_spans() {
    let dir = Directory::new();
    let source = concat!(
        "Prose before primary module $unclosed \"\n",
        "---- MODULE Primary ----\n",
        "EXTENDS Naturals, Common\n",
        "----\n",
        "S == INSTANCE Sub WITH x <- 1\n",
        "Main == Helper + S!Val\n",
        "====\n",
        "Prose between modules (* unclosed comment\n",
        "---- MODULE Sub ----\n",
        "EXTENDS Common\n",
        "CONSTANT x\n",
        "Val == x + Helper\n",
        "====\n",
        "---- MODULE Common ----\n",
        "Helper == 42\n",
        "====\n",
        "Trailing prose after last module\n",
    );
    dir.write("Primary", source);
    let sources = SourceSet::load(&dir.0, "Primary").unwrap();
    assert_eq!(
        sources
            .modules()
            .iter()
            .map(ModuleSource::name)
            .collect::<Vec<_>>(),
        ["Common", "Sub", "Primary"]
    );
    assert_eq!(sources.root().name(), "Primary");
    assert_eq!(sources.standard_modules(), ["Naturals"]);

    let common = sources.get("Common").unwrap().parse().unwrap();
    assert_eq!(common.header_span.start.line, 14);
    let Declaration::Definition(helper) = &common.declarations[0] else {
        panic!("expected Helper definition");
    };
    assert_eq!(helper.span.start.line, 15);
    assert_eq!(
        slice(sources.get("Common").unwrap().text(), helper.body_span),
        "42"
    );

    let sub = sources.get("Sub").unwrap().parse().unwrap();
    assert_eq!(sub.header_span.start.line, 9);

    let nested_source = concat!(
        "---- MODULE Outer ----\n",
        "---- MODULE Inner ----\n",
        "K == 7\n",
        "====\n",
        "I == INSTANCE Inner\n",
        "Result == I!K\n",
        "====\n",
    );
    dir.write("Outer", nested_source);
    let nested = SourceSet::load(&dir.0, "Outer").unwrap();
    assert_eq!(
        nested
            .modules()
            .iter()
            .map(ModuleSource::name)
            .collect::<Vec<_>>(),
        ["Inner", "Outer"]
    );
    let inner = nested.get("Inner").unwrap().parse().unwrap();
    assert_eq!(inner.header_span.start.line, 2);
    let outer = nested.get("Outer").unwrap().parse().unwrap();
    assert_eq!(outer.declarations.len(), 2);
}

#[test]
fn parses_infix_operator_definitions_and_other_infix_expressions() {
    let source = concat!(
        "---- MODULE InfixDefs ----\n",
        "EXTENDS Naturals\n",
        "a \\preceq b == a <= b\n",
        "R ** T == R * T\n",
        "x & y == x + y\n",
        "B1 (-) B2 == B1 - B2\n",
        "Check == (1 \\preceq 2) /\\ (3 ** 4 = 12) /\\ (2 & 3 = 5) /\\ (5 (-) 2 = 3)\n",
        "====\n",
    );
    let module = parse_module(source).unwrap();
    let names: Vec<_> = module
        .declarations
        .iter()
        .filter_map(|decl| match decl {
            Declaration::Definition(def) => Some((def.name.text, def.parameters.len())),
            _ => None,
        })
        .collect();
    assert_eq!(
        names,
        vec![
            ("\\preceq", 2),
            ("**", 2),
            ("&", 2),
            ("(-)", 2),
            ("Check", 0),
        ]
    );
}

#[test]
fn parses_definitions_of_symbols_with_a_standard_meaning() {
    let source = concat!(
        "---- MODULE Own ----\n",
        "a + b == {a, b}\n",
        "a =< b == a = b\n",
        "a >= b == a = b\n",
        "s \\circ t == <<s, t>>\n",
        "a .. b == {a, b}\n",
        "a / b == <<a, b>>\n",
        "R^+ == R\n",
        "All(_ ## _, S, _^*) == \\A i \\in S : i ## i^*\n",
        "====\n",
    );
    let module = parse_module(source).unwrap();
    let names: Vec<_> = module
        .declarations
        .iter()
        .map(|decl| match decl {
            Declaration::Definition(def) => (
                def.name.text,
                def.parameters
                    .iter()
                    .map(|formal| (formal.name.text, formal.arity))
                    .collect::<Vec<_>>(),
            ),
            other => panic!("unexpected declaration {other:?}"),
        })
        .collect();
    let values = |a, b| vec![(a, 0), (b, 0)];
    assert_eq!(
        names,
        vec![
            ("+", values("a", "b")),
            ("\\leq", values("a", "b")),
            ("\\geq", values("a", "b")),
            ("\\o", values("s", "t")),
            ("..", values("a", "b")),
            ("/", values("a", "b")),
            ("^+", vec![("R", 0)]),
            ("All", vec![("##", 2), ("S", 0), ("^*", 1)]),
        ]
    );
}

#[test]
fn predefined_symbols_cannot_be_defined_by_a_module() {
    for symbol in [
        "=",
        "#",
        "\\in",
        "\\notin",
        "\\cup",
        "\\cap",
        "\\",
        "\\subseteq",
        "/\\",
        "\\/",
        "=>",
        "<=>",
        "~>",
        "\\X",
    ] {
        let source = format!("---- MODULE Own ----\na {symbol} b == TRUE\n====\n");
        assert!(parse_module(&source).is_err(), "{symbol}");
    }
}
