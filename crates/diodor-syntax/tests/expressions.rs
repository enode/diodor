//! Expression parsing, precedence, and lexer span integration tests.

#![cfg(test)]

use diodor_syntax::{
    Cursor, DiagnosticKind, Expr, ExprKind, Lexer, OperatorKind, Position, TokenKind, lex,
    parse_expression, parse_expression_from,
};

fn shape(expr: &Expr<'_>) -> String {
    match &expr.kind {
        ExprKind::Identifier(text) | ExprKind::Integer(text) | ExprKind::Decimal(text) => {
            (*text).to_owned()
        }
        ExprKind::String(value) => format!("{value:?}"),
        ExprKind::Boolean(value) => if *value { "TRUE" } else { "FALSE" }.into(),
        ExprKind::Group(inner) => format!("(group {})", shape(inner)),
        ExprKind::Tuple(items) => format!("(tuple{})", shapes(items)),
        ExprKind::Set(items) => format!("(set{})", shapes(items)),
        ExprKind::Call { name, arguments } => format!("(call {}{})", name.text, shapes(arguments)),
        ExprKind::Index { target, arguments } => {
            format!("(index {}{})", shape(target), shapes(arguments))
        }
        ExprKind::Field { target, field } => format!("(. {} {})", shape(target), field.text),
        ExprKind::Prefix { operator, operand } | ExprKind::Postfix { operator, operand } => {
            format!("({} {})", operator.text, shape(operand))
        }
        ExprKind::Binary {
            left,
            operator,
            right,
        } => {
            format!("({} {} {})", operator.text, shape(left), shape(right))
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => format!(
            "(if {} {} {})",
            shape(condition),
            shape(then_branch),
            shape(else_branch)
        ),
        ExprKind::Junction { kind, items } => {
            let operands = items
                .iter()
                .map(|item| format!(" {}", shape(&item.operand)));
            format!("({kind:?}{})", operands.collect::<String>())
        }
        other => panic!("unexpected AST node {other:?}"),
    }
}

fn shapes(exprs: &[Expr<'_>]) -> String {
    let mut result = String::new();
    for expr in exprs {
        result.push(' ');
        result.push_str(&shape(expr));
    }
    result
}

#[test]
fn native_tree_controls() {
    // Expression trees transcribed from baseline/syntax-oracle.json. Keep group
    // nodes and the native order of the operator operands and junction items.
    for (source, expected) in [
        ("1 + 2 * 3 - 4", "(+ 1 (- (* 2 3) 4))"),
        ("20 - 6 - 3", "(- (- 20 6) 3)"),
        ("20 - (6 - 3)", "(- 20 (group (- 6 3)))"),
        ("-(2 + 3) * 4", "(- (* (group (+ 2 3)) 4))"),
        (
            r"(TRUE \/ (FALSE /\ FALSE)) => TRUE",
            r"(=> (group (\/ TRUE (group (/\ FALSE FALSE)))) TRUE)",
        ),
        (
            r"/\ a
  /\ \/ b
     \/ /\ c
        /\ d",
            "(And a (Or b (And c d)))",
        ),
        (
            r"\/ /\ a
     /\ b
  \/ /\ c
     /\ d",
            "(Or (And a b) (And c d))",
        ),
        (
            r"/\ IF a THEN b ELSE c
  /\ ~(a /\ b)",
            r"(And (if a b c) (~ (group (/\ a b))))",
        ),
        ("R.a[2]", "(index (. R a) 2)"),
        (
            "<< R, F[2], DOMAIN F, FT[<<1,2>>] >>",
            "(tuple R (index F 2) (DOMAIN F) (index FT (tuple 1 2)))",
        ),
        ("x' = 1 - x", "(= (' x) (- 1 x))"),
        ("Apply(Twice, 3)", "(call Apply Twice 3)"),
        // First-step capture and design-controls' number/effect cases.
        ("IF p = 1 THEN 2 ELSE 1", "(if (= p 1) 2 1)"),
        (
            r#"rowExists[t] \/ holder["ins:" \o t] = p"#,
            r#"(\/ (index rowExists t) (= (index holder (\o "ins:" t)) p))"#,
        ),
        (
            r"<<(-7) \div 2, (-7) % 2>>",
            r"(tuple (\div (group (- 7)) 2) (% (group (- 7)) 2))",
        ),
        ("TRUE = 1", "(= TRUE 1)"),
        ("2147483648", "2147483648"),
    ] {
        // The fixture module indents the opening junction by two spaces.
        let source = if source.contains('\n') {
            format!("  {source}")
        } else {
            source.to_owned()
        };
        let expr = parse_expression(&source).unwrap_or_else(|err| panic!("{source}: {err}"));
        assert_eq!(shape(&expr), expected, "{source}");
        assert_eq!(expr.span.end.offset, source.len(), "{source}");
    }
}

#[test]
fn ambiguity_is_checked_across_a_stronger_operator() {
    for (source, conflicting_token) in [
        (r"TRUE /\ FALSE \/ TRUE", r"\/"),
        (r"TRUE \/ FALSE /\ TRUE", r"/\"),
        ("1 = 1 = 1", "="),
        ("a = b + c = d", "="),
        ("a + b * c' % d", "%"),
        ("a % b * c + d", "+"),
        ("a - b * c % d", "%"),
        ("a % b * c - d", "-"),
        ("a * b / c", "/"),
        ("a / b * c", "*"),
        ("a $ b + c", "+"),
        ("a + b $ c", "$"),
        ("a => b => c", "=>"),
        (r"A \cup B \cap C", r"\cap"),
    ] {
        let error = parse_expression(source).unwrap_err();
        assert_eq!(
            error.kind,
            DiagnosticKind::PrecedenceConflict,
            "{source}: {error}"
        );
        assert_eq!(
            source
                .get(error.span.start.offset..error.span.end.offset)
                .expect("the diagnostic span must be on UTF-8 boundaries"),
            conflicting_token
        );
        assert!(error.related_span.is_some(), "{source}");
    }

    for (source, expected) in [
        ("a + (b * c' % d)", "(+ a (group (% (* b (' c)) d)))"),
        ("(a + b * c') % d", "(% (group (+ a (* b (' c)))) d)"),
        (r"a /\ b \land c", r"(\land (/\ a b) c)"),
        ("a => (b => c)", "(=> a (group (=> b c)))"),
        ("(a)", "(group a)"),
        ("(X)", "(group X)"),
    ] {
        assert_eq!(
            shape(&parse_expression(source).unwrap()),
            expected,
            "{source}"
        );
    }
}

#[test]
fn junctions_use_source_columns_across_delimiters_and_comments() {
    let aligned = "  /\\ TRUE\n  /\\ FALSE\n    \\/ TRUE";
    let shifted = "  /\\ TRUE\n /\\ FALSE\n    \\/ TRUE";
    assert_eq!(
        shape(&parse_expression(aligned).unwrap()),
        r"(And TRUE (\/ FALSE TRUE))"
    );
    assert_eq!(
        parse_expression(shifted).unwrap_err().kind,
        DiagnosticKind::PrecedenceConflict
    );

    let source = "  /\\ TRUE \\* ignore\n  (* outer\n    (* /\\ nested *)\n  *)\n  /\\ FALSE";
    let list = parse_expression(source).unwrap();
    let ExprKind::Junction { kind, items } = list.kind else {
        panic!("expected a junction")
    };
    assert_eq!(kind, OperatorKind::And);
    assert_eq!(items.len(), 2);
    assert_eq!(items[1].marker.text, r"/\");
    assert_eq!(
        (
            items[1].marker.span.start.line,
            items[1].marker.span.start.column
        ),
        (5, 3)
    );
    parse_expression("  /\\ (TRUE\n  /\\ FALSE)\n  /\\ TRUE")
        .expect_err("the aligned marker cannot occur inside the preceding operand's group");
    assert_eq!(
        shape(&parse_expression(r"F(/\ a, b)").unwrap()),
        "(call F (And a) b)"
    );
}

#[test]
fn parses_typed_atoms_applications_and_suffixes() {
    for (source, expected) in [
        ("TRUE(1)", "(call TRUE 1)"),
        (
            r#"F(<<>>, {}, "\n\"\\")"#,
            r#"(call F (tuple) (set) "\n\"\\")"#,
        ),
        (
            r"f[a, b].field[2]^+",
            "(^+ (index (. (index f a b) field) 2))",
        ),
        (r"\neg a \in 1..10", r"(\neg (\in a (.. 1 10)))"),
        (
            "x + IF p THEN F(1, 2) ELSE 3 + 4",
            "(+ x (if p (call F 1 2) (+ 3 4)))",
        ),
        ("IF p THEN IF q THEN 1 ELSE 2 ELSE 3", "(if p (if q 1 2) 3)"),
        (
            r"<<42, \h2A, 0.25, .125, 2fast>>",
            r"(tuple 42 \h2A 0.25 .125 2fast)",
        ),
    ] {
        assert_eq!(
            shape(&parse_expression(source).unwrap()),
            expected,
            "{source}"
        );
    }
}

#[test]
fn incomplete_unsupported_and_trailing_inputs_point_to_the_problem() {
    for (source, kind, offset) in [
        ("", DiagnosticKind::ExpectedExpression, 0),
        ("()", DiagnosticKind::ExpectedExpression, 1),
        ("(", DiagnosticKind::ExpectedExpression, 1),
        ("a +", DiagnosticKind::ExpectedExpression, 3),
        ("<<1, 2", DiagnosticKind::ExpectedToken, 6),
        ("(a", DiagnosticKind::ExpectedToken, 2),
        ("F()", DiagnosticKind::ExpectedExpression, 2),
        ("F(x,)", DiagnosticKind::ExpectedExpression, 4),
        ("f[]", DiagnosticKind::TrailingToken, 1),
        ("f[1,]", DiagnosticKind::ExpectedExpression, 4),
        ("{1,}", DiagnosticKind::ExpectedExpression, 3),
        ("f.", DiagnosticKind::ExpectedToken, 2),
        ("IF TRUE ELSE 1", DiagnosticKind::ExpectedToken, 8),
        ("IF TRUE THEN 1", DiagnosticKind::ExpectedToken, 14),
        (
            "IF TRUE THEN 1 ELSE",
            DiagnosticKind::ExpectedExpression,
            19,
        ),
        ("TRUE FALSE", DiagnosticKind::TrailingToken, 5),
        ("1)", DiagnosticKind::TrailingToken, 1),
        ("(F)(1)", DiagnosticKind::TrailingToken, 3),
        ("1 == 1", DiagnosticKind::TrailingToken, 2),
        ("LET K(x) == x", DiagnosticKind::ExpectedToken, 13),
        ("[x |-> 1,]", DiagnosticKind::ExpectedToken, 9),
        ("WF_vars()", DiagnosticKind::ExpectedExpression, 8),
        ("<<x>>_", DiagnosticKind::ExpectedExpression, 6),
        ("! y", DiagnosticKind::UnsupportedSyntax, 0),
    ] {
        let error = parse_expression(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error}");
        assert_eq!(error.span.start.offset, offset, "{source}: {error}");
    }
}

#[test]
fn lexer_spans_aliases_and_cursor_are_reusable() {
    let source = "(* outer (* inner *) *)\r\n\tα";
    let error = lex(source).unwrap_err();
    assert_eq!(error.kind, DiagnosticKind::InvalidCharacter);
    assert_eq!(
        error.span.start,
        Position {
            offset: source.find('α').unwrap(),
            line: 2,
            column: 9
        }
    );
    assert_eq!(error.span.end.offset, source.len());

    for (spellings, kind) in [
        (&[r"/\", r"\land"][..], OperatorKind::And),
        (&[r"\/", r"\lor"][..], OperatorKind::Or),
        (&["~", r"\lnot", r"\neg"][..], OperatorKind::Not),
        (&["#", "/="][..], OperatorKind::NotEqual),
        (&["<=", "=<", r"\leq"][..], OperatorKind::LessEqual),
        (&[">=", r"\geq"][..], OperatorKind::GreaterEqual),
        (&[r"\cap", r"\intersect"][..], OperatorKind::Intersect),
        (&[r"\cup", r"\union"][..], OperatorKind::Union),
        (&["<=>", r"\equiv"][..], OperatorKind::Equivalent),
    ] {
        for spelling in spellings {
            let tokens = lex(spelling).unwrap();
            assert_eq!(tokens[0].kind, TokenKind::Operator(kind), "{spelling}");
            assert_eq!(tokens[0].text, *spelling);
            assert_eq!(tokens[1].kind, TokenKind::Eof);
        }
    }

    let source = "F(x) \\* just trivia\r\n\t, next";
    let tokens = Lexer::new(source).collect::<Result<Vec<_>, _>>().unwrap();
    let mut cursor = Cursor::new(&tokens);
    let call = parse_expression_from(&mut cursor).unwrap();
    assert_eq!(shape(&call), "(call F x)");
    assert_eq!(
        call.span.start,
        Position {
            offset: 0,
            line: 1,
            column: 1
        }
    );
    assert_eq!(
        call.span.end,
        Position {
            offset: 4,
            line: 1,
            column: 5
        }
    );
    let comma = cursor.bump().unwrap();
    assert_eq!(comma.text, ",");
    assert_eq!(comma.span.start.line, 2);
    assert_eq!(comma.span.start.column, 9);
    assert_eq!(cursor.peek().unwrap().text, "next");
    assert_eq!(
        parse_expression_from(&mut cursor).unwrap().span.end.offset,
        source.len()
    );
    assert_eq!(cursor.peek().unwrap().kind, TokenKind::Eof);

    let native = "---- MODULE SyntaxFixture ----\nEXTENDS Integers\nArithmetic == 1 + 2 * 3 - 4";
    let tokens = lex(native).unwrap();
    let mut cursor = Cursor::new(&tokens);
    while cursor.bump().unwrap().text != "==" {}
    let tree = parse_expression_from(&mut cursor).unwrap();
    assert_eq!(
        tree.span.start,
        Position {
            offset: 62,
            line: 3,
            column: 15
        }
    );
    assert_eq!(
        tree.span.end,
        Position {
            offset: 75,
            line: 3,
            column: 28
        }
    );
}

#[test]
fn lexer_borrows_token_text_at_utf8_boundaries() {
    let source = "\"é\"\r\n\t.25\\hA";
    let tokens = lex(source).unwrap();
    let expected = [
        (TokenKind::String, "\"é\"", 0..4, 1, 1),
        (TokenKind::Decimal, ".25", 7..10, 2, 9),
        (TokenKind::Integer, r"\hA", 10..13, 2, 12),
        (TokenKind::Eof, "", 13..13, 2, 15),
    ];
    assert_eq!(
        tokens.len(),
        expected.len(),
        "one token per spelling plus EOF"
    );
    for (token, (kind, text, bytes, line, column)) in tokens.into_iter().zip(expected) {
        assert_eq!(token.kind, kind, "{text:?}");
        assert_eq!(token.text, text, "{kind:?}");
        assert_eq!(
            token.span.start.offset..token.span.end.offset,
            bytes,
            "{text:?}"
        );
        assert_eq!(
            (token.span.start.line, token.span.start.column),
            (line, column),
            "{text:?}"
        );
        assert!(
            std::ptr::eq(token.text, source.get(bytes).unwrap()),
            "{text:?} must borrow its source range"
        );
    }
}

#[test]
fn reports_lexical_failures_with_spans() {
    for (source, kind, offset) in [
        (
            "a (* outer (* inner *)",
            DiagnosticKind::UnterminatedComment,
            2,
        ),
        ("a *)", DiagnosticKind::UnmatchedCommentEnd, 2),
        ("\"text", DiagnosticKind::UnterminatedString, 0),
        ("\"a\nb\"", DiagnosticKind::UnterminatedString, 0),
        (r#""a\q""#, DiagnosticKind::InvalidEscape, 2),
        (r"a \mystery b", DiagnosticKind::UnknownOperator, 2),
    ] {
        let error = lex(source).unwrap_err();
        assert_eq!(error.kind, kind, "{source}: {error}");
        assert_eq!(error.span.start.offset, offset, "{source}: {error}");
        assert!(error.span.end.offset > offset);
    }
}
