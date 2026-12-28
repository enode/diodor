//! Regression tests for syntax observed in the pinned native parser.

#![cfg(test)]

use std::process::Command;

use diodor_syntax::{DiagnosticKind, ExprKind, OperatorKind, parse_expression};

#[test]
fn native_operator_intervals_and_associativity() {
    for (source, outer, inner) in [
        (
            r"DOMAIN A \cup B",
            OperatorKind::Union,
            OperatorKind::Domain,
        ),
        ("1 * 2 * 3", OperatorKind::Times, OperatorKind::Times),
    ] {
        let expr = parse_expression(source).unwrap();
        let ExprKind::Binary { left, operator, .. } = expr.kind else {
            panic!("{source}: {expr:?}");
        };
        assert_eq!(operator.kind, outer);
        let (ExprKind::Prefix { operator, .. } | ExprKind::Binary { operator, .. }) = left.kind
        else {
            panic!("{source}: {left:?}");
        };
        assert_eq!(operator.kind, inner);
    }
    for source in [
        "DOMAIN a .. b",
        r"SUBSET a \ b",
        r"UNION a \cup b",
        "1 / 2 * 3",
        "a * - b",
        "[]x'",
    ] {
        assert_eq!(
            parse_expression(source).unwrap_err().kind,
            DiagnosticKind::PrecedenceConflict,
            "{source}"
        );
    }
    for source in [
        "SUBSET a ^ b",
        "SUBSET a .. b",
        "UNION a + b",
        "DOMAIN a * b",
    ] {
        let expr = parse_expression(source).unwrap();
        let ExprKind::Prefix { operand, .. } = expr.kind else {
            panic!("{source}: {expr:?}");
        };
        assert!(matches!(operand.kind, ExprKind::Binary { .. }), "{source}");
    }
}

#[test]
fn native_layout_uses_utf16_columns() {
    for spaces in [5, 6, 7, 8] {
        let source = format!("(*😀*) /\\ a\n{:spaces$}/\\ b", "");
        let expr = parse_expression(&source).unwrap();
        assert_eq!(expr.span.start.column, 8);
        assert_eq!(expr.span.start.offset, 9);
        if spaces < 7 {
            assert!(matches!(expr.kind, ExprKind::Binary { .. }), "{source}");
        } else {
            let ExprKind::Junction { items, .. } = expr.kind else {
                panic!("{expr:?}");
            };
            assert_eq!(items.len(), if spaces == 7 { 2 } else { 1 });
        }
    }
}

#[test]
fn pinned_lexical_boundaries() {
    for source in [
        "\x0ca",
        "x\x0c/\\ y",
        "\"\u{e000}\"",
        "\"😀\"",
        "\"Ā\"",
        "\"`\"",
        "\"\u{30000}\"",
    ] {
        assert_eq!(
            parse_expression(source).unwrap_err().kind,
            DiagnosticKind::InvalidCharacter,
            "{source:?}"
        );
    }
    for source in [
        "\"\u{d7ff}\"",
        "\"\u{feff}\"",
        "\"\u{ffff}\"",
        "\"\x0c\"",
        "\"αƀ\u{f8ff}\u{30080}\"",
    ] {
        assert!(parse_expression(source).is_ok(), "{source:?}");
    }
}

#[test]
fn deep_expression_returns_a_diagnostic_in_a_child_process() {
    const CHILD: &str = "TLA_SYNTAX_DEPTH_CONTROL";
    if std::env::var_os(CHILD).is_some() {
        for source in [
            format!("{}x{}", "(".repeat(512), ")".repeat(512)),
            format!("{}x", "~ ".repeat(512)),
        ] {
            let err = parse_expression(&source).unwrap_err();
            assert!(err.message.contains("depth"), "{err}");
        }
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "deep_expression_returns_a_diagnostic_in_a_child_process",
        ])
        .env(CHILD, "1")
        .current_dir(std::env::temp_dir())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child {}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn native_structured_expressions() {
    for source in [
        r"\A i,j \in S, k \in 1..2 : i + j >= k",
        r"\E <<left,right>> \in T : left < right",
        r"{i \in S : i > 1}",
        r"{i + 1 : i \in S}",
        r"CHOOSE i \in S : i <= 2",
        r"[<<i,j>> \in {<<1,2>>} |-> i + j]",
        "[R EXCEPT !.a[2] = @ + 3, !.b = @ - 1]",
        "[a : S, b : [T -> U]]",
        "CASE a -> []p [] b -> c [] OTHER -> d",
        "LET RECURSIVE F(_) F(x) == IF x = 0 THEN 0 ELSE F(x - 1) IN F(2)",
        "LET K(x) == x Use(Op(_), y) == Op(y) IN Use(K, x)",
        "Apply(LAMBDA z : z + 1, 4)",
        r"A \X B \times C",
        r"Init /\ [][Next]_vars /\ WF_vars(Next)",
        "<<A>>_(v + w)",
        "SF_(v.f[i])(A)",
    ] {
        let expr = parse_expression(source).unwrap_or_else(|err| panic!("{source}: {err}"));
        assert_eq!(expr.span.end.offset, source.len(), "{source}");
    }

    for source in [
        "LET K(x) == x",
        "[x |-> 1,]",
        r"CHOOSE a,b \in S : a = b",
        "CASE OTHER -> a",
        "LAMBDA x : x",
        "WF_v + w(A)",
        "[R EXCEPT ! = @]",
    ] {
        assert!(parse_expression(source).is_err(), "{source}");
    }
}

#[test]
fn binder_domains_and_layout_have_native_boundaries() {
    use diodor_syntax::{Binder, QuantifierBindings};

    let source = r"/\ \A i,j \in S, <<a,b>> \in T : P(i, a) => P(j, b)
  /\ Q";
    let source = format!("  {source}");
    let expr = parse_expression(&source).unwrap();
    let ExprKind::Junction { items, .. } = expr.kind else {
        panic!("{expr:?}");
    };
    assert_eq!(items.len(), 2);
    let ExprKind::Quantifier {
        bindings: QuantifierBindings::Bounded(bounds),
        body,
        ..
    } = &items[0].operand.kind
    else {
        panic!("{:?}", items[0]);
    };
    let [shared, tuple] = &bounds[..] else {
        panic!("{bounds:?}")
    };
    let Binder::Names(names) = &shared.binder else {
        panic!("{shared:?}")
    };
    assert_eq!(names.iter().map(|n| n.text).collect::<Vec<_>>(), ["i", "j"]);
    let Binder::Tuple { names, span } = &tuple.binder else {
        panic!("{tuple:?}")
    };
    assert_eq!(names.iter().map(|n| n.text).collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(
        source.get(span.start.offset..span.end.offset),
        Some("<<a,b>>")
    );
    assert!(matches!(shared.domain.kind, ExprKind::Identifier("S")));
    assert!(matches!(tuple.domain.kind, ExprKind::Identifier("T")));
    assert!(
        matches!(body.kind, ExprKind::Binary { operator, .. } if operator.kind == OperatorKind::Implies)
    );

    let filter = parse_expression(r"{x \in S => T : P(x)}").unwrap();
    let ExprKind::SetFilter { bound, .. } = filter.kind else {
        panic!("{filter:?}")
    };
    assert!(
        matches!(bound.domain.kind, ExprKind::Binary { operator, .. } if operator.kind == OperatorKind::Implies)
    );
    assert!(matches!(
        parse_expression(r"{x \in S}").unwrap().kind,
        ExprKind::Set(_)
    ));
    assert!(matches!(
        parse_expression(r"{f[x] : x \in S}").unwrap().kind,
        ExprKind::SetMap { .. }
    ));
    assert!(matches!(
        parse_expression(r"[x \in S]_v").unwrap().kind,
        ExprKind::Action { .. }
    ));
    assert!(matches!(
        parse_expression(r"[x \in S -> T]").unwrap().kind,
        ExprKind::FunctionSet { .. }
    ));
}

#[test]
fn except_selectors_and_case_arms_keep_order() {
    use diodor_syntax::ExceptSelector;

    let source =
        "[R EXCEPT !.a[i, j].b = [@ EXCEPT ![k] = @ + 1], !.c = CASE p -> q [] OTHER -> r]";
    let expr = parse_expression(source).unwrap();
    let ExprKind::Except { target, updates } = expr.kind else {
        panic!("{expr:?}")
    };
    assert!(matches!(target.kind, ExprKind::Identifier("R")));
    let [nested, other] = &updates[..] else {
        panic!("{updates:?}")
    };
    let [
        ExceptSelector::Field { name: a, .. },
        ExceptSelector::Index { arguments, span },
        ExceptSelector::Field { name: b, .. },
    ] = &nested.selectors[..]
    else {
        panic!("{nested:?}")
    };
    assert_eq!((a.text, b.text), ("a", "b"));
    assert_eq!(
        source.get(span.start.offset..span.end.offset),
        Some("[i, j]")
    );
    assert_eq!(arguments.len(), 2);
    let ExprKind::Except { target, updates } = &nested.value.kind else {
        panic!("{nested:?}")
    };
    assert!(matches!(target.kind, ExprKind::At));
    assert!(
        matches!(&updates[0].value.kind, ExprKind::Binary { left, .. } if matches!(left.kind, ExprKind::At))
    );
    let ExprKind::Case {
        arms,
        other: default,
    } = &other.value.kind
    else {
        panic!("{other:?}")
    };
    assert_eq!(arms.len(), 1);
    assert!(matches!(arms[0].condition.kind, ExprKind::Identifier("p")));
    assert!(matches!(
        default.as_ref().unwrap().kind,
        ExprKind::Identifier("r")
    ));
}

#[test]
fn let_keeps_recursive_declarations_formals_and_shadowing() {
    use diodor_syntax::{LocalDefinitionKind, OperatorName};

    let source = "LET RECURSIVE F(_, _)\n    F(Op(_), x) == IF x = 0 THEN Op(x) ELSE F(Op, x - 1)\nIN F(LAMBDA x : x, 2)";
    let expr = parse_expression(source).unwrap();
    let ExprKind::Let { definitions, body } = expr.kind else {
        panic!("{expr:?}")
    };
    let [recursive, definition] = &definitions[..] else {
        panic!("{definitions:?}")
    };
    assert!(
        matches!(&recursive.kind, LocalDefinitionKind::Recursive(items)
        if matches!(items[0].name, OperatorName::Named(name) if name.text == "F") && items[0].arity == 2)
    );
    assert!(
        matches!(&definition.kind, LocalDefinitionKind::Operator { parameters, body, .. }
        if parameters[0].arity == 1 && parameters[1].arity == 0 && matches!(body.kind, ExprKind::If { .. }))
    );
    assert!(matches!(&body.kind, ExprKind::Call { arguments, .. }
        if matches!(&arguments[0].kind, ExprKind::Lambda { parameters, .. } if parameters[0].text == "x")));

    // The native oracle rejects these only after syntax analysis.
    for source in [
        "LET K(x) == x IN K(x)",
        "LET Good(x) == x IN Missing(1)",
        "Apply(Two, 0)",
    ] {
        assert!(parse_expression(source).is_ok(), "{source}");
    }
}

#[test]
fn action_subscripts_and_cartesian_aliases_match_native_grouping() {
    use diodor_syntax::{ActionKind, FairnessKind};

    let expr = parse_expression("[A]_v.f[i]'").unwrap();
    let ExprKind::Postfix { operand, .. } = &expr.kind else {
        panic!("{expr:?}")
    };
    assert!(matches!(&operand.kind, ExprKind::Index { target, .. }
        if matches!(&target.kind, ExprKind::Field { target, .. }
            if matches!(target.kind, ExprKind::Action { kind: ActionKind::Square, .. }))));

    let expr = parse_expression("<<A>>_<<x,y>>").unwrap();
    assert!(
        matches!(&expr.kind, ExprKind::Action { kind: ActionKind::Angle, actions, subscript }
        if actions.len() == 1 && matches!(subscript.kind, ExprKind::Tuple(_)))
    );

    let expr = parse_expression("SF_(v.f[i])(A)").unwrap();
    assert!(
        matches!(&expr.kind, ExprKind::Fairness { kind: FairnessKind::Strong, subscript, action }
        if matches!(&subscript.kind, ExprKind::Group(inner) if matches!(inner.kind, ExprKind::Index { .. }))
            && matches!(action.kind, ExprKind::Identifier("A")))
    );

    let expr = parse_expression("WF_f(x)(A)").unwrap();
    assert!(
        matches!(&expr.kind, ExprKind::Fairness { kind: FairnessKind::Weak, subscript, .. }
        if matches!(subscript.kind, ExprKind::Call { .. }))
    );
    parse_expression("WF_v.f(A)").expect_err("the field subscript must be grouped");

    let expr = parse_expression(r"A \X B \times (C \X D)").unwrap();
    let ExprKind::CartesianProduct { factors, operators } = &expr.kind else {
        panic!("{expr:?}")
    };
    assert_eq!(factors.len(), 3);
    assert!(matches!(&factors[2].kind, ExprKind::Group(inner)
        if matches!(inner.kind, ExprKind::CartesianProduct { .. })));
    assert_eq!(
        operators.iter().map(|o| o.text).collect::<Vec<_>>(),
        [r"\X", r"\times"]
    );
    assert!(
        operators
            .iter()
            .all(|o| o.kind == OperatorKind::CartesianProduct)
    );
}

#[test]
fn native_infix_pair_matrix() {
    // Rows and columns are the first and second operator spellings in
    // "a <op> b <op> c". The golden cells come from pinned SANY 1.7.4.
    // L and R denote nesting, F is a flat Cartesian product, X is rejection.
    let rows = [
        (r"/\", "LXLLRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRLL"),
        (r"\/", "XLLLRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRLL"),
        (r"=>", "RRXRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRR"),
        (r"<=>", "RRLXRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRXX"),
        (r"=", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"#", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"<", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"<=", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r">", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r">=", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\in", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\notin", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\subset", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\subseteq", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\supset", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\supseteq", "LLLLXXXXXXXXXXXXRRRRRRRRRRRRRRRRRXLL"),
        (r"\cap", "LLLLLLLLLLLLLLLLLXXRRRRRRRRRLLRRRXLL"),
        (r"\cup", "LLLLLLLLLLLLLLLLXLXRRRRRRRRRLLRRRXLL"),
        (r"\", "LLLLLLLLLLLLLLLLXXXRRRRRRRRRLLRRRXLL"),
        (r"..", "LLLLLLLLLLLLLLLLLLLXRRRRRRRRLLXRRXLL"),
        (r"+", "LLLLLLLLLLLLLLLLLLLLLRRRRXRRLLXXXXLL"),
        (r"-", "LLLLLLLLLLLLLLLLLLLLLLRRRXRRLLXXXXLL"),
        (r"*", "LLLLLLLLLLLLLLLLLLLLLLLXXLRXLLXXXXLL"),
        (r"/", "LLLLLLLLLLLLLLLLLLLLLLXXXLRXLLXXXXLL"),
        (r"\div", "LLLLLLLLLLLLLLLLLLLLLLXXXLRXLLXXXXLL"),
        (r"%", "LLLLLLLLLLLLLLLLLLLLXXRRRXRRLLXXXXLL"),
        (r"^", "LLLLLLLLLLLLLLLLLLLLLLLLLLXLLLLLLXLL"),
        (r"\o", "LLLLLLLLLLLLLLLLLLLLLLXXXLRLLLXXXXLL"),
        (r"@@", "LLLLLLLLLLLLLLLLRRRRRRRRRRRRLRRRRXLL"),
        (r":>", "LLLLLLLLLLLLLLLLRRRRRRRRRRRRLXRRRXLL"),
        (r"$", "LLLLLLLLLLLLLLLLLLLXXXXXXXRXLLLXXXLL"),
        (r"\times", "LLLLLLLLLLLLLLLLLLLLXXXXXXRXLLXFFXLL"),
        (r"\X", "LLLLLLLLLLLLLLLLLLLLXXXXXXRXLLXFFXLL"),
        (r"\cdot", "LLLLXXXXXXXXXXXXXXXXXXXXXXXXXXXXXLLL"),
        (r"-+->", "RRLXRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRXX"),
        (r"~>", "RRLXRRRRRRRRRRRRRRRRRRRRRRRRRRRRRRXX"),
    ];
    for (first, outcomes) in rows {
        assert_eq!(outcomes.len(), rows.len());
        for ((second, _), expected) in rows.iter().zip(outcomes.bytes()) {
            let source = format!("a {first} b {second} c");
            let result = parse_expression(&source);
            if expected == b'X' {
                assert_eq!(
                    result.unwrap_err().kind,
                    DiagnosticKind::PrecedenceConflict,
                    "{source}"
                );
                continue;
            }
            let expr = result.unwrap_or_else(|err| panic!("{source}: {err}"));
            let actual = match &expr.kind {
                ExprKind::CartesianProduct { factors, .. } => match &factors[..] {
                    [_, _, _] => b'F',
                    [left, _] if matches!(left.kind, ExprKind::Binary { .. }) => b'L',
                    [_, right] if matches!(right.kind, ExprKind::Binary { .. }) => b'R',
                    _ => panic!("{source}: {expr:?}"),
                },
                ExprKind::Binary { operator, .. } => {
                    if operator.span.start.offset == 2 {
                        b'R'
                    } else {
                        b'L'
                    }
                }
                _ => panic!("{source}: {expr:?}"),
            };
            assert_eq!(char::from(actual), char::from(expected), "{source}");
        }
    }
}
