//! Checks configuration syntax, source locations, and behavior selection.

#[cfg(test)]
mod tests {
    use diodor_config::{
        Behavior, ConstantValue, Directive, ErrorKind, Expected, Keyword, Literal, Position, parse,
    };

    #[test]
    fn preserves_native_directives_and_spelling() {
        let source = "\
SPECIFICATION Spec
INIT Init
NEXT Next
INVARIANT A B
INVARIANTS C A
PROPERTY P
PROPERTIES Q P
CONSTRAINT Limit
CONSTRAINTS Bounds Limit
ACTION_CONSTRAINT Step
ACTION_CONSTRAINTS Steps
VIEW Project
SYMMETRY Permute
TYPE TypeOk
TYPE_CONSTRAINT Allowed
CHECK_DEADLOCK FALSE
CONSTANT X = 1
CONSTANTS Y = y
ALIAS TraceAlias
POSTCONDITION PostOk
";
        let config = parse(source).unwrap();
        let keywords: Vec<_> = config
            .directives
            .iter()
            .map(|entry| entry.keyword.as_str())
            .collect();
        assert_eq!(
            keywords,
            [
                "SPECIFICATION",
                "INIT",
                "NEXT",
                "INVARIANT",
                "INVARIANTS",
                "PROPERTY",
                "PROPERTIES",
                "CONSTRAINT",
                "CONSTRAINTS",
                "ACTION_CONSTRAINT",
                "ACTION_CONSTRAINTS",
                "VIEW",
                "SYMMETRY",
                "TYPE",
                "TYPE_CONSTRAINT",
                "CHECK_DEADLOCK",
                "CONSTANT",
                "CONSTANTS",
                "ALIAS",
                "POSTCONDITION"
            ]
        );
        assert_eq!(Keyword::ALL.len(), keywords.len());
        let Directive::Names(names) = &config.directives[4].body else {
            panic!()
        };
        assert_eq!(
            names
                .iter()
                .map(|name| name.value.as_str())
                .collect::<Vec<_>>(),
            ["C", "A"]
        );
        assert!(
            matches!(&config.directives[15].body, Directive::CheckDeadlock(value) if !value.value)
        );
        assert_eq!(
            config.behavior().unwrap_err().kind,
            ErrorKind::ConflictingBehavior
        );
    }

    #[test]
    fn preserves_order_scopes_and_nested_values() {
        let source = r#"
(* outer (* inner *) comment *)
CONSTANTS
    Instance!X <- [Lib] Replace
    X = [Other] {{}, {red, red, TRUE, "a\n\t\r\f\\\""}}
    F({red, blue}, 2147483647) = [Lib] FALSE
    X = 42
    X <- Reuse
"#;
        let config = parse(source).unwrap();
        let Directive::Constants(entries) = &config.directives[0].body else {
            panic!()
        };
        assert_eq!(entries.len(), 5);
        assert_eq!(entries[0].target.value, "Instance!X");
        assert_eq!(entries[0].module.as_ref().unwrap().value, "Lib");
        let ConstantValue::Replacement(replacement) = &entries[0].value else {
            panic!()
        };
        assert_eq!(replacement.value, "Replace");
        assert_eq!(source.get(entries[0].operator_span.bytes()), Some("<-"));
        assert_eq!(entries[1].module.as_ref().unwrap().value, "Other");
        let ConstantValue::Literal(tree) = &entries[1].value else {
            panic!()
        };
        let Literal::Set(items) = &tree.value else {
            panic!()
        };
        assert!(matches!(&items[0].value, Literal::Set(items) if items.is_empty()));
        let Literal::Set(items) = &items[1].value else {
            panic!()
        };
        assert_eq!(items[0].value, Literal::ModelValue("red".into()));
        assert_eq!(items[1].value, items[0].value);
        assert_eq!(items[2].value, Literal::Boolean(true));
        assert_eq!(items[3].value, Literal::String(r#"a\n\t\r\f\\\""#.into()));
        assert_eq!(entries[2].arguments.len(), 2);
        assert_eq!(entries[2].arguments[1].value, Literal::Integer(i32::MAX));
        assert_eq!(entries[2].module.as_ref().unwrap().value, "Lib");
        assert!(
            matches!(&entries[2].value, ConstantValue::Literal(value) if value.value == Literal::Boolean(false))
        );
        assert_eq!(entries[3].target.value, entries[4].target.value);
    }

    #[test]
    fn reports_positions_for_malformed_and_truncated_input() {
        let source = "\\* α\r\n\tSPECIFICATION S\r\n  TYPO Value";
        let error = parse(source).unwrap_err();
        assert_eq!(error.kind, ErrorKind::UnknownDirective);
        assert_eq!(
            error.span.start,
            Position {
                offset: source.find("TYPO").unwrap(),
                line: 3,
                column: 3
            }
        );
        assert_eq!(source.get(error.span.bytes()), Some("TYPO"));

        for (source, kind, bad) in [
            ("SPECIFICATION", ErrorKind::Expected(Expected::Name), ""),
            (
                "SPECIFICATION\nVIEW Pick",
                ErrorKind::UnknownDirective,
                "Pick",
            ),
            (
                "SPECIFICATION S\n@",
                ErrorKind::UnexpectedCharacter('@'),
                "@",
            ),
            ("CONSTANTS A =", ErrorKind::Expected(Expected::Literal), ""),
            ("CONSTANTS X ??", ErrorKind::UnexpectedCharacter('?'), "?"),
            (
                "CONSTANTS X Y",
                ErrorKind::Expected(Expected::AssignmentOperator),
                "Y",
            ),
            (
                "CONSTANT X = {a,}",
                ErrorKind::Expected(Expected::Literal),
                "}",
            ),
            (
                "CONSTANT X = 2147483648",
                ErrorKind::IntegerOutOfRange,
                "2147483648",
            ),
            ("CONSTANT X <-", ErrorKind::Expected(Expected::Name), ""),
            (
                "CONSTANT X <- [Lib T",
                ErrorKind::Expected(Expected::CloseBracket),
                "T",
            ),
            (
                "CONSTANTS X = \"a\\q\"",
                ErrorKind::InvalidEscape('q'),
                "\\q",
            ),
            ("CONSTANTS X = \"a", ErrorKind::UnterminatedString, "\"a"),
            (
                "SPECIFICATION S (* more",
                ErrorKind::UnterminatedComment,
                "(* more",
            ),
            (
                "CHECK_DEADLOCK false",
                ErrorKind::Expected(Expected::Boolean),
                "false",
            ),
            (
                "INIT I\nINIT J",
                ErrorKind::DuplicateDirective {
                    keyword: Keyword::Init,
                },
                "INIT",
            ),
            (
                "CHECK_DEADLOCK FALSE CHECK_DEADLOCK TRUE",
                ErrorKind::DuplicateDirective {
                    keyword: Keyword::CheckDeadlock,
                },
                "CHECK_DEADLOCK",
            ),
        ] {
            let error = parse(source).unwrap_err();
            assert_eq!(error.kind, kind, "{source:?}");
            assert_eq!(source.get(error.span.bytes()), Some(bad), "{source:?}");
            assert_ne!(error.to_string(), "", "{source:?}");
        }
    }

    #[test]
    fn behavior_selection_is_separate_from_parsing() {
        let spec = parse("SPECIFICATION Actual").unwrap();
        assert!(
            matches!(spec.behavior().unwrap(), Behavior::Specification(name) if name.value == "Actual")
        );

        let explicit = parse("NEXT Step INIT Bootstrap").unwrap();
        assert!(
            matches!(explicit.behavior().unwrap(), Behavior::InitNext { init, next } if init.value == "Bootstrap" && next.value == "Step")
        );

        for (source, kind, located) in [
            ("", ErrorKind::MissingBehavior, ""),
            ("CONSTANT X = 1", ErrorKind::MissingBehavior, ""),
            (
                "INIT I",
                ErrorKind::IncompleteBehavior {
                    missing: Keyword::Next,
                },
                "INIT I",
            ),
            (
                "NEXT N",
                ErrorKind::IncompleteBehavior {
                    missing: Keyword::Init,
                },
                "NEXT N",
            ),
            (
                "SPECIFICATION S INIT I",
                ErrorKind::ConflictingBehavior,
                "INIT I",
            ),
            (
                "INIT I NEXT N SPECIFICATION S",
                ErrorKind::ConflictingBehavior,
                "SPECIFICATION S",
            ),
        ] {
            let error = parse(source).unwrap().behavior().unwrap_err();
            assert_eq!(error.kind, kind, "{source:?}");
            assert_eq!(source.get(error.span.bytes()), Some(located), "{source:?}");
        }
    }

    #[test]
    fn preserves_utf8_spelling_and_span_boundaries() {
        let source = "(* α\r\nβ *)\r\n\tCONSTANTS X = {\"界\\n🙂\", VIEW} Y = 1x";
        let config = parse(source).unwrap();
        let Directive::Constants(entries) = &config.directives[0].body else {
            panic!("expected constant assignments");
        };
        assert_eq!(
            entries[0].target.span.start,
            Position {
                offset: source.find('X').unwrap(),
                line: 3,
                column: 12,
            }
        );
        let ConstantValue::Literal(set) = &entries[0].value else {
            panic!("expected a literal assignment");
        };
        let Literal::Set(items) = &set.value else {
            panic!("expected a set");
        };
        assert_eq!(items[0].value, Literal::String("界\\n🙂".into()));
        assert_eq!(source.get(items[0].span.bytes()), Some("\"界\\n🙂\""));
        assert_eq!(items[0].span.end.column - items[0].span.start.column, 6);
        assert_eq!(items[1].value, Literal::ModelValue("VIEW".into()));
        assert!(matches!(&entries[1].value, ConstantValue::Literal(literal)
        if literal.value == Literal::ModelValue("1x".into())));

        let malformed = "CONSTANT X = \"界\\🙂\"";
        let error = parse(malformed).unwrap_err();
        assert_eq!(error.kind, ErrorKind::InvalidEscape('🙂'));
        assert_eq!(malformed.get(error.span.bytes()), Some("\\🙂"));
        assert_eq!(error.to_string(), "1:16: invalid string escape for '🙂'");
    }

    #[test]
    fn missing_behavior_tracks_trailing_trivia_in_config_equality() {
        let source = "CONSTANT X = a";
        let with_trivia_source = "CONSTANT X = a\r\n\\* α";
        let without_trivia = parse(source).unwrap();
        let with_trivia = parse(with_trivia_source).unwrap();
        assert_eq!(without_trivia.directives, with_trivia.directives);
        assert_eq!(with_trivia, parse(with_trivia_source).unwrap());
        assert_ne!(without_trivia, with_trivia);
        let error = with_trivia.behavior().unwrap_err();
        assert_eq!(error.kind, ErrorKind::MissingBehavior);
        let end = Position {
            offset: with_trivia_source.len(),
            line: 2,
            column: 5,
        };
        assert_eq!(error.span.start, end);
        assert_eq!(error.span.end, end);
    }

    #[test]
    fn native_empty_sections_are_retained() {
        let cfg = parse("CONSTANTS\nPROPERTIES\nCONSTRAINT").unwrap();
        assert!(
            matches!(&cfg.directives[0].body, Directive::Constants(entries) if entries.is_empty())
        );
        assert!(matches!(&cfg.directives[1].body, Directive::Names(entries) if entries.is_empty()));
        assert!(matches!(&cfg.directives[2].body, Directive::Names(entries) if entries.is_empty()));
    }

    #[test]
    fn bounds_set_nesting_with_a_span() {
        let accepted = format!("CONSTANT X = {}{}", "{".repeat(128), "}".repeat(128));
        parse(&accepted).unwrap();

        let too_deep = format!("CONSTANT X = {}{}", "{".repeat(129), "}".repeat(129));
        let error = parse(&too_deep).unwrap_err();
        assert_eq!(error.kind, ErrorKind::NestingLimit);
        assert_eq!(error.span.start.column, "CONSTANT X = ".len() + 129);
        assert_eq!(too_deep.get(error.span.bytes()), Some("{"));
    }
}
