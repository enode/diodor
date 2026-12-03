//! Checks configuration syntax against recorded TLC 1.7.4 `ModelConfig` results.

#[cfg(test)]
mod tests {
    use diodor_config::{ConstantValue, Directive, ErrorKind, Keyword, Literal, parse};
    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::{self, Command},
        time::{SystemTime, UNIX_EPOCH},
    };

    type Case = (&'static str, &'static str, &'static str);

    // Recorded through ModelConfig.parse and its public accessors in the pinned
    // release. The ignored test below regenerates the comparison from the same input.
    const CASES: &[Case] = &[
        (
            "duplicate-spec",
            "SPECIFICATION S SPECIFICATION S",
            "error|ConfigFileException",
        ),
        (
            "duplicate-init",
            "INIT I INIT J",
            "error|ConfigFileException",
        ),
        (
            "duplicate-next",
            "NEXT N NEXT F",
            "error|ConfigFileException",
        ),
        (
            "duplicate-view",
            "VIEW V VIEW W",
            "error|ConfigFileException",
        ),
        (
            "duplicate-deadlock",
            "CHECK_DEADLOCK TRUE CHECK_DEADLOCK FALSE",
            "error|ConfigFileException",
        ),
        (
            "lowercase-deadlock",
            "CHECK_DEADLOCK false",
            "error|ConfigFileException",
        ),
        (
            "missing-deadlock",
            "CHECK_DEADLOCK",
            "error|ConfigFileException",
        ),
        (
            "unknown-directive",
            "NOT_A_KEYWORD X",
            "error|ConfigFileException",
        ),
        (
            "missing-spec-name",
            "SPECIFICATION",
            "error|ConfigFileException",
        ),
        (
            "wrong-assignment-operator",
            "CONSTANT X Y",
            "error|ConfigFileException",
        ),
        (
            "missing-literal",
            "CONSTANT X =",
            "error|ConfigFileException",
        ),
        (
            "missing-replacement",
            "CONSTANT X <-",
            "error|ConfigFileException",
        ),
        (
            "unterminated-scope",
            "CONSTANT X <- [M Y",
            "error|ConfigFileException",
        ),
        (
            "trailing-comma",
            "CONSTANT X = {a,}",
            "error|ConfigFileException",
        ),
        (
            "empty-arguments",
            "CONSTANT F() = 1",
            "error|ConfigFileException",
        ),
        (
            "overflow",
            "CONSTANT X = 2147483648",
            "error|NumberFormatException",
        ),
        ("negative", "CONSTANT X = -1", "error|ConfigFileException"),
        (
            "duplicate-invariant",
            "INVARIANTS X X INVARIANT Y",
            "ok||||true|{X,X,Y}|{}|null|null|null|",
        ),
        (
            "duplicate-literal",
            "CONSTANT X = 1 X = 2",
            "ok||||true|{}|{{X,1},{X,2}}|null|null|null|",
        ),
        (
            "duplicate-override",
            "CONSTANT X <- A X <- B",
            "ok||||true|{}|{}|B|null|null|",
        ),
        (
            "module-scopes",
            "CONSTANTS Inst!X <- [M] R X <- [M] A X <- [M] B Y = [M] {{}, {a,a,TRUE}} F({x},TRUE) = [M] FALSE",
            "ok||||true|{}|{}|null|{Inst!X=R, X=B}|{{Y,{{}, {a, TRUE}}},{F,{x},TRUE,FALSE}}|",
        ),
        (
            "literal-and-override",
            "CONSTANT X = 1 X <- Y",
            "ok||||true|{}|{{X,1}}|Y|null|null|",
        ),
        (
            "mixed-behavior",
            "SPECIFICATION S INIT I NEXT N",
            "ok|S|I|N|true|{}|{}|null|null|null|",
        ),
        (
            "no-behavior",
            "CONSTANT X = 1",
            "ok||||true|{}|{{X,1}}|null|null|null|",
        ),
        (
            "empty-section",
            "INVARIANTS",
            "ok||||true|{}|{}|null|null|null|",
        ),
        (
            "invalid-character",
            "SPECIFICATION S → garbage",
            "ok|S|||true|{}|{}|null|null|null|",
        ),
        (
            "unterminated-comment",
            "SPECIFICATION S (* hi",
            "ok|S|||true|{}|{}|null|null|null|",
        ),
        (
            "escaped-string",
            r#"CONSTANT X = "a\n\t\r\f\\\"b""#,
            r#"ok||||true|{}|{{X,"a\\n\\t\\r\\f\\\\\\\"b"}}|null|null|null|YVxuXHRcclxmXFxcImI="#,
        ),
        (
            "operator-table",
            "CONSTANT F({x}, TRUE) = FALSE",
            "ok||||true|{}|{{F,{x},TRUE,FALSE}}|null|null|null|",
        ),
        (
            "directive-as-value",
            "CONSTANT X = VIEW",
            "ok||||true|{}|{{X,VIEW}}|null|null|null|",
        ),
        (
            "directive-as-name",
            "SPECIFICATION VIEW",
            "ok|VIEW|||true|{}|{}|null|null|null|",
        ),
    ];

    #[test]
    fn agrees_with_measured_model_config_acceptance_and_retains_details() {
        for &(label, source, native) in CASES {
            let fail_closed = matches!(label, "invalid-character" | "unterminated-comment");
            let result = parse(source);
            assert_eq!(
                result.is_ok(),
                native.starts_with("ok|") && !fail_closed,
                "{label}: {result:?}"
            );
            if let Err(error) = result {
                assert!(source.get(error.span.bytes()).is_some(), "{label}: {error}");
            }
        }

        let duplicate = parse("CONSTANT X <- A X <- B").unwrap();
        let Directive::Constants(entries) = &duplicate.directives[0].body else {
            panic!()
        };
        assert!(matches!(&entries[0].value, ConstantValue::Replacement(name) if name.value == "A"));
        assert!(matches!(&entries[1].value, ConstantValue::Replacement(name) if name.value == "B"));

        let escaped = parse(r#"CONSTANT X = "a\n\t\r\f\\\"b""#).unwrap();
        let Directive::Constants(entries) = &escaped.directives[0].body else {
            panic!()
        };
        assert!(matches!(&entries[0].value, ConstantValue::Literal(lit)
        if lit.value == Literal::String(r#"a\n\t\r\f\\\"b"#.into())));

        let mixed = parse("SPECIFICATION S INIT I NEXT N").unwrap();
        assert_eq!(
            mixed.behavior().unwrap_err().kind,
            ErrorKind::ConflictingBehavior
        );
        let absent = parse("CONSTANT X = 1").unwrap();
        assert_eq!(
            absent.behavior().unwrap_err().kind,
            ErrorKind::MissingBehavior
        );
    }

    #[test]
    #[ignore = "requires a local copy of the pinned TLC 1.7.4 JAR and a JDK"]
    fn reproduces_receipts_with_native_model_config_api() {
        let jar =
            fs::canonicalize(env::var_os("TLA_TOOLS_JAR").expect("set TLA_TOOLS_JAR")).unwrap();
        let checksum = Command::new("python3")
        .args(["-I", "-c", "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())"])
        .arg(&jar)
        .output()
        .unwrap();
        assert!(checksum.status.success());
        assert_eq!(
            String::from_utf8(checksum.stdout).unwrap().trim(),
            "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"
        );

        let scratch = Scratch::new().expect("create a scratch directory for the TLC receipts");
        let oracle = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/NativeModelConfig.java");
        let mut java = Command::new("java");
        java.current_dir(&scratch.0)
            .arg(format!("-Djava.io.tmpdir={}", scratch.0.display()))
            .arg("-cp")
            .arg(jar)
            .arg(oracle);
        for &(label, input, _) in CASES {
            let file = scratch.0.join(format!("{label}.cfg"));
            fs::write(&file, input).unwrap();
            java.arg(file);
        }

        let native = java.output().unwrap();
        assert!(
            native.status.success(),
            "{}",
            String::from_utf8_lossy(&native.stderr)
        );
        let output = String::from_utf8(native.stdout).unwrap();
        let mut lines = output.lines();
        // Pinned TLC 1.7.4 precedes TLC v1.8.0's ALIAS and POSTCONDITION directives.
        let keywords = Keyword::ALL
            .into_iter()
            .filter(|kw| !matches!(kw, Keyword::Alias | Keyword::Postcondition))
            .map(Keyword::as_str)
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(lines.next(), Some(keywords.as_str()));
        for &(label, _, expected) in CASES {
            assert_eq!(lines.next(), Some(expected), "{label}");
        }
        assert_eq!(lines.next(), None);
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Result<Self, Box<dyn std::error::Error>> {
            let epoch = SystemTime::now().duration_since(UNIX_EPOCH)?;
            let directory = env::temp_dir().join(format!(
                "diodor-config-{}-{}",
                process::id(),
                epoch.as_nanos()
            ));
            fs::create_dir(&directory)?;
            Ok(Self(directory.canonicalize()?))
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            drop(fs::remove_dir_all(&self.0));
        }
    }
}
