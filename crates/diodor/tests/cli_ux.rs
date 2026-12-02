//! Native CLI UX tests: `--help`, `--version`, `check`/`inspect` subcommands,
//! auto-`.cfg` discovery, native flag aliases, actionable errors, exit codes,
//! and `scripts/drop-in/java` compatibility.

#![cfg(test)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use diodor::{Command as CliCommand, DumpFormat, HelpTopic, Workers, parse_args};
use tempfile::TempDir;

struct Fixture(TempDir);

impl Fixture {
    fn new() -> Self {
        Self(TempDir::new().expect("create temp dir"))
    }

    fn write(&self, relative: &str, content: &str) -> PathBuf {
        let path = self.0.path().join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent dirs");
        }
        fs::write(&path, content).expect("write fixture file");
        path
    }

    fn invoke(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(self.0.path())
            .args(args)
            .output()
            .expect("run diodor")
    }
}

#[test]
fn version_flags_print_package_version_and_reject_extra_args() {
    let expected = format!("diodor {}\n", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .arg(flag)
            .output()
            .expect("run diodor");
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);

        let extra = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .args([flag, "extra"])
            .output()
            .expect("run diodor");
        assert_eq!(extra.status.code(), Some(2), "{extra:?}");
        assert!(extra.stdout.is_empty(), "{extra:?}");
        assert!(
            String::from_utf8_lossy(&extra.stderr).contains("unexpected argument"),
            "{extra:?}"
        );
    }
}

#[test]
fn help_topics_cover_overview_check_and_inspect() {
    assert_eq!(
        parse_args(["--help"]).unwrap(),
        CliCommand::Help(HelpTopic::Overview)
    );
    assert_eq!(
        parse_args(["-h"]).unwrap(),
        CliCommand::Help(HelpTopic::Overview)
    );
    assert_eq!(
        parse_args(["check", "--help"]).unwrap(),
        CliCommand::Help(HelpTopic::Check)
    );
    assert_eq!(
        parse_args(["inspect", "-h"]).unwrap(),
        CliCommand::Help(HelpTopic::Inspect)
    );

    let top = Command::new(env!("CARGO_BIN_EXE_diodor"))
        .arg("--help")
        .output()
        .expect("run diodor");
    assert!(top.status.success(), "{top:?}");
    let top_text = String::from_utf8(top.stdout).unwrap();
    for expected in [
        "Commands:",
        "check",
        "inspect",
        "-c, -config, --config",
        "-w, -workers, --workers",
        "-V, --version",
        "Exit codes:",
        "10    Assumption violation",
        "11    Deadlock",
        "12    Safety / invariant violation",
        "13    Liveness / temporal or action property violation",
    ] {
        assert!(
            top_text.contains(expected),
            "missing {expected:?} in:\n{top_text}"
        );
    }

    let inspect_help = Command::new(env!("CARGO_BIN_EXE_diodor"))
        .args(["inspect", "--help"])
        .output()
        .expect("run diodor");
    assert!(inspect_help.status.success(), "{inspect_help:?}");
    let inspect_text = String::from_utf8(inspect_help.stdout).unwrap();
    for expected in ["diodor inspect", "--json", "-I, --library", "Exit codes:"] {
        assert!(
            inspect_text.contains(expected),
            "missing {expected:?} in:\n{inspect_text}"
        );
    }
}

#[test]
fn native_aliases_and_equals_syntax_decode_cleanly() {
    let CliCommand::Check(req) = parse_args([
        "check",
        "-c",
        "Alt.cfg",
        "-w",
        "2",
        "--no-deadlock",
        "--max-states=50",
        "--library=lib1",
        "-I",
        "lib2",
        "--dump",
        "dot,actionlabels",
        "out.dot",
        "Spec",
    ])
    .unwrap() else {
        panic!("expected Check");
    };
    assert_eq!(req.root, Path::new("Spec.tla"));
    assert_eq!(req.config.as_deref(), Some(Path::new("Alt.cfg")));
    assert_eq!(
        req.options.workers,
        std::num::NonZeroUsize::new(2).map(Workers::Count)
    );
    assert!(req.options.disable_deadlock);
    assert_eq!(req.options.max_states, std::num::NonZeroUsize::new(50));
    assert_eq!(
        req.options.library_dirs,
        vec![PathBuf::from("lib1"), PathBuf::from("lib2")]
    );
    assert_eq!(req.options.dump.as_deref(), Some(Path::new("out.dot")));
    assert_eq!(
        req.options.dump_format,
        DumpFormat::Dot {
            action_labels: true
        }
    );

    let CliCommand::Check(eq_req) = parse_args([
        "--config=Custom.cfg",
        "--workers=auto",
        "--seed=42",
        "--fp=7",
        "--dump=plain.dump",
        "Spec.tla",
    ])
    .unwrap() else {
        panic!("expected Check");
    };
    assert_eq!(eq_req.config.as_deref(), Some(Path::new("Custom.cfg")));
    assert_eq!(eq_req.options.workers, Some(Workers::Auto));
    assert_eq!(eq_req.options.seed, Some(42));
    assert_eq!(eq_req.options.fingerprint_polynomial, Some(7));
    assert_eq!(
        eq_req.options.dump.as_deref(),
        Some(Path::new("plain.dump"))
    );
    assert_eq!(eq_req.options.dump_format, DumpFormat::Plain);

    let CliCommand::Inspect(inspect_req) =
        parse_args(["inspect", "--json", "--library=mods", "Spec"]).unwrap()
    else {
        panic!("expected Inspect");
    };
    assert_eq!(inspect_req.root, Path::new("Spec.tla"));
    assert!(inspect_req.json);
    assert_eq!(inspect_req.library_dirs, vec![PathBuf::from("mods")]);
}

#[test]
fn check_and_shorthand_auto_discover_adjacent_cfg() {
    let dir = Fixture::new();
    dir.write(
        "nested/Counter.tla",
        "---- MODULE Counter ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = (x + 1) % 3\n====\n",
    );
    dir.write("nested/Counter.cfg", "INIT Init\nNEXT Next\n");

    for args in [
        &["check", "nested/Counter.tla"][..],
        &["check", "nested/Counter"][..],
        &["nested/Counter.tla"][..],
        &["nested/Counter"][..],
    ] {
        let output = dir.invoke(args);
        assert_eq!(output.status.code(), Some(0), "{args:?}: {output:?}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains("3 distinct states found"), "{stdout}");
    }
}

#[test]
fn actionable_error_messages_and_flag_suggestions() {
    let dir = Fixture::new();
    dir.write(
        "NoCfg.tla",
        "---- MODULE NoCfg ----\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
    );

    // Missing auto-discovered config suggests --config.
    let missing_cfg = dir.invoke(&["check", "NoCfg.tla"]);
    assert_eq!(missing_cfg.status.code(), Some(1), "{missing_cfg:?}");
    let stderr = String::from_utf8_lossy(&missing_cfg.stderr);
    assert!(stderr.contains("cannot access configuration"), "{stderr}");
    assert!(stderr.contains("--config"), "{stderr}");

    // Missing root module gives concrete example.
    let missing_root = dir.invoke(&["check"]);
    assert_eq!(missing_root.status.code(), Some(2), "{missing_root:?}");
    let stderr = String::from_utf8_lossy(&missing_root.stderr);
    assert!(stderr.contains("missing root module path"), "{stderr}");
    assert!(stderr.contains("diodor check"), "{stderr}");

    // Typo flags suggest closest valid option.
    for (typo, expected) in [
        ("--workres", "--workers"),
        ("--confg", "--config"),
        ("--no-deadlok", "--no-deadlock"),
        ("--max-state", "--max-states"),
    ] {
        let out = dir.invoke(&["check", typo, "NoCfg.tla"]);
        assert_eq!(out.status.code(), Some(2), "{typo}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(&format!("did you mean `{expected}`")),
            "expected suggestion {expected:?} for {typo:?}, got: {stderr}"
        );
    }

    // Distant unknown flags do not produce bogus suggestions.
    let far = dir.invoke(&["-Xmx1g", "NoCfg.tla"]);
    assert_eq!(far.status.code(), Some(2), "{far:?}");
    let stderr = String::from_utf8_lossy(&far.stderr);
    assert!(!stderr.contains("did you mean"), "{stderr}");

    // Bad numeric values report option name and expected format.
    let bad_max = dir.invoke(&["check", "--max-states=0", "NoCfg.tla"]);
    assert_eq!(bad_max.status.code(), Some(2), "{bad_max:?}");
    let stderr = String::from_utf8_lossy(&bad_max.stderr);
    assert!(stderr.contains("--max-states"), "{stderr}");
    assert!(stderr.contains("positive integer"), "{stderr}");
}

#[test]
fn tlc_compatible_exit_codes_for_model_outcomes() {
    let dir = Fixture::new();

    // 10: assumption violation
    dir.write(
        "AssumeFail.tla",
        "---- MODULE AssumeFail ----\nASSUME FALSE\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\n====\n",
    );
    dir.write("AssumeFail.cfg", "INIT Init\nNEXT Next\n");
    assert_eq!(
        dir.invoke(&["check", "AssumeFail.tla"]).status.code(),
        Some(10)
    );

    // 11: deadlock (and 0 with --no-deadlock)
    dir.write(
        "Deadlock.tla",
        "---- MODULE Deadlock ----\nVARIABLE x\nInit == x = 0\nNext == x = 1 /\\ x' = 2\n====\n",
    );
    dir.write("Deadlock.cfg", "INIT Init\nNEXT Next\n");
    assert_eq!(
        dir.invoke(&["check", "Deadlock.tla"]).status.code(),
        Some(11)
    );
    assert_eq!(
        dir.invoke(&["check", "--no-deadlock", "Deadlock.tla"])
            .status
            .code(),
        Some(0)
    );

    // 12: invariant violation
    dir.write(
        "InvFail.tla",
        "---- MODULE InvFail ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x + 1\nInv == x < 2\n====\n",
    );
    dir.write("InvFail.cfg", "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    assert_eq!(
        dir.invoke(&["check", "InvFail.tla"]).status.code(),
        Some(12)
    );

    // 13: temporal / liveness violation
    dir.write(
        "LiveFail.tla",
        "---- MODULE LiveFail ----\nVARIABLE x\nInit == x = 0\nNext == UNCHANGED x\nSpec == Init /\\ [][Next]_x\nEventuallyOne == <>(x = 1)\n====\n",
    );
    dir.write(
        "LiveFail.cfg",
        "SPECIFICATION Spec\nPROPERTY EventuallyOne\n",
    );
    assert_eq!(
        dir.invoke(&["check", "LiveFail.tla"]).status.code(),
        Some(13)
    );
}

#[cfg(unix)]
#[test]
fn drop_in_java_shim_routes_tlc_invocations_to_diodor() {
    let dir = Fixture::new();
    dir.write(
        "Shim.tla",
        "---- MODULE Shim ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = 1 - x\n====\n",
    );
    dir.write("Shim.cfg", "INIT Init\nNEXT Next\n");

    let shim = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/drop-in/java");
    let output = Command::new(&shim)
        .current_dir(dir.0.path())
        .env("DIODOR_BIN", env!("CARGO_BIN_EXE_diodor"))
        .args([
            "-XX:+UseParallelGC",
            "-cp",
            "tla2tools.jar",
            "tlc2.TLC",
            "-workers",
            "1",
            "-deadlock",
            "-config",
            "Shim.cfg",
            "Shim.tla",
        ])
        .output()
        .expect("run drop-in java shim");
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("2 distinct states found"), "{stdout}");
}
