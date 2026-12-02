//! Public argument and command execution contracts.

#![cfg(test)]

use std::ffi::OsString;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::Path;

use diodor::{CheckRequest, CliError, Command, LivenessSchedule, Workers, parse_args, run};

fn check(args: &[&str]) -> CheckRequest {
    match parse_args(args.iter().copied()).expect("decode check invocation") {
        Command::Check(request) => request,
        other => panic!("expected check request, got {other:?}"),
    }
}

#[test]
fn native_replay_options_preserve_requested_behavior() {
    let args = [
        "-workers",
        "auto",
        "-deadlock",
        "-metadir",
        "stage/meta",
        "-dump",
        "stage/states",
        "-config",
        "/stage/Check.cfg",
        "nested/Model.tla",
        "-seed",
        "-9223372036854775808",
        "-fp",
        "130",
    ];
    let with_check = std::iter::once("check").chain(args);
    let request = check(&args);
    assert_eq!(
        parse_args(with_check).unwrap(),
        Command::Check(request.clone())
    );
    assert_eq!(request.root, Path::new("nested/Model.tla"));
    assert_eq!(
        request.config.as_deref(),
        Some(Path::new("/stage/Check.cfg"))
    );
    assert_eq!(request.options.workers, Some(Workers::Auto));
    assert!(request.options.disable_deadlock);
    assert_eq!(
        request.options.metadata_dir.as_deref(),
        Some(Path::new("stage/meta"))
    );
    assert_eq!(
        request.options.dump.as_deref(),
        Some(Path::new("stage/states"))
    );
    assert_eq!(request.options.seed, Some(i64::MIN));
    assert_eq!(request.options.fingerprint_polynomial, Some(130));
}

#[test]
fn keeps_an_implicit_config_distinct_from_an_explicit_path() {
    let request = check(&[
        "check",
        "nested/Model",
        "--workers",
        "8",
        "-coverage",
        "1",
        "-continue",
        "-lncheck",
        "final",
    ]);
    assert_eq!(request.root, Path::new("nested/Model.tla"));
    assert_eq!(request.config, None);
    assert_eq!(
        request.options.workers,
        NonZeroUsize::new(8).map(Workers::Count)
    );
    assert!(!request.options.disable_deadlock);
    assert_eq!(request.options.coverage_minutes, Some(1));
    assert!(request.options.continue_after_violation);
    assert_eq!(
        request.options.liveness_schedule,
        Some(LivenessSchedule::FinalOnly)
    );

    let request = check(&["--no-deadlock", "--", "-Model.tla"]);
    assert_eq!(request.root, Path::new("-Model.tla"));
    assert!(request.options.disable_deadlock);
    assert_eq!(request.options.workers, None);
}

#[test]
fn rejects_malformed_nested_values_and_duplicate_options() {
    for args in [
        &["-workers", "-1", "Model"][..],
        &["-workers", "184467440737095516160", "Model"],
        &["-seed", "-9223372036854775809", "Model"],
        &["-fp", "131", "Model"],
        &["-config", "bad\0.cfg", "Model"],
        &["-config", "dir/", "Model"],
        &["-dump", "dot,colorize", "dump", "Model"],
        &["-lncheck", "-deadlock", "Model"],
        &["-config", "--help", "Model"],
        &["--", ""],
    ] {
        assert!(
            parse_args(args.iter().copied()).is_err(),
            "accepted {args:?}"
        );
    }
    assert!(matches!(
        parse_args(["-seed", "1", "-seed", "2", "Model"]),
        Err(CliError::DuplicateOption("-seed"))
    ));
}

#[test]
fn repeated_config_and_workers_take_the_last_value() {
    let request = check(&[
        "-config",
        "Old.cfg",
        "-workers",
        "1",
        "--config",
        "New.cfg",
        "--workers",
        "2",
        "Model",
    ]);
    assert_eq!(request.config.as_deref(), Some(Path::new("New.cfg")));
    assert_eq!(
        request.options.workers,
        NonZeroUsize::new(2).map(Workers::Count)
    );
}

#[test]
fn workers_auto_is_case_insensitive() {
    for value in ["auto", "AUTO", "AuTo"] {
        let request = check(&["-workers", value, "Model"]);
        assert_eq!(request.options.workers, Some(Workers::Auto));
    }
}

#[cfg(unix)]
#[test]
fn keeps_non_unicode_paths_in_the_interface() {
    use std::os::unix::ffi::OsStringExt as _;

    let root = OsString::from_vec(b"nested/M\xff.tla".to_vec());
    let config = OsString::from_vec(b"nested/C\xfe.cfg".to_vec());
    let Command::Check(request) =
        parse_args([OsString::from("-config"), config.clone(), root.clone()]).unwrap()
    else {
        panic!("expected check request");
    };
    assert_eq!(request.root.as_os_str(), root);
    assert_eq!(request.config.unwrap().as_os_str(), config);
}

#[test]
fn run_reports_output_io_errors_through_the_supplied_stream() {
    struct BrokenOutput;

    impl Write for BrokenOutput {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut stderr = Vec::new();
    assert_eq!(run(["--help"], &mut BrokenOutput, &mut stderr), 1);
    assert!(String::from_utf8(stderr).unwrap().contains("stdout"));
}
