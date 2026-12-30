//! `CHOOSE` takes the first string in the order in which TLC v1.8.0 meets them.
//! TLC reads a module of its own before the specification's strings, which puts
//! names such as `d`, `level` and `state` first. Expected values come from TLC.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

/// The element that `CHOOSE` takes, as the one with which the invariant holds.
fn chosen(extends: &str, set: &[&str], flags: &[&str]) -> Vec<String> {
    let elements: Vec<_> = set.iter().map(|text| format!("\"{text}\"")).collect();
    let holds = |element: &&String| {
        let dir = TempDir::new().expect("tempdir");
        let spec = format!(
            "---- MODULE Spec ----\n{extends}\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == (CHOOSE s \\in {{{}}} : TRUE) = {element}\n====\n",
            elements.join(", ")
        );
        fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
        let cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
        fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(dir.path())
            .args(flags)
            .arg("Spec.tla")
            .output()
            .expect("run diodor");
        output.status.success()
    };
    elements.iter().filter(holds).cloned().collect()
}

#[test]
fn names_that_tlc_uses_come_first() {
    for (set, first) in [
        (["c", "d"], "\"d\""),
        (["q", "p"], "\"p\""),
        (["ready", "state"], "\"state\""),
        (["mine", "level"], "\"level\""),
        (["y1", "x1"], "\"y1\""),
    ] {
        for extends in ["", "EXTENDS Integers", "EXTENDS TLC, Sequences"] {
            assert_eq!(chosen(extends, &set, &[]), [first], "{extends} {set:?}");
        }
    }
}

#[test]
fn without_the_trace_module_only_named_modules_come_first() {
    let flag = ["-noGenerateSpecTE"];
    assert_eq!(chosen("EXTENDS Integers", &["c", "d"], &flag), ["\"c\""]);
    assert_eq!(
        chosen("EXTENDS Integers", &["ready", "state"], &flag),
        ["\"ready\""]
    );
    assert_eq!(chosen("EXTENDS TLC", &["c", "d"], &flag), ["\"d\""]);
}
