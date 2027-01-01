//! How many initial states TLC v1.8.0 generates. Expected counts come from TLC.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

fn assert_generated(init: &str, generated: usize, distinct: usize) {
    let dir = TempDir::new().expect("tempdir");
    let spec = format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLES x, y\nInit == {init}\nNext == UNCHANGED <<x, y>>\n====\n"
    );
    fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
    fs::write(dir.path().join("Spec.cfg"), "INIT Init\nNEXT Next\n").expect("write cfg");
    let expected = format!("{generated} states generated, {distinct} distinct");
    for typed in ["", "off"] {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(dir.path())
            .env("DIODOR_TYPED", typed)
            .arg("Spec.tla")
            .output()
            .expect("run diodor");
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            text.contains(&expected),
            "{init}: expected {expected}\n{text}"
        );
    }
}

#[test]
fn a_complete_state_is_only_tested() {
    for (init, generated, distinct) in [
        (r"x = 0 /\ y = 0 /\ (TRUE \/ TRUE)", 2, 1),
        (r"x = 0 /\ (TRUE \/ TRUE) /\ y = 0", 3, 1),
        (r"(TRUE \/ TRUE) /\ x = 0 /\ y = 0", 3, 1),
        (r"x \in 0..1 /\ y \in 0..x /\ (x = y \/ y < 5)", 6, 3),
        (
            r"x = 0 /\ (\E i \in 0..1 : y = 0) /\ (\E i \in 0..1 : y = 0)",
            3,
            1,
        ),
    ] {
        assert_generated(init, generated, distinct);
    }
}

#[test]
fn a_union_of_intervals_repeats_elements() {
    for (init, generated, distinct) in [
        (r"y = 0 /\ x \in UNION {0..1, 1..2}", 7, 3),
        (r"y = 0 /\ x \in UNION {{0, 1}, {1}}", 4, 2),
        (r"y = 0 /\ x \in UNION {0..1, {1}}", 5, 2),
        (r"y = 0 /\ x \in (0..1) \cup (1..2)", 6, 3),
        (r"y = 0 /\ x \in UNION {y..1, 1..2}", 7, 3),
    ] {
        assert_generated(init, generated, distinct);
    }
}
