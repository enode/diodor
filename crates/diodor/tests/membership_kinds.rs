//! What TLC v1.8.0 does when an item cannot be converted to what a set holds.
//! Every expected exit code comes from TLC, which stops with 75.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

/// Exit codes with the typed engine, without it, and with checked VM programs.
fn exits(init: &str, condition: &str) -> [Option<i32>; 3] {
    let dir = TempDir::new().expect("tempdir");
    let spec = format!(
        "---- MODULE Spec ----\nEXTENDS Integers, Sequences\nCONSTANT m\nVARIABLE x\nR == [a : 0..1]\nP == (0..1) \\X (0..1)\nFiltered == {{r \\in [a : 0..1] : r.a = 0}}\nInit == x = {init}\nNext == x' = x\nInv == ({condition}) \\/ TRUE\n====\n"
    );
    fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
    let cfg = "CONSTANT m = m\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
    [("", ""), ("off", ""), ("off", "check")].map(|(typed, vm)| {
        let output = Command::new(env!("CARGO_BIN_EXE_diodor"))
            .current_dir(dir.path())
            .env("DIODOR_TYPED", typed)
            .env("DIODOR_VM", vm)
            .arg("Spec.tla")
            .output()
            .expect("run diodor");
        output.status.code()
    })
}

fn assert_exits(item: &str, condition: &str, expected: i32) {
    assert_eq!(
        exits(item, condition),
        [Some(expected); 3],
        "{item}: {condition}"
    );
}

#[test]
fn only_a_model_value_is_outside_every_set() {
    for set in [
        "[1..2 -> 0..1]",
        "[a : 0..1]",
        r"(0..1) \X (0..1)",
        "Seq(0..1)",
        "R",
        "P",
    ] {
        assert_exits("m", &format!(r"x \in {set}"), 0);
        for item in ["7", r#""a""#, "TRUE", "{0}", "0..1"] {
            assert_exits(item, &format!(r"x \in {set}"), 75);
        }
    }
}

#[test]
fn functions_convert_by_their_keys() {
    let records = "[a : 0..1]";
    let tuples = r"(0..1) \X (0..1)";
    for (item, set, expected) in [
        ("<<>>", records, 0),
        ("<<0>>", records, 75),
        (r"[i \in {1, 2} |-> 0]", records, 75),
        (r#"[i \in {"b"} |-> 0]"#, records, 0),
        (r#"[i \in {m, "a"} |-> 0]"#, records, 75),
        ("[a |-> 0]", tuples, 75),
        (r"[i \in {2, 3} |-> 0]", tuples, 0),
        (r"[i \in {1, 2} |-> 0]", tuples, 0),
        (r"[i \in {m} |-> 0]", tuples, 75),
        ("<<0>>", tuples, 0),
        (r"[i \in {2, 3} |-> 0]", "Seq(0..1)", 75),
        (r"[i \in {2, 1} |-> 0]", "Seq(0..1)", 0),
        ("[a |-> 0]", "Seq(0..1)", 75),
        ("<<0>>", "[1..2 -> 0..1]", 0),
        ("[a |-> 0]", "[1..2 -> 0..1]", 0),
        // Listed when the constant is evaluated.
        ("<<0>>", "R", 75),
        ("[a |-> 0]", "P", 75),
        ("[a |-> 0, b |-> 1]", "R", 0),
        ("<<0, 7>>", "P", 0),
    ] {
        assert_exits(item, &format!(r"x \in {set}"), expected);
    }
}

#[test]
fn every_way_to_test_an_item_stops() {
    for condition in [
        r"x \notin [a : 0..1]",
        r"{x} \subseteq [a : 0..1]",
        r"{x} \in SUBSET [a : 0..1]",
        r"[f |-> x] \in [f : [a : 0..1]]",
        r"<<x>> \in [1..1 -> [a : 0..1]]",
        r"<<x, 1>> \in [a : 0..1] \X {1}",
        r"\E y \in {x} : y \in [a : 0..1]",
        r"x \in {y \in [a : 0..1] : TRUE}",
        r"x \in [a : 0..1] \cup {[b |-> 1]}",
        r"x \in [a : 0..1] \cap [a : 0..1]",
        r"x \in [a : 0..1] \ {[a |-> 1]}",
        r"x \in [a : 0..1] \cup [b : 0..1]",
        r"x \in (IF x = x THEN [a : 0..1] ELSE {})",
        r"x \in R \cup {[b |-> 1]}",
    ] {
        assert_exits("<<0>>", condition, 75);
        assert_exits("[a |-> 0]", condition, 0);
    }
}

/// TLC compares the fields in the order of their names, here `a` and then `b`.
#[test]
fn a_field_of_another_type_comes_before_a_missing_one() {
    for (item, expected) in [
        (r#"[a |-> "q", c |-> 0]"#, 75),
        (r#"[b |-> "q", c |-> 0]"#, 0),
        (r#"[a |-> 7, b |-> "q"]"#, 0),
        (r#"[a |-> 0, b |-> "q"]"#, 75),
    ] {
        assert_exits(item, r"x \in [a : 0..1, b : 0..1]", expected);
        assert_exits(item, r"x \in [b : 0..1, a : 0..1]", expected);
    }
}

#[test]
fn a_stored_filter_is_a_plain_set() {
    for (item, condition, expected) in [
        (r"{r \in [a : 0..1] : r.a = 0}", r"<<0, 0>> \in x", 0),
        (
            r"[k |-> {r \in [a : 0..1] : r.a = 0}]",
            r"<<0, 0>> \in x.k",
            0,
        ),
        ("Filtered", r"<<0, 0>> \in x", 0),
        (
            r"{r \in (0..1) \X (0..1) : r[1] = 0}",
            r"[a |-> 0, b |-> 0, c |-> 0] \in x",
            0,
        ),
        ("0", r"<<0, 0>> \in {r \in [a : 0..1] : r.a = 0}", 75),
        ("0", r"<<0, 0>> \in Filtered", 75),
        (
            "0",
            r"LET k == {r \in [a : 0..1] : r.a = 0} IN <<0, 0>> \in k",
            75,
        ),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn other_stored_sets_convert_an_item() {
    for (item, condition, expected) in [
        ("[a : 0..1]", r"<<0, 0>> \in x", 75),
        (r"[a : 0..1] \cup [b : 0..1]", r"<<0, 0>> \in x", 75),
        (r"[a : 0..1] \ {[a |-> 0]}", r"<<0, 0>> \in x", 75),
        (r"[a : 0..1] \cap [a : 0..0]", r"<<0, 0>> \in x", 75),
        ("UNION {[a : 0..1], [b : 0..1]}", r"<<0, 0>> \in x", 75),
        ("[a : 0..1]", r"<<0, 0>> \in {r \in x : r.a = 0}", 75),
        ("[k |-> [a : 0..1]]", r"<<0, 0>> \in x.k", 75),
        ("{[a |-> 0]}", r"<<0, 0>> \in x", 0),
        ("[a : 0..1]", r"[b |-> 0] \in x", 0),
        ("[a : 0..1]", r"m \in x", 0),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn an_empty_set_remembers_what_it_was() {
    for (item, condition, expected) in [
        ("[a : {}]", r"0 \in x", 75),
        ("[a : {}]", r"<<1>> \in x", 75),
        ("[a : {}]", r"[a |-> 0] \in x", 0),
        ("[{1} -> {}]", r"0 \in x", 75),
        (r"{} \X {1}", r"[a |-> 0] \in x", 75),
        (r"[a : {1}] \ [a : {1}]", r"0 \in x", 75),
        ("[a : {}]", r"0 \in {r \in x : TRUE}", 75),
        (r"{r \in [a : 0..1] : r.a = 7}", r"0 \in x", 0),
        ("{}", r"0 \in x", 0),
    ] {
        assert_exits(item, condition, expected);
    }
}
