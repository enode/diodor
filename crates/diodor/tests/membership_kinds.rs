//! What TLC v1.8.0 does when an item cannot be converted to what a set holds.
//! Every expected exit code comes from TLC, which stops with 75.

#![cfg(test)]

use std::fs;
use std::process::Command;

use tempfile::TempDir;

/// Exit codes with the typed engine, without it, with checked VM programs, and
/// without VM programs.
fn exits(init: &str, condition: &str) -> [Option<i32>; 4] {
    run(&format!(
        "---- MODULE Spec ----\nEXTENDS Integers, Sequences\nCONSTANT m\nVARIABLE x\nR == [a : 0..1]\nP == (0..1) \\X (0..1)\nFiltered == {{r \\in [a : 0..1] : r.a = 0}}\nInit == x = {init}\nNext == x' = x\nInv == ({condition}) \\/ TRUE\n====\n"
    ))
}

/// The same when `x` gets its value in one step and the next step tests it.
fn exits_after_a_step(value: &str, condition: &str) -> [Option<i32>; 4] {
    run(&format!(
        "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLES n, x\nInit == n = 0 /\\ x = {{}}\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = {value}\n        \\/ n > 0 /\\ (({condition}) \\in BOOLEAN) /\\ n' = 2 /\\ x' = x\nInv == TRUE\n====\n"
    ))
}

fn run(spec: &str) -> [Option<i32>; 4] {
    run_with(spec, "")
}

fn run_with(spec: &str, more: &str) -> [Option<i32>; 4] {
    let dir = TempDir::new().expect("tempdir");
    fs::write(dir.path().join("Spec.tla"), spec).expect("write tla");
    let cfg = format!("CONSTANT m = m\nINIT Init\nNEXT Next\nINVARIANT Inv\n{more}");
    fs::write(dir.path().join("Spec.cfg"), cfg).expect("write cfg");
    [("", ""), ("off", ""), ("off", "check"), ("off", "off")].map(|(typed, vm)| {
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
        [Some(expected); 4],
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

#[test]
fn a_stored_union_does_not_mix_its_parts() {
    for (item, condition, expected) in [
        (r#"({1} \X {"a"}) \cup ({2} \X {1})"#, r"<<2, 2>> \in x", 0),
        (
            r"[a : {1}, b : {1}] \cup [c : {1}]",
            r#"[a |-> 2, b |-> "s"] \in x"#,
            0,
        ),
        (
            r#"[a : {1}, b : {1}] \cup [b : {"s"}, c : {1}]"#,
            r#"[b |-> 0, c |-> "s"] \in x"#,
            75,
        ),
        (
            r#"({1} \X {"a"}) \cup ({2} \X {1})"#,
            r#"<<2, "a">> \in x"#,
            75,
        ),
        (
            r#"[{1} -> {1}] \cup [{2} -> {"a"}]"#,
            r"[i \in {2} |-> 2] \in x",
            75,
        ),
        (r#"({1} \X {"a"}) \cup ({2} \X {1})"#, r"7 \in x", 75),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn the_values_of_a_function_are_tested_in_the_order_of_its_keys() {
    for (item, condition, expected) in [
        (
            r#"[{"a", "b"} -> {1}]"#,
            r#"[k \in {"b", "a"} |-> IF k = "a" THEN 2 ELSE "s"] \in x"#,
            0,
        ),
        (
            r#"[{"a", "b"} -> {1}]"#,
            r#"[k \in {"b", "a"} |-> IF k = "a" THEN 1 ELSE "s"] \in x"#,
            75,
        ),
        (
            r#"[{"a", "b"} -> {1}]"#,
            r#"[k \in {"b", "a"} |-> IF k = "a" THEN "s" ELSE 2] \in x"#,
            75,
        ),
        ("[1..2 -> {1}]", r#"<<2, "s">> \in x"#, 0),
        ("[1..2 -> {1}]", r#"<<1, "s">> \in x"#, 75),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn a_filter_inside_another_value_is_a_plain_set() {
    for (item, condition, expected) in [
        (r"<<{r \in [a : 0..1] : FALSE}>>", r"1 \in x[1]", 0),
        (
            r"[k |-> {r \in [a : 0..1] : r.a = 0}]",
            r"<<0, 0>> \in x.k",
            0,
        ),
        (
            r"[[k |-> 0] EXCEPT !.k = {r \in [a : 0..1] : r.a = 0}]",
            r"<<0, 0>> \in x.k",
            0,
        ),
        ("<<Filtered>>", r"<<0, 0>> \in x[1]", 0),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn a_filter_over_a_stored_set_is_evaluated_for_its_items() {
    for (item, condition, expected) in [
        ("[a : {1}]", r"[a |-> 2] \in {r \in x : 1 \div 0 = 0}", 0),
        ("[a : {1}]", r"[a |-> 2] \in {r \in x : r.b = 0}", 0),
        ("[a : {1}]", r"[a |-> 1] \in {r \in x : r[1] = 0}", 75),
        ("SUBSET {1}", r"{2} \in {r \in x : r[1] = 0}", 0),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn an_item_of_a_power_set_is_a_set() {
    for (item, condition, expected) in [
        ("SUBSET {1}", r"m \in x", 75),
        ("SUBSET {1}", r"{m} \in x", 0),
        ("{{1}}", r"m \in x", 0),
        ("SUBSET {1}", r"1 \in x", 75),
    ] {
        assert_exits(item, condition, expected);
    }
}

#[test]
fn a_union_keeps_the_first_of_two_equal_sets() {
    let item = r"[i \in 0..1 |-> 0]";
    for (set, expected) in [
        ("UNION {{[a |-> 0]}, x}", 0),
        ("UNION {x, {[a |-> 0]}}", 75),
        ("UNION {{[a |-> 1]}, x}", 75),
        (r"UNION ({{[a |-> 0]}} \cup {x})", 0),
    ] {
        assert_exits("[a : {0}]", &format!(r"{item} \in {set}"), expected);
    }
}

#[test]
fn a_set_made_from_one_in_a_later_state_converts_an_item() {
    for (value, condition, expected) in [
        ("[a : 0..1]", r"<<0>> \in (x \ x)", 75),
        ("[a : 0..1]", r"<<0>> \in (x \cap {})", 0),
        ("[a : 0..1]", r"<<0>> \in ({} \cap x)", 0),
        ("[a : {}]", r"<<0>> \in (x \cup {})", 75),
        (r"[a : {0}] \ [a : {0}]", r"<<0>> \in x", 75),
        (r"[a : {0}] \ [a : {0}]", r"<<0, 1>> \in x", 75),
        ("SUBSET {1}", r"<<0, 1>> \in (x \ x)", 75),
        (
            "[a : {0}]",
            r"[i \in 0..1 |-> 0] \in UNION {{[a |-> 1]}, x}",
            75,
        ),
        ("{[a |-> 0]}", r"[i \in 0..1 |-> 0] \in (x \ x)", 0),
    ] {
        assert_eq!(
            exits_after_a_step(value, condition),
            [Some(expected); 4],
            "{value}: {condition}"
        );
    }
}

/// The elements do not tell how TLC holds the set.
#[test]
fn a_union_with_an_unlisted_set_converts_an_item() {
    for (value, item) in [
        (r"{1} \cup [a : {}]", "2"),
        (r"((SUBSET {}) \ {{}}) \cup {1}", "2"),
        (r"((SUBSET {}) \ {{}}) \cup {1}", "m"),
        (r"((1..8) \X (1..6)) \cup [a : {}]", "<<1, 9>>"),
        (r"{<<1, 2>>} \cup [a : {}]", "<<1, 9>>"),
        (r"{1} \cup [1..2 -> {}]", "2"),
        (r"{{1}} \cup ({} \X {1})", "{2}"),
        (r"{[a |-> 1]} \cup ({} \X {1})", "[a |-> 2]"),
        ("UNION {{1}, [a : {}]}", "2"),
    ] {
        let test = format!(r"{item} \in x");
        assert_exits(value, &test, 75);
        assert_eq!(
            exits_after_a_step(value, &test),
            [Some(75); 4],
            "{value}: {test}"
        );
    }
    assert_exits(r"{1} \cup [a : {}]", r"1 \in x", 0);
    assert_exits(r"{1} \cup [a : {}]", r"{2} \subseteq x", 75);
}

/// A set made in the VM, as a mask over a constant set, is still not listed.
#[test]
fn a_set_made_from_an_unlisted_one_converts_an_item() {
    for (change, made) in [(r"x \ S", "{}"), (r"x \cap T", "{[a |-> 1]}")] {
        let spec = format!(
            "---- MODULE Spec ----\nCONSTANT m\nVARIABLE x\nS == {{[a |-> 1], [a |-> 2]}}\nT == {{[a |-> 1], [a |-> 3]}}\nInit == x = [a : {{1, 2}}]\nNext == x' = {change}\nInv == (x = {made}) => (1 \\notin x)\n====\n"
        );
        assert_eq!(run(&spec), [Some(75); 4], "{change}");
    }
}

/// Equal states whose domains hold sets that TLC holds in different ways.
#[test]
fn a_set_in_a_domain_converts_an_item() {
    let spec = "---- MODULE Spec ----\nEXTENDS TLC\nCONSTANT m\nVARIABLES n, x\nInit == (n = 0 /\\ x = ({} :> 0)) \\/ (n = 1 /\\ x = ([a : {}] :> 0))\nNext == UNCHANGED <<n, x>>\nInv == \\A s \\in DOMAIN x : 1 \\notin s\n====\n";
    assert_eq!(run(spec), [Some(75); 4]);
}

#[test]
fn a_view_does_not_change_a_set() {
    for (value, expected) in [("[a : {}]", 75), ("[a : {1}]", 75), ("{}", 0)] {
        let spec = format!(
            "---- MODULE Spec ----\nCONSTANT m\nVARIABLE x\nInit == x = {value}\nNext == x' = x\nInv == TRUE\nV == IF 1 \\in x THEN 1 ELSE 0\n====\n"
        );
        assert_eq!(run_with(&spec, "VIEW V\n"), [Some(expected); 4], "{value}");
    }
}
