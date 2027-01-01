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
        "---- MODULE Spec ----\nEXTENDS Integers, FiniteSets\nCONSTANT m\nVARIABLES n, x\nInit == n = 0 /\\ x = {{}}\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = {value}\n        \\/ n > 0 /\\ (({condition}) \\in BOOLEAN) /\\ n' = 2 /\\ x' = x\nInv == TRUE\n====\n"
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

/// TLC sorts the sets of a `UNION` when it reads an element, not before.
#[test]
fn a_union_that_nobody_reads_does_not_stop() {
    let records = r#"UNION {x, {[a |-> "q"]}}"#;
    for (value, condition, expected) in [
        ("[a : {1}]", format!(r"{{}} \subseteq {records}"), 0),
        (
            "[a : {1}]",
            format!(r"LET u == {records} IN {{}} \subseteq u"),
            0,
        ),
        ("[a : {1}]", format!(r"TRUE \/ [a |-> 1] \in {records}"), 0),
        ("[a : {1}]", format!(r"[a |-> 1] \in {records}"), 75),
        (
            r"{1} \X {1}",
            r#"{} \subseteq UNION {x, {<<"q", 1>>}}"#.to_owned(),
            0,
        ),
        (
            "[1..2 -> {1}]",
            r#"{} \subseteq UNION {x, {<<"q", 1>>}}"#.to_owned(),
            0,
        ),
        ("{1}", r#"{} \subseteq UNION {x, {"q"}}"#.to_owned(), 75),
    ] {
        assert_exits(value, &condition, expected);
    }
}

#[test]
fn a_union_compares_sets_of_the_same_size() {
    for (sets, item, expected) in [
        (r#"[a : {1}], [a : {"q"}]"#, "[a |-> 1]", 75),
        (r#"[a : {1, 2}], [a : {"q"}]"#, r#"[a |-> "q"]"#, 0),
        (r#"SUBSET {1}, SUBSET {"q"}"#, "{}", 75),
        (r"[a : 1..3000], [a : 2..3001]", "[a |-> 1]", 0),
        ("[1..2 -> {1}], [2..3 -> {1}]", "<<1, 1>>", 0),
    ] {
        assert_exits("0", &format!(r"{item} \in UNION {{{sets}}}"), expected);
    }
}

/// `S \cup T \subseteq U` reads one set after the other.
#[test]
fn a_subset_test_reads_the_parts_of_a_union_in_turn() {
    for (left, right, expected) in [
        (r#"[a : {1}] \cup [a : {"q"}]"#, "{}", 0),
        (r#"{{1}} \cup SUBSET {"q"}"#, "{{1}}", 0),
        (r#"[a : 1..2] \cup [a : {"q"}]"#, "{[a |-> 1]}", 0),
        (r#"[a : 1..2] \cup {[a |-> "q"]}"#, "{[a |-> 1]}", 75),
        (r#"[a : {1}] \cup [a : {"q"}]"#, "[a : {1}]", 75),
        (r"[a : {1}] \cup Nat", "{}", 3),
        (r#"UNION {[a : {"q"}], [a : 1..2]}"#, "{}", 0),
        (r#"UNION {[a : {"q"}], [a : 1..2]}"#, r#"{[a |-> "q"]}"#, 75),
        (r#"UNION {[a : {"q"}], [a : {1}]}"#, "{}", 75),
    ] {
        assert_exits("0", &format!(r"({left}) \subseteq {right}"), expected);
    }
}

/// TLC lists a filter when it sorts it after another set, and keeps the first.
#[test]
fn a_union_keeps_a_filter_that_comes_first() {
    for (sets, expected) in [
        ("Filtered", 75),
        ("Filtered, {[a |-> 0]}", 75),
        ("Filtered, {[a |-> 0], [a |-> 1]}", 75),
        (r"Filtered, {r \in [a : 0..1] : r.a = 1}", 75),
        ("{[a |-> 1]}, Filtered", 0),
        ("{[a |-> 1]}, {[a |-> 2]}, Filtered", 0),
    ] {
        let condition = format!(r"<<0, 0>> \in UNION {{{sets}}}");
        assert_exits("0", &condition, expected);
    }
}

/// `IsFiniteSet` asks each part, which sorts a `UNION` in it.
#[test]
fn is_finite_set_asks_the_parts_of_a_set() {
    let union = r#"UNION {{<<"q", 1>>}, [1..2 -> {1}]}"#;
    for (set, expected) in [
        (format!("SUBSET {union}"), 75),
        (format!("[a : {union}]"), 75),
        (format!(r"({union}) \X {{1}}"), 75),
        (format!("[1..2 -> {union}]"), 75),
        (format!(r"{{v \in ({union}) : TRUE}}"), 75),
        (format!(r"({union}) \cap (SUBSET {{1}})"), 75),
        (format!(r"(SUBSET {{1}}) \cap ({union})"), 0),
        (r"(SUBSET {1}) \cap Nat".to_owned(), 0),
        (r"{v \in Nat : v < 2}".to_owned(), 75),
        (r"Nat \cap Int".to_owned(), 75),
        (r"Int \ Nat".to_owned(), 75),
        (r"Int \ {1}".to_owned(), 0),
    ] {
        let condition = format!(r"IsFiniteSet({set}) \in BOOLEAN");
        assert_eq!(
            exits_after_a_step("{}", &condition),
            [Some(expected); 4],
            "{set}"
        );
    }
}

/// A product or a set of records with an empty part is finite.
#[test]
fn a_set_with_an_empty_part_is_finite() {
    for (set, expected) in [
        (r"{} \X Nat", 0),
        (r"Nat \X {}", 0),
        (r"{1} \X Nat \X {}", 0),
        (r"Nat \X (1..0)", 0),
        (r"Nat \X {v \in SUBSET {1} : FALSE}", 0),
        (r"(Nat \X {}) \X Nat", 0),
        ("[a : {}, b : Nat]", 0),
        ("[a : Nat, b : {}]", 0),
        (r"({} \X Nat) \ ({} \X Nat)", 0),
        (r"(Nat \X {}) \cap Nat", 0),
        (r"UNION {{} \X Nat, {1}}", 0),
        (r"[Int -> {}] \X Nat", 0),
        (r"Seq([Int -> {}])", 0),
        (r"(SUBSET {}) \X Nat", 12),
        (r"(SUBSET (1..65)) \X Nat", 12),
        (r"(UNION {SUBSET (1..40)}) \X Nat", 12),
        (r"{s \in SUBSET (1..30) : TRUE} \X Nat", 12),
        (r"[1..10000000 -> {1}] \X Nat", 12),
        (r"{1} \X Nat", 12),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers, Sequences, FiniteSets\nCONSTANT m\nVARIABLE x\nInit == x = 0\nNext == x' = 1\nInv == x = 0 \\/ IsFiniteSet({set})\n====\n"
        );
        assert_eq!(run(&spec), [Some(expected); 4], "{set}");
    }
}

/// TLC evaluates a constant once, and lists it when a variable holds it.
#[test]
fn a_constant_that_a_variable_holds_is_listed() {
    let definitions = r"C == {p \in (1..3) \X (1..3) : p[1] < p[2]}
Large == {p \in (1..100) \X (1..100) : p[1] < p[2]}
Same(s) == s
Alias == C
Part == [a |-> C]";
    for (value, condition, expected) in [
        ("C", r"[a |-> 1] \in C", 0),
        ("Same(C)", r"[a |-> 1] \in C", 0),
        ("IF TRUE THEN C ELSE {}", r"[a |-> 1] \in C", 0),
        ("LET s == C IN s", r"[a |-> 1] \in C", 0),
        ("Part", r"[a |-> 1] \in C", 0),
        (r"CHOOSE s \in {C} : TRUE", r"[a |-> 1] \in C", 0),
        ("Alias", r"[a |-> 1] \in C", 0),
        ("C", r"[a |-> 1] \in Alias", 0),
        ("Large", r"[a |-> 1] \in Large", 0),
        ("C", r"[a |-> 1] \in (x \cup C)", 0),
        (r"CHOOSE s \in SUBSET C : TRUE", r"[a |-> 1] \in C", 0),
        ("{}", r"[a |-> 1] \in C", 75),
        (r"C \ {<<1, 2>>}", r"[a |-> 1] \in C", 75),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLE x\n{definitions}\nInit == x = {value}\nNext == x' = x\nInv == ({condition}) \\/ TRUE\n====\n"
        );
        assert_eq!(run(&spec), [Some(expected); 4], "{value}: {condition}");
    }
}

/// Definitions that the configuration does not use change nothing.
#[test]
fn an_unused_definition_does_not_list_a_constant() {
    for (unused, next, expected) in [
        ("Unused == x' = C", "x' = x", 75),
        ("Unused == x = <<C>>[1]", "x' = x", 75),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLE x\nC == {{p \\in (1..3) \\X (1..3) : p[1] < p[2]}}\n{unused}\nInit == x = {{}}\nNext == {next}\nInv == [a |-> 1] \\notin C\n====\n"
        );
        assert_eq!(run(&spec), [Some(expected); 4], "{unused}");
    }
}

/// An item can be in one of the sets of a union and not in the others. TLC
/// finds it, and then sees that it was removed.
#[test]
fn a_removed_element_does_not_stop() {
    for (value, item, expected) in [
        (r"({<<1, 1>>} \cup [a : {1}]) \ {<<1, 1>>}", "<<1, 1>>", 0),
        (
            r"({<<1, 1>>} \cup {r \in [a : 1..2] : r.a = 1}) \ {<<1, 1>>}",
            "<<1, 1>>",
            0,
        ),
        (
            r"([1..2 -> {1}] \cup [a : {1}]) \ {<<1, 1>>}",
            "<<1, 1>>",
            0,
        ),
        (r"[a : {1, 2}] \ {[a |-> 1]}", "<<1, 1>>", 75),
    ] {
        assert_exits(value, &format!(r"{item} \in x"), expected);
        let inline = format!(r"{item} \in ({value})");
        assert_exits("0", &inline, expected);
    }
}

/// The same after the union was stored. An item that TLC cannot convert is not
/// one of the removed elements if it could convert all of those.
#[test]
fn a_removed_element_of_the_same_kind_changes_nothing() {
    for (added, expected) in [("[a |-> 3]", 75), ("<<1, 1>>", 0)] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLES n, x\nInit == n = 0 /\\ x = [a : {{1, 2}}]\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = x \\cup {{{added}}}\n        \\/ n = 1 /\\ n' = 2 /\\ x' = x \\ {{{added}}}\n        \\/ n = 2 /\\ <<1, 1>> \\notin x /\\ n' = 3 /\\ x' = x\nInv == TRUE\n====\n"
        );
        assert_eq!(
            run_with(&spec, "CHECK_DEADLOCK FALSE\n"),
            [Some(expected); 4],
            "{added}"
        );
    }
}

/// A `UNION` in a variable drops a set that equals an earlier one.
#[test]
fn a_stored_union_drops_equal_sets() {
    for (union, expected) in [
        ("UNION {{}, [a : {}]}", 0),
        ("UNION {[a : {}], {}}", 75),
        (r"UNION {{}, {} \X {1}, {5}}", 0),
        (r"{} \cup [a : {}]", 75),
        ("UNION {{}, [a : {1}]}", 75),
    ] {
        assert_exits(union, r"7 \in x", expected);
    }
}

/// The VM replaces an element in one step.
#[test]
fn a_replaced_element_does_not_stop() {
    for (value, expected) in [
        (r"{1} \cup [a : {}]", 0),
        (r"{1, 7} \cup [a : {}]", 0),
        (r"{1} \cup [a : {5}]", 75),
    ] {
        let spec = format!(
            "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLES n, x\nInit == n = 0 /\\ x = {value}\nNext == \\/ n = 0 /\\ n' = 1 /\\ x' = (x \\ {{1}}) \\cup {{2}}\n        \\/ n = 1 /\\ ~(1 \\in x) /\\ UNCHANGED <<n, x>>\nInv == TRUE\n====\n"
        );
        assert_eq!(
            run_with(&spec, "CHECK_DEADLOCK FALSE\n"),
            [Some(expected); 4],
            "{value}"
        );
    }
}

/// The set in a `LET` keeps the sets that it was made of.
#[test]
fn a_named_set_keeps_its_parts() {
    let both = r#"([a : {1, 2}] \cup {[a |-> "q"]})"#;
    for (set, expected) in [
        (format!(r"{both} \cap [a : {{}}]"), 75),
        (format!(r"{both} \ {both}"), 75),
        (r#"{[a |-> "q"]} \cap [a : {}]"#.to_owned(), 0),
    ] {
        let test = format!(r"LET u == {set} IN [a |-> 1] \in u");
        assert_eq!(
            exits_after_a_step("{}", &test),
            [Some(expected); 4],
            "{set}"
        );
    }
}

/// TLC compares an item with what the domain of a filter is made of.
#[test]
fn a_filter_in_a_union_keeps_its_domain() {
    for (item, expected) in [(r#"<<"q", x>>"#, 75), ("<<1, x>>", 0)] {
        let filter = r"{p \in {0} \X {0} : FALSE}";
        assert_exits(
            "0",
            &format!(r"{item} \in ({filter} \cup {{<<0>>}})"),
            expected,
        );
    }
}

/// TLC tests an item against the domain first if it does not list the domain.
#[test]
fn a_filter_over_an_unlisted_set_is_evaluated_for_its_items() {
    let fails = r"1 \div (i - x) = 0";
    for (domain, expected) in [
        ("UNION {1..2}", 0),
        (r"(1..2) \cup (1..1)", 75),
        ("UNION {{1, 2}}", 75),
        ("1..2", 75),
    ] {
        let condition = format!(r"3 \in {{i \in {domain} : {fails}}}");
        assert_exits("2", &condition, expected);
    }
}

#[test]
fn an_integer_in_a_range_is_converted_too() {
    let spec = "---- MODULE Spec ----\nEXTENDS Integers\nCONSTANT m\nVARIABLE x\nInit == x = 1\nNext == x' = 2\nInv == x = 1 \\/ x \\notin UNION {{1}, [a : {}]}\n====\n";
    assert_eq!(run(spec), [Some(75); 4]);
    let kept = r#"LET u == {r \in [a : {"q"}] : x = 1} IN x = 1 \/ [a |-> 2] \in u"#;
    assert_exits("2", kept, 75);
}

/// A set keeps how TLC holds it when a state or the VM makes it from others.
#[test]
fn a_set_made_from_unlisted_ones_is_not_listed() {
    for (value, condition, expected) in [
        // `UNION` of intervals and a stored filter are kept as they are.
        (
            "UNION {1..2, 1..2}",
            r#"((UNION {{v \in x : TRUE}, {"q"}}) \cap {}) = {}"#,
            0,
        ),
        (
            r"{v \in [1..2 -> {1}] : v # <<1, 1>>}",
            r#"DOMAIN [z \in {1} |-> (UNION {x, {"q"} \X {1}}) \cap (x \cup {<<1, 1>>})] = {1}"#,
            0,
        ),
        (
            r#"{v \in SUBSET {"q"} : n = 0}"#,
            r#"DOMAIN [z \in {1} |-> (UNION {x, {{"q"}}}) \cup {{}, {1}}] = {1}"#,
            0,
        ),
        (
            r#"{v \in SUBSET {"q"} : TRUE}"#,
            r"{} \subseteq ((x \cup {{1}}) \cup {{2}})",
            0,
        ),
        // `UNION` lists a filter to compare it.
        (
            r#"{"q"} \X {1}"#,
            r#"<<1, 1>> \in UNION {{1} \X {1}, {v \in [1..2 -> {"q"}] : v = <<1>>}}"#,
            0,
        ),
        (
            "{1}",
            r#"IsFiniteSet((SUBSET {1}) \cup UNION {[1..2 -> {1}], {"q"} \X {1}})"#,
            75,
        ),
        // Sets of different sizes are not compared further.
        (
            r"[1..2 -> {1}]",
            r"<<1>> \in UNION {UNION {(1..2) \X {1}, {<<1, 1>>}}, x}",
            0,
        ),
        // An item is tested against each set that another was made from.
        (r#"[a : {"q"}]"#, r"[a |-> 2] \in (x \cap (x \ x))", 75),
        (r#"[a : {"q"}]"#, r"[a |-> 2] \in (x \ x)", 75),
        // Listed sets are compared although nothing reads them.
        ("{1}", r#"({} \cap UNION {{{}, {1}}, {{"q"}}}) = {}"#, 75),
        ("{1}", r#"{} \subseteq {v \in {"q", "r"} : v = 1}"#, 75),
        ("{{1}}", r#"[z |-> {{"q"}} \cup x].z # {}"#, 75),
    ] {
        assert_eq!(
            exits_after_a_step(value, condition),
            [Some(expected); 4],
            "{value}: {condition}"
        );
    }
}
