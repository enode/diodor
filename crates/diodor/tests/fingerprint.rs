//! Integration tests for opt-in `--fingerprint` 128-bit dedup mode.

#[cfg(test)]
mod tests {
    use std::fs;

    fn run_cli(args: &[&str]) -> (u8, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        let code = diodor::run(owned, &mut out, &mut err);
        (code, String::from_utf8(out).expect("utf8 output"))
    }

    fn write_spec(dir: &std::path::Path, name: &str, tla: &str, cfg: &str) -> (String, String) {
        let tla_path = dir.join(format!("{name}.tla"));
        let cfg_path = dir.join(format!("{name}.cfg"));
        fs::write(&tla_path, tla).expect("write tla");
        fs::write(&cfg_path, cfg).expect("write cfg");
        (
            tla_path.to_string_lossy().into_owned(),
            cfg_path.to_string_lossy().into_owned(),
        )
    }

    #[test]
    fn fingerprint_mode_matches_exact_counts_on_passing_safety_spec() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (tla, cfg) = write_spec(
            tmp.path(),
            "FpCounter",
            "\
---- MODULE FpCounter ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\\ y = 0
Next == (x < 5 /\\ x' = x + 1 /\\ y' = y) \\/ (y < 5 /\\ y' = y + 1 /\\ x' = x) \\/ (x' = 0 /\\ y' = 0)
Inv == x <= 5 /\\ y <= 5
====",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        let (code_exact, out_exact) = run_cli(&["-workers", "2", "-config", &cfg, &tla]);
        let (code_fp1, out_fp1) =
            run_cli(&["--fingerprint", "-workers", "1", "-config", &cfg, &tla]);
        let (code_fp2, out_fp2) =
            run_cli(&["--fingerprint", "-workers", "2", "-config", &cfg, &tla]);
        assert_eq!(code_exact, 0);
        assert_eq!(code_fp1, 0);
        assert_eq!(code_fp2, 0);
        assert!(
            out_exact.contains("36 distinct states found"),
            "{out_exact}"
        );
        assert!(out_fp1.contains("36 distinct states found"), "{out_fp1}");
        assert!(out_fp2.contains("36 distinct states found"), "{out_fp2}");
    }

    #[test]
    fn fingerprint_mode_reconstructs_exact_invariant_and_deadlock_traces() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (tla_inv, cfg_inv) = write_spec(
            tmp.path(),
            "FpInvFail",
            "\
---- MODULE FpInvFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 5 /\\ x' = x + 1
Inv == x < 3
====",
            "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        let (code_exact, out_exact) = run_cli(&["-config", &cfg_inv, &tla_inv]);
        let (code_fp, out_fp) = run_cli(&["--fingerprint", "-config", &cfg_inv, &tla_inv]);
        assert_eq!(code_exact, 12);
        assert_eq!(code_fp, 12);
        assert!(
            out_exact.contains("Invariant Inv is violated."),
            "{out_exact}"
        );
        assert!(out_fp.contains("Invariant Inv is violated."), "{out_fp}");
        assert!(
            out_fp.contains("State 4:") && out_fp.contains("x = 3"),
            "{out_fp}"
        );

        let (tla_dl, cfg_dl) = write_spec(
            tmp.path(),
            "FpDeadlock",
            "\
---- MODULE FpDeadlock ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 2 /\\ x' = x + 1
====",
            "INIT Init\nNEXT Next\n",
        );
        let (code_dl_exact, _) = run_cli(&["-config", &cfg_dl, &tla_dl]);
        let (code_dl_fp, out_dl_fp) = run_cli(&["--fingerprint", "-config", &cfg_dl, &tla_dl]);
        assert_eq!(code_dl_exact, 11);
        assert_eq!(code_dl_fp, 11);
        assert!(out_dl_fp.contains("Deadlock reached."), "{out_dl_fp}");
        assert!(out_dl_fp.contains("x = 2"), "{out_dl_fp}");
    }

    #[test]
    fn fingerprint_mode_falls_back_cleanly_on_liveness_and_supports_symmetry() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (tla_live, cfg_live) = write_spec(
            tmp.path(),
            "FpLive",
            "\
---- MODULE FpLive ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\\ [][Next]_x /\\ WF_x(Next)
Live == <> (x = 2)
====",
            "SPECIFICATION Spec\nPROPERTY Live\n",
        );
        let (code_live, out_live) = run_cli(&["--fingerprint", "-config", &cfg_live, &tla_live]);
        assert_eq!(code_live, 0, "{out_live}");
        assert!(out_live.contains("3 distinct states found"), "{out_live}");

        let (tla_sym, cfg_sym) = write_spec(
            tmp.path(),
            "FpSym",
            "\
---- MODULE FpSym ----
EXTENDS TLC
CONSTANTS A
VARIABLE s
Init == s = {}
Next == \\E a \\in A : s' = s \\union {a}
Sym == Permutations(A)
====",
            "INIT Init\nNEXT Next\nCONSTANTS A = {a1, a2, a3}\nSYMMETRY Sym\n",
        );
        let (code_sym_exact, out_sym_exact) = run_cli(&["-config", &cfg_sym, &tla_sym]);
        let (code_sym_fp, out_sym_fp) = run_cli(&["--fingerprint", "-config", &cfg_sym, &tla_sym]);
        assert_eq!(code_sym_exact, 0);
        assert_eq!(code_sym_fp, 0);
        assert!(
            out_sym_exact.contains("4 distinct states found"),
            "{out_sym_exact}"
        );
        assert!(
            out_sym_fp.contains("4 distinct states found"),
            "{out_sym_fp}"
        );
    }

    #[test]
    fn fingerprint_mode_checks_invariants_and_action_properties_on_constraint_excluded_successors()
    {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. CONSTRAINT excludes the only successor of x = 2 (x' = 3), and INVARIANT fails on x = 3.
        let (tla_inv, cfg_inv) = write_spec(
            tmp.path(),
            "FpConstraintInvFail",
            "\
---- MODULE FpConstraintInvFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Limit == x <= 2
Inv == x <= 2
====",
            "INIT Init\nNEXT Next\nCONSTRAINT Limit\nINVARIANT Inv\n",
        );
        let (code_exact, out_exact) = run_cli(&["-config", &cfg_inv, &tla_inv]);
        let (code_fp, out_fp) = run_cli(&["--fingerprint", "-config", &cfg_inv, &tla_inv]);
        assert_eq!(code_exact, 12, "{out_exact}");
        assert_eq!(code_fp, 12, "{out_fp}");
        assert!(out_fp.contains("Invariant Inv is violated."), "{out_fp}");

        // 2. Same with SYMMETRY (exercises reduced.rs ConstraintRejected path).
        let (tla_sym_inv, cfg_sym_inv) = write_spec(
            tmp.path(),
            "FpConstraintSymInvFail",
            "\
---- MODULE FpConstraintSymInvFail ----
EXTENDS Naturals, TLC
CONSTANTS A
VARIABLES x, owner
Init == x = 0 /\\ owner \\in A
Next == x' = x + 1 /\\ owner' = owner
Limit == x <= 2
Inv == x <= 2
Sym == Permutations(A)
====",
            "INIT Init\nNEXT Next\nCONSTANTS A = {a1, a2}\nSYMMETRY Sym\nCONSTRAINT Limit\nINVARIANT Inv\n",
        );
        let (code_sym_exact, out_sym_exact) = run_cli(&["-config", &cfg_sym_inv, &tla_sym_inv]);
        let (code_sym_fp, out_sym_fp) =
            run_cli(&["--fingerprint", "-config", &cfg_sym_inv, &tla_sym_inv]);
        assert_eq!(code_sym_exact, 12, "{out_sym_exact}");
        assert_eq!(code_sym_fp, 12, "{out_sym_fp}");
        assert!(
            out_sym_fp.contains("Invariant Inv is violated."),
            "{out_sym_fp}"
        );

        // 3. CONSTRAINT excludes the only successor of x = 2 (x' = 3), and action PROPERTY fails.
        let (tla_prop, cfg_prop) = write_spec(
            tmp.path(),
            "FpConstraintActionPropFail",
            "\
---- MODULE FpConstraintActionPropFail ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Limit == x <= 2
Prop == [][x' <= 2]_x
====",
            "INIT Init\nNEXT Next\nCONSTRAINT Limit\nPROPERTY Prop\n",
        );
        let (code_prop_exact, out_prop_exact) = run_cli(&["-config", &cfg_prop, &tla_prop]);
        let (code_prop_fp, out_prop_fp) =
            run_cli(&["--fingerprint", "-config", &cfg_prop, &tla_prop]);
        assert_eq!(code_prop_exact, 13, "{out_prop_exact}");
        assert_eq!(code_prop_fp, 13, "{out_prop_fp}");
        assert!(
            out_prop_fp.contains("Action property Prop is violated."),
            "{out_prop_fp}"
        );

        // 4. CONSTRAINT excludes the only successor of x = 2 (x' = 3), invariant holds -> Success (no false deadlock).
        let (tla_ok, cfg_ok) = write_spec(
            tmp.path(),
            "FpConstraintOk",
            "\
---- MODULE FpConstraintOk ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Limit == x <= 2
Inv == x <= 3
====",
            "INIT Init\nNEXT Next\nCONSTRAINT Limit\nINVARIANT Inv\n",
        );
        let (code_ok_exact, out_ok_exact) = run_cli(&["-config", &cfg_ok, &tla_ok]);
        let (code_ok_fp, out_ok_fp) = run_cli(&["--fingerprint", "-config", &cfg_ok, &tla_ok]);
        assert_eq!(code_ok_exact, 0, "{out_ok_exact}");
        assert_eq!(code_ok_fp, 0, "{out_ok_fp}");
        assert!(out_ok_fp.contains("3 distinct states found"), "{out_ok_fp}");
    }

    #[test]
    fn fingerprint_mode_symmetry_with_action_property_matches_exact_1w_and_4w() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (tla, cfg) = write_spec(
            tmp.path(),
            "FpSymActionProp",
            "\
---- MODULE FpSymActionProp ----
EXTENDS Naturals, Sequences, TLC
CONSTANTS Symbols
VARIABLES x, buf, disk
vars == <<x, buf, disk>>
Init == x = 0 /\\ buf = <<>> /\\ disk = <<>>
Push == \\E s \\in Symbols :
    /\\ Len(buf) < 2
    /\\ buf' = Append(buf, s)
    /\\ x' = (x + 1) % 3
    /\\ UNCHANGED disk
Flush ==
    /\\ Len(buf) > 0
    /\\ disk' = IF Len(disk) < 2 THEN Append(disk, Head(buf)) ELSE Tail(disk) \\o <<Head(buf)>>
    /\\ buf' = Tail(buf)
    /\\ UNCHANGED x
Reset ==
    /\\ x' = 0
    /\\ buf' = <<>>
    /\\ disk' = <<>>
Next == Push \\/ Flush \\/ Reset
Spec == Init /\\ [][Next]_vars
Sym == Permutations(Symbols)
StepProp == [][Len(buf') <= 2 /\\ Len(disk') <= 2 /\\ x' \\in 0..2]_vars
====",
            "SPECIFICATION Spec\nCONSTANTS Symbols = {A, B}\nSYMMETRY Sym\nPROPERTY StepProp\n",
        );
        let (code_exact, out_exact) = run_cli(&["-workers", "1", "-config", &cfg, &tla]);
        let (code_fp1, out_fp1) =
            run_cli(&["--fingerprint", "-workers", "1", "-config", &cfg, &tla]);
        let (code_fp4, out_fp4) =
            run_cli(&["--fingerprint", "-workers", "4", "-config", &cfg, &tla]);
        assert_eq!(code_exact, 0, "{out_exact}");
        assert_eq!(code_fp1, 0, "{out_fp1}");
        assert_eq!(code_fp4, 0, "{out_fp4}");
        let exact_line = out_exact
            .lines()
            .find(|l| l.contains("distinct states found"))
            .expect("exact stats line");
        let fp1_line = out_fp1
            .lines()
            .find(|l| l.contains("distinct states found"))
            .expect("fp1 stats line");
        let fp4_line = out_fp4
            .lines()
            .find(|l| l.contains("distinct states found"))
            .expect("fp4 stats line");
        assert_eq!(fp1_line, exact_line, "1w --fp diverged from exact");
        assert_eq!(fp4_line, exact_line, "4w --fp diverged from exact");
    }
}
