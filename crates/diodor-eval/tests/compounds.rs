//! Checks value construction, lazy values, and compound operators.

#[cfg(test)]
mod tests {
    use diodor_eval::{
        Context, Environment, ErrorKind, Evaluator, OperatorClosure, Parameter, StandardModule,
        ValueFrame,
    };
    use diodor_syntax::{
        module::{Declaration, parse_module},
        parse_expression,
    };
    use diodor_values::{ArithmeticError, Comparison, Kind, Native, Value, ValueError};

    const SOURCE: &str = r#"---- MODULE Compound ----
EXTENDS Integers, TLC, FiniteSets, Sequences
VARIABLE x
Mixed(a) == <<a, a', a, a'>>
Apply(F(_), a) == F(a)
Pair == Mixed(Print("arg", x))
Twice(a) == <<a, a>>
Same == Twice(Print("state", x))
TupleBind == \A <<a,b>> \in {<<1,2>>,<<3,4>>}, i,j \in 1..2 : a < b /\ i <= j+1
Map == {a+b+c : <<a,b>> \in {<<1,2>>, <<3,4>>}, c \in {10, 20}}
Filter == {<<a,b>> \in {<<1,2>>,<<3,2>>} : a < b}
Choose == CHOOSE i \in {3, 2, 1, 2} : IF i = 3 THEN 1 \div 0 = 0 ELSE PrintT(i) /\ i > 1
LazyFunction == [i \in 1..100000000 |-> IF i = 2 THEN 7 ELSE 1 \div 0][2]
Membership == [i \in {1,2} |-> i] \in [{1,2} -> Int]
LazyRange == [i \in {1,2} |-> i] \in [{1,2} -> 1..2000000000]
Product == <<1, "a", 4>> \in (Int \X STRING \X (1..100000000))
Records == [a |-> 1, b |-> "z"] \in [b : STRING, a : Nat]
SetSizes == <<Cardinality([1..2 -> BOOLEAN]), Cardinality([a : 1..2, b : BOOLEAN]), Cardinality({1,2} \X {3,4})>>
Except == [[a |-> [i,j \in {1} |-> <<2,3>>]] EXCEPT !.a[1,1][2] = @ + 1, !.a[1,1][1] = @ + 3, !.a[1,1][2] = 8]
Overwrite == [<<10>> EXCEPT ![1] = @ + 1, ![1] = @ + 2]
LazyAccess == [f |-> [i \in 1..100000000 |-> IF i=2 THEN 7 ELSE 1 \div 0]].f[2]
NestedPatch == [[f |-> [i \in 1..100000000 |-> IF i=2 THEN Print("old", 7) ELSE 1 \div 0]] EXCEPT !.f[2] = @ + 1].f[2]
LazyExcept == [[i \in 1..100000000 |-> IF i=2 THEN 7 ELSE 1 \div 0] EXCEPT ![2] = @ + 1][2]
OldScope == [<<10>> EXCEPT ![1] = [<<5>> EXCEPT ![1] = @ + 1][1] + @]
Local == LET RECURSIVE Sum(_)
             Sum(n) == IF n = 0 THEN 0 ELSE n + Sum(n - 1)
             Twice(n) == Apply(LAMBDA q : q + n, n)
         IN <<Sum(4), Twice(8)>>
Case == CASE FALSE -> 1 \div 0 [] OTHER -> 7
LocalFunction == LET F[n \in Nat] == IF n=0 THEN 0 ELSE n + F[n - 1] IN F[3]
OperatorArgument == LET Pass(G(_,_), n, m) == G(n, m)
                    IN <<Pass(+, 3, 2), Pass(=, 2, 2), Pass(/\, FALSE, 1 \div 0 = 0)>>
ExceptEffects == [<<10, 20>> EXCEPT ![Print("k", 2)] = Print("old", @), ![Print("k", 1)] = @]
LargeChoose == CHOOSE i \in 1..2000000000 : i = 1
ProductChoose == CHOOSE <<i,j>> \in ((1..100000000) \X (1..100000000)) : TRUE
FunctionChoose == (CHOOSE f \in [{1,2} -> 1..2000000000] : TRUE)[2]
RecordChoose == CHOOSE r \in [b : {1,2}, a : {1,2}] : r.a # r.b
ProductMismatch == [i \in 1..100000000, j \in {1} |-> (1 \div 0)] \in [((2..100000000) \X {1}) -> Nat]
Sequence == <<SelectSeq(<<1, 2, 3>>, LAMBDA n : n % 2 = 1), <<1,2>> \in Seq(Nat), Cardinality(Permutations({1,2,3})), TLCEval([i \in {1} |-> i])[1]>>
PowerMember == {1,3} \in SUBSET (1..2000000000)
LazyFilter == 2 \in {i \in 1..2000000000 : IF i = 2 THEN TRUE ELSE 1 \div 0 = 0}
===="#;

    #[test]
    fn compound_module_definitions() {
        let module = parse_module(SOURCE).unwrap();
        let mut environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc)
            .with_standard(StandardModule::FiniteSets)
            .with_standard(StandardModule::Sequences);
        let state = ValueFrame::from([("x".into(), Value::int(3))]);
        let next = ValueFrame::from([("x".into(), Value::int(4))]);
        let definitions: Vec<_> = module
            .declarations
            .iter()
            .filter_map(|entry| {
                let Declaration::Definition(definition) = entry else {
                    return None;
                };
                Some(definition)
            })
            .collect();
        for def in &definitions {
            let parameters = match def.name.text {
                "Mixed" | "Twice" => &[Parameter::Value("a")][..],
                "Apply" => &[
                    Parameter::Operator {
                        name: "F",
                        arity: 1,
                    },
                    Parameter::Value("a"),
                ][..],
                _ => continue,
            };
            environment = environment
                .with_operator(def.name.text, OperatorClosure::new(parameters, &def.body));
        }
        let native = Native::utf16();
        let mut eval = Evaluator::new(native).with_work_limit(10_000);
        let context = Context::new(&environment, &state).with_next(&next);
        for (name, expected, effects) in [
            (
                "Pair",
                "<<3, 4, 3, 4>>",
                &[r#""arg"  3"#, r#""arg"  4"#, r#""arg"  4"#][..],
            ),
            ("TupleBind", "TRUE", &[]),
            ("Map", "{13, 17, 23, 27}", &[]),
            ("Filter", "{<<1, 2>>}", &[]),
            ("Choose", "2", &["1", "2"]),
            ("LazyFunction", "7", &[]),
            ("Membership", "TRUE", &[]),
            ("LazyRange", "TRUE", &[]),
            ("Product", "TRUE", &[]),
            ("Records", "TRUE", &[]),
            ("SetSizes", "<<4, 4, 4>>", &[]),
            ("Except", "[a |-> (<<1, 1>> :> <<5, 8>>)]", &[]),
            ("Overwrite", "<<13>>", &[]),
            ("LazyExcept", "8", &[]),
            ("LazyAccess", "7", &[]),
            ("NestedPatch", "8", &[r#""old"  7"#]),
            ("OldScope", "<<16>>", &[]),
            ("Local", "<<10, 16>>", &[]),
            ("Case", "7", &[]),
            ("LocalFunction", "6", &[]),
            ("OperatorArgument", "<<5, TRUE, FALSE>>", &[]),
            (
                "ExceptEffects",
                "<<10, 20>>",
                &[r#""k"  2"#, r#""old"  20"#, r#""k"  1"#],
            ),
            ("LargeChoose", "1", &[]),
            ("ProductChoose", "<<1, 1>>", &[]),
            ("FunctionChoose", "1", &[]),
            ("RecordChoose", "[a |-> 1, b |-> 2]", &[]),
            ("ProductMismatch", "FALSE", &[]),
            ("Sequence", "<<<<1, 3>>, TRUE, 6, 1>>", &[]),
            ("PowerMember", "TRUE", &[]),
            ("LazyFilter", "TRUE", &[]),
        ] {
            let expression = &definitions
                .iter()
                .find(|d| d.name.text == name)
                .unwrap()
                .body;
            let actual = eval
                .evaluate(expression, context)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(native.format(&actual).unwrap(), expected, "{name}");
            assert_eq!(eval.take_effects(), effects, "{name}");
        }
        let same = &definitions
            .iter()
            .find(|d| d.name.text == "Same")
            .unwrap()
            .body;
        let actual = eval
            .evaluate(same, Context::new(&environment, &state))
            .unwrap();
        assert_eq!(native.format(&actual).unwrap(), "<<3, 3>>");
        assert_eq!(eval.take_effects(), [r#""state"  3"#, r#""state"  3"#]);
    }

    #[test]
    fn record_union_point_membership_fits_the_work_allowance() {
        let environment = Environment::default().with_standard(StandardModule::Integers);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(Native::utf16()).with_work_limit(100);
        for (source, expected) in [
            (
                r"[a |-> 3, b |-> 4] \in ([a : 1..100, b : 1..100] \cup {[a |-> 0, b |-> 0]})",
                true,
            ),
            (
                r"[a |-> 0, b |-> 0] \in ({[a |-> 0, b |-> 0]} \cup [a : 1..100, b : 1..100])",
                true,
            ),
            (
                r"LET Rows == [a : 1..100, b : 1..100]
                  IN [a |-> 0, b |-> 1] \in Rows \cup {[a |-> 0, b |-> 0]}",
                false,
            ),
        ] {
            let expression = parse_expression(source).unwrap();
            assert_eq!(
                eval.evaluate(&expression, context)
                    .unwrap_or_else(|error| panic!("{source}: {error}"))
                    .as_bool(),
                Some(expected),
            );
        }
        let union =
            parse_expression(r"[a : 1..100, b : 1..100] \cup {[a |-> 0, b |-> 0]}").unwrap();
        assert_eq!(
            eval.evaluate(&union, context).unwrap_err().kind,
            ErrorKind::WorkLimit
        );
    }

    #[test]
    fn startup_cartesian_record_membership_charges_work_and_rejects_lazy_factors() {
        let environment = Environment::default().with_standard(StandardModule::Integers);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let source = r"[a |-> <<1, 2>>] \in ({} \cup [a : {1} \X {2}])";
        let evaluate = |source, work| {
            let expression = parse_expression(source).unwrap();
            Evaluator::new(Native::utf16())
                .with_work_limit(work)
                .evaluate_startup(&expression, context)
        };

        // Fourteen expression nodes and one ordered record-field probe.
        assert_eq!(evaluate(source, 14).unwrap_err().kind, ErrorKind::WorkLimit);
        assert_eq!(evaluate(source, 15).unwrap().as_bool(), Some(true));
        assert!(matches!(
            evaluate(&source.replace("{2}", "SUBSET {2}"), 100)
                .unwrap_err()
                .kind,
            ErrorKind::Unsupported("deferred startup computation may change effect or token order")
        ));
    }

    #[test]
    fn record_union_membership_evaluates_operands_before_probing_the_singleton() {
        let environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(Native::utf16());
        for (set, effects) in [
            (
                r#"[a : Print(1, 1..2)] \cup {Print(2, [a |-> "outside"])}"#,
                [
                    r#"0  [a |-> "outside"]"#,
                    "1  1..2",
                    r#"2  [a |-> "outside"]"#,
                ],
            ),
            (
                r#"{Print(2, [a |-> "outside"])} \cup [a : Print(1, 1..2)]"#,
                [
                    r#"0  [a |-> "outside"]"#,
                    r#"2  [a |-> "outside"]"#,
                    "1  1..2",
                ],
            ),
        ] {
            let source = format!(r#"Print(0, [a |-> "outside"]) \in ({set})"#);
            let expression = parse_expression(&source).unwrap();
            assert_eq!(
                eval.evaluate(&expression, context).unwrap().as_bool(),
                Some(true)
            );
            assert_eq!(eval.take_effects(), effects);
        }
        let source = r"[a |-> 1] \in ([a : Print(1, 1..2)] \cup {Print(2, 1) \div 0})";
        let expression = parse_expression(source).unwrap();
        assert_eq!(
            eval.evaluate(&expression, context).unwrap_err().kind,
            ErrorKind::Arithmetic(ArithmeticError::DivisionByZero),
        );
        assert_eq!(eval.take_effects(), ["1  1..2", "2  1"]);
    }

    #[test]
    fn pinned_bracket_argument_order() {
        let mut eval = Evaluator::new(Native::utf16());
        let environment = Environment::default().with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let tuple = parse_expression(r#"<<1>>[Print("arg1",1),Print("arg2",2)]"#).unwrap();
        let scalar = parse_expression(r#"1[Print("index",1)]"#).unwrap();
        assert!(matches!(
            eval.evaluate(&tuple, context).unwrap_err().kind,
            ErrorKind::Value(ValueError::WrongIndexKind {
                expected: Kind::Int,
                actual: Kind::Tuple,
                ..
            })
        ));
        assert_eq!(eval.take_effects(), [r#""arg1"  1"#, r#""arg2"  2"#]);
        assert_eq!(
            eval.evaluate(&scalar, context).unwrap_err().kind,
            ErrorKind::Value(ValueError::NotAFunction { actual: Kind::Int })
        );
        let division = parse_expression(r"1[1 \div 0]").unwrap();
        assert_eq!(
            eval.evaluate(&division, context).unwrap_err().kind,
            ErrorKind::Value(ValueError::NotAFunction { actual: Kind::Int })
        );
        assert_eq!(eval.effects(), Vec::<String>::new());
    }

    #[test]
    fn pinned_infix_visibility_and_override() {
        let mut eval = Evaluator::new(Native::utf16());
        let state = ValueFrame::new();
        let tlc = Environment::default().with_standard(StandardModule::Tlc);
        let sum = parse_expression("1 + 2").unwrap();
        let error = eval.evaluate(&sum, Context::new(&tlc, &state)).unwrap_err();
        assert_eq!(error.kind, ErrorKind::UnknownName("+".into()));
        assert_eq!(error.span.start.column, 3);
        let len = parse_expression("Len(<<1,2>>)").unwrap();
        assert_eq!(
            eval.evaluate(&len, Context::new(&tlc, &state))
                .unwrap_err()
                .kind,
            ErrorKind::UnknownName("Len".into())
        );
        let naturals = Environment::default().with_standard(StandardModule::Naturals);
        for (source, name) in [("-1", "-."), ("Int", "Int")] {
            let expr = parse_expression(source).unwrap();
            assert_eq!(
                eval.evaluate(&expr, Context::new(&naturals, &state))
                    .unwrap_err()
                    .kind,
                ErrorKind::UnknownName(name.into())
            );
        }
        let body = parse_expression("a").unwrap();
        let resolved = tlc.with_operator(
            "+",
            OperatorClosure::new(&[Parameter::Value("a"), Parameter::Value("b")], &body),
        );
        assert_eq!(
            eval.evaluate(&sum, Context::new(&resolved, &state))
                .unwrap()
                .as_int(),
            Some(1)
        );
        let imported = resolved.with_standard(StandardModule::Integers);
        assert_eq!(
            eval.evaluate(&sum, Context::new(&imported, &state))
                .unwrap()
                .as_int(),
            Some(1)
        );
        let local = parse_expression("LET a + b == a IN 1 + 2").unwrap();
        let tlc = Environment::default().with_standard(StandardModule::Tlc);
        assert_eq!(
            eval.evaluate(&local, Context::new(&tlc, &state))
                .unwrap()
                .as_int(),
            Some(1)
        );
        let whole = "---- MODULE CustomInfix ----\nEXTENDS TLC\na + b == a\nProbe == 1 + 2\n====";
        let module = parse_module(whole).unwrap();
        assert!(matches!(
            module.declarations.as_slice(),
            [Declaration::Definition(plus), Declaration::Definition(_)]
                if plus.name.text == "+" && plus.parameters.len() == 2
        ));
    }

    #[test]
    fn pure_action_forms_on_state_pairs() {
        let environment = Environment::default().with_variables(["x"]);
        let state = ValueFrame::from([("x".into(), Value::int(3))]);
        let next = ValueFrame::from([("x".into(), Value::int(4))]);
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(Native::utf16());
        for (source, stutter, step) in [
            ("UNCHANGED <<x>>", true, false),
            ("[x' = 4]_x", true, true),
            ("<<x' = 4>>_x", false, true),
            ("[FALSE]_x", true, false),
            ("<<TRUE>>_x", false, true),
        ] {
            let expression = parse_expression(source).unwrap();
            assert_eq!(
                eval.predicate(&expression, context.with_next(&state))
                    .unwrap(),
                stutter,
                "{source}"
            );
            assert_eq!(
                eval.predicate(&expression, context.with_next(&next))
                    .unwrap(),
                step,
                "{source}"
            );
        }
    }

    #[test]
    fn pinned_primitive_errors_and_effects() {
        use diodor_eval::SymbolicSet;
        use diodor_values::ArithmeticOp;

        let native = Native::utf16();
        let environment = Environment::default()
            .with_standard(StandardModule::Tlc)
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Sequences)
            .with_standard(StandardModule::FiniteSets);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(native);
        for (source, kind, effects) in [
            (
                r#"TRUE < Print("rhs",1)"#,
                ErrorKind::Type {
                    expected: Kind::Int,
                    actual: Kind::Bool,
                },
                &[r#""rhs"  1"#][..],
            ),
            (
                r#"1 <=> Print("rhs",FALSE)"#,
                ErrorKind::Type {
                    expected: Kind::Bool,
                    actual: Kind::Int,
                },
                &[r#""rhs"  FALSE"#][..],
            ),
            (
                "2147483647 + 1",
                ErrorKind::Arithmetic(ArithmeticError::Overflow {
                    op: ArithmeticOp::Add,
                }),
                &[],
            ),
            (
                r#"SubSeq(<<"x","y">>,0,3)"#,
                ErrorKind::Value(ValueError::OutsideDomain {
                    target: Kind::Tuple,
                }),
                &[],
            ),
            (
                "Cardinality(Nat)",
                ErrorKind::NonEnumerable(SymbolicSet::Nat),
                &[],
            ),
            ("CASE FALSE -> TRUE", ErrorKind::NoCaseArm, &[]),
        ] {
            let expr = parse_expression(source).unwrap();
            assert_eq!(
                eval.evaluate(&expr, context).unwrap_err().kind,
                kind,
                "{source}"
            );
            assert_eq!(eval.take_effects(), effects, "{source}");
        }
        for (source, expected, effects) in [
            (r#"Append("a","bc")"#, r#""abc""#, &[][..]),
            (
                r#"<<(2 \in Nat), (-1 \in Int), ("s" \in STRING)>>"#,
                "<<TRUE, TRUE, TRUE>>",
                &[],
            ),
            (
                r"\E i \in {3,2,1,2}: PrintT(i) /\ i > 1",
                "TRUE",
                &["1", "2"],
            ),
        ] {
            let expr = parse_expression(source).unwrap();
            let result = eval.evaluate(&expr, context).unwrap();
            assert_eq!(native.format(&result).unwrap(), expected, "{source}");
            assert_eq!(eval.take_effects(), effects, "{source}");
        }
    }

    #[test]
    fn lazy_symbolic_union_membership_and_errors() {
        use diodor_eval::SymbolicSet;

        let native = Native::utf16();
        let environment = Environment::default()
            .with_standard(StandardModule::Tlc)
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::FiniteSets);
        let state = ValueFrame::from([("NULL".into(), Value::model("NULL"))]);
        let context = Context::new(&environment, &state);
        let mut eval = Evaluator::new(native);

        for (source, expected, effects) in [
            (r"0 \in (Int \union {NULL})", "TRUE", &[][..]),
            (r"NULL \in (Int \union {NULL})", "TRUE", &[][..]),
            (r"0 \in UNION {Int}", "TRUE", &[][..]),
            (r#""str" \in (Int \union {"str"})"#, "TRUE", &[][..]),
            // The listed set has the item, so the filter is not evaluated.
            (
                r#"{} \in ({{}} \union {s \in SUBSET {1} : PrintT("seen") /\ 1 \div 0 = 0})"#,
                "TRUE",
                &[][..],
            ),
            (
                r#"UNION {Print("once", {1}), {2}}"#,
                "{1, 2}",
                &[r#""once"  {1}"#][..],
            ),
        ] {
            let expr = parse_expression(source).unwrap();
            let result = eval.evaluate(&expr, context).unwrap();
            assert_eq!(native.format(&result).unwrap(), expected, "{source}");
            assert_eq!(eval.take_effects(), effects, "{source}");
        }

        let unordered = ErrorKind::Value(ValueError::Incompatible {
            operation: Comparison::Ordering,
            left: Kind::Set,
            right: Kind::Set,
        });
        for (source, expected_kind) in [
            (
                r"0 \in (Int \union 1)",
                ErrorKind::Value(ValueError::ExpectedSet { actual: Kind::Int }),
            ),
            (
                r"0 \in UNION {Int, 1}",
                ErrorKind::Value(ValueError::ExpectedSet { actual: Kind::Int }),
            ),
            (
                r#"Cardinality(Int \union {"NULL"})"#,
                ErrorKind::NonEnumerable(SymbolicSet::Int),
            ),
            (
                r#"Cardinality(UNION {Int, {"NULL"}})"#,
                ErrorKind::NonEnumerable(SymbolicSet::Int),
            ),
            // TLC tests the set first that it lists.
            (
                r#"0 \in (Int \union {"str"})"#,
                ErrorKind::Value(ValueError::Incompatible {
                    operation: Comparison::Equality,
                    left: Kind::String,
                    right: Kind::Int,
                }),
            ),
            // TLC compares the sets with each other before it reads them.
            (r"0 \in UNION {Int, {NULL}}", unordered.clone()),
            (r"NULL \in UNION {Int, {NULL}}", unordered),
            (
                r"{1} \in ({{}} \union {s \in SUBSET {1} : 1 \div 0 = 0})",
                ErrorKind::Arithmetic(ArithmeticError::DivisionByZero),
            ),
            (
                r"{} \in UNION {{{}}, {s \in SUBSET {1} : 1 \div 0 = 0}}",
                ErrorKind::Arithmetic(ArithmeticError::DivisionByZero),
            ),
        ] {
            let expr = parse_expression(source).unwrap();
            assert_eq!(
                eval.evaluate(&expr, context).unwrap_err().kind,
                expected_kind,
                "{source}"
            );
            assert!(eval.take_effects().is_empty(), "{source}");
        }
    }
}
