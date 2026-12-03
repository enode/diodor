//! Exact boundary values and the order of effects and failures.

#[cfg(test)]
mod tests {
    use diodor_eval::{Context, Environment, ErrorKind, Evaluator, StandardModule, ValueFrame};
    use diodor_syntax::parse_expression;
    use diodor_values::Native;

    #[test]
    fn endpoints_and_lazy_failures_keep_their_exact_values_and_order() {
        let environment = Environment::default()
            .with_standard(StandardModule::Integers)
            .with_standard(StandardModule::Sequences)
            .with_standard(StandardModule::Tlc);
        let state = ValueFrame::new();
        let context = Context::new(&environment, &state);
        let mut evaluator = Evaluator::new(Native::utf16());

        let endpoints = parse_expression(
            r"LET Pick(S) == CHOOSE n \in S : TRUE
           IN /\ Pick((-2147483647 - 1)..(-2147483647)) = -2147483647 - 1
              /\ Pick(2147483647..2147483647) = 2147483647
              /\ SubSeq(<<10, 20, 30>>, 2, 3) = <<20, 30>>
              /\ 2 \in (Nat \ {1})",
        )
        .unwrap();
        assert!(
            evaluator.predicate(&endpoints, context).unwrap(),
            "endpoint and subsequence values"
        );

        let failure =
            parse_expression(r#"IF PrintT("first") THEN missing ELSE PrintT("skipped")"#).unwrap();
        let error = evaluator.evaluate(&failure, context).unwrap_err();
        assert_eq!(error.kind, ErrorKind::UnknownName("missing".into()));
        assert_eq!(error.span.start.column, 25);
        assert_eq!(evaluator.effects(), &["\"first\""]);
    }
}
