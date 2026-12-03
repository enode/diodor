//! Native safety outcomes, terminal counts, error traces, and observer failures.

#[cfg(test)]
mod tests {
    use std::io;
    use std::num::NonZeroUsize;

    use diodor_search::*;

    type Diagnostic = Option<&'static str>;
    type Failure = ProviderError<Diagnostic>;

    // A raw assignment can leave variables unbound. This fixture represents the
    // one-variable cases with x alone and BadPartialInit with x and y.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct State(Option<u32>, Option<u32>);

    const fn x(value: u32) -> State {
        State(Some(value), None)
    }

    const PARTIAL_NEXT: State = State(None, None);

    #[derive(Default)]
    struct Fixture {
        initial: Vec<State>,
        next: Vec<(u32, State, &'static str)>,
        stop: Option<(Phase, Failure)>,
        assert_at: Option<u32>,
        partial: Option<State>,
        reject: Option<State>,
        invariant_fails: Option<State>,
        initial_property_fails: bool,
    }

    impl Fixture {
        fn check(&self, phase: Phase) -> Result<(), Failure> {
            match &self.stop {
                Some((stop, error)) if *stop == phase => Err(error.clone()),
                _ => Ok(()),
            }
        }
    }

    impl TransitionProvider for Fixture {
        type State = State;
        type Key = Option<u32>;
        type Action = &'static str;
        type Effect = &'static str;
        type Error = Diagnostic;
        type Property = &'static str;

        fn preprocess(
            &self,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<Preprocess<&'static str>, Failure> {
            emit("preprocess");
            self.check(Phase::Preprocess)?;
            Ok(Preprocess::Search)
        }

        fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), Failure> {
            self.check(Phase::Init)?;
            for &candidate in &self.initial {
                if emit(Generation::Candidate(candidate)).is_break() {
                    break;
                }
            }
            Ok(())
        }

        fn next(&self, parent: &State, emit: &mut NextCallback<'_, Self>) -> Result<(), Failure> {
            self.check(Phase::Next)?;
            if emit(Generation::Effect("Next")).is_break() {
                return Ok(());
            }
            for &(from, target, action) in &self.next {
                if parent.0 == Some(from)
                    && emit(Generation::Candidate(Transition { target, action })).is_break()
                {
                    return Ok(());
                }
            }
            if parent.0 == self.assert_at {
                let message = if parent.0 == Some(0) {
                    "audit next failure"
                } else {
                    "audit nested failure"
                };
                return Err(native(NativeErrorKind::Assertion, Some(message)));
            }
            Ok(())
        }

        fn validate_state(
            &self,
            state: &State,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<(), Failure> {
            emit("validate");
            self.check(Phase::ValidateState)?;
            if self.partial == Some(*state) {
                let missing = if *state == PARTIAL_NEXT { "x" } else { "y" };
                return Err(native(NativeErrorKind::IncompleteState, Some(missing)));
            }
            Ok(())
        }

        fn state_constraint(
            &self,
            state: &State,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<bool, Failure> {
            emit("state constraint");
            self.check(Phase::StateConstraint)?;
            Ok(self.reject != Some(*state))
        }

        fn action_constraint(
            &self,
            _: &State,
            _: &Transition<State, &'static str>,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<bool, Failure> {
            emit("action constraint");
            self.check(Phase::ActionConstraint)?;
            Ok(true)
        }

        fn visited_key(
            &self,
            state: &State,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<Self::Key, Failure> {
            emit("key");
            self.check(Phase::VisitedKey)?;
            Ok(state.0)
        }

        fn invariant(
            &self,
            state: &State,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<Option<Self::Property>, Failure> {
            emit("invariant");
            self.check(Phase::InitialInvariant)?;
            if *state != x(0) {
                self.check(Phase::Invariant)?;
            }
            Ok((self.invariant_fails == Some(*state)).then_some("Safe"))
        }

        fn initial_property(
            &self,
            _: &State,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<Option<Self::Property>, Failure> {
            emit("initial property");
            self.check(Phase::InitialProperty)?;
            Ok(self.initial_property_fails.then_some("Positive"))
        }

        fn action_property(
            &self,
            _: &State,
            _: &Transition<State, &'static str>,
            emit: &mut dyn FnMut(&'static str),
        ) -> Result<Option<Self::Property>, Failure> {
            emit("action property");
            self.check(Phase::ActionProperty)?;
            Ok(None)
        }

        fn on_evaluation_error(
            &self,
            _: Phase,
            _: &Diagnostic,
            emit: &mut dyn FnMut(&'static str),
        ) {
            emit("nested diagnostic");
        }
    }

    #[derive(Default, Debug, PartialEq, Eq)]
    struct Log {
        effects: Vec<&'static str>,
        initial: Vec<State>,
        next: Vec<(usize, State, &'static str)>,
    }

    impl Observer<Fixture> for Log {
        fn effect(&mut self, effect: &'static str) {
            self.effects.push(effect);
        }

        fn raw_initial(&mut self, state: &State) {
            self.initial.push(*state);
        }

        fn raw_successor(&mut self, from: StateId, edge: &Transition<State, &'static str>) {
            self.next.push((from.index(), edge.target, edge.action));
        }
    }

    const fn native(kind: NativeErrorKind, diagnostic: Diagnostic) -> Failure {
        ProviderError::Native { kind, diagnostic }
    }

    fn run(fixture: &Fixture, workers: usize) -> (Report<Fixture>, Log) {
        let mut log = Log::default();
        let options = Options {
            workers: Workers::Count(NonZeroUsize::new(workers).unwrap()),
            retain_edges: true,
            ..Options::default()
        };
        (search(fixture, options, &mut log), log)
    }

    fn fields(
        report: &Report<Fixture>,
        exit: Option<u8>,
        counts: Option<[usize; 3]>,
        depth: Option<usize>,
    ) {
        assert_eq!(report.native_exit_code, exit, "native process exit status");
        assert_eq!(
            report.counters,
            counts.map(|[generated, distinct, queued]| Counters {
                generated,
                distinct,
                queued
            }),
            "terminal generated, distinct, and queued counts"
        );
        assert_eq!(report.depth, depth, "terminal BFS depth");
    }

    fn failed(report: &Report<Fixture>, phase: Phase, error: Failure) {
        assert_eq!(
            report.outcome,
            Outcome::Error { phase, error },
            "terminal provider failure"
        );
    }

    fn behavior(report: &Report<Fixture>) -> &Witness<State, &'static str> {
        let Some(ErrorTrace::Behavior(witness)) = &report.error_trace else {
            panic!("expected behavior trace, got {:?}", report.error_trace);
        };
        witness
    }

    // Concrete outcomes from baseline/search-controls.json, native-controls.
    #[test]
    fn preprocessing_owns_literal_init_next_and_constraint_diagnostics() {
        for (kind, diagnostic) in [
            (
                NativeErrorKind::ConstantInit,
                "The initial predicate Init cannot be a constant.",
            ),
            (
                NativeErrorKind::FalseConstraint,
                "The constraint of Reject is equal to FALSE",
            ),
            (
                NativeErrorKind::ConstantNext,
                "The next state action Next cannot be a constant.",
            ),
        ] {
            let error = native(kind, Some(diagnostic));
            let (report, log) = run(
                &Fixture {
                    initial: vec![x(0)],
                    stop: Some((Phase::Preprocess, error.clone())),
                    ..Fixture::default()
                },
                1,
            );
            failed(&report, Phase::Preprocess, error);
            fields(&report, Some(151), None, None);
            assert_eq!(report.error_trace, None);
            assert_eq!(log.effects, ["preprocess"]);
            assert_eq!(log.initial, []);
            assert_eq!(log.next, []);
        }
    }

    #[test]
    fn implied_init_follows_invariants_and_retains_its_own_verdict() {
        // ImpliedInit, with invariant, excluded and duplicate controls.
        for (bad_invariant, excluded) in [(false, false), (true, false), (false, true)] {
            let (report, log) = run(
                &Fixture {
                    initial: vec![x(0), x(1)],
                    initial_property_fails: true,
                    invariant_fails: bad_invariant.then_some(x(0)),
                    reject: excluded.then_some(x(0)),
                    ..Fixture::default()
                },
                8,
            );
            let (kind, exit) = if bad_invariant {
                (Violation::InitialInvariant("Safe"), 12)
            } else {
                (Violation::ImpliedInitialProperty("Positive"), 13)
            };
            let Outcome::Violation {
                kind: actual,
                witness: Some(witness),
            } = &report.outcome
            else {
                panic!("expected initial violation, got {:?}", report.outcome);
            };
            assert_eq!(*actual, kind);
            assert_eq!(*witness.initial, x(0));
            assert_eq!(witness.steps, []);
            fields(&report, Some(exit), None, None);
            assert_eq!(log.initial, [x(0)]);
            assert_eq!(log.next, []);
            let mut effects = vec!["preprocess", "validate", "state constraint"];
            if !excluded {
                effects.push("key");
            }
            effects.push("invariant");
            if !bad_invariant {
                effects.push("initial property");
            }
            assert_eq!(log.effects, effects);
        }

        // native-extra / FilteredNonconstant, plus a seen initial callback.
        let (filtered, log) = run(
            &Fixture {
                initial: vec![x(0)],
                reject: Some(x(0)),
                ..Fixture::default()
            },
            1,
        );
        fields(&filtered, Some(0), Some([1, 0, 0]), Some(1));
        assert_eq!(
            log.effects,
            [
                "preprocess",
                "validate",
                "state constraint",
                "invariant",
                "initial property"
            ]
        );

        let (seen, log) = run(
            &Fixture {
                initial: vec![x(0), x(0)],
                ..Fixture::default()
            },
            1,
        );
        fields(&seen, Some(11), Some([2, 1, 0]), Some(1));
        assert_eq!(
            log.effects,
            [
                "preprocess",
                "validate",
                "state constraint",
                "key",
                "invariant",
                "initial property",
                "validate",
                "state constraint",
                "key",
                "Next"
            ]
        );
    }

    #[test]
    fn partial_successor_and_partial_init_keep_concrete_raw_assignments() {
        // native-controls / BadNext.
        let (report, log) = run(
            &Fixture {
                initial: vec![x(0)],
                next: vec![(0, PARTIAL_NEXT, "Next")],
                partial: Some(PARTIAL_NEXT),
                ..Fixture::default()
            },
            1,
        );
        failed(
            &report,
            Phase::ValidateState,
            native(NativeErrorKind::IncompleteState, Some("x")),
        );
        fields(&report, Some(75), Some([2, 1, 0]), Some(1));
        let trace = behavior(&report);
        assert_eq!(*trace.initial, x(0));
        assert_eq!(trace.steps.len(), 1);
        assert_eq!(*trace.steps[0].target, PARTIAL_NEXT);
        assert_eq!(*trace.steps[0].action, "Next");
        assert_eq!(trace.steps[0].target_id, None);
        assert_eq!(log.next, [(0, PARTIAL_NEXT, "Next")]);
        assert_eq!(log.effects.last(), Some(&"validate"));
        assert_eq!(report.graph.states.len(), 1);

        // native-extra / BadPartialInit, x = 0 and y unassigned.
        let (report, log) = run(
            &Fixture {
                initial: vec![x(0), State(Some(1), Some(2))],
                partial: Some(x(0)),
                ..Fixture::default()
            },
            1,
        );
        failed(
            &report,
            Phase::ValidateState,
            native(NativeErrorKind::IncompleteState, Some("y")),
        );
        fields(&report, Some(255), None, None);
        assert!(matches!(&report.error_trace, Some(ErrorTrace::Initial(state)) if **state == x(0)));
        assert_eq!(log.initial, [x(0)]);
        assert_eq!(log.effects, ["preprocess", "validate"]);
        assert_eq!(report.graph.states, []);
    }

    #[test]
    fn init_assertion_reports_counts_even_before_a_candidate() {
        for (phase, message, generated, effects) in [
            (
                Phase::Init,
                "audit init failure",
                0,
                vec!["preprocess", "nested diagnostic"],
            ),
            (
                Phase::StateConstraint,
                "audit constraint failure",
                1,
                vec![
                    "preprocess",
                    "validate",
                    "state constraint",
                    "nested diagnostic",
                ],
            ),
        ] {
            let error = native(NativeErrorKind::Assertion, Some(message));
            let (report, log) = run(
                &Fixture {
                    initial: vec![x(0)],
                    stop: Some((phase, error.clone())),
                    ..Fixture::default()
                },
                1,
            );
            failed(&report, phase, error);
            fields(&report, Some(75), Some([generated, 0, 0]), None);
            assert_eq!(log.effects, effects);
            if generated == 0 {
                assert_eq!(report.error_trace, None);
            } else {
                assert!(
                    matches!(&report.error_trace, Some(ErrorTrace::Initial(state)) if **state == x(0))
                );
            }
        }
    }

    #[test]
    fn next_assertion_reports_only_the_shortest_parent_trace_and_committed_counts() {
        const NEXT_SPAN: &str =
            "Next line 5, col 9 to line 5, col 81 of module AssertAfterAdmitted";
        // AssertNext and native-extra / AssertAfterAdmitted.
        for (parent, edges, counts, prefix) in [
            (0, vec![], [1, 1, 0], vec![]),
            (
                1,
                vec![(0, x(1), NEXT_SPAN)],
                [2, 2, 0],
                vec![(x(1), NEXT_SPAN)],
            ),
        ] {
            let (report, _) = run(
                &Fixture {
                    initial: vec![x(0)],
                    next: edges,
                    assert_at: Some(parent),
                    ..Fixture::default()
                },
                1,
            );
            let message = if parent == 0 {
                "audit next failure"
            } else {
                "audit nested failure"
            };
            failed(
                &report,
                Phase::Next,
                native(NativeErrorKind::Assertion, Some(message)),
            );
            fields(&report, Some(14), Some(counts), None);
            let trace = behavior(&report);
            assert_eq!(*trace.initial, x(0));
            assert_eq!(
                trace
                    .steps
                    .iter()
                    .map(|step| (*step.target, *step.action))
                    .collect::<Vec<_>>(),
                prefix
            );
        }

        // Both parents can generate the state that later asserts. The first
        // predecessor wins. A callback before the Assert counts, but is not a trace step.
        let fixture = Fixture {
            initial: vec![x(0)],
            next: vec![
                (0, x(1), "left"),
                (0, x(2), "right"),
                (1, x(3), "first"),
                (2, x(3), "tie"),
                (3, x(4), "committed"),
                (2, x(3), "duplicate"),
            ],
            assert_at: Some(3),
            ..Fixture::default()
        };
        let (serial, serial_log) = run(&fixture, 1);
        let (parallel, parallel_log) = run(&fixture, 8);
        fields(&serial, Some(14), Some([7, 5, 1]), None);
        fields(&parallel, Some(14), Some([7, 5, 1]), None);
        assert_eq!(serial.outcome, parallel.outcome);
        assert_eq!(serial.error_trace, parallel.error_trace);
        assert_eq!(serial.graph, parallel.graph);
        assert_eq!(serial_log, parallel_log);
        assert_eq!(
            behavior(&serial)
                .steps
                .iter()
                .map(|step| *step.action)
                .collect::<Vec<_>>(),
            ["left", "first"]
        );
    }

    #[test]
    fn deadlock_and_a_failed_admitted_invariant_still_report_depth() {
        // native-extra / Deadlocked and FailedAdmitted.
        for (next, violation, exit, counters, depth) in [
            (vec![], Violation::Deadlock, 11, [1, 1, 0], 1),
            (
                vec![(0, x(1), "Next")],
                Violation::Invariant("Safe"),
                12,
                [2, 2, 0],
                2,
            ),
        ] {
            let (report, _) = run(
                &Fixture {
                    initial: vec![x(0)],
                    next,
                    invariant_fails: Some(x(1)),
                    ..Fixture::default()
                },
                1,
            );
            fields(&report, Some(exit), Some(counters), Some(depth));
            let Outcome::Violation {
                kind,
                witness: Some(witness),
            } = &report.outcome
            else {
                panic!("expected violation, got {:?}", report.outcome);
            };
            assert_eq!(*kind, violation);
            assert_eq!(*witness.initial, x(0));
            assert_eq!(witness.steps.len(), depth - 1);
            assert_eq!(report.graph.states.len(), depth);
        }
    }

    #[test]
    fn unclassified_unsupported_and_resource_failures_have_no_native_fields() {
        for phase in [
            Phase::Preprocess,
            Phase::Init,
            Phase::ValidateState,
            Phase::StateConstraint,
            Phase::VisitedKey,
            Phase::InitialInvariant,
            Phase::InitialProperty,
            Phase::Next,
            Phase::ActionConstraint,
            Phase::Invariant,
            Phase::ActionProperty,
        ] {
            for error in [
                ProviderError::Evaluation(None),
                ProviderError::Unsupported(None),
                ProviderError::Resource(None),
            ] {
                let (report, log) = run(
                    &Fixture {
                        initial: vec![x(0)],
                        next: vec![(0, x(1), "Next")],
                        stop: Some((phase, error.clone())),
                        ..Fixture::default()
                    },
                    1,
                );
                failed(&report, phase, error.clone());
                fields(&report, None, None, None);
                assert_eq!(report.error_trace, None);
                assert_eq!(
                    log.effects.contains(&"nested diagnostic"),
                    matches!(error, ProviderError::Evaluation(_))
                );
            }
        }
    }

    #[test]
    fn observer_errors_stop_callbacks_and_failed_flush_cannot_report_success() {
        struct Broken {
            fail_on: &'static str,
            seen: Vec<&'static str>,
        }
        impl Observer<Fixture> for Broken {
            fn try_effect(&mut self, effect: &'static str) -> io::Result<()> {
                self.seen.push(effect);
                if effect == self.fail_on {
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                Ok(())
            }

            fn finish(&mut self) -> io::Result<()> {
                self.try_effect("flush")
            }
        }

        for (fail_on, seen) in [
            (
                "state constraint",
                vec!["preprocess", "validate", "state constraint"],
            ),
            ("flush", vec!["preprocess", "flush"]),
        ] {
            let fixture = Fixture {
                initial: if fail_on == "flush" {
                    vec![]
                } else {
                    vec![x(0)]
                },
                ..Fixture::default()
            };
            let mut observer = Broken {
                fail_on,
                seen: vec![],
            };
            let report = search(&fixture, Options::default(), &mut observer);
            assert!(matches!(
                report.outcome,
                Outcome::ObserverError {
                    kind: io::ErrorKind::BrokenPipe,
                    ..
                }
            ));
            fields(&report, None, None, None);
            assert_eq!(observer.seen, seen);
        }
    }
}
