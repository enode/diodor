//! BFS admission, shortest witnesses, and ordered commits across worker counts.

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::hash::{Hash, Hasher};
    use std::num::NonZeroUsize;
    use std::ops::ControlFlow;
    use std::sync::{Condvar, Mutex};
    use std::thread::{self, ThreadId};
    use std::time::Duration;

    use diodor_search::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Key(u32);

    impl Hash for Key {
        fn hash<H: Hasher>(&self, hasher: &mut H) {
            0.hash(hasher);
        }
    }

    #[derive(Clone, Copy, Default)]
    enum Checks {
        #[default]
        None,
        MeasuredOrder,
        StateConstraint,
        ActionConstraint,
        RejectAll,
    }

    #[derive(Default)]
    enum Startup {
        #[default]
        Normal,
        ConstantViolation,
        InitAssertion,
    }

    #[derive(Default)]
    struct Model {
        init: Vec<u32>,
        next: HashMap<u32, Vec<(u32, &'static str)>>,
        checks: Checks,
        bad_state: Option<u32>,
        bad_action: Option<&'static str>,
        startup: Startup,
        next_error_at: Option<u32>,
        edge_error: Option<ProviderError<&'static str>>,
        reduce: bool,
        noisy_next: bool,
        schedule: Option<Schedule>,
    }

    #[derive(Default)]
    struct Schedule {
        flood: usize,
        wait_at_first: Option<usize>,
        processing: Mutex<Processing>,
        rendezvous: Condvar,
    }

    #[derive(Default)]
    struct Processing {
        parents: Vec<(u32, ThreadId)>,
        pool_widths: Vec<usize>,
        parent_one_finished: bool,
        attempted_flood: usize,
    }

    impl Schedule {
        fn start_parent(&self, state: u32) {
            let mut processing = self.processing.lock().unwrap();
            processing.parents.push((state, thread::current().id()));
            if rayon::current_thread_index().is_some() {
                processing.pool_widths.push(rayon::current_num_threads());
            }
            if state == 0
                && let Some(required_attempts) = self.wait_at_first
            {
                let (guard, timeout) = self
                    .rendezvous
                    .wait_timeout_while(processing, Duration::from_secs(3), |entries| {
                        !entries.parent_one_finished || entries.attempted_flood < required_attempts
                    })
                    .unwrap();
                drop(guard);
                assert!(
                    !timeout.timed_out(),
                    "another parent must run while parent 0 is delayed"
                );
            }
        }

        fn emit_flood(&self, emit: &mut NextCallback<'_, Model>) -> ControlFlow<()> {
            for _ in 0..self.flood {
                self.processing.lock().unwrap().attempted_flood += 1;
                self.rendezvous.notify_all();
                emit(Generation::Candidate(Transition {
                    target: 1,
                    action: "flood",
                }))?;
            }
            ControlFlow::Continue(())
        }

        fn finish_second_parent(&self) {
            self.processing.lock().unwrap().parent_one_finished = true;
            self.rendezvous.notify_all();
        }
    }

    impl Model {
        fn key(&self, state: u32) -> Key {
            assert!(!matches!(self.checks, Checks::RejectAll));
            Key(if self.reduce { state % 2 } else { state })
        }
    }

    impl TransitionProvider for Model {
        type State = u32;
        type Key = Key;
        type Action = &'static str;
        type Effect = String;
        type Error = &'static str;
        type Property = &'static str;

        fn preprocess(
            &self,
            emit: &mut dyn FnMut(String),
        ) -> Result<Preprocess<Self::Property>, ProviderError<Self::Error>> {
            if matches!(self.startup, Startup::ConstantViolation) {
                emit("preprocess".into());
                return Ok(Preprocess::ConstantInvariant("FenceOutlivesKey"));
            }
            Ok(Preprocess::Search)
        }

        fn init(
            &self,
            emit: &mut InitCallback<'_, Self>,
        ) -> Result<(), ProviderError<Self::Error>> {
            if matches!(self.startup, Startup::InitAssertion) {
                let _flow = emit(Generation::Effect("<<\"PRINT-BEFORE\", 0>>".into()));
                return Err(ProviderError::Native {
                    kind: NativeErrorKind::Assertion,
                    diagnostic: "synthetic assertion",
                });
            }
            for &state in &self.init {
                if emit(Generation::Candidate(state)).is_break() {
                    break;
                }
            }
            Ok(())
        }

        fn next(
            &self,
            state: &u32,
            emit: &mut NextCallback<'_, Self>,
        ) -> Result<(), ProviderError<Self::Error>> {
            if let Some(schedule) = &self.schedule {
                schedule.start_parent(*state);
            }
            if self.noisy_next && emit(Generation::Effect(format!("next:{state}"))).is_break() {
                return Ok(());
            }
            if *state == 2
                && let Some(schedule) = &self.schedule
                && schedule.emit_flood(emit).is_break()
            {
                return Ok(());
            }
            if let Some(edges) = self.next.get(state) {
                for &(target, action) in edges {
                    if emit(Generation::Candidate(Transition { target, action })).is_break() {
                        return Ok(());
                    }
                }
            }
            if *state == 1
                && let Some(schedule) = &self.schedule
            {
                schedule.finish_second_parent();
            }
            if self.next_error_at == Some(*state) {
                return Err(ProviderError::Native {
                    kind: NativeErrorKind::Assertion,
                    diagnostic: "Next expression",
                });
            }
            Ok(())
        }

        fn state_constraint(
            &self,
            state: &u32,
            emit: &mut dyn FnMut(String),
        ) -> Result<bool, ProviderError<Self::Error>> {
            let allowed = match self.checks {
                Checks::MeasuredOrder => {
                    let allowed = *state != 2;
                    emit(format!("SC:{state}:{}", native_bool(allowed)));
                    allowed
                }
                Checks::StateConstraint => *state == 0,
                Checks::RejectAll => false,
                _ => true,
            };
            Ok(allowed)
        }

        fn action_constraint(
            &self,
            parent: &u32,
            edge: &Transition<u32, &'static str>,
            emit: &mut dyn FnMut(String),
        ) -> Result<bool, ProviderError<Self::Error>> {
            let allowed = match self.checks {
                Checks::MeasuredOrder => {
                    let allowed = edge.target != 3;
                    emit(format!(
                        "AC:{parent},{}:{}",
                        edge.target,
                        native_bool(allowed)
                    ));
                    allowed
                }
                Checks::ActionConstraint => edge.target == 0,
                _ => true,
            };
            Ok(allowed)
        }

        fn visited_key(
            &self,
            state: &u32,
            _emit: &mut dyn FnMut(String),
        ) -> Result<Key, ProviderError<Self::Error>> {
            Ok(self.key(*state))
        }

        fn invariant(
            &self,
            state: &u32,
            emit: &mut dyn FnMut(String),
        ) -> Result<Option<Self::Property>, ProviderError<Self::Error>> {
            if matches!(self.checks, Checks::MeasuredOrder) {
                emit(format!("I:{state}:TRUE"));
            }
            Ok((self.bad_state == Some(*state)).then_some("Safe"))
        }

        fn action_property(
            &self,
            parent: &u32,
            edge: &Transition<u32, &'static str>,
            emit: &mut dyn FnMut(String),
        ) -> Result<Option<Self::Property>, ProviderError<Self::Error>> {
            if matches!(self.checks, Checks::MeasuredOrder) {
                emit(format!("P:{parent},{}:TRUE", edge.target));
            }
            if let Some(error) = &self.edge_error {
                return Err(error.clone());
            }
            Ok(
                (self.bad_action == Some(edge.action) || edge.action.starts_with("bad:"))
                    .then_some("ActionOK"),
            )
        }

        fn on_evaluation_error(
            &self,
            phase: Phase,
            error: &&'static str,
            emit: &mut dyn FnMut(String),
        ) {
            if phase == Phase::Init {
                assert_eq!(*error, "synthetic assertion");
                emit("<<\"PRINT-BEFORE\", 0>>".into());
            }
        }
    }

    fn native_bool(value: bool) -> &'static str {
        if value { "TRUE" } else { "FALSE" }
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    struct Output {
        raw_init: Vec<u32>,
        raw_next: Vec<(usize, u32, &'static str)>,
        effects: Vec<String>,
    }

    impl Observer<Model> for Output {
        fn raw_initial(&mut self, state: &u32) {
            self.raw_init.push(*state);
        }

        fn raw_successor(&mut self, parent: StateId, edge: &Transition<u32, &'static str>) {
            self.raw_next
                .push((parent.index(), edge.target, edge.action));
        }

        fn effect(&mut self, effect: String) {
            self.effects.push(effect);
        }
    }

    fn check(model: &Model, options: Options) -> (Report<Model>, Output) {
        let mut output = Output::default();
        let report = search(model, options, &mut output);
        (report, output)
    }

    fn width(n: usize) -> Workers {
        Workers::Count(NonZeroUsize::new(n).unwrap())
    }

    fn counts(generated: usize, distinct: usize, queued: usize) -> Counters {
        Counters {
            generated,
            distinct,
            queued,
        }
    }

    fn witness<'a>(
        report: &'a Report<Model>,
        expected: &Violation<&str>,
    ) -> Option<&'a Witness<u32, &'static str>> {
        let Outcome::Violation { kind, witness } = &report.outcome else {
            panic!("expected {expected:?}, got {:?}", report.outcome);
        };
        assert_eq!(kind, expected);
        witness.as_ref()
    }

    #[test]
    fn measured_successor_order_with_and_without_duplicate() {
        // baseline/action-evaluation-order.json, Next.cfg and NoDup.cfg.
        let with_duplicate = [
            "SC:0:TRUE",
            "I:0:TRUE",
            "SC:1:TRUE",
            "AC:0,1:TRUE",
            "I:1:TRUE",
            "P:0,1:TRUE",
            "SC:1:TRUE",
            "AC:0,1:TRUE",
            "P:0,1:TRUE",
            "SC:2:FALSE",
            "I:2:TRUE",
            "P:0,2:TRUE",
            "SC:3:TRUE",
            "AC:0,3:FALSE",
            "I:3:TRUE",
            "P:0,3:TRUE",
            "SC:1:TRUE",
            "AC:1,1:TRUE",
            "P:1,1:TRUE",
        ];
        for workers in [width(1), width(2), width(8), Workers::Auto] {
            for duplicate in [true, false] {
                let mut next = vec![
                    (1, "First"),
                    (1, "Dup"),
                    (2, "StateRejected"),
                    (3, "ActionRejected"),
                ];
                let mut effects = with_duplicate.to_vec();
                if !duplicate {
                    next.remove(1);
                    effects.drain(6..9);
                }
                let model = Model {
                    init: vec![0],
                    next: HashMap::from([(0, next), (1, vec![(1, "Repeat")])]),
                    checks: Checks::MeasuredOrder,
                    ..Model::default()
                };
                let (report, log) = check(
                    &model,
                    Options {
                        workers,
                        ..Options::default()
                    },
                );
                assert_eq!(report.outcome, Outcome::Success);
                assert_eq!(
                    report.counters,
                    Some(counts(if duplicate { 6 } else { 5 }, 2, 0))
                );
                assert_eq!(report.depth, Some(2));
                assert_eq!(log.effects, effects);
                assert_eq!(log.raw_init, [0]);
                assert_eq!(log.raw_next.len(), if duplicate { 5 } else { 4 });
                assert!(report.graph.edges.is_none());
            }
        }
    }

    #[test]
    fn parallel_admission_preserves_order_with_colliding_keys_and_filtered_edges() {
        let run = |workers| {
            check(
                &Model {
                    init: vec![0, 1],
                    next: HashMap::from([
                        (
                            0,
                            vec![
                                (4, "first"),
                                (4, "duplicate"),
                                (2, "state rejected"),
                                (3, "action rejected"),
                            ],
                        ),
                        (1, vec![(4, "seen"), (5, "new")]),
                        (4, vec![(4, "stay")]),
                        (5, vec![(5, "stay")]),
                    ]),
                    checks: Checks::MeasuredOrder,
                    noisy_next: true,
                    ..Model::default()
                },
                Options {
                    workers: width(workers),
                    retain_edges: true,
                    ..Options::default()
                },
            )
        };
        let (serial, log) = run(1);
        let (parallel, parallel_log) = run(8);
        assert_eq!(serial.outcome, Outcome::Success);
        assert_eq!(serial.counters, Some(counts(10, 4, 0)));
        assert_eq!(serial.depth, Some(2));
        assert_eq!(serial.outcome, parallel.outcome);
        assert_eq!(serial.graph, parallel.graph);
        assert_eq!(serial.counters, parallel.counters);
        assert_eq!(serial.depth, parallel.depth);
        assert_eq!(log, parallel_log);
        assert_eq!(
            &log.effects[4..27],
            [
                "next:0",
                "SC:4:TRUE",
                "AC:0,4:TRUE",
                "I:4:TRUE",
                "P:0,4:TRUE",
                "SC:4:TRUE",
                "AC:0,4:TRUE",
                "P:0,4:TRUE",
                "SC:2:FALSE",
                "I:2:TRUE",
                "P:0,2:TRUE",
                "SC:3:TRUE",
                "AC:0,3:FALSE",
                "I:3:TRUE",
                "P:0,3:TRUE",
                "next:1",
                "SC:4:TRUE",
                "AC:1,4:TRUE",
                "P:1,4:TRUE",
                "SC:5:TRUE",
                "AC:1,5:TRUE",
                "I:5:TRUE",
                "P:1,5:TRUE",
            ]
        );
        let retained = serial.graph.edges.unwrap();
        assert_eq!(
            retained.iter().map(|edge| *edge.action).collect::<Vec<_>>(),
            ["first", "duplicate", "seen", "new", "stay", "stay"]
        );
    }

    #[test]
    fn measured_excluded_target_still_has_a_witness() {
        // baseline/design-controls.json, all three filtered-successor failures and the passing control.
        for (checks, bad_state, bad_action, failure) in [
            (Checks::StateConstraint, None, None, None),
            (
                Checks::StateConstraint,
                Some(1),
                None,
                Some(Violation::Invariant("Safe")),
            ),
            (
                Checks::ActionConstraint,
                Some(1),
                None,
                Some(Violation::Invariant("Safe")),
            ),
            (
                Checks::StateConstraint,
                None,
                Some("Step"),
                Some(Violation::ActionProperty("ActionOK")),
            ),
        ] {
            let model = Model {
                init: vec![0],
                next: HashMap::from([(0, vec![(1, "Step")])]),
                checks,
                bad_state,
                bad_action,
                ..Model::default()
            };
            let (report, output) = check(
                &model,
                Options {
                    retain_edges: true,
                    ..Options::default()
                },
            );
            assert_eq!(report.counters, Some(counts(2, 1, 0)));
            assert_eq!(report.depth, Some(1));
            assert_eq!(output.raw_next, [(0, 1, "Step")]);
            assert_eq!(report.graph.states.len(), 1);
            assert_eq!(report.graph.edges, Some(vec![]));
            if let Some(failure) = failure {
                let trace = witness(&report, &failure).unwrap();
                assert_eq!(*trace.initial, 0);
                assert_eq!(trace.steps.len(), 1);
                assert_eq!(
                    (*trace.steps[0].target, *trace.steps[0].action),
                    (1, "Step")
                );
                assert_eq!(trace.steps[0].target_id, None);
            } else {
                assert_eq!(report.outcome, Outcome::Success);
            }
        }
    }

    #[test]
    fn initial_and_constant_violations_omit_terminal_counters() {
        // design-controls.json filtered-init and native-counter-presence.json constant_false_pre_init.
        for (checks, expected_nodes) in [(Checks::StateConstraint, 1), (Checks::None, 2)] {
            let model = Model {
                init: vec![0, 0, 1, 2],
                checks,
                bad_state: Some(1),
                ..Model::default()
            };
            let (report, output) = check(&model, Options::default());
            let trace = witness(&report, &Violation::InitialInvariant("Safe")).unwrap();
            assert_eq!(*trace.initial, 1);
            assert_eq!(trace.steps, []);
            assert_eq!(report.counters, None);
            assert_eq!(report.depth, None);
            assert_eq!(report.graph.states.len(), expected_nodes);
            assert_eq!(output.raw_init, [0, 0, 1]);
            assert_eq!(output.raw_next, []);
        }
        let model = Model {
            startup: Startup::ConstantViolation,
            init: vec![0],
            ..Model::default()
        };
        let (report, output) = check(&model, Options::default());
        assert_eq!(
            witness(&report, &Violation::ConstantInvariant("FenceOutlivesKey")),
            None
        );
        assert_eq!(report.counters, None);
        assert_eq!(report.depth, None);
        assert_eq!(report.graph.states, []);
        assert_eq!(output.raw_init, []);
        assert_eq!(output.effects, ["preprocess"]);
    }

    #[test]
    fn all_initial_callbacks_count_even_when_rejected() {
        let model = Model {
            init: vec![1, 1, 2],
            checks: Checks::RejectAll,
            ..Model::default()
        };
        let (report, output) = check(&model, Options::default());
        assert_eq!(report.outcome, Outcome::Success);
        assert_eq!(report.counters, Some(counts(3, 0, 0)));
        assert_eq!(report.depth, Some(1));
        assert_eq!(output.raw_init, [1, 1, 2]);
        assert_eq!(output.raw_next, []);
    }

    #[test]
    fn contradictory_init_has_an_empty_graph_at_depth_one() {
        // baseline/search-controls.json, native-controls / Contradictory.
        let (report, output) = check(&Model::default(), Options::default());
        assert_eq!(report.outcome, Outcome::Success);
        assert_eq!(report.counters, Some(counts(0, 0, 0)));
        assert_eq!(report.depth, Some(1));
        assert_eq!(output, Output::default());
    }

    #[test]
    fn a_two_parent_layer_allocates_at_most_two_workers() {
        let hardware = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        for requested in [16, i32::MAX as usize] {
            let model = Model {
                init: vec![0, 1],
                next: HashMap::from([(0, vec![(0, "stay")]), (1, vec![(1, "stay")])]),
                schedule: Some(Schedule {
                    wait_at_first: (hardware >= 2).then_some(0),
                    ..Schedule::default()
                }),
                ..Model::default()
            };
            let (report, output) = check(
                &model,
                Options {
                    workers: width(requested),
                    ..Options::default()
                },
            );
            assert_eq!(report.outcome, Outcome::Success);
            assert_eq!(output.raw_next, [(0, 0, "stay"), (1, 1, "stay")]);
            let processing = model.schedule.as_ref().unwrap().processing.lock().unwrap();
            if hardware >= 2 {
                assert_eq!(processing.pool_widths, [2, 2]);
                assert_ne!(processing.parents[0].1, processing.parents[1].1);
            } else {
                assert_eq!(processing.pool_widths, []);
            }
        }
    }

    #[test]
    fn deadlock_requires_no_raw_successors_and_cli_suppression_wins() {
        // baseline/cli-option-controls.json, the six CLI/config combinations.
        let model = Model {
            init: vec![0],
            ..Model::default()
        };
        for config in [None, Some(true), Some(false)] {
            for cli in [false, true] {
                let (report, _) = check(
                    &model,
                    Options {
                        check_deadlock: config,
                        cli_deadlock_disabled: cli,
                        ..Options::default()
                    },
                );
                if config.unwrap_or(true) && !cli {
                    let trace = witness(&report, &Violation::Deadlock).unwrap();
                    assert_eq!(*trace.initial, 0);
                    assert_eq!(trace.steps, []);
                } else {
                    assert_eq!(report.outcome, Outcome::Success);
                }
                assert_eq!(report.counters, Some(counts(1, 1, 0)));
            }
        }
    }

    #[test]
    fn exact_key_collisions_and_seen_final_target_keep_the_concrete_edge() {
        let model = Model {
            init: vec![0],
            next: HashMap::from([(
                0,
                vec![(1, "new"), (3, "alternate"), (5, "bad"), (2, "unreached")],
            )]),
            bad_action: Some("bad"),
            reduce: true,
            ..Model::default()
        };
        let (report, output) = check(
            &model,
            Options {
                retain_edges: true,
                ..Options::default()
            },
        );
        let trace = witness(&report, &Violation::ActionProperty("ActionOK")).unwrap();
        assert_eq!(report.counters, Some(counts(4, 2, 1)));
        assert_eq!(
            report
                .graph
                .states
                .iter()
                .map(|node| *node.state)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(*trace.initial, 0);
        assert_eq!(trace.steps.len(), 1);
        assert_eq!((*trace.steps[0].target, *trace.steps[0].action), (5, "bad"));
        assert_eq!(trace.steps[0].target_id.unwrap().index(), 1);
        assert_eq!(
            output.raw_next,
            [(0, 1, "new"), (0, 3, "alternate"), (0, 5, "bad")]
        );
        let edges = report.graph.edges.unwrap();
        assert_eq!(
            edges
                .iter()
                .map(|e| (e.from.index(), e.to.index(), *e.target, *e.action))
                .collect::<Vec<_>>(),
            [(0, 1, 1, "new"), (0, 1, 3, "alternate"), (0, 1, 5, "bad")]
        );
    }

    #[test]
    fn errors_keep_the_committed_prefix_and_init_replay_effect() {
        // baseline/design-controls.json, print-and-assert-fail repeats its diagnostic evaluation.
        let (report, output) = check(
            &Model {
                startup: Startup::InitAssertion,
                ..Model::default()
            },
            Options::default(),
        );
        assert_eq!(
            report.outcome,
            Outcome::Error {
                phase: Phase::Init,
                error: ProviderError::Native {
                    kind: NativeErrorKind::Assertion,
                    diagnostic: "synthetic assertion",
                },
            }
        );
        assert_eq!(report.counters, Some(counts(0, 0, 0)));
        assert_eq!(
            output.effects,
            ["<<\"PRINT-BEFORE\", 0>>", "<<\"PRINT-BEFORE\", 0>>"]
        );
        for error in [
            ProviderError::Evaluation("edge type"),
            ProviderError::Unsupported("edge operator"),
        ] {
            let model = Model {
                init: vec![0],
                next: HashMap::from([(0, vec![(1, "a"), (2, "unreached")])]),
                edge_error: Some(error.clone()),
                ..Model::default()
            };
            let (report, output) = check(&model, Options::default());
            assert_eq!(
                report.outcome,
                Outcome::Error {
                    phase: Phase::ActionProperty,
                    error
                }
            );
            assert_eq!(report.counters, None);
            assert_eq!(report.depth, None);
            assert_eq!(report.graph.states.len(), 2); // Admitted before the check.
            assert_eq!(output.raw_next, [(0, 1, "a")]);
        }
    }

    #[test]
    fn next_error_commits_after_its_raw_callbacks() {
        let model = Model {
            init: vec![0, 1],
            next: HashMap::from([(0, vec![(2, "first")]), (1, vec![(3, "later")])]),
            next_error_at: Some(0),
            noisy_next: true,
            ..Model::default()
        };
        for workers in [width(1), width(8)] {
            let (report, output) = check(
                &model,
                Options {
                    workers,
                    ..Options::default()
                },
            );
            assert_eq!(
                report.outcome,
                Outcome::Error {
                    phase: Phase::Next,
                    error: ProviderError::Native {
                        kind: NativeErrorKind::Assertion,
                        diagnostic: "Next expression",
                    },
                }
            );
            assert_eq!(report.counters, Some(counts(3, 3, 2)));
            assert_eq!(output.raw_next, [(0, 2, "first")]);
            assert_eq!(output.effects, ["next:0"]);
        }
    }

    #[test]
    fn parallel_work_stealing_commits_the_same_shortest_witness_and_bounds_later_streams() {
        fn run(
            workers: Workers,
            delay_zero: bool,
            wait_for_flood: bool,
        ) -> (Report<Model>, Output) {
            let model = Model {
                init: (0..8).collect(),
                next: HashMap::from([
                    (
                        0,
                        vec![
                            (8, "longer"),
                            (9, "bad:shortest"),
                            (10, "bad:same-parent-tie"),
                        ],
                    ),
                    (1, vec![(11, "bad:other-parent-tie")]),
                    (8, vec![(12, "bad:longer-failure")]),
                ]),
                noisy_next: true,
                schedule: Some(Schedule {
                    wait_at_first: delay_zero.then_some(if wait_for_flood { 32 } else { 0 }),
                    flood: 100_000,
                    ..Schedule::default()
                }),
                next_error_at: Some(1),
                ..Model::default()
            };
            let result = check(
                &model,
                Options {
                    workers,
                    retain_edges: true,
                    ..Options::default()
                },
            );
            let processing = model.schedule.as_ref().unwrap().processing.lock().unwrap();
            if delay_zero {
                assert!(processing.parent_one_finished);
                let threads: HashSet<_> = processing.parents.iter().map(|(_, id)| *id).collect();
                assert!(threads.len() > 1);
            }
            if wait_for_flood {
                assert!((32..=34).contains(&processing.attempted_flood));
            }
            assert!(processing.attempted_flood < 256);
            result
        }
        let (serial, log) = run(width(1), false, false);
        let hardware = thread::available_parallelism().map_or(1, NonZeroUsize::get);
        for (workers, delayed, flood) in [
            (width(2), hardware >= 2, false),
            (width(8), hardware >= 2, hardware >= 3),
            (Workers::Auto, false, false),
        ] {
            let (parallel, parallel_log) = run(workers, delayed, flood);
            assert_eq!(parallel.outcome, serial.outcome);
            assert_eq!(parallel.graph, serial.graph);
            assert_eq!(parallel.counters, serial.counters);
            assert_eq!(parallel.depth, serial.depth);
            assert_eq!(parallel_log, log);
        }
        assert_eq!(serial.counters, Some(counts(10, 10, 8)));
        assert_eq!(log.effects, ["next:0"]);
        assert_eq!(log.raw_next, [(0, 8, "longer"), (0, 9, "bad:shortest")]);
        let trace = witness(&serial, &Violation::ActionProperty("ActionOK")).unwrap();
        assert_eq!(*trace.initial, 0);
        assert_eq!(
            (*trace.steps[0].target, *trace.steps[0].action),
            (9, "bad:shortest")
        );
    }

    #[test]
    fn bfs_reconstructs_a_multi_step_prefix_before_a_seen_final_transition() {
        let model = Model {
            init: vec![0],
            next: HashMap::from([
                (0, vec![(1, "left"), (2, "right")]),
                (1, vec![(3, "down"), (4, "later")]),
                (2, vec![(3, "tie")]),
                (3, vec![(0, "back")]),
            ]),
            bad_action: Some("back"),
            ..Model::default()
        };
        let (report, _) = check(
            &model,
            Options {
                workers: width(8),
                ..Options::default()
            },
        );
        let trace = witness(&report, &Violation::ActionProperty("ActionOK")).unwrap();
        assert_eq!(*trace.initial, 0);
        assert_eq!(
            trace
                .steps
                .iter()
                .map(|step| (*step.target, *step.action))
                .collect::<Vec<_>>(),
            [(1, "left"), (3, "down"), (0, "back")]
        );
        assert_eq!(trace.steps[2].target_id.unwrap().index(), 0);
        assert_eq!(report.counters, Some(counts(7, 5, 1)));
    }
}
