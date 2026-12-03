//! Exhaustive finite safety checks through the public search API.

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::convert::Infallible;
    use std::num::NonZeroUsize;

    use diodor_search::{
        Counters, Generation, InitCallback, NextCallback, Observer, Options, Outcome,
        ProviderError, Report, StateId, Transition, TransitionProvider, Violation, Workers, search,
    };

    const VERTICES: usize = 3;
    const GRAPHS: usize = 1 << (VERTICES * VERTICES);
    const MASKS: usize = 1 << VERTICES;
    const INVARIANT: &str = "SafeVertex";
    const NONIDENTITY_KEYS: [[usize; VERTICES]; 4] = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]];

    // Every simple path from 0, before testing whether its edges exist.
    // Cycles cannot improve a shortest path, including one ending at 0.
    const SIMPLE_PATHS: [&[usize]; 5] = [&[0], &[0, 1], &[0, 1, 2], &[0, 2], &[0, 2, 1]];

    struct System {
        edges: usize,
        violations: usize,
        keys: [usize; VERTICES],
    }

    impl System {
        const fn has_edge(&self, from: usize, to: usize) -> bool {
            self.edges & (1 << (from * VERTICES + to)) != 0
        }

        const fn is_bad(&self, vertex: usize) -> bool {
            self.violations & (1 << vertex) != 0
        }
    }

    impl TransitionProvider for System {
        type State = usize;
        type Key = usize;
        type Action = (usize, usize);
        type Effect = usize;
        type Error = Infallible;
        type Property = &'static str;

        fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Infallible>> {
            let _flow = emit(Generation::Candidate(0));
            Ok(())
        }

        fn next(
            &self,
            from: &usize,
            emit: &mut NextCallback<'_, Self>,
        ) -> Result<(), ProviderError<Infallible>> {
            for to in 0..VERTICES {
                if self.has_edge(*from, to)
                    && emit(Generation::Candidate(Transition {
                        target: to,
                        action: (*from, to),
                    }))
                    .is_break()
                {
                    return Ok(());
                }
            }
            let _flow = emit(Generation::Effect(*from));
            Ok(())
        }

        fn visited_key(
            &self,
            state: &usize,
            _: &mut dyn FnMut(usize),
        ) -> Result<usize, ProviderError<Infallible>> {
            Ok(self.keys[*state])
        }

        fn invariant(
            &self,
            state: &usize,
            _: &mut dyn FnMut(usize),
        ) -> Result<Option<&'static str>, ProviderError<Infallible>> {
            Ok(self.is_bad(*state).then_some(INVARIANT))
        }
    }

    #[derive(Default)]
    struct Expansions(Vec<usize>);

    impl Observer<System> for Expansions {
        fn effect(&mut self, parent: usize) {
            self.0.push(parent);
        }
    }

    fn check_case(system: &System, workers: NonZeroUsize) {
        let case = format!(
            "edges={:#05x} violations={:#x} workers={workers}",
            system.edges, system.violations
        );
        let paths = SIMPLE_PATHS.into_iter().filter(|path| {
            path.windows(2)
                .all(|edge| system.has_edge(edge[0], edge[1]))
        });
        let mut reachable = [false; VERTICES];
        let mut first_failure = None;
        for path in paths {
            let target = path[path.len() - 1];
            reachable[target] = true;
            let key = (path.len(), path);
            if system.is_bad(target) && first_failure.is_none_or(|best| key < best) {
                first_failure = Some(key);
            }
        }

        let mut expanded = Expansions::default();
        let report = search(
            system,
            Options {
                workers: Workers::Count(workers),
                cli_deadlock_disabled: true,
                ..Options::default()
            },
            &mut expanded,
        );
        assert!(
            report.error_trace.is_none(),
            "{case}: unexpected error trace"
        );

        if let Some((length, expected)) = first_failure {
            let expected_kind = if length == 1 {
                Violation::InitialInvariant(INVARIANT)
            } else {
                Violation::Invariant(INVARIANT)
            };
            let actual_kind = match &report.outcome {
                Outcome::Violation {
                    kind,
                    witness: Some(witness),
                } => {
                    assert_eq!(*witness.initial, 0, "{case}: witness initial vertex");
                    assert_eq!(witness.steps.len(), length - 1, "{case}: shortest distance");
                    let mut from = *witness.initial;
                    for (step, &expected_target) in witness.steps.iter().zip(&expected[1..]) {
                        let to = *step.target;
                        assert!(
                            to < VERTICES && system.has_edge(from, to),
                            "{case}: invalid witness edge {from} -> {to}"
                        );
                        assert_eq!(*step.action, (from, to), "{case}: concrete action");
                        assert_eq!(to, expected_target, "{case}: first shortest violation path");
                        from = to;
                    }
                    assert!(
                        system.is_bad(from),
                        "{case}: final vertex must violate invariant"
                    );
                    Some(kind)
                }
                _ => None,
            };
            assert_eq!(
                actual_kind,
                Some(&expected_kind),
                "{case}: expected {expected:?}, got {:?}",
                report.outcome
            );
        } else {
            assert_eq!(
                report.outcome,
                Outcome::Success,
                "{case}: safe system must pass"
            );
            let expected: Vec<_> = (0..VERTICES).filter(|&vertex| reachable[vertex]).collect();
            let mut states: Vec<_> = report.graph.states.iter().map(|node| *node.state).collect();
            states.sort_unstable();
            assert_eq!(states, expected, "{case}: exact reachable states");
            expanded.0.sort_unstable();
            assert_eq!(
                expanded.0, expected,
                "{case}: each reachable vertex expanded once"
            );
        }
    }

    fn sweep(workers: NonZeroUsize) {
        for edges in 0..GRAPHS {
            for violations in 0..MASKS {
                check_case(
                    &System {
                        edges,
                        violations,
                        keys: [0, 1, 2],
                    },
                    workers,
                );
            }
        }
    }

    #[test]
    fn exhaustive_width_one() {
        sweep(NonZeroUsize::MIN);
    }

    #[test]
    fn exhaustive_width_eight() {
        sweep(NonZeroUsize::new(8).expect("eight workers is a nonzero width"));
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stop {
        Exhausted,
        InitialInvariant,
        SuccessorInvariant,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ReferenceNode {
        state: usize,
        depth: usize,
        predecessor: Option<(usize, (usize, usize))>,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ReferenceEdge {
        from: usize,
        to: usize,
        target: usize,
        action: (usize, usize),
    }

    struct Reference {
        stop: Stop,
        queued: usize,
        nodes: Vec<ReferenceNode>,
        edges: Vec<ReferenceEdge>,
    }

    fn reference(system: &System) -> Reference {
        let mut nodes = vec![ReferenceNode {
            state: 0,
            depth: 1,
            predecessor: None,
        }];
        let mut edges = Vec::new();
        if system.violations & 1 != 0 {
            return Reference {
                stop: Stop::InitialInvariant,
                queued: 1,
                nodes,
                edges,
            };
        }

        let mut stop = Stop::Exhausted;
        let mut pending = VecDeque::from([0_usize]);
        'bfs: while let Some(from) = pending.pop_front() {
            let state = nodes[from].state;
            let row = system.edges >> (state * VERTICES);
            for target in 0..VERTICES {
                if (row >> target) & 1 == 0 {
                    continue;
                }
                let action = (state, target);
                let known = nodes
                    .iter()
                    .position(|node| system.keys[node.state] == system.keys[target]);
                let to = known.unwrap_or(nodes.len());
                edges.push(ReferenceEdge {
                    from,
                    to,
                    target,
                    action,
                });
                if known.is_some() {
                    continue;
                }

                // A new key and its incoming edge are stored even if its check fails.
                nodes.push(ReferenceNode {
                    state: target,
                    depth: nodes[from].depth + 1,
                    predecessor: Some((from, action)),
                });
                if (system.violations >> target) & 1 != 0 {
                    stop = Stop::SuccessorInvariant;
                    break 'bfs;
                }
                pending.push_back(to);
            }
        }
        Reference {
            stop,
            queued: pending.len(),
            nodes,
            edges,
        }
    }

    fn check_key_outcome(report: &Report<System>, expected: &Reference, case: &str) {
        let kind = match expected.stop {
            Stop::Exhausted => {
                assert_eq!(report.outcome, Outcome::Success, "{case}: outcome");
                return;
            }
            Stop::InitialInvariant => Violation::InitialInvariant(INVARIANT),
            Stop::SuccessorInvariant => Violation::Invariant(INVARIANT),
        };
        let Outcome::Violation {
            kind: actual_kind,
            witness: Some(witness),
        } = &report.outcome
        else {
            panic!("{case}: expected {kind:?}, got {:?}", report.outcome);
        };
        assert_eq!(*actual_kind, kind, "{case}: invariant");
        assert_eq!(*witness.initial, 0, "{case}: witness initial state");
        let steps: Vec<_> = witness
            .steps
            .iter()
            .map(|step| {
                (
                    step.target_id.map(StateId::index),
                    *step.target,
                    *step.action,
                )
            })
            .collect();
        if expected.stop == Stop::SuccessorInvariant {
            // The second key can only be discovered directly from the initial state.
            let failed = expected.edges.last().expect("failing edge is retained");
            assert_eq!(
                steps,
                [(Some(failed.to), failed.target, failed.action)],
                "{case}: witness of failed new key"
            );
        } else {
            assert!(steps.is_empty(), "{case}: initial violation has no steps");
        }
    }

    fn check_key_case(system: &System, workers: NonZeroUsize) {
        let case = format!(
            "edges={:#05x} violations={:#x} keys={:?} workers={workers}",
            system.edges, system.violations, system.keys
        );
        let expected = reference(system);
        let report = search(
            system,
            Options {
                workers: Workers::Count(workers),
                cli_deadlock_disabled: true,
                retain_edges: true,
                ..Options::default()
            },
            &mut (),
        );
        check_key_outcome(&report, &expected, &case);
        let (exit_code, counters, depth) = if expected.stop == Stop::InitialInvariant {
            (12, None, None)
        } else {
            (
                if expected.stop == Stop::Exhausted {
                    0
                } else {
                    12
                },
                Some(Counters {
                    generated: 1 + expected.edges.len(),
                    distinct: expected.nodes.len(),
                    queued: expected.queued,
                }),
                expected.nodes.last().map(|node| node.depth),
            )
        };
        assert_eq!(
            report.native_exit_code,
            Some(exit_code),
            "{case}: exit code"
        );
        assert_eq!(report.error_trace, None, "{case}: error trace");
        assert_eq!(report.counters, counters, "{case}: counters");
        assert_eq!(report.depth, depth, "{case}: final depth");

        let nodes: Vec<_> = report
            .graph
            .states
            .iter()
            .map(|node| ReferenceNode {
                state: *node.state,
                depth: node.depth,
                predecessor: node
                    .predecessor
                    .as_ref()
                    .map(|pred| (pred.from.index(), *pred.action)),
            })
            .collect();
        assert_eq!(
            nodes, expected.nodes,
            "{case}: representatives and predecessors"
        );
        let edges = report.graph.edges.map(|edges| {
            edges
                .iter()
                .map(|edge| ReferenceEdge {
                    from: edge.from.index(),
                    to: edge.to.index(),
                    target: *edge.target,
                    action: *edge.action,
                })
                .collect::<Vec<_>>()
        });
        assert_eq!(
            edges,
            Some(expected.edges),
            "{case}: ordered retained edges"
        );
    }

    fn sweep_visited_keys(workers: NonZeroUsize) {
        // The initial layer has one parent and consumes one of at most two keys.
        // With at most one later representative, neither width has two eligible parents.
        for edges in 0..GRAPHS {
            for violations in 0..MASKS {
                for keys in NONIDENTITY_KEYS {
                    check_key_case(
                        &System {
                            edges,
                            violations,
                            keys,
                        },
                        workers,
                    );
                }
            }
        }
    }

    #[test]
    fn exhaustive_visited_keys_width_one() {
        sweep_visited_keys(NonZeroUsize::MIN);
    }

    #[test]
    fn exhaustive_visited_keys_width_eight() {
        sweep_visited_keys(NonZeroUsize::new(8).expect("eight workers is a nonzero width"));
    }
}
