//! Temporal graph validation and model checking against independent lasso semantics.

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, time::Instant};

    use diodor_temporal::*;

    const P: StateAtomId = StateAtomId(17);
    const Q: StateAtomId = StateAtomId(43);
    const HIT: EdgeAtomId = EdgeAtomId(17);
    const UP: ActionId = ActionId(31);
    const SERVE: ActionId = ActionId(71);
    const BOUNCE: ActionId = ActionId(91);

    fn state(value: usize) -> StateId {
        StateId(100 + 11 * value as u64)
    }

    fn edge_id(value: usize) -> EdgeId {
        EdgeId(900 + 7 * value as u64)
    }

    fn vertex(index: usize, p: bool, q: bool, enabled: &[bool]) -> State {
        State {
            id: state(index),
            atoms: vec![p, q],
            enabled: enabled.to_vec(),
        }
    }

    fn step(id: usize, from: usize, to: usize, hit: bool, taken: &[bool]) -> Edge {
        Edge {
            id: edge_id(id),
            from: state(from),
            to: state(to),
            kind: EdgeKind::Step,
            atoms: vec![hit],
            taken: taken.to_vec(),
        }
    }

    fn stutter(id: usize, at: usize, actions: usize) -> Edge {
        Edge {
            kind: EdgeKind::Stutter,
            ..step(id, at, at, false, &vec![false; actions])
        }
    }

    fn input(
        initials: &[usize],
        states: Vec<State>,
        edges: Vec<Edge>,
        actions: &[ActionId],
    ) -> GraphInput {
        GraphInput {
            completeness: Completeness::Complete,
            initial: initials.iter().copied().map(state).collect(),
            state_atoms: vec![P, Q],
            edge_atoms: vec![HIT],
            actions: actions.to_vec(),
            states,
            edges,
        }
    }

    fn not(p: Formula) -> Formula {
        Formula::Not(Box::new(p))
    }

    fn always(p: Formula) -> Formula {
        Formula::Always(Box::new(p))
    }

    fn eventually(p: Formula) -> Formula {
        Formula::Eventually(Box::new(p))
    }

    fn implies(p: Formula, q: Formula) -> Formula {
        Formula::Implies(Box::new(p), Box::new(q))
    }

    fn leads_to(p: Formula, q: Formula) -> Formula {
        Formula::LeadsTo(Box::new(p), Box::new(q))
    }

    fn p() -> Formula {
        Formula::State(P)
    }

    fn q() -> Formula {
        Formula::State(Q)
    }

    fn hit() -> Formula {
        Formula::Edge(HIT)
    }

    // Read the raw tables, replay by edge ID and interpret each operator directly
    // over the finitely many positions reachable from its evaluation point.
    struct Oracle<'a> {
        input: &'a GraphInput,
        steps: Vec<&'a Edge>,
        entry: usize,
    }

    impl<'a> Oracle<'a> {
        fn new(input: &'a GraphInput, lasso: &Lasso) -> Self {
            assert!(input.initial.contains(&lasso.initial));
            assert_ne!(lasso.cycle, []);
            let mut at = lasso.initial;
            let steps = lasso
                .prefix
                .iter()
                .chain(&lasso.cycle)
                .enumerate()
                .map(|(i, id)| {
                    if i == lasso.prefix.len() {
                        assert_eq!(at, lasso.loop_entry);
                    }
                    let edge = input.edges.iter().find(|edge| edge.id == *id).unwrap();
                    assert_eq!(edge.from, at);
                    at = edge.to;
                    edge
                })
                .collect();
            assert_eq!(at, lasso.loop_entry);
            Self {
                input,
                steps,
                entry: lasso.prefix.len(),
            }
        }

        fn state_at(&self, i: usize) -> &State {
            self.input
                .states
                .iter()
                .find(|s| s.id == self.steps[i].from)
                .unwrap()
        }

        fn at(&self, formula: &Formula, i: usize) -> bool {
            let future = i.min(self.entry)..self.steps.len();
            match formula {
                Formula::True => true,
                Formula::False => false,
                Formula::State(id) => {
                    self.state_at(i).atoms
                        [self.input.state_atoms.iter().position(|a| a == id).unwrap()]
                }
                Formula::Edge(id) => {
                    self.steps[i].atoms[self.input.edge_atoms.iter().position(|a| a == id).unwrap()]
                }
                Formula::Not(p) => !self.at(p, i),
                Formula::And(ps) => ps.iter().all(|p| self.at(p, i)),
                Formula::Or(ps) => ps.iter().any(|p| self.at(p, i)),
                Formula::Implies(p, q) => !self.at(p, i) || self.at(q, i),
                Formula::Always(p) => future.into_iter().all(|j| self.at(p, j)),
                Formula::Eventually(p) => future.into_iter().any(|j| self.at(p, j)),
                Formula::LeadsTo(p, q) => future.into_iter().all(|j| {
                    !self.at(p, j) || (j.min(self.entry)..self.steps.len()).any(|k| self.at(q, k))
                }),
            }
        }

        fn fair(&self, fairness: &[Fairness]) -> bool {
            fairness.iter().all(|clause| {
                let (id, strong) = match *clause {
                    Fairness::Weak(id) => (id, false),
                    Fairness::Strong(id) => (id, true),
                };
                let action = self.input.actions.iter().position(|a| *a == id).unwrap();
                let mut enabled =
                    (self.entry..self.steps.len()).map(|i| self.state_at(i).enabled[action]);
                let required = if strong {
                    enabled.any(|e| e)
                } else {
                    enabled.all(|e| e)
                };
                !required
                    || self.steps[self.entry..]
                        .iter()
                        .any(|edge| edge.taken[action])
            })
        }
    }

    fn assert_check(
        raw: &GraphInput,
        graph: &Graph,
        property: &Formula,
        fairness: &[Fairness],
        passes: bool,
    ) -> Option<Lasso> {
        let verdict = check(graph, property, fairness, Limits::default()).unwrap();
        match verdict {
            Verdict::Holds => {
                assert!(
                    passes,
                    "expected a witness for {property:?} under {fairness:?}"
                );
                None
            }
            Verdict::Violated(lasso) => {
                let replay = Oracle::new(raw, &lasso);
                assert!(replay.fair(fairness), "{lasso:?}");
                assert!(!replay.at(property, 0), "{property:?} on {lasso:?}");
                let evaluation =
                    verify_lasso(graph, property, fairness, &lasso, Limits::default()).unwrap();
                assert!(!evaluation.property_holds, "{property:?} on {lasso:?}");
                assert!(evaluation.violated_fairness.is_empty(), "{lasso:?}");
                assert!(
                    !passes,
                    "unexpected violation of {property:?} under {fairness:?}: {lasso:?}"
                );
                Some(lasso)
            }
        }
    }

    #[test]
    fn native_three_state_fairness_controls() {
        // baseline/design-controls.json, fair_subcycles. Done is a real self-edge.
        let raw = input(
            &[0],
            vec![
                vertex(0, false, false, &[true, false, true]),
                vertex(1, false, false, &[false, true, true]),
                vertex(2, true, false, &[false, false, false]),
            ],
            vec![
                step(0, 0, 1, false, &[true, false, true]),
                step(1, 1, 0, false, &[false, false, true]),
                step(2, 1, 2, false, &[false, true, false]),
                step(3, 2, 2, false, &[false, false, false]),
                stutter(4, 0, 3),
                stutter(5, 1, 3),
                stutter(6, 2, 3),
            ],
            &[UP, SERVE, BOUNCE],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let property = eventually(p());
        let serve = Fairness::Strong(SERVE);
        let lasso = assert_check(&raw, &graph, &property, &[serve], false).unwrap();
        assert_eq!(lasso.loop_entry, state(0));
        assert_eq!(lasso.cycle, vec![edge_id(4)]);
        assert_check(
            &raw,
            &graph,
            &property,
            &[Fairness::Strong(UP), serve],
            true,
        );
        let lasso = assert_check(
            &raw,
            &graph,
            &property,
            &[Fairness::Weak(BOUNCE), Fairness::Weak(SERVE)],
            false,
        )
        .unwrap();
        assert!(lasso.cycle.contains(&edge_id(0)));
        assert!(lasso.cycle.contains(&edge_id(1)));
    }

    #[test]
    fn enabledness_survives_constraints_and_actions_outside_next() {
        // ConstrainedFairness and OutsideEnabled have the same admitted states.
        // OutsideEnabled also has a real unchanged Next edge.
        for real_next in [false, true] {
            let mut edges = vec![stutter(0, 0, 1)];
            if real_next {
                edges.push(step(1, 0, 0, true, &[false]));
            }
            let raw = input(
                &[0],
                vec![vertex(0, false, false, &[true])],
                edges,
                &[SERVE],
            );
            let graph = Graph::new(raw.clone()).unwrap();
            let property = eventually(p());
            let lasso = assert_check(&raw, &graph, &property, &[], false).unwrap();
            for fairness in [Fairness::Weak(SERVE), Fairness::Strong(SERVE)] {
                assert_check(&raw, &graph, &property, &[fairness], true);
                let result =
                    verify_lasso(&graph, &property, &[fairness], &lasso, Limits::default())
                        .unwrap();
                assert!(!result.property_holds);
                assert_eq!(result.violated_fairness, vec![fairness]);
            }
        }
    }

    #[test]
    fn alternating_eventual_stability_checks_the_whole_implication() {
        let raw = input(
            &[0],
            vec![vertex(0, true, true, &[]), vertex(1, false, false, &[])],
            vec![step(0, 0, 1, false, &[]), step(1, 1, 0, false, &[])],
            &[],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let stable = |f| eventually(always(f));
        assert_check(
            &raw,
            &graph,
            &implies(stable(p()), stable(not(q()))),
            &[],
            true,
        );
        assert_check(
            &raw,
            &graph,
            &implies(always(eventually(p())), stable(not(q()))),
            &[],
            false,
        );
        assert_check(&raw, &graph, &leads_to(p(), not(q())), &[], true);
        assert_check(&raw, &graph, &stable(p()), &[], false);
    }

    #[test]
    fn nonbottom_branch_has_a_fair_subcycle_with_a_prefix() {
        let raw = input(
            &[0],
            vec![
                vertex(0, false, false, &[true]),
                vertex(1, false, false, &[false]),
                vertex(2, false, false, &[true]),
                vertex(3, true, false, &[false]),
            ],
            vec![
                step(0, 0, 1, false, &[false]),
                step(1, 1, 2, false, &[false]),
                step(2, 2, 1, false, &[false]),
                step(3, 2, 3, false, &[true]),
                stutter(4, 1, 1),
                stutter(5, 3, 1),
            ],
            &[SERVE],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let lasso = assert_check(
            &raw,
            &graph,
            &eventually(p()),
            &[Fairness::Strong(SERVE)],
            false,
        )
        .unwrap();
        assert_eq!(lasso.prefix, vec![edge_id(0)]);
        assert_eq!(lasso.loop_entry, state(1));
        assert_eq!(lasso.cycle, vec![edge_id(4)]);
    }

    #[test]
    fn second_strong_prune_rechecks_weak_obligations() {
        let raw = input(
            &[0],
            vec![
                vertex(0, true, false, &[true, false, false]),
                vertex(1, false, false, &[false, true, true]),
                vertex(2, false, false, &[false, false, true]),
            ],
            vec![
                step(0, 0, 1, false, &[false, false, false]),
                step(1, 1, 0, false, &[false, true, false]),
                step(2, 1, 2, false, &[false, false, false]),
                step(3, 2, 1, false, &[false, false, true]),
                stutter(4, 2, 3),
            ],
            &[UP, SERVE, BOUNCE],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let strong = [Fairness::Strong(UP), Fairness::Strong(SERVE)];
        let lasso = assert_check(&raw, &graph, &Formula::False, &strong, false).unwrap();
        assert_eq!(lasso.prefix, vec![edge_id(0), edge_id(2)]);
        assert_eq!(lasso.cycle, vec![edge_id(4)]);
        assert_check(
            &raw,
            &graph,
            &Formula::False,
            &[strong[0], Fairness::Weak(BOUNCE), strong[1]],
            true,
        );
        // The original SCC meets GF P, but the sole surviving fair subcycle
        // cannot discharge its Until. P on the prefix cannot stand in for it.
        assert_check(&raw, &graph, &not(always(eventually(p()))), &strong, true);
    }

    #[test]
    fn parallel_edges_and_real_self_edges_keep_concrete_identity() {
        let raw = input(
            &[0],
            vec![
                vertex(0, true, false, &[true]),
                vertex(1, true, false, &[false]),
            ],
            vec![
                step(0, 0, 1, false, &[false]),
                step(1, 0, 1, true, &[true]),
                step(2, 1, 0, true, &[false]),
                stutter(3, 0, 1),
                step(4, 0, 0, true, &[false]),
            ],
            &[UP],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let lasso = assert_check(
            &raw,
            &graph,
            &not(always(hit())),
            &[Fairness::Strong(UP)],
            false,
        )
        .unwrap();
        assert!(lasso.cycle.contains(&edge_id(1)));
        assert!(lasso.cycle.contains(&edge_id(2)));
        assert!(!lasso.cycle.contains(&edge_id(0)));
        assert!(!lasso.cycle.contains(&edge_id(3)));
        assert_eq!(graph.edge(edge_id(3)).unwrap().kind, EdgeKind::Stutter);
        assert_eq!(graph.edge(edge_id(4)).unwrap().kind, EdgeKind::Step);
        assert!(graph.edge(edge_id(100)).is_none());

        let self_step = Lasso {
            initial: state(0),
            prefix: vec![],
            loop_entry: state(0),
            cycle: vec![edge_id(4)],
        };
        let fairness = Fairness::Weak(UP);
        let result = verify_lasso(
            &graph,
            &always(hit()),
            &[fairness],
            &self_step,
            Limits::default(),
        )
        .unwrap();
        assert!(result.property_holds);
        assert_eq!(result.violated_fairness, vec![fairness]);
    }

    #[test]
    fn a_concrete_step_to_the_same_state_cannot_take_a_fair_action() {
        let raw = input(
            &[0],
            vec![vertex(0, false, false, &[true])],
            vec![step(0, 0, 0, true, &[true])],
            &[UP],
        );
        let mut stutter = raw.clone();
        stutter.edges[0].kind = EdgeKind::Stutter;
        assert!(matches!(Graph::new(stutter), Err(Error::InvalidStutter(id)) if id == edge_id(0)));
        assert!(matches!(
            Graph::new(raw),
            Err(Error::TakingOnSelfEdge { edge, action: UP }) if edge == edge_id(0)
        ));
    }

    #[test]
    fn leads_to_product_can_revisit_each_concrete_state_with_another_residual() {
        let n = 8;
        let raw = input(
            &[0],
            (0..n).map(|i| vertex(i, true, false, &[])).collect(),
            (0..n)
                .map(|i| step(i, i, (i + 1) % n, false, &[]))
                .collect(),
            &[],
        );
        let graph = Graph::new(raw).unwrap();
        let property = leads_to(p(), q());
        let default = Limits::default();
        assert_eq!(
            check(
                &graph,
                &property,
                &[],
                Limits {
                    max_product_states: n,
                    ..default
                }
            ),
            Err(Error::LimitExceeded(Resource::ProductStates))
        );
        assert_eq!(
            check(
                &graph,
                &property,
                &[],
                Limits {
                    max_product_edges: 3 * n - 1,
                    ..default
                }
            ),
            Err(Error::LimitExceeded(Resource::ProductEdges))
        );
        let limits = Limits {
            max_product_states: 2 * n,
            max_product_edges: 3 * n,
            ..default
        };
        let Verdict::Violated(lasso) = check(&graph, &property, &[], limits).unwrap() else {
            panic!("expected a leads-to violation");
        };
        assert!(
            verify_lasso(&graph, &property, &[], &lasso, limits)
                .unwrap()
                .is_counterexample()
        );
        assert_eq!(default.max_product_states, usize::MAX);
        assert_eq!(default.max_product_edges, usize::MAX);
    }

    #[test]
    fn generalized_acceptance_connects_obligations_on_different_cycles() {
        let raw = input(
            &[0],
            vec![
                vertex(0, false, false, &[true, true]),
                vertex(1, true, false, &[false, true]),
                vertex(2, false, true, &[true, false]),
            ],
            vec![
                step(0, 0, 1, true, &[true, false]),
                step(1, 1, 0, false, &[false, false]),
                step(2, 0, 2, false, &[false, true]),
                step(3, 2, 0, false, &[false, false]),
            ],
            &[UP, SERVE],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let property = not(Formula::And(vec![
            always(eventually(p())),
            always(eventually(q())),
        ]));
        let lasso = assert_check(
            &raw,
            &graph,
            &property,
            &[Fairness::Strong(UP), Fairness::Weak(SERVE)],
            false,
        )
        .unwrap();
        assert_eq!(
            lasso.cycle.into_iter().collect::<BTreeSet<_>>(),
            (0..4).map(edge_id).collect()
        );
        assert_check(&raw, &graph, &property, &[], false);
    }

    #[test]
    fn packed_label_rows_and_fairness_extend_past_one_word() {
        let mut raw = input(
            &[0],
            vec![vertex(1, false, false, &[]), vertex(0, false, false, &[])],
            vec![
                step(1, 1, 0, false, &[]),
                stutter(2, 0, 0),
                step(0, 0, 1, false, &[]),
            ],
            &[],
        );
        raw.state_atoms = (0..70).map(|i| StateAtomId(3 * i)).collect();
        raw.edge_atoms = (0..70).map(|i| EdgeAtomId(3 * i)).collect();
        raw.actions = (0..70).rev().map(|i| ActionId(5 * i)).collect();
        for vertex in &mut raw.states {
            vertex.atoms = (0..70).map(|i| i == 69 && vertex.id == state(1)).collect();
            vertex.enabled = vec![true; 70];
        }
        for edge in &mut raw.edges {
            edge.atoms = (0..70).map(|i| i == 69 && edge.id == edge_id(0)).collect();
            edge.taken = (0..70)
                .map(|i| match edge.kind {
                    EdgeKind::Step => (i % 2 == 0) == (edge.id == edge_id(0)),
                    EdgeKind::Stutter => false,
                })
                .collect();
        }
        let fairness: Vec<_> = raw
            .actions
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                if i % 2 == 0 {
                    Fairness::Weak(id)
                } else {
                    Fairness::Strong(id)
                }
            })
            .collect();
        let graph = Graph::new(raw.clone()).unwrap();
        let property = not(Formula::And(vec![
            always(eventually(Formula::State(raw.state_atoms[69]))),
            always(eventually(Formula::Edge(raw.edge_atoms[69]))),
        ]));
        let lasso = assert_check(&raw, &graph, &property, &fairness, false).unwrap();
        assert!(lasso.cycle.contains(&edge_id(0)) && lasso.cycle.contains(&edge_id(1)));
    }

    #[test]
    fn only_infinite_paths_from_supplied_initials_count() {
        let cases = [
            input(&[], vec![], vec![], &[]),
            input(
                &[],
                vec![vertex(0, false, false, &[])],
                vec![stutter(0, 0, 0)],
                &[],
            ),
            input(
                &[0],
                vec![vertex(0, false, false, &[]), vertex(1, false, false, &[])],
                vec![stutter(0, 1, 0)],
                &[],
            ),
            input(&[0], vec![vertex(0, false, false, &[])], vec![], &[]),
        ];
        for raw in &cases {
            let graph = Graph::new(raw.clone()).unwrap();
            assert_check(raw, &graph, &Formula::False, &[], true);
        }
        let raw = input(
            &[0, 1],
            vec![vertex(0, true, false, &[]), vertex(1, false, false, &[])],
            vec![stutter(0, 0, 0), stutter(1, 1, 0)],
            &[],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let lasso = assert_check(&raw, &graph, &p(), &[], false).unwrap();
        assert_eq!(lasso.initial, state(1));
    }

    #[test]
    fn validation_and_limits_cannot_return_a_holding_verdict() {
        let raw = input(
            &[0],
            vec![vertex(0, false, false, &[true])],
            vec![stutter(0, 0, 1)],
            &[UP],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let mut partial = raw.clone();
        partial.completeness = Completeness::Partial;
        assert_eq!(Graph::new(partial).unwrap_err(), Error::PartialGraph);
        let mut incomplete_labels = raw.clone();
        incomplete_labels.states[0].enabled.clear();
        assert_eq!(
            Graph::new(incomplete_labels).unwrap_err(),
            Error::LabelWidth {
                owner: Identifier::State(state(0)),
                label: Label::Enabled,
                expected: 1,
                actual: 0,
            }
        );
        let mut invalid = raw.clone();
        invalid.edges[0].to = state(5);
        assert_eq!(
            Graph::new(invalid).unwrap_err(),
            Error::Unknown(Identifier::State(state(5)))
        );
        let mut duplicate = raw;
        duplicate.edges.push(duplicate.edges[0].clone());
        assert_eq!(
            Graph::new(duplicate).unwrap_err(),
            Error::Duplicate(Identifier::Edge(edge_id(0)))
        );
        let empty = Graph::new(input(&[], vec![], vec![], &[])).unwrap();
        let unknown = Formula::Or(vec![Formula::True, Formula::Edge(EdgeAtomId(999))]);
        let unknown_atom = Error::Unknown(Identifier::EdgeAtom(EdgeAtomId(999)));
        assert_eq!(
            check(&empty, &unknown, &[], Limits::default()),
            Err(unknown_atom.clone())
        );
        assert_eq!(
            check(
                &empty,
                &Formula::True,
                &[Fairness::Weak(UP)],
                Limits::default()
            ),
            Err(Error::Unknown(Identifier::Action(UP)))
        );
        for limits in [
            Limits {
                max_formula_nodes: 0,
                ..Limits::default()
            },
            Limits {
                max_product_states: 0,
                ..Limits::default()
            },
            Limits {
                max_product_edges: 0,
                ..Limits::default()
            },
            Limits {
                max_work: 0,
                ..Limits::default()
            },
            Limits {
                max_witness_edges: 0,
                ..Limits::default()
            },
        ] {
            assert!(
                check(&graph, &Formula::False, &[], limits).is_err(),
                "{limits:?}"
            );
        }
        assert_invalid_lassos(&graph, &unknown, unknown_atom);
    }

    fn assert_invalid_lassos(graph: &Graph, unknown: &Formula, unknown_atom: Error) {
        let valid = Lasso {
            initial: state(0),
            prefix: vec![],
            loop_entry: state(0),
            cycle: vec![edge_id(0)],
        };
        assert_eq!(
            verify_lasso(graph, unknown, &[], &valid, Limits::default()),
            Err(unknown_atom)
        );
        for (invalid, error) in [
            (
                Lasso {
                    cycle: vec![],
                    ..valid.clone()
                },
                Error::InvalidLasso(LassoError::EmptyCycle),
            ),
            (
                Lasso {
                    cycle: vec![edge_id(3)],
                    ..valid.clone()
                },
                Error::Unknown(Identifier::Edge(edge_id(3))),
            ),
            (
                Lasso {
                    initial: state(4),
                    ..valid.clone()
                },
                Error::Unknown(Identifier::State(state(4))),
            ),
            (
                Lasso {
                    loop_entry: state(5),
                    ..valid
                },
                Error::Unknown(Identifier::State(state(5))),
            ),
        ] {
            assert_eq!(
                verify_lasso(graph, &p(), &[], &invalid, Limits::default()),
                Err(error)
            );
        }
    }

    #[test]
    fn graph_conversion_checks_label_width_and_work_before_stutter_shape() {
        let invalid = input(
            &[0],
            vec![
                vertex(0, false, false, &[false]),
                vertex(1, false, false, &[false]),
            ],
            vec![Edge {
                kind: EdgeKind::Stutter,
                ..step(7, 0, 1, false, &[true])
            }],
            &[UP],
        );
        let mut wrong_width = invalid.clone();
        wrong_width.edges[0].taken.clear();
        let id = edge_id(7);
        assert_eq!(
            Graph::new(wrong_width).err(),
            Some(Error::LabelWidth {
                owner: Identifier::Edge(id),
                label: Label::Taken,
                expected: 1,
                actual: 0,
            })
        );

        // Charge declarations, the initial, both state rows, the edge row and its
        // atom before charging the taken bit that precedes the stutter shape check.
        let limits = Limits {
            max_work: 18,
            ..Limits::default()
        };
        assert!(matches!(
            Graph::new_with_limits(invalid.clone(), limits),
            Err(Error::LimitExceeded(Resource::Work))
        ));
        assert!(matches!(
            Graph::new_with_limits(invalid, Limits { max_work: 19, ..limits }),
            Err(Error::InvalidStutter(edge)) if edge == id
        ));
    }

    #[test]
    fn memory_and_source_deadline_apply_to_conversion_checking_and_replay() {
        let n = 4096;
        let raw = input(
            &[0],
            (0..n).map(|i| vertex(i, true, false, &[])).collect(),
            (0..n)
                .map(|i| step(i, i, (i + 1) % n, false, &[]))
                .collect(),
            &[],
        );
        let graph = Graph::new(raw.clone()).unwrap();
        let property = leads_to(p(), q());
        let lasso = Lasso {
            initial: state(0),
            prefix: vec![],
            loop_entry: state(0),
            cycle: (0..n).map(edge_id).collect(),
        };
        for (limits, resource) in [
            (
                Limits {
                    max_allocated_bytes: 16 * 1024,
                    ..Limits::default()
                },
                Resource::Memory,
            ),
            (
                Limits {
                    deadline: Some(Instant::now()),
                    ..Limits::default()
                },
                Resource::Deadline,
            ),
            (
                Limits {
                    max_work: 0,
                    ..Limits::default()
                },
                Resource::Work,
            ),
        ] {
            assert!(matches!(
                Graph::new_with_limits(raw.clone(), limits),
                Err(Error::LimitExceeded(actual)) if actual == resource
            ));
            assert_eq!(
                check(&graph, &property, &[], limits),
                Err(Error::LimitExceeded(resource))
            );
            assert_eq!(
                verify_lasso(&graph, &property, &[], &lasso, limits),
                Err(Error::LimitExceeded(resource))
            );
        }
        assert!(
            verify_lasso(&graph, &property, &[], &lasso, Limits::default())
                .unwrap()
                .is_counterexample()
        );
    }

    #[test]
    fn deeply_nested_formulas_use_budgeted_heap_storage() {
        std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(|| {
                let graph = Graph::new(input(
                    &[0],
                    vec![vertex(0, false, false, &[])],
                    vec![stutter(0, 0, 0)],
                    &[],
                ))
                .unwrap();
                let mut formula = Formula::True;
                for _ in 0..16_384 {
                    formula = not(formula);
                }
                let capped = check(
                    &graph,
                    &formula,
                    &[],
                    Limits {
                        max_formula_nodes: 128,
                        ..Limits::default()
                    },
                );
                let full = check(&graph, &formula, &[], Limits::default());
                // The public AST belongs to the caller. Dismantle it iteratively
                // on this deliberately small stack.
                while let Formula::Not(child) = formula {
                    formula = *child;
                }
                assert_eq!(capped, Err(Error::LimitExceeded(Resource::FormulaNodes)));
                assert_eq!(full, Ok(Verdict::Holds));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    // Unique infinite behavior on each deterministic successor map. These cases
    // cover prefix-sensitive nested formulas, plus independently generated labels.
    #[test]
    fn all_three_state_deterministic_models_match_lasso_semantics() {
        let formulas = [
            Formula::True,
            Formula::False,
            always(Formula::And(vec![])),
            eventually(Formula::Or(vec![])),
            p(),
            hit(),
            always(eventually(hit())),
            eventually(always(p())),
            not(leads_to(hit(), q())),
            implies(eventually(always(p())), eventually(always(not(q())))),
            Formula::And(vec![
                eventually(always(not(hit()))),
                always(eventually(q())),
            ]),
            Formula::Or(vec![
                always(p()),
                not(eventually(always(implies(hit(), q())))),
                q(),
            ]),
            leads_to(
                Formula::Or(vec![p(), eventually(hit())]),
                Formula::And(vec![q(), eventually(p())]),
            ),
        ];
        for map in 0..27 {
            let next = [map % 3, (map / 3) % 3, map / 9];
            for labels in 0..512 {
                let bit = |index| (labels & (1 << index)) != 0;
                let states = (0..3).map(|i| vertex(i, bit(i), bit(i + 3), &[])).collect();
                let edges = (0..3)
                    .map(|i| step(i, i, next[i], bit(i + 6), &[]))
                    .collect();
                let raw = input(&[0], states, edges, &[]);
                let graph = Graph::new(raw.clone()).unwrap();
                let mut visited = [None; 3];
                let mut at = 0;
                let mut edges = Vec::new();
                let entry = loop {
                    if let Some(entry) = visited[at] {
                        break entry;
                    }
                    visited[at] = Some(edges.len());
                    edges.push(edge_id(at));
                    at = next[at];
                };
                let sole = Lasso {
                    initial: state(0),
                    loop_entry: state(at),
                    cycle: edges.split_off(entry),
                    prefix: edges,
                };
                let oracle = Oracle::new(&raw, &sole);
                for formula in &formulas {
                    let expected = oracle.at(formula, 0);
                    assert_check(&raw, &graph, formula, &[], expected);
                    assert_eq!(
                        verify_lasso(&graph, formula, &[], &sole, Limits::default())
                            .unwrap()
                            .property_holds,
                        expected
                    );
                }
            }
        }
    }

    // On two vertices a reachable recurring edge set can be covered by a closed
    // walk of length <= 2 * edge count: join successive required edges by a
    // shortest path, at most one connector each. These properties and fairness
    // depend only on the recurring edge set, and an entry needs at most one step.
    fn branching_lassos(raw: &GraphInput) -> Vec<Lasso> {
        fn walks(
            raw: &GraphInput,
            at: StateId,
            start: StateId,
            walk: &mut Vec<EdgeId>,
            lassos: &mut Vec<Lasso>,
            prefix: &[EdgeId],
        ) {
            if !walk.is_empty() && at == start {
                lassos.push(Lasso {
                    initial: state(0),
                    prefix: prefix.to_vec(),
                    loop_entry: start,
                    cycle: walk.clone(),
                });
            }
            if walk.len() < 2 * raw.edges.len() {
                for edge in raw.edges.iter().filter(|edge| edge.from == at) {
                    walk.push(edge.id);
                    walks(raw, edge.to, start, walk, lassos, prefix);
                    walk.pop();
                }
            }
        }
        let mut lassos = Vec::new();
        walks(raw, state(0), state(0), &mut Vec::new(), &mut lassos, &[]);
        for edge in raw
            .edges
            .iter()
            .filter(|edge| edge.from == state(0) && edge.to == state(1))
        {
            walks(
                raw,
                state(1),
                state(1),
                &mut Vec::new(),
                &mut lassos,
                &[edge.id],
            );
        }
        lassos
    }

    #[test]
    fn exhaustive_two_state_branching_models_match_recurring_walks() {
        let formulas = [
            Formula::False,
            always(eventually(p())),
            not(Formula::And(vec![
                always(eventually(p())),
                always(eventually(q())),
            ])),
            implies(eventually(always(p())), always(eventually(hit()))),
        ];
        let fair_cases = [
            vec![],
            vec![Fairness::Weak(UP)],
            vec![Fairness::Strong(UP)],
            vec![Fairness::Strong(UP), Fairness::Weak(SERVE)],
        ];
        for topology in 0..16 {
            for labels in 0..16 {
                let has = |bits, i| (bits & (1 << i)) != 0;
                let raw = input(
                    &[0],
                    vec![
                        vertex(0, true, false, &[has(labels, 0), has(labels, 1)]),
                        vertex(1, false, true, &[has(labels, 2), has(labels, 3)]),
                    ],
                    (0..4)
                        .filter(|&i| has(topology, i))
                        .map(|i| {
                            let from = i / 2;
                            let to = i % 2;
                            step(
                                i,
                                from,
                                to,
                                has(labels, i),
                                &[
                                    from != to && from == 0 && has(labels, 0),
                                    from != to && from == 1 && has(labels, 3),
                                ],
                            )
                        })
                        .collect(),
                    &[UP, SERVE],
                );
                let graph = Graph::new(raw.clone()).unwrap();
                let lassos = branching_lassos(&raw);
                let replays: Vec<_> = lassos.iter().map(|l| Oracle::new(&raw, l)).collect();
                for fairness in &fair_cases {
                    for formula in &formulas {
                        let passes = !replays
                            .iter()
                            .any(|l| l.fair(fairness) && !l.at(formula, 0));
                        assert_check(&raw, &graph, formula, fairness, passes);
                    }
                }
            }
        }
    }
}
