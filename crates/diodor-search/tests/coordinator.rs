//! Compare the production scheduler with the finite TLA+ coordinator reference.

#[cfg(test)]
mod tests {
    use std::{
        num::NonZeroUsize,
        sync::{
            Mutex,
            mpsc::{Receiver, Sender, channel},
        },
        thread::{self, ThreadId},
        time::Duration,
    };

    use diodor_search::{
        Counters, Generation, InitCallback, NextCallback, Observer, Options, Outcome,
        ProviderError, SearchOutcome, StateId, Transition, TransitionProvider, Violation, Workers,
        search,
    };
    use serde_json::{Value, json};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Event {
        parent: usize,
        index: usize,
        target: usize,
    }

    impl Event {
        fn observation(self, from: usize, target: usize) -> Value {
            assert_eq!((from, target), (self.parent, self.target));
            json!(["action", from, self.index, target])
        }
    }

    struct Gates {
        younger_sent_callback: Sender<()>,
        wait_for_younger: Mutex<Receiver<()>>,
        wait_for_commit: Mutex<Receiver<()>>,
        producers: Mutex<Vec<(usize, ThreadId)>>,
    }

    impl Gates {
        fn before_parent(&self, parent: usize) {
            if [1, 2].contains(&parent) {
                self.producers
                    .lock()
                    .unwrap()
                    .push((parent, thread::current().id()));
            }
            if parent == 1 {
                self.wait_for_younger
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .expect("younger parent must send a candidate while earlier parent waits");
            }
        }

        fn after_first_callback(&self, parent: usize) {
            match parent {
                2 => self.younger_sent_callback.send(()).unwrap(),
                1 => self
                    .wait_for_commit
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .expect("coordinator must commit the first callback before producer EOF"),
                _ => {}
            }
        }
    }

    struct Fixture<'a> {
        streams: Vec<Vec<usize>>,
        scenario: &'a str,
        gates: Option<&'a Gates>,
    }

    const WAIT: Duration = Duration::from_secs(5);

    impl TransitionProvider for Fixture<'_> {
        type State = usize;
        type Key = usize;
        type Action = Event;
        type Effect = Value;
        type Error = ();
        type Property = &'static str;

        fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<()>> {
            let _flow = emit(Generation::Candidate(0));
            Ok(())
        }

        fn next(
            &self,
            parent: &usize,
            emit: &mut NextCallback<'_, Self>,
        ) -> Result<(), ProviderError<()>> {
            if let Some(gates) = self.gates {
                gates.before_parent(*parent);
            }
            for (i, &target) in self.streams[*parent].iter().enumerate() {
                let action = Event {
                    parent: *parent,
                    index: i + 1,
                    target,
                };
                if emit(Generation::Effect(json!([
                    "produced",
                    parent,
                    i + 1,
                    target
                ])))
                .is_break()
                    || emit(Generation::Candidate(Transition { target, action })).is_break()
                {
                    break;
                }
                if let Some(gates) = self.gates.filter(|_| i == 0) {
                    gates.after_first_callback(*parent);
                }
            }
            Ok(())
        }

        fn state_constraint(
            &self,
            state: &usize,
            _: &mut dyn FnMut(Value),
        ) -> Result<bool, ProviderError<()>> {
            Ok(*state != 8)
        }

        fn visited_key(
            &self,
            state: &usize,
            _: &mut dyn FnMut(Value),
        ) -> Result<usize, ProviderError<()>> {
            Ok(*state)
        }

        fn invariant(
            &self,
            state: &usize,
            emit: &mut dyn FnMut(Value),
        ) -> Result<Option<&'static str>, ProviderError<()>> {
            emit(json!(["invariant", state]));
            let bad = match self.scenario {
                "ties" => [5, 6, 7].contains(state),
                "short" => [6, 7].contains(state),
                "rejected" => *state == 8,
                _ => false,
            };
            Ok(bad.then_some("BadTarget"))
        }

        fn action_property(
            &self,
            from: &usize,
            edge: &Transition<usize, Event>,
            emit: &mut dyn FnMut(Value),
        ) -> Result<Option<&'static str>, ProviderError<()>> {
            emit(edge.action.observation(*from, edge.target));
            Ok(
                (self.scenario == "duplicate" && *from == 2 && edge.target == 1)
                    .then_some("BadEdge"),
            )
        }
    }

    #[derive(Default)]
    struct Recording {
        raw: Vec<Value>,
        observations: Vec<Value>,
        calls: Vec<&'static str>,
        commit_notice: Option<Sender<()>>,
    }

    impl Observer<Fixture<'_>> for Recording {
        fn try_initial_started(&mut self) -> std::io::Result<()> {
            self.calls.push("initial_started");
            Ok(())
        }

        fn raw_initial(&mut self, state: &usize) {
            assert_eq!(self.calls, ["initial_started"]);
            self.observations.push(json!(["init", state]));
        }

        fn raw_successor(&mut self, from: StateId, edge: &Transition<usize, Event>) {
            let Event {
                parent,
                index,
                target,
            } = edge.action;
            if parent == 1
                && index == 1
                && let Some(notice) = self.commit_notice.take()
            {
                notice.send(()).unwrap();
            }
            self.raw.push(json!([from.index(), parent, index, target]));
            self.observations
                .push(json!(["raw", from.index(), parent, index, target]));
        }

        fn effect(&mut self, effect: Value) {
            self.observations.push(effect);
        }

        fn finish(&mut self) -> std::io::Result<()> {
            self.calls.push("finished");
            Ok(())
        }
    }

    fn load() -> Value {
        serde_json::from_str(include_str!("../../../verification/search/golden.json")).unwrap()
    }

    fn describe_outcome(outcome: &SearchOutcome<Fixture<'_>>) -> (&'static str, Value) {
        match outcome {
            Outcome::Success => ("success", Value::Null),
            Outcome::Violation {
                kind,
                witness: Some(witness),
            } => {
                let label = match kind {
                    Violation::Invariant("BadTarget") => "invariant",
                    Violation::ActionProperty("BadEdge") => "action",
                    other => panic!("unexpected violation: {other:?}"),
                };
                let steps: Vec<_> = witness
                    .steps
                    .iter()
                    .map(|step| {
                        let Event {
                            parent,
                            index,
                            target,
                        } = *step.action;
                        assert_eq!(*step.target, target);
                        json!([parent, index, target, step.target_id.map(StateId::index)])
                    })
                    .collect();
                (label, json!([witness.initial.as_ref(), steps]))
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
    }

    fn run(golden: &Value, scenario: &str, workers: usize, delayed: bool) {
        let (ready, wait_for_younger) = channel();
        let (commit_notice, wait_for_commit) = channel();
        let gates = Gates {
            younger_sent_callback: ready,
            wait_for_younger: Mutex::new(wait_for_younger),
            wait_for_commit: Mutex::new(wait_for_commit),
            producers: Mutex::default(),
        };
        let fixture = Fixture {
            streams: serde_json::from_value(golden["streams"].clone()).unwrap(),
            scenario,
            gates: delayed.then_some(&gates),
        };
        let mut observer = Recording {
            commit_notice: delayed.then_some(commit_notice),
            ..Recording::default()
        };
        let report = search(
            &fixture,
            Options {
                workers: Workers::Count(NonZeroUsize::new(workers).unwrap()),
                cli_deadlock_disabled: true,
                retain_edges: true,
                ..Options::default()
            },
            &mut observer,
        );
        assert_eq!(observer.calls, ["initial_started", "finished"]);
        assert!(report.error_trace.is_none());
        let (outcome, witness) = describe_outcome(&report.outcome);
        let Counters {
            generated,
            distinct,
            queued,
        } = report.counters.unwrap();
        let states: Vec<_> = report
            .graph
            .states
            .iter()
            .map(|node| {
                let pred = node.predecessor.as_ref().map(|p| {
                    let Event {
                        parent,
                        index,
                        target,
                    } = *p.action;
                    json!([p.from.index(), parent, index, target])
                });
                json!([node.state.as_ref(), node.depth, pred])
            })
            .collect();
        let edges: Vec<_> = report
            .graph
            .edges
            .unwrap()
            .iter()
            .map(|edge| {
                let Event {
                    parent,
                    index,
                    target,
                } = *edge.action;
                assert_eq!(*edge.target, target);
                json!([edge.from.index(), edge.to.index(), parent, index, target])
            })
            .collect();
        let seen = json!({
            "outcome":outcome,"exit":report.native_exit_code,"counters":[generated,distinct,queued],
            "depth":report.depth,"steps":witness,"states":states,"edges":edges,
            "raw":observer.raw,"observations":observer.observations
        });
        assert_eq!(
            seen, golden["cases"][scenario],
            "{scenario}/{workers} delayed={delayed}"
        );
        if delayed {
            assert!(observer.commit_notice.is_none());
            let producers = gates.producers.lock().unwrap();
            assert_eq!(producers.len(), 2);
            assert_ne!(producers[0].0, producers[1].0);
            assert_ne!(producers[0].1, producers[1].1);
        }
        println!(
            "{scenario} requested_workers={workers} delayed={delayed} exit={:?} counts={generated}/{distinct}/{queued} depth={:?} witness={witness}",
            report.native_exit_code, report.depth
        );
    }

    #[test]
    fn authentic_fixture_matches_reference_at_both_worker_requests() {
        let golden = load();
        for workers in [1, 8] {
            for scenario in ["clean", "ties", "short", "rejected", "duplicate"] {
                run(&golden, scenario, workers, false);
            }
        }
    }

    #[test]
    fn blocked_earlier_producer_and_later_buffer_preserve_first_violation() {
        // A one-CPU host exercises the scheduler’s serial fallback.
        let parallel = thread::available_parallelism().is_ok_and(|n| n.get() >= 2);
        run(&load(), "ties", 8, parallel);
    }
}
