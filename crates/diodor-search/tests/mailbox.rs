//! Exercise ordering across a full production mailbox.

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        num::NonZeroUsize,
        ops::ControlFlow,
        sync::{
            Mutex,
            mpsc::{Receiver, Sender, channel},
        },
        thread::{self, ThreadId},
        time::Duration,
    };

    use diodor_search::{
        Counters, Generation, InitCallback, NextCallback, Observer, Options, Outcome,
        ProviderError, Report, StateId, Transition, TransitionProvider, Violation, Workers, search,
    };

    const CAPACITY: usize = 32;
    const LENGTH: usize = 40;
    const WAIT: Duration = Duration::from_secs(5);

    #[derive(Debug, Default)]
    struct Sends {
        accepted: Vec<usize>,
        rejected: Option<usize>,
        completed_stream: bool,
    }

    struct Mailboxes {
        parallel: bool,
        fail_first: bool,
        first_running: Sender<()>,
        await_first: Mutex<Receiver<()>>,
        younger_at_boundary: Sender<()>,
        await_boundary: Mutex<Receiver<()>>,
        threads: Mutex<[Option<ThreadId>; 2]>,
        younger: Mutex<Sends>,
    }

    impl Mailboxes {
        fn emit_initial(emit: &mut InitCallback<'_, Self>) {
            assert!(emit(Generation::Candidate(0)).is_continue());
            assert!(emit(Generation::Candidate(1)).is_continue());
        }

        fn emit_next(&self, state: usize, emit: &mut NextCallback<'_, Self>) {
            self.threads.lock().unwrap()[state] = Some(thread::current().id());
            if state == 0 {
                if self.parallel {
                    self.first_running.send(()).unwrap();
                    self.await_boundary
                    .lock()
                    .unwrap()
                    .recv_timeout(WAIT)
                    .expect(
                        "younger producer must fill all 32 slots before the earlier parent emits",
                    );
                    let log = self.younger.lock().unwrap();
                    assert_eq!(log.accepted, (1..=CAPACITY).collect::<Vec<_>>());
                    assert_eq!(log.rejected, None);
                    drop(log);
                }
                let target = if self.fail_first { 2 } else { 0 };
                let _flow = emit(Generation::Candidate(Transition { target, action: 0 }));
                return;
            }
            assert_eq!(state, 1);
            if self.parallel {
                self.await_first.lock().unwrap().recv_timeout(WAIT).unwrap();
            }
            for action in 1..=LENGTH {
                if self.parallel && action == CAPACITY + 1 {
                    self.younger_at_boundary.send(()).unwrap();
                }
                let event = Generation::Candidate(Transition { target: 1, action });
                let result = emit(event);
                let mut log = self.younger.lock().unwrap();
                match result {
                    ControlFlow::Continue(()) => log.accepted.push(action),
                    ControlFlow::Break(()) => {
                        log.rejected = Some(action);
                        return;
                    }
                }
            }
            self.younger.lock().unwrap().completed_stream = true;
        }
    }

    impl TransitionProvider for Mailboxes {
        type State = usize;
        type Key = usize;
        type Action = usize;
        type Effect = Infallible;
        type Error = Infallible;
        type Property = &'static str;

        fn init(&self, emit: &mut InitCallback<'_, Self>) -> Result<(), ProviderError<Infallible>> {
            Self::emit_initial(emit);
            Ok(())
        }

        fn next(
            &self,
            state: &usize,
            emit: &mut NextCallback<'_, Self>,
        ) -> Result<(), ProviderError<Infallible>> {
            self.emit_next(*state, emit);
            Ok(())
        }

        fn visited_key(
            &self,
            state: &usize,
            _: &mut dyn FnMut(Infallible),
        ) -> Result<usize, ProviderError<Infallible>> {
            Ok(*state)
        }

        fn invariant(
            &self,
            state: &usize,
            _: &mut dyn FnMut(Infallible),
        ) -> Result<Option<&'static str>, ProviderError<Infallible>> {
            Ok((*state == 2).then_some("NoBadState"))
        }
    }

    #[derive(Default)]
    struct Record {
        initial: Vec<usize>,
        next: Vec<(usize, usize, usize)>,
    }

    impl Observer<Mailboxes> for Record {
        fn raw_initial(&mut self, state: &usize) {
            self.initial.push(*state);
        }

        fn raw_successor(&mut self, parent: StateId, edge: &Transition<usize, usize>) {
            self.next.push((parent.index(), edge.action, edge.target));
        }
    }

    fn check(fail_first: bool) {
        let parallel = thread::available_parallelism().is_ok_and(|n| n.get() >= 2);
        let (first_running, await_first) = channel();
        let (younger_at_boundary, await_boundary) = channel();
        let provider = Mailboxes {
            parallel,
            fail_first,
            first_running,
            await_first: Mutex::new(await_first),
            younger_at_boundary,
            await_boundary: Mutex::new(await_boundary),
            threads: Mutex::default(),
            younger: Mutex::default(),
        };
        let mut observed = Record::default();
        let report = search(
            &provider,
            Options {
                workers: Workers::Count(NonZeroUsize::new(2).unwrap()),
                retain_edges: true,
                ..Options::default()
            },
            &mut observed,
        );
        let threads = provider.threads.into_inner().unwrap();
        assert!(threads[0].is_some());
        if parallel {
            assert!(threads[1].is_some());
            assert_ne!(threads[0], threads[1]);
        } else if !fail_first {
            assert_eq!(threads[0], threads[1]);
        }
        assert_eq!(observed.initial, [0, 1]);
        assert!(report.error_trace.is_none());
        let younger = provider.younger.into_inner().unwrap();
        let counters = report.counters.unwrap();
        let edges: Vec<_> = report
            .graph
            .edges
            .as_ref()
            .unwrap()
            .iter()
            .map(|e| (e.from.index(), *e.action, *e.target, e.to.index()))
            .collect();

        if fail_first {
            check_aborted(&report, &observed, &edges, &younger, parallel);
        } else {
            assert_eq!(younger.accepted, (1..=LENGTH).collect::<Vec<_>>());
            assert_eq!(younger.rejected, None);
            assert!(younger.completed_stream);
            assert_eq!(
                observed.next,
                std::iter::once((0, 0, 0))
                    .chain((1..=LENGTH).map(|i| (1, i, 1)))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                edges,
                observed
                    .next
                    .iter()
                    .map(|&(p, i, t)| (p, i, t, t))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                counters,
                Counters {
                    generated: 43,
                    distinct: 2,
                    queued: 0
                }
            );
            assert_eq!((report.native_exit_code, report.depth), (Some(0), Some(1)));
            assert_eq!(report.outcome, Outcome::Success);
        }
        println!(
            "failure={fail_first} cross_thread={parallel} younger_accepted={} younger_break={:?} committed={} generated={} distinct={} queued={} depth={:?} exit={:?}",
            younger.accepted.len(),
            younger.rejected,
            observed.next.len(),
            counters.generated,
            counters.distinct,
            counters.queued,
            report.depth,
            report.native_exit_code
        );
    }

    fn check_aborted(
        report: &Report<Mailboxes>,
        observed: &Record,
        edges: &[(usize, usize, usize, usize)],
        younger: &Sends,
        parallel: bool,
    ) {
        if parallel {
            assert_eq!(younger.accepted, (1..=CAPACITY).collect::<Vec<_>>());
            assert_eq!(younger.rejected, Some(CAPACITY + 1));
        } else {
            assert_eq!(younger.accepted, []);
            assert_eq!(younger.rejected, None);
        }
        assert!(!younger.completed_stream);
        assert_eq!(observed.next, [(0, 0, 2)]);
        assert_eq!(edges, [(0, 0, 2, 2)]);
        assert_eq!(
            report.counters.unwrap(),
            Counters {
                generated: 3,
                distinct: 3,
                queued: 1
            }
        );
        assert_eq!((report.native_exit_code, report.depth), (Some(12), Some(2)));
        let Outcome::Violation {
            kind: Violation::Invariant("NoBadState"),
            witness: Some(witness),
        } = &report.outcome
        else {
            panic!("expected invariant witness, got {:?}", report.outcome)
        };
        assert_eq!(*witness.initial, 0);
        assert_eq!(witness.steps.len(), 1);
        let step = &witness.steps[0];
        assert_eq!(
            (*step.action, *step.target, step.target_id.unwrap().index()),
            (0, 2, 2)
        );
    }

    #[test]
    fn drains_full_mailbox_and_commits_all_forty_callbacks() {
        check(false);
    }

    #[test]
    fn earlier_invariant_cancels_exactly_at_full_mailbox_boundary() {
        check(true);
    }
}
