use super::first_predecessor;
use crate::StateId;

#[kani::proof]
#[kani::unwind(3)]
fn first_predecessor_matches_bounded_paths() {
    let start_to_middle: bool = kani::any();
    let start_to_goal: bool = kani::any();
    let middle_to_goal: bool = kani::any();
    let middle_to_start: bool = kani::any();
    let start = StateId(0);
    let middle = StateId(1);

    // Supply first-visit decisions for callbacks in BFS order. Retain only the
    // metadata that the production helper would hand to the node insertion.
    let mut depths = [1, 0];
    if start_to_middle {
        let (from, depth) = first_predecessor(true, start, |id| depths[id.index()])
            .expect("a first visit supplies middle-node metadata");
        assert_eq!((from, depth), (start, 2), "middle records its first visit");
        depths[middle.index()] = depth;
    }
    let mut goal = None;
    if start_to_goal {
        goal = first_predecessor(true, start, |id| depths[id.index()]);
    }
    if start_to_middle {
        if middle_to_goal {
            let decision = first_predecessor(!start_to_goal, middle, |id| depths[id.index()]);
            goal = decision.or(goal);
        }
        if middle_to_start {
            let decision = first_predecessor(false, middle, |id| depths[id.index()]);
            assert!(decision.is_none(), "return to Init emits no predecessor");
        }
    }

    // The only simple paths to the goal are the direct edge and the two-edge
    // path through the middle. The checker's node depths are one-based.
    let expected = if start_to_goal {
        Some((start, 2))
    } else if start_to_middle && middle_to_goal {
        Some((middle, 3))
    } else {
        None
    };
    assert_eq!(goal, expected, "goal records the shortest discovery");

    kani::cover!(goal == Some((middle, 3)), "first discovery at distance two");
    kani::cover!(
        goal == Some((start, 2)) && start_to_middle && middle_to_goal,
        "first predecessor survives a competing callback"
    );
    kani::cover!(
        goal.is_none() && start_to_middle && middle_to_start,
        "reachable cycle with an unreachable goal"
    );
}
