//! Finite temporal checking over a caller-supplied, concrete admitted graph.
//!
//! Each position consists of the current state and its outgoing concrete edge.
//! The caller supplies legal stutters, all atom truth values and concrete
//! fairness facts. In particular, enabledness is evaluated before graph
//! admission constraints and independently of the choice of Next relation.
//!
//! Use [`Graph::new`] to validate and pack the supplied graph, [`check`] to
//! decide the whole instantiated property, and [`verify_lasso`] to attribute
//! property truth and fairness on a supplied concrete witness. This kernel
//! quantifies over infinite behaviors from the supplied initial vertices.
//! An empty initial set or a reachable dead end contributes no behavior.
//!
//! The tableau explores only reachable product states. With `t` distinct
//! normalized Until/Release nodes, each graph vertex has at most `2^t + 1`
//! product states, and local tableau branching can also be exponential in
//! formula size. The reachable product stores forward and reverse arcs and
//! one predecessor per vertex. SCC decomposition is linear in that product
//! per pruning level, with fairness scans per clause and Büchi membership
//! tests per Until. Each pruning level eliminates enabled vertices for at
//! least one further strong clause along that branch. Witness construction
//! uses at most one internal graph search per acceptance goal plus a closing
//! search. Lasso replay takes time linear in the lasso length times the
//! number of formula nodes and fairness clauses.

use std::{fmt, time::Instant};

use resource::Budget;

mod direct;
mod formula;
mod graph;
mod recurrence;
mod resource;
mod tableau;
mod verify;

pub use graph::Graph;
pub use verify::verify_lasso;

/// Caller-assigned identity of an exact concrete state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateId(pub u64);

/// Caller-assigned identity of a concrete edge, including each parallel edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeId(pub u64);

/// Caller-assigned identity of a state predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateAtomId(pub u64);

/// Caller-assigned identity of an edge predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EdgeAtomId(pub u64);

/// Caller-assigned identity of an action with enabledness and taking labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionId(pub u64);

/// Fully instantiated formula. Finite binders are expanded by the caller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Formula {
    /// True at every position.
    True,
    /// False at every position.
    False,
    /// Truth of the predicate on the current state.
    State(StateAtomId),
    /// Truth of the predicate on the current outgoing edge.
    Edge(EdgeAtomId),
    /// Negation at the current position.
    Not(Box<Self>),
    /// All operands hold at the current position. The empty conjunction is true.
    And(Vec<Self>),
    /// At least one operand holds at the current position. The empty disjunction is false.
    Or(Vec<Self>),
    /// Material implication at the current position.
    Implies(Box<Self>, Box<Self>),
    /// The operand holds at the current position and every future position.
    Always(Box<Self>),
    /// The operand holds at some position at or after the current one.
    Eventually(Box<Self>),
    /// Always, if the first operand holds, then eventually the second holds.
    LeadsTo(Box<Self>, Box<Self>),
}

/// Obligation on the enabledness and taking of an action along an infinite behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fairness {
    /// If the action is continuously enabled from some point on, it must be taken infinitely often.
    Weak(ActionId),
    /// If the action is enabled infinitely often, it must be taken infinitely often.
    Strong(ActionId),
}

/// Whether the caller finished discovering and labeling the admitted graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completeness {
    /// All admitted initial states, edges and valuations are known.
    Complete,
    /// Discovery or evaluation did not finish.
    Partial,
}

/// Concrete labeled multigraph supplied to graph construction.
#[derive(Clone, Debug)]
pub struct GraphInput {
    /// Whether discovery and labeling completed. Construction requires `Complete`.
    pub completeness: Completeness,
    /// Initial vertices. Repeated references to the same initial are folded together.
    pub initial: Vec<StateId>,
    /// State-predicate identities in label column order.
    pub state_atoms: Vec<StateAtomId>,
    /// Edge-predicate identities in label column order.
    pub edge_atoms: Vec<EdgeAtomId>,
    /// Action identities in enabledness and taking column order.
    pub actions: Vec<ActionId>,
    /// Concrete vertices with unique IDs.
    pub states: Vec<State>,
    /// Concrete edges with unique IDs. Parallel edges are retained separately.
    pub edges: Vec<Edge>,
}

/// Concrete vertex and its predicate and action enabledness labels.
#[derive(Clone, Debug)]
pub struct State {
    /// Exact concrete identity, before any frontend `VIEW` equivalence.
    pub id: StateId,
    /// One truth value per entry of `GraphInput::state_atoms`.
    pub atoms: Vec<bool>,
    /// One concrete enabledness value per entry of `GraphInput::actions`.
    pub enabled: Vec<bool>,
}

/// Origin of a concrete edge in the supplied graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EdgeKind {
    /// An admitted transition, which may have equal endpoints.
    Step,
    /// A caller-supplied stutter with identical endpoints and no action taken.
    Stutter,
}

/// Concrete labeled transition between graph vertices.
#[derive(Clone, Debug)]
pub struct Edge {
    /// Unique concrete edge identity.
    pub id: EdgeId,
    /// Source vertex.
    pub from: StateId,
    /// Target vertex.
    pub to: StateId,
    /// Whether the edge is a step or a stutter.
    pub kind: EdgeKind,
    /// One truth value per entry of `GraphInput::edge_atoms`.
    pub atoms: Vec<bool>,
    /// One concrete `<<A>>_v` taking value per entry of `GraphInput::actions`.
    /// All entries must be false on a concrete self-edge.
    pub taken: Vec<bool>,
}

/// Identity, endpoints and kind of an edge returned by graph lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EdgeInfo {
    /// Unique concrete edge identity.
    pub id: EdgeId,
    /// Source vertex.
    pub from: StateId,
    /// Target vertex.
    pub to: StateId,
    /// Whether the edge is a step or a stutter.
    pub kind: EdgeKind,
}

/// Per-call resource policy for graph conversion, checking and lasso replay.
///
/// The default limits live kernel allocations to 1 GiB per call. Callers with
/// a source-level timeout can pass the same absolute deadline to every phase.
/// Numeric count limits are opt-in and useful for deterministic small checks.
/// A failed reservation or exhausted limit returns an [Error] before a verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Byte budget for allocations made by this call, including returned data,
    /// temporary buffers and room for overlapping buffers during growth.
    /// Vector backing storage is charged by capacity. Hash table storage is
    /// estimated with room for buckets and metadata. Allocator overhead and
    /// storage already allocated by the caller (including the supplied graph
    /// or input) are outside this budget.
    pub max_allocated_bytes: usize,
    /// Absolute monotonic deadline, checked cooperatively throughout the call
    /// and before returning success.
    pub deadline: Option<Instant>,
    /// Number of nodes in the instantiated formula tree.
    pub max_formula_nodes: usize,
    /// Number of reachable state/residual pairs, including initial pairs.
    pub max_product_states: usize,
    /// Number of reachable labeled product transitions, including parallels.
    pub max_product_edges: usize,
    /// Charged operations for conversion, checking, replay, or witness
    /// construction, including intermediate tableau branches and SCC scans.
    pub max_work: usize,
    /// Total concrete edge count of the prefix and nonempty loop.
    pub max_witness_edges: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_allocated_bytes: 1 << 30,
            deadline: None,
            max_formula_nodes: usize::MAX,
            max_product_states: usize::MAX,
            max_product_edges: usize::MAX,
            max_work: usize::MAX,
            max_witness_edges: usize::MAX,
        }
    }
}

/// Budget dimension reported when an operation exceeds its limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resource {
    /// Live kernel allocation budget.
    Memory,
    /// Absolute time limit.
    Deadline,
    /// Instantiated formula size.
    FormulaNodes,
    /// Reachable state and tableau residual pairs.
    ProductStates,
    /// Reachable labeled product transitions.
    ProductEdges,
    /// Charged conversion, checking or replay operations.
    Work,
    /// Concrete edges in the prefix and cycle of a witness.
    WitnessEdges,
}

/// Failure to construct a graph, decide a property or replay a witness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The caller marked graph discovery or labeling incomplete.
    PartialGraph,
    /// A referenced state, edge, predicate or action was undeclared.
    Unknown(Identifier),
    /// An identifier was declared more than once in its namespace.
    Duplicate(Identifier),
    /// A label row differs in length from its declared columns.
    LabelWidth {
        /// State or edge whose label row failed validation.
        owner: Identifier,
        /// Kind of row that failed validation.
        label: Label,
        /// Number of declared columns.
        expected: usize,
        /// Number of supplied values.
        actual: usize,
    },
    /// An explicit stutter changes state or takes an action.
    InvalidStutter(EdgeId),
    /// A step with equal endpoints is marked as taking an action.
    TakingOnSelfEdge {
        /// Offending concrete edge.
        edge: EdgeId,
        /// Action marked as taken.
        action: ActionId,
    },
    /// An edge takes an action disabled at its source.
    TakingDisabledAction {
        /// Offending concrete edge.
        edge: EdgeId,
        /// Action marked as taken.
        action: ActionId,
    },
    /// The supplied walk does not define a lasso from an initial vertex.
    InvalidLasso(LassoError),
    /// Packed graph dimensions or offset counts overflowed.
    GraphSizeOverflow,
    /// The allocator rejected a fallible reservation.
    AllocationFailed,
    /// An internal witness path could not be reconstructed in the product.
    InconsistentProduct,
    /// An operation exceeded its resource limit.
    LimitExceeded(Resource),
}

/// Identifier with its graph namespace, used in validation errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Identifier {
    /// Concrete vertex.
    State(StateId),
    /// Concrete edge.
    Edge(EdgeId),
    /// State predicate.
    StateAtom(StateAtomId),
    /// Edge predicate.
    EdgeAtom(EdgeAtomId),
    /// Action referenced by enabledness, taking or fairness.
    Action(ActionId),
}

/// Kind of label row supplied for a state or edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    /// State or edge predicate truth values.
    Atoms,
    /// Action enabledness at a state.
    Enabled,
    /// Actions taken on an edge.
    Taken,
}

/// Structural error in a walk supplied for lasso replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LassoError {
    /// The start vertex exists but is outside the graph’s initial set.
    NonInitial(StateId),
    /// The loop has no edges to repeat.
    EmptyCycle,
    /// An edge does not start at the current vertex.
    DisconnectedEdge(EdgeId),
    /// The prefix ends at a vertex different from the declared loop entry.
    WrongLoopEntry,
    /// The last cycle edge does not return to the loop entry.
    OpenCycle,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// Concrete infinite behavior. The nonempty cycle is a closed walk starting
/// at `loop_entry` and repeats forever. The prefix can be empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lasso {
    /// Initial vertex where the behavior starts.
    pub initial: StateId,
    /// Edges traversed once before entering the cycle.
    pub prefix: Vec<EdgeId>,
    /// Vertex at the end of the prefix and at both ends of the cycle.
    pub loop_entry: StateId,
    /// Nonempty sequence of edges repeated indefinitely.
    pub cycle: Vec<EdgeId>,
}

/// Decision about the given property over fair infinite behaviors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// No fair counterexample is reachable from the supplied initials.
    Holds,
    /// A concrete fair infinite behavior violates the property.
    Violated(Lasso),
}

/// Separate attribution of property truth and fairness on a concrete lasso.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LassoEvaluation {
    /// Whether the property holds at the initial position of the walk.
    pub property_holds: bool,
    /// Fairness clauses violated on the cycle, in caller-supplied order.
    pub violated_fairness: Vec<Fairness>,
}

/// Check the whole property on all fair infinite behaviors from supplied
/// initials. [`Verdict::Holds`] is vacuous when there are no such behaviors.
///
/// # Errors
///
/// Returns an error for undeclared atoms or actions, exhausted limits, failed
/// allocation, or an inconsistent product during witness construction.
pub fn check(
    graph: &Graph,
    property: &Formula,
    fairness: &[Fairness],
    limits: Limits,
) -> Result<Verdict, Error> {
    let budget = Budget::new(limits)?;
    let terms = formula::resolve(property, graph, limits, &budget)?;
    let fairness = graph.resolve_fairness(fairness, &budget)?;
    if graph.initial.is_empty() {
        budget.check_deadline()?;
        return Ok(Verdict::Holds);
    }
    if fast_leads_to_not_self(graph, property, &fairness)? {
        budget.check_deadline()?;
        return Ok(Verdict::Holds);
    }
    if limits.max_product_states == usize::MAX
        && limits.max_product_edges == usize::MAX
        && let Some(verdict) = direct::try_check(graph, &terms, &fairness, limits, &budget)?
    {
        budget.check_deadline()?;
        return Ok(verdict);
    }
    let tableau = tableau::Tableau::new(&terms, &budget)?;
    drop(terms);
    let product = tableau.explore(graph, limits, &budget)?;
    let witness = recurrence::find(graph, &product, &fairness, limits, &budget)?;
    drop(product);
    budget.check_deadline()?;
    Ok(witness.map_or(Verdict::Holds, Verdict::Violated))
}

fn fast_leads_to_not_self(
    graph: &Graph,
    mut property: &Formula,
    fairness: &[graph::FairAction],
) -> Result<bool, Error> {
    if fairness.is_empty() {
        return Ok(false);
    }
    while let Formula::Implies(_, consequent) = property {
        property = consequent;
    }
    let Formula::LeadsTo(lhs, rhs) = property else {
        return Ok(false);
    };
    let Formula::State(p_id) = lhs.as_ref() else {
        return Ok(false);
    };
    let Formula::Not(inner) = rhs.as_ref() else {
        return Ok(false);
    };
    let Formula::State(q_id) = inner.as_ref() else {
        return Ok(false);
    };
    if p_id != q_id {
        return Ok(false);
    }
    let atom = graph.state_atom_index(*p_id)?;
    for clause in fairness {
        let always_enabled = (0..graph.states.len())
            .filter(|&state| graph.state_label(state, atom))
            .all(|state| graph.action_enabled(state, clause.action));
        if !always_enabled {
            continue;
        }
        let clears_on_take = graph
            .edges
            .iter()
            .enumerate()
            .filter(|&(idx, edge)| {
                graph.state_label(edge.from, atom) && graph.action_taken(idx, clause.action)
            })
            .all(|(_, edge)| !graph.state_label(edge.to, atom));
        if clears_on_take {
            return Ok(true);
        }
    }
    Ok(false)
}

impl LassoEvaluation {
    /// Whether the replayed lasso is fair and violates the property.
    #[must_use]
    pub const fn is_counterexample(&self) -> bool {
        !self.property_holds && self.violated_fairness.is_empty()
    }
}
