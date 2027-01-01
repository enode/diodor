//! The order in which TLC first sees each string, which decides how it sorts them.
//!
//! [`Release`] selects TLC v1.8.0's model checker, with or without the trace module
//! that it adds, or the fresh `FastTool` of TLC v1.7.4's first-step observer.
//!
//! Callers supply parsed CFG and the root's TLA+ source closure. This is a
//! startup ordering component. The evaluator owns allocation during execution.

mod checker;
mod context;
mod graph;
mod interner;
mod pinned;
mod semantic;
mod syntax;

pub use context::{SymbolKind, java_hash};

use diodor_config::{Config, ConstantValue, Directive, Literal};
use diodor_syntax::Span;
use diodor_values::{Fingerprint, FingerprintError, Native, TextOrder, Value, ValueError};
use std::{
    collections::{HashMap, HashSet},
    fmt,
};

use context::{Context, Symbol};
use graph::{Graph, Unit};
use interner::Interner;

/// Whose startup to reproduce.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Release {
    /// The `FastTool` of TLC v1.7.4.
    V1_7_4,
    /// The model checker of TLC v1.8.0, which adds a module of its own to the
    /// root module, for writing a trace.
    #[default]
    V1_8_0,
    /// The same with `-noGenerateSpecTE`, which leaves that module out.
    V1_8_0WithoutTrace,
}

impl Release {
    const fn trace_module(self) -> Option<&'static str> {
        match self {
            Self::V1_8_0 => Some(checker::TRACE_MODULE),
            Self::V1_7_4 | Self::V1_8_0WithoutTrace => None,
        }
    }

    fn module(self, name: &str) -> Option<&'static checker::Module> {
        checker::module(name).filter(|_| self != Self::V1_7_4)
    }
}

/// Startup stage that detected an ordering failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Project and standard module discovery.
    Dependencies,
    /// Module parsing or syntax-time interning.
    Syntax,
    /// Construction of a SANY symbol context.
    SemanticContext,
}

/// An ordering failure with the module and available source locations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    /// Startup stage that detected the failure.
    pub phase: Phase,
    /// Module in which the failure was detected.
    pub module: String,
    /// Primary source range, when one is available.
    pub span: Option<Span>,
    /// Secondary source range supplied by the parser, when available.
    pub related_span: Option<Box<Span>>,
    /// Explanation of the failure.
    pub message: String,
}

impl Diagnostic {
    fn new(phase: Phase, module: &str, span: Option<Span>, message: impl Into<String>) -> Self {
        Self {
            phase,
            module: module.into(),
            span,
            related_span: None,
            message: message.into(),
        }
    }

    fn from_syntax(module: &str, error: diodor_syntax::Diagnostic) -> Self {
        Self {
            related_span: error.related_span,
            ..Self::new(Phase::Syntax, module, Some(error.span), error.message)
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} in {}", self.phase, self.module)?;
        if let Some(span) = self.span {
            write!(f, ":{}:{}", span.start.line, span.start.column)?;
        }
        write!(f, " {}", self.message)?;
        if let Some(span) = &self.related_span {
            write!(
                f,
                " (related source at {}:{})",
                span.start.line, span.start.column
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for Diagnostic {}

/// Location and intern metadata for a native state variable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateSlot {
    /// Variable name in the completed root context.
    pub name: String,
    /// Zero-based native location.
    pub slot: usize,
    /// Positive intern token for the name.
    pub token: i32,
    /// Signed Java string hash of the name.
    pub hash: i32,
}

/// Registry and intern metadata for a model value encountered in CFG literals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelValue {
    /// Model value name.
    pub name: String,
    /// Zero-based model registry index used by native permutations.
    pub index: usize,
    /// Positive `UniqueString` token used by FP64.
    pub token: i32,
}

/// A symbol and its position in the completed root SANY context.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextEntry {
    /// Symbol name.
    pub name: String,
    /// Kind of symbol recorded in the context.
    pub kind: SymbolKind,
    /// Whether the symbol is local to its defining module.
    pub is_local: bool,
    /// Zero-based Java `Hashtable` bucket index.
    pub bucket: usize,
    /// Offset from the bucket head in Hashtable enumeration.
    pub chain: usize,
}

/// Allocations caused by the evaluator after the static loader prefix.
/// Submit events in their native execution order.
#[derive(Clone, Copy, Debug)]
pub enum RuntimeAllocation<'a> {
    /// An operation creates a `StringValue`, including in a constant definition.
    StringValue(&'a str),
    /// TLC config processing creates its first Action.
    FirstAction,
}

/// The intern table and root context reconstructed during a fresh TLC load.
#[derive(Debug)]
pub struct FreshOrder {
    interner: Interner,
    text_order: TextOrder,
    parser_discovery: Vec<String>,
    semantic_order: Vec<String>,
    model_values: Vec<ModelValue>,
    state_slots: Vec<StateSlot>,
    context_entries: Vec<ContextEntry>,
    context_capacity: usize,
    context_threshold: usize,
    release: Release,
}

impl FreshOrder {
    /// Computes ordering with the default embedded SANY configuration, pinned
    /// standard modules and a fresh, single-process `FastTool` intern table.
    ///
    /// Resolve the project root and its project dependencies by module name.
    /// Return `None` for pinned standard dependencies. The returned prefix ends
    /// after standard override registration.
    ///
    /// # Errors
    ///
    /// Returns a diagnostic for missing, shadowed, mismatched, or cyclic
    /// module dependencies, invalid or unsupported module syntax, or
    /// conflicting declarations and unresolved recursive definitions in the
    /// SANY context.
    ///
    /// # Panics
    ///
    /// Panics if an allocation exceeds the positive `i32` token range or if
    /// a state variable reaches the completed context without an intern token.
    pub fn compute<'a>(
        release: Release,
        config: &Config,
        root: &str,
        resolve: impl FnMut(&str) -> Option<&'a str>,
    ) -> Result<Self, Diagnostic> {
        let (mut interner, model_values) = cfg_order(config);
        let graph = Graph::load(release, root, resolve)?;
        intern_sources(&mut interner, &graph, release)?;
        let contexts = build_semantic_contexts(&mut interner, &graph)?;
        intern_standard_overrides(&mut interner, &graph, release);
        let context = &contexts[root];
        let state_slots: Vec<_> = context
            .slots()
            .enumerate()
            .map(|(slot, name)| StateSlot {
                slot,
                name: name.into(),
                token: interner.token(name).expect("declared variable was parsed"),
                hash: java_hash(name),
            })
            .collect();
        let context_entries = context
            .native_entries()
            .map(|(bucket, chain, symbol)| ContextEntry {
                name: symbol.name.clone(),
                kind: symbol.kind,
                is_local: symbol.local,
                bucket,
                chain,
            })
            .collect();
        let text_order = TextOrder::from_interned(interner.spellings().cloned());
        let context_capacity = context.capacity();
        let context_threshold = context.threshold();
        Ok(Self {
            interner,
            text_order,
            model_values,
            state_slots,
            context_entries,
            parser_discovery: graph.discovery,
            semantic_order: graph.semantic,
            context_capacity,
            context_threshold,
            release,
        })
    }

    /// Returns the positive token assigned to a spelling, or `None` if absent.
    #[must_use]
    pub fn token(&self, spelling: &str) -> Option<i32> {
        self.text_order.token(spelling)
    }

    /// Extends the startup prefix before the evaluator takes over allocation.
    /// Existing spellings reuse their tokens.
    ///
    /// # Panics
    ///
    /// Panics after runtime allocation starts or if the token range is exhausted.
    pub fn allocate(&mut self, allocation: RuntimeAllocation<'_>) -> i32 {
        let spelling = match allocation {
            RuntimeAllocation::StringValue(text) => text,
            RuntimeAllocation::FirstAction => "UnnamedAction",
        };
        self.text_order.intern(spelling);
        self.interner.intern(spelling)
    }

    /// Seal the loader's token prefix before evaluating startup definitions.
    ///
    /// # Panics
    ///
    /// Panics if runtime allocation has already started.
    pub fn start_runtime(&mut self) {
        self.text_order.start_runtime();
    }

    /// Allocate the first action's native name after startup definitions run.
    ///
    /// # Errors
    ///
    /// Returns an error if the caller cannot allocate the action's token.
    pub fn intern_first_action(&self) -> Result<(), ValueError> {
        self.native().runtime_string("UnnamedAction")?;
        if self.release != Release::V1_7_4 && self.semantic_order.iter().any(|name| name == "TLC") {
            for name in checker::names(checker::STATISTICS) {
                self.native().runtime_string(name)?;
            }
        }
        Ok(())
    }

    /// Names in startup allocation order. The first name has token 1.
    pub fn spellings(&self) -> impl ExactSizeIterator<Item = &str> {
        self.interner.spellings().map(AsRef::as_ref)
    }

    /// Returns modules in parser discovery order, starting with the root.
    #[must_use]
    pub fn parser_discovery(&self) -> &[String] {
        &self.parser_discovery
    }
    /// Returns modules in semantic processing order, with dependencies first.
    #[must_use]
    pub fn semantic_order(&self) -> &[String] {
        &self.semantic_order
    }
    /// Returns state variables in ascending native slot order.
    #[must_use]
    pub fn state_slots(&self) -> &[StateSlot] {
        &self.state_slots
    }
    /// Returns CFG model values in ascending registry index order.
    #[must_use]
    pub fn model_values(&self) -> &[ModelValue] {
        &self.model_values
    }
    /// Returns root context entries by ascending bucket index, head first
    /// within each bucket.
    #[must_use]
    pub fn context_entries(&self) -> &[ContextEntry] {
        &self.context_entries
    }
    /// Returns the specification's constants in the order in which TLC evaluates
    /// them.
    #[must_use]
    pub fn constants(&self) -> Vec<&str> {
        let own = checker::module(checker::TRACE_MODULE).map_or(&[][..], |module| module.symbols);
        let added = self.release.trace_module().map_or(&[][..], |_| own);
        let mut constants: Vec<_> = self
            .context_entries
            .iter()
            .filter(|entry| entry.kind == SymbolKind::Constant)
            .filter(|entry| added.iter().all(|(name, _)| *name != entry.name))
            .collect();
        // ModuleNode reverses the constant declarations returned by Hashtable.
        constants.sort_unstable_by_key(|entry| (entry.bucket, std::cmp::Reverse(entry.chain)));
        constants
            .into_iter()
            .map(|entry| entry.name.as_str())
            .collect()
    }
    /// Returns the bucket count of the completed root context.
    #[must_use]
    pub const fn context_capacity(&self) -> usize {
        self.context_capacity
    }
    /// Returns the entry count at which the next insertion grows the root table.
    #[must_use]
    pub const fn context_threshold(&self) -> usize {
        self.context_threshold
    }

    /// Supplies the observed text ordering to value operations and bounded `CHOOSE`.
    /// When an operation needs a text rank that has not been allocated, it can
    /// return [`diodor_values::ValueError::MissingTextOrder`].
    #[must_use]
    pub const fn native(&self) -> Native<'_> {
        Native::interned(&self.text_order)
    }

    /// Builds an FP64 observer sharing the evaluator's active token order.
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::InvalidPolynomialIndex`] for an unknown
    /// TLC polynomial index.
    pub fn fingerprint(&self, polynomial: usize) -> Result<Fingerprint, FingerprintError> {
        Fingerprint::with_text_order(polynomial, self.text_order.clone())
    }

    /// Builds an FP64 observer with the assigned intern tokens and state slots.
    ///
    /// # Errors
    ///
    /// Returns [`FingerprintError::InvalidPolynomialIndex`] for an unknown
    /// TLC polynomial index.
    ///
    /// # Panics
    ///
    /// Panics if an allocated spelling has no token in the internal table.
    pub fn state_fingerprint(
        &self,
        polynomial: usize,
    ) -> Result<StateFingerprint<'_>, FingerprintError> {
        Ok(StateFingerprint {
            observer: self.fingerprint(polynomial)?,
            slots: self
                .state_slots
                .iter()
                .map(|slot| slot.name.as_str())
                .collect(),
        })
    }
}

/// An FP64 observer bound to one native state layout.
#[derive(Debug)]
pub struct StateFingerprint<'a> {
    observer: Fingerprint,
    slots: Vec<&'a str>,
}

impl StateFingerprint<'_> {
    /// Folds the supplied state in native slot order. Supply one binding per
    /// computed state variable, in any order.
    ///
    /// # Errors
    ///
    /// Returns an error for mismatched binding counts, duplicate bindings, or
    /// a missing slot binding. Propagates errors from [`Fingerprint::extend_value`].
    pub fn fingerprint(&self, bindings: &[(&str, &Value)]) -> Result<u64, FingerprintError> {
        self.observer.fingerprint_state(&self.slots, bindings)
    }
}

/// Returns the CFG model registry in first-occurrence order without loading
/// modules. Assignment arguments precede the assigned literal, and set elements
/// are visited in source order. CFG strings retain their escapes and can
/// reserve tokens before a model value with the same spelling.
///
/// # Panics
///
/// Panics if an allocation exceeds the positive `i32` token range.
#[must_use]
pub fn config_model_values(config: &Config) -> Vec<ModelValue> {
    cfg_order(config).1
}

fn cfg_order(config: &Config) -> (Interner, Vec<ModelValue>) {
    let mut interner = Interner::default();
    let mut models = Vec::new();
    let mut seen = HashSet::new();
    for declaration in &config.directives {
        if let Directive::Constants(assignments) = &declaration.body {
            for assignment in assignments {
                for argument in &assignment.arguments {
                    cfg_literal(&argument.value, &mut interner, &mut models, &mut seen);
                }
                if let ConstantValue::Literal(value) = &assignment.value {
                    cfg_literal(&value.value, &mut interner, &mut models, &mut seen);
                }
            }
        }
    }
    (interner, models)
}

fn cfg_literal<'a>(
    literal: &'a Literal,
    interner: &mut Interner,
    models: &mut Vec<ModelValue>,
    seen: &mut HashSet<&'a str>,
) {
    match literal {
        Literal::String(value) => {
            interner.intern(value);
        }
        Literal::ModelValue(value) => {
            let token = interner.intern(value);
            if seen.insert(value) {
                models.push(ModelValue {
                    name: value.clone(),
                    index: models.len(),
                    token,
                });
            }
        }
        Literal::Set(values) => {
            for value in values {
                cfg_literal(&value.value, interner, models, seen);
            }
        }
        Literal::Integer(_) | Literal::Boolean(_) => {}
    }
}

/// Names in the order in which TLC reads the modules.
fn intern_sources(
    interner: &mut Interner,
    graph: &Graph<'_>,
    release: Release,
) -> Result<(), Diagnostic> {
    let current = release != Release::V1_7_4;
    if current {
        interner.add_table(checker::BOOTSTRAP);
    } else {
        interner.add(pinned::BOOTSTRAP);
    }
    interner.intern("@");
    for (index, name) in graph.discovery.iter().enumerate() {
        match &graph.units[name] {
            Unit::Standard(standard) => interner.add(standard.syntax),
            Unit::Checker(module) => interner.add_table(module.syntax),
            Unit::Local { source, module, .. } => {
                let classes = pinned::SYNTAX_CLASSES.iter().copied();
                let classes = classes
                    .filter(|name| !current || !checker::REMOVED_CLASSES.contains(name))
                    .filter(|_| index == 0);
                syntax::intern_module(interner, source, module, classes)?;
            }
        }
        if index == 0 {
            interner.intern("--unknown--");
        }
    }

    if current {
        interner.add_table(checker::GENERATOR_BOOTSTRAP);
    } else {
        interner.add(pinned::GENERATOR_BOOTSTRAP);
    }
    Ok(())
}

fn build_semantic_contexts<'a>(
    interner: &mut Interner,
    graph: &'a Graph<'_>,
) -> Result<HashMap<&'a str, Context>, Diagnostic> {
    let mut global = Context::new();
    for &name in pinned::BUILTINS {
        global.insert(Symbol {
            name: name.into(),
            kind: SymbolKind::Builtin,
            local: false,
        });
    }
    let mut contexts = HashMap::new();
    for name in &graph.semantic {
        let context =
            semantic::module_context(interner, name, &graph.units[name], &global, &contexts)?;
        contexts.insert(name.as_str(), context);
    }
    Ok(contexts)
}

fn intern_standard_overrides(interner: &mut Interner, graph: &Graph<'_>, release: Release) {
    let current = release != Release::V1_7_4;
    // Standard override registration in the pinned observer precedes
    // configured behavior selection. Existing source spellings deduplicate.
    for name in &graph.semantic {
        if let Unit::Checker(module) = &graph.units[name] {
            interner.add_table(module.overrides);
        }
        if matches!(&graph.units[name], Unit::Standard(_)) {
            match name.as_str() {
                "Sequences" if current => interner.add(checker::SEQUENCES_OVERRIDES),
                "TLC" if current => {}
                "Sequences" => interner.add(&["Cons", "SelectInSeq", "Insert"]),
                "TLC" => interner.add(&[
                    "level", "duration", "queue", "distinct", "diameter", "exit", "pause",
                ]),
                _ => {}
            }
        }
    }
}
