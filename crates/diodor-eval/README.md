# TLA+ expression evaluator

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

`Evaluator::evaluate` returns a `diodor_values::Value` from a borrowed
`diodor_syntax::Expr`. `Evaluator::predicate` additionally requires a Boolean.
Build an `Environment` with constants, declared variables, operator closures
and visible standard modules. Give each call a `Context` with the current
state and, for a concrete action, its proposed next state.

Use `Environment::with_standard` to install public standard bindings.
`Integers` inherits `Naturals`, and the local standard instances inside
`TLC` do not export their operators. Register a resolved definition under its
identifier or symbolic name with `with_operator`. The evaluator resolves
overridable symbols before invoking standard arithmetic or sequence operations.
The module frontend supplies source-order and visibility checks and the
resolved binding keys for separate lexical modules.

`OperatorClosure` holds a parsed body, formal parameters and any captured
lexical bindings. A caller can pass an operator to `Evaluator::call`. AST calls
also accept named and symbolic operator arguments and LAMBDA. Value actuals
are evaluated on demand under the caller's scope and the appropriate prime
view. Predicate and concrete action evaluations cache unprimed actuals for
one scalar evaluation. Constructive Init and primed reads reevaluate them.

`Print` and `PrintT` append formatted effects in evaluation order.
`take_effects` drains the output after a result or error. Diagnostic replay is
a separate invocation. Use `Native::interned` with the model's TLC text ranks
to reproduce text ordering. `Native::utf16` selects lexical UTF-16 ordering.

## Pure expression coverage

| Class | Implemented | Remaining limits |
| --- | --- | --- |
| Scalars and controls | Checked i32 arithmetic, native equality and type errors, short-circuit logic, IF, and CASE with ordered guards, OTHER and a located no-match error. | Real division, decimals and parser-rejected forms. |
| Binders and sets | Bounded quantifiers and CHOOSE, independent domains, shared-domain names, tuple patterns, filter and map comprehensions and Cartesian products. CHOOSE over a concrete set uses Native normalized order. The original single-binder API remains available. | Unbounded and temporal binders, symbolic enumeration and the work limit on large materializations. Exact traversal and normalization of all derived-set combinations remain unverified. |
| Functions and records | Lazy function construction, DOMAIN, bracket and field application, finite records, and function and record sets. Membership can inspect dimensions and range constraints without generating the candidate set. Deferred functions in tuple and record fields stay lazy until used. | Returning a value to the caller forces a concrete representation. Symbolic first-class results and equality of different symbolic domains have limited coverage. |
| Scoped definitions and EXCEPT | LET definitions, RECURSIVE and local function definitions, higher-order operator calls, lexical `@`, ordered EXCEPT paths and overlap. | The module grammar rejects top-level custom infix heads with a located parse error. EXCEPT warnings for paths outside the domain and exact forcing and normalization across aliases remain unverified. |
| Action predicates | Prime, UNCHANGED, `[A]_v` and `<<A>>_v` evaluate on supplied state pairs. | ENABLED uses the constructive action solver against the current state. Temporal operators and angle lists with multiple predicates fail explicitly. |
| Standard modules | `Integers`, `Naturals`, `Sequences`, `FiniteSets`, `Bags`, `TLC` (`Print`, `PrintT`, `Assert`, `Permutations`, `SortSeq`, `TLCGet`, `TLCEval`, `:>` and `@@`), `Randomization`, and `SequencesExt` / `FiniteSetsExt` helpers. `Seq` supports membership. | Infinite `Seq` enumeration and unsupported TLC side-effecting helpers (`JavaTime`, `TLCSet`) fail explicitly. |

Tests compare 6 numeric and 9 evaluator cases from
[design controls](https://github.com/enode/diodor/blob/main/baseline/design-controls.json) and 15 from
[finite-value controls](https://github.com/enode/diodor/blob/main/baseline/finite-value-controls.json).
Of those 30 frozen cases, 28 compare evaluation values, effects or error
classes and 2 preserve SANY-invalid syntax rejection. The independent scalar
controls cover bracket argument order, visibility and override of arithmetic,
mixed priming of a lazy actual, and the earlier scalar operations. Fresh
parsed modules exercise compound behavior under a small work budget.

Run `RUSTC_WRAPPER= cargo test --locked --offline -p diodor-eval`.

Each EXCEPT update reads and replaces its path in the value left by the
previous update. An out-of-domain path skips the replacement. The evaluator
currently omits the corresponding TLC warning. The held-out cases cover
overlapping paths, binder order, finite filters, and Print effects.
[Held-out native cases](https://github.com/enode/diodor/blob/main/baseline/compound-expression-controls.json)

Bounded declaration lists advance the first dimension fastest. Cartesian
tuple sets advance the last factor fastest. Quantifiers and constructive
callbacks pull bindings within the evaluator's work allowance. Binding
traversal wraps when an interval ends at the largest signed integer.
Normalized CHOOSE traverses the finite interval in ascending order and can
stop at its first witness. An undecided traversal that exhausts its allowance
returns a work-limit error.

Explicit-set filters and small interval filters evaluate their predicates when
demanded. Larger and wrapping intervals retain lazy membership and binding
traversal. Cardinality stores the concrete result of a deferred filter for
later uses of that value. A nullary LET definition shares its unprimed value
within a scalar evaluation, and function indexing evaluates the selected
entry on each lookup. Constructive callbacks resume lazy domains against
the state pair in which the domain was evaluated.
