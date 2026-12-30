# Fresh FastTool ordering

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

`FreshOrder::compute` takes a release, a parsed TLC configuration and resolves
the root and its project modules by name. `Release::V1_8_0` follows the model
checker of TLC v1.8.0, which `diodor` uses, and `Release::V1_7_4` the observer
that the FP64 controls come from. It reconstructs the fresh FastTool observer's
intern table through standard override registration, along with the completed
root SANY Context. It uses the default SANY configuration and five pinned
standard modules. The Rust library runs without Java, corpus files or baseline
JSON.

- `model_values` returns zero-based model registry indices and positive
  `UniqueString` tokens. Repeated model literals reuse the first index, even
  if a CFG string already reserved their token.
- `state_slots` gives the state layout in native location order.
- `native` supplies intern ranks to `Evaluator::new` and its bounded
  `CHOOSE` entry point. It preserves exact text independently of UTF-16 lexical
  order. TLA strings pass through SANY's raw, decoded quoted and unquoted
  phases. CFG strings retain their escapes.
- `fingerprint` builds the FP64 observer with explicit numeric tokens.
  `state_fingerprint` also captures the slot layout and can fold multiple
  states from arbitrary binding order.

The caller supplies `RuntimeAllocation` events at their native execution
positions. For example, constant definitions can create strings before config
processing creates its first Action. An observer created earlier keeps its
snapshot. Comparisons that require a missing text rank return a value error.
A compiler must still validate symbols, substitutions, and the configured
behavior before execution. The ordering API reports unsupported syntax and
unresolved dependencies with their phase and source location. The covered
source subset includes top-level named and unnamed INSTANCE declarations,
bracketed function definitions, expression-valued facts, and scoped
expressions. Nested modules, qualified selectors, and structured proofs are
outside the supported parser subset. The scope is the fresh first-step
FastTool observer. CLI, checkpoint recovery, and distributed TLC startup have
separate allocation paths.

## Pinned data

The release is [TLA+ tools v1.7.4](https://github.com/tlaplus/tlaplus/releases/tag/v1.7.4),
JAR SHA-256 `936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`.

`src/pinned.rs` records first-occurrence spellings from the embedded SANY
configuration, builtin registration, `SyntaxTreeConstants`, and
`Generator` initialization. The standard tables record parser spellings and
the semantic declarations of the JAR members under
`tla2sany/StandardModules/`. Each parser spelling table was collected by
observing intern requests for the corresponding official module and removing
repeats within that module. These are language tables, independent of any
checker input. The standard Context histories, class hashes, and source
digests are recorded in [tests/fixtures/loader-prelude.json](https://github.com/enode/diodor/blob/main/crates/diodor-order/tests/fixtures/loader-prelude.json).

| Standard source | SHA-256 |
| --- | --- |
| Naturals.tla | `73f2a68412039aa86f37ad08f0d0fef50fa8327d0ad8806f515548c75e9d9d84` |
| Integers.tla | `071da69e5eea383d361ef308ba12ecc931bf968fcea98175c3bca419bbd8cbf2` |
| Sequences.tla | `f613cffe14133769f0972b6f6e0139aaf0773004a51bac88ada382426e3eb7f4` |
| FiniteSets.tla | `d94cb545256539bf782fc1914842dfe8c19c1d3d4e48b8327dd0c47b74922e1e` |
| TLC.tla | `944ece590eec81ace059881c2a62064c06041efa81539a788cd40fa7d1da41ce` |

The model checker of TLC v1.8.0 (JAR SHA-256
`660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8`)
reads the same five modules. It also adds `_TLCTrace` as the last module that the
root extends, unless `-noGenerateSpecTE` is given, and with it `TLCExt`.
`src/checker.rs` records their names, the changed bootstrap tables and the names
that `TLCGet` accepts. They were collected by replacing the JAR's intern table
with one that logs each request.
[tests/fixtures/checker-order-controls.json](https://github.com/enode/diodor/blob/main/crates/diodor-order/tests/fixtures/checker-order-controls.json)
holds what TLC interned, up to its Java overrides, for nine sets of modules and
constants. The overrides follow in an order that differs from run to run.

The extra Sequences override registrations and TLC class initialization
spellings follow `SpecProcessor` and the official runtime modules as observed
on Temurin 25.0.5.1+2. The Context table uses that JVM's `Hashtable` default
capacity 11 and load factor 0.75, the UTF-16 Java String hash, and its
threshold, insertion and rehash traversals. The synthetic fixtures include
full bucket chains and intern allocations ([tests/fixtures/loader-order-controls.json](https://github.com/enode/diodor/blob/main/crates/diodor-order/tests/fixtures/loader-order-controls.json)).

## Verification

```sh
cargo test --locked -p diodor-order
```
