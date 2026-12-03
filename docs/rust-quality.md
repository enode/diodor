# Rust quality gate

Run from the repository root on x86-64 Linux with Git, Bash, Python 3.10 or newer, Node.js 22.13 or newer, and rustup. The repository pins Rust `1.100.1` (Rust 2024 edition) with Clippy and rustfmt in [rust-toolchain.toml](../rust-toolchain.toml). The dependency audit requires access to GitHub and crates.io. The core checks also support AArch64 Linux through `bash scripts/quality.sh --core-only` (or `make check`).

```bash
bash scripts/quality.sh
# Compare the checked-out commit to a specific previous revision.
bash scripts/quality.sh --base HEAD^
# Run the full workspace quality gate via Make.
make check
```

The shell entry point runs every check and exits nonzero if any fail. Locally the ratchet compares committed `HEAD` to its merge base with `origin/main`, or to the exact commit passed with `--base`. The Cargo commands read the working tree. CI runs the core checks at the event checkout with full Git history. A main push uses the payload's previous main SHA. A pull request compares the PR head to its merge base with the event base SHA, while Cargo checks the event merge tree. Manual runs compare the event checkout to its first parent. Missing, invalid, shallow, or mismatched CI comparison evidence fails the ratchet.

## Checks

| Check | Scope and command |
| --- | --- |
| Formatting | `cargo fmt --all --check` plus formatting for the separate syntax adapter (`scripts/quality/idiom-syntax`). |
| Clippy | `cargo clippy --locked --workspace --all-targets --all-features --keep-going -- -D warnings`. |
| Rustdoc | `RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --all-features --no-deps --keep-going`. |
| Rust tests | `cargo test --locked --workspace --all-features`, including doctests. |
| Idiom & structural ratchet | `node scripts/quality/idiom-ratchet.mjs`, with Git revision selection as above. |
| Production dependencies & crate DAG | `node scripts/quality/production-deps.mjs` verifies that no test-only package reaches the shipped `diodor` binary through normal edges and that all internal workspace dependencies obey `WORKSPACE_DAG`. |
| Cargo dependency policy | `cargo-deny --manifest-path <manifest> --config deny.toml --locked --workspace --all-features check --show-stats` checks advisories, licenses, bans, and sources for `Cargo.toml` and `scripts/quality/idiom-syntax/Cargo.toml`. |
| Quality tests | `node --test --experimental-test-isolation=none scripts/quality/*.test.mjs`. Fixtures exercise compiler diagnostics, dependency edges, crate DAG rules, structural caps, ratchet semantics, and Git event metadata. |

## Policy details

### Lint & documentation policy

All workspace crates inherit the lint policy in [Cargo.toml](../Cargo.toml), including `unsafe_code = "forbid"`, `missing_docs = "warn"`, `missing_debug_implementations = "warn"`, `clippy::pedantic`, selected `nursery` lints, and strict panic/idiom restriction lints. Rustdoc enables `all`. [clippy.toml](../clippy.toml) carries five test-only exceptions for `dbg!`, `expect`, `panic`, printing, and `unwrap`. Public items require a short contract and any relevant `# Errors` or `# Panics` sections.

### Idiom ratchet & structural constraints

`scripts/quality/idiom-ratchet.mjs` (backed by `scripts/quality/idiom-structure.mjs` and the `syn`-based `idiom-syntax` parser) scans production Rust under `crates/*/src` (excluding `#[cfg(test)]` modules and test files) and enforces both workspace-wide ratchets and per-file structural caps:

- **Ratcheted non-idiomatic patterns (0 net increase):**
  - `Result<…, String>`
  - Primitive numeric `as` casts
  - **Full lint-suppression lock:** every lint name in `#[allow(...)]` and `#[expect(...)]` attributes
  - `*_ms: f64`, `f64::NAN` and `.is_nan()`
  - `.expect()`, `.unwrap()`, and `panic!`
  - `serde_json::Value`
  - **Global/TLS cache budget (`strayGlobals`):** `thread_local!`, `OnceLock`, and `LazyLock` outside `worker_caches.rs`
  - Functions longer than 70 lines (`longFunctions`)
  - Bare `loop` expressions without an adjacent `// bound: …` comment immediately above the loop or on its header (`bareLoops`)
- **Per-file & per-function structural caps:**
  - **New production files:** maximum **800 non-test lines** (`MAX_NEW_FILE_LINES`).
  - **Existing production files:** files at or below **1,500 non-test lines** (`MAX_EXISTING_FILE_LINES`) may not cross 1,500 lines; existing mega-files above 1,500 non-test lines may **not grow** (net `<= 0` non-test lines).
  - **New production functions:** hard cap of **150 lines** (`MAX_NEW_FN_LINES`).
  - **Existing file max function length:** if a file already has a function longer than 70 lines, its maximum function length may not increase.

The ratchet reports crate-level deltas and allows refactoring moves that preserve workspace totals while respecting all per-file caps.

### Workspace crate dependency DAG & production dependencies

`scripts/quality/production-deps.mjs` enforces two invariants:

1. **No test-only crates in production:** `cargo metadata --locked --no-deps --format-version=1` identifies dev-only packages and fixed test tools (`arbitrary`, `criterion`, `libfuzzer-sys`, `proptest`). `cargo tree --locked -p diodor --target x86_64-unknown-linux-gnu --edges normal` verifies none of them reach the shipped `diodor` package.
2. **Acyclic crate layering (`WORKSPACE_DAG`):** Every workspace crate must be registered in `WORKSPACE_DAG` and may only depend on its declared lower layers:
   - Leaf crates (`none`): `diodor-config`, `diodor-syntax`, `diodor-values`, `diodor-temporal`, `diodor-search`
   - `diodor-eval` -> `diodor-syntax`, `diodor-values`
   - `diodor-order` -> `diodor-config`, `diodor-syntax`, `diodor-values`
   - `diodor-model` -> `diodor-config`, `diodor-eval`, `diodor-syntax`, `diodor-temporal`, `diodor-values`
   - `diodor` -> workspace facade and CLI binary

### Dependency audit (`cargo-deny`)

[cargo-deny 0.20.2](https://github.com/EmbarkStudios/cargo-deny/releases/tag/0.20.2) is pinned with verified release-asset digests for x86-64 and AArch64 Linux. Each audit fetches fresh registry and advisory data in a temporary Cargo home. The license allowlist is `MIT`, `Apache-2.0`, `Unicode-3.0`, and `Unlicense`. Yanked crates, direct unmaintained workspace dependencies, vulnerabilities, wildcard dependencies, and unknown sources fail. Multiple versions produce a warning.

The syntax adapter (`scripts/quality/idiom-syntax`) has its own Cargo workspace and lockfile. Its gates are a locked build, formatting, and a full dependency audit.
