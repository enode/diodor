# Contributing to diodor

`diodor` is open-source under the [MIT License](LICENSE).

## What We Accept Right Now

- **Bug reports & TLC parity mismatches:** Please open a [GitHub Issue](https://github.com/enode/diodor/issues) with a minimal, self-contained `.tla` and `.cfg` reproducer.
- **Security vulnerabilities:** Report privately via [GitHub Security Advisories](https://github.com/enode/diodor/security/advisories/new) or `security@enode.com` (see [SECURITY.md](SECURITY.md)).
- **Pull requests:** We are **not accepting external pull requests at this time** — unsolicited PRs may be closed without review. You are welcome to fork and build on `diodor` under the MIT License.

## Building & Testing Locally

If you are reproducing a bug, auditing the checker, or working in a fork:

### Prerequisites

- **Rust toolchain:** Pinned in [rust-toolchain.toml](rust-toolchain.toml) (`1.100.1`, Rust 2024 edition, with `clippy` and `rustfmt`). `rustup` selects it automatically.
- **Node.js:** `22.13` or newer (CI runs Node `26` for the idiom ratchet and dependency DAG checks).
- **Python 3:** `3.10` or newer (for differential tests and public benchmarks).
- **Java (optional):** Required only if you run the live TLC `v1.8.0` differential suite (`make diff-1.8`).

### Quickstart

```bash
# Run the core quality gate (fmt, clippy, rustdoc, tests, idiom ratchet, crate DAG)
make check

# Run the seeded fast-path parity & Tier 2 VM parity suites
make parity

# Run the 3 bundled MIT-licensed benchmarks
make bench-quick
```

## Engineering Standards

Changes on `main` are gated by `bash scripts/quality.sh` (see [docs/rust-quality.md](docs/rust-quality.md) for the complete policy):

- **Safe Rust only:** `#![forbid(unsafe_code)]` is enforced workspace-wide.
- **Strict lints & docs:** `cargo clippy --locked --workspace --all-targets --all-features -- -D warnings` and `RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --all-features --no-deps` must pass cleanly.
- **Structural ratchet (`scripts/quality/idiom-ratchet.mjs`):**
  - New production files under `crates/*/src` must be `<= 800` non-test lines; existing files over `1,500` non-test lines may not grow.
  - Production functions over `70` lines are ratcheted (zero net increase workspace-wide); new functions must be `<= 150` lines and existing files' maximum function length may not increase.
  - Zero new lint suppressions (`#[allow(...)]` / `#[expect(...)]`) and zero new non-idiomatic patterns (`unwrap`, `expect`, `panic!`, `Result<_, String>`, etc.).
  - Thread-local and global caches (`thread_local!`, `OnceLock`, `LazyLock`) are budgeted and must not grow outside `worker_caches.rs`.
- **Workspace crate DAG (`scripts/quality/production-deps.mjs`):** Internal crate dependencies must respect the acyclic layering enforced in `WORKSPACE_DAG`, and no test-only crates may reach the shipped `diodor` binary.
- **Dependency policy (`deny.toml`):** Dependencies must be locked in `Cargo.lock` and use an allowed license (`MIT`, `Apache-2.0`, `Unicode-3.0`, or `Unlicense`).

## Code of Conduct

Participation in `diodor` issues and discussions is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
