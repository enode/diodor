# AGENTS.md

## Public Open-Source Boundary

`diodor` is a **public, MIT-licensed open-source repository** (`enode/diodor`). Every commit, PR description, comment, test fixture, and issue is permanently public.

**Never commit or include in code, comments, fixtures, docs, commit messages, or PR descriptions:**

- Credentials, API keys, tokens, private keys, `.env` files, or secret names.
- Proprietary, customer, or internal-only specifications, data, or domain terminology.
- Private repository names, internal URLs, internal issue/ticket IDs, private commit SHAs, or internal team/channel names.
- Personal email addresses, local machine paths (`/home/...`, `/Users/...`), or hostnames.
- Internal AI-review transcripts, wave/round numbers, or local assistant config files (`.claude/`, `.codex/`, `.cursor/`, `.grok/`, `AGENTS.local.md`, `CLAUDE.local.md`).
- Third-party TLA+ specifications or code without verifying and attributing an MIT-compatible license in `THIRD_PARTY_LICENSES.md`.

If a bug or performance regression is discovered on a private specification, reduce it to a minimal, self-contained synthetic `.tla` / `.cfg` reproducer before bringing it into this repository.

## Engineering Standards

- **Safe Rust only:** `#![forbid(unsafe_code)]` is enforced across every workspace crate. Rust 2024 edition; toolchain pinned in `rust-toolchain.toml`.
- **Dependency hygiene:** Keep production dependencies minimal (checked by `scripts/quality/production-deps.mjs` and `cargo-deny` against `deny.toml`). Never relax `deny.toml` without explicit review.
- **Idiom ratchet & lints:** `scripts/quality/idiom-ratchet.mjs` forbids net increases in tracked debt, files over 800 non-test lines (for new files) or growth of files over 1,500 lines, and functions over 150 lines. See `docs/rust-quality.md`.
- **TLC parity first:** Every optimization or fast path must preserve exact TLC v1.8.0 semantics (verdict, error exit codes, distinct state count, and witness validity). Add parity tests whenever adding a fast path.
- **Tests before fixes:** Reproduce bugs with a failing unit, integration, or differential test first.

## Required Verification Gates

Run before opening or updating any PR:

```bash
bash scripts/quality.sh --core-only
cargo test --locked -p diodor --no-default-features
cargo run --locked -p diodor --no-default-features --example check_in_memory
DIODOR_VM=check cargo test --locked -p diodor --test fast_path_parity
DIODOR_TYPED=off cargo test --locked -p diodor --test fast_path_parity
```

When changing evaluator, VM, search, or CLI behavior, also build release and run the live differential suite against TLC v1.8.0 and bundled benchmarks:

```bash
cargo build --release --locked -p diodor
python3 scripts/tlc_1_8_differential.py --jar /path/to/tla2tools.jar --diodor ./target/release/diodor
make bench-quick
```

## Key References

- Architecture & crates: `docs/design.md`
- CLI flags & TLC compatibility: `docs/cli-and-compatibility.md`
- Quality rules & idiom ratchet: `docs/rust-quality.md`
- Contributor workflow & PR conventions: `CONTRIBUTING.md`
- Vulnerability disclosure: `SECURITY.md`
