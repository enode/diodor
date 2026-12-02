# Changelog

All notable changes to `diodor` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and `diodor` adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-02

Initial open-source release of `diodor`.

### Highlights
- **Safe Rust TLA+ model checker & inspector (`#![forbid(unsafe_code)]`, Rust 2024, MSRV `1.100.0`):** Standalone CLI (`diodor check`, `diodor inspect`) and embeddable Rust library (`diodor`).
- **TLC v1.8.0 parity:** Supports modules, parameterized and named `INSTANCE` substitutions, standard modules (`Naturals`, `Integers`, `Reals`, `Sequences`, `FiniteSets`, `Bags`, `TLC`, `TLCExt`, `Randomization`), `SYMMETRY`, `VIEW`, `CONSTRAINT`, `ACTION_CONSTRAINT`, invariants, action properties, and temporal liveness (`WF`/`SF`), verified by a 50-case live differential suite against TLC `v1.8.0`.
- **Exact state identity & 128-bit fingerprint mode:** Canonical structural state identity by default (0% hash-collision risk) plus optional `--fingerprint` (`u128`) mode for lower memory usage and faster exploration on large safety specs.
- **High-performance execution engine:** Register-based Tier 2 bytecode VM, packed-row parallel BFS, lazy symbolic set unions, fused quorum record-cover evaluation, and incremental record-set / two-field indexes.
- **Zero-edit CI drop-in `java` shim:** Routes `tlc2.TLC` invocations to `diodor` via `scripts/drop-in/java` with optional `DIODOR_FALLBACK_TLC=1` fallback.
- **Verification & release integrity:** TLA+ models of coordinator protocols, bounded Kani proof on predecessor links, seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, `cargo-deny` auditing, SHA-256 release checksums, and `THIRD_PARTY_LICENSES.md` bundled in release tarballs.
