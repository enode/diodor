# diodor

A fast, explicit-state TLA+ model checker and module inspector written in safe Rust (`#![forbid(unsafe_code)]`, Rust 2024, MSRV `1.100.1`).
Built for **TLC v1.8.0** compatibility, exact state identity by default, and zero-edit CI drop-in replacement.

> Named after **Diodorus Cronus** (d. c. 284 BCE), whose *Master Argument* on necessity and time inspired Arthur Prior's tense logic — a forerunner of temporal logic and TLA+.

## Quickstart

Install from [crates.io](https://crates.io/crates/diodor):

```bash
cargo install --locked diodor
# Pure-Rust build without the default C `mimalloc` allocator (no C compiler needed):
cargo install --locked diodor --no-default-features --features cli
```

The default build links the `mimalloc` allocator and needs a C compiler. Release binaries (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`) are on [GitHub Releases](https://github.com/enode/diodor/releases). To build from source, run `cargo build --release --locked -p diodor`; the binary is `./target/release/diodor`, so use that path in place of `diodor` below.

Run model checking with an installed `diodor`:

```bash
# Model-check with exact state identity (default) or 128-bit fingerprints
diodor check -workers auto -config Model.cfg Model.tla
diodor check --fingerprint -workers auto -config Model.cfg Model.tla
```

Existing CI scripts can switch to `diodor` without editing `verify.sh` via the `java` shim, which intercepts `tlc2.TLC` invocations on `PATH` and forwards all other `java` calls to the real JVM:
`export PATH="/path/to/diodor/scripts/drop-in:$PATH"` (optional fallback on unsupported TLC flags: `export DIODOR_FALLBACK_TLC=1`).

Embed directly as a Rust library (`diodor = { version = "0.2", default-features = false }` in `Cargo.toml`):

```rust
use diodor::{CheckOptions, CheckStatus, Sources, StateIdentity, Workers, check};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let spec = "---- MODULE Counter ----\n\
        EXTENDS Naturals\n\
        VARIABLE x\n\
        Init == x = 0\n\
        Next == (x < 5 /\\ x' = x + 1) \\/ (x = 5 /\\ x' = 0)\n\
        TypeOK == x \\in 0..5\n\
        ====\n";
    let cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

    let sources = Sources::from_modules("Counter", [("Counter", spec)]);
    let options = CheckOptions::new()
        .workers(Workers::Auto)
        .state_identity(StateIdentity::Exact);
    let report = check(&sources, cfg, &options)?;
    assert!(matches!(report.status, CheckStatus::Satisfied));
    assert_eq!(report.distinct_states, 6);
    Ok(())
}
```

## Highlights

- **Exact State Identity:** Stores canonical state representations and verifies full structural equality by default, avoiding fingerprint collisions.
- **128-bit Fingerprint Mode:** Optional `--fingerprint` (`u128`) visited set for reduced memory usage and faster BFS exploration on large safety models.
- **Differential-Tested Against TLC v1.8.0:** Broad coverage for modules, instances, standard operators, config directives, action properties, and temporal liveness (`WF`/`SF`), differential-tested on every PR/push across 50 specs (18 hand-written + 32 seeded generated) against live TLC `v1.8.0`, plus 15 curated `tlaplus/Examples` specs nightly and at release (TLC `v1.7.4` is retained as the frozen oracle for `FP64` hashing, canonical ordering, and coordinator self-verification; unsupported flags such as `-simulate`, `-continue`, and `-coverage` are listed in [docs/cli-and-compatibility.md](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md)).
- **Verified & Safe Rust:** Coordinator protocols model-checked in TLA+ in CI, a checked-in bounded Kani proof on predecessor links (not run in CI), seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, and `#![forbid(unsafe_code)]` across all workspace crates (disable the default C `mimalloc` allocator with `--no-default-features --features cli`, or `default-features = false` as a library).

## Benchmarks

Reproduce the bundled specs with `make bench-quick`, or fetch `tlaplus/Examples` + TLC `v1.8.0` (`make fetch-benchmarks`) and compare with `python3 scripts/bench.py --tlc-jar /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar --everystate everystate` (see [benchmarks/public/README.md](https://github.com/enode/diodor/blob/main/benchmarks/public/README.md)). Measured as single runs on an idle 8-core Ryzen 7 5800H (Linux, Java 21 OpenJDK with `-XX:+UseParallelGC` for TLC, release build), comparing `diodor v0.1.0`, [`everystate v0.4.6`](https://github.com/mattzcarey/everystate), and TLC `v1.8.0` with exact distinct-state parity verified on every exhaustive benchmark (and matching invariant-violation exit `12` on `SlidingPuzzles`):

| Benchmark | Workers | Distinct states | `diodor` (exact) | `diodor` (`--fingerprint`) | `everystate v0.4.6` | TLC `v1.8.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `queue` *(MIT, `tla-ts`)* | 1w | 44,044 | `0.085s` | `0.084s` | `0.098s` | `1.20s` |
| `philosophers` *(MIT, `tla-ts`)* | 1w | 128,889 | `0.109s` | `0.080s` | `0.718s` | `3.22s` |
| `commit` *(MIT, `tla-ts`)* | 1w | 282,251 | `0.279s` | `0.204s` | `4.19s` | `9.84s` |
| `MCDisruptor_SPMC` | 4w | 8,496 | `0.155s` | `0.155s` | `0.499s` | `1.90s` |
| `MCDisruptor_MPMC` | 4w | 112,929 | `0.603s` | `0.567s` | `1.38s` | `2.93s` |
| `ReadersWriters` *(temporal)* | 4w | 21,527 | `0.215s` | — | `0.837s` | `2.87s` |
| `SlidingPuzzles` *(goal trace)* | 4w | ~24,000 | `0.219s` | `0.192s` | `0.642s` | `1.99s` |
| `BufferedRandomAccessFile` *(multi-module + props)* | 4w | 3,316 | `0.394s` | — | `19.89s` | `25.04s` |
| `FastPaxos` *(`SYMMETRY`)* | 4w | 25,617 | `0.753s` | `0.645s` | `7.13s` | `18.33s` |
| `MCLamportMutex` | 4w | 724,274 | `0.625s` | `0.592s` | `5.59s` | `11.75s` |
| `TLCSailfish1` *(`INSTANCE` + DAG)* | 4w | 109,604 | `1.87s` | `1.68s` | `20.92s` | `22.53s` |
| `PaxosCommit` | 4w | 1,321,761 | `20.49s` | `14.74s` | `26.00s` | `53.80s` |

Notes:
- `--fingerprint` is safety-only and omitted (`—`) on temporal/action-property specs (`ReadersWriters`, `BufferedRandomAccessFile`).
- `SlidingPuzzles` halts on a parallel invariant violation (`~24,000` distinct states depending on worker scheduling order); all three checkers find the goal trace with exit code `12`.
- `scripts/bench.py` also includes `RaftWithReconfigSingleServer` (`298,493` states); pass `--only ...` to skip it when comparing against TLC within the default 300s timeout.
- Peak RSS on `PaxosCommit` (`/usr/bin/time -f '%M'`, same session): `367 MiB` for `diodor --fingerprint` (`3.0×` less than `everystate v0.4.6` at `1,113 MiB` and `15.0×` less than TLC `v1.8.0` at `5,488 MiB`), and `685 MiB` for `diodor` exact mode.

## Documentation

- [CLI Reference & Compatibility](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md) — Detailed CLI flags, benign TLC options, zero-edit `java` shim, and TLC v1.8.0 compatibility matrix
- [Architecture & Design](https://github.com/enode/diodor/blob/main/docs/design.md) — System architecture, evaluator, search coordinators, and verification proofs
- [Rust Quality Standards](https://github.com/enode/diodor/blob/main/docs/rust-quality.md) — Strict idiom ratchet, lint policies, and CI quality gates
- [Contributing](https://github.com/enode/diodor/blob/main/CONTRIBUTING.md) — Issue guidelines, local development setup, and quality gates
- [Changelog](https://github.com/enode/diodor/blob/main/CHANGELOG.md) — Version release history and highlights
- [Security Policy](https://github.com/enode/diodor/blob/main/SECURITY.md) — Vulnerability reporting and security considerations

## License

[MIT](https://github.com/enode/diodor/blob/main/LICENSE). Independent open-source project; not affiliated with the TLA+ Foundation.
