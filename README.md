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
- **Differential-Tested Against TLC v1.8.0:** Broad coverage for modules, instances, standard operators, config directives, action properties, and temporal liveness (`WF`/`SF`), differential-tested on every PR/push across 123 specs (59 hand-written + 64 seeded generated) against live TLC `v1.8.0`, plus 15 curated `tlaplus/Examples` specs nightly and at release (TLC `v1.7.4` is retained as the frozen oracle for `FP64` hashing, text ordering, and coordinator self-verification; unsupported flags such as `-simulate`, `-continue`, and `-coverage` are listed in [docs/cli-and-compatibility.md](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md)).
- **Verified & Safe Rust:** Coordinator protocols model-checked in TLA+ in CI, a checked-in bounded Kani proof on predecessor links (not run in CI), seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, and `#![forbid(unsafe_code)]` across all workspace crates (disable the default C `mimalloc` allocator with `--no-default-features --features cli`, or `default-features = false` as a library).

## Benchmarks

On these 24 specs, `diodor` in its default exact mode is faster than TLC on all 24, than `everystate` on 11, and than `tla-ts` on 12 of the 22 it accepts. On `LeastCircularSubstring`, `CheckpointCoordination` and `RaftMerge`, one of the other two is more than three times as fast as `diodor`.

| Benchmark | Workers | Distinct states | `diodor` (exact) | `diodor` (`--fingerprint`) | `everystate v0.4.14` | `tla-ts v0.0.33` | TLC `v1.8.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `queue` *(MIT, `tla-ts`)* | 1w | 44,044 | `0.033s` | `0.033s` | **`0.024s`** | `0.146s` | `0.621s` |
| `philosophers` *(MIT, `tla-ts`)* | 1w | 128,889 | **`0.042s`** | `0.031s` | `0.097s` | `0.193s` | `1.48s` |
| `commit` *(MIT, `tla-ts`)* | 1w | 282,251 | **`0.095s`** | `0.070s` | `0.257s` | `0.271s` | `4.57s` |
| `MCDisruptor_SPMC` | 4w | 8,496 | **`0.085s`** | `0.084s` | `0.179s` | `0.269s` | `1.11s` |
| `MCDisruptor_MPMC` | 4w | 112,929 | **`0.271s`** | `0.247s` | `0.353s` | `0.775s` | `1.85s` |
| `ReadersWriters` *(temporal)* | 4w | 21,527 | **`0.108s`** | — | `0.127s` | `0.319s` | `1.84s` |
| `SlidingPuzzles` *(goal trace)* | 4w | ~24,000 | **`0.147s`** | `0.135s` | `0.289s` | `0.522s` | `1.17s` |
| `FastPaxos` *(`SYMMETRY`)* | 4w | 25,617 | **`0.341s`** | `0.304s` | `0.573s` | `1.11s` | `9.64s` |
| `MCLamportMutex` | 4w | 724,274 | **`0.304s`** | `0.240s` | `1.20s` | `1.40s` | `5.93s` |
| `TLCSailfish1` *(`INSTANCE` + DAG)* | 4w | 109,604 | **`0.758s`** | `0.704s` | `6.99s` | `4.88s` | `11.99s` |
| `BufferedRandomAccessFile` *(multi-module + props)* | 4w | 3,316 | **`0.199s`** | — | `7.98s` | `2.16s` | `14.92s` |
| `PaxosCommit` | 4w | 1,321,761 | `11.10s` | `8.03s` | `5.63s` | **`5.33s`** | `33.43s` |
| `QuorumVotes` *(synthetic, `SYMMETRY`)* | 4w | 829,648 | `10.46s` | `8.31s` | `12.40s` | **`6.20s`** | `41.84s` |
| `AllocatorImplementation` *(temporal)* | 4w | 17,701 | `2.37s` | — | `1.50s` | **`1.27s`** | `3.67s` |
| `CoffeeCan1000Beans` *(temporal)* | 4w | 501,500 | `3.09s` | — | **`1.74s`** | `2.90s` | `17.97s` |
| `GameOfLife` | 4w | 65,536 | `1.07s` | `1.08s` | **`0.354s`** | `0.521s` | `4.20s` |
| `SlushSmall` | 4w | 274,678 | `1.05s` | `0.950s` | **`0.426s`** | `0.922s` | `3.32s` |
| `LeastCircularSubstring` | 4w | 1,007,232 | `3.75s` | `3.82s` | **`0.389s`** | `1.71s` | `63.87s` |
| `CheckpointCoordination` | 4w | 901,692 | `21.09s` | `20.11s` | `16.98s` | **`5.93s`** | `58.32s` |
| `Percolator` | 4w | 773,718 | `3.36s` | `2.78s` | `3.13s` | **`2.46s`** | `9.21s` |
| `RaftMerge` | 4w | 908,413 | `17.52s` | `16.78s` | **`4.50s`** | `9.20s` | `20.06s` |
| `CCFSingleNodeReads` | 4w | 210,806 | `2.62s` | `2.51s` | **`2.51s`** | rejected | `5.69s` |
| `LedgerChaining` | 4w | 375,963 | `0.593s` | `1.08s` | **`0.567s`** | rejected | `4.35s` |
| `NeonProposerAcceptor` | 4w | 61,403 | `4.11s` | `3.84s` | **`2.88s`** | `7.76s` | `6.65s` |

Measured on 2026-12-28 on a GitHub-hosted `ubuntu-24.04` runner (4 vCPUs of an AMD EPYC 9V45), fastest of three runs each. Bold marks the fastest checker, leaving out `--fingerprint`. The checkers are [`everystate`](https://github.com/mattzcarey/everystate), [`tla-ts`](https://github.com/aidenybai/tla-ts) on Node 26, and the TLC `v1.8.0` build of 2026-12-27 on Java 21 with `-XX:+UseParallelGC`. All of them report the same number of distinct states wherever the search is exhaustive.

Notes:
- `--fingerprint` is safety-only, so it is left out (`—`) on specs with temporal or action properties.
- `SlidingPuzzles` stops at an invariant violation, so its state count depends on worker scheduling. Every checker finds the violation (exit code `12`).
- `rejected` means the checker exits with a parse or semantic error (exit code `150`). `CCFSingleNodeReads` and `LedgerChaining` extend `CommunityModules`, and the benchmark script passes that library only to `diodor` and TLC.

Run the bundled specs with `make bench-quick`. For the full table, run `make fetch-benchmarks` and then:

```bash
python3 scripts/bench.py --reps 3 --tlc-jar /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar --everystate everystate --tla-ts tla
```

See [benchmarks/public/README.md](https://github.com/enode/diodor/blob/main/benchmarks/public/README.md) for sources and licences.

## Documentation

- [CLI Reference & Compatibility](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md) — Detailed CLI flags, benign TLC options, zero-edit `java` shim, and TLC v1.8.0 compatibility matrix
- [Architecture & Design](https://github.com/enode/diodor/blob/main/docs/design.md) — System architecture, evaluator, search coordinators, and verification proofs
- [Rust Quality Standards](https://github.com/enode/diodor/blob/main/docs/rust-quality.md) — Strict idiom ratchet, lint policies, and CI quality gates
- [Contributing](https://github.com/enode/diodor/blob/main/CONTRIBUTING.md) — Issue guidelines, local development setup, and quality gates
- [Changelog](https://github.com/enode/diodor/blob/main/CHANGELOG.md) — Version release history and highlights
- [Security Policy](https://github.com/enode/diodor/blob/main/SECURITY.md) — Vulnerability reporting and security considerations

## License

[MIT](https://github.com/enode/diodor/blob/main/LICENSE). Independent open-source project; not affiliated with the TLA+ Foundation.
