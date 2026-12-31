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
- **Differential-Tested Against TLC v1.8.0:** Broad coverage for modules, instances, standard operators, config directives, action properties, and temporal liveness (`WF`/`SF`), differential-tested on every PR/push across 325 specs (261 hand-written + 64 seeded generated) against live TLC `v1.8.0`, plus 15 curated `tlaplus/Examples` specs nightly and at release (TLC `v1.7.4` is retained as the frozen oracle for `FP64` hashing with its text order, and for coordinator self-verification; unsupported flags such as `-simulate`, `-continue`, and `-coverage` are listed in [docs/cli-and-compatibility.md](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md)).
- **Verified & Safe Rust:** Coordinator protocols model-checked in TLA+ in CI, a checked-in bounded Kani proof on predecessor links (not run in CI), seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, and `#![forbid(unsafe_code)]` across all workspace crates (disable the default C `mimalloc` allocator with `--no-default-features --features cli`, or `default-features = false` as a library).

## Benchmarks

On these 24 specs, `diodor` in its default exact mode is faster than TLC on all 24, than `everystate` on 12, and than `tla-ts` on 12 of the 22 it accepts. `sTLA+`, which compiles each spec to machine code, is the fastest checker on 23 of the 24, and about 5 times as fast as `diodor` on average (geometric mean).

| Benchmark | Workers | Distinct states | `diodor` (exact) | `diodor` (`--fingerprint`) | `sTLA+ v1.13.0` | `everystate v0.4.14` | `tla-ts v0.0.35` | TLC `v1.8.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `queue` *(MIT, `tla-ts`)* | 1w | 44,044 | `0.045s` | `0.046s` | **`0.032s`** | `0.034s` | `0.207s` | `0.807s` |
| `philosophers` *(MIT, `tla-ts`)* | 1w | 128,889 | `0.063s` | `0.045s` | **`0.043s`** | `0.151s` | `0.257s` | `1.93s` |
| `commit` *(MIT, `tla-ts`)* | 1w | 282,251 | `0.151s` | `0.109s` | **`0.072s`** | `0.420s` | `0.370s` | `6.10s` |
| `MCDisruptor_SPMC` | 4w | 8,496 | `0.126s` | `0.124s` | **`0.069s`** | `0.262s` | `0.371s` | `1.57s` |
| `MCDisruptor_MPMC` | 4w | 112,929 | `0.434s` | `0.405s` | **`0.242s`** | `0.534s` | `0.968s` | `2.25s` |
| `ReadersWriters` *(temporal)* | 4w | 21,527 | `0.141s` | — | **`0.097s`** | `0.174s` | `0.439s` | `2.39s` |
| `SlidingPuzzles` *(goal trace)* | 4w | ~24,000 | `0.210s` | `0.186s` | **`0.086s`** | `0.418s` | `0.742s` | `1.59s` |
| `FastPaxos` *(`SYMMETRY`)* | 4w | 25,617 | `0.510s` | `0.460s` | **`0.188s`** | `0.856s` | `1.59s` | `14.91s` |
| `MCLamportMutex` | 4w | 724,274 | `0.576s` | `0.446s` | **`0.120s`** | `1.70s` | `1.99s` | `7.69s` |
| `TLCSailfish1` *(`INSTANCE` + DAG)* | 4w | 109,604 | `1.08s` | `1.01s` | **`0.396s`** | `10.49s` | `6.74s` | `18.80s` |
| `BufferedRandomAccessFile` *(multi-module + props)* | 4w | 3,316 | **`0.268s`** | — | `4.28s` | `12.39s` | `3.09s` | `22.51s` |
| `PaxosCommit` | 4w | 1,321,761 | `15.65s` | `11.51s` | **`0.501s`** | `8.61s` | `7.65s` | `46.71s` |
| `QuorumVotes` *(synthetic, `SYMMETRY`)* | 4w | 829,648 | `15.75s` | `12.62s` | **`1.34s`** | `18.08s` | `8.71s` | `60.96s` |
| `AllocatorImplementation` *(temporal)* | 4w | 17,701 | `3.53s` | — | **`0.179s`** | `2.31s` | `1.95s` | `4.98s` |
| `CoffeeCan1000Beans` *(temporal)* | 4w | 501,500 | `4.35s` | — | **`0.178s`** | `2.61s` | `3.74s` | `22.09s` |
| `GameOfLife` | 4w | 65,536 | `1.44s` | `1.46s` | **`0.036s`** | `0.502s` | `0.668s` | `5.54s` |
| `SlushSmall` | 4w | 274,678 | `1.70s` | `1.53s` | **`0.070s`** | `0.619s` | `1.28s` | `4.28s` |
| `LeastCircularSubstring` | 4w | 1,007,232 | `5.39s` | `5.34s` | **`0.558s`** | `0.571s` | `2.39s` | `87.97s` |
| `CheckpointCoordination` | 4w | 901,692 | `31.57s` | `30.10s` | **`2.58s`** | `25.13s` | `8.96s` | `86.31s` |
| `Percolator` | 4w | 773,718 | `5.26s` | `4.57s` | **`0.535s`** | `4.44s` | `3.37s` | `12.35s` |
| `RaftMerge` | 4w | 908,413 | `26.10s` | `25.18s` | **`1.17s`** | `6.46s` | `12.35s` | `27.45s` |
| `CCFSingleNodeReads` | 4w | 210,806 | `3.61s` | `3.47s` | **`1.01s`** | `3.62s` | rejected | `8.22s` |
| `LedgerChaining` | 4w | 375,963 | `1.01s` | `1.69s` | **`0.223s`** | `0.837s` | rejected | `5.47s` |
| `NeonProposerAcceptor` | 4w | 61,403 | `6.20s` | `5.73s` | **`0.866s`** | `4.07s` | `11.35s` | `9.40s` |

Measured on 2026-12-29 with `diodor` 0.2.1 on a GitHub-hosted `ubuntu-24.04` runner (4 vCPUs of an AMD EPYC 9V74), fastest of three runs each. Bold marks the fastest checker, leaving out `--fingerprint`. The other checkers are [`sTLA+`](https://github.com/vjeux/stlaplus), [`everystate`](https://github.com/mattzcarey/everystate), [`tla-ts`](https://github.com/aidenybai/tla-ts) on Node 26, and the TLC `v1.8.0` build of 2026-12-27 on Java 21 with `-XX:+UseParallelGC`. All of them report the same number of distinct states wherever the search is exhaustive.

Notes:
- `--fingerprint` is safety-only, so it is left out (`—`) on specs with temporal or action properties.
- `SlidingPuzzles` stops at an invariant violation, so its state count depends on worker scheduling. Every checker finds the violation (exit code `12`).
- `rejected` means the checker exits with a parse or semantic error (exit code `150`). `CCFSingleNodeReads` and `LedgerChaining` extend `CommunityModules`, and the benchmark script passes that library only to `diodor`, `sTLA+` and TLC.

Run the bundled specs with `make bench-quick`. For the full table, run `make fetch-benchmarks` and then:

```bash
python3 scripts/bench.py --reps 3 --tlc-jar /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar --everystate everystate --tla-ts tla --stla stla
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
