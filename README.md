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

Embed directly as a Rust library (`diodor = { version = "0.3", default-features = false }` in `Cargo.toml`):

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
- **Differential-Tested Against TLC v1.8.0:** Broad coverage for modules, instances, standard operators, config directives, action properties, and temporal liveness (`WF`/`SF`), differential-tested on every PR/push across 347 specs (283 hand-written + 64 seeded generated) against live TLC `v1.8.0`, plus 15 curated `tlaplus/Examples` specs nightly and at release (TLC `v1.7.4` is retained as the frozen oracle for `FP64` hashing with its text order, and for coordinator self-verification; unsupported flags such as `-simulate`, `-continue`, and `-coverage` are listed in [docs/cli-and-compatibility.md](https://github.com/enode/diodor/blob/main/docs/cli-and-compatibility.md)).
- **Verified & Safe Rust:** Coordinator protocols model-checked in TLA+ in CI, a checked-in bounded Kani proof on predecessor links (not run in CI), seeded fast-path parity (`1w`/`4w`/`fp128` vs reference), grammar-aware differential fuzzing, and `#![forbid(unsafe_code)]` across all workspace crates (disable the default C `mimalloc` allocator with `--no-default-features --features cli`, or `default-features = false` as a library).

## Benchmarks

On these 24 specs, `diodor` in its default exact mode is faster than TLC on all of them, than `everystate` on 15, and than `tla-ts` on 18 of the 22 it accepts. `sTLA+`, which compiles each spec to machine code, is the fastest checker on 22 of the 24, and about 4.5 times as fast as `diodor` on average (geometric mean).

| Benchmark | Workers | Distinct states | `diodor v0.3.1` (exact) | `diodor v0.3.1` (`--fingerprint`) | `sTLA+ v1.60.0` | `everystate v0.4.14` | `tla-ts v0.0.37` | TLC `v1.8.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `queue` *(MIT, `tla-ts`)* | 1w | 44,044 | `0.044s` | `0.046s` | **`0.020s`** | `0.044s` | `0.252s` | `1.04s` |
| `philosophers` *(MIT, `tla-ts`)* | 1w | 128,889 | `0.055s` | `0.055s` | **`0.036s`** | `0.179s` | `0.321s` | `2.37s` |
| `commit` *(MIT, `tla-ts`)* | 1w | 282,251 | `0.074s` | `0.074s` | **`0.052s`** | `0.500s` | `0.469s` | `7.21s` |
| `MCDisruptor_SPMC` | 4w | 8,496 | `0.143s` | `0.142s` | **`0.060s`** | `0.321s` | `0.478s` | `1.98s` |
| `MCDisruptor_MPMC` | 4w | 112,929 | `0.559s` | `0.519s` | **`0.112s`** | `0.698s` | `1.26s` | `2.94s` |
| `ReadersWriters` *(temporal)* | 4w | 21,527 | `0.147s` | — | **`0.106s`** | `0.215s` | `0.556s` | `2.78s` |
| `SlidingPuzzles` *(goal trace)* | 4w | ~24,000 | `0.354s` | `0.326s` | **`0.087s`** | `0.528s` | `0.945s` | `2.11s` |
| `FastPaxos` *(`SYMMETRY`)* | 4w | 25,617 | `0.670s` | `0.610s` | **`0.172s`** | `1.07s` | `2.06s` | `19.11s` |
| `MCLamportMutex` | 4w | 724,274 | `0.565s` | `0.466s` | **`0.108s`** | `2.16s` | `2.62s` | `9.53s` |
| `TLCSailfish1` *(`INSTANCE` + DAG)* | 4w | 109,604 | `1.43s` | `1.30s` | **`0.450s`** | `13.98s` | `8.69s` | `23.82s` |
| `BufferedRandomAccessFile` *(multi-module + props)* | 4w | 3,316 | **`0.383s`** | — | `0.623s` | `15.11s` | `4.12s` | `28.11s` |
| `PaxosCommit` | 4w | 1,321,761 | `0.874s` | `0.868s` | **`0.283s`** | `10.08s` | `10.28s` | `56.84s` |
| `QuorumVotes` *(synthetic, `SYMMETRY`)* | 4w | 829,648 | **`0.645s`** | `0.647s` | `1.08s` | `22.19s` | `11.87s` | `75.72s` |
| `AllocatorImplementation` *(temporal)* | 4w | 17,701 | `3.62s` | — | **`0.196s`** | `2.93s` | `2.70s` | `6.45s` |
| `CoffeeCan1000Beans` *(temporal)* | 4w | 501,500 | `4.07s` | — | **`0.141s`** | `3.04s` | `4.55s` | `23.99s` |
| `GameOfLife` | 4w | 65,536 | `0.080s` | `0.079s` | **`0.032s`** | `0.614s` | `0.911s` | `7.06s` |
| `SlushSmall` | 4w | 274,678 | `0.146s` | `0.146s` | **`0.066s`** | `0.808s` | `1.67s` | `5.57s` |
| `LeastCircularSubstring` | 4w | 1,007,232 | `2.93s` | `2.57s` | **`0.647s`** | `0.706s` | `3.04s` | `112.89s` |
| `CheckpointCoordination` | 4w | 901,692 | `39.18s` | `35.91s` | **`1.60s`** | `32.46s` | `12.96s` | `113.02s` |
| `Percolator` | 4w | 773,718 | `6.68s` | `5.72s` | **`0.332s`** | `6.25s` | `4.62s` | `15.95s` |
| `RaftMerge` | 4w | 908,413 | `33.86s` | `32.57s` | **`0.749s`** | `8.83s` | `15.30s` | `34.90s` |
| `CCFSingleNodeReads` | 4w | 210,806 | `4.19s` | `4.08s` | **`1.01s`** | `4.54s` | rejected | `10.85s` |
| `LedgerChaining` | 4w | 375,963 | `1.37s` | `2.25s` | **`0.120s`** | `1.03s` | rejected | `6.82s` |
| `NeonProposerAcceptor` | 4w | 61,403 | `7.72s` | `7.14s` | **`0.506s`** | `5.26s` | `16.59s` | `12.22s` |

Measured on 2027-01-02 with a release build of `diodor` 0.3.1 on a GitHub-hosted `ubuntu-24.04` runner (4 vCPUs of an AMD EPYC 7763), fastest of three runs each. Bold marks the fastest checker, leaving out `--fingerprint`. The other checkers are [`sTLA+`](https://github.com/vjeux/stlaplus), [`everystate`](https://github.com/mattzcarey/everystate), [`tla-ts`](https://github.com/aidenybai/tla-ts) on Node 26, and the TLC `v1.8.0` build of 2026-12-31 on Java 21 with `-XX:+UseParallelGC`. All of them report the same number of distinct states wherever the search is exhaustive.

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
