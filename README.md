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

On these 24 specs, `diodor` in its default exact mode is faster than TLC on 23, than `everystate` on 13, and than `tla-ts` on 15 of the 22 it accepts. `sTLA+`, which compiles each spec to machine code, is the fastest checker on 23 of the 24, and about 6 times as fast as `diodor` on average (geometric mean).

| Benchmark | Workers | Distinct states | `diodor v0.3.0` (exact) | `diodor v0.3.0` (`--fingerprint`) | `sTLA+ v1.55.0` | `everystate v0.4.14` | `tla-ts v0.0.37` | TLC `v1.8.0` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `queue` *(MIT, `tla-ts`)* | 1w | 44,044 | `0.049s` | `0.050s` | **`0.020s`** | `0.040s` | `0.239s` | `0.923s` |
| `philosophers` *(MIT, `tla-ts`)* | 1w | 128,889 | `0.056s` | `0.057s` | **`0.036s`** | `0.162s` | `0.299s` | `2.17s` |
| `commit` *(MIT, `tla-ts`)* | 1w | 282,251 | `0.078s` | `0.078s` | **`0.054s`** | `0.436s` | `0.421s` | `6.65s` |
| `MCDisruptor_SPMC` | 4w | 8,496 | `0.159s` | `0.158s` | **`0.061s`** | `0.281s` | `0.429s` | `1.71s` |
| `MCDisruptor_MPMC` | 4w | 112,929 | `0.579s` | `0.518s` | **`0.110s`** | `0.617s` | `1.19s` | `2.76s` |
| `ReadersWriters` *(temporal)* | 4w | 21,527 | `0.191s` | — | **`0.097s`** | `0.202s` | `0.520s` | `2.73s` |
| `SlidingPuzzles` *(goal trace)* | 4w | ~24,000 | `0.408s` | `0.369s` | **`0.084s`** | `0.485s` | `0.920s` | `1.93s` |
| `FastPaxos` *(`SYMMETRY`)* | 4w | 25,617 | `0.711s` | `0.635s` | **`0.187s`** | `0.966s` | `2.09s` | `16.25s` |
| `MCLamportMutex` | 4w | 724,274 | `0.590s` | `0.451s` | **`0.123s`** | `2.11s` | `2.32s` | `9.14s` |
| `TLCSailfish1` *(`INSTANCE` + DAG)* | 4w | 109,604 | `1.52s` | `1.44s` | **`0.424s`** | `12.07s` | `8.30s` | `20.79s` |
| `BufferedRandomAccessFile` *(multi-module + props)* | 4w | 3,316 | **`0.371s`** | — | `0.524s` | `13.35s` | `3.75s` | `23.06s` |
| `PaxosCommit` | 4w | 1,321,761 | `0.863s` | `0.871s` | **`0.326s`** | `9.62s` | `9.32s` | `52.78s` |
| `QuorumVotes` *(synthetic, `SYMMETRY`)* | 4w | 829,648 | `21.69s` | `17.22s` | **`1.14s`** | `18.29s` | `10.97s` | `66.99s` |
| `AllocatorImplementation` *(temporal)* | 4w | 17,701 | `4.54s` | — | **`0.182s`** | `2.47s` | `2.13s` | `6.03s` |
| `CoffeeCan1000Beans` *(temporal)* | 4w | 501,500 | `4.67s` | — | **`0.175s`** | `2.95s` | `4.20s` | `20.22s` |
| `GameOfLife` | 4w | 65,536 | `0.360s` | `0.361s` | **`0.032s`** | `0.541s` | `0.825s` | `6.59s` |
| `SlushSmall` | 4w | 274,678 | `0.155s` | `0.156s` | **`0.073s`** | `0.751s` | `1.52s` | `5.02s` |
| `LeastCircularSubstring` | 4w | 1,007,232 | `3.20s` | `2.75s` | **`0.667s`** | `0.708s` | `2.83s` | `115.79s` |
| `CheckpointCoordination` | 4w | 901,692 | `39.26s` | `37.26s` | **`1.46s`** | `28.40s` | `10.20s` | `103.82s` |
| `Percolator` | 4w | 773,718 | `6.55s` | `5.59s` | **`0.333s`** | `6.15s` | `3.85s` | `15.13s` |
| `RaftMerge` | 4w | 908,413 | `34.25s` | `32.69s` | **`0.725s`** | `8.88s` | `13.86s` | `31.75s` |
| `CCFSingleNodeReads` | 4w | 210,806 | `4.58s` | `4.43s` | **`0.957s`** | `3.95s` | rejected | `9.04s` |
| `LedgerChaining` | 4w | 375,963 | `1.14s` | `1.96s` | **`0.127s`** | `0.971s` | rejected | `6.20s` |
| `NeonProposerAcceptor` | 4w | 61,403 | `7.32s` | `6.86s` | **`0.463s`** | `4.81s` | `13.53s` | `11.58s` |

Measured on 2027-01-01 with `diodor` 0.3.0 on a GitHub-hosted `ubuntu-24.04` runner (4 vCPUs of an Intel Xeon Platinum 8573C), fastest of three runs each. Bold marks the fastest checker, leaving out `--fingerprint`. The other checkers are [`sTLA+`](https://github.com/vjeux/stlaplus), [`everystate`](https://github.com/mattzcarey/everystate), [`tla-ts`](https://github.com/aidenybai/tla-ts) on Node 26, and the TLC `v1.8.0` build of 2026-12-31 on Java 21 with `-XX:+UseParallelGC`. All of them report the same number of distinct states wherever the search is exhaustive.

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
