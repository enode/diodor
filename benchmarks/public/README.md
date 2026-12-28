# Public Reproducible Benchmark Suite

This directory holds the public benchmark suite for `diodor`:

- [`tla-ts/`](tla-ts/) — `commit`, `philosophers`, and `queue` from
  [`aidenybai/tla-ts`](https://github.com/aidenybai/tla-ts), redistributed under
  the original MIT License (see [`tla-ts/LICENSE`](tla-ts/LICENSE) and
  [`tla-ts/ATTRIBUTION.md`](tla-ts/ATTRIBUTION.md)).
- [`synthetic/`](synthetic/) — specifications written for this repository.
  `quorum-votes` is a two-phase quorum vote whose cost is dominated by sets of
  records, filtered cardinality and symmetry reduction.
- External specifications are **not** vendored into this repository. The fetch
  script checks out each one at a pinned commit, together with its licence file:

  | Source | Licence | Benchmarks |
  | --- | --- | --- |
  | `tlaplus/Examples` | MIT | most of the suite |
  | `will62794/tla-web` | check upstream before redistributing | `RaftWithReconfigSingleServer` |
  | `pingcap/tla-plus` | Apache-2.0 | `Percolator`, `RaftMerge` |
  | `microsoft/CCF` | Apache-2.0 | `CCFSingleNodeReads` |
  | `Vanlightly/bookkeeper-tlaplus` | MIT | `LedgerChaining` |
  | `neondatabase/neon` | Apache-2.0 | `NeonProposerAcceptor` |
  | `tlaplus/CommunityModules` | MIT | library modules for the two specs that extend them |

```bash
bash scripts/fetch-public-benchmarks.sh
# Or also fetch and verify TLC v1.8.0 (tla2tools.jar):
bash scripts/fetch-public-benchmarks.sh --with-tlc
```

## Running the suite

```bash
# Quick check (bundled MIT-licensed specs, no network fetch needed):
python3 scripts/bench.py --quick

# Full suite (diodor exact + --fingerprint), fastest of three runs each:
python3 scripts/bench.py --reps 3

# Head-to-head against TLC v1.8.0, everystate, and/or tla-ts:
python3 scripts/bench.py \
  --tlc-jar /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar \
  --everystate everystate \
  --tla-ts "tla-ts"
```

Benchmarks with a recorded TLC distinct-state count fail when `diodor` reports a
different one, so a speed-up cannot come from skipping states. `everystate` and
`tla-ts` get no library path, so expect errors from them on the two specs that
extend `CommunityModules`.
