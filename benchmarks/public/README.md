# Public Reproducible Benchmark Suite

This directory holds the public benchmark suite for `diodor`:

- [`tla-ts/`](tla-ts/) — `commit`, `philosophers`, and `queue` from
  [`aidenybai/tla-ts`](https://github.com/aidenybai/tla-ts), redistributed under
  the original MIT License (see [`tla-ts/LICENSE`](tla-ts/LICENSE) and
  [`tla-ts/ATTRIBUTION.md`](tla-ts/ATTRIBUTION.md)).
- External specifications (`tlaplus/Examples`, MIT License, at pinned SHA
  `b4f5c74b7cdd9cc7735ed9451858901d330b7815`, and `RaftWithReconfigSingleServer`
  from `will62794/tla-web` at pinned SHA `8193eb0` — check upstream before
  redistributing) are **not** vendored into this repository; fetch them on
  demand with:

```bash
bash scripts/fetch-public-benchmarks.sh
# Or also fetch and verify TLC v1.8.0 (tla2tools.jar):
bash scripts/fetch-public-benchmarks.sh --with-tlc
```

## Running the suite

```bash
# Quick check (3 bundled MIT-licensed specs, no network fetch needed):
python3 scripts/bench.py --quick

# Full 13-benchmark suite (diodor exact + --fingerprint):
python3 scripts/bench.py

# Head-to-head against TLC v1.8.0, everystate, and/or tla-ts:
python3 scripts/bench.py \
  --tlc-jar /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar \
  --everystate everystate \
  --tla-ts "tla-ts"
```
