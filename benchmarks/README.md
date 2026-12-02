# Public benchmarks

The public benchmark suite lives in [benchmarks/public/](public/README.md) and is driven by [scripts/bench.py](../scripts/bench.py) and [scripts/fetch-public-benchmarks.sh](../scripts/fetch-public-benchmarks.sh).

## Running benchmarks

```bash
# Run the 3 bundled MIT-licensed benchmarks (no network required)
make bench-quick

# Fetch the 10 pinned external public benchmarks (+ TLC v1.8.0) and run all 13
make fetch-benchmarks
make bench
```

See [benchmarks/public/README.md](public/README.md) for pinned upstream commits, licenses, and attribution, and [README.md](../README.md#benchmarks) for head-to-head results.
