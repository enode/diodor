# Developer entrypoints for diodor.
# Leave RUSTC_WRAPPER unset/default so developers and CI with working sccache benefit.

DIODOR ?= $(CURDIR)/target/release/diodor
TLC_JAR ?= /tmp/diodor-public-benchmarks/tla2tools-1.8.0.jar
JAVA ?= java

.PHONY: help check parity diff-1.8 fetch-benchmarks bench bench-quick release-build

help:
	@printf 'Targets:\n'
	@printf '  make check             Run core Rust quality gates (scripts/quality.sh --core-only)\n'
	@printf '  make parity            Run fast-path & VM parity suite (DIODOR_VM=check)\n'
	@printf '  make diff-1.8          Run live TLC v1.8.0 differential suite (92 cases)\n'
	@printf '  make fetch-benchmarks  Fetch pinned external public benchmarks (+ TLC v1.8.0)\n'
	@printf '  make bench             Run full public suite (exact & --fingerprint)\n'
	@printf '  make bench-quick       Run bundled MIT-licensed benchmarks (no network needed)\n'
	@printf '  make release-build     Build locked release binary (target/release/diodor)\n'

check:
	bash scripts/quality.sh --core-only

parity:
	DIODOR_VM=check cargo test --locked -p diodor --test fast_path_parity
	DIODOR_TYPED=off cargo test --locked -p diodor --test fast_path_parity

release-build:
	cargo build --release --locked -p diodor

fetch-benchmarks:
	bash scripts/fetch-public-benchmarks.sh --with-tlc

diff-1.8: release-build
	@if [ ! -f "$(TLC_JAR)" ]; then bash scripts/fetch-public-benchmarks.sh --with-tlc; fi
	set -e; sha256="$$(bash scripts/fetch-public-benchmarks.sh --print-tlc-sha256)"; \
	python3 -B scripts/tlc_1_8_differential.py \
		--java "$(JAVA)" \
		--jar "$(TLC_JAR)" \
		--diodor "$(DIODOR)" \
		--expected-sha256 "$$sha256"

bench-quick: release-build
	python3 -B scripts/bench.py --quick --diodor "$(DIODOR)"

bench: release-build
	python3 -B scripts/bench.py --diodor "$(DIODOR)"
