#!/usr/bin/env bash
# Build the release binary with a profile of specifications from a checkout of
# tlaplus/Examples. None of them is in the benchmark table of README.md, so the
# table still shows what other specifications can expect.
#
# The profile only guides how the compiler lays out and inlines code. It needs
# the llvm-tools component.
#
# Usage:
#   bash scripts/pgo-build.sh <examples-checkout> [target-dir]
set -euo pipefail
unset LLVM_PROFILE_FILE

examples=$(cd "${1:?usage: pgo-build.sh <examples-checkout> [target-dir]}/specifications" && pwd)
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "${2:-$repo/target/pgo}"
out=$(cd "${2:-$repo/target/pgo}" && pwd)
host=$(rustc -vV | sed -n 's/^host: //p')
profdata="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-profdata"
if [[ ! -x "$profdata" ]]; then
  echo "ERROR: llvm-profdata not found; run: rustup component add llvm-tools" >&2
  exit 1
fi

# `--target` keeps the flags away from build scripts and procedural macros.
build() {
  CARGO_ENCODED_RUSTFLAGS="$1" cargo build --manifest-path "$repo/Cargo.toml" \
    --release --locked --bin diodor --target "$host" --target-dir "$2"
}

profiles="$out/profiles"
rm -rf "$profiles"
mkdir -p "$profiles"
build "-Cprofile-generate=$profiles" "$out/instrumented"
instrumented="$out/instrumented/$host/release/diodor"

metadata=$(mktemp -d)
trap 'rm -rf "$metadata"' EXIT
train() {
  local spec=$1 config=$2
  shift 2
  (cd "$(dirname "$examples/$spec")" && "$instrumented" "$@" \
    -config "$examples/$config" -metadir "$metadata" "$examples/$spec" >/dev/null)
}
while read -r spec config; do
  echo "profiling $config"
  train "$spec" "$config" -workers 1
  train "$spec" "$config" -workers 4
  DIODOR_TYPED=off train "$spec" "$config" -workers 1
done <<'SPECS'
Chameneos/Chameneos.tla Chameneos/Chameneos.cfg
FlashProtocol/MCFlashWithMutexLive.tla FlashProtocol/MCFlashWithMutexLive.cfg
MultiCarElevator/Elevator.tla MultiCarElevator/ElevatorLivenessMedium.cfg
MultiCarElevator/Elevator.tla MultiCarElevator/ElevatorSafetySmall.cfg
NanoBlockchain/MCNano.tla NanoBlockchain/MCNanoSmall.cfg
SingleLaneBridge/MC.tla SingleLaneBridge/MC.cfg
SpanningTree/SpanTree.tla SpanningTree/SpanTree.cfg
SpecifyingSystems/AdvancedExamples/MCInnerSequential.tla SpecifyingSystems/AdvancedExamples/MCInnerSequential.cfg
SpecifyingSystems/CachingMemory/MCWriteThroughCache.tla SpecifyingSystems/CachingMemory/MCWriteThroughCache.cfg
StaleViewShrink/StaleShrink.tla StaleViewShrink/StaleShrinkV6Wait2x.cfg
acp/ACP_NB_TLC.tla acp/ACP_NB_TLC.cfg
allocator/AllocatorRefinement.tla allocator/AllocatorRefinement.cfg
allocator/SchedulingAllocator.tla allocator/SchedulingAllocator.cfg
byihive/VoucherIssue.tla byihive/VoucherIssue.cfg
ewd426/APTokenRing.tla ewd426/APTokenRing.cfg
nbacc_ray97/nbacc_ray97.tla nbacc_ray97/nbacc_ray97.cfg
SPECS

# Cargo does not see that the profile at the same path is another one.
rm -rf "$out/optimized"
"$profdata" merge -o "$out/diodor.profdata" "$profiles"
build "-Cprofile-use=$out/diodor.profdata" "$out/optimized"
cp "$out/optimized/$host/release/diodor" "$out/diodor"
echo "built $out/diodor"
