#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Accepted for backwards compatibility with callers passing --core-only.
if [[ ${1:-} == --core-only ]]; then
  shift
fi
export CARGO_INCREMENTAL=0
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"

failed=0
run() {
  local name=$1 status=0
  shift
  printf '\n== %s ==\n' "$name"
  "$@" || status=$?
  if ((status != 0)); then
    printf '%s failed (exit %s)\n' "$name" "$status" >&2
    failed=1
  fi
}

run "Rust idiom ratchet" node scripts/quality/idiom-ratchet.mjs "$@"
run "Native production dependency edges" node scripts/quality/production-deps.mjs
run "Crate package contents" node scripts/quality/package-contents.mjs
run "Workspace formatting" cargo fmt --all --check
run "Syntax adapter formatting" cargo fmt --manifest-path scripts/quality/idiom-syntax/Cargo.toml --check
run "Strict Clippy" cargo clippy --locked --workspace --all-targets --all-features --keep-going -- -D warnings
run "Strict rustdoc" env RUSTDOCFLAGS='-D warnings' cargo doc --locked --workspace --all-features --no-deps --keep-going
run "Rust workspace tests" cargo test --locked --workspace --all-features
run "Quality policy tests" node --test --experimental-test-isolation=none scripts/quality/*.test.mjs
run "Locked dependency policies" bash scripts/quality/cargo-deny.sh
exit "$failed"
