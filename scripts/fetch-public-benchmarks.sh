#!/usr/bin/env bash
# Fetch external public TLA+ benchmark specifications at pinned commits into
# /tmp/diodor-public-benchmarks (or a custom destination directory).
#
# External specs are fetched on demand rather than vendored into git so their
# upstream licenses remain separate from this repository.
#
# Usage:
#   bash scripts/fetch-public-benchmarks.sh [DEST_DIR]
#   bash scripts/fetch-public-benchmarks.sh --with-tlc [DEST_DIR]
#   bash scripts/fetch-public-benchmarks.sh --print-tlc-sha256
set -euo pipefail

TLAPLUS_EXAMPLES_REPO="https://github.com/tlaplus/Examples.git"
TLAPLUS_EXAMPLES_SHA="b4f5c74b7cdd9cc7735ed9451858901d330b7815"

RAFT_BASE_URL="https://raw.githubusercontent.com/will62794/tla-web/8193eb0/specs"
RAFT_SHA="8193eb0"

# Upstream tlaplus v1.8.0 is a rolling prerelease whose tla2tools.jar digest
# advances with upstream builds. Set TLC_1_8_0_SHA256 to pin a specific snapshot;
# otherwise the script checks against the GitHub release API's sha256 digest.
TLC_1_8_0_URL="https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar"
TLC_1_8_0_API_URL="https://api.github.com/repos/tlaplus/tlaplus/releases/tags/v1.8.0"

resolve_tlc_sha256() {
  local expected_sha256="${TLC_1_8_0_SHA256:-}"
  if [[ -z "$expected_sha256" ]] && command -v python3 >/dev/null 2>&1; then
    expected_sha256=$(curl -fsSL "$TLC_1_8_0_API_URL" | python3 -c '
import json, sys
data = json.load(sys.stdin)
for asset in data.get("assets", []):
    if asset.get("name") == "tla2tools.jar":
        digest = asset.get("digest") or ""
        if digest.startswith("sha256:"):
            print(digest.split(":", 1)[1])
            break
' 2>/dev/null || true)
  fi
  if [[ ! "$expected_sha256" =~ ^[0-9a-fA-F]{64}$ ]]; then
    printf 'ERROR: could not determine expected SHA-256 for TLC v1.8.0 (set TLC_1_8_0_SHA256 or ensure curl + python3 can reach GitHub API)\n' >&2
    return 1
  fi
  printf '%s\n' "$expected_sha256" | tr 'A-F' 'a-f'
}

with_tlc=0
print_tlc_sha256=0
dest="/tmp/diodor-public-benchmarks"
for arg in "$@"; do
  case "$arg" in
    --with-tlc) with_tlc=1 ;;
    --print-tlc-sha256) print_tlc_sha256=1 ;;
    -h|--help)
      sed -n '2,11p' "$0"
      exit 0
      ;;
    *) dest="$arg" ;;
  esac
done

if (( print_tlc_sha256 )); then
  resolve_tlc_sha256
  exit 0
fi

mkdir -p "$dest"

examples_dir="$dest/tlaplus-examples"
if [[ -d "$examples_dir/.git" ]] && [[ "$(git -C "$examples_dir" rev-parse HEAD 2>/dev/null || true)" == "$TLAPLUS_EXAMPLES_SHA" ]]; then
  printf 'tlaplus/Examples already present at %s\n' "$TLAPLUS_EXAMPLES_SHA"
else
  printf 'Fetching tlaplus/Examples @ %s -> %s\n' "$TLAPLUS_EXAMPLES_SHA" "$examples_dir"
  rm -rf "$examples_dir"
  git init -q "$examples_dir"
  git -C "$examples_dir" remote add origin "$TLAPLUS_EXAMPLES_REPO"
  git -C "$examples_dir" fetch -q --depth 1 origin "$TLAPLUS_EXAMPLES_SHA"
  git -C "$examples_dir" checkout -q FETCH_HEAD
fi

raft_dir="$dest/raft"
mkdir -p "$raft_dir"
for ext in tla cfg; do
  target="$raft_dir/RaftWithReconfigSingleServer.$ext"
  if [[ -f "$target" ]]; then
    printf 'RaftWithReconfigSingleServer.%s already present (%s)\n' "$ext" "$RAFT_SHA"
  else
    printf 'Fetching RaftWithReconfigSingleServer.%s @ %s\n' "$ext" "$RAFT_SHA"
    curl -fsSL -o "$target" "$RAFT_BASE_URL/RaftWithReconfigSingleServer.$ext"
  fi
done

if (( with_tlc )); then
  tlc_jar="$dest/tla2tools-1.8.0.jar"
  expected_sha256=$(resolve_tlc_sha256)
  if [[ ! -f "$tlc_jar" ]]; then
    printf 'Fetching TLC v1.8.0 -> %s\n' "$tlc_jar"
    curl -fsSL -o "$tlc_jar" "$TLC_1_8_0_URL"
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    actual_sha256=$(sha256sum "$tlc_jar" | awk '{print $1}')
  elif command -v shasum >/dev/null 2>&1; then
    actual_sha256=$(shasum -a 256 "$tlc_jar" | awk '{print $1}')
  else
    printf 'ERROR: neither sha256sum nor shasum found to verify %s\n' "$tlc_jar" >&2
    exit 1
  fi
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    printf 'ERROR: TLC v1.8.0 SHA-256 mismatch: got %s, expected %s\n' "$actual_sha256" "$expected_sha256" >&2
    printf 'Remove %s or set TLC_1_8_0_SHA256 if comparing against an older snapshot.\n' "$tlc_jar" >&2
    exit 1
  fi
  printf 'TLC v1.8.0 verified (SHA-256 %s)\n' "$actual_sha256"
fi

printf 'Public benchmarks ready in %s\n' "$dest"
