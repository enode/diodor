#!/usr/bin/env bash
set -euo pipefail

version=0.20.2
if [[ $(uname -s) != Linux ]]; then
  echo "The pinned cargo-deny archives require Linux." >&2
  exit 1
fi
arch=$(uname -m)
case "$arch" in
  x86_64) sha256=9f12ed4c49936e09b48bf862b595cde2fe64fcbd9d74dfacac6131ca824c8d5f ;;
  aarch64) sha256=995c82be0defc7a025cae49a2aa2644ce8245c9a3318fc4103907c6a285e8c7d ;;
  *) printf 'No pinned cargo-deny archive for %s.\n' "$arch" >&2; exit 1 ;;
esac

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
archive="cargo-deny-$version-$arch-unknown-linux-musl.tar.gz"
curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
  --connect-timeout 20 --max-time 180 --output "$scratch/$archive" \
  "https://github.com/EmbarkStudios/cargo-deny/releases/download/$version/$archive"
(
  cd "$scratch"
  printf '%s  %s\n' "$sha256" "$archive" | sha256sum --strict --check
  tar --extract --gzip --file "$archive" --no-same-owner
)
binary=$(find "$scratch" -type f -name cargo-deny -print)
test -x "$binary"
test "$("$binary" --version)" = "cargo-deny $version"

failed=0
for manifest in Cargo.toml scripts/quality/idiom-syntax/Cargo.toml; do
  printf '\nDependency policy for %s\n' "$manifest"
  # Each graph gets a new Cargo home and a fresh advisory database.
  cargo_home=$(mktemp -d "$scratch/cargo-home.XXXXXXXX")
  CARGO_HOME="$cargo_home" "$binary" --manifest-path "$manifest" --config deny.toml \
    --locked --workspace --all-features check --show-stats || failed=1
done
exit "$failed"
