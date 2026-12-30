> Note: `diodor` is not accepting external pull requests at this time (see `CONTRIBUTING.md`). For bugs or TLC parity mismatches, please open a GitHub Issue with a minimal `.tla` / `.cfg` reproducer instead.

## Summary

<!-- Explain the problem and the change in plain terms. -->

## Verification

- [ ] `bash scripts/quality.sh --core-only`
- [ ] `cargo test --locked -p diodor --no-default-features`
- [ ] `DIODOR_VM=check cargo test --locked -p diodor --test fast_path_parity`
- [ ] `DIODOR_TYPED=off cargo test --locked -p diodor --test fast_path_parity`
- [ ] Confirmed no secrets, internal references, or unattributed third-party specs are included
