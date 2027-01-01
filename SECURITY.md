# Security Policy

## Supported Versions

Security fixes are applied to the latest `0.3.x` release line on `main`.

| Version | Supported |
| --- | --- |
| `0.3.x` (latest) | Yes |
| `0.2.x` and older | No |

## Security Properties

- All workspace crates enforce `#![forbid(unsafe_code)]`; the default CLI build links the C `mimalloc` allocator (disable it with `--no-default-features --features cli`, or `default-features = false` as a library).
- Dependencies are locked in `Cargo.lock` and continuously audited in CI with `cargo-deny` against the RustSec Advisory Database.
- `diodor` evaluates TLA+ specifications locally without executing arbitrary shell commands or making network requests. Resource limits (`--max-states`, internal evaluator work limits, and bounded nesting depths) guard against runaway specifications.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/enode/diodor/security/advisories/new) on this repository, or email `security@enode.com` (see [enode.com/.well-known/security.txt](https://enode.com/.well-known/security.txt)). Include:

- A description of the issue and its potential impact.
- Minimal reproduction steps (e.g., a `.tla` / `.cfg` input or CLI invocation).
- The `diodor` version (`diodor --version`) and platform.

We aim to acknowledge reports within 3 business days and coordinate a fix and disclosure timeline with you.
