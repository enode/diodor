# Third-Party Licenses & Notices

`diodor` is licensed under the [MIT License](LICENSE).

This file documents third-party software, derived reference tables, algorithms, and benchmark specifications used by or distributed with `diodor`, together with the copyright and permission notices required for binary redistribution.

## Shipped Binary Dependencies

Prebuilt `diodor` release binaries statically link the following open-source libraries (verified in CI by `cargo-deny` against [deny.toml](deny.toml)). Where a library is dual-licensed (`MIT OR Apache-2.0` or `Unlicense OR MIT`), `diodor` redistributes it under the MIT License:

| Component | License | Copyright Notice | Upstream |
| --- | --- | --- | --- |
| `rayon`, `rayon-core` | MIT OR Apache-2.0 | Copyright (c) 2010 The Rust Project Developers | <https://github.com/rayon-rs/rayon> |
| `crossbeam-deque`, `crossbeam-epoch`, `crossbeam-utils` | MIT OR Apache-2.0 | Copyright (c) 2019 The Crossbeam Project Developers | <https://github.com/crossbeam-rs/crossbeam> |
| `either` | MIT OR Apache-2.0 | Copyright (c) 2015 | <https://github.com/rayon-rs/either> |
| `mimalloc`, `libmimalloc-sys` (Rust bindings) | MIT | Copyright 2019 Octavian Oncescu | <https://github.com/purpleprotocol/mimalloc_rust> |
| Microsoft `mimalloc` (bundled C library in `libmimalloc-sys`) | MIT | Copyright (c) 2018-2025 Microsoft Corporation, Daan Leijen | <https://github.com/microsoft/mimalloc> |
| `serde`, `serde_core`, `serde_json` | MIT OR Apache-2.0 | The Serde Contributors (Erick Tryzelaar, David Tolnay) | <https://github.com/serde-rs/serde> |
| `itoa` | MIT OR Apache-2.0 | David Tolnay | <https://github.com/dtolnay/itoa> |
| `memchr` | Unlicense OR MIT | Copyright (c) 2015 Andrew Gallant | <https://github.com/BurntSushi/memchr> |
| `zmij` | MIT | David Tolnay | <https://github.com/dtolnay/zmij> |

*(Proc-macro build-time dependencies `serde_derive`, `proc-macro2`, `quote`, `syn`, and `unicode-ident` run at compile time only and are not linked into shipped binaries.)*

## TLA+ Tools, TLC, and SANY (MIT)

- Standard-module loader tables in `crates/diodor-order/src/pinned.rs` and `checker.rs`, TLC `FP64` polynomial constants in `baseline/fp64-polynomials.json` and `crates/diodor-values`, and differential oracle fixtures in `baseline/` and `crates/diodor-order/tests/fixtures/` are derived from TLA+ Tools / TLC / SANY (`v1.7.4` and `v1.8.0`).
- Upstream license notices (<https://github.com/tlaplus/tlaplus>, MIT License):
  - `Copyright (c) 199? HP Corporation` (verbatim from `tlaplus/tlaplus` `LICENSE`)
  - `Copyright (c) 2003 Compaq Corporation` (`FP64.java`)
  - `Copyright (c) 2003 Microsoft Corporation` / `Copyright (c) 2017 Microsoft Corporation` (`v1.7.4` `LICENSE`)
  - `Copyright (c) 2023 Linux Foundation`
- Differential conformance test scenarios in `crates/diodor/tests/conformance_edge_cases.rs` were informed by `tlaplus/model-checker-hardening` (FuzzTLA); no upstream code was copied.

## Bundled & Referenced Benchmarks

- `benchmarks/public/tla-ts/` (`commit`, `philosophers`, `queue`) is redistributed verbatim from [`aidenybai/tla-ts`](https://github.com/aidenybai/tla-ts) under the MIT License (`Copyright (c) 2026 Aiden Bai`; see `benchmarks/public/tla-ts/LICENSE` and `benchmarks/public/tla-ts/ATTRIBUTION.md`).
- External benchmark specifications fetched on demand by `scripts/fetch-public-benchmarks.sh` are **not** vendored in this repository:
  - [`tlaplus/Examples`](https://github.com/tlaplus/Examples) — MIT License.
  - [`tlaplus/CommunityModules`](https://github.com/tlaplus/CommunityModules) — MIT License.
  - [`Vanlightly/bookkeeper-tlaplus`](https://github.com/Vanlightly/bookkeeper-tlaplus) — MIT License.
  - [`pingcap/tla-plus`](https://github.com/pingcap/tla-plus), [`microsoft/CCF`](https://github.com/microsoft/CCF) and [`neondatabase/neon`](https://github.com/neondatabase/neon) — Apache License 2.0.

## Algorithms

- **Civil-from-days UTC calendar conversion** (`crates/diodor/src/check.rs`): Howard Hinnant's public-domain algorithm (<https://howardhinnant.github.io/date_algorithms.html>).
- **SplitMix64 mixing function** (`crates/diodor-values/src/key.rs` and test harnesses): public-domain mixer by Guy L. Steele Jr., Doug Lea, and Christine H. Flood (2014) / Sebastiano Vigna.
- **FxHash mixing step** (`crates/diodor-values/src/fast_hash.rs`): independent implementation of the `rustc-hash` / Firefox FxHash rotate-xor-multiply construction (MIT / Apache-2.0).

## MIT License Permission Notice

The following MIT License permission notice applies to each MIT-licensed component listed above:

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
