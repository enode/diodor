# diodor-config

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

A standard-library-only Rust 2024 parser for TLC configuration syntax (supporting TLC 1.7.4 and TLC 1.8.0 directives including `ALIAS` and `POSTCONDITION`).

```rust
use diodor_config::{Behavior, parse};

let config = parse("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE").unwrap();
let Behavior::InitNext { init, next } = config.behavior().unwrap() else {
    unreachable!("the configuration selects explicit Init and Next");
};
assert_eq!((init.value.as_str(), next.value.as_str()), ("Init", "Next"));
```

`parse(&str) -> Result<Config, Diagnostic>` returns an owned AST. Each declaration
carries its exact keyword, including singular or plural spelling, and a typed
payload. Directives, list entries, constant assignments, operator table rows,
and set members retain source order and repetitions. Spans use half-open UTF-8
byte ranges with one-based lines and columns. CRLF counts as one line break.

The grammar supports all 18 pinned `ModelConfig.ALL_KEYWORDS`, including the legacy
`TYPE` and `TYPE_CONSTRAINT`. Constants support the following forms.

```text
CONSTANTS
    Items = {{}, {"low", "high"}}
    F({item}, TRUE) = [Library] FALSE
    Instance!Operator <- [Library] Replacement
```

Both assignment operators take an optional module selector immediately after
the operator. The assignment target can be qualified with `!`. Literal values
are nested sets, strings, booleans, model values, and decimal numerals in
`0..=i32::MAX`. The pinned native parser rejects a leading minus on a numeral.
String escapes are validated and kept verbatim inside the quotes, matching the
contents of native `StringValue` instances returned by `ModelConfig`.

## Syntax and binding

- The pinned `ModelConfig.parse()` checks grammar and rejects repeated singleton
  directives, including repeated `CHECK_DEADLOCK` with the same value. It
  accepts empty sections, repeated list entries, and repeated constant
  assignments. Its override getters expose last-write maps. This AST preserves
  each occurrence of a replacement, including its scope and span.
- List and constant sections end at a recognized directive or EOF. A word inside
  a list section is a name because the format has no line-based section
  delimiter. Whether that name resolves is a binding check. The Rust parser
  reports invalid tokens and unterminated comments even when the native lexer
  turns those errors into EOF. Set nesting is limited to 128 levels.
- Native `ModelConfig.parse()` accepts a missing or partial behavior selection and
  accepts `SPECIFICATION` alongside `INIT` or `NEXT`. Native `SpecProcessor`
  rejects the mixed selection later. For the supported checker profile,
  `Config::behavior()` requires a specification or a complete explicit pair
  and locates missing, partial, and conflicting selections. Selection success
  only supplies unresolved names.
- Module and operator lookup, arity and level checks, override precedence,
  operator table conflicts, and checkability of all configured obligations
  belong to semantic configuration processing. For example, native
  `SpecProcessor` takes the last repeated scalar assignment when building the
  constant table. The AST preserves both input values. Native deadlock checking
  defaults to enabled when omitted, and the CLI can disable it separately.

## Verification

The test suite validates synthetic and edge-case configurations against recorded native `ModelConfig` parser results:

```sh
cargo test --locked -p diodor-config
```

To regenerate and compare live native results, set `TLA_TOOLS_JAR` to an official `tla2tools.jar`:

```sh
TLA_TOOLS_JAR=/path/to/tla2tools.jar cargo test --locked -p diodor-config --test oracle -- --ignored
```
