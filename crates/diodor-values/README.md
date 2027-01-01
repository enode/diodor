# diodor-values

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

The crate provides immutable concrete TLA+ values. Strings and compound values share storage when cloned. Integer intervals and interval-domain functions store their bounds directly.

## Evaluator interface

| API | Purpose |
| --- | --- |
| `Value` | Construct booleans, signed 32-bit integers, strings, model values, sets, intervals, tuples, records, and finite functions. Inspect their retained kind, scalar content, interval bounds, or stored map entries. |
| `Value::key` | Get an exact `Eq`/`Ord`/`Hash` key for visited states. Sets are unordered and duplicate-free. Records, tuples, and finite functions compare as maps, including all empty maps. Canonicalization applies recursively to both keys and values. |
| `Native::eq`, `Native::compare` | Evaluate TLC value equality and ordering. Ordering is the comparison used for normalization. TLA+ arithmetic relations use the signed integers exposed by `Value::as_int`. |
| `Native::select`, `apply`, `field`, `domain` | Look up finite map entries, apply a value, select a field, or return the map's domain. Partial selection yields `None` for a valid argument outside the domain. |
| `Native::contains`, `contains_normalized`, `enumerate` | Test membership and traverse finite sets. Select `Enumeration::Bindings` for bindings or `Enumeration::Normalized` for bounded `CHOOSE`. Use `Enumeration::Stored` to inspect retained entries. |
| `Value::origin`, `Origin`, `Members` | Remember how TLC holds a set. TLC lists `{..}` and keeps a set such as `[a : S]` as it is written, and stops with `ValueError::MemberKind` if it cannot convert an item that it tests against one. |
| `Shape` | Tell from the types of several values whether any two of them can be compared. |
| `Native::format` | Produce deterministic TLC-style text for concrete values, including normalized order and small-structure spellings. |
| `arithmetic`, `negate`, `parse_integer_literal` | Evaluate checked i32 operators or convert an unsigned decimal, binary, octal, or hexadecimal numeral token. The parser handles unary signs separately. |

Use `Native::interned` with a `TextOrder` populated in TLC's first-interning order for string, field, and model-value names. A comparison that needs an unknown rank returns `MissingTextOrder`. `Native::utf16` provides an explicit lexical UTF-16 order for contexts without the TLC token order. Key order is independent of both text policies and of native comparison errors.

TLC can normalize a value in place. Use `contains_normalized` when reproducing membership after TLC would have normalized an explicit set. Stored membership uses directional equality and can return a different outcome. The evaluator owns normalization timing and alias tracking.

## Native evidence

The frozen [design controls](https://github.com/enode/diodor/blob/main/baseline/design-controls.json) cover `TRUE = 1`, record/tuple equality, record and tuple conversion to functions, the `CHOOSE`/lookup examples, and the number boundaries. Additional probes used the locally available TLC 1.7.4 jar with SHA-256 `936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`. Simulation with `-simulate num=1 -depth 1 -workers 1` exercised `PrintT` expressions during initialization. Direct calls to the jar's value classes covered comparisons that TLA+ syntax cannot expose directly.

| Probe | Observation |
| --- | --- |
| Earlier occurrence of `"z1"` before `"a1"` | The set printed `{"z1", "a1"}` and bounded `CHOOSE` returned `"z1"`. Quantifier bindings also normalized their explicit set. |
| Config model names `a_alpha`, `plain`, `b_beta` | Different typed prefixes raised an equality error. Typed and untyped names could be unequal. Enumeration used token order and put model values before ordinary values in a mixed set. |
| `1 \in {1, TRUE}` and `1 \in {TRUE, 1}` | The first was true and the second raised an equality error. Normalizing the mixed set raised an ordering error. |
| Empty tuple, explicit function, and interval-domain function | Equality can accept a conversion while ordering or reverse comparison takes a distinct path. Empty tuple and finite-function renderings are `<<>>` and `<< >>`. |
| `<<"a", "b">> = "ab"` | True. The reversed expression raised a string equality error. |
| Division, modulo, power, and literal boundaries | `7 \div (-2)` produced `-4`. Modulo rejected nonpositive divisors. Power rejected `0^0` and negative exponents, and `(-2)^31` produced i32 minimum. `-2147483648` failed on its unsigned numeral before unary negation. |

The pinned source explains the [token comparison](https://github.com/tlaplus/tlaplus/blob/5a47802b5c391f59ecdd44117981f4ff8c0656ba/tlatools/org.lamport.tlatools/src/util/UniqueString.java#L205-L215), [stored and normalized membership](https://github.com/tlaplus/tlaplus/blob/5a47802b5c391f59ecdd44117981f4ff8c0656ba/tlatools/org.lamport.tlatools/src/tlc2/value/impl/ValueVec.java#L138-L189), and [checked integer behavior](https://github.com/tlaplus/tlaplus/blob/5a47802b5c391f59ecdd44117981f4ff8c0656ba/tlatools/org.lamport.tlatools/src/tlc2/module/Integers.java#L129-L191).

## Limits

1. Values are concrete and finite. Symbolic domains, closures, `EXCEPT`, and source-located diagnostics belong to the evaluator. Exact keys have an in-memory Rust collection interface. Persistent encodings and TLC fingerprints are separate work.
2. Formatting covers semantic spelling in one line. Width-sensitive layout and exact diagnostic forcing order for malformed nested values remain outside this interface. General function formatting returns a typed error when Java-specific BMP field-name classification would change its spelling.
3. Strings store Unicode scalar values. Tuple/string comparisons count UTF-16 units and return a typed error if comparison reaches a surrogate unit. Bounds that exceed TLC's signed size get a typed size error where converting or counting requires it. Binding enumeration rejects intervals ending at i32 maximum because the pinned direct iterator wraps after that endpoint.
4. The caller supplies token order. This crate has no front end to reconstruct TLC interning or decide when runtime-created text enters that order.
5. Function-domain normalization returns a typed error if native key comparisons invalidate the minimum used by TLC's insertion pass. This can happen when interval-function comparisons wrap or conversions make comparison directional.

Run `RUSTC_WRAPPER= cargo test --manifest-path crates/diodor-values/Cargo.toml`. The regression suite covers the native paths above, recursive canonicalization, and forced hash collisions. The crate has zero dependencies.
