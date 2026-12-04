# diodor-model

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

Binds a strict TLA+ module closure to a parsed TLC configuration. `Program::check` checks declarations and assigns identities, `Program::lower` produces an `Executable` that adapts checked references to the evaluator's name registry, and `Executable::bind` binds a configuration into a `Model` that owns its configured environment. One executable can bind any number of configurations.
