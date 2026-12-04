# diodor-temporal

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

Finite temporal checking over a caller-supplied, concrete admitted graph. The caller supplies legal stutters, atom truth values and concrete fairness facts. `Graph::new` validates and packs the graph, `check` decides the instantiated property through tableau construction and SCC decomposition, and `verify_lasso` attributes property truth and fairness on a concrete witness.
