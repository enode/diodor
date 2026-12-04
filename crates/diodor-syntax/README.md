# diodor-syntax

Internal component of [`diodor`](https://crates.io/crates/diodor). Most users should depend on `diodor`. This crate is released in lockstep with `diodor`, so any 0.x minor release may change its API.

A span-preserving lexer and parser for TLA+ expressions and modules. `parse_expression` requires the whole input to form one expression; `parse_expression_from` leaves the next token to an enclosing grammar. Both return a typed `Expr` that borrows source spellings. Name resolution, arity, numeric bounds and `EXCEPT` validation belong to later stages.
