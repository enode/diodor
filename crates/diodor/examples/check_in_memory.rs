//! Model-check an in-memory TLA+ specification using the `diodor` library facade.

use std::error::Error;
use std::io::{self, Write as _};

use diodor::{CheckOptions, CheckStatus, Sources, Workers, check};

const SPEC: &str = "\
---- MODULE Counter ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 4
Safe == x \\in 0..3
====
";

const CFG: &str = "\
INIT Init
NEXT Next
INVARIANT Safe
";

fn main() -> Result<(), Box<dyn Error>> {
    let sources = Sources::from_modules("Counter", [("Counter", SPEC)]);
    let options = CheckOptions::new().workers(Workers::Auto);
    let report = check(&sources, CFG, &options)?;

    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "status={:?} distinct={} generated={} depth={:?}",
        report.status, report.distinct_states, report.generated_states, report.depth
    )?;
    if report.status != CheckStatus::Satisfied {
        return Err("expected specification to be satisfied".into());
    }
    Ok(())
}
