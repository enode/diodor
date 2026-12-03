use std::io::Write;
use std::path::Path;

use diodor_model::{DeclarationKind, Level, Program, SourceSet, parse_sources};
use diodor_syntax::module::LoadErrorKind;
use serde::Serialize;

use crate::args::InspectRequest;
use crate::{InputFile, RunError, require_file};

pub(crate) const HELP: &str = "\
Usage:
  diodor inspect [options] <root>

Parse and statically check a TLA+ module and report its root metadata,
state variables, constants, and visible definitions with their TLA+ levels.

Options:
  --json                         Emit machine-readable JSON
  -I, --library DIR              Additional module search directory (repeatable)
  -h, --help                     Show this help

Level values match SANY: 0 = Constant, 1 = State, 2 = Action, 3 = Temporal.

Exit codes:
  0     Success
  1     I/O error (missing file or write failure)
  2     Invalid command-line arguments
  3     Unsupported syntax
  150   Parse or semantic error
";

#[derive(Serialize)]
struct InspectOutput<'a> {
    module: &'a str,
    variables: Vec<&'a str>,
    constants: Vec<&'a str>,
    definitions: Vec<DefinitionInfo<'a>>,
}

#[derive(Serialize)]
struct DefinitionInfo<'a> {
    name: &'a str,
    kind: &'static str,
    arity: usize,
    level: u8,
    module: &'a str,
}

const fn level_code(level: Level) -> u8 {
    match level {
        Level::Constant => 0,
        Level::State => 1,
        Level::Action => 2,
        Level::Temporal => 3,
    }
}

pub(crate) fn execute(request: &InspectRequest, stdout: &mut impl Write) -> Result<u8, RunError> {
    let root = Path::new(".").join(&request.root);
    require_file(InputFile::Root, &root)?;

    let sources = match SourceSet::load_path_with_dirs(&root, &request.library_dirs) {
        Ok(sources) => sources,
        Err(error) => {
            let code = match &error.kind {
                LoadErrorKind::Io(_) => 1,
                LoadErrorKind::Structure(diagnostic) => {
                    crate::check::syntax_status(diagnostic.kind)
                }
                _ => 150,
            };
            writeln!(stdout, "Error: {error}")?;
            return Ok(code);
        }
    };
    let modules = match parse_sources(&sources) {
        Ok(modules) => modules,
        Err(error) => {
            writeln!(stdout, "Error: {error}")?;
            return Ok(crate::check::syntax_status(error.diagnostic.kind));
        }
    };
    let program = match Program::check(sources.root().name(), &modules) {
        Ok(program) => program,
        Err(error) => {
            writeln!(stdout, "Error: {error}")?;
            return Ok(150);
        }
    };
    let executable = match program.lower() {
        Ok(executable) => executable,
        Err(error) => {
            writeln!(stdout, "Error: {error}")?;
            return Ok(150);
        }
    };
    let levels = match executable.declaration_levels() {
        Ok(levels) => levels,
        Err(error) => {
            writeln!(stdout, "Error: {error}")?;
            return Ok(150);
        }
    };

    let output = build_output(&program, &levels);
    if request.json {
        serde_json::to_writer(&mut *stdout, &output)
            .map_err(|error| RunError::Stdout(std::io::Error::other(error)))?;
        writeln!(stdout)?;
    } else {
        write_text(&output, stdout)?;
    }
    Ok(0)
}

fn build_output<'src>(program: &Program<'_, 'src>, levels: &[Level]) -> InspectOutput<'src> {
    let root = program.root();
    let mut variables = Vec::new();
    let mut constants = Vec::new();
    let mut definitions = Vec::new();

    for (decl, &level) in program.declarations().iter().zip(levels) {
        let Some(name) = decl.name else {
            continue;
        };
        if program.lookup(root, name) != Some(decl.id) {
            continue;
        }
        let kind = match decl.kind {
            DeclarationKind::Variable => {
                variables.push(name);
                "variable"
            }
            DeclarationKind::Constant => {
                constants.push(name);
                "constant"
            }
            DeclarationKind::Operator => "operator",
            DeclarationKind::Assumption | DeclarationKind::Theorem | DeclarationKind::Standard => {
                continue;
            }
        };
        definitions.push(DefinitionInfo {
            name,
            kind,
            arity: decl.arity,
            level: level_code(level),
            module: decl.module,
        });
    }

    InspectOutput {
        module: root,
        variables,
        constants,
        definitions,
    }
}

fn write_text(output: &InspectOutput<'_>, stdout: &mut impl Write) -> Result<(), RunError> {
    writeln!(stdout, "module: {}", output.module)?;
    writeln!(stdout, "variables: {}", output.variables.join(", "))?;
    writeln!(stdout, "constants: {}", output.constants.join(", "))?;
    for def in &output.definitions {
        writeln!(
            stdout,
            "  {} {} (arity {}, level {}, module {})",
            def.kind, def.name, def.arity, def.level, def.module
        )?;
    }
    Ok(())
}
