use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use super::scan::scan_all_modules;
use super::{Module, ModuleStructure, parse_module, scan_module};
use crate::{Diagnostic, Lexer, Position, Span, TokenKind};

/// External standard-module names shipped with the pinned TLC 1.7.4 release.
pub const STANDARD_MODULES: &[&str] = &[
    "Bags",
    "FiniteSets",
    "Integers",
    "Naturals",
    "Randomization",
    "RealTime",
    "Reals",
    "Sequences",
    "TLC",
    "Toolbox",
];

/// A loaded local module. Returned ASTs borrow this source's owned text.
#[derive(Debug)]
pub struct ModuleSource {
    name: String,
    path: PathBuf,
    text: String,
}

impl ModuleSource {
    /// Return the name from the module header.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the path from which this module was loaded.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Borrow the complete source text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Scan the module while retaining its tokens for later body parsing.
    ///
    /// # Errors
    ///
    /// Returns the first lexical or structural diagnostic from [`scan_module`].
    pub fn scan(&self) -> Result<ModuleStructure<'_>, Diagnostic> {
        scan_module(&self.text)
    }

    /// Parse the module and its expression bodies.
    ///
    /// # Errors
    ///
    /// Returns the first scan or body diagnostic from [`parse_module`].
    pub fn parse(&self) -> Result<Module<'_>, Diagnostic> {
        parse_module(&self.text)
    }
}

/// Owns the local source text for one root and its transitive `EXTENDS` closure.
#[derive(Debug)]
pub struct SourceSet {
    modules: Vec<ModuleSource>,
    parse_order: Vec<usize>,
    standard_modules: Vec<String>,
}

impl SourceSet {
    /// Load a local root by module name and resolve each `EXTENDS` to exactly
    /// `<name>.tla` in `directory` or to an external standard name. A standard
    /// name with a local candidate is ambiguous on an import edge.
    ///
    /// Each local source must pass the structural scan. Call [`ModuleSource::parse`]
    /// on the loaded sources for strict body parsing.
    ///
    /// # Errors
    ///
    /// Returns a [`LoadError`] for an invalid root name, missing or unreadable
    /// source, structural diagnostic, header mismatch, ambiguous import, or cycle.
    pub fn load(directory: impl AsRef<Path>, root: &str) -> Result<Self, LoadError> {
        let directory = directory.as_ref();
        if !Lexer::new(root).next().is_some_and(|token| {
            token.is_ok_and(|token| token.kind == TokenKind::Identifier && token.text == root)
        }) {
            return Err(LoadError {
                path: directory.to_owned(),
                span: None,
                kind: LoadErrorKind::InvalidName {
                    name: root.to_owned(),
                },
            });
        }
        let mut loader = Loader {
            directory,
            extra_dirs: &[],
            active: Vec::new(),
            done: HashSet::new(),
            inline: HashMap::new(),
            sources: Self {
                modules: Vec::new(),
                parse_order: Vec::new(),
                standard_modules: Vec::new(),
            },
        };
        loader.visit(root, None)?;
        Ok(loader.sources)
    }

    /// Load the supplied root file and resolve its `EXTENDS` beside it.
    /// A UTF-8 filename stem, when present, must match its module header.
    ///
    /// # Errors
    ///
    /// Returns a [`LoadError`] for a missing or unreadable source, structural
    /// diagnostic, header mismatch, ambiguous import, or cycle.
    pub fn load_path(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        Self::load_path_with_dirs(path, &[])
    }

    /// Load the supplied root file and resolve its `EXTENDS` beside it,
    /// falling back to `extra_dirs` in order when a local module is not beside the root.
    ///
    /// # Errors
    ///
    /// Returns a [`LoadError`] for a missing or unreadable source, structural
    /// diagnostic, header mismatch, ambiguous import, or cycle.
    pub fn load_path_with_dirs(
        path: impl AsRef<Path>,
        extra_dirs: &[PathBuf],
    ) -> Result<Self, LoadError> {
        let path = path.as_ref();
        let directory = path.parent().unwrap_or_else(|| Path::new("."));
        let mut loader = Loader {
            directory,
            extra_dirs,
            active: Vec::new(),
            done: HashSet::new(),
            inline: HashMap::new(),
            sources: Self {
                modules: Vec::new(),
                parse_order: Vec::new(),
                standard_modules: Vec::new(),
            },
        };
        loader.read(
            path.to_owned(),
            path.file_stem().and_then(|stem| stem.to_str()),
            None,
        )?;
        Ok(loader.sources)
    }

    /// Local sources in dependency-first depth-first order, with `EXTENDS` order
    /// breaking ties and each source included once.
    #[must_use]
    pub fn modules(&self) -> &[ModuleSource] {
        &self.modules
    }

    /// Root-first discovery order, with `EXTENDS` order breaking ties.
    pub fn parse_order(&self) -> impl Iterator<Item = &ModuleSource> {
        self.parse_order.iter().map(|&index| &self.modules[index])
    }

    /// Return the loaded root module.
    ///
    /// # Panics
    ///
    /// Panics if the set contains no modules. Both public loaders guarantee
    /// that a successfully loaded set contains its root.
    #[must_use]
    pub fn root(&self) -> &ModuleSource {
        self.modules
            .last()
            .expect("a loaded source set contains its root")
    }

    /// Find a local module by its declared name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ModuleSource> {
        self.modules.iter().find(|source| source.name() == name)
    }

    /// External standard names referenced directly by any local source, in
    /// first encounter order. Their sources and symbols are supplied separately.
    #[must_use]
    pub fn standard_modules(&self) -> &[String] {
        &self.standard_modules
    }
}

/// A source loading or structural scanning error with its location.
#[derive(Debug)]
pub struct LoadError {
    /// The source containing the diagnostic, or the path of an unreadable file.
    pub path: PathBuf,
    /// The `EXTENDS` name, module header name or structural diagnostic location.
    pub span: Option<Span>,
    /// The reason loading failed.
    pub kind: LoadErrorKind,
}

/// A failure while loading or scanning a local module graph.
#[derive(Debug)]
#[non_exhaustive]
pub enum LoadErrorKind {
    /// The requested root name is an invalid module identifier.
    InvalidName {
        /// The supplied root name.
        name: String,
    },
    /// A filesystem or text decoding error.
    Io(io::Error),
    /// The expected local module file was absent.
    MissingModule {
        /// The requested module name.
        name: String,
    },
    /// An import matches both a standard module and a local file.
    AmbiguousModule {
        /// The name used on the import edge.
        name: Box<str>,
        /// The path of the conflicting local file.
        local_path: Box<Path>,
    },
    /// A local file's header disagrees with its expected module name.
    NameMismatch {
        /// The module name expected from the filename or import.
        expected: Box<str>,
        /// The module name declared in the header.
        actual: Box<str>,
    },
    /// An `EXTENDS` chain revisits a module on the active path.
    Cycle {
        /// The ordered cycle, including the repeated name at the end.
        modules: Vec<String>,
    },
    /// The source failed lexical or structural validation.
    Structure(Box<Diagnostic>),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.path.display())?;
        if let Some(span) = self.span {
            write!(f, ":{}:{}", span.start.line, span.start.column)?;
        }
        match &self.kind {
            LoadErrorKind::InvalidName { name } => write!(f, ": invalid module name {name:?}"),
            LoadErrorKind::Io(error) => write!(f, ": {error}"),
            LoadErrorKind::MissingModule { name } => write!(f, ": missing local module {name:?}"),
            LoadErrorKind::AmbiguousModule { name, local_path } => write!(
                f,
                ": module {name:?} is both standard and local ({})",
                local_path.display()
            ),
            LoadErrorKind::NameMismatch { expected, actual } => write!(
                f,
                ": expected header for module {expected:?}, found {actual:?}"
            ),
            LoadErrorKind::Cycle { modules } => {
                write!(f, ": EXTENDS cycle {}", modules.join(" -> "))
            }
            LoadErrorKind::Structure(diagnostic) => write!(f, ": {}", diagnostic.message),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            LoadErrorKind::Io(error) => Some(error),
            LoadErrorKind::Structure(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

#[derive(Clone)]
struct InlineModule {
    path: PathBuf,
    text: String,
}

fn extract_submodule_text(full_text: &str, start: Position, end_offset: usize) -> String {
    let line_start = full_text
        .get(..start.offset)
        .and_then(|prefix| prefix.rfind(['\n', '\r']))
        .map_or(0, |idx| idx + 1);
    let prefix_lines = start.line.saturating_sub(1);
    let slice = full_text.get(line_start..end_offset).unwrap_or("");
    let mut out = String::with_capacity(prefix_lines + slice.len());
    for _ in 0..prefix_lines {
        out.push('\n');
    }
    out.push_str(slice);
    out
}

struct Loader<'dir> {
    directory: &'dir Path,
    extra_dirs: &'dir [PathBuf],
    active: Vec<String>,
    done: HashSet<String>,
    inline: HashMap<String, InlineModule>,
    sources: SourceSet,
}

impl Loader<'_> {
    fn resolve_module_path(&self, name: &str) -> PathBuf {
        let filename = format!("{name}.tla");
        let primary = self.directory.join(&filename);
        if fs::symlink_metadata(&primary).is_ok() {
            return primary;
        }
        for dir in self.extra_dirs {
            let candidate = dir.join(&filename);
            if fs::symlink_metadata(&candidate).is_ok() {
                return candidate;
            }
        }
        primary
    }

    fn visit(&mut self, name: &str, from: Option<(&Path, Span)>) -> Result<(), LoadError> {
        if let Some(start) = self.active.iter().position(|current| current == name) {
            let mut modules = self.active[start..].to_vec();
            modules.push(name.to_owned());
            let (path, span) = from.expect("a cycle closes on an EXTENDS edge");
            return Err(LoadError {
                path: path.to_owned(),
                span: Some(span),
                kind: LoadErrorKind::Cycle { modules },
            });
        }
        if self.done.contains(name) {
            return Ok(());
        }
        if let Some(inline) = self.inline.get(name).cloned() {
            if let Some((importer, span)) = from
                && STANDARD_MODULES.contains(&name)
            {
                return Err(LoadError {
                    path: importer.to_owned(),
                    span: Some(span),
                    kind: LoadErrorKind::AmbiguousModule {
                        name: name.into(),
                        local_path: inline.path.into_boxed_path(),
                    },
                });
            }
            return self.load_inline(inline, name);
        }

        let path = self.resolve_module_path(name);
        if let Some((importer, span)) = from
            && STANDARD_MODULES.contains(&name)
        {
            match fs::symlink_metadata(&path) {
                Ok(_) => {
                    return Err(LoadError {
                        path: importer.to_owned(),
                        span: Some(span),
                        kind: LoadErrorKind::AmbiguousModule {
                            name: name.into(),
                            local_path: path.into_boxed_path(),
                        },
                    });
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    self.sources.standard_modules.push(name.to_owned());
                    self.done.insert(name.to_owned());
                    return Ok(());
                }
                Err(error) => {
                    return Err(LoadError {
                        path,
                        span: None,
                        kind: LoadErrorKind::Io(error),
                    });
                }
            }
        }

        self.read(path, Some(name), from)
    }

    fn load_inline(&mut self, inline: InlineModule, expected: &str) -> Result<(), LoadError> {
        let structure = scan_module(&inline.text).map_err(|diagnostic| LoadError {
            path: inline.path.clone(),
            span: Some(diagnostic.span),
            kind: LoadErrorKind::Structure(Box::new(diagnostic)),
        })?;
        self.register_scanned(inline.path, &inline.text, structure, Some(expected))
    }

    fn read(
        &mut self,
        path: PathBuf,
        expected: Option<&str>,
        from: Option<(&Path, Span)>,
    ) -> Result<(), LoadError> {
        let text = fs::read_to_string(&path).map_err(|error| {
            if let Some(name) = expected
                && error.kind() == io::ErrorKind::NotFound
            {
                let (location, span) =
                    from.map_or((path.as_path(), None), |(path, span)| (path, Some(span)));
                LoadError {
                    path: location.to_owned(),
                    span,
                    kind: LoadErrorKind::MissingModule {
                        name: name.to_owned(),
                    },
                }
            } else {
                LoadError {
                    path: path.clone(),
                    span: None,
                    kind: LoadErrorKind::Io(error),
                }
            }
        })?;
        let scanned = scan_all_modules(&text).map_err(|diagnostic| LoadError {
            path: path.clone(),
            span: Some(diagnostic.span),
            kind: LoadErrorKind::Structure(Box::new(diagnostic)),
        })?;
        let mut iter = scanned.into_iter();
        let Some((_, primary_structure)) = iter.next() else {
            return Err(LoadError {
                path,
                span: None,
                kind: LoadErrorKind::Structure(Box::new(Diagnostic::new(
                    crate::DiagnosticKind::ExpectedToken,
                    Span::point(Position::START),
                    "expected opening module dashes (---- MODULE ...)",
                ))),
            });
        };
        for (sub_start, sub_structure) in iter {
            let sub_name = sub_structure.module.name.text.to_owned();
            let end_offset = sub_structure.module.end_span.end.offset;
            self.inline.entry(sub_name).or_insert_with(|| InlineModule {
                path: path.clone(),
                text: extract_submodule_text(&text, sub_start, end_offset),
            });
        }
        self.register_scanned(path, &text, primary_structure, expected)
    }

    fn register_scanned(
        &mut self,
        path: PathBuf,
        text: &str,
        structure: ModuleStructure<'_>,
        expected: Option<&str>,
    ) -> Result<(), LoadError> {
        let ModuleStructure { module, tokens } = structure;
        let name = module.name.text;
        if let Some(expected) = expected
            && name != expected
        {
            return Err(LoadError {
                path,
                span: Some(module.name.span),
                kind: LoadErrorKind::NameMismatch {
                    expected: expected.into(),
                    actual: module.name.text.into(),
                },
            });
        }

        let discovered = self.sources.parse_order.len();
        self.sources.parse_order.push(0);
        self.active.push(name.to_owned());
        for dependency in &module.extends {
            self.visit(dependency.text, Some((&path, dependency.span)))?;
        }
        for pair in tokens.windows(2) {
            if pair[0].kind == TokenKind::Keyword(crate::Keyword::Instance)
                && pair[1].kind == TokenKind::Identifier
            {
                self.visit(pair[1].text, Some((&path, pair[1].span)))?;
            }
        }
        self.active.pop();
        self.done.insert(name.to_owned());
        self.sources.parse_order[discovered] = self.sources.modules.len();
        self.sources.modules.push(ModuleSource {
            name: name.to_owned(),
            path,
            text: text.to_owned(),
        });
        Ok(())
    }
}
