use std::collections::{HashMap, HashSet};

use diodor_syntax::{
    Span,
    module::{Declaration, Module, parse_module},
};

use crate::{Diagnostic, Phase, Release, checker, pinned};

pub(crate) enum Unit<'a> {
    Local {
        source: &'a str,
        module: Box<Module<'a>>,
        /// What the release adds to the modules that it extends.
        implied: Option<&'static str>,
    },
    Standard(&'static pinned::Standard),
    Checker(&'static checker::Module),
}

#[derive(Clone, Copy)]
struct Edge<'a> {
    name: &'a str,
    span: Option<Span>,
}

impl<'a> Unit<'a> {
    fn extends(&self) -> Vec<Edge<'a>> {
        match self {
            Self::Checker(_) => Vec::new(),
            Self::Standard(standard) => standard
                .extends
                .iter()
                .map(|name| Edge { name, span: None })
                .collect(),
            Self::Local {
                module, implied, ..
            } => module
                .extends
                .iter()
                .map(|name| Edge {
                    name: name.text,
                    span: Some(name.span),
                })
                .chain(implied.map(|name| Edge { name, span: None }))
                .collect(),
        }
    }

    fn instances(&self) -> Vec<Edge<'a>> {
        match self {
            Self::Checker(module) => module
                .instances
                .iter()
                .map(|name| Edge { name, span: None })
                .collect(),
            Self::Standard(standard) => standard
                .instances
                .iter()
                .map(|name| Edge { name, span: None })
                .collect(),
            Self::Local { module, .. } => module
                .declarations
                .iter()
                .filter_map(|declaration| {
                    if let Declaration::Instance { module, .. } = declaration {
                        Some(Edge {
                            name: module.text,
                            span: Some(module.span),
                        })
                    } else {
                        None
                    }
                })
                .collect(),
        }
    }
}

pub(crate) struct Graph<'a> {
    pub(crate) units: HashMap<String, Unit<'a>>,
    pub(crate) discovery: Vec<String>,
    pub(crate) semantic: Vec<String>,
}

impl<'a> Graph<'a> {
    pub(crate) fn load(
        release: Release,
        root: &str,
        mut resolve: impl FnMut(&str) -> Option<&'a str>,
    ) -> Result<Self, Diagnostic> {
        let mut units = HashMap::new();
        let mut discovery = Vec::new();
        let mut next = Some((root.to_owned(), root.to_owned(), None));
        while let Some((name, from, span)) = next {
            let standard = pinned::standard(&name);
            let unit = match (resolve(&name), standard) {
                (Some(_), Some(_)) => {
                    return Err(Diagnostic::new(
                        Phase::Dependencies,
                        &from,
                        span,
                        format!("local source shadows pinned standard module {name}"),
                    ));
                }
                (Some(source), None) => {
                    let module = parse_module(source)
                        .map_err(|error| Diagnostic::from_syntax(&name, error))?;
                    if module.name.text != name {
                        return Err(Diagnostic::new(
                            Phase::Dependencies,
                            &name,
                            Some(module.name.span),
                            format!("source declares {}", module.name.text),
                        ));
                    }
                    Unit::Local {
                        source,
                        module: Box::new(module),
                        implied: release.trace_module().filter(|_| name == root),
                    }
                }
                (None, None) if let Some(module) = release.module(&name) => Unit::Checker(module),
                (None, Some(standard)) if name != root => Unit::Standard(standard),
                (None, _) => {
                    return Err(Diagnostic::new(
                        Phase::Dependencies,
                        &from,
                        span,
                        format!("missing supported source for {name}"),
                    ));
                }
            };
            discovery.push(name.clone());
            units.insert(name, unit);
            next = [false, true]
                .into_iter()
                .find_map(|instances| unresolved(&units, root, instances, &mut HashSet::new()));
        }
        let mut semantic = Vec::new();
        semantic_order(
            &units,
            root,
            &mut HashSet::new(),
            &mut HashSet::new(),
            &mut semantic,
        )?;
        Ok(Self {
            units,
            discovery,
            semantic,
        })
    }
}

type PendingEdge = (String, String, Option<Span>);

fn unresolved<'a>(
    units: &'a HashMap<String, Unit<'a>>,
    name: &'a str,
    instances: bool,
    visited: &mut HashSet<&'a str>,
) -> Option<PendingEdge> {
    if !visited.insert(name) {
        return None;
    }
    let unit = units.get(name)?;
    let extends = unit.extends();
    let instance_edges = unit.instances();
    let direct = if instances { &instance_edges } else { &extends };
    if let Some(edge) = direct.iter().find(|edge| !units.contains_key(edge.name)) {
        return Some((edge.name.into(), name.into(), edge.span));
    }
    extends
        .iter()
        .chain(&instance_edges)
        .find_map(|edge| unresolved(units, edge.name, instances, visited))
}

fn semantic_order<'a>(
    units: &'a HashMap<String, Unit<'a>>,
    name: &'a str,
    active: &mut HashSet<&'a str>,
    done: &mut HashSet<&'a str>,
    order: &mut Vec<String>,
) -> Result<(), Diagnostic> {
    if done.contains(name) {
        return Ok(());
    }
    active.insert(name);
    let unit = &units[name];
    for edge in unit.extends().into_iter().chain(unit.instances()) {
        if active.contains(edge.name) {
            return Err(Diagnostic::new(
                Phase::Dependencies,
                name,
                edge.span,
                format!("cyclic dependency on {}", edge.name),
            ));
        }
        semantic_order(units, edge.name, active, done, order)?;
    }
    active.remove(name);
    done.insert(name);
    order.push(name.into());
    Ok(())
}
