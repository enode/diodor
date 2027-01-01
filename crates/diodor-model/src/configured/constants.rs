//! Values of the constant definitions, which are evaluated once.

use std::collections::BTreeSet;

use diodor_eval::{Context, Evaluator, ValueFrame};
use diodor_syntax::{Bound, Expr, ExprKind, OperatorKind, QuantifierBindings};
use diodor_values::Native;

use super::{BehaviorSelection, Model};
use crate::level::{Analyzer, Level};
use crate::program::{Declaration, DeclarationId, DeclarationKind};

const WORK_LIMIT: usize = 4_096;
/// The same for a filter that a variable can hold.
const HELD_WORK_LIMIT: usize = 1 << 20;

impl<'a, 'p, 'ast, 'src> Model<'a, 'p, 'ast, 'src> {
    pub(super) fn cache_pure_constant_definitions(&mut self, native: Native<'_>) {
        let program = self.executable.program();
        let empty = ValueFrame::new();
        let mut analyzer = Analyzer::new(self.executable, &self.bindings);
        let held = self.held_constants(&mut analyzer);
        let mut cached = Vec::new();
        // The others can read the held ones.
        let (first, rest): (Vec<_>, Vec<_>) = program
            .declarations()
            .iter()
            .partition(|declaration| held.contains(&declaration.id));
        for declaration in first.into_iter().chain(rest) {
            let id = declaration.id;
            if !self.is_foldable(declaration)
                || analyzer.definition(id).ok() != Some(Level::Constant)
            {
                continue;
            }
            let Some(body) = self.executable.body(id) else {
                continue;
            };
            let is_held = held.contains(&id);
            let limit = if is_held && matches!(ungroup(body).kind, ExprKind::SetFilter { .. }) {
                HELD_WORK_LIMIT
            } else {
                WORK_LIMIT
            };
            let mut folder = Evaluator::new(native).with_work_limit(limit);
            let context = Context::new(&self.environment, &empty);
            let Ok(value) = folder.evaluate(body, context) else {
                continue;
            };
            if !folder.effects().is_empty() {
                continue;
            }
            if is_held {
                self.environment
                    .cache_value(declaration.key.clone(), value.stored());
            } else {
                cached.push((declaration.key.clone(), value));
            }
        }
        drop(analyzer);
        for (key, value) in cached {
            self.environment.cache_value(key, value);
        }
    }

    /// The declarations that the configuration selects, and those that they use.
    fn used_declarations(&self) -> BTreeSet<DeclarationId> {
        let behavior = match &self.behavior.selected {
            BehaviorSelection::InitNext { init, next } => vec![init, next],
            BehaviorSelection::Specification(specification) => vec![specification],
            BehaviorSelection::None => Vec::new(),
        };
        let mut pending: Vec<_> = behavior
            .into_iter()
            .chain(&self.constraints)
            .chain(&self.action_constraints)
            .chain(&self.invariants)
            .chain(self.properties.iter().map(|property| &property.selected))
            .chain(&self.symmetry)
            .chain(&self.view)
            .chain(&self.alias)
            .chain(&self.postcondition)
            .map(|selection| selection.declaration)
            .chain(self.assumptions.iter().map(|assumption| assumption.owner))
            .collect();
        let mut used = BTreeSet::new();
        while let Some(id) = pending.pop() {
            if let Some(id) = self.effective_declaration(id)
                && used.insert(id)
            {
                pending.extend(self.executable.dependencies[id.0].iter().copied());
            }
        }
        used
    }

    fn is_foldable(&self, declaration: &Declaration<'ast, 'src>) -> bool {
        let id = declaration.id;
        let requirements = self.startup_requirements(id);
        declaration.kind == DeclarationKind::Operator
            && declaration.arity == 0
            && self.effective_declaration(id) == Some(id)
            && self.cached_definition(id).is_none()
            && !self.startup_selects(id)
            && !(requirements.effects || requirements.constructs || requirements.state_reference)
    }

    /// The constants that are used for more than testing an item or reading
    /// their elements. TLC evaluates a constant once and lists a filter when it
    /// compares or stores it, so if a variable holds such a constant, the
    /// constant is listed as well.
    fn held_constants(
        &self,
        analyzer: &mut Analyzer<'_, 'a, 'p, 'ast, 'src>,
    ) -> BTreeSet<DeclarationId> {
        let mut held = BTreeSet::new();
        let mut parts = Vec::new();
        let used = self.used_declarations();
        for declaration in self.executable.program().declarations() {
            if !used.contains(&declaration.id) {
                continue;
            }
            let Some(body) = self.executable.body(declaration.id) else {
                continue;
            };
            let is_constant = declaration.arity == 0
                && analyzer.definition(declaration.id).ok() == Some(Level::Constant);
            uses(body, false, &mut |name| {
                let id = self.executable.reference(name);
                if let Some(id) = id.and_then(|id| self.effective_declaration(id)) {
                    if is_constant {
                        parts.push((declaration.id, id));
                    } else {
                        held.insert(id);
                    }
                }
            });
        }
        // `D == C` and `C` are the same set.
        let mut before = usize::MAX;
        while held.len() != before {
            before = held.len();
            for &(whole, part) in &parts {
                if held.contains(&whole) || held.contains(&part) {
                    held.extend([whole, part]);
                }
            }
        }
        held
    }
}

fn ungroup<'e, 'src>(mut expr: &'e Expr<'src>) -> &'e Expr<'src> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}

/// Visit each name in `expr` that is not only tested. The set itself is only
/// tested if `is_tested`.
fn uses<'src>(expr: &Expr<'src>, is_tested: bool, visit: &mut dyn FnMut(&'src str)) {
    use OperatorKind::{In, Intersect, NotIn, SetDifference, SubsetEqual, Union};
    if let Some((bounds, body)) = readers(expr) {
        for bound in bounds {
            uses(&bound.domain, true, visit);
        }
        return uses(body, false, visit);
    }
    match &expr.kind {
        ExprKind::Identifier(name) | ExprKind::GlobalRead { name, .. } => {
            if !is_tested {
                visit(name);
            }
        }
        ExprKind::Group(inner) => uses(inner, is_tested, visit),
        ExprKind::Binary {
            left,
            operator,
            right,
        } if matches!(operator.kind, In | NotIn | SubsetEqual) => {
            uses(left, false, visit);
            uses(right, true, visit);
        }
        ExprKind::Binary { operator, .. }
            if matches!(operator.kind, Union | Intersect | SetDifference) =>
        {
            // TLC reads the elements of `C \ S`, but `C \cup {}` is `C`.
            each_child(expr, is_tested || operator.kind != Union, visit);
        }
        ExprKind::CartesianProduct { .. }
        | ExprKind::RecordSet(_)
        | ExprKind::FunctionSet { .. } => each_child(expr, is_tested, visit),
        ExprKind::Choose {
            domain: Some(domain),
            predicate,
            ..
        } => {
            uses(domain, true, visit);
            uses(predicate, false, visit);
        }
        _ => each_child(expr, false, visit),
    }
}

fn each_child<'src>(expr: &Expr<'src>, is_tested: bool, visit: &mut dyn FnMut(&'src str)) {
    expr.any_child(&mut |child| {
        uses(child, is_tested, visit);
        false
    });
}

/// The bounds whose elements an expression reads, and its body.
fn readers<'e, 'src>(expr: &'e Expr<'src>) -> Option<(&'e [Bound<'src>], &'e Expr<'src>)> {
    match &expr.kind {
        ExprKind::Quantifier {
            bindings: QuantifierBindings::Bounded(bounds),
            body,
            ..
        }
        | ExprKind::SetMap {
            element: body,
            bounds,
        } => Some((bounds, body)),
        ExprKind::SetFilter { bound, predicate } => {
            Some((std::slice::from_ref(&**bound), predicate))
        }
        _ => None,
    }
}
