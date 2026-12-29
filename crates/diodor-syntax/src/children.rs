use crate::{
    Bound, ExceptSelector, ExceptUpdate, Expr, ExprKind, LocalDefinitionKind, QuantifierBindings,
};

impl Expr<'_> {
    /// Whether `test` holds for any direct subexpression, in source order.
    ///
    /// Binder domains, `LET` definitions, `EXCEPT` selectors and replacements all
    /// count. The walk does not track which names are bound.
    pub fn any_child<'e>(&'e self, test: &mut dyn FnMut(&'e Self) -> bool) -> bool {
        match &self.kind {
            ExprKind::Identifier(_)
            | ExprKind::StateRead { .. }
            | ExprKind::GlobalRead { .. }
            | ExprKind::Boolean(_)
            | ExprKind::Int(_)
            | ExprKind::Integer(_)
            | ExprKind::Decimal(_)
            | ExprKind::String(_)
            | ExprKind::ConstSlot { .. }
            | ExprKind::OperatorArgument(_)
            | ExprKind::At => false,
            ExprKind::Group(inner)
            | ExprKind::Prefix { operand: inner, .. }
            | ExprKind::Postfix { operand: inner, .. }
            | ExprKind::Field { target: inner, .. }
            | ExprKind::Lambda { body: inner, .. } => test(inner),
            ExprKind::Binary { left, right, .. }
            | ExprKind::FunctionSet {
                domain: left,
                range: right,
            }
            | ExprKind::Fairness {
                subscript: left,
                action: right,
                ..
            } => test(left) || test(right),
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => test(condition) || test(then_branch) || test(else_branch),
            ExprKind::Case { arms, other } => {
                arms.iter()
                    .any(|arm| test(&arm.condition) || test(&arm.value))
                    || other.as_deref().is_some_and(test)
            }
            ExprKind::Call { arguments, .. }
            | ExprKind::GlobalCall { arguments, .. }
            | ExprKind::Tuple(arguments)
            | ExprKind::Set(arguments)
            | ExprKind::CartesianProduct {
                factors: arguments, ..
            } => arguments.iter().any(test),
            _ => self.any_listed_child(test),
        }
    }

    fn any_listed_child<'e>(&'e self, test: &mut dyn FnMut(&'e Self) -> bool) -> bool {
        match &self.kind {
            ExprKind::Index {
                target: head,
                arguments,
            }
            | ExprKind::Qualified {
                qualifier: head,
                arguments,
                ..
            } => test(head) || arguments.iter().any(test),
            ExprKind::Action {
                actions, subscript, ..
            } => actions.iter().any(&mut *test) || test(subscript),
            ExprKind::Record(fields) | ExprKind::RecordSet(fields) => {
                fields.iter().any(|field| test(&field.value))
            }
            ExprKind::Junction { items, .. } => items.iter().any(|item| test(&item.operand)),
            ExprKind::Except { target, updates } => {
                test(target) || updates.iter().any(|update| any_in_update(update, test))
            }
            _ => self.any_scoped_child(test),
        }
    }

    fn any_scoped_child<'e>(&'e self, test: &mut dyn FnMut(&'e Self) -> bool) -> bool {
        match &self.kind {
            ExprKind::SetFilter { bound, predicate } => test(&bound.domain) || test(predicate),
            ExprKind::SetMap { element, bounds }
            | ExprKind::Function {
                bounds,
                body: element,
            }
            | ExprKind::Quantifier {
                bindings: QuantifierBindings::Bounded(bounds),
                body: element,
                ..
            } => any_domain(bounds, test) || test(element),
            ExprKind::Quantifier { body, .. } => test(body),
            ExprKind::Choose {
                domain, predicate, ..
            } => domain.as_deref().is_some_and(&mut *test) || test(predicate),
            ExprKind::Let { definitions, body } => {
                definitions
                    .iter()
                    .any(|definition| any_in_definition(&definition.kind, test))
                    || test(body)
            }
            _ => false,
        }
    }
}

fn any_domain<'e, 'src>(
    bounds: &'e [Bound<'src>],
    test: &mut dyn FnMut(&'e Expr<'src>) -> bool,
) -> bool {
    bounds.iter().any(|bound| test(&bound.domain))
}

fn any_in_update<'e, 'src>(
    update: &'e ExceptUpdate<'src>,
    test: &mut dyn FnMut(&'e Expr<'src>) -> bool,
) -> bool {
    update.selectors.iter().any(|selector| match selector {
        ExceptSelector::Field { .. } => false,
        ExceptSelector::Index { arguments, .. } => arguments.iter().any(&mut *test),
    }) || test(&update.value)
}

fn any_in_definition<'e, 'src>(
    definition: &'e LocalDefinitionKind<'src>,
    test: &mut dyn FnMut(&'e Expr<'src>) -> bool,
) -> bool {
    match definition {
        LocalDefinitionKind::Recursive(_) => false,
        LocalDefinitionKind::Operator { body, .. } => test(body),
        LocalDefinitionKind::Function { bounds, body, .. } => {
            any_domain(bounds, test) || test(body)
        }
        LocalDefinitionKind::Instance { substitutions, .. } => {
            substitutions.iter().any(|(_, value)| test(value))
        }
    }
}
