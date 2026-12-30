use std::collections::BTreeMap;

use diodor_syntax::{
    Bound, ExceptSelector, Expr, ExprKind as E, LocalDefinitionKind, Operator, QuantifierBindings,
    TokenKind as T, lex,
    module::{Declaration, Module},
};

use crate::{Diagnostic, Interner, Phase};

pub(crate) fn intern_module(
    interner: &mut Interner,
    source: &str,
    module: &Module<'_>,
    classes: impl IntoIterator<Item = &'static str>,
) -> Result<(), Diagnostic> {
    let tokens = lex(source).map_err(|error| Diagnostic::from_syntax(module.name.text, error))?;
    let header = source
        .get(tokens[0].span.start.offset..tokens[1].span.end.offset)
        .expect("module header tokens have valid source offsets");
    interner.intern(header);
    interner.intern(module.name.text);
    interner.intern(tokens[3].text);
    for class in classes {
        interner.intern(class);
    }

    let mut events = SyntaxEvents::default();
    for declaration in &module.declarations {
        match declaration {
            Declaration::Definition(definition) => events.expression(&definition.body),
            Declaration::Function { bounds, body, .. } => {
                events.bounds(bounds);
                events.expression(body);
            }
            Declaration::Fact(fact) => events.expression(&fact.body),
            Declaration::Instance { substitutions, .. } => {
                for substitution in substitutions {
                    events.expression(&substitution.value);
                }
            }
            _ => {}
        }
    }

    let mut delayed = events.delayed.into_iter().peekable();
    for token in tokens
        .into_iter()
        .skip(4)
        .filter(|token| token.kind != T::Eof)
    {
        while let Some((_, spellings)) =
            delayed.next_if(|(offset, _)| *offset <= token.span.start.offset)
        {
            for spelling in spellings {
                interner.intern(&spelling);
            }
        }
        if token.kind == T::Decimal {
            let (whole, fraction) = token.text.split_once('.').expect("decimal token");
            if whole.is_empty() {
                return Err(Diagnostic::new(
                    Phase::Syntax,
                    module.name.text,
                    Some(token.span),
                    "a SANY decimal needs digits before the dot",
                ));
            }
            interner.add(&[whole, ".", fraction]);
        } else {
            interner.intern(token.text);
        }
        if let Some(decoded) = events.strings.get(&token.span.start.offset) {
            interner.intern(decoded);
        }
    }
    debug_assert!(delayed.next().is_none(), "unconsumed syntax events");
    Ok(())
}

#[derive(Default)]
struct SyntaxEvents {
    delayed: BTreeMap<usize, Vec<String>>,
    strings: BTreeMap<usize, String>,
}

struct PendingOperator<'a> {
    operator: Operator<'a>,
    end: usize,
    prefix: bool,
}

impl SyntaxEvents {
    fn at(&mut self, offset: usize, spelling: impl Into<String>) {
        self.delayed
            .entry(offset)
            .or_default()
            .push(spelling.into());
    }

    fn expression(&mut self, expression: &Expr<'_>) {
        let mut operators = Vec::new();
        self.stack(expression, &mut operators);
        // SANY queries the spelling before testing precedence, including
        // when the query finds no mixfix operator. The parsed tree tells us
        // which pending operators reduce before the incoming infix.
        let mut pending: Vec<PendingOperator<'_>> = Vec::new();
        for next in operators {
            if !next.prefix {
                while let Some(top) = pending.last() {
                    self.mixfix(next.operator.span.end.offset, top);
                    if top.end > next.operator.span.start.offset {
                        break;
                    }
                    pending.pop();
                }
            }
            pending.push(next);
        }
        let end = expression.span.end.offset;
        self.at(end, "$$_void");
        for operator in pending.iter().rev() {
            self.mixfix(end, operator);
        }
    }

    fn mixfix(&mut self, offset: usize, operator: &PendingOperator<'_>) {
        if !operator.prefix {
            self.at(offset, format!("{}.", canonical(operator.operator)));
        }
    }

    fn stack<'a>(&mut self, expression: &Expr<'a>, operators: &mut Vec<PendingOperator<'a>>) {
        match &expression.kind {
            E::Binary {
                left,
                operator,
                right,
            } => {
                self.stack(left, operators);
                operators.push(PendingOperator {
                    operator: *operator,
                    end: expression.span.end.offset,
                    prefix: false,
                });
                self.stack(right, operators);
            }
            E::CartesianProduct {
                factors,
                operators: product_ops,
            } => {
                for (i, factor) in factors.iter().enumerate() {
                    if i > 0 {
                        operators.push(PendingOperator {
                            operator: product_ops[i - 1],
                            end: factor.span.end.offset,
                            prefix: false,
                        });
                    }
                    self.stack(factor, operators);
                }
            }
            E::Prefix { operator, operand } => {
                operators.push(PendingOperator {
                    operator: *operator,
                    end: expression.span.end.offset,
                    prefix: true,
                });
                self.stack(operand, operators);
            }
            E::Postfix { operand, .. } => self.stack(operand, operators),
            E::Index { target, arguments } => {
                self.stack(target, operators);
                for argument in arguments {
                    self.expression(argument);
                }
            }
            E::Field { target, .. } => self.stack(target, operators),
            E::String(decoded) => {
                self.strings
                    .insert(expression.span.start.offset, format!("\"{decoded}\""));
            }
            _ => children(expression, false, |child| self.expression(child)),
        }
    }

    fn bounds(&mut self, bounds: &[Bound<'_>]) {
        for bound in bounds {
            self.expression(&bound.domain);
        }
    }
}

fn canonical(operator: Operator<'_>) -> &str {
    match operator.text {
        r"/\" => r"\land",
        r"\/" => r"\lor",
        "#" => "/=",
        "<=" | "=<" => r"\leq",
        ">=" => r"\geq",
        "<=>" => r"\equiv",
        r"\cap" => r"\intersect",
        r"\cup" => r"\union",
        r"\X" => r"\times",
        r"\circ" => r"\o",
        r"\mod" => "%",
        other => other,
    }
}

/// Visit immediate expression children in source order, except for constructs
/// where the semantic generator explicitly processes bindings before a body.
pub(crate) fn children<'a, 'src>(
    expression: &'a Expr<'src>,
    semantic: bool,
    mut visit: impl FnMut(&'a Expr<'src>),
) {
    match &expression.kind {
        E::Group(inner)
        | E::Prefix { operand: inner, .. }
        | E::Postfix { operand: inner, .. }
        | E::Field { target: inner, .. }
        | E::Lambda { body: inner, .. } => visit(inner),
        E::Tuple(expressions)
        | E::Set(expressions)
        | E::CartesianProduct {
            factors: expressions,
            ..
        }
        | E::Call {
            arguments: expressions,
            ..
        }
        | E::GlobalCall {
            arguments: expressions,
            ..
        } => expressions.iter().for_each(visit),
        E::Binary { left, right, .. } => {
            visit(left);
            visit(right);
        }
        E::SetFilter { bound, predicate } => {
            visit(&bound.domain);
            visit(predicate);
        }
        E::SetMap {
            element,
            bounds: domains,
        } => {
            if semantic {
                visit_bounds(domains, &mut visit);
                visit(element);
            } else {
                visit(element);
                visit_bounds(domains, &mut visit);
            }
        }
        E::Record(fields) | E::RecordSet(fields) => {
            for field in fields {
                visit(&field.value);
            }
        }
        E::Function {
            bounds: domains,
            body,
        } => {
            visit_bounds(domains, &mut visit);
            visit(body);
        }
        E::Except { target, updates } => {
            visit(target);
            visit_except_updates(updates, &mut visit);
        }
        _ => visit_scoped_children(&expression.kind, visit),
    }
}

fn visit_except_updates<'a, 'src>(
    updates: &'a [diodor_syntax::ExceptUpdate<'src>],
    visit: &mut impl FnMut(&'a Expr<'src>),
) {
    for update in updates {
        for selector in &update.selectors {
            if let ExceptSelector::Index { arguments, .. } = selector {
                arguments.iter().for_each(&mut *visit);
            }
        }
        visit(&update.value);
    }
}

fn visit_bounds<'a, 'src>(bounds: &'a [Bound<'src>], visit: &mut impl FnMut(&'a Expr<'src>)) {
    for bound in bounds {
        visit(&bound.domain);
    }
}

fn visit_let_definitions<'a, 'src>(
    definitions: &'a [diodor_syntax::LocalDefinition<'src>],
    visit: &mut impl FnMut(&'a Expr<'src>),
) {
    for definition in definitions {
        match &definition.kind {
            LocalDefinitionKind::Operator { body, .. } => visit(body),
            LocalDefinitionKind::Function {
                bounds: domains,
                body,
                ..
            } => {
                visit_bounds(domains, visit);
                visit(body);
            }
            LocalDefinitionKind::Recursive(_) => {}
            LocalDefinitionKind::Instance { substitutions, .. } => {
                for (_, value) in substitutions {
                    visit(value);
                }
            }
        }
    }
}

fn visit_scoped_children<'a, 'src>(kind: &'a E<'src>, mut visit: impl FnMut(&'a Expr<'src>)) {
    match kind {
        E::FunctionSet { domain, range } => {
            visit(domain);
            visit(range);
        }
        E::Index { target, arguments } => {
            visit(target);
            arguments.iter().for_each(visit);
        }
        E::If {
            condition,
            then_branch,
            else_branch,
        } => {
            visit(condition);
            visit(then_branch);
            visit(else_branch);
        }
        E::Case { arms, other } => {
            for arm in arms {
                visit(&arm.condition);
                visit(&arm.value);
            }
            if let Some(other) = other {
                visit(other);
            }
        }
        E::Quantifier { bindings, body, .. } => {
            if let QuantifierBindings::Bounded(domains) = bindings {
                visit_bounds(domains, &mut visit);
            }
            visit(body);
        }
        E::Choose {
            domain, predicate, ..
        } => {
            if let Some(domain) = domain {
                visit(domain);
            }
            visit(predicate);
        }
        E::Let { definitions, body } => {
            visit_let_definitions(definitions, &mut visit);
            visit(body);
        }
        E::Action {
            actions, subscript, ..
        } => {
            actions.iter().for_each(&mut visit);
            visit(subscript);
        }
        E::Fairness {
            subscript, action, ..
        } => {
            visit(subscript);
            visit(action);
        }
        E::Junction { items, .. } => {
            for item in items {
                visit(&item.operand);
            }
        }
        _ => {}
    }
}
