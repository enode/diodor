use std::collections::{HashMap, HashSet};

use diodor_syntax::{
    Expr, ExprKind, Name, Span,
    module::{Declaration, Module, Visibility},
};

use crate::{
    Diagnostic, Interner, Phase,
    context::{Context, Symbol, SymbolKind},
    graph::Unit,
    syntax::children,
};

pub(crate) fn module_context(
    interner: &mut Interner,
    name: &str,
    unit: &Unit<'_>,
    global: &Context,
    contexts: &HashMap<&str, Context>,
) -> Result<Context, Diagnostic> {
    let mut context = global.duplicate();
    let (module, implied) = match unit {
        Unit::Local {
            module, implied, ..
        } => (module, *implied),
        Unit::Checker(module) => {
            interner.add(module.strings);
            for &(name, kind) in module.symbols {
                context.insert(Symbol {
                    name: name.into(),
                    kind,
                    local: false,
                });
            }
            return Ok(context);
        }
        Unit::Standard(standard) => {
            for &(name, local) in standard.symbols {
                context.insert(Symbol {
                    name: name.into(),
                    kind: SymbolKind::Operator,
                    local,
                });
            }
            return Ok(context);
        }
    };

    let named = module
        .extends
        .iter()
        .map(|name| (name.text, Some(name.span)));
    for (dependency, span) in named.chain(implied.map(|name| (name, None))) {
        context.merge(&contexts[dependency]).map_err(|symbol| {
            Diagnostic::new(
                Phase::SemanticContext,
                name,
                span,
                format!("EXTENDS changes the kind of {symbol}"),
            )
        })?;
    }

    add_declarations(interner, name, module, &mut context, contexts)?;
    Ok(context)
}

fn add_declarations(
    interner: &mut Interner,
    name: &str,
    module: &Module<'_>,
    context: &mut Context,
    contexts: &HashMap<&str, Context>,
) -> Result<(), Diagnostic> {
    let mut recursive = HashSet::new();
    for declaration in &module.declarations {
        add_declaration(
            interner,
            name,
            declaration,
            context,
            contexts,
            &mut recursive,
        )?;
    }
    if let Some(missing) = recursive.into_iter().min() {
        return Err(Diagnostic::new(
            Phase::SemanticContext,
            name,
            Some(module.end_span),
            format!("missing recursive definition for {missing}"),
        ));
    }
    Ok(())
}

fn add_declaration<'a>(
    interner: &mut Interner,
    name: &str,
    declaration: &Declaration<'a>,
    context: &mut Context,
    contexts: &HashMap<&str, Context>,
    recursive: &mut HashSet<&'a str>,
) -> Result<(), Diagnostic> {
    match declaration {
        Declaration::Constants { symbols, .. }
        | Declaration::Variables { symbols, .. }
        | Declaration::Recursive { symbols, .. } => {
            add_declared_symbols(context, name, declaration, symbols, recursive)?;
        }
        Declaration::Definition(definition) => {
            expression(interner, &definition.body);
            add_operator(
                context,
                name,
                definition.name.text,
                definition.visibility == Visibility::Local,
                definition.span,
                recursive,
            )?;
        }
        Declaration::Function {
            name: function,
            visibility,
            bounds,
            body,
            span,
            ..
        } => {
            for bound in bounds {
                expression(interner, &bound.domain);
            }
            expression(interner, body);
            add_operator(
                context,
                name,
                function.text,
                *visibility == Visibility::Local,
                *span,
                recursive,
            )?;
        }
        Declaration::Fact(fact) => {
            expression(interner, &fact.body);
            if let Some(label) = fact.label {
                add(
                    context,
                    name,
                    label.text,
                    SymbolKind::Fact,
                    false,
                    label.span,
                )?;
            }
        }
        Declaration::Instance {
            name: alias,
            module: instance,
            visibility,
            substitutions,
            span,
            ..
        } => {
            for substitution in substitutions {
                expression(interner, &substitution.value);
            }
            add_instance(
                interner,
                context,
                name,
                &contexts[instance.text],
                *alias,
                *visibility == Visibility::Local,
                *span,
            )?;
        }
    }
    Ok(())
}

fn add_declared_symbols<'a>(
    context: &mut Context,
    name: &str,
    declaration: &Declaration<'a>,
    symbols: &[diodor_syntax::module::Signature<'a>],
    recursive: &mut HashSet<&'a str>,
) -> Result<(), Diagnostic> {
    let kind = match declaration {
        Declaration::Constants { .. } => SymbolKind::Constant,
        Declaration::Variables { .. } => SymbolKind::Variable,
        _ => SymbolKind::Operator,
    };
    for signature in symbols {
        let symbol = signature.name.text;
        add(context, name, symbol, kind, false, signature.span)?;
        if kind == SymbolKind::Operator {
            recursive.insert(symbol);
        }
    }
    Ok(())
}

fn add_operator(
    context: &mut Context,
    module: &str,
    symbol: &str,
    local: bool,
    span: Span,
    recursive: &mut HashSet<&str>,
) -> Result<(), Diagnostic> {
    if !recursive.remove(symbol) {
        add(context, module, symbol, SymbolKind::Operator, local, span)?;
    }
    Ok(())
}

fn add_instance(
    interner: &mut Interner,
    context: &mut Context,
    module: &str,
    donor: &Context,
    alias: Option<Name<'_>>,
    local: bool,
    span: Span,
) -> Result<(), Diagnostic> {
    for export in donor.instance_exports() {
        let qualified;
        let symbol = if let Some(alias) = alias {
            qualified = format!("{}!{}", alias.text, export.name);
            interner.intern(&qualified);
            qualified.as_str()
        } else {
            if context
                .get(&export.name)
                .is_some_and(|old| old.kind == export.kind)
            {
                continue;
            }
            export.name.as_str()
        };
        add(context, module, symbol, export.kind, local, span)?;
    }
    if let Some(alias) = alias {
        add(
            context,
            module,
            alias.text,
            SymbolKind::Instance,
            local,
            alias.span,
        )?;
    }
    Ok(())
}

fn add(
    context: &mut Context,
    module: &str,
    name: &str,
    kind: SymbolKind,
    local: bool,
    span: Span,
) -> Result<(), Diagnostic> {
    if context.get(name).is_some() {
        return Err(Diagnostic::new(
            Phase::SemanticContext,
            module,
            Some(span),
            format!("duplicate declaration of {name}"),
        ));
    }
    context.insert(Symbol {
        name: name.into(),
        kind,
        local,
    });
    Ok(())
}

fn expression(interner: &mut Interner, expr: &Expr<'_>) {
    if let ExprKind::String(value) = &expr.kind {
        interner.intern(value);
    }
    children(expr, true, |child| expression(interner, child));
}
