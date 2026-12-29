//! Parameter binding for the antecedent prefilter.
//!
//! The prefilter maps names to unevaluated expressions without their scopes, so
//! it must not rebind a name that a live expression still refers to.

use diodor_syntax::module::Signature;
use diodor_syntax::{Expr, ExprKind};

use super::super::flatten::may_mention;
use super::antecedent_analyze::AntecedentAnalyzer;

fn is_name(expr: &Expr<'_>, name: &str) -> bool {
    matches!(expr.kind, ExprKind::Identifier(read) if read == name)
}

impl<'m, 'p> AntecedentAnalyzer<'m, 'p, '_> {
    /// Bind `params` to `arguments` as the caller sees them. Returns `false` and
    /// binds nothing when a live expression would change its meaning.
    pub(super) fn bind_params(
        &mut self,
        params: &'m [Signature<'p>],
        arguments: &'m [Expr<'p>],
    ) -> bool {
        let bound: Vec<_> = params
            .iter()
            .zip(arguments)
            .map(|(formal, argument)| (formal.name.text, self.resolve_ident(argument)))
            .collect();
        let rebinds = |name: &str| bound.iter().any(|&(param, _)| param == name);
        let kept = self
            .param_exprs
            .iter()
            .filter(|(name, _)| !rebinds(name))
            .chain(&self.local_defs)
            .map(|(&name, &value)| (name, value));
        let captured = kept.chain(bound.iter().copied()).any(|(name, value)| {
            bound.iter().any(|&(param, _)| {
                may_mention(value, param) && !(name == param && is_name(value, param))
            })
        });
        if captured {
            return false;
        }
        self.param_exprs.extend(bound);
        true
    }

    /// Whether a new local definition of `name` would hide a parameter or change
    /// an expression that is already bound.
    pub(super) fn name_is_live(&self, name: &str) -> bool {
        self.param_exprs.contains_key(name)
            || self
                .param_exprs
                .values()
                .chain(self.local_defs.values())
                .any(|value| may_mention(value, name))
    }
}
