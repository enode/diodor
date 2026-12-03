use diodor_syntax::{Name, Span};
use diodor_values::Value;

use crate::environment::Binding;
use crate::error::Result;
use crate::{ErrorKind, EvalError};

pub(super) enum Pattern<'ast, 'src> {
    Name(Name<'src>),
    Tuple(&'ast [Name<'src>], Span),
}

impl<'ast, 'src> Pattern<'ast, 'src> {
    pub(super) fn validate(&self, value: &Value) -> Result<()> {
        if let Self::Tuple(names, span) = self
            && value
                .as_tuple()
                .is_none_or(|items| items.len() != names.len())
        {
            return Err(EvalError::new(
                *span,
                ErrorKind::Unsupported("tuple binder requires a tuple of matching length"),
            ));
        }
        Ok(())
    }

    pub(super) fn bindings<'a>(
        &'a self,
        value: &'a Value,
    ) -> impl Iterator<Item = (&'src str, Binding<'ast, 'src>)> + 'a {
        let (names, values) = match self {
            Self::Name(name) => (std::slice::from_ref(name), std::slice::from_ref(value)),
            Self::Tuple(names, _) => (*names, value.as_tuple().expect("validated tuple binder")),
        };
        names
            .iter()
            .zip(values)
            .map(|(name, value)| (name.text, Binding::Value(value.clone())))
    }
}
