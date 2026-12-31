//! Which values TLC can compare without an error, whatever they hold.

use std::sync::Arc;

use crate::{IntervalFunction, MapData, MapDomain, ModelType, Repr, Value};

/// What is known about the types of several values. Any two of the values that
/// it accepted can be compared.
#[derive(Clone, Debug, Default)]
pub struct Shape(Known);

#[derive(Clone, Debug, Default)]
enum Known {
    /// Only empty sets and model values without a type, which TLC compares with
    /// everything.
    #[default]
    Nothing,
    Bool,
    Int,
    String,
    Model(char),
    Set(Box<Self>),
    /// Tuples are unequal if their lengths differ.
    Tuples(Vec<Vec<Self>>),
    /// Records are unequal if their fields differ. Values are in the order of
    /// the names, whatever the order in which a record was written.
    Records(Vec<(Arc<MapDomain>, Vec<Self>)>),
    Functions(Box<(Self, Self)>),
}

impl Shape {
    /// Add a value unless comparing it with an accepted one could fail.
    pub fn accept(&mut self, value: &Value) -> bool {
        self.0.accept(value)
    }

    /// Whether any two of the values can be compared because of their types.
    #[must_use]
    pub fn accepts_all<'v>(values: impl IntoIterator<Item = &'v Value>) -> bool {
        let mut shape = Self::default();
        values.into_iter().all(|value| shape.accept(value))
    }
}

impl Known {
    #[inline]
    fn accept(&mut self, value: &Value) -> bool {
        match (&mut *self, &value.0) {
            (Self::Int, Repr::Int(_))
            | (Self::String, Repr::String(_))
            | (Self::Bool, Repr::Bool(_)) => true,
            (_, Repr::Model(name)) if name.model_type == ModelType::Untyped => true,
            _ => self.accept_other(value),
        }
    }

    fn accept_other(&mut self, value: &Value) -> bool {
        match &value.0 {
            Repr::Bool(_) => self.unify(Self::Bool),
            Repr::Int(_) => self.unify(Self::Int),
            Repr::String(_) => self.unify(Self::String),
            Repr::Model(name) => match name.model_type {
                ModelType::Untyped => true,
                ModelType::Typed(prefix) => self.unify(Self::Model(prefix)),
            },
            Repr::Interval(_) => self
                .elements()
                .is_some_and(|elements| elements.unify(Self::Int)),
            Repr::Set(set) => self.elements().is_some_and(|elements| {
                set.elements.raw.iter().all(|value| elements.accept(value))
            }),
            Repr::Tuple(tuple) => self.accept_tuple(&tuple.elements),
            Repr::Record(record) => self.accept_record(record),
            Repr::Function(function) => self.function().is_some_and(|(keys, values)| {
                function.domain.keys.iter().all(|key| keys.accept(key))
                    && function.values.iter().all(|value| values.accept(value))
            }),
            Repr::IntervalFunction(function) => self.accept_interval_function(function),
        }
    }

    /// What the elements are, if the values can be sets.
    fn elements(&mut self) -> Option<&mut Self> {
        if matches!(self, Self::Nothing) {
            *self = Self::Set(Box::default());
        }
        match self {
            Self::Set(elements) => Some(elements),
            _ => None,
        }
    }

    fn accept_interval_function(&mut self, function: &IntervalFunction) -> bool {
        self.function().is_some_and(|(keys, values)| {
            keys.unify(Self::Int) && function.values.iter().all(|value| values.accept(value))
        })
    }

    fn accept_tuple(&mut self, items: &[Value]) -> bool {
        if matches!(self, Self::Nothing) {
            *self = Self::Tuples(Vec::new());
        }
        if let Self::Tuples(known) = self {
            let index = known.iter().position(|known| known.len() == items.len());
            let index = index.unwrap_or_else(|| {
                known.push(vec![Self::Nothing; items.len()]);
                known.len() - 1
            });
            return known[index]
                .iter_mut()
                .zip(items)
                .all(|(known, item)| known.accept(item));
        }
        matches!(self, Self::Functions(_))
            && self.function().is_some_and(|(keys, values)| {
                keys.unify(Self::Int) && items.iter().all(|item| values.accept(item))
            })
    }

    fn accept_record(&mut self, record: &MapData) -> bool {
        if matches!(self, Self::Nothing) {
            *self = Self::Records(Vec::new());
        }
        if let Self::Records(known) = self {
            let index = known
                .iter()
                .position(|(domain, _)| same_fields(domain, &record.domain));
            let index = index.unwrap_or_else(|| {
                let fields = vec![Self::Nothing; record.values.len()];
                known.push((Arc::clone(&record.domain), fields));
                known.len() - 1
            });
            return known[index]
                .1
                .iter_mut()
                .enumerate()
                .all(|(field, known)| known.accept(record.canonical_at(field).1));
        }
        matches!(self, Self::Functions(_))
            && self.function().is_some_and(|(keys, values)| {
                keys.unify(Self::String) && record.values.iter().all(|value| values.accept(value))
            })
    }

    /// The keys and the values of functions. Tuples and records become
    /// functions, whose values are of one type.
    fn function(&mut self) -> Option<(&mut Self, &mut Self)> {
        let before = match self {
            Self::Tuples(_) | Self::Records(_) => self.clone(),
            _ => Self::Nothing,
        };
        let (key, parts) = match self {
            Self::Nothing => (Self::Nothing, Vec::new()),
            Self::Tuples(known) => (
                Self::Int,
                std::mem::take(known).into_iter().flatten().collect(),
            ),
            Self::Records(known) => (
                Self::String,
                std::mem::take(known)
                    .into_iter()
                    .flat_map(|(_, fields)| fields)
                    .collect(),
            ),
            Self::Functions(function) => return Some((&mut function.0, &mut function.1)),
            _ => return None,
        };
        let mut values = Self::Nothing;
        if !parts.into_iter().all(|part| values.unify(part)) {
            // The types of the fields still tell which other values fit.
            *self = before;
            return None;
        }
        *self = Self::Functions(Box::new((key, values)));
        match self {
            Self::Functions(function) => Some((&mut function.0, &mut function.1)),
            _ => None,
        }
    }

    /// Add what is known about other values.
    fn unify(&mut self, other: Self) -> bool {
        match (&mut *self, other) {
            (_, Self::Nothing)
            | (Self::Bool, Self::Bool)
            | (Self::Int, Self::Int)
            | (Self::String, Self::String) => true,
            (Self::Nothing, other) => {
                *self = other;
                true
            }
            (Self::Model(known), Self::Model(prefix)) => *known == prefix,
            (Self::Set(known), Self::Set(other)) => known.unify(*other),
            (
                Self::Tuples(_) | Self::Records(_) | Self::Functions(_),
                mut other @ (Self::Tuples(_) | Self::Records(_) | Self::Functions(_)),
            ) => {
                let Some((other_keys, other_values)) = other.function() else {
                    return false;
                };
                let (other_keys, other_values) =
                    (std::mem::take(other_keys), std::mem::take(other_values));
                self.function().is_some_and(|(keys, values)| {
                    keys.unify(other_keys) && values.unify(other_values)
                })
            }
            _ => false,
        }
    }
}

pub(crate) fn same_fields(left: &Arc<MapDomain>, right: &Arc<MapDomain>) -> bool {
    Arc::ptr_eq(left, right)
        || (left.len() == right.len()
            && (0..left.len()).all(|field| {
                let name = |domain: &MapDomain| domain.canonical_idx(field);
                left.keys[name(left)].as_str() == right.keys[name(right)].as_str()
            }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(values: &[Value]) -> bool {
        Shape::accepts_all(values)
    }

    fn tuple(items: impl IntoIterator<Item = Value>) -> Value {
        Value::tuple(items).expect("tuple")
    }

    #[test]
    fn sees_types_inside_values() {
        let (one, a) = (Value::int(1), Value::string("a"));
        let set = |value: &Value| Value::set([value.clone()]);
        assert!(all(&[one.clone(), Value::model("m"), Value::int(2)]));
        assert!(!all(&[one.clone(), Value::model("m"), a.clone()]));
        assert!(!all(&[set(&one), Value::empty_set(), set(&a)]));
        assert!(!all(&[Value::interval(1, 3), set(&a)]));
        assert!(!all(&[tuple([one.clone()]), tuple([a.clone()])]));
        assert!(all(&[
            tuple([one.clone()]),
            tuple([a.clone(), one.clone()])
        ]));
        assert!(!all(&[Value::model("a_1"), Value::model("b_1")]));
        assert!(all(&[Value::model("a_1"), Value::model("a_2")]));
        let record =
            |name: &str, value: &Value| Value::record([(name, value.clone())]).expect("record");
        assert!(!all(&[record("x", &one), record("x", &a)]));
        assert!(all(&[record("x", &one), record("y", &a)]));
        let pair = |first: (&str, &Value), second: (&str, &Value)| {
            let fields = [first, second].map(|(name, value)| (name, value.clone()));
            Value::record(fields).expect("record")
        };
        let written = pair(("x", &one), ("y", &one));
        assert!(all(&[written.clone(), pair(("y", &one), ("x", &one))]));
        assert!(!all(&[written, pair(("y", &a), ("x", &one))]));
        let function = Value::function([(Value::int(3), one.clone())]).expect("function");
        assert!(all(&[tuple([one.clone()]), function.clone()]));
        assert!(!all(&[tuple([a]), function.clone()]));
        assert!(!all(&[record("x", &one), function]));
    }
}
