use diodor_syntax::{Expr, RecordField, Span};
use diodor_values::{Kind, RecordLayout, Value, ValueError};

const RECORD_LAYOUT_CACHE_LIMIT: usize = 1024;

fn build_record_with_cached_layout(
    fields: &[RecordField<'_>],
    values: Vec<Value>,
) -> std::result::Result<Value, ValueError> {
    let key = fields.as_ptr().addr();
    crate::worker_caches::with(|caches| {
        let mut cache = caches.record_layouts.borrow_mut();
        if let Some(layout) = cache.get(&key)
            && layout.matches(fields.iter().map(|field| field.name.text))
        {
            return Ok(Value::record_with_layout(layout, values));
        }
        let layout = RecordLayout::new(fields.iter().map(|field| field.name.text))?;
        let record = Value::record_with_layout(&layout, values);
        if cache.len() < RECORD_LAYOUT_CACHE_LIMIT {
            cache.insert(key, layout);
        }
        Ok(record)
    })
}

use crate::environment::Datum;
use crate::error::{At as _, Result};
use crate::{Run, View};

use super::Deferred;

#[derive(Clone, Debug)]
pub(crate) struct Aggregate<'ast, 'src> {
    // Native checks keys against this tuple or record and returns a slot.
    pub(super) slots: Value,
    pub(super) values: Vec<Datum<'ast, 'src>>,
}

impl<'ast, 'src> Run<'_, '_, '_, 'ast, 'src> {
    pub(crate) fn tuple(
        &mut self,
        items: &'ast [Expr<'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let values = items
            .iter()
            .map(|item| self.eval(item, view))
            .collect::<Result<Vec<_>>>()?;
        if values.iter().all(|value| matches!(value, Datum::Finite(_))) {
            let values = values
                .into_iter()
                .map(|value| value.finite(span))
                .collect::<Result<Vec<_>>>()?;
            return Ok(Value::tuple(values).at(span)?.into());
        }
        let slots = slots(values.len(), span)?;
        Ok(Deferred::Aggregate(Aggregate {
            slots: Value::tuple(slots).at(span)?,
            values,
        })
        .into())
    }

    pub(crate) fn record(
        &mut self,
        fields: &'ast [RecordField<'src>],
        span: Span,
        view: View<'_, 'ast, 'src>,
    ) -> Result<Datum<'ast, 'src>> {
        let mut finite = Vec::with_capacity(fields.len());
        let mut deferred: Option<Vec<Datum<'ast, 'src>>> = None;
        for field in fields {
            let value = self.eval(&field.value, view)?;
            if let Some(all) = &mut deferred {
                all.push(value);
            } else if let Datum::Finite(v) = value {
                finite.push(v);
            } else {
                let mut all = Vec::with_capacity(fields.len());
                all.extend(std::mem::take(&mut finite).into_iter().map(Datum::Finite));
                all.push(value);
                deferred = Some(all);
            }
        }
        if let Some(values) = deferred {
            let names = fields.iter().map(|field| field.name.text);
            let slots = slots(values.len(), span)?;
            return Ok(Deferred::Aggregate(Aggregate {
                slots: Value::record(names.zip(slots)).at(span)?,
                values,
            })
            .into());
        }
        Ok(build_record_with_cached_layout(fields, finite)
            .at(span)?
            .into())
    }

    pub(super) fn force_aggregate(
        &mut self,
        aggregate: &Aggregate<'ast, 'src>,
        span: Span,
        depth: usize,
    ) -> Result<Value> {
        let values = aggregate
            .values
            .iter()
            .cloned()
            .map(|value| self.force(value, span, depth))
            .collect::<Result<Vec<_>>>()?;
        if aggregate.slots.kind() == Kind::Tuple {
            return Value::tuple(values).at(span);
        }
        let names = aggregate
            .slots
            .entries()
            .at(span)?
            .map(|(name, _)| name.as_str().expect("record slot names").to_owned());
        Value::record(names.zip(values)).at(span)
    }
}

fn slots(len: usize, span: Span) -> Result<impl Iterator<Item = Value>> {
    let len = i32::try_from(len)
        .map_err(|_| ValueError::SizeOverflow { len: len as u64 })
        .at(span)?;
    Ok((0..len).map(Value::int))
}
