use std::sync::Arc;

use diodor_model::{DeclarationKind, Model};
use diodor_syntax::{Expr, ExprKind, OperatorKind};
use diodor_values::{Enumeration, Kind, Native, Value};

use super::compile::{
    as_binary, compile_set_minus, expand_small_spec, is_standard_boolean, is_standard_sequences_op,
    merge_finite_union, merge_record_set_union,
};
use super::{ConstFuncDomain, ConstSetSpec};

pub(super) const MAX_CONST_SET_DEPTH: usize = 16;
pub(super) const MAX_CONST_FINITE_ELEMS: usize = 32;

impl ConstSetSpec {
    pub(super) fn scalar_union_kind(&self) -> Option<Kind> {
        match self {
            Self::Bool => Some(Kind::Bool),
            Self::IntRange { .. } => Some(Kind::Int),
            Self::Finite(elems) => elems
                .first()
                .map(Value::kind)
                .filter(|k| matches!(k, Kind::Int | Kind::String | Kind::Bool)),
            Self::ScalarUnion { kind, .. } => Some(*kind),
            Self::RecordSet(_)
            | Self::RecordSetUnion(_)
            | Self::FuncSet { .. }
            | Self::Subset(_)
            | Self::Seq(_)
            | Self::CartesianProduct(_)
            | Self::GeneralUnion { .. } => None,
        }
    }

    pub(super) fn supports_general_union(&self) -> bool {
        match self {
            Self::CartesianProduct(_) | Self::GeneralUnion { .. } => true,
            Self::Finite(elems) => elems
                .first()
                .is_none_or(|e| matches!(e.kind(), Kind::Tuple | Kind::Model)),
            _ => false,
        }
    }

    pub(super) const fn is_empty_finite(&self) -> bool {
        matches!(self, Self::Finite(elems) if elems.is_empty())
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TotalElemShape {
    Int,
    Bool,
    TupleOfInt,
    TupleOfBool,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TotalShape {
    Atom(TotalElemShape),
    EmptySet,
    SetOf(TotalElemShape),
}

#[inline]
fn total_elem_shape(val: &Value) -> Option<TotalElemShape> {
    match val.kind() {
        Kind::Int => Some(TotalElemShape::Int),
        Kind::Bool => Some(TotalElemShape::Bool),
        Kind::Tuple => {
            let elems = val.as_tuple()?;
            let first = elems.first()?;
            match first.kind() {
                Kind::Int if elems[1..].iter().all(|e| e.kind() == Kind::Int) => {
                    Some(TotalElemShape::TupleOfInt)
                }
                Kind::Bool if elems[1..].iter().all(|e| e.kind() == Kind::Bool) => {
                    Some(TotalElemShape::TupleOfBool)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline]
fn total_shape(val: &Value) -> Option<TotalShape> {
    if let Some(atom) = total_elem_shape(val) {
        return Some(TotalShape::Atom(atom));
    }
    let raw = val.explicit_set_raw()?;
    if raw.is_empty() {
        return Some(TotalShape::EmptySet);
    }
    if i32::try_from(raw.len()).is_err() {
        return None;
    }
    let first = total_elem_shape(&raw[0])?;
    raw[1..]
        .iter()
        .all(|e| total_elem_shape(e) == Some(first))
        .then_some(TotalShape::SetOf(first))
}

#[inline]
fn proved_not_in_explicit_total_set(
    raw: &[Value],
    elem: &Value,
    elem_shape: TotalShape,
    native: Native<'_>,
) -> Option<bool> {
    if i32::try_from(raw.len()).is_err() {
        return None;
    }
    let elem_hash = diodor_values::fast_hash_value(elem);
    let mut set_inner = match elem_shape {
        TotalShape::SetOf(inner) => Some(inner),
        TotalShape::Atom(_) | TotalShape::EmptySet => None,
    };
    for member in raw {
        let member_shape = total_shape(member)?;
        match (elem_shape, member_shape) {
            (TotalShape::Atom(a), TotalShape::Atom(b)) if a == b => {}
            (TotalShape::EmptySet | TotalShape::SetOf(_), TotalShape::EmptySet) => {}
            (TotalShape::EmptySet | TotalShape::SetOf(_), TotalShape::SetOf(inner)) => {
                if let Some(expected) = set_inner {
                    if inner != expected {
                        return None;
                    }
                } else {
                    set_inner = Some(inner);
                }
            }
            _ => return None,
        }
        if diodor_values::fast_hash_value(member) == elem_hash {
            match native.eq(member, elem) {
                Ok(true) => return Some(false),
                Ok(false) => {}
                Err(_) => return None,
            }
        }
    }
    Some(true)
}

/// The same for a set that a variable holds.
pub(super) fn proved_not_in_slot(set: Option<&Value>, elem: &Value, native: Native<'_>) -> bool {
    set.is_some_and(|set| proved_not_in_normalized_set(set, elem, native))
}

pub(super) fn proved_not_in_normalized_set(set: &Value, elem: &Value, native: Native<'_>) -> bool {
    if set.origin().converts() {
        return native.contains(set, elem) == Ok(false);
    }
    if set.is_empty_set() {
        return true;
    }
    if let Some(raw) = set.explicit_set_raw()
        && let Some(elem_shape) = total_shape(elem)
        && let Some(proved) = proved_not_in_explicit_total_set(raw, elem, elem_shape, native)
    {
        return proved;
    }
    if native.contains(set, elem).ok() != Some(false) {
        return false;
    }
    if set.interval_bounds().is_some() {
        return true;
    }
    let Ok(elements) = native.enumerate(set, Enumeration::Normalized) else {
        return false;
    };
    elements
        .into_iter()
        .all(|member| native.compare(&member, elem).is_ok())
}

#[inline]
pub(super) fn fast_eq_checked(a: &Value, b: &Value, native: Native<'_>) -> Option<bool> {
    if a.same_representation(b) {
        return Some(true);
    }
    match (a.kind(), b.kind()) {
        (Kind::Int, Kind::Int) => Some(a.as_int() == b.as_int()),
        (Kind::String, Kind::String) => Some(a.as_str() == b.as_str()),
        (Kind::Bool, Kind::Bool) => Some(a.as_bool() == b.as_bool()),
        _ => native.eq(a, b).ok(),
    }
}

#[inline]
pub(super) fn elem_in_const_set_checked(
    v: &Value,
    elems: &[Value],
    native: Native<'_>,
) -> Option<bool> {
    for e in elems {
        if fast_eq_checked(e, v, native)? {
            return Some(true);
        }
    }
    Some(false)
}

pub(super) fn elem_in_const_set(v: &Value, elems: &[Value], native: Native<'_>) -> bool {
    if v.is_compound_arc() {
        let vh = diodor_values::fast_hash_value(v);
        return elems.iter().any(|e| {
            e.same_representation(v)
                || (diodor_values::fast_hash_value(e) == vh && native.eq(e, v).ok() == Some(true))
        });
    }
    elem_in_const_set_checked(v, elems, native) == Some(true)
}

pub(super) fn eval_slot_subset_const_set(set: &Value, elems: &[Value], native: Native<'_>) -> bool {
    eval_slot_subset_pred(set, native, |item| elem_in_const_set(item, elems, native))
}

pub(super) fn explicit_set_appended_tail<'a>(old: &Value, new: &'a Value) -> Option<&'a [Value]> {
    let old_raw = old.explicit_set_raw()?;
    let new_raw = new.explicit_set_raw()?;
    if new_raw.len() < old_raw.len() {
        return None;
    }
    if old.ptr_eq(new) {
        return Some(&[]);
    }
    old_raw
        .iter()
        .zip(&new_raw[..old_raw.len()])
        .all(|(a, b)| a.same_representation(b))
        .then(|| &new_raw[old_raw.len()..])
}

pub(super) fn eval_slot_subset_pred(
    set: &Value,
    native: Native<'_>,
    mut check: impl FnMut(&Value) -> bool,
) -> bool {
    if set.kind() != Kind::Set || set.interval_bounds().is_some_and(|(_, hi)| hi == i32::MAX) {
        return false;
    }
    if set.is_empty_set() {
        return true;
    }
    if let Some(raw) = set.explicit_set_raw() {
        return raw.iter().all(check);
    }
    let Ok(items) = native.enumerate(set, Enumeration::Bindings) else {
        return false;
    };
    for item in items {
        if !check(&item) {
            return false;
        }
    }
    true
}

pub(super) fn eval_slot_subset_pred_incremental(
    old_set: Option<&Value>,
    new_set: &Value,
    native: Native<'_>,
    check: impl FnMut(&Value) -> bool,
) -> bool {
    if let Some(old) = old_set
        && let Some(tail) = explicit_set_appended_tail(old, new_set)
    {
        return tail.iter().all(check);
    }
    eval_slot_subset_pred(new_set, native, check)
}

pub(super) fn int_range_len(lo: i32, hi: i32) -> Option<usize> {
    if hi < lo {
        return Some(0);
    }
    let count = i64::from(hi) - i64::from(lo) + 1;
    usize::try_from(count).ok()
}

pub(super) fn elem_in_const_set_spec(v: &Value, spec: &ConstSetSpec, native: Native<'_>) -> bool {
    match spec {
        ConstSetSpec::Bool => v.as_bool().is_some(),
        ConstSetSpec::IntRange { lo, hi } => v.as_int().is_some_and(|n| n >= *lo && n <= *hi),
        ConstSetSpec::Finite(elems) => elem_in_const_set(v, elems, native),
        ConstSetSpec::ScalarUnion { kind, left, right } => {
            v.kind() == *kind
                && (elem_in_const_set_spec(v, left, native)
                    || elem_in_const_set_spec(v, right, native))
        }
        ConstSetSpec::RecordSet(fields) => elem_in_record_set(v, fields, native),
        ConstSetSpec::RecordSetUnion(variants) => elem_in_record_set_union(v, variants, native),
        ConstSetSpec::FuncSet { domain, range } => elem_in_func_set(v, domain, range, native),
        ConstSetSpec::Subset(inner) => {
            if let ConstSetSpec::IntRange { lo, hi } = inner.as_ref()
                && let Some((slo, shi)) = v.interval_bounds()
            {
                return shi != i32::MAX && (shi < slo || (slo >= *lo && shi <= *hi));
            }
            eval_slot_subset_pred(v, native, |e| elem_in_const_set_spec(e, inner, native))
        }
        ConstSetSpec::Seq(inner) => elem_in_seq_spec(v, inner, native),
        ConstSetSpec::CartesianProduct(factors) => elem_in_cartesian_product(v, factors, native),
        ConstSetSpec::GeneralUnion { .. } => {
            elem_in_const_set_spec_checked(v, spec, native) == Some(true)
        }
    }
}

pub(super) fn elem_in_cartesian_product(
    item: &Value,
    factors: &[ConstSetSpec],
    native: Native<'_>,
) -> bool {
    if item.kind() != Kind::Tuple {
        return false;
    }
    let Ok(entries) = item.entries() else {
        return false;
    };
    entries.len() == factors.len()
        && entries
            .into_iter()
            .zip(factors)
            .all(|((_, val), spec)| elem_in_const_set_spec(val, spec, native))
}

pub(super) fn elem_in_const_set_spec_checked(
    v: &Value,
    spec: &ConstSetSpec,
    native: Native<'_>,
) -> Option<bool> {
    match spec {
        ConstSetSpec::Finite(elems) => elem_in_const_set_checked(v, elems, native),
        ConstSetSpec::GeneralUnion { left, right } => {
            if elem_in_const_set_spec_checked(v, left, native)? {
                Some(true)
            } else {
                elem_in_const_set_spec_checked(v, right, native)
            }
        }
        _ => Some(elem_in_const_set_spec(v, spec, native)),
    }
}

pub(super) fn elem_in_record_set_checked(
    item: &Value,
    fields: &[(Arc<str>, ConstSetSpec)],
    native: Native<'_>,
) -> Option<bool> {
    if item.kind() != Kind::Record {
        return Some(false);
    }
    let Ok(entries) = item.entries() else {
        return None;
    };
    if entries.len() != fields.len() {
        return Some(false);
    }
    for (name, spec) in fields {
        let Ok(val) = native.field(item, name) else {
            return Some(false);
        };
        if !elem_in_const_set_spec_checked(val, spec, native)? {
            return Some(false);
        }
    }
    Some(true)
}

pub(super) fn elem_in_record_set(
    item: &Value,
    fields: &[(Arc<str>, ConstSetSpec)],
    native: Native<'_>,
) -> bool {
    elem_in_record_set_checked(item, fields, native) == Some(true)
}

pub(super) fn elem_in_record_set_union(
    item: &Value,
    variants: &[Vec<(Arc<str>, ConstSetSpec)>],
    native: Native<'_>,
) -> bool {
    if item.kind() != Kind::Record {
        return false;
    }
    for fields in variants {
        match elem_in_record_set_checked(item, fields, native) {
            Some(true) => return true,
            Some(false) => {}
            None => return false,
        }
    }
    false
}

pub(super) fn elem_in_seq_spec(item: &Value, elem_spec: &ConstSetSpec, native: Native<'_>) -> bool {
    if let Some(elems) = item.as_tuple() {
        return elems
            .iter()
            .all(|val| elem_in_const_set_spec(val, elem_spec, native));
    }
    false
}

pub(super) fn elem_in_seq_spec_incremental(
    old: &Value,
    new: &Value,
    elem_spec: &ConstSetSpec,
    native: Native<'_>,
) -> bool {
    if old.same_representation(new) {
        return true;
    }
    if let (Some(old_elems), Some(new_elems)) = (old.as_tuple(), new.as_tuple()) {
        if new_elems.len() == old_elems.len() {
            return old_elems.iter().zip(new_elems).all(|(ov, nv)| {
                ov.same_representation(nv)
                    || elem_in_const_set_spec_incremental(ov, nv, elem_spec, native)
            });
        }
        if new_elems.len() > old_elems.len()
            && old_elems
                .iter()
                .zip(&new_elems[..old_elems.len()])
                .all(|(a, b)| a.same_representation(b))
        {
            return new_elems[old_elems.len()..]
                .iter()
                .all(|val| elem_in_const_set_spec(val, elem_spec, native));
        }
        if old_elems.len() == new_elems.len() + 1
            && old_elems[1..]
                .iter()
                .zip(new_elems)
                .all(|(a, b)| a.same_representation(b))
        {
            return true;
        }
    }
    elem_in_seq_spec(new, elem_spec, native)
}

pub(super) fn elem_in_const_set_spec_incremental(
    old: &Value,
    new: &Value,
    spec: &ConstSetSpec,
    native: Native<'_>,
) -> bool {
    if old.same_representation(new) {
        return true;
    }
    match spec {
        ConstSetSpec::FuncSet { domain, range } => {
            elem_in_func_set_incremental(old, new, domain, range, native)
        }
        ConstSetSpec::Subset(inner) => {
            eval_slot_subset_pred_incremental(Some(old), new, native, |e| {
                elem_in_const_set_spec(e, inner, native)
            })
        }
        ConstSetSpec::Seq(inner) => elem_in_seq_spec_incremental(old, new, inner, native),
        _ => elem_in_const_set_spec(new, spec, native),
    }
}

pub(super) fn elem_in_func_set_incremental(
    old: &Value,
    new: &Value,
    domain: &ConstFuncDomain,
    range: &ConstSetSpec,
    native: Native<'_>,
) -> bool {
    if old.same_representation(new) {
        return true;
    }
    if !matches!(new.kind(), Kind::Function | Kind::Record | Kind::Tuple) {
        return false;
    }
    if let ConstFuncDomain::IntRange { lo: 1, .. } = domain
        && let (Some(old_elems), Some(new_elems)) = (old.as_tuple(), new.as_tuple())
        && old_elems.len() == new_elems.len()
    {
        return old_elems.iter().zip(new_elems).all(|(ov, nv)| {
            ov.same_representation(nv) || elem_in_const_set_spec_incremental(ov, nv, range, native)
        });
    }
    if matches!(old.kind(), Kind::Function | Kind::Record | Kind::Tuple)
        && let (Ok(old_entries), Ok(new_entries)) = (old.entries(), new.entries())
        && old_entries.len() == new_entries.len()
    {
        for ((ok, ov), (nk, nv)) in old_entries.into_iter().zip(new_entries) {
            if !ok.same_representation(&nk) {
                return elem_in_func_set(new, domain, range, native);
            }
            if !ov.same_representation(nv)
                && !elem_in_const_set_spec_incremental(ov, nv, range, native)
            {
                return false;
            }
        }
        return true;
    }
    elem_in_func_set(new, domain, range, native)
}

pub(super) fn elem_in_bool_func_set(
    entries: diodor_values::MapEntries<'_>,
    range: &ConstSetSpec,
    native: Native<'_>,
) -> bool {
    if entries.len() != 2 {
        return false;
    }
    let (mut saw_false, mut saw_true) = (false, false);
    for (key, val) in entries {
        match key.as_bool() {
            Some(false) => saw_false = true,
            Some(true) => saw_true = true,
            None => return false,
        }
        if !elem_in_const_set_spec(val, range, native) {
            return false;
        }
    }
    saw_false && saw_true
}

pub(super) fn elem_in_func_set(
    item: &Value,
    domain: &ConstFuncDomain,
    range: &ConstSetSpec,
    native: Native<'_>,
) -> bool {
    if !matches!(item.kind(), Kind::Function | Kind::Record | Kind::Tuple) {
        return false;
    }
    if let ConstFuncDomain::IntRange { lo: 1, hi } = domain
        && let Some(elems) = item.as_tuple()
    {
        return int_range_len(1, *hi).is_some_and(|expected| {
            elems.len() == expected
                && elems
                    .iter()
                    .all(|val| elem_in_const_set_spec(val, range, native))
        });
    }
    let Ok(entries) = item.entries() else {
        return false;
    };
    match domain {
        ConstFuncDomain::Bool => elem_in_bool_func_set(entries, range, native),
        ConstFuncDomain::IntRange { lo, hi } => {
            let Some(expected) = int_range_len(*lo, *hi) else {
                return false;
            };
            if entries.len() != expected {
                return false;
            }
            for (key, val) in entries {
                if !key.as_int().is_some_and(|n| n >= *lo && n <= *hi)
                    || !elem_in_const_set_spec(val, range, native)
                {
                    return false;
                }
            }
            true
        }
        ConstFuncDomain::Finite(dom_elems) => {
            if entries.len() != dom_elems.len() {
                return false;
            }
            for ((key, val), dom) in entries.into_iter().zip(dom_elems) {
                let key_ok = key.same_representation(dom)
                    || fast_eq_checked(&key, dom, native) == Some(true)
                    || elem_in_const_set(&key, dom_elems, native);
                if !key_ok || !elem_in_const_set_spec(val, range, native) {
                    return false;
                }
            }
            true
        }
    }
}

pub(super) fn nullary_operator_body<'m, 'p>(
    slot: usize,
    model: &'m Model<'_, 'p, '_, '_>,
) -> Option<&'m Expr<'p>> {
    let executable = model.executable();
    let program = executable.program();
    let decl = program.declarations().get(slot)?;
    if decl.kind != DeclarationKind::Operator {
        return None;
    }
    let eff_id = model.effective_declaration(decl.id)?;
    let eff_decl = program.declaration(eff_id);
    if eff_decl.kind != DeclarationKind::Operator || eff_decl.arity != 0 {
        return None;
    }
    executable.body(eff_id)
}

pub(super) fn const_int(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    depth: usize,
) -> Option<i32> {
    if depth >= MAX_CONST_SET_DEPTH {
        return None;
    }
    let expr = strip_group(expr);
    if let Some(n) = const_value(expr, model).and_then(|v| v.as_int()) {
        return Some(n);
    }
    match &expr.kind {
        ExprKind::GlobalRead { slot, .. } => {
            let body = nullary_operator_body(*slot, model)?;
            const_int(body, model, depth + 1)
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::Minus => {
            const_int(operand, model, depth + 1)?.checked_neg()
        }
        _ => {
            let (left, op, right) = as_binary(expr, model.environment())?;
            let a = const_int(left, model, depth + 1)?;
            let b = const_int(right, model, depth + 1)?;
            match op {
                OperatorKind::Plus => a.checked_add(b),
                OperatorKind::Minus => a.checked_sub(b),
                _ => None,
            }
        }
    }
}

pub(super) fn compile_const_func_domain(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    depth: usize,
) -> Option<ConstFuncDomain> {
    match compile_const_set_spec(expr, model, native, depth)? {
        ConstSetSpec::Bool => Some(ConstFuncDomain::Bool),
        ConstSetSpec::IntRange { lo, hi } => Some(ConstFuncDomain::IntRange { lo, hi }),
        ConstSetSpec::Finite(elems) => Some(ConstFuncDomain::Finite(elems)),
        ConstSetSpec::ScalarUnion { .. }
        | ConstSetSpec::RecordSet(_)
        | ConstSetSpec::RecordSetUnion(_)
        | ConstSetSpec::FuncSet { .. }
        | ConstSetSpec::Subset(_)
        | ConstSetSpec::Seq(_)
        | ConstSetSpec::CartesianProduct(_)
        | ConstSetSpec::GeneralUnion { .. } => None,
    }
}

pub(super) fn compile_record_set_fields(
    fields: &[diodor_syntax::RecordField<'_>],
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    depth: usize,
) -> Option<Vec<(Arc<str>, ConstSetSpec)>> {
    if fields.is_empty() {
        return None;
    }
    let mut compiled: Vec<(Arc<str>, ConstSetSpec)> = Vec::with_capacity(fields.len());
    for field in fields {
        let name = field.name.text;
        if compiled
            .iter()
            .any(|(existing, _)| existing.as_ref() == name)
        {
            return None;
        }
        let spec = compile_const_set_spec(&field.value, model, native, depth)?;
        compiled.push((Arc::from(name), spec));
    }
    Some(compiled)
}

pub(super) fn compile_const_set_spec(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    depth: usize,
) -> Option<ConstSetSpec> {
    if depth >= MAX_CONST_SET_DEPTH {
        return None;
    }
    let expr = strip_group(expr);
    if is_standard_boolean(expr, model) {
        return Some(ConstSetSpec::Bool);
    }
    match &expr.kind {
        ExprKind::RecordSet(fields) => {
            compile_record_set_fields(fields, model, native, depth + 1).map(ConstSetSpec::RecordSet)
        }
        ExprKind::FunctionSet { domain, range } => {
            let domain = compile_const_func_domain(domain, model, native, depth + 1)?;
            let range = compile_const_set_spec(range, model, native, depth + 1)?;
            Some(ConstSetSpec::FuncSet {
                domain,
                range: Box::new(range),
            })
        }
        ExprKind::Prefix { operator, operand } if operator.kind == OperatorKind::PowerSet => {
            let inner = compile_const_set_spec(operand, model, native, depth + 1)?;
            Some(ConstSetSpec::Subset(Box::new(inner)))
        }
        ExprKind::GlobalCall {
            slot, arguments, ..
        } if arguments.len() == 1 && is_standard_sequences_op(*slot, "Seq", model) => {
            let inner = compile_const_set_spec(&arguments[0], model, native, depth + 1)?;
            Some(ConstSetSpec::Seq(Box::new(inner)))
        }
        ExprKind::CartesianProduct { factors, .. } if factors.len() >= 2 => {
            let compiled = factors
                .iter()
                .map(|f| compile_const_set_spec(f, model, native, depth + 1))
                .collect::<Option<Vec<_>>>()?;
            Some(ConstSetSpec::CartesianProduct(compiled))
        }
        ExprKind::GlobalRead { slot, .. } => {
            compile_global_read_set_spec(expr, *slot, model, native, depth + 1)
        }
        _ => {
            if let Some((left, op, right)) = as_binary(expr, model.environment()) {
                return compile_binary_const_set(left, op, right, model, native, depth + 1);
            }
            const_value_to_set_spec(expr, model, native)
        }
    }
}

pub(super) fn compile_global_read_set_spec(
    expr: &Expr<'_>,
    slot: usize,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    depth: usize,
) -> Option<ConstSetSpec> {
    if let Some(body) = nullary_operator_body(slot, model)
        && let Some(spec) = compile_const_set_spec(body, model, native, depth)
        && matches!(
            spec,
            ConstSetSpec::RecordSet(_)
                | ConstSetSpec::RecordSetUnion(_)
                | ConstSetSpec::FuncSet { .. }
                | ConstSetSpec::Subset(_)
                | ConstSetSpec::Seq(_)
                | ConstSetSpec::CartesianProduct(_)
                | ConstSetSpec::GeneralUnion { .. }
        )
    {
        return Some(spec);
    }
    if let Some(spec) = const_value_to_set_spec(expr, model, native) {
        return Some(spec);
    }
    let body = nullary_operator_body(slot, model)?;
    compile_const_set_spec(body, model, native, depth)
}

pub(super) fn compile_binary_const_set(
    left: &Expr<'_>,
    op: OperatorKind,
    right: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
    depth: usize,
) -> Option<ConstSetSpec> {
    match op {
        OperatorKind::Range => {
            let lo = const_int(left, model, depth)?;
            let hi = const_int(right, model, depth)?;
            (hi != i32::MAX).then_some(ConstSetSpec::IntRange { lo, hi })
        }
        OperatorKind::Union => {
            let lhs = compile_const_set_spec(left, model, native, depth)?;
            let rhs = compile_const_set_spec(right, model, native, depth)?;
            if lhs.is_empty_finite() {
                return Some(rhs);
            }
            if rhs.is_empty_finite() {
                return Some(lhs);
            }
            let (lhs, rhs) = match merge_record_set_union(lhs, rhs) {
                Ok(variants) => return Some(ConstSetSpec::RecordSetUnion(variants)),
                Err(pair) => pair,
            };
            if let Some(merged) = merge_finite_union(&lhs, &rhs, native) {
                return Some(ConstSetSpec::Finite(merged));
            }
            if let Some(kind) = lhs.scalar_union_kind()
                && rhs.scalar_union_kind() == Some(kind)
            {
                return Some(ConstSetSpec::ScalarUnion {
                    kind,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                });
            }
            (lhs.supports_general_union() && rhs.supports_general_union()).then(|| {
                ConstSetSpec::GeneralUnion {
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                }
            })
        }
        OperatorKind::SetDifference => {
            let lhs = compile_const_set_spec(left, model, native, depth)?;
            let rhs = compile_const_set_spec(right, model, native, depth)?;
            compile_set_minus(&lhs, &rhs, native).map(ConstSetSpec::Finite)
        }
        _ => None,
    }
}

pub(super) fn const_value_to_set_spec(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<ConstSetSpec> {
    if let ExprKind::Set(items) = &expr.kind {
        if items.len() > MAX_CONST_FINITE_ELEMS {
            return None;
        }
        let mut elems = Vec::with_capacity(items.len());
        for item in items {
            let val = const_value(strip_group(item), model)
                .or_else(|| const_int(item, model, 0).map(Value::int))?;
            elems.push(val);
        }
        return homogeneous_finite_elems(&Value::set(elems), native, MAX_CONST_FINITE_ELEMS)
            .map(ConstSetSpec::Finite);
    }
    let val = const_value(expr, model)?;
    if val.kind() != Kind::Set {
        return None;
    }
    if let Some((lo, hi)) = val.contiguous_int_bounds() {
        return (hi != i32::MAX).then_some(ConstSetSpec::IntRange { lo, hi });
    }
    homogeneous_finite_elems(&val, native, MAX_CONST_FINITE_ELEMS).map(ConstSetSpec::Finite)
}

pub(super) fn homogeneous_finite_elems(
    val: &Value,
    native: Native<'_>,
    max_elems: usize,
) -> Option<Vec<Value>> {
    if let Some((lo, hi)) = val.interval_bounds() {
        if hi == i32::MAX {
            return None;
        }
        if hi < lo {
            return Some(Vec::new());
        }
        if i64::from(hi) - i64::from(lo) >= i64::try_from(max_elems).ok()? {
            return None;
        }
    }
    let elems: Vec<Value> = native
        .enumerate(val, Enumeration::Normalized)
        .ok()?
        .collect();
    if elems.len() > max_elems {
        return None;
    }
    if let Some(first) = elems.first() {
        let kind = first.kind();
        if !matches!(
            kind,
            Kind::Int | Kind::String | Kind::Bool | Kind::Model | Kind::Record | Kind::Tuple
        ) || !elems.iter().all(|e| e.kind() == kind)
            || (matches!(kind, Kind::Model | Kind::Record | Kind::Tuple)
                && !elems
                    .iter()
                    .enumerate()
                    .all(|(i, a)| elems[i + 1..].iter().all(|b| native.eq(a, b).is_ok())))
        {
            return None;
        }
    }
    Some(elems)
}

pub(super) fn const_small_set(
    expr: &Expr<'_>,
    model: &Model<'_, '_, '_, '_>,
    native: Native<'_>,
) -> Option<Vec<Value>> {
    let val = if let ExprKind::Set(items) = &expr.kind {
        if items.len() > 16 {
            return None;
        }
        let mut elems = Vec::with_capacity(items.len());
        for item in items {
            elems.push(const_value(strip_group(item), model)?);
        }
        Value::set(elems)
    } else {
        let Some(val) = const_value(expr, model) else {
            let spec = compile_const_set_spec(expr, model, native, 0)?;
            let elems = expand_small_spec(&spec)?;
            return (elems.len() <= 16).then_some(elems);
        };
        if val.kind() != Kind::Set {
            return None;
        }
        val
    };
    homogeneous_finite_elems(&val, native, 16)
}

pub(super) fn const_value(expr: &Expr<'_>, model: &Model<'_, '_, '_, '_>) -> Option<Value> {
    let env = model.environment();
    match &expr.kind {
        ExprKind::Boolean(b) => Some(Value::bool(*b)),
        ExprKind::Int(n) => Some(Value::int(*n)),
        ExprKind::String(s) => Some(Value::string(s.as_ref())),
        ExprKind::ConstSlot { slot, .. } => env.const_slot(*slot).cloned(),
        ExprKind::GlobalRead { name, .. } => env.constant(name).cloned(),
        _ => None,
    }
}

pub(super) fn eval_const_in_env(
    expr: &Expr<'_>,
    env: &diodor_eval::Environment<'_, '_>,
    native: Native<'_>,
) -> Option<Value> {
    let expr = strip_group(expr);
    match &expr.kind {
        ExprKind::Boolean(b) => return Some(Value::bool(*b)),
        ExprKind::Int(n) => return Some(Value::int(*n)),
        ExprKind::String(s) => return Some(Value::string(s.as_ref())),
        ExprKind::ConstSlot { slot, .. } => return env.const_slot(*slot).cloned(),
        ExprKind::GlobalRead { name, .. } => {
            if let Some(val) = env.constant(name) {
                return Some(val.clone());
            }
        }
        _ => {}
    }
    let mut eval = diodor_eval::Evaluator::new(native);
    let frame = diodor_eval::ValueFrame::new();
    let val = eval
        .evaluate(expr, diodor_eval::Context::new(env, &frame))
        .ok()?;
    eval.effects().is_empty().then_some(val)
}

pub(super) fn strip_group<'m, 'p>(mut expr: &'m Expr<'p>) -> &'m Expr<'p> {
    while let ExprKind::Group(inner) = &expr.kind {
        expr = inner;
    }
    expr
}
