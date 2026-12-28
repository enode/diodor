//! Equality of small unsorted sets without building their native order.

use diodor_values::{Kind, ModelType, Native, Value};

use super::scalar::fast_val_eq_leaf;

#[inline]
pub(super) fn fast_small_set_eq(x: &Value, y: &Value, native: Native<'_>) -> Option<bool> {
    let (xr, yr) = (x.explicit_set_raw()?, y.explicit_set_raw()?);
    if xr.is_empty() {
        return Some(yr.is_empty());
    }
    if yr.is_empty() {
        return Some(false);
    }
    if xr.len() > 8 || yr.len() > 8 {
        return None;
    }
    // TLC sorts both sets first, which fails unless their elements compare.
    let kind = xr[0].kind();
    let sortable = |value: &Value| {
        value.kind() == kind
            && matches!(kind, Kind::Int | Kind::Bool | Kind::String | Kind::Model)
            && !matches!(value.model_type(), Some(ModelType::Typed(_)))
    };
    if !xr.iter().chain(yr).all(sortable) {
        return None;
    }
    for a in xr {
        let mut found = false;
        for b in yr {
            if fast_val_eq_leaf(a, b, native)? {
                found = true;
                break;
            }
        }
        if !found {
            return Some(false);
        }
    }
    for b in yr {
        let mut found = false;
        for a in xr {
            if fast_val_eq_leaf(a, b, native)? {
                found = true;
                break;
            }
        }
        if !found {
            return Some(false);
        }
    }
    Some(true)
}
