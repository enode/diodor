use std::fmt::Write as _;

use crate::{Enumeration, Native, Repr, Value, ValueError};

impl Native<'_> {
    /// Formats a value with TLC's semantic spelling and normalized display
    /// order. Produces one line of structure, independent of line width.
    ///
    /// # Errors
    ///
    /// Returns an error if native sizing or normalization fails or if spelling a
    /// function requires unsupported Unicode field-name classification.
    pub fn format(self, value: &Value) -> Result<String, ValueError> {
        let mut output = String::new();
        self.write_value(value, &mut output)?;
        Ok(output)
    }

    fn write_value(self, value: &Value, out: &mut String) -> Result<(), ValueError> {
        match &value.0 {
            Repr::Bool(value) => out.push_str(if *value { "TRUE" } else { "FALSE" }),
            Repr::Int(value) => write_integer(out, *value),
            Repr::String(value) => write_string(&value.text, out),
            Repr::Model(value) => out.push_str(&value.text),
            Repr::Set(_) => {
                out.push('{');
                for (i, element) in self.enumerate(value, Enumeration::Normalized)?.enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    self.write_value(&element, out)?;
                }
                out.push('}');
            }
            Repr::Interval(range) => {
                if range.is_empty() {
                    out.push_str("{}");
                } else {
                    write_integer(out, range.low);
                    out.push_str("..");
                    write_integer(out, range.high);
                }
            }
            Repr::Tuple(elements) => {
                out.push_str("<<");
                for (i, element) in elements.elements.iter().enumerate() {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    self.write_value(element, out)?;
                }
                out.push_str(">>");
            }
            Repr::Record(_) => self.write_map(value, MapSpelling::Record, out)?,
            Repr::Function(_) | Repr::IntervalFunction(_) => {
                self.write_map(value, MapSpelling::Function, out)?;
            }
        }
        Ok(())
    }

    fn write_map(
        self,
        value: &Value,
        representation: MapSpelling,
        out: &mut String,
    ) -> Result<(), ValueError> {
        let map = self.map_view(value.map()?)?;
        if map.len() == 0 && representation == MapSpelling::Function {
            out.push_str("<< >>");
            return Ok(());
        }
        let spelling = if representation == MapSpelling::Record {
            MapSpelling::Record
        } else if (0..map.len())
            .all(|i| i32::try_from(i + 1).is_ok_and(|key| map.at(i).0.as_int() == Some(key)))
        {
            MapSpelling::Tuple
        } else {
            let mut names = true;
            let mut unknown = false;
            for i in 0..map.len() {
                let (key, _) = map.at(i);
                match key.as_str().map_or(Some(false), field_name) {
                    Some(true) => {}
                    None => unknown = true,
                    Some(false) => {
                        names = false;
                        break;
                    }
                }
            }
            if names {
                if unknown {
                    return Err(ValueError::UnsupportedFunctionFieldName);
                }
                MapSpelling::Record
            } else {
                MapSpelling::Function
            }
        };
        let (open, separator, close) = match spelling {
            MapSpelling::Record => ("[", ", ", "]"),
            MapSpelling::Tuple => ("<<", ", ", ">>"),
            MapSpelling::Function => ("(", " @@ ", ")"),
        };
        out.push_str(open);
        for i in 0..map.len() {
            if i != 0 {
                out.push_str(separator);
            }
            let (key, value) = map.at(i);
            match spelling {
                MapSpelling::Record => {
                    let name = key
                        .as_str()
                        .ok_or(ValueError::UnsupportedFunctionFieldName)?;
                    out.push_str(name);
                    out.push_str(" |-> ");
                }
                MapSpelling::Tuple => {}
                MapSpelling::Function => {
                    self.write_value(&key, out)?;
                    out.push_str(" :> ");
                }
            }
            self.write_value(value, out)?;
        }
        out.push_str(close);
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MapSpelling {
    Record,
    Tuple,
    Function,
}

fn write_integer(out: &mut String, value: i32) {
    write!(out, "{value}").expect("integer formatting into a String is infallible");
}

// TLC classifies Java char units, so a supplementary character disqualifies
// a label. For other non-ASCII units, this crate lacks Java's category table.
fn field_name(name: &str) -> Option<bool> {
    if name
        .chars()
        .any(|ch| ch.len_utf16() > 1 || (ch.is_ascii() && !ch.is_ascii_alphanumeric() && ch != '_'))
        || (name.encode_utf16().count() >= 4
            && (name.starts_with("WF_") || name.starts_with("SF_")))
    {
        Some(false)
    } else if name.is_ascii() {
        Some(name.bytes().any(|byte| byte.is_ascii_alphabetic()))
    } else {
        None
    }
}

fn write_string(value: &str, out: &mut String) {
    out.push('"');
    for ch in value.chars() {
        let escape = match ch {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\t' => "\\t",
            '\n' => "\\n",
            '\u{c}' => "\\f",
            '\r' => "\\r",
            _ => {
                out.push(ch);
                continue;
            }
        };
        out.push_str(escape);
    }
    out.push('"');
}
