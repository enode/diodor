use std::io::{self, Write};

/// State output uses TLC's 80-column value layout, measured independently of
/// the assignment prefix. The flat spelling comes from the native value printer.
pub(crate) fn value(text: &str, out: &mut impl Write) -> io::Result<()> {
    write_value(text, 80, 0, 0, out)
}

fn write_value(
    text: &str,
    width: usize,
    suffix: usize,
    indent: usize,
    out: &mut impl Write,
) -> io::Result<()> {
    if columns(text) <= width.saturating_sub(suffix) {
        return out.write_all(text.as_bytes());
    }
    let (open, close, separator, divider) = if text.starts_with("<<") {
        ("<<", ">>", ",", None)
    } else if text.starts_with('{') {
        ("{", "}", ",", None)
    } else if text.starts_with('[') {
        ("[", "]", ",", Some(" |-> "))
    } else if text.starts_with('(') {
        ("(", ")", " @@", Some(" :> "))
    } else {
        return out.write_all(text.as_bytes());
    };
    let Some(body) = text.strip_prefix(open).and_then(|s| s.strip_suffix(close)) else {
        return out.write_all(text.as_bytes());
    };
    let items = split_top_level(body.trim(), separator);
    if items.len() == 1 && items[0].is_empty() {
        return out.write_all(text.as_bytes());
    }

    write!(out, "{open} ")?;
    let padding = open.len() + 1;
    let indent = indent + padding;
    let width = width.saturating_sub(padding);
    for (index, item) in items.iter().enumerate() {
        let last = index + 1 == items.len();
        let reserve = if last {
            suffix + close.len() + 1
        } else {
            separator.len()
        };
        if let Some(divider) = divider {
            let pair = split_top_level(item, divider);
            if let [key, value] = pair.as_slice()
                && columns(item) > width.saturating_sub(reserve)
            {
                let divider = divider.trim_end();
                write_value(key, width, divider.len(), indent, out)?;
                let continuation = indent + 4;
                write!(out, "{divider}\n{:continuation$}", "")?;
                write_value(value, width.saturating_sub(4), reserve, continuation, out)?;
            } else {
                out.write_all(item.as_bytes())?;
            }
        } else {
            write_value(item, width, reserve, indent, out)?;
        }
        if !last {
            write!(out, "{separator}\n{:indent$}", "")?;
        }
    }
    write!(out, " {close}")
}

// The native printer supplies a balanced literal. Only separators outside
// nested values and quoted strings belong to the current collection.
fn split_top_level<'a>(text: &'a str, separator: &str) -> Vec<&'a str> {
    let mut pieces = Vec::new();
    let mut depth = 0_usize;
    let mut start = 0;
    let mut quoted = false;
    let mut escaped = false;
    for (index, byte) in text.bytes().enumerate() {
        if quoted {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
            continue;
        }
        if depth == 0
            && index >= start
            && text.as_bytes()[index..].starts_with(separator.as_bytes())
            && let Some(piece) = text.get(start..index)
        {
            pieces.push(piece.trim());
            start = index + separator.len();
        }
        match byte {
            b'"' => quoted = true,
            b'{' | b'[' | b'(' => depth += 1,
            b'<' if text.as_bytes().get(index + 1) == Some(&b'<') => depth += 1,
            b'}' | b']' | b')' => depth = depth.saturating_sub(1),
            b'>' if text.as_bytes().get(index + 1) == Some(&b'>') => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    pieces.extend(text.get(start..).map(str::trim));
    pieces
}

fn columns(text: &str) -> usize {
    text.encode_utf16().count()
}

#[cfg(test)]
mod tests {
    use super::value;

    #[test]
    fn long_record_fields_use_tlc_continuation_indentation() {
        let payload = "x".repeat(75);
        let mut output = Vec::new();
        value(&format!(r#"[key |-> "{payload}"]"#), &mut output).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap(),
            format!("[ key |->\n      \"{payload}\" ]")
        );
    }
}
