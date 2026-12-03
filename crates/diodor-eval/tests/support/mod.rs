use diodor_syntax::{Expr, parse_expression};

// Selects a definition from a test fixture with column-one headers.
// Expression parsing remains entirely in diodor-syntax.
pub(super) fn body<'src>(source: &'src str, name: &str) -> &'src str {
    let header = source
        .lines()
        .find(|line| {
            line.strip_prefix(name)
                .is_some_and(|rest| rest.starts_with(" ==") || rest.starts_with('('))
        })
        .unwrap();
    let start = source.find(header).unwrap() + header.find("==").unwrap() + 2;
    let tail = source.get(start..).unwrap();
    let end = tail
        .match_indices('\n')
        .find_map(|(i, _)| {
            tail.get(i + 1..)
                .unwrap()
                .chars()
                .next()
                .filter(|ch| !ch.is_whitespace())
                .map(|_| i)
        })
        .unwrap_or(tail.len());
    tail.get(..end).unwrap()
}

pub(super) fn ast<'src>(source: &'src str, name: &str) -> Expr<'src> {
    parse_expression(body(source, name)).unwrap()
}
