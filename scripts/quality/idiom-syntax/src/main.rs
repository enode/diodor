use serde_json::{json, Value};
use std::io::{self, Read};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};

#[derive(Default)]
struct Syntax {
    functions: Vec<Value>,
    loops: Vec<Value>,
}

impl Syntax {
    fn function(&mut self, sig: &syn::Signature, body: &syn::Block) {
        self.functions.push(json!({
            "name": sig.ident.to_string(),
            "offset": sig.fn_token.span.byte_range().start,
            "line": sig.span().start().line,
            "lines": body.brace_token.span.close().end().line - sig.span().start().line + 1,
        }));
    }
}

impl<'ast> Visit<'ast> for Syntax {
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.function(&node.sig, &node.block);
        visit::visit_item_fn(self, node);
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.function(&node.sig, &node.block);
        visit::visit_impl_item_fn(self, node);
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        if let Some(body) = &node.default {
            self.function(&node.sig, body);
        }
        visit::visit_trait_item_fn(self, node);
    }

    fn visit_expr_loop(&mut self, node: &'ast syn::ExprLoop) {
        self.loops.push(json!({
            "offset": node.loop_token.span.byte_range().start,
            "line": node.loop_token.span.start().line,
        }));
        visit::visit_expr_loop(self, node);
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let files: Vec<Value> = serde_json::from_str(&input)?;
    let mut results = Vec::new();
    for file in files {
        let path = file["path"].as_str().ok_or("missing path")?;
        let source = file["source"].as_str().ok_or("missing source")?;
        let parsed = syn::parse_file(source)
            .map_err(|error| format!("{path}:{}: {error}", error.span().start().line))?;
        let mut syntax = Syntax::default();
        syntax.visit_file(&parsed);
        results.push(json!({"functions": syntax.functions, "loops": syntax.loops}));
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
