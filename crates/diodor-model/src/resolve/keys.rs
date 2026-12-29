//! Evaluator keys for bound names and instance parameters.

use diodor_syntax::Name;

use super::{Kind, Local, Resolver};

impl<'p> Resolver<'p, '_, '_, '_> {
    /// Bind `name` in the current frame and rewrite it to its key.
    pub(super) fn formal(&mut self, name: &mut Name<'p>, arity: usize) {
        let key = self.binder_key(*name);
        self.bind_as(*name, key, arity);
        name.text = key;
    }

    pub(super) fn bind_as(&mut self, name: Name<'p>, key: &'p str, arity: usize) {
        self.insert(
            name,
            Local {
                key,
                arity,
                formals: vec![0; arity],
            },
        );
    }

    /// A binder may share its name with a state variable or an outer binder that
    /// an `INSTANCE` substitution brings into its scope. References resolve by
    /// name, so such a binder gets a key no source name can have.
    pub(super) fn binder_key(&mut self, name: Name<'p>) -> &'p str {
        if self.state_names.binary_search(&name.text).is_err()
            && !self.reserved.iter().any(|keys| keys.contains(name.text))
        {
            return name.text;
        }
        let Some(key) = RENAMED_BINDERS.get(self.renamed) else {
            self.error(
                name.span,
                Kind::Unsupported("binder names"),
                "too many bound names repeat a name that an INSTANCE substitution uses",
            );
            return name.text;
        };
        self.renamed += 1;
        key
    }
}

const RENAMED_BINDERS: [&str; 32] = [
    "!b0", "!b1", "!b2", "!b3", "!b4", "!b5", "!b6", "!b7", "!b8", "!b9", "!b10", "!b11", "!b12",
    "!b13", "!b14", "!b15", "!b16", "!b17", "!b18", "!b19", "!b20", "!b21", "!b22", "!b23", "!b24",
    "!b25", "!b26", "!b27", "!b28", "!b29", "!b30", "!b31",
];

pub(crate) const fn inst_param_key(index: usize) -> Option<&'static str> {
    const KEYS: [&str; 16] = [
        "__inst_p0",
        "__inst_p1",
        "__inst_p2",
        "__inst_p3",
        "__inst_p4",
        "__inst_p5",
        "__inst_p6",
        "__inst_p7",
        "__inst_p8",
        "__inst_p9",
        "__inst_p10",
        "__inst_p11",
        "__inst_p12",
        "__inst_p13",
        "__inst_p14",
        "__inst_p15",
    ];
    if index < KEYS.len() {
        Some(KEYS[index])
    } else {
        None
    }
}
