use std::sync::Arc;

use diodor_values::FastHashMap;

#[derive(Debug, Default)]
pub(crate) struct Interner {
    spellings: Vec<Arc<str>>,
    tokens: FastHashMap<Arc<str>, i32>,
}

impl Interner {
    pub(crate) fn intern(&mut self, spelling: &str) -> i32 {
        if let Some(&token) = self.tokens.get(spelling) {
            return token;
        }
        let token = i32::try_from(self.spellings.len() + 1).expect("TLC intern token overflow");
        let spelling: Arc<str> = spelling.into();
        self.tokens.insert(Arc::clone(&spelling), token);
        self.spellings.push(spelling);
        token
    }

    pub(crate) fn add(&mut self, spellings: &[&str]) {
        for spelling in spellings {
            self.intern(spelling);
        }
    }

    pub(crate) fn add_table(&mut self, table: &'static str) {
        for spelling in crate::checker::names(table) {
            self.intern(spelling);
        }
    }

    pub(crate) fn token(&self, spelling: &str) -> Option<i32> {
        self.tokens.get(spelling).copied()
    }

    pub(crate) fn spellings(&self) -> impl ExactSizeIterator<Item = &Arc<str>> {
        self.spellings.iter()
    }
}
