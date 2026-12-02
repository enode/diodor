use std::collections::HashMap;

/// Kind of symbol in a SANY context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolKind {
    /// Predefined SANY operator.
    Builtin,
    /// Declared constant.
    Constant,
    /// Declared state variable.
    Variable,
    /// Operator, function, or recursive declaration.
    Operator,
    /// Name of a module instance.
    Instance,
    /// Named assumption or theorem.
    Fact,
}

#[derive(Clone, Debug)]
pub(crate) struct Symbol {
    pub(crate) name: String,
    pub(crate) kind: SymbolKind,
    pub(crate) local: bool,
}

/// Computes the signed Java `String.hashCode` over UTF-16 code units.
#[must_use]
pub fn java_hash(text: &str) -> i32 {
    text.encode_utf16().fold(0_i32, |hash, unit| {
        hash.wrapping_mul(31).wrapping_add(i32::from(unit))
    })
}

fn bucket(text: &str, capacity: usize) -> usize {
    let hash = java_hash(text).cast_unsigned() & 0x7fff_ffff;
    hash as usize % capacity
}

pub(crate) struct Context {
    entries: Vec<Symbol>,
    history: Vec<usize>,
    keys: HashMap<String, usize>,
    buckets: Vec<Vec<usize>>,
}

impl Context {
    pub(crate) fn new() -> Self {
        Self {
            entries: Vec::new(),
            history: Vec::new(),
            keys: HashMap::new(),
            buckets: vec![Vec::new(); 11],
        }
    }

    pub(crate) fn duplicate(&self) -> Self {
        let mut copy = Self::new();
        // Hashtable puts run newest first. The copied linked history keeps
        // the original order independently of those puts.
        for &entry in self.history.iter().rev() {
            copy.insert(self.entries[entry].clone());
        }
        copy.history.reverse();
        copy
    }

    pub(crate) fn merge<'a>(&mut self, donor: &'a Self) -> Result<(), &'a str> {
        for symbol in donor
            .history
            .iter()
            .map(|&entry| &donor.entries[entry])
            .filter(|symbol| !symbol.local)
        {
            if let Some(existing) = self.get(&symbol.name) {
                if existing.kind.class() != symbol.kind.class() {
                    return Err(&symbol.name);
                }
            } else {
                self.insert(symbol.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn get(&self, name: &str) -> Option<&Symbol> {
        self.keys.get(name).map(|&index| &self.entries[index])
    }

    pub(crate) fn insert(&mut self, symbol: Symbol) {
        debug_assert!(
            !self.keys.contains_key(&symbol.name),
            "context already contains {}",
            symbol.name
        );
        if self.entries.len() >= self.threshold() {
            self.grow();
        }
        let index = self.entries.len();
        let slot = bucket(&symbol.name, self.capacity());
        // Store chains tail first so prepending is a push.
        self.buckets[slot].push(index);
        self.keys.insert(symbol.name.clone(), index);
        self.entries.push(symbol);
        self.history.push(index);
    }

    fn grow(&mut self) {
        let capacity = 2 * self.capacity() + 1;
        let previous = std::mem::replace(&mut self.buckets, vec![Vec::new(); capacity]);
        for index in previous
            .into_iter()
            .rev()
            .flat_map(|chain| chain.into_iter().rev())
        {
            self.buckets[bucket(&self.entries[index].name, capacity)].push(index);
        }
    }

    pub(crate) const fn capacity(&self) -> usize {
        self.buckets.len()
    }

    pub(crate) const fn threshold(&self) -> usize {
        self.capacity() * 3 / 4
    }

    pub(crate) fn slots(&self) -> impl Iterator<Item = &str> {
        self.buckets
            .iter()
            .flatten()
            .map(|&index| &self.entries[index])
            .filter(|symbol| symbol.kind == SymbolKind::Variable)
            .map(|symbol| symbol.name.as_str())
    }

    pub(crate) fn native_entries(&self) -> impl Iterator<Item = (usize, usize, &Symbol)> {
        self.buckets
            .iter()
            .enumerate()
            .flat_map(move |(bucket, chain)| {
                chain
                    .iter()
                    .rev()
                    .enumerate()
                    .map(move |(offset, &key)| (bucket, offset, &self.entries[key]))
            })
    }

    pub(crate) fn instance_exports(&self) -> impl Iterator<Item = &Symbol> {
        // Generator enumerates OpDefNode entries first and then runs a
        // separate ThmOrAssumpDefNode pass over the same buckets.
        [SymbolClass::Operator, SymbolClass::Fact]
            .into_iter()
            .flat_map(|class| {
                self.buckets
                    .iter()
                    .rev()
                    .flat_map(|chain| chain.iter().rev())
                    .map(|&index| &self.entries[index])
                    .filter(move |symbol| {
                        !symbol.local
                            && symbol.kind != SymbolKind::Builtin
                            && symbol.kind.class() == class
                    })
            })
    }
}

#[derive(PartialEq, Eq)]
enum SymbolClass {
    Declaration,
    Operator,
    Fact,
}

impl SymbolKind {
    const fn class(self) -> SymbolClass {
        match self {
            Self::Constant | Self::Variable => SymbolClass::Declaration,
            Self::Operator | Self::Builtin | Self::Instance => SymbolClass::Operator,
            Self::Fact => SymbolClass::Fact,
        }
    }
}
