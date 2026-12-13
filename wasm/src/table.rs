//! The transposition table of a searcher ([`AnyTable`]) and its keys.

use std::hash::{DefaultHasher, Hash, Hasher};

use game_tree_search::{Entry, MapTable, SlotTable, Table, TotalF64};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::fields::Fields;
use crate::game::Move;

/// The most entries. They fit in the 4 GB of a WebAssembly module.
const MAX_CAPACITY: u32 = 1 << 24;

/// A table of either kind, or none. One type for all searchers keeps the binary small.
#[derive(Debug, Clone)]
pub enum AnyTable<M = Move> {
    /// Remembers nothing.
    None,
    /// A fixed number of slots.
    Slots(SlotTable<u128, M, TotalF64>),
    /// A hash map.
    Map(MapTable<u128, M, TotalF64>),
}

impl AnyTable {
    /// Reads the option `table` of `options`: `{ type, capacity }`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field is missing or does not fit.
    pub fn read(options: &Fields) -> Result<Self, JsValue> {
        let Some(value) = options.get("table")? else {
            return Ok(Self::None);
        };

        let fields = Fields::new("table", &value, &[&["type", "capacity"]])?;
        let capacity = fields.require_size("capacity", 1, MAX_CAPACITY)? as usize;
        match fields.text("type")?.as_deref() {
            None | Some("slots") => Ok(Self::Slots(SlotTable::new(capacity))),
            Some("map") => Ok(Self::Map(MapTable::new(capacity))),
            Some(other) => Err(error(&format!("invalid table: unknown type `{other}`"))),
        }
    }
}

impl<M: Clone> AnyTable<M> {
    /// Forgets every entry.
    pub fn clear(&mut self) {
        match self {
            Self::None => {}
            Self::Slots(table) => table.clear(),
            Self::Map(table) => table.clear(),
        }
    }
}

impl<M: Clone> Table<u128, M, TotalF64> for AnyTable<M> {
    fn probe(&mut self, key: &u128) -> Option<Entry<M, TotalF64>> {
        match self {
            Self::None => None,
            Self::Slots(table) => table.probe(key),
            Self::Map(table) => table.probe(key),
        }
    }

    fn store(&mut self, key: u128, entry: Entry<M, TotalF64>) {
        match self {
            Self::None => {}
            Self::Slots(table) => table.store(key, entry),
            Self::Map(table) => table.store(key, entry),
        }
    }
}

/// The key for `text`, the text of a value of the JavaScript type `kind`: two hashes of 64
/// bits, so that different texts never meet in practice.
#[must_use]
pub fn key(kind: &str, text: &str) -> u128 {
    let half = |salt: u8| {
        let mut hasher = DefaultHasher::new();
        (salt, kind, text).hash(&mut hasher);

        u128::from(hasher.finish())
    };

    (half(0) << 64) | half(1)
}
