//! Prints what the package must return, as JSON for `tests/golden.test.js`.
//!
//! The expected results come from direct calls of [`game_tree_search`] on this machine, not
//! from the WebAssembly module. Each case is the name of a JavaScript function, its arguments
//! and the expected result, or the name of a class, the arguments of its constructor and the
//! calls with their results. `{ "$name": name }` stands for an object in `tests/games.js` that
//! does the same as its namesake in [`games`] or [`models`], and `{ "$random": seed }` for a
//! `SplitMix64`.

mod games;
mod models;
mod planners;
mod searches;
mod trees;

use game_tree_search::{Random, SplitMix64};
use game_tree_search_wasm::output::Output;
use serde::Serialize;
use serde_json::{Map, Value, json};

/// The expected results of all cases.
#[derive(Default)]
struct Cases(Vec<Value>);

impl Cases {
    /// Adds a call of a function.
    fn call(&mut self, name: &str, arguments: &Value, expected: &Value) {
        self.0
            .push(json!({ "name": name, "arguments": arguments, "expected": expected }));
    }

    /// Adds an object and calls of its methods, each `[method, arguments, result]`.
    fn object(&mut self, name: &str, arguments: &Value, calls: &[Value]) {
        self.0
            .push(json!({ "name": name, "arguments": arguments, "calls": calls }));
    }
}

/// The object `name` in `tests/games.js`.
fn named(name: &str) -> Value {
    json!({ "$name": name })
}

/// The JSON form of a result.
fn json_of<M: Serialize>(output: Output<M>) -> Value {
    match output {
        Output::Number(number) => json!(number),
        Output::Flag(flag) => json!(flag),
        Output::Word(word) => json!(word),
        Output::Move(mv) => json!(mv),
        Output::List(items) => items.into_iter().map(json_of).collect(),
        Output::Object(fields) => {
            let fields = fields
                .into_iter()
                .map(|(key, value)| (key.to_owned(), json_of(value)));

            Value::Object(fields.collect::<Map<_, _>>())
        }
    }
}

/// Adds the random numbers of a seed.
fn add_random(cases: &mut Cases) {
    let mut random = SplitMix64::new(42);
    // JSON numbers would lose bits of the 64.
    let bits = random.next_u64().to_string();
    let calls = [
        json!(["nextU64", [], bits]),
        json!(["below", [1000], random.below(1000)]),
        json!(["below", [7], random.below(7)]),
    ];
    cases.object("SplitMix64", &json!([42]), &calls);
}

fn main() {
    let mut cases = Cases::default();
    searches::add(&mut cases);
    trees::add(&mut cases);
    planners::add(&mut cases);
    add_random(&mut cases);

    println!("{}", Value::from(cases.0));
}
