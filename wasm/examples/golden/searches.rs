//! The cases of the searches to some depth.

use game_tree_search::{
    Algorithm, Deepening, MapTable, SearchResult, Searcher, SlotTable, Stats, TotalF64,
    Transpositions, Window, alpha_beta, deepen, expectimax, minimax, mtdf, negamax, pvs,
};
use game_tree_search_wasm::output;
use game_tree_search_wasm::table::AnyTable;
use serde_json::{Value, json};

use crate::games::{TREES, Tree, score};
use crate::{Cases, json_of, named};

/// The result of a search on a [`Tree`].
type Found = SearchResult<u32, TotalF64>;

/// A search of the crate from a position to a depth.
type Search = fn(&Tree, &(u32, u32), u32) -> Found;

/// The JSON form of a result.
fn found(result: &Found) -> Value {
    json_of(output::search(result))
}

/// The roots of the cases.
const ROOTS: [(u32, u32); 3] = [(1, 0), (7, 0), (12, 3)];

/// Adds every case.
pub fn add(cases: &mut Cases) {
    for (name, tree) in TREES {
        for root in ROOTS {
            for depth in [0, 1, 5] {
                functions(cases, (name, tree), root, depth);
            }
            deepening(cases, (name, tree), root);
        }
        searchers(cases, (name, tree));
    }
}

/// Adds the functions that search `root` to `depth`.
fn functions(cases: &mut Cases, (name, tree): (&str, Tree), root: (u32, u32), depth: u32) {
    let searches: [(&str, Search); 6] = [
        ("minimax", minimax),
        ("negamax", negamax),
        ("alphaBeta", alpha_beta),
        ("pvs", pvs),
        ("mtdf", mtdf),
        ("expectimax", expectimax),
    ];
    for (search_name, search) in searches {
        let result = search(&tree, &root, depth);
        cases.call(
            search_name,
            &json!([named(name), root, depth]),
            &found(&result),
        );
    }
}

/// Adds the function `deepen` with and without a limit.
fn deepening(cases: &mut Cases, (name, tree): (&str, Tree), root: (u32, u32)) {
    let full = deepen(&tree, &root, 6, |_: &Stats| false);
    cases.call("deepen", &json!([named(name), root, 6]), &found(&full));

    let limited = deepen(&tree, &root, 12, |stats: &Stats| stats.nodes >= 60);
    let arguments = json!([named(name), root, 12, { "maxNodes": 60 }]);
    cases.call("deepen", &arguments, &found(&limited));
}

/// The tables of the cases, with their options.
fn tables() -> [(Value, AnyTable<u32>); 3] {
    [
        (Value::Null, AnyTable::None),
        (
            json!({ "type": "slots", "capacity": 64 }),
            AnyTable::Slots(SlotTable::new(64)),
        ),
        (
            json!({ "type": "map", "capacity": 100 }),
            AnyTable::Map(MapTable::new(100)),
        ),
    ]
}

/// Adds the class `Searcher` with every algorithm and table.
fn searchers(cases: &mut Cases, (name, tree): (&str, Tree)) {
    for (algorithm_name, algorithm) in [
        ("alphaBeta", Algorithm::AlphaBeta),
        ("pvs", Algorithm::Pvs),
        ("mtdf", Algorithm::Mtdf),
    ] {
        for (table_options, table) in tables() {
            let mut options = json!({ "algorithm": algorithm_name });
            if !table_options.is_null() {
                options["table"] = table_options;
            }
            let searcher = Searcher::with_table(table).with_algorithm(algorithm);
            cases.object(
                "Searcher",
                &json!([named(name), options]),
                &calls(searcher, tree),
            );
        }
    }
}

/// The calls of every method of `searcher`, one after the other with the same table.
fn calls(mut searcher: Searcher<Tree, Transpositions<AnyTable<u32>>>, tree: Tree) -> Vec<Value> {
    let root = ROOTS[0];
    let mut calls = vec![json!([
        "search",
        [root, 6],
        found(&searcher.search(&tree, &root, 6))
    ])];

    let budget = |stats: &Stats| stats.nodes >= 500;
    let deep = searcher.deepen(&tree, &root, 9, budget);
    calls.push(json!(["deepen", [root, 9, { "maxNodes": 500 }], found(&deep)]));

    let placed = searcher.search_in_place(&tree, &root, 7);
    calls.push(json!(["searchInPlace", [root, 7], found(&placed)]));

    searcher.table_mut().clear();
    calls.push(json!(["clearTable", [], null]));

    let hooks = json!({ "proceed": named("untilFive"), "window": named("aspiration") });
    let unlimited = |_: &Stats| false;
    let hooked = searcher.deepen_with(&tree, &root, 8, unlimited, Aspiration);
    calls.push(json!(["deepen", [root, 8, hooks], found(&hooked)]));

    let hooked = searcher.deepen_in_place_with(&tree, &root, 8, unlimited, Aspiration);
    calls.push(json!(["deepenInPlace", [root, 8, hooks], found(&hooked)]));

    calls
}

/// `untilFive` and `aspiration` in `tests/games.js`.
struct Aspiration;

impl Deepening<u32, TotalF64> for Aspiration {
    fn proceed(&mut self, result: &Found) -> bool {
        result.depth < 5
    }

    fn window(&mut self, previous: &Found, attempt: u32) -> Window<TotalF64> {
        let width = f64::from(1_u32 << attempt);

        Window {
            alpha: Some(score(previous.score.get() - width)),
            beta: (attempt < 3).then(|| score(previous.score.get() + width)),
        }
    }
}
