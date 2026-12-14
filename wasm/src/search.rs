//! The searches without state: one function each.

use game_tree_search::{self as gts, SearchResult, TotalF64};
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::Failure;
use crate::fields::whole;
use crate::game::{AnyGame, MAX_PLIES, Move, Position};
use crate::output;
use crate::searcher::Searcher;

/// A search of the crate from a position to a depth.
type Search = fn(&AnyGame, &Position, u32) -> SearchResult<Move, TotalF64>;

/// Runs `search` on `game`, which must have the methods in `needed`.
fn run(
    search: Search,
    needed: &[&str],
    game: &JsValue,
    position: &JsValue,
    depth: &JsValue,
) -> Result<JsValue, JsValue> {
    let failure = Failure::default();
    let game = AnyGame::read(game, needed, &failure)?;
    let depth = read_depth("depth", depth)?;
    let result = search(&game, &Position::root(position), depth);
    failure.check()?;

    Ok(output::search(&result).into_js())
}

/// Reads the depth argument `name`.
///
/// # Errors
///
/// Returns an `Error` if `value` is not a whole number from 0 to [`MAX_PLIES`].
pub fn read_depth(name: &str, value: &JsValue) -> Result<u32, JsValue> {
    whole(value, 0, MAX_PLIES).map_err(|message| error(&format!("invalid {name}: {message}")))
}

/// See [`game_tree_search::minimax()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn minimax(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::minimax, &[], game, position, depth)
}

/// See [`game_tree_search::negamax()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn negamax(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::negamax, &[], game, position, depth)
}

/// See [`game_tree_search::alpha_beta()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen(js_name = alphaBeta)]
pub fn alpha_beta(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::alpha_beta, &[], game, position, depth)
}

/// See [`game_tree_search::pvs()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn pvs(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::pvs, &[], game, position, depth)
}

/// See [`game_tree_search::mtdf()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn mtdf(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::mtdf, &[], game, position, depth)
}

/// See [`game_tree_search::expectimax()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn expectimax(game: &JsValue, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
    run(gts::expectimax, &["outcomes"], game, position, depth)
}

/// See [`game_tree_search::deepen()`].
///
/// # Errors
///
/// Returns an `Error` for invalid arguments, or the error of a callback.
#[wasm_bindgen]
pub fn deepen(
    game: &JsValue,
    position: &JsValue,
    #[wasm_bindgen(js_name = maxDepth)] max_depth: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    Searcher::new(game, &JsValue::UNDEFINED)?.deepen(position, max_depth, options)
}
