//! The search that keeps its table and buffers: the class `Searcher`.

use game_tree_search::{
    self as gts, Algorithm, Deepening, SearchResult, TotalF64, Transpositions, Window,
};
use wasm_bindgen::prelude::*;

use crate::bridge::{Limit, error};
use crate::callback::{Callback, Failure, boolean, number};
use crate::fields::{Fields, LIMITS};
use crate::game::{AnyGame, Move, Position};
use crate::output;
use crate::search::read_depth;
use crate::table::AnyTable;

/// See [`game_tree_search::Searcher`]. Owns its game.
#[wasm_bindgen]
pub struct Searcher {
    /// The game.
    game: AnyGame,
    /// The searcher of the crate.
    inner: gts::Searcher<AnyGame, Transpositions<AnyTable>>,
}

#[wasm_bindgen]
impl Searcher {
    /// A searcher for `game`. The options are `algorithm` and `table`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments.
    #[wasm_bindgen(constructor)]
    pub fn new(game: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let options = Fields::new("options", options, &[&["algorithm", "table"]])?;
        let table = AnyTable::read(&options)?;
        let needed: &[&str] = match table {
            AnyTable::None => &[],
            _ => &["key"],
        };
        let game = AnyGame::read(game, needed, &Failure::default())?;
        let inner = gts::Searcher::with_table(table).with_algorithm(algorithm(&options)?);

        Ok(Self { game, inner })
    }

    /// Searches `position` to `depth`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn search(&mut self, position: &JsValue, depth: &JsValue) -> Result<JsValue, JsValue> {
        self.game.failure().check()?;
        let depth = read_depth("depth", depth)?;
        let result = self
            .inner
            .search(&self.game, &Position::root(position), depth);

        self.finish(&result)
    }

    /// Searches as [`Searcher::search`] does, but changes `position` with `make` and `unmake`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = searchInPlace)]
    pub fn search_in_place(
        &mut self,
        position: &JsValue,
        depth: &JsValue,
    ) -> Result<JsValue, JsValue> {
        self.game.failure().check()?;
        self.game.check_in_place()?;
        let depth = read_depth("depth", depth)?;
        let result = self
            .inner
            .search_in_place(&self.game, &Position::root(position), depth);

        self.finish(&result)
    }

    /// Searches `position` one ply deeper at a time. The options are the limits, `proceed` and
    /// `window`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn deepen(
        &mut self,
        position: &JsValue,
        #[wasm_bindgen(js_name = maxDepth)] max_depth: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let (depth, limit, hook) = self.deepening(max_depth, options)?;
        let root = Position::root(position);
        let result = self
            .inner
            .deepen_with(&self.game, &root, depth, limit, hook);

        self.finish(&result)
    }

    /// Searches as [`Searcher::deepen`] does, but changes `position` with `make` and `unmake`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = deepenInPlace)]
    pub fn deepen_in_place(
        &mut self,
        position: &JsValue,
        #[wasm_bindgen(js_name = maxDepth)] max_depth: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        self.game.check_in_place()?;
        let (depth, limit, hook) = self.deepening(max_depth, options)?;
        let root = Position::root(position);
        let result = self
            .inner
            .deepen_in_place_with(&self.game, &root, depth, limit, hook);

        self.finish(&result)
    }

    /// Forgets every entry of the table.
    #[wasm_bindgen(js_name = clearTable)]
    pub fn clear_table(&mut self) {
        self.inner.table_mut().clear();
    }
}

impl Searcher {
    /// Reads the arguments of a deepening search.
    fn deepening(
        &self,
        max_depth: &JsValue,
        options: &JsValue,
    ) -> Result<(u32, Limit, Hook), JsValue> {
        let failure = self.game.failure();
        failure.check()?;
        let options = Fields::new("options", options, &[&LIMITS, &["proceed", "window"]])?;
        let hook = Hook {
            proceed: options.callback("proceed", failure)?,
            window: options.callback("window", failure)?,
        };

        Ok((
            read_depth("maxDepth", max_depth)?,
            options.limit(failure)?,
            hook,
        ))
    }

    /// The JavaScript form of `result`, unless a callback failed.
    fn finish(&self, result: &SearchResult<Move, TotalF64>) -> Result<JsValue, JsValue> {
        self.game.failure().check()?;

        Ok(output::search(result).into_js())
    }
}

/// Reads the option `algorithm`.
fn algorithm(options: &Fields) -> Result<Algorithm, JsValue> {
    match options.text("algorithm")?.as_deref() {
        None | Some("alphaBeta") => Ok(Algorithm::AlphaBeta),
        Some("pvs") => Ok(Algorithm::Pvs),
        Some("mtdf") => Ok(Algorithm::Mtdf),
        Some(other) => Err(error(&format!(
            "invalid options: unknown algorithm `{other}`"
        ))),
    }
}

/// The functions that steer a deepening search.
struct Hook {
    /// `proceed(result)`.
    proceed: Option<Callback>,
    /// `window(previous, attempt)`.
    window: Option<Callback>,
}

impl Deepening<Move, TotalF64> for Hook {
    fn proceed(&mut self, result: &SearchResult<Move, TotalF64>) -> bool {
        self.proceed.as_ref().is_none_or(|proceed| {
            proceed
                .call(&[&output::search(result).into_js()], boolean)
                .unwrap_or(false)
        })
    }

    fn window(
        &mut self,
        previous: &SearchResult<Move, TotalF64>,
        attempt: u32,
    ) -> Window<TotalF64> {
        self.window
            .as_ref()
            .and_then(|window| {
                let previous = output::search(previous).into_js();
                window.call(&[&previous, &attempt.into()], read_window)
            })
            .unwrap_or(Window::FULL)
    }
}

/// Reads a window: `{ alpha, beta }`, where a missing side is open, or `undefined`.
fn read_window(value: &JsValue) -> Result<Window<TotalF64>, String> {
    let describe_error = |error: JsValue| {
        js_sys::Error::from(error)
            .message()
            .as_string()
            .unwrap_or_default()
    };
    let fields = Fields::new("window", value, &[&["alpha", "beta"]]).map_err(describe_error)?;
    let edge = |key| {
        let edge = fields.read(key, number).map_err(describe_error)?;

        Ok::<_, String>(edge.and_then(TotalF64::new))
    };
    let window = Window {
        alpha: edge("alpha")?,
        beta: edge("beta")?,
    };
    if let (Some(alpha), Some(beta)) = (window.alpha, window.beta)
        && alpha >= beta
    {
        return Err("alpha must be below beta".into());
    }

    Ok(window)
}
