//! Monte Carlo tree search over the rules of a game: the class `Mcts`.

use game_tree_search::{self as gts, Uct};
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::Failure;
use crate::evaluator::{AnyEvaluator, BatchFunction};
use crate::fields::{Fields, TREE_LIMITS};
use crate::game::{AnyGame, Move, Position, moves};
use crate::planner::{GUMBEL, Last, SETTINGS, Settings, batch, gumbel};
use crate::random::{AnyRandom, SplitMix64};
use crate::selection::AnySelection;

/// See [`game_tree_search::Mcts`]. Owns its game.
#[wasm_bindgen]
pub struct Mcts {
    /// The game.
    game: AnyGame,
    /// The search of the crate.
    inner: gts::Mcts<AnyGame, AnyEvaluator, AnySelection, AnyRandom>,
    /// The last result.
    last: Last<Move>,
}

#[wasm_bindgen]
impl Mcts {
    /// A search for `game`. The options are `evaluator`, `selection`, `rootNoise`, and `seed` or
    /// `random`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments.
    #[wasm_bindgen(constructor)]
    pub fn new(game: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let options = Fields::new("options", options, &[&SETTINGS, &["evaluator"]])?;
        let settings = Settings::read(&options, &failure)?;
        let selection = settings
            .selection
            .unwrap_or_else(|| AnySelection::Uct(Uct::default()));
        let inner = gts::Mcts::new()
            .with_evaluator(AnyEvaluator::read(&options, &failure)?)
            .with_selection(selection)
            .with_rng(settings.random);

        Ok(Self {
            game: AnyGame::read(game, &["reward"], &failure)?,
            inner: match settings.noise {
                Some(noise) => inner.with_root_noise(noise),
                None => inner,
            },
            last: Last::default(),
        })
    }

    /// Searches `position` until a limit. The options are the limits.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn search(&mut self, position: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
        let failure = self.game.failure();
        failure.check()?;
        let limit = Fields::new("options", options, &[&TREE_LIMITS])?.tree_limit(failure)?;
        let result = self
            .inner
            .search(&self.game, &Position::root(position), limit);

        self.last.keep(result, self.game.failure())
    }

    /// Searches as [`Mcts::search`] does, but values several leaves in one call. The options are
    /// the limits, `batch` and `evaluateBatch`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = searchBatched)]
    pub fn search_batched(
        &mut self,
        position: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        let failure = self.game.failure();
        failure.check()?;
        let known: [&[&str]; 2] = [&TREE_LIMITS, &["batch", "evaluateBatch"]];
        let options = Fields::new("options", options, &known)?;
        let batch = batch(&options)?;
        let mut evaluator = BatchFunction(options.require_callback("evaluateBatch", failure)?);
        let limit = options.tree_limit(failure)?;
        let root = Position::root(position);
        let result = self
            .inner
            .search_batched(&self.game, &root, batch, &mut evaluator, limit);

        self.last.keep(result, self.game.failure())
    }

    /// Searches with sequential halving at the root. The options are `simulations` and the
    /// settings of [`game_tree_search::Gumbel`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = searchGumbel)]
    pub fn search_gumbel(
        &mut self,
        position: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        self.game.failure().check()?;
        let (simulations, gumbel) = gumbel(&Fields::new("options", options, &[&GUMBEL])?)?;
        let root = Position::root(position);
        let result = self
            .inner
            .search_gumbel(&self.game, &root, simulations, &gumbel);

        self.last.keep(result, self.game.failure())
    }

    /// Keeps the part of the tree below `played`, the moves since the last search.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `played` is not an array of moves, or the error of a callback.
    pub fn advance(&mut self, played: &JsValue) -> Result<bool, JsValue> {
        self.game.failure().check()?;
        let played =
            moves(played).map_err(|message| error(&format!("invalid moves: {message}")))?;

        Ok(self.inner.advance(&played))
    }

    /// Draws a root move of the last result by its visits.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is no result or `temperature` is not a number.
    pub fn sample(
        &self,
        temperature: &JsValue,
        random: &mut SplitMix64,
    ) -> Result<JsValue, JsValue> {
        self.last.sample(temperature, random)
    }
}
