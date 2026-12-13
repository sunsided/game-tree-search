//! Monte Carlo tree search over a learned model with chance outcomes: the class
//! `AfterstateMcts`.

use game_tree_search::{self as gts, AfterstateModel, ChancePrediction, MuZeroPuct, Prediction};
use wasm_bindgen::prelude::*;

use crate::callback::{Callback, Failure};
use crate::fields::{Fields, TREE_LIMITS};
use crate::model::{
    MAX_ACTIONS, Reached, model_value, nowhere, optional_weights, part, reached, represent,
};
use crate::planner::{Last, SETTINGS, Settings, legal, value_bounds};
use crate::random::{AnyRandom, SplitMix64};
use crate::selection::AnySelection;

/// The model of JavaScript, with states and afterstates of any kind.
pub struct AnyAfterstateModel {
    /// The number of actions.
    actions: usize,
    /// The number of chance outcomes.
    outcomes: usize,
    /// `represent(observation)`.
    represent: Callback,
    /// `afterstate(state, action)`.
    afterstate: Callback,
    /// `chance(afterstate, outcome)`.
    chance: Callback,
    /// Where the errors go.
    failure: Failure,
}

impl AnyAfterstateModel {
    /// Reads the model `value`.
    fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let fields = Fields::any("model", value)?;

        Ok(Self {
            actions: fields.require_size("actions", 1, MAX_ACTIONS)? as usize,
            outcomes: fields.require_size("outcomes", 1, MAX_ACTIONS)? as usize,
            represent: fields.require_callback("represent", failure)?,
            afterstate: fields.require_callback("afterstate", failure)?,
            chance: fields.require_callback("chance", failure)?,
            failure: failure.clone(),
        })
    }
}

impl AfterstateModel for AnyAfterstateModel {
    type Observation = JsValue;
    type State = JsValue;
    type Afterstate = JsValue;

    fn actions(&self) -> usize {
        self.actions
    }

    fn outcomes(&self) -> usize {
        self.outcomes
    }

    fn represent(&mut self, observation: &JsValue) -> (JsValue, Prediction) {
        represent(&self.represent, observation, self.actions)
    }

    fn afterstate(&mut self, state: &JsValue, action: usize) -> (JsValue, ChancePrediction) {
        let outcomes = self.outcomes;
        let answer = self.afterstate.call(&[state, &action.into()], |value| {
            let probabilities = optional_weights(value, "probabilities", outcomes)?;
            let prediction = ChancePrediction::new(probabilities, model_value(value)?);

            Ok((part(value, "afterstate")?, prediction))
        });

        answer.unwrap_or_else(|| (JsValue::UNDEFINED, ChancePrediction::new(Vec::new(), 0.0)))
    }

    fn chance(&mut self, afterstate: &JsValue, outcome: usize) -> Reached {
        let actions = self.actions;
        let answer = self.chance.call(&[afterstate, &outcome.into()], |value| {
            reached(value, actions)
        });

        answer.unwrap_or_else(nowhere)
    }
}

/// See [`game_tree_search::AfterstateMcts`]. Owns its model.
#[wasm_bindgen]
pub struct AfterstateMcts {
    /// The model.
    model: AnyAfterstateModel,
    /// The search of the crate.
    inner: gts::AfterstateMcts<AnyAfterstateModel, AnySelection, AnyRandom>,
    /// The last result.
    last: Last<usize>,
}

#[wasm_bindgen]
impl AfterstateMcts {
    /// A search with `model`. The options are those of `ModelMcts`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &JsValue, options: &JsValue) -> Result<Self, JsValue> {
        let failure = Failure::default();
        let options = Fields::new("options", options, &[&SETTINGS, &["valueBounds"]])?;
        let settings = Settings::read(&options, &failure)?;
        let selection = settings
            .selection
            .unwrap_or_else(|| AnySelection::MuZeroPuct(MuZeroPuct::default()));
        let mut inner = gts::AfterstateMcts::new()
            .with_selection(selection)
            .with_rng(settings.random);
        if let Some(noise) = settings.noise {
            inner = inner.with_root_noise(noise);
        }
        if let Some((low, high)) = value_bounds(&options)? {
            inner = inner.with_value_bounds(low, high);
        }

        Ok(Self {
            model: AnyAfterstateModel::read(model, &failure)?,
            inner,
            last: Last::default(),
        })
    }

    /// Searches from `observation` until a limit. The options are the limits and `legal`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    pub fn search(&mut self, observation: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
        self.model.failure.check()?;
        let options = Fields::new("options", options, &[&TREE_LIMITS, &["legal"]])?;
        let legal = legal(&options, self.model.actions)?;
        let limit = options.tree_limit(&self.model.failure)?;
        let result = self
            .inner
            .search(&mut self.model, observation, &legal, limit);

        self.last.keep(result, &self.model.failure)
    }

    /// Draws a root action of the last result by its visits.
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
