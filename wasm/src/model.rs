//! Monte Carlo tree search over a learned model: the class `ModelMcts`.

use game_tree_search::{self as gts, Model, MuZeroPuct, Prediction, Side, Step};
use js_sys::Array;
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::{Callback, Failure, MAX_VALUE, array, describe, number_in, side, weights};
use crate::fields::{Fields, TREE_LIMITS};
use crate::planner::{
    GUMBEL, Last, MAX_ROOT_WORK, SETTINGS, Settings, batch, gumbel, legal, value_bounds,
};
use crate::random::{AnyRandom, SplitMix64};
use crate::selection::AnySelection;

/// The most actions or outcomes of a model. Every simulation adds as many nodes.
pub const MAX_ACTIONS: u32 = 65_536;

/// The model of JavaScript, with states of any kind.
pub struct AnyModel {
    /// The number of actions.
    actions: usize,
    /// `represent(observation)`.
    represent: Callback,
    /// `dynamics(state, action)`.
    dynamics: Callback,
    /// `dynamicsBatch(steps)`.
    dynamics_batch: Option<Callback>,
    /// Where the errors go.
    failure: Failure,
    /// Whether the model answers steps without JavaScript, after an error.
    silent: bool,
}

impl AnyModel {
    /// Reads the model `value`.
    fn read(value: &JsValue, failure: &Failure) -> Result<Self, JsValue> {
        let fields = Fields::any("model", value)?;

        Ok(Self {
            actions: fields.require_size("actions", 1, MAX_ACTIONS)? as usize,
            represent: fields.require_callback("represent", failure)?,
            dynamics: fields.require_callback("dynamics", failure)?,
            dynamics_batch: fields.callback("dynamicsBatch", failure)?,
            failure: failure.clone(),
            silent: false,
        })
    }
}

/// A state with the step that leads to it and its prediction.
pub type Reached = (JsValue, Step, Prediction);

impl Model for AnyModel {
    type Observation = JsValue;
    type State = JsValue;

    /// After an error at most 2, so that the rest of a Gumbel search needs little memory.
    fn actions(&self) -> usize {
        if self.silent {
            self.actions.min(2)
        } else {
            self.actions
        }
    }

    fn represent(&mut self, observation: &JsValue) -> (JsValue, Prediction) {
        represent(&self.represent, observation, self.actions)
    }

    fn dynamics(&mut self, state: &JsValue, action: usize) -> Reached {
        self.silent = self.failure.happened();
        let actions = self.actions;
        let answer = self
            .dynamics
            .call(&[state, &action.into()], |value| reached(value, actions));

        answer.unwrap_or_else(nowhere)
    }

    fn dynamics_batch(&mut self, steps: &[(&JsValue, usize)], out: &mut Vec<Reached>) {
        let Some(function) = &self.dynamics_batch else {
            out.extend(
                steps
                    .iter()
                    .map(|&(state, action)| self.dynamics(state, action)),
            );
            return;
        };

        let actions = self.actions;
        let passed: Array = steps
            .iter()
            .map(|&(state, action)| Array::of2(state, &action.into()))
            .collect();
        let answers = function.call(&[&passed], |value| {
            let answers = array(value)?;
            if answers.length() as usize != steps.len() {
                return Err(format!(
                    "expected {} answers, got {}",
                    steps.len(),
                    answers.length()
                ));
            }

            answers
                .iter()
                .map(|answer| reached(&answer, actions))
                .collect::<Result<Vec<_>, _>>()
        });

        match answers {
            Some(answers) => out.extend(answers),
            None => out.extend(steps.iter().map(|_| nowhere())),
        }
    }
}

/// Calls `represent` for the root.
#[must_use]
pub fn represent(
    represent: &Callback,
    observation: &JsValue,
    actions: usize,
) -> (JsValue, Prediction) {
    let root = represent.call(&[observation], |value| {
        Ok((part(value, "state")?, prediction(value, actions)?))
    });

    root.unwrap_or_else(|| (JsValue::UNDEFINED, no_prediction()))
}

/// Reads `{ state, reward, discount, priors, value, toPlay }`.
///
/// # Errors
///
/// Returns a message if a field does not fit.
pub fn reached(value: &JsValue, actions: usize) -> Result<Reached, String> {
    let number = |key, low, default| {
        let field = part(value, key)?;
        if field.is_undefined() {
            return Ok(default);
        }

        number_in(&field, low, -low).map_err(|message| format!("{key}: {message}"))
    };
    let step = Step::new(
        number("reward", -MAX_VALUE, 0.0)?,
        number("discount", -1.0, 1.0)?,
    );

    Ok((part(value, "state")?, step, prediction(value, actions)?))
}

/// The answer of a model after an error.
#[must_use]
pub fn nowhere() -> Reached {
    (JsValue::UNDEFINED, Step::new(0.0, 1.0), no_prediction())
}

/// The prediction of a model after an error.
fn no_prediction() -> Prediction {
    Prediction::new(Vec::new(), 0.0, Side::Max)
}

/// Reads the fields `priors`, `value` and `toPlay`.
fn prediction(value: &JsValue, actions: usize) -> Result<Prediction, String> {
    let to_play = part(value, "toPlay")?;
    let to_play = if to_play.is_undefined() {
        Side::Max
    } else {
        side(&to_play).map_err(|message| format!("toPlay: {message}"))?
    };

    Ok(Prediction::new(
        optional_weights(value, "priors", actions)?,
        model_value(value)?,
        to_play,
    ))
}

/// Reads the list `key` of `count` weights; none if it is missing.
///
/// # Errors
///
/// Returns a message if it is something else.
pub fn optional_weights(value: &JsValue, key: &str, count: usize) -> Result<Vec<f64>, String> {
    let list = part(value, key)?;
    if list.is_undefined() {
        return Ok(Vec::new());
    }

    weights(&list, count).map_err(|message| format!("{key}: {message}"))
}

/// Reads the field `value`.
///
/// # Errors
///
/// Returns a message if it is not a number of a sensible size.
pub fn model_value(value: &JsValue) -> Result<f64, String> {
    number_in(&part(value, "value")?, -MAX_VALUE, MAX_VALUE)
        .map_err(|message| format!("value: {message}"))
}

/// The field `key` of the answer `value`.
///
/// # Errors
///
/// Returns a message if `value` is not an object.
pub fn part(value: &JsValue, key: &str) -> Result<JsValue, String> {
    if !value.is_object() {
        return Err(format!("expected an object, got {}", describe(value)));
    }

    js_sys::Reflect::get(value, &key.into()).map_err(|_| format!("the field {key} is not readable"))
}

/// See [`game_tree_search::ModelMcts`]. Owns its model.
#[wasm_bindgen]
pub struct ModelMcts {
    /// The model.
    model: AnyModel,
    /// The search of the crate.
    inner: gts::ModelMcts<AnyModel, AnySelection, AnyRandom>,
    /// The last result.
    last: Last<usize>,
}

#[wasm_bindgen]
impl ModelMcts {
    /// A search with `model`. The options are `selection`, `rootNoise`, `valueBounds`, and
    /// `seed` or `random`.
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
        let mut inner = gts::ModelMcts::new()
            .with_selection(selection)
            .with_rng(settings.random);
        if let Some(noise) = settings.noise {
            inner = inner.with_root_noise(noise);
        }
        if let Some((low, high)) = value_bounds(&options)? {
            inner = inner.with_value_bounds(low, high);
        }

        Ok(Self {
            model: AnyModel::read(model, &failure)?,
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

    /// Searches as [`ModelMcts::search`] does, but asks the model for `batch` steps in one call.
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = searchBatched)]
    pub fn search_batched(
        &mut self,
        observation: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        self.model.failure.check()?;
        let options = Fields::new("options", options, &[&TREE_LIMITS, &["legal", "batch"]])?;
        let legal = legal(&options, self.model.actions)?;
        let batch = batch(&options)?;
        let limit = options.tree_limit(&self.model.failure)?;
        let result = self
            .inner
            .search_batched(&mut self.model, observation, &legal, batch, limit);

        self.last.keep(result, &self.model.failure)
    }

    /// Searches with sequential halving at the root. The options are `legal`, `simulations` and
    /// the settings of [`game_tree_search::Gumbel`].
    ///
    /// # Errors
    ///
    /// Returns an `Error` for invalid arguments, or the error of a callback.
    #[wasm_bindgen(js_name = searchGumbel)]
    pub fn search_gumbel(
        &mut self,
        observation: &JsValue,
        options: &JsValue,
    ) -> Result<JsValue, JsValue> {
        self.model.failure.check()?;
        let options = Fields::new("options", options, &[&GUMBEL, &["legal"]])?;
        let legal = legal(&options, self.model.actions)?;
        let (simulations, gumbel) = gumbel(&options)?;
        if legal.len().saturating_mul(simulations as usize) > MAX_ROOT_WORK {
            return Err(error(&format!(
                "invalid options: simulations times legal actions must be at most {MAX_ROOT_WORK}"
            )));
        }

        let result =
            self.inner
                .search_gumbel(&mut self.model, observation, &legal, simulations, &gumbel);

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
