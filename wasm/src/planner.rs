//! What the three Monte Carlo tree searches have in common: options, and the choice of a move
//! by temperature.

use game_tree_search::{Gumbel, MctsResult, RootNoise};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::{Failure, MAX_VALUE, array, number, number_in};
use crate::fields::{Fields, whole};
use crate::output::{self, IntoMove, Output};
use crate::random::{AnyRandom, SplitMix64};
use crate::selection::AnySelection;

/// The options that [`Settings::read`] reads.
pub const SETTINGS: [&str; 4] = ["seed", "random", "selection", "rootNoise"];

/// The fields that [`gumbel`] reads.
pub const GUMBEL: [&str; 5] = [
    "simulations",
    "considered",
    "scale",
    "visitOffset",
    "valueScale",
];

/// The most simulations of a Gumbel search. It cannot stop early, not even after an error.
const MAX_SIMULATIONS: u32 = 100_000;

/// The most simulations times root actions of a Gumbel search over a model, since every
/// simulation looks at every root action. The search takes some seconds at this limit.
pub const MAX_ROOT_WORK: usize = 100_000_000;

/// The largest batch.
const MAX_BATCH: u32 = 65_536;

/// The options of every Monte Carlo tree search.
pub struct Settings {
    /// The source of random numbers.
    pub random: AnyRandom,
    /// The rule that chooses a child; `None` for the default of the search.
    pub selection: Option<AnySelection>,
    /// The noise on the priors of the root.
    pub noise: Option<RootNoise>,
}

impl Settings {
    /// Reads the fields [`SETTINGS`] of `options`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    pub fn read(options: &Fields, failure: &Failure) -> Result<Self, JsValue> {
        Ok(Self {
            random: AnyRandom::read(options, failure)?,
            selection: AnySelection::read(options, failure)?,
            noise: noise(options)?,
        })
    }
}

/// Reads the option `rootNoise`: `{ alpha, fraction }`.
fn noise(options: &Fields) -> Result<Option<RootNoise>, JsValue> {
    let Some(value) = options.get("rootNoise")? else {
        return Ok(None);
    };

    let fields = Fields::new("rootNoise", &value, &[&["alpha", "fraction"]])?;
    let default = RootNoise::default();

    Ok(Some(RootNoise {
        alpha: fields.number("alpha", 1e-9, 1e9)?.unwrap_or(default.alpha),
        fraction: fields
            .number("fraction", 0.0, 1.0)?
            .unwrap_or(default.fraction),
    }))
}

/// Reads the option `valueBounds`: `[low, high]`.
///
/// # Errors
///
/// Returns an `Error` if it is something else.
pub fn value_bounds(options: &Fields) -> Result<Option<(f64, f64)>, JsValue> {
    options.read("valueBounds", |value| {
        let bounds = array(value)?;
        let edge = |index| number_in(&bounds.get(index), -MAX_VALUE, MAX_VALUE);
        let (low, high) = (edge(0)?, edge(1)?);
        if bounds.length() != 2 || low >= high {
            return Err("expected [low, high] with low below high".into());
        }

        Ok((low, high))
    })
}

/// Reads the option `batch`.
///
/// # Errors
///
/// Returns an `Error` if it is missing or not a whole number from 1.
pub fn batch(options: &Fields) -> Result<usize, JsValue> {
    Ok(options.require_size("batch", 1, MAX_BATCH)? as usize)
}

/// Reads the options [`GUMBEL`]: the number of simulations and the settings.
///
/// # Errors
///
/// Returns an `Error` if `simulations` is missing or a field does not fit.
pub fn gumbel(options: &Fields) -> Result<(u32, Gumbel), JsValue> {
    /// Products of the settings stay finite.
    const MAX: f64 = 1e9;

    let default = Gumbel::default();
    let scale = |key, default| Ok::<_, JsValue>(options.number(key, 0.0, MAX)?.unwrap_or(default));
    let gumbel = Gumbel {
        considered: options
            .size("considered", 1, u32::MAX)?
            .map_or(default.considered, |considered| considered as usize),
        scale: scale("scale", default.scale)?,
        visit_offset: scale("visitOffset", default.visit_offset)?,
        value_scale: scale("valueScale", default.value_scale)?,
    };

    Ok((
        options.require_size("simulations", 0, MAX_SIMULATIONS)?,
        gumbel,
    ))
}

/// Reads the option `legal`: different actions below `actions`. The default is all of them.
///
/// # Errors
///
/// Returns an `Error` if it is something else.
pub fn legal(options: &Fields, actions: usize) -> Result<Vec<usize>, JsValue> {
    let legal = options.read("legal", |value| {
        let highest = u32::try_from(actions - 1).unwrap_or(u32::MAX);
        let mut seen = vec![false; actions];

        array(value)?
            .iter()
            .map(|action| {
                let action = whole(&action, 0, highest)? as usize;
                if std::mem::replace(&mut seen[action], true) {
                    return Err(format!("the action {action} appears twice"));
                }

                Ok(action)
            })
            .collect()
    })?;

    Ok(legal.unwrap_or_else(|| (0..actions).collect()))
}

/// The last result of a search object, from which `sample` draws.
#[derive(Debug)]
pub struct Last<M>(Option<MctsResult<M>>);

impl<M> Default for Last<M> {
    fn default() -> Self {
        Self(None)
    }
}

impl<M: Clone> Last<M>
where
    Output<M>: Clone,
    M: IntoMove,
{
    /// Keeps `result` and returns its JavaScript form, unless a callback failed.
    ///
    /// # Errors
    ///
    /// Returns the error of a callback.
    pub fn keep(&mut self, result: MctsResult<M>, failure: &Failure) -> Result<JsValue, JsValue> {
        self.0 = None;
        failure.check()?;

        let output = output::tree(&result).into_js();
        self.0 = Some(result);

        Ok(output)
    }

    /// Draws a root move of the last result.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is no result or `temperature` is not a number.
    pub fn sample(
        &self,
        temperature: &JsValue,
        random: &mut SplitMix64,
    ) -> Result<JsValue, JsValue> {
        let result = self
            .0
            .as_ref()
            .ok_or_else(|| error("sample needs the result of a search"))?;
        let temperature = number(temperature)
            .map_err(|message| error(&format!("invalid temperature: {message}")))?;
        let drawn = result.sample(temperature, random.inner());

        Ok(drawn
            .cloned()
            .map_or(JsValue::UNDEFINED, IntoMove::into_move))
    }
}
