//! The value of a new leaf: one at a time ([`AnyEvaluator`]) or in batches
//! ([`BatchFunction`]).

use game_tree_search::{
    BatchEvaluator, BatchLeaf, Evaluation, Evaluator, Random, Rollout, StaticValue,
};
use js_sys::{Array, Reflect};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::{Callback, Failure, array, describe, number_in, weights};
use crate::fields::Fields;
use crate::game::{AnyGame, Move, Position, move_array};
use crate::output::object;

/// Any evaluator of single leaves.
#[derive(Debug, Clone)]
pub enum AnyEvaluator {
    /// Random moves to the end of the game.
    Rollout(Rollout<Move>),
    /// The evaluation of the game.
    Static(StaticValue),
    /// An object of the caller.
    Custom {
        /// `evaluate(position)`.
        evaluate: Callback,
        /// `priors(position, moves)`.
        priors: Option<Callback>,
    },
}

impl AnyEvaluator {
    /// Reads the option `evaluator` of `options`; the default is a rollout.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    pub fn read(options: &Fields, failure: &Failure) -> Result<Self, JsValue> {
        let Some(value) = options.get("evaluator")? else {
            return Ok(Self::Rollout(Rollout::default()));
        };

        let fields = Fields::any("evaluator", &value)?;
        match fields.text("type")?.as_deref() {
            None => Ok(Self::Custom {
                evaluate: fields.require_callback("evaluate", failure)?,
                priors: fields.callback("priors", failure)?,
            }),
            Some("rollout") => {
                let fields = Fields::new("evaluator", &value, &[&["type", "maxPlies"]])?;
                let plies = fields.size("maxPlies", 0, u32::MAX)?;

                Ok(Self::Rollout(
                    plies.map_or_else(Rollout::default, Rollout::new),
                ))
            }
            Some("static") => {
                Fields::new("evaluator", &value, &[&["type"]])?;

                Ok(Self::Static(StaticValue))
            }
            Some(other) => Err(error(&format!("invalid evaluator: unknown type `{other}`"))),
        }
    }
}

impl Evaluator<AnyGame> for AnyEvaluator {
    fn evaluate<R: Random>(
        &mut self,
        game: &AnyGame,
        position: &Position,
        random: &mut R,
    ) -> Evaluation {
        match self {
            Self::Rollout(rollout) => rollout.evaluate(game, position, random),
            Self::Static(value) => value.evaluate(game, position, random),
            Self::Custom { evaluate, .. } => {
                let value = evaluate.call(&[position.value()], reward);

                Evaluation::new(value.unwrap_or(0.5))
            }
        }
    }

    fn priors(&mut self, _: &AnyGame, position: &Position, moves: &[Move], priors: &mut Vec<f64>) {
        if let Self::Custom {
            priors: Some(function),
            ..
        } = self
        {
            let arguments = [position.value(), &move_array(moves)];
            let found = function.call(&arguments, |value| weights(value, moves.len()));
            priors.extend(found.unwrap_or_default());
        }
    }
}

/// Reads a reward: a number from 0 to 1.
fn reward(value: &JsValue) -> Result<f64, String> {
    number_in(value, 0.0, 1.0)
}

/// `evaluateBatch(leaves)`, which values several leaves in one call.
#[derive(Debug)]
pub struct BatchFunction(pub Callback);

/// What `evaluateBatch` returned: the values and the priors of all leaves in one list.
type Batch = (Vec<f64>, Vec<f64>);

impl BatchEvaluator<AnyGame> for BatchFunction {
    fn evaluate_batch(
        &mut self,
        _: &AnyGame,
        leaves: &[BatchLeaf<'_, Position, Move>],
        values: &mut Vec<f64>,
        priors: &mut Vec<f64>,
    ) {
        let passed: Array = leaves.iter().map(leaf).collect();
        let sizes: Vec<_> = leaves.iter().map(|leaf| leaf.moves.len()).collect();
        if let Some(batch) = self.0.call(&[&passed], |value| read_batch(value, &sizes)) {
            values.extend(batch.0);
            priors.extend(batch.1);
        }
    }
}

/// The JavaScript form of a leaf.
fn leaf(leaf: &BatchLeaf<'_, Position, Move>) -> JsValue {
    object([
        ("position", leaf.position.value().clone()),
        ("moves", move_array(leaf.moves).into()),
    ])
}

/// Reads `{ values, priors }` for leaves with as many moves as `sizes` says.
fn read_batch(value: &JsValue, sizes: &[usize]) -> Result<Batch, String> {
    if !value.is_object() {
        return Err(format!("expected an object, got {}", describe(value)));
    }

    let field = |key: &str| {
        Reflect::get(value, &key.into()).map_err(|_| format!("the field {key} is not readable"))
    };
    let values = weights(&field("values")?, sizes.len()).map_err(|e| format!("values: {e}"))?;
    if values.iter().any(|&value| value > 1.0) {
        return Err("values: expected numbers from 0 to 1".into());
    }

    let priors = field("priors")?;
    if priors.is_undefined() {
        return Ok((values, Vec::new()));
    }

    let lists = array(&priors).map_err(|e| format!("priors: {e}"))?;
    if lists.length() as usize != sizes.len() {
        return Err(format!(
            "priors: expected {} lists, got {}",
            sizes.len(),
            lists.length()
        ));
    }

    let mut flat = Vec::new();
    for (list, &size) in lists.iter().zip(sizes) {
        flat.extend(weights(&list, size).map_err(|e| format!("priors: {e}"))?);
    }

    Ok((values, flat))
}
