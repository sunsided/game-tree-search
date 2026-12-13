//! The learned models of the cases. `tests/games.js` has the same ones.

use game_tree_search::{AfterstateModel, ChancePrediction, Model, Prediction, Side, Step};

use crate::games::mix;

/// `model` and `chanceModel` in `tests/games.js`: states are hashes.
#[derive(Debug, Clone, Copy)]
pub struct Hashes;

/// The actions of the models.
pub const ACTIONS: usize = 4;

/// The chance outcomes of `chanceModel`.
const OUTCOMES: usize = 3;

/// `count` weights from 1 to 5 that depend on `state`.
fn weights(state: u32, count: usize) -> Vec<f64> {
    (0..count)
        .zip(0_u32..)
        .map(|(_, index)| f64::from(mix(state ^ index) % 5 + 1))
        .collect()
}

/// A value from -2 to 2.
fn value(state: u32) -> f64 {
    f64::from(mix(state ^ 0x63) % 129) / 32.0 - 2.0
}

/// The prediction for `state`.
fn predict(state: u32) -> Prediction {
    let side = if mix(state ^ 0x62).is_multiple_of(2) {
        Side::Max
    } else {
        Side::Min
    };

    Prediction::new(weights(state, ACTIONS), value(state), side)
}

/// The state after `index`.
fn next(state: u32, index: usize) -> u32 {
    mix(state ^ (u32::try_from(index).expect("a small index") << 8))
}

/// The state after `index` with its step and prediction.
fn reach(state: u32, index: usize) -> (u32, Step, Prediction) {
    let next = next(state, index);

    (next, Step::new(value(next ^ 0x61), 0.875), predict(next))
}

impl Model for Hashes {
    type Observation = u32;
    type State = u32;

    fn actions(&self) -> usize {
        ACTIONS
    }

    fn represent(&mut self, &observation: &u32) -> (u32, Prediction) {
        (observation, predict(observation))
    }

    fn dynamics(&mut self, &state: &u32, action: usize) -> (u32, Step, Prediction) {
        reach(state, action)
    }
}

impl AfterstateModel for Hashes {
    type Observation = u32;
    type State = u32;
    type Afterstate = u32;

    fn actions(&self) -> usize {
        ACTIONS
    }

    fn outcomes(&self) -> usize {
        OUTCOMES
    }

    fn represent(&mut self, &observation: &u32) -> (u32, Prediction) {
        (observation, predict(observation))
    }

    fn afterstate(&mut self, &state: &u32, action: usize) -> (u32, ChancePrediction) {
        let next = next(state, action);

        (
            next,
            ChancePrediction::new(weights(next, OUTCOMES), value(next)),
        )
    }

    fn chance(&mut self, &afterstate: &u32, outcome: usize) -> (u32, Step, Prediction) {
        reach(afterstate, outcome)
    }
}
