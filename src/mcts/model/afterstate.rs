//! Monte Carlo tree search over a learned model with chance outcomes (Stochastic `MuZero`,
//! Antonoglou et al. 2022): each step splits into the side's action, which leads to an
//! afterstate, and a chance outcome, which leads to the next state.

use alloc::vec::Vec;

use search_core::Budget;

use super::super::policy::{MuZeroPuct, Selection};
use super::super::random::{Random, SplitMix64};
use super::super::{MctsResult, RootNoise, TreeStats};
use super::tree::{Scale, Tree};
use super::{Prediction, Step, check_legal};
use crate::Side;

/// A learned model with chance outcomes to plan with, as Stochastic `MuZero` learns it: a
/// representation for the root, an afterstate function for the side's action, and a chance
/// function for the outcome drawn after it.
///
/// Actions are `0..actions()` and outcomes `0..outcomes()`, both fixed for the model, as a
/// network outputs fixed-size vectors. As for [`Model`](super::Model), only the root's legal
/// actions are known; values and rewards are on the model's scale and from
/// [`Side::Max`]'s view. An afterstate earns no reward and has no discount: both belong to
/// the chance step after it.
pub trait AfterstateModel {
    /// What the model encodes the root from.
    type Observation;
    /// The model's hidden state of a position, where a side chooses an action.
    type State;
    /// The model's hidden state after an action, before the chance outcome.
    type Afterstate;

    /// The number of actions; actions are `0..actions()`.
    fn actions(&self) -> usize;

    /// The number of chance outcomes; outcomes are `0..outcomes()`.
    fn outcomes(&self) -> usize;

    /// The root's hidden state for `observation`, with its prediction.
    fn represent(&mut self, observation: &Self::Observation) -> (Self::State, Prediction);

    /// The afterstate that `action` leads to from `state`, with the prediction of its
    /// outcomes and value.
    fn afterstate(
        &mut self,
        state: &Self::State,
        action: usize,
    ) -> (Self::Afterstate, ChancePrediction);

    /// The state that `outcome` leads to from `afterstate`, with the transition's reward and
    /// discount and the new state's prediction.
    fn chance(
        &mut self,
        afterstate: &Self::Afterstate,
        outcome: usize,
    ) -> (Self::State, Step, Prediction);
}

/// What a model predicts about an afterstate: how likely each outcome is, and its value.
///
/// Non-exhaustive: later versions may predict more. Build it with [`ChancePrediction::new`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChancePrediction {
    /// A probability per outcome, `0..outcomes()`, such as the softmax of a network's chance
    /// logits. The search scales them to sum to one; a wrong number, negative or non-finite
    /// values or only zeros make them uniform.
    pub probabilities: Vec<f64>,
    /// The afterstate's value from [`Side::Max`]'s view, on the model's scale; finite.
    pub value: f64,
}

impl ChancePrediction {
    /// A prediction of outcome `probabilities` and `value`.
    #[must_use]
    pub const fn new(probabilities: Vec<f64>, value: f64) -> Self {
        Self {
            probabilities,
            value,
        }
    }
}

/// A node's hidden state in an [`AfterstateMcts`] tree.
#[derive(Debug, Clone)]
enum Hidden<S, A> {
    /// A state, where a side chooses an action.
    State(S),
    /// An afterstate, where a chance outcome is drawn.
    Afterstate(A),
}

/// Monte Carlo tree search over an [`AfterstateModel`], as Stochastic `MuZero` plans.
///
/// The tree alternates two kinds of nodes. At a state, the side to play chooses an action
/// by the [`Selection`] rule, on Q-values normalised as in [`ModelMcts`](super::ModelMcts).
/// At an afterstate, the search takes the outcome that lags most behind its probability,
/// the highest `probability / (visits + 1)`, ties going to the earliest, as mctx does: no
/// sampling, so the visits follow the probabilities closely. The transition into an
/// afterstate earns `0` with a discount of `1`; the chance step carries the reward and
/// discount. Each simulation makes one model call, and the backup is that of
/// [`ModelMcts`](super::ModelMcts).
///
/// The result lists the root's legal actions. Its [`MctsResult::pv`] alternates actions and
/// outcomes, starting with the best action.
///
/// # Examples
///
/// ```
/// use game_tree_search::{AfterstateMcts, AfterstateModel, ChancePrediction, Prediction, Side, Step, TreeStats};
///
/// /// One bet: action 0 wins 1 for sure, action 1 wins 3 or loses 2 on a coin flip.
/// struct Bet;
///
/// impl AfterstateModel for Bet {
///     type Observation = ();
///     /// Whether the bet is placed.
///     type State = bool;
///     /// The action taken.
///     type Afterstate = usize;
///
///     fn actions(&self) -> usize {
///         2
///     }
///
///     fn outcomes(&self) -> usize {
///         2
///     }
///
///     fn represent(&mut self, (): &()) -> (bool, Prediction) {
///         (false, Prediction::new(vec![0.5, 0.5], 0.0, Side::Max))
///     }
///
///     fn afterstate(&mut self, &done: &bool, action: usize) -> (usize, ChancePrediction) {
///         let action = if done { 2 } else { action };
///         (action, ChancePrediction::new(vec![0.5, 0.5], 0.0))
///     }
///
///     fn chance(&mut self, &action: &usize, outcome: usize) -> (bool, Step, Prediction) {
///         let reward = match (action, outcome) {
///             (0, _) => 1.0,
///             (1, 0) => 3.0,
///             (1, _) => -2.0,
///             _ => 0.0,
///         };
///         (true, Step::new(reward, 1.0), Prediction::new(vec![0.5, 0.5], 0.0, Side::Max))
///     }
/// }
///
/// let budget = |stats: &TreeStats| stats.simulations >= 500;
/// let result = AfterstateMcts::new().search(&mut Bet, &(), &[0, 1], budget);
/// assert_eq!(result.best, Some(0));
/// ```
#[derive(Debug)]
pub struct AfterstateMcts<M: AfterstateModel, S = MuZeroPuct, R = SplitMix64> {
    /// Chooses among the actions at a state.
    selection: S,
    /// Draws the random numbers of the root noise.
    rng: R,
    /// The search tree, kept for its capacity.
    tree: Tree<Hidden<M::State, M::Afterstate>>,
    /// Dirichlet noise mixed into the root's priors at the start of each search, if any.
    noise: Option<RootNoise>,
    /// How Q-values are mapped into `[0, 1]` for selection.
    scale: Scale,
}

impl<M: AfterstateModel> AfterstateMcts<M> {
    /// A search with [`MuZeroPuct`] selection, per-node min-max normalisation, no root noise
    /// and a [`SplitMix64`] generator seeded with `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            selection: MuZeroPuct {
                c_init: 1.25,
                c_base: 19652.0,
            },
            rng: SplitMix64::new(0),
            tree: Tree::new(),
            noise: None,
            scale: Scale::MinMax,
        }
    }
}

impl<M: AfterstateModel> Default for AfterstateMcts<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: AfterstateModel, S: Selection, R: Random> AfterstateMcts<M, S, R> {
    /// This search, choosing actions with `selection`.
    #[must_use]
    pub fn with_selection<S2: Selection>(self, selection: S2) -> AfterstateMcts<M, S2, R> {
        AfterstateMcts {
            selection,
            rng: self.rng,
            tree: self.tree,
            noise: self.noise,
            scale: self.scale,
        }
    }

    /// This search, drawing random numbers from `rng`.
    #[must_use]
    pub fn with_rng<R2: Random>(self, rng: R2) -> AfterstateMcts<M, S, R2> {
        AfterstateMcts {
            selection: self.selection,
            rng,
            tree: self.tree,
            noise: self.noise,
            scale: self.scale,
        }
    }

    /// This search, mixing Dirichlet `noise` into the root's priors at the start of every
    /// search.
    ///
    /// # Panics
    ///
    /// Panics if `noise` is not [`RootNoise::is_valid`].
    #[must_use]
    pub fn with_root_noise(mut self, noise: RootNoise) -> Self {
        assert!(
            noise.is_valid(),
            "root noise needs a finite, positive alpha and a fraction in [0, 1]: {noise:?}"
        );
        self.noise = Some(noise);
        self
    }

    /// This search, mapping Q-values from the known bounds `low..high` onto `[0, 1]`, as
    /// [`ModelMcts::with_value_bounds`](super::ModelMcts::with_value_bounds) does.
    ///
    /// # Panics
    ///
    /// Panics unless `low` and `high` are finite and `low < high`.
    #[must_use]
    pub fn with_value_bounds(mut self, low: f64, high: f64) -> Self {
        assert!(
            low.is_finite() && high.is_finite() && low < high,
            "value bounds must be finite with low < high: {low}..{high}"
        );
        self.scale = Scale::Bounds(low, high);
        self
    }

    /// Searches from `observation` with `model`, running simulations until `budget` is
    /// exhausted, over the root actions `legal`.
    ///
    /// The root, the budget and the result work as in
    /// [`ModelMcts::search`](super::ModelMcts::search). Every simulation adds
    /// [`AfterstateModel::outcomes`] or [`AfterstateModel::actions`] nodes.
    ///
    /// # Panics
    ///
    /// Panics if an action of `legal` is not below [`AfterstateModel::actions`] or appears
    /// twice.
    pub fn search(
        &mut self,
        model: &mut M,
        observation: &M::Observation,
        legal: &[usize],
        mut budget: impl Budget<TreeStats>,
    ) -> MctsResult<usize> {
        check_legal(legal, model.actions());
        let (state, prediction) = model.represent(observation);
        let root = Hidden::State(state);
        self.tree.reset(root, &prediction, legal, model.actions());
        if let Some(noise) = self.noise {
            self.tree.noise_root(&noise, &mut self.rng);
        }

        while self.tree.has_actions() && !budget.exhausted(&self.tree.stats) {
            self.simulate(model);
        }

        self.tree.result()
    }

    /// One simulation: select an untried action or outcome, ask the model, expand, back up.
    fn simulate(&mut self, model: &mut M) {
        let (selection, scale) = (&self.selection, self.scale);
        let leaf = self.tree.select(|tree, index| match tree.hidden(index) {
            Some(Hidden::Afterstate(_)) => tree.choose_chance(index),
            _ => tree.choose(index, selection, scale),
        });

        let value = match self.tree.transition() {
            (Hidden::State(state), action) => {
                let (afterstate, chance) = model.afterstate(state, action);
                let prediction = Prediction::new(chance.probabilities, chance.value, Side::Max);
                let hidden = Hidden::Afterstate(afterstate);
                let step = Step::new(0.0, 1.0);
                self.tree
                    .expand(leaf, hidden, &step, &prediction, model.outcomes());

                prediction.value
            }
            (Hidden::Afterstate(afterstate), outcome) => {
                let (state, step, prediction) = model.chance(afterstate, outcome);
                self.tree.expand(
                    leaf,
                    Hidden::State(state),
                    &step,
                    &prediction,
                    model.actions(),
                );

                prediction.value
            }
        };
        self.tree.backup(value);
    }
}

/// Unit tests for the choice of chance outcomes.
#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::super::super::gumbel::Halving;
    use super::{AfterstateMcts, AfterstateModel, ChancePrediction, Prediction, Side, Step};
    use crate::TreeStats;

    /// One action, then a draw of outcome 0 with probability `0.75` or 1 with `0.25`, and
    /// nothing after.
    struct Biased;

    impl AfterstateModel for Biased {
        type Observation = ();
        type State = ();
        type Afterstate = ();

        fn actions(&self) -> usize {
            1
        }

        fn outcomes(&self) -> usize {
            2
        }

        fn represent(&mut self, (): &()) -> ((), Prediction) {
            ((), Prediction::new(vec![1.0], 0.0, Side::Max))
        }

        fn afterstate(&mut self, (): &(), _: usize) -> ((), ChancePrediction) {
            ((), ChancePrediction::new(vec![3.0, 1.0], 0.0))
        }

        fn chance(&mut self, (): &(), _: usize) -> ((), Step, Prediction) {
            (
                (),
                Step::new(0.0, 1.0),
                Prediction::new(vec![1.0], 0.0, Side::Max),
            )
        }
    }

    /// The outcomes are visited in the order of mctx's `argmax(p / (n + 1))`, the earliest on
    /// ties: after eight draws, six of outcome 0 and two of outcome 1.
    #[test]
    fn outcomes_follow_their_probabilities() {
        let mut search = AfterstateMcts::new();
        let budget = |stats: &TreeStats| stats.simulations >= 9;
        let result = search.search(&mut Biased, &(), &[0], budget);
        assert_eq!(result.pv[..2], [0, 0]);

        let afterstate = search.tree.children(0).start;
        let outcomes = search.tree.children(afterstate);
        let visits: Vec<u32> = outcomes.map(|child| search.tree.visits(child)).collect();
        assert_eq!(visits, [6, 2]);
    }
}
