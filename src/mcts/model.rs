//! Monte Carlo tree search over a learned model (`MuZero`, Schrittwieser et al. 2020): the
//! search plans with a model's hidden states, rewards and predictions instead of a game's
//! rules.

mod afterstate;
mod batch;
mod gumbel;
mod tree;

use alloc::vec;
use alloc::vec::Vec;

use search_core::Budget;

use super::policy::{MuZeroPuct, Selection};
use super::random::{Random, SplitMix64};
use super::{MctsResult, RootNoise, TreeStats};
use crate::Side;
pub use afterstate::{AfterstateMcts, AfterstateModel, ChancePrediction};
use tree::{Scale, Tree};

/// A learned model to plan with: a representation function for the root, and dynamics
/// with prediction for every step after it.
///
/// Actions are the indices `0..actions()`, as a policy network outputs a fixed-size vector.
/// Which actions are legal is known only at the root, where [`ModelMcts::search`] takes
/// them; below the root, the search trusts the model. Values and rewards are on the model's
/// own scale and from [`Side::Max`]'s view; [`Prediction::to_play`] says who chooses. A
/// one-player model answers [`Side::Max`] everywhere.
///
/// The methods take `&mut self`, so a model can keep scratch buffers or a device handle.
pub trait Model {
    /// What the model encodes the root from, such as the current board or a history of
    /// observations.
    type Observation;
    /// The model's hidden state of a position. The search keeps one per expanded node.
    type State;

    /// The number of actions; actions are `0..actions()`. Fixed for the model.
    fn actions(&self) -> usize;

    /// The root's hidden state for `observation`, with its prediction.
    fn represent(&mut self, observation: &Self::Observation) -> (Self::State, Prediction);

    /// The state that `action` leads to from `state`, with the transition's reward and
    /// discount and the new state's prediction.
    fn dynamics(&mut self, state: &Self::State, action: usize) -> (Self::State, Step, Prediction);

    /// The answers to several [`Model::dynamics`] calls at once, appended to `out` in the
    /// order of `steps`, which pairs each state with its action: one call per batch, as a
    /// network on a GPU wants. See [`ModelMcts::search_batched`].
    ///
    /// The default calls [`Model::dynamics`] for each step. An override must append exactly
    /// one answer per step.
    fn dynamics_batch(
        &mut self,
        steps: &[(&Self::State, usize)],
        out: &mut Vec<(Self::State, Step, Prediction)>,
    ) {
        out.extend(
            steps
                .iter()
                .map(|&(state, action)| self.dynamics(state, action)),
        );
    }
}

/// What a model's prediction function says about a hidden state.
///
/// Non-exhaustive: later versions may predict more. Build it with [`Prediction::new`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Prediction {
    /// A prior per action, `0..actions()`, such as a policy network's softmax output. The
    /// search scales them to sum to one; a wrong number, negative or non-finite values or
    /// only zeros make them uniform.
    pub priors: Vec<f64>,
    /// The state's value from [`Side::Max`]'s view, on the model's scale; finite.
    pub value: f64,
    /// The side that chooses the next action.
    pub to_play: Side,
}

impl Prediction {
    /// A prediction of `priors`, `value` and the side `to_play`.
    #[must_use]
    pub const fn new(priors: Vec<f64>, value: f64, to_play: Side) -> Self {
        Self {
            priors,
            value,
            to_play,
        }
    }
}

/// What a transition earned: its reward, and the discount on everything after it.
///
/// Non-exhaustive: later versions may describe transitions further. Build it with
/// [`Step::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Step {
    /// [`Side::Max`]'s reward for the transition, on the model's scale; finite.
    pub reward: f64,
    /// The factor on the next state's value, finite; `1` for board games, below `1` for
    /// discounted returns.
    pub discount: f64,
}

impl Step {
    /// A transition with `reward` and `discount`.
    #[must_use]
    pub const fn new(reward: f64, discount: f64) -> Self {
        Self { reward, discount }
    }
}

/// Monte Carlo tree search over a learned [`Model`], as `MuZero` plans.
///
/// Each simulation descends from the root by the [`Selection`] rule, [`MuZeroPuct`] by
/// default, to an action not tried yet. It asks [`Model::dynamics`] for the state that
/// action leads to, adds a node with that hidden state, and backs the predicted value up
/// the path: each node adds the value from it on, and its parent sees
/// `reward + discount * value` (mctx's `backward`). Every node keeps its hidden state, so a
/// simulation costs exactly one model call.
///
/// Values have no fixed range, so selection sees Q-values mapped into `[0, 1]`: by default
/// per node, between the lowest and the highest of the node's own value and its visited
/// children's Q-values (mctx's `qtransform_by_parent_and_siblings`), or from known bounds
/// set with [`ModelMcts::with_value_bounds`]. The rule then compares them for the side to
/// choose, as [`Mcts`](super::Mcts) does. Where all values are equal, every visited child
/// reads as the worst for either side, as in mctx. The parent's statistics that the rule
/// sees hold its visits; its value stays on the model's scale.
///
/// The result is an [`MctsResult`] over action indices, its values on the model's scale.
/// The root's own prediction is not a simulation: the root's visits are the simulations, as
/// in [`Mcts`](super::Mcts), where mctx counts the prediction as one more. The tree is
/// rebuilt for every search, in buffers kept between searches.
///
/// # Examples
///
/// ```
/// use game_tree_search::{Model, ModelMcts, Prediction, Side, Step, TreeStats};
///
/// /// A one-player chain: action 1 earns a reward of 1, action 0 nothing.
/// struct Chain;
///
/// impl Model for Chain {
///     type Observation = ();
///     type State = ();
///
///     fn actions(&self) -> usize {
///         2
///     }
///
///     fn represent(&mut self, (): &()) -> ((), Prediction) {
///         ((), Prediction::new(vec![0.5, 0.5], 0.0, Side::Max))
///     }
///
///     fn dynamics(&mut self, (): &(), action: usize) -> ((), Step, Prediction) {
///         let reward = if action == 1 { 1.0 } else { 0.0 };
///         ((), Step::new(reward, 0.5), Prediction::new(vec![0.5, 0.5], 0.0, Side::Max))
///     }
/// }
///
/// let mut mcts = ModelMcts::new();
/// let budget = |stats: &TreeStats| stats.simulations >= 200;
/// let result = mcts.search(&mut Chain, &(), &[0, 1], budget);
/// assert_eq!(result.best, Some(1));
/// // Taking action 1 earns 1 more than action 0 from the same state, so its mean Q is higher.
/// assert!(result.root[1].mean() > result.root[0].mean());
/// ```
#[derive(Debug)]
pub struct ModelMcts<M: Model, S = MuZeroPuct, R = SplitMix64> {
    /// Chooses among the children of a node.
    selection: S,
    /// Draws the random numbers of the root noise.
    rng: R,
    /// The search tree, kept for its capacity.
    tree: Tree<M::State>,
    /// Dirichlet noise mixed into the root's priors at the start of each search, if any.
    noise: Option<RootNoise>,
    /// How Q-values are mapped into `[0, 1]` for selection.
    scale: Scale,
}

impl<M: Model> ModelMcts<M> {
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

impl<M: Model> Default for ModelMcts<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: Model, S: Selection, R: Random> ModelMcts<M, S, R> {
    /// This search, choosing children with `selection`.
    #[must_use]
    pub fn with_selection<S2: Selection>(self, selection: S2) -> ModelMcts<M, S2, R> {
        ModelMcts {
            selection,
            rng: self.rng,
            tree: self.tree,
            noise: self.noise,
            scale: self.scale,
        }
    }

    /// This search, drawing random numbers from `rng`.
    #[must_use]
    pub fn with_rng<R2: Random>(self, rng: R2) -> ModelMcts<M, S, R2> {
        ModelMcts {
            selection: self.selection,
            rng,
            tree: self.tree,
            noise: self.noise,
            scale: self.scale,
        }
    }

    /// This search, mixing Dirichlet `noise` into the root's priors at the start of every
    /// search, as in `MuZero`'s self-play.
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

    /// This search, mapping Q-values from the known bounds `low..high` onto `[0, 1]` for
    /// selection, instead of per node between the lowest and highest seen. `MuZero` does so
    /// for board games, whose values lie between a loss and a win.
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
    /// The root's children are the `legal` actions, in that order, which is also the order
    /// of [`MctsResult::root`]; their priors are scaled to sum to one among them. Below the
    /// root, every action of the model is a child. The budget is asked before every
    /// simulation, so a limit of `n` simulations runs exactly `n`; bound memory by also
    /// limiting [`TreeStats::nodes`], as every simulation adds [`Model::actions`] nodes.
    /// Without legal actions, the search runs no simulation and returns no best action.
    ///
    /// The result's values are on the model's scale: [`MoveStats::mean`](super::MoveStats::mean)
    /// is a root action's mean Q-value, and [`MctsResult::value`] the root's mean value, its
    /// own prediction before the first simulation.
    ///
    /// # Panics
    ///
    /// Panics if an action of `legal` is not below [`Model::actions`] or appears twice.
    pub fn search(
        &mut self,
        model: &mut M,
        observation: &M::Observation,
        legal: &[usize],
        mut budget: impl Budget<TreeStats>,
    ) -> MctsResult<usize> {
        self.begin(model, observation, legal);
        while self.tree.has_actions() && !budget.exhausted(&self.tree.stats) {
            let (selection, scale) = (&self.selection, self.scale);
            let leaf = self
                .tree
                .select(|tree, index| tree.choose(index, selection, scale));
            self.expand_leaf(model, leaf);
        }

        self.tree.result()
    }

    /// Starts a search: checks `legal`, encodes `observation` as the root, and mixes in the
    /// root noise, if any.
    ///
    /// # Panics
    ///
    /// Panics if an action of `legal` is not below [`Model::actions`] or appears twice.
    fn begin(&mut self, model: &mut M, observation: &M::Observation, legal: &[usize]) {
        check_legal(legal, model.actions());
        let (state, prediction) = model.represent(observation);
        self.tree.reset(state, &prediction, legal, model.actions());
        if let Some(noise) = self.noise {
            self.tree.noise_root(&noise, &mut self.rng);
        }
    }

    /// Ends a simulation at the selected `leaf`: asks the model, expands, backs up.
    fn expand_leaf(&mut self, model: &mut M, leaf: usize) {
        let (state, action) = self.tree.transition();
        let (state, step, prediction) = model.dynamics(state, action);
        self.tree
            .expand(leaf, state, &step, &prediction, model.actions());
        self.tree.backup(prediction.value);
    }
}

/// Checks that every action of `legal` is below `actions` and appears once.
///
/// # Panics
///
/// Panics on an action out of range or a duplicate.
fn check_legal(legal: &[usize], actions: usize) {
    let mut seen = vec![false; actions];
    for &action in legal {
        let slot = seen.get_mut(action);
        let slot = slot.unwrap_or_else(|| panic!("legal action {action} is not below {actions}"));
        assert!(!*slot, "legal action {action} appears twice");
        *slot = true;
    }
}
