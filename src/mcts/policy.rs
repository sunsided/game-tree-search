//! The plug points of Monte Carlo tree search: how a child is selected ([`Selection`],
//! default [`Uct`]) and how a new leaf is valued ([`Evaluator`], default [`Rollout`]).

use alloc::vec::Vec;

use super::Rewarded;
use super::random::Random;
use crate::Side;

/// What a search knows about one node of its tree, as selection sees it.
///
/// Non-exhaustive: later selection rules may need more, such as pending evaluations.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct NodeStats {
    /// Simulations that passed through the node; stops counting at `u32::MAX`.
    pub visits: u32,
    /// The sum of [`Side::Max`]'s rewards over those simulations, each in `[0, 1]`.
    pub value: f64,
    /// The node's prior probability among its siblings, from [`Evaluator::priors`];
    /// uniform unless the evaluator gives priors.
    pub prior: f64,
}

impl NodeStats {
    /// The mean reward for `side`: [`Side::Max`]'s mean, or one minus it for
    /// [`Side::Min`]. `0.5` before the first visit.
    #[must_use]
    pub fn mean_for(&self, side: Side) -> f64 {
        if self.visits == 0 {
            return 0.5;
        }

        let max = self.value / f64::from(self.visits);
        match side {
            Side::Max => max,
            Side::Min => 1.0 - max,
        }
    }
}

/// Chooses which visited child a simulation descends into.
///
/// By default, children never visited are tried first, in move order, so a rule only scores
/// visited children (see [`Selection::unvisited_first`]); the highest score wins, ties
/// going to the earliest child.
pub trait Selection {
    /// The score of `child` for `side`, who moves at `parent`.
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64;

    /// Whether unvisited children are tried first, in move order, before any is scored.
    ///
    /// The default, `true`, suits rules like [`Uct`] that cannot score an unvisited child.
    /// A rule that can, like [`Puct`], returns `false` and scores every child.
    fn unvisited_first(&self) -> bool {
        true
    }
}

/// Upper confidence bounds applied to trees (UCT, Kocsis and Szepesvári 2006): the child's
/// mean for the side to move plus `exploration * sqrt(ln(parent visits) / child visits)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uct {
    /// The exploration constant `c`, finite and non-negative. `sqrt(2)` suits rewards in
    /// `[0, 1]`; larger values explore more.
    pub exploration: f64,
}

impl Default for Uct {
    fn default() -> Self {
        Self {
            exploration: core::f64::consts::SQRT_2,
        }
    }
}

impl Selection for Uct {
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64 {
        let parent = f64::from(parent.visits.max(1));
        let visits = f64::from(child.visits.max(1));

        child.mean_for(side) + self.exploration * libm::sqrt(libm::log(parent) / visits)
    }
}

/// Predictor-UCT (PUCT, Rosin 2011; as in `AlphaGo` Zero and `AlphaZero`): the child's mean for
/// the side to move plus `c_puct * prior * sqrt(parent visits) / (1 + child visits)`.
///
/// Unlike [`Uct`], it scores unvisited children too, at a mean of `0.5`, so priors decide
/// which moves are tried at all. Priors come from [`Evaluator::priors`]; without them they
/// are uniform, and PUCT explores evenly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Puct {
    /// The exploration constant `c_puct`, finite and non-negative; `1.25` by default, as in
    /// the `MuZero` pseudocode.
    pub c_puct: f64,
}

impl Default for Puct {
    fn default() -> Self {
        Self { c_puct: 1.25 }
    }
}

impl Selection for Puct {
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64 {
        let parent = libm::sqrt(f64::from(parent.visits));
        let exploration = child.prior * parent / (1.0 + f64::from(child.visits));

        child.mean_for(side) + self.c_puct * exploration
    }

    fn unvisited_first(&self) -> bool {
        false
    }
}

/// The PUCT rule of `MuZero` (Schrittwieser et al. 2020; mctx's `muzero_action_selection`):
/// the child's mean for the side to move plus
/// `sqrt(parent visits) * c * prior / (1 + child visits)`, where
/// `c = c_init + ln((parent visits + c_base + 1) / c_base)` grows slowly with the visits.
///
/// An unvisited child scores `0` on value, the worst a mean in `[0, 1]` can be, as mctx
/// fills it in with the minimum. So a move the priors rule out, with a prior of `0`, is never
/// chosen over a visited move. This is the default of [`ModelMcts`](super::ModelMcts); it
/// works with [`Mcts`](super::Mcts) too.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuZeroPuct {
    /// The exploration constant at few visits, finite and non-negative; `1.25` by default.
    pub c_init: f64,
    /// The parent visits at which exploration has grown by `ln 2`, finite and positive;
    /// `19652` by default.
    pub c_base: f64,
}

impl Default for MuZeroPuct {
    fn default() -> Self {
        Self {
            c_init: 1.25,
            c_base: 19652.0,
        }
    }
}

impl Selection for MuZeroPuct {
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64 {
        let visits = f64::from(parent.visits);
        let c = self.c_init + libm::log((visits + self.c_base + 1.0) / self.c_base);
        let exploration = libm::sqrt(visits) * c * child.prior / (1.0 + f64::from(child.visits));
        let value = if child.visits == 0 {
            0.0
        } else {
            child.mean_for(side)
        };

        value + exploration
    }

    fn unvisited_first(&self) -> bool {
        false
    }
}

/// What an [`Evaluator`] found out about a new leaf.
///
/// Non-exhaustive: later evaluators may also return move priors.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Evaluation {
    /// [`Side::Max`]'s reward from the leaf, in `[0, 1]`.
    pub value: f64,
}

impl Evaluation {
    /// An evaluation of `value`, [`Side::Max`]'s reward in `[0, 1]`.
    #[must_use]
    pub const fn new(value: f64) -> Self {
        Self { value }
    }
}

/// Values a leaf the first time a simulation reaches it.
pub trait Evaluator<G: Rewarded> {
    /// The value of `position`, drawing from `rng` if needed.
    fn evaluate<R: Random>(&mut self, game: &G, position: &G::Position, rng: &mut R) -> Evaluation;

    /// Appends a prior for each of `moves`, the moves of `position` in search order, to
    /// `priors`, which arrives empty: how promising each move looks, such as a policy
    /// network's output.
    ///
    /// Asked once when a node is expanded. The search scales the priors to sum to one;
    /// appending none, or a wrong number, negative or non-finite values or only zeros, leaves
    /// them uniform. The default appends none. Only selection rules that read
    /// [`NodeStats::prior`], such as [`Puct`], use them.
    fn priors(
        &mut self,
        game: &G,
        position: &G::Position,
        moves: &[G::Move],
        priors: &mut Vec<f64>,
    ) {
        let _ = (game, position, moves, priors);
    }
}

/// A new leaf of a batch, as a [`BatchEvaluator`] sees it.
///
/// Non-exhaustive: later versions may pass more per leaf.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct BatchLeaf<'a, P, M> {
    /// The leaf's position.
    pub position: &'a P,
    /// The leaf's moves, in search order; a prior is wanted for each.
    pub moves: &'a [M],
}

/// Values several new leaves in one call, as a neural network on a GPU wants to; see
/// `Mcts::search_batched`.
pub trait BatchEvaluator<G: Rewarded> {
    /// Values every leaf of `leaves`, appending to `values`, which arrives empty,
    /// [`Side::Max`]'s reward in `[0, 1]` per leaf, in order. May also append to `priors`,
    /// which arrives empty, a prior for every move of every leaf, leaf after leaf.
    ///
    /// A missing value counts as `0.5`. Priors of the wrong total length are ignored, and a
    /// leaf's priors are scaled to sum to one, or made uniform if invalid; without priors,
    /// the leaves keep the priors their expansion gave them.
    fn evaluate_batch(
        &mut self,
        game: &G,
        leaves: &[BatchLeaf<'_, G::Position, G::Move>],
        values: &mut Vec<f64>,
        priors: &mut Vec<f64>,
    );
}

/// An [`Evaluator`] used one leaf at a time as a [`BatchEvaluator`], with its own generator:
/// for testing a batched setup, or for evaluators that gain nothing from batches.
#[derive(Debug, Clone)]
pub struct Unbatched<E, R = super::random::SplitMix64> {
    /// The evaluator asked for every leaf.
    pub evaluator: E,
    /// The generator the evaluator draws from.
    pub rng: R,
}

impl<E> Unbatched<E> {
    /// `evaluator`, used leaf by leaf with a [`SplitMix64`](super::random::SplitMix64) seeded
    /// with `seed`.
    #[must_use]
    pub const fn new(evaluator: E, seed: u64) -> Self {
        Self {
            evaluator,
            rng: super::random::SplitMix64::new(seed),
        }
    }
}

impl<G: Rewarded, E: Evaluator<G>, R: Random> BatchEvaluator<G> for Unbatched<E, R> {
    fn evaluate_batch(
        &mut self,
        game: &G,
        leaves: &[BatchLeaf<'_, G::Position, G::Move>],
        values: &mut Vec<f64>,
        priors: &mut Vec<f64>,
    ) {
        for leaf in leaves {
            values.push(
                self.evaluator
                    .evaluate(game, leaf.position, &mut self.rng)
                    .value,
            );
        }

        let mut own = Vec::new();
        for leaf in leaves {
            own.clear();
            self.evaluator
                .priors(game, leaf.position, leaf.moves, &mut own);
            if own.len() != leaf.moves.len() {
                priors.clear();
                return;
            }

            priors.extend_from_slice(&own);
        }
    }
}

/// Random playout: random moves until the game ends or `max_plies` were played, then the
/// [`reward`](Rewarded::reward) of the position reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rollout<M> {
    /// The most moves one playout plays before it scores the position.
    pub max_plies: u32,
    /// The move list, kept for its capacity.
    moves: Vec<M>,
}

impl<M> Rollout<M> {
    /// Playouts of at most `max_plies` moves.
    #[must_use]
    pub const fn new(max_plies: u32) -> Self {
        Self {
            max_plies,
            moves: Vec::new(),
        }
    }
}

impl<M> Default for Rollout<M> {
    /// Playouts of at most 100 moves.
    fn default() -> Self {
        Self::new(100)
    }
}

impl<G: Rewarded> Evaluator<G> for Rollout<G::Move> {
    fn evaluate<R: Random>(&mut self, game: &G, position: &G::Position, rng: &mut R) -> Evaluation {
        let mut moves = core::mem::take(&mut self.moves);
        let mut current = None;
        for _ in 0..self.max_plies {
            let here = current.as_ref().unwrap_or(position);
            moves.clear();
            game.moves(here, &mut moves);
            if moves.is_empty() {
                break;
            }

            let mv = &moves[rng.below(moves.len())];
            current = Some(game.play(here, mv));
        }

        moves.clear();
        self.moves = moves;
        let leaf = current.as_ref().unwrap_or(position);
        Evaluation::new(game.reward(game.evaluate(leaf)))
    }
}

/// The game's own evaluation as the leaf value, without playing on: the
/// [`reward`](Rewarded::reward) of [`evaluate`](crate::Game::evaluate).
///
/// Cheaper than a [`Rollout`] and deterministic; as good as the evaluation is.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StaticValue;

impl<G: Rewarded> Evaluator<G> for StaticValue {
    fn evaluate<R: Random>(&mut self, game: &G, position: &G::Position, _: &mut R) -> Evaluation {
        Evaluation::new(game.reward(game.evaluate(position)))
    }
}

/// Unit tests for the node means and UCT scores.
#[cfg(test)]
mod tests {
    use super::{MuZeroPuct, NodeStats, Selection, Uct};
    use crate::Side;

    /// Node statistics with `visits` and `value`.
    const fn stats(visits: u32, value: f64) -> NodeStats {
        NodeStats {
            visits,
            value,
            prior: 1.0,
        }
    }

    /// Means are from the asking side's point of view, and one half before any visit.
    #[test]
    fn means_belong_to_the_side_to_move() {
        assert!((stats(4, 3.0).mean_for(Side::Max) - 0.75).abs() < 1e-12);
        assert!((stats(4, 3.0).mean_for(Side::Min) - 0.25).abs() < 1e-12);
        assert!((stats(0, 0.0).mean_for(Side::Max) - 0.5).abs() < 1e-12);
    }

    /// UCT favours the less visited of two equally good children, and none without
    /// exploration.
    #[test]
    fn uct_explores_the_less_visited_child() {
        let parent = stats(20, 10.0);
        let uct = Uct::default();
        let (rare, common) = (stats(2, 1.0), stats(18, 9.0));
        assert!(uct.score(Side::Max, &parent, &rare) > uct.score(Side::Max, &parent, &common));

        let greedy = Uct { exploration: 0.0 };
        let gap =
            greedy.score(Side::Max, &parent, &rare) - greedy.score(Side::Max, &parent, &common);
        assert!(gap.abs() < 1e-12);
    }

    /// `MuZero`'s PUCT never prefers an unvisited move without prior to a visited one, even
    /// a bad one, and lets priors pick among unvisited moves.
    #[test]
    fn muzero_puct_scores_unvisited_moves_by_prior_only() {
        let rule = MuZeroPuct::default();
        let parent = stats(10, 5.0);
        let bad = stats(9, 0.0);
        let ruled_out = NodeStats {
            prior: 0.0,
            ..stats(0, 0.0)
        };
        assert!(rule.score(Side::Max, &parent, &bad) >= rule.score(Side::Max, &parent, &ruled_out));
        assert!(rule.score(Side::Min, &parent, &stats(9, 9.0)) > 0.0);

        let likely = NodeStats {
            prior: 0.9,
            ..stats(0, 0.0)
        };
        let unlikely = NodeStats {
            prior: 0.1,
            ..stats(0, 0.0)
        };
        assert!(
            rule.score(Side::Max, &parent, &likely) > rule.score(Side::Max, &parent, &unlikely)
        );
        assert!(!rule.unvisited_first());
    }
}
