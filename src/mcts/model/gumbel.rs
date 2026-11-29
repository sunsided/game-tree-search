//! Gumbel root selection over a learned model (Gumbel `MuZero`): the halving of
//! [`Mcts::search_gumbel`](super::super::Mcts::search_gumbel) on a model's tree.

use alloc::vec::Vec;

use super::super::gumbel::{Root, choose_interior, considered_visits};
use super::super::policy::Selection;
use super::super::random::Random;
use super::super::{Gumbel, MctsResult};
use super::{Model, ModelMcts, check_legal};

impl<M: Model, S: Selection, R: Random> ModelMcts<M, S, R> {
    /// Searches from `observation` with `model` over the root actions `legal`, with exactly
    /// `simulations` simulations, choosing the root action by sequential halving with Gumbel
    /// noise (Gumbel `MuZero`), and returns it with the improved policy as the training
    /// target.
    ///
    /// It works as [`Mcts::search_gumbel`](super::super::Mcts::search_gumbel) does, on the
    /// model's Q-values: `reward + discount * value` of each child, rescaled per node, and
    /// the root's own value from [`Model::represent`]. Below the root, simulations follow the
    /// improved policy, not the [`Selection`] rule. The root noise, which the Gumbel noise
    /// replaces, and the value bounds are not used.
    ///
    /// [`MctsResult::best`] is the action that survived the halving, and
    /// [`MctsResult::improved`] holds the improved policy over the `legal` actions.
    ///
    /// # Panics
    ///
    /// Panics if a scale or offset of `gumbel` is negative or not finite, or if an action of
    /// `legal` is not below [`Model::actions`] or appears twice.
    ///
    /// # Examples
    ///
    /// ```
    /// use game_tree_search::{Gumbel, Model, ModelMcts, Prediction, Side, Step};
    ///
    /// /// A bandit: action `a` earns a reward of `a`.
    /// struct Arms;
    ///
    /// impl Model for Arms {
    ///     type Observation = ();
    ///     type State = ();
    ///
    ///     fn actions(&self) -> usize {
    ///         4
    ///     }
    ///
    ///     fn represent(&mut self, (): &()) -> ((), Prediction) {
    ///         ((), Prediction::new(vec![0.25; 4], 0.0, Side::Max))
    ///     }
    ///
    ///     fn dynamics(&mut self, (): &(), action: usize) -> ((), Step, Prediction) {
    ///         let reward = action as f64;
    ///         ((), Step::new(reward, 0.0), Prediction::new(vec![0.25; 4], 0.0, Side::Max))
    ///     }
    /// }
    ///
    /// let mut mcts = ModelMcts::new();
    /// let result = mcts.search_gumbel(&mut Arms, &(), &[0, 1, 2, 3], 32, &Gumbel::default());
    /// assert_eq!(result.best, Some(3));
    /// let improved = result.improved.expect("a Gumbel search sets it");
    /// assert!(improved[3] > improved[0]);
    /// ```
    pub fn search_gumbel(
        &mut self,
        model: &mut M,
        observation: &M::Observation,
        legal: &[usize],
        simulations: u32,
        gumbel: &Gumbel,
    ) -> MctsResult<usize> {
        assert!(
            gumbel.is_valid(),
            "Gumbel scales and offsets must be finite and non-negative: {gumbel:?}"
        );
        check_legal(legal, model.actions());
        let (state, prediction) = model.represent(observation);
        self.tree.reset(state, &prediction, legal, model.actions());
        if !self.tree.has_actions() {
            return self.tree.result();
        }

        let root = Root::new(&self.tree, gumbel.scale, &mut self.rng);
        let mut q = Vec::new();
        for considered in considered_visits(gumbel.considered.min(legal.len()), simulations) {
            let leaf = self.tree.select(|tree, index| {
                let child = if index == 0 {
                    root.choose(tree, Some(considered), gumbel, &mut q)
                } else {
                    choose_interior(tree, index, gumbel, &mut q)
                };
                child
                    .expect("the root has legal actions, and selection reaches expanded nodes only")
            });
            self.expand_leaf(model, leaf);
        }

        let best = root.choose(&self.tree, None, gumbel, &mut q);
        let mut result = self.tree.result_from(best);
        result.improved = Some(root.improved(&self.tree, gumbel, &mut q));

        result
    }
}
