//! Batched model calls: new leaves wait under virtual loss until one
//! [`Model::dynamics_batch`] call expands them together.

use alloc::vec::Vec;

use search_core::Budget;

use super::super::policy::Selection;
use super::super::random::Random;
use super::super::{MctsResult, TreeStats};
use super::{Model, ModelMcts};

/// The leaves of one batch, in buffers kept for their capacity.
struct Batch {
    /// The path from the root to each leaf, flattened; `paths[ends[i - 1]..ends[i]]`.
    paths: Vec<usize>,
    /// Where each leaf's path ends in `paths`.
    ends: Vec<usize>,
}

impl Batch {
    /// The `i`-th leaf's path.
    fn path(&self, i: usize) -> &[usize] {
        let from = if i == 0 { 0 } else { self.ends[i - 1] };

        &self.paths[from..self.ends[i]]
    }

    /// Empties the batch.
    fn clear(&mut self) {
        self.paths.clear();
        self.ends.clear();
    }
}

impl<M: Model, S: Selection, R: Random> ModelMcts<M, S, R> {
    /// Searches like [`ModelMcts::search`], expanding new leaves `batch` at a time with one
    /// [`Model::dynamics_batch`] call instead of one [`Model::dynamics`] call each.
    ///
    /// A simulation stops at its new leaf and waits. Until the batch is expanded, selection
    /// counts every waiting simulation as a loss for the side choosing it (virtual loss), so
    /// the next simulations of the batch spread over other actions. A simulation that
    /// reaches a leaf that already waits ends the batch early instead. The budget is asked
    /// before every simulation, with the waiting ones counted, so a limit of `n` simulations
    /// still runs exactly `n`. A `batch` of `0` or `1` expands every leaf on its own, like
    /// [`ModelMcts::search`].
    ///
    /// # Panics
    ///
    /// Panics if an action of `legal` is not below [`Model::actions`] or appears twice, or
    /// if [`Model::dynamics_batch`] does not answer every step once.
    pub fn search_batched(
        &mut self,
        model: &mut M,
        observation: &M::Observation,
        legal: &[usize],
        batch: usize,
        mut budget: impl Budget<TreeStats>,
    ) -> MctsResult<usize> {
        self.begin(model, observation, legal);
        let mut leaves = Batch {
            paths: Vec::new(),
            ends: Vec::new(),
        };
        while self.tree.has_actions() && self.fill(batch.max(1), &mut leaves, &mut budget) {
            self.expand_batch(model, &mut leaves);
        }

        self.tree.result()
    }

    /// Selects new leaves into the empty `leaves` until it holds `batch`, a selection
    /// reaches a waiting leaf, or `budget` is spent. Returns whether it selected any.
    fn fill(
        &mut self,
        batch: usize,
        leaves: &mut Batch,
        budget: &mut impl Budget<TreeStats>,
    ) -> bool {
        while leaves.ends.len() < batch {
            let waiting = u64::try_from(leaves.ends.len()).unwrap_or(u64::MAX);
            let stats = TreeStats {
                simulations: self.tree.stats.simulations + waiting,
                ..self.tree.stats
            };
            if budget.exhausted(&stats) {
                break;
            }

            let (selection, scale) = (&self.selection, self.scale);
            let leaf = self
                .tree
                .select(|tree, index| tree.choose(index, selection, scale));
            if self.tree.is_pending(leaf) {
                break;
            }

            leaves.paths.extend_from_slice(self.tree.path());
            leaves.ends.push(leaves.paths.len());
            let path = leaves.path(leaves.ends.len() - 1);
            self.tree.pend(path, true);
        }

        !leaves.ends.is_empty()
    }

    /// Expands the waiting `leaves`, at least one, with one model call, backs them up and
    /// empties the batch.
    fn expand_batch(&mut self, model: &mut M, leaves: &mut Batch) {
        let requests: Vec<_> = (0..leaves.ends.len())
            .map(|i| self.tree.transition_of(leaves.path(i)))
            .collect();
        let mut out = Vec::with_capacity(requests.len());
        model.dynamics_batch(&requests, &mut out);
        assert_eq!(
            out.len(),
            requests.len(),
            "dynamics_batch must answer every request once"
        );
        drop(requests);

        for (i, (state, step, prediction)) in out.into_iter().enumerate() {
            let path = leaves.path(i);
            let leaf = *path.last().expect("a path has the root and a leaf");
            self.tree
                .expand(leaf, state, &step, &prediction, model.actions());
            self.tree.pend(path, false);
            self.tree.backup_path(path, prediction.value);
        }

        leaves.clear();
    }
}
