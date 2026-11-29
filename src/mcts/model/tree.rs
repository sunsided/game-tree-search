//! The search tree of a learned model: nodes in one arena, children stored next to each
//! other, every expanded node holding the hidden state the model gave it. Each node also
//! holds the reward and discount of the transition into it.

use alloc::vec::Vec;

use super::super::gumbel::Halving;
use super::super::policy::{NodeStats, Selection};
use super::super::random::Random;
use super::super::tree::normalize;
use super::super::{MctsResult, MoveStats, RootNoise, TreeStats};
use super::{Prediction, Step};
use crate::Side;

/// The smallest spread of values the min-max normalisation divides by, as in mctx.
const EPSILON: f64 = 1e-8;

/// How Q-values are mapped into the `[0, 1]` that selection rules expect.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Scale {
    /// Per node, between the lowest and highest of the node's own value and its visited
    /// children's Q-values (mctx's `qtransform_by_parent_and_siblings`).
    MinMax,
    /// Linearly from known bounds `low < high`, as `MuZero` does for board games.
    Bounds(f64, f64),
}

/// One hidden state of the tree, or an action not yet tried.
#[derive(Debug, Clone)]
struct Node<H> {
    /// The action that leads here from the parent; `0` at the root.
    action: usize,
    /// The index of the first child in the arena; the children follow it.
    first: usize,
    /// The number of children; `0` until expanded.
    children: usize,
    /// The model's hidden state; `None` until expanded.
    hidden: Option<H>,
    /// [`Side::Max`]'s reward for the transition into the node; `0` at the root.
    reward: f64,
    /// The discount on the node's value as its parent sees it; `1` at the root.
    discount: f64,
    /// The side to choose at the node; meaningful once expanded.
    to_play: Side,
    /// The simulations through the node, with the sum of their values from here on, from
    /// [`Side::Max`]'s view.
    stats: NodeStats,
    /// The node's own predicted value; meaningful once expanded.
    raw: f64,
    /// Actions from the root to the node.
    depth: u32,
    /// Simulations through the node waiting for a batched model call; selection counts each
    /// as a loss for the side choosing the node (virtual loss).
    pending: u32,
}

impl<H> Node<H> {
    /// An unexpanded child for `action`, with `prior`, `depth` actions below the root.
    const fn untried(action: usize, prior: f64, depth: u32) -> Self {
        Self {
            action,
            first: 0,
            children: 0,
            hidden: None,
            reward: 0.0,
            discount: 1.0,
            to_play: Side::Max,
            stats: NodeStats {
                visits: 0,
                value: 0.0,
                prior,
            },
            raw: 0.0,
            depth,
            pending: 0,
        }
    }

    /// The sum of the Q-values of the simulations through the node, as its parent sees
    /// them: `visits * reward + discount * value`.
    fn q_sum(&self) -> f64 {
        f64::from(self.stats.visits) * self.reward + self.discount * self.stats.value
    }

    /// The node's mean value from [`Side::Max`]'s view: of its simulations, or its own
    /// prediction before the first.
    fn mean(&self) -> f64 {
        if self.stats.visits == 0 {
            self.raw
        } else {
            self.stats.value / f64::from(self.stats.visits)
        }
    }
}

/// The tree of one model search, with buffers kept between searches.
#[derive(Debug, Clone)]
pub(super) struct Tree<H> {
    /// Every node; the root is at index `0`.
    nodes: Vec<Node<H>>,
    /// The nodes the current simulation passed through, from the root.
    path: Vec<usize>,
    /// The prior list for expansions, kept for its capacity.
    priors: Vec<f64>,
    /// The counters of the current search.
    pub(super) stats: TreeStats,
}

impl<H> Tree<H> {
    /// An empty tree.
    pub(super) const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            path: Vec::new(),
            priors: Vec::new(),
            stats: TreeStats {
                simulations: 0,
                nodes: 0,
                depth: 0,
            },
        }
    }

    /// Starts a new search at the root `hidden` state with its `prediction`, its children
    /// the `legal` actions in order, with their priors scaled to sum to one. The priors are
    /// uniform unless the prediction has one for each of `actions`.
    pub(super) fn reset(
        &mut self,
        hidden: H,
        prediction: &Prediction,
        legal: &[usize],
        actions: usize,
    ) {
        self.nodes.clear();
        self.stats = TreeStats::default();
        self.priors.clear();
        if prediction.priors.len() == actions {
            self.priors
                .extend(legal.iter().map(|&action| prediction.priors[action]));
        }

        normalize(&mut self.priors, legal.len());
        self.nodes.push(Node {
            hidden: Some(hidden),
            to_play: prediction.to_play,
            raw: prediction.value,
            ..Node::untried(0, 1.0, 0)
        });
        let children = legal.iter().zip(&self.priors);
        let children = children.map(|(&action, &prior)| Node::untried(action, prior, 1));
        self.nodes.extend(children);
        self.nodes[0].first = 1;
        self.nodes[0].children = legal.len();
        self.count();
    }

    /// Whether the root has an action to choose.
    pub(super) fn has_actions(&self) -> bool {
        self.nodes.first().is_some_and(|root| root.children > 0)
    }

    /// Mixes `noise`, drawn from `rng`, into the priors of the root's actions.
    pub(super) fn noise_root(&mut self, noise: &RootNoise, rng: &mut impl Random) {
        let children = self.children(0);
        self.priors.clear();
        self.priors
            .extend(self.nodes[children.clone()].iter().map(|n| n.stats.prior));
        noise.mix(&mut self.priors, rng);
        for (child, &prior) in self.nodes[children].iter_mut().zip(&self.priors) {
            child.stats.prior = prior;
        }
    }

    /// Descends from the root through expanded nodes, with `choose` picking the child of
    /// each, to the first node not yet expanded, and returns it. Records the path.
    pub(super) fn select(&mut self, mut choose: impl FnMut(&Self, usize) -> usize) -> usize {
        self.path.clear();
        self.path.push(0);
        let mut index = 0;
        loop {
            index = choose(self, index);
            self.path.push(index);
            if self.nodes[index].hidden.is_none() {
                return index;
            }
        }
    }

    /// The nodes the last selection passed through, from the root.
    pub(super) fn path(&self) -> &[usize] {
        &self.path
    }

    /// The hidden state of the parent of the node the last selection ended at, with the
    /// action from it.
    pub(super) fn transition(&self) -> (&H, usize) {
        self.transition_of(&self.path)
    }

    /// The hidden state of the parent of the node `path` ends at, with the action from it.
    pub(super) fn transition_of(&self, path: &[usize]) -> (&H, usize) {
        let [.., parent, leaf] = path[..] else {
            unreachable!("a selection passes through the root and one child at least");
        };
        let hidden = self.nodes[parent].hidden.as_ref();

        (
            hidden.expect("selection passes through expanded nodes only"),
            self.nodes[leaf].action,
        )
    }

    /// Expands `index` with the `hidden` state the model gave it, the `step` into it and its
    /// `prediction`, adding one child per action of `actions`.
    pub(super) fn expand(
        &mut self,
        index: usize,
        hidden: H,
        step: &Step,
        prediction: &Prediction,
        actions: usize,
    ) {
        self.priors.clear();
        self.priors.extend_from_slice(&prediction.priors);
        normalize(&mut self.priors, actions);
        let (first, depth) = (self.nodes.len(), self.nodes[index].depth + 1);
        let children = self.priors.iter().enumerate();
        let children = children.map(|(action, &prior)| Node::untried(action, prior, depth));
        self.nodes.extend(children);

        let node = &mut self.nodes[index];
        node.hidden = Some(hidden);
        (node.first, node.children) = (first, actions);
        (node.reward, node.discount) = (step.reward, step.discount);
        (node.to_play, node.raw) = (prediction.to_play, prediction.value);
        self.count();
    }

    /// Backs up `value`, the last selection's leaf value from [`Side::Max`]'s view, along
    /// its path: each node adds the value from it on, and its parent sees
    /// `reward + discount * value`.
    pub(super) fn backup(&mut self, value: f64) {
        let path = core::mem::take(&mut self.path);
        self.backup_path(&path, value);
        self.path = path;
    }

    /// Backs up `value`, the leaf value of `path` from [`Side::Max`]'s view, along `path`,
    /// as [`Tree::backup`] does.
    pub(super) fn backup_path(&mut self, path: &[usize], value: f64) {
        let mut value = value;
        for &index in path.iter().rev() {
            let node = &mut self.nodes[index];
            node.stats.visits = node.stats.visits.saturating_add(1);
            node.stats.value += value;
            value = node.reward + node.discount * value;
        }

        self.stats.simulations += 1;
    }

    /// Marks every node of `path` as waiting for one more model call, or one fewer.
    pub(super) fn pend(&mut self, path: &[usize], waiting: bool) {
        for &index in path {
            let pending = &mut self.nodes[index].pending;
            *pending = if waiting {
                pending.saturating_add(1)
            } else {
                pending.saturating_sub(1)
            };
        }
    }

    /// Whether a simulation waits for the model call that expands `index`.
    pub(super) fn is_pending(&self, index: usize) -> bool {
        self.nodes[index].pending > 0
    }

    /// The child of the expanded node `index` with the best score by `selection` for the
    /// side to choose there, ties going to the earliest, on Q-values mapped by `scale`.
    pub(super) fn choose(&self, index: usize, selection: &impl Selection, scale: Scale) -> usize {
        let node = &self.nodes[index];
        let (low, high) = self.range(index, scale);
        let parent = NodeStats {
            visits: node.stats.visits.saturating_add(node.pending),
            ..node.stats
        };
        let scored = self.children(index).map(|child| {
            let stats = self.normalized(child, node.to_play, (low, high), scale);
            (child, selection.score(node.to_play, &parent, &stats))
        });
        let best = scored.reduce(|best, next| if next.1 > best.1 { next } else { best });

        best.expect("an expanded node has an action").0
    }

    /// The child of the expanded chance node `index` to descend into: the outcome most
    /// behind its probability, the highest `prior / (visits + 1)` (mctx's chance selection),
    /// ties going to the earliest.
    pub(super) fn choose_chance(&self, index: usize) -> usize {
        let behind = |child: usize| {
            let stats = &self.nodes[child].stats;
            stats.prior / (f64::from(stats.visits.saturating_add(self.nodes[child].pending)) + 1.0)
        };
        let children = self.children(index);
        let best = children.reduce(|best, next| {
            if behind(next) > behind(best) {
                next
            } else {
                best
            }
        });

        best.expect("an expanded chance node has an outcome")
    }

    /// The hidden state of `index`; `None` until expanded.
    pub(super) fn hidden(&self, index: usize) -> Option<&H> {
        self.nodes[index].hidden.as_ref()
    }

    /// The low and high values that `scale` maps to `0` and `1` among `index`'s children.
    fn range(&self, index: usize, scale: Scale) -> (f64, f64) {
        let Scale::Bounds(low, high) = scale else {
            let own = self.nodes[index].mean();
            let visited = self
                .children(index)
                .filter(|&c| self.nodes[c].stats.visits > 0);
            let q = visited.map(|child| self.q_mean(child));

            return q.fold((own, own), |(low, high), q| (low.min(q), high.max(q)));
        };

        (low, high)
    }

    /// The statistics of `child` as selection for `side` sees them: its Q-values mapped
    /// from `low..high` onto `0..1`, still summed from [`Side::Max`]'s view, and every
    /// waiting simulation counted as a visit lost for `side` (virtual loss).
    ///
    /// Min-max scaling maps the chooser's worst value to `0`, as mctx does, so a spread
    /// below [`EPSILON`] reads as `0` for either side, not as `1` for [`Side::Min`].
    fn normalized(
        &self,
        child: usize,
        side: Side,
        (low, high): (f64, f64),
        scale: Scale,
    ) -> NodeStats {
        let node = &self.nodes[child];
        let visits = f64::from(node.stats.visits);
        let spread = (high - low).max(EPSILON);
        let value = match (scale, side) {
            (Scale::MinMax, Side::Min) => visits - (high * visits - node.q_sum()) / spread,
            _ => (node.q_sum() - low * visits) / spread,
        };
        let lost = match side {
            Side::Max => 0.0,
            Side::Min => 1.0,
        };

        NodeStats {
            visits: node.stats.visits.saturating_add(node.pending),
            value: value + lost * f64::from(node.pending),
            ..node.stats
        }
    }

    /// The mean Q-value of the visited `child`, as its parent sees it.
    fn q_mean(&self, child: usize) -> f64 {
        let node = &self.nodes[child];

        node.reward + node.discount * node.mean()
    }

    /// The arena indices of `index`'s children.
    pub(super) fn children(&self, index: usize) -> core::ops::Range<usize> {
        let node = &self.nodes[index];

        node.first..node.first + node.children
    }

    /// Updates the node count and the depth after the arena grew.
    fn count(&mut self) {
        self.stats.nodes = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        let deepest = self.nodes.last().map_or(0, |node| node.depth);
        self.stats.depth = self.stats.depth.max(deepest);
    }

    /// The result of the search so far: the most visited root action, ties going to the
    /// earliest.
    pub(super) fn result(&self) -> MctsResult<usize> {
        self.result_from(self.most_visited(0))
    }

    /// The result of the search so far with `best`, a child of the root, as the action to
    /// take and the start of the line.
    pub(super) fn result_from(&self, best: Option<usize>) -> MctsResult<usize> {
        let root: Vec<_> = self
            .children(0)
            .map(|child| self.move_stats(child))
            .collect();
        let value = self.nodes.first().map_or(0.5, Node::mean);

        MctsResult {
            best: best.map(|child| self.nodes[child].action),
            root,
            pv: self.line(best),
            value,
            improved: None,
            stats: self.stats,
        }
    }

    /// The root action of `child` with its visits and the sum of its Q-values.
    fn move_stats(&self, child: usize) -> MoveStats<usize> {
        let node = &self.nodes[child];

        MoveStats {
            mv: node.action,
            visits: node.stats.visits,
            value: node.q_sum(),
        }
    }

    /// The child of `index` with the most visits, ties going to the earliest; `None` if it
    /// has no children.
    fn most_visited(&self, index: usize) -> Option<usize> {
        let visits = |child: usize| self.nodes[child].stats.visits;

        self.children(index).reduce(|best, child| {
            if visits(child) > visits(best) {
                child
            } else {
                best
            }
        })
    }

    /// The actions from the root through `first`, then the most visited child of each node,
    /// while its nodes were visited.
    fn line(&self, first: Option<usize>) -> Vec<usize> {
        let mut line = Vec::new();
        let mut next = first;
        while let Some(child) = next.filter(|&child| self.nodes[child].stats.visits > 0) {
            line.push(self.nodes[child].action);
            next = self.most_visited(child);
        }

        line
    }
}

impl<H> Halving for Tree<H> {
    fn children(&self, index: usize) -> core::ops::Range<usize> {
        Tree::children(self, index)
    }

    fn visits(&self, child: usize) -> u32 {
        self.nodes[child].stats.visits
    }

    fn prior(&self, child: usize) -> f64 {
        self.nodes[child].stats.prior
    }

    fn q(&self, child: usize, side: Side) -> f64 {
        for_side(self.q_mean(child), side)
    }

    fn own(&self, index: usize, side: Side) -> Option<f64> {
        let node = &self.nodes[index];

        node.hidden.as_ref().map(|_| for_side(node.raw, side))
    }

    fn side(&self, index: usize) -> Option<Side> {
        let node = &self.nodes[index];

        node.hidden.as_ref().map(|_| node.to_play)
    }
}

/// `value`, from [`Side::Max`]'s view, as `side` sees it: the same or negated. Gumbel
/// selection rescales it, so any order-reversing map serves.
const fn for_side(value: f64, side: Side) -> f64 {
    match side {
        Side::Max => value,
        Side::Min => -value,
    }
}
