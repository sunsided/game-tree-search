//! Search over a learned model: an exact model of a game matches the game's own search, the
//! backup follows discounted returns, the normalisation ignores the value scale, and the
//! root actions follow the legal ones.

use game_tree_search::{
    Evaluation, Evaluator, Game, Gumbel, Mcts, MctsResult, Model, ModelMcts, MoveStats, MuZeroPuct,
    Prediction, Random, Rewarded, RootNoise, Side, Step, TreeStats,
};

/// The moves every position has until the game ends.
const BRANCHING: u64 = 3;

/// A game where every position has the same [`BRANCHING`] moves until `depth` plies, with
/// sides, scores and priors from hashing the path: every action of a model of it is legal
/// wherever the game goes on.
struct Uniform {
    /// Positions at this ply end the game.
    depth: u32,
}

impl Game for Uniform {
    /// A hash of the path from the root, and the ply.
    type Position = (u64, u32);
    /// The index of the move, `0..BRANCHING`.
    type Move = u64;
    /// A score in `-100..=100`.
    type Score = i32;

    fn side_to_move(&self, &(hash, _): &(u64, u32)) -> Side {
        if mix(hash ^ 0x2) % 2 == 0 {
            Side::Max
        } else {
            Side::Min
        }
    }

    fn moves(&self, &(_, ply): &(u64, u32), moves: &mut Vec<u64>) {
        if ply < self.depth {
            moves.extend(0..BRANCHING);
        }
    }

    fn play(&self, &(hash, ply): &(u64, u32), &mv: &u64) -> (u64, u32) {
        (mix(hash.rotate_left(17) ^ (mv + 1)), ply + 1)
    }

    fn evaluate(&self, &(hash, _): &(u64, u32)) -> i32 {
        i32::try_from(mix(hash ^ 0x3) % 201).expect("below 201") - 100
    }
}

impl Rewarded for Uniform {
    /// Scores `-100..=100` mapped linearly onto `[0, 1]`.
    fn reward(&self, score: i32) -> f64 {
        f64::from(score + 100) / 200.0
    }
}

impl Uniform {
    /// The priors of the moves of a position with `hash`, as a policy network might give.
    fn priors(hash: u64) -> Vec<f64> {
        (0..BRANCHING)
            .map(|mv| f64::from(u32::try_from(mix(hash ^ mv) % 10).expect("below 10")) + 1.0)
            .collect()
    }
}

/// The game's own evaluation as the leaf value, with [`Uniform::priors`].
struct Hinted;

impl Evaluator<Uniform> for Hinted {
    fn evaluate<R: Random>(
        &mut self,
        game: &Uniform,
        position: &(u64, u32),
        _: &mut R,
    ) -> Evaluation {
        Evaluation::new(game.reward(game.evaluate(position)))
    }

    fn priors(&mut self, _: &Uniform, &(hash, _): &(u64, u32), _: &[u64], priors: &mut Vec<f64>) {
        priors.extend(Uniform::priors(hash));
    }
}

/// An exact model of [`Uniform`]: the state is the position, a move plays it, rewards are
/// `0`, the discount is `1`, and the value is the game's reward times `scale`. A finished
/// game stays where it is.
struct Exact {
    /// The game modelled.
    game: Uniform,
    /// The factor on every value.
    scale: f64,
}

impl Exact {
    /// The prediction for `position`.
    fn predict(&self, position: &(u64, u32)) -> Prediction {
        let value = self.scale * self.game.reward(self.game.evaluate(position));

        Prediction::new(
            Uniform::priors(position.0),
            value,
            self.game.side_to_move(position),
        )
    }
}

impl Model for Exact {
    type Observation = (u64, u32);
    type State = (u64, u32);

    fn actions(&self) -> usize {
        usize::try_from(BRANCHING).expect("small")
    }

    fn represent(&mut self, observation: &(u64, u32)) -> ((u64, u32), Prediction) {
        (*observation, self.predict(observation))
    }

    fn dynamics(&mut self, state: &(u64, u32), action: usize) -> ((u64, u32), Step, Prediction) {
        let next = if state.1 < self.game.depth {
            self.game
                .play(state, &u64::try_from(action).expect("small"))
        } else {
            *state
        };

        (next, Step::new(0.0, 1.0), self.predict(&next))
    }
}

/// A budget of `n` simulations.
fn simulations(n: u64) -> impl Fn(&TreeStats) -> bool {
    move |stats: &TreeStats| stats.simulations >= n
}

/// The root actions of `Exact`, all legal.
const ALL: [usize; 3] = [0, 1, 2];

/// With known bounds `[0, 1]`, a search over an exact model visits the root moves exactly
/// as the game's own search with the same priors and selection does, for either side.
#[test]
fn an_exact_model_searches_like_the_game() {
    for seed in 0..20 {
        let game = Uniform { depth: 4 };
        let root = (seed, 0);
        let mut mcts = Mcts::new()
            .with_evaluator(Hinted)
            .with_selection(MuZeroPuct::default());
        let expected = mcts.search(&game, &root, simulations(300));

        let mut model = Exact { game, scale: 1.0 };
        let mut search = ModelMcts::new().with_value_bounds(0.0, 1.0);
        let result = search.search(&mut model, &root, &ALL, simulations(300));

        assert_eq!(tally(&result.root), tally(&expected.root), "seed {seed}");
        let best = result.best.map(|a| u64::try_from(a).expect("small"));
        assert_eq!(best, expected.best, "seed {seed}");
        assert_eq!(result.value, expected.value, "seed {seed}");
        assert_eq!(result.stats.simulations, 300);
    }
}

/// The visits and value sum of each root move, in order.
fn tally<M>(root: &[MoveStats<M>]) -> Vec<(u32, f64)> {
    root.iter().map(|m| (m.visits, m.value)).collect()
}

/// The visits of each root move, in order.
fn counts<M>(root: &[MoveStats<M>]) -> Vec<u32> {
    root.iter().map(|m| m.visits).collect()
}

/// A one-action chain whose `n`-th step earns `n`, discounted by `0.9`, with a predicted
/// value of `0` everywhere.
struct Chain;

impl Model for Chain {
    type Observation = ();
    /// The steps taken.
    type State = u32;

    fn actions(&self) -> usize {
        1
    }

    /// No priors at the root: the search makes them uniform.
    fn represent(&mut self, (): &()) -> (u32, Prediction) {
        (0, Prediction::new(Vec::new(), 0.0, Side::Max))
    }

    fn dynamics(&mut self, &steps: &u32, _: usize) -> (u32, Step, Prediction) {
        let reward = f64::from(steps + 1);

        (
            steps + 1,
            Step::new(reward, 0.9),
            Prediction::new(vec![1.0], 0.0, Side::Max),
        )
    }
}

/// Every simulation of the chain goes one step deeper, so the `i`-th returns
/// `Σ_{j ≤ i} 0.9^(j - 1) · j`; the root's value is their mean.
#[test]
fn values_are_discounted_returns() {
    let runs: u32 = 6;
    let result = ModelMcts::default().search(&mut Chain, &(), &[0], simulations(u64::from(runs)));

    let returns: Vec<f64> = (1..=runs)
        .map(|i| {
            (1..=i)
                .map(|j| 0.9_f64.powi(i32::try_from(j - 1).expect("small")) * f64::from(j))
                .sum()
        })
        .collect();
    let mean = returns.iter().sum::<f64>() / f64::from(runs);
    assert!(
        (result.value - mean).abs() < 1e-9,
        "{} vs {mean}",
        result.value
    );
    assert!((result.root[0].mean() - mean).abs() < 1e-9);
    assert_eq!(result.stats.depth, runs + 1);
    assert_eq!(result.pv.len(), usize::try_from(runs).expect("small"));
}

/// The min-max normalisation makes the search blind to the scale of values: a power of two
/// scales every value exactly, and the visits stay the same.
#[test]
fn the_value_scale_does_not_matter() {
    for seed in 0..10 {
        let root = (seed, 0);
        let mut plain = Exact {
            game: Uniform { depth: 5 },
            scale: 1.0,
        };
        let mut scaled = Exact {
            game: Uniform { depth: 5 },
            scale: 1024.0,
        };
        let expected = ModelMcts::new().search(&mut plain, &root, &ALL, simulations(200));
        let result = ModelMcts::new().search(&mut scaled, &root, &ALL, simulations(200));

        let visits = |r: &MctsResult<usize>| r.root.iter().map(|m| m.visits).collect::<Vec<_>>();
        assert_eq!(visits(&result), visits(&expected), "seed {seed}");
        assert_eq!(result.value, 1024.0 * expected.value);
    }
}

/// The root's children are the legal actions in the given order; without any, the search
/// runs nothing and answers with the root's own prediction.
#[test]
fn the_root_follows_the_legal_actions() {
    let mut model = Exact {
        game: Uniform { depth: 3 },
        scale: 1.0,
    };
    let result = ModelMcts::new().search(&mut model, &(1, 0), &[2, 0], simulations(50));
    let actions: Vec<usize> = result.root.iter().map(|m| m.mv).collect();
    assert_eq!(actions, [2, 0]);
    assert_eq!(result.root.iter().map(|m| m.visits).sum::<u32>(), 50);

    let none = ModelMcts::new().search(&mut model, &(1, 0), &[], simulations(50));
    assert_eq!(none.best, None);
    assert_eq!(none.stats.simulations, 0);
    assert_eq!(none.value, model.predict(&(1, 0)).value);
}

/// Root noise comes from the searcher's generator, so a seed reproduces a search.
#[test]
fn root_noise_is_reproducible() {
    let run = || {
        let mut model = Exact {
            game: Uniform { depth: 4 },
            scale: 1.0,
        };
        let mut search = ModelMcts::new()
            .with_root_noise(RootNoise::default())
            .with_rng(game_tree_search::SplitMix64::new(9))
            .with_selection(MuZeroPuct::default());
        search.search(&mut model, &(3, 0), &ALL, simulations(100))
    };

    assert_eq!(run(), run());
}

/// A legal action the model does not have is a caller error.
#[test]
#[should_panic(expected = "is not below")]
fn out_of_range_actions_panic() {
    let mut model = Exact {
        game: Uniform { depth: 3 },
        scale: 1.0,
    };
    let _ = ModelMcts::new().search(&mut model, &(1, 0), &[3], simulations(1));
}

/// A legal action listed twice is a caller error.
#[test]
#[should_panic(expected = "appears twice")]
fn duplicate_actions_panic() {
    let mut model = Exact {
        game: Uniform { depth: 3 },
        scale: 1.0,
    };
    let _ = ModelMcts::new().search(&mut model, &(1, 0), &[1, 1], simulations(1));
}

/// Bounds must be finite and ordered.
#[test]
#[should_panic(expected = "low < high")]
fn empty_bounds_panic() {
    let _ = ModelMcts::<Exact>::new().with_value_bounds(1.0, 1.0);
}

/// A Gumbel search over an exact model takes the same root visits and action as the
/// game's own Gumbel search, and its improved policy agrees up to rounding: the model's
/// Q-values for Min are negated where the game's are one minus, which the rescaling evens
/// out.
#[test]
fn an_exact_model_halves_like_the_game() {
    for seed in 0..20 {
        let game = Uniform { depth: 4 };
        let root = (seed, 0);
        let expected =
            Mcts::new()
                .with_evaluator(Hinted)
                .search_gumbel(&game, &root, 100, &Gumbel::default());

        let mut model = Exact { game, scale: 1.0 };
        let result =
            ModelMcts::new().search_gumbel(&mut model, &root, &ALL, 100, &Gumbel::default());

        assert_eq!(counts(&result.root), counts(&expected.root), "seed {seed}");
        let best = result.best.map(|a| u64::try_from(a).expect("small"));
        assert_eq!(best, expected.best, "seed {seed}");
        let (ours, theirs) = (
            result.improved.expect("set"),
            expected.improved.expect("set"),
        );
        for (a, b) in ours.iter().zip(&theirs) {
            assert!((a - b).abs() < 1e-9, "seed {seed}: {ours:?} vs {theirs:?}");
        }
    }
}

/// Without legal actions, a Gumbel search returns at once.
#[test]
fn gumbel_without_actions_returns_at_once() {
    let mut model = Exact {
        game: Uniform { depth: 3 },
        scale: 1.0,
    };
    let result = ModelMcts::new().search_gumbel(&mut model, &(1, 0), &[], 10, &Gumbel::default());
    assert_eq!(result.best, None);
    assert_eq!(result.improved, None);
}

/// Batches of one leaf search exactly as one leaf at a time.
#[test]
fn batches_of_one_search_like_single_calls() {
    for seed in 0..10 {
        let root = (seed, 0);
        let mut model = Exact {
            game: Uniform { depth: 4 },
            scale: 1.0,
        };
        let expected = ModelMcts::new().search(&mut model, &root, &ALL, simulations(150));
        let result = ModelMcts::new().search_batched(&mut model, &root, &ALL, 1, simulations(150));
        assert_eq!(result, expected, "seed {seed}");
    }
}

/// A model that records the size of every batch it answers.
struct Recording<M> {
    /// The model that answers.
    inner: M,
    /// The number of steps of each batch, in order.
    batches: Vec<usize>,
}

impl<M: Model> Model for Recording<M> {
    type Observation = M::Observation;
    type State = M::State;

    fn actions(&self) -> usize {
        self.inner.actions()
    }

    fn represent(&mut self, observation: &M::Observation) -> (M::State, Prediction) {
        self.inner.represent(observation)
    }

    fn dynamics(&mut self, state: &M::State, action: usize) -> (M::State, Step, Prediction) {
        self.inner.dynamics(state, action)
    }

    fn dynamics_batch(
        &mut self,
        steps: &[(&M::State, usize)],
        out: &mut Vec<(M::State, Step, Prediction)>,
    ) {
        self.batches.push(steps.len());
        out.extend(
            steps
                .iter()
                .map(|&(state, action)| self.inner.dynamics(state, action)),
        );
    }
}

/// Larger batches still run exactly the budgeted simulations, in batches of up to eight,
/// and virtual loss spreads them over several leaves.
#[test]
fn batches_run_the_budget_exactly() {
    let mut model = Recording {
        inner: Exact {
            game: Uniform { depth: 6 },
            scale: 1.0,
        },
        batches: Vec::new(),
    };
    let result = ModelMcts::new().search_batched(&mut model, &(5, 0), &ALL, 8, simulations(203));
    assert_eq!(result.stats.simulations, 203);
    assert_eq!(result.root.iter().map(|m| m.visits).sum::<u32>(), 203);
    assert_eq!(model.batches.iter().sum::<usize>(), 203);
    assert!(model.batches.iter().all(|&size| (1..=8).contains(&size)));
    assert!(model.batches.iter().any(|&size| size > 1));
}

/// Virtual loss steers the simulations of one batch away from leaves already waiting:
/// with uniform priors, the first batch of three takes all three root actions, for either
/// side.
#[test]
fn waiting_leaves_lose_for_their_chooser() {
    for side in [Side::Max, Side::Min] {
        let mut model = Recording {
            inner: Flat(side),
            batches: Vec::new(),
        };
        let result =
            ModelMcts::new().search_batched(&mut model, &(), &[0, 1, 2], 3, simulations(3));
        assert_eq!(model.batches, [3], "{side:?}");
        assert_eq!(counts(&result.root), [1, 1, 1], "{side:?}");
    }
}

/// A chain has one leaf to expand at a time, so every batch ends at the first waiting leaf,
/// and the search is the one without batches.
#[test]
fn waiting_leaves_end_a_batch() {
    let expected = ModelMcts::new().search(&mut Chain, &(), &[0], simulations(20));
    let result = ModelMcts::new().search_batched(&mut Chain, &(), &[0], 4, simulations(20));
    assert_eq!(result, expected);
}

/// A model that answers no batch step.
struct Silent;

impl Model for Silent {
    type Observation = ();
    type State = ();

    fn actions(&self) -> usize {
        1
    }

    fn represent(&mut self, (): &()) -> ((), Prediction) {
        ((), Prediction::new(vec![1.0], 0.0, Side::Max))
    }

    fn dynamics(&mut self, (): &(), _: usize) -> ((), Step, Prediction) {
        (
            (),
            Step::new(0.0, 1.0),
            Prediction::new(vec![1.0], 0.0, Side::Max),
        )
    }

    fn dynamics_batch(&mut self, _: &[(&(), usize)], _: &mut Vec<((), Step, Prediction)>) {}
}

/// A batch call that drops answers is a model error.
#[test]
#[should_panic(expected = "answer every request once")]
fn missing_batch_answers_panic() {
    let _ = ModelMcts::new().search_batched(&mut Silent, &(), &[0], 2, simulations(2));
}

/// The `SplitMix64` finalizer: a bijective mix of all 64 bits.
fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

    z ^ (z >> 31)
}

/// A model whose every value and reward is `0`, with `to_play` the side choosing.
struct Flat(Side);

impl Model for Flat {
    type Observation = ();
    type State = ();

    fn actions(&self) -> usize {
        3
    }

    fn represent(&mut self, (): &()) -> ((), Prediction) {
        ((), Prediction::new(vec![1.0; 3], 0.0, self.0))
    }

    fn dynamics(&mut self, (): &(), _: usize) -> ((), Step, Prediction) {
        (
            (),
            Step::new(0.0, 1.0),
            Prediction::new(vec![1.0; 3], 0.0, self.0),
        )
    }
}

/// Where all values are equal, min-max normalisation has nothing to scale, and both sides
/// see every visited child as a mean of `0`: their visits are the same.
#[test]
fn flat_values_look_the_same_to_both_sides() {
    let max = ModelMcts::new().search(&mut Flat(Side::Max), &(), &[0, 1, 2], simulations(8));
    let min = ModelMcts::new().search(&mut Flat(Side::Min), &(), &[0, 1, 2], simulations(8));
    let visits = |r: &MctsResult<usize>| r.root.iter().map(|m| m.visits).collect::<Vec<_>>();
    assert_eq!(visits(&min), visits(&max));
}
