//! Search over a learned model with chance outcomes: on an exact model of a game with dice,
//! it finds the action that expectimax finds, and its settings work as for `ModelMcts`.

use game_tree_search::{
    AfterstateMcts, AfterstateModel, ChancePrediction, MuZeroPuct, Prediction, RootNoise, Side,
    SplitMix64, Step, TreeStats,
};

/// Each bet: the chance to win, the payoff of a win, and that of a loss.
const BETS: [(f64, f64, f64); 3] = [(0.5, 2.0, -1.0), (0.9, 1.0, -2.0), (1.0, 0.3, 0.0)];

/// The rounds of [`Wager`]; Max bets in the first, Min in the second.
const ROUNDS: u32 = 2;

/// An exact model of a betting game: in each round, the side to play picks one of
/// [`BETS`], and a draw decides its payoff, which that side earns. Predicted values are `0`,
/// so the search learns only from rewards.
struct Wager;

impl Wager {
    /// The side that bets in `round`.
    const fn side(round: u32) -> Side {
        if round == 0 { Side::Max } else { Side::Min }
    }

    /// [`Side::Max`]'s reward when `bet` in `round` draws `outcome`, `0` a win and `1` a
    /// loss; nothing once the game is over.
    fn reward(round: u32, bet: usize, outcome: usize) -> f64 {
        if round >= ROUNDS {
            return 0.0;
        }

        let (_, win, loss) = BETS[bet];
        let payoff = if outcome == 0 { win } else { loss };
        match Wager::side(round) {
            Side::Max => payoff,
            Side::Min => -payoff,
        }
    }

    /// The outcome probabilities of `bet` in `round`.
    fn probabilities(round: u32, bet: usize) -> Vec<f64> {
        let chance = if round >= ROUNDS { 0.5 } else { BETS[bet].0 };

        vec![chance, 1.0 - chance]
    }

    /// The prediction for a state in `round`.
    fn predict(round: u32) -> Prediction {
        Prediction::new(vec![1.0; BETS.len()], 0.0, Wager::side(round))
    }

    /// [`Side::Max`]'s expectimax value of `round` and the best bet there, computed by hand.
    fn expectimax(round: u32) -> (f64, usize) {
        if round >= ROUNDS {
            return (0.0, 0);
        }

        let rest = Wager::expectimax(round + 1).0;
        let value = |bet: usize| {
            let p = Wager::probabilities(round, bet);
            (0..2)
                .map(|o| p[o] * (Wager::reward(round, bet, o) + rest))
                .sum::<f64>()
        };
        let better = |a: f64, b: f64| match Wager::side(round) {
            Side::Max => a > b,
            Side::Min => a < b,
        };
        let best = (1..BETS.len()).fold(0, |best, bet| {
            if better(value(bet), value(best)) {
                bet
            } else {
                best
            }
        });

        (value(best), best)
    }
}

impl AfterstateModel for Wager {
    type Observation = ();
    /// The round.
    type State = u32;
    /// The round and the bet.
    type Afterstate = (u32, usize);

    fn actions(&self) -> usize {
        BETS.len()
    }

    fn outcomes(&self) -> usize {
        2
    }

    fn represent(&mut self, (): &()) -> (u32, Prediction) {
        (0, Wager::predict(0))
    }

    fn afterstate(&mut self, &round: &u32, bet: usize) -> ((u32, usize), ChancePrediction) {
        (
            (round, bet),
            ChancePrediction::new(Wager::probabilities(round, bet), 0.0),
        )
    }

    fn chance(&mut self, &(round, bet): &(u32, usize), outcome: usize) -> (u32, Step, Prediction) {
        let next = (round + 1).min(ROUNDS);

        (
            next,
            Step::new(Wager::reward(round, bet, outcome), 1.0),
            Wager::predict(next),
        )
    }
}

/// A budget of `n` simulations.
fn simulations(n: u64) -> impl Fn(&TreeStats) -> bool {
    move |stats: &TreeStats| stats.simulations >= n
}

/// The search picks expectimax's bet, and its value nears the expectimax value.
#[test]
fn chance_outcomes_are_weighed_like_expectimax() {
    let (value, best) = Wager::expectimax(0);
    let result = AfterstateMcts::new().search(&mut Wager, &(), &[0, 1, 2], simulations(4000));
    assert_eq!(result.best, Some(best));
    let q = result.root[best].mean();
    assert!((q - value).abs() < 0.1, "{q} vs {value}");
    assert_eq!(result.pv.first(), Some(&best));
    assert_eq!(
        result.pv.get(1),
        Some(&0),
        "a win is the likelier outcome of every bet"
    );
}

/// Known bounds, another rule, root noise and a seed all work as in `ModelMcts`, and a seed
/// reproduces a search.
#[test]
fn settings_carry_over() {
    let run = || {
        AfterstateMcts::default()
            .with_value_bounds(-4.0, 4.0)
            .with_selection(MuZeroPuct::default())
            .with_root_noise(RootNoise::default())
            .with_rng(SplitMix64::new(3))
            .search(&mut Wager, &(), &[2, 1], simulations(300))
    };
    let result = run();
    assert_eq!(result, run());
    assert_eq!(result.root.iter().map(|m| m.mv).collect::<Vec<_>>(), [2, 1]);
    assert_eq!(result.best, Some(1));

    let none = AfterstateMcts::new().search(&mut Wager, &(), &[], simulations(10));
    assert_eq!((none.best, none.stats.simulations), (None, 0));
}

/// A legal action the model does not have is a caller error.
#[test]
#[should_panic(expected = "is not below")]
fn out_of_range_actions_panic() {
    let _ = AfterstateMcts::new().search(&mut Wager, &(), &[3], simulations(1));
}

/// Bounds must be ordered.
#[test]
#[should_panic(expected = "low < high")]
fn empty_bounds_panic() {
    let _ = AfterstateMcts::<Wager>::new().with_value_bounds(0.0, 0.0);
}

/// Root noise must be valid.
#[test]
#[should_panic(expected = "root noise")]
fn invalid_noise_panics() {
    let _ = AfterstateMcts::<Wager>::new().with_root_noise(RootNoise {
        alpha: 0.0,
        fraction: 0.5,
    });
}
