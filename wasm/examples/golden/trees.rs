//! The cases of the Monte Carlo tree search over the rules of a game.

use game_tree_search::{
    BatchEvaluator, BatchLeaf, Evaluation, Evaluator, Gumbel, Mcts, MuZeroPuct, NodeStats, Puct,
    Random, Rollout, RootNoise, Selection, Side, SplitMix64, StaticValue, TreeStats, Uct,
};
use game_tree_search_wasm::output;
use serde_json::{Value, json};

use crate::games::{TREES, Tree};
use crate::{Cases, json_of, named};

/// The root of the cases.
const ROOT: (u32, u32) = (1, 0);

/// `judge` in `tests/games.js`: an evaluator with priors, for single leaves and batches.
#[derive(Debug, Clone, Copy)]
struct Judge;

impl Judge {
    /// The value of a position.
    fn value((id, _): (u32, u32)) -> f64 {
        f64::from(id) / 50.0
    }

    /// The prior of a move.
    fn prior(mv: u32) -> f64 {
        f64::from(mv + 1)
    }
}

impl Evaluator<Tree> for Judge {
    fn evaluate<R: Random>(&mut self, _: &Tree, &position: &(u32, u32), _: &mut R) -> Evaluation {
        Evaluation::new(Self::value(position))
    }

    fn priors(&mut self, _: &Tree, _: &(u32, u32), moves: &[u32], priors: &mut Vec<f64>) {
        priors.extend(moves.iter().map(|&mv| Self::prior(mv)));
    }
}

impl BatchEvaluator<Tree> for Judge {
    fn evaluate_batch(
        &mut self,
        _: &Tree,
        leaves: &[BatchLeaf<'_, (u32, u32), u32>],
        values: &mut Vec<f64>,
        priors: &mut Vec<f64>,
    ) {
        values.extend(leaves.iter().map(|leaf| Self::value(*leaf.position)));
        let moves = leaves.iter().flat_map(|leaf| leaf.moves);
        priors.extend(moves.map(|&mv| Self::prior(mv)));
    }
}

/// `greedy` in `tests/games.js`: a selection rule.
#[derive(Debug, Clone, Copy)]
struct Greedy;

impl Selection for Greedy {
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64 {
        let visits = f64::from(child.visits + 1);

        child.mean_for(side) + child.prior * f64::from(parent.visits) / (visits * visits)
    }

    fn unvisited_first(&self) -> bool {
        false
    }
}

/// Adds every case.
pub fn add(cases: &mut Cases) {
    for (name, tree) in TREES {
        let mut add = |options: Value, calls: Vec<Value>| {
            cases.object("Mcts", &json!([named(name), options]), &calls);
        };

        add(json!({}), calls(Mcts::new(), tree));
        let (options, mcts) = uct();
        add(options, calls(mcts, tree));
        let (options, mcts) = short_rollouts();
        add(options, calls(mcts, tree));
        let (options, mcts) = noisy_puct();
        add(options, calls(mcts, tree));

        let custom = Mcts::new().with_evaluator(Judge).with_selection(Greedy);
        add(
            json!({ "evaluator": named("judge"), "selection": named("greedy") }),
            calls(custom, tree),
        );
    }
}

/// UCT with the evaluation of the game.
fn uct() -> (Value, Mcts<Tree, StaticValue>) {
    let options = json!({
        "seed": 5,
        "evaluator": { "type": "static" },
        "selection": { "type": "uct", "exploration": 0.5 },
    });
    let mcts = Mcts::new()
        .with_evaluator(StaticValue)
        .with_selection(Uct { exploration: 0.5 })
        .with_rng(SplitMix64::new(5));

    (options, mcts)
}

/// The rule of `MuZero` with short rollouts.
fn short_rollouts() -> (Value, Mcts<Tree, Rollout<u32>, MuZeroPuct>) {
    let options = json!({
        "seed": 6,
        "evaluator": { "type": "rollout", "maxPlies": 3 },
        "selection": { "type": "muZeroPuct", "cInit": 2, "cBase": 100 },
    });
    let selection = MuZeroPuct {
        c_init: 2.0,
        c_base: 100.0,
    };
    let mcts = Mcts::new()
        .with_evaluator(Rollout::new(3))
        .with_selection(selection)
        .with_rng(SplitMix64::new(6));

    (options, mcts)
}

/// PUCT with priors and noise on them.
fn noisy_puct() -> (Value, Mcts<Tree, Judge, Puct>) {
    let options = json!({
        "seed": 7,
        "evaluator": named("judge"),
        "selection": { "type": "puct", "cPuct": 3 },
        "rootNoise": { "alpha": 0.5, "fraction": 0.5 },
    });
    let noise = RootNoise {
        alpha: 0.5,
        fraction: 0.5,
    };
    let mcts = Mcts::new()
        .with_evaluator(Judge)
        .with_selection(Puct { c_puct: 3.0 })
        .with_rng(SplitMix64::new(7))
        .with_root_noise(noise);

    (options, mcts)
}

/// The calls of every method of `mcts`, one after the other.
fn calls<E: Evaluator<Tree>, S: Selection>(
    mut mcts: Mcts<Tree, E, S, SplitMix64>,
    tree: Tree,
) -> Vec<Value> {
    let budget = |stats: &TreeStats| stats.simulations >= 200;
    let first = mcts.search(&tree, &ROOT, budget);
    let mut calls = vec![
        json!(["search", [ROOT, { "maxSimulations": 200 }], json_of(output::tree(&first))]),
        json!(["sample", [1, { "$random": 3 }], first.sample(1.0, &mut SplitMix64::new(3))]),
        json!(["sample", [0, { "$random": 3 }], first.sample(0.0, &mut SplitMix64::new(3))]),
    ];

    let played = first.best.expect("the root has moves");
    let next = game_tree_search::Game::play(&tree, &ROOT, &played);
    calls.push(json!(["advance", [[played]], mcts.advance(&[played])]));
    let nodes = |stats: &TreeStats| stats.nodes >= 600 || stats.simulations >= 300;
    let second = mcts.search(&tree, &next, nodes);
    let limits = json!({ "maxNodes": 600, "maxSimulations": 300 });
    calls.push(json!([
        "search",
        [next, limits],
        json_of(output::tree(&second))
    ]));

    let batched = mcts.search_batched(&tree, &ROOT, 8, &mut Judge, budget);
    let options =
        json!({ "maxSimulations": 200, "batch": 8, "evaluateBatch": named("judgeBatch") });
    calls.push(json!([
        "searchBatched",
        [ROOT, options],
        json_of(output::tree(&batched))
    ]));

    let gumbel = mcts.search_gumbel(&tree, &ROOT, 50, &Gumbel::default());
    let options = json!({ "simulations": 50 });
    calls.push(json!([
        "searchGumbel",
        [ROOT, options],
        json_of(output::tree(&gumbel))
    ]));

    calls
}
