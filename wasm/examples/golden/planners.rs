//! The cases of the Monte Carlo tree searches over a learned model.

use game_tree_search::{
    AfterstateMcts, Gumbel, MctsResult, ModelMcts, RootNoise, SplitMix64, TreeStats, Uct,
};
use game_tree_search_wasm::output;
use serde_json::{Value, json};

use crate::models::Hashes;
use crate::{Cases, json_of, named};

/// The JSON form of a result.
fn found(result: &MctsResult<usize>) -> Value {
    json_of(output::tree(result))
}

/// Stops after 100 simulations.
fn budget(stats: &TreeStats) -> bool {
    stats.simulations >= 100
}

/// The noise of the cases.
const NOISE: RootNoise = RootNoise {
    alpha: 0.3,
    fraction: 0.25,
};

/// Adds every case.
pub fn add(cases: &mut Cases) {
    add_model(cases);
    add_afterstate(cases);
}

/// Adds the class `ModelMcts`, for models with and without `dynamicsBatch`.
fn add_model(cases: &mut Cases) {
    for name in ["model", "batchedModel"] {
        let mut mcts = ModelMcts::new();
        cases.object("ModelMcts", &json!([named(name)]), &model_calls(&mut mcts));

        let options = json!({
            "seed": 9,
            "rootNoise": { "alpha": 0.3, "fraction": 0.25 },
            "selection": { "type": "uct" },
            "valueBounds": [-20, 20],
        });
        let mut mcts = ModelMcts::new()
            .with_rng(SplitMix64::new(9))
            .with_selection(Uct::default())
            .with_root_noise(NOISE)
            .with_value_bounds(-20.0, 20.0);
        let arguments = json!([named(name), options]);
        cases.object("ModelMcts", &arguments, &model_calls(&mut mcts));
    }
}

/// The calls of every method of `mcts`.
fn model_calls<S: game_tree_search::Selection>(
    mcts: &mut ModelMcts<Hashes, S, SplitMix64>,
) -> Vec<Value> {
    let all = [0, 1, 2, 3];
    let first = mcts.search(&mut Hashes, &5, &all, budget);
    let drawn = first.sample(1.0, &mut SplitMix64::new(2));
    let mut calls = vec![
        json!(["search", [5, { "maxSimulations": 100 }], found(&first)]),
        json!(["sample", [1, { "$random": 2 }], drawn]),
    ];

    let some = mcts.search(&mut Hashes, &6, &[2, 0], budget);
    let options = json!({ "maxSimulations": 100, "legal": [2, 0] });
    calls.push(json!(["search", [6, options], found(&some)]));

    let batched = mcts.search_batched(&mut Hashes, &5, &all, 8, budget);
    let options = json!({ "maxSimulations": 100, "batch": 8 });
    calls.push(json!(["searchBatched", [5, options], found(&batched)]));

    let gumbel = Gumbel {
        considered: 3,
        scale: 0.5,
        visit_offset: 20.0,
        value_scale: 0.2,
    };
    let halved = mcts.search_gumbel(&mut Hashes, &5, &all, 40, &gumbel);
    let options = json!({
        "simulations": 40,
        "considered": 3,
        "scale": 0.5,
        "visitOffset": 20,
        "valueScale": 0.2,
    });
    calls.push(json!(["searchGumbel", [5, options], found(&halved)]));

    calls
}

/// Adds the class `AfterstateMcts`.
fn add_afterstate(cases: &mut Cases) {
    let mut plain = AfterstateMcts::new();
    cases.object(
        "AfterstateMcts",
        &json!([named("chanceModel")]),
        &afterstate_calls(&mut plain),
    );

    let options = json!({
        "seed": 9,
        "rootNoise": { "alpha": 0.3, "fraction": 0.25 },
        "valueBounds": [-20, 20],
    });
    let mut noisy = AfterstateMcts::new()
        .with_rng(SplitMix64::new(9))
        .with_root_noise(NOISE)
        .with_value_bounds(-20.0, 20.0);
    cases.object(
        "AfterstateMcts",
        &json!([named("chanceModel"), options]),
        &afterstate_calls(&mut noisy),
    );
}

/// The calls of every method of `mcts`.
fn afterstate_calls(mcts: &mut AfterstateMcts<Hashes>) -> Vec<Value> {
    let all = mcts.search(&mut Hashes, &5, &[0, 1, 2, 3], budget);
    let drawn = all.sample(0.5, &mut SplitMix64::new(2));
    let some = mcts.search(&mut Hashes, &6, &[3, 1], budget);

    vec![
        json!(["search", [5, { "maxSimulations": 100 }], found(&all)]),
        json!(["sample", [0.5, { "$random": 2 }], drawn]),
        json!(["search", [6, { "maxSimulations": 100, "legal": [3, 1] }], found(&some)]),
    ]
}
