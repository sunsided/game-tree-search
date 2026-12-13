//! The start of the module, its errors, and the [`Limit`] of a search.

use game_tree_search::{Budget, Stats, TreeStats};
use wasm_bindgen::prelude::*;

use crate::callback::Failure;

#[wasm_bindgen]
extern "C" {
    /// Milliseconds on a clock that never goes back. In browsers, workers and Node.
    #[wasm_bindgen(js_namespace = performance)]
    fn now() -> f64;
}

/// Turns a panic, which is a bug in the library, into a JavaScript exception with the
/// message instead of a bare `unreachable`.
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        wasm_bindgen::throw_str(&format!("bug in game-tree-search: {info}"))
    }));
}

/// A JavaScript `Error` with `message`.
#[must_use]
pub fn error(message: &str) -> JsValue {
    js_sys::Error::new(message).into()
}

/// When a search stops early. One type for all searches keeps the binary small.
#[derive(Debug, Clone)]
pub struct Limit {
    /// The most simulations of a Monte Carlo tree search.
    max_simulations: Option<u64>,
    /// The most nodes.
    max_nodes: Option<u64>,
    /// The time to stop at, on the clock of [`now`].
    deadline: Option<f64>,
    /// Stops the search after a callback failed.
    failure: Failure,
}

impl Limit {
    /// The limit for a search that starts now.
    #[must_use]
    pub fn new(
        max_simulations: Option<u64>,
        max_nodes: Option<u64>,
        timeout_ms: Option<f64>,
        failure: &Failure,
    ) -> Self {
        Self {
            max_simulations,
            max_nodes,
            deadline: timeout_ms.map(|timeout| now() + timeout),
            failure: failure.clone(),
        }
    }

    /// Returns `true` if nothing but an error stops the search.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.max_simulations.is_none() && self.max_nodes.is_none() && self.deadline.is_none()
    }

    /// Returns `true` if a callback failed, the search has `nodes`, or the time is up.
    fn reached(&self, nodes: u64) -> bool {
        self.failure.happened()
            || self.max_nodes.is_some_and(|max| nodes >= max)
            || self.deadline.is_some_and(|deadline| now() >= deadline)
    }
}

impl Budget<Stats> for Limit {
    fn exhausted(&mut self, stats: &Stats) -> bool {
        self.reached(stats.nodes)
    }
}

impl Budget<TreeStats> for Limit {
    fn exhausted(&mut self, stats: &TreeStats) -> bool {
        self.max_simulations
            .is_some_and(|max| stats.simulations >= max)
            || self.reached(stats.nodes)
    }
}
