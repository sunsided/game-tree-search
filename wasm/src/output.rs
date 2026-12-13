//! The results of the searches as trees of plain values ([`Output`]).
//!
//! The bindings turn them into JavaScript objects, the example `golden` into JSON.

use game_tree_search::{Bound, MctsResult, ScoredMove, SearchResult, Stats, TotalF64, TreeStats};
use js_sys::{Array, Object, Reflect};
use wasm_bindgen::JsValue;

use crate::game::Move;

/// A part of a result in a game with moves of type `M`.
#[derive(Debug, Clone)]
pub enum Output<M> {
    /// A number.
    Number(f64),
    /// A yes or no.
    Flag(bool),
    /// A word, such as a bound.
    Word(&'static str),
    /// A move.
    Move(M),
    /// An array.
    List(Vec<Self>),
    /// An object.
    Object(Vec<(&'static str, Self)>),
}

impl<M> Output<M> {
    /// A whole number, exact up to 2^53.
    #[expect(clippy::cast_precision_loss, reason = "no counter gets near 2^53")]
    const fn count(value: u64) -> Self {
        Self::Number(value as f64)
    }

    /// The array of `values`.
    fn numbers(values: Vec<f64>) -> Self {
        Self::List(values.into_iter().map(Self::Number).collect())
    }
}

/// A move as JavaScript sees it.
pub trait IntoMove {
    /// The value.
    fn into_move(self) -> JsValue;
}

impl IntoMove for Move {
    fn into_move(self) -> JsValue {
        self.value().clone()
    }
}

/// An action of a model.
impl IntoMove for usize {
    fn into_move(self) -> JsValue {
        self.into()
    }
}

impl<M: IntoMove> Output<M> {
    /// The JavaScript value.
    #[must_use]
    pub fn into_js(self) -> JsValue {
        match self {
            Self::Number(number) => number.into(),
            Self::Flag(flag) => flag.into(),
            Self::Word(word) => word.into(),
            Self::Move(mv) => mv.into_move(),
            Self::List(items) => items
                .into_iter()
                .map(Self::into_js)
                .collect::<Array>()
                .into(),
            Self::Object(fields) => {
                let fields = fields
                    .into_iter()
                    .map(|(key, value)| (key, value.into_js()));

                object(fields)
            }
        }
    }
}

/// A JavaScript object with `fields`.
pub fn object(fields: impl IntoIterator<Item = (&'static str, JsValue)>) -> JsValue {
    let object = Object::new();
    for (key, value) in fields {
        // Setting a field of a new object cannot fail.
        let set = Reflect::set(&object, &key.into(), &value);
        debug_assert!(set.is_ok(), "a new object takes every field");
    }

    object.into()
}

/// The result of a search to some depth.
#[must_use]
pub fn search<M: Clone>(result: &SearchResult<M, TotalF64>) -> Output<M> {
    let mut fields = vec![
        ("score", Output::Number(result.score.get())),
        ("bound", bound(result.bound)),
        ("pv", scored_moves(&result.pv)),
        ("rootMoves", scored_moves(&result.root_moves)),
        ("unexamined", Output::count(result.unexamined as u64)),
        ("depth", Output::count(result.depth.into())),
        ("proven", Output::Flag(result.proven)),
        ("stats", stats(&result.stats)),
    ];
    if let Some(best) = result.best() {
        fields.push(("best", Output::Move(best.clone())));
    }

    Output::Object(fields)
}

/// The name of `bound`.
fn bound<M>(bound: Bound) -> Output<M> {
    Output::Word(match bound {
        Bound::Exact => "exact",
        Bound::Lower => "lower",
        Bound::Upper => "upper",
        Bound::Approximate => "approximate",
    })
}

/// A list of moves with their scores.
fn scored_moves<M: Clone>(moves: &[ScoredMove<M, TotalF64>]) -> Output<M> {
    let scored = |step: &ScoredMove<M, TotalF64>| {
        Output::Object(vec![
            ("move", Output::Move(step.mv.clone())),
            ("score", Output::Number(step.score.get())),
            ("bound", bound(step.bound)),
        ])
    };

    Output::List(moves.iter().map(scored).collect())
}

/// The counters of a search to some depth.
fn stats<M>(stats: &Stats) -> Output<M> {
    Output::Object(vec![
        ("nodes", Output::count(stats.nodes)),
        ("cuts", Output::count(stats.cuts)),
        ("horizon", Output::count(stats.horizon)),
        ("maxPly", Output::count(stats.max_ply.into())),
        ("tableHits", Output::count(stats.table_hits)),
        ("researches", Output::count(stats.researches)),
        ("passes", Output::count(stats.passes)),
        ("widenings", Output::count(stats.widenings)),
    ])
}

/// The result of a Monte Carlo tree search.
#[must_use]
pub fn tree<M: Clone>(result: &MctsResult<M>) -> Output<M> {
    let root = result.root.iter().map(|root| {
        Output::Object(vec![
            ("move", Output::Move(root.mv.clone())),
            ("visits", Output::count(root.visits.into())),
            ("value", Output::Number(root.value)),
            ("mean", Output::Number(root.mean())),
        ])
    });
    let mut fields = vec![
        ("root", Output::List(root.collect())),
        (
            "pv",
            Output::List(result.pv.iter().cloned().map(Output::Move).collect()),
        ),
        ("value", Output::Number(result.value)),
        ("policy", Output::numbers(result.policy())),
        ("stats", tree_stats(&result.stats)),
    ];
    if let Some(best) = &result.best {
        fields.push(("best", Output::Move(best.clone())));
    }
    if let Some(improved) = &result.improved {
        fields.push(("improved", Output::numbers(improved.clone())));
    }

    Output::Object(fields)
}

/// The counters of a Monte Carlo tree search.
fn tree_stats<M>(stats: &TreeStats) -> Output<M> {
    Output::Object(vec![
        ("simulations", Output::count(stats.simulations)),
        ("nodes", Output::count(stats.nodes)),
        ("depth", Output::count(stats.depth.into())),
    ])
}
