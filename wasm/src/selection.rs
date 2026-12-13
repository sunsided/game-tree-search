//! The rule by which a Monte Carlo tree search chooses a child ([`AnySelection`]).

use game_tree_search::{MuZeroPuct, NodeStats, Puct, Selection, Side, Uct};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::{Callback, Failure, boolean, number, side_name};
use crate::fields::Fields;
use crate::output::object;

/// The largest constant of a rule. Scores stay finite with it.
const MAX_CONSTANT: f64 = 1e9;

/// Any selection rule.
#[derive(Debug, Clone)]
pub enum AnySelection {
    /// UCT.
    Uct(Uct),
    /// PUCT.
    Puct(Puct),
    /// The PUCT rule of `MuZero`.
    MuZeroPuct(MuZeroPuct),
    /// An object of the caller.
    Custom {
        /// `score(side, parent, child)`.
        score: Callback,
        /// Whether unvisited children come first, without a score.
        unvisited_first: bool,
    },
}

impl AnySelection {
    /// Reads the option `selection` of `options`; `None` if it is missing.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a field does not fit.
    pub fn read(options: &Fields, failure: &Failure) -> Result<Option<Self>, JsValue> {
        let Some(value) = options.get("selection")? else {
            return Ok(None);
        };

        let fields = Fields::any("selection", &value)?;
        let Some(kind) = fields.text("type")? else {
            return Self::custom(&fields, failure).map(Some);
        };

        Self::built_in(&kind, &value).map(Some)
    }

    /// Reads an object with the method `score`.
    fn custom(fields: &Fields, failure: &Failure) -> Result<Self, JsValue> {
        Ok(Self::Custom {
            score: fields.require_callback("score", failure)?,
            unvisited_first: fields.read("unvisitedFirst", boolean)?.unwrap_or(true),
        })
    }

    /// Reads the settings `value` of the rule `kind`.
    fn built_in(kind: &str, value: &JsValue) -> Result<Self, JsValue> {
        let fields = |known: &[&str]| Fields::new("selection", value, &[&["type"], known]);
        match kind {
            "uct" => {
                let exploration =
                    fields(&["exploration"])?.number("exploration", 0.0, MAX_CONSTANT)?;
                let default = Uct::default().exploration;

                Ok(Self::Uct(Uct {
                    exploration: exploration.unwrap_or(default),
                }))
            }
            "puct" => {
                let c_puct = fields(&["cPuct"])?.number("cPuct", 0.0, MAX_CONSTANT)?;
                let default = Puct::default().c_puct;

                Ok(Self::Puct(Puct {
                    c_puct: c_puct.unwrap_or(default),
                }))
            }
            "muZeroPuct" => {
                let fields = fields(&["cInit", "cBase"])?;
                let default = MuZeroPuct::default();

                Ok(Self::MuZeroPuct(MuZeroPuct {
                    c_init: fields
                        .number("cInit", 0.0, MAX_CONSTANT)?
                        .unwrap_or(default.c_init),
                    c_base: fields
                        .number("cBase", 1.0, MAX_CONSTANT)?
                        .unwrap_or(default.c_base),
                }))
            }
            other => Err(error(&format!("invalid selection: unknown type `{other}`"))),
        }
    }
}

impl Selection for AnySelection {
    fn score(&self, side: Side, parent: &NodeStats, child: &NodeStats) -> f64 {
        match self {
            Self::Uct(rule) => rule.score(side, parent, child),
            Self::Puct(rule) => rule.score(side, parent, child),
            Self::MuZeroPuct(rule) => rule.score(side, parent, child),
            Self::Custom { score, .. } => score
                .call(&[&side_name(side), &node(parent), &node(child)], number)
                .unwrap_or(0.0),
        }
    }

    fn unvisited_first(&self) -> bool {
        match self {
            Self::Uct(rule) => rule.unvisited_first(),
            Self::Puct(rule) => rule.unvisited_first(),
            Self::MuZeroPuct(rule) => rule.unvisited_first(),
            Self::Custom {
                unvisited_first, ..
            } => *unvisited_first,
        }
    }
}

/// The JavaScript form of the statistics of a node.
fn node(stats: &NodeStats) -> JsValue {
    object([
        ("visits", stats.visits.into()),
        ("value", stats.value.into()),
        ("prior", stats.prior.into()),
    ])
}
