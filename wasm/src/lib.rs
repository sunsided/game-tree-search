//! WebAssembly bindings of [`game_tree_search`], published as the npm package
//! `@sunsided/game-tree-search`.
//!
//! Every search runs on one game type, [`game::AnyGame`], which calls the functions of a
//! JavaScript object. Positions and moves stay JavaScript values and are never copied.
//!
//! [`fields`] reads what JavaScript passes, [`output`] builds what it gets. The TypeScript
//! declarations are written by hand in `index.d.ts`.
//!
//! A panic would leave the module in an undefined state. So the bindings check every
//! precondition of [`game_tree_search`] first and report it as a JavaScript `Error`. For the
//! same reason an error of a JavaScript function waits in [`callback::Failure`] until the
//! search ends.

pub mod afterstate;
pub mod bridge;
pub mod callback;
pub mod evaluator;
pub mod fields;
pub mod game;
pub mod mcts;
pub mod model;
pub mod output;
pub mod planner;
pub mod random;
pub mod search;
pub mod searcher;
pub mod selection;
pub mod table;
