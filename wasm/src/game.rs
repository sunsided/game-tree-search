//! The game behind every search: [`AnyGame`] calls the methods of a JavaScript object.

use std::cell::OnceCell;
use std::rc::Rc;

use game_tree_search::{Game, Hashed, Incremental, Rewarded, Side, Stochastic, TotalF64};
use js_sys::{Array, JSON};
use wasm_bindgen::JsValue;

use crate::bridge::error;
use crate::callback::{
    Callback, Failure, MAX_VALUE, array, boolean, describe, number, number_in, side, side_name,
};
use crate::fields::Fields;
use crate::table;

/// The most plies below the root, including quiescence. The searches call themselves once per
/// ply. An overflow of the stack would leave the module unusable, and the stack of a browser or
/// a worker can be much smaller than that of Node.
pub const MAX_PLIES: u32 = 250;

/// A position as JavaScript made it.
#[derive(Debug, Clone)]
pub struct Position {
    /// The value, which only the functions of the game look into.
    value: JsValue,
    /// The moves from the root of the search.
    ply: u32,
}

impl Position {
    /// The root of a search.
    #[must_use]
    pub fn root(value: &JsValue) -> Self {
        Self {
            value: value.clone(),
            ply: 0,
        }
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &JsValue {
        &self.value
    }
}

/// A move as JavaScript made it, and its JSON text once a comparison needed it.
#[derive(Debug, Clone)]
pub struct Move(Rc<(JsValue, OnceCell<Option<String>>)>);

impl Move {
    /// Wraps `value`.
    #[must_use]
    pub fn new(value: JsValue) -> Self {
        Self(Rc::new((value, OnceCell::new())))
    }

    /// The value.
    #[must_use]
    pub fn value(&self) -> &JsValue {
        &self.0.0
    }

    /// The JSON text of an object; `None` for other values and without a JSON form.
    fn text(&self) -> Option<&str> {
        let text = || {
            let json = Some(self.value()).filter(|value| value.is_object())?;

            JSON::stringify(json).ok()?.as_string()
        };

        self.0.1.get_or_init(text).as_deref()
    }
}

impl PartialEq for Move {
    /// Compares with `===`, and objects also by their JSON text.
    fn eq(&self, other: &Self) -> bool {
        self.value() == other.value()
            || self
                .text()
                .is_some_and(|text| other.text().is_some_and(|other| text == other))
    }
}

/// Reads a list of moves.
///
/// # Errors
///
/// Returns a message if `value` is not an array or has `undefined` in it.
pub fn moves(value: &JsValue) -> Result<Vec<Move>, String> {
    array(value)?.iter().map(one_move).collect()
}

/// Reads a move.
fn one_move(value: JsValue) -> Result<Move, String> {
    if value.is_undefined() {
        return Err("a move must not be undefined".into());
    }

    Ok(Move::new(value))
}

/// The array of `moves` for JavaScript.
#[must_use]
pub fn move_array(moves: &[Move]) -> Array {
    moves.iter().map(Move::value).collect()
}

/// A game whose rules are the methods of a JavaScript object.
///
/// After one of them failed, the game has no moves and calls nothing more, so that every
/// search ends soon.
#[derive(Debug, Clone)]
pub struct AnyGame {
    /// `sideToMove(position)`.
    side_to_move: Callback,
    /// `moves(position)`.
    moves: Callback,
    /// `play(position, move)`.
    play: Callback,
    /// `evaluate(position)`.
    evaluate: Callback,
    /// `orderMoves(position, moves)`.
    order_moves: Option<Callback>,
    /// `noisyMoves(position)`.
    noisy_moves: Option<Callback>,
    /// `satisfices(side, score)`.
    satisfices: Option<Callback>,
    /// `reward(score)`.
    reward: Option<Callback>,
    /// `outcomes(position)`.
    outcomes: Option<Callback>,
    /// `key(position)`.
    key: Option<Callback>,
    /// `make(position, move)`.
    make: Option<Callback>,
    /// `unmake(position, move, undo)`.
    unmake: Option<Callback>,
    /// Where the errors go.
    failure: Failure,
}

impl AnyGame {
    /// Reads the game `value`, which must have the methods in `needed` besides the basic four.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a method is missing or not a function.
    pub fn read(value: &JsValue, needed: &[&str], failure: &Failure) -> Result<Self, JsValue> {
        let fields = Fields::any("game", value)?;
        for name in needed {
            fields.require(name)?;
        }

        Ok(Self {
            side_to_move: fields.require_callback("sideToMove", failure)?,
            moves: fields.require_callback("moves", failure)?,
            play: fields.require_callback("play", failure)?,
            evaluate: fields.require_callback("evaluate", failure)?,
            order_moves: fields.callback("orderMoves", failure)?,
            noisy_moves: fields.callback("noisyMoves", failure)?,
            satisfices: fields.callback("satisfices", failure)?,
            reward: fields.callback("reward", failure)?,
            outcomes: fields.callback("outcomes", failure)?,
            key: fields.callback("key", failure)?,
            make: fields.callback("make", failure)?,
            unmake: fields.callback("unmake", failure)?,
            failure: failure.clone(),
        })
    }

    /// Where the errors of the methods go.
    #[must_use]
    pub const fn failure(&self) -> &Failure {
        &self.failure
    }

    /// Fails unless the game can change a position in place.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `make` or `unmake` is missing.
    pub fn check_in_place(&self) -> Result<(), JsValue> {
        if self.make.is_none() || self.unmake.is_none() {
            return Err(error("invalid game: this search needs `make` and `unmake`"));
        }

        Ok(())
    }

    /// Returns `false` and keeps an error if `position` is too deep for more noisy moves.
    fn may_quiesce(&self, position: &Position) -> bool {
        if position.ply < MAX_PLIES {
            return true;
        }

        self.failure.catch::<()>(Err(error(&format!(
            "noisyMoves still has moves {MAX_PLIES} plies below the root"
        ))));
        false
    }
}

impl Game for AnyGame {
    type Position = Position;
    type Move = Move;
    type Score = TotalF64;

    fn side_to_move(&self, position: &Position) -> Side {
        self.side_to_move
            .call(&[&position.value], side)
            .unwrap_or(Side::Max)
    }

    fn moves(&self, position: &Position, out: &mut Vec<Move>) {
        out.extend(
            self.moves
                .call(&[&position.value], moves)
                .unwrap_or_default(),
        );
    }

    fn play(&self, position: &Position, mv: &Move) -> Position {
        let value = self
            .play
            .call(&[&position.value, mv.value()], |value| Ok(value.clone()));

        Position {
            value: value.unwrap_or(JsValue::UNDEFINED),
            ply: position.ply.saturating_add(1),
        }
    }

    fn evaluate(&self, position: &Position) -> TotalF64 {
        self.evaluate
            .call(&[&position.value], number)
            .and_then(TotalF64::new)
            .unwrap_or_default()
    }

    fn order_moves(&self, position: &Position, list: &mut [Move]) {
        let Some(order) = &self.order_moves else {
            return;
        };

        let passed = move_array(list);
        let ordered = order.call(&[&position.value, &passed], |returned| {
            // `sort` works in place, `toSorted` returns a new array.
            let ordered = if returned.is_undefined() {
                moves(&passed)?
            } else {
                moves(returned)?
            };
            if ordered.len() != list.len() {
                return Err(format!(
                    "expected {} moves, got {}",
                    list.len(),
                    ordered.len()
                ));
            }

            Ok(ordered)
        });

        if let Some(ordered) = ordered {
            list.clone_from_slice(&ordered);
        }
    }

    fn noisy_moves(&self, position: &Position, out: &mut Vec<Move>) {
        let Some(noisy_moves) = &self.noisy_moves else {
            return;
        };

        let noisy = noisy_moves
            .call(&[&position.value], moves)
            .unwrap_or_default();
        if noisy.is_empty() || self.may_quiesce(position) {
            out.extend(noisy);
        }
    }

    fn satisfices(&self, side: Side, score: TotalF64) -> bool {
        self.satisfices
            .as_ref()
            .and_then(|satisfices| {
                satisfices.call(&[&side_name(side), &score.get().into()], boolean)
            })
            .unwrap_or(false)
    }
}

impl Rewarded for AnyGame {
    fn reward(&self, score: TotalF64) -> f64 {
        self.reward
            .as_ref()
            .and_then(|reward| {
                reward.call(&[&score.get().into()], |value| number_in(value, 0.0, 1.0))
            })
            .unwrap_or(0.5)
    }
}

impl Stochastic for AnyGame {
    fn outcomes(&self, position: &Position, out: &mut Vec<(Move, f64)>) {
        let Some(outcomes) = &self.outcomes else {
            return;
        };

        let drawn = outcomes.call(&[&position.value], |value| {
            array(value)?.iter().map(|pair| outcome(&pair)).collect()
        });
        out.extend(drawn.unwrap_or_else(Vec::new));
    }
}

/// Reads an outcome: `[move, probability]`.
fn outcome(pair: &JsValue) -> Result<(Move, f64), String> {
    let pair = array(pair)?;
    let weight = number_in(&pair.get(1), f64::MIN_POSITIVE, MAX_VALUE)?;

    Ok((one_move(pair.get(0))?, weight))
}

impl Hashed for AnyGame {
    type Key = u128;

    fn key(&self, position: &Position) -> u128 {
        self.key
            .as_ref()
            .and_then(|key| key.call(&[&position.value], read_key))
            .unwrap_or_default()
    }
}

/// Reads a key: a string, a number or a `bigint`.
fn read_key(value: &JsValue) -> Result<u128, String> {
    if let Some(text) = value.as_string() {
        return Ok(table::key("string", &text));
    }
    if value.as_f64().is_some() {
        return Ok(table::key("number", &number(value)?.to_string()));
    }
    if value.is_bigint() {
        let digits = js_sys::BigInt::from(value.clone())
            .to_string(10)
            .map_err(|_| "a bigint without digits")?;
        return Ok(table::key("bigint", &String::from(digits)));
    }

    Err(format!(
        "expected a string, a number or a bigint, got {}",
        describe(value)
    ))
}

impl Incremental for AnyGame {
    /// What `make` returned; `None` if it did not play the move because of an error.
    type Undo = Option<JsValue>;

    fn make(&self, position: &mut Position, mv: &Move) -> Option<JsValue> {
        position.ply = position.ply.saturating_add(1);

        self.make
            .as_ref()?
            .call(&[&position.value, mv.value()], |undo| Ok(undo.clone()))
    }

    /// Also works after an error, so that the caller gets the root position back unchanged.
    fn unmake(&self, position: &mut Position, mv: &Move, undo: Option<JsValue>) {
        position.ply = position.ply.saturating_sub(1);
        if let (Some(unmake), Some(undo)) = (&self.unmake, undo) {
            unmake.force(&[&position.value, mv.value(), &undo], |_| Ok(()));
        }
    }
}
