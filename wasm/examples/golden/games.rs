//! The games of the cases. `tests/games.js` has the same ones.

use game_tree_search::{Game, Hashed, Incremental, Rewarded, Side, Stochastic, TotalF64};
use game_tree_search_wasm::table;

/// Mixes the bits of `value`, as `mix` in `tests/games.js` does.
pub const fn mix(value: u32) -> u32 {
    let mut z = value.wrapping_add(0x9e37_79b9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
    z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);

    z ^ (z >> 16)
}

/// `value` as a score.
pub fn score(value: f64) -> TotalF64 {
    TotalF64::new(value).expect("not NaN")
}

/// A game whose tree comes from hashes. One side often moves several times in a row, and
/// different lines often reach the same position.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tree {
    /// Whether some moves go on past the horizon, and every third position draws its move.
    pub wild: bool,
    /// Whether [`Game::order_moves`] puts the last move first.
    pub reversed: bool,
    /// Whether a score from 30 is good enough for [`Side::Max`].
    pub content: bool,
}

impl Tree {
    /// Random bits of a position for the purpose `salt`.
    fn hash((id, ply): (u32, u32), salt: u32) -> u32 {
        mix(id ^ (ply << 16) ^ (salt << 24))
    }
}

impl Game for Tree {
    /// The number of the position among those of its ply, and the ply.
    type Position = (u32, u32);
    /// The index of the move.
    type Move = u32;
    type Score = TotalF64;

    fn side_to_move(&self, &position: &(u32, u32)) -> Side {
        if Self::hash(position, 1).is_multiple_of(2) {
            Side::Max
        } else {
            Side::Min
        }
    }

    /// The game ends after 12 plies or with a chance of one in five.
    fn moves(&self, &position: &(u32, u32), moves: &mut Vec<u32>) {
        if position.1 < 12 {
            moves.extend(0..Self::hash(position, 2) % 5);
        }
    }

    fn play(&self, &(id, ply): &(u32, u32), &mv: &u32) -> (u32, u32) {
        (Self::hash((id, ply), 3 + mv) % 50, ply + 1)
    }

    /// From -50 to 50 in quarters.
    fn evaluate(&self, &position: &(u32, u32)) -> TotalF64 {
        score(f64::from(Self::hash(position, 10) % 401) / 4.0 - 50.0)
    }

    fn order_moves(&self, _: &(u32, u32), moves: &mut [u32]) {
        if self.reversed {
            moves.reverse();
        }
    }

    fn noisy_moves(&self, position: &(u32, u32), moves: &mut Vec<u32>) {
        if self.wild {
            self.moves(position, moves);
            moves.retain(|mv| mv % 2 == 1);
        }
    }

    fn satisfices(&self, side: Side, score: TotalF64) -> bool {
        self.content && side == Side::Max && score.get() >= 30.0
    }
}

impl Rewarded for Tree {
    fn reward(&self, score: TotalF64) -> f64 {
        (score.get() + 50.0) / 100.0
    }
}

impl Stochastic for Tree {
    fn outcomes(&self, &position: &(u32, u32), outcomes: &mut Vec<(u32, f64)>) {
        if self.wild && Self::hash(position, 11).is_multiple_of(3) {
            let mut moves = Vec::new();
            self.moves(&position, &mut moves);
            outcomes.extend(moves.into_iter().map(|mv| (mv, f64::from(mv + 1))));
        }
    }
}

impl Hashed for Tree {
    /// As the bindings hash the number that JavaScript returns.
    type Key = u128;

    fn key(&self, &(id, ply): &(u32, u32)) -> u128 {
        table::key("number", &f64::from(ply * 1000 + id).to_string())
    }
}

impl Incremental for Tree {
    /// The position before the move.
    type Undo = (u32, u32);

    fn make(&self, position: &mut (u32, u32), mv: &u32) -> (u32, u32) {
        let next = self.play(position, mv);

        std::mem::replace(position, next)
    }

    fn unmake(&self, position: &mut (u32, u32), _: &u32, undo: (u32, u32)) {
        *position = undo;
    }
}

/// The trees by the names in `tests/games.js`.
pub const TREES: [(&str, Tree); 3] = [
    (
        "tree",
        Tree {
            wild: false,
            reversed: false,
            content: false,
        },
    ),
    (
        "wild",
        Tree {
            wild: true,
            reversed: true,
            content: false,
        },
    ),
    (
        "content",
        Tree {
            wild: false,
            reversed: true,
            content: true,
        },
    ),
];
