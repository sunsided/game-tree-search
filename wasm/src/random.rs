//! Random numbers: the class `SplitMix64`, and the source a search draws from ([`AnyRandom`]).

use game_tree_search::{self as gts, Random};
use wasm_bindgen::prelude::*;

use crate::bridge::error;
use crate::callback::{Callback, Failure, describe, number};
use crate::fields::{Fields, count, whole};

/// See [`game_tree_search::SplitMix64`].
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct SplitMix64(gts::SplitMix64);

#[wasm_bindgen]
impl SplitMix64 {
    /// A generator that starts from `seed`, a whole number or a `bigint`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `seed` is something else.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: &JsValue) -> Result<Self, JsValue> {
        read_seed(seed)
            .map(|seed| Self(gts::SplitMix64::new(seed)))
            .map_err(|message| error(&format!("invalid seed: {message}")))
    }

    /// The next 64 random bits, a `bigint`.
    #[wasm_bindgen(js_name = nextU64)]
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// A random whole number below `limit`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `limit` is not a whole number from 1 to 4294967295.
    pub fn below(&mut self, limit: &JsValue) -> Result<u32, JsValue> {
        let limit = whole(limit, 1, u32::MAX)
            .map_err(|message| error(&format!("invalid limit: {message}")))?;

        u32::try_from(self.0.below(limit as usize)).map_err(|_| error("not below the limit"))
    }
}

impl SplitMix64 {
    /// The generator of the crate.
    pub const fn inner(&mut self) -> &mut gts::SplitMix64 {
        &mut self.0
    }
}

/// Reads a seed.
fn read_seed(value: &JsValue) -> Result<u64, String> {
    if value.is_bigint() {
        return u64::try_from(value.clone())
            .map_err(|_| "expected a bigint from 0 to 2n ** 64n - 1n".into());
    }

    count(value)
}

/// Where a search gets its random numbers from.
#[derive(Debug, Clone)]
pub enum AnyRandom {
    /// The generator of the crate.
    Seeded(gts::SplitMix64),
    /// A function such as `Math.random`.
    Function(Callback),
}

impl AnyRandom {
    /// Reads the option `seed` or `random` of `options`. Without both the seed is 0.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if one does not fit, or for both.
    pub fn read(options: &Fields, failure: &Failure) -> Result<Self, JsValue> {
        let seed = options.read("seed", read_seed)?;
        match (seed, options.callback("random", failure)?) {
            (Some(_), Some(_)) => Err(error("invalid options: set seed or random, not both")),
            (_, Some(function)) => Ok(Self::Function(function)),
            (seed, None) => Ok(Self::Seeded(gts::SplitMix64::new(seed.unwrap_or(0)))),
        }
    }
}

impl Random for AnyRandom {
    fn next_u64(&mut self) -> u64 {
        match self {
            Self::Seeded(random) => random.next_u64(),
            // A JavaScript number has only 53 random bits, and the low ones matter too.
            Self::Function(function) => (half(function) << 32) | half(function),
        }
    }
}

/// 32 random bits from a `function` that returns numbers from 0 to below 1.
fn half(function: &Callback) -> u64 {
    /// 2^32.
    const RANGE: f64 = 4_294_967_296.0;

    let unit = function.call(&[], |value| {
        number(value)
            .ok()
            .filter(|unit| (0.0..1.0).contains(unit))
            .ok_or_else(|| {
                format!(
                    "expected a number from 0 to below 1, got {}",
                    describe(value)
                )
            })
    });

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "from 0 to below 2^32; the fraction has no use"
    )]
    let bits = (unit.unwrap_or(0.0) * RANGE) as u64;
    bits
}
