//! Reads the objects that hold options, games and models ([`Fields`]).

use js_sys::{Array, Object, Reflect};
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::{Limit, error};
use crate::callback::{Callback, Failure, describe, number_in};

/// The fields that limit an alpha-beta search.
pub const LIMITS: [&str; 2] = ["maxNodes", "timeoutMs"];

/// The fields that limit a Monte Carlo tree search.
pub const TREE_LIMITS: [&str; 3] = ["maxSimulations", "maxNodes", "timeoutMs"];

/// A JavaScript object whose fields are read one by one.
#[derive(Debug, Clone)]
pub struct Fields {
    /// What the object is, for the error messages.
    name: &'static str,
    /// The object; `undefined` has no fields.
    object: JsValue,
}

impl Fields {
    /// Reads `value`, an object of the caller with any fields, such as an instance of a class.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not an object.
    pub fn any(name: &'static str, value: &JsValue) -> Result<Self, JsValue> {
        if !value.is_object() || Array::is_array(value) {
            return Err(error(&format!(
                "{name} must be an object, got {}",
                describe(value)
            )));
        }

        Ok(Self {
            name,
            object: value.clone(),
        })
    }

    /// Reads the options `value`, which may be `undefined`. Their names must be in one of the
    /// lists in `known`, so that a typo does not stay unnoticed.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not an object or has an unknown field.
    pub fn new(name: &'static str, value: &JsValue, known: &[&[&str]]) -> Result<Self, JsValue> {
        if value.is_undefined() {
            return Ok(Self {
                name,
                object: JsValue::UNDEFINED,
            });
        }

        let fields = Self::any(name, value)?;
        let keys = Object::keys(value.unchecked_ref::<Object>());
        let unknown = keys
            .iter()
            .filter_map(|key| key.as_string())
            .find(|key| !known.iter().any(|names| names.contains(&key.as_str())));

        unknown.map_or(Ok(fields), |key| {
            Err(error(&format!("invalid {name}: unknown field `{key}`")))
        })
    }

    /// The field `key`; `None` if it is missing or `undefined`.
    ///
    /// # Errors
    ///
    /// Returns what a getter throws.
    pub fn get(&self, key: &str) -> Result<Option<JsValue>, JsValue> {
        if self.object.is_undefined() {
            return Ok(None);
        }

        Reflect::get(&self.object, &key.into())
            .map(|value| Some(value).filter(|value| !value.is_undefined()))
    }

    /// The field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing.
    pub fn require(&self, key: &str) -> Result<JsValue, JsValue> {
        self.get(key)?.ok_or_else(|| self.missing(key))
    }

    /// The error for the missing field `key`.
    #[must_use]
    pub fn missing(&self, key: &str) -> JsValue {
        error(&format!("invalid {}: missing field `{key}`", self.name))
    }

    /// Reads the field `key` with `convert`; `None` if it is missing.
    ///
    /// # Errors
    ///
    /// Returns an `Error` with the message of `convert`.
    pub fn read<T>(
        &self,
        key: &str,
        convert: impl FnOnce(&JsValue) -> Result<T, String>,
    ) -> Result<Option<T>, JsValue> {
        self.get(key)?
            .map(|value| {
                convert(&value)
                    .map_err(|message| error(&format!("invalid {}: {key}: {message}", self.name)))
            })
            .transpose()
    }

    /// The method `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn callback(
        &self,
        key: &'static str,
        failure: &Failure,
    ) -> Result<Option<Callback>, JsValue> {
        self.get(key)?
            .map(|value| Callback::new(key, &self.object, &value, failure))
            .transpose()
    }

    /// The method `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_callback(
        &self,
        key: &'static str,
        failure: &Failure,
    ) -> Result<Callback, JsValue> {
        self.callback(key, failure)?
            .ok_or_else(|| self.missing(key))
    }

    /// The number from `low` to `high` in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn number(&self, key: &str, low: f64, high: f64) -> Result<Option<f64>, JsValue> {
        self.read(key, |value| number_in(value, low, high))
    }

    /// The whole number from `low` to `high` in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn size(&self, key: &str, low: u32, high: u32) -> Result<Option<u32>, JsValue> {
        self.read(key, |value| whole(value, low, high))
    }

    /// The whole number from `low` to `high` in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if it is missing or something else.
    pub fn require_size(&self, key: &str, low: u32, high: u32) -> Result<u32, JsValue> {
        self.size(key, low, high)?.ok_or_else(|| self.missing(key))
    }

    /// The text in the field `key`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is something else.
    pub fn text(&self, key: &str) -> Result<Option<String>, JsValue> {
        self.read(key, |value| {
            value
                .as_string()
                .ok_or_else(|| format!("expected a string, got {}", describe(value)))
        })
    }

    /// The limit in the fields [`LIMITS`] or [`TREE_LIMITS`]. The time starts now.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if a limit is not a number from 0, or a count is not whole.
    pub fn limit(&self, failure: &Failure) -> Result<Limit, JsValue> {
        Ok(Limit::new(
            self.read("maxSimulations", count)?,
            self.read("maxNodes", count)?,
            self.number("timeoutMs", 0.0, f64::INFINITY)?,
            failure,
        ))
    }

    /// The limit of a Monte Carlo tree search, which would run forever without one.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if there is no limit or a wrong one.
    pub fn tree_limit(&self, failure: &Failure) -> Result<Limit, JsValue> {
        let limit = self.limit(failure)?;
        if limit.is_open() {
            return Err(error(&format!(
                "invalid {}: set maxSimulations, maxNodes or timeoutMs",
                self.name
            )));
        }

        Ok(limit)
    }
}

/// Reads a whole number from `low` to `high`.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn whole(value: &JsValue, low: u32, high: u32) -> Result<u32, String> {
    count(value)
        .ok()
        .and_then(|number| u32::try_from(number).ok())
        .filter(|number| (low..=high).contains(number))
        .ok_or_else(|| {
            format!(
                "expected a whole number from {low} to {high}, got {}",
                describe(value)
            )
        })
}

/// Reads a whole number from 0 that a JavaScript number holds exactly.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn count(value: &JsValue) -> Result<u64, String> {
    /// `Number.MAX_SAFE_INTEGER`.
    const MAX: f64 = 9_007_199_254_740_991.0;

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole number from 0 to MAX, see the filter"
    )]
    value
        .as_f64()
        .filter(|number| (0.0..=MAX).contains(number) && number.fract() == 0.0)
        .map(|number| number as u64)
        .ok_or_else(|| format!("expected a whole number from 0, got {}", describe(value)))
}
