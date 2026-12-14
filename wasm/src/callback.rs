//! Calls of JavaScript functions while a search runs.
//!
//! The searches cannot fail in the middle, but a function can throw or return nonsense.
//! [`Failure`] keeps the first such error. The search then ends without more calls, and the
//! binding throws the error.

use std::cell::RefCell;
use std::rc::Rc;

use game_tree_search::Side;
use js_sys::{Array, ArrayBuffer, Function};
use wasm_bindgen::{JsCast, JsValue};

use crate::bridge::error;

/// The first error of the callbacks of one search or object. Clones share it.
///
/// It stays: an object whose search an error cut off has no meaningful state, so every later
/// call reports the same error.
#[derive(Debug, Clone, Default)]
pub struct Failure(Rc<RefCell<Option<JsValue>>>);

impl Failure {
    /// Returns `true` if a callback failed.
    #[must_use]
    pub fn happened(&self) -> bool {
        self.0.borrow().is_some()
    }

    /// The value of `result`, or `None` after it keeps the error.
    pub fn catch<T>(&self, result: Result<T, JsValue>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(error) => {
                self.0.borrow_mut().get_or_insert(error);

                None
            }
        }
    }

    /// Fails if a callback failed.
    ///
    /// # Errors
    ///
    /// Returns the first error of a callback.
    pub fn check(&self) -> Result<(), JsValue> {
        self.0.borrow().clone().map_or(Ok(()), Err)
    }
}

/// A JavaScript function that a search calls, with the object it belongs to.
#[derive(Debug, Clone)]
pub struct Callback {
    /// The name of the function, for the error messages.
    name: &'static str,
    /// The object that the function sees as `this`.
    this: JsValue,
    /// The function.
    function: Function,
    /// Where its errors go.
    failure: Failure,
}

impl Callback {
    /// Wraps `value`, the method `name` of `this`.
    ///
    /// # Errors
    ///
    /// Returns an `Error` if `value` is not a function.
    pub fn new(
        name: &'static str,
        this: &JsValue,
        value: &JsValue,
        failure: &Failure,
    ) -> Result<Self, JsValue> {
        let function = value
            .dyn_ref::<Function>()
            .ok_or_else(|| error(&format!("{name} must be a function")))?;

        Ok(Self {
            name,
            this: this.clone(),
            function: function.clone(),
            failure: failure.clone(),
        })
    }

    /// Calls the function and converts what it returns; `None` if this or an earlier call
    /// failed.
    pub fn call<T>(
        &self,
        arguments: &[&JsValue],
        convert: impl FnOnce(&JsValue) -> Result<T, String>,
    ) -> Option<T> {
        if self.failure.happened() {
            return None;
        }

        self.force(arguments, convert)
    }

    /// Calls the function as [`Callback::call`] does, but also after an earlier call failed.
    pub fn force<T>(
        &self,
        arguments: &[&JsValue],
        convert: impl FnOnce(&JsValue) -> Result<T, String>,
    ) -> Option<T> {
        let returned = match arguments {
            [one] => self.function.call1(&self.this, one),
            [one, two] => self.function.call2(&self.this, one, two),
            more => self.function.apply(&self.this, &more.iter().collect()),
        };
        let value = self.failure.catch(returned)?;
        let converted = convert(&value)
            .map_err(|message| error(&format!("{} returned a wrong value: {message}", self.name)));

        self.failure.catch(converted)
    }
}

/// Reads a number that is not NaN. Negative zero becomes zero.
///
/// # Errors
///
/// Returns a message for anything else, such as the `undefined` of a missing `return`.
pub fn number(value: &JsValue) -> Result<f64, String> {
    value
        .as_f64()
        .filter(|number| !number.is_nan())
        .map(|number| number + 0.0)
        .ok_or_else(|| format!("expected a number, got {}", describe(value)))
}

/// Reads a number from `low` to `high`.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn number_in(value: &JsValue, low: f64, high: f64) -> Result<f64, String> {
    number(value)
        .ok()
        .filter(|number| (low..=high).contains(number))
        .ok_or_else(|| {
            format!(
                "expected a number from {low:?} to {high:?}, got {}",
                describe(value)
            )
        })
}

/// Reads a boolean.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn boolean(value: &JsValue) -> Result<bool, String> {
    value
        .as_bool()
        .ok_or_else(|| format!("expected a boolean, got {}", describe(value)))
}

/// Reads `"max"` or `"min"`.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn side(value: &JsValue) -> Result<Side, String> {
    match value.as_string().as_deref() {
        Some("max") => Ok(Side::Max),
        Some("min") => Ok(Side::Min),
        Some(text) => Err(format!("expected \"max\" or \"min\", got \"{text}\"")),
        None => Err(format!(
            "expected \"max\" or \"min\", got {}",
            describe(value)
        )),
    }
}

/// The JavaScript form of `side`.
#[must_use]
pub fn side_name(side: Side) -> JsValue {
    JsValue::from_str(match side {
        Side::Max => "max",
        Side::Min => "min",
    })
}

/// Reads an array.
///
/// # Errors
///
/// Returns a message for anything else.
pub fn array(value: &JsValue) -> Result<&Array, String> {
    value
        .dyn_ref::<Array>()
        .ok_or_else(|| format!("expected an array, got {}", describe(value)))
}

/// Reads `count` weights, such as priors, from an array or a typed array: finite numbers from
/// 0 to [`MAX_VALUE`].
///
/// # Errors
///
/// Returns a message for anything else.
pub fn weights(value: &JsValue, count: usize) -> Result<Vec<f64>, String> {
    if !Array::is_array(value) && !ArrayBuffer::is_view(value) {
        return Err(format!("expected an array, got {}", describe(value)));
    }

    let numbers = Array::from(value);
    if numbers.length() as usize != count {
        return Err(format!(
            "expected {count} numbers, got {}",
            numbers.length()
        ));
    }

    numbers
        .iter()
        .map(|weight| number_in(&weight, 0.0, MAX_VALUE))
        .collect()
}

/// The largest value, reward or weight. Sums over all simulations of a search stay finite.
pub const MAX_VALUE: f64 = 1e100;

/// A number itself, `null`, or what `typeof` says about `value`, for error messages.
#[must_use]
pub fn describe(value: &JsValue) -> String {
    if value.is_null() {
        return "null".into();
    }

    value.as_f64().map_or_else(
        || value.js_typeof().as_string().unwrap_or_default(),
        |number| number.to_string(),
    )
}
