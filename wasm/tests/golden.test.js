// The package must return exactly what the Rust crate returns natively.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as gts from "@sunsided/game-tree-search";
import { named } from "./games.js";

/** Puts the objects in the places where the cases name one. */
function revive(_key, value) {
  if (value?.$name) {
    assert.ok(value.$name in named, value.$name);
    return named[value.$name];
  }
  return value?.$random === undefined ? value : new gts.SplitMix64(value.$random);
}
const cases = JSON.parse(readFileSync(new URL("../target/golden.json", import.meta.url)), revive);

/** The JSON form, where a `bigint` is a string. */
const plain = (value) =>
  JSON.parse(JSON.stringify(value ?? null, (_, v) => (typeof v === "bigint" ? `${v}` : v)));

for (const [index, { name, arguments: args, expected, calls }] of cases.entries()) {
  test(`${index}: ${name}`, () => {
    if (!calls) {
      assert.deepEqual(plain(gts[name](...args)), expected);
      return;
    }

    const object = new gts[name](...args);
    for (const [step, [method, methodArgs, result]] of calls.entries()) {
      const actual = object[method](...methodArgs);
      assert.deepEqual(plain(actual), result, `call ${step}: ${method}`);
    }
    object.free();
  });
}
