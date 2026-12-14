// The package must offer everything the Rust crate does. These tests fail when the crate gets
// a public item or method, or the module a function, that is not covered.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import * as gts from "@sunsided/game-tree-search";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

/** The JavaScript export for each public Rust function. */
const functions = {
  alpha_beta: "alphaBeta",
  deepen: "deepen",
  expectimax: "expectimax",
  minimax: "minimax",
  mtdf: "mtdf",
  negamax: "negamax",
  pvs: "pvs",
};

/** Public Rust items without a counterpart in JavaScript, and why. */
const missing = {
  deepen_shared: "WebAssembly has no threads here; Searcher.deepen returns the same score",
  deepen_shared_with: "WebAssembly has no threads here; Searcher.deepen returns the same score",
  Packed: "for PackedTable",
  PackedTable: "a table for threads",
  SharedTable: "a table for threads",
  RandCore: "wraps Rust generators; JavaScript passes a function",
  Unbatched: "evaluateBatch can call an evaluator itself",
  Entry: "a table of the caller would cost more calls than it saves",
  Memory: "chooses a table at compile time",
  Table: "a table of the caller would cost more calls than it saves",
  Expectation: "scores are numbers in JavaScript",
  Score: "scores are numbers in JavaScript",
  TotalF32: "scores are numbers in JavaScript",
  TotalF64: "scores are numbers in JavaScript",
};

/** The TypeScript name for each public Rust type. */
const types = {
  AfterstateMcts: "AfterstateMcts",
  AfterstateModel: "AfterstateModel",
  Algorithm: "SearcherOptions",
  BatchEvaluator: "BatchOptions",
  BatchLeaf: "BatchLeaf",
  Bound: "Bound",
  Budget: "Limits",
  ChancePrediction: "ChancePrediction",
  Deepening: "DeepenOptions",
  Evaluation: "LeafEvaluator",
  Evaluator: "Evaluator",
  Game: "Game",
  Gumbel: "GumbelOptions",
  Hashed: "HashedGame",
  Incremental: "IncrementalGame",
  MapTable: "TableOptions",
  Mcts: "Mcts",
  MctsResult: "MctsResult",
  Model: "Model",
  ModelMcts: "ModelMcts",
  MoveStats: "MoveStats",
  MuZeroPuct: "Selection",
  NoTable: "SearcherOptions",
  NodeStats: "NodeStats",
  Prediction: "Prediction",
  Puct: "Selection",
  Random: "RandomSource",
  Rewarded: "RewardedGame",
  Rollout: "Evaluator",
  RootNoise: "RootNoise",
  ScoredMove: "ScoredMove",
  SearchResult: "SearchResult",
  Searcher: "Searcher",
  Selection: "SelectionRule",
  Side: "Side",
  SlotTable: "TableOptions",
  SplitMix64: "SplitMix64",
  StaticValue: "Evaluator",
  Stats: "Stats",
  Step: "Transition",
  Stochastic: "StochasticGame",
  TableKey: "HashedGame",
  Transpositions: "TableOptions",
  TreeStats: "TreeStats",
  Uct: "Selection",
  Window: "Window",
};

/** For each name of a public Rust method the JavaScript name, or why there is none. */
const methods = {
  admits: { not: "compare the score with the bound" },
  advance: "advance",
  algorithm: { not: "the caller has passed it" },
  best: "best",
  capacity: "capacity",
  clear: "clearTable",
  deepen: "deepen",
  deepen_in_place: "deepenInPlace",
  deepen_in_place_with: "deepenInPlace",
  deepen_with: "deepen",
  get: { not: "scores are numbers" },
  is_empty: { not: "the size of a table" },
  is_valid: { not: "the constructor throws for wrong noise" },
  len: { not: "the size of a table" },
  mean: "mean",
  mean_for: { not: "value / visits, or 1 minus it for min" },
  new: "constructor",
  open_above: { not: "compare the bound with a string" },
  open_below: { not: "compare the bound with a string" },
  policy: "policy",
  sample: "sample",
  search: "search",
  search_batched: "searchBatched",
  search_gumbel: "searchGumbel",
  search_in_place: "searchInPlace",
  search_parallel: { not: "needs threads" },
  search_shared: { not: "needs threads" },
  table: { not: "only clearTable is of use" },
  table_mut: { not: "only clearTable is of use" },
  with_algorithm: "algorithm",
  with_evaluator: "evaluator",
  with_rng: "random",
  with_root_noise: "rootNoise",
  with_selection: "selection",
  with_table: "table",
  with_value_bounds: "valueBounds",
};

/** The names that `src/lib.rs` of the crate exports. */
function rustItems() {
  const uses = [...read("../../src/lib.rs").matchAll(/^pub use [\w:]+::(?:\{([^}]*)\}|(\w+));/gm)];
  const names = uses
    .flatMap(([, list, single]) => (list ?? single).split(",").map((name) => name.trim()))
    .filter(Boolean);
  assert.ok(names.length > 60, "src/lib.rs was read");

  return names;
}

/** The names of the public methods of the crate. */
function rustMethods() {
  const source = new URL("../../src/", import.meta.url);
  const files = readdirSync(source, { recursive: true }).filter((file) => file.endsWith(".rs"));
  const names = files.flatMap((file) =>
    [...readFileSync(new URL(file, source), "utf8").matchAll(/^ +pub (?:const )?fn (\w+)/gm)].map(
      ([, name]) => name,
    ),
  );
  assert.ok(names.length > 50, "the sources were read");

  return [...new Set(names)];
}

const declarations = read("../index.d.ts");

/** The names that `index.d.ts` declares. */
const declared = [
  ...declarations.matchAll(/^export (function|class|type|interface) (\w+)/gm),
].map(([, kind, name]) => ({ kind, name }));

/** Fails unless `known` has exactly the names in `items`. */
function assertSame(items, known) {
  assert.deepEqual(items.filter((item) => !(item in known)), []);
  assert.deepEqual(Object.keys(known).filter((item) => !items.includes(item)), []);
}

test("every public Rust item has a counterpart", () => {
  assertSame(rustItems(), { ...functions, ...missing, ...types });
});

test("every public Rust method has a counterpart", () => {
  assertSame(rustMethods(), methods);
  for (const name of Object.values(methods).filter((method) => !method.not)) {
    assert.match(declarations, new RegExp(`^  (${name}\\??[(:]|.*\\b${name}\\?: )`, "m"), name);
  }
});

test("every counterpart exists", () => {
  for (const name of Object.values(functions)) {
    assert.equal(typeof gts[name], "function", name);
  }

  const names = declared.map(({ name }) => name);
  for (const name of Object.values(types)) {
    assert.ok(names.includes(name), name);
  }
});

test("the declarations match the exports", () => {
  const values = declared.filter(({ kind }) => kind === "function" || kind === "class");
  assert.deepEqual([...new Set(values.map(({ name }) => name))].sort(), Object.keys(gts).sort());
});

test("the methods of every class are declared", () => {
  for (const { name } of declared.filter(({ kind }) => kind === "class")) {
    const start = declarations.indexOf(`export class ${name}<`);
    const from = start < 0 ? declarations.indexOf(`export class ${name} `) : start;
    const body = declarations.slice(from, declarations.indexOf("\n}\n", from));
    for (const method of Object.getOwnPropertyNames(gts[name].prototype)) {
      const internal = ["constructor", "__destroy_into_raw"].includes(method);
      assert.ok(internal || new RegExp(`^  ${method}\\(`, "m").test(body), `${name}.${method}`);
    }
  }
});

test("the package exports every function of the module", () => {
  const glue = read("../pkg/game_tree_search_wasm.js");
  const names = [...glue.matchAll(/^export (?:function|class) (\w+)/gm)].map(([, name]) => name);
  assert.deepEqual(
    names.filter((name) => !["initSync", "start"].includes(name) && !(name in gts)),
    [],
  );
});

test("every export and method has a golden case", () => {
  const cases = JSON.parse(read("../target/golden.json"));
  const names = cases.map(({ name }) => name);
  assert.deepEqual(Object.keys(gts).filter((name) => !names.includes(name)), []);

  const called = new Set(
    cases.flatMap(({ name, calls = [] }) => calls.map(([method]) => `${name}.${method}`)),
  );
  for (const { name } of declared.filter(({ kind }) => kind === "class")) {
    for (const method of Object.getOwnPropertyNames(gts[name].prototype)) {
      const internal = ["constructor", "free", "__destroy_into_raw"].includes(method);
      assert.ok(internal || called.has(`${name}.${method}`), `${name}.${method}`);
    }
  }
});
