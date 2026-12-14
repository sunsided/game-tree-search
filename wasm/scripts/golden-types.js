// Writes target/golden.ts from target/golden.json: every case as a typed call and a typed
// result, so that `tsc` fails when index.d.ts does not describe what the package takes and
// returns.
import { readFileSync, writeFileSync } from "node:fs";

const target = new URL("../target/", import.meta.url);
const cases = JSON.parse(readFileSync(new URL("golden.json", target)));

// JSON holds only the names of games and functions, and tests/types.ts checks their types.
const list = (values) =>
  values
    .map((value) =>
      JSON.stringify(value).replaceAll(/\{"\$(?:name|random)":(?:"\w+"|\d+)\}/g, "(null as never)"),
    )
    .join(", ");

/** The call `code` and its result. A `bigint` is a string in JSON. */
const typed = (code, expected, big = false) =>
  expected === null
    ? `${code};`
    : `{ let result = ${code}; result = ${big ? `${expected}n` : JSON.stringify(expected)}; }`;

/** The types of positions and moves, or of the observations and states of a model. */
const generics = {
  Searcher: "<number[], number>",
  Mcts: "<number[], number>",
  ModelMcts: "<number, number>",
  AfterstateMcts: "<number, number, number>",
  SplitMix64: "",
};

const lines = cases.map(({ name, arguments: args, expected, calls }) => {
  if (!calls) {
    return typed(`gts.${name}<number[], number>(${list(args)})`, expected);
  }

  const steps = calls.map(([method, methodArgs, result]) =>
    typed(`object.${method}(${list(methodArgs)})`, result, method === "nextU64"),
  );

  return `{ const object = new gts.${name}${generics[name]}(${list(args)}); ${steps.join(" ")} }`;
});

writeFileSync(
  new URL("golden.ts", target),
  `import * as gts from "@sunsided/game-tree-search";\n${lines.join("\n")}\n`,
);
