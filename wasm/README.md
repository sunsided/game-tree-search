# @sunsided/game-tree-search

Computer opponents for board, card and turn-based games in JavaScript: alpha-beta and its
relatives, expectimax and Monte Carlo tree search. All searches of the Rust crate
[`game-tree-search`](https://crates.io/crates/game-tree-search), compiled to WebAssembly, with
TypeScript declarations.

You describe the rules of your game with a few functions, and a search picks the move:

```js
import { alphaBeta } from "@sunsided/game-tree-search";

// Nim: take one or two stones. Who cannot move has lost.
const nim = {
  sideToMove: ({ side }) => side,
  moves: ({ stones }) => [1, 2].filter((take) => take <= stones),
  play: ({ stones, side }, take) => ({
    stones: stones - take,
    side: side === "max" ? "min" : "max",
  }),
  evaluate: ({ stones, side }) => (stones > 0 ? 0 : side === "max" ? -1 : 1),
};

const result = alphaBeta(nim, { stones: 4, side: "max" }, 10);
console.log(result.best); // 1
console.log(result.score); // 1
console.log(result.pv.map(({ move }) => move)); // the expected line of play
```

## Installation

```sh
npm install @sunsided/game-tree-search
```

The same versions are on GitHub Packages. That registry needs a
[token](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-npm-registry)
with the scope `read:packages`, even for public packages, and this in `.npmrc`:

```ini
@sunsided:registry=https://npm.pkg.github.com
```

The package has the version of the crate it was built from.

It works in browsers, Web Workers and Node 20 or newer, and with bundlers such as Vite,
webpack and esbuild without any setup. The module is embedded in the JavaScript: about 160 kB
with gzip.

## Games

A game is an object or an instance of a class with these methods. Positions and moves can be
any values. The searches only pass them back to you.

| Method | Meaning | Needed for |
| --- | --- | --- |
| `sideToMove(position)` | `"max"` or `"min"`. One side may move several times in a row | all |
| `moves(position)` | The legal moves; none if the game is over | all |
| `play(position, move)` | A new position | all |
| `evaluate(position)` | How good the position is for `"max"` | all |
| `orderMoves(position, moves)` | Puts promising moves first | faster alpha-beta |
| `noisyMoves(position)` | Moves to look at past the depth limit, such as captures | quiescence search |
| `satisfices(side, score)` | Whether a score is good enough to stop | faster, less exact alpha-beta |
| `key(position)` | A string, number or `bigint` that identifies the position | `Searcher` with a table |
| `make(position, move)`, `unmake(position, move, undo)` | Change a position in place and back | `searchInPlace`, `deepenInPlace` |
| `outcomes(position)` | `[move, probability]` pairs of a chance position | `expectimax` |
| `reward(score)` | A score as a number from 0 (loss) to 1 (win) | `Mcts` |

Two moves are the same if they are `===`, or objects with the same `JSON.stringify` text.

## Searches

| Export | Algorithm | Use |
| --- | --- | --- |
| `alphaBeta`, `pvs`, `mtdf` | Alpha-beta, principal variation search, MTD(f) | The best move to a fixed depth |
| `minimax`, `negamax` | Every line without shortcuts | A reference for tests |
| `deepen` | Iterative deepening | The best move within a time limit |
| `Searcher` | All of the above with a transposition table | Games where several lines reach the same position |
| `expectimax` | Minimax with chance | Dice and card draws |
| `Mcts` | Monte Carlo tree search | Many moves, or no good evaluation |
| `ModelMcts`, `AfterstateMcts` | Monte Carlo tree search over a learned model | Planning as in MuZero and Stochastic MuZero |

Not sure which one? Use `Searcher` with a table and `deepen` if you can tell a good position from
a bad one, and `Mcts` if you cannot:

```js
import { Mcts, Searcher } from "@sunsided/game-tree-search";

const start = { stones: 11, side: "max" };

const searcher = new Searcher(
  { ...nim, key: ({ stones, side }) => `${side}${stones}` },
  { table: { capacity: 65536 } },
);
searcher.deepen(start, 50, { timeoutMs: 100 }).best; // 2

const mcts = new Mcts({ ...nim, reward: (score) => (score + 1) / 2 }, { seed: 1 });
mcts.search(start, { maxSimulations: 5000 }).best; // 2
```

A result also has the score, the expected line of play and the other moves with their scores. So
a game can explain a move, or pick a weaker one on purpose. `mcts.sample(temperature, random)`
draws a move by its visits.

Objects hold memory of the WebAssembly module. The garbage collector frees it at some time; call
`free()` to do it at once.

## Neural networks

`Mcts` takes values and priors from an `evaluator`, or for several positions in one call from
`evaluateBatch` in `searchBatched`. `ModelMcts` takes a learned model with `represent` and
`dynamics`. `searchGumbel` finds good moves with few simulations.

A search cannot wait for a `Promise`. So the network must answer synchronously; runtimes that
only have an asynchronous `run` do not work.

## Limits

A search blocks its thread until it returns. So:

- Pass `timeoutMs` or `maxNodes` to `deepen`, and these or `maxSimulations` to `Mcts`. Only
  `timeoutMs` makes the result depend on the machine.
- The searches to a fixed depth have no limit but the depth, from 0 to 250.
- On a web page, run long searches in a Web Worker. Functions cannot be sent to a worker, so
  define the game there:

```js
// worker.js
import { deepen } from "@sunsided/game-tree-search";
import { game } from "./game.js";

onmessage = ({ data }) => postMessage(deepen(game, data, 50, { timeoutMs: 500 }).best);
```

```js
// main.js
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
worker.onmessage = ({ data }) => console.log(data);
worker.postMessage(position);
```

Most of the time goes into your functions and the calls to them. Keep `moves`, `play` and
`evaluate` fast, and use `orderMoves` and a table to need fewer calls.

A page with a Content Security Policy must allow `'wasm-unsafe-eval'` in `script-src`.

## Errors

Wrong arguments, also misspelled options, throw an `Error` that names the problem. An error that
one of your functions throws ends the search and arrives unchanged. Afterwards the `Searcher` or
`Mcts` object throws the same error on every call; make a new one.

## Differences to the Rust crate

- The parallel searches `deepen_shared`, `search_parallel` and `search_shared` are missing, since
  they need threads, and so are their tables.
- Scores are always numbers, and tables are always one of the two of the crate.
- The depth is at most 250, also with noisy moves. `searchGumbel` takes at most 100000
  simulations, with a model also at most 100000000 simulations times legal actions. A model has
  at most 65536 actions.
- Values and rewards of a model are from -1e100 to 1e100, and discounts from -1 to 1.
- Priors of a wrong length or with negative numbers throw an `Error`.

## License

MIT OR Apache-2.0
