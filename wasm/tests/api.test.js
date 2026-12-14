// What the golden cases cannot show: positions and moves of any kind, errors, and the borders
// of every argument that the Rust crate asserts on.
import assert from "node:assert/strict";
import { test } from "node:test";
import * as gts from "@sunsided/game-tree-search";
import { named, Tree } from "./games.js";

/** Nim: take one or two stones. Who cannot move has lost. Moves are objects. */
const nim = {
  sideToMove: ({ side }) => side,
  moves: ({ stones }) => [1, 2].filter((take) => take <= stones).map((take) => ({ take })),
  play: ({ stones, side }, { take }) => ({
    stones: stones - take,
    side: side === "max" ? "min" : "max",
  }),
  evaluate: ({ stones, side }) => (stones > 0 ? 0 : side === "max" ? -1 : 1),
  reward: (score) => (score + 1) / 2,
  key: ({ stones, side }) => `${side}${stones}`,
  outcomes: () => [],
  make(position, move) {
    const undo = { ...position };
    Object.assign(position, this.play(position, move));
    return undo;
  },
  unmake: (position, _move, undo) => void Object.assign(position, undo),
};
const seven = { stones: 7, side: "max" };

/** A game without end and with one move each. */
const endless = {
  sideToMove: (n) => (n % 2 === 0 ? "max" : "min"),
  moves: () => ["on"],
  play: (n) => n + 1,
  evaluate: (n) => n % 7,
  outcomes: () => [],
  reward: () => 0.5,
  key: (n) => n,
  make: () => 0,
  unmake: () => {},
};

const functions = ["minimax", "negamax", "alphaBeta", "pvs", "mtdf", "expectimax", "deepen"];
const algorithms = ["alphaBeta", "pvs", "mtdf"];
const mine = new RangeError("mine");
const fail = () => {
  throw mine;
};
const isMine = (error) => error === mine;

test("moves are the values of the caller", () => {
  const moves = [{ take: 1 }, { take: 2 }];
  const game = { ...nim, moves: ({ stones }) => moves.filter(({ take }) => take <= stones) };
  for (const name of functions) {
    const { best, score, pv, rootMoves } = gts[name](game, seven, 10);
    assert.equal(best, moves[0], name);
    assert.equal(score, 1);
    assert.equal(pv[0].move, moves[0]);
    assert.equal(rootMoves.length >= 1, true);
  }
  assert.equal(new gts.Mcts(game).search(seven, { maxSimulations: 500 }).best, moves[0]);
});

test("a finished game has no best move", () => {
  const over = { stones: 0, side: "max" };
  for (const name of functions) {
    const result = gts[name](nim, over, 5);
    assert.equal("best" in result, false, name);
    assert.equal(result.score, -1);
  }
  const mcts = new gts.Mcts(nim);
  const result = mcts.search(over, { maxSimulations: 5 });
  assert.equal("best" in result, false);
  assert.equal(result.value, 0);
  assert.equal(mcts.sample(1, new gts.SplitMix64(0)), undefined);
});

test("infinite scores and any position", () => {
  const game = { ...nim, evaluate: (position) => nim.evaluate(position) * Infinity || 0 };
  assert.equal(gts.alphaBeta(game, seven, 10).score, Infinity);

  const map = { ...endless, play: (n) => new Map([["n", n]]), evaluate: () => -0 };
  const { score } = gts.minimax(map, new Map(), 3);
  assert.ok(Object.is(score, 0));
});

test("a sorted copy works as well as sorting in place", () => {
  const seen = [];
  const game = (orderMoves) => ({ ...nim, orderMoves });
  const byTake = (a, b) => b.take - a.take;
  for (const order of [(_, moves) => moves.sort(byTake), (_, moves) => [...moves].sort(byTake), (_, moves) => void moves.sort(byTake)]) {
    seen.push(gts.alphaBeta(game(order), seven, 10).rootMoves);
  }
  assert.deepEqual(seen[0][0].move, { take: 2 });
  assert.deepEqual(seen[0], seen[1]);
  assert.deepEqual(seen[0], seen[2]);
  assert.throws(() => gts.alphaBeta(game(() => []), seven, 3), /orderMoves .* expected 2 moves, got 0/);
});

test("an error in any function of a game arrives unchanged", () => {
  for (const method of ["sideToMove", "moves", "play", "evaluate", "orderMoves", "noisyMoves", "satisfices"]) {
    const game = { ...nim, [method]: fail };
    for (const name of ["alphaBeta", "pvs", "mtdf", "deepen"]) {
      assert.throws(() => gts[name](game, seven, 4), isMine, `${name} ${method}`);
    }
  }
  for (const name of functions) {
    for (const method of ["sideToMove", "moves", "play", "evaluate"]) {
      assert.throws(() => gts[name]({ ...nim, [method]: fail }, seven, 4), isMine, `${name} ${method}`);
    }
  }
  assert.throws(() => gts.expectimax({ ...nim, outcomes: fail }, seven, 4), isMine);
  assert.throws(() => gts.deepen(nim, seven, 9, { proceed: fail }), isMine);
  assert.throws(() => gts.deepen(nim, seven, 9, { window: fail }), isMine);
});

test("a search ends soon after an error", () => {
  // Without an end of the calls, this would take 2 ** 60 positions.
  let calls = 0;
  const game = {
    ...endless,
    moves: () => [0, 1],
    evaluate: () => 0,
    play: (n) => (++calls === 100 ? fail() : n + 1),
  };
  for (const name of functions) {
    calls = 0;
    assert.throws(() => gts[name](game, 0, 60), isMine, name);
    assert.equal(calls, 100, name);
  }
});

test("an object stays broken after an error", () => {
  let broken = false;
  const game = { ...nim, evaluate: (position) => (broken ? fail() : nim.evaluate(position)) };
  const searcher = new gts.Searcher(game, { table: { capacity: 8 } });
  const mcts = new gts.Mcts(game);
  assert.equal(searcher.search(seven, 10).score, 1);
  mcts.search(seven, { maxSimulations: 5 });
  broken = true;
  // The table would answer without the game.
  searcher.clearTable();
  assert.throws(() => searcher.search({ stones: 9, side: "min" }, 10), isMine);
  assert.throws(() => mcts.search(seven, { maxSimulations: 5 }), isMine);
  broken = false;
  assert.throws(() => searcher.search(seven, 10), isMine);
  assert.throws(() => searcher.deepen(seven, 10), isMine);
  assert.throws(() => mcts.search(seven, { maxSimulations: 5 }), isMine);
  assert.throws(() => mcts.advance([]), isMine);
  assert.throws(() => mcts.sample(1, new gts.SplitMix64(0)), /needs the result/);
});

test("a search in place restores the position", () => {
  const position = { ...seven };
  for (const algorithm of algorithms) {
    const searcher = new gts.Searcher(nim, { algorithm });
    assert.deepEqual(searcher.searchInPlace(position, 10), searcher.search(seven, 10));
    assert.deepEqual(searcher.deepenInPlace(position, 10), searcher.deepen(seven, 10));
    assert.deepEqual(position, seven);

    for (const method of ["make", "evaluate", "moves"]) {
      let calls = 0;
      const game = { ...nim, [method]: (...args) => (++calls === 6 ? fail() : nim[method](...args)) };
      const failing = new gts.Searcher(game, { algorithm });
      assert.throws(() => failing.searchInPlace(position, 10), isMine);
      assert.deepEqual(position, seven, method);
    }
  }
  const { make, ...fixed } = nim;
  assert.throws(() => new gts.Searcher(fixed).searchInPlace(position, 3), /needs `make` and `unmake`/);
  assert.throws(() => new gts.Searcher(fixed).deepenInPlace(position, 3), /needs `make` and `unmake`/);
});

test("a function cannot use the object that calls it", () => {
  let inner;
  const game = { ...nim, evaluate: () => inner().score };
  const searcher = new gts.Searcher(game);
  inner = () => searcher.search(seven, 1);
  assert.throws(() => searcher.search(seven, 2), /recursive use/);

  // Another search is fine.
  inner = () => gts.minimax(nim, seven, 10);
  assert.equal(gts.minimax(game, seven, 1).score, 1);
});

test("the deepest searches fit on the stack", () => {
  for (const name of functions) {
    assert.equal(gts[name](endless, 0, 250).depth, 250, name);
  }
  for (const algorithm of algorithms) {
    const searcher = new gts.Searcher(endless, { algorithm, table: { capacity: 4096 } });
    assert.equal(searcher.search(0, 250).depth, 250);
    assert.equal(searcher.searchInPlace(0, 250).depth, 250);
  }
  // Noisy moves come on top of the depth, up to the same number of plies.
  // With one side that gains with every move, no search can stop early.
  const climb = { ...endless, sideToMove: () => "max", evaluate: (n) => n };
  const noisy = { ...climb, noisyMoves: (n) => (n < 250 ? ["on"] : []) };
  const restless = { ...climb, noisyMoves: () => ["on"] };
  for (const name of functions) {
    assert.equal(gts[name](noisy, 0, 3).stats.maxPly, 250, name);
    assert.throws(() => gts[name](restless, 0, 3), /noisyMoves still has moves 250 plies/, name);
  }
});

test("a game without end throws in place and with chance", () => {
  const climb = {
    ...endless,
    sideToMove: () => "max",
    play: ({ n }) => ({ n: n + 1 }),
    evaluate: ({ n }) => n,
    noisyMoves: () => ["on"],
    key: ({ n }) => n,
    make: (position) => void position.n++,
    unmake: (position) => void position.n--,
  };
  for (const algorithm of algorithms) {
    for (const table of [undefined, { capacity: 64 }, { type: "map", capacity: 64 }]) {
      for (const method of ["searchInPlace", "deepenInPlace"]) {
        const position = { n: 0 };
        const searcher = new gts.Searcher(climb, { algorithm, table });
        assert.throws(() => searcher[method](position, 3), /noisyMoves still has moves 250 plies/);
        assert.deepEqual(position, { n: 0 });
      }
    }
  }

  // Chance positions use up the depth as moves do.
  const chance = { ...climb, outcomes: () => [["on", 1]] };
  assert.equal(gts.expectimax(chance, { n: 0 }, 250).stats.maxPly, 250);
  const mixed = { ...climb, outcomes: ({ n }) => (n % 2 ? [["on", 1]] : []) };
  assert.throws(() => gts.expectimax(mixed, { n: 0 }, 250), /noisyMoves still has moves/);
});

test("extreme weights", () => {
  const limits = { maxSimulations: 50 };
  const model = (priors) => ({
    actions: 2,
    represent: () => ({ value: 0, priors }),
    dynamics: () => ({ value: 0, priors }),
  });
  const chance = (probabilities) => ({
    ...model(),
    outcomes: 2,
    afterstate: () => ({ value: 0, probabilities }),
    chance: () => ({ value: 0 }),
  });
  const mcts = (list) =>
    new gts.Mcts(nim, {
      rootNoise: {},
      selection: { type: "puct" },
      evaluator: { evaluate: () => 0.5, priors: (_, moves) => list.slice(0, moves.length) },
    });
  for (const list of [[0, 0], [1e-320, 0], [1e100, 1e100]]) {
    assert.ok(mcts(list).search(seven, limits).best);
    assert.ok(mcts(list).searchGumbel(seven, { simulations: 50 }).best);
    assert.ok(new gts.ModelMcts(model(list)).search(0, limits).best >= 0);
    assert.ok(new gts.ModelMcts(model(list)).searchGumbel(0, { simulations: 50 }).best >= 0);
    assert.ok(new gts.AfterstateMcts(chance(list)).search(0, limits).best >= 0);
  }
  for (const list of [[Infinity, 1], [1e308, 1e308]]) {
    const message = /expected a number from 0.0 to 1e100/;
    assert.throws(() => mcts(list).search(seven, limits), message);
    assert.throws(() => new gts.ModelMcts(model(list)).search(0, limits), message);
    assert.throws(() => new gts.AfterstateMcts(chance(list)).search(0, limits), message);
  }

  const searched = new gts.Mcts(nim);
  searched.search(seven, limits);
  for (const temperature of [-Infinity, -1, 1e-300, 1e300, Infinity]) {
    assert.ok(searched.sample(temperature, new gts.SplitMix64(1)));
  }
});

test("limits", () => {
  const start = performance.now();
  const wide = { ...endless, moves: () => [0, 1, 2], evaluate: (n) => n };
  const { depth } = gts.deepen(wide, 0, 250, { timeoutMs: 50 });
  new gts.Mcts(endless).search(0, { timeoutMs: 50 });
  const elapsed = performance.now() - start;
  assert.ok(depth >= 1 && depth < 250);
  assert.ok(elapsed >= 95 && elapsed < 2000, `${elapsed} ms`);

  assert.equal(gts.deepen(wide, 0, 250, { maxNodes: 0 }).depth, 1);
  const mcts = new gts.Mcts(nim);
  assert.equal(mcts.search(seven, { maxSimulations: 0 }).stats.simulations, 0);
  assert.throws(() => mcts.search(seven, {}), /set maxSimulations, maxNodes or timeoutMs/);
  assert.throws(() => mcts.search(seven), /set maxSimulations, maxNodes or timeoutMs/);
});

test("keys of every kind", () => {
  const plain = new gts.Searcher(nim).search({ stones: 15, side: "max" }, 20);
  const bySide = ({ stones, side }) => stones * 2 + (side === "max" ? 1 : 0);
  for (const key of [nim.key, bySide, (p) => BigInt(bySide(p)) << 80n]) {
    const searcher = new gts.Searcher({ ...nim, key }, { table: { type: "map", capacity: 100 } });
    const result = searcher.search({ stones: 15, side: "max" }, 20);
    assert.equal(result.score, plain.score);
    assert.ok(result.stats.tableHits > 0);
    assert.ok(result.stats.nodes < plain.stats.nodes);
  }
  const { key, ...keyless } = nim;
  const table = { capacity: 8 };
  assert.throws(() => new gts.Searcher(keyless, { table }), /missing field `key`/);
  const wrong = new gts.Searcher({ ...nim, key: (p) => p }, { table });
  assert.throws(() => wrong.search(seven, 3), /key .* expected a string, a number or a bigint/);
});

test("a window that misses the score does not change it", () => {
  const { score } = gts.deepen(named.tree, [1, 0], 6);
  const window = (_, attempt) => (attempt < 2 ? { alpha: 900, beta: 901 } : {});
  const result = gts.deepen(named.tree, [1, 0], 6, { window });
  assert.equal(result.score, score);
  assert.ok(result.stats.widenings > 0);
  assert.equal(gts.deepen(named.tree, [1, 0], 6, { window: () => undefined }).score, score);
  for (const [edges, message] of [
    [{ alpha: 1, beta: 1 }, /alpha must be below beta/],
    [{ alpha: NaN }, /alpha: expected a number/],
    [{ low: 1 }, /unknown field `low`/],
    [3, /must be an object/],
  ]) {
    assert.throws(() => gts.deepen(named.tree, [1, 0], 6, { window: () => edges }), message);
  }
});

test("random numbers from a function", () => {
  const numbers = new gts.SplitMix64(1);
  const random = () => numbers.below(2 ** 32 - 1) / 2 ** 32;
  const { best, root } = new gts.Mcts(nim, { random }).search(seven, { maxSimulations: 2000 });
  assert.deepEqual(best, { take: 1 });
  assert.equal(root.reduce((sum, { visits }) => sum + visits, 0), 2000);

  for (const wrong of [() => 1, () => -0.1, () => NaN, () => "0"]) {
    const mcts = new gts.Mcts(nim, { random: wrong });
    assert.throws(() => mcts.search(seven, { maxSimulations: 5 }), /random returned a wrong value/);
  }
  assert.throws(() => new gts.Mcts(nim, { random, seed: 1 }), /not both/);
});

test("seeds", () => {
  const big = new gts.SplitMix64(2n ** 64n - 1n);
  assert.equal(typeof big.nextU64(), "bigint");
  assert.equal(new gts.SplitMix64(42n).nextU64(), new gts.SplitMix64(42).nextU64());
  for (const seed of [-1, 1.5, 2 ** 53, "1", undefined, -1n, 2n ** 64n]) {
    assert.throws(() => new gts.SplitMix64(seed), /invalid seed/, String(seed));
  }
  for (const limit of [0, -1, 1.5, 2 ** 32]) {
    assert.throws(() => big.below(limit), /invalid limit/);
  }
  for (const temperature of [NaN, undefined, "1"]) {
    const mcts = new gts.Mcts(nim);
    mcts.search(seven, { maxSimulations: 5 });
    assert.throws(() => mcts.sample(temperature, big), /invalid temperature/);
  }
});

test("errors in the functions of a Monte Carlo search", () => {
  const limits = { maxSimulations: 50 };
  for (const method of ["sideToMove", "moves", "play", "evaluate", "reward"]) {
    const game = { ...nim, [method]: fail };
    assert.throws(() => new gts.Mcts(game).search(seven, limits), isMine, method);
    assert.throws(() => new gts.Mcts(game).searchGumbel(seven, { simulations: 50 }), isMine, method);
  }
  const good = { evaluate: () => 0.5, priors: (_, moves) => moves.map(() => 1) };
  for (const [evaluator, message] of [
    [{ ...good, evaluate: fail }, isMine],
    [{ ...good, priors: fail }, isMine],
    [{ ...good, evaluate: () => 1.5 }, /from 0.0 to 1.0, got 1.5/],
    [{ ...good, evaluate: () => {} }, /got undefined/],
    [{ ...good, evaluate: async () => 0.5 }, /got object/],
    [{ ...good, priors: () => [1] }, /expected 2 numbers, got 1/],
    [{ ...good, priors: () => [1, -1] }, /got -1/],
    [{ ...good, priors: () => [1, NaN] }, /got NaN/],
    [{ ...good, priors: () => 1 }, /expected an array/],
  ]) {
    assert.throws(() => new gts.Mcts(nim, { evaluator }).search(seven, limits), message);
  }
  for (const score of [fail, () => NaN, () => undefined]) {
    const mcts = new gts.Mcts(nim, { selection: { score } });
    assert.throws(() => mcts.search(seven, limits), score === fail ? isMine : /score returned/);
  }
  assert.throws(
    () => new gts.Mcts({ ...nim, reward: () => 2 }).search(seven, limits),
    /reward returned a wrong value/,
  );
});

test("batches", () => {
  const sizes = [];
  const evaluateBatch = (leaves) => {
    sizes.push(leaves.length);
    return { values: new Float64Array(leaves.length).fill(0.5) };
  };
  const options = { maxSimulations: 100, batch: 4, evaluateBatch };
  const result = new gts.Mcts(named.tree).searchBatched([1, 0], options);
  assert.equal(result.stats.simulations, 100);
  assert.ok(Math.max(...sizes) > 1 && Math.max(...sizes) <= 4, sizes.join());

  for (const [evaluate, message] of [
    [fail, isMine],
    [() => undefined, /expected an object/],
    [() => ({ values: [] }), /values: expected 1 numbers, got 0/],
    [() => ({ values: [2] }), /values: expected numbers from 0 to 1/],
    [() => ({ values: [1], priors: [] }), /priors: expected 1 lists, got 0/],
    [() => ({ values: [1], priors: [[1]] }), /priors: expected 2 numbers, got 1/],
  ]) {
    const mcts = new gts.Mcts(nim);
    const wrong = { ...options, evaluateBatch: evaluate };
    assert.throws(() => mcts.searchBatched(seven, wrong), message);
  }

  let steps = 0;
  const dynamicsBatch = (list) => {
    steps = Math.max(steps, list.length);
    return named.batchedModel.dynamicsBatch(list);
  };
  const model = { ...named.model, dynamicsBatch };
  new gts.ModelMcts(model).searchBatched(5, { maxSimulations: 50, batch: 4 });
  assert.ok(steps > 1 && steps <= 4, String(steps));
  const short = new gts.ModelMcts({ ...model, dynamicsBatch: () => [] });
  assert.throws(() => short.searchBatched(5, { maxSimulations: 5, batch: 2 }), /expected 1 answers, got 0|expected 2 answers, got 0/);
});

test("the tree can be kept", () => {
  const mcts = new gts.Mcts(nim);
  mcts.search(seven, { maxSimulations: 1000 });
  assert.equal(mcts.advance([{ take: 1 }, { take: 2 }]), true);
  const { root } = mcts.search({ stones: 4, side: "max" }, { maxSimulations: 100 });
  assert.ok(root.reduce((sum, { visits }) => sum + visits, 0) > 100);
  assert.equal(mcts.advance([{ take: 3 }]), false);
  assert.throws(() => mcts.advance({ take: 1 }), /invalid moves: expected an array/);
});

test("models with few answers", () => {
  const model = { actions: 2, represent: () => ({ value: 0 }), dynamics: (_, action) => ({ value: 0, reward: action }) };
  const { best, root } = new gts.ModelMcts(model).search(null, { maxSimulations: 50 });
  assert.equal(best, 1);
  assert.equal(root[1].mean > root[0].mean, true);
  const none = new gts.ModelMcts(model).search(null, { maxSimulations: 50, legal: [] });
  assert.equal("best" in none, false);
});

test("errors in the functions of a model", () => {
  const limits = { maxSimulations: 20 };
  const { model, chanceModel } = named;
  const answer = model.represent(5);
  const run = (changes) => {
    const broken = { ...model, ...changes };
    new gts.ModelMcts(broken).search(5, limits);
  };
  assert.throws(() => run({ represent: fail }), isMine);
  assert.throws(() => run({ dynamics: fail }), isMine);
  for (const [changes, message] of [
    [{ value: NaN }, /value: expected a number/],
    [{ value: undefined }, /value: expected a number/],
    [{ value: 1e200 }, /value: expected a number/],
    [{ priors: [1, 2] }, /priors: expected 4 numbers, got 2/],
    [{ toPlay: "both" }, /toPlay: expected "max" or "min", got "both"/],
    [{ reward: Infinity }, /reward: expected a number/],
    [{ discount: 2 }, /discount: expected a number from -1.0 to 1.0, got 2/],
  ]) {
    assert.throws(() => run({ dynamics: () => ({ ...answer, ...changes }) }), message);
  }

  // A Gumbel search cannot stop early, so its limits must keep the rest short.
  let calls = 0;
  const wide = {
    actions: 1000,
    represent: () => ({ value: 0 }),
    dynamics: () => (++calls === 3 ? fail() : { value: 0 }),
  };
  const start = performance.now();
  assert.throws(() => new gts.ModelMcts(wide).searchGumbel(0, { simulations: 100000 }), isMine);
  assert.equal(calls, 3);
  assert.ok(performance.now() - start < 30000, "ends soon");
  const early = { ...wide, represent: fail };
  assert.throws(() => new gts.ModelMcts(early).searchGumbel(0, { simulations: 50 }), isMine);

  for (const method of ["represent", "afterstate", "chance"]) {
    const broken = new gts.AfterstateMcts({ ...chanceModel, [method]: fail });
    assert.throws(() => broken.search(5, limits), isMine, method);
    const empty = new gts.AfterstateMcts({ ...chanceModel, [method]: () => null });
    assert.throws(() => empty.search(5, limits), /expected an object, got null/, method);
  }
});

/** Calls that must throw, with a part of the message. */
const wrongArguments = [
  [() => gts.minimax(), /game must be an object, got undefined/],
  [() => gts.minimax([], 0, 1), /game must be an object/],
  [() => gts.minimax({}, 0, 1), /missing field `sideToMove`/],
  [() => gts.minimax({ ...nim, moves: 3 }, seven, 1), /moves must be a function/],
  [() => gts.minimax({ ...nim, moves: () => 3 }, seven, 1), /moves .* expected an array, got 3/],
  [() => gts.minimax({ ...nim, moves: () => [undefined] }, seven, 1), /must not be undefined/],
  [() => gts.minimax({ ...nim, evaluate: () => NaN }, seven, 1), /evaluate .* got NaN/],
  [() => gts.minimax({ ...nim, sideToMove: () => "white" }, seven, 1), /"max" or "min", got "white"/],
  [() => gts.alphaBeta({ ...nim, satisfices: () => 1 }, seven, 3), /expected a boolean, got 1/],
  [() => gts.minimax(nim, seven), /invalid depth/],
  [() => gts.minimax(nim, seven, -1), /invalid depth/],
  [() => gts.minimax(nim, seven, 1.5), /invalid depth/],
  [() => gts.minimax(nim, seven, 251), /from 0 to 250, got 251/],
  [() => gts.deepen(nim, seven, Infinity), /invalid maxDepth/],
  [() => gts.deepen(nim, seven, 5, { maxDepth: 3 }), /unknown field `maxDepth`/],
  [() => gts.deepen(nim, seven, 5, { maxNodes: -1 }), /maxNodes: expected a whole number/],
  [() => gts.deepen(nim, seven, 5, { timeoutMs: NaN }), /timeoutMs: expected a number/],
  [() => gts.deepen(nim, seven, 5, { proceed: () => {} }), /proceed .* expected a boolean/],
  [() => gts.expectimax({ ...nim, outcomes: undefined }, seven, 1), /missing field `outcomes`/],
  [() => gts.expectimax({ ...nim, outcomes: () => [[1, 0]] }, seven, 1), /outcomes returned/],
  [() => gts.expectimax({ ...nim, outcomes: () => [1] }, seven, 1), /expected an array, got 1/],
  [() => new gts.Searcher(nim, { algorithm: "best" }), /unknown algorithm `best`/],
  [() => new gts.Searcher(nim, { table: {} }), /missing field `capacity`/],
  [() => new gts.Searcher(nim, { table: { capacity: 0 } }), /from 1 to 16777216, got 0/],
  [() => new gts.Searcher(nim, { table: { capacity: 2 ** 25 } }), /from 1 to 16777216/],
  [() => new gts.Searcher(nim, { table: { capacity: 1, type: "big" } }), /unknown type `big`/],
  [() => new gts.Mcts(endless.play), /game: missing field|must be an object/],
  [() => new gts.Mcts({ ...nim, reward: undefined }), /missing field `reward`/],
  [() => new gts.Mcts(nim, { sed: 1 }), /unknown field `sed`/],
  [() => new gts.Mcts(nim, { seed: -1 }), /seed: expected a whole number/],
  [() => new gts.Mcts(nim, { selection: {} }), /missing field `score`/],
  [() => new gts.Mcts(nim, { selection: { type: "best" } }), /unknown type `best`/],
  [() => new gts.Mcts(nim, { selection: { type: "uct", cPuct: 1 } }), /unknown field `cPuct`/],
  [() => new gts.Mcts(nim, { selection: { type: "uct", exploration: -1 } }), /exploration/],
  [() => new gts.Mcts(nim, { selection: { type: "muZeroPuct", cBase: 0 } }), /cBase/],
  [() => new gts.Mcts(nim, { evaluator: {} }), /missing field `evaluate`/],
  [() => new gts.Mcts(nim, { evaluator: { type: "network" } }), /unknown type `network`/],
  [() => new gts.Mcts(nim, { evaluator: { type: "static", maxPlies: 1 } }), /unknown field/],
  [() => new gts.Mcts(nim, { rootNoise: { alpha: 0 } }), /alpha/],
  [() => new gts.Mcts(nim, { rootNoise: { alpha: Infinity } }), /alpha/],
  [() => new gts.Mcts(nim, { rootNoise: { fraction: 1.1 } }), /fraction/],
  [() => new gts.Mcts(nim).searchBatched(seven, { maxSimulations: 1, batch: 1 }), /evaluateBatch/],
  [() => new gts.Mcts(nim).searchBatched(seven, { maxSimulations: 1, batch: 0 }), /batch/],
  [() => new gts.Mcts(nim).searchGumbel(seven, {}), /missing field `simulations`/],
  [() => new gts.Mcts(nim).searchGumbel(seven, { simulations: 1e6 }), /from 0 to 100000/],
  [() => new gts.ModelMcts({ ...named.model, actions: 5000 }).searchGumbel(5, { simulations: 50000 }), /simulations times legal actions/],
  [() => new gts.Mcts(nim).searchGumbel(seven, { simulations: 1, considered: 0 }), /considered/],
  [() => new gts.Mcts(nim).searchGumbel(seven, { simulations: 1, scale: -1 }), /scale/],
  [() => new gts.Mcts(nim).searchGumbel(seven, { simulations: 1, visitOffset: NaN }), /visitOffset/],
  [() => new gts.Mcts(nim).searchGumbel(seven, { simulations: 1, valueScale: 1e300 }), /valueScale/],
  [() => new gts.ModelMcts({ ...named.model, actions: 0 }), /actions/],
  [() => new gts.ModelMcts({ ...named.model, actions: 65537 }), /actions/],
  [() => new gts.ModelMcts(named.model, { valueBounds: [1, 1] }), /low below high/],
  [() => new gts.ModelMcts(named.model, { valueBounds: [0, Infinity] }), /valueBounds/],
  [() => new gts.ModelMcts(named.model, { valueBounds: [0, 1, 2] }), /low below high/],
  [() => new gts.ModelMcts(named.model).search(5, { maxSimulations: 1, legal: [4] }), /from 0 to 3, got 4/],
  [() => new gts.ModelMcts(named.model).search(5, { maxSimulations: 1, legal: [1, 1] }), /twice/],
  [() => new gts.ModelMcts(named.model).search(5, { legal: [1] }), /set maxSimulations/],
  [() => new gts.AfterstateMcts(named.model), /missing field `outcomes`/],
  [() => new gts.AfterstateMcts({ ...named.chanceModel, outcomes: 0 }), /outcomes/],
];

test("wrong arguments", () => {
  for (const [call, message] of wrongArguments) {
    assert.throws(
      call,
      (error) => {
        assert.ok(error instanceof Error, String(call));
        assert.match(error.message, message, String(call));
        assert.doesNotMatch(error.message, /bug in|unreachable/, String(call));
        return true;
      },
      String(call),
    );
  }
});

test("the module still works after all that", () => {
  assert.equal(gts.alphaBeta(new Tree(), [1, 0], 6).score, gts.minimax(new Tree(), [1, 0], 6).score);
});
