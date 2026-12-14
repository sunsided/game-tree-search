// The games, models and functions that `examples/golden` names, since JSON cannot hold them.
// Every one does the same as its Rust counterpart, operation by operation, so that the
// results are equal.

/** Mixes the bits of a whole number below 2 ** 32. */
export function mix(value) {
  let z = (value + 0x9e3779b9) >>> 0;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
  return (z ^ (z >>> 16)) >>> 0;
}

/** Random bits of a position for the purpose `salt`. */
const hash = ([id, ply], salt) => mix((id ^ (ply << 16) ^ (salt << 24)) >>> 0);

/** A game whose tree comes from hashes. A class, so that the methods need their `this`. */
export class Tree {
  constructor({ wild = false, reversed = false, content = false } = {}) {
    Object.assign(this, { wild, reversed, content });
  }

  sideToMove(position) {
    return hash(position, 1) % 2 === 0 ? "max" : "min";
  }

  moves(position) {
    return position[1] < 12 ? Array.from({ length: hash(position, 2) % 5 }, (_, index) => index) : [];
  }

  play(position, move) {
    return [hash(position, 3 + move) % 50, position[1] + 1];
  }

  evaluate(position) {
    return (hash(position, 10) % 401) / 4 - 50;
  }

  orderMoves(_position, moves) {
    if (this.reversed) {
      moves.reverse();
    }
  }

  noisyMoves(position) {
    return this.wild ? this.moves(position).filter((move) => move % 2 === 1) : [];
  }

  satisfices(side, score) {
    return this.content && side === "max" && score >= 30;
  }

  reward(score) {
    return (score + 50) / 100;
  }

  outcomes(position) {
    return this.wild && hash(position, 11) % 3 === 0
      ? this.moves(position).map((move) => [move, move + 1])
      : [];
  }

  key([id, ply]) {
    return ply * 1000 + id;
  }

  make(position, move) {
    const undo = [...position];
    [position[0], position[1]] = this.play(position, move);
    return undo;
  }

  unmake(position, _move, undo) {
    [position[0], position[1]] = undo;
  }
}

const weights = (state, count) =>
  Array.from({ length: count }, (_, index) => (mix((state ^ index) >>> 0) % 5) + 1);
const value = (state) => (mix((state ^ 0x63) >>> 0) % 129) / 32 - 2;
const predict = (state) => ({
  priors: weights(state, 4),
  value: value(state),
  toPlay: mix((state ^ 0x62) >>> 0) % 2 === 0 ? "max" : "min",
});
const next = (state, index) => mix((state ^ (index << 8)) >>> 0);
const reach = (from, index) => {
  const state = next(from, index);
  return { state, reward: value((state ^ 0x61) >>> 0), discount: 0.875, ...predict(state) };
};
const represent = (state) => ({ state, ...predict(state) });

const model = { actions: 4, represent, dynamics: reach };

const judge = {
  evaluate: ([id]) => id / 50,
  // Networks return typed arrays.
  priors: (_position, moves) => Float32Array.from(moves, (move) => move + 1),
};

/** @type {Record<string, any>} */
export const named = {
  tree: new Tree(),
  wild: new Tree({ wild: true, reversed: true }),
  content: new Tree({ reversed: true, content: true }),
  untilFive: ({ depth }) => depth < 5,
  aspiration: ({ score }, attempt) => ({
    alpha: score - 2 ** attempt,
    beta: attempt < 3 ? score + 2 ** attempt : undefined,
  }),
  judge,
  judgeBatch: (leaves) => ({
    values: leaves.map(({ position }) => judge.evaluate(position)),
    priors: leaves.map(({ position, moves }) => judge.priors(position, moves)),
  }),
  greedy: {
    unvisitedFirst: false,
    score(side, parent, child) {
      const mean = child.visits === 0 ? 0.5 : child.value / child.visits;
      const own = child.visits === 0 || side === "max" ? mean : 1 - mean;
      return own + (child.prior * parent.visits) / (child.visits + 1) ** 2;
    },
  },
  model,
  batchedModel: {
    ...model,
    dynamicsBatch: (steps) => steps.map(([state, action]) => reach(state, action)),
  },
  chanceModel: {
    actions: 4,
    outcomes: 3,
    represent,
    afterstate(state, action) {
      const afterstate = next(state, action);
      return { afterstate, probabilities: weights(afterstate, 3), value: value(afterstate) };
    },
    chance: reach,
  },
};
