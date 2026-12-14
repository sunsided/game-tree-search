// Checked by `tsc`, never run: the declarations accept the intended use and nothing else.
import {
  AfterstateMcts,
  alphaBeta,
  deepen,
  expectimax,
  Mcts,
  minimax,
  ModelMcts,
  Searcher,
  SplitMix64,
  type AfterstateModel,
  type Game,
  type HashedGame,
  type IncrementalGame,
  type Model,
  type RewardedGame,
  type Side,
  type StochasticGame,
} from "@sunsided/game-tree-search";

interface Pile {
  stones: number;
  side: Side;
}
interface Take {
  take: number;
}

/** A game can be a class. */
class Nim implements RewardedGame<Pile, Take>, HashedGame<Pile, Take>, IncrementalGame<Pile, Take, number> {
  sideToMove(position: Pile): Side {
    return position.side;
  }
  moves({ stones }: Pile): Take[] {
    return [{ take: 1 }, { take: 2 }].filter(({ take }) => take <= stones);
  }
  play({ stones, side }: Pile, { take }: Take): Pile {
    return { stones: stones - take, side: side === "max" ? "min" : "max" };
  }
  evaluate({ stones, side }: Pile): number {
    return stones > 0 ? 0 : side === "max" ? -1 : 1;
  }
  reward(score: number): number {
    return (score + 1) / 2;
  }
  key({ stones, side }: Pile): string {
    return side + stones;
  }
  make(position: Pile, { take }: Take): number {
    position.stones -= take;
    return take;
  }
  unmake(position: Pile, _move: Take, undo: number): void {
    position.stones += undo;
  }
}

const nim = new Nim();
const pile: Pile = { stones: 7, side: "max" };
const take: number | undefined = minimax(nim, pile, 10).best?.take;
const line: Take[] = deepen(nim, pile, 10, {
  timeoutMs: 5,
  proceed: ({ score }) => score < 1,
  window: ({ score }, attempt) => ({ alpha: score - attempt - 1 }),
}).pv.map(({ move }) => move);

// The positions and moves of an inline game are inferred.
const count = alphaBeta(
  {
    sideToMove: () => "max",
    moves: (n: number) => (n < 3 ? ["up", "down"] : []),
    play: (n, move) => (move === "up" ? n + 1 : n - 1),
    evaluate: (n) => n,
    orderMoves: (_n, moves) => moves.sort(),
  },
  0,
  3,
);
const word: string | undefined = count.best;

const searcher = new Searcher(nim, { algorithm: "pvs", table: { capacity: 1024 } });
const score: number = searcher.deepenInPlace(pile, 9, { maxNodes: 100 }).score;
searcher.clearTable();

const random = new SplitMix64(7n);
const mcts = new Mcts(nim, {
  seed: 3,
  selection: { type: "puct" },
  evaluator: { evaluate: ({ stones }) => stones / 10, priors: (_, moves) => moves.map(() => 1) },
});
const drawn: Take | undefined = (mcts.search(pile, { maxSimulations: 10 }), mcts.sample(1, random));
mcts.searchBatched(pile, {
  maxSimulations: 10,
  batch: 4,
  evaluateBatch: (leaves) => ({
    values: Float32Array.from(leaves, ({ position }) => position.stones / 10),
    priors: leaves.map(({ moves }) => moves.map(({ take }) => take)),
  }),
});
new Mcts(nim, {
  random: Math.random,
  selection: { score: (side, parent, child) => (side === "max" ? child.value : parent.visits) },
});

const model: Model<string, Float32Array> = {
  actions: 2,
  represent: (text) => ({ state: new Float32Array(text.length), value: 0 }),
  dynamics: (state, action) => ({ state, reward: action, value: 0, priors: state }),
};
const action: number | undefined = new ModelMcts(model, { valueBounds: [0, 1] }).search("start", {
  timeoutMs: 5,
  legal: [1],
}).best;
const chance: AfterstateModel<null, number, string> = {
  actions: 2,
  outcomes: 6,
  represent: () => ({ state: 0, value: 0 }),
  afterstate: (state, choice) => ({ afterstate: `${state}${choice}`, value: 0 }),
  chance: (afterstate, outcome) => ({ state: afterstate.length + outcome, value: 0 }),
};
new AfterstateMcts(chance).search(null, { maxSimulations: 10 });

declare const plain: Game<Pile, Take>;
declare const dice: StochasticGame<Pile, Take>;
expectimax(dice, pile, 3);
new Searcher(plain, { algorithm: "pvs" }).search(pile, 3);
void [take, line, word, score, drawn, action];

// @ts-expect-error: the depth is required.
minimax(nim, pile);
// @ts-expect-error: a typo in an option.
deepen(nim, pile, 3, { maxNode: 100 });
// @ts-expect-error: the game has no chance positions.
expectimax(plain, pile, 3);
// @ts-expect-error: the game has no rewards.
new Mcts(plain);
// @ts-expect-error: a table needs keys.
new Searcher(plain, { table: { capacity: 8 } });
// @ts-expect-error: the limits are required.
mcts.search(pile);
// @ts-expect-error: a seed or a function, not both.
new Mcts(nim, { seed: 1, random: Math.random });
// @ts-expect-error: this rule has no such constant.
new Mcts(nim, { selection: { type: "uct", cPuct: 1 } });
// @ts-expect-error: a search cannot wait for a promise.
new Mcts(nim, { evaluator: { evaluate: async () => 0.5 } });
// @ts-expect-error: the side is one of two strings.
minimax({ ...plain, sideToMove: () => "white" }, pile, 3);
