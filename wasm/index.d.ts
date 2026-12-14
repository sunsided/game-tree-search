/**
 * Game-tree search for computer opponents.
 *
 * You describe a {@link Game} with a few functions, and every search takes it. A search runs
 * to its end before it returns. Use limits, and in a browser call long searches from a Web
 * Worker, so that the page stays responsive. Invalid arguments throw an `Error`. An error that
 * one of your functions throws ends the search and arrives unchanged.
 *
 * Your functions must return their results directly: a search cannot wait for a `Promise`.
 */

/** The two sides. `"max"` wants high scores, `"min"` low ones. */
export type Side = "max" | "min";

/**
 * The rules of a game with positions `P` and moves `M`.
 *
 * Positions can be anything. The searches pass them back to your functions and never copy or
 * change them, so `play` must return a new one. Moves can be anything but `undefined`. Two moves
 * are the same if they are `===`, or objects with the same `JSON.stringify` text.
 *
 * The functions are called as methods, so the game can be an instance of a class.
 */
export interface Game<P, M> {
  /** Who moves in `position`. One side may move several times in a row. */
  sideToMove(position: P): Side;
  /** The legal moves, promising ones first. None if the game is over. */
  moves(position: P): M[];
  /** The position after `move`. Must not change `position`. */
  play(position: P, move: M): P;
  /**
   * How good `position` is for `"max"`: any number, also an infinite one, but not `NaN`. Called
   * where the game is over or the search stops.
   */
  evaluate(position: P): number;
  /**
   * Puts promising moves first, so that alpha-beta skips more: sorts `moves` in place or
   * returns a new array with the same moves.
   */
  orderMoves?(position: P, moves: M[]): M[] | void;
  /**
   * The moves to search on past the depth limit, such as captures. The side to move may always
   * stop there and take the evaluation. Such lines must end: 250 plies below the root, the
   * search throws.
   */
  noisyMoves?(position: P): M[];
  /**
   * Returns `true` if `score` is good enough for `side`, which then looks for no better move.
   * Faster, but the score may no longer be exact, see {@link Bound}.
   */
  satisfices?(side: Side, score: number): boolean;
}

/** A game for {@link Mcts}. */
export interface RewardedGame<P, M> extends Game<P, M> {
  /** The reward of `"max"` for a score, from 0 to 1. For a loss, a draw and a win 0, 0.5 and 1. */
  reward(score: number): number;
}

/** A game with chance positions, such as dice rolls, for {@link expectimax}. */
export interface StochasticGame<P, M> extends Game<P, M> {
  /**
   * The outcomes of a chance position, with positive weights that need not sum to 1. An empty
   * array if a side moves in `position`. Scores must be finite for a meaningful average.
   */
  outcomes(position: P): [move: M, probability: number][];
}

/** A game whose positions a table can recognize. */
export interface HashedGame<P, M> extends Game<P, M> {
  /**
   * The same key for two positions exactly if the game goes on in the same way from both. So the
   * side to move belongs into the key. A wrong key leads to wrong results.
   */
  key(position: P): string | number | bigint;
}

/** A game that can change a position in place, which saves the new objects of `play`. */
export interface IncrementalGame<P, M, U = any> extends Game<P, M> {
  /** Plays `move` on `position` itself and returns what `unmake` needs. */
  make(position: P, move: M): U;
  /** Takes `move` back, so that `position` is exactly as before. */
  unmake(position: P, move: M, undo: U): void;
}

/**
 * How a score relates to the true value: `"exact"`, at most the value (`"lower"`), at least the
 * value (`"upper"`), or `"approximate"`, which a game with `satisfices` can cause.
 */
export type Bound = "exact" | "lower" | "upper" | "approximate";

/** A move with the score of the position it leads to. */
export interface ScoredMove<M> {
  move: M;
  score: number;
  bound: Bound;
}

/** The counters of a search. */
export interface Stats {
  /** Positions visited. */
  nodes: number;
  /** Positions whose other moves were skipped. */
  cuts: number;
  /** Positions at the depth limit or past it. */
  horizon: number;
  /** The most moves from the root to a position. */
  maxPly: number;
  /** Positions that the table answered. */
  tableHits: number;
  /** Positions that principal variation search had to search twice. */
  researches: number;
  /** Searches from the root by MTD(f). */
  passes: number;
  /** Searches again because the score was outside of the `window`. */
  widenings: number;
}

/** What a search to some depth returns. */
export interface SearchResult<M> {
  /** The move to play. Missing if the game is over or the depth is 0. */
  best?: M;
  /** The score if both sides play their best moves, from the view of `"max"`. */
  score: number;
  bound: Bound;
  /** The expected line of play. */
  pv: ScoredMove<M>[];
  /** The moves searched at the root. The scores of weak ones are often only bounds. */
  rootMoves: ScoredMove<M>[];
  /** The number of moves at the root that were not searched. */
  unexamined: number;
  /** The depth searched, in plies. */
  depth: number;
  /** `true` if every line reached the end of the game, so more depth changes nothing. */
  proven: boolean;
  stats: Stats;
}

/** When {@link deepen} stops. It always finishes depth 1, so there is always a move. */
export interface Limits {
  /** The most positions, as counted in {@link Stats.nodes}. */
  maxNodes?: number;
  /** The longest time in milliseconds. The search returns shortly after it. */
  timeoutMs?: number;
}

/** The scores of interest. A missing side is open. */
export interface Window {
  alpha?: number;
  beta?: number;
}

/** The options of {@link deepen}. */
export interface DeepenOptions<M> extends Limits {
  /** Called after each depth. Return `false` to stop. */
  proceed?: (result: SearchResult<M>) => boolean;
  /**
   * An aspiration window for the next depth, usually around the score of the previous one. If
   * the score turns out to be outside, the function is called again with the next `attempt`,
   * from 0, and should return a wider window. `alpha` must be below `beta`. MTD(f) does not
   * use it.
   */
  window?: (previous: SearchResult<M>, attempt: number) => Window;
}

/** Minimax: searches every line. The depth of all searches is a whole number from 0 to 250. */
export function minimax<P, M>(game: Game<P, M>, position: P, depth: number): SearchResult<M>;

/** Negamax: the same result as {@link minimax}. */
export function negamax<P, M>(game: Game<P, M>, position: P, depth: number): SearchResult<M>;

/** Alpha-beta: the same score as {@link minimax} with much less work. */
export function alphaBeta<P, M>(game: Game<P, M>, position: P, depth: number): SearchResult<M>;

/** Principal variation search: alpha-beta that is faster if the first moves are the best. */
export function pvs<P, M>(game: Game<P, M>, position: P, depth: number): SearchResult<M>;

/** MTD(f): many small searches. Use {@link Searcher} with a table instead, it needs one. */
export function mtdf<P, M>(game: Game<P, M>, position: P, depth: number): SearchResult<M>;

/** Expectimax: minimax for games with chance positions, which count their average score. */
export function expectimax<P, M>(
  game: StochasticGame<P, M>,
  position: P,
  depth: number,
): SearchResult<M>;

/**
 * Iterative deepening: alpha-beta to depth 1, 2 and so on until a limit. Returns the result of
 * the last depth that it finished.
 */
export function deepen<P, M>(
  game: Game<P, M>,
  position: P,
  maxDepth: number,
  options?: DeepenOptions<M>,
): SearchResult<M>;

/** A memory for positions that several lines reach. */
export interface TableOptions {
  /**
   * `"slots"` has a fixed size, and a new entry can replace another. `"map"` keeps entries until
   * it is full. Default: `"slots"`.
   */
  type?: "slots" | "map";
  /** The most entries, from 1 to 16777216. Slots are rounded up to a power of two. */
  capacity: number;
}

/** The options of a {@link Searcher}. */
export interface SearcherOptions {
  /** Default: `"alphaBeta"`. */
  algorithm?: "alphaBeta" | "pvs" | "mtdf";
  /** Default: no table. */
  table?: TableOptions;
}

/**
 * A search that keeps its table and memory between calls.
 *
 * After an error in one of your functions the object is unusable: every call throws the same
 * error again.
 */
export class Searcher<P, M> {
  constructor(game: HashedGame<P, M>, options?: SearcherOptions);
  constructor(game: Game<P, M>, options?: SearcherOptions & { table?: undefined });
  /** Searches to a depth from 0 to 250. */
  search(position: P, depth: number): SearchResult<M>;
  /**
   * As `search`, but changes `position` with `make` and `unmake` while it runs. The game must be
   * an {@link IncrementalGame}. Afterwards `position` is as before, also after an error.
   */
  searchInPlace(position: P, depth: number): SearchResult<M>;
  /** Iterative deepening, see {@link deepen}. */
  deepen(position: P, maxDepth: number, options?: DeepenOptions<M>): SearchResult<M>;
  /** As `deepen`, but in place as `searchInPlace`. */
  deepenInPlace(position: P, maxDepth: number, options?: DeepenOptions<M>): SearchResult<M>;
  /** Forgets every entry of the table. */
  clearTable(): void;
  /** Frees the memory. The object must not be used afterwards. */
  free(): void;
}

/** A repeatable source of random numbers. */
export class SplitMix64 {
  /** `seed` is a whole number from 0, or a `bigint` below `2n ** 64n`. */
  constructor(seed: number | bigint);
  /** 64 random bits. */
  nextU64(): bigint;
  /** A whole number from 0 to below `limit`. */
  below(limit: number): number;
  /** Frees the memory. The object must not be used afterwards. */
  free(): void;
}

/** When a Monte Carlo tree search stops. Set at least one limit. */
export interface TreeLimits {
  /** The number of simulations. */
  maxSimulations?: number;
  /** The most nodes. This limits the memory: a node takes about 100 bytes. */
  maxNodes?: number;
  /** The longest time in milliseconds. */
  timeoutMs?: number;
}

/** What a selection rule knows about a node. */
export interface NodeStats {
  visits: number;
  /** The sum of the rewards of `"max"`. Each is from 0 to 1. */
  value: number;
  /** The share that the priors give to this node among its siblings. */
  prior: number;
}

/** A selection rule of your own: each simulation goes on to the child with the highest score. */
export interface SelectionRule {
  /** The score of `child` for `side`, who moves at `parent`. */
  score(side: Side, parent: NodeStats, child: NodeStats): number;
  /** Whether unvisited children come first, without a call of `score`. Default: `true`. */
  unvisitedFirst?: boolean;
}

/**
 * How a search chooses between moves that look good and moves it knows little about. Higher
 * constants explore more.
 *
 * - `"uct"` ignores priors. `exploration` is `Math.SQRT2` by default.
 * - `"puct"` follows priors, as AlphaZero. `cPuct` is 1.25 by default.
 * - `"muZeroPuct"` follows priors, as MuZero. `cInit` is 1.25 and `cBase` 19652 by default.
 */
export type Selection =
  | { type: "uct"; exploration?: number }
  | { type: "puct"; cPuct?: number }
  | { type: "muZeroPuct"; cInit?: number; cBase?: number }
  | (SelectionRule & { type?: undefined });

/** Numbers from a function or a neural network. */
export type Numbers = readonly number[] | Float32Array | Float64Array;

/** An evaluator of your own. */
export interface LeafEvaluator<P, M> {
  /** The expected reward of `"max"` in `position`, from 0 to 1. */
  evaluate(position: P): number;
  /** How promising each of `moves` is: numbers from 0, which need not sum to 1. */
  priors?(position: P, moves: M[]): Numbers;
}

/**
 * How a search values a new position.
 *
 * - `"rollout"` plays random moves until the game ends or for `maxPlies`, by default 100.
 * - `"static"` takes `evaluate` of the game.
 */
export type Evaluator<P, M> =
  | { type: "rollout"; maxPlies?: number }
  | { type: "static" }
  | (LeafEvaluator<P, M> & { type?: undefined });

/** Noise on the priors of the root, so that self-play tries more moves. */
export interface RootNoise {
  /** Small values put the noise on a few moves. Default: 0.3. */
  alpha?: number;
  /** The share of the noise, from 0 to 1. Default: 0.25. */
  fraction?: number;
}

/** Where the random numbers come from: a seed, by default 0, or a function. */
export type RandomSource =
  | { seed?: number | bigint; random?: undefined }
  | {
      /** Returns numbers from 0 to below 1, such as `Math.random`. */
      random: () => number;
      seed?: undefined;
    };

/** The options of every Monte Carlo tree search. */
export type PlannerOptions = RandomSource & {
  selection?: Selection;
  /** Default: no noise. */
  rootNoise?: RootNoise;
};

/** The options of {@link Mcts}. The default selection is `"uct"`. */
export type MctsOptions<P, M> = PlannerOptions & {
  /** Default: `"rollout"`. */
  evaluator?: Evaluator<P, M>;
};

/** A move at the root. */
export interface MoveStats<M> {
  move: M;
  /** The simulations that started with the move. */
  visits: number;
  /** The sum of their rewards for `"max"`. */
  value: number;
  /** The average of their rewards, or 0.5 without any. */
  mean: number;
}

/** The counters of a Monte Carlo tree search. */
export interface TreeStats {
  simulations: number;
  nodes: number;
  /** The moves from the root to the deepest node. */
  depth: number;
}

/** What a Monte Carlo tree search returns. */
export interface MctsResult<M> {
  /** The move to play. Missing if the game is over. */
  best?: M;
  /** Every move at the root. */
  root: MoveStats<M>[];
  /** The line with the most visits. */
  pv: M[];
  /** The average reward of `"max"` from 0 to 1, or the value on the scale of the model. */
  value: number;
  /** The share of each move in `root`: the target to train priors with. */
  policy: number[];
  /** Only from `searchGumbel`: the improved policy, which is then also in `policy`. */
  improved?: number[];
  stats: TreeStats;
}

/** A new position that waits for its value. */
export interface BatchLeaf<P, M> {
  position: P;
  moves: M[];
}

/** The options of {@link Mcts.searchBatched}. */
export interface BatchOptions<P, M> extends TreeLimits {
  /** The most positions in one call, from 1 to 65536. */
  batch: number;
  /**
   * Values several positions in one call, as a neural network does fastest: for each the
   * expected reward of `"max"`, and if you have them the priors of its moves.
   */
  evaluateBatch: (leaves: BatchLeaf<P, M>[]) => {
    values: Numbers;
    priors?: readonly Numbers[];
  };
}

/** The options of a search with sequential halving. */
export interface GumbelOptions {
  /**
   * The number of simulations, at most 100000. For a model, simulations times legal actions must
   * be at most 100000000. The search cannot stop early: an error arrives only at its end.
   */
  simulations: number;
  /** The most moves at the root to look at. Default: 16. */
  considered?: number;
  /** The scale of the noise. With 0 the search has no randomness. Default: 1. */
  scale?: number;
  /** Default: 50. */
  visitOffset?: number;
  /** The weight of the values against the priors. Default: 0.1. */
  valueScale?: number;
}

/**
 * Monte Carlo tree search: many random simulations instead of a full search, for games that are
 * too wide or too hard to evaluate.
 *
 * With the same seed and the same calls the results are the same, unless `timeoutMs` ends a
 * search. After an error in one of your functions the object is unusable: every call throws the
 * same error again.
 */
export class Mcts<P, M> {
  constructor(game: RewardedGame<P, M>, options?: MctsOptions<P, M>);
  search(position: P, limits: TreeLimits): MctsResult<M>;
  /** As `search`, but values several positions in one call. Does not use the `evaluator`. */
  searchBatched(position: P, options: BatchOptions<P, M>): MctsResult<M>;
  /** Good moves from few simulations, as in Gumbel MuZero. Play `best`. */
  searchGumbel(position: P, options: GumbelOptions): MctsResult<M>;
  /**
   * Keeps what the last search found out about the position after `moves`, for the next search
   * from there. Returns `false` if there was nothing to keep.
   */
  advance(moves: M[]): boolean;
  /**
   * A random move from the last result, by visits. `temperature` 1 follows the visits, lower
   * values prefer the most visited moves, and 0 always returns `best`.
   */
  sample(temperature: number, random: SplitMix64): M | undefined;
  /** Frees the memory. The object must not be used afterwards. */
  free(): void;
}

/** What a model predicts about a state. Values are on any scale, from the view of `"max"`. */
export interface Prediction {
  /** How promising each action is: numbers from 0. Default: all the same. */
  priors?: Numbers;
  value: number;
  /** Who chooses the next action. Default: `"max"`, as for one player. */
  toPlay?: Side;
}

/** A state that a step leads to. */
export interface Transition<S> extends Prediction {
  state: S;
  /** What `"max"` gets for the step. Default: 0. */
  reward?: number;
  /** The factor on everything after the step, from -1 to 1. Default: 1. */
  discount?: number;
}

/** A learned model, as in MuZero. States `S` can be anything. */
export interface Model<O, S> {
  /** The number of actions, from 1 to 65536. Actions are the numbers below it. */
  actions: number;
  /** The state for an observation, such as the board. */
  represent(observation: O): Prediction & { state: S };
  /** The step from `state` with `action`. */
  dynamics(state: S, action: number): Transition<S>;
  /** Several steps in one call, for `searchBatched`. Default: calls `dynamics` for each. */
  dynamicsBatch?(steps: [state: S, action: number][]): Transition<S>[];
}

/** What a model predicts about a state before a chance outcome. */
export interface ChancePrediction {
  /** How likely each outcome is: numbers from 0. Default: all the same. */
  probabilities?: Numbers;
  value: number;
}

/** A learned model with chance outcomes, as in Stochastic MuZero. */
export interface AfterstateModel<O, S, A> {
  /** The number of actions, from 1 to 65536. */
  actions: number;
  /** The number of chance outcomes, from 1 to 65536. */
  outcomes: number;
  /** The state for an observation. */
  represent(observation: O): Prediction & { state: S };
  /** What `action` leads to, before the chance outcome. */
  afterstate(state: S, action: number): ChancePrediction & { afterstate: A };
  /** The step that `outcome` completes. */
  chance(afterstate: A, outcome: number): Transition<S>;
}

/** The options of {@link ModelMcts}. The default selection is `"muZeroPuct"`. */
export type ModelOptions = PlannerOptions & {
  /** The lowest and highest value possible. Default: found out during the search. */
  valueBounds?: [low: number, high: number];
};

/** The legal actions at the root. Default: all. */
export interface Legal {
  legal?: number[];
}

/**
 * Monte Carlo tree search over a learned model, as MuZero plans. Errors and repeatability are as
 * in {@link Mcts}. `mean` and `value` in the results are on the scale of the model.
 */
export class ModelMcts<O, S> {
  constructor(model: Model<O, S>, options?: ModelOptions);
  search(observation: O, options: TreeLimits & Legal): MctsResult<number>;
  /** As `search`, but asks the model for up to `batch` steps in one call. */
  searchBatched(
    observation: O,
    options: TreeLimits & Legal & { batch: number },
  ): MctsResult<number>;
  /** Good actions from few simulations, as in Gumbel MuZero. Ignores the selection rule. */
  searchGumbel(observation: O, options: GumbelOptions & Legal): MctsResult<number>;
  /** A random action from the last result, see {@link Mcts.sample}. */
  sample(temperature: number, random: SplitMix64): number | undefined;
  /** Frees the memory. The object must not be used afterwards. */
  free(): void;
}

/**
 * Monte Carlo tree search over a learned model with chance outcomes, as Stochastic MuZero plans.
 * In `pv` actions and outcomes alternate.
 */
export class AfterstateMcts<O, S, A> {
  constructor(model: AfterstateModel<O, S, A>, options?: ModelOptions);
  search(observation: O, options: TreeLimits & Legal): MctsResult<number>;
  /** A random action from the last result, see {@link Mcts.sample}. */
  sample(temperature: number, random: SplitMix64): number | undefined;
  /** Frees the memory. The object must not be used afterwards. */
  free(): void;
}
