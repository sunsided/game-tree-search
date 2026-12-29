# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.8](https://github.com/sunsided/game-tree-search/compare/v0.2.7...v0.2.8) - 2026-12-29

### Changed

- bump typescript from 7.0.2 to 7.1.2 in /wasm in the npm-minor-patch group ([#78](https://github.com/sunsided/game-tree-search/pull/78))
- Link the crate to its page on the planning and search site

## [0.2.7](https://github.com/sunsided/game-tree-search/compare/v0.2.6...v0.2.7) - 2026-12-14

### Changed

- Check shared deepening against a pruned search ([#75](https://github.com/sunsided/game-tree-search/pull/75))
- Check shared deepening against a pruned search

## [0.2.6](https://github.com/sunsided/game-tree-search/compare/v0.2.5...v0.2.6) - 2026-12-14

### Added

- JavaScript and TypeScript bindings on npm as
  [`@sunsided/game-tree-search`](https://www.npmjs.com/package/@sunsided/game-tree-search):
  every search except the threaded ones, compiled to WebAssembly for browsers and Node. A
  game is an object with callbacks, and the results equal those of this crate. The package
  has the version of the crate. The Rust library itself does not change

## [0.2.5](https://github.com/sunsided/game-tree-search/compare/v0.2.4...v0.2.5) - 2026-11-29

### Changed

- Pin the direction of virtual loss in batched model search
- Assert what the ModelMcts example guarantees
- Plan with chance outcomes over afterstates
- Let ModelMcts search by Gumbel halving and in batches
- Plan with a learned model in ModelMcts
- Update dependencies and pinned actions

## [0.2.4](https://github.com/sunsided/game-tree-search/compare/v0.2.3...v0.2.4) - 2026-11-23

### Added

- `deepen_shared_with`: Lazy SMP with a `Deepening` hook, as `Searcher::deepen_with` has.
  The main thread asks the hook whether to go on and for its aspiration windows, and a
  search the hook ends returns the main thread's result

### Fixed

- Lazy SMP helpers keep the move the game orders first at every position and rotate only
  the others. Rotating every move threw away the game's move ordering, so games whose
  cutoffs depend on it got slower with every thread: on autobattler's bench positions at
  depth 14, eight threads took 3.42 s against 0.89 s for one plain search. They now take
  0.49 s

## [0.2.3](https://github.com/sunsided/game-tree-search/compare/v0.2.2...v0.2.3) - 2026-11-23

### Added

- Gumbel root selection for Monte Carlo tree search: `Mcts::search_gumbel` runs sequential
  halving with Gumbel noise at the root and a deterministic selection towards the improved
  policy below it, as in DeepMind's mctx (Gumbel MuZero), for good moves from few
  simulations. `Gumbel` takes mctx's defaults, and the new `MctsResult::improved` holds the
  improved policy, which `MctsResult::policy` returns after such a search
- Make/unmake for the alpha-beta family: a game implementing the new `Incremental` trait
  is searched along one clone of the root changed in place by `Searcher::search_in_place`,
  `Searcher::deepen_in_place` and `Searcher::deepen_in_place_with`; the copying searches
  run as fast as before
- Tree-parallel Monte Carlo tree search (feature `parallel`): `Mcts::search_shared` lets
  several threads grow one tree, selecting under a lock and evaluating outside it. It beats
  root parallelism when evaluating a leaf is costly, as a network evaluation is, and is
  slower than one thread when leaves are cheap; its docs give the numbers
- Documentation on keeping an NNUE-style accumulator in the position and updating it in
  `play` by the move's delta, and on where per-ply state such as a lazy accumulator stack
  belongs

## [0.2.2](https://github.com/sunsided/game-tree-search/compare/v0.2.1...v0.2.2) - 2026-11-23

### Added

- `PackedTable`, a lock-free transposition table for Lazy SMP (feature `parallel`): each
  entry is packed into one atomic word next to the key XOR-ed with it, so threads never take
  a lock and a torn entry is missed. Moves and scores implement the new `Packed` trait (the
  integers up to 32 bits and `TotalF32`) and must fit 48 bits together; entries deeper than
  62 plies are not stored. On eight threads it runs Lazy SMP in about 55% of the time a
  `SharedTable` takes on cheap nodes
- Documentation on keeping a costly derivation, such as a turn order, in the position and
  working it out lazily, so positions at the depth limit do not pay for it

### Changed

- `deepen_shared` takes any shared table, a `&SharedTable` or a `&PackedTable`
- Lazy SMP helpers search every position's moves in their own rotated order instead of in
  lockstep with the main thread, and the search ends as soon as any thread reaches the full
  depth or proves the score, taking that thread's result. Before, more threads made Lazy SMP
  slower; now eight threads take about 60% of one thread's time when nodes cost about a
  microsecond

## [0.2.1](https://github.com/sunsided/game-tree-search/compare/v0.2.0...v0.2.1) - 2026-11-22

### Added

- Lazy SMP: `deepen_shared` runs several deepening threads over one `SharedTable`, a
  transposition table in locked shards (feature `parallel`)
- Batched leaf evaluation for MCTS: `Mcts::search_batched` with a `BatchEvaluator`, virtual
  loss for waiting leaves, and `Unbatched` to use any `Evaluator` that way
- Self-play support: `MctsResult::policy` and `MctsResult::value` as training targets,
  `MctsResult::sample` to choose a move by temperature, and Dirichlet root noise with
  `Mcts::with_root_noise`

## [0.2.0](https://github.com/sunsided/game-tree-search/compare/v0.1.0...v0.2.0) - 2026-11-22

### Added

- Root-parallel Monte Carlo tree search: `Mcts::search_parallel`, behind the new `parallel`
  feature, the only feature that needs `std`
- PUCT selection (`Puct`) with move priors from `Evaluator::priors`, and
  `Selection::unvisited_first` for rules that score unvisited children
- Tree reuse between moves: `Mcts::advance`; a kept tree is continued only for a position
  with the same side to move and the same moves
- Documentation and tests for running many searches at once, one searcher per thread or agent

### Changed

- Principal variation search searches the first move with the full window and scouts only
  later moves, so it searches fewer positions
- MTD(f) stops as soon as a bound reaches the end of the score range, instead of running a
  full-window search, which helps games that score wins and losses at the integer extremes

## [0.1.0](https://github.com/sunsided/game-tree-search/releases/tag/v0.1.0) - 2026-11-22

### Added

- Add dormant release automation with release-plz
- Add CONTRIBUTING.md
- Add git hooks and Copilot review instructions
- Add README badges, a usage example and package excludes
- Add REUSE licensing metadata
- Add supply-chain checks
- Add Codecov configuration
- Add Taskfile and CI workflows

### Changed

- Record the hand-set first version in the release notes
- Prepare the 0.1.0 release
- Value a newly reached finished game by its reward in MCTS
- Let MCTS draw from any rand_core generator behind a feature
- Average weighted scores without overflow
- Grow game trees by simulation with Monte Carlo tree search
- Warn that only expectimax reads chance outcomes
- Value chance positions by their expectation with expectimax
- Report a depth-0 root's noisy moves and correct the ordering docs
- Search noisy moves past the horizon with quiescence search
- Point hidden-card sampling at constraint-search in the README ([#16](https://github.com/sunsided/game-tree-search/pull/16))
- Aspirate deepening iterations through the Deepening hook ([#14](https://github.com/sunsided/game-tree-search/pull/14))
- Point hidden-card sampling at constraint-search in the README
- Qualify the exactness claims for games that satisfice
- Point puzzles at constraint-search in the README
- Lead the crate description with computer opponents
- Aspirate deepening iterations through the Deepening hook
- Close in on the root score with MTD(f)
- Scout later moves with principal variation search
- Run the featureless clippy pass in task lint:clippy too
- Offer a hash-map transposition table behind a hashbrown feature
- Remember searched positions in a transposition table
- Check the budget before asking the deepening hook
- Let a hook stop deepening and report the deepest ply
- Name search-core in the README and test that the previous line helps
- Deepen alpha-beta iteratively within a search-core budget
- Cover Searcher::default and leaf expansion in tests
- Score every principal-variation step and reuse search buffers
- Require Clone on Game::Move and refine the satisfices docs
- Prune game trees with fail-soft alpha-beta
- Negate integer scores by bitwise NOT
- Search game trees with minimax and negamax
- Test the Game trait through a minimal Nim implementation
- Tighten lints and forbid unsafe code
- Render mermaid diagrams on docs.rs and doctest the README
- Reserve the crate name with a 0.0.0 placeholder

### Dependencies

- Bump taiki-e/install-action to v2.90.8

### Fixed

- Repair the MCTS test file after the merge

### Removed

- Drop the now unneeded expansion check in MCTS selection
- Drop the unused Clone bound on Game::Move
