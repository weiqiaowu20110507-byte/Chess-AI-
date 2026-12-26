# NNUE engine changes

The desktop GUI imports `chess_nnue.py`, so these changes apply when you restart it:

```sh
python3 chess_GUI_nnue.py
```

`chess_nnue.py` is now the compatibility API and command-line entry point. The
implementation and tunable settings are under `chess_engine/`; see
[`chess_engine/README.md`](chess_engine/README.md) for the file layout.

The existing `chess_nnue_weights.pt` and replay data are retained. The feature
encoding, layer sizes, output scale, and checkpoint format remain compatible.
No retraining is required to use the faster inference implementation.

## Evaluation and search

- Search runs the existing network in float32 NumPy, avoiding PyTorch dispatch
  for each position. Training still uses PyTorch.
- Each board carries two lazy accumulators. Ordinary moves add and subtract
  changed piece features; moving a king rebuilds its perspective. Captures,
  en passant, castling, promotion, board copies, and undo preserve the sums.
  Training and loading weights invalidate the inference snapshot and search table.
- Evaluation now supplies the actual side to move to the NNUE, matching the
  perspective ordering used in self-play samples. Scores remain White-positive.
- Search hashes distinguish castling and en passant rights. Opening books keep
  their original keys for compatibility, and book moves are checked for legality.
- Transposition entries normalize mate distance and return the stored move on
  a root hit.
- Exchange scoring uses the value of the piece being recaptured, handles en
  passant and promotion, and excludes pinned recapturers and unsafe king captures.
- Tactical pruning preserves checks, check evasions, and promotions. Quiescence
  checks terminal positions before stand pat, observes deadlines, and continues
  check evasions beyond its ordinary capture-depth limit. A separate maximum ply
  bounds long checking sequences.

The accumulator implementation follows the sparse update principle described
in the [Stockfish NNUE documentation](https://official-stockfish.github.io/docs/nnue-pytorch-wiki/docs/nnue.html).
It uses this project's existing network, without quantization or Stockfish weights.

When editing a board manually, use `Board.set()` so its accumulator, position
hash, and history are invalidated. Direct writes to `board.grid` after evaluation
bypass that invalidation; call `Board.reset_history(side_to_move)` after building
a position directly. Search uses `make_move()` / `unmake_move()` to maintain
cache state. Legal-list and mobility probes temporarily adjust placement only;
they restore it without advancing history or creating NNUE accumulator nodes.

## Phase 1: chess rules and attack handling

Phase 1 of the improvement roadmap is complete as of 2026-09-07.

- `make_move()` now owns half-move and full-move counter updates, and
  `unmake_move()` restores both. The CLI and GUI no longer increment counters
  separately.
- Boards retain position history and repetition counts across copies and exact
  undo. Repetition identity includes castling rights and includes en passant
  only when a legal en-passant capture exists.
- Draw handling distinguishes claimable threefold/50-move draws from automatic
  fivefold/75-move/dead-position draws. Checkmate takes precedence. Search,
  self-play, CLI, GUI, and comparison matches use the same draw API. Search and
  engine matches take an available claim; interactive players may accept or
  decline one, while automatic draws end immediately.
- Dead-position detection follows the legal possibility of mate. Examples such
  as king and two knights versus king, or bishop versus knight, are not treated
  as insufficient material merely because mate cannot be forced.
- Legal move generation emits queen, rook, bishop, and knight promotions as
  explicit six-field moves. The selected piece is preserved through UCI and SAN
  parsing, move ordering, search, SEE, the GUI promotion dialog, persisted books,
  training matches, and tablebase root selection. Five-field book entries remain
  compatible and imply queen promotion.
- Attack maps now contain controlled squares rather than pseudo-legal movement
  destinations. Pawns attack diagonally without attacking their forward move;
  friendly occupied squares are defended; sliding attacks stop on the first
  blocker after including its square. Mobility still uses movement destinations.
- Transposition keys include reversible history and the half-move clock, so a
  score from one draw history cannot be reused for a different history.

For manual or test position setup, call `Board.reset_history(side_to_move)`
after direct grid edits. `Board.set()` invalidates history for lazy rebuilding.

## Phase 2: reproducible strength measurement

Phase 2 is complete as of 2026-09-09. The Phase 1 playing logic and its
checkpoint are frozen under `baselines/phase1/`. The manifest records separate
source and checkpoint copies with these SHA-256 hashes:

- Source: `59d0b20062a125e62e2554e92da5af50241f54d33c552ec1dee28769186f004f`
- Checkpoint: `8a6587f6c15abe9c20a9022cfcd30a5c6837ef2a0cb898ffe97a37d2a96314bf`

`match_nnue.py` runs every selected opening twice with colors reversed. Both
engines receive the same move time, optional depth cap, one CPU thread, opening,
and per-pair random seed. Search tables and history heuristics reset before each
game. The networks are warmed before timing. The internal random book and
tablebases are disabled by default; tablebases can be enabled for both engines
with the same path. If the internal book is enabled, both engines are pointed at
the same explicitly hashed book file.

The independent `python-chess` board validates moves and adjudicates checkmate,
stalemate, and automatic draws. Claimable draws are accepted when currently
available. Games that reach the ply bound remain `unfinished` and are excluded
from W/D/L, score, Elo, and paired confidence calculations.

Every JSON report contains source, checkpoint, opening-suite, and harness hashes;
the command line, seed, environment, selected openings, result of every game,
and per-move completed depth, main nodes, quiescence nodes, elapsed time, NPS,
score, and soft-timeout state. The summary includes color-paired bootstrap 95%
confidence intervals and likelihood of superiority. A frozen manifest is
verified before a match, so baseline drift stops the run.

Use the short pipeline check after changing the harness:

```sh
python3 match_nnue.py --smoke --seed 20260907
```

Use a labeled comparison after making exactly one engine or checkpoint change:

```sh
python3 match_nnue.py \
  --pairs 50 \
  --movetime 0.25 \
  --max-plies 200 \
  --seed 20260907 \
  --label "describe one candidate change"
```

For a more deterministic node comparison, add a fixed depth and a generous
move-time safety cap. Create future immutable baselines with:

```sh
python3 freeze_nnue_baseline.py baseline_name --description "what changed"
```

The committed Phase 2 smoke artifact is `match_results/phase2_smoke.json`. It
used two opening pairs, 12 searched plies per game, and depth 1. All four games
were intentionally bounded and recorded as unfinished, with no invalid games.
Candidate and baseline each completed 24 searches; this validates the pipeline
and provides no playing-strength evidence.

## Phase 3: reliable training and resumption

Phase 3 is complete as of 2026-09-09.

- Checkpoints and replay buffers are written to temporary files in their target
  directories, flushed, and atomically replaced. An interrupted write therefore
  leaves the previous complete file in place.
- Checkpoint schema 2 introduced saving the network, optimizer, learning-rate scheduler,
  Python/NumPy/PyTorch RNG states, game and training-step counters, model
  version, run ID, self-play seed counter, worker-version counts, architecture
  settings, dependency versions, and the most recent self-play record. Loading
  restores this state. A legacy checkpoint remains loadable and is migrated on
  the next training save; its missing historical scheduler and RNG state cannot
  be reconstructed.
- Each full training save gives the checkpoint and replay buffer the same state
  ID. A mismatch is reported on startup, which makes a process interruption
  between the two atomic replacements visible.
- The main process publishes a model version only after a complete checkpoint
  save. Workers compare that version at every game boundary and reload before
  starting the next game. Each returned game records the model version, worker,
  deterministic seed index, and seed in `chess_nnue_training.jsonl`.
- Self-play seeds come from a shared monotonic counter. Graceful interruption,
  worker failure, cooldown, and normal batch exits all run the same final state
  save. Queued games remain queued during cooldown instead of being discarded.
- `train_nnue.py` and `pythonengine/confirm_match.py` load the legacy and NNUE
  engines by exact file path, so an installed package named `chess` cannot be
  selected accidentally. The distillation trainer also restores saved RNG state.

Starting `python3 chess_nnue.py --train` writes an initial current-schema state before
launching workers. This guarantees that a new run's workers all start from the
same initialized weights and immediately migrates a legacy checkpoint.

## Phase 4: training data, validation, and evidence-gated blending

Phase 4 is complete as of 2026-09-11. It adds the data and comparison pipeline;
it does not claim that the unchanged production network gained playing strength.

- Self-play reports `white_win`, `black_win`, `draw`, `truncated`, or `aborted`
  with a termination reason. Reaching the 200-ply cap is `truncated` with no
  fabricated game outcome. Unexpected search or move failures are `aborted` and
  excluded from training.
- Each new self-play position records its game ID, ply, side to move, model
  version, completed search depth and centipawn score, bounded search target,
  classical target, and target source. A missing book/tablebase score falls back
  to the classical value. Checkpoint and replay schema 3 retain the added fields.
- All target components use the NNUE input perspective: side to move. Search
  scores use `tanh(score / 600)`. Completed games default to 75% game outcome
  plus 25% search value. Truncated games train from their search values alone.
  The outcome weight is checkpointed and can be changed for isolated candidates.
- A stable hash of the game ID assigns all positions in that game to either the
  training partition or the 15% validation partition. Existing replay positions
  have no recoverable game boundary, so they remain compatible but are used only
  for training. PGN imports now assign game IDs and therefore participate safely
  in future validation.
- After a training batch, validation reports neural MSE, MAE, bias, correlation,
  and a grid of neural/classical blends. The report identifies both the current
  tested blend and the exploratory best blend.
- The playing blend is now an explicit checkpoint value. Loading the legacy
  219-game checkpoint derives its old effective value once (`219 / 500 = 0.438`)
  to preserve current behavior; further game counts no longer change it.
- `phase4_experiment.py` creates isolated target/blend candidates, compares the
  candidate and baseline on the same held-out games, verifies checkpoint hashes
  from a paired `match_nnue.py` report, and writes an atomic JSON decision. It
  promotes only when validation improves and the paired 95% match interval is
  above 50%; otherwise its decision is `retain_baseline`.

Prepare an isolated candidate outside the project artifacts:

```sh
python3 phase4_experiment.py \
  --candidate-weights chess_nnue_weights.pt \
  --candidate-output /tmp/nnue_phase4_candidate.pt \
  --train-batches 10 \
  --outcome-weight 0.75 \
  --candidate-blend 0.50 \
  --output /tmp/nnue_phase4_validation.json
```

Then match that exact checkpoint and feed its report back into the evidence gate:

```sh
python3 match_nnue.py \
  --candidate-weights /tmp/nnue_phase4_candidate.pt \
  --pairs 50 --movetime 0.25 --seed 20260907 \
  --label "Phase 4 target 0.75, blend 0.50" \
  --output /tmp/nnue_phase4_match.json

python3 phase4_experiment.py \
  --candidate-weights /tmp/nnue_phase4_candidate.pt \
  --match-report /tmp/nnue_phase4_match.json \
  --output /tmp/nnue_phase4_decision.json
```

The committed `match_results/phase4_smoke.json` intentionally retains the
baseline. The current replay contains 8,574 legacy positions and therefore zero
leakage-safe validation games. Its current-source match input is
`match_results/phase4_match_smoke.json`: candidate and baseline each completed
24 bounded searches, while all four games stopped at the smoke ply limit and
zero pairs completed. This verifies conservative behavior and supplies no
strength evidence.

## Phase 5: search efficiency

Phase 5 is complete as of 2026-09-11.

- Each board caches the piece-placement part of its Zobrist key. `make_move()`
  updates only the source, destination, capture, en-passant, castling-rook, and
  promotion entries; `unmake_move()` restores the prior key exactly. Side to
  move, castling rights, effective en-passant rights, reversible history, and
  the half-move clock retain their Phase 1 semantics. `reset_history()` performs
  a full recomputation for directly constructed positions.
- Quiescence now generates captures, en-passant moves, and all four promotion
  choices directly. Non-check nodes use an early-exit mobility probe to
  distinguish an empty tactical list from stalemate. Check nodes still generate
  and search every legal evasion.
- Principal variation search starts at depth 4: the first ordered move receives
  the full window, later moves receive a null window, and moves that improve
  alpha are re-searched as required. Search telemetry records PVS scouts and
  re-searches.
- Late-move reductions have separate minimum-depth, move-index, deep-depth, and
  late-move thresholds. Tactical moves, checks, evasions, promotions, and killer
  moves retain the conservative guards. Quiet beta cutoffs update a bounded
  history score and penalize earlier unsuccessful quiet moves.
- `bench_search.py` runs a deterministic fixed-depth suite with books and
  tablebases disabled, the same checkpoint for both sources, reset search state,
  median node/time results, and artifact hashes. `match_nnue.py` also retains
  PVS and LMR counters in its search telemetry.

The committed fixed-depth report is
`match_results/phase5_search_benchmark.json`. It compares the exact Phase 4
source (`14008eb6dc0117db2fe3a91ff58bdf21d4976473d6e885d7dad172f0ca3b551f`)
with Phase 5 at depth 4, using three repetitions per position and the unchanged
219-game checkpoint:

| Metric | Phase 4 | Phase 5 | Change |
| --- | ---: | ---: | ---: |
| Main nodes | 11,239 | 10,490 | 6.7% fewer |
| Quiescence nodes | 20,383 | 18,190 | 10.8% fewer |
| Total nodes | 31,622 | 28,680 | 9.3% fewer |
| Median wall-time sum | 12.921 s | 4.341 s | 2.98x faster |

The Phase 5 run performed 169 PVS scout searches, three PVS full-window
re-searches, and 14 LMR re-searches. Three positions retained the same move and
score; the Sicilian position retained the same move with a changed selective
search score. The separate `phase5_match_smoke.json` completed 24 bounded
searches for each engine with no invalid games; its four games intentionally
ended at the smoke ply limit, so it provides no strength evidence.

The final inference smoke measured 7.20 µs per cached NNUE prediction, 18.28 µs
per make/predict/undo cycle, and 92.78 µs per static evaluation. These
microbenchmarks complement the fixed-depth whole-search measurement above.

## Phase 6: runtime profiling and responsive GUI search

Phase 6 is complete as of 2026-09-12.

- `profile_search.py` profiles one complete, fixed-depth search with books and
  tablebases disabled, a warmed network, the same checkpoint for both sources,
  and artifact hashes. The Phase 5 profile showed NNUE prediction at only 5.1%
  of cumulative search time. Classical evaluation, attack generation, legal
  move generation, and SEE were the material costs, so Phase 6 does not add
  quantization, compilation, a new runtime dependency, or a checkpoint-format
  change.
- Evaluation now derives attacked squares and pseudo-legal mobility in one
  piece traversal. The prior code traversed each piece separately for both.
  Fork evaluation carries the attacker's coordinates instead of scanning the
  board again to recover them by object identity.
- Boards retain the side associated with their repetition-history head.
  Internal make/unmake, board copies, setup invalidation, and null moves preserve
  it, allowing the common history validation path to return immediately without
  rebuilding a position key.
- Search telemetry now includes a legal principal variation. An optional
  progress callback reports depth, evaluation, node count, speed, best move, and
  PV after each fully completed iterative-deepening depth.
- An optional `threading.Event` cancels search cooperatively at main and
  quiescence nodes. Cancellation unwinds every in-place move through the existing
  `finally` blocks, retains the last completed iteration for telemetry, and is
  reported separately from a time limit.
- The GUI shows live depth, White-perspective evaluation, and PV. New Game,
  Undo, Resign, and window close signal the active cancellation event and advance
  a generation token. Queued progress and final results from older generations
  are discarded. A replacement search waits for the cancelled worker to finish
  unwinding, preventing overlapping writes to shared search tables. Undo is now
  available while the computer thinks and restores the pending human move.
- The interactive time controls now use 0.25 s for Easy, 1 s for Medium, and
  4 s for Hard. Deep retains the former 16-second search when maximum strength
  matters more than response time. The GUI polls completed search results every
  25 ms instead of 120 ms. Human moves cancel any pending delayed start and
  explicitly flush Tk's pending redraws with `update_idletasks()`. All searches
  start on a cancellable 16 ms timer so the native window system can present
  the board before the search thread competes for Python execution time. An
  idle callback alone could start that thread in the same cycle as the redraw
  and make the human move appear late. Measured move
  application and legal move generation were already below 0.3 ms at the
  sampled maximum, so they remain synchronous.
- The Tk board renderer retains square, coordinate, and piece canvas objects.
  Ordinary redraws update only changed highlights and piece squares instead of
  deleting and recreating the whole board. At the starting position, the old
  path created about 240 canvas objects on every redraw; an unchanged cached
  redraw creates none, while a normal white-pawn move creates only its nine
  outlined glyph objects at the destination.

The complete-search profile is recorded in
`match_results/phase6_profile.json`. On the fixed Sicilian position at depth 4,
the Phase 5 and Phase 6 searches both chose `e1e2`, scored it at 219 cp, and
visited 7,866 nodes. Instrumented time changed from 2.313 s to 1.971 s, a 14.8%
reduction. NNUE prediction accounted for 5.9% after the other work was reduced.
Profiler timings include instrumentation overhead.

The independent three-repeat benchmark is recorded in
`match_results/phase6_search_benchmark.json`:

| Metric | Phase 5 | Phase 6 | Change |
| --- | ---: | ---: | ---: |
| Total nodes | 28,680 | 28,680 | unchanged |
| Median wall-time sum | 4.260 s | 3.895 s | 1.09x faster |

Every benchmark position retained the same move, score, and node count. The
final inference smoke measured 7.07 µs per cached NNUE prediction, 17.42 µs per
make/predict/undo cycle, and 74.72 µs per static evaluation. The paired
`phase6_match_smoke.json` report completed 24 bounded searches per engine with
no invalid games. All four games intentionally ended at the smoke ply limit, so
none of these runtime results establishes an Elo change.

## Phase 7: runtime-aligned validation, rule-50 tablebases, and search reuse

Phase 7 is complete as of 2026-09-18. The isolated pre-change source and
checkpoint are in `baselines/phase7-pre`; their SHA-256 hashes are
`db583165a2e28e6359dd88edf893c8bf63b6dd183f1c3cca52d48c33f2725f9c` and
`eed6b1bbd1ff41ce96c768ee2bd7b585b6c39b7ff66d1317fd43ceb1c085d188`.

- Runtime evaluation and validation now share an explicit `runtime_cp_v1`
  contract. It applies the same raw-NNUE-to-centipawn scale, integer truncation,
  classical/NNUE blend, post-blend endgame technique, and forced dead-draw
  result. Schema-v2 training samples retain the pre-blend classical score,
  post-blend term, and forced result. Older samples are inverted from their
  stored transformed classical target and reported as `legacy_approximation`;
  they are not presented as exact runtime evidence.
- Candidate promotion now requires exact-runtime validation positions when a
  runtime contract is present. The exploratory best blend remains a report;
  changing `eval_blend` still requires an explicit candidate experiment and
  paired-match evidence.
- Syzygy probing follows the installed python-chess 1.11.2 semantics. Cursed
  wins and blessed losses are rule-50 draws. Decisive WDL results require DTZ
  coverage and enough halfmove-clock room to reach a zeroing move. Root choice
  prefers a zeroing move that preserves the result, handles terminal positions,
  and returns to ordinary search if any reachable material table is missing.
- SEE values computed for capture ordering are reused by capture pruning within
  the node. A bounded classical-evaluation cache reuses placement evaluations;
  its key also includes castling and en-passant rights because both affect
  pseudo-legal mobility. A measurement on the depth-4 Italian position found
  1,550 repeated evaluations among 8,295 calls (18.7%), supporting this cache.
- Draw-sensitive TT scores retain the full reversible-history key. A separate
  position-keyed table supplies legal move-ordering hints across transpositions
  without sharing scores. Its depth-preferred entries age by root search.
- Self-play opening selection is deterministic from the unique game seed and
  configurable through `match_openings.txt` and the `SELFPLAY_OPENING_*`
  settings. Repeated positions within a game are omitted by default. Samples
  record their opening and quiet/tactical status; quiet-only filtering is
  available but remains disabled. Exact root tablebase scores now remain
  tablebase training targets instead of becoming classical fallbacks.

Incremental material/PST-only state and a separate pawn cache were not added:
the measured full-classical cache covers those repeated positions without
adding more Board undo state. Staged move generation also remains future work;
legal generation is still 22.6% of the final profiled search and changing its
interface would require a wider legality and cancellation audit.

The final deterministic benchmark is
`match_results/phase7_search_benchmark.json`, comparing the frozen source with
the current source at depth 4 with three repetitions and identical current
weights:

| Metric | Phase 7 baseline | Current | Change |
| --- | ---: | ---: | ---: |
| Total nodes | 24,897 | 24,898 | effectively unchanged |
| Median wall-time sum | 3.473 s | 3.140 s | 1.11x faster |

All four positions retained the same move and score. Position-only hints shifted
34 nodes from the Italian line to the start position, for a net change of one
node. The independent Sicilian profile in `match_results/phase7_profile.json`
retained `e1e2`, 266 cp, and 5,671 nodes; instrumented time fell from 1.301 s to
1.101 s (15.4%). Profile percentages overlap because they are cumulative.
The repeated-position microbenchmark measured static evaluation at 8.35 µs
versus 74.30 µs for the baseline, but that 8.90x figure is a warm-cache
microbenchmark; the whole-search measurements above are the practical result.

The bounded paired pilot in `match_results/phase7_match_pilot.json` used two
color-swapped pairs, equal depth 2, and identical weights. Two games completed:
the candidate scored one win and one loss. Two games reached the 300-ply cap,
there were no invalid games, and only one pair completed, so no confidence
interval or strength conclusion is available. Candidate search used 224,719
nodes and 12.99 s across 505 calls versus 234,228 nodes and 16.30 s for the
baseline; those telemetry totals are not Elo evidence.

An isolated one-batch, 256-position training smoke wrote
`/tmp/chess_phase7_candidate_smoke.pt`. Production checkpoint and replay hashes
remained unchanged. The existing replay supplied 3,173 legacy approximate
validation positions and zero exact-runtime positions; new schema-v2 self-play
data is required before a blend candidate can pass the exact-runtime gate.

## Verification

```sh
python3 -m unittest -v test_chess_nnue
python3 bench_nnue.py
```

The 107-test regression suite checks starting-position perft (8,902 leaves at
depth 3), Kiwipete perft (2,039 at depth 2), promotion perft, tactical exchanges,
mating positions, draw rules, attack maps, search timeouts, and complete board
restoration. Deterministic random move walks, FEN counters, promotion moves,
attack maps, and insufficient-material results are compared with `python-chess`.
Inference is compared against full PyTorch forward passes for both perspectives,
including special moves and lazy updates. Training/checkpoint tests use a
temporary checkpoint and leave the production weights intact.

Phase 2 tests also cover search telemetry, paired statistics with unfinished
game exclusion, deterministic opening selection, and isolated baseline snapshots.
Phase 3 tests simulate a checkpoint write interruption, round-trip optimizer,
scheduler, RNG, seed, journal, and replay metadata, exercise worker refresh, and
verify exact-path script imports. All persistence tests use temporary files.
Phase 4 tests cover target transforms and signs, explicit truncated/aborted game
handling, deterministic game-level splits, validation blend metrics, classical
evaluation isolation, and the validation-plus-match promotion gate.
Phase 5 tests compare incremental and full piece hashes through random moves,
complete undo, castling, en passant, and promotion; compare the direct tactical
generator with filtered legal moves; prove non-check quiescence avoids full move
generation; verify forced-mate PVS parity and activity telemetry; and check the
independently tunable LMR thresholds.
Phase 6 tests compare combined and independent attack/mobility generation across
random positions and castling; validate legal PV progress and cooperative
cancellation; and exercise pre-cancelled searches, live evaluation formatting,
New Game cancellation, Undo during search, and stale queued-result rejection
without requiring a display server. They also verify that the human move is
rendered before AI work is scheduled and keep the interactive timing and result
poll defaults within their responsive bounds. A renderer regression verifies
that unchanged boards reuse every canvas item and normal moves update only the
changed piece objects.

Phase 7 tests cover runtime/validation blend parity including post-blend endgame
terms, legacy validation labeling, the exact-runtime promotion gate, cursed and
blessed Syzygy classes, live halfmove-clock/DTZ handling, terminal tablebase
positions, missing-table fallback, zeroing root moves, SEE reuse, classical
cache reuse, history-safe position hints with depth/age replacement,
deterministic legal opening selection, quiet-position classification, and exact
tablebase training targets.

## Sequential code improvements — 2026-10-24

1. Network initialization now uses a lock and publishes a constructed network
   only after `load()` completes. Concurrent callers cannot receive partially
   loaded weights, and failed initialization can be retried. Verification: 81
   tests passed, including concurrent and failed-load regressions.
2. Search deadlines use `perf_counter()` and begin at search entry. Legal-move
   generation, book lookup, fallback ordering, tablebase lookup, and network
   preparation consume the same budget as iterative deepening. Cancellation is
   checked between preparation steps; an expired preparation budget returns a
   legal fallback with timeout telemetry. Disk/model operations remain
   cooperative and are checked after returning. Verification: 83 tests passed.
3. Main search uses a staged candidate picker: cached move, good captures and
   promotions, quiet moves, then losing captures. It generates later stages only
   when needed and checks legality in the search loop. Quiescence avoids a
   duplicate capture-legality prepass. Null-move pruning checks for stalemate
   before taking a cutoff. Verification: 86 tests passed, including random and
   special-position move-set parity, hint laziness, and losing-capture ordering.
4. `Engine` instances own TT scores, move hints, history, killers, classical
   caches, search locks, and thread-local telemetry. `SearchContext` owns one
   search's deadline/cancellation/counters. GUI windows use their own engine;
   module-level functions retain a default engine for compatibility. Score
   tables are invalidated when network identity, weight revision, or blend
   changes. Benchmark/match resets now clear all search caches. Verification:
   88 tests passed, including concurrent independent engines and cancellation.
   The depth-4 benchmark preserved all Step 3 moves, scores, and 28,697 nodes.
5. Logic is split into explicit modules for configuration, board rules, state,
   network, evaluation, books/parsers, search, training, and terminal UI. The
   original GUI and CLI commands and checkpoint formats remain supported.
   Exact-path imports get isolated package namespaces; freezing and comparison
   tools copy/hash every Python module. Verification: 91 tests passed, including
   frozen imports, source-tamper detection, and spawning a self-play worker.
   A separate smoke check passed with Torch imports disabled. Extraction retained
   all original functions/classes and the same fixed-depth search tree.

The final four-position depth-4 benchmark, with three repetitions and identical
weights, is `match_results/code_improvements_final_benchmark.json`. Compared with
the pre-change source, total nodes changed from 24,898 to 28,697 while measured
wall time was effectively unchanged (2.893 s to 2.887 s). This is approximately
15% higher node throughput on this run, rather than a demonstrated reduction in
whole-search time or a playing-strength conclusion. The module-only comparison
retained the same moves, scores, and node count as the final pre-split engine.

The final paired-match pilot is recorded in
`match_results/code_improvements_final_match.json`: 5 wins, 0 draws, and 3 losses,
with no unfinished or invalid games. Eight games are a pipeline and
limited-sample check; they cannot establish a reliable Elo improvement. CLI
startup, checkpoint loading, resignation, and clean exit also passed a smoke
check. Production checkpoint hashes were unchanged throughout these checks.

The original single-file source and matching checkpoint are preserved under
`baselines/code-improvements-pre/` with a hash manifest. Their source and weight
hashes match the temporary pre-change snapshot used in the final reports.

To compare with an earlier source file using the same current weights:

```sh
python3 bench_nnue.py --baseline /path/to/previous/chess_nnue.py
```

Measured on this machine with the 219-game checkpoint, across three positions
and five repetitions per position:

| Operation | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Cached NNUE prediction | 34.56 μs | 7.14 μs | 4.84× |
| Make move, predict, undo | 37.84 μs | 15.78 μs | 2.40× |
| Static evaluation | 105.16 μs | 75.39 μs | 1.39× |

These are inference benchmarks, not whole-search throughput or Elo measurements.
Search behavior also changed; playing-strength gains require a controlled match.

The bounded Phase 1 run on 2026-09-07 measured 13.93 µs for cached NNUE,
51.44 µs for move/predict/undo, and 174.47 µs for static evaluation. Rule and
history checks add work to search; Phase 1 did not attempt to recover that cost.
These timings are a smoke measurement and do not establish a strength change.

## Non-training capture-exchange optimization — 2026-10-28

The pre-change modular engine and current checkpoint are frozen under
`baselines/nontraining-20261028-pre/`. This change optimizes search execution
without training or modifying the model weights, opening book, or evaluation
formula.

Profiling the depth-4 Italian position found capture-exchange analysis (SEE) at
about 29% of cumulative search time. Its recapture finder scanned every piece
and generated full movement lists. It now inspects pawn/knight/king attacks and
the eight sliding rays toward the exchange square. The geometry is precomputed,
but occupancy is reread for every exchange to expose newly uncovered sliders.
Candidates are ordered by piece value, row, and column to retain the old
equal-value choice. The original king-safety checks still reject pinned
recapturers and unsafe king captures. Each tentative placement is restored in a
`finally` block. SEE also reuses a board-view class definition while creating a
separate local grid/view for each call; it no longer constructs a Python class
for every capture check.

Verification: all 93 tests passed. The added differential regression compares
SEE and recapturer selection against an independent full-board move-generation
oracle on four deterministic random games and special positions covering pins,
king captures, en passant, promotions, equal-value choices, and revealed sliders.
An interrupted legality check must also restore the original board exactly.

`match_results/nontraining_20261028_benchmark.json` compares both engines with the
same checkpoint across four positions at depth 4, with three repetitions. All
moves, scores, and 42,210 total nodes are unchanged. The sum of median search
times fell from 4.084 s to 3.337 s: about 18% less time, or 22% higher throughput.
This provides more search capacity within a move's time budget; these timings
alone do not establish an Elo increase.

The independent complete-search profile is
`match_results/nontraining_20261028_profile.json`. Its instrumented Italian
search retained `d1e2`, -18 cp, and 21,401 nodes. Instrumented time fell from
4.271 s to 3.138 s; profiler overhead makes these separate from benchmark times.
The short color-paired match check is recorded in
`match_results/nontraining_20261028_match.json`: 4 wins, 2 draws, and 2 losses,
with no invalid or unfinished games. Both engines used the same frozen weights.
This eight-game pilot is too small for an Elo conclusion. Production weights
still match the frozen pre-change checkpoint hash.

## Lightweight legality probes — 2026-10-29

The current engine and checkpoint were frozen under
`baselines/legality-20261029-pre/` before this change. This baseline already
includes the earlier capture-exchange optimization.

`legal_moves()`, `legal_tactical_moves()`, and `has_legal_move()` now test ordinary
candidates by temporarily changing only the affected squares. They reuse the
king's location for the generation pass, remove the captured pawn for en
passant, and test a king move at its destination. Promotions need only their
occupancy to test enemy attacks; the selected promoted piece is still created
when the move is played. Every ordinary probe restores placement in a `finally`
block. Castling keeps the existing complete make/unmake path, including its
starting-square and transit-square checks. Lazy history initialization after
`Board.set()` is preserved.

All 97 tests passed. New regressions compare legal move order and membership
against the complete make/unmake path and python-chess across four deterministic
random games and special positions. They also check tactical lists, early-exit
mobility, NNUE accumulator identity, interrupted en-passant restoration, and
history rebuilding after setup edits. Additional perft checks matched the
known totals with exact board restoration: starting position depth 4 (197,281),
Kiwipete depth 3 (97,862), rook/pawn endgame depth 4 (43,238), and promotion-heavy
position depth 3 (9,467).

`match_results/legality_20261029_benchmark.json` records five repetitions at
depth 4 across four positions. Moves, scores, and all 42,210 nodes are identical.
The sum of median times decreased from 3.274 s to 3.118 s, about 4.8% less time
relative to the previous optimized engine. The instrumented Italian profile in
`match_results/legality_20261029_profile.json` reduced complete `make_move()`
calls from 109,002 to 20,199 while retaining the same move, score, and nodes.
Timing improvements provide more search capacity but do not establish an Elo
increase. The production checkpoint's SHA-256 still matches the frozen copy;
no training was performed.

## Lower NNUE blend after missed winning combinations — 2026-10-29

The production checkpoint's `eval_blend` was reduced from 0.438 to 0.20 after
testing the same model parameters at both settings. This changes the blend to
20% NNUE and 80% classical evaluation. Existing post-blend endgame terms retain
their normal effect. The blend is read from checkpoint metadata; the
`NN_BLEND_CAP` configuration constant does not override a saved explicit value.
Running applications must restart to load the new setting.

`match_results/blend20_20261029_match.json` records 20 complete games from ten
opening pairs, with colors reversed and 0.25 seconds per move for both engines.
The 20% candidate scored 17 wins, 2 draws, and 1 loss (90% of available points).
It won all ten games as White and scored 7 wins, 2 draws, and 1 loss as Black.
There were no invalid, unfinished, or forfeited games. Every game was replayed
with python-chess to verify legality and the terminal result; the PGN is
`match_results/blend20_20261029_match.pgn`. This is a short comparison rather
than an established Elo gain, and the setting is recorded as provisional.

The missed-win position from the 4-second Queen's Gambit loss is checked again
in `match_results/blend20_20261029_tactics.json`, along with its color-reversed
equivalent and two mate-in-one controls. At four seconds per move, the 43.8%
baseline chose `Qa5`/`Qa4`, missing the winning `Qxd7+`/`Qxd2+` combination. The
20% candidate found the winning capture in both colors. Both settings passed
the forced-mate controls. The other two earlier diagnostic positions did not
improve merely by lowering the blend, so this does not resolve every tactical
or king-safety mistake.

All 97 regression tests passed after applying the new checkpoint setting. No
training was performed. Model tensors, optimizer, scheduler, saved RNG state,
training counters, and all unrelated checkpoint fields were compared exactly
before and after the atomic replacement. Only `eval_blend` and its evidence
metadata changed. The model-tensor SHA-256 is unchanged:
`1871122b37fec042b44673dacab5bdc6ecd14620d1f3941f540aa7f4b6b4f58a`.
The checkpoint file hash changes because its metadata changes.

The original 43.8% checkpoint remains under
`baselines/white-4s-20261029-current/`; the tested candidate remains under
`baselines/blend20-20261029-candidate/`. Exact adoption details and hashes are in
`match_results/blend20_20261029_applied.json`. The paired comparison, tactical
checks, and guarded metadata-only update have reproducible runner scripts in
`match_results/blend20_20261029_*runner.py` and
`match_results/blend20_20261029_apply.py`.

## Endgame king danger and defensive regression checks — 2026-10-29

The pre-change source and 20% NNUE checkpoint are preserved in
`baselines/rating-blend20-20261029-current/`. The final candidate is preserved in
`baselines/king-safety-active-20261029-candidate/`. Both use checkpoint SHA-256
`63ae4d301b2268b739d4947ed9c9242d280ce4cfecfac2afc815a36a092fe24f`.
No model parameters, blend, training state, book, or search-pruning settings were
changed. `evaluation.py` is the only engine implementation file changed.

Previously `king_safety()` returned zero for every position classified as an
endgame, including all queenless positions. It now retains the established
middlegame calculation and adds material-aware endgame scoring:

- Background shelter/exposure fades quadratically as enemy attacking material
  disappears. Pawn-only endings retain active-king incentives, and ordinary
  checks from a distant lone rook do not create a large safety penalty.
- Multiple officers attacking the king ring, or an officer supported by a
  nearby king, create bounded coordinated-attack pressure.
- Checking destinations are estimated from the existing attack lists and
  precomputed slider/knight geometry. Blockers and defended destinations are
  respected. This bounded check-pressure term requires heavier attacking
  material; it is a heuristic, not a legal-move or mate proof.
- The evaluator reuses its pawn-file counts and attack maps rather than
  repeating those board scans for each king.

Ten new unit checks cover queenless rook/bishop attacks, material tapering,
coordinated attacks, color symmetry, reused attack data, preserved middlegame
calibration, pawn-only and lone-rook activity controls, safe checking squares,
and missing-king setup handling.

The pruning audit is recorded in
`match_results/king_safety_20261029_pruning_audit.json`. At four seconds, some
disabled-pruning configurations picked better defenses, but they completed
different depths. The controlled comparison in
`match_results/king_safety_20261029_pruning_fixed_depth.json` found that disabling
futility pruning or LMR individually did not change the bad choice at matched
depths 6 and 7. Those results do not justify globally removing those rules, so
search pruning remains unchanged. Cold FEN searches also did not reproduce the
original live game's `Nxd5` error; earlier search history can change ordering
and selective-search outcomes.

`bench_tactics.py` and `test_positions/tactical_regressions.json` provide a
repeatable four-second regression suite with mirrored colors. The baseline
passed 6/8 cases; the final candidate passed 8/8, including avoiding the
recorded rook move that allowed a mating attack. These avoidance cases do not
prove that the alternative is optimal or that an already-losing position can
be saved. The report is `match_results/king_safety_20261029_active_tactics.json`.

Two broader prototypes were not selected. Their 20-game reports are
`king_safety_20261029_match.json` (8 wins, 3 draws, 9 losses) and
`king_safety_20261029_endgame_match.json` (9 wins, 1 draw, 10 losses), under
`match_results/`. The final version preserves middlegame calibration and limits
routine-check penalties after the active-king control exposed that problem.
The final paired comparison uses a different opening shuffle, with identical
checkpoints and time controls for both engines. Its report is
`match_results/king_safety_20261029_active_match.json`. All short matches remain
limited-sample evidence rather than Elo calibration.

Final verification: all 107 unit tests passed. The 20-game final comparison
scored 10 wins, 2 draws, and 8 losses (55%), with no invalid, unfinished, or
forfeited games. Every game was independently replayed to check legality and
the terminal result; the PGN is
`match_results/king_safety_20261029_active_match.pgn`. The paired score interval
is wide (37.5%–72.5%), so this does not establish an Elo gain. The final source
and production checkpoint match the frozen candidate exactly. Details are in
`match_results/king_safety_20261029_verification.json`.

The final matched-depth replay is
`match_results/king_safety_20261029_active_fixed_depth.json`. At depth 6 the
recorded queenless position selects `Rb8` instead of the baseline's `Rb7`.
Reference analysis still finds mate in the already-losing position; avoiding
the recorded line does not save the game. The separate depth-7 position still
selects `Rd2`, which remains a known defensive error needing further work.

## Forced-mate search — 2026-12-16

At depth 3, the engine searches quiet root moves at full depth in endgames.
A reduction can otherwise leave the final, non-capturing mating move outside
the search horizon, and futility pruning can skip the first move. At the same
depth, a winning mate score also prevents root reductions so that the engine
can find a faster mate in positions with more material. Mate-distance bounds
avoid searching branches that cannot improve the result. Timed searches
return immediately after completing an iteration that proves mate in one.

| Depth-3 test | Previous search | Current search |
| --- | ---: | ---: |
| Generated quiet mate-in-two puzzles | 9/80 | 80/80 |
| Mate-in-two positions from recorded games | 46/60 | 60/60 |

The recorded set comes from the closing moves of archived PGNs. Python-chess
checks every legal reply for the mating continuations. The comparison uses
the same checkpoint for both engines with book and tablebases disabled.
At depth 4, 17 sampled endgames without a baseline mate score required 13%
more nodes. These tests measure shallow mate finding and its search cost.

All 111 unit tests and the eight existing timed tactical checks passed.
Run `python3 -B engine_review/compare.py` to reproduce the depth comparison.
