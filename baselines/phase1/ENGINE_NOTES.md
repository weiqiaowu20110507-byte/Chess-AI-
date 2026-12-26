# NNUE engine changes

The desktop GUI imports `chess_nnue.py`, so these changes apply when you restart it:

```sh
python3 chess_GUI_nnue.py
```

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

When editing a board manually, use `Board.set()` so its accumulator is invalidated.
Direct writes to `board.grid` after evaluation bypass that invalidation. Internal
move generation uses `make_move()` / `unmake_move()` to maintain cache state.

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

## Verification

```sh
python3 -m unittest -v test_chess_nnue
python3 bench_nnue.py
```

The 33-test regression suite checks starting-position perft (8,902 leaves at
depth 3), Kiwipete perft (2,039 at depth 2), promotion perft, tactical exchanges,
mating positions, draw rules, attack maps, search timeouts, and complete board
restoration. Deterministic random move walks, FEN counters, promotion moves,
attack maps, and insufficient-material results are compared with `python-chess`.
Inference is compared against full PyTorch forward passes for both perspectives,
including special moves and lazy updates. Training/checkpoint tests use a
temporary checkpoint and leave the production weights intact.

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
