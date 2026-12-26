# Engine code layout

Run the existing entry points from the project directory:

```sh
python3 chess_GUI_nnue.py
python3 chess_nnue.py
python3 chess_nnue.py --train
python3 -m unittest -q test_chess_nnue
```

| File | Responsibility |
| --- | --- |
| `config.py` | Tunable settings, piece values, tables, and data-file paths |
| `board.py` | Pieces, moves, make/undo, hashing, repetition, and draw rules |
| `state.py` | Independent `Engine` instances and per-search context |
| `network.py` | NNUE encoding/inference, training batches, checkpoints, replay, validation |
| `evaluation.py` | Classical evaluation, capture exchanges, and tablebases |
| `book.py` | Opening book and UCI/SAN/PGN parsers |
| `search.py` | Staged move picker, search, pruning, time limits, and telemetry |
| `training.py` | Self-play workers, training orchestration, and PGN import |
| `cli.py` | Terminal interface and command dispatch |
| `_dependencies.py` | Dependencies and numeric-library thread limits |

`chess_nnue.py` preserves the previous API, including runtime setting overrides
used by the benchmark and training tools. New implementation code should use
explicit imports from the modules above. Engine settings now live in `config.py`.
Weights, replay data, opening book, and tablebases stay in the project directory;
existing checkpoints need no conversion or retraining.

The production checkpoint currently stores an NNUE blend of `0.20`: 20% neural
evaluation and 80% classical evaluation, followed by the existing endgame terms.
This value is checkpoint metadata (`eval_blend`); changing `NN_BLEND_CAP` does
not override an explicitly saved blend. Restart running GUI/CLI processes after
updating the checkpoint so their cached network loads the new setting.

Each GUI window owns an `Engine`. For other callers:

```python
import chess_nnue as chess

computer = chess.Engine()
move, info = computer.best_move_id(
    chess.Board(), 'w', time_limit=1.0, return_info=True)
```

Independent engines own separate search tables, heuristics, and evaluation
caches. They share the lazily loaded read-only network unless a network is
supplied explicitly. Calls on one instance are serialized. Search telemetry is
available on the calling thread through `computer.last_search_info()`.
Use `computer.reset_search()` between independent games.

The staged picker yields movement candidates, including candidates that leave
the king attacked. Its caller must use `make_move()` and undo successful moves
before advancing the iterator. `legal_moves()` remains the public legal-list API.
Legal-list and mobility probes test ordinary candidates using temporary square
changes, restoring them without updating search history or NNUE state. Castling
uses the full move-validation path. Actual search moves still use make/unmake.

Classical king safety retains the existing middlegame scoring and evaluates
endgame danger according to the enemy's remaining pieces. Background exposure
fades with material, while coordinated attacks and safe checking maneuvers by
heavier material still count without queens. Pawn-only activity and quiet rook
endings have regression controls so routine checks do not dominate king activity.

Run `python3 bench_tactics.py` to replay the missed-win and defensive regression
positions in both colors. See `test_positions/README.md` for baseline comparisons
and adding positions. These are cold-position regression checks, not Elo tests.

The compatibility entry point loads a separate package namespace for each
exact-path benchmark/match import. Frozen snapshots include all package source
files, and manifests verify their hashes as well as the entry point and weights.
