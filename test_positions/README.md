# Tactical regression positions

Run the current engine at four seconds per position:

```sh
python3 bench_tactics.py --json match_results/tactics.json
```

Compare it with a frozen engine:

```sh
python3 bench_tactics.py \
  --baseline baselines/rating-blend20-20261029-current/chess_nnue.py \
  --movetime 4 --json match_results/tactics_comparison.json
```

For a controlled depth comparison, supply `--depth 6 --movetime 60`. The time
limit still applies; check `completed_depth` in the report. Opening books and
tablebases are disabled, and search state resets between positions.

Each JSON entry has a standard FEN and either `best_moves` (accepted UCI moves)
or `avoid_moves` (recorded mistakes). Setting `mirror` to true also tests the
position with colors and ranks reversed. Add cases from actual missed wins or
defensive errors, with an independently checked reason for the criterion.

An `avoid_moves` check proves only that the recorded mistake was avoided; it
does not prove that the chosen alternative wins or is optimal. Some positions
are already losing. These tests use cold FEN positions and do not recreate the
earlier moves' search tables or history heuristics from the original game.

The benchmark checks move legality and exact restoration of position rights
and repetition history. It returns a nonzero exit status if a current-engine
case fails. Its results are tactical regressions, not rating evidence.
