# Chess engine algorithm review

16 December 2026 · Python 3.14.6 · 663-game checkpoint · 20% NNUE

The live engine includes the forced-mate search changes. The evaluation
patch remains a separate proposal. This review uses the 20% NNUE blend.

## 1. Give quiet mating moves enough depth

In [kingside case 07](quiet_mates.json) White has a unique mate in two.

```text
5k2/8/4K3/6Q1/2p2p2/8/2P5/8 w - - 0 1
```

**1.Qg6!** leaves Black only **1…c3** or **1…f3**. Both allow **2.Qf7#**.
The baseline plays **1.Qxf4+** at depth 3 and needs depth 4 to find the mate.
The live engine finds it at depth 3.

At [search.py lines 481–530](../chess_engine/search.py#L481), late-move
reduction can shorten a quiet move's search by one ply. The final queen move
then falls to [quiescence](../chess_engine/search.py#L276), which considers
captures and promotions when the moving side is out of check. The reduced
score can fail to trigger a full-depth retry. Futility pruning can also skip
the first move entirely.

The search protects root moves from both shortcuts at depth 3 in positions
the engine classifies as endgames. On the first 40 cases, protecting against
reductions alone found 39. Protecting against futility too found the last one,
**Qa7** in kingside case 16. Mate-distance bounds stop branches that cannot
improve the result. At root depth 3, once the search has a winning mate
score, quiet alternatives receive full depth so they can still reveal a
faster mate.
On the existing back-rank test, timed search returned a proven mate in one
in about 2 ms instead of spending all 4 seconds. Fixed-depth requests still
run to the requested depth.

| Test | Baseline | Initial search patch |
| --- | ---: | ---: |
| Kingside mate in two, depth 3 | 3/40 | 40/40 |
| Second set, queenside mate in two, depth 3 | 6/40 | 40/40 |
| Search nodes over those 80 puzzles | 153,415 | 132,733 |
| Existing tactical checks, 4 seconds per move | 8/8 | 8/8 |
| Nodes in 19 recorded endgames, depth 4 | 82,960 | 79,371 |
| Same sample excluding two with mate scores | 59,110 | 66,869 |

**Cost and limits.** The 17 positions without a mate score cost 13.1% more
nodes. Three moves changed, and their quality is unverified. Savings in two
mating positions outweighed that increase overall. The puzzles are synthetic,
White to move, with a unique quiet first move and a nearby attacking king.
The first set informed the change. The second was generated afterward.
Missing the fastest mate can still leave a winning position. These results
do not measure Elo or performance at longer time controls.

## 2. Fix the static evaluator before retuning NNUE

[evaluation.patch](evaluation.patch) addresses two scoring errors.

- [Hanging pieces](../chess_engine/evaluation.py#L224) include an undefended
  king in check, subtracting half its 20,000-centipawn value. In
  `4k3/8/8/8/8/8/4R3/4K3 b - - 2 1` the blended White score falls from
  +8,510 to +510 cp after excluding the king. Search normally examines
  evasions before evaluating, so the main effect is on static scores and
  stored validation data.
- [Knight outposts](../chess_engine/evaluation.py#L567) look for the enemy
  pawn on the wrong rank. A black pawn on f6 attacks a white knight on e5.
  A pawn on f4 does not. Correcting the direction removes a misplaced 20 cp
  bonus and works symmetrically for Black.

I reconstructed placement from both NNUE feature lists for 3,559 held-out
positions with saved classical components across 29 games. The king penalty
affected 225 positions. The outpost correction changed the net score in 169.
Adjusting just these two terms in the stored scores lowered estimated
mean squared error against the same training targets from 0.3213 to 0.2708
at the current blend. The sample includes positions in check and 353 feature
sets also seen in training, counting each validation occurrence. Replay
does not encode all castling and en passant rights, so the estimate preserves
the other stored terms. [Validation](../chess_engine/network.py#L868) reuses
those scores. Version or refresh them when the evaluator changes.

## 3. Follow up on defense, speed and testing

- **Defense.** The [recorded move 42 error](../match_results/main_gap_20261029_diagnostic.json)
  remains. At depth 7 the live engine and search patch both chose **Rd2**
  at 0 cp. The saved reference prefers **Kf1**. Testing 0%, 10%, 20% and 30%
  NNUE found no Kf1. Add this position and its mirror to a defensive suite.
  Compare the replies after both moves at matched depth before tuning king safety.
- **Draw decisions.** The [current policy](../chess_engine/search.py#L618)
  always claims a draw when available. In
  `6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 100 51` it returns no move with
  **Rd8#** available. Treat a claim as an optional zero-score action and
  keep searching for a win. Preserve automatic draws. The GUI, CLI, self-play
  and match harness also decide claims before search, so this change needs
  coordinated tests across those callers.
- **Speed.** A depth-4 Italian profile spent 62% of cumulative time evaluating,
  including 9.8% in NNUE prediction. In a separate prototype I deferred static
  evaluation until a move could be pruned, deferred the null-move material scan,
  removed a repeated king check already performed by [make_move](../chess_engine/board.py#L557),
  and avoided allocating a default list on every [table lookup](../chess_engine/board.py#L18).
  Across six alternating runs per opening, the sum of four median search times
  fell from 1.458 s to 1.367 s with the same moves, scores and 19,824 nodes.
  This prototype is separate from both patches.
- **Tablebase comparisons.** In one process, the first exact-path engine opened
  Syzygy and the second silently returned `False`. [The loader](../chess_engine/evaluation.py#L60)
  removes `chess` from the module cache while leaving `chess.syzygy` cached.
  Reuse the imported package and verify that both engines can probe the same
  known win before a tablebase-enabled match. This review disabled tablebases.
- **Manual setup.** [reset_history](../chess_engine/board.py#L159) rebuilds the
  hash but retains the NNUE accumulator. After evaluating the start position
  and directly removing White's queen, reset left the neural score at +82 cp
  versus +35 cp after rebuilding. Use `Board.set()` for edits. Invalidate the
  accumulator on setup resets while preserving it for search null moves.

## Reproduce the comparison

From the project root, run the comparison between the archived October
source and the live engine. The script verifies mating moves and all legal
replies with python-chess.

```sh
python3 -B engine_review/compare.py
```

Both engines load the same checkpoint, disable book and tablebases, and clear
search state before every position. The game sample uses the middle eligible
position per game from the [October match](../match_results/king_safety_20261029_active_match.pgn).
The original suite passed 107 tests. Both initial patches together passed
112 tests in an isolated copy. The deployed search has its own test results
in [ENGINE_NOTES.md](../ENGINE_NOTES.md).

Checkpoint SHA-256 `e17aff69d325e0aa7f5491db52a76e64bc3cde99c4e7432df1d75faf6629aa27`
