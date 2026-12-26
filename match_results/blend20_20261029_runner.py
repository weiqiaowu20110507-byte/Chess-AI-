"""Run the paired blend comparison with per-game progress records."""
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import match_nnue as match

original_play_game = match.play_game
completed = []


def monitored_game(*args, **kwargs):
    game = original_play_game(*args, **kwargs)
    completed.append(game)
    score = game['candidate_score']
    result = {1.0: 'win', 0.5: 'draw', 0.0: 'loss'}.get(score, game['status'])
    scored = [item['candidate_score'] for item in completed if item['candidate_score'] is not None]
    print(f"Completed {len(completed)}/20: candidate {game['candidate_color']} {result}; "
          f"{game['termination']}; running W-D-L "
          f"{scored.count(1.0)}-{scored.count(0.5)}-{scored.count(0.0)}", flush=True)
    match.write_json_atomic(PROJECT / 'match_results/blend20_20261029_progress.json',
                            {'completed_games': len(completed), 'games': completed})
    return game


if __name__ == '__main__':
    match.play_game = monitored_game
    sys.argv = [str(PROJECT / 'match_nnue.py'),
                '--candidate', str(PROJECT / 'baselines/blend20-20261029-candidate/chess_nnue.py'),
                '--baseline', str(PROJECT / 'baselines/white-4s-20261029-current/chess_nnue.py'),
                '--pairs', '10', '--movetime', '0.25', '--max-plies', '600',
                '--seed', '20261029', '--label', 'blend20-vs-43.8-same-model',
                '--output', str(PROJECT / 'match_results/blend20_20261029_match.json')]
    match.main()
