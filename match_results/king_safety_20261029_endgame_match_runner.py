"""Compare the king-safety candidate with the prior 20% blend engine."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import match_nnue as match
from engine_sources import source_manifest

original_play_game = match.play_game
completed = []


def monitored_game(*args, **kwargs):
    game = original_play_game(*args, **kwargs)
    completed.append(game)
    scores = [item['candidate_score'] for item in completed if item['candidate_score'] is not None]
    result = {1.0: 'win', 0.5: 'draw', 0.0: 'loss'}.get(game['candidate_score'], game['status'])
    print(f"Completed {len(completed)}/20: candidate {game['candidate_color']} {result}; "
          f"{game['termination']}; W-D-L {scores.count(1.0)}-{scores.count(0.5)}-{scores.count(0.0)}",
          flush=True)
    match.write_json_atomic(PROJECT / 'match_results/king_safety_20261029_endgame_match_progress.json',
                            {'completed_games': len(completed), 'games': completed})
    return game


if __name__ == '__main__':
    candidate = PROJECT / 'baselines/king-safety-endgame-20261029-candidate/chess_nnue.py'
    baseline = PROJECT / 'baselines/rating-blend20-20261029-current/chess_nnue.py'
    assert match.sha256(candidate.with_name('chess_nnue_weights.pt')) == match.sha256(baseline.with_name('chess_nnue_weights.pt'))
    current_manifest, previous_manifest = source_manifest(candidate), source_manifest(baseline)
    changed = [path for path in current_manifest if current_manifest[path] != previous_manifest[path]]
    assert changed == ['chess_engine/evaluation.py'], changed
    print('Verified identical checkpoints; evaluation.py is the only engine source change.', flush=True)
    match.play_game = monitored_game
    sys.argv = [str(PROJECT / 'match_nnue.py'), '--candidate', str(candidate), '--baseline', str(baseline),
                '--pairs', '10', '--movetime', '0.25', '--max-plies', '600', '--seed', '20261029',
                '--label', 'endgame-king-safety-preserve-middlegame',
                '--output', str(PROJECT / 'match_results/king_safety_20261029_endgame_match.json')]
    match.main()
