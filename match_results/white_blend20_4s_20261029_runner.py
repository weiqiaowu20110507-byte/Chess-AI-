"""Repeat the prior two-game rating reference with the deployed 20% blend."""
import importlib.util
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from engine_sources import source_manifest
from match_nnue import sha256, write_json_atomic

BASE_RUNNER = PROJECT / 'match_results/white_4s_20261029_runner.py'
spec = importlib.util.spec_from_file_location('_white_blend20_rating_base', BASE_RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.SOURCE = PROJECT / 'baselines/rating-blend20-20261029-current/chess_nnue.py'
runner.OUTPUT = PROJECT / 'match_results/white_blend20_4s_20261029_stockfish1600.json'
runner.PGN = runner.OUTPUT.with_suffix('.pgn')

original_warm = runner.harness.warm_engine


def checked_warm(module):
    games = original_warm(module)
    assert module._get_net().eval_blend == 0.2
    print('Verified updated engine: 20% NNUE blend; identical 4s/side conditions.', flush=True)
    return games


if __name__ == '__main__':
    runner.harness.warm_engine = checked_warm
    runner.main()
    report = json.loads(runner.OUTPUT.read_text())
    report['candidate']['eval_blend'] = 0.2
    report['comparison_reference'] = 'match_results/white_4s_20261029_stockfish1600.json'
    report['harness'] = {
        'wrapper': str(Path(__file__).resolve()), 'wrapper_sha256': sha256(Path(__file__)),
        'base_runner': str(BASE_RUNNER), 'base_runner_sha256': sha256(BASE_RUNNER),
    }
    report['production_matches_tested_snapshot_after_match'] = {
        'source': source_manifest(PROJECT / 'chess_nnue.py') == report['candidate']['source_files'],
        'checkpoint': sha256(PROJECT / 'chess_nnue_weights.pt') == report['candidate']['checkpoint_sha256'],
    }
    write_json_atomic(runner.OUTPUT, report)
