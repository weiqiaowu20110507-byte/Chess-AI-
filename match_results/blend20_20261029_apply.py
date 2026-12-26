"""Apply the tested blend by changing checkpoint metadata only."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import chess_nnue as engine
import match_nnue as harness
from engine_sources import source_manifest


def identical(left, right):
    if isinstance(left, engine.torch.Tensor):
        return isinstance(right, engine.torch.Tensor) and engine.torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(identical(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            identical(a, b) for a, b in zip(left, right))
    if isinstance(left, engine.np.ndarray):
        return engine.np.array_equal(left, right)
    return left == right


def model_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def main():
    match_path = PROJECT / 'match_results/blend20_20261029_match.json'
    tactics_path = PROJECT / 'match_results/blend20_20261029_tactics.json'
    match = json.loads(match_path.read_text())
    tactics = json.loads(tactics_path.read_text())
    baseline = match['engines']['baseline']
    candidate = match['engines']['candidate']
    production = PROJECT / 'chess_nnue_weights.pt'
    before_sha = harness.sha256(production)
    if before_sha != baseline['checkpoint_sha256']:
        raise RuntimeError('Production checkpoint changed during testing; refusing to replace newer weights.')
    assert match['summary']['scored_games'] == 20
    assert match['summary']['candidate_score'] > 0.5
    assert match['summary']['unfinished_games'] == match['summary']['invalid_games'] == 0
    assert all(row['passed'] for row in tactics['rows'] if row['engine'] == 'candidate')
    assert len([row for row in tactics['rows'] if row['engine'] == 'candidate']) == 4
    assert baseline['source_files'] == candidate['source_files'] == source_manifest(PROJECT / 'chess_nnue.py')
    for item in (baseline, candidate):
        harness.verify_frozen_manifest(Path(item['source_path']), Path(item['checkpoint_path']))
    previous = engine.torch.load(production, map_location='cpu', weights_only=False)
    tested = engine.torch.load(candidate['checkpoint_path'], map_location='cpu', weights_only=False)
    assert previous.keys() == tested.keys()
    assert previous['metadata']['eval_blend'] == 0.438
    assert tested['metadata']['eval_blend'] == 0.2
    for key in previous:
        if key != 'metadata':
            assert identical(previous[key], tested[key]), key
    metadata = dict(previous['metadata'])
    metadata['eval_blend'] = 0.2
    metadata['eval_blend_evidence'] = {
        'kind': 'paired_match_provisional',
        'applied_at_utc': datetime.now(timezone.utc).isoformat(),
        'baseline_blend': 0.438, 'selected_blend': 0.2,
        'baseline_checkpoint_sha256': before_sha,
        'tested_candidate_checkpoint_sha256': candidate['checkpoint_sha256'],
        'model_tensor_sha256': model_digest(previous['model']),
        'match_report': str(match_path.relative_to(PROJECT)),
        'match_report_sha256': harness.sha256(match_path),
        'match_games': match['summary']['scored_games'],
        'match_movetime_seconds': match['configuration']['movetime_seconds'],
        'match_wins': match['summary']['candidate_wins'],
        'match_draws': match['summary']['draws'],
        'match_losses': match['summary']['candidate_losses'],
        'match_score': match['summary']['candidate_score'],
        'tactics_report': str(tactics_path.relative_to(PROJECT)),
        'tactics_report_sha256': harness.sha256(tactics_path),
        'tactical_movetime_seconds': tactics['movetime_seconds'],
        'training_batches': 0, 'pending_match_confirmation': False,
        'strength_established': False,
        'limitation': 'Short same-model match and four tactical checks; not an Elo calibration.',
    }
    updated = dict(previous)
    updated['metadata'] = metadata
    stage = production.with_name(f'.blend20-{uuid.uuid4().hex}.pt')
    try:
        engine._atomic_torch_save(updated, str(stage))
        reloaded = engine.torch.load(stage, map_location='cpu', weights_only=False)
        for key in previous:
            if key != 'metadata':
                assert identical(previous[key], reloaded[key]), key
        for key in previous['metadata']:
            if key not in ('eval_blend', 'eval_blend_evidence'):
                assert identical(previous['metadata'][key], reloaded['metadata'][key]), key
        if harness.sha256(production) != before_sha:
            raise RuntimeError('Production changed before replacement; newer checkpoint retained.')
        os.replace(stage, production)
        engine._fsync_parent(str(production))
    finally:
        if stage.exists():
            stage.unlink()
    net = engine._get_net()
    assert net.eval_blend == 0.2 and net.last_load_error is None
    result = {
        'production_checkpoint': str(production),
        'previous_checkpoint_sha256': before_sha,
        'new_checkpoint_sha256': harness.sha256(production),
        'previous_checkpoint_backup': baseline['checkpoint_path'],
        'model_tensor_sha256': model_digest(reloaded['model']),
        'previous_model_tensor_sha256': model_digest(previous['model']),
        'unchanged': ['model', 'optimizer', 'scheduler', 'RNG state', 'training counters'],
        'eval_blend': net.eval_blend, 'evidence': metadata['eval_blend_evidence'],
    }
    harness.write_json_atomic(PROJECT / 'match_results/blend20_20261029_applied.json', result)
    print('Applied NNUE blend 0.438 -> 0.2; fresh runtime load verified.')
    print('Model, optimizer, scheduler, RNG state, and training counters are identical.')
    print('Previous checkpoint retained at:', baseline['checkpoint_path'])


if __name__ == '__main__':
    main()
