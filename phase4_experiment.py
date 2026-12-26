"""Compare NNUE training candidates with game-split validation and match evidence.

This command never changes the production checkpoint or replay buffer. It reads
candidate and baseline checkpoints, evaluates metadata-rich replay games, folds
in a JSON report from match_nnue.py, and writes an atomic decision report.

Example:
    python3 phase4_experiment.py \
      --candidate-weights /tmp/candidate.pt \
      --match-report match_results/candidate_match.json \
      --output match_results/candidate_phase4.json
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

import chess_nnue as engine


PROJECT = Path(__file__).resolve().parent
DEFAULT_CANDIDATE = PROJECT / 'chess_nnue_weights.pt'
DEFAULT_BASELINE = PROJECT / 'baselines' / 'phase1' / 'chess_nnue_weights.pt'
DEFAULT_REPLAY = PROJECT / 'chess_nnue_replay.pkl'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path, payload):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        engine._fsync_parent(os.fspath(path))
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_net(path):
    net = engine.ChessNet()
    if not net.load(path, load_optimizer=False):
        raise ValueError(f'cannot load checkpoint {path}: {net.last_load_error}')
    return net


def load_replay(path):
    replay = engine.ReplayBuffer()
    if not replay.load(path):
        raise ValueError(f'cannot load replay {path}: {replay.last_load_error}')
    return replay


def train_candidate_checkpoint(source_path, output_path, replay,
                               outcome_weight=engine.TRAIN_OUTCOME_WEIGHT,
                               batches=1, batch_size=1024,
                               split_seed=engine.VALIDATION_SPLIT_SEED,
                               validation_fraction=engine.VALIDATION_FRACTION,
                               eval_blend=None):
    """Create an isolated candidate, optionally training and changing its blend."""
    source_path = Path(source_path).resolve()
    output_path = Path(output_path).resolve()
    if source_path == output_path:
        raise ValueError('candidate output must differ from its source checkpoint')
    protected = {DEFAULT_CANDIDATE.resolve(), DEFAULT_BASELINE.resolve()}
    if output_path in protected or DEFAULT_BASELINE.parent.resolve() in output_path.parents:
        raise ValueError('candidate output cannot overwrite production or frozen baseline files')
    net = engine.ChessNet()
    if not net.load(source_path):
        raise ValueError(f'cannot load checkpoint {source_path}: {net.last_load_error}')
    train, _, _ = replay.split(validation_fraction, split_seed)
    if batches and len(train) < 256:
        raise ValueError(f'candidate training needs at least 256 training positions; got {len(train)}')
    net.target_outcome_weight = float(outcome_weight)
    if eval_blend is not None:
        net.eval_blend = float(eval_blend)
        net.eval_blend_evidence = {
            'kind': 'phase4_candidate_experiment',
            'validation_split_seed': int(split_seed),
            'pending_match_confirmation': True,
        }
    rng = engine.np.random.default_rng(split_seed)
    for _ in range(int(batches)):
        indices = rng.choice(len(train), min(int(batch_size), len(train)), replace=False)
        net.batch_train([train[int(index)] for index in indices])
    net.last_validation = engine.validation_report(
        net, replay, outcome_weight=outcome_weight,
        validation_fraction=validation_fraction, split_seed=split_seed)
    net.save(output_path, extra_metadata={
        'experiment': 'phase4_training_candidate',
        'source_checkpoint': str(source_path),
        'source_checkpoint_sha256': sha256(source_path),
        'training_batches': int(batches),
        'training_batch_size': int(batch_size),
        'training_split_seed': int(split_seed),
        'validation_fraction': float(validation_fraction),
        'outcome_weight': float(outcome_weight),
        'eval_blend': float(net.eval_blend),
    })
    return output_path


def match_evidence(path):
    if path is None:
        return None
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding='utf-8'))
    summary = payload.get('summary', {})
    return {
        'path': str(path),
        'sha256': sha256(path),
        'test_kind': payload.get('test_kind'),
        'candidate_checkpoint_sha256': (
            payload.get('engines', {}).get('candidate', {}).get('checkpoint_sha256')),
        'baseline_checkpoint_sha256': (
            payload.get('engines', {}).get('baseline', {}).get('checkpoint_sha256')),
        'completed_pairs': int(summary.get('completed_pairs_for_ci', 0)),
        'candidate_score': summary.get('candidate_score'),
        'candidate_score_95ci_paired': summary.get('candidate_score_95ci_paired'),
        'elo_estimate': summary.get('elo_estimate'),
        'likelihood_of_superiority': summary.get('likelihood_of_superiority'),
        'candidate_wins': int(summary.get('candidate_wins', 0)),
        'draws': int(summary.get('draws', 0)),
        'candidate_losses': int(summary.get('candidate_losses', 0)),
        'unfinished_games': int(summary.get('unfinished_games', 0)),
        'invalid_games': int(summary.get('invalid_games', 0)),
    }


def decide_candidate(candidate_validation, baseline_validation, match,
                     candidate_sha256=None, baseline_sha256=None,
                     min_validation_positions=1000, min_completed_pairs=50,
                     minimum_relative_mse_gain=0.005):
    """Require both held-out improvement and a positive paired-match interval."""
    reasons = []
    candidate_best = candidate_validation.get('best_blend')
    baseline_best = baseline_validation.get('best_blend')
    candidate_tested = candidate_validation.get('current_blend_metrics')
    baseline_tested = baseline_validation.get('current_blend_metrics')
    runtime_contract = candidate_validation.get('evaluation_contract') == 'runtime_cp_v1'
    validation_positions = (
        candidate_validation.get('exact_runtime_positions', 0)
        if runtime_contract else
        candidate_validation.get('evaluated_validation_positions', 0))
    if validation_positions < min_validation_positions:
        label = 'exact runtime positions' if runtime_contract else 'positions'
        reasons.append(
            f'validation has {validation_positions} {label}; '
            f'{min_validation_positions} required')
    if runtime_contract and baseline_validation.get(
            'evaluation_contract') == 'runtime_cp_v1':
        baseline_exact = baseline_validation.get('exact_runtime_positions', 0)
        if baseline_exact < min_validation_positions:
            reasons.append(
                f'baseline validation has {baseline_exact} exact runtime positions; '
                f'{min_validation_positions} required')
    if candidate_tested is None or baseline_tested is None:
        reasons.append('validation lacks classical targets needed for blend comparison')
        relative_gain = None
    else:
        baseline_mse = baseline_tested['mse']
        candidate_mse = candidate_tested['mse']
        relative_gain = ((baseline_mse - candidate_mse) / baseline_mse
                         if baseline_mse and math.isfinite(baseline_mse) else None)
        if relative_gain is None or relative_gain < minimum_relative_mse_gain:
            shown = 'n/a' if relative_gain is None else f'{relative_gain * 100:.3f}%'
            reasons.append(
                f'validation MSE gain is {shown}; '
                f'{minimum_relative_mse_gain * 100:.3f}% required')

    if match is None:
        reasons.append('no paired-match report supplied')
    else:
        if match['completed_pairs'] < min_completed_pairs:
            reasons.append(
                f"match has {match['completed_pairs']} completed pairs; "
                f'{min_completed_pairs} required')
        interval = match.get('candidate_score_95ci_paired')
        if not interval or interval[0] <= 0.5:
            reasons.append('paired 95% score interval does not exclude 50%')
        if (candidate_sha256 and match.get('candidate_checkpoint_sha256')
                and candidate_sha256 != match['candidate_checkpoint_sha256']):
            reasons.append('match candidate checkpoint hash does not match this candidate')
        if (baseline_sha256 and match.get('baseline_checkpoint_sha256')
                and baseline_sha256 != match['baseline_checkpoint_sha256']):
            reasons.append('match baseline checkpoint hash does not match this baseline')

    promote = not reasons
    return {
        'decision': 'promote_candidate' if promote else 'retain_baseline',
        'recommended_eval_blend': (
            candidate_validation.get('current_blend') if promote else None),
        'candidate_tested_validation_mse': (
            candidate_tested['mse'] if candidate_tested else None),
        'baseline_tested_validation_mse': (
            baseline_tested['mse'] if baseline_tested else None),
        'candidate_best_validation_blend': (
            candidate_best['blend'] if candidate_best else None),
        'baseline_best_validation_blend': baseline_best['blend'] if baseline_best else None,
        'relative_validation_mse_gain': relative_gain,
        'requirements': {
            'minimum_validation_positions': int(min_validation_positions),
            'minimum_completed_pairs': int(min_completed_pairs),
            'minimum_relative_mse_gain': float(minimum_relative_mse_gain),
            'paired_score_95ci_lower_bound_above': 0.5,
        },
        'reasons': reasons,
    }


def build_report(candidate_path, baseline_path, replay_path, match_path=None,
                 outcome_weight=engine.TRAIN_OUTCOME_WEIGHT,
                 validation_fraction=engine.VALIDATION_FRACTION,
                 split_seed=engine.VALIDATION_SPLIT_SEED,
                 max_validation=engine.VALIDATION_MAX_SAMPLES,
                 blend_grid=None, min_validation_positions=1000,
                 min_completed_pairs=50, minimum_relative_mse_gain=0.005):
    candidate_path = Path(candidate_path).resolve()
    baseline_path = Path(baseline_path).resolve()
    replay_path = Path(replay_path).resolve()
    for path in (candidate_path, baseline_path, replay_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    replay = load_replay(replay_path)
    candidate = load_net(candidate_path)
    baseline = load_net(baseline_path)
    candidate_validation = engine.validation_report(
        candidate, replay, outcome_weight, blend_grid, max_validation,
        validation_fraction, split_seed)
    baseline_validation = engine.validation_report(
        baseline, replay, outcome_weight, blend_grid, max_validation,
        validation_fraction, split_seed)
    match = match_evidence(match_path)
    candidate_hash = sha256(candidate_path)
    baseline_hash = sha256(baseline_path)
    decision = decide_candidate(
        candidate_validation, baseline_validation, match,
        candidate_hash, baseline_hash, min_validation_positions,
        min_completed_pairs, minimum_relative_mse_gain)

    return {
        'schema_version': 1,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'configuration': {
            'outcome_weight': float(outcome_weight),
            'validation_fraction': float(validation_fraction),
            'split_seed': int(split_seed),
            'max_validation_positions': max_validation,
            'blend_grid': list(blend_grid) if blend_grid is not None else None,
        },
        'environment': {
            'python': sys.version,
            'numpy': engine.np.__version__,
            'torch': engine.torch.__version__ if engine._TORCH_OK else None,
            'platform': platform.platform(),
            'argv': list(sys.argv),
            'harness_path': str(Path(__file__).resolve()),
            'harness_sha256': sha256(Path(__file__).resolve()),
            'engine_source_path': str(Path(engine.__file__).resolve()),
            'engine_source_sha256': sha256(Path(engine.__file__).resolve()),
        },
        'artifacts': {
            'candidate_checkpoint': str(candidate_path),
            'candidate_checkpoint_sha256': candidate_hash,
            'baseline_checkpoint': str(baseline_path),
            'baseline_checkpoint_sha256': baseline_hash,
            'replay': str(replay_path),
            'replay_sha256': sha256(replay_path),
        },
        'validation': {
            'candidate': candidate_validation,
            'baseline': baseline_validation,
        },
        'match': match,
        'decision': decision,
    }


def parse_blend_grid(text):
    values = [float(part) for part in text.split(',') if part.strip()]
    if not values or any(not 0.0 <= value <= 1.0 for value in values):
        raise argparse.ArgumentTypeError('blend grid must contain values from 0 to 1')
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-weights', type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument('--candidate-output', type=Path,
                        help='isolated checkpoint path used with --train-batches')
    parser.add_argument('--train-batches', type=int, default=0,
                        help='train an isolated candidate before comparison')
    parser.add_argument('--training-batch-size', type=int, default=1024)
    parser.add_argument('--candidate-blend', type=float,
                        help='explicit evaluation blend to store in an isolated candidate')
    parser.add_argument('--baseline-weights', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--replay', type=Path, default=DEFAULT_REPLAY)
    parser.add_argument('--match-report', type=Path)
    parser.add_argument('--output', type=Path,
                        default=PROJECT / 'match_results' / 'phase4_comparison.json')
    parser.add_argument('--outcome-weight', type=float, default=engine.TRAIN_OUTCOME_WEIGHT)
    parser.add_argument('--validation-fraction', type=float,
                        default=engine.VALIDATION_FRACTION)
    parser.add_argument('--split-seed', type=int, default=engine.VALIDATION_SPLIT_SEED)
    parser.add_argument('--max-validation', type=int, default=engine.VALIDATION_MAX_SAMPLES)
    parser.add_argument('--blend-grid', type=parse_blend_grid,
                        default=parse_blend_grid('0,0.25,0.5,0.75,1'))
    parser.add_argument('--min-validation', type=int, default=1000)
    parser.add_argument('--min-pairs', type=int, default=50)
    parser.add_argument('--min-relative-mse-gain', type=float, default=0.005)
    args = parser.parse_args(argv)
    if not 0.0 <= args.outcome_weight <= 1.0:
        parser.error('--outcome-weight must be between 0 and 1')
    if not 0.0 <= args.validation_fraction < 1.0:
        parser.error('--validation-fraction must be in [0, 1)')
    if args.candidate_blend is not None and not 0.0 <= args.candidate_blend <= 1.0:
        parser.error('--candidate-blend must be between 0 and 1')
    if (args.max_validation < 1 or args.min_validation < 1 or args.min_pairs < 1
            or args.train_batches < 0 or args.training_batch_size < 1):
        parser.error('sample and pair requirements must be positive')
    if (args.train_batches or args.candidate_blend is not None) and args.candidate_output is None:
        parser.error('--candidate-output is required when preparing a candidate')

    try:
        candidate_path = args.candidate_weights
        if args.train_batches or args.candidate_blend is not None:
            replay = load_replay(args.replay)
            candidate_path = train_candidate_checkpoint(
                args.candidate_weights, args.candidate_output, replay,
                args.outcome_weight, args.train_batches, args.training_batch_size,
                args.split_seed, args.validation_fraction, args.candidate_blend)
        report = build_report(
            candidate_path, args.baseline_weights, args.replay,
            args.match_report, args.outcome_weight, args.validation_fraction,
            args.split_seed, args.max_validation, args.blend_grid,
            args.min_validation, args.min_pairs, args.min_relative_mse_gain)
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    write_json_atomic(args.output, report)

    candidate = report['validation']['candidate']
    decision = report['decision']
    print('Phase 4 candidate comparison')
    print(f"  Validation: {candidate['evaluated_validation_positions']} positions from "
          f"{candidate['validation_games']} games")
    if candidate['neural']['mse'] is not None:
        print(f"  Candidate neural MSE: {candidate['neural']['mse']:.6f}")
    if candidate['current_blend_metrics']:
        tested = candidate['current_blend_metrics']
        print(f"  Tested blend: {tested['blend']:.3f} (MSE {tested['mse']:.6f})")
    if candidate['best_blend']:
        best = candidate['best_blend']
        print(f"  Exploratory best blend: {best['blend']:.3f} (MSE {best['mse']:.6f})")
    print(f"  Decision: {decision['decision']}")
    for reason in decision['reasons']:
        print(f'    - {reason}')
    print(f"  Report: {args.output.resolve()}")
    return report


if __name__ == '__main__':
    main()
