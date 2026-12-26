"""Run reproducible paired-opening matches between two NNUE engine snapshots.

Examples:
    python3 match_nnue.py --smoke
    python3 match_nnue.py --pairs 50 --movetime 0.25 --seed 20260907

The smoke mode validates the pipeline only. A run needs at least 50 completed
opening pairs before this tool labels it strength evidence.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
import time

import chess as referee_chess

from engine_sources import source_manifest


PROJECT = Path(__file__).resolve().parent
DEFAULT_OPENINGS = PROJECT / 'match_openings.txt'
DEFAULT_BASELINE = PROJECT / 'baselines' / 'phase1' / 'chess_nnue.py'
DEFAULT_CANDIDATE = PROJECT / 'chess_nnue.py'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_engine(path, module_name, weights=None):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = (weights.resolve() if weights is not None
                  else path.with_name('chess_nnue_weights.pt'))
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')
    verify_frozen_manifest(path, checkpoint)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load engine source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    previous_bytecode_setting = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous_bytecode_setting
    module.WEIGHTS_FILE = str(checkpoint)
    return module, path, checkpoint


def load_openings(path):
    openings = []
    for line_number, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if '|' not in line:
            raise ValueError(f'{path}:{line_number}: expected "name | moves"')
        name, moves = (part.strip() for part in line.split('|', 1))
        uci_moves = moves.split()
        board = referee_chess.Board()
        for uci in uci_moves:
            try:
                move = referee_chess.Move.from_uci(uci)
            except ValueError as exc:
                raise ValueError(f'{path}:{line_number}: invalid UCI move {uci!r}') from exc
            if move not in board.legal_moves:
                raise ValueError(f'{path}:{line_number}: illegal opening move {uci!r}')
            board.push(move)
        openings.append({'name': name, 'moves': uci_moves})
    if not openings:
        raise ValueError(f'no openings found in {path}')
    return openings


def select_openings(openings, pairs, rng):
    """Choose deterministically, exhausting a shuffled suite before reuse."""
    selected = []
    while len(selected) < pairs:
        cycle = list(openings)
        rng.shuffle(cycle)
        selected.extend(cycle[:pairs - len(selected)])
    return selected


def verify_frozen_manifest(source, checkpoint):
    manifest_path = source.parent / 'manifest.json'
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected_source = manifest.get('source', {})
    expected_checkpoint = manifest.get('checkpoint', {})
    if expected_source.get('file') != source.name:
        raise ValueError(f'{manifest_path}: source filename does not match manifest')
    if expected_checkpoint.get('file') != checkpoint.name:
        raise ValueError(f'{manifest_path}: checkpoint filename does not match manifest')
    if sha256(source) != expected_source.get('sha256'):
        raise ValueError(f'{manifest_path}: frozen source hash mismatch')
    if sha256(checkpoint) != expected_checkpoint.get('sha256'):
        raise ValueError(f'{manifest_path}: frozen checkpoint hash mismatch')
    if ('source_files' in manifest
            and source_manifest(source) != manifest['source_files']):
        raise ValueError(f'{manifest_path}: frozen module/source hash mismatch')
    return manifest


def configure_engine(module, use_internal_book, book_path,
                     use_tablebase, tablebase_path):
    if use_internal_book:
        module.OPENING_BOOK_FILE = str(book_path)
        module._OPENING_BOOK = None
    else:
        module.opening_book_move = lambda _board, _color: None
    if use_tablebase:
        module.SYZYGY_PATH = str(tablebase_path)
        module._TB = None
        module._TB_PYCHESS = None
    else:
        module.tb_best_move = lambda _board, _color: None
        module.tb_probe_wdl = lambda _board, _color: None
        module._TB = False


def reset_search_state(module):
    if hasattr(module, 'reset_search_state'):
        module.reset_search_state()
        return
    module._TT.clear()
    if hasattr(module, '_TT_MOVE_HINTS'):
        module._TT_MOVE_HINTS.clear()
    if hasattr(module, '_CLASSICAL_EVAL_CACHE'):
        module._CLASSICAL_EVAL_CACHE.clear()
    for ply in range(len(module._KILLERS)):
        module._KILLERS[ply] = [None, None]
    for color in ('w', 'b'):
        history = module._HISTORY[color]
        for r0 in range(8):
            for c0 in range(8):
                for r1 in range(8):
                    history[r0][c0][r1] = [0] * 8


def warm_engine(module):
    net = module._get_net()
    net.predict(module.Board(), 'w')
    return int(getattr(net, 'games_trained', 0))


def apply_uci(module, board, color, uci):
    move = module._move_uci_to_internal(board, color, uci)
    if move is None:
        return None
    return module.apply_move(board, *module.move_parts(move))


def initial_position(candidate, baseline, opening):
    boards = {'candidate': candidate.Board(), 'baseline': baseline.Board()}
    referee = referee_chess.Board()
    color = 'w'
    for uci in opening['moves']:
        reference_move = referee_chess.Move.from_uci(uci)
        if reference_move not in referee.legal_moves:
            raise RuntimeError(f'illegal opening move {uci!r} in {opening["name"]}')
        for label, module in (('candidate', candidate), ('baseline', baseline)):
            boards[label] = apply_uci(module, boards[label], color, uci)
            if boards[label] is None:
                raise RuntimeError(f'{label} rejected opening move {uci!r}')
        referee.push(reference_move)
        color = 'b' if color == 'w' else 'w'
    return boards, referee, color


def automatic_outcome(referee):
    outcome = referee.outcome(claim_draw=False)
    if outcome is None:
        return None
    winner = ('white' if outcome.winner == referee_chess.WHITE else
              'black' if outcome.winner == referee_chess.BLACK else None)
    return winner, outcome.termination.name.lower()


def current_claim(referee):
    if referee.is_repetition(3):
        return 'threefold_repetition'
    if referee.halfmove_clock >= 100:
        return 'fifty_move_rule'
    return None


def call_engine(module, board, color, movetime, depth):
    started = time.perf_counter()
    try:
        result = module.best_move_id(
            board, color, time_limit=movetime, max_depth=depth, return_info=True)
        if (isinstance(result, tuple) and len(result) == 2
                and isinstance(result[1], dict)):
            move, info = result
        else:
            move = result
            info = module.last_search_info() if hasattr(module, 'last_search_info') else None
        error = None
    except Exception as exc:
        move, info, error = None, None, f'{type(exc).__name__}: {exc}'
    wall = time.perf_counter() - started
    if info is None:
        info = {
            'source': 'unknown', 'completed_depth': None, 'score': None,
            'main_nodes': None, 'qnodes': None, 'nodes': None,
            'pvs_null_window_searches': None, 'pvs_researches': None,
            'lmr_researches': None,
            'elapsed_seconds': wall, 'nps': None, 'timed_out': None,
            'cancelled': None, 'pv': [],
            'requested_time_seconds': movetime,
            'requested_max_depth': depth,
            'move': None,
        }
    info = dict(info)
    info['wall_seconds'] = wall
    return move, info, error


def candidate_score(winner, candidate_color):
    if winner is None:
        return 0.5
    return 1.0 if winner[0] == candidate_color else 0.0


def play_game(candidate, baseline, opening, candidate_color,
              movetime, depth, max_plies, game_seed):
    reset_search_state(candidate)
    reset_search_state(baseline)
    boards, referee, color = initial_position(candidate, baseline, opening)
    record = {
        'opening': opening,
        'candidate_color': candidate_color,
        'seed': game_seed,
        'moves': [],
        'status': None,
        'termination': None,
        'winner': None,
        'candidate_score': None,
    }
    for played in range(max_plies):
        outcome = automatic_outcome(referee)
        if outcome is not None:
            winner, termination = outcome
            record.update(status='complete', termination=termination, winner=winner,
                          candidate_score=candidate_score(winner, candidate_color))
            return record
        claim = current_claim(referee)
        if claim:
            record.update(status='complete', termination=claim, winner=None,
                          candidate_score=0.5)
            return record

        engine_label = 'candidate' if color == candidate_color else 'baseline'
        module = candidate if engine_label == 'candidate' else baseline
        module.random.seed(game_seed ^ (len(opening['moves']) + played + 1))
        move, info, error = call_engine(module, boards[engine_label], color, movetime, depth)
        move_record = {
            'ply': len(opening['moves']) + played + 1,
            'fullmove': referee.fullmove_number,
            'color': color,
            'engine': engine_label,
            'uci': None,
            'search': info,
        }
        record['moves'].append(move_record)
        if error is not None:
            winner = 'black' if color == 'w' else 'white'
            record.update(status='forfeit', termination='engine_error', winner=winner,
                          candidate_score=candidate_score(winner, candidate_color), error=error)
            return record
        if move is None:
            winner = 'black' if color == 'w' else 'white'
            record.update(status='forfeit', termination='no_move', winner=winner,
                          candidate_score=candidate_score(winner, candidate_color))
            return record

        uci = module.move_uci(move)
        move_record['uci'] = uci
        try:
            reference_move = referee_chess.Move.from_uci(uci)
        except ValueError:
            reference_move = None
        if reference_move is None or reference_move not in referee.legal_moves:
            winner = 'black' if color == 'w' else 'white'
            record.update(status='forfeit', termination='illegal_move', winner=winner,
                          candidate_score=candidate_score(winner, candidate_color))
            return record

        for label, other_module in (('candidate', candidate), ('baseline', baseline)):
            updated = apply_uci(other_module, boards[label], color, uci)
            if updated is None:
                record.update(status='invalid', termination=f'{label}_sync_error')
                return record
            boards[label] = updated
        referee.push(reference_move)
        color = 'b' if color == 'w' else 'w'

    record.update(status='unfinished', termination='max_plies')
    return record


def percentile(values, fraction):
    if not values:
        return None
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def paired_confidence_interval(games, seed, samples=20000):
    by_pair = {}
    for game in games:
        if game.get('candidate_score') is not None:
            by_pair.setdefault(game['pair_index'], []).append(game['candidate_score'])
    pair_scores = [sum(scores) / 2 for _, scores in sorted(by_pair.items()) if len(scores) == 2]
    if len(pair_scores) < 2:
        return None, len(pair_scores)
    rng = random.Random(seed ^ 0x5eed5eed)
    means = []
    for _ in range(samples):
        means.append(sum(rng.choice(pair_scores) for _ in pair_scores) / len(pair_scores))
    means.sort()
    return [percentile(means, 0.025), percentile(means, 0.975)], len(pair_scores)


def elo_from_score(score):
    if score is None or score <= 0 or score >= 1:
        return None
    return 400.0 * math.log10(score / (1.0 - score))


def summarize(games, seed):
    scored = [game for game in games if game.get('candidate_score') is not None]
    wins = sum(game['candidate_score'] == 1.0 for game in scored)
    draws = sum(game['candidate_score'] == 0.5 for game in scored)
    losses = sum(game['candidate_score'] == 0.0 for game in scored)
    score = (sum(game['candidate_score'] for game in scored) / len(scored) if scored else None)
    interval, completed_pairs = paired_confidence_interval(games, seed)
    decisive = wins + losses
    los = (statistics.NormalDist().cdf((wins - losses) / math.sqrt(decisive))
           if decisive else 0.5)

    telemetry = {}
    for label in ('candidate', 'baseline'):
        searches = [move['search'] for game in games for move in game['moves']
                    if move['engine'] == label]
        numeric_nodes = [item['nodes'] for item in searches if item.get('nodes') is not None]
        numeric_depth = [item['completed_depth'] for item in searches
                         if item.get('completed_depth') is not None]
        telemetry[label] = {
            'searches': len(searches),
            'total_nodes': sum(numeric_nodes),
            'mean_nodes': statistics.mean(numeric_nodes) if numeric_nodes else None,
            'mean_completed_depth': statistics.mean(numeric_depth) if numeric_depth else None,
            'max_completed_depth': max(numeric_depth) if numeric_depth else None,
            'total_wall_seconds': sum(item['wall_seconds'] for item in searches),
            'mean_wall_seconds': (statistics.mean(item['wall_seconds'] for item in searches)
                                  if searches else None),
            'soft_timeouts': sum(item.get('timed_out') is True for item in searches),
            'cancelled_searches': sum(item.get('cancelled') is True for item in searches),
            'pvs_null_window_searches': sum(
                item.get('pvs_null_window_searches') or 0 for item in searches),
            'pvs_researches': sum(item.get('pvs_researches') or 0 for item in searches),
            'lmr_researches': sum(item.get('lmr_researches') or 0 for item in searches),
        }
    return {
        'candidate_wins': wins,
        'draws': draws,
        'candidate_losses': losses,
        'scored_games': len(scored),
        'unfinished_games': sum(game['status'] == 'unfinished' for game in games),
        'invalid_games': sum(game['status'] == 'invalid' for game in games),
        'candidate_score': score,
        'candidate_score_95ci_paired': interval,
        'completed_pairs_for_ci': completed_pairs,
        'elo_estimate': elo_from_score(score),
        'elo_95ci': ([elo_from_score(interval[0]), elo_from_score(interval[1])]
                     if interval else None),
        'likelihood_of_superiority': los,
        'telemetry': telemetry,
    }


def engine_metadata(label, source, checkpoint, games_trained):
    return {
        'label': label,
        'source_path': str(source),
        'source_sha256': sha256(source),
        'source_files': source_manifest(source),
        'checkpoint_path': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'checkpoint_bytes': checkpoint.stat().st_size,
        'games_trained': games_trained,
    }


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2)
            handle.write('\n')
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def format_optional(value, digits=2, suffix=''):
    return 'n/a' if value is None else f'{value:.{digits}f}{suffix}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument('--baseline', type=Path, default=DEFAULT_BASELINE)
    parser.add_argument('--candidate-weights', type=Path)
    parser.add_argument('--baseline-weights', type=Path)
    parser.add_argument('--openings', type=Path, default=DEFAULT_OPENINGS)
    parser.add_argument('--pairs', type=int)
    parser.add_argument('--movetime', type=float)
    parser.add_argument('--depth', type=int)
    parser.add_argument('--max-plies', type=int)
    parser.add_argument('--seed', type=int, default=20260907)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--use-internal-book', action='store_true')
    parser.add_argument('--book-file', type=Path, default=PROJECT / 'chess_opening_book.pkl')
    parser.add_argument('--use-tablebase', action='store_true')
    parser.add_argument('--tablebase-path', type=Path, default=PROJECT / 'syzygy')
    parser.add_argument('--label', default='')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    pairs = args.pairs if args.pairs is not None else (2 if args.smoke else 20)
    movetime = args.movetime if args.movetime is not None else (0.10 if args.smoke else 0.25)
    depth = args.depth if args.depth is not None else (1 if args.smoke else None)
    max_plies = args.max_plies if args.max_plies is not None else (12 if args.smoke else 200)
    if pairs < 1 or movetime <= 0 or max_plies < 1 or (depth is not None and depth < 1):
        parser.error('pairs, movetime, max-plies, and optional depth must be positive')
    if args.use_internal_book and not args.book_file.is_file():
        parser.error(f'book file not found: {args.book_file}')

    try:
        candidate, candidate_source, candidate_checkpoint = load_engine(
            args.candidate, '_nnue_match_candidate', args.candidate_weights)
        baseline, baseline_source, baseline_checkpoint = load_engine(
            args.baseline, '_nnue_match_baseline', args.baseline_weights)
        openings = load_openings(args.openings.resolve())
    except (FileNotFoundError, ImportError, ValueError) as exc:
        parser.error(str(exc))

    configure_engine(candidate, args.use_internal_book, args.book_file.resolve(),
                     args.use_tablebase, args.tablebase_path.resolve())
    configure_engine(baseline, args.use_internal_book, args.book_file.resolve(),
                     args.use_tablebase, args.tablebase_path.resolve())
    candidate_games = warm_engine(candidate)
    baseline_games = warm_engine(baseline)

    rng = random.Random(args.seed)
    selected = select_openings(openings, pairs, rng)
    games = []
    started = time.perf_counter()
    run_started_utc = datetime.now(timezone.utc).isoformat()
    for pair_index, opening in enumerate(selected, 1):
        pair_seed = rng.randrange(1 << 63)
        for game_in_pair, candidate_color in enumerate(('white', 'black'), 1):
            print(f'Pair {pair_index:>3}/{pairs} game {game_in_pair}: '
                  f'{opening["name"]} | candidate {candidate_color}', flush=True)
            game = play_game(candidate, baseline, opening, candidate_color[0],
                             movetime, depth, max_plies, pair_seed)
            game['pair_index'] = pair_index
            game['game_in_pair'] = game_in_pair
            games.append(game)

    summary = summarize(games, args.seed)
    completed_pairs = summary['completed_pairs_for_ci']
    evidence_kind = ('smoke' if args.smoke else
                     'strength_evidence' if completed_pairs >= 50 else 'limited_sample')
    payload = {
        'schema_version': 1,
        'run_started_utc': run_started_utc,
        'run_finished_utc': datetime.now(timezone.utc).isoformat(),
        'elapsed_seconds': time.perf_counter() - started,
        'test_kind': evidence_kind,
        'label': args.label,
        'configuration': {
            'pairs_requested': pairs,
            'movetime_seconds': movetime,
            'max_depth': depth,
            'max_plies_after_opening': max_plies,
            'seed': args.seed,
            'openings_file': str(args.openings.resolve()),
            'openings_sha256': sha256(args.openings.resolve()),
            'internal_book': args.use_internal_book,
            'book_file': str(args.book_file.resolve()) if args.use_internal_book else None,
            'book_sha256': sha256(args.book_file.resolve()) if args.use_internal_book else None,
            'tablebase': args.use_tablebase,
            'tablebase_path': str(args.tablebase_path.resolve()) if args.use_tablebase else None,
            'threads_per_engine': 1,
        },
        'environment': {
            'python': sys.version,
            'python_chess': referee_chess.__version__,
            'platform': platform.platform(),
            'processor': platform.processor(),
            'harness_path': str(Path(__file__).resolve()),
            'harness_sha256': sha256(Path(__file__).resolve()),
            'argv': sys.argv,
        },
        'engines': {
            'candidate': engine_metadata('candidate', candidate_source,
                                         candidate_checkpoint, candidate_games),
            'baseline': engine_metadata('baseline', baseline_source,
                                        baseline_checkpoint, baseline_games),
        },
        'selected_openings': selected,
        'summary': summary,
        'games': games,
    }
    if args.output is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output = PROJECT / 'match_results' / f'nnue_match_{stamp}_{args.seed}.json'
    else:
        output = args.output.resolve()
    write_json_atomic(output, payload)

    score = summary['candidate_score']
    interval = summary['candidate_score_95ci_paired']
    print('\nResult')
    print(f"  Kind: {evidence_kind}")
    print(f"  Candidate W-D-L: {summary['candidate_wins']}-{summary['draws']}-"
          f"{summary['candidate_losses']} ({summary['scored_games']} scored games)")
    print(f"  Unfinished/invalid: {summary['unfinished_games']}/{summary['invalid_games']}")
    print(f"  Candidate score: {format_optional(score * 100 if score is not None else None, 1, '%')}")
    if interval:
        print(f'  Paired 95% CI: {interval[0] * 100:.1f}% to {interval[1] * 100:.1f}% '
              f'({completed_pairs} completed pairs)')
    else:
        print(f'  Paired 95% CI: n/a ({completed_pairs} completed pairs)')
    print(f"  Elo estimate: {format_optional(summary['elo_estimate'], 1)}")
    print(f"  Likelihood candidate is stronger: {summary['likelihood_of_superiority'] * 100:.1f}%")
    for label in ('candidate', 'baseline'):
        data = summary['telemetry'][label]
        print(f"  {label.capitalize():9} searches {data['searches']:>4} | "
              f"depth {format_optional(data['mean_completed_depth'])} | "
              f"nodes {data['total_nodes']:,} | soft timeouts {data['soft_timeouts']} | "
              f"wall {data['total_wall_seconds']:.2f}s")
    if evidence_kind == 'smoke':
        print('  Interpretation: pipeline smoke test; this is not strength evidence.')
    elif evidence_kind == 'limited_sample':
        print('  Interpretation: limited sample; do not treat it as an Elo conclusion.')
    print(f'  JSON report: {output}')


if __name__ == '__main__':
    main()
