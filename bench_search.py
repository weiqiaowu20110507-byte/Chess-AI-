"""Deterministic fixed-depth search benchmark with optional source comparison.

Examples:
    python3 bench_search.py --depth 3
    python3 bench_search.py --baseline /tmp/chess_nnue_phase4.py --depth 3

The benchmark disables books and tablebases, resets search heuristics between
runs, uses the same checkpoint, and reports nodes as the stable primary metric.
Wall time is included as a secondary machine-local measurement.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import chess_nnue

from engine_sources import source_manifest


POSITIONS = (
    ('start', ''),
    ('italian', 'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 e1g1 d7d6'),
    ('qgd', 'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8'),
    ('sicilian', 'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6'),
)


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def configure(module):
    module.WEIGHTS_FILE = chess_nnue.WEIGHTS_FILE
    module.opening_book_move = lambda _board, _color: None
    module.tb_best_move = lambda _board, _color: None
    module.tb_probe_wdl = lambda _board, _color: None
    module._TB = False
    module._get_net().predict(module.Board(), 'w')


def position(module, moves):
    board = module.Board()
    color = 'w'
    for uci in moves.split():
        move = module._move_uci_to_internal(board, color, uci)
        if move is None:
            raise ValueError(f'illegal benchmark move {uci}')
        board = module.apply_move(board, *module.move_parts(move))
        color = 'b' if color == 'w' else 'w'
    return board, color


def reset_search(module):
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
        for r0 in range(8):
            for c0 in range(8):
                for r1 in range(8):
                    module._HISTORY[color][r0][c0][r1] = [0] * 8


def run(module, depth, repeats):
    configure(module)
    rows = []
    for name, moves in POSITIONS:
        samples = []
        for _ in range(repeats):
            reset_search(module)
            board, color = position(module, moves)
            move, info = module.best_move_id(
                board, color, time_limit=60.0, max_depth=depth, return_info=True)
            if info['completed_depth'] != depth or info['timed_out']:
                raise RuntimeError(f'{name}: fixed-depth search did not complete')
            samples.append({
                'move': module.move_uci(move),
                'score': info['score'],
                'main_nodes': info['main_nodes'],
                'qnodes': info['qnodes'],
                'nodes': info['nodes'],
                'elapsed_seconds': info['elapsed_seconds'],
                'pvs_null_window_searches': info.get('pvs_null_window_searches', 0),
                'pvs_researches': info.get('pvs_researches', 0),
                'lmr_researches': info.get('lmr_researches', 0),
            })
        rows.append({
            'name': name,
            'move': samples[-1]['move'],
            'score': samples[-1]['score'],
            'main_nodes': int(statistics.median(item['main_nodes'] for item in samples)),
            'qnodes': int(statistics.median(item['qnodes'] for item in samples)),
            'nodes': int(statistics.median(item['nodes'] for item in samples)),
            'elapsed_seconds': statistics.median(
                item['elapsed_seconds'] for item in samples),
            'pvs_null_window_searches': int(statistics.median(
                item['pvs_null_window_searches'] for item in samples)),
            'pvs_researches': int(statistics.median(
                item['pvs_researches'] for item in samples)),
            'lmr_researches': int(statistics.median(
                item['lmr_researches'] for item in samples)),
        })
    return {
        'depth': depth,
        'repeats': repeats,
        'positions': rows,
        'total_nodes': sum(row['nodes'] for row in rows),
        'total_main_nodes': sum(row['main_nodes'] for row in rows),
        'total_qnodes': sum(row['qnodes'] for row in rows),
        'total_elapsed_seconds': sum(row['elapsed_seconds'] for row in rows),
        'pvs_null_window_searches': sum(
            row['pvs_null_window_searches'] for row in rows),
        'pvs_researches': sum(row['pvs_researches'] for row in rows),
        'lmr_researches': sum(row['lmr_researches'] for row in rows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args(argv)
    if args.depth < 1 or args.repeats < 1:
        parser.error('depth and repeats must be positive')

    baseline = None
    if args.baseline:
        baseline_module = load_source(args.baseline, '_search_benchmark_baseline')
        baseline = run(baseline_module, args.depth, args.repeats)
    current = run(chess_nnue, args.depth, args.repeats)
    payload = {
        'current': current,
        'baseline': baseline,
        'artifacts': {
            'current_source': str(Path(chess_nnue.__file__).resolve()),
            'current_source_sha256': sha256(chess_nnue.__file__),
            'current_source_files': source_manifest(chess_nnue.__file__),
            'baseline_source': (str(args.baseline.resolve()) if args.baseline else None),
            'baseline_source_sha256': (sha256(args.baseline) if args.baseline else None),
            'baseline_source_files': (source_manifest(args.baseline) if args.baseline else None),
            'checkpoint': str(Path(chess_nnue._checkpoint_path()).resolve()),
            'checkpoint_sha256': sha256(chess_nnue._checkpoint_path()),
        },
    }

    print(f'Fixed-depth search benchmark: depth {args.depth}, {args.repeats} repeats')
    if baseline:
        node_gain = baseline['total_nodes'] / current['total_nodes']
        time_gain = baseline['total_elapsed_seconds'] / current['total_elapsed_seconds']
        print(f"  nodes: {baseline['total_nodes']:,} → {current['total_nodes']:,} "
              f'({node_gain:.2f}x fewer)')
        print(f"  wall:  {baseline['total_elapsed_seconds']:.3f}s → "
              f"{current['total_elapsed_seconds']:.3f}s ({time_gain:.2f}x faster)")
    else:
        print(f"  nodes: {current['total_nodes']:,}")
        print(f"  wall:  {current['total_elapsed_seconds']:.3f}s")
    for row in current['positions']:
        print(f"  {row['name']:8} {row['move']} score {row['score']:>6} | "
              f"{row['nodes']:>8,} nodes | {row['elapsed_seconds']:.3f}s")
    print(f"  PVS scouts/re-searches: {current['pvs_null_window_searches']:,}/"
          f"{current['pvs_researches']:,}; LMR re-searches: "
          f"{current['lmr_researches']:,}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        print(f'  JSON: {args.json}')
    print('Node and timing changes are search-efficiency measurements, not Elo evidence.')
    return payload


if __name__ == '__main__':
    main()
