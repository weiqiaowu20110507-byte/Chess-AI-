"""Profile one complete fixed-depth engine search, with optional source comparison.

Example:
    python3 profile_search.py --baseline /tmp/chess_nnue_phase5.py \
        --depth 4 --position sicilian --output match_results/phase6_profile.json

Books and tablebases are disabled, the network is warmed before profiling, and
both sources use the same checkpoint and position.
"""

import argparse
import cProfile
import json
from pathlib import Path
import pstats
import time

import bench_search
import chess_nnue


def profile_engine(module, depth, position_name):
    positions = dict(bench_search.POSITIONS)
    if position_name not in positions:
        raise ValueError(f'unknown position {position_name!r}')
    bench_search.configure(module)
    bench_search.reset_search(module)
    board, color = bench_search.position(module, positions[position_name])

    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.enable()
    move, info = module.best_move_id(
        board, color, time_limit=60.0, max_depth=depth, return_info=True)
    profiler.disable()
    wall = time.perf_counter() - started
    if info['completed_depth'] != depth or info['timed_out']:
        raise RuntimeError('fixed-depth profile did not complete')

    stats = pstats.Stats(profiler)
    rows = []
    for (filename, line, function), values in stats.stats.items():
        primitive_calls, total_calls, own_time, cumulative_time, _callers = values
        rows.append({
            'function': function,
            'file': Path(filename).name,
            'line': line,
            'primitive_calls': primitive_calls,
            'total_calls': total_calls,
            'own_seconds': own_time,
            'cumulative_seconds': cumulative_time,
            'cumulative_percent': (
                100.0 * cumulative_time / stats.total_tt if stats.total_tt else 0.0),
        })
    rows.sort(key=lambda row: row['cumulative_seconds'], reverse=True)
    predict = next((row for row in rows if row['function'] == 'predict'), None)
    return {
        'position': position_name,
        'depth': depth,
        'move': module.move_uci(move),
        'score': info['score'],
        'nodes': info['nodes'],
        'profiled_seconds': stats.total_tt,
        'wall_seconds': wall,
        'nnue_predict_cumulative_percent': (
            predict['cumulative_percent'] if predict is not None else None),
        'hotspots': rows[:25],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--position', choices=dict(bench_search.POSITIONS), default='sicilian')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.depth < 1:
        parser.error('depth must be positive')

    baseline = None
    if args.baseline:
        baseline_module = bench_search.load_source(
            args.baseline, '_search_profile_baseline')
        baseline = profile_engine(baseline_module, args.depth, args.position)
    current = profile_engine(chess_nnue, args.depth, args.position)
    payload = {
        'current': current,
        'baseline': baseline,
        'artifacts': {
            'current_source': str(Path(chess_nnue.__file__).resolve()),
            'current_source_sha256': bench_search.sha256(chess_nnue.__file__),
            'current_source_files': bench_search.source_manifest(chess_nnue.__file__),
            'baseline_source': (str(args.baseline.resolve()) if args.baseline else None),
            'baseline_source_sha256': (
                bench_search.sha256(args.baseline) if args.baseline else None),
            'baseline_source_files': (
                bench_search.source_manifest(args.baseline) if args.baseline else None),
            'checkpoint': str(Path(chess_nnue._checkpoint_path()).resolve()),
            'checkpoint_sha256': bench_search.sha256(chess_nnue._checkpoint_path()),
        },
    }

    print(f"Complete-search profile: {args.position}, depth {args.depth}")
    if baseline:
        print(f"  profiled time: {baseline['profiled_seconds']:.3f}s → "
              f"{current['profiled_seconds']:.3f}s")
    print(f"  move/score/nodes: {current['move']} / {current['score']} / "
          f"{current['nodes']:,}")
    print(f"  NNUE predict share: {current['nnue_predict_cumulative_percent']:.1f}%")
    print('  top cumulative hotspots:')
    for row in current['hotspots'][:10]:
        print(f"    {row['cumulative_percent']:5.1f}%  {row['function']} "
              f"({row['file']}:{row['line']})")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        print(f'  JSON: {args.output}')
    print('Profiler timings include instrumentation overhead and are not Elo evidence.')
    return payload


if __name__ == '__main__':
    main()
