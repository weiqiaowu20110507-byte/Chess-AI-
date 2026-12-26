"""Reproducible CPU microbenchmark; reads weights without training or saving.

    python3 bench_nnue.py
    python3 bench_nnue.py --baseline /path/to/previous/chess_nnue.py
"""
import argparse
from pathlib import Path
import statistics
import time

import chess_nnue
from bench_search import load_source


LINES = (
    '',
    'e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 e1g1 d7d6',
    'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8',
)


def position(engine, line):
    board = engine.Board()
    color = 'w'
    for uci in line.split():
        move = engine._move_uci_to_internal(board, color, uci)
        board = engine.apply_move(board, *move)
        color = 'b' if color == 'w' else 'w'
    return board, color


def measure(fn, iterations):
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        samples.append((time.perf_counter() - start) * 1e6 / iterations)
    return statistics.median(samples)


def run(engine, iterations):
    # Both versions read the same checkpoint, regardless of source location.
    engine.WEIGHTS_FILE = chess_nnue.WEIGHTS_FILE
    net = engine._get_net()
    results = {name: [] for name in ('cached NNUE', 'move + NNUE + undo', 'static evaluation')}
    for line in LINES:
        board, color = position(engine, line)
        net.predict(board, color)
        moves = engine.legal_moves(board, color)
        counter = 0

        def child_prediction():
            nonlocal counter
            move = moves[counter % len(moves)]
            counter += 1
            undo = engine.make_move(board, *move)
            try:
                net.predict(board, 'b' if color == 'w' else 'w')
            finally:
                engine.unmake_move(board, undo)

        results['cached NNUE'].append(measure(lambda: net.predict(board, color), iterations))
        results['move + NNUE + undo'].append(measure(child_prediction, iterations))
        results['static evaluation'].append(measure(lambda: engine.evaluate(board), iterations))
    return {name: statistics.mean(values) for name, values in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    baseline = None
    if args.baseline:
        old = load_source(args.baseline, 'nnue_baseline')
        baseline = run(old, args.iterations)
    current = run(chess_nnue, args.iterations)
    print('Microseconds per operation; mean of three positions, median of five runs.')
    for name, value in current.items():
        comparison = (f' | before {baseline[name]:7.2f} | {baseline[name] / value:.2f}x faster'
                      if baseline else '')
        print(f'{name:24} {value:7.2f}{comparison}')
    print('Inference timings are not an Elo measurement.')


if __name__ == '__main__':
    main()
