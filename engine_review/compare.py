"""Compare the live search with the frozen pre-change engine."""

import json
from pathlib import Path
import sys

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASELINE = ROOT / 'baselines' / 'king-safety-active-20261029-candidate' / 'chess_nnue.py'
sys.path.insert(0, str(ROOT))

import bench_search
from bench_tactics import board_from_position
import chess_nnue as current


def after(board, move):
    child = board.copy(stack=False)
    child.push(move)
    return child


def has_mate_in_one(board):
    return any(board.gives_check(move) and after(board, move).is_checkmate()
               for move in board.legal_moves)


def mate_in_two_moves(board):
    solutions = []
    for move in board.legal_moves:
        child = after(board, move)
        replies = list(child.legal_moves)
        if replies and all(has_mate_in_one(after(child, reply)) for reply in replies):
            solutions.append(move)
    return solutions


def verified_positions():
    """Enumerate every legal first move and defense with python-chess."""
    for case in json.loads((HERE / 'quiet_mates.json').read_text()):
        board = chess.Board(case['fen'])
        if not board.is_valid() or board.is_check() or has_mate_in_one(board):
            raise ValueError(case['name'])
        solutions = mate_in_two_moves(board)
        if (len(solutions) != 1 or solutions[0].uci() not in case['best_moves']
                or board.gives_check(solutions[0]) or board.is_capture(solutions[0])
                or solutions[0].promotion):
            raise ValueError(case['name'])
        yield case['name'].split('_')[0], board, solutions[0].uci()


def recorded_mates():
    """Find mate-in-two positions in the closing moves of recorded games."""
    seen = set()
    for path in sorted((ROOT / 'match_results').glob('*.pgn')):
        with path.open(encoding='utf-8') as games:
            while (game := chess.pgn.read_game(games)):
                ending = game.end().board()
                if not ending.is_checkmate():
                    continue
                for node in list(game.mainline())[-18:]:
                    position = node.board()
                    if position.turn == ending.turn or position.halfmove_clock >= 97:
                        continue
                    key = tuple(position.fen().split()[:4])
                    if key in seen:
                        continue
                    seen.add(key)
                    if position.is_game_over() or has_mate_in_one(position):
                        continue
                    solutions = mate_in_two_moves(position)
                    if solutions:
                        yield position, {move.uci() for move in solutions}


def game_positions():
    """Take the middle eligible endgame position from each recorded game."""
    source = ROOT / 'match_results' / 'king_safety_20261029_active_match.pgn'
    with source.open(encoding='utf-8') as games:
        while (game := chess.pgn.read_game(games)):
            eligible = []
            position = game.board()
            for move in game.mainline_moves():
                position.push(move)
                if (6 <= len(position.piece_map()) <= 14 and not position.is_check()
                        and not position.is_game_over()
                        and current.is_endgame(board_from_position(current, position)[0])):
                    eligible.append(position.copy(stack=False))
            if eligible:
                yield eligible[len(eligible) // 2]


def search(engine, position, depth):
    engine.reset_search_state()
    board, side = board_from_position(engine, position)
    _, info = engine.best_move_id(board, side, time_limit=45, max_depth=depth, return_info=True)
    if (info['completed_depth'] != depth or not info['move']
            or chess.Move.from_uci(info['move']) not in position.legal_moves):
        raise RuntimeError((position.fen(), info))
    return info


def compare(baseline):
    engines = (baseline, current)
    for engine in engines:
        bench_search.configure(engine)
    print('Weights SHA-256', bench_search.sha256(current._checkpoint_path()), flush=True)
    puzzles = list(verified_positions())
    for group in ('kingside', 'queenside'):
        cases = [(board, key) for label, board, key in puzzles if label == group]
        for name, engine in zip(('baseline', 'current'), engines):
            solved = nodes = 0
            for board, key in cases:
                result = search(engine, board, 3)
                solved += result['move'] == key and result['score'] == engine.MATE_SCORE - 3
                nodes += result['nodes']
            print(group, name, f'{solved}/{len(cases)}', nodes, 'nodes', flush=True)

    cases = list(recorded_mates())
    solved = [0, 0]
    for position, keys in cases:
        for i, engine in enumerate(engines):
            result = search(engine, position, 3)
            solved[i] += result['move'] in keys and result['score'] == engine.MATE_SCORE - 3
    print('recorded mates', 'baseline', f'{solved[0]}/{len(cases)}',
          'current', f'{solved[1]}/{len(cases)}', flush=True)

    games = [[search(engine, board, 4) for engine in engines] for board in game_positions()]
    nonmates = [row for row in games if abs(row[0]['score']) < current.MATE_THRESHOLD]
    for label, rows in [('all endgames', games), ('no baseline mate score', nonmates)]:
        counts = [sum(row[i]['nodes'] for row in rows) for i in range(2)]
        changed = sum(a['move'] != b['move'] for a, b in rows)
        print(label, len(rows), 'positions, nodes', *counts, 'changed moves', changed)


def main():
    compare(bench_search.load_source(BASELINE, '_review_baseline'))


if __name__ == '__main__':
    main()
