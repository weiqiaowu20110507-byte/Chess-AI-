"""Replay tactical regressions with fixed time or depth, optionally comparing a baseline.

Example:
    python3 bench_tactics.py --baseline baselines/rating-blend20-20261029-current/chess_nnue.py \
        --movetime 4 --json match_results/tactics.json

These are regression checks, not an Elo or general playing-strength estimate.
"""
import argparse
import json
from pathlib import Path

import chess
from match_nnue import configure_engine, engine_metadata, load_engine, warm_engine, write_json_atomic

PROJECT = Path(__file__).resolve().parent


def board_from_position(module, position):
    board = module.Board()
    board.grid = [[None] * 8 for _ in range(8)]
    for square, piece in position.piece_map().items():
        row, col = 7 - chess.square_rank(square), chess.square_file(square)
        ours = module.Piece(piece.symbol().upper(), 'w' if piece.color else 'b')
        ours.moved = True
        board.grid[row][col] = ours
    for color, row in ((chess.WHITE, 7), (chess.BLACK, 0)):
        for rook_col, allowed in ((7, position.has_kingside_castling_rights(color)),
                                  (0, position.has_queenside_castling_rights(color))):
            if allowed:
                board.grid[row][4].moved = False
                board.grid[row][rook_col].moved = False
    board.en_passant = chess.square_name(position.ep_square) if position.ep_square is not None else None
    board.half_moves = position.halfmove_clock
    board.full_moves = position.fullmove_number
    color = 'w' if position.turn else 'b'
    board.reset_history(color)
    return board, color


def expanded_cases(path):
    cases = json.loads(path.read_text(encoding='utf-8'))
    for case in cases:
        position = chess.Board(case['fen'])
        for mirrored in (False, True) if case.get('mirror') else (False,):
            current = position.mirror() if mirrored else position
            result = dict(case, name=case['name'] + ('_mirrored' if mirrored else ''),
                          fen=current.fen(en_passant='fen'))
            for key in ('best_moves', 'avoid_moves'):
                moves = []
                for uci in case.get(key, []):
                    move = chess.Move.from_uci(uci)
                    if mirrored:
                        move = chess.Move(chess.square_mirror(move.from_square),
                                          chess.square_mirror(move.to_square), move.promotion)
                    if move not in current.legal_moves:
                        raise ValueError(f"{result['name']}: illegal fixture move {move.uci()}")
                    moves.append(move.uci())
                result[key] = moves
            if not result['best_moves'] and not result['avoid_moves']:
                raise ValueError(f"{result['name']}: specify best_moves or avoid_moves")
            yield result


def run(source, weights, label, cases, movetime, depth):
    module, source, checkpoint = load_engine(source, f'_tactical_regression_{label}', weights)
    configure_engine(module, False, PROJECT / 'chess_opening_book.pkl', False, PROJECT / 'syzygy')
    games = warm_engine(module)
    rows = []
    for case in cases:
        module.reset_search_state()
        position = chess.Board(case['fen'])
        board, color = board_from_position(module, position)
        before_history = (tuple(board._position_stack), dict(board._repetition), board._history_context)
        move, info = module.best_move_id(board, color, time_limit=movetime, max_depth=depth, return_info=True)
        actual = module.move_uci(move) if move is not None else None
        if actual is None or chess.Move.from_uci(actual) not in position.legal_moves:
            raise RuntimeError(f"{label} {case['name']}: illegal/missing move {actual}")
        if module.board_to_fen(board, color) != case['fen']:
            raise RuntimeError(f"{label} {case['name']}: search changed board placement/rights")
        if (tuple(board._position_stack), dict(board._repetition), board._history_context) != before_history:
            raise RuntimeError(f"{label} {case['name']}: search changed repetition history")
        passed = ((not case['best_moves'] or actual in case['best_moves'])
                  and actual not in case['avoid_moves'])
        row = dict(case=case['name'], fen=case['fen'], move=actual,
                   best_moves=case['best_moves'], avoid_moves=case['avoid_moves'],
                   passed=passed, search=info)
        rows.append(row)
        print(f"{label:8} {case['name']:42} {actual} {'PASS' if passed else 'MISS'} "
              f"depth {info['completed_depth']}", flush=True)
    return {'engine': engine_metadata(label, source, checkpoint, games), 'rows': rows,
            'passed': sum(row['passed'] for row in rows), 'total': len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PROJECT / 'chess_nnue.py')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--positions', type=Path, default=PROJECT / 'test_positions/tactical_regressions.json')
    parser.add_argument('--movetime', type=float, default=4.0)
    parser.add_argument('--depth', type=int)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.movetime <= 0 or (args.depth is not None and args.depth <= 0):
        parser.error('movetime and optional depth must be positive')
    cases = list(expanded_cases(args.positions))
    if not cases:
        parser.error('positions file must contain at least one case')
    baseline = run(args.baseline, None, 'baseline', cases, args.movetime, args.depth) if args.baseline else None
    current = run(args.source, args.weights, 'current', cases, args.movetime, args.depth)
    payload = {'movetime_seconds': args.movetime, 'max_depth': args.depth,
               'positions': str(args.positions.resolve()), 'current': current, 'baseline': baseline}
    if args.json:
        write_json_atomic(args.json, payload)
    print(f"Current: {current['passed']}/{current['total']} passed", flush=True)
    return 0 if current['passed'] == current['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
