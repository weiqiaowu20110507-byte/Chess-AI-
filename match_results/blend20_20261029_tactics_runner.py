"""Recheck the recorded missed win in both colors, plus forced-mate controls."""
from pathlib import Path
import json
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import chess
import match_nnue as harness
from test_chess_nnue import from_fen


def main():
    diagnosis = json.loads((PROJECT / 'match_results/white_4s_20261029_loss_diagnostic.json').read_text())
    missed = next(row for row in diagnosis['rows'] if row['move_number'] == 7)
    original = chess.Board(missed['fen_before'])
    move = chess.Move.from_uci('a4d7')
    mirrored_move = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square))
    mate = chess.Board('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
    cases = [
        ('recorded_missed_win_white', original, move.uci()),
        ('recorded_missed_win_black', original.mirror(), mirrored_move.uci()),
        ('mate_in_one_white', mate, 'd1d8'),
        ('mate_in_one_black', mate.mirror(), 'd8d1'),
    ]
    rows = []
    engines = {}
    for label, folder in (('baseline', 'white-4s-20261029-current'),
                          ('candidate', 'blend20-20261029-candidate')):
        source = PROJECT / 'baselines' / folder / 'chess_nnue.py'
        module, source, checkpoint = harness.load_engine(source, f'_tactic_blend_{label}')
        harness.configure_engine(module, False, PROJECT / 'chess_opening_book.pkl',
                                 False, PROJECT / 'syzygy')
        harness.warm_engine(module)
        engines[label] = harness.engine_metadata(label, source, checkpoint, module._get_net().games_trained)
        engines[label]['eval_blend'] = module._get_net().eval_blend
        for name, position, expected in cases:
            # The FEN helper builds a complete board with synchronized rights/history.
            board, color = from_fen(position.fen(en_passant='fen'))
            module.reset_search_state()
            result, info = module.best_move_id(board, color, time_limit=4.0, return_info=True)
            actual = module.move_uci(result)
            row = {'engine': label, 'case': name, 'fen': position.fen(en_passant='fen'),
                   'expected_uci': expected, 'actual_uci': actual,
                   'passed': actual == expected, 'search': info}
            rows.append(row)
            print(label, name, actual, 'PASS' if row['passed'] else 'MISS',
                  'depth', info['completed_depth'], flush=True)
    output = PROJECT / 'match_results/blend20_20261029_tactics.json'
    harness.write_json_atomic(output, {'movetime_seconds': 4.0, 'engines': engines, 'rows': rows})
    assert all(row['passed'] for row in rows if row['engine'] == 'candidate'), 'Candidate tactical regression'
    print('Report:', output, flush=True)


if __name__ == '__main__':
    main()
