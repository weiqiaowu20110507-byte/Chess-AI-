"""Isolate pruning effects on recorded errors, using the frozen 20% engine."""
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import chess
import chess.engine
import match_nnue as harness
from test_chess_nnue import from_fen


def main():
    source = PROJECT / 'baselines/rating-blend20-20261029-current/chess_nnue.py'
    module, source, checkpoint = harness.load_engine(source, '_king_pruning_audit_baseline')
    harness.configure_engine(module, False, PROJECT / 'chess_opening_book.pkl', False, PROJECT / 'syzygy')
    harness.warm_engine(module)
    diagnosis = json.loads((PROJECT / 'match_results/main_gap_20261029_diagnostic.json').read_text())
    cases = [row for row in diagnosis['rows'] if row['move_number'] in (17, 38, 42)]
    originals = {name: getattr(module, name) for name in
                 ('FUTILITY_MARGIN', 'LMR_MIN_DEPTH', 'NULL_REDUCTION', 'is_losing_capture')}
    configurations = (
        ('baseline', {}),
        ('no_futility', {'FUTILITY_MARGIN': [0, float('inf'), float('inf'), float('inf')]}),
        ('no_see_pruning', {'is_losing_capture': lambda *args: False}),
        ('no_lmr', {'LMR_MIN_DEPTH': 100}),
        ('no_null_move', {'NULL_REDUCTION': 100}),
        ('no_selective_pruning', {'FUTILITY_MARGIN': [0, float('inf'), float('inf'), float('inf')],
                                  'is_losing_capture': lambda *args: False,
                                  'LMR_MIN_DEPTH': 100, 'NULL_REDUCTION': 100}),
    )
    rows = []
    output = PROJECT / 'match_results/king_safety_20261029_pruning_audit.json'
    with chess.engine.SimpleEngine.popen_uci('/private/tmp/chess_stockfish19/stockfish/stockfish-macos-universal') as oracle:
        oracle.configure({'Threads': 1, 'Hash': 64, 'UCI_LimitStrength': False})
        for case in cases:
            position = chess.Board(case['fen_before'])
            reference = oracle.analyse(position, chess.engine.Limit(time=0.5))
            for label, overrides in configurations:
                for name, value in originals.items():
                    setattr(module, name, value)
                for name, value in overrides.items():
                    setattr(module, name, value)
                module.reset_search_state()
                board, color = from_fen(case['fen_before'])
                move, info = module.best_move_id(board, color, time_limit=4.0, return_info=True)
                uci = module.move_uci(move)
                after = position.copy()
                after.push_uci(uci)
                assessment = oracle.analyse(after, chess.engine.Limit(time=0.2))
                row = {'recorded_move_number': case['move_number'], 'fen': case['fen_before'],
                       'configuration': label, 'move': uci,
                       'san': position.san(chess.Move.from_uci(uci)),
                       'oracle_best': position.san(reference['pv'][0]),
                       'oracle_after_white_cp': assessment['score'].white().score(mate_score=100000),
                       'oracle_after_mate': assessment['score'].white().mate(), 'search': info}
                rows.append(row)
                harness.write_json_atomic(output, {'movetime_seconds': 4.0, 'source': str(source),
                                                  'checkpoint_sha256': harness.sha256(checkpoint), 'rows': rows})
                print(case['move_number'], label, row['san'], 'oracle', row['oracle_after_white_cp'],
                      'depth', info['completed_depth'], 'nodes', info['nodes'], flush=True)
    print('Report:', output, flush=True)


if __name__ == '__main__':
    main()
