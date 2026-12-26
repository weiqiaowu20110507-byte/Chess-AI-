"""Two White-only games against Stockfish's 1600 UCI_Elo setting."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import time

PROJECT = Path('/Users/joewu/Documents/Python project/Python chess')
sys.path.insert(0, str(PROJECT))
import chess
import chess.engine
import chess.pgn
import match_nnue as harness

SOURCE = PROJECT / 'baselines/white-4s-20261029-current/chess_nnue.py'
BINARY = Path('/private/tmp/chess_stockfish19/stockfish/stockfish-macos-universal')
OUTPUT = PROJECT / 'match_results/white_4s_20261029_stockfish1600.json'
PGN = OUTPUT.with_suffix('.pgn')
MOVE_TIME = 4.0
OPPONENT_ELO_SETTING = 1600
MAX_PLIES = 600
SEED = 20261029


def main():
    candidate, source, checkpoint = harness.load_engine(SOURCE, '_white_4s_candidate')
    import numpy as np
    harness.configure_engine(candidate, False, PROJECT / 'chess_opening_book.pkl',
                             False, PROJECT / 'syzygy')
    games_trained = harness.warm_engine(candidate)
    openings_by_name = {item['name']: item for item in
                        harness.load_openings(PROJECT / 'match_openings.txt')}
    openings = [openings_by_name[name] for name in ('Italian', "Queen's Gambit")]
    started = time.perf_counter()
    payload = {
        'schema_version': 1,
        'status': 'running',
        'run_started_utc': datetime.now(timezone.utc).isoformat(),
        'test_kind': 'two_game_white_only_rating_reference',
        'configuration': {
            'games_requested': 2, 'candidate_color': 'white',
            'movetime_seconds_both_engines': MOVE_TIME,
            'opponent_uci_elo': OPPONENT_ELO_SETTING,
            'opponent_uci_limit_strength': True,
            'threads_per_engine': 1, 'stockfish_hash_mb': 64,
            'max_plies_after_opening': MAX_PLIES, 'seed': SEED,
            'internal_book': False, 'tablebase': False,
        },
        'candidate': harness.engine_metadata('current', source, checkpoint, games_trained),
        'opponent': {'path': str(BINARY), 'sha256': harness.sha256(BINARY),
                     'release': 'sf_19',
                     'release_url': 'https://github.com/official-stockfish/Stockfish/releases/tag/sf_19',
                     'rating_scale': 'Stockfish UCI_Elo setting; not a verified human FIDE rating'},
        'games': [],
    }
    pgn_games = []

    def save():
        payload['elapsed_seconds'] = time.perf_counter() - started
        harness.write_json_atomic(OUTPUT, payload)

    with chess.engine.SimpleEngine.popen_uci(str(BINARY), timeout=20) as opponent:
        opponent.configure({'Threads': 1, 'Hash': 64,
                            'UCI_LimitStrength': True, 'UCI_Elo': OPPONENT_ELO_SETTING})
        payload['opponent']['id'] = opponent.id
        payload['opponent']['uci_elo_option'] = str(opponent.options['UCI_Elo'])
        save()
        for game_index, opening in enumerate(openings, 1):
            candidate.reset_search_state()
            opponent.configure({'Clear Hash': None})
            game_token = object()
            board = candidate.Board()
            referee = chess.Board()
            color = 'w'
            pgn = chess.pgn.Game()
            pgn.headers.update(Event='White-only 4 seconds per move test',
                               Site='Local engine match', Date='2026.10.29',
                               Round=str(game_index), White='Current Python NNUE engine',
                               Black=f'Stockfish 19 UCI_Elo {OPPONENT_ELO_SETTING}',
                               TimeControl='?', MoveTimeSeconds=str(MOVE_TIME),
                               Opening=opening['name'])
            node = pgn
            for uci in opening['moves']:
                board = harness.apply_uci(candidate, board, color, uci)
                if board is None:
                    raise RuntimeError(f'Opening synchronization failed: {uci}')
                referee.push_uci(uci)
                node = node.add_main_variation(chess.Move.from_uci(uci))
                color = 'b' if color == 'w' else 'w'
            record = {
                'index': game_index, 'opening': opening, 'candidate_color': 'w',
                'initial_fen': referee.fen(en_passant='fen'),
                'status': 'running', 'moves': [], 'candidate_score': None,
            }
            payload['games'].append(record)
            print(f'Game {game_index}/2: {opening["name"]}; current engine White; '
                  f'Stockfish UCI_Elo {OPPONENT_ELO_SETTING}; both 4s/move', flush=True)
            for played in range(MAX_PLIES + 1):
                outcome = harness.automatic_outcome(referee)
                claim = harness.current_claim(referee)
                if outcome is not None or claim:
                    winner, termination = outcome if outcome is not None else (None, claim)
                    record.update(status='complete', winner=winner, termination=termination,
                                  candidate_score=harness.candidate_score(winner, 'w'))
                    break
                if played == MAX_PLIES:
                    record.update(status='unfinished', winner=None, termination='max_plies')
                    break
                candidate.random.seed(SEED ^ (game_index << 20) ^ referee.ply())
                fen_before = referee.fen(en_passant='fen')
                if color == 'w':
                    move, info, error = harness.call_engine(candidate, board, color, MOVE_TIME, None)
                    if error or move is None:
                        raise RuntimeError(f'Candidate returned no valid move: {error}; {fen_before}')
                    uci = candidate.move_uci(move)
                    reference_move = chess.Move.from_uci(uci)
                    label = 'candidate'
                else:
                    move_started = time.perf_counter()
                    response = opponent.play(referee, chess.engine.Limit(time=MOVE_TIME),
                                             game=game_token, info=chess.engine.INFO_ALL)
                    reference_move = response.move
                    uci = reference_move.uci()
                    sf_info = response.info
                    score = sf_info.get('score')
                    info = {
                        'source': 'stockfish_strength_limited',
                        'completed_depth': sf_info.get('depth'),
                        'nodes': sf_info.get('nodes'), 'nps': sf_info.get('nps'),
                        'elapsed_seconds': sf_info.get('time'),
                        'wall_seconds': time.perf_counter() - move_started,
                        'score_white_cp': score.white().score(mate_score=100000) if score else None,
                        'mate_white': score.white().mate() if score else None,
                        'pv': [item.uci() for item in sf_info.get('pv', [])],
                    }
                    label = 'stockfish'
                if reference_move not in referee.legal_moves:
                    raise RuntimeError(f'Illegal {label} move {uci}: {fen_before}')
                san = referee.san(reference_move)
                updated = harness.apply_uci(candidate, board, color, uci)
                if updated is None:
                    raise RuntimeError(f'Candidate synchronization failed: {uci}')
                board = updated
                referee.push(reference_move)
                color = 'b' if color == 'w' else 'w'
                if candidate.board_to_fen(board, color) != referee.fen(en_passant='fen'):
                    raise RuntimeError(f'Board/FEN mismatch after {uci}')
                node = node.add_main_variation(reference_move)
                node.comment = f'{label}; {info["wall_seconds"]:.3f}s; depth {info.get("completed_depth")}'
                record['moves'].append({'ply': referee.ply(), 'engine': label,
                                        'uci': uci, 'san': san, 'search': info})
                record['current_fen'] = referee.fen(en_passant='fen')
                if referee.ply() % 10 == 0:
                    white_searches = [item['search'] for item in record['moves']
                                      if item['engine'] == 'candidate']
                    mean_depth = statistics.mean(item['completed_depth'] for item in white_searches)
                    print(f'Game {game_index}: move {referee.fullmove_number - 1} complete; '
                          f'last {san}; White mean completed depth {mean_depth:.2f}', flush=True)
                save()
            record['final_fen'] = referee.fen(en_passant='fen')
            result = ('*' if record['status'] != 'complete' else
                      '1-0' if record['winner'] == 'white' else
                      '0-1' if record['winner'] == 'black' else '1/2-1/2')
            record['result'] = result
            pgn.headers['Result'] = result
            pgn.headers['Termination'] = record['termination']
            pgn_games.append(str(pgn))
            PGN.write_text('\n\n'.join(pgn_games) + '\n', encoding='utf-8')
            save()
            print(f'Game {game_index} complete: {result}; {record["termination"]}; '
                  f'{len(record["moves"])} played plies after opening', flush=True)

    scored = [game for game in payload['games'] if game['candidate_score'] is not None]
    points = sum(game['candidate_score'] for game in scored)
    count = len(scored)
    summary = {
        'wins': sum(game['candidate_score'] == 1.0 for game in scored),
        'draws': sum(game['candidate_score'] == 0.5 for game in scored),
        'losses': sum(game['candidate_score'] == 0.0 for game in scored),
        'scored_games': count, 'points': points,
        'unfinished_games': len(payload['games']) - count,
    }
    if count:
        raw_score = points / count
        smooth_score = (points + 0.5) / (count + 1.0)
        smooth_rating = OPPONENT_ELO_SETTING + 400 * math.log10(smooth_score / (1 - smooth_score))
        draws_note = ('Treating draws as half a point in a fractional-score Bernoulli approximation; '
                      'no correction for White advantage or the strength-setting calibration error.')
        rng = np.random.default_rng(SEED)
        samples = rng.beta(points + 0.5, count - points + 0.5, size=500000)
        low, high = np.quantile(samples, [0.025, 0.975])
        interval = [OPPONENT_ELO_SETTING + 400 * math.log10(p / (1 - p)) for p in (low, high)]
        summary['rating_indication'] = {
            'reference_uci_elo': OPPONENT_ELO_SETTING,
            'raw_score': raw_score,
            'raw_elo_difference': (400 * math.log10(raw_score / (1 - raw_score))
                                   if 0 < raw_score < 1 else None),
            'jeffreys_smoothed_score': smooth_score,
            'provisional_smoothed_performance': smooth_rating,
            'conditional_model_95_percent_interval': interval,
            'method': 'Reference + 400*log10(p/(1-p)); p=(points+0.5)/(games+1). '
                      'Beta(0.5,0.5) score smoothing avoids infinite estimates after 0% or 100%.',
            'assumptions': draws_note,
            'limitation': 'Two White-only games cannot establish a reliable absolute rating. '
                          'This is an opponent-setting equivalent, not measured FIDE/Chess.com/Lichess Elo.',
            'reference_documentation': 'https://official-stockfish.github.io/docs/stockfish-wiki/UCI-Protocol-and-Stockfish-Commands.html',
        }
    white_searches = [move['search'] for game in payload['games'] for move in game['moves']
                      if move['engine'] == 'candidate']
    summary['candidate_searches'] = len(white_searches)
    summary['mean_completed_depth'] = statistics.mean(item['completed_depth'] for item in white_searches)
    summary['candidate_total_nodes'] = sum(item['nodes'] for item in white_searches)
    summary['candidate_mean_wall_seconds'] = statistics.mean(item['wall_seconds'] for item in white_searches)
    payload.update(status='complete', summary=summary,
                   run_finished_utc=datetime.now(timezone.utc).isoformat())
    save()
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Report: {OUTPUT}\nPGN: {PGN}', flush=True)


if __name__ == '__main__':
    main()
