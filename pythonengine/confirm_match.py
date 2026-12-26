"""
Confirmation match: the graduated NNUE vs the old engine at the REAL "Hard"
time control you actually play against (16s/move), from the standard opening
with the opening book + Syzygy tablebases ACTIVE for both sides.

This is the stern test: longer time lets the old engine's deep search bite
back, and it also stresses the NNUE's slower per-node eval. Pure evaluation —
nothing is trained or saved, so stop anytime.

Usage:
    python3 confirm_match.py              # 12 games @ 16s/move, 4 workers
    python3 confirm_match.py 20 16 4      # games, seconds/move, workers
"""
import importlib.util
import os, sys, time, random, math
import multiprocessing as mp


def _load_local_module(name, path):
    """Load a project module by exact path, independent of sys.path ordering."""
    path = os.path.abspath(path)
    existing = sys.modules.get(name)
    if existing is not None and os.path.abspath(existing.__file__) == path:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load {name} from {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if sys.modules.get(name) is module:
            sys.modules.pop(name, None)
        raise
    return module


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
old_engine = _load_local_module(
    'legacy_chess_engine', os.path.join(PROJECT_ROOT, 'pythonengine', 'chess.py'))
new_engine = _load_local_module(
    'chess_nnue', os.path.join(PROJECT_ROOT, 'chess_nnue.py'))


def _apply_old_move(board, move):
    """Apply either engine's move representation to the legacy engine."""
    r0, c0, r1, c1, flag, promotion = new_engine.move_parts(move)
    return old_engine.apply_move(board, r0, c0, r1, c1, flag, promotion or 'Q')


def _apply_new_move(board, move):
    """Apply either engine's move representation to the NNUE engine."""
    return new_engine.apply_move(board, *new_engine.move_parts(move))


def _init_worker():
    try:
        import torch; torch.set_num_threads(1)
    except Exception:
        pass

def _play_one_game(nnue_white, tpm):
    """Full game from the standard start. Book (weighted-random) + search active
    for both sides — the real Hard-level configuration."""
    ob = old_engine.Board(); nb = new_engine.Board(); turn = 'w'
    res = 'draw'
    for _ in range(300):
        mvs = new_engine.legal_moves(nb, turn)
        if not mvs:
            if new_engine.is_in_check(nb, turn):
                res = 'old' if ((turn == 'w') == nnue_white) else 'nnue'
            break
        if new_engine.draw_status(nb, turn, mvs):
            break
        nnue_to_move = ((turn == 'w') == nnue_white)
        mv = (new_engine.best_move_id(nb, turn, time_limit=tpm) if nnue_to_move
              else old_engine.best_move_id(ob, turn, time_limit=tpm))
        if not mv:
            break
        o2 = _apply_old_move(ob, mv); n2 = _apply_new_move(nb, mv)
        if o2 is None or n2 is None:
            break
        ob, nb = o2, n2
        turn = 'b' if turn == 'w' else 'w'
    return res

def _match_chunk(args):
    start, count, tpm, seed = args
    random.seed(seed)                   # varies the book's weighted-random openings
    nw = ow = d = 0
    for i in range(count):
        res = _play_one_game(((start + i) % 2 == 0), tpm)
        nw += res == 'nnue'; ow += res == 'old'; d += res == 'draw'
    return nw, ow, d

def _split(total, parts):
    base, rem, start, out = total // parts, total % parts, 0, []
    for w in range(parts):
        c = base + (1 if w < rem else 0)
        if c:
            out.append((start, c)); start += c
    return out

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    games = int(argv[0]) if len(argv) > 0 else 12
    tpm = float(argv[1]) if len(argv) > 1 else 16.0
    workers = int(argv[2]) if len(argv) > 2 else 4
    print(f"Confirmation match: NNUE vs OLD | {games} games @ {tpm:.0f}s/move | "
          f"{workers} workers | book + tablebases ACTIVE", flush=True)
    t0 = time.time()
    tasks = [(s, c, tpm, random.randrange(1 << 30)) for s, c in _split(games, workers)]
    ctx = mp.get_context('spawn')
    with ctx.Pool(workers, initializer=_init_worker) as pool:
        results = pool.map(_match_chunk, tasks)
    nw = sum(r[0] for r in results); ow = sum(r[1] for r in results); d = sum(r[2] for r in results)
    dec = nw + ow
    z = (nw - ow) / math.sqrt(dec) if dec else 0.0
    score = (nw + 0.5 * d) / games * 100 if games else 0
    print(f"\nRESULT: NNUE {nw} - OLD {ow} - draws {d}  |  NNUE score {score:.0f}%  |  "
          f"z = {z:+.2f}  |  {time.time()-t0:.0f}s", flush=True)
    if z >= 2.0:
        print("==> NNUE still clearly stronger at Hard depth. Confirmed.")
    elif z <= -2.0:
        print("==> OLD engine wins at Hard depth — the blitz result did NOT hold. Keep training.")
    else:
        print("==> Too close to call at this sample size — run more games to resolve.")

if __name__ == '__main__':
    mp.freeze_support()
    main()
