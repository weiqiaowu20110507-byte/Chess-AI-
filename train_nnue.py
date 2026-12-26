"""
Teacher-distillation + promotion loop for the NNUE engine.

The OLD engine (chess.py) labels positions with its *search* eval; the NNUE
(chess_nnue.py) distills those labels into its own static eval. After each
distillation round the NNUE plays a match vs the old engine. Once the NNUE
beats the old engine by a clear margin (z >= PROMOTE_Z), teacher distillation
STOPS — from there you grow it by self-play:

    python3 chess_nnue.py --train

Parallelism: the labeling phase and the match are both embarrassingly parallel
(every position / game is independent), so they run across WORKERS processes.
Each engine pins torch to a single thread, so WORKERS=4 == 4 cores busy — no
nested processes, no thread oversubscription.

Usage:
    python3 train_nnue.py            # full run (long), 4 workers
    python3 train_nnue.py --smoke    # tiny run, just verifies the pipeline
"""
import importlib.util
import os, sys, time, random, math
import multiprocessing as mp
import numpy as np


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


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
old_engine = _load_local_module(
    'legacy_chess_engine', os.path.join(PROJECT_ROOT, 'pythonengine', 'chess.py'))
new_engine = _load_local_module(
    'chess_nnue', os.path.join(PROJECT_ROOT, 'chess_nnue.py'))

SMOKE = "--smoke" in sys.argv

WORKERS       = 1    if SMOKE else 4      # parallel label/match processes (fanless Air ceiling)
POS_PER_ROUND = 200  if SMOKE else 3000   # teacher-labeled positions / round
BATCH         = 128  if SMOKE else 256
MATCH_GAMES   = 6    if SMOKE else 40     # evaluation games / round
MATCH_TPM     = 0.15 if SMOKE else 0.30   # seconds / move in the match
LABEL_DEPTH   = 2    if SMOKE else 3      # old-engine search depth for labels
MAX_ROUNDS    = 1    if SMOKE else 1000
PROMOTE_Z     = 2.0                       # NNUE must beat old by this z to graduate
TEACHER_SCALE = 600.0                     # centipawns -> tanh scale
INF = float('inf')


def _apply_old_move(board, move):
    """Apply either engine's move representation to the legacy engine."""
    r0, c0, r1, c1, flag, promotion = new_engine.move_parts(move)
    return old_engine.apply_move(board, r0, c0, r1, c1, flag, promotion or 'Q')


def _apply_new_move(board, move):
    """Apply either engine's move representation to the NNUE engine."""
    return new_engine.apply_move(board, *new_engine.move_parts(move))


def random_position():
    """A varied position via a few random plies. Returns (board, side_to_move)."""
    b = old_engine.Board(); turn = 'w'
    for _ in range(random.randint(4, 28)):
        mvs = old_engine.legal_moves(b, turn)
        if not mvs:
            break
        nb = old_engine.apply_move(b, *random.choice(mvs))
        if nb is None:
            continue
        b = nb; turn = 'b' if turn == 'w' else 'w'
    return b, turn

def teacher_label(b, turn):
    """Old engine's depth-limited search eval, as a white-positive tanh target."""
    val, _ = old_engine.negamax(b, LABEL_DEPTH, -INF, INF, turn, time.time() + 1.0)
    cp = val if turn == 'w' else -val
    return float(np.tanh(cp / TEACHER_SCALE))

# ── worker functions (top-level so they pickle cleanly under spawn) ────────────

def _init_worker():
    """Belt-and-suspenders: keep each worker single-threaded so 4 workers == 4 cores."""
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

def _label_chunk(args):
    """Generate + teacher-label `count` positions. Returns list of (encoding, target)."""
    seed, count = args
    random.seed(seed); np.random.seed(seed % (2**31 - 1))
    out = []
    for _ in range(count):
        b, turn = random_position()
        try:
            target = teacher_label(b, turn)
        except Exception:
            continue
        out.append((new_engine.encode_board(b, 'w'), target))
    return out

def _play_one_game(nnue_white, tpm):
    """One NNUE-vs-old game on lock-step boards. Returns 'nnue' | 'old' | 'draw'."""
    ob = old_engine.Board(); nb = new_engine.Board(); turn = 'w'
    for _ in range(4):                                  # random opening, both boards
        mvs = old_engine.legal_moves(ob, turn)
        if not mvs:
            break
        mv = random.choice(mvs)
        o2 = _apply_old_move(ob, mv); n2 = _apply_new_move(nb, mv)
        if o2 is None or n2 is None:
            break
        ob, nb, turn = o2, n2, ('b' if turn == 'w' else 'w')
    res = 'draw'
    for _ in range(200):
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
    """Play `count` games starting at global index `start` (keeps color alternation)."""
    start, count, tpm, seed = args
    random.seed(seed)
    nw = ow = d = 0
    for i in range(count):
        res = _play_one_game(((start + i) % 2 == 0), tpm)
        nw += res == 'nnue'; ow += res == 'old'; d += res == 'draw'
    return nw, ow, d

def _split(total, parts):
    """Split `total` items into up to `parts` near-equal (start, count) chunks."""
    base, rem, start, out = total // parts, total % parts, 0, []
    for w in range(parts):
        c = base + (1 if w < rem else 0)
        if c:
            out.append((start, c)); start += c
    return out

# ── round = distill (teach) + match (test) ─────────────────────────────────────

def distill_round(net):
    if WORKERS > 1:
        tasks = [(random.randrange(1 << 30), c) for _, c in _split(POS_PER_ROUND, WORKERS)]
        ctx = mp.get_context('spawn')
        with ctx.Pool(WORKERS, initializer=_init_worker) as pool:
            chunks = pool.map(_label_chunk, tasks)
        samples = [s for c in chunks for s in c]
    else:
        samples = _label_chunk((random.randrange(1 << 30), POS_PER_ROUND))
    random.shuffle(samples)
    for i in range(0, len(samples), BATCH):
        net.batch_train(samples[i:i + BATCH])
    net.games_trained += max(20, POS_PER_ROUND // 50)   # ramp the NN blend in
    net.save()
    return len(samples)

def play_match(games, tpm):
    """NNUE vs old engine across WORKERS processes. Returns (nnue_wins, old_wins, draws)."""
    if WORKERS > 1:
        tasks = [(start, c, tpm, random.randrange(1 << 30))
                 for start, c in _split(games, WORKERS)]
        ctx = mp.get_context('spawn')
        with ctx.Pool(WORKERS, initializer=_init_worker) as pool:
            results = pool.map(_match_chunk, tasks)
        return tuple(sum(r[k] for r in results) for k in range(3))
    nw = ow = d = 0
    for g in range(games):
        res = _play_one_game((g % 2 == 0), tpm)
        nw += res == 'nnue'; ow += res == 'old'; d += res == 'draw'
    return nw, ow, d

def main():
    net = new_engine._get_net()
    rng_restored = net.restore_training_rng()
    print(f"NNUE start (games_trained={net.games_trained}) — "
          f"{'SMOKE' if SMOKE else 'FULL'} run, {WORKERS} worker(s) | "
          f"model v{net.model_version}, step {net.training_steps} | "
          f"RNG {'restored' if rng_restored else 'fresh'}", flush=True)
    for rnd in range(1, MAX_ROUNDS + 1):
        t0 = time.time()
        n = distill_round(net)
        nw, ow, d = play_match(MATCH_GAMES, MATCH_TPM)
        dec = nw + ow
        z = (nw - ow) / math.sqrt(dec) if dec else 0.0
        print(f"round {rnd}: distilled {n} | match NNUE {nw}-{ow}-{d} z={z:.2f} "
              f"(games_trained={net.games_trained}) | {time.time()-t0:.0f}s", flush=True)
        if z >= PROMOTE_Z:
            print("\n*** NNUE surpassed the old engine — teacher distillation STOPPED. ***")
            print("Grow it from here by self-play:  python3 chess_nnue.py --train")
            return
    if not SMOKE:
        print("Hit MAX_ROUNDS without promotion — keep running, or raise LABEL_DEPTH.")

if __name__ == '__main__':
    mp.freeze_support()
    main()
