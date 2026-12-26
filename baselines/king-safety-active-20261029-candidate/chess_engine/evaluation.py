"""Classical evaluation, static exchanges, and Syzygy tablebases."""

from ._dependencies import (
    os,
)
from .board import (
    Board,
    Piece,
    _piece_activity,
    apply_move,
    board_to_fen,
    in_bounds,
    is_in_check,
    legal_moves,
    move_parts,
    pst_score,
    raw_moves,
    zobrist_hash,
)
from .config import (
    CLASSICAL_EVAL_CACHE_SIZE,
    NN_BLEND_CAP,
    PIECE_VALUE,
    PROJECT_ROOT,
    SYZYGY_PATH,
    TB_MAX_PIECES,
    TB_WIN,
    _CROSS_DIRS,
    _DIAG_DIRS,
    _KING_OFFSETS,
    _KNIGHT_OFFSETS,
)
from .network import (
    _get_net,
    runtime_evaluation_score,
)
from .state import (
    _DEFAULT_ENGINE,
    _active_engine,
)


def is_endgame(board):
    queens = minor = 0
    for r in range(8):
        for c in range(8):
            p = board.get(r, c)
            if p:
                if p.kind == 'Q': queens += 1
                elif p.kind in ('N','B','R'): minor += 1
    return queens == 0 or (queens <= 2 and minor <= 2)


_TB         = None           # opened tablebase handle, or False if unavailable


_TB_PYCHESS = None           # the python-chess module object


def _load_pychess():
    """
    Import the python-chess *package* even though this engine file is itself
    named chess.py.  We temporarily drop this file's own directory from
    sys.path and clear the cached 'chess' entry so the real package resolves.
    python-chess stays registered as 'chess'; nothing else in this project does
    `import chess` after startup (the GUI aliases it as `engine`), so it's safe.
    """
    import sys, importlib
    here = PROJECT_ROOT
    saved_path = sys.path[:]
    sys.modules.pop('chess', None)
    sys.path = [p for p in sys.path if os.path.abspath(p or '.') != here]
    try:
        pc = importlib.import_module('chess')
        importlib.import_module('chess.syzygy')
        return pc
    except Exception:
        return None
    finally:
        sys.path = saved_path


def _get_tb():
    global _TB, _TB_PYCHESS
    if _TB is None:                         # resolve once, then cache
        _TB = False
        try:
            if os.path.isdir(SYZYGY_PATH) and any(
                    f.endswith('.rtbw') for f in os.listdir(SYZYGY_PATH)):
                pc = _load_pychess()
                if pc is not None:
                    _TB_PYCHESS = pc
                    _TB = pc.syzygy.open_tablebase(SYZYGY_PATH)
        except Exception:
            _TB = False
    return _TB


def _piece_count_le(board, n):
    """True if the board has ≤ n pieces (early-exits — cheap in the midgame)."""
    g = board.grid; cnt = 0
    for r in range(8):
        row = g[r]
        for c in range(8):
            if row[c] is not None:
                cnt += 1
                if cnt > n:
                    return False
    return True


def _tb_position_info(tb, position):
    """Return rule-50-aware Syzygy information, or ``None`` if incomplete."""
    if position.is_checkmate():
        return {'raw_wdl': -2, 'effective_wdl': -2, 'dtz': 0}
    if position.is_stalemate() or position.is_insufficient_material():
        return {'raw_wdl': 0, 'effective_wdl': 0, 'dtz': 0}
    try:
        raw_wdl = int(tb.probe_wdl(position))
    except Exception:
        return None

    # Syzygy +/-1 values are cursed wins and blessed losses: theoretical
    # mates which optimal rule-50 play draws. A plain WDL result is enough for
    # all drawn classes. Decisive classes need DTZ and the live halfmove clock
    # to prove that a zeroing move arrives before a claim is possible.
    if abs(raw_wdl) < 2:
        return {'raw_wdl': raw_wdl, 'effective_wdl': 0, 'dtz': 0}
    try:
        dtz = int(tb.probe_dtz(position))
    except Exception:
        return None
    remaining = max(0, 100 - int(position.halfmove_clock))
    effective_wdl = raw_wdl if abs(dtz) <= remaining else 0
    return {'raw_wdl': raw_wdl, 'effective_wdl': effective_wdl, 'dtz': dtz}


def tb_probe_wdl(board, color):
    """Return a rule-50-aware exact score from the side-to-move viewpoint."""
    tb = _get_tb()
    if not tb or not _piece_count_le(board, TB_MAX_PIECES):
        return None
    position = _TB_PYCHESS.Board(board_to_fen(board, color))
    info = _tb_position_info(tb, position)
    if info is None:
        return None
    if info['effective_wdl'] > 0: return TB_WIN
    if info['effective_wdl'] < 0: return -TB_WIN
    return 0


def tb_best_move(board, color):
    """
    Root-only: in tablebase range, score the engine's OWN legal moves with the
    tablebase as oracle and return the best one — maximise WDL, then convert
    fastest (win) / resist longest (loss).  Returns an internal move tuple, or
    None to fall back to the normal search.
    """
    tb = _get_tb()
    if not tb or not _piece_count_le(board, TB_MAX_PIECES):
        return None
    opp = 'b' if color == 'w' else 'w'
    best, best_key = None, None
    for mv in legal_moves(board, color):
        nb = apply_move(board, *move_parts(mv))
        if nb is None:
            continue
        position = _TB_PYCHESS.Board(board_to_fen(nb, opp))
        info = _tb_position_info(tb, position)
        if info is None:
            # Partial table coverage cannot prove that the known moves are
            # optimal. Let the ordinary search compare the complete move set.
            return None
        wdl = -info['effective_wdl']         # child POV → mover POV
        raw_wdl = -info['raw_wdl']
        dtz = abs(info['dtz'])
        if wdl > 0:
            key = (wdl, -dtz, -nb.half_moves)   # win: zero fastest
        elif wdl < 0:
            key = (wdl, dtz, -nb.half_moves)    # loss: resist longest
        else:
            # All rule-50 draws are equal in outcome. Prefer a lower clock,
            # then a theoretically favorable cursed-win class.
            key = (wdl, -nb.half_moves, raw_wdl)
        if best_key is None or key > best_key:
            best_key, best = key, mv
    return best


def build_attack_map(board, color):
    """
    Returns a dict {(r,c): count} of squares attacked by `color`,
    a list of (from_r, from_c, attacker_piece, to_r, to_c) for tactical use, and a dict
    {(r,c): len(raw_moves)} so evaluate() can reuse the mobility counts
    instead of generating every piece's moves a second time.
    """
    attacks = {}
    attacker_list = []
    mobility = {}
    g = board.grid
    for r in range(8):
        for c in range(8):
            p = g[r][c]
            if p and p.color == color:
                attacked_squares, move_count = _piece_activity(board, r, c)
                mobility[(r, c)] = move_count
                for mr, mc in attacked_squares:
                    key = (mr, mc)
                    if key in attacks: attacks[key] += 1
                    else:              attacks[key]  = 1
                    attacker_list.append((r, c, p, mr, mc))
    return attacks, attacker_list, mobility


def tactical_score(board, color, atk_map, atk_list, opp_atk_map):
    """
    Reward forks, penalize hanging pieces, bonus for king attacks.
    atk_list = [(from_r, from_c, piece, to_r, to_c)] for our pieces.
    """
    opp   = 'b' if color == 'w' else 'w'
    score = 0
    g     = board.grid

    # ── Hanging piece penalty ─────────────────────────────────────────────
    for r in range(8):
        for c in range(8):
            p = g[r][c]
            if p and p.color == color:
                atkers = opp_atk_map.get((r, c), 0)
                defnds = atk_map.get((r, c), 0)
                if atkers > 0 and defnds == 0:
                    score -= PIECE_VALUE[p.kind] // 2   # undefended
                elif atkers > defnds and p.kind != 'K':
                    score -= PIECE_VALUE[p.kind] // 5   # outgunned

    # ── Fork detection ────────────────────────────────────────────────────
    # Group attacked enemy squares by the piece doing the attacking
    # Key = (from_r, from_c) of attacker
    from_sq = {}
    for fr, fc, p, mr, mc in atk_list:
        target = g[mr][mc]
        if target and target.color == opp and PIECE_VALUE[target.kind] >= 300:
            key = (fr, fc)
            if key not in from_sq: from_sq[key] = []
            from_sq[key].append(PIECE_VALUE[target.kind])

    for (fr, fc), tvals in from_sq.items():
        if len(tvals) >= 2:
            tvals.sort(reverse=True)
            score += tvals[1] // 3   # bonus = 2nd most valuable target / 3

    # ── King zone pressure ────────────────────────────────────────────────
    opp_kr, opp_kc = board.find_king(opp)
    if opp_kr is not None:
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = opp_kr + dr, opp_kc + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    score += atk_map.get((nr, nc), 0) * 5

    return score


_KING_PHASE_WEIGHTS = {'N': 1, 'B': 1, 'R': 2, 'Q': 4}


_KING_ATTACK_WEIGHTS = {'P': 1, 'N': 2, 'B': 2, 'R': 3, 'Q': 5, 'K': 2}


def _king_check_pressure(board, color, king, opp_atk_map, opp_atk_list, own_atk_map):
    """Estimate safe checking maneuvers from the existing attack lists.

    This is a bounded evaluation term, not a legal-move or mate proof. Rays
    stop at the first blocker, and defended checking squares are discounted.
    """
    kr, kc = king
    checking_squares = {}
    for kinds, ray in _SEE_RAYS[kr * 8 + kc]:
        for row, col in ray:
            checking_squares[(row, col)] = kinds
            if board.grid[row][col] is not None:
                break
    for square in _SEE_KNIGHTS[kr * 8 + kc]:
        checking_squares[square] = 'N'
    checks = {'N': 0, 'B': 0, 'R': 0, 'Q': 0}
    for _fr, _fc, piece, row, col in opp_atk_list:
        kind = piece.kind
        if kind not in checks or checks[kind] >= 2:
            continue
        if kind not in checking_squares.get((row, col), ''):
            continue
        target = board.grid[row][col]
        if target is not None and (target.color != color or target.kind == 'K'):
            continue
        defended = own_atk_map.get((row, col), 0)
        if defended:
            # A contact check can be safe against the king alone when a
            # second enemy piece protects the checking destination. The
            # moving checker itself already contributes one map attack.
            king_only = (defended == 1 and max(abs(row - kr), abs(col - kc)) == 1)
            if not (king_only and opp_atk_map.get((row, col), 0) > 1):
                continue
        checks[kind] += 1
    return min(160, checks['N'] * 25 + checks['B'] * 20
               + checks['R'] * 35 + checks['Q'] * 40)


def king_safety(board, color, endgame, opp_atk_map, opp_atk_list=None,
                attack_phase=None, pawn_files=None, own_atk_map=None):
    """Retain middlegame scoring and add material-aware endgame danger.

    Queenless positions can still contain mating attacks. Pawn-only endings
    have no shelter penalty, so the endgame king table can reward activity.
    Optional attack/placement data reuses the evaluator's existing board scans.
    """
    king = board.find_king(color)
    if king is None:
        return 0
    kr, kc = king
    score    = 0
    opp      = 'b' if color == 'w' else 'w'
    direction = -1 if color == 'w' else 1
    phase = 12
    if endgame:
        if attack_phase is None:
            attack_phase = sum(_KING_PHASE_WEIGHTS.get(piece.kind, 0)
                               for row in board.grid for piece in row
                               if piece is not None and piece.color == opp)
        phase = min(12, attack_phase)
        if phase == 0:
            return 0

    # Pawn shield
    for dc in (-1, 0, 1):
        nc, nr = kc + dc, kr + direction
        if in_bounds(nr, nc):
            p = board.get(nr, nc)
            if p and p.kind == 'P' and p.color == color:
                score += 15
            elif p and p.kind == 'P' and p.color == opp:
                score -= 20
    # Open files near king
    for dc in (-1, 0, 1):
        nc = kc + dc
        if 0 <= nc < 8:
            own_pawn = (pawn_files[nc] > 0 if pawn_files is not None else any(
                (pp := board.get(rr, nc)) and pp.kind == 'P' and pp.color == color
                for rr in range(8)))
            if not own_pawn:
                score -= 25
    # Enemy pieces swarming king zone
    king_zone_attacks = sum(
        opp_atk_map.get((kr + dr, kc + dc), 0)
        for dr in range(-2, 3) for dc in range(-2, 3)
        if in_bounds(kr + dr, kc + dc)
    )
    score -= king_zone_attacks * 8
    # King in centre (middlegame)
    if not endgame and 2 <= kc <= 5 and 2 <= kr <= 5:
        score -= 50

    # Preserve the established middlegame calibration. The new material-aware
    # terms replace the old endgame cutoff rather than retuning every phase.
    if not endgame:
        return score

    # Background exposure fades quickly as material is exchanged, allowing
    # active kings in rook endings. Concrete coordinated threats below keep
    # their weight even when few attacking pieces remain.
    score = score * phase * phase // 144
    if opp_atk_list is None:
        _attacks, opp_atk_list, _mobility = build_attack_map(board, opp)
    attackers = {}
    for fr, fc, piece, tr, tc in opp_atk_list:
        if abs(tr - kr) <= 1 and abs(tc - kc) <= 1:
            attackers[(fr, fc)] = piece.kind
    officers = sum(kind in _KING_PHASE_WEIGHTS for kind in attackers.values())
    if officers >= 2 or (officers == 1 and 'K' in attackers.values()):
        units = sum(_KING_ATTACK_WEIGHTS[kind] for kind in attackers.values())
        score -= min(350, 2 * units * units)
    # Routine checks by a distant lone rook are not a mating net. Penalizing
    # all of them would drive an otherwise active endgame king back home.
    if phase >= 3:
        if own_atk_map is None:
            own_atk_map, _pieces, _mobility = build_attack_map(board, color)
        score -= _king_check_pressure(board, color, king, opp_atk_map, opp_atk_list, own_atk_map)
    return score


def _endgame_score(g):
    """
    Endgame-only adjustment (White-positive), used by evaluate().

    Returns None when the position is a dead draw by insufficient material,
    so evaluate() can return 0 outright.  Otherwise returns a small "mop-up"
    bonus that, for the side with a decisive material edge, drives the enemy
    king toward a corner and brings the strong king in close -- the finishing
    technique for K+Q / K+R vs K.  Without it the engine shuffles a won
    endgame into the 50-move draw (outcome 0.0), which then teaches the net
    that winning endgames are draws.
    """
    wk = bk = None
    w_mat = b_mat = 0                  # material excluding kings
    w_pawn = b_pawn = 0
    w_kn = b_kn = w_bi = b_bi = 0
    w_major = b_major = 0              # rooks + queens
    bishop_colors = []
    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if not p:
                continue
            k = p.kind
            if k == 'K':
                if p.color == 'w': wk = (r, c)
                else:              bk = (r, c)
                continue
            if p.color == 'w':
                w_mat += PIECE_VALUE[k]
                if   k == 'P': w_pawn  += 1
                elif k == 'N': w_kn    += 1
                elif k == 'B':
                    w_bi += 1; bishop_colors.append((r + c) & 1)
                else:          w_major += 1
            else:
                b_mat += PIECE_VALUE[k]
                if   k == 'P': b_pawn  += 1
                elif k == 'N': b_kn    += 1
                elif k == 'B':
                    b_bi += 1; bishop_colors.append((r + c) & 1)
                else:          b_major += 1

    if wk is None or bk is None:
        return 0

    w_minor = w_kn + w_bi
    b_minor = b_kn + b_bi

    # ── Insufficient material → dead draw ─────────────────────────────────
    if w_pawn == 0 and b_pawn == 0 and w_major == 0 and b_major == 0:
        # Bare kings and exactly one minor cannot produce any mating position.
        if w_minor + b_minor <= 1:
            return None
        # With bishops only, the position is dead iff every bishop lives on
        # the same square colour. Opposite-colour bishops and any knights can
        # still reach a mate with cooperation, even if mate cannot be forced.
        if w_kn + b_kn == 0 and len(set(bishop_colors)) == 1:
            return None

    # ── Mop-up: only with a decisive (≈rook+) material edge ────────────────
    diff = w_mat - b_mat
    if abs(diff) < 400:
        return 0

    strong_k, weak_k = (wk, bk) if diff > 0 else (bk, wk)
    wr, wc = weak_k
    cmd   = max(3 - wr, wr - 4) + max(3 - wc, wc - 4)   # losing king → corner
    kdist = abs(strong_k[0] - weak_k[0]) + abs(strong_k[1] - weak_k[1])
    mop   = int(4.7 * cmd + 1.6 * (14 - kdist))         # corner it + close in
    return mop if diff > 0 else -mop


_CLASSICAL_EVAL_CACHE = _DEFAULT_ENGINE.classical_eval_cache


def _evaluate_uncached(board, color='w', nn_weight_override=None,
                       return_details=False):
    """
    Positive = good for White, negative = good for Black.
    color is the actual side to move, used to order the NNUE perspectives.
    Material + PST + pawn structure + king safety + mobility +
    bishop pair + rook files + forks + hanging pieces + endgame mop-up.
    """
    # One scan: endgame detection + pawn-structure tables (column counts,
    # per-column rows, pawns per square colour). Replaces the per-pawn /
    # per-bishop / per-rook full-board rescans the profiler flagged.
    g = board.grid
    queens = minor = 0
    pawn_cols = {'w': [0]*8, 'b': [0]*8}
    pawn_rows = {'w': [[] for _ in range(8)], 'b': [[] for _ in range(8)]}
    pawn_sqc  = {'w': [0, 0], 'b': [0, 0]}
    king_attack_phase = {'w': 0, 'b': 0}
    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if p:
                k = p.kind
                if k == 'Q':
                    queens += 1
                    king_attack_phase[p.color] += _KING_PHASE_WEIGHTS[k]
                elif k in ('N','B','R'):
                    minor += 1
                    king_attack_phase[p.color] += _KING_PHASE_WEIGHTS[k]
                elif k == 'P':
                    pc = p.color
                    pawn_cols[pc][c] += 1
                    pawn_rows[pc][c].append(r)
                    pawn_sqc[pc][(r + c) % 2] += 1
    endgame   = queens == 0 or (queens <= 2 and minor <= 2)
    score     = 0
    w_bishops = b_bishops = 0
    w_mob = b_mob = 0

    # Build attack maps once for the whole evaluation (also yields mobility)
    w_atk, w_atk_list, w_mobility = build_attack_map(board, 'w')
    b_atk, b_atk_list, b_mobility = build_attack_map(board, 'b')

    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if p is None:
                continue
            sign = 1 if p.color == 'w' else -1
            val  = PIECE_VALUE[p.kind]
            val += pst_score(p.kind, p.color, r, c, endgame)
            # Mobility (pseudo-legal) — reused from the attack-map pass
            if p.color == 'w': w_mob += w_mobility[(r, c)]
            else:              b_mob += b_mobility[(r, c)]

            if p.kind == 'P':
                opp_c = 'b' if p.color == 'w' else 'w'
                own_cols = pawn_cols[p.color]
                # Doubled pawns
                if own_cols[c] > 1: val -= 25
                # Isolated pawns
                neighbour = ((c > 0 and own_cols[c-1] > 0) or
                             (c < 7 and own_cols[c+1] > 0))
                if not neighbour: val -= 20
                # Passed pawn: no enemy pawn ahead on this or adjacent files
                # (same row ranges as the original scan: rows 1..r-1 for
                # white, rows r+1..7 for black)
                opp_rows = pawn_rows[opp_c]
                if p.color == 'w':
                    passed = not any(0 < rr < r
                                     for dc in (-1, 0, 1) if 0 <= c + dc < 8
                                     for rr in opp_rows[c + dc])
                else:
                    passed = not any(rr > r
                                     for dc in (-1, 0, 1) if 0 <= c + dc < 8
                                     for rr in opp_rows[c + dc])
                if passed:
                    advance = (6 - r) if p.color == 'w' else (r - 1)
                    val += 20 + advance * 15
                    # Extra bonus if supported by own pieces
                    own_atk = w_atk if p.color == 'w' else b_atk
                    if own_atk.get((r, c), 0) > 0:
                        val += 10

            elif p.kind == 'B':
                if p.color == 'w': w_bishops += 1
                else:              b_bishops += 1
                # Penalty for pawns on same colour
                val -= pawn_sqc[p.color][(r + c) % 2] * 3

            elif p.kind == 'R':
                own_p = pawn_cols[p.color][c] > 0
                opp_p = pawn_cols['b' if p.color == 'w' else 'w'][c] > 0
                if not own_p and not opp_p: val += 30
                elif not own_p:             val += 15
                # Rook on 7th rank
                seventh = 1 if p.color == 'w' else 6
                if r == seventh: val += 20

            elif p.kind == 'N':
                opp_c = 'b' if p.color == 'w' else 'w'
                dirn  = 1 if p.color == 'w' else -1
                # Outpost
                centre = {(2,2),(2,3),(2,4),(2,5),(3,2),(3,3),(3,4),(3,5),
                          (4,2),(4,3),(4,4),(4,5),(5,2),(5,3),(5,4),(5,5)}
                if (r, c) in centre:
                    nr = r + dirn
                    attackable = any(
                        (pp := g[nr][c+dc]) and pp.kind=='P' and pp.color==opp_c
                        for dc in (-1, 1) if 0 <= nr < 8 and 0 <= c + dc < 8
                    )
                    if not attackable: val += 20

            score += sign * val

    if w_bishops >= 2: score += 40
    if b_bishops >= 2: score -= 40

    # Mobility already counted inline above
    score += (w_mob - b_mob) * 2

    # King safety (uses attack maps)
    score += king_safety(board, 'w', endgame, b_atk, b_atk_list,
                         king_attack_phase['b'], pawn_cols['w'], w_atk)
    score -= king_safety(board, 'b', endgame, w_atk, w_atk_list,
                         king_attack_phase['w'], pawn_cols['b'], b_atk)

    # Tactical: forks and hanging pieces
    score += tactical_score(board, 'w', w_atk, w_atk_list, b_atk)
    score -= tactical_score(board, 'b', b_atk, b_atk_list, w_atk)

    # ── Neural network blend (if trained) ────────────────────────────────
    net = None
    if nn_weight_override is None:
        net = _get_net()
        # Old test doubles and legacy callers without eval_blend retain the
        # earlier behavior. Real checkpoints migrate to an explicit blend.
        nn_weight = getattr(
            net, 'eval_blend', min(NN_BLEND_CAP, net.games_trained / 500.0))
    else:
        nn_weight = float(nn_weight_override)
    if not 0.0 <= nn_weight <= 1.0:
        raise ValueError('NNUE evaluation blend must be between 0 and 1')
    classical_cp = score
    nn_score = 0
    if nn_weight > 0.0:
        if net is None:
            net = _get_net()
        nn_score  = net.predict(board, color)

    # ── Endgame finishing knowledge (dead-draw detection + mop-up) ────────
    # Applied after the NN blend so the hand-coded technique isn't diluted by
    # the fuzzy value net: a dead draw is exactly 0, and the mop-up term must
    # survive at full strength to actually corner the lone king.
    post_blend_cp = 0
    forced_cp = None
    if endgame:
        adj = _endgame_score(g)
        if adj is None:
            forced_cp = 0             # insufficient material: dead draw
        else:
            post_blend_cp = adj

    score = runtime_evaluation_score(
        classical_cp, nn_score, nn_weight, post_blend_cp, forced_cp)
    if return_details:
        return score, {
            'contract': 'runtime_cp_v1',
            'classical_cp': int(classical_cp),
            'neural_cp': int(nn_score),
            'blend': float(nn_weight),
            'post_blend_cp': int(post_blend_cp),
            'forced_cp': forced_cp,
        }
    return score


def evaluate(board, color='w', nn_weight_override=None, return_details=False):
    """Return the runtime evaluation, reusing placement-only classical work."""
    # Mobility includes castling and en-passant opportunities, so the cache
    # must distinguish those rights even though the numerical score is
    # otherwise independent of the side to move.
    piece_key = zobrist_hash(board, 'b')
    slot = piece_key % CLASSICAL_EVAL_CACHE_SIZE
    entry = _active_engine().classical_eval_cache.get(slot)
    if entry is not None and entry[0] == piece_key:
        classical_cp, post_blend_cp, forced_cp = entry[1:]
    else:
        _score, details = _evaluate_uncached(
            board, color, nn_weight_override=0.0, return_details=True)
        classical_cp = details['classical_cp']
        post_blend_cp = details['post_blend_cp']
        forced_cp = details['forced_cp']
        _active_engine().classical_eval_cache[slot] = (
            piece_key, classical_cp, post_blend_cp, forced_cp)

    net = None
    if nn_weight_override is None:
        net = _get_net()
        nn_weight = getattr(
            net, 'eval_blend', min(NN_BLEND_CAP, net.games_trained / 500.0))
    else:
        nn_weight = float(nn_weight_override)
    if not 0.0 <= nn_weight <= 1.0:
        raise ValueError('NNUE evaluation blend must be between 0 and 1')
    nn_score = 0
    if nn_weight > 0.0:
        if net is None:
            net = _get_net()
        nn_score = net.predict(board, color)
    score = runtime_evaluation_score(
        classical_cp, nn_score, nn_weight, post_blend_cp, forced_cp)
    if return_details:
        return score, {
            'contract': 'runtime_cp_v1',
            'classical_cp': int(classical_cp),
            'neural_cp': int(nn_score),
            'blend': float(nn_weight),
            'post_blend_cp': int(post_blend_cp),
            'forced_cp': forced_cp,
        }
    return score


def _jump_targets(offsets):
    return tuple(
        tuple((r + dr, c + dc) for dr, dc in offsets
              if 0 <= r + dr < 8 and 0 <= c + dc < 8)
        for r in range(8) for c in range(8))


def _exchange_rays():
    rays = []
    directions = [(direction, 'BQ') for direction in _DIAG_DIRS]
    directions += [(direction, 'RQ') for direction in _CROSS_DIRS]
    for r in range(8):
        for c in range(8):
            square_rays = []
            for (dr, dc), kinds in directions:
                ray = []
                nr, nc = r + dr, c + dc
                while 0 <= nr < 8 and 0 <= nc < 8:
                    ray.append((nr, nc))
                    nr += dr
                    nc += dc
                square_rays.append((kinds, tuple(ray)))
            rays.append(tuple(square_rays))
    return tuple(rays)


_SEE_KNIGHTS = _jump_targets(_KNIGHT_OFFSETS)
_SEE_KINGS = _jump_targets(_KING_OFFSETS)
_SEE_RAYS = _exchange_rays()


def _least_attacker(board, tr, tc, color):
    """Find the least valuable legal recapturer of an occupied exchange square.

    Inspect attacks toward the target instead of generating moves for every
    piece. Reread ray occupancy on every exchange so newly exposed sliders
    remain visible. Equal-value attackers retain the original row/column order.
    """
    g = board.grid
    candidates = []
    pawn_row = tr + (1 if color == 'w' else -1)
    if 0 <= pawn_row < 8:
        for c in (tc - 1, tc + 1):
            if 0 <= c < 8:
                p = g[pawn_row][c]
                if p is not None and p.color == color and p.kind == 'P':
                    candidates.append((PIECE_VALUE['P'], pawn_row, c))

    square = tr * 8 + tc
    for r, c in _SEE_KNIGHTS[square]:
        p = g[r][c]
        if p is not None and p.color == color and p.kind == 'N':
            candidates.append((PIECE_VALUE['N'], r, c))
    for r, c in _SEE_KINGS[square]:
        p = g[r][c]
        if p is not None and p.color == color and p.kind == 'K':
            candidates.append((PIECE_VALUE['K'], r, c))
    for kinds, ray in _SEE_RAYS[square]:
        for r, c in ray:
            p = g[r][c]
            if p is not None:
                if p.color == color and p.kind in kinds:
                    candidates.append((PIECE_VALUE[p.kind], r, c))
                break

    candidates.sort()
    captured = g[tr][tc]
    for value, r, c in candidates:
        p = g[r][c]
        g[r][c] = None
        g[tr][tc] = p
        try:
            legal = not is_in_check(board, color)
        finally:
            g[r][c] = p
            g[tr][tc] = captured
        if legal:
            return r, c, value
    return None


class _ExchangeBoard:
    """Reusable board-view type for exchange-local grids, without Board history."""
    __slots__ = ('grid', 'en_passant')

    def __init__(self, grid):
        self.grid = grid
        self.en_passant = None

    def get(self, r, c):
        return self.grid[r][c]

    def set(self, r, c, piece):
        self.grid[r][c] = piece

    find_king = Board.find_king


def see(board, to_r, to_c, target_val, from_r, from_c, attacker_val,
        flag=None, promotion=None):
    """
    Static Exchange Evaluation.
    Returns material gain (positive = winning, negative = losing).
    Works on a lightweight square-copy to avoid full Board.copy() overhead.
    """
    # Work on a simple grid copy (list of lists of pieces)
    grid = [row[:] for row in board.grid]

    gain = [target_val]

    # First capture: move from_r,from_c -> to_r,to_c
    attacker      = grid[from_r][from_c]
    if flag == 'ep':
        grid[from_r][to_c] = None
    if attacker.kind == 'P' and to_r in (0, 7):
        promotion = promotion or 'Q'
        gain[0] += PIECE_VALUE[promotion] - PIECE_VALUE['P']
        attacker = Piece(promotion, attacker.color)
        attacker_val = PIECE_VALUE[promotion]
    grid[to_r][to_c] = attacker
    grid[from_r][from_c] = None
    color = attacker.color
    on_square_value = attacker_val

    b = _ExchangeBoard(grid)

    while True:
        color = 'b' if color == 'w' else 'w'
        result = _least_attacker(b, to_r, to_c, color)
        if result is None:
            break
        ar, ac, aval = result
        # The recapturer wins the piece CURRENTLY on the target square.
        # Its own value is only at risk on the following exchange.
        gain.append(on_square_value - gain[-1])
        att = b.get(ar, ac)
        if att.kind == 'P' and to_r in (0, 7):
            gain[-1] += PIECE_VALUE['Q'] - PIECE_VALUE['P']
            att = Piece('Q', color)
            aval = PIECE_VALUE['Q']
        b.set(to_r, to_c, att)
        b.set(ar, ac, None)
        on_square_value = aval
        if len(gain) >= 32:
            break

    for depth in range(len(gain) - 1, 0, -1):
        gain[depth - 1] = -max(-gain[depth - 1], gain[depth])

    return gain[0]


def see_capture(board, move, cache=None):
    """Return SEE value for a capture move. 0 for non-captures."""
    if cache is not None and move in cache:
        return cache[move]
    r0, c0, r1, c1, flag, promotion = move_parts(move)
    victim = board.get(r1, c1)
    if victim is None and flag != 'ep':
        return 0
    target_val  = 100 if flag == 'ep' else PIECE_VALUE[victim.kind]
    attacker    = board.get(r0, c0)
    value = see(board, r1, c1, target_val, r0, c0,
                PIECE_VALUE[attacker.kind], flag, promotion)
    if cache is not None:
        cache[move] = value
    return value


def is_losing_capture(board, move, cache=None):
    return see_capture(board, move, cache) < 0


def piece_is_hanging(board, move):
    """
    Fast: does the piece land where a CHEAPER enemy can take it?
    Uses pre-move board — no copy needed.
    """
    r0, c0, r1, c1, flag, _promotion = move_parts(move)
    piece = board.get(r0, c0)
    if piece is None or flag in ('castle_k', 'castle_q'):
        return False
    opp = 'b' if piece.color == 'w' else 'w'
    for r in range(8):
        for c in range(8):
            if (r, c) == (r0, c0):
                continue
            p = board.get(r, c)
            if p and p.color == opp and PIECE_VALUE[p.kind] <= PIECE_VALUE[piece.kind]:
                for mr, mc, _ in raw_moves(board, r, c):
                    if (mr, mc) == (r1, c1):
                        return True
    return False
