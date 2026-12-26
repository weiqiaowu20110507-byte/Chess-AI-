"""Move ordering, staged generation, alpha-beta search, and telemetry."""

from ._dependencies import (
    time,
)
from .board import (
    draw_status,
    has_legal_move,
    in_bounds,
    is_in_check,
    legal_moves,
    make_move,
    move_parts,
    move_uci,
    pseudo_legal_moves,
    raw_moves,
    tt_hash,
    unmake_move,
    zobrist_hash,
)
from .book import (
    opening_book_move,
)
from .config import (
    FUTILITY_MARGIN,
    HISTORY_MAX,
    LMR_DEEP_DEPTH,
    LMR_LATE_MOVE_THRESHOLD,
    LMR_MIN_DEPTH,
    LMR_MOVE_THRESHOLD,
    MATE_SCORE,
    MATE_THRESHOLD,
    MAX_PLY,
    NULL_REDUCTION,
    PIECE_VALUE,
    PROMOTION_PIECES,
    PVS_MIN_DEPTH,
    TIME_LIMIT,
    TT_MOVE_HINT_SIZE,
    TT_SIZE,
    USE_PVS,
)
from .evaluation import (
    evaluate,
    is_endgame,
    is_losing_capture,
    see_capture,
    tb_best_move,
    tb_probe_wdl,
)
from .network import (
    _get_net,
)
from .state import (
    SearchCancelled,
    SearchContext,
    _DEFAULT_ENGINE,
    _active_engine,
)


_TT = _DEFAULT_ENGINE.tt


_TT_MOVE_HINTS = _DEFAULT_ENGINE.move_hints


def tt_store(key, depth, flag, value, move, ply=0):
    # Store distance from this position, independent of the current root.
    if value >= MATE_THRESHOLD:
        value += ply
    elif value <= -MATE_THRESHOLD:
        value -= ply
    _active_engine().tt[key % TT_SIZE] = (key, depth, flag, value, move)


def tt_probe(key, depth, alpha, beta, ply=0):
    entry = _active_engine().tt.get(key % TT_SIZE)
    if entry is None or entry[0] != key:   # strict full-key collision check
        return None, None
    _, stored_depth, flag, value, move = entry
    if value >= MATE_THRESHOLD:
        value -= ply
    elif value <= -MATE_THRESHOLD:
        value += ply
    if stored_depth >= depth:              # only trust deep enough entries
        if flag == 'exact':                    return value, move
        if flag == 'lower' and value >= beta:  return value, move
        if flag == 'upper' and value <= alpha: return value, move
    return None, move                      # move hint only, no score


def tt_hint_new_generation():
    """Age position-only ordering hints at the start of a root search."""
    owner = _active_engine()
    owner.hint_generation = (owner.hint_generation + 1) & 0xffff


def tt_hint_store(key, depth, move):
    """Store a draw-insensitive move-ordering hint, never a reusable score."""
    if move is None:
        return
    slot = key % TT_MOVE_HINT_SIZE
    previous = _active_engine().move_hints.get(slot)
    if (previous is None or previous[2] != _active_engine().hint_generation
            or depth >= previous[1]):
        _active_engine().move_hints[slot] = (key, int(depth), _active_engine().hint_generation, move)


def tt_hint_probe(key):
    entry = _active_engine().move_hints.get(key % TT_MOVE_HINT_SIZE)
    return entry[3] if entry is not None and entry[0] == key else None


_KILLERS = _DEFAULT_ENGINE.killers


_HISTORY = _DEFAULT_ENGINE.history


def update_history(color, move, bonus):
    """Update a quiet-move history score with bounded positive/negative credit."""
    r0, c0, r1, c1, _flag, _promotion = move_parts(move)
    current = _active_engine().history[color][r0][c0][r1][c1]
    _active_engine().history[color][r0][c0][r1][c1] = max(
        -HISTORY_MAX, min(HISTORY_MAX, current + bonus))


def update_killer(ply, move):
    if ply >= len(_active_engine().killers):
        return
    if _active_engine().killers[ply][0] != move:
        _active_engine().killers[ply][1] = _active_engine().killers[ply][0]
        _active_engine().killers[ply][0] = move


def move_score(board, move, ply=0, tt_move=None, color='w', see_cache=None):
    r0, c0, r1, c1, flag, promotion = move_parts(move)
    attacker = board.get(r0, c0)
    victim   = board.get(r1, c1)
    score    = 0

    # TT move first — always search this first
    if move == tt_move:
        return 1_000_000

    # Captures: winning/equal captures first, then quiet, losing captures last
    if victim or flag == 'ep':
        see_val    = see_capture(board, move, see_cache)
        if see_val > 0:
            score += 100_000 + see_val        # winning capture
        elif see_val == 0:
            score += 50_000                   # equal exchange
        else:
            score += -100_000 + see_val       # losing captures follow quiet moves

    # promotions
    if attacker.kind == 'P' and (r1 == 0 or r1 == 7):
        score += 80_000 + PIECE_VALUE[promotion or 'Q']

    # castling
    if flag in ('castle_k', 'castle_q'):
        score += 5_000

    # killer moves (quiet moves that caused beta cutoffs)
    if ply < 64:
        if move == _active_engine().killers[ply][0]: score += 9_000
        elif move == _active_engine().killers[ply][1]: score += 8_000

    # history heuristic for quiet moves
    if not victim and flag not in ('ep',):
        score += _active_engine().history[color][r0][c0][r1][c1]

    # centre
    if (r1, c1) in ((3,3),(3,4),(4,3),(4,4)):
        score += 50

    return score


def order_moves(board, moves, ply=0, tt_move=None, color='w', see_cache=None):
    return sorted(moves,
                  key=lambda m: move_score(
                      board, m, ply, tt_move, color, see_cache),
                  reverse=True)


def _pseudo_legal_hint(board, color, move):
    """Reject stale ordering hints before they reach make_move()."""
    if move is None:
        return None
    r0, c0, r1, c1, flag, promotion = move_parts(move)
    if not (in_bounds(r0, c0) and in_bounds(r1, c1)):
        return None
    piece = board.grid[r0][c0]
    if piece is None or piece.color != color:
        return None
    is_promotion = piece.kind == 'P' and r1 in (0, 7)
    if is_promotion:
        promotion = promotion or 'Q'
        if promotion not in PROMOTION_PIECES:
            return None
    elif promotion is not None:
        return None
    if (r1, c1, flag) not in raw_moves(board, r0, c0):
        return None
    return (r0, c0, r1, c1, flag, promotion)


def staged_moves(board, color, ply=0, tt_move=None, position_hint=None, see_cache=None):
    """Yield candidates in stages, validating legality once in the search loop.

    Each yield leaves the board unchanged. Callers must undo a candidate before
    advancing the iterator, since later stages are generated only when needed.
    """
    hint = (_pseudo_legal_hint(board, color, tt_move)
            or _pseudo_legal_hint(board, color, position_hint))
    if hint is not None:
        yield hint

    good, losing = [], []
    for move in pseudo_legal_moves(board, color, tactical_only=True):
        if move == hint:
            continue
        if move[5] is not None or see_capture(board, move, see_cache) >= 0:
            good.append(move)
        else:
            losing.append(move)
    yield from order_moves(board, good, ply=ply, color=color, see_cache=see_cache)

    quiet = (move for move in pseudo_legal_moves(board, color, quiet_only=True)
             if move != hint)
    yield from order_moves(board, quiet, ply=ply, color=color, see_cache=see_cache)
    yield from order_moves(board, losing, ply=ply, color=color, see_cache=see_cache)


def quiescence(board, alpha, beta, color, depth=0, deadline=float('inf'), ply=0):
    stats = getattr(_active_engine().search_local, 'stats', None)
    if stats is not None:
        stats['qnodes'] += 1
        cancel_event = stats.get('cancel_event')
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelled()
    if time.perf_counter() >= deadline:
        raise TimeoutError()
    opp = 'b' if color == 'w' else 'w'

    in_check = is_in_check(board, color)
    if in_check:
        moves = legal_moves(board, color)
        if not moves:
            return -MATE_SCORE + ply
        if draw_status(board, color, moves):
            return 0
    else:
        # An empty tactical list is common and is not stalemate. A one-move
        # mobility probe keeps terminal correctness without building every
        # quiet move before quiescence filters it away.
        if not has_legal_move(board, color):
            return 0
        if draw_status(board, color):
            return 0
    if depth == 0 and ply > 0:
        tb_val = tb_probe_wdl(board, color)
        if tb_val is not None:
            return tb_val
    if ply >= MAX_PLY:
        return evaluate(board, color) * (1 if color == 'w' else -1)

    if not in_check:
        stand_pat = evaluate(board, color) * (1 if color == 'w' else -1)
        if stand_pat >= beta: return stand_pat
        if stand_pat > alpha: alpha = stand_pat
        if depth >= 6: return alpha

    # In check: search all evasions; otherwise captures + promotions
    if in_check:
        candidates = moves
    else:
        # The loop below already makes each candidate and verifies king
        # safety. Avoid doing the same make/unmake in a legal-list prepass.
        candidates = pseudo_legal_moves(board, color, tactical_only=True)

    see_cache = {}
    candidates = order_moves(board, candidates, color=color, see_cache=see_cache)

    for move in candidates:
        r0, c0, r1, c1, flag, promotion = move_parts(move)
        is_cap = board.get(r1, c1) is not None or flag == 'ep'
        is_promo = board.get(r0, c0).kind == 'P' and r1 in (0, 7)
        losing = (is_cap and not in_check and not is_promo and depth > 0
                  and is_losing_capture(board, move, see_cache))
        u = make_move(board, r0, c0, r1, c1, flag, promotion)
        if u is None: continue
        try:
            if losing and not is_in_check(board, opp):
                continue
            score = -quiescence(board, -beta, -alpha, opp, depth + 1, deadline, ply + 1)
        finally:
            unmake_move(board, u)
        if score >= beta: return score
        if score > alpha: alpha = score

    return alpha


def lmr_reduction(depth, move_index):
    if depth < LMR_MIN_DEPTH or move_index < LMR_MOVE_THRESHOLD:
        return 0
    if depth >= LMR_DEEP_DEPTH and move_index >= LMR_LATE_MOVE_THRESHOLD:
        return 2
    return 1


_SEARCH_LOCAL = _DEFAULT_ENGINE.search_local


def principal_variation(board, color, max_length):
    """Return the currently stored legal TT line as UCI moves."""
    current = board.copy()
    line = []
    seen = set()
    for _ in range(max(0, max_length)):
        key = tt_hash(current, color)
        if key in seen:
            break
        seen.add(key)
        entry = _active_engine().tt.get(key % TT_SIZE)
        if entry is None or entry[0] != key or entry[4] is None:
            break
        move = entry[4]
        undo = make_move(current, *move_parts(move))
        if undo is None:
            break
        line.append(move_uci(move))
        color = 'b' if color == 'w' else 'w'
    return line


def _progress_info(board, color, completed_depth, score, move):
    stats = _active_engine().search_local.stats
    elapsed = time.perf_counter() - stats['started']
    nodes = stats['main_nodes'] + stats['qnodes']
    pv = principal_variation(board, color, completed_depth)
    if not pv and move is not None:
        pv = [move_uci(move)]
    return {
        'source': 'search',
        'completed_depth': completed_depth,
        'score': score,
        'main_nodes': stats['main_nodes'],
        'qnodes': stats['qnodes'],
        'nodes': nodes,
        'elapsed_seconds': elapsed,
        'nps': nodes / elapsed if elapsed > 0 else 0.0,
        'move': move_uci(move) if move is not None else None,
        'pv': pv,
    }


def _finish_search(move, return_info, source, completed_depth=0,
                   score=None, timed_out=False, cancelled=False, pv=None):
    """Finalize telemetry without changing the traditional move-only API."""
    stats = _active_engine().search_local.stats
    elapsed = time.perf_counter() - stats['started']
    main_nodes = stats['main_nodes']
    qnodes = stats['qnodes']
    info = {
        'source': source,
        'completed_depth': completed_depth,
        'score': score,
        'main_nodes': main_nodes,
        'qnodes': qnodes,
        'nodes': main_nodes + qnodes,
        'elapsed_seconds': elapsed,
        'nps': ((main_nodes + qnodes) / elapsed if elapsed > 0 else 0.0),
        'timed_out': bool(timed_out),
        'cancelled': bool(cancelled),
        'requested_time_seconds': stats['requested_time_seconds'],
        'requested_max_depth': stats['requested_max_depth'],
        'pvs_null_window_searches': stats['pvs_null_window_searches'],
        'pvs_researches': stats['pvs_researches'],
        'lmr_researches': stats['lmr_researches'],
        'move': move_uci(move) if move is not None else None,
        'pv': list(pv) if pv is not None else (
            [move_uci(move)] if move is not None else []),
    }
    _active_engine().search_local.last_info = info
    return (move, info) if return_info else move


def last_search_info():
    """Return a copy of the most recent search telemetry on this thread."""
    info = getattr(_active_engine().search_local, 'last_info', None)
    return dict(info) if info is not None else None


def negamax(board, depth, alpha, beta, color, deadline, ply=0, do_null=True):
    stats = getattr(_active_engine().search_local, 'stats', None)
    if stats is not None:
        stats['main_nodes'] += 1
        cancel_event = stats.get('cancel_event')
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelled()
    if time.perf_counter() >= deadline:
        raise TimeoutError()

    opp        = 'b' if color == 'w' else 'w'
    alpha_orig = alpha

    if depth <= 0 or ply >= MAX_PLY:
        return quiescence(board, alpha, beta, color, deadline=deadline, ply=ply), None

    in_check = is_in_check(board, color)
    if ply > 0:
        # No move can win sooner than the next ply. Unless we are in
        # check now, even the fastest loss takes at least two more plies.
        fastest_win = MATE_SCORE - ply - 1
        fastest_loss = -MATE_SCORE + ply + (0 if in_check else 2)
        if fastest_win <= alpha:
            return fastest_win, None
        if fastest_loss >= beta:
            return fastest_loss, None
    if in_check:
        depth += 1

    draw = draw_status(board, color)
    if draw:
        return 0, None

    # Include reversible history in the TT key so repetition and move-count
    # draws cannot reuse a score from a materially different game path.
    position_key = zobrist_hash(board, color)
    zh = tt_hash(board, color)
    tt_val, tt_move = tt_probe(zh, depth, alpha, beta, ply)
    if tt_val is not None:
        return tt_val, tt_move

    position_hint = tt_hint_probe(position_key)

    # Syzygy tablebase: in-range positions are solved exactly.  Skip the root
    # (ply 0) — best_move_id picks the DTZ-optimal move there.
    if ply > 0:
        tb_val = tb_probe_wdl(board, color)
        if tb_val is not None:
            return tb_val, None

    # Null move pruning
    own_material = sum(PIECE_VALUE[p.kind] for r in range(8) for c in range(8)
                       if (p := board.get(r, c)) and p.color == color and p.kind != 'K')
    if (do_null and not in_check and depth >= NULL_REDUCTION + 1
            and not is_endgame(board) and own_material >= 1300
            and abs(beta) < 50000):
        # A null-move cutoff must never hide stalemate. Ordinary nodes detect
        # terminal positions when the staged iterator has no legal candidate.
        if not has_legal_move(board, color):
            return 0, None
        # In-place null move: just clear en passant for the pass (try/finally
        # so a TimeoutError unwinding the recursion still restores it)
        saved_ep = board.en_passant
        saved_half = board.half_moves
        saved_stack = board._position_stack
        saved_repetition = board._repetition
        saved_context = board._history_context
        saved_history_color = board._history_color
        board.en_passant = None
        board.half_moves = 0
        board.reset_history(opp)
        try:
            null_val, _ = negamax(board, depth - NULL_REDUCTION - 1,
                                   -beta, -beta + 1, opp, deadline, ply + 1, do_null=False)
        finally:
            board.en_passant = saved_ep
            board.half_moves = saved_half
            board._position_stack = saved_stack
            board._repetition = saved_repetition
            board._history_context = saved_context
            board._history_color = saved_history_color
        null_val = -null_val
        if null_val >= beta:
            return beta, None   # No verify — R=2 is already conservative

    see_cache = {}
    moves = staged_moves(
        board, color, ply=ply, tt_move=tt_move,
        position_hint=position_hint, see_cache=see_cache)
    best_move = None
    best_val  = -float('inf')

    # A quiet endgame move can force mate on ply three. Futility can
    # skip it, and LMR can leave a non-capturing mate beyond the horizon.
    protect_root = ply == 0 and depth == 3 and not in_check and is_endgame(board)
    static_eval = None
    if depth <= 3 and not in_check and not protect_root:
        raw_eval = evaluate(board, color)
        static_eval = raw_eval if color == 'w' else -raw_eval

    searched_moves = 0
    quiet_searched = []
    for move in moves:
        r0, c0, r1, c1, flag, promotion = move_parts(move)
        is_capture  = board.get(r1, c1) is not None or flag == 'ep'
        is_promo    = board.get(r0, c0).kind == 'P' and (r1 == 0 or r1 == 7)
        is_killer   = ply < 64 and move in (_active_engine().killers[ply][0], _active_engine().killers[ply][1])

        losing = (searched_moves > 0 and is_capture and depth <= 2 and not in_check
                  and not is_promo and is_losing_capture(board, move, see_cache))

        # Make in place; finally-block guarantees restore even on TimeoutError
        u = make_move(board, r0, c0, r1, c1, flag, promotion)
        if u is None: continue
        try:
            gives_check = is_in_check(board, opp)

            # Always search at least one move, and never prune check evasions,
            # promotions or checking moves using a static estimate.
            if not gives_check:
                if losing:
                    continue
                if (static_eval is not None and searched_moves > 0 and not is_capture
                        and not is_promo and not is_killer and abs(alpha) < 50000
                        and static_eval + FUTILITY_MARGIN[depth] <= alpha):
                    continue

            # Late Move Reduction — strictly quiet, non-tactical moves only
            # At root depth three, a reduction can also hide a shorter mate.
            reduction = 0
            if (not protect_root and not is_capture and not is_promo
                    and not in_check and not gives_check and not is_killer
                    and not (ply == 0 and depth == 3 and alpha >= MATE_THRESHOLD)
                    and not is_in_check(board, color)):   # extra guard
                reduction = lmr_reduction(depth, searched_moves)

            child_depth = depth - 1
            if searched_moves == 0 or not USE_PVS or depth < PVS_MIN_DEPTH:
                val, _ = negamax(board, child_depth - reduction,
                                 -beta, -alpha, opp, deadline, ply + 1)
                val = -val
                if reduction > 0 and val > alpha:
                    if stats is not None:
                        stats['lmr_researches'] += 1
                    val, _ = negamax(board, child_depth,
                                     -beta, -alpha, opp, deadline, ply + 1)
                    val = -val
            else:
                # Principal Variation Search: ordered moves after the first
                # only need to prove they fail below alpha in the common case.
                if stats is not None:
                    stats['pvs_null_window_searches'] += 1
                val, _ = negamax(board, child_depth - reduction,
                                 -alpha - 1, -alpha, opp, deadline, ply + 1)
                val = -val
                if reduction > 0 and val > alpha:
                    if stats is not None:
                        stats['lmr_researches'] += 1
                        stats['pvs_null_window_searches'] += 1
                    val, _ = negamax(board, child_depth,
                                     -alpha - 1, -alpha, opp, deadline, ply + 1)
                    val = -val
                if val > alpha and val < beta:
                    if stats is not None:
                        stats['pvs_researches'] += 1
                    val, _ = negamax(board, child_depth,
                                     -beta, -alpha, opp, deadline, ply + 1)
                    val = -val
        finally:
            unmake_move(board, u)

        searched_moves += 1
        if val > best_val:
            best_val  = val
            best_move = move
        if val > alpha:
            alpha = val
        if alpha >= beta:
            if not is_capture:
                update_killer(ply, move)
                bonus = min(HISTORY_MAX // 2, 32 * depth * depth)
                update_history(color, move, bonus)
                for prior_move in quiet_searched:
                    update_history(color, prior_move, -(bonus // 2))
            break
        if not is_capture and not is_promo:
            quiet_searched.append(move)

    if searched_moves == 0:
        return (-MATE_SCORE + ply if in_check else 0), None

    # TT store
    if best_move:
        flag_str = ('upper' if best_val <= alpha_orig else
                    'lower' if best_val >= beta else 'exact')
        tt_store(zh, depth, flag_str, best_val, best_move, ply)
        tt_hint_store(position_key, depth, best_move)

    return best_val, best_move


def best_move_id(board, color, time_limit=TIME_LIMIT, max_depth=None,
                 return_info=False, cancel_event=None, progress_callback=None):
    """Search with the default engine (or the explicitly activated instance)."""
    return _active_engine().best_move_id(
        board, color, time_limit, max_depth, return_info,
        cancel_event, progress_callback)


def _best_move_id(board, color, time_limit=TIME_LIMIT, max_depth=None,
                  return_info=False, cancel_event=None, progress_callback=None):
    """Iterative deepening with aspiration windows + opening book.

    max_depth: stop after completing that depth (training uses TRAIN_DEPTH
    for consistent per-move quality); None = keep deepening until time runs
    out (interactive play). time_limit still applies either way. Set
    return_info=True to receive ``(move, telemetry)`` for controlled matches.
    A threading.Event may cancel obsolete GUI searches. progress_callback is
    called with telemetry after each fully completed iterative-deepening depth.
    """
    local = _active_engine().search_local
    previous_stats = getattr(local, 'stats', None)
    context = SearchContext(time_limit, max_depth, cancel_event)
    local.stats = context
    deadline = context.deadline
    best = None
    last_score = None
    completed_depth = 0
    check_limits = context.check_limits
    try:
        if cancel_event is not None and cancel_event.is_set():
            return _finish_search(
                None, return_info, 'cancelled', cancelled=True)
        # Terminal and draw state takes precedence over book/tablebase moves. A
        # None result on a claimable draw means the engine elects to claim it.
        moves = legal_moves(board, color)
        if not moves or draw_status(board, color, moves):
            return _finish_search(None, return_info, 'terminal')

        # Keep a legal fallback even when preparation exhausts the budget.
        best = moves[0]
        check_limits()

        # Opening book lookup first (instant — no search needed)
        if board.full_moves <= 15:
            book_move = opening_book_move(board, color)
            check_limits()
            if book_move is not None:
                # Verify the move is still legal (sanity check)
                book_parts = move_parts(book_move)
                for mv in moves:
                    parts = move_parts(mv)
                    # Old persisted books used five fields and therefore implied
                    # queen promotion. Keep those entries usable after promotion
                    # became an explicit sixth field.
                    book_promotion = book_parts[5]
                    if book_promotion is None and parts[5] is not None:
                        book_promotion = 'Q'
                    if parts[:5] == book_parts[:5] and parts[5] == book_promotion:
                        return _finish_search(mv, return_info, 'book')

        # Guaranteed fallback
        best = order_moves(board, moves, color=color)[0]
        check_limits()

        # Syzygy tablebase: in-range endgames are solved perfectly — play the
        # tablebase-optimal move immediately, no search needed.
        tb_move = tb_best_move(board, color)
        check_limits()
        if tb_move is not None:
            return _finish_search(
                tb_move, return_info, 'tablebase', score=tb_probe_wdl(board, color))

        # Each engine invalidates its own score tables after weight/blend
        # changes, including when multiple engines share a read-only network.
        _active_engine()._sync_network(_get_net())
        check_limits()
        tt_hint_new_generation()

        # Clear killer table each new search
        for i in range(64):
            _active_engine().killers[i] = [None, None]

        prev_val = 0
        timed_out = False
        cancelled = False
        WINDOW = 50   # aspiration window

        for depth in range(1, (max_depth or 29) + 1):
            # Aspiration windows: narrow alpha/beta around previous score
            if depth >= 4:
                alpha = prev_val - WINDOW
                beta  = prev_val + WINDOW
            else:
                alpha = -float('inf')
                beta  =  float('inf')

            try:
                failures = 0
                while True:
                    val, move = negamax(board, depth, alpha, beta, color, deadline)
                    if val <= alpha:          # fail low — widen down
                        failures += 1
                        if failures >= 2:
                            alpha = -float('inf')
                        else:
                            alpha -= WINDOW * (2 ** failures)
                    elif val >= beta:         # fail high — widen up
                        failures += 1
                        if failures >= 2:
                            beta = float('inf')
                        else:
                            beta += WINDOW * (2 ** failures)
                    else:
                        break                 # score inside window — reliable
                completed_depth = depth
                last_score = val
                # Only store result from a fully completed, non-failed search
                if move is not None:
                    best     = move
                    prev_val = val
                if progress_callback is not None:
                    progress = _progress_info(
                        board, color, completed_depth, last_score, best)
                    try:
                        progress_callback(progress)
                    except Exception:
                        pass
                # No deeper iteration can improve on a mate in one.
                # Honor explicit depth requests for tests and benchmarks.
                if max_depth is None and val == MATE_SCORE - 1:
                    break

            except SearchCancelled:
                cancelled = True
                break
            except TimeoutError:
                timed_out = True
                break                         # keep best from last *completed* depth

        pv = principal_variation(board, color, completed_depth)
        return _finish_search(best, return_info, 'search', completed_depth,
                              last_score, timed_out, cancelled, pv)
    except SearchCancelled:
        return _finish_search(
            best, return_info, 'search', completed_depth, last_score, cancelled=True)
    except TimeoutError:
        return _finish_search(
            best, return_info, 'search', completed_depth, last_score, timed_out=True)
    finally:
        _active_engine().search_local.stats = previous_stats
