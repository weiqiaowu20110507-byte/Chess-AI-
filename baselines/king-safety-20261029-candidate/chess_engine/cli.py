"""Terminal game presentation and command-line entry point."""

from ._dependencies import (
    _TORCH_OK,
    mp,
    sys,
    torch,
)
from .board import (
    Board,
    Piece,
    apply_move,
    draw_status,
    is_in_check,
    legal_moves,
    move_parts,
    move_uci,
    raw_moves,
    rc,
    sq,
)
from .config import (
    WEIGHTS_FILE,
    _CROSS_DIRS,
    _DIAG_DIRS,
    _KING_OFFSETS,
    _KNIGHT_OFFSETS,
    _PIECE_NAMES,
)
from .network import (
    _DEVICE,
    _get_net,
)
from .search import (
    best_move_id,
)


def parse_move(text):
    text = text.strip().lower()
    if len(text) == 4:
        return text[:2], text[2:4], 'Q'
    if len(text) == 5 and text[4] in 'qrbn':
        return text[:2], text[2:4], text[4].upper()
    return None


def find_attackers(board, tr, tc, color):
    """Like square_attacked_by, but returns every attacker as (kind, (r, c)).

    Used to explain *why* a square is unsafe (mirrors square_attacked_by's
    geometry exactly so the two never disagree)."""
    g = board.grid
    found = []
    for dr, dc in _KNIGHT_OFFSETS:
        nr, nc = tr+dr, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'N':
                found.append(('N', (nr, nc)))
    for dr, dc in _KING_OFFSETS:
        nr, nc = tr+dr, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'K':
                found.append(('K', (nr, nc)))
    for dr, dc in _DIAG_DIRS:
        nr, nc = tr+dr, tc+dc
        while 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p:
                if p.color == color and p.kind in ('B','Q'):
                    found.append((p.kind, (nr, nc)))
                break
            nr+=dr; nc+=dc
    for dr, dc in _CROSS_DIRS:
        nr, nc = tr+dr, tc+dc
        while 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p:
                if p.color == color and p.kind in ('R','Q'):
                    found.append((p.kind, (nr, nc)))
                break
            nr+=dr; nc+=dc
    pd = 1 if color == 'w' else -1   # direction FROM which a pawn attacks
    for dc in (-1, 1):
        nr, nc = tr+pd, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'P':
                found.append(('P', (nr, nc)))
    return found


def _describe_attackers(attackers):
    parts = [f"the {_PIECE_NAMES[k]} on {sq(r, c)}" for k, (r, c) in attackers]
    if not parts:
        return "an enemy piece"
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _board_after_move(board, fr, fc, tr, tc, flag, promo='Q'):
    """Board as it would look after the move — without the legality check, so
    we can inspect why the king ends up attacked."""
    b = board.copy()
    piece = b.get(fr, fc)
    if flag == 'ep':
        direction = -1 if piece.color == 'w' else 1
        b.set(tr - direction, tc, None)
    elif flag == 'castle_k':
        rook = b.get(tr, 7); b.set(tr, 7, None); b.set(tr, 5, rook)
    elif flag == 'castle_q':
        rook = b.get(tr, 0); b.set(tr, 0, None); b.set(tr, 3, rook)
    b.set(tr, tc, piece); b.set(fr, fc, None)
    if piece.kind == 'P' and (tr == 0 or tr == 7):
        b.set(tr, tc, Piece(promo.upper(), piece.color))
    return b


def explain_illegal(board, color, fr, fc, tr, tc, promo='Q'):
    """Plain-English reason a move is rejected. Call only when the move is
    NOT in legal_moves(board, color)."""
    opp = 'b' if color == 'w' else 'w'
    piece = board.get(fr, fc)
    from_s, to_s = sq(fr, fc), sq(tr, tc)

    if piece is None:
        return f"there's no piece on {from_s}."
    if piece.color != color:
        return f"the piece on {from_s} is your opponent's, not yours."

    # Match against pseudo-legal moves to recover the flag (incl. castling).
    match = next((m for m in raw_moves(board, fr, fc)
                  if m[0] == tr and m[1] == tc), None)
    if match is None:
        dest = board.get(tr, tc)
        name = _PIECE_NAMES[piece.kind]
        # Prefer the "this piece doesn't move like that" explanation: only blame
        # a friendly piece on the destination when the move would otherwise be a
        # legal pattern for this piece — i.e. reachable were that square empty.
        if dest is not None and dest.color == color:
            probe = board.copy()
            probe.set(tr, tc, None)
            if any(m[0] == tr and m[1] == tc for m in raw_moves(probe, fr, fc)):
                return f"your own {_PIECE_NAMES[dest.kind]} is already on {to_s}."
        return (f"a {name} can't go from {from_s} to {to_s} "
                f"(blocked, or not how a {name} moves).")
    flag = match[2]
    was_in_check = is_in_check(board, color)

    # Castling: the king may not start, pass through, or land on an attacked square.
    if flag in ('castle_k', 'castle_q'):
        path = (4, 5, 6) if flag == 'castle_k' else (4, 3, 2)
        if was_in_check:
            return ("you can't castle out of check (king in check from "
                    f"{_describe_attackers(find_attackers(board, fr, 4, opp))}).")
        for col in path:
            a = find_attackers(board, fr, col, opp)
            if a:
                return (f"you can't castle — {sq(fr, col)} is attacked by "
                        f"{_describe_attackers(a)}, and the king can't pass through it.")
        return "that castling move isn't available right now."

    # Otherwise the move is geometrically fine but leaves the king in check.
    after = _board_after_move(board, fr, fc, tr, tc, flag, promo)
    kpos = after.find_king(color)
    katt = find_attackers(after, kpos[0], kpos[1], opp) if kpos else []
    if not katt:
        return "that move would leave your king in check."
    if piece.kind == 'K':
        return (f"{to_s} is attacked by {_describe_attackers(katt)}, "
                f"so your king can't move there.")
    if was_in_check:
        return (f"your king is in check from {_describe_attackers(katt)}, "
                f"and {from_s}{to_s} doesn't get out of it.")
    return (f"{from_s} is pinned — moving it exposes your king to "
            f"{_describe_attackers(katt)}.")


def replay_game(history, human_color):
    """Step through every board state recorded during the game."""
    BOLD  = '\033[1m'
    RESET = '\033[0m'
    total = len(history)
    if total == 0:
        print("  No moves to replay.")
        return
    idx = 0
    print(f"\n  {'═'*52}")
    print(f"  REPLAY  —  {total} moves total")
    print(f"  ◀  prev    ▶  next    number = jump to move    q = quit")
    print(f"  {'═'*52}")
    while True:
        board, move_label = history[idx]
        board.display(perspective=human_color)
        print(f"  {BOLD}Move {idx}/{total-1}{RESET}  {move_label}")
        print(f"  [◀ b]  [▶ n/Enter]  [jump: 0-{total-1}]  [q quit]")
        try:
            raw = input("  → ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break
        if raw in ('q', 'quit'):
            break
        elif raw in ('', 'n', 'f', '>'):
            idx = min(idx + 1, total - 1)
        elif raw in ('b', 'p', '<'):
            idx = max(idx - 1, 0)
        elif raw.isdigit():
            n = int(raw)
            if 0 <= n < total:
                idx = n
            else:
                print(f"  ✗  Enter a number between 0 and {total-1}")
        else:
            print("  n = next  b = back  number = jump  q = quit")


def main():
    board = Board()
    opp   = {'w': 'b', 'b': 'w'}
    color_name = {'w': 'White', 'b': 'Black'}

    print("\n" + "═" * 52)
    print("          ♔  PYTHON CHESS  ♚")
    print("═" * 52)
    print("  Play against the computer!")
    print("  Choose your color:")
    print("    w = White (you move first)")
    print("    b = Black (computer moves first)")
    print("═" * 52)

    while True:
        choice = input("  Your color [w/b]: ").strip().lower()
        if choice in ('w', 'b'):
            human_color = choice
            break
        print("  Please enter w or b.")

    ai_color = opp[human_color]
    turn = 'w'

    net = _get_net()
    if _TORCH_OK:
        dev_name = str(_DEVICE).upper()
        if _DEVICE.type == 'cuda':
            dev_name = torch.cuda.get_device_name(0)
        print(f"\n  Neural network running on: {dev_name}")
    if net.games_trained == 0:
        print("  NN not trained yet — using classical engine.")
        print("  Run  python3 chess.py --train  to start learning.")
    else:
        wf = WEIGHTS_FILE.replace('.npz','.pt') if _TORCH_OK else WEIGHTS_FILE
        print(f"  NN active — trained on {net.games_trained} games.")
        print(f"  Weights: {wf}")
    print(f"\n  You play as {color_name[human_color]}. Good luck!")
    print("  Moves like  e2e4  |  promotion: e7e8q  |  undo to take back  |  resign to quit\n")

    # History stores (board_snapshot, label) for every position
    history = [(board.copy(), "Start")]

    while True:
        board.display(perspective=human_color)

        all_legal = legal_moves(board, turn)
        in_check  = is_in_check(board, turn)

        if not all_legal:
            if in_check:
                winner = color_name[opp[turn]]
                print(f"\n  ♛  CHECKMATE — {winner} wins!  ♛\n")
            else:
                print("\n  ½  STALEMATE — Draw!  ½\n")
            break

        draw = draw_status(board, turn, all_legal)
        claimable_reason = None
        if draw:
            kind, reason = draw
            if kind == 'automatic':
                print(f"\n  ½  DRAW — {reason} (automatic)  ½\n")
                break
            if turn == ai_color:
                print(f"\n  ½  Computer claims a draw — {reason}  ½\n")
                break
            claimable_reason = reason
            print(f"\n  ½  You may claim a draw by {reason}; enter 'claim' to accept.  ½")

        if in_check:
            print(f"\n  ⚠  {color_name[turn]} is in CHECK!")

        # ── AI turn ──────────────────────────────────────────────────────
        if turn == ai_color:
            print(f"\n  ♟  Computer ({color_name[ai_color]}) is thinking…")
            move = best_move_id(board, ai_color)
            if move is None:
                print("  Computer has no moves — this shouldn't happen!")
                break
            r0, c0, r1, c1, flag, promotion = move_parts(move)
            nb = apply_move(board, r0, c0, r1, c1, flag, promotion)
            from_s = sq(r0, c0)
            to_s   = sq(r1, c1)
            uci = move_uci(move)
            print(f"  Computer plays: {uci}")
            board = nb
            if is_in_check(board, opp[turn]):
                print(f"  ⚠  {color_name[opp[turn]]} is now in CHECK!")
            history.append((board.copy(), f"Computer: {uci}"))
            turn = opp[turn]
            continue

        # ── Human turn ────────────────────────────────────────────────────
        print(f"\n  Your turn ({color_name[human_color]})  —  move {board.full_moves}")
        try:
            raw = input("  → ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Game interrupted. Goodbye!")
            sys.exit()

        if raw.lower() in ('quit', 'resign', 'q'):
            print(f"\n  You resigned. {color_name[ai_color]} wins!\n")
            break

        if raw.lower() in ('claim', 'claim draw'):
            if claimable_reason:
                print(f"\n  ½  DRAW CLAIMED — {claimable_reason}  ½\n")
                break
            print("  ✗  No draw claim is currently available.")
            continue

        if raw.lower() in ('undo', 'u', 'takeback', 'back'):
            # Take back a full round — your last move and the computer's reply —
            # so the position returns to just before you moved. history[-1] is
            # always a snapshot of the current board, so popping two plies and
            # restoring the snapshot rewinds it exactly (castling rights, en
            # passant and move counters included).
            if len(history) >= 3:
                history.pop()                       # computer's reply
                history.pop()                       # your last move
                board = history[-1][0].copy()
                print("  ↩  Took back your last move — your turn again.")
            else:
                print("  ✗  No move to take back yet.")
            continue

        parsed = parse_move(raw)
        if parsed is None:
            print("  ✗  Invalid format. Use e.g. e2e4 or e7e8q")
            continue

        from_s, to_s, promo = parsed
        try:
            fr, fc = rc(from_s)
            tr, tc = rc(to_s)
        except (ValueError, IndexError):
            print("  ✗  Invalid square. Use a–h and 1–8.")
            continue

        matched = None
        for move in all_legal:
            r0, c0, r1, c1, flag, promotion = move_parts(move)
            if ((r0, c0, r1, c1) == (fr, fc, tr, tc)
                    and (promotion is None or promotion == promo)):
                matched = move
                break

        if matched is None:
            reason = explain_illegal(board, turn, fr, fc, tr, tc, promo)
            print(f"  ✗  Illegal move — {reason}")
            continue

        r0, c0, r1, c1, flag, promotion = move_parts(matched)
        new_board = apply_move(board, r0, c0, r1, c1, flag, promotion)
        if new_board is None:
            print("  ✗  That move leaves your king in check.")
            continue

        board = new_board
        if is_in_check(board, opp[turn]):
            print(f"\n  ⚠  {color_name[opp[turn]]} is now in CHECK!")
        history.append((board.copy(), f"You: {move_uci(matched)}"))
        turn = opp[turn]

    # ── Post-game replay offer ────────────────────────────────────────────
    print(f"  Game over — {len(history)-1} moves played.")
    try:
        ans = input("  Watch replay? [y/n]: ").strip().lower()
        if ans == 'y':
            replay_game(history, human_color)
    except (EOFError, KeyboardInterrupt):
        pass


def run_cli():
    """Dispatch the original chess_nnue.py command-line interface."""
    from .training import import_pgn, train_forever
    mp.freeze_support()
    if '--import-pgn' in sys.argv:
        index = sys.argv.index('--import-pgn')
        if index + 1 >= len(sys.argv):
            print('Usage: python3 chess_nnue.py --import-pgn <file.pgn> [max_games]')
            raise SystemExit(1)
        maximum = int(sys.argv[index + 2]) if len(sys.argv) > index + 2 else None
        import_pgn(sys.argv[index + 1], max_games=maximum)
    elif '--train' in sys.argv:
        train_forever()
    else:
        main()
