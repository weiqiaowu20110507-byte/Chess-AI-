"""Board representation, legal moves, history, hashing, and draw rules."""

from .config import (
    COLS,
    PROMOTION_PIECES,
    PST,
    UNICODE,
    _CROSS_DIRS,
    _DIAG_DIRS,
    _KING_OFFSETS,
    _KNIGHT_OFFSETS,
)


def pst_score(kind, color, r, c, endgame=False):
    """Piece-square table bonus, always from white's perspective."""
    table_key = ('K_end' if endgame else 'K_mid') if kind == 'K' else kind
    table = PST.get(table_key, PST.get(kind, [0]*64))
    idx = r * 8 + c if color == 'w' else (7 - r) * 8 + c
    return table[idx]


def rc(sq: str):
    c, r = sq[0], sq[1]
    return (8 - int(r), COLS.index(c))


def sq(row, col):
    return COLS[col] + str(8 - row)


def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8


def square_attacked_by(board, tr, tc, color):
    """Return True if (tr,tc) is attacked by any piece of `color`. Fast path."""
    opp = 'b' if color == 'w' else 'w'
    g   = board.grid
    # Knights
    for dr, dc in _KNIGHT_OFFSETS:
        nr, nc = tr+dr, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'N':
                return True
    # Kings
    for dr, dc in _KING_OFFSETS:
        nr, nc = tr+dr, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'K':
                return True
    # Diagonals (B/Q)
    for dr, dc in _DIAG_DIRS:
        nr, nc = tr+dr, tc+dc
        while 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p:
                if p.color == color and p.kind in ('B','Q'):
                    return True
                break
            nr+=dr; nc+=dc
    # Ranks/files (R/Q)
    for dr, dc in _CROSS_DIRS:
        nr, nc = tr+dr, tc+dc
        while 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p:
                if p.color == color and p.kind in ('R','Q'):
                    return True
                break
            nr+=dr; nc+=dc
    # Pawns
    pd = 1 if color == 'w' else -1   # direction FROM which pawn attacks
    for dc in (-1, 1):
        nr, nc = tr+pd, tc+dc
        if 0<=nr<8 and 0<=nc<8:
            p = g[nr][nc]
            if p and p.color == color and p.kind == 'P':
                return True
    return False


class Piece:
    __slots__ = ('kind', 'color', 'moved')
    def __init__(self, kind, color):
        self.kind  = kind
        self.color = color
        self.moved = False

    def __repr__(self):
        return UNICODE[(self.kind, self.color)]

    def copy(self):
        p = Piece(self.kind, self.color)
        p.moved = self.moved
        return p


class Board:
    def __init__(self):
        self.grid = [[None] * 8 for _ in range(8)]
        self.en_passant = None
        self.half_moves = 0
        self.full_moves = 1
        self._nnue_acc = None
        self._zobrist_pieces = None
        self._position_stack = []
        self._repetition = {}
        self._history_context = 0
        self._history_color = None
        self._setup()
        self.reset_history('w')

    def _setup(self):
        back = ['R','N','B','Q','K','B','N','R']
        for col, kind in enumerate(back):
            self.grid[0][col] = Piece(kind, 'b')
            self.grid[7][col] = Piece(kind, 'w')
        for col in range(8):
            self.grid[1][col] = Piece('P', 'b')
            self.grid[6][col] = Piece('P', 'w')

    def get(self, r, c):   return self.grid[r][c]
    def set(self, r, c, p):
        self.grid[r][c] = p
        self._nnue_acc = None
        self._zobrist_pieces = None
        # Board.set() is also the supported setup/debug editing API.  The side
        # to move is unknown here, so repetition history is rebuilt lazily.
        self._position_stack = []
        self._repetition = {}
        self._history_context = 0
        self._history_color = None

    def find_king(self, color):
        for r in range(8):
            for c in range(8):
                p = self.grid[r][c]
                if p and p.kind == 'K' and p.color == color:
                    return (r, c)
        return None

    def copy(self):
        b = Board.__new__(Board)
        b.grid = [[p.copy() if p else None for p in row] for row in self.grid]
        b.en_passant = self.en_passant
        b.half_moves = self.half_moves
        b.full_moves = self.full_moves
        b._nnue_acc = self._nnue_acc
        b._zobrist_pieces = getattr(self, '_zobrist_pieces', None)
        b._position_stack = self._position_stack.copy()
        b._repetition = self._repetition.copy()
        b._history_context = self._history_context
        b._history_color = getattr(self, '_history_color', None)
        return b

    def reset_history(self, color='w'):
        """Make the current position the start of a new repetition history."""
        # reset_history is also the synchronization point after callers build a
        # test/setup position by writing directly to grid.
        self._zobrist_pieces = _compute_piece_hash(self)
        key = _repetition_key(self, color)
        self._position_stack = [key]
        self._repetition = {key: 1}
        self._history_context = _mix64(key)
        self._history_color = color

    def material(self):
        """Return (white_score, black_score) using standard chess point values."""
        SCORES = {'P': 1, 'N': 3, 'B': 3, 'R': 5, 'Q': 9, 'K': 0}
        w = b = 0
        for row in self.grid:
            for p in row:
                if p:
                    if p.color == 'w': w += SCORES[p.kind]
                    else:              b += SCORES[p.kind]
        return w, b

    def score_bar(self, perspective='w'):
        """One-line score display for each side: points + captured pieces + advantage."""
        SCORES = {'P': 1, 'N': 3, 'B': 3, 'R': 5, 'Q': 9, 'K': 0}
        ICONS  = {'P': '♟', 'N': '♞', 'B': '♝', 'R': '♜', 'Q': '♛'}
        RESET  = '\033[0m'
        BOLD   = '\033[1m'
        DIM    = '\033[2m'
        GREEN  = '\033[32m'

        START    = {'P': 8, 'N': 2, 'B': 2, 'R': 2, 'Q': 1}
        on_board = {'w': {k: 0 for k in START}, 'b': {k: 0 for k in START}}
        for row in self.grid:
            for p in row:
                if p and p.kind in START:
                    on_board[p.color][p.kind] += 1

        # captured[c] = pieces color c has captured (missing from opponent)
        captured = {
            'w': {k: START[k] - on_board['b'][k] for k in START},
            'b': {k: START[k] - on_board['w'][k] for k in START},
        }

        w_score, b_score = self.material()
        diff = w_score - b_score

        def bar(color):
            caps       = captured[color]
            parts      = [ICONS[k] * caps[k] for k in ('Q','R','B','N','P') if caps[k] > 0]
            pieces_str = ' '.join(parts) if parts else ''
            adv        = diff if color == 'w' else -diff
            adv_str    = f' {GREEN}{BOLD}+{adv}{RESET}' if adv > 0 else ''
            label      = 'White' if color == 'w' else 'Black'
            line       = f"  {BOLD}{label}{RESET}"
            if pieces_str or adv_str:
                line  += f"  {pieces_str}{adv_str}"
            return line

        top = 'b' if perspective == 'w' else 'w'
        bot = 'w' if perspective == 'w' else 'b'
        return bar(top), bar(bot)

    def display(self, perspective='w'):
        rows = range(8) if perspective == 'w' else range(7, -1, -1)
        cols = range(8) if perspective == 'w' else range(7, -1, -1)

        # Chess.com green dark squares, with the light squares darkened to a warm
        # wheat tan so solid white pieces keep clear contrast (pure-white pieces
        # nearly vanish on chess.com's pale cream). The warm-vs-green hue keeps
        # the checkerboard obvious even though the two are close in brightness.
        # (Relies on minimumContrastRatio = 1 so the terminal keeps these exact
        # colours instead of rewriting them for legibility.)
        LIGHT = '\033[48;2;181;150;99m'    # warm wheat tan light squares
        DARK  = '\033[48;2;115;149;82m'    # chess.com green dark squares (#739552)
        WHITE_PIECE = '\033[38;2;255;255;255m\033[1m'
        BLACK_PIECE = '\033[38;2;0;0;0m\033[1m'

        RESET = '\033[0m'
        BOLD  = '\033[1m'
        DIM   = '\033[2m'

        print()
        top_bar, bot_bar = self.score_bar(perspective)
        print(top_bar)

        col_labels = ' ' + '  '.join(COLS[c] for c in cols)
        print(f"  {DIM}{col_labels}{RESET}")

        for r in rows:
            rank = 8 - r
            row_str = f"{BOLD}{rank}{RESET} "
            for c in cols:
                light = (r + c) % 2 == 0
                bg = LIGHT if light else DARK
                piece = self.grid[r][c]
                if piece:
                    color_code = WHITE_PIECE if piece.color == 'w' else BLACK_PIECE
                    # Both sides use the solid FILLED glyphs (the 'b' series);
                    # the ANSI foreground (white vs black) tells the sides apart.
                    sym = UNICODE[(piece.kind, 'b')]
                    row_str += f"{bg} {color_code}{sym}{RESET}{bg} {RESET}"
                else:
                    row_str += f"{bg}   {RESET}"
            row_str += f" {BOLD}{rank}{RESET}"
            print(row_str)

        print(f"  {DIM}{col_labels}{RESET}")
        print(bot_bar)


def move_parts(move):
    """Return the canonical six move fields while accepting legacy 5-tuples."""
    if len(move) == 5:
        return (*move, None)
    if len(move) == 6:
        return tuple(move)
    raise ValueError(f"invalid move tuple: {move!r}")


def move_uci(move):
    """Return an internal move as UCI text."""
    r0, c0, r1, c1, _flag, promotion = move_parts(move)
    return sq(r0, c0) + sq(r1, c1) + (promotion.lower() if promotion else '')


def raw_moves(board, r, c):
    # Hot path: called millions of times per search (move gen, mobility in
    # evaluate(), and build_attack_map). Kept behaviourally identical to the
    # original but reads board.grid directly (no Board.get() dispatch),
    # inlines the 0<=x<8 bounds checks, reuses the module-level offset tables,
    # and caches moves.append — all of which the profiler flagged as hot.
    g = board.grid
    piece = g[r][c]
    if piece is None: return []
    kind  = piece.kind
    color = piece.color
    opp = 'b' if color == 'w' else 'w'
    moves = []
    ap = moves.append

    def add(dr, dc, slide=False):
        nr = r + dr; nc = c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            target = g[nr][nc]
            if target is None:
                ap((nr, nc, None))
            elif target.color == opp:
                ap((nr, nc, None))
                break
            else:
                break
            if not slide: break
            nr += dr; nc += dc

    if kind == 'P':
        direction = -1 if color == 'w' else 1
        nr = r + direction
        if 0 <= nr < 8 and g[nr][c] is None:
            ap((nr, c, None))
            start_rank = 6 if color == 'w' else 1
            nr2 = r + 2 * direction
            if r == start_rank and g[nr2][c] is None:
                ap((nr2, c, None))
        for dc in (-1, 1):
            nc = c + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                target = g[nr][nc]
                if target and target.color == opp:
                    ap((nr, nc, None))
                if board.en_passant == sq(nr, nc):
                    ap((nr, nc, 'ep'))
    elif kind == 'N':
        for dr, dc in _KNIGHT_OFFSETS: add(dr, dc)
    elif kind == 'B':
        for dr, dc in _DIAG_DIRS: add(dr, dc, True)
    elif kind == 'R':
        for dr, dc in _CROSS_DIRS: add(dr, dc, True)
    elif kind == 'Q':
        for dr, dc in _KING_OFFSETS: add(dr, dc, True)
    elif kind == 'K':
        for dr, dc in _KING_OFFSETS: add(dr, dc)
        if not piece.moved:
            back_rank = 7 if color == 'w' else 0
            if r == back_rank and c == 4:
                rook = g[back_rank][7]
                if (rook and rook.kind == 'R' and rook.color == color and not rook.moved and
                        g[back_rank][5] is None and g[back_rank][6] is None):
                    ap((back_rank, 6, 'castle_k'))
                rook = g[back_rank][0]
                if (rook and rook.kind == 'R' and rook.color == color and not rook.moved and
                        g[back_rank][1] is None and
                        g[back_rank][2] is None and g[back_rank][3] is None):
                    ap((back_rank, 2, 'castle_q'))
    return moves


def piece_attacks(board, r, c):
    """Squares controlled by a piece, including occupied friendly squares."""
    piece = board.grid[r][c]
    if piece is None:
        return []
    attacks = []
    if piece.kind == 'P':
        nr = r + (-1 if piece.color == 'w' else 1)
        for dc in (-1, 1):
            if in_bounds(nr, c + dc):
                attacks.append((nr, c + dc))
        return attacks
    if piece.kind == 'N':
        offsets, sliding = _KNIGHT_OFFSETS, False
    elif piece.kind == 'K':
        offsets, sliding = _KING_OFFSETS, False
    elif piece.kind == 'B':
        offsets, sliding = _DIAG_DIRS, True
    elif piece.kind == 'R':
        offsets, sliding = _CROSS_DIRS, True
    else:
        offsets, sliding = _KING_OFFSETS, True
    for dr, dc in offsets:
        nr, nc = r + dr, c + dc
        while in_bounds(nr, nc):
            attacks.append((nr, nc))
            if board.grid[nr][nc] is not None or not sliding:
                break
            nr += dr; nc += dc
    return attacks


def _piece_activity(board, r, c):
    """Return (attacked squares, pseudo-legal mobility) in one traversal."""
    g = board.grid
    piece = g[r][c]
    if piece is None:
        return [], 0
    color = piece.color
    opponent = 'b' if color == 'w' else 'w'
    kind = piece.kind
    attacks = []
    mobility = 0

    if kind == 'P':
        direction = -1 if color == 'w' else 1
        nr = r + direction
        if 0 <= nr < 8 and g[nr][c] is None:
            mobility += 1
            start_rank = 6 if color == 'w' else 1
            nr2 = r + 2 * direction
            if r == start_rank and g[nr2][c] is None:
                mobility += 1
        for dc in (-1, 1):
            nc = c + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                attacks.append((nr, nc))
                target = g[nr][nc]
                if target is not None and target.color == opponent:
                    mobility += 1
                if board.en_passant == sq(nr, nc):
                    mobility += 1
        return attacks, mobility

    if kind == 'N':
        offsets, sliding = _KNIGHT_OFFSETS, False
    elif kind == 'K':
        offsets, sliding = _KING_OFFSETS, False
    elif kind == 'B':
        offsets, sliding = _DIAG_DIRS, True
    elif kind == 'R':
        offsets, sliding = _CROSS_DIRS, True
    else:
        offsets, sliding = _KING_OFFSETS, True

    for dr, dc in offsets:
        nr, nc = r + dr, c + dc
        while 0 <= nr < 8 and 0 <= nc < 8:
            attacks.append((nr, nc))
            target = g[nr][nc]
            if target is None:
                mobility += 1
            else:
                if target.color == opponent:
                    mobility += 1
                break
            if not sliding:
                break
            nr += dr
            nc += dc

    if kind == 'K' and not piece.moved:
        back_rank = 7 if color == 'w' else 0
        if r == back_rank and c == 4:
            rook = g[back_rank][7]
            if (rook and rook.kind == 'R' and rook.color == color and not rook.moved
                    and g[back_rank][5] is None and g[back_rank][6] is None):
                mobility += 1
            rook = g[back_rank][0]
            if (rook and rook.kind == 'R' and rook.color == color and not rook.moved
                    and g[back_rank][1] is None and g[back_rank][2] is None
                    and g[back_rank][3] is None):
                mobility += 1
    return attacks, mobility


def is_in_check(board, color):
    pos = board.find_king(color)
    if pos is None: return False
    kr, kc = pos
    opp = 'b' if color == 'w' else 'w'
    return square_attacked_by(board, kr, kc, opp)


def apply_move(board, from_r, from_c, to_r, to_c, flag, promotion=None):
    b = board.copy()
    return b if make_move(b, from_r, from_c, to_r, to_c, flag, promotion) is not None else None


def make_move(board, r0, c0, r1, c1, flag, promotion=None):
    g     = board.grid
    piece = g[r0][c0]
    color = piece.color
    promotion = (promotion or 'Q').upper()
    if promotion not in PROMOTION_PIECES:
        return None
    _ensure_history(board, color)
    # undo record: [piece, prior_moved, r0, c0, r1, c1, captured_at_dest,
    #               ep_pawn, ep_row, prior_en_passant,
    #               rook, rook_prior_moved, rook_from_c, rook_to_c, prior_nnue_acc,
    #               prior_halfmoves, prior_fullmoves, pushed_position, prior_context,
    #               prior_piece_hash, prior_history_color]
    undo = [piece, piece.moved, r0, c0, r1, c1, g[r1][c1],
            None, 0, board.en_passant, None, False, 0, 0, board._nnue_acc,
            board.half_moves, board.full_moves, None, board._history_context,
            board._zobrist_pieces, board._history_color]
    board.en_passant = None

    if flag == 'ep':
        direction = -1 if color == 'w' else 1
        er = r1 - direction
        undo[7] = g[er][c1]; undo[8] = er
        g[er][c1] = None
    elif flag == 'castle_k':
        if is_in_check(board, color):        # can't castle out of check
            board.en_passant = undo[9]
            return None
        rook = g[r1][7]
        undo[10] = rook; undo[11] = rook.moved; undo[12] = 7; undo[13] = 5
        g[r1][7] = None; g[r1][5] = rook; rook.moved = True
        for col in (5, 6):   # f1/f8 and g1/g8 — don't include starting square
            saved = g[r1][col]
            g[r1][col] = piece; g[r0][c0] = None
            chk = is_in_check(board, color)
            g[r1][col] = saved; g[r0][c0] = piece
            if chk:
                g[r1][5] = None; g[r1][7] = rook; rook.moved = undo[11]
                board.en_passant = undo[9]
                return None
    elif flag == 'castle_q':
        if is_in_check(board, color):        # can't castle out of check
            board.en_passant = undo[9]
            return None
        rook = g[r1][0]
        undo[10] = rook; undo[11] = rook.moved; undo[12] = 0; undo[13] = 3
        g[r1][0] = None; g[r1][3] = rook; rook.moved = True
        for col in (3, 2):   # d1/d8 and c1/c8 — don't include starting square
            saved = g[r1][col]
            g[r1][col] = piece; g[r0][c0] = None
            chk = is_in_check(board, color)
            g[r1][col] = saved; g[r0][c0] = piece
            if chk:
                g[r1][3] = None; g[r1][0] = rook; rook.moved = undo[11]
                board.en_passant = undo[9]
                return None

    if piece.kind == 'P' and (r1 - r0 == 2 or r0 - r1 == 2):
        board.en_passant = sq((r0 + r1) // 2, c1)

    g[r1][c1] = piece; g[r0][c0] = None
    piece.moved = True

    if piece.kind == 'P' and (r1 == 0 or r1 == 7):
        promoted = Piece(promotion, color)
        promoted.moved = True
        g[r1][c1] = promoted

    # Piece placement is the expensive part of the key. Update it from the
    # changed squares and restore the prior value verbatim during unmake.
    piece_hash = undo[19] ^ _ZOBRIST[(r0, c0, piece.kind, piece.color)]
    for changed, row, col in ((undo[6], r1, c1),
                              (undo[7], undo[8], c1),
                              (undo[10], r1, undo[12])):
        if changed is not None:
            piece_hash ^= _ZOBRIST[(row, col, changed.kind, changed.color)]
    if undo[10] is not None:
        piece_hash ^= _ZOBRIST[(r1, undo[13], undo[10].kind, undo[10].color)]
    placed = g[r1][c1]
    piece_hash ^= _ZOBRIST[(r1, c1, placed.kind, placed.color)]
    board._zobrist_pieces = piece_hash

    if is_in_check(board, color):
        unmake_move(board, undo)
        return None
    if undo[14] is not None:
        # Record only changed pieces. Feature sums are updated lazily, so
        # move generation and cutoffs do not pay for unused evaluations.
        changes = []
        for p, r, c, sign in ((piece, r0, c0, -1), (undo[6], r1, c1, -1),
                              (undo[7], undo[8], c1, -1), (g[r1][c1], r1, c1, 1),
                              (undo[10], r1, undo[12], -1),
                              (undo[10], r1, undo[13], 1)):
            if p is not None and p.kind != 'K':
                changes.append((p.kind, p.color, r, c, sign))
        refresh = color if piece.kind == 'K' else None
        board._nnue_acc = _NNUEAccumulator(undo[14], tuple(changes), refresh)
    irreversible = piece.kind == 'P' or undo[6] is not None or flag == 'ep'
    board.half_moves = 0 if irreversible else undo[15] + 1
    board.full_moves = undo[16] + (1 if color == 'b' else 0)
    undo[17] = _push_position(board, 'b' if color == 'w' else 'w', irreversible)
    return undo


def unmake_move(board, undo):
    (piece, prior_moved, r0, c0, r1, c1, captured,
     ep_pawn, ep_r, prior_ep, rook, rook_moved, rf, rt, prior_acc,
     prior_half, prior_full, pushed_position, prior_context, prior_piece_hash,
     prior_history_color) = undo
    g = board.grid
    g[r0][c0] = piece          # also discards any promoted piece at (r1,c1)
    piece.moved = prior_moved
    g[r1][c1] = captured
    if ep_pawn is not None:
        g[ep_r][c1] = ep_pawn
    if rook is not None:
        g[r1][rt] = None
        g[r1][rf] = rook
        rook.moved = rook_moved
    board.en_passant = prior_ep
    board._nnue_acc = prior_acc
    board._zobrist_pieces = prior_piece_hash
    board.half_moves = prior_half
    board.full_moves = prior_full
    if pushed_position is not None:
        board._position_stack.pop()
        count = board._repetition[pushed_position] - 1
        if count:
            board._repetition[pushed_position] = count
        else:
            del board._repetition[pushed_position]
    board._history_context = prior_context
    board._history_color = prior_history_color


def pseudo_legal_moves(board, color, tactical_only=False, quiet_only=False):
    """Yield movement candidates; make_move() must still verify king safety."""
    g = board.grid
    for r in range(8):
        for c in range(8):
            p = g[r][c]
            if p and p.color == color:
                for to_r, to_c, flag in raw_moves(board, r, c):
                    is_promotion = p.kind == 'P' and to_r in (0, 7)
                    tactical = (g[to_r][to_c] is not None
                                or flag == 'ep' or is_promotion)
                    if (tactical_only and not tactical) or (quiet_only and tactical):
                        continue
                    promotions = PROMOTION_PIECES if is_promotion else (None,)
                    for promotion in promotions:
                        yield (r, c, to_r, to_c, flag, promotion)


def _legal_candidate(board, move, king_pos):
    """Test a generated candidate using placement alone, restoring every square.

    Hashes, repetition history, moved flags, and NNUE accumulators are not
    needed to test attacks on our king. Castling retains make_move's checks
    for the starting, transit, and destination squares.
    """
    r0, c0, r1, c1, flag, _promotion = move
    if flag in ('castle_k', 'castle_q'):
        undo = make_move(board, *move)
        if undo is None:
            return False
        unmake_move(board, undo)
        return True

    g = board.grid
    piece, captured = g[r0][c0], g[r1][c1]
    ep_row = r1 + (1 if piece.color == 'w' else -1)
    ep_pawn = g[ep_row][c1] if flag == 'ep' else None
    g[r0][c0], g[r1][c1] = None, piece
    if flag == 'ep':
        g[ep_row][c1] = None
    try:
        target = (r1, c1) if piece.kind == 'K' else king_pos
        if target is None:
            return True
        opponent = 'b' if piece.color == 'w' else 'w'
        # A promotion's kind cannot change attacks by the opponent; its
        # occupancy is sufficient here. make_move creates the selected piece.
        return not square_attacked_by(board, *target, opponent)
    finally:
        g[r0][c0], g[r1][c1] = piece, captured
        if flag == 'ep':
            g[ep_row][c1] = ep_pawn


def _generate_legal_moves(board, color, tactical_only=False, stop_after_one=False):
    result = []
    king_pos = board.find_king(color)
    history_ready = False
    for move in pseudo_legal_moves(board, color, tactical_only=tactical_only):
        if not history_ready:
            # Preserve lazy synchronization after Board.set()/setup edits,
            # which the old make/unmake probe performed on its first move.
            _ensure_history(board, color)
            history_ready = True
        if _legal_candidate(board, move, king_pos):
            if stop_after_one:
                return move
            result.append(move)
    return result


def legal_moves(board, color):
    return _generate_legal_moves(board, color)


def legal_tactical_moves(board, color):
    """Generate legal captures, en-passant moves, and promotions directly."""
    return _generate_legal_moves(board, color, tactical_only=True)


def has_legal_move(board, color):
    """Check mobility without constructing the complete legal move list."""
    return bool(_generate_legal_moves(board, color, stop_after_one=True))


import random as _random


_rng = _random.Random(20250527)


_ZOBRIST = {}


for _r in range(8):
    for _c in range(8):
        for _kind in 'KQRBNP':
            for _col in ('w', 'b'):
                _ZOBRIST[(_r, _c, _kind, _col)] = _rng.getrandbits(64)


_ZOBRIST['w_turn'] = _rng.getrandbits(64)


_Z_CASTLING = [_rng.getrandbits(64) for _ in range(4)]


_Z_EP = [_rng.getrandbits(64) for _ in range(8)]


_MASK64 = (1 << 64) - 1


def _mix64(value):
    """Stable 64-bit mixer used for path-sensitive transposition keys."""
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9 & _MASK64
    value = (value ^ (value >> 27)) * 0x94d049bb133111eb & _MASK64
    return value ^ (value >> 31)


def _castling_hash(board):
    h = 0
    for side, row, offset in (('w', 7, 0), ('b', 0, 2)):
        king = board.grid[row][4]
        if king and king.kind == 'K' and king.color == side and not king.moved:
            for index, col in enumerate((7, 0)):
                rook = board.grid[row][col]
                if rook and rook.kind == 'R' and rook.color == side and not rook.moved:
                    h ^= _Z_CASTLING[offset + index]
    return h


def _effective_en_passant(board, color):
    """Return the EP square only when `color` has a legal en-passant capture."""
    if not board.en_passant:
        return None
    try:
        tr, tc = rc(board.en_passant)
    except (ValueError, IndexError):
        return None
    fr = tr + (1 if color == 'w' else -1)
    if not in_bounds(fr, tc) or board.grid[tr][tc] is not None:
        return None
    captured = board.grid[fr][tc]
    opponent = 'b' if color == 'w' else 'w'
    if captured is None or captured.kind != 'P' or captured.color != opponent:
        return None
    for fc in (tc - 1, tc + 1):
        if not in_bounds(fr, fc):
            continue
        pawn = board.grid[fr][fc]
        if pawn is None or pawn.kind != 'P' or pawn.color != color:
            continue
        board.grid[fr][fc] = None
        board.grid[fr][tc] = None
        board.grid[tr][tc] = pawn
        try:
            if not is_in_check(board, color):
                return board.en_passant
        finally:
            board.grid[fr][fc] = pawn
            board.grid[fr][tc] = captured
            board.grid[tr][tc] = None
    return None


def _compute_piece_hash(board):
    """Compute the placement-only key, used when a board cache is rebuilt."""
    h = 0
    for r in range(8):
        for c in range(8):
            p = board.grid[r][c]
            if p:
                h ^= _ZOBRIST[(r, c, p.kind, p.color)]
    return h


def _ensure_piece_hash(board):
    if getattr(board, '_zobrist_pieces', None) is None:
        board._zobrist_pieces = _compute_piece_hash(board)
    return board._zobrist_pieces


def _piece_hash(board, color):
    """Legacy opening-book key; keep existing saved books compatible."""
    h = _ensure_piece_hash(board)
    if color == 'w':
        h ^= _ZOBRIST['w_turn']
    return h


def zobrist_hash(board, color):
    """Search key including every right that changes the available moves."""
    h = _piece_hash(board, color) ^ _castling_hash(board)
    if board.en_passant:
        h ^= _Z_EP[COLS.index(board.en_passant[0])]
    return h


def _repetition_key(board, color):
    """FIDE position identity, ignoring an EP target that cannot be captured."""
    h = _piece_hash(board, color) ^ _castling_hash(board)
    ep = _effective_en_passant(board, color)
    if ep:
        h ^= _Z_EP[COLS.index(ep[0])]
    return h


def _ensure_history(board, color):
    """Initialize history, or recover safely after direct/debug board editing."""
    if (board._position_stack
            and getattr(board, '_history_color', None) == color):
        return board._position_stack[-1]
    key = _repetition_key(board, color)
    if not board._position_stack or board._position_stack[-1] != key:
        board._position_stack = [key]
        board._repetition = {key: 1}
        board._history_context = _mix64(key)
        board._history_color = color
    return key


def _push_position(board, color, irreversible=False):
    key = _repetition_key(board, color)
    board._position_stack.append(key)
    board._repetition[key] = board._repetition.get(key, 0) + 1
    if irreversible:
        board._history_context = _mix64(key)
    else:
        board._history_context = _mix64(
            (board._history_context * 0x9e3779b97f4a7c15) ^ key)
    board._history_color = color
    return key


def repetition_count(board, color):
    key = _ensure_history(board, color)
    return board._repetition.get(key, 0)


def tt_hash(board, color):
    """Position plus reversible history, preventing draw-sensitive TT reuse."""
    _ensure_history(board, color)
    return zobrist_hash(board, color) ^ _mix64(
        board._history_context ^ (board.half_moves * 0xd6e8feb86659fd93))


def is_insufficient_material(board):
    """True only when no legal sequence can end in checkmate."""
    minors = []
    for r, row in enumerate(board.grid):
        for c, piece in enumerate(row):
            if piece is None or piece.kind == 'K':
                continue
            if piece.kind in ('P', 'R', 'Q'):
                return False
            minors.append((piece.kind, (r + c) & 1))
    if len(minors) <= 1:
        return True
    return all(kind == 'B' for kind, _ in minors) and len({color for _, color in minors}) == 1


def automatic_draw_reason(board, color, moves=None):
    """Return an automatic FIDE draw reason, while preserving mate precedence."""
    _ensure_history(board, color)
    reason = None
    if is_insufficient_material(board):
        reason = 'insufficient material'
    elif repetition_count(board, color) >= 5:
        reason = 'fivefold repetition'
    elif board.half_moves >= 150:
        reason = 'seventy-five-move rule'
    if reason is None:
        return None
    if moves is None:
        moves = legal_moves(board, color)
    if not moves and is_in_check(board, color):
        return None
    return reason


def claimable_draw_reason(board, color, move=None):
    """Return a claimable draw reason now, or after the supplied intended move."""
    if move is not None:
        undo = make_move(board, *move_parts(move))
        if undo is None:
            return None
        try:
            return claimable_draw_reason(board, 'b' if color == 'w' else 'w')
        finally:
            unmake_move(board, undo)
    _ensure_history(board, color)
    if repetition_count(board, color) >= 3:
        return 'threefold repetition'
    if board.half_moves >= 100:
        return 'fifty-move rule'
    return None


def draw_status(board, color, moves=None, include_claimable=True):
    """Return ('automatic'|'claimable', reason), or None."""
    reason = automatic_draw_reason(board, color, moves)
    if reason:
        return ('automatic', reason)
    if include_claimable:
        reason = claimable_draw_reason(board, color)
        if reason:
            if moves is None and reason == 'fifty-move rule':
                moves = legal_moves(board, color)
            if moves == [] and is_in_check(board, color):
                return None
            return ('claimable', reason)
    return None


class _NNUEAccumulator:
    """A search position's lazy feature sums; parents survive move undo."""
    __slots__ = ('parent', 'changes', 'refresh', 'values', 'token')

    def __init__(self, parent=None, changes=(), refresh=None):
        self.parent = parent
        self.changes = changes
        self.refresh = refresh
        self.values = None
        self.token = parent.token if parent is not None else None


def board_to_fen(board, color):
    """
    Convert an internal Board + side-to-move ('w'/'b') into a standard FEN
    string.  Used for Syzygy tablebase probing (via python-chess) and handy
    for debugging / sharing positions.
    """
    rows = []
    for r in range(8):
        run, s = 0, ""
        for c in range(8):
            p = board.grid[r][c]
            if p is None:
                run += 1
            else:
                if run:
                    s += str(run); run = 0
                s += p.kind.upper() if p.color == 'w' else p.kind.lower()
        if run:
            s += str(run)
        rows.append(s)
    placement = "/".join(rows)            # grid[0] = rank 8 … grid[7] = rank 1

    def home_unmoved(r, c, kind, col):
        p = board.grid[r][c]
        return p is not None and p.kind == kind and p.color == col and not p.moved

    cr = ""
    if home_unmoved(7, 4, 'K', 'w'):
        if home_unmoved(7, 7, 'R', 'w'): cr += "K"
        if home_unmoved(7, 0, 'R', 'w'): cr += "Q"
    if home_unmoved(0, 4, 'K', 'b'):
        if home_unmoved(0, 7, 'R', 'b'): cr += "k"
        if home_unmoved(0, 0, 'R', 'b'): cr += "q"

    ep   = board.en_passant or "-"
    half = getattr(board, 'half_moves', 0)
    full = getattr(board, 'full_moves', 1)
    return f"{placement} {color} {cr or '-'} {ep} {half} {full}"
