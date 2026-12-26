"""Opening book and UCI/SAN/PGN move parsing."""

from ._dependencies import (
    os,
    pickle,
    random,
)
from .board import (
    Board,
    _piece_hash,
    apply_move,
    legal_moves,
    move_parts,
)
from .config import (
    OPENING_BOOK_FILE,
)


_OPENING_LINES = [
    # ─── King's Pawn ───
    # Ruy Lopez (Spanish)
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8",
    "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6",
    "e2e4 e7e5 g1f3 b8c6 f1b5 f7f5",                                                  # Schliemann
    # Italian Game
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d4 e5d4 c3d4 c5b4",                   # Giuoco Piano
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5 e1g1 d7d6 c2c3 a7a6",                   # Italian Quiet
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 b1c3 g8f6 d2d3 d7d6 c1g5",                        # Italian
    # Scotch Game
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 b1c3 f8b4",
    # King's Gambit
    "e2e4 e7e5 f2f4 e5f4 g1f3 g7g5 h2h4 g5g4 f3e5",
    "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6 b1c3 g8f6",
    # Petrov Defence
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4 d2d4 d6d5",
    # Philidor
    "e2e4 e7e5 g1f3 d7d6 d2d4 g8f6 b1c3 b8d7",
    # Vienna
    "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5 f4e5 f6e4",
    # Four Knights
    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4",
    # Sicilian Najdorf
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 f1e2 e7e5 d4b3 f8e7",
    # Sicilian Dragon
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6 c1e3 f8g7 f2f3 e8g8",
    # Sicilian Sveshnikov
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 d7d6",
    # Sicilian Taimanov
    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6 b1c3 d8c7",
    # Sicilian Classical
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6 c1g5",
    # Sicilian Closed
    "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7",
    # French Defence
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7 e4e5 f6d7",                              # Classical
    "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5 a2a3 b4c3",                              # Winawer
    "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7 f1d3",                                   # Tarrasch
    "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6 g1f3",                                   # Advance
    # Caro-Kann
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6",                    # Classical
    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6 f1e2 c6c5",                              # Advance
    "e2e4 c7c6 d2d4 d7d5 e4d5 c6d5 c2c4 g8f6",                                        # Exchange
    # Pirc / Modern
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 f2f4 f8g7",
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 g1f3 g8f6",
    # Scandinavian
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6 g1f3 c7c6",
    # Alekhine
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 g7g6",

    # ─── Queen's Pawn ───
    # Queen's Gambit Declined
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8 g1f3 h7h6 g5h4",
    "d2d4 d7d5 c2c4 e7e6 g1f3 g8f6 b1c3 f8e7 c1g5 h7h6",                              # Tartakower
    # Queen's Gambit Accepted
    "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6 f1c4 c7c5",
    # Slav
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4 a2a4 c8f5",
    # Semi-Slav
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6 c1g5 d5c4",
    # King's Indian Defence
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 f2f3 e8g8 c1e3 e7e5",                    # Sämisch
    # Nimzo-Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5",
    # Queen's Indian
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7 f1g2 f8e7",
    # Grünfeld
    "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5 e2e4 d5c3 b2c3 f8g7",
    # Catalan
    "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7 g1f3 e8g8",
    # Benoni
    "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5 c4d5 d7d6",
    # Dutch
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 f8e7",                                        # Classical
    "d2d4 f7f5 c2c4 g8f6 b1c3 e7e6 g1f3 f8b4",                                        # Nimzo-Dutch
    # London System
    "d2d4 g8f6 g1f3 d7d5 c1f4 c7c5 e2e3 b8c6 c2c3",
    # Trompowsky
    "d2d4 g8f6 c1g5",

    # ─── Flank Openings ───
    # English
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 f8b4 f1g2",
    "c2c4 g8f6 b1c3 e7e6 g1f3 d7d5",
    "c2c4 c7c5 g1f3 g8f6 g2g3 b7b6",                                                  # Symmetrical
    # Réti
    "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6 f1g2 f8e7 e1g1",
    # Bird's
    "f2f4 d7d5 g1f3 g8f6 e2e3",
    # King's Indian Attack
    "g1f3 d7d5 g2g3 g8f6 f1g2 c7c6 e1g1",
]


def _square_to_rc(sq):
    """e2 → (6,4)"""
    return (8 - int(sq[1]), 'abcdefgh'.index(sq[0]))


def _move_uci_to_internal(board, color, uci):
    """Convert UCI text to the canonical six-field internal move."""
    fr, fc = _square_to_rc(uci[:2])
    tr, tc = _square_to_rc(uci[2:4])
    requested = uci[4].upper() if len(uci) >= 5 else None
    for mv in legal_moves(board, color):
        r0, c0, r1, c1, _flag, promotion = move_parts(mv)
        if ((r0, c0, r1, c1) == (fr, fc, tr, tc)
                and (promotion is None or promotion == (requested or 'Q'))):
            return mv
    return None


def build_opening_book():
    """Build {position_hash: [(move, weight), ...]} from _OPENING_LINES."""
    book = {}
    for line in _OPENING_LINES:
        b     = Board()
        color = 'w'
        moves = line.strip().split()
        for uci in moves:
            mv = _move_uci_to_internal(b, color, uci)
            if mv is None:
                break    # invalid sequence
            key = _piece_hash(b, color)
            entry = book.setdefault(key, {})
            move_key = tuple(mv)
            entry[move_key] = entry.get(move_key, 0) + 1
            b = apply_move(b, *mv)
            if b is None: break
            color = 'b' if color == 'w' else 'w'
    # Convert inner dicts to weighted lists
    return {k: list(v.items()) for k, v in book.items()}


_OPENING_BOOK = None


def get_opening_book():
    global _OPENING_BOOK
    if _OPENING_BOOK is None:
        # Try to load from disk first (so PGN-augmented book persists)
        if os.path.exists(OPENING_BOOK_FILE):
            try:
                with open(OPENING_BOOK_FILE, 'rb') as f:
                    _OPENING_BOOK = pickle.load(f)
                    return _OPENING_BOOK
            except Exception:
                pass
        _OPENING_BOOK = build_opening_book()
        try:
            with open(OPENING_BOOK_FILE, 'wb') as f:
                pickle.dump(_OPENING_BOOK, f)
        except Exception:
            pass
    return _OPENING_BOOK


def opening_book_move(board, color):
    """Return a move from the book, or None if not in book."""
    book = get_opening_book()
    key  = _piece_hash(board, color)
    entries = book.get(key)
    if not entries:
        return None
    # Weighted random choice
    total   = sum(w for _, w in entries)
    pick    = random.uniform(0, total)
    running = 0
    for move_key, weight in entries:
        running += weight
        if running >= pick:
            return move_key
    return entries[0][0]


def _san_to_move(board, color, san):
    """Convert standard algebraic notation (Nf3, Bxc4, O-O) to internal move."""
    san = san.strip().rstrip('+#!?')
    # Castling
    if san in ('O-O', '0-0'):
        for mv in legal_moves(board, color):
            if mv[4] == 'castle_k': return mv
        return None
    if san in ('O-O-O', '0-0-0'):
        for mv in legal_moves(board, color):
            if mv[4] == 'castle_q': return mv
        return None

    # Piece type (default pawn)
    piece = 'P'
    s     = san
    if s and s[0] in 'KQRBN':
        piece = s[0]
        s     = s[1:]

    # Promotion
    promo = None
    if '=' in s:
        s, promo = s.split('=')
        promo = promo[0].upper()

    # Capture marker
    s = s.replace('x', '')

    # Destination (last 2 chars)
    if len(s) < 2:
        return None
    dest = s[-2:]
    try:
        tr, tc = _square_to_rc(dest)
    except Exception:
        return None

    # Disambiguation hints (any leading file/rank in s)
    hint = s[:-2]
    hint_file = hint_rank = None
    for ch in hint:
        if ch in 'abcdefgh': hint_file = 'abcdefgh'.index(ch)
        elif ch in '12345678': hint_rank = 8 - int(ch)

    # Find matching legal move
    for mv in legal_moves(board, color):
        r0, c0, r1, c1, flag, promotion = move_parts(mv)
        if (r1, c1) != (tr, tc): continue
        p = board.get(r0, c0)
        if p is None or p.kind != piece: continue
        if hint_file is not None and c0 != hint_file: continue
        if hint_rank is not None and r0 != hint_rank: continue
        if promotion is not None and promotion != (promo or 'Q'): continue
        return mv
    return None


def parse_pgn_file(path, max_games=None):
    """
    Yield lists of moves (each list = one game's moves in internal format).
    Skips games that can't be parsed cleanly.
    """
    import re
    if not os.path.exists(path):
        return

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()

    # Strip comments {…} and variations (…)
    text = re.sub(r'\{[^}]*\}', '', text)
    text = re.sub(r'\([^)]*\)', '', text)
    # Strip ALL PGN headers [Tag "value"] before splitting
    text = re.sub(r'\[[^\]]*\]', '', text)

    # Split on result tokens
    games_raw = re.split(r'(1-0|0-1|1/2-1/2|\*)', text)
    games = []
    for i in range(0, len(games_raw) - 1, 2):
        body   = games_raw[i]
        result = games_raw[i + 1]
        # Strip move numbers like 1. 1... 23.
        body = re.sub(r'\d+\.+', '', body)
        body = body.strip()
        if not body:
            continue
        moves_san = body.split()
        games.append((moves_san, result))

    parsed = 0
    for moves_san, result in games:
        b     = Board()
        color = 'w'
        moves = []
        ok    = True
        for san in moves_san:
            if san in ('1-0', '0-1', '1/2-1/2', '*'):
                break
            mv = _san_to_move(b, color, san)
            if mv is None:
                ok = False
                break
            moves.append((b.copy(), color, mv))
            b = apply_move(b, *mv)
            if b is None:
                ok = False; break
            color = 'b' if color == 'w' else 'w'

        if ok and len(moves) >= 6:
            outcome = (1.0 if result == '1-0' else
                      -1.0 if result == '0-1' else 0.0)
            yield moves, outcome
            parsed += 1
            if max_games and parsed >= max_games:
                return
