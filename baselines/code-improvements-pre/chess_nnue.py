"""
chess_nnue.py — NNUE Chess Engine

Play mode  :  python3 chess_nnue.py
Train mode :  python3 chess_nnue.py --train  (self-play forever, Ctrl+C to stop)

Move syntax:  e2e4  |  e7e8q (promotion)  |  e1g1 (castle)  |  resign

The engine learns from every self-play game it trains.
NNUE weights are saved to chess_nnue_weights.pt.
"""

import sys
import time
import random
import os
import pickle
import importlib.util
import multiprocessing as mp
import threading
import tempfile
import uuid
import json
import queue
import hashlib
from datetime import datetime, timezone

# Limit thread oversubscription — critical for multiprocessing
# Without this, each worker tries to use ALL CPU cores internally,
# causing 100% CPU usage even with few workers.
os.environ['OMP_NUM_THREADS']      = '1'
os.environ['MKL_NUM_THREADS']      = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS']  = '1'

import numpy as np

# PyTorch — used for GPU-accelerated neural network
# Install: pip install torch   (then restart)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    torch.set_num_threads(1)              # one thread per worker
    try:
        torch.set_num_interop_threads(1)  # settable only once / before parallel work
    except RuntimeError:
        pass                              # already set (old engine imported first)
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

# ══════════════════════════════════════════════════════
# ── SETTINGS — edit these to tune the engine ──────────
# ══════════════════════════════════════════════════════
TIME_LIMIT  = 16.0  # seconds AI thinks per move in-game  (↑ stronger, ↓ faster)
TRAIN_DEPTH = 6     # search depth during self-play training
NN_BLEND_CAP = 0.6  # max weight the NN gets in evaluate(); rest is classical eval
                    # (measured on M5, 4 workers, June 2026)
                    #  3 ≈ 1000+ games/hr (shallow, fast)
                    #  4 ≈  470 games/hr
                    #  5 ≈  235 games/hr (default — deeper AND faster than
                    #      the old 1.5s-per-move time-limited search)
                    #  6 ≈ half the speed of 5
NUM_WORKERS = 4     # parallel self-play workers during --train
                    #  0    = auto (use all CPU cores)
                    #  1    = single core (old behavior)
                    #  4,6,8 = use that many cores
WORK_MINUTES     = 60   # train continuously for this many minutes
COOLDOWN_MINUTES = 5    # then pause for this many minutes (lets CPU cool)
                        # set WORK_MINUTES = 0 to disable cooldown breaks
SELFPLAY_OPENING_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'match_openings.txt')
SELFPLAY_OPENING_MAX_PLIES = 8
SELFPLAY_INCLUDE_START_POSITION = True
SELFPLAY_DEDUPLICATE_POSITIONS = True
SELFPLAY_QUIET_ONLY = False
# ══════════════════════════════════════════════════════

# ── Unicode pieces ────────────────────────────────────────────────────────────
# Natural Unicode convention: White uses the OUTLINE series (U+2654–2659),
# Black uses the FILLED series (U+265A–265F). Encoding the side in the
# codepoint itself means terminals that draw these as colour emoji (ignoring
# the ANSI foreground colour) still render White light and Black dark.
UNICODE = {
    ('K', 'w'): '♔', ('Q', 'w'): '♕', ('R', 'w'): '♖',
    ('B', 'w'): '♗', ('N', 'w'): '♘', ('P', 'w'): '♙',
    ('K', 'b'): '♚', ('Q', 'b'): '♛', ('R', 'b'): '♜',
    ('B', 'b'): '♝', ('N', 'b'): '♞', ('P', 'b'): '♟',
}

COLS = 'abcdefgh'

# ── Piece values ──────────────────────────────────────────────────────────────
PIECE_VALUE = {'P': 100, 'N': 320, 'B': 330, 'R': 500, 'Q': 900, 'K': 20000}

# ── Piece-square tables (white's perspective, row 0 = rank 8) ─────────────────
PST = {
    'P': [
         0,  0,  0,  0,  0,  0,  0,  0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
         5,  5, 10, 25, 25, 10,  5,  5,
         0,  0,  0, 20, 20,  0,  0,  0,
         5, -5,-10,  0,  0,-10, -5,  5,
         5, 10, 10,-20,-20, 10, 10,  5,
         0,  0,  0,  0,  0,  0,  0,  0,
    ],
    'N': [
        -50,-40,-30,-30,-30,-30,-40,-50,
        -40,-20,  0,  0,  0,  0,-20,-40,
        -30,  0, 10, 15, 15, 10,  0,-30,
        -30,  5, 15, 20, 20, 15,  5,-30,
        -30,  0, 15, 20, 20, 15,  0,-30,
        -30,  5, 10, 15, 15, 10,  5,-30,
        -40,-20,  0,  5,  5,  0,-20,-40,
        -50,-40,-30,-30,-30,-30,-40,-50,
    ],
    'B': [
        -20,-10,-10,-10,-10,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5, 10, 10,  5,  0,-10,
        -10,  5,  5, 10, 10,  5,  5,-10,
        -10,  0, 10, 10, 10, 10,  0,-10,
        -10, 10, 10, 10, 10, 10, 10,-10,
        -10,  5,  0,  0,  0,  0,  5,-10,
        -20,-10,-10,-10,-10,-10,-10,-20,
    ],
    'R': [
         0,  0,  0,  0,  0,  0,  0,  0,
         5, 10, 10, 10, 10, 10, 10,  5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
        -5,  0,  0,  0,  0,  0,  0, -5,
         0,  0,  0,  5,  5,  0,  0,  0,
    ],
    'Q': [
        -20,-10,-10, -5, -5,-10,-10,-20,
        -10,  0,  0,  0,  0,  0,  0,-10,
        -10,  0,  5,  5,  5,  5,  0,-10,
         -5,  0,  5,  5,  5,  5,  0, -5,
          0,  0,  5,  5,  5,  5,  0, -5,
        -10,  5,  5,  5,  5,  5,  0,-10,
        -10,  0,  5,  0,  0,  0,  0,-10,
        -20,-10,-10, -5, -5,-10,-10,-20,
    ],
    'K_mid': [
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -30,-40,-40,-50,-50,-40,-40,-30,
        -20,-30,-30,-40,-40,-30,-30,-20,
        -10,-20,-20,-20,-20,-20,-20,-10,
         20, 20,  0,  0,  0,  0, 20, 20,
         20, 30, 10,  0,  0, 10, 30, 20,
    ],
    'K_end': [
        -50,-40,-30,-20,-20,-30,-40,-50,
        -30,-20,-10,  0,  0,-10,-20,-30,
        -30,-10, 20, 30, 30, 20,-10,-30,
        -30,-10, 30, 40, 40, 30,-10,-30,
        -30,-10, 30, 40, 40, 30,-10,-30,
        -30,-10, 20, 30, 30, 20,-10,-30,
        -30,-30,  0,  0,  0,  0,-30,-30,
        -50,-30,-30,-30,-30,-30,-30,-50,
    ],
}

def pst_score(kind, color, r, c, endgame=False):
    """Piece-square table bonus, always from white's perspective."""
    table_key = ('K_end' if endgame else 'K_mid') if kind == 'K' else kind
    table = PST.get(table_key, PST.get(kind, [0]*64))
    idx = r * 8 + c if color == 'w' else (7 - r) * 8 + c
    return table[idx]

# ── Board helpers ─────────────────────────────────────────────────────────────
def rc(sq: str):
    c, r = sq[0], sq[1]
    return (8 - int(r), COLS.index(c))

def sq(row, col):
    return COLS[col] + str(8 - row)

def in_bounds(r, c):
    return 0 <= r < 8 and 0 <= c < 8

# ── Fast attack detection ─────────────────────────────────────────────────────
_KNIGHT_OFFSETS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]
_KING_OFFSETS   = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
_DIAG_DIRS      = [(-1,-1),(-1,1),(1,-1),(1,1)]
_CROSS_DIRS     = [(-1,0),(1,0),(0,-1),(0,1)]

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


# ── Piece ─────────────────────────────────────────────────────────────────────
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

# ── Board ─────────────────────────────────────────────────────────────────────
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

# ── Move generation ───────────────────────────────────────────────────────────
PROMOTION_PIECES = ('Q', 'R', 'B', 'N')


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


# ── Make/unmake (in-place apply_move for the search) ─────────────────────────
# apply_move() copies the whole 64-square board for every move tried — the
# profiler showed that as millions of Piece.copy calls per search. make_move
# mutates the board in place and returns an undo record; unmake_move restores
# it exactly. Semantics mirror apply_move: returns None (board restored) for
# illegal moves (king left in check / castling through check).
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


def _generate_legal_moves(board, color, tactical_only=False, stop_after_one=False):
    result = []
    g = board.grid
    for r in range(8):
        for c in range(8):
            p = g[r][c]
            if p and p.color == color:
                for to_r, to_c, flag in raw_moves(board, r, c):
                    is_promotion = p.kind == 'P' and to_r in (0, 7)
                    if (tactical_only and g[to_r][to_c] is None
                            and flag != 'ep' and not is_promotion):
                        continue
                    promotions = PROMOTION_PIECES if is_promotion else (None,)
                    for promotion in promotions:
                        u = make_move(board, r, c, to_r, to_c, flag, promotion)
                        if u is not None:
                            unmake_move(board, u)
                            move = (r, c, to_r, to_c, flag, promotion)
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

# ── Zobrist hashing for transposition table ───────────────────────────────────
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

# ── Transposition table ───────────────────────────────────────────────────────
# Entry: (depth, flag, value, best_move)   flag: 'exact' | 'lower' | 'upper'
_TT = {}
TT_SIZE = 1 << 20   # ~1M entries
_TT_MOVE_HINTS = {}
TT_MOVE_HINT_SIZE = 1 << 18
_TT_HINT_GENERATION = 0
MATE_SCORE = 99000
MAX_PLY = 96
MATE_THRESHOLD = MATE_SCORE - MAX_PLY

def tt_store(key, depth, flag, value, move, ply=0):
    # Store distance from this position, independent of the current root.
    if value >= MATE_THRESHOLD:
        value += ply
    elif value <= -MATE_THRESHOLD:
        value -= ply
    _TT[key % TT_SIZE] = (key, depth, flag, value, move)

def tt_probe(key, depth, alpha, beta, ply=0):
    entry = _TT.get(key % TT_SIZE)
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
    global _TT_HINT_GENERATION
    _TT_HINT_GENERATION = (_TT_HINT_GENERATION + 1) & 0xffff


def tt_hint_store(key, depth, move):
    """Store a draw-insensitive move-ordering hint, never a reusable score."""
    if move is None:
        return
    slot = key % TT_MOVE_HINT_SIZE
    previous = _TT_MOVE_HINTS.get(slot)
    if (previous is None or previous[2] != _TT_HINT_GENERATION
            or depth >= previous[1]):
        _TT_MOVE_HINTS[slot] = (key, int(depth), _TT_HINT_GENERATION, move)


def tt_hint_probe(key):
    entry = _TT_MOVE_HINTS.get(key % TT_MOVE_HINT_SIZE)
    return entry[3] if entry is not None and entry[0] == key else None


# ══════════════════════════════════════════════════════════════════════════════
# ── Neural Network (AlphaZero-style self-learning evaluator) ──────────────────
# ══════════════════════════════════════════════════════════════════════════════

WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chess_nnue_weights.npz')
REPLAY_FILE  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chess_nnue_replay.pkl')
TRAINING_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 'chess_nnue_training.jsonl')
TEACHER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'pythonengine', 'chess.py')
CHECKPOINT_SCHEMA_VERSION = 3
REPLAY_SCHEMA_VERSION = 3
TRAINING_SAMPLE_SCHEMA_VERSION = 2
DEFAULT_SELFPLAY_SEED = 20260909
TRAIN_TARGET_SCORE_SCALE = 600.0
TRAIN_OUTCOME_WEIGHT = 0.75
NNUE_OUTPUT_CP_SCALE = 900
VALIDATION_FRACTION = 0.15
VALIDATION_SPLIT_SEED = 20260909
VALIDATION_MAX_SAMPLES = 4096

TEACHER_MOVE_TIME = 0.5
TEACHER_MATCH_GAMES = 12
TEACHER_MATCH_WIN_RATE = 0.60
TEACHER_MATCH_MARGIN = 2

# Teacher supervision is disabled by user choice: keep the NNUE model training
# on self-play only once it is ready to continue independently.
_teacher_engine = None


def _load_teacher_engine():
    """Load the stronger classical engine from chess.py without executing it as a script."""
    global _teacher_engine
    if _teacher_engine is not None:
        return _teacher_engine
    if not os.path.exists(TEACHER_FILE):
        return None
    try:
        spec = importlib.util.spec_from_file_location('teacher_chess', TEACHER_FILE)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _teacher_engine = mod
        return mod
    except Exception:
        sys.modules.pop('teacher_chess', None)
        return None


def teacher_best_move(board, color, time_limit=TEACHER_MOVE_TIME, max_depth=6):
    """Return the classical engine move for `board` and `color`."""
    mod = _load_teacher_engine()
    if mod is None:
        return None
    try:
        return mod.best_move_id(board.copy(), color, time_limit=time_limit, max_depth=max_depth)
    except Exception:
        return None


def teacher_eval(board, color):
    """Classical engine evaluation, normalized to [-1, 1]."""
    mod = _load_teacher_engine()
    if mod is None:
        return 0.0
    try:
        val = mod.evaluate(board.copy())
        if color == 'b':
            val = -val
        return float(np.clip(val / 2000.0, -1.0, 1.0))
    except Exception:
        return 0.0


def teacher_target(board, color, outcome=None):
    """Create a training target from actual outcome or teacher eval."""
    if outcome is not None:
        return float(outcome if color == 'w' else -outcome)
    return teacher_eval(board, color)


def _play_one_desk_match(nn_color='w', teacher_color='b', nn_time=0.35, teacher_time=0.5, max_depth=6):
    """Play a single game with NNUE as `nn_color`, teacher as `teacher_color`."""
    board = Board()
    turn = 'w'
    opp = {'w': 'b', 'b': 'w'}
    MAX_MOVES = 200

    for _ in range(MAX_MOVES):
        legal = legal_moves(board, turn)
        if not legal:
            if is_in_check(board, turn):
                winner = opp[turn]
                return 1.0 if winner == nn_color else -1.0
            return 0.0
        if draw_status(board, turn, legal):
            return 0.0

        if turn == nn_color:
            move = best_move_id(board, turn, time_limit=nn_time, max_depth=max_depth)
            if move is None:
                return -1.0 if nn_color == 'w' else 1.0
        else:
            move = teacher_best_move(board, turn, time_limit=teacher_time, max_depth=max_depth)
            if move is None:
                return 1.0 if nn_color == 'w' else -1.0

        r0, c0, r1, c1, flag, promotion = move_parts(move)
        board = apply_move(board, r0, c0, r1, c1, flag, promotion)
        if board is None:
            return 0.0
        turn = opp[turn]

    return 0.0


def teacher_match_summary(num_games=TEACHER_MATCH_GAMES, nn_time=0.35, teacher_time=0.5, max_depth=6):
    """Run a small duel and return the tactical verdict: NNUE wins, teacher wins, or draw."""
    if _load_teacher_engine() is None:
        return {'nn_wins': 0, 'teacher_wins': 0, 'draws': 0, 'total': 0, 'nn_win_rate': 0.0}

    nn_wins = 0
    teacher_wins = 0
    draws = 0
    total = 0

    for game_idx in range(num_games):
        nn_color = 'w' if game_idx % 2 == 0 else 'b'
        teacher_color = 'b' if nn_color == 'w' else 'w'
        score = _play_one_desk_match(nn_color, teacher_color, nn_time, teacher_time, max_depth)
        total += 1
        if score > 0.0:
            nn_wins += 1
        elif score < 0.0:
            teacher_wins += 1
        else:
            draws += 1

    win_rate = (nn_wins / total) if total else 0.0
    return {
        'nn_wins': nn_wins,
        'teacher_wins': teacher_wins,
        'draws': draws,
        'total': total,
        'nn_win_rate': win_rate,
    }


def should_continue_teacher_training(teacher_gate_value):
    """Teacher supervision is intentionally disabled. Keep self-play training only."""
    return False


# ── Board encoding ───────────────────────────────────────────────────────────
_NN_INPUT  = 776    # 12 planes × 64 squares + 8 features
_PIECE_PLANE = {
    ('K','w'):0,('Q','w'):1,('R','w'):2,('B','w'):3,('N','w'):4,('P','w'):5,
    ('K','b'):6,('Q','b'):7,('R','b'):8,('B','b'):9,('N','b'):10,('P','b'):11,
}
_PVAL_NN = {'P':1,'N':3,'B':3,'R':5,'Q':9,'K':0}

# ── NNUE feature encoding (HalfKP: king-relative piece features) ──────────────
# Each piece becomes a feature indexed by (own-king square, piece square, type),
# so king safety / king-piece geometry is built into the input — the chess-logic
# upgrade over the old flat 12-plane MLP encoding.
#   index = king_sq*640 + piece_sq*10 + piece_type      (per perspective)
NNUE_N_FEATURES = 64 * 64 * 10          # 40960
_NNUE_ORDER = {'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4}   # kings are the anchor

def _persp_features(board, persp):
    """Active HalfKP feature indices for perspective `persp` ('w'/'b').
    The board is oriented so the perspective side is 'us'; black mirrors ranks."""
    g = board.grid
    ksq = None
    pieces = []
    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if not p:
                continue
            sq = (7 - r) * 8 + c            # a1=0 … h8=63
            if persp == 'b':
                sq ^= 56                    # mirror ranks for black's view
            if p.kind == 'K':
                if p.color == persp:
                    ksq = sq
                continue
            pieces.append((sq, p.kind, p.color))
    if ksq is None:
        return np.zeros(0, dtype=np.int64)
    base = ksq * 640
    out  = np.empty(len(pieces), dtype=np.int64)
    for i, (sq, kind, pc) in enumerate(pieces):
        out[i] = base + sq * 10 + (_NNUE_ORDER[kind] + (0 if pc == persp else 5))
    return out

def nnue_features(board, color):
    """(stm_indices, nstm_indices) for the position from `color`'s perspective."""
    other = 'b' if color == 'w' else 'w'
    return (_persp_features(board, color), _persp_features(board, other))

# Kept under the original name so the rest of the engine (replay buffer,
# import_pgn, predict, batch_train) is unchanged — only the *content* differs.
def encode_board(board, color):
    return nnue_features(board, color)


def score_to_training_value(score, scale=TRAIN_TARGET_SCORE_SCALE):
    """Convert a side-to-move centipawn search score to a bounded value target."""
    if score is None:
        return None
    score = float(score)
    if not np.isfinite(score):
        return 1.0 if score > 0 else -1.0
    if abs(score) >= MATE_THRESHOLD:
        return 1.0 if score > 0 else -1.0
    return float(np.tanh(score / float(scale)))


def neural_value_to_cp(value, scale=NNUE_OUTPUT_CP_SCALE):
    """Apply the exact raw-network-value to centipawn conversion used in play."""
    return int(float(value) * int(scale))


def runtime_evaluation_score(classical_cp, neural_cp, blend,
                             post_blend_cp=0, forced_cp=None):
    """Combine evaluation terms exactly as ``evaluate()`` does at runtime.

    Inputs and the result are White-positive centipawns. ``classical_cp`` is
    the hand-written score before the NNUE blend. Endgame technique remains a
    post-blend term, and a forced score represents exact dead-draw handling.
    """
    weight = float(blend)
    if not 0.0 <= weight <= 1.0:
        raise ValueError('NNUE evaluation blend must be between 0 and 1')
    if forced_cp is not None:
        return int(forced_cp)
    score = int(classical_cp)
    if weight > 0.0:
        score = int(score * (1.0 - weight) + int(neural_cp) * weight)
    return score + int(post_blend_cp)


def combine_training_target(outcome_target, search_target,
                            outcome_weight=TRAIN_OUTCOME_WEIGHT):
    """Mix side-relative outcome and search targets, using either when alone."""
    if outcome_target is None and search_target is None:
        return None
    if outcome_target is None:
        return float(np.clip(search_target, -1.0, 1.0))
    if search_target is None:
        return float(np.clip(outcome_target, -1.0, 1.0))
    weight = float(outcome_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError('outcome_weight must be between 0 and 1')
    target = weight * float(outcome_target) + (1.0 - weight) * float(search_target)
    return float(np.clip(target, -1.0, 1.0))


def training_sample_encoding(sample):
    return sample['encoding'] if isinstance(sample, dict) else sample[0]


def training_sample_target(sample, outcome_weight=TRAIN_OUTCOME_WEIGHT):
    if not isinstance(sample, dict):
        return float(sample[1])
    if 'outcome_target' in sample or 'search_target' in sample:
        return combine_training_target(sample.get('outcome_target'),
                                       sample.get('search_target'), outcome_weight)
    target = sample.get('target')
    return None if target is None else float(target)


def validation_game_split(game_id, fraction=VALIDATION_FRACTION,
                          seed=VALIDATION_SPLIT_SEED):
    """Assign every position from one game to the same deterministic split."""
    if game_id is None:
        return 'train'
    if not 0.0 <= fraction < 1.0:
        raise ValueError('validation fraction must be in [0, 1)')
    digest = hashlib.sha256(f'{seed}:{game_id}'.encode('utf-8')).digest()
    bucket = int.from_bytes(digest[:8], 'big') / float(1 << 64)
    return 'validation' if bucket < fraction else 'train'


class _NNUEAccumulator:
    """A search position's lazy feature sums; parents survive move undo."""
    __slots__ = ('parent', 'changes', 'refresh', 'values', 'token')

    def __init__(self, parent=None, changes=(), refresh=None):
        self.parent = parent
        self.changes = changes
        self.refresh = refresh
        self.values = None
        self.token = parent.token if parent is not None else None


def _checkpoint_path(path=None):
    raw = os.fspath(path or WEIGHTS_FILE)
    return raw[:-4] + '.pt' if raw.endswith('.npz') else raw


def _fsync_parent(path):
    """Best-effort directory sync after an atomic replacement."""
    try:
        descriptor = os.open(os.path.dirname(path) or '.', os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def _atomic_torch_save(payload, path):
    """Write a checkpoint beside its destination, then replace atomically."""
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_pickle_dump(payload, path):
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_parent(path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _capture_rng_state():
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
    }
    if _TORCH_OK:
        state['torch_cpu'] = torch.get_rng_state()
        if torch.cuda.is_available():
            state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return False
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    if _TORCH_OK and state.get('torch_cpu') is not None:
        torch.set_rng_state(state['torch_cpu'].cpu())
        if torch.cuda.is_available() and state.get('torch_cuda') is not None:
            torch.cuda.set_rng_state_all(state['torch_cuda'])
    return True


def append_training_event(event, path=None):
    """Durably append one small, JSON-serializable training event."""
    record = dict(event)
    record.setdefault('recorded_utc', datetime.now(timezone.utc).isoformat())
    data = (json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    destination = os.path.abspath(path or TRAINING_LOG_FILE)
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    descriptor = os.open(destination, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return record


# ── PyTorch network (GPU) ─────────────────────────────────────────────────────
if _TORCH_OK:
    # PyTorch device for batched training. Search always uses a CPU NumPy
    # snapshot to avoid GPU transfers and Torch dispatch at every position.
    # On this M5, a real 1,024-position replay batch measured 0.070 s on CPU
    # versus 0.115 s on warm MPS, so Apple-GPU training remains disabled.
    if torch.cuda.is_available():
        _DEVICE = torch.device('cuda')
    else:
        _DEVICE = torch.device('cpu')

    class _NNUE(nn.Module):
        """
        NNUE-style evaluator (HalfKP features) — built for CPU alpha-beta.
          Feature transformer : EmbeddingBag(40960 → 256), shared across both
                                perspectives (sparse: only ~30 features active)
          Accumulator         : concat(stm, nstm) = 512, clipped-ReLU
          Head                : 512 → 32 → 32 → 1, tanh output (-1..+1)
        Training uses PyTorch; search uses equivalent float32 NumPy inference
        with lazy incremental accumulators. Checkpoint shapes are unchanged.
        """
        def __init__(self, n_features=NNUE_N_FEATURES, acc=256):
            super().__init__()
            self.ft  = nn.EmbeddingBag(n_features, acc, mode='sum')
            self.ftb = nn.Parameter(torch.zeros(acc))
            self.l1  = nn.Linear(2 * acc, 32)
            self.l2  = nn.Linear(32, 32)
            self.out = nn.Linear(32, 1)
            nn.init.normal_(self.ft.weight, std=0.01)
            for m in (self.l1, self.l2, self.out):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

        def forward(self, stm_idx, stm_off, nstm_idx, nstm_off):
            a_stm  = self.ft(stm_idx,  stm_off)  + self.ftb
            a_nstm = self.ft(nstm_idx, nstm_off) + self.ftb
            x = torch.clamp(torch.cat([a_stm, a_nstm], dim=1), 0.0, 1.0)
            x = torch.clamp(self.l1(x), 0.0, 1.0)
            x = torch.clamp(self.l2(x), 0.0, 1.0)
            return torch.tanh(self.out(x))


class ChessNet:
    """
    Chess evaluation network.
    PyTorch training with replay samples and CPU NumPy search inference.
    """
    def __init__(self):
        self.games_trained = 0
        self.lam           = 0.7
        self._inference = None
        self.model_version = 0
        self.training_steps = 0
        self.training_run_id = uuid.uuid4().hex
        self.selfplay_seed = DEFAULT_SELFPLAY_SEED
        self.selfplay_seed_counter = 0
        self.worker_version_counts = {}
        self.selfplay_result_counts = {}
        self.last_selfplay = None
        self.target_outcome_weight = TRAIN_OUTCOME_WEIGHT
        self.eval_blend = 0.0
        self.eval_blend_evidence = None
        self.last_validation = None
        self.checkpoint_schema_version = 0
        self.checkpoint_config = {}
        self.last_load_error = None
        self._checkpoint_rng_state = None
        self._last_checkpoint_metadata = None

        if _TORCH_OK:
            self._nnue  = _NNUE().to(_DEVICE)
            self._opt   = optim.Adam(self._nnue.parameters(), lr=1e-3,
                                     weight_decay=1e-5)
            self._sched = optim.lr_scheduler.StepLR(self._opt,
                                                     step_size=500, gamma=0.5)
            self._use_torch = True
            self._prev_v = None
        else:
            # Numpy fallback (same as before)
            self._use_torch = False
            self._build_numpy()
            self._init_velocity()

    # ── Numpy fallback ────────────────────────────────────────────────────
    def _build_numpy(self):
        s1=np.sqrt(2.0/776); s2=np.sqrt(2.0/256); s3=np.sqrt(2.0/128)
        self.W1=np.random.randn(776,256)*s1; self.b1=np.zeros(256)
        self.W2=np.random.randn(256,128)*s2; self.b2=np.zeros(128)
        self.W3=np.random.randn(128,  1)*s3; self.b3=np.zeros(1)

    def _init_velocity(self):
        self.vW1=np.zeros_like(self.W1); self.vb1=np.zeros_like(self.b1)
        self.vW2=np.zeros_like(self.W2); self.vb2=np.zeros_like(self.b2)
        self.vW3=np.zeros_like(self.W3); self.vb3=np.zeros_like(self.b3)

    def _np_forward(self, x):
        self._x  = x
        self._h1 = np.maximum(0, x @ self.W1 + self.b1)
        self._h2 = np.maximum(0, self._h1 @ self.W2 + self.b2)
        out = np.tanh(self._h2 @ self.W3 + self.b3)
        self._out = out; return float(out[0])

    def _np_backward(self, delta):
        d3=delta*(1-self._out**2); gW3=np.outer(self._h2,d3); gb3=d3
        d2=(d3@self.W3.T)*(self._h2>0); gW2=np.outer(self._h1,d2); gb2=d2
        d1=(d2@self.W2.T)*(self._h1>0); gW1=np.outer(self._x,d1);  gb1=d1
        return gW1,gb1,gW2,gb2,gW3,gb3

    def _np_update(self, gW1,gb1,gW2,gb2,gW3,gb3, lr=0.001):
        m=0.9
        self.vW1=m*self.vW1+lr*gW1; self.W1+=self.vW1
        self.vb1=m*self.vb1+lr*gb1; self.b1+=self.vb1
        self.vW2=m*self.vW2+lr*gW2; self.W2+=self.vW2
        self.vb2=m*self.vb2+lr*gb2; self.b2+=self.vb2
        self.vW3=m*self.vW3+lr*gW3; self.W3+=self.vW3
        self.vb3=m*self.vb3+lr*gb3; self.b3+=self.vb3

    # ── Public API ────────────────────────────────────────────────────────
    def _inference_weights(self):
        """CPU snapshot shared by all searches until training/loading changes it."""
        if self._inference is None:
            self._inference = {
                name: param.detach().cpu().numpy().copy()
                for name, param in self._nnue.named_parameters()
            }
        return self._inference

    def _accumulators(self, board, weights):
        state = getattr(board, '_nnue_acc', None)
        if state is None or state.token is not weights:
            state = _NNUEAccumulator()
            state.token = weights
            board._nnue_acc = state
        if state.values is not None:
            return state.values

        pending = []
        base = state
        while base is not None and base.values is None:
            pending.append(base)
            base = base.parent
        changes = [change for node in pending for change in node.changes]
        values = []
        for index, side in enumerate(('w', 'b')):
            if (base is None or len(changes) > 30
                    or any(node.refresh == side for node in pending)):
                # Moving this perspective's king changes every HalfKP index.
                features = _persp_features(board, side)
                acc = weights['ft.weight'][features].sum(axis=0) + weights['ftb']
            else:
                acc = base.values[index].copy()
                kr, kc = board.find_king(side)
                king_sq = (7 - kr) * 8 + kc
                if side == 'b':
                    king_sq ^= 56
                for kind, color, r, c, sign in changes:
                    piece_sq = (7 - r) * 8 + c
                    if side == 'b':
                        piece_sq ^= 56
                    feature = (king_sq * 640 + piece_sq * 10 + _NNUE_ORDER[kind]
                               + (0 if color == side else 5))
                    if sign > 0:
                        acc += weights['ft.weight'][feature]
                    else:
                        acc -= weights['ft.weight'][feature]
            values.append(acc)
        state.values = tuple(values)
        # A computed position no longer needs its pending update chain.
        state.parent = None
        state.changes = ()
        return state.values

    def _predict_value(self, board, color):
        """Raw side-relative network output, without per-node Torch overhead."""
        weights = self._inference_weights()
        white, black = self._accumulators(board, weights)
        x = np.concatenate((white, black) if color == 'w' else (black, white))
        np.clip(x, 0.0, 1.0, out=x)
        for layer in ('l1', 'l2'):
            x = weights[layer + '.weight'] @ x + weights[layer + '.bias']
            np.clip(x, 0.0, 1.0, out=x)
        return float(np.tanh(weights['out.weight'] @ x + weights['out.bias'])[0])

    def predict(self, board, color):
        """Return centipawn score (+ve = white better)."""
        val = self._predict_value(board, color)
        cp = neural_value_to_cp(val)              # stm-relative → white-positive
        return cp if color == 'w' else -cp

    # ── TD hooks (kept for API compatibility; NNUE learns via batch_train) ──
    def td_step(self, board, color, reward=None):
        return

    def td_reset(self):
        self._prev_v = None

    def td_finish(self, board, outcome):
        self.games_trained += 1
        self.save()

    # ── Batch training from replay buffer / teacher distillation ──────────
    def batch_train(self, samples):
        """Train on (encoding, target) pairs. encoding = (stm_idx, nstm_idx);
        target in [-1,1] (game outcome, or the old engine's eval for distillation)."""
        if not samples:
            return
        self._inference = None
        _TT.clear()
        _TT_MOVE_HINTS.clear()
        def collate(arrs):
            offs = np.zeros(len(arrs), dtype=np.int64)
            acc  = 0
            for i, a in enumerate(arrs):
                offs[i] = acc; acc += len(a)
            flat = np.concatenate(arrs) if acc > 0 else np.zeros(0, dtype=np.int64)
            return (torch.from_numpy(flat).to(_DEVICE),
                    torch.from_numpy(offs).to(_DEVICE))
        pairs = [(training_sample_encoding(sample),
                  training_sample_target(sample, self.target_outcome_weight))
                 for sample in samples]
        pairs = [(encoding, target) for encoding, target in pairs if target is not None]
        if not pairs:
            return
        si, so = collate([pair[0][0] for pair in pairs])
        ni, no = collate([pair[0][1] for pair in pairs])
        y = torch.tensor([pair[1] for pair in pairs], dtype=torch.float32,
                         device=_DEVICE).unsqueeze(1)
        for _ in range(4):
            self._opt.zero_grad()
            pred = self._nnue(si, so, ni, no)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            nn.utils.clip_grad_norm_(self._nnue.parameters(), 1.0)
            self._opt.step()
        self._sched.step()
        self.training_steps += 1
        self.model_version += 1

    def predict_training_samples(self, samples, batch_size=1024):
        """Return side-to-move network values for replay encodings."""
        if not samples:
            return np.zeros(0, dtype=np.float64)

        def collate(arrs):
            offsets = np.zeros(len(arrs), dtype=np.int64)
            count = 0
            for index, array in enumerate(arrs):
                offsets[index] = count
                count += len(array)
            flat = np.concatenate(arrs) if count else np.zeros(0, dtype=np.int64)
            return (torch.from_numpy(flat).to(_DEVICE),
                    torch.from_numpy(offsets).to(_DEVICE))

        predictions = []
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                encodings = [training_sample_encoding(sample)
                             for sample in samples[start:start + batch_size]]
                si, so = collate([encoding[0] for encoding in encodings])
                ni, no = collate([encoding[1] for encoding in encodings])
                values = self._nnue(si, so, ni, no).squeeze(1)
                predictions.extend(values.detach().cpu().numpy().astype(np.float64))
        return np.asarray(predictions, dtype=np.float64)

    def restore_training_rng(self, consume=True):
        """Restore main-process RNG state captured by the loaded checkpoint."""
        state = self._checkpoint_rng_state
        restored = _restore_rng_state(state)
        if restored and consume:
            self._checkpoint_rng_state = None
        return restored

    def record_selfplay_game(self, worker_id, model_version, seed_index,
                             seed, outcome, positions, result=None,
                             termination=None):
        version_key = str(int(model_version))
        self.worker_version_counts[version_key] = (
            self.worker_version_counts.get(version_key, 0) + 1)
        if result is None:
            result = ('white_win' if outcome is not None and outcome > 0 else
                      'black_win' if outcome is not None and outcome < 0 else 'draw')
        self.selfplay_result_counts[result] = self.selfplay_result_counts.get(result, 0) + 1
        event = {
            'event': 'selfplay_game',
            'run_id': self.training_run_id,
            'game': int(self.games_trained),
            'worker_id': int(worker_id),
            'model_version': int(model_version),
            'current_model_version': int(self.model_version),
            'seed_index': int(seed_index),
            'seed': int(seed),
            'result': result,
            'termination': termination,
            'completed': result in ('white_win', 'black_win', 'draw'),
            'outcome': None if outcome is None else float(outcome),
            'positions': int(positions),
        }
        self.last_selfplay = event
        return event

    # ── Save / Load ───────────────────────────────────────────────────────
    def save(self, path=None, extra_metadata=None):
        pt_file = _checkpoint_path(path)
        saved_at = datetime.now(timezone.utc).isoformat()
        config = {
            'nnue_features': NNUE_N_FEATURES,
            'accumulator_size': 256,
            'hidden_sizes': [32, 32],
            'optimizer': 'Adam',
            'scheduler': 'StepLR',
            'scheduler_step_size': 500,
            'scheduler_gamma': 0.5,
            'train_depth': TRAIN_DEPTH,
            'nn_blend_cap': NN_BLEND_CAP,
            'training_target_score_scale': TRAIN_TARGET_SCORE_SCALE,
            'validation_fraction': VALIDATION_FRACTION,
            'validation_split_seed': VALIDATION_SPLIT_SEED,
        }
        metadata = {
            'format': 'python-chess-nnue',
            'schema_version': CHECKPOINT_SCHEMA_VERSION,
            'saved_at_utc': saved_at,
            'run_id': self.training_run_id,
            'model_version': int(self.model_version),
            'training_steps': int(self.training_steps),
            'games_trained': int(self.games_trained),
            'selfplay_seed': int(self.selfplay_seed),
            'selfplay_seed_counter': int(self.selfplay_seed_counter),
            'worker_version_counts': dict(self.worker_version_counts),
            'selfplay_result_counts': dict(self.selfplay_result_counts),
            'last_selfplay': self.last_selfplay,
            'target_outcome_weight': float(self.target_outcome_weight),
            'eval_blend': float(self.eval_blend),
            'eval_blend_evidence': self.eval_blend_evidence,
            'last_validation': self.last_validation,
            'learning_rates': [float(group['lr']) for group in self._opt.param_groups],
            'config': config,
            'versions': {
                'python': sys.version,
                'numpy': np.__version__,
                'torch': torch.__version__,
            },
        }
        if extra_metadata:
            metadata['extra'] = dict(extra_metadata)
        payload = {
            'schema_version': CHECKPOINT_SCHEMA_VERSION,
            'metadata': metadata,
            'model': self._nnue.state_dict(),
            'opt': self._opt.state_dict(),
            'sched': self._sched.state_dict(),
            'games': int(self.games_trained),       # legacy reader compatibility
            'model_version': int(self.model_version),
            'training_steps': int(self.training_steps),
            'rng_state': _capture_rng_state(),
        }
        _atomic_torch_save(payload, pt_file)
        self.checkpoint_schema_version = CHECKPOINT_SCHEMA_VERSION
        self.checkpoint_config = config
        self._last_checkpoint_metadata = metadata
        return dict(metadata)

    def load(self, path=None, restore_rng=False, load_optimizer=True):
        pt_file = _checkpoint_path(path)
        if os.path.exists(pt_file):
            try:
                try:
                    ck = torch.load(pt_file, map_location=_DEVICE, weights_only=False)
                except TypeError:
                    ck = torch.load(pt_file, map_location=_DEVICE)
                self._nnue.load_state_dict(ck['model'])
                self._inference = None
                _TT.clear()
                _TT_MOVE_HINTS.clear()
                if load_optimizer and ck.get('opt') is not None:
                    self._opt.load_state_dict(ck['opt'])
                if load_optimizer and ck.get('sched') is not None:
                    self._sched.load_state_dict(ck['sched'])
                metadata = ck.get('metadata') or {}
                self.games_trained = int(metadata.get('games_trained', ck.get('games', 0)))
                self.training_steps = int(metadata.get(
                    'training_steps', ck.get('training_steps', 0)))
                self.model_version = int(metadata.get(
                    'model_version', ck.get('model_version', self.training_steps)))
                self.training_run_id = metadata.get('run_id', self.training_run_id)
                self.selfplay_seed = int(metadata.get('selfplay_seed', DEFAULT_SELFPLAY_SEED))
                self.selfplay_seed_counter = int(metadata.get('selfplay_seed_counter', 0))
                self.worker_version_counts = dict(metadata.get('worker_version_counts', {}))
                self.selfplay_result_counts = dict(metadata.get('selfplay_result_counts', {}))
                self.last_selfplay = metadata.get('last_selfplay')
                self.target_outcome_weight = float(metadata.get(
                    'target_outcome_weight', TRAIN_OUTCOME_WEIGHT))
                if 'eval_blend' in metadata:
                    self.eval_blend = float(metadata['eval_blend'])
                else:
                    # Preserve the legacy engine's effective playing strength
                    # when migrating its game-count ramp to an explicit value.
                    self.eval_blend = min(NN_BLEND_CAP, self.games_trained / 500.0)
                self.eval_blend_evidence = metadata.get('eval_blend_evidence')
                self.last_validation = metadata.get('last_validation')
                self.checkpoint_schema_version = int(
                    ck.get('schema_version', metadata.get('schema_version', 0)))
                self.checkpoint_config = dict(metadata.get('config', {}))
                self._checkpoint_rng_state = ck.get('rng_state')
                self._last_checkpoint_metadata = metadata
                self.last_load_error = None
                if restore_rng:
                    self.restore_training_rng()
                return True
            except Exception as exc:
                self.last_load_error = f'{type(exc).__name__}: {exc}'
        return False


class TDTrainer:
    """Thin wrapper kept for compatibility — delegates to ChessNet."""
    def __init__(self, net): self.net = net
    def reset(self):          self.net.td_reset()
    def step(self, b, c, reward=None): self.net.td_step(b, c, reward)
    def finish(self, b, outcome):      self.net.td_finish(b, outcome)


class ReplayBuffer:
    """
    Experience replay buffer — stores (encoding, outcome) pairs.

    Backed by a ring buffer: once it reaches maxlen, a new position overwrites
    the oldest slot in place (O(1)) instead of pop(0) on a list, which shifts
    every element down by one (O(n)) on every single push.  `pos` is the write
    pointer — the index of the current oldest entry.
    """
    def __init__(self, maxlen=100000):
        self.buf    = []        # grows to maxlen, then fixed-size + overwritten
        self.maxlen = maxlen
        self.pos    = 0         # ring write pointer (index of the oldest entry)
        self.schema_version = 0
        self.metadata = {}
        self.last_load_error = None

    def push(self, enc, outcome, **metadata):
        if metadata:
            item = {'encoding': enc, 'target': float(outcome), **metadata}
        else:
            item = (enc, float(outcome))
        self.push_sample(item)

    def push_sample(self, item):
        """Insert either a metadata-rich sample or a legacy (encoding, target)."""
        if isinstance(item, dict):
            if 'encoding' not in item:
                raise ValueError('training sample is missing encoding')
            item = dict(item)
        if len(self.buf) < self.maxlen:
            self.buf.append(item)                 # still filling — O(1)
        else:
            self.buf[self.pos] = item             # overwrite oldest — O(1)
            self.pos = (self.pos + 1) % self.maxlen

    def split(self, validation_fraction=VALIDATION_FRACTION,
              split_seed=VALIDATION_SPLIT_SEED):
        """Return leakage-safe train/validation samples grouped by game ID."""
        train = []
        validation = []
        excluded = []
        for item in self.buf:
            if isinstance(item, dict) and not item.get('trainable', True):
                excluded.append(item)
                continue
            target = training_sample_target(item, TRAIN_OUTCOME_WEIGHT)
            if target is None:
                excluded.append(item)
                continue
            game_id = item.get('game_id') if isinstance(item, dict) else None
            destination = validation if validation_game_split(
                game_id, validation_fraction, split_seed) == 'validation' else train
            destination.append(item)
        return train, validation, excluded

    def sample(self, n=1024, partition=None, validation_fraction=VALIDATION_FRACTION,
               split_seed=VALIDATION_SPLIT_SEED):
        pool = self.buf
        if partition is not None:
            train, validation, _ = self.split(validation_fraction, split_seed)
            if partition == 'train':
                pool = train
            elif partition == 'validation':
                pool = validation
            else:
                raise ValueError("partition must be 'train', 'validation', or None")
        if not pool:
            return []
        idx = np.random.choice(len(pool), min(n, len(pool)), replace=False)
        return [pool[i] for i in idx]

    def save(self, path=None, metadata=None):
        destination = os.fspath(path or REPLAY_FILE)
        # Persist oldest→newest so load() can treat index 0 as the oldest.
        items = self.buf if self.pos == 0 else self.buf[self.pos:] + self.buf[:self.pos]
        payload = {
            'schema_version': REPLAY_SCHEMA_VERSION,
            'saved_at_utc': datetime.now(timezone.utc).isoformat(),
            'maxlen': self.maxlen,
            'items': items,
            'metadata': dict(metadata or {}),
        }
        _atomic_pickle_dump(payload, destination)
        self.schema_version = REPLAY_SCHEMA_VERSION
        self.metadata = payload['metadata']
        return {'schema_version': REPLAY_SCHEMA_VERSION, 'items': len(items)}

    def load(self, path=None):
        source = os.fspath(path or REPLAY_FILE)
        if os.path.exists(source):
            try:
                with open(source, 'rb') as f:
                    payload = pickle.load(f)
                self.buf = payload.get('items', []) if isinstance(payload, dict) else payload
                self.schema_version = int(payload.get('schema_version', 0)) \
                    if isinstance(payload, dict) else 0
                self.metadata = dict(payload.get('metadata', {})) \
                    if isinstance(payload, dict) else {}
                # Enforce the cap: a buffer saved under a larger maxlen is
                # trimmed to the most recent maxlen positions (drops oldest).
                if len(self.buf) > self.maxlen:
                    self.buf = self.buf[-self.maxlen:]
                # File is stored oldest→newest, so the oldest slot is index 0.
                self.pos = 0
                self.last_load_error = None
                return True
            except Exception as exc:
                self.last_load_error = f'{type(exc).__name__}: {exc}'
        return False


def regression_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(predictions) != len(targets):
        raise ValueError('prediction and target counts differ')
    if not len(targets):
        return {'positions': 0, 'mse': None, 'mae': None,
                'bias': None, 'correlation': None}
    errors = predictions - targets
    correlation = None
    if len(targets) >= 2 and np.std(predictions) > 0 and np.std(targets) > 0:
        correlation = float(np.corrcoef(predictions, targets)[0, 1])
    return {
        'positions': len(targets),
        'mse': float(np.mean(errors * errors)),
        'mae': float(np.mean(np.abs(errors))),
        'bias': float(np.mean(errors)),
        'correlation': correlation,
    }


def validation_report(net, replay, outcome_weight=None, blend_grid=None,
                      max_samples=VALIDATION_MAX_SAMPLES,
                      validation_fraction=VALIDATION_FRACTION,
                      split_seed=VALIDATION_SPLIT_SEED):
    """Measure held-out value quality using the evaluation used during play.

    Schema-v2 samples retain the pre-blend classical score and post-blend
    endgame term, so every candidate blend follows ``evaluate()`` exactly.
    Older samples only retained a transformed final classical value; those are
    reported explicitly as approximations and are used only when no exact
    validation samples are available.
    """
    weight = (net.target_outcome_weight if outcome_weight is None
              else float(outcome_weight))
    train, validation, excluded = replay.split(validation_fraction, split_seed)
    selected = list(validation)
    if max_samples is not None and len(selected) > max_samples:
        rng = random.Random(split_seed)
        indices = sorted(rng.sample(range(len(selected)), max_samples))
        selected = [selected[index] for index in indices]

    targets = [training_sample_target(sample, weight) for sample in selected]
    neural = net.predict_training_samples(selected) if selected else np.zeros(0)
    neural_metrics = regression_metrics(neural, targets)

    if blend_grid is None:
        blend_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    blends = sorted({round(float(value), 6)
                     for value in (*blend_grid, float(net.eval_blend))
                     if 0.0 <= float(value) <= 1.0})
    blend_rows = []
    blend_samples = []
    for index, sample in enumerate(selected):
        if not isinstance(sample, dict) or sample.get('classical_target') is None:
            continue
        # Very early metadata-rich samples did not record perspective. They
        # were encoded from White's perspective by the old import path.
        color = sample.get('color', 'w')
        if color not in ('w', 'b'):
            continue
        exact = (sample.get('evaluation_contract') == 'runtime_cp_v1'
                 and sample.get('runtime_classical_cp') is not None)
        if exact:
            classical_cp = int(sample['runtime_classical_cp'])
            post_blend_cp = int(sample.get('runtime_post_blend_cp') or 0)
            forced_cp = sample.get('runtime_forced_cp')
        else:
            # Legacy data stored tanh(final classical score / scale). Inverting
            # recovers that score to rounding precision, but cannot separate
            # the post-blend endgame term, so non-zero blends are approximate.
            bounded = float(np.clip(sample['classical_target'],
                                    -1.0 + 1e-12, 1.0 - 1e-12))
            side_cp = int(round(np.arctanh(bounded) * TRAIN_TARGET_SCORE_SCALE))
            classical_cp = side_cp if color == 'w' else -side_cp
            post_blend_cp = 0
            forced_cp = None
        neural_side_cp = neural_value_to_cp(neural[index])
        neural_white_cp = neural_side_cp if color == 'w' else -neural_side_cp
        blend_samples.append({
            'target': targets[index],
            'color': color,
            'classical_cp': classical_cp,
            'neural_cp': neural_white_cp,
            'post_blend_cp': post_blend_cp,
            'forced_cp': forced_cp,
            'exact': exact,
        })

    exact_count = sum(item['exact'] for item in blend_samples)
    approximate_count = len(blend_samples) - exact_count
    for blend in blends:
        exact_predictions, exact_targets = [], []
        approximate_predictions, approximate_targets = [], []
        for item in blend_samples:
            white_cp = runtime_evaluation_score(
                item['classical_cp'], item['neural_cp'], blend,
                item['post_blend_cp'], item['forced_cp'])
            side_cp = white_cp if item['color'] == 'w' else -white_cp
            prediction = score_to_training_value(side_cp)
            if item['exact']:
                exact_predictions.append(prediction)
                exact_targets.append(item['target'])
            else:
                approximate_predictions.append(prediction)
                approximate_targets.append(item['target'])
        exact_metrics = regression_metrics(exact_predictions, exact_targets)
        approximate_metrics = regression_metrics(
            approximate_predictions, approximate_targets)
        primary = exact_metrics if exact_count else approximate_metrics
        row = {
            'blend': blend,
            **primary,
            'scope': ('exact_runtime' if exact_count else 'legacy_approximation'),
            'exact_runtime': exact_metrics,
            'legacy_approximation': approximate_metrics,
        }
        blend_rows.append(row)
    measurable_rows = [row for row in blend_rows if row['mse'] is not None]
    best_blend = min(measurable_rows, key=lambda row: row['mse']) \
        if measurable_rows else None
    current_blend_metrics = next(
        (row for row in blend_rows
         if abs(row['blend'] - float(net.eval_blend)) < 1e-6), None)

    def game_count(samples):
        return len({sample.get('game_id') for sample in samples
                    if isinstance(sample, dict) and sample.get('game_id') is not None})

    return {
        'split_seed': int(split_seed),
        'validation_fraction': float(validation_fraction),
        'outcome_weight': weight,
        'train_positions': len(train),
        'validation_positions': len(validation),
        'evaluated_validation_positions': len(selected),
        'excluded_positions': len(excluded),
        'train_games': game_count(train),
        'validation_games': game_count(validation),
        'legacy_train_positions': sum(not isinstance(sample, dict) for sample in train),
        'neural': neural_metrics,
        'evaluation_contract': 'runtime_cp_v1',
        'blend_evaluable_positions': len(blend_samples),
        'exact_runtime_positions': exact_count,
        'legacy_approximate_positions': approximate_count,
        'blend_candidates': blend_rows,
        'best_blend': best_blend,
        'current_blend': float(net.eval_blend),
        'current_blend_metrics': current_blend_metrics,
    }


def _batch_train(net, replay, **kwargs):
    """Train only on the training-game partition and report held-out quality."""
    batch_size = 1024 if net._use_torch else 256
    samples = replay.sample(batch_size, partition='train')
    if len(samples) < 256:
        return None
    net.batch_train(samples)
    net.last_validation = validation_report(net, replay, max_samples=1024)
    return net.last_validation


# ── Lazy-loaded singletons ────────────────────────────────────────────────────
_CHESS_NET  = None
_REPLAY_BUF = None

def _get_net():
    global _CHESS_NET
    if _CHESS_NET is None:
        _CHESS_NET = ChessNet()
        _CHESS_NET.load()
    return _CHESS_NET

def _get_replay():
    global _REPLAY_BUF
    if _REPLAY_BUF is None:
        _REPLAY_BUF = ReplayBuffer()
        _REPLAY_BUF.load()
    return _REPLAY_BUF

def nn_games_trained():
    return _get_net().games_trained

# ── Static evaluation ─────────────────────────────────────────────────────────
def is_endgame(board):
    queens = minor = 0
    for r in range(8):
        for c in range(8):
            p = board.get(r, c)
            if p:
                if p.kind == 'Q': queens += 1
                elif p.kind in ('N','B','R'): minor += 1
    return queens == 0 or (queens <= 2 and minor <= 2)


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


# ── Syzygy endgame tablebases (optional, via python-chess) ────────────────────
# Perfect play for any position with ≤ TB_MAX_PIECES pieces.  Fully optional:
# if python-chess OR the tablebase files are absent, every function here becomes
# a no-op and the engine plays exactly as before.
SYZYGY_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'syzygy')
TB_MAX_PIECES = 5
TB_WIN        = 90000        # decisive: above the 50000 pruning cutoff, below mate (99000)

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
    here = os.path.dirname(os.path.abspath(__file__))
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


def king_safety(board, color, endgame, opp_atk_map):
    """Penalty for exposed king; bonus for pawn shield."""
    if endgame:
        return 0
    kr, kc = board.find_king(color)
    if kr is None:
        return 0
    score    = 0
    opp      = 'b' if color == 'w' else 'w'
    direction = -1 if color == 'w' else 1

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
            own_pawn = any(
                (pp := board.get(rr, nc)) and pp.kind == 'P' and pp.color == color
                for rr in range(8))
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
    if 2 <= kc <= 5 and 2 <= kr <= 5:
        score -= 50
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


CLASSICAL_EVAL_CACHE_SIZE = 1 << 17
_CLASSICAL_EVAL_CACHE = {}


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
    for r in range(8):
        row = g[r]
        for c in range(8):
            p = row[c]
            if p:
                k = p.kind
                if k == 'Q': queens += 1
                elif k in ('N','B','R'): minor += 1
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
    score += king_safety(board, 'w', endgame, b_atk)
    score -= king_safety(board, 'b', endgame, w_atk)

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
    entry = _CLASSICAL_EVAL_CACHE.get(slot)
    if entry is not None and entry[0] == piece_key:
        classical_cp, post_blend_cp, forced_cp = entry[1:]
    else:
        _score, details = _evaluate_uncached(
            board, color, nn_weight_override=0.0, return_details=True)
        classical_cp = details['classical_cp']
        post_blend_cp = details['post_blend_cp']
        forced_cp = details['forced_cp']
        _CLASSICAL_EVAL_CACHE[slot] = (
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


# ── Static Exchange Evaluation (SEE) ─────────────────────────────────────────
def _least_attacker(board, tr, tc, color):
    """Least valuable legal recapturer; pinned pieces and unsafe kings cannot take."""
    best = None
    for r in range(8):
        for c in range(8):
            p = board.get(r, c)
            if p and p.color == color:
                for mr, mc, _ in raw_moves(board, r, c):
                    if (mr, mc) == (tr, tc):
                        v = PIECE_VALUE[p.kind]
                        if best is None or v < best[2]:
                            captured = board.grid[tr][tc]
                            board.grid[r][c] = None
                            board.grid[tr][tc] = p
                            try:
                                legal = not is_in_check(board, color)
                            finally:
                                board.grid[r][c] = p
                                board.grid[tr][tc] = captured
                            if legal:
                                best = (r, c, v)
    return best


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

    class _B:
        """Thin wrapper so raw_moves/find_king work on the grid."""
        def __init__(self, g): self.grid = g; self.en_passant = None
        def get(self, r, c): return self.grid[r][c]
        def set(self, r, c, p): self.grid[r][c] = p
        find_king = Board.find_king

    b = _B(grid)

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

# ── Move ordering ─────────────────────────────────────────────────────────────
# Killer move table: killers[ply] = [move1, move2]
_KILLERS  = [[None, None] for _ in range(64)]
# History heuristic table: history[color][from_r][from_c][to_r][to_c]
_HISTORY  = {'w': [[[[0]*8 for _ in range(8)] for _ in range(8)] for _ in range(8)],
             'b': [[[[0]*8 for _ in range(8)] for _ in range(8)] for _ in range(8)]}
HISTORY_MAX = 8_000


def update_history(color, move, bonus):
    """Update a quiet-move history score with bounded positive/negative credit."""
    r0, c0, r1, c1, _flag, _promotion = move_parts(move)
    current = _HISTORY[color][r0][c0][r1][c1]
    _HISTORY[color][r0][c0][r1][c1] = max(
        -HISTORY_MAX, min(HISTORY_MAX, current + bonus))

def update_killer(ply, move):
    if ply >= len(_KILLERS):
        return
    if _KILLERS[ply][0] != move:
        _KILLERS[ply][1] = _KILLERS[ply][0]
        _KILLERS[ply][0] = move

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
            score += 10_000 + see_val         # losing capture — still above quiet but ordered by loss size

    # promotions
    if attacker.kind == 'P' and (r1 == 0 or r1 == 7):
        score += 80_000 + PIECE_VALUE[promotion or 'Q']

    # castling
    if flag in ('castle_k', 'castle_q'):
        score += 5_000

    # killer moves (quiet moves that caused beta cutoffs)
    if ply < 64:
        if move == _KILLERS[ply][0]: score += 9_000
        elif move == _KILLERS[ply][1]: score += 8_000

    # history heuristic for quiet moves
    if not victim and flag not in ('ep',):
        score += _HISTORY[color][r0][c0][r1][c1]

    # centre
    if (r1, c1) in ((3,3),(3,4),(4,3),(4,4)):
        score += 50

    return score


def order_moves(board, moves, ply=0, tt_move=None, color='w', see_cache=None):
    return sorted(moves,
                  key=lambda m: move_score(
                      board, m, ply, tt_move, color, see_cache),
                  reverse=True)

# ── Quiescence search ─────────────────────────────────────────────────────────
def quiescence(board, alpha, beta, color, depth=0, deadline=float('inf'), ply=0):
    stats = getattr(_SEARCH_LOCAL, 'stats', None)
    if stats is not None:
        stats['qnodes'] += 1
        cancel_event = stats.get('cancel_event')
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelled()
    if time.time() > deadline:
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
        candidates = legal_tactical_moves(board, color)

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

# ── Negamax with Alpha-Beta + TT + Null move + Check ext + Futility ─────────
NULL_REDUCTION = 2   # R=2 safer than R=3

# PVS searches the first move with the full window and later moves with a
# proof window. LMR remains independently tunable through these thresholds.
USE_PVS = True
PVS_MIN_DEPTH = 4
LMR_MIN_DEPTH = 3
LMR_MOVE_THRESHOLD = 4
LMR_DEEP_DEPTH = 6
LMR_LATE_MOVE_THRESHOLD = 10


def lmr_reduction(depth, move_index):
    if depth < LMR_MIN_DEPTH or move_index < LMR_MOVE_THRESHOLD:
        return 0
    if depth >= LMR_DEEP_DEPTH and move_index >= LMR_LATE_MOVE_THRESHOLD:
        return 2
    return 1

FUTILITY_MARGIN = [0, 150, 300, 500]   # per depth 1/2/3

_SEARCH_LOCAL = threading.local()


class SearchCancelled(Exception):
    """Raised internally when a caller invalidates an in-flight search."""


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
        entry = _TT.get(key % TT_SIZE)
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
    stats = _SEARCH_LOCAL.stats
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
    stats = _SEARCH_LOCAL.stats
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
    _SEARCH_LOCAL.last_info = info
    return (move, info) if return_info else move


def last_search_info():
    """Return a copy of the most recent search telemetry on this thread."""
    info = getattr(_SEARCH_LOCAL, 'last_info', None)
    return dict(info) if info is not None else None

def negamax(board, depth, alpha, beta, color, deadline, ply=0, do_null=True):
    stats = getattr(_SEARCH_LOCAL, 'stats', None)
    if stats is not None:
        stats['main_nodes'] += 1
        cancel_event = stats.get('cancel_event')
        if cancel_event is not None and cancel_event.is_set():
            raise SearchCancelled()
    if time.time() > deadline:
        raise TimeoutError()

    opp        = 'b' if color == 'w' else 'w'
    alpha_orig = alpha

    if depth <= 0 or ply >= MAX_PLY:
        return quiescence(board, alpha, beta, color, deadline=deadline, ply=ply), None

    in_check = is_in_check(board, color)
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

    moves = legal_moves(board, color)
    if not moves:
        return (-MATE_SCORE + ply if in_check else 0), None
    if tt_move not in moves:
        tt_move = None
    if tt_move is None:
        position_hint = tt_hint_probe(position_key)
        if position_hint in moves:           # full legality check at this node
            tt_move = position_hint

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
    moves = order_moves(
        board, moves, ply=ply, tt_move=tt_move, color=color, see_cache=see_cache)
    best_move = None
    best_val  = -float('inf')

    # Static eval for futility pruning (only at low depths)
    static_eval = None
    if depth <= 3 and not in_check:
        raw_eval = evaluate(board, color)
        static_eval = raw_eval if color == 'w' else -raw_eval

    searched_moves = 0
    quiet_searched = []
    for move in moves:
        r0, c0, r1, c1, flag, promotion = move_parts(move)
        is_capture  = board.get(r1, c1) is not None or flag == 'ep'
        is_promo    = board.get(r0, c0).kind == 'P' and (r1 == 0 or r1 == 7)
        is_killer   = ply < 64 and move in (_KILLERS[ply][0], _KILLERS[ply][1])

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
            reduction = 0
            if (not is_capture and not is_promo
                    and not in_check and not gives_check and not is_killer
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

    # TT store
    if best_move:
        flag_str = ('upper' if best_val <= alpha_orig else
                    'lower' if best_val >= beta else 'exact')
        tt_store(zh, depth, flag_str, best_val, best_move, ply)
        tt_hint_store(position_key, depth, best_move)

    return best_val, best_move

# ── Iterative deepening ───────────────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════════════════
# ── Opening Book ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
# Maps position hash → list of (move_uci, weight) pairs
# Weight = relative frequency; higher = play more often
# Covers main lines of ~25 openings to ~8 moves deep

OPENING_BOOK_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'chess_opening_book.pkl')

# Hand-curated lines covering common openings (move sequences in UCI)
# Format: list of complete games or partial sequences from white POV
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


# ══════════════════════════════════════════════════════════════════════════════
# ── PGN Importer: learn from master games ─────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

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


def import_pgn(path, max_games=None, add_to_book=True, add_to_replay=True):
    """
    Load games from a PGN file and feed them into the system:
      - Positions go into the NN replay buffer (so it learns from masters)
      - Opening positions (first 12 moves) extend the opening book
    """
    if not _TORCH_OK:
        print("  PyTorch not available — replay training will be slow.")

    net    = _get_net()
    replay = _get_replay()
    book   = get_opening_book() if add_to_book else None

    print(f"\n  Importing PGN: {path}")
    print(f"  This may take a while for large files...\n")

    games_done = positions_added = book_added = 0
    start      = time.time()

    for moves, outcome in parse_pgn_file(path, max_games):
        try:
            games_done += 1
            game_signature = f"{outcome}|{' '.join(move_uci(item[2]) for item in moves)}"
            game_id = 'pgn:' + hashlib.sha256(
                game_signature.encode('utf-8')).hexdigest()[:24]
            game_result = ('white_win' if outcome > 0 else
                           'black_win' if outcome < 0 else 'draw')
            for ply, (snap, color, mv) in enumerate(moves):
                if add_to_replay:
                    enc = encode_board(snap, color)
                    signed = outcome if color == 'w' else -outcome
                    classical_cp, eval_details = evaluate(
                        snap, color, nn_weight_override=0.0, return_details=True)
                    classical_stm = classical_cp if color == 'w' else -classical_cp
                    replay.push(
                        enc, signed, game_id=game_id, source='pgn', ply=ply,
                        sample_schema_version=TRAINING_SAMPLE_SCHEMA_VERSION,
                        color=color, game_status=game_result, trainable=True,
                        outcome_target=float(signed), search_target=None,
                        classical_target=score_to_training_value(classical_stm),
                        evaluation_contract=eval_details['contract'],
                        runtime_classical_cp=eval_details['classical_cp'],
                        runtime_post_blend_cp=eval_details['post_blend_cp'],
                        runtime_forced_cp=eval_details['forced_cp'],
                        target_outcome_weight=1.0)
                    positions_added += 1
                # First 12 ply go in opening book
                if add_to_book and ply < 24:
                    key = _piece_hash(snap, color)
                    mv_key = tuple(mv)
                    entries = book.setdefault(key, [])
                    # Increment weight if move already present
                    for i, (m, w) in enumerate(entries):
                        if m == mv_key:
                            entries[i] = (m, w + 1)
                            break
                    else:
                        entries.append((mv_key, 1))
                        book_added += 1
        except Exception:
            # Skip any game that causes processing errors — don't spam output
            continue

        if games_done % 50 == 0:
            elapsed = time.time() - start
            rate    = games_done / max(elapsed, 0.001)
            print(f"  {games_done:>5} games  |  "
                  f"{positions_added:>6} positions  |  "
                  f"{book_added:>5} new book moves  |  "
                  f"{rate:.1f} games/sec", flush=True)

        # Train periodically so a large import teaches the net throughout the
        # import — not just on the final 100k positions left in the buffer.
        if games_done % 500 == 0:
            for _ in range(2):
                _batch_train(net, replay)

    # Save everything
    save_training_state(net, replay, reason='pgn_import_positions')
    if add_to_book:
        try:
            with open(OPENING_BOOK_FILE, 'wb') as f:
                pickle.dump(book, f)
        except Exception:
            pass

    # Train NN on the new positions
    print(f"\n  Imported {games_done} games. Training NN on replay buffer...")
    for _ in range(20):
        _batch_train(net, replay)
    save_training_state(net, replay, reason='pgn_import_complete')

    print(f"  Done!")
    print(f"  Games imported   : {games_done}")
    print(f"  Positions added  : {positions_added}")
    print(f"  Book entries new : {book_added}")
    print(f"  Total replay     : {len(replay.buf)}")


def best_move_id(board, color, time_limit=TIME_LIMIT, max_depth=None,
                 return_info=False, cancel_event=None, progress_callback=None):
    """Iterative deepening with aspiration windows + opening book.

    max_depth: stop after completing that depth (training uses TRAIN_DEPTH
    for consistent per-move quality); None = keep deepening until time runs
    out (interactive play). time_limit still applies either way. Set
    return_info=True to receive ``(move, telemetry)`` for controlled matches.
    A threading.Event may cancel obsolete GUI searches. progress_callback is
    called with telemetry after each fully completed iterative-deepening depth.
    """
    previous_stats = getattr(_SEARCH_LOCAL, 'stats', None)
    _SEARCH_LOCAL.stats = {
        'started': time.perf_counter(),
        'main_nodes': 0,
        'qnodes': 0,
        'pvs_null_window_searches': 0,
        'pvs_researches': 0,
        'lmr_researches': 0,
        'requested_time_seconds': time_limit,
        'requested_max_depth': max_depth,
        'cancel_event': cancel_event,
    }
    try:
        if cancel_event is not None and cancel_event.is_set():
            return _finish_search(
                None, return_info, 'cancelled', cancelled=True)
        # Terminal and draw state takes precedence over book/tablebase moves. A
        # None result on a claimable draw means the engine elects to claim it.
        moves = legal_moves(board, color)
        if not moves or draw_status(board, color, moves):
            return _finish_search(None, return_info, 'terminal')

        # Opening book lookup first (instant — no search needed)
        if board.full_moves <= 15:
            book_move = opening_book_move(board, color)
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

        # Syzygy tablebase: in-range endgames are solved perfectly — play the
        # tablebase-optimal move immediately, no search needed.
        tb_move = tb_best_move(board, color)
        if tb_move is not None:
            return _finish_search(
                tb_move, return_info, 'tablebase', score=tb_probe_wdl(board, color))

        tt_hint_new_generation()

        # Clear killer table each new search
        for i in range(64):
            _KILLERS[i] = [None, None]

        deadline = time.time() + time_limit
        prev_val = 0
        last_score = None
        completed_depth = 0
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

            except SearchCancelled:
                cancelled = True
                break
            except TimeoutError:
                timed_out = True
                break                         # keep best from last *completed* depth

        pv = principal_variation(board, color, completed_depth)
        return _finish_search(best, return_info, 'search', completed_depth,
                              last_score, timed_out, cancelled, pv)
    finally:
        _SEARCH_LOCAL.stats = previous_stats

# ── Parse user input ──────────────────────────────────────────────────────────
def parse_move(text):
    text = text.strip().lower()
    if len(text) == 4:
        return text[:2], text[2:4], 'Q'
    if len(text) == 5 and text[4] in 'qrbn':
        return text[:2], text[2:4], text[4].upper()
    return None

# ── Explaining illegal moves ──────────────────────────────────────────────────
_PIECE_NAMES = {'P': 'pawn', 'N': 'knight', 'B': 'bishop',
                'R': 'rook', 'Q': 'queen', 'K': 'king'}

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

# ── Replay viewer ────────────────────────────────────────────────────────────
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


# ── Main game loop ────────────────────────────────────────────────────────────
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


# ══════════════════════════════════════════════════════════════════════════════
# ── Self-play training loop ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def refresh_worker_model(net, published_version, checkpoint_path=None):
    """Reload an atomically published checkpoint at a game boundary."""
    expected = int(published_version.value)
    if net.model_version == expected:
        return False
    if not net.load(checkpoint_path, restore_rng=False):
        raise RuntimeError(f'worker checkpoint reload failed: {net.last_load_error}')
    if net.model_version != expected:
        raise RuntimeError(
            f'worker loaded model version {net.model_version}, expected {expected}')
    return True


def publish_model_version(net, published_version):
    """Publish only after save() has atomically replaced the checkpoint."""
    with published_version.get_lock():
        published_version.value = int(net.model_version)


def save_training_state(net, replay, seed_counter=None, **extra_metadata):
    """Atomically persist each training artifact with a shared state identifier."""
    if seed_counter is not None:
        net.selfplay_seed_counter = int(seed_counter.value)
    state_id = uuid.uuid4().hex
    common = {
        'state_id': state_id,
        'run_id': net.training_run_id,
        'model_version': int(net.model_version),
        'training_steps': int(net.training_steps),
        'games_trained': int(net.games_trained),
        'selfplay_seed_counter': int(net.selfplay_seed_counter),
        'replay_positions': len(replay.buf),
    }
    common.update(extra_metadata)
    checkpoint = net.save(extra_metadata=common)
    replay_summary = replay.save(metadata=common)
    return checkpoint, replay_summary


def next_selfplay_seed(seed_counter, base_seed):
    """Claim a unique, reproducible game seed from a shared counter."""
    with seed_counter.get_lock():
        index = int(seed_counter.value)
        seed_counter.value = index + 1
    seed = _mix64(int(base_seed) ^ ((index + 1) * 0x9e3779b97f4a7c15))
    return index, seed


def load_selfplay_openings(path=None):
    """Load named UCI opening lines used for reproducible self-play starts."""
    source = os.fspath(path or SELFPLAY_OPENING_FILE)
    openings = []
    try:
        with open(source, encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                name, separator, moves = line.partition('|')
                if not separator or not moves.strip():
                    continue
                openings.append((name.strip(), tuple(moves.split())))
    except OSError:
        return []
    return openings


def select_selfplay_opening(game_seed, openings=None,
                            max_plies=SELFPLAY_OPENING_MAX_PLIES,
                            include_start=SELFPLAY_INCLUDE_START_POSITION):
    """Choose an opening locally so worker scheduling cannot change the result."""
    choices = list(load_selfplay_openings() if openings is None else openings)
    if include_start:
        choices.insert(0, ('Start position', ()))
    if not choices:
        return 'Start position', ()
    rng = random.Random(_mix64(int(game_seed) ^ 0xa0761d6478bd642f))
    name, moves = choices[rng.randrange(len(choices))]
    limit = max(0, int(max_plies))
    return name, tuple(moves[:limit])


def is_quiet_training_position(board, color, moves=None):
    """True when the position is outside check and has no capture/promotion."""
    if is_in_check(board, color):
        return False
    moves = legal_moves(board, color) if moves is None else moves
    for move in moves:
        r0, c0, r1, c1, flag, _promotion = move_parts(move)
        piece = board.get(r0, c0)
        if (board.get(r1, c1) is not None or flag == 'ep'
                or (piece.kind == 'P' and r1 in (0, 7))):
            return False
    return True


def selfplay_search_target(search_info, classical_target):
    """Keep exact tablebase labels instead of silently replacing them."""
    target = score_to_training_value(search_info.get('score'))
    if target is None:
        return classical_target, 'classical_fallback'
    source = 'tablebase' if search_info.get('source') == 'tablebase' else 'search'
    return target, source


def finalize_selfplay_samples(samples, outcome, game_result,
                              outcome_weight=TRAIN_OUTCOME_WEIGHT):
    """Attach a game's result without turning unfinished games into draws."""
    completed = game_result in ('white_win', 'black_win', 'draw')
    finalized = []
    for raw in samples:
        sample = dict(raw)
        color = sample['color']
        outcome_target = None
        if completed and outcome is not None:
            outcome_target = float(outcome if color == 'w' else -outcome)
        sample['game_status'] = game_result
        sample['outcome_target'] = outcome_target
        sample['target_outcome_weight'] = float(outcome_weight)
        sample['target'] = combine_training_target(
            outcome_target, sample.get('search_target'), outcome_weight)
        sample['trainable'] = (game_result != 'aborted' and sample['target'] is not None)
        finalized.append(sample)
    return finalized


# ── Self-play worker (runs in a child process) ───────────────────────────────
def _selfplay_worker(worker_id, result_queue, stop_event, pause_event=None,
                     teacher_gate=None, published_model_version=None,
                     seed_counter=None, selfplay_seed=DEFAULT_SELFPLAY_SEED):
    """Pure self-play training worker. Teacher guidance is fully disabled."""
    if _TORCH_OK:
        torch.set_num_threads(1)

    opp_map   = {'w': 'b', 'b': 'w'}
    MAX_MOVES = 200

    while not stop_event.is_set():
        if pause_event is not None and pause_event.is_set():
            time.sleep(1.0)
            continue

        worker_net = _get_net()
        refreshed = (refresh_worker_model(worker_net, published_model_version)
                     if published_model_version is not None else False)
        if seed_counter is not None:
            seed_index, game_seed = next_selfplay_seed(seed_counter, selfplay_seed)
        else:
            seed_index = 0
            game_seed = _mix64(selfplay_seed ^ (worker_id + 1))
        random.seed(game_seed)
        np.random.seed(game_seed & 0x7fffffff)
        used_model_version = worker_net.model_version
        game_id = f'{worker_net.training_run_id}:{seed_index}'

        board    = Board()
        turn     = 'w'
        opening_name, opening_moves = select_selfplay_opening(game_seed)
        opening_applied = []
        for uci in opening_moves:
            opening_move = _move_uci_to_internal(board, turn, uci)
            if opening_move is None:
                # A malformed external suite must not poison a game. Return to
                # the normal initial position and record the fallback.
                board = Board()
                turn = 'w'
                opening_name = 'Start position (invalid suite fallback)'
                opening_applied = []
                break
            board = apply_move(board, *move_parts(opening_move))
            turn = opp_map[turn]
            opening_applied.append(uci)
        outcome  = None
        game_result = None
        termination = None
        positions = []
        seen_training_positions = set()

        for game_ply in range(len(opening_applied), MAX_MOVES):
            if stop_event.is_set():
                return
            moves = legal_moves(board, turn)
            if not moves:
                if is_in_check(board, turn):
                    outcome = -1.0 if turn == 'w' else 1.0
                    game_result = 'white_win' if outcome > 0 else 'black_win'
                    termination = 'checkmate'
                else:
                    outcome = 0.0
                    game_result = 'draw'
                    termination = 'stalemate'
                break

            draw = draw_status(board, turn, moves)
            if draw:
                outcome = 0.0
                game_result = 'draw'
                termination = draw[1]
                break

            move, search_info = best_move_id(
                board, turn, time_limit=8.0, max_depth=TRAIN_DEPTH, return_info=True)
            if not move:
                game_result = 'aborted'
                termination = 'search_returned_no_move'
                break

            quiet = is_quiet_training_position(board, turn, moves)
            position_key = zobrist_hash(board, turn)
            duplicate = position_key in seen_training_positions
            should_record = not (SELFPLAY_DEDUPLICATE_POSITIONS and duplicate)
            should_record = should_record and (quiet or not SELFPLAY_QUIET_ONLY)
            if should_record:
                seen_training_positions.add(position_key)
                classical_cp, eval_details = evaluate(
                    board, turn, nn_weight_override=0.0, return_details=True)
                classical_stm = classical_cp if turn == 'w' else -classical_cp
                classical_target = score_to_training_value(classical_stm)
                search_target, target_source = selfplay_search_target(
                    search_info, classical_target)
                positions.append({
                    'sample_schema_version': TRAINING_SAMPLE_SCHEMA_VERSION,
                    'encoding': encode_board(board, turn),
                    'game_id': game_id,
                    'source': 'selfplay',
                    'ply': game_ply,
                    'color': turn,
                    'model_version': int(used_model_version),
                    'search_target': search_target,
                    'search_score_cp': search_info.get('score'),
                    'search_depth': int(search_info.get('completed_depth') or 0),
                    'search_source': search_info.get('source'),
                    'target_source': target_source,
                    'classical_target': classical_target,
                    'evaluation_contract': eval_details['contract'],
                    'runtime_classical_cp': eval_details['classical_cp'],
                    'runtime_post_blend_cp': eval_details['post_blend_cp'],
                    'runtime_forced_cp': eval_details['forced_cp'],
                    'quiet': quiet,
                    'opening': opening_name,
                })

            board = apply_move(board, *move_parts(move))
            if not board:
                game_result = 'aborted'
                termination = 'move_application_failed'
                break
            turn = opp_map[turn]

        if game_result is None:
            game_result = 'truncated'
            termination = 'maximum_plies'
        positions = finalize_selfplay_samples(
            positions, outcome, game_result, worker_net.target_outcome_weight)

        result = {
            'schema_version': 2,
            'outcome': outcome,
            'result': game_result,
            'termination': termination,
            'positions': positions,
            'worker_id': worker_id,
            'model_version': used_model_version,
            'seed_index': seed_index,
            'seed': game_seed,
            'refreshed': refreshed,
            'game_id': game_id,
            'opening': opening_name,
            'opening_moves': list(opening_applied),
        }
        while not stop_event.is_set():
            try:
                result_queue.put(result, timeout=1.0)
                break
            except queue.Full:
                continue


def normalize_selfplay_result(result):
    """Accept Phase-4 dictionaries and legacy Phase-3 worker tuples."""
    if isinstance(result, dict):
        required = {'outcome', 'positions', 'worker_id', 'model_version',
                    'seed_index', 'seed', 'refreshed', 'result'}
        missing = required - result.keys()
        if missing:
            raise ValueError(f'self-play result missing fields: {sorted(missing)}')
        return dict(result)
    (outcome, positions, worker_id, model_version,
     seed_index, seed, refreshed) = result
    game_result = ('white_win' if outcome > 0 else
                   'black_win' if outcome < 0 else 'draw')
    return {
        'schema_version': 1,
        'outcome': outcome,
        'result': game_result,
        'termination': 'legacy_worker_result',
        'positions': positions,
        'worker_id': worker_id,
        'model_version': model_version,
        'seed_index': seed_index,
        'seed': seed,
        'refreshed': refreshed,
        'game_id': None,
    }


def train_forever():
    """
    Parallel self-play training.
    NUM_WORKERS child processes generate games in parallel.
    Main process collects results, trains the network, saves weights.
    Press Ctrl+C to stop. Games are journaled individually and the full state
    is saved after each training batch, at cooldowns, and on every exit path.
    """
    net    = _get_net()
    replay = _get_replay()
    rng_restored = net.restore_training_rng()
    checkpoint_state_id = ((net._last_checkpoint_metadata or {}).get('extra') or {}).get(
        'state_id')
    replay_state_id = replay.metadata.get('state_id')

    ctx = mp.get_context('spawn')
    teacher_gate = ctx.Value('b', False)

    # Decide worker count
    if NUM_WORKERS == 0:
        workers = max(1, mp.cpu_count() - 1)   # leave 1 core for main+save
    else:
        workers = max(1, NUM_WORKERS)

    BATCH_EVERY  = 5
    REPORT_EVERY = 1   # report after every game by default

    print("\n" + "═" * 56)
    print("  ♟  Chess Self-Play Trainer  ♟")
    print("═" * 56)
    if _TORCH_OK:
        dev_name = torch.cuda.get_device_name(0) if _DEVICE.type == 'cuda' else str(_DEVICE).upper()
        print(f"  Device   : {dev_name}")
    else:
        print( "  Device   : CPU (numpy fallback — install PyTorch for GPU)")
    wf = WEIGHTS_FILE.replace('.npz', '.pt') if _TORCH_OK else WEIGHTS_FILE
    print(f"  Weights  : {wf}")
    print(f"  Games    : {net.games_trained} trained so far")
    print(f"  Replay   : {len(replay.buf)} positions stored")
    print(f"  Resume   : model v{net.model_version}, step {net.training_steps}, "
          f"seed #{net.selfplay_seed_counter}, RNG {'restored' if rng_restored else 'fresh'}")
    print(f"  Run ID   : {net.training_run_id}")
    if net.checkpoint_schema_version < CHECKPOINT_SCHEMA_VERSION:
        print("  Resume   : legacy checkpoint; scheduler/RNG history starts with this run")
    if (checkpoint_state_id or replay_state_id) and checkpoint_state_id != replay_state_id:
        print("  Warning  : checkpoint and replay are from different saved states")
    print(f"  Depth    : {TRAIN_DEPTH} (per move)")
    print(f"  Workers  : {workers} parallel self-play processes")
    if WORK_MINUTES > 0:
        print(f"  Schedule : work {WORK_MINUTES} min, cooldown {COOLDOWN_MINUTES} min, repeat")
    print("  Press Ctrl+C to stop — every game is journaled; state saves at batches and exit.")
    print("═" * 56 + "\n")

    # Launch worker processes
    result_queue = ctx.Queue(maxsize=workers * 4)
    stop_event   = ctx.Event()
    pause_event  = ctx.Event()   # set during cooldown break
    published_model_version = ctx.Value('Q', net.model_version)
    seed_counter = ctx.Value('Q', net.selfplay_seed_counter)

    procs = []
    game_num = 0
    w_wins   = b_wins = draws = unfinished = 0
    start_t  = time.time()
    work_start = time.time()   # when current work session began

    interrupted = False
    shutdown_reason = 'all_workers_exited'
    try:
        # Publish a schema-v2 checkpoint before workers launch. This also makes
        # brand-new training runs share the main process's exact initialization.
        save_training_state(net, replay, seed_counter, reason='trainer_start')
        publish_model_version(net, published_model_version)
        try:
            append_training_event({
                'event': 'trainer_start',
                'run_id': net.training_run_id,
                'model_version': int(net.model_version),
                'training_steps': int(net.training_steps),
                'games_trained': int(net.games_trained),
                'selfplay_seed_counter': int(net.selfplay_seed_counter),
                'checkpoint_schema_version': CHECKPOINT_SCHEMA_VERSION,
            })
        except OSError as exc:
            print(f"  Warning: could not append training journal: {exc}", flush=True)

        for i in range(workers):
            p = ctx.Process(target=_selfplay_worker,
                            args=(i, result_queue, stop_event, pause_event, teacher_gate,
                                  published_model_version, seed_counter, net.selfplay_seed),
                            daemon=True)
            p.start()
            procs.append(p)

        while True:
            # ── Cooldown check: pause every WORK_MINUTES for COOLDOWN_MINUTES ──
            if WORK_MINUTES > 0 and time.time() - work_start >= WORK_MINUTES * 60:
                pause_event.set()
                cooldown_secs = COOLDOWN_MINUTES * 60
                # Workers finish at most their current game, then wait at the
                # boundary. Keep queued games for processing after cooldown.
                save_training_state(net, replay, seed_counter, reason='cooldown')
                publish_model_version(net, published_model_version)
                print(f"\n  ⏸  Cooldown break — pausing {COOLDOWN_MINUTES} min "
                      f"(CPU rest, weights saved).", flush=True)
                end_break = time.time() + cooldown_secs
                while time.time() < end_break:
                    remain = int(end_break - time.time())
                    mins, secs = remain // 60, remain % 60
                    print(f"  ⏳  Resuming in {mins:02d}:{secs:02d}", end='\r', flush=True)
                    time.sleep(1.0)
                print("\n  ▶  Resuming training…\n", flush=True)
                pause_event.clear()
                work_start = time.time()   # reset clock for next work session

            # Pull a finished game from any worker
            try:
                result = normalize_selfplay_result(result_queue.get(timeout=60.0))
                outcome = result['outcome']
                positions = result['positions']
                wid = result['worker_id']
                used_model_version = result['model_version']
                seed_index = result['seed_index']
                game_seed = result['seed']
                refreshed = result['refreshed']
                game_result = result['result']
                termination = result.get('termination')
            except queue.Empty:
                # No result in 60s — workers may have died
                alive = sum(p.is_alive() for p in procs)
                if alive == 0:
                    print("  All workers died — exiting.")
                    break
                continue

            game_num += 1
            net.games_trained += 1
            net.selfplay_seed_counter = max(
                net.selfplay_seed_counter, int(seed_counter.value))
            event = net.record_selfplay_game(
                wid, used_model_version, seed_index, game_seed,
                outcome, len(positions), game_result, termination)
            event['game_id'] = result.get('game_id')
            try:
                append_training_event(event)
            except OSError as exc:
                print(f"  Warning: could not append training journal: {exc}", flush=True)

            # Push experience to replay buffer
            for sample in positions:
                if isinstance(sample, dict):
                    replay.push_sample(sample)
                else:
                    enc, color = sample
                    signed = outcome if color == 'w' else -outcome
                    replay.push(enc, signed)

            # Train NN on a batch
            if game_num % BATCH_EVERY == 0:
                validation = _batch_train(net, replay)
                save_training_state(net, replay, seed_counter, reason='batch')
                publish_model_version(net, published_model_version)
                if validation and validation['neural']['mse'] is not None:
                    best = validation.get('best_blend')
                    blend_text = (f", best blend {best['blend']:.2f} "
                                  f"(MSE {best['mse']:.5f})" if best else '')
                    print(f"  Validation: {validation['evaluated_validation_positions']} "
                          f"positions, neural MSE {validation['neural']['mse']:.5f}"
                          f"{blend_text}", flush=True)

            # Teacher supervision is intentionally off: the network trains by pure
            # self-play and stores its own improving experience.
            if False:
                pass

            # Tally results
            if game_result == 'white_win':   w_wins += 1
            elif game_result == 'black_win': b_wins += 1
            elif game_result == 'draw':      draws += 1
            else:                            unfinished += 1

            # Report
            if game_num % REPORT_EVERY == 0:
                t      = w_wins + b_wins + draws + unfinished
                rate   = game_num / max(1, time.time() - start_t) * 3600
                teacher_status = 'teacher-off'
                print(f"  Game {net.games_trained:>5}  │  "
                      f"W {w_wins/t*100:4.0f}%  "
                      f"B {b_wins/t*100:4.0f}%  "
                      f"D {draws/t*100:4.0f}%  "
                      f"U {unfinished/t*100:4.0f}%  │  "
                      f"Replay {len(replay.buf):>6}  │  "
                      f"{rate:5.0f} games/hr  │  "
                      f"{teacher_status}  │  worker #{wid} model v{used_model_version}"
                      f"{' refreshed' if refreshed else ''}", flush=True)

    except KeyboardInterrupt:
        interrupted = True
        shutdown_reason = 'keyboard_interrupt'
        print("\n  Stopping workers…", flush=True)
    except Exception:
        shutdown_reason = 'runtime_error'
        raise
    finally:
        pause_event.clear()
        stop_event.set()
        for p in procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        saved = False
        try:
            save_training_state(net, replay, seed_counter,
                                reason=shutdown_reason, interrupted=interrupted)
            saved = True
        except Exception as exc:
            print(f"  ERROR: final training state could not be saved: {exc}", flush=True)
        if saved:
            try:
                append_training_event({
                    'event': 'trainer_stop',
                    'run_id': net.training_run_id,
                    'model_version': int(net.model_version),
                    'training_steps': int(net.training_steps),
                    'games_trained': int(net.games_trained),
                    'selfplay_seed_counter': int(net.selfplay_seed_counter),
                    'reason': shutdown_reason,
                    'interrupted': interrupted,
                })
            except OSError as exc:
                print(f"  Warning: could not append training journal: {exc}", flush=True)
            print(f"  Stopped. Total games: {net.games_trained}")
            print(f"  Weights → {_checkpoint_path()}")
        result_queue.cancel_join_thread()
        result_queue.close()


if __name__ == '__main__':
    mp.freeze_support()   # required on Windows for multiprocessing
    if '--import-pgn' in sys.argv:
        # Usage: python chess.py --import-pgn games.pgn [max_games]
        idx = sys.argv.index('--import-pgn')
        if idx + 1 >= len(sys.argv):
            print("Usage: python chess.py --import-pgn <file.pgn> [max_games]")
            sys.exit(1)
        pgn_path  = sys.argv[idx + 1]
        max_games = int(sys.argv[idx + 2]) if len(sys.argv) > idx + 2 else None
        import_pgn(pgn_path, max_games=max_games)
    elif '--train' in sys.argv:
        train_forever()
    else:
        main()
