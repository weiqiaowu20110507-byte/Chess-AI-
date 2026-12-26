"""Engine constants and project-relative data paths."""

from ._dependencies import (
    os,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TIME_LIMIT  = 16.0  # seconds AI thinks per move in-game  (↑ stronger, ↓ faster)

TRAIN_DEPTH = 6     # search depth during self-play training

NN_BLEND_CAP = 0.6  # max weight the NN gets in evaluate(); rest is classical eval

NUM_WORKERS = 4     # parallel self-play workers during --train

WORK_MINUTES     = 60   # train continuously for this many minutes

COOLDOWN_MINUTES = 5    # then pause for this many minutes (lets CPU cool)

SELFPLAY_OPENING_FILE = os.path.join(
    PROJECT_ROOT, 'match_openings.txt')

SELFPLAY_OPENING_MAX_PLIES = 8

SELFPLAY_INCLUDE_START_POSITION = True

SELFPLAY_DEDUPLICATE_POSITIONS = True

SELFPLAY_QUIET_ONLY = False

UNICODE = {
    ('K', 'w'): '♔', ('Q', 'w'): '♕', ('R', 'w'): '♖',
    ('B', 'w'): '♗', ('N', 'w'): '♘', ('P', 'w'): '♙',
    ('K', 'b'): '♚', ('Q', 'b'): '♛', ('R', 'b'): '♜',
    ('B', 'b'): '♝', ('N', 'b'): '♞', ('P', 'b'): '♟',
}

COLS = 'abcdefgh'

PIECE_VALUE = {'P': 100, 'N': 320, 'B': 330, 'R': 500, 'Q': 900, 'K': 20000}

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

_KNIGHT_OFFSETS = [(-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1)]

_KING_OFFSETS   = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

_DIAG_DIRS      = [(-1,-1),(-1,1),(1,-1),(1,1)]

_CROSS_DIRS     = [(-1,0),(1,0),(0,-1),(0,1)]

PROMOTION_PIECES = ('Q', 'R', 'B', 'N')

TT_SIZE = 1 << 20   # ~1M entries

TT_MOVE_HINT_SIZE = 1 << 18

MATE_SCORE = 99000

MAX_PLY = 96

MATE_THRESHOLD = MATE_SCORE - MAX_PLY

WEIGHTS_FILE = os.path.join(PROJECT_ROOT, 'chess_nnue_weights.npz')

REPLAY_FILE  = os.path.join(PROJECT_ROOT, 'chess_nnue_replay.pkl')

TRAINING_LOG_FILE = os.path.join(PROJECT_ROOT,
                                 'chess_nnue_training.jsonl')

TEACHER_FILE = os.path.join(PROJECT_ROOT,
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

_NN_INPUT  = 776    # 12 planes × 64 squares + 8 features

_PIECE_PLANE = {
    ('K','w'):0,('Q','w'):1,('R','w'):2,('B','w'):3,('N','w'):4,('P','w'):5,
    ('K','b'):6,('Q','b'):7,('R','b'):8,('B','b'):9,('N','b'):10,('P','b'):11,
}

_PVAL_NN = {'P':1,'N':3,'B':3,'R':5,'Q':9,'K':0}

NNUE_N_FEATURES = 64 * 64 * 10          # 40960

_NNUE_ORDER = {'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4}   # kings are the anchor

SYZYGY_PATH   = os.path.join(PROJECT_ROOT, 'syzygy')

TB_MAX_PIECES = 5

TB_WIN        = 90000        # decisive: above the 50000 pruning cutoff, below mate (99000)

CLASSICAL_EVAL_CACHE_SIZE = 1 << 17

HISTORY_MAX = 8_000

NULL_REDUCTION = 2   # R=2 safer than R=3

USE_PVS = True

PVS_MIN_DEPTH = 4

LMR_MIN_DEPTH = 3

LMR_MOVE_THRESHOLD = 4

LMR_DEEP_DEPTH = 6

LMR_LATE_MOVE_THRESHOLD = 10

FUTILITY_MARGIN = [0, 150, 300, 500]   # per depth 1/2/3

OPENING_BOOK_FILE = os.path.join(PROJECT_ROOT,
                                  'chess_opening_book.pkl')

_PIECE_NAMES = {'P': 'pawn', 'N': 'knight', 'B': 'bishop',
                'R': 'rook', 'Q': 'queen', 'K': 'king'}
