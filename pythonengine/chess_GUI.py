"""
chess_GUI.py — Tkinter desktop GUI for the chess engine in chess.py.

Run:  python3 chess_GUI.py

This is a thin presentation layer: all chess rules and the AI live in
chess.py and are imported as `engine`. Click a piece to select it, then click
a highlighted square to move. The computer's search runs on a background
thread so the window never freezes while it thinks.
"""

import queue
import random
import threading
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox

import chess as engine

# ── Look & feel ───────────────────────────────────────────────────────────────
SQUARE   = 72                      # pixels per square
BOARD_PX = SQUARE * 8

LIGHT      = "#ebecd0"             # light squares (chess.com cream)
DARK       = "#739552"             # dark squares  (chess.com green)
SEL_L      = "#f6eb72"             # selected square (on light / dark)
SEL_D      = "#dcc34b"
LAST_L     = "#cdd589"             # last-move squares
LAST_D     = "#aab560"
CHECK_CLR  = "#e06666"             # king-in-check square
DOT        = "#3f5d2a"             # legal-move marker

GLYPH = {'K': '♚', 'Q': '♛', 'R': '♜', 'B': '♝', 'N': '♞', 'P': '♟'}
COLS  = "abcdefgh"

DIFFICULTY = {"Easy": 2.0, "Medium": 6.0, "Hard": 16.0}


class ChessGUI:
    def __init__(self, root):
        self.root = root
        root.title("Python Chess")
        root.resizable(False, False)

        # game state
        self.human_color = 'w'
        self.ai_color    = 'b'
        self.flip        = False
        self.think_time  = DIFFICULTY["Medium"]

        # interaction state
        self.selected   = None        # (r, c) of the piece picked up, or None
        self.sel_moves  = {}          # {(to_r, to_c): full move tuple}
        self.last_move  = None        # (r0, c0, r1, c1) for highlighting
        self.in_setup   = False       # True while the new-game setup screen is showing

        # AI threading
        self.ai_queue    = queue.Queue()
        self.info_queue  = queue.Queue()   # off-thread engine-info messages
        self.ai_thinking = False
        self.ai_gen      = 0          # generation token; stale results are dropped

        self._build_ui()
        self.start_game()                 # startup: begin a default game...
        self.show_play()                  # ...on the play screen (the "initial" panel)
        self.root.after(120, self._poll_ai)
        self._load_engine_info()

    # ── UI construction ─────────────────────────────────────────────────────
    def _build_ui(self):
        self.piece_font = self._pick_font(int(SQUARE * 0.66))
        self.coord_font = tkfont.Font(size=11, weight="bold")

        outer = tk.Frame(self.root, bg="#312e2b")
        outer.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(outer, width=BOARD_PX, height=BOARD_PX,
                                highlightthickness=0, bg="#312e2b")
        self.canvas.grid(row=0, column=0, padx=12, pady=12)
        self.canvas.bind("<Button-1>", self.on_click)

        # the right panel hosts two swappable screens: setup and play.
        # Fixed size so the window doesn't jump when switching between them.
        self.panel = tk.Frame(outer, bg="#262421", width=250, height=BOARD_PX)
        self.panel.grid(row=0, column=1, sticky="ns", padx=(0, 12), pady=12)
        self.panel.pack_propagate(False)

        self._build_setup_frame()
        self._build_play_frame()

        # keyboard shortcuts
        self.root.bind("u", lambda e: self.undo())
        self.root.bind("n", lambda e: self.new_game())
        self.root.bind("f", lambda e: self.flip_board())

    # ── Right-panel screens ──────────────────────────────────────────────────
    def _build_setup_frame(self):
        """Full-panel mode chooser shown when the player starts a new game."""
        f = tk.Frame(self.panel, bg="#262421")
        self.setup_frame = f

        tk.Label(f, text="New Game", bg="#262421", fg="#f0f0f0",
                 font=("Helvetica", 18, "bold")).pack(pady=(4, 2), anchor="w")
        tk.Label(f, text="Choose your settings, then Confirm.", bg="#262421",
                 fg="#9aa18a", font=("Helvetica", 11), wraplength=230,
                 justify="left").pack(anchor="w", pady=(0, 14))

        tk.Label(f, text="Play as", bg="#262421", fg="#f0f0f0",
                 font=("Helvetica", 13, "bold")).pack(anchor="w")
        self.color_var = tk.StringVar(value='w')
        self._radio_group(f, self.color_var,
                          [("White", 'w'), ("Black", 'b'), ("Random", 'r')])

        tk.Frame(f, bg="#3a3733", height=1).pack(pady=12, fill="x")

        tk.Label(f, text="Engine strength", bg="#262421", fg="#f0f0f0",
                 font=("Helvetica", 13, "bold")).pack(anchor="w")
        self.diff_var = tk.StringVar(value="Medium")
        self._radio_group(f, self.diff_var,
                          [(f"{label}   ({secs:g}s / move)", label)
                           for label, secs in DIFFICULTY.items()])

        # Confirm / Cancel pinned to the bottom of the panel.
        # Confirm is green to signal "ready to start"; Cancel is a neutral grey.
        bottom = tk.Frame(f, bg="#262421"); bottom.pack(side="bottom", fill="x", pady=10)
        self._flat_button(bottom, "Confirm", self.confirm_setup,
                          "#5fa83f", "#6fbf4a").pack(side="left", padx=2)
        self._flat_button(bottom, "Cancel", self.show_play,
                          "#444039", "#555047").pack(side="left", padx=2)

    def _radio_group(self, parent, var, options):
        """Custom radio rows. macOS's native Tk theme ignores `selectcolor` on
        Radiobuttons, so we draw our own ●/○ indicator whose colour we control."""
        rows = []

        def render():
            for val, dot in rows:
                on = var.get() == val
                dot.config(text="●" if on else "○",
                           fg="#ffffff" if on else "#6f6f6f")

        for text, val in options:
            row = tk.Frame(parent, bg="#262421")
            row.pack(anchor="w", fill="x", padx=8, pady=1)
            dot = tk.Label(row, text="○", bg="#262421", fg="#6f6f6f",
                           font=("Helvetica", 15))
            dot.pack(side="left")
            lbl = tk.Label(row, text=text, bg="#262421", fg="#f0f0f0",
                           font=("Helvetica", 12))
            lbl.pack(side="left", padx=(7, 0))
            for w in (row, dot, lbl):
                w.bind("<Button-1>", lambda e, v=val: (var.set(v), render()))
            rows.append((val, dot))
        render()

    def _flat_button(self, parent, text, command, bg, hover, fg="#ffffff"):
        """A solid-coloured button. tk.Button ignores `bg` on macOS, so this is
        a Label (whose background IS honoured) wired up to act like a button."""
        b = tk.Label(parent, text=text, bg=bg, fg=fg, cursor="hand2",
                     font=("Helvetica", 13, "bold"), padx=18, pady=8)
        b.bind("<Button-1>", lambda e: command())
        b.bind("<Enter>", lambda e: b.config(bg=hover))
        b.bind("<Leave>", lambda e: b.config(bg=bg))
        return b

    def _build_play_frame(self):
        """Full-panel in-game view: status, score board, controls, move list."""
        f = tk.Frame(self.panel, bg="#262421")
        self.play_frame = f

        tk.Label(f, text="Python Chess", bg="#262421", fg="#f0f0f0",
                 font=("Helvetica", 18, "bold")).pack(pady=(4, 2), anchor="w")

        self.mode_var = tk.StringVar()
        tk.Label(f, textvariable=self.mode_var, bg="#262421", fg="#caa46a",
                 font=("Helvetica", 11, "bold")).pack(pady=(0, 4), anchor="w")

        self.status_var = tk.StringVar()
        tk.Label(f, textvariable=self.status_var, bg="#262421", fg="#cfe0b0",
                 font=("Helvetica", 13), wraplength=230, justify="left"
                 ).pack(pady=(0, 8), anchor="w")

        self._build_scoreboard(f)

        btns = tk.Frame(f, bg="#262421"); btns.pack(anchor="w", pady=8, fill="x")
        tk.Button(btns, text="New Game", command=self.new_game, width=10,
                  font=("Helvetica", 12)).pack(side="left", padx=2, pady=2)
        tk.Button(btns, text="Undo", command=self.undo, width=10,
                  font=("Helvetica", 12)).pack(side="left", padx=2, pady=2)
        btns2 = tk.Frame(f, bg="#262421"); btns2.pack(anchor="w", fill="x")
        tk.Button(btns2, text="Flip Board", command=self.flip_board, width=10,
                  font=("Helvetica", 12)).pack(side="left", padx=2, pady=2)
        tk.Button(btns2, text="Resign", command=self.resign, width=10,
                  font=("Helvetica", 12)).pack(side="left", padx=2, pady=2)

        tk.Frame(f, bg="#3a3733", height=1).pack(pady=6, fill="x")

        tk.Label(f, text="Moves", bg="#262421", fg="#f0f0f0",
                 font=("Helvetica", 12, "bold")).pack(anchor="w")
        ml = tk.Frame(f, bg="#262421"); ml.pack(fill="both", expand=True)
        sb = tk.Scrollbar(ml); sb.pack(side="right", fill="y")
        self.moves_text = tk.Text(ml, width=24, height=10, font=("Courier", 12),
                                  bg="#1f1d1b", fg="#e8e8e8", relief="flat",
                                  yscrollcommand=sb.set, state="disabled")
        self.moves_text.pack(side="left", fill="both", expand=True)
        sb.config(command=self.moves_text.yview)

        self.engine_var = tk.StringVar(value="")
        tk.Label(f, textvariable=self.engine_var, bg="#262421", fg="#8a8a8a",
                 font=("Helvetica", 10), wraplength=230, justify="left"
                 ).pack(anchor="w", pady=(6, 0))

    def _build_scoreboard(self, parent):
        """Material-points board for you vs the computer (replaces the chooser)."""
        box = tk.Frame(parent, bg="#1f1d1b", highlightbackground="#3a3733",
                       highlightthickness=1)
        box.pack(fill="x", pady=4)
        tk.Label(box, text="Points", bg="#1f1d1b", fg="#9aa18a",
                 font=("Helvetica", 10, "bold")).pack(anchor="w", padx=8, pady=(4, 0))
        self.score_you_var = tk.StringVar()
        self.score_cpu_var = tk.StringVar()
        self.score_adv_var = tk.StringVar()
        tk.Label(box, textvariable=self.score_you_var, bg="#1f1d1b", fg="#e8e8e8",
                 font=("Courier", 13)).pack(anchor="w", padx=8)
        tk.Label(box, textvariable=self.score_cpu_var, bg="#1f1d1b", fg="#e8e8e8",
                 font=("Courier", 13)).pack(anchor="w", padx=8)
        tk.Label(box, textvariable=self.score_adv_var, bg="#1f1d1b", fg="#cfe0b0",
                 font=("Helvetica", 11, "italic")).pack(anchor="w", padx=8, pady=(0, 6))

    def show_setup(self):
        self.in_setup = True
        self.play_frame.pack_forget()
        self.setup_frame.pack(fill="both", expand=True)

    def show_play(self):
        self.in_setup = False
        self.setup_frame.pack_forget()
        self.play_frame.pack(fill="both", expand=True)
        self.update_status()
        self.update_scoreboard()

    def _pick_font(self, size):
        fams = set(tkfont.families())
        for fam in ("Arial Unicode MS", "Apple Symbols", "Segoe UI Symbol",
                    "Symbola", "DejaVu Sans", "Arial"):
            if fam in fams:
                return tkfont.Font(family=fam, size=size)
        return tkfont.Font(size=size)

    def _load_engine_info(self):
        """Fetch trained-games count off-thread so it never stalls startup."""
        def work():
            try:
                n = engine.nn_games_trained()
                msg = (f"Neural net: trained on {n} games" if n
                       else "Neural net untrained — classical engine")
            except Exception:
                msg = ""
            self.info_queue.put(msg)        # picked up by _poll_ai on the main thread
        threading.Thread(target=work, daemon=True).start()

    # ── Game lifecycle ───────────────────────────────────────────────────────
    def new_game(self):
        """New Game button / 'n' key — open the setup screen to pick mode."""
        self.show_setup()

    def confirm_setup(self):
        """Confirm on the setup screen — apply the chosen mode and start play."""
        self.start_game()
        self.show_play()

    def start_game(self):
        """Reset the board and begin a game using the current setup choices."""
        self.ai_gen += 1                       # invalidate any in-flight AI move
        self.ai_thinking = False
        choice = self.color_var.get()
        self.human_color = random.choice(('w', 'b')) if choice == 'r' else choice
        self.ai_color    = 'b' if self.human_color == 'w' else 'w'
        self.think_time  = DIFFICULTY[self.diff_var.get()]
        self.mode_var.set(f"Mode:  {self.diff_var.get()}   ·   {self.think_time:.0f}s / move")
        self.flip        = (self.human_color == 'b')
        self.board       = engine.Board()
        self.turn        = 'w'
        self.history     = [(self.board.copy(), self.turn)]
        self.move_labels = []
        self.selected    = None
        self.sel_moves   = {}
        self.last_move   = None
        self.game_over   = False
        self.legal       = engine.legal_moves(self.board, self.turn)
        self.update_movelist()
        self.update_scoreboard()
        self.draw()
        self.update_status()
        self.maybe_ai_move()

    def update_scoreboard(self):
        """Show each side's material points and who's ahead."""
        w, b = self.board.material()
        you = w if self.human_color == 'w' else b
        cpu = b if self.human_color == 'w' else w
        self.score_you_var.set(f"You       {you:>3}")
        self.score_cpu_var.set(f"Computer  {cpu:>3}")
        diff = you - cpu
        if diff > 0:
            self.score_adv_var.set(f"You lead by {diff}")
        elif diff < 0:
            self.score_adv_var.set(f"Computer leads by {-diff}")
        else:
            self.score_adv_var.set("Even")

    def resign(self):
        if self.game_over:
            return
        self.ai_gen += 1
        self.ai_thinking = False
        self.game_over = True
        winner = "Black" if self.human_color == 'w' else "White"
        self.status_var.set(f"You resigned — {winner} wins.")
        messagebox.showinfo("Resign", f"You resigned. {winner} wins.")

    def flip_board(self):
        self.flip = not self.flip
        self.draw()

    # ── Move application (shared by human clicks and the AI) ──────────────────
    def commit_move(self, move, promo='Q'):
        r0, c0, r1, c1, flag = move
        piece = self.board.grid[r0][c0]
        is_promo = piece.kind == 'P' and (r1 == 0 or r1 == 7)
        nb = engine.apply_move(self.board, r0, c0, r1, c1, flag, promo)
        if nb is None:
            return                              # should never happen via legal moves
        mover = self.turn
        self.board = nb
        if mover == 'b':
            self.board.full_moves += 1
        self.last_move = (r0, c0, r1, c1)
        self.turn = 'b' if mover == 'w' else 'w'

        if flag == 'castle_k':
            label = "O-O"
        elif flag == 'castle_q':
            label = "O-O-O"
        else:
            label = engine.sq(r0, c0) + engine.sq(r1, c1)
            if is_promo:
                label += promo.lower()
        self.move_labels.append(label)
        self.history.append((self.board.copy(), self.turn))

        self.legal = engine.legal_moves(self.board, self.turn)
        self.selected = None
        self.sel_moves = {}
        self.update_movelist()
        self.update_scoreboard()
        self.draw()
        self.update_status()

        if not self.check_game_over():
            self.maybe_ai_move()

    def undo(self):
        if self.in_setup or self.ai_thinking:
            return                              # not while choosing / mid-search
        if len(self.history) >= 3:
            self.ai_gen += 1                    # drop any pending AI reply
            self.ai_thinking = False
            self.game_over = False
            self.history.pop()                  # computer's reply
            self.history.pop()                  # your move
            self.move_labels = self.move_labels[:-2]
            board, turn = self.history[-1]
            self.board = board.copy()
            self.turn = turn
            self.last_move = None
            self.selected = None
            self.sel_moves = {}
            self.legal = engine.legal_moves(self.board, self.turn)
            self.update_movelist()
            self.update_scoreboard()
            self.draw()
            self.update_status()

    # ── Mouse interaction ─────────────────────────────────────────────────────
    def on_click(self, event):
        if self.in_setup or self.ai_thinking or self.game_over:
            return
        if self.turn != self.human_color or not self.legal:
            return
        sq = self.xy_to_rc(event.x, event.y)
        if sq is None:
            return
        r, c = sq
        if self.selected is None:
            self.select(r, c)
        elif (r, c) in self.sel_moves:
            self.play_human_move(self.sel_moves[(r, c)])
        elif self.board.grid[r][c] and self.board.grid[r][c].color == self.human_color:
            self.select(r, c)                   # switch selection
        else:
            self.selected = None
            self.sel_moves = {}
            self.draw()

    def select(self, r, c):
        p = self.board.grid[r][c]
        if p and p.color == self.human_color:
            self.selected = (r, c)
            self.sel_moves = {(m[2], m[3]): m for m in self.legal
                              if (m[0], m[1]) == (r, c)}
        else:
            self.selected = None
            self.sel_moves = {}
        self.draw()

    def play_human_move(self, move):
        r0, c0, r1, c1, flag = move
        piece = self.board.grid[r0][c0]
        promo = 'Q'
        if piece.kind == 'P' and (r1 == 0 or r1 == 7):
            promo = self.ask_promotion(self.human_color)
            if promo is None:                   # cancelled — keep selection
                return
        self.commit_move(move, promo)

    # ── AI on a background thread ─────────────────────────────────────────────
    def maybe_ai_move(self):
        if self.game_over or self.turn != self.ai_color or not self.legal:
            return
        self.ai_thinking = True
        self.ai_gen += 1
        gen = self.ai_gen
        board = self.board.copy()
        threading.Thread(target=self._ai_worker,
                         args=(gen, board, self.ai_color, self.think_time),
                         daemon=True).start()
        self.update_status()

    def _ai_worker(self, gen, board, color, t):
        try:
            mv = engine.best_move_id(board, color, time_limit=t)
            self.ai_queue.put((gen, 'ok', mv))
        except Exception as e:                  # surface engine errors, don't hang
            self.ai_queue.put((gen, 'err', repr(e)))

    def _poll_ai(self):
        try:
            while True:
                gen, kind, payload = self.ai_queue.get_nowait()
                if gen != self.ai_gen:
                    continue                    # stale: new game / undo happened
                self.ai_thinking = False
                if kind == 'ok' and payload is not None:
                    self.commit_move(payload)
                elif kind == 'err':
                    self.status_var.set(f"Engine error: {payload}")
                else:
                    self.update_status()
        except queue.Empty:
            pass
        try:
            while True:
                self.engine_var.set(self.info_queue.get_nowait())
        except queue.Empty:
            pass
        self.root.after(120, self._poll_ai)

    # ── Status / move list ────────────────────────────────────────────────────
    def update_status(self):
        if self.game_over:
            return
        if self.ai_thinking:
            self.status_var.set("Computer is thinking…")
            return
        side = "White" if self.turn == 'w' else "Black"
        who = "Your" if self.turn == self.human_color else "Computer's"
        txt = f"{who} turn  ({side})"
        if self.legal and engine.is_in_check(self.board, self.turn):
            txt += "  —  CHECK!"
        self.status_var.set(txt)

    def update_movelist(self):
        self.moves_text.config(state="normal")
        self.moves_text.delete("1.0", "end")
        lines, i, n = [], 0, 1
        while i < len(self.move_labels):
            white = self.move_labels[i]
            black = self.move_labels[i + 1] if i + 1 < len(self.move_labels) else ""
            lines.append(f"{n:>2}. {white:<7} {black}")
            i += 2
            n += 1
        self.moves_text.insert("end", "\n".join(lines))
        self.moves_text.see("end")
        self.moves_text.config(state="disabled")

    def check_game_over(self):
        if self.legal:
            return False
        self.game_over = True
        if engine.is_in_check(self.board, self.turn):
            winner = "White" if self.turn == 'b' else "Black"
            msg = f"Checkmate — {winner} wins!"
        else:
            msg = "Stalemate — draw!"
        self.status_var.set(msg)
        self.root.after(60, lambda: messagebox.showinfo("Game over", msg))
        return True

    # ── Promotion dialog ──────────────────────────────────────────────────────
    def ask_promotion(self, color):
        dlg = tk.Toplevel(self.root)
        dlg.title("Promote")
        dlg.transient(self.root)
        dlg.resizable(False, False)
        tk.Label(dlg, text="Promote pawn to:", font=("Helvetica", 13)).pack(padx=12, pady=8)
        row = tk.Frame(dlg); row.pack(padx=12, pady=(0, 12))
        choice = {"v": None}

        def pick(k):
            choice["v"] = k
            dlg.destroy()

        for kind in ("Q", "R", "B", "N"):
            tk.Button(row, text=GLYPH[kind], font=self._pick_font(34), width=2,
                      fg="#111" if color == 'b' else "#222",
                      command=lambda k=kind: pick(k)).pack(side="left", padx=3)
        dlg.protocol("WM_DELETE_WINDOW", lambda: pick("Q"))
        dlg.grab_set()
        # centre over the board
        self.root.update_idletasks()
        x = self.root.winfo_rootx() + 120
        y = self.root.winfo_rooty() + 220
        dlg.geometry(f"+{x}+{y}")
        self.root.wait_window(dlg)
        return choice["v"]

    # ── Rendering ───────────────────────────────────────────────────────────
    def screen_xy(self, r, c):
        col, row = (7 - c, 7 - r) if self.flip else (c, r)
        return col * SQUARE, row * SQUARE

    def xy_to_rc(self, x, y):
        if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
            return None
        col, row = int(x // SQUARE), int(y // SQUARE)
        return (7 - row, 7 - col) if self.flip else (row, col)

    def draw(self):
        cv = self.canvas
        cv.delete("all")

        king_sq = None
        if self.legal and not self.game_over and engine.is_in_check(self.board, self.turn):
            king_sq = self.board.find_king(self.turn)

        last = set()
        if self.last_move:
            last = {(self.last_move[0], self.last_move[1]),
                    (self.last_move[2], self.last_move[3])}

        # squares
        for r in range(8):
            for c in range(8):
                x, y = self.screen_xy(r, c)
                light = (r + c) % 2 == 0
                color = LIGHT if light else DARK
                if (r, c) in last:
                    color = LAST_L if light else LAST_D
                if self.selected == (r, c):
                    color = SEL_L if light else SEL_D
                if king_sq == (r, c):
                    color = CHECK_CLR
                cv.create_rectangle(x, y, x + SQUARE, y + SQUARE,
                                    fill=color, outline=color)

        # coordinate labels: rank on the left column, file on the bottom row
        for r in range(8):
            for c in range(8):
                x, y = self.screen_xy(r, c)
                scol, srow = int(x // SQUARE), int(y // SQUARE)
                light = (r + c) % 2 == 0
                fg = DARK if light else LIGHT
                if scol == 0:
                    cv.create_text(x + 4, y + 3, text=str(8 - r), anchor="nw",
                                   fill=fg, font=self.coord_font)
                if srow == 7:
                    cv.create_text(x + SQUARE - 4, y + SQUARE - 3, text=COLS[c],
                                   anchor="se", fill=fg, font=self.coord_font)

        # legal-move markers for the selected piece
        for (r, c) in self.sel_moves:
            x, y = self.screen_xy(r, c)
            cx, cy = x + SQUARE / 2, y + SQUARE / 2
            if self.board.grid[r][c] is not None:           # capture → ring
                rad = SQUARE * 0.45
                cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                               outline=DOT, width=5)
            else:                                            # quiet move → dot
                rad = SQUARE * 0.13
                cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                               fill=DOT, outline=DOT)

        # pieces
        for r in range(8):
            for c in range(8):
                p = self.board.grid[r][c]
                if not p:
                    continue
                x, y = self.screen_xy(r, c)
                self.draw_piece(x + SQUARE / 2, y + SQUARE / 2, p)

    def draw_piece(self, cx, cy, p):
        glyph = GLYPH[p.kind]
        if p.color == 'w':
            for dx in (-2, 0, 2):                            # cheap outline
                for dy in (-2, 0, 2):
                    if dx or dy:
                        self.canvas.create_text(cx + dx, cy + dy, text=glyph,
                                                font=self.piece_font, fill="#2b2b2b")
            self.canvas.create_text(cx, cy, text=glyph,
                                    font=self.piece_font, fill="#ffffff")
        else:
            self.canvas.create_text(cx, cy, text=glyph,
                                    font=self.piece_font, fill="#111111")


def main():
    root = tk.Tk()
    ChessGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
