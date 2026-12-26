"""Engine regressions. Run: python3 -m unittest -v test_chess_nnue"""
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import random
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import chess as reference_chess
import chess_nnue as engine


def from_fen(fen):
    placement, color, castling, ep, *clocks = fen.split()
    board = engine.Board()
    board.grid = [[None] * 8 for _ in range(8)]
    for r, rank in enumerate(placement.split('/')):
        c = 0
        for char in rank:
            if char.isdigit():
                c += int(char)
            else:
                piece = engine.Piece(char.upper(), 'w' if char.isupper() else 'b')
                piece.moved = True
                board.grid[r][c] = piece
                c += 1
    for right, r, c in (('K', 7, 7), ('Q', 7, 0), ('k', 0, 7), ('q', 0, 0)):
        if right in castling:
            board.grid[r][4].moved = False
            board.grid[r][c].moved = False
    board.en_passant = None if ep == '-' else ep
    board.half_moves = int(clocks[0]) if clocks else 0
    board.full_moves = int(clocks[1]) if len(clocks) > 1 else 1
    board.reset_history(color)
    return board, color


def move_for(board, color, uci):
    move = engine._move_uci_to_internal(board, color, uci)
    if move is None:
        raise AssertionError(f'Illegal fixture move: {uci}')
    return move


def snapshot(board):
    return (tuple(tuple((p.kind, p.color, p.moved) if p else None for p in row)
                  for row in board.grid),
            board.en_passant, board.half_moves, board.full_moves,
            tuple(board._position_stack), tuple(sorted(board._repetition.items())),
            board._history_context, board._zobrist_pieces, board._history_color)


def perft(board, color, depth):
    if depth == 0:
        return 1
    nodes = 0
    for move in engine.legal_moves(board, color):
        undo = engine.make_move(board, *move)
        try:
            nodes += perft(board, 'b' if color == 'w' else 'w', depth - 1)
        finally:
            engine.unmake_move(board, undo)
    return nodes


def reference_perft(board, depth):
    if depth == 0:
        return 1
    nodes = 0
    for move in list(board.legal_moves):
        board.push(move)
        try:
            nodes += reference_perft(board, depth - 1)
        finally:
            board.pop()
    return nodes


def play_uci(board, color, uci):
    move = move_for(board, color, uci)
    child = engine.apply_move(board, *move)
    if child is None:
        raise AssertionError(f'Could not apply fixture move: {uci}')
    return child, ('b' if color == 'w' else 'w')


class MoveTests(unittest.TestCase):
    def test_starting_position_perft(self):
        board = engine.Board()
        before = snapshot(board)
        self.assertEqual(perft(board, 'w', 3), 8902)
        self.assertEqual(snapshot(board), before)

    def test_kiwipete_perft(self):
        board, color = from_fen(
            'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1')
        before = snapshot(board)
        self.assertEqual(perft(board, color, 2), 2039)
        self.assertEqual(snapshot(board), before)

    def test_illegal_en_passant_restores_position(self):
        board, _ = from_fen('4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        before = snapshot(board)
        self.assertIsNone(engine.make_move(board, *engine.rc('e5'), *engine.rc('d6'), 'ep'))
        self.assertEqual(snapshot(board), before)

    def test_move_counters_are_updated_and_undo_is_exact(self):
        board = engine.Board()
        before = snapshot(board)
        move = move_for(board, 'w', 'e2e4')
        undo = engine.make_move(board, *move)
        self.assertEqual((board.half_moves, board.full_moves), (0, 1))
        engine.unmake_move(board, undo)
        self.assertEqual(snapshot(board), before)

        color = 'w'
        for uci, expected in (
            ('e2e4', (0, 1)),
            ('g8f6', (1, 2)),
            ('g1f3', (2, 2)),
            ('d7d5', (0, 3)),
            ('e4d5', (0, 3)),
        ):
            parent = snapshot(board)
            board, color = play_uci(board, color, uci)
            self.assertEqual((board.half_moves, board.full_moves), expected)
            self.assertNotEqual(snapshot(board), parent)

    def test_random_legal_moves_and_fen_match_python_chess(self):
        for seed in (7, 19, 41):
            ours = engine.Board()
            reference = reference_chess.Board()
            color = 'w'
            rng = random.Random(seed)
            for _ in range(50):
                ours_legal = {engine.move_uci(move) for move in engine.legal_moves(ours, color)}
                reference_legal = {move.uci() for move in reference.legal_moves}
                self.assertEqual(ours_legal, reference_legal)
                self.assertEqual(engine.board_to_fen(ours, color),
                                 reference.fen(en_passant='fen'))
                if not ours_legal:
                    break
                uci = rng.choice(sorted(ours_legal))
                ours, color = play_uci(ours, color, uci)
                reference.push_uci(uci)

    def test_promotion_move_set_and_perft_match_python_chess(self):
        fen = '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1'
        board, color = from_fen(fen)
        reference = reference_chess.Board(fen)
        ours_legal = {engine.move_uci(move) for move in engine.legal_moves(board, color)}
        reference_legal = {move.uci() for move in reference.legal_moves}
        self.assertEqual(ours_legal, reference_legal)
        self.assertTrue({'a7a8q', 'a7a8r', 'a7a8b', 'a7a8n',
                         'a7b8q', 'a7b8r', 'a7b8b', 'a7b8n'} <= ours_legal)
        self.assertEqual(perft(board, color, 2), reference_perft(reference, 2))


class LegalProbeTests(unittest.TestCase):
    def assert_probe_matches_reference_and_full_moves(self, board, color):
        before = snapshot(board)
        accumulator = board._nnue_acc
        expected = []
        for candidate in engine.pseudo_legal_moves(board, color):
            undo = engine.make_move(board, *candidate)
            if undo is not None:
                engine.unmake_move(board, undo)
                expected.append(candidate)
        actual = engine.legal_moves(board, color)
        self.assertEqual(actual, expected)  # Preserve ordering as well as legality.
        reference = reference_chess.Board(engine.board_to_fen(board, color))
        self.assertEqual({engine.move_uci(move) for move in actual},
                         {move.uci() for move in reference.legal_moves})
        tactical = [move for move in actual
                    if board.grid[move[2]][move[3]] is not None
                    or move[4] == 'ep' or move[5] is not None]
        self.assertEqual(engine.legal_tactical_moves(board, color), tactical)
        self.assertEqual(engine.has_legal_move(board, color), bool(actual))
        self.assertEqual(snapshot(board), before)
        self.assertIs(board._nnue_acc, accumulator)
        return actual

    def test_lightweight_probes_match_reference_and_full_moves(self):
        fixtures = (
            # Both castles, attacked transit/destination squares, and check.
            'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
            'r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1',
            'r3k2r/8/8/8/2b5/8/8/R3K2R w KQkq - 0 1',
            'r3k2r/8/8/8/8/8/6r1/R3K2R w KQkq - 0 1',
            'r3k2r/8/8/8/8/8/4r3/R3K2R w KQkq - 0 1',
            # EP uncovers a rook line, in each direction and for both sides.
            '4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
            '7k/8/8/r4pPK/8/8/8/8 w - f6 0 1',
            '4k3/8/8/8/3Pp3/8/8/4R1K1 b - d3 0 1',
            '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
            # Capture/quiet promotions, pinned pieces, mate, and stalemate.
            '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1',
            '4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1',
            '4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1',
            '7k/6Q1/5K2/8/8/8/8/8 b - - 0 1',
            '7k/5K2/6Q1/8/8/8/8/8 b - - 0 1',
        )
        for fen in fixtures:
            with self.subTest(fen=fen):
                board, color = from_fen(fen)
                board._nnue_acc = SimpleNamespace(token=object())
                self.assert_probe_matches_reference_and_full_moves(board, color)

        rng = random.Random(20261029)
        for _game in range(4):
            board, color = engine.Board(), 'w'
            for _ply in range(80):
                moves = self.assert_probe_matches_reference_and_full_moves(board, color)
                if not moves:
                    break
                self.assertIsNotNone(engine.make_move(board, *rng.choice(moves)))
                color = 'b' if color == 'w' else 'w'

    def test_ordinary_probes_skip_search_state_updates(self):
        board = engine.Board()
        accumulator = board._nnue_acc = SimpleNamespace(token=object())
        before = snapshot(board)
        with patch.object(engine, 'make_move', side_effect=AssertionError('full make')):
            self.assertEqual(len(engine.legal_moves(board, 'w')), 20)
            self.assertTrue(engine.has_legal_move(board, 'w'))
            self.assertEqual(engine.legal_tactical_moves(board, 'w'), [])
        self.assertEqual(snapshot(board), before)
        self.assertIs(board._nnue_acc, accumulator)

    def test_interrupted_en_passant_probe_restores_every_square(self):
        board, color = from_fen('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        before = snapshot(board)
        # e5xd6 is the only tactical candidate, so interrupt its safety check.
        with patch.object(engine, 'square_attacked_by', side_effect=RuntimeError('interrupt')):
            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                engine.legal_tactical_moves(board, color)
        self.assertEqual(snapshot(board), before)

    def test_probe_rebuilds_history_after_setup_edit(self):
        board = engine.Board()
        board.set(6, 4, None)
        self.assertEqual(board._position_stack, [])
        actual = engine.legal_moves(board, 'w')
        reference = reference_chess.Board(engine.board_to_fen(board, 'w'))
        self.assertEqual({engine.move_uci(move) for move in actual},
                         {move.uci() for move in reference.legal_moves})
        self.assertEqual(board._zobrist_pieces, engine._compute_piece_hash(board))
        self.assertEqual(len(board._position_stack), 1)
        self.assertEqual(engine.repetition_count(board, 'w'), 1)


class DrawRuleTests(unittest.TestCase):
    KNIGHT_CYCLE = ('g1f3', 'g8f6', 'f3g1', 'f6g8')

    def test_threefold_claim_fivefold_automatic_and_copy(self):
        board = engine.Board()
        reference = reference_chess.Board()
        color = 'w'
        for uci in self.KNIGHT_CYCLE * 2:
            board, color = play_uci(board, color, uci)
            reference.push_uci(uci)
        self.assertEqual(engine.repetition_count(board, color), 3)
        self.assertTrue(reference.can_claim_threefold_repetition())
        self.assertEqual(engine.draw_status(board, color),
                         ('claimable', 'threefold repetition'))
        with patch.object(engine, 'opening_book_move',
                          return_value=engine.legal_moves(board, color)[0]):
            self.assertIsNone(engine.best_move_id(board, color, time_limit=0.1))
        copied = board.copy()
        self.assertEqual(engine.repetition_count(copied, color), 3)
        self.assertEqual(snapshot(copied), snapshot(board))

        for uci in self.KNIGHT_CYCLE * 2:
            board, color = play_uci(board, color, uci)
            reference.push_uci(uci)
        self.assertEqual(engine.repetition_count(board, color), 5)
        self.assertTrue(reference.is_fivefold_repetition())
        self.assertEqual(engine.draw_status(board, color),
                         ('automatic', 'fivefold repetition'))

    def test_draw_can_be_claimed_by_intended_move_without_mutation(self):
        board = engine.Board()
        color = 'w'
        for uci in (self.KNIGHT_CYCLE * 2)[:-1]:
            board, color = play_uci(board, color, uci)
        intended = move_for(board, color, 'f6g8')
        before = snapshot(board)
        self.assertEqual(engine.claimable_draw_reason(board, color, intended),
                         'threefold repetition')
        self.assertEqual(snapshot(board), before)

    def test_fifty_and_seventy_five_move_rules_with_mate_precedence(self):
        board, color = from_fen('7k/8/8/8/8/8/R7/K7 w - - 100 51')
        self.assertEqual(engine.draw_status(board, color),
                         ('claimable', 'fifty-move rule'))
        board.half_moves = 150
        self.assertEqual(engine.draw_status(board, color),
                         ('automatic', 'seventy-five-move rule'))

        mate, color = from_fen('7k/6Q1/5K2/8/8/8/8/8 b - - 150 76')
        self.assertEqual(engine.legal_moves(mate, color), [])
        self.assertTrue(engine.is_in_check(mate, color))
        self.assertIsNone(engine.draw_status(mate, color, []))

    def test_effective_en_passant_controls_repetition_identity(self):
        ineffective, color = from_fen('4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1')
        no_ep = ineffective.copy()
        no_ep.en_passant = None
        self.assertEqual(engine._repetition_key(ineffective, color),
                         engine._repetition_key(no_ep, color))

        pinned, color = from_fen('4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        no_ep = pinned.copy()
        no_ep.en_passant = None
        self.assertEqual(engine._repetition_key(pinned, color),
                         engine._repetition_key(no_ep, color))

        effective, color = from_fen('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        no_ep = effective.copy()
        no_ep.en_passant = None
        self.assertNotEqual(engine._repetition_key(effective, color),
                            engine._repetition_key(no_ep, color))

    def test_insufficient_material_matches_python_chess(self):
        cases = (
            '7k/8/8/8/8/8/8/K7 w - - 0 1',
            '7k/8/8/8/8/8/8/KN6 w - - 0 1',
            '7k/8/8/8/8/8/8/KNN5 w - - 0 1',
            '6nk/8/8/8/8/8/8/KB6 w - - 0 1',
            '5b1k/8/8/8/8/8/8/2B4K w - - 0 1',
            '6bk/8/8/8/8/8/8/2B4K w - - 0 1',
            '7k/8/8/8/8/8/P7/K7 w - - 0 1',
        )
        for fen in cases:
            with self.subTest(fen=fen):
                board, _ = from_fen(fen)
                expected = reference_chess.Board(fen).is_insufficient_material()
                self.assertEqual(engine.is_insufficient_material(board), expected)


class AttackAndPromotionTests(unittest.TestCase):
    def test_pawn_and_slider_attacks_are_not_move_destinations(self):
        board, _ = from_fen('4k3/8/8/2N5/3P4/8/8/4K3 w - - 0 1')
        pawn_attacks = set(engine.piece_attacks(board, *engine.rc('d4')))
        self.assertEqual(pawn_attacks, {engine.rc('c5'), engine.rc('e5')})
        self.assertIn(engine.rc('c5'), pawn_attacks)  # defended friendly knight
        self.assertNotIn(engine.rc('d5'), pawn_attacks)

        board, _ = from_fen('4k3/8/3B4/8/3R4/8/8/4K3 w - - 0 1')
        rook_attacks = set(engine.piece_attacks(board, *engine.rc('d4')))
        self.assertIn(engine.rc('d6'), rook_attacks)
        self.assertNotIn(engine.rc('d7'), rook_attacks)

    def test_attack_maps_match_python_chess(self):
        fens = (
            reference_chess.STARTING_FEN,
            'r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1',
            '4k3/8/3p4/2N5/3P4/8/8/4K3 w - - 0 1',
        )
        for fen in fens:
            board, _ = from_fen(fen)
            reference = reference_chess.Board(fen)
            for color, ref_color in (('w', reference_chess.WHITE),
                                     ('b', reference_chess.BLACK)):
                attack_map, _, _ = engine.build_attack_map(board, color)
                for r in range(8):
                    for c in range(8):
                        square = reference_chess.square(c, 7 - r)
                        self.assertEqual((r, c) in attack_map,
                                         reference.is_attacked_by(ref_color, square),
                                         (fen, color, engine.sq(r, c)))

    def test_promotion_choice_survives_uci_san_book_search_and_tablebase(self):
        fen = '4k3/P7/8/8/8/8/8/4K3 w - - 0 1'
        board, color = from_fen(fen)
        for kind in engine.PROMOTION_PIECES:
            uci = 'a7a8' + kind.lower()
            move = move_for(board, color, uci)
            self.assertEqual(engine.move_parts(move)[5], kind)
            self.assertEqual(engine.move_uci(move), uci)
            self.assertEqual(engine.move_parts(engine._san_to_move(board, color,
                                                                    'a8=' + kind))[5], kind)
            child = engine.apply_move(board, *move)
            promoted = child.grid[0][0]
            self.assertEqual((promoted.kind, promoted.color, promoted.moved),
                             (kind, 'w', True))

        rook_move = move_for(board, color, 'a7a8r')
        book = {engine._piece_hash(board, color): [(rook_move, 1)]}
        with patch.object(engine, '_OPENING_BOOK', book):
            self.assertEqual(engine.best_move_id(board, color, time_limit=0.1), rook_move)
        queen_move = move_for(board, color, 'a7a8q')
        legacy_book = {engine._piece_hash(board, color): [(queen_move[:5], 1)]}
        with patch.object(engine, '_OPENING_BOOK', legacy_book):
            self.assertEqual(engine.best_move_id(board, color, time_limit=0.1), queen_move)

        class FakeTablebase:
            @staticmethod
            def probe_wdl(position):
                piece = position.piece_at(reference_chess.A8)
                return -2 if piece and piece.piece_type == reference_chess.QUEEN else 0

            @staticmethod
            def probe_dtz(_position):
                return 1

        with patch.object(engine, '_get_tb', return_value=FakeTablebase()), \
             patch.object(engine, '_TB_PYCHESS', reference_chess):
            self.assertEqual(engine.move_uci(engine.tb_best_move(board, color)), 'a7a8q')

        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=None), \
             patch.object(engine, 'tb_probe_wdl', return_value=None), \
             patch.object(engine, '_CHESS_NET', SimpleNamespace(games_trained=0)):
            searched = engine.best_move_id(board, color, time_limit=1.0, max_depth=1)
        self.assertEqual(engine.move_uci(searched), 'a7a8q')

    def test_gui_routes_the_selected_underpromotion(self):
        import chess_GUI_nnue

        board, color = from_fen('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
        choices = [move for move in engine.legal_moves(board, color)
                   if move[:4] == (*engine.rc('a7'), *engine.rc('a8'))]
        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        gui.board = board
        gui.human_color = color
        gui.ask_promotion = lambda _color: 'N'
        committed = []
        gui.commit_move = committed.append
        gui.play_human_move(choices)
        self.assertEqual(len(committed), 1)
        self.assertEqual(engine.move_uci(committed[0]), 'a7a8n')

    def test_gui_does_not_force_a_human_draw_claim(self):
        import chess_GUI_nnue

        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        gui.board = engine.Board()
        gui.turn = gui.human_color = 'w'
        gui.legal = [object()]
        gui.game_over = False
        messages = []
        gui.status_var = SimpleNamespace(set=messages.append)
        gui.root = SimpleNamespace(after=lambda _delay, _callback: None)
        with patch.object(chess_GUI_nnue.engine, 'draw_status',
                          return_value=('claimable', 'threefold repetition')), \
             patch.object(chess_GUI_nnue.messagebox, 'askyesno', return_value=False):
            self.assertFalse(gui.check_game_over())
        self.assertFalse(gui.game_over)

        with patch.object(chess_GUI_nnue.engine, 'draw_status',
                          return_value=('claimable', 'threefold repetition')), \
             patch.object(chess_GUI_nnue.messagebox, 'askyesno', return_value=True):
            self.assertTrue(gui.check_game_over())
        self.assertTrue(gui.game_over)
        self.assertEqual(messages[-1], 'Draw claimed — threefold repetition.')


class SyzygyRule50Tests(unittest.TestCase):
    def probe(self, fen, wdl, dtz=None):
        board, color = from_fen(fen)

        class FakeTablebase:
            @staticmethod
            def probe_wdl(_position):
                return wdl

            @staticmethod
            def probe_dtz(_position):
                if dtz is None:
                    raise KeyError('missing DTZ table')
                return dtz

        with patch.object(engine, '_get_tb', return_value=FakeTablebase()), \
             patch.object(engine, '_TB_PYCHESS', reference_chess):
            return engine.tb_probe_wdl(board, color)

    def test_cursed_win_and_blessed_loss_are_rule50_draws(self):
        fen = '4k3/8/8/8/8/8/4P3/4K3 w - - 0 1'
        self.assertEqual(self.probe(fen, 1), 0)
        self.assertEqual(self.probe(fen, -1), 0)

    def test_live_halfmove_clock_and_dtz_control_decisive_score(self):
        fen = '4k3/8/8/8/8/8/4R3/4K3 w - - 95 1'
        self.assertEqual(self.probe(fen, 2, 5), engine.TB_WIN)
        self.assertEqual(self.probe(fen, 2, 6), 0)
        self.assertEqual(self.probe(fen, -2, -5), -engine.TB_WIN)
        self.assertIsNone(self.probe(fen, 2, None))

    def test_terminal_mate_does_not_require_table_files(self):
        board, color = from_fen('7k/6Q1/6K1/8/8/8/8/8 b - - 40 1')

        class MissingTablebase:
            @staticmethod
            def probe_wdl(_position):
                raise KeyError('not reached')

        with patch.object(engine, '_get_tb', return_value=MissingTablebase()), \
             patch.object(engine, '_TB_PYCHESS', reference_chess):
            self.assertEqual(engine.tb_probe_wdl(board, color), -engine.TB_WIN)

    def test_root_prefers_a_zeroing_move_that_preserves_the_win(self):
        board, color = from_fen('4k3/8/8/8/8/8/P7/4K3 w - - 99 1')

        class FakeTablebase:
            @staticmethod
            def probe_wdl(_position):
                return -2

            @staticmethod
            def probe_dtz(_position):
                return -2

        with patch.object(engine, '_get_tb', return_value=FakeTablebase()), \
             patch.object(engine, '_TB_PYCHESS', reference_chess):
            best = engine.tb_best_move(board, color)
        self.assertTrue(engine.move_uci(best).startswith('a2a'))

    def test_incomplete_root_tables_fall_back_to_search(self):
        board, color = from_fen('4k3/8/8/8/8/8/P7/4K3 w - - 0 1')

        class MissingTablebase:
            @staticmethod
            def probe_wdl(_position):
                raise KeyError('missing reachable material table')

        with patch.object(engine, '_get_tb', return_value=MissingTablebase()), \
             patch.object(engine, '_TB_PYCHESS', reference_chess):
            self.assertIsNone(engine.tb_best_move(board, color))

    def test_root_tablebase_telemetry_exposes_training_score(self):
        board, color = from_fen('4k3/8/8/8/8/8/4P3/4K3 w - - 0 1')
        move = move_for(board, color, 'e2e4')
        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=move), \
             patch.object(engine, 'tb_probe_wdl', return_value=engine.TB_WIN):
            chosen, info = engine.best_move_id(
                board, color, time_limit=0.1, return_info=True)
        self.assertEqual(chosen, move)
        self.assertEqual(info['source'], 'tablebase')
        self.assertEqual(info['score'], engine.TB_WIN)


class HistoryHashTests(unittest.TestCase):
    def test_tt_key_includes_reversible_history(self):
        direct = engine.Board()
        cycled = engine.Board()
        color = 'w'
        for uci in DrawRuleTests.KNIGHT_CYCLE:
            cycled, color = play_uci(cycled, color, uci)
        direct.half_moves = cycled.half_moves
        self.assertEqual(engine.zobrist_hash(direct, color),
                         engine.zobrist_hash(cycled, color))
        self.assertNotEqual(engine.tt_hash(direct, color),
                            engine.tt_hash(cycled, color))

    def test_position_hint_crosses_safe_transpositions_without_reusing_score(self):
        first = engine.Board()
        second = engine.Board()
        color = 'w'
        for uci in ('g1f3', 'g8f6', 'b1c3', 'b8c6'):
            first, color = play_uci(first, color, uci)
        color = 'w'
        for uci in ('b1c3', 'b8c6', 'g1f3', 'g8f6'):
            second, color = play_uci(second, color, uci)
        first.half_moves = second.half_moves
        self.assertEqual(engine.zobrist_hash(first, color),
                         engine.zobrist_hash(second, color))
        self.assertNotEqual(engine.tt_hash(first, color),
                            engine.tt_hash(second, color))

        move = engine.legal_moves(first, color)[0]
        engine._TT.clear()
        engine._TT_MOVE_HINTS.clear()
        engine.tt_hint_new_generation()
        engine.tt_hint_store(engine.zobrist_hash(first, color), 4, move)
        engine.tt_store(engine.tt_hash(first, color), 4, 'exact', 37, move)
        self.assertEqual(engine.tt_hint_probe(
            engine.zobrist_hash(second, color)), move)
        score, _move = engine.tt_probe(
            engine.tt_hash(second, color), 4, -math.inf, math.inf)
        self.assertIsNone(score)

    def test_hint_replacement_prefers_depth_until_next_generation(self):
        key = 1234567
        deep = (0, 0, 0, 1, '', None)
        shallow = (0, 0, 0, 2, '', None)
        engine._TT_MOVE_HINTS.clear()
        engine.tt_hint_new_generation()
        engine.tt_hint_store(key, 5, deep)
        engine.tt_hint_store(key, 2, shallow)
        self.assertEqual(engine.tt_hint_probe(key), deep)
        engine.tt_hint_new_generation()
        engine.tt_hint_store(key, 2, shallow)
        self.assertEqual(engine.tt_hint_probe(key), shallow)


class MeasurementTests(unittest.TestCase):
    def test_preparation_counts_toward_monotonic_search_budget(self):
        board = engine.Board()
        before = snapshot(board)
        now = [100.0]

        def slow_book(_board, _color):
            now[0] += 2.0
            return None

        with patch.object(engine.time, 'perf_counter', side_effect=lambda: now[0]), \
             patch.object(engine.time, 'time', side_effect=AssertionError('wall clock used')), \
             patch.object(engine, 'opening_book_move', side_effect=slow_book), \
             patch.object(engine, 'tb_best_move') as tablebase, \
             patch.object(engine, 'negamax') as search:
            move, info = engine.best_move_id(board, 'w', time_limit=1.0, return_info=True)

        self.assertIn(move, engine.legal_moves(board, 'w'))
        self.assertTrue(info['timed_out'])
        self.assertEqual(info['elapsed_seconds'], 2.0)
        self.assertEqual(info['completed_depth'], 0)
        tablebase.assert_not_called()
        search.assert_not_called()
        self.assertEqual(snapshot(board), before)

    def test_cancellation_during_preparation_skips_search(self):
        cancel = threading.Event()

        def cancel_in_book(_board, _color):
            cancel.set()
            return None

        with patch.object(engine, 'opening_book_move', side_effect=cancel_in_book), \
             patch.object(engine, 'tb_best_move') as tablebase, \
             patch.object(engine, 'negamax') as search:
            _move, info = engine.best_move_id(
                engine.Board(), 'w', return_info=True, cancel_event=cancel)

        self.assertTrue(info['cancelled'])
        self.assertFalse(info['timed_out'])
        tablebase.assert_not_called()
        search.assert_not_called()

    def test_search_telemetry_reports_depth_nodes_and_elapsed_time(self):
        board = engine.Board()
        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=None), \
             patch.object(engine, 'tb_probe_wdl', return_value=None), \
             patch.object(engine, '_CHESS_NET', SimpleNamespace(games_trained=0)):
            move, info = engine.best_move_id(
                board, 'w', time_limit=1.0, max_depth=1, return_info=True)
        self.assertIsNotNone(move)
        self.assertEqual(info['move'], engine.move_uci(move))
        self.assertEqual(info['source'], 'search')
        self.assertEqual(info['completed_depth'], 1)
        self.assertGreater(info['nodes'], 0)
        self.assertEqual(info['nodes'], info['main_nodes'] + info['qnodes'])
        self.assertGreater(info['elapsed_seconds'], 0)
        self.assertFalse(info['timed_out'])
        self.assertEqual(engine.last_search_info(), info)

    def test_paired_summary_keeps_unfinished_games_out_of_score(self):
        import match_nnue

        games = []
        for pair, scores in ((1, (1.0, 0.0)), (2, (0.5, 0.5))):
            for score in scores:
                games.append({'pair_index': pair, 'candidate_score': score,
                              'status': 'complete', 'moves': []})
        games.append({'pair_index': 3, 'candidate_score': None,
                      'status': 'unfinished', 'moves': []})
        summary = match_nnue.summarize(games, seed=17)
        self.assertEqual((summary['candidate_wins'], summary['draws'],
                          summary['candidate_losses']), (1, 2, 1))
        self.assertEqual(summary['candidate_score'], 0.5)
        self.assertEqual(summary['candidate_score_95ci_paired'], [0.5, 0.5])
        self.assertEqual(summary['unfinished_games'], 1)

        selected = match_nnue.select_openings(
            [{'name': str(index), 'moves': []} for index in range(4)],
            4, random.Random(9))
        self.assertEqual(len({item['name'] for item in selected}), 4)

    def test_baseline_snapshot_uses_copies_and_hash_manifest(self):
        import freeze_nnue_baseline

        with tempfile.TemporaryDirectory() as directory:
            # freeze_nnue_baseline uses pathlib paths; keep this fixture isolated
            # from the production checkpoint.
            from pathlib import Path
            root = Path(directory)
            source = root / 'engine.py'
            weights = root / 'weights.pt'
            source.write_text('value = 1\n', encoding='utf-8')
            weights.write_bytes(b'test checkpoint')
            destination, manifest = freeze_nnue_baseline.freeze(
                'fixture', source, weights, root / 'baselines', 'test')
            self.assertEqual((destination / 'chess_nnue.py').read_text(), 'value = 1\n')
            self.assertEqual((destination / 'chess_nnue_weights.pt').read_bytes(),
                             b'test checkpoint')
            self.assertEqual(manifest['source']['sha256'],
                             freeze_nnue_baseline.sha256(destination / 'chess_nnue.py'))
            self.assertEqual(
                __import__('match_nnue').verify_frozen_manifest(
                    destination / 'chess_nnue.py',
                    destination / 'chess_nnue_weights.pt')['name'],
                'fixture')


class KingSafetyTests(unittest.TestCase):
    QUEENLESS_DANGER = '8/2p5/2P1r2p/1R5P/3b1pk1/PP6/3r1PP1/5RK1 w - - 3 38'

    def safety(self, fen, color='w'):
        board, _ = from_fen(fen)
        opponent = 'b' if color == 'w' else 'w'
        attacks, _pieces, _mobility = engine.build_attack_map(board, opponent)
        before = snapshot(board)
        value = engine.king_safety(board, color, engine.is_endgame(board), attacks)
        self.assertEqual(snapshot(board), before)
        return value

    def test_recorded_queenless_rook_bishop_attack_has_a_penalty(self):
        board, _ = from_fen(self.QUEENLESS_DANGER)
        self.assertTrue(engine.is_endgame(board))
        self.assertLess(self.safety(self.QUEENLESS_DANGER), -20)

    def test_existing_middlegame_pawn_shield_is_preserved(self):
        fen = '1rbqr2k/p1p1b1p1/2p1P2p/3p1p2/2B5/PPN2Q2/2P2PPP/R4RK1 w - - 0 17'
        board, _ = from_fen(fen)
        self.assertFalse(engine.is_endgame(board))
        self.assertEqual(self.safety(fen), 45)

    def test_pawn_only_endings_keep_active_king_incentive(self):
        central = '4k3/7p/8/8/3K4/8/P7/8 w - - 0 1'
        corner = '4k3/7p/8/8/8/8/P7/K7 w - - 0 1'
        self.assertEqual(self.safety(central), 0)
        self.assertEqual(self.safety(corner), 0)
        center_board, _ = from_fen(central)
        corner_board, _ = from_fen(corner)
        owner = engine.Engine()
        with owner.activate():
            center_score = engine.evaluate(center_board, nn_weight_override=0.0)
            corner_score = engine.evaluate(corner_board, nn_weight_override=0.0)
        self.assertGreater(center_score, corner_score)

    def test_distant_lone_rook_has_only_small_background_exposure(self):
        # The rook can check along rank four but does not attack a pawn shield.
        active = self.safety('7k/1r6/p7/8/3K4/8/5PPP/R7 w - - 0 1')
        sheltered = self.safety('7k/1r6/p7/8/8/8/5PPP/R5K1 w - - 0 1')
        # Test this feature's influence; other terms can legitimately prefer
        # either whole position after a deeper tactical assessment.
        self.assertGreaterEqual(active, sheltered - 25)

    def test_exposure_fades_as_enemy_attacking_material_is_removed(self):
        queen_rook = self.safety('r3k2q/8/8/8/8/8/8/4K3 w - - 0 1')
        rook = self.safety('r3k3/8/8/8/8/8/8/4K3 w - - 0 1')
        bare_king = self.safety('4k3/8/8/8/8/8/8/4K3 w - - 0 1')
        self.assertLess(queen_rook, rook)
        self.assertLess(rook, bare_king)
        self.assertEqual(bare_king, 0)

    def test_coordinated_attack_is_worse_than_isolated_pressure(self):
        both = self.safety('6k1/8/8/8/3b2r1/8/8/6K1 w - - 0 1')
        rook = self.safety('6k1/8/8/8/6r1/8/8/6K1 w - - 0 1')
        bishop = self.safety('6k1/8/8/8/3b4/8/8/6K1 w - - 0 1')
        self.assertLess(both, rook + bishop - 10)

    def test_recorded_danger_is_symmetric_and_reuses_attack_data(self):
        board, _ = from_fen(self.QUEENLESS_DANGER)
        attacks, pieces, _mobility = engine.build_attack_map(board, 'b')
        own_pawn_files = [sum(piece is not None and piece.kind == 'P' and piece.color == 'w'
                              for piece in (board.grid[row][col] for row in range(8)))
                          for col in range(8)]
        generic = engine.king_safety(board, 'w', True, attacks)
        reused = engine.king_safety(board, 'w', True, attacks, pieces, 5, own_pawn_files)
        self.assertEqual(reused, generic)
        mirror_fen = reference_chess.Board(self.QUEENLESS_DANGER).mirror().fen(en_passant='fen')
        self.assertEqual(self.safety(mirror_fen, 'b'), generic)
        mirrored, _ = from_fen(mirror_fen)
        with engine.Engine().activate():
            original_eval = engine.evaluate(board, nn_weight_override=0.0)
            mirror_eval = engine.evaluate(mirrored, nn_weight_override=0.0)
        self.assertEqual(original_eval, -mirror_eval)

    def test_setup_without_a_king_is_handled(self):
        self.assertEqual(self.safety('r6k/8/8/8/8/8/8/8 w - - 0 1'), 0)

    def test_vacating_back_rank_exposes_a_safe_rook_check(self):
        fen = '8/b7/2r4p/7P/5pk1/PP6/5PP1/3R2K1 w - - 2 42'
        board, color = from_fen(fen)
        before = self.safety(fen)
        child = engine.apply_move(board, *move_for(board, color, 'd1d2'))
        after = self.safety(engine.board_to_fen(child, 'b'))
        self.assertLessEqual(after, before - 25)

    def test_defended_checking_square_reduces_rook_check_pressure(self):
        fen = '8/b7/2r4p/7P/5pk1/PP6/3R1PP1/6K1 b - - 3 42'
        undefended = self.safety(fen)
        board, color = from_fen(fen)
        board.set(6, 1, engine.Piece('B', 'w'))  # Bb2 defends the c1 checking square.
        defended = self.safety(engine.board_to_fen(board, color))
        self.assertGreaterEqual(defended, undefended + 25)


class HashAndSearchTests(unittest.TestCase):
    def setUp(self):
        engine._TT.clear()
        self.net_patch = patch.object(engine, '_CHESS_NET', SimpleNamespace(games_trained=0))
        self.tb_patch = patch.object(engine, 'tb_probe_wdl', return_value=None)
        self.net_patch.start()
        self.tb_patch.start()
        self.addCleanup(self.net_patch.stop)
        self.addCleanup(self.tb_patch.stop)

    def test_hash_includes_castling_and_en_passant(self):
        board = engine.Board()
        before = engine.zobrist_hash(board, 'w')
        book_key = engine._piece_hash(board, 'w')
        board.grid[7][7].moved = True
        self.assertNotEqual(before, engine.zobrist_hash(board, 'w'))
        self.assertEqual(book_key, engine._piece_hash(board, 'w'))
        board, _ = from_fen('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        before = engine.zobrist_hash(board, 'w')
        board.en_passant = None
        self.assertNotEqual(before, engine.zobrist_hash(board, 'w'))
        self.assertNotEqual(engine.zobrist_hash(board, 'w'), engine.zobrist_hash(board, 'b'))

    def test_mate_distance_survives_tt_reuse_at_different_ply(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                engine.tt_store(123, 4, 'exact', sign * (engine.MATE_SCORE - 9), 'move', ply=5)
                value, move = engine.tt_probe(123, 4, -math.inf, math.inf, ply=2)
                self.assertEqual(value, sign * (engine.MATE_SCORE - 6))
                self.assertEqual(move, 'move')

    def test_tt_root_hit_keeps_best_move(self):
        board = engine.Board()
        move = move_for(board, 'w', 'g1f3')
        engine.tt_store(engine.tt_hash(board, 'w'), 4, 'exact', 42, move)
        self.assertEqual(engine.negamax(board, 2, -math.inf, math.inf, 'w', math.inf), (42, move))

    def test_stalemate_before_stand_pat_cutoff(self):
        board, color = from_fen('7k/5K2/6Q1/8/8/8/8/8 b - - 0 1')
        with patch.object(engine, 'evaluate', return_value=-10000):
            self.assertEqual(engine.quiescence(board, -50, 50, color), 0)

    def test_checkmate_at_quiescence_limit(self):
        board, color = from_fen('7k/6Q1/5K2/8/8/8/8/8 b - - 0 1')
        self.assertEqual(engine.quiescence(board, -math.inf, math.inf, color, depth=7, ply=9),
                         -engine.MATE_SCORE + 9)

    def test_quiet_check_evasion_at_quiescence_limit(self):
        board, color = from_fen('4k3/8/8/8/8/8/4r3/4K3 w - - 0 1')
        before = snapshot(board)
        value = engine.quiescence(board, -math.inf, math.inf, color, depth=7)
        self.assertTrue(math.isfinite(value))
        self.assertEqual(snapshot(board), before)

    def test_check_evasions_are_not_see_pruned(self):
        board, color = from_fen('4k3/8/8/8/8/8/4r3/4K3 w - - 0 1')
        with patch.object(engine, 'is_losing_capture', return_value=True):
            value, move = engine.negamax(board, 1, -math.inf, math.inf, color, math.inf)
        self.assertTrue(math.isfinite(value))
        self.assertIsNotNone(move)
        self.assertEqual(move[:4], (*engine.rc('e1'), *engine.rc('e2')))

    def test_quiescence_timeout_restores_board(self):
        board, color = from_fen('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
        before = snapshot(board)
        with patch.object(engine.time, 'perf_counter', side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                engine.quiescence(board, -math.inf, math.inf, color, deadline=1.0)
        self.assertEqual(snapshot(board), before)

    def test_forced_mate_and_repeated_search(self):
        board, color = from_fen('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
        for _ in range(2):
            value, move = engine.negamax(board, 1, -math.inf, math.inf, color, math.inf)
            self.assertEqual(value, engine.MATE_SCORE - 1)
            result = engine.apply_move(board, *move)
            self.assertTrue(engine.is_in_check(result, 'b'))
            self.assertEqual(engine.legal_moves(result, 'b'), [])


class QuietMateTests(unittest.TestCase):
    def setUp(self):
        # Keep the probes independent of local checkpoints and tablebases.
        self.computer = engine.Engine(network=SimpleNamespace(games_trained=0))
        for name in ('opening_book_move', 'tb_best_move', 'tb_probe_wdl'):
            mock = patch.object(engine, name, return_value=None)
            mock.start()
            self.addCleanup(mock.stop)

    def assert_mate_in_two(self, fen, white_move, black_move):
        position = reference_chess.Board(fen)
        for pos, key in ((position, white_move), (position.mirror(), black_move)):
            with self.subTest(fen=pos.fen()):
                board, side = from_fen(pos.fen())
                before = snapshot(board)
                self.computer.reset_search()
                move, info = self.computer.best_move_id(
                    board, side, time_limit=5, max_depth=3, return_info=True)
                self.assertEqual(info['completed_depth'], 3)
                self.assertEqual(engine.move_uci(move), key)
                self.assertEqual(info['score'], engine.MATE_SCORE - 3)
                self.assertEqual(snapshot(board), before)

    def test_quiet_mate_in_two_at_depth_three(self):
        self.assert_mate_in_two('5k2/8/4K3/6Q1/2p2p2/8/2P5/8 w - - 0 1', 'g5g6', 'g4g3')

    def test_find_shorter_quiet_mate_after_finding_a_longer_one(self):
        # Qg5 finds a mate in three through check extensions. Quiet Qg2
        # forces mate in two even if the h-pawn promotes on the next move.
        self.assert_mate_in_two(
            '6Q1/5R2/8/3B4/2K5/2P1k3/7p/2b5 w - - 4 66', 'g8g2', 'g1g7')

    def test_timed_mate_in_one_stops_after_complete_iteration(self):
        board, side = from_fen('6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1')
        updates = []
        move, info = self.computer.best_move_id(
            board, side, time_limit=1, return_info=True, progress_callback=updates.append)
        self.assertEqual(engine.move_uci(move), 'd1d8')
        self.assertEqual(info['score'], engine.MATE_SCORE - 1)
        self.assertEqual(info['completed_depth'], 1)
        self.assertFalse(info['timed_out'])
        self.assertEqual([row['completed_depth'] for row in updates], [1])

    def test_mate_bounds_preserve_immediate_loss(self):
        board, side = from_fen('7k/6Q1/5K2/8/8/8/8/8 b - - 1 1')
        with self.computer.activate():
            score, _ = engine.negamax(board, 2, -math.inf, -engine.MATE_SCORE + 4,
                                      side, math.inf, ply=3)
        self.assertEqual(score, -engine.MATE_SCORE + 3)


class Phase5SearchTests(unittest.TestCase):
    def setUp(self):
        engine._TT.clear()
        self.net_patch = patch.object(engine, '_CHESS_NET', SimpleNamespace(games_trained=0))
        self.tb_patch = patch.object(engine, 'tb_probe_wdl', return_value=None)
        self.net_patch.start()
        self.tb_patch.start()
        self.addCleanup(self.net_patch.stop)
        self.addCleanup(self.tb_patch.stop)

    def assert_piece_hash_current(self, board):
        self.assertEqual(board._zobrist_pieces, engine._compute_piece_hash(board))

    def test_incremental_piece_hash_matches_full_hash_and_undo(self):
        board = engine.Board()
        color = 'w'
        rng = random.Random(20260911)
        stack = []
        for _ in range(40):
            self.assert_piece_hash_current(board)
            moves = engine.legal_moves(board, color)
            self.assert_piece_hash_current(board)
            if not moves:
                break
            move = rng.choice(moves)
            before = snapshot(board)
            undo = engine.make_move(board, *move)
            self.assertIsNotNone(undo)
            self.assert_piece_hash_current(board)
            engine.unmake_move(board, undo)
            self.assertEqual(snapshot(board), before)
            self.assert_piece_hash_current(board)
            undo = engine.make_move(board, *move)
            stack.append(undo)
            color = 'b' if color == 'w' else 'w'
        while stack:
            color = 'b' if color == 'w' else 'w'
            engine.unmake_move(board, stack.pop())
            self.assert_piece_hash_current(board)

    def test_incremental_piece_hash_handles_special_moves(self):
        fixtures = (
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6'),
            ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8n'),
        )
        for fen, uci in fixtures:
            with self.subTest(uci=uci):
                board, color = from_fen(fen)
                before = snapshot(board)
                undo = engine.make_move(board, *move_for(board, color, uci))
                self.assertIsNotNone(undo)
                self.assert_piece_hash_current(board)
                engine.unmake_move(board, undo)
                self.assertEqual(snapshot(board), before)

    def test_direct_tactical_generator_matches_filtered_legal_moves(self):
        board = engine.Board()
        color = 'w'
        rng = random.Random(57)
        for _ in range(30):
            before = snapshot(board)
            all_moves = engine.legal_moves(board, color)
            expected = {
                move for move in all_moves
                if board.grid[move[2]][move[3]] is not None
                or move[4] == 'ep'
                or (board.grid[move[0]][move[1]].kind == 'P' and move[2] in (0, 7))
            }
            self.assertEqual(set(engine.legal_tactical_moves(board, color)), expected)
            self.assertEqual(snapshot(board), before)
            if not all_moves:
                break
            board, color = play_uci(
                board, color, engine.move_uci(rng.choice(all_moves)))

    def test_quiescence_does_not_generate_all_quiet_moves(self):
        board, color = from_fen('4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
        before = snapshot(board)
        with patch.object(engine, 'legal_moves', side_effect=AssertionError('full generation')):
            value = engine.quiescence(board, -math.inf, math.inf, color)
        self.assertTrue(math.isfinite(value))
        self.assertEqual(snapshot(board), before)

    def test_pvs_preserves_forced_mate_result(self):
        board, color = from_fen('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
        results = []
        for enabled in (False, True):
            engine._TT.clear()
            with patch.object(engine, 'USE_PVS', enabled), \
                 patch.object(engine, 'update_history'), \
                 patch.object(engine, 'update_killer'):
                results.append(engine.negamax(
                    board, 4, -math.inf, math.inf, color, math.inf))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1][0], engine.MATE_SCORE - 1)

    def test_pvs_activity_is_reported(self):
        board, color = from_fen('7k/8/5KQ1/8/8/8/8/8 w - - 0 1')
        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=None):
            _move, info = engine.best_move_id(
                board, color, time_limit=5.0, max_depth=4, return_info=True)
        self.assertEqual(info['completed_depth'], 4)
        self.assertGreater(info['pvs_null_window_searches'], 0)
        self.assertGreaterEqual(info['pvs_null_window_searches'], info['pvs_researches'])

    def test_lmr_thresholds_are_independently_tunable(self):
        self.assertEqual(engine.lmr_reduction(engine.LMR_MIN_DEPTH - 1, 20), 0)
        self.assertEqual(engine.lmr_reduction(20, engine.LMR_MOVE_THRESHOLD - 1), 0)
        self.assertEqual(engine.lmr_reduction(
            engine.LMR_MIN_DEPTH, engine.LMR_MOVE_THRESHOLD), 1)
        self.assertEqual(engine.lmr_reduction(
            engine.LMR_DEEP_DEPTH, engine.LMR_LATE_MOVE_THRESHOLD), 2)


class Phase6RuntimeAndGUITests(unittest.TestCase):
    def setUp(self):
        engine._TT.clear()
        self.net_patch = patch.object(engine, '_CHESS_NET', SimpleNamespace(games_trained=0))
        self.tb_patch = patch.object(engine, 'tb_probe_wdl', return_value=None)
        self.net_patch.start()
        self.tb_patch.start()
        self.addCleanup(self.net_patch.stop)
        self.addCleanup(self.tb_patch.stop)

    def test_search_progress_pv_and_cooperative_cancellation(self):
        board = engine.Board()
        before = snapshot(board)
        cancel = threading.Event()
        updates = []

        def receive(info):
            updates.append(info)
            cancel.set()

        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=None):
            move, info = engine.best_move_id(
                board, 'w', time_limit=5.0, max_depth=5, return_info=True,
                cancel_event=cancel, progress_callback=receive)

        self.assertTrue(info['cancelled'])
        self.assertFalse(info['timed_out'])
        self.assertEqual(info['completed_depth'], 1)
        self.assertEqual(updates[0]['completed_depth'], 1)
        self.assertEqual(info['pv'][0], engine.move_uci(move))
        self.assertEqual(snapshot(board), before)

        pv_board, color = board.copy(), 'w'
        for uci in info['pv']:
            pv_board, color = play_uci(pv_board, color, uci)

    def test_combined_piece_activity_preserves_attacks_and_mobility(self):
        board = engine.Board()
        color = 'w'
        rng = random.Random(611)
        for _ in range(35):
            for r in range(8):
                for c in range(8):
                    if board.grid[r][c] is not None:
                        attacks, mobility = engine._piece_activity(board, r, c)
                        self.assertEqual(attacks, engine.piece_attacks(board, r, c))
                        self.assertEqual(mobility, len(engine.raw_moves(board, r, c)))
            moves = engine.legal_moves(board, color)
            if not moves:
                break
            board, color = play_uci(
                board, color, engine.move_uci(rng.choice(moves)))

        castle_board, _ = from_fen(
            'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1')
        for square in ('e1', 'e8'):
            r, c = engine.rc(square)
            attacks, mobility = engine._piece_activity(castle_board, r, c)
            self.assertEqual(attacks, engine.piece_attacks(castle_board, r, c))
            self.assertEqual(mobility, len(engine.raw_moves(castle_board, r, c)))

    def test_pre_cancelled_search_returns_without_a_move(self):
        cancel = threading.Event()
        cancel.set()
        move, info = engine.best_move_id(
            engine.Board(), 'w', time_limit=5.0, return_info=True,
            cancel_event=cancel)
        self.assertIsNone(move)
        self.assertTrue(info['cancelled'])
        self.assertEqual(info['source'], 'cancelled')
        self.assertEqual(info['pv'], [])

    def test_new_game_cancels_active_search(self):
        import chess_GUI_nnue

        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        active = threading.Event()
        gui.ai_cancel = active
        gui.ai_gen = 4
        gui.ai_thinking = True
        gui.show_setup = Mock()
        gui.new_game()
        self.assertTrue(active.is_set())
        self.assertEqual(gui.ai_gen, 5)
        self.assertFalse(gui.ai_thinking)
        gui.show_setup.assert_called_once_with()

    def test_undo_during_search_cancels_and_restores_human_move(self):
        import chess_GUI_nnue

        initial = engine.Board()
        moved, turn = play_uci(initial, 'w', 'e2e4')
        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        active = threading.Event()
        gui.in_setup = False
        gui.ai_cancel = active
        gui.ai_gen = 8
        gui.ai_thinking = True
        gui.ai_color = 'b'
        gui.game_over = False
        gui.board = moved
        gui.turn = turn
        gui.history = [(initial.copy(), 'w'), (moved.copy(), 'b')]
        gui.move_labels = ['e2e4']
        gui.last_move = (*engine.rc('e2'), *engine.rc('e4'))
        gui.selected = None
        gui.sel_moves = {}
        gui.search_var = Mock()
        gui.update_movelist = Mock()
        gui.update_scoreboard = Mock()
        gui.draw = Mock()
        gui.update_status = Mock()

        gui.undo()

        self.assertTrue(active.is_set())
        self.assertFalse(gui.ai_thinking)
        self.assertEqual(gui.turn, 'w')
        self.assertEqual(len(gui.history), 1)
        self.assertEqual(gui.move_labels, [])
        self.assertEqual(engine.board_to_fen(gui.board, gui.turn),
                         engine.board_to_fen(initial, 'w'))

    def test_stale_worker_result_cannot_commit(self):
        import chess_GUI_nnue

        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        gui.ai_queue = queue.Queue()
        gui.info_queue = queue.Queue()
        gui.ai_queue.put((3, 'ok', (object(), 'b', {'cancelled': False})))
        gui.ai_gen = 4
        gui.ai_thinking = True
        gui.ai_cancel = threading.Event()
        gui.commit_move = Mock()
        gui.engine_var = Mock()
        gui.root = Mock()

        gui._poll_ai()

        gui.commit_move.assert_not_called()
        self.assertTrue(gui.ai_thinking)
        gui.root.after.assert_called_once_with(
            chess_GUI_nnue.AI_POLL_MS, gui._poll_ai)

    def test_human_move_paints_before_scheduled_search(self):
        import chess_GUI_nnue

        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        gui.root = Mock()
        gui.board = engine.Board()
        gui.turn = 'w'
        gui.human_color = 'w'
        gui.ai_color = 'b'
        gui.ai_cancel = None
        gui.ai_gen = 2
        gui.ai_thinking = False
        gui.ai_start_job = 'old-delayed-start'
        gui.last_move = None
        gui.move_labels = []
        gui.history = [(gui.board.copy(), gui.turn)]
        gui.selected = None
        gui.sel_moves = {}
        gui.update_movelist = Mock()
        gui.update_scoreboard = Mock()
        events = []
        gui.draw = Mock(side_effect=lambda: events.append('draw'))
        gui.root.update_idletasks.side_effect = lambda: events.append('paint')
        gui.update_status = Mock()
        gui.check_game_over = Mock(return_value=False)
        gui.maybe_ai_move = Mock(side_effect=lambda: events.append('search'))

        gui.commit_move(move_for(gui.board, 'w', 'e2e4'))

        gui.draw.assert_called_once_with()
        gui.maybe_ai_move.assert_not_called()
        gui.root.after_cancel.assert_called_once_with('old-delayed-start')
        gui.root.after_idle.assert_not_called()
        gui.root.after.assert_called_once_with(
            chess_GUI_nnue.AI_START_DELAY_MS, gui._run_scheduled_ai_move)
        self.assertEqual(events, ['draw', 'paint'])
        self.assertIsNone(gui.board.grid[engine.rc('e2')[0]][engine.rc('e2')[1]])
        self.assertEqual(gui.board.grid[engine.rc('e4')[0]][engine.rc('e4')[1]].kind, 'P')
        scheduled = gui.root.after.call_args.args[1]
        scheduled()
        gui.maybe_ai_move.assert_called_once_with()
        self.assertEqual(events, ['draw', 'paint', 'search'])
        self.assertIsNone(gui.ai_start_job)
        self.assertEqual(gui.ai_gen, 3)
        self.assertEqual(gui.turn, 'b')

    def test_interactive_time_and_poll_defaults_are_responsive(self):
        import chess_GUI_nnue

        self.assertLessEqual(chess_GUI_nnue.DIFFICULTY['Medium'], 1.0)
        self.assertEqual(chess_GUI_nnue.DIFFICULTY['Deep'], 16.0)
        self.assertLessEqual(chess_GUI_nnue.AI_POLL_MS, 25)

    def test_board_renderer_reuses_canvas_items_between_moves(self):
        import chess_GUI_nnue

        class CountingCanvas:
            def __init__(self):
                self.next_id = 1
                self.creates = 0

            def _create(self, *_args, **_kwargs):
                item = self.next_id
                self.next_id += 1
                self.creates += 1
                return item

            create_rectangle = _create
            create_text = _create
            create_oval = _create

            def delete(self, _item):
                pass

            def coords(self, _item, *_coords):
                pass

            def itemconfigure(self, _item, **_kwargs):
                pass

            def tag_raise(self, _tag):
                pass

        gui = chess_GUI_nnue.ChessGUI.__new__(chess_GUI_nnue.ChessGUI)
        gui.canvas = CountingCanvas()
        gui.piece_font = object()
        gui.coord_font = object()
        gui.flip = False
        gui.board = engine.Board()
        gui.turn = 'w'
        gui.legal = engine.legal_moves(gui.board, gui.turn)
        gui.game_over = False
        gui.last_move = None
        gui.selected = None
        gui.sel_moves = {}

        gui.draw()
        initial_creates = gui.canvas.creates
        self.assertEqual(initial_creates, 240)
        gui.canvas.creates = 0
        gui.draw()
        self.assertEqual(gui.canvas.creates, 0)

        move = move_for(gui.board, gui.turn, 'e2e4')
        gui.board = engine.apply_move(gui.board, *move)
        gui.last_move = move[:4]
        gui.turn = 'b'
        gui.legal = engine.legal_moves(gui.board, gui.turn)
        gui.draw()
        self.assertEqual(gui.canvas.creates, 9)

    def test_gui_formats_white_perspective_evaluation_and_mate(self):
        import chess_GUI_nnue

        format_eval = chess_GUI_nnue.ChessGUI._format_eval
        self.assertEqual(format_eval(125, 'w'), '+1.25')
        self.assertEqual(format_eval(125, 'b'), '-1.25')
        self.assertEqual(format_eval(engine.MATE_SCORE - 1, 'w'), '+M1')
        self.assertEqual(format_eval(-engine.MATE_SCORE + 1, 'w'), '-M1')


class ModularEngineTests(unittest.TestCase):
    def test_exact_path_imports_keep_independent_module_state(self):
        from bench_search import load_source

        alternate = load_source(Path(engine.__file__), '_modular_engine_fixture')
        self.assertIsNot(alternate._DEFAULT_ENGINE, engine._DEFAULT_ENGINE)
        self.assertIsNot(alternate._TT, engine._TT)
        self.assertNotEqual(alternate.Board.__module__, engine.Board.__module__)
        original = engine.opening_book_move
        alternate.opening_book_move = lambda _board, _color: None
        self.assertIs(engine.opening_book_move, original)
        fake = SimpleNamespace(games_trained=123)
        alternate._CHESS_NET = fake
        self.assertIs(alternate._get_net(), fake)
        self.assertIsNot(engine._CHESS_NET, fake)

    def test_frozen_package_is_independent_and_module_tampering_is_detected(self):
        import freeze_nnue_baseline
        import match_nnue
        from bench_search import load_source

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / 'weights.pt'
            weights.write_bytes(b'fixture: network is not loaded')
            destination, manifest = freeze_nnue_baseline.freeze(
                'modular', Path(engine.__file__), weights, root / 'snapshots')
            self.assertIn('chess_engine/search.py', manifest['source_files'])
            frozen = load_source(destination / 'chess_nnue.py', '_frozen_modular_fixture')
            self.assertIsNot(frozen.Engine, engine.Engine)
            self.assertEqual(Path(frozen.WEIGHTS_FILE).parent, destination)
            self.assertEqual(snapshot(frozen.Board()), snapshot(engine.Board()))
            match_nnue.verify_frozen_manifest(
                destination / 'chess_nnue.py', destination / 'chess_nnue_weights.pt')
            with (destination / 'chess_engine' / 'search.py').open('a') as handle:
                handle.write('\n# simulated source drift\n')
            with self.assertRaisesRegex(ValueError, 'module/source hash mismatch'):
                match_nnue.verify_frozen_manifest(
                    destination / 'chess_nnue.py', destination / 'chess_nnue_weights.pt')

    def test_selfplay_worker_can_be_spawned_from_modular_package(self):
        context = engine.mp.get_context('spawn')
        stopped = context.Event()
        stopped.set()
        results = context.Queue()
        process = context.Process(target=engine._selfplay_worker, args=(0, results, stopped))
        process.start()
        process.join(10)
        try:
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode, 0)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(2)
            results.close()
            results.join_thread()


class EngineIsolationTests(unittest.TestCase):
    def test_concurrent_engines_keep_cancellation_and_results_separate(self):
        left = engine.Engine(network=SimpleNamespace(games_trained=0))
        right = engine.Engine(network=SimpleNamespace(games_trained=0))
        barrier = threading.Barrier(2)
        cancelled = threading.Event()
        results = queue.Queue()
        errors = queue.Queue()

        def run(label, instance):
            board = engine.Board()
            before = snapshot(board)

            def progress(info):
                if info['completed_depth'] == 1:
                    try:
                        barrier.wait(3)
                    except threading.BrokenBarrierError as exc:
                        errors.put(exc)
                    if label == 'left':
                        cancelled.set()

            try:
                move, info = instance.best_move_id(
                    board, 'w', time_limit=5, max_depth=3, return_info=True,
                    cancel_event=cancelled if label == 'left' else None,
                    progress_callback=progress)
                results.put((label, move, info, snapshot(board) == before,
                             instance.last_search_info()))
            except Exception as exc:
                errors.put(exc)

        with patch.object(engine, 'opening_book_move', return_value=None), \
             patch.object(engine, 'tb_best_move', return_value=None), \
             patch.object(engine, 'tb_probe_wdl', return_value=None):
            workers = [threading.Thread(target=run, args=pair)
                       for pair in (('left', left), ('right', right))]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(8)
            self.assertFalse(any(worker.is_alive() for worker in workers))

        self.assertTrue(errors.empty(), list(errors.queue))
        rows = {row[0]: row for row in (results.get_nowait(), results.get_nowait())}
        self.assertTrue(rows['left'][2]['cancelled'])
        self.assertFalse(rows['right'][2]['cancelled'])
        self.assertEqual(rows['right'][2]['completed_depth'], 3)
        for _label, move, info, restored, last in rows.values():
            self.assertIsNotNone(move)
            self.assertTrue(restored)
            self.assertEqual(last, info)
        self.assertIsNot(left.tt, right.tt)
        self.assertIsNot(left.history, right.history)
        self.assertIsNot(left.classical_eval_cache, right.classical_eval_cache)
        right_tt = right.tt.copy()
        left.reset_search()
        self.assertEqual(left.tt, {})
        self.assertEqual(right.tt, right_tt)

    def test_network_revision_invalidates_only_own_score_tables(self):
        network = SimpleNamespace(games_trained=0, _evaluation_revision=0, eval_blend=0.0)
        instance = engine.Engine(network=network)
        instance._sync_network(network)
        instance.tt[123] = 'old score'
        network._evaluation_revision += 1
        instance._sync_network(network)
        self.assertEqual(instance.tt, {})
        instance.tt[123] = 'new score'
        instance._sync_network(network)
        self.assertEqual(instance.tt[123], 'new score')
        network.eval_blend = 0.5
        instance._sync_network(network)
        self.assertEqual(instance.tt, {})


class StagedMoveTests(unittest.TestCase):
    def assert_picker_matches_legal_moves(self, board, color, **kwargs):
        before = snapshot(board)
        expected = set(engine.legal_moves(board, color))
        actual = []
        for move in engine.staged_moves(board, color, see_cache={}, **kwargs):
            undo = engine.make_move(board, *move)
            if undo is not None:
                engine.unmake_move(board, undo)
                actual.append(move)
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(snapshot(board), before)

    def test_picker_covers_random_positions_and_special_moves(self):
        fixtures = (
            'r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1',
            '4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1',
            '1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1',
            '4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1',
            '7k/5K2/6Q1/8/8/8/8/8 b - - 0 1',
        )
        for fen in fixtures:
            board, color = from_fen(fen)
            self.assert_picker_matches_legal_moves(board, color)
        board, color = engine.Board(), 'w'
        rng = random.Random(2410)
        for _ in range(60):
            legal = engine.legal_moves(board, color)
            if not legal:
                break
            hint = rng.choice(legal)
            self.assert_picker_matches_legal_moves(board, color, tt_move=hint)
            board = engine.apply_move(board, *hint)
            color = 'b' if color == 'w' else 'w'

    def test_hint_cutoff_needs_no_remaining_move_generation(self):
        board = engine.Board()
        hint = move_for(board, 'w', 'g1f3')
        before = snapshot(board)
        with patch.object(engine, 'pseudo_legal_moves',
                          side_effect=AssertionError('generated unnecessary moves')):
            picker = engine.staged_moves(board, 'w', tt_move=hint)
            self.assertEqual(next(picker), hint)
            picker.close()
        self.assertEqual(snapshot(board), before)

    def test_stale_hint_is_rejected_and_losing_captures_follow_quiets(self):
        board, color = from_fen('8/8/4k3/3p4/8/8/8/K2Q4 w - - 0 1')
        losing = move_for(board, color, 'd1d5')
        quiet = move_for(board, color, 'a1a2')
        self.assertLess(engine.move_score(board, losing), engine.move_score(board, quiet))
        staged = list(engine.staged_moves(
            board, color, tt_move=(7, 1, 5, 2, None, None), see_cache={}))
        self.assertLess(staged.index(quiet), staged.index(losing))
        self.assert_picker_matches_legal_moves(
            board, color, tt_move=(7, 1, 5, 2, None, None))


class ExchangeTests(unittest.TestCase):
    @staticmethod
    def slow_least_attacker(board, tr, tc, color):
        """Independent full-board move-generation oracle for SEE recaptures."""
        best = None
        for r in range(8):
            for c in range(8):
                p = board.get(r, c)
                if p is None or p.color != color:
                    continue
                for mr, mc, _flag in engine.raw_moves(board, r, c):
                    if (mr, mc) != (tr, tc):
                        continue
                    value = engine.PIECE_VALUE[p.kind]
                    if best is not None and value >= best[2]:
                        continue
                    captured = board.grid[tr][tc]
                    board.grid[r][c] = None
                    board.grid[tr][tc] = p
                    try:
                        legal = not engine.is_in_check(board, color)
                    finally:
                        board.grid[r][c] = p
                        board.grid[tr][tc] = captured
                    if legal:
                        best = (r, c, value)
        return best

    def test_targeted_see_matches_full_scan_across_random_and_special_positions(self):
        fixtures = (
            # En passant opens a rook line; capture promotions include all pieces.
            '7k/8/8/3pP3/8/8/K7/3r4 w - d6 0 1',
            'r6k/1P6/8/8/8/8/8/K7 w - - 0 1',
            # A pinned pawn cannot recapture; a king must reject an unsafe take.
            '4k3/8/4p3/3p4/2B5/8/8/K3R3 w - - 0 1',
            '8/8/4k3/3p4/8/8/8/K2R3Q w - - 0 1',
            # Equal-value attackers and sliders revealed by earlier exchanges.
            '3r2k1/8/2p1p3/3p4/2P1P3/8/8/K2R4 w - - 0 1',
            '4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1',
        )
        positions = [from_fen(fen) for fen in fixtures]
        rng = random.Random(20261028)
        for _game in range(4):
            board, color = engine.Board(), 'w'
            for _ply in range(70):
                positions.append((board, color))
                moves = engine.legal_moves(board, color)
                if not moves:
                    break
                board = engine.apply_move(board, *rng.choice(moves))
                color = 'b' if color == 'w' else 'w'

        compared = 0
        for board, color in positions:
            before = snapshot(board)
            captures = [move for move in engine.legal_moves(board, color)
                        if board.get(move[2], move[3]) is not None or move[4] == 'ep']
            actual = [engine.see_capture(board, move) for move in captures]
            with patch.object(engine, '_least_attacker', side_effect=self.slow_least_attacker):
                expected = [engine.see_capture(board, move) for move in captures]
            self.assertEqual(actual, expected, engine.board_to_fen(board, color))
            self.assertEqual(snapshot(board), before)
            # Test occupied targets directly too, including recaptures whose
            # legality fails and equal-value choices whose order matters.
            for move in captures:
                if move[4] == 'ep':
                    continue
                tr, tc = move[2:4]
                self.assertEqual(
                    engine._least_attacker(board, tr, tc, color),
                    self.slow_least_attacker(board, tr, tc, color))
                compared += 1
            self.assertEqual(snapshot(board), before)
        self.assertGreater(compared, 150)

    def test_exchange_legality_exception_restores_original_grid(self):
        board, color = from_fen('4k3/8/4p3/3Q4/8/8/8/4K3 b - - 0 1')
        before = snapshot(board)
        with patch.object(engine, 'is_in_check', side_effect=RuntimeError('interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                engine._least_attacker(board, *engine.rc('d5'), color)
        self.assertEqual(snapshot(board), before)

    def test_exchange_material_values(self):
        for fen, uci, expected in (
            ('7k/8/4p3/3p4/8/8/8/K2Q4 w - - 0 1', 'd1d5', -800),
            ('7k/8/4p3/3r4/2P5/8/8/K7 w - - 0 1', 'c4d5', 400),
            ('7k/8/4p3/3p4/2P5/8/8/K7 w - - 0 1', 'c4d5', 0),
            ('7k/8/8/3p4/8/8/8/K2Q4 w - - 0 1', 'd1d5', 100),
            ('7k/8/8/3pP3/8/8/K7/3r4 w - d6 0 1', 'e5d6', 0),
            ('r6k/1P6/8/8/8/8/8/K7 w - - 0 1', 'b7a8q', 1300),
            ('4k3/8/8/4p3/5p2/8/8/K3RQ2 w - - 0 1', 'f1f4', 100),
            ('8/8/4k3/3p4/8/8/8/K2Q4 w - - 0 1', 'd1d5', -800),
            ('8/8/4k3/3p4/8/8/8/K2R3Q w - - 0 1', 'h1d5', 100),
        ):
            with self.subTest(uci=uci, fen=fen):
                board, color = from_fen(fen)
                before = snapshot(board)
                self.assertEqual(engine.see_capture(board, move_for(board, color, uci)), expected)
                self.assertEqual(snapshot(board), before)

    def test_node_cache_reuses_move_ordering_see_for_capture_pruning(self):
        board, color = from_fen('4k3/8/8/3p1p2/4P3/8/8/4K3 w - - 0 1')
        captures = [move for move in engine.legal_moves(board, color)
                    if board.get(move[2], move[3]) is not None]
        cache = {}
        original = engine.see
        with patch.object(engine, 'see', wraps=original) as measured:
            engine.order_moves(board, captures, color=color, see_cache=cache)
            for move in captures:
                engine.is_losing_capture(board, move, cache)
        self.assertEqual(measured.call_count, len(captures))
        self.assertEqual(len(cache), len(captures))


class NetworkInitializationTests(unittest.TestCase):
    def test_concurrent_callers_wait_for_loaded_network(self):
        loading = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()
        results = queue.Queue()

        class SlowNet:
            ready = False

            def load(self):
                loading.set()
                if not release.wait(2):
                    raise TimeoutError('test did not release network loader')
                self.ready = True

        def get_net():
            second_entered.set()
            net = engine._get_net()
            results.put((net, net.ready))

        with patch.object(engine, '_CHESS_NET', None), \
             patch.object(engine, 'ChessNet', side_effect=SlowNet) as factory:
            first = threading.Thread(target=get_net)
            second = threading.Thread(target=get_net)
            first.start()
            try:
                self.assertTrue(loading.wait(2))
                self.assertIsNone(engine._CHESS_NET)
                second_entered.clear()
                second.start()
                self.assertTrue(second_entered.wait(2))
            finally:
                release.set()
                first.join(2)
                if second.ident is not None:
                    second.join(2)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            a, ready_a = results.get_nowait()
            b, ready_b = results.get_nowait()
            self.assertIs(a, b)
            self.assertTrue(ready_a and ready_b)
            factory.assert_called_once_with()

    def test_failed_initialization_can_be_retried(self):
        failed = SimpleNamespace(load=Mock(side_effect=RuntimeError('load failed')))
        good = SimpleNamespace(load=Mock())
        with patch.object(engine, '_CHESS_NET', None), \
             patch.object(engine, 'ChessNet', side_effect=[failed, good]):
            with self.assertRaisesRegex(RuntimeError, 'load failed'):
                engine._get_net()
            self.assertIsNone(engine._CHESS_NET)
            self.assertIs(engine._get_net(), good)
            good.load.assert_called_once_with()


class Phase3ImportTests(unittest.TestCase):
    def test_training_scripts_load_both_project_engines_by_exact_path(self):
        import train_nnue

        root = Path(engine.__file__).resolve().parent
        expected_old = (root / 'pythonengine' / 'chess.py').resolve()
        self.assertEqual(Path(train_nnue.old_engine.__file__).resolve(), expected_old)
        self.assertEqual(Path(train_nnue.new_engine.__file__).resolve(),
                         Path(engine.__file__).resolve())
        self.assertIs(__import__('chess'), reference_chess)

        confirm_path = root / 'pythonengine' / 'confirm_match.py'
        spec = importlib.util.spec_from_file_location('phase3_confirm_match', confirm_path)
        confirm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(confirm)
        self.assertEqual(Path(confirm.old_engine.__file__).resolve(), expected_old)
        self.assertEqual(Path(confirm.new_engine.__file__).resolve(),
                         Path(engine.__file__).resolve())


@unittest.skipUnless(engine._TORCH_OK, 'PyTorch required for checkpoint checks')
class Phase3PersistenceTests(unittest.TestCase):
    class SharedValue:
        def __init__(self, value):
            self.value = value

        def get_lock(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

    def test_atomic_checkpoint_interruption_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'atomic.pt'
            engine._atomic_torch_save({'value': engine.torch.tensor([7])}, target)
            previous = target.read_bytes()

            def interrupted_save(payload, handle):
                handle.write(b'partial checkpoint')
                handle.flush()
                raise RuntimeError('simulated interruption')

            with patch.object(engine.torch, 'save', side_effect=interrupted_save):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    engine._atomic_torch_save({'value': 8}, target)

            self.assertEqual(target.read_bytes(), previous)
            self.assertEqual(list(Path(directory).glob('.atomic.pt.*.tmp')), [])
            restored = engine.torch.load(target, weights_only=False)
            self.assertEqual(restored['value'].item(), 7)

    def test_interrupted_training_state_roundtrip_and_worker_refresh(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / 'resume.pt'
            replay_path = Path(directory) / 'resume.pkl'
            journal_path = Path(directory) / 'training.jsonl'

            net = engine.ChessNet()
            with engine.torch.no_grad():
                net._nnue.out.bias.fill_(0.125)
            output_bias = net._nnue.out.bias
            net._opt.state[output_bias] = {
                'step': engine.torch.tensor(9.0, device=output_bias.device),
                'exp_avg': engine.torch.full_like(output_bias, 0.25),
                'exp_avg_sq': engine.torch.full_like(output_bias, 0.5),
            }
            net._opt.param_groups[0]['lr'] = 0.0005
            scheduler_state = net._sched.state_dict()
            scheduler_state.update(last_epoch=17, _step_count=18, _last_lr=[0.0005])
            net._sched.load_state_dict(scheduler_state)
            net.games_trained = 42
            net.training_steps = 17
            net.model_version = 17
            net.selfplay_seed_counter = 6
            event = net.record_selfplay_game(2, 16, 5, 123456, 1.0, 23)
            engine.append_training_event(event, journal_path)

            replay = engine.ReplayBuffer(maxlen=8)
            replay.push(engine.encode_board(engine.Board(), 'w'), 1.0)
            random.seed(314159)
            engine.np.random.seed(271828)
            engine.torch.manual_seed(161803)

            counter = self.SharedValue(6)
            with patch.object(engine, 'WEIGHTS_FILE', os.fspath(weights)), \
                 patch.object(engine, 'REPLAY_FILE', os.fspath(replay_path)):
                saved_metadata, _ = engine.save_training_state(
                    net, replay, counter, reason='keyboard_interrupt', interrupted=True)

            expected_random = random.random()
            expected_numpy = float(engine.np.random.random())
            expected_torch = float(engine.torch.rand(1).item())

            loaded = engine.ChessNet()
            self.assertTrue(loaded.load(weights))
            loaded_replay = engine.ReplayBuffer(maxlen=8)
            self.assertTrue(loaded_replay.load(replay_path))

            self.assertEqual(loaded.checkpoint_schema_version,
                             engine.CHECKPOINT_SCHEMA_VERSION)
            self.assertEqual((loaded.games_trained, loaded.training_steps,
                              loaded.model_version, loaded.selfplay_seed_counter),
                             (42, 17, 17, 6))
            self.assertEqual(loaded.training_run_id, net.training_run_id)
            self.assertEqual(loaded._sched.state_dict(), net._sched.state_dict())
            self.assertEqual(loaded._opt.param_groups[0]['lr'], 0.0005)
            loaded_opt_state = next(iter(loaded._opt.state.values()))
            self.assertEqual(float(loaded_opt_state['step']), 9.0)
            self.assertTrue(engine.torch.equal(
                loaded_opt_state['exp_avg'], engine.torch.full_like(output_bias, 0.25)))
            self.assertEqual(loaded.worker_version_counts, {'16': 1})
            self.assertEqual(loaded.last_selfplay['seed'], 123456)
            self.assertEqual(saved_metadata['extra']['reason'], 'keyboard_interrupt')
            self.assertTrue(saved_metadata['extra']['interrupted'])
            self.assertEqual(loaded_replay.schema_version, engine.REPLAY_SCHEMA_VERSION)
            self.assertEqual(len(loaded_replay.buf), 1)
            self.assertEqual(loaded_replay.metadata['state_id'],
                             saved_metadata['extra']['state_id'])

            random.seed(1)
            engine.np.random.seed(1)
            engine.torch.manual_seed(1)
            self.assertTrue(loaded.restore_training_rng())
            self.assertEqual(random.random(), expected_random)
            self.assertEqual(float(engine.np.random.random()), expected_numpy)
            self.assertEqual(float(engine.torch.rand(1).item()), expected_torch)
            self.assertFalse(loaded.restore_training_rng())

            loaded.model_version = -1
            published = self.SharedValue(17)
            self.assertTrue(engine.refresh_worker_model(loaded, published, weights))
            self.assertEqual(loaded.model_version, 17)
            self.assertAlmostEqual(float(loaded._nnue.out.bias.item()), 0.125)
            self.assertFalse(engine.refresh_worker_model(loaded, published, weights))
            net.model_version = 18
            engine.publish_model_version(net, published)
            self.assertEqual(published.value, 18)

            journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
            self.assertEqual(journal[0]['model_version'], 16)
            self.assertEqual(journal[0]['seed_index'], 5)

    def test_selfplay_seeds_resume_from_shared_counter(self):
        counter = self.SharedValue(11)
        first = engine.next_selfplay_seed(counter, 99)
        second = engine.next_selfplay_seed(counter, 99)
        resumed = self.SharedValue(11)
        self.assertEqual(first, engine.next_selfplay_seed(resumed, 99))
        self.assertNotEqual(first[1], second[1])
        self.assertEqual(counter.value, 13)


class Phase4TrainingDataTests(unittest.TestCase):
    def test_search_score_transform_and_mixed_targets(self):
        self.assertEqual(engine.score_to_training_value(0), 0.0)
        self.assertEqual(engine.score_to_training_value(engine.MATE_SCORE), 1.0)
        self.assertEqual(engine.score_to_training_value(-engine.MATE_SCORE), -1.0)
        self.assertAlmostEqual(engine.combine_training_target(1.0, 0.2, 0.75), 0.8)
        self.assertAlmostEqual(engine.combine_training_target(None, -0.3, 0.75), -0.3)
        self.assertEqual(engine.combine_training_target(0.0, None, 0.75), 0.0)
        with self.assertRaises(ValueError):
            engine.combine_training_target(1.0, 0.0, 1.1)

    def test_truncated_game_is_not_a_draw_and_uses_bootstrap_targets(self):
        base = [
            {'encoding': engine.encode_board(engine.Board(), color),
             'game_id': 'game-7', 'color': color, 'search_target': 0.2,
             'classical_target': 0.1}
            for color in ('w', 'b')
        ]
        truncated = engine.finalize_selfplay_samples(base, None, 'truncated', 0.75)
        self.assertTrue(all(sample['outcome_target'] is None for sample in truncated))
        self.assertTrue(all(sample['target'] == 0.2 for sample in truncated))
        self.assertTrue(all(sample['game_status'] == 'truncated' for sample in truncated))
        self.assertTrue(all(sample['trainable'] for sample in truncated))

        decisive = engine.finalize_selfplay_samples(base, 1.0, 'white_win', 0.75)
        self.assertAlmostEqual(decisive[0]['target'], 0.8)
        self.assertAlmostEqual(decisive[1]['target'], -0.7)
        aborted = engine.finalize_selfplay_samples(base, None, 'aborted', 0.75)
        self.assertTrue(all(not sample['trainable'] for sample in aborted))

        net = SimpleNamespace(
            training_run_id='run', games_trained=1, model_version=3,
            worker_version_counts={}, selfplay_result_counts={}, last_selfplay=None)
        event = engine.ChessNet.record_selfplay_game(
            net, 0, 3, 7, 99, None, 2, 'truncated', 'maximum_plies')
        self.assertFalse(event['completed'])
        self.assertIsNone(event['outcome'])
        self.assertEqual(event['result'], 'truncated')

    def test_tablebase_search_scores_remain_exact_training_targets(self):
        target, source = engine.selfplay_search_target(
            {'source': 'tablebase', 'score': engine.TB_WIN}, 0.125)
        self.assertEqual(source, 'tablebase')
        self.assertGreater(target, 0.999)
        fallback, source = engine.selfplay_search_target(
            {'source': 'tablebase', 'score': None}, 0.125)
        self.assertEqual((fallback, source), (0.125, 'classical_fallback'))

    def test_selfplay_opening_selection_is_reproducible_and_legal(self):
        openings = engine.load_selfplay_openings()
        self.assertGreaterEqual(len(openings), 10)
        first = engine.select_selfplay_opening(12345, openings)
        self.assertEqual(first, engine.select_selfplay_opening(12345, openings))
        selected = {engine.select_selfplay_opening(seed, openings)[0]
                    for seed in range(40)}
        self.assertGreaterEqual(len(selected), 6)
        for seed in range(20):
            _name, moves = engine.select_selfplay_opening(seed, openings)
            board, color = engine.Board(), 'w'
            for uci in moves:
                move = engine._move_uci_to_internal(board, color, uci)
                self.assertIsNotNone(move, (seed, uci))
                board = engine.apply_move(board, *engine.move_parts(move))
                color = 'b' if color == 'w' else 'w'

    def test_quiet_training_filter_detects_tactical_positions(self):
        quiet, color = from_fen('4k3/8/8/8/4P3/8/8/4K3 w - - 0 1')
        tactical, tactical_color = from_fen(
            '4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1')
        self.assertTrue(engine.is_quiet_training_position(quiet, color))
        self.assertFalse(engine.is_quiet_training_position(
            tactical, tactical_color))

    def test_validation_split_keeps_games_together_and_legacy_data_in_training(self):
        fraction = 0.5
        groups = {}
        candidate = 0
        while len(groups) < 2:
            game_id = f'game-{candidate}'
            groups.setdefault(engine.validation_game_split(game_id, fraction, 41), game_id)
            candidate += 1
        self.assertEqual(set(groups), {'train', 'validation'})

        replay = engine.ReplayBuffer()
        encoding = engine.encode_board(engine.Board(), 'w')
        for split_name, game_id in groups.items():
            for ply in range(3):
                replay.push(
                    encoding, 0.1, game_id=game_id, ply=ply,
                    outcome_target=0.0, search_target=0.4,
                    classical_target=0.2, trainable=True)
        replay.push(encoding, -1.0)
        train, validation, excluded = replay.split(fraction, 41)
        train_games = {item.get('game_id') for item in train if isinstance(item, dict)}
        validation_games = {item.get('game_id') for item in validation
                            if isinstance(item, dict)}
        self.assertEqual(train_games, {groups['train']})
        self.assertEqual(validation_games, {groups['validation']})
        self.assertTrue(train_games.isdisjoint(validation_games))
        self.assertEqual(sum(not isinstance(item, dict) for item in train), 1)
        self.assertEqual(excluded, [])

    def test_classical_evaluation_can_bypass_the_network(self):
        engine._CLASSICAL_EVAL_CACHE.clear()
        with patch.object(engine, '_get_net', side_effect=AssertionError('network used')):
            value = engine.evaluate(engine.Board(), 'w', nn_weight_override=0.0)
        self.assertIsInstance(value, int)

    def test_classical_evaluation_cache_reuses_identical_placement(self):
        board = engine.Board()
        engine._CLASSICAL_EVAL_CACHE.clear()
        original = engine._evaluate_uncached
        with patch.object(engine, '_evaluate_uncached', wraps=original) as measured:
            first = engine.evaluate(board, 'w', nn_weight_override=0.0)
            second = engine.evaluate(board.copy(), 'b', nn_weight_override=0.0)
        self.assertEqual(first, second)
        self.assertEqual(measured.call_count, 1)

    def test_runtime_evaluation_contract_includes_post_blend_endgame_term(self):
        board, color = from_fen('7k/8/8/8/8/8/4K3/3Q4 w - - 0 1')
        net = SimpleNamespace(eval_blend=0.5, games_trained=0,
                              predict=lambda _board, _color: 240)
        with patch.object(engine, '_CHESS_NET', net):
            actual, details = engine.evaluate(board, color, return_details=True)
        self.assertEqual(details['contract'], 'runtime_cp_v1')
        self.assertNotEqual(details['post_blend_cp'], 0)
        expected = engine.runtime_evaluation_score(
            details['classical_cp'], details['neural_cp'], details['blend'],
            details['post_blend_cp'], details['forced_cp'])
        self.assertEqual(actual, expected)

    def test_validation_replays_exact_runtime_blend(self):
        replay = engine.ReplayBuffer()
        game_id = next(
            f'runtime-validation-{index}' for index in range(1000)
            if engine.validation_game_split(
                f'runtime-validation-{index}', 0.5, 91) == 'validation')
        target_cp = 110
        replay.push(
            engine.encode_board(engine.Board(), 'b'),
            engine.score_to_training_value(target_cp),
            game_id=game_id, color='b', trainable=True,
            classical_target=engine.score_to_training_value(-100),
            evaluation_contract='runtime_cp_v1', runtime_classical_cp=100,
            runtime_post_blend_cp=20, runtime_forced_cp=None)
        net = SimpleNamespace(
            target_outcome_weight=0.75, eval_blend=0.5,
            predict_training_samples=lambda samples: engine.np.asarray([0.4]))
        report = engine.validation_report(
            net, replay, validation_fraction=0.5, split_seed=91,
            blend_grid=[0.5])
        current = report['current_blend_metrics']
        self.assertEqual(report['exact_runtime_positions'], 1)
        self.assertEqual(report['legacy_approximate_positions'], 0)
        self.assertEqual(current['scope'], 'exact_runtime')
        self.assertAlmostEqual(current['mse'], 0.0)

    def test_evidence_gate_retains_inconclusive_candidate(self):
        import phase4_experiment

        candidate = {
            'evaluated_validation_positions': 2000,
            'best_blend': {'blend': 0.5, 'mse': 0.09},
            'current_blend': 0.5,
            'current_blend_metrics': {'blend': 0.5, 'mse': 0.09},
        }
        baseline = {
            'evaluated_validation_positions': 2000,
            'best_blend': {'blend': 0.25, 'mse': 0.10},
            'current_blend': 0.25,
            'current_blend_metrics': {'blend': 0.25, 'mse': 0.10},
        }
        strong_match = {
            'completed_pairs': 60,
            'candidate_score_95ci_paired': [0.52, 0.61],
            'candidate_checkpoint_sha256': 'candidate',
            'baseline_checkpoint_sha256': 'baseline',
        }
        promoted = phase4_experiment.decide_candidate(
            candidate, baseline, strong_match, 'candidate', 'baseline')
        self.assertEqual(promoted['decision'], 'promote_candidate')
        self.assertEqual(promoted['recommended_eval_blend'], 0.5)

        inconclusive = dict(strong_match, completed_pairs=4,
                            candidate_score_95ci_paired=[0.30, 0.70])
        retained = phase4_experiment.decide_candidate(
            candidate, baseline, inconclusive, 'candidate', 'baseline')
        self.assertEqual(retained['decision'], 'retain_baseline')
        self.assertIsNone(retained['recommended_eval_blend'])
        self.assertGreaterEqual(len(retained['reasons']), 2)

    def test_evidence_gate_rejects_legacy_approximate_blend_validation(self):
        import phase4_experiment

        validation = {
            'evaluation_contract': 'runtime_cp_v1',
            'evaluated_validation_positions': 2000,
            'exact_runtime_positions': 0,
            'best_blend': {'blend': 0.5, 'mse': 0.08},
            'current_blend': 0.5,
            'current_blend_metrics': {'blend': 0.5, 'mse': 0.08,
                                      'scope': 'legacy_approximation'},
        }
        match = {
            'completed_pairs': 100,
            'candidate_score_95ci_paired': [0.51, 0.60],
            'candidate_checkpoint_sha256': 'candidate',
            'baseline_checkpoint_sha256': 'baseline',
        }
        decision = phase4_experiment.decide_candidate(
            validation, validation, match, 'candidate', 'baseline')
        self.assertEqual(decision['decision'], 'retain_baseline')
        self.assertTrue(any('exact runtime positions' in reason
                            for reason in decision['reasons']))


@unittest.skipUnless(engine._TORCH_OK, 'PyTorch required for NNUE parity checks')
class NNUEParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.torch.manual_seed(1)
        cls.net = engine.ChessNet()
        cls.net.load()

    def assert_prediction_matches(self, board):
        for color in ('w', 'b'):
            stm, nstm = engine.nnue_features(board, color)
            with engine.torch.inference_mode():
                si = engine.torch.from_numpy(stm).to(engine._DEVICE)
                ni = engine.torch.from_numpy(nstm).to(engine._DEVICE)
                off = engine.torch.zeros(1, dtype=engine.torch.long, device=engine._DEVICE)
                expected = self.net._nnue(si, off, ni, off).item()
            self.assertAlmostEqual(self.net._predict_value(board, color), expected, delta=2e-6)

    def test_random_moves_and_complete_undo(self):
        board = engine.Board()
        before = snapshot(board)
        self.assert_prediction_matches(board)
        rng = random.Random(73)
        color = 'w'
        stack = []
        for ply in range(80):
            moves = engine.legal_moves(board, color)
            if not moves:
                break
            stack.append(engine.make_move(board, *rng.choice(moves)))
            # Include multiple lazy moves between evaluations.
            if ply % 4 == 0:
                self.assert_prediction_matches(board)
            color = 'b' if color == 'w' else 'w'
        self.assert_prediction_matches(board)
        while stack:
            engine.unmake_move(board, stack.pop())
            self.assert_prediction_matches(board)
        self.assertEqual(snapshot(board), before)

    def test_special_moves_and_board_copies(self):
        for fen, uci in (
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1g1'),
            ('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1', 'e1c1'),
            ('r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1', 'e8g8'),
            ('4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1', 'e5d6'),
            ('4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1', 'e4d3'),
            ('4k3/P7/8/8/8/8/8/4K3 w - - 0 1', 'a7a8n'),
            ('r6k/1P6/8/8/8/8/8/4K3 w - - 0 1', 'b7a8q'),
            ('4k3/8/8/8/8/8/p7/4K3 b - - 0 1', 'a2a1r'),
            ('4k3/8/8/8/8/8/8/4K3 w - - 0 1', 'e1d2'),
        ):
            with self.subTest(uci=uci):
                board, color = from_fen(fen)
                before = snapshot(board)
                self.assert_prediction_matches(board)
                move = move_for(board, color, uci)
                child = engine.apply_move(board, *move)
                self.assert_prediction_matches(child)
                self.assert_prediction_matches(board)
                undo = engine.make_move(board, *move)
                self.assert_prediction_matches(board)
                self.assertEqual(snapshot(board), snapshot(child))
                engine.unmake_move(board, undo)
                self.assert_prediction_matches(board)
                self.assertEqual(snapshot(board), before)

    def test_new_inference_snapshot_invalidates_existing_accumulator(self):
        board = engine.Board()
        self.assert_prediction_matches(board)
        old_state = board._nnue_acc
        self.net._inference = None
        self.assert_prediction_matches(board)
        self.assertIsNot(board._nnue_acc, old_state)

    def test_illegal_move_and_search_timeout_restore_accumulator(self):
        board, color = from_fen('4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1')
        before = snapshot(board)
        self.assert_prediction_matches(board)
        accumulator = board._nnue_acc
        self.assertIsNone(engine.make_move(board, *engine.rc('e5'), *engine.rc('d6'), 'ep'))
        self.assertIs(board._nnue_acc, accumulator)
        engine._TT.clear()
        with patch.object(engine, '_CHESS_NET', self.net), \
             patch.object(engine.time, 'perf_counter', side_effect=[0.0, 2.0]):
            with self.assertRaises(TimeoutError):
                engine.negamax(board, 1, -math.inf, math.inf, color, 1.0)
        self.assertEqual(snapshot(board), before)
        self.assertIs(board._nnue_acc, accumulator)
        self.assert_prediction_matches(board)

    def test_evaluation_uses_actual_side_to_move(self):
        board = engine.Board()
        net = SimpleNamespace(games_trained=200, predict=lambda b, color: 100 if color == 'w' else -100)
        with patch.object(engine, '_CHESS_NET', net):
            self.assertGreater(engine.evaluate(board, 'w'), engine.evaluate(board, 'b'))

    def test_training_and_checkpoint_reload_invalidate_cached_values(self):
        board = engine.Board()
        self.assert_prediction_matches(board)
        previous = self.net._predict_value(board, 'w')
        engine.tt_store(456, 1, 'exact', 123, None)
        self.net.batch_train([(engine.encode_board(board, 'w'), -0.9),
                              (engine.encode_board(board, 'b'), 0.9)])
        self.assertEqual(engine._TT, {})
        self.assert_prediction_matches(board)
        trained = self.net._predict_value(board, 'w')
        self.assertNotAlmostEqual(previous, trained, places=5)
        # Exercise save/load without touching the user's checkpoint.
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(engine, 'WEIGHTS_FILE', directory + '/test_weights.npz'):
                self.net.save()
                with engine.torch.no_grad():
                    self.net._nnue.out.bias.add_(1.0)
                self.assertTrue(self.net.load())
                self.assert_prediction_matches(board)
                self.assertAlmostEqual(self.net._predict_value(board, 'w'), trained, places=6)

    def test_validation_report_uses_only_held_out_games(self):
        replay = engine.ReplayBuffer()
        encoding = engine.encode_board(engine.Board(), 'w')
        validation_id = next(
            f'validation-{index}' for index in range(1000)
            if engine.validation_game_split(f'validation-{index}', 0.5, 73) == 'validation')
        training_id = next(
            f'training-{index}' for index in range(1000)
            if engine.validation_game_split(f'training-{index}', 0.5, 73) == 'train')
        for game_id in (validation_id, training_id):
            for ply in range(2):
                replay.push(
                    encoding, 0.0, game_id=game_id, ply=ply,
                    outcome_target=0.0, search_target=0.25,
                    classical_target=-0.1, trainable=True)
        report = engine.validation_report(
            self.net, replay, validation_fraction=0.5, split_seed=73,
            blend_grid=[0.0, 0.5, 1.0])
        self.assertEqual(report['train_games'], 1)
        self.assertEqual(report['validation_games'], 1)
        self.assertEqual(report['evaluated_validation_positions'], 2)
        self.assertEqual(report['neural']['positions'], 2)
        self.assertEqual([row['blend'] for row in report['blend_candidates']],
                         sorted({0.0, 0.5, 1.0, round(self.net.eval_blend, 6)}))
        self.assertIsNotNone(report['best_blend'])
        self.assertIsNotNone(report['current_blend_metrics'])


if __name__ == '__main__':
    unittest.main()
