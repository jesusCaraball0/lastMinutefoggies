"""Pinned evaluator settings and explicit FoW fallback regressions."""
from fractions import Fraction
import math
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch
import chess
from referee import FowBoard
from analysis.obscuro_chess_eval import ChessEvaluator


class FakeEngine:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._engine = type('UCI', (), dict(id=dict(name='Stockfish 14'), configure=lambda self, options:None))()
        self.fallback_count = 0
        self.calls = 0
    def evaluate_children(self, board, side):
        self.calls += 1
        return {m: .25 for m in chess.Board(board.fen(en_passant='fen')).legal_moves}
    def evaluate(self, board, side):
        return .125
    def close(self):
        pass


class EvaluatorTests(unittest.TestCase):
    def make(self, fallback='error'):
        with patch('analysis.obscuro_chess_eval.StockfishLeafEval', FakeEngine), patch('analysis.obscuro_chess_eval.NETWORK_SHA256', hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            return ChessEvaluator(__file__, fallback=fallback, network=__file__)

    def test_parent_multipv_cached_with_paper_scale(self):
        e = self.make()
        self.assertEqual(e._eval.kwargs['tanh_scale_cp'], 600)
        self.assertTrue(e._eval.kwargs['use_lean'])  # byte-identical lean UCI client (perf fix 4)
        a = e.children(FowBoard(), True)
        self.assertEqual(len(a), 20)
        self.assertEqual(set(a.values()), {Fraction(1, 4)})
        a.clear()
        self.assertEqual(len(e.children(FowBoard(), True)), 20)
        self.assertEqual(e._eval.calls, 1)

    def test_nonterminal_fow_castle_uses_same_stockfish_not_material(self):
        b = FowBoard('4k3/8/8/8/8/8/5r2/4K2R w K - 0 1')
        e = self.make()
        values = e.children(b, True)
        self.assertEqual(values['e1g1'], Fraction(1,8))
        self.assertEqual(e.castling_child_queries, 1)
        self.assertEqual(e.fallback_count, 0)

    def test_referee_terminal_child_needs_no_stockfish_or_material_score(self):
        b = FowBoard('4r2k/8/8/8/8/8/8/4K3 w - - 0 1')
        e = self.make()
        scores = e.children(b, True)
        self.assertEqual(scores['e1e2'], -1)
        self.assertEqual(e.fallback_count, 0)


if __name__ == '__main__':
    unittest.main()
