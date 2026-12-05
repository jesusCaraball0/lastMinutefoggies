"""Equivalence checks for performance fast paths against the reference code."""
import random
import unittest

from analysis.obscuro_chess_game import ExactBelief, _advance_history
from analysis.obscuro_growing import _child_histories
from referee import fow_moves, outcome
from collections import Counter


class ChildHistoryEquivalence(unittest.TestCase):
    def test_fast_children_match_reference_advance_on_random_playouts(self):
        rng = random.Random(20261205)
        checked = 0
        for perspective in (True, False):
            for trial in range(12):
                record = ExactBelief.initial(perspective).histories[0]
                for ply in range(rng.randrange(0, 60)):
                    board = record.board()
                    if outcome(board, Counter(record.positions)) is not None:
                        break
                    fast = _child_histories(record, perspective)
                    actions = sorted(m.uci() for m in fow_moves(board))
                    self.assertEqual([a for a, *_ in fast], actions)
                    for action, child, child_board, result in fast:
                        ref = _advance_history(record, action, perspective)
                        self.assertEqual((child.history, child.fen, child.private, child.positions),
                                         (ref.history, ref.fen, ref.private, ref.positions))
                        self.assertEqual(result, outcome(ref.board(), Counter(ref.positions)))
                        self.assertEqual(child_board.fen(en_passant='fen'), ref.fen)
                        checked += 1
                    record = rng.choice(fast)[1]
        self.assertGreater(checked, 5000)


if __name__ == '__main__':
    unittest.main()
