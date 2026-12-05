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


class SolverFastPathEquivalence(unittest.TestCase):
    def _search(self, side):
        import hashlib
        from fractions import Fraction as F
        from analysis.obscuro_incremental_live import IncrementalChessSession
        from analysis.obscuro_growing import NativeGrowingSearch, ChessExpander
        from analysis.obscuro_resolve import SharedContinuation
        from analysis.obscuro_state_belief import ExactStateBelief
        from referee import FowBoard, observation
        def evaluator(board, colour):
            digest = hashlib.sha256((board.fen() + str(colour)).encode()).digest()
            return F(digest[0] - 128, 256)
        board = FowBoard(); belief = ExactStateBelief.initial(side)
        if not side:
            board.push_uci('e2e4'); belief = belief.advance(observation(board, side))
        session = IncrementalChessSession(evaluator=evaluator, seed=5, max_nodes=100000)
        partial, groups, current, records, _, _ = session._prepare(belief, random.Random(5))
        native = NativeGrowingSearch(SharedContinuation(partial.snapshot, groups), partial.boundary_actors,
                                     ChessExpander(records, evaluator, side), seed=5, max_nodes=100000)
        native.expand_history(current[0], initial=True)
        return native

    def test_incremental_mark_seen_matches_full_traversal(self):
        for side in (True, False):
            s = self._search(side)
            original = s._mark_seen
            checks = []
            def both(player, weights, policy):
                full = set(s.new)
                saved, s.new = s.new, full
                s._mark_seen_full(player, weights, policy)
                s.new = saved
                original(player, weights, policy)
                self.assertEqual(s.new, full)
                checks.append(len(full))
            s._mark_seen = both
            for _ in range(40):
                s.step()
                s.expand_next()
            self.assertEqual(len(checks), 80)

    def test_vector_root_optimizers_match_reference_prm_plus(self):
        from analysis.obscuro_growing import _VectorRootRMs
        from analysis.obscuro_native_adapter import _PredictiveRM
        rng = random.Random(7)
        n = 9
        vector = _VectorRootRMs(n)
        resolve = [_PredictiveRM(('exit', 'play')) for _ in range(n)]
        maxmargin = _PredictiveRM(tuple('J%d' % i for i in range(n)))
        for _ in range(300):
            margins = [rng.uniform(-1, 1) for _ in range(n)]
            vector.update(margins)
            maxmargin.update(margins)
            for rm, m in zip(resolve, margins):
                rm.update((0.0, m))
            for e, rm in zip(vector.enter(), resolve):
                self.assertAlmostEqual(float(e), rm.policy_float()[1], places=12)
            for a, b in zip(vector.maxmargin(), maxmargin.policy_float()):
                self.assertAlmostEqual(float(a), b, places=12)
