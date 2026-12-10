"""Native belief at its memory cap: a step predicted to overflow subsamples
its parents before the (model-scored) step, not after a wasted full step."""
import os
import unittest

import chess

from referee import FowBoard, observation

try:
    import fow_rust
    HAVE = hasattr(fow_rust.CourseStateBelief, 'internal_logw')
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, 'fow_rust with internal_logw needed')
class PredictedOverflow(unittest.TestCase):
    def setUp(self):
        import analysis.obscuro_state_belief as B
        self.B = B
        self.saved = (B._advance_scored, os.environ.get('OBSCURO_BELIEF_SAMPLE'))
        os.environ['OBSCURO_BELIEF_SAMPLE'] = '1'
        self.calls = []
        real = B._advance_scored

        def counting(native, view, own_action):
            self.calls.append((native.size(), own_action))
            return real(native, view, own_action)
        B._advance_scored = counting

    def tearDown(self):
        self.B._advance_scored = self.saved[0]
        if self.saved[1] is None:
            os.environ.pop('OBSCURO_BELIEF_SAMPLE', None)
        else:
            os.environ['OBSCURO_BELIEF_SAMPLE'] = self.saved[1]

    def play(self, cap, moves=('h2h3', 'a7a6', 'g2g3')):   # 20, 20, 393 states uncapped
        board = FowBoard()
        belief = self.B.NativeStateBelief.initial(False, max_states=cap)
        sizes = []
        for move in moves:
            board.push(chess.Move.from_uci(move))
            ours = board.turn == chess.WHITE   # black (us) just moved
            parents = belief.size
            self.calls.clear()
            belief = belief.advance(observation(board, False), own_action=move if ours else None)
            sizes.append((parents, belief.size, list(self.calls)))
        return belief, sizes

    def test_overflowing_step_never_runs_on_the_full_parent_set(self):
        belief, sizes = self.play(100)
        parents, after, calls = sizes[-1]          # white's 2nd move: 20 parents, 393 successors
        self.assertGreater(parents, 12)
        self.assertLessEqual(after, 100)
        self.assertTrue(calls and all(n < parents for n, _ in calls), sizes)
        self.assertEqual(belief.provenance, self.B.SAMPLED_PROVENANCE)

    def test_step_that_fits_is_one_full_step(self):
        belief, sizes = self.play(100000)
        for parents, after, calls in sizes:
            self.assertEqual([n for n, _ in calls], [parents], sizes)
        self.assertNotEqual(belief.provenance, self.B.SAMPLED_PROVENANCE)


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(HAVE and hasattr(fow_rust.CourseStateBelief, 'opponent_queries_after'),
                     'fow_rust with in-place opponent_queries_after needed')
class InPlacePrefetchQueries(unittest.TestCase):
    """CourseStateBelief.opponent_queries_after equals the copy-based queries
    (advance_own_unfiltered(...).opponent_queries) and is heaviest first."""

    def belief(self):
        from analysis.obscuro_state_belief import NativeStateBelief
        board = FowBoard()
        b = NativeStateBelief.initial(False, max_states=100000)
        for move in ('h2h3', 'a7a6', 'g2g3', 'b7b6', 'a2a3'):
            board.push(chess.Move.from_uci(move))
            ours = board.turn == chess.WHITE
            b = b.advance(observation(board, False), own_action=move if ours else None)
        return b, board

    def test_same_queries_as_the_copy(self):
        b, board = self.belief()           # black to move, 5056 states
        native = b._native
        for move in ('c7c6', 'g8f6', 'e7e5'):
            rows, old = native.advance_own_unfiltered(move).opponent_queries(8, None)
            new = native.opponent_queries_after(move, 8, native.size())
            key = lambda q: (tuple(q[0]), tuple(q[1]), tuple(q[2]))
            self.assertEqual(sorted(map(key, new)), sorted(map(key, old)), move)
            self.assertEqual(len(new), len(set(map(key, new))))

    def test_top_takes_the_heaviest_states_first(self):
        import numpy as np
        b, board = self.belief()
        native = b._native
        # Weight states with a fake model on the next opponent step.
        board.push(chess.Move.from_uci('c7c6'))
        nxt = native.advance(observation(board, False), 'c7c6')
        rows, queries = nxt.opponent_queries(8, None)
        logp = [[-0.1 * k for k in range(len(q[2]))] for q in queries]
        board.push(chess.Move.from_uci('b2b3'))
        weighted = nxt.advance(observation(board, False), None, rows, [q[2] for q in queries], logp)
        if weighted in ('limit', 'empty'):
            self.skipTest('no weighted belief')
        logw = np.asarray(weighted.internal_logw())
        top = weighted.opponent_queries_after('g8f6', 8, 5)
        self.assertLessEqual(len(top), 5)
        full = weighted.opponent_queries_after('g8f6', 8, weighted.size())
        key = lambda q: (tuple(q[0]), tuple(q[1]), tuple(q[2]))
        # The heaviest state's query comes first in both.
        self.assertEqual(key(top[0]), key(full[0]))
        self.assertGreater(logw.max(), logw.min())


@unittest.skipUnless(HAVE and hasattr(fow_rust.CourseStateBelief, 'filter'), 'fow_rust with filter needed')
class PreparedOwnMove(unittest.TestCase):
    """prepare_own (our move on every state while the opponent thinks) then
    advance filters by the view: same belief as the plain step."""

    def test_filter_equals_the_step(self):
        from analysis.obscuro_state_belief import NativeStateBelief
        board = FowBoard()
        plain = NativeStateBelief.initial(False, max_states=100000)
        prepared = NativeStateBelief.initial(False, max_states=100000)
        used = NativeStateBelief.own_filtered
        for move in ('h2h3', 'a7a6', 'g2g3', 'b7b6', 'a2a3', 'c7c5', 'b2b4', 'c5b4'):
            board.push(chess.Move.from_uci(move))
            ours = board.turn == chess.WHITE   # black's view: we just moved
            view = observation(board, False)
            if ours:
                self.assertIsNotNone(prepared.prepare_own(move))
            plain = plain.advance(view, own_action=move if ours else None)
            prepared = prepared.advance(view, own_action=move if ours else None)
            self.assertEqual(prepared.size, plain.size, move)
            self.assertEqual([prepared.record(i) for i in range(prepared.size)],
                             [plain.record(i) for i in range(plain.size)], move)
        self.assertEqual(NativeStateBelief.own_filtered - used, 4)

    def test_other_move_is_a_plain_step(self):
        from analysis.obscuro_state_belief import NativeStateBelief
        board = FowBoard()
        b = NativeStateBelief.initial(False, max_states=100000)
        board.push(chess.Move.from_uci('e2e4'))
        b = b.advance(observation(board, False))
        b.prepare_own('e7e5')
        used = NativeStateBelief.own_filtered
        board.push(chess.Move.from_uci('d7d5'))
        b = b.advance(observation(board, False), own_action='d7d5')
        self.assertEqual(NativeStateBelief.own_filtered, used)
        self.assertGreater(b.size, 0)


@unittest.skipUnless(HAVE, 'fow_rust needed')
class IndexOfFenTies(unittest.TestCase):
    """index_of finds every state when one FEN has several repetition sets
    (white's unseen knight shuffles back to the start position)."""

    def test_every_state_found(self):
        from analysis.obscuro_state_belief import NativeStateBelief, relevant_positions
        board = FowBoard()
        b = NativeStateBelief.initial(False, max_states=100000)
        for move in ('g1f3', 'g8f6', 'f3g1', 'f6g8', 'b1c3', 'b8c6', 'c3b1', 'c6b8'):
            board.push(chess.Move.from_uci(move))
            ours = board.turn == chess.WHITE
            b = b.advance(observation(board, False), own_action=move if ours else None)
        records = [b.record(i) for i in range(b.size)]
        fens = [r.fen for r in records]
        self.assertGreater(len(fens) - len(set(fens)), 0)   # FEN ties exist
        for i, r in enumerate(records):
            self.assertEqual(b._native.index_of(r.fen, list(relevant_positions(r))), i)
