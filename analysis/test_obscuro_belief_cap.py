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
