"""Native course-state belief equals the Python ExactStateBelief exactly."""
from collections import Counter
import random
import unittest

import chess
import fow_rust

from analysis.obscuro_chess_game import ResourceLimit
from analysis.obscuro_state_belief import ExactStateBelief, NativeStateBelief
from referee import FowBoard, fow_moves, observation, outcome, position_key


def random_game(seed, plies):
    rng, board, path = random.Random(seed), FowBoard(), []
    reps = Counter({position_key(board): 1})
    for _ in range(plies):
        if outcome(board, reps):
            break
        move = rng.choice(sorted(fow_moves(board), key=lambda m: m.uci()))
        board.push(move)
        reps[position_key(board)] += 1
        path.append(move.uci())
    return path


class NativeBeliefTests(unittest.TestCase):
    def test_referee_primitives_match_python_chess(self):
        """FEN, both observations, position key, FoW moves and terminal status."""
        seen = Counter()
        for seed in range(80):
            path = random_game(seed, 300)
            board, reps = FowBoard(), Counter()
            native = fow_rust.course_replay(path)
            for i, row in enumerate(native):
                if i:
                    move = chess.Move.from_uci(path[i-1])
                    seen['castle'] += board.is_castling(move)
                    seen['ep'] += board.is_en_passant(move)
                    seen['promo'] += bool(move.promotion)
                    board.push(move)
                reps[position_key(board)] += 1
                expected = (board.fen(en_passant='fen'), observation(board, True), observation(board, False),
                            repr(position_key(board)), sorted(m.uci() for m in fow_moves(board)),
                            outcome(board, reps) is not None)
                self.assertEqual(expected, (*row[:4], list(row[4]), row[5]), (seed, i))
        self.assertTrue(seen['castle'] and seen['ep'] and seen['promo'], seen)

    def test_threefold_repetition_is_terminal_at_the_same_ply(self):
        shuffle = ['g1f3', 'g8f6', 'f3g1', 'f6g8'] * 2 + ['g1f3']
        board, reps, expected = FowBoard(), Counter(), []
        for i in range(len(shuffle)+1):
            if i:
                board.push_uci(shuffle[i-1])
            reps[position_key(board)] += 1
            expected.append(outcome(board, reps) is not None)
        self.assertEqual(expected, [False]*8 + [True, True])  # start recurs at plies 0, 4, 8
        self.assertEqual([r[5] for r in fow_rust.course_replay(shuffle)], expected)

    def _lockstep(self, side, moves, max_states, rng_seed=0):
        """Advance both beliefs together; compare support, records and sampling."""
        python = ExactStateBelief.initial(side, max_states=max_states)
        native = NativeStateBelief.initial(side, max_states=max_states)
        board, steps = FowBoard(), 0
        for uci in moves:
            if outcome(board, Counter()) is not None:
                break
            own = board.turn == side
            board.push_uci(uci)
            view = observation(board, side)
            kwargs = dict(own_action=uci) if own else {}
            try:
                expected = python.advance(view, **kwargs)
            except ResourceLimit:
                with self.assertRaises(ResourceLimit):
                    native.advance(view, **kwargs)
                return steps
            python, native = expected, native.advance(view, **kwargs)
            self.assertEqual(python.histories, native.histories)
            self.assertEqual(python.current_private, native.current_private)
            represented = python.histories[::3]
            for seed in range(2):
                a = python.sample_roots(random.Random(rng_seed+seed), 7, represented)
                b = native.sample_roots(random.Random(rng_seed+seed), 7, represented)
                self.assertEqual(a, b)
            steps += 1
        return steps

    def test_belief_matches_python_on_random_games(self):
        for seed in range(6):
            moves = random_game(100+seed, 16)
            for side in (True, False):
                with self.subTest(seed=seed, side=side):
                    self.assertGreater(self._lockstep(side, moves, 1500, seed), 2)

    def test_belief_matches_python_through_castling_and_repetition(self):
        moves = ['g1f3', 'g8f6', 'e2e3', 'e7e6', 'f1e2', 'f8e7', 'e1g1', 'e8g8',
                 'b1c3', 'b8c6', 'c3b1', 'c6b8', 'b1c3', 'b8c6']
        for side in (True, False):
            with self.subTest(side=side):
                self._lockstep(side, moves, 1500)

    def test_limit_and_own_action_errors_leave_belief_intact(self):
        belief = NativeStateBelief.initial(False, max_states=1)
        board = FowBoard(); board.push_uci('a2a3')
        with self.assertRaises(ResourceLimit):
            belief.advance(observation(board, False))
        self.assertEqual(belief.size, 1)
        white = NativeStateBelief.initial(True)
        board = FowBoard(); board.push_uci('e2e4')
        with self.assertRaises(ValueError):
            white.advance(observation(board, True))
        with self.assertRaises(ValueError):
            white.advance(observation(board, True), own_action='e2e5')
        self.assertEqual(white.advance(observation(board, True), own_action='e2e4').size, 1)


if __name__ == '__main__':
    unittest.main()


class SampledBeliefOnCapTests(unittest.TestCase):
    """Arena opt-in: over the state cap, advance a random parent subset."""

    def setUp(self):
        import os
        self._old = os.environ.get('OBSCURO_BELIEF_SAMPLE')
        os.environ['OBSCURO_BELIEF_SAMPLE'] = '1'

    def tearDown(self):
        import os
        if self._old is None:
            os.environ.pop('OBSCURO_BELIEF_SAMPLE', None)
        else:
            os.environ['OBSCURO_BELIEF_SAMPLE'] = self._old

    def test_capped_belief_stays_consistent_and_bounded(self):
        from analysis.obscuro_state_belief import SAMPLED_PROVENANCE
        sampled, cap = 0, 3000
        for seed in range(6):
            path = random_game(seed, 40)
            for side in (True, False):
                board, belief = FowBoard(), NativeStateBelief.initial(side, max_states=cap)
                reps = Counter({position_key(board): 1})
                for uci in path:
                    own = board.turn == side
                    board.push_uci(uci)
                    reps[position_key(board)] += 1
                    if outcome(board, reps):
                        break
                    view = observation(board, side)
                    belief = belief.advance(view, own_action=uci if own else None)
                    self.assertLessEqual(belief.size, cap)
                    for i in range(min(belief.size, 20)):  # kept states explain the view
                        self.assertEqual(observation(FowBoard(belief.record(i).fen), side), view)
                    sampled += belief.provenance == SAMPLED_PROVENANCE
        self.assertGreater(sampled, 0)

    def test_exact_replay_recovers_the_exact_belief(self):
        path = random_game(2, 40)  # overflows by ply 13, exact set then has 39 states
        board, exact = FowBoard(), NativeStateBelief.initial(True, max_states=10**6)
        capped = NativeStateBelief.initial(True, max_states=3000)
        for uci in path[:13]:
            own = board.turn
            board.push_uci(uci)
            view = observation(board, True)
            exact = exact.advance(view, own_action=uci if own else None)
            capped = capped.advance(view, own_action=uci if own else None)
        self.assertIsNotNone(capped.anchor)
        self.assertLess(capped.size, exact.size)
        replayed = NativeStateBelief._exact_replay(capped.anchor, capped.trail)
        self.assertEqual(replayed.size(), exact.size)


class BeliefRepairTests(unittest.TestCase):
    """Particle repair: after every kept state is contradicted, the successors
    are edited to match the current observation instead of failing."""

    def _run(self, seed, repair):
        import os
        from analysis.obscuro_chess_game import InconsistentObservation
        from analysis.obscuro_state_belief import REPAIRED_PROVENANCE
        old = os.environ.get('OBSCURO_BELIEF_REPAIR')
        os.environ['OBSCURO_BELIEF_REPAIR'] = '1' if repair else '0'
        try:
            side, rng = seed % 2 == 0, random.Random(seed)
            moves = random_game(300 + seed, 40)
            belief = NativeStateBelief.initial(side, max_states=5000)
            board, repaired = FowBoard(), 0
            for uci in moves:
                own = board.turn == side
                board.push_uci(uci)
                if outcome(board, Counter()) is not None:
                    break  # observations are sent only while play is ongoing
                view = observation(board, side)
                # Keep one random state: usually not the true one, so the
                # belief soon has no state consistent with the observations.
                kept = NativeStateBelief(side, belief._native.subsample([rng.randrange(belief.size)]),
                                         belief.current_private, belief.max_states, belief.provenance)
                try:
                    belief = kept.advance(view, own_action=uci if own else None)
                except InconsistentObservation:
                    return None
                except ValueError:
                    break  # own move illegal in the kept state: rerun with another
                if belief.provenance == REPAIRED_PROVENANCE:
                    repaired += 1
                self.assertEqual(belief.current_observation, view)
                for i in range(belief.size):
                    record = belief.record(i)
                    b = FowBoard(record.fen)
                    self.assertEqual(observation(b, side), view)
                    self.assertIsNone(outcome(b, Counter()))
                    self.assertEqual(record.private[1].events[-1].value, observation(b, not side))
            return repaired
        finally:
            if old is None:
                os.environ.pop('OBSCURO_BELIEF_REPAIR', None)
            else:
                os.environ['OBSCURO_BELIEF_REPAIR'] = old

    def test_repair_matches_view_where_plain_advance_fails(self):
        repaired = failed = 0
        for seed in range(12):
            plain = self._run(seed, repair=False)
            failed += plain is None
            if plain is None:
                count = self._run(seed, repair=True)
                self.assertIsNotNone(count)
                repaired += count
        self.assertGreater(failed, 0)
        self.assertGreater(repaired, 0)
