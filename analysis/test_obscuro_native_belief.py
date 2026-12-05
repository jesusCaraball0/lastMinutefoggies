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
