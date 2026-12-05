"""Feasible-state projection preserves canonical support and draw state."""
from dataclasses import replace
from collections import Counter
import unittest

from analysis.obscuro_chess_game import ExactBelief, ResourceLimit
from analysis.obscuro_state_belief import ExactStateBelief, course_state_key, relevant_positions
from referee import FowBoard, observation, position_key, outcome
from analysis.obscuro_state_belief import _observation_filter, _visible_mask, _state_observation, _board_fen


class StateBeliefTests(unittest.TestCase):
    def test_exact_default_has_no_state_cap(self):
        old = ExactStateBelief.initial(False)
        self.assertIsNone(old.max_states)
        b = FowBoard(); b.push_uci('a2a3')
        child = old.advance(observation(b, False))
        self.assertIsNone(child.max_states)
        self.assertGreater(len(child.histories), 1)

    def test_bitboard_visibility_matches_referee_across_played_positions(self):
        import random
        from referee import fow_moves
        rng = random.Random(91)
        for _ in range(20):
            b = FowBoard()
            for _ in range(35):
                self.assertEqual(_board_fen(b), b.board_fen())
                key = position_key(b, board_fen=_board_fen(b))
                self.assertEqual(key, position_key(b))
                self.assertEqual(outcome(b, Counter({key: 1}), key=key), outcome(b, Counter({key: 1})))
                for side in (True, False):
                    view = observation(b, side)
                    mask = sum(1 << sq for sq, symbol in enumerate(view) if symbol != '?')
                    self.assertEqual(_visible_mask(b, side), mask)
                    self.assertEqual(_state_observation(b, side), view)
                moves = fow_moves(b)
                if not moves or b.king(True) is None or b.king(False) is None:
                    break
                b.push(rng.choice(moves))

    def test_fast_filter_matches_referee_including_castling_ep_and_promotion(self):
        from referee import fow_moves
        for fen in (FowBoard().fen(),
                    'r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1',
                    '4k3/P7/8/8/8/8/7p/4K3 w - - 0 1'):
            board = FowBoard(fen)
            children = []
            for move in fow_moves(board):
                child = board.copy(stack=False)
                child.push(move)
                children.append(child)
            for side in (True, False):
                for target in children:
                    view = observation(target, side)
                    self.assertEqual(_state_observation(target, side), view)
                    matches = _observation_filter(view, side)
                    for child in children:
                        before = child.fen(en_passant='fen')
                        self.assertEqual(matches(child), observation(child, side) == view)
                        self.assertEqual(child.fen(en_passant='fen'), before)

    def test_projection_matches_full_history_support_across_hidden_transposition(self):
        board = FowBoard()
        full = ExactBelief.initial(True, max_histories=50000)
        states = ExactStateBelief.initial(True, max_states=50000)
        for uci in ('a2a3', 'b7b6', 'a3a4', 'g7g6'):
            own = board.turn
            board.push_uci(uci)
            view = observation(board, True)
            kwargs = dict(own_action=uci) if own else {}
            full, states = full.advance(view, **kwargs), states.advance(view, **kwargs)
            self.assertEqual({course_state_key(h) for h in full.histories},
                             {course_state_key(h) for h in states.histories})
        self.assertLess(len(states.histories), len(full.histories))
        self.assertIn('course-states', states.exactness)

    def test_zeroing_move_discards_only_unreturnable_repetition_prefix(self):
        h = ExactBelief.initial(True).histories[0]
        b = FowBoard();b.push_uci('e2e4')
        child = ExactBelief.initial(True).advance(observation(b, True), own_action='e2e4').histories[0]
        extra = replace(child, positions=h.positions+child.positions)
        self.assertEqual(course_state_key(child), course_state_key(extra))
        self.assertEqual(relevant_positions(child), (position_key(b),))

    def test_filtered_successors_pass_full_constructor_validation_for_both_sides(self):
        for side in (True, False):
            b = FowBoard()
            states = ExactStateBelief.initial(side)
            full = ExactBelief.initial(side, max_histories=50000)
            for uci in ('e2e4', 'd7d5', 'e4d5', 'd8d5'):
                own = b.turn == side
                b.push_uci(uci)
                view = observation(b, side)
                kwargs = dict(own_action=uci) if own else {}
                states = states.advance(view, **kwargs)
                full = full.advance(view, **kwargs)
                validated = ExactStateBelief(side, states.histories, states.max_states, states.provenance)
                self.assertEqual(states, validated)
                self.assertEqual({course_state_key(h) for h in states.histories},
                                 {course_state_key(h) for h in full.histories})

    def test_terminal_successor_keeps_public_evidence_when_explicitly_requested(self):
        from analysis.obscuro_chess_game import ChessHistory, InconsistentObservation
        from analysis.obscuro_reuse import PrivateHistory
        b = FowBoard('k3r3/8/8/8/8/8/8/4K3 w - - 0 1')
        private = tuple(PrivateHistory().observe(observation(b, side)) for side in (True, False))
        record = ChessHistory('fixture', b.fen(en_passant='fen'), private, (position_key(b),))
        states = ExactStateBelief(True, (record,), None)
        full = ExactBelief(True, (record,), 100)
        b.push_uci('e1e2'); view = observation(b, True)
        with self.assertRaises(InconsistentObservation):
            states.advance(view, own_action='e1e2')
        result = states.advance(view, own_action='e1e2', ongoing=False)
        expected = full.advance(view, own_action='e1e2', ongoing=False)
        self.assertEqual(result.histories, expected.histories)
        self.assertEqual(result, ExactStateBelief(True, result.histories, None))

    def test_current_reversible_repetition_count_is_not_merged(self):
        h = ExactBelief.initial(True).histories[0]
        b = h.board();b.halfmove_clock=8
        a = replace(h, fen=b.fen(en_passant='fen'), positions=h.positions*2)
        c = replace(a, positions=h.positions*3)
        self.assertNotEqual(course_state_key(a), course_state_key(c))
        self.assertIsNone(outcome(a.board(), Counter(a.positions)))
        self.assertEqual(outcome(c.board(), Counter(c.positions))[1], 'Threefold repetition')

    def test_resource_bound_raises_without_replacing_old_support(self):
        old = ExactStateBelief.initial(False, max_states=1)
        b = FowBoard();b.push_uci('a2a3')
        with self.assertRaises(ResourceLimit):
            old.advance(observation(b, False))
        self.assertEqual(len(old.histories), 1)


    def _differential(self, side, moves, max_states):
        """Fast advance equals the reference loop at every step, or both raise."""
        fast = ref = ExactStateBelief.initial(side, max_states=max_states)
        board, steps = FowBoard(), 0
        for uci in moves:
            if outcome(board, Counter()) is not None:
                break
            own = board.turn == side
            board.push_uci(uci)
            view = observation(board, side)
            kwargs = dict(own_action=uci) if own else {}
            try:
                expected = ref.advance_reference(view, **kwargs)
            except ResourceLimit:
                with self.assertRaises(ResourceLimit):
                    fast.advance(view, **kwargs)
                return steps
            fast, ref = fast.advance(view, **kwargs), expected
            self.assertEqual(fast, ref)
            self.assertEqual(fast.state_keys, tuple(course_state_key(h) for h in ref.histories))
            steps += 1
        return steps

    def test_fast_advance_matches_reference_on_random_games(self):
        import random
        for seed in range(4):
            rng, board, moves = random.Random(seed), FowBoard(), []
            for _ in range(14):
                legal = sorted(m.uci() for m in board.generate_pseudo_legal_moves())
                if not legal or outcome(board, Counter()) is not None:
                    break
                moves.append(rng.choice(legal))
                board.push_uci(moves[-1])
            for side in (True, False):
                with self.subTest(seed=seed, side=side):
                    self.assertGreater(self._differential(side, moves, 600), 2)

    def test_fast_advance_matches_reference_through_castling_and_repetition(self):
        # Kingside castling for both sides, then knight shuffles that repeat.
        moves = ['g1f3', 'g8f6', 'e2e3', 'e7e6', 'f1e2', 'f8e7', 'e1g1', 'e8g8',
                 'b1c3', 'b8c6', 'c3b1', 'c6b8', 'b1c3', 'b8c6']
        for side in (True, False):
            with self.subTest(side=side):
                self._differential(side, moves, 600)

    def test_fast_advance_rejects_inconsistent_own_action_like_reference(self):
        belief = ExactStateBelief.initial(True)
        b = FowBoard(); b.push_uci('e2e4')
        with self.assertRaises(ValueError):
            belief.advance(observation(b, True))
        with self.assertRaises(ValueError):
            belief.advance(observation(b, True), own_action='e2e5')


if __name__ == '__main__':unittest.main()
