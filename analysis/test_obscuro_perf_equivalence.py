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

    def test_native_pass_conditional_values_match_python_reference(self):
        for side in (True, False):
            s = self._search(side)
            for _ in range(30):
                s.step()
                s.expand_next()
            compared = 0
            for _ in range(3):
                s._cache = None
                s._fpolicy = None
                reference = s._conditional()[1]
                weights = s.root_weights_float()
                s.engine.equilibrium_pass_frozen(list(s.roots), True, True, weights)
                for (player, info), row in reference.items():
                    if player != 0:
                        continue
                    labels = s.actions[(player, info)]
                    native = s.engine.conditional_values(s.infosets[(player, info)], list(range(len(labels))))
                    self.assertIsNotNone(native)
                    for a, v in zip(labels, native):
                        self.assertAlmostEqual(v, float(row[a]), places=9)
                    compared += 1
                s.step()
            self.assertGreater(compared, 3)


class NativeLeafValueRegression(unittest.TestCase):
    def test_unexpanded_children_carry_their_evaluator_value_into_the_native_solver(self):
        s = SolverFastPathEquivalence()._search(True)
        edges = s.nodes['start'].edges
        native = s.engine.root_node_values([s.node_ids[e.child] for e in edges], True)
        expected = [float(s.nodes[e.child].value_us) for e in edges]
        self.assertTrue(any(v != 0 for v in expected))
        for a, b in zip(native, expected):
            self.assertAlmostEqual(a, b, places=12)


class TrustedPassEquivalence(unittest.TestCase):
    def test_trusted_and_checked_frozen_passes_update_identically(self):
        a = SolverFastPathEquivalence()._search(True)
        b = SolverFastPathEquivalence()._search(True)
        for _ in range(25):
            a.step(); a.expand_next()
            b.step(); b.expand_next()
        self.assertEqual(a.nodecount, b.nodecount)
        for _ in range(5):
            w = a.root_weights_float()
            for player in (True, False):
                weights = w if player else [1.0]*len(a.roots)
                va = a.engine.equilibrium_pass_frozen(list(a.roots), True, player, weights)
                vb = b.engine.equilibrium_pass_frozen_trusted(list(b.roots), True, player, weights)
                self.assertEqual(va, vb)
        for key, labels in a.actions.items():
            keys = list(range(len(labels)))
            ia, ib = a.infosets[key], b.infosets[key]
            self.assertEqual(a.engine.current_strategy(ia, keys), b.engine.current_strategy(ib, keys))
            self.assertEqual([a.engine.regret_get(ia, k) for k in keys], [b.engine.regret_get(ib, k) for k in keys])
            self.assertEqual(a.engine.conditional_values(ia, keys), b.engine.conditional_values(ib, keys))


def test_native_children_match_python_chess_and_referee():
    """fow_rust.obscuro_children vs python-chess push + referee rules/observations."""
    import random
    import chess
    from referee import FowBoard, fow_moves, observation, position_key
    from analysis.obscuro_growing import _native_children
    assert _native_children is not None

    def fen_of(b):
        ep = chess.SQUARE_NAMES[b.ep_square] if b.ep_square is not None else '-'
        return '%s %s %s %s %d %d' % (b.board_fen(), 'w' if b.turn else 'b', b.castling_xfen(),
                                      ep, b.halfmove_clock, b.fullmove_number)

    def reference(fen):
        parent, out = FowBoard(fen), []
        for m in sorted(fow_moves(parent), key=lambda m: m.uci()):
            b = parent.copy(stack=False)
            b.push(m)
            key = position_key(b)
            k = b.king(not b.turn)
            out.append((m.uci(), fen_of(b), b.board_fen(), b.turn, key[2], key[3],
                        observation(b, True), observation(b, False),
                        k is None or b.is_attacked_by(b.turn, k), b.halfmove_clock,
                        next(b.generate_pseudo_legal_moves(), None) is not None))
        return out

    rng, compared = random.Random(7), 0
    for _ in range(40):
        b = FowBoard()
        for _ in range(200):
            fen = fen_of(b)
            assert [tuple(x) for x in _native_children(fen)] == reference(fen), fen
            compared += 1
            k = b.king(not b.turn)
            moves = fow_moves(b)
            if k is None or b.is_attacked_by(b.turn, k) or not moves:
                break
            special = [m for m in moves if b.is_castling(m) or b.piece_type_at(m.from_square) == chess.PAWN]
            m = rng.choice(special if special and rng.random() < 0.5 else moves)
            b = FowBoard(fen)
            b.push(m)
    assert compared > 1000


def test_native_child_histories_match_python_path():
    from analysis.obscuro_growing import _child_histories, _child_histories_py
    from analysis.obscuro_chess_game import _infoset
    import chess
    from referee import FowBoard, position_key
    from analysis.obscuro_chess_game import ChessHistory
    from analysis.obscuro_reuse import PrivateHistory
    for fen in ('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
                'r3k2r/ppp2ppp/8/3pP3/8/8/PPP2PPP/R3K2R w KQkq d6 0 9',
                'r3k2r/pPp2ppp/8/8/8/8/PP3PpP/R3K2R b KQkq - 3 20'):
        for perspective in (True, False):
            rec = ChessHistory('root', fen, (PrivateHistory(), PrivateHistory()),
                               (position_key(FowBoard(fen)),))
            fast, slow = _child_histories(rec, perspective), _child_histories_py(rec, perspective)
            assert [(a, c, r) for a, c, _, r in fast] == [(a, c, r) for a, c, _, r in slow]
            for (_, c, b, _), (_, _, b2, _) in zip(fast, slow):
                assert b.turn == b2.turn and b.fen(en_passant='fen') == b2.fen(en_passant='fen')
                for p in (0, 1):
                    assert _infoset(p, c.private[p]) == _infoset(p, PrivateHistory(c.private[p].events))


class TrustedSnapshotEquivalence(unittest.TestCase):
    _search = SolverFastPathEquivalence._search

    def test_trusted_snapshot_float_evaluation_matches_exact(self):
        from analysis.obscuro_partial import _evaluate_partial, evaluate_partial
        for side in (True, False):
            s = self._search(side)
            for _ in range(40):
                s.step()
                s.expand_next()
            strict = s.snapshot()
            s.strict = False
            trusted = s.snapshot()
            self.assertTrue(trusted.snapshot.__dict__.get('_trusted'))
            self.assertEqual(trusted.snapshot.forest.nodes, strict.snapshot.forest.nodes)
            self.assertEqual(trusted.snapshot.policies, strict.snapshot.policies)
            self.assertEqual(trusted.snapshot.root_weights, strict.snapshot.root_weights)
            self.assertEqual(trusted.snapshot.evidence, strict.snapshot.evidence)
            exact, fast = _evaluate_partial(strict), evaluate_partial(trusted)
            self.assertIs(evaluate_partial(trusted), fast)  # memoized
            self.assertAlmostEqual(float(exact.root_value_us), float(fast.root_value_us), places=9)
            for a, b in zip(exact.nodes, fast.nodes):
                self.assertEqual(a.history, b.history)
                self.assertAlmostEqual(float(a.value_us), float(b.value_us), places=9)
                for x, y in ((a.reach.chance, b.reach.chance), (a.reach.us, b.reach.us),
                             (a.reach.opponent, b.reach.opponent)):
                    self.assertAlmostEqual(float(x), float(y), places=9)
            for a, b in zip(exact.infosets, fast.infosets):
                self.assertEqual((a.player, a.infoset, a.histories, a.acting), (b.player, b.infoset, b.histories, b.acting))
                for x, y in ((a.cfv_us, b.cfv_us), (a.normalizer, b.normalizer), (a.sequence_reach, b.sequence_reach)):
                    self.assertAlmostEqual(float(x), float(y), places=9)
                self.assertEqual(a.conditional_us is None, b.conditional_us is None)
                if a.conditional_us is not None:
                    self.assertAlmostEqual(float(a.conditional_us), float(b.conditional_us), places=7)
                self.assertEqual([k for k, _ in a.action_cfvs_us], [k for k, _ in b.action_cfvs_us])
                for (_, x), (_, y) in zip(a.action_cfvs_us, b.action_cfvs_us):
                    self.assertAlmostEqual(float(x), float(y), places=9)


class ZeroReachRetentionFallback(unittest.TestCase):
    def test_zero_reach_retained_group_falls_back_to_fresh_roots(self):
        import hashlib
        from fractions import Fraction as F
        from unittest import mock
        import analysis.obscuro_incremental_live as live
        from analysis.obscuro_resolve import UndefinedBlueprintValue
        from analysis.obscuro_state_belief import ExactStateBelief
        from referee import FowBoard, observation, fow_moves

        def evaluator(board, colour):
            digest = hashlib.sha256((board.fen() + str(colour)).encode()).digest()
            return F(digest[0] - 128, 256)
        session = live.IncrementalChessSession(evaluator=evaluator, seed=3, max_nodes=100000)
        board, belief = FowBoard(), ExactStateBelief.initial(True)
        r = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=20)
        board.push_uci(r.move)
        belief = belief.advance(observation(board, True), own_action=r.move)
        board.push_uci('e7e5')
        belief = belief.advance(observation(board, True))

        def undefined(*a, **k):
            raise UndefinedBlueprintValue("Opponent root 'x' has zero counterfactual reach")
        with mock.patch.object(live, 'partial_retained_root_groups', undefined):
            r = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=20)
        self.assertIn('zero counterfactual reach', session.retention_reset)
        self.assertGreater(session.last_search_status['sampled_roots'], 0)
        self.assertIn(r.move, [m.uci() for m in fow_moves(board)])


def _fen_of(b):
    import chess
    ep = chess.SQUARE_NAMES[b.ep_square] if b.ep_square is not None else '-'
    return '%s %s %s %s %d %d' % (b.board_fen(), 'w' if b.turn else 'b', b.castling_xfen(),
                                  ep, b.halfmove_clock, b.fullmove_number)


def _random_fow_fens(seed, games, max_plies):
    """(fen, child fens) along random FoW playouts, biased toward castling."""
    from referee import FowBoard, fow_moves
    rng, out = random.Random(seed), []
    for _ in range(games):
        b = FowBoard()
        for _ in range(rng.randrange(1, max_plies)):
            moves = fow_moves(b)
            k = b.king(not b.turn)
            if not moves or k is None or b.is_attacked_by(b.turn, k):
                break
            children = []
            for m in moves:
                c = b.copy(stack=False)
                c.push(m)
                children.append(_fen_of(c))
            out.append((_fen_of(b), children))
            special = [m for m in moves if b.is_castling(m)]
            nxt = FowBoard(_fen_of(b))
            nxt.push(rng.choice(special if special and rng.random() < .3 else moves))
            b = nxt
    return out


def test_native_validity_matches_python_chess():
    import fow_rust
    from referee import FowBoard
    checked = invalid = 0
    for fen, children in _random_fow_fens(11, 60, 100):
        for f in [fen] + children:
            expected = FowBoard(f).is_valid()
            assert fow_rust.python_chess_is_valid(f) == expected, f
            checked += 1
            invalid += not expected
    assert checked > 5000 and invalid > 100


def test_native_sf_evaluator_matches_python_evaluator():
    import os
    import pytest
    import fow_rust
    from collections import Counter
    from referee import FowBoard, fow_moves, outcome
    from analysis.obscuro_chess_eval import ChessEvaluator
    path = os.environ.get('FOW_STOCKFISH')
    if not path:
        pytest.skip('FOW_STOCKFISH not set')
    py = ChessEvaluator(path, fallback='material')
    rs = fow_rust.ObscuroSfEvaluator(path, str(py.network), True)
    try:
        assert rs.name() == py.name
        rng, compared = random.Random(3), 0
        for fen, _ in _random_fow_fens(4, 25, 80)[:150]:
            parent = FowBoard(fen)
            if outcome(parent, Counter()) is not None:
                continue
            side = parent.turn if rng.random() < .5 else not parent.turn
            kids = []
            for m in sorted(fow_moves(parent), key=lambda m: m.uci()):
                c = parent.copy(stack=False)
                c.push(m)
                if outcome(c, Counter()) is None:
                    kids.append((m.uci(), _fen_of(c)))
            if not kids:
                continue
            expected = py.children_for(parent.copy(stack=False), side, [(u, FowBoard(f)) for u, f in kids])
            got = rs.children_for(fen, side, kids)
            assert [float(expected[u]) for u, _ in kids] == got, fen
            compared += len(kids)
            if rng.random() < .2:
                assert float(py(parent, side)) == rs.value(fen, side), fen
        assert compared > 2000
    finally:
        py.close()
        rs.close()
