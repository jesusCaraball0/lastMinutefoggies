"""Fresh root sampling and the KL soft root gadget."""
import math
import os
import random
import unittest

from analysis.obscuro_root_sampling import FreshRootConfig, sample_indices, sample_topup_indices, scaled_reaches

SF = os.environ.get('FOW_STOCKFISH')
try:
    import fow_rust
    HAVE = hasattr(fow_rust, 'ObscuroTree') and hasattr(fow_rust.ObscuroTree, 'set_kl_gadget') and SF is not None
except ImportError:
    HAVE = False


class FreshSampling(unittest.TestCase):
    def test_uniform_is_one_plain_draw(self):
        config = FreshRootConfig(64, 64)
        indices, priors = sample_indices(random.Random(5), 1000, config)
        self.assertEqual(indices, random.Random(5).sample(range(1000), 128))
        self.assertEqual(len(set(indices)), 128)
        self.assertTrue(all(p == 1 / 128 for p in priors))
        self.assertEqual(scaled_reaches(priors), [1.0] * 128)

    def test_small_belief_takes_everything_exactly(self):
        indices, priors = sample_indices(random.Random(1), 5, FreshRootConfig(64, 64), [1, 2, 3, 4, 0])
        self.assertEqual(indices, [0, 1, 2, 3, 4])
        self.assertEqual(priors, [0.1, 0.2, 0.3, 0.4, 0.0])

    def test_configurable_split(self):
        indices, _ = sample_indices(random.Random(2), 500, FreshRootConfig(10, 30), [1.0 + i % 7 for i in range(500)])
        self.assertEqual(len(indices), 40)
        self.assertEqual(len(set(indices)), 40)
        with self.assertRaises(ValueError):
            FreshRootConfig(0, 0)

    def test_weighted_half_follows_weights_and_zero_weight_is_only_uniform(self):
        weights = [100.0 if i < 10 else (0.0 if i >= 900 else 1.0) for i in range(1000)]
        hits = 0
        for seed in range(50):
            indices, priors = sample_indices(random.Random(seed), 1000, FreshRootConfig(8, 8), weights)
            hits += sum(i < 10 for i in indices[:8])
            for i, p in zip(indices, priors):
                if i >= 900:
                    self.assertEqual(p, 0.0)
            self.assertAlmostEqual(sum(priors), 1.0, places=12)
        # The 10 heavy states hold half the mass; the weighted half picks them often.
        self.assertGreater(hits / (50 * 8), 0.4)

    def test_top_up_skips_covered_states_and_follows_weights(self):
        rng = random.Random(1)
        size, excluded = 1000, set(range(0, 1000, 3))
        weights = [10.0 if i % 10 == 1 else 0.01 for i in range(size)]
        hits = 0
        for _ in range(50):
            picked, priors = sample_topup_indices(rng, size, 40, excluded, weights)
            self.assertEqual(len(picked), 40)
            self.assertEqual(len(set(picked)), 40)
            self.assertFalse(set(picked) & excluded)
            self.assertAlmostEqual(sum(priors), 1.0, places=9)
            hits += sum(i % 10 == 1 for i in picked)
        self.assertGreater(hits / (50 * 40), 0.45)   # >= the weighted half lands on heavy states
        self.assertEqual(sample_topup_indices(rng, size, 0, excluded, weights), ([], []))

    def test_reweighted_sample_estimates_the_whole_belief(self):
        # Self-normalised estimate of E_b[f] from the reweighted sample.
        rng = random.Random(0)
        size = 4000
        weights = [math.exp(rng.gauss(0, 1.5)) for _ in range(size)]
        f = [math.sin(i / 50) + (i % 3) for i in range(size)]
        truth = sum(w * x for w, x in zip(weights, f)) / sum(weights)
        estimates = []
        for seed in range(200):
            indices, priors = sample_indices(random.Random(seed), size, FreshRootConfig(64, 64), weights)
            estimates.append(sum(p * f[i] for i, p in zip(indices, priors)))
        mean = sum(estimates) / len(estimates)
        self.assertLess(abs(mean - truth), 0.05)


def _game_sessions(session, turns, seed):
    """Play `turns` decisions as White against a uniform random Black."""
    from referee import FowBoard, fow_moves, observation
    from analysis.obscuro_state_belief import ExactStateBelief
    import chess
    rng = random.Random(seed)
    board, belief = FowBoard(), ExactStateBelief.initial(True)
    out = []
    for _ in range(turns):
        result = session.choose(belief, [m.uci() for m in fow_moves(board)], iterations=10**6, budget_seconds=0.6)
        out.append((result, dict(session.last_search_status), session._tree, session._last_engine
                    if hasattr(session, '_last_engine') else None))
        board.push(chess.Move.from_uci(result.move))
        belief = belief.advance(observation(board, True), own_action=result.move)
        if board.king(chess.BLACK) is None:
            break
        reply = rng.choice(sorted(m.uci() for m in fow_moves(board)))
        board.push(chess.Move.from_uci(reply))
        belief = belief.advance(observation(board, True))
        if board.king(chess.WHITE) is None:
            break
    return out


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class KlGadgetSearch(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        patch = mock.patch.dict(os.environ, {'OBSCURO_NATIVE_TREE': '1', 'OBSCURO_NATIVE_AUDIT': '0'})
        patch.start()
        self.addCleanup(patch.stop)

    def session(self, **kwargs):
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_incremental_live import IncrementalChessSession
        evaluator = ChessEvaluator(SF, fallback='material')
        session = IncrementalChessSession(evaluator=evaluator, max_nodes=200000, seed=7, workers=3, **kwargs)
        self.addCleanup(evaluator.close)
        self.addCleanup(session.close_native)
        return session

    def test_fresh_kl_game(self):
        session = self.session(root_sampling='fresh', fresh=FreshRootConfig(12, 12),
                               root_gadget='kl', kl_lambda=0.15)
        decisions = _game_sessions(session, 4, seed=3)
        self.assertGreaterEqual(len(decisions), 3)
        for turn, (result, status, tree, _) in enumerate(decisions):
            if turn == 0:
                continue  # White's first move is the plain initial game
            self.assertEqual(result.mode, 'kl')
            self.assertEqual(status['root_gadget'], 'kl')
            self.assertEqual(status['sampled_roots'], min(24, status['possible_states']))
            self.assertEqual(len(tree.group_keys()), status['sampled_roots'])
            lam, prior = tree.kl_gadget()
            self.assertEqual(lam, 0.15)
            self.assertAlmostEqual(sum(prior), 1.0, places=12)
            summary = result.trace['kl_gadget']
            self.assertGreaterEqual(summary['kl_nats'], -1e-12)
            if status.get('coverage') is not None:
                # Carried turn built from the previous tree: nothing inherited.
                self.assertEqual(status['coverage']['retained_histories'], 0)

    def test_closed_form_and_sign(self):
        session = self.session(root_sampling='fresh', fresh=FreshRootConfig(16, 16),
                               root_gadget='kl', kl_lambda=0.15)
        decisions = _game_sessions(session, 3, seed=11)
        result, status, tree, _ = decisions[-1]
        self.assertEqual(result.mode, 'kl')
        engine = session._carry[1] if session._carry is not None else None
        lam, prior = tree.kl_gadget()
        q = tree.root_weights()
        opp = tree.last_values
        top = max(v for v, p in zip(opp, prior) if p > 0)
        expected = [p * math.exp((v - top) / lam) for v, p in zip(opp, prior)]
        norm = sum(expected)
        for a, b in zip(q, expected):
            self.assertAlmostEqual(a, b / norm, places=9)
        # The opponent pass reports the opponent's utility: higher opponent value
        # means lower value for us, so the opponent's softmax moves weight there.
        if len(q) > 1 and engine is not None:
            ours = [sum(c * v for _, c, v, _ in rows) for _, _, rows in tree.root_debug(engine)]
            spread = max(ours) - min(ours)
            if spread > 1e-6:
                worst, best = ours.index(min(ours)), ours.index(max(ours))
                self.assertGreaterEqual(q[worst] / prior[worst], q[best] / prior[best])

    def test_lambda_limits(self):
        for lam, check in ((1e6, 'prior'), (1e-4, 'argmin')):
            session = self.session(root_sampling='fresh', fresh=FreshRootConfig(8, 8),
                                   root_gadget='kl', kl_lambda=lam)
            result, status, tree, _ = _game_sessions(session, 2, seed=5)[-1]
            _, prior = tree.kl_gadget()
            q = tree.root_weights()
            if check == 'prior':
                for a, b in zip(q, prior):
                    self.assertAlmostEqual(a, b, places=4)
            elif len(q) > 1:
                self.assertGreater(max(q), 0.5)

    def test_carry_with_kl_and_fresh_with_resolve(self):
        for kwargs in (dict(root_gadget='kl'), dict(root_sampling='fresh', fresh=FreshRootConfig(8, 8))):
            session = self.session(min_roots=16, **kwargs)
            decisions = _game_sessions(session, 3, seed=2)
            for result, status, _, _ in decisions[1:]:
                self.assertIn(result.mode, ('kl',) if 'root_gadget' in kwargs else ('resolve', 'maxmargin', 'blend'))

    def test_default_is_paper(self):
        session = self.session()
        self.assertEqual((session.root_sampling, session.root_gadget), ('carry', 'resolve-maxmargin'))


if __name__ == '__main__':
    unittest.main()


class _PeakedScorer:
    """pi(move) ∝ exp(to_square / 3): a stand-in opponent model with strong preferences."""
    window = 8
    top = None

    def score(self, queries):
        import chess
        out = []
        for _, _, legal in queries:
            z = [chess.Move.from_uci(u).to_square / 3 for u in legal]
            top = max(z)
            norm = math.log(sum(math.exp(x - top) for x in z)) + top
            out.append([x - norm for x in z])
        return out


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class ModelWeightsReachTheSearch(unittest.TestCase):
    """End to end: opponent-model belief weights -> fresh root draw -> root
    priors -> KL gadget prior. With carry sampling the weights are unused."""

    def setUp(self):
        from unittest import mock
        patch = mock.patch.dict(os.environ, {'OBSCURO_NATIVE_TREE': '1', 'OBSCURO_NATIVE_AUDIT': '0'})
        patch.start()
        self.addCleanup(patch.stop)
        from analysis.obscuro_state_belief import NativeStateBelief
        self.cls = NativeStateBelief
        self.addCleanup(setattr, NativeStateBelief, 'opponent_scorer', None)

    turns_to_play = 3

    def play(self, scorer, sampling):
        import chess
        from referee import FowBoard, fow_moves, observation
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_incremental_live import IncrementalChessSession
        from analysis.obscuro_chess_game import InconsistentObservation, ResourceLimit
        lost = (InconsistentObservation, ResourceLimit)
        self.cls.opponent_scorer = scorer
        evaluator = ChessEvaluator(SF, fallback='material')
        self.addCleanup(evaluator.close)
        kwargs = (dict(root_sampling='fresh', fresh=FreshRootConfig(16, 16), root_gadget='kl')
                  if sampling == 'fresh' else
                  dict(root_sampling='carry-weighted', root_gadget='kl') if sampling == 'carry-weighted-kl'
                  else dict(root_sampling=sampling))
        session = IncrementalChessSession(evaluator=evaluator, max_nodes=200000, seed=7, workers=3, **kwargs)
        self.addCleanup(session.close_native)
        board, belief, rng = FowBoard(), self.cls.initial(True, max_states=100000), random.Random(5)
        self.turns = []   # (coverage, priors, belief size) per decision
        for _ in range(self.turns_to_play):
            result = session.choose(belief, sorted(m.uci() for m in fow_moves(board)),
                                    iterations=10**6, budget_seconds=0.5)
            self.turns.append((dict(session.last_search_status.get('coverage') or {}),
                               list(session._priors.values()), belief.size))
            if getattr(session, "_tree", None) is not None and session._tree.kl_gadget() is not None:
                self.session_tree_prior = session._tree.kl_gadget()
            board.push(chess.Move.from_uci(result.move))
            if board.king(chess.BLACK) is None:
                return belief, session, result
            try:
                belief = belief.advance(observation(board, True), own_action=result.move)
            except lost:
                return belief, session, result
            reply = rng.choice(sorted(m.uci() for m in fow_moves(board)))
            board.push(chess.Move.from_uci(reply))
            if board.king(chess.WHITE) is None:
                return belief, session, result
            try:
                belief = belief.advance(observation(board, True))
            except lost:
                # The capped belief lost the true state (the driver recovers
                # from its anchor; this test just stops the game here).
                return belief, session, result
        result = session.choose(belief, sorted(m.uci() for m in fow_moves(board)),
                                iterations=10**6, budget_seconds=0.5)
        return belief, session, result

    def test_fresh_roots_follow_model_weights(self):
        belief, session, result = self.play(_PeakedScorer(), 'fresh')
        w = belief.weights
        self.assertIsNotNone(w)
        self.assertGreater(max(w) / min(w), 10)            # the model made the belief non-uniform
        priors = list(session._priors.values())
        self.assertGreater(len(priors), 1)
        self.assertGreater(max(priors) / min(priors), 2)   # ... and the roots inherit it
        lam, prior = session._tree.kl_gadget()
        self.assertGreater(max(prior) / min(prior), 2)     # ... and so does the KL gadget prior

    def test_carry_weighted_keeps_the_tree_and_weights_the_top_up(self):
        self.turns_to_play = 10
        self.play(_PeakedScorer(), 'carry-weighted')
        # Some turn both reuses the old tree and tops it up by model weight;
        # new roots keep reach 1 (no priors), as in plain carry.
        mixed = [c for c, p, _ in self.turns
                 if c.get('retained_histories', 0) > 0 and c.get('weighted_topup', 0) > 0]
        self.assertTrue(all(p == [] for c, p, _ in self.turns[1:]))
        if not mixed:   # the random game ended before any turn needed a top-up
            self.skipTest('no top-up turn in this game: %r' % (self.turns,))

    def test_carry_weighted_kl_prior_follows_belief_for_every_root(self):
        # Tree reuse + 256 roots, and the KL prior of EVERY root group
        # (retained and new) is its opponent-model mass in the belief.
        self.turns_to_play = 6
        self.play(_PeakedScorer(), 'carry-weighted-kl')
        weighted = [(c, p) for c, p, _ in self.turns
                    if c.get('retained_histories', 0) > 0 and len(p) > 1]
        if not weighted:
            self.skipTest('game ended before a multi-root turn: %r' % (self.turns,))
        for c, p in weighted:
            self.assertEqual(c['belief_prior_groups'], len(p))
            self.assertEqual(c['belief_prior_unmatched'], 0)
        self.assertTrue(any(max(p) / min(p) > 2 for _, p in weighted))
        lam, prior = self.session_tree_prior
        self.assertAlmostEqual(lam, 0.15)
        self.assertGreater(len(prior), 1)

    def test_weighted_top_up_draws_heavy_states(self):
        import chess
        from referee import FowBoard, observation
        self.cls.opponent_scorer = _PeakedScorer()
        board, belief = FowBoard(), self.cls.initial(True, max_states=100000)
        for move in ('e2e4', 'e7e5', 'g1f3', 'b8c6', 'f1c4', 'g8f6'):
            board.push(chess.Move.from_uci(move))
            belief = belief.advance(observation(board, True), own_action=move if not board.turn else None)
        w = belief.weights
        self.assertGreater(len(w), 40)
        mean = 1.0 / len(w)
        records, _ = belief.sample_roots_weighted(random.Random(0), 20, [])
        self.assertEqual(len({r.fen for r in records}), 20)
        from analysis.obscuro_state_belief import relevant_positions
        drawn = [w[belief._native.index_of(r.fen, list(relevant_positions(r)))] for r in records]
        self.assertGreater(sum(drawn) / len(drawn), 2 * mean)   # far heavier than a uniform draw

    def test_without_model_fresh_priors_are_uniform(self):
        belief, session, result = self.play(None, 'fresh')
        self.assertIsNone(getattr(belief, 'weights', None))
        priors = list(session._priors.values())
        self.assertAlmostEqual(max(priors), min(priors), places=12)

    def test_carry_ignores_weights(self):
        belief, session, result = self.play(_PeakedScorer(), 'carry')
        self.assertIsNotNone(belief.weights)
        self.assertEqual(session._priors, {})              # carry: no priors, every new root reach 1


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class CapSubsetKeepsLikelyBoards(unittest.TestCase):
    def test_heaviest_half_survives_the_cap(self):
        import chess
        from referee import FowBoard, fow_moves, observation
        from analysis.obscuro_state_belief import NativeStateBelief
        self.addCleanup(setattr, NativeStateBelief, 'opponent_scorer', None)
        NativeStateBelief.opponent_scorer = _PeakedScorer()
        board, belief, rng = FowBoard(), NativeStateBelief.initial(True, max_states=100000), random.Random(1)
        while belief.size < 200:
            for _ in range(2):
                move = rng.choice(sorted(m.uci() for m in fow_moves(board)))
                own = board.turn == chess.WHITE
                board.push(chess.Move.from_uci(move))
                belief = belief.advance(observation(board, True), own_action=move if own else None)
        n, keep = belief.size, belief.size // 4
        logw = belief._native.internal_logw()
        self.assertGreater(max(logw) - min(logw), 1.0)     # the model made it non-uniform
        picked = belief._cap_subset(random.Random(2), n, keep)
        self.assertEqual(len(picked), keep)
        self.assertEqual(len(set(picked)), keep)
        heaviest = sorted(range(n), key=lambda i: (-logw[i], i))[:keep // 2]
        self.assertTrue(set(heaviest) <= set(picked))
        NativeStateBelief.opponent_scorer = None             # uniform belief: plain uniform draw
        self.assertEqual(belief._cap_subset(random.Random(2), n, keep),
                         random.Random(2).sample(range(n), keep))
