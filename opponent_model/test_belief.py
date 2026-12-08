"""Opponent-model weights in the native belief."""
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import chess
import numpy as np

from referee import FowBoard, fow_moves, observation
from opponent_model.dataset import OpponentMoveDataset, encode_query

GAME = Path(__file__).resolve().parents[1] / 'experiments/obscuro_perf/data/game3.json'

try:
    import fow_rust
    HAVE = hasattr(fow_rust.CourseStateBelief, 'opponent_queries')
except ImportError:
    HAVE = False


class FakeScorer:
    """π(move) ∝ exp(to_square / 10) over the legal moves; records queries."""
    window = 8
    top = None

    def __init__(self):
        self.seen = []

    def score(self, queries):
        self.seen.append(queries)
        out = []
        for _, _, legal in queries:
            z = [chess.Move.from_uci(u).to_square / 10 for u in legal]
            top = max(z)
            norm = math.log(sum(math.exp(x - top) for x in z)) + top
            out.append([x - norm for x in z])
        return out


def fake_pi(board):
    legal = fow_moves(board)
    z = {m: math.exp(m.to_square / 10) for m in legal}
    total = sum(z.values())
    return {m: v / total for m, v in z.items()}


class EncodeMatchesTraining(unittest.TestCase):
    def test_encode_query_equals_dataset_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'g.json'
            path.write_text(GAME.read_text())
            ds = OpponentMoveDataset([path], min_elo=None)
        frames = json.loads(GAME.read_text())['frames']
        board = FowBoard()
        mine = {True: [], False: []}
        checked = 0
        for i, (before, after) in enumerate(zip(frames, frames[1:])):
            white = board.turn
            views = [v for v, _ in mine[white]] + [before['white' if white else 'black']]
            moves = [m for _, m in mine[white]]
            legal = sorted(m.uci() for m in fow_moves(board))
            v, m, valid, mask, classes = encode_query(views, moves, legal, white)
            item = ds[int(np.flatnonzero(ds.data.plies == before['ply'])[0])]
            self.assertTrue(np.array_equal(v, item['views'].numpy()))
            self.assertTrue(np.array_equal(m, item['moves'].numpy()))
            self.assertTrue(np.array_equal(valid, item['valid'].numpy()))
            self.assertTrue(np.array_equal(mask, item['legal'].numpy()))
            mine[white].append((before['white' if white else 'black'], after['move']))
            board.push(chess.Move.from_uci(after['move']))
            checked += 1
        self.assertEqual(checked, len(ds))


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust')
class BeliefWeights(unittest.TestCase):
    def setUp(self):
        from analysis.obscuro_state_belief import NativeStateBelief
        self.cls = NativeStateBelief
        self.scorer = FakeScorer()
        self.cls.opponent_scorer = self.scorer
        self.addCleanup(setattr, self.cls, 'opponent_scorer', None)

    def test_weights_follow_pi_and_histories(self):
        board = FowBoard()
        belief = self.cls.initial(True, max_states=100000)
        self.assertIsNotNone(belief.weights)
        self.assertEqual(belief.weights, [1.0])
        rng = random.Random(3)
        expected = None
        for ply in range(6):
            if board.turn:  # our move: weights unchanged
                move = sorted(fow_moves(board), key=lambda m: m.uci())[rng.randrange(len(fow_moves(board)))]
                board.push(move)
                belief = belief.advance(observation(board, True), own_action=move.uci())
                continue
            # Reference: weight(child) ∝ Σ_parents w(parent) π(move | parent).
            parents = {r.fen: w for r, w in zip(belief.histories, belief.weights)}
            before = len(self.scorer.seen)
            reply = rng.choice(fow_moves(board))
            board.push(reply)
            view = observation(board, True)
            belief = belief.advance(view)
            self.assertEqual(len(self.scorer.seen), before + 1)
            expected = {}
            for fen, w in parents.items():
                b = FowBoard(fen)
                for m, p in fake_pi(b).items():
                    b.push(m)
                    if observation(b, True) == view:
                        key = ' '.join(b.fen(en_passant='fen').split()[:4])
                        expected[key] = expected.get(key, 0.0) + w * p
                    b.pop()
            total = sum(expected.values())
            got = {}
            for r, w in zip(belief.histories, belief.weights):
                key = ' '.join(r.fen.split()[:4])
                got[key] = got.get(key, 0.0) + w
            self.assertEqual(set(got), set(expected))
            for k in got:
                self.assertAlmostEqual(got[k], expected[k] / total, places=9)
            # Queries carry the opponent's own recent history.
            queries = self.scorer.seen[-1]
            decisions = (ply + 1) // 2
            for views, moves, legal in queries:
                self.assertEqual(len(views), len(moves) + 1)
                self.assertEqual(len(moves), min(decisions - 1, 7))
                self.assertEqual(legal, sorted(legal))
        self.assertIsNotNone(expected)

    def test_queries_group_states_and_match_real_views(self):
        board = FowBoard()
        belief = self.cls.initial(False, max_states=100000)
        # We are Black: White moves first. Check the query's current view is
        # White's real observation on the true board, for the true state.
        rng = random.Random(1)
        for _ in range(4):
            if board.turn == chess.WHITE:
                rows, queries = belief._native.opponent_queries(8)
                self.assertEqual(len(rows), belief.size)
                self.assertLessEqual(len(queries), belief.size)
                truth = observation(board, True)
                self.assertIn(truth, {q[0][-1] for q in queries})
                move = rng.choice(fow_moves(board))
                board.push(move)
                belief = belief.advance(observation(board, False))
            else:
                move = rng.choice(fow_moves(board))
                board.push(move)
                belief = belief.advance(observation(board, False), own_action=move.uci())
        self.assertAlmostEqual(sum(belief.weights), 1.0, places=9)

    def test_top_k_scores_heaviest_and_gives_rest_uniform_odds(self):
        board = FowBoard()
        belief = self.cls.initial(True, max_states=100000)
        rng = random.Random(4)
        for ply in range(6):
            if board.turn:
                move = rng.choice(fow_moves(board))
                board.push(move)
                belief = belief.advance(observation(board, True), own_action=move.uci())
                continue
            self.scorer.top = 3
            parents = list(zip(belief.histories, belief.weights))
            heavy = sorted(parents, key=lambda rw: (-rw[1], rw[0].history))[:3]
            reply = rng.choice(fow_moves(board))
            board.push(reply)
            view = observation(board, True)
            belief = belief.advance(view)
            self.assertLessEqual(len(self.scorer.seen[-1]), 3)
            scored = {r.fen for r, _ in heavy} if len(parents) > 3 else {r.fen for r, _ in parents}
            expected = {}
            for r, w in parents:
                b = FowBoard(r.fen)
                pi = fake_pi(b) if r.fen in scored else {m: 1 / len(fow_moves(b)) for m in fow_moves(b)}
                for m, p in pi.items():
                    b.push(m)
                    if observation(b, True) == view:
                        key = ' '.join(b.fen(en_passant='fen').split()[:4])
                        expected[key] = expected.get(key, 0.0) + w * p
                    b.pop()
            total = sum(expected.values())
            got = {}
            for r, w in zip(belief.histories, belief.weights):
                key = ' '.join(r.fen.split()[:4])
                got[key] = got.get(key, 0.0) + w
            for k in got:
                self.assertAlmostEqual(got[k], expected[k] / total, places=9)

    def test_tiny_model_scorer_end_to_end(self):
        import torch
        from opponent_model.model import ModelConfig, OpponentModel
        from opponent_model.scorer import OpponentScorer
        torch.manual_seed(0)
        scorer = OpponentScorer.from_torch(OpponentModel(ModelConfig(layers=1, dim=32, heads=4)), mover_white=False)
        self.cls.opponent_scorer = scorer
        board = FowBoard()
        belief = self.cls.initial(True, max_states=100000)
        for move in ('e2e4', 'e7e5', 'g1f3', 'b8c6'):
            m = chess.Move.from_uci(move)
            board.push(m)
            belief = belief.advance(observation(board, True), own_action=move if not board.turn else None)
        w = belief.weights
        self.assertAlmostEqual(sum(w), 1.0, places=9)
        self.assertGreater(max(w) / min(w), 1.0)
        stats = self.cls.last_model_step
        self.assertLessEqual(stats['queries'], stats['states'])


if __name__ == '__main__':
    unittest.main()
