"""ONNX export: same logits and same belief scores as torch."""
from pathlib import Path
import tempfile
import unittest

import chess
import numpy as np
import torch

from referee import FowBoard, observation
from opponent_model.model import ModelConfig, OpponentModel

try:
    import onnxruntime  # noqa: F401
    import fow_rust
    HAVE = hasattr(fow_rust.CourseStateBelief, 'opponent_queries')
except ImportError:
    HAVE = False


def _checkpoint(path, cfg, temperature=1.3):
    torch.manual_seed(0)
    model = OpponentModel(cfg)
    if model.smolgen_shared is not None:   # exercise smolgen (zero at init)
        torch.nn.init.normal_(model.smolgen_shared.weight, std=0.05)
    torch.save(dict(model=model.state_dict(), config=cfg.to_dict(), step=7, temperature=temperature), path)
    return model


@unittest.skipUnless(HAVE, 'needs onnxruntime and rebuilt fow_rust')
class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_logits_match_for_every_bias(self):
        from opponent_model.export import export
        for bias in ('smolgen', 'static', 'none'):
            cfg = ModelConfig(layers=2, dim=32, heads=4, pair_bias=bias)
            _checkpoint(self.dir / 'm.pt', cfg)
            error = export(self.dir / 'm.pt', self.dir / ('m_%s.onnx' % bias))
            self.assertLess(error, 1e-4, bias)
        cfg = ModelConfig(layers=2, dim=32, heads=4, qk_norm=True, sandwich_norm=True, smolgen_cap=10.0)
        _checkpoint(self.dir / 'm.pt', cfg)
        self.assertLess(export(self.dir / 'm.pt', self.dir / 'm_stable.onnx'), 1e-4)

    def test_onnx_scorer_equals_torch_scorer_on_belief_queries(self):
        from analysis.obscuro_state_belief import NativeStateBelief
        from opponent_model.export import export
        from opponent_model.scorer import OpponentScorer
        cfg = ModelConfig(layers=2, dim=32, heads=4)
        _checkpoint(self.dir / 'm.pt', cfg)
        export(self.dir / 'm.pt', self.dir / 'm.onnx')
        a = OpponentScorer.load(self.dir / 'm.pt', mover_white=False)
        b = OpponentScorer.load(self.dir / 'm.onnx', mover_white=False)
        self.assertEqual(a.temperature, b.temperature)
        self.assertAlmostEqual(b.temperature, 1.3)
        board, belief = FowBoard(), NativeStateBelief.initial(True, max_states=100000)
        for move in ('a2a3', 'h7h6', 'b2b3'):
            board.push(chess.Move.from_uci(move))
            belief = belief.advance(observation(board, True), own_action=move if not board.turn else None)
        _, queries = belief._native.opponent_queries(8, 64)
        self.assertGreater(len(queries), 1)
        for x, y in zip(a.score(queries), b.score(queries)):
            self.assertEqual(len(x), len(y))
            self.assertTrue(np.allclose(x, y, atol=1e-4))
            self.assertAlmostEqual(sum(np.exp(x)), 1.0, places=6)


if __name__ == '__main__':
    unittest.main()
