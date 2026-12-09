import json
from pathlib import Path
import tempfile
import unittest

import torch

from opponent_model.dataset import MOVES, OpponentMoveDataset
from opponent_model.model import ModelConfig, OpponentModel, move_log_probs
from opponent_model.train import param_groups

GAME = Path(__file__).resolve().parents[1] / 'experiments/obscuro_perf/data/game3.json'


def _batch(n=16):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'g.json'
        path.write_text(GAME.read_text())
        ds = OpponentMoveDataset([path], min_elo=None)
    return torch.utils.data.default_collate([ds[i] for i in range(min(n, len(ds)))])


class Model(unittest.TestCase):
    def test_shapes_and_mask_for_every_bias(self):
        b = _batch()
        for bias in ('smolgen', 'static', 'none'):
            model = OpponentModel(ModelConfig(layers=2, dim=32, heads=4, pair_bias=bias))
            logits = model(b['views'], b['moves'], b['legal'])
            self.assertEqual(tuple(logits.shape), (len(b['target']), MOVES))
            self.assertTrue(torch.isneginf(logits[~b['legal']]).all())
            self.assertTrue(torch.isfinite(logits[b['legal']]).all())

    def test_smolgen_is_position_dependent_and_shared(self):
        model = OpponentModel(ModelConfig(layers=3, dim=32, heads=4))
        shared = {id(block.smolgen.shared) for block in model.blocks}
        self.assertEqual(len(shared), 1)
        torch.nn.init.normal_(model.smolgen_shared.weight, std=0.1)
        b = _batch()
        x = model.tokens(b['views'], b['moves'], b['legal'])
        bias = model.blocks[0].smolgen(model.blocks[0].norm1(x))
        self.assertEqual(tuple(bias.shape), (len(x), 4, 64, 64))
        self.assertGreater((bias[0] - bias[-1]).abs().max().item(), 0)

    def test_stability_switches(self):
        torch.manual_seed(0)
        b = _batch()
        cfg = ModelConfig(layers=2, dim=32, heads=4, qk_norm=True, sandwich_norm=True, smolgen_cap=10.0)
        model = OpponentModel(cfg)
        torch.nn.init.normal_(model.smolgen_shared.weight, std=50.0)   # huge raw bias
        logits = model(b['views'], b['moves'], b['legal'])
        self.assertTrue(torch.isfinite(logits[b['legal']]).all())
        bias = model.blocks[0].smolgen(torch.randn(3, 64, 32))
        self.assertLessEqual(bias.abs().max().item(), 10.0 + 1e-4)
        # the default config adds none of these modules, so big_v1 checkpoints still load strictly
        plain = OpponentModel(ModelConfig(layers=2, dim=32, heads=4))
        self.assertFalse(any('q_norm' in k or 'out_norm' in k for k in plain.state_dict()))
        self.assertTrue(any('q_norm' in k for k in model.state_dict()))
        self.assertTrue(any('attn_out_norm' in k for k in model.state_dict()))

    def test_param_groups_cover_everything_once(self):
        model = OpponentModel(ModelConfig(layers=2, dim=32, heads=4))
        muon, adam = param_groups(model)
        ids = [id(p) for p in muon + adam]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        self.assertTrue(all(p.ndim == 2 for p in muon))

    def test_floor_and_temperature_keep_a_distribution(self):
        b = _batch()
        model = OpponentModel(ModelConfig(layers=1, dim=32, heads=4))
        logits = model(b['views'], b['moves'], b['legal'])
        for t, floor in ((1.0, 0.0), (1.5, 0.05)):
            p = move_log_probs(logits, t, floor, b['legal']).exp()
            self.assertTrue(torch.allclose(p.sum(-1), torch.ones(len(p)), atol=1e-5))
            self.assertTrue((p[~b['legal']] == 0).all())
            if floor:
                self.assertTrue((p[b['legal']] >= floor / b['legal'].sum(-1, keepdim=True).expand_as(p)[b['legal']] - 1e-7).all())

    def test_overfits_a_tiny_batch(self):
        torch.manual_seed(0)
        b = _batch(16)
        model = OpponentModel(ModelConfig(layers=2, dim=64, heads=4))
        muon, adam = param_groups(model)
        opts = [torch.optim.Muon(muon, lr=0.02, adjust_lr_fn='match_rms_adamw'),
                torch.optim.AdamW(adam, lr=3e-3)]
        first = None
        for _ in range(60):
            loss = torch.nn.functional.cross_entropy(model(b['views'], b['moves'], b['legal']), b['target'])
            first = first if first is not None else loss.item()
            for o in opts:
                o.zero_grad()
            loss.backward()
            for o in opts:
                o.step()
        self.assertLess(loss.item(), 0.3 * first)


if __name__ == '__main__':
    unittest.main()
