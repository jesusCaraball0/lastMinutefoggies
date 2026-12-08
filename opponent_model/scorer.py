"""Opponent model at play time: log π for each belief query.

``OpponentScorer.score(queries)`` takes ``CourseStateBelief.opponent_queries``
output (per group of belief states: the opponent's recent views, its moves and
its legal moves) and returns, per query, log π of each legal move:

    π = (1 - floor) * softmax(logits / T) + floor / |legal classes|

with T the checkpoint's fitted temperature. Only the ``top`` heaviest belief
states are scored per opponent move (the big model is ~5.7 ms per state on
CPU); the belief gives every other state uniform odds over its legal moves. Promotions share one from/to class
in the model; the queen promotion takes the class probability and the
under-promotions a small share of it (``underpromotion``), renormalised so the
query's probabilities sum to 1.
"""
import math

import numpy as np
import torch

from opponent_model.dataset import encode_query
from opponent_model.model import ModelConfig, OpponentModel, move_log_probs


class OpponentScorer:
    def __init__(self, model, *, mover_white, temperature=1.0, floor=0.02, underpromotion=0.01,
                 top=256, batch=256, device="cpu"):
        # top: states per opponent move sent to the model (heaviest first);
        # the rest get uniform odds over their legal moves. None: all states.
        self.top = top
        self.model = model.eval().to(device)
        self.window = model.cfg.window
        self.mover_white = mover_white
        self.temperature, self.floor, self.underpromotion = temperature, floor, underpromotion
        self.batch, self.device = batch, torch.device(device)

    @classmethod
    def load(cls, path, *, mover_white, device="cpu", **kwargs):
        checkpoint = torch.load(path, map_location=device)
        model = OpponentModel(ModelConfig(**checkpoint["config"]))
        model.load_state_dict(checkpoint["model"])
        kwargs.setdefault("temperature", checkpoint.get("temperature", 1.0))
        return cls(model, mover_white=mover_white, device=device, **kwargs)

    @torch.no_grad()
    def score(self, queries):
        out = []
        for start in range(0, len(queries), self.batch):
            chunk = queries[start:start + self.batch]
            enc = [encode_query(v, m, l, self.mover_white, self.window) for v, m, l in chunk]
            t = lambda i, dtype: torch.from_numpy(np.stack([e[i] for e in enc])).to(self.device, dtype)
            views, moves, legal = t(0, torch.long), t(1, torch.long), t(3, torch.bool)
            logits = self.model(views, moves, legal)
            logp = move_log_probs(logits, self.temperature, self.floor, legal).cpu().numpy()
            for (_, _, uci), e, row in zip(chunk, enc, logp):
                out.append(self._per_move(uci, e[4], row))
        return out

    def _per_move(self, uci, classes, row):
        weights = []
        for u, c in zip(uci, classes):
            p = math.exp(float(row[c]))
            if len(u) == 5 and u[4] != "q":
                p *= self.underpromotion
            weights.append(p)
        total = sum(weights)
        return [math.log(w / total) if w > 0 else -1e30 for w in weights]
