"""Opponent model at play time: log π for each belief query.

``OpponentScorer.score(queries)`` takes ``CourseStateBelief.opponent_queries``
output (per group of belief states: the opponent's recent views, its moves and
its legal moves) and returns, per query, log π of each legal move:

    π = (1 - floor) * softmax(logits / T) + floor / |legal classes|

with T the checkpoint's fitted temperature. Only the ``top`` heaviest belief
states are scored per opponent move (the big model costs milliseconds per
state on CPU); the belief gives every other state uniform odds over its legal
moves. Promotions share one from/to class in the model; the queen promotion
takes the class probability and the under-promotions a small share of it
(``underpromotion``), renormalised so the query's probabilities sum to 1.

Backends: ``OpponentScorer.load`` picks by file type: ``.onnx`` runs on ONNX
Runtime (what the arena uses; it ships onnxruntime 1.24.2), anything else is
a torch checkpoint (training and tests).
"""
import json
import math
import time

import numpy as np

from opponent_model.dataset import encode_query


def _log_probs(logits, legal, temperature, floor):
    """numpy version of model.move_log_probs: [B,4096] -> [B,4096]."""
    z = np.where(legal, logits / temperature, -np.inf)
    top = z.max(-1, keepdims=True)
    logp = z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))
    if floor <= 0:
        return logp
    count = legal.sum(-1, keepdims=True)
    with np.errstate(divide="ignore"):
        uniform = np.where(legal, -np.log(count), -np.inf)
        return np.logaddexp(logp + math.log1p(-floor), uniform + math.log(floor))


class OpponentScorer:
    def __init__(self, logits_fn, window, *, mover_white, temperature=1.0, floor=0.02,
                 underpromotion=0.01, top=256, batch=32):
        # top: states per opponent move sent to the model (heaviest first);
        # the rest get uniform odds over their legal moves. None: all states.
        self.logits_fn, self.window, self.top = logits_fn, window, top
        self.mover_white = mover_white
        self.temperature, self.floor, self.underpromotion = temperature, floor, underpromotion
        self.batch = batch  # 32: same speed as 256 on CPU, ~0.5 GB less peak ONNX memory (it is not returned to the OS)
        # log π per query computed ahead (prefetch, while the opponent thinks);
        # score() takes hits from here and runs the model on the rest.
        self.cache = {}
        self.hits = self.misses = 0
        # Play-time limit on scoring cache misses: a time.monotonic() deadline
        # (None: unbounded). Misses past it get uniform odds over their legal
        # moves, and batch_seconds (the slowest recent batch) predicts whether
        # the next batch still fits, so a slow machine cannot spend the clock.
        self.deadline = None
        self.batch_seconds = 0.0
        self.uniform = 0

    @classmethod
    def load(cls, path, *, mover_white, threads=2, **kwargs):
        path = str(path)
        if path.endswith(".onnx"):
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            meta = session.get_modelmeta().custom_metadata_map
            window = json.loads(meta["config"])["window"]
            kwargs.setdefault("temperature", float(meta.get("temperature", 1.0)))

            def logits_fn(views, moves, legal):
                return session.run(None, {"views": views, "moves": moves, "legal": legal})[0]
            return cls(logits_fn, window, mover_white=mover_white, **kwargs)
        import torch
        from opponent_model.model import ModelConfig, OpponentModel
        checkpoint = torch.load(path, map_location="cpu")
        model = OpponentModel(ModelConfig(**checkpoint["config"])).eval()
        model.load_state_dict(checkpoint["model"])
        kwargs.setdefault("temperature", checkpoint.get("temperature", 1.0))
        return cls.from_torch(model, mover_white=mover_white, **kwargs)

    @classmethod
    def from_torch(cls, model, *, mover_white, **kwargs):
        import torch
        model = model.eval()

        @torch.no_grad()
        def logits_fn(views, moves, legal):
            return model(torch.from_numpy(views), torch.from_numpy(moves), torch.from_numpy(legal)).numpy()
        return cls(logits_fn, model.cfg.window, mover_white=mover_white, **kwargs)

    @staticmethod
    def key(query):
        views, moves, legal = query
        return tuple(views), tuple(moves), tuple(legal)

    def prefetch(self, queries, stop=None):
        """Score queries into the cache (replacing it), a batch at a time,
        until done or ``stop`` (a threading.Event) is set. Returns the count
        scored."""
        cache, done = {}, 0
        self.cache = cache
        for start in range(0, len(queries), self.batch):
            if stop is not None and stop.is_set():
                break
            chunk = [q for q in queries[start:start + self.batch] if self.key(q) not in cache]
            if chunk:
                for q, logp in zip(chunk, self._score(chunk)):
                    cache[self.key(q)] = logp
            done = start + self.batch
        return min(done, len(queries))

    def score(self, queries, deadline=None):
        """log π per query: cache hits, then the misses a batch at a time
        while the batch still fits before ``deadline`` (or ``self.deadline``,
        whichever is earlier); the rest get uniform odds. Scored misses join
        the cache, so a retry of the same step (memory-cap subsets, belief
        recovery) costs nothing."""
        cache = self.cache
        out = [cache.get(self.key(q)) for q in queries]
        missing = [i for i, r in enumerate(out) if r is None]
        self.hits += len(queries) - len(missing)
        self.misses += len(missing)
        limits = [d for d in (deadline, self.deadline) if d is not None]
        limit = min(limits) if limits else None
        for start in range(0, len(missing), self.batch):
            if limit is not None and time.monotonic() + self.batch_seconds > limit:
                break
            began = time.monotonic()
            part = missing[start:start + self.batch]
            for i, r in zip(part, self._score([queries[i] for i in part])):
                out[i] = cache[self.key(queries[i])] = r
            took = time.monotonic() - began
            self.batch_seconds = max(took, 0.8 * self.batch_seconds + 0.2 * took)
        for i, r in enumerate(out):
            if r is None:
                n = len(queries[i][2])
                out[i] = [-math.log(n)] * n
                self.uniform += 1
        return out

    def _score(self, queries):
        out = []
        for start in range(0, len(queries), self.batch):
            chunk = queries[start:start + self.batch]
            enc = [encode_query(v, m, l, self.mover_white, self.window) for v, m, l in chunk]
            views = np.stack([e[0] for e in enc])
            moves = np.stack([e[1] for e in enc])
            legal = np.stack([e[3] for e in enc])
            logp = _log_probs(self.logits_fn(views, moves, legal), legal, self.temperature, self.floor)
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
