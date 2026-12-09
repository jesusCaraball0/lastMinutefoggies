"""Opponent move model: π(move | the mover's last W views and moves).

Compact tokens: one token per square (64), not one per (turn, square). A
square's token sums
  * an embedding of its state in each of the W views (one table per slot),
  * flags for whether it was the origin / destination of each earlier move,
  * flags for whether it is a legal origin / destination now,
  * a learned square embedding.

Trunk: pre-norm transformer over the 64 tokens with a square-pair attention
bias per head (``pair_bias``):
  * 'smolgen' (default, Leela Chess Zero's design): the bias is generated from
    the current position each layer: tokens -> 32 features per square ->
    flattened -> 256-d position summary -> per head 256-d -> a 4096-entry
    (64x64) bias through one linear map shared by every layer;
  * 'static': one learned 64x64 table per layer and head;
  * 'none'.

Head: logit(from, to) = <q(from), k(to)> / sqrt(d), 4096 logits, masked to the
legal moves (promotions share a class with their from/to).
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from opponent_model.dataset import MOVES, PAD_MOVE, VOCAB, WINDOW


@dataclass
class ModelConfig:
    window: int = WINDOW
    layers: int = 10
    dim: int = 256
    heads: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.0
    pair_bias: str = "smolgen"       # 'smolgen' | 'static' | 'none'
    smolgen_square: int = 32         # features per square fed to smolgen
    smolgen_hidden: int = 256        # position summary / per-head width
    # stability switches (off = the big_v1 architecture, so old checkpoints load)
    qk_norm: bool = False            # LayerNorm on each head's q and k before the dot product
    sandwich_norm: bool = False      # LayerNorm on each branch output before the residual add
    smolgen_cap: float = 0.0         # > 0: bias = cap * tanh(bias / cap)

    def to_dict(self):
        return asdict(self)


class Smolgen(nn.Module):
    """Position-dependent attention bias [B, heads, 64, 64] (Leela's smolgen)."""

    def __init__(self, cfg, shared):
        super().__init__()
        c, hid, h = cfg.smolgen_square, cfg.smolgen_hidden, cfg.heads
        self.heads, self.hidden = h, hid
        self.compress = nn.Linear(cfg.dim, c, bias=False)
        self.summary = nn.Linear(64 * c, hid)
        self.norm1 = nn.LayerNorm(hid)
        self.per_head = nn.Linear(hid, h * hid)
        self.norm2 = nn.LayerNorm(hid)
        self.shared = shared                       # Linear(hid, 4096), one for all layers
        self.cap = cfg.smolgen_cap

    def forward(self, x):
        b = x.shape[0]
        z = self.compress(x).reshape(b, -1)
        z = self.norm1(F.silu(self.summary(z)))
        z = self.norm2(F.silu(self.per_head(z).view(b, self.heads, self.hidden)))
        bias = self.shared(z).view(b, self.heads, 64, 64)
        if self.cap > 0:
            bias = self.cap * torch.tanh(bias / self.cap)
        return bias


class Block(nn.Module):
    def __init__(self, cfg, shared=None):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        if d % h:
            raise ValueError("dim must be divisible by heads")
        self.heads = h
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.LayerNorm(d)
        self.up = nn.Linear(d, cfg.mlp_ratio * d, bias=False)
        self.down = nn.Linear(cfg.mlp_ratio * d, d, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        hd = d // h
        self.q_norm = nn.LayerNorm(hd) if cfg.qk_norm else None
        self.k_norm = nn.LayerNorm(hd) if cfg.qk_norm else None
        self.attn_out_norm = nn.LayerNorm(d) if cfg.sandwich_norm else None
        self.mlp_out_norm = nn.LayerNorm(d) if cfg.sandwich_norm else None
        if cfg.pair_bias not in ("smolgen", "static", "none"):
            raise ValueError("pair_bias must be 'smolgen', 'static' or 'none'")
        self.bias = nn.Parameter(torch.zeros(h, 64, 64)) if cfg.pair_bias == "static" else None
        self.smolgen = Smolgen(cfg, shared) if cfg.pair_bias == "smolgen" else None

    def forward(self, x):
        b, n, d = x.shape
        y = self.norm1(x)
        q, k, v = self.qkv(y).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        mask = None
        if self.bias is not None:
            mask = self.bias.to(q.dtype).unsqueeze(0)
        elif self.smolgen is not None:
            mask = self.smolgen(y).to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.drop.p if self.training else 0.0)
        a = self.proj(a.transpose(1, 2).reshape(b, n, d))
        if self.attn_out_norm is not None:
            a = self.attn_out_norm(a)
        x = x + self.drop(a)
        m = self.down(F.gelu(self.up(self.norm2(x))))
        if self.mlp_out_norm is not None:
            m = self.mlp_out_norm(m)
        return x + self.drop(m)


class OpponentModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or ModelConfig()
        self.cfg = cfg
        d, w = cfg.dim, cfg.window
        self.state = nn.Embedding(w * VOCAB, d)            # (slot, square state)
        self.flags = nn.Linear(2 * (w - 1) + 2, d, bias=False)
        self.square = nn.Parameter(torch.zeros(64, d))
        nn.init.normal_(self.square, std=0.02)
        # Leela shares smolgen's final (per-head summary -> 64x64) map across layers.
        self.smolgen_shared = (nn.Linear(cfg.smolgen_hidden, 64 * 64, bias=False)
                               if cfg.pair_bias == "smolgen" else None)
        if self.smolgen_shared is not None:
            nn.init.zeros_(self.smolgen_shared.weight)    # start as plain attention
        self.blocks = nn.ModuleList(Block(cfg, self.smolgen_shared) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.register_buffer("slot", torch.arange(w) * VOCAB, persistent=False)

    def tokens(self, views, moves, legal):
        """views [B,W,64], moves [B,W] (PAD_MOVE = none), legal [B,4096] -> [B,64,d]."""
        b, w, _ = views.shape
        x = self.state(views + self.slot.view(1, w, 1)).sum(1)            # [B,64,d]
        prev = moves[:, :-1]                                               # earlier own moves
        real = prev != PAD_MOVE
        origin = torch.where(real, prev // 64, 0)
        target = torch.where(real, prev % 64, 0)
        flags = torch.zeros(b, 64, 2 * (w - 1) + 2, device=views.device, dtype=x.dtype)
        idx = torch.arange(w - 1, device=views.device)
        rows = torch.arange(b, device=views.device).unsqueeze(1).expand(b, w - 1)
        flags[rows, origin, idx.expand(b, -1)] = real.to(x.dtype)
        flags[rows, target, (w - 1 + idx).expand(b, -1)] = real.to(x.dtype)
        grid = legal.view(b, 64, 64).to(x.dtype)
        flags[:, :, -2] = (grid.sum(2) > 0).to(x.dtype)                    # legal origin
        flags[:, :, -1] = (grid.sum(1) > 0).to(x.dtype)                    # legal destination
        return x + self.flags(flags) + self.square

    def forward(self, views, moves, legal):
        """Masked logits [B,4096]; illegal moves get -inf."""
        x = self.tokens(views, moves, legal)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        # scale before the dot product (same result) so a 16-bit sum can't overflow first
        q = self.q(x) / math.sqrt(self.cfg.dim)
        logits = torch.einsum("bfd,btd->bft", q, self.k(x)).reshape(x.shape[0], MOVES)
        return logits.float().masked_fill(~legal, float("-inf"))


def move_log_probs(logits, temperature=1.0, floor=0.0, legal=None):
    """log π with an optional temperature and a uniform-over-legal floor:
    π = (1 - floor) * softmax(logits / T) + floor / |legal|."""
    logp = torch.log_softmax(logits / temperature, dim=-1)
    if floor <= 0:
        return logp
    if legal is None:
        legal = torch.isfinite(logits)
    count = legal.sum(-1, keepdim=True).clamp(min=1)
    uniform = torch.where(legal, -torch.log(count.float()), torch.full_like(logp, float("-inf")))
    return torch.logaddexp(logp + math.log1p(-floor), uniform + math.log(floor))
