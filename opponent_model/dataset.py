"""Training data for the opponent model π(move | what the mover has seen).

The model will weight each board in our belief by how likely the opponent's
recent moves were on it, so its input must be computable from a hypothesised
true history: everything here is the MOVER's own information, never the true
board.

One example = one decision by a qualifying mover (current Elo >= min_elo):

* ``views``  [W, 64] int64  the mover's observation before each of its last W
  decisions, oldest first; the last row is the current decision. Earlier
  decisions in the game than W are dropped; missing rows (game start) are PAD.
* ``moves``  [W] int64      the move the mover made at each of those decisions
  (from*64 + to), PAD_MOVE for the current row (that is the target).
* ``valid``  [W] bool       which rows are real.
* ``legal``  [4096] bool    the mover's legal moves on the true board. The
  referee's pseudo-legal set depends only on the mover's own pieces and what
  blocks them; at inference it comes from each hypothesised board.
* ``target`` int64          the move played (from*64 + to; promotions share a
  class, as in training/datasets.py).
* ``ply``, ``elo``          the decision's ply and the mover's rating.

With ``flip=True`` (default) Black's decisions are mirrored (ranks reversed,
piece colours swapped) so every example is from the side to move's point of
view, as if it were White. Moves are mirrored the same way.

Ratings come from ``downloadMetadata`` written by download_games.py (a single
leaderboard snapshot, not ratings at game time).
"""
from dataclasses import dataclass
import json
from pathlib import Path
import random

import chess
import numpy as np

from referee import FowBoard, fow_moves

SYMBOLS = "PNBRQKpnbrqk?-"
TOKEN = {s: i for i, s in enumerate(SYMBOLS)}
PAD = len(SYMBOLS)            # 14: padding row token
VOCAB = len(SYMBOLS) + 1
MOVES = 64 * 64
PAD_MOVE = MOVES              # no move (current row / padding)
WINDOW = 8
_SWAP = str.maketrans("PNBRQKpnbrqk", "pnbrqkPNBRQK")


def flip_view(view):
    """Mirror a 64-char observation: rank r -> 7 - r, colours swapped."""
    rows = [view[8 * r:8 * r + 8] for r in range(8)]
    return "".join(reversed(rows)).translate(_SWAP)


def flip_square(square):
    return square ^ 56


def move_index(move, flip=False):
    a, b = move.from_square, move.to_square
    if flip:
        a, b = flip_square(a), flip_square(b)
    return a * 64 + b


def mover_elo(replay, white):
    meta = replay.get("downloadMetadata") or {}
    value = meta.get("whiteCurrentElo" if white else "blackCurrentElo")
    return float(value) if isinstance(value, (int, float)) else None


def game_sequences(replay, *, min_elo=None, flip=True):
    """Per side, the mover's decision views, moves and legal sets.

    Replays the recorded moves on a FowBoard (for castling/en-passant state)
    and checks every frame's board, so a malformed replay raises instead of
    producing silently wrong legal masks. Returns {white: dict or None}.
    """
    frames = replay["frames"]
    board = FowBoard()
    out = {}
    for white in (True, False):
        elo = mover_elo(replay, white)
        keep = min_elo is None or (elo is not None and elo >= min_elo)
        out[white] = dict(views=[], moves=[], legal=[], plies=[], elo=elo) if keep else None
    for before, after in zip(frames, frames[1:]):
        ply = before["ply"]
        if after["ply"] != ply + 1:
            raise ValueError("Replay frames must have consecutive ply numbers")
        white = board.turn == chess.WHITE
        if white != (ply % 2 == 0):
            raise ValueError("Side to move does not match the ply")
        if _board_string(board) != before["board"]:
            raise ValueError("Replayed board differs from the recorded board at ply %d" % ply)
        move = chess.Move.from_uci(after["move"])
        legal = fow_moves(board)
        if move not in legal:
            # Promotions are recorded with their piece; anything else is a bad replay.
            raise ValueError("Recorded move %s is not legal at ply %d" % (after["move"], ply))
        seq = out[white]
        if seq is not None:
            view = before["white" if white else "black"]
            if len(view) != 64 or any(s not in TOKEN for s in view):
                raise ValueError("Invalid observation at ply %d" % ply)
            mirror = flip and not white
            seq["views"].append([TOKEN[s] for s in (flip_view(view) if mirror else view)])
            seq["moves"].append(move_index(move, mirror))
            seq["legal"].append(sorted({move_index(m, mirror) for m in legal}))
            seq["plies"].append(ply)
        board.push(move)
    return out


def _board_string(board):
    return "".join(board.piece_at(sq).symbol() if board.piece_at(sq) else "-" for sq in range(64))


@dataclass
class _Flat:
    views: np.ndarray        # [N, 64] int8, all decisions of all kept sequences
    moves: np.ndarray        # [N] int16
    plies: np.ndarray        # [N] int16
    elo: np.ndarray          # [N] float32
    start: np.ndarray        # [N] int64: index of the first decision of its sequence
    legal: np.ndarray        # flat int16 legal move ids
    legal_at: np.ndarray     # [N + 1] int64 offsets into legal
    games: list              # [N] game id per decision


class OpponentMoveDataset:
    """torch Dataset of opponent decisions (see module docstring).

    Decisions are stored once per game and side; a window is sliced per item,
    so memory is ~70 bytes per decision plus its legal moves. ``cache``: a
    .npz path to save to / load from. It records min_elo, flip and the game
    count; loading a cache built with other settings raises (the window is
    applied per item, so one cache serves every window).
    """

    def __init__(self, paths, *, window=WINDOW, min_elo=1700, flip=True, cache=None,
                 skip_bad=True, progress=False):
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")
        self.window, self.min_elo, self.flip = window, min_elo, flip
        self.skipped = []
        settings = dict(min_elo=-1.0 if min_elo is None else float(min_elo), flip=bool(flip))
        if cache is not None and Path(cache).exists():
            self.data, stored = _load(cache)
            if stored != settings:
                raise ValueError('Cache %s was built with %s, not %s' % (cache, stored, settings))
            return
        self.data = self._build(sorted(map(Path, paths)), skip_bad, progress)
        if cache is not None:
            _save(cache, self.data, settings)

    def _build(self, paths, skip_bad, progress):
        # Per game, compact numpy arrays (concatenated once at the end): about
        # 150 bytes per decision while building instead of ~2 KB of Python lists.
        views, moves, plies, elo, start, legal, legal_len, games = [], [], [], [], [], [], [], []
        total = 0
        iterator = paths
        if progress:
            from tqdm import tqdm
            iterator = tqdm(paths, desc="games", unit="game")
        for path in iterator:
            try:
                replay = json.loads(Path(path).read_text(encoding="utf-8"))
                sides = game_sequences(replay, min_elo=self.min_elo, flip=self.flip)
            except (ValueError, KeyError, OSError) as error:
                if not skip_bad:
                    raise
                self.skipped.append((str(path), repr(error)))
                continue
            gid = replay.get("id", Path(path).stem)
            for seq in sides.values():
                if seq is None or not seq["views"]:
                    continue
                n = len(seq["views"])
                views.append(np.asarray(seq["views"], np.int8).reshape(n, 64))
                moves.append(np.asarray(seq["moves"], np.int16))
                plies.append(np.asarray(seq["plies"], np.int16))
                elo.append(np.full(n, np.nan if seq["elo"] is None else seq["elo"], np.float32))
                start.append(np.full(n, total, np.int64))
                legal.append(np.fromiter((m for l in seq["legal"] for m in l), np.int16))
                legal_len.append(np.fromiter((len(l) for l in seq["legal"]), np.int64, n))
                games.extend([gid] * n)
                total += n
        cat = lambda xs, dtype, shape=(0,): np.concatenate(xs) if xs else np.zeros(shape, dtype)
        legal_at = np.zeros(total + 1, np.int64)
        np.cumsum(cat(legal_len, np.int64), out=legal_at[1:])
        return _Flat(cat(views, np.int8, (0, 64)), cat(moves, np.int16), cat(plies, np.int16),
                     cat(elo, np.float32), cat(start, np.int64), cat(legal, np.int16), legal_at, games)

    def __len__(self):
        return len(self.data.moves)

    def __getitem__(self, i):
        import torch
        d, w = self.data, self.window
        lo = max(d.start[i], i - w + 1)
        n = i - lo + 1
        views = torch.full((w, 64), PAD, dtype=torch.long)
        moves = torch.full((w,), PAD_MOVE, dtype=torch.long)
        valid = torch.zeros(w, dtype=torch.bool)
        views[w - n:] = torch.from_numpy(d.views[lo:i + 1].astype(np.int64))
        if n > 1:
            moves[w - n:w - 1] = torch.from_numpy(d.moves[lo:i].astype(np.int64))
        valid[w - n:] = True
        legal = torch.zeros(MOVES, dtype=torch.bool)
        legal[torch.from_numpy(d.legal[d.legal_at[i]:d.legal_at[i + 1]].astype(np.int64))] = True
        return dict(views=views, moves=moves, valid=valid, legal=legal,
                    target=torch.tensor(int(d.moves[i])), ply=torch.tensor(int(d.plies[i])),
                    elo=torch.tensor(float(d.elo[i])))

    def game_ids(self):
        return sorted(set(self.data.games))

    def indices_for_games(self, games):
        games = set(games)
        return [i for i, g in enumerate(self.data.games) if g in games]


def split_by_game(dataset, fractions=(0.9, 0.05, 0.05), seed=0):
    """torch Subsets split by game (no game appears in two splits)."""
    from torch.utils.data import Subset
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    games = dataset.game_ids()
    random.Random(seed).shuffle(games)
    cuts, total = [], 0.0
    for f in fractions[:-1]:
        total += f
        cuts.append(round(total * len(games)))
    bounds = [0] + cuts + [len(games)]
    return [Subset(dataset, dataset.indices_for_games(games[a:b])) for a, b in zip(bounds, bounds[1:])]


def _save(path, d, settings):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, min_elo=settings['min_elo'], flip=settings['flip'], views=d.views, moves=d.moves, plies=d.plies, elo=d.elo, start=d.start,
                        legal=d.legal, legal_at=d.legal_at, games=np.asarray(d.games))


def _load(path):
    z = np.load(path, allow_pickle=False)
    settings = dict(min_elo=float(z["min_elo"]), flip=bool(z["flip"]))
    return _Flat(z["views"], z["moves"], z["plies"], z["elo"], z["start"], z["legal"], z["legal_at"],
                 [str(g) for g in z["games"]]), settings


def encode_query(views, moves, legal, mover_white, window=WINDOW, flip=True):
    """One model input from raw strings, in exactly the training format.

    views: the mover's observations before its last decisions, oldest first,
    ending with the current one; moves: the UCI moves it made at all but the
    current decision; legal: its legal UCI moves now. Returns (views [W,64],
    moves [W], valid [W], legal mask [4096]) as int64/bool numpy arrays and the
    class id of every legal move (promotions share their from/to class).
    """
    if len(moves) != len(views) - 1 or not views:
        raise ValueError("Need one more view than moves")
    mirror = flip and not mover_white
    views, moves = list(views)[-window:], list(moves)[-(window - 1):] if window > 1 else []
    n = len(views)
    out_views = np.full((window, 64), PAD, np.int64)
    out_moves = np.full(window, PAD_MOVE, np.int64)
    valid = np.zeros(window, bool)
    for k, v in enumerate(views):
        out_views[window - n + k] = [TOKEN[s] for s in (flip_view(v) if mirror else v)]
    for k, m in enumerate(moves):
        out_moves[window - n + k] = move_index(chess.Move.from_uci(m), mirror)
    valid[window - n:] = True
    classes = [move_index(chess.Move.from_uci(m), mirror) for m in legal]
    mask = np.zeros(MOVES, bool)
    mask[classes] = True
    return out_views, out_moves, valid, mask, classes
