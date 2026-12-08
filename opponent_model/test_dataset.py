import json
from pathlib import Path
import tempfile
import unittest

import chess
import torch

from opponent_model.dataset import (MOVES, PAD, PAD_MOVE, SYMBOLS, OpponentMoveDataset, flip_view,
                                    game_sequences, split_by_game)

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / 'experiments/obscuro_perf/data/game3.json'


def _replay(gid, white_elo, black_elo):
    replay = json.loads(GAME.read_text())
    replay['id'] = gid
    replay['downloadMetadata'] = dict(whiteCurrentElo=white_elo, blackCurrentElo=black_elo)
    return replay


class Dataset(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        for gid, w, b in (('aaaaaaaa', 1800, 1500), ('bbbbbbbb', 1500, 1750), ('cccccccc', 1600, 1600),
                          ('dddddddd', 1900, 1900)):
            (self.dir / (gid + '.json')).write_text(json.dumps(_replay(gid, w, b)))
        self.paths = sorted(self.dir.glob('*.json'))

    def test_elo_filter_keeps_only_qualifying_movers(self):
        ds = OpponentMoveDataset(self.paths, min_elo=1700)
        frames = json.loads(GAME.read_text())['frames']
        white_moves = sum(1 for f in frames[1:] if f['ply'] % 2 == 1)
        black_moves = len(frames) - 1 - white_moves
        # a: White only, b: Black only, c: none, d: both.
        self.assertEqual(len(ds), white_moves + black_moves + white_moves + black_moves)
        self.assertTrue((ds.data.elo >= 1700).all())

    def test_views_moves_and_legal_match_the_replay(self):
        ds = OpponentMoveDataset(self.paths[:1], min_elo=None, flip=False, window=4)
        frames = json.loads(GAME.read_text())['frames']
        white = [i for i in range(len(ds)) if ds.data.plies[i] % 2 == 0]
        for k, i in enumerate(white):
            item = ds[i]
            ply = int(item['ply'])
            view = ''.join(SYMBOLS[t] for t in item['views'][-1].tolist())
            self.assertEqual(view, frames[ply]['white'])
            move = chess.Move.from_uci(frames[ply + 1]['move'])
            self.assertEqual(int(item['target']), move.from_square * 64 + move.to_square)
            self.assertTrue(item['legal'][item['target']])
            self.assertEqual(int(item['moves'][-1]), PAD_MOVE)
            # Window: up to 4 real rows, previous own moves in order.
            real = min(k + 1, 4)
            self.assertEqual(int(item['valid'].sum()), real)
            self.assertTrue((item['views'][:4 - real] == PAD).all())
            for back in range(1, real):
                prev = chess.Move.from_uci(frames[ply - 2 * back + 1]['move'])
                self.assertEqual(int(item['moves'][-1 - back]), prev.from_square * 64 + prev.to_square)

    def test_flip_makes_black_look_like_white(self):
        flipped = OpponentMoveDataset(self.paths[:1], min_elo=None, flip=True)
        plain = OpponentMoveDataset(self.paths[:1], min_elo=None, flip=False)
        for i in range(len(plain)):
            a, b = plain[i], flipped[i]
            if int(a['ply']) % 2 == 0:
                self.assertTrue(torch.equal(a['views'], b['views']))
                continue
            view = ''.join(SYMBOLS[t] for t in a['views'][-1].tolist())
            self.assertEqual(''.join(SYMBOLS[t] for t in b['views'][-1].tolist()), flip_view(view))
            src, dst = divmod(int(a['target']), 64)
            self.assertEqual(int(b['target']), (src ^ 56) * 64 + (dst ^ 56))
            self.assertTrue(b['legal'][b['target']])
            # Mirrored views: own pieces are upper case.
            self.assertTrue(any(c in 'PNBRQK' for c in flip_view(view)))

    def test_legal_mask_is_the_referee_set(self):
        replay = _replay('x', 2000, 2000)
        sides = game_sequences(replay, flip=False)
        first = sides[True]
        self.assertEqual(len(first['legal'][0]), 20)  # opening position
        self.assertLessEqual(max(max(l) for l in first['legal']), MOVES - 1)

    def test_bad_replay_is_skipped(self):
        bad = _replay('eeeeeeee', 2000, 2000)
        bad['frames'][3]['move'] = 'a1a8'
        path = self.dir / 'eeeeeeee.json'
        path.write_text(json.dumps(bad))
        ds = OpponentMoveDataset([path], min_elo=None)
        self.assertEqual(len(ds), 0)
        self.assertEqual(len(ds.skipped), 1)
        with self.assertRaises(ValueError):
            OpponentMoveDataset([path], min_elo=None, skip_bad=False)

    def test_cache_and_split(self):
        cache = self.dir / 'cache.npz'
        ds = OpponentMoveDataset(self.paths, min_elo=None, cache=cache)
        again = OpponentMoveDataset([], min_elo=None, cache=cache)
        self.assertEqual(len(ds), len(again))
        for i in (0, 7, len(ds) - 1):
            for key in ('views', 'moves', 'valid', 'legal', 'target'):
                self.assertTrue(torch.equal(ds[i][key], again[i][key]))
        with self.assertRaises(ValueError):
            OpponentMoveDataset([], min_elo=1700, cache=cache)
        parts = split_by_game(ds, (0.5, 0.25, 0.25), seed=1)
        self.assertEqual(sum(len(p) for p in parts), len(ds))
        owners = [{ds.data.games[i] for i in p.indices} for p in parts]
        self.assertFalse(owners[0] & owners[1] or owners[0] & owners[2] or owners[1] & owners[2])
        batch = torch.utils.data.default_collate([ds[i] for i in range(5)])
        self.assertEqual(tuple(batch['views'].shape), (5, 8, 64))
        self.assertEqual(tuple(batch['legal'].shape), (5, MOVES))


if __name__ == '__main__':
    unittest.main()
