"""OpponentScorer.score under a time limit: a slow model cannot spend the clock."""
import math
import time
import unittest

from opponent_model.scorer import OpponentScorer


def query(i, n=4):
    return ((i,), (i,), tuple('a%db%d' % (i, k) for k in range(n)))


class SlowScorer(OpponentScorer):
    """The real score() logic over a model that takes `delay` s per batch."""

    def __init__(self, delay, batch=8):
        super().__init__(None, 8, mover_white=False, batch=batch)
        self.delay, self.calls = delay, 0

    def _score(self, queries):
        self.calls += 1
        time.sleep(self.delay)
        return [[math.log(0.7)] + [math.log(0.1)] * (len(q[2]) - 1) for q in queries]


class ScoreDeadline(unittest.TestCase):
    def test_unbounded_scores_everything(self):
        s = SlowScorer(0.0)
        out = s.score([query(i) for i in range(20)])
        self.assertEqual(s.uniform, 0)
        self.assertTrue(all(abs(r[0] - math.log(0.7)) < 1e-12 for r in out))

    def test_past_deadline_gives_uniform_odds_without_running_the_model(self):
        s = SlowScorer(0.5)
        s.deadline = time.monotonic() - 1
        out = s.score([query(i, n=5) for i in range(20)])
        self.assertEqual(s.calls, 0)
        self.assertEqual(s.uniform, 20)
        self.assertTrue(all(len(r) == 5 and abs(math.fsum(math.exp(x) for x in r) - 1) < 1e-12 for r in out))

    def test_slow_model_stops_near_the_deadline(self):
        s = SlowScorer(0.1)   # 10 batches of 8 would take 1 s
        began = time.monotonic()
        s.score([query(i) for i in range(80)], deadline=began + 0.35)
        took = time.monotonic() - began
        # Batches stop once the next one (predicted from the slowest recent
        # batch) would cross the deadline: never more than one batch late.
        self.assertLess(took, 0.35 + 0.1 + 0.05)
        self.assertGreaterEqual(s.calls, 2)
        self.assertLess(s.calls, 10)
        self.assertEqual(s.uniform, 80 - 8 * s.calls)

    def test_heaviest_queries_are_scored_first(self):
        s = SlowScorer(0.05)
        out = s.score([query(i) for i in range(40)], deadline=time.monotonic() + 0.12)
        scored = [abs(r[0] - math.log(0.7)) < 1e-12 for r in out]
        k = scored.count(True)
        self.assertGreater(k, 0)
        self.assertEqual(scored, [True] * k + [False] * (40 - k))

    def test_scored_misses_are_cached_for_a_retry(self):
        s = SlowScorer(0.0)
        qs = [query(i) for i in range(16)]
        s.score(qs)
        calls = s.calls
        s.deadline = time.monotonic() - 1   # even with no time left
        out = s.score(qs)
        self.assertEqual(s.calls, calls)
        self.assertEqual(s.uniform, 0)
        self.assertTrue(all(abs(r[0] - math.log(0.7)) < 1e-12 for r in out))


if __name__ == '__main__':
    unittest.main()
