"""carry_root_specs / resolve_alphas reproduce the Fraction construction bit for bit."""
import random
import unittest
from fractions import Fraction

from analysis.obscuro_incremental_live import (carry_root_specs, carry_root_specs_reference,
                                               resolve_alphas, _dyadic)
from analysis.obscuro_resolve import RootGroup, resolve_distribution


def _value(rng):
    kind = rng.random()
    if kind < 0.1:
        return 0.0
    if kind < 0.2:
        return 1.0
    if kind < 0.3:
        return rng.random()*1e-12
    return rng.random()


def _groups(rng, count):
    out, h = [], 0
    for g in range(count):
        rows = []
        for _ in range(rng.choice([1, 1, 2, 3, 7])):
            h += 1
            rows.append((h, _value(rng), _value(rng), _value(rng)))
        if not any(c*u for _, c, u, _ in rows):
            rows[0] = (rows[0][0], 0.5, 0.25, rows[0][3])
        path = [('J%d' % i, 'a%d' % i, rng.uniform(-1, 1), rng.uniform(-1, 1))
                for i in range(rng.choice([0, 1, 2, 4]))]
        rng.shuffle(rows)
        out.append(('I%05d' % rng.randrange(10**5) + '-%d' % g, rows, rng.uniform(-1, 1), path))
    return out


class CarrySpecsTest(unittest.TestCase):
    def test_matches_fraction_reference(self):
        rng = random.Random(3)
        for trial in range(200):
            rows = _groups(rng, rng.choice([1, 2, 5, 40]))
            reset, fast = carry_root_specs(rows)
            ref_reset, groups, specs = carry_root_specs_reference(rows)
            self.assertIsNone(reset)
            self.assertIsNone(ref_reset)
            self.assertEqual([(i, c) for i, c, _, _ in fast], specs)
            self.assertEqual([a for _, _, a, _ in fast], [float(g.alternate_us) for g in groups])
            # C.3 alpha with some new singleton roots.
            extra = rng.choice([0, 1, 5])
            news = [RootGroup('N%d' % i, ('n%d' % i,), (('n%d' % i, Fraction(1)),), Fraction(0), Fraction(1), 'new')
                    for i in range(extra)]
            alpha = dict(resolve_distribution(groups+news).alpha)
            fast_alpha = resolve_alphas([g[3] for g in fast]+[(1, 0)]*extra)
            self.assertEqual(fast_alpha, [float(alpha[g.infoset]) for g in groups+news])

    def test_zero_reach_resets(self):
        rows = [('I', [(1, 0.0, 0.5, 0.5)], 0.1, [])]
        self.assertEqual(carry_root_specs(rows)[0], carry_root_specs_reference(rows)[0])
        self.assertIsNotNone(carry_root_specs(rows)[0])

    def test_all_zero_reach_alpha_is_uniform(self):
        groups = [RootGroup('A', ('a',), (('a', Fraction(1)),), Fraction(0), Fraction(0), 'x'),
                  RootGroup('B', ('b',), (('b', Fraction(1)),), Fraction(0), Fraction(0), 'x')]
        alpha = dict(resolve_distribution(groups).alpha)
        self.assertEqual(resolve_alphas([_dyadic(0.0), _dyadic(0.0)]), [float(alpha['A']), float(alpha['B'])])


if __name__ == '__main__':
    unittest.main()
