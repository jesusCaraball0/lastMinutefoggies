"""cap_carried: at most N retained histories, whole groups, largest reach first."""
import unittest

from analysis.obscuro_incremental_live import cap_carried


def group(info, hs, reach):
    n, d = float(reach).as_integer_ratio()
    return (info, [(h, 1.0 / len(hs)) for h in hs], 0.0, (n, d.bit_length() - 1))


class CapCarried(unittest.TestCase):
    def setUp(self):
        self.carried = [group('a', [1, 2, 3], 0.25), group('b', [4], 0.5), group('c', [5, 6], 0.125)]
        self.current = [1, 2, 3, 4, 5, 6]

    def test_no_cap(self):
        self.assertEqual(cap_carried(self.current, self.carried, None), (self.current, self.carried, 0))
        self.assertEqual(cap_carried(self.current, self.carried, 6)[2], 0)

    def test_keeps_heaviest_whole_groups_in_infoset_order(self):
        current, carried, cut = cap_carried(self.current, self.carried, 4)
        self.assertEqual([g[0] for g in carried], ['a', 'b'])
        self.assertEqual(current, [1, 2, 3, 4])
        self.assertEqual(cut, 2)

    def test_skips_a_group_that_does_not_fit(self):
        current, carried, cut = cap_carried(self.current, self.carried, 3)
        self.assertEqual([g[0] for g in carried], ['b', 'c'])   # b (1) then a (3) too big, c (2) fits
        self.assertEqual(current, [4, 5, 6])
        self.assertEqual(cut, 3)

    def test_zero(self):
        self.assertEqual(cap_carried(self.current, self.carried, 0), ([], [], 6))


if __name__ == '__main__':
    unittest.main()
