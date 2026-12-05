"""P4 exact regression games: gifts, grouped root probabilities and Resolve."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_oracle import Chance, Decision, Terminal, normal_form, profile_metrics, solve_zero_sum
from analysis.obscuro_resolve import (
    RootGroup, SharedContinuation, ResolveGadget, UndefinedBlueprintValue, GiftTerm, ReachGift,
    estimated_reach_gift, retained_root_groups, new_root_alternate_us,
    resolve_distribution, build_retained_resolve, continuation_infoset,
)
from analysis.obscuro_reuse import evaluate_profile
from analysis.test_obscuro_reuse import terminal, snapshot


def prior_choice():
    """Old opponent move with .9/.1 reach; our next infoset cannot see it."""
    nodes = (HistoryNode('r', 'r', ('before', 'O0'), 'opponent',
                         (Edge('a', 'a'), Edge('b', 'b'))),
             HistoryNode('a', 'a', ('I', 'Ja'), 'us', (Edge('L', 'aL'), Edge('R', 'aR'))),
             HistoryNode('b', 'b', ('I', 'Jb'), 'us', (Edge('L', 'bL'), Edge('R', 'bR'))),
             terminal('aL', 1), terminal('aR', -1), terminal('bL', -1), terminal('bR', 1))
    return snapshot(HistoryForest(nodes), {'r': 1},
                    {(1, 'O0'): {'a': F(9, 10), 'b': F(1, 10)},
                     (0, 'I'): {'L': F(1, 2), 'R': F(1, 2)}})


def gift_example():
    """F08: old q normalizer=.5; base CFV=.1, chosen x CFV=.4.

    On the conditional scale the gift is (.4-.1)/.5=.6. The later frontier a
    has conditional utility .6, so alt=.6-.6=0: the value at Q before the
    opponent's x, which is what we must still guarantee.
    """
    nodes = (HistoryNode('r', 'r', ('U0', 'P0'), 'us', (Edge('A', 'q'), Edge('B', 'other'))),
             HistoryNode('q', 'q', ('fog-q', 'Q'), 'opponent', (Edge('x', 'c'), Edge('y', 'y'))),
             HistoryNode('c', 'c', ('fog-c', 'after-x'), 'chance',
                         (Edge('first', 'a', F(1, 2)), Edge('second', 'a2', F(1, 2)))),
             HistoryNode('a', 'a', ('Ia', 'Ja'), 'us', (Edge('go', 'ta'),)),
             HistoryNode('a2', 'a2', ('Ia2', 'Ja2'), 'us', (Edge('go', 'ta2'),)),
             terminal('ta', F(3, 5)), terminal('ta2', 1), terminal('y', F(-2, 5)), terminal('other', 0))
    return snapshot(HistoryForest(nodes), {'r': 1},
        {(0, 'U0'): {'A': F(1, 2), 'B': F(1, 2)}, (1, 'Q'): {'x': F(1, 2), 'y': F(1, 2)},
         (0, 'Ia'): {'go': 1}, (0, 'Ia2'): {'go': 1}})


def multi_history_root():
    nodes = (HistoryNode('a', 'a', ('Ia', 'J'), 'us', (Edge('go', 'qa'),)),
             HistoryNode('b', 'b', ('Ib', 'J'), 'us', (Edge('go', 'qb'),)),
             HistoryNode('qa', 'qa', ('after-a', 'K'), 'opponent', (Edge('x', 'ax'), Edge('y', 'ay'))),
             HistoryNode('qb', 'qb', ('after-b', 'K'), 'opponent', (Edge('x', 'bx'), Edge('y', 'by'))),
             terminal('ax', 1), terminal('ay', -1), terminal('bx', -1), terminal('by', 1))
    return snapshot(HistoryForest(nodes), {'a': F(2, 5), 'b': F(3, 5)},
                    {(0, 'Ia'): {'go': 1}, (0, 'Ib'): {'go': 1},
                     (1, 'K'): {'x': F(1, 2), 'y': F(1, 2)}})


def fixture_group(info, history, alternate=0, reach=1):
    return RootGroup(info, (history,), ((history, F(1)),), F(alternate), F(reach), 'explicit fixture')


class GiftTests(unittest.TestCase):
    def test_f08_ancestor_cf_advantage_and_signs(self):
        old = gift_example()
        term = estimated_reach_gift(old, ['a']).terms[0]
        self.assertEqual((term.infoset, term.action), ('Q', 'x'))
        self.assertEqual((term.cfv_us, term.action_cfv_us, term.contribution_us), (F(1, 5), F(4, 5), F(3, 5)))
        group = retained_root_groups(old, ['a'])[0]
        self.assertEqual(group.alternate_us, 0)
        self.assertEqual(-group.alternate_us, 0)  # Opponent exit utility.

    def test_gift_is_a_conditional_value_advantage(self):
        # Same scale as the conditional alternate it lowers; the raw CFV
        # advantage (3/10) is shrunk by the J' reach normalizer.
        old = gift_example()
        self.assertEqual(estimated_reach_gift(old, ['a']).value_us, F(4, 5)-F(1, 5))
        self.assertNotEqual(estimated_reach_gift(old, ['a']).value_us, F(3, 10))

    def test_positive_part_is_applied_per_ancestor(self):
        nodes = (HistoryNode('r', 'r', ('U0', 'Q1'), 'opponent',
                             (Edge('x', 'q2'), Edge('stop', 'stop'))),
                 HistoryNode('q2', 'q2', ('U1', 'Q2'), 'opponent',
                             (Edge('good', 'a'), Edge('bad', 'b'))),
                 terminal('stop', -1), terminal('a', 1), terminal('b', -1))
        old = snapshot(HistoryForest(nodes), {'r': 1},
            {(1, 'Q1'): {'x': F(1, 2), 'stop': F(1, 2)},
             (1, 'Q2'): {'good': F(1, 2), 'bad': F(1, 2)}})
        gift = estimated_reach_gift(old, ['b'])
        self.assertEqual(tuple(t.contribution_us for t in gift.terms), (F(1, 2), 0))
        self.assertEqual(gift.value_us, F(1, 2))

    def test_our_actions_and_chance_are_not_gift_terms(self):
        gift = estimated_reach_gift(gift_example(), ['a'])
        self.assertEqual(len(gift.terms), 1)
        self.assertEqual(gift.terms[0].infoset, 'Q')

    def test_inconsistent_opponent_ancestor_sequences_fail(self):
        with self.assertRaisesRegex(ValueError, 'ancestor sequence'):
            estimated_reach_gift(prior_choice(), ['a', 'b'])

    def test_no_ancestor_gift_is_exact_zero(self):
        old = multi_history_root()
        self.assertEqual(estimated_reach_gift(old, ['a', 'b']).value_us, 0)

    def test_unknown_or_duplicate_gift_history_fails(self):
        for histories in ([], ['missing'], ['a', 'a']):
            with self.subTest(histories=histories), self.assertRaises(ValueError):
                estimated_reach_gift(gift_example(), histories)

    def test_gift_trace_captures_mutable_constructor_inputs(self):
        class MutableNumber:
            def __init__(self, value):
                self.value = value
            def __str__(self):
                return str(self.value)
        value = MutableNumber(1)
        terms = [GiftTerm('Q', 'x', 0, value, value)]
        gift = ReachGift('old-profile', ['a'], terms)
        group = RootGroup('Ja', ('a',), (('a', 1),), 0, 1, 'fixture', gift)
        shared = SharedContinuation(prior_choice(), (group,))
        value.value = 999
        terms.clear()
        self.assertEqual(shared.groups[0].gift.value_us, 1)
        self.assertEqual(shared.groups[0].gift.terms[0].action_cfv_us, 1)
        with self.assertRaisesRegex(ValueError, 'positive CFV advantage'):
            GiftTerm('Q', 'x', 0, 1, 2)
        with self.assertRaisesRegex(ValueError, 'exactly this root'):
            replace(group, gift=ReachGift('old', ('b',), ()))

    def test_f10_new_root_minimum_uses_our_utility_sign(self):
        self.assertEqual(new_root_alternate_us(F(7, 10), F(1, 5)), F(1, 5))
        self.assertEqual(new_root_alternate_us(F(-2, 5), F(1, 5)), F(-2, 5))
        with self.assertRaisesRegex(UndefinedBlueprintValue, 'First turn'):
            new_root_alternate_us(F(7, 10), None)


class RootDistributionTests(unittest.TestCase):
    def test_f09_old_opponent_sequence_reach_gives_nonuniform_alpha(self):
        groups = retained_root_groups(prior_choice(), ['a', 'b'])
        self.assertEqual(tuple(g.opponent_sequence_reach for g in groups), (F(9, 10), F(1, 10)))
        result = resolve_distribution(groups)
        self.assertEqual(dict(result.alpha), {'Ja': F(7, 10), 'Jb': F(3, 10)})
        self.assertIsNone(result.fallback)

    def test_f09_group_chance_uses_other_player_reach_and_not_cardinality(self):
        groups = retained_root_groups(multi_history_root(), ['a', 'b'])
        self.assertEqual(len(groups), 1)
        self.assertEqual(dict(groups[0].chance), {'a': F(2, 5), 'b': F(3, 5)})
        self.assertEqual(groups[0].opponent_sequence_reach, 1)
        self.assertEqual(dict(resolve_distribution(groups).alpha), {'J': 1})

    def test_within_group_chance_includes_our_nonuniform_realization_reach(self):
        nodes = (HistoryNode('r', 'r', ('U0', 'O0'), 'chance',
                             (Edge('a', 'pa', F(1, 2)), Edge('b', 'pb', F(1, 2)))),
                 HistoryNode('pa', 'pa', ('PA', 'P'), 'us', (Edge('go', 'a'), Edge('other', 'la'))),
                 HistoryNode('pb', 'pb', ('PB', 'P'), 'us', (Edge('go', 'b'), Edge('other', 'lb'))),
                 HistoryNode('a', 'a', ('IA', 'J'), 'us', (Edge('finish', 'ta'),)),
                 HistoryNode('b', 'b', ('IB', 'J'), 'us', (Edge('finish', 'tb'),)),
                 terminal('la', 0), terminal('lb', 0), terminal('ta', 1), terminal('tb', -1))
        old = snapshot(HistoryForest(nodes), {'r': 1},
            {(0, 'PA'): {'go': F(2, 5), 'other': F(3, 5)},
             (0, 'PB'): {'go': F(3, 5), 'other': F(2, 5)},
             (0, 'IA'): {'finish': 1}, (0, 'IB'): {'finish': 1}})
        evaluated = evaluate_profile(old).node_map()
        self.assertEqual(tuple(evaluated[h].reach.counterfactual(1) for h in ('a', 'b')),
                         (F(1, 5), F(3, 10)))
        group = retained_root_groups(old, ['a', 'b'])[0]
        self.assertEqual(dict(group.chance), {'a': F(2, 5), 'b': F(3, 5)})
        self.assertEqual(group.alternate_us, F(-1, 5))

    def test_all_zero_sequence_reach_reports_uniform_fallback(self):
        groups = (fixture_group('Ja', 'a', reach=0), fixture_group('Jb', 'b', reach=0))
        result = resolve_distribution(groups)
        self.assertEqual(dict(result.alpha), {'Ja': F(1, 2), 'Jb': F(1, 2)})
        self.assertIn('all historical', result.fallback)

    def test_uniform_floor_retains_zero_reach_group(self):
        groups = (fixture_group('Ja', 'a', reach=1), fixture_group('Jb', 'b', reach=0))
        self.assertEqual(dict(resolve_distribution(groups).alpha), {'Ja': F(3, 4), 'Jb': F(1, 4)})

    def test_zero_cf_reach_does_not_fabricate_a_conditional_blueprint(self):
        old = gift_example()
        policies = old.policy_map()
        policies[(0, 'U0')] = {'A': 0, 'B': 1}
        zero = snapshot(old.forest, dict(old.root_weights), policies)
        with self.assertRaisesRegex(UndefinedBlueprintValue, 'zero counterfactual'):
            retained_root_groups(zero, ['a'])

    def test_partial_opponent_infoset_and_overlapping_frontier_fail(self):
        with self.assertRaisesRegex(ValueError, 'complete old opponent'):
            retained_root_groups(multi_history_root(), ['a'])
        with self.assertRaisesRegex(ValueError, 'ancestor/descendant'):
            retained_root_groups(gift_example(), ['q', 'a'])

    def test_invalid_probability_reach_and_duplicate_group_fail(self):
        for chance, reach in (((('a', F(1, 2)),), 1), ((('a', F(1)),), -1),
                              ((('a', F(1)),), F(3, 2))):
            with self.subTest(chance=chance, reach=reach), self.assertRaises(ValueError):
                RootGroup('J', ('a',), chance, 0, reach, 'fixture')
        with self.assertRaises(ValueError):
            resolve_distribution((fixture_group('J', 'a'), fixture_group('J', 'b')))


class ResolveGameTests(unittest.TestCase):
    def test_single_root_exit_is_explicit_and_has_correct_sign(self):
        gadget = build_retained_resolve(gift_example(), ['a'])
        result = gadget.solve()
        self.assertEqual(result.equilibrium.value, 0)  # opponent exits at alt=0
        self.assertEqual(result.margin_objective_us, 0)
        self.assertEqual(profile_metrics(result.normal_form.payoffs, result.equilibrium.row,
                                         result.equilibrium.column).nash_gap, 0)

    def test_resolve_is_not_a_pure_action_ranking(self):
        # One shared our infoset, per-root singleton opponent infosets. This
        # matrix requires mixing to avoid negative truncated root margins.
        old = prior_choice()
        groups = (fixture_group('Ja', 'a', reach=1), fixture_group('Jb', 'b', reach=1))
        result = ResolveGadget(SharedContinuation(old, groups)).solve()
        self.assertEqual(result.equilibrium.value, 0)
        self.assertEqual(result.equilibrium.row, (F(1, 2), F(1, 2)))
        # Either pure row exposes one negative margin; a mixture does not.
        self.assertTrue(all(min(row) < 0 for row in result.normal_form.payoffs))

    def test_hidden_root_is_not_revealed_to_our_continuation_policy(self):
        old = prior_choice()
        groups = (fixture_group('Ja', 'a', alternate=1), fixture_group('Jb', 'b', alternate=1))
        shared = SharedContinuation(old, groups)
        normal = normal_form(ResolveGadget(shared).oracle_game())
        self.assertEqual(len(normal.row_plans), 2)
        self.assertTrue(all(set(p) == {continuation_infoset(0, 'I')} for p in normal.row_plans))
        self.assertEqual(solve_zero_sum(normal.payoffs).value, 0)
        # Deliberately wrong: clone our I for each hidden root, leaking J.
        wrong = Chance(tuple((F(1, 2), Decision(1, ('enter', g.infoset),
            (('exit', Terminal(F(1))), ('play', Decision(0, ('leaked', g.infoset),
             (('L', Terminal(1 if g.infoset == 'Ja' else -1)),
              ('R', Terminal(-1 if g.infoset == 'Ja' else 1)))))))) for g in groups))
        wrong_nf = normal_form(wrong)
        self.assertEqual(solve_zero_sum(wrong_nf.payoffs).value, 1)

    def test_opponent_recall_and_later_shared_infoset_are_preserved(self):
        gadget = build_retained_resolve(multi_history_root(), ['a', 'b'])
        nf = normal_form(gadget.oracle_game())
        self.assertEqual(len(nf.column_plans), 4)  # enter/exit and one shared K choice.
        self.assertTrue(all(set(p) == {('resolve-enter', 'J'), continuation_infoset(1, 'K')}
                            for p in nf.column_plans))
        self.assertEqual(solve_zero_sum(nf.payoffs).value, F(-1, 5))

    def test_continuation_is_immutable_and_shared_by_identity(self):
        old = prior_choice()
        continuation = SharedContinuation(old, retained_root_groups(old, ['a', 'b']))
        first, second = ResolveGadget(continuation), ResolveGadget(continuation)
        before = old.profile_fingerprint()
        self.assertIs(first.continuation, second.continuation)
        first.solve()
        self.assertEqual(old.profile_fingerprint(), before)

    def test_root_order_changes_neither_game_value_nor_alpha(self):
        old = prior_choice()
        groups = retained_root_groups(old, ['a', 'b'])
        a = ResolveGadget(SharedContinuation(old, groups))
        b = ResolveGadget(SharedContinuation(old, tuple(reversed(groups))))
        self.assertEqual(a.distribution, b.distribution)
        self.assertEqual(a.solve().equilibrium.value, b.solve().equilibrium.value)

    def test_continuation_rejects_wrong_partition_and_unknown_history(self):
        old = prior_choice()
        with self.assertRaisesRegex(ValueError, 'opponent partition'):
            SharedContinuation(old, (fixture_group('wrong', 'a'),))
        with self.assertRaisesRegex(ValueError, 'existing histories'):
            SharedContinuation(old, (fixture_group('missing', 'nope'),))


if __name__ == '__main__':
    unittest.main()
