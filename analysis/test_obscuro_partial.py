"""Exact partial-frontier regressions, independent finite EFG and derivatives."""
from dataclasses import replace
from fractions import Fraction as F
from math import prod
import unittest

from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_oracle import Chance, Decision, Terminal, normal_form, profile_metrics, solve_zero_sum
from analysis.obscuro_partial import (
    PartialBlueprint, PrefixReach, evaluate_partial, partial_reach_gift, partial_retained_root_groups,
)
from analysis.obscuro_resolve import UndefinedBlueprintValue
from analysis.obscuro_reuse import evaluate_profile, Reach
from analysis.test_obscuro_reuse import snapshot, terminal


def mixed(player=0, boundary_value=3):
    info = ('I', 'Ja') if player == 0 else ('Ia', 'J')
    other = ('I', 'Jb') if player == 0 else ('Ib', 'J')
    role = 'us' if player == 0 else 'opponent'
    nodes = (HistoryNode('a', 'expanded-hidden', info, role,
                         (Edge('L', 'al'), Edge('R', 'ar'))),
             HistoryNode('b', 'unexpanded-hidden', other, 'leaf', value_us=boundary_value),
             terminal('al', 2), terminal('ar', -2))
    old = snapshot(HistoryForest(nodes), {'a': F(1, 4), 'b': F(3, 4)},
                   {(player, info[player]): {'L': F(1, 4), 'R': F(3, 4)}})
    return PartialBlueprint(old, {'b': player})


def prefix_partial(actor=0, probability=F(1, 3), target_player=0):
    base = mixed(target_player)
    nodes = list(base.snapshot.forest.nodes)
    nodes += [HistoryNode('r', 'r', ('P0', 'P1'), 'us' if actor == 0 else 'opponent',
                         (Edge('enter', 'c'), Edge('out', 'out'))),
              HistoryNode('c', 'c', ('public-stage', 'chance-stage'), 'chance',
                          (Edge('world-a', 'a', F(1, 4)), Edge('world-b', 'b', F(3, 4)))),
              terminal('out', 0)]
    policies = base.snapshot.policy_map()
    policies[(actor, 'P0' if actor == 0 else 'P1')] = {'enter': probability, 'out': 1-probability}
    old = snapshot(HistoryForest(tuple(nodes)), {'r': 1}, policies)
    return PartialBlueprint(old, {'b': target_player})


def change(profile, player, info, distribution):
    old = profile.snapshot
    policies = old.policy_map()
    policies[(player, info)] = distribution
    return PartialBlueprint(snapshot(old.forest, dict(old.root_weights), policies,
                                     evidence=old.evidence_map()), profile.boundary_actors)


def oracle_profile(profile):
    nf = normal_form(profile.oracle_game())
    policies = profile.snapshot.policy_map()
    row = tuple(prod(policies[(0, info)][a] for info, a in plan.items()) for plan in nf.row_plans)
    column = tuple(prod(policies[(1, info)][a] for info, a in plan.items()) for plan in nf.column_plans)
    return nf, profile_metrics(nf.payoffs, row, column)


def old_gift():
    nodes = [HistoryNode('r', 'r', ('U0', 'J0'), 'opponent', (Edge('L', 'a'), Edge('R', 'b'))),
             HistoryNode('s', 's', ('U1', 'J0'), 'leaf', value_us=3),
             HistoryNode('a', 'a', ('I', 'Ja'), 'us', (Edge('go', 'al'),)),
             HistoryNode('b', 'b', ('I', 'Jb'), 'us', (Edge('go', 'br'),)),
             terminal('al', 2), terminal('br', -2)]
    old = snapshot(HistoryForest(tuple(nodes)), {'r': F(1, 4), 's': F(3, 4)},
                   {(1, 'J0'): {'L': F(1, 4), 'R': F(3, 4)}, (0, 'I'): {'go': 1}})
    return PartialBlueprint(old, {'s': 1})


def prefixed(*, our=F(1, 2), qa=F(1, 5), qb=F(3, 5), outside=F(2, 5), provenance='captured actual last root policies'):
    nodes = [HistoryNode('a', 'a', ('I', 'Ja'), 'us', (Edge('L', 'al'), Edge('R', 'ar'))),
             HistoryNode('b', 'b', ('I', 'Ja'), 'leaf', value_us=3),
             HistoryNode('c', 'c', ('I', 'Jb'), 'us', (Edge('L', 'cl'), Edge('R', 'cr'))),
             terminal('al', 2), terminal('ar', -2), terminal('cl', 4), terminal('cr', 0)]
    old = snapshot(HistoryForest(tuple(nodes)), {h: F(1, 3) for h in ('a', 'b', 'c')},
                   {(0, 'I'): {'L': F(1, 4), 'R': F(3, 4)}})
    prefix = PrefixReach({'a': Reach(F(1, 4), our, qa), 'b': Reach(F(3, 4), our, qa),
                          'c': Reach(1, our, qb)}, provenance, outside)
    return PartialBlueprint(old, {'b': 0}, prefix)


def explicit_prefix_oracle():
    # Actual strategic prefix: our enter/out, then opponent's J/exit choice.
    # Keeping I shared across J hides opponent's selected world. Prefix reach
    # collapse is valid for profile accounting, not for root deviations.
    a = Decision(0, 'I', (('L', Terminal(2)), ('R', Terminal(-2))))
    c = Decision(0, 'I', (('L', Terminal(4)), ('R', Terminal(0))))
    j = Decision(1, 'virtual-opponent', (
        ('Ja', Chance(((F(1, 4), a), (F(3, 4), Terminal(3))))),
        ('Jb', c), ('exit', Terminal(4))))
    game = Decision(0, 'virtual-own', (('enter', j), ('out', Terminal(0))))
    return game


class PartialEvaluationTests(unittest.TestCase):
    def test_boundary_constant_in_every_action_cfv(self):
        p = mixed()
        with self.assertRaisesRegex(ValueError, 'acting and nonacting'):
            evaluate_profile(p.snapshot)  # Existing conservative P3 API unchanged.
        e = evaluate_partial(p)
        info = e.infoset_map()[(0, 'I')]
        self.assertEqual((e.root_value_us, info.cfv_us, info.normalizer), (2, 2, 1))
        self.assertEqual(dict(info.action_cfvs_us), {'L': F(11, 4), 'R': F(7, 4)})
        self.assertEqual(info.conditional_us, 2)
        self.assertEqual(info.histories, ('a', 'b'))
        self.assertTrue(info.acting)

    def test_opponent_cfvs_stay_in_our_utility_perspective(self):
        e = evaluate_partial(mixed(1))
        info = e.infoset_map()[(1, 'J')]
        self.assertEqual(dict(info.action_cfvs_us), {'L': F(11, 4), 'R': F(7, 4)})
        self.assertEqual(info.cfv_us, 2)
        nf, metrics = oracle_profile(mixed(1))
        self.assertEqual((metrics.value, metrics.best_column_value, metrics.column_gain), (2, F(7, 4), F(1, 4)))
        self.assertEqual(solve_zero_sum(nf.payoffs).value, F(7, 4))

    def test_constants_cancel_from_regret_advantages(self):
        small, large = (evaluate_partial(mixed(boundary_value=v)).infoset_map()[(0, 'I')]
                        for v in (3, 103))
        for action in ('L', 'R'):
            self.assertEqual(dict(small.action_cfvs_us)[action]-small.cfv_us,
                             dict(large.action_cfvs_us)[action]-large.cfv_us)
        self.assertEqual(dict(small.action_cfvs_us)['L']-small.cfv_us, F(3, 4))
        self.assertEqual(dict(small.action_cfvs_us)['R']-small.cfv_us, F(-1, 4))

    def test_finite_game_value_and_exact_best_responses(self):
        p = mixed()
        nf, metrics = oracle_profile(p)
        self.assertEqual(metrics.value, evaluate_partial(p).root_value_us)
        self.assertEqual((metrics.best_row_value, metrics.row_gain, metrics.nash_gap),
                         (F(11, 4), F(3, 4), F(3, 4)))
        self.assertEqual(solve_zero_sum(nf.payoffs).value, F(11, 4))
        # The oracle game has a true terminal branch before I, not a hidden
        # world-specific copy of I's strategy or a fabricated continuation.
        self.assertEqual(len(nf.row_plans), 2)

    def test_two_player_hidden_action_equilibrium_matches_exact_oracle(self):
        nodes = [HistoryNode('a', 'a', ('I', 'Ja'), 'us', (Edge('L', 'l'), Edge('R', 'r'))),
                 HistoryNode('b', 'b', ('I', 'Jb'), 'leaf', value_us=3),
                 HistoryNode('l', 'l', ('ownL', 'J'), 'opponent', (Edge('C', 'lc'), Edge('D', 'ld'))),
                 HistoryNode('r', 'r', ('ownR', 'J'), 'opponent', (Edge('C', 'rc'), Edge('D', 'rd'))),
                 terminal('lc', 3), terminal('ld', -1), terminal('rc', -2), terminal('rd', 2)]
        old = snapshot(HistoryForest(tuple(nodes)), {'a': F(1, 4), 'b': F(3, 4)},
            {(0, 'I'): {'L': F(1, 2), 'R': F(1, 2)},
             (1, 'J'): {'C': F(3, 8), 'D': F(5, 8)}})
        p = PartialBlueprint(old, {'b': 0})
        nf, metrics = oracle_profile(p)
        self.assertEqual((metrics.value, metrics.nash_gap), (F(19, 8), 0))
        equilibrium = solve_zero_sum(nf.payoffs)
        self.assertEqual((equilibrium.value, sorted(equilibrium.row), sorted(equilibrium.column)),
                         (F(19, 8), [F(1, 2), F(1, 2)], [F(3, 8), F(5, 8)]))
        e = evaluate_partial(p)
        self.assertEqual(e.root_value_us, equilibrium.value)
        self.assertEqual(dict(e.infoset_map()[(0, 'I')].action_cfvs_us),
                         {'L': F(19, 8), 'R': F(19, 8)})
        self.assertEqual(dict(e.infoset_map()[(1, 'J')].action_cfvs_us),
                         {'C': F(1, 8), 'D': F(1, 8)})

    def test_our_sequence_reach_multiplies_global_policy_derivative(self):
        p = prefix_partial()
        before = evaluate_partial(p)
        info = before.infoset_map()[(0, 'I')]
        self.assertEqual(info.sequence_reach, F(1, 3))
        self.assertEqual(info.cfv_us, 2)
        self.assertEqual(before.root_value_us, F(2, 3))
        for q in (F(0), F(1, 10), F(2, 5), F(1)):
            after = evaluate_partial(change(p, 0, 'I', {'L': q, 'R': 1-q})).root_value_us
            predicted = info.sequence_reach*(q*F(11, 4)+(1-q)*F(7, 4)-info.cfv_us)
            self.assertEqual(after-before.root_value_us, predicted)

    def test_opponent_sequence_reach_and_zero_sum_policy_derivative(self):
        p = prefix_partial(actor=1, probability=F(2, 5), target_player=1)
        before = evaluate_partial(p)
        info = before.infoset_map()[(1, 'J')]
        self.assertEqual(info.sequence_reach, F(2, 5))
        self.assertEqual((info.normalizer, info.cfv_us), (1, 2))
        after = evaluate_partial(change(p, 1, 'J', {'L': 0, 'R': 1})).root_value_us
        self.assertEqual(after-before.root_value_us, info.sequence_reach*(F(7, 4)-2))

    def test_zero_own_reach_keeps_counterfactual_advantage(self):
        p = prefix_partial(probability=0)
        e = evaluate_partial(p)
        info = e.infoset_map()[(0, 'I')]
        self.assertEqual((e.root_value_us, info.sequence_reach), (0, 0))
        self.assertEqual((info.normalizer, info.cfv_us, info.conditional_us), (1, 2, 2))
        self.assertEqual(dict(info.action_cfvs_us)['L']-info.cfv_us, F(3, 4))

    def test_zero_opponent_reach_has_no_conditional_fallback(self):
        p = prefix_partial(actor=1, probability=0)
        info = evaluate_partial(p).infoset_map()[(0, 'I')]
        self.assertEqual((info.normalizer, info.cfv_us), (0, 0))
        self.assertIsNone(info.conditional_us)
        self.assertEqual(dict(info.action_cfvs_us), {'L': 0, 'R': 0})

    def test_node_reaches_include_chance_and_separate_player_realizations(self):
        e = evaluate_partial(prefix_partial(actor=1, probability=F(2, 5)))
        leaf = e.node_map()['ar']
        self.assertEqual((leaf.reach.chance, leaf.reach.us, leaf.reach.opponent),
                         (F(1, 4), F(3, 4), F(2, 5)))
        self.assertEqual(leaf.reach.counterfactual(0), F(1, 10))
        self.assertEqual(leaf.reach.counterfactual(1), F(3, 16))

    def test_all_boundary_private_frontiers_have_values_but_no_actions(self):
        nodes = (HistoryNode('a', 'a', ('I', 'J'), 'leaf', value_us=-2),
                 HistoryNode('b', 'b', ('I', 'J'), 'leaf', value_us=4))
        p = PartialBlueprint(snapshot(HistoryForest(nodes), {'a': F(1, 3), 'b': F(2, 3)}, {}),
                             {'a': 0, 'b': 0})
        e = evaluate_partial(p)
        for key in ((0, 'I'), (1, 'J')):
            info = e.infoset_map()[key]
            self.assertEqual((info.cfv_us, info.normalizer, info.conditional_us), (2, 1, 2))
            self.assertFalse(info.acting)
            self.assertEqual(info.action_cfvs_us, ())
        self.assertEqual(oracle_profile(p)[1].value, 2)

    def test_fully_expanded_profile_agrees_with_existing_p3(self):
        p = mixed()
        forest = HistoryForest(tuple(n for n in p.snapshot.forest.nodes if n.history != 'b'))
        old = snapshot(forest, {'a': 1}, p.snapshot.policy_map())
        actual = evaluate_partial(PartialBlueprint(old, {}))
        expected = evaluate_profile(old)
        self.assertEqual(actual.root_value_us, expected.root_value_us)
        self.assertEqual(actual.nodes, expected.nodes)
        self.assertEqual(actual.infosets, expected.infosets)

    def test_boundary_does_not_receive_fabricated_policy_or_reach(self):
        p = mixed()
        self.assertEqual(set(p.snapshot.policy_map()), {(0, 'I')})
        boundary = evaluate_partial(p).node_map()['b']
        self.assertEqual((boundary.value_us, boundary.reach.us, boundary.reach.opponent), (3, 1, 1))
        self.assertEqual(boundary.reach.chance, F(3, 4))


class ValidationTests(unittest.TestCase):
    def test_explicit_boundary_actor_metadata_is_complete_and_typed(self):
        p = mixed()
        for bad in ({}, {'b': 0, 'a': 0}, {'b': True}, {'b': 2}, {'b': None}, [('b', 0), ('b', 0)], [('b',)]):
            with self.assertRaises(ValueError):
                PartialBlueprint(p.snapshot, bad)
        with self.assertRaises(TypeError):
            evaluate_partial(p.snapshot)

    def test_boundary_actor_cannot_contradict_shared_private_turn(self):
        with self.assertRaisesRegex(ValueError, 'whether this player has the move'):
            PartialBlueprint(mixed().snapshot, {'b': 1})

    def test_unexpanded_only_shared_private_turn_still_must_agree(self):
        f = HistoryForest((HistoryNode('a', 'a', ('I', 'J'), 'leaf', value_us=1),
                           HistoryNode('b', 'b', ('I', 'J'), 'leaf', value_us=0)))
        with self.assertRaises(ValueError):
            PartialBlueprint(snapshot(f, {'a': F(1, 2), 'b': F(1, 2)}, {}), {'a': 0, 'b': 1})

    def test_public_terminal_cannot_hide_in_continuing_private_frontier(self):
        p = mixed()
        nodes = tuple(replace(n, role='terminal') if n.history == 'b' else n for n in p.snapshot.forest.nodes)
        old = snapshot(HistoryForest(nodes), dict(p.snapshot.root_weights), p.snapshot.policy_map())
        with self.assertRaisesRegex(ValueError, 'Public terminal'):
            PartialBlueprint(old, {})

    def test_read_only_capture_copies_actor_mapping_and_defensive_views(self):
        raw = {'b': 0}
        p = PartialBlueprint(mixed().snapshot, raw)
        before = p.profile_id
        raw['b'] = 1
        p.boundary_map()['b'] = 1
        self.assertEqual(p.boundary_map(), {'b': 0})
        self.assertEqual(p.profile_id, before)
        self.assertEqual(evaluate_partial(p), evaluate_partial(p))

    def test_same_fen_cannot_replace_distinct_private_evidence(self):
        p = mixed()
        nodes = tuple(replace(n, state='same-FEN') for n in p.snapshot.forest.nodes)
        old = snapshot(HistoryForest(nodes), dict(p.snapshot.root_weights), p.snapshot.policy_map())
        e = evaluate_partial(PartialBlueprint(old, {'b': 0}))
        self.assertEqual(e.infoset_map()[(0, 'I')].histories, ('a', 'b'))
        self.assertEqual(e.infoset_map()[(1, 'Ja')].histories, ('a',))
        self.assertEqual(e.infoset_map()[(1, 'Jb')].histories, ('b',))

    def test_reordering_histories_and_mapping_preserves_profile_identity(self):
        p = mixed()
        old = snapshot(HistoryForest(tuple(reversed(p.snapshot.forest.nodes))),
                       dict(reversed(p.snapshot.root_weights)), p.snapshot.policy_map(), version='other')
        other = PartialBlueprint(old, [('b', 0)])
        self.assertEqual(evaluate_partial(p), evaluate_partial(other))


class PartialGiftAndGroupTests(unittest.TestCase):
    def test_partial_ancestor_gift_cancels_boundary_constants(self):
        p = old_gift()
        gift = partial_reach_gift(p, ('a',))
        self.assertEqual(gift.value_us, F(3, 4))
        self.assertEqual(gift.profile_id, p.profile_id)
        self.assertEqual((gift.terms[0].cfv_us, gift.terms[0].action_cfv_us), (2, F(11, 4)))
        groups = partial_retained_root_groups(p, ('a', 'b'))
        a = next(g for g in groups if g.infoset == 'Ja')
        self.assertEqual((a.alternate_us, a.opponent_sequence_reach), (F(5, 4), F(1, 4)))
        self.assertEqual(a.chance, (('a', F(1)),))

    def test_root_group_can_mix_expanded_and_boundary_members(self):
        p = mixed(1)
        group, = partial_retained_root_groups(p, ('a', 'b'))
        self.assertEqual(group.histories, ('a', 'b'))
        self.assertEqual(group.chance, (('a', F(1, 4)), ('b', F(3, 4))))
        self.assertEqual((group.alternate_us, group.opponent_sequence_reach), (2, 1))
        self.assertEqual(group.gift.value_us, 0)

    def test_retained_opponent_group_must_be_complete(self):
        with self.assertRaisesRegex(ValueError, 'complete old opponent'):
            partial_retained_root_groups(mixed(1), ('a',))

    def test_zero_cf_retained_group_requires_explicit_external_fallback(self):
        with self.assertRaises(UndefinedBlueprintValue):
            partial_retained_root_groups(prefix_partial(probability=0), ('a', 'b'))

    def test_invalid_frontier_and_gift_paths_rejected(self):
        p = old_gift()
        for bad in ((), ('a', 'a'), ('missing',), ('r', 'a')):
            with self.assertRaises(ValueError):
                partial_retained_root_groups(p, bad)
        with self.assertRaisesRegex(ValueError, 'remembered ancestor sequence'):
            partial_reach_gift(p, ('a', 'b'))


class PrefixReachTests(unittest.TestCase):
    def test_nonuniform_virtual_root_reaches_are_not_chance_or_double_weighted(self):
        p = prefixed()
        e = evaluate_partial(p)
        ours = e.infoset_map()[(0, 'I')]
        self.assertEqual((e.root_value_us, ours.normalizer, ours.cfv_us, ours.conditional_us),
                         (F(9, 10), F(4, 5), 1, F(5, 4)))
        self.assertEqual(ours.sequence_reach, F(1, 2))
        self.assertEqual(dict(ours.action_cfvs_us), {'L': F(59, 20), 'R': F(7, 20)})
        opp = e.infoset_map()[(1, 'Ja')]
        self.assertEqual((opp.sequence_reach, opp.normalizer, opp.cfv_us, opp.conditional_us),
                         (F(1, 5), F(1, 2), 1, 2))
        self.assertEqual(e.node_map()['b'].reach, Reach(F(3, 4), F(1, 2), F(1, 5)))
        groups = partial_retained_root_groups(p, ('a', 'b', 'c'))
        ja = next(g for g in groups if g.infoset == 'Ja')
        self.assertEqual(ja.opponent_sequence_reach, F(1, 5))  # Once, not twice for a/b.
        self.assertEqual(ja.chance, (('a', F(1, 4)), ('b', F(3, 4))))
        self.assertEqual(ja.alternate_us, 2)

    def test_prefix_accounting_matches_explicit_strategic_root_game(self):
        p = prefixed()
        nf = normal_form(explicit_prefix_oracle())
        policies = {(0, 'virtual-own'): {'enter': F(1, 2), 'out': F(1, 2)},
                    (0, 'I'): {'L': F(1, 4), 'R': F(3, 4)},
                    (1, 'virtual-opponent'): {'Ja': F(1, 5), 'Jb': F(3, 5), 'exit': F(1, 5)}}
        row = tuple(prod(policies[(0, i)][a] for i, a in plan.items()) for plan in nf.row_plans)
        column = tuple(prod(policies[(1, i)][a] for i, a in plan.items()) for plan in nf.column_plans)
        metrics = profile_metrics(nf.payoffs, row, column)
        self.assertEqual(metrics.value, evaluate_partial(p).root_value_us)
        # Full-game BR may also change virtual-own, so it is NOT a certificate
        # for only the collapsed continuation with fixed prefix factors.
        self.assertEqual(metrics.best_row_value, F(15, 4))
        self.assertGreater(metrics.row_gain, F(39, 40))
        with self.assertRaisesRegex(ValueError, 'not a chance-root game'):
            p.oracle_game()

    def test_only_below_prefix_policy_derivatives_use_captured_own_reach(self):
        p = prefixed()
        before = evaluate_partial(p)
        info = before.infoset_map()[(0, 'I')]
        for q in (F(0), F(1, 10), F(1, 2), F(1)):
            old = p.snapshot
            policies = old.policy_map()
            policies[(0, 'I')] = {'L': q, 'R': 1-q}
            changed = PartialBlueprint(snapshot(old.forest, dict(old.root_weights), policies,
                evidence=old.evidence_map()), p.boundary_actors, p.prefix_reach)
            actual = evaluate_partial(changed).root_value_us-before.root_value_us
            expected = info.sequence_reach*(q*F(59, 20)+(1-q)*F(7, 20)-info.cfv_us)
            self.assertEqual(actual, expected)

    def test_zero_our_prefix_preserves_our_conditional_but_not_opponent_conditional(self):
        p = prefixed(our=0, outside=0)
        e = evaluate_partial(p)
        info = e.infoset_map()[(0, 'I')]
        self.assertEqual((e.root_value_us, info.sequence_reach, info.cfv_us, info.conditional_us),
                         (0, 0, 1, F(5, 4)))
        opp = e.infoset_map()[(1, 'Ja')]
        self.assertEqual((opp.normalizer, opp.cfv_us), (0, 0))
        self.assertIsNone(opp.conditional_us)
        with self.assertRaises(UndefinedBlueprintValue):
            partial_retained_root_groups(p, ('a', 'b', 'c'))

    def test_zero_opponent_prefix_group_has_zero_sequence_not_fake_uniform_reach(self):
        p = prefixed(qa=0, outside=0)
        e = evaluate_partial(p)
        ours = e.infoset_map()[(0, 'I')]
        self.assertEqual((e.root_value_us, ours.normalizer, ours.conditional_us),
                         (F(3, 10), F(3, 5), 1))
        opp = e.infoset_map()[(1, 'Ja')]
        self.assertEqual((opp.sequence_reach, opp.normalizer, opp.conditional_us), (0, F(1, 2), 2))
        group = next(g for g in partial_retained_root_groups(p, ('a', 'b', 'c')) if g.infoset == 'Ja')
        self.assertEqual(group.opponent_sequence_reach, 0)

    def test_all_mass_on_neighbor_infoset_leaves_actual_current_conditional_undefined(self):
        old = prefixed(qa=0, outside=0)
        nodes = tuple(replace(n, infosets=('neighbor-I', n.infosets[1]))
                      if n.history == 'c' else n for n in old.snapshot.forest.nodes)
        policies = {(0, 'I'): {'L': F(1, 4), 'R': F(3, 4)},
                    (0, 'neighbor-I'): {'L': F(1, 4), 'R': F(3, 4)}}
        captured = snapshot(HistoryForest(nodes), dict(old.snapshot.root_weights), policies)
        p = PartialBlueprint(captured, {'b': 0}, old.prefix_reach)
        e = evaluate_partial(p)
        current = e.infoset_map()[(0, 'I')]
        self.assertEqual((current.normalizer, current.cfv_us), (0, 0))
        self.assertIsNone(current.conditional_us)
        self.assertEqual(e.root_value_us, F(3, 10))  # This is NOT a current-I fallback.
        self.assertEqual(e.infoset_map()[(0, 'neighbor-I')].conditional_us, 1)

    def test_outside_constant_changes_objective_only_not_node_or_conditional_values(self):
        a, b = prefixed(outside=0), prefixed(outside=7)
        ea, eb = evaluate_partial(a), evaluate_partial(b)
        self.assertEqual(eb.root_value_us-ea.root_value_us, 7)
        self.assertEqual(ea.nodes, eb.nodes)
        self.assertEqual(ea.infosets, eb.infosets)
        self.assertNotEqual(a.profile_id, b.profile_id)

    def test_fingerprint_includes_prefix_factors_and_capture_provenance(self):
        a, b = prefixed(), prefixed(provenance='different actual capture source')
        self.assertNotEqual(a.profile_id, b.profile_id)
        self.assertNotEqual(a.profile_id, prefixed(qa=F(1, 10)).profile_id)
        self.assertEqual(a.root_reach_map(), a.prefix_reach.root_map())
        a.root_reach_map()['a'] = Reach(0, 0, 0)
        self.assertEqual(a.root_reach_map()['a'], Reach(F(1, 4), F(1, 2), F(1, 5)))

    def test_virtual_prefix_does_not_fabricate_modeled_root_gifts(self):
        p = prefixed()
        gift = partial_reach_gift(p, ('a', 'b'))
        self.assertEqual(gift.terms, ())
        self.assertEqual(gift.value_us, 0)
        self.assertEqual(gift.profile_id, p.profile_id)

    def test_prefix_opponent_reach_multiplies_physical_own_sequence_but_not_own_cfv(self):
        old = old_gift()
        prefix = PrefixReach({'r': Reach(F(1, 4), F(1, 2), F(2, 5)),
                              's': Reach(F(3, 4), F(1, 2), F(2, 5))}, 'captured prior root enter weight')
        p = PartialBlueprint(old.snapshot, old.boundary_actors, prefix)
        e = evaluate_partial(p)
        self.assertEqual(e.root_value_us, F(2, 5))
        root = e.infoset_map()[(1, 'J0')]
        self.assertEqual((root.sequence_reach, root.normalizer, root.cfv_us), (F(2, 5), F(1, 2), 1))
        downstream = e.infoset_map()[(1, 'Ja')]
        self.assertEqual(downstream.sequence_reach, F(1, 10))  # q * own physical L probability.
        self.assertEqual(downstream.normalizer, F(1, 8))  # chance * ourprefix; excludes q and L.
        gift = partial_reach_gift(p, ('a',))
        # Conditional scale: CFV advantage 3/8 over the J0 normalizer 1/2.
        self.assertEqual(gift.value_us, F(3, 4))
        group = next(g for g in partial_retained_root_groups(p, ('a', 'b')) if g.infoset == 'Ja')
        self.assertEqual((group.opponent_sequence_reach, group.alternate_us), (F(1, 10), F(2)-F(3, 4)))

    def test_exact_root_coverage_group_chance_and_common_q_validated(self):
        p = prefixed()
        base = p.prefix_reach.root_map()
        invalid = [dict(base, missing=Reach(1, 1, 0)),
                   {h: r for h, r in base.items() if h != 'b'},
                   dict(base, b=Reach(F(1, 2), F(1, 2), F(1, 5))),
                   dict(base, b=Reach(F(3, 4), F(1, 2), F(1, 10)))]
        for raw in invalid:
            with self.assertRaises(ValueError):
                PartialBlueprint(p.snapshot, p.boundary_actors, PrefixReach(raw, 'captured'))
        for qa, qb in ((0, 0), (F(3, 4), F(3, 4))):
            with self.assertRaisesRegex(ValueError, 'total unique-group'):
                prefixed(qa=qa, qb=qb)

    def test_prefix_numbers_are_finite_nonnegative_and_probability_bounded(self):
        for reach in (Reach(-1, 1, 1), Reach(1, -1, 1), Reach(1, 1, 2),
                      Reach(float('nan'), 1, 1), Reach(1, float('inf'), 1), Reach(True, 1, 1)):
            with self.assertRaises(ValueError):
                PrefixReach({'a': reach}, 'actual capture')
        for bad in ('', '   ', None):
            with self.assertRaises(ValueError):
                PrefixReach({'a': Reach(1, 1, 1)}, bad)
        for bad in (float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                PrefixReach({'a': Reach(1, 1, 1)}, 'capture', bad)
        with self.assertRaises(ValueError):
            PrefixReach([('a', Reach(1, 1, 1)), ('a', Reach(1, 1, 1))], 'capture')

    def test_prefix_reaches_canonicalize_mutable_numeric_inputs(self):
        class MutableNumber:
            def __init__(self, value):
                self.value = value
            def __str__(self):
                return self.value
        x = MutableNumber('0.25')
        raw = {'a': Reach(x, 1, F(1, 5)), 'b': Reach(F(3, 4), 1, F(1, 5)),
               'c': Reach(1, 1, F(3, 5))}
        source = PrefixReach(raw, 'immutable capture')
        p = PartialBlueprint(prefixed().snapshot, {'b': 0}, source)
        before = p.profile_id
        x.value = '99'
        raw.clear()
        source.root_map().clear()
        self.assertEqual(source.root_map()['a'].chance, F(1, 4))
        self.assertEqual(p.profile_id, before)



if __name__ == '__main__':
    unittest.main()
