"""Exact values for partially expanded private-history forests.

A search boundary is a constant utility of the CURRENT finite game, not an
expanded decision and not public game over. Private identities are retained.
When some members of a private frontier are expanded, the constant boundary
contribution is included in every action CFV; it therefore cancels in every
regret advantage. No neighboring subtree has to be expanded merely to make
this accounting well defined. This does not assign actions after a boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
import hashlib
import json

from analysis.obscuro_oracle import Chance, Decision, Terminal, rational
from analysis.obscuro_reuse import (
    BlueprintSnapshot, Reach, NodeEvaluation, InfosetEvaluation, ProfileEvaluation,
)
from analysis.obscuro_resolve import GiftTerm, ReachGift, RootGroup, UndefinedBlueprintValue


def _actor(node, boundary):
    if node.role == 'us':
        return 0
    if node.role == 'opponent':
        return 1
    if node.role == 'leaf':
        return boundary[node.history]
    return None


def _finite_fraction(value, name):
    try:
        if type(value) is bool:
            raise ValueError(name+' must be a finite number, not a boolean')
        return rational(value)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(name+' must be an exact finite number') from error


@dataclass(frozen=True)
class PrefixReach:
    """Captured virtual-opponent-root realization factors, not chance weights.

    The containing PartialBlueprint validates group coverage and subprobability
    mass. Provenance states where these factors were actually captured. It is
    not evidence for omitted earlier real-game actions or virtual-root gifts.
    """
    root_reaches: tuple
    provenance: str
    outside_value_us: Fraction = Fraction(0)

    def __post_init__(self):
        pairs = tuple(self.root_reaches.items() if hasattr(self.root_reaches, 'items')
                      else self.root_reaches)
        if (not isinstance(self.provenance, str) or not self.provenance.strip()
                or any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs)):
            raise ValueError('Explicit root reach pairs and nonempty capture provenance required')
        captured = []
        for history, reach in pairs:
            if not isinstance(history, str) or not history or not isinstance(reach, Reach):
                raise ValueError('Prefix roots need a history and Reach(chance,us,opponent)')
            chance, us, opponent = (_finite_fraction(getattr(reach, name), name)
                                    for name in ('chance', 'us', 'opponent'))
            if chance < 0 or not 0 <= us <= 1 or not 0 <= opponent <= 1:
                raise ValueError('Prefix chance must be nonnegative; player reaches must lie in [0,1]')
            captured.append((history, Reach(chance, us, opponent)))
        if not captured or len(dict(captured)) != len(captured):
            raise ValueError('Prefix roots must be nonempty and distinct')
        object.__setattr__(self, 'root_reaches', tuple(sorted(captured)))
        object.__setattr__(self, 'outside_value_us', _finite_fraction(self.outside_value_us, 'outside_value_us'))

    def root_map(self):
        return dict(self.root_reaches)

    def identity_data(self):
        return dict(roots=[(h, str(r.chance), str(r.us), str(r.opponent)) for h, r in self.root_reaches],
                    provenance=self.provenance, outside_value_us=str(self.outside_value_us))


@dataclass(frozen=True)
class PartialBlueprint:
    """Immutable old profile plus the real actor at EVERY unexpanded boundary.

    ``boundary_actors`` accepts a mapping or a sequence of (history, player).
    Both players' private identities and full old root paths stay in snapshot.
    No board/FEN is interpreted to invent the actor, identity, or prior reach.
    """
    snapshot: BlueprintSnapshot
    boundary_actors: tuple
    prefix_reach: PrefixReach | None = None

    def __post_init__(self):
        if not isinstance(self.snapshot, BlueprintSnapshot):
            raise TypeError('Expected an immutable BlueprintSnapshot')
        pairs = tuple(self.boundary_actors.items() if hasattr(self.boundary_actors, 'items')
                      else self.boundary_actors)
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise ValueError('Boundary actors need history/player pairs')
        if (any(not isinstance(h, str) or type(p) is not int or p not in (0, 1) for h, p in pairs)
                or len(dict(pairs)) != len(pairs)):
            raise ValueError('Boundary histories must be distinct with explicit player 0/1')
        leaves = {n.history for n in self.snapshot.forest.nodes if n.role == 'leaf'}
        if set(dict(pairs)) != leaves:
            raise ValueError('Boundary actors must cover exactly every unexpanded leaf')
        object.__setattr__(self, 'boundary_actors', tuple(sorted((h, p) for h, p in pairs)))
        if self.prefix_reach is not None:
            if not isinstance(self.prefix_reach, PrefixReach):
                raise TypeError('prefix_reach must be an explicit PrefixReach capture')
            reaches = self.prefix_reach.root_map()
            roots = {h for h, _ in self.snapshot.root_weights}
            if set(reaches) != roots:
                raise ValueError('Prefix reaches must cover exactly every forest root')
            groups = {}
            for h in sorted(roots):
                groups.setdefault(self.snapshot.forest.indexed_nodes[h].infosets[1], []).append(reaches[h])
            total_q = Fraction(0)
            for members in groups.values():
                q = {r.opponent for r in members}
                if len(q) != 1 or sum((r.chance for r in members), Fraction(0)) != 1:
                    raise ValueError('Each root opponent group needs one q and within-group chance mass one')
                total_q += next(iter(q))
            if not 0 < total_q <= 1:
                raise ValueError('Captured virtual root policy needs total unique-group q in (0,1]')
        # Validate role information without computing values/fingerprints.
        boundary = self.boundary_map()
        groups = {}
        for n in self.snapshot.forest.nodes:
            for player in (0, 1):
                groups.setdefault((player, n.infosets[player]), []).append(n)
        for (player, _), members in groups.items():
            terminals = [n.role == 'terminal' for n in members]
            if any(terminals) and not all(terminals):
                raise ValueError('Public terminal and continuing histories need distinct private evidence')
            if not all(terminals):
                moves = {_actor(n, boundary) == player for n in members}
                if len(moves) != 1:
                    raise ValueError('Private history must determine whether this player has the move')

    def boundary_map(self):
        return dict(self.boundary_actors)

    def root_reach_map(self):
        """Explicit captured factors, or the ordinary physical-root convention."""
        if self.prefix_reach is not None:
            return self.prefix_reach.root_map()
        return {h: Reach(p, Fraction(1), Fraction(1)) for h, p in self.snapshot.root_weights}

    @cached_property
    def profile_id(self):
        data = dict(snapshot=self.snapshot.profile_fingerprint(), boundary=self.boundary_actors)
        if self.prefix_reach is not None:
            data['prefix_reach'] = self.prefix_reach.identity_data()
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    def oracle_game(self):
        """The exact current finite game: unexpanded boundaries terminate now.

        This materialization is for tiny-game independent oracle checks, not
        an assumption that the remaining full chess game terminates here.
        """
        if self.prefix_reach is not None:
            raise ValueError('Captured root realization factors are not a chance-root game; model virtual decisions explicitly for oracle deviations')
        nodes = self.snapshot.forest.indexed_nodes
        def build(h):
            n = nodes[h]
            if n.role in ('leaf', 'terminal'):
                return Terminal(n.value_us)
            if n.role == 'chance':
                return Chance(tuple((e.probability, build(e.child)) for e in n.edges))
            player = 0 if n.role == 'us' else 1
            return Decision(player, n.infosets[player],
                            tuple((e.action, build(e.child)) for e in n.edges))
        return Chance(tuple((weight, build(h)) for h, weight in self.snapshot.root_weights))


def evaluate_partial(profile):
    """Read-only exact profile/reaches/CFVs, retaining complete private frontiers.

    All values are in player 0's utility perspective, including opponent CFVs.
    Own realization reach is common at an infoset, never summed over members.
    A zero counterfactual normalizer has conditional_us=None, never a fallback.
    """
    if not isinstance(profile, PartialBlueprint):
        raise TypeError('Expected PartialBlueprint with explicit boundary actors')
    # The profile is immutable: memoize (the live session evaluates the saved
    # profile after search and again when the next turn retains its roots).
    cached = profile.__dict__.get('_evaluation')
    if cached is not None:
        return cached
    trusted = profile.snapshot.__dict__.get('_trusted', False)
    result = (_evaluate_partial_float if trusted else _evaluate_partial)(profile)
    object.__setattr__(profile, '_evaluation', result)
    return result


def _evaluate_partial(profile):
    snapshot, boundary = profile.snapshot, profile.boundary_map()
    nodes, policies = snapshot.forest.indexed_nodes, snapshot.policy_map()
    values, reaches = {}, {}

    def backward(h):
        n = nodes[h]
        if n.role in ('leaf', 'terminal'):
            value = rational(n.value_us)
        elif n.role == 'chance':
            value = sum((rational(e.probability)*backward(e.child) for e in n.edges), Fraction(0))
        else:
            player = 0 if n.role == 'us' else 1
            value = sum((policies[(player, n.infosets[player])][e.action]*backward(e.child)
                         for e in n.edges), Fraction(0))
        values[h] = value
        return value

    def forward(h, reach):
        reaches[h] = reach
        n = nodes[h]
        for e in n.edges:
            chance, us, opponent = reach.chance, reach.us, reach.opponent
            if n.role == 'chance':
                chance *= rational(e.probability)
            elif n.role == 'us':
                us *= policies[(0, n.infosets[0])][e.action]
            else:
                opponent *= policies[(1, n.infosets[1])][e.action]
            forward(e.child, Reach(chance, us, opponent))

    root_reaches = profile.root_reach_map()
    root_value = sum((reach.chance*reach.us*reach.opponent*backward(h)
                      for h, reach in root_reaches.items()), Fraction(0))
    if profile.prefix_reach is not None:
        root_value += profile.prefix_reach.outside_value_us
    for h, reach in root_reaches.items():
        forward(h, reach)
    grouped = {}
    for n in nodes.values():
        for player in (0, 1):
            grouped.setdefault((player, n.infosets[player]), []).append(n.history)
    infosets = []
    for (player, info), histories in sorted(grouped.items()):
        histories = tuple(sorted(histories))
        own_reaches = {reaches[h].us if player == 0 else reaches[h].opponent for h in histories}
        if len(own_reaches) != 1:
            raise ValueError('Infoset lacks a common perfect-recall player sequence reach')
        expanded = tuple(h for h in histories if nodes[h].role == ('us' if player == 0 else 'opponent'))
        weights = {h: reaches[h].counterfactual(player) for h in histories}
        normalizer = sum(weights.values(), Fraction(0))
        cfv = sum((weights[h]*values[h] for h in histories), Fraction(0))
        actions = ()
        if expanded:
            # Validation above guarantees the remaining members are same-turn
            # unexpanded leaves, not a passive/opposite-turn/public terminal.
            labels = sorted(policies[(player, info)])
            action_values = {h: {e.action: values[e.child] for e in nodes[h].edges} for h in expanded}
            actions = tuple((a, sum((weights[h]*(action_values[h][a] if h in action_values else values[h])
                                      for h in histories), Fraction(0))) for a in labels)
            # A behavioral simplex must recover the current CFV. This invariant
            # exposes omitted constant boundaries and mismatched action labels.
            if sum((policies[(player, info)][a]*v for a, v in actions), Fraction(0)) != cfv:
                raise ArithmeticError('Action CFVs do not reconstruct the current infoset value')
        infosets.append(InfosetEvaluation(player, info, histories, bool(expanded), next(iter(own_reaches)),
            cfv, normalizer, cfv/normalizer if normalizer else None, actions))
    return ProfileEvaluation(profile.profile_id, root_value,
        tuple(NodeEvaluation(h, values[h], reaches[h]) for h in sorted(nodes)), tuple(infosets))


def _evaluate_partial_float(profile):
    """evaluate_partial for a trusted live snapshot, computed in floats.

    Same structure and meaning; results are exact Fractions of the float
    computation. The exact-arithmetic invariants (common own reach, action CFVs
    reconstructing the infoset CFV) are not re-checked: rounding makes exact
    equality meaningless here, and the strict path keeps them.
    """
    snapshot = profile.snapshot
    nodes = snapshot.forest.indexed_nodes
    policies = {(p.player, p.infoset): {a: float(v) for a, v in p.actions} for p in snapshot.policies}
    values, reaches = {}, {}
    stack = []

    def backward(h):
        n = nodes[h]
        if n.role in ('leaf', 'terminal'):
            value = float(n.value_us)
        elif n.role == 'chance':
            value = sum(float(e.probability)*backward(e.child) for e in n.edges)
        else:
            player = 0 if n.role == 'us' else 1
            sigma = policies[(player, n.infosets[player])]
            value = sum(sigma[e.action]*backward(e.child) for e in n.edges)
        values[h] = value
        return value

    root_reaches = profile.root_reach_map()
    root_value = 0.0
    for h, reach in root_reaches.items():
        c, u, o = float(reach.chance), float(reach.us), float(reach.opponent)
        root_value += c*u*o*backward(h)
        stack.append((h, c, u, o))
    if profile.prefix_reach is not None:
        root_value += float(profile.prefix_reach.outside_value_us)
    while stack:
        h, c, u, o = stack.pop()
        reaches[h] = (c, u, o)
        n = nodes[h]
        if n.role == 'chance':
            for e in n.edges:
                stack.append((e.child, c*float(e.probability), u, o))
        elif n.role == 'us':
            sigma = policies[(0, n.infosets[0])]
            for e in n.edges:
                stack.append((e.child, c, u*sigma[e.action], o))
        elif n.role == 'opponent':
            sigma = policies[(1, n.infosets[1])]
            for e in n.edges:
                stack.append((e.child, c, u, o*sigma[e.action]))
    grouped = {}
    for n in nodes.values():
        for player in (0, 1):
            grouped.setdefault((player, n.infosets[player]), []).append(n.history)
    F = Fraction
    infosets = []
    for (player, info), histories in sorted(grouped.items()):
        histories = tuple(sorted(histories))
        acting_role = 'us' if player == 0 else 'opponent'
        expanded = tuple(h for h in histories if nodes[h].role == acting_role)
        weights = {h: reaches[h][0]*(reaches[h][2] if player == 0 else reaches[h][1]) for h in histories}
        normalizer = sum(weights.values())
        cfv = sum(weights[h]*values[h] for h in histories)
        actions = ()
        if expanded:
            labels = sorted(policies[(player, info)])
            action_values = {h: {e.action: values[e.child] for e in nodes[h].edges} for h in expanded}
            actions = tuple((a, F(sum(weights[h]*(action_values[h][a] if h in action_values else values[h])
                                      for h in histories))) for a in labels)
        own = reaches[histories[0]][1 if player == 0 else 2]
        # Exact normalizer over the SAME Fraction reaches reported per node, so
        # derived within-infoset chance (reach/normalizer) sums to exactly 1.
        other = 2 if player == 0 else 1
        exact_norm = sum((F(reaches[h][0])*F(reaches[h][other]) for h in histories), F(0))
        infosets.append(InfosetEvaluation(player, info, histories, bool(expanded), F(own),
            F(cfv), exact_norm, F(cfv)/exact_norm if exact_norm else None, actions))
    node_evals = tuple(NodeEvaluation(h, F(values[h]), Reach(F(reaches[h][0]), F(reaches[h][1]), F(reaches[h][2])))
                       for h in sorted(nodes))
    return ProfileEvaluation(profile.profile_id, F(root_value), node_evals, tuple(infosets))


def _gift(profile, histories, evaluation):
    nodes = profile.snapshot.forest.indexed_nodes
    histories = tuple(sorted(histories))
    if not histories or len(set(histories)) != len(histories) or not set(histories) <= nodes.keys():
        raise ValueError('Gift histories must be distinct existing histories')
    parents = {e.child: (n.history, e.action) for n in nodes.values() for e in n.edges}
    paths = []
    for h in histories:
        path = []
        while h in parents:
            parent, action = parents[h]
            if nodes[parent].role == 'opponent':
                path.append((nodes[parent].infosets[1], action))
            h = parent
        paths.append(tuple(reversed(path)))
    if any(p != paths[0] for p in paths):
        raise ValueError('Opponent root group needs one remembered ancestor sequence')
    infosets = evaluation.infoset_map()
    terms = []
    for info, action in paths[0]:
        value = infosets[(1, info)]
        action_value = dict(value.action_cfvs_us)[action]
        terms.append(GiftTerm(info, action, value.cfv_us, action_value,
                              max(Fraction(0), action_value-value.cfv_us)))
    return ReachGift(evaluation.profile_id, histories, tuple(terms))


def partial_reach_gift(profile, histories):
    """Positive modeled-ancestor advantages from the OLD partial profile.

    A captured prefix changes realization weighting but does not reconstruct
    missing ancestor decisions or supply gifts at a virtual opponent root.
    """
    return _gift(profile, histories, evaluate_partial(profile))


def partial_retained_root_groups(profile, frontier):
    """Complete old opponent groups, conditional values/gifts and within-J chance.

    Uses the complete captured historical model, not a normalized new-root game.
    This intentionally rejects partial infoset groups and zero-CF conditionals.
    """
    evaluation = evaluate_partial(profile)
    nodes = profile.snapshot.forest.indexed_nodes
    frontier = tuple(sorted(frontier))
    if not frontier or len(set(frontier)) != len(frontier) or not set(frontier) <= nodes.keys():
        raise ValueError('Distinct existing frontier histories required')
    for h in frontier:
        if (profile.snapshot.forest.descendants((h,))-{h}) & set(frontier):
            raise ValueError('Root frontier cannot overlap along an ancestor path')
    grouped = {}
    for h in frontier:
        grouped.setdefault(nodes[h].infosets[1], []).append(h)
    infosets, node_values = evaluation.infoset_map(), evaluation.node_map()
    roots = []
    for info, histories in sorted(grouped.items()):
        value = infosets[(1, info)]
        if set(histories) != set(value.histories):
            raise ValueError('Retained roots must include the complete old opponent infoset')
        if not value.normalizer or value.conditional_us is None:
            raise UndefinedBlueprintValue('Opponent root has zero counterfactual reach')
        gift = _gift(profile, histories, evaluation)
        chance = tuple((h, node_values[h].reach.counterfactual(1)/value.normalizer) for h in histories)
        roots.append(RootGroup(info, tuple(histories), chance, value.conditional_us-gift.value_us,
            value.sequence_reach, 'retained old partial-profile conditional value minus reach gift', gift))
    return tuple(roots)
