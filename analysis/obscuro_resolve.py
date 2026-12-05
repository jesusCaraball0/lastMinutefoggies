"""P4 exact gifts, alternate values and explicit Resolve gadget reference.

The immutable OLD blueprint supplies historical paths/reaches/CFVs. Gadget
construction preserves the continuation's information constraints. No native
solver or production move policy is used here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from analysis.obscuro_oracle import Chance, Decision, Terminal, normal_form, rational, solve_zero_sum
from analysis.obscuro_reuse import BlueprintSnapshot, evaluate_profile


class UndefinedBlueprintValue(ValueError):
    """A required conditional value is undefined at zero counterfactual reach."""


@dataclass(frozen=True)
class GiftTerm:
    infoset: str
    action: str
    cfv_us: Fraction
    action_cfv_us: Fraction
    contribution_us: Fraction

    def __post_init__(self):
        for name in ("cfv_us", "action_cfv_us", "contribution_us"):
            object.__setattr__(self, name, rational(getattr(self, name)))
        if (not isinstance(self.infoset, str) or not self.infoset
                or not isinstance(self.action, str) or not self.action
                or self.contribution_us != max(Fraction(0), self.action_cfv_us-self.cfv_us)):
            raise ValueError("Gift term must record its exact positive CFV advantage")


@dataclass(frozen=True)
class ReachGift:
    profile_id: str
    histories: tuple[str, ...]
    terms: tuple[GiftTerm, ...]

    def __post_init__(self):
        object.__setattr__(self, "histories", tuple(sorted(self.histories)))
        object.__setattr__(self, "terms", tuple(self.terms))
        if (not isinstance(self.profile_id, str) or not self.profile_id or not self.histories
                or len(set(self.histories)) != len(self.histories)
                or any(not isinstance(h, str) or not h for h in self.histories)
                or any(not isinstance(term, GiftTerm) for term in self.terms)):
            raise ValueError("Gift trace needs immutable terms and distinct identified histories")

    @property
    def value_us(self):
        return sum((t.contribution_us for t in self.terms), Fraction(0))


def estimated_reach_gift(snapshot, histories):
    """C.2 positive ancestor CFV advantages, derived from actual old paths.

    An opponent root infoset's histories must share its remembered sequence of
    opponent decisions/actions. Chance and our actions are not gift terms.
    Each term is on the conditional scale of the alternate it lowers: the
    J' CFVs are divided by J's counterfactual reach normalizer. Unnormalized
    CFVs carry the old root weight times our reach (often ~0.1), which made
    the gift ~10x too small and left post-blunder alternates near +1.
    """
    return _estimated_reach_gift(snapshot, histories, evaluate_profile(snapshot))


def _estimated_reach_gift(snapshot, histories, evaluation):
    # Private batching helper: callers evaluate this same immutable snapshot
    # once. It cannot be used to substitute an externally supplied profile.
    histories = tuple(sorted(histories))
    nodes = snapshot.forest.indexed_nodes
    if not histories or len(set(histories)) != len(histories) or not set(histories) <= nodes.keys():
        raise ValueError("Gift histories must be distinct existing old-snapshot histories")
    parents = {e.child: (n.history, e.action) for n in nodes.values() for e in n.edges}
    paths = []
    for history in histories:
        path = []
        while history in parents:
            parent, action = parents[history]
            if nodes[parent].role == "opponent":
                path.append((nodes[parent].infosets[1], action))
            history = parent
        paths.append(tuple(reversed(path)))
    if any(path != paths[0] for path in paths):
        raise ValueError("Opponent root group lacks one perfect-recall ancestor sequence")
    values = evaluation.infoset_map()
    terms = tuple(conditional_gift_term(values[(1, info)], info, action) for info, action in paths[0])
    return ReachGift(evaluation.profile_id, histories, terms)


def conditional_gift_term(value, info, action):
    """C.2 gift term [u(J'a') - u(J')]^+ at an opponent ancestor infoset J',
    on the conditional value scale (CFVs divided by J's reach normalizer)."""
    norm = rational(value.normalizer)
    cfv, action_cfv = rational(value.cfv_us), rational(dict(value.action_cfvs_us)[action])
    if norm > 0:
        cfv, action_cfv = cfv/norm, action_cfv/norm
    else:
        cfv = action_cfv = Fraction(0)
    return GiftTerm(info, action, cfv, action_cfv, max(Fraction(0), action_cfv-cfv))


def new_root_alternate_us(leaf_us, previous_expected_us):
    """C.1/Fig.9 new singleton estimate; first turn has no prior value."""
    if previous_expected_us is None:
        raise UndefinedBlueprintValue("First turn needs an explicit initial-game construction, not a fabricated previous value")
    return min(rational(leaf_us), rational(previous_expected_us))


@dataclass(frozen=True)
class RootGroup:
    infoset: str
    histories: tuple[str, ...]
    chance: tuple[tuple[str, Fraction], ...]
    alternate_us: Fraction
    opponent_sequence_reach: Fraction
    provenance: str
    gift: ReachGift | None = None

    def __post_init__(self):
        object.__setattr__(self, "histories", tuple(sorted(self.histories)))
        object.__setattr__(self, "chance", tuple(sorted((h, rational(p)) for h, p in self.chance)))
        object.__setattr__(self, "alternate_us", rational(self.alternate_us))
        object.__setattr__(self, "opponent_sequence_reach", rational(self.opponent_sequence_reach))
        probabilities = dict(self.chance)
        if (not self.infoset or not self.provenance or not self.histories
                or len(set(self.histories)) != len(self.histories)
                or len(probabilities) != len(self.chance) or set(probabilities) != set(self.histories)
                or any(p < 0 for p in probabilities.values()) or sum(probabilities.values()) != 1
                or not 0 <= self.opponent_sequence_reach <= 1):
            raise ValueError("Invalid opponent root group/probabilities/reach")
        if self.gift is not None and (not isinstance(self.gift, ReachGift) or self.gift.histories != self.histories):
            raise ValueError("Root gift trace must refer to exactly this root group's histories")


def retained_root_groups(snapshot, frontier):
    """Build complete retained opponent infosets using their OLD profile values.

    Roots must be an antichain frontier. No arbitrary truncation of an old
    opponent infoset is accepted. Zero CF reach requires an explicit external
    fallback/new construction; this function never substitutes a zero value.
    """
    frontier = tuple(sorted(frontier))
    nodes = snapshot.forest.indexed_nodes
    if not frontier or len(set(frontier)) != len(frontier) or not set(frontier) <= nodes.keys():
        raise ValueError("Frontier must contain distinct existing histories")
    for h in frontier:
        if (snapshot.forest.descendants({h}) - {h}) & set(frontier):
            raise ValueError("Root frontier cannot contain ancestor/descendant pairs")
    grouped = {}
    for h in frontier:
        grouped.setdefault(nodes[h].infosets[1], []).append(h)
    evaluation = evaluate_profile(snapshot)
    infosets, node_values = evaluation.infoset_map(), evaluation.node_map()
    groups = []
    for info, histories in sorted(grouped.items()):
        value = infosets[(1, info)]
        if set(value.histories) != set(histories):
            raise ValueError("Retained root must include the complete old opponent infoset")
        if not value.normalizer or value.conditional_us is None:
            raise UndefinedBlueprintValue(f"Opponent root {info!r} has zero counterfactual reach")
        gift = _estimated_reach_gift(snapshot, histories, evaluation)
        within = tuple((h, node_values[h].reach.counterfactual(1) / value.normalizer)
                       for h in histories)
        groups.append(RootGroup(info, tuple(histories), within,
            value.conditional_us - gift.value_us, value.sequence_reach,
            "retained old profile conditional value minus estimated reach gift", gift))
    return tuple(groups)


@dataclass(frozen=True)
class ResolveDistribution:
    alpha: tuple[tuple[str, Fraction], ...]
    fallback: str | None


def resolve_distribution(groups):
    """C.3: half common opponent realization reach, half uniform over infosets."""
    groups = tuple(groups)
    if not groups or len({g.infoset for g in groups}) != len(groups):
        raise ValueError("Root infosets must be nonempty and unique")
    total = sum(g.opponent_sequence_reach for g in groups)
    uniform = Fraction(1, len(groups))
    if not total:
        return ResolveDistribution(tuple(sorted((g.infoset, uniform) for g in groups)),
                                   "uniform: all historical opponent root sequence reaches are zero")
    return ResolveDistribution(tuple(sorted((g.infoset, (g.opponent_sequence_reach/total + uniform)/2)
                                           for g in groups)), None)


def continuation_infoset(player, infoset):
    """Namespace without revealing the chosen root/history to the continuation."""
    return ("continuation", player, infoset)


@dataclass(frozen=True)
class SharedContinuation:
    """One immutable continuation snapshot/root grouping, reusable by both gadgets."""
    snapshot: BlueprintSnapshot
    groups: tuple[RootGroup, ...]

    def __post_init__(self):
        object.__setattr__(self, "groups", tuple(sorted(self.groups, key=lambda g: g.infoset)))
        resolve_distribution(self.groups)  # Validate unique group identity.
        nodes = self.snapshot.forest.indexed_nodes
        roots = [h for g in self.groups for h in g.histories]
        if len(set(roots)) != len(roots) or not set(roots) <= nodes.keys():
            raise ValueError("Continuation roots must be distinct existing histories")
        for g in self.groups:
            if any(nodes[h].infosets[1] != g.infoset for h in g.histories):
                raise ValueError("Root group must preserve the continuation's opponent partition")
        for h in roots:
            if (self.snapshot.forest.descendants({h}) - {h}) & set(roots):
                raise ValueError("Continuation roots must be an antichain")

    def node(self, history, *, shift_us=0):
        """Materialize a reference view; source topology/policies remain shared.

        P5 may use shift_us=-alternate_us for a Maxmargin payoff view. Original
        continuation infoset keys are unchanged across roots/gadget views.
        """
        nodes = self.snapshot.forest.indexed_nodes
        shift_us = rational(shift_us)

        def build(h):
            node = nodes[h]
            if node.role in ("terminal", "leaf"):
                return Terminal(rational(node.value_us) + shift_us)
            if node.role == "chance":
                return Chance(tuple((rational(e.probability), build(e.child)) for e in node.edges))
            player = 0 if node.role == "us" else 1
            return Decision(player, continuation_infoset(player, node.infosets[player]),
                            tuple((e.action, build(e.child)) for e in node.edges))
        return build(history)

    def group_game(self, group, *, shift_us=0):
        return Chance(tuple((p, self.node(h, shift_us=shift_us)) for h, p in group.chance))


@dataclass(frozen=True)
class ResolveGadget:
    continuation: SharedContinuation

    @property
    def distribution(self):
        return resolve_distribution(self.continuation.groups)

    @property
    def alternate_expectation_us(self):
        alpha = dict(self.distribution.alpha)
        return sum(alpha[g.infoset] * g.alternate_us for g in self.continuation.groups)

    def oracle_game(self):
        alpha = dict(self.distribution.alpha)
        return Chance(tuple((alpha[g.infoset], Decision(1, ("resolve-enter", g.infoset),
            (("exit", Terminal(g.alternate_us)),
             ("play", self.continuation.group_game(g))))) for g in self.continuation.groups))

    def solve(self):
        nf = normal_form(self.oracle_game())
        equilibrium = solve_zero_sum(nf.payoffs)
        return ResolveSolution(nf, equilibrium, equilibrium.value - self.alternate_expectation_us)


@dataclass(frozen=True)
class ResolveSolution:
    normal_form: object
    equilibrium: object
    margin_objective_us: Fraction


def build_retained_resolve(snapshot, frontier):
    return ResolveGadget(SharedContinuation(snapshot, retained_root_groups(snapshot, frontier)))
