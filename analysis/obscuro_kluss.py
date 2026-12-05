"""Paper-derived P2 KLUSS continuation/supplementation reference for tiny games.

Knowledge hops use infoset equivalence only (B.2). Descendant closure is a
separate operation (C.6). This constructs explicit continuation scopes, not
the P4 Resolve/Maxmargin gadgets, and does not call the native Misty solver.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from types import MappingProxyType
import random

from analysis.obscuro_oracle import Chance, Decision, Terminal, rational


@dataclass(frozen=True)
class Edge:
    action: str
    child: str
    probability: Fraction | None = None  # Only chance edges have probabilities.


@dataclass(frozen=True)
class HistoryNode:
    history: str
    state: str  # May be shared by different histories; never used as an infoset.
    infosets: tuple[str, str]  # Both players, including the nonacting player.
    role: str  # us / opponent / chance / terminal / leaf
    edges: tuple[Edge, ...] = ()
    value_us: Fraction | None = None

    def __post_init__(self):
        object.__setattr__(self, "edges", tuple(self.edges))
        object.__setattr__(self, "infosets", tuple(self.infosets))


_TRUSTED_BUILD = contextvars.ContextVar("obscuro_trusted_build", default=False)


@contextmanager
def trusted_build():
    """Skip re-validating structures the live search built and checked itself.

    Used only by the live session with strict audits off (see
    OBSCURO_STRICT_AUDIT). Normalization still happens; invariant checks do not.
    """
    token = _TRUSTED_BUILD.set(True)
    try:
        yield
    finally:
        _TRUSTED_BUILD.reset(token)


def is_trusted_build():
    return _TRUSTED_BUILD.get()


@dataclass(frozen=True)
class HistoryForest:
    nodes: tuple[HistoryNode, ...]

    def __post_init__(self):
        object.__setattr__(self, "nodes", tuple(self.nodes))
        if _TRUSTED_BUILD.get():
            return
        by_id = self.indexed_nodes
        if not by_id or len(by_id) != len(self.nodes):
            raise ValueError("History IDs must be unique; forest cannot be empty")
        parents = {}
        actions_by_infoset = {}
        for node in self.nodes:
            if (not isinstance(node.history, str) or not node.history
                    or not isinstance(node.state, str) or not node.state
                    or len(node.infosets) != 2
                    or any(not isinstance(x, str) or not x for x in node.infosets)):
                raise ValueError("Nodes need explicit history/state IDs and both infoset IDs")
            if node.role not in ("us", "opponent", "chance", "terminal", "leaf"):
                raise ValueError("Unknown node role")
            labels = tuple(e.action for e in node.edges)
            if any(not isinstance(a, str) or not a for a in labels) or len(set(labels)) != len(labels):
                raise ValueError("Action labels must be nonempty and unique per node")
            if node.role in ("terminal", "leaf"):
                if node.edges or node.value_us is None:
                    raise ValueError("Terminal/leaf needs explicit value and no edges")
                rational(node.value_us)
            elif not node.edges or node.value_us is not None:
                raise ValueError("Decision/chance needs edges, not a fabricated boundary value")
            if node.role == "chance":
                if any(e.probability is None for e in node.edges):
                    raise ValueError("Chance probabilities must be explicit")
                probs = [rational(e.probability) for e in node.edges]
                if any(p < 0 for p in probs) or sum(probs) != 1:
                    raise ValueError("Invalid chance distribution")
            elif any(e.probability is not None for e in node.edges):
                raise ValueError("Only chance edges have probabilities")
            if node.role in ("us", "opponent"):
                player = 0 if node.role == "us" else 1
                key = (player, node.infosets[player])
                previous = actions_by_infoset.setdefault(key, frozenset(labels))
                if previous != frozenset(labels):
                    raise ValueError("Inconsistent actions in an acting infoset")
            for edge in node.edges:
                if edge.child not in by_id:
                    raise ValueError("Edge references a missing history")
                if edge.child in parents:
                    raise ValueError("Two paths cannot share one history ID; use distinct histories")
                parents[edge.child] = node.history
        # A history forest has no transpositions of history IDs, hence every
        # node must be reached once by walking from its parentless root.
        reached = set()
        pending = [n.history for n in self.nodes if n.history not in parents]
        while pending:
            history = pending.pop()
            if history in reached:
                raise ValueError("Cycle in history forest")
            reached.add(history)
            pending.extend(e.child for e in by_id[history].edges)
        if reached != set(by_id):
            raise ValueError("Cycle in history forest")

    @cached_property
    def indexed_nodes(self):
        """Read-only index; history identity/topology are immutable."""
        return MappingProxyType({node.history: node for node in self.nodes})

    def by_id(self):
        return dict(self.indexed_nodes)

    def knowledge_set(self, seeds, k):
        """I^k = histories at infoset-graph distance strictly less than k.

        Deliberately slow relational expansion, independent of Misty's BFS,
        tree-edge heuristics, board hashes and native keep-mask implementation.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("Knowledge order must be a positive integer")
        known = frozenset(seeds)
        by_id = self.indexed_nodes
        if not known or not known <= by_id.keys():
            raise ValueError("Seeds must be existing histories")
        for _ in range(k-1):
            partitions = [{by_id[h].infosets[p] for h in known} for p in (0, 1)]
            expanded = frozenset(n.history for n in self.nodes
                                 if any(n.infosets[p] in partitions[p] for p in (0, 1)))
            if expanded == known:
                break
            known = expanded
        return known

    def descendants(self, seeds):
        by_id = self.indexed_nodes
        reached = set(seeds)
        if not reached <= by_id.keys():
            raise ValueError("Unknown descendant seed")
        pending = list(reached)
        while pending:
            history = pending.pop()
            for edge in by_id[history].edges:
                if edge.child not in reached:
                    reached.add(edge.child)
                    pending.append(edge.child)
        return frozenset(reached)

    def subgame(self, current, *, k=2):
        """Retain desc(I^k), derive the frontier and keep neighboring decisions free.

        The caller supplies a complete current infoset of 'us', not a single
        actual hidden board. No blueprint freezing or root gadget is inserted.
        """
        current = frozenset(current)
        by_id = self.indexed_nodes
        if not current or not current <= by_id.keys():
            raise ValueError("Current infoset must contain existing histories")
        labels = {by_id[h].infosets[0] for h in current}
        if len(labels) != 1 or any(by_id[h].role != "us" for h in current):
            raise ValueError("Current histories must form one acting infoset of us")
        label = next(iter(labels))
        if current != frozenset(n.history for n in self.nodes if n.infosets[0] == label):
            raise ValueError("Supply the complete current infoset, not its actual state")
        knowledge = self.knowledge_set(current, k)
        active = self.descendants(knowledge)
        children = {e.child for n in self.nodes if n.history in active for e in n.edges}
        frontier = tuple(sorted(active - children))
        return ScopedContinuation(tuple(n for n in self.nodes if n.history in active),
                                  current, knowledge, active, frontier)


@dataclass(frozen=True)
class ScopedContinuation:
    nodes: tuple[HistoryNode, ...]
    current: frozenset[str]
    knowledge: frozenset[str]
    active: frozenset[str]
    frontier: tuple[str, ...]

    def opponent_root_partitions(self):
        by_id = {n.history: n for n in self.nodes}
        groups = {}
        for h in self.frontier:
            groups.setdefault(by_id[h].infosets[1], []).append(h)
        return {key: tuple(value) for key, value in sorted(groups.items())}

    def oracle_game(self, root_weights):
        """Materialize only the active continuations under explicit fixture weights.

        These weights are supplied by the fixture, NOT a claim that uniform
        chance replaces the later Resolve/Maxmargin root construction.
        """
        if set(root_weights) != set(self.frontier):
            raise ValueError("Weights must cover exactly the retained frontier")
        weights = {h: rational(root_weights[h]) for h in self.frontier}
        if any(p < 0 for p in weights.values()) or sum(weights.values()) != 1:
            raise ValueError("Invalid fixture root distribution")
        by_id = {n.history: n for n in self.nodes}

        def build(history):
            node = by_id[history]
            if node.role in ("terminal", "leaf"):
                return Terminal(rational(node.value_us))
            if node.role == "chance":
                return Chance(tuple((rational(e.probability), build(e.child)) for e in node.edges))
            player = 0 if node.role == "us" else 1
            return Decision(player, node.infosets[player],
                            tuple((e.action, build(e.child)) for e in node.edges))

        return Chance(tuple((weights[h], build(h)) for h in self.frontier))


@dataclass(frozen=True)
class RootHistory:
    history: str
    state: str
    our_infoset: str
    opponent_infoset: str
    opponent_singleton_assumed: bool = False


@dataclass(frozen=True)
class Supplementation:
    retained: tuple[RootHistory, ...]
    sampled: tuple[RootHistory, ...]
    target: int

    @property
    def roots(self):
        return self.retained + self.sampled


def supplement_current_infoset(retained, feasible_states, *, our_infoset, seed, minimum=256):
    """Preserve compatible current-I histories; sample only the shortfall.

    This takes current-infoset roots, NOT all KLUSS neighboring roots. State IDs
    refer to hypothetical feasible states supplied by the caller, not truth.
    Completeness/observation consistency are caller obligations until the native
    belief adapter exists. Existing opponent partitions are never rewritten.
    """
    retained = tuple(retained)
    states = tuple(feasible_states)
    if not isinstance(our_infoset, str) or not our_infoset:
        raise ValueError("Current infoset needs a nonempty identity")
    if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
        raise ValueError("Minimum must be a nonnegative integer")
    if (any(not isinstance(s, str) or not s for s in states)
            or len(set(states)) != len(states)):
        raise ValueError("Feasible state IDs must be unique nonempty strings")
    histories = {r.history for r in retained}
    if (len(histories) != len(retained) or any(
            any(not isinstance(x, str) or not x for x in (r.history, r.state, r.our_infoset, r.opponent_infoset))
            or r.our_infoset != our_infoset or r.state not in states for r in retained)):
        raise ValueError("Retained histories must be distinct and compatible with current I/belief")
    target = min(len(states), minimum)
    count = max(0, target - len(retained))
    excluded = {r.state for r in retained}
    available = sorted(set(states) - excluded)
    sampled_states = random.Random(seed).sample(available, count)
    opponent_infosets = {r.opponent_infoset for r in retained}
    sampled = []
    index = 0
    for state in sampled_states:
        while True:
            history = f"sample/{seed}/{index}"
            opponent = f"sampled-opponent/{history}"
            index += 1
            if history not in histories and opponent not in opponent_infosets:
                break
        histories.add(history)
        opponent_infosets.add(opponent)
        sampled.append(RootHistory(history, state, our_infoset, opponent, True))
    return Supplementation(retained, tuple(sampled), target)
