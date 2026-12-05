"""P3 exact reference for private-history retention and immutable blueprints.

This is a tiny-game reference, independent of Misty's mutable native tree.
It never receives a distinguished actual hidden state. All utilities/CFVs are
in player 0's (our) perspective, even at opponent information sets.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
import hashlib
import json
import uuid

from analysis.obscuro_kluss import HistoryForest, ScopedContinuation, is_trusted_build
from analysis.obscuro_oracle import rational


@dataclass(frozen=True)
class PrivateEvent:
    kind: str
    value: str

    def __post_init__(self):
        if self.kind not in ("observation", "own_action") or not isinstance(self.value, str):
            raise ValueError("Private evidence must be an observation or own-action token")


_JSON_SAFE = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789?-/_.")


def _event_json(event, index):
    # Byte-identical to json.dumps((kind, value), separators=(",", ":")) for
    # values that need no escaping (board observations, UCI, game-over token).
    value = event.value
    if _JSON_SAFE.issuperset(value):
        body = '["%s","%s"]' % (event.kind, value)
    else:
        body = json.dumps((event.kind, value), separators=(",", ":"))
    return (("," if index else "") + body).encode()


@dataclass(frozen=True)
class PrivateHistory:
    events: tuple[PrivateEvent, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))
        if any(not isinstance(e, PrivateEvent) for e in self.events):
            raise TypeError("Expected typed private events")

    def __getstate__(self):
        # The incremental infoset-hash cache (a hashlib state) is derived data.
        state = dict(self.__dict__)
        state.pop("_sha_prefix", None)
        return state

    def sha_prefix(self):
        """sha256 state over the canonical JSON encoding minus its closing ']'.

        Children made by ``extended`` copy the parent's state and add one
        event, so the infoset ID costs O(1) per child instead of O(history).
        """
        state = self.__dict__.get("_sha_prefix")
        if state is None:
            state = hashlib.sha256(b"[")
            for i, e in enumerate(self.events):
                state.update(_event_json(e, i))
            object.__setattr__(self, "_sha_prefix", state)
        return state

    def extended(self, kind, value):
        """Trusted one-event append (types are this module's own) with hash reuse."""
        event = PrivateEvent(kind, value)
        new = object.__new__(PrivateHistory)
        object.__setattr__(new, "events", self.events + (event,))
        state = self.sha_prefix().copy()
        state.update(_event_json(event, len(self.events)))
        object.__setattr__(new, "_sha_prefix", state)
        return new

    def observe(self, token):
        return PrivateHistory(self.events + (PrivateEvent("observation", token),))

    def act(self, action):
        return PrivateHistory(self.events + (PrivateEvent("own_action", action),))

    def extends(self, earlier):
        return self.events[:len(earlier.events)] == earlier.events


@dataclass(frozen=True)
class HistoryEvidence:
    history: str
    private: tuple[PrivateHistory, PrivateHistory]

    def __post_init__(self):
        object.__setattr__(self, "private", tuple(self.private))
        if len(self.private) != 2 or any(not isinstance(x, PrivateHistory) for x in self.private):
            raise ValueError("Both players' private evidence must be explicit")


@dataclass(frozen=True)
class InfoPolicy:
    player: int
    infoset: str
    actions: tuple[tuple[str, Fraction], ...]

    def __post_init__(self):
        object.__setattr__(self, "actions", tuple((a, rational(p)) for a, p in self.actions))
        if self.player not in (0, 1) or not self.actions:
            raise ValueError("Policy needs player 0/1 and actions")
        if len(dict(self.actions)) != len(self.actions) or any(p < 0 for _, p in self.actions) or sum(p for _, p in self.actions) != 1:
            raise ValueError("Invalid policy distribution")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class BlueprintSnapshot:
    forest: HistoryForest
    root_weights: tuple[tuple[str, Fraction], ...]
    policies: tuple[InfoPolicy, ...]
    evidence: tuple[HistoryEvidence, ...]
    version: str
    objective: str

    def __post_init__(self):
        # HistoryForest validates numeric-like inputs but deliberately retains
        # them. A blueprint must own immutable numeric copies, including its
        # continuation utilities and internal chance probabilities.
        if is_trusted_build():
            # Live search output: values are already exact Fractions; keep the
            # forest and skip the invariant re-checks below.
            if any((n.value_us is not None and type(n.value_us) is not Fraction)
                   or any(e.probability is not None and type(e.probability) is not Fraction for e in n.edges)
                   for n in self.forest.nodes):
                object.__setattr__(self, "forest", HistoryForest(tuple(replace(n,
                    value_us=rational(n.value_us) if n.value_us is not None else None,
                    edges=tuple(replace(e, probability=rational(e.probability) if e.probability is not None else None)
                                for e in n.edges)) for n in self.forest.nodes)))
            object.__setattr__(self, "root_weights", tuple(sorted((h, rational(p)) for h, p in self.root_weights)))
            object.__setattr__(self, "policies", tuple(sorted(self.policies, key=lambda p: (p.player, p.infoset))))
            object.__setattr__(self, "evidence", tuple(sorted(self.evidence, key=lambda e: e.history)))
            object.__setattr__(self, "_trusted", uuid.uuid4().hex)
            return
        frozen_nodes = tuple(replace(n,
            value_us=rational(n.value_us) if n.value_us is not None else None,
            edges=tuple(replace(e, probability=rational(e.probability) if e.probability is not None else None)
                        for e in n.edges)) for n in self.forest.nodes)
        object.__setattr__(self, "forest", HistoryForest(frozen_nodes))
        object.__setattr__(self, "root_weights", tuple(sorted((h, rational(p)) for h, p in self.root_weights)))
        object.__setattr__(self, "policies", tuple(sorted(self.policies, key=lambda p: (p.player, p.infoset))))
        object.__setattr__(self, "evidence", tuple(sorted(self.evidence, key=lambda e: e.history)))
        if not isinstance(self.version, str) or not self.version or not isinstance(self.objective, str) or not self.objective:
            raise ValueError("Snapshot version/objective must be identified")
        by_id = self.forest.by_id()
        children = {e.child for node in self.forest.nodes for e in node.edges}
        roots = set(by_id) - children
        weights = dict(self.root_weights)
        if len(weights) != len(self.root_weights) or set(weights) != roots or any(p < 0 for p in weights.values()) or sum(weights.values()) != 1:
            raise ValueError("Root weights must explicitly cover the forest frontier")
        private = {e.history: e.private for e in self.evidence}
        if len(private) != len(self.evidence) or set(private) != set(by_id):
            raise ValueError("Evidence must cover each history exactly once")
        identity, reverse_identity, action_sets = {}, {}, {}
        for node in self.forest.nodes:
            for player in (0, 1):
                key = (player, node.infosets[player])
                events = private[node.history][player].events
                if identity.setdefault(key, events) != events:
                    raise ValueError("An infoset cannot merge distinct private histories")
                inverse = (player, events)
                if reverse_identity.setdefault(inverse, node.infosets[player]) != node.infosets[player]:
                    raise ValueError("Equal private histories cannot be split into different infosets")
            if node.role in ("us", "opponent"):
                player = 0 if node.role == "us" else 1
                action_sets[(player, node.infosets[player])] = {e.action for e in node.edges}
        policies = self.policy_map()
        if len(policies) != len(self.policies) or set(policies) != set(action_sets):
            raise ValueError("Exactly one policy per acting infoset is required")
        if any(set(policies[key]) != actions for key, actions in action_sets.items()):
            raise ValueError("Policy actions disagree with the game")
        # Enforce retained perfect recall directly on explicit evidence: every
        # edge preserves prior private knowledge and records the actor's action.
        for node in self.forest.nodes:
            for edge in node.edges:
                for player in (0, 1):
                    before = private[node.history][player]
                    after = private[edge.child][player]
                    if not after.extends(before):
                        raise ValueError("Private history lost prior evidence")
                    delta = after.events[len(before.events):]
                    actor = 0 if node.role == "us" else 1 if node.role == "opponent" else None
                    acts = tuple(e.value for e in delta if e.kind == "own_action")
                    if acts != ((edge.action,) if actor == player else ()):
                        raise ValueError("Edge evidence must record only the acting player's own action")
        # Evaluated information sets are frontiers, not overlapping visits to
        # one passive information state along the same path. Summing both an
        # ancestor and its descendant would double-count CF reach. The reference
        # requires explicit stage-distinguished evidence instead of silently
        # inventing first-hit semantics for such a representation.
        def validate_frontier(history, ancestors):
            node = by_id[history]
            if any(node.infosets[p] in ancestors[p] for p in (0, 1)):
                raise ValueError("Infoset members must be an antichain frontier; distinguish private stages")
            next_ancestors = tuple(ancestors[p] | {node.infosets[p]} for p in (0, 1))
            for edge in node.edges:
                validate_frontier(edge.child, next_ancestors)
        for root in roots:
            validate_frontier(root, (frozenset(), frozenset()))

    def policy_map(self):
        """Defensive copies; caller mutation cannot alter this snapshot."""
        return {(p.player, p.infoset): dict(p.actions) for p in self.policies}

    def evidence_map(self):
        return {e.history: e.private for e in self.evidence}

    def objective_fingerprint(self):
        # A trusted live snapshot gets a unique per-object identity instead of
        # hashing the whole tree; its receipts are only compared within a turn.
        trusted = self.__dict__.get("_trusted")
        if trusted:
            return "trusted-objective-" + trusted
        return self._objective_fingerprint

    @cached_property
    def _objective_fingerprint(self):
        """Order/version independent; includes utility, scope, roots and meanings.

        Policy changes do not change the game objective. Neither a new storage
        version nor mere enumeration order invalidates an otherwise equal game.
        """
        return _digest(dict(objective=self.objective,
            nodes=[(n.history, n.state, n.infosets, n.role, str(n.value_us),
                    sorted((e.action, e.child, str(e.probability)) for e in n.edges))
                   for n in sorted(self.forest.nodes, key=lambda n: n.history)],
            roots=[(h, str(p)) for h, p in self.root_weights],
            evidence=[(e.history, [[(x.kind, x.value) for x in ph.events] for ph in e.private])
                      for e in self.evidence]))

    def profile_fingerprint(self):
        trusted = self.__dict__.get("_trusted")
        if trusted:
            return "trusted-profile-" + trusted
        return self._profile_fingerprint

    @cached_property
    def _profile_fingerprint(self):
        return _digest(dict(game=self.objective_fingerprint(),
                            policy=[(p.player, p.infoset, sorted((a, str(v)) for a, v in p.actions)) for p in self.policies]))


def freeze_blueprint(forest, root_weights, policies, evidence, *, version, objective):
    """Freeze mutable caller mappings by copying into immutable records."""
    return BlueprintSnapshot(forest, tuple(root_weights.items()),
        tuple(InfoPolicy(player, infoset, tuple(actions.items())) for (player, infoset), actions in policies.items()),
        tuple(HistoryEvidence(h, pair) for h, pair in evidence.items()), version, objective)


@dataclass(frozen=True)
class Reach:
    chance: Fraction
    us: Fraction
    opponent: Fraction

    def counterfactual(self, excluded_player):
        if excluded_player not in (0, 1):
            raise ValueError("Counterfactual reach needs excluded player 0 or 1")
        return self.chance * (self.opponent if excluded_player == 0 else self.us)


@dataclass(frozen=True)
class NodeEvaluation:
    history: str
    value_us: Fraction
    reach: Reach


@dataclass(frozen=True)
class InfosetEvaluation:
    player: int
    infoset: str
    histories: tuple[str, ...]
    acting: bool
    sequence_reach: Fraction  # Common own-player reach, not sum over members.
    cfv_us: Fraction
    normalizer: Fraction
    conditional_us: Fraction | None
    action_cfvs_us: tuple[tuple[str, Fraction], ...]


@dataclass(frozen=True)
class ProfileEvaluation:
    profile_id: str
    root_value_us: Fraction
    nodes: tuple[NodeEvaluation, ...]
    infosets: tuple[InfosetEvaluation, ...]

    def node_map(self):
        return {n.history: n for n in self.nodes}

    def infoset_map(self):
        return {(i.player, i.infoset): i for i in self.infosets}


def evaluate_profile(snapshot):
    """Exact read-only evaluation from a single frozen strategy profile."""
    nodes, policies = snapshot.forest.by_id(), snapshot.policy_map()
    values, reaches = {}, {}

    def backward(history):
        node = nodes[history]
        if node.role in ("terminal", "leaf"):
            value = rational(node.value_us)
        elif node.role == "chance":
            value = sum(rational(e.probability) * backward(e.child) for e in node.edges)
        else:
            player = 0 if node.role == "us" else 1
            policy = policies[(player, node.infosets[player])]
            value = sum(policy[e.action] * backward(e.child) for e in node.edges)
        values[history] = value
        return value

    def forward(history, reach):
        reaches[history] = reach
        node = nodes[history]
        for edge in node.edges:
            chance, us, opponent = reach.chance, reach.us, reach.opponent
            if node.role == "chance":
                chance *= rational(edge.probability)
            else:
                player = 0 if node.role == "us" else 1
                prob = policies[(player, node.infosets[player])][edge.action]
                if player == 0:
                    us *= prob
                else:
                    opponent *= prob
            forward(edge.child, Reach(chance, us, opponent))

    root_value = sum(weight * backward(h) for h, weight in snapshot.root_weights)
    for history, weight in snapshot.root_weights:
        forward(history, Reach(weight, Fraction(1), Fraction(1)))
    groups = {}
    for node in nodes.values():
        for player in (0, 1):
            groups.setdefault((player, node.infosets[player]), []).append(node.history)
    infosets = []
    for (player, info), histories in sorted(groups.items()):
        histories = tuple(sorted(histories))
        own = {reaches[h].us if player == 0 else reaches[h].opponent for h in histories}
        if len(own) != 1:
            raise ValueError("Infoset lacks a common perfect-recall player sequence reach")
        acting = [nodes[h].role == ("us" if player == 0 else "opponent") for h in histories]
        if any(acting) != all(acting):
            raise ValueError("Infoset cannot mix acting and nonacting histories")
        weights = {h: reaches[h].counterfactual(player) for h in histories}
        normalizer = sum(weights.values())
        cfv = sum(weights[h] * values[h] for h in histories)
        actions = ()
        if all(acting):
            actions = tuple((action, sum(weights[h] * values[next(e.child for e in nodes[h].edges if e.action == action)]
                                        for h in histories)) for action in sorted(policies[(player, info)]))
        infosets.append(InfosetEvaluation(player, info, histories, all(acting), next(iter(own)),
                        cfv, normalizer, cfv / normalizer if normalizer else None, actions))
    return ProfileEvaluation(snapshot.profile_fingerprint(), root_value,
        tuple(NodeEvaluation(h, values[h], reaches[h]) for h in sorted(nodes)), tuple(infosets))


def select_current_histories(snapshot, observed, *, player=0):
    """Select by full private observation/own-action sequence, never by truth/FEN."""
    if player not in (0, 1) or not isinstance(observed, PrivateHistory):
        raise ValueError("Expected player and private observation/action history")
    evidence = snapshot.evidence_map()
    role = "us" if player == 0 else "opponent"
    return frozenset(n.history for n in snapshot.forest.nodes
                     if n.role == role and evidence[n.history][player] == observed)


@dataclass(frozen=True)
class HistoryRemap:
    old_version: str
    new_version: str
    entries: tuple[tuple[str, int, int], ...]  # logical history, old dense index, new dense index
    dropped: tuple[str, ...]


@dataclass(frozen=True)
class ObservedRetention:
    blueprint: BlueprintSnapshot  # The old coherent profile remains immutable.
    current: frozenset[str]
    scope: ScopedContinuation
    remap: HistoryRemap


def retain_observed(snapshot, observed, *, new_version):
    current = select_current_histories(snapshot, observed)
    if not current:
        raise LookupError("No retained current history; explicit new-root supplementation is required")
    if not isinstance(new_version, str) or not new_version or new_version == snapshot.version:
        raise ValueError("Re-rooting needs a new storage version")
    scope = snapshot.forest.subgame(current)
    old_indices = {n.history: i for i, n in enumerate(snapshot.forest.nodes)}
    new_indices = {n.history: i for i, n in enumerate(scope.nodes)}
    remap = HistoryRemap(snapshot.version, new_version,
        tuple((h, old_indices[h], new_indices[h]) for h in sorted(scope.active)),
        tuple(sorted(set(old_indices) - scope.active)))
    return ObservedRetention(snapshot, current, scope, remap)


def rebase_retained(retention, root_weights, *, objective):
    """Construct a new game/profile without rewriting the old blueprint reaches.

    New root weights must be explicit; no hidden claim that the old game's
    unconditional reach is the new game's normalized root probability.
    """
    old, scope = retention.blueprint, retention.scope
    required = {(0 if n.role == "us" else 1, n.infosets[0 if n.role == "us" else 1])
                for n in scope.nodes if n.role in ("us", "opponent")}
    return freeze_blueprint(HistoryForest(scope.nodes), root_weights,
        {key: policy for key, policy in old.policy_map().items() if key in required},
        {h: pair for h, pair in old.evidence_map().items() if h in scope.active},
        version=retention.remap.new_version, objective=objective)


@dataclass(frozen=True)
class ResetDecision:
    reset_required: bool
    reasons: tuple[str, ...]


def optimizer_reset(old, new):
    """No optimizer is carried here; report conservative compatibility only."""
    if old.objective_fingerprint() == new.objective_fingerprint():
        return ResetDecision(False, ("same game/objective; this does not certify a new warm-start algorithm",))
    reasons = []
    if old.objective != new.objective:
        reasons.append("objective identity changed")
    if old.root_weights != new.root_weights:
        reasons.append("root frontier/distribution changed")
    reasons.append("game scope/topology/utility/information/action semantics changed")
    return ResetDecision(True, tuple(reasons))
