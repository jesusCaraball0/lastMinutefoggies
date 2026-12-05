"""Bounded native integration of explicit games and Obscuro's shared root game.

This is an integration harness, not a claim of full chess reproduction. Native
regret state is fresh; the immutable historical blueprint is never an optimizer.
Chance is native chance, and information identity never includes a hidden root.
"""
from __future__ import annotations

from fractions import Fraction
import importlib
import math
import random

from analysis.obscuro_oracle import Chance, Decision, Terminal, normal_form, profile_metrics, rational
from analysis.obscuro_maxmargin import MAXMARGIN_ROOT, GadgetSearch, MaxmarginGadget, blend_root_policies
from analysis.obscuro_resolve import ResolveGadget


def _simplex(actions, values):
    """Capture a floating solver distribution as an exact normalized receipt.

    Only the floating simplex representation is normalized here. In particular,
    the continuous gadget weights are NEVER normalized or rounded to endpoints.
    """
    actions, values = tuple(actions), tuple(values)
    if (not actions or len(actions) != len(values) or len(set(actions)) != len(actions)
            or any(not math.isfinite(v) or v < 0 or v > 1 for v in values)
            or abs(sum(values)-1) > 1e-10):
        raise ValueError("Native solver returned an invalid simplex")
    exact = tuple(Fraction(str(v)) for v in values)
    total = sum(exact)
    return {a: p/total for a, p in zip(actions, exact)}


class NativeGame:
    """Compile one or more extensive-form roots into one fresh native engine.

    Public ``game`` is the first root; multi-root callers use ``games=...``.
    Actions are interned by their label within a canonical (player, infoset).
    Identical canonical keys share native regret state across every root.
    """
    def __init__(self, game=None, *, games=None, seed=0, native_module=None, initial_policy=None):
        if (game is None) == (games is None):
            raise ValueError("Supply exactly one game or a sequence of roots")
        if type(seed) is not int:
            raise ValueError("Seed must be an integer")
        self.games = (game,) if games is None else tuple(games)
        if not self.games:
            raise ValueError("Native game needs at least one root")
        native = native_module or importlib.import_module("fow_rust")
        state = random.Random(seed).getstate()[1]
        self.engine = native.EqEngine(list(state[:624]), state[624])
        required = ("add_chance_node", "equilibrium_pass_frozen", "current_strategy")
        if any(not callable(getattr(self.engine, name, None)) for name in required):
            raise RuntimeError("Rebuild native extension with the Obscuro frozen-pass/chance APIs")
        self.infosets = {}
        self.actions = {}
        self._recall = {}
        self._active_objects = set()
        self.roots = tuple(self._compile(node) for node in self.games)
        self.root = self.roots[0]
        self.game = self.games[0]
        self.iterations = 0
        self._passes = 0
        if initial_policy is not None:
            self.initialize_policy(initial_policy)

    def _compile(self, node, sequences=((), ())):
        identity = id(node)
        if identity in self._active_objects:
            raise ValueError("Cyclic extensive form")
        self._active_objects.add(identity)
        try:
            if isinstance(node, Terminal):
                value = float(rational(node.value))
                if not math.isfinite(value):
                    raise ValueError("Finite utilities required")
                return self.engine.add_node(True, True, value, value, 0)
            if isinstance(node, Chance):
                probabilities = tuple(rational(p) for p, _ in node.outcomes)
                if not probabilities or any(p < 0 for p in probabilities) or sum(probabilities) != 1:
                    raise ValueError("Chance needs a normalized exact distribution")
                children = [self._compile(child, sequences) for _, child in node.outcomes]
                return self.engine.add_chance_node([float(p) for p in probabilities], children)
            if not isinstance(node, Decision) or type(node.player) is not int or node.player not in (0, 1):
                raise ValueError("Expected a player decision, chance, or terminal")
            key = (node.player, node.infoset)
            if self._recall.setdefault(key, sequences[node.player]) != sequences[node.player]:
                raise ValueError("Canonical infoset violates perfect recall in the constructed game")
            labels = tuple(action for action, _ in node.actions)
            if not labels or len(set(labels)) != len(labels) or any(not isinstance(a, str) or not a for a in labels):
                raise ValueError("Distinct nonempty action labels required")
            if key not in self.infosets:
                self.infosets[key] = len(self.infosets)
                self.actions[key] = tuple(sorted(labels))
            elif set(labels) != set(self.actions[key]):
                raise ValueError("Canonical infoset has inconsistent action sets")
            keys = {action: i for i, action in enumerate(self.actions[key])}
            native_id = self.engine.add_node(node.player == 0, False, 0.0, 0.0, self.infosets[key])
            children = []
            for action, child in node.actions:
                child_sequences = list(sequences)
                child_sequences[node.player] += ((node.infoset, action),)
                children.append(self._compile(child, tuple(child_sequences)))
            self.engine.link_children(native_id, [keys[a] for a in labels], children)
            return native_id
        finally:
            self._active_objects.remove(identity)

    def behavioral_policy(self):
        return {key: _simplex(labels, self.engine.current_strategy(
            self.infosets[key], list(range(len(labels))))) for key, labels in self.actions.items()}

    def initialize_policy(self, policy):
        """Set an explicitly declared initial behavior, only before any pass.

        This seeds new regret state and a zero predictor; it never restores old
        optimizer accumulators. Callers must justify their initialization rather
        than treating an old blueprint as optimizer state.
        """
        if self._passes:
            raise ValueError("Initialization requires a fresh optimizer")
        if set(policy) != set(self.actions):
            raise ValueError("Initial policy must cover every native infoset")
        copied = {}
        for key, labels in self.actions.items():
            distribution = {a: rational(p) for a, p in policy[key].items()}
            if (set(distribution) != set(labels) or any(p < 0 for p in distribution.values())
                    or sum(distribution.values()) != 1):
                raise ValueError("Invalid initial behavioral policy")
            copied[key] = distribution
        for key, labels in self.actions.items():
            for index, action in enumerate(labels):
                self.engine.seed_regret(self.infosets[key], index, float(copied[key][action]))

    def pass_player(self, player, root_weights=None):
        if type(player) is not int or player not in (0, 1):
            raise ValueError("Player must be 0 or 1")
        weights = [1.0] * len(self.roots) if root_weights is None else list(map(float, root_weights))
        if len(weights) != len(self.roots) or any(not math.isfinite(p) or p < 0 for p in weights):
            raise ValueError("One finite nonnegative weight per root required")
        result = tuple(self.engine.equilibrium_pass_frozen(list(self.roots), True, player == 0, weights))
        self._passes += 1
        return result

    def step(self):
        self.pass_player(0)
        self.pass_player(1)
        self.iterations += 1
        return self.behavioral_policy()

    def run(self, iterations):
        if type(iterations) is not int or iterations < 1:
            raise ValueError("A positive integer iteration count is required")
        for _ in range(iterations):
            self.step()
        return self.behavioral_policy()

    def value(self):
        if len(self.roots) != 1:
            raise ValueError("Multi-root values require explicit root weights")
        return self.engine.root_node_values([self.root], True)[0]

    def metrics(self):
        """Independent tiny-oracle best responses to the current native profile.

        Product distributions over complete pure plans implement a behavioral
        strategy; no unconditioned mixed-plan marginal is used in reverse.
        """
        if len(self.roots) != 1:
            raise ValueError("Metrics require a single explicit game")
        nf, policy = normal_form(self.game), self.behavioral_policy()
        def mixed(plans, player):
            return tuple(math.prod(policy[(player, info)][action] for info, action in plan.items())
                         for plan in plans)
        return profile_metrics(nf.payoffs, mixed(nf.row_plans, 0), mixed(nf.column_plans, 1))


class _PredictiveRM:
    """PRM+ root minimizer, with the same predictor as the native PCFR+ state."""
    def __init__(self, actions):
        self.actions = tuple(actions)
        self.regret = [0.0] * len(self.actions)
        self.last = [0.0] * len(self.actions)

    def policy_float(self):
        positive = [max(0.0, a+b) for a, b in zip(self.regret, self.last)]
        total = sum(positive)
        return [p/total for p in positive] if total else [1/len(positive)] * len(positive)

    def policy(self):
        return _simplex(self.actions, self.policy_float())

    def update(self, utilities):
        utilities = tuple(map(float, utilities))
        if len(utilities) != len(self.actions) or any(not math.isfinite(v) for v in utilities):
            raise ValueError("Finite utility per root action required")
        policy = self.policy_float()
        expected = sum(p*v for p, v in zip(policy, utilities))
        self.last = [v-expected for v in utilities]
        self.regret = [max(0.0, z+r) for z, r in zip(self.regret, self.last)]


class NativeGadgetSearch:
    """Figure 10 alternating iteration with one native continuation optimizer.

    Resolve's binary root minimizers and Maxmargin's root minimizer are updated
    separately from the shared continuation, as in Figure 10 lines 5–12. Root
    utilities are actual pre-update frozen-pass values, never visit averages.
    """
    def __init__(self, continuation, seed=0, initial_policy=None):
        self.continuation = continuation
        self.controller = GadgetSearch(continuation)
        self.groups = continuation.groups
        self.native = NativeGame(games=tuple(continuation.group_game(g) for g in self.groups), seed=seed)
        if initial_policy is not None:
            self.native.initialize_policy({(player, ("continuation", player, info)): distribution
                                           for (player, info), distribution in initial_policy.items()})
        self._resolve = {g.infoset: _PredictiveRM(("exit", "play")) for g in self.groups}
        self._maxmargin = _PredictiveRM(tuple(g.infoset for g in self.groups))
        self.iteration = 0
        self.last_utilities_opponent = ()

    def root_policies(self):
        return ({key: rm.policy()["play"] for key, rm in self._resolve.items()}, self._maxmargin.policy())

    def current_policy(self):
        result = {}
        for (player, info), distribution in self.native.behavioral_policy().items():
            # SharedContinuation.node's namespace retains the original infoset.
            if not isinstance(info, tuple) or info[:2] != ("continuation", player) or len(info) != 3:
                raise ValueError("Unexpected continuation information identity")
            result[(player, info[2])] = distribution
        return result

    def gadget_metrics(self, mode):
        """Independent tiny-game best responses, without replacing solver output."""
        if mode not in ("resolve", "maxmargin"):
            raise ValueError("Choose an explicit gadget objective")
        game = ResolveGadget(self.continuation) if mode == "resolve" else MaxmarginGadget(self.continuation)
        nf = normal_form(game.oracle_game())
        policy = self.native.behavioral_policy()
        enters, maximum = self.root_policies()
        if mode == "maxmargin":
            policy[(1, MAXMARGIN_ROOT)] = maximum
        else:
            for info, enter in enters.items():
                policy[(1, ("resolve-enter", info))] = {"exit": 1-enter, "play": enter}
        def mixed(plans, player):
            return tuple(math.prod(policy[(player, info)][action] for info, action in plan.items())
                         for plan in plans)
        return profile_metrics(nf.payoffs, mixed(nf.row_plans, 0), mixed(nf.column_plans, 1))

    def step(self):
        enters, maximum = self.root_policies()
        transition = blend_root_policies(self.continuation, enters, maximum)
        weights = dict(transition.weights)
        # Our CF reach includes opponent's root action. Opponent CF reach excludes
        # its own root selection, but includes within-J chance (native chance).
        self.native.pass_player(0, [weights[g.infoset] for g in self.groups])
        values = self.native.pass_player(1, [1] * len(self.groups))
        margins = [value+float(g.alternate_us) for value, g in zip(values, self.groups)]
        self._maxmargin.update(margins)
        for group, margin in zip(self.groups, margins):
            self._resolve[group.infoset].update((0.0, margin))
        self.last_utilities_opponent = tuple(values)
        self.iteration += 1
        self.native.iterations = self.iteration
        enters, maximum = self.root_policies()
        return self.controller.step(enters, maximum, current_policy=self.current_policy(),
                                    expected_game_id=self.controller.game_id)

    def run(self, iterations):
        if type(iterations) is not int or iterations < 1:
            raise ValueError("A positive integer iteration count is required")
        for _ in range(iterations):
            step = self.step()
        return step
