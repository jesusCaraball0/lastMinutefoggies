"""Incremental native two-sided GT-CFR with explicit partial-history boundaries.

Expanding one modeled history promotes its native leaf in place. It never
expands its whole infoset merely to manufacture role closure, and never resets
existing optimizer state during a search. Snapshots retain boundary actors for
separate exact partial-game CFV accounting.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, replace
from fractions import Fraction
import importlib

import chess
import math
import random
from types import MappingProxyType

from analysis.obscuro_chess_game import (
    ChessHistory, ResourceLimit, _advance_history, _infoset, _validate_history,
)
from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_native_adapter import _PredictiveRM, _simplex
from analysis.obscuro_oracle import rational
from analysis.obscuro_partial import PartialBlueprint
from analysis.obscuro_resolve import SharedContinuation, resolve_distribution
from analysis.obscuro_reuse import PrivateHistory, freeze_blueprint


@dataclass(frozen=True)
class GrowthChild:
    action: str
    node: HistoryNode
    evidence: tuple
    boundary_actor: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'evidence', tuple(self.evidence))
        n = self.node
        if (not isinstance(self.action, str) or not self.action or not isinstance(n, HistoryNode)
                or n.role not in ('leaf', 'terminal') or n.edges
                or not isinstance(n.history, str) or not n.history or not isinstance(n.state, str) or not n.state
                or len(n.infosets) != 2 or any(not isinstance(i, str) or not i for i in n.infosets)
                or len(self.evidence) != 2 or any(not isinstance(p, PrivateHistory) for p in self.evidence)
                or (n.role == 'leaf' and (type(self.boundary_actor) is not int or self.boundary_actor not in (0, 1)))
                or (n.role == 'terminal' and self.boundary_actor is not None)
                or not -1 <= rational(n.value_us) <= 1):
            raise ValueError('A growth child needs explicit boundary actor/evidence and bounded utility')
        object.__setattr__(self, 'node', replace(n, value_us=rational(n.value_us)))


@dataclass(frozen=True)
class Expansion:
    children: tuple
    records: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'children', tuple(self.children))
        object.__setattr__(self, 'records', tuple(self.records))
        if (not self.children or any(not isinstance(c, GrowthChild) for c in self.children)
                or len({c.action for c in self.children}) != len(self.children)
                or len({c.node.history for c in self.children}) != len(self.children)):
            raise ValueError('Expansion needs distinct action/history children')


def _child_histories_py(record, perspective):
    """All referee children of one validated history, in sorted UCI order.

    Equivalent to calling _advance_history per action, but parses the parent
    once and uses the belief module's verified bitboard observation/placement
    helpers instead of re-parsing every child FEN ~4 times. Returns
    (action, child_record, child_board, outcome) tuples; outcome includes the
    child's full repetition history exactly as ChessExpander checked before.
    """
    from referee import fow_moves, outcome, position_key
    from analysis.obscuro_chess_game import _GAME_OVER
    from analysis.obscuro_state_belief import _state_observation, _board_fen, _successor_record
    from analysis.obscuro_reuse import PrivateEvent
    def extend(private, kind, value):
        # Trusted append: the parent history was validated; skip re-checking
        # every earlier event's type on each child (O(game length) per child).
        new = object.__new__(PrivateHistory)
        object.__setattr__(new, 'events', private.events + (PrivateEvent(kind, value),))
        return new
    parent = record.board()
    actor = 0 if parent.turn == perspective else 1
    counts = Counter(record.positions)
    colors = (perspective, not perspective)
    out = []
    for move in sorted(fow_moves(parent), key=lambda m: m.uci()):
        action = move.uci()
        board = parent.copy(stack=False)
        board.push(move)
        private = list(record.private)
        private[actor] = extend(private[actor], 'own_action', action)
        for player in (0, 1):
            private[player] = extend(private[player], 'observation', _state_observation(board, colors[player]))
        placement = _board_fen(board)
        key = position_key(board, board_fen=placement)
        counts[key] += 1
        result = outcome(board, counts, key=key)
        counts[key] -= 1
        if result is not None:
            private = [p if p.events[-1].value == _GAME_OVER else p.observe(_GAME_OVER) for p in private]
        ep = chess.SQUARE_NAMES[board.ep_square] if board.ep_square is not None else '-'
        fen = '%s %s %s %s %d %d' % (placement, 'w' if board.turn else 'b', board.castling_xfen(),
                                     ep, board.halfmove_clock, board.fullmove_number)
        child = _successor_record(record.history + '/' + action, fen,
                                  tuple(private), record.positions + (key,))
        out.append((action, child, board, result))
    return out


class _LazyBoard:
    """A child FowBoard parsed only if a consumer needs more than its turn."""
    __slots__ = ('_fen', 'turn', '_board')

    def __init__(self, fen, turn):
        self._fen, self.turn, self._board = fen, turn, None

    def _get(self):
        if self._board is None:
            from referee import FowBoard
            self._board = FowBoard(self._fen)
        return self._board

    def copy(self, *a, **k):
        return self._get().copy(*a, **k)

    def __getattr__(self, name):
        return getattr(self._get(), name)


try:
    from fow_rust import obscuro_children as _native_children
except ImportError:  # older wheel: keep the python-chess path
    _native_children = None


def _child_histories(record, perspective):
    """All referee children of one validated history, in sorted UCI order.

    Same output as _child_histories_py (and so as _advance_history per
    action), with moves, push, observations, FEN and position key computed by
    fow_rust.obscuro_children; checked field by field against python-chess
    and referee.observation in test_obscuro_perf_equivalence.py.
    """
    if _native_children is None:
        return _child_histories_py(record, perspective)
    from analysis.obscuro_chess_game import _GAME_OVER
    from analysis.obscuro_state_belief import _successor_record
    actor = 0 if (record.fen.split(' ', 2)[1] == 'w') == perspective else 1
    counts = Counter(record.positions)
    out = []
    prefix = record.history + '/'
    for (action, fen, placement, turn, rights, key_ep, obs_w, obs_b,
         king_capturable, halfmove, has_moves) in _native_children(record.fen):
        private = list(record.private)
        private[actor] = private[actor].extended('own_action', action)
        obs = (obs_w, obs_b) if perspective else (obs_b, obs_w)
        for player in (0, 1):
            private[player] = private[player].extended('observation', obs[player])
        key = (placement, turn, rights, key_ep)
        if king_capturable:
            result = ('1-0' if turn else '0-1', 'King capturable')
        elif counts[key] + 1 >= 3:
            result = ('1/2-1/2', 'Threefold repetition')
        elif halfmove >= 100:
            result = ('1/2-1/2', '50-move rule')
        elif not has_moves:
            result = ('0-1' if turn else '1-0', 'No legal moves')
        else:
            result = None
        if result is not None:
            private = [p if p.events[-1].value == _GAME_OVER else p.extended('observation', _GAME_OVER)
                       for p in private]
        child = _successor_record(prefix + action, fen, tuple(private), record.positions + (key,))
        out.append((action, child, _LazyBoard(fen, turn), result))
    return out


class ChessExpander:
    """All legal children of ONE chess history, with one parent MultiPV call."""
    def __init__(self, records, evaluator, perspective, *, strict=True):
        if type(perspective) is not bool or not callable(evaluator):
            raise ValueError('Explicit chess perspective and evaluator required')
        self.records = dict(records)
        self.evaluator, self.perspective = evaluator, perspective
        # strict=False skips re-validating our own records (history replay and
        # the terminal re-check). The search only ever asks to expand 'leaf'
        # nodes it built itself; tests keep strict=True.
        self.strict = strict

    def __call__(self, history):
        from referee import outcome
        record = self.records[history]
        board = record.board()
        if self.strict:
            _validate_history(record, self.perspective)
            if outcome(board, Counter(record.positions)) is not None:
                raise ValueError('Cannot expand a referee-terminal history')
        expanded = _child_histories(record, self.perspective)
        actions = tuple(a for a, *_ in expanded)
        targeted = getattr(self.evaluator, 'children_for', None)
        batch = getattr(self.evaluator, 'children', None)
        if callable(targeted):
            nonterminal = [(a, b) for a, _, b, result in expanded if result is None]
            values = targeted(board.copy(stack=False), self.perspective, nonterminal)
            if set(values) != {a for a, _ in nonterminal}:
                raise ValueError('Parent evaluator must cover every nonterminal FoW-legal action')
        else:
            values = batch(board.copy(stack=False), self.perspective) if callable(batch) else None
            if values is not None and set(values) != set(actions):
                raise ValueError('Parent evaluator must cover every FoW-legal action')
        children, records = [], {}
        for action, child, next_board, result in expanded:
            if result is not None:
                value = Fraction(0) if result[0] == '1/2-1/2' else Fraction(
                    1 if (result[0] == '1-0') == self.perspective else -1)
                role, actor = 'terminal', None
            else:
                value = rational(values[action] if values is not None else self.evaluator(next_board.copy(stack=False), self.perspective))
                role, actor = 'leaf', 0 if next_board.turn == self.perspective else 1
            node = HistoryNode(child.history, child.fen,
                tuple(_infoset(p, child.private[p]) for p in (0, 1)), role, value_us=value)
            children.append(GrowthChild(action, node, child.private, actor))
            records[child.history] = child
        # This provider records only a complete validated expansion. The search
        # checks its own node cap before requesting the provider where possible.
        return Expansion(tuple(children), tuple(records.values()))

    def accept(self, expansion):
        self.records.update((h.history, h) for h in expansion.records)


@dataclass(frozen=True)
class NativeGrowthStep:
    iteration: int
    revision: int
    policy: object
    resolve_enter: object
    maxmargin_policy: object
    group_values_us: tuple


class _ExpansionStats:
    """Expansion visits, deliberately separate from CFR's PUCT bookkeeping."""
    def __init__(self, actions):
        self.actions = tuple(actions)
        self.visits = 0
        self.chosen = {a: 0 for a in self.actions}
        self.sum = {a: 0.0 for a in self.actions}
        self.sum_sq = {a: 0.0 for a in self.actions}

    def variance(self, action):
        # Literal C.4 empirical variance, with prior samples -1,+1. The paper
        # calls this sigma; we do not silently replace it by a standard deviation.
        count = self.chosen[action] + 2
        mean = self.sum[action] / count
        return max(0.0, (self.sum_sq[action]+2) / count - mean*mean)

    def record(self, values, chosen):
        # Each action's empirical samples come from selections of that
        # action. Sampling every unchosen action would shrink its exploration
        # variance without visiting it and can permanently starve a branch.
        value = float(values[chosen])
        self.sum[chosen] += value
        self.sum_sq[chosen] += value*value
        self.visits += 1
        self.chosen[chosen] += 1

    def choose(self, values, strategy, rng, exploring):
        if exploring:
            support = [a for a in self.actions if strategy[a] > 0]
            if not support:
                raise ValueError('Current strategy must have positive support')
            if rng.random() < .5:
                chosen = rng.choice(support)
            else:
                chosen = min(self.actions, key=lambda a: (
                    -(float(values[a]) + self.variance(a)*math.sqrt(self.visits)/(1+self.chosen[a])), a))
        else:
            chosen = _sample(self.actions, [strategy[a] for a in self.actions], rng)
        self.record(values, chosen)
        return chosen


def _sample(actions, weights, rng):
    weights = [float(p) for p in weights]
    total = sum(weights)
    if (not actions or len(actions) != len(weights) or not math.isfinite(total) or total <= 0
            or any(not math.isfinite(p) or p < 0 for p in weights)):
        raise ValueError('Expansion sampling requires positive finite total mass')
    ticket = rng.random()*total
    for action, probability in zip(actions, weights):
        ticket -= probability
        if ticket < 0:
            return action
    return actions[-1]


class _NewSet(set):
    """Figure 11's New set, also indexed by parent so marking walks groups."""
    def __init__(self, items, parents):
        super().__init__()
        self.parents, self.groups = parents, {}
        for h in items:
            self.add(h)

    def add(self, h):
        if h not in self:
            super().add(h)
            self.groups.setdefault(self.parents.get(h), set()).add(h)

    def discard(self, h):
        if h in self:
            super().discard(h)
            parent = self.parents.get(h)
            kids = self.groups[parent]
            kids.discard(h)
            if not kids:
                del self.groups[parent]

    def remove(self, h):
        if h not in self:
            raise KeyError(h)
        self.discard(h)


class _LazyPolicy(dict):
    """Current float policy fetched per infoset on first use (one pass only)."""
    def __init__(self, search):
        super().__init__()
        self.search = search

    def __missing__(self, key):
        labels = self.search.actions[key]
        value = dict(zip(labels, self.search.engine.current_strategy(self.search.infosets[key], list(range(len(labels))))))
        self[key] = value
        return value


class _NativeConditional:
    """Mapping view of the engine's per-infoset conditional action values."""
    def __init__(self, search):
        self.search, self.cache = search, {}

    def _get(self, key):
        if key not in self.cache:
            labels = self.search.actions.get(key)
            values = None if labels is None else self.search.engine.conditional_values(
                self.search.infosets[key], list(range(len(labels))))
            self.cache[key] = None if values is None else dict(zip(labels, values))
        return self.cache[key]

    def __contains__(self, key):
        return self._get(key) is not None

    def __getitem__(self, key):
        value = self._get(key)
        if value is None:
            raise KeyError(key)
        return value


class _VectorRootRMs:
    """Figure 9 line 22 / Figure 10 root optimizers, vectorized over the J roots.

    Per J, a two-action (exit, play) PRM+ controls Resolve entry; one PRM+ over
    J is Maxmargin's root. Same update as _PredictiveRM (regret-matching on
    regret + last instantaneous regret, positive-part cumulative regret)."""
    def __init__(self, n):
        import numpy as np
        self.np = np
        self.r = np.zeros((n, 2)); self.last = np.zeros((n, 2))
        self.mm_r = np.zeros(n); self.mm_last = np.zeros(n)

    def enter(self):
        np = self.np
        pos = np.maximum(0.0, self.r + self.last)
        total = pos.sum(axis=1)
        safe = np.where(total > 0, total, 1.0)
        return np.where(total > 0, pos[:, 1] / safe, 0.5)

    def maxmargin(self):
        np = self.np
        pos = np.maximum(0.0, self.mm_r + self.mm_last)
        total = pos.sum()
        return pos / total if total > 0 else np.full(len(pos), 1.0 / len(pos))

    def update(self, margins):
        np = self.np
        margins = np.asarray(margins, dtype=float)
        if not np.all(np.isfinite(margins)):
            raise ValueError("Finite utility per root action required")
        enter = self.enter()
        expected = enter * margins  # exit utility is 0 after the alternate shift
        self.last = np.stack((-expected, margins - expected), axis=1)
        self.r = np.maximum(0.0, self.r + self.last)
        p = self.maxmargin()
        self.mm_last = margins - float(p @ margins)
        self.mm_r = np.maximum(0.0, self.mm_r + self.mm_last)


class NativeGrowingSearch:
    """One mutable native continuation, fixed gadget roots, alternating growth.

    Supply SharedContinuation for a resolve/maxmargin solve, or PartialBlueprint
    with plain=True for explicit first-game initialization without fabricated
    previous values. Boundary actors cover every leaf in the full snapshot.
    """
    # Audit-only invariants on publication (infoset identity maps, perfect
    # recall, ancestor/descendant stage separation). On by default and in
    # tests; the live session turns them off (OBSCURO_STRICT_AUDIT=1 restores).
    strict = True

    def __init__(self, continuation, boundary_actors=None, expander=None, *, seed=0,
                 max_nodes=10000, plain=False, initial_policy=None):
        if type(seed) is not int or type(max_nodes) is not int or max_nodes < 1 or type(plain) is not bool:
            raise ValueError('Explicit seed, positive node bound and boolean plain mode required')
        if plain:
            partial = continuation if isinstance(continuation, PartialBlueprint) else PartialBlueprint(continuation, boundary_actors)
            self.continuation, self.groups = None, ()
        else:
            if not isinstance(continuation, SharedContinuation):
                raise ValueError('Gadget search needs a SharedContinuation')
            partial = PartialBlueprint(continuation.snapshot, boundary_actors)
            self.continuation, self.groups = continuation, continuation.groups
        if not callable(expander):
            raise ValueError('A complete one-history expansion provider is required')
        for group in self.groups:
            try:
                if not math.isfinite(float(group.alternate_us)):
                    raise ValueError('Native alternate utilities must be finite in double precision')
            except OverflowError:
                raise ValueError('Native alternate utilities must be finite in double precision')
        self.plain, self.expander, self.max_nodes = plain, expander, max_nodes
        self.resource_status = 'within-tree-node-limit'
        self.base = partial.snapshot
        self.nodes = self.base.forest.by_id()
        if len(self.nodes) > max_nodes:
            raise ResourceLimit('Initial historical model exceeds node limit')
        self.evidence = self.base.evidence_map()
        self._parents = {e.child: n.history for n in self.nodes.values() for e in n.edges}
        self._edge_info = {e.child: (e.action, e.probability) for n in self.nodes.values() for e in n.edges}
        self.boundary_actors = partial.boundary_map()
        self.policies = self.base.policy_map()
        self.seed, self.rng = seed, random.Random(seed)
        self.iteration, self.revision, self._next_player = 0, 0, 0
        frontier = tuple(h for h, _ in self.base.root_weights) if plain else tuple(h for g in self.groups for h in g.histories)
        self.active = set(self.base.forest.descendants(frontier))
        self.frontier = frontier
        native = importlib.import_module('fow_rust')
        state = self.rng.getstate()[1]
        self.engine = native.EqEngine(list(state[:624]), state[624])
        if not callable(getattr(self.engine, 'promote_node', None)):
            raise RuntimeError('Rebuild native extension with incremental promote_node API')
        self.node_ids, self.infosets, self.actions = {}, {}, {}
        self._identity, self._reverse, self._turn = {}, {}, {}
        for h, node in self.nodes.items():
            self._validate_identity(node, self.evidence[h], self.boundary_actors.get(h), commit=True)
        for h in frontier:
            self._compile(h)
        if plain:
            self.roots = tuple(self.node_ids[h] for h, _ in self.base.root_weights)
            self._plain_weights = tuple(p for _, p in self.base.root_weights)
        else:
            self.roots = tuple(self.engine.add_chance_node([float(p) for _, p in g.chance],
                [self.node_ids[h] for h, _ in g.chance]) for g in self.groups)
            self.alpha = dict(resolve_distribution(self.groups).alpha)
            self._roots = _VectorRootRMs(len(self.groups))
        active_policy = {key: self.policies[key] for key in self.actions}
        if initial_policy is not None:
            if set(initial_policy) != set(active_policy):
                raise ValueError('Initial policy must cover exactly active expanded infosets')
            active_policy = initial_policy
        for key, policy in active_policy.items():
            labels = self.actions[key]
            if set(policy) != set(labels) or any(rational(p) < 0 for p in policy.values()) or sum(map(rational, policy.values())) != 1:
                raise ValueError('Invalid initial behavioral policy')
            for i, action in enumerate(labels):
                self.engine.seed_regret(self.infosets[key], i, float(policy[action]))
        self.new = _NewSet(self.active, self._parents)
        self._fpolicy = None  # float current policy cache, invalidated by passes/publication
        self._fvalue = {h: float(n.value_us) for h, n in self.nodes.items()
                        if n.role in ('leaf', 'terminal')}
        self._froot = None
        self.native_conditional = hasattr(self.engine, 'conditional_values')
        self._stats = {}
        self._root_stats = None if plain else _ExpansionStats(tuple(g.infoset for g in self.groups))
        self._cache = None

    @property
    def records(self):
        return getattr(self.expander, 'records', {})

    @property
    def nodecount(self):
        return len(self.nodes)

    def _validate_identity(self, node, evidence, actor, *, commit):
        turn = None if node.role == 'terminal' else actor if node.role == 'leaf' else 0 if node.role == 'us' else 1 if node.role == 'opponent' else 'chance'
        for player in (0, 1):
            key, events = (player, node.infosets[player]), evidence[player].events
            if key in self._identity and self._identity[key] != events:
                raise ValueError('Canonical infoset merges distinct private histories')
            if (player, events) in self._reverse and self._reverse[(player, events)] != key[1]:
                raise ValueError('Equal private histories cannot be split')
            status = ('terminal' if turn is None else turn == player)
            if key in self._turn and self._turn[key] != status:
                raise ValueError('Private history must determine move/public termination status')
            if commit:
                undo = getattr(self, '_undo', None)
                if undo is not None:
                    undo.append((key, (player, events), key in self._identity,
                                 (player, events) in self._reverse, key in self._turn))
                self._identity[key], self._reverse[(player, events)], self._turn[key] = events, key[1], status

    def _infoset(self, player, info):
        key = (player, info)
        if key not in self.infosets:
            self.infosets[key] = len(self.infosets)
        return self.infosets[key]

    def _compile(self, history):
        if history in self.node_ids:
            return self.node_ids[history]
        n = self.nodes[history]
        if n.role == 'terminal':
            native_id = self.engine.add_node(True, True, float(n.value_us), float(n.value_us), 0)
        elif n.role == 'chance':
            children = [self._compile(e.child) for e in n.edges]
            native_id = self.engine.add_chance_node([float(e.probability) for e in n.edges], children)
        else:
            player = self.boundary_actors[history] if n.role == 'leaf' else 0 if n.role == 'us' else 1
            key = (player, n.infosets[player])
            # add_node(to_move_white, is_terminal, leaf_value, terminal_val_white, infoset):
            # the evaluator value of an unexpanded node is its LEAF value.
            native_id = self.engine.add_node(player == 0, False, float(n.value_us or 0), 0.0, self._infoset(*key))
            if n.role != 'leaf':
                labels = tuple(sorted(e.action for e in n.edges))
                if key in self.actions and self.actions[key] != labels:
                    raise ValueError('Canonical acting infoset has inconsistent action identities')
                self.actions[key] = labels
                children = [self._compile(e.child) for e in n.edges]
                self.engine.link_children(native_id, [labels.index(e.action) for e in n.edges], children)
        self.node_ids[history] = native_id
        return native_id

    def _root_floats(self):
        # Float copies of root chance/alternates/alpha, refreshed if a caller
        # replaces groups or alpha (tests do) — keyed on object identity.
        key = (id(self.groups), id(self.alpha))
        if self._froot is None or self._froot[0] != key:
            self._froot = (key, [[(h, float(p)) for h, p in g.chance] for g in self.groups],
                           [float(g.alternate_us) for g in self.groups],
                           [float(self.alpha[g.infoset]) for g in self.groups],
                           tuple(g.infoset for g in self.groups),
                           {g.infoset: g for g in self.groups})
        return self._froot

    _fchance = property(lambda self: self._root_floats()[1])
    _falternate = property(lambda self: self._root_floats()[2])
    _falpha = property(lambda self: self._root_floats()[3])
    _group_keys = property(lambda self: self._root_floats()[4])
    _group_by_key = property(lambda self: self._root_floats()[5])

    def current_policy_float(self):
        """Float current behavioral policy {key: {action: p}}; cached until the
        next solver pass or publication. The exact rational receipt is only
        built by current_policy() at audit/commit boundaries."""
        if self._fpolicy is None:
            strategy = self.engine.current_strategy
            self._fpolicy = {key: dict(zip(labels, strategy(self.infosets[key], list(range(len(labels))))))
                             for key, labels in self.actions.items()}
        return self._fpolicy

    def current_policy(self):
        return {key: _simplex(self.actions[key], tuple(p[a] for a in self.actions[key]))
                for key, p in self.current_policy_float().items()}

    def policy_float_at(self, key):
        """Float current policy at one infoset, straight from the engine."""
        labels = self.actions[key]
        return dict(zip(labels, self.engine.current_strategy(self.infosets[key], list(range(len(labels))))))

    def policy_at(self, key):
        labels = self.actions[key]
        return _simplex(labels, self.engine.current_strategy(self.infosets[key], list(range(len(labels)))))

    def root_policies(self):
        if self.plain:
            return None, None
        enter, maximum = self._roots.enter(), self._roots.maxmargin()
        keys = tuple(g.infoset for g in self.groups)
        return ({j: _simplex(('exit', 'play'), (1-float(e), float(e)))['play'] for j, e in zip(keys, enter)},
                _simplex(keys, tuple(float(m) for m in maximum)))

    def root_weights(self):
        if self.plain:
            return self._plain_weights
        enters, maximum = self.root_policies()
        pmax = max(enters.values())
        return tuple(pmax*self.alpha[g.infoset]*enters[g.infoset]+(1-pmax)*maximum[g.infoset]
                     for g in self.groups)

    def root_weights_float(self):
        """Figure 10 line 12 blend in floats (same formula as root_weights)."""
        if self.plain:
            return [float(w) for w in self._plain_weights]
        if 'root_policies' in self.__dict__:  # instance override (diagnostics/tests)
            return [float(w) for w in self.root_weights()]
        enters, maximum = self._roots.enter(), self._roots.maxmargin()
        pmax = float(enters.max())
        return (pmax*self._roots.np.asarray(self._falpha)*enters+(1-pmax)*maximum).tolist()

    def root_pmax_float(self):
        return None if self.plain else float(self._roots.enter().max())

    def _mark_seen(self, player, weights, policy):
        """Figure 11 line 2: clear New on nodes this pass reaches.

        Only New nodes can change state, so walk each one up to its frontier
        root instead of traversing the whole tree. Reached iff every edge on
        its path is the exploring player's, has positive chance, or has
        positive opponent current probability, and its root start weight > 0."""
        if not self.new:
            return
        if self.plain:
            start = dict(zip((h for h, _ in self.base.root_weights), weights))
        else:
            start = {h: p*w for chance, w in zip(self._fchance, weights) for h, p in chance}
        edge = self._edge_info
        reached = {}
        def ok(h):
            if h in reached:
                return reached[h]
            parent = self._parents.get(h)
            if parent is None:
                result = start.get(h, 0) > 0
            else:
                n = self.nodes[parent]
                action, probability = edge[h]
                if n.role == 'chance':
                    result = probability > 0 and ok(parent)
                else:
                    actor = 0 if n.role == 'us' else 1
                    result = (actor == player or policy[(actor, n.infosets[actor])][action] > 0) and ok(parent)
            reached[h] = result
            return result
        # Group New nodes by parent: one memoized ancestor check per parent,
        # then a cheap per-edge test (most New nodes are siblings).
        groups = self.new.groups if isinstance(self.new, _NewSet) else None
        if groups is None:
            groups = {}
            for h in self.new:
                groups.setdefault(self._parents.get(h), set()).add(h)
        seen = []
        for parent, kids in groups.items():
            if parent is None:
                seen.extend(h for h in kids if start.get(h, 0) > 0)
                continue
            if not ok(parent):
                continue
            n = self.nodes[parent]
            if n.role == 'chance':
                seen.extend(h for h in kids if edge[h][1] > 0)
                continue
            actor = 0 if n.role == 'us' else 1
            if actor == player:
                seen.extend(kids)
            else:
                sigma = policy[(actor, n.infosets[actor])]
                seen.extend(h for h in kids if sigma[edge[h][0]] > 0)
        for h in seen:
            self.new.discard(h)

    def _mark_seen_full(self, player, weights, policy):
        """Reference whole-tree traversal (kept for equivalence tests)."""
        def visit(h):
            self.new.discard(h)
            n = self.nodes[h]
            if n.role in ('leaf', 'terminal'):
                return
            if n.role == 'chance':
                for e in n.edges:
                    if e.probability > 0:
                        visit(e.child)
            else:
                actor = 0 if n.role == 'us' else 1
                sigma = policy[(actor, n.infosets[actor])]
                for e in n.edges:
                    if actor == player or sigma[e.action] > 0:
                        visit(e.child)
        if self.plain:
            # Native plain weights ALREADY are root chance, so do not square.
            starts = list(zip((h for h, _ in self.base.root_weights), weights))
        else:
            starts = [(h, p*w) for chance, w in zip(self._fchance, weights) for h, p in chance]
        for h, weight in starts:
            if weight > 0:
                visit(h)

    def step(self, receipt=True):
        """One Figure 10 solver iteration. With receipt=False, only the float
        state is updated (live hot path); exact receipts are built on demand."""
        weights = self.root_weights_float()
        for player in (0, 1):
            current = self._fpolicy if self._fpolicy is not None else _LazyPolicy(self)
            pass_weights = weights if player == 0 or self.plain else [1.0]*len(self.roots)
            self._mark_seen(player, pass_weights, current)
            # Publication validates topology; re-run the fully checked pass
            # (whole-tree DFS) periodically as a safety net.
            checked = self.iteration % 64 == 0 or not hasattr(self.engine, 'equilibrium_pass_frozen_trusted')
            values = (self.engine.equilibrium_pass_frozen if checked else
                      self.engine.equilibrium_pass_frozen_trusted)(list(self.roots), True, player == 0, pass_weights)
            self._fpolicy = None
        if not self.plain:
            self._last_margins = [value+alt for value, alt in zip(values, self._falternate)]
            self._roots.update(self._last_margins)
        self.iteration += 1
        self._cache = None
        self.last_values = values
        if not receipt:
            return None
        enters, maximum = self.root_policies()
        policy = {key: MappingProxyType(dict(v)) for key, v in self.current_policy().items()}
        group_values = tuple(-Fraction(str(v)) for v in values)
        return NativeGrowthStep(self.iteration, self.revision, MappingProxyType(policy),
            None if enters is None else MappingProxyType(enters),
            None if maximum is None else MappingProxyType(maximum), group_values)

    def _conditional(self):
        if self._cache is not None:
            return self._cache
        policy, values = self.current_policy_float(), {}
        fvalue = self._fvalue
        def backward(h):
            n = self.nodes[h]
            if n.role in ('leaf', 'terminal'):
                v = fvalue[h]
            elif n.role == 'chance':
                v = sum(float(e.probability)*backward(e.child) for e in n.edges)
            else:
                p = 0 if n.role == 'us' else 1
                sigma = policy[(p, n.infosets[p])]
                v = sum(sigma[e.action]*backward(e.child) for e in n.edges)
            values[h] = v
            return v
        for h in self.frontier:
            backward(h)
        conditional = {}
        for player in (0, 1):
            sums, normals = {}, {}
            def forward(h, weight):
                n = self.nodes[h]
                actor = self.boundary_actors.get(h) if n.role == 'leaf' else 0 if n.role == 'us' else 1 if n.role == 'opponent' else None
                if actor == player:
                    key = (player, n.infosets[player])
                    if key in self.actions:
                        normals[key] = normals.get(key, 0.0)+weight
                        row = sums.setdefault(key, {a: 0.0 for a in self.actions[key]})
                        for action in row:
                            v = values[h] if n.role == 'leaf' else values[next(e.child for e in n.edges if e.action == action)]
                            row[action] += weight*v
                if n.role in ('leaf', 'terminal'):
                    return
                if n.role == 'chance':
                    for e in n.edges:
                        forward(e.child, weight*float(e.probability))
                else:
                    actor = 0 if n.role == 'us' else 1
                    sigma = policy[(actor, n.infosets[actor])]
                    for e in n.edges:
                        forward(e.child, weight if actor == player else weight*sigma[e.action])
            root_weights = self.root_weights_float() if player == 0 or self.plain else [1.0]*len(self.groups)
            if self.plain:
                starts = zip((h for h, _ in self.base.root_weights), root_weights)
            else:
                starts = ((h, p*w) for chance, w in zip(self._fchance, root_weights) for h, p in chance)
            for h, weight in starts:
                forward(h, weight)
            for key, row in sums.items():
                sign = 1 if player == 0 else -1
                # No conditional utility exists at zero CF reach. Such an info
                # can be crossed only by the OTHER player's expansion walk;
                # that walk follows sigma without querying or recording Q.
                if normals[key]:
                    conditional[key] = {a: sign*v/normals[key] for a, v in row.items()}
        self._cache = values, conditional
        return self._cache

    def select_history(self, player, rng=None):
        if type(player) is not int or player not in (0, 1):
            raise ValueError('Exploring player must be 0 or 1')
        rng = self.rng if rng is None else rng
        native = self.native_conditional and self.iteration > 0
        if native:
            # C.4 Q-bar from the native pass itself (same partial pruning as
            # the solver), read only along the sampled path. Root margins are
            # the latest pass's opponent-root values plus alternates.
            values = None
            conditional = _NativeConditional(self)
        else:
            values, conditional = self._conditional()
        if self.plain:
            history = _sample(self.frontier, self._plain_weights, rng)
        else:
            keys = self._group_keys
            weights = dict(zip(keys, self.root_weights_float()))
            if native:
                root_values = dict(zip(keys, self._last_margins))
            else:
                root_values = {g.infoset: -sum(p*values[h] for h, p in chance)+alt
                               for g, chance, alt in zip(self.groups, self._fchance, self._falternate)}
            chosen = (self._root_stats.choose(root_values, weights, rng, True) if player == 1
                      else _sample(tuple(weights), list(weights.values()), rng))
            chance = self._fchance[keys.index(chosen)]
            history = _sample(tuple(h for h, _ in chance), [p for _, p in chance], rng)
        policy = self._fpolicy if self._fpolicy is not None else _LazyPolicy(self)
        while True:
            n = self.nodes[history]
            if n.role == 'terminal' or history in self.new:
                return None
            if n.role == 'leaf':
                return history
            if n.role == 'chance':
                history = _sample(tuple(e.child for e in n.edges), [e.probability for e in n.edges], rng)
                continue
            actor = 0 if n.role == 'us' else 1
            key = (actor, n.infosets[actor])
            if actor == player:
                if native and key not in conditional:
                    # Not yet traversed by its owner with positive reach in a
                    # native pass (e.g. expanded since): use the exact current
                    # Python computation for this selection.
                    native, conditional = False, self._conditional()[1]
                if key not in conditional:
                    raise ValueError('An expanding infoset needs defined positive-CF conditional values')
                stats = self._stats.setdefault(key, _ExpansionStats(self.actions[key]))
                action = stats.choose(conditional[key], policy[key], rng, True)
            else:
                # C.4's expanding-player exploration profile owns these stats;
                # visits in the other player's walk do not manufacture Q data.
                action = _sample(self.actions[key], [policy[key][a] for a in self.actions[key]], rng)
            history = next(e.child for e in n.edges if e.action == action)

    def expand_one(self, player, rng=None):
        history = self.select_history(player, rng)
        if history is not None:
            self.expand_history(history)
        return history

    def expand_next(self, rng=None):
        player = self._next_player
        self._next_player = 1-player
        return self.expand_one(player, rng)

    def expand_history(self, history, *, initial=False):
        if history not in self.active or self.nodes[history].role != 'leaf':
            raise ValueError('Only an active nonterminal boundary can be promoted')
        if initial:
            if self.iteration != 0 or history not in self.frontier:
                raise ValueError('Explicit initialization is only for a root before solving')
        elif history in self.new:
            raise ValueError('Solver must first visit a newly added boundary')
        if len(self.nodes) >= self.max_nodes:
            self.resource_status = 'tree-node-limit'
            raise ResourceLimit('Growing model node limit reached; no belief truncation')
        expansion = self.expander(history)
        return self.publish_expansion(history, expansion, initial=initial)

    def publish_expansion(self, history, expansion, *, initial=False):
        """Publish a completely evaluated immutable expansion under caller lock.

        Selection/evaluation may have happened earlier. Eligibility and topology
        are checked again so stale or duplicate work cannot alter the tree.
        """
        if history not in self.active or self.nodes[history].role != 'leaf':
            raise ValueError('Only an active nonterminal boundary can be promoted')
        if initial:
            if self.iteration != 0 or history not in self.frontier:
                raise ValueError('Explicit initialization is only for a root before solving')
        elif history in self.new:
            raise ValueError('Solver must first visit a newly added boundary')
        if not isinstance(expansion, Expansion):
            raise ValueError('Provider must return a typed complete expansion')
        children = tuple(sorted(expansion.children, key=lambda c: c.action))
        if len(self.nodes)+len(children) > self.max_nodes:
            self.resource_status = 'tree-node-limit'
            raise ResourceLimit('Complete expansion exceeds growing model node limit')
        parent, before = self.nodes[history], self.evidence[history]
        actor = self.boundary_actors[history]
        key = (actor, parent.infosets[actor])
        labels = tuple(c.action for c in children)
        if key in self.actions and self.actions[key] != labels:
            raise ValueError('Canonical infoset has inconsistent action identities')
        for child in children:
            if child.node.history in self.nodes:
                raise ValueError('A new child history cannot alias old topology')
            if not self.strict:
                continue
            self._validate_identity(child.node, child.evidence, child.boundary_actor, commit=False)
            ancestor = history
            while True:
                if any(child.node.infosets[p] == self.nodes[ancestor].infosets[p] for p in (0, 1)):
                    raise ValueError('Private stages must distinguish ancestor and descendant frontiers')
                if ancestor not in self._parents:
                    break
                ancestor = self._parents[ancestor]
            for p in (0, 1):
                if not child.evidence[p].extends(before[p]):
                    raise ValueError('Expansion cannot lose private evidence')
                delta = child.evidence[p].events[len(before[p].events):]
                acts = tuple(e.value for e in delta if e.kind == 'own_action')
                if acts != ((child.action,) if p == actor else ()):
                    raise ValueError('Expansion must record exactly the actor own action')
        # Identity collisions among NEW children also need checking before any
        # native mutation. A temporary dictionary is cheap relative to a bad game.
        # Undo log instead of copying the whole identity maps (O(tree) per
        # publication): every child already passed against the existing maps,
        # so a failure here can only come from a collision among new children.
        self._undo = []
        try:
            for child in (children if self.strict else ()):
                self._validate_identity(child.node, child.evidence, child.boundary_actor, commit=True)
        except Exception:
            for key, rkey, had_identity, had_reverse, had_turn in reversed(self._undo):
                if not had_identity:
                    self._identity.pop(key, None)
                if not had_reverse:
                    self._reverse.pop(rkey, None)
                if not had_turn:
                    self._turn.pop(key, None)
            raise
        finally:
            self._undo = None
        native_children = []
        fvalues = [float(c.node.value_us) for c in children]
        for child, v in zip(children, fvalues):
            n = child.node
            p = child.boundary_actor if n.role == 'leaf' else 0
            iset = self._infoset(p, n.infosets[p]) if n.role == 'leaf' else 0
            # add_node(to_move_white, is_terminal, leaf_value, terminal_val_white, infoset)
            native_children.append(self.engine.add_node(p == 0, n.role == 'terminal', v, v, iset))
        is_new = key not in self.actions
        infoset = self._infoset(*key)
        self.engine.promote_node(self.node_ids[history], actor == 0, infoset,
                                 list(range(len(labels))), native_children)
        self.actions[key] = labels
        self._fpolicy = None
        if is_new:
            sign = 1 if actor == 0 else -1
            # Floats order exactly: values are float evaluator outputs (or
            # 0/+-1 terminals) carried as exact Fractions.
            best = min(zip(fvalues, children), key=lambda vc: (-sign*vc[0], vc[1].action))[1].action
            for i, action in enumerate(labels):
                self.engine.seed_regret(infoset, i, float(action == best))
        for child, native_id, v in zip(children, native_children, fvalues):
            n = child.node
            self.nodes[n.history], self.evidence[n.history] = n, child.evidence
            self._fvalue[n.history] = v
            self.node_ids[n.history] = native_id
            self._parents[n.history] = history
            self._edge_info[n.history] = (child.action, None)
            self.active.add(n.history)
            self.new.add(n.history)
            if n.role == 'leaf':
                self.boundary_actors[n.history] = child.boundary_actor
        self.nodes[history] = replace(parent, role='us' if actor == 0 else 'opponent',
            edges=tuple(Edge(c.action, c.node.history) for c in children), value_us=None)
        del self.boundary_actors[history]
        self._fvalue.pop(history, None)
        if self.strict:
            # Exact receipt copy; snapshots overwrite every acting key with
            # current_policy() anyway, so the live (non-strict) path skips it.
            self.policies[key] = self.policy_at(key)
        accept = getattr(self.expander, 'accept', None)
        if callable(accept):
            accept(expansion)
        self.revision += 1
        self._cache = None
        return history

    def snapshot(self):
        from analysis.obscuro_kluss import trusted_build
        policies = dict(self.policies)
        policies.update(self.current_policy())
        with (nullcontext() if self.strict else trusted_build()):
            return self._snapshot(policies)

    def _snapshot(self, policies):
        captured = freeze_blueprint(HistoryForest(tuple(self.nodes[h] for h in sorted(self.nodes))),
            dict(self.base.root_weights), policies, self.evidence,
            version='growing-%s-%s' % (self.iteration, self.revision), objective=self.base.objective)
        return PartialBlueprint(captured, self.boundary_actors)
