"""Bounded exact private-history chess games using the course referee rules.

This is a deliberately finite integration path, not a claim that a small
full-width horizon reproduces Obscuro's incremental GT-CFR search. Belief
enumeration never receives a distinguished actual hidden board, never merges
different move histories, and fails explicitly when its resource limit binds.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json

import chess

from referee import FowBoard, fow_moves, observation, outcome, position_key
from analysis.obscuro_kluss import Edge, HistoryForest, HistoryNode
from analysis.obscuro_oracle import rational
from analysis.obscuro_reuse import PrivateHistory, freeze_blueprint

_GAME_OVER = "course-fow/public-game-over"


class ResourceLimit(RuntimeError):
    """Complete enumeration could not fit; no partial belief/game is returned."""


class InconsistentObservation(ValueError):
    """No modeled history is consistent with the supplied private observation."""


def _position(board):
    return position_key(board)


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(name + " must be a positive integer")
    return value


def _view(value):
    if (not isinstance(value, str) or len(value) != 64
            or not set(value) <= set("?PNBRQKpnbrqk-")):
        raise ValueError("Expected the referee's 64-character private observation")
    return value


def _infoset(player, private):
    # The hash receives only this player's entire private observation/action
    # sequence, never the FEN, world ID, opponent actions or opponent evidence.
    # Same digest as sha256(json.dumps([(kind, value), ...])), computed
    # incrementally from the cached prefix state (see PrivateHistory.sha_prefix).
    state = private.sha_prefix().copy()
    state.update(b"]")
    return "chess-info/%s/%s" % (player, state.hexdigest())


@dataclass(frozen=True)
class ChessHistory:
    history: str
    fen: str
    private: tuple
    positions: tuple

    def __post_init__(self):
        object.__setattr__(self, "private", tuple(self.private))
        object.__setattr__(self, "positions", tuple(tuple(p) for p in self.positions))
        if (not isinstance(self.history, str) or not self.history
                or len(self.private) != 2
                or any(not isinstance(p, PrivateHistory) for p in self.private)
                or not self.positions or self.positions[-1] != position_key(self.board())):
            raise ValueError("History needs a stable ID, both private histories and repetition positions")

    def board(self):
        return FowBoard(self.fen)


def _advance_history(hypothesis, action, perspective):
    board = hypothesis.board()
    move = chess.Move.from_uci(action)
    if move not in fow_moves(board):
        raise ValueError("Action is not referee FoW legal")
    actor = 0 if board.turn == perspective else 1
    private = list(hypothesis.private)
    private[actor] = private[actor].act(action)
    board.push(move)
    for player, color in enumerate((perspective, not perspective)):
        private[player] = private[player].observe(observation(board, color))
    child = ChessHistory(hypothesis.history + "/" + action,
                        board.fen(en_passant="fen"), tuple(private),
                        hypothesis.positions + (_position(board),))
    return _terminal_evidence(child)


def _terminal_evidence(h):
    """Knowing that play ended is public, even if its board cause was hidden."""
    if outcome(h.board(), Counter(h.positions)) is None:
        return h
    private = tuple(p if p.events[-1].value == _GAME_OVER else p.observe(_GAME_OVER)
                    for p in h.private)
    return ChessHistory(h.history, h.fen, private, h.positions)


@dataclass(frozen=True)
class ExactBelief:
    """Complete compatible histories enumerated from the public initial state.

    Call ``initial`` then ``advance`` for every post-ply wire observation.
    Pass own_action only for our own move. Unlike a placement-only belief,
    histories reaching the same board remain distinct with separate evidence.
    ``max_histories`` is a fail-fast limit, not a sampling cap.
    """
    perspective: bool
    histories: tuple
    max_histories: int
    provenance: str = "explicit-modeled-roots"

    def __post_init__(self):
        object.__setattr__(self, "histories", tuple(self.histories))
        _positive_int(self.max_histories, "max_histories")
        if (type(self.perspective) is not bool or not self.histories
                or any(not isinstance(h, ChessHistory) for h in self.histories)
                or len(self.histories) > self.max_histories
                or len({h.history for h in self.histories}) != len(self.histories)):
            raise ValueError("Belief must contain distinct histories within its stated resource limit")
        for h in self.histories:
            _validate_history(h, self.perspective)
        if len({h.private[0] for h in self.histories}) != 1:
            raise ValueError("Actual compatible belief must share our complete private history")

    @classmethod
    def initial(cls, perspective, *, max_histories=10000):
        if type(perspective) is not bool:
            raise ValueError("Perspective must be a chess color")
        _positive_int(max_histories, "max_histories")
        board = FowBoard()
        private = tuple(PrivateHistory().observe(observation(board, color))
                        for color in (perspective, not perspective))
        return cls(perspective, (ChessHistory("start", board.fen(en_passant="fen"),
                                             private, (_position(board),)),), max_histories,
                   "enumerated-from-known-start")

    @property
    def current_private(self):
        return self.histories[0].private[0]

    @property
    def current_observation(self):
        return next(e.value for e in reversed(self.current_private.events)
                    if e.kind == "observation" and len(e.value) == 64)

    @property
    def exactness(self):
        return ("exact-compatible-histories-from-known-start"
                if self.provenance == "enumerated-from-known-start"
                else "explicit-modeled-roots-completeness-not-established")

    def advance(self, view, *, own_action=None, ongoing=True):
        """Condition on the next private wire observation, returning a new ledger.

        Enemy actions are all enumerated; their probabilities are deliberately
        absent. Exact feasible support is not an opponent strategy posterior.
        The course referee sends observations only while play is ongoing, so
        the default also conditions on that public nonterminal fact. Set
        ongoing=False only for explicitly modeled post-terminal observations.
        """
        view = _view(view)
        if type(ongoing) is not bool:
            raise ValueError("ongoing must explicitly be a boolean")
        if not self.histories:
            raise InconsistentObservation("An exact belief cannot be empty")
        turns = {h.board().turn for h in self.histories}
        if len(turns) != 1:
            raise ValueError("Belief histories must have one public turn")
        own_turn = next(iter(turns)) == self.perspective
        if own_turn != (own_action is not None):
            raise ValueError("Supply exactly our own action on an own-move observation")
        if own_action is not None:
            try:
                if not isinstance(own_action, str) or chess.Move.from_uci(own_action).uci() != own_action:
                    raise ValueError("Own action must be canonical UCI")
            except (ValueError, TypeError):
                raise ValueError("Own action must be canonical UCI")
        compatible = []
        for h in self.histories:
            board = h.board()
            if outcome(board, Counter(h.positions)) is not None:
                continue
            moves = sorted(m.uci() for m in fow_moves(board))
            if own_turn:
                # Equal private evidence must determine the same executable
                # action set; don't silently discard a world where our action
                # was impossible and thereby leak hidden legality.
                if own_action not in moves:
                    raise ValueError("Own action is not legal in every compatible history")
                moves = (own_action,)
            for action in moves:
                child = _advance_history(h, action, self.perspective)
                if (observation(child.board(), self.perspective) == view
                        and (not ongoing or outcome(child.board(), Counter(child.positions)) is None)):
                    compatible.append(child)
                    if len(compatible) > self.max_histories:
                        raise ResourceLimit("Exact belief history limit exceeded; no truncation performed")
        if not compatible:
            raise InconsistentObservation("No compatible history after private observation")
        return ExactBelief(self.perspective, tuple(compatible), self.max_histories, self.provenance)


def _validate_history(h, perspective):
    if not isinstance(h, ChessHistory):
        raise ValueError("Expected explicit typed chess history")
    board = h.board()
    for player, color in enumerate((perspective, not perspective)):
        events = h.private[player].events
        if events and events[-1].value == _GAME_OVER:
            if events[-1].kind != "observation" or outcome(board, Counter(h.positions)) is None:
                raise ValueError("Public terminal evidence contradicts the board history")
            events = events[:-1]
        if (not events or events[-1].kind != "observation"
                or events[-1].value != observation(board, color)):
            raise ValueError("Each private history must end with its canonical current observation")


@dataclass(frozen=True)
class ChessGame:
    snapshot: object
    current_infoset: str
    current_histories: tuple
    horizon: int
    exactness: str
    histories: tuple
    child_values: tuple

    def history_map(self):
        return {h.history: h for h in self.histories}

    def child_value_map(self):
        return {h: dict(values) for h, values in self.child_values}

    def scope(self, *, k=2):
        return self.snapshot.forest.subgame(self.current_histories, k=k)


def build_chess_game(belief, *, horizon, leaf_evaluator, max_nodes=10000,
                     version="chess-bounded-v1"):
    """Expand all referee-legal branches through an explicit ply horizon.

    leaf_evaluator(board_copy, perspective) supplies the stated finite game's
    leaf utility; terminal results always come from ``referee.outcome`` first.
    Uniform root weights/policies are initialization choices, not historical
    opponent reaches or fabricated alternate values. No gadget is added here.
    """
    if not isinstance(belief, ExactBelief) or not belief.histories:
        raise ValueError("Expected a nonempty explicit private-history belief")
    _positive_int(horizon, "horizon")
    _positive_int(max_nodes, "max_nodes")
    if not callable(leaf_evaluator):
        raise ValueError("An explicit leaf evaluator is required")
    return build_modeled_chess_game(belief.histories, perspective=belief.perspective,
        current_private=belief.current_private, horizon=horizon, leaf_evaluator=leaf_evaluator,
        max_nodes=max_nodes, version=version, exactness=belief.exactness)


def build_modeled_chess_game(histories, *, perspective, current_private, horizon,
                             leaf_evaluator, max_nodes=10000, version="chess-modeled-v1",
                             exactness="explicit-modeled-roots-not-complete-belief",
                             neighbor_horizon=None):
    """Rebuild supplied retained/neighboring roots, keeping actual current I separate.

    The caller supplies complete supported model roots and private evidence,
    including neighbors that disagree with our actual current observation.
    This routine does not relabel those neighbors as members of actual belief.
    """
    _positive_int(horizon, "horizon")
    _positive_int(max_nodes, "max_nodes")
    if neighbor_horizon is None:
        neighbor_horizon = horizon
    _positive_int(neighbor_horizon, "neighbor_horizon")
    if neighbor_horizon > horizon:
        raise ValueError("Neighbor horizon cannot exceed current-infoset horizon")
    histories = tuple(histories)
    if (type(perspective) is not bool or not histories
            or not isinstance(current_private, PrivateHistory) or not callable(leaf_evaluator)
            or any(not isinstance(h, ChessHistory) or h.board().turn != perspective for h in histories)):
        raise ValueError("Explicit histories, current private evidence and own turn are required")
    for h in histories:
        _validate_history(h, perspective)
    roots_current = tuple(h.history for h in histories if h.private[0] == current_private)
    if not roots_current:
        raise ValueError("Current private infoset is absent from the modeled roots")
    if len({h.history for h in histories}) != len(histories):
        raise ValueError("Distinct roots need distinct history IDs")

    # Plan the finite tree before evaluating it. Shallower neighboring roots
    # remain free decisions. A boundary may not split one acting infoset into
    # decision and leaf histories, so propagate expansion depth across equal
    # actor-private evidence until closure. This avoids granting the actor the
    # hidden knowledge that one world was searched deeper than another.
    planned, members, required, pending = {}, {}, {}, deque()

    def register(h, remaining):
        h = _terminal_evidence(h)
        if h.history in planned:
            if planned[h.history]["record"] != h:
                raise ValueError("History ID aliases different explicit histories")
        else:
            if len(planned) >= max_nodes:
                raise ResourceLimit("Chess game node limit exceeded; no partial game returned")
            board = h.board()
            planned[h.history] = dict(record=h, remaining=-1, children=None,
                                     result=outcome(board, Counter(h.positions)))
        pending.append((h.history, remaining))

    for h in histories:
        register(h, horizon if h.private[0] == current_private else neighbor_horizon)
    while pending:
        history, remaining = pending.popleft()
        plan = planned[history]
        h = plan["record"]
        if plan["result"] is not None:
            plan["remaining"] = 0
            continue
        board = h.board()
        actor = 0 if board.turn == perspective else 1
        key = (actor, h.private[actor])
        members.setdefault(key, set()).add(history)
        remaining = max(remaining, required.get(key, 0))
        if remaining <= plan["remaining"]:
            continue
        plan["remaining"] = remaining
        if remaining == 0:
            continue
        if remaining > required.get(key, 0):
            required[key] = remaining
            pending.extend((member, remaining) for member in members[key] if member != history)
        if plan["children"] is None:
            plan["children"] = tuple((a, _advance_history(h, a, perspective))
                                     for a in sorted(m.uci() for m in fow_moves(board)))
        for _, child in plan["children"]:
            register(child, remaining-1)

    nodes, evidence, policies, records, child_values = [], {}, {}, [], []
    built = {}
    seen = set()

    def build(h, seeded_leaf=None):
        h = planned[h.history]["record"]
        if h.history in seen:
            raise ValueError("Distinct histories need distinct IDs")
        seen.add(h.history)
        if len(seen) > max_nodes:
            raise ResourceLimit("Chess game node limit exceeded; no partial game returned")
        board = h.board()
        infosets = tuple(_infoset(p, h.private[p]) for p in (0, 1))
        evidence[h.history] = h.private
        records.append(h)
        plan = planned[h.history]
        result = plan["result"]
        if result is not None:
            # Map the actual referee result, including its king-capturable
            # adjudication and no-move loss; do not import orthodox check rules.
            value = Fraction(0) if result[0] == "1/2-1/2" else Fraction(
                1 if (result[0] == "1-0") == perspective else -1)
            node = HistoryNode(h.history, h.fen, infosets, "terminal", value_us=value)
        elif plan["remaining"] == 0:
            value = rational(leaf_evaluator(board.copy(stack=False), perspective)
                             if seeded_leaf is None else seeded_leaf)
            if not -1 <= value <= 1:
                raise ValueError("Leaf utility must be in [-1, 1]")
            node = HistoryNode(h.history, h.fen, infosets, "leaf", value_us=value)
        else:
            actions = tuple(a for a, _ in plan["children"])
            batch = getattr(leaf_evaluator, "children", None)
            values = None
            if callable(batch):
                values = {a: rational(v) for a, v in batch(board.copy(stack=False), perspective).items()}
                if set(values) != set(actions) or any(not -1 <= v <= 1 for v in values.values()):
                    raise ValueError("Parent child evaluator must cover every FoW action with a bounded value")
            edges = tuple(Edge(a, build(child, None if values is None else values[a]))
                          for a, child in plan["children"])
            if values is not None:
                # Exact referee terminals override an evaluator's score also
                # in the expansion seeding receipt, not just at the leaf.
                for edge in edges:
                    if built[edge.child].role == "terminal":
                        values[edge.action] = built[edge.child].value_us
                child_values.append((h.history, tuple(sorted(values.items()))))
            actor = 0 if board.turn == perspective else 1
            policy = {a: Fraction(1, len(actions)) for a in actions}
            key = (actor, infosets[actor])
            if key in policies and policies[key] != policy:
                raise ValueError("Private history does not determine an executable action set")
            policies[key] = policy
            node = HistoryNode(h.history, h.fen, infosets,
                               "us" if actor == 0 else "opponent", edges)
        nodes.append(node)
        built[h.history] = node
        return h.history

    for h in histories:
        build(h)
    forest = HistoryForest(tuple(nodes))
    roots = tuple(h.history for h in histories)
    if any(forest.by_id()[h].role != "us" for h in roots):
        raise ValueError("Current game has terminal roots; terminal beliefs need adjudication")
    snapshot = freeze_blueprint(forest,
        {h: Fraction(1, len(roots)) for h in roots}, policies, evidence,
        version=version, objective="course-fow/infoset-closed-horizon-%s-neighbor-%s" % (horizon, neighbor_horizon))
    return ChessGame(snapshot, _infoset(0, current_private), roots_current, horizon,
                     exactness, tuple(records), tuple(child_values))


def close_archived_infosets(game, old_records, *, perspective, leaf_evaluator,
                           max_nodes=10000, version="chess-archive-closed-v1"):
    """Close acting/leaf boundaries in a merged historical blueprint.

    A scoped rebuild can expand one member of a private infoset while an old
    archived member remains a leaf. All archived members need the same free
    decision for a coherent profile/CFV query. This extends only such leaves,
    using the existing shared policy; it does not add archive roots to the
    native solve's current frontier or fabricate historical player reach.
    """
    _positive_int(max_nodes, "max_nodes")
    if type(perspective) is not bool or not callable(leaf_evaluator):
        raise ValueError("Perspective and explicit evaluator are required")
    snapshot = game.snapshot
    nodes = snapshot.forest.by_id()
    if len(nodes) > max_nodes:
        raise ResourceLimit("Historical model node limit exceeded before archive closure")
    records = dict(old_records)
    records.update(game.history_map())
    evidence, policies = snapshot.evidence_map(), snapshot.policy_map()
    values = game.child_value_map()
    if not set(nodes) <= records.keys():
        raise ValueError("Archive closure needs an explicit record for every historical node")
    acting = set(policies)
    pending = deque(h for h, n in nodes.items() if n.role == "leaf")
    while pending:
        history = pending.popleft()
        node = nodes[history]
        if node.role != "leaf":
            continue
        record = records[history]
        board = record.board()
        actor = 0 if board.turn == perspective else 1
        key = (actor, node.infosets[actor])
        if key not in acting:
            continue
        _validate_history(record, perspective)
        actions = tuple(sorted(m.uci() for m in fow_moves(board)))
        if not actions or set(actions) != set(policies[key]):
            raise ValueError("Archived private infoset has inconsistent executable actions")
        if len(nodes) + len(actions) > max_nodes:
            raise ResourceLimit("Historical infoset closure node limit exceeded; no partial model returned")
        batch = getattr(leaf_evaluator, "children", None)
        child_scores = None
        if callable(batch):
            child_scores = {a: rational(v) for a, v in batch(board.copy(stack=False), perspective).items()}
            if (set(child_scores) != set(actions)
                    or any(not -1 <= v <= 1 for v in child_scores.values())):
                raise ValueError("Parent child evaluator must cover every FoW action with a bounded value")
        edges = []
        for action in actions:
            child = _advance_history(record, action, perspective)
            if child.history in nodes:
                raise ValueError("Archived leaf child aliases an existing historical node")
            child_board = child.board()
            result = outcome(child_board, Counter(child.positions))
            if result is not None:
                value = Fraction(0) if result[0] == "1/2-1/2" else Fraction(
                    1 if (result[0] == "1-0") == perspective else -1)
                role = "terminal"
            else:
                value = rational(leaf_evaluator(child_board.copy(stack=False), perspective)
                                 if child_scores is None else child_scores[action])
                if not -1 <= value <= 1:
                    raise ValueError("Leaf utility must be in [-1, 1]")
                role = "leaf"
            if child_scores is not None:
                child_scores[action] = value
            infosets = tuple(_infoset(p, child.private[p]) for p in (0, 1))
            nodes[child.history] = HistoryNode(child.history, child.fen, infosets, role,
                                                value_us=value)
            records[child.history], evidence[child.history] = child, child.private
            if role == "leaf":
                pending.append(child.history)
            edges.append(Edge(action, child.history))
        nodes[history] = HistoryNode(history, record.fen, node.infosets,
                                     "us" if actor == 0 else "opponent", tuple(edges))
        if child_scores is not None:
            values[history] = child_scores
    closed = freeze_blueprint(HistoryForest(tuple(nodes.values())), dict(snapshot.root_weights),
                              policies, evidence, version=version, objective=snapshot.objective)
    return replace(game, snapshot=closed,
                   histories=tuple(records[h] for h in nodes),
                   child_values=tuple((h, tuple(sorted(scores.items())))
                                      for h, scores in sorted(values.items())))
