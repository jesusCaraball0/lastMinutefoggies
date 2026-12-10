"""Exact feasible COURSE STATES, separately from modeled private search histories.

Different enemy histories reaching the same future-relevant game state merge.
The stored enemy private history is only a feasible representative; a newly
sampled search root explicitly assumes enemy perfect information (C.1). It is
never substituted for an old retained search history or a Bayesian posterior.
"""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache

import contextlib
import os
import time
import chess
from referee import fow_moves, observation, outcome, position_key
from analysis.obscuro_chess_game import (ExactBelief, ChessHistory, ResourceLimit,
    InconsistentObservation, _advance_history, _terminal_evidence, _validate_history, _view, _positive_int)


def _visible_mask(board, perspective):
    """Referee move visibility using attack bitboards, without move objects."""
    own = board.occupied_co[perspective]
    pawns = board.pawns & own
    visible = own
    for sq in chess.scan_forward(own & ~board.pawns):
        visible |= board.attacks_mask(sq)
    if perspective:
        single = (pawns << 8) & chess.BB_ALL & ~board.occupied
        visible |= single | ((single & chess.BB_RANK_3) << 8 & ~board.occupied)
        attacks = ((pawns & ~chess.BB_FILE_A) << 7) | ((pawns & ~chess.BB_FILE_H) << 9)
    else:
        single = (pawns >> 8) & ~board.occupied
        visible |= single | ((single & chess.BB_RANK_6) >> 8 & ~board.occupied)
        attacks = ((pawns & ~chess.BB_FILE_H) >> 7) | ((pawns & ~chess.BB_FILE_A) >> 9)
    visible |= attacks & board.occupied_co[not perspective]
    if perspective == board.turn:
        for move in board.generate_pseudo_legal_ep():
            visible |= chess.BB_SQUARES[move.to_square]
            visible |= chess.BB_SQUARES[move.to_square - 8 if perspective else move.to_square + 8]
    # A legal castle's destination is already visible along its rook's clear
    # path. Its rook is already visible as an own piece, so no extra squares.
    return visible


def _state_observation(board, perspective):
    visible = _visible_mask(board, perspective)
    chars = ['?'] * 64
    for sq in chess.scan_forward(visible):
        chars[sq] = '-'
    for color in (True, False):
        for kind in chess.PIECE_TYPES:
            symbol = chess.piece_symbol(kind)
            if color:
                symbol = symbol.upper()
            for sq in chess.scan_forward(board.pieces_mask(kind, color) & visible):
                chars[sq] = symbol
    return ''.join(chars)


@lru_cache(maxsize=8192)
def _fen_rank(rank):
    for length in range(8, 1, -1):
        rank = rank.replace('1' * length, str(length))
    return rank


def _board_fen(board):
    """Canonical placement without 64 repeated Python piece lookups."""
    chars = ['1'] * 64
    for color in (True, False):
        for kind in chess.PIECE_TYPES:
            symbol = chess.piece_symbol(kind)
            if color:
                symbol = symbol.upper()
            for sq in chess.scan_forward(board.pieces_mask(kind, color)):
                chars[sq] = symbol
    return '/'.join(_fen_rank(''.join(chars[rank:rank+8])) for rank in range(56, -1, -8))


def _successor_record(history, fen, private, positions):
    """Internal canonical transition: its board/key were just checked in advance.

    Avoid parsing the FEN back into a second board solely to verify the last
    repetition key again. External ChessHistory construction stays validated.
    """
    record = object.__new__(ChessHistory)
    object.__setattr__(record, 'history', history)
    object.__setattr__(record, 'fen', fen)
    object.__setattr__(record, 'private', private)
    object.__setattr__(record, 'positions', positions)
    return record


def _observation_filter(view, perspective):
    """Compare canonical visibility with bitboards before allocating histories."""
    visible = empty = 0
    pieces = {}
    for sq, symbol in enumerate(view):
        if symbol == '?':
            continue
        bit = chess.BB_SQUARES[sq]
        visible |= bit
        if symbol == '-':
            empty |= bit
        else:
            piece = chess.Piece.from_symbol(symbol)
            key = (piece.piece_type, piece.color)
            pieces[key] = pieces.get(key, 0) | bit

    def matches(board):
        if board.occupied & empty:
            return False
        for (kind, color), mask in pieces.items():
            if board.pieces_mask(kind, color) & mask != mask:
                return False
        return _visible_mask(board, perspective) == visible

    return matches


def relevant_positions(record):
    """Repetition keys since the last irreversible transition.

    Captures/pawn moves reset the halfmove clock. Earlier positions cannot be
    revisited after either. Castling rights only disappear, so keys with older
    rights cannot recur either. This uses referee keys, never orthodox check/EP
    legality; retaining extra EP keys is conservative and exact.
    """
    # A record's last position is its own referee key (ChessHistory checks
    # this), so neither field needs a parsed board.
    halfmove = int(record.fen.split(' ')[4])
    tail = record.positions[-(halfmove+1):]
    rights = record.positions[-1][2]
    return tuple(p for p in tail if p[2] == rights)


def course_state_key(record):
    return (record.fen, tuple(sorted((repr(p), n) for p, n in Counter(relevant_positions(record)).items())))


@dataclass(frozen=True)
class ExactStateBelief:
    perspective: bool
    histories: tuple
    max_states: int | None
    provenance: str = 'explicit-state-support'

    def __post_init__(self):
        object.__setattr__(self, 'histories', tuple(self.histories))
        if self.max_states is not None:
            _positive_int(self.max_states, 'max_states')
        if (type(self.perspective) is not bool or not self.histories
                or (self.max_states is not None and len(self.histories) > self.max_states)
                or any(not isinstance(h, ChessHistory) for h in self.histories)):
            raise ValueError('Complete state support needs typed representatives within its resource bound')
        keys = tuple(course_state_key(h) for h in self.histories)
        if len(set(keys)) != len(self.histories):
            raise ValueError('Duplicate future-relevant states in projected belief')
        object.__setattr__(self, 'state_keys', keys)
        if len({h.private[0] for h in self.histories}) != 1:
            raise ValueError('State support must share the actual complete private observation/action history')
        for h in self.histories:
            _validate_history(h, self.perspective)

    @classmethod
    def initial(cls, perspective, *, max_states=None):
        initial = ExactBelief.initial(perspective)
        return cls(perspective, initial.histories, max_states, 'enumerated-from-known-start')

    def _filtered_successors(self, compatible):
        """Publish the already validated transition, without re-enumeration.

        advance starts with validated records, constructs canonical referee
        observations, checks terminals, deduplicates and enforces the bound.
        Re-running the public constructor here recomputed both observations
        and parsed every FEN several times. External construction still uses
        full __post_init__ validation.
        """
        result = object.__new__(ExactStateBelief)
        object.__setattr__(result, 'perspective', self.perspective)
        keys = tuple(sorted(compatible))
        object.__setattr__(result, 'histories', tuple(compatible[k] for k in keys))
        object.__setattr__(result, 'state_keys', keys)
        object.__setattr__(result, 'max_states', self.max_states)
        object.__setattr__(result, 'provenance', self.provenance)
        return result

    @property
    def current_private(self):
        return self.histories[0].private[0]

    @property
    def current_observation(self):
        return next(e.value for e in reversed(self.current_private.events)
                    if e.kind == 'observation' and len(e.value) == 64)

    @property
    def exactness(self):
        return ('exact-compatible-course-states-from-known-start' if self.provenance == 'enumerated-from-known-start'
                else 'explicit-state-support-completeness-not-established')

    @property
    def size(self):
        return len(self.histories)

    def represented_count(self, represented):
        """Number of distinct current states the given records stand for.
        Several retained histories can reach one state, so this, not the
        record count, decides how many fresh roots C.1 still has to add."""
        keys = set(self.state_keys)
        return len({k for r in represented if (k := course_state_key(r)) in keys})

    def sample_roots(self, rng, need, represented):
        """Uniform sample without replacement of states not represented by
        the given records, in key order (C.1 root supplementation)."""
        excluded = {course_state_key(r) for r in represented}
        pool = dict(zip(self.state_keys, self.histories))
        candidates = [pool[key] for key in sorted(pool) if key not in excluded]
        return rng.sample(candidates, min(need, len(candidates)))

    def advance(self, view, *, own_action=None, ongoing=True):
        view = _view(view)
        if type(ongoing) is not bool:
            raise ValueError('Explicit boolean public continuation status required')
        turns = {h.board().turn for h in self.histories}
        if len(turns) != 1:
            raise ValueError('Feasible states must have one public turn')
        own = next(iter(turns)) == self.perspective
        if own != (own_action is not None):
            raise ValueError('Own action is required exactly on our move transition')
        if own and (not isinstance(own_action, str) or chess.Move.from_uci(own_action).uci() != own_action):
            raise ValueError('Canonical UCI own action required')
        compatible = {}
        matches = _observation_filter(view, self.perspective)
        our_private = self.current_private
        if own:
            our_private = our_private.act(own_action)
        our_private = our_private.observe(view)
        for record in self.histories:
            board = record.board()
            if outcome(board, Counter(record.positions), key=record.positions[-1]) is not None:
                continue
            actions = sorted(m.uci() for m in fow_moves(board))
            if own:
                if own_action not in actions:
                    raise ValueError('Own executable action must be legal in every feasible state')
                actions = (own_action,)
            for action in actions:
                # Reject incompatible boards before computing BOTH players'
                # full histories, FENs, repetition keys and terminal evidence.
                # Already selected from fow_moves; push_uci would regenerate
                # the entire legal set for every successor.
                board.push(chess.Move.from_uci(action))
                try:
                    if not matches(board):
                        continue
                    placement = _board_fen(board)
                    position = position_key(board, board_fen=placement)
                    positions = (record.positions + (position,))[-(board.halfmove_clock+1):]
                    positions = tuple(p for p in positions if p[2] == position[2])
                    terminal = outcome(board, Counter(positions), key=position)
                    if ongoing and terminal is not None:
                        continue
                    fen = ' '.join((placement, 'w' if board.turn else 'b',
                                    board.castling_xfen(),
                                    chess.square_name(board.ep_square) if board.ep_square is not None else '-',
                                    str(board.halfmove_clock), str(board.fullmove_number)))
                    key = (fen, tuple(sorted((repr(p), n) for p, n in Counter(positions).items())))
                    history = record.history + '/' + action
                    previous = compatible.get(key)
                    if previous is not None and previous.history <= history:
                        continue
                    opponent = record.private[1]
                    if not own:
                        opponent = opponent.act(action)
                    opponent = opponent.observe(_state_observation(board, not self.perspective))
                    child = _successor_record(history, fen, (our_private, opponent), positions)
                    if terminal is not None:
                        child = _terminal_evidence(child)
                    compatible[key] = child
                    if self.max_states is not None and len(compatible) > self.max_states:
                        raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
                finally:
                    board.pop()
        if not compatible:
            raise InconsistentObservation('No feasible state after private observation')
        return self._filtered_successors(compatible)


    # Original slow enumeration (python-chess per child, full constructor
    # validation), kept as the reference for differential tests.
    def advance_reference(self, view, *, own_action=None, ongoing=True):
        view = _view(view)
        if type(ongoing) is not bool:
            raise ValueError('Explicit boolean public continuation status required')
        turns = {h.board().turn for h in self.histories}
        if len(turns) != 1:
            raise ValueError('Feasible states must have one public turn')
        own = next(iter(turns)) == self.perspective
        if own != (own_action is not None):
            raise ValueError('Own action is required exactly on our move transition')
        if own and (not isinstance(own_action, str) or chess.Move.from_uci(own_action).uci() != own_action):
            raise ValueError('Canonical UCI own action required')
        compatible = {}
        for record in self.histories:
            board = record.board()
            if outcome(board, Counter(record.positions)) is not None:
                continue
            actions = sorted(m.uci() for m in fow_moves(board))
            if own:
                if own_action not in actions:
                    raise ValueError('Own executable action must be legal in every feasible state')
                actions = (own_action,)
            for action in actions:
                child = _advance_history(record, action, self.perspective)
                next_board = child.board()
                if observation(next_board, self.perspective) != view:
                    continue
                if ongoing and outcome(next_board, Counter(child.positions)) is not None:
                    continue
                child = replace(child, positions=relevant_positions(child))
                key = course_state_key(child)
                previous = compatible.get(key)
                if previous is None or child.history < previous.history:
                    compatible[key] = child
                if self.max_states is not None and len(compatible) > self.max_states:
                    raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
        if not compatible:
            raise InconsistentObservation('No feasible state after private observation')
        return ExactStateBelief(self.perspective,
            tuple(compatible[k] for k in sorted(compatible)), self.max_states, self.provenance)



SAMPLED_PROVENANCE = 'sampled-subset-after-state-cap'
REPAIRED_PROVENANCE = 'repaired-to-current-observation'


def _env_seconds(name, default):
    return float(os.environ.get(name, default))


@contextlib.contextmanager
def _sub_deadline(seconds):
    """Tighten NativeStateBelief.deadline to now + seconds for a block."""
    saved = NativeStateBelief.deadline
    limit = time.monotonic() + seconds
    NativeStateBelief.deadline = limit if saved is None else min(saved, limit)
    try:
        yield
    finally:
        NativeStateBelief.deadline = saved


def _advance_scored(native, view, own_action):
    """native.advance, weighting children by the opponent model on the
    opponent's move when ``NativeStateBelief.opponent_scorer`` is set."""
    scorer = NativeStateBelief.opponent_scorer
    if scorer is None or own_action is not None:
        return native.advance(view, own_action)
    started = time.monotonic()
    # Only the heaviest states get the model (scorer.top, None: all); the rest
    # get uniform odds over their legal moves.
    rows, queries = native.opponent_queries(scorer.window, getattr(scorer, 'top', None))
    hits, uniform = getattr(scorer, 'hits', 0), getattr(scorer, 'uniform', 0)
    # Cache hits from the tournament prefetch are free; misses are scored
    # until the scorer's own deadline or the belief step's, whichever is first.
    if NativeStateBelief.deadline is not None and hasattr(scorer, 'deadline'):
        logp = scorer.score(queries, deadline=NativeStateBelief.deadline)
    else:
        logp = scorer.score(queries)
    NativeStateBelief.last_model_step = dict(states=len(rows), queries=len(queries),
                                             cached=getattr(scorer, 'hits', 0) - hits,
                                             uniform=getattr(scorer, 'uniform', 0) - uniform,
                                             seconds=time.monotonic() - started)
    return native.advance(view, None, rows, [q[2] for q in queries], logp)


class NativeStateBelief:
    """``ExactStateBelief`` backed by ``fow_rust.CourseStateBelief``.

    Same exact support, representatives and key order (differential tests in
    ``analysis/test_obscuro_native_belief.py``), without materializing every
    state: records are built only for sampled roots, and the opponent's
    private history is replayed natively along the representative history.
    """

    def __init__(self, perspective, native, current_private, max_states, provenance):
        self.perspective, self.max_states, self.provenance = perspective, max_states, provenance
        self._native, self.current_private = native, current_private

    @classmethod
    def initial(cls, perspective, *, max_states=100000):
        import fow_rust
        _positive_int(max_states, 'max_states')
        reference = ExactStateBelief.initial(perspective, max_states=max_states)
        return cls(perspective, fow_rust.CourseStateBelief(perspective, max_states),
                   reference.current_private, max_states, reference.provenance)

    current_observation = ExactStateBelief.current_observation
    exactness = ExactStateBelief.exactness

    @property
    def size(self):
        return self._native.size()

    def record(self, i):
        from analysis.obscuro_reuse import PrivateEvent, PrivateHistory
        history, fen, positions, events = self._native.record(i)
        opponent = PrivateHistory(tuple(PrivateEvent(kind, value) for kind, value in events))
        return ChessHistory(history, fen, (self.current_private, opponent), tuple(positions))

    @property
    def histories(self):
        """Every state, materialized (costly: for tests and small beliefs)."""
        return tuple(self.record(i) for i in range(self.size))

    def represented_count(self, represented):
        """Same as ``ExactStateBelief.represented_count``."""
        return len({i for r in represented
                    if (i := self._native.index_of(r.fen, list(relevant_positions(r)))) is not None})

    def sample_roots(self, rng, need, represented):
        """Same draw as ``ExactStateBelief.sample_roots`` for the same rng."""
        excluded = sorted({i for r in represented
                           if (i := self._native.index_of(r.fen, list(relevant_positions(r)))) is not None})
        available = self.size - len(excluded)
        out = []
        for j in rng.sample(range(available), min(need, available)):
            for e in excluded:  # candidate j -> state index, skipping excluded
                if e <= j:
                    j += 1
                else:
                    break
            out.append(self.record(j))
        return out

    def sample_roots_weighted(self, rng, need, represented):
        """(records, priors): the C.1 top-up drawn half by opponent-model
        weight, half uniformly, from states the retained tree does not cover."""
        from analysis.obscuro_root_sampling import sample_topup_indices
        weights = self.weights
        if weights is None:
            return self.sample_roots(rng, need, represented), None
        excluded = {i for r in represented
                    if (i := self._native.index_of(r.fen, list(relevant_positions(r)))) is not None}
        indices, priors = sample_topup_indices(rng, self.size, need, excluded, weights)
        return [self.record(j) for j in indices], priors

    def group_masses(self, groups):
        """Opponent-model mass of each group of records (a list of record
        lists): the summed weight of the distinct belief states the group
        covers, 0.0 when none of its records is in the belief. None while
        the belief is uniform."""
        weights = self.weights
        if weights is None:
            return None
        out = []
        for records in groups:
            indices = {i for r in records
                       if (i := self._native.index_of(r.fen, list(relevant_positions(r)))) is not None}
            out.append(float(sum(weights[i] for i in indices)))
        return out

    # Sampled-belief recovery: the last exact belief before the first cap
    # overflow and the transitions since (set on beliefs derived from it).
    anchor = None
    trail = ()
    # Optional time.monotonic() deadline for one advance (None: unbounded, the
    # research default). The tournament driver sets it so a runaway recovery
    # becomes a ResourceLimit instead of a lost clock.
    deadline = None
    # Count of particle repairs in this process (telemetry).
    repairs = 0
    own_filtered = 0       # own-move steps done by filtering a prepared step
    # Opponent model (opponent_model.scorer.OpponentScorer or None: uniform).
    # When set, each opponent move multiplies every state's weight by
    # π(move | what the opponent saw); see course_belief.rs.
    opponent_scorer = None
    last_model_step = None

    def prepare_own(self, own_action):
        """Apply our ``own_action`` to every state now, without the view that
        follows it (the arena sends that only with the opponent's reply), so
        the next ``advance`` only filters by the view. Run while the opponent
        thinks; returns the successor count, or None (step over the cap,
        empty, or an engine without ``filter``)."""
        self.after_own = None
        if not hasattr(self._native, 'filter'):
            return None
        nxt = self._native.advance_own_unfiltered(own_action)
        if nxt in ('limit', 'empty'):
            return None
        self.after_own = (own_action, nxt)
        return nxt.size()

    def opponent_queries_after(self, own_action, top):
        """The opponent-model queries for the opponent's decision after our
        `own_action`, from every state advanced by it without the view that
        follows (a superset of the next belief): what to prefetch while the
        opponent thinks. [] when there is no model or the step fails."""
        scorer = NativeStateBelief.opponent_scorer
        if scorer is None:
            return []
        if hasattr(self._native, 'opponent_queries_after'):
            # In place: the heaviest `top` states with our move applied on
            # the fly, heaviest first, no copy of the belief.
            return self._native.opponent_queries_after(own_action, scorer.window, top)
        nxt = self._native.advance_own_unfiltered(own_action)
        if nxt in ('limit', 'empty'):
            return []
        rows, queries = nxt.opponent_queries(scorer.window, top)
        if not queries or not hasattr(nxt, 'internal_logw'):
            return queries
        # Heaviest query first (by its heaviest state), so a prefetch the
        # opponent's reply cuts short has scored the queries that matter;
        # the native order is by state index.
        import numpy as np
        rows = np.asarray(rows, dtype=np.int64)
        logw = np.asarray(nxt.internal_logw())
        scored = rows != 0xFFFFFFFF
        best = np.full(len(queries), -np.inf)
        np.maximum.at(best, rows[scored], logw[scored])
        return [queries[i] for i in np.argsort(-best, kind='stable')]

    @property
    def weights(self):
        """Per-state weights in key order (sum 1), or None while uniform."""
        if NativeStateBelief.opponent_scorer is None:
            return None
        return self._native.weights()

    @classmethod
    def _check_deadline(cls):
        if cls.deadline is not None and time.monotonic() > cls.deadline:
            raise ResourceLimit('Belief step exceeded its time allowance')

    # Above this share of the cap, probe the step's growth first: a step
    # predicted to overflow subsamples its parents before the (scored) full
    # step instead of after it, which ran the model and the whole native
    # step once only to throw the result away (arena v7: about half of each
    # 12-19 s turn at ~350k states).
    PREDICT_FROM = 0.125

    def _step(self, view, own_action, rng):
        """One transition; on the memory cap, advance a subset of parents
        (``_cap_subset``) sized (from a probe) so its successors fill the cap.
        Large beliefs probe first and subsample up front when the step is
        predicted to overflow. Returns (native or 'empty', sampled)."""
        after = getattr(self, 'after_own', None)
        self.after_own = None
        if own_action is not None and after is not None and after[0] == own_action:
            # Our move was applied to every state while the opponent thought
            # (``prepare_own``): keep the successors that match the view
            # instead of recomputing the step. Same result as the step.
            NativeStateBelief.own_filtered += 1
            return after[1].filter(view), False
        n = self.size
        sampling = os.environ.get('OBSCURO_BELIEF_SAMPLE') == '1'   # the arena opts in
        ratio, result = None, 'limit'
        if sampling and n > self.PREDICT_FROM * self.max_states:
            ratio = self._growth(view, own_action, rng, n)
            if ratio * n <= .9 * self.max_states:
                ratio = None          # predicted to fit: one full step
        if ratio is None:
            result = _advance_scored(self._native, view, own_action)
            if result != 'limit':
                return result, False
            if not sampling:
                raise ResourceLimit('Exact feasible-state limit exceeded; no support truncation performed')
            ratio = self._growth(view, own_action, rng, n)
        keep = min(n - 1, int(.8 * self.max_states / ratio) if ratio > 0 else n - 1)
        while result == 'limit':
            if keep < 1:
                raise ResourceLimit('State cap too small to advance even one sampled parent')
            result = _advance_scored(self._native.subsample(self._cap_subset(rng, n, keep)), view, own_action)
            keep //= 2
        return result, True

    def _growth(self, view, own_action, rng, n):
        """Successors per parent of this step, from an unscored probe of up to
        256 random parents (cheap: no model, a few hundred states)."""
        probe_n = min(n - 1, 256)
        if probe_n < 1:
            return float(self.max_states)
        probe = self._native.subsample(rng.sample(range(n), probe_n)).advance(view, own_action)
        size = probe.size() if probe not in ('limit', 'empty') else (self.max_states if probe == 'limit' else 0)
        return size / probe_n

    def _cap_subset(self, rng, n, keep):
        """Parents kept at the memory cap (internal indices). Uniform while
        the belief is uniform; with the opponent model, the heaviest half of
        ``keep`` plus a uniform draw from the rest, so likely boards (often
        the true one) survive the cut and unlikely ones are still covered.
        Kept states keep their weights: the result is the model's belief
        restricted to the subset."""
        if NativeStateBelief.opponent_scorer is None or not hasattr(self._native, 'internal_logw'):
            return rng.sample(range(n), keep)
        import numpy as np
        logw = np.asarray(self._native.internal_logw())
        heavy = keep // 2
        order = np.argsort(-logw, kind='stable')   # heaviest first, ties by index
        top, rest = order[:heavy].tolist(), order[heavy:].tolist()
        return top + rng.sample(rest, keep - heavy)

    @staticmethod
    def _exact_replay(anchor, trail):
        """The exact belief after `trail` from the exact `anchor`, computed in
        parent chunks (later observations prune each chunk) and merged with
        deduplication. None if some lineage or the union exceeds the cap."""
        native = anchor._native
        chunk = max(1, anchor.max_states // 40)
        pending = [list(range(i, min(i + chunk, anchor.size))) for i in range(0, anchor.size, chunk)]
        survivors = []
        while pending:
            part = pending.pop()
            current = native.subsample(part)
            for view, action in trail:
                NativeStateBelief._check_deadline()
                current = _advance_scored(current, view, action)
                if current in ('limit', 'empty'):
                    break
            if current == 'limit':
                if len(part) == 1:
                    return None
                pending += [part[:len(part)//2], part[len(part)//2:]]
            elif current != 'empty':
                survivors.append(current)
        if not survivors:
            return 'empty'
        return survivors[0].merge(survivors[1:])

    def resample(self, steps, *, keep=20000, attempts=8, seed=0):
        """Cheap recovery for a sampled belief whose exact recovery ran out of
        time: re-derive from the anchor through the trail plus ``steps``
        ((view, own_action) pairs not yet applied to self), subsampling to at
        most ``keep`` parents before every step. Still a subset of the exact
        support, never invented states. Raises InconsistentObservation if every
        attempt empties."""
        import random as _random
        if self.anchor is None:
            raise ResourceLimit('No anchor: belief is exact, nothing to resample')
        trail = tuple(self.trail) + tuple((_view(v), a) for v, a in steps)
        private = self.current_private
        for v, a in steps:
            if a is not None:
                private = private.act(a)
            private = private.observe(_view(v))
        for attempt in range(attempts):
            rng = _random.Random(seed * 7919 + attempt)
            current = self.anchor
            for v, a in trail:
                NativeStateBelief._check_deadline()
                if current.size > keep:
                    current = NativeStateBelief(self.perspective, current._native.subsample(
                        sorted(rng.sample(range(current.size), keep))), None, self.max_states, SAMPLED_PROVENANCE)
                native, _ = current._step(v, a, rng)
                if native == 'empty':
                    current = None
                    break
                current = NativeStateBelief(self.perspective, native, None, self.max_states, SAMPLED_PROVENANCE)
            if current is not None:
                out = NativeStateBelief(self.perspective, current._native, private, self.max_states, SAMPLED_PROVENANCE)
                out.anchor, out.trail = self.anchor, trail
                return out
        raise InconsistentObservation('No feasible state after resampling from the anchor')

    def advance(self, view, *, own_action=None, ongoing=True):
        import random as _random
        if ongoing is not True:
            raise ValueError('Native belief models ongoing play only; use ExactStateBelief.advance_reference')
        view = _view(view)
        sampled_before = self.provenance == SAMPLED_PROVENANCE
        rng = _random.Random(self.size * 1000003 + len(self.current_private.events))
        result, cut = self._step(view, own_action, rng)
        anchor = self.anchor if sampled_before else (self if cut else None)
        trail = self.trail + ((view, own_action),) if (sampled_before or cut) else ()
        provenance = SAMPLED_PROVENANCE if anchor is not None else self.provenance
        if result == 'empty' and anchor is not None:
            # Every kept state was contradicted: recompute the exact current
            # belief from the last exact one; if it fits, we are exact again.
            # Both history-consistent recoveries get a short allowance (long
            # replays rarely succeed: 60 s exact replays timed out on 6 of 20
            # game sides), then the belief is repaired from the current view.
            try:
                with _sub_deadline(_env_seconds('OBSCURO_EXACT_RECOVERY_SECONDS', 2.0)):
                    exact = self._exact_replay(anchor, trail)
            except ResourceLimit:
                exact = None
            if exact not in (None, 'empty'):
                result, anchor, trail, provenance = exact, None, (), anchor.provenance
            else:
                try:
                    with _sub_deadline(_env_seconds('OBSCURO_REDERIVE_SECONDS', 2.0)):
                        for attempt in range(1, 6):  # sampled re-derivation
                            rng = _random.Random(attempt * 7919 + len(trail))
                            current = anchor
                            for v, a in trail:
                                NativeStateBelief._check_deadline()
                                current, _ = current._step(v, a, rng)
                                if current == 'empty':
                                    break
                                current = NativeStateBelief(self.perspective, current, None, self.max_states, SAMPLED_PROVENANCE)
                            if current != 'empty':
                                result = current._native
                                break
                except ResourceLimit:
                    pass
        if result == 'empty' and os.environ.get('OBSCURO_BELIEF_REPAIR', '1') == '1':
            # Particle repair: successors edited to match this view. They
            # agree with the current observation, not the whole history, so
            # they start a new root (no anchor) with their own provenance.
            target = min(self.max_states, int(os.environ.get('OBSCURO_REPAIR_STATES', '50000')))
            repaired = self._native.repair(view, own_action, self.size * 1000003 + len(trail), target)
            if repaired != 'empty':
                result, anchor, trail, provenance = repaired, None, (), REPAIRED_PROVENANCE
                NativeStateBelief.repairs += 1
        if result == 'empty':
            raise InconsistentObservation('No feasible state after private observation')
        private = self.current_private
        if own_action is not None:
            private = private.act(own_action)
        out = NativeStateBelief(self.perspective, result, private.observe(view), self.max_states, provenance)
        out.anchor, out.trail = anchor, trail
        return out
