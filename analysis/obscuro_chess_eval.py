"""Explicit SF14 depth-one parent MultiPV evaluator for integration experiments.

ZS21 Appendix D.1 specifies tanh(cp/600); the baseline's scale500 is retained
in its original profile. FoW-only/invalid positions have an explicitly counted
material fallback and therefore are a declared evaluation deviation.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import math
import threading
import time
from pathlib import Path

import chess
from referee import fow_moves, outcome, position_key
from fow_chess.cfr.leaf_eval_stockfish import StockfishLeafEval


NETWORK_SHA256 = '3475407dc19973ea44467678634cce023d620e419770c111cc8937fe6689ec87'


class ChessEvaluator:
    def __init__(self, path, *, fallback='error', network=None):
        if fallback not in ('error', 'material'):
            raise ValueError('Evaluator fallback must be error or material')
        self._peer_lock, self._peers = threading.Lock(), []
        self.path = Path(path).resolve()
        self.fallback = fallback
        # Lean UCI client: same command stream and values as python-chess
        # (vendor/misty/tests/test_leaf_eval_semantics.py), ~3x faster per call.
        self._eval = StockfishLeafEval(path=str(self.path), tanh_scale_cp=600.0,
                                      threads=1, use_lean=True)
        self.name = self._eval._engine.id.get('name', '')
        if not (self.name == 'Stockfish 14' or self.name.startswith('Stockfish 14 ')):
            self.close()
            raise ValueError('Experimental pinned evaluator requires Stockfish 14, got '+self.name)
        self.binary_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.network = Path(network).resolve() if network is not None else self.path.parent / 'nn-3475407dc199.nnue'
        try:
            self.network_sha256 = hashlib.sha256(self.network.read_bytes()).hexdigest()
            if self.network_sha256 != NETWORK_SHA256:
                raise ValueError('Pinned SF14 network hash mismatch')
            self._eval._engine.configure({'EvalFile': str(self.network)})
        except Exception:
            self.close()
            raise
        self.fallback_count = 0
        self.batch_count = 0
        self.castling_child_queries = 0
        self.eval_seconds = 0.0  # wall time inside SF14 queries (telemetry only)
        self._children = {}

    def peer(self):
        """Borrow an independent persistent pinned process for one worker."""
        with self._peer_lock:
            for entry in self._peers:
                if not entry[1]:
                    entry[1] = True
                    return _PeerLease(self, entry)
            entry = [ChessEvaluator(self.path, fallback=self.fallback, network=self.network), True]
            self._peers.append(entry)
            return _PeerLease(self, entry)

    def close(self):
        for entry in getattr(self, '_peers', ()):
            entry[0].close()
        self._eval.close()

    def _fallback(self, board, side):
        if self.fallback == 'error':
            raise RuntimeError('SF14 has no score for FoW child; explicit material fallback opt-in required')
        self.fallback_count += 1
        values = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                  chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
        cp = sum((1 if piece.color == side else -1)*values[piece.piece_type]
                 for piece in board.piece_map().values())
        return Fraction(str(math.tanh(cp/600)))

    def __call__(self, board, side):
        # Only initial boundary/root evaluations use the single-position path;
        # newly expanded children use children(parent) in the game builder.
        if not board.is_valid():
            return self._fallback(board, side)
        before = self._eval.fallback_count
        started = time.monotonic()
        value = self._eval.evaluate(board, side)
        self.eval_seconds += time.monotonic()-started
        if self._eval.fallback_count != before:
            return self._fallback(board, side)
        return Fraction(str(value))

    def children(self, board, side):
        key = (board.fen(en_passant='fen'), side)
        if key not in self._children:
            self.batch_count += 1
            started = time.monotonic()
            raw = self._eval.evaluate_children(board, side)
            result = {}
            for move in fow_moves(board):
                child = board.copy(stack=False)
                child.push(move)
                terminal = outcome(child, Counter({position_key(child): 1}))
                if terminal is not None:
                    result[move.uci()] = Fraction(0) if terminal[0] == '1/2-1/2' else Fraction(
                        1 if (terminal[0] == '1-0') == side else -1)
                elif move in raw:
                    result[move.uci()] = Fraction(str(raw[move]))
                elif board.is_castling(move) and child.is_valid():
                    # Orthodox SF omits FoW castling out of/through check.
                    # The resulting safe, nonterminal position is standard-
                    # evaluable: use the SAME pinned SF14, never material.
                    before = self._eval.fallback_count
                    score = self._eval.evaluate(child, side)
                    if self._eval.fallback_count != before:
                        raise RuntimeError('SF14 failed evaluating a nonterminal FoW castling child')
                    self.castling_child_queries += 1
                    result[move.uci()] = Fraction(str(score))
                else:
                    result[move.uci()] = self._fallback(child, side)
            self.eval_seconds += time.monotonic()-started
            self._children[key] = result
        return dict(self._children[key])

    def children_for(self, board, side, nonterminal):
        """Parent MultiPV values for the caller's NONTERMINAL children only.

        Same values as children(): the caller (ChessExpander) has already
        classified referee terminals with the full repetition history, so the
        per-child push/outcome/key recomputation here is skipped.
        ``nonterminal`` is a sequence of (uci, child_board) pairs."""
        self.batch_count += 1
        raw = self._eval.evaluate_children(board, side)
        result = {}
        for uci, child in nonterminal:
            move = chess.Move.from_uci(uci)
            if move in raw:
                result[uci] = Fraction(str(raw[move]))
            elif board.is_castling(move) and child.is_valid():
                before = self._eval.fallback_count
                score = self._eval.evaluate(child, side)
                if self._eval.fallback_count != before:
                    raise RuntimeError('SF14 failed evaluating a nonterminal FoW castling child')
                self.castling_child_queries += 1
                result[uci] = Fraction(str(score))
            else:
                result[uci] = self._fallback(child, side)
        return result

    def identity(self):
        return dict(name=self.name, binary_sha256=self.binary_sha256,
                    network_sha256=self.network_sha256,
                    normalization='tanh(cp/600)', depth=1, threads=1, uci_client='lean-faithful',
                    parent_multipv=True, fallback=self.fallback,
                    fallback_count=self.fallback_count, batch_count=self.batch_count,
                    castling_child_queries=self.castling_child_queries,
                    castling_adaptation='SF14 depth-one at surviving child; extra query beyond parent MultiPV',
                    upstream_failure_count=self._eval.fallback_count,
                    eval_seconds=self.eval_seconds,
                    peer_eval_seconds=sum(e[0].eval_seconds for e in self._peers),
                    peer_batch_count=sum(e[0].batch_count for e in self._peers),
                    peer_fallback_count=sum(e[0].fallback_count for e in self._peers))


class _PeerLease:
    """A worker releases its lease; the owning game closes the UCI process."""
    def __init__(self, owner, entry):
        self.owner, self.entry, self.released = owner, entry, False
    def __call__(self, board, side):
        return self.entry[0](board, side)
    def children(self, board, side):
        return self.entry[0].children(board, side)
    def children_for(self, board, side, nonterminal):
        return self.entry[0].children_for(board, side, nonterminal)
    def identity(self):
        return self.entry[0].identity()
    def close(self):
        with self.owner._peer_lock:
            if not self.released:
                self.entry[1] = False
                self.released = True
