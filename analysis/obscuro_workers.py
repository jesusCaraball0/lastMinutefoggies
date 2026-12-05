"""Concurrent growing search: one caller-owned solver and two leaf expanders.

All shared tree/native operations use Akshat's FIFO lock. Each expander owns its
Stockfish process; complete evaluation happens outside the shared lock, followed
by one validated publication. This is scheduling plumbing, not a solver change.
"""
from __future__ import annotations

import math
import queue
import random
import threading
import time

from fow_chess.cfr.gt_cfr import _FifoLock
from analysis.obscuro_chess_game import ResourceLimit
from analysis.obscuro_growing import ChessExpander


class GrowingWorkerError(RuntimeError):
    """An expander failed; its state cannot be silently treated as a solve."""


class GrowingWorkers:
    def __init__(self, native, evaluator_factory, perspective, *, deadline,
                 budget_seconds=None, refine_fraction=.1, max_iterations=100000,
                 seed=None, solver_owned=False):
        started = time.monotonic()
        if (not callable(evaluator_factory) or type(perspective) is not bool
                or not isinstance(deadline, (int, float)) or not math.isfinite(deadline)
                or not 0 <= refine_fraction < 1 or type(max_iterations) is not int
                or max_iterations < 1):
            raise ValueError('Workers require evaluator factory, color, deadline and valid bounds')
        remaining = max(0.0, deadline-started)
        budget = remaining if budget_seconds is None else float(budget_seconds)
        if not math.isfinite(budget) or budget < 0:
            raise ValueError('Finite nonnegative budget required')
        self.native, self.evaluator_factory, self.perspective = native, evaluator_factory, perspective
        self.deadline, self.expand_until = float(deadline), float(deadline)-budget*refine_fraction
        self.max_iterations = max_iterations
        self.lock = _FifoLock()
        self._stop, self._wake = threading.Event(), threading.Event()
        self._inflight, self._threads = set(), []
        self._started = False
        self._reported_errors = False
        self._seed = native.seed if seed is None else seed
        # solver_owned: the caller's solver thread is the only thread that
        # touches the tree. It selects histories and publishes finished
        # expansions in notify_solver(); expanders only build and evaluate
        # children from immutable records, so they never wait on the tree lock.
        self.solver_owned = bool(solver_owned)
        self._tasks, self._results = queue.Queue(), queue.Queue()
        self._select_rng = random.Random(self._seed+7919)
        self._select_player = 0
        self._outstanding_target = 4
        self._status = dict(worker_count=2, publications=0, attempts=0, duplicates=0,
            select_none=0, evaluations=0, inflight=0, errors=[], node_limit=False,
            evaluator_identities=[None, None],
            last_publication=None, late_publications=0, deadline_overrun_seconds=0.0,
            expand_until=self.expand_until, deadline=self.deadline,
            refine_fraction=float(refine_fraction), stopped=False)

    @property
    def status(self):
        """Copy status; inspect after join or while holding .lock for coherence."""
        result = dict(self._status)
        result['errors'] = list(result['errors'])
        result['evaluator_identities'] = list(result['evaluator_identities'])
        return result

    def __enter__(self):
        if self._started:
            raise RuntimeError('GrowingWorkers can be started only once')
        self._started = True
        target = self._expand_owned if self.solver_owned else self._expand
        self._threads = [threading.Thread(target=target, args=(i,),
                          name='obscuro-expander-%s' % i, daemon=False) for i in range(2)]
        for thread in self._threads:
            thread.start()
        return self

    def notify_solver(self):
        if self.solver_owned:
            self.service()
        else:
            self._wake.set()

    # --- solver-owned mode -------------------------------------------------
    def _publish_result(self, history, expansion):
        self._inflight.discard(history)
        self._status['inflight'] = len(self._inflight)
        if isinstance(expansion, BaseException):
            if isinstance(expansion, ResourceLimit):
                self._status['node_limit'] = True
            else:
                self._status['errors'].append('%s: %s' % (type(expansion).__name__, expansion))
            self._stop.set()
            return
        self._status['evaluations'] += 1
        if self.native.nodes[history].role != 'leaf':
            self._status['duplicates'] += 1
            return
        try:
            self.native.publish_expansion(history, expansion)
        except ResourceLimit:
            self._status['node_limit'] = True
            self._stop.set()
            return
        now = time.monotonic()
        self._status['publications'] += 1
        self._status['last_publication'] = now
        if now > self.deadline:
            self._status['late_publications'] += 1
            self._status['deadline_overrun_seconds'] = max(
                self._status['deadline_overrun_seconds'], now-self.deadline)

    def service(self):
        """Caller (solver) thread: publish finished work, then queue selections."""
        while True:
            try:
                history, expansion = self._results.get_nowait()
            except queue.Empty:
                break
            self._publish_result(history, expansion)
        if self._stop.is_set() or time.monotonic() >= self.expand_until:
            return
        while (len(self._inflight) < self._outstanding_target
               and self._status['attempts'] < self.max_iterations):
            self._status['attempts'] += 1
            history = self.native.select_history(self._select_player, self._select_rng)
            self._select_player = 1-self._select_player
            if history is None:
                self._status['select_none'] += 1
                break
            if history in self._inflight:
                self._status['duplicates'] += 1
                break
            self._inflight.add(history)
            self._status['inflight'] = len(self._inflight)
            self._tasks.put((history, self.native.records[history]))

    def _expand_owned(self, index):
        evaluator = None
        try:
            if time.monotonic() >= self.expand_until:
                return
            evaluator = self.evaluator_factory()
            strict = getattr(self.native, 'strict', True)
            while not self._stop.is_set():
                try:
                    history, record = self._tasks.get(timeout=.005)
                except queue.Empty:
                    continue
                try:
                    result = ChessExpander({history: record}, evaluator, self.perspective,
                                           strict=strict)(history)
                except Exception as error:  # reported by the solver thread
                    result = error
                self._results.put((history, result))
        except Exception as error:
            with self.lock:
                self._status['errors'].append('%s: %s' % (type(error).__name__, error))
            self._stop.set()
        finally:
            self._close_evaluator(evaluator, index)

    def _close_evaluator(self, evaluator, index):
        if evaluator is None:
            return
        identity = getattr(evaluator, 'identity', None)
        if callable(identity):
            try:
                captured = identity()
                with self.lock:
                    self._status['evaluator_identities'][index] = captured
            except Exception as error:
                with self.lock:
                    self._status['errors'].append('evaluator identity: '+str(error))
        close = getattr(evaluator, 'close', None)
        if callable(close):
            try:
                close()
            except Exception as error:
                with self.lock:
                    self._status['errors'].append('evaluator close: '+str(error))

    def _expand(self, index):
        evaluator = None
        rng = random.Random(self._seed+1009*(index+1))
        player = index
        try:
            if time.monotonic() >= self.expand_until:
                return
            evaluator = self.evaluator_factory()
            while not self._stop.is_set():
                if time.monotonic() >= self.expand_until:
                    break
                with self.lock:
                    if (self._stop.is_set() or time.monotonic() >= self.expand_until
                            or self._status['attempts'] >= self.max_iterations):
                        break
                    self._status['attempts'] += 1
                    history = self.native.select_history(player, rng)
                    player = 1-player
                    if history is None:
                        self._status['select_none'] += 1
                        record = None
                    elif history in self._inflight:
                        self._status['duplicates'] += 1
                        record = None
                    else:
                        record = self.native.records[history]
                        self._inflight.add(history)
                        self._status['inflight'] = len(self._inflight)
                if record is None:
                    # Wake promptly after a solver pass rather than burning a
                    # core while selected paths are still New/terminal/inflight.
                    self._wake.wait(.001)
                    self._wake.clear()
                    continue
                try:
                    # Only the immutable selected record crosses outside lock.
                    # Worker-local evaluator/process cannot be used by its peer.
                    expansion = ChessExpander({history: record}, evaluator, self.perspective,
                                              strict=getattr(self.native, 'strict', True))(history)
                    with self.lock:
                        self._status['evaluations'] += 1
                        if self.native.nodes[history].role != 'leaf':
                            self._status['duplicates'] += 1
                        else:
                            self.native.publish_expansion(history, expansion)
                            now = time.monotonic()
                            self._status['publications'] += 1
                            self._status['last_publication'] = now
                            if now > self.deadline:
                                self._status['late_publications'] += 1
                                self._status['deadline_overrun_seconds'] = max(
                                    self._status['deadline_overrun_seconds'], now-self.deadline)
                except ResourceLimit:
                    with self.lock:
                        self._status['node_limit'] = True
                    self._stop.set()
                finally:
                    with self.lock:
                        self._inflight.discard(history)
                        self._status['inflight'] = len(self._inflight)
        except Exception as error:
            with self.lock:
                self._status['errors'].append('%s: %s' % (type(error).__name__, error))
            self._stop.set()
        finally:
            if evaluator is not None:
                identity = getattr(evaluator, 'identity', None)
                if callable(identity):
                    try:
                        captured = identity()
                        with self.lock:
                            self._status['evaluator_identities'][index] = captured
                    except Exception as error:
                        with self.lock:
                            self._status['errors'].append('evaluator identity: '+str(error))
                close = getattr(evaluator, 'close', None)
                if callable(close):
                    try:
                        close()
                    except Exception as error:
                        with self.lock:
                            self._status['errors'].append('evaluator close: '+str(error))

    def stop_and_join(self):
        """Stop new selections and finish every already evaluated publication.

        Call WITHOUT holding .lock. An in-flight Stockfish query is allowed to
        complete; late publication is explicitly measured, never hidden by
        clamping timestamps. Caller should then run a final fixed-tree pass.
        """
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join()
        if self.solver_owned:
            # Publish every finished evaluation; drop selections never started.
            while True:
                try:
                    history, expansion = self._results.get_nowait()
                except queue.Empty:
                    break
                self._publish_result(history, expansion)
            while True:
                try:
                    history, _ = self._tasks.get_nowait()
                except queue.Empty:
                    break
                self._inflight.discard(history)
            self._status['inflight'] = len(self._inflight)
        self._status['stopped'] = True
        status = self.status
        if status['errors'] and not self._reported_errors:
            self._reported_errors = True
            raise GrowingWorkerError('; '.join(status['errors']))
        return status

    stopandjoin = stop_and_join

    def __exit__(self, *exc):
        try:
            self.stop_and_join()
        except GrowingWorkerError:
            if not exc or exc[0] is None:
                raise
        return False
