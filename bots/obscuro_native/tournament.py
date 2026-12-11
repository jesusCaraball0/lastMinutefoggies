"""Tournament driver for the Obscuro reproduction on the course wire protocol.

Same search as ``bots/obscuro_native/arena.py`` (incremental native tree, exact
course-state belief, SF14 depth-one leaves), with the safeguards a rated arena
game needs and the research runner deliberately leaves out:

* Every failure falls back to a legal move instead of exiting. A crash, an
  illegal move or stray stdout loses the game (and fails server validation).
* The protocol is written to a private duplicate of fd 1; fd 1 itself points at
  stderr, so stray prints from Python, Rust or child processes cannot forfeit.
* Memory caps (belief states, tree nodes) are sized to the 4 GiB sandbox,
  rayon is capped, and the per-move budget learns its own overrun.
* Below a clock floor the bot plays the fallback move at once and queues the
  belief updates, replaying them when the clock has recovered.

Telemetry goes to /tmp (RAM-backed, counted in the memory limit) as one JSON
line per event; it is small (about 2 KB per move).
"""
import os
import sys

# Before anything else: keep fd 1 for the protocol only.
_PROTOCOL = os.fdopen(os.dup(1), 'w', buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

# Must be set before fow_rust spins up its global rayon pool.
os.environ.setdefault('RAYON_NUM_THREADS', '2')
os.environ.setdefault('OBSCURO_BELIEF_SAMPLE', '1')
# Bound the native SF14 evaluators' per-position caches (unbounded by default,
# they grow by tens of MB per move over a long game).
os.environ.setdefault('OBSCURO_SF_CACHE_ENTRIES', '20000')
# Expansions queued per solver pass (Rust default 64 leaves the expanders idle).
os.environ.setdefault('OBSCURO_MAX_INFLIGHT', '256')

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import random
import resource
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_MISTY = ROOT / 'vendor/misty/src'
if _MISTY.is_dir():
    sys.path.insert(0, str(_MISTY))

import chess

from starters.shared.moves import OBSERVATION_CHARACTERS, ObservationTracker, candidates
from analysis.obscuro_root_sampling import add_root_arguments, session_root_kwargs

NATIVE_BELIEF_BYTES_PER_STATE = 1150
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}


def send(line):
    _PROTOCOL.write(line + '\n')
    _PROTOCOL.flush()


def warn(message):
    print('[obscuro] ' + message, file=sys.stderr, flush=True)


class SkipSearch(Exception):
    """Play the fallback move this turn without counting a search failure."""


def current_rss_bytes():
    """Resident memory of this process now (Linux /proc; elsewhere ps)."""
    try:
        with open('/proc/self/statm') as f:
            return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
    except OSError:
        import subprocess
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True)
        return int(out.stdout.strip() or 0) * 1024


def summary_line(ply, clock, how, wall, info, queued):
    """One compact stderr line per move, readable in the arena's private log."""
    status = info.get('search_status') or {}
    workers = status.get('worker_status') or {}
    result = info.get('result') or {}
    def f(value, digits=2):
        return '-' if value is None else (('%.' + str(digits) + 'f') % value)
    print('[obscuro] ply=%d clock=%s how=%s wall=%s budget=%s belief_s=%s states=%s nodes=%s '
          'exp=%s passes=%s maxd=%s meand=%s roots=%s rss_mb=%s queued=%d%s' % (
              ply, f(clock, 1), how, f(wall), f(info.get('budget')), f(info.get('belief_seconds')),
              info.get('states', '-'), result.get('model_nodes', '-'), workers.get('evaluations', '-'),
              result.get('iterations', '-'), status.get('max_frontier_depth', '-'),
              f(status.get('mean_leaf_frontier_depth'), 1), status.get('sampled_roots', '-'),
              f(info.get('rss_mb'), 0), queued,
              model_summary(info) + ((' error=' + info['error'][:160]) if info.get('error') else '')),
          file=sys.stderr, flush=True)


def model_summary(info):
    """Opponent-model fields of the per-move line: the last model step's
    seconds on our clock and queries (prefetch-cached / given uniform odds),
    the scorer's seconds per batch on this machine, the prefetch join wait."""
    parts = []
    step, prefetch = info.get('opponent_model'), info.get('prefetch')
    if step:
        parts.append('model=%.2fs/%d(c%d,u%d)' % (step.get('seconds', 0), step.get('queries', 0),
                                                 step.get('cached', 0), step.get('uniform', 0)))
    if info.get('model_batch_seconds') is not None:
        parts.append('batch_s=%.3f' % info['model_batch_seconds'])
    if prefetch and prefetch.get('own_states') is not None:
        parts.append('own_pre=%d' % prefetch['own_states'])
    if prefetch and prefetch.get('join_seconds') is not None:
        parts.append('join=%.2f' % prefetch['join_seconds'])
    return (' ' + ' '.join(parts)) if parts else ''


def trim_evaluator_caches(evaluator, limit):
    for ev in [evaluator] + [entry[0] for entry in getattr(evaluator, '_peers', ())]:
        cache = getattr(ev, '_children', None)
        if cache is not None and len(cache) > limit:
            cache.clear()


def fallback_move(tracker, side, rng):
    """Observation-only move: take a visible king, else the best visible capture
    among moves that leave our king visibly safe, else a random such move."""
    board, moves = candidates(tracker.current, side, tracker.rights, tracker.previous)
    if not moves:
        return None
    def score(move):
        victim = board.piece_at(move.to_square)
        mover = board.piece_at(move.from_square)
        gain = 10 * PIECE_VALUE[victim.piece_type] - PIECE_VALUE[mover.piece_type] if victim else 0
        return gain + (8 if move.promotion == chess.QUEEN else 0) + rng.random()
    return max(moves, key=score)


def prefetch_limit(belief, configured):
    """Largest belief to prefetch for: `configured` if set; else unlimited
    when the engine computes the queries in place, 150k states when it has to
    copy the belief (memory)."""
    if configured:
        return configured
    native = getattr(belief, '_native', None)
    return float('inf') if hasattr(native, 'opponent_queries_after') else 150000


def advance_all(holder, queued):
    """Apply queued (view, own_action) steps to holder[0] in order, popping each
    one applied; on an error holder[0] is the belief after the last applied step."""
    while queued:
        view, own_action = queued[0]
        holder[0] = holder[0].advance(view, own_action=own_action)
        queued.pop(0)


RESCUE_MIN_SECONDS = 2.0


def move_ceiling(remaining, emergency):
    """Seconds this move may take in all (belief, rescue, search): it always
    leaves half the emergency reserve on the clock. v5 lost 8 games on time
    at 8-10 s left, when a 3 s belief floor plus a resample could overrun."""
    return max(0.0, remaining - emergency / 2)


def belief_allowance(remaining, emergency, belief_max):
    """Time for one move's exact belief steps: at most a quarter of the clock
    above the reserve (at least 1 s), and never more than a third of the ceiling."""
    return min(belief_max, max(1.0, (remaining - emergency) / 4), move_ceiling(remaining, emergency) / 3)


def rescue_allowance(remaining, elapsed, emergency, rescue_max):
    """Time for an anchor resample after the exact replay overran: a third of
    what is left above the reserve; below RESCUE_MIN_SECONDS, skip it (None)."""
    allowance = min(rescue_max, (remaining - elapsed - emergency) / 3)
    return allowance if allowance >= RESCUE_MIN_SECONDS else None


def move_criticality(board, legal, side, ply, belief_size):
    """(factor, reasons): how much of the planned share this move deserves,
    from what is known before searching. Captures by a queen or rook (where
    v5 lost most material into the fog) and a king attacked by a visible piece
    get more; the opening gets less. Clamped to [0.5, 2]."""
    factor, reasons = 1.0, []
    captures = [m for m in legal if board.is_capture(m)]
    if any(board.piece_type_at(m.from_square) in (chess.QUEEN, chess.ROOK) for m in captures):
        factor *= 1.5
        reasons.append('heavy-capture')
    elif captures:
        factor *= 1.2
        reasons.append('capture')
    king = board.king(side)
    if king is not None and board.is_attacked_by(not side, king):
        factor *= 1.5
        reasons.append('king-attacked')
    if belief_size > 20000:
        factor *= 1.2
        reasons.append('big-belief')
    if ply < 8:
        factor *= 0.6
        reasons.append('opening')
    return min(2.0, max(0.5, factor)), reasons


def planned_share(remaining, increment, ply, reserve, factor):
    """Time plan: spread the clock above ``reserve`` over the moves likely
    left (at least 10; ~38 of ours in a typical game) plus most of the
    increment, scaled by the move's criticality."""
    left = max(10, 38 - ply // 2)
    return max(0.5, ((remaining - reserve) / left + 0.8 * increment) * factor)


def search_budget(remaining, elapsed, share, search_max, belief_seconds, overrun, emergency):
    """Search seconds: the usual share less the belief time and the learned
    overrun (at least 0.3 s), then cut so the move ends inside the ceiling."""
    usual = max(0.3, min(search_max, share) - belief_seconds - overrun)
    return min(usual, move_ceiling(remaining, emergency) - elapsed - overrun)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stockfish', type=Path, default=ROOT / 'bin/stockfish')
    p.add_argument('--network', type=Path, default=None,
                   help='SF14 network; default: next to the binary')
    p.add_argument('--seed', type=int, default=None, help='default: OS entropy')
    p.add_argument('--search-seconds', type=float, default=5.5,
                   help='fixed plan: cap per move (5.0, then 7.0 on 2026-12-10; 5.5 since 2026-12-11: arena moves run slower than local ones and long games ended with 16-26 s at 5.0)')
    p.add_argument('--time-plan', choices=('fixed', 'adaptive'), default='fixed',
                   help='fixed: clock/20 capped at --search-seconds; adaptive: spread the clock above '
                        '--time-reserve over the moves left, more on critical moves, capped at --search-cap')
    p.add_argument('--search-cap', type=float, default=12.0)
    p.add_argument('--time-reserve', type=float, default=20.0)
    p.add_argument('--plan-min-clock', type=float, default=60.0,
                   help='below this clock the adaptive plan falls back to fixed')
    p.add_argument('--workers', type=int, choices=(1, 3), default=3)
    p.add_argument('--min-roots', type=int, default=256)
    # Root defaults depend on --opponent-model (resolved after parsing).
    add_root_arguments(p, sampling=None, gadget=None)
    p.add_argument('--opponent-model', type=Path, default=None,
                   help='opponent-model checkpoint (opponent_model/train.py best.pt): weight belief '
                        'states by pi(opponent move); needs torch. Default: uniform belief')
    p.add_argument('--opponent-model-top', type=int, default=256,
                   help='heaviest belief states scored by the model per opponent move; the rest '
                        'get uniform odds (default: %(default)s)')
    p.add_argument('--opponent-model-floor', type=float, default=0.02,
                   help='uniform-over-legal share mixed into pi (default: %(default)s)')
    p.add_argument('--prefetch-top', type=int, default=512,
                   help='with --opponent-model: after our move, score this many heaviest states\' '
                        'opponent queries while the opponent thinks (0: off; default: %(default)s)')
    p.add_argument('--prefetch-max-states', type=int, default=0,
                   help='skip the prefetch above this belief size (0: no limit when the engine computes '
                        'the queries in place; 150000 with an older engine, which copies the belief)')
    p.add_argument('--belief-memory-gb', type=float, default=0.5,
                   help='belief state cap at 1,150 B/state; a step peaks near 2.5 KB/state')
    p.add_argument('--max-nodes', type=int, default=1500000)
    p.add_argument('--max-carry-histories', type=int, default=5000,
                   help='retained histories carried into the next turn, largest opponent reach first '
                        '(the setup costs per history; 0: none, -1: no cap)')
    p.add_argument('--emergency-seconds', type=float, default=15.0,
                   help='below this clock, play the fallback move without searching')
    p.add_argument('--margin-seconds', type=float, default=0.35)
    p.add_argument('--max-failures', type=int, default=3)
    p.add_argument('--belief-seconds-max', type=float, default=12.0,
                   help='time allowance for one move\'s belief steps (sampled-belief recovery)')
    p.add_argument('--belief-rescue-seconds', type=float, default=60.0,
                   help='longest anchor resample after the exact belief replay overruns (capped at a third of the clock)')
    # In-process Stockfish (about 0.1 GB per engine, three engines) now counts
    # toward this process; the limits rose by the same 0.3 GB, so the total
    # footprint they allow is unchanged.
    p.add_argument('--rss-soft-gb', type=float, default=2.9,
                   help='above this, drop the carried tree and caches before searching')
    p.add_argument('--rss-hard-gb', type=float, default=3.5,
                   help='above this (after trimming), play the fallback move instead of searching')
    p.add_argument('--telemetry', type=Path, default=None,
                   help='default: /tmp/obscuro-PID.jsonl; "-" disables')
    args = p.parse_args(argv)
    # The model version: tree reuse + 256 roots, half the top-up drawn by
    # model weight, and the KL gadget whose prior is every root group's model
    # mass. Without a model: the deployed paper defaults.
    if args.root_sampling is None:
        args.root_sampling = 'carry' if args.opponent_model is None else 'carry-weighted'
    if args.root_gadget is None:
        args.root_gadget = 'resolve-maxmargin' if args.opponent_model is None else 'kl'
    if args.opponent_model is not None and args.root_sampling == 'carry':
        # Plain carry samples uniformly, so the model would cost time and change nothing.
        p.error('--opponent-model needs --root-sampling carry-weighted or fresh '
                '(plain carry never reads belief weights)')
    return args


def main(argv=None):
    args = parse_args(argv)
    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), 'little')
    rng = random.Random(seed ^ 0x5eed)

    if sys.stdin.readline().strip() != 'fow':
        raise SystemExit('Expected fow wire header')
    color, base, increment = sys.stdin.readline().split()
    side = color == 'w'
    increment = float(increment)
    tracker = ObservationTracker(side)

    telemetry_path = (None if str(args.telemetry) == '-' else
                      args.telemetry or Path('/tmp') / ('obscuro-%d.jsonl' % os.getpid()))
    log = None
    if telemetry_path is not None:
        try:
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            log = telemetry_path.open('w', buffering=1)
        except OSError as error:
            warn('telemetry disabled: %s' % error)

    def record(**row):
        if log is not None:
            try:
                print(json.dumps(row, default=str), file=log)
            except Exception:
                pass

    # Search stack. Any failure here leaves a fallback-only (still legal) bot.
    belief = session = evaluator = None
    search_ok = True
    try:
        from analysis.obscuro_state_belief import NativeStateBelief
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_incremental_live import IncrementalChessSession
        from analysis.obscuro_chess_game import ResourceLimit
        max_states = int(args.belief_memory_gb * 2**30 / NATIVE_BELIEF_BYTES_PER_STATE)
        belief = NativeStateBelief.initial(side, max_states=max_states)
        if args.opponent_model is not None:
            from opponent_model.scorer import OpponentScorer
            NativeStateBelief.opponent_scorer = OpponentScorer.load(
                args.opponent_model, mover_white=not side, floor=args.opponent_model_floor,
                top=args.opponent_model_top)
        evaluator = ChessEvaluator(args.stockfish, network=args.network)
        session = IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes, seed=seed,
                                          min_roots=args.min_roots, workers=args.workers,
                                          max_carry_histories=(None if args.max_carry_histories < 0
                                                               else args.max_carry_histories),
                                          **session_root_kwargs(args))
        record(kind='identity', profile='obscuro-tournament', seed=seed, workers=args.workers,
               root_sampling=args.root_sampling, fresh=(args.fresh_weighted, args.fresh_uniform),
               root_gadget=args.root_gadget, kl_lambda=args.kl_lambda,
               max_states=max_states, max_nodes=args.max_nodes, search_seconds=args.search_seconds,
               max_carry_histories=args.max_carry_histories,
               time_plan=args.time_plan, search_cap=args.search_cap, time_reserve=args.time_reserve,
               evaluator=evaluator.identity(), python=sys.version.split()[0],
               rayon=os.environ.get('RAYON_NUM_THREADS'))
    except Exception as error:
        search_ok = False
        warn('search disabled at start: %r' % (error,))
        record(kind='disabled', phase='init', error=repr(error), trace=traceback.format_exc())

    # Opponent-model prefetch: the arena sends the view after our move only
    # once the opponent has replied, so score the opponent's coming decision
    # from our move applied to every state (a superset of the next belief)
    # while it thinks, on our otherwise idle CPUs. The next belief step takes
    # these as cache hits and scores only the misses.
    prefetch = {}

    def start_prefetch(current, move):
        scorer = type(current).opponent_scorer
        stop = threading.Event()

        def work():
            try:
                queries = current.opponent_queries_after(move, args.prefetch_top)
                prefetch['scored'] = scorer.prefetch(queries, stop)
                prefetch['queries'] = len(queries)
                # Then, if the opponent is still thinking, our move on every
                # state (the view comes with the reply): the next belief step
                # only filters by the view. After the scoring, which saves
                # more of our clock per second than this does.
                if not stop.is_set() and hasattr(current, 'prepare_own'):
                    prefetch['own_states'] = current.prepare_own(move)
            except Exception as error:   # the move's own step scores everything
                prefetch['error'] = repr(error)
        thread = threading.Thread(target=work, name='model-prefetch', daemon=True)
        prefetch.clear()
        prefetch.update(thread=thread, stop=stop, started=time.monotonic())
        thread.start()

    def finish_prefetch():
        """Stop the prefetch (it finishes at most one batch) and return its stats."""
        thread = prefetch.pop('thread', None)
        if thread is None:
            scorer = getattr(type(belief), 'opponent_scorer', None)
            if scorer is not None:
                scorer.cache = {}   # last move's scores: no use now, and they would pile up
            return None
        prefetch.pop('stop').set()
        waited = time.monotonic()
        thread.join()
        started = prefetch.pop('started')
        return dict(prefetch, seconds=time.monotonic() - started, join_seconds=time.monotonic() - waited)

    send('ready')

    queued = []          # (view, own_action) belief steps not yet applied
    initial = True
    ply = 0              # plies applied to the observation stream so far
    last_move = None
    failures = 0
    overrun = 0.25       # learned choose() wall time beyond its budget
    try:
        for raw in sys.stdin:
            line = raw.strip()
            if len(line) == 64 and set(line) <= OBSERVATION_CHARACTERS:
                tracker.observe(line)
                if initial:
                    initial = False
                    if search_ok and line != belief.current_observation:
                        search_ok = False
                        warn('first observation differs from the initial belief; search disabled')
                else:
                    own = (ply % 2 == 0) == side
                    queued.append((line, last_move if own else None))
                    ply += 1
                continue
            try:
                remaining = float(line)
            except ValueError:
                warn('ignored line %r' % line[:80])
                continue
            started = time.monotonic()
            if tracker.current is None:
                warn('clock prompt before any observation')
                continue
            view_board, legal = candidates(tracker.current, side, tracker.rights, tracker.previous,
                                           apply_king_safety=False)
            legal_uci = {m.uci() for m in legal}
            chosen, how, info = None, 'fallback', {}
            prefetched = finish_prefetch()

            if search_ok and remaining > args.emergency_seconds:
                try:
                    trim_evaluator_caches(evaluator, 20000)
                    rss = current_rss_bytes()
                    if rss > args.rss_soft_gb * 2**30:
                        session.reset_blueprint()
                        session.close_native()
                        gc.collect()
                        info.update(memory_trim_from_mb=rss / 2**20)
                        rss = current_rss_bytes()
                    info.update(rss_mb=rss / 2**20)
                    if rss > args.rss_hard_gb * 2**30:
                        raise SkipSearch('resident memory %.0f MiB over the hard limit' % (rss / 2**20))
                    belief_started = time.monotonic()
                    # A sampled belief's recovery can explode; cap it so it costs
                    # at most the search for the game, not the game on time.
                    first = belief_allowance(remaining, args.emergency_seconds, args.belief_seconds_max)
                    type(belief).deadline = belief_started + first
                    holder = [belief]
                    try:
                        try:
                            advance_all(holder, queued)
                        finally:
                            belief = holder[0]
                    except ResourceLimit as limit:
                        if getattr(belief, 'anchor', None) is None:
                            raise
                        info.update(belief_recovery=repr(limit))
                        # Re-derive a sample from the anchor. Near-cap samples
                        # keep the true lineage far more often than small ones
                        # (one stall: exact replay 262 s, this 7-20 s).
                        allowance = rescue_allowance(remaining, time.monotonic() - started,
                                                     args.emergency_seconds, args.belief_rescue_seconds)
                        info.update(belief_rescue_allowance=allowance)
                        if allowance is None:
                            # No time to resample: keep the unapplied steps
                            # (holder[0] is the belief after the last applied
                            # one) and retry when the clock allows.
                            raise SkipSearch('no clock for a belief resample')
                        type(belief).deadline = time.monotonic() + allowance
                        belief = belief.resample(queued, seed=ply, keep=belief.max_states, attempts=1000)
                        queued.clear()
                        info.update(belief_recovery_seconds=time.monotonic() - belief_started)
                    belief_seconds = time.monotonic() - belief_started
                    available = remaining - (time.monotonic() - started) - args.margin_seconds
                    share, search_max = available / 20 + 0.8 * increment, args.search_seconds
                    if args.time_plan == 'adaptive' and remaining > args.plan_min_clock:
                        factor, reasons = move_criticality(view_board, legal, side, ply, belief.size)
                        share = planned_share(available, increment, ply, args.time_reserve, factor)
                        search_max = args.search_cap
                        info.update(time_plan=dict(factor=factor, reasons=reasons, share=share))
                    # The belief step is charged to this move's time as well.
                    budget = search_budget(remaining, time.monotonic() - started, share,
                                           search_max, belief_seconds, overrun,
                                           args.emergency_seconds)
                    info.update(belief_seconds=belief_seconds, states=belief.size, budget=budget,
                                opponent_model=type(belief).last_model_step, prefetch=prefetched,
                                model_batch_seconds=getattr(type(belief).opponent_scorer, 'batch_seconds', None))
                    if available > args.emergency_seconds / 2 and budget > 0.05:
                        search_started = time.monotonic()
                        result = session.choose(belief, sorted(legal_uci), iterations=10000000,
                                                budget_seconds=budget)
                        wall = time.monotonic() - search_started
                        # Track overrun quickly upwards, slowly downwards.
                        excess = max(0.0, wall - budget)
                        overrun = max(excess, 0.8 * overrun + 0.2 * excess)
                        info.update(choose_seconds=wall, overrun=overrun,
                                    search_status=getattr(session, 'last_search_status', {}),
                                    result=asdict(result))
                        if result.move in legal_uci:
                            chosen, how = chess.Move.from_uci(result.move), 'search'
                            failures = 0
                        else:
                            raise ValueError('search proposed a non-executable move %r' % result.move)
                    else:
                        how = 'fallback-clock'
                except SkipSearch as error:
                    # Keep the queued belief steps; search resumes once memory allows.
                    how = 'fallback-memory'
                    warn(str(error))
                    info.update(error=str(error))
                except Exception as error:
                    failures += 1
                    warn('search failed (%d): %r' % (failures, error))
                    info.update(error=repr(error), trace=traceback.format_exc())
                    if queued:
                        # The belief could not take a step: it is lost for this game.
                        search_ok = False
                    else:
                        try:
                            session.reset_blueprint()
                            session.close_native()
                        except Exception as reset_error:
                            info.update(reset_error=repr(reset_error))
                    if failures >= args.max_failures:
                        search_ok = False
                    if not search_ok:
                        warn('search disabled for the rest of the game')
            elif search_ok:
                how = 'fallback-emergency'
                if session is not None:
                    # The tree no longer matches the skipped turns.
                    try:
                        session.reset_blueprint()
                    except Exception:
                        pass

            if chosen is None:
                chosen = fallback_move(tracker, side, rng)
                if chosen is None:
                    warn('no legal move available')
                    chosen = next(iter(legal), None)
                if chosen is None:
                    break
            tracker.record_move(chosen)
            last_move = chosen.uci()
            record(kind='commit', ply=ply, clock=remaining, move=last_move, how=how,
                   wall=time.monotonic() - started, queued=len(queued), search_ok=search_ok,
                   peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == 'darwin' else 2**10),
                   **info)
            send('move ' + last_move)
            if search_ok and not queued and args.opponent_model is not None and args.prefetch_top > 0 \
                    and belief.size <= prefetch_limit(belief, args.prefetch_max_states):
                start_prefetch(belief, last_move)
            summary_line(ply, remaining, how, time.monotonic() - started, info, len(queued))
    finally:
        for close in (getattr(session, 'close_native', None), getattr(evaluator, 'close', None)):
            try:
                if close is not None:
                    close()
            except Exception:
                pass


if __name__ == '__main__':
    main()
