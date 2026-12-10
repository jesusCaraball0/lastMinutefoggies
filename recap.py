#!/usr/bin/env python3
"""Captures into the fog: would the bot still make the capture that lost v5 games?

why.py finds, in each loss, the move pair after which we stayed >= 3 pawns
behind. In 38 v5 losses our move was a capture and a piece we could not see
took the capturing piece back. This replays each of those games from our side
up to that decision (the same views and own moves the arena sent, through the
same belief the driver keeps), runs one search there with the deployed
settings, and reports how often the bot picks the same losing capture.

    python recap.py --list                    # the position set
    python recap.py                           # deployed: SF14 depth 1, 5 s
    python recap.py --depth 3                 # deeper leaves, same time
    python recap.py --seconds 10              # more time
    python recap.py --depth 2 --games 0t71hal8 13hyxr4l

Each run writes out/recap/<label>.jsonl (one row per position, resumable)
and prints the repeat rate. Differences from a real game: the search starts
from a fresh session (no tree carried from earlier moves), and the belief is
rebuilt without a time limit (no sampled recovery).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'vendor/misty/src'))
os.environ.setdefault('OBSCURO_NATIVE_TREE', '1')


def positions(directory):
    """The capture-then-recaptured swings from why.py, in game id order."""
    from why import analyse
    out = []
    for path in sorted(Path(directory).glob('*.json')):
        replay = json.loads(path.read_text())
        r = analyse(replay)
        w = r.get('swing')
        if not (w and w['drop'] >= 3 and w.get('moved_there') and w.get('our_capture')):
            continue
        decision = w['ply'] - 2            # frame where we were to move
        out.append(dict(id=r['id'], us=r['us'], frame=decision, played=w['our_move'],
                        recapture=w['move'], lost=w['captured'], drop=w['drop'],
                        attacker_seen=w['attacker_seen'], path=str(path)))
    return out


def rebuild(replay, us, frame, max_states):
    """Belief and observation tracker after frame `frame`, as the driver had them."""
    import chess
    from analysis.obscuro_state_belief import NativeStateBelief
    from starters.shared.moves import ObservationTracker
    white = us == 'white'
    frames = replay['frames']
    tracker = ObservationTracker(white)
    belief = NativeStateBelief.initial(white, max_states=max_states)
    tracker.observe(frames[0][us])
    for j in range(1, frame + 1):
        move = frames[j]['move']
        ours = ((j - 1) % 2 == 0) == white
        if ours:
            tracker.record_move(chess.Move.from_uci(move))
        tracker.observe(frames[j][us])
        belief = belief.advance(frames[j][us], own_action=move if ours else None)
    return belief, tracker


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--depth', type=int, default=1, help='SF14 leaf depth (deployed: 1)')
    ap.add_argument('--seconds', type=float, default=5.0, help='search time (deployed cap: 5)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--games', nargs='*', help='only these game ids')
    ap.add_argument('--list', action='store_true', help='print the position set and stop')
    ap.add_argument('--dir', type=Path, default=ROOT / 'losses')
    ap.add_argument('--stockfish', type=Path, default=ROOT / 'out/external/stockfish14/src/stockfish')
    a = ap.parse_args()

    todo = positions(a.dir)
    if a.games:
        todo = [p for p in todo if p['id'] in a.games]
    if a.list:
        for p in todo:
            print('%s %-5s frame %3d  played %s, %s recaptured %s (-%d, capturer %s)'
                  % (p['id'], p['us'], p['frame'], p['played'], p['recapture'], p['lost'],
                     p['drop'], 'seen' if p['attacker_seen'] else 'unseen'))
        print('%d positions' % len(todo))
        return

    # The leaf depth is read when each Stockfish process starts.
    os.environ['FOW_SF_LEAF_DEPTH'] = str(a.depth)
    from bots.obscuro_native.tournament import NATIVE_BELIEF_BYTES_PER_STATE, parse_args
    from analysis.obscuro_root_sampling import session_root_kwargs
    from analysis.obscuro_chess_eval import ChessEvaluator
    from analysis.obscuro_incremental_live import IncrementalChessSession
    from starters.shared.moves import candidates

    args = parse_args(['--stockfish', str(a.stockfish)])   # deployed defaults
    max_states = int(args.belief_memory_gb * 2**30 / NATIVE_BELIEF_BYTES_PER_STATE)
    label = 'd%d-%gs-seed%d' % (a.depth, a.seconds, a.seed)
    out = ROOT / 'out' / 'recap' / (label + '.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done[row['id']] = row
    evaluator = ChessEvaluator(args.stockfish, network=args.network)
    try:
        with out.open('a') as log:
            for p in todo:
                if p['id'] in done:
                    continue
                replay = json.loads(Path(p['path']).read_text())
                row = dict(id=p['id'], played=p['played'], recapture=p['recapture'], depth=a.depth,
                           seconds=a.seconds, seed=a.seed)
                started = time.monotonic()
                try:
                    belief, tracker = rebuild(replay, p['us'], p['frame'], max_states)
                    legal = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous,
                                       apply_king_safety=False)[1]
                    session = IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes,
                                                      seed=a.seed, min_roots=args.min_roots,
                                                      workers=args.workers, **session_root_kwargs(args))
                    try:
                        searched = time.monotonic()
                        result = session.choose(belief, sorted(m.uci() for m in legal),
                                                iterations=10**9, budget_seconds=a.seconds)
                        status = getattr(session, 'last_search_status', {}) or {}
                        row.update(move=result.move, repeat=result.move == p['played'],
                                   states=belief.size, search_seconds=time.monotonic() - searched,
                                   nodes=result.model_nodes, iterations=result.iterations,
                                   roots=status.get('sampled_roots'))
                    finally:
                        session.close_native()
                except Exception as error:   # a belief that cannot be rebuilt, etc.
                    row.update(error=repr(error))
                row['wall'] = time.monotonic() - started
                done[p['id']] = row
                print(json.dumps(row), file=log, flush=True)
                print('%s %-8s played %s -> now %s%s  (%.0f s)' % (
                    p['id'], label, p['played'], row.get('move', '-'),
                    '  SAME' if row.get('repeat') else '', row['wall']), flush=True)
    finally:
        evaluator.close()

    rows = [done[p['id']] for p in todo if p['id'] in done]
    ok = [r for r in rows if 'move' in r]
    same = sum(r['repeat'] for r in ok)
    print('\n%s: repeats the losing capture in %d of %d positions (%.0f%%), %d errors'
          % (label, same, len(ok), 100 * same / max(1, len(ok)), len(rows) - len(ok)))


if __name__ == '__main__':
    main()
