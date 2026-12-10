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
    python recap.py --model out/opponent/big_v1/opponent_int8.onnx   # model version
    python recap.py --check                   # why: belief and Stockfish checks

--check needs no search: for each position it reports whether the true board
is in the belief (beliefs up to 3,000 boards), the share of belief boards
(model-weighted with --model) where the actual recapture is possible after
our move, and Stockfish depth 14 on the true board (full information): the
played move's loss against its best move. --why ID prints the searched tree's
own values for the played move and the best alternatives, on the true board
and averaged over the belief.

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


_SCORER = {}


def use_model(model, us, args):
    """Weight belief states by the opponent model, as the driver does for our colour."""
    if model is None:
        return
    from analysis.obscuro_state_belief import NativeStateBelief
    from opponent_model.scorer import OpponentScorer
    if us not in _SCORER:
        _SCORER[us] = OpponentScorer.load(model, mover_white=us != 'white', floor=args.opponent_model_floor,
                                         top=args.opponent_model_top)
    NativeStateBelief.opponent_scorer = _SCORER[us]


def model_label(model):
    return Path(model).parent.name if Path(model).name.startswith(('opponent', 'best')) else Path(model).stem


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
    ap.add_argument('--model', type=Path, help='opponent model (ONNX or best.pt): the model version')
    ap.add_argument('--check', action='store_true', help='belief and Stockfish checks, no search')
    ap.add_argument('--why', metavar='ID', help='search one position and print the tree values')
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

    argv = ['--stockfish', str(a.stockfish)]                # deployed defaults
    if a.model:
        argv += ['--opponent-model', str(a.model)]          # model version defaults
    args = parse_args(argv)
    max_states = int(args.belief_memory_gb * 2**30 / NATIVE_BELIEF_BYTES_PER_STATE)
    if a.check:
        return check(todo, max_states, a)
    if a.why:
        return why(todo, max_states, args, a)
    label = 'd%d-%gs-seed%d' % (a.depth, a.seconds, a.seed) + ('-' + model_label(a.model) if a.model else '')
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
                    use_model(a.model, p['us'], args)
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


def true_placement(frame):
    import chess
    b = chess.Board(None)
    for sq, c in enumerate(frame['board']):
        if c not in '-?':
            b.set_piece_at(sq, chess.Piece.from_symbol(c))
    return b


def check(todo, max_states, a):
    """Belief and full-information checks for each position (no search)."""
    import random
    import chess
    import chess.engine
    from bots.obscuro_native.tournament import parse_args
    args = parse_args(['--stockfish', str(a.stockfish)] + (['--opponent-model', str(a.model)] if a.model else []))
    engine = chess.engine.SimpleEngine.popen_uci(str(a.stockfish))
    print('%-9s %7s %6s %9s %8s %9s  %s' % ('id', 'boards', 'true', 'recapt%', 'sf best', 'played', 'loss cp'))
    try:
        for p in todo:
            replay = json.loads(Path(p['path']).read_text())
            use_model(a.model, p['us'], args)
            belief, _ = rebuild(replay, p['us'], p['frame'], max_states)
            n = belief.size
            idx = list(range(n)) if n <= 3000 else random.Random(0).sample(range(n), 3000)
            weights = belief.weights if a.model else None
            played, recap = chess.Move.from_uci(p['played']), chess.Move.from_uci(p['recapture'])
            true = true_placement(replay['frames'][p['frame']])
            hit = total = 0.0
            found = False
            for i in idx:
                board = chess.Board(belief.record(i).fen)
                found = found or (n <= 3000 and board.board_fen() == true.board_fen())
                board.push(played)
                piece = board.piece_at(recap.from_square)
                w = 1.0 if weights is None else float(weights[i])
                total += w
                if piece and piece.color == board.turn and recap.to_square in board.attacks(recap.from_square):
                    hit += w
            true.turn = p['us'] == 'white'
            sf = '-'
            if true.is_valid() and played in true.legal_moves:
                best = engine.analyse(true, chess.engine.Limit(depth=14))
                mine = engine.analyse(true, chess.engine.Limit(depth=14), root_moves=[played])
                bs = best['score'].pov(true.turn).score(mate_score=10000)
                ms = mine['score'].pov(true.turn).score(mate_score=10000)
                sf = '%-5s %+5d  %-5s %+5d  %5d' % (best['pv'][0].uci(), bs, p['played'], ms, bs - ms)
            print('%s %7d %6s %8.1f%%  %s' % (p['id'], n, ('yes' if found else 'NO') if n <= 3000 else '?',
                                               100 * hit / max(total, 1e-12), sf), flush=True)
    finally:
        engine.quit()


def why(todo, max_states, args, a):
    """Search one position and print the tree's values for the main candidate moves."""
    import chess
    from fractions import Fraction
    from analysis.obscuro_root_sampling import session_root_kwargs
    from analysis.obscuro_chess_eval import ChessEvaluator
    from analysis.obscuro_incremental_live import IncrementalChessSession
    from starters.shared.moves import candidates
    p = [q for q in todo if q['id'] == a.why][0]
    replay = json.loads(Path(p['path']).read_text())
    use_model(a.model, p['us'], args)
    belief, tracker = rebuild(replay, p['us'], p['frame'], max_states)
    legal = candidates(tracker.current, tracker.side, tracker.rights, tracker.previous, apply_king_safety=False)[1]
    evaluator = ChessEvaluator(args.stockfish, network=args.network)
    session = IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes, seed=a.seed,
                                      min_roots=args.min_roots, workers=args.workers, **session_root_kwargs(args))
    try:
        result = session.choose(belief, sorted(m.uci() for m in legal), iterations=10**9, budget_seconds=a.seconds)
        policy = {k: float(Fraction(v)) for k, v in result.trace['policy'].items()}
        top = sorted(policy, key=policy.get, reverse=True)[:4]
        print('%s: %d belief boards; searched %s (%s), %d iterations, %d nodes' % (
            p['id'], belief.size, result.move, result.mode, result.iterations, result.model_nodes))
        print('policy: ' + ', '.join('%s %.3f' % (m, policy[m]) for m in top))
        true = true_placement(replay['frames'][p['frame']]).board_fen()
        moves = [p['played']] + [m for m in top if m != p['played']]
        rows = []
        for _alt, _alpha, states in session._tree.root_debug(session._last_engine):
            for fen, _chance, _value, acts in states:
                if fen and acts:
                    rows.append((chess.Board(fen).board_fen() == true, dict(acts)))
        print('tree value of each move (tanh(cp/600), our side):')
        print('  %-26s %s' % ('', '  '.join('%7s' % m for m in moves)))
        print('  %-26s %s' % ('mean over %d boards' % len(rows), '  '.join(
            '%7.3f' % (sum(r[1].get(m, 0) for r in rows) / len(rows)) for m in moves)))
        for is_true, acts in rows:
            if is_true:
                print('  %-26s %s' % ('true board', '  '.join('%7.3f' % acts.get(m, float('nan')) for m in moves)))
        bad = sum(1 for _, acts in rows if acts[p['played']] < max(acts.values()) - 0.3)
        print('boards where %s is worse than the best move by > 0.3: %d of %d' % (p['played'], bad, len(rows)))
    finally:
        session.close_native()
        evaluator.close()


if __name__ == '__main__':
    main()
