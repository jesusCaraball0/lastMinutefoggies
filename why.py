#!/usr/bin/env python3
"""Why did we lose? Offline analysis of the replays losses.py saved.

    python why.py              # every losses/*.json
    python why.py -v           # also one line per game
    python why.py ID ...       # just these games, with detail

Replays hold the true board and both players' views after every ply. Material
uses P=1, N=B=3, R=5, Q=9 from our side (true board). For each loss:

* the "swing": the first of our turns from which we stay >= 3 pawns behind
  until the end (material at our turns only, so exchanges count net), and
  the move pair that took us there: our move, their capture (its value, whether the
  capturing piece was visible to us when we made our previous move, whether
  the captured square was attacked by pieces we could see after our move, and
  whether our move had just put the piece there);
* the end: arena games end when a move leaves the mover's king capturable, so
  our last move left our king en prise. Was it already attacked before that
  move (a check we did or did not see), or did our move expose it, and was an
  attacker visible to us?

Buckets, first match wins: time forfeit / memory limit / crash (arena reason),
early king hole (< 30 plies), hung piece to a visible attacker, piece lost to
an unseen attacker, slow bleed (behind by >= 3 through small losses), then for
games we lost without being 3 pawns down: king left to a visible attacker /
king lost to an unseen attacker.
"""
import argparse
from collections import Counter, defaultdict
import glob
import json
from pathlib import Path
import sys

import chess

ROOT = Path(__file__).resolve().parent
VALUE = {'p': 1, 'n': 3, 'b': 3, 'r': 5, 'q': 9, 'k': 0}
BEHIND = 3
EARLY = 30


def material(board, white):
    us = them = 0
    for c in board:
        if c in '-?':
            continue
        v = VALUE[c.lower()]
        if c.isupper() == white:
            us += v
        else:
            them += v
    return us - them


def visible_board(view):
    """chess.Board with only the pieces in a view ('?' and '-' empty)."""
    b = chess.Board(None)
    for sq, c in enumerate(view):
        if c not in '-?':
            b.set_piece_at(sq, chess.Piece.from_symbol(c))
    return b


def king_square(board, white):
    k = 'K' if white else 'k'
    return board.index(k) if k in board else None


def attackers(board_str, square, by_white):
    b = visible_board(board_str)
    return list(b.attackers(chess.WHITE if by_white else chess.BLACK, square))


def after_our_move(view, move):
    """Our pre-move view with our move applied (what we knew right after it)."""
    b = visible_board(view)
    m = chess.Move.from_uci(move)
    piece = b.piece_at(m.from_square)
    b.remove_piece_at(m.from_square)
    if m.promotion:
        piece = chess.Piece(m.promotion, piece.color) if piece else None
    if piece is not None:
        b.set_piece_at(m.to_square, piece)
    return b


def analyse(replay):
    us = replay.get('ourColour') or replay.get('downloadMetadata', {}).get('us')
    white = us == 'white'
    frames = replay['frames']
    n = len(frames) - 1
    reason = replay.get('reason') or ''
    clock_i = 0 if white else 1
    out = dict(id=replay['id'], us=us, plies=n, reason=reason,
               opponent=replay['black'] if white else replay['white'],
               clock_end=frames[-1]['clocks'][clock_i])
    diff = [material(f['board'], white) for f in frames]
    out['final_diff'] = diff[-1]
    out['min_diff'] = min(diff)

    # Swing, on material at our decision points only (positions where we are
    # to move), so an exchange we start and they finish counts once, net.
    # The swing is the first decision point from which we stay >= BEHIND
    # behind to the end; it was caused by our move from the previous decision
    # point and their reply.
    dec = [j for j in range(n + 1) if (j % 2 == 0) == white]
    k = None
    for i in range(len(dec) - 1, -1, -1):
        if diff[dec[i]] <= -BEHIND:
            k = i
        else:
            break
    if k is not None and k > 0 and dec[k] - dec[k - 1] == 2:
        a, b = dec[k - 1], dec[k]
        ours, theirs = frames[a + 1]['move'], frames[b]['move']
        tm = chess.Move.from_uci(theirs)
        captured = frames[b - 1]['board'][tm.to_square]
        known = after_our_move(frames[a][us], ours)
        out['swing'] = dict(
            ply=b, our_move=ours, move=theirs, drop=diff[a] - diff[b], captured=captured,
            clock=frames[a]['clocks'][clock_i],
            our_capture=frames[a]['board'][chess.Move.from_uci(ours).to_square] not in '-',
            attacker_seen=frames[a][us][tm.from_square] not in '?',
            visible_attack=bool(known.attackers(chess.BLACK if white else chess.WHITE, tm.to_square)),
            moved_there=chess.Move.from_uci(ours).to_square == tm.to_square)

    # End: our last move left our king capturable.
    if reason == 'King capturable' and n >= 2:
        last, before = frames[n], frames[n - 1]
        ksq = king_square(last['board'], white)
        if ksq is not None:
            att_now = attackers(last['board'], ksq, not white)
            ksq_before = king_square(before['board'], white)
            att_before = attackers(before['board'], ksq_before, not white) if ksq_before is not None else []
            our_move = chess.Move.from_uci(last['move'])
            known = after_our_move(before[us], last['move'])
            vis_att = list(known.attackers(chess.BLACK if white else chess.WHITE, ksq))
            end = dict(king_moved=our_move.from_square == ksq_before,
                       in_check_before=bool(att_before),
                       check_seen=any(before[us][s] not in '?' for s in att_before),
                       attacker_visible=bool(vis_att),
                       attackers=[chess.square_name(s) for s in att_now],
                       move=last['move'])
            # Was there any move that, on the visible board, kept the king safe?
            if att_before:
                end['kind'] = 'check seen, not escaped' if end['check_seen'] else 'check not seen'
            elif vis_att:
                end['kind'] = 'walked into visible attack' if end['king_moved'] else 'exposed king to visible attacker'
            else:
                end['kind'] = 'walked into unseen attack' if end['king_moved'] else 'exposed king to unseen attacker'
            out['end'] = end

    # Bucket.
    sw, end = out.get('swing'), out.get('end')
    if reason == 'Time forfeit':
        b = 'time forfeit'
    elif reason.startswith('Memory'):
        b = 'memory limit'
    elif reason != 'King capturable':
        b = 'crash / other (%s)' % reason
    elif n < EARLY:
        b = 'early king hole (<%d plies)' % EARLY
    elif sw and sw['drop'] >= 3 and sw.get('visible_attack'):
        b = 'hung piece to visible attacker'
    elif sw and sw['drop'] >= 3:
        b = 'piece lost to unseen attacker'
    elif sw:
        b = 'slow bleed (small losses)'
    elif end and (end['attacker_visible'] or end['check_seen']):
        b = 'king left to visible attacker'
    else:
        b = 'king lost to unseen attacker'
    out['bucket'] = b
    return out


def line(r):
    s = '%s %-5s %3d plies vs %-20s %-32s' % (r['id'], r['us'], r['plies'], r['opponent'][:20], r['bucket'])
    if r.get('swing'):
        w = r['swing']
        s += ' swing@%d %s then %s took %s (net -%d, %s, clk %.0f)' % (
            w['ply'], w['our_move'], w['move'], w['captured'], w['drop'],
            'seen' if w.get('attacker_seen') else 'unseen', w['clock'])
    if r.get('end'):
        s += ' | end: %s' % r['end']['kind']
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ids', nargs='*')
    ap.add_argument('-v', action='store_true', help='one line per game')
    ap.add_argument('--dir', type=Path, default=ROOT / 'losses')
    a = ap.parse_args()
    paths = [a.dir / (i + '.json') for i in a.ids] if a.ids else sorted(a.dir.glob('*.json'))
    rows = []
    for p in paths:
        replay = json.loads(p.read_text())
        rows.append(analyse(replay))
    if not rows:
        sys.exit('no replays in %s (run python losses.py first)' % a.dir)
    if a.v or a.ids:
        for r in rows:
            print(line(r))
        print()

    by = defaultdict(list)
    for r in rows:
        by[r['bucket']].append(r)
    print('%d losses\n' % len(rows))
    print('%-34s %5s  %s' % ('bucket', 'count', 'examples'))
    for b, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        print('%-34s %5d  %s' % (b, len(rs), ' '.join(r['id'] for r in rs[:3])))

    ends = Counter(r['end']['kind'] for r in rows if r.get('end'))
    print('\nhow the last move lost the king (all king-capture losses):')
    for k, c in ends.most_common():
        print('  %-34s %d' % (k, c))
    swings = [r['swing'] for r in rows if r.get('swing') and r['swing']['drop'] >= 3]
    if swings:
        seen = sum(1 for w in swings if w.get('attacker_seen'))
        moved = sum(1 for w in swings if w.get('moved_there'))
        print('\nbig swings (net loss >= 3 over one move pair, never recovered): %d' % len(swings))
        print('  capturer visible to us when we moved:   %d' % seen)
        print('  square attacked by pieces we could see: %d' % sum(1 for w in swings if w.get('visible_attack')))
        print('  our previous move put the piece there:  %d' % moved)
        print('  ... and that move was a capture:        %d' % sum(1 for w in swings if w.get('moved_there') and w.get('our_capture')))
        print('  pieces lost: %s' % dict(Counter(w['captured'].upper() for w in swings)))
        print('  median ply %d, median our clock %.0f s' % (
            sorted(w['ply'] for w in swings)[len(swings) // 2],
            sorted(w['clock'] for w in swings)[len(swings) // 2]))
    forfeits = [r for r in rows if r['bucket'] in ('time forfeit', 'memory limit')]
    if forfeits:
        print('\ntime / memory losses (our clock at the last recorded ply):')
        for r in forfeits:
            print('  %s %-14s %3d plies, %.1f s left' % (r['id'], r['bucket'], r['plies'], r['clock_end']))


if __name__ == '__main__':
    main()
