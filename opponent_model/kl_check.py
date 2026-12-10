"""Check that the model version really uses the KL gadget with belief priors.

Builds the session exactly as bots/obscuro_native/tournament.py does with
``--opponent-model MODEL`` (same parser, same defaults), plays a few moves
against a random opponent, and checks on every searched move after the
first that: the root gadget is KL (lambda 0.15), every root group has a
prior, the priors are the opponent model's belief masses (not uniform once
the belief is), and no group fell out of the belief. Exit 0 = OK.

    python -m opponent_model.kl_check out/opponent/big_v2/opponent_int8.onnx
"""
import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model', type=Path)
    ap.add_argument('--stockfish', type=Path,
                    default=ROOT / 'out/external/stockfish14/src/stockfish')
    ap.add_argument('--moves', type=int, default=8)
    ap.add_argument('--seconds', type=float, default=1.0)
    a = ap.parse_args(argv)
    os.environ.setdefault('OBSCURO_NATIVE_TREE', '1')
    import chess
    from bots.obscuro_native.tournament import parse_args
    from analysis.obscuro_root_sampling import session_root_kwargs
    from analysis.obscuro_state_belief import NativeStateBelief
    from analysis.obscuro_chess_eval import ChessEvaluator
    from analysis.obscuro_incremental_live import IncrementalChessSession
    from analysis.obscuro_chess_game import InconsistentObservation, ResourceLimit
    from opponent_model.scorer import OpponentScorer
    from referee import FowBoard, fow_moves, observation

    args = parse_args(['--opponent-model', str(a.model), '--stockfish', str(a.stockfish)])
    print('driver defaults with --opponent-model: root_sampling=%s root_gadget=%s kl_lambda=%s'
          % (args.root_sampling, args.root_gadget, args.kl_lambda))
    problems = []
    if (args.root_sampling, args.root_gadget) != ('carry-weighted', 'kl'):
        problems.append('driver does not default to carry-weighted + kl')
    NativeStateBelief.opponent_scorer = OpponentScorer.load(
        a.model, mover_white=False, floor=args.opponent_model_floor, top=args.opponent_model_top)
    evaluator = ChessEvaluator(a.stockfish)
    session = IncrementalChessSession(evaluator=evaluator, max_nodes=args.max_nodes, seed=1,
                                      min_roots=args.min_roots, workers=args.workers,
                                      **session_root_kwargs(args))
    board, belief, rng = FowBoard(), NativeStateBelief.initial(True, max_states=100000), random.Random(3)
    checked = 0
    try:
        for move_no in range(a.moves):
            result = session.choose(belief, sorted(m.uci() for m in fow_moves(board)),
                                    iterations=10**9, budget_seconds=a.seconds)
            cov = dict(session.last_search_status.get('coverage') or {})
            kl = session._tree.kl_gadget() if getattr(session, '_tree', None) is not None else None
            w = belief.weights
            spread = (max(w) / min(w)) if w is not None and len(w) > 1 else 1.0
            line = 'move %d: belief %d states (weight max/min %.3g)' % (move_no + 1, belief.size, spread)
            if kl is None:
                line += ', gadget: NOT KL'
            else:
                lam, prior = kl
                line += ', KL lambda %.2f, %d root groups, prior max/min %.3g, belief-prior groups %s, unmatched %s' % (
                    lam, len(prior), max(prior) / min(prior), cov.get('belief_prior_groups'),
                    cov.get('belief_prior_unmatched'))
            print(line, flush=True)
            if move_no > 0:  # move 1 has one known board and no carried tree
                checked += 1
                if kl is None:
                    problems.append('move %d: KL gadget off' % (move_no + 1))
                else:
                    lam, prior = kl
                    if abs(lam - 0.15) > 1e-9:
                        problems.append('move %d: lambda %s' % (move_no + 1, lam))
                    if cov.get('belief_prior_groups') != len(prior):
                        problems.append('move %d: prior not from the belief (%s groups vs %d)'
                                        % (move_no + 1, cov.get('belief_prior_groups'), len(prior)))
                    if cov.get('belief_prior_unmatched'):
                        problems.append('move %d: %s groups not in the belief'
                                        % (move_no + 1, cov['belief_prior_unmatched']))
                    if len(prior) > 1 and spread > 1.5 and max(prior) / min(prior) < 1.01:
                        problems.append('move %d: belief is weighted but the prior is uniform' % (move_no + 1))
            board.push(chess.Move.from_uci(result.move))
            if board.king(chess.BLACK) is None:
                break
            belief = belief.advance(observation(board, True), own_action=result.move)
            board.push(chess.Move.from_uci(rng.choice(sorted(m.uci() for m in fow_moves(board)))))
            if board.king(chess.WHITE) is None:
                break
            belief = belief.advance(observation(board, True))
    except (InconsistentObservation, ResourceLimit) as error:
        print('game stopped early: %r' % error)
    finally:
        session.close_native()
        evaluator.close()
    if checked == 0:
        problems.append('no move after the first was searched')
    if problems:
        print('KL CHECK FAILED:\n  ' + '\n  '.join(problems))
        return 1
    print('KL CHECK OK: %d moves used the KL gadget with opponent-model belief priors' % checked)
    return 0


if __name__ == '__main__':
    sys.exit(main())
