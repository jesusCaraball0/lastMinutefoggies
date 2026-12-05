"""Correctness checks for the Rust search tree (fow_rust.ObscuroTree).

Oracles, in order of independence from the code under test:
* the referee (referee.py) and python-chess for children, outcomes and
  observations, with infoset IDs recomputed from scratch as
  sha256(json.dumps(events));
* the pinned SF14 through the Python ChessEvaluator for leaf values;
* structural invariants of the tree after a real search;
* the Python NativeGrowingSearch, where both implement the same paper step.
"""
import hashlib
import json
import os
import random
import unittest
from collections import Counter

from analysis.obscuro_chess_game import ExactBelief, _advance_history, _GAME_OVER

SF = os.environ.get('FOW_STOCKFISH')
try:
    import fow_rust
    HAVE = hasattr(fow_rust, 'ObscuroTree') and SF is not None
except ImportError:
    HAVE = False


def _infoset_from_scratch(player, private):
    body = json.dumps([(e.kind, e.value) for e in private.events], separators=(',', ':'))
    return 'chess-info/%s/%s' % (player, hashlib.sha256(body.encode()).hexdigest())


def _random_records(perspective, count, seed):
    """Referee-built histories from random FoW playouts (nonterminal only)."""
    from referee import fow_moves, outcome
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        record = ExactBelief.initial(perspective).histories[0]
        for _ in range(rng.randint(0, 60)):
            board = record.board()
            if outcome(board, Counter(record.positions)) is not None:
                break
            out.append(record)
            moves = sorted(m.uci() for m in fow_moves(board))
            record = _advance_history(record, rng.choice(moves), perspective)
    return out[:count]


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class ExpansionAgainstReferee(unittest.TestCase):
    """Every child field from the native expander against referee play."""

    @classmethod
    def setUpClass(cls):
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_native_tree import evaluator_for
        cls.py_eval = ChessEvaluator(SF, fallback='material')
        cls.rs_eval = evaluator_for(cls.py_eval)

    @classmethod
    def tearDownClass(cls):
        cls.rs_eval.close()
        cls.py_eval.close()

    def check(self, perspective, seed, count):
        from referee import fow_moves, outcome
        checked = terminal = 0
        for record in _random_records(perspective, count, seed):
            kids = fow_rust.obscuro_expand_record(
                record.fen, list(record.positions),
                [(e.kind, e.value) for e in record.private[0].events],
                [(e.kind, e.value) for e in record.private[1].events],
                perspective, self.rs_eval)
            board = record.board()
            self.assertEqual([k[0] for k in kids], sorted(m.uci() for m in fow_moves(board)))
            nonterminal = []
            for (action, fen, placement, turn, rights, key_ep, _ow, _ob, value, actor, i0, i1) in kids:
                child = _advance_history(record, action, perspective)  # referee oracle
                over = outcome(child.board(), Counter(child.positions))
                self.assertEqual(fen, child.fen)
                self.assertEqual((placement, turn, rights, key_ep), child.positions[-1])
                self.assertEqual((i0, i1), tuple(_infoset_from_scratch(p, child.private[p]) for p in (0, 1)))
                if over is None:
                    self.assertEqual(actor, 0 if child.board().turn == perspective else 1)
                    nonterminal.append((action, child.board(), value))
                else:
                    terminal += 1
                    self.assertEqual(actor, -1)
                    self.assertTrue(all(p.events[-1].value == _GAME_OVER for p in child.private))
                    expected = 0 if over[0] == '1/2-1/2' else (1 if (over[0] == '1-0') == perspective else -1)
                    self.assertEqual(value, expected)
                checked += 1
            if nonterminal:
                values = self.py_eval.children_for(board.copy(stack=False), perspective,
                                                   [(a, b) for a, b, _ in nonterminal])
                for action, _, value in nonterminal:
                    self.assertEqual(value, float(values[action]), action)
        return checked, terminal

    def test_white_perspective(self):
        checked, _ = self.check(True, 11, 60)
        self.assertGreater(checked, 500)

    def test_black_perspective(self):
        checked, _ = self.check(False, 12, 60)
        self.assertGreater(checked, 500)

    def test_terminal_outcomes(self):
        # Long playouts reach king captures; repetition needs shuffling.
        _, terminal = self.check(True, 13, 150)
        self.assertGreater(terminal, 0)

    def test_threefold_repetition(self):
        from referee import outcome
        perspective = True
        record = ExactBelief.initial(perspective).histories[0]
        for action in ['g1f3', 'g8f6', 'f3g1', 'f6g8', 'g1f3', 'g8f6', 'f3g1']:
            record = _advance_history(record, action, perspective)
        kids = fow_rust.obscuro_expand_record(
            record.fen, list(record.positions),
            [(e.kind, e.value) for e in record.private[0].events],
            [(e.kind, e.value) for e in record.private[1].events],
            perspective, self.rs_eval)
        repeat = next(k for k in kids if k[0] == 'f6g8')
        child = _advance_history(record, 'f6g8', perspective)
        self.assertEqual(outcome(child.board(), Counter(child.positions))[1], 'Threefold repetition')
        self.assertEqual((repeat[8], repeat[9]), (0.0, -1))


if __name__ == '__main__':
    unittest.main()


def _turn_two(session_seed=54, min_roots=16, decisions=3):
    """A real later-turn search setup: several recorded game3 decisions first
    (blueprint reset when our move differs from the recorded one), so the
    next search has several gadget root groups."""
    from pathlib import Path
    import chess
    from analysis.obscuro_chess_eval import ChessEvaluator
    from analysis.obscuro_incremental_live import IncrementalChessSession
    from analysis.obscuro_state_belief import ExactStateBelief
    from starters.shared.moves import ObservationTracker, candidates
    frames = json.loads((Path(__file__).resolve().parents[1]
                         / 'experiments/obscuro_perf/data/game3.json').read_text())['frames']
    evaluator = ChessEvaluator(SF, fallback='material')
    session = IncrementalChessSession(evaluator=evaluator, max_nodes=200000, seed=session_seed,
                                      min_roots=min_roots, workers=1)
    belief = ExactStateBelief.initial(True)
    tracker = ObservationTracker(True)
    tracker.observe(frames[0]['white'])
    for ply in range(2*(decisions-1)):
        nxt = frames[ply+1]
        if ply % 2 == 0:
            legal = candidates(tracker.current, True, tracker.rights, tracker.previous,
                               apply_king_safety=False)[1]
            result = session.choose(belief, [m.uci() for m in legal], iterations=40)
            if result.move != nxt['move']:
                session.saved, session.records, session.previous_value = None, {}, None
            tracker.record_move(chess.Move.from_uci(nxt['move']))
            tracker.observe(nxt['white'])
            belief = belief.advance(nxt['white'], own_action=nxt['move'])
        else:
            tracker.observe(nxt['white'])
            belief = belief.advance(nxt['white'])
    return session, belief, evaluator


def _make_native(session, belief, expander_evaluator):
    """The same construction as IncrementalChessSession.choose (non-strict)."""
    from analysis.obscuro_chess_game import _infoset
    from analysis.obscuro_growing import ChessExpander, NativeGrowingSearch
    from analysis.obscuro_resolve import SharedContinuation
    seed = session.seed+session.turn
    partial, groups, current, records, _, _ = session._prepare(belief, random.Random(seed))
    provider = ChessExpander(records, session.evaluator, belief.perspective, strict=False)
    shared = SharedContinuation(partial.snapshot, groups)
    native = NativeGrowingSearch(shared, partial.boundary_actors, provider, seed=seed,
                                 max_nodes=session.max_nodes)
    native.strict = False
    info = _infoset(0, belief.current_private)
    if not any(n.role == 'us' and n.infosets[0] == info for n in native.nodes.values()):
        native.expand_history(current[0], initial=True)
    provider.evaluator = expander_evaluator
    return native, info


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class LockstepAgainstPythonSearch(unittest.TestCase):
    """Same paper steps in both implementations, driven in lockstep.

    The Python search is a cross-check, not ground truth: a mismatch is
    investigated against the paper. Root optimizer state is copied from
    Python each iteration because numpy's dot product (BLAS) and the native
    loop can differ in the last bit; that update is tested separately."""

    def test_lockstep(self):
        import math
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_native_tree import apply_log, build_tree, evaluator_for
        session, belief, evaluator = _turn_two()
        py_eval = ChessEvaluator(SF, fallback='material')
        rs_eval = evaluator_for(py_eval)
        try:
            a, _ = _make_native(session, belief, py_eval)
            b, _ = _make_native(session, belief, None)
            self.assertEqual(set(a.nodes), set(b.nodes))
            tree, hist = build_tree(b, True, random.Random(0))
            tree.attach(b.engine)
            fallbacks = []
            original = a._conditional
            def watched():
                fallbacks.append(True)
                return original()
            a._conditional = watched
            compared = expansions = 0
            for i in range(60):
                a.step(receipt=False)
                values = tree.step()
                for x, y in zip(a.last_values, values):
                    self.assertTrue(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12), (i, x, y))
                roots = a._roots
                tree.set_root_state([tuple(r) for r in roots.r.tolist()], [tuple(r) for r in roots.last.tolist()],
                                    roots.mm_r.tolist(), roots.mm_last.tolist())
                index = {h: k for k, h in enumerate(hist)}
                self.assertEqual(sorted(index[h] for h in a.new), tree.new_list(), i)
                for player in (0, 1):
                    rng = random.Random(7919*i+player)
                    state = rng.getstate()[1]
                    tree.set_rng_state(list(state[:624]), state[624])
                    before = len(fallbacks)
                    chosen = a.select_history(player, rng)
                    native = tree.select(player)
                    if not fallbacks:
                        self.assertEqual(None if native is None else hist[native], chosen, (i, player))
                        compared += 1
                    elif len(fallbacks) > before:
                        continue
                    if chosen is None or a.nodes[chosen].role != 'leaf':
                        continue
                    a.expand_history(chosen)
                    self.assertEqual(tree.expand_publish(index[chosen], rs_eval), 'done')
                    apply_log(b, tree, hist, True)
                    index = {h: k for k, h in enumerate(hist)}
                    expansions += 1
            tree.detach(b.engine)
            print('lockstep', dict(expansions=expansions, compared=compared, fallbacks=len(fallbacks), nodes=len(a.nodes), groups=len(a.groups)))
            self.assertGreater(expansions, 20)
            self.assertGreater(compared, 20)
            for name in ('nodes', 'evidence', 'boundary_actors', 'infosets', 'actions',
                         'node_ids', '_parents', '_edge_info', 'active'):
                self.assertEqual(getattr(a, name), getattr(b, name), name)
            self.assertEqual(a.records, b.records)
            pa, pb = a.current_policy_float(), b.current_policy_float()
            self.assertEqual(set(pa), set(pb))
            for key in pa:
                for action in pa[key]:
                    self.assertAlmostEqual(pa[key][action], pb[key][action], places=9)
        finally:
            rs_eval.close()
            py_eval.close()
            evaluator.close()


def _exploitability(native, policy):
    """Independent best-response gap of the current profile on the fixed
    modeled game (root weights as chance), computed from the Python node
    dicts with plain recursion: max-value BR for us minus min-value BR for
    the opponent. Perfect recall: an infoset's choice depends only on deeper
    infosets of the same player."""
    from collections import defaultdict
    nodes = native.nodes
    starts = list(zip(native.frontier, [float(w) for w in native._plain_weights]))
    def child(n, action):
        return next(e.child for e in n.edges if e.action == action)
    def br(p):
        sign = 1 if p == 0 else -1
        reach, members = {}, defaultdict(list)
        def forward(h, w):
            n = nodes[h]
            if n.role in ('leaf', 'terminal'):
                return
            if n.role == 'chance':
                for e in n.edges:
                    forward(e.child, w*float(e.probability))
                return
            actor = 0 if n.role == 'us' else 1
            key = (actor, n.infosets[actor])
            if actor == p:
                members[key].append((h, w))
            for e in n.edges:
                forward(e.child, w if actor == p else w*policy[key][e.action])
        for h, w in starts:
            forward(h, w)
        choice, memo = {}, {}
        def value(h):
            if h in memo:
                return memo[h]
            n = nodes[h]
            if n.role in ('leaf', 'terminal'):
                v = float(n.value_us)
            elif n.role == 'chance':
                v = sum(float(e.probability)*value(e.child) for e in n.edges)
            else:
                actor = 0 if n.role == 'us' else 1
                key = (actor, n.infosets[actor])
                if actor != p:
                    v = sum(policy[key][e.action]*value(e.child) for e in n.edges)
                else:
                    if key not in choice:
                        actions = native.actions[key]
                        score = {a: sum(w*sign*value(child(nodes[m], a)) for m, w in members[key]) for a in actions}
                        choice[key] = max(actions, key=lambda a: (score[a], a))
                    v = value(child(n, choice[key]))
            memo[h] = v
            return v
        return sum(w*value(h) for h, w in starts)
    return br(0) - br(1)


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class SolverConvergesOnFixedTree(unittest.TestCase):
    """Grow a first-move tree natively, freeze it, and check that the native
    solver's current profile approaches equilibrium (independent BR gap)."""

    def test_gap_shrinks(self):
        from referee import FowBoard, fow_moves
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_chess_game import _infoset
        from analysis.obscuro_growing import ChessExpander, NativeGrowingSearch
        from analysis.obscuro_incremental_live import IncrementalChessSession
        from analysis.obscuro_native_tree import apply_log, build_tree, evaluator_for
        from analysis.obscuro_state_belief import ExactStateBelief
        evaluator = ChessEvaluator(SF, fallback='material')
        rs_eval = evaluator_for(evaluator)
        try:
            session = IncrementalChessSession(evaluator=evaluator, max_nodes=200000, seed=3, workers=1)
            belief = ExactStateBelief.initial(True)
            partial, groups, current, records, _, _ = session._prepare(belief, random.Random(3))
            provider = ChessExpander(records, evaluator, True, strict=False)
            native = NativeGrowingSearch(partial, partial.boundary_actors, provider, seed=3,
                                         max_nodes=200000, plain=True)
            native.strict = False
            native.expand_history(current[0], initial=True)
            tree, hist = build_tree(native, True, random.Random(1))
            tree.attach(native.engine)
            grown = 0
            for i in range(400):
                tree.step()
                h = tree.select(i % 2)
                if h is not None and tree.expand_publish(h, rs_eval) == 'done':
                    grown += 1
            apply_log(native, tree, hist, True)
            gaps = {}
            for i in range(1, 1201):
                tree.step()
                if i in (10, 1200):
                    tree.detach(native.engine)
                    native._fpolicy = None
                    gaps[i] = _exploitability(native, native.current_policy_float())
                    tree.attach(native.engine)
            tree.detach(native.engine)
            print('convergence', dict(grown=grown, nodes=len(native.nodes), gaps=gaps))
            self.assertGreater(grown, 100)
            self.assertGreaterEqual(gaps[1200], -1e-9)
            self.assertLess(gaps[1200], gaps[10] / 4)
            self.assertLess(gaps[1200], 0.02)
        finally:
            rs_eval.close()
            evaluator.close()


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class ThreadedSearchInvariants(unittest.TestCase):
    """A real concurrent native search, then referee and structure checks on
    the replayed Python tree."""

    def test_threaded_search(self):
        import math
        from analysis.obscuro_chess_game import _advance_history
        from analysis.obscuro_native_tree import apply_log, build_tree, evaluator_for
        session, belief, evaluator = _turn_two()
        evals = [evaluator_for(evaluator) for _ in range(2)]
        try:
            native, info = _make_native(session, belief, None)
            before = len(native.nodes)
            tree, hist = build_tree(native, True, random.Random(5))
            root = (native.infosets[(0, info)], len(native.actions[(0, info)]))
            status = tree.search(native.engine, evals, 0.0, 1.8, 2.0, 2.0, 10**7, 10**9, root, 0)
            self.assertEqual(status['errors'], [])
            apply_log(native, tree, hist, True)
            print('threaded', {k: status[k] for k in ('publications', 'iterations', 'duplicates', 'select_none',
                                                      'cond_missing', 'max_inflight')}, len(native.nodes))
            self.assertGreater(status['publications'], 200)
            self.assertEqual(status['iterations'], native.iteration)
            timed = tree.take_timed()
            self.assertEqual(len(timed), status['iterations'])
            self.assertTrue(all(b[0] >= a[0] for a, b in zip(timed, timed[1:])))
            # Structure: edges, parents, actions and boundary actors agree.
            for h, n in native.nodes.items():
                if n.role in ('us', 'opponent'):
                    actor = 0 if n.role == 'us' else 1
                    self.assertEqual(tuple(e.action for e in n.edges), native.actions[(actor, n.infosets[actor])])
                    for e in n.edges:
                        self.assertEqual(native._parents[e.child], h)
                    self.assertNotIn(h, native.boundary_actors)
                elif n.role == 'leaf':
                    self.assertIn(native.boundary_actors[h], (0, 1))
            # Referee oracle on a sample of new histories.
            rng = random.Random(9)
            new = [h for h in native.nodes if h not in set(hist[:before])]
            for h in rng.sample(new, min(300, len(new))):
                parent = native._parents[h]
                action = native._edge_info[h][0]
                expected = _advance_history(native.records[parent], action, True)
                self.assertEqual(native.records[h], expected)
                self.assertEqual(native.nodes[h].infosets,
                                 tuple(_infoset_from_scratch(p, expected.private[p]) for p in (0, 1)))
                if native.nodes[h].role in ('leaf', 'terminal'):
                    self.assertTrue(-1 <= native.nodes[h].value_us <= 1)
            # Leaves published natively store no record; the derived one matches.
            index = {h: i for i, h in enumerate(hist)}
            leaves = [h for h in rng.sample(new, min(300, len(new))) if native.nodes[h].role == 'leaf']
            self.assertTrue(leaves)
            for h, got in zip(leaves, tree.records_of([index[h] for h in leaves])):
                record = native.records[h]
                self.assertEqual(got, (record.fen, [tuple(p) for p in record.positions]))
            # Profile is a distribution at every acting infoset.
            for key, policy in native.current_policy_float().items():
                self.assertTrue(math.isclose(sum(policy.values()), 1.0, abs_tol=1e-9))
                self.assertTrue(all(p >= 0 for p in policy.values()))
            native.snapshot()  # the audit layer still accepts the rebuilt tree
        finally:
            for e in evals:
                e.close()
            evaluator.close()


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class NativeFastDecision(unittest.TestCase):
    """End-to-end decisions through the native tree with the native commit,
    and with the full audited replay (OBSCURO_NATIVE_AUDIT=1)."""

    def run_decisions(self, audit):
        from unittest import mock
        env = {'OBSCURO_NATIVE_TREE': '1', 'OBSCURO_NATIVE_AUDIT': '1' if audit else '0'}
        with mock.patch.dict(os.environ, env):
            from referee import FowBoard, fow_moves
            from analysis.obscuro_chess_eval import ChessEvaluator
            from analysis.obscuro_incremental_live import IncrementalChessSession
            from analysis.obscuro_state_belief import ExactStateBelief
            evaluator = ChessEvaluator(SF, fallback='material')
            session = IncrementalChessSession(evaluator=evaluator, max_nodes=100000, seed=1, workers=3)
            try:
                legal = [m.uci() for m in fow_moves(FowBoard())]
                result = session.choose(ExactStateBelief.initial(True), legal,
                                        iterations=10**6, budget_seconds=1.0)
                self.assertIn(result.move, legal)
                status = session.last_search_status
                self.assertEqual(bool(status.get('native_fast_commit')), not audit)
                self.assertGreater(status['worker_status']['publications'], 10)
                self.assertTrue(-1 <= session.previous_value <= 1)
            finally:
                session.close_native()
                evaluator.close()

    def test_fast(self):
        self.run_decisions(False)

    def test_audit(self):
        self.run_decisions(True)


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class NativeRetentionAgainstPython(unittest.TestCase):
    """Carryover from one real native search: the Rust knowledge-set subtree,
    current histories and opponent root groups (chance, conditional value
    minus reach gift, sequence reach) against the Python _retain on the
    replayed, audited blueprint of the same search. Then a native next turn."""

    def test_retention(self):
        from unittest import mock
        from fractions import Fraction
        from referee import FowBoard, fow_moves, observation
        from analysis.obscuro_chess_eval import ChessEvaluator
        from analysis.obscuro_chess_game import _infoset
        from analysis.obscuro_incremental_live import IncrementalChessSession
        from analysis.obscuro_state_belief import ExactStateBelief
        env = {'OBSCURO_NATIVE_TREE': '1', 'OBSCURO_NATIVE_AUDIT': '1'}
        evaluator = ChessEvaluator(SF, fallback='material')
        session = IncrementalChessSession(evaluator=evaluator, max_nodes=300000, seed=4, min_roots=16, workers=3)
        rng = random.Random(4)
        compared = 0
        try:
            board, belief = FowBoard(), ExactStateBelief.initial(True)
            for turn in range(3):
                with mock.patch.dict(os.environ, env):
                    result = session.choose(belief, [m.uci() for m in fow_moves(board)],
                                            iterations=10**6, budget_seconds=1.0)
                board.push(chess_move(result.move))
                belief = belief.advance(observation(board, True), own_action=result.move)
                reply = rng.choice(sorted(m.uci() for m in fow_moves(board)))
                board.push(chess_move(reply))
                belief = belief.advance(observation(board, True))
                tree, engine = session._tree, session._last_engine
                our = _infoset(0, belief.current_private)
                try:
                    py = session._retain(session.saved, belief)
                    py_error = None
                except Exception as error:  # zero reach after a random reply
                    py, py_error = None, error
                try:
                    current, active, groups, _ = tree.retain(engine, our, session.k, False)
                    rs_error = None
                except ValueError as error:
                    rs_error = error
                if py_error is not None or rs_error is not None:
                    continue
                nodes, _, _, _, _, py_groups, py_current = py
                names = session._last_hist
                self.assertEqual(sorted(names[i] for i in current), sorted(py_current))
                self.assertEqual(sorted(names[i] for i in active), sorted(nodes))
                rs = {}
                for info, rows, cfv, path in groups:
                    rows = sorted((names[h], c, u, o) for h, c, u, o in rows)
                    norm = sum((Fraction(c)*Fraction(u) for _, c, u, _ in rows), Fraction(0))
                    if not norm:
                        rs = None
                        break
                    gift = sum((max(Fraction(0), Fraction(av)-Fraction(v)) for _, _, v, av in path), Fraction(0))
                    rs[info] = (dict((h, float(Fraction(c)*Fraction(u)/norm)) for h, c, u, _ in rows),
                                float(Fraction(cfv)/norm-gift), rows[0][3])
                if rs is None:
                    continue
                self.assertEqual(set(rs), {g.infoset for g in py_groups})
                for g in py_groups:
                    chance, alternate, seq = rs[g.infoset]
                    self.assertEqual(set(chance), set(g.histories))
                    for h, p in g.chance:
                        self.assertAlmostEqual(chance[h], float(p), places=9)
                    self.assertAlmostEqual(alternate, float(g.alternate_us), places=9)
                    self.assertAlmostEqual(seq, float(g.opponent_sequence_reach), places=9)
                compared += 1
            self.assertGreater(compared, 0)
        finally:
            session.close_native()
            evaluator.close()


def chess_move(uci):
    import chess
    return chess.Move.from_uci(uci)


@unittest.skipUnless(HAVE, 'needs rebuilt fow_rust and FOW_STOCKFISH')
class FastPassMatchesEnginePass(unittest.TestCase):
    """The dense-scratch trusted pass against EqEngine.frozen_pass_trusted:
    two identical searches driven in lockstep must agree bit for bit."""

    def test_bitwise(self):
        from analysis.obscuro_native_tree import build_tree, evaluator_for
        session, belief, evaluator = _turn_two()
        evals = [evaluator_for(evaluator) for _ in range(2)]
        try:
            trees = []
            for i, fast in enumerate((True, False)):
                native, _ = _make_native(session, belief, None)
                tree, _ = build_tree(native, True, random.Random(0))
                tree.attach(native.engine)
                tree.set_fast_pass(fast)
                trees.append(tree)
            for i in range(150):
                values = [t.step() for t in trees]
                self.assertEqual(values[0], values[1], i)
                self.assertEqual(trees[0].root_state(), trees[1].root_state(), i)
                state = random.Random(i).getstate()[1]
                picks = []
                for t in trees:
                    t.set_rng_state(list(state[:624]), state[624])
                    picks.append(t.select(i % 2))
                self.assertEqual(picks[0], picks[1], i)
                if picks[0] is not None:
                    for t, e in zip(trees, evals):
                        self.assertEqual(t.expand_publish(picks[0], e), 'done')
            self.assertGreater(trees[0].node_count, 2000)
        finally:
            for e in evals:
                e.close()
            evaluator.close()
