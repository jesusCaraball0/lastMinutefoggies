"""Sequential growing-tree chess search with explicit old-profile provenance.

Exact feasible support is separate from the sampled search roots. Current games
are extended one selected history at a time; an unexpanded history contributes
its constant evaluator utility and never forces neighboring histories to expand.
"""
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import random
import os
import sys
import time

from analysis.obscuro_resolve import UndefinedBlueprintValue
from analysis.obscuro_chess_game import ChessHistory, _infoset, _validate_history, ResourceLimit
from analysis.obscuro_commit import RecordedStep, commit_recorded
from analysis.obscuro_growing import NativeGrowingSearch, ChessExpander
from analysis.obscuro_growing_commit import GrowingGadgetSearch
from analysis.obscuro_kluss import HistoryForest, HistoryNode
from analysis.obscuro_live import LiveResult
from analysis.obscuro_partial import (PartialBlueprint, PrefixReach, evaluate_partial,
                                      partial_retained_root_groups)
from analysis.obscuro_resolve import SharedContinuation, RootGroup, new_root_alternate_us, resolve_distribution
from analysis.obscuro_reuse import Reach, freeze_blueprint
from analysis.obscuro_state_belief import course_state_key


def state_key(record):
    return course_state_key(record)


def _singleton(record):
    # This is an explicit C.1 model assumption for a newly sampled state,
    # not a fabricated real observation supplied to the actor. Only the modeled
    # opponent sees the full state/history token; our private history is intact.
    token = 'assumed-perfect-information/' + hashlib.sha256(
        repr(state_key(record)).encode()).hexdigest()
    opponent = record.private[1]
    last = opponent.events[-1]
    from analysis.obscuro_reuse import PrivateHistory
    private = (record.private[0], PrivateHistory(opponent.events[:-1]).observe(token).observe(last.value))
    return replace(record, private=private)


class IncrementalChessSession:
    def __init__(self, *, evaluator, max_nodes=10000, k=2, seed=0, min_roots=256, workers=1):
        if (not callable(evaluator) or type(max_nodes) is not int or max_nodes < 2
                or type(k) is not int or k < 1 or type(seed) is not int
                or type(min_roots) is not int or min_roots < 1
                or type(workers) is not int or workers not in (1, 3)):
            raise ValueError('Explicit evaluator and positive search bounds required')
        self.evaluator, self.max_nodes, self.k = evaluator, max_nodes, k
        self.seed, self.min_roots = seed, min_roots
        self.saved, self.records, self.previous_value = None, {}, None
        self.turn = 0
        self.workers = workers

    def _prepare(self, belief, rng):
        old = self.saved
        initial_value = None
        if old is None:
            # Initial GT-CFR blueprint: the public game's known start is one
            # unexpanded evaluated node. This supplies a real initial estimate,
            # including when our first turn follows an unknown opponent move.
            from referee import FowBoard
            initial_value = Fraction(self.evaluator(FowBoard(), belief.perspective))
        nodes, evidence, policies, boundary, records = {}, {}, {}, {}, {}
        groups, current = [], []
        self.retention_reset = None
        try:
            if old is not None:
                nodes, evidence, policies, boundary, records, groups, current = self._retain(old, belief)
        except UndefinedBlueprintValue as error:
            # The opponent reached an infoset our previous profile gave zero
            # counterfactual reach, so its C.3 conditional value is undefined.
            # Rather than forfeit, discard the stale retained tree for this
            # turn and build the subgame from freshly sampled singleton roots
            # (C.1), whose alternates use the previous search expectation.
            self.retention_reset = str(error)
            nodes, evidence, policies, boundary, records = {}, {}, {}, {}, {}
            groups, current = [], []
        return self._sample_roots(belief, rng, old, initial_value, nodes, evidence, policies,
                                  boundary, records, groups, current)

    def _retain(self, old, belief):
        nodes, evidence, policies, boundary, records = {}, {}, {}, {}, {}
        groups, current = [], []
        source = old.snapshot
        old_evidence = source.evidence_map()
        current = [h for h, n in source.forest.indexed_nodes.items()
                   if old_evidence[h][0] == belief.current_private
                   and (n.role == 'us' or old.boundary_map().get(h) == 0)]
        if current:
            active = source.forest.descendants(source.forest.knowledge_set(current, self.k))
            children = {e.child for h in active for e in source.forest.indexed_nodes[h].edges}
            frontier = tuple(sorted(active-children))
            groups.extend(partial_retained_root_groups(old, frontier))
            nodes = {h: source.forest.indexed_nodes[h] for h in active}
            evidence = {h: old_evidence[h] for h in active}
            boundary = {h: p for h, p in old.boundary_actors if h in active}
            needed = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                      for n in nodes.values() if n.role in ('us', 'opponent')}
            policies = {key: value for key, value in source.policy_map().items() if key in needed}
            records = {h: self.records[h] for h in active}
        return nodes, evidence, policies, boundary, records, groups, current

    def _sample_roots(self, belief, rng, old, initial_value, nodes, evidence, policies,
                      boundary, records, groups, current):
        # P is the exact set of possible COURSE STATES. Several historical paths
        # can reach one state; newly sampled perfect-information roots need one
        # representative. Retained histories are never deduplicated or capped.
        if hasattr(belief, 'sample_roots'):  # one representative per key already
            possible = belief.size
            need = max(0, min(self.min_roots, possible)-len(current))
            sampled = belief.sample_roots(rng, need, [records[h] for h in current])
        else:
            if hasattr(belief, 'state_keys'):
                # Exact-state transitions already computed unique canonical keys.
                pool = dict(zip(belief.state_keys, belief.histories))
            else:
                pool = {}
                for record in sorted(belief.histories, key=lambda h: h.history):
                    pool.setdefault(state_key(record), record)
            represented = {state_key(records[h]) for h in current}
            candidates = [pool[key] for key in sorted(pool) if key not in represented]
            possible = len(pool)
            need = max(0, min(self.min_roots, possible)-len(current))
            sampled = rng.sample(candidates, min(need, len(candidates)))
        for original in sampled:
            record = _singleton(original) if old is not None or original.history != "start" else original
            _validate_history(record, belief.perspective)
            h = record.history
            if h in nodes:
                raise ValueError('Sampled root aliases a retained history')
            value = Fraction(self.evaluator(record.board(), belief.perspective))
            if not -1 <= value <= 1:
                raise ValueError('Root evaluator must be bounded')
            info = tuple(_infoset(p, record.private[p]) for p in (0, 1))
            nodes[h] = HistoryNode(h, record.fen, info, 'leaf', value_us=value)
            evidence[h], boundary[h], records[h] = record.private, 0, record
            current.append(h)
            alternate = new_root_alternate_us(value, self.previous_value if old is not None else initial_value)
            groups.append(RootGroup(info[1], (h,), ((h, Fraction(1)),), alternate,
                Fraction(1), ('C.1 new singleton: leaf/previous-search expectation minimum' if old is not None
                              else 'initial one-leaf public-start blueprint: leaf/start-evaluation minimum')))
        if not current:
            raise ValueError('No current roots were retained or sampled')
        if len(nodes) > self.max_nodes:
            raise ResourceLimit('Retained model exceeds search bound; no histories were discarded')
        alpha = dict(resolve_distribution(groups).alpha)
        weights = {h: alpha[g.infoset]*p for g in groups for h, p in g.chance}
        from analysis.obscuro_kluss import trusted_build
        with (nullcontext() if os.environ.get('OBSCURO_STRICT_AUDIT') == '1' else trusted_build()):
            snapshot = freeze_blueprint(HistoryForest(tuple(nodes.values())), weights,
                policies, evidence, version='turn-%s' % self.turn,
                objective='course-fow/sequential-growing-continuation')
        return PartialBlueprint(snapshot, boundary), tuple(groups), tuple(sorted(current)), records, len(sampled), possible

    def _native_evaluators(self):
        from analysis.obscuro_native_tree import evaluator_for
        if getattr(self, '_tree_evaluators', None) is None:
            # Expander threads, one pinned SF14 process each (arena bots get 2 cores).
            count = int(os.environ.get('OBSCURO_EXPANDERS', '2'))
            if count < 1:
                raise ValueError('OBSCURO_EXPANDERS must be at least 1')
            self._tree_evaluators = [evaluator_for(self.evaluator) for _ in range(count)]
        return self._tree_evaluators

    def reset_blueprint(self):
        """Forget the carried blueprint (Python snapshot or native tree)."""
        self.saved, self.records, self.previous_value = None, {}, None
        self._carry = None

    def close_native(self):
        for e in getattr(self, '_tree_evaluators', None) or ():
            e.close()
        self._tree_evaluators = None

    def _native_tree_search(self, native, perspective, rng, started, budget, iterations, root, timed):
        """Whole concurrent search in Rust (fow_rust.ObscuroTree) for a search
        built in Python; replays it only for OBSCURO_NATIVE_AUDIT=1."""
        from analysis.obscuro_native_tree import build_tree, apply_log, sync_roots
        tree, hist = build_tree(native, perspective, random.Random(native.seed+7919))
        status = self._run_tree(tree, native.engine, None if root is None else root[1], started, budget,
                                iterations, timed, None if root is None else root[0])
        replay = time.monotonic()
        if os.environ.get('OBSCURO_NATIVE_AUDIT') == '1':
            apply_log(native, tree, hist, perspective)
        else:
            sync_roots(native, tree)
        status['replay_seconds'] = time.monotonic()-replay
        self._tree, self._last_engine, self._last_hist = tree, native.engine, hist
        return status, bool(status['node_limit'])

    def _run_tree(self, tree, engine, labels, started, budget, iterations, timed, iset):
        from analysis.obscuro_workers import GrowingWorkerError
        elapsed0 = (time.monotonic_ns()-started)/10**9
        # The publication log is only replayed by the audit path; it costs ~750 B per node.
        tree.set_keep_log(os.environ.get('OBSCURO_NATIVE_AUDIT') == '1')
        status = tree.search(engine, self._native_evaluators(), elapsed0,
                             budget*float(os.environ.get('OBSCURO_EXPAND_FRACTION', '.9')), budget, budget,
                             iterations, max(iterations*100, 1000),
                             None if labels is None else (iset, len(labels)),
                             int(os.environ.get('OBSCURO_NATIVE_OUTSTANDING', '0')))
        # The pass buffers are not needed for the decision or the carryover.
        tree.release_buffers()
        cache = {}
        for elapsed, support in tree.take_timed():
            key = tuple(support)
            if key not in cache:
                cache[key] = frozenset(labels[i] for i in support)
            timed.append(RecordedStep(Fraction(round(elapsed*10**9), 10**9), cache[key]))
        status['evaluator_identities'] = [None, None]
        if status['errors']:
            raise GrowingWorkerError('; '.join(status['errors']))
        return status

    def _fast_finish(self, native, belief, shared, root_key, legal_actions, timed, seed, budget_seconds,
                     worker_status, resource_limited, phases, phase_started, started, total_started,
                     loop_seconds, setup_seconds, sampled, possible):
        return self._finish_native(self._tree, native.engine, belief, legal_actions, timed, seed,
            budget_seconds, worker_status, resource_limited, phases, phase_started, started,
            total_started, loop_seconds, setup_seconds, sampled, possible, retained=0)

    def _finish_native(self, tree, engine, belief, legal_actions, timed, seed, budget_seconds,
                       worker_status, resource_limited, phases, phase_started, started, total_started,
                       loop_seconds, setup_seconds, sampled, possible, retained):
        """Native-tree decision without a Python audit tree.

        The move is the same C.8 purification commit_recorded applies (exact
        root policy from the final iterate, recorded supports, pmax), and the
        previous-search value is the same entry-conditional expectation
        evaluate_partial gives, from native frontier values. The searched tree
        and engine are kept for the next turn's native carryover.
        OBSCURO_NATIVE_AUDIT=1 replays the tree into Python and runs the full
        audited path instead."""
        from analysis.obscuro_commit import purify
        from analysis.obscuro_native_adapter import _simplex
        our = _infoset(0, belief.current_private)
        labels, probs, enters, maximum, value = tree.decision_data(engine, our)
        current = _simplex(tuple(labels), probs)
        if tree.plain:
            move = min(current, key=lambda a: (-current[a], a))
            if move not in legal_actions:
                raise ValueError('Initial native proposal is not executable')
            mode = 'initial-game'
            trace = dict(mode=mode, proposal=move, committed=move,
                         policy={a: str(p) for a, p in current.items()})
        else:
            pmax = max(_simplex(('exit', 'play'), (1-float(e), float(e)))['play'] for e in enters)
            mode = 'maxmargin' if pmax == 0 else 'resolve' if pmax == 1 else 'blend'
            post, stable, top, kept, play, legal, move = purify(
                current, set(labels), timed, Fraction(str(budget_seconds)), pmax == 0, legal_actions, seed)
            trace = dict(mode=mode, proposal=move, committed=move, pmax=str(pmax), top=top,
                         stable=sorted(stable), play={a: str(p) for a, p in play.items()},
                         policy={a: str(p) for a, p in current.items()}, iterations=len(timed))
        value = Fraction(value)
        self.saved, self.records, self.previous_value = None, {}, value
        self._carry = (tree, engine) if os.environ.get('OBSCURO_NATIVE_CARRY', '1') != '0' else None
        self.turn += 1
        max_depth, mean_depth, acting = tree.tree_stats()
        phases['commit'] = time.monotonic()-phase_started
        self.last_search_status = dict(sampled_roots=sampled, possible_states=possible,
            coverage=getattr(self, '_coverage', None),
            phase_seconds=phases, setup_seconds=setup_seconds,
            loop_seconds_including_setup=loop_seconds,
            post_search_seconds=(time.monotonic_ns()-started)/10**9-loop_seconds,
            retained_nodes=retained, retained_acting_infosets=None,
            retention_reset=self.retention_reset,
            initial_frontier_roots=None, initial_current_roots=None,
            acting_infosets=acting, max_frontier_depth=max_depth, mean_leaf_frontier_depth=mean_depth,
            search_resource_limited=resource_limited, workers=self.workers, worker_status=worker_status,
            previous_value_definition='raw previous continuation expectation conditional on entry (native)',
            previous_expected_value=str(value), native_fast_commit=True)
        trace.update(self.last_search_status)
        return LiveResult(move, mode, tree.iteration, getattr(belief, 'size', None) or len(belief.histories),
            tree.node_count, tree.node_count, belief.exactness, trace,
            time.monotonic()-total_started, Fraction(time.monotonic_ns()-started, 10**9))

    def _choose_carry(self, belief, legal_actions, iterations, budget_seconds):
        """Next decision built natively from the previous native tree (C.1-C.3
        carryover: knowledge-set subtree, complete opponent root groups with
        conditional values minus reach gifts, plus freshly sampled singleton
        roots). When retention is undefined the turn uses fresh roots only."""
        from analysis.obscuro_resolve import GiftTerm, ReachGift
        total_started = time.monotonic()
        started = time.monotonic_ns()
        seed = self.seed+self.turn
        rng = random.Random(seed)
        (old_tree, old_engine), self._carry = self._carry, None
        our = _infoset(0, belief.current_private)
        perspective = belief.perspective
        reset = None
        try:
            current, active, rows_by_group, _ = old_tree.retain(old_engine, our, self.k, False)
        except ValueError as error:
            # Incomplete old opponent group: like a zero-reach failure, keep the
            # previous value and build this turn from fresh singleton roots.
            reset, current, rows_by_group = str(error), [], []
        F = Fraction
        # Exact reach weights c*u, computed once per row.
        rows_by_group = [(info, sorted(rows), cfv, path) for info, rows, cfv, path in rows_by_group]
        weights = [[F(c)*F(u) for _, c, u, _ in rows] for _, rows, _, _ in rows_by_group]
        if any(not sum(w, F(0)) for w in weights):
            reset, current, rows_by_group, weights = 'Opponent root has zero counterfactual reach', [], [], []
        groups, specs = [], []
        self._debug_rows = rows_by_group
        for (info, rows, cfv, path), w in sorted(zip(rows_by_group, weights)):
            normalizer = sum(w, F(0))
            names = tuple('#%d' % h for h, *_ in rows)
            terms = tuple(GiftTerm(j, a, F(v), F(av), max(F(0), F(av)-F(v))) for j, a, v, av in path)
            chance = tuple((n, x/normalizer) for n, x in zip(names, w))
            groups.append(RootGroup(info, names, chance,
                                    F(cfv)/normalizer-sum((t.contribution_us for t in terms), F(0)),
                                    F(rows[0][3]), 'retained old partial-profile conditional value minus reach gift (native)',
                                    ReachGift('native-tree', names, terms)))
            specs.append((info, [(row[0], float(p)) for row, (_, p) in zip(rows, chance)]))
        from analysis.obscuro_state_belief import _successor_record
        represented = [_successor_record('#', r[0], (), tuple(r[1]))
                       for r in old_tree.records_of(current) if r is not None]
        possible = belief.size
        # C.1: the subgame must hold min(min_roots, |P|) distinct states.
        # Count the states the retained histories cover, not the histories:
        # duplicates would otherwise leave possible states out of the solve.
        covered = belief.represented_count(represented)
        need = max(0, min(self.min_roots, possible)-covered)
        sampled = belief.sample_roots(rng, need, represented)
        self._coverage = dict(retained_histories=len(current), retained_records=len(represented),
                              covered_states=covered)
        new_roots = []
        for original in sampled:
            record = _singleton(original)
            value = Fraction(self.evaluator(record.board(), perspective))
            if not -1 <= value <= 1:
                raise ValueError('Root evaluator must be bounded')
            info = tuple(_infoset(p, record.private[p]) for p in (0, 1))
            alternate = new_root_alternate_us(value, self.previous_value)
            groups.append(RootGroup(info[1], (record.history,), ((record.history, Fraction(1)),), alternate,
                                    Fraction(1), 'C.1 new singleton: leaf/previous-search expectation minimum'))
            new_roots.append((record.fen, list(record.positions),
                              [(e.kind, e.value) for e in record.private[0].events],
                              [(e.kind, e.value) for e in record.private[1].events],
                              float(value), info[0], info[1], float(alternate)))
        if not groups:
            raise ValueError('No current roots were retained or sampled')
        alpha = dict(resolve_distribution(groups).alpha)
        retained_specs = [(info, chance, float(g.alternate_us), float(alpha[g.infoset]))
                          for (info, chance), g in zip(specs, groups)]
        new_specs = [spec+(float(alpha[g.infoset]),) for spec, g in zip(new_roots, groups[len(specs):])]
        self._debug_roots = (groups, alpha, specs, new_roots, current)
        import fow_rust
        state = random.Random(seed).getstate()[1]
        engine = fow_rust.EqEngine(list(state[:624]), state[624])
        select = random.Random(seed+7919).getstate()[1]
        tree = old_tree.next_turn(old_engine, engine, retained_specs, new_specs, perspective,
                                  self.max_nodes, list(select[:624]), select[624])
        retained = tree.node_count-len(new_specs)
        del old_tree, old_engine
        if tree.node_count > self.max_nodes:
            raise ResourceLimit('Retained model exceeds search bound; no histories were discarded')
        tree.expand_initial(engine, our, self._native_evaluators()[0])
        setup_seconds = (time.monotonic_ns()-started)/10**9
        phases = dict(prepare=time.monotonic()-total_started)
        phase_started = time.monotonic()
        key = tree.root_key(our)
        timed = []
        status = self._run_tree(tree, engine, key[1], started, float(budget_seconds), iterations, timed, key[0])
        loop_seconds = (time.monotonic_ns()-started)/10**9
        phases['search'] = time.monotonic()-phase_started
        self._tree = tree
        self.retention_reset = reset
        return self._finish_native(tree, engine, belief, legal_actions, timed, seed, budget_seconds,
            status, bool(status['node_limit']), phases, time.monotonic(), started, total_started,
            loop_seconds, setup_seconds, len(sampled), possible, retained)

    def choose(self, belief, legal_actions, *, iterations=100, budget_seconds=None):
        self._coverage = None
        if type(iterations) is not int or iterations < 1:
            raise ValueError('Positive solver iteration limit required')
        if budget_seconds is not None and (isinstance(budget_seconds, bool)
                or not isinstance(budget_seconds, (int, float))
                or not 0 < budget_seconds < float('inf')):
            raise ValueError('Positive finite wall-clock budget required')
        legal_actions = tuple(legal_actions)
        if (getattr(self, '_carry', None) is not None and budget_seconds is not None
                and os.environ.get('OBSCURO_NATIVE_TREE', '1') != '0'):
            return self._choose_carry(belief, legal_actions, iterations, budget_seconds)
        total_started = time.monotonic()
        started = time.monotonic_ns()
        seed = self.seed+self.turn
        rng = random.Random(seed)
        partial, groups, current, records, sampled, possible = self._prepare(belief, rng)
        retained = (set(partial.snapshot.forest.indexed_nodes) & set(self.saved.snapshot.forest.indexed_nodes)
                    if self.saved is not None else set())
        retained_infosets = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                             for h, n in partial.snapshot.forest.indexed_nodes.items()
                             if h in retained and n.role in ('us', 'opponent')}
        phase_started = time.monotonic()
        phases = dict(prepare=phase_started-total_started)
        strict = os.environ.get('OBSCURO_STRICT_AUDIT') == '1'
        provider = ChessExpander(records, self.evaluator, belief.perspective, strict=strict)
        shared = None if not groups else SharedContinuation(partial.snapshot, groups)
        native = NativeGrowingSearch(partial if shared is None else shared,
            partial.boundary_actors, provider, seed=seed, max_nodes=self.max_nodes,
            plain=shared is None)
        native.strict = strict
        info = _infoset(0, belief.current_private)
        if not any(n.role == 'us' and n.infosets[0] == info for n in native.nodes.values()):
            native.expand_history(current[0], initial=True)
        setup_seconds = (time.monotonic_ns()-started)/10**9
        controller, timed = None, []
        revision = -1
        resource_limited = False
        pool = None
        worker_status = {}
        use_tree = False
        if self.workers == 3:
            from analysis import obscuro_native_tree
            use_tree = (not strict and os.environ.get('OBSCURO_NATIVE_TREE', '1') != '0'
                        and obscuro_native_tree.available() and hasattr(self.evaluator, 'path'))
        if use_tree:
            if budget_seconds is None:
                raise ValueError('Concurrent search requires an explicit wall budget')
        elif self.workers == 3:
            factory = getattr(self.evaluator, 'peer', None)
            if not callable(factory) or budget_seconds is None:
                raise ValueError('Concurrent search requires evaluator peers and an explicit wall budget')
            from analysis.obscuro_workers import GrowingWorkers
            pool = GrowingWorkers(native, factory, belief.perspective,
                deadline=started/10**9+float(budget_seconds), budget_seconds=budget_seconds,
                max_iterations=max(iterations*100, 1000),
                solver_owned=os.environ.get('OBSCURO_SHARED_LOCK_WORKERS') != '1')
        joined = False
        root_key = (0, info)
        phases['setup'] = time.monotonic()-phase_started
        phase_started = time.monotonic()

        def solve_once():
            # Hot path: float solver state only. The exact audited receipt is
            # built once, from the final native state, at commit time.
            with pool.lock if pool is not None else nullcontext():
                native.step(receipt=False)
                if shared is not None:
                    root = native.policy_float_at(root_key)
                    timed.append(RecordedStep(Fraction(time.monotonic_ns()-started, 10**9),
                                              frozenset(a for a, p in root.items() if p > 0)))
            if pool is not None:
                pool.notify_solver()

        # With the solver owning the tree, the solver thread drops the GIL in
        # every native pass; a shorter switch interval lets it reacquire the
        # GIL sooner instead of waiting behind expander Python (default 5 ms).
        if use_tree:
            worker_status, resource_limited = self._native_tree_search(
                native, belief.perspective, rng, started, float(budget_seconds), iterations,
                (native.infosets[root_key], native.actions[root_key]) if shared is not None else None,
                timed)
            pool, joined = None, True
        switch = os.environ.get('OBSCURO_SWITCH_INTERVAL')
        previous_switch = sys.getswitchinterval()
        if pool is not None and switch:
            sys.setswitchinterval(float(switch))
        with pool if pool is not None else nullcontext():
            try:
                for i in (range(0) if use_tree else range(iterations)):
                    if pool is not None and not joined and time.monotonic() >= pool.expand_until:
                        worker_status = pool.stop_and_join()
                        joined = True
                    solve_once()
                    elapsed = Fraction(time.monotonic_ns()-started, 10**9)
                    if i+1 == iterations or (budget_seconds is not None and elapsed >= Fraction(str(budget_seconds))):
                        break
                    if pool is None:
                        try:
                            native.expand_next()
                        except ResourceLimit:
                            resource_limited = True
            finally:
                if pool is not None:
                    worker_status = pool.stop_and_join()
            if pool is not None and not joined and not use_tree:
                # In-flight evaluation may have published after the last pass.
                # Finish with a coherent solver iterate on the final fixed tree.
                solve_once()
        sys.setswitchinterval(previous_switch)
        if pool is not None:
            resource_limited = bool(worker_status['node_limit'])
        loop_seconds = (time.monotonic_ns()-started)/10**9
        phases['search'] = time.monotonic()-phase_started
        phase_started = time.monotonic()
        if use_tree and os.environ.get('OBSCURO_NATIVE_AUDIT') != '1':
            return self._fast_finish(native, belief, shared, root_key, legal_actions, timed, seed,
                                     budget_seconds, worker_status, resource_limited, phases, phase_started,
                                     started, total_started, loop_seconds, setup_seconds, sampled, possible)
        final = native.snapshot()
        if shared is not None:
            enters, maximum = native.root_policies()
            controller = GrowingGadgetSearch(SharedContinuation(final.snapshot, groups), final.boundary_actors)
            controller.step(enters, maximum, current_policy=native.current_policy())
        if shared is None:
            current_policy = native.policy_at(root_key)
            move = min(current_policy, key=lambda a: (-current_policy[a], a))
            if move not in legal_actions:
                raise ValueError('Initial native proposal is not executable')
            trace = dict(mode='initial-game', proposal=move, committed=move,
                         policy={a: str(p) for a, p in current_policy.items()})
            mode = 'initial-game'
            # The first finite game uses an explicit uniform uncertainty prior.
            # Capture that opponent-root prior separately from within-J chance;
            # it is initialization, not a reconstruction of an unseen strategy.
            by_j = {}
            for h, w in final.snapshot.root_weights:
                j = final.snapshot.forest.indexed_nodes[h].infosets[1]
                by_j[j] = by_j.get(j, Fraction(0))+w
            prefix = {h: Reach(w/by_j[final.snapshot.forest.indexed_nodes[h].infosets[1]],
                              Fraction(1), by_j[final.snapshot.forest.indexed_nodes[h].infosets[1]])
                      for h, w in final.snapshot.root_weights}
            final = PartialBlueprint(final.snapshot, final.boundary_actors,
                PrefixReach(prefix, provenance='explicit initial finite-game uniform uncertainty prior'))
        else:
            budget = timed[-1].elapsed_seconds if budget_seconds is None else Fraction(str(budget_seconds))
            trace = commit_recorded(controller, controller.continuation, info, timed,
                budget_seconds=budget, legal_actions=legal_actions, seed=seed,
                current_histories=current, allow_final_overrun=True, max_final_overrun_passes=2 if pool is not None else 1)
            move, mode = trace.committed, trace.mode
            q = dict(zip((g.infoset for g in groups), native.root_weights()))
            prefix = {h: Reach(p, Fraction(1), q[g.infoset]) for g in groups for h, p in g.chance}
            final = PartialBlueprint(final.snapshot, final.boundary_actors,
                PrefixReach(prefix, provenance='actual post-iterate native blended opponent root weights'))
        evaluation = evaluate_partial(final)
        reach = final.root_reach_map()
        entered_mass = sum(r.chance*r.us*r.opponent for r in reach.values())
        if entered_mass <= 0:
            raise ValueError('Previous-search expectation needs positive continuation entry mass')
        # C.1 refers to the expected value of the previous search. Use its raw
        # continuation profile under actual root weights, conditional on entry,
        # rather than a shifted Maxmargin objective or an undefined current-I CFV.
        value = evaluation.root_value_us/entered_mass
        # Publish only after all semantic/legality checks succeed.
        self.saved, self.records, self.previous_value = final, dict(native.records), value
        self.turn += 1
        # Measure the actual published tree once, after search; depth is edges
        # below retained/supplemented frontier roots, not absolute game ply.
        depths = []
        stack = [(h, 0) for h in native.frontier]
        while stack:
            h, depth = stack.pop()
            node = native.nodes[h]
            if not node.edges:
                depths.append(depth)
            stack.extend((edge.child, depth+1) for edge in node.edges)
        acting_infosets = {(0 if n.role == 'us' else 1, n.infosets[0 if n.role == 'us' else 1])
                           for n in native.nodes.values() if n.role in ('us', 'opponent')}
        phases['commit'] = time.monotonic()-phase_started
        self.last_search_status = dict(sampled_roots=sampled, possible_states=possible,
            phase_seconds=phases,
            setup_seconds=setup_seconds, loop_seconds_including_setup=loop_seconds,
            post_search_seconds=(time.monotonic_ns()-started)/10**9-loop_seconds,
            retained_nodes=len(retained), retained_acting_infosets=len(retained_infosets),
            retention_reset=self.retention_reset,
            initial_frontier_roots=len(native.frontier), initial_current_roots=len(current),
            acting_infosets=len(acting_infosets), max_frontier_depth=max(depths, default=0),
            mean_leaf_frontier_depth=sum(depths)/len(depths) if depths else 0,
            search_resource_limited=resource_limited, workers=self.workers,
            worker_status=worker_status,
            previous_value_definition='raw previous continuation expectation conditional on entry',
            previous_expected_value=str(value),
            current_infoset_conditional_value=str(evaluation.infoset_map()[(0, info)].conditional_us))
        if isinstance(trace, dict):
            trace.update(self.last_search_status)
        return LiveResult(move, mode, native.iteration, getattr(belief, 'size', None) or len(belief.histories),
            native.nodecount, len(native.active), belief.exactness, trace,
            time.monotonic()-total_started, Fraction(time.monotonic_ns()-started, 10**9))
