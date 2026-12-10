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
from analysis.obscuro_root_sampling import FreshRootConfig, sample_fresh_roots, scaled_reaches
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


def _dyadic(x):
    """x == n / 2**k exactly (every finite float is dyadic)."""
    n, d = float(x).as_integer_ratio()
    return n, d.bit_length()-1


def _scaled(pairs):
    """Dyadic (n, k) values as integers over one common 2**K."""
    if not pairs:
        return [], 0
    top = max(k for _, k in pairs)
    return [n << (top-k) for n, k in pairs], top


def carry_root_specs(rows_by_group):
    """Retained root groups for next_turn, in exact integer arithmetic.

    Same floats as carry_root_specs_reference (every input is a binary float,
    so each Fraction there is dyadic until the division; int / int rounds the
    exact quotient once, as Fraction.__float__ does). Returns (reset or None,
    [(info, [(h, p)], alternate, reach)]) sorted by opponent infoset, where
    reach is the group's dyadic opponent sequence reach for C.3.
    """
    out = []
    for info, rows, cfv, path in rows_by_group:
        rows = sorted(rows)
        weights, top = _scaled([(nc*nu, kc+ku) for (nc, kc), (nu, ku)
                                in ((_dyadic(c), _dyadic(u)) for _, c, u, _ in rows)])
        total = sum(weights)
        if not total:
            return 'Opponent root has zero counterfactual reach', []
        if any(w < 0 for w in weights):
            raise ValueError('Invalid opponent root group/probabilities/reach')
        # alternate = cfv / (total / 2**top) - sum(max(0, av - v)).
        terms = []
        for _, _, v, av in path:
            (nv, kv), (na, ka) = _dyadic(v), _dyadic(av)
            (iv, ia), kk = _scaled([(nv, kv), (na, ka)])
            terms.append((max(0, ia-iv), kk))
        gift, kg = _scaled(terms) if terms else ([0], 0)
        gift = sum(gift)
        nf, kf = _dyadic(cfv)
        num = (nf << (top+kg))-gift*total*(1 << kf)
        den = (total << (kf+kg))
        reach = _dyadic(rows[0][3])
        if not 0 <= reach[0] <= (1 << reach[1]):
            raise ValueError('Invalid opponent root group/probabilities/reach')
        out.append((info, [(row[0], w/total) for row, w in zip(rows, weights)], num/den, reach))
    out.sort(key=lambda g: g[0])
    if len({g[0] for g in out}) != len(out):
        raise ValueError('Root infosets must be nonempty and unique')
    return None, out


def cap_carried(current, carried, max_histories):
    """At most ``max_histories`` retained histories: whole root groups, the
    largest opponent reach first (ties by infoset), so the turn's setup
    (records, coverage, belief prior: each per retained history) stays
    bounded. Dropped groups' states can return as fresh sampled roots.
    Returns (current, carried, histories dropped)."""
    total = sum(len(g[1]) for g in carried)
    if max_histories is None or total <= max_histories:
        return current, carried, 0
    kept, used = set(), 0
    for g in sorted(carried, key=lambda g: (-g[3][0] / (1 << g[3][1]), g[0])):
        if used + len(g[1]) <= max_histories:
            kept.add(g[0])
            used += len(g[1])
    carried = [g for g in carried if g[0] in kept]
    rows = {h for g in carried for h, _ in g[1]}
    return [h for h in current if h in rows], carried, total - used


def resolve_alphas(reaches):
    """C.3 resolve_distribution(...).alpha as floats, for groups whose
    opponent sequence reaches are the given dyadic (n, k) pairs."""
    count = len(reaches)
    ints, _ = _scaled(reaches)
    total = sum(ints)
    if not total:
        return [1/count]*count
    return [(r*count+total)/(2*count*total) for r in ints]


def carry_root_specs_reference(rows_by_group):
    """The Fraction construction carry_root_specs reproduces (tests, audit)."""
    from analysis.obscuro_resolve import GiftTerm, ReachGift
    F = Fraction
    rows_by_group = [(info, sorted(rows), cfv, path) for info, rows, cfv, path in rows_by_group]
    weights = [[F(c)*F(u) for _, c, u, _ in rows] for _, rows, _, _ in rows_by_group]
    if any(not sum(w, F(0)) for w in weights):
        return 'Opponent root has zero counterfactual reach', [], []
    groups, specs = [], []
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
    return None, groups, specs


ROOT_SAMPLING = ('carry', 'carry-weighted', 'fresh')
ROOT_GADGETS = ('resolve-maxmargin', 'kl')


def _kl_summary(kl, weights):
    """Telemetry: how far the opponent moved the root distribution from p."""
    import math
    lam, prior = kl
    divergence = sum(q*math.log(q/p) for q, p in zip(weights, prior) if q > 0 and p > 0)
    return dict(lam=lam, roots=len(prior), kl_nats=divergence,
                max_q=max(weights, default=0.0),
                effective_roots=1/sum(q*q for q in weights) if weights else 0.0)


class IncrementalChessSession:
    """root_sampling: 'carry' is the paper's C.1 (retained subtree topped up to
    min_roots uniform states); 'fresh' draws ``fresh`` (FreshRootConfig) new
    states every decision and inherits no root from the previous search.
    root_gadget: 'resolve-maxmargin' is the paper's root; 'kl' is the KL soft
    gadget max_σ min_q E_q[v_J(σ)] + λ·KL(q‖p) with λ = kl_lambda (native
    tree only). The defaults are the paper's."""
    def __init__(self, *, evaluator, max_nodes=10000, k=2, seed=0, min_roots=256, workers=1,
                 root_sampling='carry', fresh=None, root_gadget='resolve-maxmargin', kl_lambda=0.15,
                 max_carry_histories=None):
        if (not callable(evaluator) or type(max_nodes) is not int or max_nodes < 2
                or type(k) is not int or k < 1 or type(seed) is not int
                or type(min_roots) is not int or min_roots < 1
                or type(workers) is not int or workers not in (1, 3)):
            raise ValueError('Explicit evaluator and positive search bounds required')
        if root_sampling not in ROOT_SAMPLING or root_gadget not in ROOT_GADGETS:
            raise ValueError('Unknown root sampling %r or root gadget %r' % (root_sampling, root_gadget))
        if root_gadget == 'kl' and not (isinstance(kl_lambda, (int, float)) and 0 < kl_lambda < float('inf')):
            raise ValueError('KL gadget lambda must be positive and finite')
        self.root_sampling, self.root_gadget = root_sampling, root_gadget
        self.fresh = fresh if fresh is not None else FreshRootConfig()
        if not isinstance(self.fresh, FreshRootConfig):
            raise ValueError('fresh must be a FreshRootConfig')
        self.kl_lambda = float(kl_lambda)
        if max_carry_histories is not None and (type(max_carry_histories) is not int or max_carry_histories < 0):
            raise ValueError('max_carry_histories must be a non-negative integer or None')
        self.max_carry_histories = max_carry_histories   # None: keep every retained history
        self._priors = {}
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
            if old is not None and self.root_sampling in ('carry', 'carry-weighted'):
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
        reaches = None
        if self.root_sampling == 'fresh':
            possible = getattr(belief, 'size', None) or len(belief.histories)
            sampled, priors = sample_fresh_roots(belief, rng, self.fresh)
            reaches = scaled_reaches(priors)
        elif hasattr(belief, 'sample_roots'):  # one representative per key already
            possible = belief.size
            need = max(0, min(self.min_roots, possible)-len(current))
            if self.root_sampling == 'carry-weighted' and getattr(belief, 'weights', None) is not None:
                # Model picks which states; reach stays 1 (paper C.1).
                sampled, _ = belief.sample_roots_weighted(rng, need, [records[h] for h in current])
            else:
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
        self._priors = {}
        for i, original in enumerate(sampled):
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
            if reaches is not None:
                self._priors[info[1]] = priors[i]
            groups.append(RootGroup(info[1], (h,), ((h, Fraction(1)),), alternate,
                Fraction(1) if reaches is None else Fraction(reaches[i]), ('C.1 new singleton: leaf/previous-search expectation minimum' if old is not None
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
        if not tree.plain:
            self._apply_gadget(tree, dict(zip(tree.group_keys(), tree.root_weights())))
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

    def _belief_group_prior(self, belief, old_tree, carried, new_infos, sampled):
        """KL prior p(J) for carry-weighted + KL: every root group, retained
        or new, gets the opponent-model mass of the belief states it holds.
        The model stays outside the search; it only sets this prior. Groups
        whose states fell out of the belief get the smallest positive mass.
        None (resolve prior) while the belief is uniform."""
        masses = getattr(belief, 'group_masses', None)
        if masses is None or getattr(belief, 'weights', None) is None:
            return None
        from analysis.obscuro_state_belief import _successor_record
        groups = []
        for _, chance, _, _ in carried:
            rows = old_tree.records_of([h for h, _ in chance])
            groups.append([_successor_record('#', r[0], (), tuple(r[1])) for r in rows if r is not None])
        groups.extend([record] for record in sampled)
        mass = masses(groups)
        if mass is None:
            return None
        positive = [m for m in mass if m > 0]
        if not positive:
            return None
        floor = min(positive)
        keys = [g[0] for g in carried] + list(new_infos)
        self._coverage.update(belief_prior_groups=len(keys), belief_prior_unmatched=len(mass)-len(positive))
        return {k: (m if m > 0 else floor) for k, m in zip(keys, mass)}

    def _apply_gadget(self, tree, resolve_prior):
        """Switch the tree's root to the KL gadget when configured. Its prior
        p(J) is the fresh sample's belief prior, else (carried groups) the
        C.3 resolve distribution the paper's gadget weights roots by."""
        if self.root_gadget != 'kl':
            return
        keys = tree.group_keys()
        prior = [self._priors[k] if k in self._priors else resolve_prior[k] for k in keys]
        tree.set_kl_gadget(self.kl_lambda, prior)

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
            kl = tree.kl_gadget()
            if kl is not None:
                # The KL root has no exit option: purify like Resolve (top action).
                pmax, mode = Fraction(1), 'kl'
            else:
                pmax = max(_simplex(('exit', 'play'), (1-float(e), float(e)))['play'] for e in enters)
                mode = 'maxmargin' if pmax == 0 else 'resolve' if pmax == 1 else 'blend'
            post, stable, top, kept, play, legal, move = purify(
                current, set(labels), timed, Fraction(str(budget_seconds)), pmax == 0, legal_actions, seed)
            trace = dict(mode=mode, proposal=move, committed=move, pmax=str(pmax), top=top,
                         stable=sorted(stable), play={a: str(p) for a, p in play.items()},
                         policy={a: str(p) for a, p in current.items()}, iterations=len(timed))
            if kl is not None:
                trace.update(kl_gadget=_kl_summary(kl, tree.root_weights()))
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
            root_sampling=self.root_sampling, root_gadget=self.root_gadget,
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
        total_started = time.monotonic()
        started = time.monotonic_ns()
        seed = self.seed+self.turn
        rng = random.Random(seed)
        (old_tree, old_engine), self._carry = self._carry, None
        our = _infoset(0, belief.current_private)
        perspective = belief.perspective
        reset = None
        marks = [('start', time.monotonic())]
        try:
            if self.root_sampling == 'fresh':
                # Nothing inherited: no retained subtree, only fresh roots.
                current, rows_by_group = [], []
            else:
                current, active, rows_by_group, _ = old_tree.retain(old_engine, our, self.k, False)
            marks.append(('retain', time.monotonic()))
        except ValueError as error:
            # Incomplete old opponent group: like a zero-reach failure, keep the
            # previous value and build this turn from fresh singleton roots.
            reset, current, rows_by_group = str(error), [], []
        if not reset:
            reset_zero, carried = carry_root_specs(rows_by_group)
            if reset_zero:
                reset, current, carried = reset_zero, [], []
        else:
            carried = []
        if os.environ.get('OBSCURO_CARRY_CHECK') == '1' and rows_by_group:
            ref_reset, ref_groups, ref_specs = carry_root_specs_reference(rows_by_group)
            fast = [(i, c) for i, c, _, _ in carried]
            if (ref_reset is None) == bool(reset) or (ref_reset is None and (
                    fast != ref_specs or [a for _, _, a, _ in carried] != [float(g.alternate_us) for g in ref_groups])):
                raise AssertionError('carry_root_specs differs from the Fraction reference')
        current, carried, carry_cut = cap_carried(current, carried, self.max_carry_histories)
        marks.append(('retain_groups', time.monotonic()))
        from analysis.obscuro_state_belief import _successor_record
        represented = [_successor_record('#', r[0], (), tuple(r[1]))
                       for r in old_tree.records_of(current) if r is not None]
        possible = belief.size
        # C.1: the subgame must hold min(min_roots, |P|) distinct states.
        # Count the states the retained histories cover, not the histories:
        # duplicates would otherwise leave possible states out of the solve.
        marks.append(('records', time.monotonic()))
        covered = belief.represented_count(represented)
        marks.append(('covered', time.monotonic()))
        self._priors = {}
        weighted_topup = 0
        if self.root_sampling == 'fresh':
            sampled, priors = sample_fresh_roots(belief, rng, self.fresh)
            new_reaches = [_dyadic(r) for r in scaled_reaches(priors)]
        elif self.root_sampling == 'carry-weighted' and getattr(belief, 'weights', None) is not None:
            # The model picks WHICH states top up the tree; every new root keeps
            # the paper's reach 1, so Resolve/Maxmargin's guarantee is unchanged.
            need = max(0, min(self.min_roots, possible)-covered)
            sampled, _ = belief.sample_roots_weighted(rng, need, represented)
            priors, new_reaches = None, [(1, 0)]*len(sampled)
            weighted_topup = len(sampled)
        else:
            need = max(0, min(self.min_roots, possible)-covered)
            sampled = belief.sample_roots(rng, need, represented)
            priors, new_reaches = None, [(1, 0)]*len(sampled)
        marks.append(('sample', time.monotonic()))
        self._coverage = dict(retained_histories=len(current), retained_records=len(represented),
                              covered_states=covered, carry_cut_histories=carry_cut)
        if self.root_sampling == 'carry-weighted':
            self._coverage.update(weighted_topup=weighted_topup)
        new_roots, new_infos = [], []
        for i, original in enumerate(sampled):
            record = _singleton(original)
            value = Fraction(self.evaluator(record.board(), perspective))
            if not -1 <= value <= 1:
                raise ValueError('Root evaluator must be bounded')
            info = tuple(_infoset(p, record.private[p]) for p in (0, 1))
            alternate = new_root_alternate_us(value, self.previous_value)
            new_infos.append(info[1])
            if priors is not None:
                self._priors[info[1]] = priors[i]
            new_roots.append((record.fen, list(record.positions),
                              [(e.kind, e.value) for e in record.private[0].events],
                              [(e.kind, e.value) for e in record.private[1].events],
                              float(value), info[0], info[1], float(alternate)))
        if not carried and not new_roots:
            raise ValueError('No current roots were retained or sampled')
        if not all(new_infos) or len(set(new_infos) | {g[0] for g in carried}) != len(carried)+len(new_infos):
            raise ValueError('Root infosets must be nonempty and unique')
        marks.append(('new_roots', time.monotonic()))
        # C.3 resolve distribution: retained reaches, 1 for each new singleton.
        alphas = resolve_alphas([g[3] for g in carried]+new_reaches)
        marks.append(('resolve', time.monotonic()))
        retained_specs = [(info, chance, alternate, a) for (info, chance, alternate, _), a in zip(carried, alphas)]
        new_specs = [spec+(a,) for spec, a in zip(new_roots, alphas[len(carried):])]
        import fow_rust
        state = random.Random(seed).getstate()[1]
        engine = fow_rust.EqEngine(list(state[:624]), state[624])
        select = random.Random(seed+7919).getstate()[1]
        tree = old_tree.next_turn(old_engine, engine, retained_specs, new_specs, perspective,
                                  self.max_nodes, list(select[:624]), select[624])
        marks.append(('copy', time.monotonic()))
        retained = tree.node_count-len(new_specs)
        resolve_prior = dict([(g[0], a) for g, a in zip(retained_specs, alphas)]
                             + [(spec[6], spec[-1]) for spec in new_specs])
        if self.root_sampling == 'carry-weighted' and self.root_gadget == 'kl':
            belief_prior = self._belief_group_prior(belief, old_tree, carried, new_infos, sampled)
            if belief_prior is not None:
                self._priors = belief_prior
        marks.append(('belief_prior', time.monotonic()))
        self._apply_gadget(tree, resolve_prior)
        marks.append(('next_turn', time.monotonic()))
        del old_tree, old_engine
        marks.append(('free_old', time.monotonic()))
        if tree.node_count > self.max_nodes:
            raise ResourceLimit('Retained model exceeds search bound; no histories were discarded')
        tree.expand_initial(engine, our, self._native_evaluators()[0])
        marks.append(('expand_initial', time.monotonic()))
        setup_seconds = (time.monotonic_ns()-started)/10**9
        phases = dict(prepare=time.monotonic()-total_started)
        # Telemetry: seconds per carryover setup step.
        phases.update(('prep_'+name, t-marks[i][1]) for i, (name, t) in enumerate(marks[1:]))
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
        if self.root_gadget == 'kl' and shared is not None and not (
                use_tree and os.environ.get('OBSCURO_NATIVE_AUDIT') != '1'):
            raise ValueError('The KL root gadget is implemented in the native tree only')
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
