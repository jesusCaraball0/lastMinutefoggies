"""Bridge between NativeGrowingSearch and the Rust search tree (fow_rust.ObscuroTree).

``build_tree`` exports a freshly initialized search (topology, records,
infoset indices, root optimizer state, New set) to Rust. The Rust tree then
runs the whole concurrent search (one solver, two Stockfish expanders, no GIL)
on the same EqEngine. ``apply_log`` replays its publications into the Python
search exactly as ``publish_expansion`` would have recorded them, so snapshot,
commit, evaluation and carryover code run unchanged afterwards.
"""
from __future__ import annotations

from fractions import Fraction

from analysis.obscuro_chess_game import _GAME_OVER
from analysis.obscuro_kluss import Edge, HistoryNode
from analysis.obscuro_reuse import PrivateEvent, PrivateHistory
from analysis.obscuro_state_belief import _successor_record

try:
    from fow_rust import ObscuroTree, ObscuroSfEvaluator
except ImportError:  # older wheel
    ObscuroTree = ObscuroSfEvaluator = None

_ROLE = {'leaf': 0, 'terminal': 1, 'us': 2, 'opponent': 3, 'chance': 4}


def available():
    return ObscuroTree is not None


def _ext(private, kind, value):
    # Trusted append without the incremental hash state (rebuilt lazily if a
    # later caller needs the infoset ID of this history).
    new = object.__new__(PrivateHistory)
    object.__setattr__(new, 'events', private.events + (PrivateEvent(kind, value),))
    return new


def evaluator_for(chess_evaluator):
    """A native evaluator with the same binary, network and fallback policy."""
    network = getattr(chess_evaluator, 'network', None)
    return ObscuroSfEvaluator(str(chess_evaluator.path),
                              evalfile=str(network) if network is not None else None,
                              material_fallback=getattr(chess_evaluator, 'fallback', 'error') == 'material')


def build_tree(native, perspective, rng):
    """Export ``native`` (before its first solver iteration of this search)."""
    if native.strict:
        raise ValueError('The native tree replaces only the non-strict live path')
    if native._stats or (native._root_stats is not None and native._root_stats.visits):
        raise ValueError('Export expects fresh expansion statistics')
    hist = list(native.nodes)
    index = {h: i for i, h in enumerate(hist)}
    if any(h not in native.node_ids for h in hist):
        raise ValueError('Every modeled history must be compiled before export')
    nodes, payloads = [], []
    records = native.records
    for h in hist:
        n = native.nodes[h]
        parent = native._parents.get(h)
        slot = 0
        if parent is not None:
            p = native.nodes[parent]
            action = native._edge_info[h][0]
            if p.role == 'chance':
                slot = next(i for i, e in enumerate(p.edges) if e.child == h)
            else:
                pa = 0 if p.role == 'us' else 1
                slot = native.actions[(pa, p.infosets[pa])].index(action)
        if n.role == 'leaf':
            actor = native.boundary_actors[h]
        elif n.role in ('us', 'opponent'):
            actor = 0 if n.role == 'us' else 1
        else:
            actor = 0
        iset = native.infosets[(actor, n.infosets[actor])] if n.role in ('leaf', 'us', 'opponent') else 0
        children, probs = [], []
        if n.role == 'chance':
            children = [index[e.child] for e in n.edges]
            probs = [float(e.probability) for e in n.edges]
        elif n.role in ('us', 'opponent'):
            by_action = {e.action: e.child for e in n.edges}
            children = [index[by_action[a]] for a in native.actions[(actor, n.infosets[actor])]]
        nodes.append((-1 if parent is None else index[parent], slot, _ROLE[n.role], actor,
                      native.node_ids[h], iset, children, probs, n.infosets[0], n.infosets[1]))
        if n.role == 'leaf' and h in records:
            r = records[h]
            payloads.append((index[h], r.fen, list(r.positions),
                             [(e.kind, e.value) for e in r.private[0].events],
                             [(e.kind, e.value) for e in r.private[1].events]))
    infosets = [(p, s, i) for (p, s), i in native.infosets.items()]
    labels = [(native.infosets[k], list(v)) for k, v in native.actions.items()]
    new = [index[h] for h in native.new]
    frontier = [index[h] for h in native.frontier]
    if native.plain:
        groups, plain_weights = [], [float(w) for w in native._plain_weights]
        rm = ([], [], [], [])
        margins = []
    else:
        groups = [(g.infoset, [(index[h], p) for h, p in chance], alt, alpha)
                  for g, chance, alt, alpha in zip(native.groups, native._fchance,
                                                   native._falternate, native._falpha)]
        plain_weights = []
        roots = native._roots
        rm = ([tuple(x) for x in roots.r.tolist()], [tuple(x) for x in roots.last.tolist()],
              roots.mm_r.tolist(), roots.mm_last.tolist())
        margins = list(getattr(native, '_last_margins', []))
    state = rng.getstate()[1]
    tree = ObscuroTree(nodes, payloads, infosets, labels, new, frontier, list(native.roots),
                       native.plain, plain_weights, groups, rm[0], rm[1], rm[2], rm[3], margins,
                       native.iteration, perspective, native.max_nodes,
                       list(state[:624]), state[624])
    return tree, hist


def apply_log(native, tree, hist, perspective):
    """Replay Rust publications into ``native`` (non-strict publish_expansion)."""
    for p, s, i in tree.take_infosets():
        native.infosets[(p, s)] = i
    def place(parent_index, i, child):
        hist.append(child)
    _replay(native, ((parent, first, kids) for parent, first, kids in tree.take_log()),
            lambda i: hist[i], place, perspective)
    from analysis.obscuro_growing import _NewSet
    native.new = _NewSet((hist[i] for i in tree.new_list()), native._parents)
    sync_roots(native, tree)


def sync_roots(native, tree):
    """Copy solver iteration count and root optimizer state back to Python."""
    native.iteration = tree.iteration
    native.last_values = tree.last_values
    if not native.plain:
        import numpy as np
        r, last, mm_r, mm_last, margins = tree.root_state()
        native._roots.r, native._roots.last = np.array(r, dtype=float), np.array(last, dtype=float)
        native._roots.mm_r, native._roots.mm_last = np.array(mm_r, dtype=float), np.array(mm_last, dtype=float)
        native._last_margins = margins
    native._fpolicy = None
    native._cache = None


def _replay(native, entries, name, place, perspective):
    records = native.records
    nodes, evidence, boundary = native.nodes, native.evidence, native.boundary_actors
    for parent_index, first, kids in entries:
        history = name(parent_index)
        parent, record = nodes[history], records[history]
        actor = boundary[history]
        key = (actor, parent.infosets[actor])
        edges = []
        prefix = history + '/'
        for i, (action, fen, placement, turn, rights, key_ep, ow, ob, value, cactor, i0, i1) in enumerate(kids):
            private = list(record.private)
            private[actor] = _ext(private[actor], 'own_action', action)
            obs = (ow, ob) if perspective else (ob, ow)
            private[0] = _ext(private[0], 'observation', obs[0])
            private[1] = _ext(private[1], 'observation', obs[1])
            if cactor < 0:
                private = [_ext(q, 'observation', _GAME_OVER) for q in private]
            child = prefix + action
            private = tuple(private)
            records[child] = _successor_record(child, fen, private,
                                               record.positions + ((placement, turn, rights, key_ep),))
            terminal = cactor < 0
            nodes[child] = HistoryNode(child, fen, (i0, i1), 'terminal' if terminal else 'leaf',
                                       value_us=Fraction(str(value)))
            evidence[child] = private
            native._fvalue[child] = value
            native.node_ids[child] = first + i
            native._parents[child] = history
            native._edge_info[child] = (action, None)
            native.active.add(child)
            if not terminal:
                boundary[child] = cactor
            place(parent_index, i, child)
            edges.append(Edge(action, child))
        native.actions[key] = tuple(e.action for e in edges)
        nodes[history] = HistoryNode(parent.history, parent.state, parent.infosets,
                                     'us' if actor == 0 else 'opponent', tuple(edges), None)
        del boundary[history]
        native._fvalue.pop(history, None)
        native.revision += 1


def retain(native, tree, hist, our_info, k, perspective):
    """Native IncrementalChessSession._retain for a fast-committed search.

    Returns (nodes, evidence, policies, boundary, records, groups, current) for
    the retained subtree, replaying only the publications on its paths."""
    from analysis.obscuro_native_adapter import _simplex
    from analysis.obscuro_resolve import GiftTerm, ReachGift, RootGroup, UndefinedBlueprintValue
    try:
        current, active, groups, entries = tree.retain(native.engine, our_info, k)
    except ValueError:
        raise
    if not current:
        return {}, {}, {}, {}, {}, [], []
    for p, s, i in tree.take_infosets():
        native.infosets[(p, s)] = i
    names = dict(enumerate(hist))
    def place(parent_index, i, child):
        names[first_child[parent_index] + i] = child
    first_child = {parent: fc for parent, fc, _ in entries}
    _replay(native, (entry for _, _, entry in entries), names.__getitem__, place, perspective)
    keep = [names[i] for i in active]
    nodes = {h: native.nodes[h] for h in keep}
    evidence = {h: native.evidence[h] for h in keep}
    records = {h: native.records[h] for h in keep}
    boundary = {h: native.boundary_actors[h] for h in keep if nodes[h].role == 'leaf'}
    policies = {}
    for h, n in nodes.items():
        if n.role in ('us', 'opponent'):
            p = 0 if n.role == 'us' else 1
            key = (p, n.infosets[p])
            if key not in policies:
                labels = native.actions[key]
                policies[key] = _simplex(labels, tree.strategy_with(native.engine, native.infosets[key], len(labels)))
    F = Fraction
    profile_id = 'native-tree-%s' % native.iteration
    out = []
    for info, rows, cfv, path in sorted(groups):
        rows = sorted((names[h], c, u, o) for h, c, u, o in rows)
        normalizer = sum((F(c)*F(u) for _, c, u, _ in rows), F(0))
        if not normalizer:
            raise UndefinedBlueprintValue('Opponent root has zero counterfactual reach')
        histories = tuple(h for h, *_ in rows)
        terms = tuple(GiftTerm(j, a, F(v), F(av), max(F(0), F(av)-F(v))) for j, a, v, av in path)
        gift = ReachGift(profile_id, histories, terms)
        chance = tuple((h, F(c)*F(u)/normalizer) for h, c, u, _ in rows)
        out.append(RootGroup(info, histories, chance, F(cfv)/normalizer-sum((t.contribution_us for t in terms), F(0)),
                             F(rows[0][3]), 'retained old partial-profile conditional value minus reach gift (native)',
                             gift))
    return nodes, evidence, policies, boundary, records, out, sorted(names[h] for h in current)
