"""P6 bounded reference last-iterate purification; no live/native move wiring.

Times are elapsed wall-clock seconds supplied by a caller, never iteration
counts. Every controller iteration must be timestamped so gaps cannot hide
temporary support disappearance. Only the exact Maxmargin endpoint may mix.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
import random

from analysis.obscuro_maxmargin import GadgetSearch, SearchStep, continuation_fingerprint


def _seconds(value):
    # Explicit exact units: no ambiguous nanoseconds, nonfinite floats or bools.
    if type(value) is not int and not isinstance(value, Fraction):
        raise ValueError("Elapsed/budget seconds must be exact integers or Fractions")
    if value < 0:
        raise ValueError("Elapsed seconds cannot be negative")
    return Fraction(value)


@dataclass(frozen=True)
class TimedStep:
    step: SearchStep
    elapsed_seconds: Fraction

    def __post_init__(self):
        if not isinstance(self.step, SearchStep):
            raise ValueError("A controller SearchStep is required")
        object.__setattr__(self, 'elapsed_seconds', _seconds(self.elapsed_seconds))


@dataclass(frozen=True)
class CommitTrace:
    game_id: str
    iteration: int
    policy_id: str
    root_infoset: str
    mode: str
    pmax: Fraction
    budget_seconds: Fraction
    cutoff_seconds: Fraction
    search_elapsed_seconds: Fraction
    final_pass_overrun_seconds: Fraction
    post_half_iterations: tuple
    raw_policy: tuple
    stable_actions: tuple
    top_action: str
    excluded_actions: tuple
    play_policy: tuple
    legal_actions: tuple
    seed: int
    proposal: str
    committed: str


def commit_last(search, continuation, root_infoset, timed_steps, *, budget_seconds,
                legal_actions, seed, current_histories=None, allow_final_overrun=False, max_final_overrun_passes=1):
    """Purify and sample the latest controller policy, returning an audit trace.

    The explicit shared object must be the controller's context. Timed receipts
    must contain every recorded step in order and by identity, not copies of
    standalone/stale receipts. By default the root is the entire frontier infoset. A broader KLUSS
    game requires explicit complete ``current_histories`` identifying the
    actual private infoset within the active game. Illegal positive support is
    rejected before sampling; there is no veto, fallback or renormalization.
    """
    budget = _seconds(budget_seconds)
    if budget <= 0 or type(seed) is not int:
        raise ValueError("Positive budget seconds and an integer seed are required")
    if (not isinstance(search, GadgetSearch) or continuation is not search.continuation
            or continuation_fingerprint(continuation) != search.game_id):
        raise ValueError("Commit requires the matching controller/shared game context")
    timed = tuple(timed_steps)
    if (not search.history or len(timed) != len(search.history)
            or any(not isinstance(t, TimedStep) or t.step is not s
                   for t, s in zip(timed, search.history))):
        raise ValueError("Timestamp every controller step in order, including the last iterate")
    if type(allow_final_overrun) is not bool:
        raise ValueError("Explicit boolean final-pass overrun policy required")
    if type(max_final_overrun_passes) is not int or max_final_overrun_passes < 1:
        raise ValueError("Positive explicit final-refinement pass bound required")
    late = [i for i, t in enumerate(timed) if t.elapsed_seconds > budget]
    permitted = list(range(len(timed)-len(late), len(timed)))
    if (any(a.elapsed_seconds > b.elapsed_seconds for a, b in zip(timed, timed[1:]))
            or (late and (not allow_final_overrun or len(late) > max_final_overrun_passes or late != permitted))):
        raise ValueError("Wall seconds must be ordered and within the elapsed budget (except an explicit final-pass overrun)")
    from analysis.obscuro_growing_commit import GrowingGadgetSearch
    growing = isinstance(search, GrowingGadgetSearch)
    valid_history = search.valid_history() if growing else all(
        s.transition.game_id == search.game_id for s in search.history)
    last = search.history[-1]
    if (last.policy is not search.current_policy or not valid_history):
        raise ValueError("Stale current policy or cross-game transition")
    nodes = continuation.snapshot.forest.by_id()
    frontier = tuple(h for g in continuation.groups for h in g.histories)
    current = frontier if current_histories is None else tuple(current_histories)
    active = continuation.snapshot.forest.descendants(frontier)
    members = {h for h in active if nodes[h].infosets[0] == root_infoset}
    boundary = search.partial.boundary_map() if growing else {}
    if (not isinstance(root_infoset, str) or not current
            or len(set(current)) != len(current) or set(current) != members
            or any(nodes[h].role != 'us' and not (nodes[h].role == 'leaf' and boundary.get(h) == 0)
                   for h in current)):
        raise ValueError("Commit root must be the complete shared current player infoset")
    expanded = [h for h in current if nodes[h].role == 'us']
    if not expanded:
        raise ValueError("Current infoset needs an expanded decision before commit")
    actions = {edge.action for edge in nodes[expanded[0]].edges}
    if any({edge.action for edge in nodes[h].edges} != actions for h in expanded):
        raise ValueError("Root infoset has inconsistent action identities")
    policies = []
    for t in timed:
        policy = t.step.policy.policy_map().get((0, root_infoset), {})
        if (set(policy) != actions or any(p < 0 or p > 1 for p in policy.values())
                or sum(policy.values()) != 1):
            raise ValueError("Every root policy needs exact action coverage and probability mass")
        policies.append(policy)
    current = policies[-1]
    ordered = sorted(actions, key=lambda a: (-current[a], a))
    top = ordered[0]  # Lexicographic action identity breaks exact ties.
    post = [i for i, t in enumerate(timed) if t.elapsed_seconds > budget/2]
    stable = {a for a in actions if post and all(policies[i][a] > 0 for i in post)}
    mixing = last.transition.pmax == 0
    retained = [top]
    if mixing:
        retained += [a for a in ordered if a != top and a in stable and current[a] > 0][:2]
    play = {a: current[a] if a in retained else Fraction(0) for a in sorted(actions)}
    play[top] += sum(current[a] for a in actions if a not in retained)
    legal = tuple(legal_actions)
    if (not legal or any(not isinstance(a, str) or not a for a in legal)
            or len(set(legal)) != len(legal)
            or any(p > 0 and a not in legal for a, p in play.items())):
        raise ValueError("Purified positive support must be legal; no post-hoc move veto is allowed")
    # Integer tickets sample exact rational probabilities without float cutoffs.
    denominator = 1
    for p in play.values():
        denominator = denominator * p.denominator // gcd(denominator, p.denominator)
    ticket = random.Random(seed).randrange(denominator)
    proposal = None
    for a, p in play.items():
        ticket -= p.numerator * (denominator // p.denominator)
        if ticket < 0:
            proposal = a
            break
    assert proposal is not None and proposal in legal
    return CommitTrace(search.game_id, last.iteration, last.policy.fingerprint(), root_infoset,
                       last.transition.mode, last.transition.pmax, budget, budget/2, timed[-1].elapsed_seconds,
                       max(Fraction(0), timed[-1].elapsed_seconds-budget),
                       tuple(timed[i].step.iteration for i in post),
                       tuple(sorted(current.items())), tuple(sorted(stable)), top,
                       tuple(sorted(actions-set(retained))), tuple(play.items()),
                       tuple(sorted(legal)), seed, proposal, proposal)


@dataclass(frozen=True)
class RecordedStep:
    """Lightweight per-iteration record for the live hot path: elapsed wall
    seconds and the root infoset's positive-support action set. Stability (C.8)
    only depends on support membership after half the budget, so the full
    exact continuation policy is not materialized every iteration."""
    elapsed_seconds: Fraction
    support: frozenset

    def __post_init__(self):
        object.__setattr__(self, 'elapsed_seconds', _seconds(self.elapsed_seconds))
        object.__setattr__(self, 'support', frozenset(self.support))


def purify(current, actions, recorded, budget, mixing, legal_actions, seed):
    """C.8 purification core shared by commit_recorded and the native fast
    commit: top action, plus up to two stable mixed actions when Maxmargin
    mixes (pmax == 0); excluded mass moves to the top action; seeded sample."""
    ordered = sorted(actions, key=lambda a: (-current[a], a))
    top = ordered[0]
    post = [i for i, t in enumerate(recorded) if t.elapsed_seconds > budget/2]
    stable = {a for a in actions if post and all(a in recorded[i].support for i in post)}
    retained = [top]
    if mixing:
        retained += [a for a in ordered if a != top and a in stable and current[a] > 0][:2]
    play = {a: current[a] if a in retained else Fraction(0) for a in sorted(actions)}
    play[top] += sum(current[a] for a in actions if a not in retained)
    legal = tuple(legal_actions)
    if (not legal or len(set(legal)) != len(legal)
            or any(p > 0 and a not in legal for a, p in play.items())):
        raise ValueError("Purified positive support must be legal; no post-hoc move veto is allowed")
    denominator = 1
    for p in play.values():
        denominator = denominator * p.denominator // gcd(denominator, p.denominator)
    ticket = random.Random(seed).randrange(denominator)
    proposal = None
    for a, p in play.items():
        ticket -= p.numerator * (denominator // p.denominator)
        if ticket < 0:
            proposal = a
            break
    assert proposal is not None and proposal in legal
    return post, stable, top, retained, play, legal, proposal


def commit_recorded(search, continuation, root_infoset, recorded, *, budget_seconds,
                    legal_actions, seed, current_histories=None, allow_final_overrun=False,
                    max_final_overrun_passes=1):
    """C.8 purification with the same rules as commit_last, from recorded supports.

    ``search`` must hold exactly one validated step: the final iterate, built
    from the same native state as ``recorded[-1]``. Its exact root policy and
    pmax drive purification; earlier iterations contribute only support sets.
    """
    budget = _seconds(budget_seconds)
    if budget <= 0 or type(seed) is not int:
        raise ValueError("Positive budget seconds and an integer seed are required")
    if (not isinstance(search, GadgetSearch) or continuation is not search.continuation
            or continuation_fingerprint(continuation) != search.game_id):
        raise ValueError("Commit requires the matching controller/shared game context")
    recorded = tuple(recorded)
    if not recorded or not search.history or any(not isinstance(r, RecordedStep) for r in recorded):
        raise ValueError("Record every solver iteration, including the last iterate")
    if type(allow_final_overrun) is not bool or type(max_final_overrun_passes) is not int or max_final_overrun_passes < 1:
        raise ValueError("Explicit final-pass overrun policy required")
    late = [i for i, t in enumerate(recorded) if t.elapsed_seconds > budget]
    permitted = list(range(len(recorded)-len(late), len(recorded)))
    if (any(a.elapsed_seconds > b.elapsed_seconds for a, b in zip(recorded, recorded[1:]))
            or (late and (not allow_final_overrun or len(late) > max_final_overrun_passes or late != permitted))):
        raise ValueError("Wall seconds must be ordered and within the elapsed budget (except an explicit final-pass overrun)")
    last = search.history[-1]
    if last.policy is not search.current_policy:
        raise ValueError("Stale current policy")
    from analysis.obscuro_growing_commit import GrowingGadgetSearch
    growing = isinstance(search, GrowingGadgetSearch)
    nodes = continuation.snapshot.forest.by_id()
    frontier = tuple(h for g in continuation.groups for h in g.histories)
    current_h = frontier if current_histories is None else tuple(current_histories)
    active = continuation.snapshot.forest.descendants(frontier)
    members = {h for h in active if nodes[h].infosets[0] == root_infoset}
    boundary = search.partial.boundary_map() if growing else {}
    if (not isinstance(root_infoset, str) or not current_h
            or len(set(current_h)) != len(current_h) or set(current_h) != members
            or any(nodes[h].role != 'us' and not (nodes[h].role == 'leaf' and boundary.get(h) == 0)
                   for h in current_h)):
        raise ValueError("Commit root must be the complete shared current player infoset")
    expanded = [h for h in current_h if nodes[h].role == 'us']
    if not expanded:
        raise ValueError("Current infoset needs an expanded decision before commit")
    actions = {edge.action for edge in nodes[expanded[0]].edges}
    if any({edge.action for edge in nodes[h].edges} != actions for h in expanded):
        raise ValueError("Root infoset has inconsistent action identities")
    current = last.policy.policy_map().get((0, root_infoset), {})
    if (set(current) != actions or any(p < 0 or p > 1 for p in current.values())
            or sum(current.values()) != 1):
        raise ValueError("Root policy needs exact action coverage and probability mass")
    if {a for a, p in current.items() if p > 0} != recorded[-1].support or any(not r.support <= actions for r in recorded):
        raise ValueError("Recorded final support must match the validated final iterate")
    post, stable, top, retained, play, legal, proposal = purify(
        current, actions, recorded, budget, last.transition.pmax == 0, legal_actions, seed)
    return CommitTrace(search.game_id, len(recorded), last.policy.fingerprint(), root_infoset,
                       last.transition.mode, last.transition.pmax, budget, budget/2, recorded[-1].elapsed_seconds,
                       max(Fraction(0), recorded[-1].elapsed_seconds-budget),
                       tuple(i+1 for i in post),
                       tuple(sorted(current.items())), tuple(sorted(stable)), top,
                       tuple(sorted(actions-set(retained))), tuple(play.items()),
                       tuple(sorted(legal)), seed, proposal, proposal)
