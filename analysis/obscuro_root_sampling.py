"""Fresh root sampling: each decision searches a new sample of the belief.

Obscuro (C.1) keeps the previous search's retained subtree and tops it up with
uniformly sampled states until the subgame holds ``min_roots`` states. The
alternative here, from another team's arena results, carries nothing over:
every decision draws ``weighted + uniform`` fresh states, ``weighted`` of them
in proportion to the belief's weights and ``uniform`` uniformly from the rest,
and gives each one a prior weight so the sample stands for the whole belief.

Prior weights use the balance heuristic for the two-part proposal: a state s
with belief probability b(s) = w(s) / W, among N states, gets

    prior(s) ∝ b(s) / (n_w * b(s) + n_u / N)

normalised over the sample. With a uniform belief every prior is equal. When
the belief holds no more states than the sample, every state is taken with its
exact belief probability.

Belief weights are optional: a belief exposes them as ``weights`` (one
nonnegative float per state index, or None for uniform). No belief sets them
yet; the opponent model will.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FreshRootConfig:
    weighted: int = 64
    uniform: int = 64

    def __post_init__(self):
        if (type(self.weighted) is not int or type(self.uniform) is not int
                or self.weighted < 0 or self.uniform < 0 or self.weighted + self.uniform < 1):
            raise ValueError('Fresh root counts must be nonnegative integers with a positive total')

    @property
    def total(self):
        return self.weighted + self.uniform


def belief_weights(belief):
    """The belief's per-state weights as a list of floats, or None (uniform)."""
    weights = getattr(belief, 'weights', None)
    if weights is None:
        return None
    weights = [float(w) for w in weights]
    if len(weights) != belief_size(belief):
        raise ValueError('Belief weights must give one weight per state')
    if any(not math.isfinite(w) or w < 0 for w in weights) or not sum(weights) > 0:
        raise ValueError('Belief weights must be finite, nonnegative and not all zero')
    if len(set(weights)) == 1:
        return None
    return weights


def belief_size(belief):
    size = getattr(belief, 'size', None)
    return size if size is not None else len(belief.histories)


def _record_at(belief):
    """index -> record, in the belief's own state order."""
    if hasattr(belief, 'record'):
        return belief.record
    if hasattr(belief, 'state_keys'):
        order = sorted(zip(belief.state_keys, belief.histories), key=lambda kv: kv[0])
        return lambda i: order[i][1]
    histories = sorted(belief.histories, key=lambda h: h.history)
    return lambda i: histories[i]


def _weighted_without_replacement(rng, weights, k):
    """Efraimidis-Spirakis: the k largest u**(1/w) keys (zero weights never chosen)."""
    keyed = []
    for i, w in enumerate(weights):
        if w > 0:
            keyed.append((math.log(1.0 - rng.random()) / w, i))
    keyed.sort(reverse=True)
    return [i for _, i in keyed[:k]]


def sample_indices(rng, size, config, weights=None):
    """(indices, priors) for one decision; priors sum to 1.

    Uniform beliefs take one ``rng.sample`` draw of ``config.total`` indices,
    so the draw is the same as the uniform C.1 supplementation of that many
    roots for the same rng.
    """
    if size < 1:
        raise ValueError('Cannot sample roots from an empty belief')
    if size <= config.total:
        indices = list(range(size))
        if weights is None:
            return indices, [1.0 / size] * size
        total = sum(weights)
        return indices, [w / total for w in weights]
    if weights is None:
        indices = rng.sample(range(size), config.total)
        return indices, [1.0 / len(indices)] * len(indices)
    chosen = _weighted_without_replacement(rng, weights, config.weighted)
    taken = set(chosen)
    rest = size - len(taken)
    want = min(config.total - len(chosen), rest)
    # Uniform draw from the states not already chosen, by rank.
    skip = sorted(taken)
    for j in sorted(rng.sample(range(rest), want)):
        for e in skip:
            if e <= j:
                j += 1
            else:
                break
        chosen.append(j)
    total = sum(weights)
    n_w, n_u = config.weighted, config.uniform
    raw = []
    for i in chosen:
        b = weights[i] / total
        raw.append(b / (n_w * b + n_u / size))
    norm = sum(raw)
    if not norm > 0:
        raise ValueError('Fresh sample has no belief mass')
    return chosen, [r / norm for r in raw]


def sample_topup_indices(rng, size, need, excluded, weights):
    """Carry-weighted C.1 top-up: (indices, priors) for ``need`` states not in
    ``excluded``, half drawn by belief weight and half uniformly (the fresh
    64+64 rule on the states the retained tree does not cover). Priors are the
    same balance-heuristic reweighting as fresh roots, over this draw."""
    if need <= 0:
        return [], []
    skip = set(excluded)
    available = [i for i in range(size) if i not in skip]
    if not available:
        return [], []
    sub = [weights[i] for i in available]
    if not sum(sub) > 0:
        sub = [1.0] * len(available)
    take = min(need, len(available))
    config = FreshRootConfig(take // 2 + take % 2, take // 2)
    picked, priors = sample_indices(rng, len(available), config, sub)
    return [available[j] for j in picked], priors


def sample_fresh_roots(belief, rng, config):
    """(records, priors) drawn from the belief, nothing inherited."""
    size = belief_size(belief)
    indices, priors = sample_indices(rng, size, config, belief_weights(belief))
    at = _record_at(belief)
    return [at(i) for i in indices], priors


def scaled_reaches(priors):
    """Priors as C.3 opponent sequence reaches in (0, 1]: the largest is 1, so a
    uniform sample gives every new root reach 1, exactly as C.1 does."""
    top = max(priors)
    return [p / top for p in priors]


def add_root_arguments(parser, *, sampling='carry', gadget='resolve-maxmargin'):
    """CLI flags shared by the Obscuro drivers."""
    parser.add_argument('--root-sampling', choices=('carry', 'carry-weighted', 'fresh'), default=sampling,
                        help="carry: paper C.1 (retained subtree + uniform top-up to --min-roots); "
                             "carry-weighted: the same, but half the top-up is drawn by belief weight "
                             "(reach stays 1) and, with the KL gadget, every root group's KL prior is "
                             "its belief mass; "
                             "fresh: new roots every move, nothing inherited (default: %(default)s)")
    parser.add_argument('--fresh-weighted', type=int, default=64,
                        help='fresh roots drawn by belief weight (default: %(default)s)')
    parser.add_argument('--fresh-uniform', type=int, default=64,
                        help='fresh roots drawn uniformly (default: %(default)s)')
    parser.add_argument('--root-gadget', choices=('resolve-maxmargin', 'kl'), default=gadget,
                        help='resolve-maxmargin: paper root; kl: KL soft gadget (default: %(default)s)')
    parser.add_argument('--kl-lambda', type=float, default=0.15,
                        help='KL gadget price per nat, in evaluator units (default: %(default)s)')


def session_root_kwargs(args):
    return dict(root_sampling=args.root_sampling,
                fresh=FreshRootConfig(args.fresh_weighted, args.fresh_uniform),
                root_gadget=args.root_gadget, kl_lambda=args.kl_lambda)
