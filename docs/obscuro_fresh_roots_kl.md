# Fresh root sampling and the KL soft root gadget

Two root-search changes taken from another team's arena results (their deck,
"Search at the root", slides 12–13). Both are **off by default**: every driver
still runs the paper's C.1 carryover and Resolve/Maxmargin root unless the
flags below are given. No arena version has been built with them yet.

| Their ablation (one setting switched off in their v35, ~2,000 games per arm) | Elo |
| --- | ---: |
| Fresh 128 roots → inheritance back on | −87 |
| KL gadget at λ = 0.15 → Resolve/Maxmargin (free choice) | −115 |
| KL gadget → plain expectation (no choice) | −66 |

## Flags

`bots/obscuro_native/tournament.py` and `bots/obscuro_native/arena.py`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--root-sampling carry\|fresh` | `carry` | `carry`: paper C.1 (retained subtree, topped up to `--min-roots` uniform states). `fresh`: a new sample every move, nothing inherited |
| `--fresh-weighted N` | 64 | fresh roots drawn by belief weight |
| `--fresh-uniform N` | 64 | fresh roots drawn uniformly from the rest |
| `--root-gadget resolve-maxmargin\|kl` | `resolve-maxmargin` | root gadget |
| `--kl-lambda X` | 0.15 | KL price per nat, in evaluator units (our values are `tanh(cp/600)` in [−1, 1]) |

Their configuration is `--root-sampling fresh --root-gadget kl`.
In Python: `IncrementalChessSession(..., root_sampling='fresh',
fresh=FreshRootConfig(64, 64), root_gadget='kl', kl_lambda=0.15)`.

## Fresh root sampling (`analysis/obscuro_root_sampling.py`)

Each decision draws `weighted + uniform` distinct states: `weighted` by belief
weight without replacement (Efraimidis–Spirakis), then `uniform` uniformly from
the states not yet chosen. Each sampled state gets a prior so the sample stands
for the whole belief (balance heuristic for the two-part proposal):

    prior(s) ∝ b(s) / (n_w · b(s) + n_u / N),   b(s) = w(s) / W

normalised over the sample. With a uniform belief every prior is 1/128 and the
draw is a single `rng.sample` of 128 indices. A belief with ≤ 128 states is taken
whole with its exact probabilities.

**Belief weights.** A belief exposes them as an optional `weights` attribute
(one nonnegative float per state index). Neither belief class sets it today, so
the weighted half is currently uniform; the opponent model only has to set
`weights` (and keep it aligned through `advance`) to switch it on.

**No inheritance.** On a carried turn the next tree is built from the new roots
only (`next_turn` with no retained groups); the previous tree is not walked
(`retain` is skipped). The previous-search value is still kept for the C.1
alternates, which only the Resolve/Maxmargin gadget uses. Each fresh root is a
singleton opponent infoset with the paper's perfect-information assumption,
exactly as C.1 treats newly sampled roots.

With the Resolve/Maxmargin gadget, the priors become the new roots' C.3 opponent
sequence reaches (scaled so the largest is 1; uniform priors give every root
reach 1, as before), so the resolve distribution α is half prior, half uniform.

## KL soft gadget (`vendor/misty/fow_rust/src/obscuro_tree.rs`, `KlGadget`)

The root solves

    max_σ min_q  E_q[v_J(σ)] + λ · KL(q ‖ p)

over root infosets J. For a fixed σ the inner minimum has the closed form
`q(J) ∝ p(J) · exp(−(v_J − v_min)/λ)`, with v_J our value at J. Each solver
iteration uses q from the previous iteration's per-root values (the same values
the Resolve/Maxmargin regret matchers read) as the root reach for our pass.
Because the inner problem is strongly convex, q is the unique best response, and
our CFR player is no-regret against the concave function f(σ) = min_q(...),
whose gradient at σ is E_{q*(σ)}[∇v_J]. λ → 0 is the free choice of
Resolve/Maxmargin, λ → ∞ is plain expectation under p.

- **Prior p.** With fresh sampling, the belief priors above. With carryover
  (`--root-sampling carry --root-gadget kl`), the C.3 resolve distribution α the
  paper's gadget already weights roots by; that combination is supported but is
  not what the other team ran.
- **Decision.** No exit option, so purification is Resolve's: the top action
  (no Maxmargin mixing). Telemetry `mode` is `kl`, and the trace carries
  `kl_gadget` with λ, KL(q‖p) in nats, max q and the effective number of roots.
- **Expansion selection** (C.4) at the root reads the opponent's per-root values
  and q.
- **Native tree only.** `OBSCURO_NATIVE_TREE=0`, `--workers 1` and
  `OBSCURO_NATIVE_AUDIT=1` raise instead of silently using the old gadget.
- **λ units.** Their λ = 0.15 is in their value units; if they used [0, 1]
  win probability rather than [−1, 1], the equivalent here is about 0.3. Worth
  a sweep.

## Tests

`analysis/test_obscuro_root_sampling.py`: sampling (uniform draw, small belief,
configurable split, zero-weight states, the reweighted sample's estimate of a
belief expectation over 200 draws) and native searches (fresh + KL over a game,
q equal to the closed form from the last per-root values, sign of the opponent
values against `root_debug`, λ limits, carry + KL and fresh + Resolve, default
unchanged). Full `analysis/test_obscuro*.py`: 378 passed. Rust: 9 passed.

## Match

`experiments/obscuro/rosters/fresh-kl-vs-carry-resolve.json`: tournament driver
against itself, 1 s search, 180+2. Results are recorded below as they come in.
