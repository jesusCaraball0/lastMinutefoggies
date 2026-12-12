# Final report outline: lastminutefoggies

Detailed outline for the Multi-Agent Learning final report. It follows the course
template's sections in order. Every number is copied from a doc in this repo; the
source is named next to it so it can be checked and cited. **TODO** marks facts
the repo does not record (fill in before submitting). Keep the template's rule in
mind throughout: claim an improvement only where a matched comparison supports it.

Main sources: `docs/EXPERIMENT_HISTORY.md` (supervised), `docs/RL_EXPERIMENT_HISTORY.md`
(RL, Misty, search research; stage numbers below are its sections),
`docs/OBSCURO_MISTY_EXPERIMENT_LOG.md`, `jesus_improvements.md`, `akshat_improvements.md`,
`docs/obscuro_*.md` (parity stages), `OPTIMIZATIONS.md` (systems),
`docs/OPPONENT_MODEL_TRAINING.md` (transformer), `docs/BELIEF_TREE_PLAN.md` (belief rewrite).

---

## Title, authors

- Bot name: **lastminutefoggies** (arena team name).
- Authors: Jesus Caraballo, Akshat (**TODO**: full name).

## Abstract (4–6 sentences)

- Strategy: a reimplementation of **Obscuro** (Zhang and Sandholm, arXiv 2506.01242v2)
  for the course's fog-of-war chess. It keeps an exact (capped) belief over every
  board consistent with our observations, and runs knowledge-limited subgame solving
  (predictive CFR+, one-sided growing tree, Stockfish 14 depth-1 leaves) over 256
  sampled root boards. Tree reuse carries the search between moves, and the move is
  purified before playing.
- Main changes relative to Obscuro:
  - a **transformer opponent model** (10 layers, smolgen) that weights each belief
    board by how likely the opponent's observed play is on it;
  - a **KL root gadget** whose prior is each root group's model belief mass;
  - systems work that took search from **1.4k to ~1M nodes per 5 s move**;
  - a **history-tree belief** that cut belief memory 4× and on-clock belief time ~9×.
- Results:
  - Final arena version (arena v9): **35 W / 1 D / 22 L (61%)** so far, rating **1730**
    (from 1705). **TODO**: final rank and rating at the deadline.
  - Locally, the belief rewrite beat our previous upload **14–6** (+147 Elo, 95% CI
    −12 to +416).
- Lesson: in this game, **belief quality and robust timing mattered more than raw
  search or model accuracy**. Months of end-to-end RL never beat a search engine with
  a good belief; most of our remaining losses are pieces lost to unseen defenders.

## 1. Introduction

- **The game:** course fog-of-war chess. Each player sees only the squares its own
  pieces can reach. There's no check rule: the game is won by capturing the king.
- **Competition setting** (course README):
  - 180+2 clock; one persistent process per bot; `ready` within 15 s; sandboxed
    arena with 2 CPUs and 4 GiB.
  - Elo with K=8 per team across all versions; matchmaking favours similar Elo; each
    pair plays both colours.
- **The central challenge:**
  - The hidden state is a distribution over *histories*, not a guessed board.
  - Strategy fusion makes per-board perfect-information search wrong.
  - Belief size can explode (hundreds of thousands of boards), and everything,
    belief updates included, runs on the game clock.
- **Our objectives over time:** first a strong learned policy (Oct–Nov), then a strong
  search engine (Misty, Nov), then faithful Obscuro parity (Dec 3–6), then
  improvements on top (Dec 7–11). Goal stated in RL stage 80: "a demonstrably
  stronger leaderboard agent".
- **Contributions** (one bullet each, each pointing to its section):
  1. An extensive negative and diagnostic record for end-to-end learning
     (supervised + PPO + PSRO). See §3.3, §6.
  2. A paper-faithful Obscuro reimplementation with independent reference oracles
     (an audit of Misty against the paper, six small exact "reference" solvers that
     act as ground truth for each component, 150+ tests, then native integration).
     See §2, §3.1.
  3. Systems engineering: about 600× more search per move, made to work inside the
     arena's gVisor sandbox. See §3.2.
  4. A learned opponent model fused into the belief and the root gadget. See §3.2.
  5. A belief representation and time management that removed arena time losses.
     See §3.2, §5.
- **Findings preview:** see the Abstract's lesson.

## 2. Background and relationship to Obscuro

- **Obscuro** (Zhang and Sandholm, paper v2, `docs/papers/obscuro_paper.pdf`).
  Reported results: about 1.07M search nodes per move on a 6-core i5, 85.1% against
  the authors' earlier engine (ZS21), and superhuman play against humans.

### 2.1 Obscuro's components in plain terms (write this as its own subsection)

The report must not assume the reader knows the paper's appendix labels. Explain each
component in one or two sentences, and only use the paper's name after explaining it.

| Component (paper name, appendix) | What it does, in plain terms |
|---|---|
| **Belief / compatible positions** (§3, App. A) | The set of every full board that agrees with everything we have seen and every move we made. Our own move is applied to each board; then every possible opponent reply is applied and boards that contradict the new view are removed. |
| **Root sampling** (§3.1) | The search can't handle hundreds of thousands of boards, so each move it searches up to 256 of them ("roots"). |
| **Subgame solving / KLUSS: knowledge-limited unfrozen subgame solving** (§3.1, App. B.2, C.6) | Instead of solving the whole game, the bot builds a small game around the current moment: the sampled boards, plus the other boards the opponent could confuse them with, two "knowledge steps" out. It then re-solves that small game for an equilibrium strategy, allowing nearby earlier decisions to change ("unfrozen"). |
| **Tree reuse / carryover** (App. C.1) | The part of last move's search tree that is still consistent with the new observation is kept and re-solved, rather than starting from scratch. New sampled boards are added as fresh roots. |
| **Root gadgets: Resolve and Maxmargin** (App. C.2–C.3) | Safety devices at the top of the small game. They let the opponent "opt out" at each root group and take the value it was getting under our previous strategy, so the re-solved strategy can't become more exploitable than the old one. Resolve weights roots by how likely the opponent was to reach them; Maxmargin maximises the worst-case improvement. The paper blends the two continuously. |
| **Reach gifts** (App. C.2) | Credit for the opponent's past mistakes: if the opponent previously played worse than equilibrium, the safety constraint is loosened by that amount, so we can exploit it. |
| **Predictive CFR+ (PCFR+)** | The equilibrium-finding algorithm: repeated self-play passes over the small game that adjust each decision's probabilities by its accumulated regret. |
| **Growing-tree CFR (GT-CFR), one-sided** (§3.3, App. C.4) | The small game isn't built in full. It starts shallow and is grown while solving: worker threads keep expanding promising leaves (chosen half uniformly, half by a PUCT-style score), while the solver keeps iterating on the tree as it grows. |
| **Leaf evaluation** (App. C.5) | Unexpanded leaves are scored by Stockfish 14 at depth 1 on that full board, converted to a value in [−1, 1] with tanh(centipawns / 600). |
| **Parallelism** (§3.4) | One solver thread plus two expander threads share the tree. |
| **Purification / commit** (App. C.7–C.8) | The solved strategy is a probability distribution. Before playing, the bot keeps the top move plus at most two moves that stayed stable during the search, moves the rest of the probability onto the top move, and samples from that. |

### 2.2 How we reproduced it: the stages (spell these out; never write "P3" alone)

Our internal labels P0–P7 (Jesus) and K1–K4 (Akshat) only appear in repo docs. In the
report, describe each stage by what it did; give the label at most in parentheses for
cross-reference with the repo.

| Stage | What it was, in plain terms | Outcome |
|---|---|---|
| Audit (P0) | Mapped every component of the paper to Misty's code, and recorded which parts were missing, partial or wrong. Froze the baseline code and its test results (642 of 645 upstream tests pass; 2 known failures). | Found: the knowledge-limited scope and tree reuse needed structural work; Misty had tree reuse switched off; gifts, gadget blending and purification didn't match the paper. |
| Exact reference solver (P1) | A small, independent, exact solver for toy games (exact fractions, linear programming), used as ground truth to check every later piece. | 25 tests: known game values, best responses, information constraints. |
| Knowledge-limited subgame construction (P2) | Reference code that builds the small game: which histories to include, two knowledge steps out, and how to top up roots by sampling. | 27 tests. |
| Tree reuse and frozen previous strategies (P3) | Keeping last move's histories that still fit the new observation, freezing the previous strategy as a "blueprint" separate from the solver's working state, and mapping old tree nodes to new ones. | 22 tests; reused and cold solves of the same game agree. Two defects found and fixed by review. |
| Reach gifts and the Resolve gadget (P4) | Reference computation of the opponent's past-mistake credit and of the Resolve safety device, checked by solving the gadget game exactly. | 24 tests. |
| Maxmargin and the blend between gadgets (P5) | The Maxmargin safety device and the paper's continuous blend between Resolve and Maxmargin. | 26 tests. |
| Purification and commit (P6) | Reference code for turning the solved strategy into the played move (top move plus at most two stable moves). | 26 tests; 150 reference tests in total across the six reference stages above. |
| Native integration (P7) | Wiring all of the above into the real Rust/Python engine for course chess, fixing the native failures the audit found, and running full games. | Full games run; the paper-configured engine first managed only about 2,000 nodes per move, which motivated the systems work (§3.2). |
| Akshat's track (K1–K4) | Baseline and solver checks (legal moves, visibility, belief filtering, the PCFR+ update); scoped solving with pruning of zero-probability branches; growing-tree expansion and Stockfish leaf evaluation; the solver/expander threading. | Pruning variant vs original Misty: 55.2% over 300 games (borderline). Native Rust belief. |

Mention that the paper's appendix letters (C.1, C.5, …) can be cited as references,
but each must come with the plain-terms description above the first time it appears.

### 2.3 What Misty already had from Obscuro, and what we added

Source: our audit of Misty v1.6 against the paper (`docs/obscuro_parity.md`, "Paper-to-code
audit matrix" and "What the actual native v1.6 profile does").

| Obscuro component | What Misty v1.6 already had | What we had to fix or add |
|---|---|---|
| Belief over boards | Enumerates every board consistent with what it has seen, capped at 500,000; past the cap it is silently approximate | Memory-budget cap with heaviest-first + uniform subsampling, exact replay and repair when the belief empties, explicit "exact vs approximate" status; later the history-tree belief and scoring each query once per move |
| Root sampling | 32 boards sampled uniformly per move | Paper's minimum of 256 roots: keep every compatible board from last move's tree first, then top up (Misty capped instead of topping up). Later: half the top-up drawn by our opponent model, half uniform |
| Knowledge-limited subgame (KLUSS) | Present with two knowledge steps, but the cutoff was one step too wide, and the scope only limited which leaves were expanded, not what the solver optimised | Paper's strict cutoff, and scope enforced in solving as well as expansion |
| Tree reuse between moves | Code existed but was **switched off** in the shipped settings; it capped carried roots and mixed old and new solver state | Turned on and rebuilt: explicit old-to-new node mapping, the previous strategy frozen as a separate "blueprint", solver state reset by explicit rules; native incremental tree in Rust |
| Previous values per opponent information set | Approximated per board; one history's value could overwrite another's | Aggregated per opponent information set, as the paper does |
| Reach gifts | **Missing** (the code left it as a TODO and subtracted one global margin) | Implemented per information set; the native scale then turned out about 8× too small and was fixed |
| Resolve gadget | Approximate: a per-board "follow or exit" helper rather than the paper's root game; the root-probability formula was right | Paper's Resolve root game, checked by exact solving |
| Maxmargin + blend | Approximate: put all weight on the single worst board, with an optional hard switch | Paper's Maxmargin root game and the continuous blend between the two gadgets |
| Solver (PCFR+) and growing tree (GT-CFR) | Present: PCFR+ updates, tree growth with a PUCT-style score, about 2,000 expansions per move | Kept; checked against the reference solver. Then the systems work took search from about 2,000 to over a million nodes per move (one solver + two expander threads, in-process Stockfish, memory work) |
| Leaf evaluation | An evaluator existed | Stockfish 14 at depth 1, converted with tanh(centipawns / 600), per the paper |
| Purification / commit | Renormalised instead of moving dropped probability to the top move; by default played a single move; hand-written safety guards (material guard, catastrophe pruning, severity boost) could override the solver's move | Paper's rule (top move plus up to two stable moves, mass moved to the top move), driven by the gadget's actual state, no hand-written overrides |
| Time management | Fixed iteration budgets | Tournament driver: per-move budget from the clock, learned overrun, emergency reserve |

Not in Obscuro at all, added on top: the opponent-model transformer, the KL root gadget
that uses belief-mass priors, carry-weighted root sampling, opponent-time prefetch,
and the belief speed work (§3.2, §3.4).
- **Misty** (github.com/brianhliou/misty, commit `5ba2c31`): an open-source FoW engine
  with a Rust belief tracker and search tree. **Our Obscuro is built on Misty's
  code:** `vendor/misty/` is the editable engine (GPL-3.0-or-later license kept), and
  `bots/misty/` adapts it to the course protocol.
- **Public JS Obscuro** (`opowell/obscuro-chess` @ `008841f`): benchmarked, not used.
  Misty beat it 15/16 at 500 ms (RL stage 125).
- **Another team's arena results** (their slides, "Search at the root"; cite as
  personal communication or slides, **TODO**: exact source):
  - Ablations at about 2,000 games per arm: fresh 128 roots worth +87 Elo over
    inheritance; KL gadget (λ=0.15) +115 over Resolve/Maxmargin and +66 over plain
    expectation (`docs/obscuro_fresh_roots_kl.md`).
  - Their oracle test: a better belief is worth +120 to +300 Elo vs +22 for 2× think
    time. This motivated the opponent model (`docs/OPPONENT_MODEL_TRAINING.md`).
- **Other literature consulted** (RL stages 46, 80, 81): ReBeL, DeepNash, Ataraxos
  (Stratego), PSRO, Leela Chess Zero (transformer + smolgen), the Muon optimizer.
- **Statement for the template:**
  - The final bot **is based on Obscuro**, reimplemented on top of Misty's engine.
  - Retained from Misty: the Rust belief/tree skeleton, the protocol adapter, the
    native PCFR+ solver core.
  - Built by us:
    - the exact reference solvers for each component (§2.2) and the fixes they
      exposed in the native code (the reach-gift credit was about 8× too small; tree
      reuse counted repeated histories instead of distinct positions; the first move
      was not searched the paper's way; purification renormalised instead of moving
      the dropped probability onto the top move);
    - the native incremental tree and carryover in Rust;
    - in-process Stockfish;
    - belief sampling, repair and capping;
    - the tournament driver and time management;
    - the opponent model;
    - the carry-weighted + KL-with-belief-prior root;
    - the history-tree belief.
  - Paper ambiguities and our resolutions (`docs/obscuro_paper_decisions.md`): how
    leaves are scored, how much of the old tree to keep between moves, how the final
    move is sampled after purification, and how to search the very first move.

## 3. Bot design and methodology

### 3.1 Architecture and decision pipeline

Suggested figure: a pipeline diagram (wire → tracker → belief → opponent model →
root sampling and gadget → GT-CFR search → purification → move), with the prefetch
running on the opponent's time.

Per move (`bots/obscuro_native/tournament.py`):
1. **Read the arena's view** (64-char observation) and the clock. The view after our
   move arrives only together with the opponent's reply.
2. **Belief update** (`analysis/obscuro_state_belief.py`, Rust `course_belief.rs`):
   - The belief holds every board consistent with all our observations and own moves.
     Castling, en passant, repetition and 50-move state count, because the history
     matters.
   - Our move is applied to each board. Then every legal opponent move is applied,
     and boards that contradict the new view are filtered out.
   - **Opponent model weighting:** a child board's log weight is the parent's plus
     log π(opponent move | parent). Only the heaviest 256 parents are scored; the rest
     get uniform odds. π = 0.98·softmax + 0.02/|legal| (floor).
   - **Cap:** about 467k boards, from a memory budget. On overflow it keeps the
     heaviest half of a probe-sized subset plus a uniform draw. If the belief empties,
     it tries exact replay from the last exact anchor, then sampled re-derivation, then
     particle repair.
3. **Root sampling** (`analysis/obscuro_incremental_live.py`):
   - The retained subtree from the last move (tree reuse: the part still consistent with the new observation) is topped up to 256 roots.
     Half of the top-up is drawn by model weight, half uniformly ("carry-weighted").
   - Carryover is capped at 5,000 retained histories.
4. **Root gadget:** KL gadget (λ=0.15). Its prior for each root group is that group's
   summed belief mass under the model.
5. **Search:** Rust `ObscuroTree`, one solver and two expanders, PCFR+, GT-CFR
   expansion, SF14 depth-1 MultiPV leaves (in-process). The budget is
   `min(5.5 s, clock/20 + 0.8·inc)` minus belief time and learned overrun. A 15 s
   emergency reserve triggers instant fallback moves.
6. **Commit:** purification (keep the top move plus at most two
   moves that stayed stable during search, move the rest of the probability onto the
   top move, then sample). Then the **prefetch** runs on the
   opponent's time:
   - it scores the opponent's 512 heaviest next queries, in place, with no belief copy;
   - it pre-applies our move ("filter instead of recompute").
- **Information access:** the bot only uses its own observations, own moves and its
  clock. Full boards appear only offline, as labels (training, audits). State this
  explicitly.
- Optional pseudocode box for one move.

### 3.2 Key design choices and contributions

Each subsection below follows the same pattern: what was there before, how the new
version works, why it should help, how it interacts with the rest of the bot, its
trade-offs, and the evidence. All matches are 180+2, colour-paired, one game at a
time, unless stated otherwise. Scores are from the first-named bot's side.

#### 3.2.1 Belief: exact when it fits, sampled and repaired when it doesn't

**Before.** Misty tracks every board consistent with what it has seen, but caps the
set at 500,000. Past the cap it keeps a uniform random subset and carries on, with
nothing marking the belief as no longer exact. Its belief updates also ran in Python
at first. Updating 1.4k boards to 30k took 51 s (15 s with a fast path), and 22.7k
to 381k took 235 s.

**How it works now.** The belief is a native Rust structure (Akshat's port), so the
same two updates take 0.02 s and 0.26 s. The cap is set from a memory budget
(about 467k boards). The belief knows whether it is exact or sampled. When a step
would overflow, it first probes how much the step will grow on 256 random parents,
then advances only a subset of parents sized to fill the cap. With the opponent
model, that subset is the heaviest half by model weight plus a uniform draw from the
rest. If a sampled belief later contradicts an observation and empties, recovery
goes in three steps, each with its own time limit:

1. Exact replay from the last exact belief (2 s).
2. Sampled re-derivation (2 s).
3. Repair: the kept boards are edited to match what is visible now, with hidden
   pieces moved or swapped to fit.

**Why it should help.** Every later component works from the belief: root sampling,
the subgame, the KL prior and the opponent model. If the belief loses the true board
or stalls the clock, nothing downstream can make up for it.

**Interactions.** The cap is the main interaction. The bigger the belief, the more
boards the opponent model must score, the larger the prefetch, and the more memory
competes with the search tree under the arena's 4 GiB limit.

**Trade-offs.** Exactness against memory and time. A sampled belief can drop the
true board. Repaired boards are only approximately consistent with the game's
history.

**Evidence.**
- Before the cap logic, the exact belief passed 3.27M boards (3.5 GB) in 2 of 4
  games against Misty, and both were forfeits. With sampling, replays of all those
  match games at 20k–100k caps survived on 31 of 32 sides.
- Bounded steps fixed a game lost on time at ply 39.
- Resampling at the cap recovered 2 of 3 recorded stalls (exact replay had taken
  20 s, 262 s and over 186 s) in 2–20 s.
- Repair took mid-game belief breakdowns from 4 of 20 sides to 0 of 20 on the 10
  biggest-belief games, and the slowest belief step from 60 s to 5 s.
- Keeping the heaviest boards at the cap: a uniform subset had dropped the true
  board in 2 of the 38 fog-capture positions in §3.2.4.

#### 3.2.2 Making Obscuro's pieces match the paper

**Before.** Misty's version of each Obscuro component was approximate, switched off
or missing (table in §2.3).

**How it works now.** Each component was rewritten against an exact reference solver
(§2.2), and the full matches then exposed further native bugs:

- **Reach gifts were about 8× too small.** The credit for the opponent's past
  mistakes was taken at an earlier decision point without dividing by that point's
  reach. In the inspected position, the opponent's "opt-out" value after a blunder
  stayed near +0.9 instead of about 0.47, which made most safety margins badly
  negative. The credit is now normalised.
- **Tree reuse counted histories instead of distinct boards.** Top-up sampling
  thought the old tree covered more than it did. In one case only 2,282 of 3,601
  possible boards were in the solve, with no sampling to fill the gap.
- **The first move was not searched the paper's way.** It now uses the starting
  position as a one-leaf blueprint, with the same gadgets and purification.
- **Purification renormalised.** It now moves the dropped probability onto the top
  move: 0.6/0.3/0.1 with the last move unstable now gives the paper's 0.7/0.3, not
  2/3 and 1/3.
- **Logging could forfeit games.** Logging the belief's length built a record per
  board, about 190 s at 1.9M boards.
- **Misty's hand-written guards were removed.** Its final "catastrophe prune" turned
  a move with zero king risk into one with 100% risk. Fresh searches in 11
  historical positions all found the safe move, and the prune replaced it with the
  losing one every time. The cause: king-losing boards carried zero "material
  severity", so the material filter preferred them.

**Why it should help.** The paper's safety guarantees (the re-solved strategy is no
more exploitable than the previous one) only hold if the gadgets, gifts and
purification are what the paper says.

**Interactions.** Gifts and coverage feed the root gadget. Purification sits between
the solver and the played move. Removing the guards means the solver's move is
always the one that is played.

**Trade-offs.** Without the guards there is no backstop against an obvious material
blunder. We chose the paper's no-veto rule (§3.2.9).

**Evidence.** Before these fixes: 3-0-1 against Misty in the first batch, plus 2
forfeits. After them: 9-1-2 against original Misty at 5 s per move (79.2%, 95% CI
59–99%), no failures, and 10-0 against a uniform random mover at 1 s per move.

#### 3.2.3 Systems: about 600× more search per move

**Before.** The paper-configured engine in Python with exact fractions managed 1,369
nodes per 5 s move. Misty itself stopped at 2,000 expansions per move.

**How it works now.**

| Stage | Nodes per 5 s move |
|---|---:|
| Starting point (Python, exact fractions) | 1,369 |
| 14 Python fixes: floats on the hot path (exact only at commit), one-parse child construction, releasing Python's global lock during native passes, a lean Stockfish client, vectorised root optimisers, native conditional values (with a leaf-value bug fix), the solver thread owning the tree | 31,849 |
| Search tree in Rust + native carryover + dense solver pass | 408,118 |
| Node memory 2.1 KB → 0.5 KB, cap 1.5M nodes | 1.0–1.5M (Mac) |
| Expander fed between solver half-passes, faster carryover setup | 0.97–1.21M (Mac) |
| Arena-like sandbox (gVisor, 2 CPUs), before | 342k |
| + one pipe write per Stockfish query, Stockfish clock patch | 377–410k |
| + Stockfish in-process, syscall-free clock | **834k** |
| Paper (6-core desktop) | 1,070,552 |

**Why it should help.** GT-CFR converges with iterations, and its tree grows with
expansions. At 1–30k nodes the solver could not look past the first couple of plies
(mean max depth 2.2 at baseline, 8.0 after the Python fixes, 10–12 in Rust).

**Interactions.** Node memory competes with the belief and the opponent model for
the 4 GiB limit. Faster carryover setup matters because it is paid every turn before
search starts.

**Trade-offs.** A 1.5M node cap bounds memory, but long searches stop growing at
the cap. Two expanders, the paper's setting, beat one at 2 CPUs (813k vs 653k nodes,
+25% expansions) at the cost of fewer solver iterations (1,116 vs 2,162).

**Evidence.**
- v1–v4 (memory and node-cap work), 60 games, three at a time: 13.5–6.5, 8–12,
  8–12. Net zero, because under that load every version ran at about 400k nodes, so
  the larger cap rarely mattered. Throughput, not memory, was the limit.
- The arena log showed only about 117k nodes per move: slower cores plus the gVisor
  sandbox.
- Inside gVisor at 2 CPUs, v7 (in-process Stockfish) vs v4: 9.5–3.5 over 13 games
  (about 766k vs 350k nodes per move). Without gVisor the two were even, 9–11,
  which is the expected control.

#### 3.2.4 The transformer opponent model

**Before.** Every board in the belief was equally likely: the opponent was assumed to
pick uniformly among legal moves.

**How it works now.** The model predicts the opponent's move from what the opponent
could see. Its input is the opponent's own last 8 views and moves. Its output is a
probability for each (from-square, to-square) pair over the legal moves.

- **Architecture:** 64 square tokens, 10 layers, width 256, 8 heads, a learned
  attention bias (smolgen), and a bilinear from-to head. Black is mirrored, and the
  temperature is fitted (about 1.0).
- **Training data:** 210,850 arena games where at least one side was rated 1700+,
  about 13.7M decisions, split by game.
- **Deployment:** int8 ONNX on 2 threads, 24 MB.
- **Weighting:** each board's weight is multiplied by π(opponent's move) as the
  belief advances. Several histories reaching one board add.
- **Cost control:** only the 256 heaviest boards are scored. Every other board gets
  uniform odds, with a floor of 0.02.

**Why it should help.** Another team's oracle test showed that a better belief beats
more compute. Fog-of-war players move very non-uniformly, and attention links
distant squares in one layer.

**Interactions.** The model never runs inside the search. It only changes belief
weights, which feed root sampling, the KL prior (§3.2.5) and the cap's choice of
boards to keep.

**Trade-offs.** Scoring takes 0.6–1.2 s per 256 boards, and that comes out of the
search budget unless the prefetch hides it (§3.2.6). Memory: batches of 256 left
500–650 MB of peak memory, so batches are now 32 (same speed, about 0.5 GB less).

**Evidence.**
- **Prediction quality:**

  | Model | Test log-loss (nats/move) | Top-1 | Top-5 |
  |---|---:|---:|---:|
  | Uniform over legal moves | 3.351 | | |
  | big_v1 | 1.915 | 42.7% | 77.6% |
  | big_v3 (final) | 1.76 | 46% | 81% |

  int8 vs fp32: log-loss +0.004, and the top pick agrees 94.9% of the time.
- **Belief test** (4 replayed games, big_v1): the true board's weight rose a median
  10.5× over its uniform share. It was favoured at 86% of checkpoints and sat in the
  top 9% of boards on average. In beliefs over 64 boards, the true board was in the
  sampled roots 87% of the time vs 36% with uniform sampling.
- **Fog captures:** in 38 replayed positions where we lost a queen or rook to an
  unseen defender, the deployed bot repeated the losing capture 23 times and the
  model version 12. More search (depth 2–4 or 10 s) gave 19–24, so time did not fix
  it. The share of belief boards where the real recapture exists went 9→87%,
  24→88% and 43→98% in traced positions.
- **big_v3 vs big_v2:** 17.5/40, no detectable difference. We kept big_v3 for its
  better log-loss.

#### 3.2.5 Getting the model's weights into the search (three iterations)

**Before.** Obscuro samples roots uniformly, and its Resolve/Maxmargin gadgets give
every root equal reach. Belief weights never reach the solver.

**How it works now.** We tried three designs:

1. **Fresh roots + KL gadget.** Draw 256 new roots each move (half by weight, half
   uniform) and use a KL-regularised root gadget whose prior is the belief weight.
   This drops tree reuse.
2. **Carry-weighted.** Keep tree reuse and Resolve/Maxmargin, but draw half of the
   top-up roots by weight. Every root keeps reach 1, so the gadget's guarantee is
   unchanged.
3. **Final: carry-weighted + KL with belief-mass priors.** As in 2, but the gadget is
   KL (λ = 0.15), and each root group's prior is the summed model weight of the
   boards it holds. Groups whose boards have left the belief get the smallest
   positive mass (0 such groups in tests).

**Why it should help.** In design 2 the model only picked which boards filled the
top-up. That had no effect on 54% of moves (belief ≤ 256 boards) and none on 33%
(no top-up needed). Only a KL prior turns probabilities into search weight. In the
other team's ablation KL beat Resolve/Maxmargin by +115 Elo and plain expectation
by +66.

**Interactions.** Design 3 keeps tree reuse (§3.2.8 caps it), the 256-root target
and the model outside the search. It departs from the paper's gadget, so the
paper's exploitability guarantee no longer formally applies.

**Trade-offs.** We trade a worst-case guarantee for exploiting a realistic opponent.
The prior also forces scoring every move, even when the belief is small.

**Evidence.**
- **Design 1 vs deployed:** 10.5–9.5 (+17 Elo, CI −92 to +130) while searching 21%
  fewer nodes (689k vs 877k median).
- **An earlier "model" match was invalid:** 12–8, but the carry sampler ignored the
  weights, so it tested nothing. We now reject that configuration in code.
- **Design 3 is verified in play:** a checker plays 8 moves with the real model and
  fails unless every move after the first uses the KL gadget with one belief-mass
  prior per root group and none unmatched.
- **Model version in the arena:** the final v15 uses design 3 and went 35-1-22.

#### 3.2.6 Belief speed: probe first, score once, prefetch on the opponent's time

**Before.** Arena v7 (first model build, 52 games): 5.6% of our moves took over 10 s
(max 19.5 s), against 0.2% for v5. The 15 games with 3+ such moves scored 20%; the
other 37 scored 74%. Two games were lost on time with about 16 s left. Replaying one
such game (zebrbf27) showed why. From ply 44 the belief sat at about 350k of the
467k cap, and every opponent step overflowed:

- The full step ran only to report "limit", then the subsample ran it all again.
- The prefetch was skipped above 150k boards because it copied the belief, so none
  of the model's queries were cached.
- Where the prefetch did run, the opponent often replied first, because the queries
  came in board-index order.

**How it works now.**

- **(A) Probe-then-subsample:** above 1/8 of the cap, measure growth on 256 parents
  and subsample up front if the step would pass 0.9 of the cap.
- **(B) Score once:** scored queries are cached for the whole move, and scoring
  stops at the belief step's deadline (uniform odds for the rest).
- **(D) Prefetch in place, heaviest first:** right after our move, a background
  thread applies our move on the fly, without copying the belief. It groups the
  successors exactly as the real step will and scores the 512 heaviest groups first,
  while the opponent thinks.
- **Filter instead of recompute:** while the opponent thinks, we also apply our own
  move to every board. When the opponent's reply brings the view after our move, we
  only filter. This gives the same result as the step, because the step's merge
  doesn't depend on the view.

**Why it should help.** Belief time is taken off the search budget, so every second
saved is a second of search.

**Interactions.** The prefetch needs the opponent model and the history-tree storage
(§3.2.7). Without it, the prepared belief is a second full copy, up to about 1 GB at
the cap.

**Trade-offs.** Extra memory during the opponent's turn. If the opponent replies
instantly, the prefetch is cut short and the remaining boards get uniform odds.

**Evidence (zebrbf27 replay, same load).** On-clock belief time per slow turn:

| Ply | Before | After A + B + D |
|---:|---:|---:|
| 44 | 3.79 s | 1.07 s |
| 46 | 4.37 s | 1.79 s |
| 52 | 5.42 s | 2.39 s |

Over the whole game: 53.2 s → 25.6 s, then 20.9 s with the in-place prefetch. The
prefetch's top 512 covered 91% of the next step's queries on the v5 loss replays.
In a 50-ply game every model step was fully cached, and the search budget went from
about 4.2 s back to about 4.9 s. Filtering instead of recomputing took 13–14 of 36
own steps off the clock in the replay.

#### 3.2.7 History-tree belief storage

**Before.** Each board carried its full move history from the start, copied, and
repetition positions lived in an append-only global table of FEN text. That table
reached 3.7M entries by ply 75. Memory grew to about 2.1 GB even when the belief
shrank to 2,404 boards (ply 61), because nothing was freed.

**How it works now.** A board is a pointer into a shared tree of histories plus a
weight. Boards that share a past share the nodes. Over 344,939 boards at ply 43
there were only 20,880 distinct one-move-back parents and 522 eight-moves-back
ancestors, so sharing is very effective.

**Why it should help.** Less memory leaves more room for the search tree under the
4 GiB limit. It also makes a second, prepared copy of the belief cheap, which filter
instead of recompute needs.

**Interactions.** Every belief operation (step, filter, subsample, repair, opponent
queries) had to be rewritten on the tree. Differential tests check the tree against
the old storage.

**Trade-offs.** A large Rust rewrite one day before the deadline. Pointer chasing
replaces flat copies.

**Evidence.**

| Ply | Boards | Memory before | Memory after | Step before | Step after |
|---:|---:|---:|---:|---:|---:|
| 43 | ~347k | 575 MB | 298 MB | 0.39 s | 0.15 s |
| 49 | ~368k | 1,188 MB | 522 MB | 0.47 s | 0.22 s |
| 69 | ~361k | 1,974 MB | 524 MB | 0.50 s | 0.22 s |
| 75 | ~75k | 2,093 MB | 524 MB | 0.55 s | 0.34 s |

In full games, with beliefs over 100k boards, on-clock belief time per move (median /
max) was:

- **History tree:** 0.21 s / 1.5 s.
- **Previous upload (v7):** 1.07 s / 3.0 s.
- **Previous model version:** 1.90 s / 7.4 s.

Search tree size stayed about the same (median 1.05M nodes vs 0.98M).

#### 3.2.8 Time management and the carry cap

**Before.** Misty ran fixed iteration budgets with no game clock. The paper reports
a flat 5 s per move.

**How it works now.**

- **Per-move search budget:** min(cap, clock/20 + 0.8 × increment), minus belief time
  and a learned overrun.
- **Hard ceiling:** remaining time minus half of a 15 s emergency reserve. Below the
  reserve, moves are instant fallbacks.
- **Carry cap:** at most 5,000 retained histories are carried into the next turn,
  keeping whole root groups with the largest opponent reach.
- **Search cap:** 5 s, then 7 s, then 5.5 s.

**Why it should help.** The arena is 180+2 on slower, sandboxed hardware. Losing on
time throws away a won game, but leaving a minute unused wastes search.

**Interactions.** Every other component's time is taken out of this budget: belief,
model scoring, carryover setup.

**Trade-offs.** The carry cap discards some reusable work. The search cap leaves
clock unused in easy games.

**Evidence.**
- **Carry cap:** turn setup costs about 150 µs per retained history. 58k–169k
  retained histories had made 10–24 s moves. A separate linear scan (25 s at 368k
  boards in a shuffling endgame) was fixed with a binary search.
- **Search cap:** games at 5 s ended with a median 67 s unused, but 7 s vs 5 s was
  only 11/20 (inconclusive). Arena moves ran slower than local ones (10–18 s moves at
  small beliefs), so we settled on 5.5 s.
- **Final v15 in the arena:** 58 games, 0 time losses.
- **Adaptive time plan:** spends more on captures and king attacks, less in the
  opening. Built, but 11/20 vs fixed (+35, CI −89 to +170), so it is off.

#### 3.2.9 What we deliberately did not adopt

- **A post-hoc "don't hang the piece" veto.** It was tempting after the loss
  analysis, but it is the same kind of hand-written override that produced Misty's
  king-losing prune. The paper also forbids changing the move after purification.
- **A watchdog process to kill slow turns.** It treats the symptom. We fixed the
  slow turns at the root instead (§3.2.6–3.2.8).
- **Deeper leaf evaluation.** The paper uses depth 1, and depth 2–4 did not fix the
  fog captures (19–24 of 38 vs 23).

### 3.3 Training, data and compute

- **Datasets** (all scraped from the course arena API with `download_games.py`; no
  self-play data in the final bot):
  - **Supervised/RL corpus:**
    - 61,445 replay files (Sep 19 – Oct 25), selected by current team Elo ≥ 1800.
    - 61,391 usable games; 5,946,121 move labels; 15 teams, 138 team-versions.
    - Two teams contribute 46% of appearances.
    - Split: 55,250 train / 6,141 val games (5.35M / 595k positions)
      (`EXPERIMENT_HISTORY.md`, cross-experiment audit).
  - **Opponent-model corpus:**
    - 210,850 games where at least one side is rated ≥ 1700; ~13.7M decisions, only
      moves by movers rated ≥ 1700.
    - Split by game 98/1/1 (~137k val and test decisions).
    - Cached as `.npz`. Every replay was re-verified against the referee; bad replays
      skipped.
  - **Held-out arena audit set:** 137 games from Nov 12 (RL stage 113).
- **Opponent-model training:**
  - Muon (2-D weights) + AdamW; lr 0.01 / 1.5e-4 picked from three 10-minute tests;
    batch 256, bf16 (fp16 overflowed to NaN), cosine schedule, 2 passes.
  - big_v1: Mac mini, 9.1 h, ~765 ex/s, test nll 1.915 (uniform 3.351), top-1 42.7%,
    top-5 77.6%.
  - big_v2: continuation, val 1.794.
  - big_v3: fine-tune at half the LR, 9 h, val 1.75 / test 1.76, top-1 46%,
    top-5 81%, train 1.69 (memorization beginning).
- **Earlier learning compute:**
  - Supervised CNNs and the 50-epoch residual/boosted/wide runs on the MIT ORCD
    cluster.
  - PPO and PSRO: 5,000 updates, 80,000 training games + 106k evaluation games,
    NVIDIA L40S, 16-core CPU jobs (RL stage 79, `docs/CLUSTER.md`).
  - **TODO**: total GPU/CPU hours (estimate from job logs).
- **Development compute:**
  - Apple Silicon MacBook (M4) and Mac mini (24 GB) for matches and training.
  - Linux 4-vCPU containers for benchmark A.
  - A gVisor Docker container (2 CPUs, 4 GB) to mimic the arena.
  - Each 20-game 180+2 match takes about 3.5 h.
- **Competition-time compute:**
  - 2 CPUs, 4 GiB.
  - Search ≤ 5.5 s per move plus belief time; about 1M tree nodes and about 25–30k
    SF evaluations per move.
  - The model is about 1 s per 256 boards, mostly on the opponent's time.
  - Peak RSS about 2.6 GB.
  - The arena machine runs about 2× slower than the Macs outside search (10 s moves
    there vs about 5 s locally).

## 4. Development and competition submissions

Narrative arc in five phases, then the submission table.

1. **Learned policies (Oct 26 – Nov 8):**
   - starter neural policy;
   - supervised CNN / residual / boosted-history / wide CNNs;
   - PPO, fixed-opponent PPO, PSRO.
   - Best single policy: wide Adam best320 (59.55% vs a common 19-policy panel).
2. **Search and beliefs research (Nov 10–12):**
   - compatible-history tracking, two-ply search, king-risk heads;
   - Misty adopted after it crushed our best policy.
3. **Misty campaign (Nov 12 – Dec 2):**
   - hybrid with a best320 fallback;
   - learned priors, reranker, online RL controller;
   - king-safe prune fix;
   - tuning campaign up to 30 s and depth 4.
4. **Obscuro parity (Dec 3–6):**
   - audit of Misty against the paper → exact reference solvers for each component
     (subgame construction, tree reuse, gifts and Resolve, Maxmargin and the blend,
     purification) → integration into the native engine;
   - local builds obscuro-v1 … v8, the systems work.
5. **Improvements on top (Dec 7–11):**
   - opponent model, KL priors;
   - time-forfeit fixes, belief speed, history tree, carry cap, search cap;
   - local builds v9 … v15.

**Submission table** (arena version ≠ local build number; map both):

| Date | Arena version | Local build | Main change | Outcome / observation |
|---|---|---|---|---|
| **TODO** | v1–v4 | **TODO** (neural / Misty / early Obscuro?) | **TODO** | **TODO** |
| Dec 6 | v5 | obscuro-v7 | Obscuro reproduction, in-process SF, gVisor speedups | Arena performance about 1672; 171 losses analysed (82 to an unseen attacker); about 29th of 60 at the time |
| **TODO** | v6 | **TODO** | **TODO** | **TODO** |
| Dec 9–10 | v7 | obscuro-v9 | + big_v2 opponent model, carry-weighted + KL priors, prefetch, time-forfeit fix | 30 W / 1 D / 21 L, performance about 1705; 5.6% of moves >10 s; 2 time forfeits (e.g. zebrbf27) |
| Dec 10 | v8 | obscuro-v11 (first build) | + belief speed fixes, history tree, carry cap (with a slow-lookup bug) | 2 W / 4 L vs 1626–1762 teams; no time losses; long moves 3.6% |
| Dec 10–11 | v9 (final) | obscuro-v15 | lookup fix, 5.5 s cap, big_v3 | 35 W / 1 D / 22 L (61%), rating 1705 → 1730; 0 time losses; min end clock 11.6 s |

Fill in **TODO** rows from the arena "Versions" page. Note what motivated each
revision: arena logs (time forfeits), loss analysis (`losses.py`, `why.py`,
`recap.py`), local matches.

## 5. Evaluation and results

### 5.1 Evaluation protocol

- **Standing benchmark rule** (`AGENTS.md`):
  - the shipped driver with defaults, 180+2;
  - colour-paired games via `experiments.obscuro.match --workers 1`;
  - 2 CPUs per bot where pinning is possible (macOS can't pin: state it);
  - report score, Elo with 95% CI, and failures/fallbacks.
- Usually 20 games (10 colour pairs) per comparison, sometimes 100–300 (Misty
  comparisons). Seeds are recorded per match. Each run is saved in
  `out/experiments/<name>`.
- **Baselines:**
  - uniform random;
  - course `baseline.py`;
  - frozen learned policies (best320, PSRO best3900);
  - Misty v1.6 at `9790a19`;
  - the public JS Obscuro;
  - our previous uploads (obscuro-v4, v7).
- Original Obscuro and ZS21 aren't available (no public code). The paper reports
  85.1% vs ZS21; our Obscuro scored 79.2% vs Misty (CI 59–99%), the closest
  comparable.
- **Offline vs competition:** local matches play our own versions on idle Macs.
  The arena has different opponents, slower and contended x86 machines, and gVisor.
  The arena is the test set; local matches are the development set.
- **Separating tuning from evaluation:**
  - the supervised validation set was reused for selection (documented limitation);
  - RL "best" checkpoints are selector winners, not untouched tests (RL stage 80);
  - arena results were never used to tune hyperparameters directly.

### 5.2 Competition performance

- **Final (arena v9 = local v15):** 35 W / 1 D / 22 L over 58 games (61%), rating 1730,
  up from 1705 at upload. Beat 2jesters1king (1894) once.
  **TODO**: final count, rank and rating at the deadline.
- **Earlier versions:**
  - v5: performance about 1672, 171 losses;
  - v7: 30-1-21 (about 1705);
  - v8: 2-4.
  - Note that rating is shared across versions (K=8), so version records, not the
    rating, isolate a version.
- **Official vs local:** official = arena W/D/L and Elo. Everything else is local.

### 5.3 Ablations and component analysis

Report each as score, Elo, 95% CI, game count, and conditions.

| Comparison (A vs B) | Games | A score | Notes |
|---|---:|---:|---|
| Misty native vs best320 (learned policy) | 24 | 93.75% | RL stage 116; hybrid 97.9% / 95.8% vs best320 / best3900 (48 games, stage 117) |
| Misty at 3 s vs 0.5 s solver | 16 | 62.5% [37.5, 84.4] | Search time helps Misty (stage 128) |
| New v1.6 + cf_pruned vs old Misty (Akshat) | 300 | 55.2% [49.8, 60.5] | Borderline (`obscuro_akshat_results.md`) |
| Our Obscuro vs Misty v1.6, 5 s/move | 12 | 79.2% [59, 99] | After 4 correctness fixes (`obscuro_performance_20261204.md`) |
| **Final bot (v15) vs original Misty v1.6** (upstream code before any of our parity work) | 20 | 18–1–1, 92.5% [82.0, 100] (+436 Elo, at least +264) | 180+2, colour-paired, seed 3. Misty at its own 0.5 s solver setting vs v15 up to 5.5 s/move, so this measures the whole system, not equal compute (`out/experiments/v15-vs-original-misty-20261211`) |
| Obscuro vs uniform random, 1 s | 10 | 100% | Paper: 1000/1000 |
| v1–v4 chain (memory, node cap) | 60 | v2 13.5–6.5, then 8–12, 8–12 | Net v4 ≈ v1: throughput-limited (`OPTIMIZATIONS.md`) |
| v7 vs v4 inside gVisor, 2 CPUs | 13 | 9.5–3.5 | 766k vs 350k nodes; stopped at 13 games |
| big_v1 model (carry roots, unused weights) vs deployed | 20 | 12–8 | **Did not test the model** (carry ignored weights): report as a methodology lesson |
| fresh + KL + model vs deployed | 20 | 52.5% (+17, CI −92/+130) | Even while searching 21% fewer nodes |
| big_v2 model version vs deployed | 20 | 12.5–7.5 (+90, CI about −60/+250) | Before the prefetch and cap fixes |
| Fog capture replays (38 losing captures) | 38 positions | Repeats losing capture: 23/38 deployed → 12/38 with model | Depth 2–4 or 10 s: 19–24 (no help). Belief share of the true recapture 9→87%, 24→88%, 43→98% |
| Adaptive time plan vs fixed | 20 | 11/20 (+35, CI −89/+170) | Inconclusive; kept off |
| Belief rewrite (tree, prefetch, filter) vs obscuro-v7 | 20 | **14–6 (+147, CI −12/+416)** | 0 failures; table of per-move telemetry in BELIEF_TREE_PLAN |
| v12 (carry cap + 7 s) vs obscuro-v7 | 20 | 13.5–6.5 (+127, CI 50–85%) | Max move 7.1 s (was 25 s); 30.6k SF evals/move vs 22k |
| 7 s vs 5 s search cap | 20 | 11/20 (+35, CI −90/+160) | Inconclusive; shipped 5.5 s for arena safety |
| big_v3 vs big_v2 (same code) | 40 | 17.5/40 (−44, CI −161/+64) | 6.5/20 on v12 code at 7 s, then 11/20 on the final packages: no real difference despite val nll 1.75 vs 1.79 |

- Opponent-model offline metrics: test nll and top-k by version (big_v1/v2/v3).
- **Belief test** (4 replayed games): true board weight lift +2.4 log (median 10.5×),
  favoured at 86% of checkpoints, in the 128-root sample 87% vs 36% uniform.
- **Systems ablations:** the node-count table per fix (benchmark A/B/C); keep them
  separated by benchmark.
- **Confounders to discuss:**
  - 20-game CIs are about ±150 Elo;
  - macOS can't pin CPUs; machine load during matches;
  - several changes bundled per build (v9, v12);
  - big_v3's first run used different code/time;
  - arena opponents change over time;
  - rating shared across versions.

### 5.4 Qualitative analysis and failure cases

- **The main failure mode (v15, 22 arena losses):**
  - 18 begin with a big material loss to a piece we couldn't see; 16 right after we
    moved the piece there.
  - Pieces lost: queen 7, rook 5, minor 4, plus 2 unseen promotions. Others: 2 king
    captures, 1 slow bleed, 1 early king hole.
  - The final blow: walked into an unseen attack 11, missed a check 8, saw the check
    but couldn't escape 3.
  - Not time: median clock 58 s at the swing.
  - 8 biggest swings replayed: the losing move cost 5–54 pawns vs the best move. The
    belief often knew (one game: 94% of possible boards had the recapture). Re-running
    on the Mac picked a safe move in 4/4 → under-converged search on slower arena
    hardware.
- **Worked example: gm19ok9u (v5).** The search is right on the true board (−7 pawns),
  but the defending rook is on f8 in only 7% of the uniform belief; with the model
  the recapture's share jumps. Good figure candidate: belief share before/after.
- **A deliberate gamble, not an evaluation error** (Misty match, batch 1, ply 16 exf6):
  9 of 10 possible states are +8 to +10 pawns; the tenth loses the king.
- **Time failure case: zebrbf27 (arena v7).**
  - Plies 1–41 about 5 s per move; plies 43–57 took 12–19 s each (belief at about
    350k of the 467k cap, every opponent step overflowing and done twice, prefetch
    skipped); flag at ply 75 with 15.95 s left.
  - Diagnosis and fixes → §3.2 items 6–7. A strong "what went wrong" story with a
    timeline figure.
- **Turn-setup outliers:** 6/854 moves took 10–25 s in `next_turn` (58k–169k carried
  histories at about 150 µs each), fixed by the carry cap.
- **Learned-policy failures:** 44 of 45 losses to Misty involved attackers outside
  the view; 39 had a surviving alternative (stage 119).
- **Strengths:** wins in 13–35 plies vs random; strong vs lower-rated arena teams
  (2–0 vs several); robust clocks (0 time losses in v9).

## 6. Discussion and limitations

- **What was most valuable:**
  1. switching from learned policies to belief-based search;
  2. systems throughput (search only became competitive once fast);
  3. robustness engineering (time, memory, belief recovery), which turned arena
     forfeits into games;
  4. belief quality via the opponent model (largest effect on the specific failure,
     12/38 vs 23/38 repeated blunders).
- **What did not work:**
  - **End-to-end RL:** PPO/PSRO improved within its training pool but didn't transfer.
    - Fixed-opponent PPO specialised: 78.5% vs the incumbent, but 50.8% on a common
      panel.
    - PSRO reached 56.8% vs best320's 59.6%.
    - Critic calibration lag: fresh predictions correlate 0.14 with current returns,
      0.90 with the previous rollout's.
    - Supervised wide CNN validation spikes; a native-Misty reranker with no test gain;
      learned king-risk heads with weak transfer.
  - **Search-size knobs:** the v1–v4 memory/cap chain; 10 s or deeper leaves for fog
    captures (19–24/38).
  - **Model accuracy past a point:** big_v3's better nll didn't beat big_v2 in play.
  - **The adaptive time plan** (inconclusive).
- **Methodology lessons:**
  - a match that silently didn't exercise the component (big_v1 with carry roots);
  - stale native builds invalidating matches (fixed with a rebuild stamp);
  - 20-game matches can only detect about ±150 Elo;
  - arena hardware differs from local (about 2× slower), so time budgets must be
    measured there.
- **With more time:**
  - a belief-aware hanging-piece check or king-safety leaf term (targets 18/22 losses;
    departs from the paper);
  - depth-2 leaves;
  - in-place tree re-rooting instead of copying (removes the carry cap);
  - raising the belief cap now that boards are about 4× cheaper;
  - per-opponent model experts, and more recent data for the model;
  - larger matches (100+ games).
- **Limitations of the evaluation:**
  - small match sizes; macOS without CPU pinning;
  - versions with bundled changes;
  - the arena sample is small per version and opponents drift;
  - no ZS21 baseline;
  - the supervised validation set was reused for selection.
- **Generalisation:**
  - the opponent model is trained on ≥1700 movers, so it may mis-weight weak or
    unusual opponents (the floor limits damage);
  - time settings tuned to this clock and hardware.

## 7. Conclusion

- Built: a paper-faithful Obscuro on Misty's engine, made about 600× faster and
  arena-robust, plus a learned opponent model in the belief and root gadget, plus a
  compact history-tree belief.
- Evidence:
  - 79% vs Misty at 5 s;
  - 14–6 vs our previous upload;
  - 61% and +25 rating in the arena for the final version, with no time losses.
- Learned: belief quality and timing robustness beat raw model accuracy and extra
  compute. Remaining losses are a belief-to-action gap (the belief often knows the
  danger, the under-converged search still plays into it).

## AI use statement (required; ICLR 2027 policy)

**TODO**: confirm with teammate. Draft points:

- AI coding agents (Claude Code; **TODO**: Codex or others, see `.AGENTS/` skills)
  were used extensively for:
  - method implementation (Python/Rust), systems optimization, test writing;
  - experiment orchestration and data cleaning (replay verification, dataset build);
  - qualitative analysis of games (loss classification);
  - interpretation drafts;
  - this report's outline.
- Hypotheses and design decisions were made jointly. The humans chose what to build
  (e.g. rejected the watchdog and the post-hoc veto, chose top-weighted scoring, the
  transformer depth, the 5.5 s cap).
- **How AI work was checked:**
  - Independent exact reference solvers for each Obscuro component (§2.2), 150+
    tests; exact `Fraction` arithmetic;
    recursive semantic reviews.
  - Differential tests: Rust belief vs Python reference, int8 vs fp32 model,
    copy-based vs in-place queries, filter vs step.
  - `kl_check` to prove the KL priors were active in real play.
  - Replay verification of every training game against the referee.
  - Full-game matches under tournament conditions before every upload; per-move
    telemetry audits.
  - Corrections made when AI claims were wrong (e.g. a mis-stated loss diagnosis, an
    ineffective first prefetch).
- No synthetic training data. No AI-written proofs.

## Individual contributions (required)

**TODO**: confirm and edit; drafted from `jesus_improvements.md`,
`akshat_improvements.md` and commit history.

- **Jesus Caraballo:**
  - supervised and RL pipelines (CNNs, PPO, PSRO), Misty campaigns;
  - Obscuro audit and exact reference solvers for knowledge-limited subgame
    construction, tree reuse with frozen previous strategies, reach gifts and
    the Resolve/Maxmargin gadgets, and purification;
  - native corrections and integration into the Rust/Python engine;
  - systems optimization (Rust tree, carryover, gVisor work);
  - tournament driver and time management;
  - opponent model (data, architecture, training, ONNX);
  - belief speed work and history-tree rewrite;
  - all arena submissions and loss analyses; report.
- **Akshat (TODO surname):**
  - baseline and solver verification (legal moves, visibility, belief filtering,
    the PCFR+ update), scoped solving / partial pruning
    (`cf_pruned`, 300-game Misty comparison);
  - one-sided GT-CFR and Stockfish evaluation, parallel solving and expansion;
  - the native Rust belief (`e5b3801`, `8036cbb`), parity matrix
    (`obscuro_akshat_results.md`); **TODO** other work.

## References

- Zhang, B. H. and Sandholm, T. Obscuro / "General search techniques without common
  knowledge for imperfect-information games, and application to superhuman Fog of
  War chess", arXiv 2506.01242v2 (2025). **TODO**: verify the exact title.
- ZS21: Zhang and Sandholm, subgame solving without common knowledge (NeurIPS 2021).
  **TODO**: exact citation.
- Misty: B. H. Liou, github.com/brianhliou/misty (commit 5ba2c31).
- opowell/obscuro-chess (public JS Obscuro).
- Stockfish 14 and its NNUE network (`nn-3475407dc199`).
- Leela Chess Zero (transformer architecture, smolgen).
- Muon optimizer (K. Jordan et al.).
- PPO (Schulman et al. 2017); PSRO (Lanctot et al. 2017); ReBeL (Brown et al. 2020);
  DeepNash (Perolat et al. 2022); Ataraxos (arXiv 2511.07312).
- Course arena and starter kit (6.7980, MIT), replays via the arena API.
- Another team's slides on root search (**TODO**).

## Appendix candidates

- A. Paper-to-code decision table (`docs/obscuro_paper_decisions.md`).
- B. Full systems optimization log, node counts per fix (`OPTIMIZATIONS.md`).
- C. Opponent model architecture and training curves (`metrics.jsonl`).
- D. Supervised and RL experiment summary tables (common-opponent audit, PSRO
  campaign).
- E. Belief rewrite telemetry table (`docs/BELIEF_TREE_PLAN.md`).
- F. Reproduction: setup (`docs/SETUP_FROM_FRESH_CLONE.md`), submission build
  (`docs/OBSCURO_SUBMISSION.md`), match commands, `./mm`, `./ab`.

## Figures and tables to make

1. Decision pipeline diagram (§3.1).
2. Nodes per move across optimization phases (log scale), one line per benchmark.
3. Arena timeline: rating over time with version boundaries (**TODO**: export from
   the arena).
4. zebrbf27 per-move time before/after the belief fixes.
5. Belief share of the true recapture, uniform vs model (gm19ok9u and others).
6. Opponent model val nll vs step for big_v1/v2/v3.
7. Ablation forest plot: Elo ± 95% CI for each row of the §5.3 table.
8. Loss taxonomy bar chart for the 22 final-version losses.
