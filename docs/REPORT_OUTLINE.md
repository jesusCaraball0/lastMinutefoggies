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

Each subsection says what was there before, how our version works, why it should help, how it interacts with the rest of the bot, its trade-offs and the evidence. Matches are 180+2, colour-paired and played one game at a time unless stated otherwise.

#### 3.2.1 Belief: exact when it fits, sampled and repaired when it doesn't

Misty tracks every board consistent with its observations but silently keeps a uniform random subset once the set passes 500,000, and its early Python updates were slow (22.7k to 381k boards took 235 s). Our belief is a native Rust structure (Akshat's port, 0.26 s for the same update) with a cap of about 467k boards set from the memory budget, and it records whether it is exact or sampled. Before a step that would overflow, it probes growth on 256 parents and advances only a subset sized to fill the cap; with the opponent model, that subset is the heaviest half plus a uniform draw. If a sampled belief later empties, it tries exact replay (2 s), then sampled re-derivation (2 s), then repair, which edits kept boards to match what is visible now. Every later component reads the belief, so losing the true board or stalling the clock cannot be made up downstream. The cap is the main interaction: a bigger belief means more model scoring, a bigger prefetch and less memory for the search tree under the arena's 4 GiB limit. The cost is that a sampled belief can drop the true board and repaired boards are only approximately consistent. Before sampling, the exact belief passed 3.27M boards in 2 of 4 games against Misty and both were forfeits; with sampling, replays survived on 31 of 32 sides. Repair cut mid-game breakdowns from 4 of 20 sides to 0 of 20 and the slowest belief step from 60 s to 5 s.

#### 3.2.2 Making Obscuro's pieces match the paper

Misty's version of each Obscuro component was approximate, switched off or missing (§2.3). We rewrote each against an exact reference solver (§2.2), and full games exposed further native bugs. The credit for the opponent's past mistakes (reach gifts) was about 8× too small because it was not normalised by reach, so after an opponent blunder its opt-out value stayed near +0.9 instead of about 0.47 and most safety margins went negative. Tree reuse counted histories rather than distinct boards, so in one position only 2,282 of 3,601 possible boards were solved. Purification renormalised instead of moving dropped probability onto the top move, the first move was not searched the paper's way, and logging the belief's length cost about 190 s at 1.9M boards. We also removed Misty's hand-written guards: in 11 historical positions, fresh searches all found a move with zero king risk, and Misty's final "catastrophe prune" replaced it with one that lost the king on every board, because king-losing boards carried zero "material severity". These fixes matter because the paper's guarantee, that a re-solved strategy is no more exploitable than the last, only holds if gifts, gadgets and purification are as specified. The trade-off is losing any backstop against an obvious blunder, which we accepted (§3.2.9). Before the fixes we went 3-0-1 against Misty with 2 forfeits; after them, 9-1-2 against original Misty at 5 s per move (79.2%, 95% CI 59–99%) and 10-0 against a random mover.

#### 3.2.3 Systems: about 600× more search per move

The paper-configured engine in Python with exact fractions managed 1,369 nodes per 5 s move, and Misty itself stopped at 2,000 expansions. Fourteen Python fixes raised this to 31,849 nodes: floats on the hot path, releasing Python's global lock during native passes, a lean Stockfish client, and a leaf-value bug fix among them. Moving the search tree and carryover into Rust gave 408k, and shrinking nodes from 2.1 KB to 0.5 KB with a 1.5M cap gave 1.0–1.5M on a Mac. Inside an arena-like gVisor sandbox with 2 CPUs the same build fell to 342k; running Stockfish in-process and reading the clock without system calls brought it to 834k, against the paper's 1.07M on a 6-core desktop. More nodes should help because GT-CFR converges with iterations and grows its tree with expansions: mean maximum depth went from 2.2 at baseline to 10–12 in Rust. Node memory competes with the belief and the model for 4 GiB, and carryover setup is paid every turn before search. Two expanders, the paper's setting, beat one at 2 CPUs (813k vs 653k nodes) at the cost of half the solver iterations. The memory work alone (v1–v4, 60 games) was net even, because under load every version ran at about 400k nodes, which showed throughput was the limit. The in-process build then beat v4 9.5–3.5 over 13 games inside gVisor (766k vs 350k nodes), but was even, 9–11, outside it, which is the expected control.

#### 3.2.4 The transformer opponent model

Before this, every board was weighted as if the opponent moved uniformly at random. Our model predicts the opponent's move from the opponent's own last 8 views and moves. It is a 10-layer transformer over 64 square tokens (width 256, 8 heads, a learned attention bias and a bilinear from-to head), trained on 13.7M decisions from 210,850 arena games with at least one side rated 1700+, and runs as a 24 MB int8 ONNX file on 2 threads. As the belief advances, each board's weight is multiplied by the probability of the opponent's move; only the 256 heaviest boards are scored and the rest get uniform odds. Another team's oracle test showed that a better belief beats more compute, and real fog-of-war players move far from uniformly. The model never runs inside the search; it only changes belief weights, which feed root sampling, the KL prior and the choice of boards to keep at the cap. Scoring costs 0.6–1.2 s per 256 boards, which comes out of the search budget unless the prefetch hides it. The final model reaches a test log-loss of 1.76 nats per move against 3.35 for uniform, with 46% top-1 and 81% top-5 accuracy, and int8 picks the same top move as fp32 94.9% of the time. In replayed games the true board's weight rose a median 10.5× and it was among the sampled roots 87% of the time, against 36% with uniform sampling. In 38 positions where we lost a queen or rook to an unseen defender, the old bot repeated the losing capture 23 times and the model version 12, while extra search time gave 19–24.

#### 3.2.5 Getting the model's weights into the search

Obscuro samples roots uniformly and its gadgets give every root equal reach, so belief weights never reach the solver. We tried three designs. Fresh roots with a KL gadget used the weights but dropped tree reuse, and tied the deployed bot 10.5–9.5 (+17 Elo, CI −92 to +130) while searching 21% fewer nodes. Carry-weighted sampling kept tree reuse and drew half of the top-up roots by weight, but it changed nothing on 54% of moves (belief of 256 boards or fewer) and nothing on another 33% (no top-up needed). The final design keeps tree reuse and the 256-root target, and replaces the Resolve/Maxmargin gadget with a KL gadget (λ = 0.15) whose prior for each root group is the summed model weight of its boards. Only a KL prior turns probabilities into search weight, and in another team's ablation KL beat Resolve/Maxmargin by +115 Elo. The trade-off is that the paper's worst-case guarantee no longer formally applies; we exchange it for exploiting a realistic opponent. A built-in check plays 8 moves with the real model and fails unless every move uses the KL gadget with one prior per root group. That check exists because an earlier "model" match (12–8) turned out to test nothing: the sampler ignored the weights. The final v15 uses this design and went 35-1-22 in the arena.

#### 3.2.6 Belief speed: probe first, score once, prefetch on the opponent's time

The first model build (arena v7, 52 games) spent over 10 s on 5.6% of its moves, against 0.2% for v5; games with three or more such moves scored 20%, and two were lost on time. Replaying one game showed three causes near the belief cap: each overflowing step ran in full only to be rerun on a subsample, the prefetch was skipped above 150k boards because it copied the belief, and its queries were in index order, so the opponent often replied first. We now probe growth and subsample up front, cache every scored query for the whole move, and run the prefetch in place, scoring the 512 heaviest boards first while the opponent thinks. While waiting we also apply our own move to every board, so when the reply arrives we only filter, which gives the same result as recomputing. Every second of belief work on our clock is a second taken from search. The prefetch relies on the opponent model and on the history tree (§3.2.7), since otherwise a prepared belief is a second copy of up to 1 GB; if the opponent replies instantly, the remaining boards get uniform odds. In the replay, on-clock belief time per slow turn fell from 3.8–5.4 s to 1.1–2.4 s, and over the whole game from 53.2 s to 20.9 s. The prefetch covered 91% of the next step's queries, which brought the search budget from about 4.2 s back to 4.9 s.

#### 3.2.7 History-tree belief storage

Each board used to carry its full move history, and repetition positions lived in a global table of position text that grew to 3.7M entries and about 2.1 GB by ply 75, without shrinking even when the belief fell to 2,404 boards. Now a board is a pointer into a shared tree of histories plus a weight. Sharing is very effective: 344,939 boards at ply 43 had only 20,880 distinct parents one move back and 522 ancestors eight moves back. Less memory leaves room for the search tree, and a prepared copy of the belief becomes cheap, which filtering instead of recomputing needs. Every belief operation had to be rewritten on the tree, with differential tests against the old storage; the risk was a large Rust rewrite one day before the deadline. Belief memory at ply 69 fell from 1,974 MB to 524 MB and a step from 0.50 s to 0.22 s. In full games with beliefs over 100k boards, median on-clock belief time per move was 0.21 s, against 1.07 s for the previous upload and 1.90 s for the previous model version, while the search tree stayed at about one million nodes.

#### 3.2.8 Time management and the carry cap

Misty used fixed iteration budgets and the paper a flat 5 s per move, but the arena is 180+2 on slower, sandboxed hardware. Our budget is the smaller of a search cap and clock/20 + 0.8 × increment, minus belief time and a learned overrun, under a hard ceiling that protects a 15 s emergency reserve. Losing on time throws away won games, while unused clock is wasted search, and every other component's time comes out of this budget. Turn setup costs about 150 µs per history carried over, and carrying 58k–169k histories had produced 10–24 s moves, so we carry at most 5,000, keeping whole root groups with the largest opponent reach; this discards some reusable work. Games at 5 s ended with a median 67 s unused, but 7 s vs 5 s scored only 11/20, and arena moves ran slower than local ones, so we settled on 5.5 s. An adaptive plan that spends more time on captures and king threats scored 11/20 against the fixed plan and stays off. The final v15 lost no games on time in 58 arena games.

#### 3.2.9 What we deliberately did not adopt

We rejected a post-hoc "don't hang the piece" veto, because it is the kind of hand-written override that produced Misty's king-losing prune and the paper forbids changing the move after purification. We rejected a watchdog that kills slow turns because it treats the symptom; we fixed the slow turns at their cause instead. We kept depth-1 leaves as the paper does, since depth 2–4 did not reduce the fog-capture losses (19–24 of 38 vs 23).

### 3.3 Training, data, and compute

The final bot plays with no learned policy. Its only trained component is the
opponent model, which weights the belief. All training data came from the
course arena's public replay API; none came from self-play. Development ran on
two Apple Silicon Macs (a 10-core MacBook and a 24 GB Mac mini), plus a gVisor
Docker container with 2 CPUs and 4 GB that mimics the arena. Local evaluation
matches were played one game at a time at 180+2, about 3.5 hours per 20 games.
In competition the bot has 2 CPUs, about 4 GiB and the 180+2 clock. Per move it
searches for at most 5.5 s, which is about 1M tree nodes and 25–30k Stockfish
leaf evaluations. Its belief holds at most 466,844 boards, and peak memory is
about 2.6 GB per game.

#### 3.3.1 End-to-end learned policies (abandoned)

Our first approach learned the policy directly. The supervised corpus was
61,445 arena replays (September 19 to October 25), filtered to teams rated
1800 or more. That gave 61,391 usable games and 5.95M move labels from 15 teams
and 138 team versions, split 55,250 / 6,141 games for training and validation.
Two teams contributed 46% of appearances, which later mattered. We swept
feedforward against recurrent CNNs, optimisers, learning-rate schedules,
normalisation and residual depth. The full-data runs, on the MIT ORCD cluster,
ranged from an 851k-parameter residual network to a 2.15M-parameter plain CNN.
Held-out top-1 accuracy rose from 31.15% to 34.88% with a 1,819-plane history
encoding, and to 36.45% with a wide joint move-and-outcome model.

We then trained these networks with PPO on an NVIDIA L40S, with 16-core CPU
jobs generating games. The PPO actors scored 69–79% against their supervised
starting points, but the critic never learned useful values: its outcome
predictions correlated 0.90 with the previous batch of games and 0.14 with the
current one. The longest run (wide network, Adam, 5,400 updates over about
86,400 games) raised its score against the frozen incumbent from 53.5% to
78.5%. Against a broader population, however, it scored only 50.79%, and 57% of
its late wins as Black were the same 7-ply trap. PSRO did not fix this: 10
rounds of 500 updates, a 23-policy population, 80,000 training games and
26,430 payoff and selection games produced no new champion (56.84% against
59.55% for an older wide policy on a common 19-opponent set).

We stopped when our best learned policies met a search bot. Against Misty they
lost 1–22–1 and 0–22–2. In 39 of 45 losses a surviving move existed, but the
policy could not see the hidden attacker. Our diagnosis had four parts. The
training and evaluation opponents rewarded narrow specialisation. The critic
chased noise. The network modelled hidden state only implicitly. And the
reward (win, loss, small draw bonus) did not match the leaderboard score.
Learned corrections to Misty's search were no more successful. We tried learned
world weights, leaf blends, root tie-breaks, a reranker and an online PPO
controller (stopped at update 354 of 1000, after 22,656 games). None survived a
confirmation match, so all later work kept search with frozen Stockfish leaves.
[verify: total cluster GPU/CPU hours]

#### 3.3.2 The opponent model

The opponent model was the one learned component worth keeping, because it
does a narrower job: predicting moves, not choosing them. Its data are 210,850
arena games in which at least one side was rated 1700 or more, taken from the
leaderboard snapshot of December 8. From these we kept only moves by players
rated 1700 or more: about 13.7M decisions, split 98/1/1 by game (128,559 test
decisions). We re-simulated every replay through the course referee to rebuild
each mover's own observations, and none was rejected. Following our standing
rule, the processed arrays are cached so that later runs load them directly.

The 19.7M-parameter transformer (§3.2.4) trains with Muon on its 2-D weight
matrices and AdamW on the rest. We used a cosine schedule, batch 256, two
passes over the data per run, and bf16 on the Mac mini's GPU. fp16 overflowed
to NaN, which we traced to the move head and fixed by scaling its query. We
chose the learning rates from three 10-minute sweeps on the MacBook, then
trained in three warm-restarted runs of about 9 hours each, halving the
learning rate each time. Test log-loss went from 1.915 nats (top-1 42.7%) to
1.800 (45.3%) and finally 1.762 (46.1%, top-5 81.6%), against 3.351 for a
uniform choice over legal moves. Training loss for the last run was 1.69,
slightly below validation, which suggests memorisation was beginning and more
data, not more passes, is the next lever. On 83 games played after the data
snapshot, the final model scored 1.741 nats, so it had not drifted.

For deployment we export the model to ONNX and quantise it to int8 (24 MB). This
costs 0.004 nats and keeps 94.9% top-move agreement with the full-precision
model. It runs on CPU in batches of 32 at about 1 s per 256 boards, mostly
during the opponent's turn. Total training compute was about 27 hours on one
Mac mini, small next to the end-to-end phase.

| Run | Init | LR (Muon / AdamW) | Wall time | Test NLL | Top-1 | Top-5 |
|---|---|---|---:|---:|---:|---:|
| big_v1 | scratch | 0.01 / 1.5e-4 | 9.1 h | 1.915 | 42.7% | 77.6% |
| big_v2 | big_v1 | 0.005 / 7.5e-5 | 9.0 h | 1.800 | 45.3% | 80.7% |
| big_v3 | big_v2 | 0.0025 / 3.75e-5 | 8.9 h | 1.762 | 46.1% | 81.6% |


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
