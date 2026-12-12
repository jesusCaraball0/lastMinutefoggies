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
     (an 8-step audit-and-fix process with 150+ tests, spelled out at the end of §2). See §2, §3.1.
  3. Systems engineering: about 600× more search per move, made to work inside the
     arena's gVisor sandbox. See §3.2.
  4. A learned opponent model fused into the belief and the root gadget. See §3.2.
  5. A belief representation and time management that removed arena time losses.
     See §3.2, §5.
- **Findings preview:** see the Abstract's lesson.

## 2. Background and relationship to Obscuro

- **Obscuro** (paper v2, `docs/papers/obscuro_paper.pdf`):
  - It tracks compatible positions and samples up to 256 roots.
  - It carries search between moves (C.1).
  - It runs KLUSS knowledge-limited subgame solving with Resolve/Maxmargin root
    gadgets and reach gifts (C.2–C.3), predictive CFR+, one-sided GT-CFR growth
    (C.4), and SF14 depth-1 leaves with tanh(cp/600) (C.5).
  - It purifies at commit (C.7–C.8).
  - Reported: about 1.07M nodes per move on a 6-core i5 (Appendix D); 85.1% vs ZS21.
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
    - the exact reference implementations (tiny-game solver, subgame construction, carry-over, gadgets, commit) and the native corrections (C.2 gift scale, C.1
      coverage, first-turn search, purification mass transfer);
    - the native incremental tree and carryover in Rust;
    - in-process Stockfish;
    - belief sampling, repair and capping;
    - the tournament driver and time management;
    - the opponent model;
    - the carry-weighted + KL-with-belief-prior root;
    - the history-tree belief.
  - Paper ambiguities and our resolutions: `docs/obscuro_paper_decisions.md` (C.5
    leaves, C.1/Fig. 10 regime, C.8 sampling, first search).

### What Misty already had from Obscuro, and what we had to add

Source: the audit of Misty v1.6 at upstream commit 5ba2c31 against the paper
(`docs/obscuro_parity.md`, "What the actual native v1.6 profile does" and the
paper-to-code table), plus Akshat's measurements (`docs/obscuro_akshat_results.md`).
"Partial" means the machinery existed but did not compute what the paper
specifies.

| Obscuro component (paper section) | Misty v1.6 as we found it | What we did |
|---|---|---|
| Belief over boards consistent with our observations (C.1) | **Had it**: Rust belief tracker, capped at 500,000 boards (silently approximate when capped). Uniform weights | Reported when the belief is exact vs capped. Made the native belief 3.4× faster. Added sampling at the cap, recovery and repair after a contradiction. Later: model weights and the shared history-tree storage |
| Histories with our own observations and moves kept apart (B.1) | **Partial**: history hashing existed; new roots started with an empty history | Persistent histories with private observations and own moves, stable ids across turns |
| Searching a sample of root boards, at least 256 (C.1) | **Partial**: uniform sampling without replacement, but **32 roots** | 256-root target. Retained histories first, then top up (not capped at the target). Later: fresh and model-weighted sampling |
| Carry the previous search over to the next move (C.1) | **Machinery present but switched off** in v1.6 (`carryover_subtree=False`). Its "previous values" came from an evaluator fallback | Built real carry-over: the next turn's tree comes from the old tree, in Rust. Later capped at 5,000 histories for time |
| Re-solve only the relevant part of the game: KLUSS (B.2, C.6) | **Partial / wrong**: the knowledge search mixed tree edges with infoset edges and used an off-by-one depth (≤ k+1, not < k). The keep-set only limited *expansion*; excluded nodes still got solver updates | Correct construction; excluded nodes cannot affect the solve |
| Frozen blueprint, separate from solver state (B.2, C.1) | **Mismatch**: warm restarts kept regrets from a different subgame. Values were keyed by board placement, so two histories with one board overwrote each other | Immutable blueprint snapshots, per-infoset values and reach, explicit reset rules |
| Reach gifts (C.2) | **Missing** (code comment deferred it; a global margin stood in) | Implemented. Native gift scale fixed (it was ~8× too small) |
| Resolve gadget (C.3) | **Approximate**: a per-sampled-world follow/exit helper; only the root-probability formula matched the paper | The full gadget over opponent infosets, checked against the exact tiny-game solver |
| Maxmargin gadget and the continuous switch (C.1, Fig. 10) | **Mismatch**: greedy worst-world weight and an optional hard switch | Explicit Maxmargin game sharing one continuation tree with Resolve, and the paper's continuous blend. The final bot replaces both with the KL gadget (from another team's results) |
| Solver: predictive CFR+ over the subgame (C.7) | **Had a native PCFR+ core**, but each root visit updated a shared infoset immediately, so the result depended on root order | Full counterfactual passes: freeze, sum over all histories of an infoset, update once. Opponent and chance reach only. Full-width reference with Nash gap. Zero-reach partial pruning (C.6) |
| Growing tree while solving: one-sided GT-CFR (Section 3.3, C.4). **Our final bot uses it** | **Had a GT-CFR-style loop**, but capped at 2,000 expansions per move, single-threaded, with a documented expansion-starvation defect | Full one-sided GT-CFR as in the paper: PUCT-style expansion alternating the exploring side, new infosets initialised at the best evaluated child, uncapped growth to 1.5M nodes, starvation tests, 1 solver + 2 expander threads with the solver releasing the GIL (paper Section 3.4). The tree was rewritten in Rust |
| Leaf values: Stockfish 14 depth-1 MultiPV, tanh(cp/600) (C.5) | **Partial**: Stockfish leaves, with scale 500, not pinned to SF14 or its network | SF14 with a pinned network, one parent call, scale 600. FoW-only moves handled explicitly. Later in-process and patched for the sandbox. Fixed a native bug where leaf values were always 0 (swapped arguments) |
| Last-iterate strategy and purification at commit (C.7–C.8) | **Partial / mismatch**: renormalised removed mass instead of giving it to the top action; ignored stable actions beyond the 2nd rank; mixing off by default | Paper rule: top action plus up to two stable actions, removed mass to the top, seeded sample. Native commit (30 s → 0.03 s) |
| Move sent = move the solver chose | **No**: Misty's own guards (material commit guard, catastrophe pruning) could override it. One guard caused certain king losses in 11 reproduced positions | The bot sends the solver's move; no veto, opening book or fallback |
| Paper's compute scale: 5 s, ~1.07M nodes per move | Misty ran a 0.5 s solver with 32 roots | 1,369 → ~1.0–1.5M nodes per 5 s move (Mac); 834k in the 2-CPU gVisor sandbox |

**Parity status, stated precisely (use this wording):** every main technique of
the paper is implemented and connected in the final bot (KLUSS subgames,
carry-over, gifts, one-sided GT-CFR with PCFR+, 1 solver + 2 expanders,
SF14/tanh(cp/600) leaves, purification). Each was checked against an exact
reference on tiny games, and the paper's search scale was reached. **Full paper
parity is not certified** (`docs/OBSCURO_RUNBOOK.md`, "What is not yet
certified"), and the shipped bot deliberately departs from the paper in four
places:
1. The belief is capped at 466,844 boards and subsampled by weight; the paper
   keeps it exact.
2. Root sampling is model-weighted (fresh / carry-weighted) instead of uniform.
3. The KL root gadget replaces Resolve/Maxmargin.
4. Carry-over is capped at 5,000 histories for time.

Other documented gaps:
- FoW-only moves Stockfish cannot score are handled by an explicit rule.
- Paper ambiguities (first turn, initialisation) are resolved by documented
  choices.
- No large strength comparison against the published Obscuro numbers exists.

**Not from Obscuro at all, kept from Misty's own design and then removed or
bypassed:** the material commit guard, adaptive catastrophe pruning, a
"severity boost", opening-ply gadget rules and "win fast". The final bot
does not use them.

**Not in Obscuro, added by us:**
- The transformer opponent model weighting the belief.
- Model-weighted root sampling and the KL gadget prior.
- Belief prefetch during the opponent's turn.
- History-tree belief storage.
- Arena time management.

### Obscuro parity work, spelled out (use this wording in the report, not the internal labels)

The repo uses short internal labels: P0–P7 were Jesus's stages, K1–K4 were
Akshat's work packages, M0–M5 were joint milestones, and F01–F16 were test
fixtures. **The report should describe each piece by what it does**; the
labels are given in brackets only so the source docs can be found.

**Background terms (define once in §2):**
- **Belief / histories:** every sequence of hidden opponent moves consistent
  with what we have seen. A history ends in a board; several histories can
  reach the same board.
- **Information set (infoset):** a set of histories one player cannot tell
  apart. A strategy must pick the same move at every history in an infoset.
- **Counterfactual value (CFV):** the expected payoff of an infoset,
  weighted by how likely the *other* players' and chance's moves made reaching
  it. CFR-family solvers (here PCFR+, "predictive CFR+") update strategies
  from these values.
- **KLUSS (knowledge-limited unfrozen subgame solving):** the paper's rule
  for which part of the game the search re-solves each turn. It keeps the
  histories within k steps of "what the opponent might know" unfrozen and
  freezes the rest at the previous strategy.
- **Blueprint:** the strategy the search computed on the previous turn,
  frozen and used as the starting point and fallback this turn.
- **Root gadget:** a small artificial game placed at the top of the re-solved
  subgame that lets the opponent "choose" which root state they are in.
  It keeps the new strategy from being exploitable relative to the
  blueprint. The paper uses two: **Resolve** (the opponent may exit at the
  blueprint value) and **Maxmargin** (maximise the worst-case improvement
  over the blueprint), with a continuous switch between them.
- **Reach "gifts":** extra value credited to opponent roots for mistakes the
  opponent made earlier on the path. They make the gadget less conservative.
- **GT-CFR growth:** the search tree grows while it is being solved: expander
  threads add children where the current strategy wants to explore and
  evaluate them with Stockfish, while a solver thread runs CFR on the tree so
  far.
- **Purification and commit:** at the end, the mixed strategy at our root is
  turned into one move. Keep the top action, plus at most two other actions
  that stayed in the strategy's support throughout the second half of the
  search, and sample among them.
- **Paper appendix pointers used in the docs:**
  - C.1: carry-over of the previous tree and root sampling (keep 256 roots).
  - C.2–C.3: gifts and gadgets.
  - C.4: GT-CFR expansion.
  - C.5: leaf evaluation, Stockfish 14 depth-1 MultiPV with tanh(cp/600).
  - C.6: partial pruning.
  - C.7–C.8: last-iterate strategy and purification at commit.

**What the parity project was:** Misty is a public engine "inspired by"
Obscuro. Before building on it we checked, component by component, whether it
actually computes what the paper specifies. Where it didn't, we wrote an
independent slow-but-exact reference version, tested it on tiny games with
known answers, then fixed the fast native code to match.

**Step 0: audit of Misty against the paper** (Dec 3) [P0]
- Built Misty from source, pinned every version (engine commit, Stockfish
  binary and network, settings), and ran its own test suite.
  - Result: 642 passed, 2 failed.
  - We kept the 2 failures as evidence instead of regenerating the expected
    outputs.
- Wrote a paper-to-code table: for each mechanism in the paper, the Misty code
  that implements it and whether it matches.
- 18 concrete gaps found. Examples to quote:
  - Misty's v1.6 profile **turns off carry-over** of the previous tree entirely.
  - The KLUSS "keep" mask only limited which nodes could be *expanded*. Nodes
    outside the subgame still received solver updates.
  - The "knowledge" search that defines KLUSS mixed tree edges with infoset
    edges and used an off-by-one depth bound (≤ k+1 instead of < k).
  - Restarting the solver reused regrets from a *different* subgame.
  - Reach gifts were absent.
  - Resolve was a per-world helper, not the paper's gadget.
  - Maxmargin used a greedy worst-world weight and a hard switch instead of the
    paper's continuous blend.
  - Purification renormalised removed probability instead of moving it to the
    top action.
  - A late safety "guard" could override the solver's chosen move.

**Step 1: an independent exact solver for tiny games** [P1]
- A from-scratch game-theory oracle using exact fractions: minimax values,
  best responses and Nash gap on hand-built toy games.
- It never calls the production code, so it can catch errors in it.
- 25 tests.

**Step 2: reference construction of the re-solved subgame (KLUSS)** [P2]
- Builds, from explicit histories, exactly which states are kept, which are
  frozen, which neighbours stay unfrozen, and how extra root states are added
  up to the target.
- Checks that frozen parts cannot influence the solve.
- 27 tests (52 cumulative).

**Step 3: carrying the search across turns** [P3]
- Persistent histories that keep our own private observations and moves, so
  two different past situations are never merged.
- Frozen blueprint snapshots; exact values and reach for the previous
  strategy.
- Rules for when solver state may be reused versus reset.
- Check: a reused multi-turn solve gives the same values and Nash gap as
  solving the same game from scratch.
- The reviewer found and we fixed two bugs: double-counted reach when an
  infoset spans ancestor and descendant, and mutable inputs changing a frozen
  snapshot.
- 22 tests (74 cumulative).

**Step 4: gifts and the Resolve gadget** [P4]
- Gift values from the old strategy's paths.
- Alternate values for retained and new roots.
- Per-infoset Resolve weights with correct chance conditioning.
- The full play/exit gadget, solved by the independent oracle and matched.
- 24 tests (98 cumulative).

**Step 5: the Maxmargin gadget and the switch between gadgets** [P5]
- Maxmargin as an explicit game where the opponent chooses the root.
- Resolve and Maxmargin share one continuation tree.
- The paper's continuous blend between them.
- Fixed: stale gadget solutions being reused after the objective changed.
- 26 tests (124 cumulative).

**Step 6: purification and commit** [P6]
- Use the last strategy iterate.
- Wall-clock rules for which actions are "stable".
- Exact mixing; move removed mass to the top action.
- Seeded sampling.
- A trace proving the move the solver proposes is the move sent to the
  referee, with no later override.
- 26 tests (150 cumulative; 153 after integration).

**Step 7: fixing the native engine and wiring it into real chess** [P7]
- Rust solver passes now:
  - Freeze each player's strategy during a pass.
  - Sum counterfactual advantages over all histories of a shared infoset
    before one update. Before this, the result depended on which root was
    visited first.
  - Weight by opponent and chance reach only.
  - Respect the subgame boundary.
- New adapter that builds real information sets from the referee's private
  observations; Resolve and Maxmargin learn their root policies.
- Live session that carries the frozen blueprint between moves.
- Experimental bot that sends the proposal straight to the wire (no safety
  veto, opening book or fallback).
- Evaluator corrected to the paper's leaf evaluation: Stockfish 14, one depth-1
  multi-PV call on the parent, tanh(cp/600), pinned network. FoW-only moves
  Stockfish cannot score are handled explicitly, not silently replaced by
  material.
- Both original upstream test failures pass in the new build.
- Also fixed: a native bug where leaf values were always 0 because two
  arguments were swapped.

**Akshat's systems side** [K1–K4, milestones M0–M5]
- *Baseline gate and benchmarks* [M0]: pinned build, replay benchmark,
  parity matrix.
- *Solver verification* [K1]:
  - Full-width PCFR+ reference with Nash-gap measurement.
  - Counterfactual-weighted solver pass.
  - Exact-belief status reporting instead of silent truncation.
  - A referee-based oracle for game mechanics.
  - Seeded root sampling without replacement.
- *Scoped solving and pruning* [K2]: counters for nodes inside/outside the
  subgame; skip branches with zero counterfactual reach (partial pruning).
- *Tree growth and Stockfish* [K3]: tests for expansion starvation; evaluator
  semantics; a lean UCI client (3.2× faster per query, same values).
- *Parallel search* [K4]: 1 solver thread + 2 expander threads as in the
  paper, with the solver pass releasing Python's GIL.
- *Storage* [M2]: stable node ids and remapping between turns, immutable
  snapshots.
- *Native exact belief:* advance 3.4× faster; became the default backend.
- *Match runner* [M5]: colour-paired games, resumable.
  - The improved Misty (with the corrected solver pass) vs the original Misty
    scored 0.552 over 300 games, 95% interval 0.498–0.605: borderline
    significant.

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
   - The retained subtree from the last move (C.1 carryover) is topped up to 256 roots.
     Half of the top-up is drawn by model weight, half uniformly ("carry-weighted").
   - Carryover is capped at 5,000 retained histories.
4. **Root gadget:** KL gadget (λ=0.15). Its prior for each root group is that group's
   summed belief mass under the model.
5. **Search:** Rust `ObscuroTree`, one solver and two expanders, PCFR+, GT-CFR
   expansion, SF14 depth-1 MultiPV leaves (in-process). The budget is
   `min(5.5 s, clock/20 + 0.8·inc)` minus belief time and learned overrun. A 15 s
   emergency reserve triggers instant fallback moves.
6. **Commit:** last-iterate purification (C.7–C.8). Then the **prefetch** runs on the
   opponent's time:
   - it scores the opponent's 512 heaviest next queries, in place, with no belief copy;
   - it pre-applies our move ("filter instead of recompute").
- **Information access:** the bot only uses its own observations, own moves and its
  clock. Full boards appear only offline, as labels (training, audits). State this
  explicitly.
- Optional pseudocode box for one move.

### 3.2 Key design choices and contributions

Each subsection follows the same order: what was there before, how our version
works, why it should help, how it interacts with the rest of the bot,
trade-offs, and evidence. All matches are 180+2, colour-paired, one game at a
time, unless stated. 95% intervals are given; 20 games resolve only about ±150
Elo, so most single matches are suggestive, not conclusive.

#### 3.2.1 A search that computes what the paper specifies

**Before.** Misty v1.6 had the skeleton of Obscuro: belief tracker, PCFR+
solver, a growing tree, Stockfish leaves. Several pieces did something
different from the paper:
- Carry-over between moves was switched off.
- The region re-solved each turn (KLUSS) was built with an off-by-one depth,
  and its boundary only limited where the tree could grow. Nodes outside it
  still received solver updates.
- Each root visit updated a shared information set immediately, so the result
  depended on root order.
- Reach gifts were missing.
- The Resolve and Maxmargin gadgets were per-world approximations with a hard
  switch.
- Purification renormalised removed probability.
- Leaf values used a 500-centipawn scale.
- A native bug passed every leaf value to the solver as 0.
- Hand-written guards could replace the solver's move after the search.

**Our version.**
- Each mechanism is rebuilt to the paper's definition, and a slow exact
  reference was written for every part first:
  - Subgame construction.
  - Carry-over of a frozen blueprint, separate from solver state.
  - Gifts.
  - Both gadgets with the continuous blend.
  - Last-iterate purification.
- The fast native code was then fixed to match:
  - Solver passes freeze both strategies, sum counterfactual advantages over
    all histories of an information set, and update once.
  - Excluded nodes are untouched.
  - Leaves use Stockfish 14, one depth-1 MultiPV call on the parent position,
    tanh(cp/600), pinned network.
- The move the solver commits is exactly the move sent to the referee; there
  is no veto, opening book or fallback.

**Why it should help.** Obscuro's guarantees and its reported strength come
from these exact mechanisms. A gadget or update that is "roughly right" can
silently change the objective being optimised. Removing the guards removes a
known failure: one of Misty's guards replaced a move with zero immediate
king-loss risk by one with 100% risk across the whole belief, in 11
reproduced positions.

**Interaction.** Everything later builds on this core:
- The systems work makes it fast (3.2.2).
- The belief work feeds it (3.2.3–3.2.7).
- The KL gadget replaces its root gadget (3.2.5).

**Trade-offs.**
- Exactness costs time. The first faithful implementation, in Python with exact
  fractions, searched only 1,369 nodes per 5 s move, which forced the systems
  work.
- Giving up Misty's guards means relying entirely on search quality, which is
  exactly where our remaining losses come from (§5.4).

**Evidence.**
- 153 tests compare the reference implementations with an independent exact
  solver on tiny games (known values, best responses, Nash gaps).
- Both of Misty's own failing tests pass in the corrected build.
- The corrected solver pass alone, inside otherwise unchanged Misty, scored
  0.552 [0.498, 0.605] over 300 games against original Misty.
- The final bot beat original Misty 18.5/20 (92.5%, [82%, 100%]). That measures
  the whole bot, which also searches ~10× longer per move, not this component
  alone.

#### 3.2.2 Making paper-scale search fit in 2 sandboxed CPUs

**Before.**
- Misty ran a 0.5 s solver over 32 roots, single-threaded, capped at 2,000
  expansions per move.
- Our first faithful version searched 1,369 nodes per 5 s move.
- The paper reports 1,070,552 nodes per move on a 6-core desktop.

**Our version, in three stages.**
1. Python fixes: 1,369 → 31,849 nodes.
   - Floats in the hot path, with exact arithmetic only at commit (2.1× nodes,
     12× solver iterations).
   - A lean Stockfish UCI client.
   - Solver passes that release Python's GIL.
   - Child generation in Rust.
   - The solver thread owning the tree.
2. The whole search tree, carry-over and commit rewritten in Rust: 408,118
   nodes.
   - A dense-scratch solver pass that is bit-identical and ~1.6× faster.
   - Commit after search went from 30 s to 0.03 s.
3. Arena-specific work.
   - Tree nodes shrunk from 2.1 KB to 0.5 KB, with a 1.5M-node cap.
   - Expanders fed between the solver's half passes (expanders 96–98% busy).
   - For the gVisor sandbox, where pipes and clock reads are slow system calls:
     - One pipe write per Stockfish query.
     - A patched Stockfish clock read.
     - Stockfish run in-process: one private library copy per engine, copied at
       build time because the server's /tmp is noexec.
     - A clock that reads the CPU counter instead of making a system call.

**Why it should help.** In imperfect-information search, more nodes means more
of the opponent's possible replies and more hidden boards are actually
evaluated. The paper's results assume ~1M nodes per move.

**Interaction.**
- The 1 solver + 2 expander layout from the paper is what consumes the 2 CPUs.
- Memory per node decides how big the tree can get inside the 4 GiB limit,
  alongside the belief (3.2.7) and the opponent model (3.2.4).

**Trade-offs.**
- Stockfish is 72–75% of expander time, so the solver cannot simply be given
  more threads.
- In-process Stockfish needs a separate library copy per engine because
  Stockfish 14 keeps global state.
- A bigger node cap only helps when throughput can fill it. In early matches
  every version ran at ~400k nodes, and the 1M cap was reached on only 2% of
  moves.

**Evidence.**
- Nodes per 5 s move:
  - Linux replay benchmark: 1,369 → 31,849 → 408,118.
  - Unloaded Mac: 1.0–1.5M.
  - gVisor container with 2 CPUs, 4 GB (mimicking the arena): 342k → 834k
    after the in-process Stockfish and clock changes.
- Strength inside gVisor: the in-process build beat the previous build 9.5–3.5
  over 13 games, averaging ~766k vs ~350k nodes per move. On the Mac without
  gVisor, where both run at full speed, the same pair was even (9–11 over 20),
  as expected.

#### 3.2.3 A belief that does not break: sampling at the cap, recovery and repair

**Before.**
- Misty's belief tracker had a 500,000-board cap and silently became
  approximate when it was reached.
- An exact belief can grow past any memory budget. When the true board drops
  out of a capped belief, a later observation can contradict every remaining
  board.
- With an empty belief the bot cannot move and forfeits. That happened in 2 of
  4 early games against Misty, and in 3 of 300 Misty-vs-Misty games.

**Our version.**
- The belief is exact up to 466,844 boards, the cap derived from a 0.5 GiB
  budget at ~1,150 bytes per board.
- Before a step that would overflow, the bot estimates the growth and
  subsamples the parent boards by weight. It never runs an overflowing step
  and throws the result away.
- If an observation contradicts every board, recovery goes in three stages:
  1. An exact replay from the last safe anchor (2 s).
  2. A sampled re-derivation (2 s).
  3. A repair: the kept boards are edited to agree with the current
     observation (visible squares as observed, hidden opponent pieces moved or
     swapped to fit) and become the new root.

**Why it should help.** A forfeit loses the game outright. Any consistent
belief, even an approximate one, lets the search keep playing.

**Interaction.**
- Subsampling keeps the heaviest boards by opponent-model weight (3.2.4), so
  the boards most likely to be true survive the cut.
- Repairs and subsampling carry weights unchanged.
- The search tree must handle roots whose histories were edited.

**Trade-offs.**
- An approximate belief can miss the true board, which hurts exactly in the
  hidden-attacker positions that dominate our losses.
- A per-step time cap was tried and reverted: it raised mid-game belief
  failures from 4 to 7 of 20 sides.

**Evidence.**
- On the 10 biggest-belief replay games, mid-game belief breakdowns fell from
  4/20 sides to 0/20 with repair, and the slowest belief step fell from 60 s to
  5 s.
- The final version played 58 rated arena games with no forfeits, crashes or
  time losses.

#### 3.2.4 A transformer opponent model that weights the belief

**Before.** Obscuro and Misty treat every board consistent with our
observations as equally likely. Strong opponents do not play uniformly, so a
board on which the opponent's recent moves would have been sensible is more
likely than one on which they would have been absurd.

**Our version.**
- A 19.7M-parameter transformer predicts the next move of a strong (≥ 1700)
  player from only that player's own last 8 observations and moves:
  - 64 square tokens, 10 pre-norm layers, d = 256, 8 heads.
  - A position-dependent attention bias (smolgen).
  - A bilinear from × to move head over the legal moves.
  - Black mirrored to look like White.
- Because the input is the mover's own view, we can rebuild it for every
  hypothetical board in our belief. Each board's weight becomes:

  w(board) ← w(board) · π(opponent's move | the view the opponent would have
  had on that board)

- Training data: 210,850 arena games with at least one side rated ≥ 1700,
  ~13.7M decisions, split 98/1/1 by game.
- The model trained in three warm-restarted runs of ~9 h each on a Mac mini.
- It ships as int8 ONNX (24 MB). Only the 256 heaviest boards per opponent move
  are scored; the rest keep uniform odds.

**Why it should help.**
- Another team's oracle experiment measured +120 to +300 Elo for a better
  belief, against +22 Elo for doubling think time.
- Our own loss analysis pointed the same way. The largest bucket of v5 losses
  (82 of 171) was losing a piece to an unseen attacker, often a capture onto a
  square a hidden piece defended. In one traced case the defending rook was on
  its true square in only 7% of the uniform belief.

**Interaction.**
- The model never runs inside the search. It changes belief weights, which
  then change which boards are searched and how much each counts (3.2.5).
- Its cost is paid on our clock unless it is prefetched during the opponent's
  turn (3.2.6).
- Its memory competes with the search tree under the 4 GiB limit. Scoring in
  batches of 32 instead of 256 saved ~0.5 GB at the same speed.

**Trade-offs.**
- ~5.7 ms per board on a contended CPU (~290 s for a 51k-board belief) forces
  the top-256 compromise.
- int8 quantisation changes NLL by +0.004, with 94.9% top-move agreement.
- A model of strong players is less accurate against weaker ones: 1.97 vs 1.74
  nats.

**Evidence.**
- Prediction quality:
  - Held-out log-loss 1.762 nats vs 3.351 for uniform: the played move gets
    ~5.7× more probability.
  - Top-1 46.1%, top-5 81.6%.
  - On 83 games played after the data snapshot: 1.741 nats, top-1 47.8%, with
    no drift.
  - Well calibrated (ECE 0.012) without temperature scaling.
  - Giving the model only the last 1/2/4/8 views gives 2.58/2.17/1.94/1.74
    nats, so history matters.
  - The attention bias learned rook, bishop and knight geometry by itself.
- Belief quality:
  - On replayed games the true board's weight had a 10.5× median lift over its
    uniform share, and it was never pruned.
  - It was among the 128 searched boards 87% of the time, vs 36% with uniform
    sampling.
- Decisions: replaying 38 losses that captured into a hidden defender, the
  model-weighted bot repeated the losing capture 12/38 times, vs 23/38 for the
  previous bot.
  - More think time did not fix it (24/38 at 10 s), so it is a belief problem,
    not a depth problem.
- Games: big_v3 vs big_v2 in play was 17.5/40 (−44 Elo, [−161, +64]): better
  offline loss did not show up as a measurable game gain.

#### 3.2.5 Turning belief weights into search: weighted roots and the KL root gadget

**Before.**
- Obscuro samples root boards uniformly and uses Resolve/Maxmargin gadgets
  whose roots all have equal reach. Belief probabilities therefore never reach
  the search.
- Our first attempt to plug the model in changed nothing: plain carry-over
  never read the weights. That 12–8 match was invalid as a model test.

**Our version, in three iterations.**
1. Fresh roots + KL gadget (from another team's results).
   - Every move draws 64 roots by weight and 64 uniformly from the rest, with
     priors that make the sample stand for the whole belief.
   - The root gadget charges the opponent λ = 0.15 per nat of KL divergence
     from those priors.
2. Carry-weighted roots.
   - Keeps Obscuro's tree reuse and draws half of the top-up roots by weight.
   - It turned out to have no effect on 54% of moves (belief ≤ 256 boards) and
     on 33% (no top-up needed), so the search still never saw the
     probabilities.
3. Final: carry-weighted roots + KL gadget.
   - Each root group's KL prior is the summed model weight of the belief boards
     it contains.
   - Tree reuse and the 256-root target are kept.

**Why it should help.**
- The KL gadget is the only one of the three that uses belief probabilities in
  the solve.
- In the other team's ablation (~2,000 games per arm):
  - Removing KL in favour of Resolve/Maxmargin cost 115 Elo.
  - Switching from fresh roots back to inheritance cost 87 Elo.
- Keeping tree reuse avoids the node loss of fresh sampling.

**Interaction.**
- Depends on 3.2.4 for weights.
- Replaces the paper's root gadget, so it is one of our deliberate departures
  from Obscuro.
- The carried tree must be matched to belief boards to get priors: the
  `index_of` lookup, later fixed (3.2.8).

**Trade-offs.**
- Fresh sampling discards the previous tree (−21% nodes per move).
- KL trades the exploitability guarantee relative to the blueprint for using
  the belief.

**Evidence.**
- Fresh + KL + model vs the previous bot: 10.5–9.5 (≈ +17 Elo, [−92, +130])
  despite ~21% fewer nodes.
- The first arena version with the final design scored 59.2% over 92 games,
  vs 51.2% over 374 for the version before. That comparison is confounded by
  other changes and a different opponent pool.

#### 3.2.6 Belief work off our clock: no wasted steps, prefetch, filter

**Before.** With the model, each belief step had to score boards on our own
clock. At the cap, an overflowing step ran in full and was then thrown away
and redone on a subsample. On the replay of one long arena game, belief work
on our clock totalled 53.2 s.

**Our version.**
1. Estimate growth first and subsample before the step. Score each query once
   per move.
2. Prefetch while the opponent thinks. Right after we move:
   - A background thread applies our move to every board in place (no copy).
   - It computes the opponent's next queries and scores the 512 heaviest.
3. Filter instead of recompute. While the opponent still thinks, the bot also
   applies our own move to every board. When the opponent's reply arrives, the
   step only filters by the new observation. Scoring runs first because it
   saves more clock per second.

**Why it should help.** Every second of belief work on our clock is a second
not spent searching. The opponent's thinking time is free.

**Interaction.**
- Competes for the 2 CPUs with nothing during the opponent's turn.
- Uses the memory freed by 3.2.7.
- The prefetch must exactly match what the real step would compute, which is
  checked by tests.

**Trade-offs.**
- More code paths that must agree.
- When the opponent moves instantly, the prefetch does not finish and the work
  falls back to our clock.

**Evidence.**
- Replay of game zebrbf27, on-clock belief work:
  - 53.2 s originally.
  - 25.6 s after step 1, with slow turns going from 4.4–5.4 s to 1.1–2.4 s.
  - 20.9 s after step 2.
  - 11.2 s with the history tree (3.2.7).
- The prefetch covered 91% of the next step's queries. In a 50-ply test game,
  every model step was fully cached, giving ~0.7 s per move back to search.

#### 3.2.7 Belief storage as a shared history tree

**Before.**
- Each belief board carried its whole move list.
- An append-only table stored every position's FEN text for repetition rules.
- The table never shrank: by ply 75 of the zebrbf27 replay it held 3.7M entries
  (~2 GB) while the belief had only 82k boards.

**Our version.**
- A board is a pointer to a node in a shared tree of histories plus a
  log-weight. Each node stores the position after one move.
- Boards with a common past share nodes, and a node is freed when the last
  board through it goes away.
- Repetition positions, the opponent's past decisions and observation events
  are read by walking up the path.

**Why it should help.** One ply back, 82k boards collapse to ~20k distinct
histories, so a tree costs ~1.2 nodes per board instead of a full copy of every
history. Less memory also means less allocation work per step.

**Interaction.**
- Makes "filter instead of recompute" affordable.
- Leaves more of the 4 GiB for the search tree.
- Every lookup that matched boards by history (opponent-model queries,
  repetition, `index_of`) had to be rewritten on paths.

**Trade-offs.**
- Path walks replace direct lookups. One such lookup scanned linearly through
  thousands of repetition sets in a shuffling endgame and caused a 25 s move;
  it was fixed with a binary search.

**Evidence.**
- Replay: belief RSS flat at ~520 MB instead of growing to 2.1 GB; step time
  0.4–0.5 s → 0.2 s.
- In play, median belief time at beliefs ≥ 100k boards: 0.21 s, vs 1.90 s for
  the model version before (max 1.5 s vs 7.4 s).
- The build with this change beat the previous upload 14–6 (+147 Elo,
  [−12, +416]) with no failures.
- Peak RSS per game did not drop (2.66 vs 2.64 GB), because in most games the
  search tree, not the belief, dominates memory.

#### 3.2.8 Time management for a 180+2 clock on a slow sandbox

**Before.**
- The search used a fixed per-move budget. Setup work outside the search was
  not bounded.
- Some moves took 10–25 s: 6 of 854 moves in one match, all in the turn setup
  that carries the old tree into the new one (~150 µs per retained history,
  with 58k–169k histories).

**Our version.**
- Budget = min(cap, clock/20 + 0.8 × increment), minus belief time and a
  learned overrun.
- Every move must end inside remaining clock − half of a 15 s emergency
  reserve. Below the reserve, the bot plays a quick move without search.
- Belief recovery gets at most a third of the move's ceiling.
- The turn setup carries at most 5,000 retained histories, keeping whole root
  groups with the most opponent reach.
- The cap went 5 s → 7 s → 5.5 s:
  - Local games ended with ~67 s unused at 5 s.
  - Arena moves run slower than local ones: 10–18 s moves at small beliefs.
  - Long arena games already ended with 16–26 s left at 5 s.
- An adaptive plan that spends more on critical moves was built and left off.

**Why it should help.** A time loss forfeits the game. Unbounded setups also
steal search time from the moves where it matters most.

**Interaction.**
- The budget is shared with the belief step (3.2.3, 3.2.6).
- The carry cap trims the tree reuse that 3.2.5 relies on, keeping the
  heaviest groups.

**Trade-offs.**
- A higher cap searches more per move but leaves less margin on the slower
  arena machine.
- The carry cap discards some reusable search.

**Evidence.**
- With the carry cap and lookup fix, the longest move over a 20-game match was
  7.1 s (before: 25.4 s).
- Stockfish evaluations at large beliefs rose from ~6k to ~21k per move (the
  older version had ~10k).
- That build beat the previous upload 13.5/20 (+127 Elo, [49.5%, 85.5%]).
- 7 s vs 5 s cap: 11/20 (≈ +35 Elo, ±125), not significant.
- Adaptive vs fixed plan: 11/20 (+35 Elo, [−89, +170]), not significant.
- The final version had no time losses in 58 arena games. Its lowest clock at
  game end was 11.6 s.

#### 3.2.9 Considered and not adopted

- **A post-hoc "don't hang the piece" veto:** it targets our main loss pattern
  (§5.4), but it departs from the paper's no-veto commit and needs its own
  match.
- **A watchdog process that kills slow moves:** it treats the symptom; we
  bounded the work instead.
- **Deeper Stockfish leaves:** the paper uses depth 1. Not tested in games.
- **Running the opponent model once per distinct opponent view:** on a real
  game, 51,154 boards gave 51,154 distinct views, because boards differ
  precisely in where the opponent's own pieces are.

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
   - audit of Misty against the paper → exact reference implementations of each
     mechanism → native fixes and chess integration (steps 0–7 at the end of §2);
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
  - Independent exact reference implementations of each Obscuro mechanism, 150+ tests; exact `Fraction` arithmetic;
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
  - Obscuro parity, game-theory side: audit of Misty against the paper; exact
    tiny-game solver; reference implementations of the re-solved subgame
    (KLUSS), carry-over between turns, gifts and the Resolve/Maxmargin gadgets,
    purification/commit;
  - native solver fixes and the chess integration;
  - systems optimization (Rust tree, carryover, gVisor work);
  - tournament driver and time management;
  - opponent model (data, architecture, training, ONNX);
  - belief speed work and history-tree rewrite;
  - all arena submissions and loss analyses; report.
- **Akshat (TODO surname):**
  - Obscuro parity, solver and systems side: pinned baseline and replay
    benchmark; solver verification (full-width PCFR+ reference, Nash gap,
    counterfactual-weighted pass); scoped solving and zero-reach partial
    pruning; tree-growth/expansion tests and a 3.2× faster Stockfish client;
    1 solver + 2 expander threads; stable node ids; match runner and the
    300-game improved-vs-original Misty comparison (0.552);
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
