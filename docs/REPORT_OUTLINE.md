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

Unless stated otherwise, matches are 180+2, colour-paired and played one game
at a time, with 95% intervals in brackets. A 20-game match resolves only about
±150 Elo, so most single matches are suggestive rather than conclusive.

#### 3.2.1 A search that computes what the paper specifies

Misty v1.6 had Obscuro's skeleton, but several parts behaved differently from
the paper. It turned carry-over off. It built the re-solved region (KLUSS)
with an off-by-one depth and let nodes outside it receive solver updates. It
updated shared information sets on every root visit, so results depended on
root order. It omitted reach gifts, approximated Resolve and Maxmargin per
world with a hard switch, and renormalised removed probability at commit. A
native bug passed every leaf value to the solver as 0, and hand-written
guards could replace the solver's move.

We first wrote a slow, exact reference for each mechanism: subgame
construction, blueprint carry-over, gifts, both gadgets with the continuous
blend, and last-iterate purification. We then fixed the native code to match.
Solver passes now freeze both strategies, sum counterfactual advantages over
all histories of an information set and update once. Excluded nodes stay
untouched. Leaves use one Stockfish 14 depth-1 MultiPV call on the parent
position, scaled by tanh(cp/600). The committed move goes to the referee with
no veto, book or fallback.

Obscuro's guarantees and strength rest on these exact mechanisms; an
approximate gadget or update silently changes the objective. Everything else
in the bot builds on this core. The cost was speed: the first faithful
version searched only 1,369 nodes per move, which forced the systems work
below. Dropping Misty's guards also means relying entirely on search quality.
One of those guards, however, had replaced a zero-risk move with a certain
king loss in 11 reproduced positions.

As evidence, 153 tests check the references against an independent exact
solver on tiny games, and Misty's two failing tests pass in the corrected
build. The corrected solver pass alone scored 0.552 [0.498, 0.605] over 300
games against original Misty. The final bot beat original Misty 18.5/20
[82%, 100%], though that measures the whole bot at about 10× the thinking
time.

#### 3.2.2 Making paper-scale search fit in 2 sandboxed CPUs

Misty searched for 0.5 s over 32 roots on one thread, capped at 2,000
expansions. Our first faithful version reached 1,369 nodes per 5 s move,
against the paper's 1.07 million. We closed the gap in three stages.

1. **Python fixes** (31,849 nodes): floats in the hot path with exact
   arithmetic only at commit, a lean Stockfish client, GIL-free solver passes
   and child generation in Rust.
2. **Rust rewrite** (408,118 nodes): the whole tree, carry-over and commit
   moved to Rust, cutting commit from 30 s to 0.03 s.
3. **Arena-specific work:** nodes shrank from 2.1 KB to 0.5 KB under a
   1.5M-node cap, and expanders were fed between solver half-passes. For the
   gVisor sandbox, where pipes and clock reads are slow system calls, we
   batched Stockfish queries, ran Stockfish in-process (one library copy per
   engine, made at build time because the server's /tmp is noexec), and read
   time from the CPU counter.

More nodes means more hidden boards and replies are actually evaluated, and
the paper's results assume about a million. The paper's 1 solver + 2 expander
layout uses both CPUs, and node size decides how large the tree can grow
beside the belief and the model under 4 GiB. Stockfish takes 72–75% of
expander time, so threads cannot simply be added. A larger node cap only
helps if throughput fills it: in early matches every version ran at about
400k nodes.

Measured nodes per move:

| Setting | Nodes per move |
|---|---:|
| Unloaded Mac | 1.0–1.5M |
| gVisor container, 2 CPUs (mimicking the arena), before the sandbox fixes | 342k |
| Same container, after them | 834k |

Inside gVisor, the in-process build beat the previous build 9.5–3.5 over 13
games (about 766k vs 350k nodes). On the Mac, where both run at full speed,
the same pair was even (9–11).

#### 3.2.3 A belief that does not break

Misty's 500,000-board belief became approximate at its cap. Once the true
board fell out, a later observation could empty the belief entirely and force
a forfeit. This happened in 2 of 4 early games against Misty and in 3 of 300
Misty-versus-Misty games.

Our belief is exact up to 466,844 boards, a cap set by a 0.5 GiB budget at
about 1,150 bytes per board. Before a step that would overflow, the bot
estimates the growth and subsamples parents by weight, instead of running the
step and discarding it. If an observation contradicts every board, it tries an
exact replay from the last safe point (2 s) and then a sampled re-derivation
(2 s). As a last resort it repairs the kept boards: hidden pieces are moved or
swapped until each board matches the current view.

A consistent but approximate belief keeps the bot playing, while a forfeit
loses outright. Subsampling keeps the boards the opponent model weights
highest, and the search tree has to accept roots whose histories were edited.
The cost is that an approximate belief can miss the true board, which hurts
most in exactly the hidden-attacker positions where we lose. Capping the time
per step instead raised belief failures from 4 to 7 of 20 sides, so we
reverted it. On the 10 biggest-belief replays, repair cut mid-game breakdowns
from 4/20 sides to 0/20 and the slowest step from 60 s to 5 s. The final
version played 58 arena games without a forfeit, crash or time loss.

#### 3.2.4 A transformer opponent model that weights the belief

Obscuro treats every board consistent with our observations as equally
likely. Strong opponents do not play at random, so boards on which their
recent moves would have been sensible should count more.

Our model is a 19.7M-parameter transformer. It predicts a strong (≥ 1700)
player's next move from only that player's last 8 observations and moves. It
uses 64 square tokens, 10 layers of width 256, a learned position-dependent
attention bias (smolgen) and a from × to move head, with Black mirrored to
White. Because its input is the mover's own view, we can rebuild that view for
every hypothetical board. Each board is weighted by the model's probability of
the move the opponent actually made. We trained it on 13.7M decisions from
210,850 arena games, in three warm-restarted runs of about 9 hours on a Mac
mini. It ships as a 24 MB int8 ONNX file.

Another team measured +120 to +300 Elo from a better belief, against +22 Elo
from doubling think time. Our largest loss bucket pointed the same way: 82 of
171 v5 losses lost a piece to an unseen attacker. The model never runs inside
the search; it changes belief weights, which change which boards are searched
and how much each counts (3.2.5).

Its cost is about 5.7 ms per board, or about 290 s for a 51k-board belief. So
only the 256 heaviest boards per opponent move are scored, and that work
runs in the opponent's time where possible (3.2.6). Scoring in batches of 32
instead of 256 saved about 0.5 GB at equal speed.

Offline, the model is strong:
- **Log-loss:** 1.762 nats against 3.351 for uniform, so the played move gets
  about 5.7× more probability. Top-1 accuracy is 46.1% and top-5 is 81.6%.
- **Generalisation:** on 83 games played after the data snapshot it scores
  1.741 nats with no drift.
- **Calibration:** expected calibration error 0.012 without temperature
  scaling.
- **History:** with 1, 2, 4 or 8 views of history, log-loss is 2.58, 2.17,
  1.94 and 1.74 nats.

On replays, the true board was among the searched boards 87% of the time
against 36% with uniform sampling. On 38 replayed losses that captured into a
hidden defender, the weighted bot repeated the capture 12 times against 23.
More think time alone did not help (24/38 at 10 s). In games, however, big_v3
against big_v2 was 17.5/40 (−44 Elo, [−161, +64]). Better offline loss did not
produce a measurable gain in play.

#### 3.2.5 Turning belief weights into search: weighted roots and the KL gadget

Obscuro samples roots uniformly, and its gadgets give every root equal reach,
so belief probabilities never reach the solve. Our first model test changed
nothing for that reason: plain carry-over never read the weights. We tried
three designs:

1. **Fresh roots with a KL gadget,** adopted from another team. Each move draws
   64 roots by weight and 64 uniformly. The gadget charges the opponent 0.15
   per nat of divergence from the belief prior.
2. **Carry-weighted roots.** These kept tree reuse and drew half the top-up
   roots by weight. They had no effect on 54% of moves (beliefs of at most 256
   boards) or on another 33% (no top-up needed).
3. **Final design: carry-weighted roots plus the KL gadget.** Each root group's
   prior is the summed model weight of its boards, and tree reuse and the
   256-root target are kept.

KL is the only one of these gadgets that uses belief probabilities. In the
other team's roughly 2,000-game ablations, removing it cost 115 Elo and
returning to inherited roots cost 87. The KL gadget replaces the paper's root
gadget, which makes it one of our deliberate departures from Obscuro. It gives
up the exploitability guarantee relative to the blueprint in exchange for
using the belief, and fresh sampling also gave up about 21% of nodes. Fresh +
KL + model drew the previous bot 10.5–9.5 (≈ +17 Elo, [−92, +130]) despite
searching fewer nodes. The first arena version with the final design scored
59.2% over 92 games, against 51.2% over 374 for its predecessor, though other
changes and the opponent pool confound that comparison.

#### 3.2.6 Belief work off our clock

With the model, belief steps scored boards on our own clock. At the cap, an
overflowing step ran in full, was discarded and was redone on a subsample. On
the replay of one long arena game, belief work on our clock totalled 53.2 s.

We made three changes:
1. **Estimate before stepping:** the bot now estimates growth and subsamples
   before the step, and scores each query once per move.
2. **Prefetch:** right after we move, a background thread applies our move to
   every board in place and scores the opponent's 512 heaviest next queries
   while they think.
3. **Filter instead of recompute:** the opponent's reply then only filters the
   precomputed successors by the new view.

The opponent's thinking time is free, while every second on our clock comes
out of search. The cost is more code paths that must agree exactly (tests
check that they do), and no saving when the opponent replies instantly. On the
replay, on-clock belief work fell from 53.2 s to 25.6 s, then to 20.9 s, then
to 11.2 s with the history tree (3.2.7). The prefetch covered 91% of the next
step's queries and returned about 0.7 s per move to search.

#### 3.2.7 Belief storage as a shared history tree

Each belief board used to carry its full move list. An append-only table of
position strings for the repetition rules never shrank: by ply 75 of the
replay it held 3.7M entries (about 2 GB) for a belief of only 82k boards.

Now a board is a pointer into a shared tree of histories plus a weight. Each
node stores one position and is freed with the last board through it.
Repetitions, past opponent decisions and events are read along the path. One
ply back, 82k boards collapse to about 20k histories, so the tree costs about
1.2 nodes per board. This made filter-instead-of-recompute affordable and left
more memory for the search tree. Every lookup by history had to move onto
path walks. One of those walks scanned thousands of repetition sets in a
shuffling endgame and produced a 25 s move, fixed with a binary search.

On the replay, belief memory stayed flat at about 520 MB instead of growing
to 2.1 GB, and step time fell from 0.4–0.5 s to 0.2 s. In play, median belief
time at 100k or more boards fell from 1.90 s to 0.21 s, and the worst case
from 7.4 s to 1.5 s. The build beat the previous upload 14–6 (+147 Elo,
[−12, +416]). Peak memory per game did not drop, because the search tree,
not the belief, dominates most games.

#### 3.2.8 Time management for a 180+2 clock on a slow sandbox

The search had a fixed budget, but the setup before it was unbounded. In one
match 6 of 854 moves took 10–25 s. All of them were spent carrying the old
tree into the new turn, at about 150 µs for each of 58k–169k retained
histories.

The budget is now min(cap, clock/20 + 0.8 × increment), minus belief time and
a learned overrun. Every move must finish half of a 15 s emergency reserve
before the clock runs out; below the reserve the bot plays without search.
Belief recovery gets at most a third of the move's ceiling. The setup carries
at most 5,000 retained histories, keeping whole root groups with the most
opponent reach. The cap moved from 5 s to 7 s, because local games ended with
about 67 s unused, and then back to 5.5 s. Arena moves run slower (10–18 s at
small beliefs), and long arena games had already ended with 16–26 s left at
5 s. An adaptive plan that spends more on critical moves was built but left
off.

A time loss forfeits the game, and unbounded setups steal search from the
moves that need it most. A higher cap searches more but leaves less margin on
the slower arena machine, and the carry cap discards some reusable search.

With the carry cap and lookup fix, the longest move in a 20-game match was
7.1 s (previously 25.4 s). Stockfish evaluations at large beliefs rose from
about 6k to about 21k per move, and that build beat the previous upload
13.5/20 (+127 Elo, [49.5%, 85.5%]). Neither 7 s against 5 s (11/20) nor the
adaptive plan (11/20, [−89, +170] Elo) was significant. The final version had
no time losses in 58 arena games, with a lowest end-of-game clock of 11.6 s.

#### 3.2.9 Considered and not adopted

We did not adopt four ideas:
- **"Don't hang the piece" veto:** it would target our main loss pattern
  (§5.4), but it breaks the paper's no-veto commit and was never tested in
  games.
- **Watchdog that kills slow moves:** we bounded the work instead.
- **Deeper Stockfish leaves:** the paper uses depth 1.
- **One model call per distinct opponent view:** on a real game, 51,154 boards
  produced 51,154 distinct views, because boards differ in exactly where the
  opponent's own pieces stand.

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
